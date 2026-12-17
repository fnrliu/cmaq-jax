"""Differentiable JAX port of CMAQ v6.0 marine DMS gas emissions (``MGEMIS.F``).

Implements the ``DIMETHYLSULFIDE`` parameterization from untouched
``CCTM/src/emis/emis/MGEMIS.F`` (``GET_MGEMIS``, L522-629):

  - Schmidt number of DMS in seawater (Saltzman et al., JGR, 1993)
  - Water-side transfer velocity ``KW`` [cm hr^-1] (Liss & Merlivat, 1986)
  - Air-side transfer velocity ``KA`` [cm hr^-1] (McGillis et al., JGR, 2000)
  - Henry's Law coefficient ``H_DMS`` [atm L mol^-1] (Dacey et al., GRL, 1984)
  - Dimensionless solubility ``ALPHA`` (McGillis et al., JGR, 2000)
  - Atmospheric gradient fraction ``GAMMA`` and total transfer velocity ``KT``
    [cm hr^-1] (Lannuzel/Lan et al., Global Biogeochemical Cycles, 2011)
  - Layer-1 DMS molar emission rate ``VDEMIS = MARINE_AREA * DMS_L * KT * 2.78e-12``
    [mol s^-1] over ice-free ocean/surf-zone cells (``OPEN + SURF > 0`` and
    ``SEAICE <= 0``), where ``MARINE_AREA = (OPEN + SURF) * A / MSFX2`` [m^2].

In CMAQ v6.0, ``CTM_OCEAN_CHEM=Y`` with ``CB6R5_AE7_AQ`` activates
``USE_MARINE_GAS_EMISSION`` (``RUNTIME_VARS.F`` L1019-1025) and maps
``MGEM: DIMETHYLSULFIDE -> DMS`` with factor ``1.0`` (``CMAQ_Chem_Control_cb6r5_ae7_aq.nml``).
Because ``DIMETHYLSULFIDE`` depends only on static ``OCEAN_1`` fields
(``OPEN``, ``SURF``, ``DMS``), grid geometry (``A``, ``MSFX2``), and surface
meteorology (``TSEASFC``/``TEMPG``, ``WSPD10``/``WIND10``, ``SEAICE``) with no
dependence on live ``CGRID`` concentrations, it can be precomputed into layer-0
gas emissions alongside ``SSEMIS`` / ``BEIS4`` / ``LTNG`` during preprocessing
and converted from ``[mol s^-1]`` to ``[ppmV s^-1]`` via CMAQ's exact
``DESID_CONV_UNITS`` conversion.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

# Exact CMAQ v6.0 MGEMIS.F constants (L472-473, L539, L550-576, L626)
_TWOTHIRDS: float = 2.0 / 3.0
_ONESIXHUNDREDS: float = 1.0 / 600.0
_STDTEMP: float = 273.15
_MAX_SSTC: float = 30.0
_DEFAULT_SST_K: float = 293.15  # MGEMIS_INIT L193 default
_MW_DMS_OVER_H2O: float = 62.0 / 18.0
_R_GAS_ATM_L: float = 0.082058  # [atm L mol^-1 K^-1] (MGEMIS.F L570)
# Unit conversion: [m^2] * [nmol L^-1] * [cm hr^-1] -> [mol s^-1]
# Exact 1e-6 * 1e-2 / 3600 = 2.77777...e-12; CMAQ MGEMIS.F L626 uses 2.78E-12.
MGEMIS_DMS_CONV: float = 2.78e-12

# Minimum open-ocean / surf-zone fraction applied by CMAQ centralized_io_module.F
# (retrieve_ocean_data, L6176-6177) when reading OCEAN_1.
CMAQ_MIN_OCEAN_FRAC: float = 0.001


class MarineDmsEmis(NamedTuple):
    """Marine DMS emission rate and intermediate transfer parameters.

    Attributes:
        vdemis_mol_s: Layer-1 DMS molar emission rate ``VDEMIS_MG``
            (``[mol s^-1]``), shape ``(...)``.
        marine_area_m2: Physical ice-free marine surface area ``[m^2]``,
            shape ``(...)``.
        scn: DMS Schmidt number in seawater ``[dimensionless]``, shape ``(...)``.
        kw_cm_hr: Water-side gas transfer velocity ``KW`` ``[cm hr^-1]``,
            shape ``(...)``.
        ka_cm_hr: Air-side gas transfer velocity ``KA`` ``[cm hr^-1]``,
            shape ``(...)``.
        h_dms_atm_l_mol: Henry's law coefficient ``C_air / C_water``
            ``[atm L mol^-1]``, shape ``(...)``.
        alpha: Dimensionless solubility ``C_water / C_air``, shape ``(...)``.
        gamma: Atmospheric gradient fraction ``[dimensionless]``, shape ``(...)``.
        kt_cm_hr: Total gas transfer velocity ``KT`` ``[cm hr^-1]``,
            shape ``(...)``.
    """

    vdemis_mol_s: jax.Array
    marine_area_m2: jax.Array
    scn: jax.Array
    kw_cm_hr: jax.Array
    ka_cm_hr: jax.Array
    h_dms_atm_l_mol: jax.Array
    alpha: jax.Array
    gamma: jax.Array
    kt_cm_hr: jax.Array


def compute_mgemis_dms_details(
    ofrac: jax.Array,
    sfrac: jax.Array,
    dms_l: jax.Array,
    tseasfc: jax.Array,
    wspd10: jax.Array,
    seaice: jax.Array,
    *,
    cell_area_m2: float | jax.Array,
    msfx2: float | jax.Array = 1.0,
) -> MarineDmsEmis:
    """Compute CMAQ v6.0 marine DMS emissions and transfer-velocity diagnostics.

    Directly mirrors the ``DIMETHYLSULFIDE`` block of ``GET_MGEMIS`` in
    ``CCTM/src/emis/emis/MGEMIS.F`` (L522-629) for arbitrary leading grid
    dimensions ``(...)`` (typically ``(ny, nx)``).

    Args:
        ofrac: Open-ocean fractional grid-cell cover (``OCEAN_1: OPEN``),
            shape ``(...)`` ``[dimensionless]``.
        sfrac: Surf-zone fractional grid-cell cover (``OCEAN_1: SURF``),
            shape ``(...)`` ``[dimensionless]``.
        dms_l: Seawater DMS concentration (``OCEAN_1: DMS``),
            shape ``(...)`` ``[nM = nmol L^-1]``.
        tseasfc: Sea surface temperature (``METCRO2D: TSEASFC``, fallback
            ``TEMPG``), shape ``(...)`` ``[K]``.
        wspd10: 10 m wind speed (``METCRO2D: WSPD10``, fallback ``WIND10``),
            shape ``(...)`` ``[m s^-1]``.
        seaice: Sea-ice fraction (``METCRO2D: SEAICE``),
            shape ``(...)`` ``[dimensionless]``.
        cell_area_m2: Projected horizontal grid-cell area ``DX1 * DX2``
            (``A`` in ``MGEMIS.F`` L493), scalar or broadcastable to ``(...)``
            ``[m^2]``.
        msfx2: Squared map-scale factor at cross points (``GRIDCRO2D: MSFX2``),
            scalar or broadcastable to ``(...)`` ``[dimensionless]`` (default
            ``1.0``).

    Returns:
        :class:`MarineDmsEmis` containing ``vdemis_mol_s`` ``[mol s^-1]`` and
        all intermediate transfer-velocity parameters (zeroed on inactive
        land/sea-ice cells, and AD-safe with finite gradients everywhere).
    """
    ofrac_a = jnp.asarray(ofrac, dtype=jnp.float64)
    sfrac_a = jnp.asarray(sfrac, dtype=jnp.float64)
    dms_l_a = jnp.asarray(dms_l, dtype=jnp.float64)
    tseasfc_a = jnp.asarray(tseasfc, dtype=jnp.float64)
    wspd10_a = jnp.asarray(wspd10, dtype=jnp.float64)
    seaice_a = jnp.asarray(seaice, dtype=jnp.float64)
    area_a = jnp.asarray(cell_area_m2, dtype=jnp.float64)
    msfx2_a = jnp.asarray(msfx2, dtype=jnp.float64)

    # Broadcast all inputs to common grid shape so output shapes are uniform.
    (
        ofrac_a,
        sfrac_a,
        dms_l_a,
        tseasfc_a,
        wspd10_a,
        seaice_a,
        area_a,
        msfx2_a,
    ) = jnp.broadcast_arrays(
        ofrac_a, sfrac_a, dms_l_a, tseasfc_a, wspd10_a, seaice_a, area_a, msfx2_a
    )

    # Active ice-free marine cells (MGEMIS.F L525-533)
    marine_frac = ofrac_a + sfrac_a
    active = (marine_frac > 0.0) & (seaice_a <= 0.0)
    msfx2_safe = jnp.where(active & (msfx2_a > 0.0), msfx2_a, 1.0)
    marine_area = jnp.where(active, marine_frac * area_a / msfx2_safe, 0.0)

    # AD-safe guards on inactive/land/calm cells so reverse-mode never sees 0/0 or NaN
    sst_safe = jnp.where(active & (tseasfc_a > 100.0), tseasfc_a, _DEFAULT_SST_K)
    sstc = jnp.minimum(sst_safe - _STDTEMP, _MAX_SSTC)

    wspd10_pos = active & (wspd10_a > 0.0)
    w_safe = jnp.where(wspd10_pos, wspd10_a, 1.0)
    dms_l_safe = jnp.where(active & jnp.isfinite(dms_l_a), dms_l_a, 0.0)

    # Schmidt number of DMS (Saltzman et al., JGR, 1993; MGEMIS.F L550)
    scn_raw = (
        2674.0
        - 147.12 * sstc
        + 3.726 * sstc * sstc
        - 0.038 * sstc * sstc * sstc
    )
    sc_ratio = scn_raw * _ONESIXHUNDREDS

    # Water-side DMS gas-transfer velocity [cm hr^-1] (Liss & Merlivat, 1986; MGEMIS.F L553-559)
    kw_low = 0.17 * w_safe / (sc_ratio ** _TWOTHIRDS)
    kw_mid = (2.85 * w_safe - 9.65) / jnp.sqrt(sc_ratio)
    kw_high = (5.9 * w_safe - 49.3) / jnp.sqrt(sc_ratio)
    kw_raw = jnp.where(
        w_safe <= 3.6,
        kw_low,
        jnp.where(w_safe <= 13.0, kw_mid, kw_high),
    )

    # Air-side DMS gas-transfer velocity [cm hr^-1] (McGillis et al., JGR, 2000; MGEMIS.F L562)
    ka_raw = 659.0 * w_safe / jnp.sqrt(_MW_DMS_OVER_H2O)

    # Henry's Law coefficient C_air/C_water [atm L mol^-1] (Dacey et al., GRL, 1984; MGEMIS.F L565)
    h_dms_raw = jnp.exp(12.64 - 3547.0 / sst_safe)

    # Dimensionless solubility C_water/C_air (McGillis et al., JGR, 2000; MGEMIS.F L570)
    alpha_raw = _R_GAS_ATM_L * sst_safe / h_dms_raw

    # Atmospheric gradient fraction & total transfer velocity [cm hr^-1] (Lan et al., GBC, 2011; MGEMIS.F L573-576)
    gamma_raw = 1.0 / (1.0 + ka_raw / (alpha_raw * kw_raw))
    kt_raw = kw_raw * (1.0 - gamma_raw)

    # Mask inactive and zero-wind cells cleanly
    scn = jnp.where(active, scn_raw, 0.0)
    kw = jnp.where(wspd10_pos, kw_raw, 0.0)
    ka = jnp.where(wspd10_pos, ka_raw, 0.0)
    h_dms = jnp.where(active, h_dms_raw, 0.0)
    alpha = jnp.where(active, alpha_raw, 0.0)
    gamma = jnp.where(wspd10_pos, gamma_raw, 0.0)
    kt = jnp.where(wspd10_pos, kt_raw, 0.0)

    # DIMETHYLSULFIDE emission rate [mol s^-1] (MGEMIS.F L626-627)
    vdemis = jnp.where(
        wspd10_pos,
        jnp.maximum(0.0, marine_area * dms_l_safe * kt * MGEMIS_DMS_CONV),
        0.0,
    )

    return MarineDmsEmis(
        vdemis_mol_s=vdemis,
        marine_area_m2=marine_area,
        scn=scn,
        kw_cm_hr=kw,
        ka_cm_hr=ka,
        h_dms_atm_l_mol=h_dms,
        alpha=alpha,
        gamma=gamma,
        kt_cm_hr=kt,
    )


def compute_mgemis_dms(
    ofrac: jax.Array,
    sfrac: jax.Array,
    dms_l: jax.Array,
    tseasfc: jax.Array,
    wspd10: jax.Array,
    seaice: jax.Array,
    *,
    cell_area_m2: float | jax.Array,
    msfx2: float | jax.Array = 1.0,
) -> jax.Array:
    """Compute CMAQ v6.0 layer-1 marine DMS molar emission rate ``[mol s^-1]``.

    Convenience wrapper around :func:`compute_mgemis_dms_details` returning
    ``VDEMIS_MG(IDIMETHYLSULFID)`` directly.
    """
    return compute_mgemis_dms_details(
        ofrac=ofrac,
        sfrac=sfrac,
        dms_l=dms_l,
        tseasfc=tseasfc,
        wspd10=wspd10,
        seaice=seaice,
        cell_area_m2=cell_area_m2,
        msfx2=msfx2,
    ).vdemis_mol_s
