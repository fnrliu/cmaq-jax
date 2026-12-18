"""Offline CMAQ v6.0 ``AELMO`` aerosol diagnostic post-processor in JAX.

Faithful ``float64`` and ``jax.grad``-compatible port of CMAQ v6.0's:
- ``external/CMAQ/CCTM/src/aero/aero6/aerosol_inlets.F`` (``AERO_INLET``,
  Jiang et al. 2006 aerodynamic-to-Stokes cutoff with Cunningham slip factor
  ``B = 0.21470 um``)
- ``external/CMAQ/CCTM/src/driver/ELMO_DERIVED_FXNS.F`` (``SUM_PM_MODES`` dry PM
  totals and speciated PM2.5/PM10 compositions)

Reuses ``cmaq_jax.getpar.getpar`` and ``cmaq_jax.aero_data.AeroTable`` so
``AELMO`` diagnostics can be computed offline on CPU from hourly averaged
``AeroState`` snapshots without consuming GPU VRAM inside the time-integration
loop.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np

from .aero_data import AeroState, AeroTable
from .getpar import getpar, sanitize_aero_mass

# Exact Jiang et al. (2006) / CMAQ aerosol_inlets.F constants
SLIP_B_UM: float = 0.21470  # Cunningham slip-correction approx. parameter [um]
_SQRT2: float = float(np.sqrt(2.0))


def _aerodynamic_to_stokes_um(d_ad_um: float | jax.Array, rhop_kgm3: jax.Array) -> jax.Array:
    """Convert aerodynamic cutoff diameter ``[um]`` to Stokes diameter ``[um]`` (Jiang et al. 2006 Eq. 2)."""
    d_ad = jnp.asarray(d_ad_um, dtype=jnp.float64)
    rho = jnp.maximum(jnp.asarray(rhop_kgm3, dtype=jnp.float64), 1.0)
    return 0.5 * (
        jnp.sqrt(SLIP_B_UM * SLIP_B_UM + 4.0 * d_ad * (d_ad + SLIP_B_UM) * 1.0e3 / rho)
        - SLIP_B_UM
    )


def aero_inlet_fraction(
    dg_m: jax.Array,
    lnsg: jax.Array,
    rhop_kgm3: jax.Array,
    d_ad_lo_um: float,
    d_ad_hi_um: float,
) -> jax.Array:
    """Compute modal mass/volume transmission fraction through a sharp-cut aerodynamic inlet.

    Matches CMAQ v6.0 ``AERO_INLET`` in ``aero/aero6/aerosol_inlets.F``.

    Args:
        dg_m: Geometric mean Stokes diameter by number, shape ``(..., 3)`` ``[m]``.
        lnsg: Natural log of geometric standard deviation ``ln(sigma_g)``,
            shape ``(..., 3)`` ``[dimensionless]``.
        rhop_kgm3: Modal average particle density, shape ``(..., 3)`` ``[kg m^-3]``.
        d_ad_lo_um: Lower aerodynamic cutoff diameter ``[um]`` (``0.0`` for upper-only cut).
        d_ad_hi_um: Upper aerodynamic cutoff diameter ``[um]`` (e.g., ``2.5`` for PM2.5,
            ``10.0`` for PM10).

    Returns:
        Modal transmission fraction ``fPM`` in ``[0, 1]``, shape ``(..., 3)``.
    """
    dg_um = jnp.maximum(jnp.asarray(dg_m, dtype=jnp.float64) * 1.0e6, 1.0e-12)
    lsg = jnp.maximum(jnp.asarray(lnsg, dtype=jnp.float64), 1.0e-6)
    rhop = jnp.asarray(rhop_kgm3, dtype=jnp.float64)

    d_st_hi = _aerodynamic_to_stokes_um(d_ad_hi_um, rhop)
    erf_arg_hi = (jnp.log(d_st_hi) - jnp.log(dg_um)) / (_SQRT2 * lsg) - 3.0 * lsg / _SQRT2

    if d_ad_lo_um <= 0.0:
        # 0.5 * (erf(z) + 1) == 0.5 * erfc(-z), avoiding catastrophic cancellation for z << 0
        frac = 0.5 * jsp.erfc(-erf_arg_hi)
    else:
        d_st_lo = _aerodynamic_to_stokes_um(d_ad_lo_um, rhop)
        erf_arg_lo = (jnp.log(d_st_lo) - jnp.log(dg_um)) / (_SQRT2 * lsg) - 3.0 * lsg / _SQRT2
        # Avoid tail cancellation in both upper (lo > 0) and lower (hi < 0) tails
        both_pos = erf_arg_lo > 0.0
        both_neg = erf_arg_hi < 0.0
        diff_pos = jsp.erfc(erf_arg_lo) - jsp.erfc(erf_arg_hi)
        diff_neg = jsp.erfc(-erf_arg_hi) - jsp.erfc(-erf_arg_lo)
        diff_mid = jsp.erf(erf_arg_hi) - jsp.erf(erf_arg_lo)
        frac = 0.5 * jnp.where(both_pos, diff_pos, jnp.where(both_neg, diff_neg, diff_mid))

    return jnp.clip(frac, 0.0, 1.0)


def compute_aelmo(
    table: AeroTable,
    state: AeroState,
    *,
    wet_cut: bool = True,
    minchk: bool = True,
) -> dict[str, jax.Array]:
    """Compute core CMAQ v6.0 ``AELMO`` diagnostics from an ``AeroState``.

    Works on single cells ``()``, surface slices ``(ny, nx)``, or full 3D grids
    ``(nz, ny, nx)`` with no code changes.

    Args:
        table: Static ``AeroTable`` (e.g., from ``load_aero_table()``).
        state: Modal ``AeroState`` (``mass: (..., n_aerospc, 3)``,
            ``num: (..., 3)``, ``srf: (..., 3)``).
        wet_cut: If ``True`` (CMAQ ELMO default ``IWET``), compute inlet cutoff
            fractions using wet diameter and wet density. If ``False`` (``IDRY``),
            use dry diameter and dry density.
        minchk: Passed to ``getpar`` / ``sanitize_aero_mass``.

    Returns:
        Dictionary of ``AELMO`` arrays keyed by standard CMAQ ELMO names:
        - Modal inlet cut fractions, shape ``(..., 3)`` ``[dimensionless]``:
          ``FPM01``, ``FPM1``, ``FPM25``, ``FPM10``, ``FPM25_TO_10``.
        - Total dry PM mass, shape ``(...,)`` ``[ug m^-3]``:
          ``PM01_TOT``, ``PM1_TOT``, ``PM25_TOT``, ``PM10_TOT``, ``PM25_TO_10``.
        - Speciated PM2.5 (CMAQ ``CMAQ_Chem_Control_cb6r5_ae7_aq.nml``), shape
          ``(...,)`` ``[ug m^-3]``:
          ``PM25_SO4``, ``PM25_NO3``, ``PM25_NH4``, ``PM25_CL``, ``PM25_NA``
          (``ANA + 0.8373*ASEACAT + 0.0626*ASOIL + 0.0023*ACORS``), ``PM25_EC``,
          ``PM25_OM``, ``PM25_SOIL`` / ``PM25_RCSOIL`` (Malm et al. 1994 Eq. 5:
          ``ASOIL + 2.2*AAL + 2.49*ASI + 1.63*ACA + 2.42*AFE + 1.94*ATI``),
          ``PM25_UNSPCRS`` (``0.7847*ASOIL + 0.8729*ACORS``), plus raw
          ``PM25_ASOIL`` and ``PM25_ACORS``.
        - Speciated PM10, shape ``(...,)`` ``[ug m^-3]``:
          ``PM10_SO4``, ``PM10_NO3``, ``PM10_NH4``, ``PM10_EC``, ``PM10_OM``.
        - Aerosol water, shape ``(...,)`` ``[ug m^-3]``:
          ``AWATER_INORG``, ``AWATER_ORG``, ``AWATER_TOT``.
        - Per-mode diagnostics for ``AT``/``AC``/``CO``, shape ``(...,)``:
          ``DG_WET_*`` ``[um]``, ``DG_DRY_*`` ``[um]`` (matching CMAQ ELMO
          ``WET_DG``/``DRY_DG``), ``STDEV_*`` ``[dimensionless]``, ``NUM_*``
          ``[# m^-3]``, ``SRF_*`` (wet surface area ``pi * M2_wet`` ``[m^2 m^-3]``),
          ``SRF_DRY_*`` (dry surface area ``pi * M2_dry`` ``[m^2 m^-3]``),
          ``DENS_WET_*`` ``[kg m^-3]``, ``DENS_DRY_*`` ``[kg m^-3]``.
    """
    wet_p = getpar(table, state, wet=True, minchk=minchk)
    dry_p = getpar(table, state, wet=False, minchk=minchk)
    cut_p = wet_p if wet_cut else dry_p

    fpm01 = aero_inlet_fraction(cut_p.dg, cut_p.lnsg, cut_p.dens, 0.0, 0.1)
    fpm1 = aero_inlet_fraction(cut_p.dg, cut_p.lnsg, cut_p.dens, 0.0, 1.0)
    fpm25 = aero_inlet_fraction(cut_p.dg, cut_p.lnsg, cut_p.dens, 0.0, 2.5)
    fpm10 = aero_inlet_fraction(cut_p.dg, cut_p.lnsg, cut_p.dens, 0.0, 10.0)
    fpm25_10 = aero_inlet_fraction(cut_p.dg, cut_p.lnsg, cut_p.dens, 2.5, 10.0)

    mass_clean = sanitize_aero_mass(table, state.mass, minchk=minchk)
    dry_spc_mass = jnp.where(table.dry_mass_mask, mass_clean, 0.0)
    dry_mode_mass = jnp.sum(dry_spc_mass, axis=-2)  # (..., 3)

    def _sum_pm(frac: jax.Array) -> jax.Array:
        return jnp.sum(frac * dry_mode_mass, axis=-1)

    def _spc_pm(spc_idx: int, frac: jax.Array) -> jax.Array:
        if spc_idx < 0:
            return jnp.zeros(frac.shape[:-1], dtype=jnp.float64)
        return jnp.sum(frac * dry_spc_mass[..., spc_idx, :], axis=-1)

    om_mode_mass = jnp.sum(
        jnp.where(table.om_mask[:, None], dry_spc_mass, 0.0), axis=-2
    )
    spc_map = table.species_index
    aec_idx = spc_map.get("AEC", -1)
    aal_idx = spc_map.get("AAL", -1)
    asi_idx = spc_map.get("ASI", -1)
    ati_idx = spc_map.get("ATI", -1)

    pm25_asoil = _spc_pm(table.asoil_idx, fpm25)
    pm25_acors = _spc_pm(table.acors_idx, fpm25)
    pm25_aseacat = _spc_pm(table.aseacat_idx, fpm25)
    # Exact CMAQ v6.0 CMAQ_Chem_Control_cb6r5_ae7_aq.nml L641-700 composites
    pm25_na = (
        _spc_pm(table.ana_idx, fpm25)
        + 0.8373 * pm25_aseacat
        + 0.0626 * pm25_asoil
        + 0.0023 * pm25_acors
    )
    pm25_rcsoil = (
        pm25_asoil
        + 2.2 * _spc_pm(aal_idx, fpm25)
        + 2.49 * _spc_pm(asi_idx, fpm25)
        + 1.63 * _spc_pm(table.aca_idx, fpm25)
        + 2.42 * _spc_pm(table.afe_idx, fpm25)
        + 1.94 * _spc_pm(ati_idx, fpm25)
    )
    pm25_unspcrs = 0.7847 * pm25_asoil + 0.8729 * pm25_acors

    awater_inorg = jnp.sum(mass_clean[..., table.ah2o_idx, :], axis=-1)
    awater_org = (
        jnp.sum(mass_clean[..., table.aorgh2o_idx, :], axis=-1)
        if table.aorgh2o_idx >= 0
        else jnp.zeros_like(awater_inorg)
    )

    out: dict[str, jax.Array] = {
        # Modal aerodynamic cut fractions (..., 3)
        "FPM01": fpm01,
        "FPM1": fpm1,
        "FPM25": fpm25,
        "FPM10": fpm10,
        "FPM25_TO_10": fpm25_10,
        # Total dry PM mass [ug m^-3]
        "PM01_TOT": _sum_pm(fpm01),
        "PM1_TOT": _sum_pm(fpm1),
        "PM25_TOT": _sum_pm(fpm25),
        "PM10_TOT": _sum_pm(fpm10),
        "PM25_TO_10": _sum_pm(fpm25_10),
        # Speciated PM2.5 [ug m^-3] (CMAQ CB6r5-AE7 ELMO composites)
        "PM25_SO4": _spc_pm(table.aso4_idx, fpm25),
        "PM25_NO3": _spc_pm(table.ano3_idx, fpm25),
        "PM25_NH4": _spc_pm(table.anh4_idx, fpm25),
        "PM25_CL": _spc_pm(table.acl_idx, fpm25),
        "PM25_NA": pm25_na,
        "PM25_EC": _spc_pm(aec_idx, fpm25),
        "PM25_OM": jnp.sum(fpm25 * om_mode_mass, axis=-1),
        "PM25_SOIL": pm25_rcsoil,
        "PM25_RCSOIL": pm25_rcsoil,
        "PM25_UNSPCRS": pm25_unspcrs,
        "PM25_ASOIL": pm25_asoil,
        "PM25_ACORS": pm25_acors,
        # Speciated PM10 [ug m^-3]
        "PM10_SO4": _spc_pm(table.aso4_idx, fpm10),
        "PM10_NO3": _spc_pm(table.ano3_idx, fpm10),
        "PM10_NH4": _spc_pm(table.anh4_idx, fpm10),
        "PM10_EC": _spc_pm(aec_idx, fpm10),
        "PM10_OM": jnp.sum(fpm10 * om_mode_mass, axis=-1),
        # Aerosol water [ug m^-3]
        "AWATER_INORG": awater_inorg,
        "AWATER_ORG": awater_org,
        "AWATER_TOT": awater_inorg + awater_org,
    }

    mode_tags = ("AT", "AC", "CO")
    for m, tag in enumerate(mode_tags):
        out[f"DG_WET_{tag}"] = wet_p.dg[..., m] * 1.0e6  # [um], matching CMAQ ELMO WET_DG
        out[f"DG_DRY_{tag}"] = dry_p.dg[..., m] * 1.0e6  # [um], matching CMAQ ELMO DRY_DG
        out[f"STDEV_{tag}"] = wet_p.sigma_g[..., m]
        out[f"NUM_{tag}"] = wet_p.m0[..., m]
        out[f"SRF_{tag}"] = wet_p.srf[..., m]
        out[f"SRF_DRY_{tag}"] = dry_p.srf[..., m]
        out[f"DENS_WET_{tag}"] = wet_p.dens[..., m]
        out[f"DENS_DRY_{tag}"] = dry_p.dens[..., m]

    return out


def save_aconc_and_aelmo_npz(
    path: str | Path,
    *,
    gas_aconc: np.ndarray | jax.Array | None = None,
    nr_aconc: np.ndarray | jax.Array | None = None,
    aelmo: Mapping[str, np.ndarray | jax.Array] | None = None,
    ddep: np.ndarray | jax.Array | None = None,
    nr_ddep: np.ndarray | jax.Array | None = None,
    aero_ddep: AeroState | None = None,
    wdep: np.ndarray | jax.Array | None = None,
    nr_wdep: np.ndarray | jax.Array | None = None,
    aero_wdep: AeroState | None = None,
    hp_wdep: np.ndarray | jax.Array | None = None,
    nh3_bidi_emis: np.ndarray | jax.Array | None = None,
    nh3_bidi_emis_ag: np.ndarray | jax.Array | None = None,
    nh3_bidi_emis_bio: np.ndarray | jax.Array | None = None,
    aod_550: np.ndarray | jax.Array | None = None,
    gas_species: Sequence[str] | None = None,
    nr_species: Sequence[str] | None = None,
    dtype: np.dtype | type = np.float32,
) -> Path:
    """Save compact hourly evaluation outputs (``ACONC``, ``AELMO``, ``DRYDEP``, ``WETDEP``) to ``.npz``.

    Args:
        path: Output ``.npz`` file path.
        gas_aconc: Hourly-averaged gas mixing ratios, shape ``(..., n_spc)`` ``[ppmV]``.
        nr_aconc: Optional hourly-averaged non-reactive (``NR``, e.g. ``NH3``) gas
            mixing ratios, shape ``(..., n_nr)`` ``[ppmV]``.
        aelmo: Optional ``compute_aelmo`` diagnostic dictionary (keys saved as ``aelmo_<key>``).
        ddep: Optional hourly gas dry deposition, shape ``(ny, nx, n_spc)``
            ``[ppmV * m]`` or ``[kg ha^-1]``.
        nr_ddep: Optional hourly non-reactive gas dry deposition, shape ``(ny, nx, n_nr)``
            ``[ppmV * m]``.
        aero_ddep: Optional hourly modal aerosol dry deposition ``AeroState``
            (``mass: (ny, nx, n_aerospc, 3) [ug m^-2]``, ``num: (ny, nx, 3) [# m^-2]``,
            ``srf: (ny, nx, 3) [m^2 m^-2]``).
        wdep: Optional hourly gas wet deposition, shape ``(ny, nx, n_spc)`` ``[kg ha^-1]``.
        nr_wdep: Optional hourly NR gas wet deposition, shape ``(ny, nx, n_nr)`` ``[kg ha^-1]``.
        aero_wdep: Optional hourly modal aerosol wet deposition ``AeroState``
            (``mass [kg ha^-1]``, ``num [# ha^-1]``, ``srf [m^2 ha^-1]``).
        hp_wdep: Optional hourly ``H+`` wet deposition, shape ``(ny, nx)`` ``[mm mol L^-1]``.
        gas_species: Optional ordered gas species names matching ``gas_aconc`` / ``ddep``.
        nr_species: Optional ordered NR species names matching ``nr_aconc`` / ``nr_ddep``.
        dtype: Storage floating-point dtype (default ``np.float32``).

    Returns:
        Path to the written ``.npz`` archive.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    if gas_aconc is not None:
        payload["gas_aconc"] = np.asarray(gas_aconc, dtype=dtype)
    if gas_species is not None:
        payload["gas_species"] = np.asarray(list(gas_species), dtype=str)
    if nr_aconc is not None:
        payload["nr_aconc"] = np.asarray(nr_aconc, dtype=dtype)
    if nr_species is not None:
        payload["nr_species"] = np.asarray(list(nr_species), dtype=str)
    if ddep is not None:
        payload["ddep"] = np.asarray(ddep, dtype=dtype)
    if nr_ddep is not None:
        payload["nr_ddep"] = np.asarray(nr_ddep, dtype=dtype)
    if aero_ddep is not None:
        payload["aero_ddep_mass"] = np.asarray(aero_ddep.mass, dtype=dtype)
        payload["aero_ddep_num"] = np.asarray(aero_ddep.num, dtype=dtype)
        payload["aero_ddep_srf"] = np.asarray(aero_ddep.srf, dtype=dtype)
    if wdep is not None:
        payload["wdep"] = np.asarray(wdep, dtype=dtype)
    if nr_wdep is not None:
        payload["nr_wdep"] = np.asarray(nr_wdep, dtype=dtype)
    if aero_wdep is not None:
        payload["aero_wdep_mass"] = np.asarray(aero_wdep.mass, dtype=dtype)
        payload["aero_wdep_num"] = np.asarray(aero_wdep.num, dtype=dtype)
        payload["aero_wdep_srf"] = np.asarray(aero_wdep.srf, dtype=dtype)
    if hp_wdep is not None:
        payload["hp_wdep"] = np.asarray(hp_wdep, dtype=dtype)
    if nh3_bidi_emis is not None:
        payload["nh3_bidi_emis"] = np.asarray(nh3_bidi_emis, dtype=dtype)
    if nh3_bidi_emis_ag is not None:
        payload["nh3_bidi_emis_ag"] = np.asarray(nh3_bidi_emis_ag, dtype=dtype)
    if nh3_bidi_emis_bio is not None:
        payload["nh3_bidi_emis_bio"] = np.asarray(nh3_bidi_emis_bio, dtype=dtype)
    if aod_550 is not None:
        payload["aod_550"] = np.asarray(aod_550, dtype=dtype)
    if aelmo is not None:
        for k, v in aelmo.items():
            payload[f"aelmo_{k}"] = np.asarray(v, dtype=dtype)
    np.savez(out_path, **payload)
    return out_path
