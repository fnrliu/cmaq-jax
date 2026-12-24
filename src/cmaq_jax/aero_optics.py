"""Differentiable CMAQ v6.0 inline aerosol optical properties (volume mixing + ``FAST_OPTICS``).

Ports CMAQ v6.0 ``CCTM/src/phot/inline/AERO_PHOTDATA.F`` (``INIT_AERO_DATA``,
``GET_AERO_DATA``, and ``FAST_OPTICS`` for ``CORE_SHELL = .FALSE.`` and
``AEROSOL_OPTICS = 3``) plus the aerosol optical depth / single-scattering
albedo / asymmetry factor and 550 nm Angstrom-interpolated AOD assembly from
``PHOT_MOD.F`` (``NEW_OPTICS``) and ``phot.F`` (``TAU_AERO_550``).

All piecewise regimes (Mie-parameter bounds, small-particle Penndorf absorption,
large-sphere Irvine limits, zero-aerosol modes/cells, and 550 nm Angstrom
interpolation) use the AD-safe double-``where`` pattern so ``jax.jit``,
``jax.vmap``, ``jax.checkpoint``, forward/reverse 1st derivatives, and 2nd-order
``jvp``-of-``vjp`` (HVP / HDDM) remain strictly finite everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .aero_data import MIN_M3CONC, AeroState, AeroTable
from .getpar import getpar, sanitize_aero_mass
from .phot_data import OpticsTable

# Exact CMAQ const_mod.f90 and AERO_PHOTDATA.F constants
_CMAQ_PI: float = 3.14159265
_THREE_PI_TWO: float = 3.0 * _CMAQ_PI / 2.0
_LOGSIG_TWO: float = 0.693147
_LOGSIG_TWO_SQD: float = _LOGSIG_TWO * _LOGSIG_TWO
_A_TWO: float = 0.5 / _LOGSIG_TWO_SQD
_SCALE: float = 1.0e9  # [nm m^-1]

# FAST_OPTICS polynomial coefficients (AERO_PHOTDATA.F L1571-1631)
_F1A0: float = -1.309193e-1
_F1A1: float = 2.565668e0

_F2A0: float = 1.489233e1
_F2A1: float = -5.311351e1
_F2A2: float = 8.180334e1
_F2A3: float = -4.549854e1

_F3A0: float = 5.549359e-1
_F3A1: float = 2.571002e-1
_F3A2: float = 9.212703e-1
_F3A3: float = 5.155047e-2

_G1A0: float = 1.000000e0
_G1A1: float = -7.636121e-1
_G1A2: float = 1.285532e0
_G1A3: float = 1.629161e-2

_G2A0: float = 1.000000e0
_G2A1: float = -2.507954e0
_G2A2: float = 5.170246e0
_G2A3: float = -4.945515e0

_G3A0: float = 1.000000e0
_G3A1: float = -2.650134e0
_G3A2: float = 4.515327e0
_G3A3: float = -4.027442e0

_G4A0: float = 1.000000e0
_G4A1: float = -8.532647e-1
_G4A2: float = 6.766073e-1

_G5A0: float = 1.0
_G5A1: float = -6.674946e-1
_G5A2: float = -5.426378e-1

# Small-particle asymmetry factor coefficients (AERO_PHOTDATA.F L1615-1631)
_XXA0: float = 3.392224e-2
_XXA1: float = 8.276532e-1
_XXA2: float = -3.784926e-1
_XXA3: float = 5.853108e-2

_YYA0: float = 6.776173e-1
_YYA1: float = 2.385339e-2
_YYA2: float = -7.952263e-4
_YYA3: float = 9.410370e-6

_CXG0: float = -5.845196e-2
_CXG1: float = 3.229183e-1
_CXG2: float = 2.764716e-1
_CXG3: float = -8.790411e-2


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "tau_aero",
        "ssa_aero",
        "g_aero",
        "bext",
        "bscat",
        "ext_550",
        "aod_550",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class AeroOpticsOutput:
    """Layer and column aerosol optical properties for inline photolysis.

    Attributes:
        tau_aero: Layer aerosol optical depth ``bext * dz``, shape ``(..., n_wl)`` `[-]`.
        ssa_aero: Layer aerosol single-scattering albedo ``bscat / bext`` in ``[0, 1]``,
            shape ``(..., n_wl)`` `[-]`.
        g_aero: Layer scattering-weighted aerosol asymmetry factor in ``[-0.9999, 0.9999]``,
            shape ``(..., n_wl)`` `[-]`.
        bext: Layer aerosol extinction coefficient, shape ``(..., n_wl)`` `[m^-1]`.
        bscat: Layer aerosol scattering coefficient, shape ``(..., n_wl)`` `[m^-1]`.
        ext_550: Layer aerosol extinction coefficient at 550 nm via Angstrom
            interpolation, shape ``(...,)`` `[m^-1]`.
        aod_550: Column-integrated 550 nm aerosol optical depth ``TAU_AERO_550``
            (summed along axis 0 when ``dz`` has a vertical axis, else ``ext_550 * dz``),
            shape ``dz.shape[1:]`` `[-]`.
    """

    tau_aero: jax.Array
    ssa_aero: jax.Array
    g_aero: jax.Array
    bext: jax.Array
    bscat: jax.Array
    ext_550: jax.Array
    aod_550: jax.Array


def _resolve_species_refract_indices(
    aero_table: AeroTable,
    optics_table: OpticsTable,
) -> tuple[jax.Array, jax.Array]:
    """Map each bulk aerosol species in ``aero_table`` to ``(refract_real, refract_imag)``.

    Matches ``AERO_PHOTDATA.F:INIT_AERO_DATA`` L317-347. Runs at trace time
    using static PyTree metadata.

    Returns:
        Tuple ``(nr_spc, ni_spc)``, each of shape ``(n_aerospc, n_wl)``.
    """
    refract_lookup = {name.strip().upper(): idx for idx, name in enumerate(optics_table.refract_names)}
    indices: list[int] = []
    for spc_name, surr in zip(aero_table.species, aero_table.optic_surr):
        key = surr.strip().upper()
        if key not in refract_lookup:
            raise ValueError(
                f"Aerosol species {spc_name!r} references optical surrogate {surr!r} "
                f"not found in OpticsTable.refract_names={optics_table.refract_names!r}"
            )
        indices.append(refract_lookup[key])
    idx_arr = np.asarray(indices, dtype=np.int32)
    return optics_table.refract_real[idx_arr], optics_table.refract_imag[idx_arr]


def _resolve_angstrom_550_params(
    wl_eff: jax.Array,
) -> tuple[bool, int, int, float, float]:
    """Locate 550 nm bracketing wavelength indices and Angstrom constants.

    Matches ``AERO_PHOTDATA.F:INIT_AERO_DATA`` L350-380.
    """
    wl_np = np.asarray(wl_eff, dtype=np.float64)
    n_wl = int(wl_np.shape[0])
    if wl_np[0] >= 550.0:
        return False, 0, 0, 1.0, 0.0
    if wl_np[n_wl - 1] <= 550.0:
        return False, n_wl - 1, n_wl - 1, 1.0, 0.0
    for v in range(n_wl - 1):
        if wl_np[v] < 550.0 < wl_np[v + 1]:
            span = 1.0 / float(np.log(wl_np[v] / wl_np[v + 1]))
            log_ratio = float(np.log(wl_np[v] / 550.0))
            return True, v, v + 1, span, log_ratio
        if wl_np[v] == 550.0:
            return False, v, v, 1.0, 0.0
    return False, n_wl - 1, n_wl - 1, 1.0, 0.0


def fast_optics(
    nr: jax.Array,
    ni: jax.Array,
    wavelength_nm: jax.Array,
    dgn: jax.Array,
    sigma_g: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Differentiable port of CMAQ v6.0 ``AERO_PHOTDATA.F:FAST_OPTICS``.

    Computes dimensionless normalized extinction coefficient ``beta_ext``,
    normalized scattering coefficient ``beta_scat``, and asymmetry factor ``g``
    for lognormal aerosol modes under volume mixing. Multiply ``beta_ext`` and
    ``beta_scat`` by ``vol * (1e9 / wavelength_nm)`` to obtain physical optical
    coefficients in ``[m^-1]``.

    All inputs broadcast cleanly under NumPy/JAX rules.

    Args:
        nr: Real part of modal refractive index `[-]`.
        ni: Imaginary part of modal refractive index `[-]`.
        wavelength_nm: Effective wavelength `[nm]`.
        dgn: Wet number-distribution geometric mean diameter `[m]`.
        sigma_g: Geometric standard deviation `[-]` (clamped to ``[1.05, 2.0]``).

    Returns:
        Tuple ``(beta_ext, beta_scat, g)`` of broadcasted float64 arrays.
    """
    nr_f = jnp.asarray(nr, dtype=jnp.float64)
    ni_f = jnp.asarray(ni, dtype=jnp.float64)
    wl_f = jnp.asarray(wavelength_nm, dtype=jnp.float64)
    dgn_f = jnp.asarray(dgn, dtype=jnp.float64)
    sg_f = jnp.clip(jnp.asarray(sigma_g, dtype=jnp.float64), 1.05, 2.0)

    xlnsig = jnp.log(sg_f)
    xlnsig2 = xlnsig * xlnsig
    a = 0.5 / xlnsig2

    # Volume-median Mie parameter (AERO_PHOTDATA.F L1662-1664)
    wl_safe = jnp.where(wl_f > 0.0, wl_f, 550.0)
    alphv_raw = _SCALE * _CMAQ_PI * dgn_f * jnp.exp(3.0 * xlnsig2) / wl_safe
    alphv_pos = alphv_raw > 0.0
    alphv = jnp.where(alphv_pos, alphv_raw, 1.0)
    alphv2 = alphv * alphv
    alphv3 = alphv2 * alphv

    # Real refractive-index polynomials (AERO_PHOTDATA.F L1669-1705)
    nr1 = nr_f - 1.0
    nn = nr1 * nr1

    f1 = _F1A0 + _F1A1 * nr1
    f2 = (_F2A0 + _F2A1 * nr1) + (_F2A2 + _F2A3 * nr1) * nn
    f3 = (_F3A0 + _F3A1 * nr1) + (_F3A2 + _F3A3 * nr1) * nn

    fcorr = 1.0 - 0.136842 * (sg_f - 1.05)

    cext = f1 * fcorr
    cscat = cext
    b = f3 * _A_TWO
    alpha_i = f2
    bext = b
    bscat = b

    # Absorbing-particle adjustments and Penndorf small-particle limit (L1707-1779)
    ni_pos = ni_f > 0.0
    nr1_safe = jnp.where(jnp.abs(nr1) > 1.0e-12, nr1, 0.5)
    tau = jnp.where(ni_pos, ni_f / nr1_safe, 0.0)
    tt = tau * tau

    g1 = (_G1A0 + _G1A1 * tau) + (_G1A2 + _G1A3 * tau) * tt
    g2 = (_G2A0 + _G2A1 * tau) + (_G2A2 + _G2A3 * tau) * tt
    g3 = (_G3A0 + _G3A1 * tau) + (_G3A2 + _G3A3 * tau) * tt
    g4 = (_G4A0 + _G4A1 * tau) + _G4A2 * tt
    g5 = (_G5A0 + _G5A1 * tau) + _G5A2 * tt

    cext = jnp.where(ni_pos, cext * g1, cext)
    cscat = jnp.where(ni_pos, cscat * g2, cscat)
    bext = jnp.where(ni_pos, bext * g3, bext)
    bscat = jnp.where(ni_pos, bscat * g4, bscat)
    alpha_i = jnp.where(ni_pos, alpha_i * g5, alpha_i)

    # Penndorf (1962) small-particle coefficients (L1742-1777)
    xnr = nr_f
    xni = jnp.where(ni_pos, ni_f, 0.0)
    xnr2 = xnr * xnr
    xni2 = xni * xni
    xnri = xnr2 + xni2
    xnri2 = xnri * xnri
    xnrmi = xnr2 - xni2
    xri = xnr * xni
    xri2 = xri * xri
    xri36 = 36.0 * xri2
    xnx = xnri2 + xnrmi - 2.0
    xnx2 = xnx * xnx

    z1_raw = xnri2 + 4.0 * xnrmi + 4.0
    z1 = jnp.where(z1_raw > 1.0e-30, z1_raw, 1.0)
    z12 = z1 * z1
    z2_raw = 4.0 * xnri2 + 12.0 * xnrmi + 9.0
    z2 = jnp.where(z2_raw > 1.0e-30, z2_raw, 1.0)

    xc1 = 8.0 / (3.0 * z12)
    a1 = 24.0 * xri / z1
    a2 = (
        4.0 * xri / 15.0
        + 20.0 * xri / (3.0 * z2)
        + 4.8 * xri * (7.0 * xnri2 + 4.0 * (xnrmi - 5.0)) / z12
    )
    a3 = xc1 * (xnx2 - xri36)

    expfac2 = jnp.exp(2.0 * xlnsig2)
    expfac3 = jnp.exp(4.5 * xlnsig2)
    t1p1 = a1 + a2 * alphv2 * expfac2
    t2p1 = a3 * alphv3 * expfac3

    penn1 = jnp.where(ni_pos, _THREE_PI_TWO * (t1p1 + t2p1), 0.0)
    penn2 = jnp.where(ni_pos, _THREE_PI_TWO * t2p1, 0.0)

    # Normalized extinction & scattering (L1781-1830)
    alpha_i_safe = jnp.where(alpha_i > 1.0e-30, alpha_i, 1.0)
    x_alpha = alphv / alpha_i_safe
    logx = jnp.log(x_alpha)
    logx2 = logx * logx

    bpa_raw = bext + a
    bpa = jnp.where(bpa_raw > 1.0e-30, bpa_raw, 1.0)
    bbfac = bext * a / bpa
    efac_ext = jnp.exp(-bbfac * logx2)
    beta_ext = _THREE_PI_TWO * cext * jnp.sqrt(a / bpa) * efac_ext

    bspa_raw = bscat + a
    bspa = jnp.where(bspa_raw > 1.0e-30, bspa_raw, 1.0)
    efac_scat = jnp.exp(-1.1 * bbfac * logx2)
    beta_scat_ni = _THREE_PI_TWO * cscat * jnp.sqrt(a / bspa) * efac_scat

    # Small-particle absorption adjustment (L1812-1822)
    small_abs = ni_pos & (x_alpha < 0.13)
    fac1 = alphv + 0.6 * alphv2
    beta_ext = jnp.where(
        small_abs,
        jnp.maximum(beta_ext, beta_ext * fac1 + (1.0 - fac1) * penn1),
        beta_ext,
    )
    beta_scat_ni = jnp.where(
        small_abs,
        jnp.maximum(beta_scat_ni, beta_scat_ni * fac1 + (1.0 - fac1) * penn2),
        beta_scat_ni,
    )
    # Tyndall floor for highly absorbing small particles (L1828)
    beta_scat_ni = jnp.maximum(0.001 * beta_ext, beta_scat_ni)
    beta_scat = jnp.where(ni_pos, beta_scat_ni, beta_ext)

    # Large-sphere limits (Irvine, 1965; L1833-1851)
    mm1 = jnp.exp(0.5 * xlnsig2) / alphv
    large_scat = _THREE_PI_TWO * (8.652439e-1 + 1.501772e-1 * nr_f) * mm1
    large_ext = _THREE_PI_TWO * (2.0 * mm1)
    is_large = alphv >= 10.0
    beta_ext = jnp.where(is_large, jnp.maximum(beta_ext, large_ext), beta_ext)
    beta_scat = jnp.where(is_large, jnp.maximum(beta_scat, large_scat), beta_scat)

    # Asymmetry factor parametric fit (L1874-1918)
    x_alpha2 = x_alpha * x_alpha
    x_alpha3 = x_alpha2 * x_alpha

    small_g_2 = _XXA0 + _XXA1 * alphv + _XXA2 * alphv2 + _XXA3 * alphv3
    qqsum = jnp.maximum(0.0, _CXG0 + _CXG1 * alphv + _CXG2 * alphv2 + _CXG3 * alphv3)
    fac1_g = 1.052632 * (2.0 - sg_f)
    qqcorr = (1.0 - fac1_g) + fac1_g * qqsum
    small_g = small_g_2 * qqcorr

    large_g = _YYA0 + _YYA1 * x_alpha + _YYA2 * x_alpha2 + _YYA3 * x_alpha3
    vlarge_g = 1.124484 - 1.153869e-1 * nr_f

    g = jnp.where(alphv < 2.6, small_g, jnp.where(alphv < 100.0, large_g, vlarge_g))
    g = jnp.clip(g, -0.9999, 0.9999)

    beta_ext = jnp.where(alphv_pos, beta_ext, 0.0)
    beta_scat = jnp.where(alphv_pos, beta_scat, 0.0)
    g = jnp.where(alphv_pos, g, 0.0)
    return beta_ext, beta_scat, g


def compute_aero_optics(
    aero_table: AeroTable,
    optics_table: OpticsTable,
    aero_state: AeroState,
    dz: jax.Array,
    *,
    minchk: bool = True,
) -> AeroOpticsOutput:
    """Compute modal-summed inline aerosol optical properties for cells, columns, or 3D grids.

    Ports CMAQ v6.0 ``AERO_PHOTDATA.F:GET_AERO_DATA`` (volume mixing + ``FAST_OPTICS``)
    and ``PHOT_MOD.F:NEW_OPTICS`` / ``phot.F:TAU_AERO_550``.

    Supports arbitrary leading spatial dimensions ``(...)`` matching ``dz.shape``:
    - Single cell: ``dz.shape == ()``
    - Column: ``dz.shape == (nz,)`` -> ``aod_550`` has shape ``()``
    - 3D grid: ``dz.shape == (nz, ny, nx)`` -> ``aod_550`` has shape ``(ny, nx)``

    When all aerosol mass is zero (so every mode's wet third moment is at or
    below ``MIN_M3CONC``), ``tau_aero``, ``ssa_aero``, ``g_aero``, ``bext``,
    ``bscat``, ``ext_550``, and ``aod_550`` are exact zeros so downstream
    ``phot_column`` / ``phot_3d_step`` produces bitwise-identical J values to
    the aerosol-free (``tau_aero=None``) path.

    Args:
        aero_table: Static ``AeroTable`` with ``optic_surr`` mappings.
        optics_table: Parsed ``OpticsTable`` from ``PHOT_OPTICS.dat``.
        aero_state: Prognostic ``AeroState`` with ``mass: (..., n_aerospc, 3)``
            ``[ug m^-3]``, ``num: (..., 3)`` ``[# m^-3]``, ``srf: (..., 3)`` ``[m^2 m^-3]``.
        dz: Layer geometric thicknesses, shape ``(...,)`` ``[m]``.
        minchk: Enforce CMAQ ``conmin`` concentration floors (default ``True``,
            matching ``EXTRACT_AERO(CGRID, .TRUE.)``).

    Returns:
        :class:`AeroOpticsOutput` PyTree with layer ``(tau_aero, ssa_aero, g_aero,
        bext, bscat, ext_550)`` and column ``aod_550``.
    """
    dz_arr = jnp.asarray(dz, dtype=jnp.float64)
    nr_spc, ni_spc = _resolve_species_refract_indices(aero_table, optics_table)
    wl_eff = optics_table.wl_eff  # (n_wl,) [nm]
    inv_lambda = _SCALE / wl_eff  # (n_wl,) [1/m]

    # 1. Wet modal size distribution (EXTRACT_AERO + GETPAR(.FALSE.))
    params = getpar(aero_table, aero_state, wet=True, fixed_sg=False, minchk=minchk)

    # 2. Volume-weighted modal refractive indices across all non-tracer wet species
    mass_clean = sanitize_aero_mass(aero_table, aero_state.mass, minchk=minchk)
    m3_portion = jnp.where(
        aero_table.wet_mass_mask,
        mass_clean * aero_table.m3_factor[:, None],
        0.0,
    )  # (..., n_aerospc, 3)
    shell_m3 = jnp.sum(m3_portion, axis=-2)  # (..., 3)

    sum_nr = jnp.einsum("...sm,sw->...mw", m3_portion, nr_spc)  # (..., 3, n_wl)
    sum_ni = jnp.einsum("...sm,sw->...mw", m3_portion, ni_spc)  # (..., 3, n_wl)

    has_m3 = shell_m3 > 0.0
    shell_m3_safe = jnp.where(has_m3, shell_m3, 1.0)[..., None]
    nr = jnp.where(has_m3[..., None], sum_nr / shell_m3_safe, 1.53)
    ni = jnp.where(has_m3[..., None], sum_ni / shell_m3_safe, 0.01)

    # 3. Active mode volume (AERO_PHOTDATA.F L621-623: skip modes at MIN_M3CONC)
    active_mode = params.m3 > MIN_M3CONC  # (..., 3)
    vol = jnp.where(active_mode, params.vol, 0.0)  # (..., 3) [m^3 m^-3]
    dgn_safe = jnp.where(active_mode, params.dg, 1.0e-7)

    # 4. Modal optical properties via FAST_OPTICS
    bext_mode, bscat_mode, g_mode = fast_optics(
        nr,
        ni,
        wl_eff,
        dgn_safe[..., None],
        params.sigma_g[..., None],
    )  # (..., 3, n_wl)

    # 5. Sum across modes (AERO_PHOTDATA.F L806, L874-877)
    vfac = jnp.where(active_mode[..., None], vol[..., None] * inv_lambda, 0.0)
    bext_raw = jnp.sum(vfac * bext_mode, axis=-2)  # (..., n_wl) [1/m]
    bscat_raw = jnp.sum(vfac * bscat_mode, axis=-2)  # (..., n_wl) [1/m]
    g_sum = jnp.sum(vfac * bscat_mode * g_mode, axis=-2)  # (..., n_wl) [1/m]

    # Guard against tiny numerical negatives while preserving exact zero for zero-aerosol
    bext = jnp.maximum(bext_raw, 0.0)
    bscat = jnp.maximum(bscat_raw, 0.0)

    has_ext = bext > 0.0
    bext_safe = jnp.where(has_ext, bext, 1.0)
    has_scat = bscat > 0.0
    bscat_safe = jnp.where(has_scat, bscat, 1.0)

    dz_pos = jnp.maximum(dz_arr, 0.0)
    tau_aero = bext * dz_pos[..., None]
    ssa_aero = jnp.where(has_ext, jnp.clip(bscat / bext_safe, 0.0, 1.0), 0.0)
    g_aero = jnp.where(has_scat, jnp.clip(g_sum / bscat_safe, -0.9999, 0.9999), 0.0)

    # 6. 550 nm extinction via Angstrom interpolation (AERO_PHOTDATA.F L910-940)
    use_angstrom, iwl_lo, iwl_hi, ang_span, log_ang_ratio = _resolve_angstrom_550_params(wl_eff)
    if use_angstrom:
        ext_lo = bext[..., iwl_lo]
        ext_hi = bext[..., iwl_hi]
        has_550 = (ext_lo > 0.0) & (ext_hi > 0.0)
        ext_lo_s = jnp.where(has_550, ext_lo, 1.0)
        ext_hi_s = jnp.where(has_550, ext_hi, 1.0)
        ang_exp = -(jnp.log(ext_lo_s) - jnp.log(ext_hi_s)) * ang_span
        ext_550 = jnp.where(has_550, ext_lo_s * jnp.exp(ang_exp * log_ang_ratio), 0.0)
    else:
        ext_550 = bext[..., iwl_lo]

    # Column-integrated 550 nm AOD (phot.F L1068-1070)
    if dz_pos.ndim >= 1:
        aod_550 = jnp.sum(ext_550 * dz_pos, axis=0)
    else:
        aod_550 = ext_550 * dz_pos

    return AeroOpticsOutput(
        tau_aero=tau_aero,
        ssa_aero=ssa_aero,
        g_aero=g_aero,
        bext=bext,
        bscat=bscat,
        ext_550=ext_550,
        aod_550=aod_550,
    )


def compute_aero_optics_3d(
    aero_table: AeroTable,
    optics_table: OpticsTable,
    aero_state: AeroState,
    zf: jax.Array,
    *,
    minchk: bool = True,
    chunk_y: int | None = None,
    checkpoint_chunks: bool = False,
) -> AeroOpticsOutput:
    """Compute 3D ``(nz, ny, nx, n_wl)`` aerosol optics and ``(ny, nx)`` 550 nm AOD.

    Derives layer thicknesses ``dz`` from full-level (layer-top) heights ``zf``
    matching CMAQ ``phot.F`` L821-825 (``dz[0] = zf[0]``, ``dz[k] = zf[k] - zf[k-1]``).

    Args:
        aero_table: Static ``AeroTable``.
        optics_table: Parsed ``OpticsTable``.
        aero_state: 3D ``AeroState`` with leading shape ``(nz, ny, nx)``.
        zf: Full-level heights AGL, shape ``(nz, ny, nx)`` ``[m]``.
        minchk: Enforce CMAQ ``conmin`` concentration floors (default ``True``).
        chunk_y: Optional horizontal row chunk size along ``ny``. When
            ``1 <= chunk_y < ny``, scans chunks of ``chunk_y`` rows along ``y``
            (edge-padding any remainder) so reverse-mode / HVP peak intermediates
            scale with ``chunk_y`` instead of the full ``ny``.
        checkpoint_chunks: If ``True``, wrap each scanned ``y``-chunk (or the
            unchunked call when ``chunk_y`` is inactive) in ``jax.checkpoint``
            so intermediates are rematerialized during reverse-mode AD / HVP.

    Returns:
        :class:`AeroOpticsOutput` with ``tau_aero/ssa_aero/g_aero/bext/bscat`` of
        shape ``(nz, ny, nx, n_wl)``, ``ext_550`` of shape ``(nz, ny, nx)``, and
        ``aod_550`` of shape ``(ny, nx)``.
    """
    zf_arr = jnp.asarray(zf, dtype=jnp.float64)
    dz = jnp.concatenate([zf_arr[:1], zf_arr[1:] - zf_arr[:-1]], axis=0)
    nz, ny, nx = zf_arr.shape

    def _eval(a_st: AeroState, dz_in: jax.Array) -> AeroOpticsOutput:
        return compute_aero_optics(aero_table, optics_table, a_st, dz_in, minchk=minchk)

    if chunk_y is None:
        eval_fn = jax.checkpoint(_eval) if checkpoint_chunks else _eval
        return eval_fn(aero_state, dz)

    cy = int(chunk_y)
    if cy < 1:
        raise ValueError(f"chunk_y must be a positive integer or None, got {chunk_y}")
    if cy >= ny:
        eval_fn = jax.checkpoint(_eval) if checkpoint_chunks else _eval
        return eval_fn(aero_state, dz)

    n_chunks = (ny + cy - 1) // cy
    ny_pad = n_chunks * cy
    pad = ny_pad - ny

    def _chunk_axis1(arr: jax.Array) -> jax.Array:
        a = jnp.asarray(arr)
        if pad > 0:
            pad_w = tuple((0, pad) if d == 1 else (0, 0) for d in range(a.ndim))
            a = jnp.pad(a, pad_w, mode="edge")
        new_shape = (a.shape[0], n_chunks, cy) + a.shape[2:]
        return jnp.moveaxis(a.reshape(new_shape), 1, 0)

    aero_chunks = jax.tree_util.tree_map(_chunk_axis1, aero_state)
    dz_chunks = _chunk_axis1(dz)

    def _scan_body(_carry: None, chunk_in: tuple[AeroState, jax.Array]) -> tuple[None, AeroOpticsOutput]:
        a_c, dz_c = chunk_in
        return None, _eval(a_c, dz_c)

    if checkpoint_chunks:
        _scan_body = jax.checkpoint(_scan_body)

    _, out_chunks = jax.lax.scan(_scan_body, None, (aero_chunks, dz_chunks))

    def _unchunk_3d(arr: jax.Array) -> jax.Array:
        # (n_chunks, nz, cy, nx, ...) -> (nz, ny, nx, ...)
        merged = jnp.moveaxis(arr, 0, 1).reshape((nz, ny_pad, nx) + arr.shape[4:])
        return merged[:, :ny, ...]

    # aod_550: (n_chunks, cy, nx) -> (ny, nx)
    aod_550 = out_chunks.aod_550.reshape((ny_pad, nx))[:ny, :]

    return AeroOpticsOutput(
        tau_aero=_unchunk_3d(out_chunks.tau_aero),
        ssa_aero=_unchunk_3d(out_chunks.ssa_aero),
        g_aero=_unchunk_3d(out_chunks.g_aero),
        bext=_unchunk_3d(out_chunks.bext),
        bscat=_unchunk_3d(out_chunks.bscat),
        ext_550=_unchunk_3d(out_chunks.ext_550),
        aod_550=aod_550,
    )
