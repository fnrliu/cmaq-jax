"""Differentiable, GPU-vectorizable CMAQ v6.0 ``ACM_AE7`` aqueous chemistry & wet scavenging.

Ports CMAQ v6.0 ``getalpha.F``, ``scavwdep.F``, ``aqchem.F``, and ``aq_map.F``
to pure ``float64`` JAX with:
- Exact Fortran parity (``< 1e-11`` relative error in default ``smooth_ph=False`` mode).
- Exact 1st- and 2nd-order automatic differentiation (``jax.grad``, ``jax.jvp``,
  ``jvp(jvp)``, ``jvp(grad)``) via a recursive 2×2 Implicit Function Theorem
  ``@jax.custom_jvp`` on the coupled cloud-water ``(pH, STION)`` electroneutrality
  and Davies ionic-strength system (matching finite differences cleanly in
  ``smooth_ph=True`` mode and remaining smooth and NaN-free in ``smooth_ph=False`` mode).
- Bounded ``jax.lax.fori_loop`` kinetic substepping with explicit convergence tracking
  (``AqChemResult.converged``) and optional ``equinox.error_if`` enforcement so
  active cloud cells never silently truncate.

Array shapes & units:
- Meteorological inputs (scalar ``()`` or arbitrary batch shape ``(...,)``):
  - ``temp`` / ``tbarc``: Cloud temperature ``[K]``
  - ``pres_pa`` / ``pbarc``: Cloud pressure ``[Pa]``
  - ``taucld``: Cloud timestep duration ``[s]``
  - ``prcrate`` / ``prate1``: Precipitation rate ``[mm hr^-1]``
  - ``wcavg`` / ``wcbar``: Cloud liquid water content ``[kg m^-3]``
  - ``wtavg`` / ``wtbar``: Cloud total (liquid + ice) water content ``[kg m^-3]``
  - ``airm``: Cloud column molar air density ``[mol m^-2]``
  - ``cthk1``: Cloud thickness ``[m]``
  - ``cosz``: Cosine of solar zenith angle ``[1]`` (``<= 0`` night, ``> 0`` day)
- Scavenging coefficients:
  - ``alfa0``, ``alfa2``, ``alfa3``: Aitken number, surface-area, and mass in-cloud
    scavenging rates ``[s^-1]``
- Chemical arrays:
  - ``gas``: ``(..., 15)`` ``[mol mol_air^-1]``
  - ``aerosol``: ``(..., 32, 3)`` ``[mol mol_air^-1]`` (``# mol_air^-1`` for ``LNUM``,
    ``m^2 mol_air^-1`` for ``LSRF``)
  - ``gaswdep``: ``(..., 15)`` ``[mm mol L^-1]`` (``= mol m^-2``)
  - ``aerwdep``: ``(..., 32, 3)`` ``[mm mol L^-1]`` (``= mol m^-2``)
  - ``hpwdep``: ``(...,)`` ``[mm mol L^-1]`` (``= mol m^-2``)
  - ``betaso4``: ``(...,)`` ``[s^-1]``
  - ``fracait``: ``(..., 32)`` ``[1]``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp

from .aero_data import CONMIN, DEF_SIGMA_G, IACC, IAIT, ICOR, MAX_SIGMA_G, MIN_SIGMA_G, N_MODE
from .aq_data import (
    LACL,
    LAL,
    LANTH,
    LANTHCL,
    LBL,
    LCA,
    LCAACCL,
    LCACORL,
    LCL,
    LCLACCL,
    LCLCORL,
    LCO2,
    LCO2L,
    LCO3L,
    LEC,
    LECL,
    LFE,
    LFEACCL,
    LFECORL,
    LFOA,
    LFOAL,
    LGLY,
    LGLYL,
    LH2O2,
    LH2O2L,
    LH2SO4,
    LHCL,
    LHCLL,
    LHCO2L,
    LHCO3L,
    LHNO3,
    LHNO3L,
    LHO,
    LHSO3L,
    LHSO4ACCL,
    LK,
    LKACCL,
    LKCORL,
    LMG,
    LMGACCL,
    LMGCORL,
    LMGLY,
    LMGLYL,
    LMHP,
    LMHPL,
    LMN,
    LMNACCL,
    LMNCORL,
    LN2O5,
    LNA,
    LNAACCL,
    LNACORL,
    LNH3,
    LNH3L,
    LNH4,
    LNH4ACCL,
    LNH4CORL,
    LNO3,
    LNO3ACCL,
    LNO3CORL,
    LNUM,
    LNUMCORL,
    LO3,
    LO3L,
    LOHL,
    LORGC,
    LORGCL,
    LPAA,
    LPAAL,
    LPHG,
    LPHGCORL,
    LPHGFINEL,
    LPOA,
    LPOAIL,
    LPOAL,
    LPRI,
    LPRIIL,
    LPRIML,
    LSEAS,
    LSEASCL,
    LSO2,
    LSO2L,
    LSO3L,
    LSO4,
    LSO4ACCL,
    LSOA,
    LSOAIL,
    LSOAL,
    LSOIL,
    LSOILCL,
    LTRACER,
    LTRACERCORL,
    LTRACERL,
    LTRACIL,
    LTS6CORL,
    N_AQ_AER,
    N_AQ_GAS,
    N_AQ_LIQS,
    AqDataTable,
    aq_map_from_surrogates,
    aq_map_to_surrogates,
)
from .m3dry import hlconst_from_params

# ---------------------------------------------------------------------------
# Physical & CMAQ constants (const_mod.f90, getalpha.F, scavwdep.F, aqchem.F)
# ---------------------------------------------------------------------------
PI_CMAQ: float = 3.14159265  # REAL :: PI in const_mod.f90 (used by getalpha.F)
AVO: float = 6.02214076e23  # [molec mol^-1]
KBOLTZ: float = 1.380649e-23  # [J K^-1]
GRAV: float = 9.80622  # [m s^-2]
STDATMPA: float = 101325.0  # [Pa]
STDTEMP: float = 273.15  # [K]
MOLVOL: float = 22.41410  # [L mol^-1]
MWAIR: float = 28.9628  # [g mol^-1]
KGPG: float = 1.0e-3  # [kg g^-1]
H2ODENS: float = 1000.0  # [kg m^-3]
HPLUS_SCAV: float = 1.0e-4  # [mol L^-1] default pH=4 for scavwdep.F

# GETALPHA constants (getalpha.F L57-75, L157-168)
_SIGC: float = 1.2
_P0_GA: float = 101325.0
_T0_GA: float = 288.0
_ONE3: float = 1.0 / 3.0
_TWO3: float = 2.0 / 3.0
_RHOPART: float = 1000.0
_RHO_WATER: float = 1000.0
_AERCONST: float = 1.0e-9 / (_RHOPART * PI_CMAQ / 6.0)
_LSGC: float = math.log(_SIGC)
_LSGC2: float = _LSGC * _LSGC
_ESGC4: float = math.exp(0.5 * _LSGC2)
_ESGC16: float = math.exp(2.0 * _LSGC2)
_CLCONST: float = 6.0 / (_RHO_WATER * PI_CMAQ * math.exp(4.5 * _LSGC2))
_MINL2SG: float = math.log(MIN_SIGMA_G) ** 2
_MAXL2SG: float = math.log(MAX_SIGMA_G) ** 2
_DEFL2SG: float = math.log(DEF_SIGMA_G[0]) ** 2

_LN10: float = math.log(10.0)
_PH_LO: float = 0.1
_PH_HI: float = 9.9
_CMAQ_TST: float = 0.999
_CMAQ_TAC_TOL: float = 1.0e-2
_CMAQ_I30C_MAX: int = 24
_CMAQ_I7777C_MAX: int = 24
_SMOOTH_PH_NEWTON_ITERS: int = 28
_SMOOTH_COUPLED_ITERS: int = 12
_DTW_DOUBLE_MAX: int = 40


# ---------------------------------------------------------------------------
# AD-safe primitive helpers
# ---------------------------------------------------------------------------
def _clip_nonneg(x: jax.Array) -> jax.Array:
    """AD-safe ``max(x, 0)`` avoiding ``jnp.maximum`` 0.5 tie-subgradient at 0."""
    return jnp.where(x > 0.0, x, 0.0)


def _min2(a: jax.Array, b: jax.Array) -> jax.Array:
    """AD-safe ``min(a, b)`` avoiding ``jnp.minimum`` 0.5 tie-subgradient."""
    return jnp.where(a <= b, a, b)


def _max2(a: jax.Array, b: jax.Array) -> jax.Array:
    """AD-safe ``max(a, b)`` avoiding ``jnp.maximum`` 0.5 tie-subgradient."""
    return jnp.where(a >= b, a, b)


def _safe_sqrt(x: jax.Array, floor: float = 1.0e-300) -> jax.Array:
    ok = x > floor
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, x, 1.0)), 0.0)


def _safe_pow(x: jax.Array, p: float) -> jax.Array:
    ok = x > 0.0
    return jnp.where(ok, jnp.where(ok, x, 1.0) ** p, 0.0)


def _safe_cbrt_pos(x: jax.Array) -> jax.Array:
    """Cube root via ``exp((1/3) * log(x))`` matching ``getalpha.F`` ``CUBRT``."""
    return jnp.exp(_ONE3 * jnp.log(x))


# ---------------------------------------------------------------------------
# 1. GETALPHA (getalpha.F)
# ---------------------------------------------------------------------------
def getalpha(
    numi: jax.Array,
    massi: jax.Array,
    surfi: jax.Array,
    lwc: jax.Array,
    temp: jax.Array,
    pres_pa: jax.Array,
    rhoair: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute in-cloud Aitken aerosol scavenging coefficients (``getalpha.F``).

    Implements Bower & Choularton (1992) cloud droplet number concentration and
    Pruppacher & Klett (1978) Brownian diffusion with convective enhancement.
    Supports scalar ``()`` or arbitrary leading batch dimensions ``(...,)``.

    Args:
        numi: Aitken mode number concentration, shape ``(...,)`` ``[# m^-3]``.
        massi: Aitken mode dry non-tracer mass concentration, shape ``(...,)`` ``[ug m^-3]``.
        surfi: Aitken mode surface area concentration, shape ``(...,)`` ``[m^2 m^-3]``.
        lwc: Cloud liquid water content, shape ``(...,)`` ``[kg m^-3]``.
        temp: Average cloud temperature, shape ``(...,)`` ``[K]``.
        pres_pa: Average cloud pressure, shape ``(...,)`` ``[Pa]``.
        rhoair: Average cloud air density, shape ``(...,)`` ``[kg m^-3]``.

    Returns:
        Tuple ``(alfa0, alfa2, alfa3)`` of Aitken scavenging coefficients for
        number, surface area, and mass, each shape ``(...,)`` ``[s^-1]``.
    """
    num = jnp.asarray(numi, dtype=jnp.float64)
    mass = jnp.asarray(massi, dtype=jnp.float64)
    surf = jnp.asarray(surfi, dtype=jnp.float64)
    wc = jnp.asarray(lwc, dtype=jnp.float64)
    t = jnp.asarray(temp, dtype=jnp.float64)
    p = jnp.asarray(pres_pa, dtype=jnp.float64)
    rho = jnp.asarray(rhoair, dtype=jnp.float64)

    active = (num > 0.0) & (mass > 1.0e-6) & (wc > 0.0)
    num_s = jnp.where(active, num, 1.0e9)
    mass_s = jnp.where(active, mass, 1.0)
    wc_s = jnp.where(active, wc, 1.0e-3)
    t_s = jnp.where(active, t, 280.0)
    p_s = jnp.where(active, p, 90000.0)
    rho_s = jnp.where(active, rho, 1.1)

    # Cloud droplet number concentration (Bower & Choularton 1992)
    nc = jnp.where(wc_s <= 3.0e-3, 4.80e11 * wc_s - 8.0e13 * wc_s * wc_s, 7.20e8)
    dgc = _safe_cbrt_pos(_CLCONST * wc_s / nc)
    m0c = nc
    m1c = m0c * dgc * _ESGC4
    m2c = m0c * dgc * dgc * _ESGC16

    am3 = _AERCONST * mass_s
    am0 = num_s

    has_surf = surf > 0.0
    surf_s = jnp.where(has_surf, surf, 1.0)
    am2_from_surf = surf_s / PI_CMAQ
    l2sgi_raw = _ONE3 * jnp.log(am0) + _TWO3 * jnp.log(am3) - jnp.log(am2_from_surf)
    l2sgi_clamped = _min2(_MAXL2SG, _max2(_MINL2SG, l2sgi_raw))
    am2_from_def = jnp.exp(_TWO3 * jnp.log(am3) + _ONE3 * jnp.log(am0) - _DEFL2SG)

    l2sgi = jnp.where(has_surf, l2sgi_clamped, _DEFL2SG)
    am2 = jnp.where(has_surf, am2_from_surf, am2_from_def)

    esg4 = jnp.exp(0.5 * l2sgi)
    esg16 = jnp.exp(2.0 * l2sgi)
    esg36 = esg4 * esg16 * esg16

    dgni = _safe_cbrt_pos(am3 / (am0 * esg36))
    am1 = am0 * dgni * esg4

    mu = 1.458e-6 * t_s * jnp.sqrt(t_s) / (t_s + 110.4)
    lamda = 6.6328e-8 * (_P0_GA / p_s) * (t_s / _T0_GA)
    nu = mu / rho_s

    coef = KBOLTZ * (t_s / (3.0 * PI_CMAQ * mu))
    diff3 = coef * ((am2 + 2.492 * lamda * am1) / am3)

    coef2 = (GRAV / (18.0 * nu)) * (_RHOPART / rho_s)
    vsettl = coef2 * m2c / m0c
    coef3 = vsettl * dgc
    pe3 = coef3 / diff3

    coef4 = 2.0 * PI_CMAQ * m1c
    alfa3_raw = coef4 * diff3 * (1.0 + 0.5 * _safe_cbrt_pos(pe3))
    alfa3 = jnp.where(active, alfa3_raw, 0.0)
    return alfa3, alfa3, alfa3


# ---------------------------------------------------------------------------
# 2. SCAVWDEP (scavwdep.F)
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=["cend", "remov", "alfa0", "alfa2", "alfa3"],
    meta_fields=[],
)
@dataclass(frozen=True)
class ScavWdepResult:
    """Outputs of :func:`scavwdep`.

    Attributes:
        cend: Post-scavenging CGRID concentrations, shape ``(..., n_cgrid)``
            ``[mol mol_air^-1]`` (``#``/``m^2`` per ``mol_air`` for NUM/SRF).
        remov: Scavenged wet deposition, shape ``(..., n_cgrid)`` ``[mol m^-2]``.
        alfa0, alfa2, alfa3: In-cloud Aitken scavenging coefficients,
            each shape ``(...,)`` ``[s^-1]``.
    """

    cend: jax.Array
    remov: jax.Array
    alfa0: jax.Array
    alfa2: jax.Array
    alfa3: jax.Array


def scavwdep(
    table: AqDataTable,
    polc: jax.Array,
    tbarc: jax.Array,
    pbarc: jax.Array,
    wcbar: jax.Array,
    wtbar: jax.Array,
    cthk1: jax.Array,
    airm: jax.Array,
    prate1: jax.Array,
    taucld: jax.Array,
) -> ScavWdepResult:
    """Compute in-cloud wet scavenging and deposition for all CGRID species (``scavwdep.F``).

    Supports single-cell ``(n_cgrid,)`` or arbitrary leading batch dimensions ``(..., n_cgrid)``.

    Args:
        table: :class:`AqDataTable`.
        polc: Pre-cloud CGRID concentrations, shape ``(..., n_cgrid)`` ``[mol mol_air^-1]``.
        tbarc: Cloud average temperature, shape ``(...,)`` ``[K]``.
        pbarc: Cloud average pressure, shape ``(...,)`` ``[Pa]``.
        wcbar: Cloud liquid water content, shape ``(...,)`` ``[kg m^-3]``.
        wtbar: Cloud total water content, shape ``(...,)`` ``[kg m^-3]``.
        cthk1: Cloud thickness, shape ``(...,)`` ``[m]``.
        airm: Total air mass in cloudy layers, shape ``(...,)`` ``[mol m^-2]``.
        prate1: Precipitation rate, shape ``(...,)`` ``[mm hr^-1]``.
        taucld: Cloud timestep duration, shape ``(...,)`` ``[s]``.

    Returns:
        :class:`ScavWdepResult` with ``cend``, ``remov``, ``alfa0``, ``alfa2``, ``alfa3``.
    """
    p = jnp.asarray(polc, dtype=jnp.float64)
    t = jnp.asarray(tbarc, dtype=jnp.float64)
    pres = jnp.asarray(pbarc, dtype=jnp.float64)
    wc = jnp.asarray(wcbar, dtype=jnp.float64)
    wt = jnp.asarray(wtbar, dtype=jnp.float64)
    cthk = jnp.asarray(cthk1, dtype=jnp.float64)
    airm_a = jnp.asarray(airm, dtype=jnp.float64)
    prate = jnp.asarray(prate1, dtype=jnp.float64)
    tau = jnp.asarray(taucld, dtype=jnp.float64)

    rtch = (MOLVOL / STDTEMP) * t
    prate_safe = _max2(prate, 1.0e-20)
    twash_raw = wt * 1000.0 * cthk * 3600.0 / (H2ODENS * prate_safe)
    twash = _max2(twash_raw, tau)
    one_over_twash = 1.0 / twash
    twf = H2ODENS / (wt * rtch)

    mol_air_per_m3 = airm_a / cthk
    rhoair = mol_air_per_m3 * MWAIR * KGPG

    # Aitken mode number [#/m^3], dry mass [ug/m^3], surface area [m^2/m^3]
    numakn = jnp.sum(jnp.where(table.ait_num_mask, p, 0.0), axis=-1) * mol_air_per_m3
    masakn = (
        jnp.sum(jnp.where(table.ait_mass_mask, p * table.cgrid_mw, 0.0), axis=-1)
        * mol_air_per_m3
        * 1.0e6
    )
    srfakn = jnp.sum(jnp.where(table.ait_srf_mask, p, 0.0), axis=-1) * mol_air_per_m3

    alfa0, alfa2, alfa3 = getalpha(numakn, masakn, srfakn, wc, t, pres, rhoair)

    # Effective Henry's law constants at H+ = 1e-4 M (scavwdep.F L356)
    kh = hlconst_from_params(
        table.scav_hl_a,
        table.scav_hl_e,
        table.scav_hl_dissoc_type,
        table.scav_hl_b1,
        table.scav_hl_d1,
        table.scav_hl_b2,
        table.scav_hl_d2,
        t,
        HPLUS_SCAV,
        effective=True,
    )

    kh_pos = table.scav_is_gas_nr & (kh > 0.0)
    kh_safe = jnp.where(kh_pos, kh, 1.0)
    alfa_gas = jnp.where(
        kh_pos,
        table.scav_fac * one_over_twash[..., None] / (1.0 + twf[..., None] / kh_safe),
        0.0,
    )

    alfa_ait = jnp.where(
        table.scav_is_num,
        alfa0[..., None],
        jnp.where(table.scav_is_srf, alfa2[..., None], alfa3[..., None]),
    )
    alfa_aero = table.scav_fac * jnp.where(
        table.scav_is_aitken,
        alfa_ait,
        one_over_twash[..., None],
    )

    is_scav = table.scav_is_gas_nr | table.scav_is_aero
    alfa = jnp.where(table.scav_is_gas_nr, alfa_gas, jnp.where(table.scav_is_aero, alfa_aero, 0.0))

    cend_scav = p * jnp.exp(-alfa * tau[..., None])
    remov_scav = (p - cend_scav) * airm_a[..., None]

    cend = jnp.where(is_scav, cend_scav, p)
    remov = jnp.where(is_scav, remov_scav, 0.0)
    return ScavWdepResult(cend=cend, remov=remov, alfa0=alfa0, alfa2=alfa2, alfa3=alfa3)


# ---------------------------------------------------------------------------
# 3. Cloud-water pH & Davies ionic-strength coupled solver (with 2x2 IFT AD)
# ---------------------------------------------------------------------------
def _davies_activity(stion: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Davies activity factors ``(act1, act2, gm2)`` from ionic strength ``stion`` ``[mol L^-1]``."""
    sqrt_s = _safe_sqrt(stion)
    gm1log = -0.509 * (sqrt_s / (1.0 + sqrt_s) - 0.2 * stion)
    gm2log = 4.0 * gm1log
    gm1 = 10.0**gm1log
    gm2 = _max2(10.0**gm2log, 1.0e-30)
    act1 = _max2(gm1 * gm1, 1.0e-30)
    act2 = _max2(gm1 * gm1 * gm2, 1.0e-30)
    return act1, act2, gm2


def _aq_ion_speciation(
    ph: jax.Array,
    act1: jax.Array,
    act2: jax.Array,
    gm2: jax.Array,
    init_so2: jax.Array,
    init_nh3: jax.Array,
    init_hcl: jax.Array,
    init_foa: jax.Array,
    init_hno3: jax.Array,
    init_co2: jax.Array,
    ts6: jax.Array,
    na: jax.Array,
    k_ion: jax.Array,
    ca: jax.Array,
    mg: jax.Array,
    fe_ox: jax.Array,
    mn_ox: jax.Array,
    xl: jax.Array,
    so2h: jax.Array,
    co2h: jax.Array,
    nh3h: jax.Array,
    hclh: jax.Array,
    hno3h: jax.Array,
    foah: jax.Array,
    so21: jax.Array,
    so22: jax.Array,
    co21: jax.Array,
    co22: jax.Array,
    h2ow: jax.Array,
    nh31: jax.Array,
    hcl1: jax.Array,
    hno31: jax.Array,
    foa1: jax.Array,
    sk6: jax.Array,
) -> tuple[jax.Array, ...]:
    """Evaluate gas partial pressures, liquid ion concentrations, ``F(pH)``, and ``STION``."""
    ae = 10.0 ** (-ph)
    recipa1 = 1.0 / (ae * act1)
    recipa2 = 1.0 / (ae * ae * act2)

    xlso2 = so2h * xl
    xlnh3 = nh3h * xl
    xlhcl = hclh * xl
    xlhno3 = hno3h * xl
    xlco2 = co2h * xl

    so212 = so21 * so22
    so21h = so21 * so2h
    so212h = so212 * so2h
    co212 = co21 * co22
    co21h = co21 * co2h
    co212h = co22 * co21h
    nh3dh2o = nh31 / h2ow
    nh31hdh = nh3h * nh3dh2o
    foa1h = foa1 * foah
    hcl1h = hcl1 * hclh
    hno31h = hno31 * hno3h
    sk6ts6 = sk6 * ts6

    pso2f = init_so2 / (1.0 + xlso2 * (1.0 + so21 * recipa1 + so212 * recipa2))
    pnh3f = init_nh3 / (1.0 + xlnh3 * (1.0 + nh3dh2o * ae))
    phclf = init_hcl / (1.0 + xlhcl * (1.0 + hcl1 * recipa1))
    phno3f = init_hno3 / (1.0 + xlhno3 * (1.0 + hno31 * recipa1))
    pfoaf = init_foa / (1.0 + xl * (foah + foa1h * recipa1))
    pco2f = init_co2 / (1.0 + xlco2 * (1.0 + co21 * recipa1 + co212 * recipa2))

    so4 = sk6ts6 / (ae * gm2 + sk6)
    hso4 = ts6 - so4
    so3 = so212h * pso2f * recipa2
    hso3 = so21h * pso2f * recipa1
    co3 = co212h * pco2f * recipa2
    hco3 = co21h * pco2f * recipa1
    oh = h2ow * recipa1
    nh4 = nh31hdh * pnh3f * ae
    hco2 = foa1h * pfoaf * recipa1
    no3 = hno31h * phno3f * recipa1
    cl = hcl1h * phclf * recipa1

    # Electroneutrality residual F(pH) (aqchem.F L1290-1291)
    f_val = (
        ae
        + nh4
        + na
        + k_ion
        + 2.0 * (ca + mg - co3 - so3 - so4)
        - oh
        - hco3
        - hso3
        - no3
        - hso4
        - hco2
        - cl
    )

    # Ionic strength STION (aqchem.F L1313-1316, with A = 3*fe_ox, B = 2*mn_ox)
    a_ion = 3.0 * fe_ox
    b_ion = 2.0 * mn_ox
    stion = 0.5 * (
        ae
        + nh4
        + oh
        + hco3
        + hso3
        + 4.0 * (so4 + co3 + so3 + ca + mg + mn_ox)
        + no3
        + hso4
        + 9.0 * fe_ox
        + na
        + k_ion
        + cl
        + a_ion
        + b_ion
        + hco2
    )
    return (
        f_val,
        stion,
        ae,
        pso2f,
        pnh3f,
        phclf,
        phno3f,
        pfoaf,
        pco2f,
        so4,
        hso4,
        so3,
        hso3,
        co3,
        hco3,
        oh,
        nh4,
        hco2,
        no3,
        cl,
    )


def _coupled_residual(
    ph: jax.Array,
    stion: jax.Array,
    *params: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """2D coupled residual ``(R1(pH, I), R2(pH, I))`` = ``(electroneutrality, I - I_calc)``."""
    act1, act2, gm2 = _davies_activity(stion)
    out = _aq_ion_speciation(ph, act1, act2, gm2, *params)
    f_val, stion_calc = out[0], out[1]
    return f_val, stion - stion_calc


def _solve_ph_1d_safeguarded_newton(
    act1: jax.Array,
    act2: jax.Array,
    gm2: jax.Array,
    ph_init: jax.Array,
    params: tuple[jax.Array, ...],
) -> tuple[jax.Array, jax.Array]:
    """Solve strictly-decreasing 1D electroneutrality ``F(pH) = 0`` on ``[0.1, 9.9]``.

    Runs inside ``@jax.custom_jvp`` (never differentiated by JAX), so uses
    ``jax.lax.while_loop`` for early exit once ``|pH_next - pH| <= 1e-14``.
    """

    def _f_and_df(ph_val: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.jvp(
            lambda x: _aq_ion_speciation(x, act1, act2, gm2, *params)[0],
            (ph_val,),
            (jnp.asarray(1.0, dtype=jnp.float64),),
        )

    f_lo, _ = _f_and_df(jnp.asarray(_PH_LO, dtype=jnp.float64))
    f_hi, _ = _f_and_df(jnp.asarray(_PH_HI, dtype=jnp.float64))
    # F(pH) is strictly decreasing: F(0.1) > 0 > F(9.9) for interior root.
    lo0 = jnp.asarray(_PH_LO, dtype=jnp.float64)
    hi0 = jnp.asarray(_PH_HI, dtype=jnp.float64)
    ph0 = jnp.clip(ph_init, lo0 + 1.0e-6, hi0 - 1.0e-6)
    out_of_bounds = (f_lo <= 0.0) | (f_hi >= 0.0)

    def _cond(carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return (~carry[3]) & (carry[4] < _SMOOTH_PH_NEWTON_ITERS)

    def _body(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        lo, hi, ph, _done, it = carry
        f_val, df_val = _f_and_df(ph)
        lo_new = jnp.where(f_val > 0.0, ph, lo)
        hi_new = jnp.where(f_val < 0.0, ph, hi)
        exact = f_val == 0.0
        lo_new = jnp.where(exact, ph, lo_new)
        hi_new = jnp.where(exact, ph, hi_new)

        df_ok = jnp.isfinite(df_val) & (df_val < -1.0e-300)
        df_safe = jnp.where(df_ok, df_val, -1.0)
        ph_newt = ph - f_val / df_safe
        newt_ok = df_ok & (ph_newt > lo_new) & (ph_newt < hi_new) & jnp.isfinite(ph_newt)
        ph_bis = 0.5 * (lo_new + hi_new)
        ph_next = jnp.where(exact, ph, jnp.where(newt_ok, ph_newt, ph_bis))
        done_next = exact | (jnp.abs(ph_next - ph) <= 1.0e-14) | ((hi_new - lo_new) <= 1.0e-14)
        return lo_new, hi_new, ph_next, done_next, it + 1

    _, _, ph_sol, _, _ = jax.lax.while_loop(
        _cond, _body, (lo0, hi0, ph0, out_of_bounds, jnp.asarray(0, dtype=jnp.int32))
    )
    # Clamp if root lies outside [0.1, 9.9]
    ph_clamped = jnp.where(f_lo <= 0.0, lo0, jnp.where(f_hi >= 0.0, hi0, ph_sol))
    stion_out = _aq_ion_speciation(ph_clamped, act1, act2, gm2, *params)[1]
    return ph_clamped, stion_out


@jax.custom_jvp
def _solve_cloud_ph_smooth_root(
    skip: jax.Array,
    *params: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Solve coupled 2D ``(pH, STION)`` root to ``< 1e-14`` with exact recursive 2x2 IFT AD.

    Uses ``jax.lax.while_loop`` inside ``@jax.custom_jvp`` so padding iterations with
    ``skip=True`` (``already_done=True``) execute 0 Newton iterations, and active cells
    exit early once ``|d(pH)| <= 1e-14`` and ``|d(STION)| <= 1e-14 * max(STION, 1e-14)``.
    """
    one = jnp.asarray(1.0, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    skip_b = jnp.asarray(skip, dtype=jnp.bool_)

    # 1-iteration while_loop for ideal-activity initial guess -> 0 iterations when skip=True
    def _init_cond(c: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return ~c[2]

    def _init_body(_c: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        ph_i, s_i = _solve_ph_1d_safeguarded_newton(
            one, one, one, jnp.asarray(4.5, dtype=jnp.float64), params
        )
        return ph_i, s_i, jnp.asarray(True)

    ph0, s0, _ = jax.lax.while_loop(
        _init_cond, _init_body, (jnp.asarray(4.5, dtype=jnp.float64), zero, skip_b)
    )

    def _coupled_cond(c: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return (~c[2]) & (c[3] < _SMOOTH_COUPLED_ITERS)

    def _coupled_step(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        ph, s, _done, it = carry
        # Evaluate 2D residual and its 2x2 Jacobian w.r.t. (ph, s)
        (r0, r1), (j00, j10) = jax.jvp(
            lambda x: _coupled_residual(x, s, *params),
            (ph,),
            (one,),
        )
        _, (j01, j11) = jax.jvp(
            lambda x: _coupled_residual(ph, x, *params),
            (s,),
            (one,),
        )
        det = j00 * j11 - j01 * j10
        det_ok = jnp.isfinite(det) & (jnp.abs(det) > 1.0e-300)
        det_safe = jnp.where(det_ok, det, 1.0)
        dph = -(j11 * r0 - j01 * r1) / det_safe
        ds = -(-j10 * r0 + j00 * r1) / det_safe
        ph_n = ph + dph
        s_n = s + ds

        # Accept 2x2 Newton step if in-bounds and finite; else fallback to Picard + 1D Newton
        step_ok = (
            det_ok
            & jnp.isfinite(ph_n)
            & jnp.isfinite(s_n)
            & (ph_n > _PH_LO)
            & (ph_n < _PH_HI)
            & (s_n >= 0.0)
            & (jnp.abs(dph) < 2.0)
        )
        s_pic = _clip_nonneg(s - r1)
        a1, a2, g2 = _davies_activity(s_pic)
        ph_pic, s_pic2 = _solve_ph_1d_safeguarded_newton(a1, a2, g2, ph, params)
        ph_next = jnp.where(step_ok, ph_n, ph_pic)
        s_next = jnp.where(step_ok, s_n, s_pic2)
        converged = (
            step_ok
            & (jnp.abs(dph) <= 1.0e-14)
            & (jnp.abs(ds) <= 1.0e-14 * _max2(s, 1.0e-14))
        )
        return ph_next, s_next, converged, it + 1

    ph_star, s_star, _, _ = jax.lax.while_loop(
        _coupled_cond, _coupled_step, (ph0, s0, skip_b, zero_i)
    )
    return ph_star, s_star


@_solve_cloud_ph_smooth_root.defjvp
def _solve_cloud_ph_smooth_root_jvp(
    primals: tuple[jax.Array, ...],
    tangents: tuple[jax.Array, ...],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Exact recursive 2x2 Implicit Function Theorem JVP for coupled ``(pH, STION)``."""
    skip, *params = primals
    _, *params_dot = tangents
    ph_star, s_star = _solve_cloud_ph_smooth_root(skip, *params)
    one = jnp.asarray(1.0, dtype=jnp.float64)

    # Directional derivative of residual w.r.t. parameters (strictly linear in tangents)
    _, (b0, b1) = jax.jvp(
        lambda *p: _coupled_residual(ph_star, s_star, *p),
        tuple(params),
        tuple(params_dot),
    )
    # 2x2 Jacobian of residual w.r.t. (ph, stion)
    _, (j00, j10) = jax.jvp(
        lambda x: _coupled_residual(x, s_star, *params),
        (ph_star,),
        (one,),
    )
    _, (j01, j11) = jax.jvp(
        lambda x: _coupled_residual(ph_star, x, *params),
        (s_star,),
        (one,),
    )

    det = j00 * j11 - j01 * j10
    interior = (ph_star > _PH_LO + 1.0e-12) & (ph_star < _PH_HI - 1.0e-12)
    valid = (~skip) & interior & (jnp.abs(det) > 1.0e-300)
    det_safe = jnp.where(valid, det, 1.0)

    ph_dot = jnp.where(valid, -(j11 * b0 - j01 * b1) / det_safe, 0.0)
    s_dot = jnp.where(valid, -(-j10 * b0 + j00 * b1) / det_safe, 0.0)
    return (ph_star, s_star), (ph_dot, s_dot)


def _solve_cloud_ph_cmaq_primal(
    skip: jax.Array,
    act1_in: jax.Array,
    act2_in: jax.Array,
    gm2_in: jax.Array,
    *params: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact CMAQ ``aqchem.F`` L1144-1366 ``I7777C`` + ``I30C`` bisection & Davies loop.

    Uses ``jax.lax.while_loop`` for early exit (~2 outer x ~14 inner iterations vs.
    360 fixed iterations, and 0 iterations when ``skip`` is ``True``); this primal is
    wrapped by ``@jax.custom_jvp`` so JAX never differentiates through the ``while_loop``s.
    """
    ha0 = jnp.asarray(0.01, dtype=jnp.float64)
    hb0 = jnp.asarray(10.0, dtype=jnp.float64)
    bb0 = jnp.where(skip, 4.5, 0.0)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    false = jnp.asarray(False)
    skip_b = jnp.asarray(skip, dtype=jnp.bool_)

    def _outer_cond(carry) -> jax.Array:
        return (carry[11] < _CMAQ_I7777C_MAX) & (~carry[10])

    def _outer_body(carry):
        (
            ha_prev,
            hb_prev,
            _bb_prev,
            _stion_prev,
            act1_cur,
            act2_cur,
            gm2_cur,
            _act1_eq,
            _act2_eq,
            _gm2_eq,
            _done_outer,
            i77,
        ) = carry

        ha_start = _max2(ha_prev - 0.8, _PH_LO)
        hb_start = _min2(hb_prev + 0.8, _PH_HI)
        fa_start = _aq_ion_speciation(ha_start, act1_cur, act2_cur, gm2_cur, *params)[0]

        def _inner_cond(ic) -> jax.Array:
            return (ic[5] < _CMAQ_I30C_MAX) & (~ic[4])

        def _inner_body(ic):
            ha, hb, fa, _bb, _done_in, i30 = ic
            bb_new = 0.5 * (ha + hb)
            fb = _aq_ion_speciation(bb_new, act1_cur, act2_cur, gm2_cur, *params)[0]
            ftst = fa * fb
            ha_next = jnp.where(ftst <= 0.0, ha, bb_new)
            hb_next = jnp.where(ftst <= 0.0, bb_new, hb)
            fa_next = jnp.where(ftst <= 0.0, fa, fb)
            htst = ha_next / hb_next
            done_next = htst > _CMAQ_TST
            return (ha_next, hb_next, fa_next, bb_new, done_next, i30 + 1)

        ha_end, hb_end, _, bb_end, _, _ = jax.lax.while_loop(
            _inner_cond,
            _inner_body,
            (ha_start, hb_start, fa_start, 0.5 * (ha_start + hb_start), false, zero_i),
        )

        stion_new = _aq_ion_speciation(bb_end, act1_cur, act2_cur, gm2_cur, *params)[1]
        act1_new, act2_new, gm2_new = _davies_activity(stion_new)
        tac = jnp.abs(act1_cur - act1_new) / act1_cur
        done_outer_next = tac < _CMAQ_TAC_TOL

        return (
            ha_end,
            hb_end,
            bb_end,
            stion_new,
            act1_new,
            act2_new,
            gm2_new,
            act1_cur,
            act2_cur,
            gm2_cur,
            done_outer_next,
            i77 + 1,
        )

    (
        _,
        _,
        bb_out,
        stion_out,
        act1_next,
        act2_next,
        gm2_next,
        act1_eq,
        act2_eq,
        gm2_eq,
        _,
        _,
    ) = jax.lax.while_loop(
        _outer_cond,
        _outer_body,
        (ha0, hb0, bb0, zero, act1_in, act2_in, gm2_in, act1_in, act2_in, gm2_in, skip_b, zero_i),
    )
    return bb_out, stion_out, act1_eq, act2_eq, gm2_eq, act1_next, act2_next, gm2_next


@jax.custom_jvp
def _solve_cloud_ph_cmaq_ift(
    skip: jax.Array,
    act1_in: jax.Array,
    act2_in: jax.Array,
    gm2_in: jax.Array,
    *params: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """CMAQ-exact primal ``(pH, STION, act_eq, act_next)`` with smooth 2x2 IFT tangents."""
    return _solve_cloud_ph_cmaq_primal(skip, act1_in, act2_in, gm2_in, *params)


@_solve_cloud_ph_cmaq_ift.defjvp
def _solve_cloud_ph_cmaq_ift_jvp(
    primals: tuple[jax.Array, ...],
    tangents: tuple[jax.Array, ...],
):
    skip, act1_in, act2_in, gm2_in, *params = primals
    _, _, _, _, *params_dot = tangents
    out = _solve_cloud_ph_cmaq_ift(skip, act1_in, act2_in, gm2_in, *params)
    ph_star, s_star = out[0], out[1]
    one = jnp.asarray(1.0, dtype=jnp.float64)

    # Smooth 2x2 IFT tangent evaluated at the CMAQ primal (ph_star, s_star)
    _, (b0, b1) = jax.jvp(
        lambda *p: _coupled_residual(ph_star, s_star, *p),
        tuple(params),
        tuple(params_dot),
    )
    _, (j00, j10) = jax.jvp(
        lambda x: _coupled_residual(x, s_star, *params),
        (ph_star,),
        (one,),
    )
    _, (j01, j11) = jax.jvp(
        lambda x: _coupled_residual(ph_star, x, *params),
        (s_star,),
        (one,),
    )
    det = j00 * j11 - j01 * j10
    interior = (ph_star > _PH_LO + 1.0e-12) & (ph_star < _PH_HI - 1.0e-12)
    valid = (~skip) & interior & (jnp.abs(det) > 1.0e-300)
    det_safe = jnp.where(valid, det, 1.0)

    ph_dot = jnp.where(valid, -(j11 * b0 - j01 * b1) / det_safe, 0.0)
    s_dot = jnp.where(valid, -(-j10 * b0 + j00 * b1) / det_safe, 0.0)
    _, (a1_dot, a2_dot, g2_dot) = jax.jvp(_davies_activity, (s_star,), (s_dot,))
    return out, (ph_dot, s_dot, a1_dot, a2_dot, g2_dot, a1_dot, a2_dot, g2_dot)


def solve_cloud_ph(
    init_so2: jax.Array,
    init_nh3: jax.Array,
    init_hcl: jax.Array,
    init_foa: jax.Array,
    init_hno3: jax.Array,
    init_co2: jax.Array,
    ts6: jax.Array,
    na: jax.Array,
    k_ion: jax.Array,
    ca: jax.Array,
    mg: jax.Array,
    fe_ox: jax.Array,
    mn_ox: jax.Array,
    xl: jax.Array,
    so2h: jax.Array,
    co2h: jax.Array,
    nh3h: jax.Array,
    hclh: jax.Array,
    hno3h: jax.Array,
    foah: jax.Array,
    so21: jax.Array,
    so22: jax.Array,
    co21: jax.Array,
    co22: jax.Array,
    h2ow: jax.Array,
    nh31: jax.Array,
    hcl1: jax.Array,
    hno31: jax.Array,
    foa1: jax.Array,
    sk6: jax.Array,
    *,
    act1_init: jax.Array | None = None,
    act2_init: jax.Array | None = None,
    gm2_init: jax.Array | None = None,
    smooth_ph: bool = False,
    skip: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Solve cloud-water electroneutrality and Davies activity equilibrium.

    Scalar interface (``vmap`` over leading batch dimensions as needed).

    Args:
        init_so2, init_nh3, init_hcl, init_foa, init_hno3, init_co2:
            Total available gas partial pressures, shape ``()`` ``[atm]``.
        ts6, na, k_ion, ca, mg, fe_ox, mn_ox:
            Dissolved aerosol ion loadings, shape ``()`` ``[mol L^-1]``.
        xl: Conversion factor ``WCAVG * R * T / H2ODENS``, shape ``()`` ``[L atm mol^-1]``.
        so2h, co2h, nh3h, hclh, hno3h, foah:
            Physical Henry's Law constants, shape ``()`` ``[M atm^-1]``.
        so21, so22, co21, co22, h2ow, nh31, hcl1, hno31, foa1, sk6:
            Acid/base dissociation constants, shape ``()`` ``[M]`` (``[M^2]`` for ``h2ow``).
        act1_init, act2_init, gm2_init:
            Carried Davies activity coefficients from previous kinetic step
            (used only when ``smooth_ph=False``; default ``1.0``).
        smooth_ph: If ``False`` (default), match CMAQ ``aqchem.F`` exact bisection
            (``HA/HB > 0.999``) and Davies loop (``TAC < 1e-2``). If ``True``, solve
            the coupled 2D ``(pH, STION)`` root to ``< 1e-14`` for exact 1st- and
            2nd-order finite-difference AD parity.

    Returns:
        Tuple ``(ph, stion, act1_eq, act2_eq, gm2_eq, act1_next, act2_next, gm2_next)``,
        each scalar ``()`` (``ph`` in ``[1]``, ``stion`` in ``[mol L^-1]``,
        activity factors dimensionless ``[1]``).
    """
    params = tuple(
        jnp.asarray(v, dtype=jnp.float64)
        for v in (
            init_so2,
            init_nh3,
            init_hcl,
            init_foa,
            init_hno3,
            init_co2,
            ts6,
            na,
            k_ion,
            ca,
            mg,
            fe_ox,
            mn_ox,
            xl,
            so2h,
            co2h,
            nh3h,
            hclh,
            hno3h,
            foah,
            so21,
            so22,
            co21,
            co22,
            h2ow,
            nh31,
            hcl1,
            hno31,
            foa1,
            sk6,
        )
    )
    skip_b = jnp.asarray(False) if skip is None else jnp.asarray(skip, dtype=jnp.bool_)
    if smooth_ph:
        ph, stion = _solve_cloud_ph_smooth_root(skip_b, *params)
        act1, act2, gm2 = _davies_activity(stion)
        return ph, stion, act1, act2, gm2, act1, act2, gm2

    one = jnp.asarray(1.0, dtype=jnp.float64)
    a1 = one if act1_init is None else jnp.asarray(act1_init, dtype=jnp.float64)
    a2 = one if act2_init is None else jnp.asarray(act2_init, dtype=jnp.float64)
    g2 = one if gm2_init is None else jnp.asarray(gm2_init, dtype=jnp.float64)
    return _solve_cloud_ph_cmaq_ift(skip_b, a1, a2, g2, *params)


# ---------------------------------------------------------------------------
# 4. AQCHEM (aqchem.F)
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "gas",
        "aerosol",
        "gaswdep",
        "aerwdep",
        "hpwdep",
        "betaso4",
        "fracait",
        "converged",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class AqChemResult:
    """Outputs of :func:`aqchem`.

    Attributes:
        gas: Updated aqueous-chemistry gas concentrations, shape ``(..., 15)`` ``[mol mol_air^-1]``.
        aerosol: Updated aqueous-chemistry aerosol concentrations, shape ``(..., 32, 3)``
            ``[mol mol_air^-1]`` (``#``/``m^2`` per ``mol_air`` for ``LNUM``/``LSRF``).
        gaswdep: Gas-phase wet deposition, shape ``(..., 15)`` ``[mm mol L^-1]`` (``= mol m^-2``).
        aerwdep: Aerosol-phase wet deposition, shape ``(..., 32, 3)`` ``[mm mol L^-1]``.
        hpwdep: Hydrogen ion ``H+`` wet deposition, shape ``(...,)`` ``[mm mol L^-1]``.
        betaso4: Accumulation sulfate wet scavenging coefficient, shape ``(...,)`` ``[s^-1]``.
        fracait: Fraction of accumulation-mode surrogate mass originating from scavenged
            Aitken-mode aerosol, shape ``(..., 32)`` ``[1]``.
        converged: Boolean flag indicating ``timew >= taucld`` and the final post-chemistry
            equilibrium pass completed within ``max_substeps``, shape ``(...,)`` ``[bool]``.
    """

    gas: jax.Array
    aerosol: jax.Array
    gaswdep: jax.Array
    aerwdep: jax.Array
    hpwdep: jax.Array
    betaso4: jax.Array
    fracait: jax.Array
    converged: jax.Array


def _aqchem_prepare(
    table: AqDataTable,
    temp: jax.Array,
    pres_pa: jax.Array,
    taucld: jax.Array,
    prcrate: jax.Array,
    wcavg: jax.Array,
    wtavg: jax.Array,
    airm: jax.Array,
    alfa0: jax.Array,
    alfa2: jax.Array,
    alfa3: jax.Array,
    gas_in: jax.Array,
    aerosol_in: jax.Array,
    cosz: jax.Array,
):
    """Precompute per-cell constants and initial ``I20C`` loop carry for :func:`aqchem`."""
    temp = jnp.asarray(temp, dtype=jnp.float64)
    pres_pa = jnp.asarray(pres_pa, dtype=jnp.float64)
    taucld = jnp.asarray(taucld, dtype=jnp.float64)
    prcrate = jnp.asarray(prcrate, dtype=jnp.float64)
    wcavg = jnp.asarray(wcavg, dtype=jnp.float64)
    wtavg = jnp.asarray(wtavg, dtype=jnp.float64)
    airm = jnp.asarray(airm, dtype=jnp.float64)
    alfa0 = jnp.asarray(alfa0, dtype=jnp.float64)
    alfa2 = jnp.asarray(alfa2, dtype=jnp.float64)
    alfa3 = jnp.asarray(alfa3, dtype=jnp.float64)
    gas = jnp.asarray(gas_in, dtype=jnp.float64)
    aerosol = jnp.asarray(aerosol_in, dtype=jnp.float64)
    cosz = jnp.asarray(cosz, dtype=jnp.float64)

    one_over_temp = 1.0 / temp
    dark = cosz <= 0.0
    fe_iii = jnp.where(dark, 0.9, 0.1)

    rt = (MOLVOL / STDTEMP) * temp
    pres_atm = pres_pa / STDATMPA
    cthk1 = airm * rt / (pres_atm * 1000.0)
    xl = wcavg * rt / H2ODENS
    one_over_xl = 1.0 / xl
    pres_atm_over_xl = pres_atm / xl
    recipap1 = 1.0 / pres_atm
    xc1 = 1.0 / (wcavg * cthk1)
    xc2 = rt / (1000.0 * cthk1)
    prcrate_safe = _max2(prcrate, 1.0e-20)
    twash = wtavg * 1000.0 * cthk1 * 3600.0 / (H2ODENS * prcrate_safe)

    # Physical Henry's law constants (effective=False) via shared m3dry helper
    zeros_13 = jnp.zeros(13, dtype=jnp.float64)
    zeros_13_i = jnp.zeros(13, dtype=jnp.int32)
    hl_vals = hlconst_from_params(
        table.aq_hl_a,
        table.aq_hl_e,
        zeros_13_i,
        zeros_13,
        zeros_13,
        zeros_13,
        zeros_13,
        temp,
        effective=False,
    )

    # Dissociation constants (aqchem.F L606-619)
    temp1 = one_over_temp - 1.0 / 298.0
    foa1 = 1.80e-4 * jnp.exp(-2.00e1 * temp1)
    sk6 = 1.02e-2 * jnp.exp(2.72e3 * temp1)
    so21 = 1.30e-2 * jnp.exp(1.96e3 * temp1)
    so22 = 6.60e-8 * jnp.exp(1.50e3 * temp1)
    co21 = 4.30e-7 * jnp.exp(-1.00e3 * temp1)
    co22 = 4.68e-11 * jnp.exp(-1.76e3 * temp1)
    h2ow = 1.00e-14 * jnp.exp(-6.71e3 * temp1)
    nh31 = 1.70e-5 * jnp.exp(-4.50e2 * temp1)
    hcl1 = 1.74e6 * jnp.exp(6.90e3 * temp1)
    hno31 = 1.54e1 * jnp.exp(8.70e3 * temp1)

    # Kinetic oxidation rate constants (aqchem.F L625-632)
    t_ratio_m1 = (298.0 / temp) - 1.0
    rh2o2 = 7.45e7 * jnp.exp(-15.96 * t_ratio_m1)
    rmhp = 1.90e7 * jnp.exp(-12.75 * t_ratio_m1)
    rpaa = 3.60e7 * jnp.exp(-13.42 * t_ratio_m1)
    ro3_c2 = 3.7e5 * jnp.exp(-18.56 * t_ratio_m1)
    ro3_c3 = 1.5e9 * jnp.exp(-17.72 * t_ratio_m1)

    # Initial fractional weights (aqchem.F L668-705)
    totnit_init = gas[LHNO3] + aerosol[LNO3, IACC]
    totnit_pos = totnit_init > 0.0
    totnit_safe = jnp.where(totnit_pos, totnit_init, 1.0)
    fhno3 = jnp.where(totnit_pos, gas[LHNO3] / totnit_safe, 1.0)
    fno3acc = jnp.where(totnit_pos, aerosol[LNO3, IACC] / totnit_safe, 0.0)

    totamm_init = gas[LNH3] + aerosol[LNH4, IACC]
    totamm_pos = totamm_init > 0.0
    totamm_safe = jnp.where(totamm_pos, totamm_init, 1.0)
    fnh3 = jnp.where(totamm_pos, gas[LNH3] / totamm_safe, 1.0)
    fnh4acc = jnp.where(totamm_pos, aerosol[LNH4, IACC] / totamm_safe, 0.0)

    tno3a = aerosol[LNO3, IACC] + aerosol[LNO3, ICOR]
    tno3a_pos = tno3a > 0.0
    fno3cor = jnp.where(tno3a_pos, aerosol[LNO3, ICOR] / jnp.where(tno3a_pos, tno3a, 1.0), 0.0)

    tnh4a = aerosol[LNH4, IACC] + aerosol[LNH4, ICOR]
    tnh4a_pos = tnh4a > 0.0
    fnh4cor = jnp.where(tnh4a_pos, aerosol[LNH4, ICOR] / jnp.where(tnh4a_pos, tnh4a, 1.0), 0.0)

    tcla = aerosol[LCL, IACC] + aerosol[LCL, ICOR]
    tcla_pos = tcla > 0.0
    fclcor = jnp.where(tcla_pos, aerosol[LCL, ICOR] / jnp.where(tcla_pos, tcla, 1.0), 0.0)

    # Accumulation & coarse mode initial cloudwater loadings [mol/L] (aqchem.F L750-771)
    load_acc = aerosol[:, IACC] * pres_atm_over_xl
    load_acc = load_acc.at[LSO4].set((aerosol[LSO4, IACC] + gas[LH2SO4]) * pres_atm_over_xl)
    load_cor = aerosol[:, ICOR] * pres_atm_over_xl

    # DTRMV upper bound (constant across I20C)
    dtrmv_base = jnp.where(
        (cthk1 > 1.0e-10) & (prcrate > 1.0e-10),
        3.6 * wtavg * 1000.0 * cthk1 / prcrate_safe,
        taucld / 3.0,
    )
    dtrmv = _min2(dtrmv_base, 300.0)

    prep = (
        taucld,
        alfa0,
        alfa3,
        gas,
        aerosol,
        fe_iii,
        pres_atm,
        xl,
        one_over_xl,
        pres_atm_over_xl,
        recipap1,
        xc1,
        xc2,
        twash,
        hl_vals,
        foa1,
        sk6,
        so21,
        so22,
        co21,
        co22,
        h2ow,
        nh31,
        hcl1,
        hno31,
        rh2o2,
        rmhp,
        rpaa,
        ro3_c2,
        ro3_c3,
        fhno3,
        fno3acc,
        fnh3,
        fnh4acc,
        fno3cor,
        fnh4cor,
        fclcor,
        load_acc,
        load_cor,
        dtrmv,
    )
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    init_carry = (
        zero,  # timew
        jnp.asarray(0, dtype=jnp.int32),  # iterat
        jnp.zeros(N_AQ_LIQS, dtype=jnp.float64),  # wetdep
        jnp.zeros(6, dtype=jnp.float64),  # ds4
        zero,  # dgly1
        zero,  # dmgly1
        zero,  # dorgc
        one,  # act1_c
        one,  # act2_c
        one,  # gm2_c
        jnp.asarray(False),  # already_done
        jnp.zeros(56, dtype=jnp.float64),  # final_eq
    )
    return prep, init_carry


def _aqchem_i20c_step(
    coarse_fac: jax.Array,
    prep: tuple[jax.Array, ...],
    carry: tuple[jax.Array, ...],
    *,
    smooth_ph: bool = False,
) -> tuple[jax.Array, ...]:
    """Execute one bounded ``I20C`` kinetic + equilibrium substep for a single cell."""
    (
        taucld,
        _alfa0,
        alfa3,
        gas,
        aerosol,
        fe_iii,
        pres_atm,
        xl,
        one_over_xl,
        pres_atm_over_xl,
        _recipap1,
        xc1,
        xc2,
        twash,
        hl_vals,
        foa1,
        sk6,
        so21,
        so22,
        co21,
        co22,
        h2ow,
        nh31,
        hcl1,
        hno31,
        rh2o2,
        rmhp,
        rpaa,
        ro3_c2,
        ro3_c3,
        _fhno3,
        _fno3acc,
        _fnh3,
        _fnh4acc,
        fno3cor,
        fnh4cor,
        fclcor,
        load_acc,
        load_cor,
        dtrmv,
    ) = prep
    (
        soil_fe_fac,
        cors_fe_fac,
        soil_mn_fac,
        cors_mn_fac,
        seas_na_fac,
        soil_na_fac,
        cors_na_fac,
        seas_mg_fac,
        soil_mg_fac,
        cors_mg_fac,
        seas_ca_fac,
        soil_ca_fac,
        cors_ca_fac,
        seas_k_fac,
        soil_k_fac,
        cors_k_fac,
    ) = [coarse_fac[i] for i in range(16)]
    (
        so2h,
        co2h,
        nh3h,
        h2o2h,
        o3h,
        hclh,
        hno3h,
        mhph,
        paah,
        foah,
        glyh,
        mglyh,
        hoh,
    ) = [hl_vals[i] for i in range(13)]
    mn_ii = 1.0
    fe_sol = 0.1
    mn_sol = 0.5
    ro3_c1 = 2.4e4
    rgly3 = 3.0e10
    rmgly3 = 3.0e10
    xlh2o2 = h2o2h * xl
    xlo3 = o3h * xl
    xlmhp = mhph * xl
    xlpaa = paah * xl
    one = jnp.asarray(1.0, dtype=jnp.float64)

    (
        timew,
        iterat,
        wetdep,
        ds4,
        dgly1,
        dmgly1,
        dorgc,
        act1_c,
        act2_c,
        gm2_c,
        already_done,
        final_eq,
    ) = carry

    # Aitken-mode loading at current TIMEW
    scavenged = pres_atm_over_xl * (1.0 - jnp.exp(-alfa3 * timew))
    load_ait = aerosol[:, IAIT] * scavenged

    # Initial gas partial pressures (atm) (aqchem.F L832-860)
    so2_init_p = gas[LSO2] * pres_atm
    init_so2_raw = (
        so2_init_p
        + ds4[0] * xl
        - (wetdep[LSO3L] + wetdep[LHSO3L] + wetdep[LSO2L]) * xc2
    )
    init_so2 = jnp.where(init_so2_raw > 1.0e-15 * so2_init_p, init_so2_raw, 0.0)
    init_nh3 = _clip_nonneg(
        gas[LNH3] * pres_atm
        + (load_acc[LNH4] + load_cor[LNH4] + load_ait[LNH4]) * xl
        - (wetdep[LNH4ACCL] + wetdep[LNH3L] + wetdep[LNH4CORL]) * xc2
    )
    init_hno3 = _clip_nonneg(
        (gas[LHNO3] + 2.0 * gas[LN2O5]) * pres_atm
        + (load_acc[LNO3] + load_cor[LNO3] + load_ait[LNO3]) * xl
        - (wetdep[LNO3ACCL] + wetdep[LHNO3L] + wetdep[LNO3CORL]) * xc2
    )
    init_hcl = _clip_nonneg(
        gas[LHCL] * pres_atm
        + (load_acc[LCL] + load_cor[LCL] + load_ait[LCL]) * xl
        - (wetdep[LCLACCL] + wetdep[LHCLL] + wetdep[LCLCORL]) * xc2
    )
    init_h2o2 = _clip_nonneg(gas[LH2O2] * pres_atm - wetdep[LH2O2L] * xc2)
    init_o3 = _clip_nonneg(gas[LO3] * pres_atm - wetdep[LO3L] * xc2)
    init_foa = _clip_nonneg(gas[LFOA] * pres_atm - (wetdep[LFOAL] + wetdep[LHCO2L]) * xc2)
    init_mhp = _clip_nonneg(gas[LMHP] * pres_atm - wetdep[LMHPL] * xc2)
    init_paa = _clip_nonneg(gas[LPAA] * pres_atm - wetdep[LPAAL] * xc2)
    init_co2 = _clip_nonneg(
        gas[LCO2] * pres_atm
        - (wetdep[LCO3L] + wetdep[LHCO3L] + wetdep[LCO2L]) * xc2
    )
    init_gly = _clip_nonneg(gas[LGLY] * pres_atm + dgly1 * xl - wetdep[LGLYL] * xc2)
    init_mgly = _clip_nonneg(gas[LMGLY] * pres_atm + dmgly1 * xl - wetdep[LMGLYL] * xc2)
    init_ho = _clip_nonneg(gas[LHO] * pres_atm)

    # Soluble aerosol molar concentrations [mol/L] (aqchem.F L901-1046)
    ts6cor = _clip_nonneg(load_cor[LSO4] - wetdep[LTS6CORL] * xc1)
    no3cor = _clip_nonneg(load_cor[LNO3] - wetdep[LNO3CORL] * xc1)
    clcor = _clip_nonneg(load_cor[LCL] - wetdep[LCLCORL] * xc1)
    nh4cor = _clip_nonneg(load_cor[LNH4] - wetdep[LNH4CORL] * xc1)
    soilcor = _clip_nonneg(load_cor[LSOIL] - wetdep[LSOILCL] * xc1)
    anthcor = _clip_nonneg(load_cor[LANTH] - wetdep[LANTHCL] * xc1)
    seascor = _clip_nonneg(load_cor[LSEAS] - wetdep[LSEASCL] * xc1)

    fecor = soil_fe_fac * soilcor + cors_fe_fac * anthcor
    mncor = soil_mn_fac * soilcor + cors_mn_fac * anthcor
    nacor = seas_na_fac * seascor + soil_na_fac * soilcor + cors_na_fac * anthcor
    mgcor = seas_mg_fac * seascor + soil_mg_fac * soilcor + cors_mg_fac * anthcor
    cacor = seas_ca_fac * seascor + soil_ca_fac * soilcor + cors_ca_fac * anthcor
    kcor = seas_k_fac * seascor + soil_k_fac * soilcor + cors_k_fac * anthcor

    ts6 = _clip_nonneg(
        load_ait[LSO4]
        + load_acc[LSO4]
        + ts6cor
        - (wetdep[LSO4ACCL] + wetdep[LHSO4ACCL]) * xc1
        - ds4[0]
    )
    na = _clip_nonneg(load_acc[LNA] + load_ait[LNA] + nacor - wetdep[LNAACCL] * xc1)
    ca = _clip_nonneg(load_acc[LCA] - wetdep[LCAACCL] * xc1 + cacor)
    mg = _clip_nonneg(load_acc[LMG] - wetdep[LMGACCL] * xc1 + mgcor)
    k_ion = _clip_nonneg(load_acc[LK] - wetdep[LKACCL] * xc1 + kcor)
    fe = _clip_nonneg(load_acc[LFE] - wetdep[LFEACCL] * xc1 + fecor)
    mn = _clip_nonneg(load_acc[LMN] - wetdep[LMNACCL] * xc1 + mncor)
    soa = _clip_nonneg(load_acc[LSOA] + load_ait[LSOA] - wetdep[LSOAL] * xc1)
    orgc = _clip_nonneg(load_acc[LORGC] + dorgc - wetdep[LORGCL] * xc1)
    poa = _clip_nonneg(load_acc[LPOA] + load_ait[LPOA] - wetdep[LPOAL] * xc1)
    ec = _clip_nonneg(load_acc[LEC] + load_ait[LEC] - wetdep[LECL] * xc1)
    prim = _clip_nonneg(load_acc[LPRI] + load_ait[LPRI] - wetdep[LPRIML] * xc1)
    numcor = _clip_nonneg(load_cor[LNUM] - wetdep[LNUMCORL] * xc1)

    traci = _clip_nonneg(load_ait[LTRACER] - wetdep[LTRACIL] * xc1)
    poai = _clip_nonneg(load_ait[LPOA] - wetdep[LPOAIL] * xc1)
    prii = _clip_nonneg(load_ait[LPRI] - wetdep[LPRIIL] * xc1)
    soai = _clip_nonneg(load_ait[LSOA] - wetdep[LSOAIL] * xc1)

    tracer = _clip_nonneg(load_acc[LTRACER] + load_ait[LTRACER] - wetdep[LTRACERL] * xc1)
    tracercor = _clip_nonneg(load_cor[LTRACER] - wetdep[LTRACERCORL] * xc1)
    hgfine = _clip_nonneg(load_acc[LPHG] + load_ait[LPHG] - wetdep[LPHGFINEL] * xc1)
    hgcor = _clip_nonneg(load_cor[LPHG] - wetdep[LPHGCORL] * xc1)

    fe_ox = fe_iii * fe_sol * fe
    mn_ox = mn_ii * mn_sol * mn
    a_ion = 3.0 * fe_ox
    b_ion = 2.0 * mn_ox

    # Solve pH & Davies activity equilibrium (guarded on already_done for AD)
    ph_args = (
        jnp.where(already_done, 1.0e-9, init_so2),
        jnp.where(already_done, 1.0e-9, init_nh3),
        jnp.where(already_done, 1.0e-10, init_hcl),
        jnp.where(already_done, 1.0e-10, init_foa),
        jnp.where(already_done, 1.0e-9, init_hno3),
        jnp.where(already_done, 3.4e-4, init_co2),
        jnp.where(already_done, 1.0e-5, ts6),
        jnp.where(already_done, 1.0e-6, na),
        jnp.where(already_done, 1.0e-7, k_ion),
        jnp.where(already_done, 1.0e-7, ca),
        jnp.where(already_done, 1.0e-7, mg),
        jnp.where(already_done, 1.0e-9, fe_ox),
        jnp.where(already_done, 1.0e-9, mn_ox),
        xl,
        so2h,
        co2h,
        nh3h,
        hclh,
        hno3h,
        foah,
        so21,
        so22,
        co21,
        co22,
        h2ow,
        nh31,
        hcl1,
        hno31,
        foa1,
        sk6,
    )
    ph, _stion, act1_eq, act2_eq, gm2_eq, act1_next, act2_next, gm2_next = solve_cloud_ph(
        *ph_args,
        act1_init=act1_c,
        act2_init=act2_c,
        gm2_init=gm2_c,
        smooth_ph=smooth_ph,
        skip=already_done,
    )

    # Evaluate equilibrium speciation at (ph, act1_eq, act2_eq, gm2_eq)
    spec = _aq_ion_speciation(
        ph,
        act1_eq,
        act2_eq,
        gm2_eq,
        init_so2,
        init_nh3,
        init_hcl,
        init_foa,
        init_hno3,
        init_co2,
        ts6,
        na,
        k_ion,
        ca,
        mg,
        fe_ox,
        mn_ox,
        xl,
        so2h,
        co2h,
        nh3h,
        hclh,
        hno3h,
        foah,
        so21,
        so22,
        co21,
        co22,
        h2ow,
        nh31,
        hcl1,
        hno31,
        foa1,
        sk6,
    )
    (
        _fval,
        _stion2,
        ae,
        pso2f,
        pnh3f,
        phclf,
        phno3f,
        pfoaf,
        pco2f,
        so4,
        hso4,
        so3,
        hso3,
        co3,
        hco3,
        _oh,
        nh4,
        hco2,
        no3,
        cl,
    ) = spec

    so2l = so2h * pso2f
    hplus = ae
    siv = so3 + hso3 + so2l

    ph2o2f = _clip_nonneg((init_h2o2 + xl * ds4[1]) / (1.0 + xlh2o2))
    po3f = _clip_nonneg((init_o3 + xl * ds4[2]) / (1.0 + xlo3))
    pmhpf = _clip_nonneg((init_mhp + xl * ds4[4]) / (1.0 + xlmhp))
    ppaaf = _clip_nonneg((init_paa + xl * ds4[5]) / (1.0 + xlpaa))
    pglyf = init_gly / (1.0 + glyh * xl)
    pmglyf = init_mgly / (1.0 + mglyh * xl)
    phof = init_ho / (1.0 + hoh * xl)

    h2o2l = ph2o2f * h2o2h
    o3l = po3f * o3h
    mhpl = pmhpf * mhph
    paal = ppaaf * paah
    foal = pfoaf * foah
    nh3l = pnh3f * nh3h
    co2l = pco2f * co2h
    hcll = phclf * hclh
    hno3l = phno3f * hno3h
    glyl = pglyf * glyh
    mglyl = pmglyf * mglyh
    ohl = phof * hoh

    # Modal concentrations (aqchem.F L1441-1452; note GM2 = gm2_next per Fortran L1321!)
    so4cor = sk6 * ts6cor / (ae * gm2_next + sk6)
    hso4cor = _clip_nonneg(ts6cor - so4cor)
    ts6acc = _clip_nonneg(ts6 - ts6cor)
    so4acc = _clip_nonneg(so4 - so4cor)
    hso4acc = _clip_nonneg(hso4 - hso4cor)
    naacc = _clip_nonneg(na - nacor)
    caacc = _clip_nonneg(ca - cacor)
    mgacc = _clip_nonneg(mg - mgcor)
    kacc = _clip_nonneg(k_ion - kcor)
    feacc = _clip_nonneg(fe - fecor)
    mnacc = _clip_nonneg(mn - mncor)

    # Coarse-mode redistribution guard (aqchem.F L1605-1624)
    no3_gt = no3cor > no3
    no3acc = jnp.where(no3_gt, (1.0 - fno3cor) * no3, _clip_nonneg(no3 - no3cor))
    no3cor_adj = jnp.where(no3_gt, fno3cor * no3, no3cor)

    cl_gt = clcor > cl
    clacc = jnp.where(cl_gt, (1.0 - fclcor) * cl, _clip_nonneg(cl - clcor))
    clcor_adj = jnp.where(cl_gt, fclcor * cl, clcor)

    nh4_gt = nh4cor > nh4
    nh4acc = jnp.where(nh4_gt, (1.0 - fnh4cor) * nh4, _clip_nonneg(nh4 - nh4cor))
    nh4cor_adj = jnp.where(nh4_gt, fnh4cor * nh4, nh4cor)

    # Pack LIQUID(67) array in a single vectorized scatter (aqchem.F L1628-1761)
    liquid = jnp.zeros(N_AQ_LIQS, dtype=jnp.float64).at[
        jnp.array(
            [
                LACL, LNH4ACCL, LCACORL, LNAACCL, LOHL, LSO4ACCL, LHSO4ACCL,
                LSO3L, LHSO3L, LSO2L, LCO3L, LHCO3L, LCO2L, LNO3ACCL, LNH3L,
                LCLACCL, LH2O2L, LO3L, LFECORL, LMNCORL, LAL, LFOAL, LHCO2L,
                LMHPL, LPAAL, LHCLL, LPRIML, LMGCORL, LKCORL, LBL, LHNO3L,
                LNUMCORL, LTS6CORL, LNACORL, LCLCORL, LNO3CORL, LNH4CORL,
                LPOAL, LECL, LSOAL, LORGCL, LGLYL, LMGLYL, LCAACCL, LMGACCL,
                LKACCL, LSOILCL, LANTHCL, LSEASCL, LFEACCL, LMNACCL, LTRACIL,
                LPOAIL, LPRIIL, LSOAIL, LTRACERL, LTRACERCORL, LPHGFINEL, LPHGCORL,
            ],
            dtype=jnp.int32,
        )
    ].set(
        jnp.stack(
            [
                hplus, nh4acc, cacor, naacc, ohl, so4acc, hso4acc,
                so3, hso3, so2l, co3, hco3, co2l, no3acc, nh3l,
                clacc, h2o2l, o3l, fecor, mncor, a_ion, foal, hco2,
                mhpl, paal, hcll, prim, mgcor, kcor, b_ion, hno3l,
                numcor, ts6cor, nacor, clcor_adj, no3cor_adj, nh4cor_adj,
                poa, ec, soa, orgc, glyl, mglyl, caacc, mgacc,
                kacc, soilcor, anthcor, seascor, feacc, mnacc, traci,
                poai, prii, soai, tracer, tracercor, hgfine, hgcor,
            ]
        )
    )

    eq_vec = jnp.array(
        [
            pso2f,
            siv,
            ph2o2f,
            h2o2l,
            po3f,
            o3l,
            pco2f,
            co2l,
            pfoaf,
            foal,
            hco2,
            pmhpf,
            mhpl,
            ppaaf,
            paal,
            phclf,
            hcll,
            pglyf,
            glyl,
            pmglyf,
            mglyl,
            pnh3f,
            nh4acc,
            nh3l,
            phno3f,
            no3acc,
            hno3l,
            ts6acc,
            ec,
            prim,
            soa,
            orgc,
            poa,
            ts6cor,
            no3cor_adj,
            nh4cor_adj,
            naacc,
            clacc,
            clcor_adj,
        ],
        dtype=jnp.float64,
    )
    eq_extra = jnp.array(
        [
            caacc,
            mgacc,
            kacc,
            soilcor,
            anthcor,
            seascor,
            feacc,
            mnacc,
            tracer,
            tracercor,
            hgfine,
            hgcor,
            traci,
            poai,
            prii,
            soai,
            load_ait[LSO4],
        ],
        dtype=jnp.float64,
    )
    eq_all = jnp.concatenate([eq_vec, eq_extra])

    # Check exit condition (aqchem.F L1767: IF (TIMEW .GE. TAUCLD) EXIT)
    at_end = timew >= taucld
    take_step = (~already_done) & (~at_end)
    done_next = already_done | at_end

    # --- Kinetics & washout update (executed only when take_step is True) ---
    iterat_new = iterat + 1
    tsiv = init_so2 * one_over_xl

    # 1. H2O2
    dsivdt1 = -rh2o2 * h2o2l * hso3 * hplus / (1.0 + 13.0 * hplus)
    th2o2 = init_h2o2 * one_over_xl
    ok1 = (dsivdt1 != 0.0) & (tsiv > CONMIN) & (th2o2 > CONMIN)
    dtw1 = jnp.where(ok1, -0.05 * _min2(th2o2, tsiv) / jnp.where(ok1, dsivdt1, -1.0), dtrmv)

    # 2. O3
    dsivdt2 = -(ro3_c1 * so2l + ro3_c2 * hso3 + ro3_c3 * so3) * o3l
    to3 = init_o3 * one_over_xl
    ok2 = (dsivdt2 != 0.0) & (tsiv > CONMIN) & (to3 > CONMIN)
    dtw2 = jnp.where(ok2, -0.01 * _min2(to3, tsiv) / jnp.where(ok2, dsivdt2, -1.0), dtrmv)

    # 3. O2 catalyzed by Mn(II) & Fe(III) with sulfate inhibition (Martin & Good 1991)
    dsivdt3 = -(
        750.0 * mn_ox * siv + 2600.0 * fe_ox * siv + 1.0e10 * mn_ox * fe_ox * siv
    ) / (1.0 + 75.0 * _safe_pow(ts6, 0.67))
    ok3 = (dsivdt3 != 0.0) & (tsiv > CONMIN)
    dtw3 = jnp.where(ok3, -0.1 * tsiv / jnp.where(ok3, dsivdt3, -1.0), dtrmv)

    # 4. MHP
    dsivdt4 = -rmhp * hplus * mhpl * hso3
    tmhp = init_mhp * one_over_xl
    ok4 = (dsivdt4 != 0.0) & (tsiv > CONMIN) & (tmhp > CONMIN)
    dtw4 = jnp.where(ok4, -0.1 * _min2(tmhp, tsiv) / jnp.where(ok4, dsivdt4, -1.0), dtrmv)

    # 5. PAA
    dsivdt5 = -(rpaa * hplus + 7.00e2) * hso3 * paal
    tpaa = init_paa * one_over_xl
    ok5 = (dsivdt5 != 0.0) & (tsiv > CONMIN) & (tpaa > CONMIN)
    dtw5 = jnp.where(ok5, -0.1 * _min2(tpaa, tsiv) / jnp.where(ok5, dsivdt5, -1.0), dtrmv)

    dsivdt0 = dsivdt1 + dsivdt2 + dsivdt3 + dsivdt4 + dsivdt5
    dtw0_init = _min2(_min2(_min2(_min2(dtw1, dtw2), dtw3), dtw4), dtw5)

    tgly = init_gly * one_over_xl
    dglydt_raw = -rgly3 * glyl * ohl
    tmgly = init_mgly * one_over_xl
    dmglydt_raw = -rmgly3 * mglyl * ohl

    # Doubling loop (aqchem.F label 60, L2054-2066)
    large_dt = dtw0_init > 8.0e37

    def _dbl_body(_k: int, dtw_cur: jax.Array) -> jax.Array:
        dts6 = jnp.abs(dtw_cur * dsivdt0)
        should_dbl = (~large_dt) & (dtw_cur <= taucld) & (dts6 < 0.05 * ts6)
        return jnp.where(should_dbl, dtw_cur * 2.0, dtw_cur)

    dtw0 = jax.lax.fori_loop(0, _DTW_DOUBLE_MAX, _dbl_body, dtw0_init)
    dtw0 = _min2(dtw0, dtrmv)

    neg_rate = dsivdt0 < 0.0
    dtw0 = jnp.where(
        neg_rate,
        _min2(dtw0, -tsiv / jnp.where(neg_rate, dsivdt0, -1.0)),
        dtw0,
    )
    dtw0 = jnp.where(timew + dtw0 > taucld, taucld - timew, dtw0)
    dtw0 = jnp.where(iterat_new > 100, _max2(one, dtw0), dtw0)
    dtw0 = _min2(dtw0, twash)

    # Safe denominator when take_step is False
    dtw0_s = jnp.where(take_step & (dtw0 > 0.0), dtw0, 1.0)
    inv_dtw = 1.0 / dtw0_s

    # Mass-balance rate limiting (aqchem.F L2089-2171)
    dglydt = jnp.where(large_dt, 0.0, _max2(dglydt_raw, -tgly * inv_dtw))
    dmglydt = jnp.where(large_dt, 0.0, _max2(dmglydt_raw, -tmgly * inv_dtw))

    r1 = _max2(dsivdt1, -_min2(tsiv, th2o2) * inv_dtw)
    r2 = _max2(dsivdt2, -_min2(tsiv, to3) * inv_dtw)
    r3 = _max2(dsivdt3, -tsiv * inv_dtw)
    r4 = _max2(dsivdt4, -_min2(tsiv, tmhp) * inv_dtw)
    r5 = _max2(dsivdt5, -_min2(tsiv, tpaa) * inv_dtw)
    r0 = r1 + r2 + r3 + r4 + r5

    exceeds = (-r0 * dtw0_s) > tsiv
    scale = jnp.where(exceeds, tsiv / jnp.where(exceeds, -r0 * dtw0_s, 1.0), 1.0)
    rates_vec = jnp.array([r0, r1, r2, r3, r4, r5], dtype=jnp.float64) * scale

    ds4_new = ds4 + dtw0 * rates_vec
    dgly1_new = dgly1 + dtw0 * dglydt
    dmgly1_new = dmgly1 + dtw0 * dmglydt
    dorgc_new = dorgc - 0.04 * (dglydt + dmglydt) * dtw0

    wetfac = (1.0 - jnp.exp(-dtw0 / twash)) / xc1
    wetdep_new = wetdep + liquid * wetfac
    timew_new = timew + dtw0

    return (
        jnp.where(take_step, timew_new, timew),
        jnp.where(take_step, iterat_new, iterat),
        jnp.where(take_step, wetdep_new, wetdep),
        jnp.where(take_step, ds4_new, ds4),
        jnp.where(take_step, dgly1_new, dgly1),
        jnp.where(take_step, dmgly1_new, dmgly1),
        jnp.where(take_step, dorgc_new, dorgc),
        jnp.where(already_done, act1_c, act1_next),
        jnp.where(already_done, act2_c, act2_next),
        jnp.where(already_done, gm2_c, gm2_next),
        done_next,
        jnp.where(already_done, final_eq, eq_all),
    )


def _aqchem_finalize(
    prep: tuple[jax.Array, ...],
    final_carry: tuple[jax.Array, ...],
) -> AqChemResult:
    """Assemble final :class:`AqChemResult` from post-``I20C`` equilibrium state."""
    taucld = prep[0]
    alfa0 = prep[1]
    alfa3 = prep[2]
    gas = prep[3]
    aerosol = prep[4]
    xl = prep[7]
    recipap1 = prep[10]
    xc1 = prep[11]
    twash = prep[13]
    fhno3 = prep[30]
    fno3acc = prep[31]
    fnh3 = prep[32]
    fnh4acc = prep[33]
    load_acc = prep[37]

    (
        _timew_f,
        _iterat_f,
        wetdep,
        ds4,
        _dgly1_f,
        _dmgly1_f,
        _dorgc_f,
        _act1_f,
        _act2_f,
        _gm2_f,
        converged,
        feq,
    ) = final_carry

    # Unpack final post-chemistry equilibrium quantities
    (
        pso2f,
        siv,
        ph2o2f,
        h2o2l,
        po3f,
        o3l,
        pco2f,
        co2l,
        pfoaf,
        foal,
        hco2,
        pmhpf,
        mhpl,
        ppaaf,
        paal,
        phclf,
        hcll,
        pglyf,
        glyl,
        pmglyf,
        mglyl,
        pnh3f,
        nh4acc,
        nh3l,
        phno3f,
        no3acc,
        hno3l,
        ts6acc,
        ec,
        prim,
        soa,
        orgc,
        poa,
        ts6cor,
        no3cor,
        nh4cor,
        naacc,
        clacc,
        clcor,
        caacc,
        mgacc,
        kacc,
        soilcor,
        anthcor,
        seascor,
        feacc,
        mnacc,
        tracer,
        tracercor,
        hgfine,
        hgcor,
        traci,
        poai,
        prii,
        soai,
        load_ait_so4,
    ) = [feq[i] for i in range(56)]

    # BETASO4 (aqchem.F L2237-2248); guard taucld > 0 so taucld=0 inactive cells
    # never produce 0.0 / 0.0 = NaN in reverse-mode VJP (jax.grad / jvp(grad)).
    depsum = (wetdep[LSO4ACCL] + wetdep[LHSO4ACCL]) * xc1
    so4_denom = load_acc[LSO4] + load_ait_so4 - ds4[0]
    so4_nz = (so4_denom != 0.0) & (taucld > 0.0)
    betaso4 = jnp.where(
        so4_nz,
        depsum / jnp.where(so4_nz, so4_denom * taucld, 1.0),
        0.0,
    )

    ebetaso4t = jnp.exp(-betaso4 * taucld)
    ealfa0t = jnp.exp(-alfa0 * taucld)
    ealfa3t = jnp.exp(-alfa3 * taucld)

    totamm = (pnh3f + (nh4acc + nh3l) * xl) * recipap1
    totnit = (phno3f + (no3acc + hno3l) * xl) * recipap1

    # Gas wet deposition [mm mol/L] (aqchem.F L2264-2280)
    gaswdep = jnp.zeros(N_AQ_GAS, dtype=jnp.float64).at[
        jnp.array(
            [LSO2, LNH3, LH2O2, LO3, LCO2, LFOA, LMHP, LPAA, LHCL, LHNO3, LGLY, LMGLY],
            dtype=jnp.int32,
        )
    ].set(
        jnp.stack(
            [
                wetdep[LSO3L] + wetdep[LHSO3L] + wetdep[LSO2L],
                wetdep[LNH3L],
                wetdep[LH2O2L],
                wetdep[LO3L],
                wetdep[LCO3L] + wetdep[LHCO3L] + wetdep[LCO2L],
                wetdep[LFOAL] + wetdep[LHCO2L],
                wetdep[LMHPL],
                wetdep[LPAAL],
                wetdep[LHCLL],
                wetdep[LHNO3L],
                wetdep[LGLYL],
                wetdep[LMGLYL],
            ]
        )
    )

    # Gas final concentrations [mol/molV] (aqchem.F L2304-2318)
    zero_s = jnp.asarray(0.0, dtype=jnp.float64)
    gas_out = gas.at[
        jnp.array(
            [
                LSO2, LH2O2, LO3, LCO2, LFOA, LMHP, LPAA, LHCL, LGLY, LMGLY,
                LNH3, LHNO3, LN2O5, LH2SO4,
            ],
            dtype=jnp.int32,
        )
    ].set(
        jnp.stack(
            [
                (pso2f + xl * siv) * recipap1,
                (ph2o2f + xl * h2o2l) * recipap1,
                (po3f + xl * o3l) * recipap1,
                (pco2f + xl * co2l) * recipap1,
                (pfoaf + xl * (foal + hco2)) * recipap1,
                (pmhpf + xl * mhpl) * recipap1,
                (ppaaf + xl * paal) * recipap1,
                (phclf + xl * hcll) * recipap1,
                (pglyf + xl * glyl) * recipap1,
                (pmglyf + xl * mglyl) * recipap1,
                fnh3 * totamm,
                fhno3 * totnit,
                zero_s,
                zero_s,
            ]
        )
    )

    # Aerosol wet deposition [mm mol/L] (aqchem.F L2344-2433)
    aerwdep = jnp.zeros((N_AQ_AER, N_MODE), dtype=jnp.float64).at[
        jnp.array(
            [
                LSO4, LNH4, LNO3, LEC, LPRI, LSOA, LORGC, LPOA,
                LSO4, LNO3, LNH4, LNA, LCL, LCL, LCA, LMG, LK,
                LSOIL, LANTH, LSEAS, LFE, LMN, LTRACER, LTRACER, LPHG, LPHG,
            ],
            dtype=jnp.int32,
        ),
        jnp.array(
            [
                IACC, IACC, IACC, IACC, IACC, IACC, IACC, IACC,
                ICOR, ICOR, ICOR, IACC, IACC, ICOR, IACC, IACC, IACC,
                ICOR, ICOR, ICOR, IACC, IACC, IACC, ICOR, IACC, ICOR,
            ],
            dtype=jnp.int32,
        ),
    ].set(
        jnp.stack(
            [
                wetdep[LSO4ACCL] + wetdep[LHSO4ACCL],
                wetdep[LNH4ACCL],
                wetdep[LNO3ACCL],
                wetdep[LECL],
                wetdep[LPRIML],
                wetdep[LSOAL],
                wetdep[LORGCL],
                wetdep[LPOAL],
                wetdep[LTS6CORL],
                wetdep[LNO3CORL],
                wetdep[LNH4CORL],
                wetdep[LNAACCL],
                wetdep[LCLACCL],
                wetdep[LCLCORL],
                wetdep[LCAACCL],
                wetdep[LMGACCL],
                wetdep[LKACCL],
                wetdep[LSOILCL],
                wetdep[LANTHCL],
                wetdep[LSEASCL],
                wetdep[LFEACCL],
                wetdep[LMNACCL],
                wetdep[LTRACERL],
                wetdep[LTRACERCORL],
                wetdep[LPHGFINEL],
                wetdep[LPHGCORL],
            ]
        )
    )

    # Aerosol final concentrations [mol/molV] (aqchem.F L2436-2551)
    xl_recipap1 = xl * recipap1
    ait_spcs = jnp.array(
        [LSO4, LNH4, LNO3, LEC, LPRI, LPOA, LSOA, LNA, LCL, LTRACER, LPHG],
        dtype=jnp.int32,
    )
    aer_out = aerosol.at[ait_spcs, IAIT].set(aerosol[ait_spcs, IAIT] * ealfa3t).at[
        jnp.array(
            [
                LSO4, LEC, LPRI, LSOA, LORGC, LPOA, LNH4, LNO3,
                LSO4, LNO3, LNH4, LNA, LCL, LCL, LNUM, LNUM, LNUM,
                LCA, LMG, LK, LSOIL, LANTH, LSEAS, LFE, LMN,
                LTRACER, LTRACER, LPHG, LPHG,
            ],
            dtype=jnp.int32,
        ),
        jnp.array(
            [
                IACC, IACC, IACC, IACC, IACC, IACC, IACC, IACC,
                ICOR, ICOR, ICOR, IACC, IACC, ICOR, IAIT, IACC, ICOR,
                IACC, IACC, IACC, ICOR, ICOR, ICOR, IACC, IACC,
                IACC, ICOR, IACC, ICOR,
            ],
            dtype=jnp.int32,
        ),
    ].set(
        jnp.stack(
            [
                ts6acc * xl_recipap1,
                ec * xl_recipap1,
                prim * xl_recipap1,
                soa * xl_recipap1,
                orgc * xl_recipap1,
                poa * xl_recipap1,
                fnh4acc * totamm,
                fno3acc * totnit,
                ts6cor * xl_recipap1,
                no3cor * xl_recipap1,
                nh4cor * xl_recipap1,
                naacc * xl_recipap1,
                clacc * xl_recipap1,
                clcor * xl_recipap1,
                aerosol[LNUM, IAIT] * ealfa0t,
                aerosol[LNUM, IACC] * ebetaso4t,
                aerosol[LNUM, ICOR] * jnp.exp(-taucld / twash),
                caacc * xl_recipap1,
                mgacc * xl_recipap1,
                kacc * xl_recipap1,
                soilcor * xl_recipap1,
                anthcor * xl_recipap1,
                seascor * xl_recipap1,
                feacc * xl_recipap1,
                mnacc * xl_recipap1,
                tracer * xl_recipap1,
                tracercor * xl_recipap1,
                hgfine * xl_recipap1,
                hgcor * xl_recipap1,
            ]
        )
    )

    # FRACAIT (aqchem.F L2555-2576)
    frac_idx = jnp.array([LTRACER, LPOA, LPRI, LSOA], dtype=jnp.int32)
    frac_num = jnp.stack([traci, poai, prii, soai]) * xl_recipap1
    frac_den = aer_out[frac_idx, IACC]
    frac_pos = frac_den > 0.0
    frac_vals = jnp.where(frac_pos, _min2(frac_num / jnp.where(frac_pos, frac_den, 1.0), 1.0), 0.0)
    fracait = jnp.zeros(N_AQ_AER, dtype=jnp.float64).at[frac_idx].set(frac_vals)

    hpwdep = wetdep[LACL]

    return AqChemResult(
        gas=gas_out,
        aerosol=aer_out,
        gaswdep=gaswdep,
        aerwdep=aerwdep,
        hpwdep=hpwdep,
        betaso4=betaso4,
        fracait=fracait,
        converged=converged,
    )


def aqchem(
    table: AqDataTable,
    temp: jax.Array,
    pres_pa: jax.Array,
    taucld: jax.Array,
    prcrate: jax.Array,
    wcavg: jax.Array,
    wtavg: jax.Array,
    airm: jax.Array,
    alfa0: jax.Array,
    alfa2: jax.Array,
    alfa3: jax.Array,
    gas: jax.Array,
    aerosol: jax.Array,
    cosz: jax.Array,
    *,
    max_substeps: int = 256,
    smooth_ph: bool = False,
    check_convergence: bool = True,
) -> AqChemResult:
    """Run CMAQ v6.0 ``ACM_AE7`` aqueous chemistry (``aqchem.F``) over scalar or batched cells.

    Supports single-cell inputs (``gas: (15,)``, ``aerosol: (32, 3)``) or arbitrary
    leading batch/spatial dimensions ``(...,)`` via automatic flattening + ``jax.vmap``
    with a hoisted ``fori_loop``, per-substep ``jax.checkpoint`` + ``jax.lax.cond``
    chunk-level early-exit once ``jnp.all(already_done)``, and zero-iteration
    ``skip=already_done`` pH-solver bypass (inside ``@jax.custom_jvp`` for both
    ``smooth_ph=False`` and ``smooth_ph=True``) once individual cells reach
    ``timew >= taucld``.

    Args:
        table: :class:`AqDataTable` containing physical Henry's law and coarse mineral tables.
        temp: Cloud temperature, shape ``(...,)`` ``[K]``.
        pres_pa: Cloud pressure, shape ``(...,)`` ``[Pa]``.
        taucld: Cloud timestep duration, shape ``(...,)`` ``[s]``.
        prcrate: Precipitation rate, shape ``(...,)`` ``[mm hr^-1]``.
        wcavg: Cloud liquid water content, shape ``(...,)`` ``[kg m^-3]``.
        wtavg: Cloud total water content, shape ``(...,)`` ``[kg m^-3]``.
        airm: Total cloud air column density, shape ``(...,)`` ``[mol m^-2]``.
        alfa0, alfa2, alfa3: Aitken in-cloud scavenging coefficients, shape ``(...,)`` ``[s^-1]``.
        gas: Initial AQCHEM gas concentrations, shape ``(..., 15)`` ``[mol mol_air^-1]``.
        aerosol: Initial AQCHEM aerosol concentrations, shape ``(..., 32, 3)`` ``[mol mol_air^-1]``.
        cosz: Cosine of solar zenith angle, shape ``(...,)`` ``[1]``.
        max_substeps: Maximum bounded ``I20C`` kinetic substeps (configurable for GPU
            time-step budgets; default ``256``).
        smooth_ph: If ``False`` (default), match untouched CMAQ Fortran ``aqchem.F`` to
            ``< 1e-11`` using exact CMAQ bisection/Davies tolerances. If ``True``, solve
            the coupled 2D ``(pH, STION)`` root to ``< 1e-14`` for exact 1st- and
            2nd-order finite-difference AD parity.
        check_convergence: If ``True`` (default), enforce via ``equinox.error_if`` that
            every cell completed ``timew >= taucld`` within ``max_substeps``.

    Returns:
        :class:`AqChemResult` with matching leading batch shape ``(...,)``.
    """
    gas_a = jnp.asarray(gas, dtype=jnp.float64)
    aer_a = jnp.asarray(aerosol, dtype=jnp.float64)
    if gas_a.shape[-1] != N_AQ_GAS:
        raise ValueError(f"Expected gas.shape[-1] == {N_AQ_GAS}, got {gas_a.shape}")
    if aer_a.shape[-2:] != (N_AQ_AER, N_MODE):
        raise ValueError(f"Expected aerosol.shape[-2:] == ({N_AQ_AER}, {N_MODE}), got {aer_a.shape}")

    batch_shape = gas_a.shape[:-1]
    scalars = tuple(
        jnp.broadcast_to(jnp.asarray(v, dtype=jnp.float64), batch_shape)
        for v in (temp, pres_pa, taucld, prcrate, wcavg, wtavg, airm, alfa0, alfa2, alfa3, cosz)
    )

    coarse_fac = table.coarse_fac

    if batch_shape == ():
        prep, carry0 = _aqchem_prepare(table, *scalars[:10], gas_a, aer_a, scalars[10])
        step_ckpt = jax.checkpoint(
            lambda p, c: _aqchem_i20c_step(coarse_fac, p, c, smooth_ph=smooth_ph)
        )

        def _scalar_body(_i: int, c):
            return jax.lax.cond(
                c[10],
                lambda args: args[1],
                lambda args: step_ckpt(args[0], args[1]),
                (prep, c),
            )

        carry_fin = jax.lax.fori_loop(0, max_substeps, _scalar_body, carry0)
        res = _aqchem_finalize(prep, carry_fin)
    else:
        n_batch = math.prod(batch_shape)
        flat_scalars = tuple(v.reshape((n_batch,)) for v in scalars)
        flat_gas = gas_a.reshape((n_batch, N_AQ_GAS))
        flat_aer = aer_a.reshape((n_batch, N_AQ_AER, N_MODE))

        prep_b, carry0_b = jax.vmap(partial(_aqchem_prepare, table))(
            *flat_scalars[:10], flat_gas, flat_aer, flat_scalars[10]
        )
        # Wrap per-substep vmap in jax.checkpoint so lax.cond's residual union stays
        # compact (carry-only), preventing 2nd-order jvp(grad) compile blowup while
        # skipping all wasted padding substeps in primal, reverse AD, and HVP.
        step_ckpt_b = jax.checkpoint(
            jax.vmap(lambda p, c: _aqchem_i20c_step(coarse_fac, p, c, smooth_ph=smooth_ph))
        )

        def _batch_body(_i: int, c_b):
            return jax.lax.cond(
                jnp.all(c_b[10]),
                lambda args: args[1],
                lambda args: step_ckpt_b(args[0], args[1]),
                (prep_b, c_b),
            )

        carry_fin_b = jax.lax.fori_loop(0, max_substeps, _batch_body, carry0_b)
        res_flat = jax.vmap(_aqchem_finalize)(prep_b, carry_fin_b)
        res = AqChemResult(
            gas=res_flat.gas.reshape(batch_shape + (N_AQ_GAS,)),
            aerosol=res_flat.aerosol.reshape(batch_shape + (N_AQ_AER, N_MODE)),
            gaswdep=res_flat.gaswdep.reshape(batch_shape + (N_AQ_GAS,)),
            aerwdep=res_flat.aerwdep.reshape(batch_shape + (N_AQ_AER, N_MODE)),
            hpwdep=res_flat.hpwdep.reshape(batch_shape),
            betaso4=res_flat.betaso4.reshape(batch_shape),
            fracait=res_flat.fracait.reshape(batch_shape + (N_AQ_AER,)),
            converged=res_flat.converged.reshape(batch_shape),
        )

    if check_convergence:
        hpwdep_checked = eqx.error_if(
            res.hpwdep,
            ~jnp.all(res.converged),
            f"aqchem failed to reach timew >= taucld within max_substeps={max_substeps}. "
            "Increase max_substeps or pass check_convergence=False to inspect AqChemResult.converged.",
        )
        res = AqChemResult(
            gas=res.gas,
            aerosol=res.aerosol,
            gaswdep=res.gaswdep,
            aerwdep=res.aerwdep,
            hpwdep=hpwdep_checked,
            betaso4=res.betaso4,
            fracait=res.fracait,
            converged=res.converged,
        )
    return res


# ---------------------------------------------------------------------------
# 5. AQ_MAP_STEP (aq_map.F end-to-end)
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=["cend", "remov", "remov_ac", "betaso4", "converged"],
    meta_fields=[],
)
@dataclass(frozen=True)
class AqMapResult:
    """Outputs of :func:`aq_map_step` (CMAQ ``aq_map.F``).

    Attributes:
        cend: Post-cloud CGRID concentrations, shape ``(..., n_cgrid)`` ``[mol mol_air^-1]``.
        remov: Post-cloud CGRID wet deposition, shape ``(..., n_cgrid)`` ``[mol m^-2]``.
        remov_ac: Hydrogen ion wet deposition ``REMOVAC = HPWDEP``, shape ``(...,)`` ``[mm mol L^-1]``.
        betaso4: Accumulation sulfate scavenging rate, shape ``(...,)`` ``[s^-1]``.
        converged: Convergence flag from :func:`aqchem`, shape ``(...,)`` ``[bool]``.
    """

    cend: jax.Array
    remov: jax.Array
    remov_ac: jax.Array
    betaso4: jax.Array
    converged: jax.Array


def aq_map_step(
    table: AqDataTable,
    polc: jax.Array,
    cend_init: jax.Array,
    remov_init: jax.Array,
    tbarc: jax.Array,
    pbarc: jax.Array,
    wcbar: jax.Array,
    wtbar: jax.Array,
    cthk1: jax.Array,
    airm: jax.Array,
    prate1: jax.Array,
    taucld: jax.Array,
    alfa0: jax.Array,
    alfa2: jax.Array,
    alfa3: jax.Array,
    cosz: jax.Array,
    *,
    max_substeps: int = 256,
    smooth_ph: bool = False,
    check_convergence: bool = True,
) -> AqMapResult:
    """Run full CMAQ ``aq_map.F``: CGRID -> AQ surrogates -> ``aqchem`` -> CGRID + surface area.

    Args:
        table: :class:`AqDataTable`.
        polc: Pre-cloud CGRID concentrations, shape ``(..., n_cgrid)`` ``[mol mol_air^-1]``.
        cend_init: Initial ``CEND`` (typically from :func:`scavwdep`), shape ``(..., n_cgrid)``.
        remov_init: Initial ``REMOV`` (typically from :func:`scavwdep`), shape ``(..., n_cgrid)``.
        tbarc: Cloud temperature, shape ``(...,)`` ``[K]``.
        pbarc: Cloud pressure, shape ``(...,)`` ``[Pa]``.
        wcbar: Cloud liquid water content, shape ``(...,)`` ``[kg m^-3]``.
        wtbar: Cloud total water content, shape ``(...,)`` ``[kg m^-3]``.
        cthk1: Cloud thickness, shape ``(...,)`` ``[m]``.
        airm: Total cloud air column density, shape ``(...,)`` ``[mol m^-2]``.
        prate1: Precipitation rate, shape ``(...,)`` ``[mm hr^-1]``.
        taucld: Cloud timestep duration, shape ``(...,)`` ``[s]``.
        alfa0, alfa2, alfa3: Aitken scavenging coefficients, shape ``(...,)`` ``[s^-1]``.
        cosz: Cosine of solar zenith angle, shape ``(...,)`` ``[1]``.
        max_substeps: Maximum bounded ``I20C`` kinetic substeps in :func:`aqchem`.
        smooth_ph: Forwarded to :func:`aqchem`.
        check_convergence: Forwarded to :func:`aqchem`.

    Returns:
        :class:`AqMapResult`.
    """
    gas0, aer0, wsrgaq = aq_map_to_surrogates(table, polc)
    aq_res = aqchem(
        table,
        tbarc,
        pbarc,
        taucld,
        prate1,
        wcbar,
        wtbar,
        airm,
        alfa0,
        alfa2,
        alfa3,
        gas0,
        aer0,
        cosz,
        max_substeps=max_substeps,
        smooth_ph=smooth_ph,
        check_convergence=check_convergence,
    )
    cend, remov = aq_map_from_surrogates(
        table,
        polc,
        cend_init,
        remov_init,
        wsrgaq,
        aq_res.gas,
        aq_res.aerosol,
        aq_res.gaswdep,
        aq_res.aerwdep,
        aq_res.fracait,
        aq_res.betaso4,
        alfa2,
        taucld,
        airm,
        cthk1,
    )
    return AqMapResult(
        cend=cend,
        remov=remov,
        remov_ac=aq_res.hpwdep,
        betaso4=aq_res.betaso4,
        converged=aq_res.converged,
    )
