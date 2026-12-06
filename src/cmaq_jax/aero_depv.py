"""Differentiable, GPU-vectorizable CMAQ v6.0 modal aerosol dry deposition (``AERO_DEPV``).

Ports CMAQ v6.0 ``aero_depv.F`` (``AERO_DEPV`` + ``GETDEP_V``, Pleim et al. 2022
two-scale impaction over vegetated/non-vegetated land and Albert 2016 / Hummelshoj
1992 whitecap enhancement over open ocean) to pure float64 JAX.

Designed to be called either:
- **Offline** during CPU preprocessing in ``io_cmaq.py`` (evaluating surface layer-0
  ``AeroState`` from ``ICON`` or a representative modal distribution), or
- **Online** inside ``driver_3d.py`` on live layer-0 ``state.aero`` at every step.

Units & shapes:
- Input aerosol state ``aero_sfc``: :class:`cmaq_jax.aero_data.AeroState` with
  leading batch/spatial shape ``(...,)`` (e.g. ``(ny, nx)``):
  - ``mass``: ``(..., n_aerospc, 3)`` ``[ug m^-3]``
  - ``num``:  ``(..., 3)`` ``[# m^-3]``
  - ``srf``:  ``(..., 3)`` ``[m^2 m^-3]``
- Surface meteorology arrays, shape ``(...,)``:
  - ``temp2``: 2-m air temperature ``[K]``
  - ``prsfc``: surface pressure ``[Pa]``
  - ``dens1``: layer-1 air density ``[kg m^-3]``
  - ``ustar``: friction velocity ``[m s^-1]``
  - ``ra``: aerodynamic resistance ``[s m^-1]``
  - ``lai``: leaf area index ``[m^2 m^-2]``
  - ``veg``: vegetation fraction ``[1]`` (``0..1``)
  - ``lwmask``: land-water mask (``NINT == 0`` -> water, else land)
  - ``seaice``: sea-ice fraction ``[1]``
  - ``wspd10``: 10-m wind speed ``[m s^-1]``
  - ``tseasfc``: sea/surface skin temperature ``[K]``
  - ``lufrac``: optional land-use fraction array, shape ``(..., n_lufrac)`` ``[1]``
    with ``n_lufrac in {40, 20, 24}`` (NLCD40, MODIS20, USGS24).
- Outputs:
  - ``vd_num``, ``vd_srf``, ``vd_mass``: ``(..., 3)`` ``[m s^-1]`` for Aitken (0),
    Accumulation (1), Coarse (2).
  - ``aero_vd`` (:class:`AeroState`): ``mass: (..., n_aerospc, 3)``,
    ``num: (..., 3)``, ``srf: (..., 3)`` ``[m s^-1]``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .aero_data import PI, AeroState, AeroTable
from .getpar import getpar

# Exact CMAQ v6.0 const_mod.f90 & aero_depv.F constants
PI_CMAQ: float = 3.14159265  # const_mod.f90 L47 (REAL :: PI imported by aero_depv.F)
DKBOLTZ: float = 1.380649e-23  # [J K^-1]
GRAV: float = 9.80622  # [m s^-2]
STDATMPA: float = 101325.0  # [Pa]
T0_MFP: float = 288.15  # [K] reference temp for mean free path (aero_depv.F L104)
BHAT: float = 1.246  # Cunningham slip correction constant
THREEPI: float = 3.0 * PI_CMAQ
TWO3: float = 2.0 / 3.0

# Pleim et al. (2022) two-scale impaction parameters (aero_depv.F L419-462)
FHAIR1: float = 0.008
FHAIR2: float = 0.002  # grass
AHAIR1: float = 0.5e-6  # [m] micro obstacle size for needleleaf and grass
AHAIR2: float = 1.0e-6  # [m] micro obstacle size for other land use

# Leaf-scale characteristic length [mm] & Building Area Index for NLCD40 (first 20 = MODIS20)
ALEAF_LU40 = np.array(
    [
        2.0, 10.0, 2.0, 10.0, 5.0,
        3.0, 2.0, 3.0, 3.0, 0.5,
        3.0, 4.0, 5.0, 1.0, 1.0,
        0.5, 1.0, 2.0, 1.0, 1.0,
        1.0, 1.0, 5.0, 5.0, 5.0,
        5.0, 0.5, 10.0, 2.0, 5.0,
        2.0, 2.0, 0.5, 1.0, 1.0,
        1.0, 0.5, 4.0, 5.0, 3.0,
    ],
    dtype=np.float64,
)
BAI_LU40 = np.array(
    [
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 2.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.8, 2.0,
        2.3, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float64,
)

# Leaf-scale characteristic length [mm] & Building Area Index for USGS24
ALEAF_LU24 = np.array(
    [
        5.0, 4.0, 4.0, 4.0, 2.0,
        5.0, 0.5, 2.0, 1.0, 3.0,
        10.0, 2.0, 10.0, 2.0, 5.0,
        1.0, 3.0, 5.0, 0.5, 2.0,
        4.0, 3.0, 1.0, 1.0,
    ],
    dtype=np.float64,
)
BAI_LU24 = np.array(
    [
        2.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float64,
)


def compute_lu_impaction_params(
    lufrac: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute Pleim et al. (2022) LU-weighted ``(aleaf [m], bai [1], ahair [m], fhair [1])``.

    Matches CMAQ ``aero_depv.F`` lines 513-558 for NLCD40 (40), MODIS20 (20), and USGS24 (24).

    Args:
        lufrac: Fractional land-use categories, shape ``(..., n_lufrac)`` ``[1]``,
            with ``n_lufrac in {40, 20, 24}``.

    Returns:
        Tuple ``(aleaf [m], bai [1], ahair [m], fhair [1])``, each shape ``(...,)``.
    """
    lu = jnp.asarray(lufrac, dtype=jnp.float64)
    n_lu = lu.shape[-1]
    lu_pos = jnp.where(lu > 0.0, lu, 0.0)

    if n_lu == 24:
        aleaf_tab = jnp.asarray(ALEAF_LU24, dtype=jnp.float64)
        bai_tab = jnp.asarray(BAI_LU24, dtype=jnp.float64)
        # 1-based indices: 7 (grass), 5 (grass/crop mosaic), 14 (EV needle), 12 (DEC needle)
        fgrass = lu[..., 6] + 0.5 * lu[..., 4]
        fneedle = lu[..., 13] + lu[..., 11] + fgrass
    elif n_lu == 40:
        aleaf_tab = jnp.asarray(ALEAF_LU40, dtype=jnp.float64)
        bai_tab = jnp.asarray(BAI_LU40, dtype=jnp.float64)
        # 1-based indices: 10 (MODIS grass), 33 (NLCD grass), 1, 3, 29 (needleleaf)
        fgrass = lu[..., 9] + lu[..., 32]
        fneedle = lu[..., 0] + lu[..., 2] + lu[..., 28] + fgrass
    elif n_lu == 20:
        aleaf_tab = jnp.asarray(ALEAF_LU40[:20], dtype=jnp.float64)
        bai_tab = jnp.asarray(BAI_LU40[:20], dtype=jnp.float64)
        fgrass = lu[..., 9]
        fneedle = lu[..., 0] + lu[..., 2] + fgrass
    else:
        raise ValueError(
            f"Unsupported n_lufrac={n_lu} in AERO_DEPV; expected 40 (NLCD40), 20 (MODIS20), or 24 (USGS24)."
        )

    aleaf = jnp.sum(lu_pos * aleaf_tab, axis=-1) * 1.0e-3  # [mm] -> [m]
    bai = jnp.sum(lu_pos * bai_tab, axis=-1)
    ahair = AHAIR2 * (1.0 - fneedle) + AHAIR1 * fneedle
    fhair = FHAIR1 * (1.0 - fgrass) + FHAIR2 * fgrass
    return aleaf, bai, ahair, fhair


def _venkatram_pleim_vd(vghat: jax.Array, r_tot: jax.Array) -> jax.Array:
    """Compute ``vghat / (1 - exp(-vghat * r_tot))`` smoothly as ``vghat * r_tot -> 0``."""
    x = vghat * r_tot
    x_safe = jnp.where(x > 1.0e-10, x, 1.0e-10)
    r_safe = jnp.where(r_tot > 0.0, r_tot, 1.0)
    return jnp.where(x > 1.0e-10, vghat / (-jnp.expm1(-x_safe)), 1.0 / r_safe)


def _moment_depv(
    dchat: jax.Array,
    vghat: jax.Array,
    *,
    nu: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    laicr: jax.Array,
    bai: jax.Array,
    fveg: jax.Array,
    fnv: jax.Array,
    fhair: jax.Array,
    ustfac: jax.Array,
    stokefac1: jax.Array,
    stokefac2: jax.Array,
    is_land: jax.Array,
    use_whitecap: jax.Array,
    alfbob: jax.Array,
    ewc: jax.Array,
    fveg_thresh: float,
) -> jax.Array:
    """Compute Pleim et al. (2022) deposition velocity for one aerosol moment (0, 2, or 3)."""
    sc = nu / jnp.where(dchat > 0.0, dchat, 1.0)
    eb_std = (sc ** (-TWO3)) / 3.0
    eb = jnp.where(use_whitecap, (1.0 - alfbob) * eb_std + ewc, eb_std)

    ust_safe = jnp.where(ustar > 0.0, ustar, 1.0)
    lai_safe = jnp.where(laicr > 0.0, laicr, 1.0)
    bai_safe = jnp.where(bai > 0.0, bai, 1.0)

    # Vegetated land branch
    s1_sq = (stokefac1 * vghat) ** 2
    eim1 = (1.0 - fhair) * s1_sq / (1.0 + s1_sq)
    s2_sq = (stokefac2 * vghat) ** 2
    eim2 = fhair * s2_sq / (1.0 + s2_sq)
    eim_v = eim1 + eim2
    denom_v = ust_safe * lai_safe * (eb + eim_v)
    rd_v = 1.0 / jnp.where(denom_v > 0.0, denom_v, 1.0e-30)
    vdv_val = _venkatram_pleim_vd(vghat, ra + rd_v)
    vdv = jnp.where(is_land & (fveg > fveg_thresh), vdv_val, 0.0)

    # Non-vegetated (bare land / water) branch
    stoke = ustfac * vghat
    stoke_safe = jnp.where(stoke > 1.0e-12, stoke, 1.0e-12)
    exp_arg = jnp.where(-3.0 / stoke_safe > -300.0, -3.0 / stoke_safe, -300.0)
    eim_nv = jnp.where(stoke > 1.0e-12, jnp.power(10.0, exp_arg), 0.0)
    denom_nv = ust_safe * bai_safe * (eb + eim_nv)
    rd_nv = 1.0 / jnp.where(denom_nv > 0.0, denom_nv, 1.0e-30)
    vdnv_val = _venkatram_pleim_vd(vghat, ra + rd_nv)
    vdnv = jnp.where(fnv > 0.001, vdnv_val, 0.0)

    return jnp.where(ustar > 0.0, fveg * vdv + fnv * vdnv, 0.0)


def get_aero_depv_moments(
    *,
    dg: jax.Array,
    lnsg: jax.Array,
    pdens: jax.Array,
    temp2: jax.Array,
    prsfc: jax.Array,
    dens1: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    lwmask: jax.Array,
    seaice: jax.Array,
    wspd10: jax.Array,
    tseasfc: jax.Array,
    lufrac: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute modal aerosol deposition velocities for number (M0), surface (M2), and mass (M3).

    Ports CMAQ v6.0 ``aero_depv.F`` (``GETDEP_V`` lines 465-676) verbatim in float64 JAX.

    Args:
        dg: Wet geometric mean diameter, shape ``(..., 3)`` ``[m]``.
        lnsg: Natural log of geometric standard deviation ``ln(sigma_g)``, shape ``(..., 3)`` ``[1]``.
        pdens: Modal average particle density, shape ``(..., 3)`` ``[kg m^-3]``.
        temp2: 2-m air temperature, shape ``(...,)`` ``[K]``.
        prsfc: Surface pressure, shape ``(...,)`` ``[Pa]``.
        dens1: Layer-1 air density, shape ``(...,)`` ``[kg m^-3]``.
        ustar: Friction velocity, shape ``(...,)`` ``[m s^-1]``.
        ra: Aerodynamic resistance, shape ``(...,)`` ``[s m^-1]``.
        lai: Leaf area index, shape ``(...,)`` ``[m^2 m^-2]``.
        veg: Vegetation coverage fraction, shape ``(...,)`` ``[1]``.
        lwmask: Land-water mask, shape ``(...,)`` (``NINT == 0`` -> water, else land).
        seaice: Sea-ice fraction, shape ``(...,)`` ``[1]``.
        wspd10: 10-m wind speed, shape ``(...,)`` ``[m s^-1]``.
        tseasfc: Sea/surface skin temperature, shape ``(...,)`` ``[K]``.
        lufrac: Optional land-use fractions, shape ``(..., n_lufrac)`` ``[1]``
            (``n_lufrac in {40, 20, 24}``). If ``None``, defaults to representative
            ``aleaf = 3.0e-3 m, bai = 1.0, ahair = 1.0e-6 m, fhair = 0.008``.

    Returns:
        Tuple ``(vd_num, vd_srf, vd_mass)``, each shape ``(..., 3)`` ``[m s^-1]``.
    """
    dg_a = jnp.asarray(dg, dtype=jnp.float64)
    lnsg_a = jnp.asarray(lnsg, dtype=jnp.float64)
    pdens_a = jnp.asarray(pdens, dtype=jnp.float64)

    t2 = jnp.asarray(temp2, dtype=jnp.float64)
    p = jnp.asarray(prsfc, dtype=jnp.float64)
    rho = jnp.asarray(dens1, dtype=jnp.float64)
    ust = jnp.asarray(ustar, dtype=jnp.float64)
    ra_a = jnp.asarray(ra, dtype=jnp.float64)
    lai_a = jnp.asarray(lai, dtype=jnp.float64)
    veg_a = jnp.asarray(veg, dtype=jnp.float64)
    lw_a = jnp.asarray(lwmask, dtype=jnp.float64)
    ice_a = jnp.asarray(seaice, dtype=jnp.float64)
    u10 = jnp.asarray(wspd10, dtype=jnp.float64)
    tsfc = jnp.asarray(tseasfc, dtype=jnp.float64)

    # Mean free path [m] and dynamic viscosity [kg m^-1 s^-1] (aero_depv.F L244-248)
    xlm = 6.6328e-8 * STDATMPA * t2 / (T0_MFP * p)
    amu = 1.458e-6 * t2 * jnp.sqrt(jnp.where(t2 > 0.0, t2, 1.0)) / (t2 + 110.4)
    nu = amu / rho

    # Land-use impaction scale parameters
    if lufrac is not None:
        aleaf, bai, ahair, fhair = compute_lu_impaction_params(lufrac)
    else:
        aleaf = jnp.full_like(t2, 3.0e-3)
        bai = jnp.ones_like(t2)
        ahair = jnp.full_like(t2, AHAIR2)
        fhair = jnp.full_like(t2, FHAIR1)

    is_water = jnp.rint(lw_a) == 0.0
    is_land = ~is_water
    fveg = jnp.where(is_water, 0.0, veg_a)
    fnv = 1.0 - fveg
    laicr = jnp.where(lai_a > 1.0, lai_a, 1.0)

    # Whitecap enhancement over ice-free water (Albert 2016 / Hummelshoj 1992)
    sst = tsfc - 273.15
    use_whitecap = is_water & (ice_a <= 0.5) & (sst > -31.0)
    awc = 8.46e-5 + 1.63e-6 * sst - 3.35e-8 * sst * sst
    bwc = 3.354 - 0.062 * sst
    alfbob = awc * (u10 + bwc) ** 2
    u10_safe = jnp.where(u10 > 0.0, u10, 1.0)
    ewc = jnp.where(u10 > 0.0, alfbob * ust / u10_safe, 0.0)

    # Broadcast 2D meteorology to (..., 3) modes
    xlm_m = xlm[..., None]
    amu_m = amu[..., None]
    nu_m = nu[..., None]
    t2_m = t2[..., None]
    ust_m = ust[..., None]
    ra_m = ra_a[..., None]
    laicr_m = laicr[..., None]
    bai_m = bai[..., None]
    fveg_m = fveg[..., None]
    fnv_m = fnv[..., None]
    fhair_m = fhair[..., None]
    is_land_m = is_land[..., None]
    use_wc_m = use_whitecap[..., None]
    alfbob_m = alfbob[..., None]
    ewc_m = ewc[..., None]

    # Modal Knudsen number & lognormal moment powers (aero_depv.F L471-510)
    dg_safe = jnp.where(dg_a > 0.0, dg_a, 1.0e-9)
    kn = (2.0 * xlm_m) / dg_safe
    l2sg = lnsg_a * lnsg_a

    e1 = jnp.exp(0.125 * l2sg)
    es04 = e1 ** 4
    es08 = es04 * es04
    es12 = es04 * es08
    es16 = es08 * es08
    es20 = es16 * es04
    es28 = es20 * es08
    es32 = es16 * es16
    es36 = es16 * es20
    es48 = es36 * es12
    es64 = es32 * es32

    esm12 = 1.0 / es12
    esm16 = 1.0 / es16
    esm20 = 1.0 / es20
    esm32 = 1.0 / es32

    dconst = DKBOLTZ * t2_m / (THREEPI * amu_m)
    dconst1 = dconst / dg_safe
    dconst2 = GRAV / (18.0 * amu_m)
    dconst3 = dconst2 * pdens_a * dg_safe * dg_safe

    dchat0 = dconst1 * (es04 + BHAT * kn * es16)
    dchat2 = dconst1 * (esm12 + BHAT * kn * esm16)
    dchat3 = dconst1 * (esm20 + BHAT * kn * esm32)

    vghat0 = dconst3 * (es16 + BHAT * kn * es04)
    vghat2 = dconst3 * (es48 + BHAT * kn * es20)
    vghat3 = dconst3 * (es64 + BHAT * kn * es28)

    aleaf_safe = jnp.where(aleaf > 0.0, aleaf, 1.0e-3)[..., None]
    ahair_safe = jnp.where(ahair > 0.0, ahair, AHAIR2)[..., None]
    ustfac = (ust_m * ust_m) / (GRAV * nu_m)
    stokefac1 = ust_m / (GRAV * aleaf_safe)
    stokefac2 = ust_m / (GRAV * ahair_safe)

    common = dict(
        nu=nu_m,
        ustar=ust_m,
        ra=ra_m,
        laicr=laicr_m,
        bai=bai_m,
        fveg=fveg_m,
        fnv=fnv_m,
        fhair=fhair_m,
        ustfac=ustfac,
        stokefac1=stokefac1,
        stokefac2=stokefac2,
        is_land=is_land_m,
        use_whitecap=use_wc_m,
        alfbob=alfbob_m,
        ewc=ewc_m,
    )

    vd_num = _moment_depv(dchat0, vghat0, fveg_thresh=0.001, **common)
    vd_srf = _moment_depv(dchat2, vghat2, fveg_thresh=0.0, **common)
    vd_mass = _moment_depv(dchat3, vghat3, fveg_thresh=0.0, **common)
    return vd_num, vd_srf, vd_mass


def compute_aero_depv(
    table: AeroTable,
    aero_sfc: AeroState,
    *,
    temp2: jax.Array,
    prsfc: jax.Array,
    dens1: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    lwmask: jax.Array,
    seaice: jax.Array,
    wspd10: jax.Array,
    tseasfc: jax.Array,
    lufrac: jax.Array | None = None,
) -> AeroState:
    """Compute full :class:`AeroState` dry deposition velocities ``[m s^-1]`` from surface aerosols.

    Pure-JAX routine callable offline during CPU preprocessing or online inside
    ``driver_3d.py`` on live layer-0 ``state.aero``. Diagnoses wet modal parameters
    via ``getpar(table, aero_sfc, fixed_sg=False)`` matching CMAQ ``aero_depv.F`` L236-241.

    Args:
        table: Static :class:`AeroTable`.
        aero_sfc: Layer-0 :class:`AeroState` with leading shape ``(...,)``.
        temp2..lufrac: Surface meteorology fields with leading shape ``(...,)``.

    Returns:
        :class:`AeroState` ``aero_vd`` with shapes ``mass: (..., n_aerospc, 3)``,
        ``num: (..., 3)``, ``srf: (..., 3)`` in ``[m s^-1]`` (zero for inactive
        species-mode slots where ``table.mode_present`` is False).
    """
    params = getpar(table, aero_sfc, fixed_sg=False)
    vd_num, vd_srf, vd_mass = get_aero_depv_moments(
        dg=params.dg,
        lnsg=params.lnsg,
        pdens=params.dens,
        temp2=temp2,
        prsfc=prsfc,
        dens1=dens1,
        ustar=ustar,
        ra=ra,
        lai=lai,
        veg=veg,
        lwmask=lwmask,
        seaice=seaice,
        wspd10=wspd10,
        tseasfc=tseasfc,
        lufrac=lufrac,
    )
    present = jnp.asarray(table.mode_present, dtype=jnp.bool_)
    # Broadcast vd_mass (..., 3) -> (..., n_aerospc, 3) masked by mode_present
    vd_mass_full = jnp.where(
        present,
        jnp.broadcast_to(vd_mass[..., None, :], aero_sfc.mass.shape),
        0.0,
    )
    return AeroState(mass=vd_mass_full, num=vd_num, srf=vd_srf)
