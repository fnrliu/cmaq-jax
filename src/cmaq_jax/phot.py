"""Differentiable CMAQ inline photolysis module in JAX (float64).

Ports CMAQ v6.0 inline photolysis (`PHOT_MOD.F`, `CSQY_DATA.F`, `CLOUD_OPTICS.F`,
and solar geometry from `PHOT_MET_DATA.F`) as a fully differentiable,
JIT-compilable JAX operator following the 3D `(nz, ny, nx, ...)` bottom-up
contract.

Key components:
- `solar_geometry`: Astronomical Almanac SZA & Earth-Sun distance (`SOLEFM3`,
  `GETZEN2`) with AD-safe zenith/nighttime handling.
- `interp_csqy`: Temperature-interpolated absorption cross sections and
  density/pressure-adjusted quantum yields (`GET_CSQY`).
- `compute_cloud_optics`: Differentiable liquid (Hu & Stamnes 1993) and ice
  (Fu 1996) cloud optical properties (`CLOUD_OPTICS.F`).
- `compute_column_optics`: Top-down `(nz + 1, n_wl)` column optical depth,
  single-scattering albedo, asymmetry factor, and Dahlback-Stamnes spherical
  slant paths (`SLANTPATH2`, `SLANTPATHTOP`, `GET_TAUO3`, `NEW_OPTICS`), with
  optional aerosol inputs `(tau_aero, ssa_aero, g_aero)` defaulting to zero.
- `twostream_delta_eddington`: Differentiable Toon et al. (1989) Delta-Eddington
  two-stream radiative transfer solver (`TWOSTREAM_S`) using
  `jax.lax.linalg.tridiagonal_solve` with AD singularity guards (`omega -> 1`,
  `tau -> 0`, `gamma_2 -> 0`, `lambda -> mu_2`, `cos_sza <= cos(85 deg)`).
- `phot_column` and `phot_3d_step`: Column and vectorized 3D wrappers returning
  `rj` in `[min^-1]` ordered identically to `mech.photab` for `rates.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from .aero_optics import (
    AeroOpticsOutput,
    compute_aero_optics,
    compute_aero_optics_3d,
    fast_optics,
)
from .phot_data import (
    ADJ_ACETALDEHYDE,
    ADJ_ACETONE,
    ADJ_ACETONE_CH3CO,
    ADJ_ACROLEIN,
    ADJ_BIACETYL,
    ADJ_CH3CHO_IUPAC2013,
    ADJ_FORMALDEHYDE_MOLECULAR,
    ADJ_GLYOXAL_IUPAC_2013,
    ADJ_GLYOXAL_RACM2,
    ADJ_HIGHER_ALDEHYDES,
    ADJ_KETONE_LEGACY,
    ADJ_KETONE_RACM2,
    ADJ_METHYL_ACROLEIN,
    ADJ_METHYL_ETHYL_KETONE,
    ADJ_METHYL_GLYOXAL_IUPAC04,
    ADJ_METHYL_GLYOXAL_LEGACY,
    ADJ_METHYL_VINYL_KETONE,
    ADJ_METHYL_VINYL_KETONE_JPL19,
    ADJ_NBUTYRALDEHYDE,
    ADJ_NONE,
    OpticsTable,
    PhotTable,
    compute_scheme_max_albedo,
)
from .rates import COEF1
from cmaq_jax.profiling import op_scope

# Exact CMAQ physical constants from external/CMAQ/CCTM/src/util/util/const_mod.f90
CMAQ_PI = 3.14159265
PI180 = CMAQ_PI / 180.0
REARTH = 6370000.0  # Earth radius [m]
GRAV = 9.80622  # Mean gravitational acceleration [m s^-2]
AVO = 6.02214076e23  # Avogadro's constant [molec mol^-1]
KBOLTZ = 1.380649e-23  # Boltzmann constant [J K^-1]
RGASUNIV = AVO * KBOLTZ  # Universal gas constant [J mol^-1 K^-1]
MWAIR = 28.9628  # Mean dry-air molar mass [g mol^-1]
RDGAS = 1.0e3 * RGASUNIV / MWAIR  # Dry-air gas constant [J kg^-1 K^-1]
STDATMPA = 101325.0  # Standard atmosphere [Pa]

# CMAQ RXNS_FUNC_MODULE air number density factor (aligned with rates.py CAIR):
# [molec cm^-3] / ([atm] / [K])
AIR_DENS_FACTOR = 1.0e6 * COEF1

# Photolysis constants from PHOT_MOD.F, phot.F, and CLOUD_OPTICS.F
DENS_CONV = (1.0e3 * AVO / MWAIR) * 1.0e-6  # [kg m^-3] -> [molec cm^-3] (phot.F L159)
R_G = 100.0 * RDGAS / GRAV  # Dry-air scale height factor [cm K^-1]
DU_TO_CONC = 2.6879e16  # [molec cm^-2 DU^-1]
CONC_TO_DU = 1.0 / DU_TO_CONC
STRAT_TEMP = 225.0  # Stratospheric temperature [K]
ZTOA = 50.0e3  # Top of atmosphere altitude [m]
SMALL = 1.0e-36  # Small positive floor in NEW_OPTICS
COS85 = float(jnp.cos(85.0 * PI180))  # CMAQ twilight cutoff (~0.08715574)

# TWOSTREAM_S numerical guards (PHOT_MOD.F lines 1565-1573)
_SQRTLRGST = 1.0e18
_EPS_DIVISR = 1.0e-3
_PRECIS = 1.0 - 1.0e-7
_LOG_DBLE_SMALLEST = -709.090848126508

# CLOUD_OPTICS.F constants & CAM4 ice effective-size lookup table (180..274 K)
_CLDMIN = 1.0e-20
_CLD_LOW = 1.0e-6
_CLD_HIGH = 1.0 - _CLD_LOW
_CLDTINY = _CLD_HIGH * _CLDMIN
_CLOUD_SMALLEST = 9.0e-307
_CLOUD_LOG_SMALLEST = -709.090848126508

# CLOUD_OPTICS.F L88-109: 32-point Gauss-Laguerre abscissas and total weights
_GL32_XK = jnp.array(
    [
        0.0444893658333, 0.23452610952, 0.576884629302, 1.07244875382,
        1.72240877644, 2.52833670643, 3.49221327285, 4.61645677223,
        5.90395848335, 7.3581268086, 8.98294126732, 10.783012089,
        12.763745476, 14.9309117981, 17.2932661372, 19.8536236493,
        22.6357789624, 25.6201482024, 28.8739336869, 32.3333294017,
        36.1132042245, 40.1337377056, 44.5224085362, 49.2086605665,
        54.3501813324, 59.8791192845, 65.9833617041, 72.6842683222,
        80.1883747906, 88.735192639, 98.8295523184, 111.751398227,
    ],
    dtype=jnp.float64,
)
_GL32_TOTALW = jnp.array(
    [
        0.114187105768, 0.266065216898, 0.418793137325, 0.572532846497,
        0.727648788453, 0.884536718946, 1.04361887597, 1.20534920595,
        1.37022171969, 1.53877595906, 1.71164594592, 1.8895649683,
        2.07318851235, 2.26590144444, 2.46997418988, 2.64296709494,
        2.76464437462, 3.22890542981, 2.92019361963, 4.3928479809,
        4.27908673189, 5.20480398519, 5.11436212961, 4.15561492173,
        6.19851060567, 5.34795780128, 6.28339212457, 6.89198340969,
        7.92091094244, 9.20440555803, 11.1637432904, 15.3902417688,
    ],
    dtype=jnp.float64,
)
_GL32_NEWTOTALW = _GL32_XK * _GL32_XK * _GL32_TOTALW

# CLOUD_OPTICS.F L729-746 aggregate effective-size constants
_N0_RAIN = 0.08
_N0_SNOW = 0.03
_N0_GRAU = 0.005
_CHI_RAIN = -4.47806054e1
_CHI_SNOW = -1.97059682e1
_CHI_GRAU = -1.78063523e1
_AGGREG_LIMIT = 1.0e-4
_DMIN_SNOW = 887.873
_DMIN_GRAU = _DMIN_SNOW
_DMIN_RAIN = 0.5 * _DMIN_SNOW

# PHOT_MET_DATA.F L951-971 CAL_CFRAC_3D constants (Murray 1966 / Randall 1994 / Ferrier 2002)
_MWWAT = 18.0153
_RWVAP = 1.0e3 * RGASUNIV / _MWWAT
_CF_SVP1 = 610.78  # [Pa]
_CF_SVP2 = 17.2693882
_CF_SVP3 = 35.86
_CF_SVPI2 = 21.8745584
_CF_SVPI3 = 7.66
_CF_SVPT0 = 273.15  # STDTEMP [K]
_CF_EP_2 = RDGAS / _RWVAP
_CF_ALPHA0 = 1.0e2
_CF_GAMMA = 0.49
_CF_QCLDMIN = 1.0e-12
_CF_PEXP = 0.25
_CF_RHGRID = 1.0

_ICE_RETAB = jnp.array(
    [
        5.92779, 6.26422, 6.61973, 6.99539, 7.39234,
        7.81177, 8.25496, 8.72323, 9.21800, 9.74075, 10.2930,
        10.8765, 11.4929, 12.1440, 12.8317, 13.5581, 14.2319,
        15.0351, 15.8799, 16.7674, 17.6986, 18.6744, 19.6955,
        20.7623, 21.8757, 23.0364, 24.2452, 25.5034, 26.8125,
        27.7895, 28.6450, 29.4167, 30.1088, 30.7306, 31.2943,
        31.8151, 32.3077, 32.7870, 33.2657, 33.7540, 34.2601,
        34.7892, 35.3442, 35.9255, 36.5316, 37.1602, 37.8078,
        38.4720, 39.1508, 39.8442, 40.5552, 41.2912, 42.0635,
        42.8876, 43.7863, 44.7853, 45.9170, 47.2165, 48.7221,
        50.4710, 52.4980, 54.8315, 57.4898, 60.4785, 63.7898,
        65.5604, 71.2885, 75.4113, 79.7368, 84.2351, 88.8833,
        93.6658, 98.5739, 103.603, 108.752, 114.025, 119.424,
        124.954, 130.630, 136.457, 142.446, 148.608, 154.956,
        161.503, 168.262, 175.248, 182.473, 189.952, 197.699,
        205.728, 214.055, 222.694, 231.661, 240.971, 250.639,
    ],
    dtype=jnp.float64,
)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "rj",
        "actinic_flux",
        "tau_tot",
        "tau_cloud",
        "tau_aero",
        "tau_o3_top",
        "tau_ray_top",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class PhotColumnDiagnostics:
    """Photolysis rates and radiative-transfer diagnostics for a single 1D column.

    Attributes:
        rj: Photolysis rate constants, shape `(nz, n_phot)` `[min^-1]`, aligned
            with `PhotTable.phot_names` (`mech.photab`).
        actinic_flux: Spectral actinic flux, shape `(nz, n_wl)`
            `[photons cm^-2 s^-1]`.
        tau_tot: Cumulative top-down total optical depth at layer bottoms,
            shape `(nz, n_wl)` `[dimensionless]`.
        tau_cloud: Cumulative top-down cloud optical depth at layer bottoms,
            shape `(nz, n_wl)` `[dimensionless]`.
        tau_aero: Cumulative top-down aerosol optical depth at layer bottoms,
            shape `(nz, n_wl)` `[dimensionless]`.
        tau_o3_top: Stratospheric O3 optical depth above model top,
            shape `(n_wl,)` `[dimensionless]`.
        tau_ray_top: Stratospheric Rayleigh optical depth above model top,
            shape `(n_wl,)` `[dimensionless]`.
    """

    rj: jax.Array
    actinic_flux: jax.Array
    tau_tot: jax.Array
    tau_cloud: jax.Array
    tau_aero: jax.Array
    tau_o3_top: jax.Array
    tau_ray_top: jax.Array


def solar_geometry(
    year: jax.Array | float,
    day_of_year: jax.Array | float,
    utc_hour: jax.Array | float,
    lat: jax.Array | float,
    lon: jax.Array | float,
    *,
    cos_sza_min: float = COS85,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute solar zenith angle trig factors and Earth-Sun distance (`SOLEFM3`/`GETZEN2`).

    Implements Michalsky (1988) / Astronomical Almanac formulas matching CMAQ
    `PHOT_MET_DATA.F`. Broadcasts seamlessly across scalar, 1D, or 2D `(ny, nx)`
    latitude/longitude grids.

    Args:
        year: Calendar year (e.g. `2020.0`), shape `()` `[yr]`.
        day_of_year: 1-based Julian day of year (`1` = Jan 1), shape `()` `[day]`.
        utc_hour: Decimal UTC hour in `[0, 24)`, shape `()` `[h]`.
        lat: Geographic latitude (North positive), shape `(...)` `[deg]`.
        lon: Geographic longitude (East positive, matching CMAQ `LON`),
            shape `(...)` `[deg]`.
        cos_sza_min: Minimum `cos(SZA)` for active sunlight (defaults to
            `cos(85 deg) ≈ 0.08716`, matching CMAQ `NEW_OPTICS`).

    Returns:
        Tuple `(cos_sza, sin_sza, rsqd, lsunlight)`:
            - `cos_sza`: Cosine of solar zenith angle (capped at `0.999998`),
              shape `(...)` `[dimensionless]`.
            - `sin_sza`: AD-safe sine of solar zenith angle, shape `(...)`
              `[dimensionless]`.
            - `rsqd`: Squared Earth-Sun distance, shape `()` `[AU^2]`.
            - `lsunlight`: Boolean daytime mask `cos_sza > cos_sza_min`,
              shape `(...)` `[bool]`.
    """
    yr = jnp.asarray(year, dtype=jnp.float64)
    day = jnp.asarray(day_of_year, dtype=jnp.float64)
    hr = jnp.asarray(utc_hour, dtype=jnp.float64)
    lat_arr = jnp.asarray(lat, dtype=jnp.float64)
    lon_arr = jnp.asarray(lon, dtype=jnp.float64)

    twopi = 2.0 * CMAQ_PI
    radm1 = 1.0 / PI180

    delta = yr - 1949.0
    leap = jnp.trunc(delta / 4.0)
    jd = 2432916.5 + 365.0 * delta + leap + day + 0.5
    time = jd - 2451545.0

    l_deg = jnp.mod(280.460 + 0.985674 * time, 360.0)
    g_deg = jnp.mod(357.528 + 0.9856003 * time, 360.0)
    g_rad = PI180 * g_deg

    sing = jnp.sin(g_rad)
    cosg = jnp.cos(g_rad)
    sin2g = 2.0 * sing * cosg
    cos2g = cosg * cosg - sing * sing

    lamda_deg = jnp.mod(l_deg + 1.915 * sing + 0.020 * sin2g, 360.0)
    epsilon_rad = PI180 * (23.429 - 4.0e-7 * time)
    lamda_rad = PI180 * lamda_deg

    num = jnp.cos(epsilon_rad) * jnp.sin(lamda_rad)
    den = jnp.cos(lamda_rad)
    alpha_rad = jnp.mod(jnp.arctan2(num, den), twopi)
    alpha_deg = radm1 * alpha_rad

    sindec = jnp.sin(epsilon_rad) * jnp.sin(lamda_rad)
    cosdec = jnp.sqrt(jnp.maximum(1.0 - sindec * sindec, 1.0e-30))

    eqt = l_deg - alpha_deg
    eqt = jnp.where(eqt > 350.0, eqt - 360.0, eqt)

    soldist = 1.00014 - 0.01671 * cosg - 0.00014 * cos2g
    rsqd = soldist * soldist

    lst = hr + lon_arr / 15.0
    hangle = 15.0 * (lst - 12.0) + eqt

    sinlat = jnp.sin(PI180 * lat_arr)
    coslat = jnp.cos(PI180 * lat_arr)
    cos_sza = sindec * sinlat + coslat * cosdec * jnp.cos(PI180 * hangle)
    cos_sza = jnp.minimum(cos_sza, 0.999998)

    cos_clamped = jnp.clip(cos_sza, -0.999998, 0.999998)
    sin_sza = jnp.sqrt(1.0 - cos_clamped * cos_clamped)
    lsunlight = cos_sza > cos_sza_min
    return cos_sza, sin_sza, rsqd, lsunlight


def compute_phot_surface_albedo(
    optics: OpticsTable,
    alb_ref_weights: jax.Array,
    cos_sza: jax.Array,
    lat: jax.Array,
    lon: jax.Array,
    year: jax.Array | float,
    doy: jax.Array | float,
    utc_hr: jax.Array | float,
    snocov: jax.Array | float = 0.0,
    seaice: jax.Array | float = 0.0,
    *,
    water_frac: jax.Array | None = None,
    scheme: str = "NLCD40",
    max_albedo: jax.Array | None = None,
) -> jax.Array:
    """Compute CMAQ spectral direct surface albedo (`PHOTOLYSIS_ALBEDO.F: GET_ALBEDO`).

    Exact differentiable port of CMAQ v6.0 `SURFACE_ALBEDO` with zenith-angle
    correction (including the `0.8` floor and `cos_sza <= 0` nighttime branch),
    hemispheric seasonal modulation (11-day lag, `sqrt(|SEA_MODULATE|)` guarded
    at `0` for finite AD), snow-cover amplification for land and sea ice (not
    open water), sea-ice coverage over `WATER_FRACTION`, and `MAXIMUM_ALBEDO`
    clamping.

    Note: `DIFFUSE_ALBEDO` computed in `PHOTOLYSIS_ALBEDO.F` is never read in
    CMAQ `phot.F` (which passes only `SURFACE_ALBEDO` to `NEW_OPTICS`).

    Args:
        optics: Parsed :class:`OpticsTable` from :func:`load_optics_data`.
        alb_ref_weights: Collapsed MODIS reference weights `(n_landuse_ref, *spatial)`
            produced by :func:`cmaq_jax.phot_data.collapse_lufrac_to_albedo_ref`,
            where `alb_ref_weights[L - 1] = sum_{V: map(V) == L} fac(V) * lufrac[V]`.
        cos_sza: Cosine of solar zenith angle, shape `(*spatial)` `[dimensionless]`.
        lat: Geographic latitude (North positive), shape `(*spatial)` `[deg]`.
        lon: Geographic longitude (East positive), shape `(*spatial)` `[deg]`.
        year: Calendar year (e.g. `2022.0`), shape `()` `[yr]`.
        doy: 1-based Julian day of year (`1..366`), shape `()` `[day]`.
        utc_hr: Decimal UTC hour in `[0, 24)`, shape `()` `[h]`.
        snocov: Fractional snow cover in `[0, 1]`, broadcastable to `(*spatial)`.
        seaice: Fractional sea-ice cover of water in `[0, 1]` (`METCRO2D: SEAICE`),
            broadcastable to `(*spatial)`.
        water_frac: Optional cell total water fraction (`WATER_FRACTION`, shape
            `(*spatial)`) used for `SFACTOR_SEAICE = SEAICE * WATER_FRACTION`.
            Defaults to `alb_ref_weights[optics.index_ocean_ref]` (exact for
            `NLCD40`, `MODIS`, `MODIS20`, `USGS24`, and `UNKNOWN`).
        scheme: Land-use scheme name used to compute `MAXIMUM_ALBEDO` when
            `max_albedo` is `None` (default `"NLCD40"`).
        max_albedo: Optional precomputed `MAXIMUM_ALBEDO`, shape `(n_wl,)`.

    Returns:
        Direct spectral surface albedo `SURFACE_ALBEDO`, shape `(*spatial, n_wl)`
        `[dimensionless]` in `float64`.
    """
    w_ref = jnp.asarray(alb_ref_weights, dtype=jnp.float64)
    cos_arr = jnp.asarray(cos_sza, dtype=jnp.float64)
    lat_arr = jnp.asarray(lat, dtype=jnp.float64)
    lon_arr = jnp.asarray(lon, dtype=jnp.float64)
    snocov_arr = jnp.broadcast_to(jnp.asarray(snocov, dtype=jnp.float64), cos_arr.shape)
    seaice_arr = jnp.broadcast_to(jnp.asarray(seaice, dtype=jnp.float64), cos_arr.shape)

    spatial_ndim = cos_arr.ndim
    ref_bcast = (slice(None),) + (None,) * spatial_ndim

    # Annual cycle frequency (PHOTOLYSIS_ALBEDO.F L173-177)
    yr_i = jnp.round(jax.lax.stop_gradient(jnp.asarray(year, dtype=jnp.float64))).astype(jnp.int64)
    jyfreq = jnp.where(
        (yr_i % 4) == 0,
        2.0 * CMAQ_PI / 366.0,
        2.0 * CMAQ_PI / 365.0,
    )

    # Seasonal modulation with 11-day lag and Southern Hemisphere pi shift (L691-702)
    currhr_lst = jnp.asarray(utc_hr, dtype=jnp.float64) + lon_arr / 15.0
    phase = jyfreq * (jnp.asarray(doy, dtype=jnp.float64) + currhr_lst / 24.0 + 11.0)
    phase = jnp.where(lat_arr >= 0.0, phase, phase + CMAQ_PI)
    sea_mod = jnp.cos(phase)

    # AD-safe sqrt(|sea_mod|) at sea_mod == 0 (equinox crossing)
    abs_sea = jnp.abs(sea_mod)
    sea_pos = abs_sea > 1.0e-30
    sqrt_sea = jnp.where(sea_pos, jnp.sqrt(jnp.where(sea_pos, abs_sea, 1.0)), 0.0)
    mscale = jnp.where(sea_mod >= 0.0, 0.5 * (1.0 + sqrt_sea), 0.5 * (1.0 - sqrt_sea))

    # Seasonal factor for land classes (L707-715: water and sea ice have no seasonal factor)
    sc = optics.season_coeff[ref_bcast]
    sfactor_ref = 1.0 / (1.0 + mscale[None, ...] * (sc - 1.0))

    # Zenith angle factor with 0.8 floor and cos_sza <= 0 nighttime branch (L718-739)
    cos_pos = jnp.maximum(cos_arr, 0.0)
    zc = optics.zenith_coeff[ref_bcast]
    zfactor_raw = jnp.maximum(0.8, (1.0 + zc) / (1.0 + 2.0 * cos_pos[None, ...] * zc))

    snow_free = jnp.maximum(1.0 - snocov_arr, 0.0)
    ice_free = jnp.maximum(1.0 - seaice_arr, 0.0)

    i_ocean = optics.index_ocean_ref
    i_ice = optics.index_sea_ice

    # Land contribution: all reference classes except ocean water (L771-776)
    zfactor_land = zfactor_raw * sfactor_ref
    land_snow_scale = snow_free[None, ...] + snocov_arr[None, ...] * optics.snow_coeff[ref_bcast]
    land_mask = (jnp.arange(optics.n_landuse_ref) != i_ocean)[ref_bcast]
    land_eff_w = jnp.where(land_mask, zfactor_land * land_snow_scale * w_ref, 0.0)
    albedo_land = jnp.einsum("r...,rw->...w", land_eff_w, optics.landuse_albedo_ref)

    # Open water contribution: ice-free fraction, no snow or seasonal factor (L746-749, L777-781)
    albedo_water = (
        (zfactor_raw[i_ocean] * ice_free * w_ref[i_ocean])[..., None]
        * optics.landuse_albedo_ref[i_ocean]
    )

    # Sea-ice contribution: SEAICE * WATER_FRACTION with snow and zenith factor (L751, L761-763, L783)
    wf = w_ref[i_ocean] if water_frac is None else jnp.broadcast_to(
        jnp.asarray(water_frac, dtype=jnp.float64), cos_arr.shape
    )
    seaice_snow_scale = snow_free + snocov_arr * optics.snow_coeff[i_ice]
    albedo_seaice = (
        (zfactor_raw[i_ice] * seaice_arr * wf * seaice_snow_scale)[..., None]
        * optics.landuse_albedo_ref[i_ice]
    )

    if max_albedo is None:
        max_alb = jnp.asarray(compute_scheme_max_albedo(optics, scheme), dtype=jnp.float64)
    else:
        max_alb = jnp.asarray(max_albedo, dtype=jnp.float64)

    return jnp.minimum(max_alb, albedo_land + albedo_water + albedo_seaice)


def compute_omi_o3_column_cmaq(
    jdates: jax.Array,
    t_prev: jax.Array,
    t_next: jax.Array,
    prev_idx: jax.Array,
    next_idx: jax.Array,
    maps: jax.Array,
    weights: jax.Array,
    polar: jax.Array,
    meta: jax.Array,
    lat: jax.Array,
    year: jax.Array | float,
    doy: jax.Array | float,
    utc_hr: jax.Array | float,
) -> jax.Array:
    """Evaluate total O3 column `[DU]` at a sync-step midpoint matching CMAQ `o3totcol.f` timing.

    CMAQ's `o3totcol.f` updates its bounding pair of daily OMI maps only when
    `jdate` changes (`if (jdate_prev .ne. jdate)`), holding the 00 UTC pair
    `(yesterday, today)` for the entire UTC day and linearly extrapolating
    (`x1 > 1`) after ~12 UTC. Uses precomputed regridded 2D maps stored in
    `grid.npz` (so midnight transitions switch cleanly without interpolating
    across dates and mid-day restarts match runs starting at 00 UTC).

    Preserves `o3totcol.f`'s exact missing-data weighting (`oz <= 0`), polar-cap
    blending (`lat >= max_lat` / `lat <= min_lat`), `300 DU` all-missing fallback,
    and `[100, 800] DU` clamping, with smooth finite derivatives in `utc_hr`.
    """
    yr_f = jnp.asarray(year, dtype=jnp.float64)
    doy_f = jnp.asarray(doy, dtype=jnp.float64)
    utc_f = jnp.asarray(utc_hr, dtype=jnp.float64)

    yr_i = jnp.round(jax.lax.stop_gradient(yr_f)).astype(jnp.int64)
    doy_i = jnp.round(jax.lax.stop_gradient(doy_f)).astype(jnp.int64)
    jdate_k = (yr_i * 1000 + doy_i).astype(jnp.int32)

    # Select precomputed pair for this UTC date (validated non-traced in run_3d_hour)
    matches = jnp.asarray(jdates, dtype=jnp.int32) == jdate_k
    d_idx = jnp.argmax(matches)

    is_leap = ((yr_i % 4) == 0) & (((yr_i % 100) != 0) | ((yr_i % 400) == 0))
    yr2day = jnp.where(is_leap, 1.0 / 366.0, 1.0 / 365.0)
    tdate = yr_f + (doy_f + utc_f / 24.0) * yr2day

    meta_arr = jnp.asarray(meta, dtype=jnp.float64)
    min_lat, max_lat, strdate, enddate = meta_arr[0], meta_arr[1], meta_arr[2], meta_arr[3]

    # Exact o3totcol.f date-range wrapping
    t_frac_yr = tdate - jnp.floor(jax.lax.stop_gradient(tdate))
    t_end_wrap = jnp.floor(enddate) + t_frac_yr
    t_end_wrap = jnp.where(t_end_wrap > enddate, t_end_wrap - 1.0, t_end_wrap)
    t_str_wrap = jnp.floor(strdate) + t_frac_yr
    t_str_wrap = jnp.where(t_str_wrap < strdate, t_str_wrap + 1.0, t_str_wrap)
    t_gap_wrap = jnp.where(tdate <= 1995.738, tdate - 1.0, tdate + 1.0)
    in_gap = (tdate >= 1994.899) & (tdate <= 1996.557)
    tdate_temp = jnp.where(
        tdate >= enddate,
        t_end_wrap,
        jnp.where(tdate <= strdate, t_str_wrap, jnp.where(in_gap, t_gap_wrap, tdate)),
    )

    tp = jnp.asarray(t_prev, dtype=jnp.float64)[d_idx]
    tn = jnp.asarray(t_next, dtype=jnp.float64)[d_idx]
    x1 = (tdate_temp - tp) / jnp.maximum(tn - tp, 1.0e-30)

    ip = jnp.asarray(prev_idx, dtype=jnp.int32)[d_idx]
    in_ = jnp.asarray(next_idx, dtype=jnp.int32)[d_idx]
    maps_arr = jnp.asarray(maps, dtype=jnp.float64)
    w_arr = jnp.asarray(weights, dtype=jnp.float64)

    oz_num = (1.0 - x1) * maps_arr[ip] + x1 * maps_arr[in_]
    total = (1.0 - x1) * w_arr[ip] + x1 * w_arr[in_]

    pol = jnp.asarray(polar, dtype=jnp.float64)[d_idx]
    np_oz = (1.0 - x1) * pol[0] + x1 * pol[1]
    np_has = pol[2] > 0.5
    sp_oz = (1.0 - x1) * pol[3] + x1 * pol[4]
    sp_has = pol[5] > 0.5

    lat_arr = jnp.asarray(lat, dtype=jnp.float64)
    tot_pos = total > 0.0
    tot_safe = jnp.where(tot_pos, total, 1.0)
    oz_mid = oz_num / tot_safe

    f_np = (lat_arr - max_lat) * 0.1
    oz_np = jnp.where(
        np_has,
        jnp.where(tot_pos, f_np * (np_oz / tot_safe) + (1.0 - f_np) * oz_mid, 300.0),
        oz_num,
    )
    f_sp = (lat_arr - min_lat) * 0.1
    oz_sp = jnp.where(
        sp_has,
        jnp.where(tot_pos, f_sp * (sp_oz / tot_safe) + (1.0 - f_sp) * oz_mid, 300.0),
        oz_num,
    )
    oz_std = jnp.where(tot_pos, oz_mid, 300.0)

    ozone = jnp.where(
        lat_arr >= max_lat,
        oz_np,
        jnp.where(lat_arr <= min_lat, oz_sp, oz_std),
    )
    return jnp.clip(ozone, 100.0, 800.0)


def _rquantum_acetone(
    temp: jax.Array,
    dens: jax.Array,
    wl_eff: jax.Array,
    wavenumber: jax.Array,
) -> jax.Array:
    """Relative total acetone QY correction (`RQUANTUM_ACETONE`, Blitz et al. 2004).

    Args:
        temp: Layer temperatures, shape `(nz,)` `[K]`.
        dens: Layer air number densities, shape `(nz,)` `[molec cm^-3]`.
        wl_eff: Effective wavelengths, shape `(n_wl,)` `[nm]`.
        wavenumber: Effective wavenumbers `1e7 / wl_eff`, shape `(n_wl,)` `[cm^-1]`.

    Returns:
        Relative quantum-yield factor, shape `(nz, n_wl)` `[dimensionless]`.
    """
    dens0 = 2.46e19
    t295 = (temp / 295.0)[:, None]
    d = dens[:, None]
    wl = wl_eff[None, :]
    wn = wavenumber[None, :]

    aa0 = 0.350 * (t295 ** -1.28)
    bb0 = 0.068 * (t295 ** -2.65)
    a0 = (aa0 / (1.0 - aa0)) * jnp.exp(bb0 * (wl - 248.0))
    phi_co = 1.0 / (1.0 + a0)
    del_phi_co = jnp.maximum(0.0, 1.0 - phi_co)

    # 248-302 nm branch
    aa1 = 1.600e-19 * (t295 ** -2.38)
    bb1 = 0.55e-3 * (t295 ** -3.19)
    a1 = aa1 * jnp.exp(-bb1 * (wn - 33113.0))
    phi_lo = del_phi_co / (1.0 + a1 * d)
    phi_lo0 = del_phi_co / (1.0 + a1 * dens0)

    # 302-349 nm branch
    aa2 = 1.62e-17 * (t295 ** -10.03)
    bb2 = 1.79e-3 * (t295 ** -1.364)
    a2 = aa2 * jnp.exp(-bb2 * (wn - 30488.0))

    aa3 = 26.29 * (t295 ** -6.59)
    bb3 = 5.72e-7 * (t295 ** -2.93)
    cc3 = 30006.0 * (t295 ** -0.064)
    a3 = aa3 * jnp.exp(-bb3 * (wn - cc3) ** 2)

    aa4 = 1.67e-15 * (t295 ** -7.25)
    bb4 = 2.08e-3 * (t295 ** -1.16)
    a4 = aa4 * jnp.exp(-bb4 * (wn - 30488.0))

    phi_hi = del_phi_co * (1.0 + a4 * d + a3) / ((1.0 + a2 * d + a3) * (1.0 + a4 * d))
    phi_hi0 = del_phi_co * (1.0 + a4 * dens0 + a3) / ((1.0 + a2 * dens0 + a3) * (1.0 + a4 * dens0))

    phi_ch3co = jnp.where(wl <= 302.0, phi_lo, phi_hi)
    phi_ch3co0 = jnp.where(wl <= 302.0, phi_lo0, phi_hi0)
    denom = phi_co + phi_ch3co0
    valid_denom = denom > 1.0e-10
    ratio = jnp.where(
        valid_denom,
        (phi_co + phi_ch3co) / jnp.where(valid_denom, denom, 1.0),
        1.0,
    )
    in_band = (wl >= 248.0) & (wl <= 349.0)
    return jnp.where(in_band, ratio, 1.0)


def _rqy_acetone_ch3co(
    temp: jax.Array,
    dens: jax.Array,
    wl_eff: jax.Array,
    wavenumber: jax.Array,
) -> jax.Array:
    """Relative CH3CO-channel acetone QY correction (`RQY_ACETONE_CH3CO`).

    Args:
        temp: Layer temperatures, shape `(nz,)` `[K]`.
        dens: Layer air number densities, shape `(nz,)` `[molec cm^-3]`.
        wl_eff: Effective wavelengths, shape `(n_wl,)` `[nm]`.
        wavenumber: Effective wavenumbers `1e7 / wl_eff`, shape `(n_wl,)` `[cm^-1]`.

    Returns:
        Relative quantum-yield factor, shape `(nz, n_wl)` `[dimensionless]`.
    """
    dens0 = 2.46e19
    t295 = (temp / 295.0)[:, None]
    d = dens[:, None]
    wl = wl_eff[None, :]
    wn = wavenumber[None, :]

    aa1 = 1.60e-19 * (t295 ** -2.38)
    bb1 = 0.55e-3 * (t295 ** -3.19)
    a1 = aa1 * jnp.exp(-bb1 * (wn - 33113.0))
    r_lo = (1.0 + a1 * dens0) / (1.0 + a1 * d)

    aa2 = 1.62e-17 * (t295 ** -10.03)
    bb2 = 1.79e-3 * (t295 ** -1.364)
    a2 = aa2 * jnp.exp(-bb2 * (wn - 30488.0))

    aa3 = 26.29 * (t295 ** -6.59)
    bb3 = 5.72e-7 * (t295 ** -2.93)
    cc3 = 30006.0 * (t295 ** -0.064)
    a3 = aa3 * jnp.exp(-bb3 * (wn - cc3) ** 2)

    aa4 = 1.67e-15 * (t295 ** -7.25)
    bb4 = 2.08e-3 * (t295 ** -1.16)
    a4 = aa4 * jnp.exp(-bb4 * (wn - 30488.0))

    phi_ch3co = (1.0 + a4 * d + a3) / ((1.0 + a2 * d + a3) * (1.0 + a4 * d))
    phi_ch3cos = ((1.0 + a2 * dens0 + a3) * (1.0 + a4 * dens0)) / (1.0 + a4 * dens0 + a3)
    r_hi = phi_ch3co * phi_ch3cos

    in_band = (wl >= 248.0) & (wl <= 349.0)
    return jnp.where(in_band, jnp.where(wl <= 302.0, r_lo, r_hi), 1.0)


def _rqy_glyoxal(
    temp: jax.Array,
    dens: jax.Array,
    wl_eff: jax.Array,
    wavenumber: jax.Array,
) -> jax.Array:
    """Glyoxal IUPAC 2013 QY adjustment (`RQY_GLYOXAL` in `CSQY_DATA.F`).

    Note: Matches CMAQ `CSQY_DATA.F` lines 2558-2565 identically (where
    `IQY_DENS0` evaluates `QY(DENS0)` and multiplies `QY(DENS) * IQY_DENS0`).

    Args:
        temp: Layer temperatures, shape `(nz,)` `[K]`.
        dens: Layer air number densities, shape `(nz,)` `[molec cm^-3]`.
        wl_eff: Effective wavelengths, shape `(n_wl,)` `[nm]`.
        wavenumber: Effective wavenumbers `1e7 / wl_eff`, shape `(n_wl,)` `[cm^-1]`.

    Returns:
        Quantum-yield adjustment factor, shape `(nz, n_wl)` `[dimensionless]`.
    """
    dens0 = 2.46e19
    t295 = (temp / 295.0)[:, None]
    d = dens[:, None]
    wl = wl_eff[None, :]
    wn_off = (wavenumber - 23800.0)[None, :]

    a1 = (6.48e-19 * (t295 ** -1.83)) * jnp.exp(-(7.60e-4 * (t295 ** -0.515)) * wn_off)
    a2 = (1.128e2 * (t295 ** -1.53)) * jnp.exp(-(4.61e-3 * (t295 ** -0.507)) * wn_off)
    a3 = (2.25e-16 * (t295 ** -9.18)) * jnp.exp(-(7.80e-4 * (t295 ** -7.03)) * wn_off)

    iqy_dens0 = (1.0 + a2 + a3 * dens0) / ((1.0 + a1 * dens0 + a2) * (1.0 + a3 * dens0))
    qy_dens = (1.0 + a2 + a3 * d) / ((1.0 + a1 * d + a2) * (1.0 + a3 * d))

    in_band = (wl > 250.0) & (wl < 460.0)
    return jnp.where(in_band, qy_dens * iqy_dens0, 1.0)


def interp_csqy(
    phot_table: PhotTable,
    temp: jax.Array,
    dens: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Interpolate absorption cross sections & quantum yields (`GET_CSQY`).

    Performs clamped linear interpolation over `phot_table.temp_ref` followed by
    all CMAQ `CSQY_DATA.F` temperature/density quantum-yield and cross-section
    adjustments.

    Args:
        phot_table: Parsed `PhotTable` PyTree from `load_csqy_data`.
        temp: Layer air temperatures, shape `(nz,)` `[K]`.
        dens: Layer air number densities, shape `(nz,)` `[molec cm^-3]`.

    Returns:
        Tuple `(csz, qyz)`:
            - `csz`: Ambient absorption cross sections,
              shape `(nz, n_wl, n_phot)` `[cm^2]`.
            - `qyz`: Ambient effective quantum yields,
              shape `(nz, n_wl, n_phot)` `[dimensionless]`.
    """
    t = jnp.asarray(temp, dtype=jnp.float64)
    d = jnp.asarray(dens, dtype=jnp.float64)
    t_ref = phot_table.temp_ref  # (n_temp,)
    n_temp = phot_table.n_temp

    t_clamped = jnp.clip(t, t_ref[0], t_ref[-1])
    # Interval index in [0, n_temp - 2] with exact piecewise-linear weights
    idx = jnp.clip(jnp.searchsorted(t_ref, t_clamped, side="right") - 1, 0, n_temp - 2)
    t_lo = t_ref[idx]
    t_hi = t_ref[idx + 1]
    w = (t_clamped - t_lo) / (t_hi - t_lo)  # (nz,)
    w3 = w[:, None, None]

    csz = phot_table.cs_ref[idx] + w3 * (phot_table.cs_ref[idx + 1] - phot_table.cs_ref[idx])
    qyz = phot_table.qy_ref[idx] + w3 * (phot_table.qy_ref[idx + 1] - phot_table.qy_ref[idx])

    wl = phot_table.wl_eff  # (n_wl,)
    wn = phot_table.wavenumber  # (n_wl,)
    t2 = t[:, None]
    d2 = d[:, None]

    # Static loop over photolysis reactions (resolved at JAX trace time)
    for ip, adj in enumerate(phot_table.csqy_adjust):
        if adj == ADJ_NONE:
            continue

        cs_p = csz[:, :, ip]
        qy_p = qyz[:, :, ip]

        if adj in (ADJ_ACETALDEHYDE, ADJ_HIGHER_ALDEHYDES):
            mask = qy_p > 1.0e-5
            qy_s = jnp.where(mask, qy_p, 1.0)
            qy_adj = jnp.clip(1.0 / (1.0 + (1.0 / qy_s - 1.0) * d2 * 4.0568e-20), 0.0, 1.0)
            qyz = qyz.at[:, :, ip].set(jnp.where(mask, qy_adj, qy_p))

        elif adj == ADJ_CH3CHO_IUPAC2013:
            mask = qy_p > 1.0e-5
            denom = phot_table.iphi0_ch3cho[None, :] + phot_table.kch3cho[None, :] * d2
            qy_adj = jnp.clip(qy_p * phot_table.iphis_ch3cho[None, :] / denom, 0.0, 1.0)
            qyz = qyz.at[:, :, ip].set(jnp.where(mask, qy_adj, qy_p))

        elif adj == ADJ_NBUTYRALDEHYDE:
            mask = qy_p > 1.0e-5
            qy_adj = jnp.clip(
                qy_p * (1.81 + 4.919e-3 * t2) / (1.81 + 2.0e-22 * d2 * t2),
                0.0,
                1.0,
            )
            qyz = qyz.at[:, :, ip].set(jnp.where(mask, qy_adj, qy_p))

        elif adj == ADJ_METHYL_VINYL_KETONE_JPL19:
            qy_adj = jnp.clip(qy_p * 27.678 / (5.5 + 4.6e-19 * d2), 0.0, 1.0)
            qyz = qyz.at[:, :, ip].set(qy_adj)

        elif adj in (ADJ_METHYL_VINYL_KETONE, ADJ_METHYL_ACROLEIN):
            qy_adj = jnp.clip(qy_p * 118.4 / (5.5 + 4.6e-19 * d2), 0.0, 1.0)
            qyz = qyz.at[:, :, ip].set(qy_adj)

        elif adj == ADJ_METHYL_ETHYL_KETONE:
            mask = qy_p > 0.0
            qy_adj = jnp.clip(
                qy_p * (0.96 + 5.66639e-3 * t2) / (0.96 + 2.29874e-22 * d2 * t2),
                0.0,
                1.0,
            )
            qyz = qyz.at[:, :, ip].set(jnp.where(mask, qy_adj, qy_p))

        elif adj == ADJ_BIACETYL:
            mask = qy_p > 0.0
            qy_adj = jnp.clip(
                qy_p * (1.0 + 1.37662e-2 * t2) / (1.0 + 5.19481e-22 * d2 * t2),
                0.0,
                1.0,
            )
            qyz = qyz.at[:, :, ip].set(jnp.where(mask, qy_adj, qy_p))

        elif adj == ADJ_METHYL_GLYOXAL_IUPAC04:
            in_wl = (wl > 240.0) & (wl < 500.0)
            mask = (qy_p > 0.0) & in_wl[None, :]
            press = 1.03547e-19 * t2 * d2
            factor = 2.5524 * t2
            le370 = (wl <= 370.0)[None, :]
            press = jnp.where(le370, jnp.maximum(400.0, press), press)
            factor = jnp.where(le370, jnp.maximum(400.0, factor), factor)
            iphi0 = phot_table.iphi0_mgly[None, :]
            km = phot_table.kmgly[None, :]
            qy_adj = jnp.clip(
                qy_p * (iphi0 + km * factor) / (iphi0 + km * press),
                0.0,
                1.0,
            )
            qyz = qyz.at[:, :, ip].set(jnp.where(mask, qy_adj, qy_p))

        elif adj == ADJ_ACROLEIN:
            qy_hi = 153.5 * qy_p * (4.0e-3 + 1.0 / (8.6e-2 + 1.613e-17 * d2))
            qy_lo = 12.431 * qy_p
            qy_adj = jnp.clip(jnp.where(d2 >= 8.0e17, qy_hi, qy_lo), 0.0, 1.0)
            qyz = qyz.at[:, :, ip].set(qy_adj)

        elif adj == ADJ_FORMALDEHYDE_MOLECULAR:
            if phot_table.idx_form_r >= 0:
                in_wl = (wl > 329.0)[None, :]
                mask = (qy_p > 0.0) & in_wl
                qy_rad = jnp.minimum(qyz[:, :, phot_table.idx_form_r], 1.0 - 1.0e-7)
                beta = 1.0 / (1.0 - qy_rad)
                qy_s = jnp.where(mask, qy_p, 1.0)
                inv_diff = 1.0 / qy_s - beta
                dwl = (wl - 329.0)[None, :]

                p_mid = 1.36312e-22 * d2 * t2
                a_mid = inv_diff * (1.0 + 0.05 * dwl * ((t2 - 80.0) * 0.0125))
                p_lo = 3.0e-20 * d2
                a_lo = inv_diff * (1.0 + 0.0875 * dwl)
                p_hi = 4.09e-20 * d2
                a_hi = inv_diff * (1.0 + 0.1375 * dwl)

                press = jnp.where(t2 <= 220.0, p_lo, jnp.where(t2 >= 300.0, p_hi, p_mid))
                alpha = jnp.where(t2 <= 220.0, a_lo, jnp.where(t2 >= 300.0, a_hi, a_mid))

                denom = beta + press * alpha
                denom_safe = jnp.where(mask, denom, 1.0)
                qy_adj = jnp.clip(
                    qy_p * (beta + 3.3601e-3 * t2 * alpha) / denom_safe,
                    0.0,
                    1.0,
                )
                qyz = qyz.at[:, :, ip].set(jnp.where(mask, qy_adj, qy_p))

        elif adj == ADJ_ACETONE:
            if ip == phot_table.idx_acet:
                op0 = phot_table.acetone_op0  # (2, 7)
                yy30 = phot_table.acetone_yy30[None, :]  # (1, 7)
                cs_adj = (
                    (298.0 - t2) * op0[0][None, :] + (t2 - 235.0) * op0[1][None, :]
                ) / (63.0 * (1.0 + yy30 * d2))
                csz = csz.at[:, :, ip].set(cs_adj)
                qyz = qyz.at[:, :, ip].set(jnp.ones_like(qy_p))
            else:
                rq = _rquantum_acetone(t, d, wl, wn)
                qyz = qyz.at[:, :, ip].set(jnp.clip(rq * qy_p, 0.0, 1.0))

        elif adj == ADJ_ACETONE_CH3CO:
            rq = _rqy_acetone_ch3co(t, d, wl, wn)
            qyz = qyz.at[:, :, ip].set(jnp.clip(rq * qy_p, 0.0, 1.0))

        elif adj == ADJ_GLYOXAL_IUPAC_2013:
            rq = _rqy_glyoxal(t, d, wl, wn)
            qyz = qyz.at[:, :, ip].set(jnp.clip(rq * qy_p, 0.0, phot_table.max_gly_r[None, :]))

        elif adj == ADJ_KETONE_LEGACY:
            csz = csz.at[:, :, ip].set(cs_p / (1.0 + 0.80e-19 * d2))

        elif adj in (ADJ_KETONE_RACM2, ADJ_GLYOXAL_RACM2):
            mask = (qy_p > 1.0e-5) & (qy_p < 0.9999)
            qy_s = jnp.where(mask, qy_p, 0.5)
            qy_adj = jnp.clip(1.0 / (1.0 + 4.057e-20 * d2 * (1.0 / qy_s - 1.0)), 0.0, 1.0)
            qyz = qyz.at[:, :, ip].set(jnp.where(mask, qy_adj, qy_p))

        elif adj == ADJ_METHYL_GLYOXAL_LEGACY:
            csz = csz.at[:, :, ip].set(cs_p / (1.0 + 1.67e-19 * d2))

    return csz, qyz


def compute_cfrac_3d(
    temp: jax.Array,
    pres_pa: jax.Array,
    qv: jax.Array,
    qc: jax.Array,
    qi: jax.Array | None = None,
    qs: jax.Array | None = None,
    qg: jax.Array | None = None,
) -> jax.Array:
    """Compute 3D/1D resolved cloud fraction (`PHOT_MET_DATA.F:CAL_CFRAC_3D`).

    Exact differentiable JAX port of CMAQ v6.0's Randall (1994) / Ferrier (2002)
    cloud-fraction parameterization (``PHOT_MET_DATA.F`` lines 880-1095). Rain
    mixing ratio ``QR`` is intentionally excluded, matching CMAQ.

    Args:
        temp: Air temperature, shape ``(...)`` ``[K]``.
        pres_pa: Air pressure, shape ``(...)`` ``[Pa]``.
        qv: Water vapor mixing ratio, shape ``(...)`` ``[kg kg^-1]``.
        qc: Cloud liquid water mixing ratio, shape ``(...)`` ``[kg kg^-1]``.
        qi: Optional cloud ice mixing ratio, shape ``(...)`` ``[kg kg^-1]``.
        qs: Optional snow mixing ratio, shape ``(...)`` ``[kg kg^-1]``.
        qg: Optional graupel mixing ratio, shape ``(...)`` ``[kg kg^-1]``.

    Returns:
        Resolved cloud fraction ``cfrac_3d`` in ``[0, 1]``, shape ``(...)`` ``[1]``.
    """
    ta = jnp.asarray(temp, dtype=jnp.float64)
    p_pa = jnp.asarray(pres_pa, dtype=jnp.float64)
    qv_arr = jnp.asarray(qv, dtype=jnp.float64)
    qc_arr = jnp.maximum(jnp.asarray(qc, dtype=jnp.float64), 0.0)

    if qi is None and qs is None and qg is None:
        # QC_AVAIL only branch (PHOT_MET_DATA.F L1020-1033)
        qcld = qc_arr
        has_qcld = qcld >= _CF_QCLDMIN
        wht = jnp.where(has_qcld & (ta <= 273.15), 1.0, 0.0)
    else:
        qi_arr = (
            jnp.zeros_like(qc_arr)
            if qi is None
            else jnp.maximum(jnp.asarray(qi, dtype=jnp.float64), 0.0)
        )
        qs_arr = (
            jnp.zeros_like(qc_arr)
            if qs is None
            else jnp.maximum(jnp.asarray(qs, dtype=jnp.float64), 0.0)
        )
        qg_arr = (
            jnp.zeros_like(qc_arr)
            if qg is None
            else jnp.maximum(jnp.asarray(qg, dtype=jnp.float64), 0.0)
        )
        qice_tot = qi_arr + qs_arr + qg_arr
        qcld = qc_arr + qice_tot
        has_qcld = qcld >= _CF_QCLDMIN
        qcld_safe = jnp.where(has_qcld, qcld, 1.0)
        wht = jnp.where(has_qcld, qice_tot / qcld_safe, 0.0)

    tc = ta - _CF_SVPT0
    esw = _CF_SVP1 * jnp.exp(_CF_SVP2 * tc / jnp.maximum(ta - _CF_SVP3, 1.0))
    esi = _CF_SVP1 * jnp.exp(_CF_SVPI2 * tc / jnp.maximum(ta - _CF_SVPI3, 1.0))
    qvsw = _CF_EP_2 * esw / jnp.maximum(p_pa - esw, 1.0)
    qvsi = _CF_EP_2 * esi / jnp.maximum(p_pa - esi, 1.0)
    qvs_weight = qvsw + wht * (qvsi - qvsw)

    rhum = jnp.maximum(qv_arr, 0.0) / jnp.maximum(qvs_weight, 1.0e-30)
    subsat = jnp.maximum(1.0e-10, _CF_RHGRID * qvs_weight - qv_arr)
    denom = subsat ** _CF_GAMMA
    arg = jnp.maximum(-6.9, -_CF_ALPHA0 * qcld / denom)

    # Double-where guard on rh_ratio**0.25 at rh_ratio == 0 for 1st/2nd AD
    rh_ratio = rhum / _CF_RHGRID
    rh_pos = rh_ratio > 0.0
    rh_safe = jnp.where(rh_pos, rh_ratio, 1.0)
    rh_pow = jnp.where(rh_pos, rh_safe ** _CF_PEXP, 0.0)

    cfrac_sub = rh_pow * (1.0 - jnp.exp(arg))
    cfrac = jnp.where(has_qcld, jnp.where(rhum >= _CF_RHGRID, 1.0, cfrac_sub), 0.0)
    return jnp.where(cfrac < 0.01, 0.0, cfrac)


def apply_cfrac_2d_filter(cldfrac: jax.Array, zf: jax.Array) -> jax.Array:
    """Apply CMAQ ``PHOT_MET_DATA.F`` L519-551 ``CFRAC_2D`` column-thickness filter.

    Zeroes a column's resolved cloud fraction if the total vertical thickness of
    layers with ``cldfrac > 0`` is strictly less than ``1.0 m``.

    Args:
        cldfrac: Layer cloud fraction (bottom-up), shape ``(nz, ...)`` ``[1]``.
        zf: Full-level heights AGL (bottom-up), shape ``(nz, ...)`` ``[m]``.

    Returns:
        Filtered cloud fraction, shape ``(nz, ...)`` ``[1]``.
    """
    cf = jnp.asarray(cldfrac, dtype=jnp.float64)
    zf_arr = jnp.asarray(zf, dtype=jnp.float64)
    dz = jnp.concatenate([zf_arr[:1], zf_arr[1:] - zf_arr[:-1]], axis=0)
    sum_w = jnp.sum(jnp.where(cf > 0.0, dz, 0.0), axis=0)
    return jnp.where(sum_w[None, ...] >= 1.0, cf, 0.0)


def aggreg_size_effective(hydro_type: int, q: jax.Array) -> jax.Array:
    """Compute effective size of rain, snow, or graupel (`CLOUD_OPTICS.F:aggreg_size_effective`).

    Integrates an exponential particle size distribution via CMAQ's exact 32-point
    modified Gauss-Laguerre quadrature (`CLOUD_OPTICS.F` lines 705-823).

    Args:
        hydro_type: ``1`` = rain (effective radius), ``2`` = snow (effective
            diameter), ``3`` = graupel (effective diameter).
        q: Hydrometeor mass concentration, shape ``(...)`` ``[g m^-3]``.

    Returns:
        Effective size ``reff`` / ``deff``, shape ``(...)`` ``[um]``.
    """
    q_arr = jnp.asarray(q, dtype=jnp.float64)
    if hydro_type == 1:
        n0, chi, factor, dmin = _N0_RAIN, _CHI_RAIN, 1.0e4, _DMIN_RAIN
    elif hydro_type == 2:
        n0, chi, factor, dmin = _N0_SNOW, _CHI_SNOW, 2.0e4, _DMIN_SNOW
    elif hydro_type == 3:
        n0, chi, factor, dmin = _N0_GRAU, _CHI_GRAU, 2.0e4, _DMIN_GRAU
    else:
        raise ValueError(f"hydro_type must be 1 (rain), 2 (snow), or 3 (graupel); got {hydro_type}")

    q_gt = q_arr > _AGGREG_LIMIT
    q_safe = jnp.where(q_gt, q_arr, 1.0)
    lamda = chi * (1.0 / q_safe) ** 0.25  # (...)

    arg_raw = lamda[..., None] * _GL32_XK  # (..., 32)
    arg_ok = arg_raw >= _CLOUD_LOG_SMALLEST
    arg_safe = jnp.where(arg_ok, arg_raw, 0.0)
    psd = jnp.where(arg_ok, n0 * jnp.exp(arg_safe), 0.0)
    comp = _GL32_NEWTOTALW * psd
    sum2 = jnp.sum(comp, axis=-1)
    sum1 = jnp.sum(_GL32_XK * comp, axis=-1)

    sum2_ok = sum2 >= _CLOUD_SMALLEST
    sum2_safe = jnp.where(sum2_ok, sum2, 1.0)
    return jnp.where(q_gt & sum2_ok, factor * (sum1 / sum2_safe), dmin)


def _fu_ice_aggregate_optics(
    optics_table: OpticsTable,
    q_arr: jax.Array,
    hydro_type: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fu (1996) + RRTMG v3.9 optics for snow (`hydro_type=2`) or graupel (`hydro_type=3`).

    Args:
        optics_table: Parsed :class:`OpticsTable`.
        q_arr: Snow or graupel water content (non-negative), shape ``(nz,)`` ``[g m^-3]``.
        hydro_type: ``2`` (snow) or ``3`` (graupel).

    Returns:
        Tuple ``(ext, scat, asy_scat)``, each shape ``(nz, n_wl)``
        (``[m^-1]``, ``[m^-1]``, ``[m^-1]``), zeroed where ``q_arr <= _CLDMIN``.
    """
    min_d = optics_table.diameter_ice[0]
    max_d = optics_table.diameter_ice[-1]
    min_dge = min_d + _CLD_LOW
    max_dge = max_d - _CLD_LOW
    max_dge_squ = max_dge * max_dge

    deff_raw = aggreg_size_effective(hydro_type, q_arr)  # (nz,) [um]

    # RRTMG v3.9 effective-content rescaling when deff >= maxi_diameter_ice
    over_max = deff_raw >= max_d
    deff_safe = jnp.where(over_max, deff_raw, 1.0)
    hydro_content = jnp.where(
        over_max,
        q_arr * max_dge_squ / (deff_safe * deff_safe),
        q_arr,
    )
    deff = jnp.clip(deff_raw, min_dge, max_dge)

    delta_d = optics_table.diameter_ice[1] - optics_table.diameter_ice[0]
    freq_d = 1.0 / delta_d
    n_diam = optics_table.n_diameter_ice

    factor_i = freq_d * (deff - min_d)
    idx_i_raw = jnp.floor(factor_i).astype(jnp.int32)
    fint_i = jnp.maximum(factor_i - idx_i_raw.astype(jnp.float64), 0.0)[:, None]
    idx_i1 = jnp.clip(idx_i_raw, 1, n_diam - 1)
    ii0 = idx_i1 - 1

    ext_i = optics_table.ice_ext[ii0] + fint_i * (
        optics_table.ice_ext[ii0 + 1] - optics_table.ice_ext[ii0]
    )
    ssa_i = (
        1.0
        - optics_table.ice_coa[ii0]
        + fint_i * (optics_table.ice_coa[ii0 + 1] - optics_table.ice_coa[ii0])
    )
    asy_i = optics_table.ice_asy[ii0] + fint_i * (
        optics_table.ice_asy[ii0 + 1] - optics_table.ice_asy[ii0]
    )
    del_i = optics_table.ice_del[ii0] + fint_i * (
        optics_table.ice_del[ii0 + 1] - optics_table.ice_del[ii0]
    )

    ssa_i_safe = jnp.where(ssa_i > _CLD_LOW, ssa_i, 1.0)
    forwice = jnp.where(ssa_i > _CLD_LOW, del_i + 0.5 / ssa_i_safe, _CLD_HIGH)
    asy_i = jnp.where(
        asy_i >= 1.0, asy_i - _CLD_LOW, jnp.where(asy_i <= 0.0, asy_i + _CLD_LOW, asy_i)
    )
    forwice = jnp.minimum(forwice, asy_i)

    # Fu (1996) Appendix A forward-peak delta rescaling
    denom_i = 1.0 - forwice * ssa_i
    ext_s = denom_i * ext_i * hydro_content[:, None]
    ssa_s = ssa_i * (1.0 - forwice) / denom_i
    asy_s = (asy_i - forwice) / (1.0 - forwice)
    scat_s = ssa_s * ext_s

    has_q = (q_arr > _CLDMIN)[:, None]
    return (
        jnp.where(has_q, ext_s, 0.0),
        jnp.where(has_q, scat_s, 0.0),
        jnp.where(has_q, asy_s * scat_s, 0.0),
    )


def compute_aggregate_optics(
    optics_table: OpticsTable,
    rwc: jax.Array | None,
    swc: jax.Array | None,
    gwc: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute rain, snow, and graupel aggregate cloud optics (`CLOUD_OPTICS.F:get_aggregate_optics`).

    Matches ``CLOUD_OPTICS.F`` lines 826-1168 verbatim:
    - Rain: Goddard Radiation Model (Chou & Suarez 1999) ``ext = 3e-3 * rwc``,
      ``ssa = 1 - 1e-6``, ``asy = 0.883``.
    - Snow & Graupel: 32-point Gauss-Laguerre effective diameter + RRTMG v3.9
      ``max_dge_squ / deff^2`` scaling + Fu (1996) LUT and forward-peak rescaling.

    Args:
        optics_table: Parsed :class:`OpticsTable`.
        rwc: Optional rain water content (bottom-up), shape ``(nz,)`` ``[g m^-3]``.
        swc: Optional snow water content (bottom-up), shape ``(nz,)`` ``[g m^-3]``.
        gwc: Optional graupel water content (bottom-up), shape ``(nz,)`` ``[g m^-3]``.

    Returns:
        Tuple ``(agg_ext, agg_scat, agg_asy)`` of shape ``(nz, n_wl)``:
            - ``agg_ext``: Aggregate extinction coefficient ``[m^-1]``.
            - ``agg_scat``: Aggregate scattering coefficient ``[m^-1]``.
            - ``agg_asy``: Aggregate asymmetry factor ``[1]``.
    """
    ref = next((x for x in (rwc, swc, gwc) if x is not None), None)
    if ref is None:
        raise ValueError("At least one of rwc, swc, or gwc must be provided.")
    nz = jnp.asarray(ref).shape[0]
    n_wl = optics_table.n_wl

    agg_ext = jnp.full((nz, n_wl), _CLDMIN, dtype=jnp.float64)
    agg_scat = jnp.full((nz, n_wl), _CLDTINY, dtype=jnp.float64)
    agg_asy_scat = jnp.zeros((nz, n_wl), dtype=jnp.float64)

    if rwc is not None:
        rwc_arr = jnp.maximum(jnp.asarray(rwc, dtype=jnp.float64), 0.0)
        has_rwc = (rwc_arr > _CLDMIN)[:, None]
        rain_ext_c = 3.0e-3
        rain_scat_c = _CLD_HIGH * rain_ext_c
        rain_asy_c = 0.883
        r_ext = rain_ext_c * rwc_arr[:, None]
        r_scat = rain_scat_c * rwc_arr[:, None]
        agg_ext = jnp.where(has_rwc, r_ext, agg_ext)
        agg_scat = jnp.where(has_rwc, r_scat, agg_scat)
        agg_asy_scat = jnp.where(has_rwc, rain_asy_c * r_scat, agg_asy_scat)

    if swc is not None:
        swc_arr = jnp.maximum(jnp.asarray(swc, dtype=jnp.float64), 0.0)
        s_ext, s_scat, s_asy_scat = _fu_ice_aggregate_optics(optics_table, swc_arr, 2)
        agg_ext = agg_ext + s_ext
        agg_scat = agg_scat + s_scat
        agg_asy_scat = agg_asy_scat + s_asy_scat

    if gwc is not None:
        gwc_arr = jnp.maximum(jnp.asarray(gwc, dtype=jnp.float64), 0.0)
        g_ext, g_scat, g_asy_scat = _fu_ice_aggregate_optics(optics_table, gwc_arr, 3)
        agg_ext = agg_ext + g_ext
        agg_scat = agg_scat + g_scat
        agg_asy_scat = agg_asy_scat + g_asy_scat

    # agg_scat >= _CLDTINY > 0 everywhere, so normalization is always safe & smooth
    agg_asy = agg_asy_scat / agg_scat
    return agg_ext, agg_scat, agg_asy


def compute_cloud_optics(
    optics_table: OpticsTable,
    temp: jax.Array,
    dz: jax.Array,
    lwc: jax.Array,
    iwc: jax.Array,
    cldfrac: jax.Array,
    *,
    rwc: jax.Array | None = None,
    swc: jax.Array | None = None,
    gwc: jax.Array | None = None,
    cloud_layering: bool | jax.Array = True,
    owater_frac: jax.Array | float = 0.0,
    seaice_frac: jax.Array | float = 0.0,
    snow_frac: jax.Array | float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute layer cloud optical depth, scattering depth, and asymmetry factor (`CLOUD_OPTICS.F`).

    Implements CMAQ's Hu & Stamnes (1993) liquid droplet parameterization
    (`relcalc`, `get_droplet_optics`), Fu (1996) ice crystal parameterization
    (`general_effective_size`, `get_ice_optics`), and optional rain/snow/graupel
    aggregate hydrometeor optics (`get_aggregate_optics`) with `cldfrac**0.5`
    random cloud overlap layering.

    Args:
        optics_table: Parsed `OpticsTable` PyTree from `load_optics_data`.
        temp: Layer air temperatures, shape `(nz,)` `[K]`.
        dz: Layer geometric thicknesses, shape `(nz,)` `[m]`.
        lwc: Cloud liquid water content, shape `(nz,)` `[g m^-3]`.
        iwc: Cloud ice water content, shape `(nz,)` `[g m^-3]`.
        cldfrac: Layer cloud fraction in `[0, 1]`, shape `(nz,)` `[dimensionless]`.
        rwc: Optional rain water content, shape `(nz,)` `[g m^-3]`.
        swc: Optional snow water content, shape `(nz,)` `[g m^-3]`.
        gwc: Optional graupel water content, shape `(nz,)` `[g m^-3]`.
        cloud_layering: Scalar `bool` or per-layer `(nz,)` `bool` array. Where
            `True` (resolved clouds), scale optical depth by `sqrt(cldfrac)`;
            where `False` (ACM subgrid clouds), scale linearly by `cldfrac`.
        owater_frac: Open-water surface fraction in `[0, 1]`, shape `()` `[-]`.
        seaice_frac: Sea-ice surface fraction in `[0, 1]`, shape `()` `[-]`.
        snow_frac: Snow-cover surface fraction in `[0, 1]`, shape `()` `[-]`.

    Returns:
        Tuple `(dt_cld, dtscat_cld, g_cld)`:
            - `dt_cld`: Layer cloud total optical depth, shape `(nz, n_wl)` `[-]`.
            - `dtscat_cld`: Layer cloud scattering optical depth, shape `(nz, n_wl)` `[-]`.
            - `g_cld`: Layer cloud asymmetry factor, shape `(nz, n_wl)` `[-]`.
    """
    t = jnp.asarray(temp, dtype=jnp.float64)
    dz_arr = jnp.asarray(dz, dtype=jnp.float64)
    lwc_arr = jnp.maximum(jnp.asarray(lwc, dtype=jnp.float64), 0.0)
    iwc_arr = jnp.maximum(jnp.asarray(iwc, dtype=jnp.float64), 0.0)
    cf = jnp.clip(jnp.asarray(cldfrac, dtype=jnp.float64), 0.0, 1.0)
    ow = jnp.clip(jnp.asarray(owater_frac, dtype=jnp.float64), 0.0, 1.0)
    si = jnp.clip(jnp.asarray(seaice_frac, dtype=jnp.float64), 0.0, 1.0)
    sn = jnp.clip(jnp.asarray(snow_frac, dtype=jnp.float64), 0.0, 1.0)

    # --- 1. Liquid droplet optics (relcalc + get_droplet_optics) ---
    rel = 8.0 + 6.0 * jnp.clip(0.05 * (273.16 - t), 0.0, 1.0)
    rel = rel + (14.0 - rel) * sn
    rel = rel + (14.0 - rel) * ow
    rel = rel + (14.0 - rel) * si

    delta_r = optics_table.radius_liquid[1] - optics_table.radius_liquid[0]
    freq_r = 1.0 / delta_r
    init_r = optics_table.radius_liquid[0] - delta_r
    n_rad = optics_table.n_radius_liquid

    # 1-based Fortran index -> 0-based JAX index
    idx_l1 = jnp.clip(jnp.floor(rel - init_r).astype(jnp.int32), 1, n_rad - 1)
    fint_l = jnp.maximum(freq_r * (rel - init_r - idx_l1.astype(jnp.float64)), 0.0)[:, None]
    il0 = idx_l1 - 1

    ext_l = optics_table.liq_ext[il0] + fint_l * (
        optics_table.liq_ext[il0 + 1] - optics_table.liq_ext[il0]
    )
    # Match exact CLOUD_OPTICS.F line 647-653 SSA formula
    ssa_l = (
        1.0
        - optics_table.liq_coa[il0]
        + fint_l * (optics_table.liq_coa[il0 + 1] - optics_table.liq_coa[il0])
    )
    ssa_l = jnp.where(ssa_l <= 0.0, ssa_l + _CLD_LOW, jnp.where(ssa_l >= 1.0, ssa_l - _CLD_LOW, ssa_l))
    asy_l = optics_table.liq_asy[il0] + fint_l * (
        optics_table.liq_asy[il0 + 1] - optics_table.liq_asy[il0]
    )

    has_lwc = (lwc_arr > _CLDMIN)[:, None]
    liq_ext = jnp.where(has_lwc, ext_l * lwc_arr[:, None], _CLDMIN)
    liq_scat = jnp.where(has_lwc, ssa_l * (ext_l * lwc_arr[:, None]), _CLDTINY)
    liq_asy = jnp.where(has_lwc, asy_l, 0.0)

    # --- 2. Ice crystal optics (general_effective_size + get_ice_optics) ---
    idx_t1 = jnp.where(
        t <= 179.0,
        1,
        jnp.where(t >= 273.0, 94, jnp.maximum(jnp.floor(t - 179.0).astype(jnp.int32), 1)),
    )
    corr_t = t - jnp.trunc(t)
    it0 = idx_t1 - 1
    re_ice = _ICE_RETAB[it0] + (_ICE_RETAB[it0 + 1] - _ICE_RETAB[it0]) * corr_t

    min_d = optics_table.diameter_ice[0]
    max_d = optics_table.diameter_ice[-1]
    dge = jnp.clip(1.0315 * re_ice, min_d + _CLD_LOW, max_d - _CLD_LOW)

    delta_d = optics_table.diameter_ice[1] - optics_table.diameter_ice[0]
    freq_d = 1.0 / delta_d
    n_diam = optics_table.n_diameter_ice

    factor_i = freq_d * (dge - min_d)
    idx_i_raw = jnp.floor(factor_i).astype(jnp.int32)
    fint_i = jnp.maximum(factor_i - idx_i_raw.astype(jnp.float64), 0.0)[:, None]
    idx_i1 = jnp.clip(idx_i_raw, 1, n_diam - 1)
    ii0 = idx_i1 - 1

    ext_i = optics_table.ice_ext[ii0] + fint_i * (
        optics_table.ice_ext[ii0 + 1] - optics_table.ice_ext[ii0]
    )
    ssa_i = (
        1.0
        - optics_table.ice_coa[ii0]
        + fint_i * (optics_table.ice_coa[ii0 + 1] - optics_table.ice_coa[ii0])
    )
    asy_i = optics_table.ice_asy[ii0] + fint_i * (
        optics_table.ice_asy[ii0 + 1] - optics_table.ice_asy[ii0]
    )
    del_i = optics_table.ice_del[ii0] + fint_i * (
        optics_table.ice_del[ii0 + 1] - optics_table.ice_del[ii0]
    )

    ssa_i_safe = jnp.where(ssa_i > _CLD_LOW, ssa_i, 1.0)
    forwice = jnp.where(ssa_i > _CLD_LOW, del_i + 0.5 / ssa_i_safe, _CLD_HIGH)
    asy_i = jnp.where(asy_i >= 1.0, asy_i - _CLD_LOW, jnp.where(asy_i <= 0.0, asy_i + _CLD_LOW, asy_i))
    forwice = jnp.minimum(forwice, asy_i)

    # Fu (1996) Appendix A forward-peak delta rescaling
    denom_ice = 1.0 - forwice * ssa_i
    ext_i_scaled = denom_ice * ext_i
    ssa_i_scaled = ssa_i * (1.0 - forwice) / denom_ice
    asy_i_scaled = (asy_i - forwice) / (1.0 - forwice)

    has_iwc = (iwc_arr > _CLDMIN)[:, None]
    ice_ext = jnp.where(has_iwc, ext_i_scaled * iwc_arr[:, None], _CLDMIN)
    ice_scat = jnp.where(has_iwc, ssa_i_scaled * (ext_i_scaled * iwc_arr[:, None]), _CLDTINY)
    ice_asy = jnp.where(has_iwc, asy_i_scaled, 0.0)

    # --- 3. Combine hydrometeors & apply cloud fraction layering (NEW_OPTICS) ---
    has_cld = cf > 0.0
    cf_safe = jnp.where(has_cld, cf, 1.0)
    if isinstance(cloud_layering, bool):
        layering_pos = jnp.sqrt(cf_safe) if cloud_layering else cf_safe
    else:
        layering_pos = jnp.where(
            jnp.asarray(cloud_layering, dtype=jnp.bool_), jnp.sqrt(cf_safe), cf_safe
        )
    layering = jnp.where(has_cld, layering_pos, 0.0)[:, None]
    scale = dz_arr[:, None] * layering

    if rwc is None and swc is None and gwc is None:
        dt_cld = (liq_ext + ice_ext) * scale
        dtscat_cld = (liq_scat + ice_scat) * scale
        g_num = (liq_asy * liq_scat + ice_asy * ice_scat) * scale
    else:
        agg_ext, agg_scat, agg_asy = compute_aggregate_optics(optics_table, rwc, swc, gwc)
        dt_cld = (liq_ext + ice_ext + agg_ext) * scale
        dtscat_cld = (liq_scat + ice_scat + agg_scat) * scale
        g_num = (liq_asy * liq_scat + ice_asy * ice_scat + agg_asy * agg_scat) * scale

    scat_gt = dtscat_cld > 1.0e-6
    dtscat_safe = jnp.where(scat_gt, dtscat_cld, 1.0)
    g_cld = jnp.where(scat_gt, jnp.clip(g_num / dtscat_safe, -0.9999, 0.9999), 0.0)

    return dt_cld, dtscat_cld, g_cld


def _slantpath_column(
    zf: jax.Array,
    zsfc: jax.Array,
    sin_sza: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute Dahlback & Stamnes (1991) spherical slant paths (`SLANTPATH2` + `SLANTPATHTOP`).

    Args:
        zf: Layer-top altitudes above ground (bottom-up, `zf[0] > 0`),
            shape `(nz,)` `[m]`.
        zsfc: Surface elevation MSL, shape `()` `[m]`.
        sin_sza: Sine of solar zenith angle (`sin_sza > 0`), shape `()` `[-]`.

    Returns:
        Tuple `(dz, dsdh_td)`:
            - `dz`: Bottom-up layer thicknesses, shape `(nz,)` `[m]`.
            - `dsdh_td`: Top-down slant path factors `ds/dh` including
              stratosphere (`index 0`) and `nz` model layers (`1..nz`),
              shape `(nz + 1,)` `[dimensionless]`.
    """
    ze = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), zf])  # (nz + 1,) bottom-up
    dz = ze[1:] - ze[:-1]  # (nz,) bottom-up

    # Top-down interface altitudes zd: (nz + 1,), thicknesses dzi: (nz,)
    zd = ze[::-1]
    dzi = dz[::-1]
    re = REARTH + zsfc

    # Model layers (top-down j = 0 .. nz - 1)
    rj = re + zd[:-1]
    rjp1 = re + zd[1:]
    rpsinz = rj * sin_sza
    rpsinz2 = rpsinz * rpsinz

    arg_b = rj * rj - rpsinz2
    arg_a = rjp1 * rjp1 - rpsinz2
    gb = jnp.where(arg_b > 0.0, jnp.sqrt(jnp.where(arg_b > 0.0, arg_b, 1.0)), 0.0)
    ga = jnp.where(arg_a > 0.0, jnp.sqrt(jnp.where(arg_a > 0.0, arg_a, 1.0)), 0.0)
    dsdh_model = jnp.abs(gb - ga) / dzi  # (nz,)

    # Stratosphere layer from ZTOM to ZTOA (SLANTPATHTOP)
    ztom = zf[-1]
    dh_top = ZTOA - (ztom + zsfc)
    rj_top = REARTH + ZTOA
    rjp1_top = re + ztom
    rpsinz_top = rj_top * sin_sza
    rpsinz2_top = rpsinz_top * rpsinz_top

    arg_bt = rj_top * rj_top - rpsinz2_top
    arg_at = rjp1_top * rjp1_top - rpsinz2_top
    gb_top = jnp.where(arg_bt > 0.0, jnp.sqrt(jnp.where(arg_bt > 0.0, arg_bt, 1.0)), 0.0)
    ga_top = jnp.where(arg_at > 0.0, jnp.sqrt(jnp.where(arg_at > 0.0, arg_at, 1.0)), 0.0)
    dsdh_top = (gb_top - ga_top) / dh_top

    dsdh_td = jnp.concatenate([dsdh_top[None], dsdh_model])
    return dz, dsdh_td


def _get_tau_o3_strat(
    phot_table: PhotTable,
    strat_o3_du: jax.Array,
    strat_temp: float = STRAT_TEMP,
) -> jax.Array:
    """Compute stratospheric O3 optical depth (`GET_TAUO3`).

    Args:
        phot_table: Parsed `PhotTable` PyTree.
        strat_o3_du: Stratospheric O3 column above model top, shape `()` `[DU]`.
        strat_temp: Effective stratospheric temperature, `[K]` (default `225.0`).

    Returns:
        Stratospheric O3 optical depth `tau_o3_top`, shape `(n_wl,)` `[-]`.
    """
    t_s = phot_table.temp_o3_strat  # (n_temp_strat,)
    n_ts = phot_table.n_temp_strat
    tc = jnp.clip(jnp.asarray(strat_temp, dtype=jnp.float64), t_s[0], t_s[-1])
    idx = jnp.clip(jnp.searchsorted(t_s, tc, side="right") - 1, 0, n_ts - 2)
    w = (tc - t_s[idx]) / (t_s[idx + 1] - t_s[idx])
    o3_cs = phot_table.xo3cs[idx] + w * (phot_table.xo3cs[idx + 1] - phot_table.xo3cs[idx])
    return DU_TO_CONC * strat_o3_du * o3_cs


def twostream_delta_eddington(
    cos_sza: jax.Array,
    rsfc: jax.Array,
    tauu: jax.Array,
    omu: jax.Array,
    gu: jax.Array,
    dsdh: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Differentiable Delta-Eddington two-stream solver (`TWOSTREAM_S` + `TRIDIAGONAL`).

    Solves Toon et al. (1989) pseudo-spherical Delta-Eddington equations for a
    single wavelength over `n_layers` top-down atmospheric layers (`n_layers + 1`
    interface levels) via `jax.lax.linalg.tridiagonal_solve`.

    Singularity guards ensure finite `jax.grad` as `omu -> 1`, `gu -> +-1`,
    `tauu -> 0`, `gam2 -> 0`, and `lambda -> mu2`.

    Args:
        cos_sza: Cosine of solar zenith angle (`> 0`), shape `()` `[-]`.
        rsfc: Surface albedo at this wavelength, shape `()` `[-]`.
        tauu: Unscaled layer optical depth (top-down), shape `(n_layers,)` `[-]`.
        omu: Unscaled layer single-scattering albedo (top-down), shape `(n_layers,)` `[-]`.
        gu: Unscaled layer asymmetry factor (top-down), shape `(n_layers,)` `[-]`.
        dsdh: Top-down slant path factor `ds/dh`, shape `(n_layers,)` `[-]`.

    Returns:
        Tuple `(fdr, fup, fdn, edr, eup, edn)` at all `n_layers + 1` top-down
        interfaces (normalized to unit TOA solar flux), each shape `(n_layers + 1,)`:
            - `fdr`, `fup`, `fdn`: Direct, diffuse-up, diffuse-down actinic flux `[-]`.
            - `edr`, `eup`, `edn`: Direct, diffuse-up, diffuse-down irradiance `[-]`.
    """
    mu = jnp.asarray(cos_sza, dtype=jnp.float64)
    alb = jnp.asarray(rsfc, dtype=jnp.float64)
    n_layers = tauu.shape[0]

    # 1. Delta-Eddington scaling (Joseph, Wiscombe & Weinman 1976)
    g_in = jnp.clip(gu, -_PRECIS, _PRECIS)
    om_in = jnp.clip(omu, 0.0, 1.0)
    f_del = g_in * g_in
    gi = (g_in - f_del) / (1.0 - f_del)
    omi = (1.0 - f_del) * om_in / (1.0 - om_in * f_del)
    taun = jnp.maximum((1.0 - om_in * f_del) * tauu, 0.0)

    # Cumulative slant optical path (top-down interfaces 0..n_layers)
    tausla_layer = taun * dsdh
    tausla_cum = jnp.cumsum(tausla_layer)
    tausla_prev = jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), tausla_cum[:-1]])

    # Pseudo-spherical effective 1/mu: analytically equals dsdh even in the
    # taun -> 0 limit, preserving exact d(cuptn)/d(taun) under reverse-mode AD.
    mu2 = jnp.minimum(dsdh, _SQRTLRGST)

    # 2. Layer two-stream coefficients (Toon et al. 1989 Table 1 & Eqs. 21-24, 44)
    g = jnp.clip(gi, -_PRECIS, _PRECIS)
    om = jnp.minimum(omi, _PRECIS)

    gam1 = 0.25 * (7.0 - om * (4.0 + 3.0 * g))
    gam2 = -0.25 * (1.0 - om * (4.0 - 3.0 * g))
    gam3 = 0.25 * (2.0 - 3.0 * g * mu)
    gam4 = 1.0 - gam3

    lam = jnp.sqrt(jnp.maximum(gam1 * gam1 - gam2 * gam2, 1.0e-30))
    # Algebraically identical to (gam1 - lam) / gam2, completely smooth at gam2 = 0
    bgam = gam2 / (gam1 + lam)

    expon = jnp.exp(jnp.maximum(_LOG_DBLE_SMALLEST, -lam * taun))
    e1 = 1.0 + bgam * expon
    e2 = 1.0 - bgam * expon
    e3 = bgam + expon
    e4 = bgam - expon

    # Particular solution with resonance guard (|lam^2 - mu2^2| >= EPS)
    divisr_raw = lam * lam - mu2 * mu2
    sign_d = jnp.where(divisr_raw >= 0.0, 1.0, -1.0)
    divisr = jnp.where(jnp.abs(divisr_raw) >= _EPS_DIVISR, divisr_raw, sign_d * _EPS_DIVISR)

    up = om * ((gam1 - mu2) * gam3 + gam4 * gam2) / divisr
    dn = om * ((gam1 + mu2) * gam4 + gam2 * gam3) / divisr

    expon0 = jnp.exp(jnp.maximum(_LOG_DBLE_SMALLEST, -tausla_prev))
    expon1 = jnp.exp(jnp.maximum(_LOG_DBLE_SMALLEST, -tausla_cum))

    cup = up * expon0
    cdn = dn * expon0
    cuptn = up * expon1
    cdntn = dn * expon1

    # 3. Assemble 2*n_layers tridiagonal system (Toon et al. 1989 Eqs. 39-43)
    mrows = 2 * n_layers
    a = jnp.zeros((mrows,), dtype=jnp.float64)
    b = jnp.zeros((mrows,), dtype=jnp.float64)
    d = jnp.zeros((mrows,), dtype=jnp.float64)
    e = jnp.zeros((mrows,), dtype=jnp.float64)

    # Row 0 (Fortran ROW = 1, top BC: no downward diffuse flux)
    b = b.at[0].set(e1[0])
    d = d.at[0].set(-e2[0])
    e = e.at[0].set(-cdn[0])

    # Interior rows (n_layers > 1): even rows (Fortran 2, 4, ..., 2N-2 -> 0-based 1, 3, ..., 2N-3)
    # and odd rows (Fortran 3, 5, ..., 2N-1 -> 0-based 2, 4, ..., 2N-2)
    if n_layers > 1:
        e1_i, e2_i, e3_i, e4_i = e1[:-1], e2[:-1], e3[:-1], e4[:-1]
        e1_n, e2_n, e3_n, e4_n = e1[1:], e2[1:], e3[1:], e4[1:]
        dcup = cup[1:] - cuptn[:-1]
        dcdn = cdn[1:] - cdntn[:-1]

        # 0-based indices 1, 3, ..., 2N-3 (Fortran even rows 2, 4, ..., 2N-2)
        a = a.at[1 : mrows - 2 : 2].set(e2_n * e1_i - e3_i * e4_n)
        b = b.at[1 : mrows - 2 : 2].set(e2_i * e2_n - e4_i * e4_n)
        d = d.at[1 : mrows - 2 : 2].set(e1_n * e4_n - e2_n * e3_n)
        e = e.at[1 : mrows - 2 : 2].set(dcup * e2_n - dcdn * e4_n)

        # 0-based indices 2, 4, ..., 2N-2 (Fortran odd rows 3, 5, ..., 2N-1)
        a = a.at[2 : mrows - 1 : 2].set(e2_i * e3_i - e4_i * e1_i)
        b = b.at[2 : mrows - 1 : 2].set(e1_i * e1_n - e3_i * e3_n)
        d = d.at[2 : mrows - 1 : 2].set(e3_i * e4_n - e1_i * e2_n)
        e = e.at[2 : mrows - 1 : 2].set(e3_i * dcup - e1_i * dcdn)

    # Last row (Fortran ROW = 2N -> 0-based 2N - 1, surface Lambertian reflection BC)
    ssfc = alb * mu * expon1[-1]
    a = a.at[mrows - 1].set(e1[-1] - alb * e3[-1])
    b = b.at[mrows - 1].set(e2[-1] - alb * e4[-1])
    e = e.at[mrows - 1].set(ssfc - cuptn[-1] + alb * cdntn[-1])

    # 4. Solve tridiagonal system
    y = jax.lax.linalg.tridiagonal_solve(a, b, d, e[:, None])[:, 0]
    y_even = y[0::2]  # (n_layers,)
    y_odd = y[1::2]  # (n_layers,)

    # 5. Unfold direct and diffuse fluxes at all n_layers + 1 interfaces (Eqs. 31-32)
    fdr = jnp.concatenate([jnp.ones((1,), dtype=jnp.float64), expon1])
    edr = mu * fdr

    edn_top = jnp.zeros((1,), dtype=jnp.float64)
    eup_top = (y_even[0] * e3[0] - y_odd[0] * e4[0] + cup[0])[None]
    edn_bot = y_even * e3 + y_odd * e4 + cdntn
    eup_bot = y_even * e1 + y_odd * e2 + cuptn

    edn = jnp.concatenate([edn_top, edn_bot])
    eup = jnp.concatenate([eup_top, eup_bot])
    fdn = 2.0 * edn
    fup = 2.0 * eup
    return fdr, fup, fdn, edr, eup, edn


def compute_column_optics(
    phot_table: PhotTable,
    optics_table: OpticsTable,
    temp: jax.Array,
    dens: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    o3_molec: jax.Array,
    no2_molec: jax.Array,
    csz: jax.Array,
    sin_sza: jax.Array,
    *,
    zsfc: jax.Array | float = 0.0,
    total_o3_col: jax.Array | float = 300.0,
    min_strat_o3_frac: float | jax.Array = 0.55,
    lwc: jax.Array | None = None,
    iwc: jax.Array | None = None,
    rwc: jax.Array | None = None,
    swc: jax.Array | None = None,
    gwc: jax.Array | None = None,
    cldfrac: jax.Array | None = None,
    cloud_layering: bool | jax.Array = True,
    owater_frac: jax.Array | float = 0.0,
    seaice_frac: jax.Array | float = 0.0,
    snow_frac: jax.Array | float = 0.0,
    tau_cld: jax.Array | None = None,
    ssa_cld: jax.Array | None = None,
    g_cld: jax.Array | None = None,
    precomputed_cld_optics: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    tau_aero: jax.Array | None = None,
    ssa_aero: jax.Array | None = None,
    g_aero: jax.Array | None = None,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Assemble top-down column optical properties for `twostream_delta_eddington`.

    Combines stratospheric Rayleigh + O3 (`layer 0`) with tropospheric/model
    Rayleigh scattering, O3 and NO2 absorption, cloud optical properties, and
    optional aerosol optical properties (`layers 1..nz`), matching CMAQ
    `NEW_OPTICS`.

    Args:
        phot_table: Parsed `PhotTable` PyTree.
        optics_table: Parsed `OpticsTable` PyTree.
        temp: Layer temperatures (bottom-up), shape `(nz,)` `[K]`.
        dens: Layer air number densities (bottom-up), shape `(nz,)` `[molec cm^-3]`.
        zf: Full-level (layer-top) heights AGL (bottom-up), shape `(nz,)` `[m]`.
        zh: Half-level (layer-midpoint) heights AGL (bottom-up), shape `(nz,)` `[m]`.
        o3_molec: Layer O3 number density (bottom-up), shape `(nz,)` `[molec cm^-3]`.
        no2_molec: Layer NO2 number density (bottom-up), shape `(nz,)` `[molec cm^-3]`.
        csz: Ambient absorption cross sections, shape `(nz, n_wl, n_phot)` `[cm^2]`.
        sin_sza: Sine of solar zenith angle (`> 0`), shape `()` `[-]`.
        zsfc: Surface elevation MSL, shape `()` `[m]`.
        total_o3_col: Total overhead O3 column, shape `()` `[DU]`.
        min_strat_o3_frac: Minimum stratospheric O3 fraction (default `0.55`).
        lwc: Optional cloud liquid water content (bottom-up), shape `(nz,)` `[g m^-3]`.
        iwc: Optional cloud ice water content (bottom-up), shape `(nz,)` `[g m^-3]`.
        rwc: Optional rain water content (bottom-up), shape `(nz,)` `[g m^-3]`.
        swc: Optional snow water content (bottom-up), shape `(nz,)` `[g m^-3]`.
        gwc: Optional graupel water content (bottom-up), shape `(nz,)` `[g m^-3]`.
        cldfrac: Optional cloud fraction in `[0, 1]` (bottom-up), shape `(nz,)` `[-]`.
        cloud_layering: Scalar `bool` or `(nz,)` `bool` array; `True` uses `sqrt(cldfrac)`.
        owater_frac: Open-water fraction in `[0, 1]`, shape `()` `[-]`.
        seaice_frac: Sea-ice fraction in `[0, 1]`, shape `()` `[-]`.
        snow_frac: Snow-cover fraction in `[0, 1]`, shape `()` `[-]`.
        tau_cld: Optional prescribed cloud optical depth (bottom-up),
            shape `(nz, n_wl)` `[-]`. Overrides `(lwc, iwc, cldfrac)` when set.
        ssa_cld: Optional prescribed cloud SSA (bottom-up), shape `(nz, n_wl)` `[-]`.
            Defaults to `1.0 - optics_table.cld_coalbedo` when `tau_cld` is set.
        g_cld: Optional prescribed cloud asymmetry factor (bottom-up),
            shape `(nz, n_wl)` `[-]`. Defaults to `optics_table.cld_g` when
            `tau_cld` is set.
        precomputed_cld_optics: Optional precomputed `(dt_cld, dtscat_cld, g_cld)`
            tuple of shape `(nz, n_wl)` arrays (used by `USE_ACM_CLOUD` Pass 2).
        tau_aero: Optional aerosol total optical depth (bottom-up),
            shape `(nz, n_wl)` `[-]`. Defaults to zeros.
        ssa_aero: Optional aerosol single-scattering albedo (bottom-up),
            shape `(nz, n_wl)` `[-]`. Defaults to zeros.
        g_aero: Optional aerosol asymmetry factor (bottom-up),
            shape `(nz, n_wl)` `[-]`. Defaults to zeros.

    Returns:
        Tuple `(dtau_td, om_td, g_td, dsdh_td, tau_tot_cum, tau_cld_cum,
        tau_aero_cum, tau_o3_top, tau_ray_top)`:
            - `dtau_td`, `om_td`, `g_td`: Top-down layer optical depth, SSA,
              and asymmetry factor, each shape `(nz + 1, n_wl)` `[-]`.
            - `dsdh_td`: Top-down slant path factor, shape `(nz + 1,)` `[-]`.
            - `tau_tot_cum`, `tau_cld_cum`, `tau_aero_cum`: Bottom-up cumulative
              optical depths at layer bottoms, each shape `(nz, n_wl)` `[-]`.
            - `tau_o3_top`, `tau_ray_top`: Stratospheric O3 and Rayleigh optical
              depths above model top, each shape `(n_wl,)` `[-]`.
    """
    nz = temp.shape[0]
    n_wl = phot_table.n_wl
    zsfc_arr = jnp.asarray(zsfc, dtype=jnp.float64)
    tot_o3_arr = jnp.asarray(total_o3_col, dtype=jnp.float64)

    dz, dsdh_td = _slantpath_column(zf, zsfc_arr, sin_sza)  # dz: (nz,), dsdh_td: (nz+1,)

    # --- Stratospheric layer (top-down index 0) ---
    hscale = R_G * temp[-1]
    denstom = dens[-1] * jnp.exp(-100.0 * (zf[-1] - zh[-1]) / hscale)
    nbar = hscale * denstom
    tau_ray_top = nbar * phot_table.srayl  # (n_wl,)

    tropo_o3_conc = jnp.sum(100.0 * o3_molec * dz)
    tot_o3_conc = DU_TO_CONC * tot_o3_arr
    strat_o3_conc = jnp.maximum(tot_o3_conc - tropo_o3_conc, min_strat_o3_frac * tot_o3_conc)
    strat_o3_du = CONC_TO_DU * strat_o3_conc
    tau_o3_top = _get_tau_o3_strat(phot_table, strat_o3_du, STRAT_TEMP)  # (n_wl,)

    dtau_strat = tau_o3_top + tau_ray_top
    om_strat = tau_ray_top / jnp.maximum(dtau_strat, SMALL)
    g_strat = jnp.full((n_wl,), 0.05, dtype=jnp.float64)

    # --- Model layers (bottom-up 0..nz-1, then reversed to top-down 1..nz) ---
    beta_m = phot_table.srayl[None, :] * dens[:, None] * 100.0  # [1/m]
    ao3 = csz[:, :, phot_table.idx_o3o3p] * o3_molec[:, None] * 100.0  # [1/m]
    ano2 = csz[:, :, phot_table.idx_no2] * no2_molec[:, None] * 100.0  # [1/m]

    dtscat_m = jnp.maximum(beta_m * dz[:, None], SMALL)
    dtabs_m = jnp.maximum((ao3 + ano2) * dz[:, None], SMALL)

    # Aerosol optical properties (default to zeros for future AERO coupling)
    if tau_aero is None:
        dt_aero_bu = jnp.zeros((nz, n_wl), dtype=jnp.float64)
        dtscat_a = jnp.full((nz, n_wl), SMALL, dtype=jnp.float64)
        dtabs_a = jnp.full((nz, n_wl), SMALL, dtype=jnp.float64)
        g_bar = jnp.zeros((nz, n_wl), dtype=jnp.float64)
    else:
        dt_aero_bu = jnp.maximum(jnp.asarray(tau_aero, dtype=jnp.float64), 0.0)
        ssa_a = (
            jnp.zeros((nz, n_wl), dtype=jnp.float64)
            if ssa_aero is None
            else jnp.clip(jnp.asarray(ssa_aero, dtype=jnp.float64), 0.0, 1.0)
        )
        g_bar = (
            jnp.zeros((nz, n_wl), dtype=jnp.float64)
            if g_aero is None
            else jnp.clip(jnp.asarray(g_aero, dtype=jnp.float64), -0.9999, 0.9999)
        )
        dtscat_a = jnp.maximum(dt_aero_bu * ssa_a, SMALL)
        dtabs_a = jnp.maximum(dt_aero_bu * (1.0 - ssa_a), SMALL)

    # Cloud optical properties: precomputed OR direct (tau_cld, ssa_cld, g_cld) OR hydrometeors
    if precomputed_cld_optics is not None:
        dt_cld_bu, dtscat_cld, g_cld_bu = precomputed_cld_optics
        dt_gt = dt_cld_bu > 1.0e-6
        dt_safe = jnp.where(dt_gt, dt_cld_bu, 1.0)
        om_cld = jnp.where(dt_gt, jnp.clip(dtscat_cld / dt_safe, 1.0e-6, 0.99999), 1.0)
    elif tau_cld is not None:
        dt_cld_bu = jnp.maximum(jnp.asarray(tau_cld, dtype=jnp.float64), 0.0)
        om_cld_in = (
            jnp.broadcast_to(1.0 - optics_table.cld_coalbedo[None, :], (nz, n_wl))
            if ssa_cld is None
            else jnp.asarray(ssa_cld, dtype=jnp.float64)
        )
        g_cld_bu = (
            jnp.broadcast_to(optics_table.cld_g[None, :], (nz, n_wl))
            if g_cld is None
            else jnp.clip(jnp.asarray(g_cld, dtype=jnp.float64), -0.9999, 0.9999)
        )
        om_cld = jnp.where(dt_cld_bu > 1.0e-6, jnp.clip(om_cld_in, 1.0e-6, 0.99999), 1.0)
        dtscat_cld = dt_cld_bu * om_cld
        g_cld_bu = jnp.where(dtscat_cld > 1.0e-6, g_cld_bu, 0.0)
    elif (
        lwc is not None
        or iwc is not None
        or rwc is not None
        or swc is not None
        or gwc is not None
    ):
        lwc_arr = jnp.zeros((nz,), dtype=jnp.float64) if lwc is None else lwc
        iwc_arr = jnp.zeros((nz,), dtype=jnp.float64) if iwc is None else iwc
        cf_arr = jnp.ones((nz,), dtype=jnp.float64) if cldfrac is None else cldfrac
        dt_cld_bu, dtscat_cld, g_cld_bu = compute_cloud_optics(
            optics_table,
            temp,
            dz,
            lwc_arr,
            iwc_arr,
            cf_arr,
            rwc=rwc,
            swc=swc,
            gwc=gwc,
            cloud_layering=cloud_layering,
            owater_frac=owater_frac,
            seaice_frac=seaice_frac,
            snow_frac=snow_frac,
        )
        dt_gt = dt_cld_bu > 1.0e-6
        dt_safe = jnp.where(dt_gt, dt_cld_bu, 1.0)
        om_cld = jnp.where(dt_gt, jnp.clip(dtscat_cld / dt_safe, 1.0e-6, 0.99999), 1.0)
    else:
        dt_cld_bu = jnp.zeros((nz, n_wl), dtype=jnp.float64)
        dtscat_cld = jnp.zeros((nz, n_wl), dtype=jnp.float64)
        g_cld_bu = jnp.zeros((nz, n_wl), dtype=jnp.float64)
        om_cld = jnp.ones((nz, n_wl), dtype=jnp.float64)

    # Combine gas + aerosol + cloud (NEW_OPTICS lines 761-824)
    dtscat = dtscat_m + dtscat_a + dtscat_cld
    dtabs = dtabs_m + dtabs_a + jnp.maximum(1.0 - om_cld, 0.0) * dt_cld_bu

    dtau_bu = dtscat + dtabs
    om_raw = dtscat / dtau_bu
    # Matches PHOT_MOD.F lines 786-823: only floor to 1e-4 if om <= 0, always cap at 0.9999
    om_bu = jnp.where(om_raw <= 0.0, 1.0e-4, jnp.minimum(om_raw, 0.9999))
    g_bu = jnp.clip((g_bar * dtscat_a + g_cld_bu * dtscat_cld) / dtscat, -0.9999, 0.9999)

    # Assemble top-down (nz + 1, n_wl) arrays
    dtau_td = jnp.concatenate([dtau_strat[None, :], dtau_bu[::-1, :]], axis=0)
    om_td = jnp.concatenate([om_strat[None, :], om_bu[::-1, :]], axis=0)
    g_td = jnp.concatenate([g_strat[None, :], g_bu[::-1, :]], axis=0)

    # Cumulative top-down optical depth profiles returned in bottom-up order (nz, n_wl)
    tau_tot_cum = jnp.cumsum(dtau_td, axis=0)[1:][::-1]
    tau_cld_cum = jnp.cumsum(dt_cld_bu[::-1], axis=0)[::-1]
    tau_aero_cum = jnp.cumsum(dt_aero_bu[::-1], axis=0)[::-1]

    return (
        dtau_td,
        om_td,
        g_td,
        dsdh_td,
        tau_tot_cum,
        tau_cld_cum,
        tau_aero_cum,
        tau_o3_top,
        tau_ray_top,
    )


def _resolve_column_cloud_optics(
    optics_table: OpticsTable,
    temp: jax.Array,
    zf: jax.Array,
    *,
    lwc: jax.Array | None = None,
    iwc: jax.Array | None = None,
    rwc: jax.Array | None = None,
    swc: jax.Array | None = None,
    gwc: jax.Array | None = None,
    cldfrac: jax.Array | None = None,
    cloud_layering: bool | jax.Array = True,
    owater_frac: jax.Array | float = 0.0,
    seaice_frac: jax.Array | float = 0.0,
    snow_frac: jax.Array | float = 0.0,
    tau_cld: jax.Array | None = None,
    ssa_cld: jax.Array | None = None,
    g_cld: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute bottom-up resolved cloud optics ``(dt_cld, dtscat_cld, g_cld)`` for one column."""
    nz = temp.shape[0]
    n_wl = optics_table.n_wl
    dz = jnp.concatenate([zf[:1], zf[1:] - zf[:-1]])
    if tau_cld is not None:
        dt_cld_bu = jnp.maximum(jnp.asarray(tau_cld, dtype=jnp.float64), 0.0)
        om_cld_in = (
            jnp.broadcast_to(1.0 - optics_table.cld_coalbedo[None, :], (nz, n_wl))
            if ssa_cld is None
            else jnp.asarray(ssa_cld, dtype=jnp.float64)
        )
        g_cld_bu = (
            jnp.broadcast_to(optics_table.cld_g[None, :], (nz, n_wl))
            if g_cld is None
            else jnp.clip(jnp.asarray(g_cld, dtype=jnp.float64), -0.9999, 0.9999)
        )
        om_cld = jnp.where(dt_cld_bu > 1.0e-6, jnp.clip(om_cld_in, 1.0e-6, 0.99999), 1.0)
        dtscat_cld = dt_cld_bu * om_cld
        g_cld_bu = jnp.where(dtscat_cld > 1.0e-6, g_cld_bu, 0.0)
        return dt_cld_bu, dtscat_cld, g_cld_bu
    if (
        lwc is not None
        or iwc is not None
        or rwc is not None
        or swc is not None
        or gwc is not None
    ):
        z = jnp.zeros((nz,), dtype=jnp.float64)
        lwc_arr = z if lwc is None else lwc
        iwc_arr = z if iwc is None else iwc
        cf_arr = jnp.ones((nz,), dtype=jnp.float64) if cldfrac is None else cldfrac
        return compute_cloud_optics(
            optics_table,
            temp,
            dz,
            lwc_arr,
            iwc_arr,
            cf_arr,
            rwc=rwc,
            swc=swc,
            gwc=gwc,
            cloud_layering=cloud_layering,
            owater_frac=owater_frac,
            seaice_frac=seaice_frac,
            snow_frac=snow_frac,
        )
    zeros = jnp.zeros((nz, n_wl), dtype=jnp.float64)
    return zeros, zeros, zeros


def _merge_acm_cloud_optics(
    optics_table: OpticsTable,
    temp: jax.Array,
    zf: jax.Array,
    dt_cld_res: jax.Array,
    dtscat_cld_res: jax.Array,
    g_cld_res: jax.Array,
    acm_cfrac: jax.Array,
    acm_lwc: jax.Array | None,
    acm_iwc: jax.Array | None,
    acm_rwc: jax.Array | None,
    acm_gwc: jax.Array | None,
    *,
    owater_frac: jax.Array | float = 0.0,
    seaice_frac: jax.Array | float = 0.0,
    snow_frac: jax.Array | float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Replace layers ``0..lev`` with subgrid ACM cloud optics (`phot.F` L1159-1188).

    Layers strictly above the highest active subgrid layer ``lev`` retain their
    resolved-cloud optical properties ``(dt_cld_res, dtscat_cld_res, g_cld_res)``.
    """
    nz = temp.shape[0]
    dz = jnp.concatenate([zf[:1], zf[1:] - zf[:-1]])
    has_acm_lay = jnp.asarray(acm_cfrac, dtype=jnp.float64) > 0.0
    lay_idx = jnp.arange(nz, dtype=jnp.int32)
    lev = jnp.max(jnp.where(has_acm_lay, lay_idx, -1))
    use_acm_lay = lay_idx <= lev

    z = jnp.zeros((nz,), dtype=jnp.float64)
    lwc_a = (
        z
        if acm_lwc is None
        else jnp.where(has_acm_lay, jnp.maximum(jnp.asarray(acm_lwc, dtype=jnp.float64), 0.0), 0.0)
    )
    iwc_a = (
        z
        if acm_iwc is None
        else jnp.where(has_acm_lay, jnp.maximum(jnp.asarray(acm_iwc, dtype=jnp.float64), 0.0), 0.0)
    )
    rwc_a = (
        z
        if acm_rwc is None
        else jnp.where(has_acm_lay, jnp.maximum(jnp.asarray(acm_rwc, dtype=jnp.float64), 0.0), 0.0)
    )
    gwc_a = (
        z
        if acm_gwc is None
        else jnp.where(has_acm_lay, jnp.maximum(jnp.asarray(acm_gwc, dtype=jnp.float64), 0.0), 0.0)
    )
    cf_a = jnp.where(has_acm_lay, 1.0, 0.0)

    dt_a, dtscat_a, g_a = compute_cloud_optics(
        optics_table,
        temp,
        dz,
        lwc_a,
        iwc_a,
        cf_a,
        rwc=rwc_a,
        swc=z,
        gwc=gwc_a,
        cloud_layering=False,
        owater_frac=owater_frac,
        seaice_frac=seaice_frac,
        snow_frac=snow_frac,
    )
    mask = use_acm_lay[:, None]
    return (
        jnp.where(mask, dt_a, dt_cld_res),
        jnp.where(mask, dtscat_a, dtscat_cld_res),
        jnp.where(mask, g_a, g_cld_res),
    )


def _phot_column_single_pass(
    phot_table: PhotTable,
    optics_table: OpticsTable,
    t: jax.Array,
    p: jax.Array,
    zf_arr: jax.Array,
    zh_arr: jax.Array,
    o3_ppm: jax.Array,
    no2_ppm: jax.Array,
    mu_raw: jax.Array,
    rsqd_arr: jax.Array,
    alb: jax.Array,
    *,
    zsfc: jax.Array | float = 0.0,
    total_o3_col: jax.Array | float = 300.0,
    min_strat_o3_frac: float | jax.Array = 0.55,
    lwc: jax.Array | None = None,
    iwc: jax.Array | None = None,
    rwc: jax.Array | None = None,
    swc: jax.Array | None = None,
    gwc: jax.Array | None = None,
    cldfrac: jax.Array | None = None,
    cloud_layering: bool | jax.Array = True,
    owater_frac: jax.Array | float = 0.0,
    seaice_frac: jax.Array | float = 0.0,
    snow_frac: jax.Array | float = 0.0,
    tau_cld: jax.Array | None = None,
    ssa_cld: jax.Array | None = None,
    g_cld: jax.Array | None = None,
    precomputed_cld_optics: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    tau_aero: jax.Array | None = None,
    ssa_aero: jax.Array | None = None,
    g_aero: jax.Array | None = None,
    air_dens: jax.Array | None = None,
    cos_sza_min: float = COS85,
) -> PhotColumnDiagnostics:
    """Single radiative-transfer pass for a 1D bottom-up column."""
    # Double-where guard: benign daytime SZA in inactive nighttime branch so
    # backward-mode AD produces strictly 0.0 (never NaN) at night/twilight.
    is_day = mu_raw > cos_sza_min
    mu_safe = jnp.where(is_day, jnp.minimum(mu_raw, 0.999998), 0.5)
    sin_safe = jnp.sqrt(1.0 - mu_safe * mu_safe)

    dens = (
        AIR_DENS_FACTOR * p / t
        if air_dens is None
        else jnp.asarray(air_dens, dtype=jnp.float64)
    )
    o3_molec = jnp.maximum(o3_ppm, 0.0) * dens * 1.0e-6
    no2_molec = jnp.maximum(no2_ppm, 0.0) * dens * 1.0e-6

    csz, qyz = interp_csqy(phot_table, t, dens)

    (
        dtau_td,
        om_td,
        g_td,
        dsdh_td,
        tau_tot_cum,
        tau_cld_cum,
        tau_aero_cum,
        tau_o3_top,
        tau_ray_top,
    ) = compute_column_optics(
        phot_table,
        optics_table,
        t,
        dens,
        zf_arr,
        zh_arr,
        o3_molec,
        no2_molec,
        csz,
        sin_safe,
        zsfc=zsfc,
        total_o3_col=total_o3_col,
        min_strat_o3_frac=min_strat_o3_frac,
        lwc=lwc,
        iwc=iwc,
        rwc=rwc,
        swc=swc,
        gwc=gwc,
        cldfrac=cldfrac,
        cloud_layering=cloud_layering,
        owater_frac=owater_frac,
        seaice_frac=seaice_frac,
        snow_frac=snow_frac,
        tau_cld=tau_cld,
        ssa_cld=ssa_cld,
        g_cld=g_cld,
        precomputed_cld_optics=precomputed_cld_optics,
        tau_aero=tau_aero,
        ssa_aero=ssa_aero,
        g_aero=g_aero,
    )

    # Vectorize Delta-Eddington two-stream solver across wavelengths.
    # Matches CMAQ NEW_OPTICS (PHOT_MOD.F lines 847, 872, 1582): NLEVEL = NLAYS + 1
    # so TWOSTREAM_S integrates NLAYER = NLAYS top-down layers (stratosphere +
    # upper nz - 1 model layers) and returns fluxes at all nz + 1 interfaces.
    nz = t.shape[0]
    fdr_wl, fup_wl, fdn_wl, _, _, _ = jax.vmap(
        twostream_delta_eddington,
        in_axes=(None, 0, 1, 1, 1, None),
        out_axes=1,
    )(mu_safe, alb, dtau_td[:nz], om_td[:nz], g_td[:nz], dsdh_td[:nz])

    # Map top-down interface levels 1..nz back to bottom-up model layers 0..nz-1
    fsum = (fdr_wl[1:, :] + fdn_wl[1:, :] + fup_wl[1:, :])[::-1, :]  # (nz, n_wl)
    solar_flux = phot_table.fext / rsqd_arr  # (n_wl,) [photons cm^-2 s^-1]
    actinic_day = fsum * solar_flux[None, :]  # (nz, n_wl)

    # Integrate over wavelengths and convert [s^-1] -> [min^-1] (matching phot.F line 1147)
    rj_day = 60.0 * jnp.einsum("lw,lwp->lp", actinic_day, csz * qyz)  # (nz, n_phot)

    return PhotColumnDiagnostics(
        rj=jnp.where(is_day, rj_day, 0.0),
        actinic_flux=jnp.where(is_day, actinic_day, 0.0),
        tau_tot=jnp.where(is_day, tau_tot_cum, 0.0),
        tau_cloud=jnp.where(is_day, tau_cld_cum, 0.0),
        tau_aero=jnp.where(is_day, tau_aero_cum, 0.0),
        tau_o3_top=jnp.where(is_day, tau_o3_top, 0.0),
        tau_ray_top=jnp.where(is_day, tau_ray_top, 0.0),
    )


def phot_column(
    phot_table: PhotTable,
    optics_table: OpticsTable,
    temp: jax.Array,
    pres: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    o3: jax.Array,
    no2: jax.Array,
    cos_sza: jax.Array | float,
    rsqd: jax.Array | float = 1.0,
    *,
    zsfc: jax.Array | float = 0.0,
    total_o3_col: jax.Array | float = 300.0,
    min_strat_o3_frac: float | jax.Array = 0.55,
    albedo: jax.Array | None = None,
    lwc: jax.Array | None = None,
    iwc: jax.Array | None = None,
    rwc: jax.Array | None = None,
    swc: jax.Array | None = None,
    gwc: jax.Array | None = None,
    cldfrac: jax.Array | None = None,
    cloud_layering: bool = True,
    owater_frac: jax.Array | float = 0.0,
    seaice_frac: jax.Array | float = 0.0,
    snow_frac: jax.Array | float = 0.0,
    tau_cld: jax.Array | None = None,
    ssa_cld: jax.Array | None = None,
    g_cld: jax.Array | None = None,
    tau_aero: jax.Array | None = None,
    ssa_aero: jax.Array | None = None,
    g_aero: jax.Array | None = None,
    acm_clouds: jax.Array | float | None = None,
    acm_cfrac: jax.Array | None = None,
    acm_lwc: jax.Array | None = None,
    acm_iwc: jax.Array | None = None,
    acm_rwc: jax.Array | None = None,
    acm_gwc: jax.Array | None = None,
    air_dens: jax.Array | None = None,
    cos_sza_min: float = COS85,
    return_diagnostics: bool = False,
) -> jax.Array | PhotColumnDiagnostics:
    """Compute inline photolysis rates for a single bottom-up atmospheric column.

    Safely zeroes photolysis rates and gradients (`0.0`, never `NaN`) when
    `cos_sza <= cos_sza_min` (nighttime or twilight beyond 85 deg SZA).

    When ``acm_clouds`` (and ``acm_cfrac``) are provided, executes CMAQ's exact
    two-pass ``USE_ACM_CLOUD`` radiative transfer (`phot.F` L1153-1248): Pass 1
    evaluates resolved skies (including optional ``rwc/swc/gwc`` aggregates),
    Pass 2 replaces layers ``0..lev`` with subgrid ACM convective cloud optics
    (preserving resolved clouds above ``lev``), and blends by ``acm_clouds``.

    Args:
        phot_table: Parsed `PhotTable` PyTree aligned to `mech.photab`.
        optics_table: Parsed `OpticsTable` PyTree from `PHOT_OPTICS.dat`.
        temp: Layer air temperatures (bottom-up), shape `(nz,)` `[K]`.
        pres: Layer air pressures (bottom-up), shape `(nz,)` `[atm]`.
        zf: Full-level (layer-top) heights AGL (bottom-up, `zf[0] > 0`),
            shape `(nz,)` `[m]`.
        zh: Half-level (layer-midpoint) heights AGL (bottom-up),
            shape `(nz,)` `[m]`.
        o3: O3 volume mixing ratio (bottom-up), shape `(nz,)` `[ppmV]`.
        no2: NO2 volume mixing ratio (bottom-up), shape `(nz,)` `[ppmV]`.
        cos_sza: Cosine of solar zenith angle, shape `()` `[dimensionless]`.
        rsqd: Squared Earth-Sun distance, shape `()` `[AU^2]` (default `1.0`).
        zsfc: Surface elevation MSL, shape `()` `[m]` (default `0.0`).
        total_o3_col: Total column ozone, shape `()` `[DU]` (default `300.0`).
        min_strat_o3_frac: Minimum stratospheric O3 column fraction (default `0.55`).
        albedo: Spectral surface albedo, shape `(n_wl,)` `[-]`. Defaults to
            `optics_table.default_alb`.
        lwc: Optional resolved cloud liquid water content, shape `(nz,)` `[g m^-3]`.
        iwc: Optional resolved cloud ice water content, shape `(nz,)` `[g m^-3]`.
        rwc: Optional resolved rain water content, shape `(nz,)` `[g m^-3]`.
        swc: Optional resolved snow water content, shape `(nz,)` `[g m^-3]`.
        gwc: Optional resolved graupel water content, shape `(nz,)` `[g m^-3]`.
        cldfrac: Optional resolved cloud fraction in `[0, 1]`, shape `(nz,)` `[-]`.
        cloud_layering: Apply `sqrt(cldfrac)` overlap factor if `True`.
        owater_frac: Open-water fraction in `[0, 1]`, shape `()` `[-]`.
        seaice_frac: Sea-ice fraction in `[0, 1]`, shape `()` `[-]`.
        snow_frac: Snow-cover fraction in `[0, 1]`, shape `()` `[-]`.
        tau_cld: Optional prescribed cloud optical depth, shape `(nz, n_wl)` `[-]`.
        ssa_cld: Optional prescribed cloud SSA, shape `(nz, n_wl)` `[-]`.
        g_cld: Optional prescribed cloud asymmetry factor, shape `(nz, n_wl)` `[-]`.
        tau_aero: Optional aerosol optical depth, shape `(nz, n_wl)` `[-]`.
        ssa_aero: Optional aerosol SSA, shape `(nz, n_wl)` `[-]`.
        g_aero: Optional aerosol asymmetry factor, shape `(nz, n_wl)` `[-]`.
        acm_clouds: Optional subgrid convective cloud area fraction, shape `()` `[1]`.
        acm_cfrac: Optional subgrid convective cloud layer fraction, shape `(nz,)` `[1]`.
        acm_lwc: Optional subgrid in-cloud LWC, shape `(nz,)` `[g m^-3]`.
        acm_iwc: Optional subgrid in-cloud IWC, shape `(nz,)` `[g m^-3]`.
        acm_rwc: Optional subgrid below-cloud RWC, shape `(nz,)` `[g m^-3]`.
        acm_gwc: Optional subgrid below-cloud GWC, shape `(nz,)` `[g m^-3]`.
        air_dens: Optional explicit air number density, shape `(nz,)`
            `[molec cm^-3]`. When `None`, derived from `(pres, temp)` via ideal gas.
        cos_sza_min: Daytime cutoff on `cos_sza` (default `cos(85 deg)`).
        return_diagnostics: If `True`, return `PhotColumnDiagnostics`; otherwise
            return `rj` directly.

    Returns:
        `rj` of shape `(nz, n_phot)` `[min^-1]` (or `PhotColumnDiagnostics` when
        `return_diagnostics=True`).
    """
    t = jnp.asarray(temp, dtype=jnp.float64)
    p = jnp.asarray(pres, dtype=jnp.float64)
    zf_arr = jnp.asarray(zf, dtype=jnp.float64)
    zh_arr = jnp.asarray(zh, dtype=jnp.float64)
    o3_ppm = jnp.asarray(o3, dtype=jnp.float64)
    no2_ppm = jnp.asarray(no2, dtype=jnp.float64)
    mu_raw = jnp.asarray(cos_sza, dtype=jnp.float64)
    rsqd_arr = jnp.asarray(rsqd, dtype=jnp.float64)
    alb = (
        optics_table.default_alb
        if albedo is None
        else jnp.asarray(albedo, dtype=jnp.float64)
    )

    if acm_clouds is None:
        diag_res = _phot_column_single_pass(
            phot_table,
            optics_table,
            t, p, zf_arr, zh_arr, o3_ppm, no2_ppm, mu_raw, rsqd_arr, alb,
            zsfc=zsfc,
            total_o3_col=total_o3_col,
            min_strat_o3_frac=min_strat_o3_frac,
            lwc=lwc,
            iwc=iwc,
            rwc=rwc,
            swc=swc,
            gwc=gwc,
            cldfrac=cldfrac,
            cloud_layering=cloud_layering,
            owater_frac=owater_frac,
            seaice_frac=seaice_frac,
            snow_frac=snow_frac,
            tau_cld=tau_cld,
            ssa_cld=ssa_cld,
            g_cld=g_cld,
            tau_aero=tau_aero,
            ssa_aero=ssa_aero,
            g_aero=g_aero,
            air_dens=air_dens,
            cos_sza_min=cos_sza_min,
        )
        return diag_res if return_diagnostics else diag_res.rj

    # Two-pass USE_ACM_CLOUD column evaluation (phot.F L1153-1248)
    cld_res = _resolve_column_cloud_optics(
        optics_table,
        t,
        zf_arr,
        lwc=lwc,
        iwc=iwc,
        rwc=rwc,
        swc=swc,
        gwc=gwc,
        cldfrac=cldfrac,
        cloud_layering=cloud_layering,
        owater_frac=owater_frac,
        seaice_frac=seaice_frac,
        snow_frac=snow_frac,
        tau_cld=tau_cld,
        ssa_cld=ssa_cld,
        g_cld=g_cld,
    )
    diag_res = _phot_column_single_pass(
        phot_table,
        optics_table,
        t, p, zf_arr, zh_arr, o3_ppm, no2_ppm, mu_raw, rsqd_arr, alb,
        zsfc=zsfc,
        total_o3_col=total_o3_col,
        min_strat_o3_frac=min_strat_o3_frac,
        precomputed_cld_optics=cld_res,
        tau_aero=tau_aero,
        ssa_aero=ssa_aero,
        g_aero=g_aero,
        air_dens=air_dens,
        cos_sza_min=cos_sza_min,
    )
    cf_acm = jnp.zeros((t.shape[0],), dtype=jnp.float64) if acm_cfrac is None else acm_cfrac
    cld_pass2 = _merge_acm_cloud_optics(
        optics_table,
        t,
        zf_arr,
        cld_res[0],
        cld_res[1],
        cld_res[2],
        cf_acm,
        acm_lwc,
        acm_iwc,
        acm_rwc,
        acm_gwc,
        owater_frac=owater_frac,
        seaice_frac=seaice_frac,
        snow_frac=snow_frac,
    )
    diag_acm = _phot_column_single_pass(
        phot_table,
        optics_table,
        t, p, zf_arr, zh_arr, o3_ppm, no2_ppm, mu_raw, rsqd_arr, alb,
        zsfc=zsfc,
        total_o3_col=total_o3_col,
        min_strat_o3_frac=min_strat_o3_frac,
        precomputed_cld_optics=cld_pass2,
        tau_aero=tau_aero,
        ssa_aero=ssa_aero,
        g_aero=g_aero,
        air_dens=air_dens,
        cos_sza_min=cos_sza_min,
    )

    w_acm = jnp.asarray(acm_clouds, dtype=jnp.float64)
    w_res = jnp.maximum(1.0 - w_acm, 0.0)
    has_acm = w_acm > 0.0
    rj_blend = jnp.where(has_acm, w_acm * diag_acm.rj + w_res * diag_res.rj, diag_res.rj)
    if not return_diagnostics:
        return rj_blend

    return PhotColumnDiagnostics(
        rj=rj_blend,
        actinic_flux=jnp.where(
            has_acm,
            w_acm * diag_acm.actinic_flux + w_res * diag_res.actinic_flux,
            diag_res.actinic_flux,
        ),
        tau_tot=jnp.where(
            has_acm,
            w_acm * diag_acm.tau_tot + w_res * diag_res.tau_tot,
            diag_res.tau_tot,
        ),
        tau_cloud=jnp.where(
            has_acm,
            w_acm * diag_acm.tau_cloud + w_res * diag_res.tau_cloud,
            diag_res.tau_cloud,
        ),
        tau_aero=diag_res.tau_aero,
        tau_o3_top=diag_res.tau_o3_top,
        tau_ray_top=diag_res.tau_ray_top,
    )


def _normalize_optional_arg(
    val: jax.Array | float | None,
    expected_ndim_2d: tuple[int, ...],
    expected_shape_full: tuple[int, ...],
    name: str,
) -> tuple[jax.Array | None, int | None, int | None]:
    """Classify an optional 3D/2D/scalar argument for nested `(y, x)` vmap."""
    if val is None:
        return None, None, None
    arr = jnp.asarray(val, dtype=jnp.float64)
    if arr.shape == expected_shape_full:
        # Either (nz, ny, nx, ...) -> y_axis=1, x_axis=1
        # or (ny, nx, ...) -> y_axis=0, x_axis=0
        axis = expected_ndim_2d[0]
        return arr, axis, axis
    if arr.ndim == 0 or arr.shape == expected_shape_full[len(expected_ndim_2d) :]:
        # Broadcast across (ny, nx)
        return arr, None, None
    raise ValueError(
        f"{name} must have shape {expected_shape_full} or broadcastable "
        f"trailing shape, got {arr.shape}"
    )


@op_scope("phot")
def phot_3d_step(
    phot_table: PhotTable,
    optics_table: OpticsTable,
    temp: jax.Array,
    pres: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    o3: jax.Array,
    no2: jax.Array,
    cos_sza: jax.Array,
    rsqd: jax.Array | float = 1.0,
    *,
    zsfc: jax.Array | float = 0.0,
    total_o3_col: jax.Array | float = 300.0,
    min_strat_o3_frac: float | jax.Array = 0.55,
    albedo: jax.Array | None = None,
    lwc: jax.Array | None = None,
    iwc: jax.Array | None = None,
    rwc: jax.Array | None = None,
    swc: jax.Array | None = None,
    gwc: jax.Array | None = None,
    cldfrac: jax.Array | None = None,
    cloud_layering: bool = True,
    owater_frac: jax.Array | float = 0.0,
    seaice_frac: jax.Array | float = 0.0,
    snow_frac: jax.Array | float = 0.0,
    tau_cld: jax.Array | None = None,
    ssa_cld: jax.Array | None = None,
    g_cld: jax.Array | None = None,
    tau_aero: jax.Array | None = None,
    ssa_aero: jax.Array | None = None,
    g_aero: jax.Array | None = None,
    acm_clouds: jax.Array | None = None,
    acm_cfrac: jax.Array | None = None,
    acm_lwc: jax.Array | None = None,
    acm_iwc: jax.Array | None = None,
    acm_rwc: jax.Array | None = None,
    acm_gwc: jax.Array | None = None,
    air_dens: jax.Array | None = None,
    cos_sza_min: float = COS85,
    chunk_y: int | None = None,
    checkpoint_chunks: bool = False,
) -> jax.Array:
    """Compute inline 3D photolysis rates across all `(ny, nx)` columns via `jax.vmap`.

    Follows the `(nz, ny, nx, ...)` bottom-up convention of `driver_3d.py` and
    returns `rj` in the exact units (`[min^-1]`) and reaction ordering
    (`mech.photab`) expected by `rates.py` and `Met3D.rj`.

    When `chunk_y` is provided and `< ny`, scans chunks of `chunk_y` rows via
    `jax.lax.scan` (edge-padding non-divisor tail rows so `T`/`P`/`zf`/`zh`
    stay strictly physical and AD-safe) to bound peak GPU VRAM on large 3D grids.

    When `acm_clouds` is provided, executes CMAQ's exact two-pass `USE_ACM_CLOUD`
    radiative transfer with a chunk-level `jax.lax.cond` clear-sky/nighttime skip
    so chunks with no active sunlit convective clouds avoid redundant Pass-2 work.

    Args:
        phot_table: Parsed `PhotTable` PyTree aligned to `mech.photab`.
        optics_table: Parsed `OpticsTable` PyTree from `PHOT_OPTICS.dat`.
        temp: Air temperature, shape `(nz, ny, nx)` `[K]`.
        pres: Air pressure, shape `(nz, ny, nx)` `[atm]`.
        zf: Full-level (layer-top) heights AGL, shape `(nz, ny, nx)` `[m]`.
        zh: Half-level (layer-midpoint) heights AGL, shape `(nz, ny, nx)` `[m]`.
        o3: O3 volume mixing ratio, shape `(nz, ny, nx)` `[ppmV]`.
        no2: NO2 volume mixing ratio, shape `(nz, ny, nx)` `[ppmV]`.
        cos_sza: Cosine of solar zenith angle, shape `(ny, nx)` `[dimensionless]`.
        rsqd: Squared Earth-Sun distance, shape `()` `[AU^2]` (default `1.0`).
        zsfc: Surface elevation MSL, shape `()` or `(ny, nx)` `[m]`.
        total_o3_col: Total column ozone, shape `()` or `(ny, nx)` `[DU]`.
        min_strat_o3_frac: Minimum stratospheric O3 fraction (default `0.55`).
        albedo: Optional spectral surface albedo, shape `(n_wl,)` or
            `(ny, nx, n_wl)` `[-]`. Defaults to `optics_table.default_alb`.
        lwc: Optional resolved cloud liquid water content, shape `(nz, ny, nx)` `[g m^-3]`.
        iwc: Optional resolved cloud ice water content, shape `(nz, ny, nx)` `[g m^-3]`.
        rwc: Optional resolved rain water content, shape `(nz, ny, nx)` `[g m^-3]`.
        swc: Optional resolved snow water content, shape `(nz, ny, nx)` `[g m^-3]`.
        gwc: Optional resolved graupel water content, shape `(nz, ny, nx)` `[g m^-3]`.
        cldfrac: Optional 3D cloud fraction in `[0, 1]`, shape `(nz, ny, nx)` `[-]`.
        cloud_layering: Apply `sqrt(cldfrac)` overlap factor if `True`.
        owater_frac: Open-water fraction, shape `()` or `(ny, nx)` `[-]`.
        seaice_frac: Sea-ice fraction, shape `()` or `(ny, nx)` `[-]`.
        snow_frac: Snow-cover fraction, shape `()` or `(ny, nx)` `[-]`.
        tau_cld: Optional prescribed cloud optical depth,
            shape `(nz, ny, nx, n_wl)` `[-]`.
        ssa_cld: Optional prescribed cloud SSA, shape `(nz, ny, nx, n_wl)` `[-]`.
        g_cld: Optional prescribed cloud asymmetry factor,
            shape `(nz, ny, nx, n_wl)` `[-]`.
        tau_aero: Optional aerosol optical depth, shape `(nz, ny, nx, n_wl)` `[-]`.
        ssa_aero: Optional aerosol SSA, shape `(nz, ny, nx, n_wl)` `[-]`.
        g_aero: Optional aerosol asymmetry factor, shape `(nz, ny, nx, n_wl)` `[-]`.
        acm_clouds: Optional subgrid convective cloud fraction, shape `(ny, nx)` `[1]`.
        acm_cfrac: Optional subgrid convective layer fraction, shape `(nz, ny, nx)` `[1]`.
        acm_lwc: Optional subgrid in-cloud LWC, shape `(nz, ny, nx)` `[g m^-3]`.
        acm_iwc: Optional subgrid in-cloud IWC, shape `(nz, ny, nx)` `[g m^-3]`.
        acm_rwc: Optional subgrid below-cloud RWC, shape `(nz, ny, nx)` `[g m^-3]`.
        acm_gwc: Optional subgrid below-cloud GWC, shape `(nz, ny, nx)` `[g m^-3]`.
        air_dens: Optional explicit air number density, shape `(nz, ny, nx)`
            `[molec cm^-3]`.
        cos_sza_min: Daytime cutoff on `cos_sza` (default `cos(85 deg)`).
        chunk_y: Optional row chunk size `>= 1` for memory-bounded `jax.lax.scan`
            across `ny` (e.g., `16` or `20` on `12SE1` `ny=80`). `None` or
            `>= ny` executes a single unchunked nested `jax.vmap`.
        checkpoint_chunks: If `True` and `chunk_y` is active, wrap each scanned
            row chunk in `jax.checkpoint` to minimize reverse-mode AD VRAM.

    Returns:
        Photolysis rate constants `rj`, shape `(nz, ny, nx, n_phot)` `[min^-1]`.
    """
    t = jnp.asarray(temp, dtype=jnp.float64)
    if t.ndim != 3:
        raise ValueError(f"temp must have shape (nz, ny, nx), got {t.shape}")
    nz, ny, nx = t.shape
    n_wl = phot_table.n_wl

    p = jnp.asarray(pres, dtype=jnp.float64)
    zf_arr = jnp.asarray(zf, dtype=jnp.float64)
    zh_arr = jnp.asarray(zh, dtype=jnp.float64)
    o3_arr = jnp.asarray(o3, dtype=jnp.float64)
    no2_arr = jnp.asarray(no2, dtype=jnp.float64)
    cos_arr = jnp.asarray(cos_sza, dtype=jnp.float64)
    if cos_arr.shape != (ny, nx):
        raise ValueError(f"cos_sza must have shape {(ny, nx)}, got {cos_arr.shape}")
    rsqd_arr = jnp.asarray(rsqd, dtype=jnp.float64)

    # Classify optional 2D / 3D / 4D arguments for nested (y, x) vmap
    zsfc_arg, zsfc_y, zsfc_x = _normalize_optional_arg(zsfc, (0, 1), (ny, nx), "zsfc")
    o3c_arg, o3c_y, o3c_x = _normalize_optional_arg(
        total_o3_col, (0, 1), (ny, nx), "total_o3_col"
    )
    ow_arg, ow_y, ow_x = _normalize_optional_arg(owater_frac, (0, 1), (ny, nx), "owater_frac")
    si_arg, si_y, si_x = _normalize_optional_arg(seaice_frac, (0, 1), (ny, nx), "seaice_frac")
    sn_arg, sn_y, sn_x = _normalize_optional_arg(snow_frac, (0, 1), (ny, nx), "snow_frac")

    if albedo is None:
        alb_arg, alb_y, alb_x = None, None, None
    else:
        alb_arr = jnp.asarray(albedo, dtype=jnp.float64)
        if alb_arr.shape == (ny, nx, n_wl):
            alb_arg, alb_y, alb_x = alb_arr, 0, 0
        elif alb_arr.shape == (n_wl,):
            alb_arg, alb_y, alb_x = alb_arr, None, None
        else:
            raise ValueError(
                f"albedo must have shape {(n_wl,)} or {(ny, nx, n_wl)}, got {alb_arr.shape}"
            )

    def _opt3d(val: jax.Array | None, name: str):
        if val is None:
            return None, None, None
        arr = jnp.asarray(val, dtype=jnp.float64)
        if arr.shape != (nz, ny, nx):
            raise ValueError(f"{name} must have shape {(nz, ny, nx)}, got {arr.shape}")
        return arr, 1, 1

    def _opt4d(val: jax.Array | None, name: str):
        if val is None:
            return None, None, None
        arr = jnp.asarray(val, dtype=jnp.float64)
        if arr.shape != (nz, ny, nx, n_wl):
            raise ValueError(f"{name} must have shape {(nz, ny, nx, n_wl)}, got {arr.shape}")
        return arr, 1, 1

    lwc_arg, lwc_y, lwc_x = _opt3d(lwc, "lwc")
    iwc_arg, iwc_y, iwc_x = _opt3d(iwc, "iwc")
    rwc_arg, rwc_y, rwc_x = _opt3d(rwc, "rwc")
    swc_arg, swc_y, swc_x = _opt3d(swc, "swc")
    gwc_arg, gwc_y, gwc_x = _opt3d(gwc, "gwc")
    cf_arg, cf_y, cf_x = _opt3d(cldfrac, "cldfrac")
    dens_arg, dens_y, dens_x = _opt3d(air_dens, "air_dens")

    tcld_arg, tcld_y, tcld_x = _opt4d(tau_cld, "tau_cld")
    scld_arg, scld_y, scld_x = _opt4d(ssa_cld, "ssa_cld")
    gcld_arg, gcld_y, gcld_x = _opt4d(g_cld, "g_cld")
    taer_arg, taer_y, taer_x = _opt4d(tau_aero, "tau_aero")
    saer_arg, saer_y, saer_x = _opt4d(ssa_aero, "ssa_aero")
    gaer_arg, gaer_y, gaer_x = _opt4d(g_aero, "g_aero")

    has_acm_mode = acm_clouds is not None
    if has_acm_mode:
        acm_clds_arg = jnp.asarray(acm_clouds, dtype=jnp.float64)
        if acm_clds_arg.shape != (ny, nx):
            raise ValueError(f"acm_clouds must have shape {(ny, nx)}, got {acm_clds_arg.shape}")
        acm_clds_y, acm_clds_x = 0, 0
        acm_cf_arg, acm_cf_y, acm_cf_x = _opt3d(acm_cfrac, "acm_cfrac")
        acm_lwc_arg, acm_lwc_y, acm_lwc_x = _opt3d(acm_lwc, "acm_lwc")
        acm_iwc_arg, acm_iwc_y, acm_iwc_x = _opt3d(acm_iwc, "acm_iwc")
        acm_rwc_arg, acm_rwc_y, acm_rwc_x = _opt3d(acm_rwc, "acm_rwc")
        acm_gwc_arg, acm_gwc_y, acm_gwc_x = _opt3d(acm_gwc, "acm_gwc")
    else:
        acm_clds_arg = acm_cf_arg = acm_lwc_arg = acm_iwc_arg = acm_rwc_arg = acm_gwc_arg = None
        acm_clds_y = acm_cf_y = acm_lwc_y = acm_iwc_y = acm_rwc_y = acm_gwc_y = None
        acm_clds_x = acm_cf_x = acm_lwc_x = acm_iwc_x = acm_rwc_x = acm_gwc_x = None

    def _col_pass1_only(
        t_c, p_c, zf_c, zh_c, o3_c, no2_c, cos_c,
        zsfc_c, o3col_c, alb_c,
        lwc_c, iwc_c, rwc_c, swc_c, gwc_c, cf_c, ow_c, si_c, sn_c,
        tcld_c, scld_c, gcld_c, taer_c, saer_c, gaer_c, dens_c,
    ) -> jax.Array:
        return phot_column(
            phot_table,
            optics_table,
            t_c, p_c, zf_c, zh_c, o3_c, no2_c, cos_c, rsqd_arr,
            zsfc=zsfc_c,
            total_o3_col=o3col_c,
            min_strat_o3_frac=min_strat_o3_frac,
            albedo=alb_c,
            lwc=lwc_c,
            iwc=iwc_c,
            rwc=rwc_c,
            swc=swc_c,
            gwc=gwc_c,
            cldfrac=cf_c,
            cloud_layering=cloud_layering,
            owater_frac=ow_c,
            seaice_frac=si_c,
            snow_frac=sn_c,
            tau_cld=tcld_c,
            ssa_cld=scld_c,
            g_cld=gcld_c,
            tau_aero=taer_c,
            ssa_aero=saer_c,
            g_aero=gaer_c,
            air_dens=dens_c,
            cos_sza_min=cos_sza_min,
            return_diagnostics=False,
        )

    def _col_pass1_with_cld(
        t_c, p_c, zf_c, zh_c, o3_c, no2_c, cos_c,
        zsfc_c, o3col_c, alb_c,
        lwc_c, iwc_c, rwc_c, swc_c, gwc_c, cf_c, ow_c, si_c, sn_c,
        tcld_c, scld_c, gcld_c, taer_c, saer_c, gaer_c, dens_c,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        alb_eff = optics_table.default_alb if alb_c is None else alb_c
        cld_res = _resolve_column_cloud_optics(
            optics_table,
            t_c,
            zf_c,
            lwc=lwc_c,
            iwc=iwc_c,
            rwc=rwc_c,
            swc=swc_c,
            gwc=gwc_c,
            cldfrac=cf_c,
            cloud_layering=cloud_layering,
            owater_frac=ow_c,
            seaice_frac=si_c,
            snow_frac=sn_c,
            tau_cld=tcld_c,
            ssa_cld=scld_c,
            g_cld=gcld_c,
        )
        diag_res = _phot_column_single_pass(
            phot_table,
            optics_table,
            t_c, p_c, zf_c, zh_c, o3_c, no2_c, cos_c, rsqd_arr, alb_eff,
            zsfc=zsfc_c,
            total_o3_col=o3col_c,
            min_strat_o3_frac=min_strat_o3_frac,
            precomputed_cld_optics=cld_res,
            tau_aero=taer_c,
            ssa_aero=saer_c,
            g_aero=gaer_c,
            air_dens=dens_c,
            cos_sza_min=cos_sza_min,
        )
        return diag_res.rj, cld_res[0], cld_res[1], cld_res[2]

    def _col_pass2(
        t_c, p_c, zf_c, zh_c, o3_c, no2_c, cos_c,
        zsfc_c, o3col_c, alb_c,
        ow_c, si_c, sn_c,
        taer_c, saer_c, gaer_c, dens_c,
        dt_res_c, dtscat_res_c, g_res_c,
        acm_cf_c, acm_lwc_c, acm_iwc_c, acm_rwc_c, acm_gwc_c,
    ) -> jax.Array:
        alb_eff = optics_table.default_alb if alb_c is None else alb_c
        cf_a = jnp.zeros((t_c.shape[0],), dtype=jnp.float64) if acm_cf_c is None else acm_cf_c
        cld_p2 = _merge_acm_cloud_optics(
            optics_table,
            t_c,
            zf_c,
            dt_res_c,
            dtscat_res_c,
            g_res_c,
            cf_a,
            acm_lwc_c,
            acm_iwc_c,
            acm_rwc_c,
            acm_gwc_c,
            owater_frac=ow_c,
            seaice_frac=si_c,
            snow_frac=sn_c,
        )
        diag_acm = _phot_column_single_pass(
            phot_table,
            optics_table,
            t_c, p_c, zf_c, zh_c, o3_c, no2_c, cos_c, rsqd_arr, alb_eff,
            zsfc=zsfc_c,
            total_o3_col=o3col_c,
            min_strat_o3_frac=min_strat_o3_frac,
            precomputed_cld_optics=cld_p2,
            tau_aero=taer_c,
            ssa_aero=saer_c,
            g_aero=gaer_c,
            air_dens=dens_c,
            cos_sza_min=cos_sza_min,
        )
        return diag_acm.rj

    # Outer vmap strips y -> (nz, nx, ...) or (nx, ...); inner vmap strips x -> (nz, ...) or ()
    base_y_axes = (
        1, 1, 1, 1, 1, 1, 0,
        zsfc_y, o3c_y, alb_y,
        lwc_y, iwc_y, rwc_y, swc_y, gwc_y, cf_y, ow_y, si_y, sn_y,
        tcld_y, scld_y, gcld_y, taer_y, saer_y, gaer_y, dens_y,
    )
    base_x_axes = (
        1, 1, 1, 1, 1, 1, 0,
        zsfc_x, o3c_x, alb_x,
        lwc_x, iwc_x, rwc_x, swc_x, gwc_x, cf_x, ow_x, si_x, sn_x,
        tcld_x, scld_x, gcld_x, taer_x, saer_x, gaer_x, dens_x,
    )
    acm_y_axes = (acm_clds_y, acm_cf_y, acm_lwc_y, acm_iwc_y, acm_rwc_y, acm_gwc_y)
    acm_x_axes = (acm_clds_x, acm_cf_x, acm_lwc_x, acm_iwc_x, acm_rwc_x, acm_gwc_x)

    y_axes = base_y_axes + acm_y_axes if has_acm_mode else base_y_axes

    all_base_args = (
        t, p, zf_arr, zh_arr, o3_arr, no2_arr, cos_arr,
        zsfc_arg, o3c_arg, alb_arg,
        lwc_arg, iwc_arg, rwc_arg, swc_arg, gwc_arg, cf_arg, ow_arg, si_arg, sn_arg,
        tcld_arg, scld_arg, gcld_arg, taer_arg, saer_arg, gaer_arg, dens_arg,
    )
    all_acm_args = (
        acm_clds_arg, acm_cf_arg, acm_lwc_arg, acm_iwc_arg, acm_rwc_arg, acm_gwc_arg
    )
    all_args = all_base_args + all_acm_args if has_acm_mode else all_base_args

    if not has_acm_mode:
        vmapped = jax.vmap(
            jax.vmap(_col_pass1_only, in_axes=base_x_axes, out_axes=1),
            in_axes=base_y_axes,
            out_axes=1,
        )

        def _eval_chunk(call_args) -> jax.Array:
            return vmapped(*call_args)
    else:
        vmapped_p1 = jax.vmap(
            jax.vmap(_col_pass1_with_cld, in_axes=base_x_axes, out_axes=(1, 1, 1, 1)),
            in_axes=base_y_axes,
            out_axes=(1, 1, 1, 1),
        )
        p2_y_axes = (
            1, 1, 1, 1, 1, 1, 0,
            zsfc_y, o3c_y, alb_y,
            ow_y, si_y, sn_y,
            taer_y, saer_y, gaer_y, dens_y,
            1, 1, 1,
            acm_cf_y, acm_lwc_y, acm_iwc_y, acm_rwc_y, acm_gwc_y,
        )
        p2_x_axes = (
            1, 1, 1, 1, 1, 1, 0,
            zsfc_x, o3c_x, alb_x,
            ow_x, si_x, sn_x,
            taer_x, saer_x, gaer_x, dens_x,
            1, 1, 1,
            acm_cf_x, acm_lwc_x, acm_iwc_x, acm_rwc_x, acm_gwc_x,
        )
        vmapped_p2 = jax.vmap(
            jax.vmap(_col_pass2, in_axes=p2_x_axes, out_axes=1),
            in_axes=p2_y_axes,
            out_axes=1,
        )

        def _eval_chunk(call_args) -> jax.Array:
            base_c = call_args[:26]
            acm_c = call_args[26:]
            rj_res, dt_res, dtscat_res, g_res = vmapped_p1(*base_c)

            cos_c = base_c[6]
            acm_clds_c = acm_c[0]
            # Chunk-level clear-sky / nighttime skip: avoid 2nd RT pass when no sunlit ACM clouds
            has_sunlit_acm = jnp.any((acm_clds_c > 0.0) & (cos_c > cos_sza_min))

            def _run_p2_and_blend(op):
                rj_r, dt_r, dtscat_r, g_r, b_c, a_c = op
                p2_in = (
                    b_c[0], b_c[1], b_c[2], b_c[3], b_c[4], b_c[5], b_c[6],
                    b_c[7], b_c[8], b_c[9],
                    b_c[16], b_c[17], b_c[18],
                    b_c[22], b_c[23], b_c[24], b_c[25],
                    dt_r, dtscat_r, g_r,
                    a_c[1], a_c[2], a_c[3], a_c[4], a_c[5],
                )
                rj_acm = vmapped_p2(*p2_in)
                w_acm = a_c[0][None, :, :, None]
                w_res = jnp.maximum(1.0 - w_acm, 0.0)
                return jnp.where(w_acm > 0.0, w_acm * rj_acm + w_res * rj_r, rj_r)

            return jax.lax.cond(
                has_sunlit_acm,
                _run_p2_and_blend,
                lambda op: op[0],
                (rj_res, dt_res, dtscat_res, g_res, base_c, acm_c),
            )

    if chunk_y is None:
        return _eval_chunk(all_args)

    cy = int(chunk_y)
    if cy < 1:
        raise ValueError(f"chunk_y must be a positive integer or None, got {chunk_y}")
    if cy >= ny:
        return _eval_chunk(all_args)

    n_chunks = (ny + cy - 1) // cy
    ny_pad = n_chunks * cy
    pad = ny_pad - ny

    # Split arguments into y-chunked (scanned) vs broadcast/None (closed over)
    scan_positions: list[int] = []
    scan_arrays: list[jax.Array] = []
    static_args: list[jax.Array | None] = list(all_args)

    for idx, (arg, y_ax) in enumerate(zip(all_args, y_axes)):
        if arg is None or y_ax is None:
            continue
        arr = arg
        if pad > 0:
            pad_width = tuple(
                (0, pad) if d == y_ax else (0, 0) for d in range(arr.ndim)
            )
            arr = jnp.pad(arr, pad_width, mode="edge")
        # Split y_ax -> (n_chunks, cy) and move n_chunks to axis 0 for lax.scan
        new_shape = arr.shape[:y_ax] + (n_chunks, cy) + arr.shape[y_ax + 1 :]
        arr = arr.reshape(new_shape)
        if y_ax != 0:
            arr = jnp.moveaxis(arr, y_ax, 0)
        scan_positions.append(idx)
        scan_arrays.append(arr)
        static_args[idx] = None

    def _scan_body(_carry, chunk_vals):
        call_args = list(static_args)
        for pos, val in zip(scan_positions, chunk_vals):
            call_args[pos] = val
        return None, _eval_chunk(tuple(call_args))

    if checkpoint_chunks:
        _scan_body = jax.checkpoint(_scan_body)

    _, out_chunks = jax.lax.scan(_scan_body, None, tuple(scan_arrays))
    # out_chunks: (n_chunks, nz, cy, nx, n_phot) -> (nz, ny, nx, n_phot)
    out = jnp.moveaxis(out_chunks, 0, 1).reshape((nz, ny_pad, nx, -1))
    return out[:, :ny, :, :]
