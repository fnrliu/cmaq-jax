"""CMAQ v6.0 offline windblown dust aerosol emissions (`CTM_WB_DUST`, `CTM_BROWN_VEG`).

Faithful CPU/NumPy port of CMAQ v6.0 windblown dust modules for zero-overhead
preprocessing in ``io_cmaq.py`` / ``preprocess_12se1.py``:
- ``external/CMAQ/CCTM/src/emis/emis/DUST_EMIS.F`` (``GET_DUST_EMIS``, ``DUST_HFLUX``)
- ``external/CMAQ/CCTM/src/emis/emis/lus_data_module.F`` & ``LUS_DEFN.F``
- ``external/CMAQ/CCTM/src/util/util/interp_dat.F`` (``INTERP_V`` for ``pv_avg.dat`` / ``npv_avg.dat``)
- ``external/CMAQ/CCTM/src/aero/aero6/AERO_DATA.F`` (``dust_spc``, ``dust_dens``)

All dust outputs are returned as layer-0 concentration tendencies in
``[ug m^-3 s^-1]`` (mass), ``[# m^-3 s^-1]`` (number), and ``[m^2 m^-3 s^-1]``
(dry surface area), ready for direct injection into hourly ``aero_emis`` via
:func:`add_wbdust_to_aero_emis` with zero GPU runtime or AD overhead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .aero_data import AeroState, AeroTable

# Exact CMAQ v6.0 const_mod.f90 / DUST_EMIS.F / AERO_DATA.F constants
_PI: float = 3.14159265
_F6PI: float = 6.0 / _PI
_GRAV: float = 9.80622  # [m s^-2]
_KARMAN: float = 0.40  # von Karman constant [-]
_GPKG: float = 1.0e3  # [g kg^-1]

# Kok (2011) / Nabat et al. (2012) fresh-dust modal split & lognormal parameters
_FRACMJ: float = 0.07  # Accumulation mode mass fraction [-]
_FRACMK: float = 0.93  # Coarse mode mass fraction [-]
_DGVJ: float = 1.3914  # Accum mode geometric mean diameter [um]
_DGVK: float = 5.2590  # Coarse mode geometric mean diameter [um]
_SIGJ: float = 2.0000  # Accum mode geometric std dev [-]
_SIGK: float = 2.0000  # Coarse mode geometric std dev [-]
_L2SGJ: float = math.log(_SIGJ) ** 2
_L2SGK: float = math.log(_SIGK) ** 2
_FACTNUMJ: float = 1.0e18 * math.exp(4.5 * _L2SGJ) / (_DGVJ**3)
_FACTNUMK: float = 1.0e18 * math.exp(4.5 * _L2SGK) / (_DGVK**3)
_FACTSRFJ: float = _PI * 1.0e6 * math.exp(0.5 * _L2SGJ) / _DGVJ
_FACTSRFK: float = _PI * 1.0e6 * math.exp(0.5 * _L2SGK) / _DGVK

# Exact CMAQ v6.0 DESID_AERO_REF (`AERO_DATA.F:440-441`, `AERO_EMIS.F:235-240`)
# runtime modal size-distribution factors for `FINE_WBDUST` and `COARSE_WBDUST`
_DESID_DGVJ_M: float = 1.391e-6  # Accumulation-mode geometric mean diameter [m]
_DESID_DGVK_M: float = 5.26e-6  # Coarse-mode geometric mean diameter [m]
_DESID_FACTNUMJ: float = math.exp(4.5 * _L2SGJ) / (_DESID_DGVJ_M**3)  # [# m^-3]
_DESID_FACTNUMK: float = math.exp(4.5 * _L2SGK) / (_DESID_DGVK_M**3)  # [# m^-3]
_DESID_FACTSRFJ: float = _PI * math.exp(0.5 * _L2SGJ) / _DESID_DGVJ_M  # [m^2 m^-3]
_DESID_FACTSRFK: float = _PI * math.exp(0.5 * _L2SGK) / _DESID_DGVK_M  # [m^2 m^-3]

# Note: DUST_EMIS.F L1152-1153 indexes dust_dens(1)=2200.0 for J-mode and
# dust_dens(2)=2156.55 for K-mode (AERO_DATA.F L550). Those DUSTOUTN/DUSTOUTS
# arrays are diagnostic-only in CMAQ; runtime VDEMIS_DIFF injection uses
# DESID_SIZE_DIST (AERO_EMIS.F:495-562), implemented in add_wbdust_to_aero_emis.
_DUST_DENS_J: float = 2200.0  # [kg m^-3]
_DUST_DENS_K: float = 2156.55  # [kg m^-3]

# Drag partitioning constants (Xi & Sokolik, JGR 2015; DUST_EMIS.F L624-633)
_SIGV_MV: float = 1.45 * 0.16  # 0.232
_BETAV_MV: float = 202.0 * 0.16  # 32.32
_SIGB_MB: float = 1.0 * 0.5  # 0.5
_BETAB_MB: float = 90.0 * 0.5  # 45.0

# Solid roughness elements for 1:shrubland, 2:shrubgrass, 3:barrenland, 4:cropland
_LAMBDAB = np.array([0.03, 0.04, 0.0001, 0.15], dtype=np.float64)
_HB_LAMBDAB = np.array([6.0e-4, 8.0e-4, 2.0e-6, 3.0e-3], dtype=np.float64)

# Erodibility potential of [clay, silt, sand] (DUST_EMIS.F L169-172)
_EROPOT = np.array([0.08, 1.00, 0.12], dtype=np.float64)

# Soil moisture gravimetric upper limits for 16 WRF soil types [kg kg^-1] (L705-721)
_SOILML1 = np.array(
    [
        0.242,  # 1: Sand
        0.257,  # 2: Loamy Sand
        0.286,  # 3: Sandy Loam
        0.350,  # 4: Silt Loam
        0.350,  # 5: Silt
        0.307,  # 6: Loam
        0.277,  # 7: Sandy Clay Loam
        0.350,  # 8: Silty Clay Loam
        0.332,  # 9: Clay Loam
        0.284,  # 10: Sandy Clay
        0.357,  # 11: Silty Clay
        0.344,  # 12: Clay
        0.329,  # 13: Organic Material
        0.000,  # 14: Water
        0.170,  # 15: BedRock
        0.280,  # 16: Other
    ],
    dtype=np.float64,
)

# Soil texture lookup [csand, fmsand, silt, clay] for 16 WRF soil types (Menut et al. 2013)
_SOILTXT = np.array(
    [
        [0.46, 0.46, 0.05, 0.03],  # 1: Sand
        [0.41, 0.41, 0.18, 0.00],  # 2: Loamy Sand
        [0.29, 0.29, 0.32, 0.10],  # 3: Sandy Loam
        [0.00, 0.17, 0.70, 0.13],  # 4: Silt Loam
        [0.00, 0.10, 0.85, 0.05],  # 5: Silt
        [0.00, 0.43, 0.39, 0.18],  # 6: Loam
        [0.29, 0.29, 0.15, 0.27],  # 7: Sandy Clay Loam
        [0.00, 0.10, 0.56, 0.34],  # 8: Silty Clay Loam
        [0.00, 0.32, 0.34, 0.34],  # 9: Clay Loam
        [0.00, 0.52, 0.06, 0.42],  # 10: Sandy Clay
        [0.00, 0.06, 0.47, 0.47],  # 11: Silty Clay
        [0.00, 0.22, 0.20, 0.58],  # 12: Clay
        [0.00, 0.00, 0.00, 0.00],  # 13: Organic Material
        [0.00, 0.00, 0.00, 0.00],  # 14: Water
        [0.00, 0.00, 0.00, 0.00],  # 15: BedRock
        [0.00, 0.00, 0.00, 0.00],  # 16: Other
    ],
    dtype=np.float64,
)

# Particle diameters [m] for [coarse sand, fine-medium sand, silt, clay] (L748-752)
_DP = np.array([690.0e-6, 210.0e-6, 125.0e-6, 2.0e-6], dtype=np.float64)
_UTSTAR_A: float = 260.60061  # 0.0123 * 2650.0 * 9.81 / 1.227
_UTSTAR_B: float = 1.6540342e-06  # 0.0123 * 0.000165 / 1.227
_UTSTAR_DRY = np.sqrt(_UTSTAR_A * _DP + _UTSTAR_B / _DP)  # (4,) [m s^-1]

# Lu & Shao (1999) / Kang et al. (2011) soil-type vertical/horizontal flux factors (1-based j)
_FLXFAC1 = np.array(
    [
        5.886e-5,   # 1: sand
        5.886e-5,   # 2: loamy sand
        5.2974e-5,  # 3: sandy loam
        5.2974e-5,  # 4: silt loam
        2.3544e-5,  # 5: silt (clay group in CMAQ L1022!)
        5.2974e-5,  # 6: loam
        9.4176e-5,  # 7: sandy clay loam
        5.2974e-5,  # 8: silty clay loam
        5.2974e-5,  # 9: clay loam
        2.3544e-5,  # 10: sandy clay
        2.3544e-5,  # 11: silty clay
        2.3544e-5,  # 12: clay
        0.0,        # 13: organic
        0.0,        # 14: water
        0.0,        # 15: bedrock
        0.0,        # 16: other
    ],
    dtype=np.float64,
)
_FLXFAC2 = np.array(
    [
        1.5215430,  # 1
        1.5215430,  # 2
        1.0758933,  # 3
        1.0758933,  # 4
        0.1964303,  # 5
        1.0758933,  # 6
        1.0758933,  # 7
        1.0758933,  # 8
        1.0758933,  # 9
        0.1964303,  # 10
        0.1964303,  # 11
        0.1964303,  # 12
        0.3402273,  # 13
        0.3402273,  # 14
        0.3402273,  # 15
        0.3402273,  # 16
    ],
    dtype=np.float64,
)

# Desert landuse mapping from lus_data_module.F (1-based LUFRAC indices -> 0-based)
# Value is (tuple of 0-based lufrac indices, tuple of 0-based emap BELD3 category indices in {0,1,2})
_DUST_LU_SCHEMES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "NLCD40": (
        (5, 6, 26, 30, 31, 15),  # LUFRAC 6, 7, 27, 31, 32, 16
        (0, 0, 2, 0, 0, 2),      # dmap: 1, 1, 3, 1, 1, 3 -> 0-based
    ),
    "NLCD50": (
        (36, 37, 6, 11, 12, 17, 46),  # LUFRAC 37, 38, 7, 12, 13, 18, 47
        (0, 0, 2, 0, 0, 2, 2),        # dmap: 1, 1, 3, 1, 1, 3, 3 -> 0-based
    ),
    "NLCD-MODIS": (
        (36, 37, 6, 11, 12, 17, 46),
        (0, 0, 2, 0, 0, 2, 2),
    ),
    "MODIS_NOAH": (
        (5, 6, 15, 19),  # LUFRAC 6, 7, 16, 20
        (0, 0, 2, 2),    # dmap: 1, 1, 3, 3 -> 0-based
    ),
    "USGS24": (
        (7, 18, 21, 22),  # LUFRAC 8, 19, 22, 23
        (0, 2, 2, 2),     # dmap: 1, 3, 3, 3 -> 0-based
    ),
}

# Exact AERO_DATA.F L513-543 & CMAQ v6.0 cb6r5_ae7_aq DESID (CTM_LOG_000 L4047-4068)
# windblown dust chemical speciation table:
# (CMAQ AeroTable bulk species name, fine_frac, coarse_frac)
# Note: In AE7 (semi-volatile POA), DESID maps PMFINE_LVPO1/LVOO1 -> ALVPO1J/ALVOO1J
# and intentionally omits PMFINE_POC/PNCOM (which were the non-volatile AE6 equivalents),
# so fine fractions sum to 0.99998 (17 fine + 5 coarse = 22 active species).
# Mechanism-aware fallback aliases for semi-volatile organic dust species:
# AE7 maps PMFINE_LVPO1/LVOO1 -> ALVPO1/ALVOO1; CRACMM2/CRACMM3 map them ->
# AROCN2OXY2/AROCN2OXY8 (CMAQ_Chem_Control_cracmm{2,3}.nml L194-195).
_WBDUST_SPECIES_ALIASES: dict[str, tuple[str, ...]] = {
    "ALVPO1": ("ALVPO1", "AROCN2OXY2"),
    "ALVOO1": ("ALVOO1", "AROCN2OXY8"),
}

WBDUST_SPECIES_SPEC: tuple[tuple[str, float, float], ...] = (
    ("ASO4", 0.02250, 0.02655),
    ("ANO3", 0.00020, 0.00160),
    ("ACL", 0.00945, 0.01190),
    ("ANH4", 0.00005, 0.0),
    ("ANA", 0.03935, 0.0),
    ("ACA", 0.07940, 0.0),
    ("AMG", 0.01900, 0.0),
    ("AK", 0.03770, 0.0),
    ("ALVPO1", 0.01501, 0.0),
    ("ALVOO1", 2.23e-5, 0.0),
    ("AFE", 0.03355, 0.0),
    ("AAL", 0.05695, 0.0),
    ("ASI", 0.19425, 0.0),
    ("ATI", 0.00280, 0.0),
    ("AMN", 0.00115, 0.0),
    ("AH2O", 0.00541, 0.00637),
    ("AOTHR", 0.48319, 0.0),
    ("ASOIL", 0.0, 0.95358),
)


@dataclass(frozen=True)
class WbDustEmis:
    """Layer-0 windblown dust aerosol emission tendencies from :func:`compute_wbdust_emis`.

    Attributes:
        dust_em_g_m3_s: Total windblown dust mass tendency, shape ``(ny, nx)``
            ``[g m^-3 s^-1]``.
        edust_j_ug_m3_s: Accumulation-mode total dust mass tendency,
            shape ``(ny, nx)`` ``[ug m^-3 s^-1]``.
        edust_k_ug_m3_s: Coarse-mode total dust mass tendency,
            shape ``(ny, nx)`` ``[ug m^-3 s^-1]``.
        num_j_m3_s: Accumulation-mode diagnostic number tendency from
            ``DUST_EMIS.F`` (``DUSTOUTN(1)``), shape ``(ny, nx)`` ``[# m^-3 s^-1]``.
            Note: CMAQ runtime injection ignores ``DUSTOUTN``/``DUSTOUTS`` and
            computes modal number/surface area via ``DESID_SIZE_DIST`` inside
            :func:`add_wbdust_to_aero_emis`.
        num_k_m3_s: Coarse-mode diagnostic number tendency from
            ``DUST_EMIS.F`` (``DUSTOUTN(2)``), shape ``(ny, nx)`` ``[# m^-3 s^-1]``.
        srf_j_m2_m3_s: Accumulation-mode diagnostic dry surface area tendency from
            ``DUST_EMIS.F`` (``DUSTOUTS(1)``), shape ``(ny, nx)`` ``[m^2 m^-3 s^-1]``.
        srf_k_m2_m3_s: Coarse-mode diagnostic dry surface area tendency from
            ``DUST_EMIS.F`` (``DUSTOUTS(2)``), shape ``(ny, nx)`` ``[m^2 m^-3 s^-1]``.
    """

    dust_em_g_m3_s: np.ndarray
    edust_j_ug_m3_s: np.ndarray
    edust_k_ug_m3_s: np.ndarray
    num_j_m3_s: np.ndarray
    num_k_m3_s: np.ndarray
    srf_j_m2_m3_s: np.ndarray
    srf_k_m2_m3_s: np.ndarray


def _yr2day(jyear: int) -> float:
    """Match IOAPI/CMAQ ``YR2DAY(year)`` reciprocal days-per-year."""
    is_leap = (jyear % 4 == 0) and ((jyear % 100 != 0) or (jyear % 400 == 0))
    return 1.0 / 366.0 if is_leap else 1.0 / 365.0


def interp_veg_dat(
    path: str | Path,
    jdate: int,
    jtime: int,
    lat: np.ndarray,
    lon: np.ndarray,
) -> np.ndarray:
    """Interpolate a CMAQ ``pv_avg.dat`` / ``npv_avg.dat`` global grid onto ``(lat, lon)``.

    Exact port of ``external/CMAQ/CCTM/src/util/util/interp_dat.F`` (``INTERP_V``),
    including out-of-range year wrapping, periodic longitude wrap
    ``oz(:, nlon) = oz(:, 1)``, and missing-data (``<= 0``) weighted trilinear
    interpolation.

    Args:
        path: Path to ASCII ``pv_avg.dat`` or ``npv_avg.dat`` file.
        jdate: Julian date ``YYYYDDD`` (e.g. ``2022182``).
        jtime: Time ``HHMMSS`` (e.g. ``0``).
        lat: Target latitudes, shape ``(ny, nx)`` ``[deg]``.
        lon: Target longitudes, shape ``(ny, nx)`` ``[deg]``.

    Returns:
        Interpolated vegetation fraction array, shape ``(ny, nx)`` ``[1]``.
    """
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)

    p = Path(path)
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        nlat = int(f.readline().split()[1])
        nlon = int(f.readline().split()[1])
        f.readline()  # header line

        # First pass: read only (tflag, lat) per record (fast even for 1800x3600x14)
        t_list: list[float] = []
        lat_grid = np.empty(nlat, dtype=np.float64)
        rec = 0
        for line in f:
            toks = line.split(None, 2)
            if len(toks) < 2:
                continue
            ilat_cur = rec % nlat
            if ilat_cur == 0:
                t_list.append(float(toks[0]))
            if rec < nlat:
                lat_grid[ilat_cur] = float(toks[1])
            rec += 1

    t_arr = np.asarray(t_list, dtype=np.float64)
    nt = len(t_arr)
    if nt < 2:
        raise ValueError(f"Expected >= 2 time slices in {p}, found {nt}")

    # Longitude grid matching interp_dat.F L129-132
    lon_grid = -180.0 + (360.0 / float(nlon - 1)) * np.arange(nlon, dtype=np.float64)

    # Temporal date calculation & out-of-range year wrap (interp_dat.F L190-251)
    jyear = int(jdate) // 1000
    jday = int(jdate) - jyear * 1000
    sec = (int(jtime) % 100) + 60 * ((int(jtime) // 100) % 100) + 3600 * (int(jtime) // 10000)
    tdate = float(jyear) + (float(jday) + float(sec) / 86400.0) * _yr2day(jyear)
    strdate = float(np.min(t_arr))
    enddate = float(np.max(t_arr))

    tdate_temp = tdate
    if tdate >= enddate:
        tdate_temp = math.trunc(enddate) + (tdate - math.trunc(tdate))
        if tdate_temp > enddate:
            tdate_temp -= 1.0
    elif tdate <= strdate:
        tdate_temp = float(int(strdate)) + (tdate - float(int(tdate)))
        if tdate_temp < strdate:
            tdate_temp += 1.0

    it_prev = 0
    for k in range(nt - 1):
        if t_arr[k] <= tdate_temp <= t_arr[k + 1]:
            it_prev = k
            break
    it_next = it_prev + 1
    x1 = (tdate_temp - t_arr[it_prev]) / (t_arr[it_next] - t_arr[it_prev])

    # Second pass: load ONLY the 2 bounding time slices (it_prev, it_next)
    oz = np.zeros((2, nlat, nlon), dtype=np.float64)
    start_line = it_prev * nlat
    end_line = (it_next + 1) * nlat
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for _ in range(3 + start_line):
            f.readline()
        for row_i in range(end_line - start_line):
            line = f.readline()
            s_idx = 0 if row_i < nlat else 1
            ilat_i = row_i if row_i < nlat else (row_i - nlat)
            vals = np.fromstring(line, sep=" ", dtype=np.float64)
            # First two columns are tflag and lat; next nlon-1 are values
            oz[s_idx, ilat_i, : nlon - 1] = vals[2 : 2 + (nlon - 1)]
            oz[s_idx, ilat_i, nlon - 1] = oz[s_idx, ilat_i, 0]

    # Spatial bilinear + temporal interpolation (interp_dat.F L295-465)
    max_lat = float(np.max(lat_grid))
    min_lat = float(np.min(lat_grid))
    latm = np.clip(lat_arr, min_lat, max_lat)

    # lat_grid is North -> South (monotonically decreasing)
    # Find ilat in [0, nlat-2] with lat_grid[ilat] >= latm >= lat_grid[ilat+1]
    lat_rev = lat_grid[::-1]
    idx_rev = np.searchsorted(lat_rev, latm, side="right") - 1
    idx_rev = np.clip(idx_rev, 0, nlat - 2)
    ilat = (nlat - 2) - idx_rev
    x2 = (latm - lat_grid[ilat + 1]) / (lat_grid[ilat] - lat_grid[ilat + 1])

    # lon_grid is monotonically increasing from -180 to +180
    ilon = np.searchsorted(lon_grid, lon_arr, side="right") - 1
    ilon = np.clip(ilon, 0, nlon - 2)
    x3 = (lon_arr - lon_grid[ilon]) / (lon_grid[ilon + 1] - lon_grid[ilon])

    # 8 cube corners with missing-data (<= 0) masking matching interp_dat.F L330-399
    c_vals = [
        oz[1, ilat, ilon + 1],
        oz[1, ilat, ilon],
        oz[1, ilat + 1, ilon + 1],
        oz[1, ilat + 1, ilon],
        oz[0, ilat, ilon + 1],
        oz[0, ilat, ilon],
        oz[0, ilat + 1, ilon + 1],
        oz[0, ilat + 1, ilon],
    ]
    c_wts = [
        x1 * x2 * x3,
        x1 * x2 * (1.0 - x3),
        x1 * (1.0 - x2) * x3,
        x1 * (1.0 - x2) * (1.0 - x3),
        (1.0 - x1) * x2 * x3,
        (1.0 - x1) * x2 * (1.0 - x3),
        (1.0 - x1) * (1.0 - x2) * x3,
        (1.0 - x1) * (1.0 - x2) * (1.0 - x3),
    ]

    datvar = np.zeros_like(lat_arr, dtype=np.float64)
    total = np.zeros_like(lat_arr, dtype=np.float64)
    for v_c, w_c in zip(c_vals, c_wts):
        valid = v_c > 0.0
        datvar += np.where(valid, w_c * v_c, 0.0)
        total += np.where(valid, w_c, 0.0)

    out = np.where(total > 0.0, datvar / np.where(total > 0.0, total, 1.0), 0.0)

    # Polar blending if any cells exceed max_lat or fall below min_lat (interp_dat.F L403-465)
    if np.any(lat_arr >= max_lat):
        valid_np = (oz[0, 0, :] > 0.0) & (oz[1, 0, :] > 0.0)
        if np.any(valid_np):
            np_oz = float(np.mean((1.0 - x1) * oz[0, 0, valid_np] + x1 * oz[1, 0, valid_np]))
            m_np = (lat_arr >= max_lat) & (total > 0.0)
            frac_np = (lat_arr - max_lat) * 0.1
            out = np.where(
                m_np,
                frac_np * (np_oz / np.where(m_np, total, 1.0)) + (1.0 - frac_np) * out,
                out,
            )
    if np.any(lat_arr <= min_lat):
        valid_sp = (oz[0, nlat - 1, :] > 0.0) & (oz[1, nlat - 1, :] > 0.0)
        if np.any(valid_sp):
            sp_oz = float(
                np.mean((1.0 - x1) * oz[0, nlat - 1, valid_sp] + x1 * oz[1, nlat - 1, valid_sp])
            )
            m_sp = (lat_arr <= min_lat) & (total > 0.0)
            frac_sp = (lat_arr - min_lat) * 0.1
            out = np.where(
                m_sp,
                frac_sp * (sp_oz / np.where(m_sp, total, 1.0)) + (1.0 - frac_sp) * out,
                out,
            )

    return out


def _veg_heights_from_jday(jday: int) -> tuple[np.ndarray, np.ndarray]:
    """Return monthly photosynthetic ``hv`` and non-photosynthetic ``hnpv`` heights [m].

    Exact port of ``DUST_EMIS.F`` lines 817-856.
    """
    if 59 < jday <= 90:
        hv = np.array([0.15, 0.05, 0.10, 0.05], dtype=np.float64)
    elif 90 < jday <= 120:
        hv = np.array([0.15, 0.10, 0.10, 0.05], dtype=np.float64)
    elif 120 < jday <= 151:
        hv = np.array([0.12, 0.20, 0.10, 0.10], dtype=np.float64)
    elif 151 < jday <= 181:
        hv = np.array([0.12, 0.15, 0.10, 0.30], dtype=np.float64)
    elif 181 < jday <= 212:
        hv = np.array([0.10, 0.12, 0.10, 0.50], dtype=np.float64)
    elif 212 < jday <= 243:
        hv = np.array([0.10, 0.12, 0.10, 0.50], dtype=np.float64)
    elif 243 < jday <= 273:
        hv = np.array([0.10, 0.10, 0.10, 0.30], dtype=np.float64)
    elif 273 < jday <= 304:
        hv = np.array([0.05, 0.08, 0.10, 0.10], dtype=np.float64)
    else:
        hv = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float64)

    if 59 < jday <= 90:
        hnpv = np.array([0.05, 0.05, 0.04, 0.05], dtype=np.float64)
    elif 90 < jday <= 243:
        hnpv = np.array([0.05, 0.05, 0.03, 0.05], dtype=np.float64)
    elif 243 < jday <= 273:
        hnpv = np.array([0.06, 0.10, 0.05, 0.15], dtype=np.float64)
    elif 273 < jday <= 304:
        hnpv = np.array([0.08, 0.10, 0.05, 0.15], dtype=np.float64)
    elif 304 < jday <= 334:
        hnpv = np.array([0.08, 0.08, 0.05, 0.10], dtype=np.float64)
    elif 334 < jday <= 365:
        hnpv = np.array([0.06, 0.08, 0.05, 0.10], dtype=np.float64)
    else:
        hnpv = np.array([0.06, 0.08, 0.04, 0.08], dtype=np.float64)

    return hv, hnpv


def detect_dust_land_scheme(n_lu_cats: int) -> str:
    """Infer CMAQ ``dust_land_scheme`` from the ``LUFRAC`` category count."""
    if n_lu_cats == 40:
        return "NLCD40"
    if n_lu_cats == 50:
        return "NLCD50"
    if n_lu_cats == 20:
        return "MODIS_NOAH"
    if n_lu_cats == 24:
        return "USGS24"
    raise ValueError(
        f"Unsupported LUFRAC category count {n_lu_cats}; expected 40 (NLCD40), "
        f"50 (NLCD50), 20 (MODIS_NOAH), or 24 (USGS24)."
    )


def compute_wbdust_emis(
    *,
    lufrac: np.ndarray,
    lwmask: np.ndarray,
    sltyp: np.ndarray,
    soim1: np.ndarray,
    wspd10: np.ndarray,
    rn: np.ndarray,
    rc: np.ndarray,
    snocov: np.ndarray,
    veg: np.ndarray,
    dens1: np.ndarray,
    dz1: np.ndarray,
    jdate: int,
    clay_px: np.ndarray | None = None,
    csand_px: np.ndarray | None = None,
    fmsand_px: np.ndarray | None = None,
    pv: np.ndarray | None = None,
    npv: np.ndarray | None = None,
    brown_veg: bool = False,
    wrf_v4p: bool = True,
    land_scheme: str | None = None,
) -> WbDustEmis:
    """Compute CMAQ v6.0 layer-0 windblown dust aerosol emission tendencies.

    Exact port of ``DUST_EMIS.F`` (``GET_DUST_EMIS`` + ``DUST_HFLUX``) and
    ``lus_data_module.F`` / ``LUS_DEFN.F``.

    Args:
        lufrac: Fractional land-use array from ``LUFRAC_CRO``, shape
            ``(n_lu, ny, nx)`` ``[0..1]``.
        lwmask: Land/water mask (``> 0`` land, ``0`` water), shape ``(ny, nx)`` ``[1]``.
        sltyp: 1-based WRF soil texture class in ``1..16``, shape ``(ny, nx)`` ``[1]``.
        soim1: Layer-1 volumetric soil moisture, shape ``(ny, nx)`` ``[m^3 m^-3]``.
        wspd10: 10-m wind speed, shape ``(ny, nx)`` ``[m s^-1]``.
        rn: Non-convective rain rate/accumulation in current hour, shape ``(ny, nx)`` ``[cm]``.
        rc: Convective rain rate/accumulation in current hour, shape ``(ny, nx)`` ``[cm]``.
        snocov: Fractional snow cover in ``[0, 1]``, shape ``(ny, nx)`` ``[1]``.
        veg: Vegetation fraction in ``[0, 1]`` from ``MET_CRO_2D``, shape ``(ny, nx)`` ``[1]``.
        dens1: Layer-1 air mass density, shape ``(ny, nx)`` ``[kg m^-3]``.
        dz1: Layer-1 geometric thickness (``ZF[0]``), shape ``(ny, nx)`` ``[m]``.
        jdate: Julian date ``YYYYDDD`` (used for monthly ``hv`` / ``hnpv``).
        clay_px, csand_px, fmsand_px: Optional WRFv4.1+ PX LSM soil mass
            fractions from ``MET_CRO_2D``, each shape ``(ny, nx)`` ``[kg kg^-1]``.
            When all three are provided, ``PXSOIL_AVAIL=True`` is used;
            otherwise CMAQ's Menut et al. (2013) ``soiltxt`` lookup is used.
        pv, npv: Photosynthetic and non-photosynthetic vegetation fractions
            from :func:`interp_veg_dat`, each shape ``(ny, nx)`` ``[1]``.
            Required when ``brown_veg=True``.
        brown_veg: Enable CMAQ ``CTM_BROWN_VEG=Y`` vegetation height & cover.
        wrf_v4p: ``True`` for WRF v4+ soil numbering (12SE1 benchmark default);
            ``False`` applies legacy ``j > 4 -> j + 1`` remap.
        land_scheme: Explicit CMAQ dust land scheme (``"NLCD40"``, ``"NLCD50"``,
            ``"MODIS_NOAH"``, ``"USGS24"``); inferred from ``lufrac.shape[0]`` if ``None``.

    Returns:
        :class:`WbDustEmis` with layer-0 mass ``[ug m^-3 s^-1]``, number
        ``[# m^-3 s^-1]``, and dry surface area ``[m^2 m^-3 s^-1]`` tendencies.
    """
    lu = np.asarray(lufrac, dtype=np.float64)
    ny, nx = lu.shape[1], lu.shape[2]
    scheme = land_scheme.upper() if land_scheme is not None else detect_dust_land_scheme(lu.shape[0])
    if scheme not in _DUST_LU_SCHEMES:
        raise ValueError(f"Unknown dust land_scheme={scheme!r}")
    lu_indices, emap_indices = _DUST_LU_SCHEMES[scheme]

    lw = np.asarray(lwmask, dtype=np.float64)
    j_soil = np.rint(np.asarray(sltyp, dtype=np.float64)).astype(np.int32)
    if not wrf_v4p:
        j_soil = np.where(j_soil > 4, j_soil + 1, j_soil)
        j_soil = np.minimum(j_soil, 13)
    j_idx = np.clip(j_soil, 1, 16) - 1  # 0-based index in [0..15]

    soim1_arr = np.asarray(soim1, dtype=np.float64)
    w10 = np.asarray(wspd10, dtype=np.float64)
    rain_cm = np.asarray(rn, dtype=np.float64) + np.asarray(rc, dtype=np.float64)
    sno = np.asarray(snocov, dtype=np.float64)
    dens = np.asarray(dens1, dtype=np.float64)
    rlay1hgt = 1.0 / np.asarray(dz1, dtype=np.float64)

    pxsoil_avail = (clay_px is not None) and (csand_px is not None) and (fmsand_px is not None)
    if pxsoil_avail:
        clay = np.asarray(clay_px, dtype=np.float64)
        csand = np.asarray(csand_px, dtype=np.float64)
        fmsand = np.asarray(fmsand_px, dtype=np.float64)
    else:
        csand = _SOILTXT[j_idx, 0]
        fmsand = _SOILTXT[j_idx, 1]
        clay = _SOILTXT[j_idx, 3]
    sandf = csand + fmsand
    siltf = 1.0 - clay - sandf

    jday = int(jdate) % 1000
    hv, hnpv = _veg_heights_from_jday(jday)

    if brown_veg:
        if pv is None or npv is None:
            raise ValueError("brown_veg=True requires both `pv` and `npv` arrays.")
        pv_arr = np.asarray(pv, dtype=np.float64)
        npv_arr = np.asarray(npv, dtype=np.float64)
        vegfrac = np.clip(pv_arr + npv_arr, 0.005, 0.95)
        vegfree = 1.0 - vegfrac
        pvfree = 1.0 - np.clip(pv_arr, 0.005, 0.95)
        npvfree = 1.0 - np.clip(npv_arr, 0.005, 0.95)
        lambdav = -0.35 * np.log(vegfree)
        lambdapv = -0.35 * np.log(pvfree)
        lambdanpv = -0.35 * np.log(npvfree)
    else:
        vegfrac = np.clip(np.asarray(veg, dtype=np.float64), 0.005, 0.95)
        vegfree = 1.0 - vegfrac
        lambdav = -0.35 * np.log(vegfree)
        lambdapv = None
        lambdanpv = None

    # Dust preconditions 1-4 (DUST_EMIS.F L959-976)
    can_dust_123 = (lw > 0.0) & (rain_cm <= 0.0254) & (sno < 0.001)
    wmax = (14.0 * clay + 17.0) * clay  # [%]
    soimt = soim1_arr * 1000.0 / (2650.0 * (0.511 + 0.126 * sandf))  # [kg kg^-1]
    soil_limit = _SOILML1[j_idx]
    can_dust = can_dust_123 & (soimt <= soil_limit)

    # Fecan (1999) soil moisture factor on u*t (L984-989)
    excess_w = np.maximum(100.0 * soimt - wmax, 0.0)
    fmoit = np.where(soimt <= 0.01 * wmax, 1.0, np.sqrt(1.0 + 1.21 * (excess_w**0.68)))

    # Erodibility potential & Lu-Shao / Kang flux factors (L992-1038)
    sd_ep = clay * _EROPOT[0] + siltf * _EROPOT[1] + sandf * _EROPOT[2]
    flxfac1 = _FLXFAC1[j_idx]
    flxfac2 = _FLXFAC2[j_idx]
    soiltxt_4 = np.stack([csand, fmsand, siltf, clay], axis=-1)  # (ny, nx, 4)
    cfac_dens_ep = (1000.0 / _GRAV) * dens * sd_ep  # (ny, nx)

    dust_em = np.zeros((ny, nx), dtype=np.float64)

    for lu_i, n_cat in zip(lu_indices, emap_indices):
        ladut_pct = 100.0 * lu[lu_i]  # [%] (LUS_DEFN.F L98)
        elus = ladut_pct * vegfree  # [%] (DUST_EMIS.F L1041)
        active = can_dust & (elus > 0.0)
        if not np.any(active):
            continue

        lam_b = _LAMBDAB[n_cat]
        hb_lam_b = _HB_LAMBDAB[n_cat]
        lam = lam_b + lambdav
        if brown_veg:
            assert lambdapv is not None and lambdanpv is not None
            vegheight = (hb_lam_b + hv[n_cat] * lambdapv + hnpv[n_cat] * lambdanpv) / (
                lam_b + lambdapv + lambdanpv
            )
        else:
            vegheight = (hb_lam_b + hv[n_cat] * lambdav) / lam

        z0 = np.where(
            lam <= 0.2,
            0.96 * (lam**1.07) * vegheight,
            0.083 * (lam ** (-0.46)) * vegheight,
        )
        ustr = _KARMAN * w10 / np.log(10.0 / z0)

        fruf2 = (
            (1.0 - _SIGV_MV * lambdav)
            * (1.0 + _BETAV_MV * lambdav)
            * (1.0 - _SIGB_MB * lam_b / vegfree)
            * (1.0 + _BETAB_MB * lam_b / vegfree)
        )
        fruf = np.where(fruf2 > 1.0, np.sqrt(np.maximum(fruf2, 0.0)), 10.0)

        kvh = flxfac1 * (0.24 + flxfac2 * ustr)

        # Shao & Lu (2000) u*t + White (1979) horizontal saltation flux (L1377-1394)
        utstar = _UTSTAR_DRY[None, None, :] * (fmoit * fruf)[:, :, None]  # (ny, nx, 4)
        ustr3 = ustr[:, :, None]
        eroding = ustr3 > utstar
        utem = np.where(eroding, (ustr3 + utstar) * (ustr3 * ustr3 - utstar * utstar), 0.0)
        hflux = cfac_dens_ep * np.sum(utem * soiltxt_4, axis=-1)  # [g m^-1 s^-1]

        vflux = hflux * kvh  # [g m^-2 s^-1]
        qam = vflux * rlay1hgt * (elus * 0.01)  # [g m^-3 s^-1]
        dust_em += np.where(active, qam, 0.0)

    # Modal split [g m^-3 s^-1] -> mass [ug m^-3 s^-1], number [# m^-3 s^-1], srf [m^2 m^-3 s^-1]
    edust_j_g = _FRACMJ * dust_em
    edust_k_g = _FRACMK * dust_em

    # 3rd-moment tendencies [m^3 m^-3 s^-1] matching DUST_EMIS.F L1152-1162
    m3j = edust_j_g * _F6PI / (_GPKG * _DUST_DENS_J)
    m3k = edust_k_g * _F6PI / (_GPKG * _DUST_DENS_K)

    return WbDustEmis(
        dust_em_g_m3_s=dust_em,
        edust_j_ug_m3_s=edust_j_g * 1.0e6,
        edust_k_ug_m3_s=edust_k_g * 1.0e6,
        num_j_m3_s=m3j * _FACTNUMJ,
        num_k_m3_s=m3k * _FACTNUMK,
        srf_j_m2_m3_s=m3j * _FACTSRFJ,
        srf_k_m2_m3_s=m3k * _FACTSRFK,
    )


def add_wbdust_to_aero_emis(
    aero_emis: AeroState,
    dust: WbDustEmis,
    aero_table: AeroTable,
) -> AeroState:
    """Add layer-0 windblown dust emissions into a surface or multi-layer ``AeroState``.

    Applies the exact CMAQ v6.0 ``AERO_DATA.F`` ``dust_spc`` speciation table
    (all 22 active ``cb6r5_ae7_aq`` ``WBDUST`` species: 17 accumulation-mode +
    5 coarse-mode, with ``ScaleFac = 1.0`` matching ``CTM_LOG_000``) and
    computes injected modal number and surface-area tendencies using CMAQ's
    runtime ``DESID_SIZE_DIST`` (``desid_module.F:778-793``,
    ``AERO_EMIS.F:233-247,495-562``, ``AERO_DATA.F:440-441`` ``FINE_WBDUST`` /
    ``COARSE_WBDUST``):

        ``m3_mode [m^3 m^-3 s^-1] = sum_v (ed_ug_v * 1e-9 * (6/pi) / density_v)``
        ``num_mode [# m^-3 s^-1] = m3_mode * FACNUM``
        ``srf_mode [m^2 m^-3 s^-1] = m3_mode * FACSRF``

    summing over active non-tracer aerosol species in each mode.

    Args:
        aero_emis: Existing aerosol emission tendencies, either surface-only
            (``mass: (ny, nx, n_aerospc, 3)``, ``num/srf: (ny, nx, 3)``) or
            multi-layer (``mass: (desid_lays, ny, nx, n_aerospc, 3)``,
            ``num/srf: (desid_lays, ny, nx, 3)``) in
            ``[ug m^-3 s^-1, # m^-3 s^-1, m^2 m^-3 s^-1]``.
        dust: Output of :func:`compute_wbdust_emis` with shape ``(ny, nx)``.
        aero_table: Mechanism :class:`AeroTable`.

    Returns:
        Updated :class:`AeroState` with windblown dust added to layer 0.
    """
    mass = jnp.asarray(aero_emis.mass, dtype=jnp.float64)
    num = jnp.asarray(aero_emis.num, dtype=jnp.float64)
    srf = jnp.asarray(aero_emis.srf, dtype=jnp.float64)
    is_3d = mass.ndim == 5

    name_to_idx = aero_table.species_index
    present = np.asarray(aero_table.mode_present, dtype=bool)
    dens = np.asarray(aero_table.density, dtype=np.float64)
    is_tracer = np.asarray(aero_table.is_tracer, dtype=bool)
    ed_j = jnp.asarray(dust.edust_j_ug_m3_s, dtype=jnp.float64)
    ed_k = jnp.asarray(dust.edust_k_ug_m3_s, dtype=jnp.float64)

    # DESID_SIZE_DIST (AERO_EMIS.F:495-528): species-weighted 3rd-moment volume
    # factor per unit modal dust mass [m^3 / ug] = sum_v (fac_v * 1e-9 * (6/pi) / rho_v)
    m3_per_ug_j = 0.0
    m3_per_ug_k = 0.0
    f6dpi_ug_to_kg = 1.0e-9 * _F6PI

    for spc_name, fac_j, fac_k in WBDUST_SPECIES_SPEC:
        candidates = _WBDUST_SPECIES_ALIASES.get(spc_name, (spc_name,))
        s_idx = next((name_to_idx[c] for c in candidates if c in name_to_idx), None)
        if s_idx is None:
            continue
        if fac_j > 0.0 and present[s_idx, 1]:
            if is_3d:
                mass = mass.at[0, :, :, s_idx, 1].add(ed_j * fac_j)
            else:
                mass = mass.at[:, :, s_idx, 1].add(ed_j * fac_j)
            if not is_tracer[s_idx]:
                m3_per_ug_j += fac_j * f6dpi_ug_to_kg / float(dens[s_idx])
        if fac_k > 0.0 and present[s_idx, 2]:
            if is_3d:
                mass = mass.at[0, :, :, s_idx, 2].add(ed_k * fac_k)
            else:
                mass = mass.at[:, :, s_idx, 2].add(ed_k * fac_k)
            if not is_tracer[s_idx]:
                m3_per_ug_k += fac_k * f6dpi_ug_to_kg / float(dens[s_idx])

    m3j = ed_j * m3_per_ug_j  # (ny, nx) [m^3 m^-3 s^-1]
    m3k = ed_k * m3_per_ug_k  # (ny, nx) [m^3 m^-3 s^-1]
    nj = m3j * _DESID_FACTNUMJ  # (ny, nx) [# m^-3 s^-1]
    nk = m3k * _DESID_FACTNUMK  # (ny, nx) [# m^-3 s^-1]
    sj = m3j * _DESID_FACTSRFJ  # (ny, nx) [m^2 m^-3 s^-1]
    sk = m3k * _DESID_FACTSRFK  # (ny, nx) [m^2 m^-3 s^-1]
    if is_3d:
        num = num.at[0, :, :, 1].add(nj).at[0, :, :, 2].add(nk)
        srf = srf.at[0, :, :, 1].add(sj).at[0, :, :, 2].add(sk)
    else:
        num = num.at[:, :, 1].add(nj).at[:, :, 2].add(nk)
        srf = srf.at[:, :, 1].add(sj).at[:, :, 2].add(sk)

    return AeroState(mass=mass, num=num, srf=srf)
