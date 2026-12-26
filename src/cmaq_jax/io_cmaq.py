"""Offline CPU preprocessor and hourly streaming loader for CMAQ-JAX.

Decouples GPU simulation (e.g., Google Colab A100) from CMAQ IOAPI NetCDF files:
1. On CPU (local Mac or free CPU runtime), reads raw CMAQ NetCDF files
   (``GRIDCRO2D``, ``GRIDDOT2D``, ``METCRO3D``, ``METDOT3D``, ``METCRO2D``,
   ``METBDY3D``, ``ICON``, ``BCON``, ``OCEAN``, and gridded ``EMIS``), converts
   units, unpacks IOAPI ``PERIM`` boundaries, crops Arakawa-C staggered winds,
   runs ``eddyx`` (``kz``, ``hol``, ``lcbl``, ``convct``), packs sparse
   emissions, and writes a compact ``float32`` hourly ``.npz`` bundle (~1-2 GB
   for 48h ``12SE1``).
2. On GPU, ``HourlyBundleLoader`` streams 1 hour of ``Met3D`` at a time (with
   optional background-thread prefetching) and casts to ``float64`` JAX arrays.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence
import warnings

import jax.numpy as jnp
import numpy as np

from .aero_data import AeroState, AeroTable, CONMIN, F6PI, N_MODE, PI
from .aero_depv import compute_aero_depv
from .beis4 import (
    BEIS4_BVOC_TYPES,
    BeisMet2D,
    Beis4Table,
    DEFAULT_GSPRO_BIOGENICS_PATH,
    HR2SEC,
    MXRHRS,
    SoilNoState,
    beis4_speciated_emissions,
    epoch_sec_to_ioapi,
    hrno_step,
    init_soil_no_state,
    ioapi_to_epoch_sec,
    load_beis4_table,
    soil_wsat_from_sltyp,
)
from .cldproc import CloudMet3D
from .driver_3d import Grid3D, Met3D, PhotMet3D, PhotOmiMaps, StageAeroDepMet2D, State3D
from .eddyx import compute_vdiff_met_from_mcip
from .hadv import HadvBcon
from .ltng import (
    DEFAULT_MOLSNCG,
    DEFAULT_MOLSNIC,
    compute_ltng_no,
    select_seasonal_iccg,
)
from .mechanisms import get_mechanism_spec
from .m3dry import (
    DEFAULT_GC_NML_PATH,
    DEFAULT_NR_NML_PATH,
    M3DryTable,
    compute_mcip_surface_rh_and_resistances,
    load_m3dry_table,
    m3dry_compute_surrogate_vd,
    map_surrogate_vd_to_species,
    parse_nr_species_names,
    soil_wfc_from_sltyp,
)
from .mgemis import CMAQ_MIN_OCEAN_FRAC, compute_mgemis_dms
from .phot import solar_geometry
from .phot_data import (
    DEFAULT_OMI_PATH,
    OMITable,
    build_daily_omi_maps,
    collapse_lufrac_to_albedo_ref,
    interp_omi_o3_column,
    load_omi_table,
    load_optics_data,
)
from .pt3d import compute_pt3d_lfrac_batch, map_stacks_to_grid
from .pvo3 import pvo3_season_factor
from .ssemis import add_seaspray_to_aero_emis, compute_ssemis
from .wbdust import add_wbdust_to_aero_emis, compute_wbdust_emis, interp_veg_dat
from .stage import (
    BELD4_E2C_NAMES,
    DEFAULT_STAGE_NML_PATH,
    N_STAGE_LU,
    AbfluxState,
    StageBidiMet2D,
    StageGasMet2D,
    StageTable,
    init_nh3_bidi_epic_np,
    load_stage_table,
    map_met_lufrac_to_stage,
    map_stage_hcho_bidi_to_species,
    map_stage_surrogate_vd_to_species,
    soil_hydrology_from_sltyp,
    stage_compute_aero_depv_e20,
    stage_compute_surrogate_vd,
    stage_compute_surrogate_vd_and_hcho_bidi,
)
from ._cmaq_data import resolve_cmaq_file
from .state import AeroBcon

DEFAULT_DESID_NML_PATH = resolve_cmaq_file(
    "MECHS/cb6r5_ae7_aq/CMAQ_Chem_Control_cb6r5_ae7_aq.nml"
)

# CMAQ AERO_DATA.F L432-447 DESID_AERO_REF size-distribution parameters
_DESID_AERO_REF: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = {
    "FINE": ((0.1, 0.9, 0.0), (0.06e-6, 0.28e-6, 6.0e-6), (1.7, 1.7, 2.2)),
    "ACC": ((0.0, 1.0, 0.0), (0.06e-6, 0.28e-6, 6.0e-6), (1.7, 1.7, 2.2)),
    "COARSE": ((0.0, 0.0, 1.0), (0.06e-6, 0.28e-6, 6.0e-6), (1.7, 1.7, 2.2)),
    "UNITY": ((1.0, 1.0, 1.0), (0.06e-6, 0.28e-6, 6.0e-6), (1.7, 1.7, 2.2)),
}

# Exact CMAQ v6.0 const_mod.f90 constants
MWAIR_G_MOL: float = 28.9628
MWWAT_G_MOL: float = 18.0153
PA_PER_ATM: float = 101325.0
DPI_CMAQ: float = 3.14159265358979324  # const_mod.f90 DPI
PI180_CMAQ: float = DPI_CMAQ / 180.0  # const_mod.f90 PI180 [rad deg^-1]
REARTH_M: float = 6370000.0  # const_mod.f90 REARTH (MM5/WRF sphere) [m]
DG2M: float = REARTH_M * PI180_CMAQ  # const_mod.f90 DG2M [m deg^-1]
LATGRD3: int = 1  # IOAPI PARMS3.EXT Lat-Lon grid type

# Gas species tracked by per-source emission diagnostics (`emis_source_diagnostics`).
DIAG_EMIS_SPECIES: tuple[str, ...] = ("NO", "NO2", "HONO", "SO2", "ISOP", "FORM", "DMS")


def _unique_source_names(prefix: str, labels: Sequence[str]) -> list[str]:
    """Build deterministic unique source names ``<prefix>:<LABEL>``."""
    counts: dict[str, int] = {}
    names: list[str] = []
    for lbl in labels:
        key = f"{prefix}:{str(lbl).upper()}"
        counts[key] = counts.get(key, 0) + 1
        names.append(key if counts[key] == 1 else f"{key}_{counts[key]}")
    return names


def load_emis_source_diagnostics(path_or_bundle_dir: str | Path) -> dict[str, object]:
    """Load per-source emission diagnostics written by ``emis_source_diagnostics=True``."""
    p = Path(path_or_bundle_dir)
    diag_path = p / "emis_source_diagnostics.npz" if p.is_dir() else p
    with np.load(diag_path) as data:
        return {
            "species_names": tuple(str(x) for x in data["species_names"].tolist()),
            "source_names": tuple(str(x) for x in data["source_names"].tolist()),
            "hour_jdate": np.asarray(data["hour_jdate"], dtype=np.int32),
            "hour_jtime": np.asarray(data["hour_jtime"], dtype=np.int32),
            "domain_totals_mol_s": np.asarray(data["domain_totals_mol_s"], dtype=np.float64),
            "layer_profiles_mol_s": np.asarray(data["layer_profiles_mol_s"], dtype=np.float64),
            "total_applied_domain_totals_mol_s": np.asarray(
                data["total_applied_domain_totals_mol_s"], dtype=np.float64
            ),
            "total_applied_layer_profiles_mol_s": np.asarray(
                data["total_applied_layer_profiles_mol_s"], dtype=np.float64
            ),
            "seaspray_mass_g_s": np.asarray(data["seaspray_mass_g_s"], dtype=np.float64),
        }


def compute_latlon_dx1_dx2(
    xcell_deg: float,
    ycell_deg: float,
    yorig_deg: float,
    ny: int,
    *,
    lat_deg: np.ndarray | None = None,
    mode: str = "row_varying",
) -> tuple[np.ndarray | float, float]:
    """Compute physical horizontal grid spacings ``(dx1, dx2)`` ``[m]`` for ``LATGRD3`` (``GDTYP == 1``).

    Uses CMAQ v6.0 ``const_mod.f90`` spherical Earth constants (``REARTH = 6370000 m``,
    ``DG2M = REARTH * PI / 180``):
      - ``dx2 = DG2M * ycell_deg`` (scalar ``[m]``).
      - ``mode="row_varying"`` (default): zonal spacing ``dx1(y) = DG2M * xcell_deg * cos(PI180 * lat(y))``
        with shape ``(ny,)`` ``[m]``, where cell-center latitudes are taken from
        ``lat_deg[:, 0]`` (if 2D) / ``lat_deg`` (if 1D) or ``yorig_deg + (j + 0.5) * ycell_deg``.
      - ``mode="cmaq_midpoint"``: untouched CMAQ v6.0 Fortran scalar midpoint formula
        ``dx1 = DG2M * xcell_deg * cos(PI180 * (yorig_deg + ycell_deg * (ny // 2)))`` ``[m]``.

    Args:
        xcell_deg: Zonal cell width ``XCELL`` ``[deg]`` (``> 0``).
        ycell_deg: Meridional cell width ``YCELL`` ``[deg]`` (``> 0``).
        yorig_deg: Southern grid origin ``YORIG`` ``[deg N]``.
        ny: Number of grid rows ``NROWS`` (``>= 1``).
        lat_deg: Optional cell-center latitude array ``(ny,)`` or ``(ny, nx)`` ``[deg N]``.
        mode: ``"row_varying"`` (returns 1D ``(ny,)`` ``dx1``) or ``"cmaq_midpoint"``
            (returns scalar ``dx1`` matching untouched CMAQ ``x_ppm.F`` / ``y_ppm.F``).

    Returns:
        Tuple ``(dx1, dx2)`` in ``[m]`` where ``dx2`` is a ``float`` and ``dx1`` is
        ``np.ndarray`` of shape ``(ny,)`` (``"row_varying"``) or ``float`` (``"cmaq_midpoint"``).
    """
    if xcell_deg <= 0.0 or ycell_deg <= 0.0:
        raise ValueError(f"xcell_deg and ycell_deg must be > 0, got {xcell_deg}, {ycell_deg}")
    if ny < 1:
        raise ValueError(f"ny must be >= 1, got {ny}")

    dx2 = float(DG2M * float(ycell_deg))
    if mode == "cmaq_midpoint":
        lat_mid = float(yorig_deg) + float(ycell_deg) * float(ny // 2)
        cos_mid = float(np.cos(PI180_CMAQ * lat_mid))
        if cos_mid <= 0.0:
            raise ValueError(f"Invalid LATGRD3 midpoint latitude {lat_mid} deg (cos <= 0)")
        return float(DG2M * float(xcell_deg) * cos_mid), dx2
    if mode != "row_varying":
        raise ValueError(f"Unsupported mode={mode!r}; expected 'row_varying' or 'cmaq_midpoint'")

    if lat_deg is not None:
        lat_arr = np.asarray(lat_deg, dtype=np.float64)
        if lat_arr.ndim == 2:
            lat_rows = lat_arr[:, 0]
        elif lat_arr.ndim == 1:
            lat_rows = lat_arr
        else:
            raise ValueError(f"lat_deg must be 1D (ny,) or 2D (ny, nx), got {lat_arr.shape}")
        if lat_rows.shape != (ny,):
            raise ValueError(f"lat_deg row count {lat_rows.shape[0]} != ny ({ny})")
    else:
        lat_rows = float(yorig_deg) + (np.arange(ny, dtype=np.float64) + 0.5) * float(ycell_deg)

    cos_rows = np.cos(PI180_CMAQ * lat_rows)
    if np.any(cos_rows <= 0.0):
        raise ValueError(
            f"LATGRD3 cell-center latitudes must lie strictly inside (-90, 90) deg, "
            f"got [{float(np.min(lat_rows))}, {float(np.max(lat_rows))}]"
        )
    dx1_rows = np.asarray(DG2M * float(xcell_deg) * cos_rows, dtype=np.float64)
    return dx1_rows, dx2


def _cell_area_m2(dx1: float | np.ndarray, dx2: float | np.ndarray) -> float | np.ndarray:
    """Return horizontal cell area ``dx1 * dx2 [m^2]`` as scalar ``float`` or ``(ny, 1)``."""
    dx1_arr = np.asarray(dx1, dtype=np.float64)
    dx2_f = float(np.asarray(dx2, dtype=np.float64).item())
    if dx1_arr.ndim == 0:
        return float(dx1_arr.item()) * dx2_f
    if dx1_arr.ndim == 1:
        return (dx1_arr * dx2_f)[:, None]
    raise ValueError(f"dx1 must be scalar () or 1D (ny,), got shape {dx1_arr.shape}")


def _area_grid_3d(
    dx1: float | np.ndarray,
    dx2: float | np.ndarray,
    msfx2: np.ndarray | None,
) -> float | np.ndarray:
    """Return physical cell area ``dx1 * dx2 / msfx2 [m^2]`` broadcastable to ``(n_lays, ny, nx)``."""
    cell_area = _cell_area_m2(dx1, dx2)
    area_3d = cell_area[None, :, :] if isinstance(cell_area, np.ndarray) else cell_area
    if msfx2 is not None:
        return area_3d / np.asarray(msfx2, dtype=np.float64)[None, :, :]
    return area_3d


def convert_mcip_units(
    pres_pa: np.ndarray,
    qv_kgkg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert MCIP pressure ``[Pa]`` and water vapor ``[kg kg^-1]`` to ``[atm]`` and ``[ppmV]``.

    Args:
        pres_pa: Air pressure, shape ``(...)`` ``[Pa]``.
        qv_kgkg: Water vapor mass mixing ratio, shape ``(...)`` ``[kg kg^-1]``.

    Returns:
        Tuple ``(pres_atm, h2o_ppmv)`` with matching shape ``(...)`` in ``[atm]``
        and ``[ppmV]`` (matching CMAQ ``rbdriver.F`` / ``hrdriver.F`` ``MAOMV``).
    """
    pres_atm = np.asarray(pres_pa, dtype=np.float64) / PA_PER_ATM
    h2o_ppmv = np.asarray(qv_kgkg, dtype=np.float64) * (MWAIR_G_MOL / MWWAT_G_MOL) * 1.0e6
    return pres_atm, h2o_ppmv


def crop_cstagger_winds(
    uwindc: np.ndarray,
    vwindc: np.ndarray,
    ny: int,
    nx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop MCIP ``METDOT3D`` Arakawa-C winds ``(nz, ny+1, nx+1)`` to active faces.

    Args:
        uwindc: C-staggered x-wind on dot-padded array, shape ``(nz, ny + 1, nx + 1)``
            ``[m s^-1]`` (last row is unused padding).
        vwindc: C-staggered y-wind on dot-padded array, shape ``(nz, ny + 1, nx + 1)``
            ``[m s^-1]`` (last column is unused padding).
        ny: Number of interior rows.
        nx: Number of interior columns.

    Returns:
        ``(u, v)`` with shapes ``(nz, ny, nx + 1)`` and ``(nz, ny + 1, nx)`` ``[m s^-1]``.
    """
    u_arr = np.asarray(uwindc, dtype=np.float64)
    v_arr = np.asarray(vwindc, dtype=np.float64)
    if u_arr.shape[1] < ny or u_arr.shape[2] < nx + 1:
        raise ValueError(f"uwindc shape {u_arr.shape} too small for (ny={ny}, nx={nx})")
    if v_arr.shape[1] < ny + 1 or v_arr.shape[2] < nx:
        raise ValueError(f"vwindc shape {v_arr.shape} too small for (ny={ny}, nx={nx})")
    return u_arr[:, :ny, : nx + 1], v_arr[:, : ny + 1, :nx]


def interp_bstagger_to_cstagger_winds(
    uwind: np.ndarray,
    vwind: np.ndarray,
    ny: int,
    nx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate B-stagger dot-point winds ``(nz, ny+1, nx+1)`` to Arakawa-C faces.

    Averages adjacent dot points along y for x-faces and along x for y-faces.

    Args:
        uwind: B-staggered dot-point x-wind, shape ``(nz, ny + 1, nx + 1)`` ``[m s^-1]``.
        vwind: B-staggered dot-point y-wind, shape ``(nz, ny + 1, nx + 1)`` ``[m s^-1]``.
        ny: Number of interior rows.
        nx: Number of interior columns.

    Returns:
        ``(u, v)`` on Arakawa-C faces with shapes ``(nz, ny, nx + 1)`` and
        ``(nz, ny + 1, nx)`` ``[m s^-1]``.
    """
    u_arr = np.asarray(uwind, dtype=np.float64)
    v_arr = np.asarray(vwind, dtype=np.float64)
    if u_arr.shape[1] < ny + 1 or u_arr.shape[2] < nx + 1:
        raise ValueError(f"uwind shape {u_arr.shape} too small for B-stagger (ny={ny}, nx={nx})")
    if v_arr.shape[1] < ny + 1 or v_arr.shape[2] < nx + 1:
        raise ValueError(f"vwind shape {v_arr.shape} too small for B-stagger (ny={ny}, nx={nx})")
    u_c = 0.5 * (u_arr[:, :ny, : nx + 1] + u_arr[:, 1 : ny + 1, : nx + 1])
    v_c = 0.5 * (v_arr[:, : ny + 1, :nx] + v_arr[:, : ny + 1, 1 : nx + 1])
    return u_c, v_c


def unpack_ioapi_bcon_perim(
    perim_arr: np.ndarray,
    ny: int,
    nx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack IOAPI 1D ``PERIM`` boundary array into ``(south, east, north, west)``.

    Matches CMAQ v6.0 ``rdbcon.F`` (L245-273), ``hcontvel.F`` (L310-333),
    ``y_ppm.F`` (``SFX=0``, ``NFX=NCOLS+NROWS+3``), and ``x_ppm.F``
    (``EFX=NCOLS+1``, ``WFX=2*NCOLS+NROWS+4``), with 0-based indices:
      - South (``ROW=0, COL=1..nx``, W->E): ``0 .. nx - 1`` (SE corner at ``nx``)
      - East  (``COL=nx+1, ROW=1..ny``, S->N): ``nx + 1 .. nx + ny`` (NE corner at ``nx + ny + 1``)
      - North (``ROW=ny+1, COL=0..nx``, W->E): NW corner at ``nx + ny + 2``,
        interior North at ``nx + ny + 3 .. 2*nx + ny + 2``
      - West  (``COL=0, ROW=0..ny``, S->N): SW corner at ``2*nx + ny + 3``,
        interior West at ``2*nx + ny + 4 .. 2*nx + 2*ny + 3``

    Args:
        perim_arr: Array of shape ``(nz, 2*nx + 2*ny + 4)`` or
            ``(nz, 2*nx + 2*ny + 4, n_spc)``.
        ny: Number of interior rows.
        nx: Number of interior columns.

    Returns:
        Tuple ``(south, east, north, west)`` with the 4 corner cells stripped:
        - ``south``, ``north``: shape ``(nz, nx, ...)`` (ordered west-to-east)
        - ``east``, ``west``: shape ``(nz, ny, ...)`` (ordered south-to-north)
    """
    arr = np.asarray(perim_arr, dtype=np.float64)
    expected_perim = 2 * nx + 2 * ny + 4
    if arr.ndim not in (2, 3) or arr.shape[1] != expected_perim:
        raise ValueError(
            f"Expected perim_arr shape (nz, {expected_perim}[, n_spc]), got {arr.shape}"
        )
    s0, s1 = 0, nx
    e0, e1 = nx + 1, nx + 1 + ny
    n0, n1 = nx + ny + 3, 2 * nx + ny + 3
    w0, w1 = 2 * nx + ny + 4, 2 * nx + 2 * ny + 4
    return arr[:, s0:s1], arr[:, e0:e1], arr[:, n0:n1], arr[:, w0:w1]


def convert_emis_mol_s_to_ppmv_s(
    emis_mol_s: np.ndarray,
    rhoj_kg_m2: np.ndarray,
    dx1: float | np.ndarray,
    dx2: float,
    *,
    x3face: np.ndarray | None = None,
    ds: np.ndarray | None = None,
) -> np.ndarray:
    """Convert CMAQ gridded gas emissions ``[mol s^-1]`` to ``vdiff`` tendency ``[ppmV s^-1]``.

    Matches CMAQ v6.0 ``desid_module.F`` (L152-154 & L1296-1311):
    ``CELLVOL(L) = |dx3(L)| * dx1 * dx2``,
    ``CNVTC(L) = (MWAIR * 1e-3) / (CELLVOL(L) * DENSA_J(L))`` ``[mol^-1]``,
    ``VDEMIS_DIFF = CNVTC * 1e6 * emis_mol_s`` ``[ppmV s^-1]``.

    Args:
        emis_mol_s: Gridded molar emissions ``[mol s^-1]``, shape ``(ny, nx, n_spc)``
            (surface-only, layer 0) or ``(desid_lays, ny, nx, n_spc)``.
        rhoj_kg_m2: Air-density Jacobian ``DENSA_J``, shape ``(nz, ny, nx)`` or
            ``(ny, nx)`` (for surface-only) ``[kg m^-2]``.
        dx1: Conformal grid spacing in x ``[m]``.
        dx2: Conformal grid spacing in y ``[m]``.
        x3face: Vertical interface coordinates (``VGLVLS`` / ``X3FACE_GD``),
            shape ``(nz + 1,)`` ``[dimensionless]``. Exactly one of ``x3face`` or
            ``ds`` must be provided.
        ds: Positive vertical coordinate layer thicknesses ``|diff(x3face)|``,
            shape ``(nz,)`` (or scalar for surface-only) ``[dimensionless]``.

    Returns:
        Emission tendency ``[ppmV s^-1]`` with the same shape as ``emis_mol_s``.
    """
    if (x3face is None) == (ds is None):
        raise ValueError(
            "Provide exactly one of `x3face` or `ds` (|diff(x3face)|) to compute "
            "CMAQ DESID CELLVOL = |dx3| * dx1 * dx2."
        )
    if x3face is not None:
        ds_arr = np.abs(np.diff(np.asarray(x3face, dtype=np.float64)))
    else:
        ds_arr = np.asarray(ds, dtype=np.float64)
        if ds_arr.ndim == 0:
            ds_arr = ds_arr[None]
    if np.any(ds_arr <= 0.0) or not np.all(np.isfinite(ds_arr)):
        raise ValueError(f"Vertical layer thicknesses `ds` must be finite and > 0, got {ds_arr}")

    emis = np.asarray(emis_mol_s, dtype=np.float64)
    rhoj = np.asarray(rhoj_kg_m2, dtype=np.float64)
    cell_area = _cell_area_m2(dx1, dx2)

    if emis.ndim == 3:
        rhoj_ref = rhoj[0] if rhoj.ndim == 3 else rhoj
        n_air_mol = (rhoj_ref * ds_arr[0] * 1.0e3 / MWAIR_G_MOL) * cell_area
        return emis * 1.0e6 / n_air_mol[..., None]
    if emis.ndim == 4:
        n_lays = emis.shape[0]
        if ds_arr.shape[0] < n_lays:
            raise ValueError(
                f"ds length {ds_arr.shape[0]} smaller than emission layers {n_lays}"
            )
        rhoj_ref = rhoj[:n_lays]
        ds_ref = ds_arr[:n_lays, None, None]
        n_air_mol = (rhoj_ref * ds_ref * 1.0e3 / MWAIR_G_MOL) * cell_area
        return emis * 1.0e6 / n_air_mol[..., None]
    raise ValueError(f"emis_mol_s must be 3D or 4D, got shape {emis.shape}")


def pack_sparse_emis(
    emis_full: np.ndarray,
    *,
    tol: float = 0.0,
    dtype: np.dtype | type = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress emissions along the species axis by storing only active non-zero species.

    Args:
        emis_full: Dense emission array, shape ``(..., n_spc)`` ``[ppmV s^-1]``.
        tol: Threshold ``max(|emis|) > tol`` below which a species is omitted.
        dtype: Storage dtype for packed values (default ``np.float32``).

    Returns:
        Tuple ``(idx, vals)`` where ``idx: (n_active,) [int32]`` and
        ``vals: (..., n_active)`` cast to ``dtype``.
    """
    arr = np.asarray(emis_full)
    axes = tuple(range(arr.ndim - 1))
    active_mask = np.max(np.abs(arr), axis=axes) > tol
    idx = np.nonzero(active_mask)[0].astype(np.int32)
    vals = np.asarray(arr[..., idx], dtype=dtype)
    return idx, vals


def unpack_sparse_emis(
    idx: np.ndarray,
    vals: np.ndarray,
    n_spc: int,
    *,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Restore dense ``(..., n_spc)`` emissions from sparse ``(idx, vals)`` representation.

    Args:
        idx: Active species indices, shape ``(n_active,)`` ``[int32]``.
        vals: Packed emission values, shape ``(..., n_active)`` ``[ppmV s^-1]``.
        n_spc: Total number of mechanism species.
        dtype: Output dense array dtype (default ``np.float64``).

    Returns:
        Dense emission array of shape ``(..., n_spc)`` ``[ppmV s^-1]``.
    """
    out = np.zeros((*vals.shape[:-1], n_spc), dtype=dtype)
    if len(idx) > 0:
        out[..., idx] = np.asarray(vals, dtype=dtype)
    return out


_GRID_META_INT_KEYS: tuple[str, ...] = ("gdtyp", "vgtyp", "sdate", "stime", "tstep", "n_hours")
_GRID_META_FLOAT_KEYS: tuple[str, ...] = (
    "p_alp",
    "p_bet",
    "p_gam",
    "xcent",
    "ycent",
    "xorig",
    "yorig",
    "xcell",
    "ycell",
    "vgtop",
)
_GRID_META_STR_KEYS: tuple[str, ...] = ("gdnam", "mech_name", "phot_alb_scheme")
_GRID_META_INT_ARR_KEYS: tuple[str, ...] = ("hour_jdate", "hour_jtime")
_GRID_META_STR_ARR_KEYS: tuple[str, ...] = ("species_names", "nr_names", "aero_species_names")


def _extract_ioapi_grid_meta(
    ds_gcro,
    ds_m3d0,
    timestamps: Sequence[tuple[int, int]],
    n_steps: int,
) -> dict[str, object]:
    """Extract standard IOAPI CRS, vertical grid, and time metadata from NetCDF datasets.

    Reads horizontal projection attributes from ``GRIDCRO2D`` (falling back to
    ``METCRO3D``), vertical coordinate metadata from ``METCRO3D``, and canonical
    UTC start date/time and per-hour timestamps from ``timestamps[:n_steps]``.
    """
    meta: dict[str, object] = {}

    def _get_attr(name: str, primary, secondary=None):
        if primary is not None and hasattr(primary, name):
            return getattr(primary, name)
        if secondary is not None and hasattr(secondary, name):
            return getattr(secondary, name)
        return None

    for key, attr in (
        ("gdtyp", "GDTYP"),
        ("vgtyp", "VGTYP"),
    ):
        val = _get_attr(attr, ds_gcro if key == "gdtyp" else ds_m3d0, ds_m3d0 if key == "gdtyp" else ds_gcro)
        if val is not None:
            meta[key] = int(np.asarray(val).item())

    for key, attr in (
        ("p_alp", "P_ALP"),
        ("p_bet", "P_BET"),
        ("p_gam", "P_GAM"),
        ("xcent", "XCENT"),
        ("ycent", "YCENT"),
        ("xorig", "XORIG"),
        ("yorig", "YORIG"),
        ("xcell", "XCELL"),
        ("ycell", "YCELL"),
        ("vgtop", "VGTOP"),
    ):
        prim = ds_m3d0 if key == "vgtop" else ds_gcro
        sec = ds_gcro if key == "vgtop" else ds_m3d0
        val = _get_attr(attr, prim, sec)
        if val is not None:
            fval = float(np.asarray(val).item())
            if np.isfinite(fval):
                meta[key] = fval

    gdnam_raw = _get_attr("GDNAM", ds_gcro, ds_m3d0)
    if gdnam_raw is not None:
        if isinstance(gdnam_raw, bytes):
            gdnam_str = gdnam_raw.decode("utf-8", errors="ignore").strip()
        else:
            gdnam_str = str(gdnam_raw).strip()
        if gdnam_str:
            meta["gdnam"] = gdnam_str

    ts_slice = list(timestamps[:n_steps])
    if ts_slice and ts_slice[0][0] > 0:
        sdate = int(ts_slice[0][0])
        stime = int(ts_slice[0][1])
    else:
        sd_attr = _get_attr("SDATE", ds_m3d0, ds_gcro)
        st_attr = _get_attr("STIME", ds_m3d0, ds_gcro)
        sdate = int(np.asarray(sd_attr).item()) if sd_attr is not None else 0
        stime = int(np.asarray(st_attr).item()) if st_attr is not None else 0
    if sdate > 0:
        meta["sdate"] = sdate
        meta["stime"] = stime

    tstep_attr = _get_attr("TSTEP", ds_m3d0, ds_gcro)
    if tstep_attr is not None and int(np.asarray(tstep_attr).item()) > 0:
        meta["tstep"] = int(np.asarray(tstep_attr).item())
    elif len(ts_slice) >= 2 and ts_slice[0][0] > 0 and ts_slice[1][0] > 0:
        dt_sec = int(
            round(
                _ioapi_to_epoch_seconds(*ts_slice[1]) - _ioapi_to_epoch_seconds(*ts_slice[0])
            )
        )
        if dt_sec > 0:
            hh = dt_sec // 3600
            mm = (dt_sec % 3600) // 60
            ss = dt_sec % 60
            meta["tstep"] = hh * 10000 + mm * 100 + ss
    else:
        meta["tstep"] = 10000

    meta["n_hours"] = int(n_steps)
    if ts_slice and all(jd > 0 for jd, _ in ts_slice):
        meta["hour_jdate"] = np.asarray([int(jd) for jd, _ in ts_slice], dtype=np.int32)
        meta["hour_jtime"] = np.asarray([int(jt) for _, jt in ts_slice], dtype=np.int32)
    return meta


def save_grid_bundle(
    path: str | Path,
    grid: Grid3D,
    *,
    seawater: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    purb: np.ndarray | None = None,
    phot_alb_ref: np.ndarray | None = None,
    phot_alb_scheme: str | None = None,
    phot_omi_maps: Mapping[str, np.ndarray] | PhotOmiMaps | None = None,
    mech_name: str | None = None,
    crs_meta: Mapping[str, object] | None = None,
    species_names: Sequence[str] | None = None,
    nr_names: Sequence[str] | None = None,
    aero_species_names: Sequence[str] | None = None,
) -> Path:
    """Save static ``Grid3D``, optional 2D masks, and IOAPI CRS/time/species metadata to ``.npz``.

    Args:
        path: Output ``grid.npz`` path.
        grid: ``Grid3D`` with ``dx1``/``dx2`` ``[m]``, ``x3face: (nz+1,)`` ``[1]``,
            and optional ``msfd2: (ny+1, nx+1)`` ``[1]``.
        seawater: Optional ``(ny, nx)`` seawater fraction ``[0..1]``.
        lat: Optional ``(ny, nx)`` cell-center latitude ``[deg N]``.
        lon: Optional ``(ny, nx)`` cell-center longitude ``[deg E]``.
        purb: Optional ``(ny, nx)`` urban fraction ``[%]``.
        mech_name: Optional canonical mechanism name (e.g. ``"cb6r5_ae7_aq"``).
        crs_meta: Optional mapping of IOAPI CRS/grid/time metadata keys
            (``gdtyp``, ``p_alp``, ``p_bet``, ``p_gam``, ``xcent``, ``ycent``,
            ``xorig``, ``yorig``, ``xcell``, ``ycell``, ``vgtop``, ``vgtyp``,
            ``gdnam``, ``sdate``, ``stime``, ``tstep``, ``n_hours``,
            ``hour_jdate``, ``hour_jtime``).
        species_names: Optional ordered gas/het mechanism species names ``(n_spc,)``.
        nr_names: Optional ordered non-reactive species names ``(n_nr,)``.
        aero_species_names: Optional ordered bulk aerosol species names ``(n_aerospc,)``.

    Returns:
        Path to the written ``grid.npz`` file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "dx1": np.asarray(grid.dx1, dtype=np.float64),
        "dx2": np.asarray(grid.dx2, dtype=np.float64),
        "x3face": np.asarray(grid.x3face, dtype=np.float64),
    }
    if grid.msfd2 is not None:
        payload["msfd2"] = np.asarray(grid.msfd2, dtype=np.float32)
    if seawater is not None:
        payload["seawater"] = np.asarray(seawater, dtype=np.float32)
    if lat is not None:
        payload["lat"] = np.asarray(lat, dtype=np.float32)
    if lon is not None:
        payload["lon"] = np.asarray(lon, dtype=np.float32)
    purb_eff = purb if purb is not None else grid.purb
    if purb_eff is not None:
        payload["purb"] = np.asarray(purb_eff, dtype=np.float32)
    alb_ref_eff = phot_alb_ref if phot_alb_ref is not None else grid.phot_alb_ref
    if alb_ref_eff is not None:
        payload["phot_alb_ref"] = np.asarray(alb_ref_eff, dtype=np.float64)
    alb_scheme_eff = phot_alb_scheme if phot_alb_scheme is not None else grid.phot_alb_scheme
    if alb_scheme_eff is not None:
        payload["phot_alb_scheme"] = np.asarray(str(alb_scheme_eff))
    omi_eff = phot_omi_maps if phot_omi_maps is not None else grid.phot_omi_maps
    if omi_eff is not None:
        if isinstance(omi_eff, PhotOmiMaps):
            payload["phot_omi_jdates"] = np.asarray(omi_eff.jdates, dtype=np.int32)
            payload["phot_omi_t_prev"] = np.asarray(omi_eff.t_prev, dtype=np.float64)
            payload["phot_omi_t_next"] = np.asarray(omi_eff.t_next, dtype=np.float64)
            payload["phot_omi_prev_idx"] = np.asarray(omi_eff.prev_idx, dtype=np.int32)
            payload["phot_omi_next_idx"] = np.asarray(omi_eff.next_idx, dtype=np.int32)
            payload["phot_omi_maps"] = np.asarray(omi_eff.maps, dtype=np.float64)
            payload["phot_omi_weights"] = np.asarray(omi_eff.weights, dtype=np.float64)
            payload["phot_omi_polar"] = np.asarray(omi_eff.polar, dtype=np.float64)
            payload["phot_omi_meta"] = np.asarray(omi_eff.meta, dtype=np.float64)
        else:
            for k, v in omi_eff.items():
                payload[str(k)] = np.asarray(v)
    if mech_name is not None:
        payload["mech_name"] = np.asarray(str(mech_name))

    if crs_meta is not None:
        for k in _GRID_META_INT_KEYS:
            if k in crs_meta and crs_meta[k] is not None:
                payload[k] = np.asarray(int(crs_meta[k]), dtype=np.int32)
        for k in _GRID_META_FLOAT_KEYS:
            if k in crs_meta and crs_meta[k] is not None:
                payload[k] = np.asarray(float(crs_meta[k]), dtype=np.float64)
        if "gdnam" in crs_meta and crs_meta["gdnam"] is not None:
            gdnam_s = str(crs_meta["gdnam"]).strip()
            if gdnam_s:
                payload["gdnam"] = np.asarray(gdnam_s)
        for k in _GRID_META_INT_ARR_KEYS:
            if k in crs_meta and crs_meta[k] is not None:
                payload[k] = np.asarray(crs_meta[k], dtype=np.int32)

    if species_names is not None and len(species_names) > 0:
        payload["species_names"] = np.asarray([str(s) for s in species_names], dtype=str)
    if nr_names is not None and len(nr_names) > 0:
        payload["nr_names"] = np.asarray([str(s) for s in nr_names], dtype=str)
    if aero_species_names is not None and len(aero_species_names) > 0:
        payload["aero_species_names"] = np.asarray([str(s) for s in aero_species_names], dtype=str)

    np.savez(out_path, **payload)
    return out_path


def _unpack_grid_metadata_from_npz(data) -> dict[str, object]:
    """Extract optional IOAPI CRS/time/species metadata fields from an open ``grid.npz``."""
    meta: dict[str, object] = {}
    for k in _GRID_META_INT_KEYS:
        if k in data:
            meta[k] = int(np.asarray(data[k]).item())
    for k in _GRID_META_FLOAT_KEYS:
        if k in data:
            meta[k] = float(np.asarray(data[k]).item())
    for k in _GRID_META_STR_KEYS:
        if k in data:
            meta[k] = str(np.asarray(data[k]).item())
    for k in _GRID_META_INT_ARR_KEYS:
        if k in data:
            meta[k] = np.asarray(data[k], dtype=np.int32)
    for k in _GRID_META_STR_ARR_KEYS:
        if k in data:
            meta[k] = tuple(str(x) for x in np.asarray(data[k]).tolist())
    return meta


def load_grid_bundle(path: str | Path) -> tuple[Grid3D, dict[str, object]]:
    """Load ``Grid3D`` (in ``float64`` JAX arrays) and optional static/CRS metadata from ``.npz``."""
    with np.load(Path(path)) as data:
        msfd2 = jnp.asarray(data["msfd2"], dtype=jnp.float64) if "msfd2" in data else None
        purb = jnp.asarray(data["purb"], dtype=jnp.float64) if "purb" in data else None
        lat = jnp.asarray(data["lat"], dtype=jnp.float64) if "lat" in data else None
        lon = jnp.asarray(data["lon"], dtype=jnp.float64) if "lon" in data else None
        phot_alb_ref = (
            jnp.asarray(data["phot_alb_ref"], dtype=jnp.float64)
            if "phot_alb_ref" in data
            else None
        )
        phot_alb_scheme = (
            str(np.asarray(data["phot_alb_scheme"]).item())
            if "phot_alb_scheme" in data
            else None
        )
        phot_omi_maps = None
        if "phot_omi_jdates" in data and "phot_omi_maps" in data:
            phot_omi_maps = PhotOmiMaps(
                jdates=jnp.asarray(data["phot_omi_jdates"], dtype=jnp.int32),
                t_prev=jnp.asarray(data["phot_omi_t_prev"], dtype=jnp.float64),
                t_next=jnp.asarray(data["phot_omi_t_next"], dtype=jnp.float64),
                prev_idx=jnp.asarray(data["phot_omi_prev_idx"], dtype=jnp.int32),
                next_idx=jnp.asarray(data["phot_omi_next_idx"], dtype=jnp.int32),
                maps=jnp.asarray(data["phot_omi_maps"], dtype=jnp.float64),
                weights=jnp.asarray(data["phot_omi_weights"], dtype=jnp.float64),
                polar=jnp.asarray(data["phot_omi_polar"], dtype=jnp.float64),
                meta=jnp.asarray(data["phot_omi_meta"], dtype=jnp.float64),
            )
        grid = Grid3D(
            dx1=jnp.asarray(data["dx1"], dtype=jnp.float64),
            dx2=jnp.asarray(data["dx2"], dtype=jnp.float64),
            x3face=jnp.asarray(data["x3face"], dtype=jnp.float64),
            msfd2=msfd2,
            purb=purb,
            lat=lat,
            lon=lon,
            phot_alb_ref=phot_alb_ref,
            phot_omi_maps=phot_omi_maps,
            phot_alb_scheme=phot_alb_scheme,
        )
        extras: dict[str, object] = {
            k: np.asarray(data[k], dtype=np.float64)
            for k in ("seawater", "lat", "lon", "purb", "phot_alb_ref")
            if k in data
        }
        if "phot_omi_jdates" in data:
            extras["phot_omi_jdates"] = np.asarray(data["phot_omi_jdates"], dtype=np.int32)
        extras.update(_unpack_grid_metadata_from_npz(data))
    return grid, extras


def load_grid_metadata(path_or_bundle_dir: str | Path) -> dict[str, object]:
    """Read grid dimensions, CRS, time, and species metadata from ``grid.npz`` (NumPy-only).

    Accepts either a direct path to ``grid.npz`` or a bundle directory containing
    ``grid.npz``. Legacy bundles lacking CRS/time/species keys return gracefully
    with core grid fields only.
    """
    p = Path(path_or_bundle_dir)
    grid_path = p / "grid.npz" if p.is_dir() else p
    if not grid_path.is_file():
        raise FileNotFoundError(f"Grid bundle file not found: {grid_path}")
    with np.load(grid_path) as data:
        dx1_raw = np.asarray(data["dx1"], dtype=np.float64)
        dx1_val: float | np.ndarray = (
            float(dx1_raw.item()) if dx1_raw.ndim == 0 else dx1_raw
        )
        meta: dict[str, object] = {
            "dx1": dx1_val,
            "dx2": float(np.asarray(data["dx2"]).item()),
            "x3face": np.asarray(data["x3face"], dtype=np.float64),
        }
        for k in ("lat", "lon", "seawater", "purb", "phot_alb_ref"):
            if k in data:
                meta[k] = np.asarray(data[k], dtype=np.float64)
        if "phot_omi_jdates" in data:
            meta["phot_omi_jdates"] = np.asarray(data["phot_omi_jdates"], dtype=np.int32)
        meta.update(_unpack_grid_metadata_from_npz(data))
        if "xcell" not in meta:
            meta["xcell"] = (
                float(dx1_val[dx1_val.shape[0] // 2])
                if isinstance(dx1_val, np.ndarray)
                else dx1_val
            )
        if "ycell" not in meta:
            meta["ycell"] = meta["dx2"]
    return meta


def load_bundle_mech_name(bundle_dir: str | Path) -> str | None:
    """Read optional ``mech_name`` metadata from ``<bundle_dir>/grid.npz``."""
    grid_path = Path(bundle_dir) / "grid.npz"
    if not grid_path.is_file():
        return None
    with np.load(grid_path) as data:
        if "mech_name" in data:
            return str(data["mech_name"].item())
    return None


def _ioapi_tstep_to_seconds(tstep: int) -> int:
    t = int(tstep)
    if t <= 0:
        return 3600
    hh = t // 10000
    mm = (t // 100) % 100
    ss = t % 100
    sec = hh * 3600 + mm * 60 + ss
    return sec if sec > 0 else 3600


def resolve_bundle_hour_timestamp(
    grid_meta: Mapping[str, object],
    hour_idx: int,
) -> tuple[int, int] | None:
    """Resolve canonical IOAPI ``(YYYYDDD, HHMMSS)`` timestamp for ``hour_idx`` in a bundle.

    Uses ``hour_jdate`` / ``hour_jtime`` from ``grid.npz`` when available (extrapolating
    past the last entry by ``tstep`` seconds for an end-of-run ``restart_hour``), and falls
    back to ``sdate`` / ``stime`` / ``tstep``. Returns ``None`` if no valid date metadata
    is present.
    """
    idx = int(hour_idx)
    if idx < 0:
        return None
    tstep_sec = _ioapi_tstep_to_seconds(int(grid_meta.get("tstep", 10000)))
    hjdate = grid_meta.get("hour_jdate")
    hjtime = grid_meta.get("hour_jtime")
    if hjdate is not None and hjtime is not None:
        jd_arr = np.asarray(hjdate, dtype=np.int64).ravel()
        jt_arr = np.asarray(hjtime, dtype=np.int64).ravel()
        n = min(len(jd_arr), len(jt_arr))
        if n > 0:
            if idx < n and int(jd_arr[idx]) > 0:
                return _canonicalize_ioapi_timestamp(int(jd_arr[idx]), int(jt_arr[idx]))
            if int(jd_arr[n - 1]) > 0:
                base_sec = ioapi_to_epoch_sec(int(jd_arr[n - 1]), int(jt_arr[n - 1]))
                return epoch_sec_to_ioapi(base_sec + (idx - (n - 1)) * tstep_sec)
    sdate = int(grid_meta.get("sdate", 0) or 0)
    stime = int(grid_meta.get("stime", 0) or 0)
    if sdate > 0:
        base_sec = ioapi_to_epoch_sec(sdate, stime)
        return epoch_sec_to_ioapi(base_sec + idx * tstep_sec)
    return None


def save_init_state_bundle(
    path: str | Path,
    state: State3D,
    *,
    aero_state: AeroState | None = None,
    dtype: np.dtype | type = np.float32,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Save initial ``State3D`` (including optional ``aero``, ``nr_conc``, and optional metadata) to ``.npz``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "conc": np.asarray(state.conc, dtype=dtype),
        "ddep": np.asarray(state.ddep, dtype=dtype),
        "xy_first": np.asarray(state.xy_first, dtype=np.bool_),
    }
    aero_to_save = aero_state if aero_state is not None else state.aero
    if aero_to_save is not None:
        payload["aero_mass"] = np.asarray(aero_to_save.mass, dtype=dtype)
        payload["aero_num"] = np.asarray(aero_to_save.num, dtype=dtype)
        payload["aero_srf"] = np.asarray(aero_to_save.srf, dtype=dtype)
    if state.aero_ddep is not None:
        payload["aero_ddep_mass"] = np.asarray(state.aero_ddep.mass, dtype=dtype)
        payload["aero_ddep_num"] = np.asarray(state.aero_ddep.num, dtype=dtype)
        payload["aero_ddep_srf"] = np.asarray(state.aero_ddep.srf, dtype=dtype)
    if state.nr_conc is not None:
        payload["nr_conc"] = np.asarray(state.nr_conc, dtype=dtype)
    if state.nr_ddep is not None:
        payload["nr_ddep"] = np.asarray(state.nr_ddep, dtype=dtype)
    if state.wdep is not None:
        payload["wdep"] = np.asarray(state.wdep, dtype=dtype)
    if state.nr_wdep is not None:
        payload["nr_wdep"] = np.asarray(state.nr_wdep, dtype=dtype)
    if state.aero_wdep is not None:
        payload["aero_wdep_mass"] = np.asarray(state.aero_wdep.mass, dtype=dtype)
        payload["aero_wdep_num"] = np.asarray(state.aero_wdep.num, dtype=dtype)
        payload["aero_wdep_srf"] = np.asarray(state.aero_wdep.srf, dtype=dtype)
    if state.hp_wdep is not None:
        payload["hp_wdep"] = np.asarray(state.hp_wdep, dtype=dtype)
    if state.abflux_state is not None:
        payload["abflux_gamma1"] = np.asarray(state.abflux_state.gamma1, dtype=dtype)
        payload["abflux_gamma2"] = np.asarray(state.abflux_state.gamma2, dtype=dtype)
        payload["abflux_nh3_bidi_emis"] = np.asarray(state.abflux_state.nh3_bidi_emis, dtype=dtype)
        payload["abflux_nh3_bidi_emis_ag"] = np.asarray(
            state.abflux_state.nh3_bidi_emis_ag, dtype=dtype
        )
        payload["abflux_nh3_bidi_emis_bio"] = np.asarray(
            state.abflux_state.nh3_bidi_emis_bio, dtype=dtype
        )
    if metadata is not None:
        payload["_meta_json"] = np.asarray(json.dumps(dict(metadata), sort_keys=True))
    np.savez(out_path, **payload)
    return out_path


def load_init_state_metadata(path: str | Path) -> dict[str, object]:
    """Load optional JSON metadata stored in an initial/restart state ``.npz`` bundle."""
    with np.load(path) as data:
        if "_meta_json" not in data:
            return {}
        raw = data["_meta_json"].item()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        parsed = json.loads(str(raw))
        return dict(parsed) if isinstance(parsed, dict) else {}


def load_init_state_bundle(path: str | Path) -> tuple[State3D, AeroState | None]:
    """Load initial ``State3D`` (with embedded ``aero``/``nr_conc`` if present) in ``float64``."""
    with np.load(Path(path)) as data:
        conc = jnp.asarray(data["conc"], dtype=jnp.float64)
        _, ny, nx, _ = conc.shape
        aero_state = None
        aero_ddep = None
        aero_wdep = None
        if "aero_mass" in data:
            aero_state = AeroState(
                mass=jnp.asarray(data["aero_mass"], dtype=jnp.float64),
                num=jnp.asarray(data["aero_num"], dtype=jnp.float64),
                srf=jnp.asarray(data["aero_srf"], dtype=jnp.float64),
            )
            if "aero_ddep_mass" in data:
                aero_ddep = AeroState(
                    mass=jnp.asarray(data["aero_ddep_mass"], dtype=jnp.float64),
                    num=jnp.asarray(data["aero_ddep_num"], dtype=jnp.float64),
                    srf=jnp.asarray(data["aero_ddep_srf"], dtype=jnp.float64),
                )
            else:
                n_aerospc = aero_state.mass.shape[3]
                aero_ddep = AeroState(
                    mass=jnp.zeros((ny, nx, n_aerospc, N_MODE), dtype=jnp.float64),
                    num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                    srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                )
            if "aero_wdep_mass" in data:
                aero_wdep = AeroState(
                    mass=jnp.asarray(data["aero_wdep_mass"], dtype=jnp.float64),
                    num=jnp.asarray(data["aero_wdep_num"], dtype=jnp.float64),
                    srf=jnp.asarray(data["aero_wdep_srf"], dtype=jnp.float64),
                )
        nr_conc = jnp.asarray(data["nr_conc"], dtype=jnp.float64) if "nr_conc" in data else None
        nr_ddep = None
        nr_wdep = None
        if nr_conc is not None:
            nr_ddep = (
                jnp.asarray(data["nr_ddep"], dtype=jnp.float64)
                if "nr_ddep" in data
                else jnp.zeros((ny, nx, nr_conc.shape[3]), dtype=jnp.float64)
            )
            if "nr_wdep" in data:
                nr_wdep = jnp.asarray(data["nr_wdep"], dtype=jnp.float64)
        wdep = jnp.asarray(data["wdep"], dtype=jnp.float64) if "wdep" in data else None
        hp_wdep = jnp.asarray(data["hp_wdep"], dtype=jnp.float64) if "hp_wdep" in data else None
        abflux_state = None
        if "abflux_gamma1" in data and "abflux_gamma2" in data:
            g1 = jnp.asarray(data["abflux_gamma1"], dtype=jnp.float64)
            g2 = jnp.asarray(data["abflux_gamma2"], dtype=jnp.float64)
            abflux_state = AbfluxState(
                gamma1=g1,
                gamma2=g2,
                nh3_bidi_emis=(
                    jnp.asarray(data["abflux_nh3_bidi_emis"], dtype=jnp.float64)
                    if "abflux_nh3_bidi_emis" in data
                    else jnp.zeros_like(g1)
                ),
                nh3_bidi_emis_ag=(
                    jnp.asarray(data["abflux_nh3_bidi_emis_ag"], dtype=jnp.float64)
                    if "abflux_nh3_bidi_emis_ag" in data
                    else jnp.zeros_like(g1)
                ),
                nh3_bidi_emis_bio=(
                    jnp.asarray(data["abflux_nh3_bidi_emis_bio"], dtype=jnp.float64)
                    if "abflux_nh3_bidi_emis_bio" in data
                    else jnp.zeros_like(g1)
                ),
            )
        state = State3D(
            conc=conc,
            ddep=jnp.asarray(data["ddep"], dtype=jnp.float64),
            xy_first=jnp.asarray(data["xy_first"], dtype=jnp.bool_),
            aero=aero_state,
            nr_conc=nr_conc,
            aero_ddep=aero_ddep,
            nr_ddep=nr_ddep,
            wdep=wdep,
            nr_wdep=nr_wdep,
            aero_wdep=aero_wdep,
            hp_wdep=hp_wdep,
            abflux_state=abflux_state,
        )
    return state, aero_state


def load_media_conc(
    path: str | Path,
    *,
    ny: int,
    nx: int,
    target_ts: tuple[int, int] | None = None,
    t_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load STAGE NH3 bidirectional soil ``(gamma1, gamma2)`` from ``MEDIA_CONC`` or ``.npz``.

    Supports:
      - CMAQ-JAX ``restart_hour_*.npz`` / ``init_state.npz`` containing
        ``abflux_gamma1`` and ``abflux_gamma2``.
      - EPA CMAQ ``CCTM_MEDIA_CONC*.nc`` IOAPI NetCDF containing ``Gamma1`` and
        ``Gamma2`` (case-insensitive). When ``t_idx`` is omitted, matches
        ``target_ts`` against ``TFLAG`` if present and otherwise takes the final
        timestep (``-1``, end-of-day soil state from the preceding day).
    """
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p) as data:
            if "abflux_gamma1" not in data or "abflux_gamma2" not in data:
                raise KeyError(
                    f"Restart .npz {p} does not contain abflux_gamma1/abflux_gamma2."
                )
            g1 = np.asarray(data["abflux_gamma1"], dtype=np.float64)
            g2 = np.asarray(data["abflux_gamma2"], dtype=np.float64)
    else:
        import netCDF4

        with netCDF4.Dataset(p, "r") as ds:
            avail_ci = {k.upper(): k for k in ds.variables.keys()}
            k1 = avail_ci.get("GAMMA1")
            k2 = avail_ci.get("GAMMA2")
            if k1 is None or k2 is None:
                raise KeyError(
                    f"MEDIA_CONC NetCDF {p} must contain 'Gamma1' and 'Gamma2' "
                    f"(found: {sorted(ds.variables.keys())[:20]})."
                )
            n_t = int(ds.variables[k1].shape[0])
            if t_idx is not None:
                sel = int(t_idx)
                if sel < 0:
                    sel += n_t
                if sel < 0 or sel >= n_t:
                    raise IndexError(f"t_idx={t_idx} out of range for {p} (TSTEP={n_t}).")
            else:
                sel = n_t - 1
                if target_ts is not None and "TFLAG" in ds.variables:
                    canon_target = _canonicalize_ioapi_timestamp(int(target_ts[0]), int(target_ts[1]))
                    for ti in range(n_t):
                        ts_i = _read_ioapi_jdate_jtime(ds, ti)
                        if ts_i == canon_target:
                            sel = ti
                            break
            a1 = _read_nc_var(ds, k1, t_idx=sel)
            a2 = _read_nc_var(ds, k2, t_idx=sel)
            g1 = a1[0] if a1.ndim == 3 else a1
            g2 = a2[0] if a2.ndim == 3 else a2

    if g1.shape != (ny, nx) or g2.shape != (ny, nx):
        raise ValueError(
            f"MEDIA_CONC {p} grid shape mismatch: got gamma1={g1.shape}, gamma2={g2.shape}, "
            f"expected ({ny}, {nx})."
        )
    return np.asarray(g1, dtype=np.float64), np.asarray(g2, dtype=np.float64)


def load_cmaq_cgrid_state(
    path: str | Path,
    mech_species: Sequence[str],
    *,
    aero_table: AeroTable | None = None,
    nr_names: Sequence[str] | None = None,
    spatial_shape: tuple[int, int, int] | None = None,
    t_idx: int | None = None,
    target_ts: tuple[int, int] | None = None,
    media_conc_path: str | Path | None = None,
) -> tuple[State3D, dict[str, object]]:
    """Load an EPA CMAQ ``CCTM_CGRID`` or ``ICON`` IOAPI NetCDF into a float64 :class:`State3D`.

    Args:
        path: Path to a CMAQ ``CCTM_CGRID*.nc`` or ``ICON*.nc`` NetCDF file.
        mech_species: Ordered gas mechanism species names ``(n_spc,)``.
        aero_table: Optional :class:`AeroTable` for modal aerosol species
            (``mass``, ``NUMATKN/ACC/COR``, ``SRFATKN/ACC/COR``).
        nr_names: Optional ordered non-reactive species names ``(n_nr,)``.
        spatial_shape: Optional expected ``(nz, ny, nx)`` grid shape to validate.
        t_idx: Optional explicit timestep index (negative indices allowed). When
            ``None``, matches ``target_ts`` against ``TFLAG`` if present; otherwise
            uses ``0`` for single-step files and ``-1`` for multi-step files.
        target_ts: Optional target IOAPI ``(YYYYDDD, HHMMSS)`` timestamp used to
            select the matching timestep when ``t_idx`` is ``None``.
        media_conc_path: Optional path to ``CCTM_MEDIA_CONC*.nc`` or a CMAQ-JAX
            ``restart_hour_*.npz`` to populate ``State3D.abflux_state``.

    Returns:
        Tuple ``(state, meta)`` where ``meta`` records ``source_path``, ``t_idx``,
        ``grid_shape``, and (when present in ``TFLAG``/``SDATE``)
        ``restart_timestamp: [jdate, jtime]``.
    """
    import netCDF4

    p = Path(path)
    with netCDF4.Dataset(p, "r") as ds:
        # Infer (TSTEP, nz, ny, nx) from dimensions or first 4D species variable
        if all(d in ds.dimensions for d in ("TSTEP", "LAY", "ROW", "COL")):
            n_t = int(len(ds.dimensions["TSTEP"]))
            nz = int(len(ds.dimensions["LAY"]))
            ny = int(len(ds.dimensions["ROW"]))
            nx = int(len(ds.dimensions["COL"]))
        else:
            ref_var = next(
                (v for name, v in ds.variables.items() if name != "TFLAG" and v.ndim == 4),
                None,
            )
            if ref_var is None:
                raise ValueError(f"Could not determine 4D (TSTEP, LAY, ROW, COL) shape from {p}.")
            n_t, nz, ny, nx = (int(x) for x in ref_var.shape)

        if spatial_shape is not None and (nz, ny, nx) != tuple(int(x) for x in spatial_shape):
            raise ValueError(
                f"CGRID/ICON file {p} grid shape {(nz, ny, nx)} != expected {tuple(spatial_shape)}."
            )

        if t_idx is not None:
            sel = int(t_idx)
            if sel < 0:
                sel += n_t
            if sel < 0 or sel >= n_t:
                raise IndexError(f"t_idx={t_idx} out of range for {p} (TSTEP={n_t}).")
        else:
            sel = 0 if n_t == 1 else (n_t - 1)
            if target_ts is not None and "TFLAG" in ds.variables:
                canon_target = _canonicalize_ioapi_timestamp(int(target_ts[0]), int(target_ts[1]))
                for ti in range(n_t):
                    if _read_ioapi_jdate_jtime(ds, ti) == canon_target:
                        sel = ti
                        break

        ts_sel = _read_ioapi_jdate_jtime(ds, sel) if ("TFLAG" in ds.variables or hasattr(ds, "SDATE")) else (0, 0)

        conc0 = _stack_species_nc(ds, mech_species, t_idx=sel, spatial_shape=(nz, ny, nx))
        aero0 = (
            _read_aero_init_nc(ds, aero_table, t_idx=sel, spatial_shape=(nz, ny, nx))
            if aero_table is not None
            else None
        )
        nr_list = tuple(str(s).upper() for s in nr_names) if nr_names else ()
        nr0 = (
            _stack_species_nc(ds, nr_list, t_idx=sel, spatial_shape=(nz, ny, nx))
            if len(nr_list) > 0
            else None
        )

    abflux_state: AbfluxState | None = None
    if media_conc_path is not None:
        g1, g2 = load_media_conc(
            media_conc_path,
            ny=ny,
            nx=nx,
            target_ts=target_ts if target_ts is not None else (ts_sel if ts_sel[0] > 0 else None),
        )
        abflux_state = AbfluxState.from_gammas(
            jnp.asarray(g1, dtype=jnp.float64),
            jnp.asarray(g2, dtype=jnp.float64),
        )

    state = State3D.from_conc(
        jnp.asarray(conc0, dtype=jnp.float64),
        aero=aero0,
        nr_conc=jnp.asarray(nr0, dtype=jnp.float64) if nr0 is not None else None,
    )
    if abflux_state is not None:
        state = replace(state, abflux_state=abflux_state)

    meta: dict[str, object] = {
        "source_path": str(p),
        "t_idx": int(sel),
        "grid_shape": [int(nz), int(ny), int(nx)],
    }
    if ts_sel[0] > 0:
        meta["restart_timestamp"] = [int(ts_sel[0]), int(ts_sel[1])]
    return state, meta


def _pack_aero_payload(prefix: str, aero: AeroState, dtype: np.dtype | type) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_mass": np.asarray(aero.mass, dtype=dtype),
        f"{prefix}_num": np.asarray(aero.num, dtype=dtype),
        f"{prefix}_srf": np.asarray(aero.srf, dtype=dtype),
    }


def _unpack_aero_payload(data, prefix: str) -> AeroState | None:
    if f"{prefix}_mass" not in data:
        return None
    return AeroState(
        mass=jnp.asarray(data[f"{prefix}_mass"], dtype=jnp.float64),
        num=jnp.asarray(data[f"{prefix}_num"], dtype=jnp.float64),
        srf=jnp.asarray(data[f"{prefix}_srf"], dtype=jnp.float64),
    )


def _pack_hadv_bcon_payload(
    prefix: str, bcon: HadvBcon, dtype: np.dtype | type
) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_west": np.asarray(bcon.west, dtype=dtype),
        f"{prefix}_east": np.asarray(bcon.east, dtype=dtype),
        f"{prefix}_south": np.asarray(bcon.south, dtype=dtype),
        f"{prefix}_north": np.asarray(bcon.north, dtype=dtype),
        f"{prefix}_rhoj_west": np.asarray(bcon.rhoj_west, dtype=dtype),
        f"{prefix}_rhoj_east": np.asarray(bcon.rhoj_east, dtype=dtype),
        f"{prefix}_rhoj_south": np.asarray(bcon.rhoj_south, dtype=dtype),
        f"{prefix}_rhoj_north": np.asarray(bcon.rhoj_north, dtype=dtype),
    }


def _unpack_hadv_bcon_payload(data, prefix: str) -> HadvBcon | None:
    if f"{prefix}_west" not in data:
        return None
    return HadvBcon(
        west=jnp.asarray(data[f"{prefix}_west"], dtype=jnp.float64),
        east=jnp.asarray(data[f"{prefix}_east"], dtype=jnp.float64),
        south=jnp.asarray(data[f"{prefix}_south"], dtype=jnp.float64),
        north=jnp.asarray(data[f"{prefix}_north"], dtype=jnp.float64),
        rhoj_west=jnp.asarray(data[f"{prefix}_rhoj_west"], dtype=jnp.float64),
        rhoj_east=jnp.asarray(data[f"{prefix}_rhoj_east"], dtype=jnp.float64),
        rhoj_south=jnp.asarray(data[f"{prefix}_rhoj_south"], dtype=jnp.float64),
        rhoj_north=jnp.asarray(data[f"{prefix}_rhoj_north"], dtype=jnp.float64),
    )


def _pack_phot_met_payload(
    phot_met: PhotMet3D, dtype: np.dtype | type
) -> dict[str, np.ndarray]:
    """Serialize non-`None` fields of :class:`PhotMet3D` under `phot_*` keys."""
    payload: dict[str, np.ndarray] = {
        "phot_cos_sza": np.asarray(phot_met.cos_sza, dtype=dtype),
        "phot_rsqd": np.asarray(phot_met.rsqd, dtype=np.float64),
        "phot_zsfc": np.asarray(phot_met.zsfc, dtype=dtype),
        "phot_total_o3_col": np.asarray(phot_met.total_o3_col, dtype=dtype),
        "phot_owater_frac": np.asarray(phot_met.owater_frac, dtype=dtype),
        "phot_seaice_frac": np.asarray(phot_met.seaice_frac, dtype=dtype),
        "phot_snow_frac": np.asarray(phot_met.snow_frac, dtype=dtype),
    }
    for name in ("albedo", "lwc", "iwc", "cldfrac"):
        val = getattr(phot_met, name)
        if val is not None:
            payload[f"phot_{name}"] = np.asarray(val, dtype=dtype)
    return payload


def _unpack_phot_met_payload(data) -> PhotMet3D | None:
    """Reconstruct :class:`PhotMet3D` from `phot_*` `.npz` entries (in `float64`)."""
    if "phot_cos_sza" not in data:
        return None
    return PhotMet3D(
        cos_sza=jnp.asarray(data["phot_cos_sza"], dtype=jnp.float64),
        rsqd=jnp.asarray(data["phot_rsqd"], dtype=jnp.float64),
        zsfc=(
            jnp.asarray(data["phot_zsfc"], dtype=jnp.float64)
            if "phot_zsfc" in data
            else jnp.asarray(0.0, dtype=jnp.float64)
        ),
        total_o3_col=(
            jnp.asarray(data["phot_total_o3_col"], dtype=jnp.float64)
            if "phot_total_o3_col" in data
            else jnp.asarray(300.0, dtype=jnp.float64)
        ),
        albedo=(
            jnp.asarray(data["phot_albedo"], dtype=jnp.float64)
            if "phot_albedo" in data
            else None
        ),
        lwc=(
            jnp.asarray(data["phot_lwc"], dtype=jnp.float64)
            if "phot_lwc" in data
            else None
        ),
        iwc=(
            jnp.asarray(data["phot_iwc"], dtype=jnp.float64)
            if "phot_iwc" in data
            else None
        ),
        cldfrac=(
            jnp.asarray(data["phot_cldfrac"], dtype=jnp.float64)
            if "phot_cldfrac" in data
            else None
        ),
        owater_frac=(
            jnp.asarray(data["phot_owater_frac"], dtype=jnp.float64)
            if "phot_owater_frac" in data
            else jnp.asarray(0.0, dtype=jnp.float64)
        ),
        seaice_frac=(
            jnp.asarray(data["phot_seaice_frac"], dtype=jnp.float64)
            if "phot_seaice_frac" in data
            else jnp.asarray(0.0, dtype=jnp.float64)
        ),
        snow_frac=(
            jnp.asarray(data["phot_snow_frac"], dtype=jnp.float64)
            if "phot_snow_frac" in data
            else jnp.asarray(0.0, dtype=jnp.float64)
        ),
    )


def _pack_cloud_met_payload(
    cloud_met: CloudMet3D, dtype: np.dtype | type
) -> dict[str, np.ndarray]:
    """Serialize :class:`CloudMet3D` under ``cld_*`` keys."""
    payload: dict[str, np.ndarray] = {
        "cld_qc": np.asarray(cloud_met.qc, dtype=dtype),
        "cld_qi": np.asarray(cloud_met.qi, dtype=dtype),
        "cld_qr": np.asarray(cloud_met.qr, dtype=dtype),
        "cld_qs": np.asarray(cloud_met.qs, dtype=dtype),
        "cld_qg": np.asarray(cloud_met.qg, dtype=dtype),
        "cld_rn": np.asarray(cloud_met.rn, dtype=dtype),
        "cld_rc": np.asarray(cloud_met.rc, dtype=dtype),
        "cld_lwmask": np.asarray(cloud_met.lwmask, dtype=dtype),
        "cld_metstep_hr": np.asarray(cloud_met.metstep_hr, dtype=np.float64),
    }
    if cloud_met.cosz is not None:
        payload["cld_cosz"] = np.asarray(cloud_met.cosz, dtype=dtype)
    return payload


def _unpack_cloud_met_payload(data) -> CloudMet3D | None:
    """Reconstruct :class:`CloudMet3D` from ``cld_*`` ``.npz`` entries (in ``float64``)."""
    if "cld_qc" not in data:
        return None
    return CloudMet3D(
        qc=jnp.asarray(data["cld_qc"], dtype=jnp.float64),
        qi=jnp.asarray(data["cld_qi"], dtype=jnp.float64),
        qr=jnp.asarray(data["cld_qr"], dtype=jnp.float64),
        qs=jnp.asarray(data["cld_qs"], dtype=jnp.float64),
        qg=jnp.asarray(data["cld_qg"], dtype=jnp.float64),
        rn=jnp.asarray(data["cld_rn"], dtype=jnp.float64),
        rc=jnp.asarray(data["cld_rc"], dtype=jnp.float64),
        lwmask=jnp.asarray(data["cld_lwmask"], dtype=jnp.float64),
        cosz=(
            jnp.asarray(data["cld_cosz"], dtype=jnp.float64)
            if "cld_cosz" in data
            else None
        ),
        metstep_hr=(
            jnp.asarray(data["cld_metstep_hr"], dtype=jnp.float64)
            if "cld_metstep_hr" in data
            else jnp.asarray(1.0, dtype=jnp.float64)
        ),
    )


def _pack_stage_aero_met_payload(
    stage_aero_met: StageAeroDepMet2D, dtype: np.dtype | type
) -> dict[str, np.ndarray]:
    """Serialize :class:`StageAeroDepMet2D` under ``stage_ae_*`` keys."""
    payload: dict[str, np.ndarray] = {
        "stage_ae_temp2": np.asarray(stage_aero_met.temp2, dtype=dtype),
        "stage_ae_tempg": np.asarray(stage_aero_met.tempg, dtype=dtype),
        "stage_ae_prsfc": np.asarray(stage_aero_met.prsfc, dtype=dtype),
        "stage_ae_ustar": np.asarray(stage_aero_met.ustar, dtype=dtype),
        "stage_ae_ra": np.asarray(stage_aero_met.ra, dtype=dtype),
        "stage_ae_lai": np.asarray(stage_aero_met.lai, dtype=dtype),
        "stage_ae_veg": np.asarray(stage_aero_met.veg, dtype=dtype),
        "stage_ae_z0": np.asarray(stage_aero_met.z0, dtype=dtype),
        "stage_ae_soim1": np.asarray(stage_aero_met.soim1, dtype=dtype),
        "stage_ae_soit2": np.asarray(stage_aero_met.soit2, dtype=dtype),
        "stage_ae_wfc": np.asarray(stage_aero_met.wfc, dtype=dtype),
        "stage_ae_seaice": np.asarray(stage_aero_met.seaice, dtype=dtype),
        "stage_ae_lufrac": np.asarray(stage_aero_met.stage_lufrac, dtype=dtype),
    }
    if stage_aero_met.wr is not None:
        payload["stage_ae_wr"] = np.asarray(stage_aero_met.wr, dtype=dtype)
    if stage_aero_met.q2 is not None:
        payload["stage_ae_q2"] = np.asarray(stage_aero_met.q2, dtype=dtype)
    if stage_aero_met.qss_grnd is not None:
        payload["stage_ae_qss_grnd"] = np.asarray(stage_aero_met.qss_grnd, dtype=dtype)
    if stage_aero_met.rn is not None:
        payload["stage_ae_rn"] = np.asarray(stage_aero_met.rn, dtype=dtype)
    if stage_aero_met.rc is not None:
        payload["stage_ae_rc"] = np.asarray(stage_aero_met.rc, dtype=dtype)
    if stage_aero_met.radyni is not None:
        payload["stage_ae_radyni"] = np.asarray(stage_aero_met.radyni, dtype=np.float64)
    return payload


def _unpack_stage_aero_met_payload(data) -> StageAeroDepMet2D | None:
    """Reconstruct :class:`StageAeroDepMet2D` from ``stage_ae_*`` ``.npz`` entries (in ``float64``)."""
    if "stage_ae_lufrac" not in data:
        return None
    return StageAeroDepMet2D(
        temp2=jnp.asarray(data["stage_ae_temp2"], dtype=jnp.float64),
        tempg=jnp.asarray(data["stage_ae_tempg"], dtype=jnp.float64),
        prsfc=jnp.asarray(data["stage_ae_prsfc"], dtype=jnp.float64),
        ustar=jnp.asarray(data["stage_ae_ustar"], dtype=jnp.float64),
        ra=jnp.asarray(data["stage_ae_ra"], dtype=jnp.float64),
        lai=jnp.asarray(data["stage_ae_lai"], dtype=jnp.float64),
        veg=jnp.asarray(data["stage_ae_veg"], dtype=jnp.float64),
        z0=jnp.asarray(data["stage_ae_z0"], dtype=jnp.float64),
        soim1=jnp.asarray(data["stage_ae_soim1"], dtype=jnp.float64),
        soit2=jnp.asarray(data["stage_ae_soit2"], dtype=jnp.float64),
        wfc=jnp.asarray(data["stage_ae_wfc"], dtype=jnp.float64),
        seaice=jnp.asarray(data["stage_ae_seaice"], dtype=jnp.float64),
        stage_lufrac=jnp.asarray(data["stage_ae_lufrac"], dtype=jnp.float64),
        wr=(
            jnp.asarray(data["stage_ae_wr"], dtype=jnp.float64)
            if "stage_ae_wr" in data
            else None
        ),
        q2=(
            jnp.asarray(data["stage_ae_q2"], dtype=jnp.float64)
            if "stage_ae_q2" in data
            else None
        ),
        qss_grnd=(
            jnp.asarray(data["stage_ae_qss_grnd"], dtype=jnp.float64)
            if "stage_ae_qss_grnd" in data
            else None
        ),
        rn=(
            jnp.asarray(data["stage_ae_rn"], dtype=jnp.float64)
            if "stage_ae_rn" in data
            else None
        ),
        rc=(
            jnp.asarray(data["stage_ae_rc"], dtype=jnp.float64)
            if "stage_ae_rc" in data
            else None
        ),
        radyni=(
            jnp.asarray(data["stage_ae_radyni"], dtype=jnp.float64)
            if "stage_ae_radyni" in data
            else None
        ),
    )


def _pack_stage_bidi_met_payload(
    sbm: StageBidiMet2D, dtype: np.dtype | type
) -> dict[str, np.ndarray]:
    """Serialize :class:`StageBidiMet2D` under ``stage_bidi_*`` keys."""
    return {
        "stage_bidi_rs": np.asarray(sbm.rs, dtype=dtype),
        "stage_bidi_rgrnd": np.asarray(sbm.rgrnd, dtype=dtype),
        "stage_bidi_lwmask": np.asarray(sbm.lwmask, dtype=dtype),
        "stage_bidi_soit1": np.asarray(sbm.soit1, dtype=dtype),
        "stage_bidi_soim2": np.asarray(sbm.soim2, dtype=dtype),
        "stage_bidi_wsat": np.asarray(sbm.wsat, dtype=dtype),
        "stage_bidi_wwlt": np.asarray(sbm.wwlt, dtype=dtype),
        "stage_bidi_wres": np.asarray(sbm.wres, dtype=dtype),
        "stage_bidi_bslp": np.asarray(sbm.bslp, dtype=dtype),
        "stage_bidi_snocov": np.asarray(sbm.snocov, dtype=dtype),
        "stage_bidi_q2": np.asarray(sbm.q2, dtype=dtype),
        "stage_bidi_qss_grnd": np.asarray(sbm.qss_grnd, dtype=dtype),
        "stage_bidi_mhp1": np.asarray(sbm.mhp1, dtype=np.float64),
        "stage_bidi_mhp2": np.asarray(sbm.mhp2, dtype=np.float64),
        "stage_bidi_bds1": np.asarray(sbm.bds1, dtype=dtype),
        "stage_bidi_bds2": np.asarray(sbm.bds2, dtype=dtype),
        "stage_bidi_knit1": np.asarray(sbm.knit1, dtype=dtype),
        "stage_bidi_knit2": np.asarray(sbm.knit2, dtype=dtype),
        "stage_bidi_frac_ag": np.asarray(sbm.frac_ag, dtype=dtype),
        "stage_bidi_frac_ir": np.asarray(sbm.frac_ir, dtype=dtype),
        "stage_bidi_c_gam": np.asarray(sbm.c_gam, dtype=np.float64),
        "stage_bidi_delta_gamma1_day": np.asarray(sbm.delta_gamma1_day, dtype=np.float64),
        "stage_bidi_delta_gamma2_day": np.asarray(sbm.delta_gamma2_day, dtype=np.float64),
        "stage_bidi_apply_daily_fert": np.asarray(sbm.apply_daily_fert, dtype=np.bool_),
        **({"stage_bidi_rstomi": np.asarray(sbm.rstomi, dtype=np.float64)} if sbm.rstomi is not None else {}),
    }


def _unpack_stage_bidi_met_payload(data) -> StageBidiMet2D | None:
    """Reconstruct :class:`StageBidiMet2D` from ``stage_bidi_*`` ``.npz`` entries."""
    if "stage_bidi_mhp1" not in data:
        return None
    return StageBidiMet2D(
        rs=jnp.asarray(data["stage_bidi_rs"], dtype=jnp.float64),
        rgrnd=jnp.asarray(data["stage_bidi_rgrnd"], dtype=jnp.float64),
        lwmask=jnp.asarray(data["stage_bidi_lwmask"], dtype=jnp.float64),
        soit1=jnp.asarray(data["stage_bidi_soit1"], dtype=jnp.float64),
        soim2=jnp.asarray(data["stage_bidi_soim2"], dtype=jnp.float64),
        wsat=jnp.asarray(data["stage_bidi_wsat"], dtype=jnp.float64),
        wwlt=jnp.asarray(data["stage_bidi_wwlt"], dtype=jnp.float64),
        wres=jnp.asarray(data["stage_bidi_wres"], dtype=jnp.float64),
        bslp=jnp.asarray(data["stage_bidi_bslp"], dtype=jnp.float64),
        snocov=jnp.asarray(data["stage_bidi_snocov"], dtype=jnp.float64),
        q2=jnp.asarray(data["stage_bidi_q2"], dtype=jnp.float64),
        qss_grnd=jnp.asarray(data["stage_bidi_qss_grnd"], dtype=jnp.float64),
        mhp1=jnp.asarray(data["stage_bidi_mhp1"], dtype=jnp.float64),
        mhp2=jnp.asarray(data["stage_bidi_mhp2"], dtype=jnp.float64),
        bds1=jnp.asarray(data["stage_bidi_bds1"], dtype=jnp.float64),
        bds2=jnp.asarray(data["stage_bidi_bds2"], dtype=jnp.float64),
        knit1=jnp.asarray(data["stage_bidi_knit1"], dtype=jnp.float64),
        knit2=jnp.asarray(data["stage_bidi_knit2"], dtype=jnp.float64),
        frac_ag=jnp.asarray(data["stage_bidi_frac_ag"], dtype=jnp.float64),
        frac_ir=jnp.asarray(data["stage_bidi_frac_ir"], dtype=jnp.float64),
        c_gam=jnp.asarray(data["stage_bidi_c_gam"], dtype=jnp.float64),
        delta_gamma1_day=jnp.asarray(data["stage_bidi_delta_gamma1_day"], dtype=jnp.float64),
        delta_gamma2_day=jnp.asarray(data["stage_bidi_delta_gamma2_day"], dtype=jnp.float64),
        apply_daily_fert=jnp.asarray(data["stage_bidi_apply_daily_fert"], dtype=jnp.bool_),
        rstomi=(
            jnp.asarray(data["stage_bidi_rstomi"], dtype=jnp.float64)
            if "stage_bidi_rstomi" in data
            else None
        ),
    )


_BEIS_MET_2D_FIELDS: tuple[str, ...] = (
    "temp2",
    "tempg",
    "q2",
    "prsfc",
    "rgrnd",
    "ustar",
    "radyni",
    "rstomi",
    "lai",
    "soit2",
    "sinlat",
    "coslat",
    "lon",
)


def _conductance_from_kw(kw: Mapping[str, np.ndarray], cond_key: str, res_key: str) -> np.ndarray:
    """MCIP conductance ``RADYNI``/``RSTOMI`` ``[m s^-1]`` from ``{cond_key: g}`` or ``{res_key: R}`` (``1/R``)."""
    if cond_key in kw:
        return np.asarray(kw[cond_key], dtype=np.float64)
    r = np.asarray(kw[res_key], dtype=np.float64)
    return np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)


_STAGE_GAS_MET_2D_FIELDS: tuple[str, ...] = (
    "temp2", "tempg", "q2", "prsfc", "ustar", "radyni", "rstomi", "rgrnd", "lai", "veg", "z0",
    "soim1", "soim2", "soit2", "wsat", "wfc", "wwlt", "wres", "bslp", "snocov", "lwmask",
    "ocean", "szone", "seaice", "stage_lufrac",
)
_STAGE_GAS_MET_OPT_FIELDS: tuple[str, ...] = ("wr", "rn", "rc", "frac_ir")


def _pack_stage_gas_met_payload(sgm: StageGasMet2D, dtype: np.dtype | type) -> dict[str, np.ndarray]:
    """Serialize :class:`StageGasMet2D` (with its :class:`StageTable`) under ``sgas_*`` keys."""
    import dataclasses as _dc

    out: dict[str, np.ndarray] = {}
    for name in _STAGE_GAS_MET_2D_FIELDS:
        keep64 = name in ("radyni", "rstomi", "stage_lufrac")
        out[f"sgas_{name}"] = np.asarray(getattr(sgm, name), dtype=np.float64 if keep64 else dtype)
    for name in _STAGE_GAS_MET_OPT_FIELDS:
        val = getattr(sgm, name)
        if val is not None:
            out[f"sgas_{name}"] = np.asarray(val, dtype=dtype)
    for f in _dc.fields(StageTable):
        val = getattr(sgm.table, f.name)
        if isinstance(val, tuple):
            out[f"sgas_table_{f.name}"] = np.asarray(list(val), dtype=np.str_)
        else:
            out[f"sgas_table_{f.name}"] = np.asarray(val)
    return out


def _unpack_stage_gas_met_payload(data) -> StageGasMet2D | None:
    """Reconstruct :class:`StageGasMet2D` from ``sgas_*`` ``.npz`` entries (``None`` for older bundles)."""
    import dataclasses as _dc

    if "sgas_radyni" not in data:
        return None
    tkw: dict[str, object] = {}
    for f in _dc.fields(StageTable):
        arr = np.asarray(data[f"sgas_table_{f.name}"])
        if arr.dtype.kind in ("U", "S"):
            tkw[f.name] = tuple(str(x) for x in arr.tolist())
        elif arr.dtype.kind == "b":
            tkw[f.name] = jnp.asarray(arr, dtype=jnp.bool_)
        elif arr.dtype.kind in ("i", "u"):
            tkw[f.name] = jnp.asarray(arr, dtype=jnp.int32)
        else:
            tkw[f.name] = jnp.asarray(arr, dtype=jnp.float64)
    kw = {n: jnp.asarray(data[f"sgas_{n}"], dtype=jnp.float64) for n in _STAGE_GAS_MET_2D_FIELDS}
    for n in _STAGE_GAS_MET_OPT_FIELDS:
        kw[n] = jnp.asarray(data[f"sgas_{n}"], dtype=jnp.float64) if f"sgas_{n}" in data else None
    return StageGasMet2D(**kw, table=StageTable(**tkw))


def _beis_dad(jdate: int, jtime: int, year0: int) -> float:
    """CMAQ ``CZANGLE`` ``DAD = DDD + GMT/24``, counted from Jan 1 of ``year0`` (linear in time)."""
    import datetime as _dt

    year, ddd = int(jdate) // 1000, int(jdate) % 1000
    days_before = (_dt.date(year, 1, 1) - _dt.date(int(year0), 1, 1)).days
    gmt = (int(jtime) // 10000) + ((int(jtime) // 100) % 100) / 60.0 + (int(jtime) % 100) / 3600.0
    return float(days_before + ddd) + gmt / 24.0


def _build_beis_met_2d(
    *,
    jdate: int,
    jtime: int,
    year0: int,
    temp2: np.ndarray,
    tempg: np.ndarray,
    q2: np.ndarray,
    prsfc: np.ndarray,
    rgrnd: np.ndarray,
    ustar: np.ndarray,
    ra_kw: Mapping[str, np.ndarray],
    rs_kw: Mapping[str, np.ndarray],
    lai: np.ndarray,
    soit2: np.ndarray,
    lat: np.ndarray | None,
    lon: np.ndarray | None,
    avgemis_s: np.ndarray,
    avgemis_w: np.ndarray,
    mlfac: np.ndarray,
) -> BeisMet2D:
    """Assemble hourly :class:`BeisMet2D` inputs for per-sync-step BEIS4.

    ``RADYNI``/``RSTOMI`` are stored as conductances because CMAQ interpolates
    them in time before inverting (``ASX_DATA_MOD.F``); MCIP files that carry
    ``RA``/``RS`` instead are converted with ``1 / R``.
    """
    if lat is None or lon is None:
        raise ValueError("Per-step BEIS4 needs GRIDCRO2D LAT/LON for CZANGLE.")

    _cond = _conductance_from_kw

    lat_r = np.deg2rad(np.asarray(lat, dtype=np.float64))
    f64 = lambda a: jnp.asarray(np.asarray(a, dtype=np.float64), dtype=jnp.float64)  # noqa: E731
    return BeisMet2D(
        temp2=f64(temp2),
        tempg=f64(tempg),
        q2=f64(q2),
        prsfc=f64(prsfc),
        rgrnd=f64(rgrnd),
        ustar=f64(ustar),
        radyni=f64(_cond(ra_kw, "radyni", "ra")),
        rstomi=f64(_cond(rs_kw, "rstomi", "rs")),
        lai=f64(lai),
        soit2=f64(soit2),
        sinlat=f64(np.sin(lat_r)),
        coslat=f64(np.cos(lat_r)),
        lon=f64(lon),
        dad=jnp.asarray(_beis_dad(jdate, jtime, year0), dtype=jnp.float64),
        avgemis_s=f64(avgemis_s),
        avgemis_w=f64(avgemis_w),
        mlfac=f64(mlfac),
    )


def _pack_beis_met_payload(bm: BeisMet2D, dtype: np.dtype | type) -> dict[str, np.ndarray]:
    """Serialize :class:`BeisMet2D` under ``beis_*`` keys (``dad``/``mlfac``/geometry in float64)."""
    out: dict[str, np.ndarray] = {}
    for name in _BEIS_MET_2D_FIELDS:
        keep64 = name in ("sinlat", "coslat", "lon")
        out[f"beis_{name}"] = np.asarray(getattr(bm, name), dtype=np.float64 if keep64 else dtype)
    out["beis_dad"] = np.asarray(bm.dad, dtype=np.float64)
    out["beis_avgemis_s"] = np.asarray(bm.avgemis_s, dtype=dtype)
    out["beis_avgemis_w"] = np.asarray(bm.avgemis_w, dtype=dtype)
    out["beis_mlfac"] = np.asarray(bm.mlfac, dtype=np.float64)
    if bm.biog_scale is not None:
        out["beis_biog_scale"] = np.asarray(bm.biog_scale, dtype=np.float64)
    return out


def _unpack_beis_met_payload(data) -> BeisMet2D | None:
    """Reconstruct :class:`BeisMet2D` from ``beis_*`` ``.npz`` entries (``None`` for older bundles)."""
    if "beis_dad" not in data:
        return None
    kw = {
        name: jnp.asarray(data[f"beis_{name}"], dtype=jnp.float64)
        for name in _BEIS_MET_2D_FIELDS
    }
    return BeisMet2D(
        **kw,
        dad=jnp.asarray(data["beis_dad"], dtype=jnp.float64),
        avgemis_s=jnp.asarray(data["beis_avgemis_s"], dtype=jnp.float64),
        avgemis_w=jnp.asarray(data["beis_avgemis_w"], dtype=jnp.float64),
        mlfac=jnp.asarray(data["beis_mlfac"], dtype=jnp.float64),
        biog_scale=(
            jnp.asarray(data["beis_biog_scale"], dtype=jnp.float64)
            if "beis_biog_scale" in data
            else None
        ),
    )


def save_hourly_met_bundle(
    path: str | Path,
    met: Met3D,
    *,
    dtype: np.dtype | type = np.float32,
    omit_seawater: bool = False,
    omit_rj: bool = False,
    compress: bool = False,
) -> Path:
    """Save a single hour's ``Met3D`` (including optional aerosol/NR and ``PhotMet3D``) to ``.npz``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    emis_idx, emis_vals = pack_sparse_emis(np.asarray(met.emis), dtype=dtype)
    payload: dict[str, np.ndarray] = {
        "rhoj": np.asarray(met.rhoj, dtype=dtype),
        "u": np.asarray(met.u, dtype=dtype),
        "v": np.asarray(met.v, dtype=dtype),
        "zf": np.asarray(met.zf, dtype=dtype),
        "zh": np.asarray(met.zh, dtype=dtype),
        "kz": np.asarray(met.kz, dtype=dtype),
        "pbl": np.asarray(met.pbl, dtype=dtype),
        "hol": np.asarray(met.hol, dtype=dtype),
        "convct": np.asarray(met.convct, dtype=np.bool_),
        "lcbl": np.asarray(met.lcbl, dtype=np.int32),
        "temp": np.asarray(met.temp, dtype=dtype),
        "pres": np.asarray(met.pres, dtype=dtype),
        "h2o": np.asarray(met.h2o, dtype=dtype),
        "het": np.asarray(met.het, dtype=dtype),
        "lsunlight": np.asarray(met.lsunlight, dtype=np.bool_),
        "vd": np.asarray(met.vd, dtype=dtype),
        "emis_idx": emis_idx,
        "emis_vals": emis_vals,
    }
    if not omit_rj and met.rj is not None:
        payload["rj"] = np.asarray(met.rj, dtype=dtype)
    if not omit_seawater:
        payload["seawater"] = np.asarray(met.seawater, dtype=dtype)
    if met.bcon is not None:
        payload.update(_pack_hadv_bcon_payload("bcon", met.bcon, dtype))
    if met.airdens is not None:
        payload["airdens"] = np.asarray(met.airdens, dtype=dtype)
    if met.aero_vd is not None:
        payload.update(_pack_aero_payload("aero_vd", met.aero_vd, dtype))
    if met.aero_emis is not None:
        payload.update(_pack_aero_payload("aero_emis", met.aero_emis, dtype))
    if met.nr_vd is not None:
        payload["nr_vd"] = np.asarray(met.nr_vd, dtype=dtype)
    if met.nr_emis is not None:
        payload["nr_emis"] = np.asarray(met.nr_emis, dtype=dtype)
    if met.aero_bcon is not None:
        for side in ("west", "east", "south", "north"):
            payload.update(
                _pack_aero_payload(f"aero_bcon_{side}", getattr(met.aero_bcon, side), dtype)
            )
    if met.nr_bcon is not None:
        payload.update(_pack_hadv_bcon_payload("nr_bcon", met.nr_bcon, dtype))
    if met.phot_met is not None:
        payload.update(_pack_phot_met_payload(met.phot_met, dtype))
    if met.cloud_met is not None:
        payload.update(_pack_cloud_met_payload(met.cloud_met, dtype))
    if met.stage_aero_met is not None:
        payload.update(_pack_stage_aero_met_payload(met.stage_aero_met, dtype))
    if met.stage_bidi_met is not None:
        payload.update(_pack_stage_bidi_met_payload(met.stage_bidi_met, dtype))
    if met.beis_met is not None:
        payload.update(_pack_beis_met_payload(met.beis_met, dtype))
    if met.stage_gas_met is not None:
        payload.update(_pack_stage_gas_met_payload(met.stage_gas_met, dtype))
    if met.pv is not None:
        payload["pv"] = np.asarray(met.pv, dtype=dtype)
    if met.pvo3_lat is not None:
        payload["pvo3_lat"] = np.asarray(met.pvo3_lat, dtype=dtype)
    if met.pvo3_gc is not None:
        payload["pvo3_gc"] = np.asarray(met.pvo3_gc, dtype=np.float64)
    if met.lai is not None:
        payload["lai"] = np.asarray(met.lai, dtype=dtype)
    if met.ustar is not None:
        payload["ustar"] = np.asarray(met.ustar, dtype=dtype)
    if met.hfx is not None:
        payload["hfx"] = np.asarray(met.hfx, dtype=dtype)
    if met.lh is not None:
        payload["lh"] = np.asarray(met.lh, dtype=dtype)
    if met.qc is not None and met.cloud_met is None:
        payload["qc"] = np.asarray(met.qc, dtype=dtype)
    if met.solar_jdate is not None:
        payload["solar_jdate"] = np.asarray(met.solar_jdate, dtype=np.int32)
    if met.solar_jtime is not None:
        payload["solar_jtime"] = np.asarray(met.solar_jtime, dtype=np.int32)

    if compress:
        np.savez_compressed(out_path, **payload)
    else:
        np.savez(out_path, **payload)
    return out_path


def _pad_emis_array_to_lays(arr: jax.Array, target_lays: int) -> jax.Array:
    """Promote/zero-pad a 3D or 4D emission tensor along leading layer axis 0 to ``target_lays``."""
    a = jnp.asarray(arr, dtype=jnp.float64)
    if a.ndim == 3:
        a = a[None, ...]
    if a.shape[0] < target_lays:
        pad_cfg = [(0, target_lays - a.shape[0])] + [(0, 0)] * (a.ndim - 1)
        a = jnp.pad(a, pad_cfg)
    return a


def _pad_aero_emis_to_lays(ae: AeroState | None, target_lays: int) -> AeroState | None:
    if ae is None:
        return None
    # AeroState fields are (ny, nx, n_aero, 3) [4D surface] or (lays, ny, nx, n_aero, 3) [5D multi-layer],
    # and num/srf are (ny, nx, 3) [3D surface] or (lays, ny, nx, 3) [4D multi-layer].
    def _pad_field(x: jax.Array, surf_ndim: int) -> jax.Array:
        a = jnp.asarray(x, dtype=jnp.float64)
        if a.ndim == surf_ndim:
            a = a[None, ...]
        if a.shape[0] < target_lays:
            pad_cfg = [(0, target_lays - a.shape[0])] + [(0, 0)] * (a.ndim - 1)
            a = jnp.pad(a, pad_cfg)
        return a

    return AeroState(
        mass=_pad_field(ae.mass, 4),
        num=_pad_field(ae.num, 3),
        srf=_pad_field(ae.srf, 3),
    )


def load_hourly_met_bundle(
    path: str | Path,
    *,
    n_spc: int,
    seawater_static: np.ndarray | None = None,
    pad_emis_lays: int | None = None,
) -> Met3D:
    """Load one hour's ``Met3D`` from ``.npz`` into ``float64`` JAX arrays.

    Args:
        path: Path to ``hour_XXXX.npz``.
        n_spc: Total mechanism gas species count.
        seawater_static: Optional static 2D ``(ny, nx)`` open-ocean mask from ``grid.npz``.
        pad_emis_lays: Optional uniform emission layer count ``desid_lays`` to zero-pad
            4D ``emis``, ``nr_emis``, and ``aero_emis`` to (prevents XLA recompilation
            when hourly bundles have varying plume top layers).
    """
    with np.load(Path(path)) as data:
        bcon = _unpack_hadv_bcon_payload(data, "bcon")
        nr_bcon = _unpack_hadv_bcon_payload(data, "nr_bcon")
        aero_bcon = None
        if "aero_bcon_west_mass" in data:
            aero_bcon = AeroBcon(
                west=_unpack_aero_payload(data, "aero_bcon_west"),  # type: ignore[arg-type]
                east=_unpack_aero_payload(data, "aero_bcon_east"),  # type: ignore[arg-type]
                south=_unpack_aero_payload(data, "aero_bcon_south"),  # type: ignore[arg-type]
                north=_unpack_aero_payload(data, "aero_bcon_north"),  # type: ignore[arg-type]
            )
        if "seawater" in data:
            seawater = jnp.asarray(data["seawater"], dtype=jnp.float64)
        elif seawater_static is not None:
            nz = data["temp"].shape[0]
            sw = np.asarray(seawater_static, dtype=np.float64)
            if sw.ndim == 2:
                sw = np.broadcast_to(sw[None, :, :], (nz, *sw.shape))
            seawater = jnp.asarray(sw, dtype=jnp.float64)
        else:
            seawater = jnp.zeros(data["temp"].shape, dtype=jnp.float64)

        emis_dense = jnp.asarray(
            unpack_sparse_emis(
                data["emis_idx"], data["emis_vals"], n_spc=n_spc, dtype=np.float64
            ),
            dtype=jnp.float64,
        )
        aero_emis = _unpack_aero_payload(data, "aero_emis")
        nr_emis = (
            jnp.asarray(data["nr_emis"], dtype=jnp.float64) if "nr_emis" in data else None
        )
        if pad_emis_lays is not None and pad_emis_lays > 1:
            emis_dense = _pad_emis_array_to_lays(emis_dense, pad_emis_lays)
            aero_emis = _pad_aero_emis_to_lays(aero_emis, pad_emis_lays)
            if nr_emis is not None:
                nr_emis = _pad_emis_array_to_lays(nr_emis, pad_emis_lays)

        rj_arr = jnp.asarray(data["rj"], dtype=jnp.float64) if "rj" in data else None
        return Met3D(
            rhoj=jnp.asarray(data["rhoj"], dtype=jnp.float64),
            u=jnp.asarray(data["u"], dtype=jnp.float64),
            v=jnp.asarray(data["v"], dtype=jnp.float64),
            bcon=bcon,
            zf=jnp.asarray(data["zf"], dtype=jnp.float64),
            zh=jnp.asarray(data["zh"], dtype=jnp.float64),
            kz=jnp.asarray(data["kz"], dtype=jnp.float64),
            pbl=jnp.asarray(data["pbl"], dtype=jnp.float64),
            hol=jnp.asarray(data["hol"], dtype=jnp.float64),
            convct=jnp.asarray(data["convct"], dtype=jnp.bool_),
            lcbl=jnp.asarray(data["lcbl"], dtype=jnp.int32),
            temp=jnp.asarray(data["temp"], dtype=jnp.float64),
            pres=jnp.asarray(data["pres"], dtype=jnp.float64),
            h2o=jnp.asarray(data["h2o"], dtype=jnp.float64),
            rj=rj_arr,
            het=jnp.asarray(data["het"], dtype=jnp.float64),
            seawater=seawater,
            lsunlight=jnp.asarray(data["lsunlight"], dtype=jnp.bool_),
            vd=jnp.asarray(data["vd"], dtype=jnp.float64),
            emis=emis_dense,
            airdens=(
                jnp.asarray(data["airdens"], dtype=jnp.float64)
                if "airdens" in data
                else None
            ),
            aero_vd=_unpack_aero_payload(data, "aero_vd"),
            aero_emis=aero_emis,
            nr_vd=(
                jnp.asarray(data["nr_vd"], dtype=jnp.float64) if "nr_vd" in data else None
            ),
            nr_emis=nr_emis,
            aero_bcon=aero_bcon,
            nr_bcon=nr_bcon,
            phot_met=_unpack_phot_met_payload(data),
            cloud_met=_unpack_cloud_met_payload(data),
            stage_aero_met=_unpack_stage_aero_met_payload(data),
            stage_bidi_met=_unpack_stage_bidi_met_payload(data),
            pv=jnp.asarray(data["pv"], dtype=jnp.float64) if "pv" in data else None,
            pvo3_lat=(
                jnp.asarray(data["pvo3_lat"], dtype=jnp.float64)
                if "pvo3_lat" in data
                else None
            ),
            pvo3_gc=(
                jnp.asarray(data["pvo3_gc"], dtype=jnp.float64)
                if "pvo3_gc" in data
                else None
            ),
            lai=jnp.asarray(data["lai"], dtype=jnp.float64) if "lai" in data else None,
            beis_met=_unpack_beis_met_payload(data),
            stage_gas_met=_unpack_stage_gas_met_payload(data),
            ustar=jnp.asarray(data["ustar"], dtype=jnp.float64) if "ustar" in data else None,
            hfx=jnp.asarray(data["hfx"], dtype=jnp.float64) if "hfx" in data else None,
            lh=jnp.asarray(data["lh"], dtype=jnp.float64) if "lh" in data else None,
            qc=jnp.asarray(data["qc"], dtype=jnp.float64) if "qc" in data else None,
            solar_jdate=(
                jnp.asarray(data["solar_jdate"], dtype=jnp.int32)
                if "solar_jdate" in data
                else None
            ),
            solar_jtime=(
                jnp.asarray(data["solar_jtime"], dtype=jnp.int32)
                if "solar_jtime" in data
                else None
            ),
        )


class HourlyBundleLoader:
    """Hourly ``Met3D`` streaming loader with optional background-thread prefetching.

    Designed for Google Colab A100 runs: keeps only 1 hour of ``Met3D`` resident
    on GPU while prefetching the next hour from local ``/content/`` SSD. When
    multi-layer (4D) emissions are present, automatically pads all hours to the
    bundle's uniform maximum emission layer depth ``max_emis_lays`` to avoid
    XLA recompilation across hours.
    """

    def __init__(
        self,
        bundle_dir: str | Path,
        n_spc: int,
        *,
        prefetch: bool = True,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.n_spc = int(n_spc)
        self.prefetch = bool(prefetch)
        self.grid, self.static_extras = load_grid_bundle(self.bundle_dir / "grid.npz")
        self.init_state, self.init_aero = load_init_state_bundle(
            self.bundle_dir / "init_state.npz"
        )
        raw_hourly_files = list((self.bundle_dir / "hourly").glob("hour_*.npz"))
        indexed_files: dict[int, Path] = {}
        for hp in raw_hourly_files:
            m = re.fullmatch(r"hour_(\d+)\.npz", hp.name)
            if m is None:
                raise ValueError(
                    f"Invalid hourly bundle filename {hp.name!r} in {self.bundle_dir / 'hourly'}: "
                    "expected 'hour_<digits>.npz'."
                )
            h_idx = int(m.group(1))
            if h_idx in indexed_files:
                raise ValueError(
                    f"Duplicate hourly bundle index {h_idx} in {self.bundle_dir / 'hourly'}: "
                    f"{indexed_files[h_idx].name!r} and {hp.name!r}."
                )
            indexed_files[h_idx] = hp
        sorted_indices = sorted(indexed_files)
        expected_indices = list(range(len(sorted_indices)))
        if sorted_indices != expected_indices:
            raise ValueError(
                f"Non-contiguous hourly bundle indices in {self.bundle_dir / 'hourly'}: "
                f"found {sorted_indices}, expected contiguous 0..{len(sorted_indices) - 1}."
            )
        self.hourly_files = [indexed_files[i] for i in sorted_indices]
        self._seawater = self.static_extras.get("seawater")

        # Scan hourly headers once to enforce uniform desid_lays and grid/species consistency
        expected_shape_3d = tuple(int(v) for v in self.init_state.conc.shape[:3])
        max_lays = 0
        for hp in self.hourly_files:
            with np.load(hp) as d:
                if "temp" in d and tuple(int(v) for v in d["temp"].shape) != expected_shape_3d:
                    raise ValueError(
                        f"Grid shape mismatch in {hp}: temp.shape={d['temp'].shape} != "
                        f"init_state shape {expected_shape_3d}."
                    )
                if "emis_idx" in d:
                    eidx = np.asarray(d["emis_idx"])
                    if eidx.size > 0 and (int(np.min(eidx)) < 0 or int(np.max(eidx)) >= self.n_spc):
                        raise ValueError(
                            f"Emission species index out of range [0, {self.n_spc}) in {hp}: "
                            f"min={int(np.min(eidx))}, max={int(np.max(eidx))}."
                        )
                ev = d["emis_vals"]
                if ev.ndim == 4:
                    max_lays = max(max_lays, int(ev.shape[0]))
                if "aero_emis_mass" in d and d["aero_emis_mass"].ndim == 5:
                    max_lays = max(max_lays, int(d["aero_emis_mass"].shape[0]))
                if "nr_emis" in d and d["nr_emis"].ndim == 4:
                    max_lays = max(max_lays, int(d["nr_emis"].shape[0]))
        self.max_emis_lays: int | None = max_lays if max_lays > 1 else None

    def __len__(self) -> int:
        return len(self.hourly_files)

    def release_init_state(self) -> None:
        """Drop references to cached ``init_state`` / ``init_aero`` so GPU VRAM can be reclaimed."""
        self.init_state = None  # type: ignore[assignment]
        self.init_aero = None  # type: ignore[assignment]

    def load_hour(self, hour_idx: int) -> Met3D:
        met = load_hourly_met_bundle(
            self.hourly_files[hour_idx],
            n_spc=self.n_spc,
            seawater_static=self._seawater,
            pad_emis_lays=self.max_emis_lays,
        )
        if met.solar_jdate is None or met.solar_jtime is None:
            ts = resolve_bundle_hour_timestamp(self.static_extras, hour_idx)
            if ts is not None:
                met = replace(
                    met,
                    solar_jdate=jnp.asarray(ts[0], dtype=jnp.int32),
                    solar_jtime=jnp.asarray(ts[1], dtype=jnp.int32),
                )
        return met

    def iter_hours(self):
        """Yield ``(hour_idx, Met3D)`` sequentially, prefetching ``hour_idx + 1``."""
        n = len(self.hourly_files)
        if n == 0:
            return
        if not self.prefetch or n == 1:
            for i in range(n):
                yield i, self.load_hour(i)
            return

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut: Future[Met3D] = pool.submit(self.load_hour, 0)
            for i in range(n):
                met = fut.result()
                if i + 1 < n:
                    fut = pool.submit(self.load_hour, i + 1)
                yield i, met


def _read_nc_var(ds, name: str, t_idx: int | None = None) -> np.ndarray:
    """Read a variable from a netCDF4 Dataset, optionally slicing leading TSTEP."""
    var = ds.variables[name]
    arr = np.asarray(var[t_idx] if t_idx is not None else var[:], dtype=np.float64)
    return arr


def _stack_species_nc(
    ds,
    species_names: Sequence[str],
    t_idx: int,
    spatial_shape: tuple[int, ...],
    *,
    floor: float = 1.0e-30,
) -> np.ndarray:
    """Stack CMAQ per-species NetCDF variables into ``(*spatial_shape, n_spc)``."""
    out = np.full((*spatial_shape, len(species_names)), floor, dtype=np.float64)
    available = set(ds.variables.keys())
    for i, spc in enumerate(species_names):
        if spc in available:
            out[..., i] = np.asarray(ds.variables[spc][t_idx], dtype=np.float64)
    return out


def _read_aero_init_nc(
    ds,
    aero_table: AeroTable,
    t_idx: int,
    spatial_shape: tuple[int, int, int],
) -> AeroState:
    """Read initial modal ``AeroState`` from a CMAQ ``ICON`` NetCDF file."""
    nz, ny, nx = spatial_shape
    available = set(ds.variables.keys())
    present = np.asarray(aero_table.mode_present, dtype=bool)
    mass = (
        np.broadcast_to(
            np.where(present, CONMIN, 0.0)[None, None, None, :, :],
            (nz, ny, nx, aero_table.n_aerospc, N_MODE),
        )
        .astype(np.float64)
        .copy()
    )
    for i in range(aero_table.n_aerospc):
        for m in range(N_MODE):
            if not present[i, m]:
                continue
            vname = aero_table.modal_name(i, m)
            if vname in available:
                mass[..., i, m] = np.asarray(ds.variables[vname][t_idx], dtype=np.float64)

    num_names = ("NUMATKN", "NUMACC", "NUMCOR")
    srf_names = ("SRFATKN", "SRFACC", "SRFCOR")
    num = np.full((nz, ny, nx, N_MODE), CONMIN, dtype=np.float64)
    srf = np.full((nz, ny, nx, N_MODE), CONMIN * PI, dtype=np.float64)
    for m, (n_var, s_var) in enumerate(zip(num_names, srf_names)):
        if n_var in available:
            num[..., m] = np.asarray(ds.variables[n_var][t_idx], dtype=np.float64)
        if s_var in available:
            srf[..., m] = np.asarray(ds.variables[s_var][t_idx], dtype=np.float64)

    return AeroState(
        mass=jnp.asarray(mass, dtype=jnp.float64),
        num=jnp.asarray(num, dtype=jnp.float64),
        srf=jnp.asarray(srf, dtype=jnp.float64),
    )


def _canonicalize_ioapi_timestamp(jdate: int, jtime: int) -> tuple[int, int]:
    """Canonicalize IOAPI ``(YYYYDDD, HHMMSS)`` rolling ``HHMMSS >= 240000`` into next day.

    Time-independent IOAPI files encode ``jdate <= 0`` (e.g. ``(0, 0)``), which is
    returned verbatim as ``(0, 0)``.
    """
    jd = int(jdate)
    if jd <= 0:
        return 0, 0
    yr = jd // 1000
    doy = jd % 1000
    if yr <= 0 or doy <= 0:
        return 0, 0
    hh = int(jtime) // 10000
    mm = (int(jtime) // 100) % 100
    ss = int(jtime) % 100
    dt = datetime(yr, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)
    can_doy = dt.timetuple().tm_yday
    can_jdate = dt.year * 1000 + can_doy
    can_jtime = dt.hour * 10000 + dt.minute * 100 + dt.second
    return can_jdate, can_jtime


def _ioapi_to_epoch_seconds(jdate: int, jtime: int) -> float:
    """Convert IOAPI ``(YYYYDDD, HHMMSS)`` to continuous UTC seconds since 1970-01-01."""
    cjdate, cjtime = _canonicalize_ioapi_timestamp(jdate, jtime)
    if cjdate <= 0:
        return 0.0
    yr = cjdate // 1000
    doy = cjdate % 1000
    hh = cjtime // 10000
    mm = (cjtime // 100) % 100
    ss = cjtime % 100
    dt = datetime(yr, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)
    return float((dt - datetime(1970, 1, 1)).total_seconds())


def _read_ioapi_jdate_jtime(ds, t_idx: int) -> tuple[int, int]:
    """Extract canonicalized IOAPI `(jdate: YYYYDDD, jtime: HHMMSS)` for timestep `t_idx`."""
    if "TFLAG" in ds.variables:
        tflag = np.asarray(ds.variables["TFLAG"][t_idx], dtype=np.int64)
        # TFLAG shape is (VAR, 2) -> pick first variable's (YYYYDDD, HHMMSS)
        return _canonicalize_ioapi_timestamp(int(tflag[0, 0]), int(tflag[0, 1]))
    sdate = int(getattr(ds, "SDATE", 2022182))
    if sdate <= 0:
        return 0, 0
    stime = int(getattr(ds, "STIME", 0))
    tstep = int(getattr(ds, "TSTEP", 10000))
    step_sec = (tstep // 10000) * 3600 + ((tstep // 100) % 100) * 60 + (tstep % 100)
    start_sec = (stime // 10000) * 3600 + ((stime // 100) % 100) * 60 + (stime % 100)
    total_sec = start_sec + int(t_idx) * step_sec
    yr = sdate // 1000
    doy = sdate % 1000
    if yr <= 0 or doy <= 0:
        return 0, 0
    dt = datetime(yr, 1, 1) + timedelta(days=doy - 1, seconds=total_sec)
    return dt.year * 1000 + dt.timetuple().tm_yday, dt.hour * 10000 + dt.minute * 100 + dt.second


def _normalize_path_seq(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(p) for p in paths]


class _MultiFileIOAPI:
    """Multi-day IOAPI NetCDF reader with ``240000`` canonicalization and ``INTERP3`` interpolation."""

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        sym_date: bool = False,
    ) -> None:
        import netCDF4

        self.paths = _normalize_path_seq(paths)
        self.datasets = [netCDF4.Dataset(p, "r") for p in self.paths]
        self.variables = set(self.datasets[0].variables.keys())
        self.sym_date = bool(sym_date)
        self.has_time_metadata = (not self.sym_date) and any(
            ("TFLAG" in ds.variables) or hasattr(ds, "SDATE") or hasattr(ds, "STIME")
            for ds in self.datasets
        )
        self.timestamps: list[tuple[int, int]] = []
        self._by_ts: dict[tuple[int, int], tuple[int, int]] = {}
        self._seq: list[tuple[int, int]] = []

        if self.sym_date:
            # CMAQ EMIS_SYM_DATE / STK_EM_SYM_DATE = T: representative-day files carry
            # non-matching Julian dates; concatenate daily 00..23h sequences (keeping 24h on last day).
            n_files = len(self.datasets)
            for ds_idx, ds in enumerate(self.datasets):
                n_t = int(ds.dimensions["TSTEP"].size) if "TSTEP" in ds.dimensions else 1
                n_keep = (n_t - 1) if (n_files > 1 and ds_idx < n_files - 1 and n_t == 25) else n_t
                for lt in range(n_keep):
                    ts = _read_ioapi_jdate_jtime(ds, lt)
                    self.timestamps.append(ts)
                    self._seq.append((ds_idx, lt))
            self._ts_secs = np.arange(len(self._seq), dtype=np.float64)
            return

        for ds_idx, ds in enumerate(self.datasets):
            n_t = int(ds.dimensions["TSTEP"].size) if "TSTEP" in ds.dimensions else 1
            for lt in range(n_t):
                ts = _read_ioapi_jdate_jtime(ds, lt)
                # Deduplicate overlapping 00:00:00 (including canonicalized 240000) boundary
                # timestamps across consecutive daily files, preferring the newer day's file.
                if ts in self._by_ts and self._by_ts[ts][0] != ds_idx:
                    prev_pos = self.timestamps.index(ts)
                    self._seq[prev_pos] = (ds_idx, lt)
                    self._by_ts[ts] = (ds_idx, lt)
                else:
                    self.timestamps.append(ts)
                    self._seq.append((ds_idx, lt))
                    if ts not in self._by_ts:
                        self._by_ts[ts] = (ds_idx, lt)

        if all(jd <= 0 for jd, _ in self.timestamps):
            self.has_time_metadata = False

        self._ts_secs = np.array(
            [_ioapi_to_epoch_seconds(jd, jt) for jd, jt in self.timestamps],
            dtype=np.float64,
        )
        # Ensure chronological ordering for searchsorted interpolation
        if len(self._ts_secs) > 1 and np.any(np.diff(self._ts_secs) < 0.0):
            order = np.argsort(self._ts_secs, kind="stable")
            self._ts_secs = self._ts_secs[order]
            self.timestamps = [self.timestamps[i] for i in order]
            self._seq = [self._seq[i] for i in order]

    def __len__(self) -> int:
        return len(self._seq)

    def resolve_interp(
        self,
        t_idx: int,
        target_ts: tuple[int, int] | None = None,
    ) -> tuple[tuple[object, int], tuple[object, int] | None, float]:
        """Resolve exact frame or linear ``INTERP3`` bracketing frames ``(lo, hi, weight_hi)``.

        Raises ``ValueError`` if ``target_ts`` falls outside the time range of a
        time-varying multi-step file (preventing silent timestep misalignment).
        """
        if len(self._seq) == 1:
            ds_idx, lt = self._seq[0]
            return (self.datasets[ds_idx], lt), None, 0.0

        if target_ts is None or not self.has_time_metadata:
            if t_idx < 0 or t_idx >= len(self._seq):
                raise ValueError(
                    f"Timestep index {t_idx} out of range [0, {len(self._seq) - 1}] for {self.paths[0]}"
                )
            ds_idx, lt = self._seq[t_idx]
            return (self.datasets[ds_idx], lt), None, 0.0

        can_ts = _canonicalize_ioapi_timestamp(target_ts[0], target_ts[1])
        if can_ts in self._by_ts:
            ds_idx, lt = self._by_ts[can_ts]
            return (self.datasets[ds_idx], lt), None, 0.0

        t_sec = _ioapi_to_epoch_seconds(can_ts[0], can_ts[1])
        if t_sec < self._ts_secs[0] or t_sec > self._ts_secs[-1]:
            raise ValueError(
                f"Target timestamp {can_ts} is outside file time range "
                f"[{self.timestamps[0]}, {self.timestamps[-1]}] for {self.paths[0]}"
            )
        hi_pos = int(np.searchsorted(self._ts_secs, t_sec, side="left"))
        lo_pos = hi_pos - 1
        t_lo = self._ts_secs[lo_pos]
        t_hi = self._ts_secs[hi_pos]
        w_hi = (t_sec - t_lo) / (t_hi - t_lo) if t_hi > t_lo else 0.0
        lo_ds, lo_lt = self._seq[lo_pos]
        hi_ds, hi_lt = self._seq[hi_pos]
        return (self.datasets[lo_ds], lo_lt), (self.datasets[hi_ds], hi_lt), float(w_hi)

    def read(self, var_name: str, t_idx: int, target_ts: tuple[int, int] | None = None) -> np.ndarray:
        (ds_lo, lt_lo), hi_ref, w_hi = self.resolve_interp(t_idx, target_ts)
        arr_lo = _read_nc_var(ds_lo, var_name, lt_lo)
        if hi_ref is None or w_hi == 0.0:
            return arr_lo
        ds_hi, lt_hi = hi_ref
        arr_hi = _read_nc_var(ds_hi, var_name, lt_hi)
        return (1.0 - w_hi) * arr_lo + w_hi * arr_hi

    def read_stacked_species(
        self,
        species_names: Sequence[str],
        t_idx: int,
        target_ts: tuple[int, int] | None,
        spatial_shape: tuple[int, ...],
        *,
        floor: float = 1.0e-30,
    ) -> np.ndarray:
        (ds_lo, lt_lo), hi_ref, w_hi = self.resolve_interp(t_idx, target_ts)
        arr_lo = _stack_species_nc(ds_lo, species_names, lt_lo, spatial_shape, floor=floor)
        if hi_ref is None or w_hi == 0.0:
            return arr_lo
        ds_hi, lt_hi = hi_ref
        arr_hi = _stack_species_nc(ds_hi, species_names, lt_hi, spatial_shape, floor=floor)
        return (1.0 - w_hi) * arr_lo + w_hi * arr_hi

    def resolve_dataset_idx(
        self,
        t_idx: int,
        target_ts: tuple[int, int] | None = None,
    ) -> tuple[int, int, tuple[int, int] | None, float]:
        """Like :meth:`resolve_interp` but returns ``(lo_ds_idx, lo_lt, (hi_ds_idx, hi_lt)|None, w_hi)``."""
        (ds_lo, lt_lo), hi_ref, w_hi = self.resolve_interp(t_idx, target_ts)
        lo_idx = self.datasets.index(ds_lo)
        if hi_ref is None or w_hi == 0.0:
            return lo_idx, lt_lo, None, 0.0
        ds_hi, lt_hi = hi_ref
        return lo_idx, lt_lo, (self.datasets.index(ds_hi), lt_hi), w_hi

    def var_units(self, var_name: str) -> str:
        if var_name not in self.datasets[0].variables:
            return ""
        return str(getattr(self.datasets[0].variables[var_name], "units", "")).strip()

    def close(self) -> None:
        for ds in self.datasets:
            ds.close()


_DESID_AVO: float = 6.0221367e23  # exact CMAQ desid_util.F L393


def parse_emis_units(units_str: str) -> tuple[str, float, bool]:
    """Port of CMAQ ``desid_util.F`` ``CHECK_EMIS_UNITS`` + ``CHECK_UNIT_DENOMINATOR``.

    Parses SMOKE / IOAPI emission unit strings (e.g. ``'moles/s'``, ``'grams/s'``,
    ``'g s-1'``, ``'g/sec'``, ``'kg/hr'``, ``'g/m2/s'``, ``'molecules/cm2/s'``)
    into canonical CMAQ rates ``[mol s^-1]`` (``basis='MOLE'``) or ``[g s^-1]``
    (``basis='MASS'``), plus a flag indicating per-area flux units (requiring
    multiplication by grid cell area ``dx1 * dx2 [m^2]``).

    Args:
        units_str: Raw NetCDF variable ``units`` attribute string.

    Returns:
        Tuple ``(basis, conv, is_area)`` where ``basis`` is ``'MOLE'``, ``'MASS'``,
        or ``'UNKNOWN'``; ``conv`` converts raw units to ``mol/s`` or ``g/s`` (or
        per ``m^2`` when ``is_area=True``).
    """
    u = str(units_str).strip().upper()
    if not u:
        return "UNKNOWN", 1.0, False

    # Tokenize on '/' and whitespace so both 'g/m2/s', 'g m-2 s-1', and mixed 'g m-2 / s' parse cleanly
    tokens = [tok for tok in re.split(r"[/\s]+", u) if tok]
    if len(tokens) < 2 or len(tokens) > 3:
        return "UNKNOWN", 1.0, False

    numer = tokens[0]
    denom_tokens = tokens[1:]

    # Numerator matching (desid_util.F L423-488; molecules checked before mole)
    conv = 1.0
    if numer in ("MOLECULE", "MOLECULES", "MOLEC", "MOLECS"):
        basis, conv = "MOLE", 1.0 / _DESID_AVO
    elif numer in ("MOLE", "MOLES", "MOL"):
        basis, conv = "MOLE", 1.0
    elif numer in ("KMOLE", "KMOLES", "KMOL"):
        basis, conv = "MOLE", 1000.0
    elif numer in ("MMOLE", "MMOLES", "MMOL"):
        basis, conv = "MOLE", 1.0e-3
    elif numer in ("UMOLE", "UMOLES", "UMOL"):
        basis, conv = "MOLE", 1.0e-6
    elif numer in ("GRAM", "GRAMS", "G", "GM", "GMS", "GS"):
        basis, conv = "MASS", 1.0
    elif numer in ("KGRAM", "KGRAMS", "KG", "KGM", "KGMS", "KGS"):
        basis, conv = "MASS", 1000.0
    elif numer in ("MGRAM", "MGRAMS", "MG", "MGM", "MGMS", "MGS"):
        basis, conv = "MASS", 1.0e-3
    elif numer in ("UGRAM", "UGRAMS", "UG", "UGM", "UGMS", "UGS"):
        basis, conv = "MASS", 1.0e-6
    elif numer in ("NGRAM", "NGRAMS", "NG", "NGM", "NGMS", "NGS"):
        basis, conv = "MASS", 1.0e-9
    else:
        return "UNKNOWN", 1.0, False

    is_area = False
    has_time = False
    for tok in denom_tokens:
        if tok in ("S", "S-1", "S^-1", "SEC", "SEC-1", "SECOND", "SECOND-1", "SECONDS", "SECONDS-1"):
            has_time = True
        elif tok in ("H", "H-1", "HR", "HR-1", "HRS", "HRS-1", "HOUR", "HOUR-1", "HOURS", "HOURS-1"):
            conv /= 3600.0
            has_time = True
        elif tok in ("M", "M-1", "MIN", "MIN-1", "MINUTE", "MINUTE-1", "MINUTES", "MINUTES-1"):
            conv /= 60.0
            has_time = True
        elif tok in (
            "M2", "M-2", "M^2", "M^-2", "METER2", "METER-2", "METER^2", "METER^-2",
            "METERS2", "METERS-2", "METERS^2", "METERS^-2",
        ):
            is_area = True
        elif tok in (
            "KM2", "KM-2", "KM^2", "KM^-2", "KILOMETER2", "KILOMETER-2", "KILOMETER^2", "KILOMETER^-2",
            "KILOMETERS2", "KILOMETERS-2", "KILOMETERS^2", "KILOMETERS^-2",
        ):
            conv /= 1.0e6
            is_area = True
        elif tok in (
            "CM2", "CM-2", "CM^2", "CM^-2", "CENTIMETER2", "CENTIMETER-2", "CENTIMETER^2", "CENTIMETER^-2",
            "CENTIMETERS2", "CENTIMETERS-2", "CENTIMETERS^2", "CENTIMETERS^-2",
        ):
            conv /= 1.0e-4
            is_area = True
        elif tok in (
            "MI2", "MI-2", "MI^2", "MI^-2", "MILE2", "MILE-2", "MILE^2", "MILE^-2",
            "MILES2", "MILES-2", "MILES^2", "MILES^-2",
        ):
            conv /= 2.59e6
            is_area = True
        elif tok in (
            "HA", "HA-1", "HA^1", "HA^-1", "HECTARE", "HECTARE-1", "HECTARE^1", "HECTARE^-1",
            "HECTARES", "HECTARES-1", "HECTARES^1", "HECTARES^-1",
        ):
            conv /= 10000.0
            is_area = True
        else:
            return "UNKNOWN", 1.0, False

    if not has_time:
        return "UNKNOWN", 1.0, False
    return basis, conv, is_area


@dataclass(frozen=True)
class DesidRule:
    """Single CMAQ DESID scaling rule parsed from ``CMAQ_Chem_Control_*.nml``."""

    region: str
    stream: str
    emis_var: str
    cmaq_spc: str
    phase_mode: str  # 'GAS', 'FINE', 'COARSE', 'ACC', 'UNITY'
    scale: float
    basis: str  # 'UNIT', 'MASS', 'MOLE'
    op: str  # 'a' (add), 'o' (overwrite), 'm' (multiply)


def parse_species_mw_nml(nml_path: Path | str) -> dict[str, float]:
    """Parse species molecular weights ``[g mol^-1]`` from ``GC_*.nml`` or ``NR_*.nml``."""
    out: dict[str, float] = {}
    for raw in Path(nml_path).read_text().splitlines():
        s = raw.strip()
        if not s.startswith("'"):
            continue
        tokens = [t.strip() for t in s.rstrip(",").split(",")]
        if len(tokens) >= 2:
            spc = tokens[0].strip("'\" ").upper()
            out[spc] = float(tokens[1].replace("D", "E").replace("d", "e"))
    return out


def parse_desid_rules(
    desid_nml_path: str | Path = DEFAULT_DESID_NML_PATH,
) -> list[DesidRule]:
    """Parse ``Desid_Rules_nml`` entries from ``CMAQ_Chem_Control_*.nml``."""
    lines = Path(desid_nml_path).read_text().splitlines()
    in_block = False
    found_block = False
    rules: list[DesidRule] = []
    for raw in lines:
        line = raw.split("!", 1)[0].strip()
        if not in_block:
            if re.search(r"Desid_Rules_nml\s*=", line, flags=re.IGNORECASE):
                in_block = True
                found_block = True
            continue
        if not line:
            continue
        if line == "/":
            break
        if not line.startswith("'"):
            continue
        tokens = [t.strip() for t in line.rstrip(",").split(",")]
        if len(tokens) < 8:
            continue
        rules.append(
            DesidRule(
                region=tokens[0].strip("'\" ").upper(),
                stream=tokens[1].strip("'\" ").upper(),
                emis_var=tokens[2].strip("'\" ").upper(),
                cmaq_spc=tokens[3].strip("'\" ").upper(),
                phase_mode=tokens[4].strip("'\" ").upper(),
                scale=float(tokens[5].replace("D", "E").replace("d", "e")),
                basis=tokens[6].strip("'\" ").upper(),
                op=tokens[7].strip("'\" ").lower(),
            )
        )
    if not found_block:
        raise ValueError(f"Could not find Desid_Rules_nml block in {desid_nml_path}")
    return rules


def _stream_matches(rule_stream: str, stream_label: str) -> bool:
    rs = rule_stream.upper()
    sl = stream_label.upper()
    return rs == "ALL" or rs == sl


def convert_aero_emis_to_conc_rate(
    emis_mass_g_s: np.ndarray,
    emis_num_s: np.ndarray,
    emis_srf_m2_s: np.ndarray,
    rhoj_kg_m2: np.ndarray,
    airdens_kg_m3: np.ndarray,
    dx1: float | np.ndarray,
    dx2: float,
    *,
    x3face: np.ndarray,
) -> AeroState:
    """Convert per-cell aerosol emission rates to ``Met3D.aero_emis`` concentration tendencies.

    Converts:
      - ``emis_mass_g_s [g s^-1]`` -> ``mass [ug m^-3 s^-1]``
      - ``emis_num_s [# s^-1]`` -> ``num [# m^-3 s^-1]``
      - ``emis_srf_m2_s [m^2 s^-1]`` -> ``srf [m^2 m^-3 s^-1]``

    Using CMAQ exact cell air mass ``M_air = rhoj * |dx3| * dx1 * dx2 [kg]`` and
    physical cell volume ``V_phys = M_air / airdens [m^3]`` so dividing by
    ``airdens`` inside ``pack_transport_state`` recovers exact CMAQ mass-conserving
    specific tendencies ``[ug kg_air^-1 s^-1, # kg_air^-1 s^-1, m^2 kg_air^-1 s^-1]``.

    Args:
        emis_mass_g_s: Shape ``(ny, nx, n_aerospc, 3)`` or ``(nl, ny, nx, n_aerospc, 3)`` ``[g s^-1]``.
        emis_num_s: Shape ``(ny, nx, 3)`` or ``(nl, ny, nx, 3)`` ``[# s^-1]``.
        emis_srf_m2_s: Shape ``(ny, nx, 3)`` or ``(nl, ny, nx, 3)`` ``[m^2 s^-1]``.
        rhoj_kg_m2: Air-density Jacobian ``DENSA_J``, shape ``(nz, ny, nx)`` ``[kg m^-2]``.
        airdens_kg_m3: Air density ``DENS``, shape ``(nz, ny, nx)`` ``[kg m^-3]``.
        dx1, dx2: Horizontal grid spacing ``[m]``.
        x3face: Vertical interface coordinates ``VGLVLS``, shape ``(nz + 1,)``.

    Returns:
        :class:`AeroState` with ``float64`` tendencies matching leading shape of inputs.
    """
    ds_arr = np.abs(np.diff(np.asarray(x3face, dtype=np.float64)))
    cell_area = _cell_area_m2(dx1, dx2)
    if emis_mass_g_s.ndim == 4:
        v_phys = (rhoj_kg_m2[0] * ds_arr[0] * cell_area) / airdens_kg_m3[0]
        inv_v = 1.0 / v_phys
        return AeroState(
            mass=jnp.asarray(emis_mass_g_s * 1.0e6 * inv_v[..., None, None], dtype=jnp.float64),
            num=jnp.asarray(emis_num_s * inv_v[..., None], dtype=jnp.float64),
            srf=jnp.asarray(emis_srf_m2_s * inv_v[..., None], dtype=jnp.float64),
        )
    if emis_mass_g_s.ndim == 5:
        nl = emis_mass_g_s.shape[0]
        v_phys = (rhoj_kg_m2[:nl] * ds_arr[:nl, None, None] * cell_area) / airdens_kg_m3[:nl]
        inv_v = 1.0 / v_phys
        return AeroState(
            mass=jnp.asarray(emis_mass_g_s * 1.0e6 * inv_v[..., None, None], dtype=jnp.float64),
            num=jnp.asarray(emis_num_s * inv_v[..., None], dtype=jnp.float64),
            srf=jnp.asarray(emis_srf_m2_s * inv_v[..., None], dtype=jnp.float64),
        )
    raise ValueError(f"Unsupported emis_mass_g_s shape {emis_mass_g_s.shape}")


def apply_desid_and_aero_emis(
    stream_readers: Sequence[tuple[str, _MultiFileIOAPI]],
    t_idx: int,
    target_ts: tuple[int, int] | None,
    *,
    ny: int,
    nx: int,
    dx1: float | np.ndarray,
    dx2: float,
    mech_species: Sequence[str],
    nr_names: Sequence[str],
    aero_table: AeroTable | None,
    rules: Sequence[DesidRule],
    species_mw: Mapping[str, float],
    msfx2: np.ndarray | None = None,
    diag_species_idx: Mapping[str, int] | None = None,
    diag_n_species: int = 0,
    diag_per_stream: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Evaluate CMAQ DESID scaling rules + ``AERO_EMIS.F`` modal splitting across streams.

    Compiles per-stream instructions keyed by ``(cmaq_spc, phase_mode, emis_var)``
    matching CMAQ ``desid_module.F`` (L2400-2486) and ``desid_util.F``
    (``CHECK_EMIS_UNITS``):
      - ``op == 'a'`` adds ``rule.scale`` to the instruction's scale factor.
      - ``op == 'o'`` overwrites the scale factor (not the flux) on matching existing
        instructions (including ``emis_var == 'ALL'``).
      - ``op == 'm'`` multiplies the scale factor only on matching existing instructions
        (respecting specific ``emis_var``).
      - Full unit-string parsing (``grams/s``, ``g s-1``, ``kg/s``, ``moles/hr``,
        per-area ``/m2/s``, etc.) and ``UNIT`` / ``MASS`` / ``MOLE`` basis conversion.

    Returns:
        Tuple ``(gas_mol_s, nr_mol_s, aero_mass_g_s, aero_num_s, aero_srf_m2_s, max_lays)``
        where:
          - ``gas_mol_s``: ``(max_lays, ny, nx, n_spc)`` ``[mol s^-1]``
          - ``nr_mol_s``: ``(max_lays, ny, nx, n_nr)`` ``[mol s^-1]``
          - ``aero_mass_g_s``: ``(max_lays, ny, nx, n_aerospc, 3)`` ``[g s^-1]`` (or ``None``)
          - ``aero_num_s``: ``(max_lays, ny, nx, 3)`` ``[# s^-1]`` (or ``None``)
          - ``aero_srf_m2_s``: ``(max_lays, ny, nx, 3)`` ``[m^2 s^-1]`` (or ``None``)
    """
    gas_idx = {s.upper(): i for i, s in enumerate(mech_species)}
    nr_idx = {s.upper(): i for i, s in enumerate(nr_names)}
    aero_idx = aero_table.species_index if aero_table is not None else {}
    n_spc = len(mech_species)
    n_nr = len(nr_names)
    area_grid = _area_grid_3d(dx1, dx2, msfx2)

    # Determine max vertical emission layers across all streams
    max_lays = 1
    for _, reader in stream_readers:
        ds0 = reader.datasets[0]
        if "LAY" in ds0.dimensions:
            max_lays = max(max_lays, int(ds0.dimensions["LAY"].size))

    gas_total = np.zeros((max_lays, ny, nx, n_spc), dtype=np.float64)
    nr_total = np.zeros((max_lays, ny, nx, n_nr), dtype=np.float64)
    aero_mass_total = (
        np.zeros((max_lays, ny, nx, aero_table.n_aerospc, N_MODE), dtype=np.float64)
        if aero_table is not None
        else None
    )
    aero_num_total = (
        np.zeros((max_lays, ny, nx, N_MODE), dtype=np.float64)
        if aero_table is not None
        else None
    )
    aero_srf_total = (
        np.zeros((max_lays, ny, nx, N_MODE), dtype=np.float64)
        if aero_table is not None
        else None
    )

    present = np.asarray(aero_table.mode_present, dtype=bool) if aero_table is not None else None
    dens_arr = np.asarray(aero_table.density, dtype=np.float64) if aero_table is not None else None
    is_tracer = np.asarray(aero_table.is_tracer, dtype=bool) if aero_table is not None else None

    # Precompute FACNUM and FACSRF per reference distribution (AERO_EMIS.F L239-240)
    facnum_map: dict[str, np.ndarray] = {}
    facsrf_map: dict[str, np.ndarray] = {}
    for ref_key, (split, dgv, sg) in _DESID_AERO_REF.items():
        fn = np.zeros(N_MODE, dtype=np.float64)
        fs = np.zeros(N_MODE, dtype=np.float64)
        for m in range(N_MODE):
            if split[m] > 0.0:
                lnsg = np.log(sg[m])
                fn[m] = np.exp(4.5 * lnsg * lnsg) / (dgv[m] ** 3)
                fs[m] = PI * np.exp(0.5 * lnsg * lnsg) / dgv[m]
        facnum_map[ref_key] = fn
        facsrf_map[ref_key] = fs

    def _basis_factor(
        input_basis: str,
        rule_basis: str,
        emis_var: str,
        tgt_spc: str,
        is_aero_target: bool,
    ) -> float:
        """Convert canonical input (``mol/s`` or ``g/s``) to target (``mol/s`` gas, ``g/s`` aero)."""
        in_b = input_basis
        if in_b == "UNKNOWN":
            in_b = "MASS" if emis_var.startswith("P") else "MOLE"
        mw_tgt = (
            float(aero_table.mw[aero_idx[tgt_spc]])
            if (is_aero_target and aero_table is not None and tgt_spc in aero_idx)
            else species_mw.get(tgt_spc, 1.0)
        )
        mw_src = species_mw.get(emis_var, mw_tgt)

        if not is_aero_target:
            # Target is GAS/NR -> wants [mol/s]
            if in_b == "MASS":
                # g/s -> mol/s: MOLE basis divides by source MW, MASS/UNIT basis by target MW
                if rule_basis == "MOLE":
                    return 1.0 / mw_src
                return 1.0 / mw_tgt
            # Input is MOLE [mol/s]
            if rule_basis == "MASS":
                return mw_src / mw_tgt
            return 1.0
        else:
            # Target is AERO -> wants [g/s]
            if in_b == "MASS":
                if rule_basis == "MOLE":
                    return mw_tgt / mw_src
                return 1.0
            # Input is MOLE [mol/s] (e.g., SULF -> ASO4)
            if rule_basis == "MASS":
                return mw_src
            return mw_tgt

    for stream_label, reader in stream_readers:
        avail_upper = {v.upper(): v for v in reader.variables}
        stream_diag: np.ndarray | None = None
        if diag_per_stream is not None and diag_species_idx is not None and diag_n_species > 0:
            stream_diag = np.zeros((max_lays, diag_n_species), dtype=np.float64)
            diag_per_stream.append(stream_diag)

        # Step 1: Compile per-instruction effective multipliers for this stream.
        # Key: (tgt_spc, phase_mode, emis_var) -> list of (scale, basis) ops reduced to
        # net effective scalar multiplier (in target units per unit canonical input).
        # Because all rules here are region='EVERYWHERE'/'ALL', each instruction's
        # effective multiplier in target units reduces exactly to a single float!
        instr_eff: dict[tuple[str, str, str], float] = {}
        unit_info_cache: dict[str, tuple[str, float, bool]] = {}

        def _get_unit_info(ev: str) -> tuple[str, float, bool]:
            if ev not in unit_info_cache:
                unit_info_cache[ev] = parse_emis_units(reader.var_units(avail_upper[ev]))
            return unit_info_cache[ev]

        for rule in rules:
            if rule.region not in ("EVERYWHERE", "ALL"):
                continue
            if not _stream_matches(rule.stream, stream_label):
                continue

            phase = rule.phase_mode
            tgt = rule.cmaq_spc
            is_gas_tgt = phase == "GAS" and (tgt in gas_idx or tgt in nr_idx)
            is_aero_tgt = (
                aero_table is not None and phase in _DESID_AERO_REF and tgt in aero_idx
            )
            if not is_gas_tgt and not is_aero_tgt:
                continue

            if rule.op == "a":
                if rule.emis_var == "ALL":
                    for k in list(instr_eff.keys()):
                        if k[0] == tgt and k[1] == phase:
                            in_b, _, _ = _get_unit_info(k[2])
                            bf = _basis_factor(in_b, rule.basis, k[2], tgt, is_aero_tgt)
                            instr_eff[k] += rule.scale * bf
                    continue
                if rule.emis_var not in avail_upper:
                    continue
                in_b, _, _ = _get_unit_info(rule.emis_var)
                bf = _basis_factor(in_b, rule.basis, rule.emis_var, tgt, is_aero_tgt)
                key = (tgt, phase, rule.emis_var)
                instr_eff[key] = instr_eff.get(key, 0.0) + rule.scale * bf

            elif rule.op == "o":
                # Overwrite scale factor on matching existing instructions (or create if specific var)
                matched = False
                for k in list(instr_eff.keys()):
                    if k[0] == tgt and k[1] == phase and (
                        rule.emis_var == "ALL" or k[2] == rule.emis_var
                    ):
                        in_b, _, _ = _get_unit_info(k[2])
                        bf = _basis_factor(in_b, rule.basis, k[2], tgt, is_aero_tgt)
                        instr_eff[k] = rule.scale * bf
                        matched = True
                if not matched and rule.emis_var != "ALL" and rule.emis_var in avail_upper:
                    in_b, _, _ = _get_unit_info(rule.emis_var)
                    bf = _basis_factor(in_b, rule.basis, rule.emis_var, tgt, is_aero_tgt)
                    instr_eff[(tgt, phase, rule.emis_var)] = rule.scale * bf

            elif rule.op == "m":
                # Multiply scale factor ONLY on matching (tgt, phase, emis_var) instructions
                for k in list(instr_eff.keys()):
                    if k[0] == tgt and k[1] == phase and (
                        rule.emis_var == "ALL" or k[2] == rule.emis_var
                    ):
                        instr_eff[k] *= rule.scale

        # Step 2: Evaluate active non-zero instructions on this stream's arrays
        raw_cache: dict[str, np.ndarray] = {}
        s_aero: dict[tuple[int, str], np.ndarray] = {}

        def _get_canonical_raw(ev: str) -> np.ndarray:
            if ev not in raw_cache:
                arr = reader.read(avail_upper[ev], t_idx, target_ts)
                if arr.ndim == 2:
                    arr = arr[None, :, :]
                _, u_conv, is_area = _get_unit_info(ev)
                if is_area:
                    raw_cache[ev] = arr * (u_conv * area_grid)
                else:
                    raw_cache[ev] = arr * u_conv if u_conv != 1.0 else arr
            return raw_cache[ev]

        for (tgt, phase, ev), eff_mult in instr_eff.items():
            if eff_mult == 0.0:
                continue
            arr = _get_canonical_raw(ev)
            nl = arr.shape[0]
            contrib = arr * eff_mult
            if phase == "GAS":
                if tgt in gas_idx:
                    gas_total[:nl, :, :, gas_idx[tgt]] += contrib
                    if stream_diag is not None and diag_species_idx is not None:
                        d_idx = diag_species_idx.get(tgt)
                        if d_idx is not None:
                            stream_diag[:nl, d_idx] += np.sum(contrib, axis=(1, 2))
                elif tgt in nr_idx:
                    nr_total[:nl, :, :, nr_idx[tgt]] += contrib
            else:
                ia = aero_idx[tgt]
                akey = (ia, phase)
                if akey not in s_aero:
                    s_aero[akey] = np.zeros((max_lays, ny, nx), dtype=np.float64)
                s_aero[akey][:nl] += contrib

        # Step 3: Modal splitting + Binkowski & Roselle (2003) / AERO_EMIS.F number & surface area
        if aero_table is not None and s_aero:
            assert aero_mass_total is not None and aero_num_total is not None and aero_srf_total is not None
            assert present is not None and dens_arr is not None and is_tracer is not None
            emism3_by_ref: dict[str, np.ndarray] = {}
            for (ia, phase), mass_bulk in s_aero.items():
                split_ref = _DESID_AERO_REF[phase][0]
                mode_splits = [0.0, 0.0, 0.0]
                if phase == "FINE":
                    # AERO_EMIS.F L271-284: lump missing Aitken split into Accumulation mode
                    carry = 0.0
                    for m in (0, 1):
                        if not present[ia, m]:
                            carry += split_ref[m]
                        else:
                            mode_splits[m] = split_ref[m] + carry
                            carry = 0.0
                else:
                    for m in range(N_MODE):
                        if present[ia, m]:
                            mode_splits[m] = split_ref[m]

                if phase not in emism3_by_ref:
                    emism3_by_ref[phase] = np.zeros((max_lays, ny, nx, N_MODE), dtype=np.float64)
                dens_fac = 1.0e-3 * F6PI / dens_arr[ia]  # [m^3 g^-1] (AERO_EMIS.F L485, L498)
                for m in range(N_MODE):
                    if mode_splits[m] > 0.0:
                        m_g_s = mass_bulk * mode_splits[m]
                        aero_mass_total[..., ia, m] += m_g_s
                        if not is_tracer[ia]:
                            emism3_by_ref[phase][..., m] += m_g_s * dens_fac

            for phase, emism3 in emism3_by_ref.items():
                fn = facnum_map[phase]
                fs = facsrf_map[phase]
                aero_num_total += emism3 * fn[None, None, None, :]
                aero_srf_total += emism3 * fs[None, None, None, :]

    return gas_total, nr_total, aero_mass_total, aero_num_total, aero_srf_total, max_lays


@dataclass(frozen=True)
class _StackGroupCache:
    """Cached in-domain stack parameters for one ``stack_groups`` NetCDF file."""

    src_idx: np.ndarray  # (n_in,) int64
    col_0: np.ndarray  # (n_in,) int64
    row_0: np.ndarray  # (n_in,) int64
    cell_flat: np.ndarray  # (n_in,) int64 = row_0 * nx + col_0
    stkht: np.ndarray  # (n_in,) [m]
    stkdm: np.ndarray  # (n_in,) [m]
    stktk: np.ndarray  # (n_in,) [K]
    stkve: np.ndarray  # (n_in,) [m s^-1]
    acres: np.ndarray | None  # (n_in,) [acres/day] for fires
    fire_flag: bool


class _PointStreamReader:
    """Multi-day inline point-source stream pairing ``stack_groups`` with ``inln_mole`` files."""

    def __init__(
        self,
        label: str,
        stack_groups_paths: str | Path | Sequence[str | Path],
        inln_emis_paths: str | Path | Sequence[str | Path],
        *,
        xorig: float,
        yorig: float,
        xcell: float,
        ycell: float,
        nx: int,
        ny: int,
    ) -> None:
        import netCDF4

        self.label = str(label).upper()
        self.sg_paths = _normalize_path_seq(stack_groups_paths)
        # Match CMAQ run_cctm_Bench_2022_12SE1.csh STK_EM_SYM_DATE_001..011 = T
        self.inln_reader = _MultiFileIOAPI(inln_emis_paths, sym_date=True)
        self.fire_flag = "HFLUX" in {v.upper() for v in self.inln_reader.variables}

        # Pre-filter in-domain stacks for each stack_groups file once
        self.sg_caches: list[_StackGroupCache] = []
        for sgp in self.sg_paths:
            with netCDF4.Dataset(sgp, "r") as dsg:
                avail = {v.upper(): v for v in dsg.variables.keys()}

                def _read_1d(name_u: str) -> np.ndarray | None:
                    if name_u not in avail:
                        return None
                    arr = np.asarray(dsg.variables[avail[name_u]][0], dtype=np.float64)
                    return arr.ravel()

                xloca = _read_1d("XLOCA")
                yloca = _read_1d("YLOCA")
                col_1 = _read_1d("COL")
                row_1 = _read_1d("ROW")
                src_idx, col_0, row_0 = map_stacks_to_grid(
                    xloca,
                    yloca,
                    xorig=xorig,
                    yorig=yorig,
                    xcell=xcell,
                    ycell=ycell,
                    nx=nx,
                    ny=ny,
                    col_1based=col_1,
                    row_1based=row_1,
                )
                n_in = len(src_idx)

                def _slice_param(name_u: str, default: float = 0.0) -> np.ndarray:
                    raw = _read_1d(name_u)
                    if raw is None or n_in == 0:
                        return np.full((n_in,), default, dtype=np.float64)
                    return raw[src_idx]

                acres_raw = _read_1d("ACRESBURNED")
                acres = (
                    acres_raw[src_idx]
                    if (acres_raw is not None and n_in > 0)
                    else (np.zeros((n_in,), dtype=np.float64) if acres_raw is not None else None)
                )
                is_fire = self.fire_flag or (acres_raw is not None)
                self.sg_caches.append(
                    _StackGroupCache(
                        src_idx=src_idx,
                        col_0=col_0,
                        row_0=row_0,
                        cell_flat=(row_0 * int(nx) + col_0).astype(np.int64),
                        stkht=_slice_param("STKHT", 0.0),
                        stkdm=_slice_param("STKDM", 0.0),
                        stktk=_slice_param("STKTK", 0.0),
                        stkve=_slice_param("STKVE", 0.0),
                        acres=acres,
                        fire_flag=is_fire,
                    )
                )

    def get_sg_cache(self, ds_idx: int) -> _StackGroupCache:
        if len(self.sg_caches) == 1:
            return self.sg_caches[0]
        return self.sg_caches[min(ds_idx, len(self.sg_caches) - 1)]

    def read_stack_var(
        self,
        var_name: str,
        t_idx: int,
        target_ts: tuple[int, int] | None,
    ) -> tuple[np.ndarray, int]:
        """Read 1D stack array ``(n_in,)`` for active in-domain stacks plus resolved ``ds_idx``."""
        lo_ds, lo_lt, hi_ref, w_hi = self.inln_reader.resolve_dataset_idx(t_idx, target_ts)
        sg = self.get_sg_cache(lo_ds)
        if len(sg.src_idx) == 0:
            return np.zeros((0,), dtype=np.float64), lo_ds
        raw_lo = np.asarray(
            self.inln_reader.datasets[lo_ds].variables[var_name][lo_lt], dtype=np.float64
        ).ravel()
        vals = raw_lo[sg.src_idx]
        if hi_ref is not None and w_hi > 0.0:
            hi_ds, hi_lt = hi_ref
            if hi_ds == lo_ds or len(self.sg_caches) == 1:
                raw_hi = np.asarray(
                    self.inln_reader.datasets[hi_ds].variables[var_name][hi_lt],
                    dtype=np.float64,
                ).ravel()
                if raw_hi.shape == raw_lo.shape:
                    vals = (1.0 - w_hi) * vals + w_hi * raw_hi[sg.src_idx]
        return vals, lo_ds

    def close(self) -> None:
        self.inln_reader.close()


def apply_pt3d_desid_and_aero_emis(
    pt3d_readers: Sequence[_PointStreamReader],
    t_idx: int,
    target_ts: tuple[int, int] | None,
    *,
    ny: int,
    nx: int,
    dx1: float | np.ndarray,
    dx2: float,
    zf: np.ndarray,
    zh: np.ndarray,
    ta: np.ndarray,
    qv: np.ndarray,
    dens: np.ndarray,
    u_cstag: np.ndarray,
    v_cstag: np.ndarray,
    hfx: np.ndarray,
    pbl: np.ndarray,
    temp2: np.ndarray,
    ustar: np.ndarray,
    prsfc: np.ndarray,
    x3face: np.ndarray,
    vgtop: float,
    mech_species: Sequence[str],
    nr_names: Sequence[str],
    aero_table: AeroTable | None,
    rules: Sequence[DesidRule],
    species_mw: Mapping[str, float],
    use_desid: bool = True,
    ipvert: int = 0,
    emlays: int | None = None,
    msfx2: np.ndarray | None = None,
    diag_species_idx: Mapping[str, int] | None = None,
    diag_n_species: int = 0,
    diag_per_stream: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Compute 3D elevated point-source emissions via CMAQ ``PT3D`` + ``DESID`` + ``AERO_EMIS``.

    Runs Briggs plume rise (``preplm`` + ``plmris`` / ``fire_plmris`` + Turner/``plsprd``)
    for every in-domain stack across ``pt3d_readers``, scatters hourly stack emissions
    vertically by ``LFRAC``, and applies exact ``DESID`` rules (including ``PT_*FIRES``
    ``PCVOC = 0`` overrides) and ``AERO_EMIS.F`` modal splitting.

    Returns:
        Tuple ``(gas_mol_s, nr_mol_s, aero_mass_g_s, aero_num_s, aero_srf_m2_s, pt_max_lays)``
        with leading vertical axis ``pt_max_lays`` (``1 <= pt_max_lays <= nz - 1``).
    """
    nz = int(zf.shape[0])
    nl_plume = nz if emlays is None else min(int(emlays), nz)
    # vdiff applies emissions on layers 0 .. nz - 2 (vdiffacmx.F)
    max_store_lays = max(1, min(nl_plume, nz - 1))

    gas_idx = {s.upper(): i for i, s in enumerate(mech_species)}
    nr_idx = {s.upper(): i for i, s in enumerate(nr_names)}
    aero_idx = aero_table.species_index if aero_table is not None else {}
    n_spc = len(mech_species)
    n_nr = len(nr_names)
    area_grid = _area_grid_3d(dx1, dx2, msfx2)

    gas_total = np.zeros((max_store_lays, ny, nx, n_spc), dtype=np.float64)
    nr_total = np.zeros((max_store_lays, ny, nx, n_nr), dtype=np.float64)
    aero_mass_total = (
        np.zeros((max_store_lays, ny, nx, aero_table.n_aerospc, N_MODE), dtype=np.float64)
        if aero_table is not None
        else None
    )
    aero_num_total = (
        np.zeros((max_store_lays, ny, nx, N_MODE), dtype=np.float64)
        if aero_table is not None
        else None
    )
    aero_srf_total = (
        np.zeros((max_store_lays, ny, nx, N_MODE), dtype=np.float64)
        if aero_table is not None
        else None
    )

    present = np.asarray(aero_table.mode_present, dtype=bool) if aero_table is not None else None
    dens_arr = np.asarray(aero_table.density, dtype=np.float64) if aero_table is not None else None
    is_tracer = np.asarray(aero_table.is_tracer, dtype=bool) if aero_table is not None else None

    facnum_map: dict[str, np.ndarray] = {}
    facsrf_map: dict[str, np.ndarray] = {}
    for ref_key, (split, dgv, sg_std) in _DESID_AERO_REF.items():
        fn = np.zeros(N_MODE, dtype=np.float64)
        fs = np.zeros(N_MODE, dtype=np.float64)
        for m in range(N_MODE):
            if split[m] > 0.0:
                lnsg = np.log(sg_std[m])
                fn[m] = np.exp(4.5 * lnsg * lnsg) / (dgv[m] ** 3)
                fs[m] = PI * np.exp(0.5 * lnsg * lnsg) / dgv[m]
        facnum_map[ref_key] = fn
        facsrf_map[ref_key] = fs

    def _basis_factor(
        input_basis: str,
        rule_basis: str,
        emis_var: str,
        tgt_spc: str,
        is_aero_target: bool,
    ) -> float:
        in_b = input_basis
        if in_b == "UNKNOWN":
            in_b = "MASS" if emis_var.startswith("P") else "MOLE"
        mw_tgt = (
            float(aero_table.mw[aero_idx[tgt_spc]])
            if (is_aero_target and aero_table is not None and tgt_spc in aero_idx)
            else species_mw.get(tgt_spc, 1.0)
        )
        mw_src = species_mw.get(emis_var, mw_tgt)
        if not is_aero_target:
            if in_b == "MASS":
                return (1.0 / mw_src) if rule_basis == "MOLE" else (1.0 / mw_tgt)
            return (mw_src / mw_tgt) if rule_basis == "MASS" else 1.0
        if in_b == "MASS":
            return (mw_tgt / mw_src) if rule_basis == "MOLE" else 1.0
        return mw_src if rule_basis == "MASS" else mw_tgt

    highest_active_lay = 1
    n_grid_cells = ny * nx

    for ptr in pt3d_readers:
        stream_diag: np.ndarray | None = None
        if diag_per_stream is not None and diag_species_idx is not None and diag_n_species > 0:
            stream_diag = np.zeros((max_store_lays, diag_n_species), dtype=np.float64)
            diag_per_stream.append(stream_diag)
        lo_ds, _, _, _ = ptr.inln_reader.resolve_dataset_idx(t_idx, target_ts)
        sg = ptr.get_sg_cache(lo_ds)
        if len(sg.src_idx) == 0:
            continue

        avail_upper = {v.upper(): v for v in ptr.inln_reader.variables}
        hflux_arr = None
        if sg.fire_flag and "HFLUX" in avail_upper:
            hflux_arr, _ = ptr.read_stack_var(avail_upper["HFLUX"], t_idx, target_ts)

        lfrac, _, ptlays = compute_pt3d_lfrac_batch(
            col_0=sg.col_0,
            row_0=sg.row_0,
            stkht=sg.stkht,
            stkdm=sg.stkdm,
            stktk=sg.stktk,
            stkve=sg.stkve,
            zf=zf,
            zh=zh,
            ta=ta,
            qv=qv,
            dens=dens,
            u_cstag=u_cstag,
            v_cstag=v_cstag,
            hfx=hfx,
            pbl=pbl,
            temp2=temp2,
            ustar=ustar,
            prsfc=prsfc,
            x3face=x3face,
            vgtop=vgtop,
            fire_flag=sg.fire_flag,
            hflux=hflux_arr,
            acres=sg.acres,
            ipvert=ipvert,
            emlays=nl_plume,
        )
        nl_use = min(ptlays, max_store_lays)
        highest_active_lay = max(highest_active_lay, nl_use)

        # Compile DESID instructions (or direct 1:1 gas/NR mapping if use_desid=False)
        instr_eff: dict[tuple[str, str, str], float] = {}
        unit_info_cache: dict[str, tuple[str, float, bool]] = {}

        def _get_unit_info(ev: str) -> tuple[str, float, bool]:
            if ev not in unit_info_cache:
                unit_info_cache[ev] = parse_emis_units(ptr.inln_reader.var_units(avail_upper[ev]))
            return unit_info_cache[ev]

        if use_desid:
            for rule in rules:
                if rule.region not in ("EVERYWHERE", "ALL"):
                    continue
                if not _stream_matches(rule.stream, ptr.label):
                    continue
                phase = rule.phase_mode
                tgt = rule.cmaq_spc
                is_gas_tgt = phase == "GAS" and (tgt in gas_idx or tgt in nr_idx)
                is_aero_tgt = (
                    aero_table is not None and phase in _DESID_AERO_REF and tgt in aero_idx
                )
                if not is_gas_tgt and not is_aero_tgt:
                    continue
                if rule.op == "a":
                    if rule.emis_var == "ALL":
                        for k in list(instr_eff.keys()):
                            if k[0] == tgt and k[1] == phase:
                                in_b, _, _ = _get_unit_info(k[2])
                                bf = _basis_factor(in_b, rule.basis, k[2], tgt, is_aero_tgt)
                                instr_eff[k] += rule.scale * bf
                        continue
                    if rule.emis_var not in avail_upper or rule.emis_var == "HFLUX":
                        continue
                    in_b, _, _ = _get_unit_info(rule.emis_var)
                    bf = _basis_factor(in_b, rule.basis, rule.emis_var, tgt, is_aero_tgt)
                    key = (tgt, phase, rule.emis_var)
                    instr_eff[key] = instr_eff.get(key, 0.0) + rule.scale * bf
                elif rule.op == "o":
                    matched = False
                    for k in list(instr_eff.keys()):
                        if k[0] == tgt and k[1] == phase and (
                            rule.emis_var == "ALL" or k[2] == rule.emis_var
                        ):
                            in_b, _, _ = _get_unit_info(k[2])
                            bf = _basis_factor(in_b, rule.basis, k[2], tgt, is_aero_tgt)
                            instr_eff[k] = rule.scale * bf
                            matched = True
                    if not matched and rule.emis_var != "ALL" and rule.emis_var in avail_upper:
                        in_b, _, _ = _get_unit_info(rule.emis_var)
                        bf = _basis_factor(in_b, rule.basis, rule.emis_var, tgt, is_aero_tgt)
                        instr_eff[(tgt, phase, rule.emis_var)] = rule.scale * bf
                elif rule.op == "m":
                    for k in list(instr_eff.keys()):
                        if k[0] == tgt and k[1] == phase and (
                            rule.emis_var == "ALL" or k[2] == rule.emis_var
                        ):
                            instr_eff[k] *= rule.scale
        else:
            for spc in mech_species:
                sp_u = spc.upper()
                if sp_u in avail_upper:
                    instr_eff[(sp_u, "GAS", sp_u)] = 1.0
            for spc in nr_names:
                sp_u = spc.upper()
                if sp_u in avail_upper:
                    instr_eff[(sp_u, "GAS", sp_u)] = 1.0

        # Scatter each active emission variable from (n_in,) -> (nl_use, ny, nx) via fast bincount
        grid_cache: dict[str, np.ndarray | None] = {}
        s_aero: dict[tuple[int, str], np.ndarray] = {}

        def _get_gridded_var(ev: str) -> np.ndarray | None:
            if ev not in grid_cache:
                stk_vals, _ = ptr.read_stack_var(avail_upper[ev], t_idx, target_ts)
                nz_idx = np.nonzero(stk_vals != 0.0)[0]
                if nz_idx.size == 0:
                    grid_cache[ev] = None
                    return None
                _, u_conv, is_area = _get_unit_info(ev)
                vals_nz = stk_vals[nz_idx] * u_conv if u_conv != 1.0 else stk_vals[nz_idx]
                cells_nz = sg.cell_flat[nz_idx]
                lf_nz = lfrac[nz_idx, :nl_use]
                out_3d = np.zeros((nl_use, ny, nx), dtype=np.float64)
                for l_i in range(nl_use):
                    w_l = vals_nz * lf_nz[:, l_i]
                    if np.any(w_l != 0.0):
                        out_3d[l_i] = np.bincount(
                            cells_nz, weights=w_l, minlength=n_grid_cells
                        ).reshape(ny, nx)
                if is_area:
                    out_3d = out_3d * area_grid
                grid_cache[ev] = out_3d
            return grid_cache[ev]

        for (tgt, phase, ev), eff_mult in instr_eff.items():
            if eff_mult == 0.0:
                continue
            arr_3d = _get_gridded_var(ev)
            if arr_3d is None:
                continue
            contrib = arr_3d * eff_mult
            if phase == "GAS":
                if tgt in gas_idx:
                    gas_total[:nl_use, :, :, gas_idx[tgt]] += contrib
                    if stream_diag is not None and diag_species_idx is not None:
                        d_idx = diag_species_idx.get(tgt)
                        if d_idx is not None:
                            stream_diag[:nl_use, d_idx] += np.sum(contrib, axis=(1, 2))
                elif tgt in nr_idx:
                    nr_total[:nl_use, :, :, nr_idx[tgt]] += contrib
            else:
                ia = aero_idx[tgt]
                akey = (ia, phase)
                if akey not in s_aero:
                    s_aero[akey] = np.zeros((nl_use, ny, nx), dtype=np.float64)
                s_aero[akey] += contrib

        if aero_table is not None and s_aero:
            assert aero_mass_total is not None and aero_num_total is not None and aero_srf_total is not None
            assert present is not None and dens_arr is not None and is_tracer is not None
            emism3_by_ref: dict[str, np.ndarray] = {}
            for (ia, phase), mass_bulk in s_aero.items():
                split_ref = _DESID_AERO_REF[phase][0]
                mode_splits = [0.0, 0.0, 0.0]
                if phase == "FINE":
                    carry = 0.0
                    for m in (0, 1):
                        if not present[ia, m]:
                            carry += split_ref[m]
                        else:
                            mode_splits[m] = split_ref[m] + carry
                            carry = 0.0
                else:
                    for m in range(N_MODE):
                        if present[ia, m]:
                            mode_splits[m] = split_ref[m]
                if phase not in emism3_by_ref:
                    emism3_by_ref[phase] = np.zeros((nl_use, ny, nx, N_MODE), dtype=np.float64)
                dens_fac = 1.0e-3 * F6PI / dens_arr[ia]
                for m in range(N_MODE):
                    if mode_splits[m] > 0.0:
                        m_g_s = mass_bulk * mode_splits[m]
                        aero_mass_total[:nl_use, ..., ia, m] += m_g_s
                        if not is_tracer[ia]:
                            emism3_by_ref[phase][..., m] += m_g_s * dens_fac
            for phase, emism3 in emism3_by_ref.items():
                fn = facnum_map[phase]
                fs = facsrf_map[phase]
                aero_num_total[:nl_use] += emism3 * fn[None, None, None, :]
                aero_srf_total[:nl_use] += emism3 * fs[None, None, None, :]

    return (
        gas_total[:highest_active_lay],
        nr_total[:highest_active_lay],
        aero_mass_total[:highest_active_lay] if aero_mass_total is not None else None,
        aero_num_total[:highest_active_lay] if aero_num_total is not None else None,
        aero_srf_total[:highest_active_lay] if aero_srf_total is not None else None,
        highest_active_lay,
    )


def _read_lufrac_from_ds(ds, ny: int, nx: int) -> np.ndarray | None:
    """Read ``LUFRAC`` (4D ``(TSTEP, LAY=n_lu, ROW, COL)``) or ``LUFRAC_01..NN`` from a NetCDF file."""
    avail = set(ds.variables.keys())
    if "LUFRAC" in avail:
        arr = np.asarray(ds.variables["LUFRAC"][0], dtype=np.float64)
        if arr.ndim == 3 and arr.shape[1:] == (ny, nx):
            return np.moveaxis(arr, 0, -1)
    lu_vars = sorted(
        (int(m.group(1)), name)
        for name in avail
        if (m := re.fullmatch(r"LUFRAC_(\d+)", name, flags=re.IGNORECASE))
    )
    if lu_vars and len(lu_vars) in (20, 24, 40):
        out = np.zeros((ny, nx, len(lu_vars)), dtype=np.float64)
        for pos, (_, vname) in enumerate(lu_vars):
            out[..., pos] = _read_nc_var(ds, vname, t_idx=0)[0]
        return out
    return None


def _water_fraction_from_lufrac(
    lufrac_3d: np.ndarray | None,
    lwmask_2d: np.ndarray | None,
    seawater_2d: np.ndarray | None,
    ny: int,
    nx: int,
) -> np.ndarray:
    """Compute total cell water fraction (ocean + inland lakes) matching ``PHOTOLYSIS_ALBEDO.F``."""
    if lufrac_3d is not None:
        n_lu = lufrac_3d.shape[-1]
        if n_lu == 40:
            # NLCD40: CMAQ PHOT_OPTICS.dat maps all 1-based cats 17..21 (indices 16..20)
            # (IGBP water, unclassified, fill value, unclassified, NLCD_11 open water) to water
            wf = np.sum(lufrac_3d[..., 16:21], axis=-1)
            return np.clip(wf, 0.0, 1.0)
        if n_lu == 20:
            return np.clip(lufrac_3d[..., 16], 0.0, 1.0)
        if n_lu == 24:
            return np.clip(lufrac_3d[..., 15], 0.0, 1.0)
    if lwmask_2d is not None:
        wf = np.where(np.rint(lwmask_2d) == 0.0, 1.0, 0.0)
        if seawater_2d is not None:
            wf = np.maximum(wf, seawater_2d)
        return np.clip(wf, 0.0, 1.0)
    if seawater_2d is not None:
        return np.clip(seawater_2d, 0.0, 1.0)
    return np.zeros((ny, nx), dtype=np.float64)


def _read_beis_norm_emis(
    path: str | Path, ny: int, nx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read normalized BVOC ``(ny, nx, 34) [g hr^-1]`` and soil NO ``(ny, nx) [gN hr^-1]`` from ``BEIS_NORM_EMIS``.

    Returns:
        Tuple ``(avg_s, avg_w, growagno, ngrowagno, nonagno)``. Missing soil NO
        variables default cleanly to zero (for minimal synthetic test files).
    """
    import netCDF4

    avg_s = np.zeros((ny, nx, len(BEIS4_BVOC_TYPES)), dtype=np.float64)
    avg_w = np.zeros((ny, nx, len(BEIS4_BVOC_TYPES)), dtype=np.float64)
    growagno = np.zeros((ny, nx), dtype=np.float64)
    ngrowagno = np.zeros((ny, nx), dtype=np.float64)
    nonagno = np.zeros((ny, nx), dtype=np.float64)
    with netCDF4.Dataset(path, "r") as ds:
        avail_upper = {v.upper(): v for v in ds.variables.keys()}
        for k, btype in enumerate(BEIS4_BVOC_TYPES):
            for suffix, dst in (("S", avg_s), ("W", avg_w)):
                # CMAQ centralized_io_module.F L5358: 'AVG_' // TRIM(BIOTYPES(J)) // SEASON(I)
                for cand in (f"AVG_{btype}{suffix}", f"AVG_{btype}_{suffix}"):
                    if cand in avail_upper:
                        arr = _read_nc_var(ds, avail_upper[cand], t_idx=0)
                        dst[..., k] = arr[0] if arr.ndim == 3 else arr
                        break
        # CMAQ centralized_io_module.F L5401-5475: soil NO normalized emission factors [gN/hr]
        for cands, dst_no in (
            (("AVG_NOAG_GROW", "NOAG_GROW"), growagno),
            (("AVG_NOAG_NONGROW", "AVG_NOAG_NONGROWNB3", "NOAG_NONGROW"), ngrowagno),
            (("AVG_NONONAG", "NONONAG"), nonagno),
        ):
            for cand in cands:
                if cand in avail_upper:
                    arr = _read_nc_var(ds, avail_upper[cand], t_idx=0)
                    dst_no[...] = arr[0] if arr.ndim == 3 else arr
                    break
    return avg_s, avg_w, growagno, ngrowagno, nonagno


def _read_beis_soilinp(
    path: str | Path, ny: int, nx: int, *, start_hour: int = 0
) -> SoilNoState:
    """Read CMAQ ``BEIS_SOILINP``/``BEIS_SOILOUT`` NetCDF or CMAQ-JAX ``beis_soilout.npz``."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p) as data:
            rain_24 = np.asarray(data["rainfall_24h"], dtype=np.float64)
            ptype = np.asarray(data["ptype"], dtype=np.int32)
            pulse_sec = np.asarray(data["pulse_sec"], dtype=np.int64)
            if rain_24.shape != (MXRHRS, ny, nx) or ptype.shape != (ny, nx) or pulse_sec.shape != (ny, nx):
                raise ValueError(
                    f"BEIS soil state .npz {p} shape mismatch: rainfall_24h={rain_24.shape}, "
                    f"ptype={ptype.shape}, pulse_sec={pulse_sec.shape}, expected ({MXRHRS}, {ny}, {nx}) / ({ny}, {nx})."
                )
            st = init_soil_no_state(
                (ny, nx),
                new_start=False,
                start_hour=start_hour,
                rainfall_24h=rain_24,
                ptype=ptype,
                pulse_sec=pulse_sec,
            )
            if "rain_idx" in data or "hours_recorded" in data:
                r_idx = int(np.asarray(data["rain_idx"]).item()) if "rain_idx" in data else st.rain_idx
                h_rec = (
                    int(np.asarray(data["hours_recorded"]).item())
                    if "hours_recorded" in data
                    else st.hours_recorded
                )
                return SoilNoState(
                    rainfall_24h=st.rainfall_24h,
                    ptype=st.ptype,
                    pulse_sec=st.pulse_sec,
                    rain_idx=r_idx,
                    hours_recorded=h_rec,
                    new_start=bool(h_rec < MXRHRS),
                )
            return st

    import netCDF4

    rain_24 = np.zeros((MXRHRS, ny, nx), dtype=np.float64)
    ptype = np.zeros((ny, nx), dtype=np.int32)
    pulse_sec = np.zeros((ny, nx), dtype=np.int64)
    with netCDF4.Dataset(p, "r") as ds:
        avail_upper = {v.upper(): v for v in ds.variables.keys()}
        if "PTYPE" in avail_upper:
            arr = _read_nc_var(ds, avail_upper["PTYPE"], t_idx=0)
            ptype = np.rint(arr[0] if arr.ndim == 3 else arr).astype(np.int32)
        if "PULSEDATE" in avail_upper and "PULSETIME" in avail_upper:
            pd_raw = _read_nc_var(ds, avail_upper["PULSEDATE"], t_idx=0)
            pt_raw = _read_nc_var(ds, avail_upper["PULSETIME"], t_idx=0)
            pd_2d = np.rint(pd_raw[0] if pd_raw.ndim == 3 else pd_raw).astype(np.int64)
            pt_2d = np.rint(pt_raw[0] if pt_raw.ndim == 3 else pt_raw).astype(np.int64)
            # Vectorize over unique (jdate, jtime) pairs present on the grid
            pairs = np.stack([pd_2d.ravel(), pt_2d.ravel()], axis=-1)
            uniq_pairs, inv = np.unique(pairs, axis=0, return_inverse=True)
            uniq_secs = np.array(
                [ioapi_to_epoch_sec(int(d), int(tm)) for d, tm in uniq_pairs],
                dtype=np.int64,
            )
            pulse_sec = uniq_secs[inv].reshape(ny, nx)
        for h in range(MXRHRS):
            vname = f"RAINFALL{h + 1:02d}"
            if vname in avail_upper:
                arr = _read_nc_var(ds, avail_upper[vname], t_idx=0)
                rain_24[h] = arr[0] if arr.ndim == 3 else arr
    return init_soil_no_state(
        (ny, nx),
        new_start=False,
        start_hour=start_hour,
        rainfall_24h=rain_24,
        ptype=ptype,
        pulse_sec=pulse_sec,
    )


def save_beis_soilout_npz(
    path: str | Path,
    soil_state: SoilNoState,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Save end-of-bundle BEIS4 :class:`SoilNoState` to ``beis_soilout.npz`` for day-to-day chaining."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "rainfall_24h": np.asarray(soil_state.rainfall_24h, dtype=np.float64),
        "ptype": np.asarray(soil_state.ptype, dtype=np.int32),
        "pulse_sec": np.asarray(soil_state.pulse_sec, dtype=np.int64),
        "rain_idx": np.asarray(int(soil_state.rain_idx), dtype=np.int32),
        "hours_recorded": np.asarray(int(soil_state.hours_recorded), dtype=np.int32),
    }
    if metadata is not None:
        payload["_meta_json"] = np.asarray(json.dumps(dict(metadata), sort_keys=True))
    np.savez(out_path, **payload)
    return out_path


def write_beis_soilout_netcdf(
    path: str | Path,
    soil_state: SoilNoState,
    *,
    crs_meta: Mapping[str, object] | None = None,
    jdate: int = 0,
    jtime: int = 0,
) -> Path:
    """Write a CMAQ-compatible IOAPI ``BEIS_SOILOUT`` NetCDF file from :class:`SoilNoState`."""
    import netCDF4

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rain_24 = np.asarray(soil_state.rainfall_24h, dtype=np.float32)
    ptype = np.asarray(soil_state.ptype, dtype=np.int32)
    pulse_sec = np.asarray(soil_state.pulse_sec, dtype=np.int64)
    _, ny, nx = rain_24.shape

    uniq_secs, inv = np.unique(pulse_sec.ravel(), return_inverse=True)
    uniq_jd = np.zeros(len(uniq_secs), dtype=np.int32)
    uniq_jt = np.zeros(len(uniq_secs), dtype=np.int32)
    for idx_u, sec_val in enumerate(uniq_secs):
        jd_u, jt_u = epoch_sec_to_ioapi(int(sec_val))
        uniq_jd[idx_u] = jd_u
        uniq_jt[idx_u] = jt_u
    pdate_2d = uniq_jd[inv].reshape(ny, nx)
    ptime_2d = uniq_jt[inv].reshape(ny, nx)

    var_names = [f"RAINFALL{h + 1:02d}" for h in range(MXRHRS)] + [
        "PTYPE",
        "PULSEDATE",
        "PULSETIME",
    ]
    n_vars = len(var_names)

    with netCDF4.Dataset(out_path, "w", format="NETCDF4_CLASSIC") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("DATE-TIME", 2)
        ds.createDimension("LAY", 1)
        ds.createDimension("VAR", n_vars)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)

        ds.FTYPE = np.int32(1)
        ds.SDATE = np.int32(int(jdate))
        ds.STIME = np.int32(int(jtime))
        ds.TSTEP = np.int32(10000)
        ds.NTHIK = np.int32(1)
        ds.NCOLS = np.int32(nx)
        ds.NROWS = np.int32(ny)
        ds.NLAYS = np.int32(1)
        ds.NVARS = np.int32(n_vars)
        if crs_meta is not None:
            for k, attr in (
                ("gdtyp", "GDTYP"),
                ("vgtyp", "VGTYP"),
            ):
                if k in crs_meta and crs_meta[k] is not None:
                    setattr(ds, attr, np.int32(int(crs_meta[k])))
            for k, attr in (
                ("p_alp", "P_ALP"),
                ("p_bet", "P_BET"),
                ("p_gam", "P_GAM"),
                ("xcent", "XCENT"),
                ("ycent", "YCENT"),
                ("xorig", "XORIG"),
                ("yorig", "YORIG"),
                ("xcell", "XCELL"),
                ("ycell", "YCELL"),
                ("vgtop", "VGTOP"),
            ):
                if k in crs_meta and crs_meta[k] is not None:
                    setattr(ds, attr, np.float64(float(crs_meta[k])))
            if "gdnam" in crs_meta and crs_meta["gdnam"]:
                ds.GDNAM = f"{str(crs_meta['gdnam']):<16}"[:16]
        setattr(ds, "VAR-LIST", "".join(f"{v:<16}" for v in var_names))
        ds.FILEDESC = "CMAQ-JAX BEIS4 soil NO restart state (BEIS_SOILOUT)"

        tf = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
        tf.units = "<YYYYDDD,HHMMSS>"
        tf.long_name = "TFLAG"
        tf.var_desc = "Timestep-valid flags:  (1) YYYYDDD or (2) HHMMSS"
        tf[0, :, 0] = int(jdate)
        tf[0, :, 1] = int(jtime)

        for h in range(MXRHRS):
            v = ds.createVariable(f"RAINFALL{h + 1:02d}", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = "cm"
            v.long_name = f"RAINFALL{h + 1:02d}"
            v.var_desc = f"Hourly rainfall slot {h + 1:02d} (RN+RC)"
            v[0, 0, :, :] = rain_24[h]

        v_pt = ds.createVariable("PTYPE", "i4", ("TSTEP", "LAY", "ROW", "COL"))
        v_pt.units = "1"
        v_pt.long_name = "PTYPE"
        v_pt.var_desc = "BEIS4 YL95 rainfall pulse type (0..3)"
        v_pt[0, 0, :, :] = ptype

        v_pd = ds.createVariable("PULSEDATE", "i4", ("TSTEP", "LAY", "ROW", "COL"))
        v_pd.units = "YYYYDDD"
        v_pd.long_name = "PULSEDATE"
        v_pd.var_desc = "Pulse start Julian date YYYYDDD"
        v_pd[0, 0, :, :] = pdate_2d

        v_ptm = ds.createVariable("PULSETIME", "i4", ("TSTEP", "LAY", "ROW", "COL"))
        v_ptm.units = "HHMMSS"
        v_ptm.long_name = "PULSETIME"
        v_ptm.var_desc = "Pulse start UTC time HHMMSS"
        v_ptm[0, 0, :, :] = ptime_2d

    return out_path


def _read_aero_bcon_nc(
    ds_bcon,
    aero_table: AeroTable,
    t_idx: int,
    nz: int,
    ny: int,
    nx: int,
) -> AeroBcon:
    """Unpack IOAPI ``BCON`` ``PERIM`` modal aerosol variables into :class:`AeroBcon`."""
    perim_len = 2 * nx + 2 * ny + 4
    available = set(ds_bcon.variables.keys())
    present = np.asarray(aero_table.mode_present, dtype=bool)

    mass_perim = np.broadcast_to(
        np.where(present, CONMIN, 0.0)[None, None, :, :],
        (nz, perim_len, aero_table.n_aerospc, N_MODE),
    ).astype(np.float64).copy()
    for i in range(aero_table.n_aerospc):
        for m in range(N_MODE):
            if not present[i, m]:
                continue
            vname = aero_table.modal_name(i, m)
            if vname in available:
                mass_perim[:, :, i, m] = np.asarray(ds_bcon.variables[vname][t_idx], dtype=np.float64)

    num_perim = np.full((nz, perim_len, N_MODE), CONMIN, dtype=np.float64)
    srf_perim = np.full((nz, perim_len, N_MODE), CONMIN * PI, dtype=np.float64)
    for m, (n_var, s_var) in enumerate(
        zip(("NUMATKN", "NUMACC", "NUMCOR"), ("SRFATKN", "SRFACC", "SRFCOR"))
    ):
        if n_var in available:
            num_perim[:, :, m] = np.asarray(ds_bcon.variables[n_var][t_idx], dtype=np.float64)
        if s_var in available:
            srf_perim[:, :, m] = np.asarray(ds_bcon.variables[s_var][t_idx], dtype=np.float64)

    # Flatten (n_aerospc, 3) to unpack with unpack_ioapi_bcon_perim, then restore
    ms, me, mn, mw = unpack_ioapi_bcon_perim(
        mass_perim.reshape(nz, perim_len, aero_table.n_aerospc * N_MODE), ny=ny, nx=nx
    )
    ns, ne, nn, nw = unpack_ioapi_bcon_perim(num_perim, ny=ny, nx=nx)
    ss, se, sn, sw = unpack_ioapi_bcon_perim(srf_perim, ny=ny, nx=nx)

    def _side(m_arr, n_arr, s_arr) -> AeroState:
        return AeroState(
            mass=jnp.asarray(
                m_arr.reshape(m_arr.shape[0], m_arr.shape[1], aero_table.n_aerospc, N_MODE),
                dtype=jnp.float64,
            ),
            num=jnp.asarray(n_arr, dtype=jnp.float64),
            srf=jnp.asarray(s_arr, dtype=jnp.float64),
        )

    return AeroBcon(
        west=_side(mw, nw, sw),
        east=_side(me, ne, se),
        south=_side(ms, ns, ss),
        north=_side(mn, nn, sn),
    )


def _read_aero_bcon_interp(
    mf_bcon: _MultiFileIOAPI,
    aero_table: AeroTable,
    t_idx: int,
    target_ts: tuple[int, int] | None,
    nz: int,
    ny: int,
    nx: int,
) -> AeroBcon:
    """Unpack (and linearly ``INTERP3``-interpolate if needed) modal aerosol ``BCON``."""
    (ds_lo, lt_lo), hi_ref, w_hi = mf_bcon.resolve_interp(t_idx, target_ts)
    b_lo = _read_aero_bcon_nc(ds_lo, aero_table, lt_lo, nz=nz, ny=ny, nx=nx)
    if hi_ref is None or w_hi == 0.0:
        return b_lo
    ds_hi, lt_hi = hi_ref
    b_hi = _read_aero_bcon_nc(ds_hi, aero_table, lt_hi, nz=nz, ny=ny, nx=nx)

    def _lerp_aero(a0: AeroState, a1: AeroState) -> AeroState:
        return AeroState(
            mass=(1.0 - w_hi) * a0.mass + w_hi * a1.mass,
            num=(1.0 - w_hi) * a0.num + w_hi * a1.num,
            srf=(1.0 - w_hi) * a0.srf + w_hi * a1.srf,
        )

    return AeroBcon(
        west=_lerp_aero(b_lo.west, b_hi.west),
        east=_lerp_aero(b_lo.east, b_hi.east),
        south=_lerp_aero(b_lo.south, b_hi.south),
        north=_lerp_aero(b_lo.north, b_hi.north),
    )


def _load_epic_abflux_daily(
    *,
    e2c_lu_path: str | Path,
    e2c_soil_path: str | Path,
    e2c_chem_paths: Sequence[str | Path],
    ny: int,
    nx: int,
    start_jdate: int,
    media_conc_path: str | Path | None = None,
    new_start: bool = True,
    target_ts0: tuple[int, int] | None = None,
) -> tuple[AbfluxState, dict[int, dict[str, np.ndarray | float]], list[int]]:
    """Read EPIC ``E2C_LU``, ``E2C_SOIL``, and daily ``E2C_CHEM`` files for STAGE NH3 BIDI.

    Matches CMAQ v6.0 ``centralized_io_module.F`` ``depv_data_setup`` (L5514-5792) and
    ``NH3_BIDI_MOD.F`` ``Init_NH3_Bidi`` (L199-374):
      - When ``media_conc_path`` is ``None`` (cold start), Day 1 initializes
        ``init_abflux_state`` using ``medc_avail=False`` while still computing
        ``medc_avail=True`` ``delta_gamma1_day``/``delta_gamma2_day`` so runtime
        cross-bundle restarts can apply Day-1 fertilization cleanly if resumed from
        a prior day's ``restart_hour_*.npz``.
      - When ``media_conc_path`` is provided (restart), Day 1 initializes
        ``init_abflux_state`` from ``MEDIA_CONC`` (``Gamma1``/``Gamma2``) or a
        CMAQ-JAX ``restart_hour_*.npz``, and computes ``medc_avail=True`` daily
        increments to be applied at ``t=0`` by ``apply_daily_abflux_fert``.
      - Day 2+ always uses ``medc_avail=True`` to compute daily ``delta_gamma1_day`` /
        ``delta_gamma2_day`` increments (from ``L1_ANH3``, ``L2_ANH3``, and ``GMN``)
        and refreshed daily ``mhp*``, ``bds*``, ``knit*``, ``c_gam``.

    Returns:
        Tuple ``(init_abflux_state, epic_by_jdate, sorted_jdates)``.
    """
    import netCDF4

    n_cats = len(BELD4_E2C_NAMES)
    beld_ag_pct = np.zeros((n_cats, ny, nx), dtype=np.float64)
    with netCDF4.Dataset(Path(e2c_lu_path), "r") as ds_lu:
        avail_ci = {k.upper(): k for k in ds_lu.variables}
        for idx_c, cname in enumerate(BELD4_E2C_NAMES):
            key = cname if cname in ds_lu.variables else avail_ci.get(cname.upper())
            if key is None:
                raise KeyError(f"BELD4 crop variable {cname!r} not found in {e2c_lu_path}")
            arr = np.asarray(ds_lu.variables[key][0], dtype=np.float64)
            beld_ag_pct[idx_c] = arr[0] if arr.ndim == 3 else arr

    with netCDF4.Dataset(Path(e2c_soil_path), "r") as ds_soil:
        phs1 = np.asarray(ds_soil.variables["L1_PH"][0, :n_cats], dtype=np.float64)
        phs2 = np.asarray(ds_soil.variables["L2_PH"][0, :n_cats], dtype=np.float64)

    chem_records: dict[int, Path] = {}
    for cp in e2c_chem_paths:
        p = Path(cp)
        with netCDF4.Dataset(p, "r") as ds_c:
            sdate = int(getattr(ds_c, "SDATE", start_jdate))
            if "TFLAG" in ds_c.variables:
                tf = np.asarray(ds_c.variables["TFLAG"][0, 0, 0])
                if int(tf) > 0:
                    sdate = int(tf)
        chem_records[sdate] = p

    sorted_jdates = sorted(chem_records.keys())
    if not sorted_jdates:
        raise ValueError("e2c_chem_path must provide at least one daily E2C_CHEM NetCDF file.")

    first_jdate = start_jdate if start_jdate in chem_records else sorted_jdates[0]
    epic_by_jdate: dict[int, dict[str, np.ndarray | float]] = {}
    init_abflux_state: AbfluxState | None = None

    gamma_prev_pair: tuple[np.ndarray, np.ndarray] | None = None
    if media_conc_path is not None:
        gamma_prev_pair = load_media_conc(
            media_conc_path,
            ny=ny,
            nx=nx,
            target_ts=target_ts0,
        )
    elif not new_start:
        warnings.warn(
            "enable_abflux=True with new_start=False but no media_conc_path was supplied; "
            "initializing init_state.npz Gamma1/Gamma2 from EPIC cold-start values. "
            "Pass --media-conc (or runtime --resume-from with a prior restart_hour_*.npz) "
            "to carry forward the previous day's soil NH3 pool.",
            UserWarning,
            stacklevel=2,
        )

    for jd in sorted_jdates:
        p = chem_records[jd]
        with netCDF4.Dataset(p, "r") as ds_c:
            nh4ps1 = np.asarray(ds_c.variables["L1_NH3"][0, :n_cats], dtype=np.float64)
            nh4ps2 = np.asarray(ds_c.variables["L2_NH3"][0, :n_cats], dtype=np.float64)
            nit1 = np.asarray(ds_c.variables["L1_NITR"][0, :n_cats], dtype=np.float64)
            nit2 = np.asarray(ds_c.variables["L2_NITR"][0, :n_cats], dtype=np.float64)
            l1_on = np.asarray(ds_c.variables["L1_ON"][0, :n_cats], dtype=np.float64)
            l2_on = np.asarray(ds_c.variables["L2_ON"][0, :n_cats], dtype=np.float64)
            bdc1 = np.asarray(ds_c.variables["L1_BD"][0, :n_cats], dtype=np.float64)
            bdc2 = np.asarray(ds_c.variables["L2_BD"][0, :n_cats], dtype=np.float64)
            gmn = (
                np.asarray(ds_c.variables["GMN"][0, :n_cats], dtype=np.float64)
                if "GMN" in ds_c.variables
                else None
            )
            f1_nh4 = (
                np.asarray(ds_c.variables["L1_ANH3"][0, :n_cats], dtype=np.float64)
                if "L1_ANH3" in ds_c.variables
                else None
            )
            f2_nh4 = (
                np.asarray(ds_c.variables["L2_ANH3"][0, :n_cats], dtype=np.float64)
                if "L2_ANH3" in ds_c.variables
                else None
            )

        is_first_day = jd == first_jdate
        ep_restart = init_nh3_bidi_epic_np(
            beld_ag_pct=beld_ag_pct,
            phs1=phs1,
            phs2=phs2,
            nh4ps1=nh4ps1,
            nh4ps2=nh4ps2,
            nit1=nit1,
            nit2=nit2,
            l1_on=l1_on,
            l2_on=l2_on,
            bdc1=bdc1,
            bdc2=bdc2,
            gmn=gmn,
            f1_nh4=f1_nh4,
            f2_nh4=f2_nh4,
            jdate=jd,
            medc_avail=True,
            gamma1_prev=gamma_prev_pair[0] if (is_first_day and gamma_prev_pair is not None) else None,
            gamma2_prev=gamma_prev_pair[1] if (is_first_day and gamma_prev_pair is not None) else None,
        )
        if is_first_day:
            if gamma_prev_pair is not None:
                # Store pre-fertilization previous-day Gamma1/2 in init_state.npz;
                # hour_0000 carries apply_daily_fert=True so run_3d_hour applies
                # delta_gamma1_day/delta_gamma2_day once at t=0.
                init_abflux_state = AbfluxState.from_gammas(
                    jnp.asarray(gamma_prev_pair[0], dtype=jnp.float64),
                    jnp.asarray(gamma_prev_pair[1], dtype=jnp.float64),
                )
                ep = ep_restart
            else:
                ep_cold = init_nh3_bidi_epic_np(
                    beld_ag_pct=beld_ag_pct,
                    phs1=phs1,
                    phs2=phs2,
                    nh4ps1=nh4ps1,
                    nh4ps2=nh4ps2,
                    nit1=nit1,
                    nit2=nit2,
                    l1_on=l1_on,
                    l2_on=l2_on,
                    bdc1=bdc1,
                    bdc2=bdc2,
                    gmn=gmn,
                    f1_nh4=f1_nh4,
                    f2_nh4=f2_nh4,
                    jdate=jd,
                    medc_avail=False,
                )
                init_abflux_state = AbfluxState.from_gammas(
                    jnp.asarray(ep_cold["gamma1"], dtype=jnp.float64),
                    jnp.asarray(ep_cold["gamma2"], dtype=jnp.float64),
                )
                # Preserve true medc_avail=True daily deltas in hour_0000.npz (ignored when
                # apply_daily_fert=False on cold start, ready if resumed cross-bundle at runtime).
                ep = dict(ep_cold)
                ep["delta_gamma1_day"] = ep_restart["delta_gamma1_day"]
                ep["delta_gamma2_day"] = ep_restart["delta_gamma2_day"]
        else:
            ep = ep_restart
        epic_by_jdate[jd] = ep

    assert init_abflux_state is not None
    return init_abflux_state, epic_by_jdate, sorted_jdates


def preprocess_cmaq_netcdf_case(
    output_dir: str | Path,
    *,
    gridcro2d_path: str | Path,
    griddot2d_path: str | Path,
    metcro3d_path: str | Path | Sequence[str | Path],
    metdot3d_path: str | Path | Sequence[str | Path],
    metcro2d_path: str | Path | Sequence[str | Path],
    icon_path: str | Path | None = None,
    cgrid_path: str | Path | None = None,
    init_state_npz_path: str | Path | None = None,
    new_start: bool | None = None,
    init_tstep: int | None = None,
    mech_species: Sequence[str],
    bcon_path: str | Path | Sequence[str | Path] | None = None,
    metbdy3d_path: str | Path | Sequence[str | Path] | None = None,
    ocean_path: str | Path | None = None,
    lufrac_cro_path: str | Path | Sequence[str | Path] | None = None,
    emis_paths: Sequence[
        str | Path | tuple[str, str | Path | Sequence[str | Path]]
    ] = (),
    pt3d_streams: Sequence[
        tuple[str, str | Path | Sequence[str | Path], str | Path | Sequence[str | Path]]
    ] = (),
    enable_pt3d: bool = True,
    pt3d_ipvert: int = 0,
    pt3d_max_lays: int | None = None,
    aero_table: AeroTable | None = None,
    nr_names: Sequence[str] | None = None,
    n_hours: int | None = None,
    n_photab: int = 1,
    n_hetero: int = 1,
    vd_fn: Callable[[int, dict[str, np.ndarray]], np.ndarray] | None = None,
    rj_fn: Callable[[int, dict[str, np.ndarray]], tuple[np.ndarray, np.ndarray]] | None = None,
    het_fn: Callable[[int, dict[str, np.ndarray]], np.ndarray] | None = None,
    enable_inline_phot: bool = False,
    omi_path: str | Path | None = None,
    omit_rj: bool | None = None,
    enable_cldproc: bool = False,
    enable_m3dry: bool = False,
    depv_scheme: str = "m3dry",
    stage_nml_path: str | Path = DEFAULT_STAGE_NML_PATH,
    enable_hcho_bidi: bool = True,
    enable_aero_depv: bool = False,
    online_aero_depv: bool = False,
    aero_depv_ref_state: AeroState | None = None,
    enable_beis4: bool = False,
    beis_norm_emis_path: str | Path | None = None,
    beis4_gspro_path: str | Path = DEFAULT_GSPRO_BIOGENICS_PATH,
    beis4_profile: str | None = None,
    enable_soil_no: bool = True,
    beis_soilinp_path: str | Path | None = None,
    beis_soilout_path: str | Path | None = None,
    beis_new_start: bool | None = None,
    beis4_per_step: bool = True,
    stage_gas_per_step: bool = True,
    enable_ssemis: bool = False,
    enable_mgemis: bool = False,
    enable_ltng: bool = False,
    ltng_data_path: str | Path | Sequence[str | Path] | None = None,
    ltng_parms_path: str | Path | None = None,
    ltng_molsncg: float = DEFAULT_MOLSNCG,
    ltng_molsnic: float = DEFAULT_MOLSNIC,
    enable_desid: bool = False,
    desid_nml_path: str | Path | None = None,
    gc_nml_path: str | Path | None = None,
    nr_nml_path: str | Path | None = None,
    mech_name: str | None = None,
    enable_abflux: bool = False,
    bidi_fert_nh3: bool = True,
    e2c_soil_path: str | Path | None = None,
    e2c_chem_path: str | Path | Sequence[str | Path] | None = None,
    e2c_lu_path: str | Path | None = None,
    media_conc_path: str | Path | None = None,
    wrf_v4p_soil: bool = True,
    enable_wbdust: bool = False,
    wbdust_brown_veg: bool = True,
    pv_avg_path: str | Path | None = None,
    npv_avg_path: str | Path | None = None,
    enable_pvo3: bool = False,
    emis_source_diagnostics: bool | str | Path = False,
    compress: bool = False,
) -> Path:
    """Offline CPU preprocessor converting raw CMAQ IOAPI NetCDF files to an hourly bundle.

    Supports both single-day files and multi-day sequences of daily IOAPI files
    (``METCRO3D``, ``METDOT3D``, ``METCRO2D``, ``METBDY3D``, ``BCON``, and
    labeled/unlabeled ``EMIS`` streams) matched by IOAPI ``TFLAG``.

    Optional raw-input physics modules (all verified against CMAQ v6.0 Fortran):
      - ``enable_inline_phot=True``: populates :class:`PhotMet3D` (solar geometry,
        OMI column O3, cloud ``lwc``/``iwc`` ``[g m^-3]`` from MCIP ``QC``/``QI``).
      - ``enable_m3dry=True``: computes unidirectional gas + NR dry deposition
        velocities via :mod:`cmaq_jax.m3dry`.
      - ``enable_aero_depv=True``: computes modal aerosol dry deposition velocities
        via :mod:`cmaq_jax.aero_depv` using ``aero_depv_ref_state`` (or ``ICON``
        layer 0) and ``GRIDCRO2D`` ``LUFRAC_*``.
      - ``enable_beis4=True``: computes biogenic VOC emissions (``beis.F``) and
        soil NO emissions (``hrno.F``, controlled by ``enable_soil_no=True``)
        via :mod:`cmaq_jax.beis4` from ``beis_norm_emis_path`` and adds them
        to surface layer-0 gas emissions. With ``beis4_per_step=True`` (default,
        CMAQ ``GET_BEIS`` timing) the biogenic VOCs are left out of the hourly
        ``emis`` and their hourly inputs are attached as ``Met3D.beis_met``
        (:class:`cmaq_jax.beis4.BeisMet2D`) so the driver evaluates BEIS every
        sync step at the step midpoint; soil NO stays in hourly ``emis``.
      - ``stage_gas_per_step=True`` (default, CMAQ ``GET_DEPV`` timing; STAGE only):
        hourly STAGE inputs are attached as ``Met3D.stage_gas_met``
        (:class:`cmaq_jax.stage.StageGasMet2D`) and the driver recomputes gas/NR
        ``vd`` and the stomatal HCHO bidi flux every sync step at the step
        midpoint; the hourly ``vd`` stays in the bundle as a fallback and the
        HCHO bidi flux is left out of hourly ``emis``.
      - ``enable_desid=True`` (or ``desid_nml_path is not None``): applies CMAQ
        ``DESID`` scaling rules (``CMAQ_Chem_Control_*.nml``) and ``AERO_EMIS.F``
        modal splitting into gas, NR, and modal aerosol emissions.
      - ``enable_pt3d=True`` (with non-empty ``pt3d_streams``): computes CMAQ
        v6.0 ``PT3D`` Briggs plume rise (``preplm`` + ``plmris``/``fire_plmris``
        + Turner/``plsprd``) and accumulates elevated point-source gas, NR, and
        modal aerosol emissions into multi-layer ``(desid_lays, ny, nx, ...)``.
      - ``enable_ssemis=True``: computes CMAQ v6.0 sea-spray aerosol emissions
        (``SSEMIS.F``) from ``OCEAN_1`` (``OPEN``/``SURF``) + surface met and
        adds layer-0 mass/number/dry-surface-area into ``aero_emis``.
      - ``enable_mgemis=True``: computes CMAQ v6.0 marine DMS gas emissions
        (``MGEMIS.F`` ``DIMETHYLSULFIDE`` block) from ``OCEAN_1``
        (``OPEN``/``SURF``/``DMS``) + surface met (``TSEASFC``/``TEMPG``,
        ``WSPD10``/``WIND10``, ``SEAICE``) + ``MSFX2`` and adds layer-0 molar
        emissions into ``DMS`` in ``emis`` when ``DMS`` is in ``mech_species``.
      - ``enable_ltng=True``: computes CMAQ v6.0 3D lightning ``NO`` emissions
        (``LTNG_DEFN.F``) from hourly strike files (``WWLLNs``/``NLDN``) or
        parameterized ``RC`` + ``LTNG_AllParms`` and adds into 3D ``emis``.

    Writes:
      - ``<output_dir>/grid.npz``
      - ``<output_dir>/init_state.npz``
      - ``<output_dir>/hourly/hour_0000.npz``, ``hour_0001.npz``, ...
    """
    import netCDF4  # Lazy import so GPU loader works without netCDF4

    out_dir = Path(output_dir)
    hourly_dir = out_dir / "hourly"
    hourly_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(emis_source_diagnostics, bool):
        diag_out_path: Path | None = (
            out_dir / "emis_source_diagnostics.npz" if emis_source_diagnostics else None
        )
    else:
        diag_out_path = Path(emis_source_diagnostics)

    provided_init_sources = [
        name
        for name, val in (
            ("icon_path", icon_path),
            ("cgrid_path", cgrid_path),
            ("init_state_npz_path", init_state_npz_path),
        )
        if val is not None
    ]
    if len(provided_init_sources) > 1:
        raise ValueError(
            f"Initial condition sources are mutually exclusive; got {provided_init_sources}. "
            "Specify exactly one of icon_path (new start), cgrid_path (CMAQ restart), "
            "or init_state_npz_path (CMAQ-JAX continue_from)."
        )
    if len(provided_init_sources) == 0:
        raise ValueError(
            "preprocess_cmaq_netcdf_case requires one of `icon_path` (new start), "
            "`cgrid_path` (CMAQ restart), or `init_state_npz_path` (CMAQ-JAX restart)."
        )

    is_restart_source = (cgrid_path is not None) or (init_state_npz_path is not None)
    if new_start is True and is_restart_source:
        raise ValueError(
            f"new_start=True is incompatible with restart source {provided_init_sources[0]!r}. "
            "Use icon_path for a new start, or set new_start=False for a restart."
        )
    if new_start is False and not is_restart_source:
        raise ValueError(
            "new_start=False requires a restart initial state (`cgrid_path` or `init_state_npz_path`), "
            "not `icon_path`."
        )

    eff_new_start = (
        bool(new_start)
        if new_start is not None
        else (not is_restart_source)
    )
    eff_beis_new_start = (
        bool(beis_new_start)
        if beis_new_start is not None
        else (eff_new_start and beis_soilinp_path is None)
    )

    mech_spec = get_mechanism_spec(mech_name) if mech_name is not None else None
    gc_nml_eff = (
        Path(gc_nml_path)
        if gc_nml_path is not None
        else (mech_spec.gc_nml_path if mech_spec is not None else DEFAULT_GC_NML_PATH)
    )
    nr_nml_eff = (
        Path(nr_nml_path)
        if nr_nml_path is not None
        else (mech_spec.nr_nml_path if mech_spec is not None else DEFAULT_NR_NML_PATH)
    )
    desid_nml_eff = (
        Path(desid_nml_path)
        if desid_nml_path is not None
        else (mech_spec.chem_control_path if mech_spec is not None else DEFAULT_DESID_NML_PATH)
    )
    beis4_profile_eff = (
        beis4_profile
        if beis4_profile is not None
        else (mech_spec.beis4_profile if mech_spec is not None else "B10C6AE7")
    )

    use_nr = nr_names is not None or aero_table is not None
    if nr_names is not None:
        nr_names_eff: tuple[str, ...] = tuple(s.upper() for s in nr_names)
    elif aero_table is not None:
        # Mirror aero.build_aero_mech_map: append non-reactive GC_*.nml species absent
        # from mech_species (e.g., CRACMM2/3 VROCN2ALK, VROCN1ALK, VROCP0ALK, VMTN1)
        # so direct library callers omitting nr_names preserve exact SVOC mass & n_nr.
        mech_spc_set = {s.upper() for s in mech_species}
        nr_list = list(parse_nr_species_names(nr_nml_eff))
        nr_seen = set(nr_list)
        for gname in parse_species_mw_nml(gc_nml_eff):
            g_up = gname.upper()
            if g_up not in mech_spc_set and g_up not in nr_seen:
                nr_list.append(g_up)
                nr_seen.add(g_up)
        nr_names_eff = tuple(nr_list)
    else:
        nr_names_eff = ()
    use_desid = bool(enable_desid or desid_nml_path is not None)
    desid_rules = parse_desid_rules(desid_nml_eff) if use_desid else []
    species_mw: dict[str, float] = {}
    if use_desid:
        species_mw.update(parse_species_mw_nml(gc_nml_eff))
        species_mw.update(parse_species_mw_nml(nr_nml_eff))

    depv_scheme_norm = depv_scheme.strip().lower()
    if depv_scheme_norm not in ("m3dry", "stage"):
        raise ValueError(
            f"Unsupported depv_scheme={depv_scheme!r}; expected 'm3dry' or 'stage'."
        )
    use_stage = depv_scheme_norm == "stage"
    use_m3dry = bool(enable_m3dry) and not use_stage

    if enable_abflux:
        if not use_stage:
            raise ValueError("enable_abflux=True requires depv_scheme='stage'.")
        if e2c_soil_path is None or e2c_chem_path is None or e2c_lu_path is None:
            raise ValueError(
                "enable_abflux=True requires e2c_soil_path, e2c_chem_path, and e2c_lu_path."
            )
        if use_desid and bidi_fert_nh3:
            # Match CMAQ v6.0 desid_util.F L287-297 (CTM_BIDI_FERT_NH3=Y)
            desid_rules = list(desid_rules) + [
                DesidRule(
                    region="EVERYWHERE",
                    stream="ALL",
                    emis_var="NH3_FERT",
                    cmaq_spc="NH3",
                    phase_mode="GAS",
                    scale=-1.0,
                    basis="UNIT",
                    op="a",
                )
            ]

    m3dry_table: M3DryTable | None = (
        load_m3dry_table(
            mech_species,
            nr_names=nr_names_eff,
            gc_nml_path=gc_nml_eff,
            nr_nml_path=nr_nml_eff,
        )
        if use_m3dry
        else None
    )
    stage_table: StageTable | None = (
        load_stage_table(
            mech_species,
            nr_names=nr_names_eff,
            stage_nml_path=stage_nml_path,
            gc_nml_path=gc_nml_eff,
            nr_nml_path=nr_nml_eff,
        )
        if use_stage
        else None
    )
    beis4_table: Beis4Table | None = None
    if enable_beis4:
        if beis_norm_emis_path is None:
            raise ValueError("enable_beis4=True requires `beis_norm_emis_path` (BEIS_NORM_EMIS).")
        beis4_table = load_beis4_table(
            mech_species, profile=beis4_profile_eff, gspro_path=beis4_gspro_path
        )
    if enable_aero_depv and aero_table is None:
        raise ValueError("enable_aero_depv=True requires `aero_table` to be provided.")
    if enable_ssemis and aero_table is None:
        raise ValueError("enable_ssemis=True requires `aero_table` to be provided.")
    if enable_ssemis and ocean_path is None:
        raise ValueError("enable_ssemis=True requires `ocean_path` (OCEAN_1).")
    if enable_mgemis and ocean_path is None:
        raise ValueError("enable_mgemis=True requires `ocean_path` (OCEAN_1).")
    if enable_wbdust and aero_table is None:
        raise ValueError("enable_wbdust=True requires `aero_table` to be provided.")
    if enable_wbdust and lufrac_cro_path is None:
        raise ValueError("enable_wbdust=True requires `lufrac_cro_path` (LUFRAC_CRO).")
    if enable_ltng and ltng_parms_path is None:
        raise ValueError("enable_ltng=True requires `ltng_parms_path` (LTNGPARMS_FILE).")

    mf_m3d = _MultiFileIOAPI(metcro3d_path)
    mf_mdot = _MultiFileIOAPI(metdot3d_path)
    mf_m2d = _MultiFileIOAPI(metcro2d_path)
    mf_bcon = _MultiFileIOAPI(bcon_path) if bcon_path is not None else None
    mf_mbdy = _MultiFileIOAPI(metbdy3d_path) if metbdy3d_path is not None else None
    mf_ltng = (
        _MultiFileIOAPI(ltng_data_path)
        if (enable_ltng and ltng_data_path is not None)
        else None
    )

    stream_readers: list[tuple[str, _MultiFileIOAPI]] = []
    for item in emis_paths:
        if isinstance(item, tuple) and len(item) == 2:
            s_label, s_paths = item
            stream_readers.append((str(s_label).upper(), _MultiFileIOAPI(s_paths)))
        else:
            stream_readers.append(("ALL", _MultiFileIOAPI(item)))  # type: ignore[arg-type]

    pt3d_readers: list[_PointStreamReader] = []
    soil_no_handoff: SoilNoState | None = None
    soil_no_handoff_ts: tuple[int, int] = (0, 0)
    crs_meta: dict[str, object] = {}
    try:
        with (
            netCDF4.Dataset(gridcro2d_path, "r") as ds_gcro,
            netCDF4.Dataset(griddot2d_path, "r") as ds_gdot,
        ):
            ds_m3d0 = mf_m3d.datasets[0]
            gdtyp_grid = int(getattr(ds_gcro, "GDTYP", getattr(ds_m3d0, "GDTYP", 2)))
            xcell_raw = float(getattr(ds_gcro, "XCELL"))
            ycell_raw = float(getattr(ds_gcro, "YCELL"))
            xorig_grid = float(getattr(ds_gcro, "XORIG", 0.0))
            yorig_grid = float(getattr(ds_gcro, "YORIG", 0.0))
            vgtop_pa = float(getattr(ds_m3d0, "VGTOP", 5000.0))
            x3face = np.asarray(getattr(ds_m3d0, "VGLVLS"), dtype=np.float64)
            msfd2 = (
                _read_nc_var(ds_gdot, "MSFD2", t_idx=0)[0]
                if "MSFD2" in ds_gdot.variables
                else None
            )
            lat = _read_nc_var(ds_gcro, "LAT", t_idx=0)[0] if "LAT" in ds_gcro.variables else None
            lon = _read_nc_var(ds_gcro, "LON", t_idx=0)[0] if "LON" in ds_gcro.variables else None
            purb = (
                _read_nc_var(ds_gcro, "PURB", t_idx=0)[0]
                if "PURB" in ds_gcro.variables
                else None
            )
            ht_2d = _read_nc_var(ds_gcro, "HT", t_idx=0)[0] if "HT" in ds_gcro.variables else None
            lwmask_2d = (
                _read_nc_var(ds_gcro, "LWMASK", t_idx=0)[0]
                if "LWMASK" in ds_gcro.variables
                else None
            )
            msfx2_2d = (
                _read_nc_var(ds_gcro, "MSFX2", t_idx=0)[0]
                if "MSFX2" in ds_gcro.variables
                else None
            )

            _, nz, ny, nx = ds_m3d0.variables["TA"].shape
            if gdtyp_grid == LATGRD3:
                dx1, dx2 = compute_latlon_dx1_dx2(
                    xcell_raw,
                    ycell_raw,
                    yorig_grid,
                    ny,
                    lat_deg=lat,
                    mode="row_varying",
                )
            else:
                dx1 = xcell_raw
                dx2 = ycell_raw
            t_total = len(mf_m3d)
            n_steps = t_total if n_hours is None else min(int(n_hours), t_total)
            n_spc = len(mech_species)

            use_pt3d = bool(enable_pt3d and len(pt3d_streams) > 0)
            if use_pt3d:
                for p_label, sg_paths, inln_paths in pt3d_streams:
                    pt3d_readers.append(
                        _PointStreamReader(
                            p_label,
                            sg_paths,
                            inln_paths,
                            xorig=xorig_grid,
                            yorig=yorig_grid,
                            xcell=xcell_raw,
                            ycell=ycell_raw,
                            nx=nx,
                            ny=ny,
                        )
                    )

            diag_species = DIAG_EMIS_SPECIES
            diag_n_spc = len(diag_species)
            diag_species_idx: dict[str, int] = {s: i for i, s in enumerate(diag_species)}
            mech_upper_to_idx = {s.upper(): i for i, s in enumerate(mech_species)}
            diag_mech_pairs: list[tuple[int, int]] = [
                (di, mech_upper_to_idx[spc])
                for di, spc in enumerate(diag_species)
                if spc in mech_upper_to_idx
            ]
            diag_gridded_names: list[str] = []
            diag_point_names: list[str] = []
            diag_source_names: list[str] = []
            diag_src_idx: dict[str, int] = {}
            diag_layer_profiles: np.ndarray | None = None
            diag_total_applied_profiles: np.ndarray | None = None
            diag_seaspray_mass_g_s: np.ndarray | None = None
            diag_hour_jdate: np.ndarray | None = None
            diag_hour_jtime: np.ndarray | None = None
            if diag_out_path is not None:
                diag_gridded_names = _unique_source_names(
                    "gridded", [lbl for lbl, _ in stream_readers]
                )
                diag_point_names = _unique_source_names(
                    "point", [ptr.label for ptr in pt3d_readers]
                )
                diag_source_names = (
                    diag_gridded_names
                    + diag_point_names
                    + [
                        "lightning",
                        "beis_biogenic",
                        "soil_no",
                        "seaspray",
                        "mgemis_dms",
                        "hcho_bidi",
                    ]
                )
                diag_src_idx = {name: i for i, name in enumerate(diag_source_names)}
                diag_layer_profiles = np.zeros(
                    (n_steps, len(diag_source_names), nz, diag_n_spc), dtype=np.float64
                )
                diag_total_applied_profiles = np.zeros(
                    (n_steps, nz, diag_n_spc), dtype=np.float64
                )
                diag_seaspray_mass_g_s = np.zeros((n_steps,), dtype=np.float64)
                diag_hour_jdate = np.zeros((n_steps,), dtype=np.int32)
                diag_hour_jtime = np.zeros((n_steps,), dtype=np.int32)

            lufrac_3d = None
            lufrac_filedesc = ""
            dluse_desc = ""
            if "DLUSE" in ds_gcro.variables:
                dluse_desc = str(getattr(ds_gcro.variables["DLUSE"], "var_desc", "") or "")
            if lufrac_cro_path is not None:
                lu_first = _normalize_path_seq(lufrac_cro_path)[0]
                with netCDF4.Dataset(lu_first, "r") as ds_lu:
                    lufrac_3d = _read_lufrac_from_ds(ds_lu, ny=ny, nx=nx)
                    lufrac_filedesc = str(getattr(ds_lu, "FILEDESC", "") or "")
            if lufrac_3d is None:
                lufrac_3d = _read_lufrac_from_ds(ds_gcro, ny=ny, nx=nx)
                lufrac_filedesc = str(getattr(ds_gcro, "FILEDESC", "") or "")
            wfc_static = (
                _read_nc_var(ds_gcro, "WFC_PX", t_idx=0)[0]
                if "WFC_PX" in ds_gcro.variables
                else None
            )
            wsat_static = (
                _read_nc_var(ds_gcro, "WSAT_PX", t_idx=0)[0]
                if "WSAT_PX" in ds_gcro.variables
                else None
            )
            sltyp_static = (
                _read_nc_var(ds_gcro, "SLTYP", t_idx=0)[0]
                if "SLTYP" in ds_gcro.variables
                else None
            )

            omi_table: OMITable | None = None
            if enable_inline_phot:
                if lat is None or lon is None:
                    raise ValueError(
                        "enable_inline_phot=True requires LAT and LON variables in GRIDCRO2D"
                    )
                omi_table = load_omi_table(omi_path if omi_path is not None else DEFAULT_OMI_PATH)
            if enable_beis4 and (lat is None or lon is None) and ("COSZEN" not in mf_m2d.variables):
                raise ValueError(
                    "enable_beis4=True requires LAT/LON in GRIDCRO2D or COSZEN in METCRO2D"
                )
            omit_rj_eff = (
                bool(omit_rj)
                if omit_rj is not None
                else (bool(enable_inline_phot) and rj_fn is None)
            )

            open_2d = np.zeros((ny, nx), dtype=np.float64)
            surf_2d = np.zeros((ny, nx), dtype=np.float64)
            dms_ocean_2d = None
            seawater_2d = None
            if ocean_path is not None:
                with netCDF4.Dataset(ocean_path, "r") as ds_ocn:
                    if "OPEN" in ds_ocn.variables:
                        open_2d = _read_nc_var(ds_ocn, "OPEN", t_idx=0)[0]
                    if "SURF" in ds_ocn.variables:
                        surf_2d = _read_nc_var(ds_ocn, "SURF", t_idx=0)[0]
                    if "DMS" in ds_ocn.variables:
                        dms_ocean_2d = _read_nc_var(ds_ocn, "DMS", t_idx=0)[0]
                    if "OPEN" in ds_ocn.variables or "SURF" in ds_ocn.variables:
                        seawater_2d = np.clip(open_2d + surf_2d, 0.0, 1.0)

            dms_spc_idx: int | None = None
            for idx_s, s_name in enumerate(mech_species):
                if s_name.upper() == "DMS":
                    dms_spc_idx = idx_s
                    break
            if enable_mgemis and dms_spc_idx is not None and dms_ocean_2d is None:
                warnings.warn(
                    f"enable_mgemis=True but OCEAN file {ocean_path} has no 'DMS' variable; "
                    "skipping marine DMS emissions.",
                    UserWarning,
                    stacklevel=2,
                )

            ltng_ocnmask_2d = ltng_iccg_sum_2d = ltng_iccg_win_2d = None
            ltng_slope_2d = ltng_intercept_2d = ltng_slope_lg_2d = ltng_intercept_lg_2d = None
            ltng_var_name: str | None = None
            no_spc_idx: int | None = None
            for idx_s, s_name in enumerate(mech_species):
                if s_name.upper() == "NO":
                    no_spc_idx = idx_s
                    break
            if enable_ltng:
                assert ltng_parms_path is not None
                with netCDF4.Dataset(ltng_parms_path, "r") as ds_lp:
                    ltng_ocnmask_2d = _read_nc_var(ds_lp, "OCNMASK", t_idx=0)[0]
                    ltng_iccg_sum_2d = _read_nc_var(ds_lp, "ICCG_SUM", t_idx=0)[0]
                    ltng_iccg_win_2d = _read_nc_var(ds_lp, "ICCG_WIN", t_idx=0)[0]
                    if mf_ltng is None:
                        ltng_slope_2d = _read_nc_var(ds_lp, "SLOPE", t_idx=0)[0]
                        ltng_intercept_2d = _read_nc_var(ds_lp, "INTERCEPT", t_idx=0)[0]
                        ltng_slope_lg_2d = _read_nc_var(ds_lp, "SLOPE_lg", t_idx=0)[0]
                        ltng_intercept_lg_2d = _read_nc_var(ds_lp, "INTERCEPT_lg", t_idx=0)[0]
                if mf_ltng is not None:
                    # Match LTNG_DEFN.F L230-239 (LNO_OPTION=1): sole var or WLNsfl / LNT
                    lt_vars = [v for v in mf_ltng.variables if v != "TFLAG"]
                    if "WLNsfl" in lt_vars:
                        ltng_var_name = "WLNsfl"
                    elif "LNT" in lt_vars:
                        ltng_var_name = "LNT"
                    elif len(lt_vars) == 1:
                        ltng_var_name = lt_vars[0]
                    else:
                        raise ValueError(
                            f"Could not identify lightning strike variable in {ltng_data_path}: "
                            f"found {lt_vars}, expected 'LNT' or 'WLNsfl'."
                        )

            if enable_beis4 and beis_norm_emis_path is not None:
                (
                    beis_avg_s,
                    beis_avg_w,
                    beis_growagno,
                    beis_ngrowagno,
                    beis_nonagno,
                ) = _read_beis_norm_emis(beis_norm_emis_path, ny=ny, nx=nx)
            else:
                beis_avg_s = beis_avg_w = None
                beis_growagno = beis_ngrowagno = beis_nonagno = None

            use_soil_no = bool(
                enable_beis4
                and enable_soil_no
                and beis_growagno is not None
                and beis_ngrowagno is not None
                and beis_nonagno is not None
            )
            soil_no_state: SoilNoState | None = None
            if use_soil_no:
                st_hr = (mf_m3d.timestamps[0][1] // 10000) % 24 if len(mf_m3d.timestamps) > 0 else 0
                if beis_soilinp_path is not None:
                    soil_no_state = _read_beis_soilinp(
                        beis_soilinp_path, ny=ny, nx=nx, start_hour=st_hr
                    )
                else:
                    soil_no_state = init_soil_no_state(
                        (ny, nx), new_start=eff_beis_new_start, start_hour=st_hr
                    )

            water_frac_2d = _water_fraction_from_lufrac(
                lufrac_3d, lwmask_2d, seawater_2d, ny=ny, nx=nx
            )
            stage_lufrac_static: np.ndarray | None = None
            if use_stage or online_aero_depv:
                if lufrac_3d is not None:
                    stage_lufrac_static = np.asarray(
                        map_met_lufrac_to_stage(lufrac_3d, stage_nml_path=Path(stage_nml_path)),
                        dtype=np.float64,
                    )
                else:
                    # Fallback 11-tile STAGE land use when LUFRAC_CRO is omitted (synthetic tests)
                    stage_lufrac_static = np.zeros((ny, nx, N_STAGE_LU), dtype=np.float64)
                    wf = np.clip(water_frac_2d, 0.0, 1.0)
                    stage_lufrac_static[..., 0] = wf
                    stage_lufrac_static[..., 4] = 1.0 - wf

            phot_alb_ref_np: np.ndarray | None = None
            phot_alb_scheme_str: str | None = None
            if lufrac_3d is not None:
                optics_for_alb = load_optics_data()
                phot_alb_ref_np, phot_alb_scheme_str = collapse_lufrac_to_albedo_ref(
                    lufrac_3d,
                    optics_for_alb,
                    filedesc=lufrac_filedesc,
                    dluse_desc=dluse_desc,
                    lwmask=lwmask_2d,
                )

            grid = Grid3D(
                dx1=jnp.asarray(dx1, dtype=jnp.float64),
                dx2=jnp.asarray(dx2, dtype=jnp.float64),
                x3face=jnp.asarray(x3face, dtype=jnp.float64),
                msfd2=jnp.asarray(msfd2, dtype=jnp.float64) if msfd2 is not None else None,
                purb=jnp.asarray(purb, dtype=jnp.float64) if purb is not None else None,
                phot_alb_ref=(
                    jnp.asarray(phot_alb_ref_np, dtype=jnp.float64)
                    if phot_alb_ref_np is not None
                    else None
                ),
                phot_alb_scheme=phot_alb_scheme_str,
            )
            crs_meta = _extract_ioapi_grid_meta(
                ds_gcro, ds_m3d0, mf_m3d.timestamps, n_steps
            )
            phot_omi_maps_dict: dict[str, np.ndarray] | None = None
            if (
                enable_inline_phot
                and omi_table is not None
                and lat is not None
                and lon is not None
                and "hour_jdate" in crs_meta
            ):
                hj = [int(x) for x in np.asarray(crs_meta["hour_jdate"]).tolist() if int(x) > 0]
                if hj:
                    phot_omi_maps_dict = build_daily_omi_maps(omi_table, lat, lon, hj)
            save_grid_bundle(
                out_dir / "grid.npz",
                grid,
                seawater=seawater_2d,
                lat=lat,
                lon=lon,
                purb=purb,
                phot_alb_ref=phot_alb_ref_np,
                phot_alb_scheme=phot_alb_scheme_str,
                phot_omi_maps=phot_omi_maps_dict,
                mech_name=mech_spec.name if mech_spec is not None else None,
                crs_meta=crs_meta,
                species_names=mech_species,
                nr_names=nr_names_eff if (use_nr and len(nr_names_eff) > 0) else None,
                aero_species_names=aero_table.species if aero_table is not None else None,
            )

            epic_by_jdate: dict[int, dict[str, np.ndarray | float]] = {}
            epic_sorted_jdates: list[int] = []
            init_abflux_state: AbfluxState | None = None
            target_ts0 = mf_m3d.timestamps[0] if len(mf_m3d.timestamps) > 0 else None
            abflux_loaded_from_restart = False

            if init_state_npz_path is not None:
                init_source_kind = "continue_from"
                init_file_name = str(Path(init_state_npz_path).name)
                state0, _ = load_init_state_bundle(init_state_npz_path)
                prev_meta = load_init_state_metadata(init_state_npz_path)
                if tuple(int(x) for x in state0.conc.shape) != (nz, ny, nx, n_spc):
                    raise ValueError(
                        f"Restart .npz {init_state_npz_path} conc shape {tuple(state0.conc.shape)} "
                        f"!= expected {(nz, ny, nx, n_spc)}."
                    )
                if (
                    target_ts0 is not None
                    and target_ts0[0] > 0
                    and "restart_timestamp" in prev_meta
                    and [int(prev_meta["restart_timestamp"][0]), int(prev_meta["restart_timestamp"][1])]
                    != [int(target_ts0[0]), int(target_ts0[1])]
                ):
                    warnings.warn(
                        f"Restart .npz {init_state_npz_path} timestamp {prev_meta['restart_timestamp']} "
                        f"differs from bundle start timestamp {[int(target_ts0[0]), int(target_ts0[1])]}.",
                        UserWarning,
                        stacklevel=2,
                    )
                # Effective media_conc source when continuing from a CMAQ-JAX restart_hour_*.npz
                eff_media_conc = (
                    media_conc_path
                    if media_conc_path is not None
                    else (init_state_npz_path if state0.abflux_state is not None else None)
                )
                if enable_abflux:
                    assert e2c_lu_path is not None and e2c_soil_path is not None and e2c_chem_path is not None
                    start_jdate0 = int(mf_m3d.timestamps[0][0])
                    init_abflux_state, epic_by_jdate, epic_sorted_jdates = _load_epic_abflux_daily(
                        e2c_lu_path=e2c_lu_path,
                        e2c_soil_path=e2c_soil_path,
                        e2c_chem_paths=_normalize_path_seq(e2c_chem_path),
                        ny=ny,
                        nx=nx,
                        start_jdate=start_jdate0,
                        media_conc_path=eff_media_conc,
                        new_start=eff_new_start,
                        target_ts0=target_ts0,
                    )
                    abflux_loaded_from_restart = eff_media_conc is not None
                    state0 = replace(state0, abflux_state=init_abflux_state)
            else:
                if enable_abflux:
                    assert e2c_lu_path is not None and e2c_soil_path is not None and e2c_chem_path is not None
                    start_jdate0 = int(mf_m3d.timestamps[0][0])
                    init_abflux_state, epic_by_jdate, epic_sorted_jdates = _load_epic_abflux_daily(
                        e2c_lu_path=e2c_lu_path,
                        e2c_soil_path=e2c_soil_path,
                        e2c_chem_paths=_normalize_path_seq(e2c_chem_path),
                        ny=ny,
                        nx=nx,
                        start_jdate=start_jdate0,
                        media_conc_path=media_conc_path,
                        new_start=eff_new_start,
                        target_ts0=target_ts0,
                    )
                    abflux_loaded_from_restart = media_conc_path is not None

                init_nc_path = cgrid_path if cgrid_path is not None else icon_path
                assert init_nc_path is not None
                init_source_kind = "cgrid" if cgrid_path is not None else "icon"
                init_file_name = str(Path(init_nc_path).name)
                state0, init_nc_meta = load_cmaq_cgrid_state(
                    init_nc_path,
                    mech_species,
                    aero_table=aero_table,
                    nr_names=nr_names_eff if (use_nr and len(nr_names_eff) > 0) else None,
                    spatial_shape=(nz, ny, nx),
                    t_idx=init_tstep,
                    target_ts=target_ts0 if cgrid_path is not None else None,
                )
                if (
                    cgrid_path is not None
                    and target_ts0 is not None
                    and target_ts0[0] > 0
                    and "restart_timestamp" in init_nc_meta
                    and list(init_nc_meta["restart_timestamp"]) != [int(target_ts0[0]), int(target_ts0[1])]
                ):
                    warnings.warn(
                        f"CGRID file {cgrid_path} timestamp {init_nc_meta['restart_timestamp']} "
                        f"differs from bundle start timestamp {[int(target_ts0[0]), int(target_ts0[1])]}.",
                        UserWarning,
                        stacklevel=2,
                    )
                if init_abflux_state is not None:
                    state0 = replace(state0, abflux_state=init_abflux_state)

            aero0 = state0.aero
            init_meta: dict[str, object] = {
                "new_start": bool(eff_new_start),
                "init_source": init_source_kind,
                "init_file": init_file_name,
                "restart_hour": 0,
                "grid_shape": [int(nz), int(ny), int(nx)],
            }
            if mech_spec is not None:
                init_meta["mech"] = mech_spec.name
            if target_ts0 is not None and target_ts0[0] > 0:
                init_meta["restart_timestamp"] = [int(target_ts0[0]), int(target_ts0[1])]
            save_init_state_bundle(
                out_dir / "init_state.npz",
                state0,
                dtype=np.float64 if is_restart_source else np.float32,
                metadata=init_meta,
            )

            aero_sfc_ref: AeroState | None = None
            if enable_aero_depv:
                if aero_depv_ref_state is not None:
                    aero_sfc_ref = aero_depv_ref_state
                else:
                    assert aero0 is not None
                    aero_sfc_ref = AeroState(
                        mass=aero0.mass[0],
                        num=aero0.num[0],
                        srf=aero0.srf[0],
                    )

            u_name = "UWINDC" if "UWINDC" in mf_mdot.variables else "UWIND"
            v_name = "VWINDC" if "VWINDC" in mf_mdot.variables else "VWIND"
            cstaguv = u_name == "UWINDC"
            has_uhat = ("UHAT_JD" in mf_mdot.variables) and ("VHAT_JD" in mf_mdot.variables)
            has_seaice = "SEAICE" in mf_m2d.variables
            has_snocov = "SNOCOV" in mf_m2d.variables
            has_qi = "QI" in mf_m3d.variables
            has_qr = "QR" in mf_m3d.variables
            has_qs = "QS" in mf_m3d.variables
            has_qg = "QG" in mf_m3d.variables
            has_cfrac3d = "CFRAC_3D" in mf_m3d.variables
            has_pv = "PV" in mf_m3d.variables
            has_px_soil = (
                ("CLAY_PX" in mf_m2d.variables)
                and ("CSAND_PX" in mf_m2d.variables)
                and ("FMSAND_PX" in mf_m2d.variables)
            )
            wbdust_lufrac_nxy: np.ndarray | None = None
            wbdust_pv_2d: np.ndarray | None = None
            wbdust_npv_2d: np.ndarray | None = None
            wbdust_use_brown = False
            if enable_wbdust:
                if lufrac_3d is None:
                    raise ValueError("enable_wbdust=True requires LUFRAC in LUFRAC_CRO or GRIDCRO2D.")
                wbdust_lufrac_nxy = np.moveaxis(lufrac_3d, -1, 0)
                if wbdust_brown_veg and pv_avg_path is not None and npv_avg_path is not None:
                    if lat is None or lon is None:
                        raise ValueError("wbdust_brown_veg=True requires LAT and LON in GRIDCRO2D.")
                    jd0, jt0 = mf_m3d.timestamps[0]
                    wbdust_pv_2d = interp_veg_dat(pv_avg_path, jd0, jt0, lat, lon)
                    wbdust_npv_2d = interp_veg_dat(npv_avg_path, jd0, jt0, lat, lon)
                    wbdust_use_brown = True
            lh_name = "LH" if "LH" in mf_m2d.variables else "QFX"
            m2d_tstep_int = int(getattr(mf_m2d.datasets[0], "TSTEP", 10000))
            m2d_step_sec = (
                (m2d_tstep_int // 10000) * 3600
                + ((m2d_tstep_int // 100) % 100) * 60
                + (m2d_tstep_int % 100)
            )
            metstep_hr = float(m2d_step_sec) / 3600.0 if m2d_step_sec > 0 else 1.0

            prev_jdate: int | None = None
            soil_handoff_t = (n_steps - 2) if n_steps >= 2 else 0
            beis_dad_year0: int | None = None
            for t in range(n_steps):
                target_ts = mf_m3d.timestamps[t]
                jdate, jtime = target_ts
                beis_met_t: BeisMet2D | None = None
                stage_gas_met_t: StageGasMet2D | None = None

                ep_day: dict[str, np.ndarray | float] | None = None
                apply_daily_fert_t = False
                if enable_abflux:
                    if jdate in epic_by_jdate:
                        ep_day = epic_by_jdate[jdate]
                        apply_daily_fert_t = (
                            (t == 0 and abflux_loaded_from_restart)
                            or ((t > 0) and (prev_jdate is not None) and (jdate != prev_jdate))
                        )
                    else:
                        # Endpoint hour (e.g. Day N+1 00Z) falls back to latest available EPIC day
                        prior = [d for d in epic_sorted_jdates if d <= jdate]
                        ep_day = epic_by_jdate[prior[-1] if prior else epic_sorted_jdates[0]]
                        apply_daily_fert_t = False
                prev_jdate = jdate

                rhoj = mf_m3d.read("DENSA_J", t, target_ts)
                zf = mf_m3d.read("ZF", t, target_ts)
                zh = mf_m3d.read("ZH", t, target_ts)
                ta = mf_m3d.read("TA", t, target_ts)
                pres_pa = mf_m3d.read("PRES", t, target_ts)
                qv = mf_m3d.read("QV", t, target_ts)
                dens = mf_m3d.read("DENS", t, target_ts)
                qc = mf_m3d.read("QC", t, target_ts) if "QC" in mf_m3d.variables else None
                qi = mf_m3d.read("QI", t, target_ts) if has_qi else None
                cfrac_3d = mf_m3d.read("CFRAC_3D", t, target_ts) if has_cfrac3d else None

                u_raw = mf_mdot.read(u_name, t, target_ts)
                v_raw = mf_mdot.read(v_name, t, target_ts)
                if cstaguv:
                    u, v = crop_cstagger_winds(u_raw, v_raw, ny=ny, nx=nx)
                elif has_uhat:
                    uhat_jd, vhat_jd = crop_cstagger_winds(
                        mf_mdot.read("UHAT_JD", t, target_ts),
                        mf_mdot.read("VHAT_JD", t, target_ts),
                        ny=ny,
                        nx=nx,
                    )
                    rhoj_pad = np.pad(rhoj, ((0, 0), (1, 1), (1, 1)), mode="edge")
                    dj_u = 0.5 * (rhoj_pad[:, 1:-1, 1:] + rhoj_pad[:, 1:-1, :-1])
                    dj_v = 0.5 * (rhoj_pad[:, 1:, 1:-1] + rhoj_pad[:, :-1, 1:-1])
                    u, v = uhat_jd / dj_u, vhat_jd / dj_v
                else:
                    u, v = interp_bstagger_to_cstagger_winds(u_raw, v_raw, ny=ny, nx=nx)

                pbl = mf_m2d.read("PBL", t, target_ts)[0]
                ustar = mf_m2d.read("USTAR", t, target_ts)[0]
                hfx = mf_m2d.read("HFX", t, target_ts)[0]
                lh = mf_m2d.read(lh_name, t, target_ts)[0]

                eddy = compute_vdiff_met_from_mcip(
                    u=u if cstaguv else u_raw,
                    v=v if cstaguv else v_raw,
                    zf=zf,
                    zh=zh,
                    ta=ta,
                    pres_pa=pres_pa,
                    qv=qv,
                    dens=dens,
                    pbl=pbl,
                    ustar=ustar,
                    hfx=hfx,
                    lh=lh,
                    qc=qc,
                    purb=purb,
                    cstaguv=cstaguv,
                )

                pres_atm, h2o_ppmv = convert_mcip_units(pres_pa, qv)

                # Lateral boundary conditions (gas, NR, and AERO7) matched/INTERP3-interpolated by TFLAG
                bcon = None
                nr_bcon = None
                aero_bcon = None
                if mf_bcon is not None:
                    perim_len = 2 * nx + 2 * ny + 4
                    bcon_perim = mf_bcon.read_stacked_species(
                        mech_species, t, target_ts, spatial_shape=(nz, perim_len)
                    )
                    bs, be, bn, bw = unpack_ioapi_bcon_perim(bcon_perim, ny=ny, nx=nx)
                    if mf_mbdy is not None and "DENSA_J" in mf_mbdy.variables:
                        rjp = mf_mbdy.read("DENSA_J", t, target_ts)
                        rjs, rje, rjn, rjw = unpack_ioapi_bcon_perim(rjp, ny=ny, nx=nx)
                    else:
                        rjs, rjn = rhoj[:, 0, :], rhoj[:, -1, :]
                        rjw, rje = rhoj[:, :, 0], rhoj[:, :, -1]
                    bcon = HadvBcon(
                        west=jnp.asarray(bw, dtype=jnp.float64),
                        east=jnp.asarray(be, dtype=jnp.float64),
                        south=jnp.asarray(bs, dtype=jnp.float64),
                        north=jnp.asarray(bn, dtype=jnp.float64),
                        rhoj_west=jnp.asarray(rjw, dtype=jnp.float64),
                        rhoj_east=jnp.asarray(rje, dtype=jnp.float64),
                        rhoj_south=jnp.asarray(rjs, dtype=jnp.float64),
                        rhoj_north=jnp.asarray(rjn, dtype=jnp.float64),
                    )
                    if use_nr and len(nr_names_eff) > 0:
                        nr_perim = mf_bcon.read_stacked_species(
                            nr_names_eff, t, target_ts, spatial_shape=(nz, perim_len)
                        )
                        nrs, nre, nrn, nrw = unpack_ioapi_bcon_perim(nr_perim, ny=ny, nx=nx)
                        nr_bcon = HadvBcon(
                            west=jnp.asarray(nrw, dtype=jnp.float64),
                            east=jnp.asarray(nre, dtype=jnp.float64),
                            south=jnp.asarray(nrs, dtype=jnp.float64),
                            north=jnp.asarray(nrn, dtype=jnp.float64),
                            rhoj_west=bcon.rhoj_west,
                            rhoj_east=bcon.rhoj_east,
                            rhoj_south=bcon.rhoj_south,
                            rhoj_north=bcon.rhoj_north,
                        )
                    if aero_table is not None:
                        aero_bcon = _read_aero_bcon_interp(
                            mf_bcon, aero_table, t, target_ts, nz=nz, ny=ny, nx=nx
                        )

                # Surface meteorology shared by M3Dry, AERO_DEPV, BEIS4, and inline photolysis
                seaice_2d = (
                    mf_m2d.read("SEAICE", t, target_ts)[0]
                    if has_seaice
                    else np.zeros((ny, nx), dtype=np.float64)
                )
                snocov_2d = (
                    mf_m2d.read("SNOCOV", t, target_ts)[0]
                    if has_snocov
                    else np.zeros((ny, nx), dtype=np.float64)
                )
                if seawater_2d is not None:
                    sw_t = (
                        np.clip(seawater_2d - seaice_2d, 0.0, 1.0)
                        if has_seaice
                        else seawater_2d
                    )
                    sw_3d = np.broadcast_to(sw_t[None, :, :], (nz, ny, nx))
                else:
                    sw_t = np.zeros((ny, nx), dtype=np.float64)
                    sw_3d = np.zeros((nz, ny, nx), dtype=np.float64)

                # Solar geometry (needed for inline photolysis and/or BEIS4)
                cos_sza_t = None
                rsqd_t = None
                lsun_2d = None
                if enable_inline_phot or (enable_beis4 and "COSZEN" not in mf_m2d.variables):
                    assert lat is not None and lon is not None
                    jyear = jdate // 1000
                    doy = jdate - jyear * 1000
                    utc_hr = (
                        (jtime // 10000)
                        + ((jtime // 100) % 100) / 60.0
                        + (jtime % 100) / 3600.0
                    )
                    cos_sza_t, _, rsqd_t, lsun_2d = solar_geometry(
                        float(jyear), float(doy), float(utc_hr), lat, lon
                    )

                # Shared MCIP 2D surface fields for M3Dry / STAGE / AERO_DEPV / BEIS4 / PT3D / SSEMIS / LTNG
                need_sfc_met = (
                    use_m3dry
                    or use_stage
                    or enable_aero_depv
                    or online_aero_depv
                    or enable_beis4
                    or use_pt3d
                    or enable_ssemis
                    or enable_mgemis
                    or enable_ltng
                )
                if need_sfc_met:
                    temp2_2d = (
                        mf_m2d.read("TEMP2", t, target_ts)[0]
                        if "TEMP2" in mf_m2d.variables
                        else ta[0]
                    )
                    tempg_2d = (
                        mf_m2d.read("TEMPG", t, target_ts)[0]
                        if "TEMPG" in mf_m2d.variables
                        else temp2_2d
                    )
                    q2_2d = (
                        mf_m2d.read("Q2", t, target_ts)[0]
                        if "Q2" in mf_m2d.variables
                        else qv[0]
                    )
                    prsfc_2d = (
                        mf_m2d.read("PRSFC", t, target_ts)[0]
                        if "PRSFC" in mf_m2d.variables
                        else pres_pa[0]
                    )
                    lai_2d = (
                        mf_m2d.read("LAI", t, target_ts)[0]
                        if "LAI" in mf_m2d.variables
                        else np.zeros((ny, nx), dtype=np.float64)
                    )
                    veg_2d = (
                        mf_m2d.read("VEG", t, target_ts)[0]
                        if "VEG" in mf_m2d.variables
                        else np.zeros((ny, nx), dtype=np.float64)
                    )
                    lw_2d = (
                        lwmask_2d
                        if lwmask_2d is not None
                        else np.where(sw_t > 0.5, 0.0, 1.0)
                    )
                    ra_kw = (
                        {"ra": mf_m2d.read("RA", t, target_ts)[0]}
                        if "RA" in mf_m2d.variables
                        else {"radyni": mf_m2d.read("RADYNI", t, target_ts)[0]}
                    )
                    rs_kw = (
                        {"rs": mf_m2d.read("RS", t, target_ts)[0]}
                        if "RS" in mf_m2d.variables
                        else {"rstomi": mf_m2d.read("RSTOMI", t, target_ts)[0]}
                    )
                    qss_grnd_2d, rh2_2d, ra_2d, rs_2d = compute_mcip_surface_rh_and_resistances(
                        temp2=temp2_2d,
                        tempg=tempg_2d,
                        q2=q2_2d,
                        prsfc=prsfc_2d,
                        **ra_kw,
                        **rs_kw,
                    )

                # Emissions: DESID + AERO_EMIS (or direct 1:1 gas/NR stacking) + BEIS4 biogenics
                if diag_hour_jdate is not None and diag_hour_jtime is not None:
                    diag_hour_jdate[t] = int(jdate)
                    diag_hour_jtime[t] = int(jtime)
                nr_emis_ppmv_s = None
                aero_emis_state = None
                if use_desid:
                    gr_diag_list: list[np.ndarray] | None = (
                        [] if diag_layer_profiles is not None else None
                    )
                    (
                        emis_mol_s,
                        nr_emis_mol_s,
                        aero_mass_g_s,
                        aero_num_s,
                        aero_srf_m2_s,
                        max_emis_lays,
                    ) = apply_desid_and_aero_emis(
                        stream_readers,
                        t,
                        target_ts,
                        ny=ny,
                        nx=nx,
                        dx1=dx1,
                        dx2=dx2,
                        mech_species=mech_species,
                        nr_names=nr_names_eff,
                        aero_table=aero_table,
                        rules=desid_rules,
                        species_mw=species_mw,
                        msfx2=msfx2_2d,
                        diag_species_idx=diag_species_idx if gr_diag_list is not None else None,
                        diag_n_species=diag_n_spc if gr_diag_list is not None else 0,
                        diag_per_stream=gr_diag_list,
                    )
                    if diag_layer_profiles is not None and gr_diag_list is not None:
                        for si, s_prof in enumerate(gr_diag_list):
                            nl_c = min(s_prof.shape[0], nz)
                            diag_layer_profiles[
                                t, diag_src_idx[diag_gridded_names[si]], :nl_c, :
                            ] += s_prof[:nl_c]
                else:
                    max_emis_lays = 1
                    for _, reader in stream_readers:
                        ds_e0 = reader.datasets[0]
                        if "LAY" in ds_e0.dimensions:
                            max_emis_lays = max(max_emis_lays, int(ds_e0.dimensions["LAY"].size))
                    emis_mol_s = np.zeros((max_emis_lays, ny, nx, n_spc), dtype=np.float64)
                    nr_emis_mol_s = np.zeros(
                        (max_emis_lays, ny, nx, len(nr_names_eff)), dtype=np.float64
                    )
                    aero_mass_g_s = None
                    aero_num_s = None
                    aero_srf_m2_s = None
                    for si, (_, reader) in enumerate(stream_readers):
                        avail_e = reader.variables
                        for i, spc in enumerate(mech_species):
                            if spc in avail_e:
                                arr_e = reader.read(spc, t, target_ts)
                                if arr_e.ndim == 2:
                                    arr_e = arr_e[None, :, :]
                                emis_mol_s[: arr_e.shape[0], :, :, i] += arr_e
                                if diag_layer_profiles is not None:
                                    d_idx = diag_species_idx.get(spc.upper())
                                    if d_idx is not None:
                                        nl_c = min(arr_e.shape[0], nz)
                                        diag_layer_profiles[
                                            t, diag_src_idx[diag_gridded_names[si]], :nl_c, d_idx
                                        ] += np.sum(arr_e[:nl_c], axis=(1, 2))
                        for i, spc in enumerate(nr_names_eff):
                            if spc in avail_e:
                                arr_e = reader.read(spc, t, target_ts)
                                if arr_e.ndim == 2:
                                    arr_e = arr_e[None, :, :]
                                nr_emis_mol_s[: arr_e.shape[0], :, :, i] += arr_e
                            if enable_abflux and bidi_fert_nh3 and spc == "NH3" and "NH3_FERT" in avail_e:
                                arr_f = reader.read("NH3_FERT", t, target_ts)
                                if arr_f.ndim == 2:
                                    arr_f = arr_f[None, :, :]
                                in_b_f, u_conv_f, is_area_f = parse_emis_units(
                                    reader.var_units("NH3_FERT")
                                )
                                if is_area_f:
                                    area_f = _area_grid_3d(dx1, dx2, msfx2_2d)
                                    arr_f = arr_f * (u_conv_f * area_f)
                                elif u_conv_f != 1.0:
                                    arr_f = arr_f * u_conv_f
                                if in_b_f == "MASS":
                                    arr_f = arr_f / float(species_mw.get("NH3", 17.0))
                                nr_emis_mol_s[: arr_f.shape[0], :, :, i] -= arr_f
                    if enable_abflux and bidi_fert_nh3 and "NH3" in nr_names_eff:
                        nh3_i = nr_names_eff.index("NH3")
                        nr_emis_mol_s[:, :, :, nh3_i] = np.maximum(
                            nr_emis_mol_s[:, :, :, nh3_i], 0.0
                        )

                # Shared soil / rainfall 2D fields used by BEIS4 soil NO, M3Dry, STAGE, and CLDPROC
                soim1_2d = None
                sltyp_2d = None
                rn_2d = None
                rc_2d = None
                if (
                    use_m3dry
                    or use_stage
                    or online_aero_depv
                    or use_soil_no
                    or enable_cldproc
                    or enable_wbdust
                    or (enable_ltng and mf_ltng is None)
                ):
                    if use_m3dry or use_stage or online_aero_depv or use_soil_no or enable_wbdust:
                        soim1_2d = (
                            mf_m2d.read("SOIM1", t, target_ts)[0]
                            if "SOIM1" in mf_m2d.variables
                            else np.full((ny, nx), 0.2, dtype=np.float64)
                        )
                        if "SLTYP" in mf_m2d.variables:
                            sltyp_2d = mf_m2d.read("SLTYP", t, target_ts)[0]
                        elif sltyp_static is not None:
                            sltyp_2d = sltyp_static
                    # CMAQ ASX_DATA_MOD.F L702-710 prefers RNA/RCA over RN/RC when available (both [cm])
                    if "RNA" in mf_m2d.variables:
                        rn_2d = mf_m2d.read("RNA", t, target_ts)[0]
                    elif "RN" in mf_m2d.variables:
                        rn_2d = mf_m2d.read("RN", t, target_ts)[0]
                    if "RCA" in mf_m2d.variables:
                        rc_2d = mf_m2d.read("RCA", t, target_ts)[0]
                    elif "RC" in mf_m2d.variables:
                        rc_2d = mf_m2d.read("RC", t, target_ts)[0]

                if enable_beis4:
                    assert beis4_table is not None and beis_avg_s is not None and beis_avg_w is not None
                    rgrnd_2d = mf_m2d.read("RGRND", t, target_ts)[0]
                    soit1_2d = (
                        mf_m2d.read("SOIT1", t, target_ts)[0]
                        if "SOIT1" in mf_m2d.variables
                        else None
                    )
                    soit2_2d = (
                        mf_m2d.read("SOIT2", t, target_ts)[0]
                        if "SOIT2" in mf_m2d.variables
                        else (soit1_2d if soit1_2d is not None else tempg_2d)
                    )
                    cosz_beis = (
                        mf_m2d.read("COSZEN", t, target_ts)[0]
                        if "COSZEN" in mf_m2d.variables
                        else np.asarray(cos_sza_t, dtype=np.float64)
                    )
                    biog_mol_s = np.asarray(
                        beis4_speciated_emissions(
                            beis4_table,
                            avgemis_s=jnp.asarray(beis_avg_s, dtype=jnp.float64),
                            avgemis_w=jnp.asarray(beis_avg_w, dtype=jnp.float64),
                            soit2=jnp.asarray(soit2_2d, dtype=jnp.float64),
                            temp2=jnp.asarray(temp2_2d, dtype=jnp.float64),
                            tempg=jnp.asarray(tempg_2d, dtype=jnp.float64),
                            q2=jnp.asarray(q2_2d, dtype=jnp.float64),
                            rh2=rh2_2d,
                            prsfc=jnp.asarray(prsfc_2d, dtype=jnp.float64),
                            rgrnd=jnp.asarray(rgrnd_2d, dtype=jnp.float64),
                            coszen=jnp.asarray(cosz_beis, dtype=jnp.float64),
                            ustar=jnp.asarray(ustar, dtype=jnp.float64),
                            ra=ra_2d,
                            rs=rs_2d,
                            lai=jnp.asarray(lai_2d, dtype=jnp.float64),
                        ),
                        dtype=np.float64,
                    )
                    if diag_layer_profiles is not None:
                        biog_si = diag_src_idx["beis_biogenic"]
                        for di, mi in diag_mech_pairs:
                            diag_layer_profiles[t, biog_si, 0, di] += float(
                                np.sum(biog_mol_s[..., mi])
                            )
                    if use_soil_no:
                        assert (
                            soil_no_state is not None
                            and beis_growagno is not None
                            and beis_ngrowagno is not None
                            and beis_nonagno is not None
                            and soim1_2d is not None
                        )
                        if wsat_static is not None:
                            wsat_2d = wsat_static
                        elif "WSAT_PX" in mf_m2d.variables:
                            wsat_2d = mf_m2d.read("WSAT_PX", t, target_ts)[0]
                        elif sltyp_2d is not None:
                            wsat_2d = soil_wsat_from_sltyp(sltyp_2d, wrf_v4p=wrf_v4p_soil)
                        else:
                            wsat_2d = np.full((ny, nx), 0.451, dtype=np.float64)
                        sltyp_eff = (
                            sltyp_2d
                            if sltyp_2d is not None
                            else np.where(lw_2d > 0.5, 6.0, 14.0)
                        )
                        rain_hr_2d = (
                            (rn_2d if rn_2d is not None else 0.0)
                            + (rc_2d if rc_2d is not None else 0.0)
                        )
                        if not isinstance(rain_hr_2d, np.ndarray):
                            rain_hr_2d = np.zeros((ny, nx), dtype=np.float64)
                        use_soilt_hrno = soit1_2d is not None
                        nopol_2d, soil_no_state = hrno_step(
                            soil_no_state,
                            growagno=jnp.asarray(beis_growagno, dtype=jnp.float64),
                            ngrowagno=jnp.asarray(beis_ngrowagno, dtype=jnp.float64),
                            nonagno=jnp.asarray(beis_nonagno, dtype=jnp.float64),
                            temp2=jnp.asarray(temp2_2d, dtype=jnp.float64),
                            rain_hr_cm=jnp.asarray(rain_hr_2d, dtype=jnp.float64),
                            jdate=jdate,
                            jtime=jtime,
                            soit1=(
                                jnp.asarray(soit1_2d, dtype=jnp.float64)
                                if use_soilt_hrno
                                else None
                            ),
                            soim1=jnp.asarray(soim1_2d, dtype=jnp.float64),
                            wsat=jnp.asarray(wsat_2d, dtype=jnp.float64),
                            sltyp=jnp.asarray(sltyp_eff, dtype=jnp.float64),
                            px_lsm=True,
                            use_soilt=use_soilt_hrno,
                        )
                        no_empl_2d = np.where(
                            np.asarray(nopol_2d, dtype=np.float64) > 0.0,
                            np.asarray(nopol_2d, dtype=np.float64) * HR2SEC,
                            0.0,
                        )
                        if t == soil_handoff_t:
                            soil_no_handoff = soil_no_state
                            soil_no_handoff_ts = (
                                mf_m3d.timestamps[n_steps - 1]
                                if n_steps >= 2
                                else target_ts
                            )
                        soil_no_mol_s = no_empl_2d[..., None] * np.asarray(
                            beis4_table.no_mlfac, dtype=np.float64
                        )
                        if diag_layer_profiles is not None:
                            soil_si = diag_src_idx["soil_no"]
                            for di, mi in diag_mech_pairs:
                                diag_layer_profiles[t, soil_si, 0, di] += float(
                                    np.sum(soil_no_mol_s[..., mi])
                                )
                    if beis4_per_step:
                        # Biogenic VOCs are evaluated per sync step in the driver
                        # (CMAQ GET_BEIS at the step midpoint); keep only soil NO here.
                        if beis_dad_year0 is None:
                            beis_dad_year0 = int(jdate) // 1000
                        beis_met_t = _build_beis_met_2d(
                            jdate=int(jdate),
                            jtime=int(jtime),
                            year0=beis_dad_year0,
                            temp2=temp2_2d,
                            tempg=tempg_2d,
                            q2=q2_2d,
                            prsfc=prsfc_2d,
                            rgrnd=rgrnd_2d,
                            ustar=np.asarray(ustar, dtype=np.float64),
                            ra_kw=ra_kw,
                            rs_kw=rs_kw,
                            lai=lai_2d,
                            soit2=soit2_2d,
                            lat=lat,
                            lon=lon,
                            avgemis_s=beis_avg_s,
                            avgemis_w=beis_avg_w,
                            mlfac=np.asarray(beis4_table.mlfac, dtype=np.float64),
                        )
                        biog_mol_s = (
                            soil_no_mol_s if use_soil_no else np.zeros_like(biog_mol_s)
                        )
                    elif use_soil_no:
                        biog_mol_s = biog_mol_s + soil_no_mol_s
                    emis_mol_s[0] += biog_mol_s

                if use_pt3d:
                    pt_diag_list: list[np.ndarray] | None = (
                        [] if diag_layer_profiles is not None else None
                    )
                    (
                        pt_gas,
                        pt_nr,
                        pt_am,
                        pt_an,
                        pt_as,
                        pt_lays,
                    ) = apply_pt3d_desid_and_aero_emis(
                        pt3d_readers,
                        t,
                        target_ts,
                        ny=ny,
                        nx=nx,
                        dx1=dx1,
                        dx2=dx2,
                        zf=zf,
                        zh=zh,
                        ta=ta,
                        qv=qv,
                        dens=dens,
                        u_cstag=u,
                        v_cstag=v,
                        hfx=hfx,
                        pbl=pbl,
                        temp2=temp2_2d,
                        ustar=ustar,
                        prsfc=prsfc_2d,
                        x3face=x3face,
                        vgtop=vgtop_pa,
                        mech_species=mech_species,
                        nr_names=nr_names_eff,
                        aero_table=aero_table,
                        rules=desid_rules,
                        species_mw=species_mw,
                        use_desid=use_desid,
                        ipvert=pt3d_ipvert,
                        emlays=pt3d_max_lays,
                        msfx2=msfx2_2d,
                        diag_species_idx=diag_species_idx if pt_diag_list is not None else None,
                        diag_n_species=diag_n_spc if pt_diag_list is not None else 0,
                        diag_per_stream=pt_diag_list,
                    )
                    if diag_layer_profiles is not None and pt_diag_list is not None:
                        for si, s_prof in enumerate(pt_diag_list):
                            nl_c = min(s_prof.shape[0], nz)
                            diag_layer_profiles[
                                t, diag_src_idx[diag_point_names[si]], :nl_c, :
                            ] += s_prof[:nl_c]
                    if pt_lays > max_emis_lays:
                        pad_l = pt_lays - max_emis_lays
                        emis_mol_s = np.pad(emis_mol_s, ((0, pad_l), (0, 0), (0, 0), (0, 0)))
                        nr_emis_mol_s = np.pad(nr_emis_mol_s, ((0, pad_l), (0, 0), (0, 0), (0, 0)))
                        if aero_mass_g_s is not None:
                            aero_mass_g_s = np.pad(
                                aero_mass_g_s, ((0, pad_l), (0, 0), (0, 0), (0, 0), (0, 0))
                            )
                        if aero_num_s is not None:
                            aero_num_s = np.pad(aero_num_s, ((0, pad_l), (0, 0), (0, 0), (0, 0)))
                        if aero_srf_m2_s is not None:
                            aero_srf_m2_s = np.pad(
                                aero_srf_m2_s, ((0, pad_l), (0, 0), (0, 0), (0, 0))
                            )
                        max_emis_lays = pt_lays
                    emis_mol_s[:pt_lays] += pt_gas
                    if nr_emis_mol_s.shape[-1] > 0:
                        nr_emis_mol_s[:pt_lays] += pt_nr
                    if pt_am is not None:
                        if aero_mass_g_s is None:
                            aero_mass_g_s = np.zeros(
                                (max_emis_lays, ny, nx, pt_am.shape[3], pt_am.shape[4]),
                                dtype=np.float64,
                            )
                            aero_num_s = np.zeros((max_emis_lays, ny, nx, N_MODE), dtype=np.float64)
                            aero_srf_m2_s = np.zeros(
                                (max_emis_lays, ny, nx, N_MODE), dtype=np.float64
                            )
                        aero_mass_g_s[:pt_lays] += pt_am
                        assert aero_num_s is not None and aero_srf_m2_s is not None
                        assert pt_an is not None and pt_as is not None
                        aero_num_s[:pt_lays] += pt_an
                        aero_srf_m2_s[:pt_lays] += pt_as

                # Inline CMAQ v6.0 lightning NO (LTNG_DEFN.F): injects across all nz layers
                if enable_ltng and no_spc_idx is not None:
                    assert (
                        ltng_ocnmask_2d is not None
                        and ltng_iccg_sum_2d is not None
                        and ltng_iccg_win_2d is not None
                    )
                    iccg_2d = select_seasonal_iccg(ltng_iccg_sum_2d, ltng_iccg_win_2d, jdate)
                    cell_area_km2 = _cell_area_m2(dx1, dx2) * 1.0e-6
                    if mf_ltng is not None:
                        assert ltng_var_name is not None
                        ltng_ts = target_ts
                        if (
                            ltng_ts is not None
                            and mf_ltng.has_time_metadata
                            and len(mf_ltng._ts_secs) > 0
                        ):
                            can_lt = _canonicalize_ioapi_timestamp(ltng_ts[0], ltng_ts[1])
                            dt_over = _ioapi_to_epoch_seconds(can_lt[0], can_lt[1]) - float(
                                mf_ltng._ts_secs[-1]
                            )
                            if 0.0 < dt_over <= 3600.0:
                                # End-of-day boundary frame (e.g. 24:00): hold last hour constant
                                ltng_ts = mf_ltng.timestamps[-1]
                        lnt_2d = mf_ltng.read(ltng_var_name, min(t, len(mf_ltng) - 1), ltng_ts)[0]
                        vdemis_lt = np.asarray(
                            compute_ltng_no(
                                lnt_2d,
                                ltng_ocnmask_2d,
                                iccg_2d,
                                prsfc_2d,
                                x3face,
                                vgtop=vgtop_pa,
                                cell_area_km2=cell_area_km2,
                                molsncg=ltng_molsncg,
                                molsnic=ltng_molsnic,
                                use_ltng_data=True,
                            ),
                            dtype=np.float64,
                        )
                    else:
                        rc_lt = rc_2d if rc_2d is not None else np.zeros((ny, nx), dtype=np.float64)
                        vdemis_lt = np.asarray(
                            compute_ltng_no(
                                None,
                                ltng_ocnmask_2d,
                                iccg_2d,
                                prsfc_2d,
                                x3face,
                                vgtop=vgtop_pa,
                                cell_area_km2=cell_area_km2,
                                molsncg=ltng_molsncg,
                                molsnic=ltng_molsnic,
                                use_ltng_data=False,
                                rc=rc_lt,
                                slope=ltng_slope_2d,
                                intercept=ltng_intercept_2d,
                                slope_lg=ltng_slope_lg_2d,
                                intercept_lg=ltng_intercept_lg_2d,
                            ),
                            dtype=np.float64,
                        )
                    if np.any(vdemis_lt > 0.0):
                        if emis_mol_s.shape[0] < nz:
                            emis_mol_s = np.pad(
                                emis_mol_s,
                                ((0, nz - emis_mol_s.shape[0]), (0, 0), (0, 0), (0, 0)),
                            )
                        emis_mol_s[:nz, :, :, no_spc_idx] += vdemis_lt
                    if diag_layer_profiles is not None and "NO" in diag_species_idx:
                        diag_layer_profiles[
                            t, diag_src_idx["lightning"], :nz, diag_species_idx["NO"]
                        ] += np.sum(vdemis_lt, axis=(1, 2))

                # Inline CMAQ v6.0 marine DMS emissions (MGEMIS.F DIMETHYLSULFIDE) -> layer-0 gas DMS
                if enable_mgemis and dms_spc_idx is not None and dms_ocean_2d is not None:
                    if "WSPD10" in mf_m2d.variables:
                        w10_mg = mf_m2d.read("WSPD10", t, target_ts)[0]
                    elif "WIND10" in mf_m2d.variables:
                        w10_mg = mf_m2d.read("WIND10", t, target_ts)[0]
                    else:
                        w10_mg = np.zeros((ny, nx), dtype=np.float64)
                    tseasfc_mg = (
                        mf_m2d.read("TSEASFC", t, target_ts)[0]
                        if "TSEASFC" in mf_m2d.variables
                        else tempg_2d
                    )
                    # CMAQ centralized_io_module.F L6176-6177 zeroes OPEN/SURF < 0.001
                    open_mg = np.where(open_2d < CMAQ_MIN_OCEAN_FRAC, 0.0, open_2d)
                    surf_mg = np.where(surf_2d < CMAQ_MIN_OCEAN_FRAC, 0.0, surf_2d)
                    vdemis_dms = np.asarray(
                        compute_mgemis_dms(
                            ofrac=open_mg,
                            sfrac=surf_mg,
                            dms_l=dms_ocean_2d,
                            tseasfc=tseasfc_mg,
                            wspd10=w10_mg,
                            seaice=seaice_2d,
                            cell_area_m2=_cell_area_m2(dx1, dx2),
                            msfx2=msfx2_2d if msfx2_2d is not None else 1.0,
                        ),
                        dtype=np.float64,
                    )
                    emis_mol_s[0, :, :, dms_spc_idx] += vdemis_dms
                    if diag_layer_profiles is not None and "DMS" in diag_species_idx:
                        diag_layer_profiles[
                            t, diag_src_idx["mgemis_dms"], 0, diag_species_idx["DMS"]
                        ] += float(np.sum(vdemis_dms))

                # Independently trim trailing all-zero upper layers for gas, NR, and aero
                # (keeps aerosol emission arrays compact even when lightning reaches layer nz)
                def _trim_emis_lays(arr: np.ndarray) -> np.ndarray:
                    if arr.shape[0] <= 1:
                        return arr
                    axes = tuple(range(1, arr.ndim))
                    nz_lay = np.any(arr != 0.0, axis=axes)
                    active_idx = np.nonzero(nz_lay)[0]
                    trim_l = int(active_idx[-1]) + 1 if active_idx.size > 0 else 1
                    return arr[:trim_l]

                emis_mol_s = _trim_emis_lays(emis_mol_s)
                gas_emis_lays = emis_mol_s.shape[0]

                if nr_emis_mol_s.shape[-1] > 0:
                    nr_emis_mol_s = _trim_emis_lays(nr_emis_mol_s)
                nr_emis_lays = nr_emis_mol_s.shape[0]

                aero_emis_lays = 1
                if aero_mass_g_s is not None and aero_num_s is not None and aero_srf_m2_s is not None:
                    if aero_mass_g_s.shape[0] > 1:
                        nz_ae = np.any(aero_mass_g_s != 0.0, axis=(1, 2, 3, 4))
                        act_ae = np.nonzero(nz_ae)[0]
                        aero_emis_lays = int(act_ae[-1]) + 1 if act_ae.size > 0 else 1
                        aero_mass_g_s = aero_mass_g_s[:aero_emis_lays]
                        aero_num_s = aero_num_s[:aero_emis_lays]
                        aero_srf_m2_s = aero_srf_m2_s[:aero_emis_lays]
                    else:
                        aero_emis_lays = aero_mass_g_s.shape[0]

                emis_ppmv_s = convert_emis_mol_s_to_ppmv_s(
                    emis_mol_s, rhoj, dx1, dx2, x3face=x3face
                )
                if gas_emis_lays == 1:
                    emis_ppmv_s = emis_ppmv_s[0]

                if use_nr and len(nr_names_eff) > 0:
                    nr_e = convert_emis_mol_s_to_ppmv_s(
                        nr_emis_mol_s, rhoj, dx1, dx2, x3face=x3face
                    )
                    nr_emis_ppmv_s = nr_e[0] if nr_emis_lays == 1 else nr_e

                if aero_mass_g_s is not None and aero_num_s is not None and aero_srf_m2_s is not None:
                    am_in = aero_mass_g_s[0] if aero_emis_lays == 1 else aero_mass_g_s
                    an_in = aero_num_s[0] if aero_emis_lays == 1 else aero_num_s
                    as_in = aero_srf_m2_s[0] if aero_emis_lays == 1 else aero_srf_m2_s
                    aero_emis_state = convert_aero_emis_to_conc_rate(
                        am_in, an_in, as_in, rhoj, dens, dx1, dx2, x3face=x3face
                    )

                # Inline CMAQ v6.0 sea-spray aerosol emissions (SSEMIS.F) -> layer-0 aero_emis
                if enable_ssemis:
                    assert aero_table is not None
                    w10_ss = (
                        mf_m2d.read("WSPD10", t, target_ts)[0]
                        if "WSPD10" in mf_m2d.variables
                        else np.full((ny, nx), 3.0, dtype=np.float64)
                    )
                    tseasfc_ss = (
                        mf_m2d.read("TSEASFC", t, target_ts)[0]
                        if "TSEASFC" in mf_m2d.variables
                        else tempg_2d
                    )
                    ss_out = compute_ssemis(
                        ofrac=open_2d,
                        sfrac=surf_2d,
                        pres=pres_pa[0],
                        temp=ta[0],
                        qv=qv[0],
                        u10=w10_ss,
                        tseasfc=tseasfc_ss,
                        dz1=zf[0],
                    )
                    if aero_emis_state is None:
                        aero_emis_state = AeroState(
                            mass=jnp.zeros(
                                (ny, nx, aero_table.n_aerospc, N_MODE), dtype=jnp.float64
                            ),
                            num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                            srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                        )
                    aero_emis_state = add_seaspray_to_aero_emis(
                        aero_emis_state, ss_out, aero_table
                    )
                    if diag_seaspray_mass_g_s is not None:
                        ds0_ss = float(np.abs(x3face[1] - x3face[0]))
                        v_phys_0 = (rhoj[0] * ds0_ss * _cell_area_m2(dx1, dx2)) / dens[0]
                        diag_seaspray_mass_g_s[t] = float(
                            np.sum(
                                (
                                    np.asarray(ss_out.eseas_j, dtype=np.float64)
                                    + np.asarray(ss_out.eseas_k, dtype=np.float64)
                                )
                                * v_phys_0
                            )
                        )

                # Offline CMAQ v6.0 windblown dust emissions (DUST_EMIS.F) -> layer-0 aero_emis
                if enable_wbdust:
                    assert aero_table is not None and wbdust_lufrac_nxy is not None
                    w10_du = (
                        mf_m2d.read("WSPD10", t, target_ts)[0]
                        if "WSPD10" in mf_m2d.variables
                        else np.full((ny, nx), 3.0, dtype=np.float64)
                    )
                    veg_du = (
                        mf_m2d.read("VEG", t, target_ts)[0]
                        if "VEG" in mf_m2d.variables
                        else np.full((ny, nx), 0.5, dtype=np.float64)
                    )
                    lw_du = (
                        lwmask_2d
                        if lwmask_2d is not None
                        else np.where(sw_t > 0.5, 0.0, 1.0)
                    )
                    sltyp_du = (
                        sltyp_2d
                        if sltyp_2d is not None
                        else np.full((ny, nx), 3.0, dtype=np.float64)
                    )
                    soim1_du = (
                        soim1_2d
                        if soim1_2d is not None
                        else np.full((ny, nx), 0.2, dtype=np.float64)
                    )
                    rn_du = rn_2d if rn_2d is not None else np.zeros((ny, nx), dtype=np.float64)
                    rc_du = rc_2d if rc_2d is not None else np.zeros((ny, nx), dtype=np.float64)
                    clay_du = mf_m2d.read("CLAY_PX", t, target_ts)[0] if has_px_soil else None
                    csand_du = mf_m2d.read("CSAND_PX", t, target_ts)[0] if has_px_soil else None
                    fmsand_du = mf_m2d.read("FMSAND_PX", t, target_ts)[0] if has_px_soil else None
                    dust_out = compute_wbdust_emis(
                        lufrac=wbdust_lufrac_nxy,
                        lwmask=lw_du,
                        sltyp=sltyp_du,
                        soim1=soim1_du,
                        wspd10=w10_du,
                        rn=rn_du,
                        rc=rc_du,
                        snocov=snocov_2d,
                        veg=veg_du,
                        dens1=dens[0],
                        dz1=zf[0],
                        jdate=jdate,
                        clay_px=clay_du,
                        csand_px=csand_du,
                        fmsand_px=fmsand_du,
                        pv=wbdust_pv_2d,
                        npv=wbdust_npv_2d,
                        brown_veg=wbdust_use_brown,
                        wrf_v4p=wrf_v4p_soil,
                    )
                    if aero_emis_state is None:
                        aero_emis_state = AeroState(
                            mass=jnp.zeros(
                                (ny, nx, aero_table.n_aerospc, N_MODE), dtype=jnp.float64
                            ),
                            num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                            srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                        )
                    aero_emis_state = add_wbdust_to_aero_emis(
                        aero_emis_state, dust_out, aero_table
                    )

                # Dry deposition velocities: M3Dry or STAGE (gas + NR) and AERO_DEPV / STAGE_E20 (aerosol)
                ctx = {"ta": ta, "pres_atm": pres_atm, "h2o": h2o_ppmv, "zf": zf, "pbl": pbl}
                nr_vd = None
                z0_2d = None
                wr_2d = None
                soim2_2d_st = None
                soit2_2d_st = None
                wsat_st = wfc_st = wwlt_st = wres_st = bslp_st = None
                if use_m3dry or use_stage or online_aero_depv:
                    # CMAQ ASX_DATA_MOD.F L932 reads 'ZRUF' from MET_CRO_2D into Met_Data%Z0
                    if "ZRUF" in mf_m2d.variables:
                        z0_2d = mf_m2d.read("ZRUF", t, target_ts)[0]
                    elif "Z0" in mf_m2d.variables:
                        z0_2d = mf_m2d.read("Z0", t, target_ts)[0]
                    else:
                        z0_2d = np.full((ny, nx), 0.1, dtype=np.float64)
                    wr_2d = mf_m2d.read("WR", t, target_ts)[0] if "WR" in mf_m2d.variables else None

                if use_stage or online_aero_depv:
                    assert soim1_2d is not None and stage_lufrac_static is not None
                    soim2_2d_st = (
                        mf_m2d.read("SOIM2", t, target_ts)[0]
                        if "SOIM2" in mf_m2d.variables
                        else soim1_2d
                    )
                    soit2_2d_st = (
                        mf_m2d.read("SOIT2", t, target_ts)[0]
                        if "SOIT2" in mf_m2d.variables
                        else tempg_2d
                    )
                    sltyp_eff = (
                        sltyp_2d
                        if sltyp_2d is not None
                        else np.full((ny, nx), 3.0, dtype=np.float64)
                    )
                    wsat_st, wfc_st, wwlt_st, wres_st, bslp_st = soil_hydrology_from_sltyp(
                        sltyp_eff, wrf_v4p=wrf_v4p_soil
                    )

                if use_stage:
                    assert (
                        stage_table is not None
                        and z0_2d is not None
                        and soim1_2d is not None
                        and soim2_2d_st is not None
                        and soit2_2d_st is not None
                        and wsat_st is not None
                        and wfc_st is not None
                        and wwlt_st is not None
                        and wres_st is not None
                        and bslp_st is not None
                        and stage_lufrac_static is not None
                    )
                    rgrnd_st = (
                        mf_m2d.read("RGRND", t, target_ts)[0]
                        if "RGRND" in mf_m2d.variables
                        else np.zeros((ny, nx), dtype=np.float64)
                    )
                    vd_surr, hcho_bidi_surr = stage_compute_surrogate_vd_and_hcho_bidi(
                        stage_table,
                        temp2=jnp.asarray(temp2_2d, dtype=jnp.float64),
                        tempg=jnp.asarray(tempg_2d, dtype=jnp.float64),
                        q2=jnp.asarray(q2_2d, dtype=jnp.float64),
                        qss_grnd=qss_grnd_2d,
                        ustar=jnp.asarray(ustar, dtype=jnp.float64),
                        ra=ra_2d,
                        rs=rs_2d,
                        rgrnd=jnp.asarray(rgrnd_st, dtype=jnp.float64),
                        lai=jnp.asarray(lai_2d, dtype=jnp.float64),
                        veg=jnp.asarray(veg_2d, dtype=jnp.float64),
                        z0=jnp.asarray(z0_2d, dtype=jnp.float64),
                        zh1=jnp.asarray(zh[0], dtype=jnp.float64),
                        soim1=jnp.asarray(soim1_2d, dtype=jnp.float64),
                        soim2=jnp.asarray(soim2_2d_st, dtype=jnp.float64),
                        soit2=jnp.asarray(soit2_2d_st, dtype=jnp.float64),
                        wsat=jnp.asarray(wsat_st, dtype=jnp.float64),
                        wfc=jnp.asarray(wfc_st, dtype=jnp.float64),
                        wwlt=jnp.asarray(wwlt_st, dtype=jnp.float64),
                        wres=jnp.asarray(wres_st, dtype=jnp.float64),
                        bslp=jnp.asarray(bslp_st, dtype=jnp.float64),
                        snocov=jnp.asarray(snocov_2d, dtype=jnp.float64),
                        lwmask=jnp.asarray(lw_2d, dtype=jnp.float64),
                        ocean=jnp.asarray(open_2d, dtype=jnp.float64),
                        szone=jnp.asarray(surf_2d, dtype=jnp.float64),
                        seaice=jnp.asarray(seaice_2d, dtype=jnp.float64),
                        stage_lufrac=jnp.asarray(stage_lufrac_static, dtype=jnp.float64),
                        wr=jnp.asarray(wr_2d, dtype=jnp.float64) if wr_2d is not None else None,
                        rn=jnp.asarray(rn_2d, dtype=jnp.float64) if rn_2d is not None else None,
                        rc=jnp.asarray(rc_2d, dtype=jnp.float64) if rc_2d is not None else None,
                        frac_ir=(
                            jnp.asarray(ep_day["frac_ir"], dtype=jnp.float64)
                            if ep_day is not None
                            else None
                        ),
                    )
                    vd_gas_j, vd_nr_j = map_stage_surrogate_vd_to_species(stage_table, vd_surr)
                    vd = np.asarray(vd_gas_j, dtype=np.float64)
                    if use_nr and len(nr_names_eff) > 0:
                        nr_vd = np.asarray(vd_nr_j, dtype=np.float64)
                    if stage_gas_per_step:
                        f64 = lambda a: jnp.asarray(np.asarray(a, dtype=np.float64), dtype=jnp.float64)  # noqa: E731
                        stage_gas_met_t = StageGasMet2D(
                            temp2=f64(temp2_2d),
                            tempg=f64(tempg_2d),
                            q2=f64(q2_2d),
                            prsfc=f64(prsfc_2d),
                            ustar=f64(ustar),
                            radyni=f64(_conductance_from_kw(ra_kw, "radyni", "ra")),
                            rstomi=f64(_conductance_from_kw(rs_kw, "rstomi", "rs")),
                            rgrnd=f64(rgrnd_st),
                            lai=f64(lai_2d),
                            veg=f64(veg_2d),
                            z0=f64(z0_2d),
                            soim1=f64(soim1_2d),
                            soim2=f64(soim2_2d_st),
                            soit2=f64(soit2_2d_st),
                            wsat=f64(wsat_st),
                            wfc=f64(wfc_st),
                            wwlt=f64(wwlt_st),
                            wres=f64(wres_st),
                            bslp=f64(bslp_st),
                            snocov=f64(snocov_2d),
                            lwmask=f64(lw_2d),
                            ocean=f64(open_2d),
                            szone=f64(surf_2d),
                            seaice=f64(seaice_2d),
                            stage_lufrac=f64(stage_lufrac_static),
                            table=stage_table,
                            wr=f64(wr_2d) if wr_2d is not None else None,
                            rn=f64(rn_2d) if rn_2d is not None else None,
                            rc=f64(rc_2d) if rc_2d is not None else None,
                            frac_ir=f64(ep_day["frac_ir"]) if ep_day is not None else None,
                        )
                    if enable_hcho_bidi:
                        # CMAQ v6.0 STAGE_MOD.F L578-581 & L626-648 / STAGE_vdiffacmx.F L652-661:
                        # Unconditional stomatal HCHO compensation point (Shutter et al. 2024
                        # Eq. 8) yields a purely meteorological upward flux Bidi_Emis [ppmV m s^-1]
                        # applied to every species mapped to VD_HCHO (FORM and FORM_PRIMARY in
                        # CB6r5; HCHO in CRACMM). Dividing by ZF(1) = RDEPVHT^-1 gives [ppmV s^-1].
                        hcho_gas_j, hcho_nr_j = map_stage_hcho_bidi_to_species(
                            stage_table, hcho_bidi_surr
                        )
                        zf0_pos = zf[0] > 0.0
                        inv_zf0 = np.where(zf0_pos, 1.0 / np.where(zf0_pos, zf[0], 1.0), 0.0)[
                            ..., None
                        ]
                        hcho_gas_rate = np.asarray(hcho_gas_j, dtype=np.float64) * inv_zf0
                        # Per-step STAGE adds this flux in the driver instead (CMAQ timing)
                        if np.any(hcho_gas_rate != 0.0) and not stage_gas_per_step:
                            if emis_ppmv_s.ndim == 3:
                                emis_ppmv_s = emis_ppmv_s + hcho_gas_rate
                            else:
                                emis_ppmv_s = emis_ppmv_s.copy()
                                emis_ppmv_s[0] += hcho_gas_rate
                        if diag_layer_profiles is not None:
                            ds0_hc = float(np.abs(x3face[1] - x3face[0]))
                            ppmv_to_mol_0 = (
                                (rhoj[0] * ds0_hc * 1.0e3 / MWAIR_G_MOL)
                                * _cell_area_m2(dx1, dx2)
                                * 1.0e-6
                            )
                            hc_si = diag_src_idx["hcho_bidi"]
                            for di, mi in diag_mech_pairs:
                                diag_layer_profiles[t, hc_si, 0, di] += float(
                                    np.sum(hcho_gas_rate[..., mi] * ppmv_to_mol_0)
                                )
                        if use_nr and nr_emis_ppmv_s is not None and len(nr_names_eff) > 0:
                            hcho_nr_rate = np.asarray(hcho_nr_j, dtype=np.float64) * inv_zf0
                            if np.any(hcho_nr_rate != 0.0) and not stage_gas_per_step:
                                if nr_emis_ppmv_s.ndim == 3:
                                    nr_emis_ppmv_s = nr_emis_ppmv_s + hcho_nr_rate
                                else:
                                    nr_emis_ppmv_s = nr_emis_ppmv_s.copy()
                                    nr_emis_ppmv_s[0] += hcho_nr_rate
                elif use_m3dry:
                    assert m3dry_table is not None and z0_2d is not None
                    assert soim1_2d is not None
                    if wfc_static is not None:
                        wfc_2d = wfc_static
                    elif "WFC_PX" in mf_m2d.variables:
                        wfc_2d = mf_m2d.read("WFC_PX", t, target_ts)[0]
                    elif sltyp_2d is not None:
                        wfc_2d = soil_wfc_from_sltyp(sltyp_2d, wrf_v4p=wrf_v4p_soil)
                    else:
                        wfc_2d = np.full((ny, nx), 0.255, dtype=np.float64)

                    w10_2d = (
                        mf_m2d.read("WSPD10", t, target_ts)[0]
                        if "WSPD10" in mf_m2d.variables
                        else None
                    )
                    vd_surr = m3dry_compute_surrogate_vd(
                        m3dry_table,
                        temp2=jnp.asarray(temp2_2d, dtype=jnp.float64),
                        tempg=jnp.asarray(tempg_2d, dtype=jnp.float64),
                        q2=jnp.asarray(q2_2d, dtype=jnp.float64),
                        qss_grnd=qss_grnd_2d,
                        rh2=rh2_2d,
                        ustar=jnp.asarray(ustar, dtype=jnp.float64),
                        ra=ra_2d,
                        rs=rs_2d,
                        lai=jnp.asarray(lai_2d, dtype=jnp.float64),
                        veg=jnp.asarray(veg_2d, dtype=jnp.float64),
                        z0=jnp.asarray(z0_2d, dtype=jnp.float64),
                        soim1=jnp.asarray(soim1_2d, dtype=jnp.float64),
                        wfc=jnp.asarray(wfc_2d, dtype=jnp.float64),
                        snocov=jnp.asarray(snocov_2d, dtype=jnp.float64),
                        lwmask=jnp.asarray(lw_2d, dtype=jnp.float64),
                        ocean=jnp.asarray(open_2d, dtype=jnp.float64),
                        szone=jnp.asarray(surf_2d, dtype=jnp.float64),
                        seaice=jnp.asarray(seaice_2d, dtype=jnp.float64),
                        wr=jnp.asarray(wr_2d, dtype=jnp.float64) if wr_2d is not None else None,
                        rn=jnp.asarray(rn_2d, dtype=jnp.float64) if rn_2d is not None else None,
                        rc=jnp.asarray(rc_2d, dtype=jnp.float64) if rc_2d is not None else None,
                        wspd10=(
                            jnp.asarray(w10_2d, dtype=jnp.float64) if w10_2d is not None else None
                        ),
                    )
                    vd_gas_j, vd_nr_j = map_surrogate_vd_to_species(m3dry_table, vd_surr)
                    vd = np.asarray(vd_gas_j, dtype=np.float64)
                    if use_nr and len(nr_names_eff) > 0:
                        nr_vd = np.asarray(vd_nr_j, dtype=np.float64)
                elif vd_fn is not None:
                    vd = vd_fn(t, ctx)
                else:
                    vd = np.zeros((ny, nx, n_spc), dtype=np.float64)

                aero_vd_state = None
                stage_aero_met = None
                if enable_aero_depv:
                    assert aero_table is not None and aero_sfc_ref is not None
                    if use_stage:
                        assert (
                            z0_2d is not None
                            and soim1_2d is not None
                            and soit2_2d_st is not None
                            and wfc_st is not None
                            and stage_lufrac_static is not None
                        )
                        aero_vd_state = stage_compute_aero_depv_e20(
                            aero_table,
                            aero_sfc_ref,
                            temp2=jnp.asarray(temp2_2d, dtype=jnp.float64),
                            tempg=jnp.asarray(tempg_2d, dtype=jnp.float64),
                            prsfc=jnp.asarray(prsfc_2d, dtype=jnp.float64),
                            dens1=jnp.asarray(dens[0], dtype=jnp.float64),
                            ustar=jnp.asarray(ustar, dtype=jnp.float64),
                            ra=ra_2d,
                            lai=jnp.asarray(lai_2d, dtype=jnp.float64),
                            veg=jnp.asarray(veg_2d, dtype=jnp.float64),
                            z0=jnp.asarray(z0_2d, dtype=jnp.float64),
                            zh1=jnp.asarray(zh[0], dtype=jnp.float64),
                            soim1=jnp.asarray(soim1_2d, dtype=jnp.float64),
                            soit2=jnp.asarray(soit2_2d_st, dtype=jnp.float64),
                            wfc=jnp.asarray(wfc_st, dtype=jnp.float64),
                            seaice=jnp.asarray(seaice_2d, dtype=jnp.float64),
                            stage_lufrac=jnp.asarray(stage_lufrac_static, dtype=jnp.float64),
                            wr=jnp.asarray(wr_2d, dtype=jnp.float64) if wr_2d is not None else None,
                            q2=jnp.asarray(q2_2d, dtype=jnp.float64),
                            qss_grnd=qss_grnd_2d,
                            rn=jnp.asarray(rn_2d, dtype=jnp.float64) if rn_2d is not None else None,
                            rc=jnp.asarray(rc_2d, dtype=jnp.float64) if rc_2d is not None else None,
                        )
                    else:
                        w10_ae = (
                            mf_m2d.read("WSPD10", t, target_ts)[0]
                            if "WSPD10" in mf_m2d.variables
                            else np.full((ny, nx), 3.0, dtype=np.float64)
                        )
                        tseasfc_2d = (
                            mf_m2d.read("TSEASFC", t, target_ts)[0]
                            if "TSEASFC" in mf_m2d.variables
                            else tempg_2d
                        )
                        aero_vd_state = compute_aero_depv(
                            aero_table,
                            aero_sfc_ref,
                            temp2=jnp.asarray(temp2_2d, dtype=jnp.float64),
                            prsfc=jnp.asarray(prsfc_2d, dtype=jnp.float64),
                            dens1=jnp.asarray(dens[0], dtype=jnp.float64),
                            ustar=jnp.asarray(ustar, dtype=jnp.float64),
                            ra=ra_2d,
                            lai=jnp.asarray(lai_2d, dtype=jnp.float64),
                            veg=jnp.asarray(veg_2d, dtype=jnp.float64),
                            lwmask=jnp.asarray(lw_2d, dtype=jnp.float64),
                            seaice=jnp.asarray(seaice_2d, dtype=jnp.float64),
                            wspd10=jnp.asarray(w10_ae, dtype=jnp.float64),
                            tseasfc=jnp.asarray(tseasfc_2d, dtype=jnp.float64),
                            lufrac=(
                                jnp.asarray(lufrac_3d, dtype=jnp.float64)
                                if lufrac_3d is not None
                                else None
                            ),
                        )

                stage_bidi_met = None
                if online_aero_depv or enable_abflux:
                    assert (
                        z0_2d is not None
                        and soim1_2d is not None
                        and soit2_2d_st is not None
                        and wfc_st is not None
                        and stage_lufrac_static is not None
                    )
                    stage_aero_met = StageAeroDepMet2D(
                        temp2=jnp.asarray(temp2_2d, dtype=jnp.float64),
                        tempg=jnp.asarray(tempg_2d, dtype=jnp.float64),
                        prsfc=jnp.asarray(prsfc_2d, dtype=jnp.float64),
                        ustar=jnp.asarray(ustar, dtype=jnp.float64),
                        ra=jnp.asarray(ra_2d, dtype=jnp.float64),
                        radyni=jnp.asarray(_conductance_from_kw(ra_kw, "radyni", "ra"), dtype=jnp.float64),
                        lai=jnp.asarray(lai_2d, dtype=jnp.float64),
                        veg=jnp.asarray(veg_2d, dtype=jnp.float64),
                        z0=jnp.asarray(z0_2d, dtype=jnp.float64),
                        soim1=jnp.asarray(soim1_2d, dtype=jnp.float64),
                        soit2=jnp.asarray(soit2_2d_st, dtype=jnp.float64),
                        wfc=jnp.asarray(wfc_st, dtype=jnp.float64),
                        seaice=jnp.asarray(seaice_2d, dtype=jnp.float64),
                        stage_lufrac=jnp.asarray(stage_lufrac_static, dtype=jnp.float64),
                        wr=jnp.asarray(wr_2d, dtype=jnp.float64) if wr_2d is not None else None,
                        q2=(
                            jnp.asarray(q2_2d, dtype=jnp.float64)
                            if wr_2d is None
                            else None
                        ),
                        qss_grnd=(
                            jnp.asarray(qss_grnd_2d, dtype=jnp.float64)
                            if wr_2d is None
                            else None
                        ),
                        rn=(
                            jnp.asarray(rn_2d, dtype=jnp.float64)
                            if (wr_2d is None and rn_2d is not None)
                            else None
                        ),
                        rc=(
                            jnp.asarray(rc_2d, dtype=jnp.float64)
                            if (wr_2d is None and rc_2d is not None)
                            else None
                        ),
                    )
                if enable_abflux:
                    assert (
                        ep_day is not None
                        and soim2_2d_st is not None
                        and wsat_st is not None
                        and wwlt_st is not None
                        and wres_st is not None
                        and bslp_st is not None
                    )
                    soit1_bidi = (
                        mf_m2d.read("SOIT1", t, target_ts)[0]
                        if "SOIT1" in mf_m2d.variables
                        else tempg_2d
                    )
                    rgrnd_bidi = (
                        mf_m2d.read("RGRND", t, target_ts)[0]
                        if "RGRND" in mf_m2d.variables
                        else np.zeros((ny, nx), dtype=np.float64)
                    )
                    stage_bidi_met = StageBidiMet2D(
                        rs=jnp.asarray(rs_2d, dtype=jnp.float64),
                        rstomi=jnp.asarray(_conductance_from_kw(rs_kw, "rstomi", "rs"), dtype=jnp.float64),
                        rgrnd=jnp.asarray(rgrnd_bidi, dtype=jnp.float64),
                        lwmask=jnp.asarray(lw_2d, dtype=jnp.float64),
                        soit1=jnp.asarray(soit1_bidi, dtype=jnp.float64),
                        soim2=jnp.asarray(soim2_2d_st, dtype=jnp.float64),
                        wsat=jnp.asarray(wsat_st, dtype=jnp.float64),
                        wwlt=jnp.asarray(wwlt_st, dtype=jnp.float64),
                        wres=jnp.asarray(wres_st, dtype=jnp.float64),
                        bslp=jnp.asarray(bslp_st, dtype=jnp.float64),
                        snocov=jnp.asarray(snocov_2d, dtype=jnp.float64),
                        q2=jnp.asarray(q2_2d, dtype=jnp.float64),
                        qss_grnd=jnp.asarray(qss_grnd_2d, dtype=jnp.float64),
                        mhp1=jnp.asarray(ep_day["mhp1"], dtype=jnp.float64),
                        mhp2=jnp.asarray(ep_day["mhp2"], dtype=jnp.float64),
                        bds1=jnp.asarray(ep_day["bds1"], dtype=jnp.float64),
                        bds2=jnp.asarray(ep_day["bds2"], dtype=jnp.float64),
                        knit1=jnp.asarray(ep_day["knit1"], dtype=jnp.float64),
                        knit2=jnp.asarray(ep_day["knit2"], dtype=jnp.float64),
                        frac_ag=jnp.asarray(ep_day["frac_ag"], dtype=jnp.float64),
                        frac_ir=jnp.asarray(ep_day["frac_ir"], dtype=jnp.float64),
                        c_gam=jnp.asarray(ep_day["c_gam"], dtype=jnp.float64),
                        delta_gamma1_day=jnp.asarray(ep_day["delta_gamma1_day"], dtype=jnp.float64),
                        delta_gamma2_day=jnp.asarray(ep_day["delta_gamma2_day"], dtype=jnp.float64),
                        apply_daily_fert=jnp.asarray(apply_daily_fert_t, dtype=jnp.bool_),
                    )

                phot_met = None
                if enable_inline_phot:
                    assert (
                        lat is not None
                        and lon is not None
                        and omi_table is not None
                        and cos_sza_t is not None
                        and rsqd_t is not None
                        and lsun_2d is not None
                    )
                    o3_col_t = interp_omi_o3_column(omi_table, lat, lon, jdate, jtime)
                    # Convert MCIP QC/QI [kg kg^-1] to cloud LWC/IWC [g m^-3] via * DENS * 1000
                    lwc_t = (
                        jnp.asarray(np.maximum(qc, 0.0) * dens * 1000.0, dtype=jnp.float64)
                        if qc is not None
                        else None
                    )
                    iwc_t = (
                        jnp.asarray(np.maximum(qi, 0.0) * dens * 1000.0, dtype=jnp.float64)
                        if qi is not None
                        else None
                    )
                    cf_t = (
                        jnp.asarray(np.clip(cfrac_3d, 0.0, 1.0), dtype=jnp.float64)
                        if cfrac_3d is not None
                        else None
                    )
                    zsfc_t = (
                        jnp.asarray(ht_2d, dtype=jnp.float64)
                        if ht_2d is not None
                        else jnp.zeros((ny, nx), dtype=jnp.float64)
                    )
                    # Exact CMAQ phot.F L961-964 water/seaice/snow fractions for cloud & surface optics
                    seaice_clip = np.clip(seaice_2d, 0.0, 1.0)
                    owater_phot = np.maximum(1.0 - seaice_clip, 0.0) * water_frac_2d
                    seaice_phot = seaice_clip * water_frac_2d
                    snow_phot = np.clip(snocov_2d, 0.0, 1.0)
                    phot_met = PhotMet3D(
                        cos_sza=jnp.asarray(cos_sza_t, dtype=jnp.float64),
                        rsqd=jnp.asarray(rsqd_t, dtype=jnp.float64),
                        zsfc=zsfc_t,
                        total_o3_col=jnp.asarray(o3_col_t, dtype=jnp.float64),
                        lwc=lwc_t,
                        iwc=iwc_t,
                        cldfrac=cf_t,
                        owater_frac=jnp.asarray(owater_phot, dtype=jnp.float64),
                        seaice_frac=jnp.asarray(seaice_phot, dtype=jnp.float64),
                        snow_frac=jnp.asarray(snow_phot, dtype=jnp.float64),
                    )
                    if rj_fn is not None:
                        rj, lsunlight = rj_fn(t, ctx)
                    else:
                        rj = None
                        lsunlight = np.broadcast_to(
                            np.asarray(lsun_2d, dtype=bool)[None, :, :], (nz, ny, nx)
                        )
                elif rj_fn is not None:
                    rj, lsunlight = rj_fn(t, ctx)
                else:
                    rj = np.zeros((nz, ny, nx, n_photab), dtype=np.float64)
                    lsunlight = np.zeros((nz, ny, nx), dtype=bool)

                cloud_met = None
                if enable_cldproc:
                    qc_cld = qc if qc is not None else np.zeros((nz, ny, nx), dtype=np.float64)
                    qi_cld = qi if qi is not None else np.zeros((nz, ny, nx), dtype=np.float64)
                    qr_cld = (
                        mf_m3d.read("QR", t, target_ts)
                        if has_qr
                        else np.zeros((nz, ny, nx), dtype=np.float64)
                    )
                    qs_cld = (
                        mf_m3d.read("QS", t, target_ts)
                        if has_qs
                        else np.zeros((nz, ny, nx), dtype=np.float64)
                    )
                    qg_cld = (
                        mf_m3d.read("QG", t, target_ts)
                        if has_qg
                        else np.zeros((nz, ny, nx), dtype=np.float64)
                    )
                    rn_cld = rn_2d if rn_2d is not None else np.zeros((ny, nx), dtype=np.float64)
                    rc_cld = rc_2d if rc_2d is not None else np.zeros((ny, nx), dtype=np.float64)
                    lw_cld = (
                        lwmask_2d
                        if lwmask_2d is not None
                        else np.where(sw_t > 0.5, 0.0, 1.0)
                    )
                    if "COSZEN" in mf_m2d.variables:
                        cosz_cld = mf_m2d.read("COSZEN", t, target_ts)[0]
                    elif cos_sza_t is not None:
                        cosz_cld = np.asarray(cos_sza_t, dtype=np.float64)
                    else:
                        cosz_cld = None
                    cloud_met = CloudMet3D(
                        qc=jnp.asarray(np.maximum(qc_cld, 0.0), dtype=jnp.float64),
                        qi=jnp.asarray(np.maximum(qi_cld, 0.0), dtype=jnp.float64),
                        qr=jnp.asarray(np.maximum(qr_cld, 0.0), dtype=jnp.float64),
                        qs=jnp.asarray(np.maximum(qs_cld, 0.0), dtype=jnp.float64),
                        qg=jnp.asarray(np.maximum(qg_cld, 0.0), dtype=jnp.float64),
                        rn=jnp.asarray(np.maximum(rn_cld, 0.0), dtype=jnp.float64),
                        rc=jnp.asarray(np.maximum(rc_cld, 0.0), dtype=jnp.float64),
                        lwmask=jnp.asarray(lw_cld, dtype=jnp.float64),
                        cosz=(
                            jnp.asarray(cosz_cld, dtype=jnp.float64)
                            if cosz_cld is not None
                            else None
                        ),
                        metstep_hr=jnp.asarray(metstep_hr, dtype=jnp.float64),
                    )

                het = (
                    het_fn(t, ctx)
                    if het_fn is not None
                    else np.zeros((nz, ny, nx, n_hetero), dtype=np.float64)
                )

                if diag_total_applied_profiles is not None:
                    ds_arr_diag = np.abs(np.diff(np.asarray(x3face, dtype=np.float64)))
                    cell_area_diag = _cell_area_m2(dx1, dx2)
                    if emis_ppmv_s.ndim == 3:
                        ppmv_to_mol_0 = (
                            (rhoj[0] * ds_arr_diag[0] * 1.0e3 / MWAIR_G_MOL)
                            * cell_area_diag
                            * 1.0e-6
                        )
                        for di, mi in diag_mech_pairs:
                            diag_total_applied_profiles[t, 0, di] = float(
                                np.sum(emis_ppmv_s[..., mi] * ppmv_to_mol_0)
                            )
                    else:
                        nl_e = emis_ppmv_s.shape[0]
                        ppmv_to_mol = (
                            (
                                rhoj[:nl_e]
                                * ds_arr_diag[:nl_e, None, None]
                                * 1.0e3
                                / MWAIR_G_MOL
                            )
                            * cell_area_diag
                            * 1.0e-6
                        )
                        for di, mi in diag_mech_pairs:
                            diag_total_applied_profiles[t, :nl_e, di] = np.sum(
                                emis_ppmv_s[..., mi] * ppmv_to_mol, axis=(1, 2)
                            )

                met_t = Met3D(
                    rhoj=jnp.asarray(rhoj, dtype=jnp.float64),
                    u=jnp.asarray(u, dtype=jnp.float64),
                    v=jnp.asarray(v, dtype=jnp.float64),
                    bcon=bcon,
                    zf=jnp.asarray(zf, dtype=jnp.float64),
                    zh=jnp.asarray(zh, dtype=jnp.float64),
                    kz=eddy.kz,
                    pbl=eddy.pbl,
                    hol=eddy.hol,
                    convct=eddy.convct,
                    lcbl=eddy.lcbl,
                    temp=jnp.asarray(ta, dtype=jnp.float64),
                    pres=jnp.asarray(pres_atm, dtype=jnp.float64),
                    h2o=jnp.asarray(h2o_ppmv, dtype=jnp.float64),
                    rj=jnp.asarray(rj, dtype=jnp.float64) if rj is not None else None,
                    het=jnp.asarray(het, dtype=jnp.float64),
                    seawater=jnp.asarray(sw_3d, dtype=jnp.float64),
                    lsunlight=jnp.asarray(lsunlight, dtype=jnp.bool_),
                    vd=jnp.asarray(vd, dtype=jnp.float64),
                    emis=jnp.asarray(emis_ppmv_s, dtype=jnp.float64),
                    airdens=jnp.asarray(dens, dtype=jnp.float64),
                    aero_vd=aero_vd_state,
                    aero_emis=aero_emis_state,
                    nr_vd=jnp.asarray(nr_vd, dtype=jnp.float64) if nr_vd is not None else None,
                    nr_emis=(
                        jnp.asarray(nr_emis_ppmv_s, dtype=jnp.float64)
                        if nr_emis_ppmv_s is not None
                        else None
                    ),
                    aero_bcon=aero_bcon,
                    nr_bcon=nr_bcon,
                    phot_met=phot_met,
                    cloud_met=cloud_met,
                    stage_aero_met=stage_aero_met,
                    stage_bidi_met=stage_bidi_met,
                    beis_met=beis_met_t,
                    stage_gas_met=stage_gas_met_t,
                    pv=(
                        jnp.asarray(mf_m3d.read("PV", t, target_ts), dtype=jnp.float64)
                        if (enable_pvo3 and has_pv and lat is not None)
                        else None
                    ),
                    pvo3_lat=(
                        jnp.asarray(lat, dtype=jnp.float64)
                        if (enable_pvo3 and has_pv and lat is not None)
                        else None
                    ),
                    pvo3_gc=(
                        jnp.asarray(pvo3_season_factor(jdate), dtype=jnp.float64)
                        if (enable_pvo3 and has_pv and lat is not None)
                        else None
                    ),
                    lai=(
                        jnp.asarray(
                            lai_2d
                            if (need_sfc_met and "LAI" in mf_m2d.variables)
                            else mf_m2d.read("LAI", t, target_ts)[0],
                            dtype=jnp.float64,
                        )
                        if "LAI" in mf_m2d.variables
                        else None
                    ),
                    ustar=jnp.asarray(ustar, dtype=jnp.float64),
                    hfx=jnp.asarray(hfx, dtype=jnp.float64),
                    lh=jnp.asarray(lh, dtype=jnp.float64),
                    qc=(
                        jnp.asarray(qc, dtype=jnp.float64)
                        if (qc is not None and cloud_met is None)
                        else None
                    ),
                    solar_jdate=(
                        jnp.asarray(int(jdate), dtype=jnp.int32)
                        if jdate > 0
                        else None
                    ),
                    solar_jtime=(
                        jnp.asarray(int(jtime), dtype=jnp.int32)
                        if jdate > 0
                        else None
                    ),
                )
                save_hourly_met_bundle(
                    hourly_dir / f"hour_{t:04d}.npz",
                    met_t,
                    omit_seawater=(seawater_2d is not None and not has_seaice),
                    omit_rj=omit_rj_eff,
                    compress=compress,
                )

            if soil_no_handoff is not None:
                soil_meta: dict[str, object] = {
                    "handoff_hour": int(soil_handoff_t + 1),
                    "grid_shape": [int(ny), int(nx)],
                }
                if soil_no_handoff_ts[0] > 0:
                    soil_meta["restart_timestamp"] = [
                        int(soil_no_handoff_ts[0]),
                        int(soil_no_handoff_ts[1]),
                    ]
                save_beis_soilout_npz(
                    out_dir / "beis_soilout.npz",
                    soil_no_handoff,
                    metadata=soil_meta,
                )
                if beis_soilout_path is not None:
                    write_beis_soilout_netcdf(
                        beis_soilout_path,
                        soil_no_handoff,
                        crs_meta=crs_meta,
                        jdate=int(soil_no_handoff_ts[0]),
                        jtime=int(soil_no_handoff_ts[1]),
                    )

            if (
                diag_out_path is not None
                and diag_layer_profiles is not None
                and diag_total_applied_profiles is not None
                and diag_seaspray_mass_g_s is not None
                and diag_hour_jdate is not None
                and diag_hour_jtime is not None
            ):
                diag_out_path.parent.mkdir(parents=True, exist_ok=True)
                diag_payload = {
                    "species_names": np.asarray(diag_species, dtype=str),
                    "source_names": np.asarray(diag_source_names, dtype=str),
                    "hour_jdate": diag_hour_jdate,
                    "hour_jtime": diag_hour_jtime,
                    "domain_totals_mol_s": np.sum(diag_layer_profiles, axis=2),
                    "layer_profiles_mol_s": diag_layer_profiles,
                    "total_applied_domain_totals_mol_s": np.sum(
                        diag_total_applied_profiles, axis=1
                    ),
                    "total_applied_layer_profiles_mol_s": diag_total_applied_profiles,
                    "seaspray_mass_g_s": diag_seaspray_mass_g_s,
                }
                if compress:
                    np.savez_compressed(diag_out_path, **diag_payload)
                else:
                    np.savez(diag_out_path, **diag_payload)
    finally:
        mf_m3d.close()
        mf_mdot.close()
        mf_m2d.close()
        if mf_bcon is not None:
            mf_bcon.close()
        if mf_mbdy is not None:
            mf_mbdy.close()
        if mf_ltng is not None:
            mf_ltng.close()
        for _, r in stream_readers:
            r.close()
        for prdr in pt3d_readers:
            prdr.close()

    return out_dir
