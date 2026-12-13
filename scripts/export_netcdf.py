#!/usr/bin/env python3
"""CF-1.8 compliant NetCDF-4 exporter for CMAQ-JAX forward and sensitivity outputs.

Converts CMAQ-JAX ``.npz`` outputs into self-describing CF-1.8 NetCDF-4 files
ready for **Panoply**, **VERDI**, and **`xarray`** using CRS, grid, time, and
species metadata persisted in ``<bundle_dir>/grid.npz`` (with graceful fallback
for legacy bundles).

Supported input layouts (auto-detected, or forced via ``--forward`` / ``--adjoint``):
  1. **Forward outputs**: ``aconc_aelmo_hour_*.npz`` (from ``run_12se1_gpu.py``),
     split ``conc_hour_*.npz`` / ``aero_hour_*.npz`` / ``ddep_hour_*.npz`` /
     ``wdep_hour_*.npz``, or instantaneous ``restart_hour_*.npz`` checkpoints.
  2. **Adjoint / HVP / DDM / HDDM sensitivity outputs**: ``adjoint_sensitivities.npz``,
     ``hvp_sensitivities.npz``, ``ddm_sensitivities.npz``, ``hddm_sensitivities.npz``,
     or custom ``sens_*.npz`` (``g_emis``, ``g_conc``, ``g_aero``, ``hvp_*``).

Supported IOAPI ``GDTYP`` -> CF-1.8 ``grid_mapping`` projections:
  - ``GDTYP=2`` -> ``lambert_conformal_conic``
  - ``GDTYP=6`` -> ``polar_stereographic``
  - ``GDTYP=5`` -> ``mercator``
  - ``GDTYP=1`` -> ``latitude_longitude``

Example usage::

    # Export key surface species in ppbV / ug m-3 for Panoply / VERDI / xarray
    python scripts/export_netcdf.py \\
        --input outputs/bench_48h_forward \\
        --bundle-dir data/bundle_12se1_48h \\
        --output outputs/cmaq_jax_12se1_sfc.nc \\
        --species O3,NO2,PM25_TOT --surface-only --ppb

    # Export 2D/3D adjoint sensitivity footprints (auto-detected)
    python scripts/export_netcdf.py \\
        --input outputs/atlanta_o3_adjoint \\
        --bundle-dir data/bundle_12se1_48h \\
        --output outputs/atlanta_o3_adjoint.nc
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import netCDF4
import numpy as np

# Standard CMAQ/WRF spherical Earth radius [m] (CMAQ const_mod.f90 / IOAPI)
CMAQ_EARTH_RADIUS_M: float = 6370000.0

DEFAULT_FORWARD_SPECIES: tuple[str, ...] = (
    "O3",
    "NO2",
    "NO",
    "SO2",
    "CO",
    "NH3",
    "ISOP",
    "HNO3",
    "PM25_TOT",
    "PM25_SO4",
    "PM25_NO3",
    "PM25_NH4",
    "PM25_OM",
    "PM25_EC",
    "PM10_TOT",
)

_SENS_KEYS_HINT: frozenset[str] = frozenset(
    {
        "hour_grads",
        "total_grad",
        "hour_hvps",
        "total_hvp",
        "g_emis",
        "g_conc",
        "g_aero",
        "loss_dot",
        "d1_loss",
        "d2_loss",
    }
)


def _ioapi_to_datetime(jdate: int, jtime: int) -> datetime | None:
    if jdate <= 0:
        return None
    yr = int(jdate) // 1000
    doy = int(jdate) % 1000
    if yr <= 0 or doy <= 0:
        return None
    hh = int(jtime) // 10000
    mm = (int(jtime) // 100) % 100
    ss = int(jtime) % 100
    return datetime(yr, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)


def _tstep_to_seconds(tstep: int) -> float:
    t = int(tstep)
    if t <= 0:
        return 3600.0
    hh = t // 10000
    mm = (t // 100) % 100
    ss = t % 100
    sec = hh * 3600 + mm * 60 + ss
    return float(sec) if sec > 0 else 3600.0


def _resolve_grid_npz_path(
    input_path: Path,
    bundle_dir: Path | None,
) -> Path | None:
    """Locate ``grid.npz`` from explicit ``--bundle-dir`` or sibling/config metadata."""
    if bundle_dir is not None:
        p = Path(bundle_dir)
        cand = p / "grid.npz" if p.is_dir() else p
        if not cand.is_file():
            raise FileNotFoundError(f"grid.npz not found at --bundle-dir path: {cand}")
        return cand

    search_dir = input_path if input_path.is_dir() else input_path.parent
    for cand in (search_dir / "grid.npz", search_dir.parent / "grid.npz"):
        if cand.is_file():
            return cand

    cfg_path = search_dir / "resolved_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            bdir = cfg.get("options", {}).get("bundle_dir")
            if bdir:
                cand = Path(bdir) / "grid.npz"
                if cand.is_file():
                    return cand
        except Exception:
            pass
    return None


def load_grid_meta_np(grid_npz_path: Path | None) -> dict[str, Any]:
    """Read grid/CRS/time/species metadata from ``grid.npz`` using pure NumPy."""
    if grid_npz_path is None or not grid_npz_path.is_file():
        return {}
    meta: dict[str, Any] = {}
    with np.load(grid_npz_path) as data:
        for k in ("dx1", "dx2", "p_alp", "p_bet", "p_gam", "xcent", "ycent", "xorig", "yorig", "xcell", "ycell", "vgtop"):
            if k in data:
                arr = np.asarray(data[k], dtype=np.float64)
                meta[k] = float(arr.item()) if arr.ndim == 0 else arr
        for k in ("gdtyp", "vgtyp", "sdate", "stime", "tstep", "n_hours"):
            if k in data:
                meta[k] = int(np.asarray(data[k]).item())
        for k in ("gdnam", "mech_name"):
            if k in data:
                meta[k] = str(np.asarray(data[k]).item())
        for k in ("x3face", "lat", "lon", "seawater", "purb"):
            if k in data:
                meta[k] = np.asarray(data[k], dtype=np.float64)
        for k in ("hour_jdate", "hour_jtime"):
            if k in data:
                meta[k] = np.asarray(data[k], dtype=np.int32)
        for k in ("species_names", "nr_names", "aero_species_names"):
            if k in data:
                meta[k] = tuple(str(x) for x in np.asarray(data[k]).tolist())
    if "xcell" not in meta and "dx1" in meta:
        dx1_m = meta["dx1"]
        meta["xcell"] = float(dx1_m[dx1_m.shape[0] // 2]) if isinstance(dx1_m, np.ndarray) else dx1_m
    if "ycell" not in meta and "dx2" in meta:
        meta["ycell"] = meta["dx2"]
    return meta


def _extract_hour_index(path: Path, fallback_idx: int) -> int:
    m = re.search(r"hour_(\d+)", path.stem)
    if m:
        return int(m.group(1))
    m2 = re.search(r"_(\d+)$", path.stem)
    if m2:
        return int(m2.group(1))
    return fallback_idx


def _compute_time_axis(
    hour_indices: Sequence[int],
    grid_meta: dict[str, Any],
) -> tuple[np.ndarray, str]:
    """Compute CF-1.8 ``time`` values [hours] and ``units`` string."""
    sdate = int(grid_meta.get("sdate", 0))
    stime = int(grid_meta.get("stime", 0))
    tstep_hr = _tstep_to_seconds(int(grid_meta.get("tstep", 10000))) / 3600.0
    origin_dt = _ioapi_to_datetime(sdate, stime)
    if origin_dt is None:
        origin_dt = datetime(1970, 1, 1, 0, 0, 0)
    units = f"hours since {origin_dt.strftime('%Y-%m-%d %H:%M:%S')}"

    jdates = grid_meta.get("hour_jdate")
    jtimes = grid_meta.get("hour_jtime")
    vals = np.empty(len(hour_indices), dtype=np.float64)
    for i, h in enumerate(hour_indices):
        if (
            jdates is not None
            and jtimes is not None
            and 0 <= h < len(jdates)
            and int(jdates[h]) > 0
        ):
            dt_h = _ioapi_to_datetime(int(jdates[h]), int(jtimes[h]))
            if dt_h is not None:
                vals[i] = (dt_h - origin_dt).total_seconds() / 3600.0
                continue
        vals[i] = float(h) * tstep_hr
    return vals, units


def _write_cf_grid_and_crs(
    ds: netCDF4.Dataset,
    *,
    ny: int,
    nx: int,
    nz: int | None,
    time_vals: np.ndarray,
    time_units: str,
    grid_meta: dict[str, Any],
    title: str,
    history: str,
) -> tuple[bool, bool]:
    """Create CF-1.8 dimensions, coordinate variables, 2D lat/lon, and ``crs`` grid_mapping.

    Returns:
        ``(has_latlon, has_crs)`` booleans indicating which variable attributes to attach.
    """
    ds.Conventions = "CF-1.8"
    ds.title = title
    ds.source = "CMAQ-JAX"
    ds.history = history

    # Preserve IOAPI provenance attributes when available (helpful for VERDI & tooling)
    ioapi_attr_map = (
        ("gdnam", "GDNAM"),
        ("gdtyp", "GDTYP"),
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
        ("vgtyp", "VGTYP"),
        ("sdate", "SDATE"),
        ("stime", "STIME"),
        ("tstep", "TSTEP"),
        ("mech_name", "mech_name"),
    )
    for mkey, nc_attr in ioapi_attr_map:
        if mkey in grid_meta:
            setattr(ds, nc_attr, grid_meta[mkey])

    ds.createDimension("time", len(time_vals))
    if nz is not None:
        ds.createDimension("lay", nz)
    ds.createDimension("y", ny)
    ds.createDimension("x", nx)

    # Time coordinate
    v_time = ds.createVariable("time", "f8", ("time",))
    v_time.standard_name = "time"
    v_time.long_name = "Time (UTC)"
    v_time.units = time_units
    v_time.calendar = "proleptic_gregorian"
    v_time.axis = "T"
    v_time[:] = time_vals

    # Vertical coordinate
    if nz is not None:
        v_lay = ds.createVariable("lay", "i4", ("lay",))
        v_lay.long_name = "Model vertical layer index (1=surface)"
        v_lay.units = "1"
        v_lay.positive = "up"
        v_lay.axis = "Z"
        v_lay[:] = np.arange(1, nz + 1, dtype=np.int32)

        x3face = grid_meta.get("x3face")
        if x3face is not None and len(x3face) == nz + 1:
            ds.createDimension("lay_face", nz + 1)
            v_smid = ds.createVariable("sigma_mid", "f8", ("lay",))
            v_smid.long_name = "Model mid-layer vertical coordinate (VGLVLS midpoint)"
            v_smid.units = "1"
            v_smid[:] = 0.5 * (x3face[:-1] + x3face[1:])

            v_sface = ds.createVariable("sigma_face", "f8", ("lay_face",))
            v_sface.long_name = "Model layer interface vertical coordinate (VGLVLS)"
            v_sface.units = "1"
            v_sface[:] = x3face

    # Horizontal projection or lat/lon 1D axes
    gdtyp = grid_meta.get("gdtyp")
    xorig = float(grid_meta.get("xorig", 0.0))
    yorig = float(grid_meta.get("yorig", 0.0))
    xcell_raw = grid_meta.get("xcell", grid_meta.get("dx1", 1.0))
    xcell = (
        float(xcell_raw[xcell_raw.shape[0] // 2])
        if isinstance(xcell_raw, np.ndarray) and xcell_raw.ndim > 0
        else float(xcell_raw)
    )
    ycell = float(grid_meta.get("ycell", grid_meta.get("dx2", 1.0)))
    x_vals = xorig + (np.arange(nx, dtype=np.float64) + 0.5) * xcell
    y_vals = yorig + (np.arange(ny, dtype=np.float64) + 0.5) * ycell

    v_y = ds.createVariable("y", "f8", ("y",))
    v_x = ds.createVariable("x", "f8", ("x",))
    if gdtyp == 1:
        v_y.standard_name = "latitude"
        v_y.long_name = "Latitude"
        v_y.units = "degrees_north"
        v_y.axis = "Y"
        v_x.standard_name = "longitude"
        v_x.long_name = "Longitude"
        v_x.units = "degrees_east"
        v_x.axis = "X"
    else:
        v_y.standard_name = "projection_y_coordinate"
        v_y.long_name = "y coordinate of projection"
        v_y.units = "m"
        v_y.axis = "Y"
        v_x.standard_name = "projection_x_coordinate"
        v_x.long_name = "x coordinate of projection"
        v_x.units = "m"
        v_x.axis = "X"
    v_y[:] = y_vals
    v_x[:] = x_vals

    # 2D geographic lat/lon auxiliary coordinates
    has_latlon = False
    lat = grid_meta.get("lat")
    lon = grid_meta.get("lon")
    if (
        lat is not None
        and lon is not None
        and np.asarray(lat).shape == (ny, nx)
        and np.asarray(lon).shape == (ny, nx)
    ):
        v_lat = ds.createVariable("lat", "f4", ("y", "x"), zlib=True, complevel=4)
        v_lat.standard_name = "latitude"
        v_lat.long_name = "Grid cell center latitude"
        v_lat.units = "degrees_north"
        v_lat[:] = np.asarray(lat, dtype=np.float32)

        v_lon = ds.createVariable("lon", "f4", ("y", "x"), zlib=True, complevel=4)
        v_lon.standard_name = "longitude"
        v_lon.long_name = "Grid cell center longitude"
        v_lon.units = "degrees_east"
        v_lon[:] = np.asarray(lon, dtype=np.float32)
        has_latlon = True

    # CF-1.8 grid_mapping scalar variable (`crs`)
    has_crs = False
    if gdtyp in (1, 2, 5, 6):
        v_crs = ds.createVariable("crs", "i4", ())
        v_crs[:] = 0
        p_alp = float(grid_meta.get("p_alp", 0.0))
        p_bet = float(grid_meta.get("p_bet", p_alp))
        p_gam = float(grid_meta.get("p_gam", grid_meta.get("xcent", 0.0)))
        ycent = float(grid_meta.get("ycent", 0.0))
        if gdtyp == 2:
            v_crs.grid_mapping_name = "lambert_conformal_conic"
            if abs(p_alp - p_bet) > 1.0e-9:
                v_crs.standard_parallel = np.asarray([p_alp, p_bet], dtype=np.float64)
            else:
                v_crs.standard_parallel = np.asarray([p_alp], dtype=np.float64)
            v_crs.longitude_of_central_meridian = p_gam
            v_crs.latitude_of_projection_origin = ycent
            v_crs.false_easting = 0.0
            v_crs.false_northing = 0.0
            v_crs.earth_radius = CMAQ_EARTH_RADIUS_M
        elif gdtyp == 6:
            v_crs.grid_mapping_name = "polar_stereographic"
            v_crs.straight_vertical_longitude_from_pole = p_gam
            v_crs.latitude_of_projection_origin = 90.0 if p_alp >= 0.0 else -90.0
            v_crs.standard_parallel = p_bet
            v_crs.false_easting = 0.0
            v_crs.false_northing = 0.0
            v_crs.earth_radius = CMAQ_EARTH_RADIUS_M
        elif gdtyp == 5:
            v_crs.grid_mapping_name = "mercator"
            v_crs.longitude_of_projection_origin = p_gam
            v_crs.standard_parallel = p_alp
            v_crs.false_easting = 0.0
            v_crs.false_northing = 0.0
            v_crs.earth_radius = CMAQ_EARTH_RADIUS_M
        elif gdtyp == 1:
            v_crs.grid_mapping_name = "latitude_longitude"
            v_crs.earth_radius = CMAQ_EARTH_RADIUS_M
        has_crs = True

    return has_latlon, has_crs


def _create_cf_data_var(
    ds: netCDF4.Dataset,
    name: str,
    dims: tuple[str, ...],
    *,
    units: str,
    long_name: str,
    has_latlon: bool,
    has_crs: bool,
    complevel: int,
) -> netCDF4.Variable:
    is_spatial = ("y" in dims) and ("x" in dims)
    v = ds.createVariable(
        name,
        "f4",
        dims,
        zlib=(complevel > 0),
        complevel=complevel,
        fill_value=netCDF4.default_fillvals["f4"],
    )
    v.units = units
    v.long_name = long_name
    if is_spatial and has_latlon:
        v.coordinates = "lat lon"
    if is_spatial and has_crs:
        v.grid_mapping = "crs"
    return v


def _aelmo_units_and_long_name(key: str) -> tuple[str, str]:
    ku = key.upper()
    if ku.startswith("PM") or ku.startswith("AWATER"):
        return "ug m-3", f"Hourly average {ku} mass concentration"
    if ku.startswith("DG_"):
        return "um", f"Modal geometric mean diameter ({ku})"
    if ku.startswith("NUM_"):
        return "m-3", f"Modal number concentration ({ku})"
    if ku.startswith("SRF_"):
        return "m2 m-3", f"Modal surface area concentration ({ku})"
    if ku.startswith("DENS_"):
        return "kg m-3", f"Modal particle density ({ku})"
    if ku.startswith("STDEV_"):
        return "1", f"Modal geometric standard deviation ({ku})"
    if ku.startswith("FPM"):
        return "1", f"Modal aerodynamic inlet cut fraction ({ku})"
    return "1", f"AELMO diagnostic {ku}"


def _detect_input_mode(input_path: Path, forced_mode: str | None) -> tuple[str, list[Path]]:
    """Detect whether ``input_path`` holds forward or adjoint/sensitivity ``.npz`` files."""
    if input_path.is_file():
        if forced_mode is not None:
            return forced_mode, [input_path]
        stem = input_path.stem.lower()
        if "sensitivities" in stem or stem.startswith("sens_"):
            return "adjoint", [input_path]
        with np.load(input_path) as d:
            if any(k in d.files for k in _SENS_KEYS_HINT) or any(
                k.startswith(("g_", "hvp_")) for k in d.files
            ):
                return "adjoint", [input_path]
        return "forward", [input_path]

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    fwd_aconc = sorted(input_path.glob("aconc_aelmo_hour_*.npz"))
    fwd_conc = sorted(input_path.glob("conc_hour_*.npz"))
    fwd_restart = sorted(input_path.glob("restart_hour_*.npz"))
    sens_files = sorted(
        p
        for pat in (
            "adjoint_sensitivities.npz",
            "hvp_sensitivities.npz",
            "ddm_sensitivities.npz",
            "hddm_sensitivities.npz",
            "sens_*.npz",
        )
        for p in input_path.glob(pat)
    )
    # Deduplicate preserving order
    sens_unique = list(dict.fromkeys(sens_files))

    if forced_mode == "adjoint":
        if not sens_unique:
            raise FileNotFoundError(
                f"No sensitivity .npz files found in {input_path} (expected adjoint_sensitivities.npz, hvp_sensitivities.npz, or sens_*.npz)."
            )
        return "adjoint", sens_unique
    if forced_mode == "forward":
        fwd = fwd_aconc or fwd_conc or fwd_restart
        if not fwd:
            raise FileNotFoundError(
                f"No forward .npz files found in {input_path} (expected aconc_aelmo_hour_*.npz, conc_hour_*.npz, or restart_hour_*.npz)."
            )
        return "forward", fwd

    # Auto-detect
    if fwd_aconc:
        return "forward", fwd_aconc
    if fwd_conc:
        return "forward", fwd_conc
    if sens_unique:
        return "adjoint", sens_unique
    if fwd_restart:
        return "forward", fwd_restart
    raise FileNotFoundError(
        f"Could not detect forward or sensitivity .npz files in {input_path}."
    )


def _parse_species_filter(spec: str | None) -> tuple[bool, list[str]]:
    """Return ``(export_all, requested_upper_list)``."""
    if spec is None:
        return False, []
    toks = [t.strip().upper() for t in spec.split(",") if t.strip()]
    if any(t == "ALL" for t in toks):
        return True, []
    return False, toks


def export_forward_netcdf(
    files: Sequence[Path],
    output_path: Path,
    *,
    grid_meta: dict[str, Any],
    species_spec: str | None = None,
    surface_only: bool = False,
    include_dep: bool = False,
    to_ppb: bool = False,
    complevel: int = 4,
) -> dict[str, Any]:
    """Export hourly forward ``.npz`` files to a single CF-1.8 NetCDF-4 file."""
    export_all, requested = _parse_species_filter(species_spec)
    use_default_subset = (species_spec is None)

    hour_indices = [_extract_hour_index(p, i) for i, p in enumerate(files)]
    time_vals, time_units = _compute_time_axis(hour_indices, grid_meta)

    # Peek first file (plus optional split sibling files) to discover shapes and species
    f0 = files[0]
    parent = f0.parent
    h0 = hour_indices[0]
    with np.load(f0) as d0:
        has_gas_aconc = "gas_aconc" in d0
        has_conc = "conc" in d0
        gas_key = "gas_aconc" if has_gas_aconc else ("conc" if has_conc else None)
        gas_species = (
            [str(s).upper() for s in d0["gas_species"].tolist()]
            if "gas_species" in d0
            else [str(s).upper() for s in grid_meta.get("species_names", ())]
        )
        nr_species = (
            [str(s).upper() for s in d0["nr_species"].tolist()]
            if "nr_species" in d0
            else [str(s).upper() for s in grid_meta.get("nr_names", ())]
        )
        aero_species = [str(s).upper() for s in grid_meta.get("aero_species_names", ())]

        if gas_key is not None:
            gshape = d0[gas_key].shape
            nz_full, ny, nx = int(gshape[0]), int(gshape[1]), int(gshape[2])
            if not gas_species:
                gas_species = [f"SPC_{i}" for i in range(int(gshape[3]))]
        else:
            # Fallback: infer (nz, ny, nx) from first aelmo_ or 3D array
            nz_full, ny, nx = 1, 1, 1
            for k in d0.files:
                arr = d0[k]
                if arr.ndim == 3:
                    nz_full, ny, nx = (int(x) for x in arr.shape)
                    break
                if arr.ndim == 2:
                    ny, nx = (int(x) for x in arr.shape)
                    nz_full = 1
                    break

        if "nr_aconc" in d0 and not nr_species:
            nr_species = [f"NR_{i}" for i in range(int(d0["nr_aconc"].shape[-1]))]

        aelmo_keys_3d = sorted(
            k[len("aelmo_"):]
            for k in d0.files
            if k.startswith("aelmo_") and d0[k].ndim == 3
        )
        has_ddep = "ddep" in d0 or (parent / f"ddep_hour_{h0:04d}.npz").is_file()
        has_wdep = "wdep" in d0 or (parent / f"wdep_hour_{h0:04d}.npz").is_file()
        has_hp_wdep = "hp_wdep" in d0
        has_nh3_bidi = "nh3_bidi_emis" in d0
        has_aero_mass_restart = "aero_mass" in d0

    # Also inspect sibling aero_hour_NNNN.npz if split layout is used
    sibling_aero0 = parent / f"aero_hour_{h0:04d}.npz"
    split_aero_keys: list[str] = []
    if sibling_aero0.is_file():
        with np.load(sibling_aero0) as da0:
            split_aero_keys = sorted(
                k[len("aelmo_"):] if k.startswith("aelmo_") else k
                for k in da0.files
                if da0[k].ndim == 3
            )

    # Determine which variables to export
    gas_idx_map = {s: i for i, s in enumerate(gas_species)}
    nr_idx_map = {s: i for i, s in enumerate(nr_species)}
    aelmo_set = {k.upper(): k for k in aelmo_keys_3d}
    split_aero_set = {k.upper(): k for k in split_aero_keys}

    if export_all:
        sel_gas = list(gas_species)
        sel_nr = [s for s in nr_species if s not in gas_idx_map]
        sel_aelmo = list(aelmo_keys_3d)
        sel_split_aero = [k for k in split_aero_keys if k.upper() not in aelmo_set]
        sel_ddep_gas = list(gas_species) if (include_dep and has_ddep) else []
        sel_wdep_gas = list(gas_species) if (include_dep and has_wdep) else []
        sel_ddep_nr = [s for s in nr_species if s not in gas_idx_map] if (include_dep and has_ddep) else []
        sel_wdep_nr = [s for s in nr_species if s not in gas_idx_map] if (include_dep and has_wdep) else []
    else:
        want = list(DEFAULT_FORWARD_SPECIES) if use_default_subset else list(requested)
        sel_gas = []
        sel_nr = []
        sel_aelmo = []
        sel_split_aero = []
        sel_ddep_gas = []
        sel_wdep_gas = []
        sel_ddep_nr = []
        sel_wdep_nr = []
        for tok in want:
            if tok.startswith("DDEP_"):
                base = tok[5:]
                if base in gas_idx_map and has_ddep:
                    sel_ddep_gas.append(base)
                elif base in nr_idx_map and has_ddep:
                    sel_ddep_nr.append(base)
            elif tok.startswith("WDEP_"):
                base = tok[5:]
                if base in gas_idx_map and has_wdep:
                    sel_wdep_gas.append(base)
                elif base in nr_idx_map and has_wdep:
                    sel_wdep_nr.append(base)
            elif tok in aelmo_set:
                sel_aelmo.append(aelmo_set[tok])
            elif tok in split_aero_set:
                sel_split_aero.append(split_aero_set[tok])
            elif tok in gas_idx_map:
                sel_gas.append(tok)
            elif tok in nr_idx_map:
                sel_nr.append(tok)
            elif not use_default_subset:
                raise ValueError(
                    f"Requested species/diagnostic {tok!r} not found in {f0.name}. "
                    f"Available AELMO: {aelmo_keys_3d[:12]}...; Gas count: {len(gas_species)}."
                )
        if include_dep and has_ddep:
            for s in sel_gas:
                if s not in sel_ddep_gas:
                    sel_ddep_gas.append(s)
            for s in sel_nr:
                if s not in sel_ddep_nr:
                    sel_ddep_nr.append(s)
        if include_dep and has_wdep:
            for s in sel_gas:
                if s not in sel_wdep_gas:
                    sel_wdep_gas.append(s)
            for s in sel_nr:
                if s not in sel_wdep_nr:
                    sel_wdep_nr.append(s)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nz_dim: int | None = None if surface_only else nz_full
    conc_dims = ("time", "y", "x") if surface_only else ("time", "lay", "y", "x")
    dep_dims = ("time", "y", "x")
    gas_scale = 1.0e3 if to_ppb else 1.0
    gas_units = "ppbV" if to_ppb else "ppmV"

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gdnam = grid_meta.get("gdnam", "CMAQ")
    written_vars: list[str] = []

    with netCDF4.Dataset(output_path, "w", format="NETCDF4") as ds:
        has_latlon, has_crs = _write_cf_grid_and_crs(
            ds,
            ny=ny,
            nx=nx,
            nz=nz_dim,
            time_vals=time_vals,
            time_units=time_units,
            grid_meta=grid_meta,
            title=f"CMAQ-JAX forward output ({gdnam})",
            history=f"{now_utc}: exported from {files[0].parent} via scripts/export_netcdf.py",
        )

        # Create variables up front
        var_gas = {
            s: _create_cf_data_var(
                ds,
                s,
                conc_dims,
                units=gas_units,
                long_name=f"Hourly average {s} gas mixing ratio",
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )
            for s in sel_gas
        }
        var_nr = {
            s: _create_cf_data_var(
                ds,
                s,
                conc_dims,
                units=gas_units,
                long_name=f"Hourly average {s} non-reactive gas mixing ratio",
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )
            for s in sel_nr
        }
        var_aelmo = {}
        for k in sel_aelmo:
            u, ln = _aelmo_units_and_long_name(k)
            var_aelmo[k] = _create_cf_data_var(
                ds,
                k,
                conc_dims,
                units=u,
                long_name=ln,
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )
        var_split_aero = {}
        for k in sel_split_aero:
            u, ln = _aelmo_units_and_long_name(k)
            var_split_aero[k] = _create_cf_data_var(
                ds,
                k,
                conc_dims,
                units=u,
                long_name=ln,
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )

        var_ddep_gas = {
            s: _create_cf_data_var(
                ds,
                f"DDEP_{s}",
                dep_dims,
                units="ppmV m",
                long_name=f"Hourly {s} dry deposition flux integral",
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )
            for s in sel_ddep_gas
        }
        var_ddep_nr = {
            s: _create_cf_data_var(
                ds,
                f"DDEP_{s}",
                dep_dims,
                units="ppmV m",
                long_name=f"Hourly {s} non-reactive dry deposition flux integral",
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )
            for s in sel_ddep_nr
        }
        var_wdep_gas = {
            s: _create_cf_data_var(
                ds,
                f"WDEP_{s}",
                dep_dims,
                units="kg ha-1",
                long_name=f"Hourly {s} wet deposition",
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )
            for s in sel_wdep_gas
        }
        var_wdep_nr = {
            s: _create_cf_data_var(
                ds,
                f"WDEP_{s}",
                dep_dims,
                units="kg ha-1",
                long_name=f"Hourly {s} non-reactive wet deposition",
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )
            for s in sel_wdep_nr
        }
        var_hp = None
        if include_dep and has_hp_wdep:
            var_hp = _create_cf_data_var(
                ds,
                "WDEP_HPLUS",
                dep_dims,
                units="mm mol L-1",
                long_name="Hourly H+ wet deposition",
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )
        var_nh3_bidi = None
        if include_dep and has_nh3_bidi:
            var_nh3_bidi = _create_cf_data_var(
                ds,
                "NH3_BIDI_EMIS",
                dep_dims,
                units="ppmV m",
                long_name="Hourly STAGE bidirectional NH3 emission flux integral",
                has_latlon=has_latlon,
                has_crs=has_crs,
                complevel=complevel,
            )

        # Optional restart aerosol bulk-sum export if export_all and restart file has aero_mass
        var_restart_aero: dict[str, tuple[netCDF4.Variable, int]] = {}
        if has_aero_mass_restart and export_all and aero_species:
            for idx_ae, ae_name in enumerate(aero_species):
                if ae_name not in ds.variables:
                    v_ae = _create_cf_data_var(
                        ds,
                        ae_name,
                        conc_dims,
                        units="ug m-3",
                        long_name=f"Total modal {ae_name} aerosol mass concentration",
                        has_latlon=has_latlon,
                        has_crs=has_crs,
                        complevel=complevel,
                    )
                    var_restart_aero[ae_name] = (v_ae, idx_ae)

        # Stream each hourly .npz file into NetCDF
        for ti, (fp, h_idx) in enumerate(zip(files, hour_indices)):
            with np.load(fp) as d:
                if gas_key is not None and var_gas:
                    arr_g = d[gas_key]
                    for s, v in var_gas.items():
                        gi = gas_idx_map[s]
                        sl = arr_g[0, :, :, gi] if surface_only else arr_g[:, :, :, gi]
                        v[ti] = np.asarray(sl, dtype=np.float32) * gas_scale
                if var_nr and "nr_aconc" in d:
                    arr_nr = d["nr_aconc"]
                    for s, v in var_nr.items():
                        ni = nr_idx_map[s]
                        sl = arr_nr[0, :, :, ni] if surface_only else arr_nr[:, :, :, ni]
                        v[ti] = np.asarray(sl, dtype=np.float32) * gas_scale
                for k, v in var_aelmo.items():
                    ak = f"aelmo_{k}"
                    if ak in d:
                        arr_a = d[ak]
                        v[ti] = np.asarray(arr_a[0] if surface_only else arr_a, dtype=np.float32)

                # Deposition (inline or split sibling file)
                ddep_src = d
                sib_ddep = fp.parent / f"ddep_hour_{h_idx:04d}.npz"
                if "ddep" not in d and sib_ddep.is_file():
                    ddep_src = np.load(sib_ddep)
                try:
                    if var_ddep_gas and "ddep" in ddep_src:
                        arr_dd = ddep_src["ddep"]
                        for s, v in var_ddep_gas.items():
                            v[ti] = np.asarray(arr_dd[:, :, gas_idx_map[s]], dtype=np.float32)
                    if var_ddep_nr and "nr_ddep" in ddep_src:
                        arr_ddn = ddep_src["nr_ddep"]
                        for s, v in var_ddep_nr.items():
                            v[ti] = np.asarray(arr_ddn[:, :, nr_idx_map[s]], dtype=np.float32)
                finally:
                    if ddep_src is not d:
                        ddep_src.close()

                wdep_src = d
                sib_wdep = fp.parent / f"wdep_hour_{h_idx:04d}.npz"
                if "wdep" not in d and sib_wdep.is_file():
                    wdep_src = np.load(sib_wdep)
                try:
                    if var_wdep_gas and "wdep" in wdep_src:
                        arr_wd = wdep_src["wdep"]
                        for s, v in var_wdep_gas.items():
                            v[ti] = np.asarray(arr_wd[:, :, gas_idx_map[s]], dtype=np.float32)
                    if var_wdep_nr and "nr_wdep" in wdep_src:
                        arr_wdn = wdep_src["nr_wdep"]
                        for s, v in var_wdep_nr.items():
                            v[ti] = np.asarray(arr_wdn[:, :, nr_idx_map[s]], dtype=np.float32)
                finally:
                    if wdep_src is not d:
                        wdep_src.close()

                if var_hp is not None and "hp_wdep" in d:
                    var_hp[ti] = np.asarray(d["hp_wdep"], dtype=np.float32)
                if var_nh3_bidi is not None and "nh3_bidi_emis" in d:
                    var_nh3_bidi[ti] = np.asarray(d["nh3_bidi_emis"], dtype=np.float32)
                if var_restart_aero and "aero_mass" in d:
                    am = d["aero_mass"]
                    for _, (v_ae, idx_ae) in var_restart_aero.items():
                        sl = np.sum(am[0, :, :, idx_ae, :], axis=-1) if surface_only else np.sum(am[:, :, :, idx_ae, :], axis=-1)
                        v_ae[ti] = np.asarray(sl, dtype=np.float32)

            if var_split_aero:
                sib_ae = fp.parent / f"aero_hour_{h_idx:04d}.npz"
                if sib_ae.is_file():
                    with np.load(sib_ae) as da:
                        for k, v in var_split_aero.items():
                            raw_k = f"aelmo_{k}" if f"aelmo_{k}" in da else k
                            if raw_k in da:
                                arr_a = da[raw_k]
                                v[ti] = np.asarray(arr_a[0] if surface_only else arr_a, dtype=np.float32)

        written_vars = [
            k
            for k in ds.variables
            if k not in ("time", "lay", "sigma_mid", "sigma_face", "y", "x", "lat", "lon", "crs")
        ]

    return {
        "mode": "forward",
        "output_path": str(output_path),
        "n_hours": len(files),
        "grid_shape": [1 if surface_only else nz_full, ny, nx],
        "variables": written_vars,
    }


def _objective_units(objective: str | None) -> str:
    if objective == "o3":
        return "ppbV"
    if objective == "pm25":
        return "ug m-3"
    if objective == "o3_pm25":
        return "ppbV + ug m-3"
    return "objective_units"


def export_adjoint_netcdf(
    files: Sequence[Path],
    output_path: Path,
    *,
    grid_meta: dict[str, Any],
    species_spec: str | None = None,
    surface_only: bool = False,
    complevel: int = 4,
) -> dict[str, Any]:
    """Export adjoint / HVP / DDM / HDDM / ``sens_*.npz`` outputs to CF-1.8 NetCDF-4."""
    export_all, requested = _parse_species_filter(species_spec)
    filter_set = set(requested) if (species_spec is not None and not export_all) else None

    sens_file = files[0]
    run_summary: dict[str, Any] = {}
    rs_path = sens_file.parent / "run_summary.json"
    if rs_path.is_file():
        try:
            run_summary = json.loads(rs_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    obj_name = run_summary.get("objective")
    obj_units = _objective_units(obj_name)

    with np.load(sens_file) as d:
        keys = set(d.files)
        # Determine spatial dimensions (ny, nx) and optional nz
        ny = nx = None
        nz: int | None = None
        if "lat" in grid_meta:
            ny, nx = (int(x) for x in np.asarray(grid_meta["lat"]).shape)
        if "receptor_mask" in d and d["receptor_mask"].ndim == 2:
            ny, nx = (int(x) for x in d["receptor_mask"].shape)
        elif "total_grad" in d and d["total_grad"].ndim == 3:
            ny, nx = int(d["total_grad"].shape[0]), int(d["total_grad"].shape[1])
        elif "hour_grads" in d and d["hour_grads"].ndim == 4:
            ny, nx = int(d["hour_grads"].shape[1]), int(d["hour_grads"].shape[2])
        else:
            for k in d.files:
                arr = d[k]
                if arr.ndim == 2 and ny is None:
                    ny, nx = int(arr.shape[0]), int(arr.shape[1])
                elif arr.ndim == 3 and ny is None:
                    # Could be (nz, ny, nx) or (ny, nx, n_ctrl)
                    ny, nx = int(arr.shape[1]), int(arr.shape[2])
        if ny is None or nx is None:
            ny, nx = 1, 1

        # Check if any 3D (nz, ny, nx) sensitivity array exists (e.g., g_conc, g_aero)
        x3face = grid_meta.get("x3face")
        nz_grid = (len(x3face) - 1) if x3face is not None else None
        for k in (
            "g_conc",
            "g_aero",
            "state0_grad_conc",
            "state0_hvp_conc",
            "state0_grad_nr",
            "state0_hvp_nr",
            "state0_grad_aero_mass",
            "state0_hvp_aero_mass",
        ):
            if k in d and d[k].ndim >= 3 and not surface_only:
                nz = int(d[k].shape[0])
                break
        if nz is None and "g_emis" in d and d["g_emis"].ndim == 4 and not surface_only:
            # Check if leading dim matches nz_grid rather than n_hours
            if nz_grid is not None and int(d["g_emis"].shape[0]) == nz_grid and "hours" not in d:
                nz = nz_grid

        # Determine time axis
        if "hours" in d:
            hour_indices = [int(h) for h in np.asarray(d["hours"]).ravel()]
        elif "hour_grads" in d:
            hour_indices = list(range(int(d["hour_grads"].shape[0])))
        elif "hour_hvps" in d:
            hour_indices = list(range(int(d["hour_hvps"].shape[0])))
        else:
            hour_indices = [0]
        time_vals, time_units = _compute_time_axis(hour_indices, grid_meta)

        ctrl_species = (
            [str(s).upper() for s in np.asarray(d["ctrl_species"]).tolist()]
            if "ctrl_species" in d
            else []
        )
        spatial_controls = bool(np.asarray(d["spatial_controls"]).item()) if "spatial_controls" in d else (
            ("hour_grads" in d and d["hour_grads"].ndim == 4)
            or ("total_grad" in d and d["total_grad"].ndim == 3)
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        gdnam = grid_meta.get("gdnam", "CMAQ")
        mode_tag = run_summary.get("mode", sens_file.stem)

        with netCDF4.Dataset(output_path, "w", format="NETCDF4") as ds:
            has_latlon, has_crs = _write_cf_grid_and_crs(
                ds,
                ny=ny,
                nx=nx,
                nz=nz,
                time_vals=time_vals,
                time_units=time_units,
                grid_meta=grid_meta,
                title=f"CMAQ-JAX sensitivity output ({mode_tag}, {gdnam})",
                history=f"{now_utc}: exported from {sens_file} via scripts/export_netcdf.py",
            )
            if obj_name:
                ds.objective = str(obj_name)
            if run_summary.get("receptor"):
                ds.receptor_json = json.dumps(run_summary["receptor"])
            for skey in ("loss", "loss_dot", "d1_loss", "d2_loss"):
                if skey in d:
                    setattr(ds, skey, float(np.asarray(d[skey]).item()))

            # 1) Standard CMAQ-JAX adjoint / HVP emission scaling sensitivities
            if "hour_grads" in d:
                hg = np.asarray(d["hour_grads"], dtype=np.float32)
                n_ctrl = hg.shape[-1]
                names = ctrl_species if len(ctrl_species) == n_ctrl else [f"CTRL_{i}" for i in range(n_ctrl)]
                for k_i, spc in enumerate(names):
                    if filter_set is not None and spc not in filter_set:
                        continue
                    if spatial_controls and hg.ndim == 4:
                        v_hg = _create_cf_data_var(
                            ds,
                            f"grad_{spc}",
                            ("time", "y", "x"),
                            units=obj_units,
                            long_name=f"Hourly adjoint sensitivity dJ/d(scale_{spc})",
                            has_latlon=has_latlon,
                            has_crs=has_crs,
                            complevel=complevel,
                        )
                        v_hg[:] = hg[:, :, :, k_i]
                    elif hg.ndim == 2:
                        v_hg = _create_cf_data_var(
                            ds,
                            f"grad_{spc}",
                            ("time",),
                            units=obj_units,
                            long_name=f"Hourly domain-uniform adjoint sensitivity dJ/d(scale_{spc})",
                            has_latlon=False,
                            has_crs=False,
                            complevel=complevel,
                        )
                        v_hg[:] = hg[:, k_i]

            if "total_grad" in d:
                tg = np.asarray(d["total_grad"], dtype=np.float32)
                n_ctrl = tg.shape[-1]
                names = ctrl_species if len(ctrl_species) == n_ctrl else [f"CTRL_{i}" for i in range(n_ctrl)]
                for k_i, spc in enumerate(names):
                    if filter_set is not None and spc not in filter_set:
                        continue
                    if spatial_controls and tg.ndim == 3:
                        v_tg = _create_cf_data_var(
                            ds,
                            f"total_grad_{spc}",
                            ("y", "x"),
                            units=obj_units,
                            long_name=f"Time-integrated spatial adjoint sensitivity sum_t dJ/d(scale_{spc})",
                            has_latlon=has_latlon,
                            has_crs=has_crs,
                            complevel=complevel,
                        )
                        v_tg[:] = tg[:, :, k_i]
                    elif tg.ndim == 1:
                        setattr(ds, f"total_grad_{spc}", float(tg[k_i]))

            if "hour_hvps" in d:
                hh = np.asarray(d["hour_hvps"], dtype=np.float32)
                n_ctrl = hh.shape[-1]
                names = ctrl_species if len(ctrl_species) == n_ctrl else [f"CTRL_{i}" for i in range(n_ctrl)]
                for k_i, spc in enumerate(names):
                    if filter_set is not None and spc not in filter_set:
                        continue
                    if spatial_controls and hh.ndim == 4:
                        v_hh = _create_cf_data_var(
                            ds,
                            f"hvp_{spc}",
                            ("time", "y", "x"),
                            units=obj_units,
                            long_name=f"Hourly 2nd-order HVP sensitivity d2J/d(scale_{spc})dv",
                            has_latlon=has_latlon,
                            has_crs=has_crs,
                            complevel=complevel,
                        )
                        v_hh[:] = hh[:, :, :, k_i]
                    elif hh.ndim == 2:
                        v_hh = _create_cf_data_var(
                            ds,
                            f"hvp_{spc}",
                            ("time",),
                            units=obj_units,
                            long_name=f"Hourly domain-uniform 2nd-order HVP sensitivity for {spc}",
                            has_latlon=False,
                            has_crs=False,
                            complevel=complevel,
                        )
                        v_hh[:] = hh[:, k_i]

            if "total_hvp" in d:
                th = np.asarray(d["total_hvp"], dtype=np.float32)
                n_ctrl = th.shape[-1]
                names = ctrl_species if len(ctrl_species) == n_ctrl else [f"CTRL_{i}" for i in range(n_ctrl)]
                for k_i, spc in enumerate(names):
                    if filter_set is not None and spc not in filter_set:
                        continue
                    if spatial_controls and th.ndim == 3:
                        v_th = _create_cf_data_var(
                            ds,
                            f"total_hvp_{spc}",
                            ("y", "x"),
                            units=obj_units,
                            long_name=f"Time-integrated spatial 2nd-order HVP sensitivity for {spc}",
                            has_latlon=has_latlon,
                            has_crs=has_crs,
                            complevel=complevel,
                        )
                        v_th[:] = th[:, :, k_i]
                    elif th.ndim == 1:
                        setattr(ds, f"total_hvp_{spc}", float(th[k_i]))

            # 2) Receptor mask, hour weights, and surface initial-condition sensitivities
            if "receptor_mask" in d and d["receptor_mask"].shape == (ny, nx):
                v_rm = _create_cf_data_var(
                    ds,
                    "receptor_mask",
                    ("y", "x"),
                    units="1",
                    long_name="Normalized surface receptor averaging weights",
                    has_latlon=has_latlon,
                    has_crs=has_crs,
                    complevel=complevel,
                )
                v_rm[:] = np.asarray(d["receptor_mask"], dtype=np.float32)

            if "hour_weights" in d and len(d["hour_weights"]) == len(time_vals):
                v_hw = _create_cf_data_var(
                    ds,
                    "hour_weights",
                    ("time",),
                    units="1",
                    long_name="Temporal objective averaging weights",
                    has_latlon=False,
                    has_crs=False,
                    complevel=complevel,
                )
                v_hw[:] = np.asarray(d["hour_weights"], dtype=np.float32)

            for k in sorted(keys):
                if k.startswith("state0_grad_") and d[k].shape == (ny, nx):
                    v_s0 = _create_cf_data_var(
                        ds,
                        k,
                        ("y", "x"),
                        units=f"{obj_units} / ppmV",
                        long_name=f"Surface initial condition adjoint sensitivity ({k})",
                        has_latlon=has_latlon,
                        has_crs=has_crs,
                        complevel=complevel,
                    )
                    v_s0[:] = np.asarray(d[k], dtype=np.float32)

            # 3) Generic custom sens_*.npz arrays (e.g. g_emis, g_conc, g_aero, hvp_*)
            handled = {
                "loss",
                "loss_dot",
                "d1_loss",
                "d2_loss",
                "hour_grads",
                "total_grad",
                "total_grad_by_species",
                "hour_hvps",
                "total_hvp",
                "total_hvp_by_species",
                "ctrl_species",
                "spatial_controls",
                "receptor_mask",
                "hour_weights",
                "hours",
                "tangent",
            }
            gas_names_meta = (
                [str(s) for s in np.asarray(d["gas_species"]).tolist()]
                if "gas_species" in d
                else list(grid_meta.get("species_names", ()))
            )
            nr_names_meta = (
                [str(s) for s in np.asarray(d["nr_species"]).tolist()]
                if "nr_species" in d
                else []
            )
            aero_names_meta = (
                [str(s) for s in np.asarray(d["aero_species"]).tolist()]
                if "aero_species" in d
                else []
            )
            for k in sorted(keys):
                if (
                    k in handled
                    or (k.startswith("state0_grad_") and d[k].shape == (ny, nx))
                    or k in ds.variables
                ):
                    continue
                arr = np.asarray(d[k])
                if not np.issubdtype(arr.dtype, np.floating):
                    continue
                if arr.shape == (ny, nx):
                    v = _create_cf_data_var(
                        ds,
                        k,
                        ("y", "x"),
                        units=obj_units,
                        long_name=f"2D sensitivity field {k}",
                        has_latlon=has_latlon,
                        has_crs=has_crs,
                        complevel=complevel,
                    )
                    v[:] = arr.astype(np.float32)
                elif arr.ndim == 3 and arr.shape[:2] == (ny, nx):
                    n_c = arr.shape[2]
                    c_names = (
                        ctrl_species
                        if len(ctrl_species) == n_c
                        else (gas_names_meta if len(gas_names_meta) == n_c else [f"{i}" for i in range(n_c)])
                    )
                    for ci, cname in enumerate(c_names):
                        if filter_set is not None and cname.upper() not in filter_set:
                            continue
                        vname = f"{k}_{cname}"
                        if vname not in ds.variables:
                            v = _create_cf_data_var(
                                ds,
                                vname,
                                ("y", "x"),
                                units=obj_units,
                                long_name=f"2D sensitivity {k} ({cname})",
                                has_latlon=has_latlon,
                                has_crs=has_crs,
                                complevel=complevel,
                            )
                            v[:] = arr[:, :, ci].astype(np.float32)
                elif arr.ndim == 3 and arr.shape == (len(time_vals), ny, nx):
                    v = _create_cf_data_var(
                        ds,
                        k,
                        ("time", "y", "x"),
                        units=obj_units,
                        long_name=f"Hourly 2D sensitivity field {k}",
                        has_latlon=has_latlon,
                        has_crs=has_crs,
                        complevel=complevel,
                    )
                    v[:] = arr.astype(np.float32)
                elif arr.ndim == 4 and arr.shape[1:3] == (ny, nx):
                    # (nz, ny, nx, n_spc)
                    n_z, _, _, n_c = arr.shape
                    if (not surface_only) and nz is not None and n_z == nz:
                        if k.endswith("_nr") and len(nr_names_meta) == n_c:
                            c_names = nr_names_meta
                        elif len(gas_names_meta) == n_c:
                            c_names = gas_names_meta
                        elif len(ctrl_species) == n_c:
                            c_names = ctrl_species
                        else:
                            c_names = [f"{i}" for i in range(n_c)]
                        for ci, cname in enumerate(c_names):
                            if filter_set is not None and cname.upper() not in filter_set:
                                continue
                            vname = f"{k}_{cname}"
                            if vname not in ds.variables:
                                v = _create_cf_data_var(
                                    ds,
                                    vname,
                                    ("lay", "y", "x"),
                                    units=obj_units,
                                    long_name=f"3D sensitivity {k} ({cname})",
                                    has_latlon=has_latlon,
                                    has_crs=has_crs,
                                    complevel=complevel,
                                )
                                v[:] = arr[:, :, :, ci].astype(np.float32)
                elif arr.ndim == 5 and arr.shape[1:3] == (ny, nx) and arr.shape[4] == 3:
                    # (nz, ny, nx, n_aerospc, 3) -> sum over modes
                    n_z, _, _, n_a, _ = arr.shape
                    if (not surface_only) and nz is not None and n_z == nz:
                        a_names = (
                            aero_names_meta
                            if len(aero_names_meta) == n_a
                            else [f"AERO_{i}" for i in range(n_a)]
                        )
                        arr_bulk = arr.sum(axis=-1)
                        for ai, aname in enumerate(a_names):
                            if filter_set is not None and aname.upper() not in filter_set:
                                continue
                            vname = f"{k}_{aname}"
                            if vname not in ds.variables:
                                v = _create_cf_data_var(
                                    ds,
                                    vname,
                                    ("lay", "y", "x"),
                                    units=obj_units,
                                    long_name=f"3D modal-sum sensitivity {k} ({aname})",
                                    has_latlon=has_latlon,
                                    has_crs=has_crs,
                                    complevel=complevel,
                                )
                                v[:] = arr_bulk[:, :, :, ai].astype(np.float32)
                    elif surface_only:
                        c_names = (
                            gas_names_meta
                            if len(gas_names_meta) == n_c
                            else (ctrl_species if len(ctrl_species) == n_c else [f"{i}" for i in range(n_c)])
                        )
                        for ci, cname in enumerate(c_names):
                            if filter_set is not None and cname.upper() not in filter_set:
                                continue
                            vname = f"{k}_{cname}"
                            if vname not in ds.variables:
                                v = _create_cf_data_var(
                                    ds,
                                    vname,
                                    ("y", "x"),
                                    units=obj_units,
                                    long_name=f"Surface sensitivity {k} ({cname})",
                                    has_latlon=has_latlon,
                                    has_crs=has_crs,
                                    complevel=complevel,
                                )
                                v[:] = arr[0, :, :, ci].astype(np.float32)

            written_vars = [
                k
                for k in ds.variables
                if k not in ("time", "lay", "sigma_mid", "sigma_face", "y", "x", "lat", "lon", "crs")
            ]

    return {
        "mode": "adjoint",
        "output_path": str(output_path),
        "n_hours": len(time_vals),
        "grid_shape": [nz or 1, ny, nx],
        "variables": written_vars,
    }


def _resolve_restart_npz_input(input_path: Path) -> Path:
    """Resolve a single restart ``.npz`` file from an explicit file or forward output directory."""
    p = Path(input_path)
    if p.is_file():
        return p
    if p.is_dir():
        cands = sorted(p.glob("restart_hour_*.npz"))
        if cands:
            return cands[-1]
        init_p = p / "init_state.npz"
        if init_p.is_file():
            return init_p
        raise FileNotFoundError(
            f"No restart_hour_*.npz (or init_state.npz) found in {p} for CGRID/MEDIA_CONC export."
        )
    raise FileNotFoundError(f"Input path does not exist: {p}")


def _resolve_restart_ioapi_timestamp(
    restart_meta: dict[str, Any],
    restart_path: Path,
    grid_meta: dict[str, Any],
) -> tuple[int, int]:
    """Determine IOAPI ``(YYYYDDD, HHMMSS)`` timestamp for a restart checkpoint."""
    rts = restart_meta.get("restart_timestamp")
    if isinstance(rts, (list, tuple)) and len(rts) == 2 and int(rts[0]) > 0:
        return (int(rts[0]), int(rts[1]))

    hour_idx = (
        int(restart_meta["restart_hour"])
        if "restart_hour" in restart_meta
        else _extract_hour_index(restart_path, 0)
    )
    tstep_sec = int(round(_tstep_to_seconds(int(grid_meta.get("tstep", 10000)))))
    hjdate = grid_meta.get("hour_jdate")
    hjtime = grid_meta.get("hour_jtime")
    if hjdate is not None and hjtime is not None:
        jd_arr = np.asarray(hjdate, dtype=np.int64).ravel()
        jt_arr = np.asarray(hjtime, dtype=np.int64).ravel()
        n = min(len(jd_arr), len(jt_arr))
        if n > 0:
            if 0 <= hour_idx < n and int(jd_arr[hour_idx]) > 0:
                return (int(jd_arr[hour_idx]), int(jt_arr[hour_idx]))
            if int(jd_arr[n - 1]) > 0:
                dt0 = _ioapi_to_datetime(int(jd_arr[n - 1]), int(jt_arr[n - 1]))
                if dt0 is not None:
                    dt_t = dt0 + timedelta(seconds=(hour_idx - (n - 1)) * tstep_sec)
                    return (
                        dt_t.year * 1000 + dt_t.timetuple().tm_yday,
                        dt_t.hour * 10000 + dt_t.minute * 100 + dt_t.second,
                    )
    sdate = int(grid_meta.get("sdate", 0) or 0)
    stime = int(grid_meta.get("stime", 0) or 0)
    dt_s = _ioapi_to_datetime(sdate, stime)
    if dt_s is not None:
        dt_t = dt_s + timedelta(seconds=hour_idx * tstep_sec)
        return (
            dt_t.year * 1000 + dt_t.timetuple().tm_yday,
            dt_t.hour * 10000 + dt_t.minute * 100 + dt_t.second,
        )
    return (0, 0)


def _write_ioapi_header(
    ds: netCDF4.Dataset,
    *,
    nz: int,
    ny: int,
    nx: int,
    var_names: Sequence[str],
    jdate: int,
    jtime: int,
    grid_meta: dict[str, Any],
    filedesc: str,
) -> None:
    """Populate standard IOAPI-3.2 dimensions, global attributes, and ``TFLAG``."""
    n_vars = len(var_names)
    ds.createDimension("TSTEP", 1)
    ds.createDimension("DATE-TIME", 2)
    ds.createDimension("LAY", nz)
    ds.createDimension("VAR", n_vars)
    ds.createDimension("ROW", ny)
    ds.createDimension("COL", nx)

    ds.FTYPE = np.int32(1)
    ds.SDATE = np.int32(int(jdate))
    ds.STIME = np.int32(int(jtime))
    ds.TSTEP = np.int32(int(grid_meta.get("tstep", 10000)))
    ds.NTHIK = np.int32(1)
    ds.NCOLS = np.int32(nx)
    ds.NROWS = np.int32(ny)
    ds.NLAYS = np.int32(nz)
    ds.NVARS = np.int32(n_vars)
    for k, attr in (("gdtyp", "GDTYP"), ("vgtyp", "VGTYP")):
        if k in grid_meta and grid_meta[k] is not None:
            setattr(ds, attr, np.int32(int(grid_meta[k])))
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
        if k in grid_meta and grid_meta[k] is not None:
            val = grid_meta[k]
            if not isinstance(val, np.ndarray):
                setattr(ds, attr, np.float64(float(val)))
    if "x3face" in grid_meta and grid_meta["x3face"] is not None:
        ds.VGLVLS = np.asarray(grid_meta["x3face"], dtype=np.float32)
    if "gdnam" in grid_meta and grid_meta["gdnam"]:
        ds.GDNAM = f"{str(grid_meta['gdnam']):<16}"[:16]
    setattr(ds, "VAR-LIST", "".join(f"{v:<16}" for v in var_names))
    ds.FILEDESC = filedesc

    tf = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
    tf.units = "<YYYYDDD,HHMMSS>"
    tf.long_name = "TFLAG"
    tf.var_desc = "Timestep-valid flags:  (1) YYYYDDD or (2) HHMMSS"
    tf[0, :, 0] = int(jdate)
    tf[0, :, 1] = int(jtime)


def _read_restart_meta_json(data: Any) -> dict[str, Any]:
    if "_meta_json" not in data:
        return {}
    raw = data["_meta_json"].item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        parsed = json.loads(str(raw))
        return dict(parsed) if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def export_media_conc_netcdf(
    restart_path: Path,
    output_path: Path,
    *,
    grid_meta: dict[str, Any],
    float64: bool = False,
) -> dict[str, Any]:
    """Export STAGE NH3 bidirectional ``Gamma1``/``Gamma2`` from a restart ``.npz`` to IOAPI ``CCTM_MEDIA_CONC``."""
    rp = _resolve_restart_npz_input(restart_path)
    with np.load(rp) as data:
        if "abflux_gamma1" not in data or "abflux_gamma2" not in data:
            raise KeyError(
                f"Restart file {rp} does not contain abflux_gamma1/abflux_gamma2 for MEDIA_CONC export."
            )
        g1 = np.asarray(data["abflux_gamma1"], dtype=np.float64)
        g2 = np.asarray(data["abflux_gamma2"], dtype=np.float64)
        rmeta = _read_restart_meta_json(data)

    ny, nx = g1.shape
    jdate, jtime = _resolve_restart_ioapi_timestamp(rmeta, rp, grid_meta)
    nc_dtype = "f8" if float64 else "f4"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    var_names = ["Gamma1", "Gamma2"]

    with netCDF4.Dataset(output_path, "w", format="NETCDF4_CLASSIC") as ds:
        _write_ioapi_header(
            ds,
            nz=1,
            ny=ny,
            nx=nx,
            var_names=var_names,
            jdate=jdate,
            jtime=jtime,
            grid_meta=grid_meta,
            filedesc="CMAQ-JAX STAGE NH3 bidirectional soil restart state (CCTM_MEDIA_CONC)",
        )
        for vname, arr, desc in (
            ("Gamma1", g1, "Soil layer-1 NH3 emission potential [NH4+]/[H+]"),
            ("Gamma2", g2, "Soil layer-2 NH3 emission potential [NH4+]/[H+]"),
        ):
            v = ds.createVariable(vname, nc_dtype, ("TSTEP", "LAY", "ROW", "COL"))
            v.units = "1"
            v.long_name = vname
            v.var_desc = desc
            v[0, 0, :, :] = arr.astype(np.float64 if float64 else np.float32)

    return {
        "mode": "media_conc",
        "output_path": str(output_path),
        "n_hours": 1,
        "grid_shape": [1, ny, nx],
        "timestamp": [jdate, jtime],
        "variables": var_names,
    }


def export_cgrid_netcdf(
    restart_path: Path,
    output_path: Path,
    *,
    grid_meta: dict[str, Any],
    mech_name: str | None = None,
    float64: bool = False,
) -> dict[str, Any]:
    """Export a CMAQ-JAX ``restart_hour_*.npz`` checkpoint to an IOAPI ``CCTM_CGRID`` NetCDF.

    Writes all gas mechanism species (``ppmV``), all present modal aerosol mass species
    (``micrograms/m**3``), modal number (``NUMATKN``, ``NUMACC``, ``NUMCOR`` in ``m**-3``),
    modal surface area (``SRFATKN``, ``SRFACC``, ``SRFCOR`` in ``m**2/m**3``), and all
    non-reactive species (``ppmV``), matching EPA CMAQ ``CCTM_CGRID`` layout for restart
    interoperability with both CMAQ-JAX and Fortran CMAQ.
    """
    rp = _resolve_restart_npz_input(restart_path)
    with np.load(rp) as data:
        if "conc" not in data:
            raise KeyError(f"Restart file {rp} is missing 'conc' array required for CGRID export.")
        conc = np.asarray(data["conc"], dtype=np.float64)
        aero_mass = np.asarray(data["aero_mass"], dtype=np.float64) if "aero_mass" in data else None
        aero_num = np.asarray(data["aero_num"], dtype=np.float64) if "aero_num" in data else None
        aero_srf = np.asarray(data["aero_srf"], dtype=np.float64) if "aero_srf" in data else None
        nr_conc = np.asarray(data["nr_conc"], dtype=np.float64) if "nr_conc" in data else None
        rmeta = _read_restart_meta_json(data)

    nz, ny, nx, n_spc = conc.shape
    eff_mech = mech_name or rmeta.get("mech") or grid_meta.get("mech_name")

    # Resolve species & modal aerosol names from cmaq_jax mechanism metadata when sizes match,
    # falling back gracefully to grid_meta names for synthetic/minimal test bundles.
    gas_names: list[str] = list(grid_meta.get("species_names", ()))
    nr_names: list[str] = list(grid_meta.get("nr_names", ()))
    aero_table = None
    if eff_mech:
        repo_src = Path(__file__).resolve().parents[1] / "src"
        if str(repo_src) not in sys.path:
            sys.path.insert(0, str(repo_src))
        try:
            from cmaq_jax.aero import build_aero_mech_map
            from cmaq_jax.box import CB6r5Model

            m_obj = CB6r5Model.from_mechanism(str(eff_mech))
            amap = build_aero_mech_map(m_obj.mech, mech_name=str(eff_mech))
            if len(m_obj.mech.species) == n_spc:
                gas_names = [str(s) for s in m_obj.mech.species]
            if nr_conc is not None and len(amap.nr_names) == nr_conc.shape[3]:
                nr_names = [str(s) for s in amap.nr_names]
            if aero_mass is not None and amap.aero_table.n_aerospc == aero_mass.shape[3]:
                aero_table = amap.aero_table
        except Exception:
            aero_table = None

    if len(gas_names) != n_spc:
        gas_names = [f"SPC_{i:03d}" for i in range(n_spc)]
    if nr_conc is not None and len(nr_names) != nr_conc.shape[3]:
        nr_names = [f"NR_{i:03d}" for i in range(nr_conc.shape[3])]

    # Assemble ordered (var_name, data_3d, units, desc) records.
    # Note: CMAQ gas/het mechanisms include ~25 aerosol species names (e.g. ASO4J, ANO3J, ACLJ)
    # for KHETERO; when aero_mass is present, authoritative modal aerosol mass takes precedence
    # over any identically named placeholder in conc, matching EPA CMAQ CCTM_CGRID.
    records: list[tuple[str, np.ndarray, str, str]] = []
    var_to_idx: dict[str, int] = {}

    def _add_rec(
        vname: str,
        arr3d: np.ndarray,
        units: str,
        desc: str,
        *,
        overwrite: bool = False,
    ) -> None:
        if vname in var_to_idx:
            if overwrite:
                records[var_to_idx[vname]] = (vname, arr3d, units, desc)
            return
        var_to_idx[vname] = len(records)
        records.append((vname, arr3d, units, desc))

    for i, sname in enumerate(gas_names):
        _add_rec(sname, conc[..., i], "ppmV", f"Gas species {sname} mixing ratio")

    if aero_mass is not None:
        if aero_table is not None:
            present = np.asarray(aero_table.mode_present, dtype=bool)
            for i in range(aero_table.n_aerospc):
                for m in range(aero_mass.shape[4]):
                    if not present[i, m]:
                        continue
                    vname = aero_table.modal_name(i, m)
                    _add_rec(
                        vname,
                        aero_mass[..., i, m],
                        "micrograms/m**3",
                        f"Modal aerosol mass {vname}",
                        overwrite=True,
                    )
        else:
            bulk_names = list(grid_meta.get("aero_species_names", ()))
            if len(bulk_names) != aero_mass.shape[3]:
                bulk_names = [f"AERO_{i:02d}" for i in range(aero_mass.shape[3])]
            mode_suffix = ("I", "J", "K")
            for i, bname in enumerate(bulk_names):
                for m in range(min(aero_mass.shape[4], 3)):
                    vname = f"{bname}{mode_suffix[m]}"
                    _add_rec(
                        vname,
                        aero_mass[..., i, m],
                        "micrograms/m**3",
                        f"Modal aerosol mass {vname}",
                        overwrite=True,
                    )
        if aero_num is not None:
            for m, n_var in enumerate(("NUMATKN", "NUMACC", "NUMCOR")):
                if m < aero_num.shape[3]:
                    _add_rec(n_var, aero_num[..., m], "m**-3", f"Aerosol number {n_var}")
        if aero_srf is not None:
            for m, s_var in enumerate(("SRFATKN", "SRFACC", "SRFCOR")):
                if m < aero_srf.shape[3]:
                    _add_rec(s_var, aero_srf[..., m], "m**2/m**3", f"Aerosol surface area {s_var}")

    if nr_conc is not None:
        for i, nname in enumerate(nr_names):
            _add_rec(nname, nr_conc[..., i], "ppmV", f"Non-reactive species {nname} mixing ratio")

    jdate, jtime = _resolve_restart_ioapi_timestamp(rmeta, rp, grid_meta)
    nc_dtype = "f8" if float64 else "f4"
    out_dtype = np.float64 if float64 else np.float32
    var_names = [r[0] for r in records]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(output_path, "w", format="NETCDF4_CLASSIC") as ds:
        _write_ioapi_header(
            ds,
            nz=nz,
            ny=ny,
            nx=nx,
            var_names=var_names,
            jdate=jdate,
            jtime=jtime,
            grid_meta=grid_meta,
            filedesc="CMAQ-JAX instantaneous 3D chemical restart state (CCTM_CGRID)",
        )
        for vname, arr3d, units, desc in records:
            v = ds.createVariable(vname, nc_dtype, ("TSTEP", "LAY", "ROW", "COL"))
            v.units = units
            v.long_name = vname
            v.var_desc = desc
            v[0, :, :, :] = arr3d.astype(out_dtype)

    return {
        "mode": "cgrid",
        "output_path": str(output_path),
        "n_hours": 1,
        "grid_shape": [nz, ny, nx],
        "timestamp": [jdate, jtime],
        "variables": var_names,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export CMAQ-JAX forward or adjoint .npz outputs to CF-1.8 compliant NetCDF-4."
    )
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Forward output directory, adjoint output directory, or single .npz file.",
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination NetCDF-4 (.nc) file path.",
    )
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Optional bundle directory (or grid.npz path) for CRS, lat/lon, time, and species metadata.",
    )
    p.add_argument(
        "--species",
        type=str,
        default=None,
        help=(
            "Comma-separated species/diagnostics to export (e.g. 'O3,NO2,PM25_TOT'), or 'ALL'. "
            "Defaults to key O3/NOx/PM2.5 subset for forward runs and ALL control species for adjoint runs."
        ),
    )
    p.add_argument(
        "--surface-only",
        action="store_true",
        help="Export only layer 0 (surface) as (time, y, x) for compact 2D maps.",
    )
    p.add_argument(
        "--include-dep",
        action="store_true",
        help="Also export 2D hourly dry/wet deposition fields (DDEP_*, WDEP_*) in forward mode.",
    )
    p.add_argument(
        "--ppb",
        action="store_true",
        help="Convert gas/NR mixing ratios from ppmV to ppbV (x1000) in forward mode.",
    )
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument("--adjoint", action="store_true", help="Force adjoint/sensitivity export mode.")
    mode_grp.add_argument("--forward", action="store_true", help="Force forward concentration export mode.")
    mode_grp.add_argument(
        "--cgrid",
        action="store_true",
        help="Export a restart_hour_*.npz checkpoint as a CMAQ IOAPI CCTM_CGRID NetCDF.",
    )
    mode_grp.add_argument(
        "--media-conc",
        action="store_true",
        help="Export STAGE NH3 bidirectional soil state from restart_hour_*.npz as IOAPI CCTM_MEDIA_CONC NetCDF.",
    )
    p.add_argument(
        "--media-conc-out",
        type=Path,
        default=None,
        help="Optional companion CCTM_MEDIA_CONC output path when exporting --cgrid.",
    )
    p.add_argument(
        "--mech",
        type=str,
        default=None,
        help="Optional mechanism name override for --cgrid export when grid.npz metadata is absent.",
    )
    p.add_argument(
        "--float64",
        action="store_true",
        help="Write float64 variables in --cgrid / --media-conc mode (default: CMAQ standard float32).",
    )
    p.add_argument(
        "--complevel",
        type=int,
        default=4,
        choices=range(0, 10),
        help="NetCDF-4 zlib compression level 0..9 (default: 4).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    grid_npz = _resolve_grid_npz_path(args.input, args.bundle_dir)
    grid_meta = load_grid_meta_np(grid_npz)

    if args.cgrid:
        rp = _resolve_restart_npz_input(args.input)
        files = [rp]
        res = export_cgrid_netcdf(
            rp,
            args.output,
            grid_meta=grid_meta,
            mech_name=args.mech,
            float64=bool(args.float64),
        )
        if args.media_conc_out is not None:
            mc_res = export_media_conc_netcdf(
                rp,
                args.media_conc_out,
                grid_meta=grid_meta,
                float64=bool(args.float64),
            )
            res["media_conc_output_path"] = mc_res["output_path"]
    elif args.media_conc:
        rp = _resolve_restart_npz_input(args.input)
        files = [rp]
        res = export_media_conc_netcdf(
            rp,
            args.output,
            grid_meta=grid_meta,
            float64=bool(args.float64),
        )
    else:
        forced_mode = "adjoint" if args.adjoint else ("forward" if args.forward else None)
        mode, files = _detect_input_mode(args.input, forced_mode)
        if mode == "forward":
            res = export_forward_netcdf(
                files,
                args.output,
                grid_meta=grid_meta,
                species_spec=args.species,
                surface_only=args.surface_only,
                include_dep=args.include_dep,
                to_ppb=args.ppb,
                complevel=args.complevel,
            )
        else:
            res = export_adjoint_netcdf(
                files,
                args.output,
                grid_meta=grid_meta,
                species_spec=args.species,
                surface_only=args.surface_only,
                complevel=args.complevel,
            )

    size_mb = Path(res["output_path"]).stat().st_size / (1024.0 * 1024.0)
    hdr = "IOAPI Restart NetCDF" if res["mode"] in ("cgrid", "media_conc") else "CF-1.8 NetCDF-4"
    print(f"=== CMAQ-JAX {hdr} Export ({res['mode']}) ===")
    print(f"  Input      : {args.input} ({len(files)} file(s))")
    print(f"  Grid meta  : {grid_npz if grid_npz is not None else 'none (using index coordinates)'}")
    print(f"  Output     : {res['output_path']} ({size_mb:.2f} MB)")
    print(f"  Shape      : time={res['n_hours']}, lay={res['grid_shape'][0]}, y={res['grid_shape'][1]}, x={res['grid_shape'][2]}")
    print(f"  Variables  : {len(res['variables'])} ({', '.join(res['variables'][:12])}{'...' if len(res['variables']) > 12 else ''})")
    return res


if __name__ == "__main__":
    main()
