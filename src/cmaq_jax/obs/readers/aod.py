"""NASA VIIRS Deep Blue Level-2 550 nm Aerosol Optical Depth reader and 2D operator builder (P5).

Reference manual
----------------
NASA VIIRS Deep Blue Aerosol Level-2 Product User Guide
(``AERDB_L2_VIIRS_NOAA20`` v2.1 / ``AERDB_L2_VIIRS_SNPP`` v2.0; Hsu et al., 2019,
*JGR-Atmospheres*, 124, 3047–3073; Sayer et al., 2019, *JGR-Atmospheres*, 124,
1996–2015).

Why Deep Blue (AERDB) over Dark Target (AERDT)
----------------------------------------------
Deep Blue retrieves 550 nm AOD seamlessly across both vegetated surfaces (such
as the forested Southeast US in 12SE1) *and* bright land surfaces (urban cores,
bare soils, coastal sands, and western US semi-arid/desert domains), merges land
(Deep Blue) and water (SOAR) into a single QA-screened best-estimate SDS
(``Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate``), and provides
pixel-level prognostic uncertainty over both land and ocean.

Model-comparison equation
-------------------------
For pixel ``p`` overlapping 2D model grid cells ``(j, i)`` with footprint area
fractions ``f_{p,j,i}`` (summing to 1 over the pixel quadrilateral):

.. math::

    \\tau_{550, p}^{\\text{model}} = \\sum_{(j, i)} f_{p, j, i} \\, \\text{aod\\_550}[j, i]
    \\quad [1]

where ``aod_550`` is the 2D ``(ny, nx)`` hourly-mean 550 nm column aerosol
optical depth from :class:`~cmaq_jax.driver_3d.HourlyStepOutput`.

Verified real-file NetCDF variables (AERDB_L2_VIIRS_NOAA20 v2.1.0 & SNPP v2.0.0)
--------------------------------------------------------------------------------
- ``Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate`` ``(Idx_Atrack, Idx_Xtrack)``
  ``float32`` ``[1]``, ``_FillValue = -999.0`` (QA-filtered: Land QA >= 2, Ocean QA == 3)
- ``Aerosol_Optical_Thickness_550_Land_Ocean`` ``(Idx_Atrack, Idx_Xtrack)`` ``float32`` ``[1]``
  (unfiltered retrievals, QA 1–3; used only if ``qa_min < 0.34``)
- ``Aerosol_Optical_Thickness_QA_Flag_Land`` ``(Idx_Atrack, Idx_Xtrack)`` ``int32``
  (``0=no retrieval, 1=poor, 2=moderate, 3=good``)
- ``Aerosol_Optical_Thickness_QA_Flag_Ocean`` ``(Idx_Atrack, Idx_Xtrack)`` ``int32``
  (``0=no retrieval, 1=poor, 3=good``)
- ``Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land`` ``(Idx_Atrack, Idx_Xtrack)``
  ``float32`` ``[1]``, ``_FillValue = -999.0``
- ``Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean`` ``(Idx_Atrack, Idx_Xtrack)``
  ``float32`` ``[1]``, ``_FillValue = -999.0``
- ``Latitude``, ``Longitude`` ``(Idx_Atrack, Idx_Xtrack)`` ``float32`` ``[degrees]``
- ``Scan_Start_Time`` ``(Idx_Atrack, Idx_Xtrack)`` ``float64`` ``[seconds since TAI93]``
  (converted to UTC Unix epoch via ``TAI93_EPOCH + Scan_Start_Time - 10.0``)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..cost import DEFAULT_SATELLITE_ABS_FLOOR, compute_satellite_sigma
from ..grid_map import LCCProjection, compute_footprint_weights, superob_linear_rows

# TAI93 epoch (1993-01-01 00:00:00) and leap seconds elapsed between 1993-01-01
# (TAI - UTC = 27 s) and 2017-01-01..present (TAI - UTC = 37 s): delta = 10.0 s.
TAI93_UNIX_EPOCH: float = float(datetime(1993, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp())
TAI93_TO_UTC_LEAP_S: float = 10.0


@dataclass(frozen=True)
class VIIRSAODPixels:
    """Filtered VIIRS Deep Blue L2 550 nm AOD pixels ready for 2D operator assembly."""

    y: np.ndarray                 # (n,) [1]
    precision: np.ndarray         # (n,) [1] expected uncertainty
    qa_flag: np.ndarray           # (n,) int32 max(qa_land, qa_ocean) in {1, 2, 3}
    lat: np.ndarray               # (n,) [deg N]
    lon: np.ndarray               # (n,) [deg E]
    lat_corners: np.ndarray       # (n, 4) [deg N]
    lon_corners: np.ndarray       # (n, 4) [deg E]
    time_utc: np.ndarray          # (n,) Unix epoch [s] UTC
    n_total_raw: int = 0
    n_qa_rejected: int = 0
    aod_var: str = "Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate"
    precision_var: str = (
        "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land/"
        "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean"
    )


def _filled_f64(var) -> np.ndarray:
    arr = var[:]
    if np.ma.isMaskedArray(arr):
        return np.asarray(np.ma.filled(arr.astype(np.float64), np.nan), dtype=np.float64)
    out = np.asarray(arr, dtype=np.float64)
    fv = getattr(var, "_FillValue", None)
    if fv is not None:
        out = np.where(out == float(fv), np.nan, out)
    return out


def _filled_i32(var, fill_val: int = 0) -> np.ndarray:
    arr = var[:]
    if np.ma.isMaskedArray(arr):
        return np.asarray(np.ma.filled(arr, fill_val), dtype=np.int32)
    return np.asarray(arr, dtype=np.int32)


def swath_centers_to_corners(
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
    *,
    default_half_deg: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize ``(n_a, n_x, 4)`` pixel corner coordinates from ``(n_a, n_x)`` swath centers.

    NASA VIIRS Deep Blue L2 granules provide cell-center ``Latitude`` and
    ``Longitude`` on a 6 km swath lattice without explicit corner bounds.
    Interior corners are midpoints of the four surrounding cell centers; swath
    edges are linearly extrapolated from adjacent cells (with a fallback
    ``default_half_deg`` half-width when ``n_a == 1`` or ``n_x == 1``).
    """
    lat = np.asarray(lat_2d, dtype=np.float64)
    lon = np.asarray(lon_2d, dtype=np.float64)
    if lat.ndim != 2 or lat.shape != lon.shape:
        raise ValueError(f"Expected matching 2D lat/lon swath arrays, got {lat.shape} vs {lon.shape}.")
    na, nx = lat.shape
    if na == 0 or nx == 0:
        return np.zeros((na, nx, 4), dtype=np.float64), np.zeros((na, nx, 4), dtype=np.float64)

    def _grid_nodes(arr: np.ndarray) -> np.ndarray:
        # Step 1: extrapolate along axis 1 -> (na, nx + 1)
        if nx == 1:
            x_edges = np.stack([arr[:, 0] - default_half_deg, arr[:, 0] + default_half_deg], axis=1)
        else:
            x_edges = np.empty((na, nx + 1), dtype=np.float64)
            x_edges[:, 1:-1] = 0.5 * (arr[:, :-1] + arr[:, 1:])
            x_edges[:, 0] = arr[:, 0] - 0.5 * (arr[:, 1] - arr[:, 0])
            x_edges[:, -1] = arr[:, -1] + 0.5 * (arr[:, -1] - arr[:, -2])
        # Step 2: extrapolate along axis 0 -> (na + 1, nx + 1)
        if na == 1:
            nodes = np.stack([x_edges[0] - default_half_deg, x_edges[0] + default_half_deg], axis=0)
        else:
            nodes = np.empty((na + 1, nx + 1), dtype=np.float64)
            nodes[1:-1, :] = 0.5 * (x_edges[:-1, :] + x_edges[1:, :])
            nodes[0, :] = x_edges[0, :] - 0.5 * (x_edges[1, :] - x_edges[0, :])
            nodes[-1, :] = x_edges[-1, :] + 0.5 * (x_edges[-1, :] - x_edges[-2, :])
        return nodes

    lat_nodes = _grid_nodes(lat)
    lon_nodes = _grid_nodes(lon)

    lat_c = np.stack(
        [lat_nodes[:-1, :-1], lat_nodes[:-1, 1:], lat_nodes[1:, 1:], lat_nodes[1:, :-1]],
        axis=-1,
    )
    lon_c = np.stack(
        [lon_nodes[:-1, :-1], lon_nodes[:-1, 1:], lon_nodes[1:, 1:], lon_nodes[1:, :-1]],
        axis=-1,
    )
    return lat_c, lon_c


def tai93_to_utc_epoch(scan_start_tai93: np.ndarray) -> np.ndarray:
    """Convert NASA TAI93 seconds (since 1993-01-01 TAI) to UTC Unix epoch seconds."""
    return TAI93_UNIX_EPOCH + np.asarray(scan_start_tai93, dtype=np.float64) - TAI93_TO_UTC_LEAP_S


def _empty_viirs_aod_pixels(
    *,
    n_total_raw: int = 0,
    n_qa_rejected: int = 0,
    aod_var: str = "Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate",
    precision_var: str = (
        "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land/"
        "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean"
    ),
) -> VIIRSAODPixels:
    e0 = np.zeros((0,), dtype=np.float64)
    return VIIRSAODPixels(
        y=e0,
        precision=e0,
        qa_flag=np.zeros((0,), dtype=np.int32),
        lat=e0,
        lon=e0,
        lat_corners=np.zeros((0, 4), dtype=np.float64),
        lon_corners=np.zeros((0, 4), dtype=np.float64),
        time_utc=e0,
        n_total_raw=n_total_raw,
        n_qa_rejected=n_qa_rejected,
        aod_var=aod_var,
        precision_var=precision_var,
    )


def read_viirs_aod_file(
    path: str | Path,
    *,
    qa_min: float = 0.5,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> VIIRSAODPixels:
    """Read and QA-filter one NASA VIIRS Deep Blue L2 (``AERDB_L2_VIIRS_*``) NetCDF-4 file.

    QA threshold mapping (``qa_min`` in ``[0, 1]``):
      - ``0.34 <= qa_min <= 0.75`` (default ``0.5``): uses the recommended
        ``Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate`` (Land QA >= 2,
        Ocean QA == 3).
      - ``qa_min > 0.75`` (e.g. ``1.0``): restricts ``Best_Estimate`` strictly
        to highest quality ``(QA_Land == 3) | (QA_Ocean == 3)``.
      - ``qa_min < 0.34``: reads unfiltered ``Aerosol_Optical_Thickness_550_Land_Ocean``
        with ``(QA_Land >= 1) | (QA_Ocean >= 1)``.
    """
    try:
        import netCDF4
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to read VIIRS L2 AOD NetCDF files (install `cmaq-jax[dev]`)."
        ) from exc

    qa_thr = float(qa_min)
    with netCDF4.Dataset(str(Path(path)), mode="r") as ds:
        lat_2d = _filled_f64(ds.variables["Latitude"])
        lon_2d = _filled_f64(ds.variables["Longitude"])
        sst_2d = _filled_f64(ds.variables["Scan_Start_Time"])
        time_2d = tai93_to_utc_epoch(sst_2d)

        if qa_thr < 0.34 and "Aerosol_Optical_Thickness_550_Land_Ocean" in ds.variables:
            aod_var = "Aerosol_Optical_Thickness_550_Land_Ocean"
        else:
            aod_var = "Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate"
        aod_2d = _filled_f64(ds.variables[aod_var])

        qa_l = (
            _filled_i32(ds.variables["Aerosol_Optical_Thickness_QA_Flag_Land"], fill_val=0)
            if "Aerosol_Optical_Thickness_QA_Flag_Land" in ds.variables
            else np.full(aod_2d.shape, 3, dtype=np.int32)
        )
        qa_o = (
            _filled_i32(ds.variables["Aerosol_Optical_Thickness_QA_Flag_Ocean"], fill_val=0)
            if "Aerosol_Optical_Thickness_QA_Flag_Ocean" in ds.variables
            else np.full(aod_2d.shape, 3, dtype=np.int32)
        )

        has_ul = "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land" in ds.variables
        has_uo = "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean" in ds.variables
        if has_ul or has_uo:
            ul = (
                _filled_f64(ds.variables["Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land"])
                if has_ul
                else np.full(aod_2d.shape, np.nan, dtype=np.float64)
            )
            uo = (
                _filled_f64(ds.variables["Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean"])
                if has_uo
                else np.full(aod_2d.shape, np.nan, dtype=np.float64)
            )
            prec_2d = np.where(
                np.isfinite(ul) & (ul > 0.0),
                ul,
                np.where(np.isfinite(uo) & (uo > 0.0), uo, np.nan),
            )
            precision_var = (
                "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land/"
                "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean"
            )
        else:
            # Prognostic Deep Blue fallback when uncertainty variables are omitted
            prec_2d = 0.05 + 0.15 * np.maximum(aod_2d, 0.0)
            precision_var = "prognostic_0.05+0.15*aod"

    lat_c_3d, lon_c_3d = swath_centers_to_corners(lat_2d, lon_2d)

    y_f = aod_2d.ravel()
    prec_f = prec_2d.ravel()
    qa_l_f = qa_l.ravel()
    qa_o_f = qa_o.ravel()
    qa_eff = np.maximum(qa_l_f, qa_o_f).astype(np.int32)
    lat_f = lat_2d.ravel()
    lon_f = lon_2d.ravel()
    lat_c_f = lat_c_3d.reshape((-1, 4))
    lon_c_f = lon_c_3d.reshape((-1, 4))
    time_f = time_2d.ravel()

    in_roi = np.isfinite(lat_f) & np.isfinite(lon_f) & np.isfinite(time_f)
    if lat_bounds is not None:
        in_roi &= (lat_f >= float(lat_bounds[0])) & (lat_f <= float(lat_bounds[1]))
    if lon_bounds is not None:
        in_roi &= (lon_f >= float(lon_bounds[0])) & (lon_f <= float(lon_bounds[1]))
    if t_min_utc is not None:
        in_roi &= time_f >= float(t_min_utc)
    if t_max_utc is not None:
        in_roi &= time_f < float(t_max_utc)

    n_roi = int(np.sum(in_roi))
    if n_roi == 0:
        return _empty_viirs_aod_pixels(
            n_total_raw=0,
            n_qa_rejected=0,
            aod_var=aod_var,
            precision_var=precision_var,
        )

    if qa_thr > 0.75:
        qa_pass = (qa_l_f == 3) | (qa_o_f == 3)
    elif qa_thr >= 0.34:
        qa_pass = (qa_l_f >= 2) | (qa_o_f == 3)
    else:
        qa_pass = (qa_l_f >= 1) | (qa_o_f >= 1)

    good = (
        in_roi
        & qa_pass
        & np.isfinite(y_f)
        & (y_f >= -0.05)
        & np.isfinite(prec_f)
        & (prec_f > 0.0)
        & np.all(np.isfinite(lat_c_f) & np.isfinite(lon_c_f), axis=-1)
    )
    n_acc = int(np.sum(good))
    n_rej = n_roi - n_acc

    return VIIRSAODPixels(
        y=y_f[good],
        precision=prec_f[good],
        qa_flag=qa_eff[good],
        lat=lat_f[good],
        lon=lon_f[good],
        lat_corners=lat_c_f[good],
        lon_corners=lon_c_f[good],
        time_utc=time_f[good],
        n_total_raw=n_roi,
        n_qa_rejected=n_rej,
        aod_var=aod_var,
        precision_var=precision_var,
    )


def read_viirs_aod_directory(
    input_dir: str | Path,
    *,
    qa_min: float = 0.5,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> VIIRSAODPixels:
    """Read and concatenate all NASA VIIRS Deep Blue L2 ``.nc`` files in ``input_dir``."""
    base = Path(input_dir).expanduser()
    if base.is_file():
        files = [base]
    elif base.is_dir():
        files = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in (".nc", ".nc4"))
    else:
        raise FileNotFoundError(f"VIIRS AOD input_dir not found: {base}")

    chunks: list[VIIRSAODPixels] = []
    tot_raw = 0
    tot_rej = 0
    aod_vars: list[str] = []
    prec_vars: list[str] = []
    for fp in files:
        pix = read_viirs_aod_file(
            fp,
            qa_min=qa_min,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            t_min_utc=t_min_utc,
            t_max_utc=t_max_utc,
        )
        tot_raw += pix.n_total_raw
        tot_rej += pix.n_qa_rejected
        if pix.aod_var not in aod_vars:
            aod_vars.append(pix.aod_var)
        if pix.precision_var not in prec_vars:
            prec_vars.append(pix.precision_var)
        if pix.y.size > 0:
            chunks.append(pix)

    aod_label = ", ".join(aod_vars) if aod_vars else "Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate"
    prec_label = (
        ", ".join(prec_vars)
        if prec_vars
        else "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land/Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean"
    )
    if not chunks:
        return _empty_viirs_aod_pixels(
            n_total_raw=tot_raw,
            n_qa_rejected=tot_rej,
            aod_var=aod_label,
            precision_var=prec_label,
        )

    return VIIRSAODPixels(
        y=np.concatenate([c.y for c in chunks]),
        precision=np.concatenate([c.precision for c in chunks]),
        qa_flag=np.concatenate([c.qa_flag for c in chunks]),
        lat=np.concatenate([c.lat for c in chunks]),
        lon=np.concatenate([c.lon for c in chunks]),
        lat_corners=np.concatenate([c.lat_corners for c in chunks], axis=0),
        lon_corners=np.concatenate([c.lon_corners for c in chunks], axis=0),
        time_utc=np.concatenate([c.time_utc for c in chunks]),
        n_total_raw=tot_raw,
        n_qa_rejected=tot_rej,
        aod_var=aod_label,
        precision_var=prec_label,
    )


def build_aod_hour_operator(
    pixels: VIIRSAODPixels,
    *,
    proj: LCCProjection,
    footprint: str = "subsample",
    subsample_n: int = 5,
    boundary_cells: int = 3,
    superobs: bool = True,
    rel_repr: float = 0.1,
    abs_floor: float | None = None,
    weight: float = 1.0,
    product_name: str = "aod",
) -> dict[str, Any]:
    """Assemble unpadded sparse COO 2D footprint operator for one hour of VIIRS 550 nm AOD.

    Each nonzero weight for pixel ``p`` and 2D cell ``(j, i)`` is ``w = frac_cell``
    at ``flat_idx = j * nx + i``, mapping ``HourlyStepOutput.aod_550`` ``(ny, nx)``
    to observation space ``[1]``.
    """
    nx = int(proj.nx)

    def _empty() -> dict[str, Any]:
        e_f = np.zeros((0,), dtype=np.float64)
        e_i = np.zeros((0,), dtype=np.int32)
        return {
            "y": e_f,
            "sigma": e_f,
            "row": e_i,
            "flat_idx": e_i,
            "w": e_f,
            "offset": e_f,
            "lat": e_f,
            "lon": e_f,
            "time_utc": e_f,
            "cell_j": e_i,
            "cell_i": e_i,
            "n_pixels": e_i,
            "site_id": np.zeros((0,), dtype=str),
            "product": product_name,
            "species_index": -1,
            "field_source": "aod_550",
            "operator_kind": "aod",
            "weight": float(weight),
            "units": "1",
            "is_surface": False,
        }

    if pixels.y.size == 0:
        return _empty()

    fw = compute_footprint_weights(
        proj,
        pixels.lat,
        pixels.lon,
        pixels.lat_corners,
        pixels.lon_corners,
        footprint=footprint,
        subsample_n=subsample_n,
        boundary_cells=boundary_cells,
    )
    acc = fw.obs_indices
    n_acc = int(acc.size)
    if n_acc == 0:
        return _empty()

    y_acc = pixels.y[acc]
    prec_acc = pixels.precision[acc]
    lat_acc = pixels.lat[acc]
    lon_acc = pixels.lon[acc]
    t_acc = pixels.time_utc[acc]

    coo_row = fw.row.astype(np.int32)
    coo_fi = (fw.j_idx.astype(np.int32) * nx + fw.i_idx.astype(np.int32)).astype(np.int32)
    coo_w = fw.frac.astype(np.float64)

    floor = (
        float(DEFAULT_SATELLITE_ABS_FLOOR["aod"])
        if abs_floor is None
        else float(abs_floor)
    )
    if superobs:
        so = superob_linear_rows(
            cell_j=fw.center_j,
            cell_i=fw.center_i,
            y=y_acc,
            precision=prec_acc,
            row=coo_row,
            flat_idx=coo_fi,
            w=coo_w,
            offset=np.zeros_like(y_acc),
            lat=lat_acc,
            lon=lon_acc,
            time_utc=t_acc,
            rel_repr=rel_repr,
            abs_floor=floor,
        )
        n_out = int(so["y"].size)
        return {
            "y": so["y"],
            "sigma": so["sigma"],
            "row": so["row"],
            "flat_idx": so["flat_idx"],
            "w": so["w"],
            "offset": so["offset"],
            "lat": so["lat"],
            "lon": so["lon"],
            "time_utc": so["time_utc"],
            "cell_j": so["cell_j"],
            "cell_i": so["cell_i"],
            "n_pixels": so["n_pixels"],
            "site_id": np.asarray([""] * n_out, dtype=str),
            "product": product_name,
            "species_index": -1,
            "field_source": "aod_550",
            "operator_kind": "aod",
            "weight": float(weight),
            "units": "1",
            "is_surface": False,
        }

    sigma_pix = compute_satellite_sigma(y_acc, prec_acc, rel_repr=rel_repr, abs_floor=floor)
    return {
        "y": y_acc,
        "sigma": sigma_pix,
        "row": coo_row,
        "flat_idx": coo_fi,
        "w": coo_w,
        "offset": np.zeros_like(y_acc),
        "lat": lat_acc,
        "lon": lon_acc,
        "time_utc": t_acc,
        "cell_j": fw.center_j.astype(np.int32),
        "cell_i": fw.center_i.astype(np.int32),
        "n_pixels": np.ones((n_acc,), dtype=np.int32),
        "site_id": np.asarray([""] * n_acc, dtype=str),
        "product": product_name,
        "species_index": -1,
        "field_source": "aod_550",
        "operator_kind": "aod",
        "weight": float(weight),
        "units": "1",
        "is_surface": False,
    }
