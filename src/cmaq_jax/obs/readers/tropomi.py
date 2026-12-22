"""Sentinel-5P TROPOMI Level-2 NO2 reader and linear column operator builder.

Reference manual
----------------
Sentinel-5 precursor / TROPOMI Level 2 Product User Manual Nitrogen Dioxide
(``S5P-KNMI-L2-0021-MA``, KNMI, Section 8.6 "Using the averaging kernel" /
Appendix "Comparing TROPOMI NO2 with a model").

Model-comparison equation (quoted from PUM):
    Given the total-column averaging kernel ``A_l`` on TM5 hybrid layers
    ``l = 0, ..., n_layer - 1`` (surface to TOA), total air-mass factor ``M``,
    tropospheric air-mass factor ``M_trop``, and 0-based inclusive tropopause
    layer index ``l_tp = tm5_tropopause_layer_index``:

    .. math::

        A_{\\text{trop}, l} =
        \\begin{cases}
            A_l \\cdot \\dfrac{M}{M_{\\text{trop}}}, & 0 \\le l \\le l_{\\text{tp}} \\\\
            0, & l > l_{\\text{tp}}
        \\end{cases}

    .. math::

        p_{\\text{lower}, l} = a_{l, 0} + b_{l, 0} \\, p_s, \\qquad
        p_{\\text{upper}, l} = a_{l, 1} + b_{l, 1} \\, p_s

    .. math::

        N_{v,\\text{trop}}^{\\text{model}} =
            \\sum_{l=0}^{l_{\\text{tp}}} A_{\\text{trop}, l} \\, (P c)_l
        \\quad [\\text{mol m}^{-2}]

    where ``c_k = x_k[ppmV] * 1e-6 * m_k / M_air`` is the model NO2 partial
    column in layer ``k`` and ``P`` is the mass-conserving pressure-overlap
    matrix from model layers to TM5 hybrid layers.

NetCDF variables read (S5P L2 NO2 v1.x/v2.x)
--------------------------------------------
- ``PRODUCT/nitrogendioxide_tropospheric_column`` ``(time, scanline, ground_pixel)`` ``[mol m^-2]``
- ``PRODUCT/nitrogendioxide_tropospheric_column_precision_kernel`` (or
  ``PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/nitrogendioxide_tropospheric_column_precision_kernel``)
  ``(time, scanline, ground_pixel)`` ``[mol m^-2]`` (preferred for ``sigma`` when present;
  falls back to ``PRODUCT/nitrogendioxide_tropospheric_column_precision``)
- ``PRODUCT/nitrogendioxide_tropospheric_column_precision`` ``(time, scanline, ground_pixel)`` ``[mol m^-2]``
- ``PRODUCT/averaging_kernel`` ``(time, scanline, ground_pixel, layer)`` ``[1]``
- ``PRODUCT/air_mass_factor_troposphere`` ``(time, scanline, ground_pixel)`` ``[1]``
- ``PRODUCT/air_mass_factor_total`` ``(time, scanline, ground_pixel)`` ``[1]``
- ``PRODUCT/tm5_tropopause_layer_index`` ``(time, scanline, ground_pixel)`` ``[0-based inclusive int]``
- ``PRODUCT/tm5_constant_a`` ``([time,] layer, vertices=2)`` ``[Pa]``
- ``PRODUCT/tm5_constant_b`` ``([time,] layer, vertices=2)`` ``[1]``
- ``PRODUCT/qa_value`` ``(time, scanline, ground_pixel)`` ``[0..1]``
- ``PRODUCT/latitude``, ``PRODUCT/longitude`` ``(time, scanline, ground_pixel)`` ``[deg]``
- ``PRODUCT/time`` ``(time,)`` + ``PRODUCT/delta_time`` ``(time, scanline[, ground_pixel])`` ``[ms]``
  (with fallback to ``PRODUCT/time_utc`` ISO-8601 strings)
- ``PRODUCT/SUPPORT_DATA/GEOLOCATIONS/latitude_bounds``, ``longitude_bounds``
  ``(time, scanline, ground_pixel, corner=4)`` ``[deg]``
- ``PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure``
  ``(time, scanline, ground_pixel)`` ``[Pa]``
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..cost import DEFAULT_SATELLITE_ABS_FLOOR, compute_satellite_sigma
from ..grid_map import LCCProjection, compute_footprint_weights, superob_linear_rows
from ..vertical import (
    GRAV,
    M_AIR_KG_MOL,
    build_pressure_overlap_matrix,
    tm5_midpoint_to_edges,
    tm5_pressure_edges,
)


@dataclass(frozen=True)
class TROPOMINO2Pixels:
    """Filtered TROPOMI L2 NO2 pixels ready for operator assembly."""

    y: np.ndarray                 # (n,) [mol m^-2]
    precision: np.ndarray         # (n,) [mol m^-2]
    ak_total: np.ndarray          # (n, n_layer) [1]
    amf_trop: np.ndarray          # (n,) [1]
    amf_total: np.ndarray         # (n,) [1]
    tropopause_idx: np.ndarray    # (n,) int32 0-based inclusive
    tm5_a: np.ndarray             # (n_layer, 2) [Pa]
    tm5_b: np.ndarray             # (n_layer, 2) [1]
    surface_pressure: np.ndarray  # (n,) [Pa]
    qa_value: np.ndarray          # (n,) [0..1]
    lat: np.ndarray               # (n,) [deg N]
    lon: np.ndarray               # (n,) [deg E]
    lat_corners: np.ndarray       # (n, 4) [deg N]
    lon_corners: np.ndarray       # (n, 4) [deg E]
    time_utc: np.ndarray          # (n,) Unix epoch [s] UTC
    n_total_raw: int = 0
    n_qa_rejected: int = 0
    precision_var: str = "PRODUCT/nitrogendioxide_tropospheric_column_precision"


def compute_tropomi_no2_ak_trop(
    ak_total: np.ndarray,
    amf_total: np.ndarray | float,
    amf_trop: np.ndarray | float,
    tropopause_idx: np.ndarray | int,
) -> np.ndarray:
    """Compute tropospheric averaging kernel ``A_trop`` per S5P NO2 PUM §8.6.

    ``A_trop[l] = ak_total[l] * (amf_total / amf_trop)`` for ``0 <= l <= tropopause_idx``
    (0-based inclusive), and ``0`` for ``l > tropopause_idx``.

    Supports both single-pixel 1D ``(n_layer,)`` and batched ``(..., n_layer)`` inputs.
    """
    ak = np.asarray(ak_total, dtype=np.float64)
    ratio = np.asarray(amf_total, dtype=np.float64) / np.asarray(amf_trop, dtype=np.float64)
    l_tp = np.asarray(tropopause_idx, dtype=np.int32)
    n_layer = int(ak.shape[-1])
    layer_idx = np.arange(n_layer, dtype=np.int32)

    if ak.ndim == 1:
        trop_mask = layer_idx <= l_tp
        return np.where(trop_mask, ak * ratio, 0.0)
    trop_mask = layer_idx[None, :] <= l_tp[..., None]
    return np.where(trop_mask, ak * ratio[..., None], 0.0)


def _filled_f64(var) -> np.ndarray:
    """Read a netCDF4 variable into a float64 NumPy array with masked/fill entries as NaN."""
    arr = var[:]
    if np.ma.isMaskedArray(arr):
        return np.asarray(np.ma.filled(arr.astype(np.float64), np.nan), dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)


def _filled_i32(var, fill_val: int = -1) -> np.ndarray:
    arr = var[:]
    if np.ma.isMaskedArray(arr):
        return np.asarray(np.ma.filled(arr, fill_val), dtype=np.int32)
    return np.asarray(arr, dtype=np.int32)


def _parse_cf_ref_epoch(units_str: str) -> tuple[float, float]:
    """Parse CF time units like ``'seconds since 2010-01-01 00:00:00'`` -> ``(scale_s, ref_epoch)``."""
    s = str(units_str).strip()
    m = re.match(
        r"^(seconds?|milliseconds?|ms|minutes?|hours?|days?)\s+since\s+(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m is None:
        raise ValueError(f"Unsupported CF time units string: {units_str!r}.")
    unit_tok = m.group(1).lower()
    if unit_tok.startswith("sec"):
        scale = 1.0
    elif unit_tok.startswith("milli") or unit_tok == "ms":
        scale = 1.0e-3
    elif unit_tok.startswith("min"):
        scale = 60.0
    elif unit_tok.startswith("hour"):
        scale = 3600.0
    elif unit_tok.startswith("day"):
        scale = 86400.0
    else:
        raise ValueError(f"Unsupported CF time unit {unit_tok!r} in {units_str!r}.")

    ref_str = m.group(2).strip().replace("T", " ").rstrip("Z")
    # Strip trailing timezone offset like "+00:00" if present
    ref_str = re.sub(r"\s*[+-]\d{2}:?\d{2}$", "", ref_str).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(ref_str, fmt).replace(tzinfo=timezone.utc)
            return scale, float(dt.timestamp())
        except ValueError:
            continue
    raise ValueError(f"Unable to parse reference timestamp {ref_str!r} in {units_str!r}.")


def _extract_tropomi_pixel_times(prod_grp, n_scan: int, n_pix: int) -> np.ndarray:
    """Extract per-pixel UTC Unix epoch seconds ``(n_scan, n_pix)`` from ``PRODUCT`` group."""
    if "time" in prod_grp.variables and "delta_time" in prod_grp.variables:
        t_var = prod_grp.variables["time"]
        dt_var = prod_grp.variables["delta_time"]
        t_units = getattr(t_var, "units", "seconds since 2010-01-01 00:00:00")
        t_scale, t_ref = _parse_cf_ref_epoch(t_units)
        t0_val = float(np.asarray(t_var[:], dtype=np.float64).ravel()[0]) * t_scale + t_ref

        dt_units = str(getattr(dt_var, "units", "milliseconds")).strip().lower()
        if "milli" in dt_units or dt_units.startswith("ms"):
            dt_scale = 1.0e-3
        elif dt_units.startswith("sec"):
            dt_scale = 1.0
        else:
            dt_scale = 1.0e-3

        dt_raw = _filled_f64(dt_var)
        if dt_raw.ndim == 3 and dt_raw.shape[0] == 1:
            dt_raw = dt_raw[0]
        elif dt_raw.ndim == 2 and dt_raw.shape[0] == 1 and dt_raw.shape[1] == n_scan:
            dt_raw = dt_raw[0]

        if dt_raw.ndim == 1 and dt_raw.shape[0] == n_scan:
            t_scan = t0_val + dt_raw * dt_scale
            return np.broadcast_to(t_scan[:, None], (n_scan, n_pix)).copy()
        if dt_raw.shape == (n_scan, n_pix):
            return t0_val + dt_raw * dt_scale
        raise ValueError(
            f"Unexpected TROPOMI delta_time shape {dt_raw.shape} for (n_scan={n_scan}, n_pix={n_pix})."
        )

    if "time_utc" in prod_grp.variables:
        raw_strs = np.asarray(prod_grp.variables["time_utc"][:]).ravel()
        t_scan = np.full((n_scan,), np.nan, dtype=np.float64)
        for s_idx in range(min(n_scan, raw_strs.size)):
            item = raw_strs[s_idx]
            s = item.decode("utf-8") if isinstance(item, bytes) else str(item)
            s = s.strip()
            if not s:
                continue
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            t_scan[s_idx] = float(dt.timestamp())
        return np.broadcast_to(t_scan[:, None], (n_scan, n_pix)).copy()

    raise KeyError("TROPOMI PRODUCT group lacks both (time, delta_time) and time_utc.")


def _squeeze_time0(arr: np.ndarray, expected_ndim: int, name: str) -> np.ndarray:
    """Squeeze leading length-1 ``time`` dimension when present."""
    if arr.ndim == expected_ndim + 1 and arr.shape[0] == 1:
        return arr[0]
    if arr.ndim == expected_ndim:
        return arr
    raise ValueError(
        f"TROPOMI variable {name!r} expected ndim={expected_ndim} (or +1 with time=1), "
        f"got shape {arr.shape}."
    )


def read_tropomi_no2_file(
    path: str | Path,
    *,
    qa_min: float = 0.75,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> TROPOMINO2Pixels:
    """Read and QA-filter one S5P TROPOMI L2 NO2 NetCDF-4 file.

    Requires ``netCDF4`` (available in ``dev`` optional dependencies).
    """
    try:
        import netCDF4
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to read TROPOMI L2 NetCDF files (install `cmaq-jax[dev]`)."
        ) from exc

    with netCDF4.Dataset(str(Path(path)), mode="r") as ds:
        prod = ds.groups["PRODUCT"]
        support = prod.groups["SUPPORT_DATA"]
        geo = support.groups["GEOLOCATIONS"]
        inp = support.groups["INPUT_DATA"]

        y_2d = _squeeze_time0(_filled_f64(prod.variables["nitrogendioxide_tropospheric_column"]), 2, "no2")
        detailed = support.groups.get("DETAILED_RESULTS") if hasattr(support, "groups") else None
        if "nitrogendioxide_tropospheric_column_precision_kernel" in prod.variables:
            prec_2d = _squeeze_time0(
                _filled_f64(prod.variables["nitrogendioxide_tropospheric_column_precision_kernel"]),
                2,
                "no2_precision_kernel",
            )
            precision_var = "PRODUCT/nitrogendioxide_tropospheric_column_precision_kernel"
        elif (
            detailed is not None
            and "nitrogendioxide_tropospheric_column_precision_kernel" in detailed.variables
        ):
            prec_2d = _squeeze_time0(
                _filled_f64(detailed.variables["nitrogendioxide_tropospheric_column_precision_kernel"]),
                2,
                "no2_precision_kernel",
            )
            precision_var = (
                "PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/"
                "nitrogendioxide_tropospheric_column_precision_kernel"
            )
        else:
            prec_2d = _squeeze_time0(
                _filled_f64(prod.variables["nitrogendioxide_tropospheric_column_precision"]),
                2,
                "no2_precision",
            )
            precision_var = "PRODUCT/nitrogendioxide_tropospheric_column_precision"
        ak_3d = _squeeze_time0(_filled_f64(prod.variables["averaging_kernel"]), 3, "averaging_kernel")
        amf_trop_2d = _squeeze_time0(
            _filled_f64(prod.variables["air_mass_factor_troposphere"]), 2, "amf_trop"
        )
        amf_tot_2d = _squeeze_time0(
            _filled_f64(prod.variables["air_mass_factor_total"]), 2, "amf_total"
        )
        tp_2d = _squeeze_time0(
            _filled_i32(prod.variables["tm5_tropopause_layer_index"]), 2, "tm5_tropopause_layer_index"
        )
        tm5_a = _squeeze_time0(_filled_f64(prod.variables["tm5_constant_a"]), 2, "tm5_constant_a")
        tm5_b = _squeeze_time0(_filled_f64(prod.variables["tm5_constant_b"]), 2, "tm5_constant_b")
        qa_2d = _squeeze_time0(_filled_f64(prod.variables["qa_value"]), 2, "qa_value")
        lat_2d = _squeeze_time0(_filled_f64(prod.variables["latitude"]), 2, "latitude")
        lon_2d = _squeeze_time0(_filled_f64(prod.variables["longitude"]), 2, "longitude")
        lat_c_3d = _squeeze_time0(_filled_f64(geo.variables["latitude_bounds"]), 3, "latitude_bounds")
        lon_c_3d = _squeeze_time0(_filled_f64(geo.variables["longitude_bounds"]), 3, "longitude_bounds")
        psfc_2d = _squeeze_time0(_filled_f64(inp.variables["surface_pressure"]), 2, "surface_pressure")

        n_scan, n_pix = y_2d.shape
        n_layer = int(ak_3d.shape[2])
        time_2d = _extract_tropomi_pixel_times(prod, n_scan, n_pix)

    # Flatten (scanline, ground_pixel) -> (N,)
    y_f = y_2d.ravel()
    prec_f = prec_2d.ravel()
    ak_f = ak_3d.reshape((-1, n_layer))
    amf_tr_f = amf_trop_2d.ravel()
    amf_to_f = amf_tot_2d.ravel()
    tp_f = tp_2d.ravel()
    qa_f = qa_2d.ravel()
    lat_f = lat_2d.ravel()
    lon_f = lon_2d.ravel()
    lat_c_f = lat_c_3d.reshape((-1, 4))
    lon_c_f = lon_c_3d.reshape((-1, 4))
    psfc_f = psfc_2d.ravel()
    time_f = time_2d.ravel()

    # Optional spatial/temporal pre-filter (before counting QA rejection fraction)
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
        return _empty_tropomi_pixels(
            tm5_a,
            tm5_b,
            n_total_raw=0,
            n_qa_rejected=0,
            precision_var=precision_var,
        )

    # Check finite AK across tropospheric layers 0..tp_f
    layer_idx = np.arange(n_layer, dtype=np.int32)[None, :]
    tp_valid = (tp_f >= 0) & (tp_f < n_layer)
    ak_trop_finite = np.all(np.where(layer_idx <= np.maximum(tp_f, 0)[:, None], np.isfinite(ak_f), True), axis=-1)

    good = (
        in_roi
        & np.isfinite(qa_f)
        & (qa_f >= float(qa_min))
        & np.isfinite(y_f)
        & np.isfinite(prec_f)
        & (prec_f > 0.0)
        & np.isfinite(amf_tr_f)
        & (amf_tr_f > 0.0)
        & np.isfinite(amf_to_f)
        & (amf_to_f > 0.0)
        & tp_valid
        & ak_trop_finite
        & np.isfinite(psfc_f)
        & (psfc_f > 0.0)
        & np.all(np.isfinite(lat_c_f) & np.isfinite(lon_c_f), axis=-1)
    )
    n_acc = int(np.sum(good))
    n_rej = n_roi - n_acc

    return TROPOMINO2Pixels(
        y=y_f[good],
        precision=prec_f[good],
        ak_total=ak_f[good],
        amf_trop=amf_tr_f[good],
        amf_total=amf_to_f[good],
        tropopause_idx=tp_f[good].astype(np.int32),
        tm5_a=tm5_a,
        tm5_b=tm5_b,
        surface_pressure=psfc_f[good],
        qa_value=qa_f[good],
        lat=lat_f[good],
        lon=lon_f[good],
        lat_corners=lat_c_f[good],
        lon_corners=lon_c_f[good],
        time_utc=time_f[good],
        n_total_raw=n_roi,
        n_qa_rejected=n_rej,
        precision_var=precision_var,
    )


def _empty_tropomi_pixels(
    tm5_a: np.ndarray,
    tm5_b: np.ndarray,
    *,
    n_total_raw: int = 0,
    n_qa_rejected: int = 0,
    precision_var: str = "PRODUCT/nitrogendioxide_tropospheric_column_precision",
) -> TROPOMINO2Pixels:
    n_layer = int(tm5_a.shape[0])
    e0 = np.zeros((0,), dtype=np.float64)
    return TROPOMINO2Pixels(
        y=e0,
        precision=e0,
        ak_total=np.zeros((0, n_layer), dtype=np.float64),
        amf_trop=e0,
        amf_total=e0,
        tropopause_idx=np.zeros((0,), dtype=np.int32),
        tm5_a=tm5_a,
        tm5_b=tm5_b,
        surface_pressure=e0,
        qa_value=e0,
        lat=e0,
        lon=e0,
        lat_corners=np.zeros((0, 4), dtype=np.float64),
        lon_corners=np.zeros((0, 4), dtype=np.float64),
        time_utc=e0,
        n_total_raw=n_total_raw,
        n_qa_rejected=n_qa_rejected,
        precision_var=precision_var,
    )


def read_tropomi_no2_directory(
    input_dir: str | Path,
    *,
    qa_min: float = 0.75,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> TROPOMINO2Pixels:
    """Read and concatenate all S5P TROPOMI L2 NO2 ``.nc`` files in ``input_dir``."""
    base = Path(input_dir).expanduser()
    if base.is_file():
        files = [base]
    elif base.is_dir():
        files = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in (".nc", ".nc4"))
    else:
        raise FileNotFoundError(f"TROPOMI NO2 input_dir not found: {base}")

    chunks: list[TROPOMINO2Pixels] = []
    tot_raw = 0
    tot_rej = 0
    ref_a: np.ndarray | None = None
    ref_b: np.ndarray | None = None
    prec_vars_seen: list[str] = []
    for fp in files:
        pix = read_tropomi_no2_file(
            fp,
            qa_min=qa_min,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            t_min_utc=t_min_utc,
            t_max_utc=t_max_utc,
        )
        tot_raw += pix.n_total_raw
        tot_rej += pix.n_qa_rejected
        if pix.precision_var not in prec_vars_seen:
            prec_vars_seen.append(pix.precision_var)
        if ref_a is None:
            ref_a, ref_b = pix.tm5_a, pix.tm5_b
        elif not (np.allclose(ref_a, pix.tm5_a) and np.allclose(ref_b, pix.tm5_b)):
            raise ValueError(
                f"TROPOMI file {fp} has different TM5 hybrid coefficients than previous files."
            )
        if pix.y.size > 0:
            chunks.append(pix)

    prec_var_label = (
        ", ".join(prec_vars_seen)
        if prec_vars_seen
        else "PRODUCT/nitrogendioxide_tropospheric_column_precision"
    )
    if not chunks:
        if ref_a is None or ref_b is None:
            ref_a = np.zeros((0, 2), dtype=np.float64)
            ref_b = np.zeros((0, 2), dtype=np.float64)
        return _empty_tropomi_pixels(
            ref_a,
            ref_b,
            n_total_raw=tot_raw,
            n_qa_rejected=tot_rej,
            precision_var=prec_var_label,
        )

    return TROPOMINO2Pixels(
        y=np.concatenate([c.y for c in chunks]),
        precision=np.concatenate([c.precision for c in chunks]),
        ak_total=np.concatenate([c.ak_total for c in chunks], axis=0),
        amf_trop=np.concatenate([c.amf_trop for c in chunks]),
        amf_total=np.concatenate([c.amf_total for c in chunks]),
        tropopause_idx=np.concatenate([c.tropopause_idx for c in chunks]),
        tm5_a=ref_a,  # type: ignore[arg-type]
        tm5_b=ref_b,  # type: ignore[arg-type]
        surface_pressure=np.concatenate([c.surface_pressure for c in chunks]),
        qa_value=np.concatenate([c.qa_value for c in chunks]),
        lat=np.concatenate([c.lat for c in chunks]),
        lon=np.concatenate([c.lon for c in chunks]),
        lat_corners=np.concatenate([c.lat_corners for c in chunks], axis=0),
        lon_corners=np.concatenate([c.lon_corners for c in chunks], axis=0),
        time_utc=np.concatenate([c.time_utc for c in chunks]),
        n_total_raw=tot_raw,
        n_qa_rejected=tot_rej,
        precision_var=prec_var_label,
    )


def build_tropomi_no2_hour_operator(
    pixels: TROPOMINO2Pixels,
    *,
    proj: LCCProjection,
    air_mass_3d: np.ndarray,
    p_edges_3d: np.ndarray,
    no2_species_idx: int,
    footprint: str = "subsample",
    subsample_n: int = 5,
    boundary_cells: int = 3,
    superobs: bool = True,
    surface_handling: str = "stretch",
    rel_repr: float = 0.1,
    abs_floor: float | None = None,
    weight: float = 1.0,
    product_name: str = "tropomi_no2",
) -> dict[str, Any]:
    """Assemble unpadded sparse COO linear operator for one hour of TROPOMI NO2 pixels.

    Each nonzero weight for pixel ``p`` and model cell ``(k, j, i)`` is:
    ``w = (sum_r A_trop[p, r] * P[r, k]) * frac_cell * air_mass[k, j, i] * 1e-6 / M_air``
    so ``sum w * aconc_NO2[k, j, i]`` gives the model tropospheric column ``[mol m^-2]``.
    """
    m_3d = np.asarray(air_mass_3d, dtype=np.float64)
    pe_3d = np.asarray(p_edges_3d, dtype=np.float64)
    nz, ny, nx = m_3d.shape
    if pe_3d.shape != (nz + 1, ny, nx):
        raise ValueError(f"p_edges_3d shape {pe_3d.shape} != {(nz + 1, ny, nx)}.")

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
            "species_index": int(no2_species_idx),
            "field_source": "aconc",
            "operator_kind": "linear",
            "weight": float(weight),
            "units": "mol m^-2",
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
    ak_trop_acc = compute_tropomi_no2_ak_trop(
        pixels.ak_total[acc],
        pixels.amf_total[acc],
        pixels.amf_trop[acc],
        pixels.tropopause_idx[acc],
    )
    psfc_acc = pixels.surface_pressure[acc]
    lat_acc = pixels.lat[acc]
    lon_acc = pixels.lon[acc]
    t_acc = pixels.time_utc[acc]

    # Build sparse COO entries across (pixel -> overlapping cell -> vertical layer)
    # Group footprint entries by accepted pixel row (already sorted by row)
    row_blocks: list[np.ndarray] = []
    fi_blocks: list[np.ndarray] = []
    w_blocks: list[np.ndarray] = []

    k_offsets = np.arange(nz, dtype=np.int32) * (ny * nx)
    conv_col = 1.0e-6 / M_AIR_KG_MOL

    # Pre-index footprint COO slices per pixel
    counts_per_row = np.bincount(fw.row, minlength=n_acc)
    starts = np.zeros((n_acc + 1,), dtype=np.int64)
    np.cumsum(counts_per_row, out=starts[1:])

    for p in range(n_acc):
        s0, s1 = int(starts[p]), int(starts[p + 1])
        if s0 == s1:
            continue
        ret_p_bot, ret_p_top = tm5_pressure_edges(pixels.tm5_a, pixels.tm5_b, float(psfc_acc[p]))
        ak_p = ak_trop_acc[p]  # (n_layer,)

        for idx in range(s0, s1):
            jj = int(fw.j_idx[idx])
            ii = int(fw.i_idx[idx])
            frac = float(fw.frac[idx])
            P = build_pressure_overlap_matrix(
                pe_3d[:, jj, ii],
                ret_p_bot,
                ret_p_top,
                surface_handling=surface_handling,
            )  # (n_layer, nz)
            ak_on_mod = ak_p @ P  # (nz,)
            w_col = ak_on_mod * frac * m_3d[:, jj, ii] * conv_col
            nz_k = np.nonzero(w_col != 0.0)[0]
            if nz_k.size == 0:
                continue
            fi_col = k_offsets[nz_k] + (jj * nx + ii)
            row_blocks.append(np.full((nz_k.size,), p, dtype=np.int32))
            fi_blocks.append(fi_col.astype(np.int32))
            w_blocks.append(w_col[nz_k].astype(np.float64))

    if row_blocks:
        coo_row = np.concatenate(row_blocks)
        coo_fi = np.concatenate(fi_blocks)
        coo_w = np.concatenate(w_blocks)
    else:
        coo_row = np.zeros((0,), dtype=np.int32)
        coo_fi = np.zeros((0,), dtype=np.int32)
        coo_w = np.zeros((0,), dtype=np.float64)

    floor = (
        float(DEFAULT_SATELLITE_ABS_FLOOR["tropomi_no2"])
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
            "species_index": int(no2_species_idx),
            "field_source": "aconc",
            "operator_kind": "linear",
            "weight": float(weight),
            "units": "mol m^-2",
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
        "species_index": int(no2_species_idx),
        "field_source": "aconc",
        "operator_kind": "linear",
        "weight": float(weight),
        "units": "mol m^-2",
        "is_surface": False,
    }


# ---------------------------------------------------------------------------
# Sentinel-5P TROPOMI Level-2 Formaldehyde (HCHO) — P3
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TROPOMIHCHOPixels:
    """Filtered TROPOMI L2 HCHO pixels ready for operator assembly.

    Reference manual
    ----------------
    Sentinel-5 precursor / TROPOMI Level 2 Product User Manual Formaldehyde
    (``S5P-L2-DLR-PUM-400F``, DLR / BIRA-IASB, Section "Use of the averaging
    kernels and a priori profiles"; De Smedt et al., 2018, 2021; Vigouroux
    et al., 2020, AMT; Rodgers & Connor, 2003).

    Model-comparison equation (quoted from PUM / Rodgers & Connor 2003):
        Given the tropospheric column averaging kernel ``A_l`` on TM5 hybrid
        layers ``l = 0, ..., n_layer - 1`` (surface to TOA), the TM5-MP
        a-priori volume mixing ratio profile ``x_{a,l}`` (``formaldehyde_profile_apriori``
        ``[1]``), and 0-based inclusive tropopause layer index
        ``l_tp = tm5_tropopause_layer_index``:

        .. math::

            c_{a,l} = x_{a,l} \\, \\frac{p_{\\text{lower}, l} - p_{\\text{upper}, l}}{g \\, M_{\\text{air}}}
            \\quad [\\text{mol m}^{-2}]

        .. math::

            N_{v,\\text{trop}}^{\\text{model}}
                = \\sum_{l=0}^{l_{\\text{tp}}} c_{a,l}
                + \\sum_{l=0}^{l_{\\text{tp}}} A_l \\bigl((P c)_l - c_{a,l}\\bigr)
                = \\underbrace{\\sum_{l=0}^{l_{\\text{tp}}} (1 - A_l) \\, c_{a,l}}_{\\text{offset}}
                + \\sum_{l=0}^{l_{\\text{tp}}} A_l \\, (P c)_l
            \\quad [\\text{mol m}^{-2}]

        where ``c_k = x_k[ppmV] * 1e-6 * m_k / M_air`` is the model ``FORM``
        partial column in layer ``k`` and ``P`` is the mass-conserving
        pressure-overlap matrix from model layers onto the TM5 hybrid layers.
        Putting ``sum_{l=0}^{l_tp} (1 - A_l) c_{a,l}`` in ``ObsBatch.offset``
        guarantees exact a-priori recovery (``H(c_a) = sum c_a``) and exact
        total-column recovery when ``A = 1``.

    Verified real-file NetCDF variables (S5P RPRO L2 HCHO v02.04.01)
    ----------------------------------------------------------------
    - ``PRODUCT/formaldehyde_tropospheric_vertical_column`` ``(1, scanline, ground_pixel)`` ``[mol m-2]``
    - ``PRODUCT/formaldehyde_tropospheric_vertical_column_precision`` ``(1, scanline, ground_pixel)`` ``[mol m-2]``
    - ``PRODUCT/qa_value`` ``(1, scanline, ground_pixel)`` ``uint8 * 0.01 -> [0..1]`` (PUM recommends ``>= 0.5``)
    - ``PRODUCT/latitude``, ``PRODUCT/longitude`` ``(1, scanline, ground_pixel)`` ``[deg]``
    - ``PRODUCT/time`` ``(1,)`` + ``PRODUCT/delta_time`` ``(1, scanline, ground_pixel)`` ``[ms]``
    - ``PRODUCT/SUPPORT_DATA/GEOLOCATIONS/latitude_bounds``, ``longitude_bounds`` ``(1, scanline, ground_pixel, 4)``
    - ``PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure`` ``(1, scanline, ground_pixel)`` ``[Pa]``
    - ``PRODUCT/SUPPORT_DATA/INPUT_DATA/tm5_constant_a``, ``tm5_constant_b`` ``(1, 34)`` midpoints (reconstructed to ``(34, 2)`` edges via :func:`tm5_midpoint_to_edges`)
    - ``PRODUCT/SUPPORT_DATA/INPUT_DATA/tm5_tropopause_layer_index`` ``(1, scanline, ground_pixel)`` ``int32`` (0-based inclusive)
    - ``PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/averaging_kernel`` ``(1, scanline, ground_pixel, 34)`` ``[1]``
    - ``PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/formaldehyde_profile_apriori`` ``(1, scanline, ground_pixel, 34)`` ``[1]`` (VMR)
    """

    y: np.ndarray                 # (n,) [mol m^-2]
    precision: np.ndarray         # (n,) [mol m^-2]
    ak: np.ndarray                # (n, n_layer) [1]
    apriori_vmr: np.ndarray       # (n, n_layer) [1] (mol/mol)
    tropopause_idx: np.ndarray    # (n,) int32 0-based inclusive
    tm5_a: np.ndarray             # (n_layer, 2) [Pa]
    tm5_b: np.ndarray             # (n_layer, 2) [1]
    surface_pressure: np.ndarray  # (n,) [Pa]
    qa_value: np.ndarray          # (n,) [0..1]
    lat: np.ndarray               # (n,) [deg N]
    lon: np.ndarray               # (n,) [deg E]
    lat_corners: np.ndarray       # (n, 4) [deg N]
    lon_corners: np.ndarray       # (n, 4) [deg E]
    time_utc: np.ndarray          # (n,) Unix epoch [s] UTC
    n_total_raw: int = 0
    n_qa_rejected: int = 0
    precision_var: str = "PRODUCT/formaldehyde_tropospheric_vertical_column_precision"


def compute_tropomi_hcho_ak_and_offset(
    ak: np.ndarray,
    apriori_vmr: np.ndarray,
    ret_p_bot: np.ndarray,
    ret_p_top: np.ndarray,
    tropopause_idx: int,
    *,
    grav: float = GRAV,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute tropospheric HCHO kernel ``A_trop`` and a-priori smoothing offset.

    Implements ``N_v,model = sum_{l=0}^{l_tp} (1 - A_l) c_{a,l} + sum_{l=0}^{l_tp} A_l (P c)_l``
    per ``S5P-L2-DLR-PUM-400F`` / Rodgers & Connor (2003) / Vigouroux et al. (2020),
    where ``c_{a,l} = apriori_vmr[l] * (p_bot[l] - p_top[l]) / (grav * M_air)``.

    Returns:
        ``(ak_trop, offset_mol_m2, c_apriori_trop)`` where ``ak_trop`` and
        ``c_apriori_trop`` have shape ``(n_layer,)`` with zeros above ``tropopause_idx``.
    """
    ak_1d = np.asarray(ak, dtype=np.float64).ravel()
    ap_1d = np.asarray(apriori_vmr, dtype=np.float64).ravel()
    dp = np.asarray(ret_p_bot, dtype=np.float64).ravel() - np.asarray(ret_p_top, dtype=np.float64).ravel()
    n_layer = int(ak_1d.size)
    if ap_1d.size != n_layer or dp.size != n_layer:
        raise ValueError(
            f"Length mismatch in HCHO AK/apriori/dp: {n_layer}, {ap_1d.size}, {dp.size}."
        )
    trop_mask = np.arange(n_layer, dtype=np.int32) <= int(tropopause_idx)
    ak_trop = np.where(trop_mask, ak_1d, 0.0)
    c_apriori = np.where(trop_mask, ap_1d * dp / (float(grav) * M_AIR_KG_MOL), 0.0)
    offset = float(np.sum((1.0 - ak_trop) * c_apriori))
    return ak_trop, offset, c_apriori


def _empty_tropomi_hcho_pixels(
    tm5_a: np.ndarray,
    tm5_b: np.ndarray,
    *,
    n_total_raw: int = 0,
    n_qa_rejected: int = 0,
    precision_var: str = "PRODUCT/formaldehyde_tropospheric_vertical_column_precision",
) -> TROPOMIHCHOPixels:
    n_layer = int(tm5_a.shape[0])
    e0 = np.zeros((0,), dtype=np.float64)
    return TROPOMIHCHOPixels(
        y=e0,
        precision=e0,
        ak=np.zeros((0, n_layer), dtype=np.float64),
        apriori_vmr=np.zeros((0, n_layer), dtype=np.float64),
        tropopause_idx=np.zeros((0,), dtype=np.int32),
        tm5_a=tm5_a,
        tm5_b=tm5_b,
        surface_pressure=e0,
        qa_value=e0,
        lat=e0,
        lon=e0,
        lat_corners=np.zeros((0, 4), dtype=np.float64),
        lon_corners=np.zeros((0, 4), dtype=np.float64),
        time_utc=e0,
        n_total_raw=n_total_raw,
        n_qa_rejected=n_qa_rejected,
        precision_var=precision_var,
    )


def read_tropomi_hcho_file(
    path: str | Path,
    *,
    qa_min: float = 0.5,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> TROPOMIHCHOPixels:
    """Read and QA-filter one S5P TROPOMI L2 HCHO NetCDF-4 file (v2.x).

    Default ``qa_min=0.5`` follows ``S5P-L2-DLR-PUM-400F`` and the product's
    ``qa_value:comment`` attribute (``Recommend to ignore data with qa_value < 0.5``).
    Requires ``netCDF4`` (available in ``dev`` optional dependencies).
    """
    try:
        import netCDF4
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to read TROPOMI L2 NetCDF files (install `cmaq-jax[dev]`)."
        ) from exc

    with netCDF4.Dataset(str(Path(path)), mode="r") as ds:
        prod = ds.groups["PRODUCT"]
        support = prod.groups["SUPPORT_DATA"]
        geo = support.groups["GEOLOCATIONS"]
        inp = support.groups["INPUT_DATA"]
        det = support.groups["DETAILED_RESULTS"]

        y_2d = _squeeze_time0(
            _filled_f64(prod.variables["formaldehyde_tropospheric_vertical_column"]),
            2,
            "hcho",
        )
        prec_2d = _squeeze_time0(
            _filled_f64(prod.variables["formaldehyde_tropospheric_vertical_column_precision"]),
            2,
            "hcho_precision",
        )
        precision_var = "PRODUCT/formaldehyde_tropospheric_vertical_column_precision"

        ak_var = det.variables["averaging_kernel"] if "averaging_kernel" in det.variables else prod.variables["averaging_kernel"]
        ak_3d = _squeeze_time0(_filled_f64(ak_var), 3, "averaging_kernel")

        ap_var = (
            det.variables["formaldehyde_profile_apriori"]
            if "formaldehyde_profile_apriori" in det.variables
            else prod.variables["formaldehyde_profile_apriori"]
        )
        ap_3d = _squeeze_time0(_filled_f64(ap_var), 3, "formaldehyde_profile_apriori")

        tp_var = (
            inp.variables["tm5_tropopause_layer_index"]
            if "tm5_tropopause_layer_index" in inp.variables
            else prod.variables["tm5_tropopause_layer_index"]
        )
        tp_2d = _squeeze_time0(_filled_i32(tp_var), 2, "tm5_tropopause_layer_index")

        a_var = inp.variables["tm5_constant_a"] if "tm5_constant_a" in inp.variables else prod.variables["tm5_constant_a"]
        b_var = inp.variables["tm5_constant_b"] if "tm5_constant_b" in inp.variables else prod.variables["tm5_constant_b"]
        tm5_a_raw = _filled_f64(a_var)
        tm5_b_raw = _filled_f64(b_var)
        if tm5_a_raw.ndim == 3 and tm5_a_raw.shape[0] == 1:
            tm5_a_raw = tm5_a_raw[0]
            tm5_b_raw = tm5_b_raw[0]
        tm5_a, tm5_b = tm5_midpoint_to_edges(tm5_a_raw, tm5_b_raw)

        qa_2d = _squeeze_time0(_filled_f64(prod.variables["qa_value"]), 2, "qa_value")
        lat_2d = _squeeze_time0(_filled_f64(prod.variables["latitude"]), 2, "latitude")
        lon_2d = _squeeze_time0(_filled_f64(prod.variables["longitude"]), 2, "longitude")
        lat_c_3d = _squeeze_time0(_filled_f64(geo.variables["latitude_bounds"]), 3, "latitude_bounds")
        lon_c_3d = _squeeze_time0(_filled_f64(geo.variables["longitude_bounds"]), 3, "longitude_bounds")
        psfc_2d = _squeeze_time0(_filled_f64(inp.variables["surface_pressure"]), 2, "surface_pressure")

        n_scan, n_pix = y_2d.shape
        n_layer = int(ak_3d.shape[2])
        time_2d = _extract_tropomi_pixel_times(prod, n_scan, n_pix)

    y_f = y_2d.ravel()
    prec_f = prec_2d.ravel()
    ak_f = ak_3d.reshape((-1, n_layer))
    ap_f = ap_3d.reshape((-1, n_layer))
    tp_f = tp_2d.ravel()
    qa_f = qa_2d.ravel()
    lat_f = lat_2d.ravel()
    lon_f = lon_2d.ravel()
    lat_c_f = lat_c_3d.reshape((-1, 4))
    lon_c_f = lon_c_3d.reshape((-1, 4))
    psfc_f = psfc_2d.ravel()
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
        return _empty_tropomi_hcho_pixels(
            tm5_a,
            tm5_b,
            n_total_raw=0,
            n_qa_rejected=0,
            precision_var=precision_var,
        )

    layer_idx = np.arange(n_layer, dtype=np.int32)[None, :]
    tp_valid = (tp_f >= 0) & (tp_f < n_layer)
    in_trop = layer_idx <= np.maximum(tp_f, 0)[:, None]
    ak_trop_finite = np.all(np.where(in_trop, np.isfinite(ak_f), True), axis=-1)
    ap_trop_finite = np.all(np.where(in_trop, np.isfinite(ap_f), True), axis=-1)

    good = (
        in_roi
        & np.isfinite(qa_f)
        & (qa_f >= float(qa_min))
        & np.isfinite(y_f)
        & np.isfinite(prec_f)
        & (prec_f > 0.0)
        & tp_valid
        & ak_trop_finite
        & ap_trop_finite
        & np.isfinite(psfc_f)
        & (psfc_f > 0.0)
        & np.all(np.isfinite(lat_c_f) & np.isfinite(lon_c_f), axis=-1)
    )
    n_acc = int(np.sum(good))
    n_rej = n_roi - n_acc

    return TROPOMIHCHOPixels(
        y=y_f[good],
        precision=prec_f[good],
        ak=ak_f[good],
        apriori_vmr=ap_f[good],
        tropopause_idx=tp_f[good].astype(np.int32),
        tm5_a=tm5_a,
        tm5_b=tm5_b,
        surface_pressure=psfc_f[good],
        qa_value=qa_f[good],
        lat=lat_f[good],
        lon=lon_f[good],
        lat_corners=lat_c_f[good],
        lon_corners=lon_c_f[good],
        time_utc=time_f[good],
        n_total_raw=n_roi,
        n_qa_rejected=n_rej,
        precision_var=precision_var,
    )


def read_tropomi_hcho_directory(
    input_dir: str | Path,
    *,
    qa_min: float = 0.5,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> TROPOMIHCHOPixels:
    """Read and concatenate all S5P TROPOMI L2 HCHO ``.nc`` files in ``input_dir``."""
    base = Path(input_dir).expanduser()
    if base.is_file():
        files = [base]
    elif base.is_dir():
        files = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in (".nc", ".nc4"))
    else:
        raise FileNotFoundError(f"TROPOMI HCHO input_dir not found: {base}")

    chunks: list[TROPOMIHCHOPixels] = []
    tot_raw = 0
    tot_rej = 0
    ref_a: np.ndarray | None = None
    ref_b: np.ndarray | None = None
    prec_vars_seen: list[str] = []
    for fp in files:
        pix = read_tropomi_hcho_file(
            fp,
            qa_min=qa_min,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            t_min_utc=t_min_utc,
            t_max_utc=t_max_utc,
        )
        tot_raw += pix.n_total_raw
        tot_rej += pix.n_qa_rejected
        if pix.precision_var not in prec_vars_seen:
            prec_vars_seen.append(pix.precision_var)
        if ref_a is None:
            ref_a, ref_b = pix.tm5_a, pix.tm5_b
        elif not (np.allclose(ref_a, pix.tm5_a) and np.allclose(ref_b, pix.tm5_b)):
            raise ValueError(
                f"TROPOMI HCHO file {fp} has different TM5 hybrid coefficients than previous files."
            )
        if pix.y.size > 0:
            chunks.append(pix)

    prec_var_label = (
        ", ".join(prec_vars_seen)
        if prec_vars_seen
        else "PRODUCT/formaldehyde_tropospheric_vertical_column_precision"
    )
    if not chunks:
        if ref_a is None or ref_b is None:
            ref_a = np.zeros((0, 2), dtype=np.float64)
            ref_b = np.zeros((0, 2), dtype=np.float64)
        return _empty_tropomi_hcho_pixels(
            ref_a,
            ref_b,
            n_total_raw=tot_raw,
            n_qa_rejected=tot_rej,
            precision_var=prec_var_label,
        )

    return TROPOMIHCHOPixels(
        y=np.concatenate([c.y for c in chunks]),
        precision=np.concatenate([c.precision for c in chunks]),
        ak=np.concatenate([c.ak for c in chunks], axis=0),
        apriori_vmr=np.concatenate([c.apriori_vmr for c in chunks], axis=0),
        tropopause_idx=np.concatenate([c.tropopause_idx for c in chunks]),
        tm5_a=ref_a,  # type: ignore[arg-type]
        tm5_b=ref_b,  # type: ignore[arg-type]
        surface_pressure=np.concatenate([c.surface_pressure for c in chunks]),
        qa_value=np.concatenate([c.qa_value for c in chunks]),
        lat=np.concatenate([c.lat for c in chunks]),
        lon=np.concatenate([c.lon for c in chunks]),
        lat_corners=np.concatenate([c.lat_corners for c in chunks], axis=0),
        lon_corners=np.concatenate([c.lon_corners for c in chunks], axis=0),
        time_utc=np.concatenate([c.time_utc for c in chunks]),
        n_total_raw=tot_raw,
        n_qa_rejected=tot_rej,
        precision_var=prec_var_label,
    )


def build_tropomi_hcho_hour_operator(
    pixels: TROPOMIHCHOPixels,
    *,
    proj: LCCProjection,
    air_mass_3d: np.ndarray,
    p_edges_3d: np.ndarray,
    form_species_idx: int,
    footprint: str = "subsample",
    subsample_n: int = 5,
    boundary_cells: int = 3,
    superobs: bool = True,
    surface_handling: str = "stretch",
    rel_repr: float = 0.1,
    abs_floor: float | None = None,
    weight: float = 1.0,
    product_name: str = "tropomi_hcho",
) -> dict[str, Any]:
    """Assemble unpadded sparse COO linear operator + a-priori offset for TROPOMI HCHO.

    Implements ``S5P-L2-DLR-PUM-400F`` / Rodgers & Connor (2003):
    ``h_p = offset_p + sum_{(k,j,i)} w_{p,k,j,i} * aconc_FORM[k, j, i]`` where
    ``offset_p = sum_{r=0}^{l_tp} (1 - A[p, r]) * c_a[p, r]`` ``[mol m^-2]`` and
    ``w_{p,k,j,i} = (sum_{r=0}^{l_tp} A[p, r] * P[r, k]) * frac_cell * air_mass[k, j, i] * 1e-6 / M_air``.
    """
    m_3d = np.asarray(air_mass_3d, dtype=np.float64)
    pe_3d = np.asarray(p_edges_3d, dtype=np.float64)
    nz, ny, nx = m_3d.shape
    if pe_3d.shape != (nz + 1, ny, nx):
        raise ValueError(f"p_edges_3d shape {pe_3d.shape} != {(nz + 1, ny, nx)}.")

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
            "species_index": int(form_species_idx),
            "field_source": "aconc",
            "operator_kind": "linear",
            "weight": float(weight),
            "units": "mol m^-2",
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
    ak_acc = pixels.ak[acc]
    ap_acc = pixels.apriori_vmr[acc]
    tp_acc = pixels.tropopause_idx[acc]
    psfc_acc = pixels.surface_pressure[acc]
    lat_acc = pixels.lat[acc]
    lon_acc = pixels.lon[acc]
    t_acc = pixels.time_utc[acc]

    row_blocks: list[np.ndarray] = []
    fi_blocks: list[np.ndarray] = []
    w_blocks: list[np.ndarray] = []
    offset_acc = np.zeros((n_acc,), dtype=np.float64)

    k_offsets = np.arange(nz, dtype=np.int32) * (ny * nx)
    conv_col = 1.0e-6 / M_AIR_KG_MOL

    counts_per_row = np.bincount(fw.row, minlength=n_acc)
    starts = np.zeros((n_acc + 1,), dtype=np.int64)
    np.cumsum(counts_per_row, out=starts[1:])

    for p in range(n_acc):
        s0, s1 = int(starts[p]), int(starts[p + 1])
        if s0 == s1:
            continue
        ret_p_bot, ret_p_top = tm5_pressure_edges(pixels.tm5_a, pixels.tm5_b, float(psfc_acc[p]))
        ak_p, off_p, _ = compute_tropomi_hcho_ak_and_offset(
            ak_acc[p],
            ap_acc[p],
            ret_p_bot,
            ret_p_top,
            int(tp_acc[p]),
        )
        offset_acc[p] = off_p

        for idx in range(s0, s1):
            jj = int(fw.j_idx[idx])
            ii = int(fw.i_idx[idx])
            frac = float(fw.frac[idx])
            P = build_pressure_overlap_matrix(
                pe_3d[:, jj, ii],
                ret_p_bot,
                ret_p_top,
                surface_handling=surface_handling,
            )
            ak_on_mod = ak_p @ P
            w_col = ak_on_mod * frac * m_3d[:, jj, ii] * conv_col
            nz_k = np.nonzero(w_col != 0.0)[0]
            if nz_k.size == 0:
                continue
            fi_col = k_offsets[nz_k] + (jj * nx + ii)
            row_blocks.append(np.full((nz_k.size,), p, dtype=np.int32))
            fi_blocks.append(fi_col.astype(np.int32))
            w_blocks.append(w_col[nz_k].astype(np.float64))

    if row_blocks:
        coo_row = np.concatenate(row_blocks)
        coo_fi = np.concatenate(fi_blocks)
        coo_w = np.concatenate(w_blocks)
    else:
        coo_row = np.zeros((0,), dtype=np.int32)
        coo_fi = np.zeros((0,), dtype=np.int32)
        coo_w = np.zeros((0,), dtype=np.float64)

    floor = (
        float(DEFAULT_SATELLITE_ABS_FLOOR["tropomi_hcho"])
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
            offset=offset_acc,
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
            "species_index": int(form_species_idx),
            "field_source": "aconc",
            "operator_kind": "linear",
            "weight": float(weight),
            "units": "mol m^-2",
            "is_surface": False,
        }

    sigma_pix = compute_satellite_sigma(y_acc, prec_acc, rel_repr=rel_repr, abs_floor=floor)
    return {
        "y": y_acc,
        "sigma": sigma_pix,
        "row": coo_row,
        "flat_idx": coo_fi,
        "w": coo_w,
        "offset": offset_acc,
        "lat": lat_acc,
        "lon": lon_acc,
        "time_utc": t_acc,
        "cell_j": fw.center_j.astype(np.int32),
        "cell_i": fw.center_i.astype(np.int32),
        "n_pixels": np.ones((n_acc,), dtype=np.int32),
        "site_id": np.asarray([""] * n_acc, dtype=str),
        "product": product_name,
        "species_index": int(form_species_idx),
        "field_source": "aconc",
        "operator_kind": "linear",
        "weight": float(weight),
        "units": "mol m^-2",
        "is_surface": False,
    }
