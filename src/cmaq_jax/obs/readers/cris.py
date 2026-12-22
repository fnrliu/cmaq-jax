"""NASA TROPESS CrIS Level-2 Ammonia (NH3) V1 reader and log-space OE operator builder (P4).

Reference manual
----------------
NASA TROPESS CrIS Level-2 Ammonia Forward Stream Standard Product V1 User Guide
(``TRPSDL2NH3CRS1FS`` CrIS-JPSS1/NOAA-20, DOI ``10.5067/7I3KMUCCJNEN``;
``TRPSDL2NH3CRSFS`` CrIS-SNPP; MUSES R1p17 optimal-estimation retrieval,
hosted at NASA GES DISC).

Model-comparison equation (verified verbatim from ``observation_ops/x_test:source``)
------------------------------------------------------------------------------------
In natural-logarithm volume mixing ratio space (``ln(VMR)``, dry-air VMR
``[mol/mol]``), the MUSES optimal-estimation profile operator on the 15 CrIS
retrieval pressure levels is:

.. math::

    \\ln \\hat{\\mathbf{x}} = \\ln \\mathbf{x}_a + \\mathbf{A} \\bigl(
        \\ln(\\max(\\mathbf{L} \\mathbf{x}_{\\text{model}}, \\epsilon)) - \\ln \\mathbf{x}_a
    \\bigr)

where ``L`` interpolates the 3D CMAQ-JAX ``NH3`` dry-air mixing ratio
(``nr_aconc`` or ``aconc`` converted from ``ppmV`` to ``mol/mol`` via ``1e-6``)
linearly in ``ln(p)`` onto the valid retrieval pressure levels, and ``epsilon``
is a positive floor (default ``1e-15 mol/mol = 1e-6 ppbV``) keeping ``ln``
strictly finite and differentiable.

Because each CrIS NH3 sounding carries ~0.5–1.0 degrees of freedom for signal
(DOFS) concentrated in the lower troposphere, the profile is reduced to a scalar
Representative Volume Mixing Ratio (RVMR) in natural-log space using the
normalized positive averaging-kernel row-sum weights
``w_i = max(sum_j A_{ij}, 0) / sum_k max(sum_j A_{kj}, 0)``:

.. math::

    y = \\sum_i w_i \\ln x_i, \\qquad
    h = \\sum_i w_i (\\ln \\hat{\\mathbf{x}})_i, \\qquad
    \\sigma = \\sqrt{\\mathbf{w}^T \\mathbf{S}_{\\text{obs}} \\mathbf{w} + r_{\\text{repr}}^2}
    \\quad [\\ln(\\text{VMR})]

where ``S_obs`` is the full ``(15, 15)`` natural-log observation error
covariance ``observation_ops/observation_error`` and ``r_repr`` (default
``0.1``) is the relative representation error (additive in ``ln`` space since
``d(ln x) ≈ dx / x``). Below-surface missing pressure levels (``-999.0``) are
masked out with zero weights in ``w``, ``A``, and ``L``.

Verified real-file NetCDF variables (TRPSDL2NH3CRS1FS & TRPSDL2NH3CRSFS V1)
---------------------------------------------------------------------------
- ``x`` ``(target, 15)`` ``float32`` ``[1]``: dry-air NH3 VMR profile (``-999.0`` fill)
- ``pressure`` ``(target, 15)`` ``float32`` ``[hPa]``: surface-to-top pressure levels (``1018 -> 0.1 hPa``)
- ``latitude``, ``longitude`` ``(target,)`` ``float32`` ``[degrees]``
- ``time`` ``(target,)`` ``float64`` ``[seconds since 1993-01-01 00:00:00 TAI93]``
  (matches ``datetime_utc`` to ``0.0 s`` via ``TAI93_EPOCH + time - 10.0``)
- ``target_id`` ``(target,)`` ``int64``
- ``observation_ops/xa`` ``(target, 15)`` ``float32`` ``[1]``: a-priori dry-air VMR profile
- ``observation_ops/averaging_kernel`` ``(target, 15, 15)`` ``float32`` ``[1]``: ``ln(VMR)`` AK
- ``observation_ops/observation_error`` ``(target, 15, 15)`` ``float32`` ``[1]``: ``ln(VMR)`` covariance
- ``observation_ops/signal_dof`` ``(target,)`` ``float32`` ``[1]``: DOFS (``0..1.01``)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..cost import solar_elevation_deg
from ..grid_map import LCCProjection, compute_point_weights
from ..vertical import build_logp_interp_matrix
from .aod import tai93_to_utc_epoch

DEFAULT_CRIS_FLOOR_VMR: float = 1.0e-15  # 1e-6 ppbV in dry-air VMR [mol/mol]
DEFAULT_CRIS_N_LEVELS: int = 15


@dataclass(frozen=True)
class CrISNH3Soundings:
    """Filtered NASA TROPESS CrIS L2 NH3 V1 soundings ready for log-OE operator assembly."""

    x: np.ndarray              # (n, n_lev) dry-air VMR [mol/mol], NaN on invalid levels
    xa: np.ndarray             # (n, n_lev) dry-air VMR [mol/mol], NaN on invalid levels
    ak: np.ndarray             # (n, n_lev, n_lev) natural-log averaging kernel
    obs_err: np.ndarray        # (n, n_lev, n_lev) natural-log observation error covariance
    pressure_pa: np.ndarray    # (n, n_lev) [Pa], surface-to-top, NaN on invalid levels
    signal_dof: np.ndarray     # (n,) DOFS
    lat: np.ndarray            # (n,) [deg N]
    lon: np.ndarray            # (n,) [deg E]
    time_utc: np.ndarray       # (n,) Unix epoch [s] UTC
    target_id: np.ndarray      # (n,) int64
    n_total_raw: int = 0
    n_qa_rejected: int = 0
    n_day_roi: int = 0
    n_night_roi: int = 0
    n_day_accepted: int = 0
    n_night_accepted: int = 0
    n_quality_flag_rejected: int = 0
    error_var: str = "observation_ops/observation_error"
    quality_var: str = "none (pre-filtered Standard Product)"


def _filled_f64(var) -> np.ndarray:
    arr = var[:]
    if np.ma.isMaskedArray(arr):
        out = np.asarray(np.ma.filled(arr.astype(np.float64), np.nan), dtype=np.float64)
    else:
        out = np.asarray(arr, dtype=np.float64)
    for attr in ("_FillValue", "missing_value"):
        fv = getattr(var, attr, None)
        if fv is not None:
            out = np.where(out == float(fv), np.nan, out)
    return out


def _empty_cris_soundings(
    n_lev: int = DEFAULT_CRIS_N_LEVELS,
    *,
    n_total_raw: int = 0,
    n_qa_rejected: int = 0,
    n_day_roi: int = 0,
    n_night_roi: int = 0,
    n_day_accepted: int = 0,
    n_night_accepted: int = 0,
    n_quality_flag_rejected: int = 0,
    quality_var: str = "none (pre-filtered Standard Product)",
) -> CrISNH3Soundings:
    e0 = np.zeros((0,), dtype=np.float64)
    return CrISNH3Soundings(
        x=np.zeros((0, n_lev), dtype=np.float64),
        xa=np.zeros((0, n_lev), dtype=np.float64),
        ak=np.zeros((0, n_lev, n_lev), dtype=np.float64),
        obs_err=np.zeros((0, n_lev, n_lev), dtype=np.float64),
        pressure_pa=np.zeros((0, n_lev), dtype=np.float64),
        signal_dof=e0,
        lat=e0,
        lon=e0,
        time_utc=e0,
        target_id=np.zeros((0,), dtype=np.int64),
        n_total_raw=n_total_raw,
        n_qa_rejected=n_qa_rejected,
        n_day_roi=n_day_roi,
        n_night_roi=n_night_roi,
        n_day_accepted=n_day_accepted,
        n_night_accepted=n_night_accepted,
        n_quality_flag_rejected=n_quality_flag_rejected,
        quality_var=quality_var,
    )


def compute_cris_rvmr_weights_and_obs(
    x: np.ndarray,
    xa: np.ndarray,
    ak: np.ndarray,
    obs_err: np.ndarray,
    pressure_pa: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray] | None:
    """Compute cleaned ``(ln_xa, ak_clean, col_w, y_ln, sig_prec, valid_mask)`` for one sounding.

    Returns ``None`` if the sounding has no valid levels, non-positive AK row
    sensitivity, or non-positive projected observation error variance.
    """
    p = np.asarray(pressure_pa, dtype=np.float64).ravel()
    xv = np.asarray(x, dtype=np.float64).ravel()
    xav = np.asarray(xa, dtype=np.float64).ravel()
    ak_m = np.asarray(ak, dtype=np.float64)
    oe_m = np.asarray(obs_err, dtype=np.float64)
    n_lev = int(p.size)

    valid = (
        np.isfinite(p)
        & (p > 0.0)
        & np.isfinite(xv)
        & (xv > 0.0)
        & np.isfinite(xav)
        & (xav > 0.0)
    )
    if not np.any(valid):
        return None

    # Require strictly decreasing pressure across valid levels
    p_valid = p[valid]
    if p_valid.size > 1 and np.any(p_valid[:-1] <= p_valid[1:]):
        return None

    mask2d = valid[:, None] & valid[None, :]
    ak_clean = np.where(mask2d & np.isfinite(ak_m), ak_m, 0.0)
    oe_clean = np.where(mask2d & np.isfinite(oe_m), oe_m, 0.0)
    # Require all valid submatrix entries of AK and S_obs to have been finite
    if np.any(mask2d & (~np.isfinite(ak_m) | ~np.isfinite(oe_m))):
        return None

    row_sum = np.sum(ak_clean, axis=1)
    w_pos = np.where(valid, np.maximum(row_sum, 0.0), 0.0)
    w_tot = float(np.sum(w_pos))
    if not np.isfinite(w_tot) or w_tot <= 0.0:
        return None
    col_w = w_pos / w_tot

    ln_x = np.where(valid, np.log(np.where(valid, xv, 1.0)), 0.0)
    ln_xa = np.where(valid, np.log(np.where(valid, xav, 1.0)), 0.0)

    y_ln = float(np.sum(col_w * ln_x))
    var_obs = float(col_w @ oe_clean @ col_w)
    if not np.isfinite(var_obs) or var_obs <= 0.0:
        return None
    sig_prec = float(np.sqrt(var_obs))
    if not np.isfinite(y_ln) or not np.isfinite(sig_prec):
        return None

    return ln_xa, ak_clean, col_w, y_ln, sig_prec, valid


def _find_optional_quality_flag(ds) -> tuple[np.ndarray | None, str]:
    """Return ``(quality_array, var_path)`` if a TROPESS quality flag variable exists, else ``(None, ...)``."""
    candidates: list[tuple[Any, str, str]] = [
        (ds, "quality", "quality"),
        (ds, "quality_flag", "quality_flag"),
        (ds, "retrieval_quality", "retrieval_quality"),
    ]
    for grp_name in ("retrieval", "observation_ops", "geophysical"):
        if grp_name in ds.groups:
            g = ds.groups[grp_name]
            for vname in ("quality", "quality_flag", "retrieval_quality"):
                candidates.append((g, vname, f"{grp_name}/{vname}"))
    for grp, vname, label in candidates:
        if vname in grp.variables:
            arr = _filled_f64(grp.variables[vname]).ravel()
            return arr, label
    return None, "none (pre-filtered Standard Product)"


def read_cris_nh3_file(
    path: str | Path,
    *,
    qa_min: float = 0.1,
    daytime_only: bool = True,
    max_sza_deg: float = 90.0,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> CrISNH3Soundings:
    """Read and QA/DOFS/SZA-filter one NASA TROPESS CrIS L2 NH3 V1 NetCDF-4 file.

    Filtering applied to in-ROI soundings:
      1. If a product ``quality`` flag variable exists (e.g. ``quality``,
         ``retrieval/quality``), requires ``quality == 1`` (TROPESS Standard
         Products pre-filter to ``quality == 1`` and omit the variable).
      2. If ``daytime_only=True`` (default), requires solar zenith angle at the
         sounding ``SZA = 90 - solar_elevation_deg(lat, lon, time_utc) < max_sza_deg``
         (default ``90.0`` deg, avoiding low-thermal-contrast nighttime boundary layers).
      3. Requires ``observation_ops/signal_dof >= qa_min`` (default ``0.1``) and
         valid positive AK sensitivity & observation error variance.
    """
    try:
        import netCDF4
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to read CrIS NH3 NetCDF files (install `cmaq-jax[dev]`)."
        ) from exc

    with netCDF4.Dataset(str(Path(path)), mode="r") as ds:
        lat = _filled_f64(ds.variables["latitude"]).ravel()
        lon = _filled_f64(ds.variables["longitude"]).ravel()
        time_tai93 = _filled_f64(ds.variables["time"]).ravel()
        time_utc = tai93_to_utc_epoch(time_tai93)
        p_raw = _filled_f64(ds.variables["pressure"])
        p_units = str(getattr(ds.variables["pressure"], "units", "hPa")).strip().lower()
        p_scale = 100.0 if p_units in ("hpa", "mb", "mbar") else 1.0
        p_pa = p_raw * p_scale
        x = _filled_f64(ds.variables["x"])
        tid = (
            np.asarray(ds.variables["target_id"][:], dtype=np.int64).ravel()
            if "target_id" in ds.variables
            else np.arange(lat.size, dtype=np.int64)
        )
        ops = ds.groups["observation_ops"]
        xa = _filled_f64(ops.variables["xa"])
        ak = _filled_f64(ops.variables["averaging_kernel"])
        obs_err = _filled_f64(ops.variables["observation_error"])
        dof = _filled_f64(ops.variables["signal_dof"]).ravel()
        qual_arr, quality_var = _find_optional_quality_flag(ds)

    n_lev = int(x.shape[1]) if x.ndim == 2 else DEFAULT_CRIS_N_LEVELS
    in_roi = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(time_utc)
    if lat_bounds is not None:
        in_roi &= (lat >= float(lat_bounds[0])) & (lat <= float(lat_bounds[1]))
    if lon_bounds is not None:
        in_roi &= (lon >= float(lon_bounds[0])) & (lon <= float(lon_bounds[1]))
    if t_min_utc is not None:
        in_roi &= time_utc >= float(t_min_utc)
    if t_max_utc is not None:
        in_roi &= time_utc < float(t_max_utc)

    roi_idx = np.nonzero(in_roi)[0]
    n_roi = int(roi_idx.size)
    if n_roi == 0:
        return _empty_cris_soundings(
            n_lev=n_lev,
            n_total_raw=0,
            n_qa_rejected=0,
            quality_var=quality_var,
        )

    sza_roi = 90.0 - solar_elevation_deg(lat[roi_idx], lon[roi_idx], time_utc[roi_idx])
    is_day_roi = sza_roi < float(max_sza_deg)
    n_day_roi = int(np.sum(is_day_roi))
    n_night_roi = n_roi - n_day_roi

    keep: list[int] = []
    n_day_acc = 0
    n_night_acc = 0
    n_qual_rej = 0
    qa_thr = float(qa_min)
    for pos, i in enumerate(roi_idx):
        if qual_arr is not None:
            if not (np.isfinite(qual_arr[i]) and int(round(qual_arr[i])) == 1):
                n_qual_rej += 1
                continue
        is_day = bool(is_day_roi[pos])
        if daytime_only and not is_day:
            continue
        if not (np.isfinite(dof[i]) and dof[i] >= qa_thr):
            continue
        chk = compute_cris_rvmr_weights_and_obs(x[i], xa[i], ak[i], obs_err[i], p_pa[i])
        if chk is not None:
            keep.append(int(i))
            if is_day:
                n_day_acc += 1
            else:
                n_night_acc += 1

    n_acc = len(keep)
    n_rej = n_roi - n_acc
    if n_acc == 0:
        return _empty_cris_soundings(
            n_lev=n_lev,
            n_total_raw=n_roi,
            n_qa_rejected=n_rej,
            n_day_roi=n_day_roi,
            n_night_roi=n_night_roi,
            n_day_accepted=0,
            n_night_accepted=0,
            n_quality_flag_rejected=n_qual_rej,
            quality_var=quality_var,
        )

    sel = np.asarray(keep, dtype=np.int64)
    return CrISNH3Soundings(
        x=x[sel],
        xa=xa[sel],
        ak=ak[sel],
        obs_err=obs_err[sel],
        pressure_pa=p_pa[sel],
        signal_dof=dof[sel],
        lat=lat[sel],
        lon=lon[sel],
        time_utc=time_utc[sel],
        target_id=tid[sel],
        n_total_raw=n_roi,
        n_qa_rejected=n_rej,
        n_day_roi=n_day_roi,
        n_night_roi=n_night_roi,
        n_day_accepted=n_day_acc,
        n_night_accepted=n_night_acc,
        n_quality_flag_rejected=n_qual_rej,
        quality_var=quality_var,
    )


def read_cris_nh3_directory(
    input_dir: str | Path,
    *,
    qa_min: float = 0.1,
    daytime_only: bool = True,
    max_sza_deg: float = 90.0,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> CrISNH3Soundings:
    """Read and concatenate all NASA TROPESS CrIS L2 NH3 V1 ``.nc`` files in ``input_dir``."""
    base = Path(input_dir).expanduser()
    if base.is_file():
        files = [base]
    elif base.is_dir():
        files = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in (".nc", ".nc4"))
    else:
        raise FileNotFoundError(f"CrIS NH3 input_dir not found: {base}")

    chunks: list[CrISNH3Soundings] = []
    tot_raw = 0
    tot_rej = 0
    tot_day_roi = 0
    tot_night_roi = 0
    tot_day_acc = 0
    tot_night_acc = 0
    tot_qual_rej = 0
    qual_vars_seen: list[str] = []
    n_lev: int | None = None
    for fp in files:
        snd = read_cris_nh3_file(
            fp,
            qa_min=qa_min,
            daytime_only=daytime_only,
            max_sza_deg=max_sza_deg,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            t_min_utc=t_min_utc,
            t_max_utc=t_max_utc,
        )
        tot_raw += snd.n_total_raw
        tot_rej += snd.n_qa_rejected
        tot_day_roi += snd.n_day_roi
        tot_night_roi += snd.n_night_roi
        tot_day_acc += snd.n_day_accepted
        tot_night_acc += snd.n_night_accepted
        tot_qual_rej += snd.n_quality_flag_rejected
        if snd.quality_var not in qual_vars_seen:
            qual_vars_seen.append(snd.quality_var)
        if n_lev is None:
            n_lev = int(snd.x.shape[1])
        elif int(snd.x.shape[1]) != n_lev:
            raise ValueError(
                f"CrIS NH3 file {fp} has {snd.x.shape[1]} levels, expected {n_lev}."
            )
        if snd.lat.size > 0:
            chunks.append(snd)

    n_lev_out = n_lev if n_lev is not None else DEFAULT_CRIS_N_LEVELS
    qual_label = ", ".join(qual_vars_seen) if qual_vars_seen else "none (pre-filtered Standard Product)"
    if not chunks:
        return _empty_cris_soundings(
            n_lev=n_lev_out,
            n_total_raw=tot_raw,
            n_qa_rejected=tot_rej,
            n_day_roi=tot_day_roi,
            n_night_roi=tot_night_roi,
            n_day_accepted=tot_day_acc,
            n_night_accepted=tot_night_acc,
            n_quality_flag_rejected=tot_qual_rej,
            quality_var=qual_label,
        )

    return CrISNH3Soundings(
        x=np.concatenate([c.x for c in chunks], axis=0),
        xa=np.concatenate([c.xa for c in chunks], axis=0),
        ak=np.concatenate([c.ak for c in chunks], axis=0),
        obs_err=np.concatenate([c.obs_err for c in chunks], axis=0),
        pressure_pa=np.concatenate([c.pressure_pa for c in chunks], axis=0),
        signal_dof=np.concatenate([c.signal_dof for c in chunks]),
        lat=np.concatenate([c.lat for c in chunks]),
        lon=np.concatenate([c.lon for c in chunks]),
        time_utc=np.concatenate([c.time_utc for c in chunks]),
        target_id=np.concatenate([c.target_id for c in chunks]),
        n_total_raw=tot_raw,
        n_qa_rejected=tot_rej,
        n_day_roi=tot_day_roi,
        n_night_roi=tot_night_roi,
        n_day_accepted=tot_day_acc,
        n_night_accepted=tot_night_acc,
        n_quality_flag_rejected=tot_qual_rej,
        quality_var=qual_label,
    )


def build_cris_nh3_hour_operator(
    soundings: CrISNH3Soundings,
    *,
    proj: LCCProjection,
    p_mid_3d: np.ndarray,
    nh3_species_idx: int,
    field_source: str = "nr_aconc",
    horizontal: str = "nearest",
    boundary_cells: int = 3,
    rel_repr: float = 0.1,
    abs_floor: float = 0.0,
    weight: float = 1.0,
    evaluate_only: bool = True,
    cris_floor: float = DEFAULT_CRIS_FLOOR_VMR,
    product_name: str = "cris_nh3",
) -> dict[str, Any]:
    """Assemble unpadded sparse COO ``L`` + ``(cris_ln_xa, cris_ak, cris_col_w)`` for one hour.

    Maps model ``NH3`` mixing ratios ``[ppmV]`` (``1e-6 mol/mol per ppmV``) via
    horizontal point sampling and vertical linear-in-``ln(p)`` interpolation ``L``
    onto the ``n_lev`` retrieval levels, ready for :func:`~cmaq_jax.obs.operators.apply_cris_log`.
    """
    pm_3d = np.asarray(p_mid_3d, dtype=np.float64)
    nz, ny, nx = pm_3d.shape
    n_lev = int(soundings.x.shape[1]) if soundings.x.ndim == 2 else DEFAULT_CRIS_N_LEVELS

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
            "cris_ln_xa": np.zeros((0, n_lev), dtype=np.float64),
            "cris_ak": np.zeros((0, n_lev, n_lev), dtype=np.float64),
            "cris_col_w": np.zeros((0, n_lev), dtype=np.float64),
            "cris_floor": float(cris_floor),
            "lat": e_f,
            "lon": e_f,
            "time_utc": e_f,
            "cell_j": e_i,
            "cell_i": e_i,
            "n_pixels": e_i,
            "site_id": np.zeros((0,), dtype=str),
            "product": product_name,
            "species_index": int(nh3_species_idx),
            "field_source": str(field_source),
            "operator_kind": "cris_log",
            "weight": float(weight),
            "evaluate_only": bool(evaluate_only),
            "units": "ln(VMR)",
            "is_surface": False,
        }

    if soundings.lat.size == 0:
        return _empty()

    pw = compute_point_weights(
        proj,
        soundings.lat,
        soundings.lon,
        horizontal=horizontal,
        boundary_cells=boundary_cells,
    )
    acc = pw.obs_indices
    n_acc = int(acc.size)
    if n_acc == 0:
        return _empty()

    counts_per_row = np.bincount(pw.row, minlength=n_acc)
    starts = np.zeros((n_acc + 1,), dtype=np.int64)
    np.cumsum(counts_per_row, out=starts[1:])

    y_list: list[float] = []
    sig_list: list[float] = []
    ln_xa_list: list[np.ndarray] = []
    ak_list: list[np.ndarray] = []
    col_w_list: list[np.ndarray] = []
    lat_list: list[float] = []
    lon_list: list[float] = []
    t_list: list[float] = []
    cj_list: list[int] = []
    ci_list: list[int] = []
    sid_list: list[str] = []

    row_blocks: list[np.ndarray] = []
    fi_blocks: list[np.ndarray] = []
    w_blocks: list[np.ndarray] = []

    k_offsets = np.arange(nz, dtype=np.int32) * (ny * nx)
    ppmv_to_vmr = 1.0e-6
    r_repr2 = float(rel_repr) ** 2
    floor = float(abs_floor)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError(f"CrIS abs_floor must be finite and >= 0, got {abs_floor!r}.")

    out_idx = 0
    for local_o in range(n_acc):
        s0, s1 = int(starts[local_o]), int(starts[local_o + 1])
        if s0 == s1:
            continue
        raw_i = int(acc[local_o])
        parsed = compute_cris_rvmr_weights_and_obs(
            soundings.x[raw_i],
            soundings.xa[raw_i],
            soundings.ak[raw_i],
            soundings.obs_err[raw_i],
            soundings.pressure_pa[raw_i],
        )
        if parsed is None:
            continue
        ln_xa_o, ak_o, col_w_o, y_o, sig_prec_o, valid_lev = parsed
        valid_lev_idx = np.nonzero(valid_lev)[0].astype(np.int32)
        p_ret_valid = soundings.pressure_pa[raw_i, valid_lev]

        for h_idx in range(s0, s1):
            jj = int(pw.j_idx[h_idx])
            ii = int(pw.i_idx[h_idx])
            hw = float(pw.weight[h_idx])
            L_val = build_logp_interp_matrix(
                pm_3d[:, jj, ii],
                p_ret_valid,
                extrapolate="clamp",
            )  # (n_valid, nz)
            nz_r, nz_k = np.nonzero(L_val != 0.0)
            if nz_r.size == 0:
                continue
            lev_indices = valid_lev_idx[nz_r]
            row_ids = (out_idx * n_lev + lev_indices).astype(np.int32)
            fi_ids = (k_offsets[nz_k] + (jj * nx + ii)).astype(np.int32)
            w_vals = (L_val[nz_r, nz_k] * hw * ppmv_to_vmr).astype(np.float64)
            row_blocks.append(row_ids)
            fi_blocks.append(fi_ids)
            w_blocks.append(w_vals)

        y_list.append(y_o)
        sig_list.append(max(floor, float(np.sqrt(sig_prec_o * sig_prec_o + r_repr2))))
        ln_xa_list.append(ln_xa_o)
        ak_list.append(ak_o)
        col_w_list.append(col_w_o)
        lat_list.append(float(soundings.lat[raw_i]))
        lon_list.append(float(soundings.lon[raw_i]))
        t_list.append(float(soundings.time_utc[raw_i]))
        cj_list.append(int(pw.cell_j[local_o]))
        ci_list.append(int(pw.cell_i[local_o]))
        sid_list.append(f"CRIS-{int(soundings.target_id[raw_i])}")
        out_idx += 1

    if out_idx == 0:
        return _empty()

    coo_row = np.concatenate(row_blocks) if row_blocks else np.zeros((0,), dtype=np.int32)
    coo_fi = np.concatenate(fi_blocks) if fi_blocks else np.zeros((0,), dtype=np.int32)
    coo_w = np.concatenate(w_blocks) if w_blocks else np.zeros((0,), dtype=np.float64)

    return {
        "y": np.asarray(y_list, dtype=np.float64),
        "sigma": np.asarray(sig_list, dtype=np.float64),
        "row": coo_row,
        "flat_idx": coo_fi,
        "w": coo_w,
        "offset": np.zeros((out_idx,), dtype=np.float64),
        "cris_ln_xa": np.stack(ln_xa_list, axis=0),
        "cris_ak": np.stack(ak_list, axis=0),
        "cris_col_w": np.stack(col_w_list, axis=0),
        "cris_floor": float(cris_floor),
        "lat": np.asarray(lat_list, dtype=np.float64),
        "lon": np.asarray(lon_list, dtype=np.float64),
        "time_utc": np.asarray(t_list, dtype=np.float64),
        "cell_j": np.asarray(cj_list, dtype=np.int32),
        "cell_i": np.asarray(ci_list, dtype=np.int32),
        "n_pixels": np.ones((out_idx,), dtype=np.int32),
        "site_id": np.asarray(sid_list, dtype=str),
        "product": product_name,
        "species_index": int(nh3_species_idx),
        "field_source": str(field_source),
        "operator_kind": "cris_log",
        "weight": float(weight),
        "evaluate_only": bool(evaluate_only),
        "units": "ln(VMR)",
        "is_surface": False,
    }
