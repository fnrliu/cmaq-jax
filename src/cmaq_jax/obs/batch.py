"""Static-shaped observation operator batches, padding, storage, and manifest validation.

Implements §4.3 of ``docs/dev/OBS_OPERATOR_SPEC.md``:
  - :class:`ObsBatch`: Equinox PyTree holding one product's padded sparse COO
    operator and observation arrays for one hour, with static non-traced metadata.
  - :class:`ObsHourMeta`: CPU-only per-hour diagnostic metadata (lat, lon, UTC
    timestamp, cell indices, pixel count, site IDs) kept off the GPU/JIT path.
  - Padding to uniform ``(n_obs_max, n_nnz_max)`` across all hours in a run so
    JAX/XLA compiles the hourly kernel once.
  - Storage under ``obs_bundle/<product>/hour_XXXX.npz`` plus
    ``obs_bundle/MANIFEST.txt`` and ``obs_bundle/resolved_config.json``, with
    strict compatibility verification against the target model bundle.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..io_cmaq import load_grid_metadata

VALID_FIELD_SOURCES: frozenset[str] = frozenset({"aconc", "nr_aconc", "pm25", "aod_550"})
VALID_OPERATOR_KINDS: frozenset[str] = frozenset({"linear", "point", "aod", "cris_log"})
SUPPORTED_PRODUCT_TYPES: tuple[str, ...] = (
    "surface_aqs",
    "tropomi_no2",
    "tropomi_hcho",
    "cris_nh3",
    "aod",
    "tempo_no2",
    "tempo_hcho",
)
PHASE1_PRODUCT_TYPES: frozenset[str] = frozenset({"surface_aqs", "tropomi_no2"})
IMPLEMENTED_PRODUCT_TYPES: frozenset[str] = frozenset(SUPPORTED_PRODUCT_TYPES)


@dataclass(frozen=True)
class ObsProductConfig:
    """Validated YAML configuration for one entry under ``observations.products:`` (§7)."""

    type: str
    input_dir: Path | None = None
    species: tuple[str, ...] = ()
    horizontal: str = "nearest"
    boundary_cells: int = 3
    qa_min: float = 0.75
    footprint: str = "subsample"
    subsample_n: int = 5
    superobs: bool = True
    surface_handling: str = "stretch"
    weight: float = 1.0
    error: dict[str, Any] = field(default_factory=dict)
    include_non_frm_pm25: bool = False
    drop_qualified: bool = False
    daytime_only: bool = False
    evaluate_only: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ObsProductConfig:
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Each entry in 'observations.products' must be a mapping, got {type(raw).__name__}."
            )
        valid_keys = {
            "type",
            "input_dir",
            "species",
            "horizontal",
            "boundary_cells",
            "qa_min",
            "footprint",
            "subsample_n",
            "superobs",
            "surface_handling",
            "weight",
            "error",
            "include_non_frm_pm25",
            "drop_qualified",
            "daytime_only",
            "evaluate_only",
        }
        norm: dict[str, Any] = {}
        unknown: list[str] = []
        for rk, rv in raw.items():
            k = str(rk).strip().replace("-", "_")
            if k not in valid_keys:
                unknown.append(k)
                continue
            if k in norm:
                raise ValueError(f"Duplicate key {k!r} in observation product config.")
            norm[k] = rv
        if unknown:
            raise ValueError(
                f"Unknown key(s) in observation product config: {sorted(unknown)}. "
                f"Valid keys: {sorted(valid_keys)}."
            )
        if "type" not in norm or not norm["type"]:
            raise ValueError("Observation product entry is missing required key 'type'.")
        ptype = str(norm["type"]).strip().lower()
        if ptype not in SUPPORTED_PRODUCT_TYPES:
            raise ValueError(
                f"Unsupported observation product type {ptype!r}; "
                f"expected one of {SUPPORTED_PRODUCT_TYPES}."
            )

        input_dir = Path(str(norm["input_dir"])).expanduser() if norm.get("input_dir") is not None else None
        sp_raw = norm.get("species", ())
        if isinstance(sp_raw, str):
            sp_tuple = tuple(s.strip().upper() for s in sp_raw.split(",") if s.strip())
        elif isinstance(sp_raw, Sequence):
            sp_tuple = tuple(str(s).strip().upper() for s in sp_raw)
        else:
            raise ValueError(f"observations.products[].species must be a list or string, got {sp_raw!r}.")

        horiz = str(norm.get("horizontal", "nearest")).strip().lower()
        if horiz not in ("nearest", "bilinear"):
            raise ValueError(f"horizontal must be 'nearest' or 'bilinear', got {horiz!r}.")

        buf = norm.get("boundary_cells", 3)
        if isinstance(buf, bool) or int(buf) < 0:
            raise ValueError(f"boundary_cells must be a non-negative integer, got {buf!r}.")

        if ptype == "cris_nh3":
            default_qa = 0.1
        elif ptype in ("tropomi_hcho", "aod"):
            default_qa = 0.5
        else:
            default_qa = 0.75
        qa_min = float(norm.get("qa_min", default_qa))
        if not (0.0 <= qa_min <= 1.0):
            raise ValueError(f"qa_min must be in [0, 1], got {qa_min!r}.")

        fp = str(norm.get("footprint", "subsample")).strip().lower()
        if fp not in ("subsample", "center"):
            raise ValueError(f"footprint must be 'subsample' or 'center', got {fp!r}.")

        sub_n = norm.get("subsample_n", 5)
        if isinstance(sub_n, bool) or int(sub_n) < 1:
            raise ValueError(f"subsample_n must be an integer >= 1, got {sub_n!r}.")

        superobs = norm.get("superobs", True)
        if not isinstance(superobs, bool):
            raise ValueError(f"superobs must be a boolean, got {superobs!r}.")

        sfc_h = str(norm.get("surface_handling", "stretch")).strip().lower()
        if sfc_h not in ("stretch", "clip"):
            raise ValueError(f"surface_handling must be 'stretch' or 'clip', got {sfc_h!r}.")

        weight = float(norm.get("weight", 1.0))
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError(f"weight must be a finite number >= 0, got {weight!r}.")

        err_raw = norm.get("error", {})
        if err_raw is None:
            err_dict: dict[str, Any] = {}
        elif isinstance(err_raw, Mapping):
            err_dict = {str(ek).strip().replace("-", "_"): ev for ek, ev in err_raw.items()}
        else:
            raise ValueError(f"error must be a mapping, got {type(err_raw).__name__}.")

        inc_non_frm = norm.get("include_non_frm_pm25", False)
        if not isinstance(inc_non_frm, bool):
            raise ValueError(f"include_non_frm_pm25 must be a boolean, got {inc_non_frm!r}.")

        drop_q = norm.get("drop_qualified", False)
        if not isinstance(drop_q, bool):
            raise ValueError(f"drop_qualified must be a boolean, got {drop_q!r}.")

        default_daytime = ptype == "cris_nh3"
        daytime_only = norm.get("daytime_only", default_daytime)
        if not isinstance(daytime_only, bool):
            raise ValueError(f"daytime_only must be a boolean, got {daytime_only!r}.")

        default_eval_only = ptype == "cris_nh3"
        evaluate_only = norm.get("evaluate_only", default_eval_only)
        if not isinstance(evaluate_only, bool):
            raise ValueError(f"evaluate_only must be a boolean, got {evaluate_only!r}.")

        return cls(
            type=ptype,
            input_dir=input_dir,
            species=sp_tuple,
            horizontal=horiz,
            boundary_cells=int(buf),
            qa_min=qa_min,
            footprint=fp,
            subsample_n=int(sub_n),
            superobs=superobs,
            surface_handling=sfc_h,
            weight=weight,
            error=err_dict,
            include_non_frm_pm25=inc_non_frm,
            drop_qualified=drop_q,
            daytime_only=daytime_only,
            evaluate_only=evaluate_only,
        )

    def expanded_product_names(self) -> tuple[str, ...]:
        """Return concrete obs_bundle product directory names for this product entry."""
        if self.type == "surface_aqs":
            sp_list = self.species if self.species else ("O3", "NO2", "CO", "SO2", "PM25")
            return tuple(f"surface_aqs_{sp}" for sp in sp_list)
        return (self.type,)


@dataclass(frozen=True)
class ObservationsConfig:
    """Validated YAML-only ``observations:`` block (§7)."""

    obs_bundle_dir: Path
    products: tuple[ObsProductConfig, ...] = ()
    write_obs_equiv: bool = True
    enabled: bool = True
    return_aod_550: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ObservationsConfig:
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Config block 'observations' must be a mapping, got {type(raw).__name__}."
            )
        valid_keys = {"obs_bundle_dir", "products", "write_obs_equiv", "enabled", "return_aod_550"}
        norm: dict[str, Any] = {}
        unknown: list[str] = []
        for rk, rv in raw.items():
            k = str(rk).strip().replace("-", "_")
            if k not in valid_keys:
                unknown.append(k)
                continue
            if k in norm:
                raise ValueError(f"Duplicate key {k!r} in 'observations' config block.")
            norm[k] = rv
        if unknown:
            raise ValueError(
                f"Unknown key(s) in 'observations' config block: {sorted(unknown)}. "
                f"Valid keys: {sorted(valid_keys)}."
            )
        if "obs_bundle_dir" not in norm or norm["obs_bundle_dir"] is None or not str(norm["obs_bundle_dir"]).strip():
            raise ValueError("Config block 'observations' requires 'obs_bundle_dir'.")

        enabled = norm.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"observations.enabled must be a boolean, got {enabled!r}.")

        write_eq = norm.get("write_obs_equiv", True)
        if not isinstance(write_eq, bool):
            raise ValueError(f"observations.write_obs_equiv must be a boolean, got {write_eq!r}.")

        ret_aod = norm.get("return_aod_550", False)
        if not isinstance(ret_aod, bool):
            raise ValueError(f"observations.return_aod_550 must be a boolean, got {ret_aod!r}.")

        prods_raw = norm.get("products", ())
        if prods_raw is None:
            prods_tuple: tuple[ObsProductConfig, ...] = ()
        elif isinstance(prods_raw, Sequence) and not isinstance(prods_raw, (str, bytes)):
            prods_tuple = tuple(ObsProductConfig.from_mapping(item) for item in prods_raw)
        else:
            raise ValueError(
                f"observations.products must be a list of product mappings, got {type(prods_raw).__name__}."
            )

        return cls(
            obs_bundle_dir=Path(str(norm["obs_bundle_dir"])).expanduser(),
            products=prods_tuple,
            write_obs_equiv=write_eq,
            enabled=enabled,
            return_aod_550=ret_aod,
        )

    def resolved_product_names(self) -> tuple[str, ...] | None:
        """Return explicit product names if ``products`` is specified, else ``None`` (load all)."""
        if not self.products:
            return None
        names: list[str] = []
        for p in self.products:
            for nm in p.expanded_product_names():
                if nm not in names:
                    names.append(nm)
        return tuple(names)

    def product_weight_map(self) -> dict[str, float]:
        """Return ``product_name -> cost weight`` mapping for configured products."""
        weights: dict[str, float] = {}
        for p in self.products:
            for nm in p.expanded_product_names():
                weights[nm] = float(p.weight)
        return weights

    def product_evaluate_only_map(self) -> dict[str, bool]:
        """Return ``product_name -> evaluate_only`` mapping for configured products."""
        flags: dict[str, bool] = {}
        for p in self.products:
            for nm in p.expanded_product_names():
                flags[nm] = bool(p.evaluate_only)
        return flags


class ObsBatch(eqx.Module):
    """Static-shaped per-product, per-hour observation operator batch (Equinox PyTree).

    All numerical observation arrays are padded to fixed ``(n_obs_max, n_nnz_max)``
    sizes across the entire run so JIT kernels compile once. Observation arrays are
    constants (never differentiated w.r.t. observations).

    Attributes:
        y: Observed values in the operator's output units, shape ``(n_obs_max,)``.
        sigma: Observation error std dev ``(> 0)``, shape ``(n_obs_max,)``.
            Padded slots store ``1.0`` (never ``0.0``) to prevent ``0/0`` NaNs.
        mask: Boolean validity mask, shape ``(n_obs_max,)`` (``False`` for padding).
        row: COO observation row index in ``[0, n_obs_max)`` (or
            ``[0, n_obs_max * n_lev)`` for ``cris_log``), shape ``(n_nnz_max,)`` int32.
        flat_idx: COO index into flattened ``(nz, ny, nx)`` (or ``(ny, nx)`` for
            2D fields), shape ``(n_nnz_max,)`` int32.
        w: COO sparse operator weights (``0.0`` for padding), shape ``(n_nnz_max,)`` float64.
        offset: Additive constant per observation (e.g. a-priori term), shape ``(n_obs_max,)``.
        cris_ln_xa: Optional CrIS log a-priori profile ``(n_obs_max, n_lev)``.
        cris_ak: Optional CrIS averaging kernel ``(n_obs_max, n_lev, n_lev)`` or ``(n_obs_max, n_lev)``.
        cris_col_w: Optional CrIS level-to-scalar reduction weights ``(n_obs_max, n_lev)``.
        product: Static product identifier (e.g. ``"surface_aqs_O3"``, ``"tropomi_no2"``).
        species_index: Static species index into ``aconc`` or ``nr_aconc`` (``-1`` for
            ``pm25`` / ``aod_550``).
        field_source: Static model field selector (``"aconc"``, ``"nr_aconc"``,
            ``"pm25"``, or ``"aod_550"``).
        operator_kind: Static operator kind (``"linear"``, ``"point"``, ``"aod"``,
            or ``"cris_log"``).
        weight: Static per-product cost weight (default ``1.0``).
        units: Static output units string (e.g. ``"ppbV"``, ``"ug m^-3"``, ``"mol m^-2"``).
        cris_floor: Static positive floor for ``log`` in ``cris_log`` (default ``1e-6``).
    """

    y: jax.Array
    sigma: jax.Array
    mask: jax.Array
    row: jax.Array
    flat_idx: jax.Array
    w: jax.Array
    offset: jax.Array
    cris_ln_xa: jax.Array | None = None
    cris_ak: jax.Array | None = None
    cris_col_w: jax.Array | None = None

    product: str = eqx.field(static=True, default="")
    species_index: int = eqx.field(static=True, default=-1)
    field_source: str = eqx.field(static=True, default="aconc")
    operator_kind: str = eqx.field(static=True, default="linear")
    weight: float = eqx.field(static=True, default=1.0)
    units: str = eqx.field(static=True, default="")
    cris_floor: float = eqx.field(static=True, default=1.0e-6)
    evaluate_only: bool = eqx.field(static=True, default=False)


@dataclass(frozen=True)
class ObsHourMeta:
    """CPU-only diagnostic metadata for one product and hour (never traced on GPU)."""

    lat: np.ndarray        # (n_obs_max,) float64
    lon: np.ndarray        # (n_obs_max,) float64
    time_utc: np.ndarray   # (n_obs_max,) float64 Unix epoch seconds
    cell_j: np.ndarray     # (n_obs_max,) int32
    cell_i: np.ndarray     # (n_obs_max,) int32
    n_pixels: np.ndarray   # (n_obs_max,) int32
    site_id: np.ndarray    # (n_obs_max,) str
    is_surface: bool = False


def pad_obs_batch(
    *,
    y: np.ndarray,
    sigma: np.ndarray,
    row: np.ndarray,
    flat_idx: np.ndarray,
    w: np.ndarray,
    n_obs_max: int,
    n_nnz_max: int,
    product: str,
    species_index: int,
    field_source: str,
    operator_kind: str,
    offset: np.ndarray | None = None,
    weight: float = 1.0,
    units: str = "",
    cris_ln_xa: np.ndarray | None = None,
    cris_ak: np.ndarray | None = None,
    cris_col_w: np.ndarray | None = None,
    cris_floor: float = 1.0e-6,
    evaluate_only: bool = False,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    time_utc: np.ndarray | None = None,
    cell_j: np.ndarray | None = None,
    cell_i: np.ndarray | None = None,
    n_pixels: np.ndarray | None = None,
    site_id: Sequence[str] | np.ndarray | None = None,
    is_surface: bool = False,
    as_jax: bool = True,
) -> tuple[ObsBatch, ObsHourMeta]:
    """Pad variable-length hourly observation arrays to static ``(n_obs_max, n_nnz_max)``.

    Guarantees ``n_obs_max >= 1`` and ``n_nnz_max >= 1`` so empty hours still have
    valid static shapes and safe indices for ``segment_sum``.
    """
    if field_source not in VALID_FIELD_SOURCES:
        raise ValueError(
            f"Unsupported field_source {field_source!r}; expected one of {sorted(VALID_FIELD_SOURCES)}."
        )
    if operator_kind not in VALID_OPERATOR_KINDS:
        raise ValueError(
            f"Unsupported operator_kind {operator_kind!r}; expected one of {sorted(VALID_OPERATOR_KINDS)}."
        )

    y_arr = np.asarray(y, dtype=np.float64).ravel()
    sig_arr = np.asarray(sigma, dtype=np.float64).ravel()
    r_arr = np.asarray(row, dtype=np.int32).ravel()
    fi_arr = np.asarray(flat_idx, dtype=np.int32).ravel()
    w_arr = np.asarray(w, dtype=np.float64).ravel()
    off_arr = (
        np.zeros_like(y_arr)
        if offset is None
        else np.asarray(offset, dtype=np.float64).ravel()
    )

    n_obs = int(y_arr.size)
    n_nnz = int(r_arr.size)
    if sig_arr.size != n_obs or off_arr.size != n_obs:
        raise ValueError(
            f"y ({n_obs}), sigma ({sig_arr.size}), and offset ({off_arr.size}) length mismatch."
        )
    if fi_arr.size != n_nnz or w_arr.size != n_nnz:
        raise ValueError(
            f"row ({n_nnz}), flat_idx ({fi_arr.size}), and w ({w_arr.size}) length mismatch."
        )
    if n_obs > 0 and np.any(sig_arr <= 0.0):
        raise ValueError("Observation error sigma must be strictly > 0 for all real observations.")

    n_o = max(1, int(n_obs_max))
    n_z = max(1, int(n_nnz_max))
    if n_obs > n_o:
        raise ValueError(f"n_obs={n_obs} exceeds n_obs_max={n_o}.")
    if n_nnz > n_z:
        raise ValueError(f"n_nnz={n_nnz} exceeds n_nnz_max={n_z}.")

    y_pad = np.zeros((n_o,), dtype=np.float64)
    sig_pad = np.ones((n_o,), dtype=np.float64)
    mask_pad = np.zeros((n_o,), dtype=np.bool_)
    off_pad = np.zeros((n_o,), dtype=np.float64)
    r_pad = np.zeros((n_z,), dtype=np.int32)
    fi_pad = np.zeros((n_z,), dtype=np.int32)
    w_pad = np.zeros((n_z,), dtype=np.float64)

    if n_obs > 0:
        y_pad[:n_obs] = y_arr
        sig_pad[:n_obs] = sig_arr
        mask_pad[:n_obs] = True
        off_pad[:n_obs] = off_arr
    if n_nnz > 0:
        r_pad[:n_nnz] = r_arr
        fi_pad[:n_nnz] = fi_arr
        w_pad[:n_nnz] = w_arr

    ln_xa_pad: np.ndarray | None = None
    ak_pad: np.ndarray | None = None
    col_w_pad: np.ndarray | None = None
    if cris_ln_xa is not None:
        xa_in = np.asarray(cris_ln_xa, dtype=np.float64)
        n_lev = int(xa_in.shape[1])
        ln_xa_pad = np.zeros((n_o, n_lev), dtype=np.float64)
        if n_obs > 0:
            ln_xa_pad[:n_obs] = xa_in
    if cris_ak is not None:
        ak_in = np.asarray(cris_ak, dtype=np.float64)
        ak_pad = np.zeros((n_o, *ak_in.shape[1:]), dtype=np.float64)
        if n_obs > 0:
            ak_pad[:n_obs] = ak_in
    if cris_col_w is not None:
        cw_in = np.asarray(cris_col_w, dtype=np.float64)
        col_w_pad = np.zeros((n_o, *cw_in.shape[1:]), dtype=np.float64)
        if n_obs > 0:
            col_w_pad[:n_obs] = cw_in

    # CPU-only metadata
    lat_pad = np.full((n_o,), np.nan, dtype=np.float64)
    lon_pad = np.full((n_o,), np.nan, dtype=np.float64)
    time_pad = np.full((n_o,), np.nan, dtype=np.float64)
    cj_pad = np.full((n_o,), -1, dtype=np.int32)
    ci_pad = np.full((n_o,), -1, dtype=np.int32)
    npix_pad = np.zeros((n_o,), dtype=np.int32)
    sid_list = [""] * n_o

    if n_obs > 0:
        if lat is not None:
            lat_pad[:n_obs] = np.asarray(lat, dtype=np.float64).ravel()
        if lon is not None:
            lon_pad[:n_obs] = np.asarray(lon, dtype=np.float64).ravel()
        if time_utc is not None:
            time_pad[:n_obs] = np.asarray(time_utc, dtype=np.float64).ravel()
        if cell_j is not None:
            cj_pad[:n_obs] = np.asarray(cell_j, dtype=np.int32).ravel()
        if cell_i is not None:
            ci_pad[:n_obs] = np.asarray(cell_i, dtype=np.int32).ravel()
        if n_pixels is not None:
            npix_pad[:n_obs] = np.asarray(n_pixels, dtype=np.int32).ravel()
        else:
            npix_pad[:n_obs] = 1
        if site_id is not None:
            for idx, s in enumerate(site_id):
                sid_list[idx] = str(s)

    meta = ObsHourMeta(
        lat=lat_pad,
        lon=lon_pad,
        time_utc=time_pad,
        cell_j=cj_pad,
        cell_i=ci_pad,
        n_pixels=npix_pad,
        site_id=np.asarray(sid_list, dtype=str),
        is_surface=bool(is_surface),
    )

    conv = jnp.asarray if as_jax else np.asarray
    batch = ObsBatch(
        y=conv(y_pad, dtype=jnp.float64 if as_jax else np.float64),
        sigma=conv(sig_pad, dtype=jnp.float64 if as_jax else np.float64),
        mask=conv(mask_pad, dtype=jnp.bool_ if as_jax else np.bool_),
        row=conv(r_pad, dtype=jnp.int32 if as_jax else np.int32),
        flat_idx=conv(fi_pad, dtype=jnp.int32 if as_jax else np.int32),
        w=conv(w_pad, dtype=jnp.float64 if as_jax else np.float64),
        offset=conv(off_pad, dtype=jnp.float64 if as_jax else np.float64),
        cris_ln_xa=(
            conv(ln_xa_pad, dtype=jnp.float64 if as_jax else np.float64)
            if ln_xa_pad is not None
            else None
        ),
        cris_ak=(
            conv(ak_pad, dtype=jnp.float64 if as_jax else np.float64)
            if ak_pad is not None
            else None
        ),
        cris_col_w=(
            conv(col_w_pad, dtype=jnp.float64 if as_jax else np.float64)
            if col_w_pad is not None
            else None
        ),
        product=str(product),
        species_index=int(species_index),
        field_source=str(field_source),
        operator_kind=str(operator_kind),
        weight=float(weight),
        units=str(units),
        cris_floor=float(cris_floor),
        evaluate_only=bool(evaluate_only),
    )
    return batch, meta


def save_obs_hour_npz(
    path: str | Path,
    batch: ObsBatch,
    meta: ObsHourMeta,
    *,
    compress: bool = False,
) -> Path:
    """Save one padded ``(ObsBatch, ObsHourMeta)`` to ``hour_XXXX.npz``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "y": np.asarray(batch.y, dtype=np.float64),
        "sigma": np.asarray(batch.sigma, dtype=np.float64),
        "mask": np.asarray(batch.mask, dtype=np.bool_),
        "row": np.asarray(batch.row, dtype=np.int32),
        "flat_idx": np.asarray(batch.flat_idx, dtype=np.int32),
        "w": np.asarray(batch.w, dtype=np.float64),
        "offset": np.asarray(batch.offset, dtype=np.float64),
        "product": np.asarray(str(batch.product)),
        "species_index": np.asarray(int(batch.species_index), dtype=np.int32),
        "field_source": np.asarray(str(batch.field_source)),
        "operator_kind": np.asarray(str(batch.operator_kind)),
        "weight": np.asarray(float(batch.weight), dtype=np.float64),
        "units": np.asarray(str(batch.units)),
        "cris_floor": np.asarray(float(batch.cris_floor), dtype=np.float64),
        "evaluate_only": np.asarray(bool(batch.evaluate_only), dtype=np.bool_),
        "obs_lat": np.asarray(meta.lat, dtype=np.float64),
        "obs_lon": np.asarray(meta.lon, dtype=np.float64),
        "obs_time_utc": np.asarray(meta.time_utc, dtype=np.float64),
        "obs_cell_j": np.asarray(meta.cell_j, dtype=np.int32),
        "obs_cell_i": np.asarray(meta.cell_i, dtype=np.int32),
        "obs_n_pixels": np.asarray(meta.n_pixels, dtype=np.int32),
        "obs_site_id": np.asarray(meta.site_id, dtype=str),
        "is_surface": np.asarray(bool(meta.is_surface), dtype=np.bool_),
    }
    if batch.cris_ln_xa is not None:
        payload["cris_ln_xa"] = np.asarray(batch.cris_ln_xa, dtype=np.float64)
    if batch.cris_ak is not None:
        payload["cris_ak"] = np.asarray(batch.cris_ak, dtype=np.float64)
    if batch.cris_col_w is not None:
        payload["cris_col_w"] = np.asarray(batch.cris_col_w, dtype=np.float64)
    if compress:
        np.savez_compressed(out, **payload)
    else:
        np.savez(out, **payload)
    return out


def load_obs_hour_npz(
    path: str | Path,
    *,
    weight_override: float | None = None,
    evaluate_only_override: bool | None = None,
    as_jax: bool = True,
) -> tuple[ObsBatch, ObsHourMeta]:
    """Load one padded ``(ObsBatch, ObsHourMeta)`` from ``hour_XXXX.npz``."""
    conv = jnp.asarray if as_jax else np.asarray
    f_dt = jnp.float64 if as_jax else np.float64
    i_dt = jnp.int32 if as_jax else np.int32
    b_dt = jnp.bool_ if as_jax else np.bool_
    with np.load(Path(path)) as d:
        eval_only = (
            bool(evaluate_only_override)
            if evaluate_only_override is not None
            else (bool(d["evaluate_only"].item()) if "evaluate_only" in d else False)
        )
        batch = ObsBatch(
            y=conv(d["y"], dtype=f_dt),
            sigma=conv(d["sigma"], dtype=f_dt),
            mask=conv(d["mask"], dtype=b_dt),
            row=conv(d["row"], dtype=i_dt),
            flat_idx=conv(d["flat_idx"], dtype=i_dt),
            w=conv(d["w"], dtype=f_dt),
            offset=conv(d["offset"], dtype=f_dt),
            cris_ln_xa=conv(d["cris_ln_xa"], dtype=f_dt) if "cris_ln_xa" in d else None,
            cris_ak=conv(d["cris_ak"], dtype=f_dt) if "cris_ak" in d else None,
            cris_col_w=conv(d["cris_col_w"], dtype=f_dt) if "cris_col_w" in d else None,
            product=str(d["product"].item()),
            species_index=int(d["species_index"].item()),
            field_source=str(d["field_source"].item()),
            operator_kind=str(d["operator_kind"].item()),
            weight=float(weight_override) if weight_override is not None else float(d["weight"].item()),
            units=str(d["units"].item()) if "units" in d else "",
            cris_floor=float(d["cris_floor"].item()) if "cris_floor" in d else 1.0e-6,
            evaluate_only=eval_only,
        )
        n_o = int(d["y"].shape[0])
        meta = ObsHourMeta(
            lat=np.asarray(d["obs_lat"], dtype=np.float64) if "obs_lat" in d else np.full((n_o,), np.nan),
            lon=np.asarray(d["obs_lon"], dtype=np.float64) if "obs_lon" in d else np.full((n_o,), np.nan),
            time_utc=(
                np.asarray(d["obs_time_utc"], dtype=np.float64)
                if "obs_time_utc" in d
                else np.full((n_o,), np.nan)
            ),
            cell_j=np.asarray(d["obs_cell_j"], dtype=np.int32) if "obs_cell_j" in d else np.full((n_o,), -1, dtype=np.int32),
            cell_i=np.asarray(d["obs_cell_i"], dtype=np.int32) if "obs_cell_i" in d else np.full((n_o,), -1, dtype=np.int32),
            n_pixels=(
                np.asarray(d["obs_n_pixels"], dtype=np.int32)
                if "obs_n_pixels" in d
                else np.ones((n_o,), dtype=np.int32)
            ),
            site_id=(
                np.asarray(d["obs_site_id"], dtype=str)
                if "obs_site_id" in d
                else np.asarray([""] * n_o, dtype=str)
            ),
            is_surface=bool(d["is_surface"].item()) if "is_surface" in d else False,
        )
    return batch, meta


def compute_manifest_sha256(model_bundle_dir: str | Path) -> str | None:
    """Return SHA-256 hex digest of ``<model_bundle_dir>/BUNDLE_MANIFEST.txt`` if present."""
    manifest = Path(model_bundle_dir) / "BUNDLE_MANIFEST.txt"
    if not manifest.is_file():
        return None
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def write_obs_bundle_manifest(
    obs_bundle_dir: str | Path,
    *,
    model_bundle_dir: str | Path,
    grid_meta: Mapping[str, object],
    grid_shape: tuple[int, int, int],
    n_hours: int,
    products_info: Sequence[Mapping[str, Any]],
    config_file: str | Path | None = None,
    resolved_obs_config: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write ``obs_bundle/MANIFEST.txt`` and ``obs_bundle/resolved_config.json``."""
    out_dir = Path(obs_bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_bundle_dir)
    manifest_sha = compute_manifest_sha256(model_dir)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    gdnam = str(grid_meta.get("gdnam") or "unknown")
    sdate = int(grid_meta.get("sdate") or 0)
    stime = int(grid_meta.get("stime") or 0)
    mech_name = str(grid_meta.get("mech_name") or "unknown")

    resolved_payload: dict[str, Any] = {
        "generated_utc": now_utc,
        "config_file": str(config_file) if config_file is not None else None,
        "model_bundle_dir": str(model_dir.resolve()),
        "model_bundle_manifest_sha256": manifest_sha,
        "grid_name": gdnam,
        "sdate": sdate,
        "stime": stime,
        "n_hours": int(n_hours),
        "grid_shape": [int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])],
        "mech_name": mech_name,
        "satellite_time_matching": "hourly_mean_aconc",
        "products": [dict(p) for p in products_info],
    }
    if resolved_obs_config is not None:
        resolved_payload["observations_config"] = dict(resolved_obs_config)

    resolved_path = out_dir / "resolved_config.json"
    resolved_path.write_text(json.dumps(resolved_payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        "========================================================================",
        "CMAQ-JAX OBSERVATION BUNDLE MANIFEST",
        "========================================================================",
        f"Generated UTC            : {now_utc}",
        f"Config file              : {config_file}",
        f"Obs bundle dir           : {out_dir}",
        f"Model bundle dir         : {model_dir.resolve()}",
        f"Model BUNDLE_MANIFEST    : sha256={manifest_sha or 'absent'}",
        f"Grid name (GDNAM)        : {gdnam}",
        f"Grid shape (nz, ny, nx)  : {tuple(int(v) for v in grid_shape)}",
        f"Mechanism                : {mech_name}",
        f"Start date/time (UTC)    : sdate={sdate}, stime={stime:06d}",
        f"Number of hours          : {int(n_hours)}",
        "Satellite time matching  : hourly-mean ACONC (not instantaneous state at overpass)",
        "",
        "[Products]",
    ]
    for p in products_info:
        pname = p.get("product", "unknown")
        ptype = p.get("type", "unknown")
        counts = p.get("counts_per_hour", [])
        tot = int(sum(int(c) for c in counts))
        n_obs_max = int(p.get("n_obs_max", 0))
        n_nnz_max = int(p.get("n_nnz_max", 0))
        qa_rej = p.get("qa_rejection_fraction")
        qa_str = f", qa_rejected={100.0 * float(qa_rej):.1f}%" if qa_rej is not None else ""
        eval_str = ", evaluate_only=True" if p.get("evaluate_only") else ""
        floor_val = p.get("abs_floor")
        floor_str = f", abs_floor={float(floor_val):g}" if floor_val is not None and float(floor_val) > 0.0 else ""
        prec_var = p.get("precision_var")
        prec_str = f"\n    precision_var={prec_var}" if prec_var else ""
        lines.append(
            f"  - {pname} (type={ptype}, units={p.get('units', '')}): "
            f"total={tot}, n_obs_max={n_obs_max}, n_nnz_max={n_nnz_max}, "
            f"weight={p.get('weight', 1.0)}{eval_str}{floor_str}{qa_str}{prec_str}"
        )
        lines.append(f"    counts_per_hour={list(counts)}")
    lines.append("")

    manifest_path = out_dir / "MANIFEST.txt"
    manifest_path.write_text("\n".join(lines), encoding="utf-8")
    return manifest_path, resolved_path


def validate_obs_bundle_compatibility(
    obs_bundle_dir: str | Path,
    model_bundle_dir: str | Path,
    *,
    expected_n_hours: int | None = None,
    expected_grid_shape: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Verify that an observation bundle matches the target model bundle (§4.3).

    Refuses an obs bundle built for a different model bundle (grid name, ``sdate``,
    ``n_hours``, ``grid_shape``, or ``BUNDLE_MANIFEST.txt`` hash mismatch).

    Returns:
        Parsed ``resolved_config.json`` dictionary from ``obs_bundle_dir``.
    """
    obs_dir = Path(obs_bundle_dir)
    rc_path = obs_dir / "resolved_config.json"
    if not rc_path.is_file():
        raise FileNotFoundError(
            f"Observation bundle metadata missing: {rc_path}. "
            "Run scripts/preprocess_obs.py first."
        )
    obs_meta = json.loads(rc_path.read_text(encoding="utf-8"))
    model_dir = Path(model_bundle_dir)
    grid_meta = load_grid_metadata(model_dir)

    mismatches: list[str] = []

    obs_gdnam = str(obs_meta.get("grid_name") or "unknown")
    mod_gdnam = str(grid_meta.get("gdnam") or "unknown")
    if obs_gdnam != mod_gdnam:
        mismatches.append(f"grid_name: obs={obs_gdnam!r} vs model={mod_gdnam!r}")

    obs_sdate = int(obs_meta.get("sdate") or 0)
    mod_sdate = int(grid_meta.get("sdate") or 0)
    if obs_sdate != mod_sdate:
        mismatches.append(f"sdate: obs={obs_sdate} vs model={mod_sdate}")

    obs_n_hours = int(obs_meta.get("n_hours") or 0)
    if expected_n_hours is not None:
        mod_n_hours = int(expected_n_hours)
    elif "n_hours" in grid_meta and grid_meta["n_hours"] is not None:
        mod_n_hours = int(grid_meta["n_hours"])  # type: ignore[arg-type]
    else:
        hourly_files = list((model_dir / "hourly").glob("hour_*.npz"))
        mod_n_hours = max(0, len(hourly_files) - 1) if len(hourly_files) > 1 else len(hourly_files)
    if mod_n_hours > 0 and obs_n_hours != mod_n_hours:
        mismatches.append(f"n_hours: obs={obs_n_hours} vs model={mod_n_hours}")

    if expected_grid_shape is not None and "grid_shape" in obs_meta:
        obs_shape = tuple(int(v) for v in obs_meta["grid_shape"])
        exp_shape = tuple(int(v) for v in expected_grid_shape)
        if obs_shape != exp_shape:
            mismatches.append(f"grid_shape: obs={obs_shape} vs model={exp_shape}")

    obs_sha = obs_meta.get("model_bundle_manifest_sha256")
    mod_sha = compute_manifest_sha256(model_dir)
    if obs_sha is not None and mod_sha is not None and obs_sha != mod_sha:
        mismatches.append(
            f"BUNDLE_MANIFEST.txt sha256 mismatch: obs={obs_sha[:12]}... vs model={mod_sha[:12]}..."
        )

    if mismatches:
        raise ValueError(
            f"Observation bundle {obs_dir} is incompatible with model bundle {model_dir}: "
            + "; ".join(mismatches)
        )
    return obs_meta


class ObsBundleLoader:
    """Loader for a preprocessed ``obs_bundle`` directory."""

    def __init__(
        self,
        obs_bundle_dir: str | Path,
        *,
        model_bundle_dir: str | Path | None = None,
        products: Sequence[str] | None = None,
        product_weights: Mapping[str, float] | None = None,
        product_evaluate_only: Mapping[str, bool] | None = None,
        expected_n_hours: int | None = None,
        expected_grid_shape: tuple[int, int, int] | None = None,
    ) -> None:
        self.obs_bundle_dir = Path(obs_bundle_dir)
        if model_bundle_dir is not None:
            self.metadata = validate_obs_bundle_compatibility(
                self.obs_bundle_dir,
                model_bundle_dir,
                expected_n_hours=expected_n_hours,
                expected_grid_shape=expected_grid_shape,
            )
        else:
            rc_path = self.obs_bundle_dir / "resolved_config.json"
            if not rc_path.is_file():
                raise FileNotFoundError(f"Observation bundle metadata missing: {rc_path}")
            self.metadata = json.loads(rc_path.read_text(encoding="utf-8"))

        available = [str(p["product"]) for p in self.metadata.get("products", [])]
        if products is not None:
            requested = [str(p) for p in products]
            missing = [p for p in requested if p not in available]
            if missing:
                raise ValueError(
                    f"Requested observation product(s) {missing} not found in "
                    f"{self.obs_bundle_dir} (available: {available})."
                )
            self.products: tuple[str, ...] = tuple(requested)
        else:
            self.products = tuple(available)

        self.product_weights: dict[str, float] = (
            {str(k): float(v) for k, v in product_weights.items()}
            if product_weights is not None
            else {}
        )
        self.product_evaluate_only: dict[str, bool] = (
            {str(k): bool(v) for k, v in product_evaluate_only.items()}
            if product_evaluate_only is not None
            else {}
        )
        self.n_hours: int = int(self.metadata.get("n_hours", 0))

    @property
    def requires_aod_550(self) -> bool:
        """Return ``True`` if any configured product reads ``field_source == 'aod_550'``."""
        if not self.products or self.n_hours <= 0:
            return False
        for prod in self.products:
            with np.load(self._hour_path(prod, 0)) as d:
                if str(d["field_source"].item()) == "aod_550":
                    return True
        return False

    def _hour_path(self, product: str, hour_idx: int) -> Path:
        p = self.obs_bundle_dir / product / f"hour_{int(hour_idx):04d}.npz"
        if not p.is_file():
            raise FileNotFoundError(
                f"Observation batch file missing for product={product!r}, hour={hour_idx}: {p}"
            )
        return p

    def load_hour_with_meta(
        self,
        hour_idx: int,
        *,
        as_jax: bool = True,
    ) -> tuple[tuple[ObsBatch, ...], tuple[ObsHourMeta, ...]]:
        """Load all configured products for ``hour_idx`` as ``(batches, metas)``."""
        batches: list[ObsBatch] = []
        metas: list[ObsHourMeta] = []
        for prod in self.products:
            w_ovr = self.product_weights.get(prod)
            eval_ovr = self.product_evaluate_only.get(prod)
            b, m = load_obs_hour_npz(
                self._hour_path(prod, hour_idx),
                weight_override=w_ovr,
                evaluate_only_override=eval_ovr,
                as_jax=as_jax,
            )
            batches.append(b)
            metas.append(m)
        return tuple(batches), tuple(metas)

    def load_hour_batches(self, hour_idx: int, *, as_jax: bool = True) -> tuple[ObsBatch, ...]:
        """Load only the JAX-ready ``ObsBatch`` tuple for ``hour_idx``."""
        batches, _ = self.load_hour_with_meta(hour_idx, as_jax=as_jax)
        return batches
