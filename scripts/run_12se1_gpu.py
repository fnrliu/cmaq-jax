#!/usr/bin/env python3
"""GPU benchmark and sensitivity runner for CMAQ-JAX ``12SE1`` hourly bundles.

Streams a preprocessed ``12SE1`` bundle (:class:`HourlyBundleLoader`) on A100 GPU
(or CPU for dry-run tests) in ``float64`` using memory-bounded chunking
(``chem_chunk_size``, ``aero_chunk_z``, ``phot_chunk_y``) and per-operator
rematerialization.

Supported ``--mode`` values:
  - ``forward``: Streams ``run_3d_hour`` (default ``dt_sec=300 s``, 12 steps/hr),
    writes hourly ``ACONC`` + offline ``AELMO`` + full ``DRYDEP`` ``.npz`` files,
    writes a ``float64`` restart checkpoint every ``--restart-every`` hours (default 24h),
    and logs cold compile time, per-hour wall time, and peak GPU VRAM.
  - ``adjoint``: 1st-order reverse-mode sensitivities via host-offloaded
    :func:`run_hourly_adjoint` w.r.t. per-hour emission scaling controls.
  - ``ddm``: 1st-order forward-mode DDM (``jax.jvp``) streamed hour-by-hour
    with zero trajectory stacking.
  - ``hddm``: 2nd-order forward-mode HDDM (``jax.jvp(jax.jvp(...))``) streamed
    hour-by-hour with zero trajectory stacking.
  - ``hvp``: 2nd-order reverse-mode Hessian-vector product via host-offloaded
    :func:`run_hourly_hvp`.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import time
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from cmaq_jax.aelmo import compute_aelmo, save_aconc_and_aelmo_npz
from cmaq_jax.aero import build_aero_mech_map, compute_pm25
from cmaq_jax.aq_data import build_aq_data_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import parse_args_with_config, save_resolved_config
from cmaq_jax.driver_3d import (
    Grid3D,
    HourlyStepOutput,
    Met3D,
    State3D,
    _atomic_write_json,
    _normalize_state3d,
    _save_state3d_npz_atomic,
    cast_state3d_for_precision,
    run_3d_hour,
    run_hourly_adjoint,
    run_hourly_hvp,
)
from cmaq_jax.io_cmaq import (
    HourlyBundleLoader,
    load_bundle_mech_name,
    load_init_state_bundle,
    load_init_state_metadata,
    save_init_state_bundle,
)
from cmaq_jax.mechanisms import (
    DEFAULT_MECHANISM,
    SUPPORTED_MECHANISMS,
    get_mechanism_spec,
    normalize_mechanism_name,
)
from cmaq_jax.phot_data import load_csqy_data, load_optics_data
from cmaq_jax.solvers.ros3 import ROS3Config


def _fingerprint_arrays(arrays: Sequence[object]) -> str:
    """Return a deterministic SHA-256 hex digest over a sequence of array-like leaves."""
    h = hashlib.sha256()
    for arr in arrays:
        if arr is None:
            h.update(b"<None>")
            continue
        np_arr = np.ascontiguousarray(np.asarray(arr))
        h.update(str(np_arr.dtype).encode("utf-8"))
        h.update(repr(np_arr.shape).encode("utf-8"))
        h.update(np_arr.tobytes())
    return h.hexdigest()


def _fingerprint_state3d(state: State3D) -> str:
    """Return a deterministic SHA-256 hex digest for a ``State3D`` pytree."""
    leaves = jax.tree_util.tree_leaves(state)
    return _fingerprint_arrays(leaves)


def _fingerprint_bundle(bundle_dir: str | Path) -> str:
    """Return a fast, content-sensitive SHA-256 fingerprint for a preprocessed bundle."""
    bdir = Path(bundle_dir)
    h = hashlib.sha256()
    for rel in ("grid.npz", "init_state.npz"):
        p = bdir / rel
        h.update(rel.encode("utf-8"))
        if p.is_file():
            h.update(p.read_bytes())
    hourly_dir = bdir / "hourly"
    if hourly_dir.is_dir():
        for hp in sorted(hourly_dir.glob("hour_*.npz")):
            st = hp.stat()
            h.update(hp.name.encode("utf-8"))
            h.update(str(st.st_size).encode("utf-8"))
            with hp.open("rb") as f:
                head = f.read(65536)
                h.update(head)
                if st.st_size > 65536:
                    f.seek(max(0, st.st_size - 65536))
                    h.update(f.read(65536))
    return h.hexdigest()


def _peak_vram_gb() -> float | None:
    """Return peak device memory in GB on GPU/TPU, or ``None`` on CPU."""
    try:
        dev = jax.devices()[0]
        if dev.platform == "cpu":
            return None
        stats = dev.memory_stats()
        if stats and "peak_bytes_in_use" in stats:
            return float(stats["peak_bytes_in_use"]) / 1.0e9
    except Exception:
        pass
    return None


def _apply_layer_scale_3d4d(
    arr: jax.Array,
    scale_k: jax.Array,
    idx: int,
    layer_mode: str,
) -> jax.Array:
    """Scale a single species in a 3D ``(ny, nx, n_spc)`` or 4D ``(lays, ny, nx, n_spc)`` array."""
    if arr.ndim == 3:
        if layer_mode == "elevated":
            return arr
        return arr.at[..., idx].multiply(scale_k)
    if layer_mode == "all":
        return arr.at[..., idx].multiply(scale_k)
    if layer_mode == "surface":
        return arr.at[0, ..., idx].multiply(scale_k)
    if layer_mode == "elevated":
        if arr.shape[0] <= 1:
            return arr
        return arr.at[1:, ..., idx].multiply(scale_k)
    raise ValueError(f"Unsupported emis_layer_mode {layer_mode!r}.")


def _apply_layer_scale_aero(
    mass: jax.Array,
    scale_k: jax.Array,
    idx: int,
    layer_mode: str,
) -> jax.Array:
    """Scale aerosol mass ``(ny, nx, n_aerospc, 3)`` or ``(lays, ny, nx, n_aerospc, 3)``.

    ``idx == -2`` scales all aerosol species; ``idx >= 0`` scales a single bulk species.
    """
    if mass.ndim == 4:
        if layer_mode == "elevated":
            return mass
        if idx == -2:
            return mass * scale_k[..., None, None]
        return mass.at[..., idx, :].multiply(scale_k[..., None])
    if layer_mode == "all":
        if idx == -2:
            return mass * scale_k[..., None, None]
        return mass.at[..., idx, :].multiply(scale_k[..., None])
    if layer_mode == "surface":
        if idx == -2:
            return mass.at[0].multiply(scale_k[..., None, None])
        return mass.at[0, ..., idx, :].multiply(scale_k[..., None])
    if layer_mode == "elevated":
        if mass.shape[0] <= 1:
            return mass
        if idx == -2:
            return mass.at[1:].multiply(scale_k[..., None, None])
        return mass.at[1:, ..., idx, :].multiply(scale_k[..., None])
    raise ValueError(f"Unsupported emis_layer_mode {layer_mode!r}.")


def _scale_met_emissions(
    met: Met3D,
    scale: jax.Array,
    ctrl_gas_idx: Sequence[int],
    ctrl_nr_idx: Sequence[int],
    ctrl_aero_idx: Sequence[int] | None = None,
    *,
    scale_aero_moments: bool = True,
    emis_layer_mode: str = "all",
) -> Met3D:
    """Scale selected gas, NR, and/or aerosol emission species by differentiable control ``scale``.

    Args:
        met: Single-hour 3D meteorological and emissions container with
            ``met.emis: (ny, nx, n_spc)`` or ``(lays, ny, nx, n_spc)`` ``[ppmV s^-1]``,
            optional ``met.nr_emis``, and optional ``met.aero_emis``.
        scale: Emission scaling factors, either domain-uniform ``(n_ctrl,)`` or
            spatially resolved ``(ny, nx, n_ctrl)`` ``[dimensionless]``.
        ctrl_gas_idx: Mechanism gas species indices per control (``-1`` if none).
        ctrl_nr_idx: Mechanism NR species indices per control (``-1`` if none).
        ctrl_aero_idx: Optional ``aero_table`` species indices per control
            (``-1`` if none, ``-2`` for ``AERO_ALL``).
        scale_aero_moments: If ``True`` (default), proportionally scale
            ``aero_emis.num`` and ``aero_emis.srf`` by the per-mode mass ratio.
        emis_layer_mode: One of ``"all"``, ``"surface"`` (layer 0 only), or
            ``"elevated"`` (layers ``1:`` only).

    Returns:
        Updated :class:`Met3D` with scaled emissions (same shapes/units).
    """
    emis = met.emis
    nr_emis = met.nr_emis
    aero_emis = met.aero_emis
    aero_idx_seq = ctrl_aero_idx if ctrl_aero_idx is not None else (-1,) * len(ctrl_gas_idx)

    aero_mass_before = aero_emis.mass if aero_emis is not None else None
    aero_mass = aero_mass_before

    for k, (gi, ni, ai) in enumerate(zip(ctrl_gas_idx, ctrl_nr_idx, aero_idx_seq)):
        s_k = scale[..., k]
        if gi >= 0:
            emis = _apply_layer_scale_3d4d(emis, s_k, gi, emis_layer_mode)
        if ni >= 0 and nr_emis is not None:
            nr_emis = _apply_layer_scale_3d4d(nr_emis, s_k, ni, emis_layer_mode)
        if (ai >= 0 or ai == -2) and aero_mass is not None:
            aero_mass = _apply_layer_scale_aero(aero_mass, s_k, ai, emis_layer_mode)

    if aero_emis is not None and aero_mass is not aero_mass_before:
        if scale_aero_moments:
            m_before = jnp.sum(aero_mass_before, axis=-2)
            m_after = jnp.sum(aero_mass, axis=-2)
            ratio = jnp.where(m_before > 0.0, m_after / jnp.maximum(m_before, 1.0e-30), 1.0)
            aero_emis = dataclasses.replace(
                aero_emis,
                mass=aero_mass,
                num=aero_emis.num * ratio,
                srf=aero_emis.srf * ratio,
            )
        else:
            aero_emis = dataclasses.replace(aero_emis, mass=aero_mass)

    return dataclasses.replace(met, emis=emis, nr_emis=nr_emis, aero_emis=aero_emis)


def _build_receptor_mask(
    ny: int,
    nx: int,
    receptor_y: int | None,
    receptor_x: int | None,
    receptor_radius: int,
) -> tuple[np.ndarray, dict[str, int] | None]:
    """Construct normalized 2D surface receptor weights ``(ny, nx)`` ``[dimensionless]``.

    When both ``receptor_y`` and ``receptor_x`` are ``None``, returns uniform
    domain-average weights ``1 / (ny * nx)``. Otherwise returns uniform weights
    over the clamped square box ``[y-r : y+r+1, x-r : x+r+1]`` summing to ``1.0``.
    """
    if receptor_y is None and receptor_x is None:
        return np.full((ny, nx), 1.0 / float(ny * nx), dtype=np.float64), None
    if receptor_y is None or receptor_x is None:
        raise ValueError("Specify both --receptor-y and --receptor-x together.")
    if not (0 <= receptor_y < ny):
        raise ValueError(f"--receptor-y {receptor_y} out of range [0, {ny - 1}].")
    if not (0 <= receptor_x < nx):
        raise ValueError(f"--receptor-x {receptor_x} out of range [0, {nx - 1}].")
    if receptor_radius < 0:
        raise ValueError(f"--receptor-radius must be >= 0, got {receptor_radius}.")

    y0 = max(0, receptor_y - receptor_radius)
    y1 = min(ny, receptor_y + receptor_radius + 1)
    x0 = max(0, receptor_x - receptor_radius)
    x1 = min(nx, receptor_x + receptor_radius + 1)
    n_cells = (y1 - y0) * (x1 - x0)

    mask = np.zeros((ny, nx), dtype=np.float64)
    mask[y0:y1, x0:x1] = 1.0 / float(n_cells)
    meta = {
        "y": int(receptor_y),
        "x": int(receptor_x),
        "radius": int(receptor_radius),
        "y0": int(y0),
        "y1": int(y1),
        "x0": int(x0),
        "x1": int(x1),
        "n_cells": int(n_cells),
    }
    return mask, meta


def _parse_objective_hours(
    spec: str | None,
    start_hour: int,
    n_hours: int,
) -> tuple[np.ndarray, list[int]]:
    """Parse ``--objective-hours START:END`` in absolute bundle hour indices.

    Args:
        spec: Half-open ``"START:END"`` string in absolute bundle hours (matching
            ``--start-hour``), or ``None`` to average equally across all run hours.
        start_hour: First absolute bundle hour index executed in this run.
        n_hours: Number of consecutive hours executed in this run.

    Returns:
        Tuple ``(hour_weights, active_hours)`` where ``hour_weights`` has shape
        ``(n_hours,)`` ``[dimensionless]`` summing to ``1.0`` and ``active_hours``
        lists the active absolute bundle hour indices.
    """
    run_hours = [start_hour + o for o in range(n_hours)]
    if spec is None:
        return np.full((n_hours,), 1.0 / float(n_hours), dtype=np.float64), run_hours

    parts = spec.split(":")
    if len(parts) != 2:
        raise ValueError(
            f"--objective-hours must have format 'START:END' (half-open), got {spec!r}."
        )
    try:
        obj_start = int(parts[0].strip())
        obj_end = int(parts[1].strip())
    except ValueError as exc:
        raise ValueError(
            f"--objective-hours bounds must be integers, got {spec!r}."
        ) from exc
    if obj_start >= obj_end:
        raise ValueError(
            f"--objective-hours requires START < END, got {obj_start}:{obj_end}."
        )

    active = np.array([(obj_start <= h < obj_end) for h in run_hours], dtype=bool)
    n_active = int(np.sum(active))
    if n_active == 0:
        raise ValueError(
            f"--objective-hours {spec!r} does not overlap executed bundle hours "
            f"[{start_hour}, {start_hour + n_hours})."
        )
    weights = active.astype(np.float64) / float(n_active)
    active_hours = [h for h, is_on in zip(run_hours, active) if is_on]
    return weights, active_hours


def _load_npy_or_npz_array(path: Path, preferred_keys: Sequence[str]) -> np.ndarray:
    """Load a numeric ``float64`` NumPy array from ``.npy`` or ``.npz``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Array file not found: {p}")
    if p.suffix.lower() == ".npy":
        return np.asarray(np.load(p), dtype=np.float64)
    with np.load(p) as data:
        for k in preferred_keys:
            if k in data:
                return np.asarray(data[k], dtype=np.float64)
        if len(data.files) == 1:
            return np.asarray(data[data.files[0]], dtype=np.float64)
        raise ValueError(
            f"Cannot select array from {p}; expected one of {list(preferred_keys)} "
            f"or a single-array .npz, found keys {list(data.files)}."
        )


def _parse_tangent_weights(
    spec: str | None,
    ctrl_names: Sequence[str],
) -> np.ndarray:
    """Parse ``--tangent-weights SPEC`` (e.g. ``NO:-0.2,NO2:-0.2``).

    When ``spec is None``, returns all ``1.0`` (backward-compatible default).
    When ``spec`` is provided, omitted control species default to ``0.0``.
    """
    n_ctrl = len(ctrl_names)
    if spec is None:
        return np.ones((n_ctrl,), dtype=np.float64)
    items = [item.strip() for item in spec.split(",") if item.strip()]
    if not items:
        raise ValueError("--tangent-weights cannot be empty when specified.")
    name_to_idx = {name: i for i, name in enumerate(ctrl_names)}
    weights = np.zeros((n_ctrl,), dtype=np.float64)
    for item in items:
        if ":" not in item:
            raise ValueError(
                f"--tangent-weights entries must have format 'SPEC:VAL', got {item!r}."
            )
        raw_name, raw_val = item.split(":", 1)
        sp_name = raw_name.strip().upper()
        if sp_name not in name_to_idx:
            raise ValueError(
                f"Tangent species {sp_name!r} not in --ctrl-species {list(ctrl_names)}."
            )
        try:
            val = float(raw_val.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric weight in --tangent-weights {item!r}."
            ) from exc
        weights[name_to_idx[sp_name]] = val
    return weights


def _parse_tangent_hours(
    spec: str | None,
    start_hour: int,
    n_hours: int,
) -> np.ndarray:
    """Parse ``--tangent-hours SPEC`` into a binary ``(n_hours,)`` mask ``[dimensionless]``.

    Supports half-open ``START:END`` ranges and/or comma-separated integer hours
    in absolute bundle hour indices (e.g. ``'15:23'`` or ``'0,2:4'``).
    """
    if spec is None:
        return np.ones((n_hours,), dtype=np.float64)
    run_hours = [start_hour + o for o in range(n_hours)]
    active = np.zeros((n_hours,), dtype=bool)
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("--tangent-hours cannot be empty when specified.")
    for part in parts:
        if ":" in part:
            bounds = part.split(":")
            if len(bounds) != 2:
                raise ValueError(
                    f"--tangent-hours range must have format 'START:END', got {part!r}."
                )
            try:
                t_start = int(bounds[0].strip())
                t_end = int(bounds[1].strip())
            except ValueError as exc:
                raise ValueError(
                    f"--tangent-hours bounds must be integers, got {part!r}."
                ) from exc
            if t_start >= t_end:
                raise ValueError(
                    f"--tangent-hours requires START < END, got {t_start}:{t_end}."
                )
            active |= np.array([(t_start <= h < t_end) for h in run_hours], dtype=bool)
        else:
            try:
                h_single = int(part)
            except ValueError as exc:
                raise ValueError(
                    f"--tangent-hours entry must be integer or 'START:END', got {part!r}."
                ) from exc
            active |= np.array([h == h_single for h in run_hours], dtype=bool)
    if not np.any(active):
        raise ValueError(
            f"--tangent-hours {spec!r} does not overlap executed bundle hours "
            f"[{start_hour}, {start_hour + n_hours})."
        )
    return active.astype(np.float64)


def _build_hour_tangents(
    *,
    n_hours: int,
    ny: int,
    nx: int,
    ctrl_names: Sequence[str],
    spatial_controls: bool,
    start_hour: int,
    tangent_weights_spec: str | None,
    tangent_hours_spec: str | None,
    tangent_mask_path: Path | None,
    tangent_file_path: Path | None,
) -> np.ndarray:
    """Construct static-shaped ``(n_hours, *ctrl_shape)`` ``float64`` tangent array."""
    n_ctrl = len(ctrl_names)
    ctrl_shape = (ny, nx, n_ctrl) if spatial_controls else (n_ctrl,)
    base_w = _parse_tangent_weights(tangent_weights_spec, ctrl_names)
    hr_w = _parse_tangent_hours(tangent_hours_spec, start_hour, n_hours)

    tangents = np.broadcast_to(base_w, (n_hours,) + ctrl_shape).copy()
    tangents *= hr_w.reshape((n_hours,) + (1,) * len(ctrl_shape))

    if tangent_mask_path is not None:
        if not spatial_controls:
            raise ValueError("--tangent-mask requires --spatial-controls.")
        mask = _load_npy_or_npz_array(
            tangent_mask_path, ("mask", "tangent_mask", "receptor_mask")
        )
        if mask.shape != (ny, nx):
            raise ValueError(
                f"--tangent-mask shape {mask.shape} does not match grid (ny={ny}, nx={nx})."
            )
        tangents *= mask[None, :, :, None]

    if tangent_file_path is not None:
        tf = _load_npy_or_npz_array(
            tangent_file_path, ("hour_tangents", "tangent", "mask", "tangent_mask")
        )
        if tf.shape == (ny, nx):
            if not spatial_controls:
                raise ValueError(
                    f"--tangent-file {tangent_file_path} has 2D shape {(ny, nx)}, "
                    "which requires --spatial-controls."
                )
            tangents *= tf[None, :, :, None]
        elif tf.shape == ctrl_shape:
            tangents *= tf[None, ...]
        elif tf.shape == (n_hours,) + ctrl_shape:
            tangents *= tf
        else:
            raise ValueError(
                f"--tangent-file shape {tf.shape} incompatible with expected "
                f"{(n_hours,) + ctrl_shape}, {ctrl_shape}, or {(ny, nx)}."
            )
    return tangents


def _load_state0_tangent(
    path: Path,
    state0: State3D,
    *,
    zero_template: State3D,
) -> State3D:
    """Load initial-state tangent overrides from ``.npz`` into ``zero_template``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"--state0-tangent file not found: {p}")
    t1_dtype = state0.conc.dtype
    with np.load(p) as data:
        st_dot = zero_template
        if "conc" in data:
            arr = np.asarray(data["conc"], dtype=np.float64)
            if arr.shape != state0.conc.shape:
                raise ValueError(
                    f"--state0-tangent 'conc' shape {arr.shape} != state0.conc {state0.conc.shape}."
                )
            st_dot = dataclasses.replace(st_dot, conc=jnp.asarray(arr, dtype=t1_dtype))
        if "nr_conc" in data and state0.nr_conc is not None:
            arr = np.asarray(data["nr_conc"], dtype=np.float64)
            if arr.shape != state0.nr_conc.shape:
                raise ValueError(
                    f"--state0-tangent 'nr_conc' shape {arr.shape} != state0.nr_conc {state0.nr_conc.shape}."
                )
            st_dot = dataclasses.replace(st_dot, nr_conc=jnp.asarray(arr, dtype=t1_dtype))
        if state0.aero is not None and any(
            k in data for k in ("aero_mass", "aero_num", "aero_srf")
        ):
            aero_dot = st_dot.aero
            assert aero_dot is not None
            if "aero_mass" in data:
                arr = np.asarray(data["aero_mass"], dtype=np.float64)
                if arr.shape != state0.aero.mass.shape:
                    raise ValueError(
                        f"--state0-tangent 'aero_mass' shape {arr.shape} != {state0.aero.mass.shape}."
                    )
                aero_dot = dataclasses.replace(aero_dot, mass=jnp.asarray(arr, dtype=t1_dtype))
            if "aero_num" in data:
                arr = np.asarray(data["aero_num"], dtype=np.float64)
                if arr.shape != state0.aero.num.shape:
                    raise ValueError(
                        f"--state0-tangent 'aero_num' shape {arr.shape} != {state0.aero.num.shape}."
                    )
                aero_dot = dataclasses.replace(aero_dot, num=jnp.asarray(arr, dtype=t1_dtype))
            if "aero_srf" in data:
                arr = np.asarray(data["aero_srf"], dtype=np.float64)
                if arr.shape != state0.aero.srf.shape:
                    raise ValueError(
                        f"--state0-tangent 'aero_srf' shape {arr.shape} != {state0.aero.srf.shape}."
                    )
                aero_dot = dataclasses.replace(aero_dot, srf=jnp.asarray(arr, dtype=t1_dtype))
            st_dot = dataclasses.replace(st_dot, aero=aero_dot)
    return st_dot


def _parse_vertical_weights(
    vertical_layer: int | None,
    vertical_weights_spec: str | None,
    nz: int,
    ny: int,
    nx: int,
) -> tuple[np.ndarray, dict[str, object] | None]:
    """Build vertical weights ``(nz,)`` or ``(nz, ny, nx)`` ``[dimensionless]``."""
    if vertical_layer is not None and vertical_weights_spec is not None:
        raise ValueError("Specify at most one of --vertical-layer or --vertical-weights.")
    if vertical_layer is not None:
        if not (0 <= vertical_layer < nz):
            raise ValueError(f"--vertical-layer {vertical_layer} out of range [0, {nz - 1}].")
        vw = np.zeros((nz,), dtype=np.float64)
        vw[vertical_layer] = 1.0
        return vw, {"mode": "layer", "layer": int(vertical_layer)}
    if vertical_weights_spec is not None:
        p = Path(vertical_weights_spec)
        if p.is_file():
            if p.suffix.lower() in (".npy", ".npz"):
                vw = _load_npy_or_npz_array(p, ("vertical_weights", "weights", "ak"))
            else:
                txt = p.read_text().replace("\n", ",")
                vals = [float(x.strip()) for x in txt.split(",") if x.strip()]
                vw = np.asarray(vals, dtype=np.float64)
        else:
            try:
                vals = [float(x.strip()) for x in vertical_weights_spec.split(",") if x.strip()]
            except ValueError as exc:
                raise ValueError(
                    f"--vertical-weights {vertical_weights_spec!r} is neither an existing file "
                    "nor a comma-separated list of floats."
                ) from exc
            vw = np.asarray(vals, dtype=np.float64)
        if vw.shape not in ((nz,), (nz, ny, nx)):
            raise ValueError(
                f"--vertical-weights shape {vw.shape} must be ({nz},) or ({nz}, {ny}, {nx})."
            )
        return vw, {"mode": "weights", "shape": list(vw.shape)}
    vw = np.zeros((nz,), dtype=np.float64)
    vw[0] = 1.0
    return vw, None


def _compute_objective(
    hr_out: HourlyStepOutput,
    *,
    objective: str,
    o3_idx: int,
    aero_table,
    receptor_mask: jax.Array,
    weights_3d: jax.Array | None = None,
    obj_gas_idx: Sequence[int] = (),
    obj_nr_idx: Sequence[int] = (),
    obj_aero_idx: Sequence[int] = (),
    obj_include_pm25: bool = False,
) -> jax.Array:
    """Differentiable scalar objective for sensitivity modes.

    Args:
        hr_out: Hourly step output with ``aconc: (nz, ny, nx, n_spc)`` ``[ppmV]``,
            optional ``nr_aconc``, ``aero_aconc``, ``ddep_hour``, and ``wdep_hour``.
        objective: One of ``"o3"`` ``[ppbV]``, ``"pm25"`` ``[ug m^-3]``,
            ``"o3_pm25"`` (sum), ``"species"``, ``"ddep"``, or ``"wdep"``.
        o3_idx: Mechanism species index for ``O3``.
        aero_table: CMAQ aerosol table for ``compute_pm25``.
        receptor_mask: Normalized surface receptor weights ``(ny, nx)``
            ``[dimensionless]`` summing to ``1.0``.
        weights_3d: Optional 3D receptor * vertical weights ``(nz, ny, nx)``.
            Defaults to surface layer 0 with ``receptor_mask``.
        obj_gas_idx: Gas species indices for ``species``/``ddep``/``wdep``.
        obj_nr_idx: NR species indices for ``species``/``ddep``/``wdep``.
        obj_aero_idx: Aerosol bulk species indices for ``species``/``ddep``/``wdep``.
        obj_include_pm25: If ``True`` in ``species`` mode, include ``compute_pm25``.

    Returns:
        Scalar receptor-averaged objective ``()``.
    """
    if weights_3d is None:
        w3 = jnp.zeros(hr_out.aconc.shape[:3], dtype=jnp.float64).at[0].set(
            jnp.asarray(receptor_mask, dtype=jnp.float64)
        )
    else:
        w3 = jnp.asarray(weights_3d, dtype=jnp.float64)

    if objective in ("o3", "pm25", "o3_pm25"):
        o3_val = jnp.sum(jnp.asarray(hr_out.aconc[:, :, :, o3_idx], dtype=jnp.float64) * w3) * 1.0e3  # [ppbV]
        if hr_out.aero_aconc is not None:
            pm25_val = jnp.sum(jnp.asarray(compute_pm25(aero_table, hr_out.aero_aconc), dtype=jnp.float64) * w3)  # [ug m^-3]
        else:
            pm25_val = jnp.asarray(0.0, dtype=jnp.float64)
        if objective == "o3":
            return o3_val
        if objective == "pm25":
            return pm25_val
        return o3_val + pm25_val

    if objective == "species":
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for gi in obj_gas_idx:
            total = total + jnp.sum(jnp.asarray(hr_out.aconc[:, :, :, gi], dtype=jnp.float64) * w3) * 1.0e3  # [ppbV]
        if hr_out.nr_aconc is not None:
            for ni in obj_nr_idx:
                total = total + jnp.sum(jnp.asarray(hr_out.nr_aconc[:, :, :, ni], dtype=jnp.float64) * w3) * 1.0e3  # [ppbV]
        if hr_out.aero_aconc is not None:
            for ai in obj_aero_idx:
                total = total + jnp.sum(
                    jnp.sum(jnp.asarray(hr_out.aero_aconc.mass[:, :, :, ai, :], dtype=jnp.float64), axis=-1) * w3
                )
            if obj_include_pm25:
                total = total + jnp.sum(jnp.asarray(compute_pm25(aero_table, hr_out.aero_aconc), dtype=jnp.float64) * w3)
        return total

    if objective == "ddep":
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for gi in obj_gas_idx:
            total = total + jnp.sum(hr_out.ddep_hour[:, :, gi] * receptor_mask)
        if hr_out.nr_ddep_hour is not None:
            for ni in obj_nr_idx:
                total = total + jnp.sum(hr_out.nr_ddep_hour[:, :, ni] * receptor_mask)
        if hr_out.aero_ddep_hour is not None:
            for ai in obj_aero_idx:
                total = total + jnp.sum(
                    jnp.sum(hr_out.aero_ddep_hour.mass[:, :, ai, :], axis=-1) * receptor_mask
                )
        return total

    if objective == "wdep":
        total = jnp.asarray(0.0, dtype=jnp.float64)
        if hr_out.wdep_hour is not None:
            for gi in obj_gas_idx:
                total = total + jnp.sum(hr_out.wdep_hour[:, :, gi] * receptor_mask)
        if hr_out.nr_wdep_hour is not None:
            for ni in obj_nr_idx:
                total = total + jnp.sum(hr_out.nr_wdep_hour[:, :, ni] * receptor_mask)
        if hr_out.aero_wdep_hour is not None:
            for ai in obj_aero_idx:
                total = total + jnp.sum(
                    jnp.sum(hr_out.aero_wdep_hour.mass[:, :, ai, :], axis=-1) * receptor_mask
                )
        return total

    raise ValueError(f"Unsupported objective {objective!r}.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run CMAQ-JAX 12SE1 GPU benchmark or sensitivity workflow from an hourly .npz bundle."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML or JSON configuration file (CLI flags override config values).",
    )
    p.add_argument("--bundle-dir", type=Path, default=None, help="Directory containing grid.npz, init_state.npz, hourly/.")
    p.add_argument("--output-dir", type=Path, default=None, help="Directory for ACONC/AELMO/DRYDEP, checkpoints, and sensitivities.")
    p.add_argument("--cache-dir", type=Path, default=None, help="Optional persistent XLA compilation cache directory.")
    p.add_argument(
        "--mech",
        type=str,
        default=None,
        choices=SUPPORTED_MECHANISMS,
        help=f"Chemical mechanism (auto-detected from bundle grid.npz if omitted; default fallback: {DEFAULT_MECHANISM}).",
    )
    p.add_argument(
        "--mode",
        type=str,
        choices=("forward", "adjoint", "ddm", "hddm", "hvp"),
        default="forward",
        help="Execution mode (default: forward).",
    )
    p.add_argument(
        "--precision",
        type=str,
        choices=("fp64", "mixed"),
        default="fp64",
        help=(
            "Operator-stratified numerical precision: 'fp64' (default, full float64) or "
            "'mixed' (Tier-1 transport/state in float32; Tier-2 stiff phot/cld/chem/aero "
            "and Tier-3 deposition/abflux/loss accumulators remain float64)."
        ),
    )
    p.add_argument("--hours", type=int, default=48, help="Number of simulation hours to run (default: 48).")
    p.add_argument("--start-hour", type=int, default=0, help="Starting hourly bundle index (default: 0).")
    p.add_argument("--dt-sec", type=float, default=300.0, help="Synchronization step [s] (default: 300.0).")
    p.add_argument("--steps-per-hour", type=int, default=12, help="Sync steps per hour (default: 12).")
    p.add_argument(
        "--chem-chunk-size",
        type=int,
        default=None,
        help="Cell chunk size for chem_3d_step (default: 4096 for forward/ddm/hddm, 2048 for adjoint/hvp).",
    )
    p.add_argument("--aero-chunk-z", type=int, default=1, help="Vertical layer chunk size for aero_3d_step (default: 1).")
    p.add_argument("--phot-chunk-y", type=int, default=16, help="Row chunk size for phot_3d_step (default: 16).")
    p.add_argument("--cld-chunk-y", type=int, default=16, help="Row chunk size for cldproc_3d_step (default: 16).")
    p.add_argument("--cld-res-batch-size", type=int, default=None, help="Optional active-cell batch size for RESCLD.")
    p.add_argument("--cld-conv-batch-size", type=int, default=None, help="Optional active-column batch size for CONVCLD_ACM.")
    p.add_argument("--aqchem-max-substeps", type=int, default=256, help="Bounded I20C kinetic substep budget in aqchem (default: 256).")
    p.add_argument(
        "--aqchem-smooth-ph",
        type=lambda s: str(s).strip().lower(),
        choices=("auto", "true", "false"),
        default="auto",
        help=(
            "Aqueous-chemistry H+ pH smoothing mode: 'auto' (default) uses False in forward "
            "mode and True in sensitivity modes (adjoint/hvp/ddm/hddm); 'true' or 'false' "
            "overrides explicitly."
        ),
    )
    p.add_argument(
        "--volinorg-stop-grad-coarse-rev",
        type=lambda s: str(s).strip().lower(),
        choices=("auto", "true", "false"),
        default="auto",
        help=(
            "VOLINORG coarse-mode reverse-ISORROPIA stop_gradient mode: 'auto' "
            "(default) uses False in forward mode and True in sensitivity modes "
            "(adjoint/hvp/ddm/hddm) to stop gradients through both iso_rev.h_plus "
            "and iso_rev.gas—eliminating both Pilinis H+-limiter amplification "
            "and explicit 90 s Euler stiffness oscillations while keeping forward "
            "values bit-for-bit identical; 'true' or 'false' overrides explicitly."
        ),
    )
    p.add_argument("--restart-every", type=int, default=24, help="Write float64 restart checkpoint every N hours (default: 24).")
    p.add_argument(
        "--restart-hours",
        type=str,
        default=None,
        help=(
            "Optional comma-separated list of absolute end-of-hour indices at which to also write "
            "float64 restart checkpoints (e.g. '15,24,48' writes restart_hour_0015.npz after hour 14)."
        ),
    )
    p.add_argument("--resume-from", type=Path, default=None, help="Optional float64 restart .npz checkpoint to resume from.")
    p.add_argument(
        "--save-forward-checkpoints",
        type=Path,
        default=None,
        help=(
            "In forward mode, save float64 hourly boundary states fwd_state_h0000.npz.."
            "fwd_state_h{n_hours:04d}.npz + checkpoint_meta.json to DIR for zero-forward-cost adjoint reuse."
        ),
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="In adjoint/hvp modes, stream hourly forward/reverse float64 checkpoints to DIR on disk.",
    )
    p.add_argument(
        "--reuse-forward-dir",
        type=Path,
        default=None,
        help="In adjoint mode, reuse precomputed fwd_state_h0000.npz..fwd_state_h{n_hours:04d}.npz from DIR and skip the forward sweep.",
    )
    p.add_argument(
        "--reverse-checkpoint-every",
        type=int,
        default=1,
        help="In adjoint/hvp modes with --checkpoint-dir, write reverse carry checkpoints every N hours (default: 1).",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="In adjoint/hvp modes with --checkpoint-dir, resume from existing forward/reverse checkpoints.",
    )
    p.add_argument(
        "--allow-checkpoint-mismatch",
        action="store_true",
        help="Warn instead of raising ValueError when checkpoint_meta.json differs from current physics/aqchem_smooth_ph settings.",
    )
    p.add_argument("--rtol", type=float, default=1.0e-3, help="ROS3 relative tolerance (default: 1e-3).")
    p.add_argument("--atol", type=float, default=1.0e-9, help="ROS3 absolute tolerance (default: 1e-9).")
    p.add_argument("--ros3-max-steps", type=int, default=128, help="ROS3 maximum internal substeps (default: 128).")
    p.add_argument("--vdiff-max-substeps", type=int, default=64, help="Bounded ACM2 VDIFF substep budget (default: 64).")
    p.add_argument("--hadv-max-substeps", type=int, default=16, help="Bounded HADV substep budget (default: 16).")
    p.add_argument("--hdiff-max-substeps", type=int, default=32, help="Bounded HDIFF substep budget (default: 32).")
    p.add_argument("--grav-setl-max-substeps", type=int, default=11, help="Bounded GRAV_SETL CFL substep budget (default: 11).")
    p.add_argument("--vdiff-n-substeps", type=int, default=None, help="Optional fixed static VDIFF substep count for jump-free AD.")
    p.add_argument("--hadv-n-substeps", type=int, default=None, help="Optional fixed static HADV substep count for jump-free AD.")
    p.add_argument("--hdiff-n-substeps", type=int, default=None, help="Optional fixed static HDIFF substep count for jump-free AD.")
    p.add_argument("--grav-setl-n-substeps", type=int, default=None, help="Optional fixed static GRAV_SETL substep count for jump-free AD.")
    p.add_argument("--volinorg-n-substeps", type=int, default=None, help="Optional fixed static VOLINORG substep count.")
    p.add_argument("--disable-aero", action="store_true", help="Run gas-phase + inline photolysis only (disable AERO7).")
    p.add_argument("--disable-grav-setl", action="store_true", help="Disable aerosol gravitational settling (CTM_GRAV_SETL).")
    p.add_argument("--disable-pvo3", action="store_true", help="Disable upper-tropospheric PV O3 scaling even when bundle contains PV.")
    p.add_argument("--disable-cldproc", action="store_true", help="Disable inline ACM_AE7 cloud dynamics and wet scavenging.")
    p.add_argument(
        "--disable-phot-cloud-optics",
        action="store_true",
        help="Disable CMAQ v6.0 PHOT QR/QS/QG aggregate optics, CAL_CFRAC_3D, and USE_ACM_CLOUD coupling.",
    )
    p.add_argument(
        "--disable-phot-acm-cloud",
        action="store_true",
        help="Disable 2-pass subgrid USE_ACM_CLOUD convective attenuation inside PHOT while keeping QR/QS/QG & CAL_CFRAC_3D.",
    )
    p.add_argument(
        "--disable-online-aero-depv",
        action="store_true",
        help="Ignore StageAeroDepMet2D even when present in bundle, falling back to precomputed offline aero_vd.",
    )
    p.add_argument(
        "--disable-abflux",
        action="store_true",
        help="Disable STAGE EPIC NH3 bidirectional exchange even when bundle contains abflux_state/stage_bidi_met.",
    )
    p.add_argument(
        "--cmaq-iso-compat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CMAQ v6.0 ISORROPIA II compatibility mode (default: True; matches forward M8 clamp and reverse sulfate-poor CALCACT1; use --no-cmaq-iso-compat for exact simultaneous/CALCACT4).",
    )
    p.add_argument(
        "--enable-sfc-hono",
        action="store_true",
        help="Enable CMAQ v6.0 CTM_SFC_HONO coupled surface heterogeneous 2 NO2 -> HONO + HNO3 reaction in VDIFF (default: False).",
    )
    p.add_argument(
        "--objective",
        type=str,
        choices=("o3_pm25", "o3", "pm25", "species", "ddep", "wdep"),
        default="o3_pm25",
        help="Scalar objective for sensitivity modes (default: o3_pm25).",
    )
    p.add_argument(
        "--objective-species",
        type=str,
        default=None,
        help="Comma-separated species for --objective species|ddep|wdep (e.g. 'NO2', 'NH3', 'ASO4', 'PM25').",
    )
    p.add_argument(
        "--vertical-layer",
        type=int,
        default=None,
        help="Optional single vertical layer index k in [0, nz-1] for concentration objectives (default: 0).",
    )
    p.add_argument(
        "--vertical-weights",
        type=str,
        default=None,
        help="Optional vertical/column weights (.npy/.npz path or comma-separated floats of length nz, e.g. averaging kernel).",
    )
    p.add_argument(
        "--ctrl-species",
        type=str,
        default="NO,NO2,SO2,NH3",
        help="Comma-separated emission species (gas, NR, aero_table, or AERO_ALL) for scaling controls.",
    )
    p.add_argument(
        "--aero-emis-scale-moments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Proportionally scale aerosol emission number/surface moments when scaling aero_emis.mass (default: True).",
    )
    p.add_argument(
        "--emis-layer-mode",
        type=str,
        choices=("all", "surface", "elevated"),
        default="all",
        help="Emission layers to scale: all, surface (layer 0), or elevated (layers 1:) (default: all).",
    )
    p.add_argument(
        "--tangent-weights",
        type=str,
        default=None,
        help="Comma-separated SPEC:VAL tangent weights for DDM/HDDM/HVP (e.g. 'NO:-0.2,NO2:-0.2'; omitted species=0.0).",
    )
    p.add_argument(
        "--tangent-hours",
        type=str,
        default=None,
        help="Optional active hours for DDM/HDDM/HVP tangents (e.g. '15:23' or '0,2:4').",
    )
    p.add_argument(
        "--tangent-mask",
        type=Path,
        default=None,
        help="Optional 2D (ny, nx) .npy/.npz spatial mask multiplied into emission tangents (requires --spatial-controls).",
    )
    p.add_argument(
        "--tangent-file",
        type=Path,
        default=None,
        help="Optional .npy/.npz tangent array of shape (ny, nx), ctrl_shape, or (n_hours, *ctrl_shape).",
    )
    p.add_argument(
        "--state0-tangent",
        type=Path,
        default=None,
        help="Optional .npz initial-state tangent for DDM/HDDM/HVP (keys: conc, aero_mass, aero_num, aero_srf, nr_conc).",
    )
    p.add_argument(
        "--save-full-state0-grad",
        action="store_true",
        help="Save full 3D initial-state sensitivities (state0_grad_* and state0_hvp_* in HVP mode).",
    )
    p.add_argument(
        "--receptor-y",
        type=int,
        default=None,
        help="Optional surface receptor row index iy in [0, ny-1] (requires --receptor-x; default: full domain).",
    )
    p.add_argument(
        "--receptor-x",
        type=int,
        default=None,
        help="Optional surface receptor column index ix in [0, nx-1] (requires --receptor-y; default: full domain).",
    )
    p.add_argument(
        "--receptor-radius",
        type=int,
        default=0,
        help="Square half-width in grid cells around (--receptor-y, --receptor-x) (default: 0 -> 1x1; 2 -> 5x5).",
    )
    p.add_argument(
        "--objective-hours",
        type=str,
        default=None,
        help="Optional half-open 'START:END' objective window in absolute bundle hour indices (e.g. '15:23').",
    )
    p.add_argument(
        "--spatial-controls",
        action="store_true",
        help="Use 2D spatially resolved per-hour emission scaling controls of shape (ny, nx, n_ctrl).",
    )
    p.add_argument("--no-prefetch", action="store_true", help="Disable background thread prefetching in HourlyBundleLoader.")
    p.add_argument(
        "--no-checkpoint-chunks",
        action="store_true",
        help="Disable inner chunk-level rematerialization (faster compile on CPU or 80GB A100; default keeps it ON for 40GB A100).",
    )
    p.add_argument(
        "--no-checkpoint-operators",
        action="store_true",
        help="Disable per-operator rematerialization inside step_3d (faster CPU dry-runs; default keeps it ON for GPU).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    args = parse_args_with_config(
        build_arg_parser(),
        argv,
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )

    jax.config.update("jax_enable_x64", True)
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(args.cache_dir))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(out_dir, section="run", args=args)

    bundle_mech = load_bundle_mech_name(args.bundle_dir)
    if args.mech is not None and bundle_mech is not None:
        if normalize_mechanism_name(args.mech) != normalize_mechanism_name(bundle_mech):
            raise ValueError(
                f"Mechanism mismatch: requested --mech={args.mech!r} but bundle "
                f"{args.bundle_dir} was preprocessed for {bundle_mech!r}."
            )
    resolved_mech_name = args.mech or bundle_mech or DEFAULT_MECHANISM
    mech_spec = get_mechanism_spec(resolved_mech_name)

    model = CB6r5Model.from_mechanism(mech_spec.name)
    aero_map = build_aero_mech_map(model.mech, mech_name=mech_spec.name)
    aero_table = aero_map.aero_table
    aq_table = build_aq_data_table(
        gc_nml_path=mech_spec.gc_nml_path,
        ae_nml_path=mech_spec.ae_nml_path,
        nr_nml_path=mech_spec.nr_nml_path,
        aero_table=aero_table,
        gc_species_override=model.mech.species,
        nr_species_override=aero_map.nr_names,
    )
    phot_table = load_csqy_data(model.mech, path=mech_spec.csqy_path)
    optics_table = load_optics_data()

    spc = model.mech.species_index
    o3_idx = spc["O3"]
    no2_idx = spc["NO2"]
    hono_idx = spc.get("HONO")
    hno3_idx = spc.get("HNO3")

    loader = HourlyBundleLoader(
        args.bundle_dir,
        n_spc=model.mech.n_species,
        prefetch=(not args.no_prefetch),
    )
    grid: Grid3D = loader.grid
    ic_start_hour_mismatch = (args.start_hour > 0) and (args.resume_from is None)
    if ic_start_hour_mismatch:
        print(
            f"WARNING: --start-hour={args.start_hour} with no --resume-from checkpoint; "
            f"pairing bundle hour-0 initial chemical state with hour-{args.start_hour} "
            "meteorology/emissions. Supply --resume-from restart_hour_"
            f"{args.start_hour:04d}.npz (or start from --start-hour 0 with --objective-hours) "
            "for a physically matched trajectory.",
            flush=True,
        )
    bundle_fp = _fingerprint_bundle(args.bundle_dir)
    if args.resume_from is not None:
        restart_meta = load_init_state_metadata(args.resume_from)
        if restart_meta:
            rm_mismatches: list[str] = []
            if "restart_hour" in restart_meta and int(restart_meta["restart_hour"]) != int(args.start_hour):
                rm_mismatches.append(
                    f"restart_hour: file={restart_meta['restart_hour']!r} != --start-hour={args.start_hour!r}"
                )
            if "mech" in restart_meta and str(restart_meta["mech"]) != mech_spec.name:
                rm_mismatches.append(
                    f"mech: file={restart_meta['mech']!r} != current={mech_spec.name!r}"
                )
            expected_grid = [int(v) for v in loader.init_state.conc.shape[:3]]
            if "grid_shape" in restart_meta and list(restart_meta["grid_shape"]) != expected_grid:
                rm_mismatches.append(
                    f"grid_shape: file={restart_meta['grid_shape']!r} != current={expected_grid!r}"
                )
            if "bundle_fingerprint" in restart_meta and str(restart_meta["bundle_fingerprint"]) != bundle_fp:
                rm_mismatches.append(
                    "bundle_fingerprint: restart file was generated from a different input bundle"
                )
            if rm_mismatches:
                msg = (
                    f"--resume-from={args.resume_from} metadata mismatch: "
                    + "; ".join(rm_mismatches)
                )
                if args.allow_checkpoint_mismatch:
                    print(f"WARNING: {msg} (continuing due to --allow-checkpoint-mismatch)", flush=True)
                else:
                    raise ValueError(msg + ". Pass --allow-checkpoint-mismatch to override.")
        state0, _ = load_init_state_bundle(args.resume_from)
    else:
        state0 = loader.init_state
    if args.disable_aero:
        state0 = dataclasses.replace(state0, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None)
    state0_fp = _fingerprint_state3d(state0)

    hour_duration_s = float(args.dt_sec) * int(args.steps_per_hour)
    hour_duration_mismatch = abs(hour_duration_s - 3600.0) > 1e-6
    if hour_duration_mismatch:
        print(
            f"WARNING: dt_sec * steps_per_hour = {args.dt_sec} * {args.steps_per_hour} = "
            f"{hour_duration_s:.3f}s != 3600s; simulated duration per hour differs from "
            "hourly forcing interpolation and output hour labels.",
            flush=True,
        )

    n_avail = len(loader)
    if args.start_hour < 0 or args.start_hour >= n_avail:
        raise ValueError(f"--start-hour {args.start_hour} out of range [0, {n_avail - 1}].")
    n_hours = min(args.hours, n_avail - args.start_hour)
    if n_hours <= 0:
        raise ValueError(f"Requested hours={args.hours} leaves 0 runnable hours.")

    ros3_cfg = ROS3Config(rtol=args.rtol, atol=args.atol, max_steps=args.ros3_max_steps)
    nz, ny, nx, _ = state0.conc.shape
    n_cells = nz * ny * nx
    default_chem_chunk = 2048 if args.mode in ("adjoint", "hvp") else 4096
    raw_chem_chunk = default_chem_chunk if args.chem_chunk_size is None else args.chem_chunk_size
    chem_chunk = min(raw_chem_chunk, n_cells) if raw_chem_chunk > 0 else None
    aero_chunk = min(args.aero_chunk_z, nz) if args.aero_chunk_z > 0 else None
    phot_chunk = min(args.phot_chunk_y, ny) if args.phot_chunk_y > 0 else None
    cld_chunk = min(args.cld_chunk_y, ny) if args.cld_chunk_y > 0 else None

    ckpt_chunks = not args.no_checkpoint_chunks
    ckpt_ops = not args.no_checkpoint_operators
    aero_enabled = (not args.disable_aero) and (state0.aero is not None)
    grav_setl_enabled = aero_enabled and (not args.disable_grav_setl)
    # Peek hour start to check if bundle contains CloudMet3D and keep state0 PyTree invariant across hours
    met_peek = loader.load_hour(args.start_hour)
    cldproc_enabled = (not args.disable_cldproc) and (met_peek.cloud_met is not None)
    phot_cloud_optics_enabled = (
        (not args.disable_phot_cloud_optics)
        and (met_peek.phot_met is not None)
        and (met_peek.cloud_met is not None)
    )
    phot_use_acm_cloud = phot_cloud_optics_enabled and (not args.disable_phot_acm_cloud)
    online_aero_depv_enabled = (
        aero_enabled
        and (not args.disable_online_aero_depv)
        and (met_peek.stage_aero_met is not None)
    )
    abflux_enabled = (
        aero_enabled
        and (not args.disable_abflux)
        and (not args.disable_online_aero_depv)
        and (state0.abflux_state is not None)
        and (met_peek.stage_bidi_met is not None)
        and (met_peek.stage_aero_met is not None)
    )
    pvo3_enabled = (
        (not args.disable_pvo3)
        and (met_peek.pv is not None)
        and (met_peek.pvo3_lat is not None)
        and (met_peek.pvo3_gc is not None)
    )
    sfc_hono_enabled = bool(args.enable_sfc_hono)
    if sfc_hono_enabled:
        if hono_idx is None or hno3_idx is None:
            raise ValueError(
                f"--enable-sfc-hono requires HONO and HNO3 in mechanism {mech_spec.name!r}."
            )
        if grid.purb is None:
            raise ValueError(
                "--enable-sfc-hono requires PURB in grid.npz (re-preprocess from GRIDCRO2D with PURB)."
            )
        if met_peek.lai is None and met_peek.stage_aero_met is None:
            raise ValueError(
                "--enable-sfc-hono requires LAI in hourly met bundles (met.lai or stage_aero_met.lai)."
            )
    if (not abflux_enabled) and state0.abflux_state is not None:
        state0 = dataclasses.replace(state0, abflux_state=None)
    if cldproc_enabled:
        state0 = _normalize_state3d(state0, init_wdep=True)
    state0 = cast_state3d_for_precision(state0, args.precision)

    if args.precision == "mixed" and args.mode in ("hvp", "hddm"):
        print(
            f"WARNING: --precision mixed combined with 2nd-order --mode {args.mode}. "
            "Tier-1 float32 transport rounding can degrade 2nd-order sensitivities; "
            "prefer --precision fp64 for production HVP/HDDM runs.",
            flush=True,
        )

    if args.aqchem_smooth_ph == "auto":
        aqchem_smooth_ph = args.mode != "forward"
    elif args.aqchem_smooth_ph == "true":
        aqchem_smooth_ph = True
    else:
        aqchem_smooth_ph = False

    if args.volinorg_stop_grad_coarse_rev == "auto":
        volinorg_stop_grad_coarse_rev = args.mode != "forward"
    elif args.volinorg_stop_grad_coarse_rev == "true":
        volinorg_stop_grad_coarse_rev = True
    else:
        volinorg_stop_grad_coarse_rev = False

    if args.save_forward_checkpoints is not None and args.mode != "forward":
        raise ValueError("--save-forward-checkpoints is only supported in --mode forward.")
    if args.reuse_forward_dir is not None and args.mode != "adjoint":
        raise ValueError(
            "--reuse-forward-dir is only supported in --mode adjoint "
            "(HVP forward depends on tangent)."
        )
    if args.checkpoint_dir is not None and args.mode not in ("adjoint", "hvp"):
        raise ValueError("--checkpoint-dir is only supported in --mode adjoint or --mode hvp.")
    if args.resume and args.checkpoint_dir is None:
        raise ValueError("--resume requires --checkpoint-dir.")
    if args.reverse_checkpoint_every < 1:
        raise ValueError(
            f"--reverse-checkpoint-every must be >= 1, got {args.reverse_checkpoint_every}."
        )

    ckpt_meta: dict[str, object] = {
        "precision": str(args.precision),
        "aqchem_smooth_ph": bool(aqchem_smooth_ph),
        "volinorg_stop_grad_coarse_rev": bool(volinorg_stop_grad_coarse_rev),
        "mech": mech_spec.name,
        "n_hours": int(n_hours),
        "start_hour": int(args.start_hour),
        "dt_sec": float(args.dt_sec),
        "steps_per_hour": int(args.steps_per_hour),
        "enable_aero": bool(aero_enabled),
        "enable_grav_setl": bool(grav_setl_enabled),
        "enable_cldproc": bool(cldproc_enabled),
        "enable_pvo3": bool(pvo3_enabled),
        "enable_sfc_hono": bool(sfc_hono_enabled),
        "cmaq_iso_compat": bool(args.cmaq_iso_compat),
        "enable_phot_cloud_optics": bool(phot_cloud_optics_enabled),
        "phot_use_acm_cloud": bool(phot_use_acm_cloud),
        "enable_online_aero_depv": bool(online_aero_depv_enabled),
        "enable_abflux": bool(abflux_enabled),
        "rtol": float(args.rtol),
        "atol": float(args.atol),
        "ros3_max_steps": int(args.ros3_max_steps),
        "vdiff_max_substeps": int(args.vdiff_max_substeps),
        "hadv_max_substeps": int(args.hadv_max_substeps),
        "hdiff_max_substeps": int(args.hdiff_max_substeps),
        "grav_setl_max_substeps": int(args.grav_setl_max_substeps),
        "vdiff_n_substeps": args.vdiff_n_substeps,
        "hadv_n_substeps": args.hadv_n_substeps,
        "hdiff_n_substeps": args.hdiff_n_substeps,
        "grav_setl_n_substeps": args.grav_setl_n_substeps,
        "volinorg_n_substeps": (
            None if args.volinorg_n_substeps is None else int(args.volinorg_n_substeps)
        ),
        "aqchem_max_substeps": int(args.aqchem_max_substeps),
        "state0_fingerprint": state0_fp,
        "bundle_fingerprint": bundle_fp,
    }

    def _strip_disabled_met(m: Met3D) -> Met3D:
        if (not cldproc_enabled) and (not phot_cloud_optics_enabled) and m.cloud_met is not None:
            m = dataclasses.replace(m, cloud_met=None)
        if (not online_aero_depv_enabled) and m.stage_aero_met is not None:
            if sfc_hono_enabled and m.lai is None:
                m = dataclasses.replace(m, lai=m.stage_aero_met.lai)
            m = dataclasses.replace(m, stage_aero_met=None)
        if (not abflux_enabled) and m.stage_bidi_met is not None:
            m = dataclasses.replace(m, stage_bidi_met=None)
        if (not pvo3_enabled) and (
            m.pv is not None or m.pvo3_lat is not None or m.pvo3_gc is not None
        ):
            m = dataclasses.replace(m, pv=None, pvo3_lat=None, pvo3_gc=None)
        return m

    def _run_hour_core(st: State3D, met_s: Met3D, met_e: Met3D) -> HourlyStepOutput:
        met_s = _strip_disabled_met(met_s)
        met_e = _strip_disabled_met(met_e)
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            met_s,
            grid,
            met_end=met_e,
            n_steps=args.steps_per_hour,
            dt_sec=args.dt_sec,
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            chem_chunk_size=chem_chunk,
            chem_checkpoint_chunks=ckpt_chunks,
            checkpoint_operators=ckpt_ops,
            vdiff_max_substeps=args.vdiff_max_substeps,
            vdiff_n_substeps=args.vdiff_n_substeps,
            hadv_max_substeps=args.hadv_max_substeps,
            hadv_n_substeps=args.hadv_n_substeps,
            hdiff_max_substeps=args.hdiff_max_substeps,
            hdiff_n_substeps=args.hdiff_n_substeps,
            aero_map=aero_map if aero_enabled else None,
            enable_aero=aero_enabled,
            aero_chunk_z=aero_chunk,
            aero_checkpoint_chunks=ckpt_chunks,
            volinorg_n_substeps=args.volinorg_n_substeps,
            cmaq_iso_compat=args.cmaq_iso_compat,
            volinorg_stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
            enable_grav_setl=grav_setl_enabled,
            grav_setl_max_substeps=args.grav_setl_max_substeps,
            grav_setl_n_substeps=args.grav_setl_n_substeps,
            enable_pvo3=pvo3_enabled,
            enable_sfc_hono=sfc_hono_enabled,
            hono_idx=hono_idx,
            hno3_idx=hno3_idx,
            phot_table=phot_table,
            optics_table=optics_table,
            o3_idx=o3_idx,
            no2_idx=no2_idx,
            enable_inline_phot=(met_s.phot_met is not None),
            enable_phot_cloud_optics=phot_cloud_optics_enabled,
            phot_use_acm_cloud=phot_use_acm_cloud,
            phot_chunk_y=phot_chunk,
            phot_checkpoint_chunks=ckpt_chunks,
            aq_table=aq_table if cldproc_enabled else None,
            enable_cldproc=cldproc_enabled,
            cld_chunk_y=cld_chunk,
            cld_checkpoint_chunks=ckpt_chunks,
            cld_res_batch_size=args.cld_res_batch_size,
            cld_conv_batch_size=args.cld_conv_batch_size,
            aqchem_max_substeps=args.aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
            precision=args.precision,
            return_ros3_diagnostics=(args.mode == "forward"),
        )

    dev = jax.devices()[0]
    print(f"=== CMAQ-JAX 12SE1 GPU Runner (mode={args.mode}, precision={args.precision}) ===", flush=True)
    print(f"Device       : {dev} (platform={dev.platform}, x64={jax.config.jax_enable_x64})", flush=True)
    print(
        f"Grid         : nz={nz}, ny={ny}, nx={nx} ({n_cells:,} cells, "
        f"aero={aero_enabled}, grav_setl={grav_setl_enabled}, cldproc={cldproc_enabled}, "
        f"phot_cld={phot_cloud_optics_enabled}[acm={phot_use_acm_cloud}], "
        f"online_aero_depv={online_aero_depv_enabled}, abflux={abflux_enabled}, "
        f"pvo3={pvo3_enabled}, sfc_hono={sfc_hono_enabled}, cmaq_iso_compat={args.cmaq_iso_compat}, "
        f"aqchem_smooth_ph={aqchem_smooth_ph}, volinorg_stop_grad_coarse_rev={volinorg_stop_grad_coarse_rev})",
        flush=True,
    )
    print(f"Hours        : {args.start_hour}..{args.start_hour + n_hours - 1} ({n_hours}h, {args.steps_per_hour}x{args.dt_sec:.0f}s)", flush=True)
    print(f"Mechanism    : {mech_spec.name} ({model.mech.n_species} gas/het, {aero_table.n_aerospc} AE, {aero_map.n_nr} NR)", flush=True)
    print(f"Chunking     : chem={chem_chunk}, aero_z={aero_chunk}, phot_y={phot_chunk}, cld_y={cld_chunk}", flush=True)
    if args.cache_dir is not None:
        print(f"XLA cache    : {args.cache_dir}", flush=True)

    summary: dict[str, object] = {
        "mode": args.mode,
        "precision": str(args.precision),
        "mech": mech_spec.name,
        "device": str(dev),
        "grid_shape": [nz, ny, nx],
        "start_hour": args.start_hour,
        "n_hours": n_hours,
        "ic_start_hour_mismatch": ic_start_hour_mismatch,
        "dt_sec": args.dt_sec,
        "steps_per_hour": args.steps_per_hour,
        "hour_duration_s": hour_duration_s,
        "hour_duration_mismatch": hour_duration_mismatch,
        "grav_setl_enabled": grav_setl_enabled,
        "cldproc_enabled": cldproc_enabled,
        "phot_cloud_optics_enabled": phot_cloud_optics_enabled,
        "phot_use_acm_cloud": phot_use_acm_cloud,
        "online_aero_depv_enabled": online_aero_depv_enabled,
        "abflux_enabled": abflux_enabled,
        "pvo3_enabled": pvo3_enabled,
        "sfc_hono_enabled": sfc_hono_enabled,
        "cmaq_iso_compat": bool(args.cmaq_iso_compat),
        "aqchem_smooth_ph": bool(aqchem_smooth_ph),
        "volinorg_stop_grad_coarse_rev": bool(volinorg_stop_grad_coarse_rev),
        "chunking": {"chem": chem_chunk, "aero_z": aero_chunk, "phot_y": phot_chunk, "cld_y": cld_chunk},
    }

    if args.mode == "forward":
        step_hour_jit = jax.jit(_run_hour_core)
        state = _normalize_state3d(state0, init_wdep=cldproc_enabled)
        hour_times: list[float] = []
        hourly_diag: list[dict[str, float | int]] = []
        cold_compile_and_h0: float | None = None
        ros3_unfinished_total = 0
        ros3_max_shortfall_s_all = 0.0
        ros3_max_steps_all = 0
        explicit_restart_hours: set[int] = set()
        if args.restart_hours:
            for tok in str(args.restart_hours).split(","):
                tok = tok.strip()
                if tok:
                    explicit_restart_hours.add(int(tok))

        fwd_ckpt_dir: Path | None = None
        if args.save_forward_checkpoints is not None:
            if args.aqchem_smooth_ph == "auto":
                print(
                    "Note: --save-forward-checkpoints with --aqchem-smooth-ph auto records "
                    "aqchem_smooth_ph=False (CMAQ parity mode). Pass --aqchem-smooth-ph true "
                    "if exact bit-match with smooth-pH adjoint reuse is desired.",
                    flush=True,
                )
            fwd_ckpt_dir = Path(args.save_forward_checkpoints)
            fwd_ckpt_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(fwd_ckpt_dir / "checkpoint_meta.json", ckpt_meta)
            _save_state3d_npz_atomic(fwd_ckpt_dir / "fwd_state_h0000.npz", state)
            print(f"Fwd ckpts    : {fwd_ckpt_dir}", flush=True)

        t_run_start = time.perf_counter()
        met_curr = _strip_disabled_met(met_peek)
        for offset in range(n_hours):
            h = args.start_hour + offset
            met_next = _strip_disabled_met(loader.load_hour(h + 1)) if (h + 1) < n_avail else met_curr

            t0 = time.perf_counter()
            hr_out = step_hour_jit(state, met_curr, met_next)
            jax.block_until_ready(hr_out.state_end.conc)
            elapsed = time.perf_counter() - t0
            if offset == 0:
                cold_compile_and_h0 = elapsed
            hour_times.append(elapsed)

            state = hr_out.state_end
            if fwd_ckpt_dir is not None:
                _save_state3d_npz_atomic(
                    fwd_ckpt_dir / f"fwd_state_h{offset + 1:04d}.npz", state
                )
            aelmo = (
                compute_aelmo(aero_table, hr_out.aero_aconc)
                if hr_out.aero_aconc is not None
                else None
            )
            out_npz = out_dir / f"aconc_aelmo_hour_{h:04d}.npz"
            save_aconc_and_aelmo_npz(
                out_npz,
                gas_aconc=hr_out.aconc,
                nr_aconc=hr_out.nr_aconc,
                aelmo=aelmo,
                ddep=hr_out.ddep_hour,
                nr_ddep=hr_out.nr_ddep_hour,
                aero_ddep=hr_out.aero_ddep_hour,
                wdep=hr_out.wdep_hour,
                nr_wdep=hr_out.nr_wdep_hour,
                aero_wdep=hr_out.aero_wdep_hour,
                hp_wdep=hr_out.hp_wdep_hour,
                nh3_bidi_emis=hr_out.nh3_bidi_emis_hour,
                nh3_bidi_emis_ag=hr_out.nh3_bidi_emis_ag_hour,
                nh3_bidi_emis_bio=hr_out.nh3_bidi_emis_bio_hour,
                gas_species=model.mech.species,
                nr_species=aero_map.nr_names,
            )

            o3_ppb = float(jnp.mean(hr_out.aconc[0, :, :, o3_idx]) * 1.0e3)
            pm25_ug = float(jnp.mean(aelmo["PM25_TOT"][0])) if aelmo is not None else 0.0
            vram_gb = _peak_vram_gb()
            ros3_unfin_h = 0
            ros3_short_h = 0.0
            ros3_steps_h = 0
            if hr_out.ros3_diag is not None:
                ros3_unfin_h = int(hr_out.ros3_diag.unfinished_cells)
                ros3_short_h = float(hr_out.ros3_diag.max_shortfall_s)
                ros3_steps_h = int(hr_out.ros3_diag.max_steps_used)
                ros3_unfinished_total += ros3_unfin_h
                ros3_max_shortfall_s_all = max(ros3_max_shortfall_s_all, ros3_short_h)
                ros3_max_steps_all = max(ros3_max_steps_all, ros3_steps_h)
            hourly_diag.append(
                {
                    "hour": float(h),
                    "wall_s": elapsed,
                    "o3_sfc_ppb": o3_ppb,
                    "pm25_sfc_ugm3": pm25_ug,
                    "ros3_unfinished_cells": ros3_unfin_h,
                    "ros3_max_shortfall_s": ros3_short_h,
                    "ros3_max_steps_used": ros3_steps_h,
                }
            )
            vram_str = f" | peak_vram={vram_gb:.2f} GB" if vram_gb is not None else ""
            ros3_str = (
                f" | WARNING: ros3_unfinished={ros3_unfin_h} (max_shortfall={ros3_short_h:.2f}s)"
                if ros3_unfin_h > 0
                else ""
            )
            print(
                f"[Hour {h:04d}] wall={elapsed:6.2f}s | sfc O3={o3_ppb:6.2f} ppb | "
                f"sfc PM2.5={pm25_ug:6.2f} ug/m3{vram_str}{ros3_str}",
                flush=True,
            )

            # Write exact float64 restart checkpoint every --restart-every hours, at --restart-hours, and at final hour
            done_hours = offset + 1
            if (
                (args.restart_every > 0 and done_hours % args.restart_every == 0)
                or ((h + 1) in explicit_restart_hours)
                or (done_hours == n_hours)
            ):
                ckpt_path = out_dir / f"restart_hour_{h + 1:04d}.npz"
                save_init_state_bundle(
                    ckpt_path,
                    state,
                    dtype=np.float64,
                    metadata={
                        "restart_hour": int(h + 1),
                        "mech": mech_spec.name,
                        "grid_shape": [nz, ny, nx],
                        "bundle_fingerprint": bundle_fp,
                    },
                )
                print(f"  -> Saved float64 restart checkpoint: {ckpt_path}", flush=True)

            met_curr = met_next

        total_wall = time.perf_counter() - t_run_start
        warm_times = hour_times[1:] if len(hour_times) > 1 else hour_times
        summary.update(
            {
                "cold_compile_plus_h0_s": cold_compile_and_h0,
                "mean_warm_hour_s": float(np.mean(warm_times)),
                "total_wall_s": total_wall,
                "peak_vram_gb": _peak_vram_gb(),
                "ros3_unfinished_cells_total": ros3_unfinished_total,
                "ros3_max_shortfall_s": ros3_max_shortfall_s_all,
                "ros3_max_steps_used": ros3_max_steps_all,
                "hourly": hourly_diag,
                **(
                    {"forward_checkpoint_dir": str(fwd_ckpt_dir)}
                    if fwd_ckpt_dir is not None
                    else {}
                ),
            }
        )
        (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
        print(
            f"\nForward complete: total={total_wall:.2f}s, "
            f"mean warm hour={summary['mean_warm_hour_s']:.2f}s, "
            f"ros3_unfinished_cells={ros3_unfinished_total} "
            f"(max_shortfall={ros3_max_shortfall_s_all:.3f}s, max_steps={ros3_max_steps_all})"
        )
        return summary

    # ------------------------------------------------------------------
    # Sensitivity modes: adjoint, ddm, hddm, hvp
    # ------------------------------------------------------------------
    aero_species_index = {s.upper(): i for i, s in enumerate(aero_table.species)}
    ctrl_names = [s.strip().upper() for s in args.ctrl_species.split(",") if s.strip()]
    if not ctrl_names:
        raise ValueError("--ctrl-species must specify at least one control species.")
    ctrl_gas_idx = [spc.get(s, -1) for s in ctrl_names]
    ctrl_nr_idx = [aero_map.nr_index.get(s, -1) for s in ctrl_names]
    ctrl_aero_idx = [
        -2 if s == "AERO_ALL" else aero_species_index.get(s, -1) for s in ctrl_names
    ]
    for s, gi, ni, ai in zip(ctrl_names, ctrl_gas_idx, ctrl_nr_idx, ctrl_aero_idx):
        if gi < 0 and ni < 0 and ai == -1:
            raise ValueError(
                f"Control species {s!r} not found in mechanism gas, NR, or aero_table species (or AERO_ALL)."
            )
        if (ai >= 0 or ai == -2) and gi < 0 and ni < 0 and not aero_enabled:
            raise ValueError(
                f"Aerosol control species {s!r} requires aerosols to be enabled (remove --disable-aero)."
            )
    n_ctrl = len(ctrl_names)

    # Resolve objective species and vertical weights
    obj_gas_idx: list[int] = []
    obj_nr_idx: list[int] = []
    obj_aero_idx: list[int] = []
    obj_include_pm25 = False
    obj_species_names: list[str] = []
    if args.objective in ("species", "ddep", "wdep"):
        if not args.objective_species:
            raise ValueError(f"--objective {args.objective!r} requires --objective-species.")
        if args.objective == "wdep" and not cldproc_enabled:
            raise ValueError(
                "--objective wdep requires inline cloud processing (cldproc_enabled=True with cloud_met)."
            )
        obj_species_names = [
            s.strip().upper() for s in args.objective_species.split(",") if s.strip()
        ]
        if not obj_species_names:
            raise ValueError("--objective-species must specify at least one species.")
        for s in obj_species_names:
            if s == "PM25":
                if args.objective != "species":
                    raise ValueError(f"'PM25' is only valid with --objective species, not {args.objective!r}.")
                if not aero_enabled:
                    raise ValueError("Objective species 'PM25' requires aerosols to be enabled.")
                obj_include_pm25 = True
                continue
            gi = spc.get(s, -1)
            ni = aero_map.nr_index.get(s, -1)
            ai = aero_species_index.get(s, -1)
            if gi < 0 and ni < 0 and ai < 0:
                raise ValueError(
                    f"Objective species {s!r} not found in mechanism gas, NR, or aero_table species."
                )
            if gi >= 0:
                obj_gas_idx.append(gi)
            elif ni >= 0:
                obj_nr_idx.append(ni)
            else:
                if not aero_enabled:
                    raise ValueError(f"Aerosol objective species {s!r} requires aerosols to be enabled.")
                obj_aero_idx.append(ai)

    if args.objective in ("ddep", "wdep") and (
        args.vertical_layer is not None or args.vertical_weights is not None
    ):
        raise ValueError(
            f"--vertical-layer / --vertical-weights apply to 3D concentration objectives, not 2D {args.objective!r}."
        )

    receptor_mask_np, receptor_meta = _build_receptor_mask(
        ny, nx, args.receptor_y, args.receptor_x, args.receptor_radius
    )
    receptor_mask = jnp.asarray(receptor_mask_np, dtype=jnp.float64)
    vertical_weights_np, vertical_meta = _parse_vertical_weights(
        args.vertical_layer, args.vertical_weights, nz, ny, nx
    )
    if vertical_weights_np.ndim == 1:
        weights_3d_np = vertical_weights_np[:, None, None] * receptor_mask_np[None, :, :]
    else:
        weights_3d_np = vertical_weights_np * receptor_mask_np[None, :, :]
    weights_3d = jnp.asarray(weights_3d_np, dtype=jnp.float64)

    hour_weights_np, active_obj_hours = _parse_objective_hours(
        args.objective_hours, args.start_hour, n_hours
    )
    hour_loss_aux = [jnp.asarray(w, dtype=jnp.float64) for w in hour_weights_np]
    run_hours_np = np.arange(args.start_hour, args.start_hour + n_hours, dtype=np.int32)
    ctrl_shape = (ny, nx, n_ctrl) if args.spatial_controls else (n_ctrl,)

    print(
        f"Objective    : {args.objective}"
        + (f" ({','.join(obj_species_names)})" if obj_species_names else "")
        + f" | receptor={receptor_meta or 'full_domain'} | vertical={vertical_meta or 'surface'}"
        + f" | obj_hours={active_obj_hours[0]}..{active_obj_hours[-1]} ({len(active_obj_hours)}h)",
        flush=True,
    )
    print(
        f"Controls     : {ctrl_names} | spatial={args.spatial_controls} | "
        f"layer_mode={args.emis_layer_mode} | aero_moments={args.aero_emis_scale_moments} | "
        f"per_hour_shape={ctrl_shape}",
        flush=True,
    )

    t_sens_start = time.perf_counter()
    _load_calls: dict[str, int | None] = {"n": 0, "prev_offset": None}

    # Lazy per-hour loader for static (met_start, met_end) pairs (zero 48h host-RAM bloat)
    def _load_met_pair(offset: int) -> tuple[Met3D, Met3D]:
        h = args.start_hour + int(offset)
        idx = int(_load_calls["n"] or 0)
        prev_off = _load_calls["prev_offset"]
        _load_calls["n"] = idx + 1
        _load_calls["prev_offset"] = int(offset)
        if args.mode in ("adjoint", "hvp"):
            if args.reuse_forward_dir is not None:
                phase = "bwd"
                step_i = n_hours - int(offset)
            elif args.resume:
                if prev_off is not None and int(offset) < prev_off:
                    phase = "bwd"
                    step_i = n_hours - int(offset)
                else:
                    phase = "run"
                    step_i = idx + 1
            else:
                phase = "fwd" if idx < n_hours else "bwd"
                step_i = (idx + 1) if idx < n_hours else (idx - n_hours + 1)
            elapsed_s = time.perf_counter() - t_sens_start
            vram_gb = _peak_vram_gb()
            vram_str = f" | peak_vram={vram_gb:.2f} GB" if vram_gb is not None else ""
            print(
                f"[{args.mode} {phase} {step_i:02d}/{n_hours:02d}] hour={h:04d} | "
                f"elapsed={elapsed_s:7.1f}s{vram_str}",
                flush=True,
            )
        ms = _strip_disabled_met(loader.load_hour(h))
        me = _strip_disabled_met(loader.load_hour(h + 1)) if (h + 1) < n_avail else ms
        return ms, me

    def _hour_step_ctrl(st: State3D, scale: jax.Array, static_pair: tuple[Met3D, Met3D]) -> HourlyStepOutput:
        ms, me = static_pair
        ms_s = _scale_met_emissions(
            ms,
            scale,
            ctrl_gas_idx,
            ctrl_nr_idx,
            ctrl_aero_idx,
            scale_aero_moments=args.aero_emis_scale_moments,
            emis_layer_mode=args.emis_layer_mode,
        )
        me_s = _scale_met_emissions(
            me,
            scale,
            ctrl_gas_idx,
            ctrl_nr_idx,
            ctrl_aero_idx,
            scale_aero_moments=args.aero_emis_scale_moments,
            emis_layer_mode=args.emis_layer_mode,
        )
        return _run_hour_core(st, ms_s, me_s)

    def _hour_loss(hr_out: HourlyStepOutput, weight: jax.Array) -> jax.Array:
        return weight * _compute_objective(
            hr_out,
            objective=args.objective,
            o3_idx=o3_idx,
            aero_table=aero_table,
            receptor_mask=receptor_mask,
            weights_3d=weights_3d,
            obj_gas_idx=obj_gas_idx,
            obj_nr_idx=obj_nr_idx,
            obj_aero_idx=obj_aero_idx,
            obj_include_pm25=obj_include_pm25,
        )

    def _zero_jvp_tangent(tree):
        return jax.tree_util.tree_map(
            lambda x: jnp.zeros_like(x)
            if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)
            else np.zeros(jnp.asarray(x).shape, dtype=jax.dtypes.float0),
            tree,
        )

    def _append_state0_fields(
        save_kwargs: dict[str, np.ndarray],
        *,
        state0_grad: State3D,
        state0_hvp: State3D | None = None,
    ) -> None:
        save_kwargs["state0_grad_o3_sfc"] = np.asarray(state0_grad.conc[0, :, :, o3_idx], dtype=np.float64)
        save_kwargs["state0_grad_no2_sfc"] = np.asarray(state0_grad.conc[0, :, :, no2_idx], dtype=np.float64)
        if mech_spec.isop_species in spc:
            save_kwargs["state0_grad_isop_sfc"] = np.asarray(
                state0_grad.conc[0, :, :, spc[mech_spec.isop_species]], dtype=np.float64
            )
        if args.save_full_state0_grad:
            save_kwargs["gas_species"] = np.asarray(model.mech.species, dtype=str)
            save_kwargs["nr_species"] = np.asarray(aero_map.nr_names, dtype=str)
            save_kwargs["aero_species"] = np.asarray(aero_table.species, dtype=str)
            save_kwargs["state0_grad_conc"] = np.asarray(state0_grad.conc, dtype=np.float64)
            if state0_grad.aero is not None:
                save_kwargs["state0_grad_aero_mass"] = np.asarray(state0_grad.aero.mass, dtype=np.float64)
            if state0_grad.nr_conc is not None:
                save_kwargs["state0_grad_nr"] = np.asarray(state0_grad.nr_conc, dtype=np.float64)
            if state0_hvp is not None:
                save_kwargs["state0_hvp_conc"] = np.asarray(state0_hvp.conc, dtype=np.float64)
                if state0_hvp.aero is not None:
                    save_kwargs["state0_hvp_aero_mass"] = np.asarray(state0_hvp.aero.mass, dtype=np.float64)
                if state0_hvp.nr_conc is not None:
                    save_kwargs["state0_hvp_nr"] = np.asarray(state0_hvp.nr_conc, dtype=np.float64)

    summary.update(
        {
            "objective": args.objective,
            "objective_species": obj_species_names or None,
            "receptor": receptor_meta,
            "vertical": vertical_meta,
            "objective_hours": active_obj_hours,
            "spatial_controls": bool(args.spatial_controls),
            "emis_layer_mode": args.emis_layer_mode,
            "aero_emis_scale_moments": bool(args.aero_emis_scale_moments),
        }
    )
    ckpt_meta.update(
        {
            "mode": str(args.mode),
            "objective": args.objective,
            "objective_species": list(obj_species_names) if obj_species_names else None,
            "receptor": receptor_meta,
            "vertical": vertical_meta,
            "vertical_weights_fingerprint": _fingerprint_arrays([vertical_weights_np]),
            "objective_hours": list(active_obj_hours),
            "ctrl_species": list(ctrl_names),
            "spatial_controls": bool(args.spatial_controls),
            "emis_layer_mode": args.emis_layer_mode,
            "aero_emis_scale_moments": bool(args.aero_emis_scale_moments),
        }
    )

    if args.mode == "adjoint":
        hour_controls = [jnp.ones(ctrl_shape, dtype=jnp.float64) for _ in range(n_hours)]
        res = run_hourly_adjoint(
            _hour_step_ctrl,
            state0,
            hour_controls,
            n_hours,
            hour_static=_load_met_pair,
            hour_loss_fn=_hour_loss,
            hour_loss_aux=hour_loss_aux,
            init_wdep=cldproc_enabled,
            checkpoint_dir=args.checkpoint_dir,
            reuse_forward_dir=args.reuse_forward_dir,
            reverse_checkpoint_every=args.reverse_checkpoint_every,
            resume=bool(args.resume),
            checkpoint_meta=ckpt_meta,
            allow_checkpoint_mismatch=bool(args.allow_checkpoint_mismatch),
        )
        jax.block_until_ready(res.loss)
        total_wall = time.perf_counter() - t_sens_start
        hour_grads_np = np.stack([np.asarray(g, dtype=np.float64) for g in res.hour_grads], axis=0)
        total_grad_np = np.sum(hour_grads_np, axis=0)
        total_grad_by_species = (
            np.sum(total_grad_np, axis=(0, 1)) if args.spatial_controls else total_grad_np
        )
        sens_path = out_dir / "adjoint_sensitivities.npz"
        save_kwargs: dict[str, np.ndarray] = {
            "loss": np.asarray(res.loss, dtype=np.float64),
            "hour_grads": hour_grads_np,
            "total_grad": total_grad_np,
            "total_grad_by_species": total_grad_by_species,
            "ctrl_species": np.asarray(ctrl_names, dtype=str),
            "spatial_controls": np.asarray(args.spatial_controls, dtype=np.bool_),
            "receptor_mask": receptor_mask_np,
            "hour_weights": hour_weights_np,
            "hours": run_hours_np,
        }
        _append_state0_fields(save_kwargs, state0_grad=res.state0_grad)
        np.savez(sens_path, **save_kwargs)
        summary.update(
            {
                "loss": float(res.loss),
                "ctrl_species": ctrl_names,
                "total_grad": [float(x) for x in total_grad_by_species],
                "total_wall_s": total_wall,
                "peak_vram_gb": _peak_vram_gb(),
                "output_file": str(sens_path),
            }
        )
        print(
            f"Adjoint complete in {total_wall:.2f}s | loss={float(res.loss):.6f} | "
            f"total_grad_by_species={summary['total_grad']}",
            flush=True,
        )

    elif args.mode in ("ddm", "hddm", "hvp"):
        hour_tangents_np = _build_hour_tangents(
            n_hours=n_hours,
            ny=ny,
            nx=nx,
            ctrl_names=ctrl_names,
            spatial_controls=bool(args.spatial_controls),
            start_hour=args.start_hour,
            tangent_weights_spec=args.tangent_weights,
            tangent_hours_spec=args.tangent_hours,
            tangent_mask_path=args.tangent_mask,
            tangent_file_path=args.tangent_file,
        )
        hour_tangents_jnp = [jnp.asarray(hour_tangents_np[h], dtype=jnp.float64) for h in range(n_hours)]

        if args.mode == "ddm":
            u_one = jnp.ones(ctrl_shape, dtype=jnp.float64)
            zero_state_dot = _zero_jvp_tangent(state0)
            init_state_dot = (
                _load_state0_tangent(args.state0_tangent, state0, zero_template=zero_state_dot)
                if args.state0_tangent is not None
                else zero_state_dot
            )

            @jax.jit
            def _ddm_hour(st, st_dot, u, u_dot, ms, me, w_h):
                def _f(s_in, u_in):
                    hr = _hour_step_ctrl(s_in, u_in, (ms, me))
                    val = _hour_loss(hr, w_h)
                    return hr.state_end, val

                return jax.jvp(_f, (st, u), (st_dot, u_dot))

            st, st_dot = state0, init_state_dot
            loss_acc = 0.0
            loss_dot_acc = 0.0
            for offset in range(n_hours):
                ms, me = _load_met_pair(offset)
                (st, v), (st_dot, v_dot) = _ddm_hour(
                    st, st_dot, u_one, hour_tangents_jnp[offset], ms, me, hour_loss_aux[offset]
                )
                jax.block_until_ready(v_dot)
                loss_acc += float(v)
                loss_dot_acc += float(v_dot)
            total_wall = time.perf_counter() - t_sens_start
            sens_path = out_dir / "ddm_sensitivities.npz"
            np.savez(
                sens_path,
                loss=np.asarray(loss_acc, dtype=np.float64),
                loss_dot=np.asarray(loss_dot_acc, dtype=np.float64),
                ctrl_species=np.asarray(ctrl_names, dtype=str),
                tangent=hour_tangents_np,
                receptor_mask=receptor_mask_np,
                hour_weights=hour_weights_np,
                hours=run_hours_np,
            )
            summary.update(
                {
                    "loss": loss_acc,
                    "loss_dot": loss_dot_acc,
                    "ctrl_species": ctrl_names,
                    "total_wall_s": total_wall,
                    "peak_vram_gb": _peak_vram_gb(),
                    "output_file": str(sens_path),
                }
            )
            print(f"DDM complete in {total_wall:.2f}s | loss={loss_acc:.6f} | dL/du={loss_dot_acc:.6e}", flush=True)

        elif args.mode == "hddm":
            u_one = jnp.ones(ctrl_shape, dtype=jnp.float64)
            zero_st = _zero_jvp_tangent(state0)
            init_st_dot = (
                _load_state0_tangent(args.state0_tangent, state0, zero_template=zero_st)
                if args.state0_tangent is not None
                else zero_st
            )

            @jax.jit
            def _hddm_hour(st, st_d1, st_d2, st_d12, u, u_d1, ms, me, w_h):
                def _f(s_in, u_in):
                    hr = _hour_step_ctrl(s_in, u_in, (ms, me))
                    val = _hour_loss(hr, w_h)
                    return hr.state_end, val

                def _jvp1(s_in, s_t, u_in, u_t):
                    return jax.jvp(_f, (s_in, u_in), (s_t, u_t))

                zero_u = jnp.zeros_like(u_d1)
                return jax.jvp(
                    _jvp1,
                    (st, st_d1, u, u_d1),
                    (st_d2, st_d12, u_d1, zero_u),
                )

            st, st_d1, st_d2, st_d12 = state0, init_st_dot, init_st_dot, zero_st
            loss_acc = 0.0
            d1_acc = 0.0
            d2_acc = 0.0
            for offset in range(n_hours):
                ms, me = _load_met_pair(offset)
                ((st, v), (st_d1, v_d1)), ((st_d2, _), (st_d12, v_d2)) = _hddm_hour(
                    st, st_d1, st_d2, st_d12, u_one, hour_tangents_jnp[offset], ms, me, hour_loss_aux[offset]
                )
                jax.block_until_ready(v_d2)
                loss_acc += float(v)
                d1_acc += float(v_d1)
                d2_acc += float(v_d2)
            total_wall = time.perf_counter() - t_sens_start
            sens_path = out_dir / "hddm_sensitivities.npz"
            np.savez(
                sens_path,
                loss=np.asarray(loss_acc, dtype=np.float64),
                d1_loss=np.asarray(d1_acc, dtype=np.float64),
                d2_loss=np.asarray(d2_acc, dtype=np.float64),
                ctrl_species=np.asarray(ctrl_names, dtype=str),
                tangent=hour_tangents_np,
                receptor_mask=receptor_mask_np,
                hour_weights=hour_weights_np,
                hours=run_hours_np,
            )
            summary.update(
                {
                    "loss": loss_acc,
                    "d1_loss": d1_acc,
                    "d2_loss": d2_acc,
                    "ctrl_species": ctrl_names,
                    "total_wall_s": total_wall,
                    "peak_vram_gb": _peak_vram_gb(),
                    "output_file": str(sens_path),
                }
            )
            print(f"HDDM complete in {total_wall:.2f}s | loss={loss_acc:.6f} | d1={d1_acc:.6e} | d2={d2_acc:.6e}", flush=True)

        elif args.mode == "hvp":
            zero_state_typed = jax.tree_util.tree_map(jnp.zeros_like, state0)
            init_state_dot = (
                _load_state0_tangent(args.state0_tangent, state0, zero_template=zero_state_typed)
                if args.state0_tangent is not None
                else zero_state_typed
            )
            ckpt_meta["tangent_fingerprint"] = _fingerprint_arrays(hour_tangents_jnp)
            ckpt_meta["state0_tangent_fingerprint"] = _fingerprint_state3d(init_state_dot)
            hour_controls = [jnp.ones(ctrl_shape, dtype=jnp.float64) for _ in range(n_hours)]
            res = run_hourly_hvp(
                _hour_step_ctrl,
                state0,
                init_state_dot,
                hour_controls,
                hour_tangents_jnp,
                n_hours,
                hour_static=_load_met_pair,
                hour_loss_fn=_hour_loss,
                hour_loss_aux=hour_loss_aux,
                init_wdep=cldproc_enabled,
                checkpoint_dir=args.checkpoint_dir,
                reverse_checkpoint_every=args.reverse_checkpoint_every,
                resume=bool(args.resume),
                checkpoint_meta=ckpt_meta,
                allow_checkpoint_mismatch=bool(args.allow_checkpoint_mismatch),
            )
            jax.block_until_ready(res.loss_dot)
            total_wall = time.perf_counter() - t_sens_start
            hour_grads_np = np.stack([np.asarray(g, dtype=np.float64) for g in res.hour_grads], axis=0)
            hour_hvps_np = np.stack([np.asarray(h, dtype=np.float64) for h in res.hour_hvps], axis=0)
            total_grad_np = np.sum(hour_grads_np, axis=0)
            total_hvp_np = np.sum(hour_hvps_np, axis=0)
            total_grad_by_species = (
                np.sum(total_grad_np, axis=(0, 1)) if args.spatial_controls else total_grad_np
            )
            total_hvp_by_species = (
                np.sum(total_hvp_np, axis=(0, 1)) if args.spatial_controls else total_hvp_np
            )
            sens_path = out_dir / "hvp_sensitivities.npz"
            save_kwargs_hvp: dict[str, np.ndarray] = {
                "loss": np.asarray(res.loss, dtype=np.float64),
                "loss_dot": np.asarray(res.loss_dot, dtype=np.float64),
                "hour_grads": hour_grads_np,
                "hour_hvps": hour_hvps_np,
                "total_grad": total_grad_np,
                "total_hvp": total_hvp_np,
                "total_grad_by_species": total_grad_by_species,
                "total_hvp_by_species": total_hvp_by_species,
                "ctrl_species": np.asarray(ctrl_names, dtype=str),
                "spatial_controls": np.asarray(args.spatial_controls, dtype=np.bool_),
                "tangent": hour_tangents_np,
                "receptor_mask": receptor_mask_np,
                "hour_weights": hour_weights_np,
                "hours": run_hours_np,
            }
            _append_state0_fields(
                save_kwargs_hvp, state0_grad=res.state0_grad, state0_hvp=res.state0_hvp
            )
            np.savez(sens_path, **save_kwargs_hvp)
            summary.update(
                {
                    "loss": float(res.loss),
                    "loss_dot": float(res.loss_dot),
                    "ctrl_species": ctrl_names,
                    "total_grad": [float(x) for x in total_grad_by_species],
                    "total_hvp": [float(x) for x in total_hvp_by_species],
                    "total_wall_s": total_wall,
                    "peak_vram_gb": _peak_vram_gb(),
                    "output_file": str(sens_path),
                }
            )
            print(
                f"HVP complete in {total_wall:.2f}s | loss={float(res.loss):.6f} | "
                f"d1={float(res.loss_dot):.6e} | sum(HVP)={float(np.sum(hour_hvps_np)):.6e}",
                flush=True,
            )

    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
