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
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from cmaq_jax.aelmo import compute_aelmo, save_aconc_and_aelmo_npz
from cmaq_jax.aero import build_aero_mech_map, compute_pm25
from cmaq_jax.aero_data import check_aero_icbc
from cmaq_jax.isorropia import isorropia_compat_from_config
from cmaq_jax.aq_data import build_aq_data_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import (
    format_cmaq_jax_banner,
    parse_bool_or_auto,
    parse_int_or_auto,
    parse_yaml_only_config,
    save_resolved_config,
)
from cmaq_jax.hardware import format_auto_chunk_summary, resolve_auto_chunk_profile
from cmaq_jax.driver_3d import (
    scale_met_biog_emissions,
    EBIStepDiagnostics,
    Grid3D,
    HourlyStepOutput,
    Met3D,
    ROS3StepDiagnostics,
    ROS3UnfinishedError,
    State3D,
    _atomic_write_json,
    _mark_checkpoint_aborted,
    _merge_opt_ebi_step_diagnostics,
    _merge_opt_ros3_step_diagnostics,
    _normalize_state3d,
    _save_ros3_diag_npz_atomic,
    _save_state3d_npz_atomic,
    cast_state3d_for_precision,
    collect_bundle_defaults_in_use,
    resolve_kz_per_step_mode,
    resolve_phot_o3_column_timing,
    resolve_phot_surface_albedo_mode,
    resolve_solar_per_step_mode,
    run_3d_hour,
    run_hourly_adjoint,
    run_hourly_hvp,
)
from cmaq_jax.io_cmaq import (
    HourlyBundleLoader,
    load_bundle_mech_name,
    load_cmaq_cgrid_state,
    load_grid_metadata,
    load_init_state_bundle,
    load_init_state_metadata,
    load_media_conc,
    resolve_bundle_hour_timestamp,
    save_init_state_bundle,
)
from cmaq_jax.stage import AbfluxState
from cmaq_jax.mechanisms import (
    DEFAULT_MECHANISM,
    SUPPORTED_MECHANISMS,
    get_mechanism_spec,
    normalize_mechanism_name,
)
from cmaq_jax.phot_data import load_csqy_data, load_optics_data, seasonal_strat_o3_min
from cmaq_jax.solvers.ros3 import ROS3Config

_DEFAULT_ROS3 = ROS3Config()
_REPO_ROOT = Path(__file__).resolve().parents[1]

# Species families for per-family ROS3 positivity-clamp diagnostics
_N_FAMILY_SPECIES: frozenset[str] = frozenset(
    {
        "NO", "NO2", "NO3", "N2O5", "HONO", "HNO3", "PNA", "HNO4",
        "PAN", "PANX", "OPAN", "MPAN", "NTR1", "NTR2", "INTR", "CRON",
        "CLNO2", "CLNO3", "BRNO2", "BRNO3", "INO2", "INO3", "NH3",
    }
)
_S_FAMILY_SPECIES: frozenset[str] = frozenset(
    {"SO2", "SULF", "SULRXN", "DMS", "DMSO", "MSA", "H2S"}
)


def _get_git_provenance(repo_root: Path = _REPO_ROOT) -> tuple[str | None, bool | None]:
    """Return ``(git_sha, git_dirty)`` for ``repo_root``, or ``(None, None)`` if unavailable."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return (sha or None), bool(status)
    except Exception:
        return None, None


def _summarize_ros3_diag(
    diag: ROS3StepDiagnostics | None,
    species_names: Sequence[str],
    *,
    top_k: int = 20,
) -> dict[str, object] | None:
    """Convert a :class:`ROS3StepDiagnostics` PyTree into a JSON-serializable summary."""
    if diag is None:
        return None
    clamped = np.asarray(jax.device_get(diag.clamped_mass_by_species), dtype=np.float64).ravel()
    names = [str(s).upper() for s in species_names]
    by_spc: dict[str, float] = {}
    n_fam = 0.0
    s_fam = 0.0
    if clamped.size == len(names):
        nonzero_idx = np.flatnonzero(clamped > 0.0)
        order = nonzero_idx[np.argsort(-clamped[nonzero_idx])]
        for idx in order[:top_k]:
            by_spc[names[int(idx)]] = float(clamped[int(idx)])
        for idx, nm in enumerate(names):
            val = float(clamped[idx])
            if val <= 0.0:
                continue
            if nm in _N_FAMILY_SPECIES:
                n_fam += val
            if nm in _S_FAMILY_SPECIES:
                s_fam += val
    return {
        "unfinished_cells": int(diag.unfinished_cells),
        "max_shortfall_s": float(diag.max_shortfall_s),
        "max_steps_used": int(diag.max_steps_used),
        "clamped_mass_by_species_ppm": by_spc,
        "clamped_mass_families_ppm": {
            "N_species_ppm": float(n_fam),
            "S_species_ppm": float(s_fam),
        },
    }


def _summarize_ebi_diag(
    diag: EBIStepDiagnostics | None,
) -> dict[str, object] | None:
    """Convert an :class:`EBIStepDiagnostics` PyTree into a JSON-serializable summary."""
    if diag is None:
        return None
    return {
        "total_iterations": int(diag.total_iterations),
        "max_iterations": int(diag.max_iterations),
        "max_nbkups": int(diag.max_nbkups),
        "failed_cells": int(diag.failed_cells),
        "extra_minutes_total": float(diag.extra_minutes_total),
        "max_extra_minutes": float(diag.max_extra_minutes),
        "cells_with_extra_min": int(diag.cells_with_extra_min),
    }


def _check_ebi_failed_guard(
    *,
    fail_on_unfinished: bool,
    failed_cells: int,
    mode: str,
) -> None:
    if fail_on_unfinished and failed_cells > 0:
        raise RuntimeError(
            f"EBI failed convergence (DTC <= DTMIN) in {failed_cells} (step, cell) evaluation(s) "
            f"during mode={mode!r} with fail_on_ros3_unfinished enabled."
        )


def _check_ros3_unfinished_guard(
    *,
    fail_on_unfinished: bool,
    unfinished_cells: int,
    max_shortfall_s: float,
    mode: str,
) -> None:
    if fail_on_unfinished and unfinished_cells > 0:
        raise RuntimeError(
            f"ROS3 exhausted max_steps in {unfinished_cells} (step, cell) evaluation(s) "
            f"(max_shortfall={max_shortfall_s:.3f}s) during mode={mode!r} with "
            "--fail-on-ros3-unfinished enabled."
        )


def _report_hour_sanity(
    hour: int,
    hr_out: HourlyStepOutput,
    args: argparse.Namespace,
    *,
    grid_shape: tuple[int, int, int],
    het_names: Sequence[str],
    hour_rec: dict[str, object],
) -> list[str]:
    """Evaluate per-hour runtime sanity diagnostics at host sync and print any warnings."""
    from cmaq_jax.sanity import SanityConfig, format_sanity_warnings

    cfg = getattr(args, "sanity", None)
    if not isinstance(cfg, SanityConfig) or not cfg.enabled:
        return []
    if hr_out.sanity_diag is None and hr_out.ebi_diag is None:
        return []
    warn_lines, sanity_rec = format_sanity_warnings(
        hr_out.sanity_diag,
        cfg,
        grid_shape=grid_shape,
        het_names=het_names,
        ebi_diag=hr_out.ebi_diag,
        hour=hour,
    )
    hour_rec["sanity"] = sanity_rec
    for line in warn_lines:
        print(line, flush=True)
    return warn_lines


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

    met = dataclasses.replace(met, emis=emis, nr_emis=nr_emis, aero_emis=aero_emis)
    # Per-step BEIS4 biogenics live in met.beis_met, not in emis (CMAQ GET_BEIS timing)
    return scale_met_biog_emissions(
        met, scale, ctrl_gas_idx, emis_layer_mode=emis_layer_mode
    )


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
    p.add_argument(
        "--start-hour",
        type=int,
        default=None,
        help="Starting hourly bundle index (default: 0 for new start, or auto-inferred from resume_from).",
    )
    p.add_argument("--dt-sec", type=float, default=300.0, help="Synchronization step [s] (default: 300.0).")
    p.add_argument("--steps-per-hour", type=int, default=12, help="Sync steps per hour (default: 12).")
    p.add_argument(
        "--chem-chunk-size",
        type=parse_int_or_auto,
        default="auto",
        help="Cell chunk size for chem_3d_step (default: 'auto' hardware-tuned).",
    )
    p.add_argument(
        "--aero-chunk-z",
        type=parse_int_or_auto,
        default="auto",
        help="Vertical layer chunk size for aero_3d_step (default: 'auto' hardware-tuned).",
    )
    p.add_argument(
        "--phot-chunk-y",
        type=parse_int_or_auto,
        default="auto",
        help="Row chunk size for phot_3d_step (default: 'auto' hardware-tuned).",
    )
    p.add_argument(
        "--cld-chunk-y",
        type=parse_int_or_auto,
        default="auto",
        help="Row chunk size for cldproc_3d_step (default: 'auto' hardware-tuned).",
    )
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
    p.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help=(
            "Optional restart checkpoint to resume from: either a float64 CMAQ-JAX "
            "restart_hour_*.npz (same-bundle or timestamp-matched cross-bundle) or an "
            "EPA CMAQ CCTM_CGRID*.nc IOAPI NetCDF file."
        ),
    )
    p.add_argument(
        "--resume-tstep",
        type=int,
        default=None,
        help="Optional explicit timestep index when --resume-from points to a multi-step CMAQ CGRID NetCDF.",
    )
    p.add_argument(
        "--media-conc",
        type=Path,
        default=None,
        help=(
            "Optional CMAQ CCTM_MEDIA_CONC*.nc or CMAQ-JAX restart_hour_*.npz supplying "
            "STAGE NH3 bidirectional soil Gamma1/Gamma2 when resuming from a CGRID NetCDF or overriding soil state."
        ),
    )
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
    p.add_argument(
        "--chem-solver",
        type=str,
        choices=("ros3", "ebi"),
        default="ros3",
        help=(
            "Gas-phase chemistry integrator: 'ros3' (default, differentiable) or "
            "'ebi' (CMAQ v6.0 EBI for cb6r5_ae7_aq, forward-only)."
        ),
    )
    p.add_argument(
        "--chem-sort",
        type=str,
        choices=("none", "no_conc", "step_count"),
        default="none",
        help=(
            "Which cells share a chemistry chunk (speed only): 'none' (default, grid order), "
            "'no_conc' (sorted by NO) or 'step_count' (sorted by the last step's solver count)."
        ),
    )
    p.add_argument(
        "--rtol",
        type=float,
        default=_DEFAULT_ROS3.rtol,
        help=f"ROS3 relative tolerance (default: {_DEFAULT_ROS3.rtol:g}).",
    )
    p.add_argument(
        "--atol",
        type=float,
        default=_DEFAULT_ROS3.atol,
        help=f"ROS3 absolute tolerance [ppm] (default: {_DEFAULT_ROS3.atol:g}).",
    )
    p.add_argument(
        "--ros3-dt-min",
        type=float,
        default=_DEFAULT_ROS3.dt_min,
        help=f"ROS3 minimum internal substep in minutes (default: {_DEFAULT_ROS3.dt_min:g}).",
    )
    p.add_argument(
        "--ros3-max-steps",
        type=int,
        default=_DEFAULT_ROS3.max_steps,
        help=f"ROS3 maximum internal substeps (default: {_DEFAULT_ROS3.max_steps}).",
    )
    p.add_argument(
        "--fail-on-ros3-unfinished",
        action="store_true",
        help="Raise RuntimeError if any cell exhausts ros3_max_steps (checked in all modes; fails fast after forward sweep in adjoint/hvp).",
    )
    p.add_argument(
        "--track-ros3-clamped-mass",
        type=parse_bool_or_auto,
        default="auto",
        help=(
            "Track per-species ROS3 positivity-clamped mass inside the while_loop carry: "
            "'auto' (True in forward/ddm/hddm, False in adjoint/hvp to save reverse checkpoint VRAM), "
            "or explicit true/false."
        ),
    )
    p.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        help="Optional directory for jax.profiler.trace wrapping the first warm hour (hour 2, or hour 1 if hours==1).",
    )
    p.add_argument(
        "--vram-headroom-gb",
        type=float,
        default=0.0,
        help="Extra GPU/CPU memory headroom [GiB] reserved before auto-chunking (default: 0.0).",
    )
    p.add_argument(
        "--max-vram-gb",
        type=float,
        default=None,
        help="Optional cap [GiB] on assumed GPU VRAM for auto-chunking on shared GPUs.",
    )
    p.add_argument("--vdiff-max-substeps", type=int, default=64, help="Bounded ACM2 VDIFF substep budget (default: 64).")
    p.add_argument("--hadv-max-substeps", type=int, default=16, help="Bounded HADV substep budget (default: 16).")
    p.add_argument("--hadv-cfl", type=float, default=0.95, help="Courant limit for adaptive HADV substeps (CMAQ CTM_ADV_CFL). Default 0.95 as in the EPA CMAQ v6.0 run scripts (CMAQ's code default is 0.75).")
    p.add_argument("--hdiff-max-substeps", type=int, default=32, help="Bounded HDIFF substep budget (default: 32).")
    p.add_argument("--grav-setl-max-substeps", type=int, default=11, help="Bounded GRAV_SETL CFL substep budget (default: 11).")
    p.add_argument("--vdiff-n-substeps", type=int, default=None, help="Optional fixed static VDIFF substep count for jump-free AD.")
    p.add_argument("--hadv-n-substeps", type=int, default=None, help="Optional fixed static HADV substep count for jump-free AD.")
    p.add_argument("--hdiff-n-substeps", type=int, default=None, help="Optional fixed static HDIFF substep count for jump-free AD.")
    p.add_argument("--grav-setl-n-substeps", type=int, default=None, help="Optional fixed static GRAV_SETL substep count for jump-free AD.")
    p.add_argument("--volinorg-n-substeps", type=int, default=None, help="Optional fixed static VOLINORG substep count.")
    p.add_argument("--disable-aero", action="store_true", help="Run gas-phase + inline photolysis only (disable AERO7).")
    p.add_argument("--disable-grav-setl", action="store_true", help="Disable aerosol gravitational settling (CTM_GRAV_SETL).")
    p.add_argument("--disable-pvo3", action="store_true", default=True, help="Upper-tropospheric PV O3 scaling is off by default, as in the EPA CMAQ v6.0 run scripts (CTM_PVO3 N); set `pvo3: true` to use it when the bundle contains PV.")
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
        "--phot-aero-optics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CMAQ v6.0 inline aerosol optical properties (GET_AERO_DATA + FAST_OPTICS) inside PHOT (default: True).",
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
        "--isorropia-reverse-bugfix",
        action="store_true",
        help=(
            "Fix CMAQ v6.0's ISORROPIA reverse-mode bug for coarse particles (ISRP4R sulfate-poor branches never "
            "set W, so activity coefficients fall back to CALCACT1 with GAMA=0.1). Default False reproduces "
            "CMAQ v6.0 exactly. CALCM8 sequential sodium allocation is always used, as in CMAQ and GEOS-Chem."
        ),
    )
    p.add_argument(
        "--aero-icbc-check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Apply CMAQ v6.0 CHECK_AERO_ICBC (AERO_DATA.F) modal size-distribution check to "
            "initial conditions at new start and lateral boundary conditions each sync step (default: True)."
        ),
    )
    p.add_argument(
        "--bc-aero-m2wet",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "CMAQ BC_AERO_M2WET flag: False (default, EPA) treats boundary-condition M2 as dry; "
            "True treats it as wet."
        ),
    )
    p.add_argument(
        "--bc-aero-m2use",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "CMAQ BC_AERO_M2USE flag: True (default, EPA) uses boundary-condition M2 to diagnose "
            "sigma_g; False overwrites M2 using default sigma_g."
        ),
    )
    p.add_argument(
        "--isorropia-sulfate-poor",
        type=str,
        choices=("cmaq", "exact"),
        default="cmaq",
        help=(
            "Forward-mode ISORROPIA II solver in sulfate-poor subcase O7: "
            "'cmaq' (default) reproduces CMAQ v6.0 Fortran CALCO7 (isofwd.f:7285-7520: PSI4>=0 clamp, "
            "HSO4-=0 during iteration, single post-convergence CALCHS4); "
            "'exact' solves exact simultaneous gas-aerosol equilibrium in O7 while keeping CALCM8 on."
        ),
    )
    p.add_argument(
        "--isorropia-p13",
        type=str,
        choices=("exact", "cmaq"),
        default="cmaq",
        help=(
            "Forward-mode ISORROPIA II solver in crustal-rich subcase P13 (SO4RAT>=2, CRNARAT>=2, CRRAT>2): "
            "'cmaq' (default) reproduces CMAQ v6.0 CALCP13 (isofwd.f:11572-11862), which holds the chloride and nitrate "
            "of its pre-allocated Na, Ca, K and Mg salts as non-volatile; "
            "'exact' solves exact simultaneous gas-aerosol equilibrium."
        ),
    )
    p.add_argument(
        "--isorropia-reverse",
        type=str,
        choices=("cmaq", "exact"),
        default="cmaq",
        help=(
            "Coarse-mode reverse ISORROPIA II and CALC_H2O mode: "
            "'cmaq' (default) reproduces CMAQ v6.0 ISRP1R..4R (CALCV7/CALCU8/CALCW13/CALCL9/CALCK4/CALCQ5/CALCR6) "
            "and CALC_H2O salt pairing, CAI=0 charge balance, neutral H+ reset, and 4-sweep activity loops "
            "(cannot be combined with isorropia_reverse_bugfix=true); "
            "'exact' uses the simultaneous Newton/IFT reverse solver and residual-Ca salt pairing."
        ),
    )
    p.add_argument(
        "--enable-sfc-hono",
        type=parse_bool_or_auto,
        default="auto",
        help=(
            "CMAQ v6.0 CTM_SFC_HONO coupled surface heterogeneous 2 NO2 -> HONO + HNO3 reaction in VDIFF. "
            "'auto' (default) turns it on, as in the EPA run scripts, whenever the bundle has PURB and LAI and "
            "the mechanism has HONO and HNO3 (every MCIP-derived bundle does), and prints a note if not; "
            "true requires those inputs; false turns it off (CMAQ's code default)."
        ),
    )
    p.add_argument(
        "--kz-per-step",
        type=parse_bool_or_auto,
        default="auto",
        help=(
            "Recompute vertical eddy diffusivity (Kz), MOLI/HOL, KZMIN, LPBL, and CONVCT at every "
            "sync-step midpoint from time-interpolated met (CMAQ GET_MET -> EDDYX). "
            "'auto' (default) turns it on whenever the bundle provides USTAR (with HFX/LH or HOL) "
            "and prints one note otherwise; true requires those inputs; false uses hourly-interpolated Kz."
        ),
    )
    p.add_argument(
        "--solar-per-step",
        type=parse_bool_or_auto,
        default="auto",
        help=(
            "Recompute solar zenith angle, lsunlight, and Earth-Sun distance at every sync-step midpoint "
            "(CMAQ phot.F -> UPDATE_SUN -> SOLEFM3/GETZEN2 for photolysis, and ASX_DATA_MOD -> CZANGLE "
            "for cloud cosz). 'auto' (default) turns it on whenever grid lat/lon and timestamps are "
            "present and prints one note otherwise; true requires those inputs; false uses hourly-interpolated cos_sza."
        ),
    )
    p.add_argument(
        "--phot-surface-albedo",
        type=parse_bool_or_auto,
        default="auto",
        help=(
            "Compute CMAQ spectral surface albedo every sync step from collapsed LUFRAC weights in grid.npz "
            "(PHOTOLYSIS_ALBEDO.F: zenith, seasonal, snow, sea-ice, and MAXIMUM_ALBEDO terms). "
            "'auto' (default) turns it on when grid.phot_alb_ref is present and falls back to fixed "
            "default_alb (0.05/0.10) with a WARNING otherwise; true requires phot_alb_ref; false uses fixed default_alb."
        ),
    )
    p.add_argument(
        "--phot-o3-column-timing",
        type=str,
        choices=("cmaq", "interpolate", "auto"),
        default="cmaq",
        help=(
            "Total ozone column map timing for inline photolysis: 'cmaq' (default) reproduces CMAQ o3totcol.f's "
            "date-locked daily OMI map pair (selected for 00 UTC of each date, extrapolating linearly after ~12 UTC); "
            "'interpolate' uses hourly interpolated phot_total_o3_col (maps re-bracketed at each time). "
            "When daily OMI maps are absent from grid.npz, 'cmaq'/'auto' warns and falls back to 'interpolate'."
        ),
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
        "--checkpoint-chunks",
        type=parse_bool_or_auto,
        default="auto",
        help="Enable inner chunk-level rematerialization ('auto' = hardware/mode-tuned, or true/false).",
    )
    p.add_argument(
        "--checkpoint-operators",
        type=parse_bool_or_auto,
        default="auto",
        help="Enable per-operator rematerialization inside step_3d ('auto' = hardware/mode-tuned, or true/false).",
    )
    return p


def _resolve_resume_path(resume_from: Path) -> Path:
    """Accept either a restart file (``.npz``/``.nc``) or a prior run directory (latest ``restart_hour_*.npz``)."""
    p = Path(resume_from)
    if p.is_dir():
        cands = sorted(p.glob("restart_hour_*.npz"))
        if not cands:
            raise FileNotFoundError(
                f"resume_from directory {p} contains no restart_hour_*.npz checkpoints."
            )
        return cands[-1]
    if not p.is_file():
        raise FileNotFoundError(f"resume_from path does not exist: {p}")
    return p


def _infer_start_hour_from_timestamp(
    grid_meta: dict[str, object],
    target_ts: Sequence[int],
    n_avail: int,
) -> int | None:
    """Find the hour index in ``0..n_avail-1`` whose canonical UTC timestamp matches ``target_ts``."""
    want = (int(target_ts[0]), int(target_ts[1]))
    for h in range(n_avail):
        ts_h = resolve_bundle_hour_timestamp(grid_meta, h)
        if ts_h == want:
            return h
    return None


def main(argv: Sequence[str] | str | Path | None = None) -> dict[str, object]:
    args = parse_yaml_only_config(
        build_arg_parser(),
        argv,
        section="run",
        required_fields=("bundle_dir", "output_dir"),
        description="CMAQ-JAX 3D forward and sensitivity runner (YAML config driven).",
        template_hint="configs/run_12se1.yaml",
    )

    jax.config.update("jax_enable_x64", True)
    if args.precision == "mixed":
        jax.config.update("jax_default_matmul_precision", "highest")
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(args.cache_dir))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_mech = load_bundle_mech_name(args.bundle_dir)
    if args.mech is not None and bundle_mech is not None:
        if normalize_mechanism_name(args.mech) != normalize_mechanism_name(bundle_mech):
            raise ValueError(
                f"Mechanism mismatch: requested mech={args.mech!r} but bundle "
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
    no_idx = spc.get("NO")
    hono_idx = spc.get("HONO")
    hno3_idx = spc.get("HNO3")

    loader = HourlyBundleLoader(
        args.bundle_dir,
        n_spc=model.mech.n_species,
        prefetch=(not args.no_prefetch),
    )
    grid: Grid3D = loader.grid
    grid_meta = load_grid_metadata(args.bundle_dir)
    bundle_fp = _fingerprint_bundle(args.bundle_dir)
    expected_grid = [int(v) for v in loader.init_state.conc.shape[:3]]
    n_avail = len(loader)

    # Resolve directory resume_from (auto-pick latest restart_hour_*.npz) and optional auto start_hour
    resolved_resume_path: Path | None = (
        _resolve_resume_path(args.resume_from) if args.resume_from is not None else None
    )
    if args.start_hour is None:
        inferred_sh: int | None = None
        if resolved_resume_path is not None:
            if resolved_resume_path.suffix.lower() in (".nc", ".ncf"):
                _, _tmp_meta = load_cmaq_cgrid_state(
                    resolved_resume_path,
                    model.mech.species,
                    spatial_shape=(expected_grid[0], expected_grid[1], expected_grid[2]),
                    t_idx=args.resume_tstep,
                )
                cgrid_ts0 = _tmp_meta.get("restart_timestamp")
                if cgrid_ts0 is not None:
                    inferred_sh = _infer_start_hour_from_timestamp(grid_meta, cgrid_ts0, n_avail)
            else:
                _rm = load_init_state_metadata(resolved_resume_path)
                same_b = (
                    "bundle_fingerprint" not in _rm
                    or str(_rm["bundle_fingerprint"]) == bundle_fp
                )
                if same_b and "restart_hour" in _rm:
                    inferred_sh = int(_rm["restart_hour"])
                elif "restart_timestamp" in _rm:
                    inferred_sh = _infer_start_hour_from_timestamp(
                        grid_meta, _rm["restart_timestamp"], n_avail
                    )
        args.start_hour = 0 if inferred_sh is None else int(inferred_sh)

    if resolved_resume_path is not None:
        args.resume_from = resolved_resume_path
    resolved_cfg_path = save_resolved_config(out_dir, section="run", args=args)

    start_ts = resolve_bundle_hour_timestamp(grid_meta, args.start_hour)
    ic_start_hour_mismatch = (args.start_hour > 0) and (resolved_resume_path is None)
    if ic_start_hour_mismatch:
        print(
            f"WARNING: start_hour={args.start_hour} with no resume_from checkpoint; "
            f"pairing bundle hour-0 initial chemical state with hour-{args.start_hour} "
            "meteorology/emissions. Set resume_from to restart_hour_"
            f"{args.start_hour:04d}.npz (or start from start_hour: 0 with objective_hours) "
            "for a physically matched trajectory.",
            flush=True,
        )
    force_abflux_fert_h0 = False
    is_new_start = False
    if resolved_resume_path is not None:
        resume_p = resolved_resume_path
        if resume_p.suffix.lower() in (".nc", ".ncf"):
            state0, cgrid_meta = load_cmaq_cgrid_state(
                resume_p,
                model.mech.species,
                aero_table=None if args.disable_aero else aero_table,
                nr_names=None if args.disable_aero else aero_map.nr_names,
                spatial_shape=(expected_grid[0], expected_grid[1], expected_grid[2]),
                t_idx=args.resume_tstep,
                target_ts=start_ts,
                media_conc_path=args.media_conc,
            )
            cgrid_ts = cgrid_meta.get("restart_timestamp")
            if cgrid_ts is not None and start_ts is not None:
                if [int(cgrid_ts[0]), int(cgrid_ts[1])] != [int(start_ts[0]), int(start_ts[1])]:
                    msg = (
                        f"--resume-from={resume_p} CGRID timestamp mismatch: "
                        f"file={cgrid_ts!r} != target_bundle={list(start_ts)!r}"
                    )
                    if args.allow_checkpoint_mismatch:
                        print(f"WARNING: {msg} (continuing due to --allow-checkpoint-mismatch)", flush=True)
                    else:
                        raise ValueError(msg + ". Pass --allow-checkpoint-mismatch to override.")
            if state0.abflux_state is None and loader.init_state.abflux_state is not None:
                print(
                    "WARNING: --resume-from CGRID NetCDF does not contain STAGE NH3 soil state "
                    "and --media-conc was not provided; inheriting bundle init_state.npz Gamma1/Gamma2.",
                    flush=True,
                )
                state0 = dataclasses.replace(state0, abflux_state=loader.init_state.abflux_state)
            elif (
                args.media_conc is not None
                and state0.abflux_state is not None
                and args.start_hour == 0
                and (start_ts is None or int(start_ts[1]) == 0)
            ):
                force_abflux_fert_h0 = True
        else:
            restart_meta = load_init_state_metadata(resume_p)
            cross_bundle_verified = False
            if restart_meta:
                rm_mismatches: list[str] = []
                if "mech" in restart_meta and str(restart_meta["mech"]) != mech_spec.name:
                    rm_mismatches.append(
                        f"mech: file={restart_meta['mech']!r} != current={mech_spec.name!r}"
                    )
                if "grid_shape" in restart_meta and list(restart_meta["grid_shape"]) != expected_grid:
                    rm_mismatches.append(
                        f"grid_shape: file={restart_meta['grid_shape']!r} != current={expected_grid!r}"
                    )
                same_bundle = (
                    "bundle_fingerprint" not in restart_meta
                    or str(restart_meta["bundle_fingerprint"]) == bundle_fp
                )
                if same_bundle:
                    if (
                        "restart_hour" in restart_meta
                        and int(restart_meta["restart_hour"]) != int(args.start_hour)
                    ):
                        rm_mismatches.append(
                            f"restart_hour: file={restart_meta['restart_hour']!r} != --start-hour={args.start_hour!r}"
                        )
                else:
                    restart_ts = restart_meta.get("restart_timestamp")
                    if restart_ts is not None and start_ts is not None:
                        if [int(restart_ts[0]), int(restart_ts[1])] == [
                            int(start_ts[0]),
                            int(start_ts[1]),
                        ]:
                            cross_bundle_verified = True
                            print(
                                f"Cross-bundle restart verified by UTC timestamp "
                                f"({start_ts[0]} {start_ts[1]:06d}): {resume_p}",
                                flush=True,
                            )
                        else:
                            rm_mismatches.append(
                                f"restart_timestamp: file={restart_ts!r} != target_bundle={list(start_ts)!r} "
                                "(cross-bundle restart requires matching UTC timestamp)"
                            )
                    else:
                        rm_mismatches.append(
                            "bundle_fingerprint: restart file was generated from a different input bundle"
                        )
                if rm_mismatches:
                    msg = (
                        f"--resume-from={resume_p} metadata mismatch: "
                        + "; ".join(rm_mismatches)
                    )
                    if args.allow_checkpoint_mismatch:
                        print(f"WARNING: {msg} (continuing due to --allow-checkpoint-mismatch)", flush=True)
                    else:
                        raise ValueError(msg + ". Pass --allow-checkpoint-mismatch to override.")
            state0, _ = load_init_state_bundle(resume_p)
            if args.media_conc is not None:
                g1_mc, g2_mc = load_media_conc(
                    args.media_conc,
                    ny=expected_grid[1],
                    nx=expected_grid[2],
                    target_ts=start_ts,
                )
                state0 = dataclasses.replace(
                    state0,
                    abflux_state=AbfluxState.from_gammas(
                        jnp.asarray(g1_mc, dtype=jnp.float64),
                        jnp.asarray(g2_mc, dtype=jnp.float64),
                    ),
                )
            if (
                (cross_bundle_verified or args.media_conc is not None)
                and state0.abflux_state is not None
                and args.start_hour == 0
                and (start_ts is not None and int(start_ts[1]) == 0)
            ):
                force_abflux_fert_h0 = True
    else:
        state0 = loader.init_state
        init_meta = load_init_state_metadata(args.bundle_dir / "init_state.npz")
        is_new_start = bool(init_meta.get("new_start", True))
        if args.media_conc is not None:
            g1_mc, g2_mc = load_media_conc(
                args.media_conc,
                ny=expected_grid[1],
                nx=expected_grid[2],
                target_ts=start_ts,
            )
            state0 = dataclasses.replace(
                state0,
                abflux_state=AbfluxState.from_gammas(
                    jnp.asarray(g1_mc, dtype=jnp.float64),
                    jnp.asarray(g2_mc, dtype=jnp.float64),
                ),
            )
            if args.start_hour == 0 and (start_ts is None or int(start_ts[1]) == 0):
                force_abflux_fert_h0 = True
    if args.disable_aero:
        state0 = dataclasses.replace(state0, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None)
    elif state0.aero is not None and is_new_start and args.aero_icbc_check:
        state0 = dataclasses.replace(
            state0,
            aero=check_aero_icbc(
                state0.aero,
                aero_table,
                lm2wet=False,
                use_m2=True,
                is_bc=False,
            ),
        )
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

    ros3_cfg = ROS3Config(
        rtol=args.rtol,
        atol=args.atol,
        dt_min=args.ros3_dt_min,
        max_steps=args.ros3_max_steps,
    )
    nz, ny, nx, _ = state0.conc.shape
    n_cells = nz * ny * nx
    chunk_profile = resolve_auto_chunk_profile(
        nz=nz,
        ny=ny,
        nx=nx,
        mode=args.mode,
        precision=args.precision,
        chem_solver=args.chem_solver,
        chem_chunk_size=args.chem_chunk_size,
        aero_chunk_z=args.aero_chunk_z,
        phot_chunk_y=args.phot_chunk_y,
        cld_chunk_y=args.cld_chunk_y,
        checkpoint_chunks=args.checkpoint_chunks,
        checkpoint_operators=args.checkpoint_operators,
        vram_headroom_gb=args.vram_headroom_gb,
        max_vram_gb=args.max_vram_gb,
    )
    chem_chunk = chunk_profile.chem_chunk_size
    aero_chunk = chunk_profile.aero_chunk_z
    phot_chunk = chunk_profile.phot_chunk_y
    cld_chunk = chunk_profile.cld_chunk_y
    ckpt_chunks = chunk_profile.checkpoint_chunks
    ckpt_ops = chunk_profile.checkpoint_operators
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
    phot_aero_optics_enabled = (
        bool(args.phot_aero_optics)
        and aero_enabled
        and (met_peek.phot_met is not None)
    )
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
    if args.enable_sfc_hono == "auto":
        # EPA run scripts set CTM_SFC_HONO Y; on whenever the inputs exist (all MCIP-derived bundles).
        sfc_hono_enabled = (
            hono_idx is not None
            and hno3_idx is not None
            and grid.purb is not None
            and (met_peek.lai is not None or met_peek.stage_aero_met is not None)
        )
        if not sfc_hono_enabled:
            print(
                "NOTE: sfc_hono=auto -> off: the bundle lacks PURB or LAI, or the mechanism lacks HONO/HNO3. "
                "The EPA run scripts use CTM_SFC_HONO=Y; re-preprocess with PURB and LAI to match."
            )
    else:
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
    kz_per_step_enabled, kz_per_step_source = resolve_kz_per_step_mode(
        args.kz_per_step, met_peek, label="kz_per_step"
    )
    solar_per_step_enabled, solar_per_step_source = resolve_solar_per_step_mode(
        args.solar_per_step, grid, met_peek, label="solar_per_step"
    )
    phot_surface_albedo_enabled, phot_surface_albedo_source = resolve_phot_surface_albedo_mode(
        args.phot_surface_albedo, grid, met_peek, label="phot_surface_albedo"
    )
    phot_o3_timing_mode, phot_o3_timing_source = resolve_phot_o3_column_timing(
        args.phot_o3_column_timing, grid, met_peek, label="phot_o3_column_timing"
    )
    vgtop_pa = loader.static_extras.get("vgtop")
    _strat_o3_cache: dict[int, jax.Array] = {}
    if vgtop_pa is not None and met_peek.solar_jdate is not None and int(np.asarray(met_peek.solar_jdate).item()) > 0:
        min_strat_o3_source = f"seasonal(VGTOP={float(vgtop_pa):.0f}Pa)"
    else:
        min_strat_o3_source = "default_0.55"

    def _min_strat_o3_for_met(m: Met3D) -> jax.Array:
        if vgtop_pa is None or m.solar_jdate is None:
            return jnp.asarray(0.55, dtype=jnp.float64)
        jd = int(np.asarray(m.solar_jdate).item())
        if jd <= 0:
            return jnp.asarray(0.55, dtype=jnp.float64)
        if jd not in _strat_o3_cache:
            _strat_o3_cache[jd] = jnp.asarray(
                seasonal_strat_o3_min(jd, float(vgtop_pa)), dtype=jnp.float64
            )
        return _strat_o3_cache[jd]

    min_strat_o3_init = float(np.asarray(_min_strat_o3_for_met(met_peek)).item())
    defaults_in_use = collect_bundle_defaults_in_use(
        grid,
        met_peek,
        loader.static_extras,
        kz_per_step_enabled=kz_per_step_enabled,
        kz_per_step_source=kz_per_step_source,
        solar_per_step_enabled=solar_per_step_enabled,
        phot_surface_albedo_enabled=phot_surface_albedo_enabled,
        phot_o3_column_timing=phot_o3_timing_mode,
        phot_o3_column_timing_source=phot_o3_timing_source,
        min_strat_o3_source="seasonal" if min_strat_o3_source.startswith("seasonal") else "default",
        sfc_hono_enabled=sfc_hono_enabled,
        sfc_hono_requested=args.enable_sfc_hono,
        online_aero_depv_enabled=online_aero_depv_enabled,
        online_aero_depv_requested=(not args.disable_online_aero_depv),
        abflux_enabled=abflux_enabled,
        abflux_requested=(not args.disable_abflux),
        cldproc_enabled=cldproc_enabled,
        cldproc_requested=(not args.disable_cldproc),
        pvo3_enabled=pvo3_enabled,
        pvo3_requested=(not args.disable_pvo3),
    )
    if (not abflux_enabled) and state0.abflux_state is not None:
        state0 = dataclasses.replace(state0, abflux_state=None)
    if cldproc_enabled:
        state0 = _normalize_state3d(state0, init_wdep=True)
    state0 = cast_state3d_for_precision(state0, args.precision)
    # Release loader's cached init_state/init_aero references now that state0 is finalized
    loader.release_init_state()

    if args.precision == "mixed" and args.mode != "forward":
        print(
            f"WARNING: --precision mixed combined with sensitivity --mode {args.mode}. "
            "Tier-1 float32 transport rounding propagates into cotangents/tangents and can "
            "degrade 1st- and 2nd-order sensitivities; prefer --precision fp64 for production "
            "adjoint/DDM/HDDM/HVP runs.",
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

    iso_compat = isorropia_compat_from_config(
        isorropia_reverse_bugfix=args.isorropia_reverse_bugfix,
        isorropia_sulfate_poor=args.isorropia_sulfate_poor,
        isorropia_p13=args.isorropia_p13,
        isorropia_reverse=args.isorropia_reverse,
    )

    if args.chem_solver == "ebi" and args.mode != "forward":
        raise ValueError(
            f"chem_solver='ebi' is forward-only and cannot be used with sensitivity "
            f"mode={args.mode!r}; use chem_solver='ros3'."
        )
    if args.chem_solver == "ebi" and mech_spec.name != "cb6r5_ae7_aq":
        raise ValueError(
            f"chem_solver='ebi' is only implemented for mechanism 'cb6r5_ae7_aq', "
            f"got {mech_spec.name!r}."
        )

    if isinstance(args.track_ros3_clamped_mass, str) and args.track_ros3_clamped_mass == "auto":
        track_ros3_clamped_mass = (args.chem_solver == "ros3") and (args.mode not in ("adjoint", "hvp"))
    else:
        track_ros3_clamped_mass = bool(args.track_ros3_clamped_mass) and (args.chem_solver == "ros3")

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
        "chem_solver": str(args.chem_solver),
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
        "kz_per_step": bool(kz_per_step_enabled),
        "solar_per_step": bool(solar_per_step_enabled),
        "phot_surface_albedo": bool(phot_surface_albedo_enabled),
        "phot_o3_column_timing": str(phot_o3_timing_mode),
        "isorropia_reverse_bugfix": bool(args.isorropia_reverse_bugfix),
        "isorropia_sulfate_poor": str(args.isorropia_sulfate_poor),
        "isorropia_p13": str(args.isorropia_p13),
        "isorropia_reverse": str(args.isorropia_reverse),
        "aero_icbc_check": bool(args.aero_icbc_check),
        "bc_aero_m2wet": bool(args.bc_aero_m2wet),
        "bc_aero_m2use": bool(args.bc_aero_m2use),
        "enable_phot_cloud_optics": bool(phot_cloud_optics_enabled),
        "phot_use_acm_cloud": bool(phot_use_acm_cloud),
        "enable_phot_aero_optics": bool(phot_aero_optics_enabled),
        "enable_online_aero_depv": bool(online_aero_depv_enabled),
        "enable_abflux": bool(abflux_enabled),
        "rtol": float(args.rtol),
        "atol": float(args.atol),
        "ros3_dt_min": float(args.ros3_dt_min),
        "ros3_max_steps": int(args.ros3_max_steps),
        "vdiff_max_substeps": int(args.vdiff_max_substeps),
        "hadv_max_substeps": int(args.hadv_max_substeps),
        "hadv_cfl": float(args.hadv_cfl),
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

    def _strip_disabled_met(m: Met3D, *, hour_idx: int | None = None) -> Met3D:
        if (not cldproc_enabled) and (not phot_cloud_optics_enabled) and m.cloud_met is not None:
            if kz_per_step_enabled and m.qc is None:
                m = dataclasses.replace(m, qc=m.cloud_met.qc)
            m = dataclasses.replace(m, cloud_met=None)
        if (not online_aero_depv_enabled) and m.stage_aero_met is not None:
            if sfc_hono_enabled and m.lai is None:
                m = dataclasses.replace(m, lai=m.stage_aero_met.lai)
            if (
                kz_per_step_enabled
                and m.ustar is None
                and m.stage_gas_met is None
                and m.beis_met is None
            ):
                m = dataclasses.replace(m, ustar=m.stage_aero_met.ustar)
            m = dataclasses.replace(m, stage_aero_met=None)
        if (not abflux_enabled) and m.stage_bidi_met is not None:
            m = dataclasses.replace(m, stage_bidi_met=None)
        elif (
            force_abflux_fert_h0
            and hour_idx is not None
            and hour_idx == args.start_hour
            and m.stage_bidi_met is not None
        ):
            m = dataclasses.replace(
                m,
                stage_bidi_met=dataclasses.replace(
                    m.stage_bidi_met,
                    apply_daily_fert=jnp.asarray(True, dtype=jnp.bool_),
                ),
            )
        if (not pvo3_enabled) and (
            m.pv is not None or m.pvo3_lat is not None or m.pvo3_gc is not None
        ):
            m = dataclasses.replace(m, pv=None, pvo3_lat=None, pvo3_gc=None)
        return m

    def _run_hour_core(
        st: State3D,
        met_s: Met3D,
        met_e: Met3D,
        min_strat_o3_frac: jax.Array,
    ) -> HourlyStepOutput:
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
            chem_solver=args.chem_solver,
            chem_sort=args.chem_sort,
            no_idx=no_idx,
            sparse_pattern=model.sparse_lu,
            chem_chunk_size=chem_chunk,
            chem_checkpoint_chunks=ckpt_chunks,
            checkpoint_operators=ckpt_ops,
            vdiff_max_substeps=args.vdiff_max_substeps,
            vdiff_n_substeps=args.vdiff_n_substeps,
            hadv_max_substeps=args.hadv_max_substeps,
            hadv_cfl=args.hadv_cfl,
            hadv_n_substeps=args.hadv_n_substeps,
            hdiff_max_substeps=args.hdiff_max_substeps,
            hdiff_n_substeps=args.hdiff_n_substeps,
            aero_map=aero_map if aero_enabled else None,
            enable_aero=aero_enabled,
            aero_chunk_z=aero_chunk,
            aero_checkpoint_chunks=ckpt_chunks,
            volinorg_n_substeps=args.volinorg_n_substeps,
            aero_icbc_check=args.aero_icbc_check,
            bc_aero_m2wet=args.bc_aero_m2wet,
            bc_aero_m2use=args.bc_aero_m2use,
            isorropia_compat=iso_compat,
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
            enable_phot_aero_optics=phot_aero_optics_enabled,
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
            return_ros3_diagnostics=True,
            track_ros3_clamped_mass=track_ros3_clamped_mass,
            return_sanity_diagnostics=(
                args.mode == "forward"
                and bool(getattr(getattr(args, "sanity", None), "enabled", True))
            ),
            kz_per_step=kz_per_step_enabled,
            solar_per_step=solar_per_step_enabled,
            phot_surface_albedo=phot_surface_albedo_enabled,
            phot_o3_column_timing=phot_o3_timing_mode,
            min_strat_o3_frac=min_strat_o3_frac,
        )

    init_state_source = (
        str(resolved_resume_path)
        if resolved_resume_path is not None
        else str(args.bundle_dir / "init_state.npz")
    )
    init_state_label = (
        f"resume_from={resolved_resume_path}"
        if resolved_resume_path is not None
        else f"bundle={args.bundle_dir / 'init_state.npz'}"
    )
    if args.media_conc is not None:
        init_state_label += f" | media_conc={args.media_conc}"

    dev = jax.devices()[0]
    print(
        format_cmaq_jax_banner(f"3D Simulation Runner (mode={args.mode}, precision={args.precision})"),
        flush=True,
    )
    if getattr(args, "config", None) is not None:
        print(f"Config       : {args.config}", flush=True)
    print(f"Bundle dir   : {args.bundle_dir}", flush=True)
    print(f"Output dir   : {out_dir}", flush=True)
    print(f"Init state   : {init_state_label}", flush=True)
    print(f"Device       : {dev} (platform={dev.platform}, x64={jax.config.jax_enable_x64})", flush=True)
    print(
        f"Grid         : nz={nz}, ny={ny}, nx={nx} ({n_cells:,} cells, "
        f"aero={aero_enabled}, grav_setl={grav_setl_enabled}, cldproc={cldproc_enabled}, "
        f"phot_cld={phot_cloud_optics_enabled}[acm={phot_use_acm_cloud}], "
        f"phot_aero={phot_aero_optics_enabled}, "
        f"online_aero_depv={online_aero_depv_enabled}, abflux={abflux_enabled}, "
        f"pvo3={pvo3_enabled}, sfc_hono={sfc_hono_enabled}, "
        f"kz_per_step={kz_per_step_enabled}[{kz_per_step_source}], "
        f"solar_per_step={solar_per_step_enabled}[{solar_per_step_source}], "
        f"phot_surface_albedo={phot_surface_albedo_enabled}[{phot_surface_albedo_source}], "
        f"phot_o3_column_timing={phot_o3_timing_mode}[{phot_o3_timing_source}], "
        f"min_strat_o3_frac={min_strat_o3_init:.6f}[{min_strat_o3_source}], "
        f"isorropia_reverse_bugfix={args.isorropia_reverse_bugfix}, "
        f"isorropia_sulfate_poor={args.isorropia_sulfate_poor}, "
        f"isorropia_p13={args.isorropia_p13}, "
        f"isorropia_reverse={args.isorropia_reverse}, "
        f"aqchem_smooth_ph={aqchem_smooth_ph}, volinorg_stop_grad_coarse_rev={volinorg_stop_grad_coarse_rev})",
        flush=True,
    )
    print(f"Hours        : {args.start_hour}..{args.start_hour + n_hours - 1} ({n_hours}h, {args.steps_per_hour}x{args.dt_sec:.0f}s)", flush=True)
    print(
        f"Mechanism    : {mech_spec.name} (solver={args.chem_solver}; "
        f"{model.mech.n_species} gas/het, {aero_table.n_aerospc} AE, {aero_map.n_nr} NR)",
        flush=True,
    )
    print(f"Hardware     : {format_auto_chunk_summary(chunk_profile)}", flush=True)
    if defaults_in_use:
        print("Defaults in use (missing bundle inputs replaced by defaults):", flush=True)
        for def_k, def_v in defaults_in_use.items():
            print(f"  - {def_k}: {def_v}", flush=True)
    else:
        print("Defaults in use: (none)", flush=True)
    if args.cache_dir is not None:
        print(f"XLA cache    : {args.cache_dir}", flush=True)

    git_sha, git_dirty = _get_git_provenance()
    summary: dict[str, object] = {
        "mode": args.mode,
        "chem_solver": str(args.chem_solver),
        "precision": str(args.precision),
        "jax_default_matmul_precision": jax.config.jax_default_matmul_precision,
        "mech": mech_spec.name,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "rtol": float(args.rtol) if args.chem_solver == "ros3" else None,
        "atol": float(args.atol) if args.chem_solver == "ros3" else None,
        "ros3_dt_min": float(args.ros3_dt_min) if args.chem_solver == "ros3" else None,
        "ros3_max_steps": int(args.ros3_max_steps) if args.chem_solver == "ros3" else None,
        "ros3_clamped_mass_tracked": (
            bool(track_ros3_clamped_mass) if args.chem_solver == "ros3" else None
        ),
        "config_file": str(args.config) if getattr(args, "config", None) is not None else None,
        "bundle_dir": str(args.bundle_dir),
        "output_dir": str(out_dir),
        "init_state_source": init_state_source,
        "media_conc": str(args.media_conc) if args.media_conc is not None else None,
        "resolved_config_file": str(resolved_cfg_path),
        "device": str(dev),
        "vram_source": chunk_profile.hardware.vram_source,
        "hardware_work_budget_gb": round(chunk_profile.work_budget_gb, 2),
        "gpu_sm_count": chunk_profile.hardware.sm_count,
        "gpu_sm_source": chunk_profile.hardware.sm_source,
        "chem_sort": str(args.chem_sort),
        "chem_chunk_basis": chunk_profile.chem_chunk_basis,
        "chem_chunk_target": chunk_profile.chem_chunk_target,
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
        "phot_aero_optics_enabled": phot_aero_optics_enabled,
        "online_aero_depv_enabled": online_aero_depv_enabled,
        "abflux_enabled": abflux_enabled,
        "pvo3_enabled": pvo3_enabled,
        "sfc_hono_enabled": sfc_hono_enabled,
        "kz_per_step": bool(kz_per_step_enabled),
        "kz_per_step_source": kz_per_step_source,
        "solar_per_step": bool(solar_per_step_enabled),
        "solar_per_step_source": solar_per_step_source,
        "phot_surface_albedo": bool(phot_surface_albedo_enabled),
        "phot_surface_albedo_source": phot_surface_albedo_source,
        "phot_o3_column_timing": str(phot_o3_timing_mode),
        "phot_o3_column_timing_source": phot_o3_timing_source,
        "min_strat_o3_frac_init": min_strat_o3_init,
        "min_strat_o3_source": min_strat_o3_source,
        "defaults_in_use": defaults_in_use,
        "isorropia_reverse_bugfix": bool(args.isorropia_reverse_bugfix),
        "isorropia_sulfate_poor": str(args.isorropia_sulfate_poor),
        "isorropia_p13": str(args.isorropia_p13),
        "isorropia_reverse": str(args.isorropia_reverse),
        "aero_icbc_check": bool(args.aero_icbc_check),
        "bc_aero_m2wet": bool(args.bc_aero_m2wet),
        "bc_aero_m2use": bool(args.bc_aero_m2use),
        "aqchem_smooth_ph": bool(aqchem_smooth_ph),
        "volinorg_stop_grad_coarse_rev": bool(volinorg_stop_grad_coarse_rev),
        "chunking": {
            "chem": chem_chunk,
            "aero_z": aero_chunk,
            "phot_y": phot_chunk,
            "cld_y": cld_chunk,
            "checkpoint_chunks": ckpt_chunks,
            "checkpoint_operators": ckpt_ops,
        },
    }

    if args.mode == "forward":
        step_hour_jit = jax.jit(_run_hour_core, donate_argnums=(0,))
        # Copy each leaf into a distinct buffer so donating `state` cannot alias two
        # internal fields, then immediately drop `state0` so peak VRAM holds only one state.
        state = jax.tree_util.tree_map(
            lambda x: jnp.array(x, copy=True),
            _normalize_state3d(state0, init_wdep=cldproc_enabled),
        )
        del state0
        hour_times: list[float] = []
        hourly_diag: list[dict[str, float | int]] = []
        cold_compile_and_h0: float | None = None
        ros3_diag_total: ROS3StepDiagnostics | None = None
        ros3_diag_hours = 0
        ebi_diag_total: EBIStepDiagnostics | None = None
        ebi_diag_hours = 0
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

        profile_offset: int | None = None
        if args.profile_dir is not None:
            Path(args.profile_dir).mkdir(parents=True, exist_ok=True)
            profile_offset = 1 if n_hours >= 2 else 0
            print(
                f"Profiler     : {args.profile_dir} (tracing hour offset {profile_offset})",
                flush=True,
            )

        t_run_start = time.perf_counter()
        met_curr = _strip_disabled_met(met_peek, hour_idx=args.start_hour)
        pending_io: list[Future[object]] = []
        _MAX_PENDING_IO = 3

        def _drain_pending_io(*, max_keep: int) -> None:
            # Propagate completed background write errors immediately (don't wait until hour 48)
            still_running: list[Future[object]] = []
            for fut in pending_io:
                if fut.done():
                    fut.result()
                else:
                    still_running.append(fut)
            pending_io[:] = still_running
            # Bound queued host arrays on slow disks by waiting on the oldest pending write(s)
            while len(pending_io) > max_keep:
                pending_io.pop(0).result()

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="cmaq_jax_io") as io_pool:
            try:
                for offset in range(n_hours):
                    _drain_pending_io(max_keep=_MAX_PENDING_IO - 1)
                    h = args.start_hour + offset
                    met_next = (
                        _strip_disabled_met(loader.load_hour(h + 1), hour_idx=h + 1)
                        if (h + 1) < n_avail
                        else met_curr
                    )

                    prof_ctx = (
                        jax.profiler.trace(str(args.profile_dir))
                        if (args.profile_dir is not None and offset == profile_offset)
                        else nullcontext()
                    )
                    with prof_ctx:
                        t0 = time.perf_counter()
                        hr_out = step_hour_jit(
                            state, met_curr, met_next, _min_strat_o3_for_met(met_curr)
                        )
                        jax.block_until_ready(hr_out.state_end.conc)
                        elapsed = time.perf_counter() - t0
                    if offset == 0:
                        cold_compile_and_h0 = elapsed
                    hour_times.append(elapsed)

                    state = hr_out.state_end
                    is_ebi = args.chem_solver == "ebi"
                    ros3_unfin_h: int | None = None if is_ebi else 0
                    ros3_short_h: float | None = None if is_ebi else 0.0
                    ros3_steps_h: int | None = None if is_ebi else 0
                    ros3_diag_host = None
                    if hr_out.ros3_diag is not None:
                        ros3_diag_hours += 1
                        ros3_diag_host = jax.device_get(hr_out.ros3_diag)
                        ros3_diag_total = _merge_opt_ros3_step_diagnostics(
                            ros3_diag_total, ros3_diag_host
                        )
                        ros3_unfin_h = int(ros3_diag_host.unfinished_cells)
                        ros3_short_h = float(ros3_diag_host.max_shortfall_s)
                        ros3_steps_h = int(ros3_diag_host.max_steps_used)
                    ebi_iter_h: int | None = 0 if is_ebi else None
                    ebi_max_iter_h: int | None = 0 if is_ebi else None
                    ebi_max_nbkups_h: int | None = 0 if is_ebi else None
                    ebi_failed_h: int | None = 0 if is_ebi else None
                    ebi_extra_min_h: float | None = 0.0 if is_ebi else None
                    ebi_max_extra_min_h: float | None = 0.0 if is_ebi else None
                    ebi_extra_cells_h: int | None = 0 if is_ebi else None
                    if hr_out.ebi_diag is not None:
                        ebi_diag_hours += 1
                        ebi_diag_host = jax.device_get(hr_out.ebi_diag)
                        ebi_diag_total = _merge_opt_ebi_step_diagnostics(
                            ebi_diag_total, ebi_diag_host
                        )
                        ebi_iter_h = int(ebi_diag_host.total_iterations)
                        ebi_max_iter_h = int(ebi_diag_host.max_iterations)
                        ebi_max_nbkups_h = int(ebi_diag_host.max_nbkups)
                        ebi_failed_h = int(ebi_diag_host.failed_cells)
                        ebi_extra_min_h = float(ebi_diag_host.extra_minutes_total)
                        ebi_max_extra_min_h = float(ebi_diag_host.max_extra_minutes)
                        ebi_extra_cells_h = int(ebi_diag_host.cells_with_extra_min)

                    aelmo = (
                        compute_aelmo(aero_table, hr_out.aero_aconc)
                        if hr_out.aero_aconc is not None
                        else None
                    )
                    o3_ppb = float(jnp.mean(hr_out.aconc[0, :, :, o3_idx]) * 1.0e3)
                    pm25_ug = float(jnp.mean(aelmo["PM25_TOT"][0])) if aelmo is not None else 0.0
                    aod_550_mean_h: float | None = (
                        float(jnp.mean(hr_out.aod_550)) if hr_out.aod_550 is not None else None
                    )
                    vram_gb = _peak_vram_gb()

                    # Materialize host NumPy copies via jax.device_get BEFORE handing to
                    # the background I/O thread so donated device buffers are never read async.
                    out_npz = out_dir / f"aconc_aelmo_hour_{h:04d}.npz"
                    io_payload = jax.device_get(
                        (
                            hr_out.aconc,
                            hr_out.nr_aconc,
                            aelmo,
                            hr_out.ddep_hour,
                            hr_out.nr_ddep_hour,
                            hr_out.aero_ddep_hour,
                            hr_out.wdep_hour,
                            hr_out.nr_wdep_hour,
                            hr_out.aero_wdep_hour,
                            hr_out.hp_wdep_hour,
                            hr_out.nh3_bidi_emis_hour,
                            hr_out.nh3_bidi_emis_ag_hour,
                            hr_out.nh3_bidi_emis_bio_hour,
                            hr_out.aod_550,
                        )
                    )
                    pending_io.append(
                        io_pool.submit(
                            save_aconc_and_aelmo_npz,
                            out_npz,
                            gas_aconc=io_payload[0],
                            nr_aconc=io_payload[1],
                            aelmo=io_payload[2],
                            ddep=io_payload[3],
                            nr_ddep=io_payload[4],
                            aero_ddep=io_payload[5],
                            wdep=io_payload[6],
                            nr_wdep=io_payload[7],
                            aero_wdep=io_payload[8],
                            hp_wdep=io_payload[9],
                            nh3_bidi_emis=io_payload[10],
                            nh3_bidi_emis_ag=io_payload[11],
                            nh3_bidi_emis_bio=io_payload[12],
                            aod_550=io_payload[13],
                            gas_species=model.mech.species,
                            nr_species=aero_map.nr_names,
                        )
                    )

                    hour_rec: dict[str, object] = {
                        "hour": float(h),
                        "wall_s": elapsed,
                        "o3_sfc_ppb": o3_ppb,
                        "pm25_sfc_ugm3": pm25_ug,
                        "aod_550_mean": aod_550_mean_h,
                        "ros3_unfinished_cells": ros3_unfin_h,
                        "ros3_max_shortfall_s": ros3_short_h,
                        "ros3_max_steps_used": ros3_steps_h,
                    }
                    if is_ebi:
                        hour_rec.update(
                            {
                                "ebi_total_iterations": ebi_iter_h,
                                "ebi_max_iterations": ebi_max_iter_h,
                                "ebi_max_nbkups": ebi_max_nbkups_h,
                                "ebi_failed_cells": ebi_failed_h,
                                "ebi_extra_minutes_total": ebi_extra_min_h,
                                "ebi_max_extra_minutes": ebi_max_extra_min_h,
                                "ebi_cells_with_extra_min": ebi_extra_cells_h,
                            }
                        )
                    hourly_diag.append(hour_rec)  # type: ignore[arg-type]
                    vram_str = f" | peak_vram={vram_gb:.2f} GB" if vram_gb is not None else ""
                    if is_ebi:
                        solver_str = (
                            f" | ebi iters={ebi_iter_h} max_cell={ebi_max_iter_h}"
                            f" halvings_max={ebi_max_nbkups_h}"
                            f" extra_min_cells={ebi_extra_cells_h}"
                        )
                        if (ebi_failed_h or 0) > 0:
                            solver_str += f" | WARNING: ebi_failed={ebi_failed_h}"
                    else:
                        solver_str = (
                            f" | WARNING: ros3_unfinished={ros3_unfin_h} (max_shortfall={ros3_short_h:.2f}s)"
                            if (ros3_unfin_h or 0) > 0
                            else ""
                        )
                    aod_str = f" | AOD550={aod_550_mean_h:.4f}" if aod_550_mean_h is not None else ""
                    print(
                        f"[Hour {h:04d}] wall={elapsed:6.2f}s | sfc O3={o3_ppb:6.2f} ppb | "
                        f"sfc PM2.5={pm25_ug:6.2f} ug/m3{aod_str}{vram_str}{solver_str}",
                        flush=True,
                    )
                    _report_hour_sanity(
                        h,
                        hr_out,
                        args,
                        grid_shape=(nz, ny, nx),
                        het_names=aero_map.het_names if aero_enabled else (),
                        hour_rec=hour_rec,
                    )

                    # Fail fast BEFORE queuing restart or forward checkpoints for a truncated/failed hour
                    if (not is_ebi) and args.fail_on_ros3_unfinished and (ros3_unfin_h or 0) > 0:
                        _mark_checkpoint_aborted(fwd_ckpt_dir, reason="ros3_unfinished_forward")
                        ros3_fail_sum = _summarize_ros3_diag(ros3_diag_total, model.mech.species) or {}
                        summary.update(
                            {
                                "status": "failed_ros3_unfinished",
                                "ros3_unfinished_cells_total": int(ros3_fail_sum.get("unfinished_cells", ros3_unfin_h or 0)),
                                "ros3_max_shortfall_s": float(ros3_fail_sum.get("max_shortfall_s", ros3_short_h or 0.0)),
                                "ros3_max_steps_used": int(ros3_fail_sum.get("max_steps_used", ros3_steps_h or 0)),
                                "ros3_diag_coverage": f"{ros3_diag_hours}/{n_hours} hours",
                                "ros3_clamped_mass_by_species_ppm": ros3_fail_sum.get("clamped_mass_by_species_ppm", {}),
                                "ros3_clamped_mass_families_ppm": ros3_fail_sum.get("clamped_mass_families_ppm", {}),
                                "hourly": hourly_diag,
                            }
                        )
                        (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
                        _check_ros3_unfinished_guard(
                            fail_on_unfinished=True,
                            unfinished_cells=int(summary["ros3_unfinished_cells_total"]),  # type: ignore[arg-type]
                            max_shortfall_s=float(summary["ros3_max_shortfall_s"]),  # type: ignore[arg-type]
                            mode="forward",
                        )
                    if is_ebi and args.fail_on_ros3_unfinished and (ebi_failed_h or 0) > 0:
                        _mark_checkpoint_aborted(fwd_ckpt_dir, reason="ebi_failed_forward")
                        ebi_fail_sum = _summarize_ebi_diag(ebi_diag_total) or {}
                        summary.update(
                            {
                                "status": "failed_ebi_convergence",
                                "ros3_unfinished_cells_total": None,
                                "ros3_max_shortfall_s": None,
                                "ros3_max_steps_used": None,
                                "ros3_diag_coverage": None,
                                "ros3_clamped_mass_by_species_ppm": None,
                                "ros3_clamped_mass_families_ppm": None,
                                "ebi_total_iterations": int(ebi_fail_sum.get("total_iterations", ebi_iter_h or 0)),
                                "ebi_max_iterations": int(ebi_fail_sum.get("max_iterations", ebi_max_iter_h or 0)),
                                "ebi_max_nbkups": int(ebi_fail_sum.get("max_nbkups", ebi_max_nbkups_h or 0)),
                                "ebi_failed_cells_total": int(ebi_fail_sum.get("failed_cells", ebi_failed_h or 0)),
                                "ebi_extra_minutes_total": float(ebi_fail_sum.get("extra_minutes_total", ebi_extra_min_h or 0.0)),
                                "ebi_max_extra_minutes": float(ebi_fail_sum.get("max_extra_minutes", ebi_max_extra_min_h or 0.0)),
                                "ebi_cells_with_extra_min": int(ebi_fail_sum.get("cells_with_extra_min", ebi_extra_cells_h or 0)),
                                "ebi_diag_coverage": f"{ebi_diag_hours}/{n_hours} hours",
                                "hourly": hourly_diag,
                            }
                        )
                        (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
                        _check_ebi_failed_guard(
                            fail_on_unfinished=True,
                            failed_cells=int(summary["ebi_failed_cells_total"]),  # type: ignore[arg-type]
                            mode="forward",
                        )

                    done_hours = offset + 1
                    need_restart = (
                        (args.restart_every > 0 and done_hours % args.restart_every == 0)
                        or ((h + 1) in explicit_restart_hours)
                        or (done_hours == n_hours)
                    )
                    if fwd_ckpt_dir is not None or need_restart:
                        state_host = jax.device_get(state)
                        if fwd_ckpt_dir is not None:
                            # Queue ROS3 sidecar BEFORE fwd_state on single-worker io_pool so
                            # a crash cannot leave a state checkpoint without its sidecar.
                            if ros3_diag_host is not None:
                                pending_io.append(
                                    io_pool.submit(
                                        _save_ros3_diag_npz_atomic,
                                        fwd_ckpt_dir / f"fwd_ros3_diag_h{offset:04d}.npz",
                                        ros3_diag_host,
                                    )
                                )
                            pending_io.append(
                                io_pool.submit(
                                    _save_state3d_npz_atomic,
                                    fwd_ckpt_dir / f"fwd_state_h{offset + 1:04d}.npz",
                                    state_host,
                                )
                            )
                        if need_restart:
                            ckpt_path = out_dir / f"restart_hour_{h + 1:04d}.npz"
                            ckpt_ts = resolve_bundle_hour_timestamp(grid_meta, h + 1)
                            restart_meta_out: dict[str, object] = {
                                "restart_hour": int(h + 1),
                                "mech": mech_spec.name,
                                "grid_shape": [nz, ny, nx],
                                "bundle_fingerprint": bundle_fp,
                            }
                            if ckpt_ts is not None:
                                restart_meta_out["restart_timestamp"] = [int(ckpt_ts[0]), int(ckpt_ts[1])]
                            pending_io.append(
                                io_pool.submit(
                                    save_init_state_bundle,
                                    ckpt_path,
                                    state_host,
                                    dtype=np.float64,
                                    metadata=restart_meta_out,
                                )
                            )
                            print(f"  -> Queued float64 restart checkpoint: {ckpt_path}", flush=True)

                    _drain_pending_io(max_keep=_MAX_PENDING_IO)

                    met_curr = met_next
            finally:
                for fut in pending_io:
                    fut.result()

        total_wall = time.perf_counter() - t_run_start
        warm_times = hour_times[1:] if len(hour_times) > 1 else hour_times
        aod_vals = [
            float(rec["aod_550_mean"])
            for rec in hourly_diag
            if rec.get("aod_550_mean") is not None
        ]
        aod_550_domain_mean: float | None = float(np.mean(aod_vals)) if aod_vals else None
        is_ebi_run = args.chem_solver == "ebi"
        if is_ebi_run:
            ebi_sum = _summarize_ebi_diag(ebi_diag_total) or {
                "total_iterations": 0,
                "max_iterations": 0,
                "max_nbkups": 0,
                "failed_cells": 0,
                "extra_minutes_total": 0.0,
                "max_extra_minutes": 0.0,
                "cells_with_extra_min": 0,
            }
            ebi_failed_total = int(ebi_sum["failed_cells"])  # type: ignore[arg-type]
            summary.update(
                {
                    "cold_compile_plus_h0_s": cold_compile_and_h0,
                    "mean_warm_hour_s": float(np.mean(warm_times)),
                    "total_wall_s": total_wall,
                    "peak_vram_gb": _peak_vram_gb(),
                    "aod_550_mean": aod_550_domain_mean,
                    "ros3_unfinished_cells_total": None,
                    "ros3_max_shortfall_s": None,
                    "ros3_max_steps_used": None,
                    "ros3_diag_coverage": None,
                    "ros3_clamped_mass_by_species_ppm": None,
                    "ros3_clamped_mass_families_ppm": None,
                    "ebi_total_iterations": int(ebi_sum["total_iterations"]),  # type: ignore[arg-type]
                    "ebi_max_iterations": int(ebi_sum["max_iterations"]),  # type: ignore[arg-type]
                    "ebi_max_nbkups": int(ebi_sum["max_nbkups"]),  # type: ignore[arg-type]
                    "ebi_failed_cells_total": ebi_failed_total,
                    "ebi_extra_minutes_total": float(ebi_sum["extra_minutes_total"]),  # type: ignore[arg-type]
                    "ebi_max_extra_minutes": float(ebi_sum["max_extra_minutes"]),  # type: ignore[arg-type]
                    "ebi_cells_with_extra_min": int(ebi_sum["cells_with_extra_min"]),  # type: ignore[arg-type]
                    "ebi_diag_coverage": f"{ebi_diag_hours}/{n_hours} hours",
                    "hourly": hourly_diag,
                    **(
                        {"forward_checkpoint_dir": str(fwd_ckpt_dir)}
                        if fwd_ckpt_dir is not None
                        else {}
                    ),
                }
            )
        else:
            ros3_sum = _summarize_ros3_diag(ros3_diag_total, model.mech.species) or {
                "unfinished_cells": 0,
                "max_shortfall_s": 0.0,
                "max_steps_used": 0,
                "clamped_mass_by_species_ppm": {},
                "clamped_mass_families_ppm": {"N_species_ppm": 0.0, "S_species_ppm": 0.0},
            }
            ros3_unfinished_total = int(ros3_sum["unfinished_cells"])  # type: ignore[arg-type]
            ros3_max_shortfall_s_all = float(ros3_sum["max_shortfall_s"])  # type: ignore[arg-type]
            ros3_max_steps_all = int(ros3_sum["max_steps_used"])  # type: ignore[arg-type]
            summary.update(
                {
                    "cold_compile_plus_h0_s": cold_compile_and_h0,
                    "mean_warm_hour_s": float(np.mean(warm_times)),
                    "total_wall_s": total_wall,
                    "peak_vram_gb": _peak_vram_gb(),
                    "aod_550_mean": aod_550_domain_mean,
                    "ros3_unfinished_cells_total": ros3_unfinished_total,
                    "ros3_max_shortfall_s": ros3_max_shortfall_s_all,
                    "ros3_max_steps_used": ros3_max_steps_all,
                    "ros3_diag_coverage": f"{ros3_diag_hours}/{n_hours} hours",
                    "ros3_clamped_mass_by_species_ppm": ros3_sum["clamped_mass_by_species_ppm"],
                    "ros3_clamped_mass_families_ppm": ros3_sum["clamped_mass_families_ppm"],
                    "ebi_total_iterations": None,
                    "ebi_max_iterations": None,
                    "ebi_max_nbkups": None,
                    "ebi_failed_cells_total": None,
                    "ebi_extra_minutes_total": None,
                    "ebi_max_extra_minutes": None,
                    "ebi_cells_with_extra_min": None,
                    "ebi_diag_coverage": None,
                    "hourly": hourly_diag,
                    **(
                        {"forward_checkpoint_dir": str(fwd_ckpt_dir)}
                        if fwd_ckpt_dir is not None
                        else {}
                    ),
                }
            )
        summary_path = out_dir / "run_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        peak_vram = summary["peak_vram_gb"]
        peak_vram_str = f", peak_vram={peak_vram:.2f} GB" if peak_vram is not None else ""
        cold_str = f"{cold_compile_and_h0:.2f}s" if cold_compile_and_h0 is not None else "n/a"
        if is_ebi_run:
            diag_tail = (
                f"ebi_total_iter={summary['ebi_total_iterations']} "
                f"(max_nbkups={summary['ebi_max_nbkups']}, failed={summary['ebi_failed_cells_total']}, "
                f"extra_min={summary['ebi_extra_minutes_total']:.4f})"
            )
        else:
            diag_tail = (
                f"ros3_unfinished_cells={ros3_unfinished_total} "
                f"(max_shortfall={ros3_max_shortfall_s_all:.3f}s, max_steps={ros3_max_steps_all})"
            )
        print(
            f"\nForward complete: total={total_wall:.2f}s, "
            f"cold compile+h0={cold_str}, "
            f"mean warm hour={summary['mean_warm_hour_s']:.2f}s{peak_vram_str}, "
            f"{diag_tail}",
            flush=True,
        )
        print(f"Outputs      : {out_dir}", flush=True)
        print(f"Summary      : {summary_path}", flush=True)
        print(f"Resolved cfg : {resolved_cfg_path}", flush=True)
        if is_ebi_run:
            _check_ebi_failed_guard(
                fail_on_unfinished=bool(args.fail_on_ros3_unfinished),
                failed_cells=int(summary["ebi_failed_cells_total"]),  # type: ignore[arg-type]
                mode="forward",
            )
        else:
            _check_ros3_unfinished_guard(
                fail_on_unfinished=bool(args.fail_on_ros3_unfinished),
                unfinished_cells=ros3_unfinished_total,
                max_shortfall_s=ros3_max_shortfall_s_all,
                mode="forward",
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
    def _load_met_pair(offset: int) -> tuple[Met3D, Met3D, jax.Array]:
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
        ms = _strip_disabled_met(loader.load_hour(h), hour_idx=h)
        me = _strip_disabled_met(loader.load_hour(h + 1), hour_idx=h + 1) if (h + 1) < n_avail else ms
        return ms, me, _min_strat_o3_for_met(ms)

    def _hour_step_ctrl(st: State3D, scale: jax.Array, static_pair: tuple[Met3D, Met3D, jax.Array]) -> HourlyStepOutput:
        ms, me, min_strat_h = static_pair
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
        return _run_hour_core(st, ms_s, me_s, min_strat_h)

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
        try:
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
                fail_on_ros3_unfinished=bool(args.fail_on_ros3_unfinished),
            )
        except ROS3UnfinishedError as exc:
            ros3_fwd_sum = _summarize_ros3_diag(exc.ros3_diag, model.mech.species) or {}
            summary.update(
                {
                    "status": "failed_ros3_unfinished",
                    "ctrl_species": ctrl_names,
                    "total_wall_s": time.perf_counter() - t_sens_start,
                    "peak_vram_gb": _peak_vram_gb(),
                    "ros3_unfinished_cells_total": int(ros3_fwd_sum.get("unfinished_cells", 0)),
                    "ros3_max_shortfall_s": float(ros3_fwd_sum.get("max_shortfall_s", 0.0)),
                    "ros3_max_steps_used": int(ros3_fwd_sum.get("max_steps_used", 0)),
                    "ros3_diag_fwd": ros3_fwd_sum,
                    "ros3_diag_bwd": None,
                    "ros3_diag_fwd_bwd_match": None,
                }
            )
            (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
            raise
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
        ros3_fwd_sum = _summarize_ros3_diag(res.ros3_diag_fwd, model.mech.species)
        ros3_bwd_sum = _summarize_ros3_diag(res.ros3_diag_bwd, model.mech.species)
        primary_ros3 = ros3_bwd_sum or ros3_fwd_sum or {
            "unfinished_cells": 0,
            "max_shortfall_s": 0.0,
            "max_steps_used": 0,
            "clamped_mass_by_species_ppm": {},
            "clamped_mass_families_ppm": {"N_species_ppm": 0.0, "S_species_ppm": 0.0},
        }
        fwd_bwd_match: bool | None = None
        if (
            ros3_fwd_sum is not None
            and ros3_bwd_sum is not None
            and res.ros3_diag_fwd_hours == n_hours
            and res.ros3_diag_bwd_hours == n_hours
        ):
            fwd_bwd_match = (
                ros3_fwd_sum["unfinished_cells"] == ros3_bwd_sum["unfinished_cells"]
                and ros3_fwd_sum["max_steps_used"] == ros3_bwd_sum["max_steps_used"]
            )
        sens_unfinished = max(
            int(ros3_fwd_sum["unfinished_cells"]) if ros3_fwd_sum is not None else 0,  # type: ignore[arg-type]
            int(ros3_bwd_sum["unfinished_cells"]) if ros3_bwd_sum is not None else 0,  # type: ignore[arg-type]
        )
        sens_shortfall = max(
            float(ros3_fwd_sum["max_shortfall_s"]) if ros3_fwd_sum is not None else 0.0,  # type: ignore[arg-type]
            float(ros3_bwd_sum["max_shortfall_s"]) if ros3_bwd_sum is not None else 0.0,  # type: ignore[arg-type]
        )
        sens_max_steps = max(
            int(ros3_fwd_sum["max_steps_used"]) if ros3_fwd_sum is not None else 0,  # type: ignore[arg-type]
            int(ros3_bwd_sum["max_steps_used"]) if ros3_bwd_sum is not None else 0,  # type: ignore[arg-type]
        )
        summary.update(
            {
                "loss": float(res.loss),
                "ctrl_species": ctrl_names,
                "total_grad": [float(x) for x in total_grad_by_species],
                "total_wall_s": total_wall,
                "peak_vram_gb": _peak_vram_gb(),
                "ros3_unfinished_cells_total": sens_unfinished,
                "ros3_max_shortfall_s": sens_shortfall,
                "ros3_max_steps_used": sens_max_steps,
                "ros3_diag_coverage": f"{res.ros3_diag_fwd_hours}/{n_hours} hours",
                "ros3_diag_bwd_coverage": f"{res.ros3_diag_bwd_hours}/{n_hours} hours",
                "ros3_clamped_mass_by_species_ppm": primary_ros3["clamped_mass_by_species_ppm"],
                "ros3_clamped_mass_families_ppm": primary_ros3["clamped_mass_families_ppm"],
                "ros3_diag_fwd": ros3_fwd_sum,
                "ros3_diag_bwd": ros3_bwd_sum,
                "ros3_diag_fwd_bwd_match": fwd_bwd_match,
                "output_file": str(sens_path),
            }
        )
        if sens_unfinished > 0:
            print(
                f"WARNING: Adjoint ROS3 exhausted max_steps in {sens_unfinished} cell-steps "
                f"(max_shortfall={sens_shortfall:.3f}s, max_steps={sens_max_steps})",
                flush=True,
            )
        print(
            f"Adjoint complete in {total_wall:.2f}s | loss={float(res.loss):.6f} | "
            f"total_grad_by_species={summary['total_grad']} | "
            f"ros3_unfinished={sens_unfinished} (max_steps={sens_max_steps})",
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
            def _ddm_hour(st, st_dot, u, u_dot, ms, me, min_strat_h, w_h):
                def _f(s_in, u_in):
                    hr = _hour_step_ctrl(s_in, u_in, (ms, me, min_strat_h))
                    val = _hour_loss(hr, w_h)
                    return hr.state_end, val, hr.ros3_diag

                (st_n, v_n, r_diag), (st_dot_n, v_dot_n, _) = jax.jvp(
                    _f, (st, u), (st_dot, u_dot)
                )
                return (st_n, v_n, r_diag), (st_dot_n, v_dot_n)

            st, st_dot = state0, init_state_dot
            loss_acc = 0.0
            loss_dot_acc = 0.0
            ddm_ros3_diag: ROS3StepDiagnostics | None = None
            ddm_ros3_hours = 0
            for offset in range(n_hours):
                t_h0 = time.perf_counter()
                ms, me, min_strat_h = _load_met_pair(offset)
                (st, v, r_diag_h), (st_dot, v_dot) = _ddm_hour(
                    st, st_dot, u_one, hour_tangents_jnp[offset], ms, me, min_strat_h, hour_loss_aux[offset]
                )
                jax.block_until_ready(v_dot)
                if r_diag_h is not None:
                    ddm_ros3_hours += 1
                    ddm_ros3_diag = _merge_opt_ros3_step_diagnostics(ddm_ros3_diag, r_diag_h)
                dt_h = time.perf_counter() - t_h0
                loss_acc += float(v)
                loss_dot_acc += float(v_dot)
                print(
                    f"[DDM Hour {args.start_hour + offset:04d}] wall={dt_h:6.2f}s | "
                    f"loss_h={float(v):.6f} | dL/du_h={float(v_dot):.6e}",
                    flush=True,
                )
            total_wall = time.perf_counter() - t_sens_start
            ddm_ros3_sum = _summarize_ros3_diag(ddm_ros3_diag, model.mech.species) or {
                "unfinished_cells": 0,
                "max_shortfall_s": 0.0,
                "max_steps_used": 0,
                "clamped_mass_by_species_ppm": {},
                "clamped_mass_families_ppm": {"N_species_ppm": 0.0, "S_species_ppm": 0.0},
            }
            sens_unfinished = int(ddm_ros3_sum["unfinished_cells"])  # type: ignore[arg-type]
            sens_shortfall = float(ddm_ros3_sum["max_shortfall_s"])  # type: ignore[arg-type]
            sens_max_steps = int(ddm_ros3_sum["max_steps_used"])  # type: ignore[arg-type]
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
                    "ros3_unfinished_cells_total": sens_unfinished,
                    "ros3_max_shortfall_s": sens_shortfall,
                    "ros3_max_steps_used": sens_max_steps,
                    "ros3_diag_coverage": f"{ddm_ros3_hours}/{n_hours} hours",
                    "ros3_clamped_mass_by_species_ppm": ddm_ros3_sum["clamped_mass_by_species_ppm"],
                    "ros3_clamped_mass_families_ppm": ddm_ros3_sum["clamped_mass_families_ppm"],
                    "output_file": str(sens_path),
                }
            )
            print(
                f"DDM complete in {total_wall:.2f}s | loss={loss_acc:.6f} | "
                f"dL/du={loss_dot_acc:.6e} | ros3_unfinished={sens_unfinished} (max_steps={sens_max_steps})",
                flush=True,
            )

        elif args.mode == "hddm":
            u_one = jnp.ones(ctrl_shape, dtype=jnp.float64)
            zero_st = _zero_jvp_tangent(state0)
            init_st_dot = (
                _load_state0_tangent(args.state0_tangent, state0, zero_template=zero_st)
                if args.state0_tangent is not None
                else zero_st
            )

            @jax.jit
            def _hddm_hour(st, st_d1, st_d2, st_d12, u, u_d1, ms, me, min_strat_h, w_h):
                def _f(s_in, u_in):
                    hr = _hour_step_ctrl(s_in, u_in, (ms, me, min_strat_h))
                    val = _hour_loss(hr, w_h)
                    return hr.state_end, val, hr.ros3_diag

                def _jvp1(s_in, s_t, u_in, u_t):
                    return jax.jvp(_f, (s_in, u_in), (s_t, u_t))

                zero_u = jnp.zeros_like(u_d1)
                ((st_n, v_n, r_diag), (st_d1_n, v_d1_n, _)), (
                    (st_d2_n, _, _),
                    (st_d12_n, v_d2_n, _),
                ) = jax.jvp(
                    _jvp1,
                    (st, st_d1, u, u_d1),
                    (st_d2, st_d12, u_d1, zero_u),
                )
                return ((st_n, v_n, r_diag), (st_d1_n, v_d1_n)), ((st_d2_n,), (st_d12_n, v_d2_n))

            st, st_d1, st_d2, st_d12 = state0, init_st_dot, init_st_dot, zero_st
            loss_acc = 0.0
            d1_acc = 0.0
            d2_acc = 0.0
            hddm_ros3_diag: ROS3StepDiagnostics | None = None
            hddm_ros3_hours = 0
            for offset in range(n_hours):
                t_h0 = time.perf_counter()
                ms, me, min_strat_h = _load_met_pair(offset)
                ((st, v, r_diag_h), (st_d1, v_d1)), ((st_d2,), (st_d12, v_d2)) = _hddm_hour(
                    st, st_d1, st_d2, st_d12, u_one, hour_tangents_jnp[offset], ms, me, min_strat_h, hour_loss_aux[offset]
                )
                jax.block_until_ready(v_d2)
                if r_diag_h is not None:
                    hddm_ros3_hours += 1
                    hddm_ros3_diag = _merge_opt_ros3_step_diagnostics(hddm_ros3_diag, r_diag_h)
                dt_h = time.perf_counter() - t_h0
                loss_acc += float(v)
                d1_acc += float(v_d1)
                d2_acc += float(v_d2)
                print(
                    f"[HDDM Hour {args.start_hour + offset:04d}] wall={dt_h:6.2f}s | "
                    f"loss_h={float(v):.6f} | d1_h={float(v_d1):.6e} | d2_h={float(v_d2):.6e}",
                    flush=True,
                )
            total_wall = time.perf_counter() - t_sens_start
            hddm_ros3_sum = _summarize_ros3_diag(hddm_ros3_diag, model.mech.species) or {
                "unfinished_cells": 0,
                "max_shortfall_s": 0.0,
                "max_steps_used": 0,
                "clamped_mass_by_species_ppm": {},
                "clamped_mass_families_ppm": {"N_species_ppm": 0.0, "S_species_ppm": 0.0},
            }
            sens_unfinished = int(hddm_ros3_sum["unfinished_cells"])  # type: ignore[arg-type]
            sens_shortfall = float(hddm_ros3_sum["max_shortfall_s"])  # type: ignore[arg-type]
            sens_max_steps = int(hddm_ros3_sum["max_steps_used"])  # type: ignore[arg-type]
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
                    "ros3_unfinished_cells_total": sens_unfinished,
                    "ros3_max_shortfall_s": sens_shortfall,
                    "ros3_max_steps_used": sens_max_steps,
                    "ros3_diag_coverage": f"{hddm_ros3_hours}/{n_hours} hours",
                    "ros3_clamped_mass_by_species_ppm": hddm_ros3_sum["clamped_mass_by_species_ppm"],
                    "ros3_clamped_mass_families_ppm": hddm_ros3_sum["clamped_mass_families_ppm"],
                    "output_file": str(sens_path),
                }
            )
            print(
                f"HDDM complete in {total_wall:.2f}s | loss={loss_acc:.6f} | "
                f"d1={d1_acc:.6e} | d2={d2_acc:.6e} | ros3_unfinished={sens_unfinished} (max_steps={sens_max_steps})",
                flush=True,
            )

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
            try:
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
                    fail_on_ros3_unfinished=bool(args.fail_on_ros3_unfinished),
                )
            except ROS3UnfinishedError as exc:
                ros3_fwd_sum = _summarize_ros3_diag(exc.ros3_diag, model.mech.species) or {}
                summary.update(
                    {
                        "status": "failed_ros3_unfinished",
                        "ctrl_species": ctrl_names,
                        "total_wall_s": time.perf_counter() - t_sens_start,
                        "peak_vram_gb": _peak_vram_gb(),
                        "ros3_unfinished_cells_total": int(ros3_fwd_sum.get("unfinished_cells", 0)),
                        "ros3_max_shortfall_s": float(ros3_fwd_sum.get("max_shortfall_s", 0.0)),
                        "ros3_max_steps_used": int(ros3_fwd_sum.get("max_steps_used", 0)),
                        "ros3_diag_fwd": ros3_fwd_sum,
                        "ros3_diag_bwd": None,
                        "ros3_diag_fwd_bwd_match": None,
                    }
                )
                (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
                raise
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
            ros3_fwd_sum = _summarize_ros3_diag(res.ros3_diag_fwd, model.mech.species)
            ros3_bwd_sum = _summarize_ros3_diag(res.ros3_diag_bwd, model.mech.species)
            primary_ros3 = ros3_bwd_sum or ros3_fwd_sum or {
                "unfinished_cells": 0,
                "max_shortfall_s": 0.0,
                "max_steps_used": 0,
                "clamped_mass_by_species_ppm": {},
                "clamped_mass_families_ppm": {"N_species_ppm": 0.0, "S_species_ppm": 0.0},
            }
            fwd_bwd_match: bool | None = None
            if (
                ros3_fwd_sum is not None
                and ros3_bwd_sum is not None
                and res.ros3_diag_fwd_hours == n_hours
                and res.ros3_diag_bwd_hours == n_hours
            ):
                fwd_bwd_match = (
                    ros3_fwd_sum["unfinished_cells"] == ros3_bwd_sum["unfinished_cells"]
                    and ros3_fwd_sum["max_steps_used"] == ros3_bwd_sum["max_steps_used"]
                )
            sens_unfinished = max(
                int(ros3_fwd_sum["unfinished_cells"]) if ros3_fwd_sum is not None else 0,  # type: ignore[arg-type]
                int(ros3_bwd_sum["unfinished_cells"]) if ros3_bwd_sum is not None else 0,  # type: ignore[arg-type]
            )
            sens_shortfall = max(
                float(ros3_fwd_sum["max_shortfall_s"]) if ros3_fwd_sum is not None else 0.0,  # type: ignore[arg-type]
                float(ros3_bwd_sum["max_shortfall_s"]) if ros3_bwd_sum is not None else 0.0,  # type: ignore[arg-type]
            )
            sens_max_steps = max(
                int(ros3_fwd_sum["max_steps_used"]) if ros3_fwd_sum is not None else 0,  # type: ignore[arg-type]
                int(ros3_bwd_sum["max_steps_used"]) if ros3_bwd_sum is not None else 0,  # type: ignore[arg-type]
            )
            summary.update(
                {
                    "loss": float(res.loss),
                    "loss_dot": float(res.loss_dot),
                    "ctrl_species": ctrl_names,
                    "total_grad": [float(x) for x in total_grad_by_species],
                    "total_hvp": [float(x) for x in total_hvp_by_species],
                    "total_wall_s": total_wall,
                    "peak_vram_gb": _peak_vram_gb(),
                    "ros3_unfinished_cells_total": sens_unfinished,
                    "ros3_max_shortfall_s": sens_shortfall,
                    "ros3_max_steps_used": sens_max_steps,
                    "ros3_diag_coverage": f"{res.ros3_diag_fwd_hours}/{n_hours} hours",
                    "ros3_diag_bwd_coverage": f"{res.ros3_diag_bwd_hours}/{n_hours} hours",
                    "ros3_clamped_mass_by_species_ppm": primary_ros3["clamped_mass_by_species_ppm"],
                    "ros3_clamped_mass_families_ppm": primary_ros3["clamped_mass_families_ppm"],
                    "ros3_diag_fwd": ros3_fwd_sum,
                    "ros3_diag_bwd": ros3_bwd_sum,
                    "ros3_diag_fwd_bwd_match": fwd_bwd_match,
                    "output_file": str(sens_path),
                }
            )
            if sens_unfinished > 0:
                print(
                    f"WARNING: HVP ROS3 exhausted max_steps in {sens_unfinished} cell-steps "
                    f"(max_shortfall={sens_shortfall:.3f}s, max_steps={sens_max_steps})",
                    flush=True,
                )
            print(
                f"HVP complete in {total_wall:.2f}s | loss={float(res.loss):.6f} | "
                f"d1={float(res.loss_dot):.6e} | sum(HVP)={float(np.sum(hour_hvps_np)):.6e} | "
                f"ros3_unfinished={sens_unfinished} (max_steps={sens_max_steps})",
                flush=True,
            )

    summary_path = out_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    if "output_file" in summary:
        print(f"Outputs      : {summary['output_file']}", flush=True)
    print(f"Summary      : {summary_path}", flush=True)
    print(f"Resolved cfg : {resolved_cfg_path}", flush=True)
    _check_ros3_unfinished_guard(
        fail_on_unfinished=bool(args.fail_on_ros3_unfinished),
        unfinished_cells=int(summary.get("ros3_unfinished_cells_total", 0)),  # type: ignore[arg-type]
        max_shortfall_s=float(summary.get("ros3_max_shortfall_s", 0.0)),  # type: ignore[arg-type]
        mode=str(args.mode),
    )
    return summary


if __name__ == "__main__":
    main()
