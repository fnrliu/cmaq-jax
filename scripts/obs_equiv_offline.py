#!/usr/bin/env python3
"""Offline observation-operator evaluator for saved ``aconc_aelmo_hour_*.npz`` files.

Takes a single YAML/JSON configuration file (positional or ``--config CONFIG.yaml``),
reads saved hourly CMAQ-JAX outputs (``aconc_aelmo_hour_XXXX.npz``) and a
preprocessed observation bundle (``obs_bundle_dir``), and evaluates every
configured product using the exact same operator and diagnostics code as the
online forward path (:func:`~cmaq_jax.obs.cost.compute_obs_equivalents`,
:class:`~cmaq_jax.obs.cost.ObsEvalAccumulator`, and
:func:`~cmaq_jax.obs.cost.save_obs_equiv_hour`).

Writes:
  - ``<output_dir>/obs_equiv/<product>/obs_equiv_hour_XXXX.npz`` (when ``write_obs_equiv: true``)
  - ``<output_dir>/obs_summary.json``

Example YAML configuration::

    aconc_dir: /path/to/aconc_sat_hours
    obs_bundle_dir: ~/cmaq_obs/obs_12se1_v3_all
    output_dir: /path/to/offline_obs_out
    bundle_dir: /path/to/bundle_12se1_48h_v3   # optional manifest cross-check
    hours: null                                # optional list of ints; null = all saved hours
    write_obs_equiv: true

Or with an ``observations:`` block matching ``run_12se1_gpu.py``::

    aconc_dir: /path/to/aconc_sat_hours
    output_dir: /path/to/offline_obs_out
    observations:
      obs_bundle_dir: ~/cmaq_obs/obs_12se1_v3_all
      write_obs_equiv: true
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

# Ensure float64 operator accumulation matches the online forward path
os.environ.setdefault("JAX_ENABLE_X64", "True")

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from cmaq_jax.config import (
    KNOWN_SECTIONS,
    build_yaml_cli_parser,
    format_cmaq_jax_banner,
    load_config_file,
)
from cmaq_jax.obs.batch import ObsBundleLoader, ObservationsConfig
from cmaq_jax.obs.cost import (
    ObsEvalAccumulator,
    compute_obs_equivalents,
    save_obs_equiv_hour,
)

_ACONC_HOUR_RE = re.compile(r"^aconc_aelmo_hour_(\d+)\.npz$")


@dataclass(frozen=True)
class OfflineObsEquivConfig:
    """Resolved YAML configuration for ``scripts/obs_equiv_offline.py``."""

    aconc_dir: Path
    output_dir: Path
    obs_cfg: ObservationsConfig
    bundle_dir: Path | None = None
    hours: tuple[int, ...] | None = None


def _extract_offline_obs_config(
    raw: Mapping[str, Any],
    cfg_path: Path,
) -> OfflineObsEquivConfig:
    """Parse standalone or multi-stage YAML into :class:`OfflineObsEquivConfig`."""
    shared = raw.get("shared") or raw.get("common") or {}
    if shared and not isinstance(shared, Mapping):
        raise ValueError(f"'shared' section in {cfg_path} must be a mapping.")
    run_sec = raw.get("run") or {}
    if run_sec and not isinstance(run_sec, Mapping):
        raise ValueError(f"'run' section in {cfg_path} must be a mapping.")

    is_multi_stage = any(k in raw for k in (*KNOWN_SECTIONS, "shared", "common"))
    norm: dict[str, Any] = {str(k).strip().replace("-", "_"): v for k, v in raw.items()}
    if not is_multi_stage:
        allowed_top = {
            "aconc_dir",
            "output_dir",
            "obs_bundle_dir",
            "bundle_dir",
            "observations",
            "hours",
            "write_obs_equiv",
            "products",
        }
        unknown = sorted(k for k in norm if k not in allowed_top)
        if unknown:
            raise ValueError(
                f"Unknown config key(s) in {cfg_path}: {unknown}. "
                f"Allowed top-level keys: {sorted(allowed_top)}."
            )

    aconc_raw = norm.get("aconc_dir")
    if aconc_raw is None and isinstance(run_sec, Mapping):
        aconc_raw = run_sec.get("output_dir")
    if aconc_raw is None:
        raise ValueError(f"Missing required 'aconc_dir' in {cfg_path}.")
    aconc_dir = Path(str(aconc_raw)).expanduser()

    out_raw = norm.get("output_dir")
    if out_raw is None:
        raise ValueError(f"Missing required 'output_dir' in {cfg_path}.")
    output_dir = Path(str(out_raw)).expanduser()

    bundle_raw = norm.get("bundle_dir")
    if bundle_raw is None and isinstance(shared, Mapping):
        bundle_raw = shared.get("bundle_dir")
    if bundle_raw is None and isinstance(run_sec, Mapping):
        bundle_raw = run_sec.get("bundle_dir")
    bundle_dir = Path(str(bundle_raw)).expanduser() if bundle_raw is not None else None

    obs_raw = norm.get("observations")
    if obs_raw is None and isinstance(run_sec, Mapping):
        obs_raw = run_sec.get("observations")
    if obs_raw is None and isinstance(shared, Mapping):
        obs_raw = shared.get("observations")

    if obs_raw is not None:
        if not isinstance(obs_raw, Mapping):
            raise ValueError(f"'observations' in {cfg_path} must be a mapping.")
        obs_map = dict(obs_raw)
        if "obs_bundle_dir" not in obs_map and norm.get("obs_bundle_dir") is not None:
            obs_map["obs_bundle_dir"] = norm["obs_bundle_dir"]
        if "write_obs_equiv" not in obs_map and norm.get("write_obs_equiv") is not None:
            obs_map["write_obs_equiv"] = norm["write_obs_equiv"]
        obs_cfg = ObservationsConfig.from_mapping(obs_map)
    else:
        obs_bdir = norm.get("obs_bundle_dir")
        if obs_bdir is None:
            raise ValueError(
                f"Missing required 'obs_bundle_dir' (top-level or under 'observations:') in {cfg_path}."
            )
        obs_map = {
            "obs_bundle_dir": obs_bdir,
            "write_obs_equiv": norm.get("write_obs_equiv", True),
        }
        if norm.get("products") is not None:
            obs_map["products"] = norm["products"]
        obs_cfg = ObservationsConfig.from_mapping(obs_map)

    hours_raw = norm.get("hours")
    hours_tuple: tuple[int, ...] | None = None
    if hours_raw is not None:
        if isinstance(hours_raw, (int, np.integer)) and not isinstance(hours_raw, bool):
            hours_tuple = (int(hours_raw),)
        elif isinstance(hours_raw, Sequence) and not isinstance(hours_raw, (str, bytes)):
            hours_list = [int(h) for h in hours_raw]
            if any(h < 0 for h in hours_list):
                raise ValueError(f"'hours' entries must be >= 0, got {hours_list}.")
            hours_tuple = tuple(sorted(set(hours_list)))
        else:
            raise ValueError(f"'hours' must be a list of integers or null, got {hours_raw!r}.")

    return OfflineObsEquivConfig(
        aconc_dir=aconc_dir,
        output_dir=output_dir,
        obs_cfg=obs_cfg,
        bundle_dir=bundle_dir,
        hours=hours_tuple,
    )


def discover_aconc_hours(aconc_dir: Path) -> dict[int, Path]:
    """Return ``{hour_idx: npz_path}`` for all ``aconc_aelmo_hour_XXXX.npz`` files in ``aconc_dir``."""
    if not aconc_dir.is_dir():
        raise FileNotFoundError(f"aconc_dir not found: {aconc_dir}")
    found: dict[int, Path] = {}
    for p in sorted(aconc_dir.iterdir()):
        if not p.is_file():
            continue
        m = _ACONC_HOUR_RE.match(p.name)
        if m is not None:
            found[int(m.group(1))] = p
    return dict(sorted(found.items()))


def load_hourly_output_from_aconc_npz(path: str | Path) -> tuple[SimpleNamespace, tuple[int, int, int]]:
    """Load saved ``aconc_aelmo_hour_XXXX.npz`` into an online-compatible ``hr_out`` namespace.

    Arrays are cast to ``float64`` JAX arrays so :func:`compute_obs_equivalents`
    executes the exact same float64 operator path as ``scripts/run_12se1_gpu.py``.
    """
    with np.load(Path(path)) as d:
        if "gas_aconc" not in d:
            raise KeyError(f"Saved aconc file {path} is missing required array 'gas_aconc'.")
        gas_np = np.asarray(d["gas_aconc"], dtype=np.float64)
        if gas_np.ndim != 4:
            raise ValueError(f"Expected 4D gas_aconc (nz, ny, nx, ns), got shape {gas_np.shape} in {path}.")
        grid_shape = (int(gas_np.shape[0]), int(gas_np.shape[1]), int(gas_np.shape[2]))
        nr_arr = (
            jnp.asarray(np.asarray(d["nr_aconc"], dtype=np.float64), dtype=jnp.float64)
            if "nr_aconc" in d
            else None
        )
        aod_arr = (
            jnp.asarray(np.asarray(d["aod_550"], dtype=np.float64), dtype=jnp.float64)
            if "aod_550" in d
            else None
        )
        pm25_arr = (
            jnp.asarray(np.asarray(d["aelmo_PM25_TOT"], dtype=np.float64), dtype=jnp.float64)
            if "aelmo_PM25_TOT" in d
            else None
        )
        hr_out = SimpleNamespace(
            aconc=jnp.asarray(gas_np, dtype=jnp.float64),
            nr_aconc=nr_arr,
            aero_aconc=None,
            aod_550=aod_arr,
            pm25_tot=pm25_arr,
        )
    return hr_out, grid_shape


def run_offline_obs_equiv(cfg: OfflineObsEquivConfig) -> dict[str, Any]:
    """Evaluate observation operators offline on saved ``aconc_aelmo_hour_*.npz`` files."""
    t0 = time.perf_counter()
    avail = discover_aconc_hours(cfg.aconc_dir)
    if not avail:
        raise FileNotFoundError(
            f"No 'aconc_aelmo_hour_XXXX.npz' files found in {cfg.aconc_dir}."
        )

    if cfg.hours is not None:
        missing = [h for h in cfg.hours if h not in avail]
        if missing:
            raise FileNotFoundError(
                f"Requested hour(s) {missing} not found in {cfg.aconc_dir} "
                f"(available: {sorted(avail)})."
            )
        target_hours = list(cfg.hours)
    else:
        target_hours = sorted(avail)

    # Peek first saved file's 3D grid shape for strict obs-bundle validation
    with np.load(avail[target_hours[0]]) as d0:
        if "gas_aconc" not in d0:
            raise KeyError(f"Saved file {avail[target_hours[0]]} lacks 'gas_aconc'.")
        s0 = d0["gas_aconc"].shape
        grid_shape = (int(s0[0]), int(s0[1]), int(s0[2]))

    obs_loader = ObsBundleLoader(
        cfg.obs_cfg.obs_bundle_dir,
        model_bundle_dir=cfg.bundle_dir,
        products=cfg.obs_cfg.resolved_product_names(),
        product_weights=cfg.obs_cfg.product_weight_map(),
        product_evaluate_only=cfg.obs_cfg.product_evaluate_only_map(),
        expected_grid_shape=grid_shape,
    )
    if "grid_shape" in obs_loader.metadata:
        exp_shape = tuple(int(v) for v in obs_loader.metadata["grid_shape"])
        if exp_shape != grid_shape:
            raise ValueError(
                f"Grid shape mismatch: aconc files have {grid_shape} vs obs bundle {exp_shape}."
            )

    in_range_hours = [h for h in target_hours if 0 <= h < obs_loader.n_hours]
    if not in_range_hours:
        raise ValueError(
            f"None of the saved hours {target_hours} fall within obs bundle range [0, {obs_loader.n_hours})."
        )

    out_dir = cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_eval_acc = ObsEvalAccumulator()
    equiv_files_written = 0

    for h in in_range_hours:
        hr_out, h_shape = load_hourly_output_from_aconc_npz(avail[h])
        if h_shape != grid_shape:
            raise ValueError(
                f"Hour {h} file {avail[h]} has grid shape {h_shape}, expected {grid_shape}."
            )
        obs_batches_h, obs_metas_h = obs_loader.load_hour_with_meta(h)
        h_equiv_map = compute_obs_equivalents(hr_out, obs_batches_h, aero_table=None)
        for ob_b, ob_m in zip(obs_batches_h, obs_metas_h):
            h_np = h_equiv_map[ob_b.product]
            obs_eval_acc.add_hour(ob_b, ob_m, h_np)
            if cfg.obs_cfg.write_obs_equiv:
                save_obs_equiv_hour(
                    out_dir,
                    ob_b.product,
                    h,
                    y=np.asarray(jax.device_get(ob_b.y), dtype=np.float64),
                    h=h_np,
                    sigma=np.asarray(jax.device_get(ob_b.sigma), dtype=np.float64),
                    mask=np.asarray(jax.device_get(ob_b.mask), dtype=np.bool_),
                    meta=ob_m,
                    units=ob_b.units,
                )
                equiv_files_written += 1

    summary_path = obs_eval_acc.write_summary(out_dir)
    summary_payload = obs_eval_acc.summarize()
    elapsed_s = time.perf_counter() - t0
    return {
        "output_dir": str(out_dir),
        "summary_path": str(summary_path),
        "hours_evaluated": in_range_hours,
        "products": list(obs_loader.products),
        "equiv_files_written": equiv_files_written,
        "elapsed_s": elapsed_s,
        "summary": summary_payload,
    }


def main(argv: Sequence[str] | str | Path | None = None) -> dict[str, Any]:
    if isinstance(argv, (str, Path)):
        argv_list: Sequence[str] | None = [str(argv)]
    else:
        argv_list = argv

    cli_parser = build_yaml_cli_parser(
        description=(
            "Evaluate CMAQ-JAX observation operators offline on saved "
            "aconc_aelmo_hour_*.npz files and an obs bundle."
        ),
        section="observations",
        template_hint="configs/obs_12se1.yaml",
    )
    cli_args = cli_parser.parse_args(argv_list)
    if cli_args.config_pos is not None and cli_args.config_opt is not None:
        cli_parser.error("Specify the config file either positionally or via --config, not both.")
    cfg_path = cli_args.config_opt if cli_args.config_opt is not None else cli_args.config_pos
    if cfg_path is None:
        cli_parser.error(
            "A YAML/JSON configuration file is required (e.g. `CONFIG.yaml` or `--config CONFIG.yaml`)."
        )

    raw = load_config_file(cfg_path)
    cfg = _extract_offline_obs_config(raw, cfg_path)

    print(format_cmaq_jax_banner("Offline Observation Operator Evaluator"), flush=True)
    print(f"Config       : {cfg_path}", flush=True)
    print(f"ACONC dir    : {cfg.aconc_dir}", flush=True)
    print(f"Obs bundle   : {cfg.obs_cfg.obs_bundle_dir}", flush=True)
    print(f"Output dir   : {cfg.output_dir}", flush=True)

    result = run_offline_obs_equiv(cfg)
    summ = result["summary"]
    print(
        f"Evaluated {len(result['hours_evaluated'])} hour(s) "
        f"{result['hours_evaluated']} in {result['elapsed_s']:.2f}s | "
        f"total_cost={summ['total_cost']:.4f}",
        flush=True,
    )
    for prod, m in summ["products"].items():
        ev_tag = " [evaluate_only]" if m.get("evaluate_only") else ""
        mo = m.get("mean_obs")
        mm = m.get("mean_model")
        r_v = m.get("r")
        rmse = m.get("rmse")
        units = m.get("units", "")
        fmt = ".3e" if "mol" in units else (".3f" if units in ("1", "ln(VMR)") else ".2f")
        mo_s = format(mo, fmt) if mo is not None else "nan"
        mm_s = format(mm, fmt) if mm is not None else "nan"
        r_s = f"{r_v:.4f}" if r_v is not None else "nan"
        rmse_s = format(rmse, fmt) if rmse is not None else "nan"
        print(
            f"  - {prod:18s} ({units:8s}) | n={m['n']:5d} | obs={mo_s:>10s} | "
            f"mod={mm_s:>10s} | R={r_s:>7s} | RMSE={rmse_s:>10s}{ev_tag}",
            flush=True,
        )
    print(f"Summary      : {result['summary_path']}", flush=True)
    return result


if __name__ == "__main__":
    main()
