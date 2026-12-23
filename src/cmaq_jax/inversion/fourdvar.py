"""4D-Var emission inversion outer loop, shared runtime helpers, and checkpointing.

Implements §§3–6 of ``docs/dev/FOURDVAR_SPEC.md``:
  - :class:`InversionConfig`: validated YAML ``inversion:`` block (§6).
  - Factored runtime helpers (:func:`strip_disabled_met`, :func:`make_hour_step_core`,
    :func:`make_met_pair_loader`) shared with ``scripts/run_12se1_gpu.py`` (§8).
  - :func:`run_4dvar`: outer L-BFGS optimization loop calling
    :func:`~cmaq_jax.driver_3d.run_hourly_adjoint` with disk checkpoints
    (``inversion_dir/ckpt/``), per-evaluation ``eval_XXXX.npz``, per-iteration
    ``iter_XXXX.json`` + ``iter_XXXX_lbfgs.npz``, exact resume, ROS3 unfinished
    guardrail, before/after observation diagnostics, and figures.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..aero_data import AeroTable
from ..driver_3d import (
    Grid3D,
    HourlyStepOutput,
    Met3D,
    ROS3UnfinishedError,
    State3D,
    _atomic_write_json,
    run_3d_hour,
    run_hourly_adjoint,
)
from ..obs.batch import ObsBatch, ObsHourMeta
from ..obs.cost import make_obs_hour_loss, obs_batch_cost
from ..obs.operators import apply_operator
from ..solvers.ros3 import ROS3Config
from .background import BackgroundTransform, VALID_CORRELATIONS
from .controls import (
    ControlLayout,
    DEFAULT_ZERO_EMIS_REL_THRESHOLD,
    SpeciesGroupSpec,
    VALID_EMIS_LAYER_MODES,
    VALID_TIME_BLOCKS,
    scale_met_emissions_by_groups,
)
from .diagnostics import (
    ObsResidualCollector,
    evaluate_forward_obs_diagnostics,
    generate_inversion_figures,
)
from .lbfgs import LBFGSConfig, LBFGSState, run_lbfgs


# ---------------------------------------------------------------------------
# Factored shared runtime helpers (used by both run_12se1_gpu.py and run_4dvar.py)
# ---------------------------------------------------------------------------


def strip_disabled_met(
    m: Met3D,
    *,
    cldproc_enabled: bool,
    phot_cloud_optics_enabled: bool,
    online_aero_depv_enabled: bool,
    sfc_hono_enabled: bool,
    abflux_enabled: bool,
    pvo3_enabled: bool,
    force_abflux_fert_h0: bool = False,
    start_hour: int = 0,
    hour_idx: int | None = None,
) -> Met3D:
    """Drop disabled optional forcing leaves from ``Met3D`` to keep PyTree shapes invariant."""
    if (not cldproc_enabled) and (not phot_cloud_optics_enabled) and m.cloud_met is not None:
        m = dataclasses.replace(m, cloud_met=None)
    if (not online_aero_depv_enabled) and m.stage_aero_met is not None:
        if sfc_hono_enabled and m.lai is None:
            m = dataclasses.replace(m, lai=m.stage_aero_met.lai)
        m = dataclasses.replace(m, stage_aero_met=None)
    if (not abflux_enabled) and m.stage_bidi_met is not None:
        m = dataclasses.replace(m, stage_bidi_met=None)
    elif (
        force_abflux_fert_h0
        and hour_idx is not None
        and hour_idx == start_hour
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


def make_hour_step_core(
    *,
    model: Any,
    grid: Grid3D,
    steps_per_hour: int,
    dt_sec: float,
    ros3_cfg: ROS3Config,
    chem_solver: str,
    chem_chunk: int | None,
    aero_chunk: int | None,
    phot_chunk: int | None,
    cld_chunk: int | None,
    ckpt_chunks: bool,
    ckpt_ops: bool,
    checkpoint_segments: int | None = None,
    vdiff_max_substeps: int,
    vdiff_n_substeps: int | None,
    hadv_max_substeps: int,
    hadv_cfl: float,
    hadv_n_substeps: int | None,
    hdiff_max_substeps: int,
    hdiff_n_substeps: int | None,
    aero_map: Any,
    aero_enabled: bool,
    volinorg_n_substeps: int | None,
    aero_icbc_check: bool,
    bc_aero_m2wet: bool,
    bc_aero_m2use: bool,
    iso_compat: Any,
    volinorg_stop_grad_coarse_rev: bool,
    grav_setl_enabled: bool,
    grav_setl_max_substeps: int,
    grav_setl_n_substeps: int | None,
    pvo3_enabled: bool,
    sfc_hono_enabled: bool,
    hono_idx: int | None,
    hno3_idx: int | None,
    phot_table: Any,
    optics_table: Any,
    o3_idx: int,
    no2_idx: int,
    phot_cloud_optics_enabled: bool,
    phot_use_acm_cloud: bool,
    phot_aero_optics_enabled: bool,
    aq_table: Any,
    cldproc_enabled: bool,
    cld_res_batch_size: int | None,
    cld_conv_batch_size: int | None,
    aqchem_max_substeps: int,
    aqchem_smooth_ph: bool,
    precision: str,
    track_ros3_clamped_mass: bool,
    return_sanity_diagnostics: bool,
    return_aod_550: bool | None,
    strip_met_fn: Callable[..., Met3D],
    run_3d_hour_fn: Callable[..., HourlyStepOutput] = run_3d_hour,
) -> Callable[[State3D, Met3D, Met3D], HourlyStepOutput]:
    """Build the core single-hour physics step ``(state, met_start, met_end) -> HourlyStepOutput``."""

    def _run_hour_core(st: State3D, met_s: Met3D, met_e: Met3D) -> HourlyStepOutput:
        met_s = strip_met_fn(met_s)
        met_e = strip_met_fn(met_e)
        return run_3d_hour_fn(
            model.rtab,
            model.ktab,
            st,
            met_s,
            grid,
            met_end=met_e,
            n_steps=steps_per_hour,
            dt_sec=dt_sec,
            ros3_config=ros3_cfg,
            chem_solver=chem_solver,
            sparse_pattern=model.sparse_lu,
            chem_chunk_size=chem_chunk,
            chem_checkpoint_chunks=ckpt_chunks,
            checkpoint_operators=ckpt_ops,
            checkpoint_segments=checkpoint_segments,
            vdiff_max_substeps=vdiff_max_substeps,
            vdiff_n_substeps=vdiff_n_substeps,
            hadv_max_substeps=hadv_max_substeps,
            hadv_cfl=hadv_cfl,
            hadv_n_substeps=hadv_n_substeps,
            hdiff_max_substeps=hdiff_max_substeps,
            hdiff_n_substeps=hdiff_n_substeps,
            aero_map=aero_map if aero_enabled else None,
            enable_aero=aero_enabled,
            aero_chunk_z=aero_chunk,
            aero_checkpoint_chunks=ckpt_chunks,
            volinorg_n_substeps=volinorg_n_substeps,
            aero_icbc_check=aero_icbc_check,
            bc_aero_m2wet=bc_aero_m2wet,
            bc_aero_m2use=bc_aero_m2use,
            isorropia_compat=iso_compat,
            volinorg_stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
            enable_grav_setl=grav_setl_enabled,
            grav_setl_max_substeps=grav_setl_max_substeps,
            grav_setl_n_substeps=grav_setl_n_substeps,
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
            cld_res_batch_size=cld_res_batch_size,
            cld_conv_batch_size=cld_conv_batch_size,
            aqchem_max_substeps=aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
            precision=precision,
            return_ros3_diagnostics=True,
            track_ros3_clamped_mass=track_ros3_clamped_mass,
            return_sanity_diagnostics=return_sanity_diagnostics,
            return_aod_550=return_aod_550,
        )

    return _run_hour_core


def make_met_pair_loader(
    loader: Any,
    *,
    start_hour: int,
    n_avail: int,
    strip_met_fn: Callable[..., Met3D],
) -> Callable[[int], tuple[Met3D, Met3D]]:
    """Build a lazy per-hour ``offset -> (met_start, met_end)`` loader callable."""

    def _load_pair(offset: int) -> tuple[Met3D, Met3D]:
        h = int(start_hour) + int(offset)
        ms = strip_met_fn(loader.load_hour(h), hour_idx=h)
        me = (
            strip_met_fn(loader.load_hour(h + 1), hour_idx=h + 1)
            if (h + 1) < int(n_avail)
            else ms
        )
        return ms, me

    return _load_pair


def make_group_control_hour_step(
    hour_step_core: Callable[[State3D, Met3D, Met3D], HourlyStepOutput],
    group_spec: SpeciesGroupSpec,
    *,
    scale_aero_moments: bool = True,
    emis_layer_mode: str = "all",
) -> Callable[[State3D, jax.Array, tuple[Met3D, Met3D]], HourlyStepOutput]:
    """Wrap ``hour_step_core(st, ms, me)`` with per-group emission scaling."""

    def _step(
        st: State3D,
        group_scale: jax.Array,
        static_pair: tuple[Met3D, Met3D],
    ) -> HourlyStepOutput:
        ms, me = static_pair
        ms_s = scale_met_emissions_by_groups(
            ms,
            group_scale,
            group_spec,
            scale_aero_moments=scale_aero_moments,
            emis_layer_mode=emis_layer_mode,
        )
        me_s = scale_met_emissions_by_groups(
            me,
            group_scale,
            group_spec,
            scale_aero_moments=scale_aero_moments,
            emis_layer_mode=emis_layer_mode,
        )
        return hour_step_core(st, ms_s, me_s)

    return _step


# ---------------------------------------------------------------------------
# Inversion configuration (§6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InversionConfig:
    """Validated YAML ``inversion:`` configuration block (§6)."""

    inversion_dir: Path
    controls: dict[str, tuple[str, ...]]
    control_z_ranges_km: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    control_prior_rel_errors: dict[str, float] = field(default_factory=dict)
    emis_layer_mode: str = "all"
    scale_aero_moments: bool = True
    spatial: bool = True
    time_blocks: str = "window"
    prior_rel_error: float | dict[str, float] = 0.5
    correlation: str = "gaussian"
    length_scale_km: float = 50.0
    zero_emission_cells: str = "fix"
    zero_emission_rel_threshold: float = DEFAULT_ZERO_EMIS_REL_THRESHOLD
    scale_bounds: tuple[float, float] | None = None
    max_iter: int = 20
    gtol_rel: float = 1.0e-2
    ftol_rel: float = 1.0e-3
    lbfgs_memory: int = 8
    resume: bool = True
    allow_ros3_unfinished: bool = False
    plots: bool = True
    normalize_j_obs_report: bool = False

    def __post_init__(self) -> None:
        if not self.controls:
            raise ValueError("inversion.controls must specify at least one species group.")
        if self.emis_layer_mode not in VALID_EMIS_LAYER_MODES:
            raise ValueError(
                f"inversion.emis_layer_mode must be one of {sorted(VALID_EMIS_LAYER_MODES)}, "
                f"got {self.emis_layer_mode!r}."
            )
        if self.time_blocks not in VALID_TIME_BLOCKS:
            raise ValueError(
                f"inversion.time_blocks must be one of {sorted(VALID_TIME_BLOCKS)}, "
                f"got {self.time_blocks!r}."
            )
        if self.correlation not in VALID_CORRELATIONS:
            raise ValueError(
                f"inversion.correlation must be one of {sorted(VALID_CORRELATIONS)}, "
                f"got {self.correlation!r}."
            )
        if self.zero_emission_cells not in ("fix", "free"):
            raise ValueError(
                f"inversion.zero_emission_cells must be 'fix' or 'free', got {self.zero_emission_cells!r}."
            )
        if not np.isfinite(self.zero_emission_rel_threshold) or self.zero_emission_rel_threshold < 0.0:
            raise ValueError(
                f"inversion.zero_emission_rel_threshold must be finite and >= 0, "
                f"got {self.zero_emission_rel_threshold!r}."
            )
        if self.scale_bounds is not None:
            lo, hi = float(self.scale_bounds[0]), float(self.scale_bounds[1])
            if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
                raise ValueError(
                    f"inversion.scale_bounds must satisfy 0 < lo < hi, got {self.scale_bounds!r}."
                )
        if self.max_iter < 0:
            raise ValueError(f"inversion.max_iter must be >= 0, got {self.max_iter}.")
        if self.lbfgs_memory < 1:
            raise ValueError(f"inversion.lbfgs_memory must be >= 1, got {self.lbfgs_memory}.")

    @property
    def u_bounds(self) -> tuple[float, float] | None:
        if self.scale_bounds is None:
            return None
        return (math.log(float(self.scale_bounds[0])), math.log(float(self.scale_bounds[1])))

    def controls_for_resolver(self) -> dict[str, Any]:
        """Return controls dict (including per-group ``z_min_km``/``z_max_km``) for ``resolve_species_groups``."""
        out: dict[str, Any] = {}
        for g_name, sp_tuple in self.controls.items():
            zr = self.control_z_ranges_km.get(g_name)
            if zr is None or (zr[0] is None and zr[1] is None):
                out[g_name] = list(sp_tuple)
            else:
                entry: dict[str, Any] = {"species": list(sp_tuple)}
                if zr[0] is not None:
                    entry["z_min_km"] = float(zr[0])
                if zr[1] is not None:
                    entry["z_max_km"] = float(zr[1])
                out[g_name] = entry
        return out

    def resolved_prior_rel_error(self) -> dict[str, float]:
        """Return per-group ``prior_rel_error`` merging group-level overrides over top-level default."""
        out: dict[str, float] = {}
        for g_name in self.controls:
            if g_name in self.control_prior_rel_errors:
                out[g_name] = float(self.control_prior_rel_errors[g_name])
            elif isinstance(self.prior_rel_error, Mapping):
                if g_name not in self.prior_rel_error:
                    raise ValueError(
                        f"Missing prior_rel_error for control group {g_name!r}."
                    )
                out[g_name] = float(self.prior_rel_error[g_name])
            else:
                out[g_name] = float(self.prior_rel_error)
        return out

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "inversion_dir": str(self.inversion_dir),
            "controls": {k: list(v) for k, v in self.controls.items()},
            "control_z_ranges_km": {
                k: [v[0], v[1]] for k, v in self.control_z_ranges_km.items()
            },
            "resolved_prior_rel_error": self.resolved_prior_rel_error(),
            "emis_layer_mode": self.emis_layer_mode,
            "scale_aero_moments": bool(self.scale_aero_moments),
            "spatial": bool(self.spatial),
            "time_blocks": self.time_blocks,
            "prior_rel_error": (
                dict(self.prior_rel_error)
                if isinstance(self.prior_rel_error, Mapping)
                else float(self.prior_rel_error)
            ),
            "correlation": self.correlation,
            "length_scale_km": float(self.length_scale_km),
            "zero_emission_cells": self.zero_emission_cells,
            "zero_emission_rel_threshold": float(self.zero_emission_rel_threshold),
            "scale_bounds": list(self.scale_bounds) if self.scale_bounds is not None else None,
            "max_iter": int(self.max_iter),
            "gtol_rel": float(self.gtol_rel),
            "ftol_rel": float(self.ftol_rel),
            "lbfgs_memory": int(self.lbfgs_memory),
            "resume": bool(self.resume),
            "allow_ros3_unfinished": bool(self.allow_ros3_unfinished),
            "plots": bool(self.plots),
            "normalize_j_obs_report": bool(self.normalize_j_obs_report),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> InversionConfig:
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Config block 'inversion' must be a mapping, got {type(raw).__name__}."
            )
        valid_keys = {
            "inversion_dir",
            "controls",
            "emis_layer_mode",
            "scale_aero_moments",
            "spatial",
            "time_blocks",
            "prior_rel_error",
            "correlation",
            "length_scale_km",
            "zero_emission_cells",
            "zero_emission_rel_threshold",
            "scale_bounds",
            "max_iter",
            "gtol_rel",
            "ftol_rel",
            "lbfgs_memory",
            "resume",
            "allow_ros3_unfinished",
            "plots",
            "normalize_j_obs_report",
        }
        norm: dict[str, Any] = {}
        unknown: list[str] = []
        for rk, rv in raw.items():
            k = str(rk).strip().replace("-", "_")
            if k not in valid_keys:
                unknown.append(k)
                continue
            if k in norm:
                raise ValueError(f"Duplicate key {k!r} in 'inversion' config block.")
            norm[k] = rv
        if unknown:
            raise ValueError(
                f"Unknown key(s) in 'inversion' config block: {sorted(unknown)}. "
                f"Valid keys: {sorted(valid_keys)}."
            )

        if "inversion_dir" not in norm or not str(norm["inversion_dir"] or "").strip():
            raise ValueError("Config block 'inversion' requires 'inversion_dir'.")
        if "controls" not in norm or not isinstance(norm["controls"], Mapping):
            raise ValueError(
                "Config block 'inversion' requires 'controls' mapping group_name -> species list or dict."
            )

        controls_dict: dict[str, tuple[str, ...]] = {}
        z_ranges_km: dict[str, tuple[float | None, float | None]] = {}
        group_prior_errs: dict[str, float] = {}
        valid_group_keys = {"species", "z_min_km", "z_max_km", "z_min_m", "z_max_m", "prior_rel_error"}
        for raw_g_name, sp_val in norm["controls"].items():
            g_name = str(raw_g_name).strip()
            if isinstance(sp_val, Mapping):
                gnorm: dict[str, Any] = {}
                g_unknown: list[str] = []
                for gk, gv in sp_val.items():
                    nk = str(gk).strip().replace("-", "_")
                    if nk not in valid_group_keys:
                        g_unknown.append(nk)
                        continue
                    gnorm[nk] = gv
                if g_unknown:
                    raise ValueError(
                        f"Unknown key(s) in inversion.controls.{g_name}: {sorted(g_unknown)}. "
                        f"Valid keys: {sorted(valid_group_keys)}."
                    )
                if "species" not in gnorm:
                    raise ValueError(f"inversion.controls.{g_name} mapping requires 'species'.")
                raw_sp = gnorm["species"]
                if "z_min_km" in gnorm and "z_min_m" in gnorm:
                    raise ValueError(f"inversion.controls.{g_name}: specify z_min_km or z_min_m, not both.")
                if "z_max_km" in gnorm and "z_max_m" in gnorm:
                    raise ValueError(f"inversion.controls.{g_name}: specify z_max_km or z_max_m, not both.")
                zlo_km = (
                    float(gnorm["z_min_km"])
                    if gnorm.get("z_min_km") is not None
                    else (float(gnorm["z_min_m"]) / 1000.0 if gnorm.get("z_min_m") is not None else None)
                )
                zhi_km = (
                    float(gnorm["z_max_km"])
                    if gnorm.get("z_max_km") is not None
                    else (float(gnorm["z_max_m"]) / 1000.0 if gnorm.get("z_max_m") is not None else None)
                )
                if zlo_km is not None and zhi_km is not None and zlo_km >= zhi_km:
                    raise ValueError(
                        f"inversion.controls.{g_name} requires z_min_km < z_max_km, got [{zlo_km}, {zhi_km})."
                    )
                if zlo_km is not None or zhi_km is not None:
                    z_ranges_km[g_name] = (zlo_km, zhi_km)
                if gnorm.get("prior_rel_error") is not None:
                    if isinstance(gnorm["prior_rel_error"], bool):
                        raise ValueError(
                            f"inversion.controls.{g_name}.prior_rel_error must be numeric."
                        )
                    group_prior_errs[g_name] = float(gnorm["prior_rel_error"])
            else:
                raw_sp = sp_val

            if isinstance(raw_sp, str):
                sp_tuple = tuple(s.strip().upper() for s in raw_sp.split(",") if s.strip())
            elif isinstance(raw_sp, Sequence):
                sp_tuple = tuple(str(s).strip().upper() for s in raw_sp if str(s).strip())
            else:
                raise ValueError(
                    f"inversion.controls.{g_name} species must be a list or string, "
                    f"got {type(raw_sp).__name__}."
                )
            if not sp_tuple:
                raise ValueError(f"inversion.controls.{g_name} cannot be empty.")
            controls_dict[g_name] = sp_tuple

        def _req_bool(key: str, default: bool) -> bool:
            val = norm.get(key, default)
            if not isinstance(val, bool):
                raise ValueError(f"inversion.{key} must be a boolean (true/false), got {val!r}.")
            return val

        def _req_int(key: str, default: int) -> int:
            val = norm.get(key, default)
            if isinstance(val, bool):
                raise ValueError(f"inversion.{key} must be an integer, got boolean {val!r}.")
            return int(val)

        def _req_float(key: str, default: float) -> float:
            val = norm.get(key, default)
            if isinstance(val, bool):
                raise ValueError(f"inversion.{key} must be a float, got boolean {val!r}.")
            return float(val)

        pre_raw = norm.get("prior_rel_error", 0.5)
        if isinstance(pre_raw, Mapping):
            prior_rel: float | dict[str, float] = {
                str(k).strip(): float(v) for k, v in pre_raw.items()
            }
        elif isinstance(pre_raw, bool):
            raise ValueError(f"inversion.prior_rel_error must be numeric or mapping, got {pre_raw!r}.")
        else:
            prior_rel = float(pre_raw)

        sb_raw = norm.get("scale_bounds", None)
        scale_bounds: tuple[float, float] | None = None
        if sb_raw is not None:
            if not isinstance(sb_raw, Sequence) or isinstance(sb_raw, (str, bytes)) or len(sb_raw) != 2:
                raise ValueError(
                    f"inversion.scale_bounds must be a 2-element list [min_s, max_s], got {sb_raw!r}."
                )
            scale_bounds = (float(sb_raw[0]), float(sb_raw[1]))

        return cls(
            inversion_dir=Path(str(norm["inversion_dir"])).expanduser(),
            controls=controls_dict,
            control_z_ranges_km=z_ranges_km,
            control_prior_rel_errors=group_prior_errs,
            emis_layer_mode=str(norm.get("emis_layer_mode", "all")).strip().lower(),
            scale_aero_moments=_req_bool("scale_aero_moments", True),
            spatial=_req_bool("spatial", True),
            time_blocks=str(norm.get("time_blocks", "window")).strip().lower(),
            prior_rel_error=prior_rel,
            correlation=str(norm.get("correlation", "gaussian")).strip().lower(),
            length_scale_km=_req_float("length_scale_km", 50.0),
            zero_emission_cells=str(norm.get("zero_emission_cells", "fix")).strip().lower(),
            zero_emission_rel_threshold=_req_float(
                "zero_emission_rel_threshold", DEFAULT_ZERO_EMIS_REL_THRESHOLD
            ),
            scale_bounds=scale_bounds,
            max_iter=_req_int("max_iter", 20),
            gtol_rel=_req_float("gtol_rel", 1.0e-2),
            ftol_rel=_req_float("ftol_rel", 1.0e-3),
            lbfgs_memory=_req_int("lbfgs_memory", 8),
            resume=_req_bool("resume", True),
            allow_ros3_unfinished=_req_bool("allow_ros3_unfinished", False),
            plots=_req_bool("plots", True),
            normalize_j_obs_report=_req_bool("normalize_j_obs_report", False),
        )


# ---------------------------------------------------------------------------
# Bookkeeping & resume helpers (§4)
# ---------------------------------------------------------------------------


def _save_eval_npz_atomic(
    path: Path,
    *,
    v: np.ndarray,
    u: np.ndarray,
    j_total: float,
    j_b: float,
    j_obs: float,
    j_obs_by_product: Mapping[str, float],
    n_obs_total: int,
    g_v: np.ndarray,
    wall_s: float,
    ros3_unfinished_cells: int,
    n_clipped: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    prod_names = sorted(j_obs_by_product.keys())
    prod_vals = np.asarray([float(j_obs_by_product[p]) for p in prod_names], dtype=np.float64)
    tmp = path.with_name(f".{path.name}.tmp.npz")
    np.savez(
        tmp,
        v=np.asarray(v, dtype=np.float64),
        u=np.asarray(u, dtype=np.float64),
        J=np.asarray(float(j_total), dtype=np.float64),
        J_b=np.asarray(float(j_b), dtype=np.float64),
        J_obs=np.asarray(float(j_obs), dtype=np.float64),
        product_names=np.asarray(prod_names, dtype=str),
        J_obs_products=prod_vals,
        J_obs_by_product_json=np.asarray(json.dumps({p: float(j_obs_by_product[p]) for p in prod_names})),
        n_obs_total=np.asarray(int(n_obs_total), dtype=np.int64),
        g_v=np.asarray(g_v, dtype=np.float64),
        wall_s=np.asarray(float(wall_s), dtype=np.float64),
        ros3_unfinished_cells=np.asarray(int(ros3_unfinished_cells), dtype=np.int64),
        n_clipped=np.asarray(int(n_clipped), dtype=np.int64),
    )
    tmp.replace(path)
    return path


def _find_latest_completed_iteration(inversion_dir: Path) -> int | None:
    """Return the highest iteration index having both ``iter_XXXX.json`` and ``iter_XXXX_lbfgs.npz``."""
    best: int | None = None
    for json_path in sorted(inversion_dir.glob("iter_*.json")):
        stem = json_path.stem  # iter_0003
        parts = stem.split("_")
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        it = int(parts[1])
        lbfgs_path = inversion_dir / f"iter_{it:04d}_lbfgs.npz"
        if lbfgs_path.is_file():
            if best is None or it > best:
                best = it
    return best


def _extract_unfinished_count(adj_res: Any) -> int:
    u_fwd = (
        int(adj_res.ros3_diag_fwd.unfinished_cells)
        if getattr(adj_res, "ros3_diag_fwd", None) is not None
        else 0
    )
    u_bwd = (
        int(adj_res.ros3_diag_bwd.unfinished_cells)
        if getattr(adj_res, "ros3_diag_bwd", None) is not None
        else 0
    )
    return max(u_fwd, u_bwd)


# ---------------------------------------------------------------------------
# Outer 4D-Var loop (§3.1, §4, §5)
# ---------------------------------------------------------------------------


@dataclass
class FourDVarResult:
    """Complete result of :func:`run_4dvar`."""

    v: np.ndarray
    u: np.ndarray
    prior_scale: np.ndarray
    posterior_scale: np.ndarray
    stop_reason: str
    converged: bool
    n_iterations: int
    n_evaluations: int
    iterations: list[dict[str, Any]]
    eval_wall_times: list[float]
    mean_eval_wall_s: float
    total_wall_s: float
    summary: dict[str, Any]
    obs_summary_prior: dict[str, Any] | None = None
    obs_summary_posterior: dict[str, Any] | None = None
    figure_paths: list[Path] = field(default_factory=list)


def run_4dvar(
    *,
    hour_step_fn: Callable[..., HourlyStepOutput],
    state0: State3D,
    n_hours: int,
    hour_static: Sequence[Any] | Callable[[int], Any] | None,
    hour_obs_batches: Sequence[Sequence[ObsBatch]] | Callable[[int], Sequence[ObsBatch]],
    layout: ControlLayout,
    background: BackgroundTransform,
    config: InversionConfig,
    hour_obs_metas: Sequence[Sequence[ObsHourMeta]] | Callable[[int], Sequence[ObsHourMeta]] | None = None,
    aero_table: AeroTable | None = None,
    init_wdep: bool | None = None,
    provenance: Mapping[str, Any] | None = None,
    checkpoint_meta: Mapping[str, Any] | None = None,
    v_init: np.ndarray | None = None,
    verbose: bool = True,
    checkpoint_segments: int | None = None,
    offload_steps: bool = False,
) -> FourDVarResult:
    """Execute the 4D-Var emission inversion outer loop (§3–§5).

    Uses :func:`~cmaq_jax.driver_3d.run_hourly_adjoint` with disk checkpoints in
    ``config.inversion_dir / "ckpt"`` (overwritten each evaluation) and host-side
    ``float64`` L-BFGS (:func:`~cmaq_jax.inversion.lbfgs.run_lbfgs`).
    """
    t_start = time.perf_counter()
    inv_dir = Path(config.inversion_dir)
    inv_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = inv_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    loss_fn = make_obs_hour_loss(aero_table=aero_table)
    kernel_cache: dict[str, Any] = {}

    # Restore previous completed iteration when resume=True
    restored_state: LBFGSState | None = None
    iterations_log: list[dict[str, Any]] = []
    eval_wall_times: list[float] = []
    resumed_from_iter: int | None = None

    if config.resume:
        last_iter = _find_latest_completed_iteration(inv_dir)
        if last_iter is not None:
            lbfgs_file = inv_dir / f"iter_{last_iter:04d}_lbfgs.npz"
            restored_state = LBFGSState.load_npz(lbfgs_file)
            resumed_from_iter = int(last_iter)
            for it in range(last_iter + 1):
                it_json = inv_dir / f"iter_{it:04d}.json"
                if it_json.is_file():
                    iterations_log.append(json.loads(it_json.read_text(encoding="utf-8")))
            for ev_i in range(restored_state.n_evals):
                ev_npz = inv_dir / f"eval_{ev_i:04d}.npz"
                if ev_npz.is_file():
                    with np.load(ev_npz) as d:
                        if "wall_s" in d:
                            eval_wall_times.append(float(d["wall_s"].item()))
            if verbose:
                print(
                    f"[4D-Var] Resuming from completed iteration {last_iter} "
                    f"(J={restored_state.cost:.6e}, n_evals={restored_state.n_evals})",
                    flush=True,
                )

    prior_collector_from_eval0: ObsResidualCollector | None = None
    prior_obs_summary_path = inv_dir / "obs_summary_prior.json"
    posterior_obs_summary_path = inv_dir / "obs_summary_posterior.json"

    def _eval_fn(v_flat: np.ndarray, eval_idx: int) -> tuple[float, np.ndarray, dict[str, Any]]:
        nonlocal prior_collector_from_eval0
        t_ev0 = time.perf_counter()

        u_arr = background.v_to_u(v_flat)
        s_hours, n_clipped = layout.u_to_hour_scales(u_arr)
        if n_clipped > 0 and verbose:
            print(
                f"  [4D-Var eval {eval_idx:04d}] WARNING: clipped {n_clipped} control entries to "
                f"scale_bounds={config.scale_bounds}",
                flush=True,
            )

        # Accumulate per-product J_obs (and prior obs diagnostics on eval 0 at v == 0)
        j_obs_by_product: dict[str, float] = {}
        n_obs_counter = [0]
        capture_prior = (
            eval_idx == 0
            and v_init is None
            and float(np.max(np.abs(v_flat))) == 0.0
            and not prior_obs_summary_path.is_file()
        )
        eval0_collector = ObsResidualCollector() if capture_prior else None

        def _on_fwd_hour(h: int, out_h: HourlyStepOutput, aux_h: Any) -> None:
            batches_h: Sequence[ObsBatch] = (aux_h,) if isinstance(aux_h, ObsBatch) else aux_h
            for batch in batches_h:
                if bool(batch.evaluate_only):
                    continue
                h_val = apply_operator(out_h, batch, aero_table=aero_table)
                c_p = float(obs_batch_cost(h_val, batch))
                prod = str(batch.product)
                j_obs_by_product[prod] = j_obs_by_product.get(prod, 0.0) + c_p
                n_obs_counter[0] += int(np.sum(np.asarray(jax.device_get(batch.mask), dtype=np.bool_)))
            if eval0_collector is not None:
                metas_h = (
                    (hour_obs_metas(h) if callable(hour_obs_metas) else hour_obs_metas[h])
                    if hour_obs_metas is not None
                    else None
                )
                eval0_collector.add_hour_batches(out_h, batches_h, metas_h, aero_table=aero_table)

        adj = run_hourly_adjoint(
            hour_step_fn,
            state0,
            s_hours,
            n_hours=int(n_hours),
            hour_static=hour_static,
            hour_loss_fn=loss_fn,
            hour_loss_aux=hour_obs_batches,
            jit_hour=True,
            init_wdep=init_wdep,
            checkpoint_dir=ckpt_dir,
            resume=False,
            checkpoint_meta=checkpoint_meta,
            fail_on_ros3_unfinished=(not config.allow_ros3_unfinished),
            kernel_cache=kernel_cache,
            on_forward_hour=_on_fwd_hour,
            checkpoint_segments=checkpoint_segments,
            offload_steps=offload_steps,
        )
        jax.block_until_ready(adj.loss)
        wall_s = time.perf_counter() - t_ev0
        eval_wall_times.append(wall_s)

        unfin = _extract_unfinished_count(adj)
        if unfin > 0 and not config.allow_ros3_unfinished:
            raise ROS3UnfinishedError(
                f"4D-Var eval {eval_idx:04d} aborted: ROS3 reported {unfin} unfinished cell-steps "
                f"(set allow_ros3_unfinished=true to override).",
                ros3_diag=adj.ros3_diag_bwd or adj.ros3_diag_fwd,
            )

        j_b, _ = background.cost_and_grad(v_flat)
        j_obs = float(adj.loss)
        j_total = j_b + j_obs
        g_u = layout.pullback_hour_grads(u_arr, adj.hour_grads)
        g_v = background.total_grad_v(v_flat, g_u)

        _save_eval_npz_atomic(
            inv_dir / f"eval_{eval_idx:04d}.npz",
            v=v_flat,
            u=u_arr,
            j_total=j_total,
            j_b=j_b,
            j_obs=j_obs,
            j_obs_by_product=j_obs_by_product,
            n_obs_total=n_obs_counter[0],
            g_v=g_v,
            wall_s=wall_s,
            ros3_unfinished_cells=unfin,
            n_clipped=n_clipped,
        )

        if eval0_collector is not None:
            prior_collector_from_eval0 = eval0_collector
            eval0_collector.write_summary(prior_obs_summary_path)

        aux = {
            "eval_idx": int(eval_idx),
            "J": float(j_total),
            "J_b": float(j_b),
            "J_obs": float(j_obs),
            "J_obs_by_product": dict(sorted(j_obs_by_product.items())),
            "n_obs_total": int(n_obs_counter[0]),
            "wall_s": float(wall_s),
            "ros3_unfinished_cells": int(unfin),
            "n_clipped": int(n_clipped),
        }
        return j_total, g_v, aux

    def _on_iteration(state: LBFGSState, aux: Any, accepted: bool) -> None:
        g_norm = float(np.linalg.norm(state.grad))
        g_rel = (g_norm / state.g0_norm) if state.g0_norm > 0.0 else 0.0
        aux_d = aux if isinstance(aux, dict) else {}
        n_obs_tot = int(aux_d.get("n_obs_total", 0))
        j_obs_val = float(aux_d.get("J_obs", state.cost - 0.5 * float(np.dot(state.v, state.v))))
        j_b_val = float(aux_d.get("J_b", 0.5 * float(np.dot(state.v, state.v))))

        rec: dict[str, Any] = {
            "iteration": int(state.iteration),
            "eval_idx": int(aux_d.get("eval_idx", state.n_evals - 1)),
            "accepted": bool(accepted),
            "step_size": float(state.step_history[-1]) if state.step_history else 0.0,
            "J": float(state.cost),
            "J_b": j_b_val,
            "J_obs": j_obs_val,
            "J_obs_by_product": dict(aux_d.get("J_obs_by_product", {})),
            "n_obs_total": n_obs_tot,
            "grad_norm": g_norm,
            "grad_norm_rel": g_rel,
            "n_evals": int(state.n_evals),
            "wall_s": float(aux_d.get("wall_s", 0.0)),
            "ros3_unfinished_cells": int(aux_d.get("ros3_unfinished_cells", 0)),
            "n_clipped": int(aux_d.get("n_clipped", 0)),
        }
        if config.normalize_j_obs_report and n_obs_tot > 0:
            rec["J_obs_per_obs"] = float(j_obs_val / float(n_obs_tot))

        # Write L-BFGS state BEFORE iter_XXXX.json so both exist atomically for resume
        state.save_npz(inv_dir / f"iter_{state.iteration:04d}_lbfgs.npz")
        _atomic_write_json(inv_dir / f"iter_{state.iteration:04d}.json", rec)
        iterations_log.append(rec)

        if verbose:
            norm_str = (
                f" | J_obs/N={rec['J_obs_per_obs']:.4f}"
                if "J_obs_per_obs" in rec
                else ""
            )
            print(
                f"[4D-Var iter {state.iteration:02d}] J={state.cost:.6e} "
                f"(Jb={j_b_val:.4e}, Jobs={j_obs_val:.6e}{norm_str}) | "
                f"||g||/||g0||={g_rel:.3e} | alpha={rec['step_size']:.3g} | "
                f"acc={accepted} | evals={state.n_evals} | eval_wall={rec['wall_s']:.2f}s",
                flush=True,
            )

    lbfgs_cfg = LBFGSConfig(
        max_iter=int(config.max_iter),
        gtol_rel=float(config.gtol_rel),
        ftol_rel=float(config.ftol_rel),
        memory=int(config.lbfgs_memory),
    )
    v0 = (
        np.zeros((background.size,), dtype=np.float64)
        if v_init is None
        else np.asarray(v_init, dtype=np.float64).ravel().copy()
    )

    opt_res = run_lbfgs(
        _eval_fn,
        v0,
        lbfgs_cfg,
        initial_state=restored_state,
        first_step_scale_fn=lambda p: background.max_first_step_scale(p, max_sigma_frac=0.5),
        on_iteration=_on_iteration,
    )

    v_post = opt_res.state.v.copy()
    u_prior = background.u_b.copy()
    u_post = background.v_to_u(v_post)
    s_prior, _ = layout.u_to_block_scales(u_prior)
    s_post, _ = layout.u_to_block_scales(u_post)

    # Save posterior_scale.npz (§5)
    post_scale_path = inv_dir / "posterior_scale.npz"
    tmp_scale = post_scale_path.with_name(f".{post_scale_path.name}.tmp.npz")
    np.savez(
        tmp_scale,
        group_names=np.asarray(layout.group_spec.group_names, dtype=str),
        block_labels=np.asarray(layout.block_labels, dtype=str),
        spatial=np.asarray(bool(layout.spatial), dtype=np.bool_),
        prior_scale=np.asarray(s_prior, dtype=np.float64),
        posterior_scale=np.asarray(s_post, dtype=np.float64),
        prior_u=np.asarray(u_prior, dtype=np.float64),
        posterior_u=np.asarray(u_post, dtype=np.float64),
        posterior_v=np.asarray(v_post.reshape(background.u_shape), dtype=np.float64),
    )
    tmp_scale.replace(post_scale_path)

    # Before/after observation statistics (§5):
    # Ensure obs_summary_prior.json exists, and run one final forward at the posterior.
    fwd_step_jit = jax.jit(hour_step_fn)

    prior_records: dict[str, dict[str, Any]] | None = None
    if prior_collector_from_eval0 is not None:
        obs_summary_prior = json.loads(prior_obs_summary_path.read_text(encoding="utf-8"))
        prior_records = prior_collector_from_eval0.to_compact_arrays()
    else:
        need_prior_fwd = (not prior_obs_summary_path.is_file()) or bool(config.plots)
        if need_prior_fwd:
            s_hours_prior, _ = layout.u_to_hour_scales(u_prior)
            prior_col = evaluate_forward_obs_diagnostics(
                hour_step_fn=hour_step_fn,
                state0=state0,
                s_hours=s_hours_prior,
                n_hours=int(n_hours),
                hour_static=hour_static,
                hour_obs_batches=hour_obs_batches,
                hour_obs_metas=hour_obs_metas,
                aero_table=aero_table,
                fwd_step_jit=fwd_step_jit,
            )
            obs_summary_prior = prior_col.write_summary(prior_obs_summary_path)
            prior_records = prior_col.to_compact_arrays()
        else:
            obs_summary_prior = json.loads(prior_obs_summary_path.read_text(encoding="utf-8"))

    s_hours_post, _ = layout.u_to_hour_scales(u_post)
    post_col = evaluate_forward_obs_diagnostics(
        hour_step_fn=hour_step_fn,
        state0=state0,
        s_hours=s_hours_post,
        n_hours=int(n_hours),
        hour_static=hour_static,
        hour_obs_batches=hour_obs_batches,
        hour_obs_metas=hour_obs_metas,
        aero_table=aero_table,
        fwd_step_jit=fwd_step_jit,
    )
    obs_summary_posterior = post_col.write_summary(posterior_obs_summary_path)
    posterior_records = post_col.to_compact_arrays()

    # Figures (§5)
    figure_paths: list[Path] = []
    if config.plots:
        figure_paths = generate_inversion_figures(
            inversion_dir=inv_dir,
            iterations=iterations_log,
            posterior_scale=s_post,
            group_names=layout.group_spec.group_names,
            block_labels=layout.block_labels,
            spatial=layout.spatial,
            grid_shape_2d=(layout.ny, layout.nx),
            prior_obs_records=prior_records,
            posterior_obs_records=posterior_records,
        )

    total_wall_s = time.perf_counter() - t_start
    mean_eval_wall_s = float(np.mean(eval_wall_times)) if eval_wall_times else 0.0

    summary: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "config": config.to_json_dict(),
        "provenance": dict(provenance) if provenance is not None else {},
        "stop_reason": opt_res.stop_reason,
        "converged": bool(opt_res.converged),
        "resumed_from_iteration": resumed_from_iter,
        "n_iterations": int(opt_res.state.iteration),
        "n_evaluations": int(opt_res.state.n_evals),
        "mean_eval_wall_s": mean_eval_wall_s,
        "eval_wall_times_s": [float(t) for t in eval_wall_times],
        "total_wall_s": float(total_wall_s),
        "iterations": iterations_log,
        "posterior_scale_file": str(post_scale_path),
        "obs_summary_prior_file": str(prior_obs_summary_path),
        "obs_summary_posterior_file": str(posterior_obs_summary_path),
        "figures": [str(p) for p in figure_paths],
    }
    _atomic_write_json(inv_dir / "inversion_summary.json", summary)

    if verbose:
        print(
            f"[4D-Var] Finished: stop_reason={opt_res.stop_reason!r}, "
            f"iters={opt_res.state.iteration}, evals={opt_res.state.n_evals}, "
            f"J_final={opt_res.state.cost:.6e}, mean_eval={mean_eval_wall_s:.2f}s, "
            f"total_wall={total_wall_s:.2f}s",
            flush=True,
        )

    return FourDVarResult(
        v=v_post,
        u=u_post,
        prior_scale=s_prior,
        posterior_scale=s_post,
        stop_reason=opt_res.stop_reason,
        converged=bool(opt_res.converged),
        n_iterations=int(opt_res.state.iteration),
        n_evaluations=int(opt_res.state.n_evals),
        iterations=iterations_log,
        eval_wall_times=eval_wall_times,
        mean_eval_wall_s=mean_eval_wall_s,
        total_wall_s=total_wall_s,
        summary=summary,
        obs_summary_prior=obs_summary_prior,
        obs_summary_posterior=obs_summary_posterior,
        figure_paths=figure_paths,
    )
