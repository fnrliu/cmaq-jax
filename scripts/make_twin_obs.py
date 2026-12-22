#!/usr/bin/env python3
"""Generate synthetic twin observation bundles using an EBI forward run with perturbed NOx.

Usage:
    python scripts/make_twin_obs.py configs/4dvar_12se1_twin.yaml

Runs CMAQ-JAX forward with ``chem_solver='ebi'`` (configurable via ``twin.chem_solver``)
and known smooth spatial perturbations for each control group (e.g. ``NOX_LOW`` below
4 km and ``NOX_LIGHTNING`` at/above 4 km), samples the model output through the exact
preprocessed observation operators (real TROPOMI NO2 locations and any diagnostic
products in ``twin.source_obs_bundle_dir``), adds Gaussian noise at each observation's
stored ``sigma``, and writes a compatible twin observation bundle plus ``twin_truth.npz``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
import importlib.util
import json
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.aero_data import check_aero_icbc
from cmaq_jax.aq_data import build_aq_data_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import (
    build_yaml_cli_parser,
    format_cmaq_jax_banner,
    load_config_file,
    load_config_namespace,
)
from cmaq_jax.driver_3d import (
    Grid3D,
    _atomic_write_json,
    _normalize_state3d,
    cast_state3d_for_precision,
)
from cmaq_jax.hardware import format_auto_chunk_summary, resolve_auto_chunk_profile
from cmaq_jax.inversion.controls import (
    accumulate_group_emission_magnitude,
    active_mask_from_emission_magnitude,
    resolve_species_groups,
    scale_met_emissions_by_groups,
)
from cmaq_jax.inversion.fourdvar import (
    InversionConfig,
    make_hour_step_core,
    make_met_pair_loader,
    strip_disabled_met,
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
)
from cmaq_jax.isorropia import isorropia_compat_from_config
from cmaq_jax.mechanisms import (
    DEFAULT_MECHANISM,
    get_mechanism_spec,
    normalize_mechanism_name,
)
from cmaq_jax.obs.batch import (
    ObsBundleLoader,
    load_obs_hour_npz,
    save_obs_hour_npz,
)
from cmaq_jax.obs.operators import apply_operator
from cmaq_jax.phot_data import load_csqy_data, load_optics_data
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.stage import AbfluxState

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_run_script_module():
    path = _REPO_ROOT / "scripts" / "run_12se1_gpu.py"
    spec = importlib.util.spec_from_file_location("_cmaq_run_12se1_gpu_twin", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gaussian_smooth_2d(field: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Separable 2D Gaussian blur with edge-padding (pure NumPy, no SciPy)."""
    sig = float(sigma_cells)
    arr = np.asarray(field, dtype=np.float64)
    if sig <= 0.0:
        return arr.copy()
    radius = max(1, int(np.ceil(3.0 * sig)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sig) ** 2)
    k /= np.sum(k)

    # Smooth along axis 1 (x)
    pad_x = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.zeros_like(arr)
    for j in range(arr.shape[0]):
        tmp[j] = np.convolve(pad_x[j], k, mode="valid")

    # Smooth along axis 0 (y)
    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(arr)
    for i in range(arr.shape[1]):
        out[:, i] = np.convolve(pad_y[:, i], k, mode="valid")
    return out


def build_smooth_truth_field(
    ny: int,
    nx: int,
    *,
    pattern: str = "east_west",
    scale_a: float = 1.5,
    scale_b: float = 0.7,
    smooth_sigma_cells: float = 3.0,
) -> np.ndarray:
    """Build a smooth positive 2D truth scale field of shape ``(ny, nx)``."""
    pat = str(pattern).strip().lower()
    sa = float(scale_a)
    sb = float(scale_b)
    if sa <= 0.0 or sb <= 0.0:
        raise ValueError(f"Truth scale_a ({sa}) and scale_b ({sb}) must be > 0.")

    if pat == "east_west":
        raw = np.where(np.arange(nx)[None, :] < nx // 2, sa, sb).astype(np.float64)
        raw = np.broadcast_to(raw, (ny, nx)).copy()
    elif pat == "north_south":
        raw = np.where(np.arange(ny)[:, None] < ny // 2, sa, sb).astype(np.float64)
        raw = np.broadcast_to(raw, (ny, nx)).copy()
    elif pat == "uniform":
        raw = np.full((ny, nx), sa, dtype=np.float64)
    elif pat == "checker":
        yy = (np.arange(ny)[:, None] < ny // 2)
        xx = (np.arange(nx)[None, :] < nx // 2)
        raw = np.where(yy ^ xx, sa, sb).astype(np.float64)
    else:
        raise ValueError(
            f"Unsupported truth pattern {pattern!r}; expected east_west, north_south, uniform, or checker."
        )
    return _gaussian_smooth_2d(raw, smooth_sigma_cells)


@dataclass(frozen=True)
class TwinConfig:
    """Validated YAML ``twin:`` block for :mod:`scripts/make_twin_obs`."""

    source_obs_bundle_dir: Path
    output_obs_bundle_dir: Path
    seed: int = 2026
    add_noise: bool = True
    chem_solver: str = "ebi"
    truth_fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    truth_scale_file: Path | None = None

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        default_output_dir: Path | None = None,
    ) -> TwinConfig:
        if not isinstance(raw, Mapping):
            raise ValueError(f"Config block 'twin' must be a mapping, got {type(raw).__name__}.")
        valid_keys = {
            "source_obs_bundle_dir",
            "output_obs_bundle_dir",
            "seed",
            "add_noise",
            "chem_solver",
            "truth_fields",
            "truth_scale_file",
        }
        norm: dict[str, Any] = {}
        unknown: list[str] = []
        for rk, rv in raw.items():
            k = str(rk).strip().replace("-", "_")
            if k not in valid_keys:
                unknown.append(k)
                continue
            norm[k] = rv
        if unknown:
            raise ValueError(
                f"Unknown key(s) in 'twin' config block: {sorted(unknown)}. Valid keys: {sorted(valid_keys)}."
            )
        if not norm.get("source_obs_bundle_dir"):
            raise ValueError("Config block 'twin' requires 'source_obs_bundle_dir'.")
        out_raw = norm.get("output_obs_bundle_dir", default_output_dir)
        if not out_raw:
            raise ValueError(
                "Config block 'twin' requires 'output_obs_bundle_dir' (or observations.obs_bundle_dir)."
            )
        solver = str(norm.get("chem_solver", "ebi")).strip().lower()
        if solver not in ("ebi", "ros3"):
            raise ValueError(f"twin.chem_solver must be 'ebi' or 'ros3', got {solver!r}.")
        add_noise = norm.get("add_noise", True)
        if not isinstance(add_noise, bool):
            raise ValueError(f"twin.add_noise must be a boolean, got {add_noise!r}.")
        seed = norm.get("seed", 2026)
        if isinstance(seed, bool):
            raise ValueError(f"twin.seed must be an integer, got boolean {seed!r}.")
        tf_raw = norm.get("truth_fields", {}) or {}
        if not isinstance(tf_raw, Mapping):
            raise ValueError(f"twin.truth_fields must be a mapping, got {type(tf_raw).__name__}.")
        truth_fields = {str(k).strip(): dict(v) for k, v in tf_raw.items()}
        tsf = (
            Path(str(norm["truth_scale_file"])).expanduser()
            if norm.get("truth_scale_file") is not None
            else None
        )
        return cls(
            source_obs_bundle_dir=Path(str(norm["source_obs_bundle_dir"])).expanduser(),
            output_obs_bundle_dir=Path(str(out_raw)).expanduser(),
            seed=int(seed),
            add_noise=add_noise,
            chem_solver=solver,
            truth_fields=truth_fields,
            truth_scale_file=tsf,
        )


def _parse_twin_config(argv: Sequence[str] | str | Path | None = None):
    if isinstance(argv, (str, Path)):
        argv_list: Sequence[str] | None = [str(argv)]
    else:
        argv_list = argv

    cli_parser = build_yaml_cli_parser(
        description="CMAQ-JAX synthetic twin observation generator (YAML config driven).",
        section="twin",
        template_hint="configs/4dvar_12se1_twin.yaml",
    )
    cli_args = cli_parser.parse_args(argv_list)
    if cli_args.config_pos is not None and cli_args.config_opt is not None:
        cli_parser.error("Specify the config file either positionally or via --config, not both.")
    cfg_path = cli_args.config_opt if cli_args.config_opt is not None else cli_args.config_pos
    if cfg_path is None:
        cli_parser.error("A YAML/JSON configuration file is required.")

    raw = load_config_file(cfg_path)
    if "inversion" not in raw or not isinstance(raw["inversion"], dict):
        raise ValueError(f"Config file {cfg_path} requires top-level 'inversion:' mapping.")
    if "twin" not in raw or not isinstance(raw["twin"], dict):
        raise ValueError(f"Config file {cfg_path} requires top-level 'twin:' mapping.")
    inv_cfg = InversionConfig.from_mapping(raw["inversion"])

    run_mod = _load_run_script_module()
    run_args = load_config_namespace(
        cfg_path,
        run_mod.build_arg_parser(),
        section="run",
        required_fields=("bundle_dir",),
    )
    obs_cfg = getattr(run_args, "observations", None)
    default_out = obs_cfg.obs_bundle_dir if obs_cfg is not None else None
    twin_cfg = TwinConfig.from_mapping(raw["twin"], default_output_dir=default_out)
    return Path(cfg_path), run_args, inv_cfg, twin_cfg, run_mod


def _build_truth_scale_array(
    *,
    ny: int,
    nx: int,
    group_names: Sequence[str],
    twin_cfg: TwinConfig,
    active_mask: np.ndarray | None,
) -> np.ndarray:
    """Construct ``(ny, nx, n_groups)`` truth scale array from config or file."""
    n_g = len(group_names)
    if twin_cfg.truth_scale_file is not None:
        with np.load(twin_cfg.truth_scale_file) as d:
            key = "s_true" if "s_true" in d else d.files[0]
            arr = np.asarray(d[key], dtype=np.float64)
        if arr.shape != (ny, nx, n_g):
            raise ValueError(
                f"truth_scale_file {twin_cfg.truth_scale_file} shape {arr.shape} != {(ny, nx, n_g)}."
            )
        s_true = arr.copy()
    else:
        s_true = np.ones((ny, nx, n_g), dtype=np.float64)
        default_patterns = ("east_west", "north_south", "checker")
        for g_idx, g_name in enumerate(group_names):
            spec = twin_cfg.truth_fields.get(g_name, {})
            pattern = spec.get("pattern", default_patterns[g_idx % len(default_patterns)])
            scale_a = float(spec.get("scale_a", 1.5 if g_idx == 0 else 1.4))
            scale_b = float(spec.get("scale_b", 0.7 if g_idx == 0 else 0.6))
            smooth_sig = float(spec.get("smooth_sigma_cells", 3.0))
            s_true[:, :, g_idx] = build_smooth_truth_field(
                ny,
                nx,
                pattern=pattern,
                scale_a=scale_a,
                scale_b=scale_b,
                smooth_sigma_cells=smooth_sig,
            )

    if active_mask is not None:
        s_true = np.where(active_mask, s_true, 1.0)
    return s_true


def main(argv: Sequence[str] | str | Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_path, args, inv_cfg, twin_cfg, run_mod = _parse_twin_config(argv)

    jax.config.update("jax_enable_x64", True)
    if args.precision == "mixed":
        jax.config.update("jax_default_matmul_precision", "highest")
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(args.cache_dir))

    src_obs_dir = Path(twin_cfg.source_obs_bundle_dir).resolve()
    out_obs_dir = Path(twin_cfg.output_obs_bundle_dir).resolve()
    if src_obs_dir == out_obs_dir:
        raise ValueError(
            f"twin.output_obs_bundle_dir ({out_obs_dir}) must differ from "
            f"twin.source_obs_bundle_dir ({src_obs_dir}) to avoid overwriting real observations."
        )

    bundle_mech = load_bundle_mech_name(args.bundle_dir)
    resolved_mech_name = args.mech or bundle_mech or DEFAULT_MECHANISM
    mech_spec = get_mechanism_spec(resolved_mech_name)
    if twin_cfg.chem_solver == "ebi" and mech_spec.name != "cb6r5_ae7_aq":
        raise ValueError(
            f"twin.chem_solver='ebi' is only implemented for 'cb6r5_ae7_aq', got {mech_spec.name!r}."
        )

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
    grid_meta = load_grid_metadata(args.bundle_dir)
    bundle_fp = run_mod._fingerprint_bundle(args.bundle_dir)
    expected_grid = [int(v) for v in loader.init_state.conc.shape[:3]]
    n_avail = len(loader)

    resolved_resume_path = (
        run_mod._resolve_resume_path(args.resume_from) if args.resume_from is not None else None
    )
    if args.start_hour is None:
        args.start_hour = 0
    start_ts = resolve_bundle_hour_timestamp(grid_meta, int(args.start_hour))
    is_new_start = False
    if resolved_resume_path is not None:
        if resolved_resume_path.suffix.lower() in (".nc", ".ncf"):
            state0, _ = load_cmaq_cgrid_state(
                resolved_resume_path,
                model.mech.species,
                aero_table=None if args.disable_aero else aero_table,
                nr_names=None if args.disable_aero else aero_map.nr_names,
                spatial_shape=(expected_grid[0], expected_grid[1], expected_grid[2]),
                t_idx=args.resume_tstep,
                target_ts=start_ts,
                media_conc_path=args.media_conc,
            )
            if state0.abflux_state is None and loader.init_state.abflux_state is not None:
                state0 = dataclasses.replace(state0, abflux_state=loader.init_state.abflux_state)
        else:
            state0, _ = load_init_state_bundle(resolved_resume_path)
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
    else:
        state0 = loader.init_state
        init_meta = load_init_state_metadata(args.bundle_dir / "init_state.npz")
        is_new_start = bool(init_meta.get("new_start", True))

    if args.disable_aero:
        state0 = dataclasses.replace(state0, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None)
    elif state0.aero is not None and is_new_start and args.aero_icbc_check:
        state0 = dataclasses.replace(
            state0,
            aero=check_aero_icbc(state0.aero, aero_table, lm2wet=False, use_m2=True, is_bc=False),
        )

    n_hours = min(int(args.hours), n_avail - int(args.start_hour))
    if n_hours <= 0:
        raise ValueError(f"Requested hours={args.hours} at start_hour={args.start_hour} leaves 0 hours.")

    nz, ny, nx, _ = state0.conc.shape
    obs_cfg = getattr(args, "observations", None)
    obs_loader = ObsBundleLoader(
        src_obs_dir,
        model_bundle_dir=args.bundle_dir,
        products=obs_cfg.resolved_product_names() if obs_cfg is not None else None,
        product_weights=obs_cfg.product_weight_map() if obs_cfg is not None else None,
        product_evaluate_only=obs_cfg.product_evaluate_only_map() if obs_cfg is not None else None,
        expected_grid_shape=(nz, ny, nx),
    )
    return_aod_550: bool | None = (
        True
        if ((obs_cfg is not None and bool(getattr(obs_cfg, "return_aod_550", False))) or obs_loader.requires_aod_550)
        else None
    )

    chunk_profile = resolve_auto_chunk_profile(
        nz=nz,
        ny=ny,
        nx=nx,
        mode="forward",
        precision=args.precision,
        chem_chunk_size=args.chem_chunk_size,
        aero_chunk_z=args.aero_chunk_z,
        phot_chunk_y=args.phot_chunk_y,
        cld_chunk_y=args.cld_chunk_y,
        checkpoint_chunks=args.checkpoint_chunks,
        checkpoint_operators=args.checkpoint_operators,
        vram_headroom_gb=args.vram_headroom_gb,
        max_vram_gb=args.max_vram_gb,
    )
    aero_enabled = (not args.disable_aero) and (state0.aero is not None)
    grav_setl_enabled = aero_enabled and (not args.disable_grav_setl)
    met_peek = loader.load_hour(int(args.start_hour))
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
        sfc_hono_enabled = (
            hono_idx is not None
            and hno3_idx is not None
            and grid.purb is not None
            and (met_peek.lai is not None or met_peek.stage_aero_met is not None)
        )
    else:
        sfc_hono_enabled = bool(args.enable_sfc_hono)

    if (not abflux_enabled) and state0.abflux_state is not None:
        state0 = dataclasses.replace(state0, abflux_state=None)
    if cldproc_enabled:
        state0 = _normalize_state3d(state0, init_wdep=True)
    state0 = cast_state3d_for_precision(state0, args.precision)
    loader.release_init_state()

    iso_compat = isorropia_compat_from_config(
        isorropia_reverse_bugfix=args.isorropia_reverse_bugfix,
        isorropia_sulfate_poor=args.isorropia_sulfate_poor,
    )
    ros3_cfg = ROS3Config(
        rtol=args.rtol,
        atol=args.atol,
        dt_min=args.ros3_dt_min,
        max_steps=args.ros3_max_steps,
    )

    strip_fn = partial(
        strip_disabled_met,
        cldproc_enabled=cldproc_enabled,
        phot_cloud_optics_enabled=phot_cloud_optics_enabled,
        online_aero_depv_enabled=online_aero_depv_enabled,
        sfc_hono_enabled=sfc_hono_enabled,
        abflux_enabled=abflux_enabled,
        pvo3_enabled=pvo3_enabled,
        force_abflux_fert_h0=False,
        start_hour=int(args.start_hour),
    )
    hour_step_core = make_hour_step_core(
        model=model,
        grid=grid,
        steps_per_hour=int(args.steps_per_hour),
        dt_sec=float(args.dt_sec),
        ros3_cfg=ros3_cfg,
        chem_solver=twin_cfg.chem_solver,
        chem_chunk=chunk_profile.chem_chunk_size,
        aero_chunk=chunk_profile.aero_chunk_z,
        phot_chunk=chunk_profile.phot_chunk_y,
        cld_chunk=chunk_profile.cld_chunk_y,
        ckpt_chunks=chunk_profile.checkpoint_chunks,
        ckpt_ops=chunk_profile.checkpoint_operators,
        vdiff_max_substeps=int(args.vdiff_max_substeps),
        vdiff_n_substeps=args.vdiff_n_substeps,
        hadv_max_substeps=int(args.hadv_max_substeps),
        hadv_cfl=float(args.hadv_cfl),
        hadv_n_substeps=args.hadv_n_substeps,
        hdiff_max_substeps=int(args.hdiff_max_substeps),
        hdiff_n_substeps=args.hdiff_n_substeps,
        aero_map=aero_map,
        aero_enabled=aero_enabled,
        volinorg_n_substeps=args.volinorg_n_substeps,
        aero_icbc_check=bool(args.aero_icbc_check),
        bc_aero_m2wet=bool(args.bc_aero_m2wet),
        bc_aero_m2use=bool(args.bc_aero_m2use),
        iso_compat=iso_compat,
        volinorg_stop_grad_coarse_rev=False,
        grav_setl_enabled=grav_setl_enabled,
        grav_setl_max_substeps=int(args.grav_setl_max_substeps),
        grav_setl_n_substeps=args.grav_setl_n_substeps,
        pvo3_enabled=pvo3_enabled,
        sfc_hono_enabled=sfc_hono_enabled,
        hono_idx=hono_idx,
        hno3_idx=hno3_idx,
        phot_table=phot_table,
        optics_table=optics_table,
        o3_idx=o3_idx,
        no2_idx=no2_idx,
        phot_cloud_optics_enabled=phot_cloud_optics_enabled,
        phot_use_acm_cloud=phot_use_acm_cloud,
        phot_aero_optics_enabled=phot_aero_optics_enabled,
        aq_table=aq_table,
        cldproc_enabled=cldproc_enabled,
        cld_res_batch_size=args.cld_res_batch_size,
        cld_conv_batch_size=args.cld_conv_batch_size,
        aqchem_max_substeps=int(args.aqchem_max_substeps),
        aqchem_smooth_ph=False,
        precision=str(args.precision),
        track_ros3_clamped_mass=(twin_cfg.chem_solver == "ros3"),
        return_sanity_diagnostics=False,
        return_aod_550=return_aod_550,
        strip_met_fn=strip_fn,
    )

    group_spec = resolve_species_groups(
        inv_cfg.controls_for_resolver(),
        gas_species_index=model.mech.species_index,
        nr_species_index=aero_map.nr_index,
        aero_species=aero_table.species,
        aero_enabled=aero_enabled,
    )

    active_mask: np.ndarray | None = None
    if inv_cfg.zero_emission_cells == "fix":
        emis_mag = np.zeros((ny, nx, group_spec.n_groups), dtype=np.float64)
        for o in range(n_hours):
            m_h = loader.load_hour(int(args.start_hour) + o)
            emis_mag += accumulate_group_emission_magnitude(
                m_h, group_spec, emis_layer_mode=inv_cfg.emis_layer_mode
            )
        active_mask = active_mask_from_emission_magnitude(
            emis_mag, rel_threshold=inv_cfg.zero_emission_rel_threshold
        )

    s_true = _build_truth_scale_array(
        ny=ny,
        nx=nx,
        group_names=group_spec.group_names,
        twin_cfg=twin_cfg,
        active_mask=active_mask,
    )
    s_true_jnp = jnp.asarray(s_true, dtype=jnp.float64)
    met_pair_loader = make_met_pair_loader(
        loader, start_hour=int(args.start_hour), n_avail=n_avail, strip_met_fn=strip_fn
    )

    @jax.jit
    def _step_truth(st, ms, me):
        ms_s = scale_met_emissions_by_groups(
            ms,
            s_true_jnp,
            group_spec,
            scale_aero_moments=inv_cfg.scale_aero_moments,
            emis_layer_mode=inv_cfg.emis_layer_mode,
        )
        me_s = scale_met_emissions_by_groups(
            me,
            s_true_jnp,
            group_spec,
            scale_aero_moments=inv_cfg.scale_aero_moments,
            emis_layer_mode=inv_cfg.emis_layer_mode,
        )
        return hour_step_core(st, ms_s, me_s)

    print(
        format_cmaq_jax_banner(f"Twin Observation Generator (solver={twin_cfg.chem_solver})"),
        flush=True,
    )
    print(f"Config        : {cfg_path}", flush=True)
    print(f"Source obs    : {src_obs_dir}", flush=True)
    print(f"Output obs    : {out_obs_dir}", flush=True)
    print(f"Window        : hours {args.start_hour}..{args.start_hour + n_hours - 1} ({n_hours}h)", flush=True)
    print(f"Hardware      : {format_auto_chunk_summary(chunk_profile)}", flush=True)
    print(f"Groups        : {list(group_spec.group_names)} | seed={twin_cfg.seed} | noise={twin_cfg.add_noise}", flush=True)

    # Copy base metadata & non-window hours so output_obs_bundle_dir is a complete valid obs_bundle
    out_obs_dir.mkdir(parents=True, exist_ok=True)
    src_meta = json.loads((src_obs_dir / "resolved_config.json").read_text(encoding="utf-8"))
    all_src_products = [str(p["product"]) for p in src_meta.get("products", [])]
    obs_n_hours = int(src_meta.get("n_hours", n_avail))
    sim_hours = set(range(int(args.start_hour), int(args.start_hour) + n_hours))

    for prod in all_src_products:
        (out_obs_dir / prod).mkdir(parents=True, exist_ok=True)
        for h in range(obs_n_hours):
            if h not in sim_hours or prod not in obs_loader.products:
                src_f = src_obs_dir / prod / f"hour_{h:04d}.npz"
                if src_f.is_file():
                    shutil.copy2(src_f, out_obs_dir / prod / f"hour_{h:04d}.npz")

    # Stream truth forward and sample each product's operator + Gaussian noise at stored sigma
    rng = np.random.default_rng(int(twin_cfg.seed))
    state = state0
    sampled_counts: dict[str, int] = {p: 0 for p in obs_loader.products}
    hour_wall: list[float] = []

    for offset in range(n_hours):
        h = int(args.start_hour) + offset
        t_h0 = time.perf_counter()
        ms, me = met_pair_loader(offset)
        hr_out = _step_truth(state, ms, me)
        jax.block_until_ready(hr_out.state_end.conc)
        dt_h = time.perf_counter() - t_h0
        hour_wall.append(dt_h)
        state = hr_out.state_end

        for prod in obs_loader.products:
            src_f = src_obs_dir / prod / f"hour_{h:04d}.npz"
            batch, meta = load_obs_hour_npz(src_f, as_jax=True)
            h_true = np.asarray(
                jax.device_get(
                    apply_operator(hr_out, batch, aero_table=aero_table if aero_enabled else None)
                ),
                dtype=np.float64,
            )
            mask_np = np.asarray(jax.device_get(batch.mask), dtype=np.bool_)
            sigma_np = np.asarray(jax.device_get(batch.sigma), dtype=np.float64)
            n_valid = int(np.sum(mask_np))
            sampled_counts[prod] += n_valid

            noise = rng.normal(0.0, sigma_np) if twin_cfg.add_noise else np.zeros_like(h_true)
            y_syn = np.where(mask_np, h_true + noise, 0.0)
            batch_syn = dataclasses.replace(batch, y=jnp.asarray(y_syn, dtype=jnp.float64))
            save_obs_hour_npz(out_obs_dir / prod / f"hour_{h:04d}.npz", batch_syn, meta)

        print(f"[Twin Hour {h:04d}] wall={dt_h:6.2f}s", flush=True)

    # Write compatible resolved_config.json, MANIFEST.txt, twin_truth.npz, and twin_summary.json
    out_meta = dict(src_meta)
    out_meta["twin_generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    out_meta["twin_source_obs_bundle_dir"] = str(src_obs_dir)
    out_meta["twin_chem_solver"] = twin_cfg.chem_solver
    out_meta["twin_seed"] = int(twin_cfg.seed)
    out_meta["twin_add_noise"] = bool(twin_cfg.add_noise)
    out_meta["twin_hours"] = [int(args.start_hour), int(args.start_hour) + n_hours]
    _atomic_write_json(out_obs_dir / "resolved_config.json", out_meta)

    src_manifest = src_obs_dir / "MANIFEST.txt"
    manifest_header = (
        f"# SYNTHETIC TWIN OBS BUNDLE (solver={twin_cfg.chem_solver}, "
        f"seed={twin_cfg.seed}, noise={twin_cfg.add_noise}, "
        f"hours={args.start_hour}..{args.start_hour + n_hours - 1})\n"
    )
    if src_manifest.is_file():
        (out_obs_dir / "MANIFEST.txt").write_text(
            manifest_header + src_manifest.read_text(encoding="utf-8"), encoding="utf-8"
        )
    else:
        (out_obs_dir / "MANIFEST.txt").write_text(manifest_header, encoding="utf-8")

    np.savez(
        out_obs_dir / "twin_truth.npz",
        s_true=s_true,
        group_names=np.asarray(group_spec.group_names, dtype=str),
        z_min_m=np.asarray(
            [np.nan if z is None else float(z) for z in group_spec.group_z_min_m], dtype=np.float64
        ),
        z_max_m=np.asarray(
            [np.nan if z is None else float(z) for z in group_spec.group_z_max_m], dtype=np.float64
        ),
        active_mask=(
            active_mask.astype(np.bool_)
            if active_mask is not None
            else np.ones((ny, nx, group_spec.n_groups), dtype=np.bool_)
        ),
        seed=np.asarray(int(twin_cfg.seed), dtype=np.int64),
        add_noise=np.asarray(bool(twin_cfg.add_noise), dtype=np.bool_),
        chem_solver=np.asarray(twin_cfg.chem_solver),
        start_hour=np.asarray(int(args.start_hour), dtype=np.int64),
        n_hours=np.asarray(int(n_hours), dtype=np.int64),
    )

    total_wall = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "config_file": str(cfg_path),
        "bundle_dir": str(args.bundle_dir),
        "bundle_fingerprint": bundle_fp,
        "source_obs_bundle_dir": str(src_obs_dir),
        "output_obs_bundle_dir": str(out_obs_dir),
        "chem_solver": twin_cfg.chem_solver,
        "seed": int(twin_cfg.seed),
        "add_noise": bool(twin_cfg.add_noise),
        "start_hour": int(args.start_hour),
        "n_hours": int(n_hours),
        "groups": {
            gn: {
                "species": list(sp),
                "z_min_m": zlo,
                "z_max_m": zhi,
                "s_true_min": float(np.min(s_true[:, :, gi])),
                "s_true_max": float(np.max(s_true[:, :, gi])),
                "s_true_mean": float(np.mean(s_true[:, :, gi])),
                "n_active_cells": int(np.sum(active_mask[:, :, gi])) if active_mask is not None else ny * nx,
            }
            for gi, (gn, sp, zlo, zhi) in enumerate(
                zip(
                    group_spec.group_names,
                    group_spec.group_species,
                    group_spec.group_z_min_m,
                    group_spec.group_z_max_m,
                )
            )
        },
        "sampled_obs_counts": sampled_counts,
        "hour_wall_s": hour_wall,
        "total_wall_s": total_wall,
    }
    _atomic_write_json(out_obs_dir / "twin_summary.json", summary)
    print(
        f"Twin obs bundle written to {out_obs_dir} in {total_wall:.2f}s | counts={sampled_counts}",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    main()
