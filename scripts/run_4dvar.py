#!/usr/bin/env python3
"""YAML-driven 4D-Var emission inversion runner for CMAQ-JAX (§0.3, §6, §8).

Usage:
    python scripts/run_4dvar.py CONFIG.yaml

No per-option CLI flags are accepted: all settings live in the YAML/JSON file
under ``run:``, ``observations:``, and ``inversion:`` blocks.
"""

from __future__ import annotations

import dataclasses
from functools import partial
import hashlib
import importlib.util
from pathlib import Path
import subprocess
from typing import Any, Sequence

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
    State3D,
    _normalize_state3d,
    cast_state3d_for_precision,
)
from cmaq_jax.hardware import format_auto_chunk_summary, resolve_auto_chunk_profile
from cmaq_jax.inversion.background import build_background_transform
from cmaq_jax.inversion.controls import (
    ControlLayout,
    accumulate_group_emission_magnitude,
    active_mask_from_emission_magnitude,
    build_time_block_matrix,
    resolve_species_groups,
)
from cmaq_jax.inversion.fourdvar import (
    FourDVarResult,
    InversionConfig,
    make_group_control_hour_step,
    make_hour_step_core,
    make_met_pair_loader,
    run_4dvar,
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
from cmaq_jax.obs.batch import ObsBundleLoader
from cmaq_jax.phot_data import load_csqy_data, load_optics_data
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.stage import AbfluxState

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_run_script_module():
    """Load ``scripts/run_12se1_gpu.py`` to reuse its exact ``run:`` schema parser."""
    path = _REPO_ROOT / "scripts" / "run_12se1_gpu.py"
    spec = importlib.util.spec_from_file_location("_cmaq_run_12se1_gpu", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_git_provenance(repo_root: Path = _REPO_ROOT) -> tuple[str | None, bool | None]:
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


def _obs_manifest_sha256(obs_bundle_dir: Path) -> str | None:
    manifest = obs_bundle_dir / "MANIFEST.txt"
    if not manifest.is_file():
        return None
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def _parse_4dvar_config(argv: Sequence[str] | str | Path | None = None):
    """Parse strict YAML-only CLI for ``run_4dvar.py`` into ``(cfg_path, run_args, inv_cfg)``."""
    if isinstance(argv, (str, Path)):
        argv_list: Sequence[str] | None = [str(argv)]
    else:
        argv_list = argv

    cli_parser = build_yaml_cli_parser(
        description="CMAQ-JAX 4D-Var emission inversion runner (YAML config driven).",
        section="inversion",
        template_hint="configs/4dvar_12se1_tropomi.yaml",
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
    if "inversion" not in raw or not isinstance(raw["inversion"], dict):
        raise ValueError(f"Config file {cfg_path} is missing required top-level 'inversion:' mapping.")
    inv_cfg = InversionConfig.from_mapping(raw["inversion"])

    run_mod = _load_run_script_module()
    run_args = load_config_namespace(
        cfg_path,
        run_mod.build_arg_parser(),
        section="run",
        required_fields=("bundle_dir",),
    )
    if run_args.output_dir is None:
        run_args.output_dir = inv_cfg.inversion_dir
    run_args.mode = "adjoint"
    return Path(cfg_path), run_args, inv_cfg, run_mod


def main(argv: Sequence[str] | str | Path | None = None) -> FourDVarResult:
    cfg_path, args, inv_cfg, run_mod = _parse_4dvar_config(argv)

    jax.config.update("jax_enable_x64", True)
    if args.precision == "mixed":
        jax.config.update("jax_default_matmul_precision", "highest")
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(args.cache_dir))

    # Enforce ROS3 (§0.5: EBI is forward-only and rejected in sensitivity/inversion modes)
    if args.chem_solver != "ros3":
        raise ValueError(
            f"4D-Var inversion requires chem_solver='ros3' (EBI is forward-only); got {args.chem_solver!r}."
        )

    obs_cfg = getattr(args, "observations", None)
    if obs_cfg is None or not bool(getattr(obs_cfg, "enabled", True)):
        raise ValueError(
            f"4D-Var config {cfg_path} requires an enabled 'observations:' block with 'obs_bundle_dir'."
        )

    inv_dir = Path(inv_cfg.inversion_dir)
    inv_dir.mkdir(parents=True, exist_ok=True)

    # Model, mechanism, and lookup tables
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

    # Resolve start_hour and initial state
    resolved_resume_path = (
        run_mod._resolve_resume_path(args.resume_from) if args.resume_from is not None else None
    )
    if args.start_hour is None:
        inferred_sh = None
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
                    inferred_sh = run_mod._infer_start_hour_from_timestamp(grid_meta, cgrid_ts0, n_avail)
            else:
                _rm = load_init_state_metadata(resolved_resume_path)
                same_b = (
                    "bundle_fingerprint" not in _rm
                    or str(_rm["bundle_fingerprint"]) == bundle_fp
                )
                if same_b and "restart_hour" in _rm:
                    inferred_sh = int(_rm["restart_hour"])
                elif "restart_timestamp" in _rm:
                    inferred_sh = run_mod._infer_start_hour_from_timestamp(
                        grid_meta, _rm["restart_timestamp"], n_avail
                    )
        args.start_hour = 0 if inferred_sh is None else int(inferred_sh)

    start_ts = resolve_bundle_hour_timestamp(grid_meta, args.start_hour)
    force_abflux_fert_h0 = False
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

    if args.start_hour < 0 or args.start_hour >= n_avail:
        raise ValueError(f"start_hour={args.start_hour} out of range [0, {n_avail - 1}].")
    n_hours = min(int(args.hours), n_avail - int(args.start_hour))
    if n_hours <= 0:
        raise ValueError(f"Requested hours={args.hours} leaves 0 runnable hours.")

    ros3_cfg = ROS3Config(
        rtol=args.rtol,
        atol=args.atol,
        dt_min=args.ros3_dt_min,
        max_steps=args.ros3_max_steps,
    )
    nz, ny, nx, _ = state0.conc.shape
    chunk_profile = resolve_auto_chunk_profile(
        nz=nz,
        ny=ny,
        nx=nx,
        mode="adjoint",
        precision=args.precision,
        chem_chunk_size=args.chem_chunk_size,
        aero_chunk_z=args.aero_chunk_z,
        phot_chunk_y=args.phot_chunk_y,
        cld_chunk_y=args.cld_chunk_y,
        checkpoint_chunks=args.checkpoint_chunks,
        checkpoint_operators=args.checkpoint_operators,
        vram_headroom_gb=args.vram_headroom_gb,
        max_vram_gb=args.max_vram_gb,
        n_steps=args.steps_per_hour,
        checkpoint_segments=args.checkpoint_segments,
        offload_steps=bool(args.offload_steps),
    )

    aero_enabled = (not args.disable_aero) and (state0.aero is not None)
    grav_setl_enabled = aero_enabled and (not args.disable_grav_setl)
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

    aqchem_smooth_ph = True if args.aqchem_smooth_ph in ("auto", "true") else False
    volinorg_stop_grad_coarse_rev = (
        True if args.volinorg_stop_grad_coarse_rev in ("auto", "true") else False
    )
    iso_compat = isorropia_compat_from_config(
        isorropia_reverse_bugfix=args.isorropia_reverse_bugfix,
        isorropia_sulfate_poor=args.isorropia_sulfate_poor,
    )
    track_ros3_clamped_mass = (
        False
        if (isinstance(args.track_ros3_clamped_mass, str) and args.track_ros3_clamped_mass == "auto")
        else bool(args.track_ros3_clamped_mass)
    )

    obs_loader = ObsBundleLoader(
        obs_cfg.obs_bundle_dir,
        model_bundle_dir=args.bundle_dir,
        products=obs_cfg.resolved_product_names(),
        product_weights=obs_cfg.product_weight_map(),
        product_evaluate_only=obs_cfg.product_evaluate_only_map(),
        expected_grid_shape=(nz, ny, nx),
    )
    obs_return_aod_550: bool | None = (
        True if (bool(getattr(obs_cfg, "return_aod_550", False)) or obs_loader.requires_aod_550) else None
    )

    strip_fn = partial(
        strip_disabled_met,
        cldproc_enabled=cldproc_enabled,
        phot_cloud_optics_enabled=phot_cloud_optics_enabled,
        online_aero_depv_enabled=online_aero_depv_enabled,
        sfc_hono_enabled=sfc_hono_enabled,
        abflux_enabled=abflux_enabled,
        pvo3_enabled=pvo3_enabled,
        force_abflux_fert_h0=force_abflux_fert_h0,
        start_hour=int(args.start_hour),
    )
    if bool(args.offload_steps) and args.checkpoint_segments is not None:
        raise ValueError(
            "Cannot combine offload_steps=True with checkpoint_segments; choose one."
        )

    hour_step_core = make_hour_step_core(
        model=model,
        grid=grid,
        steps_per_hour=int(args.steps_per_hour),
        dt_sec=float(args.dt_sec),
        ros3_cfg=ros3_cfg,
        chem_solver="ros3",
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
        volinorg_stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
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
        aqchem_smooth_ph=aqchem_smooth_ph,
        precision=str(args.precision),
        track_ros3_clamped_mass=track_ros3_clamped_mass,
        return_sanity_diagnostics=False,
        return_aod_550=obs_return_aod_550,
        strip_met_fn=strip_fn,
    )

    # Controls, height ranges, time blocks, and background covariance B^{1/2}
    group_spec = resolve_species_groups(
        inv_cfg.controls_for_resolver(),
        gas_species_index=model.mech.species_index,
        nr_species_index=aero_map.nr_index,
        aero_species=aero_table.species,
        aero_enabled=aero_enabled,
    )

    hour_jdates: list[int] | None = None
    ts_list = [resolve_bundle_hour_timestamp(grid_meta, int(args.start_hour) + o) for o in range(n_hours)]
    if all(ts is not None for ts in ts_list):
        hour_jdates = [int(ts[0]) for ts in ts_list]  # type: ignore[index]

    T, block_labels = build_time_block_matrix(
        n_hours,
        inv_cfg.time_blocks,
        hour_jdates=hour_jdates,
        start_hour=int(args.start_hour),
    )
    layout = ControlLayout(
        group_spec=group_spec,
        T=T,
        block_labels=block_labels,
        spatial=inv_cfg.spatial,
        ny=ny,
        nx=nx,
        emis_layer_mode=inv_cfg.emis_layer_mode,
        scale_aero_moments=inv_cfg.scale_aero_moments,
        u_bounds=inv_cfg.u_bounds,
    )

    # Active emission mask (scanned hour-by-hour so we never hold all Met3D hours in RAM,
    # then thresholded against rel_threshold * domain_max per group)
    active_mask: np.ndarray | None = None
    if inv_cfg.spatial and inv_cfg.zero_emission_cells == "fix":
        emis_mag = np.zeros((ny, nx, group_spec.n_groups), dtype=np.float64)
        for o in range(n_hours):
            m_h = loader.load_hour(int(args.start_hour) + o)
            emis_mag += accumulate_group_emission_magnitude(
                m_h, group_spec, emis_layer_mode=inv_cfg.emis_layer_mode
            )
        active_mask = active_mask_from_emission_magnitude(
            emis_mag, rel_threshold=inv_cfg.zero_emission_rel_threshold
        )

    background = build_background_transform(
        n_blocks=layout.n_blocks,
        group_names=group_spec.group_names,
        spatial=inv_cfg.spatial,
        ny=ny,
        nx=nx,
        prior_rel_error=inv_cfg.resolved_prior_rel_error(),
        correlation=inv_cfg.correlation,
        length_scale_km=inv_cfg.length_scale_km,
        dx_m=float(np.mean(np.asarray(grid.dx1, dtype=np.float64))),
        dy_m=float(np.mean(np.asarray(grid.dx2, dtype=np.float64))),
        active_mask=active_mask,
        zero_emission_cells=inv_cfg.zero_emission_cells,
    )

    met_pair_loader = make_met_pair_loader(
        loader,
        start_hour=int(args.start_hour),
        n_avail=n_avail,
        strip_met_fn=strip_fn,
    )
    hour_step_ctrl = make_group_control_hour_step(
        hour_step_core,
        group_spec,
        scale_aero_moments=inv_cfg.scale_aero_moments,
        emis_layer_mode=inv_cfg.emis_layer_mode,
    )

    def _load_obs_batches(offset: int):
        return obs_loader.load_hour_batches(int(args.start_hour) + int(offset))

    def _load_obs_metas(offset: int):
        _, metas = obs_loader.load_hour_with_meta(int(args.start_hour) + int(offset), as_jax=False)
        return metas

    git_sha, git_dirty = _get_git_provenance()
    dev = jax.devices()[0]
    provenance: dict[str, Any] = {
        "config_file": str(cfg_path),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "device": str(dev),
        "mech": mech_spec.name,
        "precision": str(args.precision),
        "bundle_dir": str(args.bundle_dir),
        "bundle_fingerprint": bundle_fp,
        "obs_bundle_dir": str(obs_cfg.obs_bundle_dir),
        "obs_bundle_manifest_sha256": _obs_manifest_sha256(Path(obs_cfg.obs_bundle_dir)),
        "obs_products": list(obs_loader.products),
        "obs_evaluate_only": dict(obs_loader.product_evaluate_only),
        "resume_from": str(resolved_resume_path) if resolved_resume_path is not None else None,
        "grid_shape": [nz, ny, nx],
        "start_hour": int(args.start_hour),
        "n_hours": int(n_hours),
        "dt_sec": float(args.dt_sec),
        "steps_per_hour": int(args.steps_per_hour),
        "checkpoint_segments": args.checkpoint_segments,
        "offload_steps": bool(args.offload_steps),
        "ros3": {
            "rtol": float(args.rtol),
            "atol": float(args.atol),
            "ros3_dt_min": float(args.ros3_dt_min),
            "ros3_max_steps": int(args.ros3_max_steps),
        },
    }

    print(
        format_cmaq_jax_banner(f"4D-Var Emission Inversion (precision={args.precision})"),
        flush=True,
    )
    print(f"Config        : {cfg_path}", flush=True)
    print(f"Bundle dir    : {args.bundle_dir}", flush=True)
    print(f"Obs bundle    : {obs_cfg.obs_bundle_dir} | products={list(obs_loader.products)}", flush=True)
    print(f"Inversion dir : {inv_dir}", flush=True)
    print(f"Device        : {dev} | {format_auto_chunk_summary(chunk_profile)}", flush=True)
    print(
        f"Window        : hours {args.start_hour}..{args.start_hour + n_hours - 1} ({n_hours}h) | "
        f"time_blocks={inv_cfg.time_blocks} ({layout.n_blocks} blocks)",
        flush=True,
    )
    print(
        f"Controls      : {dict(inv_cfg.controls)} | spatial={inv_cfg.spatial} | "
        f"dim={background.size} | corr={inv_cfg.correlation} (L={inv_cfg.length_scale_km} km)",
        flush=True,
    )

    return run_4dvar(
        hour_step_fn=hour_step_ctrl,
        state0=state0,
        n_hours=n_hours,
        hour_static=met_pair_loader,
        hour_obs_batches=_load_obs_batches,
        hour_obs_metas=_load_obs_metas,
        layout=layout,
        background=background,
        config=inv_cfg,
        aero_table=aero_table if aero_enabled else None,
        init_wdep=cldproc_enabled,
        provenance=provenance,
        checkpoint_meta={
            "mech": mech_spec.name,
            "precision": str(args.precision),
            "start_hour": int(args.start_hour),
            "n_hours": int(n_hours),
            "rtol": float(args.rtol),
            "atol": float(args.atol),
            "ros3_dt_min": float(args.ros3_dt_min),
            "ros3_max_steps": int(args.ros3_max_steps),
        },
        checkpoint_segments=args.checkpoint_segments,
        offload_steps=bool(args.offload_steps),
    )


if __name__ == "__main__":
    main()
