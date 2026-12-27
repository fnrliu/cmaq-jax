"""Brute-force nonlinear forward emission sweep to verify 2nd-order HVP curvature.

Runs pure forward-mode 3D CMAQ-JAX simulations (compiling XLA once and reusing
the compiled hourly kernel across all scenarios) across a sequence of domain-wide
``NOx`` (``NO + NO2``) and optional ``ISOP`` emission scaling factors.

Designed to match the exact physics, solver, precision, and Atlanta 5x5 O3
objective of the matched 8-hour HVP run (``configs/12se1_atlanta_o3_hvp.yaml``:
``start_hour=15``, ``hours=8``, ``resume_from=restart_hour_0015.npz``, ``fp64``,
``aqchem_smooth_ph=True``, ``enable_sfc_hono=True``)
and run comfortably on a single NVIDIA L4 (24 GB) or H100.

Usage (L4 / H100):
    XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/verify_hvp_bruteforce_sweep.py \
        --bundle-dir ./data/bundle_12se1_48h \
        --resume-from ./outputs/fwd_spinup_15h/restart_hour_0015.npz \
        --hvp-npz ./outputs/hvp_8h_atlanta_nox/hvp_sensitivities.npz \
        --output-dir ./outputs/hvp_8h_bruteforce_sweep \
        --cache-dir ./outputs/xla_cache
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

# Ensure repository root is importable when invoked as `python scripts/...`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.aq_data import build_aq_data_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import parse_int_or_auto
from cmaq_jax.hardware import format_auto_chunk_summary, resolve_auto_chunk_profile
from cmaq_jax.driver_3d import (
    HourlyStepOutput,
    Met3D,
    State3D,
    _atomic_write_json,
    _normalize_state3d,
    cast_state3d_for_precision,
    collect_bundle_defaults_in_use,
    resolve_kz_per_step_mode,
    resolve_phot_o3_column_timing,
    resolve_phot_surface_albedo_mode,
    resolve_solar_per_step_mode,
    run_3d_hour,
)
from cmaq_jax.aero_data import check_aero_icbc
from cmaq_jax.io_cmaq import HourlyBundleLoader, load_bundle_mech_name, load_init_state_bundle, load_init_state_metadata
from cmaq_jax.isorropia import isorropia_compat_from_config
from cmaq_jax.mechanisms import DEFAULT_MECHANISM, get_mechanism_spec, normalize_mechanism_name
from cmaq_jax.phot_data import load_csqy_data, load_optics_data, seasonal_strat_o3_min
from cmaq_jax.solvers.ros3 import ROS3Config
from run_12se1_gpu import (
    _build_receptor_mask,
    _compute_objective,
    _parse_objective_hours,
    _peak_vram_gb,
    _scale_met_emissions,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Brute-force forward NOx/ISOP sweep to validate 2nd-order HVP curvature."
    )
    p.add_argument("--bundle-dir", type=Path, required=True, help="Path to preprocessed 12SE1 bundle directory.")
    p.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Matched float64 restart checkpoint for --start-hour (e.g. restart_hour_0015.npz).",
    )
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for sweep_results.json and .npz.")
    p.add_argument("--cache-dir", type=Path, default=None, help="Optional persistent XLA compilation cache directory.")
    p.add_argument("--mech", type=str, default=None, help="Optional mechanism override (auto-detected from bundle).")
    p.add_argument(
        "--precision",
        type=str,
        choices=("fp64", "mixed"),
        default="fp64",
        help="Floating-point precision (default: fp64 to match HVP run exactly).",
    )
    p.add_argument("--start-hour", type=int, default=15, help="First bundle hour index (default: 15).")
    p.add_argument("--hours", type=int, default=8, help="Number of consecutive hours (default: 8).")
    p.add_argument("--dt-sec", type=float, default=300.0, help="Sync timestep [s] (default: 300.0).")
    p.add_argument("--steps-per-hour", type=int, default=12, help="Sync steps per hour (default: 12).")
    p.add_argument("--receptor-y", type=int, default=39, help="Receptor center row iy (default: 39, Atlanta).")
    p.add_argument("--receptor-x", type=int, default=30, help="Receptor center col ix (default: 30, Atlanta).")
    p.add_argument("--receptor-radius", type=int, default=2, help="Receptor box half-width (default: 2 -> 5x5).")
    p.add_argument(
        "--objective-hours",
        type=str,
        default="15:23",
        help="Half-open START:END objective window in absolute bundle hours (default: 15:23).",
    )
    p.add_argument(
        "--nox-scales",
        type=str,
        default="1.0,0.85,0.70,0.50,0.25,1.15,1.30,1.50",
        help="Comma-separated domain-wide NOx (NO+NO2) emission scaling factors (default: 1.0 first for baseline check).",
    )
    p.add_argument(
        "--include-isop-check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also run (NOx=0.50, ISOP=0.90) and (NOx=0.50, ISOP=1.10) to measure brute-force g_ISOP at 50%% NOx (default: True).",
    )
    p.add_argument(
        "--isop-check-nox",
        type=float,
        default=0.50,
        help="NOx scaling factor at which to probe ISOP sensitivity via +/-10%% finite difference (default: 0.50).",
    )
    p.add_argument(
        "--enable-sfc-hono",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CTM_SFC_HONO surface heterogeneous HONO (default: True, matching benchmark & HVP config).",
    )
    p.add_argument(
        "--kz-per-step",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Recompute Kz, MOLI/HOL, KZMIN, LPBL, and CONVCT every sync step from time-interpolated met "
            "(default: True, matching benchmark & HVP config). Pass --no-kz-per-step for legacy hourly Kz."
        ),
    )
    p.add_argument(
        "--solar-per-step",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Recompute photolysis solar geometry and cloud cosz every sync step "
            "(default: True, matching benchmark & HVP config). Pass --no-solar-per-step for legacy hourly cos_sza."
        ),
    )
    p.add_argument(
        "--phot-surface-albedo",
        type=str,
        default="auto",
        help=(
            "Compute CMAQ spectral surface albedo every sync step ('auto', 'true', or 'false'; "
            "default: 'auto' enables when grid.phot_alb_ref is present, else warns and uses fixed default_alb)."
        ),
    )
    p.add_argument(
        "--phot-o3-column-timing",
        type=str,
        choices=("cmaq", "interpolate", "auto"),
        default="cmaq",
        help=(
            "Total ozone column map timing for inline photolysis ('cmaq' default, 'interpolate', or 'auto')."
        ),
    )
    p.add_argument(
        "--aqchem-smooth-ph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use smooth AQCHEM pH solver (default: True, matching HVP mode).",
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
        "--isorropia-sulfate-poor",
        type=str,
        choices=("cmaq", "exact"),
        default="cmaq",
        help=(
            "Forward-mode ISORROPIA II solver in sulfate-poor subcase O7: "
            "'cmaq' (default) reproduces CMAQ v6.0 CALCO7 (isofwd.f:7285-7520); "
            "'exact' solves exact simultaneous equilibrium in O7 while keeping CALCM8 on."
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
            "Coarse-mode reverse ISORROPIA II and CALC_H2O mode: 'cmaq' (default, CMAQ v6.0 ISRP1R..4R + CALC_H2O; "
            "incompatible with --isorropia-reverse-bugfix) or 'exact' (simultaneous Newton/IFT reverse solver)."
        ),
    )
    _ros3_def = ROS3Config()
    p.add_argument("--rtol", type=float, default=_ros3_def.rtol, help="ROS3 relative tolerance.")
    p.add_argument("--atol", type=float, default=_ros3_def.atol, help="ROS3 absolute tolerance.")
    p.add_argument("--ros3-dt-min", type=float, default=_ros3_def.dt_min, help="ROS3 minimum substep [min].")
    p.add_argument("--ros3-max-steps", type=int, default=_ros3_def.max_steps, help="ROS3 max steps.")
    p.add_argument("--hadv-cfl", type=float, default=0.95, help="Courant limit for adaptive HADV substeps (CMAQ CTM_ADV_CFL; must match the HVP run; default 0.95 as in the EPA run scripts).")
    p.add_argument("--pvo3", action=argparse.BooleanOptionalAction, default=False, help="Upper-tropospheric PV O3 scaling (CTM_PVO3); off by default as in the EPA run scripts. Must match the HVP/adjoint run.")
    p.add_argument(
        "--aero-icbc-check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply CMAQ CHECK_AERO_ICBC to the initial state at a new start (no --resume-from) and to the "
        "boundary conditions each sync step, as run_12se1_gpu.py does (default: True). Must match the run "
        "being verified.",
    )
    p.add_argument("--chem-chunk-size", type=parse_int_or_auto, default="auto", help="Chemistry chunk size, or 'auto' (default) to size from the GPU's memory as the forward runs do.")
    p.add_argument("--aero-chunk-z", type=parse_int_or_auto, default="auto", help="Aerosol vertical chunk size, or 'auto' (default).")
    p.add_argument("--phot-chunk-y", type=parse_int_or_auto, default="auto", help="Photolysis y chunk size, or 'auto' (default).")
    p.add_argument("--cld-chunk-y", type=parse_int_or_auto, default="auto", help="Cloud y chunk size, or 'auto' (default).")
    p.add_argument(
        "--hvp-npz",
        type=Path,
        default=None,
        help="Optional path to hvp_sensitivities.npz to print live error vs. 1st- and 2nd-order Taylor predictions.",
    )
    return p


def _parse_float_list(spec: str) -> list[float]:
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected at least one float in {spec!r}.")
    return vals


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    args = build_arg_parser().parse_args(argv)

    jax.config.update("jax_enable_x64", True)
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(args.cache_dir))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional HVP reference numbers for live comparison printout
    hvp_ref: dict[str, float] | None = None
    if args.hvp_npz is not None and args.hvp_npz.is_file():
        z = np.load(args.hvp_npz, allow_pickle=True)
        sp_hvp = list(z["ctrl_species"])
        tgs = np.asarray(z["total_grad_by_species"], dtype=np.float64)
        ths = np.asarray(z["total_hvp_by_species"], dtype=np.float64)
        hvp_ref = {
            "loss": float(z["loss"]),
            "loss_dot": float(z["loss_dot"]),
            "vHv": float(ths[sp_hvp.index("NO")] + ths[sp_hvp.index("NO2")]),
            "g_isop": float(tgs[sp_hvp.index("ISOP")]) if "ISOP" in sp_hvp else float("nan"),
            "h_isop": float(ths[sp_hvp.index("ISOP")]) if "ISOP" in sp_hvp else float("nan"),
        }

    bundle_mech = load_bundle_mech_name(args.bundle_dir)
    if args.mech is not None and bundle_mech is not None:
        if normalize_mechanism_name(args.mech) != normalize_mechanism_name(bundle_mech):
            raise ValueError(f"Mechanism mismatch: --mech={args.mech!r} vs bundle {bundle_mech!r}.")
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

    ctrl_names = ["NO", "NO2", mech_spec.isop_species]
    ctrl_gas_idx = [spc[s] for s in ctrl_names]
    ctrl_nr_idx = [-1, -1, -1]
    ctrl_aero_idx = [-1, -1, -1]

    loader = HourlyBundleLoader(args.bundle_dir, n_spc=model.mech.n_species, prefetch=True)
    grid = loader.grid
    ic_start_hour_mismatch = (args.start_hour > 0) and (args.resume_from is None)
    if ic_start_hour_mismatch:
        print(
            f"WARNING: --start-hour={args.start_hour} with no --resume-from checkpoint; "
            f"pairing bundle hour-0 initial chemical state with hour-{args.start_hour} "
            "meteorology/emissions. Pass --resume-from restart_hour_"
            f"{args.start_hour:04d}.npz for a physically matched trajectory.",
            flush=True,
        )
    if args.resume_from is not None:
        state0, _ = load_init_state_bundle(args.resume_from)
    else:
        state0 = loader.init_state
    if args.resume_from is None and args.aero_icbc_check and state0.aero is not None:
        # Same new-start IC fix as run_12se1_gpu.py (CMAQ load_cgrid.F -> CHECK_AERO_ICBC), so the
        # perturbed runs start from exactly the state the adjoint/forward run used.
        if bool(load_init_state_metadata(Path(args.bundle_dir) / "init_state.npz").get("new_start", True)):
            state0 = dataclasses.replace(
                state0, aero=check_aero_icbc(state0.aero, aero_map.aero_table, lm2wet=False, use_m2=True, is_bc=False)
            )
    n_avail = len(loader)
    n_hours = min(args.hours, n_avail - args.start_hour)
    if n_hours <= 0:
        raise ValueError(f"Invalid start_hour={args.start_hour}, hours={args.hours} for n_avail={n_avail}.")

    nz, ny, nx, _ = state0.conc.shape
    met_peek = loader.load_hour(args.start_hour)

    aero_enabled = state0.aero is not None
    grav_setl_enabled = aero_enabled
    cldproc_enabled = met_peek.cloud_met is not None
    phot_cloud_optics_enabled = (met_peek.phot_met is not None) and (met_peek.cloud_met is not None)
    phot_use_acm_cloud = phot_cloud_optics_enabled
    online_aero_depv_enabled = aero_enabled and (met_peek.stage_aero_met is not None)
    abflux_enabled = (
        aero_enabled
        and online_aero_depv_enabled
        and (state0.abflux_state is not None)
        and (met_peek.stage_bidi_met is not None)
    )
    pvo3_enabled = (
        bool(args.pvo3)
        and (met_peek.pv is not None)
        and (met_peek.pvo3_lat is not None)
        and (met_peek.pvo3_gc is not None)
    )
    sfc_hono_enabled = bool(args.enable_sfc_hono)
    kz_per_step_enabled, kz_per_step_source = resolve_kz_per_step_mode(
        bool(args.kz_per_step), met_peek, label="kz_per_step"
    )
    solar_per_step_enabled, solar_per_step_source = resolve_solar_per_step_mode(
        bool(args.solar_per_step), grid, met_peek, label="solar_per_step"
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
        sfc_hono_requested=bool(args.enable_sfc_hono),
        online_aero_depv_enabled=online_aero_depv_enabled,
        online_aero_depv_requested=True,
        abflux_enabled=abflux_enabled,
        abflux_requested=True,
        cldproc_enabled=cldproc_enabled,
        cldproc_requested=True,
        pvo3_enabled=pvo3_enabled,
        pvo3_requested=bool(args.pvo3),
    )

    if (not abflux_enabled) and state0.abflux_state is not None:
        state0 = dataclasses.replace(state0, abflux_state=None)
    if cldproc_enabled:
        state0 = _normalize_state3d(state0, init_wdep=True)
    state0 = cast_state3d_for_precision(state0, args.precision)

    def _strip_disabled_met(m: Met3D) -> Met3D:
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
        if (not pvo3_enabled) and (
            m.pv is not None or m.pvo3_lat is not None or m.pvo3_gc is not None
        ):
            m = dataclasses.replace(m, pv=None, pvo3_lat=None, pvo3_gc=None)
        return m

    # Preload the (n_hours + 1) met slices in host RAM so repeated scenarios avoid disk I/O
    met_hours: list[Met3D] = []
    for offset in range(n_hours + 1):
        h = args.start_hour + offset
        if h < n_avail:
            met_hours.append(_strip_disabled_met(loader.load_hour(h)))
        else:
            met_hours.append(met_hours[-1])

    receptor_mask_np, receptor_meta = _build_receptor_mask(
        ny, nx, args.receptor_y, args.receptor_x, args.receptor_radius
    )
    receptor_mask = jnp.asarray(receptor_mask_np, dtype=jnp.float64)
    hour_weights_np, active_obj_hours = _parse_objective_hours(
        args.objective_hours, args.start_hour, n_hours
    )

    ros3_cfg = ROS3Config(
        rtol=args.rtol,
        atol=args.atol,
        dt_min=args.ros3_dt_min,
        max_steps=args.ros3_max_steps,
    )
    # Forward-only runs: size chunks from the device's memory like run_12se1_gpu.py (mode="forward"),
    # unless explicit sizes are given. No rematerialization is needed without AD.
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
        checkpoint_chunks=False,
        checkpoint_operators=False,
    )
    chem_chunk = chunk_profile.chem_chunk_size
    aero_chunk = chunk_profile.aero_chunk_z
    phot_chunk = chunk_profile.phot_chunk_y
    cld_chunk = chunk_profile.cld_chunk_y

    @jax.jit
    def _step_scaled_hour(
        st: State3D,
        met_s: Met3D,
        met_e: Met3D,
        scale_vec: jax.Array,
        min_strat_o3_frac: jax.Array,
    ) -> tuple[State3D, jax.Array, jax.Array, jax.Array, jax.Array]:
        ms_s = _scale_met_emissions(
            met_s,
            scale_vec,
            ctrl_gas_idx,
            ctrl_nr_idx,
            ctrl_aero_idx,
            scale_aero_moments=True,
            emis_layer_mode="all",
        )
        me_s = _scale_met_emissions(
            met_e,
            scale_vec,
            ctrl_gas_idx,
            ctrl_nr_idx,
            ctrl_aero_idx,
            scale_aero_moments=True,
            emis_layer_mode="all",
        )
        hr_out: HourlyStepOutput = run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            ms_s,
            grid,
            met_end=me_s,
            n_steps=args.steps_per_hour,
            dt_sec=args.dt_sec,
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            chem_chunk_size=chem_chunk,
            chem_checkpoint_chunks=False,
            checkpoint_operators=False,
            hadv_cfl=args.hadv_cfl,
            aero_map=aero_map if aero_enabled else None,
            enable_aero=aero_enabled,
            aero_chunk_z=aero_chunk,
            aero_checkpoint_chunks=False,
            isorropia_compat=isorropia_compat_from_config(
                isorropia_reverse_bugfix=args.isorropia_reverse_bugfix,
                isorropia_sulfate_poor=args.isorropia_sulfate_poor,
                isorropia_p13=args.isorropia_p13,
                isorropia_reverse=args.isorropia_reverse,
            ),
            enable_grav_setl=grav_setl_enabled,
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
            phot_checkpoint_chunks=False,
            aq_table=aq_table if cldproc_enabled else None,
            enable_cldproc=cldproc_enabled,
            cld_chunk_y=cld_chunk,
            cld_checkpoint_chunks=False,
            aqchem_smooth_ph=args.aqchem_smooth_ph,
            precision=args.precision,
            return_ros3_diagnostics=True,
            aero_icbc_check=args.aero_icbc_check,
            kz_per_step=kz_per_step_enabled,
            solar_per_step=solar_per_step_enabled,
            phot_surface_albedo=phot_surface_albedo_enabled,
            phot_o3_column_timing=phot_o3_timing_mode,
            min_strat_o3_frac=min_strat_o3_frac,
        )
        o3_obj = _compute_objective(
            hr_out,
            objective="o3",
            o3_idx=o3_idx,
            aero_table=aero_table,
            receptor_mask=receptor_mask,
        )
        sfc_o3_ppb = jnp.asarray(hr_out.aconc[0, :, :, o3_idx], dtype=jnp.float64) * 1.0e3
        rd = hr_out.ros3_diag
        if rd is None:
            unfin, nsteps = jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32)
        else:
            unfin, nsteps = jnp.asarray(rd.unfinished_cells, jnp.int32), jnp.asarray(rd.max_steps_used, jnp.int32)
        return hr_out.state_end, o3_obj, sfc_o3_ppb, unfin, nsteps

    # Build scenario list: (label, alpha_nox, alpha_isop)
    nox_scales = _parse_float_list(args.nox_scales)
    scenarios: list[tuple[str, float, float]] = [
        (f"nox_{s:.2f}", s, 1.0) for s in nox_scales
    ]
    if args.include_isop_check:
        s0 = float(args.isop_check_nox)
        scenarios.append((f"nox_{s0:.2f}_isop_0.90", s0, 0.90))
        scenarios.append((f"nox_{s0:.2f}_isop_1.10", s0, 1.10))

    dev = jax.devices()[0]
    print("=== CMAQ-JAX Brute-Force Forward Sweep (HVP Curvature Validation) ===", flush=True)
    print(
        f"Device    : {dev} (precision={args.precision}, aqchem_smooth_ph={args.aqchem_smooth_ph}, "
        f"sfc_hono={sfc_hono_enabled}, kz_per_step={kz_per_step_enabled}[{kz_per_step_source}], "
        f"solar_per_step={solar_per_step_enabled}[{solar_per_step_source}], "
        f"phot_surface_albedo={phot_surface_albedo_enabled}[{phot_surface_albedo_source}], "
        f"phot_o3_column_timing={phot_o3_timing_mode}[{phot_o3_timing_source}], "
        f"min_strat_o3_frac={min_strat_o3_init:.6f}[{min_strat_o3_source}])",
        flush=True,
    )
    print(f"Window    : hours {args.start_hour}..{args.start_hour + n_hours - 1} ({n_hours}h), obj_hours={active_obj_hours[0]}..{active_obj_hours[-1]}", flush=True)
    print(f"Receptor  : {receptor_meta}", flush=True)
    print(f"Scenarios : {len(scenarios)} total -> {[s[0] for s in scenarios]}", flush=True)
    print(f"Hardware  : {format_auto_chunk_summary(chunk_profile)}", flush=True)
    if defaults_in_use:
        print("Defaults in use (missing bundle inputs replaced by defaults):", flush=True)
        for def_k, def_v in defaults_in_use.items():
            print(f"  - {def_k}: {def_v}", flush=True)
    else:
        print("Defaults in use: (none)", flush=True)

    results: list[dict[str, object]] = []
    sfc_o3_maps: dict[str, np.ndarray] = {}
    t_all_start = time.perf_counter()

    for idx, (label, alpha_nox, alpha_isop) in enumerate(scenarios):
        scale_vec = jnp.asarray([alpha_nox, alpha_nox, alpha_isop], dtype=jnp.float64)
        st = state0
        hourly_o3 = []
        mean_sfc_o3 = np.zeros((ny, nx), dtype=np.float64)
        ros3_unfinished = 0
        ros3_max_steps_used = 0

        t_sc = time.perf_counter()
        for offset in range(n_hours):
            st, o3_val, sfc_map, unfin_h, nsteps_h = _step_scaled_hour(
                st,
                met_hours[offset],
                met_hours[offset + 1],
                scale_vec,
                _min_strat_o3_for_met(met_hours[offset]),
            )
            ros3_unfinished += int(jax.device_get(unfin_h))
            ros3_max_steps_used = max(ros3_max_steps_used, int(jax.device_get(nsteps_h)))
            o3_f = float(jax.device_get(o3_val))
            hourly_o3.append(o3_f)
            if hour_weights_np[offset] > 0.0:
                mean_sfc_o3 += float(hour_weights_np[offset]) * np.asarray(
                    jax.device_get(sfc_map), dtype=np.float64
                )
        elapsed_sc = time.perf_counter() - t_sc
        obj_o3 = float(np.dot(hour_weights_np, np.asarray(hourly_o3, dtype=np.float64)))
        vram_gb = _peak_vram_gb()

        rec: dict[str, object] = {
            "label": label,
            "alpha_nox": float(alpha_nox),
            "alpha_isop": float(alpha_isop),
            "o3_ppb": obj_o3,
            "hourly_o3_ppb": hourly_o3,
            "elapsed_sec": elapsed_sc,
            "peak_vram_gb": vram_gb,
            "ros3_unfinished_cells": ros3_unfinished,
            "ros3_max_steps_used": ros3_max_steps_used,
        }

        extra_msg = ""
        if hvp_ref is not None and abs(alpha_isop - 1.0) < 1e-12:
            d = alpha_nox - 1.0
            pred_1st = hvp_ref["loss"] + d * hvp_ref["loss_dot"]
            pred_2nd = pred_1st + 0.5 * (d ** 2) * hvp_ref["vHv"]
            rec["pred_1st_ppb"] = pred_1st
            rec["pred_2nd_ppb"] = pred_2nd
            rec["err_1st_ppb"] = obj_o3 - pred_1st
            rec["err_2nd_ppb"] = obj_o3 - pred_2nd
            extra_msg = f" | 1st_err={obj_o3 - pred_1st:+.4f} | 2nd_err={obj_o3 - pred_2nd:+.4f}"

        results.append(rec)
        sfc_o3_maps[label] = mean_sfc_o3

        vram_str = f" | vram={vram_gb:.2f}GB" if vram_gb is not None else ""
        print(
            f"[{idx + 1:02d}/{len(scenarios):02d}] {label:22s} | O3={obj_o3:.6f} ppb | "
            f"dt={elapsed_sc:6.1f}s{vram_str} | ros3_unfinished={ros3_unfinished} max_steps={ros3_max_steps_used}{extra_msg}",
            flush=True,
        )

        # Save incrementally after every scenario so partial progress is never lost
        payload: dict[str, object] = {
            "config": {
                "bundle_dir": str(args.bundle_dir),
                "resume_from": str(args.resume_from) if args.resume_from is not None else None,
                "ic_start_hour_mismatch": ic_start_hour_mismatch,
                "mech": mech_spec.name,
                "precision": args.precision,
                "start_hour": args.start_hour,
                "hours": n_hours,
                "objective_hours": args.objective_hours,
                "receptor": receptor_meta,
                "aqchem_smooth_ph": bool(args.aqchem_smooth_ph),
                "isorropia_reverse_bugfix": bool(args.isorropia_reverse_bugfix),
                "isorropia_sulfate_poor": str(args.isorropia_sulfate_poor),
                "isorropia_p13": str(args.isorropia_p13),
                "isorropia_reverse": str(args.isorropia_reverse),
                "enable_sfc_hono": bool(sfc_hono_enabled),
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
                "hadv_cfl": float(args.hadv_cfl),
                "enable_pvo3": bool(pvo3_enabled),
                "chunks": {
                    "chem_chunk_size": chem_chunk,
                    "aero_chunk_z": aero_chunk,
                    "phot_chunk_y": phot_chunk,
                    "cld_chunk_y": cld_chunk,
                },
            },
            "hvp_ref": hvp_ref,
            "scenarios": results,
            "total_elapsed_sec": time.perf_counter() - t_all_start,
        }
        _atomic_write_json(out_dir / "sweep_results.json", payload)

    # Compute ISOP finite-difference cross-check if both +/-10% points ran
    by_lbl = {str(r["label"]): r for r in results}
    s0 = float(args.isop_check_nox)
    k_lo, k_hi = f"nox_{s0:.2f}_isop_0.90", f"nox_{s0:.2f}_isop_1.10"
    isop_check_summary = None
    if k_lo in by_lbl and k_hi in by_lbl:
        fd_g_isop = (float(by_lbl[k_hi]["o3_ppb"]) - float(by_lbl[k_lo]["o3_ppb"])) / 0.20
        isop_check_summary = {
            "alpha_nox": s0,
            "fd_g_isop_ppb": fd_g_isop,
        }
        if hvp_ref is not None:
            pred_g_isop = hvp_ref["g_isop"] + (s0 - 1.0) * hvp_ref["h_isop"]
            isop_check_summary["hvp_pred_g_isop_ppb"] = pred_g_isop
            isop_check_summary["diff_ppb"] = fd_g_isop - pred_g_isop
        print(
            f"\nISOP Cross-Check at NOx={s0:.2f}: brute-force FD g_ISOP = {fd_g_isop:+.4f} ppb"
            + (
                f" (HVP predicted {isop_check_summary['hvp_pred_g_isop_ppb']:+.4f} ppb)"
                if "hvp_pred_g_isop_ppb" in isop_check_summary
                else ""
            ),
            flush=True,
        )

    payload["isop_cross_check"] = isop_check_summary
    payload["ros3_unfinished_cells_total"] = int(sum(int(r.get("ros3_unfinished_cells", 0)) for r in results))
    payload["total_elapsed_sec"] = time.perf_counter() - t_all_start
    _atomic_write_json(out_dir / "sweep_results.json", payload)
    np.savez_compressed(out_dir / "sweep_surface_o3.npz", **sfc_o3_maps)
    print(f"\nDone in {payload['total_elapsed_sec']:.1f}s. Saved {out_dir / 'sweep_results.json'} and sweep_surface_o3.npz.", flush=True)
    return payload


if __name__ == "__main__":
    main()
