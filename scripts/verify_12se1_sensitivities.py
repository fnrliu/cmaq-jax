#!/usr/bin/env python3
"""End-to-end Tier-1 & Taylor-series AD verification CLI for CMAQ-JAX ``12SE1`` bundles.

Verifies mathematical self-consistency across all four CMAQ-JAX automatic
differentiation modes (``DDM``, ``Adjoint``, ``HDDM``, ``HVP``) against centered
finite differences (``FD``) on real or synthetic ``12SE1`` hourly bundles in a
single process (reusing compiled XLA kernels across perturbations):

  1. ``aqchem_smooth_ph`` forward parity check (exact vs. smooth cloud-pH branch).
  2. 1st-order inner-product identity: ``<grad_adj, v> == ddm_d1`` and
     ``ddm_d1 == (J(1 + eps*v) - J(1 - eps*v)) / (2*eps)``.
  3. 2nd-order consistency (when ``--skip-second-order`` is not set):
     ``<hvp(v), v> == hddm_d2`` and
     ``hddm_d2 == (d1(1 + eps*v) - d1(1 - eps*v)) / (2*eps)``.
  4. Optional nonlinear Taylor-series check (``--taylor-deltas=-0.2,-0.5``):
     compares 1st-order (``DDM``) and 2nd-order (``HDDM``) expansions against
     brute-force emission perturbation forward runs.

Example usage::

    python scripts/verify_12se1_sensitivities.py \\
        --bundle-dir ./data/bundle_12se1_48h \\
        --output-dir ./outputs/verify_ad_2h \\
        --cache-dir ./outputs/xla_cache \\
        --start-hour 16 --hours 2 --objective o3_pm25 \\
        --ctrl-species NO,NO2,SO2,NH3 --fd-eps 1e-4 \\
        --taylor-deltas=-0.2,-0.5
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import time
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from cmaq_jax.aero import build_aero_mech_map, compute_pm25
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
from cmaq_jax.hardware import resolve_auto_chunk_profile
from cmaq_jax.driver_3d import (
    scale_met_biog_emissions,
    Grid3D,
    HourlyStepOutput,
    Met3D,
    State3D,
    _normalize_state3d,
    collect_bundle_defaults_in_use,
    resolve_kz_per_step_mode,
    resolve_phot_o3_column_timing,
    resolve_phot_surface_albedo_mode,
    resolve_solar_per_step_mode,
    run_3d_hour,
    run_hourly_adjoint,
    run_hourly_hvp,
)
from cmaq_jax.aero_data import check_aero_icbc
from cmaq_jax.io_cmaq import HourlyBundleLoader, load_bundle_mech_name, load_init_state_bundle, load_init_state_metadata
from cmaq_jax.mechanisms import (
    DEFAULT_MECHANISM,
    SUPPORTED_MECHANISMS,
    get_mechanism_spec,
    normalize_mechanism_name,
)
from cmaq_jax.phot_data import load_csqy_data, load_optics_data, seasonal_strat_o3_min
from cmaq_jax.solvers.ros3 import ROS3Config


def _peak_vram_gb() -> float | None:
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


def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1.0e-30)
    return abs(a - b) / denom


def _scale_met_emissions(
    met: Met3D,
    scale: jax.Array,
    ctrl_gas_idx: Sequence[int],
    ctrl_nr_idx: Sequence[int],
) -> Met3D:
    """Scale selected gas/NR emission species by ``scale: (n_ctrl,)`` ``[dimensionless]``."""
    emis = met.emis
    nr_emis = met.nr_emis
    for k, (gi, ni) in enumerate(zip(ctrl_gas_idx, ctrl_nr_idx)):
        s_k = scale[..., k]
        if gi >= 0:
            emis = emis.at[..., gi].multiply(s_k)
        if ni >= 0 and nr_emis is not None:
            nr_emis = nr_emis.at[..., ni].multiply(s_k)
    met = dataclasses.replace(met, emis=emis, nr_emis=nr_emis)
    # Per-step BEIS4 biogenics live in met.beis_met, not in emis (CMAQ GET_BEIS timing)
    return scale_met_biog_emissions(met, scale, ctrl_gas_idx)


def _zero_jvp_tangent(tree):
    return jax.tree_util.tree_map(
        lambda x: jnp.zeros_like(x)
        if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)
        else np.zeros(jnp.asarray(x).shape, dtype=jax.dtypes.float0),
        tree,
    )


def _build_receptor_mask(
    ny: int,
    nx: int,
    receptor_y: int | None,
    receptor_x: int | None,
    receptor_radius: int,
) -> np.ndarray:
    """Return normalized 2D surface receptor weights ``(ny, nx)`` summing to 1.0."""
    if receptor_y is None and receptor_x is None:
        return np.full((ny, nx), 1.0 / float(ny * nx), dtype=np.float64)
    if receptor_y is None or receptor_x is None:
        raise ValueError("Specify both --receptor-y and --receptor-x together.")
    y0 = max(0, receptor_y - receptor_radius)
    y1 = min(ny, receptor_y + receptor_radius + 1)
    x0 = max(0, receptor_x - receptor_radius)
    x1 = min(nx, receptor_x + receptor_radius + 1)
    mask = np.zeros((ny, nx), dtype=np.float64)
    mask[y0:y1, x0:x1] = 1.0 / float((y1 - y0) * (x1 - x0))
    return mask


def _compute_objective(
    hr_out: HourlyStepOutput,
    *,
    objective: str,
    o3_idx: int,
    aero_table,
    receptor_mask: jax.Array,
    objective_gas_idx: int = -1,
    objective_nr_idx: int = -1,
) -> jax.Array:
    """Scalar surface objective ``()``: ``o3`` ``[ppbV]``, ``pm25`` ``[ug m^-3]``, ``o3_pm25``, or ``species`` ``[ppbV]``."""
    if objective == "species":
        if objective_gas_idx >= 0:
            return jnp.sum(hr_out.aconc[0, :, :, objective_gas_idx] * receptor_mask) * 1.0e3
        if objective_nr_idx >= 0 and hr_out.nr_aconc is not None:
            return jnp.sum(hr_out.nr_aconc[0, :, :, objective_nr_idx] * receptor_mask) * 1.0e3
        raise ValueError("objective='species' requires a valid gas or NR objective species index.")
    o3_sfc = jnp.sum(hr_out.aconc[0, :, :, o3_idx] * receptor_mask) * 1.0e3
    if hr_out.aero_aconc is not None:
        aero_sfc = jax.tree_util.tree_map(lambda x: x[0], hr_out.aero_aconc)
        pm25_sfc = jnp.sum(compute_pm25(aero_table, aero_sfc) * receptor_mask)
    else:
        pm25_sfc = jnp.asarray(0.0, dtype=jnp.float64)
    if objective == "o3":
        return o3_sfc
    if objective == "pm25":
        return pm25_sfc
    return o3_sfc + pm25_sfc


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verify CMAQ-JAX 1st/2nd-order AD self-consistency and FD parity on a 12SE1 bundle."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML or JSON configuration file (CLI flags override config values).",
    )
    p.add_argument("--bundle-dir", type=Path, default=None, help="Preprocessed hourly .npz bundle directory.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for sensitivity_verification.json.")
    p.add_argument("--cache-dir", type=Path, default=None, help="Optional persistent XLA compilation cache directory.")
    p.add_argument(
        "--mech",
        type=str,
        default=None,
        choices=SUPPORTED_MECHANISMS,
        help=f"Chemical mechanism (auto-detected from bundle grid.npz if omitted; default fallback: {DEFAULT_MECHANISM}).",
    )
    p.add_argument("--resume-from", type=Path, default=None, help="Optional float64 restart checkpoint for --start-hour.")
    p.add_argument("--start-hour", type=int, default=0, help="Starting hourly bundle index (default: 0).")
    p.add_argument("--hours", type=int, default=2, help="Number of hours to verify (default: 2).")
    p.add_argument("--dt-sec", type=float, default=300.0, help="Sync step [s] (default: 300.0).")
    p.add_argument("--steps-per-hour", type=int, default=12, help="Sync steps per hour (default: 12).")
    p.add_argument("--chem-chunk-size", type=parse_int_or_auto, default="auto", help="Cell chunk size for chem_3d_step (default: 'auto').")
    p.add_argument("--aero-chunk-z", type=parse_int_or_auto, default="auto", help="Vertical layer chunk size for aero_3d_step (default: 'auto').")
    p.add_argument("--phot-chunk-y", type=parse_int_or_auto, default="auto", help="Row chunk size for phot_3d_step (default: 'auto').")
    p.add_argument("--cld-chunk-y", type=parse_int_or_auto, default="auto", help="Row chunk size for cldproc_3d_step (default: 'auto').")
    p.add_argument("--cld-res-batch-size", type=int, default=None, help="Optional active-cell batch size for RESCLD.")
    p.add_argument("--cld-conv-batch-size", type=int, default=None, help="Optional active-column batch size for CONVCLD_ACM.")
    p.add_argument("--aqchem-max-substeps", type=int, default=256, help="Bounded I20C substep budget in aqchem.")
    _ros3_def = ROS3Config()
    p.add_argument("--rtol", type=float, default=_ros3_def.rtol, help="ROS3 relative tolerance.")
    p.add_argument("--atol", type=float, default=_ros3_def.atol, help="ROS3 absolute tolerance.")
    p.add_argument("--ros3-dt-min", type=float, default=_ros3_def.dt_min, help="ROS3 minimum substep [min].")
    p.add_argument("--ros3-max-steps", type=int, default=_ros3_def.max_steps, help="ROS3 max substeps.")
    p.add_argument("--vdiff-n-substeps", type=int, default=None, help="Optional fixed static VDIFF substeps.")
    p.add_argument("--hadv-n-substeps", type=int, default=None, help="Optional fixed static HADV substeps.")
    p.add_argument(
        "--aero-icbc-check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply CMAQ CHECK_AERO_ICBC to the initial state at a new start (no --resume-from) and to the "
        "boundary conditions each sync step, as run_12se1_gpu.py does (default: True).",
    )
    p.add_argument("--hadv-cfl", type=float, default=0.95, help="Courant limit for adaptive HADV substeps (CMAQ CTM_ADV_CFL). Default 0.95 as in the EPA CMAQ v6.0 run scripts (CMAQ's code default is 0.75).")
    p.add_argument("--hdiff-n-substeps", type=int, default=None, help="Optional fixed static HDIFF substeps.")
    p.add_argument("--grav-setl-max-substeps", type=int, default=11, help="Bounded GRAV_SETL CFL substep budget (default: 11).")
    p.add_argument("--grav-setl-n-substeps", type=int, default=None, help="Optional fixed static GRAV_SETL substeps.")
    p.add_argument("--volinorg-n-substeps", type=int, default=None, help="Optional fixed static VOLINORG substeps.")
    p.add_argument("--disable-aero", action="store_true", help="Disable AERO7 aerosol physics.")
    p.add_argument("--disable-grav-setl", action="store_true", help="Disable aerosol gravitational settling (CTM_GRAV_SETL).")
    p.add_argument("--disable-pvo3", action="store_true", default=True, help="Upper-tropospheric PV O3 scaling is off by default, as in the EPA CMAQ v6.0 run scripts (CTM_PVO3 N); set `pvo3: true` to use it when the bundle contains PV.")
    p.add_argument("--disable-cldproc", action="store_true", help="Disable inline CLDPROC/AQCHEM.")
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
        help="Disable online STAGE aero_depv_E20 even when bundle contains stage_aero_met.",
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
            "incompatible with isorropia_reverse_bugfix=true) or 'exact' (simultaneous Newton/IFT reverse solver)."
        ),
    )
    p.add_argument(
        "--volinorg-stop-grad-coarse-rev",
        type=str,
        choices=("auto", "true", "false"),
        default="auto",
        help=(
            "Stop gradients through coarse-mode reverse ISORROPIA gas/H+ outputs "
            "('auto' enables True to match production sensitivity defaults in run_12se1_gpu.py)."
        ),
    )
    p.add_argument(
        "--compare-coarse-rev-stop-grad",
        action="store_true",
        help=(
            "Run a side-by-side 1st-order AD comparison of volinorg_stop_grad_coarse_rev=True "
            "(production) vs. False (exact) against per-species centered forward FD."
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
            "Total ozone column map timing for inline photolysis ('cmaq' default, 'interpolate', or 'auto')."
        ),
    )
    p.add_argument("--objective", type=str, choices=("o3_pm25", "o3", "pm25", "species"), default="o3_pm25")
    p.add_argument(
        "--objective-species",
        type=str,
        default=None,
        help="Gas or NR species name (e.g., HNO3, NH3) when --objective species is selected.",
    )
    p.add_argument("--ctrl-species", type=str, default="NO,NO2,SO2,NH3", help="Comma-separated control species.")
    p.add_argument("--receptor-y", type=int, default=None)
    p.add_argument("--receptor-x", type=int, default=None)
    p.add_argument("--receptor-radius", type=int, default=0)
    p.add_argument("--fd-eps", type=float, default=1.0e-4, help="Centered FD perturbation step size (default: 1e-4).")
    p.add_argument("--skip-second-order", action="store_true", help="Skip HDDM/HVP/FD-2nd-order checks.")
    p.add_argument(
        "--taylor-deltas",
        type=str,
        default="",
        help="Optional comma-separated finite emission deltas for Taylor check (e.g. '-0.2,-0.5').",
    )
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--checkpoint-chunks", type=parse_bool_or_auto, default="auto")
    p.add_argument("--checkpoint-operators", type=parse_bool_or_auto, default="auto")
    return p


def main(argv: Sequence[str] | str | Path | None = None) -> dict[str, object]:
    args = parse_yaml_only_config(
        build_arg_parser(),
        argv,
        section="verify",
        required_fields=("bundle_dir", "output_dir"),
        description="Verify CMAQ-JAX 1st/2nd-order AD sensitivities against finite differences (YAML config driven).",
        template_hint="configs/12se1_cmaq_v6.0_benchmark_parity.yaml",
    )
    jax.config.update("jax_enable_x64", True)
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(args.cache_dir))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(out_dir, section="verify", args=args)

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
        args.bundle_dir, n_spc=model.mech.n_species, prefetch=(not args.no_prefetch)
    )
    grid: Grid3D = loader.grid
    ic_start_hour_mismatch = (args.start_hour > 0) and (args.resume_from is None)
    if ic_start_hour_mismatch:
        print(
            f"WARNING: --start-hour={args.start_hour} with no --resume-from checkpoint; "
            "pairing bundle hour-0 initial chemical state with hour-"
            f"{args.start_hour} meteorology/emissions. Pass --resume-from "
            f"restart_hour_{args.start_hour:04d}.npz for a matched trajectory.",
            flush=True,
        )
    state0 = (
        load_init_state_bundle(args.resume_from)[0]
        if args.resume_from is not None
        else loader.init_state
    )
    if args.resume_from is None and args.aero_icbc_check and state0.aero is not None:
        # Same new-start IC fix as run_12se1_gpu.py (CMAQ load_cgrid.F -> CHECK_AERO_ICBC).
        if bool(load_init_state_metadata(Path(args.bundle_dir) / "init_state.npz").get("new_start", True)):
            state0 = dataclasses.replace(
                state0, aero=check_aero_icbc(state0.aero, aero_table, lm2wet=False, use_m2=True, is_bc=False)
            )
    if args.disable_aero:
        state0 = dataclasses.replace(state0, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None)

    n_avail = len(loader)
    n_hours = min(args.hours, n_avail - args.start_hour)
    if n_hours <= 0:
        raise ValueError("Requested start_hour/hours leaves 0 runnable hours.")

    nz, ny, nx, _ = state0.conc.shape
    n_cells = nz * ny * nx
    iso_compat = isorropia_compat_from_config(
        isorropia_reverse_bugfix=args.isorropia_reverse_bugfix,
        isorropia_sulfate_poor=args.isorropia_sulfate_poor,
        isorropia_p13=args.isorropia_p13,
        isorropia_reverse=args.isorropia_reverse,
    )

    chunk_profile = resolve_auto_chunk_profile(
        nz=nz,
        ny=ny,
        nx=nx,
        mode="hvp",
        precision="fp64",
        chem_chunk_size=args.chem_chunk_size,
        aero_chunk_z=args.aero_chunk_z,
        phot_chunk_y=args.phot_chunk_y,
        cld_chunk_y=args.cld_chunk_y,
        checkpoint_chunks=args.checkpoint_chunks,
        checkpoint_operators=args.checkpoint_operators,
    )
    chem_chunk = chunk_profile.chem_chunk_size
    aero_chunk = chunk_profile.aero_chunk_z
    phot_chunk = chunk_profile.phot_chunk_y
    cld_chunk = chunk_profile.cld_chunk_y
    ckpt_chunks = chunk_profile.checkpoint_chunks
    ckpt_ops = chunk_profile.checkpoint_operators
    ros3_cfg = ROS3Config(
        rtol=args.rtol,
        atol=args.atol,
        dt_min=args.ros3_dt_min,
        max_steps=args.ros3_max_steps,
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

    if args.volinorg_stop_grad_coarse_rev == "auto":
        volinorg_stop_grad_coarse_rev = True
    elif args.volinorg_stop_grad_coarse_rev == "true":
        volinorg_stop_grad_coarse_rev = True
    else:
        volinorg_stop_grad_coarse_rev = False

    objective_gas_idx = -1
    objective_nr_idx = -1
    if args.objective == "species":
        if not args.objective_species:
            raise ValueError("--objective species requires --objective-species <NAME> (e.g. HNO3 or NH3).")
        obj_sp = args.objective_species.strip().upper()
        objective_gas_idx = spc.get(obj_sp, -1)
        objective_nr_idx = aero_map.nr_index.get(obj_sp, -1)
        if objective_gas_idx < 0 and objective_nr_idx < 0:
            raise ValueError(f"--objective-species {obj_sp!r} not found in gas or NR species.")
        if objective_nr_idx >= 0 and not aero_enabled:
            raise ValueError(f"--objective-species {obj_sp!r} requires aerosol/NR state enabled.")

    ctrl_names = [s.strip().upper() for s in args.ctrl_species.split(",") if s.strip()]
    ctrl_gas_idx = [spc.get(s, -1) for s in ctrl_names]
    ctrl_nr_idx = [aero_map.nr_index.get(s, -1) for s in ctrl_names]
    for s, gi, ni in zip(ctrl_names, ctrl_gas_idx, ctrl_nr_idx):
        if gi < 0 and ni < 0:
            raise ValueError(f"Control species {s!r} not found in gas or NR species.")
    n_ctrl = len(ctrl_names)

    receptor_mask = jnp.asarray(
        _build_receptor_mask(ny, nx, args.receptor_y, args.receptor_x, args.receptor_radius),
        dtype=jnp.float64,
    )
    hour_w = 1.0 / float(n_hours)
    hour_loss_aux = [jnp.asarray(hour_w, dtype=jnp.float64) for _ in range(n_hours)]

    def _load_met_pair(offset: int) -> tuple[Met3D, Met3D, jax.Array]:
        h = args.start_hour + int(offset)
        ms = loader.load_hour(h)
        me = loader.load_hour(h + 1) if (h + 1) < n_avail else ms
        if (not cldproc_enabled) and (not phot_cloud_optics_enabled):
            if ms.cloud_met is not None:
                if kz_per_step_enabled and ms.qc is None:
                    ms = dataclasses.replace(ms, qc=ms.cloud_met.qc)
                ms = dataclasses.replace(ms, cloud_met=None)
            if me.cloud_met is not None:
                if kz_per_step_enabled and me.qc is None:
                    me = dataclasses.replace(me, qc=me.cloud_met.qc)
                me = dataclasses.replace(me, cloud_met=None)
        if not online_aero_depv_enabled:
            if ms.stage_aero_met is not None:
                if sfc_hono_enabled and ms.lai is None:
                    ms = dataclasses.replace(ms, lai=ms.stage_aero_met.lai)
                if (
                    kz_per_step_enabled
                    and ms.ustar is None
                    and ms.stage_gas_met is None
                    and ms.beis_met is None
                ):
                    ms = dataclasses.replace(ms, ustar=ms.stage_aero_met.ustar)
                ms = dataclasses.replace(ms, stage_aero_met=None)
            if me.stage_aero_met is not None:
                if sfc_hono_enabled and me.lai is None:
                    me = dataclasses.replace(me, lai=me.stage_aero_met.lai)
                if (
                    kz_per_step_enabled
                    and me.ustar is None
                    and me.stage_gas_met is None
                    and me.beis_met is None
                ):
                    me = dataclasses.replace(me, ustar=me.stage_aero_met.ustar)
                me = dataclasses.replace(me, stage_aero_met=None)
        if not abflux_enabled:
            if ms.stage_bidi_met is not None:
                ms = dataclasses.replace(ms, stage_bidi_met=None)
            if me.stage_bidi_met is not None:
                me = dataclasses.replace(me, stage_bidi_met=None)
        if not pvo3_enabled:
            if ms.pv is not None or ms.pvo3_lat is not None or ms.pvo3_gc is not None:
                ms = dataclasses.replace(ms, pv=None, pvo3_lat=None, pvo3_gc=None)
            if me.pv is not None or me.pvo3_lat is not None or me.pvo3_gc is not None:
                me = dataclasses.replace(me, pv=None, pvo3_lat=None, pvo3_gc=None)
        return ms, me, _min_strat_o3_for_met(ms)

    def _make_hour_fn(smooth_ph: bool, stop_grad_coarse_rev: bool):
        def _hour_step_ctrl(st: State3D, scale: jax.Array, static_pair: tuple[Met3D, Met3D, jax.Array]) -> HourlyStepOutput:
            ms, me, min_strat_h = static_pair
            ms_s = _scale_met_emissions(ms, scale, ctrl_gas_idx, ctrl_nr_idx)
            me_s = _scale_met_emissions(me, scale, ctrl_gas_idx, ctrl_nr_idx)
            return run_3d_hour(
                model.rtab,
                model.ktab,
                st,
                ms_s,
                grid,
                met_end=me_s,
                aero_icbc_check=args.aero_icbc_check,
                n_steps=args.steps_per_hour,
                dt_sec=args.dt_sec,
                ros3_config=ros3_cfg,
                sparse_pattern=model.sparse_lu,
                chem_chunk_size=chem_chunk,
                chem_checkpoint_chunks=ckpt_chunks,
                checkpoint_operators=ckpt_ops,
                vdiff_n_substeps=args.vdiff_n_substeps,
                hadv_n_substeps=args.hadv_n_substeps,
                hadv_cfl=args.hadv_cfl,
                hdiff_n_substeps=args.hdiff_n_substeps,
                aero_map=aero_map if aero_enabled else None,
                enable_aero=aero_enabled,
                aero_chunk_z=aero_chunk,
                aero_checkpoint_chunks=ckpt_chunks,
                volinorg_n_substeps=args.volinorg_n_substeps,
                isorropia_compat=iso_compat,
                volinorg_stop_grad_coarse_rev=stop_grad_coarse_rev,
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
                enable_inline_phot=(ms.phot_met is not None),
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
                aqchem_smooth_ph=smooth_ph,
                kz_per_step=kz_per_step_enabled,
                solar_per_step=solar_per_step_enabled,
                phot_surface_albedo=phot_surface_albedo_enabled,
                phot_o3_column_timing=phot_o3_timing_mode,
                min_strat_o3_frac=min_strat_h,
            )
        return _hour_step_ctrl

    step_smooth = _make_hour_fn(smooth_ph=True, stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev)
    step_exact = _make_hour_fn(smooth_ph=False, stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev)

    def _hour_loss(hr_out: HourlyStepOutput, weight: jax.Array) -> jax.Array:
        return weight * _compute_objective(
            hr_out,
            objective=args.objective,
            o3_idx=o3_idx,
            aero_table=aero_table,
            receptor_mask=receptor_mask,
            objective_gas_idx=objective_gas_idx,
            objective_nr_idx=objective_nr_idx,
        )

    @jax.jit
    def _fwd_hour_smooth(st, u, ms, me, min_strat_h, w):
        hr = step_smooth(st, u, (ms, me, min_strat_h))
        return hr.state_end, _hour_loss(hr, w)

    @jax.jit
    def _fwd_hour_exact(st, u, ms, me, min_strat_h, w):
        hr = step_exact(st, u, (ms, me, min_strat_h))
        return hr.state_end, _hour_loss(hr, w)

    def _eval_forward_vec(u_vec: jax.Array, *, exact_ph: bool = False) -> tuple[float, float]:
        t0 = time.perf_counter()
        st = state0
        u = jnp.asarray(u_vec, dtype=jnp.float64)
        acc = 0.0
        fn = _fwd_hour_exact if exact_ph else _fwd_hour_smooth
        for offset in range(n_hours):
            ms, me, min_strat_h = _load_met_pair(offset)
            st, v = fn(st, u, ms, me, min_strat_h, hour_loss_aux[offset])
            jax.block_until_ready(v)
            acc += float(v)
        return acc, time.perf_counter() - t0

    def _eval_forward(scale_val: float, *, exact_ph: bool = False) -> tuple[float, float]:
        return _eval_forward_vec(jnp.full((n_ctrl,), scale_val, dtype=jnp.float64), exact_ph=exact_ph)

    @jax.jit
    def _ddm_hour(st, st_dot, u, u_dot, ms, me, min_strat_h, w):
        def _f(s_in, u_in):
            hr = step_smooth(s_in, u_in, (ms, me, min_strat_h))
            return hr.state_end, _hour_loss(hr, w)
        return jax.jvp(_f, (st, u), (st_dot, u_dot))

    def _eval_ddm(scale_val: float) -> tuple[float, float, float]:
        t0 = time.perf_counter()
        st = state0
        st_dot = _zero_jvp_tangent(state0)
        u = jnp.full((n_ctrl,), scale_val, dtype=jnp.float64)
        u_dot = jnp.ones((n_ctrl,), dtype=jnp.float64)
        loss_acc = 0.0
        d1_acc = 0.0
        for offset in range(n_hours):
            ms, me, min_strat_h = _load_met_pair(offset)
            (st, v), (st_dot, v_dot) = _ddm_hour(
                st, st_dot, u, u_dot, ms, me, min_strat_h, hour_loss_aux[offset]
            )
            jax.block_until_ready(v_dot)
            loss_acc += float(v)
            d1_acc += float(v_dot)
        return loss_acc, d1_acc, time.perf_counter() - t0

    print(
        format_cmaq_jax_banner(
            f"Sensitivity Verification ({n_hours}h from h={args.start_hour}, grid=({nz},{ny},{nx}))"
        ),
        flush=True,
    )
    print(
        f"Physics      : aero={aero_enabled}, grav_setl={grav_setl_enabled}, "
        f"cldproc={cldproc_enabled}, phot_cld={phot_cloud_optics_enabled}[acm={phot_use_acm_cloud}], "
        f"online_aero_depv={online_aero_depv_enabled}, abflux={abflux_enabled}, "
        f"pvo3={pvo3_enabled}, sfc_hono={sfc_hono_enabled}, "
        f"kz_per_step={kz_per_step_enabled}[{kz_per_step_source}], "
        f"volinorg_stop_grad_coarse_rev={volinorg_stop_grad_coarse_rev}",
        flush=True,
    )

    # 1. Forward baseline & smooth-pH audit
    loss_smooth, t_fwd = _eval_forward(1.0, exact_ph=False)
    smooth_ph_check: dict[str, float] | None = None
    if cldproc_enabled:
        loss_exact, _ = _eval_forward(1.0, exact_ph=True)
        smooth_ph_check = {
            "loss_exact_ph": loss_exact,
            "loss_smooth_ph": loss_smooth,
            "rel_diff": _rel_diff(loss_exact, loss_smooth),
        }
        print(
            f"[smooth_ph] exact={loss_exact:.6f} | smooth={loss_smooth:.6f} | "
            f"rel_diff={smooth_ph_check['rel_diff']:.3e}",
            flush=True,
        )

    # 2. Centered FD 1st-order derivative along direction v = 1
    eps = float(args.fd_eps)
    loss_p, _ = _eval_forward(1.0 + eps, exact_ph=False)
    loss_m, _ = _eval_forward(1.0 - eps, exact_ph=False)
    fd_d1 = (loss_p - loss_m) / (2.0 * eps)

    # 3. 1st-order DDM (jax.jvp)
    loss_ddm, ddm_d1, t_ddm = _eval_ddm(1.0)

    # 4. 1st-order Adjoint (run_hourly_adjoint)
    t0 = time.perf_counter()
    hour_controls = [jnp.ones((n_ctrl,), dtype=jnp.float64) for _ in range(n_hours)]
    adj_res = run_hourly_adjoint(
        step_smooth,
        state0,
        hour_controls,
        n_hours,
        hour_static=_load_met_pair,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hour_loss_aux,
        init_wdep=cldproc_enabled,
    )
    jax.block_until_ready(adj_res.loss)
    t_adj = time.perf_counter() - t0
    adj_by_spc = np.sum(
        np.stack([np.asarray(g, dtype=np.float64) for g in adj_res.hour_grads], axis=0), axis=0
    )
    adj_d1 = float(np.sum(adj_by_spc))

    first_order = {
        "loss": loss_smooth,
        "ddm_d1": ddm_d1,
        "adj_d1": adj_d1,
        "fd_d1": fd_d1,
        "adj_by_species": {s: float(g) for s, g in zip(ctrl_names, adj_by_spc)},
        "rel_diff_ddm_adj": _rel_diff(ddm_d1, adj_d1),
        "rel_diff_ddm_fd": _rel_diff(ddm_d1, fd_d1),
        "rel_diff_adj_fd": _rel_diff(adj_d1, fd_d1),
    }
    print(
        f"[1st-order] DDM={ddm_d1:+.8e} | ADJ={adj_d1:+.8e} | FD={fd_d1:+.8e} | "
        f"rel(DDM,ADJ)={first_order['rel_diff_ddm_adj']:.3e} | "
        f"rel(DDM,FD)={first_order['rel_diff_ddm_fd']:.3e}",
        flush=True,
    )

    timings: dict[str, float] = {"forward_s": t_fwd, "ddm_s": t_ddm, "adjoint_s": t_adj}

    # 4b. Optional side-by-side comparison of volinorg_stop_grad_coarse_rev=True vs. False vs. FD
    coarse_rev_comparison: dict[str, object] | None = None
    if args.compare_coarse_rev_stop_grad and aero_enabled:
        # Diagnostic only: without the stop-gradient the reverse coarse-mode ISORROPIA can blow up.
        # Record whatever happens (including NaN/inf or an exception) instead of failing the step.
        try:
            alt_flag = not volinorg_stop_grad_coarse_rev
            step_alt = _make_hour_fn(smooth_ph=True, stop_grad_coarse_rev=alt_flag)
            t0 = time.perf_counter()
            alt_adj_res = run_hourly_adjoint(
                step_alt,
                state0,
                hour_controls,
                n_hours,
                hour_static=_load_met_pair,
                hour_loss_fn=_hour_loss,
                hour_loss_aux=hour_loss_aux,
                init_wdep=cldproc_enabled,
            )
            jax.block_until_ready(alt_adj_res.loss)
            timings["adjoint_alt_coarse_rev_s"] = time.perf_counter() - t0
            alt_adj_by_spc = np.sum(
                np.stack([np.asarray(g, dtype=np.float64) for g in alt_adj_res.hour_grads], axis=0),
                axis=0,
            )
            if volinorg_stop_grad_coarse_rev:
                adj_sg_true = adj_by_spc
                adj_sg_false = alt_adj_by_spc
            else:
                adj_sg_true = alt_adj_by_spc
                adj_sg_false = adj_by_spc

            fd_by_spc: dict[str, float] = {}
            u_base = np.ones((n_ctrl,), dtype=np.float64)
            for k, s in enumerate(ctrl_names):
                u_p = u_base.copy()
                u_m = u_base.copy()
                u_p[k] += eps
                u_m[k] -= eps
                lp_k, _ = _eval_forward_vec(jnp.asarray(u_p), exact_ph=False)
                lm_k, _ = _eval_forward_vec(jnp.asarray(u_m), exact_ph=False)
                fd_by_spc[s] = (lp_k - lm_k) / (2.0 * eps)

            per_species: dict[str, dict[str, float]] = {}
            for k, s in enumerate(ctrl_names):
                g_true = float(adj_sg_true[k])
                g_false = float(adj_sg_false[k])
                g_fd = float(fd_by_spc[s])
                per_species[s] = {
                    "adj_stop_grad_true": g_true,
                    "adj_stop_grad_false": g_false,
                    "fd": g_fd,
                    "rel_diff_true_vs_fd": _rel_diff(g_true, g_fd),
                    "rel_diff_false_vs_fd": _rel_diff(g_false, g_fd),
                    "rel_diff_true_vs_false": _rel_diff(g_true, g_false),
                }
            tot_true = float(np.sum(adj_sg_true))
            tot_false = float(np.sum(adj_sg_false))
            coarse_rev_comparison = {
                "total_adj_stop_grad_true": tot_true,
                "total_adj_stop_grad_false": tot_false,
                "total_fd": fd_d1,
                "rel_diff_true_vs_fd": _rel_diff(tot_true, fd_d1),
                "rel_diff_false_vs_fd": _rel_diff(tot_false, fd_d1),
                "rel_diff_true_vs_false": _rel_diff(tot_true, tot_false),
                "by_species": per_species,
            }
            print(
                f"[coarse_rev_stop_grad] sum(True)={tot_true:+.8e} | sum(False)={tot_false:+.8e} | "
                f"FD={fd_d1:+.8e} | rel(True,FD)={coarse_rev_comparison['rel_diff_true_vs_fd']:.3e} | "
                f"rel(False,FD)={coarse_rev_comparison['rel_diff_false_vs_fd']:.3e}",
                flush=True,
            )
            for s, rec in per_species.items():
                print(
                    f"  [{s:>6s}] stop_grad=True: {rec['adj_stop_grad_true']:+.6e} "
                    f"(rel vs FD {rec['rel_diff_true_vs_fd']:.2e}) | "
                    f"False: {rec['adj_stop_grad_false']:+.6e} "
                    f"(rel vs FD {rec['rel_diff_false_vs_fd']:.2e}) | FD: {rec['fd']:+.6e}",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            coarse_rev_comparison = {"error": f"{type(exc).__name__}: {exc}"[:2000]}
            print(f"[coarse_rev_stop_grad] comparison failed: {coarse_rev_comparison['error']}", flush=True)

    # 5. 2nd-order HDDM, HVP, and centered FD of DDM
    second_order: dict[str, object] | None = None
    hddm_d2: float | None = None
    if not args.skip_second_order:
        @jax.jit
        def _hddm_hour(st, st_d1, st_d2, st_d12, u, u_d1, ms, me, min_strat_h, w):
            def _f(s_in, u_in):
                hr = step_smooth(s_in, u_in, (ms, me, min_strat_h))
                return hr.state_end, _hour_loss(hr, w)

            def _jvp1(s_in, s_t, u_in, u_t):
                return jax.jvp(_f, (s_in, u_in), (s_t, u_t))

            return jax.jvp(
                _jvp1,
                (st, st_d1, u, u_d1),
                (st_d2, st_d12, u_d1, jnp.zeros_like(u_d1)),
            )

        t0 = time.perf_counter()
        zero_st = _zero_jvp_tangent(state0)
        st, st_d1, st_d2, st_d12 = state0, zero_st, zero_st, zero_st
        u_one = jnp.ones((n_ctrl,), dtype=jnp.float64)
        d2_acc = 0.0
        for offset in range(n_hours):
            ms, me, min_strat_h = _load_met_pair(offset)
            ((st, _), (st_d1, _)), ((st_d2, _), (st_d12, v_d2)) = _hddm_hour(
                st, st_d1, st_d2, st_d12, u_one, u_one, ms, me, min_strat_h, hour_loss_aux[offset]
            )
            jax.block_until_ready(v_d2)
            d2_acc += float(v_d2)
        t_hddm = time.perf_counter() - t0
        hddm_d2 = d2_acc

        t0 = time.perf_counter()
        zero_state_typed = jax.tree_util.tree_map(jnp.zeros_like, state0)
        hour_tangents = [jnp.ones((n_ctrl,), dtype=jnp.float64) for _ in range(n_hours)]
        hvp_res = run_hourly_hvp(
            step_smooth,
            state0,
            zero_state_typed,
            hour_controls,
            hour_tangents,
            n_hours,
            hour_static=_load_met_pair,
            hour_loss_fn=_hour_loss,
            hour_loss_aux=hour_loss_aux,
            init_wdep=cldproc_enabled,
        )
        jax.block_until_ready(hvp_res.loss_dot)
        t_hvp = time.perf_counter() - t0
        hvp_by_spc = np.sum(
            np.stack([np.asarray(h, dtype=np.float64) for h in hvp_res.hour_hvps], axis=0), axis=0
        )
        hvp_d2 = float(np.sum(hvp_by_spc))

        # Centered FD of 1st-order DDM
        _, d1_p, _ = _eval_ddm(1.0 + eps)
        _, d1_m, _ = _eval_ddm(1.0 - eps)
        fd_d2 = (d1_p - d1_m) / (2.0 * eps)

        timings["hddm_s"] = t_hddm
        timings["hvp_s"] = t_hvp
        second_order = {
            "hddm_d2": hddm_d2,
            "hvp_d2": hvp_d2,
            "fd_d2": fd_d2,
            "hvp_by_species": {s: float(h) for s, h in zip(ctrl_names, hvp_by_spc)},
            "rel_diff_hddm_hvp": _rel_diff(hddm_d2, hvp_d2),
            "rel_diff_hddm_fd": _rel_diff(hddm_d2, fd_d2),
            "rel_diff_hvp_fd": _rel_diff(hvp_d2, fd_d2),
        }
        print(
            f"[2nd-order] HDDM={hddm_d2:+.8e} | HVP={hvp_d2:+.8e} | FD(DDM)={fd_d2:+.8e} | "
            f"rel(HDDM,HVP)={second_order['rel_diff_hddm_hvp']:.3e} | "
            f"rel(HDDM,FD)={second_order['rel_diff_hddm_fd']:.3e}",
            flush=True,
        )

    # 6. Optional Taylor-series nonlinear check vs. brute-force forward perturbations
    taylor_checks: list[dict[str, float]] = []
    if args.taylor_deltas.strip():
        for tok in args.taylor_deltas.split(","):
            tok = tok.strip()
            if not tok:
                continue
            delta = float(tok)
            loss_pert, _ = _eval_forward(1.0 + delta, exact_ph=False)
            actual_dj = loss_pert - loss_smooth
            lin_dj = ddm_d1 * delta
            quad_dj = lin_dj + (0.5 * hddm_d2 * delta * delta if hddm_d2 is not None else 0.0)
            entry = {
                "delta": delta,
                "actual_delta_J": actual_dj,
                "linear_ddm_delta_J": lin_dj,
                "quad_hddm_delta_J": quad_dj,
                "linear_abs_err": abs(lin_dj - actual_dj),
                "quad_abs_err": abs(quad_dj - actual_dj),
            }
            taylor_checks.append(entry)
            print(
                f"[Taylor delta={delta:+.2f}] actual={actual_dj:+.6f} | "
                f"DDM={lin_dj:+.6f} (err={entry['linear_abs_err']:.2e}) | "
                f"HDDM={quad_dj:+.6f} (err={entry['quad_abs_err']:.2e})",
                flush=True,
            )

    summary: dict[str, object] = {
        "device": str(jax.devices()[0]),
        "grid_shape": [nz, ny, nx],
        "start_hour": args.start_hour,
        "n_hours": n_hours,
        "ic_start_hour_mismatch": ic_start_hour_mismatch,
        "objective": args.objective,
        "objective_species": args.objective_species,
        "ctrl_species": ctrl_names,
        "aero_enabled": aero_enabled,
        "grav_setl_enabled": grav_setl_enabled,
        "cldproc_enabled": cldproc_enabled,
        "phot_cloud_optics_enabled": phot_cloud_optics_enabled,
        "phot_use_acm_cloud": phot_use_acm_cloud,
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
        "volinorg_stop_grad_coarse_rev": bool(volinorg_stop_grad_coarse_rev),
        "fd_eps": eps,
        "smooth_ph_check": smooth_ph_check,
        "first_order": first_order,
        "coarse_rev_stop_grad_comparison": coarse_rev_comparison,
        "second_order": second_order,
        "taylor_checks": taylor_checks,
        "timings": timings,
        "peak_vram_gb": _peak_vram_gb(),
    }
    out_json = out_dir / "sensitivity_verification.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved sensitivity verification summary -> {out_json}", flush=True)
    return summary


if __name__ == "__main__":
    main()
