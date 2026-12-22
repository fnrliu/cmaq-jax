"""Validation Tests 4 & 5 (§7.4–§7.5): End-to-end CPU twin experiment and no-obs check."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import run_3d_hour, run_hourly_adjoint
from cmaq_jax.inversion.background import build_background_transform
from cmaq_jax.inversion.controls import (
    ControlLayout,
    build_time_block_matrix,
    resolve_species_groups,
    scale_met_emissions_by_groups,
)
from cmaq_jax.inversion.fourdvar import InversionConfig, run_4dvar
from cmaq_jax.obs.batch import ObsBatch, ObsHourMeta, pad_obs_batch
from cmaq_jax.obs.cost import make_obs_hour_loss
from cmaq_jax.obs.grid_map import LCCProjection
from cmaq_jax.obs.operators import apply_operator
from cmaq_jax.obs.readers.tropomi import TROPOMINO2Pixels, build_tropomi_no2_hour_operator
from cmaq_jax.obs.vertical import compute_interface_pressures, compute_layer_air_mass
from cmaq_jax.solvers.ros3 import ROS3Config

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "_tsm_4dvar_twin", Path(__file__).with_name("test_streaming_and_memory.py")
)
_tsm = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(_tsm)  # type: ignore[union-attr]


def _smooth_truth_field(ny: int, nx: int) -> np.ndarray:
    """Build a smooth 2D truth NOx scale field: ~1.5 in west half, ~0.7 in east half."""
    raw = np.where(np.arange(nx)[None, :] < nx // 2, 1.5, 0.7).astype(np.float64)
    raw = np.broadcast_to(raw, (ny, nx)).copy()
    # Gentle 3-point smoothing along x + mild y gradient so field is smooth in 2D
    smoothed = raw.copy()
    for i in range(nx):
        lo = max(0, i - 1)
        hi = min(nx, i + 2)
        smoothed[:, i] = np.mean(raw[:, lo:hi], axis=1)
    y_mod = np.linspace(-0.04, 0.04, ny, dtype=np.float64)[:, None]
    return np.clip(smoothed + y_mod, 0.65, 1.55)


def _build_template_obs_operators(
    *,
    met0,
    no2_idx: int,
    ny: int,
    nx: int,
    dx_m: float,
    dy_m: float,
    n_hours: int,
):
    """Build surface NO2 site + TROPOMI NO2 footprint operators over the 4x4 grid."""
    proj = LCCProjection(
        p_alp=33.0,
        p_bet=45.0,
        p_gam=-97.0,
        xcent=-97.0,
        ycent=40.0,
        xorig=792_000.0,
        yorig=-1_080_000.0,
        xcell=dx_m,
        ycell=dy_m,
        ny=ny,
        nx=nx,
    )
    air_mass_3d = compute_layer_air_mass(
        np.asarray(met0.zf, dtype=np.float64), np.asarray(met0.airdens, dtype=np.float64)
    )
    p_edges_3d = compute_interface_pressures(air_mass_3d, vgtop=5_000.0)
    psfc_mean = float(np.mean(p_edges_3d[0]))
    ret_edges = np.linspace(psfc_mean, 5_000.0, 5)
    tm5_a = np.stack([ret_edges[:-1], ret_edges[1:]], axis=1)
    tm5_b = np.zeros_like(tm5_a)

    # Footprint pixels centered on each grid cell with a 0.8-cell footprint box
    # (16 pixels/hour so every cell in the 4x4 domain is observed)
    n_pix = ny * nx
    lat_c = np.zeros((n_pix, 4), dtype=np.float64)
    lon_c = np.zeros((n_pix, 4), dtype=np.float64)
    lat_m = np.zeros((n_pix,), dtype=np.float64)
    lon_m = np.zeros((n_pix,), dtype=np.float64)
    cell_j_sat = np.zeros((n_pix,), dtype=np.int32)
    cell_i_sat = np.zeros((n_pix,), dtype=np.int32)
    p_idx = 0
    for j in range(ny):
        for i in range(nx):
            xc = proj.xorig + (i + 0.5) * proj.xcell
            yc = proj.yorig + (j + 0.5) * proj.ycell
            half_x = 0.4 * proj.xcell
            half_y = 0.4 * proj.ycell
            xs = np.array([xc - half_x, xc + half_x, xc + half_x, xc - half_x])
            ys = np.array([yc - half_y, yc - half_y, yc + half_y, yc + half_y])
            la, lo = proj.xy_to_latlon(xs, ys)
            lm, lom = proj.xy_to_latlon(xc, yc)
            lat_c[p_idx] = la
            lon_c[p_idx] = lo
            lat_m[p_idx] = float(lm)
            lon_m[p_idx] = float(lom)
            cell_j_sat[p_idx] = j
            cell_i_sat[p_idx] = i
            p_idx += 1

    # Surface NO2 monitors at two cells: (j=1, i=0) in west half and (j=2, i=3) in east half
    sfc_sites = [(1, 0, "SITE_W"), (2, 3, "SITE_E")]
    sfc_flat = np.array([j * nx + i for j, i, _ in sfc_sites], dtype=np.int32)
    sfc_lat = np.array(
        [float(proj.xy_to_latlon(proj.xorig + (i + 0.5) * proj.xcell, proj.yorig + (j + 0.5) * proj.ycell)[0]) for j, i, _ in sfc_sites],
        dtype=np.float64,
    )
    sfc_lon = np.array(
        [float(proj.xy_to_latlon(proj.xorig + (i + 0.5) * proj.xcell, proj.yorig + (j + 0.5) * proj.ycell)[1]) for j, i, _ in sfc_sites],
        dtype=np.float64,
    )

    t0_epoch = datetime(2022, 7, 1, 17, 0, 0, tzinfo=timezone.utc).timestamp()

    hour_templates = []
    for h in range(n_hours):
        t_h = t0_epoch + 3600.0 * h
        b_sfc, m_sfc = pad_obs_batch(
            y=np.ones((len(sfc_sites),), dtype=np.float64),
            sigma=np.ones((len(sfc_sites),), dtype=np.float64),
            row=np.arange(len(sfc_sites), dtype=np.int32),
            flat_idx=sfc_flat,
            w=np.full((len(sfc_sites),), 1000.0, dtype=np.float64),  # ppmV -> ppbV
            n_obs_max=len(sfc_sites),
            n_nnz_max=len(sfc_sites),
            product="surface_aqs_NO2",
            species_index=no2_idx,
            field_source="aconc",
            operator_kind="point",
            units="ppbV",
            lat=sfc_lat,
            lon=sfc_lon,
            time_utc=np.full((len(sfc_sites),), t_h, dtype=np.float64),
            cell_j=np.array([j for j, _, _ in sfc_sites], dtype=np.int32),
            cell_i=np.array([i for _, i, _ in sfc_sites], dtype=np.int32),
            site_id=[sid for _, _, sid in sfc_sites],
            is_surface=True,
        )

        pix = TROPOMINO2Pixels(
            y=np.full((n_pix,), 1.0e-4, dtype=np.float64),
            precision=np.full((n_pix,), 1.0e-5, dtype=np.float64),
            ak_total=np.broadcast_to(np.array([[0.5, 0.65, 0.75, 0.85]]), (n_pix, 4)).copy(),
            amf_trop=np.full((n_pix,), 1.2, dtype=np.float64),
            amf_total=np.full((n_pix,), 1.8, dtype=np.float64),
            tropopause_idx=np.full((n_pix,), 3, dtype=np.int32),
            tm5_a=tm5_a,
            tm5_b=tm5_b,
            surface_pressure=np.full((n_pix,), psfc_mean, dtype=np.float64),
            qa_value=np.full((n_pix,), 0.95, dtype=np.float64),
            lat=lat_m,
            lon=lon_m,
            lat_corners=lat_c,
            lon_corners=lon_c,
            time_utc=np.full((n_pix,), t_h, dtype=np.float64),
        )
        op_sat = build_tropomi_no2_hour_operator(
            pix,
            proj=proj,
            air_mass_3d=air_mass_3d,
            p_edges_3d=p_edges_3d,
            no2_species_idx=no2_idx,
            footprint="subsample",
            subsample_n=3,
            boundary_cells=0,
            superobs=False,
        )
        b_sat, m_sat = pad_obs_batch(
            y=op_sat["y"],
            sigma=op_sat["sigma"],
            row=op_sat["row"],
            flat_idx=op_sat["flat_idx"],
            w=op_sat["w"],
            n_obs_max=int(op_sat["y"].size),
            n_nnz_max=max(1, int(op_sat["row"].size)),
            product="tropomi_no2",
            species_index=no2_idx,
            field_source="aconc",
            operator_kind="linear",
            units="mol m^-2",
            lat=op_sat["lat"],
            lon=op_sat["lon"],
            time_utc=op_sat["time_utc"],
            cell_j=cell_j_sat,
            cell_i=cell_i_sat,
            is_surface=False,
        )
        hour_templates.append(((b_sfc, b_sat), (m_sfc, m_sat)))

    return hour_templates


@pytest.fixture(scope="module")
def twin_setup():
    """Shared small 3D ROS3 setup + truth forward trajectory for Validation Tests 4 & 5."""
    model = CB6r5Model.from_def()
    amap = build_aero_mech_map(model.mech)
    nz, ny, nx = 3, 4, 4
    state0_full, met0, grid = _tsm._make_small_3d_problem(model, amap, nz=nz, ny=ny, nx=nx)
    state0 = dataclasses.replace(
        state0_full, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None
    )
    spc = model.mech.species_index

    # Give clear NO and NO2 surface emissions across all 4x4 cells so NOx scaling is strongly observable
    emis0 = np.asarray(met0.emis, dtype=np.float64).copy()
    yy = np.linspace(0.9, 1.1, ny)[:, None]
    xx = np.linspace(0.9, 1.1, nx)[None, :]
    emis0[:, :, spc["NO"]] = 8.0e-6 * yy * xx
    emis0[:, :, spc["NO2"]] = 3.0e-6 * yy * xx
    met_h0 = dataclasses.replace(met0, emis=jnp.asarray(emis0))
    met_h1 = dataclasses.replace(met_h0, emis=met_h0.emis * 1.05)
    mets = [met_h0, met_h1]
    n_hours = len(mets)

    group_spec = resolve_species_groups(
        {"NOX": ["NO", "NO2"]},
        gas_species_index=spc,
        nr_species_index=amap.nr_index,
        aero_species=amap.aero_table.species,
        aero_enabled=False,
    )
    T, block_labels = build_time_block_matrix(n_hours, "window")
    layout = ControlLayout(
        group_spec=group_spec,
        T=T,
        block_labels=block_labels,
        spatial=True,
        ny=ny,
        nx=nx,
    )

    ros3_cfg = ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=128)
    common_kw = dict(
        n_steps=1,
        dt_sec=1800.0,
        splitting="sequential",
        ros3_config=ros3_cfg,
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        enable_aero=False,
        return_ros3_diagnostics=True,
        track_ros3_clamped_mass=False,
    )

    def hour_step(st, scale, met_h):
        met_s = scale_met_emissions_by_groups(met_h, scale, group_spec)
        return run_3d_hour(model.rtab, model.ktab, st, met_s, grid, **common_kw)

    # Truth NOx scale field: (1, ny, nx, 1)
    s_true_2d = _smooth_truth_field(ny, nx)
    s_true = s_true_2d[None, :, :, None]
    s_true_hours = [jnp.asarray(s_true[0], dtype=jnp.float64) for _ in range(n_hours)]

    hour_templates = _build_template_obs_operators(
        met0=met_h0,
        no2_idx=spc["NO2"],
        ny=ny,
        nx=nx,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
        n_hours=n_hours,
    )

    # Run truth forward once and sample through the exact observation operators
    fwd_jit = jax.jit(hour_step)
    truth_h_per_hour: list[tuple[np.ndarray, np.ndarray]] = []
    st = state0
    for h in range(n_hours):
        out_h = fwd_jit(st, s_true_hours[h], mets[h])
        b_sfc_t, b_sat_t = hour_templates[h][0]
        h_sfc = np.asarray(apply_operator(out_h, b_sfc_t), dtype=np.float64)
        h_sat = np.asarray(apply_operator(out_h, b_sat_t), dtype=np.float64)
        truth_h_per_hour.append((h_sfc, h_sat))
        st = out_h.state_end

    def make_obs_dataset(*, noisy: bool, rel_sigma_sfc: float = 0.06, rel_sigma_sat: float = 0.06, seed: int = 2026):
        rng = np.random.default_rng(seed)
        batches_all: list[tuple[ObsBatch, ObsBatch]] = []
        metas_all: list[tuple[ObsHourMeta, ObsHourMeta]] = []
        for h in range(n_hours):
            (b_sfc_t, b_sat_t), (m_sfc, m_sat) = hour_templates[h]
            h_sfc, h_sat = truth_h_per_hour[h]
            sig_sfc = np.maximum(0.5, rel_sigma_sfc * np.abs(h_sfc))
            sig_sat = np.maximum(1.0e-6, rel_sigma_sat * np.abs(h_sat))
            y_sfc = h_sfc + (rng.normal(0.0, sig_sfc) if noisy else 0.0)
            y_sat = h_sat + (rng.normal(0.0, sig_sat) if noisy else 0.0)
            b_sfc = dataclasses.replace(
                b_sfc_t,
                y=jnp.asarray(y_sfc, dtype=jnp.float64),
                sigma=jnp.asarray(sig_sfc, dtype=jnp.float64),
            )
            b_sat = dataclasses.replace(
                b_sat_t,
                y=jnp.asarray(y_sat, dtype=jnp.float64),
                sigma=jnp.asarray(sig_sat, dtype=jnp.float64),
            )
            batches_all.append((b_sfc, b_sat))
            metas_all.append((m_sfc, m_sat))
        return batches_all, metas_all

    return {
        "model": model,
        "state0": state0,
        "mets": mets,
        "grid": grid,
        "n_hours": n_hours,
        "group_spec": group_spec,
        "layout": layout,
        "hour_step": hour_step,
        "s_true": s_true,
        "s_true_2d": s_true_2d,
        "make_obs_dataset": make_obs_dataset,
        "ros3_cfg": ros3_cfg,
    }


def test_4a_twin_noisy_with_background_resume_and_outputs(twin_setup, tmp_path: Path) -> None:
    """Validation Test 4a (§7.4): Noisy twin experiment reduces J monotonically and beats prior RMS."""
    layout = twin_setup["layout"]
    grid = twin_setup["grid"]
    s_true_2d = twin_setup["s_true_2d"]
    obs_batches, obs_metas = twin_setup["make_obs_dataset"](noisy=True, seed=2026)

    bg = build_background_transform(
        n_blocks=layout.n_blocks,
        group_names=layout.group_spec.group_names,
        spatial=True,
        ny=layout.ny,
        nx=layout.nx,
        prior_rel_error=0.5,
        correlation="exponential",
        length_scale_km=24.0,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
    )

    inv_dir = tmp_path / "twin_noisy"
    cfg = InversionConfig(
        inversion_dir=inv_dir,
        controls={"NOX": ("NO", "NO2")},
        spatial=True,
        time_blocks="window",
        prior_rel_error=0.5,
        correlation="exponential",
        length_scale_km=24.0,
        max_iter=12,
        gtol_rel=1.0e-2,
        ftol_rel=1.0e-4,
        lbfgs_memory=8,
        resume=False,
        allow_ros3_unfinished=False,
        plots=True,
    )

    res = run_4dvar(
        hour_step_fn=twin_setup["hour_step"],
        state0=twin_setup["state0"],
        n_hours=twin_setup["n_hours"],
        hour_static=twin_setup["mets"],
        hour_obs_batches=obs_batches,
        hour_obs_metas=obs_metas,
        layout=layout,
        background=bg,
        config=cfg,
        provenance={
            "ros3": {
                "rtol": twin_setup["ros3_cfg"].rtol,
                "atol": twin_setup["ros3_cfg"].atol,
                "ros3_dt_min": twin_setup["ros3_cfg"].dt_min,
                "ros3_max_steps": twin_setup["ros3_cfg"].max_steps,
            }
        },
        verbose=True,
    )

    # 1. Monotonic decrease of J over accepted iterations
    acc_costs = [rec["J"] for rec in res.iterations if rec["accepted"]]
    assert len(acc_costs) >= 2
    assert all(acc_costs[i + 1] <= acc_costs[i] + 1.0e-12 for i in range(len(acc_costs) - 1))
    assert acc_costs[-1] < acc_costs[0]

    # 2. Posterior s closer to truth than prior in RMS
    s_prior_2d = res.prior_scale[0, :, :, 0]
    s_post_2d = res.posterior_scale[0, :, :, 0]
    rms_prior = float(np.sqrt(np.mean((s_prior_2d - s_true_2d) ** 2)))
    rms_post = float(np.sqrt(np.mean((s_post_2d - s_true_2d) ** 2)))
    print(
        f"\n[Test 4a Noisy Twin] RMS prior={rms_prior:.4f} -> posterior={rms_post:.4f} | "
        f"iters={res.n_iterations}, evals={res.n_evaluations}, "
        f"mean_eval={res.mean_eval_wall_s:.3f}s, stop={res.stop_reason}"
    )
    assert rms_post < 0.5 * rms_prior

    # 3. Bookkeeping, outputs, before/after obs diagnostics, and figures (§4 & §5)
    assert (inv_dir / "inversion_summary.json").is_file()
    assert (inv_dir / "posterior_scale.npz").is_file()
    assert (inv_dir / "obs_summary_prior.json").is_file()
    assert (inv_dir / "obs_summary_posterior.json").is_file()
    assert (inv_dir / "eval_0000.npz").is_file()
    assert (inv_dir / "iter_0000.json").is_file()
    assert (inv_dir / "iter_0000_lbfgs.npz").is_file()
    assert (inv_dir / "ckpt" / "fwd_state_h0000.npz").is_file()

    assert res.obs_summary_prior is not None and res.obs_summary_posterior is not None
    assert res.obs_summary_posterior["total_cost"] < res.obs_summary_prior["total_cost"]
    for prod in ("surface_aqs_NO2", "tropomi_no2"):
        assert prod in res.obs_summary_prior["products"]
        assert prod in res.obs_summary_posterior["products"]
        assert (
            res.obs_summary_posterior["products"][prod]["rmse"]
            < res.obs_summary_prior["products"][prod]["rmse"]
        )

    # Check figures were generated
    assert (inv_dir / "figures" / "cost_history.png").is_file()
    assert (inv_dir / "figures" / "posterior_scale_NOX.png").is_file()
    assert (inv_dir / "figures" / "obs_diff_tropomi_no2.png").is_file()

    # 4. Verify disk resume reproduces the uninterrupted path
    res_dir = tmp_path / "twin_resumed"
    cfg_p1 = dataclasses.replace(cfg, inversion_dir=res_dir, max_iter=2, plots=False, resume=False)
    res_p1 = run_4dvar(
        hour_step_fn=twin_setup["hour_step"],
        state0=twin_setup["state0"],
        n_hours=twin_setup["n_hours"],
        hour_static=twin_setup["mets"],
        hour_obs_batches=obs_batches,
        hour_obs_metas=obs_metas,
        layout=layout,
        background=bg,
        config=cfg_p1,
        verbose=False,
    )
    assert res_p1.n_iterations == 2
    cfg_p2 = dataclasses.replace(cfg, inversion_dir=res_dir, max_iter=cfg.max_iter, plots=False, resume=True)
    res_p2 = run_4dvar(
        hour_step_fn=twin_setup["hour_step"],
        state0=twin_setup["state0"],
        n_hours=twin_setup["n_hours"],
        hour_static=twin_setup["mets"],
        hour_obs_batches=obs_batches,
        hour_obs_metas=obs_metas,
        layout=layout,
        background=bg,
        config=cfg_p2,
        verbose=False,
    )
    assert res_p2.stop_reason == res.stop_reason
    assert res_p2.n_iterations == res.n_iterations
    assert res_p2.n_evaluations == res.n_evaluations
    np.testing.assert_allclose(res_p2.posterior_scale, res.posterior_scale, rtol=1.0e-12, atol=1.0e-12)


def test_4b_twin_noiseless_weak_b_recovers_truth_within_5pct(twin_setup, tmp_path: Path) -> None:
    """Validation Test 4b (§7.4): With noise off and B weakened, truth is recovered within 5%."""
    layout = twin_setup["layout"]
    grid = twin_setup["grid"]
    s_true_2d = twin_setup["s_true_2d"]
    obs_batches, obs_metas = twin_setup["make_obs_dataset"](
        noisy=False, rel_sigma_sfc=0.05, rel_sigma_sat=0.05
    )

    # Weakened background: large prior_rel_error (sigma_b = ln(1 + 10) ≈ 2.40), no spatial smoothing bias
    bg_weak = build_background_transform(
        n_blocks=layout.n_blocks,
        group_names=layout.group_spec.group_names,
        spatial=True,
        ny=layout.ny,
        nx=layout.nx,
        prior_rel_error=10.0,
        correlation="none",
        length_scale_km=0.0,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
    )

    inv_dir = tmp_path / "twin_noiseless_weak_b"
    cfg = InversionConfig(
        inversion_dir=inv_dir,
        controls={"NOX": ("NO", "NO2")},
        spatial=True,
        time_blocks="window",
        prior_rel_error=10.0,
        correlation="none",
        length_scale_km=0.0,
        max_iter=20,
        gtol_rel=1.0e-4,
        ftol_rel=1.0e-7,
        lbfgs_memory=10,
        resume=False,
        allow_ros3_unfinished=False,
        plots=False,
    )

    res = run_4dvar(
        hour_step_fn=twin_setup["hour_step"],
        state0=twin_setup["state0"],
        n_hours=twin_setup["n_hours"],
        hour_static=twin_setup["mets"],
        hour_obs_batches=obs_batches,
        hour_obs_metas=obs_metas,
        layout=layout,
        background=bg_weak,
        config=cfg,
        verbose=True,
    )

    acc_costs = [rec["J"] for rec in res.iterations if rec["accepted"]]
    assert all(acc_costs[i + 1] <= acc_costs[i] + 1.0e-12 for i in range(len(acc_costs) - 1))

    s_post_2d = res.posterior_scale[0, :, :, 0]
    rel_rms = float(np.sqrt(np.mean(((s_post_2d - s_true_2d) / s_true_2d) ** 2)))
    max_rel_err = float(np.max(np.abs(s_post_2d - s_true_2d) / s_true_2d))
    print(
        f"\n[Test 4b Noiseless Weak-B Twin] rel_RMS={100.0 * rel_rms:.2f}%, "
        f"max_rel_err={100.0 * max_rel_err:.2f}% | iters={res.n_iterations}, "
        f"evals={res.n_evaluations}, mean_eval={res.mean_eval_wall_s:.3f}s, stop={res.stop_reason}"
    )
    assert rel_rms < 0.05
    assert max_rel_err < 0.05


def test_5_no_observation_check(twin_setup, tmp_path: Path) -> None:
    """Validation Test 5 (§7.5): With all observations masked out, J_obs=0, grad is pure B, stays at prior."""
    layout = twin_setup["layout"]
    grid = twin_setup["grid"]
    obs_batches_raw, obs_metas = twin_setup["make_obs_dataset"](noisy=False)

    # Mask out every single observation in every product and hour
    masked_batches = []
    for b_sfc, b_sat in obs_batches_raw:
        masked_batches.append(
            (
                dataclasses.replace(b_sfc, mask=jnp.zeros_like(b_sfc.mask, dtype=jnp.bool_)),
                dataclasses.replace(b_sat, mask=jnp.zeros_like(b_sat.mask, dtype=jnp.bool_)),
            )
        )

    bg = build_background_transform(
        n_blocks=layout.n_blocks,
        group_names=layout.group_spec.group_names,
        spatial=True,
        ny=layout.ny,
        nx=layout.nx,
        prior_rel_error=0.5,
        correlation="exponential",
        length_scale_km=24.0,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
    )

    # 1. Starting from prior (v = 0): J_obs == 0, J == 0, stays at prior (s == 1) in 0 steps
    cfg = InversionConfig(
        inversion_dir=tmp_path / "no_obs_prior",
        controls={"NOX": ("NO", "NO2")},
        spatial=True,
        time_blocks="window",
        prior_rel_error=0.5,
        correlation="exponential",
        length_scale_km=24.0,
        max_iter=5,
        resume=False,
        plots=False,
    )
    res_prior = run_4dvar(
        hour_step_fn=twin_setup["hour_step"],
        state0=twin_setup["state0"],
        n_hours=twin_setup["n_hours"],
        hour_static=twin_setup["mets"],
        hour_obs_batches=masked_batches,
        hour_obs_metas=obs_metas,
        layout=layout,
        background=bg,
        config=cfg,
        verbose=False,
    )
    assert res_prior.converged
    assert res_prior.n_iterations == 0
    assert res_prior.n_evaluations == 1
    assert res_prior.iterations[0]["J_obs"] == 0.0
    assert res_prior.iterations[0]["J_b"] == 0.0
    assert res_prior.iterations[0]["grad_norm"] == 0.0
    np.testing.assert_array_equal(res_prior.posterior_scale, 1.0)

    # 2. At a non-zero control v_probe: J_obs == 0 and gradient is pure background (dJ/dv == v_probe)
    rng = np.random.default_rng(77)
    v_probe = rng.uniform(-0.3, 0.3, size=(bg.size,))
    u_probe = bg.v_to_u(v_probe)
    s_hours, _ = layout.u_to_hour_scales(u_probe)
    adj = run_hourly_adjoint(
        twin_setup["hour_step"],
        twin_setup["state0"],
        s_hours,
        n_hours=twin_setup["n_hours"],
        hour_static=twin_setup["mets"],
        hour_loss_fn=make_obs_hour_loss(),
        hour_loss_aux=masked_batches,
        jit_hour=True,
    )
    assert float(adj.loss) == 0.0
    g_u = layout.pullback_hour_grads(u_probe, adj.hour_grads)
    np.testing.assert_array_equal(g_u, 0.0)
    g_v = bg.total_grad_v(v_probe, g_u)
    np.testing.assert_allclose(g_v, v_probe, rtol=1.0e-14, atol=1.0e-14)


def test_4dvar_bundled_configs_and_ebi_rejection(tmp_path: Path) -> None:
    """Bundled 12SE1 4D-Var YAMLs validate cleanly; unknown keys and EBI are rejected."""
    spec = importlib.util.spec_from_file_location("run_4dvar_test", REPO_ROOT / "scripts" / "run_4dvar.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for rel in ("configs/4dvar_12se1_twin.yaml", "configs/4dvar_12se1_tropomi.yaml"):
        cfg_path, rargs, icfg, _ = mod._parse_4dvar_config([str(REPO_ROOT / rel)])
        assert cfg_path.is_file()
        assert rargs.chem_solver == "ros3"
        assert rargs.hours == 24
        assert rargs.observations is not None
        assert icfg.controls == {"NOX": ("NO", "NO2", "HONO")}
        assert icfg.spatial is True

    # Unknown key in inversion block is rejected
    with pytest.raises(ValueError, match="Unknown key"):
        InversionConfig.from_mapping(
            {"inversion_dir": "./out", "controls": {"NOX": ["NO"]}, "bad_key": 123}
        )

    # EBI solver is rejected in run_4dvar.py
    bad_ebi = tmp_path / "bad_ebi.yaml"
    bad_ebi.write_text(
        json.dumps(
            {
                "run": {"bundle_dir": str(tmp_path / "b"), "chem_solver": "ebi", "hours": 1},
                "observations": {"obs_bundle_dir": str(tmp_path / "o")},
                "inversion": {"inversion_dir": str(tmp_path / "inv"), "controls": {"NOX": ["NO"]}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ros3"):
        mod.main([str(bad_ebi)])
