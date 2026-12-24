"""Validation Tests 4 & 5 (§7.4–§7.5): End-to-end CPU twin experiment (NOX_LOW + NOX_LIGHTNING) and no-obs check."""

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
from cmaq_jax.driver_3d import Grid3D, run_3d_hour, run_hourly_adjoint
from cmaq_jax.inversion.background import build_background_transform
from cmaq_jax.inversion.controls import (
    ControlLayout,
    build_time_block_matrix,
    compute_active_emission_mask,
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


def _smooth_truth_field(
    ny: int,
    nx: int,
    *,
    orientation: str = "east_west",
    scale_a: float = 1.5,
    scale_b: float = 0.7,
) -> np.ndarray:
    """Build a smooth 2D truth NOx scale field (~scale_a in one half, ~scale_b in the other)."""
    if orientation == "east_west":
        raw = np.where(np.arange(nx)[None, :] < nx // 2, scale_a, scale_b).astype(np.float64)
        raw = np.broadcast_to(raw, (ny, nx)).copy()
        smoothed = raw.copy()
        for i in range(nx):
            lo, hi = max(0, i - 1), min(nx, i + 2)
            smoothed[:, i] = np.mean(raw[:, lo:hi], axis=1)
        mod = np.linspace(-0.04, 0.04, ny, dtype=np.float64)[:, None]
    else:
        raw = np.where(np.arange(ny)[:, None] < ny // 2, scale_a, scale_b).astype(np.float64)
        raw = np.broadcast_to(raw, (ny, nx)).copy()
        smoothed = raw.copy()
        for j in range(ny):
            lo, hi = max(0, j - 1), min(ny, j + 2)
            smoothed[j, :] = np.mean(raw[lo:hi, :], axis=0)
        mod = np.linspace(-0.04, 0.04, nx, dtype=np.float64)[None, :]
    lo_c = min(scale_a, scale_b) - 0.05
    hi_c = max(scale_a, scale_b) + 0.05
    return np.clip(smoothed + mod, lo_c, hi_c)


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
    """Build TROPOMI NO2 (assimilated) + surface AQS NO2 (evaluate_only) operators over 4x4 grid."""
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

    # Surface NO2 monitors (evaluate_only=True — included in diagnostics, excluded from J_obs)
    sfc_sites = [(1, 0, "SITE_W"), (2, 3, "SITE_E")]
    sfc_flat = np.array([j * nx + i for j, i, _ in sfc_sites], dtype=np.int32)
    sfc_lat = np.array(
        [
            float(proj.xy_to_latlon(proj.xorig + (i + 0.5) * proj.xcell, proj.yorig + (j + 0.5) * proj.ycell)[0])
            for j, i, _ in sfc_sites
        ],
        dtype=np.float64,
    )
    sfc_lon = np.array(
        [
            float(proj.xy_to_latlon(proj.xorig + (i + 0.5) * proj.xcell, proj.yorig + (j + 0.5) * proj.ycell)[1])
            for j, i, _ in sfc_sites
        ],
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
            w=np.full((len(sfc_sites),), 1000.0, dtype=np.float64),
            n_obs_max=len(sfc_sites),
            n_nnz_max=len(sfc_sites),
            product="surface_aqs_NO2",
            species_index=no2_idx,
            field_source="aconc",
            operator_kind="point",
            evaluate_only=True,
            units="ppbV",
            lat=sfc_lat,
            lon=sfc_lon,
            time_utc=np.full((len(sfc_sites),), t_h, dtype=np.float64),
            cell_j=np.array([j for j, _, _ in sfc_sites], dtype=np.int32),
            cell_i=np.array([i for _, i, _ in sfc_sites], dtype=np.int32),
            site_id=[sid for _, _, sid in sfc_sites],
            is_surface=True,
        )

        # Averaging kernel increasing with altitude (realistic TROPOMI upper-trop sensitivity)
        pix = TROPOMINO2Pixels(
            y=np.full((n_pix,), 1.0e-4, dtype=np.float64),
            precision=np.full((n_pix,), 1.0e-5, dtype=np.float64),
            ak_total=np.broadcast_to(np.array([[0.55, 0.70, 0.95, 1.20]]), (n_pix, 4)).copy(),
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
            evaluate_only=False,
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
    """Shared small 3D ROS3 setup with height-split NOX_LOW (<4 km) + NOX_LIGHTNING (>=4 km)."""
    model = CB6r5Model.from_def()
    amap = build_aero_mech_map(model.mech)
    nz, ny, nx = 4, 4, 4
    state0_full, met0, grid_base = _tsm._make_small_3d_problem(model, amap, nz=nz, ny=ny, nx=nx)
    state0 = dataclasses.replace(
        state0_full, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None
    )
    spc = model.mech.species_index

    # 4 vertical layers spanning below & above 4 km:
    #   zf = [1000, 3000, 6000, 10000] m  ->  zh = [500, 2000, 4500, 8000] m
    #   Layers 0, 1: zh < 4000 m (NOX_LOW); Layers 2, 3: zh >= 4000 m (NOX_LIGHTNING)
    zf_1d = np.array([1000.0, 3000.0, 6000.0, 10000.0], dtype=np.float64)
    zh_1d = np.array([500.0, 2000.0, 4500.0, 8000.0], dtype=np.float64)
    x3face = 1.0 - np.concatenate([[0.0], zf_1d]) / zf_1d[-1]
    zf_3d = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh_3d = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()
    grid = Grid3D(dx1=grid_base.dx1, dx2=grid_base.dx2, x3face=jnp.asarray(x3face))

    # Realistic pressure & air density profile across 0..10 km
    temp_np = np.asarray(met0.temp, dtype=np.float64)
    pres_3d = np.broadcast_to(np.exp(-zh_1d / 8500.0)[:, None, None], (nz, ny, nx)).copy()
    rho_3d = pres_3d * 1.225 * (288.0 / temp_np)
    rhoj_3d = rho_3d * zf_1d[-1]

    # 4D emissions:
    #   Hour 0: NOX_LOW active below 4 km (layer 0), NOX_LIGHTNING quiet
    #   Hour 1: NOX_LOW active below 4 km + convective NOX_LIGHTNING active above 4 km (layer 2)
    # This gives TROPOMI NO2 alone full-rank identifiability of BOTH groups across the 2h window.
    yy = np.linspace(0.9, 1.1, ny)[:, None]
    xx = np.linspace(0.9, 1.1, nx)[None, :]

    emis_h0 = np.zeros((nz, ny, nx, model.mech.n_species), dtype=np.float64)
    emis_h0[0, :, :, spc["NO"]] = 1.2e-5 * yy * xx
    emis_h0[0, :, :, spc["NO2"]] = 4.5e-6 * yy * xx

    emis_h1 = emis_h0.copy()
    emis_h1[0] *= 1.05
    # Lightning NO in layer 2 (zh = 4500 m >= 4 km) across active convective cells;
    # leave cell (0, 3) at 1e-13 (< 1e-6 * max) to exercise zero_emission_rel_threshold=1e-6.
    emis_h1[2, :, :, spc["NO"]] = 3.5e-5 * yy * xx
    emis_h1[2, 0, 3, spc["NO"]] = 1.0e-13

    met_base = dataclasses.replace(
        met0,
        zf=jnp.asarray(zf_3d),
        zh=jnp.asarray(zh_3d),
        pres=jnp.asarray(pres_3d),
        airdens=jnp.asarray(rho_3d),
        rhoj=jnp.asarray(rhoj_3d),
    )
    met_h0 = dataclasses.replace(met_base, emis=jnp.asarray(emis_h0))
    met_h1 = dataclasses.replace(met_base, emis=jnp.asarray(emis_h1))
    mets = [met_h0, met_h1]
    n_hours = len(mets)

    controls_cfg = {
        "NOX_LOW": {"species": ["NO", "NO2", "HONO"], "z_max_km": 4.0},
        "NOX_LIGHTNING": {"species": ["NO"], "z_min_km": 4.0},
    }
    group_spec = resolve_species_groups(
        controls_cfg,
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
    active_mask = compute_active_emission_mask(mets, group_spec, rel_threshold=1.0e-6)
    assert bool(np.all(active_mask[:, :, 0]))       # all NOX_LOW cells active
    assert not bool(active_mask[0, 3, 1])           # trace cell < 1e-6 * max fixed
    assert int(np.sum(active_mask[:, :, 1])) == 15  # remaining 15 lightning cells active

    ros3_cfg = ROS3Config(rtol=1.0e-5, atol=1.0e-10, dt_min=1.0e-15, max_steps=128)
    common_kw = dict(
        n_steps=2,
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

    # Distinct smooth truth fields for BOTH NOX_LOW and NOX_LIGHTNING: (1, ny, nx, 2)
    s_true_low = _smooth_truth_field(ny, nx, orientation="east_west", scale_a=1.5, scale_b=0.7)
    s_true_ltng = _smooth_truth_field(ny, nx, orientation="north_south", scale_a=1.4, scale_b=0.6)
    # Fixed inactive lightning cell stays at prior 1.0 in truth as well
    s_true_ltng_eff = np.where(active_mask[:, :, 1], s_true_ltng, 1.0)
    s_true = np.stack([s_true_low, s_true_ltng_eff], axis=-1)[None, :, :, :]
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

    def make_obs_dataset(
        *,
        noisy: bool,
        rel_sigma_sfc: float = 0.05,
        rel_sigma_sat: float = 0.04,
        seed: int = 2026,
    ):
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
        "active_mask": active_mask,
        "hour_step": hour_step,
        "s_true": s_true,
        "s_true_low": s_true_low,
        "s_true_ltng": s_true_ltng_eff,
        "make_obs_dataset": make_obs_dataset,
        "ros3_cfg": ros3_cfg,
    }


def test_4a_twin_noisy_height_split_gaussian_and_evaluate_only(twin_setup, tmp_path: Path) -> None:
    """Validation Test 4a (§7.4): Noisy twin with NOX_LOW + NOX_LIGHTNING, Gaussian B, TROPOMI-only assimilation."""
    layout = twin_setup["layout"]
    grid = twin_setup["grid"]
    active_mask = twin_setup["active_mask"]
    s_true_low = twin_setup["s_true_low"]
    s_true_ltng = twin_setup["s_true_ltng"]
    obs_batches, obs_metas = twin_setup["make_obs_dataset"](noisy=True, seed=2026)

    prior_errs = {"NOX_LOW": 0.5, "NOX_LIGHTNING": 1.0}
    bg = build_background_transform(
        n_blocks=layout.n_blocks,
        group_names=layout.group_spec.group_names,
        spatial=True,
        ny=layout.ny,
        nx=layout.nx,
        prior_rel_error=prior_errs,
        correlation="gaussian",
        length_scale_km=24.0,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
        active_mask=active_mask,
        zero_emission_cells="fix",
    )

    inv_dir = tmp_path / "twin_noisy_split"
    cfg = InversionConfig(
        inversion_dir=inv_dir,
        controls={"NOX_LOW": ("NO", "NO2", "HONO"), "NOX_LIGHTNING": ("NO",)},
        control_z_ranges_km={"NOX_LOW": (None, 4.0), "NOX_LIGHTNING": (4.0, None)},
        control_prior_rel_errors=prior_errs,
        spatial=True,
        time_blocks="window",
        correlation="gaussian",
        length_scale_km=24.0,
        zero_emission_cells="fix",
        zero_emission_rel_threshold=1.0e-6,
        max_iter=15,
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

    # 2. Only tropomi_no2 enters J_obs; surface_aqs_NO2 is evaluate_only
    for rec in res.iterations:
        assert list(rec["J_obs_by_product"].keys()) == ["tropomi_no2"]

    # 3. Both NOX_LOW and NOX_LIGHTNING move closer to truth in RMS over active cells
    s_post_low = res.posterior_scale[0, :, :, 0]
    s_post_ltng = res.posterior_scale[0, :, :, 1]
    m_low = active_mask[:, :, 0]
    m_ltng = active_mask[:, :, 1]

    rms_low_prior = float(np.sqrt(np.mean((1.0 - s_true_low[m_low]) ** 2)))
    rms_low_post = float(np.sqrt(np.mean((s_post_low[m_low] - s_true_low[m_low]) ** 2)))
    rms_ltng_prior = float(np.sqrt(np.mean((1.0 - s_true_ltng[m_ltng]) ** 2)))
    rms_ltng_post = float(np.sqrt(np.mean((s_post_ltng[m_ltng] - s_true_ltng[m_ltng]) ** 2)))
    print(
        f"\n[Test 4a Noisy Split Twin] "
        f"NOX_LOW RMS: {rms_low_prior:.4f} -> {rms_low_post:.4f} | "
        f"NOX_LIGHTNING RMS: {rms_ltng_prior:.4f} -> {rms_ltng_post:.4f} | "
        f"iters={res.n_iterations}, evals={res.n_evaluations}, "
        f"mean_eval={res.mean_eval_wall_s:.3f}s, stop={res.stop_reason}"
    )
    assert rms_low_post < 0.6 * rms_low_prior
    assert rms_ltng_post < 0.6 * rms_ltng_prior
    # Fixed zero/trace lightning cell (0, 3) stays strictly at prior 1.0
    assert s_post_ltng[0, 3] == 1.0

    # 4. Bookkeeping, outputs, before/after obs diagnostics (incl. evaluate_only), and figures
    assert (inv_dir / "inversion_summary.json").is_file()
    assert (inv_dir / "posterior_scale.npz").is_file()
    assert (inv_dir / "obs_summary_prior.json").is_file()
    assert (inv_dir / "obs_summary_posterior.json").is_file()
    assert res.obs_summary_prior is not None and res.obs_summary_posterior is not None
    assert res.obs_summary_posterior["total_cost"] < res.obs_summary_prior["total_cost"]
    assert res.obs_summary_posterior["products"]["tropomi_no2"]["evaluate_only"] is False
    assert res.obs_summary_posterior["products"]["surface_aqs_NO2"]["evaluate_only"] is True
    assert res.obs_summary_posterior["products"]["surface_aqs_NO2"]["cost"] == 0.0
    assert (
        res.obs_summary_posterior["products"]["tropomi_no2"]["rmse"]
        < res.obs_summary_prior["products"]["tropomi_no2"]["rmse"]
    )
    assert (inv_dir / "figures" / "cost_history.png").is_file()
    assert (inv_dir / "figures" / "posterior_scale_NOX_LOW.png").is_file()
    assert (inv_dir / "figures" / "posterior_scale_NOX_LIGHTNING.png").is_file()
    assert (inv_dir / "figures" / "obs_diff_tropomi_no2.png").is_file()

    # 5. Verify disk resume reproduces the uninterrupted path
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


def test_4b_twin_noiseless_weak_b_recovers_both_groups_within_5pct(twin_setup, tmp_path: Path) -> None:
    """Validation Test 4b (§7.4): With noise off and weak B, both NOX_LOW and NOX_LIGHTNING recover within 5%."""
    layout = twin_setup["layout"]
    grid = twin_setup["grid"]
    active_mask = twin_setup["active_mask"]
    s_true_low = twin_setup["s_true_low"]
    s_true_ltng = twin_setup["s_true_ltng"]
    obs_batches, obs_metas = twin_setup["make_obs_dataset"](
        noisy=False, rel_sigma_sfc=0.05, rel_sigma_sat=0.04
    )

    bg_weak = build_background_transform(
        n_blocks=layout.n_blocks,
        group_names=layout.group_spec.group_names,
        spatial=True,
        ny=layout.ny,
        nx=layout.nx,
        prior_rel_error={"NOX_LOW": 50.0, "NOX_LIGHTNING": 50.0},
        correlation="none",
        length_scale_km=0.0,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
        active_mask=active_mask,
        zero_emission_cells="fix",
    )

    inv_dir = tmp_path / "twin_noiseless_weak_b_split"
    cfg = InversionConfig(
        inversion_dir=inv_dir,
        controls={"NOX_LOW": ("NO", "NO2", "HONO"), "NOX_LIGHTNING": ("NO",)},
        control_z_ranges_km={"NOX_LOW": (None, 4.0), "NOX_LIGHTNING": (4.0, None)},
        control_prior_rel_errors={"NOX_LOW": 50.0, "NOX_LIGHTNING": 50.0},
        spatial=True,
        time_blocks="window",
        correlation="none",
        length_scale_km=0.0,
        zero_emission_cells="fix",
        max_iter=30,
        gtol_rel=1.0e-4,
        ftol_rel=1.0e-8,
        lbfgs_memory=12,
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

    s_post_low = res.posterior_scale[0, :, :, 0]
    s_post_ltng = res.posterior_scale[0, :, :, 1]
    m_low = active_mask[:, :, 0]
    m_ltng = active_mask[:, :, 1]

    rel_rms_low = float(np.sqrt(np.mean(((s_post_low[m_low] - s_true_low[m_low]) / s_true_low[m_low]) ** 2)))
    max_rel_low = float(np.max(np.abs(s_post_low[m_low] - s_true_low[m_low]) / s_true_low[m_low]))
    rel_rms_ltng = float(np.sqrt(np.mean(((s_post_ltng[m_ltng] - s_true_ltng[m_ltng]) / s_true_ltng[m_ltng]) ** 2)))
    max_rel_ltng = float(np.max(np.abs(s_post_ltng[m_ltng] - s_true_ltng[m_ltng]) / s_true_ltng[m_ltng]))
    print(
        f"\n[Test 4b Noiseless Weak-B Split Twin] "
        f"NOX_LOW rel_RMS={100.0 * rel_rms_low:.2f}% (max={100.0 * max_rel_low:.2f}%) | "
        f"NOX_LIGHTNING rel_RMS={100.0 * rel_rms_ltng:.2f}% (max={100.0 * max_rel_ltng:.2f}%) | "
        f"iters={res.n_iterations}, evals={res.n_evaluations}, mean_eval={res.mean_eval_wall_s:.3f}s, "
        f"stop={res.stop_reason}"
    )
    assert rel_rms_low < 0.05
    assert max_rel_low < 0.05
    assert rel_rms_ltng < 0.05
    assert max_rel_ltng < 0.05
    assert s_post_ltng[0, 3] == 1.0


def test_5_no_observation_check(twin_setup, tmp_path: Path) -> None:
    """Validation Test 5 (§7.5): With all observations masked out, J_obs=0, grad is pure B, stays at prior."""
    layout = twin_setup["layout"]
    grid = twin_setup["grid"]
    active_mask = twin_setup["active_mask"]
    obs_batches_raw, obs_metas = twin_setup["make_obs_dataset"](noisy=False)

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
        prior_rel_error={"NOX_LOW": 0.5, "NOX_LIGHTNING": 1.0},
        correlation="gaussian",
        length_scale_km=24.0,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
        active_mask=active_mask,
        zero_emission_cells="fix",
    )

    cfg = InversionConfig(
        inversion_dir=tmp_path / "no_obs_prior",
        controls={"NOX_LOW": ("NO", "NO2", "HONO"), "NOX_LIGHTNING": ("NO",)},
        control_z_ranges_km={"NOX_LOW": (None, 4.0), "NOX_LIGHTNING": (4.0, None)},
        control_prior_rel_errors={"NOX_LOW": 0.5, "NOX_LIGHTNING": 1.0},
        spatial=True,
        time_blocks="window",
        correlation="gaussian",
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
    """Bundled 12SE1 4D-Var YAMLs match ROS3 default dt_min, height split, gaussian B, h11-18, evaluate_only."""
    spec = importlib.util.spec_from_file_location("run_4dvar_test", REPO_ROOT / "scripts" / "run_4dvar.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    default_dt_min = ROS3Config().dt_min
    assert default_dt_min == 1.0e-15

    for rel in ("configs/4dvar_12se1_twin.yaml", "configs/4dvar_12se1_tropomi.yaml"):
        cfg_path, rargs, icfg, _ = mod._parse_4dvar_config([str(REPO_ROOT / rel)])
        assert cfg_path.is_file()
        assert rargs.chem_solver == "ros3"
        assert rargs.ros3_dt_min == default_dt_min
        assert rargs.start_hour == 11
        assert rargs.hours == 8
        assert rargs.resume_from is not None and rargs.resume_from.name == "restart_hour_0011.npz"

        assert rargs.observations is not None
        eval_only_map = rargs.observations.product_evaluate_only_map()
        assert eval_only_map["tropomi_no2"] is False
        for prod, is_eo in eval_only_map.items():
            if prod != "tropomi_no2":
                assert is_eo is True, f"Expected {prod} to be evaluate_only=True in {rel}"

        assert icfg.controls == {
            "NOX_LOW": ("NO", "NO2", "HONO"),
            "NOX_LIGHTNING": ("NO",),
        }
        assert icfg.control_z_ranges_km == {
            "NOX_LOW": (None, 4.0),
            "NOX_LIGHTNING": (4.0, None),
        }
        assert icfg.resolved_prior_rel_error() == {"NOX_LOW": 0.5, "NOX_LIGHTNING": 1.0}
        assert icfg.correlation == "gaussian"
        assert icfg.zero_emission_cells == "fix"
        assert icfg.zero_emission_rel_threshold == 1.0e-6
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


def test_4dvar_3iter_compiles_each_kernel_once_with_and_without_offload_steps(
    twin_setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 3-iteration small 4D-Var compiles every kernel strictly once, with and without offload_steps."""
    import cmaq_jax.driver_3d as d3

    layout = twin_setup["layout"]
    grid = twin_setup["grid"]
    active_mask = twin_setup["active_mask"]
    obs_batches, obs_metas = twin_setup["make_obs_dataset"](noisy=True, seed=2026)

    prior_errs = {"NOX_LOW": 0.5, "NOX_LIGHTNING": 1.0}
    bg = build_background_transform(
        n_blocks=layout.n_blocks,
        group_names=layout.group_spec.group_names,
        spatial=True,
        ny=layout.ny,
        nx=layout.nx,
        prior_rel_error=prior_errs,
        correlation="gaussian",
        length_scale_km=24.0,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
        active_mask=active_mask,
    )

    # Assimilate TROPOMI NO2 only (same shape across all hours)
    batches_run = [
        (dataclasses.replace(b_sfc, evaluate_only=True), b_sat) for b_sfc, b_sat in obs_batches
    ]

    orig_jit = jax.jit

    def _run_counted(offload_steps: bool):
        trace_counts: dict[str, int] = {}
        explicit_compiles: dict[str, int] = {}
        compiled_execs: dict[str, int] = {}
        clear_cache_calls: list[str] = []
        created_keys: list[str] = []

        def _counting_jit(fn, *jit_args, **jit_kwargs):
            base_name = getattr(fn, "__name__", repr(fn))
            idx = sum(1 for k in created_keys if k == base_name or k.startswith(f"{base_name}#"))
            key = base_name if idx == 0 else f"{base_name}#{idx}"
            created_keys.append(key)
            trace_counts[key] = 0

            def _traced(*a, **kw):
                trace_counts[key] += 1
                return fn(*a, **kw)

            _traced.__name__ = base_name
            jitted = orig_jit(_traced, *jit_args, **jit_kwargs)

            class _CountingCompiled:
                def __init__(self, compiled):
                    self._compiled = compiled

                def memory_analysis(self):
                    return self._compiled.memory_analysis()

                def __call__(self, *a, **kw):
                    compiled_execs[key] = compiled_execs.get(key, 0) + 1
                    return self._compiled(*a, **kw)

            class _CountingLower:
                def __init__(self, lowered):
                    self._lowered = lowered

                def compile(self):
                    explicit_compiles[key] = explicit_compiles.get(key, 0) + 1
                    return _CountingCompiled(self._lowered.compile())

            class _CountingJit:
                def __call__(self, *a, **kw):
                    return jitted(*a, **kw)

                def lower(self, *a, **kw):
                    return _CountingLower(jitted.lower(*a, **kw))

                def clear_cache(self):
                    clear_cache_calls.append(key)
                    return jitted.clear_cache()

            return _CountingJit()

        monkeypatch.setattr(d3.jax, "jit", _counting_jit)
        try:
            cfg = InversionConfig(
                inversion_dir=tmp_path / f"inv_3iter_offload_{int(offload_steps)}",
                controls={"NOX_LOW": ("NO", "NO2", "HONO"), "NOX_LIGHTNING": ("NO",)},
                control_z_ranges_km={"NOX_LOW": (None, 4.0), "NOX_LIGHTNING": (4.0, None)},
                control_prior_rel_errors=prior_errs,
                spatial=True,
                time_blocks="window",
                correlation="gaussian",
                length_scale_km=24.0,
                zero_emission_cells="fix",
                zero_emission_rel_threshold=1.0e-6,
                max_iter=3,
                gtol_rel=1.0e-12,
                ftol_rel=1.0e-12,
                lbfgs_memory=8,
                resume=False,
                allow_ros3_unfinished=False,
                plots=False,
            )
            res = run_4dvar(
                hour_step_fn=twin_setup["hour_step"],
                state0=twin_setup["state0"],
                n_hours=twin_setup["n_hours"],
                hour_static=twin_setup["mets"],
                hour_obs_batches=batches_run,
                hour_obs_metas=obs_metas,
                layout=layout,
                background=bg,
                config=cfg,
                verbose=False,
                offload_steps=offload_steps,
            )
        finally:
            monkeypatch.undo()

        return res, trace_counts, explicit_compiles, compiled_execs, clear_cache_calls

    res_std, tr_std, cmp_std, ex_std, clr_std = _run_counted(offload_steps=False)
    assert res_std.n_iterations == 3
    assert res_std.n_evaluations >= 4
    assert clr_std == [], f"Expected no clear_cache() with kernel_cache, got {clr_std}"
    assert {"_fwd_hour", "_bwd_hour"}.issubset(tr_std.keys())
    assert all(cnt == 1 for cnt in tr_std.values()), (
        f"Every kernel must compile exactly once, got {tr_std}"
    )
    assert cmp_std == {"_bwd_hour": 1}
    assert ex_std["_bwd_hour"] == res_std.n_evaluations * twin_setup["n_hours"]

    res_off, tr_off, cmp_off, ex_off, clr_off = _run_counted(offload_steps=True)
    assert res_off.n_iterations == 3
    assert res_off.n_evaluations >= 4
    assert clr_off == [], f"Expected no clear_cache() with kernel_cache, got {clr_off}"
    assert tr_off, "Expected offload kernels to be jitted"
    assert all(cnt == 1 for cnt in tr_off.values()), (
        f"Every offload kernel must compile exactly once, got {tr_off}"
    )
    assert cmp_off == {"_bwd_step": 1}
    assert ex_off["_bwd_step"] == res_off.n_evaluations * twin_setup["n_hours"] * 2

    # Both modes should match to tight precision across all 3 iterations
    assert res_off.n_evaluations == res_std.n_evaluations
    np.testing.assert_allclose(
        res_off.iterations[-1]["J"], res_std.iterations[-1]["J"], rtol=1.0e-10, atol=1.0e-10
    )
    np.testing.assert_allclose(
        res_off.posterior_scale, res_std.posterior_scale, rtol=1.0e-9, atol=1.0e-9
    )

