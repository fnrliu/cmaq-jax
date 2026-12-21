"""Gradient and end-to-end adjoint tests for observation cost (Validation Tests 9 & 10, §6)."""

from __future__ import annotations

import dataclasses
import importlib.util
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import run_3d_hour, run_hourly_adjoint
from cmaq_jax.obs.batch import pad_obs_batch
from cmaq_jax.obs.cost import (
    ObsEvalAccumulator,
    compute_obs_equivalents,
    make_obs_hour_loss,
    obs_batch_cost,
    obs_hour_loss,
    save_obs_equiv_hour,
)
from cmaq_jax.obs.grid_map import LCCProjection
from cmaq_jax.obs.operators import apply_cris_log, apply_linear
from cmaq_jax.obs.readers.tropomi import TROPOMINO2Pixels, build_tropomi_no2_hour_operator
from cmaq_jax.obs.vertical import compute_interface_pressures, compute_layer_air_mass
from cmaq_jax.solvers.ros3 import ROS3Config

jax.config.update("jax_enable_x64", True)

_spec = importlib.util.spec_from_file_location(
    "_tsm_obs", Path(__file__).with_name("test_streaming_and_memory.py")
)
_tsm = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(_tsm)  # type: ignore[union-attr]


@pytest.fixture(scope="module")
def small_3d_setup():
    model = CB6r5Model.from_def()
    amap = build_aero_mech_map(model.mech)
    state0, met0, grid = _tsm._make_small_3d_problem(model, amap, nz=3, ny=2, nx=2)
    return model, amap, state0, met0, grid


def test_9_cost_gradient_vs_central_fd_linear_pm25_and_cris_log(small_3d_setup) -> None:
    """Validation Test 9 (§6.9): dJ_obs/dfield matches central FD (1e-6 linear, 1e-5 CrIS log)."""
    model, amap, state0, _, _ = small_3d_setup
    rng = np.random.default_rng(99)
    nz, ny, nx = 3, 2, 2

    # --- 1. Linear operator (surface point + 3D column) ---
    field = jnp.asarray(rng.uniform(0.02, 0.15, size=(nz, ny, nx)))
    batch_lin, _ = pad_obs_batch(
        y=np.array([45.0, 2.5e-4]),
        sigma=np.array([4.5, 3.0e-5]),
        row=np.array([0, 0, 1, 1, 1], dtype=np.int32),
        flat_idx=np.array([0, 1, 0, 4, 8], dtype=np.int32),
        w=np.array([600.0, 400.0, 1.2e-3, 0.9e-3, 0.5e-3]),
        n_obs_max=4,
        n_nnz_max=8,
        product="mixed_lin",
        species_index=0,
        field_source="aconc",
        operator_kind="linear",
        weight=1.5,
    )

    def j_lin(f):
        return obs_batch_cost(apply_linear(f, batch_lin), batch_lin)

    g_ad = np.asarray(jax.grad(j_lin)(field))
    eps = 1.0e-6
    g_fd = np.zeros_like(g_ad)
    f_np = np.asarray(field)
    for idx in np.ndindex(f_np.shape):
        fp = f_np.copy(); fp[idx] += eps
        fm = f_np.copy(); fm[idx] -= eps
        g_fd[idx] = (float(j_lin(jnp.asarray(fp))) - float(j_lin(jnp.asarray(fm)))) / (2.0 * eps)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1.0e-6, atol=1.0e-10)

    # Verify observation arrays carry zero gradient (Ground rule 6)
    g_batch = jax.grad(lambda b: obs_batch_cost(apply_linear(field, b), b), allow_int=True)(
        batch_lin
    )
    for leaf in jax.tree_util.tree_leaves(g_batch):
        if jnp.issubdtype(jnp.asarray(leaf).dtype, jnp.floating):
            np.testing.assert_array_equal(leaf, 0.0)

    # --- 2. Surface PM2.5 through compute_pm25 ---
    batch_pm, _ = pad_obs_batch(
        y=np.array([15.0]),
        sigma=np.array([2.0]),
        row=np.array([0, 0], dtype=np.int32),
        flat_idx=np.array([0, 3], dtype=np.int32),
        w=np.array([0.7, 0.3]),
        n_obs_max=2,
        n_nnz_max=4,
        product="surface_aqs_PM25",
        species_index=-1,
        field_source="pm25",
        operator_kind="point",
    )

    def j_pm(mass_arr):
        aero = dataclasses.replace(state0.aero, mass=mass_arr)
        fake_out = SimpleNamespace(aconc=state0.conc, nr_aconc=state0.nr_conc, aero_aconc=aero)
        return obs_hour_loss(fake_out, (batch_pm,), aero_table=amap.aero_table)

    g_pm_ad = np.asarray(jax.grad(j_pm)(state0.aero.mass))
    # Directional FD check along random perturbation of layer-0 aerosol mass
    d_mass = np.zeros_like(np.asarray(state0.aero.mass))
    d_mass[0] = rng.uniform(-0.1, 0.1, size=d_mass[0].shape) * np.asarray(state0.aero.mass[0])
    dir_ad = float(np.sum(g_pm_ad * d_mass))
    h_pm = 1.0e-6
    dir_fd = (
        float(j_pm(state0.aero.mass + h_pm * jnp.asarray(d_mass)))
        - float(j_pm(state0.aero.mass - h_pm * jnp.asarray(d_mass)))
    ) / (2.0 * h_pm)
    assert abs(dir_ad) > 0.0
    np.testing.assert_allclose(dir_ad, dir_fd, rtol=1.0e-6)

    # --- 3. CrIS NH3 log-space optimal-estimation operator (3D AK + 2D AK + floor safety) ---
    n_lev = 3
    nh3_field = jnp.asarray(rng.uniform(0.002, 0.05, size=(nz, ny, nx)))  # [ppmV]
    # Obs 0 reads column (j=0,i=0), Obs 1 reads column (j=1,i=1)
    row_c = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    fi_c = np.array([0, 4, 8, 3, 7, 11], dtype=np.int32)
    w_c = np.full(6, 1000.0)  # ppmV -> ppbV
    ln_xa = np.log(np.array([[2.0, 1.0, 0.5], [1.5, 0.8, 0.3]]))
    ak_3d = np.array(
        [
            [[0.6, 0.2, 0.05], [0.15, 0.55, 0.1], [0.02, 0.1, 0.5]],
            [[0.5, 0.25, 0.05], [0.2, 0.5, 0.15], [0.05, 0.15, 0.45]],
        ],
        dtype=np.float64,
    )
    col_w = np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]], dtype=np.float64)
    batch_cris, _ = pad_obs_batch(
        y=np.array([1.2, 0.8]),
        sigma=np.array([0.25, 0.3]),
        row=row_c,
        flat_idx=fi_c,
        w=w_c,
        cris_ln_xa=ln_xa,
        cris_ak=ak_3d,
        cris_col_w=col_w,
        n_obs_max=4,
        n_nnz_max=10,
        product="cris_nh3",
        species_index=0,
        field_source="aconc",
        operator_kind="cris_log",
    )

    def j_cris(f):
        return obs_batch_cost(apply_cris_log(f, batch_cris), batch_cris)

    gc_ad = np.asarray(jax.grad(j_cris)(nh3_field))
    gc_fd = np.zeros_like(gc_ad)
    nh3_np = np.asarray(nh3_field)
    eps_c = 1.0e-6
    for idx in np.ndindex(nh3_np.shape):
        fp = nh3_np.copy(); fp[idx] += eps_c
        fm = nh3_np.copy(); fm[idx] -= eps_c
        gc_fd[idx] = (float(j_cris(jnp.asarray(fp))) - float(j_cris(jnp.asarray(fm)))) / (2.0 * eps_c)
    np.testing.assert_allclose(gc_ad, gc_fd, rtol=1.0e-5, atol=1.0e-10)

    # Zero/negative concentration floor keeps value and gradient finite (no NaNs)
    gc_zero = jax.grad(j_cris)(jnp.zeros_like(nh3_field))
    assert bool(jnp.all(jnp.isfinite(gc_zero)))


def test_10_end_to_end_adjoint_with_surface_and_footprint_obs(small_3d_setup) -> None:
    """Validation Test 10 (§6.10): run_hourly_adjoint with obs_hour_loss matches central FD (rtol 2e-3)."""
    model, amap, state0, met0, grid = small_3d_setup
    nz, ny, nx = state0.conc.shape[:3]
    no_idx = model.mech.species_index["NO"]
    no2_idx = model.mech.species_index["NO2"]
    o3_idx = model.mech.species_index["O3"]

    # Build a synthetic LCC projection over the 2x2 small grid
    proj = LCCProjection(
        p_alp=33.0,
        p_bet=45.0,
        p_gam=-97.0,
        xcent=-97.0,
        ycent=40.0,
        xorig=792_000.0,
        yorig=-1_080_000.0,
        xcell=12_000.0,
        ycell=12_000.0,
        ny=ny,
        nx=nx,
    )

    # Hour 0 & Hour 1 meteorology (slightly varying emissions across hours)
    met_h0 = met0
    met_h1 = dataclasses.replace(met0, emis=met0.emis * 1.15)
    mets = [met_h0, met_h1]

    # Build one surface O3 site at cell (j=0, i=1) and one TROPOMI NO2 footprint straddling all 4 cells
    air_mass_3d = compute_layer_air_mass(
        np.asarray(met0.zf), np.asarray(met0.airdens)
    )
    p_edges_3d = compute_interface_pressures(air_mass_3d, vgtop=5_000.0)
    psfc_mean = float(np.mean(p_edges_3d[0]))
    ret_edges = np.linspace(psfc_mean, 5_000.0, 5)
    tm5_a = np.stack([ret_edges[:-1], ret_edges[1:]], axis=1)
    tm5_b = np.zeros_like(tm5_a)

    # Footprint pixel straddling the center of the 2x2 grid: x in [0.25, 1.75], y in [0.25, 1.75]
    x_c = proj.xorig + np.array([0.25, 1.75, 1.75, 0.25]) * proj.xcell
    y_c = proj.yorig + np.array([0.25, 0.25, 1.75, 1.75]) * proj.ycell
    lat_c, lon_c = proj.xy_to_latlon(x_c, y_c)
    lat_m, lon_m = proj.xy_to_latlon(proj.xorig + 1.0 * proj.xcell, proj.yorig + 1.0 * proj.ycell)

    def _make_hour_batches(y_o3_ppb: float, y_no2_col: float):
        # Surface site at (j=0, i=1) -> flat_idx = 1
        b_sfc, _ = pad_obs_batch(
            y=np.array([y_o3_ppb]),
            sigma=np.array([5.0]),
            row=np.array([0], dtype=np.int32),
            flat_idx=np.array([1], dtype=np.int32),
            w=np.array([1000.0]),
            n_obs_max=2,
            n_nnz_max=2,
            product="surface_aqs_O3",
            species_index=o3_idx,
            field_source="aconc",
            operator_kind="point",
            units="ppbV",
            is_surface=True,
        )
        pix = TROPOMINO2Pixels(
            y=np.array([y_no2_col]),
            precision=np.array([2.0e-5]),
            ak_total=np.array([[0.5, 0.6, 0.7, 0.8]]),
            amf_trop=np.array([1.2]),
            amf_total=np.array([1.8]),
            tropopause_idx=np.array([3], dtype=np.int32),
            tm5_a=tm5_a,
            tm5_b=tm5_b,
            surface_pressure=np.array([psfc_mean]),
            qa_value=np.array([0.95]),
            lat=np.array([lat_m]),
            lon=np.array([lon_m]),
            lat_corners=lat_c[None, :],
            lon_corners=lon_c[None, :],
            time_utc=np.array([1_656_698_400.0]),
        )
        op_sat = build_tropomi_no2_hour_operator(
            pix,
            proj=proj,
            air_mass_3d=air_mass_3d,
            p_edges_3d=p_edges_3d,
            no2_species_idx=no2_idx,
            footprint="subsample",
            subsample_n=4,
            boundary_cells=0,
            superobs=False,
        )
        b_sat, _ = pad_obs_batch(
            y=op_sat["y"],
            sigma=op_sat["sigma"],
            row=op_sat["row"],
            flat_idx=op_sat["flat_idx"],
            w=op_sat["w"],
            n_obs_max=2,
            n_nnz_max=max(2, int(op_sat["row"].size)),
            product="tropomi_no2",
            species_index=no2_idx,
            field_source="aconc",
            operator_kind="linear",
            units="mol m^-2",
            is_surface=False,
        )
        return (b_sfc, b_sat)

    # Observations intentionally offset from baseline model values so gradients are O(1)
    hour_obs = [
        _make_hour_batches(y_o3_ppb=35.0, y_no2_col=1.0e-4),
        _make_hour_batches(y_o3_ppb=38.0, y_no2_col=1.2e-4),
    ]

    common_kw = dict(
        n_steps=2,
        dt_sec=1800.0,
        splitting="sequential",
        ros3_config=ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64),
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        aero_map=amap,
        enable_aero=True,
        volinorg_n_substeps=2,
    )

    def _hour_step_ctrl(st, scale, met_h):
        # Scale NO and NO2 emissions by scalar controls scale[0], scale[1]
        emis_s = (
            met_h.emis.at[..., no_idx]
            .multiply(scale[0])
            .at[..., no2_idx]
            .multiply(scale[1])
        )
        met_s = dataclasses.replace(met_h, emis=emis_s)
        return run_3d_hour(model.rtab, model.ktab, st, met_s, grid, **common_kw)

    loss_fn = make_obs_hour_loss(aero_table=amap.aero_table)
    controls = [jnp.array([1.0, 1.0]), jnp.array([1.0, 1.0])]

    adj = run_hourly_adjoint(
        _hour_step_ctrl,
        state0,
        controls,
        n_hours=2,
        hour_static=mets,
        hour_loss_fn=loss_fn,
        hour_loss_aux=hour_obs,
        jit_hour=True,
    )
    assert np.isfinite(float(adj.loss))
    grad_total = np.asarray(adj.hour_grads[0]) + np.asarray(adj.hour_grads[1])
    assert np.all(np.isfinite(grad_total))
    assert np.max(np.abs(grad_total)) > 0.0

    # Central finite difference w.r.t. uniform emission scaling across both hours (JIT-compiled)
    fwd_step_jit = jax.jit(_hour_step_ctrl)

    def _fwd_total_loss(scale_vec: np.ndarray) -> float:
        s = state0
        sc = jnp.asarray(scale_vec, dtype=jnp.float64)
        total = 0.0
        for h in range(2):
            out_h = fwd_step_jit(s, sc, mets[h])
            total += float(loss_fn(out_h, hour_obs[h]))
            s = out_h.state_end
        return total

    eps = 1.0e-3
    for k in range(2):
        e_k = np.zeros(2, dtype=np.float64)
        e_k[k] = eps
        fd_k = (_fwd_total_loss(np.ones(2) + e_k) - _fwd_total_loss(np.ones(2) - e_k)) / (2.0 * eps)
        np.testing.assert_allclose(float(grad_total[k]), fd_k, rtol=2.0e-3)


def test_forward_diagnostics_obs_equiv_and_summary_day_night(tmp_path: Path) -> None:
    """Forward obs_equiv_hour_XXXX.npz and obs_summary.json include day/night splits for surface."""
    t_day = datetime(2022, 7, 1, 17, 0, 0, tzinfo=timezone.utc).timestamp()   # ~12:00 local in Atlanta
    t_night = datetime(2022, 7, 1, 5, 0, 0, tzinfo=timezone.utc).timestamp()  # ~00:00 local in Atlanta

    b_day, m_day = pad_obs_batch(
        y=np.array([50.0, 60.0]),
        sigma=np.array([5.0, 6.0]),
        row=np.array([0, 1], dtype=np.int32),
        flat_idx=np.array([0, 1], dtype=np.int32),
        w=np.array([1000.0, 1000.0]),
        n_obs_max=3,
        n_nnz_max=3,
        product="surface_aqs_O3",
        species_index=0,
        field_source="aconc",
        operator_kind="point",
        units="ppbV",
        lat=np.array([33.75, 33.75]),
        lon=np.array([-84.39, -84.39]),
        time_utc=np.array([t_day, t_day]),
        cell_j=np.array([0, 0], dtype=np.int32),
        cell_i=np.array([0, 1], dtype=np.int32),
        site_id=["13-121-0001-1", "13-121-0002-1"],
        is_surface=True,
    )
    b_night, m_night = pad_obs_batch(
        y=np.array([20.0]),
        sigma=np.array([2.0]),
        row=np.array([0], dtype=np.int32),
        flat_idx=np.array([0], dtype=np.int32),
        w=np.array([1000.0]),
        n_obs_max=3,
        n_nnz_max=3,
        product="surface_aqs_O3",
        species_index=0,
        field_source="aconc",
        operator_kind="point",
        units="ppbV",
        lat=np.array([33.75]),
        lon=np.array([-84.39]),
        time_utc=np.array([t_night]),
        cell_j=np.array([0], dtype=np.int32),
        cell_i=np.array([0], dtype=np.int32),
        site_id=["13-121-0001-1"],
        is_surface=True,
    )

    fake_out_day = SimpleNamespace(aconc=jnp.array([[[[0.055], [0.062]]]]), nr_aconc=None, aero_aconc=None)
    fake_out_night = SimpleNamespace(aconc=jnp.array([[[[0.018], [0.020]]]]), nr_aconc=None, aero_aconc=None)

    acc = ObsEvalAccumulator()
    h_day = compute_obs_equivalents(fake_out_day, (b_day,))["surface_aqs_O3"]
    h_night = compute_obs_equivalents(fake_out_night, (b_night,))["surface_aqs_O3"]
    acc.add_hour(b_day, m_day, h_day)
    acc.add_hour(b_night, m_night, h_night)

    p_eq = save_obs_equiv_hour(
        tmp_path,
        "surface_aqs_O3",
        17,
        y=np.asarray(b_day.y),
        h=h_day,
        sigma=np.asarray(b_day.sigma),
        mask=np.asarray(b_day.mask),
        meta=m_day,
        units="ppbV",
    )
    assert p_eq.is_file()
    with np.load(p_eq) as d:
        assert int(d["n_obs"].item()) == 2
        np.testing.assert_allclose(d["h"], [55.0, 62.0])

    summary_path = acc.write_summary(tmp_path)
    assert summary_path.is_file()
    summary = acc.summarize()
    o3_sum = summary["products"]["surface_aqs_O3"]
    assert o3_sum["n"] == 3
    assert o3_sum["day"]["n"] == 2
    assert o3_sum["night"]["n"] == 1
    np.testing.assert_allclose(o3_sum["day"]["mean_model"], 58.5)
    np.testing.assert_allclose(o3_sum["night"]["mean_model"], 18.0)
