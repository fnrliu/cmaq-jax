"""Validation Test 2 (§7.2): Controls, time blocks, and chain-rule gradient vs central FD."""

from __future__ import annotations

import dataclasses
import importlib.util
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
    compute_active_emission_mask,
    resolve_species_groups,
    scale_met_emissions_by_groups,
)
from cmaq_jax.obs.batch import pad_obs_batch
from cmaq_jax.obs.cost import make_obs_hour_loss
from cmaq_jax.solvers.ros3 import ROS3Config

jax.config.update("jax_enable_x64", True)

_spec = importlib.util.spec_from_file_location(
    "_tsm_4dvar_ctrl", Path(__file__).with_name("test_streaming_and_memory.py")
)
_tsm = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(_tsm)  # type: ignore[union-attr]


@pytest.fixture(scope="module")
def small_3d_chain_setup():
    model = CB6r5Model.from_def()
    amap = build_aero_mech_map(model.mech)
    state0_full, met0, grid = _tsm._make_small_3d_problem(model, amap, nz=3, ny=2, nx=2)
    state0 = dataclasses.replace(
        state0_full, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None
    )
    spc = model.mech.species_index

    # Add nonzero NO2 emissions alongside NO so the NOX group [NO, NO2] exercises multi-species grouping
    emis0 = np.asarray(met0.emis, dtype=np.float64).copy()
    emis0[:, :, spc["NO2"]] = 1.5e-6 * np.array([[0.9, 1.1], [1.0, 1.2]], dtype=np.float64)
    met_h0 = dataclasses.replace(met0, emis=jnp.asarray(emis0))
    met_h1 = dataclasses.replace(met_h0, emis=met_h0.emis * 1.10)
    met_h2 = dataclasses.replace(met_h0, emis=met_h0.emis * 0.92)
    mets = [met_h0, met_h1, met_h2]

    no2_idx = spc["NO2"]
    o3_idx = spc["O3"]

    # Two surface observations per hour (O3 at (0,0) and NO2 at (1,1)) offset from prior so dJ/dv != 0
    hour_obs = []
    for h, (y_o3, y_no2) in enumerate([(32.0, 14.0), (35.0, 16.0), (38.0, 18.0)]):
        b_o3, _ = pad_obs_batch(
            y=np.array([y_o3]),
            sigma=np.array([4.0]),
            row=np.array([0], dtype=np.int32),
            flat_idx=np.array([0], dtype=np.int32),
            w=np.array([1000.0]),
            n_obs_max=1,
            n_nnz_max=1,
            product="surface_aqs_O3",
            species_index=o3_idx,
            field_source="aconc",
            operator_kind="point",
            units="ppbV",
            is_surface=True,
        )
        b_no2, _ = pad_obs_batch(
            y=np.array([y_no2]),
            sigma=np.array([2.5]),
            row=np.array([0], dtype=np.int32),
            flat_idx=np.array([3], dtype=np.int32),  # (z=0, y=1, x=1) -> flat_idx = 3 on 2x2
            w=np.array([1000.0]),
            n_obs_max=1,
            n_nnz_max=1,
            product="surface_aqs_NO2",
            species_index=no2_idx,
            field_source="aconc",
            operator_kind="point",
            units="ppbV",
            is_surface=True,
        )
        hour_obs.append((b_o3, b_no2))

    group_spec = resolve_species_groups(
        {"NOX": ["NO", "NO2"]},
        gas_species_index=model.mech.species_index,
        nr_species_index=amap.nr_index,
        aero_species=amap.aero_table.species,
        aero_enabled=True,
    )

    common_kw = dict(
        n_steps=1,
        dt_sec=1800.0,
        splitting="sequential",
        ros3_config=ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=128),
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        enable_aero=False,
    )

    def hour_step(st, scale, met_h):
        met_s = scale_met_emissions_by_groups(met_h, scale, group_spec)
        return run_3d_hour(model.rtab, model.ktab, st, met_s, grid, **common_kw)

    fwd_step_jit = jax.jit(hour_step)
    loss_fn = make_obs_hour_loss(aero_table=None)
    kernel_cache: dict[str, object] = {}
    return (
        model,
        amap,
        state0,
        mets,
        grid,
        hour_obs,
        group_spec,
        hour_step,
        fwd_step_jit,
        loss_fn,
        kernel_cache,
    )


def test_control_unit_helpers(small_3d_chain_setup) -> None:
    """Verify species group resolution, time-block matrix T, bounds clipping, and active mask."""
    model, amap, _, mets, _, _, group_spec, _, _, _, _ = small_3d_chain_setup
    assert group_spec.n_groups == 1
    assert group_spec.n_members == 2
    assert group_spec.member_group_idx == (0, 0)

    # Reject duplicate species across groups with overlapping height ranges
    with pytest.raises(ValueError, match="more than once"):
        resolve_species_groups(
            {"G1": ["NO", "NO2"], "G2": ["NO2"]},
            gas_species_index=model.mech.species_index,
        )
    with pytest.raises(ValueError, match="overlapping height ranges"):
        resolve_species_groups(
            {
                "G1": {"species": ["NO"], "z_max_km": 5.0},
                "G2": {"species": ["NO"], "z_min_km": 3.0},
            },
            gas_species_index=model.mech.species_index,
        )

    # Allow same species NO in disjoint height ranges: NOX_LOW (< 4 km) & NOX_LIGHTNING (>= 4 km)
    split_spec = resolve_species_groups(
        {
            "NOX_LOW": {"species": ["NO", "NO2", "HONO"], "z_max_km": 4.0},
            "NOX_LIGHTNING": {"species": ["NO"], "z_min_km": 4.0},
        },
        gas_species_index=model.mech.species_index,
    )
    assert split_spec.group_names == ("NOX_LOW", "NOX_LIGHTNING")
    assert split_spec.group_z_min_m == (None, 4000.0)
    assert split_spec.group_z_max_m == (4000.0, None)

    # Verify height-range scaling isolates layers < 4 km vs >= 4 km and fixes cells < 1e-6 of domain max
    zh_3d = np.zeros((3, 2, 2), dtype=np.float64)
    zh_3d[0] = 500.0
    zh_3d[1] = 2500.0
    zh_3d[2] = 6000.0
    emis_4d = np.zeros((3, 2, 2, model.mech.n_species), dtype=np.float64)
    no_idx = model.mech.species_index["NO"]
    no2_idx = model.mech.species_index["NO2"]
    emis_4d[0, :, :, no_idx] = 1.0e-5
    emis_4d[0, 0, 1, no_idx] = 1.0e-12  # 1e-7 of domain max -> below 1e-6 threshold
    emis_4d[0, :, :, no2_idx] = 5.0e-6
    emis_4d[0, 0, 1, no2_idx] = 0.0
    emis_4d[2, 1, :, no_idx] = 2.0e-5   # lightning above 4 km only in row y=1
    emis_4d[2, 0, 0, no_idx] = 1.0e-12  # 5e-8 of lightning max -> below 1e-6 threshold
    met_4d = dataclasses.replace(mets[0], zh=jnp.asarray(zh_3d), emis=jnp.asarray(emis_4d))

    met_scaled = scale_met_emissions_by_groups(
        met_4d, jnp.array([2.0, 3.0], dtype=jnp.float64), split_spec
    )
    np.testing.assert_allclose(met_scaled.emis[0, :, :, no_idx], 2.0 * emis_4d[0, :, :, no_idx])
    np.testing.assert_allclose(met_scaled.emis[0, :, :, no2_idx], 2.0 * emis_4d[0, :, :, no2_idx])
    np.testing.assert_allclose(met_scaled.emis[2, :, :, no_idx], 3.0 * emis_4d[2, :, :, no_idx])

    active_split = compute_active_emission_mask([met_4d], split_spec, rel_threshold=1.0e-6)
    assert active_split.shape == (2, 2, 2)
    # NOX_LOW: (0, 1) has 1e-12 < 1e-6 * 1.5e-5 -> fixed (False); others True
    assert not bool(active_split[0, 1, 0])
    assert bool(active_split[0, 0, 0]) and bool(active_split[1, 0, 0]) and bool(active_split[1, 1, 0])
    # NOX_LIGHTNING: row 0 fixed (0 or 1e-12 < 1e-6 * 2e-5); row 1 active
    assert not bool(active_split[0, 0, 1]) and not bool(active_split[0, 1, 1])
    assert bool(active_split[1, 0, 1]) and bool(active_split[1, 1, 1])

    # Time blocks: window, daily (explicit jdates & fallback), hourly
    T_win, lbl_win = build_time_block_matrix(3, "window")
    assert T_win.shape == (3, 1)
    assert lbl_win == ("window",)

    T_day, lbl_day = build_time_block_matrix(
        4, "daily", hour_jdates=[2022182, 2022182, 2022183, 2022183]
    )
    assert T_day.shape == (4, 2)
    np.testing.assert_array_equal(T_day, [[1, 0], [1, 0], [0, 1], [0, 1]])
    assert lbl_day == ("day_2022182", "day_2022183")

    T_day_fb, _ = build_time_block_matrix(30, "daily", start_hour=0)
    assert T_day_fb.shape == (30, 2)
    assert float(np.sum(T_day_fb[:, 0])) == 24.0
    assert float(np.sum(T_day_fb[:, 1])) == 6.0

    T_hr, _ = build_time_block_matrix(3, "hourly")
    np.testing.assert_array_equal(T_hr, np.eye(3))

    # Active emission mask detects zeroed cell
    met_zero_cell = dataclasses.replace(
        mets[0],
        emis=mets[0].emis.at[0, 1, model.mech.species_index["NO"]].set(0.0)
        .at[0, 1, model.mech.species_index["NO2"]].set(0.0),
    )
    mask = compute_active_emission_mask([met_zero_cell], group_spec, emis_layer_mode="all")
    assert mask.shape == (2, 2, 1)
    assert not bool(mask[0, 1, 0])
    assert bool(mask[0, 0, 0])

    # Bounds clipping logs clip count and zeroes outward subgradient
    layout = ControlLayout(
        group_spec=group_spec,
        T=T_win,
        block_labels=lbl_win,
        spatial=False,
        ny=2,
        nx=2,
        u_bounds=(np.log(0.1), np.log(10.0)),
    )
    s_blocks, n_clip = layout.u_to_block_scales(np.array([[5.0]]))
    assert n_clip == 1
    np.testing.assert_allclose(s_blocks, [[10.0]])
    g_u = layout.pullback_hour_grads(np.array([[5.0]]), [np.array([1.0])] * 3)
    assert float(g_u[0, 0]) == 0.0


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize("time_blocks", ["window", "daily", "hourly"])
def test_2_chain_rule_dj_dv_matches_central_fd(
    small_3d_chain_setup,
    spatial: bool,
    time_blocks: str,
) -> None:
    """Validation Test 2 (§7.2): dJ/dv matches central FD (rtol 1e-4) across all block & spatial modes."""
    (
        _model,
        _amap,
        state0,
        mets,
        grid,
        hour_obs,
        group_spec,
        hour_step,
        fwd_step_jit,
        loss_fn,
        kernel_cache,
    ) = small_3d_chain_setup

    n_hours = len(mets)
    ny, nx = state0.conc.shape[1], state0.conc.shape[2]
    # 3 hours split across 2 UTC days (2 hours on day 1, 1 hour on day 2) for daily mode
    T, block_labels = build_time_block_matrix(
        n_hours,
        time_blocks,
        hour_jdates=[2022182, 2022182, 2022183],
    )
    layout = ControlLayout(
        group_spec=group_spec,
        T=T,
        block_labels=block_labels,
        spatial=spatial,
        ny=ny,
        nx=nx,
    )
    bg = build_background_transform(
        n_blocks=layout.n_blocks,
        group_names=group_spec.group_names,
        spatial=spatial,
        ny=ny,
        nx=nx,
        prior_rel_error=0.5,
        correlation="exponential",
        length_scale_km=24.0,
        dx_m=float(grid.dx1),
        dy_m=float(grid.dx2),
    )

    # Evaluate at a non-zero point v0 so both J_b = 0.5 v^T v and exp(u) != 1 are exercised
    rng = np.random.default_rng(100 + int(spatial) * 10 + layout.n_blocks)
    v0 = rng.uniform(-0.35, 0.35, size=(bg.size,))

    # --- Adjoint evaluation through B^{1/2} -> exp -> T -> run_hourly_adjoint ---
    u0 = bg.v_to_u(v0)
    s_hours, _ = layout.u_to_hour_scales(u0)
    adj = run_hourly_adjoint(
        hour_step,
        state0,
        s_hours,
        n_hours=n_hours,
        hour_static=mets,
        hour_loss_fn=loss_fn,
        hour_loss_aux=hour_obs,
        jit_hour=True,
        kernel_cache=kernel_cache,
    )
    jb0, _ = bg.cost_and_grad(v0)
    j_total_adj = jb0 + float(adj.loss)
    g_u = layout.pullback_hour_grads(u0, adj.hour_grads)
    g_v_adj = bg.total_grad_v(v0, g_u)
    assert np.all(np.isfinite(g_v_adj))
    assert np.max(np.abs(g_v_adj)) > 0.0

    # --- Forward cost evaluator J(v) = 0.5 v^T v + J_obs(T @ exp(u_b + B^{1/2} v)) ---
    def eval_cost(v_vec: np.ndarray) -> float:
        u = bg.v_to_u(v_vec)
        s_h, _ = layout.u_to_hour_scales(u)
        jb, _ = bg.cost_and_grad(v_vec)
        st = state0
        j_obs = 0.0
        for h in range(n_hours):
            out_h = fwd_step_jit(st, s_h[h], mets[h])
            j_obs += float(loss_fn(out_h, hour_obs[h]))
            st = out_h.state_end
        return jb + j_obs

    np.testing.assert_allclose(eval_cost(v0), j_total_adj, rtol=1.0e-12)

    eps = 1.0e-5
    g_v_fd = np.zeros_like(g_v_adj)
    for k in range(bg.size):
        vp = v0.copy()
        vm = v0.copy()
        vp[k] += eps
        vm[k] -= eps
        g_v_fd[k] = (eval_cost(vp) - eval_cost(vm)) / (2.0 * eps)

    rel_l2 = float(np.linalg.norm(g_v_adj - g_v_fd) / np.linalg.norm(g_v_fd))
    assert rel_l2 < 1.0e-4, f"Relative L2 gradient error {rel_l2:.3e} >= 1e-4"
    np.testing.assert_allclose(g_v_adj, g_v_fd, rtol=1.0e-4, atol=1.0e-5)
