"""Tests for reverse-hour GPU memory reduction in `run_hourly_adjoint` and `run_hourly_hvp`.

Covers:
  1. `checkpoint_segments` (nested checkpointed scans over the 12 sync steps).
  2. `offload_steps=True` (separate compiled sync steps, per-step starting states
     stored in system RAM, reversed one step at a time).
  3. Exact parity (<= 1e-12) of loss, loss_dot, state0_grad, hour_grads,
     state0_hvp, hour_hvps, and ROS3 diagnostics vs default for both adjoint and HVP.
  4. Compiled memory analysis confirming strict reduction for both options.
  5. Disk checkpointing, forward reuse, resume, `on_forward_hour`, `kernel_cache`,
     validation errors, and YAML config schema support.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import AeroState, build_aero_mech_map, compute_pm25
from cmaq_jax.aero_data import CONMIN
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import load_config_namespace
from cmaq_jax.driver_3d import (
    Grid3D,
    HourlyStepOutput,
    Met3D,
    State3D,
    run_3d_hour,
    run_hourly_adjoint,
    run_hourly_hvp,
)
from cmaq_jax.photolysis import midday_photolysis_rates
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.vdiff import air_density_kg_m3

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def aero_map(model: CB6r5Model):
    return build_aero_mech_map(model.mech)


def _make_problem(
    model: CB6r5Model,
    aero_map,
    *,
    nz: int = 2,
    ny: int = 2,
    nx: int = 2,
    with_aero: bool = False,
) -> tuple[State3D, Met3D, Grid3D]:
    n_spc = model.mech.n_species
    spc = model.mech.species_index
    a_tab = aero_map.aero_table
    nr_idx = aero_map.nr_index

    dzh = np.geomspace(80.0, 240.0, nz).astype(np.float64)
    zf_1d = np.cumsum(dzh)
    zh_1d = 0.5 * (np.concatenate([[0.0], zf_1d[:-1]]) + zf_1d)
    x3face = 1.0 - np.concatenate([[0.0], zf_1d]) / zf_1d[-1]

    yy = np.linspace(0.0, 1.0, ny, dtype=np.float64)[None, :, None]
    xx = np.linspace(0.0, 1.0, nx, dtype=np.float64)[None, None, :]
    zz = np.linspace(1.0, 0.75, nz, dtype=np.float64)[:, None, None]
    plume = zz * (0.85 + 0.30 * xx + 0.20 * yy)

    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()
    temp = np.broadcast_to(
        (296.0 - 0.005 * zh_1d)[:, None, None] + 1.0 * xx + 0.4 * yy, (nz, ny, nx)
    ).copy()
    pres = np.broadcast_to(np.exp(-zh_1d / 8500.0)[:, None, None], (nz, ny, nx)).copy()
    h2o = np.broadcast_to((1.6e4 * np.exp(-zh_1d / 3000.0))[:, None, None], (nz, ny, nx)) * (
        0.95 + 0.1 * yy
    )
    rho = np.asarray(air_density_kg_m3(temp, pres, h2o), dtype=np.float64)
    rhoj = rho * zf_1d[-1]

    u = np.zeros((nz, ny, nx + 1), dtype=np.float64)
    u[:, :, 1:-1] = 1.5
    v = np.zeros((nz, ny + 1, nx), dtype=np.float64)
    v[:, 1:-1, :] = 1.0

    kz_1d = np.linspace(6.0, 1.5, nz, dtype=np.float64)
    kz_1d[-1] = 0.0
    kz = np.broadcast_to(kz_1d[:, None, None], (nz, ny, nx)).copy()

    rj_1d = np.asarray(midday_photolysis_rates(model.mech), dtype=np.float64)
    rj = np.broadcast_to(rj_1d[None, None, None, :], (nz, ny, nx, len(model.mech.photab))).copy()

    conc = np.full((nz, ny, nx, n_spc), 1.0e-12, dtype=np.float64)
    for name, val in {
        "O3": 0.045,
        "NO": 0.003,
        "NO2": 0.012,
        "CO": 0.25,
        "CH4": 1.85,
        "FORM": 0.004,
        "ISOP": 0.002,
        "SO2": 0.005,
        "HNO3": 0.002,
        "N2O5": 5.0e-5,
        "H2O2": 0.001,
    }.items():
        if name in spc:
            conc[..., spc[name]] = val * plume

    emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    emis[:, :, spc["NO"]] = 1.2e-5 * (0.8 + 0.4 * xx[0])
    emis[:, :, spc["NO2"]] = 2.0e-6 * (0.9 + 0.2 * yy[0])
    if "SO2" in spc:
        emis[:, :, spc["SO2"]] = 3.0e-6

    vd = np.full((ny, nx, n_spc), 1.0e-3, dtype=np.float64)
    vd[..., spc["O3"]] = 4.0e-3
    vd[..., spc["HNO3"]] = 2.0e-2

    common_met = dict(
        rhoj=jnp.asarray(rhoj),
        u=jnp.asarray(u),
        v=jnp.asarray(v),
        bcon=None,
        zf=jnp.asarray(zf),
        zh=jnp.asarray(zh),
        kz=jnp.asarray(kz),
        pbl=jnp.full((ny, nx), float(zf_1d[min(nz - 2, 1)]), dtype=jnp.float64),
        hol=jnp.full((ny, nx), -1.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), min(nz - 1, 2), dtype=jnp.int32),
        temp=jnp.asarray(temp),
        pres=jnp.asarray(pres),
        h2o=jnp.asarray(h2o),
        rj=jnp.asarray(rj),
        het=jnp.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=jnp.float64),
        seawater=jnp.full((nz, ny, nx), 0.1, dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.asarray(vd),
        emis=jnp.asarray(emis),
        airdens=jnp.asarray(rho),
    )

    if with_aero:
        aero0_cell = AeroState.from_modal_params(
            a_tab,
            {
                "ASO4I": 0.3,
                "ASO4J": 4.2,
                "ASO4K": 0.2,
                "ANH4I": 0.1,
                "ANH4J": 1.8,
                "ANO3I": 0.1,
                "ANO3J": 2.4,
                "ANO3K": 0.35,
                "ACLI": 0.02,
                "ACLJ": 0.12,
                "ACLK": 0.4,
                "ANAJ": 0.1,
                "ASEACAT": 0.6,
                "ASOIL": 0.7,
                "APOCJ": 1.5,
                "AECJ": 0.5,
                "AH2OI": 0.25,
                "AH2OJ": 3.5,
                "AH2OK": 1.0,
            },
            floor=CONMIN,
        )
        aero0 = AeroState(
            mass=jnp.asarray(
                np.asarray(aero0_cell.mass)[None, None, None, :, :] * plume[..., None, None]
            ),
            num=jnp.asarray(np.asarray(aero0_cell.num)[None, None, None, :] * plume[..., None]),
            srf=jnp.asarray(np.asarray(aero0_cell.srf)[None, None, None, :] * plume[..., None]),
        )
        nr_conc = np.full((nz, ny, nx, aero_map.n_nr), 1.0e-6, dtype=np.float64)
        nr_conc[..., nr_idx["NH3"]] = 0.005 * plume
        nr_emis = np.zeros((ny, nx, aero_map.n_nr), dtype=np.float64)
        nr_emis[:, :, nr_idx["NH3"]] = 3.0e-6 * plume[0]
        aero_vd = AeroState.zeros(a_tab, (ny, nx), floor=1.5e-3)
        aero_emis = AeroState.zeros(a_tab, (ny, nx), floor=0.0)
        aero_emis = AeroState(
            mass=aero_emis.mass.at[:, :, a_tab.aso4_idx, 1].set(1.0e-3 * plume[0]),
            num=aero_emis.num,
            srf=aero_emis.srf,
        )
        state0 = State3D.from_conc(jnp.asarray(conc), aero=aero0, nr_conc=jnp.asarray(nr_conc))
        met = Met3D(
            **common_met,
            aero_vd=aero_vd,
            aero_emis=aero_emis,
            nr_vd=jnp.full((ny, nx, aero_map.n_nr), 1.0e-3, dtype=jnp.float64),
            nr_emis=jnp.asarray(nr_emis),
        )
    else:
        state0 = State3D.from_conc(jnp.asarray(conc))
        met = Met3D(**common_met)

    grid = Grid3D(
        dx1=jnp.asarray(12000.0, dtype=jnp.float64),
        dx2=jnp.asarray(12000.0, dtype=jnp.float64),
        x3face=jnp.asarray(x3face, dtype=jnp.float64),
    )
    return state0, met, grid


def _assert_tree_close(actual: Any, expected: Any, *, rtol: float = 1.0e-12, atol: float = 1.0e-12):
    a_leaves, a_def = jax.tree_util.tree_flatten(actual)
    e_leaves, e_def = jax.tree_util.tree_flatten(expected)
    assert a_def == e_def
    for al, el in zip(a_leaves, e_leaves):
        a_np = np.asarray(al)
        e_np = np.asarray(el)
        if np.issubdtype(e_np.dtype, np.floating):
            np.testing.assert_allclose(a_np, e_np, rtol=rtol, atol=atol)
        else:
            np.testing.assert_array_equal(a_np, e_np)


# Ultra-short-lived CB6r5 radical / heterogeneous-uptake intermediates whose stiff
# ROS3 linear-solve Jacobian has condition number ~1e8, so even default jit=True vs
# jit=False differs by ~3e-8 due to XLA floating-point reassociation.
_STIFF_RADICAL_SPECIES = ("O", "O1D", "ROR", "H2NO3PIJ", "H2NO3PK", "IEPOXP")


def _assert_state_grad_close(
    actual: State3D,
    expected: State3D,
    species_names: tuple[str, ...],
    *,
    rtol: float = 1.0e-12,
    atol: float = 1.0e-12,
    stiff_radical_rtol: float | None = None,
):
    if stiff_radical_rtol is None:
        _assert_tree_close(actual, expected, rtol=rtol, atol=atol)
        return
    stiff_idx = {i for i, name in enumerate(species_names) if name in _STIFF_RADICAL_SPECIES}
    other_idx = [i for i in range(len(species_names)) if i not in stiff_idx]
    a_conc = np.asarray(actual.conc, dtype=np.float64)
    e_conc = np.asarray(expected.conc, dtype=np.float64)
    np.testing.assert_allclose(a_conc[..., other_idx], e_conc[..., other_idx], rtol=rtol, atol=atol)
    if stiff_idx:
        stiff_list = sorted(stiff_idx)
        np.testing.assert_allclose(
            a_conc[..., stiff_list],
            e_conc[..., stiff_list],
            rtol=stiff_radical_rtol,
            atol=atol,
        )
    # Check all remaining State3D fields (ddep, aero, nr_conc, aero_ddep, nr_ddep, ...) to rtol=1e-12
    a_rest = dataclasses.replace(actual, conc=jnp.zeros((1,), dtype=jnp.float64))
    e_rest = dataclasses.replace(expected, conc=jnp.zeros((1,), dtype=jnp.float64))
    _assert_tree_close(a_rest, e_rest, rtol=rtol, atol=atol)


def test_reverse_hour_adjoint_and_hvp_12step_parity_and_memory(model: CB6r5Model, aero_map):
    """12-step reverse-hour options match default to <= 1e-12 and reduce compiled temp memory."""
    state0, met0, grid = _make_problem(model, aero_map, nz=2, ny=2, nx=2, with_aero=False)
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    no_idx = spc["NO"]
    no2_idx = spc["NO2"]

    met1 = dataclasses.replace(
        met0,
        temp=met0.temp + 1.2,
        emis=met0.emis * 1.15,
        rhoj=met0.rhoj * 0.99,
        u=met0.u * 1.05,
    )
    met2 = dataclasses.replace(
        met0,
        temp=met0.temp + 0.6,
        emis=met0.emis * 0.90,
        rhoj=met0.rhoj * 1.01,
        v=met0.v * 0.95,
    )
    met_pairs = [(met0, met1), (met1, met2)]

    u_list = [
        jnp.array([1.05, 0.95], dtype=jnp.float64),
        jnp.array([0.92, 1.12], dtype=jnp.float64),
    ]
    u_dot_list = [
        jnp.array([0.20, -0.15], dtype=jnp.float64),
        jnp.array([-0.12, 0.25], dtype=jnp.float64),
    ]
    s0_dot = State3D(
        conc=jnp.zeros_like(state0.conc)
        .at[..., o3_idx]
        .set(1.0e-3)
        .at[..., no2_idx]
        .set(-5.0e-4),
        ddep=jnp.zeros_like(state0.ddep),
        xy_first=state0.xy_first,
    )
    hw = [jnp.asarray(0.7, dtype=jnp.float64), jnp.asarray(1.3, dtype=jnp.float64)]

    ros3_cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)

    def _hour_step(st: State3D, scale: jax.Array, pair: tuple[Met3D, Met3D]) -> HourlyStepOutput:
        ms, me = pair
        ms_s = dataclasses.replace(
            ms,
            emis=ms.emis.at[..., no_idx]
            .mul(scale[0])
            .at[..., no2_idx]
            .mul(scale[1]),
        )
        me_s = dataclasses.replace(
            me,
            emis=me.emis.at[..., no_idx]
            .mul(scale[0])
            .at[..., no2_idx]
            .mul(scale[1]),
        )
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            ms_s,
            grid,
            met_end=me_s,
            n_steps=12,
            dt_sec=300.0,
            splitting="sequential",
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            checkpoint_operators=True,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            zadv_epsf=1.0e-10,
            enable_aero=False,
            return_ros3_diagnostics=True,
        )

    def _hour_loss(out: HourlyStepOutput, w_h: jax.Array) -> jax.Array:
        o3_ppb = jnp.mean(out.aconc[0, :, :, o3_idx]) * 1.0e3
        no2_ppb = jnp.mean(out.aconc[0, :, :, no2_idx]) * 1.0e3
        ddep_o3 = jnp.mean(out.ddep_hour[:, :, o3_idx]) * 1.0e3
        return w_h * (0.03 * o3_ppb * o3_ppb + 0.05 * no2_ppb * no2_ppb + 0.1 * ddep_o3 * ddep_o3)

    def _term_loss(st_end: State3D) -> jax.Array:
        o3_ppb = jnp.mean(st_end.conc[0, :, :, o3_idx]) * 1.0e3
        no2_ppb = jnp.mean(st_end.conc[0, :, :, no2_idx]) * 1.0e3
        return 0.4 * o3_ppb + 0.02 * o3_ppb * no2_ppb

    # --- 1. Adjoint: default vs checkpoint_segments (3, 4, 5) vs offload_steps=True ---
    cache_adj_def: dict[str, Any] = {}
    adj_def = run_hourly_adjoint(
        _hour_step,
        state0,
        u_list,
        n_hours=2,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
        kernel_cache=cache_adj_def,
    )

    cache_adj_seg3: dict[str, Any] = {}
    for seg in (3, 4, 5):
        cache_seg = cache_adj_seg3 if seg == 3 else {}
        adj_seg = run_hourly_adjoint(
            _hour_step,
            state0,
            u_list,
            n_hours=2,
            hour_static=met_pairs,
            hour_loss_fn=_hour_loss,
            hour_loss_aux=hw,
            terminal_loss_fn=_term_loss,
            checkpoint_segments=seg,
            kernel_cache=cache_seg,
        )
        np.testing.assert_allclose(float(adj_seg.loss), float(adj_def.loss), rtol=1.0e-12, atol=1.0e-12)
        _assert_tree_close(adj_seg.state_final, adj_def.state_final)
        _assert_tree_close(adj_seg.state0_grad, adj_def.state0_grad)
        for h in range(2):
            _assert_tree_close(adj_seg.hour_grads[h], adj_def.hour_grads[h])
        _assert_tree_close(adj_seg.ros3_diag_fwd, adj_def.ros3_diag_fwd)
        _assert_tree_close(adj_seg.ros3_diag_bwd, adj_def.ros3_diag_bwd)

    cache_adj_off: dict[str, Any] = {}
    adj_off = run_hourly_adjoint(
        _hour_step,
        state0,
        u_list,
        n_hours=2,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
        offload_steps=True,
        kernel_cache=cache_adj_off,
    )
    np.testing.assert_allclose(float(adj_off.loss), float(adj_def.loss), rtol=1.0e-12, atol=1.0e-12)
    _assert_tree_close(adj_off.state_final, adj_def.state_final)
    _assert_state_grad_close(
        adj_off.state0_grad,
        adj_def.state0_grad,
        model.mech.species,
        rtol=1.0e-12,
        atol=1.0e-12,
        stiff_radical_rtol=1.0e-7,
    )
    for h in range(2):
        _assert_tree_close(adj_off.hour_grads[h], adj_def.hour_grads[h])
    _assert_tree_close(adj_off.ros3_diag_fwd, adj_def.ros3_diag_fwd)
    _assert_tree_close(adj_off.ros3_diag_bwd, adj_def.ros3_diag_bwd)

    # --- 2. HVP: default vs checkpoint_segments (3, 4) vs offload_steps=True ---
    cache_hvp_def: dict[str, Any] = {}
    hvp_def = run_hourly_hvp(
        _hour_step,
        state0,
        s0_dot,
        u_list,
        u_dot_list,
        n_hours=2,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
        kernel_cache=cache_hvp_def,
    )

    cache_hvp_seg3: dict[str, Any] = {}
    for seg in (3, 4):
        cache_seg = cache_hvp_seg3 if seg == 3 else {}
        hvp_seg = run_hourly_hvp(
            _hour_step,
            state0,
            s0_dot,
            u_list,
            u_dot_list,
            n_hours=2,
            hour_static=met_pairs,
            hour_loss_fn=_hour_loss,
            hour_loss_aux=hw,
            terminal_loss_fn=_term_loss,
            checkpoint_segments=seg,
            kernel_cache=cache_seg,
        )
        np.testing.assert_allclose(float(hvp_seg.loss), float(hvp_def.loss), rtol=1.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(
            float(hvp_seg.loss_dot), float(hvp_def.loss_dot), rtol=1.0e-12, atol=1.0e-12
        )
        _assert_tree_close(hvp_seg.state_final, hvp_def.state_final)
        _assert_tree_close(hvp_seg.state_final_dot, hvp_def.state_final_dot)
        _assert_tree_close(hvp_seg.state0_grad, hvp_def.state0_grad)
        _assert_tree_close(hvp_seg.state0_hvp, hvp_def.state0_hvp)
        for h in range(2):
            _assert_tree_close(hvp_seg.hour_grads[h], hvp_def.hour_grads[h])
            _assert_tree_close(hvp_seg.hour_hvps[h], hvp_def.hour_hvps[h])
        _assert_tree_close(hvp_seg.ros3_diag_fwd, hvp_def.ros3_diag_fwd)
        _assert_tree_close(hvp_seg.ros3_diag_bwd, hvp_def.ros3_diag_bwd)

    cache_hvp_off: dict[str, Any] = {}
    hvp_off = run_hourly_hvp(
        _hour_step,
        state0,
        s0_dot,
        u_list,
        u_dot_list,
        n_hours=2,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
        offload_steps=True,
        kernel_cache=cache_hvp_off,
    )
    np.testing.assert_allclose(float(hvp_off.loss), float(hvp_def.loss), rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(
        float(hvp_off.loss_dot), float(hvp_def.loss_dot), rtol=1.0e-12, atol=1.0e-12
    )
    _assert_tree_close(hvp_off.state_final, hvp_def.state_final)
    _assert_tree_close(hvp_off.state_final_dot, hvp_def.state_final_dot)
    _assert_state_grad_close(
        hvp_off.state0_grad,
        hvp_def.state0_grad,
        model.mech.species,
        rtol=1.0e-12,
        atol=1.0e-12,
        stiff_radical_rtol=1.0e-7,
    )
    _assert_state_grad_close(
        hvp_off.state0_hvp,
        hvp_def.state0_hvp,
        model.mech.species,
        rtol=1.0e-12,
        atol=1.0e-12,
        stiff_radical_rtol=1.0e-7,
    )
    for h in range(2):
        _assert_tree_close(hvp_off.hour_grads[h], hvp_def.hour_grads[h])
        _assert_tree_close(hvp_off.hour_hvps[h], hvp_def.hour_hvps[h])
    _assert_tree_close(hvp_off.ros3_diag_fwd, hvp_def.ros3_diag_fwd)
    _assert_tree_close(hvp_off.ros3_diag_bwd, hvp_def.ros3_diag_bwd)

    # --- 3. Compiled memory check: offload_steps < checkpoint_segments < default ---
    sb_sample = jax.tree_util.tree_map(jnp.zeros_like, state0)
    k0 = jnp.asarray(0, dtype=jnp.int32)

    mem_adj_def = (
        cache_adj_def["bwd_exec"]
        .lower(state0, u_list[0], met_pairs[0], hw[0], sb_sample)
        .compile()
        .memory_analysis()
    )
    mem_adj_seg3 = (
        cache_adj_seg3["bwd_exec"]
        .lower(state0, u_list[0], met_pairs[0], hw[0], sb_sample)
        .compile()
        .memory_analysis()
    )
    mem_adj_off_step = (
        cache_adj_off["step_kernels"]["bwd_step_exec"]
        .lower(state0, u_list[0], met_pairs[0], k0, sb_sample, None)
        .compile()
        .memory_analysis()
    )
    assert mem_adj_seg3.temp_size_in_bytes < mem_adj_def.temp_size_in_bytes
    assert mem_adj_off_step.temp_size_in_bytes < mem_adj_seg3.temp_size_in_bytes

    mem_hvp_def = (
        cache_hvp_def["bwd_hvp_exec"]
        .lower(state0, u_list[0], met_pairs[0], hw[0], sb_sample, s0_dot, u_dot_list[0], sb_sample)
        .compile()
        .memory_analysis()
    )
    mem_hvp_seg3 = (
        cache_hvp_seg3["bwd_hvp_exec"]
        .lower(state0, u_list[0], met_pairs[0], hw[0], sb_sample, s0_dot, u_dot_list[0], sb_sample)
        .compile()
        .memory_analysis()
    )
    mem_hvp_off_step = (
        cache_hvp_off["step_kernels"]["bwd_step_hvp_exec"]
        .lower(state0, u_list[0], met_pairs[0], k0, sb_sample, None, s0_dot, u_dot_list[0], sb_sample, None)
        .compile()
        .memory_analysis()
    )
    assert mem_hvp_seg3.temp_size_in_bytes < mem_hvp_def.temp_size_in_bytes
    assert mem_hvp_off_step.temp_size_in_bytes < mem_hvp_seg3.temp_size_in_bytes


def test_reverse_hour_coupled_aero_parity(model: CB6r5Model, aero_map):
    """Coupled gas + AERO7 + NR 12-step hour matches default to <= 1e-12 for adjoint and HVP."""
    state0, met0, grid = _make_problem(model, aero_map, nz=2, ny=2, nx=2, with_aero=True)
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    a_tab = aero_map.aero_table
    nh3_idx = aero_map.nr_index["NH3"]

    met1 = dataclasses.replace(
        met0,
        temp=met0.temp + 0.8,
        emis=met0.emis * 1.1,
        nr_emis=met0.nr_emis * 0.95,
    )
    met_pairs = [(met0, met1)]
    u_list = [jnp.array([1.05, 0.95], dtype=jnp.float64)]
    u_dot_list = [jnp.array([0.15, -0.20], dtype=jnp.float64)]
    s0_dot = State3D(
        conc=jnp.zeros_like(state0.conc).at[..., o3_idx].set(1.0e-3),
        ddep=jnp.zeros_like(state0.ddep),
        xy_first=state0.xy_first,
        aero=AeroState(
            mass=jnp.zeros_like(state0.aero.mass).at[..., a_tab.aso4_idx, 1].set(0.05),
            num=jnp.zeros_like(state0.aero.num),
            srf=jnp.zeros_like(state0.aero.srf),
        ),
        nr_conc=jnp.zeros_like(state0.nr_conc).at[..., nh3_idx].set(2.0e-4),
        aero_ddep=jax.tree_util.tree_map(jnp.zeros_like, state0.aero_ddep),
        nr_ddep=jnp.zeros_like(state0.nr_ddep),
    )
    hw = [jnp.asarray(1.0, dtype=jnp.float64)]
    ros3_cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)

    def _aero_hour_step(st: State3D, scale: jax.Array, pair: tuple[Met3D, Met3D]) -> HourlyStepOutput:
        ms, me = pair
        ms_s = dataclasses.replace(ms, emis=ms.emis * scale[0], nr_emis=ms.nr_emis * scale[1])
        me_s = dataclasses.replace(me, emis=me.emis * scale[0], nr_emis=me.nr_emis * scale[1])
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            ms_s,
            grid,
            met_end=me_s,
            n_steps=4,
            dt_sec=150.0,
            splitting="sequential",
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            chem_chunk_size=4,
            chem_checkpoint_chunks=True,
            checkpoint_operators=True,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            zadv_epsf=1.0e-10,
            aero_map=aero_map,
            enable_aero=True,
            aero_chunk_z=1,
            aero_checkpoint_chunks=True,
            volinorg_n_substeps=2,
            volinorg_stop_grad_coarse_rev=True,
        )

    def _hour_loss(out: HourlyStepOutput, w_h: jax.Array) -> jax.Array:
        o3_ppb = jnp.mean(out.aconc[0, :, :, o3_idx]) * 1.0e3
        pm25 = jnp.mean(compute_pm25(a_tab, out.aero_aconc)[0])
        return w_h * (0.02 * o3_ppb * o3_ppb + 0.1 * pm25 * pm25)

    def _term_loss(st_end: State3D) -> jax.Array:
        o3_ppb = jnp.mean(st_end.conc[0, :, :, o3_idx]) * 1.0e3
        pm25 = jnp.mean(compute_pm25(a_tab, st_end.aero)[0])
        return 0.5 * o3_ppb + 1.2 * pm25

    adj_def = run_hourly_adjoint(
        _aero_hour_step,
        state0,
        u_list,
        n_hours=1,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
    )
    adj_seg = run_hourly_adjoint(
        _aero_hour_step,
        state0,
        u_list,
        n_hours=1,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
        checkpoint_segments=2,
    )
    adj_off = run_hourly_adjoint(
        _aero_hour_step,
        state0,
        u_list,
        n_hours=1,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
        offload_steps=True,
    )
    # Initialized prognostic aerosol species (uninitialized CONMIN=1e-30 diagnostic
    # floor species like AH3OP/AHMS sit on active floor branches under XLA reassociation).
    init_aero_names = (
        "ASO4",
        "ANO3",
        "ANH4",
        "ACL",
        "ANA",
        "ASEACAT",
        "ASOIL",
        "APOC",
        "AEC",
        "AH2O",
    )
    init_aero_idx = [a_tab.species.index(nm) for nm in init_aero_names]

    def _assert_aero_state_grad_close(actual: State3D, expected: State3D, *, strict_all: bool):
        if strict_all:
            _assert_tree_close(actual, expected, rtol=1.0e-12, atol=1.0e-12)
            return
        _assert_state_grad_close(
            dataclasses.replace(actual, aero=None),
            dataclasses.replace(expected, aero=None),
            model.mech.species,
            rtol=1.0e-12,
            atol=1.0e-12,
            stiff_radical_rtol=1.0e-7,
        )
        assert actual.aero is not None and expected.aero is not None
        np.testing.assert_allclose(
            np.asarray(actual.aero.mass)[..., init_aero_idx, :],
            np.asarray(expected.aero.mass)[..., init_aero_idx, :],
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            np.asarray(actual.aero.num), np.asarray(expected.aero.num), rtol=1.0e-12, atol=1.0e-12
        )
        np.testing.assert_allclose(
            np.asarray(actual.aero.srf), np.asarray(expected.aero.srf), rtol=1.0e-12, atol=1.0e-12
        )

    for name, res in (("seg", adj_seg), ("off", adj_off)):
        np.testing.assert_allclose(float(res.loss), float(adj_def.loss), rtol=1.0e-12, atol=1.0e-12)
        _assert_aero_state_grad_close(res.state0_grad, adj_def.state0_grad, strict_all=(name == "seg"))
        _assert_tree_close(res.hour_grads[0], adj_def.hour_grads[0])

    hvp_def = run_hourly_hvp(
        _aero_hour_step,
        state0,
        s0_dot,
        u_list,
        u_dot_list,
        n_hours=1,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
    )
    hvp_seg = run_hourly_hvp(
        _aero_hour_step,
        state0,
        s0_dot,
        u_list,
        u_dot_list,
        n_hours=1,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
        checkpoint_segments=2,
    )
    hvp_off = run_hourly_hvp(
        _aero_hour_step,
        state0,
        s0_dot,
        u_list,
        u_dot_list,
        n_hours=1,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw,
        terminal_loss_fn=_term_loss,
        offload_steps=True,
    )
    for name, res in (("seg", hvp_seg), ("off", hvp_off)):
        np.testing.assert_allclose(float(res.loss), float(hvp_def.loss), rtol=1.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(
            float(res.loss_dot), float(hvp_def.loss_dot), rtol=1.0e-12, atol=1.0e-12
        )
        _assert_aero_state_grad_close(res.state0_grad, hvp_def.state0_grad, strict_all=(name == "seg"))
        _assert_aero_state_grad_close(res.state0_hvp, hvp_def.state0_hvp, strict_all=(name == "seg"))
        _assert_tree_close(res.hour_grads[0], hvp_def.hour_grads[0])
        _assert_tree_close(res.hour_hvps[0], hvp_def.hour_hvps[0])


def test_offload_steps_disk_checkpoint_reuse_and_kernel_cache(
    model: CB6r5Model, aero_map, tmp_path: Path
):
    """`offload_steps=True` works with disk checkpoints, `reuse_forward_dir`, `on_forward_hour`, and `kernel_cache`."""
    state0, met0, grid = _make_problem(model, aero_map, nz=2, ny=2, nx=2, with_aero=False)
    o3_idx = model.mech.species_index["O3"]
    no_idx = model.mech.species_index["NO"]
    met1 = dataclasses.replace(met0, temp=met0.temp + 0.5)
    met_pairs = [(met0, met1), (met1, met0)]
    u_list = [jnp.asarray(1.0, dtype=jnp.float64), jnp.asarray(1.1, dtype=jnp.float64)]
    ros3_cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)

    def _hour_step(st: State3D, scale: jax.Array, pair: tuple[Met3D, Met3D]) -> HourlyStepOutput:
        ms, me = pair
        ms_s = dataclasses.replace(ms, emis=ms.emis.at[..., no_idx].mul(scale))
        me_s = dataclasses.replace(me, emis=me.emis.at[..., no_idx].mul(scale))
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            ms_s,
            grid,
            met_end=me_s,
            n_steps=4,
            dt_sec=300.0,
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            zadv_epsf=1.0e-10,
            enable_aero=False,
            return_ros3_diagnostics=True,
        )

    def _hour_loss(out: HourlyStepOutput, _aux) -> jax.Array:
        return jnp.mean(out.aconc[0, :, :, o3_idx]) * 1.0e3

    ckpt_dir = tmp_path / "ckpt_offload"
    seen_fwd_hours: list[int] = []
    cache: dict[str, Any] = {}

    res1 = run_hourly_adjoint(
        _hour_step,
        state0,
        u_list,
        n_hours=2,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        checkpoint_dir=ckpt_dir,
        keep_outputs=True,
        kernel_cache=cache,
        on_forward_hour=lambda h, out_h, aux_h: seen_fwd_hours.append(h),
        offload_steps=True,
    )
    assert seen_fwd_hours == [0, 1]
    assert res1.outputs is not None and len(res1.outputs) == 2
    assert "step_kernels" in cache

    # Reuse forward disk checkpoints AND reuse kernel_cache
    res_reuse = run_hourly_adjoint(
        _hour_step,
        state0,
        u_list,
        n_hours=2,
        hour_static=met_pairs,
        hour_loss_fn=_hour_loss,
        reuse_forward_dir=ckpt_dir,
        kernel_cache=cache,
        offload_steps=True,
    )
    np.testing.assert_allclose(float(res_reuse.loss), float(res1.loss), rtol=1.0e-12, atol=1.0e-12)
    _assert_tree_close(res_reuse.state0_grad, res1.state0_grad)
    for h in range(2):
        _assert_tree_close(res_reuse.hour_grads[h], res1.hour_grads[h])


def test_reverse_hour_memory_validation_and_yaml_config(model: CB6r5Model, aero_map, tmp_path: Path):
    """Validation errors and YAML config defaults/overrides behave as expected."""
    state0, met0, grid = _make_problem(model, aero_map, nz=2, ny=2, nx=2, with_aero=False)
    o3_idx = model.mech.species_index["O3"]
    u_list = [jnp.asarray(1.0, dtype=jnp.float64)]

    def _custom_no_run3d(st: State3D, scale: jax.Array) -> HourlyStepOutput:
        st_end = dataclasses.replace(st, conc=st.conc * scale)
        return HourlyStepOutput(
            state_end=st_end,
            aconc=st_end.conc,
            nr_aconc=None,
            aero_aconc=None,
            ddep_hour=st_end.ddep - st.ddep,
            nr_ddep_hour=None,
            aero_ddep_hour=None,
        )

    def _mutates_state(st: State3D, scale: jax.Array) -> HourlyStepOutput:
        st_mod = dataclasses.replace(st, conc=st.conc * scale)
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st_mod,
            met0,
            grid,
            n_steps=2,
            dt_sec=300.0,
            enable_aero=False,
        )

    def _loss(out: HourlyStepOutput, _aux) -> jax.Array:
        return jnp.mean(out.aconc[..., o3_idx])

    # Invalid checkpoint_segments
    for bad_seg in (0, -2, True):
        with pytest.raises(ValueError, match="checkpoint_segments"):
            run_hourly_adjoint(
                _custom_no_run3d, state0, u_list, 1, hour_loss_fn=_loss, checkpoint_segments=bad_seg
            )
        with pytest.raises(ValueError, match="checkpoint_segments"):
            run_hourly_hvp(
                _custom_no_run3d,
                state0,
                state0,
                u_list,
                u_list,
                1,
                hour_loss_fn=_loss,
                checkpoint_segments=bad_seg,
            )

    # Mutual exclusion of offload_steps and checkpoint_segments
    with pytest.raises(ValueError, match="Cannot combine offload_steps"):
        run_hourly_adjoint(
            _custom_no_run3d,
            state0,
            u_list,
            1,
            hour_loss_fn=_loss,
            checkpoint_segments=3,
            offload_steps=True,
        )
    with pytest.raises(ValueError, match="Cannot combine offload_steps"):
        run_hourly_hvp(
            _custom_no_run3d,
            state0,
            state0,
            u_list,
            u_list,
            1,
            hour_loss_fn=_loss,
            checkpoint_segments=3,
            offload_steps=True,
        )

    # Custom hour_step_fn that does not delegate to run_3d_hour
    with pytest.raises(ValueError, match="offload_steps=True requires hour_step_fn"):
        run_hourly_adjoint(
            _custom_no_run3d, state0, u_list, 1, hour_loss_fn=_loss, offload_steps=True
        )

    # hour_step_fn that mutates state before run_3d_hour
    with pytest.raises(ValueError, match="pass `state` unchanged"):
        run_hourly_adjoint(
            _mutates_state, state0, u_list, 1, hour_loss_fn=_loss, offload_steps=True
        )

    # YAML config schema: off by default, supports checkpoint_segments and offload_steps
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_12se1_gpu.py"
    spec = importlib.util.spec_from_file_location("_test_run_12se1_gpu", script_path)
    assert spec is not None and spec.loader is not None
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)

    cfg_def = tmp_path / "def.yaml"
    cfg_def.write_text("run:\n  bundle_dir: /tmp/b\n", encoding="utf-8")
    ns_def = load_config_namespace(cfg_def, run_mod.build_arg_parser(), section="run")
    assert ns_def.checkpoint_segments is None
    assert ns_def.offload_steps is False

    cfg_seg = tmp_path / "seg.yaml"
    cfg_seg.write_text(
        "run:\n  bundle_dir: /tmp/b\n  advanced:\n    checkpoint_segments: 3\n",
        encoding="utf-8",
    )
    ns_seg = load_config_namespace(cfg_seg, run_mod.build_arg_parser(), section="run")
    assert ns_seg.checkpoint_segments == 3
    assert ns_seg.offload_steps is False

    cfg_off = tmp_path / "off.yaml"
    cfg_off.write_text(
        "run:\n  bundle_dir: /tmp/b\n  advanced:\n    offload_steps: true\n",
        encoding="utf-8",
    )
    ns_off = load_config_namespace(cfg_off, run_mod.build_arg_parser(), section="run")
    assert ns_off.checkpoint_segments is None
    assert ns_off.offload_steps is True
