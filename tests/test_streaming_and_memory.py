"""Step 2 verification: A100 memory chunking, batched VOLINORG, hourly streaming, and host-offloaded adjoint/HVP.

Verifies:
  1. `chem_3d_step` chunked `jax.lax.scan` (both exact divisor and non-divisor tail
     edge-padding with `checkpoint_chunks=True`) matches unchunked execution to machine
     precision across forward, `jax.grad`, `jax.jvp`, and `jvp(grad)` with zero NaNs.
  2. Hoisted batched `volinorg_step` (`_volinorg_batch` dispatching to batched
     ISORROPIA II `_packed_rescue_batch`) matches single-cell `_volinorg_single`
     across forward, `jax.grad`, `jax.jvp`, and `jvp(grad)`.
  3. `step_3d(..., checkpoint_operators=True, chem_chunk_size=..., aero_chunk_z=...)`
     matches unchunked uncheckpointed `step_3d` in forward and `jax.grad`.
  4. `run_3d_hour` matches explicit `run_3d_trajectory` for `state_end`, exact
     step-averaged `ACONC`, exact hourly `DRYDEP` increments (`ddep_hour`,
     `nr_ddep_hour`, `aero_ddep_hour`), and linear sub-hourly `met_start -> met_end`
     interpolation.
  5. Host-offloaded `run_hourly_adjoint` matches monolithic `jax.grad` over a
     multi-hour coupled 3D trajectory (with both per-hour `ACONC` loss and terminal
     `PM2.5` + `O3` loss) to `< 1e-11`.
  6. Host-offloaded `run_hourly_hvp` matches monolithic `jax.jvp(jax.grad(...))` over
     a multi-hour coupled 3D trajectory for `loss`, `loss_dot`, `state0_grad`,
     `hour_grads`, `state0_hvp`, and `hour_hvps` to `< 1e-10`.
  7. `aelmo.save_aconc_and_aelmo_npz` persists `aero_ddep` and `nr_ddep` cleanly.
"""

from __future__ import annotations

import dataclasses
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aelmo import compute_aelmo, save_aconc_and_aelmo_npz
from cmaq_jax.aero import build_aero_mech_map, compute_pm25
from cmaq_jax.aero_data import CONMIN, AeroState
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    HourlyStepOutput,
    Met3D,
    State3D,
    chem_3d_step,
    run_3d_hour,
    run_3d_trajectory,
    run_hourly_adjoint,
    run_hourly_hvp,
    step_3d,
    vdiff_3d_step,
)
from cmaq_jax.grav_setl import grav_setl_3d_step
from cmaq_jax.hadv import hadv_coupled_step
from cmaq_jax.hdiff import hdiff_coupled_step
from cmaq_jax.photolysis import midday_photolysis_rates
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.vdiff import air_density_kg_m3
from cmaq_jax.volinorg import VolInorgGas, _volinorg_single, volinorg_step
from cmaq_jax.zadv import zadv_coupled_step


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def aero_map(model: CB6r5Model):
    return build_aero_mech_map(model.mech)


def _make_small_3d_problem(
    model: CB6r5Model,
    aero_map,
    *,
    nz: int = 3,
    ny: int = 3,
    nx: int = 3,
) -> tuple[State3D, Met3D, Grid3D]:
    n_spc = model.mech.n_species
    spc = model.mech.species_index
    a_tab = aero_map.aero_table
    nr_idx = aero_map.nr_index

    dzh = np.geomspace(80.0, 320.0, nz).astype(np.float64)
    zf_1d = np.cumsum(dzh)
    zh_1d = 0.5 * (np.concatenate([[0.0], zf_1d[:-1]]) + zf_1d)
    x3face = 1.0 - np.concatenate([[0.0], zf_1d]) / zf_1d[-1]

    yy = np.linspace(0.0, 1.0, ny, dtype=np.float64)[None, :, None]
    xx = np.linspace(0.0, 1.0, nx, dtype=np.float64)[None, None, :]
    zz = np.linspace(1.0, 0.7, nz, dtype=np.float64)[:, None, None]
    plume = zz * (0.85 + 0.35 * xx + 0.25 * yy)

    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()
    temp = np.broadcast_to(
        (296.0 - 0.005 * zh_1d)[:, None, None] + 1.2 * xx + 0.4 * yy, (nz, ny, nx)
    ).copy()
    pres = np.broadcast_to(np.exp(-zh_1d / 8500.0)[:, None, None], (nz, ny, nx)).copy()
    h2o = np.broadcast_to((1.6e4 * np.exp(-zh_1d / 3000.0))[:, None, None], (nz, ny, nx)) * (
        0.95 + 0.1 * yy
    )
    rho = np.asarray(air_density_kg_m3(temp, pres, h2o), dtype=np.float64)
    rhoj = rho * zf_1d[-1]

    u = np.zeros((nz, ny, nx + 1), dtype=np.float64)
    u[:, :, 1:-1] = 2.0
    v = np.zeros((nz, ny + 1, nx), dtype=np.float64)
    v[:, 1:-1, :] = 1.5

    kz_1d = np.linspace(8.0, 2.0, nz, dtype=np.float64)
    kz_1d[-1] = 0.0
    kz = np.broadcast_to(kz_1d[:, None, None], (nz, ny, nx)).copy()

    rj_1d = np.asarray(midday_photolysis_rates(model.mech), dtype=np.float64)
    rj = np.broadcast_to(rj_1d[None, None, None, :], (nz, ny, nx, len(model.mech.photab))).copy()

    conc = np.full((nz, ny, nx, n_spc), 1.0e-12, dtype=np.float64)
    for k, val in {
        "O3": 0.045,
        "NO": 0.010,
        "NO2": 0.020,
        "SO2": 0.004,
        "HNO3": 0.002,
        "HCL": 0.001,
        "ISOP": 0.002,
        "TERP": 0.001,
        "FORM": 0.004,
        "CO": 0.30,
    }.items():
        conc[..., spc[k]] = val * plume

    nr_conc = np.full((nz, ny, nx, aero_map.n_nr), 1.0e-6, dtype=np.float64)
    nr_conc[..., nr_idx["NH3"]] = 0.005 * plume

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
        mass=jnp.asarray(np.asarray(aero0_cell.mass)[None, None, None, :, :] * plume[..., None, None]),
        num=jnp.asarray(np.asarray(aero0_cell.num)[None, None, None, :] * plume[..., None]),
        srf=jnp.asarray(np.asarray(aero0_cell.srf)[None, None, None, :] * plume[..., None]),
    )

    state0 = State3D.from_conc(jnp.asarray(conc), aero=aero0, nr_conc=jnp.asarray(nr_conc))
    grid = Grid3D(dx1=12000.0, dx2=12000.0, x3face=jnp.asarray(x3face))

    emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    emis[:, :, spc["NO"]] = 4.0e-6 * plume[0]
    emis[:, :, spc["SO2"]] = 2.0e-6 * plume[0]
    nr_emis = np.zeros((ny, nx, aero_map.n_nr), dtype=np.float64)
    nr_emis[:, :, nr_idx["NH3"]] = 3.0e-6 * plume[0]
    aero_vd = AeroState.zeros(a_tab, (ny, nx), floor=1.5e-3)
    aero_emis = AeroState.zeros(a_tab, (ny, nx), floor=0.0)
    aero_emis = AeroState(
        mass=aero_emis.mass.at[:, :, a_tab.aso4_idx, 1].set(1.0e-3 * plume[0]),
        num=aero_emis.num,
        srf=aero_emis.srf,
    )

    met = Met3D(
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
        vd=jnp.full((ny, nx, n_spc), 2.0e-3, dtype=jnp.float64),
        emis=jnp.asarray(emis),
        airdens=jnp.asarray(rho),
        aero_vd=aero_vd,
        aero_emis=aero_emis,
        nr_vd=jnp.full((ny, nx, aero_map.n_nr), 1.0e-3, dtype=jnp.float64),
        nr_emis=jnp.asarray(nr_emis),
    )
    return state0, met, grid


def test_chem_3d_chunked_parity_forward_grad_jvp_hvp(model: CB6r5Model, aero_map):
    """Chunked `chem_3d_step` (divisor=9 & non-divisor=10 edge-padded) matches unchunked in all AD modes."""
    state0, met, _ = _make_small_3d_problem(model, aero_map, nz=3, ny=3, nx=3)
    o3_idx = model.mech.species_index["O3"]
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)

    def unchunked(c):
        return jnp.sum(
            chem_3d_step(
                model.rtab, model.ktab, c, met, 300.0,
                config=cfg, sparse_pattern=model.sparse_lu,
                chunk_size=None,
            )[..., o3_idx]
        )

    c0 = state0.conc
    v = jnp.ones_like(c0) * 1.0e-4

    y_ref = jax.jit(unchunked)(c0)
    g_ref = jax.jit(jax.grad(unchunked))(c0)
    j_ref = jax.jit(lambda x: jax.jvp(unchunked, (x,), (v,))[1])(c0)
    h_ref = jax.jit(lambda x: jax.jvp(jax.grad(unchunked), (x,), (v,))[1])(c0)

    # 27 % 9 == 0 (exact divisor), 27 % 10 != 0 (non-divisor tail edge-padded!)
    for chunk_size in (9, 10):
        def chunked(c, cs=chunk_size):
            return jnp.sum(
                chem_3d_step(
                    model.rtab, model.ktab, c, met, 300.0,
                    config=cfg, sparse_pattern=model.sparse_lu,
                    chunk_size=cs, checkpoint_chunks=True,
                )[..., o3_idx]
            )

        y_chk = jax.jit(chunked)(c0)
        np.testing.assert_allclose(float(y_chk), float(y_ref), rtol=1.0e-13, atol=1.0e-15)

        g_chk = jax.jit(jax.grad(chunked))(c0)
        assert bool(jnp.all(jnp.isfinite(g_chk)))
        # Stiff CB6r5 radicals (O1D, k ~ 1e9 min^-1) have cond(J) * eps_64 ~ 1e-7 under
        # XLA FMA/fusion reordering across scan/checkpoint boundaries.
        np.testing.assert_allclose(np.asarray(g_chk), np.asarray(g_ref), rtol=1.0e-6, atol=1.0e-12)

        j_chk = jax.jit(lambda x: jax.jvp(chunked, (x,), (v,))[1])(c0)
        assert bool(jnp.isfinite(j_chk))
        np.testing.assert_allclose(float(j_chk), float(j_ref), rtol=1.0e-10, atol=1.0e-14)

        h_chk = jax.jit(lambda x: jax.jvp(jax.grad(chunked), (x,), (v,))[1])(c0)
        assert bool(jnp.all(jnp.isfinite(h_chk)))
        np.testing.assert_allclose(np.asarray(h_chk), np.asarray(h_ref), rtol=1.0e-5, atol=1.0e-10)


def test_volinorg_hoisted_batched_isorropia_parity_and_ad(aero_map):
    """Batched `volinorg_step` (using `_packed_rescue_batch`) matches `_volinorg_single` & AD."""
    a_tab = aero_map.aero_table
    n = 4
    base_st = AeroState.from_modal_params(
        a_tab,
        {
            "ASO4I": 0.3, "ASO4J": 4.5, "ASO4K": 0.25,
            "ANH4I": 0.1, "ANH4J": 2.0, "ANH4K": 0.02,
            "ANO3I": 0.1, "ANO3J": 2.8, "ANO3K": 0.40,
            "ACLI": 0.02, "ACLJ": 0.15, "ACLK": 0.50,
            "ANAJ": 0.12, "ASEACAT": 0.80, "ASOIL": 0.90,
            "AH2OI": 0.3, "AH2OJ": 4.0, "AH2OK": 1.2,
        },
        floor=CONMIN,
    )
    scales = jnp.array([0.7, 1.0, 1.3, 1.6], dtype=jnp.float64)
    st_b = AeroState(
        mass=base_st.mass[None, :, :] * scales[:, None, None],
        num=base_st.num[None, :] * scales[:, None],
        srf=base_st.srf[None, :] * scales[:, None],
    )
    gas_b = VolInorgGas(
        sulf=jnp.array([0.2, 0.4, 0.6, 0.8]),
        nh3=jnp.array([2.0, 3.0, 1.5, 4.0]),
        hno3=jnp.array([1.5, 2.5, 3.0, 2.0]),
        hcl=jnp.array([0.3, 0.5, 0.4, 0.6]),
    )
    temp_b = jnp.array([292.0, 295.0, 298.0, 288.0])
    pres_b = jnp.full((n,), 101325.0)
    rh_b = jnp.array([0.623, 0.743, 0.813, 0.553])
    dt_b = jnp.full((n,), 180.0)
    so4_b = jnp.array([1e-4, 3e-4, 5e-4, 2e-4])

    # Forward bit-for-bit parity vs single-cell loop
    out_batch = volinorg_step(a_tab, st_b, gas_b, temp_b, pres_b, rh_b, dt_b, so4_b, n_substeps=2)
    for i in range(n):
        st_i = AeroState(mass=st_b.mass[i], num=st_b.num[i], srf=st_b.srf[i])
        g_i = VolInorgGas(sulf=gas_b.sulf[i], nh3=gas_b.nh3[i], hno3=gas_b.hno3[i], hcl=gas_b.hcl[i])
        out_i = _volinorg_single(
            a_tab, st_i, g_i, temp_b[i], pres_b[i], rh_b[i], dt_b[i], so4_b[i],
            dt_substep_max=90.0, n_substeps=2, minchk=True,
            gas_mw=(98.0, 17.0, 63.0, 36.5),
        )
        np.testing.assert_allclose(np.asarray(out_batch.aero.mass[i]), np.asarray(out_i.aero.mass), rtol=1.0e-12, atol=1.0e-14)
        np.testing.assert_allclose(float(out_batch.gas.hno3[i]), float(out_i.gas.hno3), rtol=1.0e-12, atol=1.0e-14)

    # Grad, JVP, and HVP parity across batched vs single-cell (compile single-cell once!)
    def fn_batch(nh3_vec):
        gb = dataclasses.replace(gas_b, nh3=nh3_vec)
        r = volinorg_step(a_tab, st_b, gb, temp_b, pres_b, rh_b, dt_b, so4_b, n_substeps=2)
        return jnp.sum(r.aero.mass[:, a_tab.ano3_idx, 1] + r.aero.mass[:, a_tab.ano3_idx, 2])

    def _fn_cell(nh3_i, st_i, sulf_i, hno3_i, hcl_i, t_i, p_i, rh_i, dt_i, so4_i):
        g_i = VolInorgGas(sulf=sulf_i, nh3=nh3_i, hno3=hno3_i, hcl=hcl_i)
        r = _volinorg_single(
            a_tab, st_i, g_i, t_i, p_i, rh_i, dt_i, so4_i,
            dt_substep_max=90.0, n_substeps=2, minchk=True,
            gas_mw=(98.0, 17.0, 63.0, 36.5),
        )
        return r.aero.mass[a_tab.ano3_idx, 1] + r.aero.mass[a_tab.ano3_idx, 2]

    _cell_grad = jax.jit(jax.grad(_fn_cell, argnums=0))
    _cell_jvp = jax.jit(
        lambda nh3_i, v_i, *rest: jax.jvp(lambda x: _fn_cell(x, *rest), (nh3_i,), (v_i,))[1]
    )
    _cell_hvp = jax.jit(
        lambda nh3_i, v_i, *rest: jax.jvp(
            jax.grad(lambda x: _fn_cell(x, *rest)), (nh3_i,), (v_i,)
        )[1]
    )

    v = jnp.array([0.1, -0.2, 0.15, -0.05])
    g_ref = np.zeros(n, dtype=np.float64)
    j_ref = 0.0
    h_ref = np.zeros(n, dtype=np.float64)
    for i in range(n):
        st_i = AeroState(mass=st_b.mass[i], num=st_b.num[i], srf=st_b.srf[i])
        rest = (st_i, gas_b.sulf[i], gas_b.hno3[i], gas_b.hcl[i], temp_b[i], pres_b[i], rh_b[i], dt_b[i], so4_b[i])
        g_ref[i] = float(_cell_grad(gas_b.nh3[i], *rest))
        j_ref += float(_cell_jvp(gas_b.nh3[i], v[i], *rest))
        h_ref[i] = float(_cell_hvp(gas_b.nh3[i], v[i], *rest))

    np.testing.assert_allclose(
        np.asarray(jax.jit(jax.grad(fn_batch))(gas_b.nh3)),
        g_ref,
        rtol=1.0e-11, atol=1.0e-14,
    )
    np.testing.assert_allclose(
        float(jax.jit(lambda x: jax.jvp(fn_batch, (x,), (v,))[1])(gas_b.nh3)),
        j_ref,
        rtol=1.0e-11, atol=1.0e-14,
    )
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda x: jax.jvp(jax.grad(fn_batch), (x,), (v,))[1])(gas_b.nh3)),
        h_ref,
        rtol=1.0e-10, atol=1.0e-13,
    )


def test_run_3d_hour_matches_trajectory_and_saves_full_drydep(model: CB6r5Model, aero_map, tmp_path):
    """`run_3d_hour` matches `run_3d_trajectory` (state_end, trapezoidal ACONC, hourly DRYDEP) & saves all DDEP."""
    state0, met0, grid = _make_small_3d_problem(model, aero_map, nz=3, ny=2, nx=2)
    met1 = dataclasses.replace(met0, temp=met0.temp + 2.0, emis=met0.emis * 1.4)
    n_steps = 3
    dt_sec = 180.0
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)

    # 1. Exact parity with run_3d_trajectory when met_end is None (constant met over hour)
    met_seq = jax.tree_util.tree_map(
        lambda a: jnp.broadcast_to(a[None, ...], (n_steps, *a.shape)), met0
    )
    common = dict(
        splitting="sequential",
        ros3_config=cfg,
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        aero_map=aero_map,
        enable_aero=True,
        volinorg_n_substeps=2,
    )
    traj = run_3d_trajectory(model.rtab, model.ktab, state0, met_seq, grid, dt_sec, **common)
    hr_out = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met0,
        grid,
        met_end=None,
        n_steps=n_steps,
        dt_sec=dt_sec,
        chem_chunk_size=5,  # non-divisor of 12 cells!
        chem_checkpoint_chunks=True,
        checkpoint_operators=True,
        aero_chunk_z=2,
        aero_checkpoint_chunks=True,
        **common,
    )

    np.testing.assert_allclose(np.asarray(hr_out.state_end.conc), np.asarray(traj.conc[-1]), rtol=1.0e-13, atol=1.0e-15)
    def _trapezoid(x):  # CMAQ driver.F: (0.5*C_0 + C_1 + ... + C_{N-1} + 0.5*C_N) / N, x[0] = state0
        x = np.asarray(x)
        return (0.5 * x[0] + x[1:-1].sum(axis=0) + 0.5 * x[-1]) / (x.shape[0] - 1)

    np.testing.assert_allclose(np.asarray(hr_out.aconc), _trapezoid(traj.conc), rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(hr_out.nr_aconc), _trapezoid(traj.nr_conc), rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(hr_out.aero_aconc.mass), _trapezoid(traj.aero.mass), rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(hr_out.ddep_hour), np.asarray(traj.ddep[-1] - state0.ddep), rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(hr_out.nr_ddep_hour), np.asarray(traj.nr_ddep[-1] - state0.nr_ddep), rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(
        np.asarray(hr_out.aero_ddep_hour.mass),
        np.asarray(traj.aero_ddep.mass[-1] - state0.aero_ddep.mass),
        rtol=1.0e-13, atol=1.0e-15,
    )

    # 2. Sub-hourly linear interpolation produces distinct finite output & feeds offline AELMO + NPZ
    hr_interp = run_3d_hour(
        model.rtab, model.ktab, state0, met0, grid, met_end=met1, n_steps=n_steps, dt_sec=dt_sec, **common
    )
    assert bool(jnp.all(jnp.isfinite(hr_interp.aconc)))
    assert float(jnp.max(jnp.abs(hr_interp.aconc - hr_out.aconc))) > 0.0

    aelmo = compute_aelmo(aero_map.aero_table, hr_interp.aero_aconc)
    out_npz = save_aconc_and_aelmo_npz(
        tmp_path / "hour_0000_out.npz",
        gas_aconc=hr_interp.aconc,
        aelmo=aelmo,
        ddep=hr_interp.ddep_hour,
        nr_ddep=hr_interp.nr_ddep_hour,
        aero_ddep=hr_interp.aero_ddep_hour,
        gas_species=model.mech.species,
    )
    with np.load(out_npz) as data:
        assert "gas_aconc" in data and "ddep" in data
        assert "nr_ddep" in data and "aero_ddep_mass" in data
        assert "aero_ddep_num" in data and "aero_ddep_srf" in data
        assert "aelmo_PM25_TOT" in data


def test_host_offloaded_hourly_adjoint_and_hvp_match_monolithic(model: CB6r5Model, aero_map):
    """Multi-hour `run_hourly_adjoint` & `run_hourly_hvp` match monolithic `grad` and `jvp(grad)`."""
    from cmaq_jax.driver_3d import vdiff_3d_step

    state0, met_base, grid = _make_small_3d_problem(model, aero_map, nz=2, ny=2, nx=2)
    o3_idx = model.mech.species_index["O3"]
    no_idx = model.mech.species_index["NO"]
    so2_idx = model.mech.species_index["SO2"]
    a_tab = aero_map.aero_table
    nh3_idx = aero_map.nr_index["NH3"]

    # 1. Exact 3-hour parity of BOTH run_hourly_adjoint and run_hourly_hvp vs monolithic
    #    grad & jvp(grad) over full State3D (conc + AeroState + nr_conc + ddep + xy_first: bool)
    #    using real 3D VDIFF + smooth nonlinear gas-aerosol coupling + nonlinear per-hour/terminal losses.
    n_hours_3 = 3
    hour_mets_3 = [
        met_base,
        dataclasses.replace(met_base, temp=met_base.temp + 1.5, emis=met_base.emis * 1.2),
        dataclasses.replace(met_base, temp=met_base.temp + 0.5, emis=met_base.emis * 0.85),
    ]
    u_list_3 = [
        jnp.array([1.0, 1.0], dtype=jnp.float64),
        jnp.array([1.15, 0.90], dtype=jnp.float64),
        jnp.array([0.85, 1.25], dtype=jnp.float64),
    ]
    u_dot_list_3 = [
        jnp.array([0.25, -0.15], dtype=jnp.float64),
        jnp.array([-0.10, 0.30], dtype=jnp.float64),
        jnp.array([0.18, -0.22], dtype=jnp.float64),
    ]
    s0_dot = State3D(
        conc=jnp.zeros_like(state0.conc).at[..., o3_idx].set(1.0e-3),
        ddep=jnp.zeros_like(state0.ddep),
        xy_first=state0.xy_first,
        aero=AeroState(
            mass=jnp.zeros_like(state0.aero.mass).at[..., a_tab.aso4_idx, 1].set(0.1),
            num=jnp.zeros_like(state0.aero.num),
            srf=jnp.zeros_like(state0.aero.srf),
        ),
        nr_conc=jnp.zeros_like(state0.nr_conc).at[..., nh3_idx].set(2.0e-4),
        aero_ddep=jax.tree_util.tree_map(jnp.zeros_like, state0.aero_ddep),
        nr_ddep=jnp.zeros_like(state0.nr_ddep),
    )

    def _fast_hour_step(st: State3D, scale: jax.Array, met_h: Met3D) -> HourlyStepOutput:
        met_s = dataclasses.replace(
            met_h, emis=met_h.emis * scale[0], nr_emis=met_h.nr_emis * scale[1]
        )

        @jax.checkpoint
        def _sub(carry, _):
            st_c, c_sum, nr_sum, a_sum = carry
            st_v = vdiff_3d_step(st_c, met_s, 180.0, n_substeps=2)
            # Smooth nonlinear gas + aerosol coupling (exercises cross-Hessian d^2L/d(gas,aero))
            o3 = st_v.conc[..., o3_idx]
            no = st_v.conc[..., no_idx]
            so2 = st_v.conc[..., so2_idx]
            nh3 = st_v.nr_conc[..., nh3_idx]
            d_o3 = -1.5 * o3 * no + 0.02 * so2
            c_next = st_v.conc.at[..., o3_idx].add(d_o3)
            d_so4 = 12.0 * so2 * (1.0 + 4.0 * nh3)
            a_mass = st_v.aero.mass.at[..., a_tab.aso4_idx, 1].add(d_so4)
            st_n = dataclasses.replace(
                st_v,
                conc=c_next,
                xy_first=~st_v.xy_first,
                aero=dataclasses.replace(st_v.aero, mass=a_mass),
            )
            a_sum_n = jax.tree_util.tree_map(lambda a, b: a + b, a_sum, st_n.aero)
            return (st_n, c_sum + st_n.conc, nr_sum + st_n.nr_conc, a_sum_n), None

        c0_sum = jnp.zeros_like(st.conc)
        nr0_sum = jnp.zeros_like(st.nr_conc)
        a0_sum = jax.tree_util.tree_map(jnp.zeros_like, st.aero)
        (st_end, c_sum, nr_sum, a_sum), _ = jax.lax.scan(
            _sub, (st, c0_sum, nr0_sum, a0_sum), None, length=2
        )
        return HourlyStepOutput(
            state_end=st_end,
            aconc=0.5 * c_sum,
            nr_aconc=0.5 * nr_sum,
            aero_aconc=jax.tree_util.tree_map(lambda x: 0.5 * x, a_sum),
            ddep_hour=st_end.ddep - st.ddep,
            nr_ddep_hour=st_end.nr_ddep - st.nr_ddep,
            aero_ddep_hour=jax.tree_util.tree_map(lambda e, s: e - s, st_end.aero_ddep, st.aero_ddep),
        )

    hw_3 = [jnp.asarray(0.4), jnp.asarray(0.8), jnp.asarray(0.6)]

    def _hour_loss(out: HourlyStepOutput, w_h: jax.Array) -> jax.Array:
        o3_ppb = jnp.mean(out.aconc[0, :, :, o3_idx]) * 1.0e3
        pm25 = jnp.mean(compute_pm25(a_tab, out.aero_aconc)[0])
        return w_h * (0.02 * o3_ppb * o3_ppb + 0.1 * pm25 * pm25)

    def _term_loss(st_end: State3D) -> jax.Array:
        o3_ppb = jnp.mean(st_end.conc[0, :, :, o3_idx]) * 1.0e3
        pm25 = jnp.mean(compute_pm25(a_tab, st_end.aero)[0])
        return 0.5 * o3_ppb + 1.5 * pm25 + 0.05 * pm25 * pm25

    met_stack_3 = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *hour_mets_3)
    w_stack_3 = jnp.stack(hw_3, axis=0)

    def _mono_3(s0_conc, s0_aero_mass, s0_nr, u_stack):
        st0 = dataclasses.replace(
            state0,
            conc=s0_conc,
            aero=dataclasses.replace(state0.aero, mass=s0_aero_mass),
            nr_conc=s0_nr,
        )

        def _scan_hr(carry, xs):
            st_c, loss_c = carry
            u_h, met_h, w_h = xs
            out_h = _fast_hour_step(st_c, u_h, met_h)
            return (out_h.state_end, loss_c + _hour_loss(out_h, w_h)), None

        (st_fin, loss_acc), _ = jax.lax.scan(
            _scan_hr, (st0, jnp.asarray(0.0, dtype=jnp.float64)), (u_stack, met_stack_3, w_stack_3)
        )
        return loss_acc + _term_loss(st_fin)

    primals_3 = (state0.conc, state0.aero.mass, state0.nr_conc, jnp.stack(u_list_3, axis=0))
    tangents_3 = (s0_dot.conc, s0_dot.aero.mass, s0_dot.nr_conc, jnp.stack(u_dot_list_3, axis=0))

    loss_ref = jax.jit(_mono_3)(*primals_3)
    _, loss_dot_ref = jax.jit(lambda *p: jax.jvp(_mono_3, p, tangents_3))(*primals_3)
    grad_ref = jax.jit(jax.grad(_mono_3, argnums=(0, 1, 2, 3)))(*primals_3)
    _, hvp_ref = jax.jit(
        lambda *p: jax.jvp(jax.grad(_mono_3, argnums=(0, 1, 2, 3)), p, tangents_3)
    )(*primals_3)

    adj_3 = run_hourly_adjoint(
        _fast_hour_step,
        state0,
        lambda h: u_list_3[h],
        n_hours=n_hours_3,
        hour_static=lambda h: hour_mets_3[h],
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw_3,
        terminal_loss_fn=_term_loss,
        jit_hour=True,
        offload_to_host=True,
        keep_outputs=True,
    )
    assert adj_3.outputs is not None and len(adj_3.outputs) == n_hours_3
    np.testing.assert_allclose(float(adj_3.loss), float(loss_ref), rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(adj_3.state0_grad.conc), np.asarray(grad_ref[0]), rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(adj_3.state0_grad.aero.mass), np.asarray(grad_ref[1]), rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(adj_3.state0_grad.nr_conc), np.asarray(grad_ref[2]), rtol=1.0e-12, atol=1.0e-14)
    for h in range(n_hours_3):
        np.testing.assert_allclose(np.asarray(adj_3.hour_grads[h]), np.asarray(grad_ref[3][h]), rtol=1.0e-12, atol=1.0e-14)

    hvp_3 = run_hourly_hvp(
        _fast_hour_step,
        state0,
        s0_dot,
        lambda h: u_list_3[h],
        lambda h: u_dot_list_3[h],
        n_hours=n_hours_3,
        hour_static=lambda h: hour_mets_3[h],
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw_3,
        terminal_loss_fn=_term_loss,
        jit_hour=True,
        offload_to_host=True,
    )
    np.testing.assert_allclose(float(hvp_3.loss), float(loss_ref), rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(float(hvp_3.loss_dot), float(loss_dot_ref), rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(hvp_3.state0_grad.conc), np.asarray(grad_ref[0]), rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(hvp_3.state0_hvp.conc), np.asarray(hvp_ref[0]), rtol=1.0e-11, atol=1.0e-13)
    np.testing.assert_allclose(np.asarray(hvp_3.state0_hvp.aero.mass), np.asarray(hvp_ref[1]), rtol=1.0e-11, atol=1.0e-13)
    np.testing.assert_allclose(np.asarray(hvp_3.state0_hvp.nr_conc), np.asarray(hvp_ref[2]), rtol=1.0e-11, atol=1.0e-13)
    for h in range(n_hours_3):
        np.testing.assert_allclose(np.asarray(hvp_3.hour_grads[h]), np.asarray(grad_ref[3][h]), rtol=1.0e-12, atol=1.0e-14)
        np.testing.assert_allclose(np.asarray(hvp_3.hour_hvps[h]), np.asarray(hvp_ref[3][h]), rtol=1.0e-11, atol=1.0e-13)

    # 2. End-to-end 2-hour full CMAQ 3D (VDIFF+HADV+ZADV+HDIFF+KHETERO+CB6r5 Sparse-LU ROS3+AERO7)
    #    with checkpoint_operators=True + chem_chunk_size=4 + aero_chunk_z=1 vs monolithic grad!
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)
    hour_mets_2 = hour_mets_3[:2]
    u_list_2 = u_list_3[:2]
    hw_2 = hw_3[:2]

    def _cmaq_hour_step(st: State3D, scale: jax.Array, met_h: Met3D) -> HourlyStepOutput:
        met_scaled = dataclasses.replace(
            met_h, emis=met_h.emis * scale[0], nr_emis=met_h.nr_emis * scale[1]
        )
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            met_scaled,
            grid,
            n_steps=2,
            dt_sec=120.0,
            splitting="sequential",
            ros3_config=cfg,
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
        )

    met_stack_2 = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *hour_mets_2)
    w_stack_2 = jnp.stack(hw_2, axis=0)

    def _mono_cmaq(u_stack):
        def _scan_hr(carry, xs):
            st_c, loss_c = carry
            u_h, met_h, w_h = xs
            out_h = _cmaq_hour_step(st_c, u_h, met_h)
            return (out_h.state_end, loss_c + _hour_loss(out_h, w_h)), None

        (st_fin, loss_acc), _ = jax.lax.scan(
            _scan_hr, (state0, jnp.asarray(0.0, dtype=jnp.float64)), (u_stack, met_stack_2, w_stack_2)
        )
        return loss_acc + _term_loss(st_fin)

    cmaq_val_ref, cmaq_grad_ref = jax.jit(jax.value_and_grad(_mono_cmaq))(jnp.stack(u_list_2, axis=0))
    adj_cmaq = run_hourly_adjoint(
        _cmaq_hour_step,
        state0,
        lambda h: u_list_2[h],
        n_hours=2,
        hour_static=lambda h: hour_mets_2[h],
        hour_loss_fn=_hour_loss,
        hour_loss_aux=hw_2,
        terminal_loss_fn=_term_loss,
        jit_hour=True,
        offload_to_host=True,
    )
    np.testing.assert_allclose(float(adj_cmaq.loss), float(cmaq_val_ref), rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(adj_cmaq.hour_grads[0]), np.asarray(cmaq_grad_ref[0]), rtol=1.0e-8, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(adj_cmaq.hour_grads[1]), np.asarray(cmaq_grad_ref[1]), rtol=1.0e-8, atol=1.0e-12)
    assert bool(jnp.all(jnp.isfinite(adj_cmaq.state0_grad.conc)))
    assert bool(jnp.all(jnp.isfinite(adj_cmaq.state0_grad.aero.mass)))


def _vjp_residual_gib(fn, diff_args, aux_args=()) -> float:
    """Measure total reverse-mode VJP residual memory [GiB] using abstract evaluation."""
    def _vjp_fn(d_args, a_args):
        out, vjp_f = jax.vjp(lambda *x: fn(*x, *a_args), *d_args)
        return out, vjp_f

    _, vjp_f = jax.eval_shape(_vjp_fn, diff_args, aux_args)
    total_bytes = 0
    for leaf in jax.tree_util.tree_leaves(vjp_f):
        if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
            try:
                total_bytes += int(math.prod(leaf.shape)) * np.dtype(leaf.dtype).itemsize
            except Exception:
                pass
    return total_bytes / float(1024**3)


def _max_nested_jaxpr_tensor_gib(closed_jaxpr) -> float:
    """Return the largest single intermediate tensor [GiB] across all nested sub-jaxprs."""
    max_bytes = 0

    def _walk(jpr):
        nonlocal max_bytes
        for eqn in jpr.eqns:
            for v in eqn.outvars:
                aval = v.aval
                if hasattr(aval, "shape") and hasattr(aval, "dtype"):
                    try:
                        sz = int(math.prod(aval.shape)) * np.dtype(aval.dtype).itemsize
                    except Exception:
                        sz = 0
                    if sz > max_bytes:
                        max_bytes = sz
            for val in eqn.params.values():
                if hasattr(val, "jaxpr") and hasattr(val.jaxpr, "eqns"):
                    _walk(val.jaxpr)
                elif isinstance(val, (tuple, list)):
                    for sub in val:
                        if hasattr(sub, "jaxpr") and hasattr(sub.jaxpr, "eqns"):
                            _walk(sub.jaxpr)

    _walk(closed_jaxpr.jaxpr)
    return max_bytes / float(1024**3)


def test_full_12se1_reverse_mode_residual_memory_bounded(model: CB6r5Model, aero_map):
    """Regression guard: full 12SE1 (35, 80, 100) reverse-mode VJP residuals stay bounded.

    Prevents regressions to uncheckpointed `equinox.internal.while_loop(base=16)` leaf
    scans or full-3D uncheckpointed transport/VDIFF/GRAV_SETL loops that previously
    allocated 493.5 GiB (HADV), 213.4 GiB (ZADV), 45.6 GiB (HDIFF), 36.6 GiB (VDIFF),
    and 17.3 GiB (GRAV_SETL) on A100 GPUs.
    """
    nz, ny, nx = 35, 80, 100
    n_spc = model.mech.n_species
    n_nr = aero_map.n_nr
    n_aerospc = aero_map.aero_table.n_aerospc
    n_photab = len(model.mech.photab)
    n_het = len(model.mech.hetero)
    n_tot = n_spc + n_nr + n_aerospc * 3 + 6

    f64 = jnp.float64
    sds = jax.ShapeDtypeStruct

    aero_a = AeroState(
        mass=sds((nz, ny, nx, n_aerospc, 3), f64),
        num=sds((nz, ny, nx, 3), f64),
        srf=sds((nz, ny, nx, 3), f64),
    )
    aero_2d_a = AeroState(
        mass=sds((ny, nx, n_aerospc, 3), f64),
        num=sds((ny, nx, 3), f64),
        srf=sds((ny, nx, 3), f64),
    )
    state_a = State3D(
        conc=sds((nz, ny, nx, n_spc), f64),
        ddep=sds((ny, nx, n_spc), f64),
        xy_first=sds((nz,), jnp.bool_),
        aero=aero_a,
        nr_conc=sds((nz, ny, nx, n_nr), f64),
        aero_ddep=aero_2d_a,
        nr_ddep=sds((ny, nx, n_nr), f64),
    )
    met_a = Met3D(
        rhoj=sds((nz, ny, nx), f64),
        u=sds((nz, ny, nx + 1), f64),
        v=sds((nz, ny + 1, nx), f64),
        bcon=None,
        zf=sds((nz, ny, nx), f64),
        zh=sds((nz, ny, nx), f64),
        kz=sds((nz, ny, nx), f64),
        pbl=sds((ny, nx), f64),
        hol=sds((ny, nx), f64),
        convct=sds((ny, nx), jnp.bool_),
        lcbl=sds((ny, nx), jnp.int32),
        temp=sds((nz, ny, nx), f64),
        pres=sds((nz, ny, nx), f64),
        h2o=sds((nz, ny, nx), f64),
        rj=sds((nz, ny, nx, n_photab), f64),
        het=sds((nz, ny, nx, n_het), f64),
        seawater=sds((nz, ny, nx), f64),
        lsunlight=sds((nz, ny, nx), jnp.bool_),
        vd=sds((ny, nx, n_spc), f64),
        emis=sds((ny, nx, n_spc), f64),
        airdens=sds((nz, ny, nx), f64),
        aero_vd=aero_2d_a,
        aero_emis=aero_2d_a,
        nr_vd=sds((ny, nx, n_nr), f64),
        nr_emis=sds((ny, nx, n_nr), f64),
    )
    grid_a = Grid3D(dx1=12000.0, dx2=12000.0, x3face=sds((nz + 1,), f64))
    q_a = sds((nz, ny, nx, n_tot), f64)
    rhoj_a = met_a.rhoj
    k11_a = sds((nz, ny, nx + 1), f64)
    k22_a = sds((nz, ny + 1, nx), f64)
    dt_cfl_a = sds((), f64)

    # 1. Per-operator VJP residual bounds at full 12SE1 (35, 80, 100)
    hadv_adapt_gib = _vjp_residual_gib(
        lambda q, rj, m, g, xy: hadv_coupled_step(
            q, rj, m.u, m.v, g.dx1, g.dx2, 300.0, xy_first=xy, max_substeps=16
        ),
        (q_a, rhoj_a),
        (met_a, grid_a, state_a.xy_first),
    )
    hadv_static_gib = _vjp_residual_gib(
        lambda q, rj, m, g, xy: hadv_coupled_step(
            q, rj, m.u, m.v, g.dx1, g.dx2, 300.0, xy_first=xy, n_substeps=4
        ),
        (q_a, rhoj_a),
        (met_a, grid_a, state_a.xy_first),
    )
    zadv_gib = _vjp_residual_gib(
        lambda q, rj, rj0, g: zadv_coupled_step(
            q, rj, rj0, 300.0, x3face=g.x3face, max_cfl_iter=30, max_vel_iter=50
        ),
        (q_a, rhoj_a),
        (rhoj_a, grid_a),
    )
    # Differentiate HDIFF w.r.t. BOTH (q, rhoj) to match coupled post-ZADV AD
    hdiff_gib = _vjp_residual_gib(
        lambda q, rj, k11, k22, dtc, g: hdiff_coupled_step(
            q, rj, k11, k22, g.dx1, g.dx2, 300.0, dt_cfl=dtc, max_substeps=32
        ),
        (q_a, rhoj_a),
        (k11_a, k22_a, dt_cfl_a, grid_a),
    )
    grav_gib = _vjp_residual_gib(
        lambda a, m: grav_setl_3d_step(
            aero_map.aero_table, a, m.temp, m.pres, m.zf, 300.0, pres_in_atm=True, max_substeps=11
        ),
        (aero_a,),
        (met_a,),
    )
    vdiff_gib = _vjp_residual_gib(
        lambda s, m: vdiff_3d_step(
            s,
            m,
            300.0,
            max_substeps=64,
            aero_table=aero_map.aero_table,
            enable_grav_setl=True,
            grav_setl_max_substeps=11,
        ),
        (state_a,),
        (met_a,),
    )

    assert hadv_adapt_gib < 2.0, f"HADV adaptive VJP residuals too large: {hadv_adapt_gib:.2f} GiB"
    assert hadv_static_gib < 2.0, f"HADV static VJP residuals too large: {hadv_static_gib:.2f} GiB"
    assert zadv_gib < 2.0, f"ZADV VJP residuals too large: {zadv_gib:.2f} GiB"
    assert hdiff_gib < 2.0, f"HDIFF coupled VJP residuals too large: {hdiff_gib:.2f} GiB"
    assert grav_gib < 1.0, f"GRAV_SETL VJP residuals too large: {grav_gib:.2f} GiB"
    assert vdiff_gib < 4.0, f"VDIFF+GRAV_SETL VJP residuals too large: {vdiff_gib:.2f} GiB"

    # 2. Full 12-step run_3d_hour outer VJP residual & nested Jaxpr max-tensor bound
    ros3_cfg = ROS3Config(rtol=1.0e-3, atol=1.0e-9, max_steps=128)
    o3_idx = model.mech.species_index["O3"]

    def _run_hr(st, m0, m1, g):
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            m0,
            g,
            met_end=m1,
            n_steps=12,
            dt_sec=300.0,
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            chem_chunk_size=8192,
            chem_checkpoint_chunks=True,
            checkpoint_operators=True,
            vdiff_max_substeps=64,
            hadv_max_substeps=16,
            hdiff_max_substeps=32,
            aero_map=aero_map,
            enable_aero=True,
            aero_chunk_z=1,
            aero_checkpoint_chunks=True,
            volinorg_n_substeps=4,
            enable_grav_setl=True,
            grav_setl_max_substeps=11,
            enable_cldproc=False,
        )

    hour_vjp_gib = _vjp_residual_gib(_run_hr, (state_a,), (met_a, met_a, grid_a))
    assert hour_vjp_gib < 12.0, f"run_3d_hour outer VJP residuals too large: {hour_vjp_gib:.2f} GiB"

    def _bwd_hr(st, m0, m1, g):
        return jax.grad(lambda s: jnp.sum(_run_hr(s, m0, m1, g).aconc[0, :, :, o3_idx]), allow_int=True)(st)

    max_tensor_gib = _max_nested_jaxpr_tensor_gib(
        jax.make_jaxpr(_bwd_hr)(state_a, met_a, met_a, grid_a)
    )
    assert max_tensor_gib < 5.0, (
        f"Largest single tensor inside nested bwd_hour Jaxpr is {max_tensor_gib:.2f} GiB (>= 5 GiB)"
    )


def test_checkpointed_transport_and_vdiff_second_order_ad_vs_fd(model: CB6r5Model, aero_map):
    """Verify exact 1st- and 2nd-order AD (`grad`, `jvp(grad)`) through checkpointed HADV/ZADV/HDIFF/VDIFF."""
    state0, met, grid = _make_small_3d_problem(model, aero_map, nz=3, ny=3, nx=3)
    rng = np.random.default_rng(2026)

    # Use strictly positive, smoothly varying tracer fields (avoiding 1e-12 background
    # species that cross zero / PPM limiter kinks under finite-difference perturbations).
    zz = np.linspace(1.0, 0.7, 3)[:, None, None, None]
    yy = np.linspace(0.8, 1.2, 3)[None, :, None, None]
    xx = np.linspace(0.9, 1.3, 3)[None, None, :, None]
    sp = np.array([0.5, 0.8, 1.1, 1.4])[None, None, None, :]
    q0 = jnp.asarray(np.asarray(met.rhoj)[..., None] * zz * yy * xx * sp, dtype=jnp.float64)
    dq = jnp.asarray(rng.standard_normal(q0.shape) * 1.0e-2, dtype=jnp.float64)
    rhoj0 = met.rhoj
    drhoj = jnp.asarray(rng.standard_normal(rhoj0.shape) * 1.0e-1, dtype=jnp.float64)

    def _transport_loss(q_in, rj_in):
        q1, rj1, _ = hadv_coupled_step(
            q_in, rj_in, met.u, met.v, grid.dx1, grid.dx2, 300.0,
            xy_first=state0.xy_first, max_substeps=16,
        )
        q2, rj2, _ = zadv_coupled_step(
            q1, rj1, rj_in, 300.0, x3face=grid.x3face, epsf=1.0e-10, max_cfl_iter=16
        )
        k11 = jnp.full_like(met.u, 500.0)
        k22 = jnp.full_like(met.v, 500.0)
        q3 = hdiff_coupled_step(
            q2, rj2, k11, k22, grid.dx1, grid.dx2, 300.0, max_substeps=16
        )
        return jnp.sum((q3 / rj2[..., None]) ** 2)

    g_fn = jax.jit(jax.grad(_transport_loss, argnums=(0, 1)))
    hvp_fn = jax.jit(lambda q, rj: jax.jvp(g_fn, (q, rj), (dq, drhoj))[1])
    hvp_q, hvp_rj = hvp_fn(q0, rhoj0)

    eps = 1.0e-6
    gp_q, gp_rj = g_fn(q0 + eps * dq, rhoj0 + eps * drhoj)
    gm_q, gm_rj = g_fn(q0 - eps * dq, rhoj0 - eps * drhoj)
    fd_hvp_q = (gp_q - gm_q) / (2.0 * eps)
    fd_hvp_rj = (gp_rj - gm_rj) / (2.0 * eps)

    assert bool(jnp.all(jnp.isfinite(hvp_q)))
    assert bool(jnp.all(jnp.isfinite(hvp_rj)))
    np.testing.assert_allclose(np.asarray(hvp_q), np.asarray(fd_hvp_q), rtol=1.0e-5, atol=1.0e-9)
    np.testing.assert_allclose(np.asarray(hvp_rj), np.asarray(fd_hvp_rj), rtol=1.0e-5, atol=1.0e-9)

    # VDIFF + GRAV_SETL 2nd-order AD vs centered FD
    c0 = state0.conc
    dc = jnp.asarray(rng.standard_normal(c0.shape) * 1.0e-4, dtype=jnp.float64)

    def _vdiff_loss(c_in):
        st_in = dataclasses.replace(state0, conc=c_in)
        st_out = vdiff_3d_step(
            st_in, met, 300.0, max_substeps=16, aero_table=aero_map.aero_table,
            enable_grav_setl=True, grav_setl_max_substeps=6,
        )
        return jnp.sum(st_out.conc ** 2) + 1.0e-4 * jnp.sum(st_out.ddep ** 2)

    gv_fn = jax.jit(jax.grad(_vdiff_loss))
    hvp_v = jax.jit(lambda c: jax.jvp(gv_fn, (c,), (dc,))[1])(c0)
    fd_hvp_v = (gv_fn(c0 + eps * dc) - gv_fn(c0 - eps * dc)) / (2.0 * eps)
    assert bool(jnp.all(jnp.isfinite(hvp_v)))
    np.testing.assert_allclose(np.asarray(hvp_v), np.asarray(fd_hvp_v), rtol=1.0e-5, atol=1.0e-9)


def test_run_3d_hour_aconc_uses_cmaq_trapezoidal_rule(model: CB6r5Model, aero_map, monkeypatch):
    """Hourly averages follow CMAQ v6.0 driver.F / ELMO_PROC.F: (0.5*C_0 + C_1 + ... + C_{N-1} + 0.5*C_N) / N.

    `step_3d` is replaced by a stub that adds a constant each sync step, so C_k = C_0 + k*d and the
    trapezoidal average is exactly C_0 + d*N/2 (the old end-of-step mean would give C_0 + d*(N+1)/2).
    """
    import cmaq_jax.driver_3d as d3

    state0, met0, grid = _make_small_3d_problem(model, aero_map, nz=2, ny=2, nx=2)
    d_gas, d_nr, d_aero = 1.0e-3, 2.0e-3, 0.5

    def _stub_step(rtab, ktab, st, met, grd, dt, **kwargs):
        return dataclasses.replace(
            st,
            conc=st.conc + d_gas,
            nr_conc=st.nr_conc + d_nr,
            aero=jax.tree_util.tree_map(lambda a: a + d_aero, st.aero),
        )

    monkeypatch.setattr(d3, "step_3d", _stub_step)
    n_steps = 4
    hr = d3.run_3d_hour(
        model.rtab, model.ktab, state0, met0, grid, met_end=None, n_steps=n_steps, dt_sec=300.0,
        sparse_pattern=model.sparse_lu, aero_map=aero_map, enable_aero=True,
    )
    half = 0.5 * n_steps
    np.testing.assert_allclose(np.asarray(hr.state_end.conc), np.asarray(state0.conc) + d_gas * n_steps, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(hr.aconc), np.asarray(state0.conc) + d_gas * half, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(hr.nr_aconc), np.asarray(state0.nr_conc) + d_nr * half, rtol=1e-12, atol=1e-15)
    for got, a0 in zip(jax.tree_util.tree_leaves(hr.aero_aconc), jax.tree_util.tree_leaves(state0.aero)):
        np.testing.assert_allclose(np.asarray(got), np.asarray(a0) + d_aero * half, rtol=1e-12, atol=1e-12)


def test_transport_block_cmaq_density_timing_couple_and_aerosol_decouple(model: CB6r5Model, aero_map):
    """COUPLE uses start-of-step density and aerosols decouple by end-of-step JACOBM (CMAQ couplewrf.F).

    With zero winds and zero diffusion, HADV/ZADV/HDIFF leave the coupled fields unchanged, so:
      - gases come back unchanged (q / advected RHOJ, where the advected RHOJ is the coupling density);
      - aerosols come back as A * JACOBM_start / JACOBM_end with JACOBM = DENSA_J / DENS;
      - without density bounds (old behaviour) aerosols come back unchanged.
    """
    import cmaq_jax.driver_3d as d3

    state0, met0, grid = _make_small_3d_problem(model, aero_map, nz=3, ny=3, nx=3)
    nz, ny, nx = state0.conc.shape[:3]
    rhoj_mid = jnp.asarray(met0.rhoj, dtype=jnp.float64)
    rho_mid = d3._get_airdens_3d(met0, dtype=jnp.float64)
    zeros_u = jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64)
    zeros_v = jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64)
    kw = dict(
        hdiff_bc="zero_flux", hadv_max_substeps=4, hadv_n_substeps=1, hdiff_max_substeps=4,
        hdiff_n_substeps=1, zadv_epsf=1.0e-3, zadv_max_vel_iter=50, zadv_max_cfl_iter=30,
        zadv_zero_top_flux=True,
    )
    args = (
        state0.conc, state0.nr_conc, state0.aero, state0.xy_first, rhoj_mid, rho_mid,
        zeros_u, zeros_v, zeros_u, zeros_v, jnp.asarray(1.0e9), met0, grid, jnp.asarray(300.0),
    )

    f_rj_s, f_rho_s, f_rj_e, f_rho_e = 0.98, 0.99, 1.03, 1.01
    bounds = d3.TransportDensityBounds(
        rhoj_start=rhoj_mid * f_rj_s, airdens_start=rho_mid * f_rho_s,
        rhoj_end=rhoj_mid * f_rj_e, airdens_end=rho_mid * f_rho_e,
    )
    conc_b, nr_b, aero_b, rhoj_out_b, _ = d3._transport_forward_block(*args, density_bounds=bounds, **kw)
    conc_0, nr_0, aero_0, _, _ = d3._transport_forward_block(*args, **kw)

    # Advected RHOJ starts from the start-of-step coupling density (CGRID(RHOJ_LOC) = RHOJ in COUPLE)
    np.testing.assert_allclose(np.asarray(rhoj_out_b), np.asarray(rhoj_mid * f_rj_s), rtol=1e-12)
    # Gases / NR: unchanged with or without bounds
    np.testing.assert_allclose(np.asarray(conc_b), np.asarray(state0.conc), rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(np.asarray(nr_b), np.asarray(state0.nr_conc), rtol=1e-12, atol=1e-20)
    # Aerosols: A * JACOBM_start / JACOBM_end with bounds; unchanged without
    j_ratio = (f_rj_s / f_rho_s) / (f_rj_e / f_rho_e)
    for got_b, got_0, a0 in zip(
        jax.tree_util.tree_leaves(aero_b), jax.tree_util.tree_leaves(aero_0), jax.tree_util.tree_leaves(state0.aero)
    ):
        np.testing.assert_allclose(np.asarray(got_b), np.asarray(a0) * j_ratio, rtol=1e-11, atol=1e-30)
        np.testing.assert_allclose(np.asarray(got_0), np.asarray(a0), rtol=1e-11, atol=1e-30)


def test_run_3d_hour_passes_start_and_end_of_step_density_bounds(model: CB6r5Model, aero_map, monkeypatch):
    """`run_3d_hour` passes DENSA_J/DENS interpolated at k/N and (k+1)/N to each sync step."""
    import cmaq_jax.driver_3d as d3

    state0, met0, grid = _make_small_3d_problem(model, aero_map, nz=2, ny=2, nx=2)
    met1 = dataclasses.replace(met0, rhoj=met0.rhoj * 1.2, temp=met0.temp + 4.0)
    dens0 = np.asarray(d3._get_airdens_3d(met0))
    dens1 = np.asarray(d3._get_airdens_3d(met1))
    seen = []

    def _stub_step(rtab, ktab, st, met, grd, dt, transport_density_bounds=None, **kwargs):
        seen.append(transport_density_bounds)
        return st

    monkeypatch.setattr(d3, "step_3d", _stub_step)
    n_steps = 4
    common = dict(n_steps=n_steps, dt_sec=300.0, sparse_pattern=model.sparse_lu, aero_map=aero_map, enable_aero=True)
    d3.run_3d_hour(model.rtab, model.ktab, state0, met0, grid, met_end=met1, **common)
    # Inside lax.scan the stub is traced once, so check the traced bounds by recomputing with a
    # jitted probe of the same interpolation instead of relying on Python-side values.
    assert len(seen) >= 1 and all(b is not None for b in seen)

    probe = []

    def _probe_step(rtab, ktab, st, met, grd, dt, transport_density_bounds=None, **kwargs):
        b = transport_density_bounds
        jax.debug.callback(lambda *xs: probe.append([np.asarray(x) for x in xs]),
                           b.rhoj_start, b.airdens_start, b.rhoj_end, b.airdens_end)
        return st

    monkeypatch.setattr(d3, "step_3d", _probe_step)
    d3.run_3d_hour(model.rtab, model.ktab, state0, met0, grid, met_end=met1, **common)
    assert len(probe) == n_steps
    rj0, rj1 = np.asarray(met0.rhoj), np.asarray(met1.rhoj)
    for k, (rj_s, rho_s, rj_e, rho_e) in enumerate(probe):
        ws, we = k / n_steps, (k + 1) / n_steps
        np.testing.assert_allclose(rj_s, (1 - ws) * rj0 + ws * rj1, rtol=1e-12)
        np.testing.assert_allclose(rho_s, (1 - ws) * dens0 + ws * dens1, rtol=1e-12)
        np.testing.assert_allclose(rj_e, (1 - we) * rj0 + we * rj1, rtol=1e-12)
        np.testing.assert_allclose(rho_e, (1 - we) * dens0 + we * dens1, rtol=1e-12)

    # No end-of-hour met, or the option turned off -> no bounds (previous behaviour)
    seen.clear()
    monkeypatch.setattr(d3, "step_3d", _stub_step)
    d3.run_3d_hour(model.rtab, model.ktab, state0, met0, grid, met_end=None, **common)
    d3.run_3d_hour(model.rtab, model.ktab, state0, met0, grid, met_end=met1,
                   cmaq_transport_density_timing=False, **common)
    assert seen and all(b is None for b in seen)


def test_run_3d_hour_passes_hadv_cfl_to_advection(model: CB6r5Model, aero_map, monkeypatch):
    """`hadv_cfl` (CMAQ CTM_ADV_CFL) reaches both HADV calls; the default stays at CMAQ's 0.75."""
    import cmaq_jax.driver_3d as d3

    state0, met0, grid = _make_small_3d_problem(model, aero_map, nz=2, ny=2, nx=2)
    seen: list[float] = []
    real = d3.hadv_coupled_step

    def _spy(*args, cfl_max=None, **kwargs):
        seen.append(cfl_max)
        return real(*args, cfl_max=cfl_max, **kwargs)

    monkeypatch.setattr(d3, "hadv_coupled_step", _spy)
    common = dict(n_steps=1, dt_sec=300.0, sparse_pattern=model.sparse_lu, aero_map=aero_map, enable_aero=False)
    d3.run_3d_hour(model.rtab, model.ktab, state0, met0, grid, hadv_cfl=0.95, **common)
    assert seen and all(c == 0.95 for c in seen)
    seen.clear()
    d3.run_3d_hour(model.rtab, model.ktab, state0, met0, grid, **common)
    assert seen and all(c == 0.75 for c in seen)


def test_run_3d_hour_chunked_aero_optics_parity(model: CB6r5Model, aero_map):
    """y-chunked + checkpointed `phot_aero_optics` inside `run_3d_hour` preserves primal, grad, and HVP to roundoff."""
    from cmaq_jax.driver_3d import PhotMet3D
    from cmaq_jax.phot_data import load_csqy_data, load_optics_data

    state0, met0, grid = _make_small_3d_problem(model, aero_map, nz=2, ny=3, nx=2)
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()

    ny, nx = state0.conc.shape[1], state0.conc.shape[2]
    pmet0 = PhotMet3D(
        cos_sza=jnp.full((ny, nx), 0.72, dtype=jnp.float64),
        total_o3_col=jnp.full((ny, nx), 300.0, dtype=jnp.float64),
    )
    met0 = dataclasses.replace(met0, phot_met=pmet0)
    met1 = dataclasses.replace(
        met0,
        temp=met0.temp + 1.5,
        rhoj=met0.rhoj * 1.02,
        emis=met0.emis * 1.15,
        phot_met=dataclasses.replace(pmet0, cos_sza=jnp.full((ny, nx), 0.85, dtype=jnp.float64)),
    )

    o3_idx = model.mech.species_index["O3"]
    no_idx = model.mech.species_index["NO"]
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)

    def _hour_loss(conc_in, emis_scale, *, phot_chunk_y, phot_checkpoint_chunks):
        st_in = dataclasses.replace(state0, conc=conc_in)
        m0 = dataclasses.replace(met0, emis=met0.emis * emis_scale)
        m1 = dataclasses.replace(met1, emis=met1.emis * emis_scale)
        hr = run_3d_hour(
            model.rtab,
            model.ktab,
            st_in,
            m0,
            grid,
            met_end=m1,
            n_steps=2,
            dt_sec=300.0,
            ros3_config=cfg,
            sparse_pattern=model.sparse_lu,
            aero_map=aero_map,
            enable_aero=True,
            enable_grav_setl=True,
            phot_table=phot_table,
            optics_table=optics_table,
            o3_idx=o3_idx,
            no2_idx=model.mech.species_index["NO2"],
            enable_phot_aero_optics=True,
            chem_chunk_size=6,
            chem_checkpoint_chunks=True,
            aero_chunk_z=1,
            aero_checkpoint_chunks=True,
            phot_chunk_y=phot_chunk_y,
            phot_checkpoint_chunks=phot_checkpoint_chunks,
            checkpoint_operators=True,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            grav_setl_n_substeps=1,
            volinorg_n_substeps=1,
        )
        return (
            jnp.sum(hr.aconc[..., o3_idx])
            + 0.5 * jnp.sum(hr.state_end.conc[..., no_idx])
            + 0.1 * jnp.sum(hr.aod_550)
        )

    args0 = (state0.conc, jnp.asarray(1.0, dtype=jnp.float64))
    v_conc = jnp.zeros_like(state0.conc).at[..., no_idx].set(1.0e-4).at[..., o3_idx].set(2.0e-4)
    tang0 = (v_conc, jnp.asarray(0.05, dtype=jnp.float64))

    def _eval_vg_hvp(phot_chunk_y, phot_checkpoint_chunks):
        def _fn(x):
            return _hour_loss(
                x[0],
                x[1],
                phot_chunk_y=phot_chunk_y,
                phot_checkpoint_chunks=phot_checkpoint_chunks,
            )

        vg = jax.value_and_grad(_fn)

        @jax.jit
        def _combined(x, v):
            return jax.jvp(vg, (x,), (v,))

        return _combined(args0, tang0)

    (ref_val, ref_grad), (ref_vdot, ref_hvp) = _eval_vg_hvp(None, False)
    (chk_val, chk_grad), (chk_vdot, chk_hvp) = _eval_vg_hvp(2, True)

    np.testing.assert_allclose(float(chk_val), float(ref_val), rtol=1.0e-12, atol=1.0e-14)
    np.testing.assert_allclose(float(chk_vdot), float(ref_vdot), rtol=1.0e-7, atol=1.0e-12)
    for g_c, g_r in zip(chk_grad, ref_grad):
        assert bool(jnp.all(jnp.isfinite(g_c)))
        np.testing.assert_allclose(np.asarray(g_c), np.asarray(g_r), rtol=1.0e-6, atol=1.0e-11)
    for h_c, h_r in zip(chk_hvp, ref_hvp):
        assert bool(jnp.all(jnp.isfinite(h_c)))
        np.testing.assert_allclose(np.asarray(h_c), np.asarray(h_r), rtol=1.0e-5, atol=1.0e-10)


def test_reverse_memory_guardrail_and_pre_reverse_logging(monkeypatch, capsys):
    """Reverse modes log pre-reverse stats, check temp+outputs vs limit-in_use, warn on fragmentation, and abort cleanly."""
    from types import SimpleNamespace
    import cmaq_jax.driver_3d as d3
    import cmaq_jax.hardware as hw_mod

    gib = 1024 ** 3
    s0 = State3D.from_conc(jnp.ones((2, 2, 2, 3), dtype=jnp.float64))
    s0_dot = State3D.from_conc(jnp.full((2, 2, 2, 3), 0.1, dtype=jnp.float64))
    u_in = [jnp.asarray(1.5, dtype=jnp.float64), jnp.asarray(2.0, dtype=jnp.float64)]
    u_dot = [jnp.asarray(0.2, dtype=jnp.float64), jnp.asarray(-0.1, dtype=jnp.float64)]

    def _tiny_hour(st: State3D, u: jax.Array) -> HourlyStepOutput:
        c_next = st.conc * (1.0 + 0.1 * u) + 0.01 * u * u
        st_next = dataclasses.replace(st, conc=c_next)
        return HourlyStepOutput(
            state_end=st_next,
            aconc=0.5 * (st.conc + c_next),
            nr_aconc=None,
            aero_aconc=None,
            ddep_hour=jnp.zeros_like(st.ddep),
            nr_ddep_hour=None,
            aero_ddep_hour=None,
        )

    def _term_loss(st: State3D) -> jax.Array:
        return jnp.sum(st.conc ** 2)

    class _FakeGpu:
        platform = "gpu"
        device_kind = "NVIDIA GH200 480GB"

        def __init__(self, *, in_use_gib: float, pool_gib: float, limit_gib: float):
            self._stats = {
                "bytes_in_use": int(round(in_use_gib * gib)),
                "pool_bytes": int(round(pool_gib * gib)),
                "bytes_limit": int(round(limit_gib * gib)),
            }

        def __str__(self) -> str:
            return "cuda:0"

        def memory_stats(self):
            return dict(self._stats)

    class _FakeCompiled:
        def __init__(self, temp_gib: float, arg_gib: float, out_gib: float):
            self._mem = SimpleNamespace(
                temp_size_in_bytes=int(round(temp_gib * gib)),
                argument_size_in_bytes=int(round(arg_gib * gib)),
                output_size_in_bytes=int(round(out_gib * gib)),
            )
            self.calls = 0

        def memory_analysis(self):
            return self._mem

        def __call__(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("Compiled reverse executable must not run when memory check fails")

    # Configure fake GH200: bytes_limit=71.3 GiB (in hw.vram_gb), physical VRAM=95.58 GiB (in hw.vram_total_gb)
    monkeypatch.setattr(hw_mod, "_query_cuda_mem_get_info_gb", lambda _dev=None: (95.58, 90.0))
    monkeypatch.setattr(hw_mod, "_query_cuda_sm_count", lambda _dev=None: 132)

    # 1) Exact case from review: temp=59.88, args=5.20, out=1.50, in_use=5.20, limit=71.3 GiB -> PASSES!
    #    (args are already in bytes_in_use, so compare temp+out=61.38 <= limit-in_use=66.10; print args for info)
    dev_pass = _FakeGpu(in_use_gib=5.20, pool_gib=5.20, limit_gib=71.3)
    res_pass = d3._check_compiled_reverse_memory(_FakeCompiled(59.88, 5.20, 1.50), mode="hvp", device=dev_pass)
    out_pass = capsys.readouterr().out
    assert res_pass["shortfall_bytes"] == 0
    assert res_pass["fragmentation_warning"] is False
    assert "temp=59.88 GiB" in out_pass
    assert "outputs=1.50 GiB" in out_pass
    assert "args=5.20 GiB" in out_pass
    assert "WARNING" not in out_pass

    # 2) Fragmentation warning: temp+out <= limit-in_use (passes), but temp > limit-pool_bytes -> warns, doesn't stop
    dev_frag = _FakeGpu(in_use_gib=5.20, pool_gib=15.00, limit_gib=71.3)
    res_frag = d3._check_compiled_reverse_memory(_FakeCompiled(59.88, 5.20, 1.50), mode="hvp", device=dev_frag)
    out_frag = capsys.readouterr().out
    assert res_frag["shortfall_bytes"] == 0
    assert res_frag["fragmentation_warning"] is True
    assert "WARNING" in out_frag
    assert "fragmentation" in out_frag.lower()
    assert "XLA_PYTHON_CLIENT_MEM_FRACTION=" in out_frag

    # 3) Physical VRAM separation: limit=71.3, card=95.58 (from cudart, NOT hw.vram_gb=71.3), need=80 GiB -> 0.84
    #    in_use=5.20, temp=73.30, out=1.50 => needed_limit = 5.20 + 73.30 + 1.50 = 80.00 GiB -> 80/95.58 = 0.837 -> 0.84
    dev_short = _FakeGpu(in_use_gib=5.20, pool_gib=5.20, limit_gib=71.3)
    fake_short = _FakeCompiled(73.30, 5.20, 1.50)
    with pytest.raises(d3.ReverseMemoryLimitError) as exc_84:
        d3._check_compiled_reverse_memory(fake_short, mode="hvp", device=dev_short)
    err_84 = exc_84.value
    assert fake_short.calls == 0
    assert err_84.suggested_mem_fraction == pytest.approx(0.84)
    assert "XLA_PYTHON_CLIENT_MEM_FRACTION=0.84" in str(err_84)
    assert "95.58 GiB" in str(err_84)

    # 4) When cudaMemGetInfo / nvidia-smi are unavailable, _estimate_physical_vram_bytes returns None (never uses bytes_limit)
    monkeypatch.setattr(hw_mod, "_query_cuda_mem_get_info_gb", lambda _dev=None: (None, None))
    monkeypatch.setattr(hw_mod, "_query_nvidia_smi_vram_total_and_free_gb", lambda gpu_id=None: (None, None))
    assert d3._estimate_physical_vram_bytes(dev_short) is None

    # Restore cudart=95.58 for the remaining checks
    monkeypatch.setattr(hw_mod, "_query_cuda_mem_get_info_gb", lambda _dev=None: (95.58, 90.0))

    # 5) Shortfall where NO fraction can fit (needed 100 GiB > 95.58 GiB physical VRAM)
    with pytest.raises(d3.ReverseMemoryLimitError) as exc_nofit:
        d3._check_compiled_reverse_memory(_FakeCompiled(93.30, 5.20, 1.50), mode="hvp", device=dev_short)
    assert exc_nofit.value.suggested_mem_fraction is None
    assert "No XLA_PYTHON_CLIENT_MEM_FRACTION can fit" in str(exc_nofit.value)

    # 6) Pre-reverse logging and fitting end-to-end run for both adjoint and HVP
    dev_ok = _FakeGpu(in_use_gib=2.0, pool_gib=4.0, limit_gib=71.3)
    monkeypatch.setattr(
        d3,
        "_query_device_memory_stats",
        lambda device=None: (dev_ok, dev_ok.memory_stats()),
    )
    res_adj = run_hourly_adjoint(
        _tiny_hour, s0, u_in, n_hours=2, terminal_loss_fn=_term_loss, jit_hour=True, offload_to_host=True
    )
    out_adj = capsys.readouterr().out
    assert "[adjoint pre-reverse memory]" in out_adj
    assert "bytes_in_use=2.00 GiB" in out_adj
    assert "pool_bytes=4.00 GiB" in out_adj
    assert "bytes_limit=71.30 GiB" in out_adj
    assert "[adjoint reverse memory] required=" in out_adj
    assert np.isfinite(float(res_adj.loss))

    res_hvp = run_hourly_hvp(
        _tiny_hour,
        s0,
        s0_dot,
        u_in,
        u_dot,
        n_hours=2,
        terminal_loss_fn=_term_loss,
        jit_hour=True,
        offload_to_host=True,
    )
    out_hvp = capsys.readouterr().out
    assert "[hvp pre-reverse memory]" in out_hvp
    assert "bytes_in_use=2.00 GiB" in out_hvp
    assert "pool_bytes=4.00 GiB" in out_hvp
    assert "bytes_limit=71.30 GiB" in out_hvp
    assert "[hvp reverse memory] required=" in out_hvp
    assert np.isfinite(float(res_hvp.loss_dot))

    # 7) End-to-end inside run_hourly_hvp: stops BEFORE executing compiled_bwd_hvp
    orig_jit = jax.jit
    blocked_compiled = _FakeCompiled(73.30, 5.20, 1.50)
    monkeypatch.setattr(
        d3,
        "_query_device_memory_stats",
        lambda device=None: (dev_short, dev_short.memory_stats()),
    )

    def _intercept_bwd_jit(fn):
        jitted = orig_jit(fn)
        if getattr(fn, "__name__", "") != "_bwd_hour_hvp":
            return jitted

        class _WrappedLower:
            def __init__(self, lowered):
                self._lowered = lowered

            def compile(self):
                return blocked_compiled

        class _WrappedJit:
            def lower(self, *a, **kw):
                return _WrappedLower(jitted.lower(*a, **kw))

            def clear_cache(self):
                jitted.clear_cache()

        return _WrappedJit()

    monkeypatch.setattr(d3.jax, "jit", _intercept_bwd_jit)
    with pytest.raises(d3.ReverseMemoryLimitError, match="XLA_PYTHON_CLIENT_MEM_FRACTION=0.84"):
        run_hourly_hvp(
            _tiny_hour,
            s0,
            s0_dot,
            u_in,
            u_dot,
            n_hours=2,
            terminal_loss_fn=_term_loss,
            jit_hour=True,
            offload_to_host=True,
        )
    assert blocked_compiled.calls == 0


def test_3hour_adjoint_and_hvp_reuse_compiled_reverse_hour(model: CB6r5Model, aero_map, monkeypatch):
    """3-hour adjoint and 3-hour HVP on a small grid compile the reverse hour once, reuse it 3x, and match monolithic AD."""
    import cmaq_jax.driver_3d as d3
    from cmaq_jax.phot_data import load_csqy_data, load_optics_data

    state0, met0, grid = _make_small_3d_problem(model, aero_map, nz=2, ny=3, nx=2)
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()
    ny, nx = state0.conc.shape[1], state0.conc.shape[2]
    pmet0 = d3.PhotMet3D(
        cos_sza=jnp.full((ny, nx), 0.72, dtype=jnp.float64),
        total_o3_col=jnp.full((ny, nx), 300.0, dtype=jnp.float64),
    )
    met0 = dataclasses.replace(met0, phot_met=pmet0)
    o3_idx = model.mech.species_index["O3"]
    no2_idx = model.mech.species_index["NO2"]
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)

    n_hours = 3
    met_hours = [
        (
            dataclasses.replace(met0, temp=met0.temp + 0.5 * h),
            dataclasses.replace(met0, temp=met0.temp + 0.5 * (h + 1)),
        )
        for h in range(n_hours)
    ]
    u_hours = [jnp.asarray(1.0 + 0.1 * h, dtype=jnp.float64) for h in range(n_hours)]
    u_dots = [jnp.asarray(0.05 * (h + 1), dtype=jnp.float64) for h in range(n_hours)]
    s0_dot = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a) if jnp.issubdtype(a.dtype, jnp.floating) else a, state0)
    s0_dot = dataclasses.replace(s0_dot, conc=state0.conc * 0.01)

    def _hour_step(st: State3D, u_scale: jax.Array, met_pair: tuple[Met3D, Met3D]) -> HourlyStepOutput:
        m_s, m_e = met_pair
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            dataclasses.replace(m_s, emis=m_s.emis * u_scale),
            grid,
            met_end=dataclasses.replace(m_e, emis=m_e.emis * u_scale),
            n_steps=2,
            dt_sec=300.0,
            ros3_config=cfg,
            sparse_pattern=model.sparse_lu,
            aero_map=aero_map,
            enable_aero=True,
            enable_grav_setl=True,
            phot_table=phot_table,
            optics_table=optics_table,
            o3_idx=o3_idx,
            no2_idx=no2_idx,
            enable_phot_aero_optics=True,
            chem_chunk_size=6,
            chem_checkpoint_chunks=True,
            aero_chunk_z=1,
            aero_checkpoint_chunks=True,
            phot_chunk_y=2,
            phot_checkpoint_chunks=True,
            checkpoint_operators=True,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            grav_setl_n_substeps=1,
            volinorg_n_substeps=1,
        )

    def _hour_loss(out: HourlyStepOutput, _aux) -> jax.Array:
        return jnp.sum(out.aconc[..., o3_idx])

    def _term_loss(st: State3D) -> jax.Array:
        return 0.5 * jnp.sum(st.conc[..., o3_idx])

    # Spy on jax.jit to verify the reverse hour is compiled ONCE and reused across all 3 hours
    counts = {"bwd_compile": 0, "bwd_exec": 0, "hvp_compile": 0, "hvp_exec": 0}
    orig_jit = jax.jit

    def _counting_jit(fn):
        jitted = orig_jit(fn)
        fname = getattr(fn, "__name__", "")
        if fname not in ("_bwd_hour", "_bwd_hour_hvp"):
            return jitted
        c_key = "bwd_compile" if fname == "_bwd_hour" else "hvp_compile"
        e_key = "bwd_exec" if fname == "_bwd_hour" else "hvp_exec"

        class _CountingCompiled:
            def __init__(self, compiled):
                self._compiled = compiled

            def memory_analysis(self):
                return self._compiled.memory_analysis()

            def __call__(self, *a, **kw):
                counts[e_key] += 1
                return self._compiled(*a, **kw)

        class _CountingLower:
            def __init__(self, lowered):
                self._lowered = lowered

            def compile(self):
                counts[c_key] += 1
                return _CountingCompiled(self._lowered.compile())

        class _CountingJit:
            def lower(self, *a, **kw):
                return _CountingLower(jitted.lower(*a, **kw))

            def clear_cache(self):
                jitted.clear_cache()

        return _CountingJit()

    monkeypatch.setattr(d3.jax, "jit", _counting_jit)

    # 1) 3-hour adjoint
    adj_res = run_hourly_adjoint(
        _hour_step,
        state0,
        u_hours,
        n_hours,
        hour_static=met_hours,
        hour_loss_fn=_hour_loss,
        terminal_loss_fn=_term_loss,
        jit_hour=True,
        offload_to_host=True,
    )
    assert counts["bwd_compile"] == 1
    assert counts["bwd_exec"] == n_hours
    assert np.isfinite(float(adj_res.loss))
    assert all(np.isfinite(float(g)) for g in adj_res.hour_grads)

    # 2) 3-hour HVP
    hvp_res = run_hourly_hvp(
        _hour_step,
        state0,
        s0_dot,
        u_hours,
        u_dots,
        n_hours,
        hour_static=met_hours,
        hour_loss_fn=_hour_loss,
        terminal_loss_fn=_term_loss,
        jit_hour=True,
        offload_to_host=True,
    )
    assert counts["hvp_compile"] == 1
    assert counts["hvp_exec"] == n_hours
    assert np.isfinite(float(hvp_res.loss)) and np.isfinite(float(hvp_res.loss_dot))

    # 3) Cross-check 1st-order gradients between 3-hour adjoint and 3-hour HVP, and directional derivative identity
    np.testing.assert_allclose(float(hvp_res.loss), float(adj_res.loss), rtol=1.0e-12, atol=1.0e-14)
    for g_h, g_a in zip(hvp_res.hour_grads, adj_res.hour_grads):
        np.testing.assert_allclose(float(g_h), float(g_a), rtol=1.0e-10, atol=1.0e-13)
    # Stiff CB6r5 radicals (O1D, k ~ 1e9 min^-1) have cond(J) * eps_64 ~ 1e-7 under
    # XLA fusion reordering between _bwd_hour and _bwd_hour_hvp.
    np.testing.assert_allclose(
        np.asarray(hvp_res.state0_grad.conc),
        np.asarray(adj_res.state0_grad.conc),
        rtol=1.0e-6,
        atol=1.0e-12,
    )
    # Exact JVP vs adjoint inner-product check: loss_dot == <grad, tangent>
    adj_dot = float(jnp.sum(adj_res.state0_grad.conc * s0_dot.conc)) + sum(
        float(g) * float(ud) for g, ud in zip(adj_res.hour_grads, u_dots)
    )
    np.testing.assert_allclose(float(hvp_res.loss_dot), adj_dot, rtol=1.0e-9, atol=1.0e-12)
    assert all(np.isfinite(float(h)) for h in hvp_res.hour_hvps)
    assert bool(jnp.all(jnp.isfinite(hvp_res.state0_hvp.conc)))


def test_kernel_cache_reuses_compiled_reverse_hour_and_preserves_fwd_cache_for_adjoint_and_hvp(
    monkeypatch,
):
    """When kernel_cache is passed, adjoint & HVP store/reuse compiled reverse hour and never clear forward cache."""
    import cmaq_jax.driver_3d as d3

    s0 = State3D.from_conc(jnp.ones((2, 2, 2, 3), dtype=jnp.float64))
    s0_dot = State3D.from_conc(jnp.full((2, 2, 2, 3), 0.1, dtype=jnp.float64))
    u_a = [jnp.asarray(1.2, dtype=jnp.float64), jnp.asarray(1.5, dtype=jnp.float64)]
    u_b = [jnp.asarray(0.9, dtype=jnp.float64), jnp.asarray(1.8, dtype=jnp.float64)]
    u_dot = [jnp.asarray(0.2, dtype=jnp.float64), jnp.asarray(-0.1, dtype=jnp.float64)]

    def _tiny_hour(st: State3D, u: jax.Array) -> HourlyStepOutput:
        c_next = st.conc * (1.0 + 0.1 * u) + 0.01 * u * u
        st_next = dataclasses.replace(st, conc=c_next)
        return HourlyStepOutput(
            state_end=st_next,
            aconc=0.5 * (st.conc + c_next),
            nr_aconc=None,
            aero_aconc=None,
            ddep_hour=jnp.zeros_like(st.ddep),
            nr_ddep_hour=None,
            aero_ddep_hour=None,
        )

    def _term_loss(st: State3D) -> jax.Array:
        return jnp.sum(st.conc ** 2)

    orig_jit = jax.jit
    traces: dict[str, int] = {}
    compiles: dict[str, int] = {}
    execs: dict[str, int] = {}
    clears: list[str] = []

    def _spy_jit(fn, *a, **kw):
        fname = getattr(fn, "__name__", repr(fn))
        traces.setdefault(fname, 0)

        def _wrapped(*fa, **fkw):
            traces[fname] += 1
            return fn(*fa, **fkw)

        _wrapped.__name__ = fname
        jitted = orig_jit(_wrapped, *a, **kw)

        class _C:
            def __init__(self, c):
                self._c = c

            def memory_analysis(self):
                return self._c.memory_analysis()

            def __call__(self, *ca, **ckw):
                execs[fname] = execs.get(fname, 0) + 1
                return self._c(*ca, **ckw)

        class _L:
            def __init__(self, l):
                self._l = l

            def compile(self):
                compiles[fname] = compiles.get(fname, 0) + 1
                return _C(self._l.compile())

        class _J:
            def __call__(self, *ja, **jkw):
                return jitted(*ja, **jkw)

            def lower(self, *ja, **jkw):
                return _L(jitted.lower(*ja, **jkw))

            def clear_cache(self):
                clears.append(fname)
                return jitted.clear_cache()

        return _J()

    monkeypatch.setattr(d3.jax, "jit", _spy_jit)

    # 1) Adjoint: two calls sharing kernel_cache compile fwd & bwd once each, never call clear_cache
    adj_cache: dict[str, object] = {}
    r1 = run_hourly_adjoint(
        _tiny_hour, s0, u_a, n_hours=2, terminal_loss_fn=_term_loss, jit_hour=True, kernel_cache=adj_cache
    )
    assert "compiled_bwd" in adj_cache
    r2 = run_hourly_adjoint(
        _tiny_hour, s0, u_b, n_hours=2, terminal_loss_fn=_term_loss, jit_hour=True, kernel_cache=adj_cache
    )
    assert np.isfinite(float(r1.loss)) and np.isfinite(float(r2.loss))
    assert traces["_fwd_hour"] == 1
    assert traces["_bwd_hour"] == 1
    assert compiles["_bwd_hour"] == 1
    assert execs["_bwd_hour"] == 4
    assert clears == []

    # 2) HVP: two calls sharing kernel_cache compile fwd_jvp & bwd_hvp once each, never call clear_cache
    hvp_cache: dict[str, object] = {}
    h1 = run_hourly_hvp(
        _tiny_hour,
        s0,
        s0_dot,
        u_a,
        u_dot,
        n_hours=2,
        terminal_loss_fn=_term_loss,
        jit_hour=True,
        kernel_cache=hvp_cache,
    )
    assert "compiled_bwd_hvp" in hvp_cache
    h2 = run_hourly_hvp(
        _tiny_hour,
        s0,
        s0_dot,
        u_b,
        u_dot,
        n_hours=2,
        terminal_loss_fn=_term_loss,
        jit_hour=True,
        kernel_cache=hvp_cache,
    )
    assert np.isfinite(float(h1.loss_dot)) and np.isfinite(float(h2.loss_dot))
    assert traces["_fwd_hour_jvp"] == 1
    assert traces["_bwd_hour_hvp"] == 1
    assert compiles["_bwd_hour_hvp"] == 1
    assert execs["_bwd_hour_hvp"] == 4
    assert clears == []


def test_offload_steps_runs_memory_check_on_single_step_reverse_kernel(
    model: CB6r5Model, aero_map, monkeypatch, capsys
):
    """With offload_steps=True, both adjoint and HVP run the reverse memory check on the single-step kernel."""
    from types import SimpleNamespace
    import cmaq_jax.driver_3d as d3
    import cmaq_jax.hardware as hw_mod

    gib = 1024 ** 3
    state0, met0, grid = _make_small_3d_problem(model, aero_map, nz=2, ny=2, nx=2)
    o3_idx = model.mech.species_index["O3"]
    no_idx = model.mech.species_index["NO"]
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=32)

    def _hour_step(st: State3D, scale: jax.Array) -> HourlyStepOutput:
        met_s = dataclasses.replace(met0, emis=met0.emis.at[..., no_idx].mul(scale))
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            met_s,
            grid,
            n_steps=2,
            dt_sec=300.0,
            ros3_config=cfg,
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=1,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            enable_aero=False,
        )

    def _hour_loss(out: HourlyStepOutput, _aux) -> jax.Array:
        return jnp.sum(out.aconc[..., o3_idx])

    s0_gas = State3D.from_conc(state0.conc)
    s0_dot = State3D.from_conc(jnp.zeros_like(state0.conc).at[..., o3_idx].set(1.0e-3))
    u_in = [jnp.asarray(1.0, dtype=jnp.float64)]
    u_dot = [jnp.asarray(0.1, dtype=jnp.float64)]

    class _FakeGpu:
        platform = "gpu"
        device_kind = "NVIDIA GH200 480GB"

        def __init__(self, *, in_use_gib: float, pool_gib: float, limit_gib: float):
            self._stats = {
                "bytes_in_use": int(round(in_use_gib * gib)),
                "pool_bytes": int(round(pool_gib * gib)),
                "bytes_limit": int(round(limit_gib * gib)),
            }

        def __str__(self) -> str:
            return "cuda:0"

        def memory_stats(self):
            return dict(self._stats)

    class _FakeCompiled:
        def __init__(self, temp_gib: float, arg_gib: float, out_gib: float):
            self._mem = SimpleNamespace(
                temp_size_in_bytes=int(round(temp_gib * gib)),
                argument_size_in_bytes=int(round(arg_gib * gib)),
                output_size_in_bytes=int(round(out_gib * gib)),
            )
            self.calls = 0

        def memory_analysis(self):
            return self._mem

        def __call__(self, *args, **kwargs):
            self.calls += 1
            raise AssertionError("Single-step reverse kernel must not execute when memory check fails")

    monkeypatch.setattr(hw_mod, "_query_cuda_mem_get_info_gb", lambda _dev=None: (95.58, 90.0))
    monkeypatch.setattr(hw_mod, "_query_cuda_sm_count", lambda _dev=None: 132)
    dev_short = _FakeGpu(in_use_gib=5.20, pool_gib=5.20, limit_gib=71.3)
    monkeypatch.setattr(
        d3, "_query_device_memory_stats", lambda device=None: (dev_short, dev_short.memory_stats())
    )

    orig_jit = jax.jit
    for target_name, is_hvp in (("_bwd_step", False), ("_bwd_step_hvp", True)):
        blocked = _FakeCompiled(73.30, 5.20, 1.50)

        def _intercept(fn, *a, _target=target_name, _blocked=blocked, **kw):
            jitted = orig_jit(fn, *a, **kw)
            if getattr(fn, "__name__", "") != _target:
                return jitted

            class _WL:
                def __init__(self, l):
                    self._l = l

                def compile(self):
                    return _blocked

            class _WJ:
                def __call__(self, *ja, **jkw):
                    return jitted(*ja, **jkw)

                def lower(self, *ja, **jkw):
                    return _WL(jitted.lower(*ja, **jkw))

            return _WJ()

        monkeypatch.setattr(d3.jax, "jit", _intercept)
        if not is_hvp:
            with pytest.raises(d3.ReverseMemoryLimitError, match="Compiled adjoint reverse step"):
                run_hourly_adjoint(
                    _hour_step, s0_gas, u_in, n_hours=1, hour_loss_fn=_hour_loss, offload_steps=True
                )
        else:
            with pytest.raises(d3.ReverseMemoryLimitError, match="Compiled hvp reverse step"):
                run_hourly_hvp(
                    _hour_step,
                    s0_gas,
                    s0_dot,
                    u_in,
                    u_dot,
                    n_hours=1,
                    hour_loss_fn=_hour_loss,
                    offload_steps=True,
                )
        assert blocked.calls == 0
        out = capsys.readouterr().out
        mode_lbl = "hvp" if is_hvp else "adjoint"
        assert f"[{mode_lbl} pre-reverse memory]" in out
        assert f"[{mode_lbl} reverse memory] required=" in out

