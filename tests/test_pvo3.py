"""Tests for CMAQ v6.0 PVO3 upper-troposphere/stratosphere O3 scaling (`pvo3.F`)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.pvo3 import PPVT_PA, pvo3_season_factor, pvo3_step

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_PVO3_BIN = REPO_ROOT / "reference" / "fortran_pvo3" / "build" / "eval_pvo3"


def _ensure_fortran_pvo3_built() -> Path:
    if not FORTRAN_PVO3_BIN.is_file():
        fortran_dir = REPO_ROOT / "reference" / "fortran_pvo3"
        if not fortran_dir.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(
            ["make", "-C", str(fortran_dir)],
            check=True,
        )
    assert FORTRAN_PVO3_BIN.is_file()
    return FORTRAN_PVO3_BIN


def _run_fortran_pvo3(
    jdate: int,
    lat: np.ndarray,
    pres_pa: np.ndarray,
    pv: np.ndarray,
    conc: np.ndarray,
) -> np.ndarray:
    """Invoke untouched CMAQ v6.0 pvo3.F harness (conc shape (nz, ny, nx, 2): [NO2, O3])."""
    exe = _ensure_fortran_pvo3_built()
    nz, ny, nx, n_spc = conc.shape
    assert n_spc == 2
    lines = [f"{int(jdate)} 0 {nx} {ny} {nz}"]
    for r in range(ny):
        for c in range(nx):
            lines.append(f"{float(lat[r, c]):.17e}")
    for l in range(nz):
        for r in range(ny):
            for c in range(nx):
                lines.append(
                    f"{float(pres_pa[l, r, c]):.17e} {float(pv[l, r, c]):.17e} "
                    f"{float(conc[l, r, c, 0]):.17e} {float(conc[l, r, c, 1]):.17e}"
                )
    proc = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    out_lines = proc.stdout.splitlines()
    i0 = out_lines.index("BEGIN_PVO3_OUT") + 1
    i1 = out_lines.index("END_PVO3_OUT")
    vals = np.loadtxt(out_lines[i0:i1], dtype=np.float64).reshape(nz, ny, nx, 2)
    return vals


@pytest.mark.parametrize("jdate", [2022182, 2024060, 2023355])
def test_pvo3_fortran_parity(jdate: int) -> None:
    """Verify exact float64 parity against untouched CMAQ v6.0 pvo3.F across leap/non-leap years."""
    nz, ny, nx = 5, 3, 4
    lat = np.array(
        [
            [-65.0, -30.0, 0.0, 15.0],
            [25.0, 35.5, 45.0, 60.0],
            [70.0, 82.5, -45.0, 32.0],
        ],
        dtype=np.float64,
    )
    # Mix layers above PPVT (<= 11000 Pa), right at PPVT, and below PPVT (> 11000 Pa)
    p_levels = np.array([98000.0, 50000.0, 11000.0, 9500.0, 5200.0], dtype=np.float64)
    pres_pa = p_levels[:, None, None] + np.linspace(-300.0, 300.0, ny * nx).reshape(1, ny, nx)
    # Keep layer 2 strictly >= PPVT and layers 3-4 strictly < PPVT
    pres_pa[2] = np.maximum(pres_pa[2], PPVT_PA + 1.0)
    pres_pa[3] = np.minimum(pres_pa[3], PPVT_PA - 500.0)
    pres_pa[4] = np.minimum(pres_pa[4], 6000.0)

    rng = np.random.default_rng(42 + jdate)
    pv = rng.uniform(-6.0, 8.0, size=(nz, ny, nx))
    pv[3, 0, 0] = 0.0  # zero PV edge case
    conc = np.zeros((nz, ny, nx, 2), dtype=np.float64)
    conc[..., 0] = rng.uniform(1.0e-4, 5.0e-3, size=(nz, ny, nx))  # NO2
    conc[..., 1] = rng.uniform(0.03, 0.12, size=(nz, ny, nx))  # O3

    ref = _run_fortran_pvo3(jdate, lat, pres_pa, pv, conc)

    gc = pvo3_season_factor(jdate)
    got = np.asarray(
        pvo3_step(
            jnp.asarray(conc),
            jnp.asarray(pres_pa / 101325.0),
            jnp.asarray(pv),
            jnp.asarray(lat),
            gc,
            o3_idx=1,
            pres_in_atm=True,
        )
    )

    # Non-O3 species and tropospheric layers (pres >= PPVT) must be bit-for-bit preserved
    np.testing.assert_array_equal(got[..., 0], conc[..., 0])
    np.testing.assert_array_equal(got[:3, :, :, 1], conc[:3, :, :, 1])
    # Exact float64 parity against Fortran pvo3.F
    np.testing.assert_allclose(got, ref, rtol=1.0e-13, atol=1.0e-15)


def test_pvo3_first_and_second_order_ad_vs_fd() -> None:
    """Verify 1st- and 2nd-order AD (grad, jvp(grad), jvp(jvp)) vs centered FD + degenerate edges."""
    nz, ny, nx = 4, 2, 2
    lat = jnp.array([[32.0, 48.0], [-40.0, 0.0]], dtype=jnp.float64)
    pres_atm = jnp.array(
        [
            [[0.95, 0.90], [0.85, 0.80]],
            [[0.20, 0.15], [0.12, 0.11]],
            [[0.09, 0.08], [0.07, 0.06]],
            [[0.05, 0.04], [0.055, 0.045]],
        ],
        dtype=jnp.float64,
    )
    pv = jnp.array(
        [
            [[0.5, 0.4], [-0.3, 0.2]],
            [[1.2, 1.5], [-1.1, 0.8]],
            [[3.5, 4.2], [-2.8, 5.1]],
            [[6.2, 7.0], [-5.5, 4.4]],
        ],
        dtype=jnp.float64,
    )
    conc = jnp.ones((nz, ny, nx, 2), dtype=jnp.float64) * jnp.array([0.002, 0.05])
    gc = jnp.asarray(pvo3_season_factor(2022182), dtype=jnp.float64)

    def _loss(c_in: jax.Array, p_in: jax.Array, pv_in: jax.Array) -> jax.Array:
        out = pvo3_step(c_in, p_in, pv_in, lat, gc, o3_idx=1, pres_in_atm=True)
        return jnp.sum(out[..., 1] ** 2) + 0.5 * jnp.sum(out[..., 0] ** 2)

    g_ad = jax.grad(_loss, argnums=(0, 1, 2))(conc, pres_atm, pv)
    eps = 1.0e-6
    v_c = jnp.ones_like(conc) * 0.1
    v_p = jnp.ones_like(pres_atm) * 1.0e-3
    v_pv = jnp.ones_like(pv) * 0.2

    # 1st-order directional derivative vs centered FD
    d1_ad = float(
        jnp.sum(g_ad[0] * v_c) + jnp.sum(g_ad[1] * v_p) + jnp.sum(g_ad[2] * v_pv)
    )
    d1_fd = float(
        (
            _loss(conc + eps * v_c, pres_atm + eps * v_p, pv + eps * v_pv)
            - _loss(conc - eps * v_c, pres_atm - eps * v_p, pv - eps * v_pv)
        )
        / (2.0 * eps)
    )
    np.testing.assert_allclose(d1_ad, d1_fd, rtol=1.0e-8, atol=1.0e-12)

    # 2nd-order HVP (jvp(grad)) vs jvp(jvp) and centered FD of directional grad
    _, hvp_ad = jax.jvp(
        lambda c, p, q: jax.grad(_loss, argnums=(0, 1, 2))(c, p, q),
        (conc, pres_atm, pv),
        (v_c, v_p, v_pv),
    )
    d2_hvp = float(
        jnp.sum(hvp_ad[0] * v_c) + jnp.sum(hvp_ad[1] * v_p) + jnp.sum(hvp_ad[2] * v_pv)
    )
    g_p = jax.grad(_loss, argnums=(0, 1, 2))(
        conc + eps * v_c, pres_atm + eps * v_p, pv + eps * v_pv
    )
    g_m = jax.grad(_loss, argnums=(0, 1, 2))(
        conc - eps * v_c, pres_atm - eps * v_p, pv - eps * v_pv
    )
    d2_fd = float(
        (
            (jnp.sum(g_p[0] * v_c) + jnp.sum(g_p[1] * v_p) + jnp.sum(g_p[2] * v_pv))
            - (jnp.sum(g_m[0] * v_c) + jnp.sum(g_m[1] * v_p) + jnp.sum(g_m[2] * v_pv))
        )
        / (2.0 * eps)
    )
    np.testing.assert_allclose(d2_hvp, d2_fd, rtol=1.0e-6, atol=1.0e-10)

    # Degenerate boundary check: pv=0, lat=0, pres_pa==PPVT_PA -> finite 1st & 2nd AD
    p_edge = jnp.full_like(pres_atm, PPVT_PA / 101325.0)
    pv_edge = jnp.zeros_like(pv)
    g_e = jax.grad(_loss, argnums=(0, 1, 2))(conc, p_edge, pv_edge)
    _, h_e = jax.jvp(
        lambda c, p, q: jax.grad(_loss, argnums=(0, 1, 2))(c, p, q),
        (conc, p_edge, pv_edge),
        (v_c, v_p, v_pv),
    )
    for arr in (*g_e, *h_e):
        assert np.all(np.isfinite(np.asarray(arr)))


def test_pvo3_bundle_roundtrip_and_zero_recompile(tmp_path: Path) -> None:
    """Verify Met3D PVO3 bundle round-trip + zero hour-0->hour-1 recompilation with PVO3 & GRAV_SETL."""
    import dataclasses
    from cmaq_jax.aero import build_aero_mech_map
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.driver_3d import (
        Grid3D,
        Met3D,
        State3D,
        run_3d_hour,
        run_hourly_adjoint,
        run_hourly_hvp,
    )
    from cmaq_jax.io_cmaq import load_hourly_met_bundle, save_hourly_met_bundle
    from cmaq_jax.solvers.ros3 import ROS3Config
    from cmaq_jax.state import AeroState

    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    table = aero_map.aero_table
    nz, ny, nx = 3, 2, 2
    n_spc = model.mech.n_species
    o3_idx = model.mech.species_index["O3"]
    no_idx = model.mech.species_index["NO"]

    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.array([1.0, 0.85, 0.45, 0.05], dtype=jnp.float64),
        msfd2=jnp.ones((ny + 1, nx + 1), dtype=jnp.float64),
    )

    def _mk_met(pv_scale: float) -> Met3D:
        pres = jnp.broadcast_to(
            jnp.array([1.0, 0.5, 0.08], dtype=jnp.float64)[:, None, None], (nz, ny, nx)
        )
        temp = jnp.broadcast_to(
            jnp.array([298.0, 260.0, 218.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx)
        )
        dens = pres * 101325.0 / (287.075 * temp)
        zh = jnp.broadcast_to(
            jnp.array([25.0, 2050.0, 7050.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx)
        )
        zf = jnp.broadcast_to(
            jnp.array([50.0, 4050.0, 10050.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx)
        )
        emis = jnp.zeros((ny, nx, n_spc), dtype=jnp.float64).at[..., no_idx].set(1.0e-5)
        pv = jnp.broadcast_to(
            jnp.array([0.1, 0.5, 2.5 * pv_scale], dtype=jnp.float64)[:, None, None], (nz, ny, nx)
        )
        pvo3_lat = jnp.full((ny, nx), 36.0, dtype=jnp.float64)
        pvo3_gc = jnp.full((ny, nx), 1.05, dtype=jnp.float64)
        return Met3D(
            rhoj=dens * 1.0e4,
            u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
            v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
            bcon=None,
            zf=zf,
            zh=zh,
            kz=jnp.broadcast_to(jnp.array([5.0, 2.0, 0.0])[:, None, None], (nz, ny, nx)),
            pbl=jnp.full((ny, nx), 800.0, dtype=jnp.float64),
            hol=jnp.full((ny, nx), -2.0, dtype=jnp.float64),
            convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
            lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
            temp=temp,
            pres=pres,
            h2o=jnp.full((nz, ny, nx), 1.0e4, dtype=jnp.float64),
            rj=jnp.zeros((nz, ny, nx, model.rtab.n_photab), dtype=jnp.float64),
            het=jnp.zeros((nz, ny, nx, model.rtab.n_hetero), dtype=jnp.float64),
            seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
            lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
            vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
            emis=emis,
            airdens=dens,
            pv=pv,
            pvo3_lat=pvo3_lat,
            pvo3_gc=pvo3_gc,
        )

    m0 = _mk_met(1.0)
    m1 = _mk_met(1.2)
    bundle_p = tmp_path / "hour_0000.npz"
    save_hourly_met_bundle(bundle_p, m0)
    m0_rt = load_hourly_met_bundle(bundle_p, n_spc=n_spc)
    assert m0_rt.pv is not None and m0_rt.pvo3_lat is not None and m0_rt.pvo3_gc is not None
    np.testing.assert_allclose(np.asarray(m0_rt.pv), np.asarray(m0.pv), rtol=1.0e-6)
    np.testing.assert_allclose(np.asarray(m0_rt.pvo3_lat), np.asarray(m0.pvo3_lat), rtol=1.0e-6)
    np.testing.assert_allclose(np.asarray(m0_rt.pvo3_gc), np.asarray(m0.pvo3_gc), rtol=1.0e-6)

    conc = jnp.full((nz, ny, nx, n_spc), 1.0e-7, dtype=jnp.float64)
    conc = conc.at[..., o3_idx].set(0.05)
    conc = conc.at[..., no_idx].set(0.002)
    mass = jnp.zeros((nz, ny, nx, table.n_aerospc, 3), dtype=jnp.float64)
    mass = mass.at[..., table.aso4_idx, 1].set(2.0)
    mass = mass.at[..., table.asoil_idx, 2].set(5.0)
    num = jnp.broadcast_to(jnp.array([1.0e9, 1.0e9, 1.0e6], dtype=jnp.float64), (nz, ny, nx, 3))
    srf = jnp.broadcast_to(jnp.array([1.0e-5, 1.0e-4, 2.0e-5], dtype=jnp.float64), (nz, ny, nx, 3))
    nr_conc = jnp.full((nz, ny, nx, aero_map.n_nr), 1.0e-4, dtype=jnp.float64)
    state0 = State3D.from_conc(conc, aero=AeroState(mass=mass, num=num, srf=srf), nr_conc=nr_conc)

    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=16)

    # Verify enable_pvo3 modifies top layer (pres=0.08 atm < 11000 Pa) while leaving layer 0 untouched
    hr_on = run_3d_hour(
        model.rtab, model.ktab, state0, m0, grid, met_end=m1,
        n_steps=1, dt_sec=60.0, ros3_config=cfg, sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
        aero_map=aero_map, enable_aero=False,
        enable_grav_setl=True, grav_setl_n_substeps=2,
        enable_pvo3=True, o3_idx=o3_idx,
    )
    hr_off = run_3d_hour(
        model.rtab, model.ktab, state0, m0, grid, met_end=m1,
        n_steps=1, dt_sec=60.0, ros3_config=cfg, sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
        aero_map=aero_map, enable_aero=False,
        enable_grav_setl=True, grav_setl_n_substeps=2,
        enable_pvo3=False, o3_idx=o3_idx,
    )
    assert float(jnp.max(jnp.abs(hr_on.state_end.conc[2, ..., o3_idx] - hr_off.state_end.conc[2, ..., o3_idx]))) > 1.0e-4

    # Verify zero hour-0 -> hour-1 recompilation in run_hourly_adjoint & run_hourly_hvp
    trace_count = {"n": 0}
    met_pairs = [(m0, m1), (m1, m0)]

    def _step_ctrl(st: State3D, scale: jax.Array, pair: tuple[Met3D, Met3D]):
        trace_count["n"] += 1
        ms, me = pair
        ms_s = dataclasses.replace(ms, emis=ms.emis.at[..., no_idx].multiply(scale[0]))
        me_s = dataclasses.replace(me, emis=me.emis.at[..., no_idx].multiply(scale[0]))
        return run_3d_hour(
            model.rtab, model.ktab, st, ms_s, grid, met_end=me_s,
            n_steps=1, dt_sec=60.0, ros3_config=cfg, sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
            aero_map=aero_map, enable_aero=False,
            enable_grav_setl=True, grav_setl_n_substeps=2,
            enable_pvo3=True, o3_idx=o3_idx,
        )

    def _loss(hr_out, w):
        return w * jnp.mean(hr_out.aconc[..., o3_idx]) * 1.0e3

    ctrls = [jnp.array([1.0], dtype=jnp.float64), jnp.array([1.0], dtype=jnp.float64)]
    weights = [jnp.asarray(0.5, dtype=jnp.float64), jnp.asarray(0.5, dtype=jnp.float64)]

    adj = run_hourly_adjoint(
        _step_ctrl, state0, ctrls, 2,
        hour_static=lambda i: met_pairs[i],
        hour_loss_fn=_loss,
        hour_loss_aux=weights,
    )
    # 1 forward trace + 1 backward VJP trace = 2 total (NOT 4 -> zero hour-0->hour-1 recompile)
    assert trace_count["n"] == 2
    assert np.isfinite(float(adj.loss))
    assert all(np.all(np.isfinite(np.asarray(g))) for g in adj.hour_grads)

    trace_count["n"] = 0
    zero_st = jax.tree_util.tree_map(jnp.zeros_like, state0)
    tangs = [jnp.array([1.0], dtype=jnp.float64), jnp.array([1.0], dtype=jnp.float64)]
    hvp = run_hourly_hvp(
        _step_ctrl, state0, zero_st, ctrls, tangs, 2,
        hour_static=lambda i: met_pairs[i],
        hour_loss_fn=_loss,
        hour_loss_aux=weights,
    )
    assert trace_count["n"] == 2
    assert np.isfinite(float(hvp.loss_dot))
    assert all(np.all(np.isfinite(np.asarray(h))) for h in hvp.hour_hvps)
