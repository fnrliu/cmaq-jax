"""End-to-end 1st- and 2nd-order AD verification across all CMAQ-JAX custom kernels and 3D driver.

Verifies all four sensitivity modes required for DDM, HDDM, 4D-Var, and HVP
uncertainty quantification with Markowitz sparse LU and AERO7 enabled:
  1. 1st-order reverse adjoint: `jax.grad`
  2. 1st-order forward DDM: `jax.jvp`
  3. 2nd-order forward HDDM: `jax.jvp(jax.jvp(...))`
  4. 2nd-order adjoint HVP: `jax.jvp(jax.grad(...))` and `jax.grad(jax.jvp(...))`

Covers:
  - `solvers/sparse_lu.py` (`sparse_solve_cached` via `custom_linear_solve`) vs. dense LU
  - `solvers/ros3.py` (`chem_step` with `sparse_pattern=model.sparse_lu`) vs. dense LU & FD
  - `soa.py` (`solve_orgmoles` & `soa_step`) vs. centered FD
  - `isorropia.py` (`isorropia_forward` & `isorropia_reverse`, single & batched, with zero ions)
  - `volinorg.py` (`volinorg_step`, fine + coarse inorganic mass transfer)
  - `driver_3d.py` (`step_3d` with coupled `VDIFF + HADV + ZADV + HDIFF + KHETERO + Sparse-LU ROS3 + AERO7`)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map, compute_pm25
from cmaq_jax.aero_data import CONMIN, AeroState
from cmaq_jax.box import CB6r5Model, chem_step
from cmaq_jax.driver_3d import Grid3D, Met3D, State3D, step_3d
from cmaq_jax.isorropia import isorropia_forward, isorropia_reverse
from cmaq_jax.photolysis import midday_photolysis_rates
from cmaq_jax.soa import soa_step, solve_orgmoles
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.solvers.sparse_lu import (
    assemble_sparse_ros3_matrix,
    sparse_lu_factor_vals,
    sparse_solve_cached,
)
from cmaq_jax.vdiff import air_density_kg_m3
from cmaq_jax.volinorg import VolInorgGas, volinorg_step


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def aero_map(model: CB6r5Model):
    return build_aero_mech_map(model.mech)


def _assert_all_four_ad_modes(
    fn,
    x0: jax.Array,
    v1: jax.Array,
    v2: jax.Array | None = None,
    *,
    eps_1: float = 1.0e-6,
    eps_2: float = 1.0e-5,
    rtol_1: float = 1.0e-4,
    rtol_2: float = 2.0e-3,
    atol_2: float = 1.0e-10,
) -> dict[str, jax.Array]:
    """Assert `grad`, `jvp`, `jvp(jvp)`, `jvp(grad)`, and `grad(jvp)` vs. centered FD."""
    if v2 is None:
        v2 = v1

    f_jit = jax.jit(fn)
    g_jit = jax.jit(jax.grad(fn))
    jvp1_jit = jax.jit(lambda x, v: jax.jvp(fn, (x,), (v,))[1])
    hddm_jit = jax.jit(lambda x, u1, u2: jax.jvp(lambda z: jax.jvp(fn, (z,), (u1,))[1], (x,), (u2,))[1])
    hvp_jg_jit = jax.jit(lambda x, v: jax.jvp(jax.grad(fn), (x,), (v,))[1])
    hvp_gj_jit = jax.jit(lambda x, v: jax.grad(lambda z: jax.jvp(fn, (z,), (v,))[1])(x))

    # 1. 1st-order reverse & forward
    g_val = g_jit(x0)
    j1_val = jvp1_jit(x0, v1)
    assert bool(jnp.all(jnp.isfinite(g_val))), "grad produced non-finite values"
    assert bool(jnp.isfinite(j1_val)), "jvp produced non-finite value"

    # Reverse vs. Forward consistency: <grad, v1> == jvp(v1)
    dot_gv1 = jnp.sum(g_val * v1)
    np.testing.assert_allclose(float(dot_gv1), float(j1_val), rtol=1.0e-10, atol=1.0e-14)

    # 1st-order directional derivative vs. centered FD
    fd_1 = (f_jit(x0 + eps_1 * v1) - f_jit(x0 - eps_1 * v1)) / (2.0 * eps_1)
    np.testing.assert_allclose(float(j1_val), float(fd_1), rtol=rtol_1, atol=1.0e-12)

    # 2. 2nd-order forward HDDM & 2nd-order adjoint HVP
    hddm_val = hddm_jit(x0, v1, v2)
    hvp_jg = hvp_jg_jit(x0, v2)
    hvp_gj = hvp_gj_jit(x0, v2)

    assert bool(jnp.isfinite(hddm_val)), "jvp(jvp) produced non-finite value"
    assert bool(jnp.all(jnp.isfinite(hvp_jg))), "jvp(grad) produced non-finite values"
    assert bool(jnp.all(jnp.isfinite(hvp_gj))), "grad(jvp) produced non-finite values"

    # Exact consistency across all three 2nd-order AD formulations
    np.testing.assert_allclose(
        np.asarray(hvp_jg), np.asarray(hvp_gj), rtol=1.0e-9, atol=1.0e-13
    )
    np.testing.assert_allclose(
        float(hddm_val),
        float(jnp.sum(hvp_jg * v1)),
        rtol=1.0e-9,
        atol=1.0e-13,
    )

    # 2nd-order HVP & HDDM vs. centered FD of 1st-order grad / jvp
    hvp_fd = (g_jit(x0 + eps_2 * v2) - g_jit(x0 - eps_2 * v2)) / (2.0 * eps_2)
    hddm_fd = (jvp1_jit(x0 + eps_2 * v2, v1) - jvp1_jit(x0 - eps_2 * v2, v1)) / (2.0 * eps_2)

    np.testing.assert_allclose(
        np.asarray(hvp_jg), np.asarray(hvp_fd), rtol=rtol_2, atol=atol_2
    )
    np.testing.assert_allclose(
        float(hddm_val), float(hddm_fd), rtol=rtol_2, atol=atol_2
    )

    return {
        "grad": g_val,
        "jvp": j1_val,
        "hddm": hddm_val,
        "hvp_jg": hvp_jg,
        "hvp_gj": hvp_gj,
    }


def test_sparse_solve_cached_all_four_ad_modes_vs_dense(model: CB6r5Model):
    """Verify `sparse_solve_cached` matches dense LU to machine precision for all 4 AD modes."""
    pat = model.sparse_lu
    y0 = model.make_conc({"NO2": 0.02, "NO": 0.01, "O3": 0.04, "ISOP": 0.002, "CO": 0.3})
    rki = jnp.full((len(model.mech.reactions),), 1.0e-2, dtype=jnp.float64)
    sp_mat0 = assemble_sparse_ros3_matrix(pat, model.ktab, y0, rki, jnp.asarray(10.0))
    rhs0 = jnp.linspace(0.1, 1.0, model.mech.n_species, dtype=jnp.float64)
    x0 = jnp.concatenate([sp_mat0, rhs0])
    v1 = jnp.concatenate(
        [
            jnp.linspace(-1.0e-3, 1.0e-3, pat.nnz, dtype=jnp.float64),
            jnp.linspace(-1.0e-2, 1.0e-2, pat.n, dtype=jnp.float64),
        ]
    )
    v2 = jnp.concatenate(
        [
            jnp.linspace(1.5e-3, -0.5e-3, pat.nnz, dtype=jnp.float64),
            jnp.linspace(0.5e-2, -1.5e-2, pat.n, dtype=jnp.float64),
        ]
    )

    def sparse_fn(vec: jax.Array) -> jax.Array:
        sm, b = vec[: pat.nnz], vec[pat.nnz :]
        lu_val = jax.lax.stop_gradient(sparse_lu_factor_vals(pat, sm))
        sol = sparse_solve_cached(pat, sm, lu_val, b)
        return jnp.sum(sol * sol)

    def dense_fn(vec: jax.Array) -> jax.Array:
        sm, b = vec[: pat.nnz], vec[pat.nnz :]
        mat = jnp.zeros((pat.n, pat.n), dtype=jnp.float64).at[pat.orig_rows, pat.orig_cols].set(sm)
        sol = jnp.linalg.solve(mat, b)
        return jnp.sum(sol * sol)

    sp_res = _assert_all_four_ad_modes(sparse_fn, x0, v1, v2, rtol_1=1.0e-7, rtol_2=1.0e-5)
    dn_res = _assert_all_four_ad_modes(dense_fn, x0, v1, v2, rtol_1=1.0e-7, rtol_2=1.0e-5)

    # Specifically confirm HVP w.r.t. sp_mat is nonzero and matches dense LU to machine precision
    assert float(jnp.linalg.norm(sp_res["hvp_jg"][: pat.nnz])) > 1.0e-6
    np.testing.assert_allclose(
        np.asarray(sp_res["grad"]), np.asarray(dn_res["grad"]), rtol=1.0e-12, atol=1.0e-14
    )
    np.testing.assert_allclose(
        np.asarray(sp_res["hvp_jg"]), np.asarray(dn_res["hvp_jg"]), rtol=1.0e-11, atol=1.0e-14
    )
    np.testing.assert_allclose(
        float(sp_res["hddm"]), float(dn_res["hddm"]), rtol=1.0e-11, atol=1.0e-14
    )


def test_ros3_sparse_lu_all_four_ad_modes_vs_dense_and_fd(model: CB6r5Model):
    """Verify full ROS3 `chem_step` with sparse LU across all 4 AD modes vs. dense LU & FD."""
    y0 = model.make_conc(
        {
            "NO2": 0.025,
            "NO": 0.012,
            "O3": 0.045,
            "ISOP": 0.003,
            "FORM": 0.006,
            "CO": 0.35,
            "SO2": 0.004,
            "HNO3": 0.002,
        }
    )
    rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    o3_idx = model.mech.species_index["O3"]
    no2_idx = model.mech.species_index["NO2"]
    isop_idx = model.mech.species_index["ISOP"]
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9)

    def _run(scale_vec: jax.Array, sparse_pat):
        y_in = y0.at[no2_idx].multiply(scale_vec[0]).at[isop_idx].multiply(scale_vec[1])
        y_out = chem_step(
            model.rtab,
            model.ktab,
            y_in,
            298.0,
            1.0,
            1.6e4,
            rj,
            het,
            0.0,
            True,
            5.0,
            config=cfg,
            sparse_pattern=sparse_pat,
        )
        return y_out[o3_idx]

    p0 = jnp.array([1.0, 1.0], dtype=jnp.float64)
    v1 = jnp.array([0.8, -0.5], dtype=jnp.float64)
    v2 = jnp.array([0.4, 0.9], dtype=jnp.float64)

    sp_res = _assert_all_four_ad_modes(
        lambda p: _run(p, model.sparse_lu),
        p0,
        v1,
        v2,
        eps_1=1.0e-5,
        eps_2=1.0e-4,
        rtol_1=1.0e-3,
        rtol_2=5.0e-3,
    )
    dn_res = _assert_all_four_ad_modes(
        lambda p: _run(p, None),
        p0,
        v1,
        v2,
        eps_1=1.0e-5,
        eps_2=1.0e-4,
        rtol_1=1.0e-3,
        rtol_2=5.0e-3,
    )
    np.testing.assert_allclose(
        np.asarray(sp_res["grad"]), np.asarray(dn_res["grad"]), rtol=1.0e-8, atol=1.0e-12
    )
    np.testing.assert_allclose(
        np.asarray(sp_res["hvp_jg"]), np.asarray(dn_res["hvp_jg"]), rtol=1.0e-7, atol=1.0e-11
    )
    np.testing.assert_allclose(
        float(sp_res["hddm"]), float(dn_res["hddm"]), rtol=1.0e-7, atol=1.0e-11
    )


def test_soa_solve_orgmoles_and_step_all_four_ad_modes(aero_map):
    """Verify `solve_orgmoles` and full `soa_step` across all 4 AD modes vs. FD."""
    nv0 = 0.012
    ctot0 = jnp.array([1.2, 2.4, 0.6], dtype=jnp.float64)
    cstar0 = jnp.array([12.0, 45.0, 6.0], dtype=jnp.float64)
    mw0 = jnp.array([150.0, 200.0, 175.0], dtype=jnp.float64)
    mask = jnp.array([True, True, True], dtype=jnp.bool_)

    x0 = jnp.concatenate([jnp.array([nv0]), ctot0, cstar0, mw0])
    v1 = jnp.array([2e-3, 0.1, -0.2, 0.05, 0.5, -1.0, 0.2, 2.0, -3.0, 1.5], dtype=jnp.float64)
    v2 = jnp.array([-1e-3, 0.08, 0.15, -0.04, -0.3, 0.8, 0.1, -1.0, 2.0, 0.5], dtype=jnp.float64)

    def org_fn(vec: jax.Array) -> jax.Array:
        return solve_orgmoles(vec[0], vec[1:4], vec[4:7], vec[7:10], mask)

    _assert_all_four_ad_modes(org_fn, x0, v1, v2, rtol_1=1.0e-6, rtol_2=1.0e-5)

    # Full soa_step
    a_tab = aero_map.aero_table
    s_tab = aero_map.soa_table
    st0 = AeroState.from_modal_params(
        a_tab,
        {"ASO4J": 4.0, "APOCJ": 1.8, "APNCOMJ": 0.7, "AMT1J": 0.3, "AISO1J": 0.2, "AH2OJ": 3.0},
        floor=CONMIN,
    )
    og0 = s_tab.vapors_from_dict({"SVMT1": 0.5, "SVMT2": 0.6, "SVISO1": 0.4, "VSVPO1": 0.4}, floor=0.0)
    rog0 = s_tab.counters_from_dict({"TRPRXN": 4e-4, "ISOPRXN": 5e-4})

    def soa_fn(p: jax.Array) -> jax.Array:
        res = soa_step(a_tab, s_tab, st0, og0 * p[0], rog0 * p[1], 295.0 + p[2], 101325.0, 0.7, 300.0)
        return jnp.sum(res.aero.mass[:, 1])

    _assert_all_four_ad_modes(
        soa_fn,
        jnp.array([1.0, 1.0, 0.0], dtype=jnp.float64),
        jnp.array([0.1, 0.2, 0.5], dtype=jnp.float64),
        jnp.array([-0.15, 0.1, 0.3], dtype=jnp.float64),
        eps_1=1.0e-6,
        eps_2=1.0e-5,
        rtol_1=1.0e-5,
        rtol_2=1.0e-4,
    )


def test_isorropia_forward_and_reverse_all_four_ad_modes():
    """Verify single & batched Forward/Reverse ISORROPIA II (incl. zero Ca/K/Mg) across all 4 AD modes."""
    # Include exact zeros for Ca, K, Mg (common in real atmospheric grid cells).
    # Use off-knot RH (0.723, 0.753) because BLKISO ZSR uses C1 PCHIP on a 0.01 RH grid
    # (continuous 1st derivative everywhere, piecewise-smooth 2nd derivative between 0.01 knots).
    wi0 = jnp.array([1.0e-8, 5.0e-8, 1.5e-7, 1.0e-7, 1.0e-8, 0.0, 0.0, 0.0], dtype=jnp.float64)
    v1 = jnp.array([1.0e-9, 4.0e-9, 1.0e-8, -8.0e-9, 1.0e-9, 0.0, 0.0, 0.0, 1.0e-2, 0.8], dtype=jnp.float64)
    v2 = jnp.array([-0.5e-9, 3.0e-9, -6.0e-9, 7.0e-9, -0.5e-9, 0.0, 0.0, 0.0, -0.8e-2, 0.5], dtype=jnp.float64)
    x0 = jnp.concatenate([wi0, jnp.array([0.723, 296.0])])

    # 1. Single-cell Forward (both cmaq default and exact O7 simultaneous equilibrium)
    for sp_mode in ("cmaq", "exact"):
        _assert_all_four_ad_modes(
            lambda x, m=sp_mode: isorropia_forward(x[:8], x[8], x[9], sulfate_poor=m).gas[1],
            x0,
            v1,
            v2,
            eps_1=1.0e-6,
            eps_2=1.0e-5,
            rtol_1=1.0e-5,
            rtol_2=1.0e-4,
            atol_2=1.0e-12,
        )

    # 2. Batched Forward (exercises _solve_forward_batch_eq_compat & _m8 + packed rescue path)
    x_batch = jnp.stack([x0, x0 * jnp.array([1.1, 0.9, 1.2, 0.8, 1.0, 1.0, 1.0, 1.0, 0.92, 0.99])])
    vb1 = jnp.stack([v1, 0.7 * v2])
    vb2 = jnp.stack([v2, -0.6 * v1])
    for sp_mode in ("cmaq", "exact"):
        _assert_all_four_ad_modes(
            lambda xb, m=sp_mode: jnp.sum(
                isorropia_forward(xb[:, :8], xb[:, 8], xb[:, 9], sulfate_poor=m).gas[:, 1]
            ),
            x_batch,
            vb1,
            vb2,
            eps_1=1.0e-6,
            eps_2=1.0e-5,
            rtol_1=1.0e-5,
            rtol_2=1.0e-4,
            atol_2=1.0e-12,
        )

    # 3. Single-cell & Batched Reverse (active VOLINORG include_undissociated_aq=False path)
    waer0 = jnp.array([4.0e-8, 2.0e-8, 3.0e-8, 2.5e-8, 2.0e-8, 2.0e-9, 1.0e-9, 3.0e-9], dtype=jnp.float64)
    xr0 = jnp.concatenate([waer0, jnp.array([0.753, 295.0])])
    vr1 = jnp.array([3e-9, 2e-9, -2e-9, 2e-9, -1e-9, 1e-10, 1e-10, -2e-10, 1e-2, 0.6], dtype=jnp.float64)
    vr2 = jnp.array([-2e-9, 1e-9, 3e-9, -1e-9, 1.5e-9, -1e-10, 0.5e-10, 1e-10, -0.5e-2, 0.4], dtype=jnp.float64)

    _assert_all_four_ad_modes(
        lambda x: isorropia_reverse(x[:8], x[8], x[9], include_undissociated_aq=False).gas[1],
        xr0,
        vr1,
        vr2,
        eps_1=1.0e-6,
        eps_2=1.0e-5,
        rtol_1=1.0e-5,
        rtol_2=1.0e-4,
        atol_2=1.0e-12,
    )
    xr_batch = jnp.stack([xr0, xr0 * jnp.array([0.85, 1.15, 0.9, 1.1, 0.95, 1.0, 1.0, 1.0, 0.95, 1.01])])
    _assert_all_four_ad_modes(
        lambda xb: jnp.sum(
            isorropia_reverse(xb[:, :8], xb[:, 8], xb[:, 9], include_undissociated_aq=False).gas[:, 1]
        ),
        xr_batch,
        jnp.stack([vr1, 0.8 * vr2]),
        jnp.stack([vr2, 0.5 * vr1]),
        eps_1=1.0e-6,
        eps_2=1.0e-5,
        rtol_1=1.0e-5,
        rtol_2=1.0e-4,
        atol_2=1.0e-12,
    )


def test_volinorg_all_four_ad_modes(aero_map):
    """Verify full hybrid fine+coarse `volinorg_step` across all 4 AD modes vs. FD."""
    a_tab = aero_map.aero_table
    st0 = AeroState.from_modal_params(
        a_tab,
        {
            "ASO4I": 0.3,
            "ASO4J": 4.5,
            "ASO4K": 0.25,
            "ANH4I": 0.1,
            "ANH4J": 2.0,
            "ANH4K": 0.02,
            "ANO3I": 0.1,
            "ANO3J": 2.8,
            "ANO3K": 0.40,
            "ACLI": 0.02,
            "ACLJ": 0.15,
            "ACLK": 0.50,
            "ANAJ": 0.12,
            "ASEACAT": 0.80,
            "ASOIL": 0.90,
            "AH2OI": 0.3,
            "AH2OJ": 4.0,
            "AH2OK": 1.2,
        },
        dg_dry=(22e-9, 110e-9, 1.1e-6),
        sigma_g=(1.7, 2.0, 2.2),
        floor=CONMIN,
    )
    gas0 = VolInorgGas(
        sulf=jnp.asarray(0.4, dtype=jnp.float64),
        nh3=jnp.asarray(3.0, dtype=jnp.float64),
        hno3=jnp.asarray(2.5, dtype=jnp.float64),
        hcl=jnp.asarray(0.5, dtype=jnp.float64),
    )

    def vol_fn(p: jax.Array) -> jax.Array:
        g_in = VolInorgGas(
            sulf=gas0.sulf,
            nh3=gas0.nh3 * p[0],
            hno3=gas0.hno3 * p[1],
            hcl=gas0.hcl,
        )
        res = volinorg_step(
            a_tab,
            st0,
            g_in,
            jnp.asarray(295.0),
            jnp.asarray(101325.0),
            jnp.asarray(0.74),
            180.0,
            3.0e-4,
            n_substeps=2,
        )
        return res.aero.mass[a_tab.ano3_idx, 1] + res.aero.mass[a_tab.ano3_idx, 2]

    _assert_all_four_ad_modes(
        vol_fn,
        jnp.array([1.0, 1.0], dtype=jnp.float64),
        jnp.array([0.2, -0.15], dtype=jnp.float64),
        jnp.array([0.1, 0.25], dtype=jnp.float64),
        eps_1=1.0e-6,
        eps_2=1.0e-5,
        rtol_1=1.0e-5,
        rtol_2=5.0e-4,
    )


def test_3d_coupled_step_all_four_ad_modes(model: CB6r5Model, aero_map):
    """End-to-end 3D `step_3d` (transport + KHETERO + Sparse-LU ROS3 + AERO7) in all 4 AD modes."""
    nz, ny, nx = 3, 3, 3
    n_spc = model.mech.n_species
    spc = model.mech.species_index
    a_tab = aero_map.aero_table
    nr_idx = aero_map.nr_index

    dzh = np.array([100.0, 200.0, 400.0], dtype=np.float64)
    zf_1d = np.cumsum(dzh)
    zh_1d = 0.5 * (np.concatenate([[0.0], zf_1d[:-1]]) + zf_1d)
    x3face = 1.0 - np.concatenate([[0.0], zf_1d]) / zf_1d[-1]

    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()
    temp = np.full((nz, ny, nx), 295.0, dtype=np.float64)
    pres = np.broadcast_to(np.exp(-zh_1d / 8500.0)[:, None, None], (nz, ny, nx)).copy()
    h2o = np.full((nz, ny, nx), 1.5e4, dtype=np.float64)
    rho = np.asarray(air_density_kg_m3(temp, pres, h2o), dtype=np.float64)
    rhoj = rho * zf_1d[-1]

    # Simple non-zero interior wind with zero boundary normal flux
    u = np.zeros((nz, ny, nx + 1), dtype=np.float64)
    u[:, :, 1:-1] = 2.0
    v = np.zeros((nz, ny + 1, nx), dtype=np.float64)
    v[:, 1:-1, :] = 1.5

    kz = np.broadcast_to(np.array([8.0, 3.0, 0.0])[:, None, None], (nz, ny, nx)).copy()
    rj_1d = np.asarray(midday_photolysis_rates(model.mech), dtype=np.float64)
    rj = np.broadcast_to(rj_1d[None, None, None, :], (nz, ny, nx, len(model.mech.photab))).copy()

    conc = np.full((nz, ny, nx, n_spc), 1.0e-12, dtype=np.float64)
    yy = np.linspace(0.0, 1.0, ny, dtype=np.float64)[None, :, None]
    xx = np.linspace(0.0, 1.0, nx, dtype=np.float64)[None, None, :]
    zz = np.linspace(1.0, 0.7, nz, dtype=np.float64)[:, None, None]
    plume = zz * (0.8 + 0.4 * xx + 0.3 * yy)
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

    base_emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    base_emis[:, :, spc["NO"]] = 5.0e-6 * plume[0]
    base_emis[:, :, spc["SO2"]] = 2.0e-6 * plume[0]
    base_nr_emis = np.zeros((ny, nx, aero_map.n_nr), dtype=np.float64)
    base_nr_emis[:, :, nr_idx["NH3"]] = 3.0e-6 * plume[0]

    base_met = Met3D(
        rhoj=jnp.asarray(rhoj),
        u=jnp.asarray(u),
        v=jnp.asarray(v),
        bcon=None,
        zf=jnp.asarray(zf),
        zh=jnp.asarray(zh),
        kz=jnp.asarray(kz),
        pbl=jnp.full((ny, nx), 350.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -1.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
        temp=jnp.asarray(temp),
        pres=jnp.asarray(pres),
        h2o=jnp.asarray(h2o),
        rj=jnp.asarray(rj),
        het=jnp.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=jnp.float64),
        seawater=jnp.full((nz, ny, nx), 0.1, dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.full((ny, nx, n_spc), 1.0e-3, dtype=jnp.float64),
        emis=jnp.asarray(base_emis),
        airdens=jnp.asarray(rho),
        nr_emis=jnp.asarray(base_nr_emis),
    )

    ros3_cfg = ROS3Config(rtol=1.0e-5, atol=1.0e-10)

    def objective(scale: jax.Array) -> jax.Array:
        met_s = Met3D(
            **{
                **{f: getattr(base_met, f) for f in Met3D.__dataclass_fields__},
                "emis": base_met.emis * scale[0],
                "nr_emis": base_met.nr_emis * scale[1],
            }
        )
        st_out = step_3d(
            model.rtab,
            model.ktab,
            state0,
            met_s,
            grid,
            180.0,
            splitting="sequential",
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            zadv_epsf=1.0e-10,
            aero_map=aero_map,
            enable_aero=True,
            volinorg_n_substeps=2,
        )
        o3_surf = jnp.mean(st_out.conc[0, :, :, spc["O3"]]) * 1.0e3  # [ppb]
        pm25_surf = jnp.mean(compute_pm25(a_tab, st_out.aero)[0])  # [ug m^-3]
        # Avoid accidental near-exact cancellation between d(O3)/d(NO) < 0 and d(PM2.5)/d(NH3) > 0
        return 0.5 * o3_surf + 2.0 * pm25_surf

    _assert_all_four_ad_modes(
        objective,
        jnp.array([1.0, 1.0], dtype=jnp.float64),
        jnp.array([0.3, -0.2], dtype=jnp.float64),
        jnp.array([0.2, 0.4], dtype=jnp.float64),
        eps_1=1.0e-4,
        eps_2=1.0e-4,
        rtol_1=1.0e-3,
        rtol_2=5.0e-3,
        atol_2=1.0e-8,
    )
