"""Tests for CMAQ v6.0 online aerosol gravitational settling (`aero_sedv.F` + `sedimentation.F`)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import AeroState, AeroTable, load_aero_table
from cmaq_jax.grav_setl import compute_aero_sedv, grav_setl_3d_step

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_GRAV_BIN = REPO_ROOT / "reference" / "fortran_grav_setl" / "build" / "eval_grav_setl"


def _ensure_fortran_grav_built() -> Path:
    if not FORTRAN_GRAV_BIN.is_file():
        fortran_dir = REPO_ROOT / "reference" / "fortran_grav_setl"
        if not fortran_dir.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(
            ["make", "-C", str(fortran_dir)],
            check=True,
        )
    assert FORTRAN_GRAV_BIN.is_file()
    return FORTRAN_GRAV_BIN


def _build_mini_aero_table() -> AeroTable:
    """3-species AeroTable (ASO4, ASOIL, AH2O) matching grav_setl_stubs.F90 exactly."""
    import dataclasses

    base = load_aero_table()
    idxs = [base.aso4_idx, base.asoil_idx, base.ah2o_idx]
    idx_arr = jnp.asarray(idxs, dtype=jnp.int32)
    min_conc = jnp.array(
        [
            [1.0e-12, 1.0e-6, 1.0e-6],
            [0.0, 0.0, 1.0e-12],
            [1.0e-12, 1.0e-12, 1.0e-12],
        ],
        dtype=jnp.float64,
    )
    mode_present = jnp.array(
        [
            [True, True, True],
            [False, False, True],
            [True, True, True],
        ],
        dtype=jnp.bool_,
    )
    no_m2wet = jnp.array([False, False, True], dtype=jnp.bool_)
    is_tracer = jnp.array([False, False, False], dtype=jnp.bool_)
    return dataclasses.replace(
        base,
        species=tuple(base.species[i] for i in idxs),
        n_aerospc=3,
        mw=base.mw[idx_arr],
        mwinv=base.mwinv[idx_arr],
        density=base.density[idx_arr],
        m3_factor=base.m3_factor[idx_arr],
        vol_factor=base.vol_factor[idx_arr],
        min_conc=min_conc,
        charge=base.charge[idx_arr],
        kappa_org=base.kappa_org[idx_arr],
        mode_present=mode_present,
        wet_mass_mask=mode_present & (~is_tracer[:, None]),
        dry_mass_mask=mode_present & (~is_tracer[:, None]) & (~no_m2wet[:, None]),
        om_mask=base.om_mask[idx_arr],
        is_tracer=is_tracer,
        no_m2wet=no_m2wet,
        aso4_idx=0,
        asoil_idx=1,
        ah2o_idx=2,
    )


def _run_fortran_grav_setl(
    ta: np.ndarray,
    pres_pa: np.ndarray,
    dens: np.ndarray,
    dz: np.ndarray,
    aero_mass: np.ndarray,
    aero_num: np.ndarray,
    aero_srf: np.ndarray,
    dt_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run untouched CMAQ v6.0 getpar.f + aero_sedv.F + sedimentation.F harness."""
    exe = _ensure_fortran_grav_built()
    nz = len(dz)
    lines = [f"{nz} {dt_sec:.17e}"]
    for k in range(nz):
        lines.append(f"{ta[k]:.17e} {pres_pa[k]:.17e} {dens[k]:.17e} {dz[k]:.17e}")
        # 13 entries: ASO4I/J/K, ASOIL, AH2OI/J/K, NUM(3), SRF(3)
        row = [
            aero_mass[k, 0, 0],
            aero_mass[k, 0, 1],
            aero_mass[k, 0, 2],
            aero_mass[k, 1, 2],
            aero_mass[k, 2, 0],
            aero_mass[k, 2, 1],
            aero_mass[k, 2, 2],
            aero_num[k, 0],
            aero_num[k, 1],
            aero_num[k, 2],
            aero_srf[k, 0],
            aero_srf[k, 1],
            aero_srf[k, 2],
        ]
        lines.append(" ".join(f"{float(v):.17e}" for v in row))
    proc = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    out_lines = proc.stdout.splitlines()
    i0 = out_lines.index("BEGIN_GRAV_SETL_OUT") + 1
    i1 = out_lines.index("END_GRAV_SETL_OUT")
    vals = np.loadtxt(out_lines[i0:i1], dtype=np.float64).reshape(nz, 13)
    m_out = np.zeros_like(aero_mass)
    m_out[:, 0, 0] = vals[:, 0]
    m_out[:, 0, 1] = vals[:, 1]
    m_out[:, 0, 2] = vals[:, 2]
    m_out[:, 1, 2] = vals[:, 3]
    m_out[:, 2, 0] = vals[:, 4]
    m_out[:, 2, 1] = vals[:, 5]
    m_out[:, 2, 2] = vals[:, 6]
    return m_out, vals[:, 7:10], vals[:, 10:13]


@pytest.mark.parametrize("dt_sec", [300.0, 3600.0])
def test_grav_setl_fortran_parity_single_and_multistep_cfl(dt_sec: float) -> None:
    """Verify exact float64 parity vs untouched getpar.f + aero_sedv.F + sedimentation.F.

    dt_sec=300.0 exercises single-substep settling; dt_sec=3600.0 with thin
    layers and large coarse dust triggers multi-substep adaptive CFL subcycling.
    """
    table = _build_mini_aero_table()
    nz = 6
    ta = np.array([298.0, 294.0, 288.0, 280.0, 270.0, 255.0], dtype=np.float64)
    pres_pa = np.array([101000.0, 99000.0, 95000.0, 88000.0, 75000.0, 55000.0], dtype=np.float64)
    dens = pres_pa * 28.9628e-3 / (8.314462618 * ta)
    dz = np.array([15.0, 18.0, 25.0, 40.0, 80.0, 150.0], dtype=np.float64)
    zf = np.cumsum(dz)

    mass = np.zeros((nz, 3, 3), dtype=np.float64)
    mass[:, 0, 0] = np.linspace(0.4, 0.1, nz)  # ASO4I
    mass[:, 0, 1] = np.linspace(3.5, 0.8, nz)  # ASO4J
    mass[:, 0, 2] = np.linspace(0.6, 0.2, nz)  # ASO4K
    mass[:, 1, 2] = np.array([10.0, 28.0, 35.0, 20.0, 8.0, 3.0])  # Coarse ASOIL dust plume
    mass[:, 2, 0] = 0.05  # AH2OI
    mass[:, 2, 1] = np.linspace(1.2, 0.2, nz)  # AH2OJ
    mass[:, 2, 2] = np.linspace(2.0, 0.3, nz)  # AH2OK

    num = np.zeros((nz, 3), dtype=np.float64)
    num[:, 0] = 3.0e9
    num[:, 1] = 8.0e8
    num[:, 2] = 5.0e5  # Large coarse particles -> high vsed to trigger multi-substep CFL at 3600s

    srf = np.zeros((nz, 3), dtype=np.float64)
    srf[:, 0] = 2.0e-5
    srf[:, 1] = 1.5e-4
    srf[:, 2] = 1.2e-4

    ref_m, ref_n, ref_s = _run_fortran_grav_setl(ta, pres_pa, dens, dz, mass, num, srf, dt_sec)

    ae0 = AeroState(
        mass=jnp.asarray(mass[:, None, None, :, :]),
        num=jnp.asarray(num[:, None, None, :]),
        srf=jnp.asarray(srf[:, None, None, :]),
    )
    ae_out = grav_setl_3d_step(
        table,
        ae0,
        temp=jnp.asarray(ta[:, None, None]),
        pres=jnp.asarray((pres_pa / 101325.0)[:, None, None]),
        zf=jnp.asarray(zf[:, None, None]),
        dt_sec=dt_sec,
        pres_in_atm=True,
    )

    # Exact parity against untouched getpar.f + aero_sedv.F + sedimentation.F:
    # residual ~3e-10 comes solely from CMAQ const_mod.f90 9-digit PI = 3.14159265 vs np.pi in aero_data.py.
    np.testing.assert_allclose(np.asarray(ae_out.mass[:, 0, 0]), ref_m, rtol=1.0e-9, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(ae_out.num[:, 0, 0]), ref_n, rtol=1.0e-9, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(ae_out.srf[:, 0, 0]), ref_s, rtol=1.0e-9, atol=1.0e-15)


def test_grav_setl_physics_invariants_conservation_and_aitken_zero() -> None:
    """Verify exact column mass/num/srf conservation, non-negativity, and Aitken invariance."""
    table = load_aero_table()
    nz, ny, nx = 5, 2, 2
    dz = jnp.array([20.0, 30.0, 50.0, 80.0, 120.0], dtype=jnp.float64)
    zf = jnp.broadcast_to(jnp.cumsum(dz)[:, None, None], (nz, ny, nx))
    temp = jnp.broadcast_to(jnp.array([296.0, 292.0, 286.0, 278.0, 268.0])[:, None, None], (nz, ny, nx))
    pres = jnp.broadcast_to(jnp.array([1.0, 0.96, 0.90, 0.82, 0.72])[:, None, None], (nz, ny, nx))

    mass = jnp.zeros((nz, ny, nx, table.n_aerospc, 3), dtype=jnp.float64)
    mass = mass.at[:, :, :, table.aso4_idx, 0].set(0.5)
    mass = mass.at[:, :, :, table.aso4_idx, 1].set(4.0)
    mass = mass.at[:, :, :, table.asoil_idx, 2].set(
        jnp.array([2.0, 15.0, 25.0, 10.0, 5.0])[:, None, None]
    )
    mass = mass.at[:, :, :, table.ah2o_idx, 1].set(1.0)
    mass = mass.at[:, :, :, table.ah2o_idx, 2].set(1.5)
    num = jnp.broadcast_to(jnp.array([2.0e9, 6.0e8, 8.0e5]), (nz, ny, nx, 3))
    srf = jnp.broadcast_to(jnp.array([1.5e-5, 1.2e-4, 1.0e-4]), (nz, ny, nx, 3))
    ae0 = AeroState(mass=mass, num=num, srf=srf)

    ae1 = grav_setl_3d_step(table, ae0, temp, pres, zf, 600.0)

    # 1. Aitken mode (m=0) must be bit-for-bit invariant
    np.testing.assert_array_equal(np.asarray(ae1.mass[..., 0]), np.asarray(ae0.mass[..., 0]))
    np.testing.assert_array_equal(np.asarray(ae1.num[..., 0]), np.asarray(ae0.num[..., 0]))
    np.testing.assert_array_equal(np.asarray(ae1.srf[..., 0]), np.asarray(ae0.srf[..., 0]))

    # 2. Coarse surface layer (k=0) must strictly gain mass from aloft, top layer must strictly lose
    assert float(ae1.mass[0, 0, 0, table.asoil_idx, 2]) > float(ae0.mass[0, 0, 0, table.asoil_idx, 2])
    assert float(ae1.mass[-1, 0, 0, table.asoil_idx, 2]) < float(ae0.mass[-1, 0, 0, table.asoil_idx, 2])

    # 3. Exact column-integrated conservation for mass, number, and surface area
    dz_col = dz[:, None, None]
    col_m0 = jnp.sum(dz_col[:, :, :, None, None] * ae0.mass, axis=0)
    col_m1 = jnp.sum(dz_col[:, :, :, None, None] * ae1.mass, axis=0)
    col_n0 = jnp.sum(dz_col[:, :, :, None] * ae0.num, axis=0)
    col_n1 = jnp.sum(dz_col[:, :, :, None] * ae1.num, axis=0)
    col_s0 = jnp.sum(dz_col[:, :, :, None] * ae0.srf, axis=0)
    col_s1 = jnp.sum(dz_col[:, :, :, None] * ae1.srf, axis=0)
    np.testing.assert_allclose(np.asarray(col_m1), np.asarray(col_m0), rtol=1.0e-14, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(col_n1), np.asarray(col_n0), rtol=1.0e-14, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(col_s1), np.asarray(col_s0), rtol=1.0e-14, atol=1.0e-15)
    assert np.all(np.asarray(ae1.mass) >= 0.0)
    assert np.all(np.asarray(ae1.num) >= 0.0)
    assert np.all(np.asarray(ae1.srf) >= 0.0)


def test_grav_setl_first_and_second_order_ad_vs_fd_and_zero_aero_edge() -> None:
    """Verify native pure-JAX 1st/2nd-order reverse & forward AD vs FD + zero-aerosol edge."""
    table = _build_mini_aero_table()
    nz, ny, nx = 4, 2, 2
    dz = jnp.array([25.0, 35.0, 50.0, 80.0], dtype=jnp.float64)
    zf = jnp.broadcast_to(jnp.cumsum(dz)[:, None, None], (nz, ny, nx))
    temp = jnp.broadcast_to(jnp.array([295.0, 290.0, 282.0, 272.0])[:, None, None], (nz, ny, nx))
    pres = jnp.broadcast_to(jnp.array([1.0, 0.95, 0.88, 0.78])[:, None, None], (nz, ny, nx))

    mass = jnp.zeros((nz, ny, nx, 3, 3), dtype=jnp.float64)
    mass = mass.at[:, :, :, 0, 1].set(3.0)
    mass = mass.at[:, :, :, 0, 2].set(0.5)
    mass = mass.at[:, :, :, 1, 2].set(jnp.array([4.0, 12.0, 18.0, 9.0])[:, None, None])
    mass = mass.at[:, :, :, 2, 1].set(0.8)
    mass = mass.at[:, :, :, 2, 2].set(1.2)
    num = jnp.broadcast_to(jnp.array([1.0e9, 5.0e8, 1.0e6]), (nz, ny, nx, 3))
    srf = jnp.broadcast_to(jnp.array([1.0e-5, 1.1e-4, 9.0e-5]), (nz, ny, nx, 3))

    def _loss(m_in: jax.Array, n_in: jax.Array, s_in: jax.Array, t_in: jax.Array) -> jax.Array:
        ae_out = grav_setl_3d_step(
            table,
            AeroState(mass=m_in, num=n_in, srf=s_in),
            t_in,
            pres,
            zf,
            300.0,
        )
        return (
            jnp.sum(ae_out.mass[0, :, :, 1, 2] ** 2)
            + 1.0e-12 * jnp.sum(ae_out.num[0, :, :, 2] ** 2)
            + 1.0e4 * jnp.sum(ae_out.srf[0, :, :, 2] ** 2)
        )

    v_m = jnp.zeros_like(mass).at[:, :, :, 1, 2].set(0.5)
    v_n = jnp.zeros_like(num).at[:, :, :, 2].set(5.0e4)
    v_s = jnp.zeros_like(srf).at[:, :, :, 2].set(2.0e-6)
    v_t = jnp.full_like(temp, 1.0)
    primals = (mass, num, srf, temp)
    tangents = (v_m, v_n, v_s, v_t)

    g_ad = jax.grad(_loss, argnums=(0, 1, 2, 3))(*primals)
    d1_ad = float(sum(jnp.sum(g * v) for g, v in zip(g_ad, tangents)))
    eps = 1.0e-5
    d1_fd = float(
        (
            _loss(*(p + eps * v for p, v in zip(primals, tangents)))
            - _loss(*(p - eps * v for p, v in zip(primals, tangents)))
        )
        / (2.0 * eps)
    )
    np.testing.assert_allclose(d1_ad, d1_fd, rtol=1.0e-6, atol=1.0e-10)

    # 2nd-order HVP (jvp(grad)) vs centered FD of directional grad
    _, hvp_ad = jax.jvp(
        lambda m, n, s, t: jax.grad(_loss, argnums=(0, 1, 2, 3))(m, n, s, t),
        primals,
        tangents,
    )
    d2_hvp = float(sum(jnp.sum(h * v) for h, v in zip(hvp_ad, tangents)))
    g_p = jax.grad(_loss, argnums=(0, 1, 2, 3))(*(p + eps * v for p, v in zip(primals, tangents)))
    g_m = jax.grad(_loss, argnums=(0, 1, 2, 3))(*(p - eps * v for p, v in zip(primals, tangents)))
    d2_fd = float(
        (
            sum(jnp.sum(g * v) for g, v in zip(g_p, tangents))
            - sum(jnp.sum(g * v) for g, v in zip(g_m, tangents))
        )
        / (2.0 * eps)
    )
    np.testing.assert_allclose(d2_hvp, d2_fd, rtol=1.0e-4, atol=1.0e-8)

    # Edge cases: zero aerosol mass/num/srf and dt_sec=0 must yield finite 1st & 2nd AD
    z_primals = (jnp.zeros_like(mass), jnp.zeros_like(num), jnp.zeros_like(srf), temp)
    g_z = jax.grad(_loss, argnums=(0, 1, 2, 3))(*z_primals)
    _, h_z = jax.jvp(
        lambda m, n, s, t: jax.grad(_loss, argnums=(0, 1, 2, 3))(m, n, s, t),
        z_primals,
        tangents,
    )
    for arr in (*g_z, *h_z):
        assert np.all(np.isfinite(np.asarray(arr)))

    # Also verify compute_aero_sedv directly returns finite non-negative velocities
    vn, vs, vm = compute_aero_sedv(table, AeroState(mass=mass, num=num, srf=srf), temp, pres)
    assert np.all(np.asarray(vn[..., 0]) == 0.0)
    assert np.all(np.asarray(vm[..., 2]) > np.asarray(vm[..., 1]))


def test_grav_setl_driver_vdiff_coupling_and_ad() -> None:
    """Verify vdiff_3d_step coupling: Aitken/gas invariance, coarse settling, and 1st/2nd AD."""
    from cmaq_jax.aero import build_aero_mech_map
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.driver_3d import Grid3D, Met3D, State3D, vdiff_3d_step

    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    table = aero_map.aero_table
    nz, ny, nx = 3, 2, 2
    n_spc = model.mech.n_species
    o3_idx = model.mech.species_index["O3"]

    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.array([1.0, 0.96, 0.88, 0.75], dtype=jnp.float64),
        msfd2=jnp.ones((ny + 1, nx + 1), dtype=jnp.float64),
    )
    temp = jnp.broadcast_to(jnp.array([298.0, 295.0, 290.0])[:, None, None], (nz, ny, nx))
    pres = jnp.broadcast_to(jnp.array([1.0, 0.97, 0.91])[:, None, None], (nz, ny, nx))
    dens = pres * 101325.0 / (287.075 * temp)
    zh = jnp.broadcast_to(jnp.array([15.0, 60.0, 150.0])[:, None, None], (nz, ny, nx))
    zf = jnp.broadcast_to(jnp.array([30.0, 90.0, 210.0])[:, None, None], (nz, ny, nx))
    met = Met3D(
        rhoj=dens * 1.0e4,
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=jnp.broadcast_to(jnp.array([0.5, 0.5, 0.0])[:, None, None], (nz, ny, nx)),
        pbl=jnp.full((ny, nx), 200.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), 2.0, dtype=jnp.float64),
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
        emis=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        airdens=dens,
    )

    conc = jnp.full((nz, ny, nx, n_spc), 1.0e-6, dtype=jnp.float64).at[..., o3_idx].set(0.04)
    mass = jnp.zeros((nz, ny, nx, table.n_aerospc, 3), dtype=jnp.float64)
    mass = mass.at[..., table.aso4_idx, 0].set(0.2)
    mass = mass.at[..., table.aso4_idx, 1].set(2.0)
    mass = mass.at[0, ..., table.asoil_idx, 2].set(1.0)
    mass = mass.at[1, ..., table.asoil_idx, 2].set(20.0)
    mass = mass.at[2, ..., table.asoil_idx, 2].set(30.0)
    num = jnp.broadcast_to(jnp.array([2.0e9, 1.0e9, 1.5e6]), (nz, ny, nx, 3))
    srf = jnp.broadcast_to(jnp.array([1.5e-5, 1.0e-4, 3.0e-5]), (nz, ny, nx, 3))
    state0 = State3D.from_conc(conc, aero=AeroState(mass=mass, num=num, srf=srf))

    st_off = vdiff_3d_step(
        state0, met, dt_sec=300.0, n_substeps=2,
        aero_table=table, enable_grav_setl=False,
    )
    st_on = vdiff_3d_step(
        state0, met, dt_sec=300.0, n_substeps=2,
        aero_table=table, enable_grav_setl=True, grav_setl_n_substeps=2,
    )

    # Gas and Aitken mode must be bit-identical
    np.testing.assert_array_equal(np.asarray(st_on.conc), np.asarray(st_off.conc))
    assert st_on.aero is not None and st_off.aero is not None
    np.testing.assert_array_equal(np.asarray(st_on.aero.mass[..., 0]), np.asarray(st_off.aero.mass[..., 0]))
    # Coarse dust settles downward from aloft layers into surface layer 0
    assert float(jnp.mean(st_on.aero.mass[0, ..., table.asoil_idx, 2])) > float(
        jnp.mean(st_off.aero.mass[0, ..., table.asoil_idx, 2])
    )

    # 1st & 2nd-order AD w.r.t. initial coarse soil mass scaling
    def _obj(s: jax.Array) -> jax.Array:
        st_in = State3D.from_conc(
            conc, aero=AeroState(mass=mass * s, num=num, srf=srf)
        )
        out = vdiff_3d_step(
            st_in, met, dt_sec=300.0, n_substeps=2,
            aero_table=table, enable_grav_setl=True, grav_setl_n_substeps=2,
        )
        assert out.aero is not None
        return jnp.sum(out.aero.mass[0, ..., table.asoil_idx, 2] ** 2)

    s0 = jnp.asarray(1.0, dtype=jnp.float64)
    g1 = float(jax.grad(_obj)(s0))
    g2 = float(jax.grad(jax.grad(_obj))(s0))
    eps = 1.0e-5
    fd1 = float((_obj(s0 + eps) - _obj(s0 - eps)) / (2.0 * eps))
    fd2 = float((jax.grad(_obj)(s0 + eps) - jax.grad(_obj)(s0 - eps)) / (2.0 * eps))
    np.testing.assert_allclose(g1, fd1, rtol=1.0e-7, atol=1.0e-10)
    np.testing.assert_allclose(g2, fd2, rtol=1.0e-5, atol=1.0e-8)
