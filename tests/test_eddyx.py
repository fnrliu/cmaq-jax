"""Tests for CMAQ v6.0 EDDYX vertical diffusivity and PBL stability diagnostics."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.eddyx import (
    BETAH,
    GAMAH,
    GRAV,
    KARMAN,
    KZ_MAX,
    RLAM,
    compute_eddyx,
    compute_kzmin,
    compute_pbl_params,
    compute_thetav,
    compute_vdiff_met_from_mcip,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FORTRAN_EDDYX_DIR = _REPO_ROOT / "reference" / "fortran_eddyx"
_FORTRAN_EDDYX_F64 = _FORTRAN_EDDYX_DIR / "build" / "eval_eddyx"
_FORTRAN_EDDYX_F32 = _FORTRAN_EDDYX_DIR / "build" / "eval_eddyx_f32"


def _run_fortran_eddyx(
    binary: Path,
    tmp_path: Path,
    *,
    u: np.ndarray,
    v: np.ndarray,
    zf: np.ndarray,
    zh: np.ndarray,
    thetav: np.ndarray,
    ta: np.ndarray,
    qv: np.ndarray,
    qc: np.ndarray,
    kzmin: np.ndarray,
    pbl: np.ndarray,
    ustar: np.ndarray,
    moli: np.ndarray,
    cstaguv: bool = True,
) -> np.ndarray:
    """Invoke untouched CMAQ v6.0 eddyx.F harness and return eddyv (nz, ny, nx)."""
    nz, ny, nx = zf.shape
    in_path = tmp_path / f"eddyx_in_{binary.name}.bin"
    out_path = tmp_path / f"eddyx_out_{binary.name}.bin"
    with open(in_path, "wb") as f:
        f.write(struct.pack("<4i", nz, ny, nx, 1 if cstaguv else 0))
        for arr in (u, v, zf, zh, thetav, ta, qv, qc, kzmin, pbl, ustar, moli):
            f.write(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    subprocess.run([str(binary), str(in_path), str(out_path)], check=True)
    return np.fromfile(out_path, dtype="<f8").reshape((nz, ny, nx))


def _sample_grid_and_met(nz: int = 12, ny: int = 3, nx: int = 4):
    """Build a synthetic 3D MCIP-like atmospheric profile (mixed convective + stable columns)."""
    zf_1d = np.array(
        [40.0, 90.0, 160.0, 260.0, 400.0, 600.0, 900.0, 1300.0, 1800.0, 2500.0, 3500.0, 5000.0],
        dtype=np.float64,
    )[:nz]
    zf_prev = np.concatenate([[0.0], zf_1d[:-1]])
    zh_1d = 0.5 * (zf_prev + zf_1d)

    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()

    # Temperature profile: superadiabatic near surface in col 0..1, inversion in col 2..3
    ta = np.broadcast_to((300.0 - 0.0065 * zh_1d)[:, None, None], (nz, ny, nx)).copy()
    ta[0, :, :2] = 304.0  # warm surface -> unstable convective
    ta[0, :, 2:] = 292.0  # cool surface -> stable inversion
    pres_pa = np.broadcast_to((101325.0 * np.exp(-zh_1d / 8500.0))[:, None, None], (nz, ny, nx)).copy()
    qv = np.broadcast_to((0.012 * np.exp(-zh_1d / 2500.0))[:, None, None], (nz, ny, nx)).copy()
    dens = pres_pa / (287.04 * ta)

    # C-staggered horizontal winds with vertical shear
    u = np.broadcast_to((3.0 + 0.004 * zh_1d)[:, None, None], (nz, ny, nx + 1)).copy()
    v = np.broadcast_to((1.5 + 0.002 * zh_1d)[:, None, None], (nz, ny + 1, nx)).copy()

    pbl = np.full((ny, nx), 1100.0, dtype=np.float64)
    pbl[:, 2:] = 220.0
    ustar = np.full((ny, nx), 0.45, dtype=np.float64)
    ustar[:, 2:] = 0.15
    hfx = np.full((ny, nx), 220.0, dtype=np.float64)  # upward -> unstable
    hfx[:, 2:] = -25.0  # downward -> stable
    lh = np.full((ny, nx), 150.0, dtype=np.float64)
    lh[:, 2:] = 5.0
    purb = np.full((ny, nx), 30.0, dtype=np.float64)
    purb[:, 2:] = 0.0

    return dict(
        u=u, v=v, zf=zf, zh=zh, ta=ta, pres_pa=pres_pa, qv=qv, dens=dens,
        pbl=pbl, ustar=ustar, hfx=hfx, lh=lh, purb=purb,
    )


def test_compute_vdiff_met_convective_vs_stable():
    """Verify convective vs. stable regime flags, bounds, and zero-flux top BC."""
    m = _sample_grid_and_met()
    out = compute_vdiff_met_from_mcip(**m)

    assert out.kz.shape == m["zf"].shape
    assert np.all(np.isfinite(out.kz))
    assert np.all(out.kz[:-1] >= 0.01)
    assert np.all(out.kz <= KZ_MAX)
    # Zero-flux top boundary condition
    np.testing.assert_array_equal(np.asarray(out.kz[-1]), 0.0)

    # Convective columns (cols 0..1): hol < -0.02, lcbl > 3, convct = True, wstar > 0
    assert np.all(np.asarray(out.hol[:, :2]) < -0.02)
    assert np.all(np.asarray(out.lcbl[:, :2]) > 3)
    assert np.all(np.asarray(out.convct[:, :2]))
    assert np.all(np.asarray(out.wstar[:, :2]) > 0.0)

    # Stable columns (cols 2..3): hol > 0, convct = False, wstar == 0
    assert np.all(np.asarray(out.hol[:, 2:]) > 0.0)
    assert not np.any(np.asarray(out.convct[:, 2:]))
    np.testing.assert_array_equal(np.asarray(out.wstar[:, 2:]), 0.0)

    # Daytime convective PBL Kz should strongly exceed stable nighttime Kz
    assert float(np.max(out.kz[:6, :, :2])) > 10.0 * float(np.max(out.kz[:6, :, 2:]))


def test_eddyx_exact_holtslag_boville_and_pleim5():
    """Verify exact numerical match against hand-evaluated Fortran eddyx.F formulas."""
    # Single column, 2 layers: test both unstable PBL (EDYZ) and free-trop stable (Pleim5)
    zf = jnp.array([[[100.0]], [[500.0]]])  # (2, 1, 1)
    zh = jnp.array([[[50.0]], [[300.0]]])
    ta = jnp.array([[[295.0]], [[294.0]]])
    pres_pa = jnp.array([[[100000.0]], [[96000.0]]])
    qv = jnp.array([[[0.01]], [[0.008]]])
    tv = compute_thetav(ta, pres_pa, qv)

    u = jnp.array([[[2.0, 2.0]], [[6.0, 6.0]]])  # du = 4 m/s across dzl = 250 m
    v = jnp.zeros((2, 2, 1))
    pbl = jnp.array([[800.0]])
    ustar = jnp.array([[0.5]])
    moli = jnp.array([[-0.01]])  # unstable, zfl=100 > 0.1*800=80 -> zsol = -0.8
    kzmin = jnp.full((2, 1, 1), 0.01)

    kz = compute_eddyx(u, v, zf, zh, tv, ta, qv, pbl, ustar, moli, kzmin=kzmin)

    # Expected Holtslag-Boville EDYZ at L=0:
    zsol = 0.1 * 800.0 * (-0.01)
    phih = 1.0 / np.sqrt(1.0 - GAMAH * zsol)
    wt = 0.5 / phih
    zfunc = 100.0 * (1.0 - 100.0 / 800.0) ** 2
    edyz_expected = KARMAN * wt * zfunc

    # Expected Pleim5 local Kz:
    dzl = 250.0
    ws2 = (4.0 ** 2) / (dzl ** 2) + 1.0e-9
    tv0, tv1 = float(tv[0, 0, 0]), float(tv[1, 0, 0])
    rib = 2.0 * GRAV * (tv1 - tv0) / (dzl * ws2 * (tv1 + tv0))
    zk = KARMAN * 100.0
    sql = (zk * RLAM / (RLAM + zk)) ** 2
    fh = 0.0012 + 1.0 / (1.0 + rib * (10.0 + rib * (50.0 + 5000.0 * rib * rib)))
    eddv_expected = 0.01 + np.sqrt(ws2) * fh * sql

    expected = min(KZ_MAX, max(edyz_expected, eddv_expected))
    np.testing.assert_allclose(float(kz[0, 0, 0]), expected, rtol=1e-12)
    assert float(kz[1, 0, 0]) == 0.0


def test_eddyx_moist_hirpbl_and_bstagger():
    """Verify moist Richardson adjustment and B-stagger wind shear path."""
    m = _sample_grid_and_met(nz=6, ny=2, nx=2)
    tv = compute_thetav(m["ta"], m["pres_pa"], m["qv"])
    moli = np.full((2, 2), 0.01, dtype=np.float64)
    qc = np.full((6, 2, 2), 0.5e-3, dtype=np.float64)  # cloudy (> 0.01e-3)

    kz_dry = compute_eddyx(
        m["u"], m["v"], m["zf"], m["zh"], tv, m["ta"], m["qv"], m["pbl"], m["ustar"], moli
    )
    kz_moist = compute_eddyx(
        m["u"], m["v"], m["zf"], m["zh"], tv, m["ta"], m["qv"], m["pbl"], m["ustar"], moli, qc=qc
    )
    assert np.all(np.isfinite(kz_moist))
    assert not np.allclose(kz_dry[:-1], kz_moist[:-1])

    # B-stagger path with uniform winds should match C-stagger path
    u_b = np.broadcast_to(m["u"][:, :1, :1], (6, 3, 3)).copy()
    v_b = np.broadcast_to(m["v"][:, :1, :1], (6, 3, 3)).copy()
    kz_b = compute_eddyx(
        u_b, v_b, m["zf"], m["zh"], tv, m["ta"], m["qv"], m["pbl"], m["ustar"], moli, cstaguv=False
    )
    np.testing.assert_allclose(kz_b, kz_dry, rtol=1e-12)


@pytest.mark.skipif(not _FORTRAN_EDDYX_F64.exists(), reason="Fortran eddyx harness not built")
def test_eddyx_fortran_parity_cstag_bstag_and_moist(tmp_path):
    """Verify forward parity against untouched CMAQ v6.0 eddyx.F (f64 and native f32)."""
    rng = np.random.default_rng(42)
    m = _sample_grid_and_met(nz=12, ny=3, nx=4)
    # Add spatially varying wind shear across all faces
    m["u"] = m["u"] + rng.normal(0.0, 0.8, size=m["u"].shape)
    m["v"] = m["v"] + rng.normal(0.0, 0.8, size=m["v"].shape)
    qc = np.zeros_like(m["qv"])
    qc[2:7, :, 1:3] = 0.25e-3  # trigger moist HIRPBL branch in mixed convective/stable columns

    thetav, moli, _, _, _, _ = compute_pbl_params(
        m["ta"], m["pres_pa"], m["qv"], m["dens"], m["zf"], m["pbl"], m["ustar"], m["hfx"], m["lh"]
    )
    kzmin = compute_kzmin(m["zf"], m["pbl"], purb=m["purb"])

    # 1. C-stagger with mixed convective, stable, and moist HIRPBL columns
    kz_jax = np.asarray(
        compute_eddyx(
            m["u"], m["v"], m["zf"], m["zh"], thetav, m["ta"], m["qv"],
            m["pbl"], m["ustar"], moli, qc=qc, kzmin=kzmin, cstaguv=True,
        )
    )
    kz_f64 = _run_fortran_eddyx(
        _FORTRAN_EDDYX_F64, tmp_path,
        u=m["u"], v=m["v"], zf=m["zf"], zh=m["zh"], thetav=np.asarray(thetav),
        ta=m["ta"], qv=m["qv"], qc=qc, kzmin=np.asarray(kzmin),
        pbl=m["pbl"], ustar=m["ustar"], moli=np.asarray(moli), cstaguv=True,
    )
    np.testing.assert_allclose(kz_jax, kz_f64, rtol=1e-13, atol=1e-14)

    if _FORTRAN_EDDYX_F32.exists():
        kz_f32 = _run_fortran_eddyx(
            _FORTRAN_EDDYX_F32, tmp_path,
            u=m["u"], v=m["v"], zf=m["zf"], zh=m["zh"], thetav=np.asarray(thetav),
            ta=m["ta"], qv=m["qv"], qc=qc, kzmin=np.asarray(kzmin),
            pbl=m["pbl"], ustar=m["ustar"], moli=np.asarray(moli), cstaguv=True,
        )
        np.testing.assert_allclose(kz_jax, kz_f32, rtol=1e-4, atol=1e-5)

    # 2. B-stagger path
    nz, ny, nx = m["zf"].shape
    u_b = rng.normal(4.0, 2.0, size=(nz, ny + 1, nx + 1))
    v_b = rng.normal(-2.0, 2.0, size=(nz, ny + 1, nx + 1))
    kz_jax_b = np.asarray(
        compute_eddyx(
            u_b, v_b, m["zf"], m["zh"], thetav, m["ta"], m["qv"],
            m["pbl"], m["ustar"], moli, qc=qc, kzmin=kzmin, cstaguv=False,
        )
    )
    kz_f64_b = _run_fortran_eddyx(
        _FORTRAN_EDDYX_F64, tmp_path,
        u=u_b, v=v_b, zf=m["zf"], zh=m["zh"], thetav=np.asarray(thetav),
        ta=m["ta"], qv=m["qv"], qc=qc, kzmin=np.asarray(kzmin),
        pbl=m["pbl"], ustar=m["ustar"], moli=np.asarray(moli), cstaguv=False,
    )
    np.testing.assert_allclose(kz_jax_b, kz_f64_b, rtol=1e-13, atol=1e-14)


def test_eddyx_differentiable_grad_no_nans():
    """Ensure jax.grad through compute_vdiff_met_from_mcip is finite across both regimes."""
    m = _sample_grid_and_met(nz=8, ny=2, nx=4)

    def loss(u_in, pbl_in, ustar_in, hfx_in):
        out = compute_vdiff_met_from_mcip(
            u=u_in,
            v=m["v"],
            zf=m["zf"],
            zh=m["zh"],
            ta=m["ta"],
            pres_pa=m["pres_pa"],
            qv=m["qv"],
            dens=m["dens"],
            pbl=pbl_in,
            ustar=ustar_in,
            hfx=hfx_in,
            lh=m["lh"],
            purb=m["purb"],
        )
        return jnp.sum(out.kz)

    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(
        jnp.asarray(m["u"]),
        jnp.asarray(m["pbl"]),
        jnp.asarray(m["ustar"]),
        jnp.asarray(m["hfx"]),
    )
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))


def test_eddyx_ad_parity_vs_finite_differences_and_pbl_zero():
    """Verify jax.grad parity against central finite differences and safety at pbl=0."""
    m = _sample_grid_and_met(nz=6, ny=2, nx=4)
    qc = np.zeros_like(m["qv"])
    qc[2:4, :, 1:3] = 0.2e-3

    def _check_fd(argname: str, eps: float):
        x0 = np.asarray(m[argname], dtype=np.float64)

        def fn(x):
            kw = {**m, "qc": qc, argname: x}
            out = compute_vdiff_met_from_mcip(**kw)
            return jnp.sum(out.kz) + 0.1 * jnp.sum(out.wstar) + 0.01 * jnp.sum(out.hol)

        g_ad = np.asarray(jax.grad(fn)(jnp.asarray(x0)))
        assert np.all(np.isfinite(g_ad))
        g_fd = np.zeros_like(x0)
        it = np.nditer(x0, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            xp = x0.copy()
            xm = x0.copy()
            xp[idx] += eps
            xm[idx] -= eps
            g_fd[idx] = (float(fn(jnp.asarray(xp))) - float(fn(jnp.asarray(xm)))) / (2.0 * eps)
            it.iternext()
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-7)

    for name, eps in [
        ("u", 1e-5),
        ("v", 1e-5),
        ("ta", 1e-5),
        ("qv", 1e-6),
        ("pbl", 1e-5),
        ("ustar", 1e-6),
        ("hfx", 1e-5),
        ("lh", 1e-5),
    ]:
        _check_fd(name, eps)

    # Edge case: pbl == 0 across both unstable and stable columns must not produce inf/NaN
    pbl_zero = jnp.zeros_like(jnp.asarray(m["pbl"]))
    g_pbl_zero = jax.grad(
        lambda p: jnp.sum(compute_vdiff_met_from_mcip(**{**m, "pbl": p}).wstar)
    )(pbl_zero)
    assert np.all(np.isfinite(np.asarray(g_pbl_zero)))
    np.testing.assert_array_equal(np.asarray(g_pbl_zero), 0.0)


def test_eddyx_physics_invariants():
    """Verify Galilean wind-shift invariance, urban kzmin monotonicity, and bounds."""
    m = _sample_grid_and_met(nz=8, ny=2, nx=4)
    out0 = compute_vdiff_met_from_mcip(**m)

    # Adding a spatially uniform velocity offset must not alter vertical shear or Kz
    m_shift = {**m, "u": m["u"] + 12.5, "v": m["v"] - 7.3}
    out_shift = compute_vdiff_met_from_mcip(**m_shift)
    np.testing.assert_allclose(np.asarray(out_shift.kz), np.asarray(out0.kz), rtol=1e-13)

    # Higher urban fraction increases kzmin monotonically inside PBL
    kzm_lo = compute_kzmin(m["zf"], m["pbl"], purb=np.zeros_like(m["purb"]))
    kzm_hi = compute_kzmin(m["zf"], m["pbl"], purb=np.full_like(m["purb"], 80.0))
    assert np.all(np.asarray(kzm_hi) >= np.asarray(kzm_lo))
    assert float(kzm_hi[0, 0, 0]) > float(kzm_lo[0, 0, 0])
