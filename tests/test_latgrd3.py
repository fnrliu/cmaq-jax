"""Verification tests for CMAQ v6.0 LATGRD3 (GDTYP == 1) Lat-Lon grid support.

Verifies:
1. Exact forward parity vs. untouched EPA CMAQ v6.0 Fortran (`const_mod.f90`,
   `x_ppm.F`, `y_ppm.F`, `hadvppm.F`, `deform.F`, `hcdiff3d.F`, `hdiff.F`):
   - Midpoint-scalar `GDTYP_GD = 1` parity for `HADV` and `HDIFF`
   - Exact row-by-row Fortran `x_ppm.F` oracle for 1D row-varying `dx1(y)`
   - Explicit verification of upstream CMAQ `deform.F` L185-187 swapped-COS
     vs. physically corrected spherical deformation
2. Smooth `float64` `jax.grad` parity vs. central finite differences for 1D
   `dx1(y)` in both `hadv_step` and `hdiff_multiscale_step` / `hdiff_step`
   (including `dt_cfl=None` anisotropic fallback)
3. Physics invariants (unweighted `sum q` mass conservation under closed
   boundaries / `zero_flux`, exact well-mixed uniformity, high-latitude 78N
   2D FTCS stability, conformal scalar invariance, and error checks)
4. Offline `io_cmaq` preprocessing (`GDTYP=1` `CELLVOL`, DESID area emissions,
   `PT3D` stack mapping in degrees, `LTNG` area scaling, `save_grid_bundle` /
   `load_grid_bundle` / `load_grid_metadata` / `export_netcdf` / `view_npz` /
   `preprocess_cmaq` 1D `dx1` handling) + end-to-end `step_3d` with `PHOT` +
   `CLDPROC` + `CTM_SFC_HONO`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import struct
import subprocess
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.aq_data import build_aq_data_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    CloudMet3D,
    Grid3D,
    Met3D,
    PhotMet3D,
    State3D,
    run_3d_hour,
    run_hourly_adjoint,
    run_hourly_hvp,
    step_3d,
)
from cmaq_jax.phot_data import load_csqy_data, load_optics_data
from cmaq_jax.hadv import HadvBcon, compute_hadv_substeps, hadv_coupled_step, hadv_step
from cmaq_jax.hdiff import (
    compute_hdiff_coeffs,
    compute_wind_deformation,
    hdiff_coupled_step,
    hdiff_multiscale_step,
    hdiff_step,
)
from cmaq_jax.io_cmaq import (
    DG2M,
    HourlyBundleLoader,
    PI180_CMAQ,
    REARTH_M,
    _area_grid_3d,
    _cell_area_m2,
    compute_latlon_dx1_dx2,
    convert_aero_emis_to_conc_rate,
    convert_emis_mol_s_to_ppmv_s,
    load_grid_bundle,
    load_grid_metadata,
    preprocess_cmaq_netcdf_case,
    save_grid_bundle,
)
from cmaq_jax.ltng import compute_ltng_no

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_HADV_BIN = REPO_ROOT / "reference" / "fortran_latgrd3" / "build" / "eval_latgrd3_hadv"
FORTRAN_HDIFF_BIN = REPO_ROOT / "reference" / "fortran_latgrd3" / "build" / "eval_latgrd3_hdiff"


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_fortran_latgrd3_hadv(
    *,
    gdtyp: int,
    xcell: float,
    ycell: float,
    yorig: float,
    dt_sec: int,
    astep_sec: np.ndarray,
    rhoj: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    conc0: np.ndarray,
    bcon: HadvBcon,
    n_sync_steps: int = 1,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    if not FORTRAN_HADV_BIN.is_file():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_HADV_BIN}")
    nz, ny, nx, n_spc = conc0.shape
    with tempfile.TemporaryDirectory() as tmpdir:
        in_p = Path(tmpdir) / "in.bin"
        out_p = Path(tmpdir) / "out.bin"
        with open(in_p, "wb") as f:
            f.write(
                struct.pack(
                    "<7i", gdtyp, nz, ny, nx, n_spc, int(dt_sec), int(n_sync_steps)
                )
            )
            np.asarray(astep_sec, dtype=np.int32).tofile(f)
            f.write(struct.pack("<3d", float(xcell), float(ycell), float(yorig)))
            np.ascontiguousarray(rhoj, dtype=np.float64).tofile(f)
            np.ascontiguousarray(u, dtype=np.float64).tofile(f)
            np.ascontiguousarray(v, dtype=np.float64).tofile(f)
            np.ascontiguousarray(conc0, dtype=np.float64).tofile(f)
            np.ascontiguousarray(bcon.rhoj_west, dtype=np.float64).tofile(f)
            np.ascontiguousarray(bcon.rhoj_east, dtype=np.float64).tofile(f)
            np.ascontiguousarray(bcon.rhoj_south, dtype=np.float64).tofile(f)
            np.ascontiguousarray(bcon.rhoj_north, dtype=np.float64).tofile(f)
            np.ascontiguousarray(bcon.west, dtype=np.float64).tofile(f)
            np.ascontiguousarray(bcon.east, dtype=np.float64).tofile(f)
            np.ascontiguousarray(bcon.south, dtype=np.float64).tofile(f)
            np.ascontiguousarray(bcon.north, dtype=np.float64).tofile(f)

        subprocess.run([str(FORTRAN_HADV_BIN), str(in_p), str(out_p)], check=True)
        with open(out_p, "rb") as f:
            dg2m_f, pi180_f = struct.unpack("<2d", f.read(16))
            rhoj_out = np.fromfile(f, dtype=np.float64, count=nz * ny * nx).reshape(nz, ny, nx)
            conc_out = np.fromfile(f, dtype=np.float64, count=nz * ny * nx * n_spc).reshape(
                nz, ny, nx, n_spc
            )
    return dg2m_f, pi180_f, rhoj_out, conc_out


def _run_fortran_latgrd3_hdiff(
    *,
    gdtyp: int,
    xcell: float,
    ycell: float,
    yorig: float,
    dt_sec: int,
    rhoj_halo: np.ndarray,
    uhat_jd: np.ndarray,
    vhat_jd: np.ndarray,
    msfd2: np.ndarray,
    conc0: np.ndarray,
) -> tuple[int, float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not FORTRAN_HDIFF_BIN.is_file():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_HDIFF_BIN}")
    nz, ny, nx, n_spc = conc0.shape
    with tempfile.TemporaryDirectory() as tmpdir:
        in_p = Path(tmpdir) / "in.bin"
        out_p = Path(tmpdir) / "out.bin"
        with open(in_p, "wb") as f:
            f.write(struct.pack("<6i", gdtyp, nz, ny, nx, n_spc, int(dt_sec)))
            f.write(struct.pack("<3d", float(xcell), float(ycell), float(yorig)))
            np.ascontiguousarray(rhoj_halo, dtype=np.float64).tofile(f)
            np.ascontiguousarray(uhat_jd, dtype=np.float64).tofile(f)
            np.ascontiguousarray(vhat_jd, dtype=np.float64).tofile(f)
            np.ascontiguousarray(msfd2, dtype=np.float64).tofile(f)
            np.ascontiguousarray(conc0, dtype=np.float64).tofile(f)

        subprocess.run([str(FORTRAN_HDIFF_BIN), str(in_p), str(out_p)], check=True)
        with open(out_p, "rb") as f:
            nsteps = struct.unpack("<i", f.read(4))[0]
            dg2m_f, pi180_f, dt_cfl = struct.unpack("<3d", f.read(24))
            deform = np.fromfile(f, dtype=np.float64, count=nz * ny * nx).reshape(nz, ny, nx)
            k11bar = np.fromfile(f, dtype=np.float64, count=nz * ny * (nx + 1)).reshape(
                nz, ny, nx + 1
            )
            k22bar = np.fromfile(f, dtype=np.float64, count=nz * (ny + 1) * nx).reshape(
                nz, ny + 1, nx
            )
            conc_out = np.fromfile(f, dtype=np.float64, count=nz * ny * nx * n_spc).reshape(
                nz, ny, nx, n_spc
            )
    return nsteps, dg2m_f, pi180_f, dt_cfl, deform, k11bar, k22bar, conc_out


def test_latgrd3_hadv_fortran_parity_midpoint_and_row_by_row() -> None:
    """Verify HADV against untouched CMAQ GDTYP=1 Fortran (midpoint scalar + row-by-row 1D dx1)."""
    rng = np.random.default_rng(7)
    nz, ny, nx, n_spc = 2, 6, 7, 3
    xcell_deg, ycell_deg, yorig_deg = 0.25, 0.25, 35.0
    dt_sec = 300
    astep_sec = np.array([150, 150], dtype=np.int32)

    rhoj = rng.uniform(0.9, 1.3, size=(nz, ny, nx))
    u = rng.uniform(-6.0, 8.0, size=(nz, ny, nx + 1))
    v = rng.uniform(-5.0, 5.0, size=(nz, ny + 1, nx))
    conc0 = rng.uniform(0.01, 0.2, size=(nz, ny, nx, n_spc))
    bcon = HadvBcon.from_interior(jnp.asarray(conc0), jnp.asarray(rhoj))

    # 1. Midpoint-scalar LATGRD3 parity vs. untouched CMAQ x_ppm.F/y_ppm.F (GDTYP_GD = 1)
    dg2m_f, pi180_f, rhoj_f, conc_f = _run_fortran_latgrd3_hadv(
        gdtyp=1,
        xcell=xcell_deg,
        ycell=ycell_deg,
        yorig=yorig_deg,
        dt_sec=dt_sec,
        astep_sec=astep_sec,
        rhoj=rhoj,
        u=u,
        v=v,
        conc0=conc0,
        bcon=bcon,
        n_sync_steps=2,
    )
    assert np.isclose(DG2M, dg2m_f, rtol=1e-8)
    assert np.isclose(PI180_CMAQ, pi180_f, rtol=1e-8)

    dx1_mid, dx2_mid = compute_latlon_dx1_dx2(
        xcell_deg, ycell_deg, yorig_deg, ny, mode="cmaq_midpoint"
    )
    c_j, rj_j, xy = hadv_step(
        conc0, rhoj, u, v, dx1_mid, dx2_mid, float(dt_sec),
        bcon=bcon, n_substeps=2, return_xy_first=True,
    )
    c_j, rj_j = hadv_step(
        c_j, rj_j, u, v, dx1_mid, dx2_mid, float(dt_sec),
        bcon=bcon, xy_first=xy, n_substeps=2,
    )
    # Within ~1.2e-9 relative delta from const_mod.f90 9-digit single-precision PI literal
    np.testing.assert_allclose(np.asarray(rj_j), rhoj_f, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(np.asarray(c_j), conc_f, rtol=1e-8, atol=1e-12)

    # Exact machine-precision check using Fortran's exact PI=3.14159265 DG2M/PI180
    dx1_f_exact = dg2m_f * xcell_deg * np.cos(pi180_f * (yorig_deg + ycell_deg * float(ny // 2)))
    dx2_f_exact = dg2m_f * ycell_deg
    c_ex, rj_ex, xy_ex = hadv_step(
        conc0, rhoj, u, v, dx1_f_exact, dx2_f_exact, float(dt_sec),
        bcon=bcon, n_substeps=2, return_xy_first=True,
    )
    c_ex, rj_ex = hadv_step(
        c_ex, rj_ex, u, v, dx1_f_exact, dx2_f_exact, float(dt_sec),
        bcon=bcon, xy_first=xy_ex, n_substeps=2,
    )
    np.testing.assert_allclose(np.asarray(rj_ex), rhoj_f, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(c_ex), conc_f, rtol=1e-13, atol=1e-14)

    # 2. Row-by-row untouched Fortran x_ppm.F oracle for 1D row-varying dx1(y) (10N..70N)
    dx1_rows, dx2_rows = compute_latlon_dx1_dx2(
        xcell_deg=1.0, ycell_deg=10.0, yorig_deg=10.0, ny=ny, mode="row_varying"
    )
    assert isinstance(dx1_rows, np.ndarray) and dx1_rows.shape == (ny,)
    assert dx1_rows[0] > dx1_rows[-1] * 2.0  # strong poleward shrinkage

    v_zero = np.zeros_like(v)
    c_row, rj_row = hadv_step(
        conc0, rhoj, u, v_zero, dx1_rows, dx2_rows, float(dt_sec),
        bcon=bcon, n_substeps=2,
    )
    # Compare every latitude row j independently against untouched Fortran x_ppm.F
    for j in range(ny):
        bcon_j = HadvBcon(
            west=bcon.west[:, j : j + 1, :],
            east=bcon.east[:, j : j + 1, :],
            south=bcon.south,
            north=bcon.north,
            rhoj_west=bcon.rhoj_west[:, j : j + 1],
            rhoj_east=bcon.rhoj_east[:, j : j + 1],
            rhoj_south=bcon.rhoj_south,
            rhoj_north=bcon.rhoj_north,
        )
        _, _, rj_fj, c_fj = _run_fortran_latgrd3_hadv(
            gdtyp=2,
            xcell=float(dx1_rows[j]),
            ycell=float(dx2_rows),
            yorig=0.0,
            dt_sec=dt_sec,
            astep_sec=astep_sec,
            rhoj=rhoj[:, j : j + 1, :],
            u=u[:, j : j + 1, :],
            v=np.zeros((nz, 2, nx), dtype=np.float64),
            conc0=conc0[:, j : j + 1, :, :],
            bcon=bcon_j,
            n_sync_steps=1,
        )
        np.testing.assert_allclose(np.asarray(rj_row)[:, j : j + 1, :], rj_fj, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(np.asarray(c_row)[:, j : j + 1, :, :], c_fj, rtol=1e-13, atol=1e-14)


def test_latgrd3_hdiff_fortran_parity_and_deform_audit() -> None:
    """Verify HDIFF against untouched CMAQ GDTYP=1 Fortran at equator & mid-latitude."""
    rng = np.random.default_rng(19)
    nz, ny, nx, n_spc = 2, 5, 6, 2
    xcell_deg, ycell_deg = 0.2, 0.2
    dt_sec = 300

    rhoj_halo = rng.uniform(0.95, 1.25, size=(nz, ny + 2, nx + 2))
    rhoj = rhoj_halo[:, 1:-1, 1:-1]
    uhat = rng.uniform(-4.0, 5.0, size=(nz, ny, nx + 1))
    vhat = rng.uniform(-4.0, 4.0, size=(nz, ny + 1, nx))
    msfd2 = np.ones((ny + 1, nx + 1), dtype=np.float64)
    conc0 = rng.uniform(0.02, 0.15, size=(nz, ny, nx, n_spc))

    # 1. Equator (lat_mid = 0 -> cos(0) = 1): end-to-end DEFORM->HCDIFF3D->HDIFF parity
    yorig_eq = -ycell_deg * float(ny // 2)
    nsteps_f, dg2m_f, pi180_f, dtc_f, def_f, k11_f, k22_f, conc_f = _run_fortran_latgrd3_hdiff(
        gdtyp=1,
        xcell=xcell_deg,
        ycell=ycell_deg,
        yorig=yorig_eq,
        dt_sec=dt_sec,
        rhoj_halo=rhoj_halo,
        uhat_jd=uhat,
        vhat_jd=vhat,
        msfd2=msfd2,
        conc0=conc0,
    )
    dx1_eq, dx2_eq = compute_latlon_dx1_dx2(xcell_deg, ycell_deg, yorig_eq, ny, mode="cmaq_midpoint")
    def_j = compute_wind_deformation(uhat, vhat, rhoj, dx1_eq, dx2_eq, rhoj_halo=rhoj_halo)
    k11_j, k22_j, dtc_j = compute_hdiff_coeffs(def_j, dx1_eq, dx2_eq, msfd2=msfd2)
    conc_j = hdiff_step(
        conc0, rhoj, k11_j, k22_j, dx1_eq, dx2_eq, float(dt_sec),
        dt_cfl=dtc_j, rhoj_halo=rhoj_halo, bc="cmaq_dirichlet",
    )
    assert nsteps_f >= 1
    np.testing.assert_allclose(np.asarray(def_j), def_f, rtol=1e-8, atol=1e-13)
    np.testing.assert_allclose(np.asarray(k11_j), k11_f, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(np.asarray(k22_j), k22_f, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(float(dtc_j), dtc_f, rtol=1e-8)
    np.testing.assert_allclose(np.asarray(conc_j), conc_f, rtol=1e-8, atol=1e-13)

    # 2. Mid-latitude (lat_mid = 40N): hdiff.F uses COS on DX1; deform.F L185-187 has swapped COS on DX2
    yorig_mid = 40.0 - ycell_deg * float(ny // 2)
    _, dg2m_m, pi180_m, dtc_m, def_m, k11_m, k22_m, conc_m = _run_fortran_latgrd3_hdiff(
        gdtyp=1,
        xcell=xcell_deg,
        ycell=ycell_deg,
        yorig=yorig_mid,
        dt_sec=dt_sec,
        rhoj_halo=rhoj_halo,
        uhat_jd=uhat,
        vhat_jd=vhat,
        msfd2=msfd2,
        conc0=conc0,
    )
    dx1_m, dx2_m = compute_latlon_dx1_dx2(xcell_deg, ycell_deg, yorig_mid, ny, mode="cmaq_midpoint")
    # Given Fortran's k11bar/k22bar/dt_cfl, hdiff_step matches untouched hdiff.F (COS on DX1)
    conc_hdiff_only = hdiff_step(
        conc0, rhoj, k11_m, k22_m, dx1_m, dx2_m, float(dt_sec),
        dt_cfl=dtc_m, rhoj_halo=rhoj_halo, bc="cmaq_dirichlet",
    )
    np.testing.assert_allclose(np.asarray(conc_hdiff_only), conc_m, rtol=1e-8, atol=1e-13)

    # Confirm upstream CMAQ deform.F L185-187 swapped-COS behavior explicitly
    cos_m = np.cos(pi180_m * 40.0)
    def_swapped = compute_wind_deformation(
        uhat, vhat, rhoj, dg2m_m * xcell_deg, dg2m_m * ycell_deg * cos_m, rhoj_halo=rhoj_halo
    )
    np.testing.assert_allclose(np.asarray(def_swapped), def_m, rtol=1e-13, atol=1e-14)


def test_latgrd3_jax_grad_finite_difference_parity() -> None:
    """Verify jax.grad parity vs. central FD for 1D dx1(y) in HADV and HDIFF (incl. dt_cfl=None)."""
    rng = np.random.default_rng(31)
    nz, ny, nx, n_spc = 2, 5, 6, 2
    dx1_rows, dx2_sc = compute_latlon_dx1_dx2(0.5, 5.0, 20.0, ny, mode="row_varying")
    dx1_j = jnp.asarray(dx1_rows, dtype=jnp.float64)
    dx2_j = jnp.asarray(dx2_sc, dtype=jnp.float64)

    conc0 = jnp.asarray(rng.uniform(0.05, 0.25, size=(nz, ny, nx, n_spc)))
    rhoj = jnp.asarray(rng.uniform(0.9, 1.3, size=(nz, ny, nx)))
    u = jnp.asarray(rng.uniform(-4.0, 6.0, size=(nz, ny, nx + 1)))
    v = jnp.asarray(rng.uniform(-4.0, 4.0, size=(nz, ny + 1, nx)))
    w = jnp.asarray(rng.uniform(0.5, 1.5, size=(nz, ny, nx, n_spc)))

    # 1. HADV jax.grad w.r.t. (conc, rhoj, u, v, dx1, dx2)
    def hadv_loss(c, rj, u_in, v_in, d1, d2):
        c_out, rj_out = hadv_step(c, rj, u_in, v_in, d1, d2, 300.0, n_substeps=2)
        return jnp.sum(c_out * w) + 0.1 * jnp.sum(rj_out)

    hadv_args = (conc0, rhoj, u, v, dx1_j, dx2_j)
    hadv_grads = jax.grad(hadv_loss, argnums=(0, 1, 2, 3, 4, 5))(*hadv_args)
    for g in hadv_grads:
        assert np.all(np.isfinite(np.asarray(g)))
    dirs = tuple(jnp.asarray(rng.standard_normal(a.shape)) * jnp.maximum(jnp.abs(a), 1.0) for a in hadv_args)
    eps = 1.0e-7
    fd = (
        float(hadv_loss(*(a + eps * d for a, d in zip(hadv_args, dirs))))
        - float(hadv_loss(*(a - eps * d for a, d in zip(hadv_args, dirs))))
    ) / (2.0 * eps)
    ad = sum(float(jnp.sum(g * d)) for g, d in zip(hadv_grads, dirs))
    assert np.isclose(ad, fd, rtol=1e-6, atol=1e-10)

    # 2. HDIFF multiscale (and dt_cfl=None fallback inside hdiff_step) jax.grad
    def hdiff_loss(c, rj, u_in, v_in, d1, d2):
        c_ms = hdiff_multiscale_step(
            c, rj, u_in, v_in, d1, d2, 300.0, bc="zero_flux", n_substeps=3
        )
        # Also exercise dt_cfl=None fallback with 1D dx1(y)
        k11 = jnp.full((nz, ny, nx + 1), 1500.0, dtype=jnp.float64)
        k22 = jnp.full((nz, ny + 1, nx), 1500.0, dtype=jnp.float64)
        c_auto = hdiff_step(c_ms, rj, k11, k22, d1, d2, 300.0, dt_cfl=None, bc="zero_flux")
        return jnp.sum(c_auto * w)

    hdiff_grads = jax.grad(hdiff_loss, argnums=(0, 1, 2, 3, 4, 5))(*hadv_args)
    for g in hdiff_grads:
        assert np.all(np.isfinite(np.asarray(g)))
    fd_h = (
        float(hdiff_loss(*(a + eps * d for a, d in zip(hadv_args, dirs))))
        - float(hdiff_loss(*(a - eps * d for a, d in zip(hadv_args, dirs))))
    ) / (2.0 * eps)
    ad_h = sum(float(jnp.sum(g * d)) for g, d in zip(hdiff_grads, dirs))
    assert np.isclose(ad_h, fd_h, rtol=1e-6, atol=1e-10)

    # 3. 2nd-order AD (jvp(grad) / HVP) through coupled HADV + HDIFF with 1D dx1(y)
    def combined_loss(c, rj, u_in, v_in, d1, d2):
        c_adv, rj_adv = hadv_step(c, rj, u_in, v_in, d1, d2, 300.0, n_substeps=2)
        c_ms = hdiff_multiscale_step(
            c_adv, rj_adv, u_in, v_in, d1, d2, 300.0, bc="zero_flux", n_substeps=2
        )
        return jnp.sum(c_ms * w)

    comb_grad_fn = jax.grad(combined_loss, argnums=(0, 1, 2, 3, 4, 5))
    g_comb, hvp_comb = jax.jvp(comb_grad_fn, hadv_args, dirs)
    for g_arr, h_arr in zip(g_comb, hvp_comb):
        assert np.all(np.isfinite(np.asarray(g_arr)))
        assert np.all(np.isfinite(np.asarray(h_arr)))
    eps2 = 1.0e-6
    g_p = comb_grad_fn(*(a + eps2 * d for a, d in zip(hadv_args, dirs)))
    g_m = comb_grad_fn(*(a - eps2 * d for a, d in zip(hadv_args, dirs)))
    d2_ad = sum(float(jnp.sum(h * d)) for h, d in zip(hvp_comb, dirs))
    d2_fd = sum(
        float(jnp.sum(((gp - gm) / (2.0 * eps2)) * d))
        for gp, gm, d in zip(g_p, g_m, dirs)
    )
    assert np.isclose(d2_ad, d2_fd, rtol=1e-5, atol=1e-9)


def test_latgrd3_physics_invariants_high_lat_stability_and_conformal_invariance() -> None:
    """Verify unweighted mass conservation, well-mixed uniformity, 78N stability, and conformal invariance."""
    rng = np.random.default_rng(99)
    nz, ny, nx, n_spc = 2, 8, 8, 2
    # Latitudes spanning 15N .. 78N (strong polar convergence: cos(78 deg) ~= 0.208)
    dx1_hi, dx2_hi = compute_latlon_dx1_dx2(0.25, 9.0, 10.5, ny, mode="row_varying")
    assert isinstance(dx1_hi, np.ndarray) and dx1_hi[-1] < 0.25 * dx2_hi

    rhoj = rng.uniform(0.85, 1.3, size=(nz, ny, nx))
    conc0 = rng.uniform(0.01, 0.3, size=(nz, ny, nx, n_spc))
    u_closed = rng.uniform(-8.0, 8.0, size=(nz, ny, nx + 1))
    u_closed[:, :, 0] = 0.0
    u_closed[:, :, -1] = 0.0
    v_closed = rng.uniform(-6.0, 6.0, size=(nz, ny + 1, nx))
    v_closed[:, 0, :] = 0.0
    v_closed[:, -1, :] = 0.0

    # 1. HADV unweighted mass conservation (sum_{z,y,x} q) and well-mixed uniformity
    q0 = rhoj[..., None] * conc0
    q_hadv, rj_hadv, _ = hadv_coupled_step(q0, rhoj, u_closed, v_closed, dx1_hi, dx2_hi, 300.0)
    np.testing.assert_allclose(
        np.sum(np.asarray(q_hadv), axis=(1, 2)),
        np.sum(q0, axis=(1, 2)),
        rtol=1e-13,
        atol=1e-14,
    )
    c_unif = np.full_like(conc0, 0.123456)
    c_u_out, _ = hadv_step(c_unif, rhoj, u_closed, v_closed, dx1_hi, dx2_hi, 300.0)
    np.testing.assert_allclose(np.asarray(c_u_out), c_unif, rtol=1e-14, atol=1e-15)

    # 2. HDIFF zero_flux unweighted mass conservation, well-mixed uniformity, and 78N FTCS stability
    c_diff = hdiff_multiscale_step(
        conc0, rhoj, u_closed, v_closed, dx1_hi, dx2_hi, 600.0, bc="zero_flux"
    )
    assert np.all(np.isfinite(np.asarray(c_diff)))
    assert float(np.min(c_diff)) >= float(np.min(conc0)) - 1e-12
    assert float(np.max(c_diff)) <= float(np.max(conc0)) + 1e-12
    np.testing.assert_allclose(
        np.sum(np.asarray(c_diff) * rhoj[..., None], axis=(1, 2)),
        np.sum(q0, axis=(1, 2)),
        rtol=1e-13,
        atol=1e-14,
    )
    # Also test hdiff_coupled_step with dt_cfl=None fallback directly at high latitude
    k11 = np.full((nz, ny, nx + 1), 8000.0, dtype=np.float64)
    k22 = np.full((nz, ny + 1, nx), 8000.0, dtype=np.float64)
    q_diff_auto = hdiff_coupled_step(
        q0, rhoj, k11, k22, dx1_hi, dx2_hi, 600.0, dt_cfl=None, bc="zero_flux"
    )
    assert np.all(np.isfinite(np.asarray(q_diff_auto)))
    c_auto = np.asarray(q_diff_auto) / rhoj[..., None]
    assert float(np.min(c_auto)) >= float(np.min(conc0)) - 1e-12
    assert float(np.max(c_auto)) <= float(np.max(conc0)) + 1e-12
    np.testing.assert_allclose(
        np.sum(np.asarray(q_diff_auto), axis=(1, 2)),
        np.sum(q0, axis=(1, 2)),
        rtol=1e-13,
        atol=1e-14,
    )
    c_hd_unif = hdiff_multiscale_step(
        c_unif, rhoj, u_closed, v_closed, dx1_hi, dx2_hi, 600.0, bc="zero_flux"
    )
    np.testing.assert_allclose(np.asarray(c_hd_unif), c_unif, rtol=1e-14, atol=1e-15)

    # 3. Validation checks (bad shape raises ValueError, non-positive dx1 raises via scalar eqxi.error_if)
    with pytest.raises(ValueError, match="dx1"):
        compute_hadv_substeps(u_closed, v_closed, np.ones(ny + 1), dx2_hi, 300.0)
    with pytest.raises(ValueError, match="dx1"):
        compute_wind_deformation(u_closed, v_closed, rhoj, np.ones(ny + 1), dx2_hi)
    bad_dx1 = dx1_hi.copy()
    bad_dx1[2] = -10.0
    for bad_d1 in (-10.0, bad_dx1):
        with pytest.raises(Exception):
            jax.block_until_ready(compute_hadv_substeps(u_closed, v_closed, bad_d1, dx2_hi, 300.0))
        with pytest.raises(Exception):
            jax.block_until_ready(hadv_coupled_step(q0, rhoj, u_closed, v_closed, bad_d1, dx2_hi, 300.0))
        with pytest.raises(Exception):
            jax.block_until_ready(
                hdiff_coupled_step(q0, rhoj, k11, k22, bad_d1, dx2_hi, 300.0, dt_cfl=None, bc="zero_flux")
            )
        with pytest.raises(Exception):
            jax.block_until_ready(
                hdiff_coupled_step(q0, rhoj, k11, k22, bad_d1, dx2_hi, 300.0, n_substeps=2, bc="zero_flux")
            )

    # 4. Conformal scalar dx1 produces bit-identical output whether passed as float or 0-D jax array
    c_sc1, rj_sc1 = hadv_step(conc0, rhoj, u_closed, v_closed, 12000.0, 12000.0, 300.0)
    c_sc2, rj_sc2 = hadv_step(
        conc0, rhoj, u_closed, v_closed,
        jnp.asarray(12000.0, dtype=jnp.float64), jnp.asarray(12000.0, dtype=jnp.float64), 300.0,
    )
    np.testing.assert_array_equal(np.asarray(c_sc1), np.asarray(c_sc2))
    np.testing.assert_array_equal(np.asarray(rj_sc1), np.asarray(rj_sc2))


def test_latgrd3_io_cmaq_emis_metadata_and_step3d_roundtrip() -> None:
    """Verify GDTYP=1 preprocessing, CELLVOL/DESID/PT3D/LTNG broadcasting, metadata, and step_3d."""
    netCDF4 = pytest.importorskip("netCDF4")

    nz, ny, nx = 4, 4, 5
    xcell_deg, ycell_deg = 0.5, 0.5
    xorig_deg, yorig_deg = -100.0, 30.0
    dx1_exp, dx2_exp = compute_latlon_dx1_dx2(xcell_deg, ycell_deg, yorig_deg, ny, mode="row_varying")
    assert isinstance(dx1_exp, np.ndarray)

    # 1. Unit tests for _area_grid_3d, convert_emis_mol_s_to_ppmv_s, convert_aero_emis, ltng
    msfx2 = np.full((ny, nx), 1.0, dtype=np.float64)
    area_3d = _area_grid_3d(dx1_exp, dx2_exp, msfx2)
    assert isinstance(area_3d, np.ndarray) and area_3d.shape == (1, ny, nx)
    np.testing.assert_allclose(area_3d[0, :, 0], dx1_exp * dx2_exp, rtol=1e-14)

    x3face = np.linspace(1.0, 0.0, nz + 1, dtype=np.float64)
    rhoj = np.full((nz, ny, nx), 1000.0, dtype=np.float64)
    dens = np.full((nz, ny, nx), 1.15, dtype=np.float64)
    emis_mol_s = np.ones((2, ny, nx, 3), dtype=np.float64)
    ppmv_s = convert_emis_mol_s_to_ppmv_s(emis_mol_s, rhoj, dx1_exp, dx2_exp, x3face=x3face)
    assert ppmv_s.shape == (2, ny, nx, 3)
    # Smaller cell area at higher latitude (row -1) yields larger ppmV/s for same mol/s
    assert ppmv_s[0, -1, 0, 0] > ppmv_s[0, 0, 0, 0]

    ae_rates = convert_aero_emis_to_conc_rate(
        np.ones((ny, nx, 2, 3)), np.ones((ny, nx, 3)), np.ones((ny, nx, 3)),
        rhoj, dens, dx1_exp, dx2_exp, x3face=x3face,
    )
    assert float(ae_rates.mass[-1, 0, 0, 0]) > float(ae_rates.mass[0, 0, 0, 0])

    ltng_no = compute_ltng_no(
        jnp.ones((ny, nx)),
        jnp.ones((ny, nx)),
        jnp.ones((ny, nx)),
        jnp.full((ny, nx), 101325.0),
        jnp.asarray(x3face),
        cell_area_km2=_cell_area_m2(dx1_exp, dx2_exp) * 1.0e-6,
        use_ltng_data=True,
    )
    assert ltng_no.shape == (nz, ny, nx)
    assert float(jnp.sum(ltng_no[:, 0, 0])) > float(jnp.sum(ltng_no[:, -1, 0]))

    # 2. Full synthetic GDTYP=1 IOAPI NetCDF bundle preprocessing + metadata + step_3d
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    mech_species = model.mech.species
    n_spc = len(mech_species)
    spc = model.mech.species_index

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        def _make_ioapi(path: Path, n_t: int, n_l: int, n_r: int, n_c: int, gdtyp: int = 1):
            ds = netCDF4.Dataset(path, "w")
            ds.GDTYP = gdtyp
            ds.XORIG = xorig_deg
            ds.YORIG = yorig_deg
            ds.XCELL = xcell_deg
            ds.YCELL = ycell_deg
            ds.VGTYP = 7
            ds.VGTOP = 5000.0
            ds.VGLVLS = x3face.astype(np.float32)
            ds.SDATE = 2022182
            ds.STIME = 120000
            ds.TSTEP = 10000
            ds.GDNAM = "LATLON_TEST"
            ds.createDimension("TSTEP", n_t)
            ds.createDimension("DATE-TIME", 2)
            ds.createDimension("LAY", n_l)
            ds.createDimension("VAR", 1)
            ds.createDimension("ROW", n_r)
            ds.createDimension("COL", n_c)
            tf = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
            for t in range(n_t):
                tf[t, :, 0] = 2022182
                tf[t, :, 1] = 120000 + t * 10000
            return ds

        # GRIDCRO2D (GDTYP=1)
        gcro_p = tmp / "GRIDCRO2D.nc"
        with _make_ioapi(gcro_p, 1, 1, ny, nx, gdtyp=1) as ds:
            lat_c = yorig_deg + (np.arange(ny) + 0.5) * ycell_deg
            lon_c = xorig_deg + (np.arange(nx) + 0.5) * xcell_deg
            lat2d, lon2d = np.meshgrid(lat_c, lon_c, indexing="ij")
            for vname, arr in (
                ("LAT", lat2d),
                ("LON", lon2d),
                ("MSFX2", np.ones((ny, nx))),
                ("PURB", np.full((ny, nx), 50.0)),
                ("HT", np.zeros((ny, nx))),
                ("LWMASK", np.ones((ny, nx))),
            ):
                v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[0, 0] = arr.astype(np.float32)

        # GRIDDOT2D
        gdot_p = tmp / "GRIDDOT2D.nc"
        with _make_ioapi(gdot_p, 1, 1, ny + 1, nx + 1, gdtyp=1) as ds:
            v = ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[0, 0] = np.ones((ny + 1, nx + 1), dtype=np.float32)

        # METCRO3D
        m3d_p = tmp / "METCRO3D.nc"
        zf_1d = np.array([40.0, 140.0, 400.0, 1200.0], dtype=np.float32)
        zh_1d = np.array([20.0, 90.0, 270.0, 800.0], dtype=np.float32)
        with _make_ioapi(m3d_p, 1, nz, ny, nx, gdtyp=1) as ds:
            for vname, val in (
                ("TA", 295.0),
                ("PRES", 101325.0),
                ("QV", 0.01),
                ("DENS", 1.18),
                ("DENSA_J", 1000.0),
                ("JACOBM", 850.0),
                ("QC", 0.0),
                ("QI", 0.0),
            ):
                v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[0] = np.full((nz, ny, nx), val, dtype=np.float32)
            v_zf = ds.createVariable("ZF", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v_zh = ds.createVariable("ZH", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v_zf[0] = zf_1d[:, None, None]
            v_zh[0] = zh_1d[:, None, None]

        # METDOT3D
        mdot_p = tmp / "METDOT3D.nc"
        with _make_ioapi(mdot_p, 1, nz, ny + 1, nx + 1, gdtyp=1) as ds:
            for vname, val in (("UWINDC", 2.0), ("VWINDC", 1.0)):
                v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[0] = np.full((nz, ny + 1, nx + 1), val, dtype=np.float32)

        # METCRO2D
        m2d_p = tmp / "METCRO2D.nc"
        with _make_ioapi(m2d_p, 1, 1, ny, nx, gdtyp=1) as ds:
            for vname, val in (
                ("PBL", 600.0),
                ("USTAR", 0.35),
                ("MOLI", -0.01),
                ("HFX", 120.0),
                ("LH", 50.0),
                ("TEMP2", 295.0),
                ("TEMPG", 296.0),
                ("Q2", 0.01),
                ("PRSFC", 101325.0),
                ("LAI", 3.5),
                ("VEG", 0.7),
                ("RADYNI", 0.025),
                ("RSTOMI", 0.01),
                ("ZRUF", 0.1),
                ("SOIM1", 0.2),
                ("SNOCOV", 0.0),
                ("SEAICE", 0.0),
            ):
                v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[0, 0] = np.full((ny, nx), val, dtype=np.float32)

        # ICON
        icon_p = tmp / "ICON.nc"
        with _make_ioapi(icon_p, 1, nz, ny, nx, gdtyp=1) as ds:
            for sname, val in (("O3", 0.045), ("NO2", 0.025), ("HONO", 0.0005), ("HNO3", 0.005)):
                v = ds.createVariable(sname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[0] = np.full((nz, ny, nx), val, dtype=np.float32)

        # EMIS (area flux in g/m2/s to exercise DESID _area_grid_3d broadcasting)
        emis_p = tmp / "EMIS.nc"
        with _make_ioapi(emis_p, 1, 1, ny, nx, gdtyp=1) as ds:
            v = ds.createVariable("NO2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = "g/m2/s"
            v[0, 0] = np.full((ny, nx), 1.0e-7, dtype=np.float32)

        bundle_dir = tmp / "bundle"
        preprocess_cmaq_netcdf_case(
            gridcro2d_path=gcro_p,
            griddot2d_path=gdot_p,
            metcro3d_path=m3d_p,
            metdot3d_path=mdot_p,
            metcro2d_path=m2d_p,
            icon_path=icon_p,
            emis_paths=[("GRIDDED_EMIS", emis_p)],
            mech_species=mech_species,
            output_dir=bundle_dir,
            mech_name="cb6r5_ae7_aq",
            enable_m3dry=True,
            enable_desid=True,
        )

        # Verify bundle loading and all metadata/script readers handle 1D dx1 cleanly
        grid, extras = load_grid_bundle(bundle_dir / "grid.npz")
        assert grid.dx1.shape == (ny,)
        assert grid.dx2.ndim == 0
        assert grid.purb is not None and grid.purb.shape == (ny, nx)
        np.testing.assert_allclose(np.asarray(grid.dx1), dx1_exp, rtol=1e-13)
        np.testing.assert_allclose(float(grid.dx2), dx2_exp, rtol=1e-13)
        assert extras["gdtyp"] == 1
        assert np.isclose(extras["xcell"], xcell_deg)
        assert np.isclose(extras["ycell"], ycell_deg)

        meta = load_grid_metadata(bundle_dir)
        assert isinstance(meta["dx1"], np.ndarray) and meta["dx1"].shape == (ny,)
        assert np.isclose(meta["xcell"], xcell_deg)

        exp_mod = _load_script_module("scripts/export_netcdf.py", "export_netcdf_mod")
        exp_meta = exp_mod.load_grid_meta_np(bundle_dir / "grid.npz")
        assert isinstance(exp_meta["dx1"], np.ndarray) and exp_meta["dx1"].shape == (ny,)
        # Also verify export_netcdf CF coordinate setup when xcell is absent and dx1 is 1D
        meta_no_xcell = {k: v for k, v in exp_meta.items() if k != "xcell"}
        nc_test_p = tmp / "test_export.nc"
        with netCDF4.Dataset(nc_test_p, "w") as ds_out:
            exp_mod._write_cf_grid_and_crs(
                ds_out,
                ny=ny,
                nx=nx,
                nz=nz,
                time_vals=np.array([0.0], dtype=np.float64),
                time_units="hours since 2022-07-01 12:00:00",
                grid_meta=meta_no_xcell,
                title="LATGRD3 export test",
                history="unit test",
            )
            assert ds_out.variables["x"].shape == (nx,)
            assert ds_out.variables["y"].shape == (ny,)

        view_mod = _load_script_module("scripts/view_npz.py", "view_npz_mod")
        view_meta = view_mod._load_grid_meta(bundle_dir / "grid.npz")
        assert isinstance(view_meta["dx1"], np.ndarray) and view_meta["dx1"].shape == (ny,)

        prep_mod = _load_script_module("scripts/preprocess_cmaq.py", "preprocess_cmaq_mod")
        crs_str = prep_mod._format_crs_summary(meta)
        assert "Lat-Lon" in crs_str and "deg" in crs_str

        # Verify save_grid_bundle round-trip preserves grid.purb even when purb kwarg omitted
        grid2_p = tmp / "grid_rt.npz"
        save_grid_bundle(grid2_p, grid)
        grid2, _ = load_grid_bundle(grid2_p)
        assert grid2.purb is not None
        np.testing.assert_allclose(np.asarray(grid2.purb), np.asarray(grid.purb), rtol=1e-6)

        # Run 1 full step_3d on the LATGRD3 bundle with PHOT + CLDPROC + CTM_SFC_HONO enabled
        loader = HourlyBundleLoader(bundle_dir, n_spc=n_spc, prefetch=False)
        met0 = loader.load_hour(0)
        assert met0.lai is not None and met0.lai.shape == (ny, nx)
        phot_table = load_csqy_data(model.mech)
        optics_table = load_optics_data()
        aero_map = build_aero_mech_map(model.mech, mech_name="cb6r5_ae7_aq")
        aq_table = build_aq_data_table(
            aero_table=aero_map.aero_table,
            gc_species_override=model.mech.species,
            nr_species_override=aero_map.nr_names,
        )
        met0_full = Met3D(
            **{
                **{f: getattr(met0, f) for f in Met3D.__dataclass_fields__},
                "phot_met": PhotMet3D(
                    cos_sza=jnp.full((ny, nx), 0.75, dtype=jnp.float64),
                    rsqd=jnp.asarray(1.0, dtype=jnp.float64),
                    zsfc=jnp.zeros((ny, nx), dtype=jnp.float64),
                    total_o3_col=jnp.full((ny, nx), 300.0, dtype=jnp.float64),
                ),
                "cloud_met": CloudMet3D(
                    qc=jnp.full((nz, ny, nx), 1.0e-5, dtype=jnp.float64),
                    qi=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
                    qr=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
                    qs=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
                    qg=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
                    rn=jnp.zeros((ny, nx), dtype=jnp.float64),
                    rc=jnp.full((ny, nx), 0.05, dtype=jnp.float64),
                    lwmask=jnp.ones((ny, nx), dtype=jnp.float64),
                    cosz=jnp.full((ny, nx), 0.75, dtype=jnp.float64),
                    metstep_hr=jnp.asarray(1.0, dtype=jnp.float64),
                ),
            }
        )
        state1 = step_3d(
            model.rtab,
            model.ktab,
            loader.init_state,
            met0_full,
            loader.grid,
            300.0,
            sparse_pattern=model.sparse_lu,
            phot_table=phot_table,
            optics_table=optics_table,
            o3_idx=spc["O3"],
            no2_idx=spc["NO2"],
            enable_inline_phot=True,
            enable_phot_cloud_optics=True,
            phot_use_acm_cloud=True,
            aq_table=aq_table,
            enable_cldproc=True,
            enable_sfc_hono=True,
            hono_idx=spc["HONO"],
            hno3_idx=spc["HNO3"],
        )
        assert np.all(np.isfinite(np.asarray(state1.conc)))
        assert float(state1.conc[0, 0, 0, spc["HONO"]]) > 0.0

        # Verify run_3d_hour + run_hourly_adjoint + run_hourly_hvp with 1D dx1, purb, and lai
        met1_interp = Met3D(
            **{
                **{f: getattr(met0, f) for f in Met3D.__dataclass_fields__},
                "lai": met0.lai * 1.1,
            }
        )

        def _hr_step(st, scale, pair):
            ms, me = pair
            ms_s = Met3D(**{**{f: getattr(ms, f) for f in Met3D.__dataclass_fields__}, "emis": ms.emis * scale})
            me_s = Met3D(**{**{f: getattr(me, f) for f in Met3D.__dataclass_fields__}, "emis": me.emis * scale})
            return run_3d_hour(
                model.rtab,
                model.ktab,
                st,
                ms_s,
                loader.grid,
                met_end=me_s,
                n_steps=1,
                dt_sec=300.0,
                sparse_pattern=model.sparse_lu,
                vdiff_n_substeps=2,
                hadv_n_substeps=1,
                hdiff_n_substeps=1,
                enable_sfc_hono=True,
                no2_idx=spc["NO2"],
                hono_idx=spc["HONO"],
                hno3_idx=spc["HNO3"],
            )

        adj = run_hourly_adjoint(
            _hr_step,
            loader.init_state,
            [jnp.asarray(1.0)],
            1,
            hour_static=[(met0, met1_interp)],
            hour_loss_fn=lambda out, _: jnp.sum(out.aconc[0, :, :, spc["HONO"]]),
        )
        assert np.isfinite(float(adj.loss)) and np.isfinite(float(adj.hour_grads[0]))
        hvp_r = run_hourly_hvp(
            _hr_step,
            loader.init_state,
            jax.tree_util.tree_map(jnp.zeros_like, loader.init_state),
            [jnp.asarray(1.0)],
            [jnp.asarray(1.0)],
            1,
            hour_static=[(met0, met1_interp)],
            hour_loss_fn=lambda out, _: jnp.sum(out.aconc[0, :, :, spc["HONO"]]),
        )
        assert np.isfinite(float(hvp_r.hour_hvps[0]))
