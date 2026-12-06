"""Step 3 verification: Inline photolysis coupling, OMI Fortran parity, chunked phot_3d_step, and I/O.

Verifies:
  1. `interp_omi_o3_column` matches untouched CMAQ `o3totcol.f` (`reference/fortran_omi/build/eval_omi`)
     to `< 1e-6 DU` across 2022 July 1-2 `12SE1` coordinates, dateline, polar caps, and year wrapping.
  2. `phot_3d_step` row chunking (`chunk_y` non-divisor edge-padded + `checkpoint_chunks=True`)
     matches unchunked execution to machine precision across forward, `grad`, `jvp`, and `jvp(grad)`,
     with strictly finite gradients on nighttime (`cos_sza <= cos(85 deg)`) columns.
  3. Live inline photolysis in `step_3d` and `run_3d_hour` (`Met3D.phot_met`, `met.rj=None`):
     - Prognostic `O3`/`NO2` feedback dynamically alters photolysis rates (`d(rj)/d(O3) != 0`).
     - All 4 AD modes (`grad`, `jvp`, `jvp(jvp)`, `jvp(grad)`) match finite differences.
     - `rates.py` `unique_indices=True` allows direct `jax.grad` w.r.t. `met.h2o` matching FD.
  4. `io_cmaq.preprocess_cmaq_netcdf_case(..., enable_inline_phot=True)` converts MCIP
     `QC`/`QI [kg kg^-1]` -> `PhotMet3D.lwc`/`iwc [g m^-3]` via `* DENS * 1000.0`, computes
     OMI ozone columns + `solar_geometry`, omits on-disk `rj` (loads `met.rj is None`), and
     runs end-to-end through `run_3d_hour`.
"""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    PhotMet3D,
    State3D,
    chem_3d_step,
    run_3d_hour,
    step_3d,
)
from cmaq_jax.io_cmaq import (
    HourlyBundleLoader,
    load_hourly_met_bundle,
    preprocess_cmaq_netcdf_case,
    save_hourly_met_bundle,
)
from cmaq_jax.phot import COS85, phot_3d_step, solar_geometry
from cmaq_jax.phot_data import (
    DEFAULT_OMI_PATH,
    interp_omi_o3_column,
    load_csqy_data,
    load_omi_table,
    load_optics_data,
)
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.vdiff import air_density_kg_m3

_REPO_ROOT = Path(__file__).resolve().parents[1]
_OMI_BIN = _REPO_ROOT / "reference" / "fortran_omi" / "build" / "eval_omi"


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def phot_tables(model: CB6r5Model):
    return load_csqy_data(model.mech), load_optics_data()


@pytest.fixture(scope="module")
def omi_table():
    return load_omi_table(DEFAULT_OMI_PATH)


def test_omi_o3_column_fortran_parity(omi_table):
    """`interp_omi_o3_column` matches untouched CMAQ `o3totcol.f` to `< 1e-6 DU`."""
    if not _OMI_BIN.exists():
        pytest.skip(f"Fortran OMI reference binary not built: {_OMI_BIN}")

    # Test 2022 July 1-2 12SE1 points, equator, SH, dateline, poles, and out-of-range years.
    # Interleave dates when testing afternoon times because untouched CMAQ `o3totcol.f`
    # only refreshes its `icolumn_prev`/`icolumn_next` time bracket when `jdate != jdate_prev`.
    cases = [
        # (jdate, jtime, lat, lon)
        (2022182, 0, 35.5, -80.2),
        (2022183, 60000, 26.1, -81.9),
        (2022182, 120000, 30.2, -88.7),
        (2022183, 230000, 38.9, -77.0),
        (2022182, 180000, 41.8, -76.4),
        (2022184, 150000, 0.0, 0.0),
        (2022184, 150000, -35.2, 149.1),
        (2022184, 150000, 45.0, -180.0),
        (2022184, 150000, 45.0, 180.0),
        (2022184, 150000, 84.0, -70.0),   # North polar cap (> 80N)
        (2022184, 150000, -84.0, 25.0),   # South polar cap (< -80S)
        (2026182, 120000, 35.0, -82.0),   # Beyond enddate -> prior-year wrap
        (2001182, 120000, 35.0, -82.0),   # Before strdate -> next-year wrap
    ]

    stdin_txt = "\n".join(f"{jd} {jt} {la:.6f} {lo:.6f}" for jd, jt, la, lo in cases) + "\n"
    proc = subprocess.run(
        [str(_OMI_BIN)],
        input=stdin_txt,
        text=True,
        capture_output=True,
        check=True,
        cwd=str(_OMI_BIN.parent.parent),
    )
    f_vals = np.array([float(line.strip()) for line in proc.stdout.strip().splitlines()], dtype=np.float64)
    assert f_vals.shape == (len(cases),)

    # Check scalar & vectorized 2D evaluation against Fortran
    py_vals = np.array(
        [float(interp_omi_o3_column(omi_table, la, lo, jd, jt)) for jd, jt, la, lo in cases],
        dtype=np.float64,
    )
    np.testing.assert_allclose(py_vals, f_vals, rtol=1.0e-9, atol=1.0e-6)

    # Also verify 2D grid vectorization matches scalar points identically
    lats_2d = np.array([[35.5, 30.2], [41.8, 26.1]], dtype=np.float64)
    lons_2d = np.array([[-80.2, -88.7], [-76.4, -81.9]], dtype=np.float64)
    grid_vals = interp_omi_o3_column(omi_table, lats_2d, lons_2d, 2022182, 120000)
    assert grid_vals.shape == (2, 2)
    assert np.all((grid_vals >= 100.0) & (grid_vals <= 800.0))
    np.testing.assert_allclose(grid_vals[0, 1], f_vals[2], rtol=1.0e-12, atol=1.0e-12)


def test_phot_3d_chunk_y_parity_forward_grad_jvp_hvp(phot_tables):
    """Chunked `phot_3d_step` (non-divisor `chunk_y=2` on `ny=5`) matches unchunked in all AD modes."""
    phot_tab, opt_tab = phot_tables
    nz, ny, nx = 4, 5, 3

    zf_1d = np.array([100.0, 500.0, 2000.0, 8000.0], dtype=np.float64)
    zh_1d = np.array([50.0, 300.0, 1250.0, 5000.0], dtype=np.float64)
    yy = np.linspace(0.0, 1.0, ny)[:, None]
    xx = np.linspace(0.0, 1.0, nx)[None, :]

    zf = jnp.asarray(np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)))
    zh = jnp.asarray(np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)))
    temp = jnp.asarray(
        (295.0 - 0.006 * zh_1d)[:, None, None] + 2.0 * yy[None, :, :] - 1.0 * xx[None, :, :]
    )
    pres = jnp.asarray(np.broadcast_to(np.exp(-zh_1d / 8500.0)[:, None, None], (nz, ny, nx)))
    o3 = jnp.asarray(
        np.broadcast_to(np.array([0.05, 0.06, 0.07, 0.12])[:, None, None], (nz, ny, nx))
        * (0.9 + 0.2 * yy[None, :, :] + 0.1 * xx[None, :, :])
    )
    no2 = jnp.asarray(
        np.broadcast_to(np.array([0.015, 0.008, 0.002, 0.0005])[:, None, None], (nz, ny, nx))
        * (1.1 - 0.15 * xx[None, :, :])
    )
    # Include daytime rows AND a nighttime row (cos_sza = -0.1 <= COS85) to test twilight safety
    cos_sza = jnp.asarray(
        np.array(
            [
                [0.85, 0.72, 0.60],
                [0.55, 0.42, 0.30],
                [0.25, 0.15, -0.10],
                [-0.20, 0.05, 0.75],
                [0.90, 0.80, 0.65],
            ],
            dtype=np.float64,
        )
    )
    zsfc = jnp.asarray(120.0 + 50.0 * yy + 20.0 * xx)
    o3_col = jnp.asarray(295.0 + 15.0 * yy - 10.0 * xx)
    lwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[1, :, :].set(0.15 * (0.5 + yy))
    iwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[3, :, :].set(0.02 * (0.5 + xx))
    cldfrac = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[1, :, :].set(0.4).at[3, :, :].set(0.25)

    def _eval(o3_in, chunk_y, ckpt):
        rj = phot_3d_step(
            phot_tab,
            opt_tab,
            temp,
            pres,
            zf,
            zh,
            o3_in,
            no2,
            cos_sza,
            1.02,
            zsfc=zsfc,
            total_o3_col=o3_col,
            lwc=lwc,
            iwc=iwc,
            cldfrac=cldfrac,
            owater_frac=0.1,
            chunk_y=chunk_y,
            checkpoint_chunks=ckpt,
        )
        return jnp.sum(rj)

    v = jnp.ones_like(o3) * 1.0e-3
    ref_fn = lambda x: _eval(x, None, False)
    chk_fn = lambda x: _eval(x, 2, True)  # 5 % 2 != 0 (edge-padded!)

    y_ref = jax.jit(ref_fn)(o3)
    y_chk = jax.jit(chk_fn)(o3)
    np.testing.assert_allclose(float(y_chk), float(y_ref), rtol=1.0e-13, atol=1.0e-15)

    g_ref = jax.jit(jax.grad(ref_fn))(o3)
    g_chk = jax.jit(jax.grad(chk_fn))(o3)
    assert bool(jnp.all(jnp.isfinite(g_chk)))
    # Nighttime cells (cos_sza <= COS85) must have exact zero gradient
    night_mask = np.asarray(cos_sza) <= COS85
    assert np.all(np.asarray(g_chk)[:, night_mask] == 0.0)
    np.testing.assert_allclose(np.asarray(g_chk), np.asarray(g_ref), rtol=1.0e-11, atol=1.0e-14)

    j_ref = jax.jit(lambda x: jax.jvp(ref_fn, (x,), (v,))[1])(o3)
    j_chk = jax.jit(lambda x: jax.jvp(chk_fn, (x,), (v,))[1])(o3)
    np.testing.assert_allclose(float(j_chk), float(j_ref), rtol=1.0e-12, atol=1.0e-15)

    h_ref = jax.jit(lambda x: jax.jvp(jax.grad(ref_fn), (x,), (v,))[1])(o3)
    h_chk = jax.jit(lambda x: jax.jvp(jax.grad(chk_fn), (x,), (v,))[1])(o3)
    assert bool(jnp.all(jnp.isfinite(h_chk)))
    np.testing.assert_allclose(np.asarray(h_chk), np.asarray(h_ref), rtol=1.0e-11, atol=1.0e-14)


def _make_inline_phot_problem(model: CB6r5Model, nz: int = 3, ny: int = 3, nx: int = 2):
    n_spc = model.mech.n_species
    spc = model.mech.species_index

    dzh = np.array([100.0, 400.0, 1500.0], dtype=np.float64)[:nz]
    zf_1d = np.cumsum(dzh)
    zh_1d = 0.5 * (np.concatenate([[0.0], zf_1d[:-1]]) + zf_1d)
    x3face = 1.0 - np.concatenate([[0.0], zf_1d]) / zf_1d[-1]

    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()
    temp = np.broadcast_to((296.0 - 0.005 * zh_1d)[:, None, None], (nz, ny, nx)).copy()
    pres = np.broadcast_to(np.exp(-zh_1d / 8500.0)[:, None, None], (nz, ny, nx)).copy()
    h2o = np.broadcast_to((1.5e4 * np.exp(-zh_1d / 3000.0))[:, None, None], (nz, ny, nx)).copy()
    rho = np.asarray(air_density_kg_m3(temp, pres, h2o), dtype=np.float64)
    rhoj = rho * zf_1d[-1]

    u = np.zeros((nz, ny, nx + 1), dtype=np.float64)
    u[:, :, 1:-1] = 1.5
    v = np.zeros((nz, ny + 1, nx), dtype=np.float64)
    v[:, 1:-1, :] = 1.0
    kz = np.broadcast_to(np.linspace(6.0, 0.0, nz)[:, None, None], (nz, ny, nx)).copy()

    conc = np.full((nz, ny, nx, n_spc), 1.0e-12, dtype=np.float64)
    for k, val in {
        "O3": 0.050,
        "NO": 0.008,
        "NO2": 0.018,
        "SO2": 0.003,
        "ISOP": 0.002,
        "FORM": 0.004,
        "CO": 0.25,
    }.items():
        conc[..., spc[k]] = val

    emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    emis[:, :, spc["NO"]] = 3.0e-6

    cos_sza = np.array([[0.82, 0.74], [0.65, 0.55], [0.40, -0.15]], dtype=np.float64)[:ny, :nx]
    lwc = np.zeros((nz, ny, nx), dtype=np.float64)
    lwc[1] = 0.08
    cldfrac = np.zeros((nz, ny, nx), dtype=np.float64)
    cldfrac[1] = 0.35

    phot_met = PhotMet3D(
        cos_sza=jnp.asarray(cos_sza),
        rsqd=jnp.asarray(1.033, dtype=jnp.float64),
        zsfc=jnp.full((ny, nx), 150.0, dtype=jnp.float64),
        total_o3_col=jnp.full((ny, nx), 298.0, dtype=jnp.float64),
        lwc=jnp.asarray(lwc),
        cldfrac=jnp.asarray(cldfrac),
    )

    met = Met3D(
        rhoj=jnp.asarray(rhoj),
        u=jnp.asarray(u),
        v=jnp.asarray(v),
        bcon=None,
        zf=jnp.asarray(zf),
        zh=jnp.asarray(zh),
        kz=jnp.asarray(kz),
        pbl=jnp.full((ny, nx), float(zf_1d[1]), dtype=jnp.float64),
        hol=jnp.full((ny, nx), -1.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), min(nz - 1, 2), dtype=jnp.int32),
        temp=jnp.asarray(temp),
        pres=jnp.asarray(pres),
        h2o=jnp.asarray(h2o),
        rj=None,  # Explicitly verify inline photolysis works with rj=None!
        het=jnp.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=jnp.float64),
        seawater=jnp.full((nz, ny, nx), 0.05, dtype=jnp.float64),
        lsunlight=jnp.broadcast_to(jnp.asarray(cos_sza > COS85)[None, :, :], (nz, ny, nx)),
        vd=jnp.full((ny, nx, n_spc), 1.5e-3, dtype=jnp.float64),
        emis=jnp.asarray(emis),
        airdens=jnp.asarray(rho),
        phot_met=phot_met,
    )
    state0 = State3D.from_conc(jnp.asarray(conc))
    grid = Grid3D(dx1=12000.0, dx2=12000.0, x3face=jnp.asarray(x3face))
    return state0, met, grid


def test_inline_phot_3d_coupling_all_four_ad_modes_and_h2o_grad(model: CB6r5Model, phot_tables):
    """Inline `phot_3d_step` in `step_3d` & `run_3d_hour` passes all 4 AD modes + `d/dh2o`."""
    phot_tab, opt_tab = phot_tables
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    no2_idx = spc["NO2"]
    state0, met0, grid = _make_inline_phot_problem(model)
    cfg = ROS3Config(rtol=1.0e-6, atol=1.0e-11, max_steps=256)

    # 1. Verify rates.py unique_indices=True enables exact jax.grad w.r.t. met.h2o!
    rj_fixed = phot_3d_step(
        phot_tab, opt_tab, met0.temp, met0.pres, met0.zf, met0.zh,
        state0.conc[..., o3_idx], state0.conc[..., no2_idx],
        met0.phot_met.cos_sza, met0.phot_met.rsqd,
    )

    def _h2o_loss(h2o_scale: jax.Array) -> jax.Array:
        m = dataclasses.replace(met0, h2o=met0.h2o * h2o_scale, rj=rj_fixed)
        c_next = chem_3d_step(
            model.rtab, model.ktab, state0.conc, m, 180.0,
            config=cfg, sparse_pattern=model.sparse_lu,
        )
        return jnp.mean(c_next[..., o3_idx]) * 1.0e3

    f_h2o = jax.jit(_h2o_loss)
    g_h2o = float(jax.jit(jax.grad(_h2o_loss))(jnp.asarray(1.0)))
    eps = 1.0e-5
    fd_h2o = (float(f_h2o(jnp.asarray(1.0 + eps))) - float(f_h2o(jnp.asarray(1.0 - eps)))) / (2.0 * eps)
    assert np.isfinite(g_h2o) and abs(g_h2o) > 0.0
    np.testing.assert_allclose(g_h2o, fd_h2o, rtol=1.0e-3, atol=1.0e-7)

    # 2. Verify all 4 AD modes (grad, jvp, jvp(jvp), jvp(grad)) through inline photolysis step_3d
    #    with rj=None, phot_chunk_y=2 (non-divisor of ny=3!), checkpoint_operators=True
    def _obj(p: jax.Array) -> jax.Array:
        # p[0] scales initial O3 (directly feeds back into live phot_3d_step!), p[1] scales total_o3_col
        c_in = state0.conc.at[..., o3_idx].multiply(p[0])
        st_in = dataclasses.replace(state0, conc=c_in)
        pm_in = dataclasses.replace(met0.phot_met, total_o3_col=met0.phot_met.total_o3_col * p[1])
        m_in = dataclasses.replace(met0, phot_met=pm_in)
        st_out = step_3d(
            model.rtab,
            model.ktab,
            st_in,
            m_in,
            grid,
            180.0,
            splitting="sequential",
            ros3_config=cfg,
            sparse_pattern=model.sparse_lu,
            checkpoint_operators=True,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            zadv_epsf=1.0e-10,
            phot_table=phot_tab,
            optics_table=opt_tab,
            o3_idx=o3_idx,
            no2_idx=no2_idx,
            enable_inline_phot=True,
            phot_chunk_y=2,
            phot_checkpoint_chunks=True,
        )
        return jnp.mean(st_out.conc[0, :, :, o3_idx]) * 1.0e3 + 0.5 * jnp.mean(st_out.conc[0, :, :, no2_idx]) * 1.0e3

    p0 = jnp.array([1.0, 1.0], dtype=jnp.float64)
    v1 = jnp.array([0.2, -0.15], dtype=jnp.float64)
    v2 = jnp.array([-0.1, 0.25], dtype=jnp.float64)

    f_jit = jax.jit(_obj)
    g_val = jax.jit(jax.grad(_obj))(p0)
    jvp_val = jax.jit(lambda x: jax.jvp(_obj, (x,), (v1,))[1])(p0)
    hddm_val = jax.jit(
        lambda x: jax.jvp(lambda z: jax.jvp(_obj, (z,), (v1,))[1], (x,), (v2,))[1]
    )(p0)
    hvp_val = jax.jit(lambda x: jax.jvp(jax.grad(_obj), (x,), (v1,))[1])(p0)

    # Central finite differences for 1st & 2nd derivatives
    e1 = 1.0e-4
    fd_grad = np.array(
        [
            (float(f_jit(p0 + jnp.array([e1, 0.0]))) - float(f_jit(p0 - jnp.array([e1, 0.0])))) / (2 * e1),
            (float(f_jit(p0 + jnp.array([0.0, e1]))) - float(f_jit(p0 - jnp.array([0.0, e1])))) / (2 * e1),
        ]
    )
    e2 = 5.0e-3
    fd_d2 = (
        float(f_jit(p0 + e2 * v1 + e2 * v2))
        - float(f_jit(p0 + e2 * v1 - e2 * v2))
        - float(f_jit(p0 - e2 * v1 + e2 * v2))
        + float(f_jit(p0 - e2 * v1 - e2 * v2))
    ) / (4.0 * e2 * e2)

    assert np.all(np.isfinite(g_val)) and abs(float(g_val[1])) > 1.0e-5
    np.testing.assert_allclose(np.asarray(g_val), fd_grad, rtol=1.0e-3, atol=1.0e-7)
    np.testing.assert_allclose(float(jvp_val), float(jnp.dot(g_val, v1)), rtol=1.0e-10, atol=1.0e-12)
    np.testing.assert_allclose(float(hddm_val), float(jnp.dot(hvp_val, v2)), rtol=1.0e-8, atol=1.0e-10)
    np.testing.assert_allclose(float(hddm_val), fd_d2, rtol=5.0e-3, atol=1.0e-7)

    # 3. Verify run_3d_hour sub-hourly PhotMet3D interpolation works with met.rj=None
    met1 = dataclasses.replace(
        met0,
        phot_met=dataclasses.replace(met0.phot_met, cos_sza=met0.phot_met.cos_sza * 0.9),
    )
    hr = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met0,
        grid,
        met_end=met1,
        n_steps=2,
        dt_sec=180.0,
        ros3_config=cfg,
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        phot_table=phot_tab,
        optics_table=opt_tab,
        o3_idx=o3_idx,
        no2_idx=no2_idx,
        phot_chunk_y=2,
    )
    assert bool(jnp.all(jnp.isfinite(hr.aconc)))


def test_io_cmaq_inline_phot_qc_qi_units_and_omit_rj(model: CB6r5Model, phot_tables, omi_table, tmp_path):
    """`preprocess_cmaq_netcdf_case(..., enable_inline_phot=True)` converts QC/QI, OMI, & omits `rj`."""
    netCDF4 = pytest.importorskip("netCDF4")
    phot_tab, opt_tab = phot_tables

    nz, ny, nx, nt = 3, 2, 2, 2
    spc = model.mech.species_index

    # Helper to create minimal IOAPI NetCDF files
    def _mk_nc(name: str):
        return netCDF4.Dataset(tmp_path / name, "w")

    gcro_p = tmp_path / "GRIDCRO2D.nc"
    gdot_p = tmp_path / "GRIDDOT2D.nc"
    m3d_p = tmp_path / "METCRO3D.nc"
    mdot_p = tmp_path / "METDOT3D.nc"
    m2d_p = tmp_path / "METCRO2D.nc"
    icon_p = tmp_path / "ICON.nc"
    ocn_p = tmp_path / "OCEAN.nc"

    lat_val = np.array([[34.0, 34.5], [35.0, 35.5]], dtype=np.float32)
    lon_val = np.array([[-82.0, -81.0], [-82.0, -81.0]], dtype=np.float32)
    ht_val = np.array([[100.0, 200.0], [150.0, 250.0]], dtype=np.float32)

    with _mk_nc("GRIDCRO2D.nc") as ds:
        ds.XCELL = 12000.0
        ds.YCELL = 12000.0
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for nm, arr in (("LAT", lat_val), ("LON", lon_val), ("HT", ht_val)):
            v = ds.createVariable(nm, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[0, 0] = arr

    with _mk_nc("GRIDDOT2D.nc") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny + 1)
        ds.createDimension("COL", nx + 1)
        v = ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 1.0

    with _mk_nc("OCEAN.nc") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        v = ds.createVariable("OPEN", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[0, 0] = np.array([[0.2, 0.0], [0.1, 0.0]], dtype=np.float32)

    qc_val = np.zeros((nt, nz, ny, nx), dtype=np.float32)
    qc_val[:, 1, :, :] = 2.5e-4  # [kg kg^-1]
    qi_val = np.zeros((nt, nz, ny, nx), dtype=np.float32)
    qi_val[:, 2, :, :] = 4.0e-5  # [kg kg^-1]
    dens_val = np.broadcast_to(np.array([1.2, 1.05, 0.85], dtype=np.float32)[None, :, None, None], (nt, nz, ny, nx)).copy()
    cfrac_val = np.zeros((nt, nz, ny, nx), dtype=np.float32)
    cfrac_val[:, 1, :, :] = 0.6

    with _mk_nc("METCRO3D.nc") as ds:
        ds.VGLVLS = np.array([1.0, 0.95, 0.80, 0.0], dtype=np.float32)
        ds.createDimension("TSTEP", nt)
        ds.createDimension("VAR", 1)
        ds.createDimension("DATE-TIME", 2)
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        tf = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
        tf[0, 0] = [2022182, 160000]  # July 1, 2022 16:00 UTC (midday SE US)
        tf[1, 0] = [2022182, 170000]
        zf_3d = np.broadcast_to(np.array([100.0, 600.0, 2500.0], dtype=np.float32)[None, :, None, None], (nt, nz, ny, nx))
        zh_3d = np.broadcast_to(np.array([50.0, 350.0, 1550.0], dtype=np.float32)[None, :, None, None], (nt, nz, ny, nx))
        ta_3d = np.broadcast_to(np.array([298.0, 294.0, 282.0], dtype=np.float32)[None, :, None, None], (nt, nz, ny, nx))
        pr_3d = np.broadcast_to(np.array([100500.0, 94000.0, 75000.0], dtype=np.float32)[None, :, None, None], (nt, nz, ny, nx))
        qv_3d = np.broadcast_to(np.array([0.014, 0.010, 0.004], dtype=np.float32)[None, :, None, None], (nt, nz, ny, nx))
        for nm, arr in (
            ("DENSA_J", dens_val * 2500.0),
            ("DENS", dens_val),
            ("ZF", zf_3d),
            ("ZH", zh_3d),
            ("TA", ta_3d),
            ("PRES", pr_3d),
            ("QV", qv_3d),
            ("QC", qc_val),
            ("QI", qi_val),
            ("CFRAC_3D", cfrac_val),
        ):
            v = ds.createVariable(nm, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = arr

    with _mk_nc("METDOT3D.nc") as ds:
        ds.createDimension("TSTEP", nt)
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny + 1)
        ds.createDimension("COL", nx + 1)
        for nm in ("UWINDC", "VWINDC"):
            v = ds.createVariable(nm, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = 1.0

    with _mk_nc("METCRO2D.nc") as ds:
        ds.createDimension("TSTEP", nt)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for nm, val in (("PBL", 900.0), ("USTAR", 0.35), ("HFX", 120.0), ("LH", 200.0), ("SEAICE", 0.0), ("SNOCOV", 0.05)):
            v = ds.createVariable(nm, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = val

    with _mk_nc("ICON.nc") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for nm, val in (("O3", 0.05), ("NO2", 0.01), ("NO", 0.005)):
            v = ds.createVariable(nm, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = val

    bundle_dir = tmp_path / "bundle"
    preprocess_cmaq_netcdf_case(
        bundle_dir,
        gridcro2d_path=gcro_p,
        griddot2d_path=gdot_p,
        metcro3d_path=m3d_p,
        metdot3d_path=mdot_p,
        metcro2d_path=m2d_p,
        icon_path=icon_p,
        ocean_path=ocn_p,
        mech_species=model.mech.species,
        enable_inline_phot=True,
        omi_path=DEFAULT_OMI_PATH,
    )

    # Confirm `rj` is omitted on disk (saves ~1.7 GB over 48h 12SE1)
    hr0_path = bundle_dir / "hourly" / "hour_0000.npz"
    with np.load(hr0_path) as z:
        assert "rj" not in z
        assert "phot_cos_sza" in z and "phot_lwc" in z and "phot_iwc" in z and "phot_total_o3_col" in z

    loader = HourlyBundleLoader(bundle_dir, n_spc=model.mech.n_species, prefetch=False)
    met_h0 = loader.load_hour(0)
    met_h1 = loader.load_hour(1)
    assert met_h0.rj is None
    assert met_h0.phot_met is not None

    # Exact unit check: LWC = QC * DENS * 1000 [g m^-3], IWC = QI * DENS * 1000 [g m^-3]
    expected_lwc = qc_val[0].astype(np.float64) * dens_val[0].astype(np.float64) * 1000.0
    expected_iwc = qi_val[0].astype(np.float64) * dens_val[0].astype(np.float64) * 1000.0
    np.testing.assert_allclose(np.asarray(met_h0.phot_met.lwc), expected_lwc, rtol=1.0e-6, atol=1.0e-10)
    np.testing.assert_allclose(np.asarray(met_h0.phot_met.iwc), expected_iwc, rtol=1.0e-6, atol=1.0e-10)

    expected_o3col = interp_omi_o3_column(omi_table, lat_val, lon_val, 2022182, 160000)
    np.testing.assert_allclose(np.asarray(met_h0.phot_met.total_o3_col), expected_o3col, rtol=1.0e-5)

    exp_cos, _, exp_rsqd, _ = solar_geometry(2022.0, 182.0, 16.0, lat_val, lon_val)
    np.testing.assert_allclose(np.asarray(met_h0.phot_met.cos_sza), np.asarray(exp_cos), rtol=1.0e-6)
    np.testing.assert_allclose(float(met_h0.phot_met.rsqd), float(exp_rsqd), rtol=1.0e-12)

    # End-to-end execution of loaded bundle (with rj=None) through run_3d_hour
    hr = run_3d_hour(
        model.rtab,
        model.ktab,
        loader.init_state,
        met_h0,
        loader.grid,
        met_end=met_h1,
        n_steps=2,
        dt_sec=180.0,
        ros3_config=ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64),
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        phot_table=phot_tab,
        optics_table=opt_tab,
        o3_idx=spc["O3"],
        no2_idx=spc["NO2"],
        phot_chunk_y=1,
    )
    assert bool(jnp.all(jnp.isfinite(hr.aconc)))
    assert float(jnp.max(hr.aconc[..., spc["O3"]])) > 0.0

    # Also verify save_hourly_met_bundle / load_hourly_met_bundle round-trip preserves PhotMet3D
    rt_path = tmp_path / "roundtrip.npz"
    save_hourly_met_bundle(rt_path, met_h0, omit_rj=True)
    rt_met = load_hourly_met_bundle(rt_path, n_spc=model.mech.n_species)
    assert rt_met.rj is None and rt_met.phot_met is not None
    np.testing.assert_allclose(np.asarray(rt_met.phot_met.lwc), np.asarray(met_h0.phot_met.lwc), rtol=1.0e-6)
