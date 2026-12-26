"""Tests for per-sync-step vertical eddy diffusivity (``kz_per_step``).

Verifies CMAQ ``GET_MET`` -> ``EDDYX`` timing in ``driver_3d.py`` and
``io_cmaq.py``:
- ``kz_per_step=False`` bit-identity vs. the legacy hourly-interpolated path
  (synthetic case and a 12SE1 5-minute step when the v3 bundle is available).
- Exact-hour parity with stored bundle ``Kz`` (HFX/LH and recovered-flux paths).
- Midpoint parity against direct ``compute_vdiff_met_from_mcip`` for stable,
  unstable (with updated ``HOL`` -> ``CONVCT``), and cloudy columns.
- Agreement between the exact ``HFX``/``LH`` path and recovered-``HOL`` flux path.
- Column mass conservation in ``VDIFF`` with per-step ``Kz``.
- Differentiability under calm wind, zero heat flux, and very shallow PBL, plus
  2-step hour emission gradients vs. centered finite differences.
- ``float64`` ``Kz`` calculation under ``precision="mixed"`` cast to ``float32``.
- Single ``Kz`` evaluation per sync step (including ``splitting="strang"``).
- YAML/resolution semantics (``auto`` note fallback, ``true`` error on missing
  inputs, ``false`` silent), bundle round-trip, and forward-checkpoint mismatch
  refusal (including legacy checkpoints without the ``kz_per_step`` key).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.cldproc import CloudMet3D
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    State3D,
    _apply_online_kz,
    _interp_met_3d,
    _recovered_heat_flux,
    _validate_checkpoint_meta,
    resolve_kz_per_step_mode,
    run_3d_hour,
    run_hourly_adjoint,
    step_3d,
    vdiff_3d_step,
)
from cmaq_jax.eddyx import MWAIR, MWWAT, compute_vdiff_met_from_mcip
from cmaq_jax.io_cmaq import (
    HourlyBundleLoader,
    convert_mcip_units,
    load_hourly_met_bundle,
    save_hourly_met_bundle,
)
from cmaq_jax.solvers.ros3 import ROS3Config

jax.config.update("jax_enable_x64", True)

_V3_BUNDLE_DIR = Path.home() / (
    "Library/CloudStorage/GoogleDrive-jiachen.liu.app@gmail.com/"
    "My Drive/cmaq_jax/bundle_12se1_48h_v3"
)


@pytest.fixture(scope="module")
def model():
    return CB6r5Model.from_def()


def _make_grid(nz: int = 8, ny: int = 2, nx: int = 3) -> Grid3D:
    x3face = jnp.linspace(1.0, 0.0, nz + 1, dtype=jnp.float64)
    purb = jnp.linspace(0.0, 80.0, ny * nx, dtype=jnp.float64).reshape(ny, nx)
    return Grid3D(
        dx1=jnp.asarray(12000.0, dtype=jnp.float64),
        dx2=jnp.asarray(12000.0, dtype=jnp.float64),
        x3face=x3face,
        purb=purb,
    )


def _make_mcip_met(
    n_spc: int,
    grid: Grid3D,
    *,
    nz: int = 8,
    ny: int = 2,
    nx: int = 3,
    u_base: float = 4.0,
    v_base: float = -2.0,
    pbl_vals: np.ndarray | None = None,
    ustar_vals: np.ndarray | None = None,
    hfx_vals: np.ndarray | None = None,
    lh_vals: np.ndarray | None = None,
    ta_sfc: np.ndarray | None = None,
    lapse_k_per_layer: np.ndarray | None = None,
    qc_vals: np.ndarray | None = None,
    include_hfx_lh: bool = True,
    include_ustar: bool = True,
    emis_no: float = 1.0e-5,
) -> Met3D:
    zf_1d = np.array([35.0, 85.0, 160.0, 270.0, 430.0, 660.0, 980.0, 1450.0][:nz], dtype=np.float64)
    zh_1d = np.concatenate([[0.5 * zf_1d[0]], 0.5 * (zf_1d[:-1] + zf_1d[1:])])
    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()

    # Vertically sheared C-staggered winds
    z_shear = np.linspace(1.0, 2.5, nz, dtype=np.float64)
    u = np.broadcast_to((u_base * z_shear)[:, None, None], (nz, ny, nx + 1)).copy()
    v = np.broadcast_to((v_base * z_shear)[:, None, None], (nz, ny + 1, nx)).copy()

    if ta_sfc is None:
        ta_sfc = np.full((ny, nx), 296.0, dtype=np.float64)
    if lapse_k_per_layer is None:
        lapse_k_per_layer = np.full((ny, nx), -0.6, dtype=np.float64)
    ta = ta_sfc[None, :, :] + np.arange(nz, dtype=np.float64)[:, None, None] * lapse_k_per_layer[None, :, :]
    pres_pa = 101325.0 * np.exp(-zh / 8500.0)
    qv = np.full((nz, ny, nx), 0.011, dtype=np.float64)
    dens = pres_pa / (287.07385 * ta * (1.0 + 0.608 * qv))
    rhoj = dens * 10000.0

    pbl = np.full((ny, nx), 550.0, dtype=np.float64) if pbl_vals is None else np.asarray(pbl_vals, dtype=np.float64)
    ustar = np.full((ny, nx), 0.30, dtype=np.float64) if ustar_vals is None else np.asarray(ustar_vals, dtype=np.float64)
    hfx = np.full((ny, nx), 80.0, dtype=np.float64) if hfx_vals is None else np.asarray(hfx_vals, dtype=np.float64)
    lh = np.full((ny, nx), 120.0, dtype=np.float64) if lh_vals is None else np.asarray(lh_vals, dtype=np.float64)
    qc = np.zeros((nz, ny, nx), dtype=np.float64) if qc_vals is None else np.asarray(qc_vals, dtype=np.float64)

    eddy = compute_vdiff_met_from_mcip(
        u=u,
        v=v,
        zf=zf,
        zh=zh,
        ta=ta,
        pres_pa=pres_pa,
        qv=qv,
        dens=dens,
        pbl=pbl,
        ustar=ustar,
        hfx=hfx,
        lh=lh,
        qc=qc,
        purb=grid.purb,
        cstaguv=True,
    )
    pres_atm, h2o_ppmv = convert_mcip_units(pres_pa, qv)
    emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    emis[..., 0] = emis_no
    vd = np.full((ny, nx, n_spc), 0.002, dtype=np.float64)

    return Met3D(
        rhoj=jnp.asarray(rhoj, dtype=jnp.float64),
        u=jnp.asarray(u, dtype=jnp.float64),
        v=jnp.asarray(v, dtype=jnp.float64),
        bcon=None,
        zf=jnp.asarray(zf, dtype=jnp.float64),
        zh=jnp.asarray(zh, dtype=jnp.float64),
        kz=eddy.kz,
        pbl=eddy.pbl,
        hol=eddy.hol,
        convct=eddy.convct,
        lcbl=eddy.lcbl,
        temp=jnp.asarray(ta, dtype=jnp.float64),
        pres=jnp.asarray(pres_atm, dtype=jnp.float64),
        h2o=jnp.asarray(h2o_ppmv, dtype=jnp.float64),
        rj=jnp.zeros((nz, ny, nx, 1), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, 1), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.zeros((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.asarray(vd, dtype=jnp.float64),
        emis=jnp.asarray(emis, dtype=jnp.float64),
        airdens=jnp.asarray(dens, dtype=jnp.float64),
        ustar=jnp.asarray(ustar, dtype=jnp.float64) if include_ustar else None,
        hfx=jnp.asarray(hfx, dtype=jnp.float64) if include_hfx_lh else None,
        lh=jnp.asarray(lh, dtype=jnp.float64) if include_hfx_lh else None,
        qc=jnp.asarray(qc, dtype=jnp.float64),
    )


def _make_state(model: CB6r5Model, nz: int = 8, ny: int = 2, nx: int = 3) -> State3D:
    conc = np.zeros((nz, ny, nx, model.mech.n_species), dtype=np.float64)
    spc = model.mech.species_index
    conc[..., spc["O3"]] = 0.045
    conc[..., spc["NO2"]] = 0.008
    conc[..., spc["NO"]] = 0.002
    conc[..., spc["CO"]] = 0.15
    if "CH4" in spc:
        conc[..., spc["CH4"]] = 1.85
    # Mild spatial variation avoids flat plateaus in PPM horizontal advection
    yy, xx = np.meshgrid(np.linspace(0.95, 1.05, ny), np.linspace(0.95, 1.05, nx), indexing="ij")
    conc *= (yy * xx)[None, :, :, None]
    return State3D.from_conc(jnp.asarray(conc, dtype=jnp.float64))


def test_kz_per_step_false_bit_identical_small_case(model):
    """kz_per_step=False matches the legacy hourly-interpolated step_3d path bit-for-bit."""
    grid = _make_grid()
    n_spc = model.mech.n_species
    n_photab = model.rtab.n_photab
    n_het = model.rtab.n_hetero

    met_a = _make_mcip_met(
        n_spc,
        grid,
        hfx_vals=np.full((2, 3), -40.0),
        lh_vals=np.full((2, 3), 5.0),
        ustar_vals=np.full((2, 3), 0.12),
        pbl_vals=np.full((2, 3), 120.0),
    )
    met_b = _make_mcip_met(
        n_spc,
        grid,
        hfx_vals=np.full((2, 3), 180.0),
        lh_vals=np.full((2, 3), 150.0),
        ustar_vals=np.full((2, 3), 0.45),
        pbl_vals=np.full((2, 3), 850.0),
    )
    met_a = dataclasses.replace(
        met_a,
        rj=jnp.zeros((8, 2, 3, n_photab), dtype=jnp.float64),
        het=jnp.zeros((8, 2, 3, n_het), dtype=jnp.float64),
    )
    met_b = dataclasses.replace(
        met_b,
        rj=jnp.zeros((8, 2, 3, n_photab), dtype=jnp.float64),
        het=jnp.zeros((8, 2, 3, n_het), dtype=jnp.float64),
    )
    state0 = _make_state(model)

    out_false = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met_a,
        grid,
        met_end=met_b,
        n_steps=2,
        dt_sec=300.0,
        sparse_pattern=model.sparse_lu,
        cmaq_transport_density_timing=False,
        kz_per_step=False,
    )
    # Strip Kz-only fields completely (simulating main before this branch) and compare bit-for-bit
    met_a_legacy = dataclasses.replace(met_a, ustar=None, hfx=None, lh=None, qc=None)
    met_b_legacy = dataclasses.replace(met_b, ustar=None, hfx=None, lh=None, qc=None)
    out_legacy = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met_a_legacy,
        grid,
        met_end=met_b_legacy,
        n_steps=2,
        dt_sec=300.0,
        sparse_pattern=model.sparse_lu,
        cmaq_transport_density_timing=False,
        kz_per_step=False,
    )
    np.testing.assert_array_equal(np.asarray(out_false.state_end.conc), np.asarray(out_legacy.state_end.conc))
    np.testing.assert_array_equal(np.asarray(out_false.aconc), np.asarray(out_legacy.aconc))
    np.testing.assert_array_equal(np.asarray(out_false.ddep_hour), np.asarray(out_legacy.ddep_hour))

    # And kz_per_step=True genuinely differs from kz_per_step=False during stable->unstable transition
    out_true = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met_a,
        grid,
        met_end=met_b,
        n_steps=2,
        dt_sec=300.0,
        sparse_pattern=model.sparse_lu,
        cmaq_transport_density_timing=False,
        kz_per_step=True,
    )
    assert float(jnp.max(jnp.abs(out_true.state_end.conc - out_false.state_end.conc))) > 0.0


def test_exact_hour_matches_bundle_kz_both_paths(model):
    """At an exact hour (w=0), per-step Kz matches the stored hourly Kz for HFX/LH and recovered-flux."""
    grid = _make_grid()
    n_spc = model.mech.n_species
    # Mix stable, unstable, and cloudy columns in the same 2x3 grid
    hfx = np.array([[-35.0, 0.0, 220.0], [-10.0, 90.0, 150.0]])
    lh = np.array([[5.0, 0.0, 240.0], [15.0, 100.0, 180.0]])
    pbl = np.array([[110.0, 250.0, 920.0], [180.0, 520.0, 740.0]])
    ustar = np.array([[0.12, 0.20, 0.48], [0.18, 0.35, 0.40]])
    lapse = np.array([[+0.4, -0.5, -1.8], [+0.1, -1.5, -1.4]])
    qc = np.zeros((8, 2, 3), dtype=np.float64)
    qc[2:5, 1, 2] = 2.0e-4  # cloudy column

    met_hfx = _make_mcip_met(
        n_spc,
        grid,
        pbl_vals=pbl,
        ustar_vals=ustar,
        hfx_vals=hfx,
        lh_vals=lh,
        lapse_k_per_layer=lapse,
        qc_vals=qc,
        include_hfx_lh=True,
    )
    out_hfx = _apply_online_kz(met_hfx, grid)
    np.testing.assert_allclose(np.asarray(out_hfx.kz), np.asarray(met_hfx.kz), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(out_hfx.hol), np.asarray(met_hfx.hol), rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(out_hfx.convct), np.asarray(met_hfx.convct))

    met_rec = dataclasses.replace(met_hfx, hfx=None, lh=None)
    flux0 = _recovered_heat_flux(met_rec)
    out_rec = _apply_online_kz(met_rec, grid, flux_mid=flux0)
    np.testing.assert_allclose(np.asarray(out_rec.kz), np.asarray(met_hfx.kz), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(out_rec.hol), np.asarray(met_hfx.hol), rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(out_rec.convct), np.asarray(met_hfx.convct))


def test_midpoint_matches_direct_compute_vdiff_met_stable_unstable_cloudy(model):
    """At w=0.5, _apply_online_kz matches direct compute_vdiff_met_from_mcip for stable, unstable, cloudy."""
    grid = _make_grid()
    n_spc = model.mech.n_species

    # Col (0,0): stable; Col (0,1): unstable (becomes convective); Col (1,2): cloudy
    hfx_a = np.array([[-50.0, 20.0, -5.0], [-20.0, 120.0, 40.0]])
    hfx_b = np.array([[-15.0, 250.0, 30.0], [-5.0, 260.0, 90.0]])
    lh_a = np.array([[5.0, 30.0, 10.0], [10.0, 140.0, 60.0]])
    lh_b = np.array([[10.0, 220.0, 40.0], [15.0, 260.0, 130.0]])
    pbl_a = np.array([[90.0, 220.0, 200.0], [140.0, 500.0, 350.0]])
    pbl_b = np.array([[150.0, 950.0, 420.0], [210.0, 980.0, 650.0]])
    ustar_a = np.array([[0.10, 0.22, 0.18], [0.15, 0.35, 0.25]])
    ustar_b = np.array([[0.16, 0.48, 0.30], [0.22, 0.50, 0.38]])
    lapse_a = np.array([[+0.5, -1.6, -0.4], [+0.3, -1.8, -0.9]])
    lapse_b = np.array([[+0.2, -2.0, -0.6], [+0.1, -2.2, -1.1]])
    qc_a = np.zeros((8, 2, 3), dtype=np.float64)
    qc_b = np.zeros((8, 2, 3), dtype=np.float64)
    qc_a[2:6, 1, 2] = 0.5e-4
    qc_b[2:6, 1, 2] = 3.5e-4

    met_a = _make_mcip_met(
        n_spc, grid, u_base=2.0, v_base=-1.0, pbl_vals=pbl_a, ustar_vals=ustar_a,
        hfx_vals=hfx_a, lh_vals=lh_a, lapse_k_per_layer=lapse_a, qc_vals=qc_a,
    )
    met_b = _make_mcip_met(
        n_spc, grid, u_base=7.0, v_base=-4.0, pbl_vals=pbl_b, ustar_vals=ustar_b,
        hfx_vals=hfx_b, lh_vals=lh_b, lapse_k_per_layer=lapse_b, qc_vals=qc_b,
    )

    w = jnp.asarray(0.5, dtype=jnp.float64)
    mid_interp = _interp_met_3d(met_a, met_b, w, recompute_pbl_flags=False)
    mid_kz = _apply_online_kz(mid_interp, grid)

    # Direct reference call to compute_vdiff_met_from_mcip with linearly interpolated inputs
    ref = compute_vdiff_met_from_mcip(
        u=0.5 * (met_a.u + met_b.u),
        v=0.5 * (met_a.v + met_b.v),
        zf=0.5 * (met_a.zf + met_b.zf),
        zh=0.5 * (met_a.zh + met_b.zh),
        ta=0.5 * (met_a.temp + met_b.temp),
        pres_pa=0.5 * (met_a.pres + met_b.pres) * 101325.0,
        qv=0.5 * (met_a.h2o + met_b.h2o) * (1.0e-6 * MWWAT / MWAIR),
        dens=0.5 * (met_a.airdens + met_b.airdens),
        pbl=0.5 * (met_a.pbl + met_b.pbl),
        ustar=0.5 * (met_a.ustar + met_b.ustar),
        hfx=0.5 * (met_a.hfx + met_b.hfx),
        lh=0.5 * (met_a.lh + met_b.lh),
        qc=0.5 * (met_a.qc + met_b.qc),
        purb=grid.purb,
        cstaguv=True,
    )

    np.testing.assert_allclose(np.asarray(mid_kz.kz), np.asarray(ref.kz), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(mid_kz.hol), np.asarray(ref.hol), rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(mid_kz.lcbl), np.asarray(ref.lcbl))
    np.testing.assert_array_equal(np.asarray(mid_kz.convct), np.asarray(ref.convct))

    # Verify our test actually exercised stable, unstable/convective, and cloudy regimes
    assert bool(mid_kz.hol[0, 0] > 0.0) and (not bool(mid_kz.convct[0, 0]))
    assert bool(mid_kz.hol[0, 1] < -0.02) and bool(mid_kz.convct[0, 1])
    assert float(mid_kz.qc[3, 1, 2]) > 0.01e-3

    # Verify CONVCT uses the NEW hol, not the linearly interpolated hol:
    # Construct a case where interpolated hol < -0.02 (from huge negative hol_b)
    # while true midpoint HFX/LH is still positive-HOL (stable).
    met_s = _make_mcip_met(
        n_spc, grid, pbl_vals=np.full((2, 3), 600.0), ustar_vals=np.full((2, 3), 0.50),
        hfx_vals=np.full((2, 3), 50.0), lh_vals=np.zeros((2, 3)),
        lapse_k_per_layer=np.full((2, 3), -1.8),
    )
    met_s = dataclasses.replace(met_s, hol=jnp.full((2, 3), 0.5))
    met_e = _make_mcip_met(
        n_spc, grid, pbl_vals=np.full((2, 3), 600.0), ustar_vals=np.full((2, 3), 0.05),
        hfx_vals=np.full((2, 3), 10.0), lh_vals=np.zeros((2, 3)),
        lapse_k_per_layer=np.full((2, 3), -1.8),
    )
    # Give met_s negative heat flux (-40) and met_e small positive (+5) so midpoint flux is negative (stable),
    # while met_e's tiny ustar makes hol_e very negative so linear interp of hol is < -0.02!
    met_s2 = _make_mcip_met(
        n_spc, grid, pbl_vals=np.full((2, 3), 600.0), ustar_vals=np.full((2, 3), 0.50),
        hfx_vals=np.full((2, 3), -40.0), lh_vals=np.zeros((2, 3)),
        lapse_k_per_layer=np.full((2, 3), -1.8),
    )
    met_e2 = _make_mcip_met(
        n_spc, grid, pbl_vals=np.full((2, 3), 600.0), ustar_vals=np.full((2, 3), 0.05),
        hfx_vals=np.full((2, 3), 10.0), lh_vals=np.zeros((2, 3)),
        lapse_k_per_layer=np.full((2, 3), -1.8),
    )
    mid_lin = _interp_met_3d(met_s2, met_e2, jnp.asarray(0.5))
    mid_new = _apply_online_kz(_interp_met_3d(met_s2, met_e2, jnp.asarray(0.5), recompute_pbl_flags=False), grid)
    assert bool(jnp.all(mid_lin.convct)), "Linearly interpolated HOL should spuriously trigger CONVCT"
    assert not bool(jnp.any(mid_new.convct)), "Recomputed midpoint HOL (>0) must keep CONVCT False"


def test_hfx_lh_and_recovered_flux_paths_agree(model):
    """Where both HFX/LH and HOL are available, both paths agree tightly at midpoints."""
    grid = _make_grid()
    n_spc = model.mech.n_species
    hfx_a = np.array([[-40.0, -10.0, 80.0], [-20.0, 50.0, 140.0]])
    hfx_b = np.array([[-15.0, 30.0, 160.0], [-5.0, 110.0, 220.0]])
    lh_a = np.array([[5.0, 15.0, 90.0], [10.0, 60.0, 150.0]])
    lh_b = np.array([[10.0, 35.0, 150.0], [15.0, 120.0, 210.0]])
    pbl_a = np.array([[100.0, 220.0, 520.0], [160.0, 420.0, 680.0]])
    pbl_b = np.array([[160.0, 380.0, 780.0], [240.0, 660.0, 920.0]])
    ustar_a = np.array([[0.12, 0.20, 0.34], [0.16, 0.28, 0.38]])
    ustar_b = np.array([[0.18, 0.30, 0.44], [0.22, 0.38, 0.46]])
    ta_a = np.full((2, 3), 295.0)
    ta_b = np.full((2, 3), 297.0)  # realistic 2 K/hr warming

    met_a = _make_mcip_met(
        n_spc, grid, pbl_vals=pbl_a, ustar_vals=ustar_a, hfx_vals=hfx_a, lh_vals=lh_a, ta_sfc=ta_a
    )
    met_b = _make_mcip_met(
        n_spc, grid, pbl_vals=pbl_b, ustar_vals=ustar_b, hfx_vals=hfx_b, lh_vals=lh_b, ta_sfc=ta_b
    )

    met_a_rec = dataclasses.replace(met_a, hfx=None, lh=None)
    met_b_rec = dataclasses.replace(met_b, hfx=None, lh=None)
    f_a = _recovered_heat_flux(met_a_rec)
    f_b = _recovered_heat_flux(met_b_rec)

    max_rel_diff = 0.0
    for w_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        w = jnp.asarray(w_val, dtype=jnp.float64)
        mid_hfx = _apply_online_kz(_interp_met_3d(met_a, met_b, w, recompute_pbl_flags=False), grid)
        mid_rec = _apply_online_kz(
            _interp_met_3d(met_a_rec, met_b_rec, w, recompute_pbl_flags=False),
            grid,
            flux_mid=(1.0 - w) * f_a + w * f_b,
        )
        rel = np.abs(np.asarray(mid_hfx.kz[:-1]) - np.asarray(mid_rec.kz[:-1])) / np.maximum(
            np.asarray(mid_hfx.kz[:-1]), 1.0e-3
        )
        max_rel_diff = max(max_rel_diff, float(rel.max()))
        np.testing.assert_array_equal(np.asarray(mid_hfx.convct), np.asarray(mid_rec.convct))

    # Small residual (<1e-3) comes only from slight hourly variation of LV(TA1)/CPAIR(QV1) & TSTV clamp
    print(f"\nLargest relative Kz diff (HFX/LH vs recovered flux): {max_rel_diff:.3e}")
    assert max_rel_diff < 1.0e-3, f"Largest relative Kz diff between HFX/LH and recovered flux: {max_rel_diff:.3e}"


def test_vdiff_column_mass_conservation_with_new_kz(model):
    """VDIFF conserves height-integrated column mixing ratio with zero emis/vd using per-step Kz."""
    grid = _make_grid()
    n_spc = model.mech.n_species
    met_a = _make_mcip_met(
        n_spc, grid,
        hfx_vals=np.array([[-30.0, 180.0, 60.0], [200.0, -10.0, 120.0]]),
        lh_vals=np.full((2, 3), 120.0),
        pbl_vals=np.array([[150.0, 820.0, 500.0], [900.0, 200.0, 720.0]]),
        lapse_k_per_layer=np.array([[+0.3, -1.9, -1.2], [-2.0, +0.2, -1.6]]),
        emis_no=0.0,
    )
    met_b = _make_mcip_met(
        n_spc, grid,
        hfx_vals=np.array([[-10.0, 240.0, 110.0], [260.0, 10.0, 190.0]]),
        lh_vals=np.full((2, 3), 150.0),
        pbl_vals=np.array([[200.0, 950.0, 680.0], [980.0, 280.0, 860.0]]),
        lapse_k_per_layer=np.array([[+0.1, -2.1, -1.5], [-2.2, -0.3, -1.8]]),
        emis_no=0.0,
    )
    mid = _apply_online_kz(
        _interp_met_3d(met_a, met_b, jnp.asarray(0.5), recompute_pbl_flags=False), grid
    )
    mid = dataclasses.replace(
        mid,
        vd=jnp.zeros_like(mid.vd),
        emis=jnp.zeros_like(mid.emis),
    )
    # Non-uniform vertical tracer profile
    rng = np.random.default_rng(7)
    conc0 = jnp.asarray(rng.uniform(0.01, 2.0, size=(8, 2, 3, n_spc)), dtype=jnp.float64)
    state0 = State3D.from_conc(conc0)
    state1 = vdiff_3d_step(state0, mid, dt_sec=300.0)

    zf = np.asarray(mid.zf)
    dzh = np.concatenate([zf[:1], zf[1:] - zf[:-1]], axis=0)
    mass0 = np.sum(dzh[..., None] * np.asarray(state0.conc), axis=0)
    mass1 = np.sum(dzh[..., None] * np.asarray(state1.conc), axis=0)
    np.testing.assert_allclose(mass1, mass0, rtol=1e-12, atol=1e-14)


def test_differentiable_calm_wind_zero_flux_shallow_pbl(model):
    """Finite derivatives under calm wind, zero heat flux, and very shallow PBL (both paths)."""
    grid = _make_grid()
    n_spc = model.mech.n_species
    base_met = _make_mcip_met(
        n_spc,
        grid,
        u_base=0.0,
        v_base=0.0,
        ustar_vals=np.zeros((2, 3)),
        hfx_vals=np.zeros((2, 3)),
        lh_vals=np.zeros((2, 3)),
        pbl_vals=np.array([[0.0, 1.0, 5.0], [10.0, 19.9, 20.0]]),
    )

    def _loss_hfx(u, v, temp, pbl, ustar, hfx, lh):
        m = dataclasses.replace(base_met, u=u, v=v, temp=temp, pbl=pbl, ustar=ustar, hfx=hfx, lh=lh)
        out = _apply_online_kz(m, grid)
        return jnp.sum(out.kz) + 0.1 * jnp.sum(out.hol)

    grads_hfx = jax.grad(_loss_hfx, argnums=(0, 1, 2, 3, 4, 5, 6))(
        base_met.u, base_met.v, base_met.temp, base_met.pbl, base_met.ustar, base_met.hfx, base_met.lh
    )
    for g in grads_hfx:
        assert bool(jnp.all(jnp.isfinite(g)))

    base_rec = dataclasses.replace(base_met, hfx=None, lh=None, hol=jnp.zeros((2, 3)))

    def _loss_rec(u, v, temp, pbl, ustar, hol):
        m = dataclasses.replace(base_rec, u=u, v=v, temp=temp, pbl=pbl, ustar=ustar, hol=hol)
        flux = _recovered_heat_flux(m)
        out = _apply_online_kz(m, grid, flux_mid=flux)
        return jnp.sum(out.kz) + 0.1 * jnp.sum(out.hol)

    grads_rec = jax.grad(_loss_rec, argnums=(0, 1, 2, 3, 4, 5))(
        base_rec.u, base_rec.v, base_rec.temp, base_rec.pbl, base_rec.ustar, base_rec.hol
    )
    for g in grads_rec:
        assert bool(jnp.all(jnp.isfinite(g)))


def test_two_step_hour_grad_wrt_emissions_matches_central_fd(model):
    """Gradients of a 2-step hour with kz_per_step=True w.r.t. emissions match central differences."""
    grid = _make_grid()
    n_spc = model.mech.n_species
    n_photab = model.rtab.n_photab
    n_het = model.rtab.n_hetero
    spc = model.mech.species_index
    no_idx = spc["NO"]
    no2_idx = spc["NO2"]
    o3_idx = spc["O3"]

    met_a = _make_mcip_met(
        n_spc, grid, hfx_vals=np.full((2, 3), -25.0), lh_vals=np.full((2, 3), 10.0),
        ustar_vals=np.full((2, 3), 0.15), pbl_vals=np.full((2, 3), 150.0),
    )
    met_b = _make_mcip_met(
        n_spc, grid, hfx_vals=np.full((2, 3), 140.0), lh_vals=np.full((2, 3), 120.0),
        ustar_vals=np.full((2, 3), 0.38), pbl_vals=np.full((2, 3), 700.0),
    )
    emis_base = (
        jnp.zeros((2, 3, n_spc), dtype=jnp.float64)
        .at[..., no_idx]
        .set(1.0e-6)
        .at[..., no2_idx]
        .set(5.0e-7)
    )
    rj_zero = jnp.zeros((8, 2, 3, n_photab), dtype=jnp.float64)
    het_zero = jnp.zeros((8, 2, 3, n_het), dtype=jnp.float64)
    met_a = dataclasses.replace(met_a, rj=rj_zero, het=het_zero, emis=emis_base)
    met_b = dataclasses.replace(met_b, rj=rj_zero, het=het_zero, emis=emis_base)
    state0 = _make_state(model)

    def _run_loss(scale: jax.Array, *, use_hfx: bool) -> jax.Array:
        ms = met_a if use_hfx else dataclasses.replace(met_a, hfx=None, lh=None)
        me = met_b if use_hfx else dataclasses.replace(met_b, hfx=None, lh=None)
        ms = dataclasses.replace(
            ms, emis=ms.emis.at[..., no_idx].multiply(scale[0]).at[..., no2_idx].multiply(scale[1])
        )
        me = dataclasses.replace(
            me, emis=me.emis.at[..., no_idx].multiply(scale[0]).at[..., no2_idx].multiply(scale[1])
        )
        hr = run_3d_hour(
            model.rtab,
            model.ktab,
            state0,
            ms,
            grid,
            met_end=me,
            n_steps=2,
            dt_sec=300.0,
            ros3_config=ROS3Config(rtol=1e-5, atol=1e-9, max_steps=512),
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=4,
            hadv_n_substeps=2,
            hdiff_n_substeps=2,
            zadv_epsf=1.0e-10,
            kz_per_step=True,
            return_ros3_diagnostics=True,
        )
        return jnp.mean(hr.aconc[0, :, :, o3_idx] + 2.0 * hr.aconc[0, :, :, no2_idx]) * 1.0e3, hr.ros3_diag

    u0 = jnp.array([1.0, 1.0], dtype=jnp.float64)
    eps = 1.0e-4
    for use_hfx in (True, False):
        _, rdiag = _run_loss(u0, use_hfx=use_hfx)
        assert int(rdiag.unfinished_cells) == 0
        fn = jax.jit(lambda u: _run_loss(u, use_hfx=use_hfx)[0])
        g_ad = np.asarray(jax.jit(jax.grad(lambda u: _run_loss(u, use_hfx=use_hfx)[0]))(u0))
        g_fd = np.zeros(2, dtype=np.float64)
        for k in range(2):
            du = jnp.zeros(2, dtype=jnp.float64).at[k].set(eps)
            lp = float(fn(u0 + du))
            lm = float(fn(u0 - du))
            g_fd[k] = (lp - lm) / (2.0 * eps)
        assert np.all(np.isfinite(g_ad))
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-8)


def test_mixed_precision_computes_kz_in_float64_then_casts(model):
    """Under precision='mixed', Kz is computed in float64 and cast to float32."""
    grid = _make_grid()
    n_spc = model.mech.n_species
    n_photab = model.rtab.n_photab
    n_het = model.rtab.n_hetero

    met_a = _make_mcip_met(n_spc, grid, hfx_vals=np.full((2, 3), -30.0), pbl_vals=np.full((2, 3), 140.0))
    met_b = _make_mcip_met(n_spc, grid, hfx_vals=np.full((2, 3), 150.0), pbl_vals=np.full((2, 3), 750.0))
    rj_zero = jnp.zeros((8, 2, 3, n_photab), dtype=jnp.float64)
    het_zero = jnp.zeros((8, 2, 3, n_het), dtype=jnp.float64)
    met_a = dataclasses.replace(met_a, rj=rj_zero, het=het_zero)
    met_b = dataclasses.replace(met_b, rj=rj_zero, het=het_zero)

    mid = _interp_met_3d(met_a, met_b, jnp.asarray(0.5), recompute_pbl_flags=False)
    out_f64 = _apply_online_kz(mid, grid, out_dtype=jnp.float64)
    out_f32 = _apply_online_kz(mid, grid, out_dtype=jnp.float32)
    assert out_f64.kz.dtype == jnp.float64
    assert out_f32.kz.dtype == jnp.float32
    assert out_f32.hol.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(out_f32.kz), np.asarray(out_f64.kz, dtype=np.float32))

    state0 = _make_state(model)
    hr_f64 = run_3d_hour(
        model.rtab, model.ktab, state0, met_a, grid, met_end=met_b,
        n_steps=2, dt_sec=300.0, sparse_pattern=model.sparse_lu,
        precision="fp64", kz_per_step=True,
    )
    hr_mix = run_3d_hour(
        model.rtab, model.ktab, state0, met_a, grid, met_end=met_b,
        n_steps=2, dt_sec=300.0, sparse_pattern=model.sparse_lu,
        precision="mixed", kz_per_step=True,
    )
    assert hr_mix.state_end.conc.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(hr_mix.state_end.conc)))
    np.testing.assert_allclose(
        np.asarray(hr_mix.state_end.conc, dtype=np.float64),
        np.asarray(hr_f64.state_end.conc, dtype=np.float64),
        rtol=1e-4,
        atol=1e-6,
    )


def test_kz_computed_once_per_step_including_strang(model, monkeypatch):
    """Kz is computed once per sync step in run_3d_hour, never twice (even under Strang splitting)."""
    import cmaq_jax.driver_3d as d3d

    grid = _make_grid()
    n_spc = model.mech.n_species
    n_photab = model.rtab.n_photab
    n_het = model.rtab.n_hetero
    met_a = _make_mcip_met(n_spc, grid)
    met_b = _make_mcip_met(n_spc, grid, hfx_vals=np.full((2, 3), 160.0))
    rj_zero = jnp.zeros((8, 2, 3, n_photab), dtype=jnp.float64)
    het_zero = jnp.zeros((8, 2, 3, n_het), dtype=jnp.float64)
    met_a = dataclasses.replace(met_a, rj=rj_zero, het=het_zero)
    met_b = dataclasses.replace(met_b, rj=rj_zero, het=het_zero)
    state0 = _make_state(model)

    calls = 0
    orig = d3d.compute_vdiff_met_from_mcip

    def _counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(d3d, "compute_vdiff_met_from_mcip", _counting)
    run_3d_hour(
        model.rtab, model.ktab, state0, met_a, grid, met_end=met_b,
        n_steps=2, dt_sec=300.0, splitting="strang",
        sparse_pattern=model.sparse_lu, kz_per_step=True,
    )
    # Inside jax.lax.scan, _scan_step is traced exactly once -> 1 call per step, not 2
    assert calls == 1


def test_resolve_mode_bundle_roundtrip_and_missing_input_errors(model, tmp_path, capsys):
    """auto falls back with one note, true raises on missing inputs, and new bundle fields round-trip."""
    grid = _make_grid()
    n_spc = model.mech.n_species
    met_full = _make_mcip_met(n_spc, grid, include_hfx_lh=True, include_ustar=True)
    met_v3 = dataclasses.replace(met_full, hfx=None, lh=None)
    met_missing = dataclasses.replace(met_full, ustar=None, hfx=None, lh=None)

    assert resolve_kz_per_step_mode("auto", met_full) == (True, "hfx_lh")
    assert resolve_kz_per_step_mode(True, met_full) == (True, "hfx_lh")
    assert resolve_kz_per_step_mode("auto", met_v3) == (True, "recovered_hol")
    assert resolve_kz_per_step_mode(False, met_missing) == (False, "hourly")
    assert capsys.readouterr().out == ""

    assert resolve_kz_per_step_mode("auto", met_missing) == (False, "hourly")
    note = capsys.readouterr().out
    assert "NOTE:" in note and "USTAR" in note

    with pytest.raises(ValueError, match="USTAR"):
        resolve_kz_per_step_mode(True, met_missing)

    with pytest.raises(ValueError, match="both hfx and lh"):
        resolve_kz_per_step_mode(True, dataclasses.replace(met_full, lh=None))

    # Bundle round-trip with cloud_met present (qc must not be duplicated) and absent
    p_no_cld = tmp_path / "hour_0000.npz"
    save_hourly_met_bundle(p_no_cld, met_full, dtype=np.float64)
    with np.load(p_no_cld) as z:
        assert {"ustar", "hfx", "lh", "qc"}.issubset(z.files)
    loaded = load_hourly_met_bundle(p_no_cld, n_spc=n_spc)
    np.testing.assert_array_equal(np.asarray(loaded.ustar), np.asarray(met_full.ustar))
    np.testing.assert_array_equal(np.asarray(loaded.hfx), np.asarray(met_full.hfx))
    np.testing.assert_array_equal(np.asarray(loaded.lh), np.asarray(met_full.lh))
    np.testing.assert_array_equal(np.asarray(loaded.qc), np.asarray(met_full.qc))

    cm = CloudMet3D(
        qc=met_full.qc,
        qi=jnp.zeros_like(met_full.qc),
        qr=jnp.zeros_like(met_full.qc),
        qs=jnp.zeros_like(met_full.qc),
        qg=jnp.zeros_like(met_full.qc),
        rn=jnp.zeros((2, 3), dtype=jnp.float64),
        rc=jnp.zeros((2, 3), dtype=jnp.float64),
        lwmask=jnp.ones((2, 3), dtype=jnp.float64),
    )
    met_with_cld = dataclasses.replace(met_full, cloud_met=cm)
    p_cld = tmp_path / "hour_0001.npz"
    save_hourly_met_bundle(p_cld, met_with_cld, dtype=np.float64)
    with np.load(p_cld) as z:
        assert "cld_qc" in z.files and "qc" not in z.files
        assert {"ustar", "hfx", "lh"}.issubset(z.files)


def test_forward_checkpoint_reuse_refuses_kz_per_step_mismatch(model, tmp_path):
    """Reusing forward checkpoints with a different kz_per_step (or absent key vs True) is refused."""
    meta_path = tmp_path / "checkpoint_meta.json"

    # 1. Legacy checkpoint without kz_per_step key counts as hourly (False)
    meta_path.write_text(json.dumps({"n_hours": 1, "enable_sfc_hono": True}), encoding="utf-8")
    _validate_checkpoint_meta(
        meta_path, {"enable_sfc_hono": True, "kz_per_step": False}, n_hours=1, label="reuse_forward_dir"
    )
    with pytest.raises(ValueError, match="kz_per_step"):
        _validate_checkpoint_meta(
            meta_path, {"enable_sfc_hono": True, "kz_per_step": True}, n_hours=1, label="reuse_forward_dir"
        )

    # 2. Explicit kz_per_step=True checkpoint refused when current is False
    meta_path.write_text(json.dumps({"n_hours": 1, "kz_per_step": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="kz_per_step"):
        _validate_checkpoint_meta(meta_path, {"kz_per_step": False}, n_hours=1, label="reuse_forward_dir")

    # 3. End-to-end refusal via run_hourly_adjoint(reuse_forward_dir=...)
    grid = _make_grid()
    n_spc = model.mech.n_species
    n_photab = model.rtab.n_photab
    n_het = model.rtab.n_hetero
    met = _make_mcip_met(n_spc, grid)
    met = dataclasses.replace(
        met,
        rj=jnp.zeros((8, 2, 3, n_photab), dtype=jnp.float64),
        het=jnp.zeros((8, 2, 3, n_het), dtype=jnp.float64),
    )
    state0 = _make_state(model)
    fwd_dir = tmp_path / "fwd_ckpt"
    fwd_dir.mkdir()
    # Write a legacy checkpoint_meta.json (missing kz_per_step -> hourly)
    (fwd_dir / "checkpoint_meta.json").write_text(json.dumps({"n_hours": 1}), encoding="utf-8")

    def _step(st, u, _static):
        return run_3d_hour(
            model.rtab, model.ktab, st, met, grid,
            n_steps=1, dt_sec=300.0, sparse_pattern=model.sparse_lu, kz_per_step=True,
        )

    with pytest.raises(ValueError, match="kz_per_step"):
        run_hourly_adjoint(
            _step,
            state0,
            [jnp.array(1.0)],
            1,
            hour_static=[None],
            hour_loss_fn=lambda hr, _: jnp.mean(hr.aconc),
            hour_loss_aux=[jnp.array(1.0)],
            reuse_forward_dir=fwd_dir,
            checkpoint_meta={"kz_per_step": True},
        )


@pytest.mark.skipif(not _V3_BUNDLE_DIR.is_dir(), reason="12SE1 v3 bundle not present")
def test_v3_bundle_exact_hour_kz_and_5min_step_false_parity(model):
    """On the real 12SE1 v3 bundle: exact-hour Kz matches stored Kz and kz_per_step=False is bit-identical."""
    loader = HourlyBundleLoader(_V3_BUNDLE_DIR, n_spc=model.mech.n_species, prefetch=False)
    grid = loader.grid
    met0 = loader.load_hour(0)
    met1 = loader.load_hour(1)

    assert resolve_kz_per_step_mode("auto", met0) == (True, "recovered_hol")

    # At exact hour 0, recovered-flux per-step Kz matches bundle's stored hourly Kz (~2.5e-8 median rel diff)
    flux0 = _recovered_heat_flux(met0)
    recomputed = _apply_online_kz(met0, grid, flux_mid=flux0)
    rel = np.abs(np.asarray(recomputed.kz[:-1]) - np.asarray(met0.kz[:-1])) / np.maximum(
        np.asarray(met0.kz[:-1]), 1.0e-3
    )
    assert float(np.median(rel)) < 1.0e-6
    assert float(np.quantile(rel, 0.99)) < 1.0e-3

    # One 5-minute 12SE1 step (gas-only for fast CPU execution) with kz_per_step=False:
    # verify bit-identity with/without extra Kz fields attached.
    st0 = State3D.from_conc(loader.init_state.conc)
    met0_g = dataclasses.replace(
        met0, aero_vd=None, aero_emis=None, nr_vd=None, nr_emis=None,
        aero_bcon=None, nr_bcon=None, stage_aero_met=None, stage_bidi_met=None,
        cloud_met=None, phot_met=None, beis_met=None, stage_gas_met=None,
        rj=jnp.zeros((*met0.temp.shape, model.rtab.n_photab), dtype=jnp.float64),
    )
    met1_g = dataclasses.replace(
        met1, aero_vd=None, aero_emis=None, nr_vd=None, nr_emis=None,
        aero_bcon=None, nr_bcon=None, stage_aero_met=None, stage_bidi_met=None,
        cloud_met=None, phot_met=None, beis_met=None, stage_gas_met=None,
        rj=jnp.zeros((*met1.temp.shape, model.rtab.n_photab), dtype=jnp.float64),
    )
    met0_with_kz_fields = dataclasses.replace(
        met0_g, ustar=met0.stage_gas_met.ustar, qc=met0.cloud_met.qc
    )
    met1_with_kz_fields = dataclasses.replace(
        met1_g, ustar=met1.stage_gas_met.ustar, qc=met1.cloud_met.qc
    )
    hr_false_a = run_3d_hour(
        model.rtab,
        model.ktab,
        st0,
        met0_with_kz_fields,
        grid,
        met_end=met1_with_kz_fields,
        n_steps=1,
        dt_sec=300.0,
        chem_solver="ebi",
        chem_chunk_size=4096,
        cmaq_transport_density_timing=False,
        kz_per_step=False,
    )
    hr_false_b = run_3d_hour(
        model.rtab,
        model.ktab,
        st0,
        met0_g,
        grid,
        met_end=met1_g,
        n_steps=1,
        dt_sec=300.0,
        chem_solver="ebi",
        chem_chunk_size=4096,
        cmaq_transport_density_timing=False,
        kz_per_step=False,
    )
    np.testing.assert_array_equal(
        np.asarray(hr_false_a.state_end.conc), np.asarray(hr_false_b.state_end.conc)
    )
    np.testing.assert_array_equal(
        np.asarray(hr_false_a.state_end.ddep), np.asarray(hr_false_b.state_end.ddep)
    )
    np.testing.assert_array_equal(
        np.asarray(hr_false_a.aconc), np.asarray(hr_false_b.aconc)
    )
