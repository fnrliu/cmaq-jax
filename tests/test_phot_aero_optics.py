"""Tests for CMAQ v6.0 inline aerosol optical properties (AERO_PHOTDATA.F).

Verifies:
  1. Species-to-refractive-index mapping (`AeroTable.optic_surr` + `AE_*.nml` override).
  2. Exact bitwise zero-aerosol limit (`phot_column`, `phot_3d_step`, `step_3d`).
  3. 1st- and 2nd-order forward/reverse gradients (`jax.test_util.check_grads`) on
     clean, polluted, very humid (RH 0.95), and near-zero-aerosol cells, plus strict
     finiteness (no NaN/inf) at exact Mie/absorption/sigma_g/zero-aerosol regime boundaries,
     and full compatibility under `jit`, `vmap`, `jax.checkpoint`, and `jvp`-of-`vjp`.
  4. Physical attenuation of surface photolysis rates and column AOD550 reporting
     through `run_3d_hour` and `save_aconc_and_aelmo_npz`.
  5. Optional Fortran parity against untouched CMAQ v6.0 `GET_AERO_DATA` + `FAST_OPTICS`
     when the Fortran harness binary is built.
"""

from __future__ import annotations

import os
from pathlib import Path
import struct
import subprocess

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.aero_data import CONMIN, MIN_M3CONC, AeroState, load_aero_table
from cmaq_jax.aero_optics import (
    _CMAQ_PI,
    compute_aero_optics,
    compute_aero_optics_3d,
    fast_optics,
)
from cmaq_jax.aelmo import save_aconc_and_aelmo_npz
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import Grid3D, Met3D, PhotMet3D, State3D, run_3d_hour, step_3d
from cmaq_jax.phot import phot_3d_step, phot_column
from cmaq_jax.phot_data import load_csqy_data, load_optics_data

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def aero_and_phot_tables():
    model = CB6r5Model.from_def()
    aero_table = load_aero_table()
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()
    aero_map = build_aero_mech_map(model.mech, aero_table=aero_table)
    return model, aero_table, aero_map, phot_table, optics_table


def _make_cell(aero_table, species_ugm3: dict[str, float], dg_dry, sigma_g, floor: float = CONMIN) -> AeroState:
    return AeroState.from_modal_params(
        aero_table,
        species_ugm3,
        dg_dry=dg_dry,
        sigma_g=sigma_g,
        floor=floor,
    )


def _sample_cells(aero_table) -> dict[str, AeroState]:
    """Construct clean, polluted, very humid (RH 0.95), and near-zero-aerosol cells."""
    clean = _make_cell(
        aero_table,
        {
            "ASO4I": 0.05, "ANH4I": 0.02, "AH2OI": 0.04,
            "ASO4J": 0.80, "ANH4J": 0.25, "APOCJ": 0.40, "AECJ": 0.03, "AH2OJ": 0.60,
            "ACLJ": 0.10, "ANAJ": 0.08,
            "ACORS": 1.20, "ASOIL": 0.50, "ASEACAT": 0.80, "ACLK": 1.20, "AH2OK": 1.00,
        },
        dg_dry=(2.0e-8, 1.1e-7, 1.2e-6),
        sigma_g=(1.65, 1.85, 1.92),
    )
    polluted = _make_cell(
        aero_table,
        {
            "ASO4I": 0.80, "ANO3I": 0.40, "ANH4I": 0.45, "APOCI": 1.20, "AECI": 0.60, "AH2OI": 0.90,
            "ASO4J": 12.0, "ANO3J": 8.0, "ANH4J": 6.5, "APOCJ": 10.0, "APNCOMJ": 4.0,
            "AECJ": 2.5, "AISO1J": 3.0, "AMT1J": 2.0, "AOTHRJ": 4.0, "AH2OJ": 15.0, "AORGH2OJ": 2.5,
            "ASOIL": 15.0, "ACORS": 12.0, "ANO3K": 2.0, "ASO4K": 1.0, "AH2OK": 6.0,
        },
        dg_dry=(3.5e-8, 1.6e-7, 1.8e-6),
        sigma_g=(1.70, 1.95, 2.15),
    )
    humid_rh95 = _make_cell(
        aero_table,
        {
            "ASO4I": 0.30, "ANH4I": 0.12, "AH2OI": 3.50,
            "ASO4J": 6.0, "ANO3J": 3.0, "ANH4J": 3.2, "APOCJ": 4.0, "AECJ": 0.4,
            "AISO1J": 2.0, "AH2OJ": 85.0, "AORGH2OJ": 12.0,
            "ASEACAT": 3.0, "ACLK": 4.5, "ASOIL": 2.0, "AH2OK": 65.0,
        },
        dg_dry=(2.5e-8, 1.3e-7, 1.5e-6),
        sigma_g=(1.70, 1.90, 2.10),
    )
    # Near-zero aerosol: small positive mass well above MIN_M3CONC (~1e-23 m^3/m^3 -> ~1e-11 ug/m^3)
    near_zero = _make_cell(
        aero_table,
        {
            "ASO4I": 1.0e-7, "AH2OI": 5.0e-8,
            "ASO4J": 5.0e-7, "AECJ": 2.0e-8, "AH2OJ": 2.0e-7,
            "ACORS": 1.0e-6, "AH2OK": 5.0e-7,
        },
        dg_dry=(2.0e-8, 9.0e-8, 8.0e-7),
        sigma_g=(1.70, 1.90, 2.10),
    )
    return {
        "clean": clean,
        "polluted": polluted,
        "humid_rh95": humid_rh95,
        "near_zero": near_zero,
    }


def test_optic_surr_mapping_matches_cmaq_v6(aero_and_phot_tables):
    """AeroTable.optic_surr maps CB6r5-AE7 species identically to CMAQ v6.0 AERO_DATA.F."""
    _, aero_table, _, _, optics_table = aero_and_phot_tables
    surr = dict(zip(aero_table.species, aero_table.optic_surr))
    assert surr["ASO4"] == "SOLUTE"
    assert surr["ANO3"] == "SOLUTE"
    assert surr["ACL"] == "SOLUTE"
    assert surr["ANH4"] == "SOLUTE"
    assert surr["ANA"] == "SOLUTE"
    assert surr["ASEACAT"] == "SOLUTE"
    assert surr["AHMS"] == "SOLUTE"
    assert surr["AH2O"] == "WATER"
    assert surr["AORGH2O"] == "WATER"
    assert surr["AEC"] == "SOOT"
    assert surr["ASOIL"] == "DUST"
    assert surr["ACORS"] == "DUST"
    assert surr["APOC"] == "DUST"
    assert surr["AISO1"] == "DUST"
    # Every surrogate exists in PHOT_OPTICS.dat
    valid = {n.strip().upper() for n in optics_table.refract_names}
    for spc, s in surr.items():
        assert s in valid, f"{spc} -> {s!r} not in {valid}"


def test_zero_aerosol_bitwise_identical_photolysis(aero_and_phot_tables):
    """With all aerosol set to zero, the new path gives bitwise-identical J values to the old path."""
    _, aero_table, _, phot_table, optics_table = aero_and_phot_tables
    nz, ny, nx = 5, 2, 3
    zf = jnp.broadcast_to(jnp.array([50.0, 200.0, 600.0, 1500.0, 4000.0])[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(jnp.array([25.0, 125.0, 400.0, 1050.0, 2750.0])[:, None, None], (nz, ny, nx))
    temp = jnp.broadcast_to(jnp.array([298.0, 295.0, 290.0, 282.0, 265.0])[:, None, None], (nz, ny, nx))
    pres = jnp.broadcast_to(jnp.array([1.0, 0.98, 0.93, 0.84, 0.62])[:, None, None], (nz, ny, nx))
    o3 = jnp.full((nz, ny, nx), 0.05, dtype=jnp.float64)
    no2 = jnp.full((nz, ny, nx), 0.005, dtype=jnp.float64)
    cos_sza = jnp.array([[0.85, 0.55, 0.25], [0.95, 0.12, -0.20]], dtype=jnp.float64)

    for floor in (0.0, CONMIN):
        zero_aero = AeroState.zeros(aero_table, (nz, ny, nx), floor=floor)
        opt = compute_aero_optics_3d(aero_table, optics_table, zero_aero, zf)
        assert np.all(np.asarray(opt.tau_aero) == 0.0)
        assert np.all(np.asarray(opt.ssa_aero) == 0.0)
        assert np.all(np.asarray(opt.g_aero) == 0.0)
        assert np.all(np.asarray(opt.ext_550) == 0.0)
        assert np.all(np.asarray(opt.aod_550) == 0.0)

        rj_old = phot_3d_step(phot_table, optics_table, temp, pres, zf, zh, o3, no2, cos_sza)
        rj_new = phot_3d_step(
            phot_table, optics_table, temp, pres, zf, zh, o3, no2, cos_sza,
            tau_aero=opt.tau_aero, ssa_aero=opt.ssa_aero, g_aero=opt.g_aero,
        )
        assert np.array_equal(np.asarray(rj_new), np.asarray(rj_old)), (
            f"Zero-aerosol J values differ for floor={floor}: "
            f"max_abs={np.max(np.abs(np.asarray(rj_new) - np.asarray(rj_old)))}"
        )

        # Single-column check too
        rj_col_old = phot_column(
            phot_table, optics_table, temp[:, 0, 0], pres[:, 0, 0], zf[:, 0, 0], zh[:, 0, 0],
            o3[:, 0, 0], no2[:, 0, 0], cos_sza[0, 0],
        )
        rj_col_new = phot_column(
            phot_table, optics_table, temp[:, 0, 0], pres[:, 0, 0], zf[:, 0, 0], zh[:, 0, 0],
            o3[:, 0, 0], no2[:, 0, 0], cos_sza[0, 0],
            tau_aero=opt.tau_aero[:, 0, 0], ssa_aero=opt.ssa_aero[:, 0, 0], g_aero=opt.g_aero[:, 0, 0],
        )
        assert np.array_equal(np.asarray(rj_col_new), np.asarray(rj_col_old))


@pytest.mark.parametrize("regime", ["clean", "polluted", "humid_rh95", "near_zero"])
def test_check_grads_order1_and_2_fwd_rev(aero_and_phot_tables, regime: str):
    """jax.test_util.check_grads (orders 1 & 2, fwd & rev) passes across all aerosol regimes."""
    _, aero_table, _, _, optics_table = aero_and_phot_tables
    cell = _sample_cells(aero_table)[regime]
    dz0 = jnp.asarray(120.0, dtype=jnp.float64)

    # Differentiate w.r.t. strictly positive active mass entries, num, srf, and dz
    # (using multiplicative log-scale factors so tiny species stay well-scaled for FD in check_grads)
    def loss_fn(scale_mass: jax.Array, scale_num: jax.Array, scale_srf: jax.Array, dz: jax.Array) -> jax.Array:
        st = AeroState(
            mass=cell.mass * scale_mass,
            num=cell.num * scale_num,
            srf=cell.srf * scale_srf,
        )
        out = compute_aero_optics(aero_table, optics_table, st, dz, minchk=True)
        return (
            jnp.sum(out.tau_aero * jnp.linspace(1.0, 2.0, optics_table.n_wl))
            + 0.3 * jnp.sum(out.ssa_aero)
            + 0.2 * jnp.sum(out.g_aero)
            + 1.5 * out.aod_550
        )

    s_mass = jnp.ones_like(cell.mass)
    s_num = jnp.ones_like(cell.num)
    s_srf = jnp.ones_like(cell.srf)

    # Order 1 & 2 in both forward and reverse modes
    check_grads(loss_fn, (s_mass, s_num, s_srf, dz0), order=2, modes=["fwd", "rev"], eps=1.0e-5, rtol=1.0e-4, atol=1.0e-6)


def test_gradients_finite_at_exact_regime_boundaries_and_transforms(aero_and_phot_tables):
    """No NaN/inf 1st or 2nd gradients at exact piecewise boundaries, zero aerosol, jit/vmap/checkpoint/HVP."""
    _, aero_table, _, _, optics_table = aero_and_phot_tables

    # 1. Exact FAST_OPTICS regime boundaries:
    #    ni = 0, sigma_g = 1.05 & 2.0, alphv = 2.6, 10.0, 100.0, and x_alpha = 0.13
    wl = jnp.asarray(381.997, dtype=jnp.float64)
    sg_list = [1.05, 1.70, 2.0]
    boundary_pts = []
    for sg in sg_list:
        xlnsig = float(np.log(sg))
        # Solve alphv = 1e9 * CMAQ_PI * dgn * exp(3*xlnsig^2) / wl for target alphv
        def dgn_for_alphv(a_target: float) -> float:
            return a_target * float(wl) / (1.0e9 * _CMAQ_PI * float(np.exp(3.0 * xlnsig * xlnsig)))

        for nr_v, ni_v in [(1.53, 0.0), (1.53, 0.008), (1.85, 0.71), (1.353, 1.8931e-9)]:
            for a_t in (0.05, 0.5, 2.6, 10.0, 100.0):
                boundary_pts.append((nr_v, ni_v, dgn_for_alphv(a_t), sg))
            # Also exact x_alpha = 0.13 boundary for nr=1.53, ni=0.008
            nr1 = nr_v - 1.0
            f2 = (14.89233 - 53.11351 * nr1) + (81.80334 - 45.49854 * nr1) * nr1 * nr1
            tau = ni_v / nr1 if ni_v > 0 else 0.0
            g5 = 1.0 - 0.6674946 * tau - 0.5426378 * tau * tau if ni_v > 0 else 1.0
            alpha_i = f2 * g5
            boundary_pts.append((nr_v, ni_v, dgn_for_alphv(0.13 * alpha_i), sg))

    pts = jnp.asarray(boundary_pts, dtype=jnp.float64)

    def fo_scalar(nr, ni, dgn, sg):
        be, bs, g = fast_optics(nr, ni, wl, dgn, sg)
        return be + 0.5 * bs + 0.25 * g

    # vmap + jit + checkpoint + 1st/2nd order fwd & rev
    fo_ckpt = jax.checkpoint(fo_scalar)
    grad_fn = jax.jit(jax.vmap(jax.grad(fo_ckpt, argnums=(0, 1, 2, 3))))
    g1 = grad_fn(pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3])
    for arr in g1:
        assert np.all(np.isfinite(np.asarray(arr)))

    # jvp-of-vjp (HVP) across all boundary points
    def hvp_one(nr, ni, dgn, sg):
        def g_fn(x):
            return jax.grad(fo_ckpt, argnums=(0, 1, 2, 3))(*x)
        x0 = (nr, ni, dgn, sg)
        v0 = (jnp.ones_like(nr), jnp.ones_like(ni), jnp.full_like(dgn, 1.0e-7), jnp.ones_like(sg))
        _, hvp = jax.jvp(g_fn, (x0,), (v0,))
        return hvp

    hvp_res = jax.jit(jax.vmap(hvp_one))(pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3])
    for arr in hvp_res:
        assert np.all(np.isfinite(np.asarray(arr)))

    # 2. Exact zero-aerosol and MIN_M3CONC boundary gradients through compute_aero_optics
    for floor in (0.0, CONMIN):
        zero_st = AeroState.zeros(aero_table, (), floor=floor)
        dz = jnp.asarray(100.0, dtype=jnp.float64)

        def opt_loss(st: AeroState, dz_in: jax.Array) -> jax.Array:
            o = compute_aero_optics(aero_table, optics_table, st, dz_in, minchk=True)
            return jnp.sum(o.tau_aero) + jnp.sum(o.ssa_aero) + jnp.sum(o.g_aero) + o.aod_550

        g_st, g_dz = jax.grad(opt_loss, argnums=(0, 1))(zero_st, dz)
        for leaf in jax.tree_util.tree_leaves((g_st, g_dz)):
            assert np.all(np.isfinite(np.asarray(leaf)))

        # Second-order HVP at exact zero aerosol
        tangent_st = AeroState(
            mass=jnp.ones_like(zero_st.mass),
            num=jnp.ones_like(zero_st.num),
            srf=jnp.ones_like(zero_st.srf),
        )
        _, (h_st, h_dz) = jax.jvp(
            lambda st_d: jax.grad(opt_loss, argnums=(0, 1))(*st_d),
            ((zero_st, dz),),
            ((tangent_st, jnp.asarray(1.0)),),
        )
        for leaf in jax.tree_util.tree_leaves((h_st, h_dz)):
            assert np.all(np.isfinite(np.asarray(leaf)))


def test_polluted_aerosols_attenuate_surface_photolysis_and_report_aod550(aero_and_phot_tables, tmp_path: Path):
    """Polluted aerosols reduce surface J(NO2)/J(O1D), give realistic AOD550, and flow through run_3d_hour."""
    model, aero_table, aero_map, phot_table, optics_table = aero_and_phot_tables
    nz, ny, nx = 4, 2, 2
    cell = _sample_cells(aero_table)["polluted"]

    # Build a 4-layer daytime column with polluted boundary layer decaying with height
    scale_z = jnp.array([1.0, 0.7, 0.3, 0.05], dtype=jnp.float64)
    aero = AeroState(
        mass=jnp.broadcast_to(
            cell.mass[None, None, None, :, :] * scale_z[:, None, None, None, None],
            (nz, ny, nx, aero_table.n_aerospc, 3),
        ),
        num=jnp.broadcast_to(
            cell.num[None, None, None, :] * scale_z[:, None, None, None],
            (nz, ny, nx, 3),
        ),
        srf=jnp.broadcast_to(
            cell.srf[None, None, None, :] * scale_z[:, None, None, None],
            (nz, ny, nx, 3),
        ),
    )
    zf = jnp.broadcast_to(jnp.array([200.0, 600.0, 1500.0, 4000.0])[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(jnp.array([100.0, 400.0, 1050.0, 2750.0])[:, None, None], (nz, ny, nx))
    temp = jnp.broadcast_to(jnp.array([300.0, 297.0, 290.0, 275.0])[:, None, None], (nz, ny, nx))
    pres = jnp.broadcast_to(jnp.array([1.0, 0.95, 0.85, 0.62])[:, None, None], (nz, ny, nx))
    o3 = jnp.full((nz, ny, nx), 0.06, dtype=jnp.float64)
    no2 = jnp.full((nz, ny, nx), 0.01, dtype=jnp.float64)
    cos_sza = jnp.full((ny, nx), 0.85, dtype=jnp.float64)

    opt = compute_aero_optics_3d(aero_table, optics_table, aero, zf)
    aod_mean = float(jnp.mean(opt.aod_550))
    assert 0.05 < aod_mean < 1.5, f"Unexpected polluted AOD550: {aod_mean}"

    rj_no_aero = phot_3d_step(phot_table, optics_table, temp, pres, zf, zh, o3, no2, cos_sza)
    rj_with_aero = phot_3d_step(
        phot_table, optics_table, temp, pres, zf, zh, o3, no2, cos_sza,
        tau_aero=opt.tau_aero, ssa_aero=opt.ssa_aero, g_aero=opt.g_aero,
    )
    j_no2_ratio = float(jnp.mean(rj_with_aero[0, :, :, phot_table.idx_no2] / rj_no_aero[0, :, :, phot_table.idx_no2]))
    j_o1d_ratio = float(jnp.mean(rj_with_aero[0, :, :, phot_table.idx_o3o1d] / rj_no_aero[0, :, :, phot_table.idx_o3o1d]))
    assert 0.5 < j_no2_ratio < 0.99, f"Expected polluted aerosol attenuation of surface J(NO2), got {j_no2_ratio}"
    assert 0.5 < j_o1d_ratio < 0.99, f"Expected polluted aerosol attenuation of surface J(O1D), got {j_o1d_ratio}"

    # Verify HourlyStepOutput.aod_550 and save_aconc_and_aelmo_npz wiring
    conc = jnp.full((nz, ny, nx, model.mech.n_species), 1.0e-8, dtype=jnp.float64)
    o3_idx = model.mech.species_index["O3"]
    no2_idx = model.mech.species_index["NO2"]
    conc = conc.at[..., o3_idx].set(0.06).at[..., no2_idx].set(0.01)
    nr_conc = jnp.full((nz, ny, nx, aero_map.n_nr), 1.0e-4, dtype=jnp.float64)
    state0 = State3D(
        conc=conc,
        ddep=jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64),
        xy_first=jnp.ones((nz,), dtype=jnp.bool_),
        aero=aero,
        nr_conc=nr_conc,
        nr_ddep=jnp.zeros((ny, nx, aero_map.n_nr), dtype=jnp.float64),
        aero_ddep=AeroState.zeros(aero_table, (ny, nx), floor=0.0),
    )
    grid = Grid3D(
        dx1=jnp.asarray(12000.0, dtype=jnp.float64),
        dx2=jnp.asarray(12000.0, dtype=jnp.float64),
        x3face=jnp.array([1.0, 0.97, 0.90, 0.80, 0.65], dtype=jnp.float64),
    )
    met = Met3D(
        rhoj=jnp.full((nz, ny, nx), 1.15, dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=jnp.full((nz, ny, nx), 5.0, dtype=jnp.float64).at[-1].set(0.0),
        pbl=jnp.full((ny, nx), 1000.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -1.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
        temp=temp,
        pres=pres,
        h2o=jnp.full((nz, ny, nx), 1.5e4, dtype=jnp.float64),
        rj=None,
        het=jnp.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64),
        emis=jnp.zeros((nz, ny, nx, model.mech.n_species), dtype=jnp.float64),
        phot_met=PhotMet3D(cos_sza=cos_sza, rsqd=jnp.asarray(1.0, dtype=jnp.float64)),
    )

    hr_on = run_3d_hour(
        model.rtab, model.ktab, state0, met, grid,
        n_steps=2, dt_sec=300.0,
        aero_map=aero_map, enable_aero=True,
        phot_table=phot_table, optics_table=optics_table,
        o3_idx=o3_idx, no2_idx=no2_idx,
        enable_inline_phot=True,
        enable_phot_aero_optics=True,
    )
    hr_off = run_3d_hour(
        model.rtab, model.ktab, state0, met, grid,
        n_steps=2, dt_sec=300.0,
        aero_map=aero_map, enable_aero=True,
        phot_table=phot_table, optics_table=optics_table,
        o3_idx=o3_idx, no2_idx=no2_idx,
        enable_inline_phot=True,
        enable_phot_aero_optics=False,
    )
    assert hr_on.aod_550 is not None
    assert hr_on.aod_550.shape == (ny, nx)
    assert np.all(np.isfinite(np.asarray(hr_on.aod_550)))
    assert float(jnp.mean(hr_on.aod_550)) > 0.05
    assert hr_off.aod_550 is None
    # Photolysis aerosol attenuation changes O3/NO2 chemistry
    assert not np.allclose(np.asarray(hr_on.aconc[..., o3_idx]), np.asarray(hr_off.aconc[..., o3_idx]), rtol=0, atol=1e-7)

    # Zero-aerosol step_3d bitwise identity between enable_phot_aero_optics True vs False
    zero_state0 = State3D(
        conc=conc,
        ddep=state0.ddep,
        xy_first=state0.xy_first,
        aero=AeroState.zeros(aero_table, (nz, ny, nx), floor=0.0),
        nr_conc=nr_conc,
        nr_ddep=state0.nr_ddep,
        aero_ddep=state0.aero_ddep,
    )
    st_on = step_3d(
        model.rtab, model.ktab, zero_state0, met, grid, 300.0,
        aero_map=aero_map, enable_aero=False,
        phot_table=phot_table, optics_table=optics_table,
        o3_idx=o3_idx, no2_idx=no2_idx,
        enable_inline_phot=True,
        enable_phot_aero_optics=True,
    )
    st_off = step_3d(
        model.rtab, model.ktab, zero_state0, met, grid, 300.0,
        aero_map=aero_map, enable_aero=False,
        phot_table=phot_table, optics_table=optics_table,
        o3_idx=o3_idx, no2_idx=no2_idx,
        enable_inline_phot=True,
        enable_phot_aero_optics=False,
    )
    assert np.array_equal(np.asarray(st_on.conc), np.asarray(st_off.conc))

    # Hourly .npz output includes aod_550
    npz_path = save_aconc_and_aelmo_npz(tmp_path / "hour_0000.npz", gas_aconc=hr_on.aconc, aod_550=hr_on.aod_550)
    with np.load(npz_path) as d:
        assert "aod_550" in d
        assert d["aod_550"].shape == (ny, nx)
        assert np.allclose(d["aod_550"], np.asarray(hr_on.aod_550, dtype=np.float32))


def test_fortran_harness_parity(aero_and_phot_tables, tmp_path: Path):
    """Compare JAX fast_optics & compute_aero_optics against CMAQ v6.0 Fortran harness if built."""
    driver_env = os.environ.get("CMAQ_PHOT_AERO_DRIVER")
    cmaq_root_env = os.environ.get("CMAQ_ROOT")
    repo_root = Path(__file__).resolve().parents[1]
    driver = Path(driver_env) if driver_env else repo_root / "tools" / "phot_aero_harness" / "build" / "phot_aero_driver"
    cmaq_root = Path(cmaq_root_env) if cmaq_root_env else repo_root / "external" / "CMAQ"
    optics_path = cmaq_root / "CCTM" / "src" / "phot" / "inline" / "PHOT_OPTICS.dat"
    mech_dir = cmaq_root / "CCTM" / "src" / "MECHS" / "cb6r5_ae7_aq"
    tr_nml = repo_root / "tools" / "phot_aero_harness" / "empty_tr.nml"

    if not (driver.is_file() and optics_path.is_file() and mech_dir.is_dir()):
        pytest.skip("Fortran phot_aero_driver binary or full CMAQ v6.0 checkout not present")

    _, aero_table, _, _, optics_table = aero_and_phot_tables
    base_args = [
        str(mech_dir / "GC_cb6r5_ae7_aq.nml"),
        str(mech_dir / "AE_cb6r5_ae7_aq.nml"),
        str(mech_dir / "NR_cb6r5_ae7_aq.nml"),
        str(tr_nml),
        str(optics_path),
    ]

    # 1. Direct FAST_OPTICS parity across physical convex mixtures of the 16 PHOT_OPTICS.dat species
    rng = np.random.default_rng(1234)
    n_pts = 200
    refract_r = np.asarray(optics_table.refract_real)
    refract_i = np.asarray(optics_table.refract_imag)
    wl_arr = np.asarray(optics_table.wl_eff)
    iwls = rng.integers(0, len(wl_arr), size=n_pts)
    weights = rng.dirichlet(np.ones(optics_table.n_refract), size=n_pts)
    nr_pts = np.array([float(weights[k] @ refract_r[:, iwls[k]]) for k in range(n_pts)])
    ni_pts = np.array([float(weights[k] @ refract_i[:, iwls[k]]) for k in range(n_pts)])
    # Include pure non-absorbing ISOP_NOX (ni == 0) cases
    idx_isop = optics_table.refract_names.index("ISOP_NOX")
    nr_pts[:20] = refract_r[idx_isop, iwls[:20]]
    ni_pts[:20] = 0.0
    wl_pts = wl_arr[iwls]
    dgn_pts = 10.0 ** rng.uniform(-8.5, -4.5, size=n_pts)
    sg_pts = rng.uniform(1.02, 2.5, size=n_pts)

    fo_in = tmp_path / "fo_in.bin"
    fo_out = tmp_path / "fo_out.bin"
    with fo_in.open("wb") as f:
        f.write(struct.pack("<i", n_pts))
        f.write(np.stack([nr_pts, ni_pts, wl_pts, dgn_pts, sg_pts], axis=0).astype("<f8").tobytes(order="F"))
    subprocess.check_call([str(driver), "fast_optics", *base_args, str(fo_in), str(fo_out)])
    with fo_out.open("rb") as f:
        assert struct.unpack("<i", f.read(4))[0] == n_pts
        f_fo = np.frombuffer(f.read(), dtype="<f8").reshape((3, n_pts), order="F")

    j_be, j_bs, j_g = fast_optics(nr_pts, ni_pts, wl_pts, dgn_pts, sg_pts)
    for jv, fv in ((np.asarray(j_be), f_fo[0]), (np.asarray(j_bs), f_fo[1]), (np.asarray(j_g), f_fo[2])):
        rel = np.abs(jv - fv) / np.maximum(np.abs(fv), 1.0e-30)
        assert float(rel.max()) < 1.0e-12

    # 2. Full GET_AERO_DATA + FAST_OPTICS parity across clean/polluted/humid/near-zero columns
    dump_out = subprocess.check_output([str(driver), "dump_species", *base_args], text=True)
    ae_spc_names = [line.split()[2].strip() for line in dump_out.splitlines() if line.startswith("AE_SPC ")]

    cells = list(_sample_cells(aero_table).values())
    nz = len(cells)
    n_cols = 2
    dz_cols = np.broadcast_to(np.array([100.0, 250.0, 500.0, 1000.0])[:, None], (nz, n_cols)).copy()
    dens_cols = np.full((nz, n_cols), 1.15, dtype=np.float64)

    mass_cols = np.stack([np.asarray(c.mass) for c in cells], axis=0)[:, None, :, :]
    num_cols = np.stack([np.asarray(c.num) for c in cells], axis=0)[:, None, :]
    srf_cols = np.stack([np.asarray(c.srf) for c in cells], axis=0)[:, None, :]
    mass_cols = np.broadcast_to(mass_cols, (nz, n_cols, aero_table.n_aerospc, 3)).copy()
    num_cols = np.broadcast_to(num_cols, (nz, n_cols, 3)).copy()
    srf_cols = np.broadcast_to(srf_cols, (nz, n_cols, 3)).copy()

    modal_to_idx = {}
    present = np.asarray(aero_table.mode_present, dtype=bool)
    for i in range(aero_table.n_aerospc):
        for m in range(3):
            if present[i, m]:
                modal_to_idx[aero_table.modal_name(i, m).upper()] = (i, m)
    num_map = {"NUMATKN": 0, "NUMACC": 1, "NUMCOR": 2}
    srf_map = {"SRFATKN": 0, "SRFACC": 1, "SRFCOR": 2}
    cgrid_cols = np.zeros((len(ae_spc_names), nz, n_cols), dtype=np.float64)
    for ispc, name in enumerate(ae_spc_names):
        un = name.upper()
        if un in modal_to_idx:
            i, m = modal_to_idx[un]
            cgrid_cols[ispc] = mass_cols[:, :, i, m]
        elif un in num_map:
            cgrid_cols[ispc] = num_cols[:, :, num_map[un]]
        elif un in srf_map:
            cgrid_cols[ispc] = srf_cols[:, :, srf_map[un]]

    gad_in = tmp_path / "gad_in.bin"
    gad_out = tmp_path / "gad_out.bin"
    with gad_in.open("wb") as f:
        f.write(struct.pack("<3i", n_cols, nz, len(ae_spc_names)))
        f.write(dz_cols.astype("<f8").tobytes(order="F"))
        f.write(dens_cols.astype("<f8").tobytes(order="F"))
        f.write(cgrid_cols.astype("<f8").tobytes(order="F"))
    subprocess.check_call([str(driver), "get_aero_data", *base_args, str(gad_in), str(gad_out)])

    with gad_out.open("rb") as f:
        nc, nl, nwl = struct.unpack("<3i", f.read(12))
        def rd(shape):
            n = int(np.prod(shape))
            return np.frombuffer(f.read(8 * n), dtype="<f8").reshape(shape, order="F")
        f_bext = rd((nwl, nl, nc)).transpose(1, 2, 0)
        f_bscat = rd((nwl, nl, nc)).transpose(1, 2, 0)
        rd((nwl, nl, nc))  # gbar
        f_tau = rd((nwl, nl, nc)).transpose(1, 2, 0)
        f_ssa = rd((nwl, nl, nc)).transpose(1, 2, 0)
        f_g = rd((nwl, nl, nc)).transpose(1, 2, 0)
        rd((nwl, nl, nc))  # dtscat_a
        rd((nwl, nl, nc))  # dtabs_a
        f_ext550 = rd((nl, nc))
        f_aod550 = rd((nc,))

    j_out = compute_aero_optics(
        aero_table, optics_table,
        AeroState(jnp.asarray(mass_cols), jnp.asarray(num_cols), jnp.asarray(srf_cols)),
        jnp.asarray(dz_cols),
    )
    # Untouched CMAQ AERO_DATA.F:calcmoments has explicit Real(4) casts -> ~3e-7 floor
    for jv, fv in (
        (np.asarray(j_out.tau_aero), f_tau),
        (np.asarray(j_out.ssa_aero), f_ssa),
        (np.asarray(j_out.g_aero), f_g),
        (np.asarray(j_out.ext_550), f_ext550),
        (np.asarray(j_out.aod_550), f_aod550),
    ):
        rel = np.abs(jv - fv) / np.maximum(np.abs(fv), 1.0e-30)
        assert float(rel.max()) < 1.0e-6


def test_aero_optics_3d_chunked_y_parity_primal_grad_hvp(aero_and_phot_tables):
    """y-chunked + checkpointed `compute_aero_optics_3d` matches unchunked primal, grad, and HVP to roundoff."""
    _, aero_table, _, _, optics_table = aero_and_phot_tables
    samples = list(_sample_cells(aero_table).values())
    nz, ny, nx = 4, 5, 3

    # Spatially distinct (z, y, x) aerosol field across all 4 regimes so edge-padding/slicing bugs are caught
    mass_np = np.zeros((nz, ny, nx, aero_table.n_aerospc, 3), dtype=np.float64)
    num_np = np.zeros((nz, ny, nx, 3), dtype=np.float64)
    srf_np = np.zeros((nz, ny, nx, 3), dtype=np.float64)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                cell = samples[(k + 2 * j + 3 * i) % len(samples)]
                fac = 0.75 + 0.08 * k + 0.05 * j + 0.07 * i
                mass_np[k, j, i] = np.asarray(cell.mass) * fac
                num_np[k, j, i] = np.asarray(cell.num) * fac
                srf_np[k, j, i] = np.asarray(cell.srf) * fac

    zf_1d = np.array([60.0, 220.0, 700.0, 1800.0], dtype=np.float64)
    zf0 = jnp.asarray(
        zf_1d[:, None, None] * (1.0 + 0.02 * np.arange(ny)[None, :, None] + 0.01 * np.arange(nx)[None, None, :]),
        dtype=jnp.float64,
    )
    mass0 = jnp.asarray(mass_np, dtype=jnp.float64)
    num0 = jnp.asarray(num_np, dtype=jnp.float64)
    srf0 = jnp.asarray(srf_np, dtype=jnp.float64)

    wl_w = jnp.linspace(1.0, 2.0, optics_table.n_wl, dtype=jnp.float64)

    def _run_outputs(m, n, s, zf, *, chunk_y, checkpoint_chunks):
        st = AeroState(mass=m, num=n, srf=s)
        return compute_aero_optics_3d(
            aero_table,
            optics_table,
            st,
            zf,
            chunk_y=chunk_y,
            checkpoint_chunks=checkpoint_chunks,
        )

    def _loss(m, n, s, zf, *, chunk_y, checkpoint_chunks):
        out = _run_outputs(m, n, s, zf, chunk_y=chunk_y, checkpoint_chunks=checkpoint_chunks)
        return (
            jnp.sum(out.tau_aero * wl_w)
            + 0.3 * jnp.sum(out.ssa_aero)
            + 0.2 * jnp.sum(out.g_aero)
            + 0.5 * jnp.sum(out.ext_550)
            + 1.5 * jnp.sum(out.aod_550)
        )

    args0 = (mass0, num0, srf0, zf0)
    rng = np.random.default_rng(2026)
    tang0 = tuple(
        jnp.asarray(np.asarray(a) * rng.uniform(-0.05, 0.05, size=a.shape), dtype=jnp.float64)
        for a in args0
    )

    ref_out = jax.jit(lambda m, n, s, z: _run_outputs(m, n, s, z, chunk_y=None, checkpoint_chunks=False))(*args0)
    ref_fn = lambda x: _loss(*x, chunk_y=None, checkpoint_chunks=False)
    ref_grad = jax.jit(jax.grad(ref_fn))(args0)
    ref_hvp = jax.jit(lambda x, v: jax.jvp(jax.grad(ref_fn), (x,), (v,))[1])(args0, tang0)

    # Exact divisor (1), non-divisor edge-padded (2, 3), and unchunked checkpointed (None)
    for cy in (1, 2, 3, None):
        chk_out = jax.jit(lambda m, n, s, z, _cy=cy: _run_outputs(m, n, s, z, chunk_y=_cy, checkpoint_chunks=True))(*args0)
        for field in ("tau_aero", "ssa_aero", "g_aero", "ext_550", "aod_550"):
            np.testing.assert_allclose(
                np.asarray(getattr(chk_out, field)),
                np.asarray(getattr(ref_out, field)),
                rtol=1.0e-13,
                atol=1.0e-15,
            )

        chk_fn = lambda x, _cy=cy: _loss(*x, chunk_y=_cy, checkpoint_chunks=True)
        chk_grad = jax.jit(jax.grad(chk_fn))(args0)
        chk_hvp = jax.jit(lambda x, v, _fn=chk_fn: jax.jvp(jax.grad(_fn), (x,), (v,))[1])(args0, tang0)

        for g_c, g_r in zip(chk_grad, ref_grad):
            assert bool(jnp.all(jnp.isfinite(g_c)))
            np.testing.assert_allclose(np.asarray(g_c), np.asarray(g_r), rtol=1.0e-12, atol=1.0e-13)
        for h_c, h_r in zip(chk_hvp, ref_hvp):
            assert bool(jnp.all(jnp.isfinite(h_c)))
            np.testing.assert_allclose(np.asarray(h_c), np.asarray(h_r), rtol=1.0e-12, atol=1.0e-13)

    with pytest.raises(ValueError, match="chunk_y must be a positive integer"):
        compute_aero_optics_3d(aero_table, optics_table, AeroState(mass=mass0, num=num0, srf=srf0), zf0, chunk_y=0)
