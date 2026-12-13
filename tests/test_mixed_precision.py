"""Verification suite for Phase 4 operator-stratified mixed precision (`precision="mixed"`).

Checks:
  1. Safeguard #1 — Tier-1 `float32` `jax.grad` NaN-freedom at underflow/zero-norm
     edge cases across all 5 Tier-1 modules (`vdiff` with `CTM_SFC_HONO` at
     `NO2 = 1e-25`, `hdiff` at zero wind deformation `sq = 0`, `zadv` at zero
     vertical flux, `hadv` well-mixed & gradients, and `grav_setl`).
  2. Coupled 3D `step_3d(..., precision="mixed")` vs. `precision="fp64"` (both
     `"sequential"` and `"strang"`, with gas + NR + AE7 aerosol + `grav_setl` +
     `sfc_hono`):
       - Exact Tier-1 (`float32`) / Tier-3 (`float64`) output dtypes.
       - Forward parity (`O3`, `NO2`, `PM2.5` rel diff `< 1e-3`).
       - Physics invariants under `precision="mixed"`: well-mixed uniformity and
         3D mass conservation.
  3. 1st-order AD parity (`jax.jvp` DDM & `jax.grad` Adjoint) of `run_3d_hour`
     under `precision="mixed"` vs. `precision="fp64"`.
  4. Disk checkpointing (`run_hourly_adjoint`) under `precision="mixed"`:
       - Tier-1 `conc`/`nr_conc`/`aero` saved on disk in `float32` (~50% smaller)
         while Tier-3 `ddep`/`wdep`/`abflux` stay `float64`.
       - `checkpoint_meta.json` records `"precision": "mixed"`, resumes cleanly,
         and raises `ValueError` on `"fp64"` mismatch.
  5. Safeguard #2 — CLI `scripts/run_12se1_gpu.py`:
       - `--precision mixed` parses and records `"precision": "mixed"` in both
         `checkpoint_meta.json` and `run_summary.json`.
       - Prints a `WARNING:` when `--precision mixed` is combined with 2nd-order
         `--mode hvp` or `--mode hddm`.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map, compute_pm25
from cmaq_jax.aero_data import N_MODE, AeroState, load_aero_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    State3D,
    _load_state3d_npz,
    _save_state3d_npz_atomic,
    cast_state3d_for_precision,
    run_3d_hour,
    run_hourly_adjoint,
    step_3d,
)
from cmaq_jax.grav_setl import grav_setl_3d_step
from cmaq_jax.hadv import hadv_coupled_step
from cmaq_jax.hdiff import compute_hdiff_coeffs, compute_wind_deformation, hdiff_coupled_step
from cmaq_jax.photolysis import midday_photolysis_rates
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.stage import AbfluxState
from cmaq_jax.state import ColumnMet, ColumnState
from cmaq_jax.vdiff import vdiff_step
from cmaq_jax.zadv import zadv_coupled_step

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cb6_setup():
    jax.config.update("jax_enable_x64", True)
    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    midday_rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    return model, aero_map, midday_rj


def _make_vertical_grid(nz: int):
    dzh = np.geomspace(80.0, 400.0, nz).astype(np.float64)
    zf = np.cumsum(dzh)
    zf_bot = np.concatenate([[0.0], zf[:-1]])
    zh = 0.5 * (zf_bot + zf)
    x3face = 1.0 - np.concatenate([[0.0], zf]) / zf[-1]
    return zf, zh, dzh, x3face


def _make_closed_overturning_winds(nz: int, ny: int, nx: int, dzh: np.ndarray):
    w = dzh / np.sum(dzh)
    z_lin = np.linspace(1.0, -1.0, nz, dtype=np.float64)
    f_z = z_lin - np.sum(w * z_lin)
    f_z = f_z / np.max(np.abs(f_z))
    z_quad = z_lin ** 2
    g_z = z_quad - np.sum(w * z_quad)
    g_z = g_z - (np.sum(w * g_z * f_z) / np.sum(w * f_z * f_z)) * f_z
    g_z = g_z / np.max(np.abs(g_z))

    x_faces = np.linspace(0.0, np.pi, nx + 1, dtype=np.float64)
    y_faces = np.linspace(0.0, np.pi, ny + 1, dtype=np.float64)
    u = np.broadcast_to(3.0 * f_z[:, None, None] * np.sin(x_faces)[None, None, :], (nz, ny, nx + 1)).copy()
    v = np.broadcast_to(2.0 * g_z[:, None, None] * np.sin(y_faces)[None, :, None], (nz, ny + 1, nx)).copy()
    u[:, :, 0] = 0.0
    u[:, :, -1] = 0.0
    v[:, 0, :] = 0.0
    v[:, -1, :] = 0.0
    return u, v


def _make_coupled_3d_case(model: CB6r5Model, aero_map, midday_rj, *, nz=3, ny=3, nx=3):
    zf, zh, dzh, x3face = _make_vertical_grid(nz)
    u, v = _make_closed_overturning_winds(nz, ny, nx, dzh)
    grid = Grid3D(
        dx1=12_000.0,
        dx2=12_000.0,
        x3face=jnp.asarray(x3face, dtype=jnp.float64),
        purb=jnp.full((ny, nx), 35.0, dtype=jnp.float64),
    )

    n_spc = model.mech.n_species
    n_nr = aero_map.n_nr
    n_aero = aero_map.aero_table.n_aerospc
    spc = model.mech.species_index

    base_conc = np.asarray(
        model.make_conc(
            {
                "O3": 0.045,
                "NO": 0.008,
                "NO2": 0.015,
                "HNO3": 0.002,
                "HONO": 0.0005,
                "SO2": 0.004,
                "ISOP": 0.002,
                "CO": 0.25,
            }
        ),
        dtype=np.float64,
    )
    conc = np.broadcast_to(base_conc, (nz, ny, nx, n_spc)).copy()
    # Add realistic spatial variation
    conc[0, 1, 1, spc["NO2"]] *= 1.8
    conc[0, 1, 1, spc["O3"]] *= 0.85

    nr_conc = np.full((nz, ny, nx, n_nr), 1.0e-4, dtype=np.float64)
    if "NH3" in aero_map.nr_index:
        nr_conc[:, :, :, aero_map.nr_index["NH3"]] = 0.005

    aero_mass = np.full((nz, ny, nx, n_aero, N_MODE), 1.0e-5, dtype=np.float64)
    aero_idx = {s.upper(): i for i, s in enumerate(aero_map.aero_table.species)}
    for name, val in (("ASO4", 3.5), ("ANO3", 1.2), ("ANH4", 1.4), ("AEC", 0.5), ("APOC", 1.8)):
        if name in aero_idx:
            aero_mass[:, :, :, aero_idx[name], 1] = val
            aero_mass[:, :, :, aero_idx[name], 0] = 0.1 * val
    aero_num = np.broadcast_to(np.array([2.0e9, 4.0e9, 2.0e6]), (nz, ny, nx, N_MODE)).copy()
    aero_srf = np.broadcast_to(np.array([3.0e-5, 2.5e-4, 1.5e-5]), (nz, ny, nx, N_MODE)).copy()
    aero = AeroState(
        mass=jnp.asarray(aero_mass, dtype=jnp.float64),
        num=jnp.asarray(aero_num, dtype=jnp.float64),
        srf=jnp.asarray(aero_srf, dtype=jnp.float64),
    )

    state0 = State3D(
        conc=jnp.asarray(conc, dtype=jnp.float64),
        ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        xy_first=jnp.ones((nz,), dtype=jnp.bool_),
        aero=aero,
        nr_conc=jnp.asarray(nr_conc, dtype=jnp.float64),
        aero_ddep=AeroState(
            mass=jnp.zeros((ny, nx, n_aero, N_MODE), dtype=jnp.float64),
            num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
            srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
        ),
        nr_ddep=jnp.zeros((ny, nx, n_nr), dtype=jnp.float64),
    )

    temp = np.broadcast_to(np.linspace(298.0, 286.0, nz)[:, None, None], (nz, ny, nx)).copy()
    pres = np.broadcast_to(np.linspace(1.0, 0.88, nz)[:, None, None], (nz, ny, nx)).copy()
    h2o = np.full((nz, ny, nx), 1.5e4, dtype=np.float64)
    rhoj = np.full((nz, ny, nx), 1.18 * zf[-1], dtype=np.float64)
    zf_3d = np.broadcast_to(zf[:, None, None], (nz, ny, nx)).copy()
    zh_3d = np.broadcast_to(zh[:, None, None], (nz, ny, nx)).copy()
    kz = np.broadcast_to(np.linspace(12.0, 2.0, nz)[:, None, None], (nz, ny, nx)).copy()
    vd = np.full((ny, nx, n_spc), 1.0e-3, dtype=np.float64)
    vd[:, :, spc["O3"]] = 6.0e-3
    vd[:, :, spc["HNO3"]] = 2.0e-2
    emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    emis[:, :, spc["NO"]] = 1.5e-6
    emis[:, :, spc["NO2"]] = 3.0e-7
    emis[:, :, spc["SO2"]] = 2.0e-7

    rj_3d = np.broadcast_to(np.asarray(midday_rj)[None, None, None, :], (nz, ny, nx, len(midday_rj))).copy()
    het_3d = np.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=np.float64)

    met = Met3D(
        u=jnp.asarray(u, dtype=jnp.float64),
        v=jnp.asarray(v, dtype=jnp.float64),
        rhoj=jnp.asarray(rhoj, dtype=jnp.float64),
        bcon=None,
        zf=jnp.asarray(zf_3d, dtype=jnp.float64),
        zh=jnp.asarray(zh_3d, dtype=jnp.float64),
        kz=jnp.asarray(kz, dtype=jnp.float64),
        pbl=jnp.full((ny, nx), 600.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -5.0, dtype=jnp.float64),
        convct=jnp.ones((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
        temp=jnp.asarray(temp, dtype=jnp.float64),
        pres=jnp.asarray(pres, dtype=jnp.float64),
        h2o=jnp.asarray(h2o, dtype=jnp.float64),
        rj=jnp.asarray(rj_3d, dtype=jnp.float64),
        het=jnp.asarray(het_3d, dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.asarray(vd, dtype=jnp.float64),
        emis=jnp.asarray(emis, dtype=jnp.float64),
        lai=jnp.full((ny, nx), 2.5, dtype=jnp.float64),
    )
    return state0, met, grid


# ---------------------------------------------------------------------------
# 1. Safeguard #1: Tier-1 float32 jax.grad NaN-freedom at underflow/zero edges
# ---------------------------------------------------------------------------
def test_tier1_float32_grad_nan_freedom_edge_cases() -> None:
    """Every Tier-1 operator produces finite float32 jax.grad even at 1e-25 / zero-norm edges."""
    jax.config.update("jax_enable_x64", True)

    # 1a. vdiff_step with CTM_SFC_HONO at near-zero NO2 = 1e-25 (where (1e-30)^2 would underflow to 0/0 in fp32)
    nz, n_spc = 4, 4
    zf, zh, _, x3face = _make_vertical_grid(nz)
    conc_v = jnp.full((nz, n_spc), 1.0e-25, dtype=jnp.float32)
    conc_v = conc_v.at[1:, 0].set(1.0e-3)
    ddep_v = jnp.zeros((n_spc,), dtype=jnp.float64)
    col_met = ColumnMet(
        zf=jnp.asarray(zf, dtype=jnp.float32),
        zh=jnp.asarray(zh, dtype=jnp.float32),
        kz=jnp.full((nz,), 5.0, dtype=jnp.float32),
        pbl=jnp.asarray(400.0, dtype=jnp.float32),
        hol=jnp.asarray(-2.0, dtype=jnp.float32),
        convct=jnp.asarray(True),
        lcbl=jnp.asarray(2, dtype=jnp.int32),
        temp=jnp.full((nz,), 295.0, dtype=jnp.float32),
        pres=jnp.full((nz,), 0.98, dtype=jnp.float32),
        h2o=jnp.full((nz,), 1.2e4, dtype=jnp.float32),
        rj=jnp.zeros((nz, 1), dtype=jnp.float32),
        het=jnp.zeros((nz, 1), dtype=jnp.float32),
        seawater=jnp.zeros((nz,), dtype=jnp.float32),
        lsunlight=jnp.ones((nz,), dtype=jnp.bool_),
        vd=jnp.array([0.005, 0.002, 0.02, 0.001], dtype=jnp.float32),
        emis=jnp.array([1.0e-7, 0.0, 0.0, 0.0], dtype=jnp.float32),
    )

    def _vdiff_loss(c_in):
        out = vdiff_step(
            ColumnState(conc=c_in, ddep=ddep_v),
            col_met,
            jnp.asarray(300.0, dtype=jnp.float32),
            n_substeps=4,
            sfc_hono_indices=(0, 1, 2),
            sfc_hono_lai=jnp.asarray(2.0, dtype=jnp.float32),
            sfc_hono_purb=jnp.asarray(50.0, dtype=jnp.float32),
        )
        assert out.conc.dtype == jnp.float32
        assert out.ddep.dtype == jnp.float64
        return jnp.sum(jnp.asarray(out.conc, dtype=jnp.float64)) + jnp.sum(out.ddep)

    g_vdiff = jax.grad(_vdiff_loss)(conc_v)
    assert g_vdiff.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(g_vdiff)))

    # 1b. hdiff compute_wind_deformation + hdiff_coupled_step at identically zero wind (sq == 0)
    ny, nx = 4, 4
    rhoj_f32 = jnp.full((nz, ny, nx), 1200.0, dtype=jnp.float32)
    q_f32 = jnp.linspace(0.5, 2.0, nz * ny * nx * 2, dtype=jnp.float32).reshape((nz, ny, nx, 2))
    u_zero = jnp.zeros((nz, ny, nx + 1), dtype=jnp.float32)
    v_zero = jnp.zeros((nz, ny + 1, nx), dtype=jnp.float32)

    def _hdiff_loss(u_in, v_in, q_in):
        deform = compute_wind_deformation(u_in, v_in, rhoj_f32, 12_000.0, 12_000.0)
        k11, k22, dt_cfl = compute_hdiff_coeffs(deform, 12_000.0, 12_000.0)
        q_out = hdiff_coupled_step(
            q_in, rhoj_f32, k11, k22, 12_000.0, 12_000.0,
            jnp.asarray(300.0, dtype=jnp.float32), dt_cfl=dt_cfl, n_substeps=2,
        )
        assert q_out.dtype == jnp.float32
        return jnp.sum(jnp.asarray(q_out, dtype=jnp.float64))

    g_u, g_v, g_q = jax.grad(_hdiff_loss, argnums=(0, 1, 2))(u_zero, v_zero, q_f32)
    for g in (g_u, g_v, g_q):
        assert g.dtype == jnp.float32
        assert np.all(np.isfinite(np.asarray(g)))

    # 1c. zadv_coupled_step with zero vertical divergence (f_ppm_up/dn == 0 edge)
    def _zadv_loss(q_in, rj_in):
        q_out, rj_out, _ = zadv_coupled_step(
            q_in, rj_in, rj_in, jnp.asarray(300.0, dtype=jnp.float32), x3face=x3face
        )
        assert q_out.dtype == jnp.float32
        assert rj_out.dtype == jnp.float32
        return jnp.sum(jnp.asarray(q_out ** 2, dtype=jnp.float64))

    g_zq, g_zr = jax.grad(_zadv_loss, argnums=(0, 1))(q_f32, rhoj_f32)
    assert g_zq.dtype == jnp.float32 and np.all(np.isfinite(np.asarray(g_zq)))
    assert g_zr.dtype == jnp.float32 and np.all(np.isfinite(np.asarray(g_zr)))

    # 1d. hadv_coupled_step in float32
    u_pos = jnp.full((nz, ny, nx + 1), 3.0, dtype=jnp.float32).at[:, :, 0].set(0.0).at[:, :, -1].set(0.0)
    v_pos = jnp.full((nz, ny + 1, nx), -2.0, dtype=jnp.float32).at[:, 0, :].set(0.0).at[:, -1, :].set(0.0)

    def _hadv_loss(q_in):
        q_out, rj_out, _ = hadv_coupled_step(
            q_in, rhoj_f32, u_pos, v_pos, 12_000.0, 12_000.0,
            jnp.asarray(300.0, dtype=jnp.float32), n_substeps=2,
        )
        assert q_out.dtype == jnp.float32
        assert rj_out.dtype == jnp.float32
        return jnp.sum(jnp.asarray(q_out, dtype=jnp.float64))

    g_hq = jax.grad(_hadv_loss)(q_f32)
    assert g_hq.dtype == jnp.float32 and np.all(np.isfinite(np.asarray(g_hq)))

    # 1e. grav_setl_3d_step in float32
    aero_table = load_aero_table()
    ae_mass = jnp.full((nz, ny, nx, aero_table.n_aerospc, N_MODE), 1.0e-5, dtype=jnp.float32)
    ae_mass = ae_mass.at[:, :, :, 0, 1].set(2.5).at[:, :, :, 0, 2].set(5.0)
    ae_f32 = AeroState(
        mass=ae_mass,
        num=jnp.broadcast_to(jnp.array([1.0e9, 3.0e9, 5.0e6], dtype=jnp.float32), (nz, ny, nx, N_MODE)),
        srf=jnp.broadcast_to(jnp.array([2.0e-5, 2.0e-4, 3.0e-5], dtype=jnp.float32), (nz, ny, nx, N_MODE)),
    )
    t_f32 = jnp.full((nz, ny, nx), 295.0, dtype=jnp.float32)
    p_f32 = jnp.full((nz, ny, nx), 0.98, dtype=jnp.float32)
    zf_f32 = jnp.broadcast_to(jnp.asarray(zf, dtype=jnp.float32)[:, None, None], (nz, ny, nx))

    def _grav_loss(mass_in):
        ae_out = grav_setl_3d_step(
            aero_table,
            AeroState(mass=mass_in, num=ae_f32.num, srf=ae_f32.srf),
            t_f32, p_f32, zf_f32,
            jnp.asarray(300.0, dtype=jnp.float32),
            n_substeps=2,
        )
        assert ae_out.mass.dtype == jnp.float32
        return jnp.sum(jnp.asarray(ae_out.mass, dtype=jnp.float64))

    g_grav = jax.grad(_grav_loss)(ae_f32.mass)
    assert g_grav.dtype == jnp.float32 and np.all(np.isfinite(np.asarray(g_grav)))


# ---------------------------------------------------------------------------
# 2. Coupled 3D step_3d fp64 vs. mixed parity + dtypes + physics invariants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("splitting", ["sequential", "strang"])
def test_step_3d_mixed_precision_parity_and_dtypes(cb6_setup, splitting: str) -> None:
    """`step_3d(..., precision='mixed')` preserves Tier-1/Tier-3 dtypes and matches fp64."""
    model, aero_map, midday_rj = cb6_setup
    state0, met, grid = _make_coupled_3d_case(model, aero_map, midday_rj)
    spc = model.mech.species_index
    common = dict(
        splitting=splitting,
        ros3_config=ROS3Config(rtol=1.0e-3, atol=1.0e-9, max_steps=64),
        sparse_pattern=model.sparse_lu,
        aero_map=aero_map,
        enable_aero=True,
        enable_grav_setl=True,
        enable_sfc_hono=True,
        no2_idx=spc["NO2"],
        hono_idx=spc["HONO"],
        hno3_idx=spc["HNO3"],
    )

    out64 = step_3d(model.rtab, model.ktab, state0, met, grid, 300.0, precision="fp64", **common)
    out_mix = step_3d(model.rtab, model.ktab, state0, met, grid, 300.0, precision="mixed", **common)

    # Exact dtype stratification
    assert out64.conc.dtype == jnp.float64
    assert out64.nr_conc.dtype == jnp.float64
    assert out64.aero.mass.dtype == jnp.float64
    assert out64.ddep.dtype == jnp.float64

    assert out_mix.conc.dtype == jnp.float32
    assert out_mix.nr_conc.dtype == jnp.float32
    assert out_mix.aero.mass.dtype == jnp.float32
    assert out_mix.aero.num.dtype == jnp.float32
    assert out_mix.aero.srf.dtype == jnp.float32
    # Tier-3 accumulators remain float64
    assert out_mix.ddep.dtype == jnp.float64
    assert out_mix.nr_ddep.dtype == jnp.float64
    assert out_mix.aero_ddep.mass.dtype == jnp.float64

    # Forward accuracy vs fp64
    for name in ("O3", "NO2", "SO2"):
        idx = spc[name]
        ref = np.asarray(out64.conc[..., idx], dtype=np.float64)
        mix = np.asarray(out_mix.conc[..., idx], dtype=np.float64)
        rel = np.max(np.abs(mix - ref)) / max(np.max(np.abs(ref)), 1.0e-12)
        assert rel < 1.0e-3, f"{splitting} {name} rel diff {rel:.3e} >= 1e-3"

    pm64 = np.asarray(compute_pm25(aero_map.aero_table, out64.aero), dtype=np.float64)
    pm_mix = np.asarray(compute_pm25(aero_map.aero_table, out_mix.aero), dtype=np.float64)
    rel_pm = np.max(np.abs(pm_mix - pm64)) / max(np.max(np.abs(pm64)), 1.0e-12)
    assert rel_pm < 1.0e-3, f"{splitting} PM2.5 rel diff {rel_pm:.3e} >= 1e-3"


def test_mixed_precision_well_mixed_and_mass_conservation(cb6_setup) -> None:
    """Inert uniform tracer stays uniform and total mass is conserved under `precision='mixed'`."""
    model, _, midday_rj = cb6_setup
    nz, ny, nx = 3, 3, 3
    zf, zh, dzh, x3face = _make_vertical_grid(nz)
    u, v = _make_closed_overturning_winds(nz, ny, nx, dzh)
    grid = Grid3D(dx1=12_000.0, dx2=12_000.0, x3face=jnp.asarray(x3face, dtype=jnp.float64))

    n_spc = model.mech.n_species
    co_idx = model.mech.species_index["CO"]
    # Uniform inert CO (zero photolysis, zero emissions, zero dry deposition, no reactive species)
    conc0 = np.zeros((nz, ny, nx, n_spc), dtype=np.float64)
    conc0[..., co_idx] = 0.25
    state0 = State3D(
        conc=jnp.asarray(conc0, dtype=jnp.float64),
        ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        xy_first=jnp.ones((nz,), dtype=jnp.bool_),
    )
    rhoj = np.full((nz, ny, nx), 1.18 * zf[-1], dtype=np.float64)
    met = Met3D(
        u=jnp.asarray(u), v=jnp.asarray(v), rhoj=jnp.asarray(rhoj), bcon=None,
        zf=jnp.broadcast_to(jnp.asarray(zf)[:, None, None], (nz, ny, nx)),
        zh=jnp.broadcast_to(jnp.asarray(zh)[:, None, None], (nz, ny, nx)),
        kz=jnp.full((nz, ny, nx), 8.0),
        pbl=jnp.full((ny, nx), 400.0), hol=jnp.full((ny, nx), -3.0),
        convct=jnp.ones((ny, nx), dtype=jnp.bool_), lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
        temp=jnp.full((nz, ny, nx), 295.0), pres=jnp.full((nz, ny, nx), 0.95),
        h2o=jnp.full((nz, ny, nx), 1.0e4),
        rj=jnp.zeros((nz, ny, nx, len(midday_rj))),
        het=jnp.zeros((nz, ny, nx, len(model.mech.hetero))),
        seawater=jnp.zeros((nz, ny, nx)),
        lsunlight=jnp.zeros((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, n_spc)),
        emis=jnp.zeros((ny, nx, n_spc)),
    )

    out_unif = step_3d(
        model.rtab, model.ktab, state0, met, grid, 300.0,
        sparse_pattern=model.sparse_lu, precision="mixed",
    )
    assert out_unif.conc.dtype == jnp.float32
    co_out = np.asarray(out_unif.conc[..., co_idx], dtype=np.float64)
    np.testing.assert_allclose(co_out, 0.25, rtol=1.0e-5, atol=1.0e-6)

    # Non-uniform inert CO blob: total vertical-weighted mass sum(ds * rhoj * conc) conserved
    conc_blob = conc0.copy()
    conc_blob[0, 1, 1, co_idx] = 1.5
    conc_blob[2, 0, 2, co_idx] = 0.8
    state_blob = dataclasses.replace(state0, conc=jnp.asarray(conc_blob, dtype=jnp.float64))
    out_blob = step_3d(
        model.rtab, model.ktab, state_blob, met, grid, 300.0,
        sparse_pattern=model.sparse_lu, precision="mixed",
    )
    ds = (x3face[:-1] - x3face[1:])[:, None, None]
    mass_before = float(np.sum(ds * rhoj * conc_blob[..., co_idx]))
    mass_after = float(np.sum(ds * rhoj * np.asarray(out_blob.conc[..., co_idx], dtype=np.float64)))
    assert abs(mass_after - mass_before) / mass_before < 1.0e-5


# ---------------------------------------------------------------------------
# 3. 1st-order AD parity (DDM jax.jvp + Adjoint jax.grad) in precision="mixed"
# ---------------------------------------------------------------------------
def test_run_3d_hour_mixed_precision_ddm_and_adjoint_parity(cb6_setup) -> None:
    """1st-order DDM (`jax.jvp`) and Adjoint (`jax.grad`) under `mixed` match `fp64`."""
    model, aero_map, midday_rj = cb6_setup
    state0, met, grid = _make_coupled_3d_case(model, aero_map, midday_rj, nz=3, ny=2, nx=2)
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    no_idx = spc["NO"]

    def _loss_for_precision(scale_no: jax.Array, precision: str) -> jax.Array:
        met_s = dataclasses.replace(met, emis=met.emis.at[..., no_idx].multiply(scale_no))
        st_in = cast_state3d_for_precision(state0, precision)
        hr = run_3d_hour(
            model.rtab, model.ktab, st_in, met_s, grid,
            n_steps=2, dt_sec=300.0,
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=4, hadv_n_substeps=2, hdiff_n_substeps=2,
            aero_map=aero_map, enable_aero=True,
            enable_grav_setl=True, grav_setl_n_substeps=2,
            precision=precision,
        )
        return jnp.mean(jnp.asarray(hr.aconc[0, :, :, o3_idx], dtype=jnp.float64)) * 1.0e3

    u0 = jnp.asarray(1.0, dtype=jnp.float64)
    v64, g64 = jax.value_and_grad(lambda s: _loss_for_precision(s, "fp64"))(u0)
    vmix, gmix = jax.value_and_grad(lambda s: _loss_for_precision(s, "mixed"))(u0)
    _, jvp_mix = jax.jvp(lambda s: _loss_for_precision(s, "mixed"), (u0,), (jnp.asarray(1.0, dtype=jnp.float64),))

    assert np.isfinite(float(gmix)) and np.isfinite(float(jvp_mix))
    # Forward-over-reverse (jvp vs grad) self-consistency in mixed precision
    np.testing.assert_allclose(float(jvp_mix), float(gmix), rtol=1.0e-5, atol=1.0e-7)
    # Mixed precision gradient parity against fp64 reference
    np.testing.assert_allclose(float(vmix), float(v64), rtol=1.0e-4)
    np.testing.assert_allclose(float(gmix), float(g64), rtol=1.0e-3)


# ---------------------------------------------------------------------------
# 4. Mixed-precision disk checkpointing & metadata mismatch guard
# ---------------------------------------------------------------------------
def test_mixed_precision_checkpoint_dtypes_and_mismatch_guard(tmp_path: Path) -> None:
    """Mixed checkpoints store Tier-1 `float32` / Tier-3 `float64` and enforce `precision` metadata."""
    jax.config.update("jax_enable_x64", True)
    nz, ny, nx, n_spc, n_nr, n_aero = 2, 2, 2, 3, 1, 2
    state64 = State3D(
        conc=jnp.full((nz, ny, nx, n_spc), 0.1, dtype=jnp.float64),
        ddep=jnp.full((ny, nx, n_spc), 0.01, dtype=jnp.float64),
        xy_first=jnp.array([True, False], dtype=jnp.bool_),
        aero=AeroState(
            mass=jnp.full((nz, ny, nx, n_aero, N_MODE), 2.0, dtype=jnp.float64),
            num=jnp.full((nz, ny, nx, N_MODE), 1.0e9, dtype=jnp.float64),
            srf=jnp.full((nz, ny, nx, N_MODE), 1.0e-4, dtype=jnp.float64),
        ),
        nr_conc=jnp.full((nz, ny, nx, n_nr), 0.02, dtype=jnp.float64),
        aero_ddep=AeroState(
            mass=jnp.zeros((ny, nx, n_aero, N_MODE), dtype=jnp.float64),
            num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
            srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
        ),
        nr_ddep=jnp.zeros((ny, nx, n_nr), dtype=jnp.float64),
        wdep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        abflux_state=AbfluxState(
            gamma1=jnp.full((ny, nx), 20.0, dtype=jnp.float64),
            gamma2=jnp.full((ny, nx), 10.0, dtype=jnp.float64),
            nh3_bidi_emis=jnp.zeros((ny, nx), dtype=jnp.float64),
            nh3_bidi_emis_ag=jnp.zeros((ny, nx), dtype=jnp.float64),
            nh3_bidi_emis_bio=jnp.zeros((ny, nx), dtype=jnp.float64),
        ),
    )
    state_mix = cast_state3d_for_precision(state64, "mixed")

    # Round-trip save/load preserves float32 Tier-1 and float64 Tier-3
    p_npz = tmp_path / "state_mix.npz"
    _save_state3d_npz_atomic(p_npz, state_mix)
    with np.load(p_npz) as raw:
        assert raw["conc"].dtype == np.float32
        assert raw["nr_conc"].dtype == np.float32
        assert raw["aero_mass"].dtype == np.float32
        assert raw["ddep"].dtype == np.float64
        assert raw["wdep"].dtype == np.float64
        assert raw["abflux_gamma1"].dtype == np.float64

    loaded = _load_state3d_npz(p_npz, to_device=True)
    assert loaded.conc.dtype == jnp.float32
    assert loaded.aero.mass.dtype == jnp.float32
    assert loaded.ddep.dtype == jnp.float64
    assert loaded.abflux_state.gamma1.dtype == jnp.float64

    # run_hourly_adjoint with precision="mixed" metadata + resume + mismatch rejection
    from cmaq_jax.driver_3d import HourlyStepOutput

    def _hour_step(st: State3D, u: jax.Array) -> HourlyStepOutput:
        u32 = jnp.asarray(u, dtype=st.conc.dtype)
        c_next = st.conc * (jnp.asarray(0.95, dtype=st.conc.dtype) + jnp.asarray(0.05, dtype=st.conc.dtype) * u32)
        ddep_next = st.ddep + jnp.asarray(0.01, dtype=jnp.float64) * jnp.asarray(u, dtype=jnp.float64)
        st_end = dataclasses.replace(st, conc=c_next, ddep=ddep_next)
        return HourlyStepOutput(
            state_end=st_end, aconc=c_next, nr_aconc=st.nr_conc, aero_aconc=st.aero,
            ddep_hour=ddep_next - st.ddep, nr_ddep_hour=None, aero_ddep_hour=None,
        )

    def _loss_fn(out: HourlyStepOutput, _aux) -> jax.Array:
        return jnp.sum(jnp.asarray(out.aconc, dtype=jnp.float64)) + jnp.sum(out.ddep_hour)

    ckpt_dir = tmp_path / "adj_mixed"
    controls = [jnp.asarray(1.0, dtype=jnp.float64), jnp.asarray(1.0, dtype=jnp.float64)]
    res = run_hourly_adjoint(
        _hour_step, state_mix, controls, 2,
        hour_loss_fn=_loss_fn,
        checkpoint_dir=ckpt_dir,
        checkpoint_meta={"precision": "mixed", "mech": "cb6r5_ae7_aq"},
    )
    meta_on_disk = json.loads((ckpt_dir / "checkpoint_meta.json").read_text())
    assert meta_on_disk["precision"] == "mixed"
    assert res.state0_grad.conc.dtype == jnp.float32
    assert res.state0_grad.ddep.dtype == jnp.float64
    with np.load(ckpt_dir / "fwd_state_h0001.npz") as f1:
        assert f1["conc"].dtype == np.float32
        assert f1["ddep"].dtype == np.float64

    # Mismatched precision on resume must raise ValueError
    with pytest.raises(ValueError, match="precision"):
        run_hourly_adjoint(
            _hour_step, state64, controls, 2,
            hour_loss_fn=_loss_fn,
            checkpoint_dir=ckpt_dir,
            resume=True,
            checkpoint_meta={"precision": "fp64", "mech": "cb6r5_ae7_aq"},
        )


# ---------------------------------------------------------------------------
# 5. Safeguard #2: CLI precision flag, metadata/summary recording, 2nd-order warning
# ---------------------------------------------------------------------------
def test_cli_precision_flags_metadata_and_second_order_warning(
    cb6_setup, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`run_12se1_gpu.py` records `precision` in summary & checkpoint_meta and warns on mixed hvp/hddm."""
    runner_mod = _load_script_module("run_12se1_gpu_p4_test", "scripts/run_12se1_gpu.py")

    # Parser defaults & choices
    p_run = runner_mod.build_arg_parser()
    assert p_run.parse_args([]).precision == "fp64"
    assert p_run.parse_args(["--precision", "mixed"]).precision == "mixed"

    # Build a tiny 1-hour synthetic bundle and run runner_mod.main() in forward + hvp mixed mode
    from cmaq_jax.io_cmaq import save_grid_bundle, save_hourly_met_bundle, save_init_state_bundle

    model, aero_map, midday_rj = cb6_setup
    state0, met, grid = _make_coupled_3d_case(model, aero_map, midday_rj, nz=3, ny=2, nx=2)
    bundle_dir = tmp_path / "mini_bundle"
    (bundle_dir / "hourly").mkdir(parents=True, exist_ok=True)
    save_grid_bundle(bundle_dir / "grid.npz", grid, mech_name="cb6r5_ae7_aq")
    save_init_state_bundle(bundle_dir / "init_state.npz", state0)
    save_hourly_met_bundle(bundle_dir / "hourly" / "hour_0000.npz", met)
    save_hourly_met_bundle(bundle_dir / "hourly" / "hour_0001.npz", met)

    # Forward run with precision=mixed and save_forward_checkpoints
    fwd_out = tmp_path / "out_fwd"
    fwd_ckpt = tmp_path / "fwd_ckpt"
    fwd_cfg = tmp_path / "run_fwd_mixed.json"
    fwd_cfg.write_text(
        json.dumps(
            {
                "bundle_dir": str(bundle_dir),
                "output_dir": str(fwd_out),
                "mode": "forward",
                "precision": "mixed",
                "hours": 1,
                "steps_per_hour": 1,
                "dt_sec": 60,
                "aero": False,
                "checkpoint_chunks": False,
                "checkpoint_operators": False,
                "prefetch": False,
                "save_forward_checkpoints": str(fwd_ckpt),
            }
        ),
        encoding="utf-8",
    )
    summary_fwd = runner_mod.main([str(fwd_cfg)])
    assert summary_fwd["precision"] == "mixed"
    summary_disk = json.loads((fwd_out / "run_summary.json").read_text())
    assert summary_disk["precision"] == "mixed"
    ckpt_meta_disk = json.loads((fwd_ckpt / "checkpoint_meta.json").read_text())
    assert ckpt_meta_disk["precision"] == "mixed"
    with np.load(fwd_ckpt / "fwd_state_h0001.npz") as f1:
        assert f1["conc"].dtype == np.float32
        assert f1["ddep"].dtype == np.float64

    # 2nd-order HDDM run with precision=mixed emits explicit warning and records precision
    capsys.readouterr()
    hddm_out = tmp_path / "out_hddm"
    hddm_cfg = tmp_path / "run_hddm_mixed.json"
    hddm_cfg.write_text(
        json.dumps(
            {
                "bundle_dir": str(bundle_dir),
                "output_dir": str(hddm_out),
                "mode": "hddm",
                "precision": "mixed",
                "hours": 1,
                "steps_per_hour": 1,
                "dt_sec": 60,
                "vdiff_n_substeps": 2,
                "hadv_n_substeps": 1,
                "hdiff_n_substeps": 1,
                "ctrl_species": "NO",
                "objective": "o3",
                "aero": False,
                "checkpoint_chunks": False,
                "checkpoint_operators": False,
                "prefetch": False,
            }
        ),
        encoding="utf-8",
    )
    summary_hddm = runner_mod.main([str(hddm_cfg)])
    captured = capsys.readouterr().out
    assert "WARNING:" in captured and "--precision mixed" in captured and "hddm" in captured
    assert summary_hddm["precision"] == "mixed"
    assert np.isfinite(float(summary_hddm["d2_loss"]))
