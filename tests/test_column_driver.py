"""Verification suite for the 1D coupled column driver (`src/cmaq_jax/column_driver.py`).

Checks:
  (a) Exact operator-splitting equivalence for both `splitting="strang"`
      (`VDIFF(dt/2) -> CHEM(dt) -> VDIFF(dt/2)`) and `splitting="sequential"`
      (`VDIFF(dt) -> CHEM(dt)`), plus exact `dt_sec -> dt_min` unit conversion.
  (b) Physics invariants under coupled `run_column_trajectory`:
        - Height-integrated mixing-ratio conservation (`sum_k dzh[k] * conc[k, s]`)
          and exact well-mixed uniformity preservation for an inert tracer with
          zero emissions and dry deposition under convective ACM2 mixing.
        - Positivity, finiteness, and monotonic dry deposition accumulation
          across a coupled urban multi-step trajectory.
  (c) End-to-end reverse-mode AD (`jax.grad`) parity against centered finite
      differences through checkpointed `jax.lax.scan` coupling VDIFF + CB6r5 ROS3
      chemistry w.r.t. surface NOx emissions, initial concentrations, and dry
      deposition velocity.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model, chem_step
from cmaq_jax.column_driver import (
    chem_column_step,
    column_step,
    run_column_trajectory,
)
from cmaq_jax.photolysis import diurnal_photolysis, midday_photolysis_rates
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.state import ColumnMet, ColumnState
from cmaq_jax.vdiff import air_density_kg_m3, cmaq_dd_conv, vdiff_step


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def midday_rj(model: CB6r5Model) -> jax.Array:
    return jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)


def _make_grid(nz: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a compact stretched vertical grid up to ~4.5 km for fast tests."""
    dzh = np.geomspace(40.0, 900.0, nz).astype(np.float64)
    zf = np.cumsum(dzh)
    zf_bot = np.concatenate([[0.0], zf[:-1]])
    zh = 0.5 * (zf_bot + zf)
    return zf, zh, dzh


def _make_single_step_met(
    model: CB6r5Model,
    midday_rj: jax.Array,
    nz: int = 12,
    local_hour: float = 13.0,
    convective: bool = True,
    nox_emis_ppm_s: float = 2.0e-7,
    with_vdep: bool = True,
) -> tuple[ColumnMet, np.ndarray]:
    """Construct a physically consistent single-step `ColumnMet`."""
    zf, zh, dzh = _make_grid(nz)
    n_spc = model.mech.n_species
    spc = model.mech.species_index

    if convective:
        pbl = float(zf[min(5, nz - 2)] * 0.9)
        lcbl = int(np.searchsorted(zf, pbl)) + 1
        hol = -12.0
        convct = lcbl > 3
        z_norm = zf / pbl
        kz = np.where(
            zf < pbl,
            1.5 + 120.0 * z_norm * np.maximum(0.0, 1.0 - z_norm) ** 1.5,
            0.3 * np.exp(-(zf - pbl) / 2500.0) + 0.05,
        )
    else:
        pbl = 150.0
        lcbl = int(np.searchsorted(zf, pbl)) + 1
        hol = 2.0
        convct = False
        kz = 2.0 * np.exp(-zf / 200.0) + 0.08
    kz[-1] = 0.0

    temp = np.maximum(298.15 - 0.0065 * zh, 216.65)
    pres = np.exp(-zh / 8500.0)
    h2o = 15000.0 * np.exp(-zh / 2500.0)
    seawater = np.zeros((nz,), dtype=np.float64)

    rj_1d, sun_scalar = diurnal_photolysis(midday_rj, local_hour)
    rj = jnp.broadcast_to(rj_1d[None, :], (nz, len(model.mech.photab)))
    lsunlight = jnp.full((nz,), bool(sun_scalar), dtype=jnp.bool_)
    het = jnp.zeros((nz, len(model.mech.hetero)), dtype=jnp.float64)

    vd = np.zeros((n_spc,), dtype=np.float64)
    if with_vdep:
        vd[spc["O3"]] = 0.005
        vd[spc["NO2"]] = 0.002

    emis = np.zeros((n_spc,), dtype=np.float64)
    if nox_emis_ppm_s > 0.0:
        emis[spc["NO"]] = 0.8 * nox_emis_ppm_s
        emis[spc["NO2"]] = 0.2 * nox_emis_ppm_s
        emis[spc["PAR"]] = 1.0e-6
        emis[spc["OLE"]] = 8.0e-8
        emis[spc["FORM"]] = 4.0e-8
        emis[spc["ISOP"]] = 5.0e-8
        emis[spc["CO"]] = 1.5e-6

    met = ColumnMet(
        zf=jnp.asarray(zf),
        zh=jnp.asarray(zh),
        kz=jnp.asarray(kz),
        pbl=jnp.asarray(pbl, dtype=jnp.float64),
        hol=jnp.asarray(hol, dtype=jnp.float64),
        convct=jnp.asarray(convct, dtype=jnp.bool_),
        lcbl=jnp.asarray(lcbl, dtype=jnp.int32),
        temp=jnp.asarray(temp),
        pres=jnp.asarray(pres),
        h2o=jnp.asarray(h2o),
        rj=rj,
        het=het,
        seawater=jnp.asarray(seawater),
        lsunlight=lsunlight,
        vd=jnp.asarray(vd),
        emis=jnp.asarray(emis),
    )
    return met, dzh


def _make_urban_init_state(model: CB6r5Model, nz: int = 12) -> ColumnState:
    """Build a vertically varying urban initial `ColumnState`."""
    zf, zh, _ = _make_grid(nz)
    decay = np.exp(-zh / 1200.0)
    base = np.asarray(
        model.make_conc(
            {
                "O3": 0.045,
                "CO": 0.200,
                "H2O2": 0.001,
            }
        )
    )
    conc = np.broadcast_to(base[None, :], (nz, model.mech.n_species)).copy()
    spc = model.mech.species_index
    conc[:, spc["O3"]] = 0.030 + 0.025 * (1.0 - decay)
    conc[:, spc["NO"]] = 0.015 * decay + 1.0e-4
    conc[:, spc["NO2"]] = 0.015 * decay + 2.0e-4
    conc[:, spc["PAR"]] = 0.100 * decay + 0.005
    conc[:, spc["OLE"]] = 0.008 * decay + 1.0e-4
    conc[:, spc["ETH"]] = 0.008 * decay + 2.0e-4
    conc[:, spc["FORM"]] = 0.004 * decay + 2.0e-4
    conc[:, spc["ISOP"]] = 0.002 * decay + 1.0e-5
    conc[:, spc["CO"]] = 0.400 * decay + 0.100
    return ColumnState.from_conc(jnp.asarray(conc))


def _stack_met(mets: list[ColumnMet]) -> ColumnMet:
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *mets)


def test_splitting_equivalence_and_unit_conversion(model, midday_rj):
    """Verify Strang/sequential splitting definitions and `dt_sec -> dt_min` conversion."""
    nz = 8
    dt_sec = 900.0
    state0 = _make_urban_init_state(model, nz=nz)
    met, _ = _make_single_step_met(model, midday_rj, nz=nz, local_hour=12.0, convective=True)
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=256)

    # 1. Strang matches manual VDIFF(dt/2) -> CHEM(dt) -> VDIFF(dt/2)
    out_strang = column_step(
        model.rtab, model.ktab, state0, met, dt_sec,
        splitting="strang", ros3_config=cfg, sparse_pattern=model.sparse_lu,
    )
    s1 = vdiff_step(state0, met, 0.5 * dt_sec)
    c2 = chem_column_step(
        model.rtab, model.ktab, s1.conc, met, dt_sec,
        config=cfg, sparse_pattern=model.sparse_lu,
    )
    ref_strang = vdiff_step(ColumnState(conc=c2, ddep=s1.ddep), met, 0.5 * dt_sec)
    np.testing.assert_allclose(np.asarray(out_strang.conc), np.asarray(ref_strang.conc), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(out_strang.ddep), np.asarray(ref_strang.ddep), rtol=1e-13, atol=0.0)

    # 2. Sequential matches manual VDIFF(dt) -> CHEM(dt)
    out_seq = column_step(
        model.rtab, model.ktab, state0, met, dt_sec,
        splitting="sequential", ros3_config=cfg, sparse_pattern=model.sparse_lu,
    )
    s_diff = vdiff_step(state0, met, dt_sec)
    c_chem = chem_column_step(
        model.rtab, model.ktab, s_diff.conc, met, dt_sec,
        config=cfg, sparse_pattern=model.sparse_lu,
    )
    np.testing.assert_allclose(np.asarray(out_seq.conc), np.asarray(c_chem), rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(np.asarray(out_seq.ddep), np.asarray(s_diff.ddep), rtol=1e-13, atol=0.0)

    # 3. With transport/surface exchange off, column_step == cell-wise chem_step(dt=dt_sec/60)
    met_no_vdiff = dataclasses.replace(
        met,
        kz=jnp.zeros_like(met.kz),
        convct=jnp.asarray(False, dtype=jnp.bool_),
        vd=jnp.zeros_like(met.vd),
        emis=jnp.zeros_like(met.emis),
    )
    out_chem_only = column_step(
        model.rtab, model.ktab, state0, met_no_vdiff, dt_sec,
        splitting="strang", ros3_config=cfg, sparse_pattern=model.sparse_lu,
    )
    ref_layer0 = chem_step(
        model.rtab, model.ktab, state0.conc[0],
        met.temp[0], met.pres[0], met.h2o[0], met.rj[0], met.het[0],
        met.seawater[0], met.lsunlight[0], dt_sec / 60.0,
        config=cfg, sparse_pattern=model.sparse_lu,
    )
    np.testing.assert_allclose(np.asarray(out_chem_only.conc[0]), np.asarray(ref_layer0), rtol=1e-13, atol=0.0)

    # 4. Invalid splitting raises ValueError
    with pytest.raises(ValueError, match="Unsupported splitting"):
        column_step(model.rtab, model.ktab, state0, met, dt_sec, splitting="invalid")  # type: ignore[arg-type]


def test_inert_tracer_conservation_and_uniformity(model, midday_rj):
    """Verify column conservation and well-mixed uniformity through coupled driver."""
    nz = 10
    n_steps = 4
    dt_sec = 900.0
    spc = model.mech.species_index
    co_idx = spc["CO"]

    met, dzh = _make_single_step_met(
        model, midday_rj, nz=nz, local_hour=0.0, convective=True,
        nox_emis_ppm_s=0.0, with_vdep=False,
    )
    # Zero photolysis & zero radicals -> CO is chemically inert across the column
    met_seq = _stack_met([met] * n_steps)
    cfg = ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=128)

    # Case 1: Non-uniform CO profile -> height-integrated mixing ratio conserved
    conc0 = jnp.full((nz, model.mech.n_species), 1.0e-30, dtype=jnp.float64)
    co_profile = jnp.linspace(0.5, 0.1, nz, dtype=jnp.float64)
    conc0 = conc0.at[:, co_idx].set(co_profile)
    traj = jax.jit(
        lambda s0, ms: run_column_trajectory(
            model.rtab, model.ktab, s0, ms, dt_sec,
            splitting="strang", ros3_config=cfg,
        )
    )(ColumnState.from_conc(conc0), met_seq)

    assert traj.conc.shape == (n_steps + 1, nz, model.mech.n_species)
    assert traj.ddep.shape == (n_steps + 1, model.mech.n_species)
    col_int = np.sum(np.asarray(traj.conc[:, :, co_idx]) * dzh[None, :], axis=1)
    np.testing.assert_allclose(col_int, col_int[0], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(np.asarray(traj.ddep), 0.0, atol=1e-15)

    # Case 2: Uniform CO profile -> stays vertically uniform everywhere
    conc_unif = jnp.full((nz, model.mech.n_species), 1.0e-30, dtype=jnp.float64)
    conc_unif = conc_unif.at[:, co_idx].set(0.35)
    traj_u = run_column_trajectory(
        model.rtab, model.ktab, ColumnState.from_conc(conc_unif), met_seq, dt_sec,
        splitting="strang", ros3_config=cfg,
    )
    np.testing.assert_allclose(np.asarray(traj_u.conc[:, :, co_idx]), 0.35, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("splitting", ["strang", "sequential"])
def test_coupled_ad_parity_against_finite_differences(model, midday_rj, splitting):
    """Verify end-to-end `jax.grad` through checkpointed `lax.scan` vs centered FD."""
    nz = 8
    n_steps = 4  # 1 hour across late morning / midday transition
    dt_sec = 900.0
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    no_idx = spc["NO"]
    no2_idx = spc["NO2"]

    state0 = _make_urban_init_state(model, nz=nz)
    # Mix stable (step 0) and convective (steps 1..3) regimes in one scan
    mets = [
        _make_single_step_met(
            model, midday_rj, nz=nz, local_hour=10.0 + 0.25 * i, convective=(i > 0),
        )[0]
        for i in range(n_steps)
    ]
    met_seq = _stack_met(mets)
    cfg = ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=256)

    def final_surface_o3(
        nox_scale: jax.Array,
        vd_o3: jax.Array,
        init_surf_no2: jax.Array,
    ) -> jax.Array:
        emis_mod = met_seq.emis.at[:, no_idx].multiply(nox_scale)
        emis_mod = emis_mod.at[:, no2_idx].multiply(nox_scale)
        vd_mod = met_seq.vd.at[:, o3_idx].set(vd_o3)
        ms = dataclasses.replace(met_seq, emis=emis_mod, vd=vd_mod)
        s0 = ColumnState(
            conc=state0.conc.at[0, no2_idx].set(init_surf_no2),
            ddep=state0.ddep,
        )
        traj = run_column_trajectory(
            model.rtab,
            model.ktab,
            s0,
            ms,
            dt_sec,
            splitting=splitting,
            ros3_config=cfg,
        )
        return traj.conc[-1, 0, o3_idx]

    nox_scale0 = jnp.asarray(1.0, dtype=jnp.float64)
    vd_o3_0 = jnp.asarray(0.005, dtype=jnp.float64)
    init_no2_0 = state0.conc[0, no2_idx]

    val_and_grad = jax.jit(jax.value_and_grad(final_surface_o3, argnums=(0, 1, 2)))
    o3_val, (g_nox, g_vd, g_no2) = val_and_grad(nox_scale0, vd_o3_0, init_no2_0)

    assert np.isfinite(float(o3_val)) and float(o3_val) > 0.0
    assert np.isfinite(float(g_nox))
    assert np.isfinite(float(g_vd)) and float(g_vd) < 0.0  # higher O3 dep -> lower surface O3
    assert np.isfinite(float(g_no2))

    eval_fwd = jax.jit(final_surface_o3)

    # Centered finite differences
    eps_nox = 1.0e-4
    fd_nox = float(
        (eval_fwd(nox_scale0 + eps_nox, vd_o3_0, init_no2_0)
         - eval_fwd(nox_scale0 - eps_nox, vd_o3_0, init_no2_0))
        / (2.0 * eps_nox)
    )
    eps_vd = 1.0e-5
    fd_vd = float(
        (eval_fwd(nox_scale0, vd_o3_0 + eps_vd, init_no2_0)
         - eval_fwd(nox_scale0, vd_o3_0 - eps_vd, init_no2_0))
        / (2.0 * eps_vd)
    )
    eps_no2 = 1.0e-6
    fd_no2 = float(
        (eval_fwd(nox_scale0, vd_o3_0, init_no2_0 + eps_no2)
         - eval_fwd(nox_scale0, vd_o3_0, init_no2_0 - eps_no2))
        / (2.0 * eps_no2)
    )

    np.testing.assert_allclose(float(g_nox), fd_nox, rtol=1e-3, atol=1e-9)
    np.testing.assert_allclose(float(g_vd), fd_vd, rtol=1e-3, atol=1e-9)
    np.testing.assert_allclose(float(g_no2), fd_no2, rtol=1e-3, atol=1e-9)


def test_physical_ddep_units_with_dens1_sequence(model, midday_rj):
    """Verify `dd_conv` + per-step `dens1` sequence accumulates physical [kg ha^-1] ddep."""
    nz = 8
    n_steps = 3
    dt_sec = 900.0
    spc = model.mech.species_index

    state0 = _make_urban_init_state(model, nz=nz)
    mets = [
        _make_single_step_met(model, midday_rj, nz=nz, local_hour=12.0 + 0.25 * i)[0]
        for i in range(n_steps)
    ]
    met_seq = _stack_met(mets)
    dens1_seq = air_density_kg_m3(met_seq.temp[:, 0], met_seq.pres[:, 0], met_seq.h2o[:, 0])
    molwt = jnp.full((model.mech.n_species,), 48.0, dtype=jnp.float64)
    dd_conv = cmaq_dd_conv(molwt)

    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=256)
    traj_seq = run_column_trajectory(
        model.rtab, model.ktab, state0, met_seq, dt_sec,
        ros3_config=cfg,
        dd_conv=dd_conv, dens1=dens1_seq,
    )
    traj_auto = run_column_trajectory(
        model.rtab, model.ktab, state0, met_seq, dt_sec,
        ros3_config=cfg,
        dd_conv=dd_conv, dens1=None,
    )

    # Explicit dens1 sequence matches automatic air_density_kg_m3(temp[0], pres[0], h2o[0])
    np.testing.assert_allclose(np.asarray(traj_seq.ddep), np.asarray(traj_auto.ddep), rtol=1e-13, atol=0.0)
    # Monotonic positive ddep for depositing species, zero for non-depositing species
    o3_ddep = np.asarray(traj_seq.ddep[:, spc["O3"]])
    co_ddep = np.asarray(traj_seq.ddep[:, spc["CO"]])
    assert np.all(np.diff(o3_ddep) > 0.0)
    np.testing.assert_allclose(co_ddep, 0.0, atol=1e-15)
    assert np.all(np.isfinite(np.asarray(traj_seq.conc)))
    assert np.all(np.asarray(traj_seq.conc) > 0.0)
