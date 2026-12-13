"""Phase 4-6 tests: JAX ROS3 vs CMAQ v6.0 Fortran ROS3, AD (forward & reverse), and vmap."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model, chem_step, run_box_trajectory
from cmaq_jax.photolysis import diurnal_photolysis, midday_photolysis_rates
from cmaq_jax.rates import calc_rconst
from cmaq_jax.solvers.ros3 import ROS3Config, ROS3Diagnostics, ros3_integrate

ROOT = Path(__file__).resolve().parents[1]
FORTRAN_ROS3_BIN = ROOT / "reference/fortran_box/build/eval_ros3"


@pytest.fixture(scope="module")
def model():
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def midday_rj(model):
    return jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)


def _run_fortran_ros3(
    tmp_path: Path,
    tag: str,
    y0: np.ndarray,
    temp: np.ndarray,
    pres: np.ndarray,
    h2o: np.ndarray,
    seawater: np.ndarray,
    lsunlight: np.ndarray,
    rj: np.ndarray,
    het: np.ndarray,
    dt: float,
    rtol: float,
    atol: float,
) -> np.ndarray:
    if not FORTRAN_ROS3_BIN.exists():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_ROS3_BIN}")
    n_steps = len(temp)
    in_file = tmp_path / f"ros3_in_{tag}.bin"
    out_file = tmp_path / f"ros3_out_{tag}.bin"

    with open(in_file, "wb") as f:
        f.write(struct.pack("<iddd", n_steps, dt, rtol, atol))
        np.ascontiguousarray(y0, dtype=np.float64).tofile(f)
        np.ascontiguousarray(temp, dtype=np.float64).tofile(f)
        np.ascontiguousarray(pres, dtype=np.float64).tofile(f)
        np.ascontiguousarray(h2o, dtype=np.float64).tofile(f)
        np.ascontiguousarray(seawater, dtype=np.float64).tofile(f)
        np.ascontiguousarray(lsunlight.astype(np.int32), dtype=np.int32).tofile(f)
        np.ascontiguousarray(rj, dtype=np.float64).tofile(f)
        np.ascontiguousarray(het, dtype=np.float64).tofile(f)

    subprocess.run([str(FORTRAN_ROS3_BIN), str(in_file), str(out_file)], check=True)
    return np.fromfile(out_file, dtype=np.float64).reshape(n_steps + 1, len(y0))


def _make_diurnal_forcing(
    model: CB6r5Model,
    midday_rj: jax.Array,
    n_hours: int = 24,
    dt_min: float = 15.0,
    start_hour: float = 6.0,
    temp_mean: float = 298.15,
    temp_amp: float = 5.0,
    pres_atm: float = 1.0,
    h2o_ppm: float = 15000.0,
    seawater_val: float = 0.0,
    het_overrides: dict[str, float] | None = None,
):
    n_steps = int(round(n_hours * 60.0 / dt_min))
    hours = start_hour + (np.arange(n_steps) + 0.5) * (dt_min / 60.0)
    temp = temp_mean - temp_amp * np.cos(2.0 * np.pi * (hours - 3.0) / 24.0)
    pres = np.full(n_steps, pres_atm, dtype=np.float64)
    h2o = np.full(n_steps, h2o_ppm, dtype=np.float64)
    seawater = np.full(n_steps, seawater_val, dtype=np.float64)

    rj_j, sun_j = jax.vmap(diurnal_photolysis, in_axes=(None, 0))(midday_rj, hours)
    rj = np.asarray(rj_j, dtype=np.float64)
    lsunlight = np.asarray(sun_j, dtype=bool)

    het = np.zeros((n_steps, len(model.mech.hetero)), dtype=np.float64)
    if het_overrides:
        hmap = model.mech.hetero_index
        for name, val in het_overrides.items():
            het[:, hmap[name]] = val

    return temp, pres, h2o, seawater, lsunlight, rj, het


SCENARIOS = {
    "urban_voc_limited": dict(
        init={
            "O3": 0.030,
            "NO": 0.050,
            "NO2": 0.025,
            "CO": 0.800,
            "FORM": 0.008,
            "ALD2": 0.005,
            "PAR": 0.150,
            "OLE": 0.015,
            "ETH": 0.015,
            "TOL": 0.010,
            "XYLMN": 0.008,
            "ISOP": 0.001,
            "SO2": 0.005,
            "H2O2": 0.001,
        },
        start_hour=6.0,
        n_hours=24,
        seawater=0.0,
        het=None,
    ),
    "rural_isoprene": dict(
        init={
            "O3": 0.040,
            "NO": 0.0005,
            "NO2": 0.0015,
            "CO": 0.150,
            "ISOP": 0.006,
            "TERP": 0.002,
            "FORM": 0.003,
            "H2O2": 0.002,
        },
        start_hour=6.0,
        n_hours=24,
        seawater=0.0,
        het=None,
    ),
    "nighttime_n2o5": dict(
        init={
            "O3": 0.050,
            "NO2": 0.030,
            "NO": 0.001,
            "ISOP": 0.002,
            "CO": 0.300,
        },
        start_hour=18.0,
        n_hours=12,
        seawater=0.0,
        het={"HETERO_N2O5IJ": 0.02, "HETERO_NO2": 1.0e-4},
    ),
    "remote_marine": dict(
        init={
            "O3": 0.025,
            "NO": 0.00005,
            "NO2": 0.00010,
            "CO": 0.080,
            "DMS": 0.0002,
            "H2O2": 0.001,
        },
        start_hour=6.0,
        n_hours=24,
        seawater=1.0,
        het=None,
    ),
}


@pytest.mark.parametrize("scenario_name", list(SCENARIOS.keys()))
def test_ros3_matches_cmaq_fortran_scenarios(model, midday_rj, tmp_path, scenario_name):
    cfg_sc = SCENARIOS[scenario_name]
    dt_min = 15.0
    rtol, atol = 1.0e-5, 1.0e-10
    config = ROS3Config(rtol=rtol, atol=atol, max_steps=512)

    y0 = np.asarray(model.make_conc(cfg_sc["init"]))
    temp, pres, h2o, seawater, lsunlight, rj, het = _make_diurnal_forcing(
        model,
        midday_rj,
        n_hours=cfg_sc["n_hours"],
        dt_min=dt_min,
        start_hour=cfg_sc["start_hour"],
        seawater_val=cfg_sc["seawater"],
        het_overrides=cfg_sc["het"],
    )

    traj_fortran = _run_fortran_ros3(
        tmp_path,
        scenario_name,
        y0,
        temp,
        pres,
        h2o,
        seawater,
        lsunlight,
        rj,
        het,
        dt_min,
        rtol,
        atol,
    )

    traj_jax = np.asarray(
        jax.jit(run_box_trajectory, static_argnames=("dt", "config"))(
            model.rtab,
            model.ktab,
            jnp.asarray(y0),
            jnp.asarray(temp),
            jnp.asarray(pres),
            jnp.asarray(h2o),
            jnp.asarray(rj),
            jnp.asarray(het),
            jnp.asarray(seawater),
            jnp.asarray(lsunlight),
            dt=dt_min,
            config=config,
        )
    )

    assert traj_jax.shape == traj_fortran.shape
    # Combined relative + absolute check across all 155 species and all timesteps
    # (HAL_Ozone in remote_marine has 5-sig-fig truncation in Fortran RXNS_FUNC_MODULE)
    check_rtol = 1.0e-3 if scenario_name == "remote_marine" else 1.0e-4
    np.testing.assert_allclose(traj_jax, traj_fortran, rtol=check_rtol, atol=1.0e-9)


def test_reverse_and_forward_ad_against_finite_diff(model, midday_rj):
    """Verify both `jax.grad` (reverse) and `jax.jvp` (forward) through ROS3."""
    spc = model.mech.species_index
    y0 = model.make_conc(
        {
            "O3": 0.040,
            "NO": 0.030,
            "NO2": 0.020,
            "CO": 0.500,
            "FORM": 0.005,
            "PAR": 0.100,
            "OLE": 0.010,
            "ISOP": 0.003,
        }
    )
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    rki = calc_rconst(model.rtab, 298.15, 1.0, 15000.0, midday_rj, het, 0.0, True)
    config = ROS3Config(rtol=1.0e-6, atol=1.0e-11, max_steps=512)
    dt = 15.0

    o3_idx = spc["O3"]

    def final_o3(y_init):
        y_end, _ = ros3_integrate(model.ktab, y_init, rki, dt, config=config)
        return y_end[o3_idx]

    # 1. Reverse-mode AD: d(O3_final) / d(y0)
    grad_y0 = np.asarray(jax.jit(jax.grad(final_o3))(y0))
    assert np.all(np.isfinite(grad_y0))

    # Compare against centered finite differences for key precursors
    eps = 1.0e-7
    for name in ("O3", "NO", "NO2", "FORM", "ISOP", "OLE"):
        idx = spc[name]
        e_i = jnp.zeros_like(y0).at[idx].set(eps)
        fd = float((final_o3(y0 + e_i) - final_o3(y0 - e_i)) / (2.0 * eps))
        np.testing.assert_allclose(
            grad_y0[idx], fd, rtol=1.0e-4, atol=1.0e-6, err_msg=f"Reverse AD mismatch for {name}"
        )

    # 2. Reverse-mode AD w.r.t. reaction rate constants rki
    def final_o3_rki(k_vec):
        y_end, _ = ros3_integrate(model.ktab, y0, k_vec, dt, config=config)
        return y_end[o3_idx]

    grad_rki = np.asarray(jax.jit(jax.grad(final_o3_rki))(rki))
    assert np.all(np.isfinite(grad_rki))
    r_idx = model.mech.reaction_index["R1"]  # NO2 photolysis
    eps_k = float(rki[r_idx]) * 1.0e-5
    ek = jnp.zeros_like(rki).at[r_idx].set(eps_k)
    fd_k = float((final_o3_rki(rki + ek) - final_o3_rki(rki - ek)) / (2.0 * eps_k))
    np.testing.assert_allclose(grad_rki[r_idx], fd_k, rtol=1.0e-4, atol=1.0e-6)

    # 3. Forward-mode AD (DDM-style): d(all 155 species) / d(NO_init)
    tangent = jnp.zeros_like(y0).at[spc["NO"]].set(1.0)
    _, jvp_out = jax.jit(
        lambda y, t: jax.jvp(
            lambda yy: ros3_integrate(model.ktab, yy, rki, dt, config=config)[0],
            (y,),
            (t,),
        )
    )(y0, tangent)
    np.testing.assert_allclose(float(jvp_out[o3_idx]), float(grad_y0[spc["NO"]]), rtol=1e-10)


def test_vmap_over_batch_of_cells(model, midday_rj):
    """Verify `vmap(chem_step)` over 32 cells with varying NOx/VOC initial conditions."""
    n_cells = 32
    spc = model.mech.species_index
    base = model.make_conc({"O3": 0.035, "CO": 0.400, "PAR": 0.080, "FORM": 0.004})
    no_grid = jnp.linspace(0.001, 0.060, n_cells)
    isop_grid = jnp.linspace(0.0005, 0.010, n_cells)

    y0_batch = jnp.broadcast_to(base, (n_cells, model.mech.n_species))
    y0_batch = y0_batch.at[:, spc["NO"]].set(no_grid)
    y0_batch = y0_batch.at[:, spc["ISOP"]].set(isop_grid)

    temp = jnp.full((n_cells,), 298.15)
    pres = jnp.full((n_cells,), 1.0)
    h2o = jnp.full((n_cells,), 15000.0)
    rj = jnp.broadcast_to(midday_rj, (n_cells, len(model.mech.photab)))
    het = jnp.zeros((n_cells, len(model.mech.hetero)))
    seawater = jnp.zeros((n_cells,))
    lsunlight = jnp.ones((n_cells,), dtype=jnp.bool_)

    batched_step = jax.jit(
        jax.vmap(
            lambda c, t, p, w, j, h, sw, sun: chem_step(
                model.rtab, model.ktab, c, t, p, w, j, h, sw, sun, 15.0
            )
        )
    )
    y_end = np.asarray(batched_step(y0_batch, temp, pres, h2o, rj, het, seawater, lsunlight))
    assert y_end.shape == (n_cells, model.mech.n_species)
    assert np.all(np.isfinite(y_end))
    assert np.all(y_end >= 1.0e-30)


def test_sparse_lu_matches_dense_and_ad(model, midday_rj):
    """Verify Markowitz static sparse LU matches dense LU in both forward and reverse AD."""
    spc = model.mech.species_index
    y0 = model.make_conc(
        {"O3": 0.040, "NO": 0.025, "NO2": 0.015, "CO": 0.400, "FORM": 0.005, "PAR": 0.100, "ISOP": 0.003}
    )
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    rki = calc_rconst(model.rtab, 298.15, 1.0, 15000.0, midday_rj, het, 0.0, True)
    config = ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=256)

    def o3_dense(y):
        return ros3_integrate(model.ktab, y, rki, 15.0, config=config, sparse_pattern=None)[0][spc["O3"]]

    def o3_sparse(y):
        return ros3_integrate(model.ktab, y, rki, 15.0, config=config, sparse_pattern=model.sparse_lu)[0][spc["O3"]]

    val_d, grad_d = jax.jit(jax.value_and_grad(o3_dense))(y0)
    val_s, grad_s = jax.jit(jax.value_and_grad(o3_sparse))(y0)

    np.testing.assert_allclose(float(val_s), float(val_d), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(np.asarray(grad_s), np.asarray(grad_d), rtol=1e-7, atol=1e-10)


def test_ros3_reports_step_budget_exhaustion_and_preserves_ad(model, midday_rj):
    """Verify ROS3Diagnostics reports unfinished cells and time shortfall without affecting AD."""
    spc = model.mech.species_index
    y0 = model.make_conc(
        {"O3": 0.040, "NO": 0.025, "NO2": 0.015, "CO": 0.400, "FORM": 0.005, "PAR": 0.100, "ISOP": 0.003}
    )
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    rki = calc_rconst(model.rtab, 298.15, 1.0, 15000.0, midday_rj, het, 0.0, True)

    # 1. Deliberate 1-step budget over a 5.0 min interval must report unfinished + shortfall > 0
    cfg_tight = ROS3Config(rtol=1.0e-3, atol=1.0e-7, dt_start=0.05, max_steps=1)
    y_short, diag_short = jax.jit(
        lambda y: ros3_integrate(
            model.ktab, y, rki, 5.0, config=cfg_tight, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
    )(y0)
    assert isinstance(diag_short, ROS3Diagnostics)
    assert np.all(np.isfinite(np.asarray(y_short)))
    assert bool(diag_short.unfinished) is True
    assert float(diag_short.t_final) < 5.0
    np.testing.assert_allclose(float(diag_short.time_shortfall_min), 5.0 - float(diag_short.t_final), rtol=1e-14)
    assert float(diag_short.time_shortfall_min) > 4.0

    # 2. Generous step budget over 5.0 min finishes cleanly with zero shortfall
    cfg_ok = ROS3Config(rtol=1.0e-3, atol=1.0e-7, dt_start=0.05, max_steps=32)
    y_ok, diag_ok = jax.jit(
        lambda y: ros3_integrate(
            model.ktab, y, rki, 5.0, config=cfg_ok, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
    )(y0)
    assert bool(diag_ok.unfinished) is False
    np.testing.assert_allclose(float(diag_ok.t_final), 5.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(float(diag_ok.time_shortfall_min), 0.0, rtol=0.0, atol=0.0)
    assert int(diag_ok.n_steps) > 1

    # 3. Enabling return_diagnostics does not alter reverse-mode gradients
    def _o3_plain(y):
        return ros3_integrate(model.ktab, y, rki, 5.0, config=cfg_ok, sparse_pattern=model.sparse_lu)[0][spc["O3"]]

    def _o3_diag(y):
        y_end, _ = ros3_integrate(
            model.ktab, y, rki, 5.0, config=cfg_ok, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
        return y_end[spc["O3"]]

    g_plain = np.asarray(jax.jit(jax.grad(_o3_plain))(y0))
    g_diag = np.asarray(jax.jit(jax.grad(_o3_diag))(y0))
    # All non-O1D species match to ~1e-14; O1D (lifetime ~1 ns, k ~ 5.3e10 min^-1)
    # undergoes ~28-bit float64 cancellation (+8.5e7 - 8.5e7) in reverse mode, so
    # 1-ULP GPU scatter-VJP reordering produces ~1e-7 variance on O1D alone.
    o1d_idx = spc["O1D"]
    non_o1d = np.arange(len(g_plain)) != o1d_idx
    np.testing.assert_allclose(g_diag[non_o1d], g_plain[non_o1d], rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(g_diag[o1d_idx], g_plain[o1d_idx], rtol=1e-6, atol=1e-10)


def test_ros3_stiff_hetero_so2o_finishes_and_differentiates(model, midday_rj):
    """Ultra-fast HETERO_SO2O (lambda ~ 2e13 min^-1) finishes cleanly under default dt_min=1e-15."""
    spc = model.mech.species_index
    so2_idx = spc["SO2"]
    o3_idx = spc["O3"]
    het_idx = next(i for i, r in enumerate(model.mech.reactions) if r.label == "HET_SO2_O3")

    y0 = model.make_conc({"O3": 0.050, "NO2": 0.010, "NO": 0.002, "SO2": 1.0e-5})
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    rki = calc_rconst(model.rtab, 298.15, 1.0, 15000.0, midday_rj, het, 0.0, True)
    # k_so2o * O3 = 4e14 * 0.05 = 2e13 min^-1
    rki_stiff = rki.at[het_idx].set(4.0e14)

    # Legacy dt_min=1e-8 stalls at t=0
    cfg_old = ROS3Config(rtol=1.0e-3, atol=1.0e-7, dt_min=1.0e-8, max_steps=128)
    _, diag_old = jax.jit(
        lambda y: ros3_integrate(
            model.ktab, y, rki_stiff, 5.0, config=cfg_old, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
    )(y0)
    assert bool(diag_old.unfinished) is True
    assert int(diag_old.n_steps) == 0

    # Default dt_min=1e-15 with max_steps=128 finishes cleanly with stoichiometric SO2 depletion & finite AD
    cfg_new = ROS3Config(rtol=1.0e-3, atol=1.0e-7, max_steps=128)
    assert cfg_new.dt_min == 1.0e-15

    def _o3_end(y):
        yf, _ = ros3_integrate(
            model.ktab, y, rki_stiff, 5.0, config=cfg_new, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
        return yf[o3_idx]

    y_new, diag_new = jax.jit(
        lambda y: ros3_integrate(
            model.ktab, y, rki_stiff, 5.0, config=cfg_new, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
    )(y0)
    assert bool(diag_new.unfinished) is False
    np.testing.assert_allclose(float(diag_new.t_final), 5.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(float(diag_new.time_shortfall_min), 0.0, rtol=0.0, atol=0.0)
    assert float(y_new[so2_idx]) < 1.0e-20

    g_new = np.asarray(jax.jit(jax.grad(_o3_end))(y0))
    assert np.all(np.isfinite(g_new))
    # 1:1 stoichiometric SO2 + O3 -> ASO4J consumes ~1 mol O3 per mol SO2
    assert -1.05 < float(g_new[so2_idx]) < -0.95
