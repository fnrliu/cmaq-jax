"""Tests for offline CMAQ v6.0 AELMO aerosol diagnostic post-processor."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erf

from cmaq_jax.aelmo import (
    SLIP_B_UM,
    aero_inlet_fraction,
    compute_aelmo,
    save_aconc_and_aelmo_npz,
)
from cmaq_jax.aero_data import AeroState, load_aero_table
from cmaq_jax.getpar import sanitize_aero_mass

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FORTRAN_AELMO_DIR = _REPO_ROOT / "reference" / "fortran_aelmo"
_FORTRAN_AELMO_F64 = _FORTRAN_AELMO_DIR / "build" / "eval_aelmo"
_FORTRAN_AELMO_F32 = _FORTRAN_AELMO_DIR / "build" / "eval_aelmo_f32"


def _run_fortran_aero_inlet(
    binary: Path,
    tmp_path: Path,
    params: np.ndarray,
) -> np.ndarray:
    """Invoke untouched CMAQ v6.0 aerosol_inlets.F (AERO_INLET) for (n, 5) params."""
    n_cases = params.shape[0]
    in_path = tmp_path / f"aelmo_in_{binary.name}.bin"
    out_path = tmp_path / f"aelmo_out_{binary.name}.bin"
    with open(in_path, "wb") as f:
        f.write(struct.pack("<i", n_cases))
        f.write(np.ascontiguousarray(params, dtype="<f8").tobytes())
    subprocess.run([str(binary), str(in_path), str(out_path)], check=True)
    return np.fromfile(out_path, dtype="<f8")


def test_aero_inlet_fraction_matches_jiang_2006():
    """Verify exact numerical match against Jiang et al. (2006) / CMAQ aerosol_inlets.F."""
    dg_m = jnp.array([20.0e-9, 150.0e-9, 2.0e-6])
    lnsg = jnp.log(jnp.array([1.7, 2.0, 2.2]))
    rhop = jnp.array([1500.0, 1700.0, 2200.0])

    fpm25 = aero_inlet_fraction(dg_m, lnsg, rhop, 0.0, 2.5)
    fpm10 = aero_inlet_fraction(dg_m, lnsg, rhop, 0.0, 10.0)
    fpm25_10 = aero_inlet_fraction(dg_m, lnsg, rhop, 2.5, 10.0)

    # Hand-evaluated Jiang et al. (2006) Eq. 2 & Step 6 for PM2.5
    dg_um = np.asarray(dg_m) * 1e6
    lsg = np.asarray(lnsg)
    rho = np.asarray(rhop)
    d_st = 0.5 * (
        np.sqrt(SLIP_B_UM**2 + 4.0 * 2.5 * (2.5 + SLIP_B_UM) * 1e3 / rho) - SLIP_B_UM
    )
    erf_arg = (np.log(d_st) - np.log(dg_um)) / (np.sqrt(2.0) * lsg) - 3.0 * lsg / np.sqrt(2.0)
    expected_25 = 0.5 * (erf(erf_arg) + 1.0)

    np.testing.assert_allclose(np.asarray(fpm25), expected_25, rtol=1e-12)
    # Physical ordering: Aitken ~100% in PM2.5, PM10 >= PM2.5, PM2.5 + PM2.5_10 == PM10
    assert float(fpm25[0]) > 0.999
    assert np.all(np.asarray(fpm10) >= np.asarray(fpm25))
    np.testing.assert_allclose(np.asarray(fpm25 + fpm25_10), np.asarray(fpm10), atol=1e-12)


@pytest.mark.skipif(not _FORTRAN_AELMO_F64.exists(), reason="Fortran aelmo harness not built")
def test_aero_inlet_fortran_parity(tmp_path):
    """Verify forward parity against untouched CMAQ v6.0 aerosol_inlets.F (f64 and f32)."""
    modes = [
        (18.0e-9, np.log(1.7), 1500.0),
        (160.0e-9, np.log(1.95), 1750.0),
        (1.8e-6, np.log(2.15), 2350.0),
    ]
    cuts = [(0.0, 0.1), (0.0, 1.0), (0.0, 2.5), (0.0, 10.0), (2.5, 10.0)]
    params = []
    jax_vals = []
    for dg_m, lnsg, rhop in modes:
        for d_lo, d_hi in cuts:
            params.append([dg_m * 1.0e6, lnsg, rhop, d_lo, d_hi])
            jax_vals.append(
                float(
                    aero_inlet_fraction(
                        jnp.array([dg_m]), jnp.array([lnsg]), jnp.array([rhop]), d_lo, d_hi
                    )[0]
                )
            )
    params_arr = np.asarray(params, dtype=np.float64)
    jax_arr = np.asarray(jax_vals, dtype=np.float64)

    # Note: aerosol_inlets.F L105 hardcodes 7-digit SQRT2 = 1.4142136 (diff ~2.7e-8 vs sqrt(2))
    f64_arr = _run_fortran_aero_inlet(_FORTRAN_AELMO_F64, tmp_path, params_arr)
    np.testing.assert_allclose(jax_arr, f64_arr, rtol=1e-6, atol=1e-7)

    if _FORTRAN_AELMO_F32.exists():
        f32_arr = _run_fortran_aero_inlet(_FORTRAN_AELMO_F32, tmp_path, params_arr)
        np.testing.assert_allclose(jax_arr, f32_arr, rtol=1e-5, atol=2e-6)


def test_compute_aelmo_mass_closure_and_io(tmp_path):
    """Verify AELMO PM totals, CB6r5-AE7 composites, [um] diameters, water exclusion, and I/O."""
    table = load_aero_table()
    state = AeroState.from_modal_params(
        table,
        {
            "ASO4J": 4.0,
            "ANO3J": 2.0,
            "ANH4J": 1.8,
            "ANAJ": 0.5,
            "AECJ": 0.7,
            "APOCJ": 1.5,
            "AFEJ": 0.2,
            "ASIJ": 0.4,
            "AH2OJ": 3.0,  # water must be excluded from dry PM totals
            "ASOIL": 8.0,
            "ACORS": 3.0,
            "ASEACAT": 1.2,
        },
    )

    diag = compute_aelmo(table, state, wet_cut=True)
    # Monotonicity across cut points and exact additive decomposition
    assert float(diag["PM01_TOT"]) <= float(diag["PM1_TOT"])
    assert float(diag["PM1_TOT"]) <= float(diag["PM25_TOT"])
    assert float(diag["PM25_TOT"]) <= float(diag["PM10_TOT"])
    np.testing.assert_allclose(
        float(diag["PM25_TOT"] + diag["PM25_TO_10"]),
        float(diag["PM10_TOT"]),
        rtol=1e-12,
    )

    # Exact dry mass closure over all dry species in table.dry_mass_mask
    mass_clean = sanitize_aero_mass(table, state.mass, minchk=True)
    dry_all = jnp.where(table.dry_mass_mask, mass_clean, 0.0)
    expected_pm25 = float(jnp.sum(dry_all * diag["FPM25"][None, :]))
    np.testing.assert_allclose(float(diag["PM25_TOT"]), expected_pm25, rtol=1e-12)
    np.testing.assert_allclose(float(diag["AWATER_INORG"]), 3.0, rtol=1e-6)

    # Exact CMAQ CB6r5-AE7 composite definitions (CMAQ_Chem_Control_cb6r5_ae7_aq.nml L641-700)
    f25 = np.asarray(diag["FPM25"])
    expected_na = 0.5 * f25[1] + (0.8373 * 1.2 + 0.0626 * 8.0 + 0.0023 * 3.0) * f25[2]
    expected_rcsoil = (2.49 * 0.4 + 2.42 * 0.2) * f25[1] + 8.0 * f25[2]
    expected_unspcrs = (0.7847 * 8.0 + 0.8729 * 3.0) * f25[2]
    np.testing.assert_allclose(float(diag["PM25_NA"]), expected_na, rtol=1e-6)
    np.testing.assert_allclose(float(diag["PM25_SOIL"]), expected_rcsoil, rtol=1e-6)
    np.testing.assert_allclose(float(diag["PM25_RCSOIL"]), expected_rcsoil, rtol=1e-6)
    np.testing.assert_allclose(float(diag["PM25_UNSPCRS"]), expected_unspcrs, rtol=1e-6)

    # Modal diameters are in [um] matching CMAQ ELMO WET_DG / DRY_DG (sub-micron for Aitken/Accum)
    assert 0.001 < float(diag["DG_DRY_AT"]) < 0.1
    assert 0.03 < float(diag["DG_DRY_AC"]) < 0.5
    assert float(diag["DG_WET_AC"]) > float(diag["DG_DRY_AC"])

    # Differentiability check: grad of PM25_TOT w.r.t. AeroState.mass is finite
    grad_mass = jax.grad(lambda m: compute_aelmo(table, AeroState(m, state.num, state.srf))["PM25_TOT"])(
        state.mass
    )
    assert np.all(np.isfinite(np.asarray(grad_mass)))

    # Save and reload compact evaluation output
    out_file = save_aconc_and_aelmo_npz(
        tmp_path / "eval_hour_0000.npz",
        gas_aconc=np.ones((2, 3, 4), dtype=np.float64),
        aelmo=diag,
        gas_species=["O3", "NO", "NO2", "CO"],
    )
    with np.load(out_file) as data:
        assert "gas_aconc" in data
        assert "aelmo_PM25_TOT" in data
        assert data["gas_aconc"].dtype == np.float32


def test_aelmo_ad_parity_vs_finite_differences():
    """Verify jax.grad parity against central finite differences for inlet and AELMO."""
    lnsg = np.log(np.array([1.7, 2.0, 2.2], dtype=np.float64))
    rhop = np.array([1500.0, 1700.0, 2200.0], dtype=np.float64)

    # Test each cutoff per mode (avoiding cross-mode sum cancellation in FD)
    for dg_m, d_lo, d_hi in [
        (np.array([25.0e-9, 150.0e-9, 1.0e-6], dtype=np.float64), 0.0, 0.1),
        (np.array([200.0e-9, 600.0e-9, 2.0e-6], dtype=np.float64), 0.0, 2.5),
        (np.array([300.0e-9, 1.0e-6, 3.0e-6], dtype=np.float64), 2.5, 10.0),
    ]:
        for arg_idx, x0, rel_eps in [(0, dg_m, 1e-5), (1, lnsg, 1e-5), (2, rhop, 1e-5)]:
            def fn_vec(x):
                args = [jnp.asarray(dg_m), jnp.asarray(lnsg), jnp.asarray(rhop)]
                args[arg_idx] = x
                return aero_inlet_fraction(*args, d_lo, d_hi)

            g_ad = np.asarray(jax.grad(lambda x: jnp.sum(fn_vec(x)))(jnp.asarray(x0)))
            g_fd = np.zeros_like(x0)
            for i in range(len(x0)):
                step = rel_eps * max(abs(x0[i]), 1e-12)
                xp = x0.copy()
                xm = x0.copy()
                xp[i] += step
                xm[i] -= step
                g_fd[i] = (
                    float(fn_vec(jnp.asarray(xp))[i]) - float(fn_vec(jnp.asarray(xm))[i])
                ) / (2.0 * step)
            np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-9)

    # Full compute_aelmo FD check w.r.t. active species mass, num, and srf
    table = load_aero_table()
    state = AeroState.from_modal_params(
        table,
        {"ASO4I": 0.3, "ASO4J": 4.0, "ANO3J": 2.0, "ANH4J": 1.8, "AH2OJ": 3.0, "ASOIL": 8.0},
    )
    g_m_ad = np.asarray(
        jax.grad(lambda m: compute_aelmo(table, AeroState(m, state.num, state.srf))["PM25_TOT"])(
            state.mass
        )
    )
    for spc_name, mode_idx in [("ASO4", 0), ("ASO4", 1), ("AH2O", 1), ("ASOIL", 2)]:
        idx = table.species_index[spc_name]
        eps = 1e-6
        mp = np.asarray(state.mass).copy()
        mm = np.asarray(state.mass).copy()
        mp[idx, mode_idx] += eps
        mm[idx, mode_idx] -= eps
        fd = (
            float(compute_aelmo(table, AeroState(jnp.asarray(mp), state.num, state.srf))["PM25_TOT"])
            - float(compute_aelmo(table, AeroState(jnp.asarray(mm), state.num, state.srf))["PM25_TOT"])
        ) / (2.0 * eps)
        np.testing.assert_allclose(g_m_ad[idx, mode_idx], fd, rtol=1e-5, atol=1e-9)

    # Zero-mass state must still yield strictly finite gradients
    zero_state = AeroState(
        mass=jnp.zeros_like(state.mass),
        num=jnp.zeros_like(state.num),
        srf=jnp.zeros_like(state.srf),
    )
    g_zero = jax.grad(
        lambda m: compute_aelmo(table, AeroState(m, zero_state.num, zero_state.srf))["PM25_TOT"]
    )(zero_state.mass)
    assert np.all(np.isfinite(np.asarray(g_zero)))
