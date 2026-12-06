"""Fortran-first parity, AD, and physics-invariant tests for CMAQ v6.0 SSEMIS."""

from __future__ import annotations

from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.ssemis import (
    SSEMIS_COARSE_DRY_FRAC,
    SSEMIS_COARSE_NAMES,
    SSEMIS_FINE_DRY_FRAC,
    SSEMIS_FINE_NAMES,
    add_seaspray_to_aero_emis,
    compute_ssemis,
)
from cmaq_jax.state import AeroState

jax.config.update("jax_enable_x64", True)

_ROOT = Path(__file__).resolve().parents[1]
_FORTRAN_BIN = _ROOT / "reference" / "fortran_ssemis" / "build" / "eval_ssemis"

# Mapping from SSEMIS_FINE_NAMES / SSEMIS_COARSE_NAMES to 0-based indices in CMAQ's
# 18-species sea_spc array (AERO_DATA.F L567-584):
# 0:SO4, 1:CL, 2:NA, 3:CA, 4:MG, 5:K, 6:SEACAT, 7..14:toxics, 15:SEAST, 16:BR, 17:H2O
_FINE_TO_SEA_SPC_IDX = (0, 1, 2, 3, 4, 5, 15, 17)
_COARSE_TO_SEA_SPC_IDX = (0, 1, 6, 17)


def _run_fortran_ssemis(cases: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run untouched CMAQ v6.0 SSEMIS.F via standalone gfortran harness."""
    if not _FORTRAN_BIN.is_file():
        pytest.skip(f"Fortran reference harness not present: {_FORTRAN_BIN}")
    lines = [str(len(cases))]
    for row in cases:
        lines.append(" ".join(f"{float(v):.16e}" for v in row))
    proc = subprocess.run(
        [str(_FORTRAN_BIN)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [
        [float(tok) for tok in line.split()]
        for line in proc.stdout.strip().splitlines()
        if line.strip()
    ]
    arr = np.asarray(rows, dtype=np.float64)
    assert arr.shape == (len(cases), 40)
    ssoutm_fine = arr[:, :18]      # [g m^-3 s^-1]
    ssoutm_coarse = arr[:, 18:36]  # [g m^-3 s^-1]
    factnum_jk = arr[:, 36:38]     # [m^-3]
    factsrf_jk = arr[:, 38:40]     # [m^-1]
    return ssoutm_fine, ssoutm_coarse, factnum_jk, factsrf_jk


def test_ssemis_fortran_parity() -> None:
    """Verify exact forward parity against untouched CMAQ v6.0 SSEMIS.F."""
    # Columns: ofrac, sfrac, pres [Pa], temp [K], qv [kg/kg], u10 [m/s], tseasfc [K], dz1 [m]
    cases = np.array(
        [
            # Open ocean, moderate wind, warm SST, ~75% RH
            [1.0, 0.0, 101325.0, 298.0, 0.015, 8.5, 300.0, 35.0],
            # Coastal surf + open ocean, light wind, high RH (~94%, fine-table branch >0.90)
            [0.6, 0.025, 100800.0, 295.0, 0.0156, 3.2, 297.5, 28.0],
            # Gale wind > 20 m/s cap, very high RH (>99% clamp)
            [0.95, 0.01, 99500.0, 290.0, 0.014, 25.0, 288.0, 42.0],
            # Cold below-freezing air (ice esat branch), low RH (<45% clamp), cold SST (<0C clamp)
            [0.8, 0.0, 102000.0, 268.0, 0.0008, 12.0, 271.0, 30.0],
            # Pure surf zone, moderate wind, ~85% RH
            [0.0, 0.02, 101000.0, 299.0, 0.018, 6.0, 301.0, 20.0],
            # Land cell (ofrac + sfrac == 0)
            [0.0, 0.0, 101325.0, 298.0, 0.012, 10.0, 298.0, 35.0],
            # Mid-RH 55% boundary check
            [0.5, 0.005, 100500.0, 293.0, 0.008, 15.0, 294.0, 50.0],
        ],
        dtype=np.float64,
    )

    f_fine, f_coarse, f_fnum, f_fsrf = _run_fortran_ssemis(cases)

    ss = compute_ssemis(
        ofrac=cases[:, 0],
        sfrac=cases[:, 1],
        pres=cases[:, 2],
        temp=cases[:, 3],
        qv=cases[:, 4],
        u10=cases[:, 5],
        tseasfc=cases[:, 6],
        dz1=cases[:, 7],
    )

    # Convert Fortran [g m^-3 s^-1] -> [ug m^-3 s^-1] for CB6r5-AE7 active species
    ref_j = f_fine[:, list(_FINE_TO_SEA_SPC_IDX)] * 1.0e6
    ref_k = f_coarse[:, list(_COARSE_TO_SEA_SPC_IDX)] * 1.0e6

    # Note: untouched SSEMIS.F has explicit REAL(..., 4) casts on C80, RHOSW, XSW,
    # and (1 - XSW); at RH=0.99, dry-volume subtraction amplifies the REAL(4) cast
    # on (1 - XSW) by ~67x (~2.9e-6 on factsrf).
    np.testing.assert_allclose(np.asarray(ss.mass_j), ref_j, rtol=2.0e-6, atol=1.0e-18)
    np.testing.assert_allclose(np.asarray(ss.mass_k), ref_k, rtol=2.0e-6, atol=1.0e-18)
    np.testing.assert_allclose(np.asarray(ss.factnum[:, 1:3]), f_fnum, rtol=2.0e-6, atol=1.0e-18)
    np.testing.assert_allclose(np.asarray(ss.factsrf[:, 1:3]), f_fsrf, rtol=5.0e-6, atol=1.0e-18)

    # Land cell must be identically zero
    assert np.all(np.asarray(ss.mass_j[5]) == 0.0)
    assert np.all(np.asarray(ss.mass_k[5]) == 0.0)
    assert np.all(np.asarray(ss.num[5]) == 0.0)
    assert np.all(np.asarray(ss.srf[5]) == 0.0)


def test_ssemis_grad_parity_vs_fd() -> None:
    """Verify jax.grad parity against centered finite differences (including zero-wind/land AD safety)."""
    def _loss(ofrac, sfrac, pres, temp, qv, u10, tseasfc, dz1):
        ss = compute_ssemis(
            ofrac, sfrac, pres, temp, qv, u10, tseasfc, dz1, smooth_rh_interp=True
        )
        return (
            jnp.sum(ss.mass_j)
            + jnp.sum(ss.mass_k)
            + 1.0e-6 * jnp.sum(ss.num)
            + 1.0e6 * jnp.sum(ss.srf)
        )

    # Active coastal cell in smooth interior (RH ~ 0.78, 0 < u10 < 20, sst > 0)
    args = (
        jnp.asarray(0.75),
        jnp.asarray(0.015),
        jnp.asarray(101000.0),
        jnp.asarray(296.0),
        jnp.asarray(0.0138),
        jnp.asarray(7.5),
        jnp.asarray(298.5),
        jnp.asarray(32.0),
    )
    grads = jax.grad(_loss, argnums=tuple(range(len(args))))(*args)

    for i, (val, g_ad) in enumerate(zip(args, grads)):
        eps = float(max(abs(float(val)) * 1.0e-6, 1.0e-8))
        args_p = list(args)
        args_m = list(args)
        args_p[i] = val + eps
        args_m[i] = val - eps
        g_fd = float((_loss(*args_p) - _loss(*args_m)) / (2.0 * eps))
        assert np.isfinite(float(g_ad)), f"Non-finite gradient for arg {i}"
        np.testing.assert_allclose(float(g_ad), g_fd, rtol=1.0e-4, atol=1.0e-9)

    # Zero-wind & land cells must produce finite (zero) gradients with zero NaNs
    for bad_args in [
        (0.0, 0.0, 101325.0, 298.0, 0.015, 0.0, 298.0, 35.0),
        (1.0, 0.0, 101325.0, 298.0, 0.015, 0.0, 298.0, 35.0),
        (0.0, 0.02, 101325.0, 298.0, 0.015, 0.0, 298.0, 35.0),
    ]:
        g_zero = jax.grad(_loss, argnums=tuple(range(8)))(
            *[jnp.asarray(x, dtype=jnp.float64) for x in bad_args]
        )
        assert all(np.isfinite(float(g)) for g in g_zero)


def test_ssemis_physics_invariants_and_aero_emis_addition() -> None:
    """Verify dry speciation conservation, positivity, u10=20 cap, and AeroState injection."""
    # Dry mass speciation excluding tracer ASEAST (index 6) sums to 1.0
    np.testing.assert_allclose(sum(SSEMIS_FINE_DRY_FRAC[:6]), 1.0, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(sum(SSEMIS_COARSE_DRY_FRAC), 1.0, rtol=0.0, atol=1.0e-12)
    assert len(SSEMIS_FINE_NAMES) == 8
    assert len(SSEMIS_COARSE_NAMES) == 4

    # u10 capping at 20 m/s
    ss20 = compute_ssemis(1.0, 0.0, 101325.0, 298.0, 0.015, 20.0, 300.0, 35.0)
    ss35 = compute_ssemis(1.0, 0.0, 101325.0, 298.0, 0.015, 35.0, 300.0, 35.0)
    np.testing.assert_allclose(np.asarray(ss20.mass_j), np.asarray(ss35.mass_j), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(ss20.mass_k), np.asarray(ss35.mass_k), rtol=0.0, atol=0.0)

    # Non-negativity & Aitken mode strictly zero
    assert float(ss20.num[0]) == 0.0 and float(ss20.srf[0]) == 0.0
    assert float(ss20.num[1]) > 0.0 and float(ss20.num[2]) > 0.0
    assert float(ss20.srf[1]) > 0.0 and float(ss20.srf[2]) > 0.0

    # Injection into 3D multi-layer AeroState modifies only layer 0
    model = CB6r5Model.from_def()
    aero_table = build_aero_mech_map(model.mech).aero_table
    ny, nx, n_lays = 2, 3, 4
    ae0 = AeroState(
        mass=jnp.zeros((n_lays, ny, nx, aero_table.n_aerospc, 3), dtype=jnp.float64),
        num=jnp.zeros((n_lays, ny, nx, 3), dtype=jnp.float64),
        srf=jnp.zeros((n_lays, ny, nx, 3), dtype=jnp.float64),
    )
    ss_grid = compute_ssemis(
        ofrac=jnp.full((ny, nx), 0.8),
        sfrac=jnp.full((ny, nx), 0.01),
        pres=jnp.full((ny, nx), 101000.0),
        temp=jnp.full((ny, nx), 298.0),
        qv=jnp.full((ny, nx), 0.015),
        u10=jnp.full((ny, nx), 9.0),
        tseasfc=jnp.full((ny, nx), 300.0),
        dz1=jnp.full((ny, nx), 35.0),
    )
    ae1 = add_seaspray_to_aero_emis(ae0, ss_grid, aero_table)
    assert ae1.mass.shape == ae0.mass.shape
    assert float(jnp.max(jnp.abs(ae1.mass[1:]))) == 0.0
    assert float(jnp.sum(ae1.mass[0, :, :, aero_table.ana_idx, 1])) > 0.0
    assert float(jnp.sum(ae1.mass[0, :, :, aero_table.aseacat_idx, 2])) > 0.0
    assert aero_table.aseast_idx is not None
    assert float(jnp.sum(ae1.mass[0, :, :, aero_table.aseast_idx, 1])) > 0.0
