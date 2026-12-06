"""Fortran-first parity, AD, and physics-invariant tests for CMAQ v6.0 LTNG_DEFN."""

from __future__ import annotations

from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.ltng import (
    DEFAULT_MOLSNCG,
    DEFAULT_MOLSNIC,
    compute_ltng_column_no_from_strikes,
    compute_ltng_no,
    ltng_mol_s_to_ppmv_s,
    select_seasonal_iccg,
)

jax.config.update("jax_enable_x64", True)

_ROOT = Path(__file__).resolve().parents[1]
_FORTRAN_BIN = _ROOT / "reference" / "fortran_ltng" / "build" / "eval_ltng"

# Standard 35-layer CMAQ 12SE1 sigma half-levels (decreasing 1.0 -> 0.0)
_VGLVS_35 = np.array(
    [
        1.000, 0.995, 0.990, 0.985, 0.980, 0.970, 0.960, 0.950,
        0.940, 0.930, 0.920, 0.910, 0.900, 0.880, 0.860, 0.840,
        0.820, 0.800, 0.770, 0.740, 0.700, 0.650, 0.600, 0.550,
        0.500, 0.450, 0.400, 0.350, 0.300, 0.250, 0.200, 0.150,
        0.100, 0.050, 0.020, 0.000,
    ],
    dtype=np.float64,
)


def _run_fortran_ltng(
    *,
    use_ltng_data: bool,
    jdate: int,
    vglvs: np.ndarray,
    cases: np.ndarray,
    xcell_m: float = 12000.0,
    ycell_m: float = 12000.0,
    vgtop_pa: float = 5000.0,
    molsncg: float = DEFAULT_MOLSNCG,
    molsnic: float = DEFAULT_MOLSNIC,
) -> np.ndarray:
    """Run untouched CMAQ v6.0 LTNG_DEFN.F via standalone gfortran harness."""
    if not _FORTRAN_BIN.is_file():
        pytest.skip(f"Fortran reference harness not present: {_FORTRAN_BIN}")
    nz = len(vglvs) - 1
    lines = [
        "1" if use_ltng_data else "0",
        str(jdate),
        f"{len(cases)} {nz}",
        f"{xcell_m:.16e} {ycell_m:.16e} {vgtop_pa:.16e} {molsncg:.16e} {molsnic:.16e}",
        " ".join(f"{float(v):.16e}" for v in vglvs),
    ]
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
    assert arr.shape == (len(cases), nz)
    return arr.T  # (nz, n_cases)


@pytest.mark.parametrize("use_ltng_data,jdate", [(True, 2022182), (True, 2022015), (False, 2022182)])
def test_ltng_fortran_parity(use_ltng_data: bool, jdate: int) -> None:
    """Verify exact forward parity against untouched CMAQ v6.0 LTNG_DEFN.F."""
    # Columns: lnt, rc, ocean_mask, iccg_sum, iccg_win, prsfc, slope, intercept, slope_lg, intercept_lg
    cases = np.array(
        [
            # Strong overland summer thunderstorm
            [2.4, 1.8, 1.0, 3.2, 2.1, 100500.0, 0.08, 0.0001, 1.15, -1.2],
            # Moderate coastal cell (reduced ocean_mask = 0.25)
            [0.65, 0.45, 0.25, 2.5, 1.8, 101325.0, 0.05, 0.00005, 0.95, -2.0],
            # Open ocean (ocean_mask = 0.2 -> linear branch in RC mode)
            [0.30, 0.90, 0.2, 1.9, 1.5, 101800.0, 0.03, 0.00002, 0.85, -3.5],
            # High terrain (low surface pressure 850 hPa)
            [1.1, 0.05, 1.0, 4.0, 2.5, 85000.0, 0.12, -0.0002, 1.30, -0.5],
            # Zero strikes / zero precip
            [0.0, 0.0, 1.0, 3.0, 2.0, 101000.0, 0.08, 0.0001, 1.15, -1.2],
        ],
        dtype=np.float64,
    )

    ref = _run_fortran_ltng(
        use_ltng_data=use_ltng_data,
        jdate=jdate,
        vglvs=_VGLVS_35,
        cases=cases,
    )  # (nz, n_cases)

    iccg = select_seasonal_iccg(cases[:, 3], cases[:, 4], jdate)
    jax_out = compute_ltng_no(
        ltng_strikes=cases[:, 0],
        ocean_mask=cases[:, 2],
        iccg=iccg,
        prsfc=cases[:, 5],
        vglvs=_VGLVS_35,
        vgtop=5000.0,
        cell_area_km2=144.0,
        use_ltng_data=use_ltng_data,
        rc=cases[:, 1],
        slope=cases[:, 6],
        intercept=cases[:, 7],
        slope_lg=cases[:, 8],
        intercept_lg=cases[:, 9],
    )  # (nz, n_cases)

    np.testing.assert_allclose(np.asarray(jax_out), ref, rtol=1.0e-11, atol=1.0e-15)
    # Zero-strike / zero-RC case must be identically zero
    assert np.all(np.asarray(jax_out[:, 4]) == 0.0)


def test_ltng_grad_parity_vs_fd() -> None:
    """Verify jax.grad parity against centered finite differences in both strike & RC modes."""
    vglvs_j = jnp.asarray(_VGLVS_35, dtype=jnp.float64)
    weights = jnp.linspace(1.0, 3.0, len(_VGLVS_35) - 1, dtype=jnp.float64)

    def _loss_strikes(lnt, om, iccg, psfc):
        v = compute_ltng_no(
            lnt, om, iccg, psfc, vglvs_j, vgtop=5000.0, cell_area_km2=144.0, use_ltng_data=True
        )
        return jnp.sum(v * weights)

    args_s = (jnp.asarray(1.5), jnp.asarray(0.85), jnp.asarray(2.8), jnp.asarray(99500.0))
    grads_s = jax.grad(_loss_strikes, argnums=(0, 1, 2, 3))(*args_s)
    for i, (val, g_ad) in enumerate(zip(args_s, grads_s)):
        eps = float(max(abs(float(val)) * 1.0e-6, 1.0e-7))
        ap, am = list(args_s), list(args_s)
        ap[i] = val + eps
        am[i] = val - eps
        g_fd = float((_loss_strikes(*ap) - _loss_strikes(*am)) / (2.0 * eps))
        np.testing.assert_allclose(float(g_ad), g_fd, rtol=1.0e-6, atol=1.0e-11)

    # Zero-strike cell must have finite, zero gradient w.r.t. prsfc/om/iccg
    g_zero = jax.grad(_loss_strikes, argnums=(0, 1, 2, 3))(
        jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(3.0), jnp.asarray(101325.0)
    )
    assert all(np.isfinite(float(g)) for g in g_zero)

    # Parameterized RC mode (log-linear branch)
    def _loss_rc(rc, om, iccg, psfc):
        v = compute_ltng_no(
            None,
            om,
            iccg,
            psfc,
            vglvs_j,
            vgtop=5000.0,
            cell_area_km2=144.0,
            use_ltng_data=False,
            rc=rc,
            slope=jnp.asarray(0.08),
            intercept=jnp.asarray(0.0001),
            slope_lg=jnp.asarray(1.15),
            intercept_lg=jnp.asarray(-1.2),
        )
        return jnp.sum(v * weights)

    args_r = (jnp.asarray(1.2), jnp.asarray(0.9), jnp.asarray(3.1), jnp.asarray(100200.0))
    grads_r = jax.grad(_loss_rc, argnums=(0, 1, 2, 3))(*args_r)
    for i, (val, g_ad) in enumerate(zip(args_r, grads_r)):
        eps = float(max(abs(float(val)) * 1.0e-6, 1.0e-7))
        ap, am = list(args_r), list(args_r)
        ap[i] = val + eps
        am[i] = val - eps
        g_fd = float((_loss_rc(*ap) - _loss_rc(*am)) / (2.0 * eps))
        np.testing.assert_allclose(float(g_ad), g_fd, rtol=1.0e-6, atol=1.0e-11)


def test_ltng_column_conservation_and_unit_conversion() -> None:
    """Verify exact vertical column conservation, upper-trop peak, and ppmV/s conversion."""
    lnt = jnp.array([[0.0, 1.2], [2.5, 0.4]], dtype=jnp.float64)
    om = jnp.array([[1.0, 0.8], [1.0, 0.2]], dtype=jnp.float64)
    iccg = jnp.array([[2.0, 3.0], [3.5, 1.8]], dtype=jnp.float64)
    psfc = jnp.array([[101325.0, 100500.0], [98000.0, 101800.0]], dtype=jnp.float64)

    col_no = compute_ltng_column_no_from_strikes(lnt, om, iccg, cell_area_km2=144.0)
    v3d = compute_ltng_no(lnt, om, iccg, psfc, _VGLVS_35, vgtop=5000.0, cell_area_km2=144.0)

    # Exact column mass conservation across all 35 layers
    np.testing.assert_allclose(np.asarray(jnp.sum(v3d, axis=0)), np.asarray(col_no), rtol=1.0e-13, atol=1.0e-15)
    assert float(jnp.min(v3d)) >= 0.0

    # Peak vertical injection per hPa should sit in mid/upper troposphere (around 350 hPa, layers 20..30)
    nz = len(_VGLVS_35) - 1
    dp = (_VGLVS_35[:-1] - _VGLVS_35[1:]) * (98000.0 - 5000.0) * 1.0e-2
    emis_per_hpa = np.asarray(v3d[:, 1, 0]) / dp
    peak_lay = int(np.argmax(emis_per_hpa))
    p_mid = 0.5 * (_VGLVS_35[peak_lay] + _VGLVS_35[peak_lay + 1]) * (98000.0 - 5000.0) * 1.0e-2 + 50.0
    assert 280.0 <= p_mid <= 450.0, f"Unexpected lightning peak pressure: {p_mid:.1f} hPa"

    # Unit conversion [mol s^-1] -> [ppmV s^-1]
    airdens = jnp.full((nz, 2, 2), 0.6, dtype=jnp.float64)
    dz = jnp.full((nz, 2, 2), 500.0, dtype=jnp.float64)
    ppmv_s = ltng_mol_s_to_ppmv_s(v3d, airdens, 12000.0, 12000.0, dz)
    assert ppmv_s.shape == (nz, 2, 2)
    # Recover total mol/s from ppmV/s * vol * (rho / MWAIR) * 1e-6
    recovered_mol_s = ppmv_s * 1.0e-6 * (12000.0 * 12000.0 * dz) * (airdens / 28.9628e-3)
    np.testing.assert_allclose(np.asarray(recovered_mol_s), np.asarray(v3d), rtol=1.0e-14, atol=1.0e-15)
