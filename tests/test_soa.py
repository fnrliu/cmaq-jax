"""Verification suite for differentiable CMAQ v6.0 ORGAER (``cmaq_jax.soa``).

Tests cover:
1. Static ``SoaTable`` metadata parity with CMAQ ``ORG_DEFN.F`` & ``cb6r5_ae7_aq``.
2. 1D RTSAFE ``solve_orgmoles`` precision (< 1e-13 residual across 20+ decades,
   including ultra-low-OA near-threshold regimes) and 1D IFT ``@jax.custom_vjp``
   gradient verification against centered finite differences.
3. Forward parity against untouched CMAQ v6.0 Fortran (``reference/fortran_soa``)
   across urban, biogenic/isoprene-rich, low-OA/clean, below-threshold, cold/warm T,
   high/low/capped RH, and evaporation-dominated regimes.
4. Strict mass conservation, non-negativity, and thermodynamic monotonicity invariants.
5. End-to-end ``jax.grad`` vs centered finite differences (through 1D IFT custom VJP,
   ``HCOND3``, modal redistribution, ``AORGH2O``, and wet/dry ``GETPAR``).
6. Zero-NaN degenerate edge cases (zero OA/vapors/APOC/num/srf, below-threshold,
   extreme T/RH).
7. 3D ``(4, 8, 8)`` ``jax.jit`` + ``jax.vmap`` Fortran parity & batched gradient test.
"""

from __future__ import annotations

from dataclasses import replace
import struct
import subprocess
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from cmaq_jax.aero_data import (
    CONMIN,
    DEFAULT_AE_NML_PATH,
    IACC,
    IAIT,
    MIN_M2CONC,
    MIN_NUMCONC,
    PI,
    AeroState,
    AeroTable,
    load_aero_table,
)
from cmaq_jax.soa import (
    CONVFAC_298,
    DEFAULT_GC_NML_PATH,
    DEFAULT_NR_NML_PATH,
    KAPPA_MIN,
    THRESHMIN,
    SoaTable,
    calc_cstar,
    load_soa_table,
    soa_residual,
    soa_step,
    solve_orgmoles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_DIR = REPO_ROOT / "reference" / "fortran_soa"
FORTRAN_BIN_F64 = FORTRAN_DIR / "build" / "eval_soa"
FORTRAN_BIN_F32 = FORTRAN_DIR / "build" / "eval_soa_f32"


# ---------------------------------------------------------------------------
# Fixtures & Fortran reference harness runner
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def aero_table() -> AeroTable:
    return load_aero_table()


@pytest.fixture(scope="module")
def soa_table(aero_table: AeroTable) -> SoaTable:
    return load_soa_table(aero_table)


@pytest.fixture(scope="module")
def fortran_bins() -> tuple[Path, Path]:
    if not FORTRAN_BIN_F64.exists() or not FORTRAN_BIN_F32.exists():
        if not FORTRAN_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(["make", "-C", str(FORTRAN_DIR)], check=True)
    return FORTRAN_BIN_F64, FORTRAN_BIN_F32


def run_fortran_soa(
    binary: Path,
    states: list[AeroState],
    og_list: list[np.ndarray],
    rog_list: list[np.ndarray],
    temps: list[float],
    press: list[float],
    rhs: list[float],
    dts: list[float],
    minchks: list[bool] | None = None,
) -> dict[str, np.ndarray]:
    """Run compiled CMAQ v6.0 ``eval_soa`` binary on a batch of cells."""
    n_cells = len(states)
    n_spc = int(states[0].mass.shape[0])
    n_oa = int(og_list[0].shape[0])
    if minchks is None:
        minchks = [True] * n_cells

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.bin"
        out_path = Path(tmpdir) / "out.bin"

        with in_path.open("wb") as fh:
            fh.write(struct.pack("<iii", n_cells, n_spc, n_oa))
            for i in range(n_cells):
                mass_np = np.asarray(states[i].mass, dtype=np.float64)
                num_np = np.asarray(states[i].num, dtype=np.float64)
                srf_np = np.asarray(states[i].srf, dtype=np.float64)
                og_np = np.asarray(og_list[i], dtype=np.float64)
                rog_np = np.asarray(rog_list[i], dtype=np.float64)
                # Fortran reads ((MASS(S,M), M=1,3), S=1,N_AEROSPC) => C-order (N_AEROSPC, 3)
                fh.write(np.ascontiguousarray(mass_np, dtype="<f8").tobytes())
                fh.write(np.ascontiguousarray(num_np, dtype="<f8").tobytes())
                fh.write(np.ascontiguousarray(srf_np, dtype="<f8").tobytes())
                fh.write(np.ascontiguousarray(og_np, dtype="<f8").tobytes())
                fh.write(np.ascontiguousarray(rog_np, dtype="<f8").tobytes())
                fh.write(
                    struct.pack(
                        "<ddddi",
                        float(temps[i]),
                        float(press[i]),
                        float(rhs[i]),
                        float(dts[i]),
                        1 if minchks[i] else 0,
                    )
                )

        subprocess.run(
            [
                str(binary),
                str(in_path),
                str(out_path),
                str(DEFAULT_GC_NML_PATH),
                str(DEFAULT_AE_NML_PATH),
                str(DEFAULT_NR_NML_PATH),
            ],
            check=True,
            capture_output=True,
        )

        raw = out_path.read_bytes()

    offset = 0
    out_n_cells, out_n_spc, out_n_oa = struct.unpack_from("<iii", raw, offset)
    offset += 12
    assert (out_n_cells, out_n_spc, out_n_oa) == (n_cells, n_spc, n_oa)

    mass_out = np.zeros((n_cells, n_spc, 3), dtype=np.float64)
    num_out = np.zeros((n_cells, 3), dtype=np.float64)
    srf_out = np.zeros((n_cells, 3), dtype=np.float64)
    og_out = np.zeros((n_cells, n_oa), dtype=np.float64)
    dg_out = np.zeros((n_cells, 3), dtype=np.float64)
    lnsg_out = np.zeros((n_cells, 3), dtype=np.float64)
    m0_out = np.zeros((n_cells, 3), dtype=np.float64)
    m2_out = np.zeros((n_cells, 3), dtype=np.float64)
    m3_out = np.zeros((n_cells, 3), dtype=np.float64)
    mmass_out = np.zeros((n_cells, 3), dtype=np.float64)
    dens_out = np.zeros((n_cells, 3), dtype=np.float64)

    def _read_arr(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal offset
        n_el = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f8", count=n_el, offset=offset).reshape(shape).copy()
        offset += 8 * n_el
        return arr

    for i in range(n_cells):
        mass_out[i] = _read_arr((n_spc, 3))
        num_out[i] = _read_arr((3,))
        srf_out[i] = _read_arr((3,))
        og_out[i] = _read_arr((n_oa,))
        dg_out[i] = _read_arr((3,))
        lnsg_out[i] = _read_arr((3,))
        m0_out[i] = _read_arr((3,))
        m2_out[i] = _read_arr((3,))
        m3_out[i] = _read_arr((3,))
        mmass_out[i] = _read_arr((3,))
        dens_out[i] = _read_arr((3,))

    assert offset == len(raw)
    return {
        "mass": mass_out,
        "num": num_out,
        "srf": srf_out,
        "og_conc": og_out,
        "dg": dg_out,
        "lnsg": lnsg_out,
        "m0": m0_out,
        "m2": m2_out,
        "m3": m3_out,
        "modal_mass": mmass_out,
        "dens": dens_out,
    }


# ---------------------------------------------------------------------------
# Regime case builders
# ---------------------------------------------------------------------------
def _make_regime_cases(
    aero_table: AeroTable,
    soa_table: SoaTable,
) -> list[tuple[str, AeroState, np.ndarray, np.ndarray, float, float, float, float]]:
    """Build representative atmospheric regimes covering all ORGAER pathways."""
    cases = []

    # 1. Urban polluted (high POA, VBS primary+oxidized in I+J, aromatics, PCSO, oligomers)
    st_urban = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.4, "ASO4J": 5.5, "ANO3J": 3.0, "ANH4J": 2.4, "AH2OJ": 4.0,
            "AECI": 0.5, "AECJ": 1.2,
            "APOCI": 0.8, "APOCJ": 4.5, "APNCOMI": 0.3, "APNCOMJ": 2.0,
            "ALVPO1I": 0.25, "ALVPO1J": 1.2, "ASVPO1I": 0.15, "ASVPO1J": 0.9,
            "ASVPO2I": 0.08, "ASVPO2J": 0.5, "ASVPO3J": 0.2, "AIVPO1J": 0.05,
            "ALVOO1I": 0.10, "ALVOO1J": 1.1, "ALVOO2I": 0.07, "ALVOO2J": 0.8,
            "ASVOO1I": 0.05, "ASVOO1J": 0.6, "ASVOO2I": 0.03, "ASVOO2J": 0.3,
            "AAVB1J": 0.6, "AAVB2J": 0.9, "AAVB3J": 0.4, "AAVB4J": 0.1,
            "AOLGAJ": 1.5, "AOLGBJ": 0.4, "APCSOJ": 0.8,
            "ASOIL": 4.0, "ACORS": 2.0,
        },
        dg_dry=(22.0e-9, 110.0e-9, 900.0e-9),
        sigma_g=(1.70, 1.95, 2.15),
    )
    og_urban = np.asarray(
        soa_table.vapors_from_dict(
            {
                "VLVPO1": 0.4, "VSVPO1": 1.8, "VSVPO2": 4.0, "VSVPO3": 8.0, "VIVPO1": 12.0,
                "VLVOO1": 0.5, "VLVOO2": 1.2, "VSVOO1": 2.5, "VSVOO2": 3.5, "VSVOO3": 6.0,
                "SVAVB1": 0.3, "SVAVB2": 1.5, "SVAVB3": 2.8, "SVAVB4": 5.0,
                "LVPCSOG": 0.2, "SVMT1": 0.05, "SVMT2": 0.1,
            }
        )
    )
    rog_urban = np.asarray(soa_table.counters_from_dict({"PCSOARXN": 2.5e-4, "TRPRXN": 5.0e-5}))
    cases.append(("urban", st_urban, og_urban, rog_urban, 298.15, 101325.0, 0.65, 300.0))

    # 2. Biogenic / isoprene-rich (high monoterpenes, isoprene, sesquiterpenes, AISO3, AOLGB)
    st_bio = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.1, "ASO4J": 2.8, "ANH4J": 0.9, "AH2OJ": 3.5,
            "APOCJ": 0.4, "APNCOMJ": 0.3,
            "AMT1J": 0.6, "AMT2J": 0.5, "AMT3J": 0.4, "AMT4J": 0.3,
            "AMT5J": 0.15, "AMT6J": 0.05, "AMTNO3J": 0.45,
            "AISO1J": 0.3, "AISO2J": 0.7, "AISO3J": 3.2,
            "ASQTJ": 0.8, "AOLGBJ": 2.4, "AGLYJ": 0.5, "AMTHYDJ": 0.6, "AORGCJ": 0.9,
        },
        dg_dry=(18.0e-9, 130.0e-9, 750.0e-9),
        sigma_g=(1.68, 2.02, 2.20),
    )
    og_bio = np.asarray(
        soa_table.vapors_from_dict(
            {
                "SVMT1": 0.15, "SVMT2": 0.4, "SVMT3": 0.9, "SVMT4": 2.5,
                "SVMT5": 5.0, "SVMT6": 9.0, "MTNO3": 3.2,
                "SVISO1": 8.0, "SVISO2": 1.6, "SVSQT": 2.4,
            }
        )
    )
    rog_bio = np.asarray(
        soa_table.counters_from_dict({"TRPRXN": 1.2e-3, "ISOPRXN": 3.5e-3, "SESQRXN": 2.0e-4})
    )
    cases.append(("biogenic_isoprene", st_bio, og_bio, rog_bio, 301.0, 99500.0, 0.78, 300.0))

    # 3. Low-OA / clean remote background (very low POA, still above threshold)
    st_clean = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.05, "ASO4J": 0.4, "ANH4J": 0.15, "AH2OJ": 0.25,
            "APOCJ": 1.0e-4, "APNCOMJ": 5.0e-5,
            "AMT1J": 2.0e-4, "AISO2J": 1.0e-4,
        },
        dg_dry=(16.0e-9, 85.0e-9, 600.0e-9),
        sigma_g=(1.70, 1.98, 2.20),
    )
    og_clean = np.asarray(
        soa_table.vapors_from_dict({"SVMT1": 2.0e-3, "SVMT2": 5.0e-3, "SVISO2": 1.0e-2})
    )
    rog_clean = np.asarray(soa_table.counters_from_dict({"TRPRXN": 1.0e-6}))
    cases.append(("low_oa_clean", st_clean, og_clean, rog_clean, 290.0, 95000.0, 0.45, 300.0))

    # 4. Ultra-clean strictly below threshold (totorgnv < 1e-19 & threshold < 1)
    st_below = AeroState.from_modal_params(
        aero_table,
        {"ASO4I": 0.05, "ASO4J": 0.8, "ANH4J": 0.3, "AH2OJ": 0.4},
        dg_dry=(15.0e-9, 80.0e-9, 600.0e-9),
        sigma_g=(1.70, 2.00, 2.20),
    )
    og_below = np.asarray(
        soa_table.vapors_from_dict({"SVMT4": 0.5, "SVMT5": 2.0, "SVISO1": 1.0})
    )
    rog_below = np.zeros(soa_table.n_oa, dtype=np.float64)
    cases.append(("below_threshold", st_below, og_below, rog_below, 298.0, 101325.0, 0.50, 300.0))

    # 5. Cold winter regime (245 K: very low C*, strong condensation into I+J)
    cases.append(("cold_245K", st_urban, og_urban, rog_urban, 245.0, 98000.0, 0.60, 300.0))

    # 6. Warm summer regime (315 K: high C*, strong evaporation from I+J)
    st_evap = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.2, "ASO4J": 3.0, "ANH4J": 1.0, "AH2OJ": 1.0,
            "APOCI": 0.2, "APOCJ": 1.0, "APNCOMI": 0.1, "APNCOMJ": 0.5,
            "ALVPO1I": 0.6, "ALVPO1J": 2.0, "ASVPO1I": 0.8, "ASVPO1J": 2.5,
            "ASVPO2I": 0.5, "ASVPO2J": 2.0, "ASVOO1I": 0.4, "ASVOO1J": 1.8,
            "AMT3J": 1.5, "AMT4J": 2.0, "AAVB2J": 1.2, "AAVB3J": 1.5,
        },
        dg_dry=(24.0e-9, 115.0e-9, 700.0e-9),
        sigma_g=(1.72, 1.96, 2.18),
    )
    og_evap = np.asarray(soa_table.vapors_from_dict({"VSVPO1": 0.05, "SVMT3": 0.02}))
    rog_evap = np.zeros(soa_table.n_oa, dtype=np.float64)
    cases.append(("warm_315K_evap", st_evap, og_evap, rog_evap, 315.0, 101325.0, 0.30, 300.0))

    # 7. Low RH (0.15)
    cases.append(("low_rh_015", st_bio, og_bio, rog_bio, 295.0, 101325.0, 0.15, 300.0))

    # 8. High RH (0.92: large AORGH2O uptake)
    cases.append(("high_rh_092", st_bio, og_bio, rog_bio, 295.0, 101325.0, 0.92, 300.0))

    # 9. Capped RH (0.99 -> internally capped at 0.95)
    cases.append(("capped_rh_099", st_bio, og_bio, rog_bio, 295.0, 101325.0, 0.99, 300.0))

    return cases


# ---------------------------------------------------------------------------
# 1. Table & unit conversion tests
# ---------------------------------------------------------------------------
def test_soa_table_cb6r5_ae7_structure(aero_table: AeroTable, soa_table: SoaTable):
    """Verify exact CB6r5-AE7 OA species count, ordering, and vapor/counter mapping."""
    assert soa_table.n_oa == 33
    assert soa_table.n_oa_nontracers == 33
    assert soa_table.n_svol == 25
    assert soa_table.n_svol_nontracers == 25

    nonvol_names = {
        name for name, nv in zip(soa_table.oa_names, np.asarray(soa_table.is_nonvol)) if nv
    }
    assert nonvol_names == {
        "APOC", "APNCOM", "AISO3", "AOLGA", "AOLGB", "AORGC", "AMTHYD", "AGLY"
    }

    # Check vapor ppm <-> ug/m^3 roundtrip
    airdens = jnp.asarray(1.20)
    og_ug = soa_table.vapors_from_dict({"SVMT1": 0.5, "VLVPO1": 1.2, "SVAVB2": 0.8})
    og_ppm = soa_table.vapors_to_ppm(og_ug, airdens)
    og_rt = soa_table.vapors_from_ppm(og_ppm, airdens)
    np.testing.assert_allclose(np.asarray(og_rt), np.asarray(og_ug), rtol=1e-14, atol=1e-15)

    # Clausius-Clapeyron exact value at T = 298 K
    cstar_at_298 = calc_cstar(soa_table.sv_cstar_298, soa_table.sv_enth, jnp.asarray(298.0))
    np.testing.assert_allclose(
        np.asarray(cstar_at_298), np.asarray(soa_table.sv_cstar_298), rtol=1e-14
    )


# ---------------------------------------------------------------------------
# 2. 1D RTSAFE precision across 20+ decades & exact 1D IFT custom_vjp
# ---------------------------------------------------------------------------
def test_solve_orgmoles_precision_across_decades(soa_table: SoaTable):
    """RTSAFE with geometric-mean bisection achieves < 1e-13 residual over 20+ decades."""
    cstar = soa_table.sv_cstar_298
    mw = soa_table.sv_mw
    mask = soa_table.sv_is_nontracer
    n_sv = soa_table.n_svol

    test_configs = [
        # (name, nonvol_mol, ctot_scale_factor_on_cstar)
        ("near_threshold_zero_nv_1e-10", 0.0, (1.0 + 1.0e-10) / n_sv),
        ("near_threshold_zero_nv_1e-6", 0.0, (1.0 + 1.0e-6) / n_sv),
        ("ultra_low_nv_1e-18_wide_bracket", 1.0e-18, 10.0),
        ("ultra_low_nv_1e-18_tiny_sv", 1.0e-18, 1.0e-12),
        ("low_oa_1e-10", 1.0e-10, 1.0e-4),
        ("ambient_1e-2", 1.0e-2, 0.5),
        ("high_oa_urban_1e2", 50.0, 20.0),
    ]

    for name, nv, scale in test_configs:
        nv_arr = jnp.asarray(nv, dtype=jnp.float64)
        ctot = cstar * scale
        n_star = solve_orgmoles(nv_arr, ctot, cstar, mw, mask)
        assert jnp.isfinite(n_star) and float(n_star) > 0.0, f"{name}: bad N*={n_star}"
        res = abs(float(soa_residual(n_star, nv_arr, ctot, cstar, mw)))
        assert res < 1.0e-13, f"{name}: residual {res:.3e} >= 1e-13 (N*={float(n_star):.3e})"

    # Strictly below threshold -> exact 0.0
    n_below = solve_orgmoles(jnp.asarray(0.0), cstar * (0.5 / n_sv), cstar, mw, mask)
    assert float(n_below) == 0.0


def test_solve_orgmoles_ift_vjp_vs_fd(soa_table: SoaTable):
    """Exact 1D IFT @jax.custom_vjp matches centered finite differences to < 1e-8."""
    cstar = calc_cstar(soa_table.sv_cstar_298, soa_table.sv_enth, jnp.asarray(292.0))
    mw = soa_table.sv_mw
    mask = soa_table.sv_is_nontracer

    rng = np.random.default_rng(42)
    ctot = jnp.asarray(rng.uniform(0.05, 5.0, size=soa_table.n_svol), dtype=jnp.float64)
    nv = jnp.asarray(0.04, dtype=jnp.float64)

    def _fn(nv_in, ctot_in, cstar_in, mw_in):
        return solve_orgmoles(nv_in, ctot_in, cstar_in, mw_in, mask)

    g_nv, g_ctot, g_cstar, g_mw = jax.grad(_fn, argnums=(0, 1, 2, 3))(nv, ctot, cstar, mw)

    # Check scalar dN*/d(nv)
    eps_nv = 1.0e-7
    fd_nv = float((_fn(nv + eps_nv, ctot, cstar, mw) - _fn(nv - eps_nv, ctot, cstar, mw)) / (2.0 * eps_nv))
    assert np.isclose(float(g_nv), fd_nv, rtol=1e-7, atol=1e-10)

    # Check vector gradients wrt ctot, cstar, mw
    for name, arr, grad_ad, idx in [
        ("ctot", ctot, g_ctot, 0),
        ("ctot", ctot, g_ctot, 12),
        ("cstar", cstar, g_cstar, 1),
        ("cstar", cstar, g_cstar, 15),
        ("mw", mw, g_mw, 3),
        ("mw", mw, g_mw, 20),
    ]:
        h = max(1.0e-5 * abs(float(arr[idx])), 1.0e-5)
        arr_p = arr.at[idx].add(h)
        arr_m = arr.at[idx].add(-h)
        if name == "ctot":
            fp, fm = _fn(nv, arr_p, cstar, mw), _fn(nv, arr_m, cstar, mw)
        elif name == "cstar":
            fp, fm = _fn(nv, ctot, arr_p, mw), _fn(nv, ctot, arr_m, mw)
        else:
            fp, fm = _fn(nv, ctot, cstar, arr_p), _fn(nv, ctot, cstar, arr_m)
        fd = float((fp - fm) / (2.0 * h))
        assert np.isclose(float(grad_ad[idx]), fd, rtol=1e-7, atol=1e-10), (
            f"{name}[{idx}]: AD={float(grad_ad[idx]):.10e} vs FD={fd:.10e}"
        )

    # Check zero-NV above-threshold IFT gradient too
    ctot_hi = cstar * 0.5
    g_nv0, g_ctot0, g_cstar0 = jax.grad(lambda a, b, c: _fn(a, b, c, mw), argnums=(0, 1, 2))(
        jnp.asarray(0.0), ctot_hi, cstar
    )
    assert jnp.all(jnp.isfinite(g_nv0)) and jnp.all(jnp.isfinite(g_ctot0)) and jnp.all(jnp.isfinite(g_cstar0))
    # Right-sided FD for nv=0
    fd_nv0 = float((_fn(jnp.asarray(1.0e-7), ctot_hi, cstar, mw) - _fn(jnp.asarray(0.0), ctot_hi, cstar, mw)) / 1.0e-7)
    assert np.isclose(float(g_nv0), fd_nv0, rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. Fortran parity across all atmospheric regimes
# ---------------------------------------------------------------------------
def test_fortran_parity_all_regimes(
    aero_table: AeroTable,
    soa_table: SoaTable,
    fortran_bins: tuple[Path, Path],
):
    """Compare JAX ``soa_step`` against untouched CMAQ v6.0 Fortran across 9 regimes."""
    bin_f64, bin_f32 = fortran_bins
    cases = _make_regime_cases(aero_table, soa_table)

    names = [c[0] for c in cases]
    states = [c[1] for c in cases]
    ogs = [c[2] for c in cases]
    rogs = [c[3] for c in cases]
    temps = [c[4] for c in cases]
    press = [c[5] for c in cases]
    rhs = [c[6] for c in cases]
    dts = [c[7] for c in cases]

    ref64 = run_fortran_soa(bin_f64, states, ogs, rogs, temps, press, rhs, dts)
    ref32 = run_fortran_soa(bin_f32, states, ogs, rogs, temps, press, rhs, dts)

    for idx, name in enumerate(names):
        res = soa_step(
            aero_table,
            soa_table,
            states[idx],
            jnp.asarray(ogs[idx]),
            jnp.asarray(rogs[idx]),
            temps[idx],
            press[idx],
            rhs[idx],
            dts[idx],
            minchk=True,
        )

        # Fortran soabisect terminates at FRACTOL = 1e-6 while JAX RTSAFE converges to < 1e-14,
        # so float64 Fortran parity is bounded by Fortran's bisection tolerance (~1e-5).
        np.testing.assert_allclose(
            np.asarray(res.aero.mass),
            ref64["mass"][idx],
            rtol=1.0e-5,
            atol=1.0e-12,
            err_msg=f"{name}: aerosol mass mismatch vs f64 Fortran",
        )
        np.testing.assert_allclose(
            np.asarray(res.og_conc),
            ref64["og_conc"][idx],
            rtol=1.0e-5,
            atol=1.0e-12,
            err_msg=f"{name}: organic vapor mismatch vs f64 Fortran",
        )
        np.testing.assert_allclose(
            np.asarray(res.aero.num),
            ref64["num"][idx],
            rtol=1.0e-12,
            atol=1.0e-12,
            err_msg=f"{name}: number mismatch vs f64 Fortran",
        )
        np.testing.assert_allclose(
            np.asarray(res.aero.srf),
            ref64["srf"][idx],
            rtol=1.0e-5,
            atol=1.0e-15,
            err_msg=f"{name}: dry srf mismatch vs f64 Fortran",
        )
        np.testing.assert_allclose(
            np.asarray(res.modal_wet.dg),
            ref64["dg"][idx],
            rtol=1.0e-5,
            atol=1.0e-15,
            err_msg=f"{name}: modal_wet.dg mismatch vs f64 Fortran",
        )
        np.testing.assert_allclose(
            np.asarray(res.modal_wet.lnsg),
            ref64["lnsg"][idx],
            rtol=1.0e-6,
            atol=1.0e-12,
            err_msg=f"{name}: modal_wet.lnsg mismatch vs f64 Fortran",
        )
        np.testing.assert_allclose(
            np.asarray(res.modal_wet.dens),
            ref64["dens"][idx],
            rtol=1.0e-5,
            atol=1.0e-10,
            err_msg=f"{name}: modal_wet.dens mismatch vs f64 Fortran",
        )

        # Also check agreement with native CMAQ float32 build (within f32 precision)
        np.testing.assert_allclose(
            np.asarray(res.aero.mass),
            ref32["mass"][idx],
            rtol=2.0e-4,
            atol=1.0e-6,
            err_msg=f"{name}: aerosol mass mismatch vs native f32 Fortran",
        )
        np.testing.assert_allclose(
            np.asarray(res.og_conc),
            ref32["og_conc"][idx],
            rtol=2.0e-4,
            atol=1.0e-6,
            err_msg=f"{name}: organic vapor mismatch vs native f32 Fortran",
        )


# ---------------------------------------------------------------------------
# 4. Physics invariants: mass conservation, non-negativity, monotonicity
# ---------------------------------------------------------------------------
def test_mass_conservation_nonnegativity_and_monotonicity(
    aero_table: AeroTable,
    soa_table: SoaTable,
):
    """Verify exact per-SVOC mass conservation, non-negativity, and T/RH monotonicity."""
    cases = _make_regime_cases(aero_table, soa_table)
    sv_aero_idx = np.asarray(soa_table.sv_aero_idx)
    sv_oa_idx = np.asarray(soa_table.sv_oa_idx)
    sv_alpha = np.asarray(soa_table.sv_alpha)
    rog_ppm2ug = np.asarray(soa_table.rog_ppm2ug)

    for name, st, og, rog, temp, pres, rh, dt in cases:
        res = soa_step(
            aero_table, soa_table, st, jnp.asarray(og), jnp.asarray(rog), temp, pres, rh, dt
        )
        mass_in = np.asarray(st.mass)
        mass_out = np.asarray(res.aero.mass)
        og_out = np.asarray(res.og_conc)

        # Strict non-negativity everywhere
        assert np.all(mass_out >= 0.0), f"{name}: negative aerosol mass"
        assert np.all(np.asarray(res.aero.num) >= 0.0), f"{name}: negative num"
        assert np.all(np.asarray(res.aero.srf) >= 0.0), f"{name}: negative srf"
        assert np.all(og_out >= 0.0), f"{name}: negative og_conc"
        assert float(res.orgmoles) >= 0.0, f"{name}: negative orgmoles"

        # Exact per-SVOC total mass conservation: C_aer(I+J) + C_gas == C_aer0 + C_gas0 + alpha*totrog
        convfac = (298.0 / temp) * (pres / 101325.0)
        totrog = rog * rog_ppm2ug * convfac
        caer0 = mass_in[sv_aero_idx, IAIT] + mass_in[sv_aero_idx, IACC]
        ctot_expected = caer0 + og[sv_oa_idx] + sv_alpha * totrog[sv_oa_idx]
        ctot_actual = (
            mass_out[sv_aero_idx, IAIT] + mass_out[sv_aero_idx, IACC] + og_out[sv_oa_idx]
        )
        np.testing.assert_allclose(
            ctot_actual,
            ctot_expected,
            rtol=1.0e-13,
            atol=1.0e-14,
            err_msg=f"{name}: SVOC mass conservation violated",
        )

        # Non-volatile species (e.g. APOC, AOLGA, AOLGB, AISO3) untouched in CB6r5-AE7
        for spc_name in ("APOC", "APNCOM", "AOLGA", "AOLGB", "AISO3", "AGLY", "AORGC"):
            sidx = aero_table.species_index[spc_name]
            np.testing.assert_allclose(
                mass_out[sidx], mass_in[sidx], rtol=1e-14, atol=1e-22,
                err_msg=f"{name}: nonvolatile {spc_name} changed unexpectedly",
            )

    # Thermodynamic monotonicity wrt T (cooler T -> lower C* -> higher orgmoles & particulate SOA)
    _, st_u, og_u, rog_u, _, p_u, rh_u, dt_u = cases[0]
    r_cold = soa_step(aero_table, soa_table, st_u, jnp.asarray(og_u), jnp.asarray(rog_u), 260.0, p_u, rh_u, dt_u)
    r_mid = soa_step(aero_table, soa_table, st_u, jnp.asarray(og_u), jnp.asarray(rog_u), 298.0, p_u, rh_u, dt_u)
    r_hot = soa_step(aero_table, soa_table, st_u, jnp.asarray(og_u), jnp.asarray(rog_u), 320.0, p_u, rh_u, dt_u)
    assert float(r_cold.orgmoles) > float(r_mid.orgmoles) > float(r_hot.orgmoles)

    # Organic water uptake monotonicity wrt RH (up to 0.95 cap) and exact cap at 0.95
    _, st_b, og_b, rog_b, t_b, p_b, _, dt_b = cases[1]
    i_oh2o = aero_table.aorgh2o_idx
    w_20 = float(soa_step(aero_table, soa_table, st_b, jnp.asarray(og_b), jnp.asarray(rog_b), t_b, p_b, 0.20, dt_b).aero.mass[i_oh2o, IACC])
    w_70 = float(soa_step(aero_table, soa_table, st_b, jnp.asarray(og_b), jnp.asarray(rog_b), t_b, p_b, 0.70, dt_b).aero.mass[i_oh2o, IACC])
    w_95 = float(soa_step(aero_table, soa_table, st_b, jnp.asarray(og_b), jnp.asarray(rog_b), t_b, p_b, 0.95, dt_b).aero.mass[i_oh2o, IACC])
    w_99 = float(soa_step(aero_table, soa_table, st_b, jnp.asarray(og_b), jnp.asarray(rog_b), t_b, p_b, 0.99, dt_b).aero.mass[i_oh2o, IACC])
    assert w_20 < w_70 < w_95
    assert np.isclose(w_95, w_99, rtol=1e-14, atol=1e-15)


# ---------------------------------------------------------------------------
# 5. End-to-end jax.grad vs centered finite differences
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case_idx", [0, 1])  # urban (I+J VBS + condensation/evap) & biogenic
def test_end_to_end_jax_grad_vs_fd(
    aero_table: AeroTable,
    soa_table: SoaTable,
    case_idx: int,
):
    """Verify end-to-end reverse-mode AD (including 1D IFT VJP) against centered FD."""
    cases = _make_regime_cases(aero_table, soa_table)
    name, st0, og0_np, rog0_np, t0, p0, rh0, dt0 = cases[case_idx]

    mass0 = jnp.asarray(st0.mass, dtype=jnp.float64)
    num0 = jnp.asarray(st0.num, dtype=jnp.float64)
    srf0 = jnp.asarray(st0.srf, dtype=jnp.float64)
    og0 = jnp.asarray(og0_np, dtype=jnp.float64)
    rog0 = jnp.asarray(rog0_np, dtype=jnp.float64)
    temp0 = jnp.asarray(t0, dtype=jnp.float64)
    pres0 = jnp.asarray(p0, dtype=jnp.float64)
    rh_arr0 = jnp.asarray(rh0, dtype=jnp.float64)

    # Rich scalar objective coupling mass (SVOCs + AORGH2O), og_conc, orgmoles, srf, and modal_wet.dg
    rng = np.random.default_rng(100 + case_idx)
    w_mass = jnp.asarray(rng.uniform(0.5, 1.5, size=mass0.shape), dtype=jnp.float64)
    w_og = jnp.asarray(rng.uniform(0.5, 1.5, size=og0.shape), dtype=jnp.float64)

    def _loss(m, n, s, og, rog, t, p, r):
        out = soa_step(
            aero_table,
            soa_table,
            AeroState(mass=m, num=n, srf=s),
            og,
            rog,
            t,
            p,
            r,
            dt0,
            minchk=True,
        )
        return (
            jnp.sum(w_mass * out.aero.mass)
            + jnp.sum(w_og * out.og_conc)
            + 10.0 * out.orgmoles
            + 1.0e5 * jnp.sum(out.aero.srf)
            + 1.0e8 * jnp.sum(out.modal_wet.dg)
        )

    grads = jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
        mass0, num0, srf0, og0, rog0, temp0, pres0, rh_arr0
    )
    g_mass, g_num, g_srf, g_og, g_rog, g_temp, g_pres, g_rh = grads

    for arr_g in grads:
        assert jnp.all(jnp.isfinite(arr_g)), f"{name}: non-finite gradient"

    # Scalar meteorological gradients (T, P, RH)
    for label, g_ad, pert_idx, val, h in [
        ("temp", g_temp, 5, temp0, 1.0e-5),
        ("pres", g_pres, 6, pres0, 1.0e-2),
        ("rh", g_rh, 7, rh_arr0, 1.0e-6),
    ]:
        args_p = [mass0, num0, srf0, og0, rog0, temp0, pres0, rh_arr0]
        args_m = list(args_p)
        args_p[pert_idx] = val + h
        args_m[pert_idx] = val - h
        fd = float((_loss(*args_p) - _loss(*args_m)) / (2.0 * h))
        assert np.isclose(float(g_ad), fd, rtol=1e-5, atol=1e-8), (
            f"{name} {label}: AD={float(g_ad):.10e} vs FD={fd:.10e}"
        )

    # Aerosol mass gradients (nonvolatile APOC/AOLGA, semivolatile I & J, inorganic ASO4)
    check_species = [
        ("APOC", IACC),
        ("APNCOM", IACC),
        ("ASO4", IACC),
        ("ALVPO1", IAIT) if case_idx == 0 else ("AMT1", IACC),
        ("ASVPO1", IACC) if case_idx == 0 else ("AISO2", IACC),
        ("AAVB2", IACC) if case_idx == 0 else ("AOLGB", IACC),
    ]
    for spc_name, mode in check_species:
        sidx = aero_table.species_index[spc_name]
        v0 = float(mass0[sidx, mode])
        h = max(1.0e-6 * abs(v0), 1.0e-8)
        mp = mass0.at[sidx, mode].add(h)
        mm = mass0.at[sidx, mode].add(-h)
        fd = float((_loss(mp, num0, srf0, og0, rog0, temp0, pres0, rh_arr0)
                    - _loss(mm, num0, srf0, og0, rog0, temp0, pres0, rh_arr0)) / (2.0 * h))
        assert np.isclose(float(g_mass[sidx, mode]), fd, rtol=1e-5, atol=1e-8), (
            f"{name} mass[{spc_name},{mode}]: AD={float(g_mass[sidx, mode]):.10e} vs FD={fd:.10e}"
        )

    # Vapor (og_conc), counter (rog_dconc), num, and srf gradients
    active_og_indices = np.where(og0_np > 1e-3)[0][:3]
    for oi in active_og_indices:
        h = max(1.0e-6 * float(og0[oi]), 1.0e-8)
        fd = float((_loss(mass0, num0, srf0, og0.at[oi].add(h), rog0, temp0, pres0, rh_arr0)
                    - _loss(mass0, num0, srf0, og0.at[oi].add(-h), rog0, temp0, pres0, rh_arr0)) / (2.0 * h))
        assert np.isclose(float(g_og[oi]), fd, rtol=1e-5, atol=1e-8), (
            f"{name} og[{oi}]: AD={float(g_og[oi]):.10e} vs FD={fd:.10e}"
        )

    active_rog_indices = np.where(rog0_np > 0.0)[0][:2]
    for ri in active_rog_indices:
        h = max(1.0e-6 * float(rog0[ri]), 1.0e-10)
        fd = float((_loss(mass0, num0, srf0, og0, rog0.at[ri].add(h), temp0, pres0, rh_arr0)
                    - _loss(mass0, num0, srf0, og0, rog0.at[ri].add(-h), temp0, pres0, rh_arr0)) / (2.0 * h))
        assert np.isclose(float(g_rog[ri]), fd, rtol=1e-5, atol=1e-7), (
            f"{name} rog[{ri}]: AD={float(g_rog[ri]):.10e} vs FD={fd:.10e}"
        )

    for m in (IAIT, IACC):
        hn = 1.0e-6 * float(num0[m])
        fd_n = float((_loss(mass0, num0.at[m].add(hn), srf0, og0, rog0, temp0, pres0, rh_arr0)
                      - _loss(mass0, num0.at[m].add(-hn), srf0, og0, rog0, temp0, pres0, rh_arr0)) / (2.0 * hn))
        assert np.isclose(float(g_num[m]), fd_n, rtol=1e-5, atol=1e-12), (
            f"{name} num[{m}]: AD={float(g_num[m]):.10e} vs FD={fd_n:.10e}"
        )
        hs = 1.0e-6 * float(srf0[m])
        fd_s = float((_loss(mass0, num0, srf0.at[m].add(hs), og0, rog0, temp0, pres0, rh_arr0)
                      - _loss(mass0, num0, srf0.at[m].add(-hs), og0, rog0, temp0, pres0, rh_arr0)) / (2.0 * hs))
        assert np.isclose(float(g_srf[m]), fd_s, rtol=1e-5, atol=1e-8), (
            f"{name} srf[{m}]: AD={float(g_srf[m]):.10e} vs FD={fd_s:.10e}"
        )


# ---------------------------------------------------------------------------
# 6. Zero-NaN degenerate edge cases
# ---------------------------------------------------------------------------
def test_degenerate_edge_cases_zero_nan_gradients(
    aero_table: AeroTable,
    soa_table: SoaTable,
):
    """Ensure zero NaN/Inf in outputs and gradients across all degenerate edge cases."""
    z_mass = jnp.zeros((aero_table.n_aerospc, 3), dtype=jnp.float64)
    z_vec3 = jnp.zeros((3,), dtype=jnp.float64)
    z_oa = jnp.zeros((soa_table.n_oa,), dtype=jnp.float64)

    # Edge case states: (name, state, og, rog, temp, pres, rh, minchk)
    st_no_apoc = AeroState.from_modal_params(
        aero_table,
        {"ASO4J": 2.0, "APNCOMJ": 1.5, "AMT1J": 0.5},
        floor=0.0,
    )
    st_below = AeroState.zeros(aero_table, floor=CONMIN)
    og_exact_th = soa_table.vapors_from_dict({"SVMT1": 0.010 * (1.0 + 1.0e-10)})

    edge_cases = [
        ("all_zeros_minchk_false", AeroState(z_mass, z_vec3, z_vec3), z_oa, z_oa, 298.0, 101325.0, 0.5, False),
        ("all_zeros_minchk_true", AeroState(z_mass, z_vec3, z_vec3), z_oa, z_oa, 298.0, 101325.0, 0.5, True),
        ("zero_apoc_nonzero_apncom", st_no_apoc, z_oa, z_oa, 298.0, 101325.0, 0.85, False),
        ("below_threshold_conmin", st_below, soa_table.vapors_from_dict({"SVMT5": 0.2}), z_oa, 298.0, 101325.0, 0.5, True),
        ("just_above_threshold_zero_nv", AeroState(z_mass, jnp.full(3, 1e8), jnp.full(3, 1e-4)), og_exact_th, z_oa, 298.0, 101325.0, 0.5, False),
        ("extreme_rh_zero", st_no_apoc, og_exact_th, z_oa, 298.0, 101325.0, 0.0, True),
        ("extreme_rh_supersat", st_no_apoc, og_exact_th, z_oa, 298.0, 101325.0, 1.2, True),
        ("extreme_cold_200K", st_no_apoc, og_exact_th, z_oa, 200.0, 50000.0, 0.8, True),
        ("extreme_hot_340K", st_no_apoc, og_exact_th, z_oa, 340.0, 105000.0, 0.005, True),
    ]

    for name, st, og, rog, temp, pres, rh, minchk in edge_cases:
        def _obj(m, n, s, o, r, t, p, h):
            out = soa_step(
                aero_table, soa_table, AeroState(m, n, s), o, r, t, p, h, 300.0, minchk=minchk
            )
            return (
                jnp.sum(out.aero.mass)
                + jnp.sum(out.og_conc)
                + out.orgmoles
                + jnp.sum(out.aero.srf)
                + jnp.sum(out.modal_wet.dg)
            )

        val, grads = jax.value_and_grad(_obj, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
            st.mass,
            st.num,
            st.srf,
            og,
            rog,
            jnp.asarray(temp, dtype=jnp.float64),
            jnp.asarray(pres, dtype=jnp.float64),
            jnp.asarray(rh, dtype=jnp.float64),
        )
        assert jnp.isfinite(val), f"{name}: non-finite objective {val}"
        for g_idx, g_arr in enumerate(grads):
            assert jnp.all(jnp.isfinite(g_arr)), f"{name}: NaN/Inf in grad arg {g_idx}"


# ---------------------------------------------------------------------------
# 7. 3D (4, 8, 8) jax.jit + jax.vmap parity & batched gradient test
# ---------------------------------------------------------------------------
def test_3d_grid_jit_vmap_fortran_parity_and_grad(
    aero_table: AeroTable,
    soa_table: SoaTable,
    fortran_bins: tuple[Path, Path],
):
    """Test 3D (4, 8, 8) jax.jit + jax.vmap parity against Fortran and batched jax.grad."""
    bin_f64, _ = fortran_bins
    grid_shape = (4, 8, 8)
    n_cells = int(np.prod(grid_shape))

    base_cases = _make_regime_cases(aero_table, soa_table)
    rng = np.random.default_rng(2026)

    states: list[AeroState] = []
    ogs: list[np.ndarray] = []
    rogs: list[np.ndarray] = []
    temps: list[float] = []
    press: list[float] = []
    rhs: list[float] = []
    dts: list[float] = []

    for c in range(n_cells):
        _, st_b, og_b, rog_b, t_b, p_b, rh_b, dt_b = base_cases[c % len(base_cases)]
        # Smooth spatial perturbation keeping positivity and regime diversity
        scale_m = float(rng.uniform(0.7, 1.4))
        scale_g = float(rng.uniform(0.6, 1.5))
        mass_c = np.where(np.asarray(aero_table.mode_present), np.maximum(np.asarray(st_b.mass) * scale_m, CONMIN), 0.0)
        st_c = AeroState(
            mass=jnp.asarray(mass_c),
            num=jnp.asarray(np.asarray(st_b.num) * scale_m),
            srf=jnp.asarray(np.asarray(st_b.srf) * scale_m),
        )
        states.append(st_c)
        ogs.append(og_b * scale_g)
        rogs.append(rog_b * scale_g)
        temps.append(float(np.clip(t_b + rng.uniform(-5.0, 5.0), 235.0, 325.0)))
        press.append(float(p_b * rng.uniform(0.85, 1.02)))
        rhs.append(float(np.clip(rh_b + rng.uniform(-0.08, 0.08), 0.05, 0.99)))
        dts.append(dt_b)

    ref64 = run_fortran_soa(bin_f64, states, ogs, rogs, temps, press, rhs, dts)

    mass_3d = jnp.asarray(np.stack([np.asarray(s.mass) for s in states]).reshape((*grid_shape, aero_table.n_aerospc, 3)))
    num_3d = jnp.asarray(np.stack([np.asarray(s.num) for s in states]).reshape((*grid_shape, 3)))
    srf_3d = jnp.asarray(np.stack([np.asarray(s.srf) for s in states]).reshape((*grid_shape, 3)))
    og_3d = jnp.asarray(np.stack(ogs).reshape((*grid_shape, soa_table.n_oa)))
    rog_3d = jnp.asarray(np.stack(rogs).reshape((*grid_shape, soa_table.n_oa)))
    temp_3d = jnp.asarray(np.asarray(temps).reshape(grid_shape))
    pres_3d = jnp.asarray(np.asarray(press).reshape(grid_shape))
    rh_3d = jnp.asarray(np.asarray(rhs).reshape(grid_shape))
    dt_3d = jnp.asarray(np.asarray(dts).reshape(grid_shape))

    @jax.jit
    def _run_3d(m, n, s, og, rog, t, p, r, d):
        return soa_step(aero_table, soa_table, AeroState(m, n, s), og, rog, t, p, r, d)

    res_3d = _run_3d(mass_3d, num_3d, srf_3d, og_3d, rog_3d, temp_3d, pres_3d, rh_3d, dt_3d)

    assert res_3d.aero.mass.shape == (*grid_shape, aero_table.n_aerospc, 3)
    assert res_3d.og_conc.shape == (*grid_shape, soa_table.n_oa)
    assert res_3d.orgmoles.shape == grid_shape
    assert res_3d.modal_wet.dg.shape == (*grid_shape, 3)

    # Fortran parity across all 256 cells
    np.testing.assert_allclose(
        np.asarray(res_3d.aero.mass).reshape((n_cells, aero_table.n_aerospc, 3)),
        ref64["mass"],
        rtol=1.0e-5,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(res_3d.og_conc).reshape((n_cells, soa_table.n_oa)),
        ref64["og_conc"],
        rtol=1.0e-5,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(res_3d.aero.srf).reshape((n_cells, 3)),
        ref64["srf"],
        rtol=1.0e-5,
        atol=1.0e-15,
    )

    # Exact match between batched 3D and single-cell execution
    res_cell0 = soa_step(
        aero_table, soa_table, states[0], jnp.asarray(ogs[0]), jnp.asarray(rogs[0]),
        temps[0], press[0], rhs[0], dts[0],
    )
    np.testing.assert_allclose(np.asarray(res_3d.aero.mass[0, 0, 0]), np.asarray(res_cell0.aero.mass), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(np.asarray(res_3d.og_conc[0, 0, 0]), np.asarray(res_cell0.og_conc), rtol=1e-14, atol=1e-15)

    # Batched 3D jax.jit + jax.grad + FD spot-check
    @jax.jit
    def _loss_3d(m, og, t, r):
        out = soa_step(aero_table, soa_table, AeroState(m, num_3d, srf_3d), og, rog_3d, t, pres_3d, r, dt_3d)
        return jnp.sum(out.aero.mass) + 2.0 * jnp.sum(out.orgmoles) + 1.0e4 * jnp.sum(out.aero.srf)

    gm_3d, gog_3d, gt_3d, grh_3d = jax.jit(jax.grad(_loss_3d, argnums=(0, 1, 2, 3)))(
        mass_3d, og_3d, temp_3d, rh_3d
    )
    for g_arr in (gm_3d, gog_3d, gt_3d, grh_3d):
        assert jnp.all(jnp.isfinite(g_arr))

    # Spot-check temperature gradient at cell (0, 0, 0) (urban) and (0, 0, 1) (biogenic)
    for coord in [(0, 0, 0), (0, 0, 1)]:
        h = 1.0e-5
        fd_t = float((_loss_3d(mass_3d, og_3d, temp_3d.at[coord].add(h), rh_3d)
                      - _loss_3d(mass_3d, og_3d, temp_3d.at[coord].add(-h), rh_3d)) / (2.0 * h))
        assert np.isclose(float(gt_3d[coord]), fd_t, rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------------------
# 8. Wide-bracket N* ~= N_nv regression + 4,096-cell randomized stress sweep
# ---------------------------------------------------------------------------
def test_solve_orgmoles_wide_bracket_and_4096_stress_sweep(soa_table: SoaTable):
    """Verify |f(N*)| < 1e-13 on wide-bracket N* ~= N_nv repros and a 4,096-cell sweep."""
    mw = soa_table.sv_mw
    mask = soa_table.sv_is_nontracer
    aivpo1_sv_idx = soa_table.sv_names.index("AIVPO1")

    # Deterministic wide-bracket N* ~= N_nv reproductions with real cb6r5_ae7_aq AIVPO1
    for temp_k, nv_val, ctot_val in [
        (340.0, 1.0e-18, 1.0e-13),
        (298.0, 2.0e-19, 1.0e-14),
    ]:
        cstar = calc_cstar(soa_table.sv_cstar_298, soa_table.sv_enth, jnp.asarray(temp_k))
        ctot = jnp.zeros(soa_table.n_svol, dtype=jnp.float64).at[aivpo1_sv_idx].set(ctot_val)
        nv = jnp.asarray(nv_val, dtype=jnp.float64)
        n_star, grads = jax.value_and_grad(
            lambda a, b, c: solve_orgmoles(a, b, c, mw, mask), argnums=(0, 1, 2)
        )(nv, ctot, cstar)
        res = abs(float(soa_residual(n_star, nv, ctot, cstar, mw)))
        assert res < 1.0e-13, f"T={temp_k}, nv={nv_val}, ctot={ctot_val}: |f(N*)|={res:.3e}"
        for g in grads:
            assert jnp.all(jnp.isfinite(g))

    # Ultra-small bracket underflow check (nv == 0, n < 1e-154 => zero NaN from n*n)
    cstar_hot = calc_cstar(soa_table.sv_cstar_298, soa_table.sv_enth, jnp.asarray(340.0))
    ctot_tiny_over = jnp.zeros(soa_table.n_svol, dtype=jnp.float64).at[aivpo1_sv_idx].set(
        float(cstar_hot[aivpo1_sv_idx]) * (1.0 + 1.0e-15)
    )
    n_u, g_u = jax.value_and_grad(
        lambda a, b: solve_orgmoles(a, b, cstar_hot, mw, mask), argnums=(0, 1)
    )(jnp.asarray(0.0), ctot_tiny_over)
    assert jnp.isfinite(n_u) and all(jnp.all(jnp.isfinite(g)) for g in g_u)

    # 4,096-cell randomized stress sweep across T in [200, 340] K,
    # N_nv in {0, 1e-19..1e2}, sparse/zero SVOCs, and near-threshold sum(C_tot/C*) ~ 1 +/- 1e-10
    rng = np.random.default_rng(777)
    n_cells = 4096
    n_sv = soa_table.n_svol

    temps = rng.uniform(200.0, 340.0, size=n_cells)
    cstars = np.asarray(
        jax.vmap(lambda t: calc_cstar(soa_table.sv_cstar_298, soa_table.sv_enth, t))(
            jnp.asarray(temps)
        )
    )

    nvs = np.zeros(n_cells, dtype=np.float64)
    ctots = np.zeros((n_cells, n_sv), dtype=np.float64)

    for i in range(n_cells):
        kind = i % 4
        if kind == 0:
            # Wide log-uniform nv and sparse SVOCs (includes N* ~= N_nv wide brackets)
            nvs[i] = 10.0 ** rng.uniform(-19.0, 2.0)
            keep = rng.uniform(size=n_sv) < 0.25
            ctots[i] = np.where(keep, 10.0 ** rng.uniform(-16.0, 2.0, size=n_sv), 0.0)
        elif kind == 1:
            # Zero nv, near-threshold sum(C_tot / C*) in [1 - 1e-10, 1 + 1e-10] or [1, 10]
            nvs[i] = 0.0
            w = rng.uniform(0.0, 1.0, size=n_sv) * (rng.uniform(size=n_sv) < 0.5)
            if np.sum(w) == 0.0:
                w[rng.integers(0, n_sv)] = 1.0
            w = w / np.sum(w)
            target_th = 1.0 + rng.uniform(-1.0e-10, 1.0e-10) if (i % 8 == 1) else 10.0 ** rng.uniform(-2.0, 2.0)
            ctots[i] = w * cstars[i] * target_th
        elif kind == 2:
            # Explicit wide-bracket N* ~= N_nv corner: small nv, tiny sum(C_tot/C*) <= 1e-16, high hi/lo
            nvs[i] = 10.0 ** rng.uniform(-18.9, -15.0)
            k_hi = int(np.argmax(cstars[i]))
            ctots[i, k_hi] = nvs[i] * float(mw[k_hi]) * (10.0 ** rng.uniform(1.0, 4.0))
        else:
            # Dense ambient / extreme T combinations
            nvs[i] = 0.0 if rng.random() < 0.2 else 10.0 ** rng.uniform(-10.0, 2.0)
            ctots[i] = 10.0 ** rng.uniform(-12.0, 2.5, size=n_sv)

    nvs_j = jnp.asarray(nvs)
    ctots_j = jnp.asarray(ctots)
    cstars_j = jnp.asarray(cstars)

    def _solve_and_grad(nv_i, ctot_i, cstar_i):
        val, (gnv, gct, gcs) = jax.value_and_grad(
            lambda a, b, c: solve_orgmoles(a, b, c, mw, mask), argnums=(0, 1, 2)
        )(nv_i, ctot_i, cstar_i)
        res = soa_residual(val, nv_i, ctot_i, cstar_i, mw)
        return val, res, gnv, gct, gcs

    vals, ress, gnvs, gcts, gcss = jax.jit(jax.vmap(_solve_and_grad))(nvs_j, ctots_j, cstars_j)

    assert jnp.all(jnp.isfinite(vals))
    assert jnp.all(jnp.isfinite(gnvs))
    assert jnp.all(jnp.isfinite(gcts))
    assert jnp.all(jnp.isfinite(gcss))

    thresholds = np.sum(ctots / cstars, axis=1)
    sv_moles = np.sum(ctots / np.asarray(mw)[None, :], axis=1)
    need_solve = ((thresholds > 1.0) | (nvs > THRESHMIN)) & (sv_moles >= THRESHMIN)

    max_res = float(np.max(np.abs(np.asarray(ress)[need_solve])))
    assert max_res < 1.0e-13, f"4096-cell sweep max |f(N*)| = {max_res:.3e} >= 1e-13"


# ---------------------------------------------------------------------------
# 9. Backward JAXPR assertion: zero scan/while loops in 1D IFT custom_vjp
# ---------------------------------------------------------------------------
def test_solve_orgmoles_vjp_jaxpr_has_no_loops(soa_table: SoaTable):
    """Confirm backward pullback of ``solve_orgmoles`` uses 1D IFT with zero loop ops."""
    cstar = soa_table.sv_cstar_298
    mw = soa_table.sv_mw
    mask = soa_table.sv_is_nontracer
    ctot = jnp.full((soa_table.n_svol,), 1.0, dtype=jnp.float64)
    nv = jnp.asarray(0.05, dtype=jnp.float64)

    _, pullback = jax.vjp(lambda a, b, c, d: solve_orgmoles(a, b, c, d, mask), nv, ctot, cstar, mw)
    bwd_jaxpr = jax.make_jaxpr(pullback)(jnp.asarray(1.0, dtype=jnp.float64))

    def _collect_primitives(jaxpr) -> set[str]:
        prims: set[str] = set()
        for eqn in jaxpr.eqns:
            prims.add(eqn.primitive.name)
            for val in eqn.params.values():
                if hasattr(val, "jaxpr"):
                    prims.update(_collect_primitives(val.jaxpr))
                elif hasattr(val, "eqns"):
                    prims.update(_collect_primitives(val))
                elif isinstance(val, (tuple, list)):
                    for item in val:
                        if hasattr(item, "jaxpr"):
                            prims.update(_collect_primitives(item.jaxpr))
                        elif hasattr(item, "eqns"):
                            prims.update(_collect_primitives(item))
        return prims

    bwd_prims = _collect_primitives(bwd_jaxpr.jaxpr)
    assert "scan" not in bwd_prims, f"Found unexpected scan in VJP: {bwd_prims}"
    assert "while" not in bwd_prims, f"Found unexpected while in VJP: {bwd_prims}"


# ---------------------------------------------------------------------------
# 10. Non-volatile alpha > 0 yield path (ORG_DEFN.F L1231-1244)
# ---------------------------------------------------------------------------
def test_nonvol_alpha_positive_yield_path(aero_table: AeroTable, soa_table: SoaTable):
    """Verify non-volatile ROG counter yield adds directly to Accum mode and feeds totorgnv."""
    # Activate nonvol & alpha > 0 on AOLGA (index in SoaTable) to exercise ORG_DEFN.F L1231-1244
    idx_olga = soa_table.oa_index["AOLGA"]
    aer_olga = aero_table.species_index["AOLGA"]
    assert bool(soa_table.is_nonvol[idx_olga])

    alpha_val = 0.36
    rog_mw_val = 106.2  # m-xylene counter MW
    soa_mod = replace(
        soa_table,
        alpha=soa_table.alpha.at[idx_olga].set(alpha_val),
        rog_mw=soa_table.rog_mw.at[idx_olga].set(rog_mw_val),
        rog_ppm2ug=soa_table.rog_ppm2ug.at[idx_olga].set(rog_mw_val * CONVFAC_298),
        has_ctr=soa_table.has_ctr.at[idx_olga].set(True),
        nonvol_prod_mask=soa_table.nonvol_prod_mask.at[idx_olga].set(True),
    )

    st = AeroState.from_modal_params(
        aero_table,
        {"ASO4J": 2.0, "APOCJ": 0.5, "AOLGAJ": 0.2, "AMT3J": 0.3},
    )
    og = soa_table.vapors_from_dict({"SVMT3": 2.0, "SVMT4": 3.0})
    rog_zero = jnp.zeros(soa_table.n_oa, dtype=jnp.float64)
    rog_pos = rog_zero.at[idx_olga].set(2.0e-3)  # 2 ppbV reacted counter

    temp, pres, rh, dt = 295.0, 99000.0, 0.60, 300.0
    res0 = soa_step(aero_table, soa_mod, st, og, rog_zero, temp, pres, rh, dt)
    res1 = soa_step(aero_table, soa_mod, st, og, rog_pos, temp, pres, rh, dt)

    expected_prod = alpha_val * 2.0e-3 * (rog_mw_val * CONVFAC_298) * (298.0 / temp) * (pres / 101325.0)
    assert np.isclose(
        float(res1.aero.mass[aer_olga, IACC] - res0.aero.mass[aer_olga, IACC]),
        expected_prod,
        rtol=1e-13,
        atol=1e-14,
    )
    # Added non-volatile AOLGA increases totorgnv => strictly increases orgmoles and condensed SVOC
    assert float(res1.orgmoles) > float(res0.orgmoles)

    # Differentiate through the non-volatile counter yield + IFT partitioning
    def _loss(rog_in):
        out = soa_step(aero_table, soa_mod, st, og, rog_in, temp, pres, rh, dt)
        return jnp.sum(out.aero.mass) + 5.0 * out.orgmoles

    g_ad = float(jax.grad(_loss)(rog_pos)[idx_olga])
    h = 1.0e-7
    g_fd = float((_loss(rog_pos.at[idx_olga].add(h)) - _loss(rog_pos.at[idx_olga].add(-h))) / (2.0 * h))
    assert np.isclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# 11. Boundary tie-subgradient assertions (no 0.25 or 0.5 tie leaks)
# ---------------------------------------------------------------------------
def test_boundary_tie_subgradients(aero_table: AeroTable, soa_table: SoaTable):
    """Confirm zero 0.25/0.5 tie-subgradient leaks at CONMIN, 0.0, RH=0.95, dcaer=0, kappa=1e-6."""
    cases = _make_regime_cases(aero_table, soa_table)
    _, st_u, og_u_np, rog_u_np, t_u, p_u, rh_u, dt_u = cases[0]
    og_u = jnp.asarray(og_u_np)
    rog_u = jnp.asarray(rog_u_np)

    # (a) CONMIN tie (minchk=True): ASO4I & AFEJ sitting at CONMIN must NOT leak 0.25
    i_so4 = aero_table.aso4_idx
    i_fe = aero_table.afe_idx
    mass_conmin = st_u.mass.at[i_so4, IAIT].set(CONMIN).at[i_fe, IACC].set(CONMIN)
    st_conmin = AeroState(mass=mass_conmin, num=st_u.num, srf=st_u.srf)

    def _sum_mass(m, minchk=True):
        return jnp.sum(
            soa_step(aero_table, soa_table, AeroState(m, st_u.num, st_u.srf), og_u, rog_u, t_u, p_u, rh_u, dt_u, minchk=minchk).aero.mass
        )

    g_conmin = jax.grad(lambda m: _sum_mass(m, True))(mass_conmin)
    # Direct self-derivative d(ASO4I_out)/d(ASO4I_in) at CONMIN must be exact 1.0 (not 0.25!)
    g_so4i_self = jax.grad(
        lambda m: soa_step(aero_table, soa_table, AeroState(m, st_u.num, st_u.srf), og_u, rog_u, t_u, p_u, rh_u, dt_u, minchk=True).aero.mass[i_so4, IAIT]
    )(mass_conmin)
    assert np.isclose(float(g_so4i_self[i_so4, IAIT]), 1.0, rtol=1e-12, atol=1e-12)
    # Total sum-mass derivative wrt ASO4I (includes HCOND3 -> AORGH2O coupling) matches right-sided FD (not 0.25!)
    h_so4 = 1.0e-8
    fd_so4 = float((_sum_mass(mass_conmin.at[i_so4, IAIT].add(h_so4), True) - _sum_mass(mass_conmin, True)) / h_so4)
    assert np.isclose(float(g_conmin[i_so4, IAIT]), fd_so4, rtol=1e-5, atol=1e-6)
    # AFEJ enters totvol (AORGH2O), check exact match against right-sided FD (not 0.25!)
    h_fe = 1.0e-8
    fd_fe = float((_sum_mass(mass_conmin.at[i_fe, IACC].add(h_fe), True) - _sum_mass(mass_conmin, True)) / h_fe)
    assert np.isclose(float(g_conmin[i_fe, IACC]), fd_fe, rtol=1e-5, atol=1e-6)

    # (b) 0.0 tie (minchk=False): ASO4I == 0.0 must have exact 1.0 self-grad & match right-sided FD (not 0.25!)
    mass_z0 = st_u.mass.at[i_so4, IAIT].set(0.0)
    g_so4i_z0_self = jax.grad(
        lambda m: soa_step(aero_table, soa_table, AeroState(m, st_u.num, st_u.srf), og_u, rog_u, t_u, p_u, rh_u, dt_u, minchk=False).aero.mass[i_so4, IAIT]
    )(mass_z0)
    assert np.isclose(float(g_so4i_z0_self[i_so4, IAIT]), 1.0, rtol=1e-12, atol=1e-12)
    g_z0 = jax.grad(lambda m: _sum_mass(m, False))(mass_z0)
    fd_z0 = float((_sum_mass(mass_z0.at[i_so4, IAIT].add(h_so4), False) - _sum_mass(mass_z0, False)) / h_so4)
    assert np.isclose(float(g_z0[i_so4, IAIT]), fd_z0, rtol=1e-5, atol=1e-6)

    # (c) num == MIN_NUMCONC & srf == pi * MIN_M2CONC ties (no 0.5 leak from getpar)
    st_min_mom = AeroState(
        mass=st_u.mass,
        num=jnp.full(3, MIN_NUMCONC, dtype=jnp.float64),
        srf=jnp.full(3, PI * MIN_M2CONC, dtype=jnp.float64),
    )
    g_num_m, g_srf_m = jax.grad(
        lambda n, s: jnp.sum(
            soa_step(aero_table, soa_table, AeroState(st_u.mass, n, s), og_u, rog_u, t_u, p_u, rh_u, dt_u).aero.srf
        ),
        argnums=(0, 1),
    )(st_min_mom.num, st_min_mom.srf)
    assert jnp.all(jnp.isfinite(g_num_m)) and jnp.all(jnp.isfinite(g_srf_m))
    # Strictly below floor => exact 0.0
    g_below_n = jax.grad(
        lambda n: jnp.sum(
            soa_step(aero_table, soa_table, AeroState(st_u.mass, n, st_u.srf), og_u, rog_u, t_u, p_u, rh_u, dt_u).modal_wet.m0
        )
    )(jnp.full(3, 0.5 * MIN_NUMCONC, dtype=jnp.float64))
    assert np.allclose(np.asarray(g_below_n), 0.0, atol=1e-15)

    # (d) RH == 0.95 cap tie: exact left-sided derivative (not 0.5 * left_fd), and RH > 0.95 => 0.0
    i_oh2o = aero_table.aorgh2o_idx
    def _oh2o(rh_val):
        return soa_step(aero_table, soa_table, st_u, og_u, rog_u, t_u, p_u, rh_val, dt_u).aero.mass[i_oh2o, IACC]

    g_rh95 = float(jax.grad(_oh2o)(jnp.asarray(0.95)))
    h_rh = 1.0e-7
    fd_left = float((_oh2o(0.95) - _oh2o(0.95 - h_rh)) / h_rh)
    assert np.isclose(g_rh95, fd_left, rtol=1e-5, atol=1e-8)
    assert float(jax.grad(_oh2o)(jnp.asarray(0.96))) == 0.0

    # (e) dcaer == 0.0 tie (already equilibrated state -> right-sided condensation grad, not 0.5 split)
    eq_res = soa_step(aero_table, soa_table, st_u, og_u, jnp.zeros_like(rog_u), t_u, p_u, rh_u, dt_u)
    i_lvpo1 = aero_table.species_index["ALVPO1"]
    i_og_lvpo1 = soa_table.gas_index["VLVPO1"]

    def _lvpo1_aitken(og_in):
        return soa_step(
            aero_table, soa_table, eq_res.aero, og_in, jnp.zeros_like(rog_u), t_u, p_u, rh_u, dt_u
        ).aero.mass[i_lvpo1, IAIT]

    g_eq = float(jax.grad(_lvpo1_aitken)(eq_res.og_conc)[i_og_lvpo1])
    h_og = 1.0e-7
    fd_right = float((_lvpo1_aitken(eq_res.og_conc.at[i_og_lvpo1].add(h_og)) - _lvpo1_aitken(eq_res.og_conc)) / h_og)
    assert np.isclose(g_eq, fd_right, rtol=1e-5, atol=1e-8)

    # (f) overallkappa == 1e-6 gate: exact 0.0 gradient at boundary (no 0.5 tie leak)
    # Construct J-mode with ASO4J (kappa=0) and AOLGAJ (kappa=0.18) so overallkappa == 1e-6 exactly
    i_olga = aero_table.species_index["AOLGA"]
    rho_so4 = float(aero_table.density[i_so4])
    rho_olga = float(aero_table.density[i_olga])
    k_olga = float(aero_table.kappa_org[i_olga])
    # Solve (k_olga * V_olga) / (V_olga + V_so4) = 1e-6 => V_olga / V_so4 = 1e-6 / (k_olga - 1e-6)
    m_so4 = 100.0
    v_so4 = m_so4 / rho_so4
    v_olga = v_so4 * (KAPPA_MIN / (k_olga - KAPPA_MIN))
    m_olga = v_olga * rho_olga
    st_k = AeroState.from_modal_params(
        aero_table,
        {"ASO4J": m_so4, "AOLGAJ": m_olga},
        floor=0.0,
    )
    z_oa = jnp.zeros(soa_table.n_oa, dtype=jnp.float64)
    g_k_rh = float(
        jax.grad(
            lambda r: soa_step(aero_table, soa_table, st_k, z_oa, z_oa, 298.0, 101325.0, r, 300.0, minchk=False).aero.mass[i_oh2o, IACC]
        )(jnp.asarray(0.80))
    )
    assert np.isfinite(g_k_rh) and g_k_rh == 0.0


def test_kappa_poa_om_oc_clamp_safety_net(
    aero_table: AeroTable,
    soa_table: SoaTable,
):
    """Verify POA OM/OC clamp to [1, 11/3] in AORGH2O matches physical POA and bounds degenerate ratios.

    Tests:
      1. Bit-identical to unclamped `0.11 * (APOC + APNCOM) / APOC - 0.10` across physical
         POA ratios `OM/OC in [1, 11/3]`.
      2. Degenerate lopsided POA (`APOCJ = CONMIN` or `0.0` with nonzero `APNCOMJ`) clamps
         `OM/OC` to `11/3` (`kappa_poa = 0.11 * 11/3 - 0.10`), preventing astronomical AORGH2O.
      3. Zero POA (`APOCJ = APNCOMJ = 0`) contributes zero kappa (`AORGH2O = CONMIN`).
      4. 1st- and 2nd-order AD (`grad` and `jvp(grad)`) are finite and NaN-free across
         normal, boundary (`OM/OC = 1` and `11/3`), and extreme saturated (`APOCJ = 1e-30`,
         `1e-200`, `0.0`) inputs.
    """
    from cmaq_jax.soa import POA_OM_OC_MAX, POA_OM_OC_MIN, calc_activity_water

    i_apoc = aero_table.apoc_idx
    i_apncom = aero_table.apncom_idx
    i_oh2o = aero_table.aorgh2o_idx
    z_oa = jnp.zeros((soa_table.n_oa,), dtype=jnp.float64)
    temp, pres, rh, dt = 295.0, 101325.0, 0.90, 300.0

    def _ref_aorgh2o(st: AeroState, kappa_poa_val: float) -> float:
        m_j = np.asarray(st.mass[:, IACC], dtype=np.float64)
        j_mask = (~np.asarray(aero_table.is_tracer)) & np.asarray(aero_table.mode_present[:, IACC])
        vf = np.asarray(aero_table.vol_factor, dtype=np.float64)
        m_j = m_j.copy()
        m_j[i_oh2o] = CONMIN
        totvol = float(np.sum(np.where(j_mask, m_j * vf, 0.0)))
        vol_poa = float(m_j[i_apncom] * vf[i_apncom] + m_j[i_apoc] * vf[i_apoc])
        kappa_vorg = kappa_poa_val * vol_poa
        diam = float(np.exp((1.0 / 3.0) * (np.log(6.0 * totvol) - np.log(np.pi * float(st.num[IACC])))))
        aw = float(calc_activity_water(jnp.asarray(min(rh, 0.95)), jnp.asarray(temp), jnp.asarray(diam)))
        return float(aero_table.density[i_oh2o]) * (aw / (1.0 - aw)) * kappa_vorg * 1.0e9

    # 1. Physical POA (OM/OC in [1, 11/3]): exact agreement with unclamped ORG_DEFN.F formula
    for om_oc_target in (1.0, 1.4, 2.2, POA_OM_OC_MAX):
        apoc_val = 0.5
        apncom_val = apoc_val * (om_oc_target - 1.0)
        st = AeroState.from_modal_params(
            aero_table,
            {"ASO4J": 2.0, "APOCJ": apoc_val, "APNCOMJ": apncom_val},
            floor=0.0,
        )
        res = soa_step(aero_table, soa_table, st, z_oa, z_oa, temp, pres, rh, dt, minchk=False)
        expected = _ref_aorgh2o(st, 0.11 * om_oc_target - 0.10)
        np.testing.assert_allclose(
            float(res.aero.mass[i_oh2o, IACC]), expected, rtol=1e-12, atol=1e-15
        )

    # 2. Lopsided/floored APOC with nonzero APNCOM: clamped to OM/OC = 11/3 (never blows up)
    kappa_max = 0.11 * POA_OM_OC_MAX - 0.10
    for apoc_val, apncom_val, minchk in [
        (CONMIN, 0.00267, True),
        (CONMIN, 0.5, True),
        (0.0, 0.01, False),
        (1.0e-200, 0.05, False),
    ]:
        st = AeroState.from_modal_params(
            aero_table,
            {"ASO4J": 0.387, "APOCJ": apoc_val, "APNCOMJ": apncom_val},
            floor=CONMIN if minchk else 0.0,
        )
        res = soa_step(aero_table, soa_table, st, z_oa, z_oa, temp, pres, rh, dt, minchk=minchk)
        got = float(res.aero.mass[i_oh2o, IACC])
        expected = _ref_aorgh2o(st, kappa_max)
        assert got < 10.0, f"AORGH2O blew up to {got} for APOC={apoc_val}, APNCOM={apncom_val}"
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)

    # 3. Zero POA -> zero POA kappa -> AORGH2O stays at CONMIN
    st_zero = AeroState.from_modal_params(aero_table, {"ASO4J": 2.0}, floor=0.0)
    res_zero = soa_step(aero_table, soa_table, st_zero, z_oa, z_oa, temp, pres, rh, dt, minchk=False)
    assert float(res_zero.aero.mass[i_oh2o, IACC]) == pytest.approx(CONMIN, rel=1e-12)

    # 4. 1st- and 2nd-order AD (grad and HVP) finite & NaN-free across all regimes
    base_st = AeroState.from_modal_params(
        aero_table, {"ASO4J": 1.0, "APOCJ": 0.5, "APNCOMJ": 0.3}, floor=0.0
    )

    def _aorgh2o_of_poa(apoc_in, apncom_in):
        m = base_st.mass.at[i_apoc, IACC].set(apoc_in).at[i_apncom, IACC].set(apncom_in)
        st = AeroState(mass=m, num=base_st.num, srf=base_st.srf)
        return soa_step(
            aero_table, soa_table, st, z_oa, z_oa, temp, pres, rh, dt, minchk=False
        ).aero.mass[i_oh2o, IACC]

    grad_fn = jax.grad(_aorgh2o_of_poa, argnums=(0, 1))
    ad_points = [
        (0.5, 0.3),                            # normal OM/OC = 1.6
        (0.5, 0.0),                            # lower boundary OM/OC = 1.0
        (0.5, 0.5 * (POA_OM_OC_MAX - 1.0)),    # upper boundary OM/OC = 11/3
        (CONMIN, 0.01),                        # CONMIN-floored APOC
        (1.0e-200, 0.01),                      # deep sub-float64-square APOC
        (0.0, 0.01),                           # exact zero APOC
        (0.0, 0.0),                            # zero POA
    ]
    for apoc_v, apncom_v in ad_points:
        p = (jnp.asarray(apoc_v, dtype=jnp.float64), jnp.asarray(apncom_v, dtype=jnp.float64))
        t = (jnp.asarray(1.0, dtype=jnp.float64), jnp.asarray(1.0, dtype=jnp.float64))
        g, hvp = jax.jvp(grad_fn, p, t)
        assert all(np.isfinite(float(x)) for x in g), f"Non-finite grad at {(apoc_v, apncom_v)}: {g}"
        assert all(np.isfinite(float(x)) for x in hvp), f"Non-finite HVP at {(apoc_v, apncom_v)}: {hvp}"


