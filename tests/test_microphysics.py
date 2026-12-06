"""Verification suite for differentiable CMAQ v6.0 aerosol microphysics (``cmaq_jax.microphysics``).

Tests cover:
1. Direct unit parity against untouched CMAQ v6.0 Fortran (``coags.f`` / ``aero_subs.F``):
   - ``getcoags`` (``GETCOAGS`` analytical + 7 lookup tables)
   - ``intracoag_gh`` & ``intercoag_gh`` (10-point Gauss–Hermite quadrature)
   - ``getaf`` (``GETAF`` mode-merging intersection diameter coordinate)
   - ``calc_aeromode_min_moments`` (``AERO_DATA.F`` ``aeromode_minNum`` / ``aeromode_minM2``)
2. End-to-end ``microphysics_step`` Fortran parity against untouched CMAQ v6.0
   ``EXTRACT_AERO -> AEROPROC -> UPDATE_AERO`` across diverse modal regimes
   (fresh nucleation / high Aitken number, aged accumulation, strong mode-merge
   overlap above and at the 50% cap, sea-salt/dust coarse mode, clean/low-number,
   cold upper-troposphere, warm boundary layer) for both float64-promoted and
   native float32 builds.
3. Physics invariants:
   - Strict per-species total mass conservation (``I + J + K`` to machine precision)
   - Non-negativity of ``mass``, ``num``, ``srf``, and wet modal parameters
   - Monotonic non-increase of total number under coagulation and strict number
     conservation + <= 50% mass cap under mode merging
   - Analytical ODE verification for ``coag_moments=3`` and physical consistency
     between ``fastcoag=True`` and ``fastcoag=False``
4. End-to-end ``jax.grad`` vs centered finite differences across coagulation-only,
   coagulation + mode merge (interior & capped), ``fastcoag=True/False``, and
   ``coag_moments=2/3``.
5. Zero-NaN degenerate edge cases (identical modal diameters/sigmas, imaginary/zero
   discriminant, 50% cap tie, zero Aitken/Accum/Coarse mass/number, ``dt=0``,
   extreme ``T``/``P``).
6. 3D ``(4, 8, 8)`` ``jax.jit`` + ``jax.vmap`` Fortran parity & batched ``jax.grad`` test.
"""

from __future__ import annotations

import ast
import math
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
    ICOR,
    N_MODE,
    PI,
    AeroState,
    AeroTable,
    load_aero_table,
)
from cmaq_jax.microphysics import (
    DKBOLTZ,
    calc_aeromode_min_moments,
    calc_air_properties,
    coagulation_step,
    getaf,
    getcoags,
    intercoag_gh,
    intracoag_gh,
    microphysics_3d_step,
    microphysics_step,
    modemerge_step,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_DIR = REPO_ROOT / "reference" / "fortran_microphysics"
FORTRAN_BIN_F64 = FORTRAN_DIR / "build" / "eval_microphysics"
FORTRAN_BIN_F32 = FORTRAN_DIR / "build_f32" / "eval_microphysics_f32"


# ---------------------------------------------------------------------------
# Fixtures & Fortran reference harness runners
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def aero_table() -> AeroTable:
    return load_aero_table()


@pytest.fixture(scope="module")
def fortran_bins() -> tuple[Path, Path]:
    if not FORTRAN_BIN_F64.exists() or not FORTRAN_BIN_F32.exists():
        if not FORTRAN_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(["make", "-C", str(FORTRAN_DIR)], check=True)
    return FORTRAN_BIN_F64, FORTRAN_BIN_F32


def run_fortran_kernels(
    binary: Path,
    cases: list[tuple[float, float, float, float, float, float, float, float, float, float, float]],
) -> dict[str, np.ndarray]:
    """Run compiled CMAQ v6.0 ``eval_microphysics --kernels`` on a batch of cases.

    Each case tuple is:
    ``(lamda, kfmatac, kfmat, kfmac, knc, dgatk, dgacc, xxlsgat, xxlsgac, ni, nj)``.
    """
    n_cases = len(cases)
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.bin"
        out_path = Path(tmpdir) / "out.bin"

        with in_path.open("wb") as fh:
            fh.write(struct.pack("<i", n_cases))
            for row in cases:
                fh.write(struct.pack("<11d", *row))

        subprocess.run(
            [str(binary), "--kernels", str(in_path), str(out_path)],
            check=True,
        )

        raw = out_path.read_bytes()
        offset = 0
        (n_out,) = struct.unpack_from("<i", raw, offset)
        offset += 4
        assert n_out == n_cases

        fast = np.zeros((n_cases, 8), dtype=np.float64)
        gh = np.zeros((n_cases, 8), dtype=np.float64)
        aaa = np.zeros((n_cases,), dtype=np.float64)

        for i in range(n_cases):
            fast[i] = struct.unpack_from("<8d", raw, offset)
            offset += 64
            gh[i] = struct.unpack_from("<8d", raw, offset)
            offset += 64
            (aaa[i],) = struct.unpack_from("<d", raw, offset)
            offset += 8

        assert offset == len(raw)
        return {"fast": fast, "gh": gh, "aaa": aaa}


def run_fortran_step(
    binary: Path,
    states: list[AeroState],
    temps: list[float],
    press: list[float],
    dts: list[float],
    cgrs: list[tuple[float, float]],
    minchks: list[bool] | None = None,
) -> dict[str, np.ndarray]:
    """Run compiled CMAQ v6.0 ``eval_microphysics --step`` on a batch of cells."""
    n_cells = len(states)
    n_spc = int(states[0].mass.shape[0])
    if minchks is None:
        minchks = [True] * n_cells

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.bin"
        out_path = Path(tmpdir) / "out.bin"

        with in_path.open("wb") as fh:
            fh.write(struct.pack("<ii", n_cells, n_spc))
            for i in range(n_cells):
                mass_np = np.asarray(states[i].mass, dtype=np.float64)
                num_np = np.asarray(states[i].num, dtype=np.float64)
                srf_np = np.asarray(states[i].srf, dtype=np.float64)
                fh.write(np.ascontiguousarray(mass_np, dtype="<f8").tobytes())
                fh.write(np.ascontiguousarray(num_np, dtype="<f8").tobytes())
                fh.write(np.ascontiguousarray(srf_np, dtype="<f8").tobytes())
                fh.write(struct.pack("<ddd", float(temps[i]), float(press[i]), float(dts[i])))
                fh.write(struct.pack("<dd", float(cgrs[i][0]), float(cgrs[i][1])))
                fh.write(struct.pack("<i", 1 if minchks[i] else 0))

        subprocess.run(
            [
                str(binary),
                "--step",
                str(in_path),
                str(out_path),
                str(DEFAULT_AE_NML_PATH),
            ],
            check=True,
        )

        raw = out_path.read_bytes()
        offset = 0
        n_out, n_spc_out = struct.unpack_from("<ii", raw, offset)
        offset += 8
        assert n_out == n_cells
        assert n_spc_out == n_spc

        mass_out = np.zeros((n_cells, n_spc, 3), dtype=np.float64)
        num_out = np.zeros((n_cells, 3), dtype=np.float64)
        srf_out = np.zeros((n_cells, 3), dtype=np.float64)
        dg_out = np.zeros((n_cells, 3), dtype=np.float64)
        lnsg_out = np.zeros((n_cells, 3), dtype=np.float64)
        m0_out = np.zeros((n_cells, 3), dtype=np.float64)
        m2_out = np.zeros((n_cells, 3), dtype=np.float64)
        m3_out = np.zeros((n_cells, 3), dtype=np.float64)
        mmass_out = np.zeros((n_cells, 3), dtype=np.float64)
        dens_out = np.zeros((n_cells, 3), dtype=np.float64)

        n_mass_bytes = n_spc * 3 * 8
        for i in range(n_cells):
            mass_out[i] = np.frombuffer(raw, dtype="<f8", count=n_spc * 3, offset=offset).reshape(
                (n_spc, 3)
            )
            offset += n_mass_bytes

            def _read3() -> np.ndarray:
                nonlocal offset
                arr = np.frombuffer(raw, dtype="<f8", count=3, offset=offset).copy()
                offset += 24
                return arr

            num_out[i] = _read3()
            srf_out[i] = _read3()
            dg_out[i] = _read3()
            lnsg_out[i] = _read3()
            m0_out[i] = _read3()
            m2_out[i] = _read3()
            m3_out[i] = _read3()
            mmass_out[i] = _read3()
            dens_out[i] = _read3()

        assert offset == len(raw)
        return {
            "mass": mass_out,
            "num": num_out,
            "srf": srf_out,
            "dg": dg_out,
            "lnsg": lnsg_out,
            "m0": m0_out,
            "m2": m2_out,
            "m3": m3_out,
            "mode_mass": mmass_out,
            "dens": dens_out,
        }


# ---------------------------------------------------------------------------
# Regime builders
# ---------------------------------------------------------------------------
def _build_regime_cases(
    table: AeroTable,
) -> list[tuple[str, AeroState, float, float, float, tuple[float, float]]]:
    """Construct diverse atmospheric modal regimes for parity & invariant testing."""
    cases: list[tuple[str, AeroState, float, float, float, tuple[float, float]]] = []

    # 1. Fresh nucleation / high Aitken number (intense intra + intermodal coag)
    st_nuc = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 0.45,
            "ANH4I": 0.16,
            "APOCI": 0.08,
            "APNCOMI": 0.04,
            "AH2OI": 0.35,
            "ASO4J": 2.5,
            "ANO3J": 1.2,
            "ANH4J": 1.1,
            "APOCJ": 1.4,
            "AECJ": 0.4,
            "AH2OJ": 3.0,
            "AORGH2OJ": 0.4,
            "ASOIL": 1.5,
            "ACORS": 0.8,
            "AH2OK": 0.5,
        },
        dg_dry=(12.0e-9, 95.0e-9, 750.0e-9),
        sigma_g=(1.65, 1.95, 2.15),
    )
    cases.append(("fresh_nucleation", st_nuc, 295.0, 101325.0, 300.0, (0.0, 0.0)))

    # 2. Aged urban accumulation (accumulation-dominated, moderate coagulation)
    st_aged = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 0.05,
            "ANH4I": 0.02,
            "AECI": 0.03,
            "APOCI": 0.04,
            "AH2OI": 0.04,
            "ASO4J": 12.0,
            "ANO3J": 8.5,
            "ANH4J": 6.2,
            "ACLJ": 0.3,
            "ANAJ": 0.2,
            "APOCJ": 4.5,
            "APNCOMJ": 2.1,
            "AECJ": 1.8,
            "AMT1J": 0.9,
            "AISO3J": 0.6,
            "AH2OJ": 18.0,
            "AORGH2OJ": 1.5,
            "ACORS": 4.0,
            "ASOIL": 3.0,
            "AH2OK": 1.2,
        },
        dg_dry=(28.0e-9, 165.0e-9, 950.0e-9),
        sigma_g=(1.72, 2.05, 2.20),
    )
    cases.append(("aged_accumulation", st_aged, 298.15, 100500.0, 600.0, (1.0e-17, 5.0e-17)))

    # 3. Strong mode-merge overlap (interior intersection AAA > XXM3)
    st_mm_int = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 1.8,
            "ANO3I": 0.4,
            "ANH4I": 0.7,
            "APOCI": 0.5,
            "AECI": 0.2,
            "ALVOO1I": 0.3,
            "AH2OI": 1.6,
            "AH3OPI": 1.0e-4,
            "ASO4J": 4.0,
            "ANO3J": 1.5,
            "ANH4J": 1.8,
            "APOCJ": 1.5,
            "AECJ": 0.6,
            "ALVOO1J": 0.8,
            "AH2OJ": 4.2,
            "AH3OPJ": 2.0e-4,
            "ASOIL": 2.0,
            "AH2OK": 0.6,
        },
        dg_dry=(42.0e-9, 105.0e-9, 700.0e-9),
        sigma_g=(1.68, 1.92, 2.18),
    )
    cases.append(("modemerge_interior", st_mm_int, 292.0, 99000.0, 120.0, (8.0e-16, 2.0e-16)))

    # 4. Strong mode-merge overlap hitting the 50% Aitken mass cap (AAA < XXM3)
    st_mm_cap = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 4.5,
            "ANH4I": 1.6,
            "APOCI": 1.2,
            "AH2OI": 3.5,
            "ASO4J": 2.2,
            "ANH4J": 0.8,
            "APOCJ": 0.9,
            "AH2OJ": 2.0,
            "ACORS": 1.0,
            "AH2OK": 0.3,
        },
        dg_dry=(84.0e-9, 80.0e-9, 650.0e-9),
        sigma_g=(1.75, 1.90, 2.15),
    )
    cases.append(("modemerge_50pct_cap", st_mm_cap, 300.0, 101325.0, 60.0, (1.5e-15, 1.0e-16)))

    # 5. Sea-salt & mineral-dust coarse mode (heavy coarse mass + marine fine)
    st_coarse = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 0.12,
            "ANH4I": 0.04,
            "ANAI": 0.03,
            "ACLI": 0.04,
            "AH2OI": 0.25,
            "ASO4J": 1.8,
            "ANO3J": 0.9,
            "ANAJ": 0.7,
            "ACLJ": 0.8,
            "AH2OJ": 4.5,
            "ASEACAT": 6.5,
            "ACLK": 8.0,
            "ANO3K": 2.5,
            "ASO4K": 1.4,
            "ASOIL": 15.0,
            "ACORS": 5.0,
            "AH2OK": 22.0,
        },
        dg_dry=(22.0e-9, 130.0e-9, 1800.0e-9),
        sigma_g=(1.60, 1.85, 2.25),
    )
    cases.append(("seasalt_dust_coarse", st_coarse, 290.0, 101800.0, 300.0, (0.0, 0.0)))

    # 6. Clean / low-number remote background
    st_clean = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 1.0e-4,
            "ANH4I": 3.0e-5,
            "AH2OI": 8.0e-5,
            "ASO4J": 2.0e-2,
            "ANH4J": 6.0e-3,
            "APOCJ": 1.0e-2,
            "AH2OJ": 2.5e-2,
            "ASOIL": 5.0e-3,
            "AH2OK": 1.0e-3,
        },
        dg_dry=(18.0e-9, 110.0e-9, 600.0e-9),
        sigma_g=(1.70, 2.00, 2.20),
    )
    cases.append(("clean_background", st_clean, 275.0, 85000.0, 600.0, (0.0, 0.0)))

    # 7. Cold upper-troposphere (large mean free path, free-molecular leaning)
    st_ut = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 0.20,
            "ANH4I": 0.05,
            "AH2OI": 0.10,
            "ASO4J": 0.80,
            "ANH4J": 0.20,
            "AH2OJ": 0.40,
            "ASOIL": 0.10,
            "AH2OK": 0.02,
        },
        dg_dry=(14.0e-9, 75.0e-9, 500.0e-9),
        sigma_g=(1.55, 1.80, 2.10),
    )
    cases.append(("cold_upper_trop", st_ut, 215.0, 22000.0, 600.0, (5.0e-16, 1.0e-16)))

    return cases


# ---------------------------------------------------------------------------
# 1. Code hygiene & static guard check
# ---------------------------------------------------------------------------
def test_no_min_max_tie_subgradients_in_microphysics():
    """Verify microphysics.py never calls jnp.minimum, jnp.maximum, or jnp.clip."""
    src_path = REPO_ROOT / "src" / "cmaq_jax" / "microphysics.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = {"minimum", "maximum", "clip"}
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in forbidden and isinstance(node.func.value, ast.Name):
                if node.func.value.id in ("jnp", "np"):
                    violations.append((node.lineno, f"{node.func.value.id}.{node.func.attr}"))
    assert violations == [], f"Found forbidden tie-subgradient calls: {violations}"


# ---------------------------------------------------------------------------
# 2. Direct Fortran kernel parity (GETCOAGS, INTRACOAG_GH, INTERCOAG_GH, GETAF)
# ---------------------------------------------------------------------------
def test_fortran_parity_coag_and_getaf_kernels(fortran_bins):
    """Verify GETCOAGS, INTRACOAG_GH, INTERCOAG_GH, and GETAF to float64 precision."""
    bin_f64, _ = fortran_bins

    # Diverse (temp, pres, dens_i, dens_j, dgatk, dgacc, sgatk, sgacc, ni, nj)
    raw_specs = [
        (298.15, 101325.0, 1600.0, 1750.0, 15.0e-9, 80.0e-9, 1.70, 2.00, 1.0e10, 2.0e9),
        (295.0, 101325.0, 1800.0, 1500.0, 8.0e-9, 140.0e-9, 1.50, 2.10, 5.0e10, 1.0e9),
        (215.0, 20000.0, 1700.0, 1700.0, 12.0e-9, 65.0e-9, 1.30, 1.80, 8.0e9, 3.0e9),
        (315.0, 102000.0, 1200.0, 2100.0, 45.0e-9, 110.0e-9, 1.90, 2.30, 4.0e9, 2.0e9),
        # Edge lookup-table corners: min/max sigma_g, rat < 1, rat > 32
        (288.15, 101325.0, 1500.0, 1600.0, 20.0e-9, 900.0e-9, 1.05, 2.50, 2.0e10, 5.0e8),
        (288.15, 101325.0, 1500.0, 1600.0, 90.0e-9, 70.0e-9, 2.45, 1.06, 6.0e9, 4.0e9),
        # Identical diameters (BB == 0 in GETAF) with distinct sigma_g
        (290.0, 95000.0, 1600.0, 1600.0, 60.0e-9, 60.0e-9, 1.60, 2.00, 5.0e9, 2.0e9),
        # Identical sigma_g (AA == 0 linear root in GETAF) with distinct diameters
        (290.0, 95000.0, 1600.0, 1600.0, 30.0e-9, 90.0e-9, 1.85, 1.85, 8.0e9, 2.0e9),
        # Imaginary discriminant in GETAF (returns -5.0): wide I > J with ni << nj
        (290.0, 101325.0, 1500.0, 1500.0, 40.0e-9, 90.0e-9, 2.20, 1.30, 1.0e8, 1.0e11),
        # High Knudsen / small nucleation particles
        (250.0, 50000.0, 1800.0, 1400.0, 3.0e-9, 50.0e-9, 1.40, 1.75, 1.0e11, 5.0e8),
    ]

    cases = []
    for temp, pres, rho_i, rho_j, dgi, dgj, sgi, sgj, ni, nj in raw_specs:
        lamda, amu = calc_air_properties(jnp.asarray(temp), jnp.asarray(pres))
        knc = (2.0 / 3.0) * DKBOLTZ * temp / float(amu)
        kfmat = math.sqrt(3.0 * DKBOLTZ * temp / rho_i)
        kfmac = math.sqrt(3.0 * DKBOLTZ * temp / rho_j)
        kfmatac = math.sqrt(6.0 * DKBOLTZ * temp / (rho_i + rho_j))
        cases.append(
            (
                float(lamda),
                kfmatac,
                kfmat,
                kfmac,
                knc,
                dgi,
                dgj,
                math.log(sgi),
                math.log(sgj),
                ni,
                nj,
            )
        )

    f_out = run_fortran_kernels(bin_f64, cases)

    arr = np.asarray(cases, dtype=np.float64)
    lamda_v = jnp.asarray(arr[:, 0])
    kfmatac_v = jnp.asarray(arr[:, 1])
    kfmat_v = jnp.asarray(arr[:, 2])
    kfmac_v = jnp.asarray(arr[:, 3])
    knc_v = jnp.asarray(arr[:, 4])
    dgi_v = jnp.asarray(arr[:, 5])
    dgj_v = jnp.asarray(arr[:, 6])
    lnsgi_v = jnp.asarray(arr[:, 7])
    lnsgj_v = jnp.asarray(arr[:, 8])
    ni_v = jnp.asarray(arr[:, 9])
    nj_v = jnp.asarray(arr[:, 10])

    c_fast = getcoags(
        lamda_v,
        kfmatac_v,
        kfmat_v,
        kfmac_v,
        knc_v,
        dgi_v,
        dgj_v,
        jnp.exp(lnsgi_v),
        jnp.exp(lnsgj_v),
        lnsgi_v,
        lnsgj_v,
    )
    jax_fast = np.stack(
        [
            np.asarray(c_fast.qs11),
            np.asarray(c_fast.qn11),
            np.asarray(c_fast.qs22),
            np.asarray(c_fast.qn22),
            np.asarray(c_fast.qs12),
            np.asarray(c_fast.qs21),
            np.asarray(c_fast.qn12),
            np.asarray(c_fast.qv12),
        ],
        axis=-1,
    )
    # Strict 1e-12 parity on all non-cancelling GETCOAGS coefficients;
    # qs21 (col 5) uses cancellation-free r4*expm1((2/3)*log1p(1/r6)) in JAX vs
    # Fortran's ((1+R^6)^(2/3) - R^4) which loses ~5 digits at dg_j/dg_i = 45 (rtol ~5e-11).
    non_qs21 = [0, 1, 2, 3, 4, 6, 7]
    np.testing.assert_allclose(jax_fast[:, non_qs21], f_out["fast"][:, non_qs21], rtol=1.0e-12, atol=0.0)
    np.testing.assert_allclose(jax_fast[:, 5], f_out["fast"][:, 5], rtol=1.0e-10, atol=0.0)

    gh_qs11, gh_qn11 = intracoag_gh(lamda_v, kfmat_v, knc_v, dgi_v, lnsgi_v)
    gh_qs22, gh_qn22 = intracoag_gh(lamda_v, kfmac_v, knc_v, dgj_v, lnsgj_v)
    gh_qs12, gh_qs21, gh_qn12, gh_qv12 = intercoag_gh(
        lamda_v, kfmatac_v, knc_v, dgi_v, dgj_v, lnsgi_v, lnsgj_v
    )
    jax_gh = np.stack(
        [
            np.asarray(gh_qs11),
            np.asarray(gh_qn11),
            np.asarray(gh_qs22),
            np.asarray(gh_qn22),
            np.asarray(gh_qs12),
            np.asarray(gh_qs21),
            np.asarray(gh_qn12),
            np.asarray(gh_qv12),
        ],
        axis=-1,
    )
    # Strict 1e-12 parity on all non-cancelling Gauss-Hermite coefficients;
    # quads21 (col 5) uses cancellation-free a2*expm1((2/3)*log1p(v1/v2)) in JAX vs
    # Fortran's ((v1+v2)**(2/3) - a2) which loses ~8 digits at dg2/dg1 = 45, sg = 2.5 (v2/v1 ~ 1e10).
    np.testing.assert_allclose(jax_gh[:, non_qs21], f_out["gh"][:, non_qs21], rtol=1.0e-12, atol=0.0)
    np.testing.assert_allclose(jax_gh[:, 5], f_out["gh"][:, 5], rtol=2.0e-8, atol=0.0)

    jax_aaa = np.asarray(getaf(ni_v, nj_v, dgi_v, dgj_v, lnsgi_v, lnsgj_v))
    np.testing.assert_allclose(jax_aaa, f_out["aaa"], rtol=1.0e-12, atol=1.0e-13)


def test_calc_aeromode_min_moments_fortran_parity(aero_table, fortran_bins):
    """Verify calc_aeromode_min_moments directly against untouched CMAQ AERO_DATA.F MAP_AERO."""
    bin_f64, _ = fortran_bins
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "min_moments.bin"
        subprocess.run(
            [str(bin_f64), "--min-moments", str(out_path), str(DEFAULT_AE_NML_PATH)],
            check=True,
        )
        raw = out_path.read_bytes()
        assert len(raw) == 48
        f_min_num = np.frombuffer(raw, dtype="<f8", count=3, offset=0)
        f_min_m2 = np.frombuffer(raw, dtype="<f8", count=3, offset=24)

    jax_min_num, jax_min_m2 = calc_aeromode_min_moments(aero_table)
    # Note: AERO_DATA.F L1316-1317 uses Real(f6dpi, 4) which truncates 6/pi to float32
    # (~1e-7) even under -freal-4-real-8.
    np.testing.assert_allclose(np.asarray(jax_min_num), f_min_num, rtol=1.0e-6)
    np.testing.assert_allclose(np.asarray(jax_min_m2), f_min_m2, rtol=1.0e-6)


# ---------------------------------------------------------------------------
# 3. End-to-end Fortran parity across diverse modal regimes
# ---------------------------------------------------------------------------
def test_fortran_parity_microphysics_step_f64_and_f32(aero_table, fortran_bins):
    """Verify end-to-end microphysics_step against untouched CMAQ v6.0 AEROPROC."""
    bin_f64, bin_f32 = fortran_bins
    regimes = _build_regime_cases(aero_table)
    names = [r[0] for r in regimes]
    states = [r[1] for r in regimes]
    temps = [r[2] for r in regimes]
    press = [r[3] for r in regimes]
    dts = [r[4] for r in regimes]
    cgrs = [r[5] for r in regimes]

    f64 = run_fortran_step(bin_f64, states, temps, press, dts, cgrs)
    f32 = run_fortran_step(bin_f32, states, temps, press, dts, cgrs)

    for idx, name in enumerate(names):
        res = microphysics_step(
            aero_table,
            states[idx],
            temps[idx],
            press[idx],
            dts[idx],
            cgrs[idx],
            fastcoag=True,
            coag_moments=2,
            do_modemerge=True,
            minchk=True,
        )

        # Float64-promoted Fortran parity
        # Note: aero_subs.F L498 has explicit REAL(LOSS, 4) which truncates
        # intermodal mass-transfer rate LOSS to float32 (~1e-7) even under -freal-4-real-8.
        np.testing.assert_allclose(
            np.asarray(res.aero.mass),
            f64["mass"][idx],
            rtol=2.0e-6,
            atol=1.0e-22,
            err_msg=f"f64 mass mismatch in regime {name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.aero.num),
            f64["num"][idx],
            rtol=2.0e-6,
            atol=1.0e-22,
            err_msg=f"f64 num mismatch in regime {name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.aero.srf),
            f64["srf"][idx],
            rtol=2.0e-6,
            atol=1.0e-22,
            err_msg=f"f64 srf mismatch in regime {name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.modal_wet.dg),
            f64["dg"][idx],
            rtol=2.0e-6,
            err_msg=f"f64 dg mismatch in regime {name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.modal_wet.lnsg),
            f64["lnsg"][idx],
            rtol=2.0e-6,
            err_msg=f"f64 lnsg mismatch in regime {name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.modal_wet.dens),
            f64["dens"][idx],
            rtol=2.0e-6,
            err_msg=f"f64 dens mismatch in regime {name}",
        )

        # Native float32 CMAQ parity (note: TMASS - m_I_new in REAL(4) loses ~11 bits
        # when m_J starts at CONMIN and receives ~0.03% of m_I, giving ~1e-4 f32 noise)
        np.testing.assert_allclose(
            np.asarray(res.aero.mass),
            f32["mass"][idx],
            rtol=2.0e-4,
            atol=1.0e-20,
            err_msg=f"f32 mass mismatch in regime {name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.aero.num),
            f32["num"][idx],
            rtol=5.0e-5,
            atol=1.0e-20,
            err_msg=f"f32 num mismatch in regime {name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.aero.srf),
            f32["srf"][idx],
            rtol=5.0e-5,
            atol=1.0e-20,
            err_msg=f"f32 srf mismatch in regime {name}",
        )

        # Confirm mode-merging regimes actually triggered as expected
        if name == "modemerge_interior":
            fm3 = float(res.merge_fracs[2])
            assert 0.0 < fm3 < 0.5, f"Expected interior merge fraction in (0, 0.5), got {fm3}"
        elif name == "modemerge_50pct_cap":
            fm3 = float(res.merge_fracs[2])
            assert abs(fm3 - 0.5) < 1.0e-12, f"Expected capped fm3 == 0.5, got {fm3}"
        elif name in ("fresh_nucleation", "aged_accumulation", "seasalt_dust_coarse", "clean_background"):
            np.testing.assert_array_equal(np.asarray(res.merge_fracs), np.zeros(3))


# ---------------------------------------------------------------------------
# 4. Physics invariants: mass conservation, non-negativity, monotonicity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fastcoag", [True, False])
@pytest.mark.parametrize("coag_moments", [2, 3])
def test_mass_conservation_and_nonnegativity(aero_table, fastcoag, coag_moments):
    """Total mass per species (I + J + K) is conserved to machine precision."""
    regimes = _build_regime_cases(aero_table)
    for name, state, temp, pres, dt, cgr in regimes:
        res = microphysics_step(
            aero_table,
            state,
            temp,
            pres,
            dt,
            cgr,
            fastcoag=fastcoag,
            coag_moments=coag_moments,
            do_modemerge=True,
            minchk=True,
        )

        # Strict non-negativity everywhere
        assert bool(jnp.all(res.aero.mass >= 0.0)), f"Negative mass in {name}"
        assert bool(jnp.all(res.aero.num > 0.0)), f"Non-positive num in {name}"
        assert bool(jnp.all(res.aero.srf > 0.0)), f"Non-positive srf in {name}"
        assert bool(jnp.all(res.modal_wet.dg > 0.0)), f"Non-positive dg in {name}"
        assert bool(jnp.all(res.modal_wet.lnsg > 0.0)), f"Non-positive lnsg in {name}"

        # Per-species total mass (I + J + K) conservation to machine precision
        mass_in_tot = np.sum(np.asarray(state.mass), axis=-1)
        mass_out_tot = np.sum(np.asarray(res.aero.mass), axis=-1)
        np.testing.assert_allclose(
            mass_out_tot,
            mass_in_tot,
            rtol=1.0e-13,
            atol=1.0e-22,
            err_msg=f"Mass conservation violated in {name} (fastcoag={fastcoag}, cm={coag_moments})",
        )

        # Coarse mode mass is strictly invariant (B_ik = B_jk = 0, merge is I -> J only)
        np.testing.assert_allclose(
            np.asarray(res.aero.mass[:, ICOR]),
            np.asarray(state.mass[:, ICOR]),
            rtol=1.0e-14,
            atol=1.0e-22,
            err_msg=f"Coarse mass changed in {name}",
        )


@pytest.mark.parametrize("fastcoag", [True, False])
def test_coagulation_number_monotonicity_and_modemerge_conservation(aero_table, fastcoag):
    """Total number is monotonically non-increasing under coagulation and conserved under merge."""
    regimes = _build_regime_cases(aero_table)
    _, st_nuc, temp, pres, _, _ = regimes[0]

    # Coagulation-only sweep over dt = [0, 60, 300, 1200, 3600]
    dts = [0.0, 60.0, 300.0, 1200.0, 3600.0]
    tot_nums = []
    ait_so4 = []
    acc_so4 = []
    for dt in dts:
        res = microphysics_step(
            aero_table,
            st_nuc,
            temp,
            pres,
            dt,
            (0.0, 0.0),
            fastcoag=fastcoag,
            coag_moments=3,
            do_modemerge=False,
            minchk=True,
        )
        tot_nums.append(float(jnp.sum(res.aero.num)))
        ait_so4.append(float(res.aero.mass[aero_table.aso4_idx, IAIT]))
        acc_so4.append(float(res.aero.mass[aero_table.aso4_idx, IACC]))

    for k in range(len(dts) - 1):
        assert tot_nums[k + 1] < tot_nums[k], f"Number not strictly decreasing: {tot_nums}"
        assert ait_so4[k + 1] < ait_so4[k], f"Aitken SO4 not decreasing: {ait_so4}"
        assert acc_so4[k + 1] > acc_so4[k], f"Accum SO4 not increasing: {acc_so4}"

    # Mode-merge-only (dt=0): total number (I + J) conserved and fm3 <= 0.5
    _, st_mm, t_mm, p_mm, _, cgr_mm = regimes[3]
    res_mm = microphysics_step(
        aero_table,
        st_mm,
        t_mm,
        p_mm,
        0.0,
        cgr_mm,
        fastcoag=fastcoag,
        coag_moments=2,
        do_modemerge=True,
        minchk=True,
    )
    assert float(res_mm.merge_fracs[2]) <= 0.5 + 1.0e-15
    np.testing.assert_allclose(
        float(jnp.sum(res_mm.aero.num[:2])),
        float(jnp.sum(st_mm.num[:2])),
        rtol=1.0e-13,
    )


def test_coag_moments_3_analytic_and_fast_vs_gh_agreement(aero_table):
    """Verify coag_moments=3 analytical M2 ODE solution and GETCOAGS vs GH physical agreement."""
    _, st_nuc, temp, pres, dt, _ = _build_regime_cases(aero_table)[0]
    min_num, min_m2 = calc_aeromode_min_moments(aero_table)
    from cmaq_jax.microphysics import _initial_wet_getpar

    mass0, modal0 = _initial_wet_getpar(aero_table, st_nuc, min_num[ICOR], minchk=True)
    _, _, m2_cm3, coeffs = coagulation_step(
        aero_table,
        mass0,
        modal0,
        jnp.asarray(temp),
        jnp.asarray(pres),
        jnp.asarray(dt),
        min_num,
        min_m2,
        fastcoag=True,
        coag_moments=3,
        minchk=True,
    )

    # Check exact analytic ODE solution for Aitken and Accum M2 (aero_subs.F L546-580)
    m0_i, m0_j = float(modal0.m0[IAIT]), float(modal0.m0[IACC])
    m2_i0, m2_j0 = float(modal0.m2[IAIT]), float(modal0.m2[IACC])
    loss_i = ((float(coeffs.qs11) * m0_i + float(coeffs.qs12) * m0_j) * m0_i) / m2_i0
    m2_i_exact = m2_i0 * math.exp(-loss_i * dt)

    prod_j = float(coeffs.qs21) * m0_i * m0_j
    loss_j = (float(coeffs.qs22) * m0_j * m0_j) / m2_j0
    pol_j = prod_j / loss_j
    m2_j_exact = pol_j + (m2_j0 - pol_j) * math.exp(-loss_j * dt)

    np.testing.assert_allclose(float(m2_cm3[IAIT]), m2_i_exact, rtol=1.0e-13)
    np.testing.assert_allclose(float(m2_cm3[IACC]), m2_j_exact, rtol=1.0e-13)
    assert float(m2_cm3[IAIT]) < m2_i0

    # Verify GETCOAGS (fastcoag=True) and Gauss-Hermite (fastcoag=False) agree physically
    res_fast = microphysics_step(
        aero_table, st_nuc, temp, pres, dt, (0.0, 0.0), fastcoag=True, coag_moments=3
    )
    res_gh = microphysics_step(
        aero_table, st_nuc, temp, pres, dt, (0.0, 0.0), fastcoag=False, coag_moments=3
    )
    np.testing.assert_allclose(
        np.asarray(res_fast.aero.num), np.asarray(res_gh.aero.num), rtol=0.10
    )
    np.testing.assert_allclose(
        np.asarray(res_fast.aero.mass), np.asarray(res_gh.aero.mass), rtol=0.05, atol=1.0e-12
    )


# ---------------------------------------------------------------------------
# 5. End-to-end jax.grad vs centered finite differences
# ---------------------------------------------------------------------------
def _centered_fd_grad(fn, x: np.ndarray, rel_eps: float = 1.0e-6) -> np.ndarray:
    """Compute centered finite-difference gradient for a scalar-valued function."""
    x_flat = np.asarray(x, dtype=np.float64).ravel()
    g_flat = np.zeros_like(x_flat)
    for k in range(x_flat.size):
        h = max(abs(x_flat[k]) * rel_eps, 1.0e-10)
        xp = x_flat.copy()
        xm = x_flat.copy()
        xp[k] += h
        xm[k] -= h
        g_flat[k] = (float(fn(xp.reshape(x.shape))) - float(fn(xm.reshape(x.shape)))) / (2.0 * h)
    return g_flat.reshape(x.shape)


@pytest.mark.parametrize(
    "regime_idx,fastcoag,coag_moments",
    [
        (0, True, 2),   # fresh nucleation, GETCOAGS, 2-moment
        (0, True, 3),   # fresh nucleation, GETCOAGS, 3-moment
        (0, False, 2),  # fresh nucleation, Gauss-Hermite, 2-moment
        (0, False, 3),  # fresh nucleation, Gauss-Hermite, 3-moment
        (2, True, 2),   # mode-merge interior, GETCOAGS, 2-moment
        (2, True, 3),   # mode-merge interior, GETCOAGS, 3-moment
        (2, False, 2),  # mode-merge interior, Gauss-Hermite, 2-moment
        (2, False, 3),  # mode-merge interior, Gauss-Hermite, 3-moment
        (3, True, 2),   # mode-merge 50% cap active, GETCOAGS, 2-moment
    ],
)
def test_jax_grad_vs_finite_differences(aero_table, regime_idx, fastcoag, coag_moments):
    """Verify end-to-end jax.grad matches centered finite differences across all modes."""
    name, state, temp, pres, dt, cgr = _build_regime_cases(aero_table)[regime_idx]

    # Parameterize a low-dimensional smooth perturbation vector covering:
    # [scale_mass_I, scale_mass_J, scale_num_I, scale_num_J, scale_srf_I, scale_srf_J, temp, pres, dt]
    base_params = jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, temp, pres, dt], dtype=jnp.float64)
    cgr_arr = jnp.asarray(cgr, dtype=jnp.float64)

    def loss_fn(p: jax.Array) -> jax.Array:
        m = state.mass.at[:, IAIT].multiply(p[0]).at[:, IACC].multiply(p[1])
        n = state.num.at[IAIT].multiply(p[2]).at[IACC].multiply(p[3])
        s = state.srf.at[IAIT].multiply(p[4]).at[IACC].multiply(p[5])
        st = AeroState(mass=m, num=n, srf=s)
        res = microphysics_step(
            aero_table,
            st,
            p[6],
            p[7],
            p[8],
            cgr_arr,
            fastcoag=fastcoag,
            coag_moments=coag_moments,
            do_modemerge=True,
            minchk=True,
        )
        # Composite scalar objective exercising mass, num, srf, dg, lnsg
        return (
            jnp.sum(res.aero.mass[:, IAIT]) * 1.3
            + jnp.sum(res.aero.mass[:, IACC]) * 0.7
            + jnp.log(res.aero.num[IAIT]) * 0.5
            + jnp.log(res.aero.num[IACC]) * 0.4
            + jnp.log(res.aero.srf[IAIT]) * 0.3
            + jnp.log(res.aero.srf[IACC]) * 0.2
            + jnp.log(res.modal_wet.dg[IAIT]) * 0.25
            + res.modal_wet.lnsg[IACC] * 0.6
        )

    g_ad = np.asarray(jax.grad(loss_fn)(base_params), dtype=np.float64)
    g_fd = _centered_fd_grad(lambda x: loss_fn(jnp.asarray(x, dtype=jnp.float64)), np.asarray(base_params))

    assert np.all(np.isfinite(g_ad)), f"Non-finite AD grad in {name}: {g_ad}"
    np.testing.assert_allclose(
        g_ad,
        g_fd,
        rtol=1.0e-5,
        atol=1.0e-8,
        err_msg=f"AD vs FD mismatch in {name} (fastcoag={fastcoag}, cm={coag_moments})",
    )


# ---------------------------------------------------------------------------
# 6. Zero-NaN degenerate edge cases (forward & backward)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fastcoag", [True, False])
@pytest.mark.parametrize("coag_moments", [2, 3])
def test_zero_nan_degenerate_edge_cases(aero_table, fastcoag, coag_moments):
    """Verify forward outputs and jax.grad have zero NaN/Inf on all degenerate states."""
    # 1. Identical diameters & identical sigma_g with active mode merge
    st_ident = AeroState.from_modal_params(
        table=aero_table,
        species_ugm3={"ASO4I": 2.0, "AH2OI": 1.0, "ASO4J": 1.0, "AH2OJ": 0.5, "ASOIL": 1.0},
        dg_dry=(60.0e-9, 60.0e-9, 600.0e-9),
        sigma_g=(1.80, 1.80, 2.20),
    )

    # 2. Zero Aitken mass/num/srf
    st_zero_i = AeroState(
        mass=st_ident.mass.at[:, IAIT].set(0.0),
        num=st_ident.num.at[IAIT].set(0.0),
        srf=st_ident.srf.at[IAIT].set(0.0),
    )

    # 3. Zero Accumulation mass/num/srf
    st_zero_j = AeroState(
        mass=st_ident.mass.at[:, IACC].set(0.0),
        num=st_ident.num.at[IACC].set(0.0),
        srf=st_ident.srf.at[IACC].set(0.0),
    )

    # 4. All-zero state
    st_all_zero = AeroState(
        mass=jnp.zeros_like(st_ident.mass),
        num=jnp.zeros_like(st_ident.num),
        srf=jnp.zeros_like(st_ident.srf),
    )

    # 5. Imaginary GETAF discriminant (wide I > narrow J, ni > nj, triggered merge)
    st_imag = AeroState.from_modal_params(
        table=aero_table,
        species_ugm3={"ASO4I": 3.0, "ASO4J": 2.0, "ASOIL": 1.0},
        dg_dry=(45.0e-9, 95.0e-9, 600.0e-9),
        sigma_g=(2.30, 1.20, 2.20),
    )

    edge_cases = [
        ("identical_dg_sg", st_ident, 298.0, 101325.0, 120.0, (1.0e-15, 1.0e-16), True),
        ("zero_aitken_minchk", st_zero_i, 298.0, 101325.0, 120.0, (1.0e-15, 0.0), True),
        ("zero_aitken_nominchk", st_zero_i, 298.0, 101325.0, 120.0, (1.0e-15, 0.0), False),
        ("zero_accum_minchk", st_zero_j, 298.0, 101325.0, 120.0, (1.0e-15, 0.0), True),
        ("all_zero_minchk", st_all_zero, 298.0, 101325.0, 120.0, (1.0e-15, 0.0), True),
        ("all_zero_nominchk", st_all_zero, 298.0, 101325.0, 120.0, (1.0e-15, 0.0), False),
        ("imag_disc", st_imag, 298.0, 101325.0, 120.0, (1.0e-15, 1.0e-16), True),
        ("dt_zero", st_ident, 298.0, 101325.0, 0.0, (1.0e-15, 1.0e-16), True),
        ("dt_huge", st_ident, 298.0, 101325.0, 1.0e6, (1.0e-15, 1.0e-16), True),
        ("extreme_cold_lowp", st_ident, 100.0, 100.0, 60.0, (1.0e-15, 1.0e-16), True),
        ("extreme_hot_highp", st_ident, 500.0, 2.0e6, 60.0, (1.0e-15, 1.0e-16), True),
        ("cgr_tie", st_ident, 298.0, 101325.0, 60.0, (1.0e-15, 1.0e-15), True),
    ]

    for label, st, temp, pres, dt, cgr, minchk in edge_cases:
        def obj(mass, num, srf, t, p, d, c):
            res = microphysics_step(
                aero_table,
                AeroState(mass=mass, num=num, srf=srf),
                t,
                p,
                d,
                c,
                fastcoag=fastcoag,
                coag_moments=coag_moments,
                do_modemerge=True,
                minchk=minchk,
            )
            return (
                jnp.sum(res.aero.mass)
                + jnp.sum(res.aero.num) * 1.0e-9
                + jnp.sum(res.aero.srf) * 1.0e4
                + jnp.sum(res.modal_wet.dg) * 1.0e7
                + jnp.sum(res.modal_wet.lnsg)
                + jnp.sum(res.merge_fracs)
            )

        val, grads = jax.value_and_grad(obj, argnums=(0, 1, 2, 3, 4, 5, 6))(
            st.mass,
            st.num,
            st.srf,
            jnp.asarray(temp, dtype=jnp.float64),
            jnp.asarray(pres, dtype=jnp.float64),
            jnp.asarray(dt, dtype=jnp.float64),
            jnp.asarray(cgr, dtype=jnp.float64),
        )
        assert bool(jnp.isfinite(val)), f"Non-finite output in {label}"
        for gi, g in enumerate(grads):
            assert bool(jnp.all(jnp.isfinite(g))), (
                f"Non-finite gradient arg {gi} in {label} "
                f"(fastcoag={fastcoag}, cm={coag_moments})"
            )


def test_getaf_and_xnum_cap_tie_gradients():
    """Verify getaf at DISC=0 / identical dg=sg and modemerge XNUM=XXM3 tie produce finite grads."""
    # 1. Exact tie in getaf when dgni == dgnj and xlsgi == xlsgj
    g_ident = jax.grad(
        lambda x: getaf(x[0], x[1], x[2], x[3], x[4], x[5])
    )(jnp.asarray([1.0e10, 1.0e10, 50.0e-9, 50.0e-9, math.log(1.8), math.log(1.8)]))
    assert bool(jnp.all(jnp.isfinite(g_ident)))

    # 2. Exact zero-discriminant tangent in getaf:
    # With alfa != 1, yji = 0 -> bb = 0, cc = ln(alfa * nj / ni) = 0 -> disc = 0!
    lnsgi = math.log(1.6)
    lnsgj = math.log(2.0)
    alfa = lnsgi / lnsgj
    ni = 1.0e10
    nj = ni / alfa  # so alfa * nj / ni == 1 -> L = 0 -> cc = 0 -> disc = 0
    g_zero_disc = jax.grad(
        lambda x: getaf(x[0], x[1], x[2], x[3], x[4], x[5])
    )(jnp.asarray([ni, nj, 50.0e-9, 50.0e-9, lnsgi, lnsgj]))
    assert bool(jnp.all(jnp.isfinite(g_zero_disc)))

    # 3. Exact tie AAA == XXM3 in modemerge_step:
    # Solve analytically for nj so that getaf(ni, nj, dgni, dgnj, lnsgi, lnsgj) == xxm3:
    #   L = alpha^2 * (x - yji)^2 - x^2  =>  nj = (ni / alpha) * exp(L)
    table = load_aero_table()
    from cmaq_jax.microphysics import _SQRT2_CMAQ, _initial_wet_getpar

    dgi_tie, dgj_tie = 50.0e-9, 95.0e-9
    sgi_tie, sgj_tie = 1.65, 1.95
    lnsgi_tie, lnsgj_tie = math.log(sgi_tie), math.log(sgj_tie)
    alfa_tie = lnsgi_tie / lnsgj_tie
    yji_tie = math.log(dgj_tie / dgi_tie) / (_SQRT2_CMAQ * lnsgi_tie)
    xxm3_tie = 3.0 * lnsgi_tie / _SQRT2_CMAQ
    l_tie = alfa_tie**2 * (xxm3_tie - yji_tie) ** 2 - xxm3_tie**2

    st_base = AeroState.from_modal_params(
        table,
        {"ASO4I": 2.0, "ASO4J": 2.0, "ASOIL": 1.0},
        dg_dry=(dgi_tie, dgj_tie, 600.0e-9),
        sigma_g=(sgi_tie, sgj_tie, 2.20),
    )
    ni_tie = float(st_base.num[IAIT])
    nj_target = (ni_tie / alfa_tie) * math.exp(l_tie)
    assert ni_tie > nj_target > 0.0
    scale_j = nj_target / float(st_base.num[IACC])
    st_tie = AeroState(
        mass=st_base.mass.at[:, IACC].multiply(scale_j),
        num=st_base.num.at[IACC].multiply(scale_j),
        srf=st_base.srf.at[IACC].multiply(scale_j),
    )

    min_num, _ = calc_aeromode_min_moments(table)
    mass0, modal0 = _initial_wet_getpar(table, st_tie, min_num[ICOR], minchk=True)
    aaa_check = float(
        getaf(
            modal0.m0[IAIT],
            modal0.m0[IACC],
            modal0.dg[IAIT],
            modal0.dg[IACC],
            modal0.lnsg[IAIT],
            modal0.lnsg[IACC],
        )
    )
    xxm3_check = 3.0 * float(modal0.lnsg[IAIT]) / _SQRT2_CMAQ
    assert abs(aaa_check - xxm3_check) < 1.0e-12, (
        f"Expected exact AAA == XXM3 tie, got aaa={aaa_check}, xxm3={xxm3_check}"
    )

    def mm_loss(m, n, s2):
        mo, n_o, s_o, fr = modemerge_step(
            table, m, n, s2, jnp.asarray([1.0e-15, 1.0e-16], dtype=jnp.float64)
        )
        return jnp.sum(mo) + jnp.sum(n_o) * 1.0e-9 + jnp.sum(s_o) * 1.0e4 + jnp.sum(fr)

    grads = jax.grad(mm_loss, argnums=(0, 1, 2))(mass0, modal0.m0, modal0.m2)
    for g in grads:
        assert bool(jnp.all(jnp.isfinite(g)))

    # 4. Exact right-sided dt = 0 derivative on Aitken number matches analytic -(A*Y0^2 + B*Y0)
    _, st_nuc, temp_nuc, pres_nuc, _, _ = _build_regime_cases(table)[0]

    def aitken_num_vs_dt(dt_val: jax.Array) -> jax.Array:
        res = microphysics_step(
            table,
            st_nuc,
            temp_nuc,
            pres_nuc,
            dt_val,
            (0.0, 0.0),
            fastcoag=True,
            coag_moments=2,
            do_modemerge=False,
            minchk=True,
        )
        return res.aero.num[IAIT]

    dnum_ddt_ad = float(jax.grad(aitken_num_vs_dt)(jnp.asarray(0.0, dtype=jnp.float64)))
    h_dt = 1.0e-4
    dnum_ddt_rfd = (
        float(aitken_num_vs_dt(jnp.asarray(h_dt, dtype=jnp.float64)))
        - float(aitken_num_vs_dt(jnp.asarray(0.0, dtype=jnp.float64)))
    ) / h_dt
    assert dnum_ddt_ad < 0.0
    np.testing.assert_allclose(dnum_ddt_ad, dnum_ddt_rfd, rtol=1.0e-4)


# ---------------------------------------------------------------------------
# 7. 3D (4, 8, 8) jax.jit + jax.vmap Fortran parity & batched gradient test
# ---------------------------------------------------------------------------
def test_3d_grid_jit_vmap_fortran_parity_and_batched_grad(aero_table, fortran_bins):
    """Verify 3D (4, 8, 8) microphysics_3d_step matches Fortran cell-by-cell and differentiates."""
    bin_f64, _ = fortran_bins
    nz, ny, nx = 4, 8, 8
    n_cells = nz * ny * nx
    regimes = _build_regime_cases(aero_table)
    rng = np.random.default_rng(2026)

    mass_3d = np.zeros((nz, ny, nx, aero_table.n_aerospc, N_MODE), dtype=np.float64)
    num_3d = np.zeros((nz, ny, nx, N_MODE), dtype=np.float64)
    srf_3d = np.zeros((nz, ny, nx, N_MODE), dtype=np.float64)
    temp_3d = np.zeros((nz, ny, nx), dtype=np.float64)
    pres_3d = np.zeros((nz, ny, nx), dtype=np.float64)
    cgr_3d = np.zeros((nz, ny, nx, 2), dtype=np.float64)
    dt_val = 180.0

    states_flat: list[AeroState] = []
    temps_flat: list[float] = []
    press_flat: list[float] = []
    dts_flat: list[float] = []
    cgrs_flat: list[tuple[float, float]] = []

    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                base_idx = (k * ny * nx + j * nx + i) % len(regimes)
                _, st_base, t_base, p_base, _, cgr_base = regimes[base_idx]
                scale_m = rng.uniform(0.7, 1.4, size=(1, N_MODE))
                scale_n = rng.uniform(0.8, 1.25, size=(N_MODE,))
                m_cell = np.asarray(st_base.mass) * scale_m
                # Keep inactive species strictly zero
                m_cell = np.where(np.asarray(aero_table.mode_present), np.maximum(m_cell, CONMIN), 0.0)
                n_cell = np.asarray(st_base.num) * scale_n
                s_cell = np.asarray(st_base.srf) * (scale_m[0] ** (2.0 / 3.0)) * (scale_n ** (1.0 / 3.0))
                t_cell = float(np.clip(t_base + rng.uniform(-8.0, 8.0), 210.0, 320.0))
                p_cell = float(p_base * rng.uniform(0.92, 1.05))
                cgr_cell = (
                    float(cgr_base[0] * rng.uniform(0.8, 1.2)),
                    float(cgr_base[1] * rng.uniform(0.8, 1.2)),
                )

                mass_3d[k, j, i] = m_cell
                num_3d[k, j, i] = n_cell
                srf_3d[k, j, i] = s_cell
                temp_3d[k, j, i] = t_cell
                pres_3d[k, j, i] = p_cell
                cgr_3d[k, j, i] = cgr_cell

                states_flat.append(
                    AeroState(
                        mass=jnp.asarray(m_cell, dtype=jnp.float64),
                        num=jnp.asarray(n_cell, dtype=jnp.float64),
                        srf=jnp.asarray(s_cell, dtype=jnp.float64),
                    )
                )
                temps_flat.append(t_cell)
                press_flat.append(p_cell)
                dts_flat.append(dt_val)
                cgrs_flat.append(cgr_cell)

    f64 = run_fortran_step(bin_f64, states_flat, temps_flat, press_flat, dts_flat, cgrs_flat)

    state_3d = AeroState(
        mass=jnp.asarray(mass_3d, dtype=jnp.float64),
        num=jnp.asarray(num_3d, dtype=jnp.float64),
        srf=jnp.asarray(srf_3d, dtype=jnp.float64),
    )
    temp_j = jnp.asarray(temp_3d, dtype=jnp.float64)
    pres_j = jnp.asarray(pres_3d, dtype=jnp.float64)
    cgr_j = jnp.asarray(cgr_3d, dtype=jnp.float64)

    jit_step = jax.jit(
        lambda st, t, p, c: microphysics_3d_step(
            aero_table, st, t, p, dt_val, c, fastcoag=True, coag_moments=2
        )
    )
    res_3d = jit_step(state_3d, temp_j, pres_j, cgr_j)

    assert res_3d.aero.mass.shape == (nz, ny, nx, aero_table.n_aerospc, N_MODE)
    assert res_3d.aero.num.shape == (nz, ny, nx, N_MODE)
    assert res_3d.aero.srf.shape == (nz, ny, nx, N_MODE)
    assert res_3d.modal_wet.dg.shape == (nz, ny, nx, N_MODE)
    assert res_3d.merge_fracs.shape == (nz, ny, nx, 3)

    # Cell-by-cell Fortran parity across all 256 cells
    np.testing.assert_allclose(
        np.asarray(res_3d.aero.mass).reshape((n_cells, aero_table.n_aerospc, N_MODE)),
        f64["mass"],
        rtol=2.0e-6,
        atol=1.0e-22,
    )
    np.testing.assert_allclose(
        np.asarray(res_3d.aero.num).reshape((n_cells, N_MODE)),
        f64["num"],
        rtol=2.0e-6,
        atol=1.0e-22,
    )
    np.testing.assert_allclose(
        np.asarray(res_3d.aero.srf).reshape((n_cells, N_MODE)),
        f64["srf"],
        rtol=2.0e-6,
        atol=1.0e-22,
    )

    # Exact 3D total mass conservation across all 256 cells x 56 species
    np.testing.assert_allclose(
        np.sum(np.asarray(res_3d.aero.mass), axis=-1),
        np.sum(mass_3d, axis=-1),
        rtol=1.0e-13,
        atol=1.0e-22,
    )

    # Batched 3D jax.grad verification vs centered FD at probe cells
    def loss_3d(mass_arr, num_arr, srf_arr, t_arr, p_arr):
        out = microphysics_3d_step(
            aero_table,
            AeroState(mass=mass_arr, num=num_arr, srf=srf_arr),
            t_arr,
            p_arr,
            dt_val,
            cgr_j,
            fastcoag=True,
            coag_moments=2,
        )
        return (
            jnp.sum(out.aero.mass[..., IACC])
            + 0.1 * jnp.sum(jnp.log(out.aero.num))
            + 0.1 * jnp.sum(jnp.log(out.aero.srf))
        )

    g_mass, g_num, g_srf, g_t, g_p = jax.jit(
        jax.grad(loss_3d, argnums=(0, 1, 2, 3, 4))
    )(state_3d.mass, state_3d.num, state_3d.srf, temp_j, pres_j)

    for g in (g_mass, g_num, g_srf, g_t, g_p):
        assert bool(jnp.all(jnp.isfinite(g)))

    # Probe centered FD on 3 distinct cells (coag-only, mode-merge interior, mode-merge cap)
    for cell in [(0, 0, 0), (0, 0, 2), (0, 0, 3)]:
        k, j, i = cell
        h_t = 1.0e-4
        tp = temp_j.at[k, j, i].add(h_t)
        tm = temp_j.at[k, j, i].add(-h_t)
        fd_t = (
            float(loss_3d(state_3d.mass, state_3d.num, state_3d.srf, tp, pres_j))
            - float(loss_3d(state_3d.mass, state_3d.num, state_3d.srf, tm, pres_j))
        ) / (2.0 * h_t)
        np.testing.assert_allclose(float(g_t[k, j, i]), fd_t, rtol=1.0e-5, atol=1.0e-8)

        h_n = float(state_3d.num[k, j, i, IAIT]) * 1.0e-6
        np_ = state_3d.num.at[k, j, i, IAIT].add(h_n)
        nm_ = state_3d.num.at[k, j, i, IAIT].add(-h_n)
        fd_n = (
            float(loss_3d(state_3d.mass, np_, state_3d.srf, temp_j, pres_j))
            - float(loss_3d(state_3d.mass, nm_, state_3d.srf, temp_j, pres_j))
        ) / (2.0 * h_n)
        np.testing.assert_allclose(float(g_num[k, j, i, IAIT]), fd_n, rtol=1.0e-5, atol=1.0e-12)
