"""Verification tests for CMAQ-JAX metastable ISORROPIA II (`isorropia.py`).

Tests cover:
1. Thermodynamic building blocks:
   - `calc_zsr_m0`: exact match to CMAQ `BLKISO` at 1% RH knots, C1 smoothness
     and finite `jax.grad` across knots, and safe clamping outside `[0.01, 1.0]`.
   - `calc_equilibrium_log_constants`: exact 298.15 K values and smooth C1
     van 't Hoff derivatives across 298.15 K.
   - `calc_activity_coeffs`: direct parity against untouched CMAQ Fortran
     `CALCACT4` (`IACALC=0`) across low/medium/high ionic strengths, crustal
     and non-crustal compositions, and cold/warm temperatures.
2. Forward mode (`CNTRL = [0, 1]`) parity against untouched CMAQ v6.0 Fortran
   (`reference/fortran_isorropia/build/eval_isorropia`) in both tight analytic
   (`IACALC=0, NSWEEP=30`) and CMAQ production (`IACALC=1, NSWEEP=4`) settings
   across sulfate-poor, sulfate-rich (free acid & no free acid), sea-salt,
   crustal-rich, cold/warm, low/high RH, and 2/3/5-species regimes.
3. Reverse mode (`CNTRL = [1, 1]`) verification:
   - Exact ZSR water parity against Fortran across all regimes and full `H+` /
     `gas` / `aerliq` parity on sulfate-rich regimes (where CMAQ populates `W`).
   - Exact Forward -> Reverse round-trip consistency (`< 1e-10`).
   - Smooth traversal and finite `jax.grad` across the electroneutrality cliff
     (`Delta Q = 0`).
   - `include_undissociated_aq=False` (default) vs `True` mass-action closure.
4. Implicit Function Theorem (`@jax.custom_vjp`) differentiability:
   - `jax.grad` vs centered finite differences across all 10 inputs
     `(Na, SO4, NH4, NO3, Cl, Ca, K, Mg, RH, T)` for Forward and Reverse modes.
   - Zero-NaN gradient guards at extreme/degenerate edge cases.
5. Physics invariants & 3D GPU vectorization:
   - Exact element mass conservation, electroneutrality, all 5 thermodynamic
     `K`-product closures, extensive scaling invariance, and monotonicity.
   - 3D `(nz, ny, nx)` `jax.jit` + `jax.vmap` convergence (256/256 cells),
     single-cell parity, and batched 3D `jax.grad`.
"""

from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from cmaq_jax.isorropia import (
    IDX_CA,
    IDX_CL,
    IDX_K,
    IDX_MG,
    IDX_NA,
    IDX_NH4,
    IDX_NO3,
    IDX_SO4,
    R_GAS_ISO,
    IsorropiaResult,
    calc_activity_coeffs,
    calc_equilibrium_log_constants,
    calc_zsr_m0,
    calc_zsr_water,
    isorropia_forward,
    isorropia_reverse,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_DIR = REPO_ROOT / "reference" / "fortran_isorropia"
EVAL_ISO_BIN = FORTRAN_DIR / "build" / "eval_isorropia"

# Reusable JIT-compiled entry points so tests compile once per module
_FWD_JIT = jax.jit(isorropia_forward)
_REV_JIT = jax.jit(isorropia_reverse)
_REV_AQ_JIT = jax.jit(lambda w, r, t: isorropia_reverse(w, r, t, include_undissociated_aq=True))
_FWD_EXACT_JIT = jax.jit(lambda w, r, t: isorropia_forward(w, r, t, cmaq_iso_compat=False))
_REV_EXACT_JIT = jax.jit(lambda w, r, t: isorropia_reverse(w, r, t, cmaq_iso_compat=False))
_REV_AQ_EXACT_JIT = jax.jit(
    lambda w, r, t: isorropia_reverse(w, r, t, include_undissociated_aq=True, cmaq_iso_compat=False)
)


@dataclass(frozen=True)
class FortranIsoOutput:
    """Parsed output record from `reference/fortran_isorropia/build/eval_isorropia`."""

    wt: np.ndarray        # (8,)  [mol m^-3]
    gas: np.ndarray       # (3,)  [mol m^-3] (NH3, HNO3, HCl)
    aerliq: np.ndarray    # (15,) [mol m^-3]
    aersld: np.ndarray    # (19,) [mol m^-3]
    other: np.ndarray     # (9,)
    water: float          # [kg H2O m^-3]
    gama: np.ndarray      # (23,) [1]
    molalr: np.ndarray    # (23,) [mol m^-3]
    m0: np.ndarray        # (23,) [mol kg^-1]
    nofer: int


@pytest.fixture(scope="module")
def fortran_iso_bin() -> Path:
    """Ensure the untouched CMAQ ISORROPIA II Fortran reference binary is built."""
    env_bin = os.environ.get("CMAQ_FORTRAN_ISO_BIN")
    if env_bin:
        p = Path(env_bin)
        assert p.exists(), f"CMAQ_FORTRAN_ISO_BIN does not exist: {p}"
        return p
    if not EVAL_ISO_BIN.exists():
        if not FORTRAN_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(
            ["make", "-C", str(FORTRAN_DIR)],
            check=True,
            capture_output=True,
            text=True,
        )
    assert EVAL_ISO_BIN.exists(), f"Missing Fortran binary: {EVAL_ISO_BIN}"
    return EVAL_ISO_BIN


def run_fortran_isorropia(
    binary: Path,
    cases: list[tuple[np.ndarray, float, float, float]],
    *,
    iacalc: int = 0,
    nsweep: int = 30,
    maxit: int = 200,
    eps: float = 1.0e-10,
    epsact: float = 1.0e-6,
    nadj: int = 1,
) -> list[FortranIsoOutput]:
    """Run a batch of `(wi, rh, temp, cntrl1)` cases through CMAQ Fortran ISORROPIA II.

    Args:
        binary: Path to `eval_isorropia`.
        cases: Sequence of `(wi[8], rh, temp, cntrl1)` where `cntrl1 = 0.0` (forward)
            or `1.0` (reverse); `cntrl2` is fixed to `1.0` (metastable).
        iacalc: 0 = analytic `KMFUL4`, 1 = CMAQ table `KMTAB`.
        nsweep: Outer activity-coefficient sweeps.
        maxit: Max inner iterations.
        eps: Inner convergence tolerance.
        epsact: Activity-coefficient convergence tolerance.
        nadj: 1 = enable CMAQ `ADJUST`, 0 = disable.

    Returns:
        List of parsed `FortranIsoOutput` objects matching `cases`.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "in.bin"
        out_path = Path(tmpdir) / "out.bin"

        with in_path.open("wb") as f:
            f.write(
                struct.pack(
                    "<iiiiddi",
                    len(cases),
                    iacalc,
                    nsweep,
                    maxit,
                    eps,
                    epsact,
                    nadj,
                )
            )
            for wi, rh, temp, cntrl1 in cases:
                wi_arr = np.asarray(wi, dtype=np.float64)
                assert wi_arr.shape == (8,)
                f.write(wi_arr.tobytes())
                f.write(struct.pack("<dddd", float(rh), float(temp), float(cntrl1), 1.0))

        subprocess.run(
            [str(binary), str(in_path), str(out_path)],
            check=True,
            capture_output=True,
            text=True,
        )

        # Output per case: 124 float64 + 1 int32 (+ optional 16-byte SCASI suffix)
        raw = out_path.read_bytes()
        rec_fmt_plain = "<124di"
        rec_fmt_scasi = "<124di16s"
        if len(raw) == len(cases) * struct.calcsize(rec_fmt_plain):
            rec_fmt = rec_fmt_plain
        elif len(raw) == len(cases) * struct.calcsize(rec_fmt_scasi):
            rec_fmt = rec_fmt_scasi
        else:
            raise AssertionError(f"Unexpected Fortran output size {len(raw)} for {len(cases)} cases")
        rec_size = struct.calcsize(rec_fmt)

        outputs: list[FortranIsoOutput] = []
        for idx in range(len(cases)):
            chunk = raw[idx * rec_size : (idx + 1) * rec_size]
            vals = struct.unpack(rec_fmt, chunk)
            d = np.asarray(vals[:124], dtype=np.float64)
            nofer = int(vals[124])
            outputs.append(
                FortranIsoOutput(
                    wt=d[0:8],
                    gas=d[8:11],
                    aerliq=d[11:26],
                    aersld=d[26:45],
                    other=d[45:54],
                    water=float(d[54]),
                    gama=d[55:78],
                    molalr=d[78:101],
                    m0=d[101:124],
                    nofer=nofer,
                )
            )
        return outputs


def _benchmark_regimes() -> dict[str, tuple[np.ndarray, float, float]]:
    """Standard 12-regime benchmark suite spanning CMAQ metastable branches.

    Returns dict mapping name -> `(wi[8] [mol m^-3], rh [1], temp [K])`.
    Component order: `(Na, SO4, NH4, NO3, Cl, Ca, K, Mg)`.
    """
    return {
        # Sulfate-poor urban haze (O7 / V7): R_SO4 > 2, R_CrNa < 2
        "so4_poor_urban": (
            np.array([2.0e-8, 1.5e-7, 6.0e-7, 2.5e-7, 3.0e-8, 5.0e-9, 5.0e-9, 5.0e-9]),
            0.70,
            298.15,
        ),
        "so4_poor_cold": (
            np.array([2.0e-8, 1.5e-7, 6.0e-7, 2.5e-7, 3.0e-8, 5.0e-9, 5.0e-9, 5.0e-9]),
            0.65,
            265.0,
        ),
        "so4_poor_warm": (
            np.array([2.0e-8, 1.5e-7, 6.0e-7, 2.5e-7, 3.0e-8, 5.0e-9, 5.0e-9, 5.0e-9]),
            0.75,
            310.0,
        ),
        "so4_poor_low_rh": (
            np.array([2.0e-8, 1.5e-7, 6.0e-7, 2.5e-7, 3.0e-8, 5.0e-9, 5.0e-9, 5.0e-9]),
            0.15,
            298.15,
        ),
        "so4_poor_high_rh": (
            np.array([2.0e-8, 1.5e-7, 6.0e-7, 2.5e-7, 3.0e-8, 5.0e-9, 5.0e-9, 5.0e-9]),
            0.98,
            298.15,
        ),
        # Sulfate-rich, no free acid (L9): 1 <= R_SO4 < 2
        "so4_rich_noacid": (
            np.array([2.0e-8, 2.5e-7, 3.2e-7, 8.0e-8, 2.0e-8, 1.0e-8, 5.0e-9, 5.0e-9]),
            0.70,
            298.15,
        ),
        # Sulfate-rich, free acid (K4): R_SO4 < 1
        "so4_rich_acid": (
            np.array([1.0e-8, 4.0e-7, 1.8e-7, 5.0e-8, 2.0e-8, 5.0e-9, 5.0e-9, 5.0e-9]),
            0.60,
            298.15,
        ),
        # Sea-salt Na-rich (M8 / U8): R_CrNa >= 2, R_Cr <= 2
        "seasalt_m8": (
            np.array([4.0e-7, 1.0e-7, 2.0e-7, 1.5e-7, 3.5e-7, 1.0e-8, 1.0e-8, 2.0e-8]),
            0.80,
            298.15,
        ),
        # Crustal / dust-rich (P13 / W13): R_Cr > 2 (with CaSO4 precipitation)
        "crustal_p13": (
            np.array([1.0e-7, 8.0e-8, 1.5e-7, 2.0e-7, 1.2e-7, 1.2e-7, 6.0e-8, 5.0e-8]),
            0.75,
            298.15,
        ),
        # Crustal-free 5-species (G5 / Q5)
        "no_crustal_g5": (
            np.array([4.0e-8, 1.2e-7, 4.5e-7, 2.0e-7, 4.0e-8, 0.0, 0.0, 0.0]),
            0.70,
            298.15,
        ),
        # 3-species NH4-SO4-NO3 (D3 / N3)
        "three_spc_d3": (
            np.array([0.0, 1.0e-7, 4.0e-7, 2.0e-7, 0.0, 0.0, 0.0, 0.0]),
            0.75,
            298.15,
        ),
        # 2-species NH4-SO4 (A2 / S2)
        "two_spc_a2": (
            np.array([0.0, 1.0e-7, 2.5e-7, 0.0, 0.0, 0.0, 0.0, 0.0]),
            0.70,
            298.15,
        ),
    }


# ---------------------------------------------------------------------------
# 1. Thermodynamic building-block tests
# ---------------------------------------------------------------------------
class TestBuildingBlocks:
    def test_zsr_m0_exact_at_knots_and_c1_smooth(self, fortran_iso_bin: Path) -> None:
        """`calc_zsr_m0` matches CMAQ `BLKISO` at 1% RH knots and is C1-smooth."""
        # Non-zero indices in CMAQ M0(1..23): 1-based {1..7, 9, 12, 13, 15..23}
        active_idx = np.array([0, 1, 2, 3, 4, 5, 6, 8, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22])
        wi_dummy = np.array([2e-8, 1.5e-7, 6e-7, 2.5e-7, 3e-8, 5e-9, 5e-9, 5e-9])
        rhs = [0.15, 0.50, 0.75, 0.95]

        ftn_out = run_fortran_isorropia(
            fortran_iso_bin, [(wi_dummy, rh, 298.15, 0.0) for rh in rhs]
        )
        for rh, fout in zip(rhs, ftn_out):
            m0_jax = np.asarray(calc_zsr_m0(jnp.asarray(rh)))
            # CMAQ BLKISO stores AW* tables in single-precision REAL (float32),
            # so Fortran M0 matches exact float64 knots to ~3.5e-8 relative.
            np.testing.assert_allclose(
                m0_jax[active_idx], fout.m0[active_idx], rtol=1.0e-7, atol=1.0e-7
            )

        # C1 continuity of d(m0)/d(RH) across knot boundaries
        jac_fn = jax.jit(jax.jacfwd(calc_zsr_m0))
        for knot in [0.25, 0.50, 0.75, 0.80]:
            eps = 1.0e-6
            dm_left = np.asarray(jac_fn(jnp.asarray(knot - eps)))
            dm_right = np.asarray(jac_fn(jnp.asarray(knot + eps)))
            dm_at = np.asarray(jac_fn(jnp.asarray(knot)))
            assert np.all(np.isfinite(dm_at))
            np.testing.assert_allclose(dm_left, dm_right, rtol=1.0e-3, atol=1.0e-3)

        # Safe clamping outside [0.01, 1.0] with zero NaN gradients, and nonzero
        # one-sided interior derivatives preserved at exact endpoints RH = 0.01 / 1.0.
        for rh_ext in [0.001, 0.01, 1.0, 1.05]:
            val = np.asarray(calc_zsr_m0(jnp.asarray(rh_ext)))
            grad_val = np.asarray(jac_fn(jnp.asarray(rh_ext)))
            assert np.all(np.isfinite(val)) and np.all(val > 0.0)
            assert np.all(np.isfinite(grad_val))
        assert bool(np.any(np.asarray(jac_fn(jnp.asarray(0.01))) != 0.0))
        assert bool(np.any(np.asarray(jac_fn(jnp.asarray(1.00))) != 0.0))

    def test_rtsafe_exponential_wall_and_zero_df(self) -> None:
        """`_solve_1d_y_bracketed` avoids exponential-wall creep and bisects at `df <= 1e-300`."""
        from cmaq_jax.isorropia import _solve_1d_y_bracketed

        # Exponential wall f(y) = exp(y) - 1e-18 on [-100, 10] starting at y_init = 0
        y_exp = _solve_1d_y_bracketed(
            lambda y: (jnp.exp(y) - 1.0e-18, jnp.exp(y)),
            jnp.asarray(-100.0),
            jnp.asarray(10.0),
            jnp.asarray(0.0),
            n_iter=24,
        )
        np.testing.assert_allclose(float(y_exp), float(np.log(1.0e-18)), rtol=1.0e-14, atol=1.0e-13)

        # Zero-derivative plateau df == 0 on y < 0 must bisect instead of silently freezing
        y_zdf = _solve_1d_y_bracketed(
            lambda y: (jnp.where(y < 0.0, -1.0, y + 1.0e-6), jnp.where(y < 0.0, 0.0, 1.0)),
            jnp.asarray(-10.0),
            jnp.asarray(10.0),
            jnp.asarray(-5.0),
            n_iter=36,
        )
        assert abs(float(y_zdf)) < 1.0e-8

    def test_equilibrium_constants_smooth_across_298k(self) -> None:
        """van 't Hoff log constants are C1-smooth across T = 298.15 K (no branch)."""
        ln_k_fn = jax.jit(lambda t: jnp.stack(calc_equilibrium_log_constants(t)))
        dlnk_dt = jax.jit(jax.jacfwd(ln_k_fn))

        k_298 = np.asarray(ln_k_fn(jnp.asarray(298.15)))
        # Exact reference K(298.15 K) values from CMAQ INIT4
        expected = np.log(
            np.array(
                [
                    1.015e-2,
                    57.639,
                    1.805e-5,
                    1.971e6,
                    1.971e6 / 2.500e3,
                    2.511e6,
                    2.511e6 / 2.100e5,
                    1.010e-14,
                ]
            )
        )
        np.testing.assert_allclose(k_298, expected, rtol=1.0e-12, atol=1.0e-12)

        g_lo = np.asarray(dlnk_dt(jnp.asarray(298.15 - 1.0e-5)))
        g_at = np.asarray(dlnk_dt(jnp.asarray(298.15)))
        g_hi = np.asarray(dlnk_dt(jnp.asarray(298.15 + 1.0e-5)))
        assert np.all(np.isfinite(g_at))
        np.testing.assert_allclose(g_lo, g_at, rtol=1.0e-5, atol=1.0e-6)
        np.testing.assert_allclose(g_hi, g_at, rtol=1.0e-5, atol=1.0e-6)

    def test_activity_coeffs_parity_vs_fortran_calcact4(self, fortran_iso_bin: Path) -> None:
        """`calc_activity_coeffs` matches CMAQ Fortran `CALCACT4` (`IACALC=0`)."""
        regimes = _benchmark_regimes()
        names = [
            "so4_poor_urban",
            "so4_poor_cold",
            "so4_poor_warm",
            "so4_rich_noacid",
            "so4_rich_acid",
            "seasalt_m8",
            "crustal_p13",
        ]
        cases = [(regimes[n][0], regimes[n][1], regimes[n][2], 0.0) for n in names]
        ftn_out = run_fortran_isorropia(fortran_iso_bin, cases, iacalc=0, nsweep=30)

        for name, (_, _, temp, _), fout in zip(names, cases, ftn_out):
            # Extract Fortran's exact 10 aqueous ion concentrations from AERLIQ(1..15)
            al = fout.aerliq
            molal = jnp.array(
                [al[0], al[1], al[2], al[3], al[4], al[5], al[6], al[12], al[13], al[14]]
            )
            gama_jax, ionic_jax = calc_activity_coeffs(
                molal, jnp.asarray(fout.water), jnp.asarray(temp)
            )
            gama_np = np.asarray(gama_jax)

            # CMAQ `CALCACT4` uses single-precision `REAL IONIC` & `REAL` KM temp factors,
            # giving <= 1% parity across all 23 activity coefficients (including ZIP=2 at T!=298 K).
            np.testing.assert_allclose(
                gama_np,
                fout.gama,
                rtol=1.0e-2,
                atol=1.0e-4,
                err_msg=f"CALCACT4 mismatch in regime '{name}' (I={float(ionic_jax):.2f})",
            )


# ---------------------------------------------------------------------------
# 2. Forward mode Fortran parity tests
# ---------------------------------------------------------------------------
class TestForwardParity:
    def test_forward_parity_vs_fortran_tight_analytic(self, fortran_iso_bin: Path) -> None:
        """Forward metastable parity vs untouched CMAQ Fortran (`IACALC=0, NSWEEP=30`)."""
        regimes = _benchmark_regimes()
        names = list(regimes.keys())
        cases = [(regimes[n][0], regimes[n][1], regimes[n][2], 0.0) for n in names]
        ftn_out = run_fortran_isorropia(
            fortran_iso_bin, cases, iacalc=0, nsweep=30, maxit=200, eps=1.0e-10, epsact=1.0e-6
        )

        # Regimes where CMAQ's sequential solver closely matches simultaneous equilibrium
        # (M8 locks 100% of NO3 when FrNa>=NO3; P13 uses 5-subdivision NDIV=5 bisection)
        tight_regimes = {
            "so4_poor_urban",
            "so4_poor_cold",
            "so4_poor_warm",
            "so4_poor_low_rh",
            "so4_poor_high_rh",
            "so4_rich_noacid",
            "so4_rich_acid",
            "no_crustal_g5",
            "three_spc_d3",
            "two_spc_a2",
        }

        for name, (wi, rh, temp, _), fout in zip(names, cases, ftn_out):
            res: IsorropiaResult = _FWD_JIT(
                jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp)
            )
            assert float(res.residual_norm) < 1.0e-11, f"{name}: res={float(res.residual_norm)}"

            # Insoluble CaSO4(s) matches Fortran identically; all other 18 solids are 0
            np.testing.assert_allclose(
                float(res.aersld[9]), float(fout.aersld[9]), rtol=1.0e-12, atol=1.0e-22
            )
            assert np.all(np.asarray(res.aersld)[:9] == 0.0)
            assert np.all(np.asarray(res.aersld)[10:] == 0.0)

            if name in tight_regimes:
                # Aerosol liquid water W matches to < 2% (often < 0.1%)
                np.testing.assert_allclose(
                    float(res.water),
                    fout.water,
                    rtol=2.0e-2,
                    err_msg=f"Water mismatch in {name}",
                )
                # Gas species holding > 1% of total component match within 5%
                # (simultaneous HSO4- vs CMAQ's post-hoc CALCHS4 causes ~5% NH3 shift at RH=0.98)
                comp_tot = np.array([wi[IDX_NH4], wi[IDX_NO3], wi[IDX_CL]])
                gas_jax = np.asarray(res.gas)
                for g_i, g_name in enumerate(["NH3", "HNO3", "HCl"]):
                    if comp_tot[g_i] > 0.0 and fout.gas[g_i] > 0.01 * comp_tot[g_i]:
                        np.testing.assert_allclose(
                            gas_jax[g_i],
                            fout.gas[g_i],
                            rtol=5.5e-2,
                            err_msg=f"Gas {g_name} mismatch in {name}",
                        )
                # In sulfate-rich regimes (L9, K4), Fortran solves bisulfate simultaneously:
                # K4 (free acid, GNH3 ~ 1e-11) matches to < 0.5%; L9 (no free acid) has
                # ~5% H+ / ~2.5% HSO4- delta because CMAQ CALCL9 computes GNH3 post-hoc
                # via CALCNH3P without subtracting GNH3 from NH4+ in charge balance.
                if name == "so4_rich_acid":
                    np.testing.assert_allclose(
                        float(res.h_plus), float(fout.aerliq[0]), rtol=5.0e-3, err_msg=f"H+ in {name}"
                    )
                    np.testing.assert_allclose(
                        float(res.aerliq[4]), float(fout.aerliq[4]), rtol=5.0e-3, err_msg=f"SO4 in {name}"
                    )
                    np.testing.assert_allclose(
                        float(res.aerliq[5]), float(fout.aerliq[5]), rtol=5.0e-3, err_msg=f"HSO4 in {name}"
                    )
                elif name == "so4_rich_noacid":
                    np.testing.assert_allclose(
                        float(res.h_plus), float(fout.aerliq[0]), rtol=6.0e-2, err_msg=f"H+ in {name}"
                    )
                    np.testing.assert_allclose(
                        float(res.aerliq[4]), float(fout.aerliq[4]), rtol=3.0e-2, err_msg=f"SO4 in {name}"
                    )
                    np.testing.assert_allclose(
                        float(res.aerliq[5]), float(fout.aerliq[5]), rtol=3.0e-2, err_msg=f"HSO4 in {name}"
                    )
            else:
                # For seasalt_m8 and crustal_p13, water and total aerosol mass still align closely
                np.testing.assert_allclose(
                    float(res.water),
                    fout.water,
                    rtol=1.5e-1,
                    err_msg=f"Water order-of-magnitude mismatch in {name}",
                )

    def test_forward_parity_vs_fortran_cmaq_default(self, fortran_iso_bin: Path) -> None:
        """Forward metastable parity vs CMAQ production defaults (`IACALC=1, NSWEEP=4`)."""
        regimes = _benchmark_regimes()
        names = ["so4_poor_urban", "so4_poor_cold", "so4_poor_high_rh", "so4_rich_acid"]
        cases = [(regimes[n][0], regimes[n][1], regimes[n][2], 0.0) for n in names]
        ftn_out = run_fortran_isorropia(
            fortran_iso_bin, cases, iacalc=1, nsweep=4, maxit=100, eps=1.0e-6, epsact=5.0e-2
        )

        for name, (wi, rh, temp, _), fout in zip(names, cases, ftn_out):
            res = _FWD_JIT(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp))
            np.testing.assert_allclose(
                float(res.water),
                fout.water,
                rtol=5.0e-2,
                err_msg=f"CMAQ-default water mismatch in {name}",
            )
            comp_tot = np.array([wi[IDX_NH4], wi[IDX_NO3], wi[IDX_CL]])
            gas_jax = np.asarray(res.gas)
            for g_i, g_name in enumerate(["NH3", "HNO3", "HCl"]):
                if comp_tot[g_i] > 0.0 and fout.gas[g_i] > 0.05 * comp_tot[g_i]:
                    np.testing.assert_allclose(
                        gas_jax[g_i],
                        fout.gas[g_i],
                        rtol=1.0e-1,
                        err_msg=f"CMAQ-default gas {g_name} mismatch in {name}",
                    )


# ---------------------------------------------------------------------------
# 3. Reverse mode Fortran parity, Forward-Reverse round-trip, & cliff tests
# ---------------------------------------------------------------------------
class TestReverseMode:
    def test_reverse_water_and_sulfate_rich_parity_vs_fortran(
        self, fortran_iso_bin: Path
    ) -> None:
        """Reverse ZSR water matches Fortran to ~1e-7 across all non-W13 regimes;
        full H+/SO4/HSO4/gas matches Fortran in sulfate-rich regimes where CMAQ
        populates `W = WAER` so `CALCACT4` runs properly.

        Note on CMAQ Fortran's sulfate-poor reverse `CALCACT` quirk:
        In CMAQ `isocom.f` (`INIT4` + `CALCACT`), `W(1..8)` stays `0.0` in
        sulfate-poor reverse branches (`CALCV7`, `CALCU8`, `CALCW13`), causing
        `CALCACT` to dispatch to 2-species `CALCACT1` and leave `GAMA(5,10,11)`
        at their dummy initial value `0.1`. Our unified solver computes true
        multicomponent Bromley activity coefficients in all regimes.
        """
        regimes = _benchmark_regimes()
        water_names = [
            "so4_poor_urban",
            "so4_poor_cold",
            "so4_poor_warm",
            "so4_poor_low_rh",
            "so4_poor_high_rh",
            "so4_rich_noacid",
            "so4_rich_acid",
            "seasalt_m8",
            "no_crustal_g5",
            "three_spc_d3",
            "two_spc_a2",
        ]
        cases = [(regimes[n][0], regimes[n][1], regimes[n][2], 1.0) for n in water_names]
        ftn_out = run_fortran_isorropia(
            fortran_iso_bin, cases, iacalc=0, nsweep=30, maxit=200, eps=1.0e-10, epsact=1.0e-6
        )

        for name, (waer, rh, temp, _), fout in zip(water_names, cases, ftn_out):
            res = _REV_JIT(jnp.asarray(waer), jnp.asarray(rh), jnp.asarray(temp))
            assert float(res.residual_norm) < 1.0e-11, f"REV {name}: res={float(res.residual_norm)}"
            # Exact ZSR water parity against CMAQ Fortran (all 11 regimes match to ~1e-7!)
            np.testing.assert_allclose(
                float(res.water),
                fout.water,
                rtol=1.0e-6,
                err_msg=f"Reverse ZSR water mismatch in {name}",
            )

        # In pure sulfate-rich reverse regimes (NO3=Cl=0 so CMAQ does not perform its
        # non-equilibrated post-hoc `MOLAL(1) += WAER(4)+WAER(5)` hack after CALCL9/CALCK4),
        # CMAQ copies `W = WAER`, runs full `CALCACT4`, and matches JAX directly on
        # H+, SO4^2-, HSO4-, and NH3(g)!
        pure_sr_cases = [
            (
                "sr_noacid_pure",
                np.array([2.0e-8, 2.5e-7, 3.2e-7, 0.0, 0.0, 1.0e-8, 5.0e-9, 5.0e-9]),
                0.70,
                298.15,
            ),
            (
                "sr_acid_pure",
                np.array([1.0e-8, 4.0e-7, 1.8e-7, 0.0, 0.0, 5.0e-9, 5.0e-9, 5.0e-9]),
                0.60,
                298.15,
            ),
        ]
        sr_ftn = run_fortran_isorropia(
            fortran_iso_bin,
            [(w, r, t, 1.0) for _, w, r, t in pure_sr_cases],
            iacalc=0,
            nsweep=30,
            maxit=200,
            eps=1.0e-10,
            epsact=1.0e-6,
        )
        for (name, waer, rh, temp), fout in zip(pure_sr_cases, sr_ftn):
            res = _REV_JIT(jnp.asarray(waer), jnp.asarray(rh), jnp.asarray(temp))
            assert float(res.residual_norm) < 1.0e-11
            np.testing.assert_allclose(float(res.water), fout.water, rtol=1.0e-6)
            np.testing.assert_allclose(
                float(res.h_plus), float(fout.aerliq[0]), rtol=1.5e-2, err_msg=f"H+ in {name}"
            )
            np.testing.assert_allclose(
                float(res.aerliq[4]), float(fout.aerliq[4]), rtol=1.5e-2, err_msg=f"SO4 in {name}"
            )
            np.testing.assert_allclose(
                float(res.aerliq[5]), float(fout.aerliq[5]), rtol=1.5e-2, err_msg=f"HSO4 in {name}"
            )
            np.testing.assert_allclose(
                float(res.gas[0]), float(fout.gas[0]), rtol=2.0e-2, err_msg=f"NH3(g) in {name}"
            )

    def test_forward_to_reverse_roundtrip_consistency(self) -> None:
        """Feeding Forward equilibrium aerosol into Reverse (`cmaq_iso_compat=False`)
        recovers exact Forward gas partial pressures, `H+`, `water`, `gama`, and
        `aerliq` to `< 1e-10`!"""
        regimes = _benchmark_regimes()
        # Regimes whose equilibrium aerosol phase remains in the same ZSR pairing
        # branch as total `wi` (so `W_rev(waer) == W_fwd(aerliq, w_regime=wi)`).
        roundtrip_names = [
            "so4_poor_urban",
            "so4_poor_cold",
            "so4_poor_high_rh",
            "so4_rich_noacid",
            "so4_rich_acid",
            "seasalt_m8",
            "no_crustal_g5",
            "three_spc_d3",
            "two_spc_a2",
        ]
        n_exact_roundtrip = 0
        for name in roundtrip_names:
            wi, rh, temp = regimes[name]
            fwd = _FWD_EXACT_JIT(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp))
            # Reconstruct aerosol-phase component totals from Forward equilibrium
            al = fwd.aerliq
            waer = jnp.array(
                [
                    al[1],                   # Na
                    al[4] + al[5] + fwd.aersld[9],  # SO4_tot (incl. CaSO4)
                    al[2],                   # NH4
                    al[6],                   # NO3
                    al[3],                   # Cl
                    al[12] + fwd.aersld[9],  # Ca_tot (incl. CaSO4)
                    al[13],                  # K
                    al[14],                  # Mg
                ]
            )
            rev = _REV_EXACT_JIT(waer, jnp.asarray(rh), jnp.asarray(temp))

            # If ZSR water matches (same regime, atol=0.0!), every thermodynamic output matches to 1e-9
            if np.isclose(float(fwd.water), float(rev.water), rtol=1.0e-11, atol=0.0):
                n_exact_roundtrip += 1
                np.testing.assert_allclose(
                    np.asarray(rev.water),
                    np.asarray(fwd.water),
                    rtol=1.0e-11,
                    err_msg=f"Round-trip water mismatch in {name}",
                )
                np.testing.assert_allclose(
                    np.asarray(rev.h_plus),
                    np.asarray(fwd.h_plus),
                    rtol=1.0e-9,
                    err_msg=f"Round-trip H+ mismatch in {name}",
                )
                np.testing.assert_allclose(
                    np.asarray(rev.aerliq),
                    np.asarray(fwd.aerliq),
                    rtol=1.0e-9,
                    atol=1.0e-24,
                    err_msg=f"Round-trip aerliq mismatch in {name}",
                )
                np.testing.assert_allclose(
                    np.asarray(rev.gama),
                    np.asarray(fwd.gama),
                    rtol=1.0e-9,
                    err_msg=f"Round-trip gama mismatch in {name}",
                )
                # Active volatile gases match Forward equilibrium gas to 1e-9
                for g_i, c_i in [(0, IDX_NH4), (1, IDX_NO3), (2, IDX_CL)]:
                    if wi[c_i] > 0.0 and float(fwd.gas[g_i]) > 1.0e-30:
                        np.testing.assert_allclose(
                            float(rev.gas[g_i]),
                            float(fwd.gas[g_i]),
                            rtol=1.0e-9,
                            err_msg=f"Round-trip gas[{g_i}] mismatch in {name}",
                        )
        assert n_exact_roundtrip >= 7, f"Expected >= 7 exact round-trip regimes, got {n_exact_roundtrip}"

    def test_reverse_electroneutrality_cliff_smoothness(self) -> None:
        """Reverse mode crosses `Delta Q = 0` smoothly with monotone pH and finite `jax.grad`."""
        rh = jnp.asarray(0.70)
        temp = jnp.asarray(298.15)
        # Base composition with exact Delta Q = 0:
        # Anions: 2*SO4 (2e-7) + NO3 (1e-7) + Cl (1e-7) = 4e-7
        # Cations: Na (1e-7) + NH4 (3e-7) = 4e-7  => Delta Q = 0
        base = np.array([1.0e-7, 1.0e-7, 3.0e-7, 1.0e-7, 1.0e-7, 0.0, 0.0, 0.0])
        deltas = np.array([-5.0e-8, -1.0e-9, -1.0e-12, 0.0, 1.0e-12, 1.0e-9, 5.0e-8])

        def _cliff_loss(w, r, t):
            out = isorropia_reverse(w, r, t)
            return out.ph + jnp.log(out.water) + jnp.sum(jnp.log(out.gas + 1.0e-300))

        grad_fn = jax.jit(jax.grad(_cliff_loss, argnums=(0, 1, 2)))

        phs = []
        ln_kw = float(calc_equilibrium_log_constants(temp)[7])
        for dq in deltas:
            w = base.copy()
            # Perturb Cl- (if dq > 0) or Na+ (if dq < 0) so all components stay positive
            if dq >= 0.0:
                w[IDX_CL] += dq
            else:
                w[IDX_NA] += -dq
            w_j = jnp.asarray(w)
            out = _REV_JIT(w_j, rh, temp)
            assert float(out.residual_norm) < 1.0e-11
            phs.append(float(out.ph))

            # Exact water autoprotolysis closure: [H+]*[OH-] == Kw * RH * W^2
            h_oh = float(out.aerliq[0]) * float(out.aerliq[11])
            kw_eff = float(np.exp(ln_kw)) * float(rh) * float(out.water) ** 2
            np.testing.assert_allclose(h_oh, kw_eff, rtol=1.0e-10)

            gw, gr, gt = grad_fn(w_j, rh, temp)
            assert bool(jnp.all(jnp.isfinite(gw)) and jnp.isfinite(gr) and jnp.isfinite(gt))

        # pH strictly decreases as Delta Q moves from alkaline (<0) to acidic (>0)
        assert np.all(np.diff(phs) < 0.0), f"Non-monotone pH across cliff: {phs}"

    def test_reverse_include_undissociated_aq_option(self) -> None:
        """Verify `include_undissociated_aq=False` (default) vs `True` closure."""
        waer = jnp.array([2.0e-8, 2.0e-7, 3.0e-7, 1.0e-7, 5.0e-8, 5.0e-9, 5.0e-9, 5.0e-9])
        rh = jnp.asarray(0.70)
        temp = jnp.asarray(298.15)

        out_default = _REV_JIT(waer, rh, temp)
        out_aq = _REV_AQ_JIT(waer, rh, temp)

        assert float(out_default.residual_norm) < 1.0e-11
        assert float(out_aq.residual_norm) < 1.0e-11
        # Default omits undissociated aqueous gases
        assert np.all(np.asarray(out_default.aerliq[8:11]) == 0.0)
        # Optional mode populates positive NH3(aq), HCl(aq), HNO3(aq) with exact mass conservation
        assert np.all(np.asarray(out_aq.aerliq[8:11]) > 0.0)
        np.testing.assert_allclose(
            float(out_aq.aerliq[2] + out_aq.aerliq[8]), float(waer[IDX_NH4]), rtol=1.0e-13
        )
        np.testing.assert_allclose(
            float(out_aq.aerliq[3] + out_aq.aerliq[9]), float(waer[IDX_CL]), rtol=1.0e-13
        )
        np.testing.assert_allclose(
            float(out_aq.aerliq[6] + out_aq.aerliq[10]), float(waer[IDX_NO3]), rtol=1.0e-13
        )

    def test_cancellation_free_neutral_salts_dry_acid_and_ca_free_water(self) -> None:
        """Per-species splitting avoids catastrophic cancellation on dry HNO3 (`aq=True`)
        and neutral salts at 210 K; residual `Ca^2+` prevents ZSR water collapse."""
        # 1. Dry undissociated HNO3 in Reverse(aq=True): previously 2.14e-4, now < 1e-12
        dry_hno3 = jnp.array([0.0, 0.0, 0.0, 1.0e-6, 0.0, 0.0, 0.0, 0.0])
        r_dry = _REV_AQ_JIT(dry_hno3, jnp.asarray(0.50), jnp.asarray(298.15))
        assert float(r_dry.residual_norm) < 1.0e-12

        # 2. Neutral-salt boundaries in Forward mode (NaCl+1e-18, (NH4)2SO4, NH4NO3, NH4Cl at 210 K)
        neutral_cases = [
            ("NaCl+1e-18", jnp.array([1e-6, 0.0, 0.0, 0.0, 1e-6 + 1e-18, 0.0, 0.0, 0.0]), 298.15),
            ("(NH4)2SO4_210K", jnp.array([0.0, 1e-6, 2e-6, 0.0, 0.0, 0.0, 0.0, 0.0]), 210.0),
            ("NH4NO3_210K", jnp.array([0.0, 0.0, 1e-6, 1e-6, 0.0, 0.0, 0.0, 0.0]), 210.0),
            ("NH4Cl_210K", jnp.array([0.0, 0.0, 1e-6, 0.0, 1e-6, 0.0, 0.0, 0.0]), 210.0),
        ]
        for cname, w, t in neutral_cases:
            rc = _FWD_JIT(w, jnp.asarray(0.70), jnp.asarray(t))
            assert float(rc.residual_norm) < 1.0e-13, f"{cname}: res={float(rc.residual_norm)}"

        # 3. Ca > SO4 with CRRAT <= 2 pairs residual Ca^2+ with NO3-/Cl- (no W -> W_MIN collapse)
        ca_rich_low_crrat = jnp.array([0.0, 1.0e-7, 0.0, 1.0e-7, 0.0, 1.5e-7, 0.0, 0.0])
        r_ca = _REV_AQ_JIT(ca_rich_low_crrat, jnp.asarray(0.70), jnp.asarray(298.15))
        assert float(r_ca.water) > 1.0e-10
        assert float(r_ca.residual_norm) < 1.0e-12


# ---------------------------------------------------------------------------
# 4. Implicit Function Theorem (`jax.grad`) vs centered finite differences
# ---------------------------------------------------------------------------
def _centered_fd_grad(
    loss_fn,
    w: np.ndarray,
    rh: float,
    temp: float,
    rel_eps: float = 1.0e-6,
) -> tuple[np.ndarray, float, float]:
    """Compute centered finite-difference gradient of `loss_fn(w, rh, temp)`."""
    gw = np.zeros(8, dtype=np.float64)
    for k in range(8):
        h = max(abs(w[k]) * rel_eps, 1.0e-13)
        wp = w.copy()
        wm = w.copy()
        wp[k] += h
        wm[k] -= h
        gw[k] = (
            float(loss_fn(jnp.asarray(wp), jnp.asarray(rh), jnp.asarray(temp)))
            - float(loss_fn(jnp.asarray(wm), jnp.asarray(rh), jnp.asarray(temp)))
        ) / (2.0 * h)

    h_rh = max(abs(rh) * rel_eps, 1.0e-7)
    gr = (
        float(loss_fn(jnp.asarray(w), jnp.asarray(rh + h_rh), jnp.asarray(temp)))
        - float(loss_fn(jnp.asarray(w), jnp.asarray(rh - h_rh), jnp.asarray(temp)))
    ) / (2.0 * h_rh)

    h_t = max(abs(temp) * rel_eps, 1.0e-5)
    gt = (
        float(loss_fn(jnp.asarray(w), jnp.asarray(rh), jnp.asarray(temp + h_t)))
        - float(loss_fn(jnp.asarray(w), jnp.asarray(rh), jnp.asarray(temp - h_t)))
    ) / (2.0 * h_t)
    return gw, gr, gt


class TestDifferentiability:
    def test_forward_ift_grad_vs_finite_differences(self) -> None:
        """IFT `jax.grad` matches centered FD across all 10 inputs in 5 Forward regimes."""

        def loss_fwd(w, rh, t):
            r = isorropia_forward(w, rh, t)
            return (
                1.0e6 * jnp.sum(r.gas)
                + 1.0e6 * (r.aerliq[0] + r.aerliq[4] + r.aerliq[5] + r.aerliq[6])
                + 1.0e6 * r.water
                + 0.1 * r.ph
                + 0.01 * jnp.sum(r.gama)
            )

        loss_jit = jax.jit(loss_fwd)
        grad_jit = jax.jit(jax.grad(loss_fwd, argnums=(0, 1, 2)))

        regimes = _benchmark_regimes()
        for name in [
            "so4_poor_urban",
            "so4_rich_noacid",
            "so4_rich_acid",
            "seasalt_m8",
            "crustal_p13",
        ]:
            wi, rh, temp = regimes[name]
            # Avoid exact ZSR 1% RH knot so FD stencil stays within a single C^inf interval
            rh_off = rh + 0.0037
            gw_ad, gr_ad, gt_ad = grad_jit(
                jnp.asarray(wi), jnp.asarray(rh_off), jnp.asarray(temp)
            )
            gw_fd, gr_fd, gt_fd = _centered_fd_grad(loss_jit, wi, rh_off, temp)

            np.testing.assert_allclose(
                np.asarray(gw_ad),
                gw_fd,
                rtol=2.0e-5,
                atol=1.0e-5,
                err_msg=f"Forward IFT dL/dwi mismatch in {name}",
            )
            np.testing.assert_allclose(
                float(gr_ad),
                gr_fd,
                rtol=2.0e-5,
                atol=1.0e-5,
                err_msg=f"Forward IFT dL/dRH mismatch in {name}",
            )
            np.testing.assert_allclose(
                float(gt_ad),
                gt_fd,
                rtol=2.0e-5,
                atol=1.0e-5,
                err_msg=f"Forward IFT dL/dT mismatch in {name}",
            )

    def test_reverse_ift_grad_vs_finite_differences(self) -> None:
        """IFT `jax.grad` matches centered FD across all 10 inputs in Reverse mode
        (including `aerliq[8:11]` undissociated aqueous gases when `aq=True`)."""

        def _make_loss(include_aq: bool):
            def loss_rev(w, rh, t):
                r = isorropia_reverse(w, rh, t, include_undissociated_aq=include_aq)
                aq_term = (
                    0.05 * jnp.sum(jnp.log(r.aerliq[8:11] + 1.0e-40)) if include_aq else 0.0
                )
                return (
                    0.1 * jnp.sum(jnp.log(r.gas + 1.0e-40))
                    + 1.0e6 * (r.aerliq[4] + r.aerliq[5])
                    + aq_term
                    + 1.0e6 * r.water
                    + 0.2 * r.ph
                    + 0.01 * jnp.sum(r.gama)
                )

            return jax.jit(loss_rev), jax.jit(jax.grad(loss_rev, argnums=(0, 1, 2)))

        loss_no_aq, grad_no_aq = _make_loss(False)
        loss_with_aq, grad_with_aq = _make_loss(True)

        regimes = _benchmark_regimes()
        test_specs = [
            ("so4_poor_urban", False),
            ("so4_rich_noacid", False),
            ("so4_rich_acid", False),
            ("so4_poor_urban", True),
            ("so4_rich_noacid", True),
            ("so4_rich_acid", True),
        ]
        for name, inc_aq in test_specs:
            waer, rh, temp = regimes[name]
            rh_off = rh + 0.0037
            l_fn, g_fn = (loss_with_aq, grad_with_aq) if inc_aq else (loss_no_aq, grad_no_aq)
            gw_ad, gr_ad, gt_ad = g_fn(
                jnp.asarray(waer), jnp.asarray(rh_off), jnp.asarray(temp)
            )
            gw_fd, gr_fd, gt_fd = _centered_fd_grad(l_fn, waer, rh_off, temp)

            np.testing.assert_allclose(
                np.asarray(gw_ad),
                gw_fd,
                rtol=2.0e-5,
                atol=1.0e-5,
                err_msg=f"Reverse IFT dL/dwaer mismatch in {name} (aq={inc_aq})",
            )
            np.testing.assert_allclose(
                float(gr_ad),
                gr_fd,
                rtol=2.0e-5,
                atol=1.0e-5,
                err_msg=f"Reverse IFT dL/dRH mismatch in {name} (aq={inc_aq})",
            )
            np.testing.assert_allclose(
                float(gt_ad),
                gt_fd,
                rtol=2.0e-5,
                atol=1.0e-5,
                err_msg=f"Reverse IFT dL/dT mismatch in {name} (aq={inc_aq})",
            )

    def test_exact_one_sided_ad_at_zero_and_negative_species(self) -> None:
        """Single-entry `_clip_nonneg` and `_safe_min_nonneg` yield exact right-sided AD
        (`AD / right-FD == 1.0`, exact `0.0` ZSR gradient on `(0, 0)` ion pairs) in
        `L9 (Ca=0, Cl=0)`, `L9 (Ca=0, NO3=0)`, and `O7 (Ca=0, Cl=0, frnh4=0)`, and exact
        `0.0` gradient for strictly negative entries."""
        rh_val = jnp.asarray(0.7037)
        t_val = jnp.asarray(298.15)

        grad_zsr_fwd = jax.jit(
            jax.grad(lambda w: calc_zsr_water(w, rh_val, w_regime=w, mode_reverse=False))
        )
        grad_zsr_rev = jax.jit(
            jax.grad(lambda w: calc_zsr_water(w, rh_val, w_regime=None, mode_reverse=True))
        )

        def loss_f(w):
            r = isorropia_forward(w, rh_val, t_val, cmaq_iso_compat=False)
            return 1.0e6 * (jnp.sum(r.gas) + r.water + r.h_plus) + r.ph

        def loss_r0(w):
            r = isorropia_reverse(w, rh_val, t_val, include_undissociated_aq=False)
            return 1.0e6 * (r.water + r.aerliq[4] + r.aerliq[5]) + r.ph

        def loss_r1(w):
            r = isorropia_reverse(w, rh_val, t_val, include_undissociated_aq=True)
            return 1.0e6 * (r.water + r.aerliq[4] + r.aerliq[5]) + r.ph

        # Reuse module-level JITted solvers for right-FD evaluations (avoid duplicate XLA compiles)
        def lf(w):
            r = _FWD_EXACT_JIT(w, rh_val, t_val)
            return 1.0e6 * (jnp.sum(r.gas) + r.water + r.h_plus) + r.ph

        def lr0(w):
            r = _REV_JIT(w, rh_val, t_val)
            return 1.0e6 * (r.water + r.aerliq[4] + r.aerliq[5]) + r.ph

        def lr1(w):
            r = _REV_AQ_JIT(w, rh_val, t_val)
            return 1.0e6 * (r.water + r.aerliq[4] + r.aerliq[5]) + r.ph

        gf = jax.jit(jax.grad(loss_f))
        gr0 = jax.jit(jax.grad(loss_r0))
        gr1 = jax.jit(jax.grad(loss_r1))

        # Test genuine min(0, 0) and chained max(0 - 0, 0) pairing regimes directly:
        # - L9 (Ca=0, Cl=0) & L9 (Ca=0, NO3=0): _pair_ca_residual min(0, 0)
        # - L9 continental (Na=K=Ca=Mg=0, R_SO4=1.3): na2so4_b / k2so4_b max(0, 0)
        # - O7 (Ca=0, Cl=0, frnh4=0): NH4Cl min(0, 0)
        # - M8 strict-interior (Cl=0): frcl_m max(0, 0)
        # - P13 crustal (Na=Cl=0 Ca-rich; Ca=NO3=0 Mg-rich; K-rich 3-chained max(0, 0))
        zero_cases = [
            (
                "L9(Ca=0,Cl=0)",
                np.array([0.0, 2.0e-7, 1.0e-7, 1.0e-7, 0.0, 0.0, 0.0, 0.0]),
                [(IDX_CL, True), (IDX_CA, False)],
            ),
            (
                "L9(Ca=0,NO3=0)",
                np.array([0.0, 2.0e-7, 1.0e-7, 0.0, 1.0e-7, 0.0, 0.0, 0.0]),
                [(IDX_NO3, True), (IDX_CA, False)],
            ),
            (
                "L9(cont,Na=K=0)",
                np.array([0.0, 2.0e-7, 2.6e-7, 0.5e-7, 0.5e-7, 0.0, 0.0, 0.0]),
                [(IDX_NA, False), (IDX_K, False)],
            ),
            (
                "O7(Ca=0,Cl=0)",
                np.array([1.0e-7, 1.0e-7, 1.5e-7, 1.0e-7, 0.0, 0.0, 0.0, 0.0]),
                [(IDX_CL, True), (IDX_CA, False)],
            ),
            (
                "M8(strict,Cl=0)",
                np.array([2.5e-7, 1.0e-7, 1.5e-7, 1.2e-7, 0.0, 0.0, 0.0, 0.0]),
                [(IDX_CL, False)],
            ),
            (
                "P13(Na=Cl=0,CaRich)",
                np.array([0.0, 1.0e-7, 0.5e-7, 0.5e-7, 0.0, 2.5e-7, 0.0, 0.0]),
                [(IDX_NA, True), (IDX_CL, False)],
            ),
            (
                "P13(Ca=NO3=0,MgRich)",
                np.array([0.5e-7, 1.0e-7, 0.5e-7, 0.0, 0.5e-7, 0.0, 0.0, 2.5e-7]),
                [(IDX_CA, False), (IDX_NO3, False)],
            ),
            (
                "P13(KRich,3-chain)",
                np.array([0.0, 1.0e-7, 0.5e-7, 0.0, 0.0, 0.0, 3.0e-7, 0.0]),
                [(IDX_NO3, False), (IDX_CL, False)],
            ),
        ]
        eps = 1.0e-13
        for cname, w_zero, spc_checks in zero_cases:
            gz_f = np.asarray(grad_zsr_fwd(jnp.asarray(w_zero)))
            gz_r = np.asarray(grad_zsr_rev(jnp.asarray(w_zero)))
            for idx, expect_zsr_zero in spc_checks:
                if expect_zsr_zero:
                    assert gz_f[idx] == 0.0, f"ZSR FWD {cname} idx={idx} leak: {gz_f[idx]}"
                    assert gz_r[idx] == 0.0, f"ZSR REV {cname} idx={idx} leak: {gz_r[idx]}"
                else:
                    wp = w_zero.copy()
                    wp[idx] = eps
                    fd_zf = (
                        float(calc_zsr_water(jnp.asarray(wp), rh_val, w_regime=jnp.asarray(wp), mode_reverse=False))
                        - float(calc_zsr_water(jnp.asarray(w_zero), rh_val, w_regime=jnp.asarray(w_zero), mode_reverse=False))
                    ) / eps
                    fd_zr = (
                        float(calc_zsr_water(jnp.asarray(wp), rh_val, w_regime=None, mode_reverse=True))
                        - float(calc_zsr_water(jnp.asarray(w_zero), rh_val, w_regime=None, mode_reverse=True))
                    ) / eps
                    np.testing.assert_allclose(gz_f[idx], fd_zf, rtol=1.0e-4, atol=1.0e-10, err_msg=f"ZSR FWD {cname} idx={idx}")
                    np.testing.assert_allclose(gz_r[idx], fd_zr, rtol=1.0e-4, atol=1.0e-10, err_msg=f"ZSR REV {cname} idx={idx}")

            for mlabel, l_fn, g_fn in [("FWD", lf, gf), ("REV0", lr0, gr0), ("REV1", lr1, gr1)]:
                g_ad = np.asarray(g_fn(jnp.asarray(w_zero)))
                for idx, _ in spc_checks:
                    wp = w_zero.copy()
                    wp[idx] = eps
                    fd_right = (
                        float(l_fn(jnp.asarray(wp))) - float(l_fn(jnp.asarray(w_zero)))
                    ) / eps
                    np.testing.assert_allclose(
                        g_ad[idx],
                        fd_right,
                        rtol=1.0e-4,
                        err_msg=f"{mlabel} {cname} right-sided AD mismatch at idx={idx}",
                    )

        # Strictly negative entries must have exact 0.0 gradient across all 3 modes
        w_neg = np.array([0.0, 2.0e-7, 1.0e-7, 1.0e-7, -1.0e-9, -2.0e-9, 0.0, 0.0])
        for mlabel, g_fn in [("FWD", gf), ("REV0", gr0), ("REV1", gr1)]:
            g_neg = np.asarray(g_fn(jnp.asarray(w_neg)))
            assert g_neg[IDX_CL] == 0.0 and g_neg[IDX_CA] == 0.0, f"{mlabel} negative grad leak"

    def test_hard_sweep_roots_and_ift_gradients(self) -> None:
        """Previously-trapped high-I cliff / saddle / evaporation / Hopf cells from
        the random sweeps converge to `< 1e-10` with accurate IFT `dpH/dRH` & `dpH/dT`
        vs centered finite differences."""

        def _gen_cell(seed: int, pzero: float, rh_lo: float, rh_hi: float, t_lo: float, t_hi: float, idx: int):
            rng = np.random.default_rng(seed)
            wi = 10.0 ** rng.uniform(-13.0, -4.0, (4096, 8))
            wi = np.where(rng.uniform(0.0, 1.0, (4096, 8)) > pzero, wi, 0.0)
            rh = rng.uniform(rh_lo, rh_hi, (4096,))
            temp = rng.uniform(t_lo, t_hi, (4096,))
            return wi[idx], rh[idx], temp[idx]

        grad_ph_fwd = jax.jit(
            jax.grad(lambda w, r, t: isorropia_forward(w, r, t).ph, argnums=(1, 2))
        )
        grad_ph_rev1 = jax.jit(
            jax.grad(
                lambda w, r, t: isorropia_reverse(w, r, t, include_undissociated_aq=True).ph,
                argnums=(1, 2),
            )
        )

        # Forward regression cells across steep high-I cliffs, saddles, evaporation & Hopf dips
        fwd_hard = [
            ("seed42#706", *_gen_cell(42, 0.30, 0.01, 1.0, 200.0, 340.0, 706)),
            ("seed42#2038", *_gen_cell(42, 0.30, 0.01, 1.0, 200.0, 340.0, 2038)),
            ("seed42#583", *_gen_cell(42, 0.30, 0.01, 1.0, 200.0, 340.0, 583)),
            ("seed42#2450", *_gen_cell(42, 0.30, 0.01, 1.0, 200.0, 340.0, 2450)),
            ("atmo31415#588", *_gen_cell(31415, 0.30, 0.05, 0.99, 220.0, 320.0, 588)),
            ("seed2026#3510", *_gen_cell(2026, 0.50, 0.01, 1.0, 200.0, 340.0, 3510)),
            ("seed777#1186", *_gen_cell(777, 0.30, 0.01, 1.0, 200.0, 340.0, 1186)),
            ("atmo9004#411", *_gen_cell(9004, 0.30, 0.05, 0.99, 220.0, 320.0, 411)),
        ]
        hr, ht = 1.0e-7, 1.0e-5
        for label, w, r, t in fwd_hard:
            wj, rj, tj = jnp.asarray(w), jnp.asarray(r), jnp.asarray(t)
            res = _FWD_JIT(wj, rj, tj)
            assert float(res.residual_norm) < 1.0e-10, f"FWD {label}: res={float(res.residual_norm)}"
            gr_ad, gt_ad = [float(v) for v in grad_ph_fwd(wj, rj, tj)]
            gr_fd = (float(_FWD_JIT(wj, rj + hr, tj).ph) - float(_FWD_JIT(wj, rj - hr, tj).ph)) / (2.0 * hr)
            gt_fd = (float(_FWD_JIT(wj, rj, tj + ht).ph) - float(_FWD_JIT(wj, rj, tj - ht).ph)) / (2.0 * ht)
            np.testing.assert_allclose(gr_ad, gr_fd, rtol=1.0e-5, atol=1.0e-8, err_msg=f"FWD {label} dpH/dRH")
            np.testing.assert_allclose(gt_ad, gt_fd, rtol=1.0e-5, atol=1.0e-8, err_msg=f"FWD {label} dpH/dT")

        # Reverse (aq=True) regression cells
        rev1_hard = [
            ("seed42#3579", *_gen_cell(42, 0.30, 0.01, 1.0, 200.0, 340.0, 3579)),
            ("seed9001#2551", *_gen_cell(9001, 0.30, 0.01, 1.0, 200.0, 340.0, 2551)),
        ]
        for label, w, r, t in rev1_hard:
            wj, rj, tj = jnp.asarray(w), jnp.asarray(r), jnp.asarray(t)
            res_r = _REV_AQ_JIT(wj, rj, tj)
            assert float(res_r.residual_norm) < 1.0e-10, f"REV1 {label}: res={float(res_r.residual_norm)}"
            gr_ad, gt_ad = [float(v) for v in grad_ph_rev1(wj, rj, tj)]
            gr_fd = (float(_REV_AQ_JIT(wj, rj + hr, tj).ph) - float(_REV_AQ_JIT(wj, rj - hr, tj).ph)) / (2.0 * hr)
            gt_fd = (float(_REV_AQ_JIT(wj, rj, tj + ht).ph) - float(_REV_AQ_JIT(wj, rj, tj - ht).ph)) / (2.0 * ht)
            np.testing.assert_allclose(gr_ad, gr_fd, rtol=1.0e-5, atol=1.0e-8, err_msg=f"REV1 {label} dpH/dRH")
            np.testing.assert_allclose(gt_ad, gt_fd, rtol=1.0e-5, atol=1.0e-8, err_msg=f"REV1 {label} dpH/dT")

    def test_edge_cases_finite_values_and_zero_nan_grads(self) -> None:
        """Zero-NaN double-where guards hold at extreme/degenerate edge cases
        (including RH=0/1, T=150/400 K, negative wi, and Reverse `aq=True`)."""

        def loss_f(w, rh, t):
            r = isorropia_forward(w, rh, t)
            return jnp.sum(r.gas) + jnp.sum(r.aerliq) + r.water + r.ph + jnp.sum(r.gama)

        def _make_loss_r(inc_aq: bool):
            def loss_r(w, rh, t):
                r = isorropia_reverse(w, rh, t, include_undissociated_aq=inc_aq)
                return (
                    jnp.sum(jnp.log(jnp.maximum(r.gas, 1.0e-300) + 1.0e-20))
                    + jnp.sum(r.aerliq)
                    + r.water
                    + r.ph
                    + jnp.sum(r.gama)
                )

            return jax.jit(jax.grad(loss_r, argnums=(0, 1, 2)))

        gf = jax.jit(jax.grad(loss_f, argnums=(0, 1, 2)))
        gr0 = _make_loss_r(False)
        gr1 = _make_loss_r(True)

        edge_cases = [
            ("all_zero", np.zeros(8), 0.50, 298.15),
            ("negative_wi", np.array([-1e-8, 2e-7, -5e-9, 1e-7, 5e-8, 0.0, 0.0, 0.0]), 0.60, 298.15),
            ("zero_so4", np.array([1e-7, 0.0, 2e-7, 1e-7, 1e-7, 0.0, 0.0, 0.0]), 0.60, 298.15),
            ("zero_nh4_no3_cl", np.array([1e-7, 2e-7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.50, 298.15),
            ("rh_0.0", np.array([5e-8, 2e-7, 3e-7, 1e-7, 5e-8, 1e-8, 1e-8, 1e-8]), 0.0, 298.15),
            ("low_rh_0.02", np.array([5e-8, 2e-7, 3e-7, 1e-7, 5e-8, 1e-8, 1e-8, 1e-8]), 0.02, 270.0),
            ("hi_rh_0.995", np.array([5e-8, 2e-7, 3e-7, 1e-7, 5e-8, 1e-8, 1e-8, 1e-8]), 0.995, 298.15),
            ("rh_1.0", np.array([5e-8, 2e-7, 3e-7, 1e-7, 5e-8, 1e-8, 1e-8, 1e-8]), 1.0, 298.15),
            ("temp_150K", np.array([5e-8, 2e-7, 3e-7, 1e-7, 5e-8, 1e-8, 1e-8, 1e-8]), 0.50, 150.0),
            ("temp_400K", np.array([5e-8, 2e-7, 3e-7, 1e-7, 5e-8, 1e-8, 1e-8, 1e-8]), 0.50, 400.0),
            ("exact_dQ_0", np.array([1e-7, 2e-7, 4e-7, 1e-7, 1e-7, 5e-8, 0.0, 0.0]), 0.70, 298.15),
            ("alkaline_cat", np.array([5e-7, 1e-7, 3e-7, 5e-8, 5e-8, 2e-7, 1e-7, 1e-7]), 0.70, 298.15),
            ("ionic_cap_100", np.array([0.0, 5e-6, 1e-8, 1e-8, 1e-8, 0.0, 0.0, 0.0]), 0.05, 250.0),
        ]

        for name, w, rh, temp in edge_cases:
            wj, rj, tj = jnp.asarray(w), jnp.asarray(rh), jnp.asarray(temp)
            rf = _FWD_JIT(wj, rj, tj)
            rr0 = _REV_JIT(wj, rj, tj)
            rr1 = _REV_AQ_JIT(wj, rj, tj)
            for label, out in [("FWD", rf), ("REV(aq=F)", rr0), ("REV(aq=T)", rr1)]:
                for leaf in jax.tree_util.tree_leaves(out):
                    assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite {label} output in {name}"

            for label, g_fn in [("FWD", gf), ("REV(aq=F)", gr0), ("REV(aq=T)", gr1)]:
                gw, gr, gt = g_fn(wj, rj, tj)
                assert bool(jnp.all(jnp.isfinite(gw)) and jnp.isfinite(gr) and jnp.isfinite(gt)), (
                    f"Non-finite {label} grad in {name}"
                )


# ---------------------------------------------------------------------------
# 5. Physics invariants & 3D GPU vectorization
# ---------------------------------------------------------------------------
class TestPhysicsInvariantsAnd3D:
    def test_mass_conservation_electroneutrality_and_k_closure(self) -> None:
        """Exact element conservation, electroneutrality, and all 5 K-product closures
        under exact simultaneous equilibrium (`cmaq_iso_compat=False`)."""
        regimes = _benchmark_regimes()
        for name, (wi, rh, temp) in regimes.items():
            wj, rj, tj = jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp)
            res = _FWD_EXACT_JIT(wj, rj, tj)
            al = np.asarray(res.aerliq)
            gas = np.asarray(res.gas)
            caso4 = float(res.aersld[9])
            water = float(res.water)
            gama = np.asarray(res.gama)

            # 1. Exact element mass conservation (all 8 components)
            reconstructed = np.array(
                [
                    al[1],                 # Na
                    al[4] + al[5] + caso4, # SO4
                    al[2] + gas[0],        # NH4 + NH3(g)
                    al[6] + gas[1],        # NO3 + HNO3(g)
                    al[3] + gas[2],        # Cl + HCl(g)
                    al[12] + caso4,        # Ca + CaSO4
                    al[13],                # K
                    al[14],                # Mg
                ]
            )
            np.testing.assert_allclose(
                reconstructed, wi, rtol=1.0e-13, atol=1.0e-24, err_msg=f"Mass conservation in {name}"
            )

            # 2. Exact electroneutrality
            q_pos = al[0] + al[1] + al[2] + 2.0 * al[12] + al[13] + 2.0 * al[14]
            q_neg = al[3] + 2.0 * al[4] + al[5] + al[6] + al[11]
            q_scale = max(q_pos + q_neg, 1.0e-30)
            assert abs(q_pos - q_neg) / q_scale < 1.0e-12, f"Charge imbalance in {name}"

            # 3. Exact thermodynamic K-product closure for all 5 equilibria
            ln_k1, ln_k21, ln_k22, ln_k3, _, ln_k4, _, ln_kw = [
                float(v) for v in calc_equilibrium_log_constants(tj)
            ]
            rt = R_GAS_ISO * temp
            h, nh4, cl, so4, hso4, no3, oh = al[0], al[2], al[3], al[4], al[5], al[6], al[11]

            # (a) Water autoprotolysis: H+ * OH- == Kw * RH * W^2
            np.testing.assert_allclose(h * oh, np.exp(ln_kw) * rh * water**2, rtol=1.0e-10)
            # (b) Bisulfate: H+ * SO4^2- * g7^3 / (HSO4- * g8^2 * W) == K1
            if so4 > 1.0e-25 and hso4 > 1.0e-25:
                q1 = (h * so4 * (gama[6] ** 3)) / (hso4 * (gama[7] ** 2) * water)
                np.testing.assert_allclose(q1, np.exp(ln_k1), rtol=1.0e-10)
            # (c) NH3(g) + H+ <-> NH4+: [NH4+] / ([NH3(g)] * [H+]) == (K21*K22/Kw) * RT * (g10/g5)^2
            if nh4 > 1.0e-25 and gas[0] > 1.0e-25:
                k_nh3_eff = np.exp(ln_k21 + ln_k22 - ln_kw) * rt * (gama[9] / gama[4]) ** 2
                np.testing.assert_allclose(nh4 / (gas[0] * h), k_nh3_eff, rtol=1.0e-10)
            # (d) HNO3(g) <-> H+ + NO3-: [H+]*[NO3-]*g10^2 / ([HNO3(g)]*W^2) == K4 * RT
            if no3 > 1.0e-25 and gas[1] > 1.0e-25:
                q4 = (h * no3 * gama[9] ** 2) / (gas[1] * water**2)
                np.testing.assert_allclose(q4, np.exp(ln_k4) * rt, rtol=1.0e-10)
            # (e) HCl(g) <-> H+ + Cl-: [H+]*[Cl-]*g11^2 / ([HCl(g)]*W^2) == K3 * RT
            if cl > 1.0e-25 and gas[2] > 1.0e-25:
                q3 = (h * cl * gama[10] ** 2) / (gas[2] * water**2)
                np.testing.assert_allclose(q3, np.exp(ln_k3) * rt, rtol=1.0e-10)

    def test_extensive_scaling_invariance_and_monotonicity(self) -> None:
        """In Reverse mode, scaling aerosol moles by `c` scales extensive aqueous
        quantities `(aerliq, aersld, water, h_plus)` by `c` while keeping intensive
        properties `(gas partial pressures, pH, ionic, gama)` invariant. In Forward
        mode, increasing RH increases water and adding SO4 decreases pH."""
        wi, rh, temp = _benchmark_regimes()["so4_poor_urban"]
        c = 3.7
        r1 = _REV_JIT(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp))
        r2 = _REV_JIT(jnp.asarray(c * wi), jnp.asarray(rh), jnp.asarray(temp))

        np.testing.assert_allclose(np.asarray(r2.aerliq), c * np.asarray(r1.aerliq), rtol=1.0e-11)
        np.testing.assert_allclose(np.asarray(r2.aersld), c * np.asarray(r1.aersld), rtol=1.0e-11)
        np.testing.assert_allclose(float(r2.water), c * float(r1.water), rtol=1.0e-11)
        np.testing.assert_allclose(float(r2.h_plus), c * float(r1.h_plus), rtol=1.0e-11)
        # Equilibrium gas partial pressures & intensive aerosol properties are invariant!
        np.testing.assert_allclose(np.asarray(r2.gas), np.asarray(r1.gas), rtol=1.0e-11)
        np.testing.assert_allclose(float(r2.ph), float(r1.ph), rtol=1.0e-11, atol=1.0e-11)
        np.testing.assert_allclose(float(r2.ionic), float(r1.ionic), rtol=1.0e-11)
        np.testing.assert_allclose(np.asarray(r2.gama), np.asarray(r1.gama), rtol=1.0e-11)

        # In Forward mode, doubling total mass increases condensed aerosol water strictly
        f1 = _FWD_JIT(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp))
        f2 = _FWD_JIT(jnp.asarray(c * wi), jnp.asarray(rh), jnp.asarray(temp))
        assert float(f2.water) > c * float(f1.water) * 0.99

        # Monotonicity: increasing RH increases aerosol liquid water W
        rhs = jnp.array([0.20, 0.40, 0.60, 0.80, 0.95])
        w_vs_rh = _FWD_JIT(jnp.broadcast_to(jnp.asarray(wi), (5, 8)), rhs, jnp.full((5,), temp))
        assert np.all(np.diff(np.asarray(w_vs_rh.water)) > 0.0)

        # Monotonicity: adding H2SO4 across sulfate-poor to sulfate-rich monotonically
        # decreases aerosol pH (both CMAQ Fortran and JAX exhibit a slight non-monotone
        # water-dilution dip at SO4RAT ~ 1.2 where NH4HSO4 ZSR water uptake jumps).
        so4_grid = np.linspace(1.0e-7, 3.8e-7, 5)
        wi_grid = np.tile(wi, (5, 1))
        wi_grid[:, IDX_SO4] = so4_grid
        r_acid = _FWD_JIT(jnp.asarray(wi_grid), jnp.full((5,), rh), jnp.full((5,), temp))
        assert np.all(np.diff(np.asarray(r_acid.ph)) < 0.0)

    def test_3d_vmap_parity_convergence_and_batched_grad(self) -> None:
        """3D `(nz, ny, nx)` `jax.vmap` converges across 256 sparse random cells
        (30% exact zeros) in Forward, Reverse (`aq=False`), and Reverse (`aq=True`),
        matches single-cell calls identically, and supports batched 3D `jax.grad`."""
        nz, ny, nx = 4, 8, 8
        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(999), 4)
        wi_raw = 10.0 ** jax.random.uniform(k1, (nz, ny, nx, 8), minval=-12.0, maxval=-5.0)
        wi_3d = jnp.where(jax.random.uniform(k4, (nz, ny, nx, 8)) > 0.30, wi_raw, 0.0)
        rh_3d = jax.random.uniform(k2, (nz, ny, nx), minval=0.05, maxval=0.99)
        t_3d = jax.random.uniform(k3, (nz, ny, nx), minval=235.0, maxval=325.0)

        res_f = _FWD_JIT(wi_3d, rh_3d, t_3d)
        res_r = _REV_JIT(wi_3d, rh_3d, t_3d)
        res_raq = _REV_AQ_JIT(wi_3d, rh_3d, t_3d)

        assert res_f.gas.shape == (nz, ny, nx, 3)
        assert res_f.aerliq.shape == (nz, ny, nx, 15)
        assert res_f.aersld.shape == (nz, ny, nx, 19)
        assert res_f.water.shape == (nz, ny, nx)
        assert res_f.gama.shape == (nz, ny, nx, 23)
        assert res_r.gas.shape == (nz, ny, nx, 3)
        assert res_raq.gas.shape == (nz, ny, nx, 3)

        # 256 / 256 sparse cells converge to < 1e-10 in Forward, Reverse (aq=F), and Reverse (aq=T)
        assert float(jnp.max(res_f.residual_norm)) < 1.0e-10
        assert float(jnp.max(res_r.residual_norm)) < 1.0e-10
        assert float(jnp.max(res_raq.residual_norm)) < 1.0e-10

        # Exact parity between 3D vmapped outputs and single-cell calls
        for iz, iy, ix in [(0, 0, 0), (2, 5, 3), (3, 7, 7)]:
            sf = _FWD_JIT(wi_3d[iz, iy, ix], rh_3d[iz, iy, ix], t_3d[iz, iy, ix])
            sr = _REV_JIT(wi_3d[iz, iy, ix], rh_3d[iz, iy, ix], t_3d[iz, iy, ix])
            sraq = _REV_AQ_JIT(wi_3d[iz, iy, ix], rh_3d[iz, iy, ix], t_3d[iz, iy, ix])
            np.testing.assert_allclose(
                np.asarray(res_f.gas[iz, iy, ix]), np.asarray(sf.gas), rtol=1.0e-13, atol=1.0e-30
            )
            np.testing.assert_allclose(
                float(res_f.water[iz, iy, ix]), float(sf.water), rtol=1.0e-13
            )
            np.testing.assert_allclose(
                np.asarray(res_r.gas[iz, iy, ix]), np.asarray(sr.gas), rtol=1.0e-13, atol=1.0e-30
            )
            np.testing.assert_allclose(
                float(res_r.water[iz, iy, ix]), float(sr.water), rtol=1.0e-13
            )
            np.testing.assert_allclose(
                np.asarray(res_raq.gas[iz, iy, ix]),
                np.asarray(sraq.gas),
                rtol=1.0e-13,
                atol=1.0e-30,
            )

        # Batched 3D jax.grad produces 100% finite gradients across all 3 modes
        def _loss_3d(w, r, t):
            rf = isorropia_forward(w, r, t)
            rr = isorropia_reverse(w, r, t)
            rraq = isorropia_reverse(w, r, t, include_undissociated_aq=True)
            return (
                jnp.sum(rf.water + rf.ph)
                + jnp.sum(rr.water + rr.ph)
                + jnp.sum(rraq.water + rraq.ph)
            )

        gw, gr, gt = jax.jit(jax.grad(_loss_3d, argnums=(0, 1, 2)))(wi_3d, rh_3d, t_3d)
        assert gw.shape == wi_3d.shape and bool(jnp.all(jnp.isfinite(gw)))
        assert gr.shape == rh_3d.shape and bool(jnp.all(jnp.isfinite(gr)))
        assert gt.shape == t_3d.shape and bool(jnp.all(jnp.isfinite(gt)))


# ---------------------------------------------------------------------------
# 6. Unified CMAQ v6.0 ISORROPIA compatibility flag (cmaq_iso_compat=True default)
# ---------------------------------------------------------------------------
def test_cmaq_iso_compat_fortran_parity_and_non_m8_invariance(fortran_iso_bin: Path) -> None:
    """Verify ``cmaq_iso_compat=True`` matches Fortran ``CALCM8`` and leaves non-M8 forward bit-identical."""
    # Diverse synthetic M8 marine states at exact 1% RH knots (covering chi5=0, chi5>0, chi7=0, chi7>0, crustals)
    m8_cases = [
        # Marine sea-salt + HNO3 with chi5=0 (FRNA > W_NO3) and chi7>0, chi6>0
        (np.array([1.185e-8, 2.0e-9, 1.5e-8, 5.2e-9, 1.2e-8, 2.0e-10, 3.0e-10, 4.0e-10]), 0.71, 298.0, 0.0),
        # Marine cell with chi5>0 (W_NO3 > FRNA) and chi7=0
        (np.array([6.12e-9, 2.4e-9, 4.0e-8, 6.4e-9, 9.5e-9, 5.0e-10, 4.0e-10, 3.0e-10]), 0.70, 297.5, 0.0),
        # Crustal-assisted M8 (Ca+K+Mg <= 2*SO4, free K/Mg dropped in CALCM8)
        (np.array([2.38e-9, 5.82e-9, 2.77e-7, 9.08e-9, 3.89e-9, 4.36e-9, 4.83e-9, 7.79e-10]), 0.72, 299.0, 0.0),
        # High-RH warm marine M8
        (np.array([1.93e-8, 2.6e-9, 8.0e-9, 6.12e-9, 1.55e-8, 3.0e-10, 5.0e-10, 8.0e-10]), 0.81, 301.0, 0.0),
        # Cold marine M8
        (np.array([1.0e-8, 1.8e-9, 1.0e-8, 4.0e-9, 1.0e-8, 1.0e-10, 2.0e-10, 2.0e-10]), 0.78, 278.0, 0.0),
    ]
    f_outs = run_fortran_isorropia(
        fortran_iso_bin, m8_cases, iacalc=0, nsweep=30, maxit=200, eps=1.0e-10, epsact=1.0e-6
    )

    wi_batch = jnp.asarray([c[0] for c in m8_cases], dtype=jnp.float64)
    rh_batch = jnp.asarray([c[1] for c in m8_cases], dtype=jnp.float64)
    t_batch = jnp.asarray([c[2] for c in m8_cases], dtype=jnp.float64)

    res_batch = isorropia_forward(wi_batch, rh_batch, t_batch, cmaq_iso_compat=True)
    for k, (wi, rh, temp, _) in enumerate(m8_cases):
        fo = f_outs[k]
        r_single = isorropia_forward(
            jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp), cmaq_iso_compat=True
        )
        # Single-cell == batched bit-for-bit (within solver tol)
        np.testing.assert_allclose(np.asarray(r_single.aerliq), np.asarray(res_batch.aerliq[k]), rtol=1e-12, atol=1e-18)
        np.testing.assert_allclose(np.asarray(r_single.gas), np.asarray(res_batch.gas[k]), rtol=1e-12, atol=1e-18)

        # Exact Fortran CALCM8 parity across ions, H+ (after CALCHS4), HSO4-, gas, and water
        # (tiny trace NH4+/H+ residual <= 4% at pH~7 is from FUNCM8 L9440 omitting OH- in PSI4)
        np.testing.assert_allclose(float(r_single.aerliq[6]), fo.aerliq[6], rtol=1e-6, atol=1e-16)  # NO3-
        np.testing.assert_allclose(float(r_single.aerliq[3]), fo.aerliq[3], rtol=1e-2, atol=1e-16)  # Cl-
        np.testing.assert_allclose(float(r_single.aerliq[2]), fo.aerliq[2], rtol=4e-2, atol=1e-15)  # NH4+
        np.testing.assert_allclose(float(r_single.aerliq[0]), fo.aerliq[0], rtol=4e-2, atol=1e-15)  # H+
        np.testing.assert_allclose(float(r_single.aerliq[5]), fo.aerliq[5], rtol=4e-2, atol=1e-15)  # HSO4-
        np.testing.assert_allclose(float(r_single.water), fo.water, rtol=1e-3, atol=1e-18)
        np.testing.assert_allclose(np.asarray(r_single.gas), fo.gas, rtol=1e-3, atol=1e-15)

    # Non-M8/O7 regimes (L9 sulfate-rich, K4 free-acid, P13 crustal-rich) must be bit-identical
    # between cmaq_iso_compat=True and False; O7 must be bit-identical under sulfate_poor="exact".
    non_m8_o7 = [
        (np.array([1.0e-9, 5.0e-8, 7.0e-8, 2.0e-8, 2.0e-9, 5.0e-10, 5.0e-10, 5.0e-10]), 0.65, 295.0),  # L9
        (np.array([1.0e-9, 5.0e-8, 2.0e-8, 1.0e-8, 1.0e-9, 2.0e-10, 2.0e-10, 2.0e-10]), 0.60, 290.0),  # K4
        (np.array([2.0e-9, 5.0e-9, 2.0e-8, 2.0e-8, 1.0e-8, 8.0e-9, 4.0e-9, 4.0e-9]), 0.70, 298.0),     # P13
    ]
    for wi, rh, temp in non_m8_o7:
        r_def = isorropia_forward(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp), cmaq_iso_compat=False)
        r_cmaq = isorropia_forward(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp), cmaq_iso_compat=True)
        np.testing.assert_array_equal(np.asarray(r_def.aerliq), np.asarray(r_cmaq.aerliq))
        np.testing.assert_array_equal(np.asarray(r_def.gas), np.asarray(r_cmaq.gas))
        np.testing.assert_array_equal(np.asarray(r_def.water), np.asarray(r_cmaq.water))

    wi_o7 = np.array([1.0e-9, 5.0e-8, 2.0e-7, 3.0e-8, 2.0e-9, 5.0e-10, 5.0e-10, 5.0e-10])
    r_o7_false = isorropia_forward(jnp.asarray(wi_o7), jnp.asarray(0.75), jnp.asarray(298.0), cmaq_iso_compat=False)
    r_o7_exact = isorropia_forward(
        jnp.asarray(wi_o7), jnp.asarray(0.75), jnp.asarray(298.0), cmaq_iso_compat=True, sulfate_poor="exact"
    )
    np.testing.assert_array_equal(np.asarray(r_o7_false.aerliq), np.asarray(r_o7_exact.aerliq))
    np.testing.assert_array_equal(np.asarray(r_o7_false.gas), np.asarray(r_o7_exact.gas))
    np.testing.assert_array_equal(np.asarray(r_o7_false.water), np.asarray(r_o7_exact.water))

    # Real 12SE1 marine M8 cells check if bundle is present locally
    bundle_dir = REPO_ROOT / "data" / "bundle_12se1_48h"
    if (bundle_dir / "init_state.npz").exists() and (bundle_dir / "hourly" / "hour_0000.npz").exists():
        from cmaq_jax.aero import build_aero_mech_map
        from cmaq_jax.box import CB6r5Model
        from cmaq_jax.io_cmaq import HourlyBundleLoader, load_init_state_bundle

        mech = CB6r5Model.from_def().mech
        amap = build_aero_mech_map(mech)
        atab = amap.aero_table
        st_raw = load_init_state_bundle(bundle_dir / "init_state.npz")
        st0 = st_raw[0] if isinstance(st_raw, tuple) else st_raw
        met0 = HourlyBundleLoader(bundle_dir, len(mech.species), prefetch=False).load_hour(0)
        dens = np.asarray(met0.airdens[0])
        ta = np.asarray(met0.temp[0])
        pres_pa = np.asarray(met0.pres[0]) * 101325.0
        es = 611.29 * np.exp(17.67 * (ta - 273.15) / (ta - 29.65))
        rh_grid = np.clip((np.asarray(met0.h2o[0]) * 1e-6) * pres_pa / es, 0.05, 0.99)
        ppm2mol = 1e-6 * dens * 1000.0 / 28.9628
        m0 = np.asarray(st0.aero.mass[0])

        def _fm(name: str) -> np.ndarray:
            idx_s = atab.species_index[name]
            return (m0[:, :, idx_s, 0] + m0[:, :, idx_s, 1]) * 1e-6 / float(atab.mw[idx_s])

        conc0 = np.asarray(st0.conc[0])
        nr0 = np.asarray(st0.nr_conc[0])
        wi_grid = np.stack(
            [
                _fm("ANA"),
                _fm("ASO4"),
                _fm("ANH4") + nr0[:, :, amap.nr_names.index("NH3")] * ppm2mol,
                _fm("ANO3") + conc0[:, :, mech.species.index("HNO3")] * ppm2mol,
                _fm("ACL") + conc0[:, :, mech.species.index("HCL")] * ppm2mol,
                _fm("ACA"),
                _fm("AK"),
                _fm("AMG"),
            ],
            axis=-1,
        )
        na, so4, nh4, _, _, ca, kk, mg = [wi_grid[..., i] for i in range(8)]
        m8_mask = (
            (so4 > 1e-12)
            & ((na + nh4 + ca + kk + mg) >= 2.0 * so4)
            & ((na + ca + kk + mg) >= 2.0 * so4)
            & ((ca + kk + mg) <= 2.0 * so4)
        )
        pts = np.argwhere(m8_mask)
        sel = pts[np.linspace(0, len(pts) - 1, 15, dtype=int)]
        real_cases = [(wi_grid[y, x], float(rh_grid[y, x]), float(ta[y, x]), 0.0) for y, x in sel]
        f_real = run_fortran_isorropia(
            fortran_iso_bin, real_cases, iacalc=0, nsweep=30, maxit=200, eps=1.0e-10, epsact=1.0e-6
        )
        j_real = isorropia_forward(
            jnp.asarray([c[0] for c in real_cases]),
            jnp.asarray([c[1] for c in real_cases]),
            jnp.asarray([c[2] for c in real_cases]),
            cmaq_iso_compat=True,
        )
        # Allow off-knot ZSR RH-rounding (~2%) + trace pH~7 OH- term (~3%) on real cells
        for k, fo in enumerate(f_real):
            np.testing.assert_allclose(float(j_real.aerliq[k, 6]), fo.aerliq[6], rtol=1e-5, atol=1e-16)
            np.testing.assert_allclose(float(j_real.aerliq[k, 3]), fo.aerliq[3], rtol=0.03, atol=1e-13)
            np.testing.assert_allclose(float(j_real.aerliq[k, 2]), fo.aerliq[2], rtol=0.06, atol=1e-13)


def test_cmaq_iso_compat_reverse_calcact1_and_ad() -> None:
    """Verify ``cmaq_iso_compat=True`` applies CMAQ v6.0 sulfate-poor ``CALCACT1``
    (`GAMA[4,9,10]=0.1`), leaves sulfate-rich bit-identical, and matches 1st/2nd-order FD."""
    regimes = _benchmark_regimes()
    for name in ["so4_poor_urban", "seasalt_m8", "no_crustal_g5"]:
        waer, rh, temp = regimes[name]
        r_compat = _REV_JIT(jnp.asarray(waer), jnp.asarray(rh), jnp.asarray(temp))
        r_exact = _REV_EXACT_JIT(jnp.asarray(waer), jnp.asarray(rh), jnp.asarray(temp))
        assert float(r_compat.residual_norm) < 1.0e-11
        # CMAQ v6.0 CALCACT1 leaves GAMA(5,10,11) at dummy 0.1 in sulfate-poor reverse
        np.testing.assert_allclose(np.asarray(r_compat.gama)[[4, 9, 10]], 0.1, rtol=1e-12, atol=1e-12)
        # Exact CALCACT4 mode computes physical activity coefficients != 0.1
        assert not np.allclose(np.asarray(r_exact.gama)[[4, 9, 10]], 0.1, atol=1e-3)
        # Gas equilibrium shifts significantly between CALCACT1 and CALCACT4
        assert not np.allclose(np.asarray(r_compat.gas), np.asarray(r_exact.gas), rtol=1e-2)

    # Sulfate-rich reverse regimes must be bit-identical between cmaq_iso_compat=True and False
    for name in ["so4_rich_noacid", "so4_rich_acid"]:
        waer, rh, temp = regimes[name]
        r_t = _REV_JIT(jnp.asarray(waer), jnp.asarray(rh), jnp.asarray(temp))
        r_f = _REV_EXACT_JIT(jnp.asarray(waer), jnp.asarray(rh), jnp.asarray(temp))
        np.testing.assert_array_equal(np.asarray(r_t.aerliq), np.asarray(r_f.aerliq))
        np.testing.assert_array_equal(np.asarray(r_t.gas), np.asarray(r_f.gas))
        np.testing.assert_array_equal(np.asarray(r_t.gama), np.asarray(r_f.gama))

    # 1st- and 2nd-order AD vs central FD on sulfate-poor reverse with cmaq_iso_compat=True
    waer0, rh0, t0 = regimes["so4_poor_urban"]
    w0 = jnp.asarray(waer0, dtype=jnp.float64)
    r0 = jnp.asarray(rh0 + 0.0037, dtype=jnp.float64)
    t0j = jnp.asarray(t0, dtype=jnp.float64)

    def rev_obj(w, r, t):
        out = isorropia_reverse(w, r, t, cmaq_iso_compat=True)
        return (
            0.1 * jnp.sum(jnp.log(out.gas + 1.0e-40))
            + 1.0e6 * (out.aerliq[4] + out.aerliq[5] + out.water)
            + 0.2 * out.ph
        )

    grad_fn = jax.jit(jax.grad(rev_obj, argnums=(0, 1, 2)))
    gw, gr, gt = grad_fn(w0, r0, t0j)
    gw_fd, gr_fd, gt_fd = _centered_fd_grad(jax.jit(rev_obj), waer0, float(r0), t0)
    np.testing.assert_allclose(np.asarray(gw), gw_fd, rtol=2e-5, atol=1e-5)
    np.testing.assert_allclose(float(gr), gr_fd, rtol=2e-5, atol=1e-5)
    np.testing.assert_allclose(float(gt), gt_fd, rtol=2e-5, atol=1e-5)

    dw = 0.01 * w0
    dr = jnp.asarray(1.0e-3, dtype=jnp.float64)
    dt = jnp.asarray(0.1, dtype=jnp.float64)
    _, (hw, hr_ad, ht_ad) = jax.jvp(grad_fn, (w0, r0, t0j), (dw, dr, dt))
    eps = 1.0e-4
    gp = grad_fn(w0 + eps * dw, r0 + eps * dr, t0j + eps * dt)
    gm = grad_fn(w0 - eps * dw, r0 - eps * dr, t0j - eps * dt)
    np.testing.assert_allclose(np.asarray(hw), (np.asarray(gp[0]) - np.asarray(gm[0])) / (2.0 * eps), rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(float(hr_ad), (float(gp[1]) - float(gm[1])) / (2.0 * eps), rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(float(ht_ad), (float(gp[2]) - float(gm[2])) / (2.0 * eps), rtol=1e-3, atol=1e-5)


def test_cmaq_iso_compat_reverse_fortran_parity(fortran_iso_bin: Path) -> None:
    """Verify ``cmaq_iso_compat=True`` reverse sulfate-poor mode matches Fortran ``eval_isorropia``."""
    acidic_poor = [
        (
            "so4_poor_acidic",
            np.array([2.0e-8, 1.5e-7, 3.0e-7, 1.0e-7, 5.0e-8, 5.0e-9, 5.0e-9, 5.0e-9]),
            0.70,
            298.15,
        ),
        (
            "seasalt_u8_acidic",
            np.array([3.5e-7, 1.0e-7, 5.0e-8, 1.5e-7, 2.0e-7, 1.0e-8, 1.0e-8, 1.0e-8]),
            0.80,
            298.15,
        ),
    ]
    ftn_acidic = run_fortran_isorropia(
        fortran_iso_bin,
        [(w, r, t, 1.0) for _, w, r, t in acidic_poor],
        iacalc=0,
        nsweep=30,
        maxit=200,
        eps=1.0e-10,
        epsact=1.0e-6,
    )
    for (name, waer, rh, temp), fo in zip(acidic_poor, ftn_acidic):
        r_compat = _REV_JIT(jnp.asarray(waer), jnp.asarray(rh), jnp.asarray(temp))
        np.testing.assert_allclose(fo.gama[[4, 9, 10]], 0.1, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.asarray(r_compat.gama)[[4, 9, 10]], 0.1, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(float(r_compat.water), fo.water, rtol=1e-6)
        np.testing.assert_allclose(float(r_compat.h_plus), float(fo.aerliq[0]), rtol=1e-2, err_msg=f"H+ {name}")
        for gi in range(3):
            if fo.gas[gi] > 1.0e-20:
                np.testing.assert_allclose(float(r_compat.gas[gi]), float(fo.gas[gi]), rtol=1e-2, err_msg=f"gas[{gi}] {name}")

    # Alkaline sulfate-poor case: both Fortran and JAX keep GAMA[4,9,10]==0.1 and match ZSR water
    waer_alk, rh_alk, t_alk = _benchmark_regimes()["so4_poor_urban"]
    fo_alk = run_fortran_isorropia(
        fortran_iso_bin,
        [(waer_alk, rh_alk, t_alk, 1.0)],
        iacalc=0,
        nsweep=30,
        maxit=200,
        eps=1.0e-10,
        epsact=1.0e-6,
    )[0]
    r_alk = _REV_JIT(jnp.asarray(waer_alk), jnp.asarray(rh_alk), jnp.asarray(t_alk))
    np.testing.assert_allclose(fo_alk.gama[[4, 9, 10]], 0.1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(r_alk.gama)[[4, 9, 10]], 0.1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(r_alk.water), fo_alk.water, rtol=1e-6)


def test_cmaq_iso_compat_first_and_second_order_ad() -> None:
    """Verify 1st- and 2nd-order AD parity vs. FD and zero-NaN edge guards for ``cmaq_iso_compat=True``."""
    # Interior marine M8 cell with active Cl- and NH4+ partitioning and smooth RH away from 1% knot
    wi0 = jnp.array(
        [1.185e-8, 2.0e-9, 1.5e-8, 5.2e-9, 1.2e-8, 2.0e-10, 3.0e-10, 4.0e-10],
        dtype=jnp.float64,
    )
    rh0 = jnp.asarray(0.714, dtype=jnp.float64)
    t0 = jnp.asarray(298.0, dtype=jnp.float64)

    def obj_fn(wi, rh, temp):
        res = isorropia_forward(wi, rh, temp, cmaq_iso_compat=True)
        return (
            1.0e9 * res.aerliq[6]
            + 1.0e9 * res.aerliq[3]
            + 1.0e9 * res.aerliq[2]
            + 1.0e9 * res.water
            + 1.0e9 * res.gas[1]
            + 1.0e9 * res.gas[2]
        )

    grad_fn = jax.grad(obj_fn, argnums=(0, 1, 2))
    g_wi, g_rh, g_t = grad_fn(wi0, rh0, t0)
    assert np.all(np.isfinite(np.asarray(g_wi)))
    assert np.isfinite(float(g_rh)) and np.isfinite(float(g_t))

    # 1st-order central FD check on all 10 inputs
    wi_np = np.asarray(wi0)
    for i in range(8):
        h = 1.0e-5 * wi_np[i]
        wp = wi_np.copy(); wp[i] += h
        wm = wi_np.copy(); wm[i] -= h
        fd_i = (float(obj_fn(jnp.asarray(wp), rh0, t0)) - float(obj_fn(jnp.asarray(wm), rh0, t0))) / (2.0 * h)
        np.testing.assert_allclose(float(g_wi[i]), fd_i, rtol=1e-4, atol=1e-6)
    h_rh = 1.0e-5
    fd_rh = (float(obj_fn(wi0, rh0 + h_rh, t0)) - float(obj_fn(wi0, rh0 - h_rh, t0))) / (2.0 * h_rh)
    np.testing.assert_allclose(float(g_rh), fd_rh, rtol=1e-4, atol=1e-6)
    h_t = 1.0e-4
    fd_t = (float(obj_fn(wi0, rh0, t0 + h_t)) - float(obj_fn(wi0, rh0, t0 - h_t))) / (2.0 * h_t)
    np.testing.assert_allclose(float(g_t), fd_t, rtol=1e-4, atol=1e-6)

    # 2nd-order HVP (jax.jvp(jax.grad(...))) vs. central FD of grad_fn
    d_wi = 0.01 * wi0
    d_rh = jnp.asarray(1.0e-3, dtype=jnp.float64)
    d_t = jnp.asarray(0.1, dtype=jnp.float64)
    _, (h_wi, h_rh_ad, h_t_ad) = jax.jvp(grad_fn, (wi0, rh0, t0), (d_wi, d_rh, d_t))
    assert np.all(np.isfinite(np.asarray(h_wi)))
    assert np.isfinite(float(h_rh_ad)) and np.isfinite(float(h_t_ad))

    eps = 1.0e-4
    gp = grad_fn(wi0 + eps * d_wi, rh0 + eps * d_rh, t0 + eps * d_t)
    gm = grad_fn(wi0 - eps * d_wi, rh0 - eps * d_rh, t0 - eps * d_t)
    np.testing.assert_allclose(
        np.asarray(h_wi), (np.asarray(gp[0]) - np.asarray(gm[0])) / (2.0 * eps), rtol=1e-3, atol=1e-5
    )
    np.testing.assert_allclose(
        float(h_rh_ad), (float(gp[1]) - float(gm[1])) / (2.0 * eps), rtol=1e-3, atol=1e-5
    )
    np.testing.assert_allclose(
        float(h_t_ad), (float(gp[2]) - float(gm[2])) / (2.0 * eps), rtol=1e-3, atol=1e-5
    )

    # Edge-case 1st- and 2nd-order AD NaN/Inf guards (zero NH4, zero Cl, zero NO3, neutral NaNO3+NaCl)
    edge_wis = jnp.asarray(
        [
            [1.0e-8, 2.0e-9, 0.0, 5.0e-9, 5.0e-9, 0.0, 0.0, 0.0],       # zero NH4
            [1.0e-8, 2.0e-9, 1.0e-8, 5.0e-9, 0.0, 0.0, 0.0, 0.0],       # zero Cl (chi6=0)
            [1.0e-8, 2.0e-9, 1.0e-8, 0.0, 5.0e-9, 0.0, 0.0, 0.0],       # zero NO3 (chi8=chi5=0)
            [1.5e-8, 2.0e-9, 1.0e-8, 3.0e-9, 3.0e-9, 0.0, 0.0, 0.0],    # excess Na (chi5=chi6=0)
        ],
        dtype=jnp.float64,
    )
    edge_rh = jnp.full((4,), 0.75, dtype=jnp.float64)
    edge_t = jnp.full((4,), 298.0, dtype=jnp.float64)

    def batch_obj(wb, rb, tb):
        out = isorropia_forward(wb, rb, tb, cmaq_iso_compat=True)
        return jnp.sum(out.aerliq) + jnp.sum(out.gas) + jnp.sum(out.water)

    b_grad = jax.grad(batch_obj, argnums=(0, 1, 2))
    bg1 = b_grad(edge_wis, edge_rh, edge_t)
    _, bg2 = jax.jvp(
        b_grad,
        (edge_wis, edge_rh, edge_t),
        (jnp.full_like(edge_wis, 1e-11), jnp.full_like(edge_rh, 1e-3), jnp.full_like(edge_t, 0.1)),
    )
    for arr in (*bg1, *bg2):
        assert np.all(np.isfinite(np.asarray(arr)))


def test_cmaq_iso_compat_volinorg_and_aero_3d_wiring() -> None:
    """Verify ``isorropia_compat`` flows cleanly through ``volinorg_step`` and ``aero_3d_step``.

    ``isorropia_compat=False`` turns off both CMAQ behaviours (CALCM8 and the reverse-mode
    activity bug); ``True`` is the CMAQ v6.0 default (both on).
    """
    from cmaq_jax.aero import aero_3d_step, build_aero_mech_map
    from cmaq_jax.aero_data import AeroState
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.isorropia import IsorropiaCompat

    mech = CB6r5Model.from_def().mech
    amap = build_aero_mech_map(mech)
    atab = amap.aero_table

    nz, ny, nx = 1, 1, 3
    n_spc = len(mech.species)
    n_nr = len(amap.nr_names)
    conc = np.zeros((nz, ny, nx, n_spc), dtype=np.float64)
    nr_conc = np.zeros((nz, ny, nx, n_nr), dtype=np.float64)
    mass = np.zeros((nz, ny, nx, atab.n_aerospc, 3), dtype=np.float64)

    # Cell 0: Marine M8 (Na-rich, SO4-poor, HNO3 + HCl present) -> should lock more NO3- & displace Cl-
    # Cell 1: Continental O7 (SO4 + NH4 dominated, zero coarse) -> should be unchanged
    # Cell 2: Sulfate-poor coarse sea-salt + HNO3/HCl -> tests coarse-mode reverse CALCACT1 wiring
    mass[0, 0, 0, atab.species_index["ANA"], 1] = 0.28   # ug/m3 (~1.22e-8 mol/m3)
    mass[0, 0, 0, atab.species_index["ASO4"], 1] = 0.19  # ug/m3 (~2.0e-9 mol/m3)
    mass[0, 0, 0, atab.species_index["ACL"], 1] = 0.42   # ug/m3 (~1.18e-8 mol/m3)
    mass[0, 0, 0, atab.species_index["ANH4"], 1] = 0.02
    conc[0, 0, 0, mech.species.index("HNO3")] = 1.5e-4   # 0.15 ppbV
    nr_conc[0, 0, 0, amap.nr_names.index("NH3")] = 3.0e-4

    mass[0, 0, 1, atab.species_index["ASO4"], 1] = 4.5
    mass[0, 0, 1, atab.species_index["ANH4"], 1] = 1.8
    mass[0, 0, 1, atab.species_index["ANO3"], 1] = 0.8
    conc[0, 0, 1, mech.species.index("HNO3")] = 3.0e-4
    nr_conc[0, 0, 1, amap.nr_names.index("NH3")] = 2.0e-3

    mass[0, 0, 2, atab.species_index["ASEACAT"], 2] = 4.0
    mass[0, 0, 2, atab.species_index["ACL"], 2] = 5.0
    mass[0, 0, 2, atab.species_index["ASO4"], 2] = 0.5
    mass[0, 0, 2, atab.species_index["ANO3"], 2] = 1.5
    mass[0, 0, 2, atab.species_index["ANH4"], 2] = 0.05
    mass[0, 0, 2, atab.species_index["ASO4"], 1] = 2.0
    mass[0, 0, 2, atab.species_index["ANH4"], 1] = 0.8
    conc[0, 0, 2, mech.species.index("HNO3")] = 5.0e-4
    conc[0, 0, 2, mech.species.index("HCL")] = 2.0e-4
    nr_conc[0, 0, 2, amap.nr_names.index("NH3")] = 1.0e-3

    num = np.broadcast_to(np.array([1.0e9, 1.5e9, 1.0e6]), (nz, ny, nx, 3)).copy()
    srf = np.broadcast_to(np.array([5.0e-6, 1.2e-4, 2.0e-5]), (nz, ny, nx, 3)).copy()
    aero0 = AeroState(mass=jnp.asarray(mass), num=jnp.asarray(num), srf=jnp.asarray(srf))
    temp = jnp.full((nz, ny, nx), 298.0, dtype=jnp.float64)
    pres = jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64)
    h2o = jnp.full((nz, ny, nx), 2.3e4, dtype=jnp.float64)

    c_def, nr_def, a_def = aero_3d_step(
        amap, jnp.asarray(conc), jnp.asarray(nr_conc), aero0, temp, pres, h2o, 300.0,
        volinorg_n_substeps=4, isorropia_compat=False,
    )
    c_m8, nr_m8, a_m8 = aero_3d_step(
        amap, jnp.asarray(conc), jnp.asarray(nr_conc), aero0, temp, pres, h2o, 300.0,
        volinorg_n_substeps=4, isorropia_compat=True,
    )
    c_ex, nr_ex, a_ex = aero_3d_step(
        amap, jnp.asarray(conc), jnp.asarray(nr_conc), aero0, temp, pres, h2o, 300.0,
        volinorg_n_substeps=4,
        isorropia_compat=IsorropiaCompat(calcm8=True, reverse_activity=True, sulfate_poor="exact"),
    )
    assert np.all(np.isfinite(np.asarray(a_m8.mass)))
    assert np.all(np.isfinite(np.asarray(a_ex.mass)))
    i_no3 = atab.species_index["ANO3"]
    i_cl = atab.species_index["ACL"]
    i_h3op = atab.species_index["AH3OP"]
    i_nh4 = atab.species_index["ANH4"]
    # Marine M8 cell 0: isorropia_compat=True yields higher fine NO3 and lower fine Cl,
    # and sulfate_poor='exact' keeps M8 bit-identical to sulfate_poor='cmaq'.
    assert float(a_m8.mass[0, 0, 0, i_no3, 1]) > float(a_def.mass[0, 0, 0, i_no3, 1]) * 1.2
    assert float(a_m8.mass[0, 0, 0, i_cl, 1]) < float(a_def.mass[0, 0, 0, i_cl, 1]) * 0.6
    np.testing.assert_allclose(
        np.asarray(a_m8.mass[0, 0, 0]), np.asarray(a_ex.mass[0, 0, 0]), rtol=1e-12, atol=1e-15
    )
    # Continental O7 cell 1: default CALCO7 lowers H3O+ (raises pH) and retains more NH4+
    # relative to exact equilibrium, while sulfate_poor='exact' matches isorropia_compat=False.
    assert float(a_m8.mass[0, 0, 1, i_h3op, 1]) < float(a_def.mass[0, 0, 1, i_h3op, 1]) * 0.7
    assert float(a_m8.mass[0, 0, 1, i_nh4, 1]) > float(a_def.mass[0, 0, 1, i_nh4, 1])
    np.testing.assert_allclose(
        np.asarray(a_ex.mass[0, 0, 1]), np.asarray(a_def.mass[0, 0, 1]), rtol=1e-12, atol=1e-15
    )
    # Coarse sea-salt cell 2: isorropia_compat=True suppresses coarse HCl/HNO3 vapor pressure (CALCACT1),
    # retaining more coarse ACL/ANO3 and leaving lower gas HCL than exact CALCACT4.
    i_hcl_gas = mech.species.index("HCL")
    assert float(a_m8.mass[0, 0, 2, i_cl, 2]) > float(a_def.mass[0, 0, 2, i_cl, 2])
    assert float(c_m8[0, 0, 2, i_hcl_gas]) < float(c_def[0, 0, 2, i_hcl_gas])


def _o7_regression_cases() -> list[tuple[str, np.ndarray, float, float]]:
    """Representative CMAQ v6.0 subcase O7 cells covering clamped, unclamped, and boundary states."""
    return [
        # 12SE1 Day 1 (20220701) surface reproducer (L=0, R=6, C=57): clamped PSI4=0, warm high-RH
        (
            "day1_0_6_57_reproducer",
            np.array(
                [1.6022e-10, 7.3670e-10, 7.0597e-09, 5.0590e-10, 9.7190e-11, 2.3683e-11, 7.8279e-11, 2.0849e-11],
                dtype=np.float64,
            ),
            0.95,
            298.08,
        ),
        # Warm continental O7 near SO4RAT = 2.08 (small CHI4, strongly clamped PSI4=0)
        (
            "o7_near_so4rat2_clamped",
            np.array(
                [5.0e-10, 4.0e-8, 8.2e-8, 2.5e-8, 1.5e-9, 2.0e-10, 3.0e-10, 1.0e-10],
                dtype=np.float64,
            ),
            0.70,
            299.0,
        ),
        # Low-RH warm continental O7 (clamped PSI4=0, high ionic strength)
        (
            "o7_low_rh_clamped",
            np.array(
                [1.0e-9, 5.0e-8, 1.8e-7, 3.0e-8, 2.0e-9, 5.0e-10, 5.0e-10, 5.0e-10],
                dtype=np.float64,
            ),
            0.40,
            298.0,
        ),
        # Cool high-NO3/NH3 O7 (unclamped PSI4 > 0, active NH4NO3 partitioning)
        (
            "o7_cool_unclamped_nh4no3",
            np.array(
                [1.0e-8, 5.0e-8, 2.5e-7, 1.5e-7, 1.0e-8, 5.0e-10, 5.0e-10, 5.0e-10],
                dtype=np.float64,
            ),
            0.72,
            285.0,
        ),
        # Moderate-T humid O7 with active HCl + HNO3 partitioning (unclamped PSI4 > 0)
        (
            "o7_humid_unclamped_hcl_hno3",
            np.array(
                [3.0e-9, 2.0e-8, 1.2e-7, 6.0e-8, 1.5e-8, 3.0e-10, 4.0e-10, 2.0e-10],
                dtype=np.float64,
            ),
            0.85,
            288.0,
        ),
    ]


def test_cmaq_calco7_fortran_parity(fortran_iso_bin: Path) -> None:
    """Verify default ``sulfate_poor='cmaq'`` matches CMAQ v6.0 Fortran ``CALCO7`` (``isofwd.f:7285-7520``)."""
    cases = _o7_regression_cases()
    f_outs = run_fortran_isorropia(
        fortran_iso_bin,
        [(wi, rh, t, 0.0) for _, wi, rh, t in cases],
        iacalc=0,
        nsweep=30,
        maxit=200,
        eps=1.0e-10,
        epsact=1.0e-6,
    )
    wi_b = jnp.asarray([c[1] for c in cases], dtype=jnp.float64)
    rh_b = jnp.asarray([c[2] for c in cases], dtype=jnp.float64)
    t_b = jnp.asarray([c[3] for c in cases], dtype=jnp.float64)
    res_batch = isorropia_forward(wi_b, rh_b, t_b, cmaq_iso_compat=True, sulfate_poor="cmaq")

    for k, (name, wi, rh, temp) in enumerate(cases):
        fo = f_outs[k]
        r_single = isorropia_forward(
            jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp), cmaq_iso_compat=True, sulfate_poor="cmaq"
        )
        # Single-cell == batched parity
        np.testing.assert_allclose(np.asarray(r_single.aerliq), np.asarray(res_batch.aerliq[k]), rtol=1e-12, atol=1e-20)
        np.testing.assert_allclose(np.asarray(r_single.gas), np.asarray(res_batch.gas[k]), rtol=1e-12, atol=1e-20)

        f_ph = float(-np.log10(max(fo.aerliq[0], 1e-300) / max(fo.water, 1e-300)))
        # Allow small residual from Fortran KMFUL4's |T-298|<=1K deadband (at T=299K),
        # MKBI I=6 cutoff (at RH=0.40), and ISRP4F:525 WI(5)>=1e-10 floor (on Day 1 (0,6,57)).
        ph_tol = 0.02 if name == "o7_near_so4rat2_clamped" else 0.01
        assert abs(float(r_single.ph) - f_ph) < ph_tol, f"{name}: pH JAX={float(r_single.ph):.4f} vs Ftn={f_ph:.4f}"
        np.testing.assert_allclose(float(r_single.water), fo.water, rtol=1e-3, err_msg=f"{name} water")
        np.testing.assert_allclose(float(r_single.aerliq[0]), float(fo.aerliq[0]), rtol=4e-2, atol=1e-16, err_msg=f"{name} H+")
        np.testing.assert_allclose(float(r_single.aerliq[2]), float(fo.aerliq[2]), rtol=1e-3, atol=1e-16, err_msg=f"{name} NH4+")
        np.testing.assert_allclose(float(r_single.aerliq[4]), float(fo.aerliq[4]), rtol=1e-3, atol=1e-16, err_msg=f"{name} SO4=")
        np.testing.assert_allclose(float(r_single.aerliq[5]), float(fo.aerliq[5]), rtol=3e-2, atol=1e-16, err_msg=f"{name} HSO4-")
        np.testing.assert_allclose(float(r_single.aerliq[6]), float(fo.aerliq[6]), rtol=4e-2, atol=1e-16, err_msg=f"{name} NO3-")
        np.testing.assert_allclose(float(r_single.aerliq[3]), float(fo.aerliq[3]), rtol=4e-2, atol=1e-16, err_msg=f"{name} Cl-")
        gas_rtol = 3.5e-2 if float(wi[IDX_CL]) < 1.0e-10 else 2e-3
        np.testing.assert_allclose(np.asarray(r_single.gas), fo.gas, rtol=gas_rtol, atol=1e-15, err_msg=f"{name} gas")
        if name.startswith("o7_cool") or name.startswith("o7_humid"):
            # Away from Fortran deadbands/floors, CALCO7 parity is tight to ~1e-5
            assert abs(float(r_single.ph) - f_ph) < 1e-5
            np.testing.assert_allclose(float(r_single.aerliq[0]), float(fo.aerliq[0]), rtol=1e-5)
            np.testing.assert_allclose(float(r_single.aerliq[2]), float(fo.aerliq[2]), rtol=1e-5)
            np.testing.assert_allclose(np.asarray(r_single.gas), fo.gas, rtol=1e-5)


def test_cmaq_calco7_regression_and_ad() -> None:
    """Verify Day 1 (0,6,57) O7 reproducer, ``cmaq`` vs ``exact`` modes, and 1st/2nd-order AD."""
    # 1. Surface reproducer Day 1 (0, 6, 57): Fortran CALCO7 gives W=4.680e-10, H+=1.589e-12, pH=2.469
    _, wi_rep, rh_rep, t_rep = _o7_regression_cases()[0]
    w_rep = jnp.asarray(wi_rep, dtype=jnp.float64)
    r_cmaq = _FWD_JIT(w_rep, jnp.asarray(rh_rep), jnp.asarray(t_rep))
    r_exact = jax.jit(
        lambda w, r, t: isorropia_forward(w, r, t, cmaq_iso_compat=True, sulfate_poor="exact")
    )(w_rep, jnp.asarray(rh_rep), jnp.asarray(t_rep))

    assert float(r_cmaq.residual_norm) < 1e-12
    assert float(r_exact.residual_norm) < 1e-12
    np.testing.assert_allclose(float(r_cmaq.water), 4.680228e-10, rtol=1e-3)
    np.testing.assert_allclose(float(r_cmaq.ph), 2.472, atol=0.01)
    np.testing.assert_allclose(float(r_cmaq.h_plus), 1.578e-12, rtol=2e-2)
    # Exact simultaneous equilibrium gives pH ~ 0.963 (~1.51 units lower) and higher HSO4-
    np.testing.assert_allclose(float(r_exact.ph), 0.963, atol=0.01)
    assert float(r_exact.aerliq[5]) > 20.0 * float(r_cmaq.aerliq[5])

    # 2. 1st- and 2nd-order AD vs central FD on BOTH cmaq and exact for clamped (Day1) and unclamped O7
    _, wi_unc, _, t_unc = _o7_regression_cases()[3]
    ad_cases = [
        ("day1_clamped", wi_rep, 0.9437, t_rep, True),
        ("unclamped_nh4no3", wi_unc, 0.723, t_unc, False),
    ]
    for mode in ("cmaq", "exact"):
        def _obj(wi, rh, temp):
            res = isorropia_forward(wi, rh, temp, cmaq_iso_compat=True, sulfate_poor=mode)
            return (
                1.0e9 * (res.aerliq[0] + res.aerliq[2] + res.aerliq[5] + res.aerliq[6] + res.water + res.gas[0])
                + 0.1 * res.ph
            )

        obj_j = jax.jit(_obj)
        grad_j = jax.jit(jax.grad(_obj, argnums=(0, 1, 2)))
        hvp_j = jax.jit(lambda w, r, t, dw, dr, dt: jax.jvp(jax.grad(_obj, argnums=(0, 1, 2)), (w, r, t), (dw, dr, dt))[1])
        g_ph_j = jax.jit(
            jax.grad(lambda w, r, t: isorropia_forward(w, r, t, cmaq_iso_compat=True, sulfate_poor=mode).ph)
        )

        for label, wi_np, rh_f, t_f, is_clamped in ad_cases:
            wi0 = jnp.asarray(wi_np, dtype=jnp.float64)
            rh0 = jnp.asarray(rh_f, dtype=jnp.float64)
            t0 = jnp.asarray(t_f, dtype=jnp.float64)
            g_wi, g_rh, g_t = grad_j(wi0, rh0, t0)
            assert np.all(np.isfinite(np.asarray(g_wi)))
            assert np.isfinite(float(g_rh)) and np.isfinite(float(g_t))

            # Verify clamped O7 zeroes d(pH)/d(w_nh4) under cmaq while exact stays strictly positive
            dph_dnh4 = float(g_ph_j(wi0, rh0, t0)[IDX_NH4])
            if mode == "cmaq" and is_clamped:
                assert dph_dnh4 == 0.0, f"{label}: expected zero d(pH)/d(NH4) at PSI4=0 clamp, got {dph_dnh4}"
            else:
                assert dph_dnh4 > 0.0, f"{label} ({mode}): expected positive d(pH)/d(NH4), got {dph_dnh4}"

            # Central FD 1st-order check on RH, T, and major ions (SO4, NH4, NO3)
            for idx_i in (IDX_SO4, IDX_NH4, IDX_NO3):
                h = 1.0e-6 * wi_np[idx_i]
                wp = wi_np.copy(); wp[idx_i] += h
                wm = wi_np.copy(); wm[idx_i] -= h
                fd_i = (float(obj_j(jnp.asarray(wp), rh0, t0)) - float(obj_j(jnp.asarray(wm), rh0, t0))) / (2.0 * h)
                np.testing.assert_allclose(float(g_wi[idx_i]), fd_i, rtol=1e-4, atol=1e-5, err_msg=f"{label} {mode} wi[{idx_i}]")
            h_rh = 1.0e-6
            fd_rh = (float(obj_j(wi0, rh0 + h_rh, t0)) - float(obj_j(wi0, rh0 - h_rh, t0))) / (2.0 * h_rh)
            np.testing.assert_allclose(float(g_rh), fd_rh, rtol=1e-4, atol=1e-5, err_msg=f"{label} {mode} rh")
            h_t = 1.0e-4
            fd_t = (float(obj_j(wi0, rh0, t0 + h_t)) - float(obj_j(wi0, rh0, t0 - h_t))) / (2.0 * h_t)
            np.testing.assert_allclose(float(g_t), fd_t, rtol=1e-4, atol=1e-5, err_msg=f"{label} {mode} temp")

            # 2nd-order HVP vs FD of grad
            d_wi = 0.01 * wi0
            d_rh = jnp.asarray(1.0e-3, dtype=jnp.float64)
            d_t = jnp.asarray(0.1, dtype=jnp.float64)
            h_wi, h_rh_ad, h_t_ad = hvp_j(wi0, rh0, t0, d_wi, d_rh, d_t)
            assert np.all(np.isfinite(np.asarray(h_wi)))
            assert np.isfinite(float(h_rh_ad)) and np.isfinite(float(h_t_ad))
            eps = 1.0e-5
            gp = grad_j(wi0 + eps * d_wi, rh0 + eps * d_rh, t0 + eps * d_t)
            gm = grad_j(wi0 - eps * d_wi, rh0 - eps * d_rh, t0 - eps * d_t)
            np.testing.assert_allclose(
                np.asarray(h_wi), (np.asarray(gp[0]) - np.asarray(gm[0])) / (2.0 * eps), rtol=1e-3, atol=1e-4
            )
            np.testing.assert_allclose(
                float(h_rh_ad), (float(gp[1]) - float(gm[1])) / (2.0 * eps), rtol=1e-3, atol=1e-4
            )
            np.testing.assert_allclose(
                float(h_t_ad), (float(gp[2]) - float(gm[2])) / (2.0 * eps), rtol=1e-3, atol=1e-4
            )

    # 3. Edge-case finiteness guards in batched cmaq mode (SO4RAT==2.0, zero NO3/Cl, zero CHI4)
    edge_wis = jnp.asarray(
        [
            [1.0e-9, 5.0e-8, 9.9e-8, 1.0e-8, 1.0e-9, 0.0, 0.0, 0.0],   # exact SO4RAT == 2.0 (CHI4 == 0)
            [1.0e-9, 5.0e-8, 2.0e-7, 0.0, 0.0, 0.0, 0.0, 0.0],         # zero NO3 and Cl in O7
            [0.0, 5.0e-8, 1.5e-7, 2.0e-8, 0.0, 0.0, 0.0, 0.0],         # pure NH4-SO4-NO3 O7
        ],
        dtype=jnp.float64,
    )
    edge_rh = jnp.full((3,), 0.723, dtype=jnp.float64)
    edge_t = jnp.full((3,), 295.0, dtype=jnp.float64)

    def _batch_o7_obj(wb, rb, tb):
        out = isorropia_forward(wb, rb, tb, cmaq_iso_compat=True, sulfate_poor="cmaq")
        return jnp.sum(out.aerliq) + jnp.sum(out.gas) + jnp.sum(out.water) + jnp.sum(out.ph)

    b_grad = jax.jit(jax.grad(_batch_o7_obj, argnums=(0, 1, 2)))
    bg1 = b_grad(edge_wis, edge_rh, edge_t)
    _, bg2 = jax.jvp(
        b_grad,
        (edge_wis, edge_rh, edge_t),
        (jnp.full_like(edge_wis, 1e-11), jnp.full_like(edge_rh, 1e-3), jnp.full_like(edge_t, 0.1)),
    )
    for arr in (*bg1, *bg2):
        assert np.all(np.isfinite(np.asarray(arr)))


@pytest.mark.parametrize(
    "kind, n_cond",
    [("forward", 3), ("reverse_no_aq", 1), ("reverse_with_aq", 2)],
)
def test_vmapped_rescue_keeps_stage_conditionals(kind: str, n_cond: int):
    """The per-stage ``lax.cond(k == ...)`` guards must stay real conditionals under ``vmap``.

    If the stage body is wrapped in ``lax.cond(done, ...)``, ``vmap`` batches the stage
    index ``k`` and every guard becomes a select, so the 200-iteration Picard loop runs in
    all stages. The same happens if the forward ``while_loop`` over stages sits inside the
    ``vmap``. Results do not change, so only the lowered program shows it.
    """
    from cmaq_jax.isorropia import _fwd_rescue_batch, _rev_rescue_single

    n = 4
    if kind == "forward":
        fn = lambda th, x, r: _fwd_rescue_batch(th, x, r, cmaq_iso_compat=(True, True))
        args = (jnp.ones((n, 10)), jnp.ones((n, 7)), jnp.ones(n))
    else:
        aq = kind == "reverse_with_aq"
        fn = jax.vmap(lambda th, x, r: _rev_rescue_single(th, x, r, aq, True))
        args = (jnp.ones((n, 11)), jnp.ones((n, 6)), jnp.ones(n))
    hlo = jax.jit(fn).lower(*args).as_text()
    assert hlo.count("stablehlo.case") >= n_cond


# Synthetic cells (Na, SO4, NH4, NO3, Cl, Ca, K, Mg, RH, T) that miss Pass 1 and finish in
# forward rescue stage 0, 1 and 2, in that order.
_RESCUE_STAGE_CELLS = np.array(
    [
        [
            1.8175114872097249e-09, 3.7922990315212483e-08, 2.1449237410676756e-08, 3.814733734909778e-08,
            1.2935565199025466e-09, 1.4280724549283985e-10, 1.9211208311214024e-09, 2.655714860181444e-10,
            0.6682490720991157, 271.1373721004711,
        ],
        [
            8.374223311830259e-10, 1.072782090193805e-09, 6.2092107538027095e-09, 3.8088804670065525e-09,
            1.9674471248304462e-10, 8.857672655893726e-10, 3.220187905080159e-10, 2.930464084946945e-11,
            0.017599577112558048, 276.68338038549325,
        ],
        [
            1.5654592343173625e-09, 9.677513727806077e-11, 3.0580703619986794e-08, 2.5103988305401723e-08,
            3.137546816452778e-09, 4.5771985266781387e-10, 3.751009742426794e-09, 9.190487421161211e-11,
            0.20631329492148212, 275.2268172577717,
        ],
    ]
)


def _forward_rescue_parts():
    """Jitted ``(pass1, setup, stage, loop)`` over a batch, with ``k`` unbatched."""
    from functools import partial

    from cmaq_jax import isorropia as iso

    mode = {"cmaq_iso_compat": (True, True)}
    setup = jax.vmap(partial(iso._fwd_rescue_setup, **mode))
    stage = jax.vmap(partial(iso._fwd_rescue_stage, **mode), in_axes=(None, 0, 0, 0))

    def loop(th, x1, r1):
        seeds, carry = setup(th, x1, r1)
        return iso._fwd_rescue_loop(lambda k, c: stage(k, th, seeds, c), carry)

    pass1 = jax.jit(jax.vmap(partial(iso._fwd_pass1_single, **mode)))
    return pass1, jax.jit(setup), jax.jit(stage), jax.jit(loop)


def test_forward_rescue_stops_when_batch_is_done():
    """The stage loop runs only as many stages as the slowest cell of the batch needs."""
    pass1, setup, _, loop = _forward_rescue_parts()
    th = jnp.asarray(_RESCUE_STAGE_CELLS)
    x1, r1 = pass1(th)
    assert np.all(np.asarray(r1) >= 1.0e-10)
    for last in range(3):
        # Cells after `last` become empty slots (res1 = 0), as in _packed_rescue_batch.
        r_sub = jnp.where(jnp.arange(3) <= last, r1, 0.0)
        done0 = np.asarray(setup(th, x1, r_sub)[1][5])
        np.testing.assert_array_equal(done0, np.arange(3) > last)
        carry, n_stages = loop(th, x1, r_sub)
        assert int(n_stages) == last + 1
        assert np.all(np.asarray(carry[5]))
        np.testing.assert_array_equal(np.asarray(carry[0])[last + 1 :], np.asarray(x1)[last + 1 :, 1:])
    assert int(loop(th, x1, jnp.zeros(3))[1]) == 0


def test_forward_rescue_finished_cell_is_frozen():
    """A finished cell keeps its state bit for bit while other cells continue."""
    pass1, setup, stage, _ = _forward_rescue_parts()
    th = jnp.asarray(_RESCUE_STAGE_CELLS)
    x1, r1 = pass1(th)
    seeds, carry = setup(th, x1, r1)
    finished_in = np.full(3, -1)
    for k in range(7):
        new = stage(jnp.asarray(k, dtype=jnp.int32), th, seeds, carry)
        done = np.asarray(carry[5])
        for a, b in zip(carry, new):
            np.testing.assert_array_equal(np.asarray(a)[done], np.asarray(b)[done])
        finished_in[np.asarray(new[5]) & ~done] = k
        carry = new
    np.testing.assert_array_equal(finished_in, [0, 1, 2])


@pytest.mark.parametrize("batched", [True, False])
def test_ad_never_enters_forward_rescue(monkeypatch, batched: bool):
    """Derivatives come from the implicit rule, never through the rescue ``while_loop``."""
    from cmaq_jax import isorropia as iso

    name = "_fwd_rescue_batch" if batched else "_fwd_rescue_single"
    original = getattr(iso, name)
    calls = []

    def guarded(theta, x1, res1, *, cmaq_iso_compat=False):
        @jax.custom_jvp
        def run(t, x, r):
            calls.append(name)
            return original(t, x, r, cmaq_iso_compat=cmaq_iso_compat)

        @run.defjvp
        def _run_jvp(primals, tangents):
            raise AssertionError(f"AD reached {name}")

        return run(theta, x1, res1)

    monkeypatch.setattr(iso, name, guarded)
    jax.clear_caches()  # drop solver cores traced without the guard
    try:
        lead = (2,) if batched else ()
        wi, rh, temp = jnp.full(lead + (8,), 1.0e-8), jnp.full(lead, 0.6), jnp.full(lead, 280.0)

        def obj(w):
            out = iso.isorropia_forward(w, rh, temp)
            return jnp.sum(out.gas) + jnp.sum(out.ph)

        jax.make_jaxpr(jax.grad(obj))(wi)
        jax.make_jaxpr(lambda w: jax.jvp(jax.grad(obj), (w,), (w,)))(wi)
        assert calls
    finally:
        jax.clear_caches()  # drop solver cores traced with the guard


# ---------------------------------------------------------------------------
# Optional CMAQ CALCP13 mode (isorropia_p13: cmaq | exact)
# ---------------------------------------------------------------------------
from cmaq_jax.isorropia import (  # noqa: E402
    IsorropiaCompat,
    _cmaq_p13_prealloc,
    _p13_cmaq_partition,
    _resolve_fwd_compat,
    as_isorropia_compat,
    isorropia_compat_from_config,
)

_U = 1.0e-9
# (Na, SO4, NH4, NO3, Cl, Ca, K, Mg) [mol m^-3], RH, T. T avoids Fortran's 298 <= T < 299 K
# band, where CALCEQ skips the temperature correction (isocom.f:1035) and JAX does not.
_P13_CASES: dict[str, tuple[list[float], float, float]] = {
    "interior": ([2 * _U, 5 * _U, 40 * _U, 40 * _U, 12 * _U, 9 * _U, 1 * _U, 3 * _U], 0.80, 290.0),
    "lower_limit": ([5 * _U, 5 * _U, 20 * _U, 40 * _U, 4 * _U, 12 * _U, 1 * _U, 4 * _U], 0.75, 290.0),
    "chi6_zero": ([8 * _U, 5 * _U, 20 * _U, 30 * _U, 3 * _U, 12 * _U, 1 * _U, 3 * _U], 0.75, 290.0),
    "clfix0_small_cl": ([0.0, 5 * _U, 40 * _U, 40 * _U, 3.0e-10, 9 * _U, 0.0, 3 * _U], 0.80, 290.0),
    "cl_zero": ([0.0, 5 * _U, 40 * _U, 40 * _U, 0.0, 9 * _U, 0.0, 3 * _U], 0.80, 290.0),
    "low_rh": ([2 * _U, 5 * _U, 40 * _U, 40 * _U, 12 * _U, 9 * _U, 1 * _U, 3 * _U], 0.35, 290.0),
    "high_rh": ([2 * _U, 5 * _U, 40 * _U, 40 * _U, 12 * _U, 9 * _U, 1 * _U, 3 * _U], 0.95, 290.0),
    "na_free": ([0.0, 5 * _U, 40 * _U, 40 * _U, 12 * _U, 9 * _U, 1 * _U, 3 * _U], 0.80, 290.0),
    "k_rich": ([1 * _U, 5 * _U, 30 * _U, 30 * _U, 8 * _U, 2 * _U, 12 * _U, 1 * _U], 0.80, 290.0),
}
_NON_P13_CASES: dict[str, tuple[list[float], float, float]] = {
    "O7": ([0.5 * _U, 20 * _U, 60 * _U, 30 * _U, 2 * _U, 0.2 * _U, 0.1 * _U, 0.1 * _U], 0.70, 290.0),
    "M8": ([30 * _U, 8 * _U, 10 * _U, 20 * _U, 25 * _U, 1 * _U, 0.5 * _U, 1 * _U], 0.80, 292.0),
    "M8_crr2": ([1 * _U, 5 * _U, 30 * _U, 30 * _U, 8 * _U, 4 * _U, 4 * _U, 2 * _U], 0.80, 290.0),
    "L9": ([0.5 * _U, 30 * _U, 40 * _U, 5 * _U, 1 * _U, 0.2 * _U, 0.1 * _U, 0.1 * _U], 0.60, 288.0),
    "K4": ([0.1 * _U, 40 * _U, 10 * _U, 2 * _U, 0.5 * _U, 0.0, 0.1 * _U, 0.1 * _U], 0.55, 295.0),
}


def _arrays(cases: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wi = np.array([c[0] for c in cases.values()], dtype=np.float64)
    rh = np.array([c[1] for c in cases.values()], dtype=np.float64)
    temp = np.array([c[2] for c in cases.values()], dtype=np.float64)
    return wi, rh, temp


def _volatile_cl(wi: np.ndarray, res) -> float:
    """Particle Cl- above Cl_fix (TINY at CALCP13's lower limit)."""
    return float(res.aerliq[3]) - float(_cmaq_p13_prealloc(jnp.asarray(wi)).cl_fix)


def _load_golden_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_iso_golden", REPO_ROOT / "tools" / "parity" / "isorropia_forward_golden.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p13_compat_switch_defaults() -> None:
    """``p13`` defaults to ``'cmaq'`` everywhere; ``'exact'`` and ``cmaq_iso_compat=False`` stay available."""
    assert IsorropiaCompat().p13 == "cmaq"
    assert as_isorropia_compat(True).p13 == "cmaq"
    assert as_isorropia_compat(False).p13 == "exact"
    assert isorropia_compat_from_config().p13 == "cmaq"
    assert isorropia_compat_from_config(isorropia_p13="exact").p13 == "exact"
    assert isorropia_compat_from_config(isorropia_p13=" CMAQ ").p13 == "cmaq"
    with pytest.raises(ValueError, match="isorropia_p13"):
        isorropia_compat_from_config(isorropia_p13="fortran")
    with pytest.raises(ValueError, match="isorropia_p13"):
        isorropia_forward(jnp.ones(8) * 1e-9, 0.8, 290.0, p13="bogus")
    assert _resolve_fwd_compat(True) == (True, True, True)
    assert _resolve_fwd_compat(False) == (False, False)
    assert _resolve_fwd_compat(True, "exact", "exact") == (True, False)
    assert _resolve_fwd_compat(True, None, "exact") == (True, True)
    assert _resolve_fwd_compat(True, None, "cmaq") == (True, True, True)

    wi, rh, t = _P13_CASES["lower_limit"]
    args = (jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(t))
    r_true = isorropia_forward(*args, cmaq_iso_compat=True)
    r_exact = isorropia_forward(*args, cmaq_iso_compat=True, p13="exact")
    r_cmaq = isorropia_forward(*args, cmaq_iso_compat=True, p13="cmaq")
    np.testing.assert_array_equal(np.asarray(r_true.aerliq), np.asarray(r_cmaq.aerliq))
    # In this lower-limit cell CALCP13 holds far more nitrate in the particle than exact equilibrium.
    assert float(r_cmaq.aerliq[6]) > 1.3 * float(r_exact.aerliq[6])


def test_p13_exact_bit_identical_to_golden() -> None:
    """With ``p13='exact'``, values and derivatives are bit-identical to e633db5.

    ``tests/data/isorropia_forward_e633db5.npz`` was written by
    ``tools/parity/isorropia_forward_golden.py`` from commit e633db5 on CPU (float64).
    """
    if jax.default_backend() != "cpu":
        pytest.skip("golden values were written on CPU")
    gold = np.load(REPO_ROOT / "tests" / "data" / "isorropia_forward_e633db5.npz")
    mod = _load_golden_module()
    wi, rh, temp = gold["wi"], gold["rh"], gold["temp"]
    assert set(gold["names"]) >= {"O7", "M8", "L9", "K4", "P13_interior", "P13_lowerlim"}
    for kw in ({"p13": "exact"}, {"p13": "exact", "sulfate_poor": None}):
        out = mod.compute(wi, rh, temp, **kw)
        for key, val in out.items():
            np.testing.assert_array_equal(val, gold[key], err_msg=f"{key} with {kw}")


def test_p13_cmaq_leaves_other_cases_bit_identical() -> None:
    """With ``p13='cmaq'``, non-P13 cells are bit-identical to exact (values and derivatives),
    including inside a batch that also contains P13 cells."""
    wi_n, rh_n, t_n = _arrays(_NON_P13_CASES)
    for w in wi_n:
        assert not bool(_cmaq_p13_prealloc(jnp.asarray(w)).is_p13)
    mod = _load_golden_module()
    out_e = mod.compute(wi_n, rh_n, t_n, p13="exact")
    out_c = mod.compute(wi_n, rh_n, t_n, p13="cmaq")
    for key in out_e:
        np.testing.assert_array_equal(out_c[key], out_e[key], err_msg=key)

    # Mixed batch: non-P13 rows unchanged, P13 rows changed.
    wi_p, rh_p, t_p = _arrays(_P13_CASES)
    wi_m = np.concatenate([wi_n, wi_p]); rh_m = np.concatenate([rh_n, rh_p]); t_m = np.concatenate([t_n, t_p])
    args = (jnp.asarray(wi_m), jnp.asarray(rh_m), jnp.asarray(t_m))
    r_e = isorropia_forward(*args, p13="exact")
    r_c = isorropia_forward(*args, p13="cmaq")
    n = len(wi_n)
    for f in ("aerliq", "gas", "water", "gama", "ph"):
        np.testing.assert_array_equal(np.asarray(getattr(r_c, f))[:n], np.asarray(getattr(r_e, f))[:n], err_msg=f)

    def obj(w, mode):
        r = isorropia_forward(w, jnp.asarray(rh_m), jnp.asarray(t_m), p13=mode)
        return jnp.sum(1e9 * (r.aerliq[:, 6] + r.aerliq[:, 2] + r.gas[:, 2]))

    g_e = np.asarray(jax.grad(lambda w: obj(w, "exact"))(jnp.asarray(wi_m)))
    g_c = np.asarray(jax.grad(lambda w: obj(w, "cmaq"))(jnp.asarray(wi_m)))
    np.testing.assert_array_equal(g_c[:n], g_e[:n])
    assert not np.array_equal(g_c[n:], g_e[n:])


def test_p13_cmaq_fortran_parity(fortran_iso_bin: Path) -> None:
    """``p13='cmaq'`` matches converged CMAQ v6.0 ``CALCP13`` (tight Fortran tolerances)."""
    names = list(_P13_CASES)
    wi, rh, temp = _arrays(_P13_CASES)
    f_outs = run_fortran_isorropia(
        fortran_iso_bin,
        [(w, r, t, 0.0) for w, r, t in zip(wi, rh, temp)],
        iacalc=0, nsweep=50, maxit=500, eps=1.0e-10, epsact=1.0e-6,
    )
    res_b = isorropia_forward(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp), p13="cmaq")
    res_e = isorropia_forward(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp), p13="exact")
    n_interior = n_lower = 0
    for k, name in enumerate(names):
        fo = f_outs[k]
        r1 = isorropia_forward(jnp.asarray(wi[k]), jnp.asarray(rh[k]), jnp.asarray(temp[k]), p13="cmaq")
        assert bool(_cmaq_p13_prealloc(jnp.asarray(wi[k])).is_p13), name
        assert float(r1.residual_norm) < 1e-10, name
        # single-cell (lax.cond) path == batched path
        np.testing.assert_allclose(np.asarray(r1.aerliq), np.asarray(res_b.aerliq[k]), rtol=1e-10, atol=1e-25)
        for j, label in ((6, "NO3-"), (2, "NH4+"), (3, "Cl-")):
            np.testing.assert_allclose(float(r1.aerliq[j]), fo.aerliq[j], rtol=1e-3, atol=1e-18, err_msg=f"{name} {label}")
        np.testing.assert_allclose(np.asarray(r1.gas), fo.gas, rtol=1e-3, atol=1e-16, err_msg=f"{name} gas")
        np.testing.assert_allclose(float(r1.water), fo.water, rtol=1e-3, err_msg=f"{name} water")
        vcl = _volatile_cl(wi[k], r1)
        if vcl < 1e-18:
            n_lower += 1
            # At the lower limit exact equilibrium differs from CALCP13 by >5% in particle NO3.
            assert abs(float(res_e.aerliq[k, 6]) / fo.aerliq[6] - 1.0) > 0.05, name
        else:
            n_interior += 1
    assert n_lower >= 3 and n_interior >= 4, (n_lower, n_interior)


def test_p13_cmaq_clip_order_when_chi6_is_zero() -> None:
    """With ``chi6 = 0`` the upper limit ``chi6 - TINY`` is below ``TINY``: psi6 must be TINY."""
    wi, rh, temp = _P13_CASES["chi6_zero"]
    pre = _cmaq_p13_prealloc(jnp.asarray(wi))
    assert float(pre.chi6) == 0.0 and float(pre.cl_fix) > 0.0
    # jnp.clip would return the (negative) upper limit here
    assert float(jnp.clip(1e-9, 1e-20, float(pre.chi6) - 1e-20)) < 0.0
    for y in (-40.0, -28.0, -20.0):
        psi4, psi5, psi6, u = _p13_cmaq_partition(
            jnp.asarray(y), pre, jnp.log(1e-9), jnp.asarray(30.0), jnp.asarray(20.0), jnp.asarray(19.0)
        )
        assert float(psi6) == 1e-20
        assert 0.0 <= float(psi5) <= float(pre.chi5) and np.isfinite(float(psi5))
        assert 0.0 <= float(psi4) <= float(pre.chi4)
        # psi4 = s - u, so this identity holds to rounding only
        np.testing.assert_allclose(float(psi5 + psi6 - psi4), float(u), rtol=1e-10, atol=1e-30)
    # Full solve: particle Cl equals Cl_fix (no volatile chloride), gas HCl is zero.
    r = isorropia_forward(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp), p13="cmaq")
    assert _volatile_cl(np.asarray(wi), r) == pytest.approx(1e-20, abs=1e-22)
    assert float(r.gas[2]) == 0.0


def test_p13_cmaq_floor_inside_path_only() -> None:
    """NH4 and Cl floors (1e-10, ISRP4F) apply in the P13 CMAQ path but not to the regime test."""
    pre = _cmaq_p13_prealloc(jnp.asarray(_P13_CASES["cl_zero"][0]))
    assert bool(pre.is_p13)
    assert float(pre.chi6 + pre.cl_fix) == 1e-10
    w0 = [0.0, 5 * _U, 0.0, 40 * _U, 0.0, 12 * _U, 0.0, 0.0]  # NH4 = Cl = 0
    pre0 = _cmaq_p13_prealloc(jnp.asarray(w0))
    assert bool(pre0.is_p13) and float(pre0.chi4) == 1e-10
    # Exact mode and non-P13 cells see no floor: exact gas NH3 + particle NH4 stays 0.
    r_e = isorropia_forward(jnp.asarray(w0), jnp.asarray(0.8), jnp.asarray(290.0), p13="exact")
    assert float(r_e.gas[0]) + float(r_e.aerliq[2]) == 0.0
    r_c = isorropia_forward(jnp.asarray(w0), jnp.asarray(0.8), jnp.asarray(290.0), p13="cmaq")
    np.testing.assert_allclose(float(r_c.gas[0]) + float(r_c.aerliq[2]), 1e-10, rtol=1e-12)


def _p13_ad_objective(theta, mode="cmaq"):
    r = isorropia_forward(theta[:8], theta[8], theta[9], p13=mode)
    return (
        1.0e9 * (r.aerliq[6] + 2.0 * r.aerliq[2] + 3.0 * r.aerliq[3] + r.gas[0] + r.gas[1] + r.water)
        + 0.1 * r.ph
    )


@pytest.mark.parametrize("name", ["interior", "lower_limit"])
def test_p13_cmaq_ad_matches_central_differences(name: str) -> None:
    """JVP, VJP and HVP vs central differences in an interior-root and a lower-limit cell.

    Directions and steps keep every perturbed point on the same side of the psi6 limit,
    where the derivative is continuous. RH is moved off the 0.01 grid of the ZSR PCHIP
    tables: at a knot the second derivative jumps (in exact mode too), so central
    differences average two one-sided values.
    """
    wi, rh, temp = _P13_CASES[name]
    rh = rh + 0.0037
    theta = jnp.asarray(list(wi) + [rh, temp], dtype=jnp.float64)
    r0 = isorropia_forward(theta[:8], theta[8], theta[9], p13="cmaq")
    vcl0 = _volatile_cl(np.asarray(wi), r0)
    assert (vcl0 > 1e-11) if name == "interior" else (vcl0 < 1e-18)

    f = jax.jit(_p13_ad_objective)
    g = jax.jit(jax.grad(_p13_ad_objective))
    rng = np.random.default_rng(13)
    scale = np.concatenate([np.maximum(np.asarray(wi), 1e-9), [0.01, 1.0]])
    for _ in range(3):
        v = jnp.asarray(rng.uniform(-1, 1, 10) * scale)
        eps = 1e-4
        for s in (-1.0, 1.0):  # same side of the limit at both ends
            r_s = isorropia_forward(*(lambda th: (th[:8], th[8], th[9]))(theta + s * eps * v), p13="cmaq")
            assert (_volatile_cl(np.asarray(theta + s * eps * v)[:8], r_s) > 1e-11) == (name == "interior")
        fd = (float(f(theta + eps * v)) - float(f(theta - eps * v))) / (2 * eps)
        _, jvp = jax.jvp(_p13_ad_objective, (theta,), (v,))
        vjp = float(jnp.dot(g(theta), v))
        np.testing.assert_allclose(float(jvp), fd, rtol=2e-5, atol=1e-9)
        np.testing.assert_allclose(vjp, fd, rtol=2e-5, atol=1e-9)
        fd_g = (np.asarray(g(theta + eps * v)) - np.asarray(g(theta - eps * v))) / (2 * eps)
        _, hvp = jax.jvp(g, (theta,), (v,))
        np.testing.assert_allclose(np.asarray(hvp) * scale, fd_g * scale, rtol=2e-3, atol=1e-6 * np.max(np.abs(fd_g * scale)))


def test_p13_cmaq_derivatives_finite_with_zero_components() -> None:
    """No NaN or Inf in values, gradients or HVPs with zero Na, Cl, Ca, K or Mg (P13 cells)."""
    cells = [
        [0.0, 5 * _U, 40 * _U, 40 * _U, 12 * _U, 9 * _U, 1 * _U, 3 * _U],   # Na = 0
        [2 * _U, 5 * _U, 40 * _U, 40 * _U, 0.0, 9 * _U, 1 * _U, 3 * _U],   # Cl = 0
        [2 * _U, 5 * _U, 40 * _U, 40 * _U, 6 * _U, 0.0, 8 * _U, 4 * _U],   # Ca = 0
        [2 * _U, 5 * _U, 40 * _U, 40 * _U, 6 * _U, 9 * _U, 0.0, 3 * _U],   # K = 0
        [2 * _U, 5 * _U, 40 * _U, 40 * _U, 6 * _U, 12 * _U, 1 * _U, 0.0],  # Mg = 0
        [0.0, 5 * _U, 0.0, 40 * _U, 0.0, 12 * _U, 0.0, 0.0],               # Na = NH4 = Cl = K = Mg = 0
    ]
    g = jax.jit(jax.grad(_p13_ad_objective))
    for w in cells:
        assert bool(_cmaq_p13_prealloc(jnp.asarray(w)).is_p13), w
        theta = jnp.asarray(w + [0.8, 290.0], dtype=jnp.float64)
        r = isorropia_forward(theta[:8], theta[8], theta[9], p13="cmaq")
        for leaf in jax.tree_util.tree_leaves(r):
            assert np.all(np.isfinite(np.asarray(leaf))), w
        gr = np.asarray(g(theta))
        _, hv = jax.jvp(g, (theta,), (jnp.ones_like(theta) * jnp.asarray([1e-9] * 8 + [0.01, 1.0]),))
        assert np.all(np.isfinite(gr)) and np.all(np.isfinite(np.asarray(hv))), w


def test_p13_mixed_rescue_batch_uses_p13_equations(monkeypatch) -> None:
    """A mixed rescue batch containing P13 and non-P13 cells uses CALCP13 on the P13 cells only."""
    from cmaq_jax import isorropia as iso

    wi_n, rh_n, t_n = _arrays(_NON_P13_CASES)
    wi_p, rh_p, t_p = _arrays(_P13_CASES)
    wi_m = np.concatenate([wi_n, wi_p])
    rh_m = np.concatenate([rh_n, rh_p])
    t_m = np.concatenate([t_n, t_p])
    n_non = len(wi_n)
    theta_m = jnp.concatenate(
        [jnp.asarray(wi_m), jnp.asarray(rh_m)[:, None], jnp.asarray(t_m)[:, None]], axis=-1
    )

    # 1. Direct _fwd_rescue_batch call with deliberately unconverged Pass-1 seeds (res1=1.0).
    x_bad = jnp.tile(jnp.array([-15.0, -25.0, 0.5, -0.5, 0.5, -0.5, 0.5], dtype=jnp.float64), (len(wi_m), 1))
    res_bad = jnp.ones((len(wi_m),), dtype=jnp.float64)
    x_resc_cmaq = iso._fwd_rescue_batch(theta_m, x_bad, res_bad, cmaq_iso_compat=(True, True, True))
    x_resc_exact = iso._fwd_rescue_batch(theta_m, x_bad, res_bad, cmaq_iso_compat=(True, True))

    # Residual under the P13 equations must vanish for all rescued cells.
    res_cmaq = np.asarray(
        jax.vmap(lambda x, th: jnp.max(jnp.abs(iso._fwd_residual(x, th, cmaq_iso_compat=(True, True, True)))))(
            x_resc_cmaq, theta_m
        )
    )
    assert np.all(res_cmaq < 1e-10), res_cmaq

    # Non-P13 cells in the mixed rescue batch must match exact-mode rescue bit-for-bit.
    np.testing.assert_array_equal(np.asarray(x_resc_cmaq[:n_non]), np.asarray(x_resc_exact[:n_non]))

    # P13 cells in the mixed rescue batch must match single-cell p13='cmaq' and differ from exact.
    out_resc_cmaq = jax.vmap(
        lambda x, th: iso._fwd_postprocess_single(x, th, cmaq_iso_compat=(True, True, True))
    )(x_resc_cmaq, theta_m)
    out_ref_cmaq = isorropia_forward(jnp.asarray(wi_m), jnp.asarray(rh_m), jnp.asarray(t_m), p13="cmaq")
    out_ref_exact = isorropia_forward(jnp.asarray(wi_m), jnp.asarray(rh_m), jnp.asarray(t_m), p13="exact")
    np.testing.assert_allclose(
        np.asarray(out_resc_cmaq.aerliq[n_non:]),
        np.asarray(out_ref_cmaq.aerliq[n_non:]),
        rtol=1e-10,
        atol=1e-22,
    )
    # Lower-limit P13 cell must clearly differ from exact equilibrium.
    ll_idx = n_non + list(_P13_CASES).index("lower_limit")
    assert float(out_resc_cmaq.aerliq[ll_idx, 6]) > 1.3 * float(out_ref_exact.aerliq[ll_idx, 6])

    # 2. End-to-end isorropia_forward with Pass 1 forced to miss so _packed_rescue_batch runs.
    orig_pass1 = iso._fwd_pass1_single
    orig_rescue_batch = iso._fwd_rescue_batch
    rescue_seen: list[tuple] = []

    def _forced_miss_pass1(th, *, cmaq_iso_compat=False):
        x1, _ = orig_pass1(th, cmaq_iso_compat=cmaq_iso_compat)
        return x1, jnp.asarray(1.0, dtype=jnp.float64)

    def _recording_rescue(th, x1, r1, *, cmaq_iso_compat=False):
        rescue_seen.append(cmaq_iso_compat)
        return orig_rescue_batch(th, x1, r1, cmaq_iso_compat=cmaq_iso_compat)

    monkeypatch.setattr(iso, "_fwd_pass1_single", _forced_miss_pass1)
    monkeypatch.setattr(iso, "_fwd_rescue_batch", _recording_rescue)
    jax.clear_caches()
    try:
        out_e2e = isorropia_forward(jnp.asarray(wi_m), jnp.asarray(rh_m), jnp.asarray(t_m), p13="cmaq")
        out_e2e_exact = isorropia_forward(jnp.asarray(wi_m), jnp.asarray(rh_m), jnp.asarray(t_m), p13="exact")
        assert (True, True, True) in rescue_seen and (True, True) in rescue_seen, rescue_seen
        assert np.all(np.asarray(out_e2e.residual_norm) < 1e-10)
        # Non-P13 cells in the forced mixed rescue batch stay bit-identical to exact mode.
        np.testing.assert_array_equal(
            np.asarray(out_e2e.aerliq[:n_non]), np.asarray(out_e2e_exact.aerliq[:n_non])
        )
        np.testing.assert_array_equal(
            np.asarray(out_e2e.gas[:n_non]), np.asarray(out_e2e_exact.gas[:n_non])
        )
        # P13 cells in the forced mixed rescue batch match CALCP13 reference and differ from exact.
        np.testing.assert_allclose(
            np.asarray(out_e2e.aerliq[n_non:]), np.asarray(out_ref_cmaq.aerliq[n_non:]), rtol=1e-10, atol=1e-22
        )
        np.testing.assert_allclose(
            np.asarray(out_e2e.gas[n_non:]), np.asarray(out_ref_cmaq.gas[n_non:]), rtol=1e-10, atol=1e-22
        )
        assert float(out_e2e.aerliq[ll_idx, 6]) > 1.3 * float(out_e2e_exact.aerliq[ll_idx, 6])
    finally:
        jax.clear_caches()


def test_forward_checkpoint_reuse_refuses_p13_mismatch(tmp_path: Path) -> None:
    """Reusing forward checkpoints with a different isorropia_p13 (absent key == 'exact') is refused."""
    import json
    from cmaq_jax.driver_3d import _validate_checkpoint_meta

    meta_path = tmp_path / "checkpoint_meta.json"

    # Legacy checkpoint without isorropia_p13 key counts as 'exact'.
    meta_path.write_text(json.dumps({"n_hours": 1, "enable_sfc_hono": True}), encoding="utf-8")
    _validate_checkpoint_meta(
        meta_path, {"enable_sfc_hono": True, "isorropia_p13": "exact"}, n_hours=1, label="reuse_forward_dir"
    )
    with pytest.raises(ValueError, match="isorropia_p13"):
        _validate_checkpoint_meta(
            meta_path, {"enable_sfc_hono": True, "isorropia_p13": "cmaq"}, n_hours=1, label="reuse_forward_dir"
        )

    # Explicit 'cmaq' checkpoint refused when current is 'exact', accepted when current is 'cmaq'.
    meta_path.write_text(json.dumps({"n_hours": 1, "isorropia_p13": "cmaq"}), encoding="utf-8")
    _validate_checkpoint_meta(
        meta_path, {"isorropia_p13": "cmaq"}, n_hours=1, label="reuse_forward_dir"
    )
    with pytest.raises(ValueError, match="isorropia_p13"):
        _validate_checkpoint_meta(
            meta_path, {"isorropia_p13": "exact"}, n_hours=1, label="reuse_forward_dir"
        )
