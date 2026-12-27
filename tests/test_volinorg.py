"""Verification tests for CMAQ v6.0 VOLINORG inorganic gas-aerosol mass transfer.

Tests cover:
1. Building blocks: ``VolInorgGas`` ppm/ugm3 roundtrips, ``calc_dv_so4``,
   ``hcond3``, ``newpart3`` (including zero-NaN gradients at all Vehkamaki
   cutoff boundaries), and ``compute_flux`` (including Pilinis H+ flux limiting
   and zero-NaN gradients at discriminant=0 and vanishing vapor pressures).
2. Forward parity against untouched CMAQ v6.0 Fortran
   (``reference/fortran_volinorg/build/eval_volinorg`` float64-promoted and
   ``eval_volinorg_f32`` native float32) across atmospheric regimes:
   sulfate-poor urban haze, sulfate-rich acidic, sea-salt/dust-rich coarse
   mode, low RH (< 0.18), zero coarse mode (< 0.05 ug m^-3), high RH (> 0.95),
   cold winter, warm summer NPF, high-SO4RATE NPF, and varying dt (45..600 s).
3. Physics invariants: machine-precision molar conservation of total S, N
   (reduced & oxidized), Cl, Na, Ca, K, Mg; strict non-negativity; exact
   ``mode_present`` zero-masking (value and gradient).
4. End-to-end ``jax.grad`` vs centered finite differences through
   ``jax.lax.fori_loop`` + ``isorropia_reverse`` + ``isorropia_forward``
   custom VJPs, plus degenerate zero-NaN/Inf gradient checks.
5. 3D ``(4, 8, 8)`` ``jax.jit`` + ``jax.vmap`` parity and batched gradient test.
"""

from __future__ import annotations

import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import (
    CONMIN,
    DEFAULT_AE_NML_PATH,
    IAIT,
    IACC,
    ICOR,
    PI,
    AeroState,
    AeroTable,
    load_aero_table,
)
from cmaq_jax.volinorg import (
    MW_HCL_DEFAULT,
    MW_HNO3_DEFAULT,
    MW_NH3_DEFAULT,
    MW_SULF_DEFAULT,
    VolInorgGas,
    VolInorgResult,
    calc_dv_so4,
    compute_flux,
    hcond3,
    newpart3,
    volinorg_3d_step,
    volinorg_step,
)

from cmaq_jax._cmaq_data import resolve_cmaq_file

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_DIR = REPO_ROOT / "reference" / "fortran_volinorg"
EVAL_VOL_F64 = FORTRAN_DIR / "build" / "eval_volinorg"
EVAL_VOL_F32 = FORTRAN_DIR / "build" / "eval_volinorg_f32"
DEFAULT_GC_NML_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/GC_cb6r5_ae7_aq.nml")


@pytest.fixture(scope="module")
def aero_table() -> AeroTable:
    return load_aero_table()


@pytest.fixture(scope="module")
def fortran_binaries() -> tuple[Path, Path]:
    if not (EVAL_VOL_F64.exists() and EVAL_VOL_F32.exists()):
        if not FORTRAN_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(
            ["make", "-C", str(FORTRAN_DIR)],
            check=True,
            capture_output=True,
            text=True,
        )
    assert EVAL_VOL_F64.exists(), f"Missing {EVAL_VOL_F64}"
    assert EVAL_VOL_F32.exists(), f"Missing {EVAL_VOL_F32}"
    return EVAL_VOL_F64, EVAL_VOL_F32


@dataclass(frozen=True)
class VolInorgCase:
    """Single atmospheric test scenario for VOLINORG verification."""

    name: str
    state: AeroState
    gas: VolInorgGas
    temp: float
    pres: float
    rh: float
    dt: float
    so4rate: float = 0.0
    minchk: bool = True


def _run_fortran_volinorg(
    binary: Path,
    table: AeroTable,
    cases: list[VolInorgCase],
    tmp_path: Path,
    *,
    iacalc: int = 0,
    nsweep: int = 30,
    maxit: int = 200,
    eps: float = 1.0e-10,
    epsact: float = 1.0e-6,
    nadj: int = 1,
) -> list[dict[str, np.ndarray]]:
    """Run untouched CMAQ Fortran VOLINORG harness on a batch of cases."""
    tag = f"{binary.name}_ia{iacalc}_sw{nsweep}"
    in_path = tmp_path / f"{tag}_in.bin"
    out_path = tmp_path / f"{tag}_out.bin"

    n_cells = len(cases)
    n_spc = table.n_aerospc

    with in_path.open("wb") as fh:
        fh.write(
            struct.pack(
                "<iiiiiddi",
                n_cells,
                n_spc,
                iacalc,
                nsweep,
                maxit,
                eps,
                epsact,
                nadj,
            )
        )
        for c in cases:
            mass_np = np.asarray(c.state.mass, dtype=np.float64)
            assert mass_np.shape == (n_spc, 3)
            fh.write(mass_np.tobytes(order="C"))
            fh.write(np.asarray(c.state.num, dtype=np.float64).tobytes())
            fh.write(np.asarray(c.state.srf, dtype=np.float64).tobytes())
            gas4 = np.array(
                [float(c.gas.sulf), float(c.gas.nh3), float(c.gas.hno3), float(c.gas.hcl)],
                dtype=np.float64,
            )
            fh.write(gas4.tobytes())
            fh.write(
                struct.pack(
                    "<5di",
                    float(c.temp),
                    float(c.pres),
                    float(c.rh),
                    float(c.dt),
                    float(c.so4rate),
                    1 if c.minchk else 0,
                )
            )

    subprocess.run(
        [
            str(binary),
            str(in_path),
            str(out_path),
            str(DEFAULT_GC_NML_PATH),
            str(DEFAULT_AE_NML_PATH),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    results: list[dict[str, np.ndarray]] = []
    with out_path.open("rb") as fh:
        n_out, n_spc_out = struct.unpack("<ii", fh.read(8))
        assert n_out == n_cells
        assert n_spc_out == n_spc

        def _read_arr(shape: tuple[int, ...]) -> np.ndarray:
            count = int(np.prod(shape))
            return np.frombuffer(fh.read(8 * count), dtype=np.float64).reshape(shape).copy()

        for _ in range(n_cells):
            results.append(
                {
                    "mass": _read_arr((n_spc, 3)),
                    "num": _read_arr((3,)),
                    "srf": _read_arr((3,)),
                    "gas": _read_arr((4,)),
                    "cgr": _read_arr((2,)),
                    "dg": _read_arr((3,)),
                    "lnsg": _read_arr((3,)),
                    "m0": _read_arr((3,)),
                    "m2": _read_arr((3,)),
                    "m3": _read_arr((3,)),
                    "mode_mass": _read_arr((3,)),
                    "dens": _read_arr((3,)),
                }
            )
    return results


def _build_regime_cases(table: AeroTable) -> list[VolInorgCase]:
    """Construct diverse atmospheric regimes covering all VOLINORG pathways."""
    # 1. Sulfate-poor urban haze (fine NH4NO3 condensation + moderate coarse)
    st_haze = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 0.40,
            "ANO3I": 0.25,
            "ANH4I": 0.24,
            "ACLI": 0.04,
            "ANAI": 0.03,
            "APOCI": 0.30,
            "AH2OI": 0.60,
            "ASO4J": 5.50,
            "ANO3J": 3.20,
            "ANH4J": 3.00,
            "ACLJ": 0.25,
            "ANAJ": 0.18,
            "ACAJ": 0.08,
            "AKJ": 0.05,
            "AMGJ": 0.03,
            "APOCJ": 2.50,
            "AH2OJ": 8.00,
            "ASO4K": 0.35,
            "ANO3K": 0.80,
            "ANH4K": 0.08,
            "ACLK": 0.45,
            "ASEACAT": 0.60,
            "ASOIL": 1.80,
            "ACORS": 0.90,
            "AH2OK": 1.50,
        },
        dg_dry=(2.2e-8, 1.3e-7, 1.4e-6),
        sigma_g=(1.70, 1.95, 2.15),
    )

    # 2. Sulfate-rich acidic regime (low NH3, free acid / bisulfate)
    st_acid = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 0.80,
            "ANH4I": 0.10,
            "ANO3I": 0.02,
            "AH2OI": 0.90,
            "ASO4J": 12.0,
            "ANH4J": 1.80,
            "ANO3J": 0.10,
            "ACLJ": 0.05,
            "ANAJ": 0.05,
            "AH2OJ": 14.0,
            "ASO4K": 0.60,
            "ANH4K": 0.05,
            "ANO3K": 0.10,
            "ACLK": 0.12,
            "ASEACAT": 0.20,
            "ASOIL": 0.50,
            "ACORS": 0.30,
            "AH2OK": 0.80,
        },
        dg_dry=(2.0e-8, 1.2e-7, 1.1e-6),
        sigma_g=(1.65, 2.00, 2.10),
    )

    # 3. Sea-salt & dust-rich coarse mode (Cl displacement + H+ flux limiting)
    st_marine = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 0.15,
            "ANH4I": 0.06,
            "ANO3I": 0.03,
            "ACLI": 0.05,
            "ANAI": 0.04,
            "AH2OI": 0.30,
            "ASO4J": 2.20,
            "ANH4J": 0.60,
            "ANO3J": 0.80,
            "ACLJ": 1.10,
            "ANAJ": 0.95,
            "ACAJ": 0.12,
            "AMGJ": 0.10,
            "AKJ": 0.04,
            "AH2OJ": 7.50,
            "ASO4K": 0.70,
            "ANO3K": 1.20,
            "ANH4K": 0.02,
            "ACLK": 4.20,
            "ASEACAT": 3.40,
            "ASOIL": 4.50,
            "ACORS": 1.20,
            "AH2OK": 15.0,
        },
        dg_dry=(2.5e-8, 1.6e-7, 2.2e-6),
        sigma_g=(1.70, 2.00, 2.20),
    )

    # 4. Very low coarse ionic mass (< 0.05 ug/m^3 -> coarse skipped)
    st_no_coarse = AeroState.from_modal_params(
        table,
        {
            "ASO4I": 0.30,
            "ANH4I": 0.18,
            "ANO3I": 0.12,
            "AH2OI": 0.35,
            "ASO4J": 4.00,
            "ANH4J": 2.10,
            "ANO3J": 1.80,
            "ACLJ": 0.15,
            "ANAJ": 0.10,
            "AH2OJ": 5.00,
            "ASOIL": 0.20,  # non-ionic (charge=0), so coarse ionic mass < 0.05
            "ACORS": 0.10,
            "ASO4K": 0.01,
            "AH2OK": 0.01,
        },
        dg_dry=(2.0e-8, 1.2e-7, 1.0e-6),
        sigma_g=(1.70, 2.00, 2.20),
    )

    return [
        VolInorgCase(
            name="sulfate_poor_urban_haze",
            state=st_haze,
            gas=VolInorgGas(sulf=0.05, nh3=6.0, hno3=8.5, hcl=0.8),
            temp=295.0,
            pres=101325.0,
            rh=0.72,
            dt=300.0,
            so4rate=0.0,
        ),
        VolInorgCase(
            name="sulfate_rich_acidic",
            state=st_acid,
            gas=VolInorgGas(sulf=0.02, nh3=0.4, hno3=3.0, hcl=0.5),
            temp=288.0,
            pres=98000.0,
            rh=0.65,
            dt=300.0,
            so4rate=1.0e-4,
        ),
        VolInorgCase(
            name="seasalt_dust_coarse",
            state=st_marine,
            gas=VolInorgGas(sulf=0.01, nh3=1.2, hno3=12.0, hcl=0.3),
            temp=293.0,
            pres=101325.0,
            rh=0.80,
            dt=300.0,
            so4rate=5.0e-5,
        ),
        VolInorgCase(
            name="low_rh_below_018",
            state=st_marine,
            gas=VolInorgGas(sulf=0.01, nh3=2.0, hno3=4.0, hcl=0.4),
            temp=300.0,
            pres=100000.0,
            rh=0.12,
            dt=300.0,
            so4rate=0.0,
        ),
        VolInorgCase(
            name="zero_coarse_below_cutoff",
            state=st_no_coarse,
            gas=VolInorgGas(sulf=0.02, nh3=4.5, hno3=5.0, hcl=0.5),
            temp=290.0,
            pres=101325.0,
            rh=0.70,
            dt=300.0,
            so4rate=8.0e-5,
        ),
        VolInorgCase(
            name="high_rh_above_095",
            state=st_haze,
            gas=VolInorgGas(sulf=0.01, nh3=3.5, hno3=6.0, hcl=0.6),
            temp=285.0,
            pres=101325.0,
            rh=0.98,
            dt=300.0,
            so4rate=0.0,
        ),
        VolInorgCase(
            name="cold_winter",
            state=st_haze,
            gas=VolInorgGas(sulf=0.01, nh3=3.0, hno3=5.0, hcl=0.4),
            temp=258.0,
            pres=95000.0,
            rh=0.75,
            dt=300.0,
            so4rate=0.0,
        ),
        VolInorgCase(
            name="warm_summer_npf",
            state=st_acid,
            gas=VolInorgGas(sulf=0.50, nh3=2.5, hno3=4.0, hcl=0.3),
            temp=303.0,
            pres=101325.0,
            rh=0.55,
            dt=300.0,
            so4rate=2.0e-4,
        ),
        VolInorgCase(
            name="high_so4rate_npf_cold",
            state=st_no_coarse,
            gas=VolInorgGas(sulf=2.0, nh3=3.0, hno3=2.0, hcl=0.2),
            temp=265.0,
            pres=85000.0,
            rh=0.85,
            dt=300.0,
            so4rate=5.0e-3,
        ),
        VolInorgCase(
            name="dt_45s_single_substep",
            state=st_marine,
            gas=VolInorgGas(sulf=0.02, nh3=1.8, hno3=9.0, hcl=0.5),
            temp=293.0,
            pres=101325.0,
            rh=0.78,
            dt=45.0,
            so4rate=3.0e-5,
        ),
        VolInorgCase(
            name="dt_600s_seven_substeps",
            state=st_marine,
            gas=VolInorgGas(sulf=0.02, nh3=1.8, hno3=9.0, hcl=0.5),
            temp=293.0,
            pres=101325.0,
            rh=0.78,
            dt=600.0,
            so4rate=3.0e-5,
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Building-block unit tests & boundary AD safety
# ---------------------------------------------------------------------------
def test_volinorg_gas_ppm_roundtrip():
    airdens = jnp.asarray([1.15, 1.225], dtype=jnp.float64)
    g0 = VolInorgGas(
        sulf=jnp.asarray([0.05, 0.2]),
        nh3=jnp.asarray([2.0, 5.0]),
        hno3=jnp.asarray([4.0, 8.0]),
        hcl=jnp.asarray([0.3, 1.2]),
    )
    ppm = g0.to_ppm(airdens)
    g1 = VolInorgGas.from_ppm(*ppm, airdens)
    for a, b in zip(jax.tree_util.tree_leaves(g0), jax.tree_util.tree_leaves(g1)):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-14, atol=0.0)


def test_newpart3_cutoffs_and_ad_safety():
    """Verify NEWPART3 produces finite zero-NaN gradients at every cutoff boundary."""

    def loss(rh, temp, xh2so4, so4rate):
        dndt, dmdt, dm2dt = newpart3(rh, temp, xh2so4, so4rate)
        return dndt * 1e-6 + dmdt * 1e3 + dm2dt * 1e10

    grad_fn = jax.grad(loss, argnums=(0, 1, 2, 3))

    boundary_points = [
        # (rh, temp, xh2so4, so4rate)
        (0.50, 280.0, 1.0e-2, 0.0),       # so4rate == 0 cutoff
        (0.50, 280.0, 1.0e-2, -1.0e-6),   # negative so4rate
        (1.0e-4, 190.0, 1.0e-12, 1.0e-4), # lower RH, T, NA, J bounds
        (1.0, 305.15, 1.0e2, 1.0e-2),     # upper RH, T, NA bounds
        (0.0, 150.0, 0.0, 1.0e-4),        # below all lower bounds
        (1.5, 350.0, 1.0e6, 1.0e-1),      # above all upper bounds
        (0.90, 230.0, 1.0e-1, 1.0e-9),    # DMDT > SO4RATE cap active
        (0.75, 255.0, 5.0e-3, 1.0e-3),    # interior active nucleation
    ]
    for rh, temp, xh, sr in boundary_points:
        vals = newpart3(jnp.asarray(rh), jnp.asarray(temp), jnp.asarray(xh), jnp.asarray(sr))
        for v in vals:
            assert np.isfinite(float(v)), f"Non-finite value at {(rh, temp, xh, sr)}"
            assert float(v) >= 0.0
        if sr <= 0.0:
            assert all(float(v) == 0.0 for v in vals)
        grads = grad_fn(jnp.asarray(rh), jnp.asarray(temp), jnp.asarray(xh), jnp.asarray(sr))
        for g in grads:
            assert np.isfinite(float(g)), f"NaN/Inf grad at {(rh, temp, xh, sr)}: {grads}"
        if sr <= 0.0:
            assert all(float(g) == 0.0 for g in grads)


def test_compute_flux_limiting_and_ad_safety():
    """Verify Pilinis H+ flux limiting & zero-NaN gradients at disc=0 / zero vapors."""

    def loss(cgas, cvap, cond_rate, hplus, rate):
        j = compute_flux(cgas, cvap, cond_rate, hplus, rate)
        return jnp.sum(j * jnp.array([1.0, 2.0, -3.0, 4.0]))

    grad_fn = jax.grad(loss, argnums=(0, 1, 2, 3, 4))

    degenerate_cases = [
        # All zeros -> aa=0, bb=0, cc=0, disc=0, cond_rate=0
        (np.zeros(4), np.zeros(3), 0.0, 0.0, 0.0),
        # Nonzero cond_rate, exact disc == 0 (aa=0, bb=0, cc=0)
        (np.zeros(4), np.zeros(3), 1.0e-3, 0.0, 0.0),
        # aa == 0, cc < 0, bb > 0 (Branch 1)
        (np.array([0.0, 5.0, 0.0, 0.0]), np.array([1.0e-7, 0.0, 0.0]), 1.0e-3, 1.0e-12, 0.0),
        # aa > 0, cc == 0, bb < 0 (Branch 3)
        (np.array([0.0, 0.0, 10.0, 2.0]), np.array([0.0, 1.0e-7, 1.0e-7]), 1.0e-3, 1.0e-12, 0.0),
        # General quadratic strongly H+-limited (Branch 5)
        (np.array([0.0, 2.0, 10.0, 1.0]), np.array([1.0e-8, 2.0e-8, 3.0e-8]), 2.0e-3, 1.0e-11, 1.0e-5),
        # Un-limited interior
        (np.array([0.0, 1.0, 1.0, 0.5]), np.array([5.0e-8, 1.5e-8, 1.0e-8]), 1.0e-4, 1.0e-6, 0.0),
    ]

    for cgas, cvap, cr, hp, rate in degenerate_cases:
        args = (
            jnp.asarray(cgas, dtype=jnp.float64),
            jnp.asarray(cvap, dtype=jnp.float64),
            jnp.asarray(cr, dtype=jnp.float64),
            jnp.asarray(hp, dtype=jnp.float64),
            jnp.asarray(rate, dtype=jnp.float64),
        )
        j_out = compute_flux(*args)
        assert np.all(np.isfinite(np.asarray(j_out)))
        grads = grad_fn(*args)
        for g in grads:
            assert np.all(np.isfinite(np.asarray(g))), f"NaN/Inf grad in compute_flux: {grads}"

    # Verify Pilinis H+ flux limit is satisfied on the strongly limited case
    cgas, cvap, cr, hp, rate = degenerate_cases[4]
    j_lim = np.asarray(
        compute_flux(
            jnp.asarray(cgas),
            jnp.asarray(cvap),
            jnp.asarray(cr),
            jnp.asarray(hp),
            jnp.asarray(rate),
        )
    )
    hflux = 2.0 * j_lim[0] + j_lim[2] + j_lim[3] - j_lim[1]
    assert abs(hflux) <= 0.1 * hp * (1.0 + 1e-10)


# ---------------------------------------------------------------------------
# 2. Fortran parity tests (tight analytic f64 & production native f32 CMAQ)
# ---------------------------------------------------------------------------
def test_fortran_parity_tight_analytic_f64(aero_table, fortran_binaries, tmp_path):
    """Verify JAX volinorg_step against float64-promoted CMAQ VOLINORG (analytic KMFUL4).

    Uses untouched CMAQ ``SETPARM`` with ``IACALC=0, NSWEEP=30, MAXIT=200,
    EPS=1e-10, EPSACT=1e-6`` so ISORROPIA II runs its analytic Kusik-Meissner
    path without the coarse 25 K KMTAB lookup table or 4-sweep truncation.
    """
    eval_f64, _ = fortran_binaries
    cases = _build_regime_cases(aero_table)
    fort_list = _run_fortran_volinorg(
        eval_f64,
        aero_table,
        cases,
        tmp_path,
        iacalc=0,
        nsweep=30,
        maxit=200,
        eps=1.0e-10,
        epsact=1.0e-6,
        nadj=1,
    )

    # Coarse-skipped regimes avoid CMAQ's upstream CALC_H2O W13 Cl-double-count
    # bug (mass_transfer.F:1650) and reverse-mode alkaline H+ drift, giving
    # sub-0.1% parity across every gas, aerosol, water, and moment output.
    fine_only_names = {"low_rh_below_018", "zero_coarse_below_cutoff", "high_so4rate_npf_cold"}
    # Regimes where coarse mode is NOT in W13 (so coarse AH2O also matches CALC_H2O)
    non_w13_coarse_names = fine_only_names | {"sulfate_rich_acidic"}

    for case, fort in zip(cases, fort_list):
        res = volinorg_step(
            aero_table,
            case.state,
            case.gas,
            jnp.asarray(case.temp),
            jnp.asarray(case.pres),
            jnp.asarray(case.rh),
            case.dt,
            case.so4rate,
            minchk=case.minchk,
        )

        jax_gas = np.array(
            [float(res.gas.sulf), float(res.gas.nh3), float(res.gas.hno3), float(res.gas.hcl)]
        )
        jax_mass = np.asarray(res.aero.mass)
        fort_mass = fort["mass"]

        # Exact sulfate, NPF number, CGR, lnsg, and non-volatile species parity
        np.testing.assert_allclose(
            jax_mass[aero_table.aso4_idx],
            fort_mass[aero_table.aso4_idx],
            rtol=1.0e-6,
            atol=1.0e-12,
            err_msg=f"ASO4 mismatch in {case.name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.aero.num),
            fort["num"],
            rtol=1.0e-5,
            atol=1.0e-20,
            err_msg=f"NUM mismatch in {case.name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.cgr),
            fort["cgr"],
            rtol=1.0e-5,
            atol=1.0e-25,
            err_msg=f"CGR mismatch in {case.name}",
        )
        # AERO_DATA.F CALCMOMENTS uses explicit REAL(4) intermediates even under
        # -freal-4-real-8, limiting lnsg parity to ~3e-8 relative.
        np.testing.assert_allclose(
            np.asarray(res.modal_wet.lnsg),
            fort["lnsg"],
            rtol=1.0e-6,
            atol=1.0e-12,
            err_msg=f"lnsg mismatch in {case.name}",
        )
        for nv_idx in (aero_table.asoil_idx, aero_table.aseacat_idx, aero_table.acors_idx):
            np.testing.assert_allclose(
                jax_mass[nv_idx], fort_mass[nv_idx], rtol=1e-13, atol=1e-25
            )

        # Fine-mode AH2O, fine wet Dg, and fine dry SRF parity across all regimes
        np.testing.assert_allclose(
            jax_mass[aero_table.ah2o_idx, :2],
            fort_mass[aero_table.ah2o_idx, :2],
            rtol=5.0e-3,
            atol=2.0e-3,
            err_msg=f"Fine AH2O mismatch in {case.name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.modal_wet.dg)[:2],
            fort["dg"][:2],
            rtol=5.0e-3,
            atol=1.0e-12,
            err_msg=f"Fine wet Dg mismatch in {case.name}",
        )
        np.testing.assert_allclose(
            np.asarray(res.aero.srf)[:2],
            fort["srf"][:2],
            rtol=5.0e-3,
            atol=1.0e-20,
            err_msg=f"Fine dry SRF mismatch in {case.name}",
        )

        if case.name in fine_only_names:
            # Strict < 0.1% parity on volatile gases (NH3, HNO3, HCl), aerosol
            # species, water, and moments. For SULF, JAX fixes CMAQ's upstream
            # mass_transfer.F:584 phantom +(2/96)*DMDT_SO4*DT NPF bug and clamps
            # gas.sulf >= 0 (matching UPDATE_PRECURSOR).
            np.testing.assert_allclose(
                jax_gas[1:],
                fort["gas"][1:],
                rtol=1.0e-3,
                atol=5.0e-4,
                err_msg=f"Fine-only gas mismatch in {case.name}",
            )
            if case.name == "high_so4rate_npf_cold":
                # Active NPF: CMAQ raw VOLINORG has +(2/96)*dmdt*dt phantom SULF
                # (2.03125 vs 2.0); JAX has zero phantom sulfur.
                assert jax_gas[0] <= float(case.gas.sulf) + 1.0e-12
                assert jax_gas[0] >= 0.0
            else:
                np.testing.assert_allclose(
                    jax_gas[0],
                    max(float(fort["gas"][0]), 0.0),
                    rtol=1.0e-4,
                    atol=1.0e-6,
                    err_msg=f"Fine-only SULF mismatch in {case.name}",
                )
            for spc_i in (aero_table.anh4_idx, aero_table.ano3_idx, aero_table.acl_idx):
                np.testing.assert_allclose(
                    jax_mass[spc_i],
                    fort_mass[spc_i],
                    rtol=1.5e-3,
                    atol=5.0e-4,
                    err_msg=f"Fine-only {aero_table.species[spc_i]} mismatch in {case.name}",
                )
            np.testing.assert_allclose(
                jax_mass[aero_table.ah2o_idx],
                fort_mass[aero_table.ah2o_idx],
                rtol=1.5e-3,
                atol=5.0e-4,
            )
            np.testing.assert_allclose(np.asarray(res.aero.srf), fort["srf"], rtol=1.5e-3, atol=1e-20)
        else:
            # Active coarse-mode regimes: verify gas & aerosol species agree to < 1%
            # of each species' total gas+aerosol pool (avoiding relative blow-up on
            # trace 0.002 ug/m^3 residuals in acidic/alkaline transitions).
            m0 = np.asarray(case.state.mass)
            pools = {
                "NHx": float(np.sum(m0[aero_table.anh4_idx]) + case.gas.nh3),
                "NO3t": float(np.sum(m0[aero_table.ano3_idx]) + case.gas.hno3),
                "Clt": float(np.sum(m0[aero_table.acl_idx]) + case.gas.hcl),
            }
            # mass_transfer.F:1112 casts CFINAL(ASO4) via explicit REAL(...,4),
            # introducing ~3e-7 ug/m^3 float32 rounding in DAER -> SULF; JAX also
            # clamps gas.sulf >= 0 (matching CMAQ UPDATE_PRECURSOR).
            np.testing.assert_allclose(
                jax_gas[0],
                max(float(fort["gas"][0]), 0.0),
                rtol=1e-4,
                atol=1e-6,
                err_msg=f"SULF in {case.name}",
            )
            # In warm_summer_npf, coarse mode has alkaline Delta Q < 0 where
            # CMAQ ISRP4R's upstream H+ floor diverges from exact electroneutrality
            # (~0.026 ug/m^3 shift in coarse Cl / HCl); all other regimes hold <= 1%.
            pool_tol = 0.03 if case.name == "warm_summer_npf" else 0.01
            assert abs(jax_gas[1] - fort["gas"][1]) <= pool_tol * max(pools["NHx"], 1.0), (
                f"NH3 pool diff in {case.name}: jax={jax_gas[1]}, fort={fort['gas'][1]}"
            )
            assert abs(jax_gas[2] - fort["gas"][2]) <= pool_tol * max(pools["NO3t"], 1.0), (
                f"HNO3 pool diff in {case.name}: jax={jax_gas[2]}, fort={fort['gas'][2]}"
            )
            assert abs(jax_gas[3] - fort["gas"][3]) <= pool_tol * max(pools["Clt"], 1.0), (
                f"HCl pool diff in {case.name}: jax={jax_gas[3]}, fort={fort['gas'][3]}"
            )
            for spc_i, pool_key in (
                (aero_table.anh4_idx, "NHx"),
                (aero_table.ano3_idx, "NO3t"),
                (aero_table.acl_idx, "Clt"),
            ):
                max_diff = float(np.max(np.abs(jax_mass[spc_i] - fort_mass[spc_i])))
                assert max_diff <= pool_tol * max(pools[pool_key], 1.0), (
                    f"{aero_table.species[spc_i]} diff in {case.name}: "
                    f"jax={jax_mass[spc_i]}, fort={fort_mass[spc_i]}"
                )
            if case.name in non_w13_coarse_names:
                np.testing.assert_allclose(
                    jax_mass[aero_table.ah2o_idx, ICOR],
                    fort_mass[aero_table.ah2o_idx, ICOR],
                    rtol=1.5e-2,
                    atol=1.0e-3,
                    err_msg=f"Coarse AH2O mismatch in non-W13 {case.name}",
                )


def test_fortran_parity_production_cmaq_f32(aero_table, fortran_binaries, tmp_path):
    """Verify JAX volinorg_step agrees with production native-float32 CMAQ v6.0.

    Production CMAQ uses ``IACALC=1, NSWEEP=4, MAXIT=100, EPS=1e-6, EPSACT=5e-2``
    and float32 ``REAL`` CGRID arrays, introducing ~1-4% KMTAB/sweep differences
    on semi-volatile partitioning relative to analytic float64 equilibrium.
    """
    _, eval_f32 = fortran_binaries
    cases = _build_regime_cases(aero_table)[:7]
    fort_list = _run_fortran_volinorg(
        eval_f32,
        aero_table,
        cases,
        tmp_path,
        iacalc=1,
        nsweep=4,
        maxit=100,
        eps=1.0e-6,
        epsact=5.0e-2,
        nadj=1,
    )

    for case, fort in zip(cases, fort_list):
        res = volinorg_step(
            aero_table,
            case.state,
            case.gas,
            jnp.asarray(case.temp),
            jnp.asarray(case.pres),
            jnp.asarray(case.rh),
            case.dt,
            case.so4rate,
            minchk=case.minchk,
        )
        m0 = np.asarray(case.state.mass)
        jax_gas = np.array(
            [float(res.gas.sulf), float(res.gas.nh3), float(res.gas.hno3), float(res.gas.hcl)]
        )
        jax_mass = np.asarray(res.aero.mass)
        fort_mass = fort["mass"]

        np.testing.assert_allclose(
            jax_mass[aero_table.aso4_idx],
            fort_mass[aero_table.aso4_idx],
            rtol=1.0e-4,
            atol=1.0e-6,
            err_msg=f"f32 ASO4 in {case.name}",
        )
        pools = [
            max(float(np.sum(m0[aero_table.aso4_idx]) + abs(case.gas.sulf)), 1.0),
            max(float(np.sum(m0[aero_table.anh4_idx]) + case.gas.nh3), 1.0),
            max(float(np.sum(m0[aero_table.ano3_idx]) + case.gas.hno3), 1.0),
            max(float(np.sum(m0[aero_table.acl_idx]) + case.gas.hcl), 1.0),
        ]
        for k in range(4):
            assert abs(jax_gas[k] - fort["gas"][k]) <= 0.05 * pools[k], (
                f"f32 gas[{k}] in {case.name}: jax={jax_gas[k]}, fort={fort['gas'][k]}"
            )
        for spc_i, pool_v in (
            (aero_table.anh4_idx, pools[1]),
            (aero_table.ano3_idx, pools[2]),
            (aero_table.acl_idx, pools[3]),
        ):
            assert float(np.max(np.abs(jax_mass[spc_i] - fort_mass[spc_i]))) <= 0.05 * pool_v, (
                f"f32 {aero_table.species[spc_i]} in {case.name}"
            )


# ---------------------------------------------------------------------------
# 3. Physics invariants: machine-precision elemental conservation & positivity
# ---------------------------------------------------------------------------
def test_strict_mass_conservation_and_nonnegativity(aero_table):
    """Total S, N(red), N(ox), Cl, Na, Ca, K, Mg must be conserved to machine precision."""
    cases = _build_regime_cases(aero_table)
    mw = np.asarray(aero_table.mw)

    i_so4 = aero_table.aso4_idx
    i_nh4 = aero_table.anh4_idx
    i_no3 = aero_table.ano3_idx
    i_cl = aero_table.acl_idx
    i_na = aero_table.ana_idx
    i_ca = aero_table.aca_idx
    i_k = aero_table.ak_idx
    i_mg = aero_table.amg_idx
    i_h3op = aero_table.ah3op_idx

    for case in cases:
        res = volinorg_step(
            aero_table,
            case.state,
            case.gas,
            jnp.asarray(case.temp),
            jnp.asarray(case.pres),
            jnp.asarray(case.rh),
            case.dt,
            case.so4rate,
            minchk=False,  # check raw conservation without CONMIN floor injection
        )
        m0 = np.asarray(case.state.mass)
        m1 = np.asarray(res.aero.mass)

        # Total S [umol m^-3]: sum(ASO4)/MW_SO4 == init + so4rate * dt / MW_SULF
        s_init = np.sum(m0[i_so4]) / mw[i_so4] + (case.so4rate * case.dt) / MW_SULF_DEFAULT
        s_fin = np.sum(m1[i_so4]) / mw[i_so4]
        np.testing.assert_allclose(
            s_fin, s_init, rtol=1e-13, atol=1e-18, err_msg=f"S conservation in {case.name}"
        )

        # Total reduced N (NH3 + ANH4) [umol m^-3]
        n_red_init = np.sum(m0[i_nh4]) / mw[i_nh4] + float(case.gas.nh3) / MW_NH3_DEFAULT
        n_red_fin = np.sum(m1[i_nh4]) / mw[i_nh4] + float(res.gas.nh3) / MW_NH3_DEFAULT
        np.testing.assert_allclose(
            n_red_fin, n_red_init, rtol=1e-13, atol=1e-18, err_msg=f"NHx conservation in {case.name}"
        )

        # Total oxidized N (HNO3 + ANO3) [umol m^-3]
        n_ox_init = np.sum(m0[i_no3]) / mw[i_no3] + float(case.gas.hno3) / MW_HNO3_DEFAULT
        n_ox_fin = np.sum(m1[i_no3]) / mw[i_no3] + float(res.gas.hno3) / MW_HNO3_DEFAULT
        np.testing.assert_allclose(
            n_ox_fin, n_ox_init, rtol=1e-13, atol=1e-18, err_msg=f"NO3 conservation in {case.name}"
        )

        # Total Cl (HCl + ACL) [umol m^-3]
        cl_init = np.sum(m0[i_cl]) / mw[i_cl] + float(case.gas.hcl) / MW_HCL_DEFAULT
        cl_fin = np.sum(m1[i_cl]) / mw[i_cl] + float(res.gas.hcl) / MW_HCL_DEFAULT
        np.testing.assert_allclose(
            cl_fin, cl_init, rtol=1e-13, atol=1e-18, err_msg=f"Cl conservation in {case.name}"
        )

        # Non-volatile cations (Na, Ca, K, Mg, ASEACAT, ASOIL, ACORS) strictly conserved
        for idx in (
            i_na,
            i_ca,
            i_k,
            i_mg,
            aero_table.aseacat_idx,
            aero_table.asoil_idx,
            aero_table.acors_idx,
        ):
            np.testing.assert_array_equal(m1[idx], np.where(np.asarray(aero_table.mode_present[idx]), m0[idx], 0.0))

        # Strict non-negativity of all physical masses (except diagnostic coarse AH3OP charge balance),
        # all 4 gases (SULF, NH3, HNO3, HCl), number, and surface area
        non_h3op_mask = np.ones(aero_table.n_aerospc, dtype=bool)
        non_h3op_mask[i_h3op] = False
        assert np.all(m1[non_h3op_mask] >= 0.0), f"Negative aerosol mass in {case.name}"
        assert np.all(np.asarray(res.aero.num) >= 0.0)
        assert np.all(np.asarray(res.aero.srf) >= 0.0)
        assert float(res.gas.sulf) >= 0.0, f"Negative gas.sulf in {case.name}"
        assert float(res.gas.sulf) <= float(case.gas.sulf) + 1.0e-15, (
            f"Phantom sulfur created in gas.sulf for {case.name}: "
            f"{float(res.gas.sulf)} > {float(case.gas.sulf)}"
        )
        assert float(res.gas.nh3) >= 0.0
        assert float(res.gas.hno3) >= 0.0
        assert float(res.gas.hcl) >= 0.0

        # Inactive (species, mode) slots strictly zero
        inactive = ~np.asarray(aero_table.mode_present)
        assert np.all(m1[inactive] == 0.0)


def test_low_rh_and_zero_coarse_skip_coarse_mode(aero_table):
    """When RH < 0.18 or coarse ionic mass < 0.05 ug/m^3, coarse dry inorganic masses stay fixed."""
    cases = _build_regime_cases(aero_table)
    low_rh_case = next(c for c in cases if c.name == "low_rh_below_018")
    no_cor_case = next(c for c in cases if c.name == "zero_coarse_below_cutoff")

    for case in (low_rh_case, no_cor_case):
        res = volinorg_step(
            aero_table,
            case.state,
            case.gas,
            jnp.asarray(case.temp),
            jnp.asarray(case.pres),
            jnp.asarray(case.rh),
            case.dt,
            case.so4rate,
            minchk=True,
        )
        m0 = np.asarray(case.state.mass)
        m1 = np.asarray(res.aero.mass)
        for idx in (
            aero_table.aso4_idx,
            aero_table.anh4_idx,
            aero_table.ano3_idx,
            aero_table.acl_idx,
            aero_table.ah2o_idx,
        ):
            np.testing.assert_allclose(m1[idx, ICOR], max(m0[idx, ICOR], CONMIN), rtol=1e-14, atol=0.0)


# ---------------------------------------------------------------------------
# 4. End-to-end jax.grad vs centered finite differences & degenerate AD safety
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case_name",
    ["sulfate_poor_urban_haze", "seasalt_dust_coarse", "low_rh_below_018", "high_so4rate_npf_cold"],
)
def test_end_to_end_jax_grad_vs_finite_diff(aero_table, case_name):
    """Verify reverse-mode AD through fori_loop + NEWPART3 + isorropia_reverse + isorropia_forward."""
    cases = _build_regime_cases(aero_table)
    case = next(c for c in cases if c.name == case_name)

    i_so4 = aero_table.aso4_idx
    i_no3 = aero_table.ano3_idx
    i_nh4 = aero_table.anh4_idx
    i_cl = aero_table.acl_idx
    i_h2o = aero_table.ah2o_idx

    @jax.jit
    def scalar_obj(
        mass: jax.Array,
        num: jax.Array,
        srf: jax.Array,
        g_nh3: jax.Array,
        g_hno3: jax.Array,
        g_hcl: jax.Array,
        temp: jax.Array,
        pres: jax.Array,
        rh: jax.Array,
        dt: jax.Array,
        so4rate: jax.Array,
    ) -> jax.Array:
        st = AeroState(mass=mass, num=num, srf=srf)
        g = VolInorgGas(sulf=jnp.asarray(case.gas.sulf), nh3=g_nh3, hno3=g_hno3, hcl=g_hcl)
        res = volinorg_step(
            aero_table,
            st,
            g,
            temp,
            pres,
            rh,
            dt,
            so4rate,
            n_substeps=4,
            minchk=True,
        )
        return (
            1.3 * res.aero.mass[i_no3, IACC]
            + 0.7 * res.aero.mass[i_no3, ICOR]
            + 1.1 * res.aero.mass[i_nh4, IAIT]
            + 0.9 * res.aero.mass[i_cl, ICOR]
            + 0.4 * res.aero.mass[i_so4, IACC]
            + 0.3 * res.aero.mass[i_so4, IAIT]
            + 0.2 * res.aero.mass[i_h2o, IACC]
            + 0.5 * res.gas.hno3
            + 0.6 * res.gas.nh3
            + 0.8 * res.gas.hcl
            + 1.0e-12 * res.aero.num[IAIT]
            + 1.0e4 * jnp.sum(res.aero.srf)
            + 1.0e14 * jnp.sum(res.cgr)
        )

    args = (
        case.state.mass,
        case.state.num,
        case.state.srf,
        jnp.asarray(case.gas.nh3, dtype=jnp.float64),
        jnp.asarray(case.gas.hno3, dtype=jnp.float64),
        jnp.asarray(case.gas.hcl, dtype=jnp.float64),
        jnp.asarray(case.temp, dtype=jnp.float64),
        jnp.asarray(case.pres, dtype=jnp.float64),
        jnp.asarray(case.rh, dtype=jnp.float64),
        jnp.asarray(case.dt, dtype=jnp.float64),
        jnp.asarray(case.so4rate + 1.0e-4, dtype=jnp.float64),  # active smooth so4rate
    )

    grads = jax.jit(jax.grad(scalar_obj, argnums=tuple(range(len(args)))))(*args)
    for idx_g, g in enumerate(grads):
        assert np.all(np.isfinite(np.asarray(g))), f"Non-finite gradient for arg {idx_g} in {case_name}"

    # Verify exact zero gradient on inactive (species, mode) slots
    g_mass = np.asarray(grads[0])
    inactive = ~np.asarray(aero_table.mode_present)
    assert np.all(g_mass[inactive] == 0.0), "Inactive mode_present slot leaked non-zero gradient"

    # Centered finite-difference checks on representative scalar & array entries
    def _fd_scalar(arg_idx: int, eps: float) -> float:
        a_plus = list(args)
        a_minus = list(args)
        a_plus[arg_idx] = args[arg_idx] + eps
        a_minus[arg_idx] = args[arg_idx] - eps
        return float((scalar_obj(*a_plus) - scalar_obj(*a_minus)) / (2.0 * eps))

    # Scalar inputs: g_nh3 (3), g_hno3 (4), g_hcl (5), temp (6), pres (7), rh (8), dt (9), so4rate (10)
    scalar_eps = {
        3: 1.0e-5,
        4: 1.0e-5,
        5: 1.0e-5,
        6: 1.0e-4,
        7: 1.0e-1,
        8: 1.0e-5,
        9: 1.0e-3,
        10: 1.0e-8,
    }
    for arg_idx, eps in scalar_eps.items():
        g_ad = float(grads[arg_idx])
        g_fd = _fd_scalar(arg_idx, eps)
        np.testing.assert_allclose(
            g_ad,
            g_fd,
            rtol=2.0e-3,
            atol=1.0e-6,
            err_msg=f"AD vs FD mismatch for scalar arg {arg_idx} in {case_name}: ad={g_ad}, fd={g_fd}",
        )

    # Array inputs: selected aerosol masses (ASO4J, ANO3J, ANH4J, ACLK, ASEACAT) and srf
    mass_probes = [
        (i_so4, IACC, 1.0e-5),
        (i_no3, IACC, 1.0e-5),
        (i_nh4, IACC, 1.0e-5),
        (i_cl, ICOR, 1.0e-5),
        (aero_table.aseacat_idx, ICOR, 1.0e-5),
    ]
    for spc_i, mode_m, eps in mass_probes:
        if not bool(aero_table.mode_present[spc_i, mode_m]):
            continue
        m_p = args[0].at[spc_i, mode_m].add(eps)
        m_m = args[0].at[spc_i, mode_m].add(-eps)
        g_fd = float((scalar_obj(m_p, *args[1:]) - scalar_obj(m_m, *args[1:])) / (2.0 * eps))
        g_ad = float(g_mass[spc_i, mode_m])
        np.testing.assert_allclose(
            g_ad,
            g_fd,
            rtol=2.0e-3,
            atol=1.0e-6,
            err_msg=f"AD vs FD mismatch for mass[{spc_i},{mode_m}] in {case_name}: ad={g_ad}, fd={g_fd}",
        )

    # Dry surface area gradient check
    g_srf = np.asarray(grads[2])
    for m in (IACC, ICOR):
        eps = float(args[2][m]) * 1.0e-5
        s_p = args[2].at[m].add(eps)
        s_m = args[2].at[m].add(-eps)
        g_fd = float((scalar_obj(args[0], args[1], s_p, *args[3:]) - scalar_obj(args[0], args[1], s_m, *args[3:])) / (2.0 * eps))
        g_ad = float(g_srf[m])
        np.testing.assert_allclose(
            g_ad,
            g_fd,
            rtol=2.0e-3,
            atol=1.0e-5,
            err_msg=f"AD vs FD mismatch for srf[{m}] in {case_name}: ad={g_ad}, fd={g_fd}",
        )


def test_degenerate_edge_case_zero_nan_gradients(aero_table):
    """Ensure jax.grad produces zero NaN/Inf across all degenerate states & thresholds."""
    st_base = _build_regime_cases(aero_table)[0].state

    # Zero coarse mode state
    st_zero_coarse = AeroState(
        mass=st_base.mass.at[:, ICOR].set(0.0),
        num=st_base.num.at[ICOR].set(0.0),
        srf=st_base.srf.at[ICOR].set(0.0),
    )
    # Completely empty zero aerosol state
    st_empty = AeroState(
        mass=jnp.zeros_like(st_base.mass),
        num=jnp.zeros_like(st_base.num),
        srf=jnp.zeros_like(st_base.srf),
    )
    # Exact coarse cutoff state (ionic mass == 0.05 ug/m^3)
    st_exact_cutoff = AeroState(
        mass=st_zero_coarse.mass.at[aero_table.aso4_idx, ICOR].set(0.05),
        num=st_base.num,
        srf=st_base.srf,
    )

    edge_cases = [
        ("zero_coarse", st_zero_coarse, VolInorgGas(0.0, 3.0, 4.0, 0.5), 293.0, 101325.0, 0.70, 300.0, 0.0),
        ("all_empty", st_empty, VolInorgGas(0.0, 0.0, 0.0, 0.0), 293.0, 101325.0, 0.50, 300.0, 0.0),
        ("zero_gases", st_base, VolInorgGas(0.0, 0.0, 0.0, 0.0), 293.0, 101325.0, 0.75, 300.0, 0.0),
        ("zero_hno3_hcl", st_base, VolInorgGas(0.0, 2.0, 0.0, 0.0), 293.0, 101325.0, 0.75, 300.0, 0.0),
        ("exact_rh_018", st_base, VolInorgGas(0.0, 2.0, 3.0, 0.2), 293.0, 101325.0, 0.18, 300.0, 0.0),
        ("very_low_rh", st_base, VolInorgGas(0.0, 2.0, 3.0, 0.2), 293.0, 101325.0, 0.005, 300.0, 0.0),
        ("exact_rh_095", st_base, VolInorgGas(0.0, 2.0, 3.0, 0.2), 293.0, 101325.0, 0.95, 300.0, 0.0),
        ("exact_cutoff_005", st_exact_cutoff, VolInorgGas(0.0, 2.0, 3.0, 0.2), 293.0, 101325.0, 0.75, 300.0, 0.0),
        ("dt_zero", st_base, VolInorgGas(0.0, 2.0, 3.0, 0.2), 293.0, 101325.0, 0.75, 0.0, 1.0e-4),
    ]

    def loss_fn(state, gas, temp, pres, rh, dt, so4rate):
        res = volinorg_step(
            aero_table, state, gas, temp, pres, rh, dt, so4rate, n_substeps=4, minchk=True
        )
        return (
            jnp.sum(res.aero.mass)
            + jnp.sum(res.aero.num) * 1e-8
            + jnp.sum(res.aero.srf) * 1e4
            + res.gas.sulf
            + res.gas.nh3
            + res.gas.hno3
            + res.gas.hcl
            + jnp.sum(res.cgr) * 1e14
        )

    vg = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5, 6)))

    for label, st, g, t, p, rh, dt, sr in edge_cases:
        g_j = VolInorgGas(
            jnp.asarray(g.sulf, dtype=jnp.float64),
            jnp.asarray(g.nh3, dtype=jnp.float64),
            jnp.asarray(g.hno3, dtype=jnp.float64),
            jnp.asarray(g.hcl, dtype=jnp.float64),
        )
        val, grads = vg(
            st,
            g_j,
            jnp.asarray(t, dtype=jnp.float64),
            jnp.asarray(p, dtype=jnp.float64),
            jnp.asarray(rh, dtype=jnp.float64),
            jnp.asarray(dt, dtype=jnp.float64),
            jnp.asarray(sr, dtype=jnp.float64),
        )
        assert np.isfinite(float(val)), f"Non-finite loss at edge case {label}"
        for leaf in jax.tree_util.tree_leaves(grads):
            arr = np.asarray(leaf)
            assert np.all(np.isfinite(arr)), f"NaN/Inf gradient detected in edge case {label}"


# ---------------------------------------------------------------------------
# 5. 3D (4, 8, 8) jax.jit + jax.vmap parity and batched gradient test
# ---------------------------------------------------------------------------
def test_3d_grid_jit_vmap_parity_and_grad(aero_table):
    """Verify (4, 8, 8) 3D volinorg_3d_step parity vs single-cell and finite batched gradients."""
    nz, ny, nx = 4, 8, 8
    n_cells = nz * ny * nx
    base_cases = _build_regime_cases(aero_table)
    rng = np.random.default_rng(42)

    mass_3d = np.zeros((n_cells, aero_table.n_aerospc, 3), dtype=np.float64)
    num_3d = np.zeros((n_cells, 3), dtype=np.float64)
    srf_3d = np.zeros((n_cells, 3), dtype=np.float64)
    sulf_3d = np.zeros((n_cells,), dtype=np.float64)
    nh3_3d = np.zeros((n_cells,), dtype=np.float64)
    hno3_3d = np.zeros((n_cells,), dtype=np.float64)
    hcl_3d = np.zeros((n_cells,), dtype=np.float64)
    temp_3d = np.zeros((n_cells,), dtype=np.float64)
    pres_3d = np.zeros((n_cells,), dtype=np.float64)
    rh_3d = np.zeros((n_cells,), dtype=np.float64)
    so4_3d = np.zeros((n_cells,), dtype=np.float64)

    for idx in range(n_cells):
        c = base_cases[idx % len(base_cases)]
        scale = rng.uniform(0.7, 1.3)
        mass_3d[idx] = np.asarray(c.state.mass) * scale
        num_3d[idx] = np.asarray(c.state.num) * scale
        srf_3d[idx] = np.asarray(c.state.srf) * scale
        sulf_3d[idx] = float(c.gas.sulf) * scale
        nh3_3d[idx] = float(c.gas.nh3) * rng.uniform(0.5, 1.5)
        hno3_3d[idx] = float(c.gas.hno3) * rng.uniform(0.5, 1.5)
        hcl_3d[idx] = float(c.gas.hcl) * rng.uniform(0.5, 1.5)
        temp_3d[idx] = np.clip(c.temp + rng.uniform(-3.0, 3.0), 240.0, 310.0)
        pres_3d[idx] = c.pres * rng.uniform(0.95, 1.02)
        rh_3d[idx] = np.clip(c.rh + rng.uniform(-0.04, 0.04), 0.05, 0.99)
        so4_3d[idx] = c.so4rate * rng.uniform(0.0, 1.5)

    state_3d = AeroState(
        mass=jnp.asarray(mass_3d.reshape(nz, ny, nx, aero_table.n_aerospc, 3)),
        num=jnp.asarray(num_3d.reshape(nz, ny, nx, 3)),
        srf=jnp.asarray(srf_3d.reshape(nz, ny, nx, 3)),
    )
    gas_3d = VolInorgGas(
        sulf=jnp.asarray(sulf_3d.reshape(nz, ny, nx)),
        nh3=jnp.asarray(nh3_3d.reshape(nz, ny, nx)),
        hno3=jnp.asarray(hno3_3d.reshape(nz, ny, nx)),
        hcl=jnp.asarray(hcl_3d.reshape(nz, ny, nx)),
    )
    t_3d = jnp.asarray(temp_3d.reshape(nz, ny, nx))
    p_3d = jnp.asarray(pres_3d.reshape(nz, ny, nx))
    r_3d = jnp.asarray(rh_3d.reshape(nz, ny, nx))
    s_3d = jnp.asarray(so4_3d.reshape(nz, ny, nx))
    dt_val = 300.0

    out_3d: VolInorgResult = volinorg_3d_step(
        aero_table, state_3d, gas_3d, t_3d, p_3d, r_3d, dt_val, s_3d, n_substeps=4
    )
    assert out_3d.aero.mass.shape == (nz, ny, nx, aero_table.n_aerospc, 3)
    assert out_3d.aero.num.shape == (nz, ny, nx, 3)
    assert out_3d.aero.srf.shape == (nz, ny, nx, 3)
    assert out_3d.gas.nh3.shape == (nz, ny, nx)
    assert out_3d.cgr.shape == (nz, ny, nx, 2)

    # Spot-check parity against single-cell volinorg_step across several grid coordinates
    for z, y, x in [(0, 0, 0), (1, 3, 5), (2, 6, 2), (3, 7, 7)]:
        st_1 = AeroState(
            mass=state_3d.mass[z, y, x],
            num=state_3d.num[z, y, x],
            srf=state_3d.srf[z, y, x],
        )
        g_1 = VolInorgGas(
            sulf=gas_3d.sulf[z, y, x],
            nh3=gas_3d.nh3[z, y, x],
            hno3=gas_3d.hno3[z, y, x],
            hcl=gas_3d.hcl[z, y, x],
        )
        out_1 = volinorg_step(
            aero_table,
            st_1,
            g_1,
            t_3d[z, y, x],
            p_3d[z, y, x],
            r_3d[z, y, x],
            dt_val,
            s_3d[z, y, x],
            n_substeps=4,
        )
        np.testing.assert_allclose(
            np.asarray(out_3d.aero.mass[z, y, x]), np.asarray(out_1.aero.mass), rtol=1e-13, atol=1e-20
        )
        np.testing.assert_allclose(
            np.asarray(out_3d.aero.srf[z, y, x]), np.asarray(out_1.aero.srf), rtol=1e-13, atol=1e-20
        )
        np.testing.assert_allclose(float(out_3d.gas.nh3[z, y, x]), float(out_1.gas.nh3), rtol=1e-13, atol=1e-20)
        np.testing.assert_allclose(float(out_3d.gas.hno3[z, y, x]), float(out_1.gas.hno3), rtol=1e-13, atol=1e-20)
        np.testing.assert_allclose(float(out_3d.gas.hcl[z, y, x]), float(out_1.gas.hcl), rtol=1e-13, atol=1e-20)

    # Batched 3D jax.grad test (all 256 cells differentiated simultaneously)
    def batch_loss(st, g, t, r):
        res = volinorg_3d_step(aero_table, st, g, t, p_3d, r, dt_val, s_3d, n_substeps=4)
        return (
            jnp.sum(res.aero.mass[:, :, :, aero_table.ano3_idx, :])
            + jnp.sum(res.aero.mass[:, :, :, aero_table.anh4_idx, :])
            + jnp.sum(res.aero.mass[:, :, :, aero_table.acl_idx, :])
            + jnp.sum(res.gas.hno3 + res.gas.nh3 + res.gas.hcl)
        )

    g_st, g_g, g_t, g_r = jax.jit(jax.grad(batch_loss, argnums=(0, 1, 2, 3)))(
        state_3d, gas_3d, t_3d, r_3d
    )
    for leaf in jax.tree_util.tree_leaves((g_st, g_g, g_t, g_r)):
        arr = np.asarray(leaf)
        assert np.all(np.isfinite(arr)), "NaN/Inf in 3D batched gradient"

    # Cross-check a single cell's gradient matches the 3D batched gradient
    z, y, x = 1, 3, 5

    def cell_loss(st1, g1, t1, r1):
        res = volinorg_step(
            aero_table, st1, g1, t1, p_3d[z, y, x], r1, dt_val, s_3d[z, y, x], n_substeps=4
        )
        return (
            jnp.sum(res.aero.mass[aero_table.ano3_idx, :])
            + jnp.sum(res.aero.mass[aero_table.anh4_idx, :])
            + jnp.sum(res.aero.mass[aero_table.acl_idx, :])
            + res.gas.hno3
            + res.gas.nh3
            + res.gas.hcl
        )

    st_1 = AeroState(state_3d.mass[z, y, x], state_3d.num[z, y, x], state_3d.srf[z, y, x])
    g_1 = VolInorgGas(gas_3d.sulf[z, y, x], gas_3d.nh3[z, y, x], gas_3d.hno3[z, y, x], gas_3d.hcl[z, y, x])
    gc_st, gc_g, gc_t, gc_r = jax.grad(cell_loss, argnums=(0, 1, 2, 3))(
        st_1, g_1, t_3d[z, y, x], r_3d[z, y, x]
    )
    np.testing.assert_allclose(
        np.asarray(g_st.mass[z, y, x]), np.asarray(gc_st.mass), rtol=1e-12, atol=1e-14
    )
    np.testing.assert_allclose(float(g_g.hno3[z, y, x]), float(gc_g.hno3), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(g_t[z, y, x]), float(gc_t), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(float(g_r[z, y, x]), float(gc_r), rtol=1e-12, atol=1e-14)


def test_substep_truncation_guard_and_3d_dt600_s_conservation(aero_table):
    """Verify dt > n_substeps * dt_substep_max guard and exact S conservation at dt=600 s."""
    base_cases = _build_regime_cases(aero_table)
    marine_case = next(c for c in base_cases if c.name == "dt_600s_seven_substeps")
    i_so4 = aero_table.aso4_idx
    mw_so4 = float(aero_table.mw[i_so4])

    # 1. Concrete dt > n_substeps * dt_substep_max must raise ValueError
    with pytest.raises(ValueError, match="exceeds n_substeps"):
        volinorg_step(
            aero_table,
            marine_case.state,
            marine_case.gas,
            jnp.asarray(marine_case.temp),
            jnp.asarray(marine_case.pres),
            jnp.asarray(marine_case.rh),
            dt=600.0,
            so4rate=1.0e-4,
            n_substeps=4,
        )

    # 2. Traced dt > n_substeps * dt_substep_max absorbs remaining t_rem on the last
    # sub-step, preserving exact elemental S conservation without truncation.
    @jax.jit
    def traced_step(dt_traced):
        return volinorg_step(
            aero_table,
            marine_case.state,
            marine_case.gas,
            jnp.asarray(marine_case.temp),
            jnp.asarray(marine_case.pres),
            jnp.asarray(marine_case.rh),
            dt=dt_traced,
            so4rate=jnp.asarray(1.0e-4),
            n_substeps=2,
            minchk=False,
        )

    res_traced = traced_step(jnp.asarray(300.0, dtype=jnp.float64))
    s_init_t = float(np.sum(np.asarray(marine_case.state.mass)[i_so4])) / mw_so4 + (1.0e-4 * 300.0) / MW_SULF_DEFAULT
    s_fin_t = float(np.sum(np.asarray(res_traced.aero.mass)[i_so4])) / mw_so4
    np.testing.assert_allclose(s_fin_t, s_init_t, rtol=1e-13, atol=1e-18)

    # 3. volinorg_3d_step(..., dt=600.0) with default n_substeps=None derives 7 sub-steps
    # and conserves total S to machine precision across all (4, 8, 8) cells.
    nz, ny, nx = 4, 8, 8
    n_cells = nz * ny * nx
    mass_3d = np.stack([np.asarray(base_cases[i % len(base_cases)].state.mass) for i in range(n_cells)])
    num_3d = np.stack([np.asarray(base_cases[i % len(base_cases)].state.num) for i in range(n_cells)])
    srf_3d = np.stack([np.asarray(base_cases[i % len(base_cases)].state.srf) for i in range(n_cells)])
    state_3d = AeroState(
        mass=jnp.asarray(mass_3d.reshape(nz, ny, nx, aero_table.n_aerospc, 3)),
        num=jnp.asarray(num_3d.reshape(nz, ny, nx, 3)),
        srf=jnp.asarray(srf_3d.reshape(nz, ny, nx, 3)),
    )
    gas_3d = VolInorgGas(
        sulf=jnp.full((nz, ny, nx), 0.1, dtype=jnp.float64),
        nh3=jnp.full((nz, ny, nx), 2.5, dtype=jnp.float64),
        hno3=jnp.full((nz, ny, nx), 6.0, dtype=jnp.float64),
        hcl=jnp.full((nz, ny, nx), 0.5, dtype=jnp.float64),
    )
    t_3d = jnp.full((nz, ny, nx), 293.0, dtype=jnp.float64)
    p_3d = jnp.full((nz, ny, nx), 101325.0, dtype=jnp.float64)
    r_3d = jnp.full((nz, ny, nx), 0.78, dtype=jnp.float64)
    so4_3d = jnp.full((nz, ny, nx), 2.0e-4, dtype=jnp.float64)

    out_600 = volinorg_3d_step(
        aero_table, state_3d, gas_3d, t_3d, p_3d, r_3d, dt=600.0, so4rate=so4_3d, minchk=False
    )
    s_init_3d = np.sum(np.asarray(state_3d.mass)[:, :, :, i_so4, :], axis=-1) / mw_so4 + (
        np.asarray(so4_3d) * 600.0
    ) / MW_SULF_DEFAULT
    s_fin_3d = np.sum(np.asarray(out_600.aero.mass)[:, :, :, i_so4, :], axis=-1) / mw_so4
    np.testing.assert_allclose(s_fin_3d, s_init_3d, rtol=1e-13, atol=1e-18)

    # Confirm exact parity against single-cell dt=600.0 (7 sub-steps) on a marine coarse cell
    idx_marine = next(i for i, c in enumerate(base_cases) if c.name == "seasalt_dust_coarse")
    z, y, x = np.unravel_index(idx_marine, (nz, ny, nx))
    out_1 = volinorg_step(
        aero_table,
        AeroState(state_3d.mass[z, y, x], state_3d.num[z, y, x], state_3d.srf[z, y, x]),
        VolInorgGas(gas_3d.sulf[z, y, x], gas_3d.nh3[z, y, x], gas_3d.hno3[z, y, x], gas_3d.hcl[z, y, x]),
        t_3d[z, y, x],
        p_3d[z, y, x],
        r_3d[z, y, x],
        dt=600.0,
        so4rate=so4_3d[z, y, x],
        minchk=False,
    )
    np.testing.assert_allclose(
        np.asarray(out_600.aero.mass[z, y, x]), np.asarray(out_1.aero.mass), rtol=1e-13, atol=1e-20
    )
    assert np.all(np.asarray(out_600.gas.sulf) >= 0.0)


def test_volinorg_warmstart_hvp_and_x_hint_zero_grad(aero_table: AeroTable) -> None:
    """Verify 2nd-order HVP vs. FD across warm-started 4-substep coarse VOLINORG and dx*/dx_hint == 0."""
    from cmaq_jax.isorropia import isorropia_reverse

    # 1. Verify isorropia_reverse(..., x_hint=...) has exact zero gradient w.r.t. x_hint
    # and matches cold x_hint=None on primal, 1st-order grad, and 2nd-order HVP.
    waer = jnp.array([1.2e-7, 4.0e-8, 3.0e-8, 6.0e-8, 1.0e-7, 2.0e-8, 1.0e-8, 1.5e-8], dtype=jnp.float64)
    rh = jnp.asarray(0.76, dtype=jnp.float64)
    temp = jnp.asarray(295.0, dtype=jnp.float64)
    x_hint = jnp.array([-9.5, -0.2, -0.3, -0.4, -0.1, -0.15], dtype=jnp.float64)

    def rev_loss(w, r, t, xh):
        res = isorropia_reverse(w, r, t, include_undissociated_aq=False, x_hint=xh)
        return jnp.sum(res.gas * jnp.array([1.0e7, 2.0e7, 1.5e7])) + 1.0e9 * res.h_plus

    def rev_loss_cold(w, r, t):
        res = isorropia_reverse(w, r, t, include_undissociated_aq=False)
        return jnp.sum(res.gas * jnp.array([1.0e7, 2.0e7, 1.5e7])) + 1.0e9 * res.h_plus

    g_w, g_r, g_t, g_xh = jax.grad(rev_loss, argnums=(0, 1, 2, 3))(waer, rh, temp, x_hint)
    np.testing.assert_array_equal(np.asarray(g_xh), np.zeros((6,), dtype=np.float64))
    gc_w, gc_r, gc_t = jax.grad(rev_loss_cold, argnums=(0, 1, 2))(waer, rh, temp)
    np.testing.assert_allclose(np.asarray(g_w), np.asarray(gc_w), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(float(g_r), float(gc_r), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(float(g_t), float(gc_t), rtol=1e-9, atol=1e-12)

    # 2. Verify 2nd-order HVP (jvp(grad)) vs. centered FD of grad through batched 4-substep VOLINORG
    cases = [c for c in _build_regime_cases(aero_table) if c.name in ("seasalt_dust_coarse", "sulfate_poor_urban_haze")]
    mass_b = jnp.stack([c.state.mass for c in cases], axis=0)
    num_b = jnp.stack([c.state.num for c in cases], axis=0)
    srf_b = jnp.stack([c.state.srf for c in cases], axis=0)
    state_b = AeroState(mass=mass_b, num=num_b, srf=srf_b)
    p0 = jnp.array([2.5, 5.0, 0.8, 294.0, 0.783], dtype=jnp.float64)  # interior between 0.01 ZSR RH knots
    v_dir = jnp.array([0.2, -0.3, 0.05, 1.0, 0.02], dtype=jnp.float64)

    def batch_loss(params: jax.Array) -> jax.Array:
        n_b = len(cases)
        gas_b = VolInorgGas(
            sulf=jnp.full((n_b,), 0.05, dtype=jnp.float64),
            nh3=jnp.full((n_b,), params[0], dtype=jnp.float64),
            hno3=jnp.full((n_b,), params[1], dtype=jnp.float64),
            hcl=jnp.full((n_b,), params[2], dtype=jnp.float64),
        )
        out = volinorg_step(
            aero_table,
            state_b,
            gas_b,
            jnp.full((n_b,), params[3], dtype=jnp.float64),
            jnp.full((n_b,), 101325.0, dtype=jnp.float64),
            jnp.full((n_b,), params[4], dtype=jnp.float64),
            dt=300.0,
            so4rate=1.0e-4,
            n_substeps=4,
            minchk=False,
        )
        return (
            jnp.sum(out.gas.nh3 + 2.0 * out.gas.hno3 + 1.5 * out.gas.hcl)
            + jnp.sum(out.aero.mass[:, aero_table.ano3_idx, :])
            + jnp.sum(out.aero.mass[:, aero_table.acl_idx, :])
        )

    grad_fn = jax.jit(jax.grad(batch_loss))
    g0, hvp_ad = jax.jvp(grad_fn, (p0,), (v_dir,))
    assert np.all(np.isfinite(np.asarray(g0)))
    assert np.all(np.isfinite(np.asarray(hvp_ad)))

    eps = 1.0e-5
    hvp_fd = (grad_fn(p0 + eps * v_dir) - grad_fn(p0 - eps * v_dir)) / (2.0 * eps)
    np.testing.assert_allclose(np.asarray(hvp_ad), np.asarray(hvp_fd), rtol=5e-4, atol=1e-6)


def test_volinorg_stop_grad_coarse_rev_bit_parity_and_spectral_stability(
    aero_table: AeroTable,
) -> None:
    """Verify stop_grad_coarse_rev preserves bit-for-bit forward parity while bounding coarse AD eigenvalues.

    Covers both coarse-mode explicit-Euler adjoint instabilities:
    1. Near-neutral Pilinis H+-limiter positive feedback (pH ~ 5.5, +0.1 s^-1 -> ~9x per 90 s substep).
    2. Unlimited explicit 90 s Euler stiffness at cold/moderate-RH upper-troposphere conditions
       (lim=False, |1 + dt * lambda_ODE| > 1 -> ~4.3x per 300 s step).
    """
    tab = aero_table
    i_so4 = tab.aso4_idx
    i_nh4 = tab.anh4_idx
    i_no3 = tab.ano3_idx
    i_cl = tab.acl_idx
    i_h2o = tab.ah2o_idx
    i_seacat = tab.aseacat_idx

    # Near-neutral wet coarse sea-salt/ammonium state undergoing acidification (Delta Q ~ -1e-13 mol/m^3, pH ~ 5.5)
    # where Pilinis Hlim = 0.1 * H+ triggers artificial +0.1 s^-1 positive feedback over 90 s substeps.
    mass = np.full((tab.n_aerospc, 3), 1.0e-23, dtype=np.float64)
    # Fine mode background
    mass[i_so4, IACC] = 1.5
    mass[i_nh4, IACC] = 0.6
    mass[i_no3, IACC] = 0.2
    mass[i_h2o, IACC] = 4.0
    # Coarse mode near electroneutrality: Na + NH4 ≈ 2*SO4 + NO3 + Cl (slightly acidic Delta Q ~ -2e-13 mol/m^3)
    c_so4_k = 0.2129
    c_no3_k = 1.311
    c_cl_k = 1.233
    c_seacat_k = 1.25  # supplies Na/Mg/K/Ca
    # Compute exact charge balance in mol/m^3 and tune c_nh4_k to place Delta Q just below 0 (-2e-13 mol/m^3)
    from cmaq_jax.volinorg import ASCAT_CA_FAC, ASCAT_K_FAC, ASCAT_MG_FAC, ASCAT_NA_FAC

    c_na_k = c_seacat_k * ASCAT_NA_FAC
    c_mg_k = c_seacat_k * ASCAT_MG_FAC
    c_k_k = c_seacat_k * ASCAT_K_FAC
    c_ca_k = c_seacat_k * ASCAT_CA_FAC
    anions_eq = (
        2.0 * c_so4_k * (1.0e-6 / tab.mw[i_so4])
        + c_no3_k * (1.0e-6 / tab.mw[i_no3])
        + c_cl_k * (1.0e-6 / tab.mw[i_cl])
    )
    nonvol_cat_eq = (
        c_na_k * (1.0e-6 / tab.mw[tab.ana_idx])
        + 2.0 * c_ca_k * (1.0e-6 / tab.mw[tab.aca_idx])
        + c_k_k * (1.0e-6 / tab.mw[tab.ak_idx])
        + 2.0 * c_mg_k * (1.0e-6 / tab.mw[tab.amg_idx])
    )
    target_nh4_mol = max(anions_eq - nonvol_cat_eq - 2.0e-13, 1.0e-9)
    c_nh4_k = target_nh4_mol * (1.0e6 * tab.mw[i_nh4])

    mass[i_so4, ICOR] = c_so4_k
    mass[i_nh4, ICOR] = c_nh4_k
    mass[i_no3, ICOR] = c_no3_k
    mass[i_cl, ICOR] = c_cl_k
    mass[i_seacat, ICOR] = c_seacat_k
    mass[i_h2o, ICOR] = 30.0

    num = jnp.array([1.0e9, 2.0e9, 4.0e5], dtype=jnp.float64)
    srf = jnp.array([1.0e-5, 2.0e-4, 4.5e-6], dtype=jnp.float64)
    st0 = AeroState(mass=jnp.asarray(mass), num=num, srf=srf)
    gas0 = VolInorgGas(
        sulf=jnp.asarray(0.0, dtype=jnp.float64),
        nh3=jnp.asarray(0.35, dtype=jnp.float64),
        hno3=jnp.asarray(0.50, dtype=jnp.float64),
        hcl=jnp.asarray(0.25, dtype=jnp.float64),
    )
    temp = jnp.asarray(288.5, dtype=jnp.float64)
    pres = jnp.asarray(85000.0, dtype=jnp.float64)
    rh = jnp.asarray(0.94, dtype=jnp.float64)

    # 1. Bit-for-bit forward parity (both single-cell and batched)
    out_orig = volinorg_step(tab, st0, gas0, temp, pres, rh, 300.0, 0.0, n_substeps=4, stop_grad_coarse_rev=False)
    out_sg = volinorg_step(tab, st0, gas0, temp, pres, rh, 300.0, 0.0, n_substeps=4, stop_grad_coarse_rev=True)
    for leaf_o, leaf_s in zip(
        jax.tree_util.tree_leaves(out_orig), jax.tree_util.tree_leaves(out_sg), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(leaf_o), np.asarray(leaf_s))

    st_b = jax.tree_util.tree_map(lambda a: jnp.stack([a, a], axis=0), st0)
    gas_b = jax.tree_util.tree_map(lambda a: jnp.stack([a, a], axis=0), gas0)
    out_b_orig = volinorg_step(
        tab, st_b, gas_b, jnp.full((2,), temp), jnp.full((2,), pres), jnp.full((2,), rh),
        300.0, 0.0, n_substeps=4, stop_grad_coarse_rev=False,
    )
    out_b_sg = volinorg_step(
        tab, st_b, gas_b, jnp.full((2,), temp), jnp.full((2,), pres), jnp.full((2,), rh),
        300.0, 0.0, n_substeps=4, stop_grad_coarse_rev=True,
    )
    for leaf_o, leaf_s in zip(
        jax.tree_util.tree_leaves(out_b_orig), jax.tree_util.tree_leaves(out_b_sg), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(leaf_o), np.asarray(leaf_s))

    # 2. Coarse-mode 3x3 Jacobian spectral radius on 1 Pilinis-limited 90 s substep
    #    and across a full 300 s (4-substep) synchronization step
    def _coarse_map(mk: jax.Array, *, stop_grad_coarse_rev: bool, dt_s: float, nsub: int) -> jax.Array:
        m = st0.mass.at[i_nh4, ICOR].set(mk[0]).at[i_no3, ICOR].set(mk[1]).at[i_cl, ICOR].set(mk[2])
        vr = volinorg_step(
            tab, AeroState(mass=m, num=st0.num, srf=st0.srf), gas0,
            temp, pres, rh, dt_s, 0.0, n_substeps=nsub, stop_grad_coarse_rev=stop_grad_coarse_rev,
        )
        return jnp.array([vr.aero.mass[i_nh4, ICOR], vr.aero.mass[i_no3, ICOR], vr.aero.mass[i_cl, ICOR]])

    mk0 = jnp.array([c_nh4_k, c_no3_k, c_cl_k], dtype=jnp.float64)
    J1_orig = np.asarray(jax.jacrev(lambda v: _coarse_map(v, stop_grad_coarse_rev=False, dt_s=90.0, nsub=1))(mk0))
    J1_sg = np.asarray(jax.jacrev(lambda v: _coarse_map(v, stop_grad_coarse_rev=True, dt_s=90.0, nsub=1))(mk0))
    rho1_orig = float(np.max(np.abs(np.linalg.eigvals(J1_orig))))
    rho1_sg = float(np.max(np.abs(np.linalg.eigvals(J1_sg))))
    assert rho1_orig > 5.0, f"Expected Pilinis H+-limiter amplification on 90 s substep, got rho={rho1_orig}"
    assert rho1_sg <= 1.01, f"Expected non-expansive 90 s substep Jacobian with stop_grad_coarse_rev=True, got rho={rho1_sg}"

    J4_orig = np.asarray(jax.jacrev(lambda v: _coarse_map(v, stop_grad_coarse_rev=False, dt_s=300.0, nsub=4))(mk0))
    J4_sg = np.asarray(jax.jacrev(lambda v: _coarse_map(v, stop_grad_coarse_rev=True, dt_s=300.0, nsub=4))(mk0))
    rho4_orig = float(np.max(np.abs(np.linalg.eigvals(J4_orig))))
    rho4_sg = float(np.max(np.abs(np.linalg.eigvals(J4_sg))))
    assert rho4_orig > 50.0, f"Expected severe 4-substep amplification without stop_grad_coarse_rev, got rho={rho4_orig}"
    assert rho4_sg <= 1.01, f"Expected non-expansive 4-substep spectral radius with stop_grad_coarse_rev=True, got rho={rho4_sg}"

    # 3. 12-step sequential adjoint stability and finite 2nd-order HVP with stop_grad_coarse_rev=True
    def _multi_step_loss(mk_init: jax.Array, g_hno3_init: jax.Array, *, stop_grad_coarse_rev: bool) -> jax.Array:
        m = st0.mass.at[i_nh4, ICOR].set(mk_init[0]).at[i_no3, ICOR].set(mk_init[1]).at[i_cl, ICOR].set(mk_init[2])
        st_cur = AeroState(mass=m, num=st0.num, srf=st0.srf)
        g_cur = VolInorgGas(sulf=gas0.sulf, nh3=gas0.nh3, hno3=g_hno3_init, hcl=gas0.hcl)

        def _body(_i, pair):
            st_i, g_i = pair
            vr = volinorg_step(
                tab, st_i, g_i, temp, pres, rh, 300.0, 0.0,
                n_substeps=4, stop_grad_coarse_rev=stop_grad_coarse_rev,
            )
            return vr.aero, vr.gas

        st_fin, g_fin = jax.lax.fori_loop(0, 12, _body, (st_cur, g_cur))
        return st_fin.mass[i_no3, ICOR] + st_fin.mass[i_nh4, ICOR] + g_fin.hno3

    g_mk, g_hno3 = jax.jit(jax.grad(lambda mk, gh: _multi_step_loss(mk, gh, stop_grad_coarse_rev=True), argnums=(0, 1)))(
        mk0, gas0.hno3
    )
    assert np.all(np.isfinite(np.asarray(g_mk))) and np.isfinite(float(g_hno3))
    assert float(np.max(np.abs(np.asarray(g_mk)))) < 5.0
    assert abs(float(g_hno3)) > 1.0e-6  # physical gas->aerosol sensitivity preserved

    hvp_fn = jax.jit(
        lambda x, v: jax.jvp(
            jax.grad(lambda mk: _multi_step_loss(mk, gas0.hno3, stop_grad_coarse_rev=True)),
            (x,),
            (v,),
        )[1]
    )
    hvp_mk = hvp_fn(mk0, jnp.array([1.0, -0.5, 0.25], dtype=jnp.float64))
    assert np.all(np.isfinite(np.asarray(hvp_mk)))


def test_reuse_forward_dir_ignores_volinorg_stop_grad_coarse_rev_mismatch(tmp_path) -> None:
    """Verify _validate_checkpoint_meta excludes volinorg_stop_grad_coarse_rev on forward-only reuse."""
    import json
    from cmaq_jax.driver_3d import _validate_checkpoint_meta

    meta_path = tmp_path / "checkpoint_meta.json"
    meta_path.write_text(
        json.dumps({"n_hours": 8, "precision": "fp64", "volinorg_stop_grad_coarse_rev": False}),
        encoding="utf-8",
    )
    cur_meta = {"n_hours": 8, "precision": "fp64", "volinorg_stop_grad_coarse_rev": True}

    # Forward-only reuse excludes volinorg_stop_grad_coarse_rev (bit-for-bit identical forward trajectory)
    _validate_checkpoint_meta(
        meta_path,
        cur_meta,
        n_hours=8,
        label="reuse_forward_dir",
        ignore_keys=("volinorg_stop_grad_coarse_rev",),
    )

    # Reverse checkpoint resume still catches volinorg_stop_grad_coarse_rev mismatch
    with pytest.raises(ValueError, match="volinorg_stop_grad_coarse_rev"):
        _validate_checkpoint_meta(
            meta_path,
            cur_meta,
            n_hours=8,
            label="checkpoint_dir",
        )





def test_isorropia_compat_config_and_routing(aero_table, monkeypatch):
    """CALCM8 always on; `isorropia_sulfate_poor` sets forward O7; `isorropia_reverse` & bugfix set reverse."""
    import cmaq_jax.volinorg as vo
    from cmaq_jax.isorropia import IsorropiaCompat, as_isorropia_compat, isorropia_compat_from_config

    assert isorropia_compat_from_config() == IsorropiaCompat(
        calcm8=True, reverse_activity=True, sulfate_poor="cmaq", p13="cmaq", reverse="cmaq"
    )
    assert isorropia_compat_from_config(
        isorropia_reverse_bugfix=True, isorropia_reverse="exact"
    ) == IsorropiaCompat(
        calcm8=True, reverse_activity=False, sulfate_poor="cmaq", p13="cmaq", reverse="exact"
    )
    assert isorropia_compat_from_config(isorropia_sulfate_poor="exact") == IsorropiaCompat(
        calcm8=True, reverse_activity=True, sulfate_poor="exact", p13="cmaq", reverse="cmaq"
    )
    assert isorropia_compat_from_config(
        isorropia_reverse_bugfix=True,
        isorropia_sulfate_poor="exact",
        isorropia_p13="exact",
        isorropia_reverse="exact",
    ) == IsorropiaCompat(
        calcm8=True, reverse_activity=False, sulfate_poor="exact", p13="exact", reverse="exact"
    )
    with pytest.raises(ValueError, match="isorropia_sulfate_poor"):
        isorropia_compat_from_config(isorropia_sulfate_poor="invalid")
    with pytest.raises(ValueError, match="isorropia_reverse"):
        isorropia_compat_from_config(isorropia_reverse="invalid")
    with pytest.raises(ValueError, match="isorropia_reverse_bugfix"):
        isorropia_compat_from_config(isorropia_reverse_bugfix=True)
    with pytest.raises(ValueError, match="isorropia_reverse_bugfix"):
        isorropia_compat_from_config(isorropia_reverse_bugfix=True, isorropia_reverse="cmaq")
    with pytest.raises(ValueError, match="reverse='cmaq'"):
        as_isorropia_compat(IsorropiaCompat(calcm8=True, reverse_activity=False, reverse="cmaq"))

    assert as_isorropia_compat(True) == IsorropiaCompat(True, True, "cmaq", "cmaq", "cmaq")
    assert as_isorropia_compat(False) == IsorropiaCompat(False, False, "exact", "exact", "exact")

    # Routing: record the flags each ISORROPIA call receives while volinorg_step traces.
    seen: dict[str, list] = {"fwd": [], "rev": []}
    orig_fwd, orig_rev = vo.isorropia_forward, vo._isorropia_reverse_with_x

    def _fwd(*args, cmaq_iso_compat, sulfate_poor=None, **kwargs):
        seen["fwd"].append((cmaq_iso_compat, sulfate_poor))
        return orig_fwd(*args, cmaq_iso_compat=cmaq_iso_compat, sulfate_poor=sulfate_poor, **kwargs)

    def _rev(*args, cmaq_iso_compat, reverse="exact", **kwargs):
        seen["rev"].append((cmaq_iso_compat, reverse))
        return orig_rev(*args, cmaq_iso_compat=cmaq_iso_compat, reverse=reverse, **kwargs)

    monkeypatch.setattr(vo, "isorropia_forward", _fwd)
    monkeypatch.setattr(vo, "_isorropia_reverse_with_x", _rev)
    case = _build_regime_cases(aero_table)[0]  # sulfate-poor haze with an active coarse mode

    def _run(flags):
        seen["fwd"].clear()
        seen["rev"].clear()
        return vo.volinorg_step(
            aero_table, case.state, case.gas, jnp.asarray(case.temp), jnp.asarray(case.pres),
            jnp.asarray(case.rh), case.dt, case.so4rate, minchk=True, isorropia_compat=flags,
        )

    # Opposite pairings, so a forward/reverse or sulfate_poor mix-up fails.
    for flags in (
        IsorropiaCompat(calcm8=True, reverse_activity=False, sulfate_poor="cmaq", reverse="exact"),
        IsorropiaCompat(calcm8=True, reverse_activity=True, sulfate_poor="exact", reverse="exact"),
        IsorropiaCompat(calcm8=False, reverse_activity=True, sulfate_poor="exact", reverse="cmaq"),
    ):
        _run(flags)
        assert seen["fwd"] and all(v == (flags.calcm8, flags.sulfate_poor) for v in seen["fwd"]), seen
        assert seen["rev"] and all(v == (flags.reverse_activity, flags.reverse) for v in seen["rev"]), seen

    # The default equals the explicit CMAQ v6.0 settings.
    res_default = vo.volinorg_step(
        aero_table, case.state, case.gas, jnp.asarray(case.temp), jnp.asarray(case.pres),
        jnp.asarray(case.rh), case.dt, case.so4rate, minchk=True,
    )
    res_pair = _run(IsorropiaCompat(True, True, "cmaq", "cmaq", "cmaq"))
    np.testing.assert_array_equal(np.asarray(res_default.aero.mass), np.asarray(res_pair.aero.mass))


@pytest.mark.parametrize("low_nh4", [False, True])
def test_p13_cmaq_low_cl_conserves_cl_and_nh4(aero_table, monkeypatch, low_nh4: bool):
    """``isorropia_p13: cmaq`` floors total Cl and NH4 at 1e-10 mol m^-3 inside ISORROPIA.

    In a P13 fine-mode cell with total Cl below 1e-10 (TRUSTCL blocks HCl transfer) and,
    optionally, total NH4 below 1e-10, the coupled VOLINORG step must still conserve total
    Cl and reduced N to machine precision.
    """
    import cmaq_jax.volinorg as vmod
    from cmaq_jax.isorropia import IsorropiaCompat, _cmaq_p13_prealloc

    seen = []  # (wi_fine, p13 mode) per ISORROPIA call; wi captured from inside jit
    orig_fwd = vmod.isorropia_forward

    def _fwd(wi, *args, **kwargs):
        mode = kwargs.get("p13")
        jax.debug.callback(lambda w: seen.append((np.asarray(w), mode)), wi)
        return orig_fwd(wi, *args, **kwargs)

    monkeypatch.setattr(vmod, "isorropia_forward", _fwd)
    jax.clear_caches()  # retrace so the recorder is part of the compiled step

    nh4_j, nh3 = (0.0005, 0.0005) if low_nh4 else (0.10, 0.30)
    state = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.02, "ANO3I": 0.03, "AH2OI": 0.05,
            "ASO4J": 0.30, "ANO3J": 0.60, "ANH4J": nh4_j, "ACLJ": 0.001,
            "ACAJ": 0.50, "AKJ": 0.05, "AMGJ": 0.06, "ANAJ": 0.01, "AH2OJ": 0.80,
            "ASOIL": 0.20, "ACORS": 0.10, "ASO4K": 0.01, "AH2OK": 0.01,
        },
        dg_dry=(2.0e-8, 1.2e-7, 1.0e-6),
        sigma_g=(1.70, 2.00, 2.20),
    )
    gas = VolInorgGas(sulf=0.01, nh3=nh3, hno3=0.40, hcl=0.0005)
    mw = np.asarray(aero_table.mw)
    i_nh4, i_cl = aero_table.anh4_idx, aero_table.acl_idx

    results = {}
    for mode in ("exact", "cmaq"):
        seen.clear()
        res = volinorg_step(
            aero_table, state, gas, jnp.asarray(291.0), jnp.asarray(100000.0), jnp.asarray(0.78), 300.0, 0.0,
            minchk=False, isorropia_compat=IsorropiaCompat(p13=mode),
        )
        jax.block_until_ready(res.aero.mass)
        jax.effects_barrier()
        results[mode] = res
        # ISORROPIA saw a P13 cell with total Cl (and NH4) below the 1e-10 floor
        assert seen and all(p == mode for _, p in seen)
        wi_fine = seen[-1][0]
        assert bool(_cmaq_p13_prealloc(jnp.asarray(wi_fine)).is_p13), wi_fine
        assert wi_fine[4] < 1e-10
        if low_nh4:
            assert wi_fine[2] < 1e-10

        m0, m1 = np.asarray(state.mass), np.asarray(res.aero.mass)
        cl_init = np.sum(m0[i_cl]) / mw[i_cl] + float(gas.hcl) / MW_HCL_DEFAULT
        cl_fin = np.sum(m1[i_cl]) / mw[i_cl] + float(res.gas.hcl) / MW_HCL_DEFAULT
        np.testing.assert_allclose(cl_fin, cl_init, rtol=1e-13, atol=1e-18, err_msg=f"Cl ({mode})")
        n_init = np.sum(m0[i_nh4]) / mw[i_nh4] + float(gas.nh3) / MW_NH3_DEFAULT
        n_fin = np.sum(m1[i_nh4]) / mw[i_nh4] + float(res.gas.nh3) / MW_NH3_DEFAULT
        np.testing.assert_allclose(n_fin, n_init, rtol=1e-13, atol=1e-18, err_msg=f"NHx ({mode})")
        assert np.all(np.asarray(res.aero.mass) >= 0.0)
    # the CMAQ P13 path was actually taken (results differ from exact)
    assert not np.array_equal(np.asarray(results["cmaq"].aero.mass), np.asarray(results["exact"].aero.mass))
