"""Verification suite for CMAQ v6.0 ``ACM_AE7`` aqueous chemistry & wet scavenging.

Tests:
1. Bit-faithful ``< 1e-11`` forward parity against untouched CMAQ v6.0 Fortran
   (``getalpha.F``, ``scavwdep.F``, ``aqchem.F``, ``aq_map.F``, ``AQ_DATA.F``, ``hlconst.F``)
   compiled with ``gfortran -O2 -freal-4-real-8``.
2. 1st- and 2nd-order AD parity (``jax.grad``, ``jax.jvp``, ``jvp(jvp)``, ``jvp(grad)``)
   against central finite differences on ``solve_cloud_ph``, ``getalpha``, ``scavwdep``,
   and full ``aqchem``.
3. Convergence guardrail (``AqChemResult.converged`` + ``equinox.error_if``).
4. Physics invariants: Sulfur, Nitrogen (NO3 & NHx), Chloride, and Carbon (GLY/MGLY -> 4% ORGC)
   mass conservation, non-negativity, and zero-precip wetdep invariants.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from cmaq_jax.aero_data import IACC, IAIT, ICOR, N_MODE, load_aero_table
from cmaq_jax.aq_data import (
    LANTH,
    LCA,
    LCL,
    LCO2,
    LEC,
    LFE,
    LFOA,
    LGLY,
    LH2O2,
    LH2SO4,
    LHCL,
    LHNO3,
    LHO,
    LK,
    LMG,
    LMGLY,
    LMHP,
    LMN,
    LN2O5,
    LNA,
    LNH3,
    LNH4,
    LNO3,
    LNUM,
    LO3,
    LORGC,
    LPAA,
    LPHG,
    LPOA,
    LPRI,
    LSEAS,
    LSO2,
    LSO4,
    LSOA,
    LSOIL,
    LSRF,
    LTRACER,
    N_AQ_AER,
    N_AQ_GAS,
    AqDataTable,
    build_aq_data_table,
    parse_ae_nml_cloud,
    parse_gc_or_nr_nml,
)
from cmaq_jax.aqchem import (
    MOLVOL,
    STDATMPA,
    STDTEMP,
    aq_map_step,
    aqchem,
    getalpha,
    scavwdep,
    solve_cloud_ph,
)
from cmaq_jax.m3dry import DEFAULT_GC_NML_PATH, DEFAULT_NR_NML_PATH
from cmaq_jax.aero_data import DEFAULT_AE_NML_PATH, MODE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_DIR = REPO_ROOT / "reference" / "fortran_aqchem"
FORTRAN_BIN = FORTRAN_DIR / "build" / "eval_aqchem"


@pytest.fixture(scope="module")
def aq_table() -> AqDataTable:
    return build_aq_data_table()


@pytest.fixture(scope="module")
def fortran_bin() -> Path:
    if not FORTRAN_BIN.exists():
        if not FORTRAN_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(["make", "-C", str(FORTRAN_DIR)], check=True)
    assert FORTRAN_BIN.exists(), f"Missing Fortran binary: {FORTRAN_BIN}"
    return FORTRAN_BIN


@pytest.fixture(scope="module")
def fortran_meta_file(tmp_path_factory, aq_table: AqDataTable) -> Path:
    """Write CGRID & AERO_DATA metadata file consumed by ``eval_aqchem`` stubs."""
    meta = tmp_path_factory.mktemp("aq_meta") / "cgrid_meta.txt"
    aero_table = load_aero_table(DEFAULT_AE_NML_PATH)
    gc_rows = parse_gc_or_nr_nml(DEFAULT_GC_NML_PATH)
    ae_rows = parse_ae_nml_cloud(DEFAULT_AE_NML_PATH)
    nr_rows = parse_gc_or_nr_nml(DEFAULT_NR_NML_PATH)

    cgrid_idx = aq_table.cgrid_index
    lines: list[str] = [
        f"{aq_table.n_gc} {aq_table.n_ae} {aq_table.n_nr} {aero_table.n_aerospc}"
    ]

    for r in gc_rows:
        scav_s = r.scav_surr if r.scav_surr else "-"
        aq_s = r.aq_surr if r.aq_surr else "-"
        lines.append(f"1 '{r.name}' {r.molwt:.12g} '{scav_s}' {r.scav_fac:.12g} '{aq_s}'")

    for row in ae_rows:
        for im in range(N_MODE):
            if not row.modes[im]:
                continue
            if row.bulkname == "NUM":
                cname = ("NUMATKN", "NUMACC", "NUMCOR")[im]
            elif row.bulkname == "SRF":
                cname = ("SRFATKN", "SRFACC", "SRFCOR")[im]
            elif im == ICOR and row.bulkname in ("ACORS", "ASOIL", "ASEACAT", "ADE_CORS"):
                cname = row.bulkname
            else:
                cname = f"{row.bulkname}{('I', 'J', 'K')[im]}"
            scav_s = f"{row.scav_surr}_{MODE_NAMES[im]}" if row.scav_surr else "-"
            aq_s = f"{row.aq_surr}_{MODE_NAMES[im]}" if row.aq_surr else "-"
            lines.append(f"2 '{cname}' {row.molwt:.12g} '{scav_s}' {row.scav_fac:.12g} '{aq_s}'")

    for r in nr_rows:
        scav_s = r.scav_surr if r.scav_surr else "-"
        aq_s = r.aq_surr if r.aq_surr else "-"
        lines.append(f"3 '{r.name}' {r.molwt:.12g} '{scav_s}' {r.scav_fac:.12g} '{aq_s}'")

    aero_mw = np.asarray(aero_table.mw, dtype=np.float64)
    aero_dens = np.asarray(aero_table.density, dtype=np.float64)
    aero_tr = np.asarray(aero_table.is_tracer, dtype=np.bool_)
    aero_nm2 = np.asarray(aero_table.no_m2wet, dtype=np.bool_)
    aero_pres = np.asarray(aero_table.mode_present, dtype=np.bool_)

    for s in range(aero_table.n_aerospc):
        bulk = aero_table.species[s]
        parts = [
            f"'{bulk}'",
            f"{aero_mw[s]:.12g}",
            f"{aero_dens[s]:.12g}",
            f"{int(aero_tr[s])}",
            f"{int(aero_nm2[s])}",
        ]
        for m in range(N_MODE):
            if aero_pres[s, m]:
                mname = aero_table.modal_name(s, m)
                idx1 = cgrid_idx[mname] + 1
                parts.append(f"'{mname}' {idx1}")
            else:
                parts.append("'-' 0")
        lines.append(" ".join(parts))

    anum = np.asarray(aq_table.aeronum_idx) + 1
    asrf = np.asarray(aq_table.aerosrf_idx) + 1
    mnum = np.asarray(aq_table.aeromode_min_num)
    mm2 = np.asarray(aq_table.aeromode_min_m2)
    lines.append(f"{anum[0]} {anum[1]} {anum[2]}")
    lines.append(f"{asrf[0]} {asrf[1]} {asrf[2]}")
    lines.append(f"{mnum[0]:.17e} {mnum[1]:.17e} {mnum[2]:.17e}")
    lines.append(f"{mm2[0]:.17e} {mm2[1]:.17e} {mm2[2]:.17e}")

    meta.write_text("\n".join(lines) + "\n")
    return meta


def _max_rel_err(actual: np.ndarray, expected: np.ndarray, atol: float = 1.0e-30) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    denom = np.maximum(np.abs(expected), atol)
    # Ignore negligible sub-atol noise when expected == 0 and actual == 0
    mask = (np.abs(expected) > atol) | (np.abs(actual) > atol)
    if not np.any(mask):
        return 0.0
    return float(np.max(np.abs(actual[mask] - expected[mask]) / denom[mask]))


def _make_base_aqchem_state() -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Return a realistic warm precipitating continental cloud state."""
    met = dict(
        temp=282.5,
        pres_pa=85000.0,
        taucld=3600.0,
        prcrate=2.5,
        wcavg=0.5e-3,
        wtavg=0.6e-3,
        airm=45000.0,  # ~1.2 km cloud column [mol m^-2]
        alfa0=1.2e-4,
        alfa2=1.2e-4,
        alfa3=1.2e-4,
        cosz=0.65,
    )
    gas = np.zeros(N_AQ_GAS, dtype=np.float64)
    gas[LSO2] = 3.0e-9
    gas[LHNO3] = 1.5e-9
    gas[LN2O5] = 1.0e-11
    gas[LCO2] = 340.0e-6
    gas[LNH3] = 2.0e-9
    gas[LH2O2] = 1.2e-9
    gas[LO3] = 45.0e-9
    gas[LFOA] = 0.4e-9
    gas[LMHP] = 0.3e-9
    gas[LPAA] = 0.1e-9
    gas[LH2SO4] = 2.0e-11
    gas[LHCL] = 0.5e-9
    gas[LGLY] = 0.2e-9
    gas[LMGLY] = 0.15e-9
    gas[LHO] = 1.0e-13

    aer = np.zeros((N_AQ_AER, N_MODE), dtype=np.float64)
    aer[LSO4, IAIT] = 0.08e-9
    aer[LSO4, IACC] = 0.9e-9
    aer[LSO4, ICOR] = 0.05e-9
    aer[LNH4, IAIT] = 0.10e-9
    aer[LNH4, IACC] = 1.4e-9
    aer[LNH4, ICOR] = 0.02e-9
    aer[LNO3, IAIT] = 0.02e-9
    aer[LNO3, IACC] = 0.3e-9
    aer[LNO3, ICOR] = 0.06e-9
    aer[LSOA, IAIT] = 0.01e-9
    aer[LSOA, IACC] = 0.25e-9
    aer[LORGC, IACC] = 0.02e-9
    aer[LPOA, IAIT] = 0.04e-9
    aer[LPOA, IACC] = 0.3e-9
    aer[LEC, IAIT] = 0.05e-9
    aer[LEC, IACC] = 0.2e-9
    aer[LPRI, IAIT] = 0.03e-9
    aer[LPRI, IACC] = 0.15e-9
    aer[LNA, IAIT] = 0.01e-9
    aer[LNA, IACC] = 0.12e-9
    aer[LCL, IAIT] = 0.01e-9
    aer[LCL, IACC] = 0.10e-9
    aer[LCL, ICOR] = 0.08e-9
    aer[LCA, IACC] = 0.04e-9
    aer[LMG, IACC] = 0.02e-9
    aer[LK, IACC] = 0.03e-9
    aer[LFE, IACC] = 0.015e-9
    aer[LMN, IACC] = 0.002e-9
    aer[LSOIL, ICOR] = 0.20e-9
    aer[LANTH, ICOR] = 0.10e-9
    aer[LSEAS, ICOR] = 0.15e-9
    aer[LTRACER, IAIT] = 0.005e-9
    aer[LTRACER, IACC] = 0.02e-9
    aer[LTRACER, ICOR] = 0.01e-9
    aer[LPHG, IAIT] = 1.0e-14
    aer[LPHG, IACC] = 3.0e-14
    aer[LPHG, ICOR] = 1.0e-14
    aer[LNUM, IAIT] = 2.0e7
    aer[LNUM, IACC] = 4.0e6
    aer[LNUM, ICOR] = 1.0e4
    aer[LSRF, IAIT] = 5.0e-7
    aer[LSRF, IACC] = 2.0e-6
    aer[LSRF, ICOR] = 3.0e-7
    return met, gas, aer


def _build_aqchem_regimes() -> list[tuple[str, dict[str, float], np.ndarray, np.ndarray]]:
    """Build 10 diverse cloud regimes covering all chemistry & thermodynamic branches."""
    cases: list[tuple[str, dict[str, float], np.ndarray, np.ndarray]] = []

    # 1. Acidic cloud (high SO2/HNO3/H2SO4, low NH3)
    m, g, a = _make_base_aqchem_state()
    g[LSO2] = 15.0e-9; g[LHNO3] = 8.0e-9; g[LH2SO4] = 1.0e-9; g[LNH3] = 0.05e-9
    a[LSO4, IACC] = 4.0e-9; a[LNH4, IACC] = 0.2e-9
    cases.append(("acidic", m, g, a))

    # 2. Neutral balanced cloud
    m, g, a = _make_base_aqchem_state()
    cases.append(("neutral", m, g, a))

    # 3. NH3-rich alkaline cloud (O3 oxidation dominates)
    m, g, a = _make_base_aqchem_state()
    g[LNH3] = 25.0e-9; g[LSO2] = 2.0e-9; g[LHNO3] = 0.2e-9; g[LO3] = 70.0e-9
    a[LSO4, IACC] = 0.2e-9; a[LNH4, IACC] = 3.0e-9; a[LCA, IACC] = 0.8e-9
    cases.append(("nh3_rich", m, g, a))

    # 4. High-SO2 / H2O2-dominated cloud
    m, g, a = _make_base_aqchem_state()
    g[LSO2] = 25.0e-9; g[LH2O2] = 12.0e-9; g[LO3] = 5.0e-9
    cases.append(("high_so2_h2o2", m, g, a))

    # 5. High-O3 cloud
    m, g, a = _make_base_aqchem_state()
    g[LSO2] = 5.0e-9; g[LH2O2] = 0.01e-9; g[LO3] = 150.0e-9; g[LNH3] = 8.0e-9
    cases.append(("high_o3", m, g, a))

    # 6. Low-LWC concentrated fog/cloud (high ionic strength)
    m, g, a = _make_base_aqchem_state()
    m["wcavg"] = 0.04e-3; m["wtavg"] = 0.045e-3; m["prcrate"] = 0.2
    a[LSO4, IACC] = 5.0e-9; a[LNA, IACC] = 3.0e-9; a[LCL, IACC] = 3.0e-9
    cases.append(("low_lwc_high_stion", m, g, a))

    # 7. Heavy precipitating convective cloud
    m, g, a = _make_base_aqchem_state()
    m["prcrate"] = 18.0; m["wcavg"] = 1.4e-3; m["wtavg"] = 1.8e-3; m["taucld"] = 1800.0
    cases.append(("heavy_precip", m, g, a))

    # 8. Non-precipitating stratiform cloud (prcrate = 0)
    m, g, a = _make_base_aqchem_state()
    m["prcrate"] = 0.0; m["taucld"] = 1800.0
    cases.append(("non_precip", m, g, a))

    # 9. Nighttime Fe/Mn-catalyzed cloud (cosz <= 0 -> FE_III = 0.9)
    m, g, a = _make_base_aqchem_state()
    m["cosz"] = -0.45
    g[LH2O2] = 0.0; g[LO3] = 1.0e-9; g[LSO2] = 12.0e-9
    a[LFE, IACC] = 0.4e-9; a[LMN, IACC] = 0.08e-9; a[LSOIL, ICOR] = 3.0e-9; a[LANTH, ICOR] = 2.0e-9
    cases.append(("night_femn", m, g, a))

    # 10. High GLY/MGLY aqueous SOA + coarse redistribution guard (NO3COR > NO3, CLCOR > CL, NH4COR > NH4)
    m, g, a = _make_base_aqchem_state()
    g[LGLY] = 3.0e-9; g[LMGLY] = 2.5e-9; g[LHO] = 4.0e-13
    g[LHNO3] = 0.0; a[LNO3, IACC] = 0.01e-9; a[LNO3, ICOR] = 1.5e-9
    g[LHCL] = 0.0; a[LCL, IACC] = 0.01e-9; a[LCL, ICOR] = 1.2e-9
    g[LNH3] = 0.0; a[LNH4, IACC] = 0.01e-9; a[LNH4, ICOR] = 0.8e-9
    m["alfa3"] = 5.0e-4
    cases.append(("aq_soa_and_coarse_guard", m, g, a))

    return cases


# ---------------------------------------------------------------------------
# 1. GETALPHA Fortran parity
# ---------------------------------------------------------------------------
def test_getalpha_fortran_parity(fortran_bin: Path):
    rows = np.array(
        [
            # numi [#/m3], massi [ug/m3], surfi [m2/m3], lwc [kg/m3], temp [K], pres [Pa], rhoair [kg/m3]
            [2.0e9, 0.5, 4.0e-5, 0.5e-3, 280.0, 85000.0, 1.05],  # standard
            [5.0e9, 1.2, 8.0e-5, 4.5e-3, 275.0, 75000.0, 0.95],  # LWC > 3e-3 cap
            [1.0e8, 0.1, 0.0, 0.2e-3, 285.0, 92000.0, 1.12],  # surfi == 0 (default sigma_g)
            [1.0e9, 0.5, 1.0e-3, 1.0e-3, 278.0, 82000.0, 1.02],  # clamped MIN_SIGMA_G
            [1.0e9, 0.5, 1.0e-7, 1.0e-3, 278.0, 82000.0, 1.02],  # clamped MAX_SIGMA_G
            [0.0, 0.5, 4.0e-5, 0.5e-3, 280.0, 85000.0, 1.05],  # inactive numi == 0
            [2.0e9, 5.0e-7, 4.0e-5, 0.5e-3, 280.0, 85000.0, 1.05],  # inactive massi <= 1e-6
            [2.0e9, 0.5, 4.0e-5, 0.0, 280.0, 85000.0, 1.05],  # inactive lwc == 0
        ],
        dtype=np.float64,
    )
    stdin_lines = [str(len(rows))] + [
        " ".join(f"{v:.17e}" for v in row) for row in rows
    ]
    proc = subprocess.run(
        [str(fortran_bin), "getalpha"],
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    ref = np.array(
        [[float(tok) for tok in line.split()] for line in proc.stdout.strip().splitlines()],
        dtype=np.float64,
    )

    a0, a2, a3 = jax.jit(getalpha)(
        rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5], rows[:, 6]
    )
    got = np.stack([np.asarray(a0), np.asarray(a2), np.asarray(a3)], axis=-1)
    rel = _max_rel_err(got, ref)
    assert rel < 1.0e-13, f"getalpha max rel err {rel:.3e} >= 1e-13"
    assert np.all(got[5:] == 0.0)


# ---------------------------------------------------------------------------
# 2. SCAVWDEP Fortran parity
# ---------------------------------------------------------------------------
def _make_sample_polc(aq_table: AqDataTable, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    polc = np.zeros(aq_table.n_cgrid, dtype=np.float64)
    idx = aq_table.cgrid_index
    # Populate all GC and NR with realistic mixing ratios
    polc[: aq_table.n_gc] = 10.0 ** rng.uniform(-12.0, -8.5, size=aq_table.n_gc)
    polc[aq_table.nr_start :] = 10.0 ** rng.uniform(-11.5, -8.5, size=aq_table.n_nr)
    # Populate AE mass species [mol/mol]
    polc[aq_table.ae_start : aq_table.nr_start] = 10.0 ** rng.uniform(
        -12.5, -9.5, size=aq_table.n_ae
    )
    # Prominent species
    for name, val in [
        ("SO2", 4.0e-9),
        ("O3", 50.0e-9),
        ("H2O2", 1.5e-9),
        ("HNO3", 2.0e-9),
        ("N2O5", 2.0e-11),
        ("HCL", 0.6e-9),
        ("NH3", 3.0e-9),
        ("GLY", 0.3e-9),
        ("MGLY", 0.2e-9),
        ("OH", 1.0e-13),
        ("FACD", 0.5e-9),
        ("MEPX", 0.3e-9),
        ("PACD", 0.1e-9),
        ("SULF", 2.0e-11),
        ("ASO4I", 1.0e-10),
        ("ASO4J", 1.2e-9),
        ("ASO4K", 8.0e-11),
        ("ANH4I", 1.2e-10),
        ("ANH4J", 1.8e-9),
        ("ANH4K", 3.0e-11),
        ("ANO3I", 3.0e-11),
        ("ANO3J", 5.0e-10),
        ("ANO3K", 1.0e-10),
        ("ANAI", 2.0e-11),
        ("ANAJ", 2.0e-10),
        ("ACLI", 2.0e-11),
        ("ACLJ", 1.5e-10),
        ("ACLK", 1.2e-10),
        ("ASOIL", 3.0e-10),
        ("ACORS", 1.5e-10),
        ("ASEACAT", 2.0e-10),
        ("NUMATKN", 6.0e7),
        ("NUMACC", 1.0e7),
        ("NUMCOR", 2.0e4),
        ("SRFATKN", 1.5e-6),
        ("SRFACC", 5.0e-6),
        ("SRFCOR", 8.0e-7),
    ]:
        if name in idx:
            polc[idx[name]] = val
    return polc


def test_scavwdep_fortran_parity(
    aq_table: AqDataTable, fortran_bin: Path, fortran_meta_file: Path
):
    polc1 = _make_sample_polc(aq_table, seed=1)
    polc2 = _make_sample_polc(aq_table, seed=2)
    cases = [
        # tbarc, pbarc, wcbar, wtbar, cthk1, airm [mol/m^2], prate1, taucld, polc
        (281.0, 84000.0, 0.55e-3, 0.65e-3, 1200.0, 44000.0, 4.0, 3600.0, polc1),
        (274.0, 76000.0, 0.30e-3, 0.45e-3, 900.0, 31000.0, 0.0, 1800.0, polc2),
    ]
    stdin_lines = [str(len(cases))]
    for t, p, wc, wt, cthk, airm, pr, tau, polc in cases:
        stdin_lines.append(
            f"{t:.17e} {p:.17e} {wc:.17e} {wt:.17e} {cthk:.17e} {airm:.17e} {pr:.17e} {tau:.17e}"
        )
        stdin_lines.append(" ".join(f"{v:.17e}" for v in polc))

    proc = subprocess.run(
        [str(fortran_bin), "scavwdep", str(fortran_meta_file)],
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == 3 * len(cases)

    for ic, (t, p, wc, wt, cthk, airm, pr, tau, polc) in enumerate(cases):
        ref_alfa = np.array([float(x) for x in out_lines[3 * ic].split()])
        ref_cend = np.array([float(x) for x in out_lines[3 * ic + 1].split()])
        ref_remov = np.array([float(x) for x in out_lines[3 * ic + 2].split()])

        res = jax.jit(scavwdep)(
            aq_table,
            jnp.asarray(polc),
            jnp.asarray(t),
            jnp.asarray(p),
            jnp.asarray(wc),
            jnp.asarray(wt),
            jnp.asarray(cthk),
            jnp.asarray(airm),
            jnp.asarray(pr),
            jnp.asarray(tau),
        )
        got_alfa = np.array([float(res.alfa0), float(res.alfa2), float(res.alfa3)])
        non_ait = ~np.asarray(aq_table.scav_is_aitken)
        # Non-Aitken (gas, NR, Accum, Coarse) match untouched scavwdep.F to machine precision
        # (for barely soluble gases with ALFA*TAUCLD ~ 1e-9, bound REMOV error by 1e-14 * POLC * AIRM).
        assert _max_rel_err(np.asarray(res.cend)[non_ait], ref_cend[non_ait]) < 1.0e-13
        remov_tol = 1.0e-13 * np.abs(ref_remov[non_ait]) + 1.0e-14 * np.abs(polc[non_ait] * airm)
        assert np.all(np.abs(np.asarray(res.remov)[non_ait] - ref_remov[non_ait]) <= remov_tol)
        # scavwdep.F L326 explicitly casts MASAKN = REAL(MASAKN_D, 4) (float32, eps=1.19e-7);
        # verify float64 JAX stays within float32 precision (<1e-7) AND matches to <1e-13
        # when given the identical float32-cast MASAKN.
        assert _max_rel_err(got_alfa, ref_alfa) < 1.0e-7
        assert _max_rel_err(np.asarray(res.cend)[~non_ait], ref_cend[~non_ait]) < 1.0e-7
        assert _max_rel_err(np.asarray(res.remov)[~non_ait], ref_remov[~non_ait]) < 1.0e-7

        mol_air_m3 = airm / cthk
        rhoair = mol_air_m3 * 28.9628 * 1.0e-3
        numakn = float(np.sum(np.where(np.asarray(aq_table.ait_num_mask), polc, 0.0))) * mol_air_m3
        masakn_f32 = float(
            np.float32(
                np.sum(
                    np.where(
                        np.asarray(aq_table.ait_mass_mask),
                        polc * np.asarray(aq_table.cgrid_mw),
                        0.0,
                    )
                )
                * mol_air_m3
                * 1.0e6
            )
        )
        srfakn = float(np.sum(np.where(np.asarray(aq_table.ait_srf_mask), polc, 0.0))) * mol_air_m3
        a0_f32, a2_f32, a3_f32 = getalpha(numakn, masakn_f32, srfakn, wc, t, p, rhoair)
        assert _max_rel_err(np.array([float(a0_f32), float(a2_f32), float(a3_f32)]), ref_alfa) < 1.0e-13


# ---------------------------------------------------------------------------
# 3. AQCHEM Fortran parity across 10 cloud regimes
# ---------------------------------------------------------------------------
def test_aqchem_fortran_parity_all_regimes(aq_table: AqDataTable, fortran_bin: Path):
    regimes = _build_aqchem_regimes()
    stdin_lines = [str(len(regimes))]
    for _name, m, g, a in regimes:
        stdin_lines.append(
            " ".join(
                f"{m[k]:.17e}"
                for k in (
                    "temp",
                    "pres_pa",
                    "taucld",
                    "prcrate",
                    "wcavg",
                    "wtavg",
                    "airm",
                    "alfa0",
                    "alfa2",
                    "alfa3",
                    "cosz",
                )
            )
        )
        stdin_lines.append(" ".join(f"{v:.17e}" for v in g))
        for i in range(N_AQ_AER):
            stdin_lines.append(" ".join(f"{a[i, im]:.17e}" for im in range(N_MODE)))

    proc = subprocess.run(
        [str(fortran_bin), "aqchem"],
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    stride = 1 + 1 + 1 + N_AQ_AER + N_AQ_AER + 1
    assert len(out_lines) == stride * len(regimes)

    # Batch-evaluate all 10 regimes in one vmap/jit call
    def _stack(key: str) -> jnp.ndarray:
        return jnp.array([m[key] for _, m, _, _ in regimes], dtype=jnp.float64)

    gas_batch = jnp.array([g for _, _, g, _ in regimes], dtype=jnp.float64)
    aer_batch = jnp.array([a for _, _, _, a in regimes], dtype=jnp.float64)

    res = jax.jit(
        lambda *args: aqchem(
            aq_table, *args, max_substeps=256, smooth_ph=False, check_convergence=True
        )
    )(
        _stack("temp"),
        _stack("pres_pa"),
        _stack("taucld"),
        _stack("prcrate"),
        _stack("wcavg"),
        _stack("wtavg"),
        _stack("airm"),
        _stack("alfa0"),
        _stack("alfa2"),
        _stack("alfa3"),
        gas_batch,
        aer_batch,
        _stack("cosz"),
    )
    assert bool(np.all(np.asarray(res.converged)))

    worst = 0.0
    for ic, (name, _m, g_init, a_init) in enumerate(regimes):
        base = ic * stride
        hp_ref, beta_ref = [float(x) for x in out_lines[base].split()]
        gas_ref = np.array([float(x) for x in out_lines[base + 1].split()])
        gwd_ref = np.array([float(x) for x in out_lines[base + 2].split()])
        aer_ref = np.array(
            [
                [float(x) for x in out_lines[base + 3 + i].split()]
                for i in range(N_AQ_AER)
            ]
        )
        awd_ref = np.array(
            [
                [float(x) for x in out_lines[base + 3 + N_AQ_AER + i].split()]
                for i in range(N_AQ_AER)
            ]
        )
        fa_ref = np.array([float(x) for x in out_lines[base + 3 + 2 * N_AQ_AER].split()])

        # Strictly verify <1e-11 relative error on every active species, plus
        # <1e-14 of initial concentration on species depleted by >10^8x (e.g., H2O2/MGLY -> 0).
        gas_tol = 1.0e-11 * np.abs(gas_ref) + 1.0e-14 * np.abs(g_init) + 1.0e-30
        gas_err_ratio = float(np.max(np.abs(np.asarray(res.gas[ic]) - gas_ref) / gas_tol))
        aer_tol = 1.0e-11 * np.abs(aer_ref) + 1.0e-14 * np.abs(a_init) + 1.0e-30
        aer_err_ratio = float(np.max(np.abs(np.asarray(res.aerosol[ic]) - aer_ref) / aer_tol))
        assert gas_err_ratio <= 1.0, f"Regime {name!r} gas exceeded (1e-11 rtol, 1e-14*init atol): ratio={gas_err_ratio}"
        assert aer_err_ratio <= 1.0, f"Regime {name!r} aer exceeded (1e-11 rtol, 1e-14*init atol): ratio={aer_err_ratio}"

        errs = {
            "betaso4": _max_rel_err(np.array(res.betaso4[ic]), np.array(beta_ref)),
            "gaswdep": _max_rel_err(np.asarray(res.gaswdep[ic]), gwd_ref),
            "aerwdep": _max_rel_err(np.asarray(res.aerwdep[ic]), awd_ref),
            "fracait": _max_rel_err(np.asarray(res.fracait[ic]), fa_ref),
        }
        regime_max = max(errs.values())
        worst = max(worst, regime_max)
        assert regime_max < 1.0e-11, f"Regime {name!r} exceeded 1e-11: {errs}"
        # aqchem.F L2580 explicitly casts HPWDEP = REAL(WETDEP(LACL), 4) (float32).
        # Verify exact bit-for-bit float32 match and <1e-7 float64 agreement.
        assert np.float32(res.hpwdep[ic]) == np.float32(hp_ref), (
            f"Regime {name!r} hpwdep float32 mismatch: {res.hpwdep[ic]} vs {hp_ref}"
        )
        assert _max_rel_err(np.array(res.hpwdep[ic]), np.array(hp_ref)) < 1.0e-7

    assert worst < 1.0e-11


# ---------------------------------------------------------------------------
# 4. End-to-end AQ_MAP Fortran parity
# ---------------------------------------------------------------------------
def test_aq_map_fortran_parity(
    aq_table: AqDataTable, fortran_bin: Path, fortran_meta_file: Path
):
    polc_day = _make_sample_polc(aq_table, seed=10)
    polc_night = _make_sample_polc(aq_table, seed=20)
    cases = [
        (282.0, 85000.0, 0.55e-3, 0.65e-3, 1100.0, 42000.0, 3.5, 3600.0, 0.7, polc_day),
        (276.0, 79000.0, 0.35e-3, 0.45e-3, 950.0, 34000.0, 0.0, 1800.0, -0.3, polc_night),
    ]
    stdin_lines = [str(len(cases))]
    for t, p, wc, wt, cthk, airm, pr, tau, cosz, polc in cases:
        stdin_lines.append(
            f"{t:.17e} {p:.17e} {wc:.17e} {wt:.17e} {cthk:.17e} {airm:.17e} {pr:.17e} {tau:.17e} {cosz:.17e}"
        )
        stdin_lines.append(" ".join(f"{v:.17e}" for v in polc))

    proc = subprocess.run(
        [str(fortran_bin), "aq_map", str(fortran_meta_file)],
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == 3 * len(cases)

    # Also run Fortran scavwdep to isolate aq_map parity from scavwdep.F L326 REAL(..., 4)
    scav_stdin = [str(len(cases))]
    for t, p, wc, wt, cthk, airm, pr, tau, _cosz, polc in cases:
        scav_stdin.append(
            f"{t:.17e} {p:.17e} {wc:.17e} {wt:.17e} {cthk:.17e} {airm:.17e} {pr:.17e} {tau:.17e}"
        )
        scav_stdin.append(" ".join(f"{v:.17e}" for v in polc))
    proc_sc = subprocess.run(
        [str(fortran_bin), "scavwdep", str(fortran_meta_file)],
        input="\n".join(scav_stdin) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    sc_lines = [ln for ln in proc_sc.stdout.strip().splitlines() if ln.strip()]

    jit_aq_map = jax.jit(
        lambda *a: aq_map_step(
            aq_table, *a, max_substeps=256, smooth_ph=False, check_convergence=True
        )
    )
    jit_scav = jax.jit(scavwdep)

    for ic, (t, p, wc, wt, cthk, airm, pr, tau, cosz, polc) in enumerate(cases):
        ref_removac = float(out_lines[3 * ic].strip())
        ref_cend = np.array([float(x) for x in out_lines[3 * ic + 1].split()])
        ref_remov = np.array([float(x) for x in out_lines[3 * ic + 2].split()])
        ref_alfa = np.array([float(x) for x in sc_lines[3 * ic].split()])
        ref_sc_cend = np.array([float(x) for x in sc_lines[3 * ic + 1].split()])
        ref_sc_remov = np.array([float(x) for x in sc_lines[3 * ic + 2].split()])

        # 1) Exact <1e-11 aq_map parity given identical scavwdep outputs
        res_exact = jit_aq_map(
            jnp.asarray(polc),
            jnp.asarray(ref_sc_cend),
            jnp.asarray(ref_sc_remov),
            jnp.asarray(t),
            jnp.asarray(p),
            jnp.asarray(wc),
            jnp.asarray(wt),
            jnp.asarray(cthk),
            jnp.asarray(airm),
            jnp.asarray(pr),
            jnp.asarray(tau),
            jnp.asarray(ref_alfa[0]),
            jnp.asarray(ref_alfa[1]),
            jnp.asarray(ref_alfa[2]),
            jnp.asarray(cosz),
        )
        assert bool(res_exact.converged)
        assert np.float32(res_exact.remov_ac) == np.float32(ref_removac)
        cend_denom = np.maximum(np.abs(ref_cend), np.maximum(1.0e-6 * np.abs(polc), 1.0e-30))
        assert float(np.max(np.abs(np.asarray(res_exact.cend) - ref_cend) / cend_denom)) < 1.0e-11
        assert _max_rel_err(np.asarray(res_exact.remov), ref_remov, atol=1.0e-22) < 1.0e-11

        # 2) Full end-to-end JAX scavwdep -> aq_map_step (float64 MASAKN) agrees within float32 tolerance
        sc = jit_scav(
            aq_table,
            jnp.asarray(polc),
            jnp.asarray(t),
            jnp.asarray(p),
            jnp.asarray(wc),
            jnp.asarray(wt),
            jnp.asarray(cthk),
            jnp.asarray(airm),
            jnp.asarray(pr),
            jnp.asarray(tau),
        )
        res = jit_aq_map(
            jnp.asarray(polc),
            sc.cend,
            sc.remov,
            jnp.asarray(t),
            jnp.asarray(p),
            jnp.asarray(wc),
            jnp.asarray(wt),
            jnp.asarray(cthk),
            jnp.asarray(airm),
            jnp.asarray(pr),
            jnp.asarray(tau),
            sc.alfa0,
            sc.alfa2,
            sc.alfa3,
            jnp.asarray(cosz),
        )
        assert bool(res.converged)
        assert np.float32(res.remov_ac) == np.float32(ref_removac)
        assert float(np.max(np.abs(np.asarray(res.cend) - ref_cend) / cend_denom)) < 1.0e-7
        assert _max_rel_err(np.asarray(res.remov), ref_remov, atol=1.0e-22) < 1.0e-7


# ---------------------------------------------------------------------------
# 5. Convergence guardrail test
# ---------------------------------------------------------------------------
def test_aqchem_convergence_guardrail(aq_table: AqDataTable):
    m, g, a = _make_base_aqchem_state()
    args = (
        m["temp"],
        m["pres_pa"],
        m["taucld"],
        m["prcrate"],
        m["wcavg"],
        m["wtavg"],
        m["airm"],
        m["alfa0"],
        m["alfa2"],
        m["alfa3"],
        g,
        a,
        m["cosz"],
    )
    # Too few substeps -> converged=False when check_convergence=False
    res_trunc = aqchem(aq_table, *args, max_substeps=3, check_convergence=False)
    assert not bool(res_trunc.converged)

    # With check_convergence=True, equinox.error_if raises cleanly instead of silently truncating
    with pytest.raises(Exception, match="max_substeps=3"):
        out = aqchem(aq_table, *args, max_substeps=3, check_convergence=True)
        out.hpwdep.block_until_ready()


# ---------------------------------------------------------------------------
# 6. 1st- and 2nd-order AD parity vs. central finite differences
# ---------------------------------------------------------------------------
def _central_fd_grad(fn, x: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    g = np.zeros_like(x, dtype=np.float64)
    for i in range(x.size):
        step = eps * max(abs(x[i]), 1.0e-12)
        xp = x.copy(); xp[i] += step
        xm = x.copy(); xm[i] -= step
        g[i] = (float(fn(jnp.asarray(xp))) - float(fn(jnp.asarray(xm)))) / (2.0 * step)
    return g


def test_solve_cloud_ph_first_and_second_order_ad():
    """Verify grad, jvp, jvp(jvp), and jvp(grad) on coupled 2D (pH, STION) IFT solver."""
    # Equilibrium constants at 285 K
    temp = 285.0
    temp1 = 1.0 / temp - 1.0 / 298.0
    tfac = (298.0 - temp) / (298.0 * temp)
    so2h = 1.4 * np.exp(2.9e3 * tfac)
    co2h = 3.6e-2 * np.exp(2.2e3 * tfac)
    nh3h = 6.1e1 * np.exp(4.2e3 * tfac)
    hclh = 1.1 * np.exp(2.0e3 * tfac)
    hno3h = 2.1e5 * np.exp(8.7e3 * tfac)
    foah = 8.9e3 * np.exp(6.1e3 * tfac)
    foa1 = 1.80e-4 * np.exp(-2.00e1 * temp1)
    sk6 = 1.02e-2 * np.exp(2.72e3 * temp1)
    so21 = 1.30e-2 * np.exp(1.96e3 * temp1)
    so22 = 6.60e-8 * np.exp(1.50e3 * temp1)
    co21 = 4.30e-7 * np.exp(-1.00e3 * temp1)
    co22 = 4.68e-11 * np.exp(-1.76e3 * temp1)
    h2ow = 1.00e-14 * np.exp(-6.71e3 * temp1)
    nh31 = 1.70e-5 * np.exp(-4.50e2 * temp1)
    hcl1 = 1.74e6 * np.exp(6.90e3 * temp1)
    hno31 = 1.54e1 * np.exp(8.70e3 * temp1)
    xl = 0.5e-3 * (MOLVOL / STDTEMP) * temp / 1000.0

    # Test acidic, neutral, and NH3-rich regimes
    regime_x = [
        np.array([5.0e-9, 0.4e-9, 0.5e-9, 0.2e-9, 3.0e-9, 3.0e-4, 1.5e-4, 2.0e-5, 1.0e-5], dtype=np.float64),
        np.array([2.0e-9, 3.0e-9, 0.4e-9, 0.3e-9, 1.0e-9, 3.0e-4, 5.0e-5, 2.0e-5, 1.5e-5], dtype=np.float64),
        np.array([1.0e-9, 1.2e-8, 0.2e-9, 0.2e-9, 0.3e-9, 3.0e-4, 1.5e-5, 3.0e-5, 4.0e-5], dtype=np.float64),
    ]

    @jax.jit
    def scalar_obj(x: jax.Array) -> jax.Array:
        ph, stion, *_ = solve_cloud_ph(
            x[0], x[1], x[2], x[3], x[4], x[5],
            x[6], x[7], jnp.asarray(5.0e-6), x[8], jnp.asarray(5.0e-6),
            jnp.asarray(1.0e-7), jnp.asarray(2.0e-8),
            jnp.asarray(xl),
            jnp.asarray(so2h), jnp.asarray(co2h), jnp.asarray(nh3h),
            jnp.asarray(hclh), jnp.asarray(hno3h), jnp.asarray(foah),
            jnp.asarray(so21), jnp.asarray(so22), jnp.asarray(co21),
            jnp.asarray(co22), jnp.asarray(h2ow), jnp.asarray(nh31),
            jnp.asarray(hcl1), jnp.asarray(hno31), jnp.asarray(foa1),
            jnp.asarray(sk6),
            smooth_ph=True,
        )
        return ph + 1.0e3 * stion

    grad_fn = jax.jit(jax.grad(scalar_obj))
    jvp_fn = jax.jit(lambda x, v: jax.jvp(scalar_obj, (x,), (v,))[1])
    d2_jvp_fn = jax.jit(lambda x, v: jax.jvp(lambda z: jax.jvp(scalar_obj, (z,), (v,))[1], (x,), (v,))[1])
    hvp_fn = jax.jit(lambda x, v: jax.jvp(jax.grad(scalar_obj), (x,), (v,))[1])

    for x0_np in regime_x:
        x0 = jnp.asarray(x0_np)
        v0 = jnp.asarray(0.1 * x0_np)

        # 1st-order grad vs central FD (use eps=1e-3 for weakly sensitive CO2 to avoid float64 cancellation)
        g_ad = np.asarray(grad_fn(x0))
        g_fd = _central_fd_grad(scalar_obj, x0_np, eps=1.0e-5)
        g_fd[5] = _central_fd_grad(scalar_obj, x0_np, eps=1.0e-3)[5]
        assert np.all(np.isfinite(g_ad))
        assert _max_rel_err(g_ad, g_fd, atol=1.0e-12) < 1.0e-6

        # 1st-order JVP matches grad . v
        jvp1 = jvp_fn(x0, v0)
        assert abs(float(jvp1) - float(np.dot(g_ad, np.asarray(v0)))) / max(abs(float(jvp1)), 1.0e-12) < 1.0e-12

        # 2nd-order jvp(jvp) vs central FD of 1st-order JVP
        d2_jvp = d2_jvp_fn(x0, v0)
        eps2 = 1.0e-5
        d2_fd = (
            float(jvp_fn(x0 + eps2 * v0, v0)) - float(jvp_fn(x0 - eps2 * v0, v0))
        ) / (2.0 * eps2)
        assert np.isfinite(float(d2_jvp))
        assert abs(float(d2_jvp) - d2_fd) / max(abs(d2_fd), 1.0e-12) < 1.0e-6

        # Mixed 2nd-order jvp(grad) (Hessian-vector product) vs central FD of grad
        hvp_ad = hvp_fn(x0, v0)
        hvp_fd = (
            np.asarray(grad_fn(x0 + eps2 * v0)) - np.asarray(grad_fn(x0 - eps2 * v0))
        ) / (2.0 * eps2)
        assert np.all(np.isfinite(np.asarray(hvp_ad)))
        assert _max_rel_err(np.asarray(hvp_ad), hvp_fd, atol=1.0e-10) < 1.0e-6


def test_getalpha_and_scavwdep_ad_parity(aq_table: AqDataTable):
    # getalpha 1st- and 2nd-order AD
    x0_np = np.array([2.0e9, 0.5, 4.0e-5, 0.5e-3, 280.0, 85000.0, 1.05], dtype=np.float64)
    x0 = jnp.asarray(x0_np)
    v0 = jnp.asarray(0.05 * x0_np)

    def ga_obj(x: jax.Array) -> jax.Array:
        return getalpha(x[0], x[1], x[2], x[3], x[4], x[5], x[6])[2]

    g_ad = np.asarray(jax.grad(ga_obj)(x0))
    g_fd = _central_fd_grad(ga_obj, x0_np, eps=1.0e-6)
    assert _max_rel_err(g_ad, g_fd, atol=1.0e-14) < 1.0e-7

    _, hvp_ad = jax.jvp(jax.grad(ga_obj), (x0,), (v0,))
    eps2 = 1.0e-5
    hvp_fd = (
        np.asarray(jax.grad(ga_obj)(x0 + eps2 * v0))
        - np.asarray(jax.grad(ga_obj)(x0 - eps2 * v0))
    ) / (2.0 * eps2)
    assert _max_rel_err(np.asarray(hvp_ad), hvp_fd, atol=1.0e-14) < 1.0e-6

    # scavwdep 1st-order AD w.r.t. (tbarc, wcbar, wtbar, prate1)
    # Exclude NUM (#/m^2 ~ 1e12) so gas/aerosol molar wetdep (~1e-4 mol/m^2) is not drowned in float64 FD.
    polc = jnp.asarray(_make_sample_polc(aq_table, seed=7))
    mol_mask = ~(aq_table.scav_is_num | aq_table.scav_is_srf)
    s0_np = np.array([281.0, 0.55e-3, 0.65e-3, 3.0], dtype=np.float64)
    s0 = jnp.asarray(s0_np)

    def sc_obj(s: jax.Array) -> jax.Array:
        res = scavwdep(
            aq_table, polc, s[0], jnp.asarray(84000.0), s[1], s[2],
            jnp.asarray(1200.0), jnp.asarray(44000.0), s[3], jnp.asarray(1800.0),
        )
        return jnp.sum(jnp.where(mol_mask, res.remov, 0.0))

    sg_ad = np.asarray(jax.grad(sc_obj)(s0))
    sg_fd = _central_fd_grad(sc_obj, s0_np, eps=1.0e-6)
    assert np.all(np.isfinite(sg_ad))
    assert _max_rel_err(sg_ad, sg_fd, atol=1.0e-14) < 1.0e-6


def test_aqchem_full_first_and_second_order_ad(aq_table: AqDataTable):
    """Verify 1st- & 2nd-order AD (grad, jvp, jvp(jvp), jvp(grad)) on full aqchem."""
    m, g0, a0 = _make_base_aqchem_state()
    # Use a 600 s smooth cloud step so substeps stay away from discrete doubling jumps
    m["taucld"] = 600.0
    m["prcrate"] = 2.0

    # Active continuous inputs: [SO2, NH3, H2O2, O3, GLY, SO4_J, temp, wcavg]
    x0_np = np.array(
        [g0[LSO2], g0[LNH3], g0[LH2O2], g0[LO3], g0[LGLY], a0[LSO4, IACC], m["temp"], m["wcavg"]],
        dtype=np.float64,
    )
    x0 = jnp.asarray(x0_np)
    v0 = jnp.asarray(0.02 * x0_np)

    g_base = jnp.asarray(g0)
    a_base = jnp.asarray(a0)

    def make_obj(smooth_ph: bool):
        def obj(x: jax.Array) -> jax.Array:
            gas = (
                g_base.at[LSO2].set(x[0])
                .at[LNH3].set(x[1])
                .at[LH2O2].set(x[2])
                .at[LO3].set(x[3])
                .at[LGLY].set(x[4])
            )
            aer = a_base.at[LSO4, IACC].set(x[5])
            res = aqchem(
                aq_table,
                x[6],
                m["pres_pa"],
                m["taucld"],
                m["prcrate"],
                x[7],
                x[7] * 1.15,
                m["airm"],
                m["alfa0"],
                m["alfa2"],
                m["alfa3"],
                gas,
                aer,
                m["cosz"],
                max_substeps=24,
                smooth_ph=smooth_ph,
                check_convergence=True,
            )
            return (
                1.0e9 * res.aerosol[LSO4, IACC]
                + 1.0e9 * res.aerosol[LORGC, IACC]
                + 1.0e6 * res.gaswdep[LSO2]
                + 1.0e3 * res.hpwdep
            )
        return obj

    # Smooth-pH mode: exact 1st- and 2nd-order parity vs central FD (JIT-compiled)
    obj_smooth = jax.jit(make_obj(smooth_ph=True))
    grad_smooth = jax.jit(jax.grad(obj_smooth))
    jvp_smooth = jax.jit(lambda x, v: jax.jvp(obj_smooth, (x,), (v,))[1])
    d2_smooth = jax.jit(lambda x, v: jax.jvp(lambda z: jax.jvp(obj_smooth, (z,), (v,))[1], (x,), (v,))[1])
    hvp_smooth = jax.jit(lambda x, v: jax.jvp(jax.grad(obj_smooth), (x,), (v,))[1])

    g_ad = np.asarray(grad_smooth(x0))
    g_fd = _central_fd_grad(obj_smooth, x0_np, eps=1.0e-6)
    assert np.all(np.isfinite(g_ad))
    assert _max_rel_err(g_ad, g_fd, atol=1.0e-8) < 1.0e-5

    jvp1 = jvp_smooth(x0, v0)
    assert abs(float(jvp1) - float(np.dot(g_ad, np.asarray(v0)))) / max(abs(float(jvp1)), 1.0e-12) < 1.0e-11

    d2_jvp = d2_smooth(x0, v0)
    eps2 = 1.0e-5
    d2_fd = (
        float(jvp_smooth(x0 + eps2 * v0, v0)) - float(jvp_smooth(x0 - eps2 * v0, v0))
    ) / (2.0 * eps2)
    assert np.isfinite(float(d2_jvp))
    assert abs(float(d2_jvp) - d2_fd) / max(abs(d2_fd), 1.0e-10) < 1.0e-5

    hvp_ad = hvp_smooth(x0, v0)
    hvp_fd = (
        np.asarray(grad_smooth(x0 + eps2 * v0)) - np.asarray(grad_smooth(x0 - eps2 * v0))
    ) / (2.0 * eps2)
    assert np.all(np.isfinite(np.asarray(hvp_ad)))
    assert _max_rel_err(np.asarray(hvp_ad), hvp_fd, atol=1.0e-7) < 1.0e-5

    # Default CMAQ-exact mode (smooth_ph=False): finite, NaN-free 1st & 2nd order AD
    obj_cmaq = make_obj(smooth_ph=False)
    g_cmaq = np.asarray(jax.jit(jax.grad(obj_cmaq))(x0))
    hvp_cmaq = jax.jit(lambda x, v: jax.jvp(jax.grad(obj_cmaq), (x,), (v,))[1])(x0, v0)
    assert np.all(np.isfinite(g_cmaq))
    assert np.all(np.isfinite(np.asarray(hvp_cmaq)))


# ---------------------------------------------------------------------------
# 7. Physics invariants: Mass conservation & positivity
# ---------------------------------------------------------------------------
def test_aqchem_mass_conservation_and_positivity(aq_table: AqDataTable):
    """Verify S, N(NO3), N(NHx), Cl, and C(GLY/MGLY->4% ORGC) conservation + positivity."""
    regimes = _build_aqchem_regimes()
    st = lambda k: jnp.array([m[k] for _, m, _, _ in regimes], dtype=jnp.float64)
    res_all = jax.jit(
        lambda *args: aqchem(
            aq_table, *args, max_substeps=256, smooth_ph=False, check_convergence=True
        )
    )(
        st("temp"),
        st("pres_pa"),
        st("taucld"),
        st("prcrate"),
        st("wcavg"),
        st("wtavg"),
        st("airm"),
        st("alfa0"),
        st("alfa2"),
        st("alfa3"),
        jnp.array([g for _, _, g, _ in regimes], dtype=jnp.float64),
        jnp.array([a for _, _, _, a in regimes], dtype=jnp.float64),
        st("cosz"),
    )
    assert bool(np.all(np.asarray(res_all.converged)))

    for ic, (name, m, g0, a0) in enumerate(regimes):
        g1 = np.asarray(res_all.gas[ic])
        a1 = np.asarray(res_all.aerosol[ic])
        gwd = np.asarray(res_all.gaswdep[ic])
        awd = np.asarray(res_all.aerwdep[ic])
        hpwdep_val = float(res_all.hpwdep[ic])
        betaso4_val = float(res_all.betaso4[ic])
        airm = m["airm"]

        # Non-negativity across all outputs
        assert np.all(g1 >= 0.0), f"Negative gas in {name}"
        assert np.all(a1 >= 0.0), f"Negative aerosol in {name}"
        assert np.all(gwd >= 0.0), f"Negative gaswdep in {name}"
        assert np.all(awd >= 0.0), f"Negative aerwdep in {name}"
        assert hpwdep_val >= 0.0
        assert betaso4_val >= 0.0

        # Zero precipitation -> zero wet deposition
        if m["prcrate"] == 0.0:
            assert np.all(gwd == 0.0)
            assert np.all(awd == 0.0)
            assert hpwdep_val == 0.0

        # Note: 1 mm * mol/L == 1 mol/m^2, and conc [mol/mol_air] * airm [mol_air/m^2] == [mol/m^2].
        # 1. Total Sulfur conservation: SO2 + H2SO4 + SO4(I,J,K) + WDEP(SO2) + WDEP(SO4,J+K)
        #    When non-precipitating or SO2 is not completely exhausted during a rainout step,
        #    total Sulfur is conserved to <1e-13. Under simultaneous complete SO2 depletion +
        #    rainout (e.g., nh3_rich), CMAQ's operator-split DSIVDT clamp + WETDEP step can
        #    clip INITGAS(SO2) at 0 (verified separately to <1e-13 when prcrate=0 below).
        s_init = (g0[LSO2] + g0[LH2SO4] + np.sum(a0[LSO4, :])) * airm
        s_final = (g1[LSO2] + g1[LH2SO4] + np.sum(a1[LSO4, :])) * airm + gwd[LSO2] + np.sum(awd[LSO4, :])
        if m["prcrate"] == 0.0 or g1[LSO2] > 0.0:
            assert abs(s_final - s_init) / max(s_init, 1.0e-30) < 1.0e-13, f"S not conserved in {name}"
        else:
            assert abs(s_final - s_init) / max(s_init, 1.0e-30) < 1.0e-4, f"S drift too large in {name}"

        # 2. Total Oxidized Nitrogen: HNO3 + 2*N2O5 + NO3(I,J,K) + WDEP
        n_ox_init = (g0[LHNO3] + 2.0 * g0[LN2O5] + np.sum(a0[LNO3, :])) * airm
        n_ox_final = (g1[LHNO3] + 2.0 * g1[LN2O5] + np.sum(a1[LNO3, :])) * airm + gwd[LHNO3] + np.sum(awd[LNO3, :])
        assert abs(n_ox_final - n_ox_init) / max(n_ox_init, 1.0e-30) < 1.0e-12, f"NO3 not conserved in {name}"

        # 3. Total Reduced Nitrogen: NH3 + NH4(I,J,K) + WDEP
        nhx_init = (g0[LNH3] + np.sum(a0[LNH4, :])) * airm
        nhx_final = (g1[LNH3] + np.sum(a1[LNH4, :])) * airm + gwd[LNH3] + np.sum(awd[LNH4, :])
        assert abs(nhx_final - nhx_init) / max(nhx_init, 1.0e-30) < 1.0e-12, f"NHx not conserved in {name}"

        # 4. Total Chloride: HCL + CL(I,J,K) + WDEP
        cl_init = (g0[LHCL] + np.sum(a0[LCL, :])) * airm
        cl_final = (g1[LHCL] + np.sum(a1[LCL, :])) * airm + gwd[LHCL] + np.sum(awd[LCL, :])
        assert abs(cl_final - cl_init) / max(cl_init, 1.0e-30) < 1.0e-12, f"Cl not conserved in {name}"

        # 5. Aqueous SOA Carbon stoichiometry:
        #    When non-precipitating (or GLY/MGLY remain non-depleted), ORGC produced == 0.04 * (GLY + MGLY oxidized)
        #    to machine precision. Under simultaneous rainout + complete mid-step depletion, CMAQ's operator-split
        #    DGLYDT clamp + WETDEP step can clip INITGAS at 0, so ORGC satisfies the exact stoichiometric bound.
        gly_consumed = (g0[LGLY] - g1[LGLY]) * airm - gwd[LGLY]
        mgly_consumed = (g0[LMGLY] - g1[LMGLY]) * airm - gwd[LMGLY]
        orgc_produced = (a1[LORGC, IACC] - a0[LORGC, IACC]) * airm + awd[LORGC, IACC]
        max_possible_orgc = 0.04 * (g0[LGLY] + g0[LMGLY]) * airm
        assert 0.0 <= orgc_produced <= max_possible_orgc * (1.0 + 1.0e-12)
        if m["prcrate"] == 0.0 or (g1[LGLY] > 1.0e-14 and g1[LMGLY] > 1.0e-14):
            expected_orgc = 0.04 * (gly_consumed + mgly_consumed)
            assert abs(orgc_produced - expected_orgc) / max(abs(expected_orgc), 1.0e-20) < 1.0e-12, (
                f"ORGC yield mismatch in {name}: {orgc_produced} vs {expected_orgc}"
            )

    # Also explicitly verify exact <1e-13 S conservation for NH3-rich alkaline cloud when prcrate=0
    _, m_nh3, g_nh3, a_nh3 = regimes[2]
    res_nh3_dry = jax.jit(
        lambda: aqchem(
            aq_table,
            m_nh3["temp"],
            m_nh3["pres_pa"],
            m_nh3["taucld"],
            0.0,
            m_nh3["wcavg"],
            m_nh3["wtavg"],
            m_nh3["airm"],
            m_nh3["alfa0"],
            m_nh3["alfa2"],
            m_nh3["alfa3"],
            g_nh3,
            a_nh3,
            m_nh3["cosz"],
            max_substeps=256,
            smooth_ph=False,
            check_convergence=True,
        )
    )()
    s0_nh3 = (g_nh3[LSO2] + g_nh3[LH2SO4] + np.sum(a_nh3[LSO4, :])) * m_nh3["airm"]
    s1_nh3 = (float(res_nh3_dry.gas[LSO2]) + float(res_nh3_dry.gas[LH2SO4]) + float(jnp.sum(res_nh3_dry.aerosol[LSO4, :]))) * m_nh3["airm"]
    assert abs(s1_nh3 - s0_nh3) / s0_nh3 < 1.0e-13


def test_aqchem_taucld_zero_betaso4_ad_no_nan(aq_table: AqDataTable):
    """Regression test for C1: taucld=0.0 must not produce betaso4=0/0=NaN or poison VJP."""
    _, m, g0, a0 = _build_aqchem_regimes()[0]
    g0_j = jnp.asarray(g0, dtype=jnp.float64)
    a0_j = jnp.asarray(a0, dtype=jnp.float64)

    for smooth_ph in (False, True):
        def _obj_masked(scale_so4: jax.Array) -> jax.Array:
            aer = a0_j.at[LSO4, IACC].multiply(scale_so4)
            res = aqchem(
                aq_table,
                m["temp"],
                m["pres_pa"],
                0.0,
                0.0,
                m["wcavg"],
                m["wtavg"],
                m["airm"],
                m["alfa0"],
                m["alfa2"],
                m["alfa3"],
                g0_j,
                aer,
                m["cosz"],
                max_substeps=8,
                smooth_ph=smooth_ph,
                check_convergence=True,
            )
            # Mimic cldproc.py inactive-cell masking: 0.0 * NaN would poison reverse-mode VJP!
            return jnp.where(
                False,
                res.aerosol[LNUM, IACC] + res.betaso4,
                jnp.sum(aer[LSO4, :]),
            )

        res0 = jax.jit(
            lambda: aqchem(
                aq_table,
                m["temp"],
                m["pres_pa"],
                0.0,
                0.0,
                m["wcavg"],
                m["wtavg"],
                m["airm"],
                m["alfa0"],
                m["alfa2"],
                m["alfa3"],
                g0_j,
                a0_j,
                m["cosz"],
                max_substeps=8,
                smooth_ph=smooth_ph,
                check_convergence=True,
            )
        )()
        assert bool(res0.converged)
        assert float(res0.betaso4) == 0.0
        assert np.isfinite(float(res0.aerosol[LNUM, IACC]))

        s1 = jnp.asarray(1.0, dtype=jnp.float64)
        g_val = jax.jit(jax.grad(_obj_masked))(s1)
        h_val = jax.jit(lambda x: jax.jvp(jax.grad(_obj_masked), (x,), (jnp.asarray(1.0),))[1])(s1)
        assert np.isfinite(float(g_val)), f"NaN grad on taucld=0 (smooth_ph={smooth_ph}): {g_val}"
        assert np.isfinite(float(h_val)), f"NaN HVP on taucld=0 (smooth_ph={smooth_ph}): {h_val}"
        assert abs(float(g_val) - float(a0[LSO4, IACC])) < 1.0e-18
        assert abs(float(h_val)) < 1.0e-18


def test_aqchem_early_exit_exact_parity_and_ad(aq_table: AqDataTable):
    """Verify checkpointed ``lax.cond(jnp.all(c[10]), ...)`` early-exit parity vs. unconditioned loop and FD.

    Checks primal, ``jax.grad``, ``jax.jvp``, ``jvp(grad)``, and ``jvp(jvp)`` on a
    mixed batch (``taucld = [0, 120, 300, 600] s`` with ``max_substeps=64``) against
    both the unconditioned pre-optimization ``fori_loop`` and centered finite differences.
    """
    from functools import partial
    from cmaq_jax.aqchem import _aqchem_finalize, _aqchem_i20c_step, _aqchem_prepare

    m, g0, a0 = _make_base_aqchem_state()
    taus = jnp.array([0.0, 120.0, 300.0, 600.0], dtype=jnp.float64)
    n_b = int(taus.shape[0])
    temp_b = jnp.array([m["temp"], m["temp"] - 2.0, m["temp"] + 1.5, m["temp"]], dtype=jnp.float64)
    pres_b = jnp.full((n_b,), m["pres_pa"], dtype=jnp.float64)
    prc_b = jnp.array([0.0, 0.5, 1.5, 2.0], dtype=jnp.float64)
    wc_b = jnp.array([1.0e-4, 3.0e-4, 4.5e-4, m["wcavg"]], dtype=jnp.float64)
    wt_b = wc_b * 1.15
    airm_b = jnp.full((n_b,), m["airm"], dtype=jnp.float64)
    a0_b = jnp.full((n_b,), m["alfa0"], dtype=jnp.float64)
    a2_b = jnp.full((n_b,), m["alfa2"], dtype=jnp.float64)
    a3_b = jnp.full((n_b,), m["alfa3"], dtype=jnp.float64)
    cosz_b = jnp.array([0.0, 0.5, 0.7, m["cosz"]], dtype=jnp.float64)
    gas_base = jnp.broadcast_to(jnp.asarray(g0, dtype=jnp.float64), (n_b, N_AQ_GAS))
    aer_base = jnp.broadcast_to(jnp.asarray(a0, dtype=jnp.float64), (n_b, N_AQ_AER, N_MODE))
    max_sub = 64

    def _aqchem_uncond(gas_in: jax.Array, aer_in: jax.Array, *, smooth_ph: bool):
        prep_b, carry0_b = jax.vmap(partial(_aqchem_prepare, aq_table))(
            temp_b, pres_b, taus, prc_b, wc_b, wt_b, airm_b, a0_b, a2_b, a3_b, gas_in, aer_in, cosz_b
        )
        step_vmap = jax.vmap(
            lambda p, c: _aqchem_i20c_step(aq_table.coarse_fac, p, c, smooth_ph=smooth_ph)
        )
        carry_fin = jax.lax.fori_loop(0, max_sub, lambda _i, c: step_vmap(prep_b, c), carry0_b)
        return jax.vmap(_aqchem_finalize)(prep_b, carry_fin)

    # Controls: scale [SO2, NH3, H2O2, O3, GLY, SO4_ACC]
    s0_np = np.ones((6,), dtype=jnp.float64)
    s0 = jnp.asarray(s0_np)
    v0 = jnp.array([0.12, -0.08, 0.05, 0.07, -0.04, 0.10], dtype=jnp.float64)

    def _apply_scales(scales: jax.Array):
        g = (
            gas_base.at[:, LSO2].multiply(scales[0])
            .at[:, LNH3].multiply(scales[1])
            .at[:, LH2O2].multiply(scales[2])
            .at[:, LO3].multiply(scales[3])
            .at[:, LGLY].multiply(scales[4])
        )
        a = aer_base.at[:, LSO4, IACC].multiply(scales[5])
        return g, a

    def _loss_from_res(res):
        return (
            1.0e9 * jnp.sum(res.aerosol[:, LSO4, IACC])
            + 1.0e9 * jnp.sum(res.aerosol[:, LORGC, IACC])
            + 1.0e6 * jnp.sum(res.gaswdep[:, LSO2])
            + 1.0e3 * jnp.sum(res.hpwdep)
        )

    for smooth_ph in (True, False):
        def _opt_res(scales: jax.Array, sp=smooth_ph):
            g, a = _apply_scales(scales)
            return aqchem(
                aq_table, temp_b, pres_b, taus, prc_b, wc_b, wt_b, airm_b,
                a0_b, a2_b, a3_b, g, a, cosz_b,
                max_substeps=max_sub, smooth_ph=sp, check_convergence=True,
            )

        def _ref_res(scales: jax.Array, sp=smooth_ph):
            g, a = _apply_scales(scales)
            return _aqchem_uncond(g, a, smooth_ph=sp)

        # 1. Exact primal parity across all fields
        r_opt = jax.jit(_opt_res)(s0)
        r_ref = jax.jit(_ref_res)(s0)
        assert bool(jnp.all(r_opt.converged))
        np.testing.assert_allclose(np.asarray(r_opt.gas), np.asarray(r_ref.gas), rtol=1e-14, atol=1e-22)
        np.testing.assert_allclose(np.asarray(r_opt.aerosol), np.asarray(r_ref.aerosol), rtol=1e-14, atol=1e-22)
        np.testing.assert_allclose(np.asarray(r_opt.gaswdep), np.asarray(r_ref.gaswdep), rtol=1e-14, atol=1e-22)
        np.testing.assert_allclose(np.asarray(r_opt.aerwdep), np.asarray(r_ref.aerwdep), rtol=1e-14, atol=1e-22)
        np.testing.assert_allclose(np.asarray(r_opt.hpwdep), np.asarray(r_ref.hpwdep), rtol=1e-14, atol=1e-22)
        np.testing.assert_allclose(np.asarray(r_opt.betaso4), np.asarray(r_ref.betaso4), rtol=1e-14, atol=1e-22)

        obj_opt = jax.jit(lambda x: _loss_from_res(_opt_res(x)))
        obj_ref = jax.jit(lambda x: _loss_from_res(_ref_res(x)))
        grad_opt = jax.jit(jax.grad(obj_opt))
        grad_ref = jax.jit(jax.grad(obj_ref))
        jvp_opt = jax.jit(lambda x, d: jax.jvp(obj_opt, (x,), (d,))[1])
        jvp_ref = jax.jit(lambda x, d: jax.jvp(obj_ref, (x,), (d,))[1])
        hvp_opt = jax.jit(lambda x, d: jax.jvp(jax.grad(obj_opt), (x,), (d,))[1])
        hvp_ref = jax.jit(lambda x, d: jax.jvp(jax.grad(obj_ref), (x,), (d,))[1])
        d2_opt = jax.jit(lambda x, d: jax.jvp(lambda z: jax.jvp(obj_opt, (z,), (d,))[1], (x,), (d,))[1])
        d2_ref = jax.jit(lambda x, d: jax.jvp(lambda z: jax.jvp(obj_ref, (z,), (d,))[1], (x,), (d,))[1])

        # 2. Exact AD parity vs unconditioned reference (1st & 2nd order)
        g_o, g_r = np.asarray(grad_opt(s0)), np.asarray(grad_ref(s0))
        j_o, j_r = float(jvp_opt(s0, v0)), float(jvp_ref(s0, v0))
        h_o, h_r = np.asarray(hvp_opt(s0, v0)), np.asarray(hvp_ref(s0, v0))
        d2_o, d2_r = float(d2_opt(s0, v0)), float(d2_ref(s0, v0))

        assert np.all(np.isfinite(g_o)) and np.all(np.isfinite(h_o)) and np.isfinite(d2_o)
        assert _max_rel_err(g_o, g_r, atol=1.0e-12) < 1.0e-13
        assert abs(j_o - j_r) / max(abs(j_r), 1.0e-12) < 1.0e-13
        assert _max_rel_err(h_o, h_r, atol=1.0e-11) < 1.0e-12
        assert abs(d2_o - d2_r) / max(abs(d2_r), 1.0e-11) < 1.0e-12

        # 3. Centered FD parity for smooth_ph=True
        if smooth_ph:
            g_fd = _central_fd_grad(obj_opt, s0_np, eps=1.0e-6)
            assert _max_rel_err(g_o, g_fd, atol=1.0e-8) < 1.0e-5
            eps2 = 1.0e-5
            h_fd = (np.asarray(grad_opt(s0 + eps2 * v0)) - np.asarray(grad_opt(s0 - eps2 * v0))) / (2.0 * eps2)
            d2_fd = (float(jvp_opt(s0 + eps2 * v0, v0)) - float(jvp_opt(s0 - eps2 * v0, v0))) / (2.0 * eps2)
            assert _max_rel_err(h_o, h_fd, atol=1.0e-7) < 1.0e-5
            assert abs(d2_o - d2_fd) / max(abs(d2_fd), 1.0e-9) < 1.0e-5
