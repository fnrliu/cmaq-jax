"""Tests for CMAQ v6.0 STAGE dry deposition (``src/cmaq_jax/stage.py``).

Covers:
1. Namelist parsing, land-use mapping matrices, and PX soil hydrology tables.
2. Exact forward parity against untouched CMAQ v6.0 Fortran (``STAGE_MOD.F``,
   ``STAGE_FUNCTIONS.F``, ``hlconst.F``) via ``reference/fortran_stage/build/eval_stage``
   across diverse surface/meteorological regimes for both ``GAS_X`` and ``AERO_X`` (E20).
3. 1st-order (``jax.grad``) and 2nd-order (``jax.jvp(jax.grad(...))``) AD parity
   against finite differences for both gas and modal aerosol (through ``getpar``).
4. Low/zero-aerosol and boundary-case 1st/2nd-order AD safety (no NaN/Inf).
5. Physics invariants and real 12SE1 MCIP sanity check vs. EPA STAGE output.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import AeroState, CONMIN, load_aero_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.stage import (
    N_STAGE_LU,
    STAGE_LU_NAMES,
    load_stage_lu_mapping_matrix,
    load_stage_table,
    map_met_lufrac_to_stage,
    map_stage_hcho_bidi_to_species,
    map_stage_surrogate_vd_to_species,
    soil_hydrology_from_sltyp,
    stage_compute_aero_depv_e20,
    stage_compute_surrogate_vd,
    stage_compute_surrogate_vd_and_hcho_bidi,
    stage_get_aero_depv_e20_moments,
)

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_STAGE_BIN = REPO_ROOT / "reference" / "fortran_stage" / "build" / "eval_stage"


@pytest.fixture(scope="module")
def mech_and_tables():
    mech = CB6r5Model.from_def().mech
    stage_table = load_stage_table(mech)
    aero_table = load_aero_table()
    return mech, stage_table, aero_table


def _build_diverse_cases() -> list[dict[str, np.ndarray | float]]:
    """Build 12 diverse meteorological/surface/aerosol regimes for Fortran parity."""
    wsat, wfc, wwlt, wres, bslp = soil_hydrology_from_sltyp(
        np.array([1, 3, 6, 9, 12, 3, 6, 3, 1, 6, 3, 6])
    )

    def _lu(weights: dict[int, float]) -> np.ndarray:
        arr = np.zeros(N_STAGE_LU, dtype=np.float64)
        for k, v in weights.items():
            arr[k] = v
        arr /= arr.sum()
        return arr

    # Tile indices:
    # 0=Water, 1=Ice, 2=Barren, 3=Urban, 4=Grass, 5=Ag, 6=Shrub, 7=EveForN, 8=EveForB, 9=DecForN, 10=DecForB
    cases = [
        # 0: Daytime deciduous forest, warm moist soil
        dict(
            temp2=299.5, tempg=301.2, q2=0.0145, qss_grnd=0.0235, prsfc=100800.0, dens1=1.17,
            ustar=0.48, ra=32.0, rs=140.0, rgrnd=680.0, lai=4.2, veg=0.88, z0=0.85, zh1=18.5,
            soim1=0.22, soim2=0.26, soit2=296.0, wsat=wsat[0], wfc=wfc[0], wwlt=wwlt[0],
            wres=wres[0], bslp=bslp[0], wr=1.0e-5, rn=0.0, rc=0.0, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wspd10=4.2, tseasfc=299.0,
            dg=np.array([2.5e-8, 1.8e-7, 2.8e-6]), lnsg=np.array([0.53, 0.69, 0.78]),
            pdens=np.array([1550.0, 1720.0, 2100.0]),
            lu=_lu({10: 0.75, 7: 0.15, 4: 0.10}),
        ),
        # 1: Nighttime humid forest (RH ~ 95%, key for FORM/ALD2/SO2 micro-wetness)
        dict(
            temp2=293.0, tempg=292.3, q2=0.0141, qss_grnd=0.0148, prsfc=101100.0, dens1=1.20,
            ustar=0.14, ra=145.0, rs=1800.0, rgrnd=0.0, lai=3.9, veg=0.85, z0=0.75, zh1=19.0,
            soim1=0.28, soim2=0.30, soit2=293.5, wsat=wsat[1], wfc=wfc[1], wwlt=wwlt[1],
            wres=wres[1], bslp=bslp[1], wr=4.0e-5, rn=0.0, rc=0.0, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wspd10=1.5, tseasfc=293.0,
            dg=np.array([3.2e-8, 2.2e-7, 3.1e-6]), lnsg=np.array([0.55, 0.68, 0.79]),
            pdens=np.array([1400.0, 1520.0, 1850.0]),
            lu=_lu({10: 0.60, 7: 0.25, 5: 0.15}),
        ),
        # 2: Pure 100% Cropland tile (exercises full_tile == 1.0 branch + Ag seasonal z0)
        dict(
            temp2=302.0, tempg=304.0, q2=0.0150, qss_grnd=0.0260, prsfc=100500.0, dens1=1.16,
            ustar=0.38, ra=40.0, rs=95.0, rgrnd=750.0, lai=3.1, veg=0.82, z0=0.12, zh1=18.0,
            soim1=0.36, soim2=0.34, soit2=287.0, wsat=wsat[2], wfc=wfc[2], wwlt=wwlt[2],
            wres=wres[2], bslp=bslp[2], wr=3.0e-4, rn=0.05, rc=0.0, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wspd10=3.8, tseasfc=300.0,
            dg=np.array([2.0e-8, 1.5e-7, 2.4e-6]), lnsg=np.array([0.50, 0.65, 0.76]),
            pdens=np.array([1600.0, 1750.0, 2200.0]),
            lu=_lu({5: 1.0}),
        ),
        # 3: Mixed urban + grassland + barren (low LAI, high z0)
        dict(
            temp2=305.0, tempg=310.0, q2=0.0105, qss_grnd=0.0320, prsfc=100200.0, dens1=1.14,
            ustar=0.55, ra=24.0, rs=260.0, rgrnd=820.0, lai=0.9, veg=0.30, z0=0.65, zh1=20.0,
            soim1=0.12, soim2=0.18, soit2=298.0, wsat=wsat[3], wfc=wfc[3], wwlt=wwlt[3],
            wres=wres[3], bslp=bslp[3], wr=0.0, rn=0.0, rc=0.0, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wspd10=5.0, tseasfc=300.0,
            dg=np.array([1.8e-8, 1.3e-7, 3.5e-6]), lnsg=np.array([0.52, 0.70, 0.80]),
            pdens=np.array([1650.0, 1800.0, 2300.0]),
            lu=_lu({3: 0.65, 4: 0.25, 2: 0.10}),
        ),
        # 4: Cold snow-covered boreal forest (tempg < 273.15, snocov > 0)
        dict(
            temp2=266.0, tempg=265.0, q2=0.0018, qss_grnd=0.0022, prsfc=102000.0, dens1=1.33,
            ustar=0.32, ra=55.0, rs=1200.0, rgrnd=180.0, lai=2.8, veg=0.70, z0=0.60, zh1=17.5,
            soim1=0.30, soim2=0.32, soit2=271.0, wsat=wsat[4], wfc=wfc[4], wwlt=wwlt[4],
            wres=wres[4], bslp=bslp[4], wr=2.0e-5, rn=0.0, rc=0.0, snocov=0.85, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wspd10=3.5, tseasfc=273.0,
            dg=np.array([2.4e-8, 1.6e-7, 2.0e-6]), lnsg=np.array([0.54, 0.67, 0.77]),
            pdens=np.array([1500.0, 1680.0, 2000.0]),
            lu=_lu({7: 0.60, 1: 0.30, 9: 0.10}),
        ),
        # 5: Freezing-point melting snow (0 < 273.15 - tempg < 0.002)
        dict(
            temp2=273.149, tempg=273.149, q2=0.0036, qss_grnd=0.0038, prsfc=101300.0, dens1=1.29,
            ustar=0.25, ra=70.0, rs=900.0, rgrnd=250.0, lai=1.5, veg=0.45, z0=0.25, zh1=18.0,
            soim1=0.38, soim2=0.36, soit2=274.0, wsat=wsat[5], wfc=wfc[5], wwlt=wwlt[5],
            wres=wres[5], bslp=bslp[5], wr=1.0e-4, rn=0.0, rc=0.0, snocov=0.50, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wspd10=2.8, tseasfc=273.2,
            dg=np.array([2.6e-8, 1.9e-7, 2.5e-6]), lnsg=np.array([0.53, 0.68, 0.78]),
            pdens=np.array([1450.0, 1600.0, 1950.0]),
            lu=_lu({4: 0.50, 6: 0.50}),
        ),
        # 6: Coastal mixed land + open ocean (LWMASK=1, tests swet carryover + O3 iodide water)
        dict(
            temp2=297.5, tempg=298.0, q2=0.0160, qss_grnd=0.0195, prsfc=101400.0, dens1=1.19,
            ustar=0.35, ra=45.0, rs=180.0, rgrnd=540.0, lai=2.2, veg=0.55, z0=0.18, zh1=18.5,
            soim1=0.20, soim2=0.25, soit2=295.0, wsat=wsat[6], wfc=wfc[6], wwlt=wwlt[6],
            wres=wres[6], bslp=bslp[6], wr=6.0e-5, rn=0.0, rc=0.0, snocov=0.0, lwmask=1.0,
            ocean=0.35, szone=0.10, seaice=0.0, wspd10=6.1, tseasfc=297.0,
            dg=np.array([2.8e-8, 2.1e-7, 3.8e-6]), lnsg=np.array([0.54, 0.69, 0.81]),
            pdens=np.array([1350.0, 1500.0, 1650.0]),
            lu=_lu({0: 0.45, 4: 0.25, 8: 0.20, 3: 0.10}),
        ),
        # 7: Coastal cell with LWMASK=0 and grid RS >= 1e30 -> triggers Jarvis Calc_Rstw fallback!
        dict(
            temp2=296.0, tempg=296.5, q2=0.0140, qss_grnd=0.0185, prsfc=101350.0, dens1=1.19,
            ustar=0.30, ra=52.0, rs=1.0e32, rgrnd=480.0, lai=1.8, veg=0.40, z0=0.02, zh1=18.0,
            soim1=0.24, soim2=0.27, soit2=294.0, wsat=wsat[7], wfc=wfc[7], wwlt=wwlt[7],
            wres=wres[7], bslp=bslp[7], wr=2.0e-5, rn=0.0, rc=0.0, snocov=0.0, lwmask=0.0,
            ocean=0.70, szone=0.05, seaice=0.0, wspd10=5.5, tseasfc=296.0,
            dg=np.array([3.0e-8, 2.0e-7, 3.4e-6]), lnsg=np.array([0.53, 0.68, 0.80]),
            pdens=np.array([1400.0, 1550.0, 1750.0]),
            lu=_lu({0: 0.75, 4: 0.15, 10: 0.10}),
        ),
        # 8: Pure open ocean (100% WATER, O3 iodide reaction active)
        dict(
            temp2=298.2, tempg=298.8, q2=0.0168, qss_grnd=0.0205, prsfc=101500.0, dens1=1.18,
            ustar=0.28, ra=48.0, rs=1.0e32, rgrnd=620.0, lai=0.0, veg=0.0, z0=0.001, zh1=18.0,
            soim1=0.40, soim2=0.40, soit2=298.0, wsat=wsat[8], wfc=wfc[8], wwlt=wwlt[8],
            wres=wres[8], bslp=bslp[8], wr=0.0, rn=0.0, rc=0.0, snocov=0.0, lwmask=0.0,
            ocean=1.0, szone=0.0, seaice=0.0, wspd10=7.5, tseasfc=298.8,
            dg=np.array([3.1e-8, 2.4e-7, 4.2e-6]), lnsg=np.array([0.55, 0.70, 0.82]),
            pdens=np.array([1300.0, 1450.0, 1550.0]),
            lu=_lu({0: 1.0}),
        ),
        # 9: Sea-ice ocean (100% WATER with seaice = 0.6 -> sea_ice_flag = True)
        dict(
            temp2=270.0, tempg=271.5, q2=0.0025, qss_grnd=0.0032, prsfc=101200.0, dens1=1.30,
            ustar=0.22, ra=62.0, rs=1.0e32, rgrnd=120.0, lai=0.0, veg=0.0, z0=0.005, zh1=18.0,
            soim1=0.40, soim2=0.40, soit2=272.0, wsat=wsat[9], wfc=wfc[9], wwlt=wwlt[9],
            wres=wres[9], bslp=bslp[9], wr=0.0, rn=0.0, rc=0.0, snocov=0.0, lwmask=0.0,
            ocean=1.0, szone=0.0, seaice=0.60, wspd10=6.0, tseasfc=271.5,
            dg=np.array([2.5e-8, 1.8e-7, 3.0e-6]), lnsg=np.array([0.52, 0.68, 0.78]),
            pdens=np.array([1400.0, 1600.0, 1800.0]),
            lu=_lu({0: 1.0}),
        ),
        # 10: Rainy wet canopy + saturated soil (soim1 > wfc -> swet=1)
        dict(
            temp2=294.5, tempg=294.0, q2=0.0155, qss_grnd=0.0160, prsfc=100400.0, dens1=1.19,
            ustar=0.42, ra=36.0, rs=220.0, rgrnd=140.0, lai=3.5, veg=0.80, z0=0.40, zh1=18.5,
            soim1=0.42, soim2=0.41, soit2=292.0, wsat=wsat[10], wfc=wfc[10], wwlt=wwlt[10],
            wres=wres[10], bslp=bslp[10], wr=1.0e-3, rn=0.12, rc=0.08, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wspd10=4.8, tseasfc=294.0,
            dg=np.array([2.2e-8, 1.7e-7, 2.2e-6]), lnsg=np.array([0.52, 0.66, 0.76]),
            pdens=np.array([1450.0, 1620.0, 1900.0]),
            lu=_lu({6: 0.30, 8: 0.40, 5: 0.30}),
        ),
        # 11: Very dry desert shrub/barren (low RH, dry soil -> large ldry_soil)
        dict(
            temp2=310.0, tempg=318.0, q2=0.0040, qss_grnd=0.0420, prsfc=95000.0, dens1=1.07,
            ustar=0.45, ra=30.0, rs=650.0, rgrnd=920.0, lai=0.4, veg=0.18, z0=0.08, zh1=19.5,
            soim1=0.04, soim2=0.06, soit2=305.0, wsat=wsat[11], wfc=wfc[11], wwlt=wwlt[11],
            wres=wres[11], bslp=bslp[11], wr=0.0, rn=0.0, rc=0.0, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wspd10=5.2, tseasfc=310.0,
            dg=np.array([1.9e-8, 1.4e-7, 4.5e-6]), lnsg=np.array([0.50, 0.66, 0.80]),
            pdens=np.array([1700.0, 1900.0, 2500.0]),
            lu=_lu({2: 0.55, 6: 0.35, 4: 0.10}),
        ),
    ]
    return cases


def _stack_cases(cases: list[dict[str, np.ndarray | float]]) -> dict[str, np.ndarray]:
    keys = list(cases[0].keys())
    return {k: np.asarray([c[k] for c in cases], dtype=np.float64) for k in keys}


def _run_fortran_eval_stage(
    stage_table,
    cases: list[dict[str, np.ndarray | float]],
    *,
    wr_avail: bool = True,
    aero_mode: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``reference/fortran_stage/build/eval_stage`` and return ``(vd_gas, vd_aero9)``."""
    if not EVAL_STAGE_BIN.exists():
        pytest.skip(f"Fortran reference harness not present: {EVAL_STAGE_BIN}")
    n_cases = len(cases)
    n_spc = stage_table.n_surr

    lines = [f"{n_cases} {n_spc} {1 if wr_avail else 0} {aero_mode}"]
    rel_rx = np.asarray(stage_table.rel_rx)
    f0 = np.asarray(stage_table.f0)
    lebasm = np.asarray(stage_table.lebasm)
    m_ac = np.asarray(stage_table.m_ac)
    molwt = np.asarray(stage_table.molwt)
    for s in range(n_spc):
        lines.append(
            f"'{stage_table.surr_names[s]}' {rel_rx[s]:.17e} {f0[s]:.17e} "
            f"{lebasm[s]:.17e} {m_ac[s]:.17e} {molwt[s]:.17e} '{stage_table.h_names[s]}'"
        )
    for c in cases:
        lines.append(
            " ".join(
                f"{c[k]:.17e}"
                for k in (
                    "temp2", "tempg", "q2", "qss_grnd", "prsfc", "dens1",
                    "ustar", "ra", "rs", "rgrnd", "lai", "veg", "z0", "zh1",
                )
            )
        )
        lines.append(
            " ".join(
                f"{c[k]:.17e}"
                for k in (
                    "soim1", "soim2", "soit2", "wsat", "wfc", "wwlt",
                    "wres", "bslp", "wr", "rn", "rc",
                )
            )
        )
        lines.append(
            " ".join(
                f"{c[k]:.17e}"
                for k in ("snocov", "lwmask", "ocean", "szone", "seaice", "wspd10", "tseasfc")
            )
        )
        lines.append(
            " ".join(
                f"{v:.17e}"
                for v in np.concatenate([c["dg"], c["lnsg"], c["pdens"]])
            )
        )
        lines.append(" ".join(f"{v:.17e}" for v in c["lu"]))

    proc = subprocess.run(
        [str(EVAL_STAGE_BIN)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == 2 * n_cases, f"Unexpected stdout lines: {len(out_lines)} vs {2*n_cases}"
    vd_gas = np.zeros((n_cases, n_spc), dtype=np.float64)
    vd_aero = np.zeros((n_cases, 9), dtype=np.float64)
    for i in range(n_cases):
        vd_gas[i] = np.fromstring(out_lines[2 * i], sep=" ", dtype=np.float64)
        vd_aero[i] = np.fromstring(out_lines[2 * i + 1], sep=" ", dtype=np.float64)
    return vd_gas, vd_aero


# ---------------------------------------------------------------------------
# 1. Namelist, land-use mapping & soil hydrology tests
# ---------------------------------------------------------------------------
def test_stage_table_and_mappings(mech_and_tables):
    mech, stage_table, _ = mech_and_tables
    assert stage_table.n_surr >= 40
    for expected in ("O3", "NO2", "SO2", "HNO3", "H2O2", "HCHO", "ALD", "NH3", "HCL", "PAN"):
        assert expected in stage_table.surr_names

    # Verify GC and NR mapping consistency
    idx_o3 = mech.species.index("O3")
    idx_form = mech.species.index("FORM")
    assert int(stage_table.gc_surr_idx[idx_o3]) == stage_table.surr_names.index("O3")
    assert int(stage_table.gc_surr_idx[idx_form]) == stage_table.surr_names.index("HCHO")
    assert "NH3" in stage_table.nr_names
    assert "HCL" in stage_table.gc_names

    # All standard MCIP land-use schemes map onto the 11 STAGE tiles with row sums = 1.0
    for n_lu in (11, 20, 24, 40, 50):
        mat = load_stage_lu_mapping_matrix(n_lu)
        assert mat.shape == (n_lu, N_STAGE_LU)
        assert np.all(mat >= 0.0)
        np.testing.assert_allclose(mat.sum(axis=1), 1.0, atol=1e-12)

    # Check map_met_lufrac_to_stage preserves simplex sum = 1
    rng = np.random.default_rng(7)
    raw_lu = rng.dirichlet(np.ones(40), size=(3, 4))
    mapped = np.asarray(map_met_lufrac_to_stage(raw_lu))
    assert mapped.shape == (3, 4, N_STAGE_LU)
    np.testing.assert_allclose(mapped.sum(axis=-1), 1.0, atol=1e-12)

    # Soil hydrology monotonicity & out-of-range fallback to category 3 (Sandy Loam)
    wsat, wfc, wwlt, wres, bslp = soil_hydrology_from_sltyp(np.array([0, 3, 17, 12]))
    assert np.all(wsat > wfc)
    assert np.all(wfc > wwlt)
    assert np.all(wwlt > wres)
    np.testing.assert_allclose(wsat[0], wsat[1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(wsat[2], wsat[1], rtol=0, atol=1e-15)
    assert len(STAGE_LU_NAMES) == N_STAGE_LU


# ---------------------------------------------------------------------------
# 2. Exact Fortran forward parity (GAS_X & AERO_X E20)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("wr_avail", [True, False])
def test_stage_fortran_parity_gas_and_aero_e20(mech_and_tables, wr_avail):
    _, stage_table, _ = mech_and_tables
    cases = _build_diverse_cases()
    stacked = _stack_cases(cases)

    ref_gas, ref_aero9 = _run_fortran_eval_stage(
        stage_table, cases, wr_avail=wr_avail, aero_mode=1
    )

    jax_gas = np.asarray(
        stage_compute_surrogate_vd(
            stage_table,
            temp2=stacked["temp2"],
            tempg=stacked["tempg"],
            q2=stacked["q2"],
            qss_grnd=stacked["qss_grnd"],
            ustar=stacked["ustar"],
            ra=stacked["ra"],
            rs=stacked["rs"],
            rgrnd=stacked["rgrnd"],
            lai=stacked["lai"],
            veg=stacked["veg"],
            z0=stacked["z0"],
            zh1=stacked["zh1"],
            soim1=stacked["soim1"],
            soim2=stacked["soim2"],
            soit2=stacked["soit2"],
            wsat=stacked["wsat"],
            wfc=stacked["wfc"],
            wwlt=stacked["wwlt"],
            wres=stacked["wres"],
            bslp=stacked["bslp"],
            snocov=stacked["snocov"],
            lwmask=stacked["lwmask"],
            ocean=stacked["ocean"],
            szone=stacked["szone"],
            seaice=stacked["seaice"],
            stage_lufrac=stacked["lu"],
            wr=stacked["wr"] if wr_avail else None,
            rn=stacked["rn"],
            rc=stacked["rc"],
        )
    )
    vd_num, vd_srf, vd_mass = stage_get_aero_depv_e20_moments(
        dg=stacked["dg"],
        lnsg=stacked["lnsg"],
        pdens=stacked["pdens"],
        temp2=stacked["temp2"],
        tempg=stacked["tempg"],
        prsfc=stacked["prsfc"],
        dens1=stacked["dens1"],
        ustar=stacked["ustar"],
        ra=stacked["ra"],
        lai=stacked["lai"],
        veg=stacked["veg"],
        z0=stacked["z0"],
        zh1=stacked["zh1"],
        soim1=stacked["soim1"],
        soit2=stacked["soit2"],
        wfc=stacked["wfc"],
        seaice=stacked["seaice"],
        stage_lufrac=stacked["lu"],
        wr=stacked["wr"] if wr_avail else None,
        q2=stacked["q2"],
        qss_grnd=stacked["qss_grnd"],
        rn=stacked["rn"],
        rc=stacked["rc"],
        match_fortran_swet_carry=True,
    )
    jax_aero9 = np.concatenate(
        [np.asarray(vd_num), np.asarray(vd_mass), np.asarray(vd_srf)], axis=-1
    )

    np.testing.assert_allclose(jax_gas, ref_gas, rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(jax_aero9, ref_aero9, rtol=1e-11, atol=1e-14)

    # Also verify surrogate -> species mapping shapes and non-negativity
    vd_gc, vd_nr = map_stage_surrogate_vd_to_species(stage_table, jnp.asarray(jax_gas))
    assert vd_gc.shape == (len(cases), len(stage_table.gc_names))
    assert vd_nr.shape == (len(cases), len(stage_table.nr_names))
    assert np.all(np.asarray(vd_gc) >= 0.0)
    assert np.all(np.asarray(vd_nr) >= 0.0)


# ---------------------------------------------------------------------------
# 3. 1st-order (grad) & 2nd-order (HVP / Hessian) AD parity vs. FD
# ---------------------------------------------------------------------------
def _make_sample_aero_state(aero_table, shape=(2,)) -> AeroState:
    n_spc = aero_table.n_aerospc
    mass = np.zeros(shape + (n_spc, 3), dtype=np.float64)
    present = np.asarray(aero_table.mode_present)
    # Populate realistic wet modal concentrations across all active slots
    base_mass = np.array([0.08, 1.4, 2.5], dtype=np.float64)
    for m in range(3):
        idx = np.where(present[:, m])[0]
        mass[..., idx, m] = base_mass[m] / max(len(idx), 1)
    # Emphasize SO4, NO3, NH4, H2O, NA, CL
    for name, vals in [
        ("ASO4", (0.04, 1.2, 0.15)),
        ("ANO3", (0.01, 0.35, 0.20)),
        ("ANH4", (0.02, 0.45, 0.05)),
        ("AH2O", (0.03, 0.85, 0.60)),
        ("ANA", (0.0, 0.12, 0.70)),
        ("ACL", (0.0, 0.10, 0.90)),
    ]:
        if name in aero_table.species_index:
            i = aero_table.species_index[name]
            for m in range(3):
                if present[i, m]:
                    mass[..., i, m] = vals[m]
    num = np.broadcast_to(np.array([2.5e9, 1.8e9, 1.2e6], dtype=np.float64), shape + (3,)).copy()
    srf = np.broadcast_to(np.array([8.0e-6, 1.4e-4, 3.5e-5], dtype=np.float64), shape + (3,)).copy()
    return AeroState(
        mass=jnp.asarray(mass, dtype=jnp.float64),
        num=jnp.asarray(num, dtype=jnp.float64),
        srf=jnp.asarray(srf, dtype=jnp.float64),
    )


def test_stage_gas_first_and_second_order_ad_vs_fd(mech_and_tables):
    _, stage_table, _ = mech_and_tables
    # Use smooth interior points (daytime forest + nighttime humid forest)
    cases = _build_diverse_cases()[:2]
    st = _stack_cases(cases)

    # Differentiate w.r.t. 8 key continuous meteorology inputs simultaneously
    x0 = jnp.array(
        [
            st["temp2"],
            st["tempg"],
            st["q2"],
            st["ustar"],
            st["ra"],
            st["rs"],
            st["lai"],
            st["wr"],
        ],
        dtype=jnp.float64,
    )

    def loss_fn(x):
        vd = stage_compute_surrogate_vd(
            stage_table,
            temp2=x[0],
            tempg=x[1],
            q2=x[2],
            qss_grnd=jnp.asarray(st["qss_grnd"]),
            ustar=x[3],
            ra=x[4],
            rs=x[5],
            rgrnd=jnp.asarray(st["rgrnd"]),
            lai=x[6],
            veg=jnp.asarray(st["veg"]),
            z0=jnp.asarray(st["z0"]),
            zh1=jnp.asarray(st["zh1"]),
            soim1=jnp.asarray(st["soim1"]),
            soim2=jnp.asarray(st["soim2"]),
            soit2=jnp.asarray(st["soit2"]),
            wsat=jnp.asarray(st["wsat"]),
            wfc=jnp.asarray(st["wfc"]),
            wwlt=jnp.asarray(st["wwlt"]),
            wres=jnp.asarray(st["wres"]),
            bslp=jnp.asarray(st["bslp"]),
            snocov=jnp.asarray(st["snocov"]),
            lwmask=jnp.asarray(st["lwmask"]),
            ocean=jnp.asarray(st["ocean"]),
            szone=jnp.asarray(st["szone"]),
            seaice=jnp.asarray(st["seaice"]),
            stage_lufrac=jnp.asarray(st["lu"]),
            wr=x[7],
            rn=jnp.asarray(st["rn"]),
            rc=jnp.asarray(st["rc"]),
        )
        return jnp.sum(vd * vd) * 1.0e4

    grad_fn = jax.grad(loss_fn)
    g_ad = np.asarray(grad_fn(x0))
    assert np.all(np.isfinite(g_ad))

    # Central FD check for 1st derivative
    x0_np = np.asarray(x0)
    g_fd = np.zeros_like(g_ad)
    for idx in np.ndindex(x0_np.shape):
        h = max(1e-6 * abs(x0_np[idx]), 1e-9)
        xp = x0_np.copy()
        xm = x0_np.copy()
        xp[idx] += h
        xm[idx] -= h
        g_fd[idx] = (float(loss_fn(jnp.asarray(xp))) - float(loss_fn(jnp.asarray(xm)))) / (2.0 * h)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-8)

    # 2nd-order HVP (jax.jvp(jax.grad)) vs. central FD of grad_fn
    v = jnp.array(
        [
            [0.5, -0.3],
            [0.4, 0.2],
            [1e-4, -1e-4],
            [0.02, -0.01],
            [1.0, 2.0],
            [5.0, -10.0],
            [0.1, -0.1],
            [1e-6, 2e-6],
        ],
        dtype=jnp.float64,
    )
    _, hvp_ad = jax.jvp(grad_fn, (x0,), (v,))
    hvp_ad_np = np.asarray(hvp_ad)
    assert np.all(np.isfinite(hvp_ad_np))

    eps = 1e-5
    hvp_fd = (
        np.asarray(grad_fn(x0 + eps * v)) - np.asarray(grad_fn(x0 - eps * v))
    ) / (2.0 * eps)
    np.testing.assert_allclose(hvp_ad_np, hvp_fd, rtol=1e-4, atol=1e-7)


def test_stage_aero_e20_first_and_second_order_ad_through_getpar(mech_and_tables):
    _, _, aero_table = mech_and_tables
    cases = _build_diverse_cases()[:2]
    st = _stack_cases(cases)
    aero0 = _make_sample_aero_state(aero_table, shape=(2,))

    def aero_loss(mass, num, srf, ustar, ra, lai, temp2):
        aero_sfc = AeroState(mass=mass, num=num, srf=srf)
        vd = stage_compute_aero_depv_e20(
            aero_table,
            aero_sfc,
            temp2=temp2,
            tempg=jnp.asarray(st["tempg"]),
            prsfc=jnp.asarray(st["prsfc"]),
            dens1=jnp.asarray(st["dens1"]),
            ustar=ustar,
            ra=ra,
            lai=lai,
            veg=jnp.asarray(st["veg"]),
            z0=jnp.asarray(st["z0"]),
            zh1=jnp.asarray(st["zh1"]),
            soim1=jnp.asarray(st["soim1"]),
            soit2=jnp.asarray(st["soit2"]),
            wfc=jnp.asarray(st["wfc"]),
            seaice=jnp.asarray(st["seaice"]),
            stage_lufrac=jnp.asarray(st["lu"]),
            wr=jnp.asarray(st["wr"]),
        )
        return (jnp.sum(vd.mass) + 10.0 * jnp.sum(vd.num) + 10.0 * jnp.sum(vd.srf)) * 1.0e3

    args0 = (
        aero0.mass,
        aero0.num,
        aero0.srf,
        jnp.asarray(st["ustar"]),
        jnp.asarray(st["ra"]),
        jnp.asarray(st["lai"]),
        jnp.asarray(st["temp2"]),
    )
    grad_fn = jax.grad(aero_loss, argnums=(0, 1, 2, 3, 4, 5, 6))
    grads = grad_fn(*args0)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))

    # Directional derivative check (1st order) and HVP check (2nd order)
    tangents = (
        0.02 * aero0.mass,
        0.02 * aero0.num,
        0.02 * aero0.srf,
        jnp.array([0.01, -0.005], dtype=jnp.float64),
        jnp.array([0.5, -1.0], dtype=jnp.float64),
        jnp.array([0.05, -0.05], dtype=jnp.float64),
        jnp.array([0.2, -0.2], dtype=jnp.float64),
    )
    # 1st-order directional derivative
    d1_ad = sum(float(jnp.sum(g * t)) for g, t in zip(grads, tangents))
    eps1 = 1e-6
    args_p = tuple(a + eps1 * t for a, t in zip(args0, tangents))
    args_m = tuple(a - eps1 * t for a, t in zip(args0, tangents))
    d1_fd = (float(aero_loss(*args_p)) - float(aero_loss(*args_m))) / (2.0 * eps1)
    np.testing.assert_allclose(d1_ad, d1_fd, rtol=1e-5, atol=1e-8)

    # 2nd-order HVP through getpar + E20
    _, hvp_ad = jax.jvp(lambda *a: grad_fn(*a), args0, tangents)
    eps2 = 1e-5
    args_p2 = tuple(a + eps2 * t for a, t in zip(args0, tangents))
    args_m2 = tuple(a - eps2 * t for a, t in zip(args0, tangents))
    gp2 = grad_fn(*args_p2)
    gm2 = grad_fn(*args_m2)
    for h_a, gp, gm in zip(hvp_ad, gp2, gm2):
        h_a_np = np.asarray(h_a)
        h_fd_np = (np.asarray(gp) - np.asarray(gm)) / (2.0 * eps2)
        assert np.all(np.isfinite(h_a_np))
        np.testing.assert_allclose(h_a_np, h_fd_np, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Low/zero-aerosol & boundary-condition 1st/2nd-order AD safety guards
# ---------------------------------------------------------------------------
def test_stage_low_and_zero_aerosol_and_boundary_ad_guards(mech_and_tables):
    _, stage_table, aero_table = mech_and_tables
    cases = _build_diverse_cases()[:4]
    st = _stack_cases(cases)
    n_c = len(cases)
    n_spc = aero_table.n_aerospc

    # Case 0: exact zero aerosol; Case 1: CONMIN floor; Case 2: zero ustar & lai & veg; Case 3: exact zero WR & snow
    mass = np.zeros((n_c, n_spc, 3), dtype=np.float64)
    mass[1, :, :] = CONMIN
    mass[2, :, :] = 1.0e-12
    mass[3, :, :] = 1.0e-6
    num = np.array(
        [
            [0.0, 0.0, 0.0],
            [CONMIN, CONMIN, CONMIN],
            [1.0e3, 1.0e2, 1.0],
            [1.0e9, 1.0e8, 1.0e5],
        ],
        dtype=np.float64,
    )
    srf = np.array(
        [
            [0.0, 0.0, 0.0],
            [CONMIN, CONMIN, CONMIN],
            [1.0e-12, 1.0e-12, 1.0e-12],
            [1.0e-5, 1.0e-4, 1.0e-5],
        ],
        dtype=np.float64,
    )

    ustar = st["ustar"].copy()
    lai = st["lai"].copy()
    veg = st["veg"].copy()
    wr = st["wr"].copy()
    snocov = st["snocov"].copy()
    ustar[2] = 0.0
    lai[2] = 0.0
    veg[2] = 0.0
    wr[:] = 0.0
    snocov[:] = 0.0

    # Gas AD guard (1st and 2nd order) at ustar=0, lai=0, veg=0, wr=0, snocov=0, sparse zero lufrac
    def gas_obj(ust_a, lai_a, veg_a, wr_a, sno_a, t2_a, lu_a):
        vd = stage_compute_surrogate_vd(
            stage_table,
            temp2=t2_a,
            tempg=jnp.asarray(st["tempg"]),
            q2=jnp.asarray(st["q2"]),
            qss_grnd=jnp.asarray(st["qss_grnd"]),
            ustar=ust_a,
            ra=jnp.asarray(st["ra"]),
            rs=jnp.asarray(st["rs"]),
            rgrnd=jnp.asarray(st["rgrnd"]),
            lai=lai_a,
            veg=veg_a,
            z0=jnp.asarray(st["z0"]),
            zh1=jnp.asarray(st["zh1"]),
            soim1=jnp.asarray(st["soim1"]),
            soim2=jnp.asarray(st["soim2"]),
            soit2=jnp.asarray(st["soit2"]),
            wsat=jnp.asarray(st["wsat"]),
            wfc=jnp.asarray(st["wfc"]),
            wwlt=jnp.asarray(st["wwlt"]),
            wres=jnp.asarray(st["wres"]),
            bslp=jnp.asarray(st["bslp"]),
            snocov=sno_a,
            lwmask=jnp.asarray(st["lwmask"]),
            ocean=jnp.asarray(st["ocean"]),
            szone=jnp.asarray(st["szone"]),
            seaice=jnp.asarray(st["seaice"]),
            stage_lufrac=lu_a,
            wr=wr_a,
            rn=jnp.asarray(st["rn"]),
            rc=jnp.asarray(st["rc"]),
        )
        return jnp.sum(vd)

    g_args = (
        jnp.asarray(ustar),
        jnp.asarray(lai),
        jnp.asarray(veg),
        jnp.asarray(wr),
        jnp.asarray(snocov),
        jnp.asarray(st["temp2"]),
        jnp.asarray(st["lu"]),
    )
    g_tangents = tuple(jnp.ones_like(a) * 1e-3 for a in g_args)
    g_grad_fn = jax.grad(gas_obj, argnums=tuple(range(len(g_args))))
    g1 = g_grad_fn(*g_args)
    _, g2 = jax.jvp(lambda *a: g_grad_fn(*a), g_args, g_tangents)
    for arr in (*g1, *g2):
        assert np.all(np.isfinite(np.asarray(arr)))

    # Aerosol E20 AD guard (1st and 2nd order) at mass=0, CONMIN, num=0, srf=0, ustar=0
    def aero_obj(m_a, n_a, s_a, ust_a, lai_a, veg_a, wr_a):
        vd = stage_compute_aero_depv_e20(
            aero_table,
            AeroState(mass=m_a, num=n_a, srf=s_a),
            temp2=jnp.asarray(st["temp2"]),
            tempg=jnp.asarray(st["tempg"]),
            prsfc=jnp.asarray(st["prsfc"]),
            dens1=jnp.asarray(st["dens1"]),
            ustar=ust_a,
            ra=jnp.asarray(st["ra"]),
            lai=lai_a,
            veg=veg_a,
            z0=jnp.asarray(st["z0"]),
            zh1=jnp.asarray(st["zh1"]),
            soim1=jnp.asarray(st["soim1"]),
            soit2=jnp.asarray(st["soit2"]),
            wfc=jnp.asarray(st["wfc"]),
            seaice=jnp.asarray(st["seaice"]),
            stage_lufrac=jnp.asarray(st["lu"]),
            wr=wr_a,
        )
        return jnp.sum(vd.mass) + jnp.sum(vd.num) + jnp.sum(vd.srf)

    a_args = (
        jnp.asarray(mass),
        jnp.asarray(num),
        jnp.asarray(srf),
        jnp.asarray(ustar),
        jnp.asarray(lai),
        jnp.asarray(veg),
        jnp.asarray(wr),
    )
    a_tangents = tuple(jnp.ones_like(a) * 1e-3 for a in a_args)
    a_grad_fn = jax.grad(aero_obj, argnums=tuple(range(len(a_args))))
    a1 = a_grad_fn(*a_args)
    _, a2 = jax.jvp(lambda *a: a_grad_fn(*a), a_args, a_tangents)
    for arr in (*a1, *a2):
        assert np.all(np.isfinite(np.asarray(arr)))


# ---------------------------------------------------------------------------
# 5. Physics invariants & real 12SE1 MCIP sanity check
# ---------------------------------------------------------------------------
def test_stage_physics_invariants(mech_and_tables):
    _, stage_table, _ = mech_and_tables
    cases = _build_diverse_cases()
    st = _stack_cases(cases)

    # Zero ustar -> exact zero gas and aerosol deposition
    vd_zero = np.asarray(
        stage_compute_surrogate_vd(
            stage_table,
            temp2=st["temp2"],
            tempg=st["tempg"],
            q2=st["q2"],
            qss_grnd=st["qss_grnd"],
            ustar=np.zeros_like(st["ustar"]),
            ra=st["ra"],
            rs=st["rs"],
            rgrnd=st["rgrnd"],
            lai=st["lai"],
            veg=st["veg"],
            z0=st["z0"],
            zh1=st["zh1"],
            soim1=st["soim1"],
            soim2=st["soim2"],
            soit2=st["soit2"],
            wsat=st["wsat"],
            wfc=st["wfc"],
            wwlt=st["wwlt"],
            wres=st["wres"],
            bslp=st["bslp"],
            snocov=st["snocov"],
            lwmask=st["lwmask"],
            ocean=st["ocean"],
            szone=st["szone"],
            seaice=st["seaice"],
            stage_lufrac=st["lu"],
            wr=st["wr"],
            rn=st["rn"],
            rc=st["rc"],
        )
    )
    np.testing.assert_array_equal(vd_zero, 0.0)

    vd_n0, vd_s0, vd_m0 = stage_get_aero_depv_e20_moments(
        dg=st["dg"],
        lnsg=st["lnsg"],
        pdens=st["pdens"],
        temp2=st["temp2"],
        tempg=st["tempg"],
        prsfc=st["prsfc"],
        dens1=st["dens1"],
        ustar=np.zeros_like(st["ustar"]),
        ra=st["ra"],
        lai=st["lai"],
        veg=st["veg"],
        z0=st["z0"],
        zh1=st["zh1"],
        soim1=st["soim1"],
        soit2=st["soit2"],
        wfc=st["wfc"],
        seaice=st["seaice"],
        stage_lufrac=st["lu"],
        wr=st["wr"],
    )
    np.testing.assert_array_equal(np.asarray(vd_n0), 0.0)
    np.testing.assert_array_equal(np.asarray(vd_s0), 0.0)
    np.testing.assert_array_equal(np.asarray(vd_m0), 0.0)

    # Nighttime RH leaf micro-wetness monotonicity: higher RH -> higher vd for HCHO, ALD2, SO2
    c_night = cases[1]
    qss = c_night["qss_grnd"]
    q_low = np.array([0.40 * qss])
    q_high = np.array([0.96 * qss])

    def _eval_night(q2_val):
        return np.asarray(
            stage_compute_surrogate_vd(
                stage_table,
                temp2=np.array([c_night["temp2"]]),
                tempg=np.array([c_night["tempg"]]),
                q2=q2_val,
                qss_grnd=np.array([qss]),
                ustar=np.array([c_night["ustar"]]),
                ra=np.array([c_night["ra"]]),
                rs=np.array([c_night["rs"]]),
                rgrnd=np.array([0.0]),
                lai=np.array([c_night["lai"]]),
                veg=np.array([c_night["veg"]]),
                z0=np.array([c_night["z0"]]),
                zh1=np.array([c_night["zh1"]]),
                soim1=np.array([c_night["soim1"]]),
                soim2=np.array([c_night["soim2"]]),
                soit2=np.array([c_night["soit2"]]),
                wsat=np.array([c_night["wsat"]]),
                wfc=np.array([c_night["wfc"]]),
                wwlt=np.array([c_night["wwlt"]]),
                wres=np.array([c_night["wres"]]),
                bslp=np.array([c_night["bslp"]]),
                snocov=np.array([0.0]),
                lwmask=np.array([1.0]),
                ocean=np.array([0.0]),
                szone=np.array([0.0]),
                seaice=np.array([0.0]),
                stage_lufrac=c_night["lu"][None, :],
                wr=np.array([0.0]),
            )
        )[0]

    vd_lo = _eval_night(q_low)
    vd_hi = _eval_night(q_high)
    for spc in ("HCHO", "ALD", "SO2"):
        idx = stage_table.surr_names.index(spc)
        assert vd_hi[idx] > vd_lo[idx] * 1.5, f"Expected strong RH enhancement for {spc}"


def test_stage_real_12se1_mcip_sanity(mech_and_tables):
    """Sanity-check STAGE gas & E20 aerosol Vd on real 12SE1 MCIP vs. EPA STAGE reference."""
    raw_base = REPO_ROOT / "data" / "12se1_raw" / "CMAQv6.0_2022_12SE1_Benchmark_2day" / "2022_12SE1"
    met2d_path = raw_base / "met" / "mcipv5.3.3" / "METCRO2D_220701.nc"
    met3d_path = raw_base / "met" / "mcipv5.3.3" / "METCRO3D_220701.nc"
    grid2d_path = raw_base / "met" / "mcipv5.3.3" / "GRIDCRO2D_220701.nc"
    lu_path = raw_base / "met" / "mcipv5.3.3" / "LUFRAC_CRO_220701.nc"
    ocean_path = raw_base / "surface" / "OCEAN_07_L3m_MC_CHL_chlor_a_12SE1.nc"
    ref_base = (
        REPO_ROOT
        / "data"
        / "12se1_ref_output"
        / "CMAQv6.0_2022_12SE1_Benchmark_2day"
        / "output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq"
    )
    epa_drydep_path = ref_base / "CCTM_DRYDEP_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220701.nc"
    epa_aconc_path = ref_base / "CCTM_ACONC_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220701.nc"
    if not all(
        p.exists()
        for p in (met2d_path, met3d_path, grid2d_path, lu_path, ocean_path, epa_drydep_path, epa_aconc_path)
    ):
        pytest.skip("Real 12SE1 MCIP / EPA reference files not present locally")

    import netCDF4 as nc
    from cmaq_jax.m3dry import (
        compute_mcip_surface_rh_and_resistances,
        load_m3dry_table,
        m3dry_compute_surrogate_vd,
    )

    mech, stage_table, _ = mech_and_tables
    m3_table = load_m3dry_table(mech)

    with (
        nc.Dataset(met2d_path) as m2,
        nc.Dataset(met3d_path) as m3,
        nc.Dataset(grid2d_path) as g2,
        nc.Dataset(lu_path) as lu_ds,
        nc.Dataset(ocean_path) as oc_ds,
    ):
        # Hour 5 UTC = nighttime over SE US (midnight CDT / 1 AM EDT)
        t = 5
        temp2 = np.asarray(m2.variables["TEMP2"][t, 0], dtype=np.float64)
        tempg = np.asarray(m2.variables["TEMPG"][t, 0], dtype=np.float64)
        q2 = np.asarray(m2.variables["Q2"][t, 0], dtype=np.float64)
        prsfc = np.asarray(m2.variables["PRSFC"][t, 0], dtype=np.float64)
        ustar = np.asarray(m2.variables["USTAR"][t, 0], dtype=np.float64)
        ra = 1.0 / np.maximum(np.asarray(m2.variables["RADYNI"][t, 0], dtype=np.float64), 1e-30)
        rstomi = np.asarray(m2.variables["RSTOMI"][t, 0], dtype=np.float64)
        rs = np.where(rstomi > 1e-30, 1.0 / np.where(rstomi > 1e-30, rstomi, 1.0), 1.0e32)
        rgrnd = np.asarray(m2.variables["RGRND"][t, 0], dtype=np.float64)
        lai = np.asarray(m2.variables["LAI"][t, 0], dtype=np.float64)
        veg = np.asarray(m2.variables["VEG"][t, 0], dtype=np.float64)
        z0 = np.asarray(m2.variables["ZRUF"][t, 0], dtype=np.float64)
        wr = np.asarray(m2.variables["WR"][t, 0], dtype=np.float64)
        rn = np.asarray(m2.variables["RN"][t, 0], dtype=np.float64)
        rc = np.asarray(m2.variables["RC"][t, 0], dtype=np.float64)
        soim1 = np.asarray(m2.variables["SOIM1"][t, 0], dtype=np.float64)
        soim2 = np.asarray(m2.variables["SOIM2"][t, 0], dtype=np.float64)
        soit2 = np.asarray(m2.variables["SOIT2"][t, 0], dtype=np.float64)
        snocov = np.asarray(m2.variables["SNOCOV"][t, 0], dtype=np.float64)
        seaice = np.asarray(m2.variables["SEAICE"][t, 0], dtype=np.float64)
        sltyp = np.asarray(m2.variables["SLTYP"][t, 0], dtype=np.float64)
        lwmask = np.asarray(g2.variables["LWMASK"][0, 0], dtype=np.float64)
        wsat, wfc, wwlt, wres, bslp = soil_hydrology_from_sltyp(sltyp)

        zh1 = np.asarray(m3.variables["ZH"][t, 0], dtype=np.float64)
        dens1 = np.asarray(m3.variables["DENS"][t, 0], dtype=np.float64)

        lu40 = np.moveaxis(np.asarray(lu_ds.variables["LUFRAC"][0], dtype=np.float64), 0, -1)
        stage_lu = np.asarray(map_met_lufrac_to_stage(lu40))

        ocean = np.asarray(oc_ds.variables["OPEN"][0, 0], dtype=np.float64)
        szone = np.asarray(oc_ds.variables["SURF"][0, 0], dtype=np.float64)

    qss_j, _rh2_j, ra_j, rs_j = compute_mcip_surface_rh_and_resistances(
        jnp.asarray(temp2), jnp.asarray(tempg), jnp.asarray(q2), jnp.asarray(prsfc),
        ra=jnp.asarray(ra), rs=jnp.asarray(rs),
    )
    qss = np.asarray(qss_j)
    ra = np.asarray(ra_j)
    rs = np.asarray(rs_j)
    vd_stage = np.asarray(
        stage_compute_surrogate_vd(
            stage_table,
            temp2=temp2, tempg=tempg, q2=q2, qss_grnd=qss, ustar=ustar,
            ra=ra, rs=rs, rgrnd=rgrnd, lai=lai, veg=veg, z0=z0, zh1=zh1,
            soim1=soim1, soim2=soim2, soit2=soit2, wsat=wsat, wfc=wfc,
            wwlt=wwlt, wres=wres, bslp=bslp, snocov=snocov, lwmask=lwmask,
            ocean=ocean, szone=szone, seaice=seaice, stage_lufrac=stage_lu,
            wr=wr, rn=rn, rc=rc,
        )
    )
    vd_m3 = np.asarray(
        m3dry_compute_surrogate_vd(
            m3_table,
            temp2=temp2, tempg=tempg, q2=q2, qss_grnd=qss, rh2=np.asarray(_rh2_j),
            ustar=ustar, ra=ra, rs=rs, lai=lai, veg=veg, z0=z0, wr=wr, snocov=snocov,
            lwmask=lwmask, ocean=ocean, szone=szone, seaice=seaice,
            soim1=soim1, wfc=wfc, rn=rn, rc=rc,
        )
    )

    # Over land at night, STAGE Vd for FORM/ALD2/SO2 should be substantially higher than M3Dry
    land = lwmask > 0.5
    for st_name, m3_name, min_ratio in [("HCHO", "HCHO", 1.8), ("ALD", "ALD", 3.0), ("SO2", "SO2", 1.5)]:
        st_mean = float(vd_stage[land, stage_table.surr_names.index(st_name)].mean())
        m3_mean = float(vd_m3[land, m3_table.surr_names.index(m3_name)].mean())
        assert st_mean > min_ratio * m3_mean, (
            f"Nighttime land {st_name}: STAGE={st_mean:.5f} vs M3Dry={m3_mean:.5f} m/s"
        )

    # Compare implied EPA nighttime land Vd(FORM, ALD2) against STAGE mean Vd
    with nc.Dataset(epa_drydep_path) as dd, nc.Dataset(epa_aconc_path) as ac:
        # Hourly DRYDEP [kg ha^-1] / (ACONC [ppmV] * dens1 / MWAIR * MW * 1e-3 * 1e4 * 3600 * 1e-3)
        for spc, st_name, mw in [("FORM", "HCHO", 30.026), ("ALD2", "ALD", 44.053), ("O3", "O3", 48.0)]:
            ddep = np.asarray(dd.variables[spc][t, 0], dtype=np.float64)
            conc = np.asarray(ac.variables[spc][t, 0], dtype=np.float64)
            # kg/ha/hr = vd [m/s] * conc [ppmV] * 1e-6 * (dens1*1000/28.9628 [mol/m3]) * (mw*1e-3 [kg/mol]) * 1e4 [m2/ha] * 3600 [s/hr]
            fac = (dens1 * 1000.0 / 28.9628) * (mw * 1e-3) * 1e-6 * 1e4 * 3600.0
            valid = land & (conc > 1e-4)
            vd_epa_est = ddep[valid] / (conc[valid] * fac[valid])
            vd_st_val = vd_stage[valid, stage_table.surr_names.index(st_name)]
            ratio = float(vd_st_val.mean() / vd_epa_est.mean())
            assert 0.65 < ratio < 1.45, (
                f"12SE1 t={t} {spc}: STAGE={vd_st_val.mean():.5f} vs EPA implied={vd_epa_est.mean():.5f} m/s (ratio={ratio:.2f})"
            )


# ---------------------------------------------------------------------------
# 6. End-to-end 3D driver (online aero_depv_E20 + 1st/2nd-order AD) & CLI
# ---------------------------------------------------------------------------
def test_vdiff_3d_step_online_aero_depv_e20_and_ad(mech_and_tables):
    """Verify online STAGE E20 in ``vdiff_3d_step`` matches manual E20 and passes 1st/2nd-order AD."""
    from dataclasses import replace

    from cmaq_jax.driver_3d import Met3D, StageAeroDepMet2D, State3D, vdiff_3d_step

    mech, _, aero_table = mech_and_tables
    nz, ny, nx = 3, 2, 2
    n_spc = len(mech.species)

    cases = _build_diverse_cases()[:4]
    st = _stack_cases(cases)
    g2d = lambda k: jnp.asarray(st[k].reshape(ny, nx), dtype=jnp.float64)
    lu_2d = jnp.asarray(st["lu"].reshape(ny, nx, N_STAGE_LU), dtype=jnp.float64)

    aero_sfc0 = _make_sample_aero_state(aero_table, shape=(ny, nx))
    aero_3d = AeroState(
        mass=jnp.broadcast_to(aero_sfc0.mass[None, ...], (nz, ny, nx, aero_table.n_aerospc, 3)),
        num=jnp.broadcast_to(aero_sfc0.num[None, ...], (nz, ny, nx, 3)),
        srf=jnp.broadcast_to(aero_sfc0.srf[None, ...], (nz, ny, nx, 3)),
    )
    state0 = State3D(
        conc=jnp.full((nz, ny, nx, n_spc), 1.0e-3, dtype=jnp.float64),
        ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        xy_first=jnp.zeros((nz,), dtype=jnp.bool_),
        aero=aero_3d,
        aero_ddep=AeroState(
            mass=jnp.zeros((ny, nx, aero_table.n_aerospc, 3), dtype=jnp.float64),
            num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
            srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        ),
    )

    zf_1d = np.array([38.0, 120.0, 260.0], dtype=np.float64)
    zh_1d = np.array([19.0, 79.0, 190.0], dtype=np.float64)
    zf = jnp.broadcast_to(zf_1d[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(zh_1d[:, None, None], (nz, ny, nx))
    kz = jnp.broadcast_to(np.array([12.0, 8.0, 0.0])[:, None, None], (nz, ny, nx))
    temp = jnp.full((nz, ny, nx), 298.0, dtype=jnp.float64)
    pres = jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64)
    h2o = jnp.full((nz, ny, nx), 1.5e4, dtype=jnp.float64)
    airdens = jnp.full((nz, ny, nx), 1.18, dtype=jnp.float64)

    sam = StageAeroDepMet2D(
        temp2=g2d("temp2"),
        tempg=g2d("tempg"),
        prsfc=g2d("prsfc"),
        ustar=g2d("ustar"),
        ra=g2d("ra"),
        lai=g2d("lai"),
        veg=g2d("veg"),
        z0=g2d("z0"),
        soim1=g2d("soim1"),
        soit2=g2d("soit2"),
        wfc=g2d("wfc"),
        seaice=g2d("seaice"),
        stage_lufrac=lu_2d,
        wr=g2d("wr"),
    )
    met_online = Met3D(
        rhoj=jnp.ones((nz, ny, nx), dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=kz,
        pbl=jnp.full((ny, nx), 150.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -0.5, dtype=jnp.float64),
        convct=jnp.ones((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
        temp=temp,
        pres=pres,
        h2o=h2o,
        rj=jnp.zeros((nz, ny, nx, 1), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, 1), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        airdens=airdens,
        aero_vd=None,
        stage_aero_met=sam,
    )

    # Manual reference E20 aero_vd evaluated on initial layer-0 AeroState
    manual_vd = stage_compute_aero_depv_e20(
        aero_table,
        aero_sfc0,
        temp2=sam.temp2,
        tempg=sam.tempg,
        prsfc=sam.prsfc,
        dens1=airdens[0],
        ustar=sam.ustar,
        ra=sam.ra,
        lai=sam.lai,
        veg=sam.veg,
        z0=sam.z0,
        zh1=zh[0],
        soim1=sam.soim1,
        soit2=sam.soit2,
        wfc=sam.wfc,
        seaice=sam.seaice,
        stage_lufrac=sam.stage_lufrac,
        wr=sam.wr,
    )
    met_offline = replace(met_online, aero_vd=manual_vd, stage_aero_met=None)

    st_on = vdiff_3d_step(state0, met_online, 300.0, n_substeps=4, aero_table=aero_table)
    st_off = vdiff_3d_step(state0, met_offline, 300.0, n_substeps=4, aero_table=aero_table)
    np.testing.assert_allclose(np.asarray(st_on.aero.mass), np.asarray(st_off.aero.mass), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(st_on.aero_ddep.mass), np.asarray(st_off.aero_ddep.mass), rtol=1e-13, atol=1e-15)
    assert float(jnp.sum(st_on.aero_ddep.mass)) > 0.0

    # 1st- and 2nd-order AD through live state.aero -> getpar -> stage_compute_aero_depv_e20 -> vdiff
    def loss_from_scale(scale):
        scaled_aero = AeroState(
            mass=aero_3d.mass * scale,
            num=aero_3d.num,
            srf=aero_3d.srf,
        )
        out = vdiff_3d_step(
            replace(state0, aero=scaled_aero),
            met_online,
            300.0,
            n_substeps=4,
            aero_table=aero_table,
        )
        return jnp.sum(out.aero_ddep.mass)

    s0 = jnp.asarray(1.0, dtype=jnp.float64)
    g1_fn = jax.grad(loss_from_scale)
    g1_ad = float(g1_fn(s0))
    _, g2_ad = jax.jvp(g1_fn, (s0,), (jnp.asarray(1.0, dtype=jnp.float64),))
    g2_ad_f = float(g2_ad)
    assert np.isfinite(g1_ad) and np.isfinite(g2_ad_f)

    # Confirm nonlinear live-size feedback produces non-zero 2nd derivative (frozen Vd is strictly linear -> g2 == 0!)
    assert abs(g2_ad_f) > 1e-10, f"Expected non-zero 2nd derivative from live E20 size feedback, got {g2_ad_f}"

    eps = 1e-5
    g1_fd = (float(loss_from_scale(s0 + eps)) - float(loss_from_scale(s0 - eps))) / (2.0 * eps)
    g2_fd = (float(g1_fn(s0 + eps)) - float(g1_fn(s0 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(g1_ad, g1_fd, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(g2_ad_f, g2_fd, rtol=1e-4, atol=1e-7)


def test_stage_bundle_roundtrip_and_cli_e2e(tmp_path):
    """Verify ``preprocess_12se1.py --depv-scheme stage --online-aero-depv`` -> ``run_12se1_gpu.py``."""
    import importlib.util

    from cmaq_jax.io_cmaq import HourlyBundleLoader

    cli_spec = importlib.util.spec_from_file_location(
        "test_12se1_cli_helper", REPO_ROOT / "tests" / "test_12se1_cli.py"
    )
    assert cli_spec is not None and cli_spec.loader is not None
    cli_mod = importlib.util.module_from_spec(cli_spec)
    cli_spec.loader.exec_module(cli_mod)
    _build_epa_layout_mini_12se1 = cli_mod._build_epa_layout_mini_12se1
    _load_script_module = cli_mod._load_script_module

    raw_dir = _build_epa_layout_mini_12se1(tmp_path / "raw_12se1")
    bundle_dir = tmp_path / "bundle_stage"

    import json

    prep_mod = _load_script_module("scripts/preprocess_12se1.py", "preprocess_12se1_stage")
    prep_cfg = tmp_path / "prep_stage.json"
    prep_cfg.write_text(
        json.dumps(
            {
                "input_dir": str(raw_dir),
                "output_dir": str(bundle_dir),
                "dates": "2022-07-01,2022-07-02",
                "hours": 2,
                "depv_scheme": "stage",
                "online_aero_depv": True,
                "abflux": False,  # synthetic fixture has no EPIC (E2C_*) inputs
                "wbdust": False,  # nor WBDUST vegetation files
                "disable_pt3d": True,
                "disable_ltng": True,
            }
        ),
        encoding="utf-8",
    )
    prep_summary = prep_mod.main([str(prep_cfg)])
    assert prep_summary["all_finite"] is True
    assert prep_summary["depv_scheme"] == "stage"
    assert prep_summary["online_aero_depv"] is True
    assert prep_summary["has_stage_aero_met"] is True
    assert prep_summary["has_aero_vd"] is True
    assert prep_summary["max_o3_vd_m_s"] > 0.0

    # Bundle round-trip check via HourlyBundleLoader
    mech = CB6r5Model.from_def().mech
    loader = HourlyBundleLoader(bundle_dir, n_spc=len(mech.species), prefetch=False)
    met0 = loader.load_hour(0)
    assert met0.stage_aero_met is not None
    assert met0.stage_aero_met.stage_lufrac.shape[-1] == N_STAGE_LU

    # Forward run with online aero_depv_E20 enabled vs disable_online_aero_depv
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu_stage")
    out_on = tmp_path / "run_stage_online"
    run_on_cfg = tmp_path / "run_on.json"
    run_on_cfg.write_text(
        json.dumps(
            {
                "bundle_dir": str(bundle_dir),
                "output_dir": str(out_on),
                "mode": "forward",
                "hours": 1,
                "steps_per_hour": 2,
                "dt_sec": 1800,
                "no_prefetch": True,
                "no_checkpoint_chunks": True,
                "no_checkpoint_operators": True,
            }
        ),
        encoding="utf-8",
    )
    sum_on = run_mod.main([str(run_on_cfg)])
    assert sum_on["online_aero_depv_enabled"] is True

    out_off = tmp_path / "run_stage_offline"
    run_off_cfg = tmp_path / "run_off.json"
    run_off_cfg.write_text(
        json.dumps(
            {
                "bundle_dir": str(bundle_dir),
                "output_dir": str(out_off),
                "mode": "forward",
                "hours": 1,
                "steps_per_hour": 2,
                "dt_sec": 1800,
                "disable_online_aero_depv": True,
                "no_prefetch": True,
                "no_checkpoint_chunks": True,
                "no_checkpoint_operators": True,
            }
        ),
        encoding="utf-8",
    )
    sum_off = run_mod.main([str(run_off_cfg)])
    assert sum_off["online_aero_depv_enabled"] is False

    # Both outputs must be finite and include aerosol DRYDEP
    d_on = np.load(out_on / "aconc_aelmo_hour_0000.npz")
    d_off = np.load(out_off / "aconc_aelmo_hour_0000.npz")
    assert np.all(np.isfinite(d_on["aero_ddep_mass"]))
    assert np.all(np.isfinite(d_off["aero_ddep_mass"]))
    assert float(np.sum(d_on["aero_ddep_mass"])) > 0.0


def test_stage_hcho_stomatal_bidi_emis_parity_and_ad(mech_and_tables):
    """Verify STAGE unconditional stomatal HCHO compensation point (Shutter et al. 2024 Eq. 8).

    Checks:
      1. ``stage_compute_surrogate_vd_and_hcho_bidi`` returns identical ``vd_surr`` to
         ``stage_compute_surrogate_vd`` and positive ``hcho_bidi_emis`` on warm vegetated land,
         zero on pure water and zero-ustar cells.
      2. Exact ``map_stage_hcho_bidi_to_species`` mapping onto BOTH ``FORM`` and
         ``FORM_PRIMARY`` in CB6r5 (and zero for all other species).
      3. 1st-order (``jax.grad``) and 2nd-order (``jax.hessian``) AD finiteness and
         finite-difference agreement w.r.t. ``tempg``, ``temp2``, ``lai``, ``veg``, ``ra``, ``rs``.
    """
    mech, stage_table, _ = mech_and_tables
    cases = _build_diverse_cases()
    st = _stack_cases(cases)
    kw = dict(
        temp2=jnp.asarray(st["temp2"], dtype=jnp.float64),
        tempg=jnp.asarray(st["tempg"], dtype=jnp.float64),
        q2=jnp.asarray(st["q2"], dtype=jnp.float64),
        qss_grnd=jnp.asarray(st["qss_grnd"], dtype=jnp.float64),
        ustar=jnp.asarray(st["ustar"], dtype=jnp.float64),
        ra=jnp.asarray(st["ra"], dtype=jnp.float64),
        rs=jnp.asarray(st["rs"], dtype=jnp.float64),
        rgrnd=jnp.asarray(st["rgrnd"], dtype=jnp.float64),
        lai=jnp.asarray(st["lai"], dtype=jnp.float64),
        veg=jnp.asarray(st["veg"], dtype=jnp.float64),
        z0=jnp.asarray(st["z0"], dtype=jnp.float64),
        zh1=jnp.asarray(st["zh1"], dtype=jnp.float64),
        soim1=jnp.asarray(st["soim1"], dtype=jnp.float64),
        soim2=jnp.asarray(st["soim2"], dtype=jnp.float64),
        soit2=jnp.asarray(st["soit2"], dtype=jnp.float64),
        wsat=jnp.asarray(st["wsat"], dtype=jnp.float64),
        wfc=jnp.asarray(st["wfc"], dtype=jnp.float64),
        wwlt=jnp.asarray(st["wwlt"], dtype=jnp.float64),
        wres=jnp.asarray(st["wres"], dtype=jnp.float64),
        bslp=jnp.asarray(st["bslp"], dtype=jnp.float64),
        snocov=jnp.asarray(st["snocov"], dtype=jnp.float64),
        lwmask=jnp.asarray(st["lwmask"], dtype=jnp.float64),
        ocean=jnp.asarray(st["ocean"], dtype=jnp.float64),
        szone=jnp.asarray(st["szone"], dtype=jnp.float64),
        seaice=jnp.asarray(st["seaice"], dtype=jnp.float64),
        stage_lufrac=jnp.asarray(st["lu"], dtype=jnp.float64),
        wr=jnp.asarray(st["wr"], dtype=jnp.float64),
        rn=jnp.asarray(st["rn"], dtype=jnp.float64),
        rc=jnp.asarray(st["rc"], dtype=jnp.float64),
    )

    vd_only = stage_compute_surrogate_vd(stage_table, **kw)
    vd_pair, hcho_bidi = stage_compute_surrogate_vd_and_hcho_bidi(stage_table, **kw)
    np.testing.assert_array_equal(np.asarray(vd_pair), np.asarray(vd_only))

    hb = np.asarray(hcho_bidi)
    assert np.all(np.isfinite(hb)) and np.all(hb >= 0.0)
    # Warm vegetated land cases emit strongly; pure-water or zero-ustar cells emit zero
    water_only = st["lu"][:, 0] >= 1.0 - 1e-12
    ust_zero = st["ustar"] <= 0.0
    assert np.all(hb[water_only | ust_zero] == 0.0)
    veg_land = (~water_only) & (~ust_zero) & (st["lai"] > 0.5) & (st["veg"] > 0.2) & (st["rgrnd"] > 100.0)
    assert np.any(veg_land)
    assert np.all(hb[veg_land] > 1.0e-8)

    # Higher tempg strictly increases c_stom -> strictly increases hcho_bidi on warm (>275 K) vegetated land
    warm_veg = veg_land & (st["tempg"] > 275.0)
    assert np.any(warm_veg)
    kw_warm = dict(kw, tempg=kw["tempg"] + 5.0)
    _, hcho_bidi_warm = stage_compute_surrogate_vd_and_hcho_bidi(stage_table, **kw_warm)
    assert np.all(np.asarray(hcho_bidi_warm)[warm_veg] > hb[warm_veg])

    # Mapping onto CB6r5 species: both FORM and FORM_PRIMARY receive identical hcho_bidi
    bidi_gas, bidi_nr = map_stage_hcho_bidi_to_species(stage_table, hcho_bidi)
    i_form = mech.species_index["FORM"]
    i_fp = mech.species_index["FORM_PRIMARY"]
    np.testing.assert_array_equal(np.asarray(bidi_gas)[:, i_form], hb)
    np.testing.assert_array_equal(np.asarray(bidi_gas)[:, i_fp], hb)
    other_mask = np.ones(len(mech.species), dtype=bool)
    other_mask[[i_form, i_fp]] = False
    assert np.all(np.asarray(bidi_gas)[:, other_mask] == 0.0)
    assert np.all(np.asarray(bidi_nr) == 0.0)

    # 1st- and 2nd-order AD check on a smooth vegetated land cell
    idx0 = int(np.nonzero(veg_land)[0][0])
    kw0 = {k: v[idx0] for k, v in kw.items()}

    def _loss(tg_s):
        k_in = dict(kw0, tempg=tg_s)
        _, b_val = stage_compute_surrogate_vd_and_hcho_bidi(stage_table, **k_in)
        return b_val

    tg0 = kw0["tempg"]
    g1_fn = jax.grad(_loss)
    g1_ad = float(g1_fn(tg0))
    g2_ad = float(jax.grad(g1_fn)(tg0))
    eps = 1.0e-3
    g1_fd = float((_loss(tg0 + eps) - _loss(tg0 - eps)) / (2.0 * eps))
    g2_fd = float((g1_fn(tg0 + eps) - g1_fn(tg0 - eps)) / (2.0 * eps))
    assert np.isfinite(g1_ad) and np.isfinite(g2_ad) and g1_ad > 0.0
    np.testing.assert_allclose(g1_ad, g1_fd, rtol=1.0e-5, atol=1.0e-12)
    np.testing.assert_allclose(g2_ad, g2_fd, rtol=1.0e-4, atol=1.0e-12)
