"""Verification tests for CMAQ AERO Phase 1 (`aero_data.py`, `getpar.py`, `hetchem.py`).

Tests cover:
1. `AeroTable` / `AeroState` / `HetGasConc` PyTree round-trips, MW/density alignment
   with `AERO_DATA.F` and `AE_cb6r5_ae7_aq.nml`, and exact alignment with `mech.hetero`.
2. Exact `mode_present` masking: inactive `(species, mode)` slots contribute exact
   zero value and exact zero gradient in both `getpar` and `calc_hetchem_rates`.
3. Forward parity against untouched CMAQ v6.0 Fortran (`reference/fortran_hetchem`)
   in both float64-promoted (`eval_hetchem`) and native float32 (`eval_hetchem_f32`)
   builds for:
   - `getpar` (wet, dry, `fixed_sg=True`, `sigma_g` clamping, `Dg <= 100 um` floor,
     near-zero empty mode).
   - All 28 CB6r5 heterogeneous rates across humid daytime haze, nighttime marine,
     dry crystallized, intermediate-RH NTR2 ramp, cold frozen, and clean background.
4. Reverse-mode AD (`jax.grad`) parity against centered finite differences w.r.t.
   aerosol masses, number, surface area, meteorology, and gas concentrations — plus
   zero-NaN edge-case gradient guards at zero mass/number/water/acid/SO2.
5. Physics invariants (moment closure, wet >= dry volume/area, extensive scaling,
   `sigma_g` and `Dg` bounds), `rates.py` end-to-end integration, and 3D `vmap`.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import (
    CONMIN,
    DEFAULT_AE_NML_PATH,
    MAX_SIGMA_G,
    MIN_SIGMA_G,
    PI,
    AeroState,
    AeroTable,
    load_aero_table,
)
from cmaq_jax.box import CB6r5Model
from cmaq_jax.getpar import AeroModalParams, calc_dry_wet_moments, getpar
from cmaq_jax.hetchem import (
    CB6R5_HETERO_NAMES,
    MWAIR,
    MWWAT,
    STDATMPA,
    HetGasConc,
    calc_hetchem_rates,
    hetchem_3d_step,
)
from cmaq_jax._cmaq_data import resolve_cmaq_file
from cmaq_jax.rates import calc_rconst

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_DIR = REPO_ROOT / "reference" / "fortran_hetchem"
EVAL_HET_F64 = FORTRAN_DIR / "build" / "eval_hetchem"
EVAL_HET_F32 = FORTRAN_DIR / "build" / "eval_hetchem_f32"
DEFAULT_GC_NML_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/GC_cb6r5_ae7_aq.nml")


@pytest.fixture(scope="module")
def cb6r5_model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def aero_table() -> AeroTable:
    return load_aero_table()


@pytest.fixture(scope="module")
def fortran_binaries() -> tuple[Path, Path]:
    if not (EVAL_HET_F64.exists() and EVAL_HET_F32.exists()):
        if not FORTRAN_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(
            ["make", "-C", str(FORTRAN_DIR)],
            check=True,
            capture_output=True,
            text=True,
        )
    assert EVAL_HET_F64.exists(), f"Missing {EVAL_HET_F64}"
    assert EVAL_HET_F32.exists(), f"Missing {EVAL_HET_F32}"
    return EVAL_HET_F64, EVAL_HET_F32


def _h2o_ppm_for_rh(temp_k: float, pres_atm: float, rh: float) -> float:
    """Compute H2O [ppmV] yielding the requested fractional RH under CMAQ ESATL."""
    esat = 610.94 * np.exp(17.625 * (temp_k - 273.15) / (temp_k - 273.15 + 243.04))
    h2ovp = rh * esat
    p_pa = pres_atm * STDATMPA
    return float(1.0e6 * h2ovp / (p_pa - h2ovp))


def _h2o_ppm_to_wvapor(h2o_ppm: float) -> float:
    """Convert water vapor mixing ratio [ppmV] to mass mixing ratio [kg H2O / kg dry air]."""
    return float(h2o_ppm * 1.0e-6 * (MWWAT / MWAIR))


def _make_urban_haze_state(table: AeroTable) -> AeroState:
    """Realistic polluted humid urban haze aerosol state exercising all pathways."""
    spc = {
        # Aitken mode (I)
        "ASO4I": 0.45,
        "ANO3I": 0.20,
        "ANH4I": 0.22,
        "ACLI": 0.05,
        "ANAI": 0.03,
        "APOCI": 0.30,
        "APNCOMI": 0.25,
        "AECI": 0.12,
        "AOTHRI": 0.08,
        "AH2OI": 0.85,
        "AH3OPI": 1.2e-4,
        # Accumulation mode (J)
        "ASO4J": 8.5,
        "ANO3J": 4.2,
        "ANH4J": 3.8,
        "ACLJ": 0.65,
        "ANAJ": 0.40,
        "AMGJ": 0.05,
        "AKJ": 0.12,
        "ACAJ": 0.15,
        "APOCJ": 2.4,
        "APNCOMJ": 1.9,
        "AECJ": 0.85,
        "AFEJ": 0.18,
        "AMNJ": 0.025,
        "AOTHRJ": 1.2,
        "AISO3J": 0.60,
        "AOLGAJ": 0.45,
        "AGLYJ": 0.15,
        "AAVB1J": 0.35,
        "AMT1J": 0.25,
        "AH2OJ": 12.0,
        "AORGH2OJ": 1.8,
        "AH3OPJ": 1.5e-3,
        "ASEASTJ": 0.90,
        "AHMSJ": 0.35,
        # Coarse mode (K)
        "ASO4K": 0.60,
        "ANO3K": 1.40,
        "ANH4K": 0.15,
        "ACLK": 1.80,
        "ASOIL": 6.5,
        "ACORS": 3.2,
        "ASEACAT": 1.1,
        "AH2OK": 4.5,
        "AH3OPK": 2.0e-5,
    }
    return AeroState.from_modal_params(
        table,
        spc,
        dg_dry=(22.0e-9, 130.0e-9, 950.0e-9),
        sigma_g=(1.65, 1.85, 2.15),
    )


def _make_active_gas() -> HetGasConc:
    """Typical polluted gas-phase concentrations [ppmV] activating SO2/HMS chemistry."""
    return HetGasConc(
        so2=0.015,
        no2=0.025,
        oh=3.0e-7,
        h2o2=0.002,
        form=0.006,
        pna=2.0e-4,
        o3=0.055,
        mepx=0.001,
        pacd=0.0005,
    )


def _run_fortran_hetchem(
    binary: Path,
    tmp_path: Path,
    cases: list[dict],
    *,
    mode_flag: int = 0,
    minchk: bool = True,
) -> list[dict[str, np.ndarray]]:
    """Invoke untouched CMAQ Fortran GETPAR/HETCHEM driver via binary stream I/O."""
    n_cells = len(cases)
    n_aerospc = cases[0]["state"].mass.shape[0]

    in_file = tmp_path / f"het_in_{binary.name}_{mode_flag}.bin"
    out_file = tmp_path / f"het_out_{binary.name}_{mode_flag}.bin"

    with open(in_file, "wb") as fh:
        fh.write(struct.pack("<4i", n_cells, n_aerospc, mode_flag, 1 if minchk else 0))
        for c in cases:
            st: AeroState = c["state"]
            mass_np = np.ascontiguousarray(st.mass, dtype=np.float64)
            num_np = np.ascontiguousarray(st.num, dtype=np.float64)
            srf_np = np.ascontiguousarray(st.srf, dtype=np.float64)
            lnsg_in = np.ascontiguousarray(
                c.get("lnsg_in", np.log([1.7, 2.0, 2.2])), dtype=np.float64
            )
            temp = float(c.get("temp", 295.0))
            pres_pa = float(c.get("pres", 1.0)) * STDATMPA
            wvapor = _h2o_ppm_to_wvapor(float(c.get("h2o", 1.5e4)))
            airdens = float(c.get("airdens", 1.2))
            j_hno3 = float(c.get("j_hno3", 0.0))
            coszen = 0.5 if c.get("lsunlight", True) else -0.5
            gas: HetGasConc = c.get("gas", HetGasConc.zeros())
            gas9 = np.array(
                [
                    float(gas.so2),
                    float(gas.no2),
                    float(gas.oh),
                    float(gas.h2o2),
                    float(gas.form),
                    float(gas.pna),
                    float(gas.o3),
                    float(gas.mepx),
                    float(gas.pacd),
                ],
                dtype=np.float64,
            )

            fh.write(mass_np.tobytes())
            fh.write(num_np.tobytes())
            fh.write(srf_np.tobytes())
            fh.write(lnsg_in.tobytes())
            fh.write(struct.pack("<6d", temp, pres_pa, wvapor, airdens, j_hno3, coszen))
            fh.write(gas9.tobytes())

    subprocess.run(
        [
            str(binary),
            str(in_file),
            str(out_file),
            str(DEFAULT_GC_NML_PATH),
            str(DEFAULT_AE_NML_PATH),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    results: list[dict[str, np.ndarray]] = []
    with open(out_file, "rb") as fh:
        nc_out, ns_out, nh_out = struct.unpack("<3i", fh.read(12))
        assert nc_out == n_cells
        assert ns_out == n_aerospc
        assert nh_out == len(CB6R5_HETERO_NAMES)
        for _ in range(n_cells):
            rec = {}
            for key in ("dg", "lnsg", "m0", "m2", "m3", "mass", "dens", "de_wet"):
                rec[key] = np.frombuffer(fh.read(3 * 8), dtype=np.float64).copy()
            rec["khetero"] = np.frombuffer(fh.read(nh_out * 8), dtype=np.float64).copy()
            results.append(rec)
    return results


# ---------------------------------------------------------------------------
# 1. Table parsing, PyTree integrity, and mode_present masking
# ---------------------------------------------------------------------------
def test_aero_table_and_pytrees(aero_table: AeroTable, cb6r5_model: CB6r5Model):
    assert aero_table.n_aerospc == 56
    assert CB6R5_HETERO_NAMES == cb6r5_model.mech.hetero
    assert len(CB6R5_HETERO_NAMES) == 28

    # Spot-check exact AERO_DATA.F densities [kg/m^3] and AE_cb6r5_ae7_aq.nml MWs [g/mol]
    assert float(aero_table.mw[aero_table.aso4_idx]) == pytest.approx(96.0)
    assert float(aero_table.density[aero_table.aso4_idx]) == pytest.approx(1800.0)
    assert float(aero_table.mw[aero_table.acl_idx]) == pytest.approx(35.5)
    assert float(aero_table.density[aero_table.acl_idx]) == pytest.approx(2200.0)
    assert float(aero_table.mw[aero_table.ah2o_idx]) == pytest.approx(18.0)
    assert float(aero_table.density[aero_table.ah2o_idx]) == pytest.approx(1000.0)
    assert float(aero_table.mw[aero_table.asoil_idx]) == pytest.approx(100.0)
    assert float(aero_table.density[aero_table.asoil_idx]) == pytest.approx(2600.0)
    assert bool(aero_table.is_tracer[aero_table.ah3op_idx]) is True
    assert bool(aero_table.is_tracer[aero_table.aseast_idx]) is True
    assert bool(aero_table.no_m2wet[aero_table.ah2o_idx]) is True
    assert bool(aero_table.no_m2wet[aero_table.aorgh2o_idx]) is True

    # PyTree round-trip for AeroTable, AeroState, HetGasConc + hashable AeroTable treedef
    state = _make_urban_haze_state(aero_table)
    for obj in (aero_table, state, HetGasConc()):
        leaves, treedef = jax.tree_util.tree_flatten(obj)
        assert isinstance(hash(treedef), int)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert type(rebuilt) is type(obj)

    # Default HetGasConc fields are 0.0 and HetGasConc.from_conc matches CB6r5
    g_def = HetGasConc()
    assert g_def.so2 == 0.0 and g_def.pacd == 0.0
    conc = cb6r5_model.make_conc({"SO2": 0.012, "O3": 0.05, "FORM": 0.004})
    g_ext = HetGasConc.from_conc(conc, cb6r5_model.mech)
    assert float(g_ext.so2) == pytest.approx(0.012)
    assert float(g_ext.o3) == pytest.approx(0.05)
    assert float(g_ext.form) == pytest.approx(0.004)


def test_mode_present_masking_zero_value_and_grad(aero_table: AeroTable):
    """Inactive (species, mode) slots must have exact zero value impact and exact zero grad."""
    base_state = _make_urban_haze_state(aero_table)
    inactive = ~np.asarray(aero_table.mode_present, dtype=bool)
    assert np.any(inactive)

    # Inject huge bogus values into every inactive (species, mode) slot
    corrupted_mass = jnp.where(aero_table.mode_present, base_state.mass, 1.0e5)
    corrupted_state = AeroState(mass=corrupted_mass, num=base_state.num, srf=base_state.srf)

    p_base = getpar(aero_table, base_state)
    p_corr = getpar(aero_table, corrupted_state)
    for leaf_b, leaf_c in zip(
        jax.tree_util.tree_leaves(p_base), jax.tree_util.tree_leaves(p_corr)
    ):
        np.testing.assert_array_equal(np.asarray(leaf_b), np.asarray(leaf_c))

    gas = _make_active_gas()
    h2o = _h2o_ppm_for_rh(295.0, 1.0, 0.75)
    het_base = calc_hetchem_rates(
        aero_table, base_state, 295.0, 1.0, h2o, airdens=1.2, gas_conc=gas, j_hno3=4.0e-5
    )
    het_corr = calc_hetchem_rates(
        aero_table, corrupted_state, 295.0, 1.0, h2o, airdens=1.2, gas_conc=gas, j_hno3=4.0e-5
    )
    np.testing.assert_array_equal(np.asarray(het_base), np.asarray(het_corr))

    # Gradients w.r.t. inactive mass slots must be identically zero
    def loss_getpar(m):
        p = getpar(aero_table, AeroState(mass=m, num=base_state.num, srf=base_state.srf))
        return jnp.sum(p.dg + p.lnsg + p.m2 + p.m3 + p.dens + p.de_wet)

    def loss_het(m):
        h = calc_hetchem_rates(
            aero_table,
            AeroState(mass=m, num=base_state.num, srf=base_state.srf),
            295.0,
            1.0,
            h2o,
            airdens=1.2,
            gas_conc=gas,
            j_hno3=4.0e-5,
        )
        return jnp.sum(h)

    g_getpar = np.asarray(jax.grad(loss_getpar)(corrupted_mass))
    g_het = np.asarray(jax.grad(loss_het)(corrupted_mass))
    assert np.all(np.isfinite(g_getpar))
    assert np.all(np.isfinite(g_het))
    np.testing.assert_array_equal(g_getpar[inactive], 0.0)
    np.testing.assert_array_equal(g_het[inactive], 0.0)


# ---------------------------------------------------------------------------
# 2. Fortran forward parity: GETPAR (wet, dry, fixed_sg, edge clamps)
# ---------------------------------------------------------------------------
def test_getpar_fortran_parity(
    aero_table: AeroTable,
    fortran_binaries: tuple[Path, Path],
    tmp_path: Path,
):
    bin_f64, bin_f32 = fortran_binaries

    # Case 0: Normal urban haze
    st_urban = _make_urban_haze_state(aero_table)
    # Case 1: Narrow mode hitting min_sigma_g=1.05 (very large surface area relative to M0, M3)
    st_narrow = AeroState(mass=st_urban.mass, num=st_urban.num, srf=st_urban.srf * 3.0)
    # Case 2: Broad mode hitting max_sigma_g=2.5001 (very small surface area relative to M0, M3)
    st_broad = AeroState(mass=st_urban.mass, num=st_urban.num, srf=st_urban.srf * 0.1)
    # Case 3: Low number hitting Dg <= 100 um constraint in coarse mode
    st_lownum = AeroState(
        mass=st_urban.mass,
        num=st_urban.num.at[2].set(1.0e-3),
        srf=st_urban.srf,
    )
    # Case 4: Near-zero empty background state
    st_empty = AeroState.zeros(aero_table, floor=CONMIN)

    states = [st_urban, st_narrow, st_broad, st_lownum, st_empty]
    lnsg_fixed = np.log([1.6, 1.9, 2.3])
    cases = [{"state": st, "lnsg_in": lnsg_fixed} for st in states]

    # Wet GETPAR (mode_flag=0), Dry GETPAR (mode_flag=1), Fixed-sg wet GETPAR (mode_flag=2)
    for mode_flag, wet, fixed_sg in [(0, True, False), (1, False, False), (2, True, True)]:
        f64_res = _run_fortran_hetchem(bin_f64, tmp_path, cases, mode_flag=mode_flag)
        f32_res = _run_fortran_hetchem(bin_f32, tmp_path, cases, mode_flag=mode_flag)

        for i, st in enumerate(states):
            p = getpar(
                aero_table,
                st,
                wet=wet,
                fixed_sg=fixed_sg,
                lnsg_fixed=jnp.asarray(lnsg_fixed) if fixed_sg else None,
            )
            for key in ("dg", "lnsg", "m0", "m2", "m3", "mass", "dens", "de_wet"):
                jax_val = np.asarray(getattr(p, key))
                # CMAQ const_mod.f90 defines PI = 3.14159265 (~1.1e-9 vs math.pi),
                # so float64 parity holds to < 1e-7 across all moments and diameters.
                np.testing.assert_allclose(
                    jax_val,
                    f64_res[i][key],
                    rtol=1.0e-7,
                    atol=1.0e-30,
                    err_msg=f"GETPAR f64 mismatch mode_flag={mode_flag}, case={i}, field={key}",
                )
                np.testing.assert_allclose(
                    jax_val,
                    f32_res[i][key],
                    rtol=2.0e-5,
                    atol=1.0e-22,
                    err_msg=f"GETPAR f32 mismatch mode_flag={mode_flag}, case={i}, field={key}",
                )

    # Verify fixed_sg=True matches CMAQ without clamping lnsg_fixed (including 0.0 and < ln(1.05))
    edge_lnsg = np.array([0.0, 0.02, 1.1], dtype=np.float64)
    edge_cases = [{"state": st_urban, "lnsg_in": edge_lnsg}]
    f64_edge = _run_fortran_hetchem(bin_f64, tmp_path, edge_cases, mode_flag=2)
    p_edge = getpar(
        aero_table, st_urban, wet=True, fixed_sg=True, lnsg_fixed=jnp.asarray(edge_lnsg)
    )
    for key in ("dg", "lnsg", "m0", "m2", "m3", "mass", "dens", "de_wet"):
        np.testing.assert_allclose(
            np.asarray(getattr(p_edge, key)),
            f64_edge[0][key],
            rtol=1.0e-7,
            atol=1.0e-30,
            err_msg=f"GETPAR fixed_sg edge mismatch field={key}",
        )
    # Gradient w.r.t. lnsg_fixed (including at exact 0.0) must be finite
    g_lnsg = jax.grad(
        lambda ls: jnp.sum(getpar(aero_table, st_urban, wet=True, fixed_sg=True, lnsg_fixed=ls).dg)
    )(jnp.asarray(edge_lnsg))
    assert np.all(np.isfinite(np.asarray(g_lnsg)))


# ---------------------------------------------------------------------------
# 3. Fortran forward parity: all 28 CB6r5 HETCHEM rates across 6 regimes
# ---------------------------------------------------------------------------
def test_hetchem_fortran_parity_all_regimes(
    aero_table: AeroTable,
    fortran_binaries: tuple[Path, Path],
    tmp_path: Path,
):
    bin_f64, bin_f32 = fortran_binaries
    st_urban = _make_urban_haze_state(aero_table)
    gas_active = _make_active_gas()

    # Regime 1: Polluted humid daytime haze (activates ALL 27 nonzero CB6r5 het rates)
    c_haze_day = {
        "name": "urban_haze_day",
        "state": st_urban,
        "temp": 295.0,
        "pres": 0.98,
        "h2o": _h2o_ppm_for_rh(295.0, 0.98, 0.78),
        "airdens": 1.16,
        "j_hno3": 3.5e-5,
        "lsunlight": True,
        "gas": gas_active,
    }
    # Regime 2: Polluted marine nighttime (high Cl & sea salt -> ClNO2 yield, night Fe(III)=0.9)
    st_marine = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.2, "ANO3I": 0.1, "ANH4I": 0.1, "ACLI": 0.3, "AH2OI": 1.0,
            "ASO4J": 4.0, "ANO3J": 1.5, "ANH4J": 1.8, "ACLJ": 3.5, "ANAJ": 2.4,
            "AFEJ": 0.05, "AMNJ": 0.01, "APOCJ": 1.0, "APNCOMJ": 3.5,  # high OM/OC -> upper PNCOM_LOSS
            "AH2OJ": 18.0, "AORGH2OJ": 0.5, "AH3OPJ": 8.0e-4, "ASEASTJ": 6.0, "AHMSJ": 0.1,
            "ASO4K": 1.0, "ANO3K": 0.8, "ACLK": 6.0, "ASEACAT": 4.0, "AH2OK": 15.0,
        },
        dg_dry=(25.0e-9, 150.0e-9, 1.2e-6),
        sigma_g=(1.7, 1.9, 2.1),
    )
    c_marine_night = {
        "name": "marine_night",
        "state": st_marine,
        "temp": 286.0,
        "pres": 1.01,
        "h2o": _h2o_ppm_for_rh(286.0, 1.01, 0.84),
        "airdens": 1.23,
        "j_hno3": 2.0e-5,
        "lsunlight": False,
        "gas": gas_active,
    }
    # Regime 3: Dry crystallized continental (RH=0.18 -> CRYSTALIZED=True, NTR2=0, SO2=0)
    c_dry_cryst = {
        "name": "dry_crystallized",
        "state": st_urban,
        "temp": 300.0,
        "pres": 0.95,
        "h2o": _h2o_ppm_for_rh(300.0, 0.95, 0.18),
        "airdens": 1.10,
        "j_hno3": 5.0e-5,
        "lsunlight": True,
        "gas": gas_active,
    }
    # Regime 4: Intermediate RH (RH=0.30 -> NTR2 linear RH ramp & Martin CRH polynomial)
    c_mid_rh = {
        "name": "mid_rh_ramp",
        "state": st_urban,
        "temp": 288.0,
        "pres": 0.92,
        "h2o": _h2o_ppm_for_rh(288.0, 0.92, 0.30),
        "airdens": 1.12,
        "j_hno3": 1.5e-5,
        "lsunlight": True,
        "gas": gas_active,
    }
    # Regime 5: Cold frozen upper troposphere (T=235 K, RH=0.88 -> FREEZES=True)
    c_frozen = {
        "name": "cold_frozen",
        "state": st_urban,
        "temp": 235.0,
        "pres": 0.35,
        "h2o": _h2o_ppm_for_rh(235.0, 0.35, 0.88),
        "airdens": 0.52,
        "j_hno3": 6.0e-5,
        "lsunlight": True,
        "gas": gas_active,
    }
    # Regime 6: Alkaline/dusty humid haze (pH ~ 6.2 -> pH > 4.2 TMI k6, pH > 5.8 klow_no2,
    #           5.3 < pH < 8.7 khigh_no2 ramp, Fe hydroxide precipitation clamp)
    st_alk6 = AeroState(
        mass=st_urban.mass.at[aero_table.ah3op_idx, 1].set(1.6e-7),
        num=st_urban.num,
        srf=st_urban.srf,
    )
    c_alk6 = {
        "name": "alkaline_dust_pH6",
        "state": st_alk6,
        "temp": 295.0,
        "pres": 0.98,
        "h2o": _h2o_ppm_for_rh(295.0, 0.98, 0.78),
        "airdens": 1.16,
        "j_hno3": 3.5e-5,
        "lsunlight": True,
        "gas": gas_active,
    }
    # Regime 7: High-pH alkaline humid dust (pH ~ 9.0 -> pH > 8.7 khigh_no2 clamp,
    #           both Fe and Mn hydroxide precipitation clamps active)
    st_alk9 = AeroState(
        mass=st_urban.mass.at[aero_table.ah3op_idx, 1].set(2.5e-10)
        .at[aero_table.amn_idx, 1].set(0.5),
        num=st_urban.num,
        srf=st_urban.srf,
    )
    c_alk9 = {
        "name": "alkaline_dust_pH9",
        "state": st_alk9,
        "temp": 295.0,
        "pres": 0.98,
        "h2o": _h2o_ppm_for_rh(295.0, 0.98, 0.78),
        "airdens": 1.16,
        "j_hno3": 3.5e-5,
        "lsunlight": False,
        "gas": gas_active,
    }
    # Regime 8: Clean background near-zero aerosol
    c_clean = {
        "name": "clean_background",
        "state": AeroState.zeros(aero_table, floor=CONMIN),
        "temp": 290.0,
        "pres": 1.0,
        "h2o": _h2o_ppm_for_rh(290.0, 1.0, 0.60),
        "airdens": 1.20,
        "j_hno3": 1.0e-5,
        "lsunlight": True,
        "gas": HetGasConc.zeros(),
    }

    cases = [c_haze_day, c_marine_night, c_dry_cryst, c_mid_rh, c_frozen, c_alk6, c_alk9, c_clean]
    f64_res = _run_fortran_hetchem(bin_f64, tmp_path, cases, mode_flag=0)
    f32_res = _run_fortran_hetchem(bin_f32, tmp_path, cases, mode_flag=0)

    for idx, c in enumerate(cases):
        het_jax = np.asarray(
            calc_hetchem_rates(
                aero_table,
                c["state"],
                c["temp"],
                c["pres"],
                c["h2o"],
                airdens=c["airdens"],
                gas_conc=c["gas"],
                j_hno3=c["j_hno3"],
                lsunlight=c["lsunlight"],
            )
        )
        assert het_jax.shape == (28,)
        assert np.all(np.isfinite(het_jax))

        # Verify all 27 active CB6r5 rates are strictly positive in urban daytime haze
        if c["name"] == "urban_haze_day":
            assert np.all(het_jax[:27] > 0.0), (
                f"Expected all 27 active rates > 0 in haze_day; zeros at "
                f"{[CB6R5_HETERO_NAMES[i] for i in range(27) if het_jax[i] <= 0]}"
            )
            assert het_jax[27] == 0.0  # HETERO_HMSL2 disabled in CMAQ v6.0

        # Float64-promoted parity (PI=3.14159265 in CMAQ const_mod.f90 gives ~1e-9 baseline diff)
        np.testing.assert_allclose(
            het_jax,
            f64_res[idx]["khetero"],
            rtol=1.0e-6,
            atol=1.0e-25,
            err_msg=f"HETCHEM f64 mismatch in regime {c['name']}",
        )
        # Native float32 CMAQ parity (includes untouched cloud/acm_ae7/hlconst.F)
        np.testing.assert_allclose(
            het_jax,
            f32_res[idx]["khetero"],
            rtol=2.0e-4,
            atol=1.0e-20,
            err_msg=f"HETCHEM f32 mismatch in regime {c['name']}",
        )


def test_extra_het_rates_no3_and_ho2(aero_table: AeroTable):
    """Verify optional non-CB6r5 CMAQ rate labels (`HETERO_NO3`, `HETERO_HO2`) are supported."""
    st = _make_urban_haze_state(aero_table)
    h2o = _h2o_ppm_for_rh(295.0, 1.0, 0.70)
    rates = calc_hetchem_rates(
        aero_table,
        st,
        295.0,
        1.0,
        h2o,
        het_names=("HETERO_NO3", "HETERO_HO2", "HETERO_N2O5I", "HETERO_N2O5J", "HETERO_N2O5IJ"),
    )
    assert rates.shape == (5,)
    assert np.all(np.asarray(rates) > 0.0)
    # N2O5I + N2O5J == N2O5IJ exactly
    np.testing.assert_allclose(float(rates[2] + rates[3]), float(rates[4]), rtol=1.0e-14)


# ---------------------------------------------------------------------------
# 4. Reverse-mode AD (`jax.grad`) parity against finite differences + zero-NaN guards
# ---------------------------------------------------------------------------
def _fd_grad_scalar(fn, x: float, rel_eps: float = 1.0e-5) -> float:
    h = max(abs(x) * rel_eps, 1.0e-9)
    return float((fn(x + h) - fn(x - h)) / (2.0 * h))


def test_getpar_grad_parity(aero_table: AeroTable):
    st = _make_urban_haze_state(aero_table)

    def loss(mass, num, srf):
        p = getpar(aero_table, AeroState(mass=mass, num=num, srf=srf), wet=True)
        return (
            1.0e7 * jnp.sum(p.dg)
            + jnp.sum(p.sigma_g)
            + 1.0e3 * jnp.sum(p.srf)
            + 1.0e10 * jnp.sum(p.vol)
            + 1.0e-3 * jnp.sum(p.dens)
        )

    g_mass, g_num, g_srf = jax.grad(loss, argnums=(0, 1, 2))(st.mass, st.num, st.srf)
    assert np.all(np.isfinite(g_mass))
    assert np.all(np.isfinite(g_num))
    assert np.all(np.isfinite(g_srf))

    # Check representative species masses across all 3 modes
    for spc_idx, mode in [
        (aero_table.aso4_idx, 0),
        (aero_table.aso4_idx, 1),
        (aero_table.ah2o_idx, 1),
        (aero_table.asoil_idx, 2),
        (aero_table.ah2o_idx, 2),
    ]:
        x0 = float(st.mass[spc_idx, mode])
        fd = _fd_grad_scalar(
            lambda v: float(loss(st.mass.at[spc_idx, mode].set(v), st.num, st.srf)),
            x0,
        )
        np.testing.assert_allclose(float(g_mass[spc_idx, mode]), fd, rtol=1.0e-5, atol=1.0e-9)

    for m in range(3):
        fd_n = _fd_grad_scalar(
            lambda v: float(loss(st.mass, st.num.at[m].set(v), st.srf)), float(st.num[m])
        )
        fd_s = _fd_grad_scalar(
            lambda v: float(loss(st.mass, st.num, st.srf.at[m].set(v))), float(st.srf[m])
        )
        np.testing.assert_allclose(float(g_num[m]), fd_n, rtol=1.0e-5, atol=1.0e-9)
        np.testing.assert_allclose(float(g_srf[m]), fd_s, rtol=1.0e-5, atol=1.0e-9)


def test_hetchem_grad_parity(aero_table: AeroTable):
    st = _make_urban_haze_state(aero_table)
    gas = _make_active_gas()
    temp0 = 295.0
    pres0 = 0.98
    h2o0 = _h2o_ppm_for_rh(temp0, pres0, 0.78)
    airdens0 = 1.16
    jhno30 = 3.5e-5

    # Normalize each active rate by its baseline magnitude so all 27 pathways contribute O(1)
    base_het = np.asarray(
        calc_hetchem_rates(
            aero_table, st, temp0, pres0, h2o0, airdens=airdens0, gas_conc=gas, j_hno3=jhno30
        )
    )
    weights = jnp.asarray(np.where(base_het > 0.0, 1.0 / np.maximum(base_het, 1.0e-30), 0.0))

    base_het_jnp = jnp.asarray(base_het)

    def loss(mass, num, srf, temp, pres, h2o, airdens, jhno3, gas_in):
        het = calc_hetchem_rates(
            aero_table,
            AeroState(mass=mass, num=num, srf=srf),
            temp,
            pres,
            h2o,
            airdens=airdens,
            gas_conc=gas_in,
            j_hno3=jhno3,
            lsunlight=True,
        )
        # Subtracting constant baseline preserves exact analytical gradients while
        # avoiding O(27) constant-offset cancellation in centered finite differences.
        return jnp.sum(weights * (het - base_het_jnp))

    grads = jax.grad(loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8))(
        st.mass, st.num, st.srf, temp0, pres0, h2o0, airdens0, jhno30, gas
    )
    g_mass, g_num, g_srf, g_t, g_p, g_w, g_d, g_j, g_gas = grads

    for arr in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(arr)))

    # Check meteorology & photolysis AD vs centered FD
    for ad_val, fn, x0, label in [
        (float(g_t), lambda v: float(loss(st.mass, st.num, st.srf, v, pres0, h2o0, airdens0, jhno30, gas)), temp0, "temp"),
        (float(g_p), lambda v: float(loss(st.mass, st.num, st.srf, temp0, v, h2o0, airdens0, jhno30, gas)), pres0, "pres"),
        (float(g_w), lambda v: float(loss(st.mass, st.num, st.srf, temp0, pres0, v, airdens0, jhno30, gas)), h2o0, "h2o"),
        (float(g_d), lambda v: float(loss(st.mass, st.num, st.srf, temp0, pres0, h2o0, v, jhno30, gas)), airdens0, "airdens"),
        (float(g_j), lambda v: float(loss(st.mass, st.num, st.srf, temp0, pres0, h2o0, airdens0, v, gas)), jhno30, "j_hno3"),
    ]:
        fd = _fd_grad_scalar(fn, x0)
        np.testing.assert_allclose(ad_val, fd, rtol=1.0e-5, atol=1.0e-8, err_msg=f"AD mismatch for {label}")

    # Check aerosol species masses exercising N2O5, ClNO2, IEPOX, POA, ANO3, SO2/TMI/HMS
    for spc_idx, mode, label in [
        (aero_table.aso4_idx, 1, "ASO4J"),
        (aero_table.ano3_idx, 1, "ANO3J"),
        (aero_table.anh4_idx, 1, "ANH4J"),
        (aero_table.acl_idx, 1, "ACLJ"),
        (aero_table.acl_idx, 2, "ACLK"),
        (aero_table.ah2o_idx, 1, "AH2OJ"),
        (aero_table.ah3op_idx, 1, "AH3OPJ"),
        (aero_table.apoc_idx, 1, "APOCJ"),
        (aero_table.apncom_idx, 1, "APNCOMJ"),
        (aero_table.afe_idx, 1, "AFEJ"),
        (aero_table.amn_idx, 1, "AMNJ"),
        (aero_table.aseast_idx, 1, "ASEASTJ"),
        (aero_table.ahms_idx, 1, "AHMSJ"),
    ]:
        x0 = float(st.mass[spc_idx, mode])
        fd = _fd_grad_scalar(
            lambda v: float(
                loss(st.mass.at[spc_idx, mode].set(v), st.num, st.srf, temp0, pres0, h2o0, airdens0, jhno30, gas)
            ),
            x0,
        )
        np.testing.assert_allclose(
            float(g_mass[spc_idx, mode]), fd, rtol=1.0e-5, atol=1.0e-8, err_msg=f"AD mismatch for {label}"
        )

    # Check modal num & srf
    for m in range(3):
        fd_n = _fd_grad_scalar(
            lambda v: float(loss(st.mass, st.num.at[m].set(v), st.srf, temp0, pres0, h2o0, airdens0, jhno30, gas)),
            float(st.num[m]),
        )
        fd_s = _fd_grad_scalar(
            lambda v: float(loss(st.mass, st.num, st.srf.at[m].set(v), temp0, pres0, h2o0, airdens0, jhno30, gas)),
            float(st.srf[m]),
        )
        np.testing.assert_allclose(float(g_num[m]), fd_n, rtol=1.0e-5, atol=1.0e-8)
        np.testing.assert_allclose(float(g_srf[m]), fd_s, rtol=1.0e-5, atol=1.0e-8)

    # Check gas concentration AD (both reverse-vs-forward AD and centered FD;
    # in SO2-limited aqueous chemistry, oxidant elasticity is O(1e-8), so rel_eps=1e-3
    # avoids float64 subtractive roundoff in centered FD while keeping O(h^2) < 1e-6).
    for field in ("so2", "no2", "h2o2", "o3", "form", "pna", "mepx", "pacd"):
        x0 = float(getattr(gas, field))
        fn_g = lambda v: loss(
            st.mass, st.num, st.srf, temp0, pres0, h2o0, airdens0, jhno30, HetGasConc(**{**gas.__dict__, field: v})
        )
        ad_rev = float(getattr(g_gas, field))
        ad_fwd = float(jax.jacfwd(fn_g)(x0))
        fd = _fd_grad_scalar(lambda v: float(fn_g(v)), x0, rel_eps=1.0e-3)
        np.testing.assert_allclose(ad_rev, ad_fwd, rtol=1.0e-7, atol=1.0e-11, err_msg=f"rev/fwd mismatch for gas.{field}")
        np.testing.assert_allclose(ad_rev, fd, rtol=1.0e-5, atol=1.0e-8, err_msg=f"AD mismatch for gas.{field}")


def test_zero_nan_gradient_guards(aero_table: AeroTable):
    """jax.grad must stay finite (zero NaN/Inf) at exact zeros and near-zero modes."""
    zero_state = AeroState(
        mass=jnp.zeros((aero_table.n_aerospc, 3), dtype=jnp.float64),
        num=jnp.zeros((3,), dtype=jnp.float64),
        srf=jnp.zeros((3,), dtype=jnp.float64),
    )
    urban = _make_urban_haze_state(aero_table)
    # Single empty mode (mode 0 empty, modes 1 & 2 populated)
    partial_empty = AeroState(
        mass=urban.mass.at[:, 0].set(0.0),
        num=urban.num.at[0].set(0.0),
        srf=urban.srf.at[0].set(0.0),
    )
    # Zero acid / zero water / zero nitrate / zero chloride / zero POC
    zero_key = AeroState(
        mass=urban.mass.at[aero_table.ah3op_idx, :].set(0.0)
        .at[aero_table.ah2o_idx, :].set(0.0)
        .at[aero_table.ano3_idx, :].set(0.0)
        .at[aero_table.acl_idx, :].set(0.0)
        .at[aero_table.apoc_idx, :].set(0.0),
        num=urban.num,
        srf=urban.srf,
    )

    # Tiny positive aerosol mass residuals (1e-100 and 1e-160) to verify no 1/x^2 or 1/x^3
    # reverse-mode AD overflow in _calc_isop_gammas, n2o5_gamma_fine, or HETERO_ANO3.
    tiny_100 = AeroState.zeros(aero_table, floor=1.0e-100)
    tiny_160 = AeroState.zeros(aero_table, floor=1.0e-160)
    # Tiny positive gas residuals (1e-160 ppmV) under active humid aerosol (both minchk=True/False)
    tiny_gas = HetGasConc(
        so2=1.0e-160,
        no2=1.0e-160,
        oh=1.0e-160,
        h2o2=1.0e-160,
        form=1.0e-160,
        pna=1.0e-160,
        o3=1.0e-160,
        mepx=1.0e-160,
        pacd=1.0e-160,
    )
    h2o_humid = _h2o_ppm_for_rh(295.0, 0.98, 0.78)

    test_configs = [
        (zero_state, HetGasConc.zeros(), 1.0e4),
        (partial_empty, HetGasConc.zeros(), 1.0e4),
        (zero_key, HetGasConc.zeros(), 1.0e4),
        (tiny_100, HetGasConc.zeros(), h2o_humid),
        (tiny_160, tiny_gas, h2o_humid),
        (urban, tiny_gas, h2o_humid),
    ]

    for st, g_in, w_in in test_configs:
        for minchk in (True, False):
            def loss_all(state_in, t, p, w, g):
                params = getpar(aero_table, state_in, wet=True, minchk=minchk)
                het = calc_hetchem_rates(
                    aero_table,
                    state_in,
                    t,
                    p,
                    w,
                    gas_conc=g,
                    j_hno3=2.0e-5,
                    lsunlight=True,
                    minchk=minchk,
                )
                return (
                    jnp.sum(params.dg + params.lnsg + params.srf + params.vol + params.dens)
                    + jnp.sum(het)
                )

            grads = jax.grad(loss_all, argnums=(0, 1, 2, 3, 4))(
                st, 295.0, 0.98, w_in, g_in
            )
            for leaf in jax.tree_util.tree_leaves(grads):
                arr = np.asarray(leaf)
                assert np.all(np.isfinite(arr)), f"Non-finite gradient detected (minchk={minchk})"


# ---------------------------------------------------------------------------
# 5. Physics invariants, rates.py integration, and 3D vmap
# ---------------------------------------------------------------------------
def test_physics_invariants(aero_table: AeroTable):
    st = _make_urban_haze_state(aero_table)
    p_wet = getpar(aero_table, st, wet=True)
    p_dry = getpar(aero_table, st, wet=False)

    # Positivity & CMAQ bounds
    assert np.all(np.asarray(p_wet.dg) > 0.0)
    assert np.all(np.asarray(p_wet.dg) <= 1.0e-4 + 1.0e-12)
    assert np.all(np.asarray(p_wet.sigma_g) >= MIN_SIGMA_G - 1.0e-12)
    assert np.all(np.asarray(p_wet.sigma_g) <= MAX_SIGMA_G + 1.0e-12)
    assert np.all(np.asarray(p_wet.dens) >= 1000.0)

    # Wet volume and wet surface area >= dry when water >= 0
    assert np.all(np.asarray(p_wet.vol) >= np.asarray(p_dry.vol))
    assert np.all(np.asarray(p_wet.srf) >= np.asarray(p_dry.srf))

    # Exact lognormal moment closure: M_k = M_0 * D_g^k * exp(0.5 * k^2 * lnsg^2)
    l2sg = p_wet.lnsg**2
    m2_closed = p_wet.m0 * (p_wet.dg**2) * jnp.exp(2.0 * l2sg)
    m3_closed = p_wet.m0 * (p_wet.dg**3) * jnp.exp(4.5 * l2sg)
    np.testing.assert_allclose(np.asarray(p_wet.m2), np.asarray(m2_closed), rtol=1.0e-13)
    np.testing.assert_allclose(np.asarray(p_wet.m3), np.asarray(m3_closed), rtol=1.0e-13)
    np.testing.assert_allclose(np.asarray(p_wet.srf), PI * np.asarray(p_wet.m2), rtol=1.0e-14)
    np.testing.assert_allclose(np.asarray(p_wet.vol), (PI / 6.0) * np.asarray(p_wet.m3), rtol=1.0e-14)

    # Extensive scaling invariance: scaling (mass, num, srf) by alpha preserves Dg, sigma_g, dens
    # and scales first-order surface uptake rates linearly by alpha!
    alpha = 2.5
    st_scaled = AeroState(mass=st.mass * alpha, num=st.num * alpha, srf=st.srf * alpha)
    p_scaled = getpar(aero_table, st_scaled, wet=True, minchk=False)
    p_unscaled = getpar(aero_table, st, wet=True, minchk=False)
    np.testing.assert_allclose(np.asarray(p_scaled.dg), np.asarray(p_unscaled.dg), rtol=1.0e-12)
    np.testing.assert_allclose(np.asarray(p_scaled.sigma_g), np.asarray(p_unscaled.sigma_g), rtol=1.0e-12)
    np.testing.assert_allclose(np.asarray(p_scaled.dens), np.asarray(p_unscaled.dens), rtol=1.0e-12)
    np.testing.assert_allclose(np.asarray(p_scaled.srf), alpha * np.asarray(p_unscaled.srf), rtol=1.0e-12)
    np.testing.assert_allclose(np.asarray(p_scaled.vol), alpha * np.asarray(p_unscaled.vol), rtol=1.0e-12)

    h2o = _h2o_ppm_for_rh(295.0, 1.0, 0.75)
    het_1 = calc_hetchem_rates(aero_table, st, 295.0, 1.0, h2o, minchk=False)
    het_a = calc_hetchem_rates(aero_table, st_scaled, 295.0, 1.0, h2o, minchk=False)
    for name in (
        "HETERO_CLN3_WAI",
        "HETERO_CLN3_WAJ",
        "HETERO_N2O5IJ",
        "HETERO_N2O5K",
        "HETERO_NO2",
        "HETERO_GLY",
        "HETERO_MGLY",
        "HETERO_IEPOX",
    ):
        idx = CB6R5_HETERO_NAMES.index(name)
        np.testing.assert_allclose(
            float(het_a[idx]), alpha * float(het_1[idx]), rtol=1.0e-11, err_msg=name
        )


def test_rates_integration_and_3d_vmap(aero_table: AeroTable, cb6r5_model: CB6r5Model):
    """Verify seamless integration with `rates.calc_rconst` and 3D `hetchem_3d_step`."""
    st = _make_urban_haze_state(aero_table)
    gas = _make_active_gas()
    temp = 295.0
    pres = 0.98
    h2o = _h2o_ppm_for_rh(temp, pres, 0.75)
    rj = jnp.full((cb6r5_model.rtab.n_photab,), 1.0e-4, dtype=jnp.float64)
    lhno3 = cb6r5_model.mech.photab_index["HNO3_IUPAC10"]

    het = calc_hetchem_rates(
        aero_table,
        st,
        temp,
        pres,
        h2o,
        het_names=cb6r5_model.mech.hetero,
        gas_conc=gas,
        j_hno3=rj[lhno3],
        lsunlight=True,
    )
    rki = calc_rconst(cb6r5_model.rtab, temp, pres, h2o, rj, het=het)
    assert rki.shape == (cb6r5_model.rtab.n_reactions,)
    assert np.all(np.isfinite(np.asarray(rki)))

    # Every heterogeneous reaction in CB6r5 receives exact het_scale * het[het_tab]
    idx_het = np.asarray(cb6r5_model.rtab.idx_het)
    het_tab = np.asarray(cb6r5_model.rtab.het_tab)
    het_scale = np.asarray(cb6r5_model.rtab.het_scale)
    np.testing.assert_allclose(
        np.asarray(rki)[idx_het], het_scale * np.asarray(het)[het_tab], rtol=1.0e-15
    )

    # Differentiate through calc_hetchem_rates -> calc_rconst cleanly
    def rki_loss(mass):
        h = calc_hetchem_rates(
            aero_table,
            AeroState(mass=mass, num=st.num, srf=st.srf),
            temp,
            pres,
            h2o,
            het_names=cb6r5_model.mech.hetero,
            gas_conc=gas,
            j_hno3=rj[lhno3],
        )
        return jnp.sum(calc_rconst(cb6r5_model.rtab, temp, pres, h2o, rj, het=h))

    g_rki = np.asarray(jax.grad(rki_loss)(st.mass))
    assert np.all(np.isfinite(g_rki))
    assert np.any(np.abs(g_rki) > 0.0)

    # 3D vmap parity against cell-by-cell evaluation
    nz, ny, nx = 2, 3, 2
    scales = jnp.linspace(0.5, 2.0, nz * ny * nx).reshape(nz, ny, nx)
    st_3d = AeroState(
        mass=st.mass[None, None, None, :, :] * scales[:, :, :, None, None],
        num=st.num[None, None, None, :] * scales[:, :, :, None],
        srf=st.srf[None, None, None, :] * scales[:, :, :, None],
    )
    temp_3d = jnp.full((nz, ny, nx), temp) + jnp.arange(nz)[:, None, None] * (-5.0)
    pres_3d = jnp.full((nz, ny, nx), pres)
    h2o_3d = jnp.full((nz, ny, nx), h2o)
    gas_3d = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(jnp.asarray(x), (nz, ny, nx)), gas)
    jhno3_3d = jnp.full((nz, ny, nx), 3.0e-5)
    sun_3d = jnp.ones((nz, ny, nx), dtype=jnp.bool_)

    het_3d = jax.jit(hetchem_3d_step, static_argnames=("het_names",))(
        aero_table,
        st_3d,
        temp_3d,
        pres_3d,
        h2o_3d,
        gas_conc=gas_3d,
        j_hno3=jhno3_3d,
        lsunlight=sun_3d,
    )
    assert het_3d.shape == (nz, ny, nx, 28)

    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                st_c = AeroState(mass=st_3d.mass[k, j, i], num=st_3d.num[k, j, i], srf=st_3d.srf[k, j, i])
                h_c = calc_hetchem_rates(
                    aero_table,
                    st_c,
                    temp_3d[k, j, i],
                    pres_3d[k, j, i],
                    h2o_3d[k, j, i],
                    gas_conc=gas,
                    j_hno3=jhno3_3d[k, j, i],
                    lsunlight=sun_3d[k, j, i],
                )
                np.testing.assert_allclose(np.asarray(het_3d[k, j, i]), np.asarray(h_c), rtol=1.0e-12)
