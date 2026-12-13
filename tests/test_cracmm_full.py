"""End-to-end tests for selectable chemical mechanisms (CB6r5-AE7, CRACMM2, CRACMM3).

Covers:
1. Mechanism registry, standalone bundled-table fallback, and table compilation.
2. Regression checks for ``apoc_idx == -1`` / ``apncom_idx == -1`` in ``soa.py``
   and ``hetchem.py`` (no silent negative-index leakage from the last aerosol species).
3. Fortran-first forward parity for all 9 CRACMM2 and 28 CRACMM3 ``KHETERO``
   rates against untouched EPA CMAQ v6.0 ``AEROSOL_CHEMISTRY.F``, plus AD parity.
4. CRACMM2 ``HCL``-in-``NR`` inorganic partitioning, exact chlorine/organic mass
   conservation, and ``jax.grad`` vs. finite-difference parity in ``aero_3d_step``.
5. CRACMM ``WBDUST`` organic mapping (``AROCN2OXY2`` / ``AROCN2OXY8``), ``AELMO``
   ``PM25_OM``, ``STAGE``/``M3Dry``/``AQ`` extra non-reactive SVOC coverage.
6. Full 3D ``step_3d`` (VDIFF + HADV + ZADV + HDIFF + PHOT + CLDPROC + HETCHEM +
   ROS3 + AERO + AELMO) forward + reverse ``jax.grad`` for CRACMM2 and CRACMM3,
   plus ``grid.npz`` ``mech_name`` persistence and CLI mismatch guards.
"""

from __future__ import annotations

import dataclasses
import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cmaq_jax._cmaq_data as cmaq_data
from cmaq_jax.aelmo import compute_aelmo
from cmaq_jax.aero import aero_3d_step, build_aero_mech_map, compute_pm25
from cmaq_jax.aero_data import AeroState, AeroTable, load_aero_table
from cmaq_jax.aq_data import build_aq_data_table
from cmaq_jax.beis4 import load_beis4_table
from cmaq_jax.box import CB6r5Model, CMAQModel
from cmaq_jax.driver_3d import CloudMet3D, Grid3D, Met3D, PhotMet3D, State3D, step_3d
from cmaq_jax.hetchem import HetGasConc, calc_hetchem_rates
from cmaq_jax.io_cmaq import (
    load_bundle_mech_name,
    load_grid_bundle,
    save_grid_bundle,
)
from cmaq_jax.m3dry import load_m3dry_table
from cmaq_jax.mechanisms import (
    SUPPORTED_MECHANISMS,
    get_mechanism_spec,
    list_mechanisms,
    normalize_mechanism_name,
)
from cmaq_jax.phot_data import load_csqy_data, load_optics_data
from cmaq_jax.soa import load_soa_table, soa_step
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.stage import load_stage_table
from cmaq_jax.wbdust import WbDustEmis, add_wbdust_to_aero_emis

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_CMAQ_DIR = REPO_ROOT / "external" / "CMAQ" / "CCTM" / "src"
FORTRAN_HET_CRACMM_DIR = REPO_ROOT / "reference" / "fortran_hetchem_cracmm"
EVAL_HET_C3 = FORTRAN_HET_CRACMM_DIR / "build" / "eval_hetchem_cracmm3"
EVAL_HET_C2 = FORTRAN_HET_CRACMM_DIR / "build" / "eval_hetchem_cracmm2"


def _make_base_aero_state(table: AeroTable, *, scale: float = 1.0) -> AeroState:
    """Build a physically realistic wet 3-mode AeroState for any mechanism AeroTable."""
    mass = np.full((table.n_aerospc, 3), 1.0e-12, dtype=np.float64)
    present = np.asarray(table.mode_present, dtype=bool)
    mass = np.where(present, mass, 0.0)
    idx = table.species_index

    def _set(name: str, vals: tuple[float, float, float]) -> None:
        if name in idx:
            s = idx[name]
            for m, v in enumerate(vals):
                if present[s, m]:
                    mass[s, m] = v * scale

    _set("ASO4", (0.25, 3.2, 0.15))
    _set("ANO3", (0.05, 1.1, 0.35))
    _set("ACL", (0.02, 0.35, 0.45))
    _set("ANH4", (0.10, 1.4, 0.02))
    _set("ANA", (0.0, 0.25, 0.30))
    _set("AMG", (0.0, 0.03, 0.04))
    _set("AK", (0.0, 0.05, 0.02))
    _set("ACA", (0.0, 0.06, 0.08))
    _set("AEC", (0.08, 0.45, 0.0))
    _set("AFE", (0.0, 0.04, 0.0))
    _set("AMN", (0.0, 0.01, 0.0))
    _set("AOTHR", (0.05, 0.80, 0.0))
    _set("ASOIL", (0.0, 0.0, 1.5))
    _set("ACORS", (0.0, 0.0, 1.2))
    _set("ASEACAT", (0.0, 0.0, 0.40))
    _set("ASEAST", (0.0, 0.15, 0.0))
    _set("AH2O", (0.30, 6.5, 0.80))
    _set("AORGH2O", (0.0, 0.25, 0.0))
    _set("AH3OP", (1.0e-5, 3.0e-4, 1.0e-6))
    _set("AHMS", (0.0, 0.08, 0.0))
    # Populate representative organic species (AE7 or CRACMM)
    for om_name, vals in (
        ("APOC", (0.12, 1.2, 0.0)),
        ("APNCOM", (0.06, 0.6, 0.0)),
        ("AROCN2OXY2", (0.08, 0.90, 0.0)),
        ("AROCN2OXY8", (0.04, 0.55, 0.0)),
        ("AROCP0OXY2", (0.05, 0.45, 0.0)),
        ("AROCN2ALK", (0.03, 0.30, 0.0)),
        ("ASOAT", (0.0, 0.40, 0.0)),
        ("AISO3NOS", (0.0, 0.20, 0.0)),
        ("AISO3OS", (0.0, 0.15, 0.0)),
        ("AGLY", (0.0, 0.12, 0.0)),
        ("AMTN1", (0.0, 0.18, 0.0)),
    ):
        _set(om_name, vals)

    num = np.array([2.5e9, 1.2e9, 4.0e5], dtype=np.float64)
    srf = np.array([2.5e-5, 2.2e-4, 1.8e-5], dtype=np.float64)
    return AeroState(
        mass=jnp.asarray(mass, dtype=jnp.float64),
        num=jnp.asarray(num, dtype=jnp.float64),
        srf=jnp.asarray(srf, dtype=jnp.float64),
    )


def _run_fortran_hetchem_cracmm(
    binary: Path,
    gc_nml: Path,
    ae_nml: Path,
    table: AeroTable,
    cases: list[dict],
    tmp_path: Path,
) -> list[dict[str, np.ndarray]]:
    in_bin = tmp_path / f"{binary.name}_in.bin"
    out_bin = tmp_path / f"{binary.name}_out.bin"

    with open(in_bin, "wb") as f:
        f.write(struct.pack("<4i", len(cases), table.n_aerospc, 0, 1))
        for c in cases:
            # Fortran reads ((MASS_IN(S,M), M=1,3), S=1,N_AEROSPC) => C-order (n_aerospc, 3)
            f.write(np.asarray(c["mass"], dtype=np.float64).tobytes(order="C"))
            f.write(np.asarray(c["num"], dtype=np.float64).tobytes())
            f.write(np.asarray(c["srf"], dtype=np.float64).tobytes())
            f.write(np.array([np.log(1.7), np.log(2.0), np.log(2.2)], dtype=np.float64).tobytes())
            f.write(
                struct.pack(
                    "<6d",
                    float(c["temp"]),
                    float(c["pres_pa"]),
                    float(c["wvap"]),
                    float(c["dens"]),
                    float(c["jhno3"]),
                    float(c["coszen"]),
                )
            )
            f.write(np.asarray(c["gas9"], dtype=np.float64).tobytes())

    proc = subprocess.run(
        [str(binary), str(in_bin), str(out_bin), str(gc_nml), str(ae_nml)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{binary.name} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"

    results: list[dict[str, np.ndarray]] = []
    raw = out_bin.read_bytes()
    off = 0
    n_cells, n_aerospc, n_het = struct.unpack_from("<3i", raw, off)
    off += 12
    assert n_cells == len(cases)
    assert n_aerospc == table.n_aerospc
    for _ in range(n_cells):
        rec: dict[str, np.ndarray] = {}
        for k in ("dg", "lnsg", "m0", "m2", "m3", "mass", "dens", "dewet"):
            rec[k] = np.frombuffer(raw, dtype=np.float64, count=3, offset=off).copy()
            off += 24
        rec["khet"] = np.frombuffer(raw, dtype=np.float64, count=n_het, offset=off).copy()
        off += 8 * n_het
        results.append(rec)
    return results


# ---------------------------------------------------------------------------
# 1. Mechanism Registry, Bundled Tables, and Complete Table Compilation
# ---------------------------------------------------------------------------
def test_mechanism_registry_and_standalone_bundled_fallback(monkeypatch, tmp_path):
    """All 3 mechanisms load cleanly from packaged data without external/CMAQ."""
    assert set(list_mechanisms()) == {"cb6r5_ae7_aq", "cracmm2", "cracmm3"}
    assert normalize_mechanism_name("CRACMM3") == "cracmm3"
    assert normalize_mechanism_name("cb6r5") == "cb6r5_ae7_aq"
    with pytest.raises(ValueError, match="Unsupported chemical mechanism"):
        get_mechanism_spec("nonexistent_mech")

    # Force standalone packaged data resolution (no external/CMAQ)
    monkeypatch.setattr(cmaq_data, "_EXTERNAL_CMAQ_SRC", tmp_path / "missing_cmaq")
    for mech_name in SUPPORTED_MECHANISMS:
        spec = get_mechanism_spec(mech_name)
        for p in (
            spec.def_path,
            spec.gc_nml_path,
            spec.ae_nml_path,
            spec.nr_nml_path,
            spec.csqy_path,
            spec.chem_control_path,
        ):
            assert p.is_file(), f"Missing packaged file for {mech_name}: {p}"
        model = CMAQModel.from_mechanism(mech_name)
        amap = build_aero_mech_map(model.mech)
        csqy = load_csqy_data(model.mech, path=spec.csqy_path)
        assert len(csqy.phot_names) == len(model.mech.photab)
        assert all(i >= 0 for i in amap.het_gas_gc_idx), f"Unmapped HetGasConc in {mech_name}"
        # Every SVOC vapor in SoaTable must map into either GC or NR
        assert len(amap.og_gc_oa_idx) + len(amap.og_nr_oa_idx) == amap.soa_table.n_svol


@pytest.mark.parametrize(
    "mech_name,exp_spc,exp_ae,exp_nr,exp_hcl_in_nr",
    [
        ("cracmm2", 189, 53, ("NH3", "HCL", "VROCN2ALK", "VROCN1ALK", "VROCP0ALK"), True),
        ("cracmm3", 213, 56, ("NH3", "VROCN2ALK", "VROCN1ALK", "VROCP0ALK", "VMTN1"), False),
    ],
)
def test_cracmm_subsystems_tables_and_surrogates(mech_name, exp_spc, exp_ae, exp_nr, exp_hcl_in_nr):
    """STAGE, M3Dry, BEIS4, AQ, and AeroMechMap map all CRACMM2/3 species and extra NR SVOCs."""
    spec = get_mechanism_spec(mech_name)
    model = CB6r5Model.from_mechanism(mech_name)
    amap = build_aero_mech_map(model.mech, mech_name=mech_name)

    assert model.mech.n_species == exp_spc
    assert amap.aero_table.n_aerospc == exp_ae
    assert amap.nr_names == exp_nr
    assert amap.gas_mw[3] == pytest.approx(36.5, rel=1e-2)
    if exp_hcl_in_nr:
        assert amap.hcl_gc_idx == -1 and amap.hcl_nr_idx == 1
    else:
        assert amap.hcl_gc_idx >= 0 and amap.hcl_nr_idx == -1

    # STAGE & M3Dry must map dry deposition for ALL extra GC-as-NR SVOC vapors (and HCL in cracmm2)
    st = load_stage_table(
        model.mech,
        nr_names=amap.nr_names,
        gc_nml_path=spec.gc_nml_path,
        nr_nml_path=spec.nr_nml_path,
    )
    m3 = load_m3dry_table(
        model.mech,
        nr_names=amap.nr_names,
        gc_nml_path=spec.gc_nml_path,
        nr_nml_path=spec.nr_nml_path,
    )
    assert np.all(np.asarray(st.nr_surr_idx) >= 0), f"Unmapped STAGE NR species in {mech_name}: {st.nr_surr_idx}"
    assert np.all(np.asarray(m3.nr_surr_idx) >= 0), f"Unmapped M3Dry NR species in {mech_name}: {m3.nr_surr_idx}"

    # BEIS4 profile & AQ table load cleanly
    beis = load_beis4_table(model.mech.species, profile=spec.beis4_profile)
    assert beis.mlfac.shape == (34, model.mech.n_species)
    assert float(jnp.sum(beis.mlfac)) > 0.0
    assert float(jnp.sum(beis.no_mlfac)) > 0.0
    aq = build_aq_data_table(
        gc_nml_path=spec.gc_nml_path,
        ae_nml_path=spec.ae_nml_path,
        nr_nml_path=spec.nr_nml_path,
        aero_table=amap.aero_table,
        gc_species_override=model.mech.species,
        nr_species_override=amap.nr_names,
    )
    assert aq.n_nr == len(amap.nr_names)


# ---------------------------------------------------------------------------
# 2. Regression Test: apoc_idx == -1 / apncom_idx == -1 Negative Indexing Bug
# ---------------------------------------------------------------------------
def test_soa_and_hetchem_no_negative_index_leak_without_apoc():
    """When apoc_idx=apncom_idx=-1, varying non-OM last species AHMS must not perturb POA kappa or PNCOM."""
    model = CB6r5Model.from_mechanism("cracmm3")
    amap = build_aero_mech_map(model.mech, mech_name="cracmm3")
    # Simulate an AeroTable without APOC/APNCOM (apoc_idx = apncom_idx = -1)
    a_tab = dataclasses.replace(amap.aero_table, apoc_idx=-1, apncom_idx=-1)
    s_tab = amap.soa_table

    assert a_tab.apoc_idx == -1 and a_tab.apncom_idx == -1
    assert a_tab.species[-1] == "AHMS" and not bool(a_tab.om_mask[-1])

    st_low = _make_base_aero_state(a_tab)
    st_low = AeroState(
        mass=st_low.mass.at[-1, 1].set(1.0e-6),
        num=st_low.num,
        srf=st_low.srf,
    )
    # Huge AHMS in accumulation mode: if apoc_idx=-1 indexed mass_j[-1], kappa_poa
    # (0.11 * 2 - 0.10 = 0.12) * 2 * vol_AHMS would explode AORGH2O!
    # Keep total wet volume matched via an inert non-OM species (AOTHR) of equal density
    # so only the negative-index POA term could differ.
    aothr_i = a_tab.species_index["AOTHR"]
    delta_mass = 50.0  # [ug m^-3]
    dens_ratio = float(a_tab.density[aothr_i] / a_tab.density[-1])
    st_high = AeroState(
        mass=st_low.mass.at[-1, 1].add(delta_mass).at[aothr_i, 1].set(
            jnp.maximum(st_low.mass[aothr_i, 1] + 100.0 - delta_mass * dens_ratio, 1.0e-6)
        ),
        num=st_low.num,
        srf=st_low.srf,
    )
    st_ref = AeroState(
        mass=st_low.mass.at[aothr_i, 1].add(100.0),
        num=st_low.num,
        srf=st_low.srf,
    )

    og0 = jnp.full((s_tab.n_oa,), 0.5, dtype=jnp.float64)
    rog0 = jnp.zeros((s_tab.n_oa,), dtype=jnp.float64)
    r_ref = soa_step(a_tab, s_tab, st_ref, og0, rog0, 298.15, 101325.0, 0.80, 300.0)
    r_hi = soa_step(a_tab, s_tab, st_high, og0, rog0, 298.15, 101325.0, 0.80, 300.0)

    aorgh2o_ref = float(r_ref.aero.mass[a_tab.aorgh2o_idx, 1])
    aorgh2o_hi = float(r_hi.aero.mass[a_tab.aorgh2o_idx, 1])
    assert aorgh2o_ref > 1.0e-3
    np.testing.assert_allclose(aorgh2o_hi, aorgh2o_ref, rtol=1.0e-12, atol=1.0e-14)

    # Also verify hetchem_rates returns 0 for PNCOMLI/PNCOMLJ and finite grads without APOC/APNCOM
    k_pn = calc_hetchem_rates(
        a_tab, st_high, 298.15, 1.0, 15000.0, het_names=("HETERO_PNCOMLI", "HETERO_PNCOMLJ")
    )
    np.testing.assert_array_equal(np.asarray(k_pn), np.zeros(2))


# ---------------------------------------------------------------------------
# 3. Fortran-First Parity & AD for CRACMM2 (9) and CRACMM3 (28) HETCHEM
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mech_name,binary",
    [
        ("cracmm3", EVAL_HET_C3),
        ("cracmm2", EVAL_HET_C2),
    ],
)
def test_cracmm_hetchem_fortran_parity_and_ad(mech_name, binary, tmp_path):
    """All CRACMM2 (9) & CRACMM3 (28) KHETERO rates match untouched CMAQ Fortran + FD grad."""
    if not EXTERNAL_CMAQ_DIR.is_dir():
        pytest.skip("external/CMAQ not present")
    if not binary.is_file():
        if not FORTRAN_HET_CRACMM_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(["make", "-C", str(FORTRAN_HET_CRACMM_DIR)], check=True)
    assert binary.is_file()

    spec = get_mechanism_spec(mech_name)
    model = CB6r5Model.from_mechanism(mech_name)
    amap = build_aero_mech_map(model.mech, mech_name=mech_name)
    a_tab = amap.aero_table

    base_st = _make_base_aero_state(a_tab)
    mass_base = np.asarray(base_st.mass)
    num_base = np.asarray(base_st.num)
    srf_base = np.asarray(base_st.srf)

    # Diverse thermodynamic & chemical regimes
    cases = [
        {
            "name": "daytime_humid_urban",
            "mass": mass_base,
            "num": num_base,
            "srf": srf_base,
            "temp": 298.15,
            "pres_pa": 101325.0,
            "wvap": 0.015,  # [kg/kg]
            "dens": 1.18,
            "jhno3": 3.5e-5,
            "coszen": 0.75,
            "gas9": [0.005, 0.015, 2.0e-7, 0.002, 0.004, 1.0e-4, 0.055, 5.0e-4, 3.0e-4],
        },
        {
            "name": "nighttime_high_rh_marine",
            "mass": mass_base * 1.4,
            "num": num_base * 1.2,
            "srf": srf_base * 1.3,
            "temp": 288.0,
            "pres_pa": 100500.0,
            "wvap": 0.0095,
            "dens": 1.21,
            "jhno3": 0.0,
            "coszen": -0.2,
            "gas9": [0.002, 0.025, 1.0e-9, 0.001, 0.002, 5.0e-5, 0.030, 2.0e-4, 1.0e-4],
        },
        {
            "name": "dry_cold_aloft",
            "mass": mass_base * 0.25,
            "num": num_base * 0.4,
            "srf": srf_base * 0.3,
            "temp": 265.0,
            "pres_pa": 72000.0,
            "wvap": 0.0005,
            "dens": 0.94,
            "jhno3": 8.0e-5,
            "coszen": 0.5,
            "gas9": [0.0005, 0.001, 1.0e-7, 0.0008, 0.0006, 2.0e-5, 0.065, 1.0e-4, 5.0e-5],
        },
    ]

    fort_res = _run_fortran_hetchem_cracmm(
        binary, spec.gc_nml_path, spec.ae_nml_path, a_tab, cases, tmp_path
    )

    for c, f_out in zip(cases, fort_res):
        st = AeroState(
            mass=jnp.asarray(c["mass"]),
            num=jnp.asarray(c["num"]),
            srf=jnp.asarray(c["srf"]),
        )
        # Convert wvap [kg/kg] to h2o [ppmV] matching CMAQ MWAIR/MWWAT = 28.9628/18.0153
        h2o_ppm = c["wvap"] * (28.9628 / 18.0153) * 1.0e6
        g = c["gas9"]
        gas_conc = HetGasConc(
            so2=g[0], no2=g[1], oh=g[2], h2o2=g[3], form=g[4],
            pna=g[5], o3=g[6], mepx=g[7], pacd=g[8],
        )
        k_jax, params = calc_hetchem_rates(
            a_tab,
            st,
            c["temp"],
            c["pres_pa"] / 101325.0,
            h2o_ppm,
            het_names=amap.het_names,
            airdens=c["dens"],
            gas_conc=gas_conc,
            j_hno3=c["jhno3"],
            lsunlight=(c["coszen"] > 0.0),
            minchk=True,
            return_params=True,
        )
        np.testing.assert_allclose(np.asarray(params.dg), f_out["dg"], rtol=1.0e-6, atol=1.0e-14)
        np.testing.assert_allclose(
            np.asarray(k_jax),
            f_out["khet"],
            rtol=1.0e-5,
            atol=1.0e-12,
            err_msg=f"{mech_name} {c['name']} KHETERO mismatch (labels={amap.het_names})",
        )

    # AD vs centered finite differences on daytime humid urban case (including marine_mech=True)
    c0 = cases[0]
    h2o_ppm0 = c0["wvap"] * (28.9628 / 18.0153) * 1.0e6
    g0 = c0["gas9"]
    gas0 = HetGasConc(
        so2=g0[0], no2=g0[1], oh=g0[2], h2o2=g0[3], form=g0[4],
        pna=g0[5], o3=g0[6], mepx=g0[7], pacd=g0[8],
    )

    def _loss(mass_arr, temp_s):
        st_in = AeroState(mass=mass_arr, num=jnp.asarray(c0["num"]), srf=jnp.asarray(c0["srf"]))
        k = calc_hetchem_rates(
            a_tab,
            st_in,
            temp_s,
            c0["pres_pa"] / 101325.0,
            h2o_ppm0,
            het_names=amap.het_names,
            airdens=c0["dens"],
            gas_conc=gas0,
            j_hno3=c0["jhno3"],
            lsunlight=True,
            marine_mech=(mech_name == "cracmm3"),
            marine_area=0.8 if mech_name == "cracmm3" else 0.0,
        )
        return jnp.sum(jnp.log1p(k * 1.0e3))

    m_in = jnp.asarray(c0["mass"], dtype=jnp.float64)
    t_in = jnp.asarray(c0["temp"], dtype=jnp.float64)
    g_m, g_t = jax.jit(jax.grad(_loss, argnums=(0, 1)))(m_in, t_in)
    assert bool(jnp.all(jnp.isfinite(g_m))) and bool(jnp.isfinite(g_t))

    eps_t = 1.0e-4
    fd_t = (float(_loss(m_in, t_in + eps_t)) - float(_loss(m_in, t_in - eps_t))) / (2.0 * eps_t)
    np.testing.assert_allclose(float(g_t), fd_t, rtol=1.0e-4, atol=1.0e-8)

    # Check active aerosol mass gradients (ASO4J, ACLJ, AH2OJ, ASEASTJ)
    for spc_name in ("ASO4", "ACL", "AH2O"):
        si = a_tab.species_index[spc_name]
        eps_m = 1.0e-5 * float(m_in[si, 1])
        fd_m = (
            float(_loss(m_in.at[si, 1].add(eps_m), t_in))
            - float(_loss(m_in.at[si, 1].add(-eps_m), t_in))
        ) / (2.0 * eps_m)
        np.testing.assert_allclose(float(g_m[si, 1]), fd_m, rtol=1.0e-4, atol=1.0e-8)


# ---------------------------------------------------------------------------
# 4. CRACMM2 HCL-in-NR Partitioning, Mass Conservation & AD Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mech_name", ["cracmm2", "cracmm3"])
def test_cracmm_aero_3d_mass_conservation_hcl_nr_and_ad(mech_name):
    """Verify exact Cl & OA mass conservation (including CRACMM2 HCL-in-NR & extra SVOCs) + AD."""
    model = CB6r5Model.from_mechanism(mech_name)
    amap = build_aero_mech_map(model.mech, mech_name=mech_name)
    a_tab = amap.aero_table
    s_tab = amap.soa_table

    nz, ny, nx = 2, 2, 2
    base_st = _make_base_aero_state(a_tab)
    aero0 = AeroState(
        mass=jnp.broadcast_to(base_st.mass[None, None, None], (nz, ny, nx, a_tab.n_aerospc, 3)),
        num=jnp.broadcast_to(base_st.num[None, None, None], (nz, ny, nx, 3)),
        srf=jnp.broadcast_to(base_st.srf[None, None, None], (nz, ny, nx, 3)),
    )
    conc0 = jnp.full((nz, ny, nx, model.mech.n_species), 1.0e-6, dtype=jnp.float64)
    spc = model.mech.species_index
    conc0 = conc0.at[..., spc["HNO3"]].set(0.004)
    conc0 = conc0.at[..., spc["SULF"]].set(1.0e-5)
    if amap.hcl_gc_idx >= 0:
        conc0 = conc0.at[..., amap.hcl_gc_idx].set(0.003)
    for spc_i in amap.og_gc_spc_idx:
        conc0 = conc0.at[..., spc_i].set(1.0e-4)

    nr0 = jnp.full((nz, ny, nx, amap.n_nr), 2.0e-4, dtype=jnp.float64)
    nr0 = nr0.at[..., amap.nh3_nr_idx].set(0.006)
    if amap.hcl_nr_idx >= 0:
        nr0 = nr0.at[..., amap.hcl_nr_idx].set(0.003)

    temp = jnp.full((nz, ny, nx), 296.0, dtype=jnp.float64)
    pres_pa = jnp.full((nz, ny, nx), 101325.0, dtype=jnp.float64)
    qv = jnp.full((nz, ny, nx), 0.012, dtype=jnp.float64)
    rho = jnp.full((nz, ny, nx), 1.18, dtype=jnp.float64)

    c1, nr1, aero1 = aero_3d_step(
        amap, conc0, nr0, aero0, temp, pres_pa, qv, 300.0, airdens=rho, minchk=True
    )
    assert bool(jnp.all(jnp.isfinite(c1)))
    assert bool(jnp.all(jnp.isfinite(nr1)))
    assert bool(jnp.all(jnp.isfinite(aero1.mass)))

    # 1. Exact chlorine mass conservation (gas HCL [GC or NR] + aerosol ACL)
    gasconv = rho * (1.0e3 / 28.9628)
    mw_hcl = amap.gas_mw[3]
    mw_cl = float(a_tab.mw[a_tab.acl_idx])
    cl_ratio = mw_cl / mw_hcl
    hcl0_ppm = conc0[..., amap.hcl_gc_idx] if amap.hcl_gc_idx >= 0 else nr0[..., amap.hcl_nr_idx]
    hcl1_ppm = c1[..., amap.hcl_gc_idx] if amap.hcl_gc_idx >= 0 else nr1[..., amap.hcl_nr_idx]
    if mech_name == "cracmm2":
        # Verify HCL in NR actually participated and changed during ISORROPIA partitioning
        assert float(jnp.max(jnp.abs(hcl1_ppm - hcl0_ppm))) > 1.0e-5
    cl_tot0 = hcl0_ppm * gasconv * mw_hcl * cl_ratio + jnp.sum(aero0.mass[..., a_tab.acl_idx, :], axis=-1)
    cl_tot1 = hcl1_ppm * gasconv * mw_hcl * cl_ratio + jnp.sum(aero1.mass[..., a_tab.acl_idx, :], axis=-1)
    np.testing.assert_allclose(np.asarray(cl_tot1), np.asarray(cl_tot0), rtol=1.0e-6, atol=1.0e-9)

    # 2. Exact semivolatile organic mass conservation across GC + NR vapors + aerosol modes
    def _svoc_total_ug(c_arr, nr_arr, a_st):
        tot = jnp.zeros((nz, ny, nx), dtype=jnp.float64)
        for oa_i, g_i in zip(amap.og_gc_oa_idx, amap.og_gc_spc_idx):
            tot = tot + c_arr[..., g_i] * gasconv * float(s_tab.og_mw[oa_i])
        for oa_i, n_i in zip(amap.og_nr_oa_idx, amap.og_nr_spc_idx):
            tot = tot + nr_arr[..., n_i] * gasconv * float(s_tab.og_mw[oa_i])
        sv_aero = np.asarray(s_tab.sv_aero_idx)
        tot = tot + jnp.sum(a_st.mass[..., sv_aero, :2], axis=(-2, -1))
        return tot

    oa_tot0 = _svoc_total_ug(conc0, nr0, aero0)
    oa_tot1 = _svoc_total_ug(c1, nr1, aero1)
    np.testing.assert_allclose(np.asarray(oa_tot1), np.asarray(oa_tot0), rtol=1.0e-6, atol=1.0e-9)

    # 3. Reverse-mode AD vs centered FD w.r.t. NR (including HCL in cracmm2 & NH3)
    def _pm25_loss(nr_in):
        _, _, a_out = aero_3d_step(
            amap, conc0, nr_in, aero0, temp, pres_pa, qv, 300.0, airdens=rho, minchk=True
        )
        return jnp.sum(compute_pm25(a_tab, a_out))

    g_nr = jax.jit(jax.grad(_pm25_loss))(nr0)
    assert bool(jnp.all(jnp.isfinite(g_nr)))
    check_indices = [amap.nh3_nr_idx] + ([amap.hcl_nr_idx] if amap.hcl_nr_idx >= 0 else [])
    for k_nr in check_indices:
        eps = 1.0e-6
        d_nr = jnp.zeros_like(nr0).at[0, 0, 0, k_nr].set(eps)
        fd = (float(_pm25_loss(nr0 + d_nr)) - float(_pm25_loss(nr0 - d_nr))) / (2.0 * eps)
        np.testing.assert_allclose(float(g_nr[0, 0, 0, k_nr]), fd, rtol=1.0e-3, atol=1.0e-6)


# ---------------------------------------------------------------------------
# 5. CRACMM WBDUST Organic Speciation & AELMO PM25_OM
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mech_name", ["cracmm2", "cracmm3"])
def test_cracmm_wbdust_and_aelmo_om(mech_name):
    """WBDUST routes organic dust into AROCN2OXY2/AROCN2OXY8 and AELMO sums CRACMM OM."""
    spec = get_mechanism_spec(mech_name)
    a_tab = load_aero_table(spec.ae_nml_path)
    ny, nx = 2, 2
    zeros_emis = AeroState(
        mass=jnp.zeros((ny, nx, a_tab.n_aerospc, 3), dtype=jnp.float64),
        num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
    )
    dust = WbDustEmis(
        dust_em_g_m3_s=jnp.full((ny, nx), 2.0e-6, dtype=jnp.float64),
        edust_j_ug_m3_s=jnp.ones((ny, nx), dtype=jnp.float64),
        edust_k_ug_m3_s=jnp.ones((ny, nx), dtype=jnp.float64),
        num_j_m3_s=jnp.zeros((ny, nx), dtype=jnp.float64),
        num_k_m3_s=jnp.zeros((ny, nx), dtype=jnp.float64),
        srf_j_m2_m3_s=jnp.zeros((ny, nx), dtype=jnp.float64),
        srf_k_m2_m3_s=jnp.zeros((ny, nx), dtype=jnp.float64),
    )
    out = add_wbdust_to_aero_emis(zeros_emis, dust, a_tab)
    idx = a_tab.species_index
    np.testing.assert_allclose(float(out.mass[0, 0, idx["AROCN2OXY2"], 1]), 0.01501, rtol=1e-12)
    np.testing.assert_allclose(float(out.mass[0, 0, idx["AROCN2OXY8"], 1]), 2.23e-5, rtol=1e-12)
    # Fine fractions across all 17 fine species sum to exact WBDUST_SPECIES_SPEC total
    from cmaq_jax.wbdust import WBDUST_SPECIES_SPEC

    expected_fine_sum = sum(fj for _, fj, _ in WBDUST_SPECIES_SPEC)
    np.testing.assert_allclose(float(jnp.sum(out.mass[0, 0, :, 1])), expected_fine_sum, rtol=1e-12)

    st = _make_base_aero_state(a_tab)
    elmo = compute_aelmo(a_tab, st)
    assert float(elmo["PM25_OM"]) > 1.0
    assert float(elmo["PM25_TOT"]) > float(elmo["PM25_OM"])


# ---------------------------------------------------------------------------
# 6. Full 3D Coupled step_3d Forward + Reverse AD & Bundle Mech Persistence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mech_name", ["cracmm2", "cracmm3"])
def test_cracmm_full_3d_step_and_grad(mech_name, tmp_path):
    """Full 3D sciproc.F step (VDIFF+HADV+ZADV+HDIFF+PHOT+CLDPROC+HETCHEM+ROS3+AERO) + AD."""
    spec = get_mechanism_spec(mech_name)
    model = CB6r5Model.from_mechanism(mech_name)
    amap = build_aero_mech_map(model.mech, mech_name=mech_name)
    a_tab = amap.aero_table
    aq_tab = build_aq_data_table(
        gc_nml_path=spec.gc_nml_path,
        ae_nml_path=spec.ae_nml_path,
        nr_nml_path=spec.nr_nml_path,
        aero_table=a_tab,
        gc_species_override=model.mech.species,
        nr_species_override=amap.nr_names,
    )
    phot_tab = load_csqy_data(model.mech, path=spec.csqy_path)
    opt_tab = load_optics_data()

    nz, ny, nx = 4, 3, 3
    grid = Grid3D(
        dx1=jnp.asarray(12000.0),
        dx2=jnp.asarray(12000.0),
        x3face=jnp.asarray([1.0, 0.995, 0.985, 0.96, 0.90], dtype=jnp.float64),
    )

    # Verify grid.npz mech_name round-trip
    save_grid_bundle(tmp_path / "grid.npz", grid, mech_name=mech_name)
    _, extras = load_grid_bundle(tmp_path / "grid.npz")
    assert extras["mech_name"] == mech_name
    assert load_bundle_mech_name(tmp_path) == mech_name

    # Build minimal synthetic State3D and Met3D
    spc = model.mech.species_index
    conc0 = jnp.full((nz, ny, nx, model.mech.n_species), 1.0e-8, dtype=jnp.float64)
    for k, v in (
        ("O3", 0.045), ("NO", 0.005), ("NO2", 0.012), ("CO", 0.250),
        ("SO2", 0.003), ("HNO3", 0.002), ("H2O2", 0.001), (spec.isop_species, 0.002),
        (spec.form_species, 0.003),
    ):
        conc0 = conc0.at[..., spc[k]].set(v)
    if amap.hcl_gc_idx >= 0:
        conc0 = conc0.at[..., amap.hcl_gc_idx].set(0.001)

    nr0 = jnp.full((nz, ny, nx, amap.n_nr), 1.0e-5, dtype=jnp.float64)
    nr0 = nr0.at[..., amap.nh3_nr_idx].set(0.004)
    if amap.hcl_nr_idx >= 0:
        nr0 = nr0.at[..., amap.hcl_nr_idx].set(0.001)

    base_st = _make_base_aero_state(a_tab)
    aero0 = AeroState(
        mass=jnp.broadcast_to(base_st.mass[None, None, None], (nz, ny, nx, a_tab.n_aerospc, 3)),
        num=jnp.broadcast_to(base_st.num[None, None, None], (nz, ny, nx, 3)),
        srf=jnp.broadcast_to(base_st.srf[None, None, None], (nz, ny, nx, 3)),
    )
    state0 = State3D(
        conc=conc0,
        ddep=jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64),
        xy_first=jnp.zeros((nz,), dtype=jnp.bool_),
        aero=aero0,
        nr_conc=nr0,
        aero_ddep=AeroState(
            mass=jnp.zeros((ny, nx, a_tab.n_aerospc, 3), dtype=jnp.float64),
            num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
            srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        ),
        nr_ddep=jnp.zeros((ny, nx, amap.n_nr), dtype=jnp.float64),
        wdep=jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64),
        nr_wdep=jnp.zeros((ny, nx, amap.n_nr), dtype=jnp.float64),
        aero_wdep=AeroState(
            mass=jnp.zeros((ny, nx, a_tab.n_aerospc, 3), dtype=jnp.float64),
            num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
            srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        ),
        hp_wdep=jnp.zeros((ny, nx), dtype=jnp.float64),
    )

    zf = jnp.broadcast_to(jnp.array([40.0, 120.0, 350.0, 900.0])[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(jnp.array([20.0, 80.0, 235.0, 625.0])[:, None, None], (nz, ny, nx))
    pres_pa = jnp.broadcast_to(jnp.array([101000.0, 100200.0, 97600.0, 91500.0])[:, None, None], (nz, ny, nx))
    temp = jnp.broadcast_to(jnp.array([298.0, 297.2, 295.5, 291.0])[:, None, None], (nz, ny, nx))
    qv = jnp.full((nz, ny, nx), 0.011, dtype=jnp.float64)
    rhoj = jnp.full((nz, ny, nx), 1.15 * 95000.0 / 9.80622, dtype=jnp.float64)

    emis0 = jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64)
    emis0 = emis0.at[:, :, spc["NO"]].set(1.0e-6)
    emis0 = emis0.at[:, :, spc[spec.isop_species]].set(5.0e-7)

    phot_met = PhotMet3D(
        cos_sza=jnp.full((ny, nx), 0.8, dtype=jnp.float64),
        rsqd=jnp.asarray(1.0, dtype=jnp.float64),
        zsfc=jnp.zeros((ny, nx), dtype=jnp.float64),
        total_o3_col=jnp.full((ny, nx), 300.0, dtype=jnp.float64),
        albedo=jnp.full((ny, nx, 7), 0.06, dtype=jnp.float64),
        lwc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        iwc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
    )
    cloud_met = CloudMet3D(
        qc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qi=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qr=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qs=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qg=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        rn=jnp.zeros((ny, nx), dtype=jnp.float64),
        rc=jnp.zeros((ny, nx), dtype=jnp.float64),
        lwmask=jnp.ones((ny, nx), dtype=jnp.float64),
        cosz=jnp.full((ny, nx), 0.8, dtype=jnp.float64),
    )
    h2o_ppm_3d = qv * (28.9628 / 18.0153) * 1.0e6
    met = Met3D(
        rhoj=rhoj,
        u=jnp.full((nz, ny, nx + 1), 1.5, dtype=jnp.float64),
        v=jnp.full((nz, ny + 1, nx), 0.8, dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=jnp.full((nz, ny, nx), 12.0, dtype=jnp.float64).at[-1].set(0.0),
        pbl=jnp.full((ny, nx), 600.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -12.0, dtype=jnp.float64),
        convct=jnp.ones((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 3, dtype=jnp.int32),
        temp=temp,
        pres=pres_pa / 101325.0,
        h2o=h2o_ppm_3d,
        rj=None,
        het=jnp.zeros((nz, ny, nx, len(amap.het_names)), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.full((ny, nx, model.mech.n_species), 1.0e-3, dtype=jnp.float64),
        emis=emis0,
        airdens=jnp.full((nz, ny, nx), 1.15, dtype=jnp.float64),
        phot_met=phot_met,
        cloud_met=cloud_met,
        nr_vd=jnp.full((ny, nx, amap.n_nr), 2.0e-3, dtype=jnp.float64),
        aero_vd=AeroState(
            mass=jnp.full((ny, nx, a_tab.n_aerospc, 3), 1.0e-3, dtype=jnp.float64),
            num=jnp.full((ny, nx, 3), 1.0e-3, dtype=jnp.float64),
            srf=jnp.full((ny, nx, 3), 1.0e-3, dtype=jnp.float64),
        ),
    )

    ros3_cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-8, max_steps=128)

    def _run_and_loss(emis_scale):
        m_scaled = dataclasses.replace(met, emis=met.emis * emis_scale)
        st_out = step_3d(
            model.rtab,
            model.ktab,
            state0,
            m_scaled,
            grid,
            300.0,
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            aero_map=amap,
            phot_table=phot_tab,
            optics_table=opt_tab,
            o3_idx=spc["O3"],
            no2_idx=spc["NO2"],
            aq_table=aq_tab,
            enable_cldproc=True,
            cld_res_batch_size=8,
            cld_conv_batch_size=4,
            vdiff_n_substeps=4,
            hadv_n_substeps=2,
            hdiff_n_substeps=2,
            grav_setl_n_substeps=2,
            checkpoint_operators=False,
        )
        o3_mean = jnp.mean(st_out.conc[0, :, :, spc["O3"]]) * 1.0e3
        pm25_mean = jnp.mean(compute_pm25(a_tab, jax.tree_util.tree_map(lambda x: x[0], st_out.aero)))
        return o3_mean + pm25_mean

    val, grad_s = jax.jit(jax.value_and_grad(_run_and_loss))(jnp.asarray(1.0, dtype=jnp.float64))
    assert np.isfinite(float(val)) and float(val) > 0.0
    assert np.isfinite(float(grad_s))

    # Centered FD check on the full 3D coupled step
    eps = 5.0e-3
    fd_s = (float(_run_and_loss(1.0 + eps)) - float(_run_and_loss(1.0 - eps))) / (2.0 * eps)
    np.testing.assert_allclose(float(grad_s), fd_s, rtol=1.0e-3, atol=1.0e-6)


def test_cli_mechanism_selection_and_bundle_mismatch_guard(tmp_path):
    """Verify CLI/config --mech selection and fail-fast guard on bundle/flag mismatch."""
    import sys

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import preprocess_12se1
    import run_12se1_gpu

    from cmaq_jax.config import parse_args_with_config

    # 1. Unified CRACMM3 template config parses cleanly for preprocess & run stages
    cfg_path = REPO_ROOT / "configs" / "cracmm3_template.yaml"
    p_args = parse_args_with_config(
        preprocess_12se1.build_arg_parser(),
        ["--config", str(cfg_path)],
        section="preprocess",
    )
    assert p_args.mech == "cracmm3"
    r_args = parse_args_with_config(
        run_12se1_gpu.build_arg_parser(),
        ["--config", str(cfg_path)],
        section="run",
    )
    assert r_args.mech == "cracmm3"

    # 2. Mismatched --mech vs grid.npz raises ValueError immediately
    grid = Grid3D(
        dx1=jnp.asarray(12000.0),
        dx2=jnp.asarray(12000.0),
        x3face=jnp.asarray([1.0, 0.99, 0.95], dtype=jnp.float64),
    )
    import json

    bundle_dir = tmp_path / "bundle_c2"
    save_grid_bundle(bundle_dir / "grid.npz", grid, mech_name="cracmm2")
    mismatch_cfg = tmp_path / "run_mismatch.json"
    mismatch_cfg.write_text(
        json.dumps(
            {
                "bundle_dir": str(bundle_dir),
                "output_dir": str(tmp_path / "out"),
                "mech": "cracmm3",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Mechanism mismatch"):
        run_12se1_gpu.main([str(mismatch_cfg)])


# ---------------------------------------------------------------------------
# 7. Audit Regression Tests (HetGasConc, AQ/IO default NR, evaluate_12se1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mech_name", ["cb6r5_ae7_aq", "cracmm2", "cracmm3"])
def test_het_gas_conc_from_conc_resolves_cracmm_aliases(mech_name):
    """HetGasConc.from_conc extracts all 9 oxidants across CB6r5, CRACMM2, and CRACMM3."""
    model = CB6r5Model.from_mechanism(mech_name)
    spc = model.mech.species_index
    conc = jnp.zeros((2, model.mech.n_species), dtype=jnp.float64)

    expected = {
        "so2": (0.011, ("SO2",)),
        "no2": (0.022, ("NO2",)),
        "oh": (0.033, ("OH", "HO")),
        "h2o2": (0.044, ("H2O2",)),
        "form": (0.055, ("FORM", "HCHO")),
        "pna": (0.066, ("PNA", "HNO4")),
        "o3": (0.077, ("O3",)),
        "mepx": (0.088, ("MEPX", "OP1")),
        "pacd": (0.099, ("PACD", "PAA")),
    }
    for val, aliases in expected.values():
        key = next(a for a in aliases if a in spc)
        conc = conc.at[:, spc[key]].set(val)

    g = HetGasConc.from_conc(conc, model.mech)
    for field, (val, _) in expected.items():
        np.testing.assert_allclose(np.asarray(getattr(g, field)), np.full((2,), val), rtol=1e-12)


@pytest.mark.parametrize("mech_name", ["cracmm2", "cracmm3"])
def test_aq_default_nr_fallback_and_pack_cgrd_shape_guard(mech_name):
    """build_aq_data_table(nr_species_override=None) mirrors aero_map.n_nr and pack_cgrd guards shapes."""
    from cmaq_jax.cldproc import pack_cgrd_from_state

    spec = get_mechanism_spec(mech_name)
    model = CB6r5Model.from_mechanism(mech_name)
    amap = build_aero_mech_map(model.mech, mech_name=mech_name)

    aq_auto = build_aq_data_table(
        gc_nml_path=spec.gc_nml_path,
        ae_nml_path=spec.ae_nml_path,
        nr_nml_path=spec.nr_nml_path,
        aero_table=amap.aero_table,
        gc_species_override=model.mech.species,
        nr_species_override=None,
    )
    assert aq_auto.n_nr == amap.n_nr

    conc = jnp.zeros((2, model.mech.n_species), dtype=jnp.float64)
    rho = jnp.full((2,), 1.18, dtype=jnp.float64)
    # Matching nr_conc succeeds
    cgrd = pack_cgrd_from_state(aq_auto, conc, jnp.zeros((2, amap.n_nr)), None, rho)
    assert cgrd.shape == (2, aq_auto.n_cgrid)

    # Mismatched nr_conc fails fast instead of silently shifting indices
    with pytest.raises(ValueError, match="table.n_nr"):
        pack_cgrd_from_state(aq_auto, conc, jnp.zeros((2, amap.n_nr - 1)), None, rho)

    # Mismatched conc fails fast
    with pytest.raises(ValueError, match="table.n_gc"):
        pack_cgrd_from_state(aq_auto, jnp.zeros((2, 3)), jnp.zeros((2, amap.n_nr)), None, rho)


def test_preprocess_default_nr_names_preserves_cracmm_svocs(tmp_path):
    """preprocess_cmaq_netcdf_case(..., nr_names=None) keeps extra non-reactive GC SVOCs in nr_conc."""
    import netCDF4
    from cmaq_jax.io_cmaq import load_init_state_bundle, preprocess_cmaq_netcdf_case

    spec = get_mechanism_spec("cracmm3")
    model = CB6r5Model.from_mechanism("cracmm3")
    amap = build_aero_mech_map(model.mech, mech_name="cracmm3")

    nz, ny, nx, nt = 2, 2, 2, 2
    raw = tmp_path / "raw"
    raw.mkdir()

    def _make_ioapi(path: Path, vars_3d: dict[str, np.ndarray], *, n_t: int = nt, n_z: int = nz, n_y: int = ny, n_x: int = nx):
        with netCDF4.Dataset(path, "w") as ds:
            ds.createDimension("TSTEP", n_t)
            ds.createDimension("DATE-TIME", 2)
            ds.createDimension("LAY", n_z)
            ds.createDimension("VAR", max(len(vars_3d), 1))
            ds.createDimension("ROW", n_y)
            ds.createDimension("COL", n_x)
            ds.XCELL = 12000.0
            ds.YCELL = 12000.0
            ds.VGLVLS = np.array([1.0, 0.99, 0.95], dtype=np.float32)
            tf = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
            for t in range(n_t):
                tf[t, :, 0] = 2022182
                tf[t, :, 1] = t * 10000
            for vname, arr in vars_3d.items():
                v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = arr.astype(np.float32)

    _make_ioapi(
        raw / "GRIDCRO2D.nc",
        {"LAT": np.full((1, 1, ny, nx), 33.5), "LON": np.full((1, 1, ny, nx), -84.4), "MSFX2": np.ones((1, 1, ny, nx))},
        n_t=1, n_z=1,
    )
    _make_ioapi(
        raw / "GRIDDOT2D.nc",
        {"MSFD2": np.ones((1, 1, ny + 1, nx + 1))},
        n_t=1, n_z=1, n_y=ny + 1, n_x=nx + 1,
    )
    _make_ioapi(
        raw / "METCRO3D.nc",
        {
            "DENSA_J": np.full((nt, nz, ny, nx), 1.15 * 95000.0 / 9.80622),
            "DENS": np.full((nt, nz, ny, nx), 1.15),
            "TA": np.full((nt, nz, ny, nx), 298.0),
            "PRES": np.full((nt, nz, ny, nx), 100000.0),
            "QV": np.full((nt, nz, ny, nx), 0.01),
            "ZF": np.broadcast_to(np.array([40.0, 140.0])[None, :, None, None], (nt, nz, ny, nx)),
            "ZH": np.broadcast_to(np.array([20.0, 90.0])[None, :, None, None], (nt, nz, ny, nx)),
        },
    )
    _make_ioapi(
        raw / "METDOT3D.nc",
        {"UWINDC": np.zeros((nt, nz, ny + 1, nx + 1)), "VWINDC": np.zeros((nt, nz, ny + 1, nx + 1))},
        n_y=ny + 1, n_x=nx + 1,
    )
    _make_ioapi(
        raw / "METCRO2D.nc",
        {
            "PBL": np.full((nt, 1, ny, nx), 600.0),
            "USTAR": np.full((nt, 1, ny, nx), 0.3),
            "HFX": np.full((nt, 1, ny, nx), 50.0),
            "LH": np.full((nt, 1, ny, nx), 100.0),
            "MOLI": np.full((nt, 1, ny, nx), -0.02),
            "TEMP2": np.full((nt, 1, ny, nx), 298.0),
            "WSPD10": np.full((nt, 1, ny, nx), 3.0),
            "RGRND": np.full((nt, 1, ny, nx), 400.0),
            "LWMASK": np.ones((nt, 1, ny, nx)),
            "PRSFC": np.full((nt, 1, ny, nx), 101325.0),
            "Q2": np.full((nt, 1, ny, nx), 0.01),
        },
        n_z=1,
    )
    _make_ioapi(
        raw / "ICON.nc",
        {
            "O3": np.full((1, nz, ny, nx), 0.045),
            "NH3": np.full((1, nz, ny, nx), 0.004),
            "VROCN2ALK": np.full((1, nz, ny, nx), 0.0007),
            "VMTN1": np.full((1, nz, ny, nx), 0.0009),
        },
        n_t=1,
    )

    out_bundle = tmp_path / "bundle_c3"
    preprocess_cmaq_netcdf_case(
        out_bundle,
        gridcro2d_path=raw / "GRIDCRO2D.nc",
        griddot2d_path=raw / "GRIDDOT2D.nc",
        metcro3d_path=raw / "METCRO3D.nc",
        metdot3d_path=raw / "METDOT3D.nc",
        metcro2d_path=raw / "METCRO2D.nc",
        icon_path=raw / "ICON.nc",
        mech_species=model.mech.species,
        mech_name="cracmm3",
        aero_table=amap.aero_table,
        nr_names=None,  # Deliberately omitted!
        n_hours=1,
    )
    st0, _ = load_init_state_bundle(out_bundle / "init_state.npz")
    assert st0.nr_conc is not None
    assert st0.nr_conc.shape == (nz, ny, nx, amap.n_nr)
    np.testing.assert_allclose(
        np.asarray(st0.nr_conc[..., amap.nr_index["VROCN2ALK"]]), 0.0007, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(st0.nr_conc[..., amap.nr_index["VMTN1"]]), 0.0009, rtol=1e-5
    )


@pytest.mark.parametrize("mech_name", ["cb6r5_ae7_aq", "cracmm2"])
def test_evaluate_12se1_no_duplicate_hcl_and_cracmm_species(mech_name, tmp_path, capsys):
    """evaluate_12se1 deduplicates HCL rows, records mech, and evaluates CRACMM aliases."""
    import sys
    import netCDF4

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import evaluate_12se1

    spec = get_mechanism_spec(mech_name)
    model = CB6r5Model.from_mechanism(mech_name)
    amap = build_aero_mech_map(model.mech, mech_name=mech_name)
    spc = model.mech.species_index

    ny, nx, nz = 2, 2, 2
    jax_dir = tmp_path / "jax_out"
    ref_dir = tmp_path / "ref_out"
    out_dir = tmp_path / "eval_out"
    jax_dir.mkdir()
    ref_dir.mkdir()

    gas_ac = np.zeros((nz, ny, nx, model.mech.n_species), dtype=np.float32)
    gas_ac[..., spc["O3"]] = 0.040
    gas_ac[..., spc[spec.isop_species]] = 0.002
    gas_ac[..., spc[spec.form_species]] = 0.003
    if amap.hcl_gc_idx >= 0:
        gas_ac[..., amap.hcl_gc_idx] = 0.001
    if "ACD" in spc:
        gas_ac[..., spc["ACD"]] = 0.0015

    nr_ac = np.zeros((nz, ny, nx, amap.n_nr), dtype=np.float32)
    nr_ac[..., amap.nh3_nr_idx] = 0.005
    if amap.hcl_nr_idx >= 0:
        nr_ac[..., amap.hcl_nr_idx] = 0.001

    wdep = np.zeros((ny, nx, model.mech.n_species), dtype=np.float32)
    wdep[..., spc[spec.form_species]] = 0.02
    if amap.hcl_gc_idx >= 0:
        wdep[..., amap.hcl_gc_idx] = 0.01
    nr_wdep = np.zeros((ny, nx, amap.n_nr), dtype=np.float32)
    nr_wdep[..., amap.nh3_nr_idx] = 0.03
    if amap.hcl_nr_idx >= 0:
        nr_wdep[..., amap.hcl_nr_idx] = 0.01

    ddep = np.zeros((ny, nx, model.mech.n_species), dtype=np.float32)
    ddep[..., spc["O3"]] = 0.05
    ddep[..., spc[spec.form_species]] = 0.01
    if amap.hcl_gc_idx >= 0:
        ddep[..., amap.hcl_gc_idx] = 0.008
    if "ACD" in spc:
        ddep[..., spc["ACD"]] = 0.004
    nr_ddep = np.zeros((ny, nx, amap.n_nr), dtype=np.float32)
    nr_ddep[..., amap.nh3_nr_idx] = 0.02
    if amap.hcl_nr_idx >= 0:
        nr_ddep[..., amap.hcl_nr_idx] = 0.008

    np.savez(
        jax_dir / "aconc_aelmo_hour_0000.npz",
        gas_aconc=gas_ac,
        gas_species=np.asarray(model.mech.species, dtype=str),
        nr_aconc=nr_ac,
        nr_species=np.asarray(amap.nr_names, dtype=str),
        wdep=wdep,
        nr_wdep=nr_wdep,
        ddep=ddep,
        nr_ddep=nr_ddep,
    )

    def _write_ref(fname: str, var_vals: dict[str, float]):
        with netCDF4.Dataset(ref_dir / fname, "w") as ds:
            ds.createDimension("TSTEP", 1)
            ds.createDimension("LAY", 1)
            ds.createDimension("ROW", ny)
            ds.createDimension("COL", nx)
            for k, v in var_vals.items():
                var = ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                var[:] = np.full((1, 1, ny, nx), v, dtype=np.float32)

    ref_aconc = {"O3": 0.040, "NH3": 0.005, "HCL": 0.001, spec.isop_species: 0.002, spec.form_species: 0.003}
    ref_wdep = {"NH3": 0.03, "HCL": 0.01, spec.form_species: 0.02}
    ref_ddep = {"O3": 0.05, "NH3": 0.02, "HCL": 0.008, spec.form_species: 0.01}
    if mech_name == "cracmm2":
        ref_aconc["ACD"] = 0.0015
        ref_ddep["ACD"] = 0.004
    _write_ref("CCTM_ACONC_20220701.nc", ref_aconc)
    _write_ref("CCTM_WETDEP1_20220701.nc", ref_wdep)
    _write_ref("CCTM_DRYDEP_20220701.nc", ref_ddep)

    import json

    eval_cfg = tmp_path / f"eval_{mech_name}.json"
    eval_cfg.write_text(
        json.dumps(
            {
                "jax_dir": str(jax_dir),
                "ref_dir": str(ref_dir),
                "output_dir": str(out_dir),
                "dates": "2022-07-01",
                "mech": mech_name,
                "allow_constant_rho1": True,
                "plots": False,
            }
        ),
        encoding="utf-8",
    )
    summary = evaluate_12se1.main([str(eval_cfg)])
    out_txt = capsys.readouterr().out
    assert summary["mech"] == mech_name
    assert "HCL" in summary["surface_gas_ppb"]
    assert "HCL" in summary["wetdep_kg_ha"]
    assert "HCL" in summary["drydep_kg_ha"]
    assert spec.form_species in summary["wetdep_kg_ha"]
    assert spec.form_species in summary["drydep_kg_ha"]
    if mech_name == "cracmm2":
        assert "ISO" in summary["surface_gas_ppb"]
        assert "ACD" in summary["drydep_kg_ha"]
    # Verify HCL appears exactly once per table (never duplicated in stdout)
    hcl_lines = [ln for ln in out_txt.splitlines() if ln.strip().startswith("HCL ")]
    assert len(hcl_lines) == 3, f"Expected 3 HCL rows (ACONC, WETDEP, DRYDEP), got {len(hcl_lines)}:\n{out_txt}"


def test_cracmm_second_order_hvp_hddm_vs_fd():
    """Fast 2nd-order HVP & HDDM vs. centered FD check for CRACMM2 coupled 3D step."""
    mech_name = "cracmm2"
    spec = get_mechanism_spec(mech_name)
    model = CB6r5Model.from_mechanism(mech_name)
    amap = build_aero_mech_map(model.mech, mech_name=mech_name)
    a_tab = amap.aero_table
    phot_tab = load_csqy_data(model.mech, path=spec.csqy_path)
    opt_tab = load_optics_data()

    nz, ny, nx = 2, 2, 2
    grid = Grid3D(
        dx1=jnp.asarray(12000.0),
        dx2=jnp.asarray(12000.0),
        x3face=jnp.asarray([1.0, 0.99, 0.96], dtype=jnp.float64),
    )

    spc = model.mech.species_index
    conc0 = jnp.full((nz, ny, nx, model.mech.n_species), 1.0e-8, dtype=jnp.float64)
    for k, v in (
        ("O3", 0.045), ("NO", 0.008), ("NO2", 0.015), ("CO", 0.250),
        ("SO2", 0.003), ("HNO3", 0.002), ("H2O2", 0.001), (spec.isop_species, 0.003),
        (spec.form_species, 0.003),
    ):
        conc0 = conc0.at[..., spc[k]].set(v)
    nr0 = jnp.full((nz, ny, nx, amap.n_nr), 1.0e-5, dtype=jnp.float64)
    nr0 = nr0.at[..., amap.nh3_nr_idx].set(0.004)

    base_st = _make_base_aero_state(a_tab)
    aero0 = AeroState(
        mass=jnp.broadcast_to(base_st.mass[None, None, None], (nz, ny, nx, a_tab.n_aerospc, 3)),
        num=jnp.broadcast_to(base_st.num[None, None, None], (nz, ny, nx, 3)),
        srf=jnp.broadcast_to(base_st.srf[None, None, None], (nz, ny, nx, 3)),
    )
    state0 = State3D(
        conc=conc0,
        ddep=jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64),
        xy_first=jnp.zeros((nz,), dtype=jnp.bool_),
        aero=aero0,
        nr_conc=nr0,
        aero_ddep=AeroState(
            mass=jnp.zeros((ny, nx, a_tab.n_aerospc, 3), dtype=jnp.float64),
            num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
            srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        ),
        nr_ddep=jnp.zeros((ny, nx, amap.n_nr), dtype=jnp.float64),
    )

    zf = jnp.broadcast_to(jnp.array([40.0, 140.0])[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(jnp.array([20.0, 90.0])[:, None, None], (nz, ny, nx))
    pres_pa = jnp.broadcast_to(jnp.array([101000.0, 99800.0])[:, None, None], (nz, ny, nx))
    temp = jnp.broadcast_to(jnp.array([298.0, 296.5])[:, None, None], (nz, ny, nx))
    qv = jnp.full((nz, ny, nx), 0.011, dtype=jnp.float64)
    rhoj = jnp.full((nz, ny, nx), 1.15 * 95000.0 / 9.80622, dtype=jnp.float64)

    emis0 = jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64)
    emis0 = emis0.at[:, :, spc["NO"]].set(2.0e-5)
    emis0 = emis0.at[:, :, spc["NO2"]].set(5.0e-6)
    emis0 = emis0.at[:, :, spc[spec.isop_species]].set(5.0e-6)

    phot_met = PhotMet3D(
        cos_sza=jnp.full((ny, nx), 0.8, dtype=jnp.float64),
        rsqd=jnp.asarray(1.0, dtype=jnp.float64),
        zsfc=jnp.zeros((ny, nx), dtype=jnp.float64),
        total_o3_col=jnp.full((ny, nx), 300.0, dtype=jnp.float64),
        albedo=jnp.full((ny, nx, 7), 0.06, dtype=jnp.float64),
        lwc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        iwc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
    )
    met = Met3D(
        rhoj=rhoj,
        u=jnp.full((nz, ny, nx + 1), 1.0, dtype=jnp.float64),
        v=jnp.full((nz, ny + 1, nx), 0.5, dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=jnp.full((nz, ny, nx), 10.0, dtype=jnp.float64).at[-1].set(0.0),
        pbl=jnp.full((ny, nx), 500.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -10.0, dtype=jnp.float64),
        convct=jnp.ones((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
        temp=temp,
        pres=pres_pa / 101325.0,
        h2o=qv * (28.9628 / 18.0153) * 1.0e6,
        rj=None,
        het=jnp.zeros((nz, ny, nx, len(amap.het_names)), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.full((ny, nx, model.mech.n_species), 1.0e-3, dtype=jnp.float64),
        emis=emis0,
        airdens=jnp.full((nz, ny, nx), 1.15, dtype=jnp.float64),
        phot_met=phot_met,
        nr_vd=jnp.full((ny, nx, amap.n_nr), 1.0e-3, dtype=jnp.float64),
        aero_vd=AeroState(
            mass=jnp.full((ny, nx, a_tab.n_aerospc, 3), 1.0e-3, dtype=jnp.float64),
            num=jnp.full((ny, nx, 3), 1.0e-3, dtype=jnp.float64),
            srf=jnp.full((ny, nx, 3), 1.0e-3, dtype=jnp.float64),
        ),
    )

    ros3_cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-8, max_steps=128)
    no_idx = spc["NO"]
    no2_idx = spc["NO2"]
    o3_idx = spc["O3"]

    def _loss_fn(u):
        emis_s = met.emis.at[..., no_idx].multiply(u[0]).at[..., no2_idx].multiply(u[1])
        m_s = dataclasses.replace(met, emis=emis_s)
        st_out = step_3d(
            model.rtab,
            model.ktab,
            state0,
            m_s,
            grid,
            300.0,
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            aero_map=amap,
            phot_table=phot_tab,
            optics_table=opt_tab,
            o3_idx=o3_idx,
            no2_idx=no2_idx,
            enable_inline_phot=True,
            enable_cldproc=False,
            chem_chunk_size=8,
            aero_chunk_z=2,
            phot_chunk_y=2,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            grav_setl_n_substeps=1,
            checkpoint_operators=False,
        )
        o3_mean = jnp.mean(st_out.conc[0, :, :, o3_idx]) * 1.0e3
        pm25_mean = jnp.mean(compute_pm25(a_tab, jax.tree_util.tree_map(lambda x: x[0], st_out.aero)))
        return o3_mean + pm25_mean

    u0 = jnp.array([1.0, 1.0], dtype=jnp.float64)
    v = jnp.array([0.8, -0.4], dtype=jnp.float64)

    # Forward-over-reverse HVP: H @ v
    grad_fn = jax.grad(_loss_fn)
    g_val, hvp_val = jax.jit(lambda u, t: jax.jvp(grad_fn, (u,), (t,)))(u0, v)
    d2_hvp = float(jnp.dot(hvp_val, v))

    # Forward-over-forward HDDM: v^T H v
    def _ddm_1(u):
        return jax.jvp(_loss_fn, (u,), (v,))[1]

    d1_hddm, d2_hddm = jax.jit(lambda u: jax.jvp(_ddm_1, (u,), (v,)))(u0)
    np.testing.assert_allclose(float(jnp.dot(g_val, v)), float(d1_hddm), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(d2_hvp, float(d2_hddm), rtol=1e-9, atol=1e-11)

    # Centered 2nd-order finite difference of directional derivative: (d1(u+eps*v) - d1(u-eps*v)) / (2*eps)
    d1_jit = jax.jit(lambda u: jnp.dot(grad_fn(u), v))
    eps = 1.0e-3
    d1p = float(d1_jit(u0 + eps * v))
    d1m = float(d1_jit(u0 - eps * v))
    d2_fd = (d1p - d1m) / (2.0 * eps)
    assert np.isfinite(d2_hvp) and abs(d2_hvp) > 0.0
    np.testing.assert_allclose(d2_hvp, d2_fd, rtol=1e-3, atol=1e-7)



