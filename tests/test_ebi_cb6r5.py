"""Tests for CMAQ v6.0 EBI gas-phase solver (``cb6r5_ae7_aq``).

Covers:
  1. Species and reaction mapping against cmaq-jax CB6r5_AE7_AQ and CMAQ Fortran.
  2. Exact step schedule (``hrdriver.F`` L295--310).
  3. Solver parity against the standalone CMAQ v6.0 gfortran EBI box harness
     on 240 diverse atmospheric cells (day/night x surface/aloft x clear/cloudy)
     and, when staged locally, >=200 cells sampled from a real 12SE1 bundle hour.
  4. CMAQ ``hrsolver.F`` L243/L404--410 second-substep failure quirk check.
  5. Fatal failure handling (``DTC <= DTMIN``) without crashing batched 3D runs.
  6. EBI vs ROS3 comparison in cmaq-jax on the same 240 equilibrated cells.
  7. 3D driver integration (``chem_3d_step``, ``run_3d_hour`` with chunk padding),
     sensitivity-mode rejection, ``verify_12se1_sensitivities.py`` rejection,
     checkpoint reuse rejection across solvers, and ``run_summary.json`` / fail guard.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model, chem_step
from cmaq_jax.driver_3d import (
    EBIStepDiagnostics,
    Grid3D,
    Met3D,
    State3D,
    chem_3d_step,
    run_3d_hour,
)
from cmaq_jax.mechparse.rxns_fortran import read_rxns_data_module
from cmaq_jax.photolysis import midday_photolysis_rates
from cmaq_jax.rates import calc_rconst
from cmaq_jax.solvers.ebi_cb6r5 import (
    EBIDiagnostics,
    compute_ebi_step_schedule,
    ebi_integrate,
)
from cmaq_jax.solvers.ebi_cb6r5_generated import (
    EBI_NAME_TO_JAX_INDEX,
    EBI_SPECIES_NAMES,
    EBISP_INDICES,
    N_EBISP,
    N_RXNS,
    N_SPEC,
    RTOL_BY_JAX_INDEX,
)
from cmaq_jax.solvers.ros3 import ROS3Config, ros3_integrate

ROOT = Path(__file__).resolve().parents[1]
CMAQ_ROOT = ROOT / "external" / "CMAQ"
EBI_FORTRAN_DIR = CMAQ_ROOT / "CCTM" / "src" / "gas" / "ebi_cb6r5_ae7_aq"
MECH_FORTRAN_DIR = CMAQ_ROOT / "CCTM" / "src" / "MECHS" / "cb6r5_ae7_aq"
HARNESS_DIR = ROOT / "tools" / "ebi_harness"
HARNESS_BIN = HARNESS_DIR / "build" / "ebi_box_driver"
BUNDLE_12SE1 = ROOT / "data" / "bundle_12se1_48h"


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_ebi_harness() -> Path:
    if HARNESS_BIN.is_file():
        return HARNESS_BIN
    if not (EBI_FORTRAN_DIR / "hrsolver.F").is_file():
        pytest.skip("external/CMAQ EBI sources not present")
    if shutil.which("gfortran") is None:
        pytest.skip("gfortran not installed")
    subprocess.run(["bash", str(HARNESS_DIR / "build.sh")], check=True)
    assert HARNESS_BIN.is_file()
    return HARNESS_BIN


def _run_fortran_ebi(
    y0_batch: np.ndarray,
    rki_batch: np.ndarray,
    itmstep: int = 300,
    track_time: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    exe = _ensure_ebi_harness()
    y0_arr = np.ascontiguousarray(y0_batch, dtype=np.float64)
    rki_arr = np.ascontiguousarray(rki_batch, dtype=np.float64)
    n_cells = y0_arr.shape[0]
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.bin"
        out = Path(td) / "out.bin"
        with open(inp, "wb") as f:
            f.write(struct.pack("<iii", n_cells, int(itmstep), 1 if track_time else 0))
            for i in range(n_cells):
                y0_arr[i].tofile(f)
                rki_arr[i].tofile(f)
        subprocess.run([str(exe), str(inp), str(out)], check=True)
        raw = out.read_bytes()

    rec_sz = N_SPEC * 8 + 16
    assert len(raw) == n_cells * rec_sz
    yc_out = np.empty((n_cells, N_SPEC), dtype=np.float64)
    n_iter = np.empty((n_cells,), dtype=np.int32)
    n_sub = np.empty((n_cells,), dtype=np.int32)
    tot_min = np.empty((n_cells,), dtype=np.float64)
    for i in range(n_cells):
        chunk = raw[i * rec_sz : (i + 1) * rec_sz]
        yc_out[i] = np.frombuffer(chunk[: N_SPEC * 8], dtype=np.float64)
        n_iter[i], n_sub[i], tot_min[i] = struct.unpack("<iid", chunk[N_SPEC * 8 :])
    return yc_out, n_iter, n_sub, tot_min


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_mechanism("cb6r5_ae7_aq")


def _build_240_cell_suite(model: CB6r5Model, *, equilibrate: bool = True):
    """Build 240 atmospheric cells across 8 strata: day/night x surface/aloft x clear/cloudy."""
    rj_mid = np.asarray(midday_photolysis_rates(model.mech), dtype=np.float64)
    hmap = model.mech.hetero_index
    n_het = len(model.mech.hetero)
    rng = np.random.default_rng(20261215)
    strata = [
        (is_day, is_sfc, is_cloudy)
        for is_day in (True, False)
        for is_sfc in (True, False)
        for is_cloudy in (False, True)
    ]

    y0_list, rki_list = [], []
    temp_list, pres_list, h2o_list, rj_list, het_list, sw_list, sun_list = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for is_day, is_sfc, is_cloudy in strata:
        for k in range(30):
            if is_sfc:
                T = float(rng.uniform(285.0, 310.0))
                P = float(rng.uniform(0.95, 1.02))
                H2O = float(rng.uniform(8000.0, 28000.0))
                sw = float(rng.uniform(0.5, 1.0)) if (k % 5 == 0) else 0.0
                scale_nox = float(10.0 ** rng.uniform(-3.5, -1.2))
                scale_voc = float(10.0 ** rng.uniform(-3.0, -0.7))
                o3 = float(rng.uniform(0.015, 0.110))
                co = float(rng.uniform(0.08, 1.5))
                so2 = float(10.0 ** rng.uniform(-4.0, -1.8))
                isop = float(10.0 ** rng.uniform(-4.5, -2.0))
                terp = float(10.0 ** rng.uniform(-5.0, -2.5))
                dms = float(rng.uniform(1e-5, 5e-4)) if sw > 0 else 1e-7
                cl2 = float(rng.uniform(1e-6, 5e-5)) if sw > 0 else 1e-8
                hcl = float(rng.uniform(1e-4, 2e-3)) if sw > 0 else 1e-5
            else:
                T = float(rng.uniform(218.0, 278.0))
                P = float(rng.uniform(0.18, 0.80))
                H2O = float(10.0 ** rng.uniform(1.8, 3.6))
                sw = 0.0
                scale_nox = float(10.0 ** rng.uniform(-5.0, -2.8))
                scale_voc = float(10.0 ** rng.uniform(-4.5, -2.3))
                o3 = float(rng.uniform(0.035, 0.220))
                co = float(rng.uniform(0.04, 0.25))
                so2 = float(10.0 ** rng.uniform(-5.0, -3.2))
                isop = float(10.0 ** rng.uniform(-7.0, -4.5))
                terp = float(10.0 ** rng.uniform(-7.5, -5.0))
                dms = 1e-8
                cl2 = 1e-9
                hcl = 1e-5

            if is_day:
                j_scale = (
                    float(rng.uniform(0.08, 0.45))
                    if is_cloudy
                    else float(rng.uniform(0.35, 1.15))
                )
                if (not is_sfc) and is_cloudy and (k % 3 == 0):
                    j_scale = float(rng.uniform(1.0, 1.35))
                rj = rj_mid * j_scale
                lsun = True
            else:
                rj = np.zeros_like(rj_mid)
                lsun = False

            het = np.zeros((n_het,), dtype=np.float64)
            het_mult = float(rng.uniform(2.0, 15.0)) if is_cloudy else float(rng.uniform(0.1, 1.5))
            if not is_sfc:
                het_mult *= 0.15
            for hname, base in (
                ("HETERO_N2O5IJ", 5e-3),
                ("HETERO_N2O5K", 5e-4),
                ("HETERO_NO2", 5e-5),
                ("HETERO_H2NO3PAIJ", 1e-3),
                ("HETERO_H2NO3PBIJ", 1e-3),
                ("HETERO_IEPOX", 2e-3),
                ("HETERO_GLY", 5e-4),
                ("HETERO_MGLY", 5e-4),
                ("HETERO_NTR2", 1e-3),
                ("HETERO_CLNO2IJ", 1e-3),
            ):
                if hname in hmap:
                    het[hmap[hname]] = base * het_mult

            no_frac = float(rng.uniform(0.15, 0.65)) if is_day else float(rng.uniform(0.005, 0.10))
            init = {
                "O3": o3,
                "NO": scale_nox * no_frac,
                "NO2": scale_nox * (1.0 - no_frac),
                "NO3": float(10.0 ** rng.uniform(-8.0, -5.0)) if not is_day else 1e-9,
                "N2O5": float(10.0 ** rng.uniform(-7.0, -4.0)) if not is_day else 1e-9,
                "HNO3": float(10.0 ** rng.uniform(-4.5, -2.3)),
                "HONO": float(10.0 ** rng.uniform(-5.5, -3.2)),
                "PNA": float(10.0 ** rng.uniform(-6.5, -4.5)),
                "H2O2": float(10.0 ** rng.uniform(-4.0, -2.5)),
                "PAN": float(10.0 ** rng.uniform(-4.5, -2.8)),
                "PANX": float(10.0 ** rng.uniform(-5.5, -3.5)),
                "CO": co,
                "FORM": scale_voc * 0.08,
                "ALD2": scale_voc * 0.05,
                "ALDX": scale_voc * 0.04,
                "PAR": scale_voc * 0.80,
                "OLE": scale_voc * 0.06,
                "IOLE": scale_voc * 0.03,
                "ETH": scale_voc * 0.07,
                "ETHA": scale_voc * 0.10,
                "PRPA": scale_voc * 0.08,
                "KET": scale_voc * 0.05,
                "ACET": scale_voc * 0.06,
                "MEOH": scale_voc * 0.12,
                "ETOH": scale_voc * 0.06,
                "TOL": scale_voc * 0.05,
                "XYLMN": scale_voc * 0.04,
                "BENZENE": scale_voc * 0.02,
                "ISOP": isop,
                "TERP": terp,
                "APIN": terp * 0.5,
                "SO2": so2,
                "DMS": dms,
                "CL2": cl2,
                "HCL": hcl,
                "ECH4": 1.85,
                "GLY": scale_voc * 0.005,
                "MGLY": scale_voc * 0.005,
                "GLYD": scale_voc * 0.005,
                "MEPX": float(10.0 ** rng.uniform(-5.0, -3.2)),
                "FACD": float(10.0 ** rng.uniform(-5.0, -3.2)),
                "AACD": float(10.0 ** rng.uniform(-5.0, -3.5)),
            }
            y0_list.append(np.asarray(model.make_conc(init), dtype=np.float64))
            rki_list.append(
                np.asarray(
                    calc_rconst(
                        model.rtab, T, P, H2O, jnp.asarray(rj), jnp.asarray(het), sw, lsun
                    ),
                    dtype=np.float64,
                )
            )
            temp_list.append(T)
            pres_list.append(P)
            h2o_list.append(H2O)
            rj_list.append(rj)
            het_list.append(het)
            sw_list.append(sw)
            sun_list.append(lsun)

    y0 = np.stack(y0_list)
    rki = np.stack(rki_list)
    if equilibrate:
        step_ros3 = jax.jit(
            jax.vmap(
                lambda y, r: ros3_integrate(
                    model.ktab, y, r, 5.0, config=ROS3Config(), sparse_pattern=model.sparse_lu
                )[0]
            )
        )
        y_eq = jnp.asarray(y0)
        r_j = jnp.asarray(rki)
        for _ in range(3):
            y_eq = step_ros3(y_eq, r_j)
        y0 = np.asarray(y_eq, dtype=np.float64)

    met = (
        np.asarray(temp_list, dtype=np.float64),
        np.asarray(pres_list, dtype=np.float64),
        np.asarray(h2o_list, dtype=np.float64),
        np.stack(rj_list),
        np.stack(het_list),
        np.asarray(sw_list, dtype=np.float64),
        np.asarray(sun_list, dtype=bool),
    )
    return y0, rki, met


# ---------------------------------------------------------------------------
# 1. Mapping and step-schedule tests
# ---------------------------------------------------------------------------
def test_ebi_species_and_reaction_mapping(model: CB6r5Model) -> None:
    """Verify every EBI species maps into cmaq-jax and matches CMAQ Fortran when present."""
    assert model.mech.n_species == N_SPEC == 155
    assert model.mech.n_reactions == N_RXNS == 361
    assert len(EBI_SPECIES_NAMES) == N_SPEC
    assert len(EBI_NAME_TO_JAX_INDEX) == N_SPEC
    assert len(EBISP_INDICES) == N_EBISP == 142
    assert len(RTOL_BY_JAX_INDEX) == N_SPEC

    for sp in EBI_SPECIES_NAMES:
        assert sp in model.mech.species_index
        assert EBI_NAME_TO_JAX_INDEX[sp] == model.mech.species_index[sp]

    group_species = {
        "NO", "NO2", "O3", "O", "O1D",        # HRG1
        "HO2", "OH", "PNA", "HONO",           # HRG2
        "C2O3", "PAN",                        # HRG3
        "NO3", "N2O5",                        # HRG4
    }
    group_indices = {EBI_NAME_TO_JAX_INDEX[s] for s in group_species}
    ebisp_set = set(EBISP_INDICES)
    assert len(group_indices) == 13
    assert group_indices.isdisjoint(ebisp_set)
    assert group_indices | ebisp_set == set(range(N_SPEC))

    if (MECH_FORTRAN_DIR / "RXNS_DATA_MODULE.F90").is_file() and (
        EBI_FORTRAN_DIR / "hrdata_mod.F"
    ).is_file():
        rxns_f = read_rxns_data_module(MECH_FORTRAN_DIR / "RXNS_DATA_MODULE.F90")
        assert rxns_f.nrxns == model.mech.n_reactions
        for k, (rxn, f_lbl) in enumerate(zip(model.mech.reactions, rxns_f.rxlabel)):
            assert rxn.label.strip().upper() == f_lbl.strip().upper(), (
                f"Reaction {k} mismatch: {rxn.label!r} != {f_lbl!r}"
            )
        txt = (EBI_FORTRAN_DIR / "hrdata_mod.F").read_text()
        sp_section = txt.split("c..Species indices", 1)[1]
        ebi_pairs = re.findall(r"INTEGER\s*,\s*PARAMETER\s*::\s*(\w+)\s*=\s*(\d+)", sp_section)
        assert len(ebi_pairs) == N_SPEC
        for sp_name, idx_str in ebi_pairs:
            assert sp_name.upper() == EBI_SPECIES_NAMES[int(idx_str) - 1]


@pytest.mark.parametrize(
    "dt_sec, expected_n, expected_step_min",
    [
        (30, 2, 0.25),
        (60, 2, 0.5),
        (150, 2, 1.25),
        (180, 2, 1.5),
        (300, 2, 2.5),
        (360, 3, 2.0),
        (900, 6, 2.5),
    ],
)
def test_ebi_step_schedule_matches_hrdriver(
    dt_sec: int, expected_n: int, expected_step_min: float
) -> None:
    """Verify (N_EBI_STEPS, EBI_TMSTEP) matches hrdriver.F L295-310."""
    n_steps, step_min = compute_ebi_step_schedule(dt_sec / 60.0)
    assert int(n_steps) == expected_n
    assert float(step_min) == pytest.approx(expected_step_min, rel=1e-14, abs=0.0)


# ---------------------------------------------------------------------------
# 2. Solver parity against CMAQ v6.0 Fortran harness (240 cells + optional 12SE1)
# ---------------------------------------------------------------------------
def test_ebi_fortran_parity_240_cells(model: CB6r5Model) -> None:
    """Verify <1e-10 relative agreement and exact iteration parity on 240 diverse cells."""
    y0, rki, met = _build_240_cell_suite(model, equilibrate=True)
    yc_f, it_f, _sub_f, tot_f = _run_fortran_ebi(y0, rki, itmstep=300, track_time=True)

    # Also verify chem_step(..., solver="ebi") matches ebi_integrate identically
    run_ebi = jax.jit(jax.vmap(lambda y, r: ebi_integrate(y, r, 5.0, return_diagnostics=True)))
    yc_j, diag_j = run_ebi(jnp.asarray(y0), jnp.asarray(rki))
    yc_j_np = np.asarray(yc_j)

    run_chem_step = jax.jit(
        jax.vmap(
            lambda c, t, p, w, j, h, sw, sun: chem_step(
                model.rtab, model.ktab, c, t, p, w, j, h, sw, sun, 5.0, solver="ebi"
            )
        )
    )
    yc_cs = np.asarray(
        run_chem_step(
            jnp.asarray(y0),
            *(jnp.asarray(x) for x in met),
        )
    )
    np.testing.assert_allclose(yc_cs, yc_j_np, rtol=1e-13, atol=0.0)

    rel = np.abs(yc_j_np - yc_f) / np.maximum(np.abs(yc_f), 1.0e-30)
    assert float(np.max(rel)) < 1.0e-10, (
        f"Max rel diff {float(np.max(rel)):.3e} at species "
        f"{model.mech.species[int(np.argmax(np.max(rel, axis=0)))]}"
    )
    np.testing.assert_array_equal(np.asarray(diag_j.n_iter), it_f)
    np.testing.assert_allclose(np.asarray(diag_j.total_integrated_min), tot_f, rtol=1e-13, atol=0.0)
    assert not bool(np.any(np.asarray(diag_j.failed)))


def test_ebi_fortran_parity_real_12se1_bundle(model: CB6r5Model) -> None:
    """Sample >=200 cells (day/night, surface/aloft, cloudy/clear) from real 12SE1 bundle when present."""
    init_path = BUNDLE_12SE1 / "init_state.npz"
    if not init_path.is_file():
        pytest.skip("Local 12SE1 bundle not present")
    _ensure_ebi_harness()

    from cmaq_jax.io_cmaq import HourlyBundleLoader, load_init_state_bundle

    st_raw = load_init_state_bundle(init_path)
    st0 = st_raw[0] if isinstance(st_raw, tuple) else st_raw
    loader = HourlyBundleLoader(BUNDLE_12SE1, n_spc=model.mech.n_species, prefetch=False)

    # Sample day (hour 16) and night (hour 4) across surface/aloft and cloudy/clear cells
    y0_cells, rki_cells = [], []
    rng = np.random.default_rng(12345)
    for hr in (4, 16):
        hr_path = BUNDLE_12SE1 / "hourly" / f"hour_{hr:04d}.npz"
        if not hr_path.is_file():
            pytest.skip(f"Missing {hr_path}")
        met_h = loader.load_hour(hr)
        if met_h.rj is None:
            pytest.skip("Bundle hour does not contain precomputed rj")
        nz, ny, nx, _ = st0.conc.shape
        conc_np = np.asarray(st0.conc, dtype=np.float64)
        temp_np = np.asarray(met_h.temp, dtype=np.float64)
        pres_np = np.asarray(met_h.pres, dtype=np.float64)
        h2o_np = np.asarray(met_h.h2o, dtype=np.float64)
        rj_np = np.asarray(met_h.rj, dtype=np.float64)
        het_np = np.asarray(met_h.het, dtype=np.float64)
        sw_np = np.asarray(met_h.seawater, dtype=np.float64)
        sun_np = np.asarray(met_h.lsunlight, dtype=bool)
        for z_vals in ([0, 1], [nz // 2, nz - 2]):
            for _ in range(55):
                z = int(rng.choice(z_vals))
                y = int(rng.integers(0, ny))
                x = int(rng.integers(0, nx))
                y0_cells.append(conc_np[z, y, x])
                rki_cells.append(
                    np.asarray(
                        calc_rconst(
                            model.rtab,
                            temp_np[z, y, x],
                            pres_np[z, y, x],
                            h2o_np[z, y, x],
                            jnp.asarray(rj_np[z, y, x]),
                            jnp.asarray(het_np[z, y, x]),
                            sw_np[z, y, x],
                            bool(sun_np[z, y, x]),
                        ),
                        dtype=np.float64,
                    )
                )

    Y0 = np.stack(y0_cells)
    RKI = np.stack(rki_cells)
    assert len(Y0) >= 200
    yc_f, it_f, _, _ = _run_fortran_ebi(Y0, RKI, itmstep=300, track_time=True)
    yc_j, diag_j = jax.jit(
        jax.vmap(lambda y, r: ebi_integrate(y, r, 5.0, return_diagnostics=True))
    )(jnp.asarray(Y0), jnp.asarray(RKI))
    yc_j_np = np.asarray(yc_j)
    no_halve = np.asarray(diag_j.max_nbkups) == 0
    if np.any(no_halve):
        rel = np.abs(yc_j_np[no_halve] - yc_f[no_halve]) / np.maximum(
            np.abs(yc_f[no_halve]), 1.0e-30
        )
        assert float(np.max(rel)) < 1.0e-10
    np.testing.assert_array_equal(np.asarray(diag_j.n_iter), it_f)


# ---------------------------------------------------------------------------
# 3. CMAQ hrsolver.F L243/L404-410 second-substep failure quirk check
# ---------------------------------------------------------------------------
def test_ebi_second_substep_failure_quirk_matches_fortran(model: CB6r5Model) -> None:
    """Confirm both JAX and CMAQ Fortran integrate 6.875 min (+1.875 extra min) on 2nd-substep failure."""
    rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    rki = np.asarray(
        calc_rconst(model.rtab, 305.0, 1.0, 20000.0, rj, het, 0.0, True), dtype=np.float64
    )
    y0 = np.asarray(
        model.make_conc(
            {
                "NO": 10.0,
                "NO2": 5.0,
                "O3": 50.0,
                "OLE": 10.0,
                "ISOP": 10.0,
                "PAR": 2.0,
                "FORM": 1.0,
                "SO2": 50.0,
            }
        ),
        dtype=np.float64,
    )

    yc_j, diag_j = jax.jit(lambda y, r: ebi_integrate(y, r, 5.0, return_diagnostics=True))(
        jnp.asarray(y0), jnp.asarray(rki)
    )
    assert not bool(diag_j.failed)
    assert int(diag_j.max_nbkups) == 3
    assert float(diag_j.extra_min) == pytest.approx(1.875, rel=0.0, abs=1e-12)
    assert float(diag_j.total_integrated_min) == pytest.approx(6.875, rel=0.0, abs=1e-12)

    yc_f, it_f, _sub_f, tot_f = _run_fortran_ebi(y0[None, :], rki[None, :], itmstep=300, track_time=True)
    assert float(tot_f[0]) == pytest.approx(6.875, rel=0.0, abs=1e-12)
    assert int(diag_j.n_iter) == int(it_f[0])
    rel = np.abs(np.asarray(yc_j) - yc_f[0]) / np.maximum(np.abs(yc_f[0]), 1.0e-30)
    assert float(np.max(rel)) < 1.0e-10


# ---------------------------------------------------------------------------
# 4. Fatal failure handling (DTC <= DTMIN)
# ---------------------------------------------------------------------------
def test_ebi_fatal_failure_returns_last_converged_and_sets_failed(model: CB6r5Model) -> None:
    """When halving hits DTC <= DTMIN, EBI records failed=True and returns last converged YC."""
    rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    rki = np.array(
        calc_rconst(model.rtab, 298.15, 1.0, 15000.0, rj, het, 0.0, True),
        dtype=np.float64,
        copy=True,
    )
    # Blow up reaction 52 (SO2 + OH -> SULF + HO2 + SULRXN) so SULF exceeds MAXPRED=1e3
    # on iteration 1 while DTC = 5e-9 <= DTMIN = 1e-8 min.
    rki[51] = 1.0e20
    y0 = np.asarray(model.make_conc({"SO2": 1.0, "OH": 1.0, "O3": 0.05, "NO2": 0.01}), dtype=np.float64)

    yc_out, diag = jax.jit(lambda y, r: ebi_integrate(y, r, 1.0e-8, return_diagnostics=True))(
        jnp.asarray(y0), jnp.asarray(rki)
    )
    assert bool(diag.failed)
    assert int(diag.max_nbkups) == 1
    assert np.all(np.isfinite(np.asarray(yc_out)))
    np.testing.assert_allclose(np.asarray(yc_out), np.maximum(y0, 1.0e-30), rtol=0.0, atol=0.0)


def test_ebi_mixed_normal_quirk_stiff_vmap_no_ghost_iterations(model: CB6r5Model) -> None:
    """Verify mixed normal/quirk/stiff vmap uses a single flat while_loop with exact single-cell parity."""
    import time

    rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    het_o3_idx = next(i for i, r in enumerate(model.mech.reactions) if r.label == "HET_SO2_O3")

    y_norm = np.asarray(
        model.make_conc(
            {"O3": 0.04, "NO": 0.02, "NO2": 0.02, "CO": 0.5, "ISOP": 0.002, "PAR": 0.1, "FORM": 0.005}
        ),
        dtype=np.float64,
    )
    r_norm = np.asarray(
        calc_rconst(model.rtab, 298.15, 1.0, 15000.0, rj, het, 0.0, True), dtype=np.float64
    )
    y_slow = np.asarray(
        model.make_conc(
            {"O3": 0.10, "NO": 0.2, "NO2": 0.2, "CO": 2.0, "ISOP": 0.05, "OLE": 0.05, "PAR": 1.0, "FORM": 0.05}
        ),
        dtype=np.float64,
    )
    y_quirk = np.asarray(
        model.make_conc(
            {"NO": 10.0, "NO2": 5.0, "O3": 50.0, "OLE": 10.0, "ISOP": 10.0, "PAR": 2.0, "FORM": 1.0, "SO2": 50.0}
        ),
        dtype=np.float64,
    )
    r_quirk = np.asarray(
        calc_rconst(model.rtab, 305.0, 1.0, 20000.0, rj, het, 0.0, True), dtype=np.float64
    )
    y_stiff = np.asarray(
        model.make_conc({"O3": 0.050, "NO2": 0.010, "NO": 0.002, "SO2": 1.0e-5}),
        dtype=np.float64,
    )
    r_stiff = np.array(
        calc_rconst(model.rtab, 298.15, 1.0, 15000.0, rj, het, 0.0, True),
        dtype=np.float64,
        copy=True,
    )
    r_stiff[het_o3_idx] = 4.0e12

    ys = [y_norm, y_slow, y_quirk, y_stiff]
    rs = [r_norm, r_norm, r_quirk, r_stiff]
    Y = jnp.asarray(np.stack(ys))
    R = jnp.asarray(np.stack(rs))

    fn_single = jax.jit(lambda y, r: ebi_integrate(y, r, 5.0, return_diagnostics=True))
    fn_batch = jax.jit(jax.vmap(lambda y, r: ebi_integrate(y, r, 5.0, return_diagnostics=True)))

    # Structural regression check: a single flat while_loop prevents nested-loop ghost iterations.
    hlo_text = fn_batch.lower(Y, R).as_text()
    assert hlo_text.count("while(") == 1, f"Expected 1 flat while_loop in HLO, got {hlo_text.count('while(')}"

    # Reference single-cell runs
    ref_y, ref_it, ref_bk, ref_fail, ref_ex, ref_tot = [], [], [], [], [], []
    t_stiff_alone = 0.0
    for idx, (y_i, r_i) in enumerate(zip(ys, rs)):
        t0 = time.perf_counter()
        yc_i, d_i = fn_single(jnp.asarray(y_i), jnp.asarray(r_i))
        jax.block_until_ready(yc_i)
        elapsed_i = time.perf_counter() - t0
        if idx == 3:
            t_stiff_alone = elapsed_i
        ref_y.append(np.asarray(yc_i))
        ref_it.append(int(d_i.n_iter))
        ref_bk.append(int(d_i.max_nbkups))
        ref_fail.append(bool(d_i.failed))
        ref_ex.append(float(d_i.extra_min))
        ref_tot.append(float(d_i.total_integrated_min))

    # Warmup compile + timed mixed batch
    yb, db = fn_batch(Y, R)
    jax.block_until_ready(yb)
    t0 = time.perf_counter()
    yb, db = fn_batch(Y, R)
    jax.block_until_ready(yb)
    t_batch = time.perf_counter() - t0

    np.testing.assert_allclose(np.asarray(yb), np.stack(ref_y), rtol=1e-13, atol=0.0)
    np.testing.assert_array_equal(np.asarray(db.n_iter), np.asarray(ref_it, dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(db.max_nbkups), np.asarray(ref_bk, dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(db.failed), np.asarray(ref_fail, dtype=bool))
    np.testing.assert_allclose(np.asarray(db.extra_min), np.asarray(ref_ex), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(db.total_integrated_min), np.asarray(ref_tot), rtol=0.0, atol=1e-12
    )
    # Guard against multiplicative ghost-iteration slowdown (nested loops took ~2.4s vs ~0.05s flat)
    assert t_batch < max(15.0 * t_stiff_alone, 0.5), (
        f"Mixed vmap batch too slow: t_batch={t_batch:.3f}s vs t_stiff_alone={t_stiff_alone:.3f}s"
    )


# ---------------------------------------------------------------------------
# 5. EBI vs ROS3 comparison in cmaq-jax
# ---------------------------------------------------------------------------
def test_ebi_vs_ros3_equilibrated_240_cells(model: CB6r5Model) -> None:
    """Compare cmaq-jax EBI vs ROS3 on 240 equilibrated cells across all 8 strata."""
    y0, rki, _ = _build_240_cell_suite(model, equilibrate=True)
    yc_ebi = np.asarray(
        jax.jit(jax.vmap(lambda y, r: ebi_integrate(y, r, 5.0)[0]))(
            jnp.asarray(y0), jnp.asarray(rki)
        )
    )
    yc_ros3 = np.asarray(
        jax.jit(
            jax.vmap(
                lambda y, r: ros3_integrate(
                    model.ktab, y, r, 5.0, config=ROS3Config(), sparse_pattern=model.sparse_lu
                )[0]
            )
        )(jnp.asarray(y0), jnp.asarray(rki))
    )

    for sp, tol_median in (
        ("O3", 1.0e-4),
        ("NO2", 1.0e-3),
        ("H2O2", 1.0e-4),
        ("HNO3", 5.0e-4),
        ("PAN", 5.0e-4),
        ("FORM", 1.0e-3),
        ("PAR", 5.0e-4),
        ("SO2", 1.0e-4),
        ("CO", 1.0e-4),
    ):
        idx = model.mech.species_index[sp]
        rel = np.abs(yc_ebi[:, idx] - yc_ros3[:, idx]) / np.maximum(np.abs(yc_ros3[:, idx]), 1.0e-30)
        assert float(np.median(rel)) < tol_median, f"{sp} median_rel={float(np.median(rel)):.3e}"


# ---------------------------------------------------------------------------
# 6. 3D driver integration & sensitivity / checkpoint guards (§5)
# ---------------------------------------------------------------------------
def test_chem_3d_step_and_run_3d_hour_ebi(model: CB6r5Model) -> None:
    """Verify chem_3d_step (with chunk tail padding) and run_3d_hour run cleanly with EBI."""
    nz, ny, nx = 2, 2, 3
    n_spc = model.mech.n_species
    y_cell = np.asarray(
        model.make_conc({"O3": 0.04, "NO": 0.01, "NO2": 0.015, "CO": 0.3, "PAR": 0.05}),
        dtype=np.float64,
    )
    conc = jnp.broadcast_to(jnp.asarray(y_cell)[None, None, None, :], (nz, ny, nx, n_spc))
    rj_1d = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    rj = jnp.broadcast_to(rj_1d[None, None, None, :], (nz, ny, nx, rj_1d.shape[0]))
    het = jnp.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=jnp.float64)
    ones = jnp.ones((nz, ny, nx), dtype=jnp.float64)
    zeros = jnp.zeros((nz, ny, nx), dtype=jnp.float64)
    z2 = jnp.zeros((ny, nx), dtype=jnp.float64)
    met = Met3D(
        temp=298.15 * ones,
        pres=1.0 * ones,
        h2o=15000.0 * ones,
        rj=rj,
        het=het,
        seawater=zeros,
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        rhoj=ones,
        kz=jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=jnp.zeros((nz, ny, nx, n_spc), dtype=jnp.float64),
        bcon=None,
        airdens=jnp.full((nz, ny, nx), 1.18, dtype=jnp.float64),
        pbl=jnp.full((ny, nx), 500.0, dtype=jnp.float64),
        hol=z2,
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        zf=jnp.broadcast_to(jnp.array([100.0, 200.0])[:, None, None], (nz, ny, nx)),
        zh=jnp.broadcast_to(jnp.array([50.0, 150.0])[:, None, None], (nz, ny, nx)),
    )

    # chunk_size=5 does not divide 12 cells -> exercises tail-padding valid_mask for EBIStepDiagnostics
    c_no_chunk, d_no_chunk = chem_3d_step(
        model.rtab, model.ktab, conc, met, 300.0,
        chem_solver="ebi", chunk_size=None, return_diagnostics=True,
    )
    c_chunk, d_chunk = chem_3d_step(
        model.rtab, model.ktab, conc, met, 300.0,
        chem_solver="ebi", chunk_size=5, return_diagnostics=True,
    )
    assert isinstance(d_no_chunk, EBIStepDiagnostics)
    assert isinstance(d_chunk, EBIStepDiagnostics)
    np.testing.assert_allclose(np.asarray(c_chunk), np.asarray(c_no_chunk), rtol=1e-14, atol=0.0)
    assert int(d_chunk.total_iterations) == int(d_no_chunk.total_iterations)
    assert int(d_chunk.failed_cells) == 0

    grid = Grid3D(dx1=12000.0, dx2=12000.0, x3face=jnp.array([0.0, 0.5, 1.0]))
    st0 = State3D(
        conc=conc,
        ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        xy_first=jnp.ones((nz,), dtype=jnp.bool_),
    )
    hr_out = jax.jit(
        lambda s, m: run_3d_hour(
            model.rtab,
            model.ktab,
            s,
            m,
            grid,
            n_steps=2,
            dt_sec=300.0,
            chem_solver="ebi",
            chem_chunk_size=5,
            chem_checkpoint_chunks=True,
            checkpoint_operators=True,
            return_ros3_diagnostics=True,
        )
    )(st0, met)
    assert hr_out.ros3_diag is None
    assert isinstance(hr_out.ebi_diag, EBIStepDiagnostics)
    assert int(hr_out.ebi_diag.total_iterations) > 0
    assert int(hr_out.ebi_diag.failed_cells) == 0


def test_ebi_guards_and_checkpoint_isolation(tmp_path: Path) -> None:
    """Verify §5 guards: sensitivity rejection, verify script rejection, checkpoint isolation, summary."""
    cli_test = _load_script("tests/test_12se1_cli.py", "test_12se1_cli_ebi")
    prep_mod = _load_script("scripts/preprocess_12se1.py", "preprocess_12se1_ebi")
    runner_mod = _load_script("scripts/run_12se1_gpu.py", "run_12se1_gpu_ebi")
    verify_mod = _load_script("scripts/verify_12se1_sensitivities.py", "verify_12se1_ebi")

    # 1. verify_12se1_sensitivities.py must reject chem_solver: ebi
    bad_verify_cfg = tmp_path / "verify_ebi.yaml"
    bad_verify_cfg.write_text(
        "verify:\n  bundle_dir: /tmp/unused\n  output_dir: /tmp/unused\n  chem_solver: ebi\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chem_solver"):
        verify_mod.main([str(bad_verify_cfg)])

    # 2. Build tiny synthetic 12SE1 bundle
    raw_dir = cli_test._build_epa_layout_mini_12se1(tmp_path / "raw")
    bundle_dir = tmp_path / "bundle"
    prep_cfg = tmp_path / "prep.json"
    prep_cfg.write_text(
        json.dumps(
            {
                **cli_test.LEGACY_PRE_PHYSICS,
                "input_dir": str(raw_dir),
                "output_dir": str(bundle_dir),
                "dates": "2022-07-01",
                "hours": 2,
                "disable_cldproc": True,
            }
        ),
        encoding="utf-8",
    )
    prep_mod.main([str(prep_cfg)])

    base_run = {
        "bundle_dir": str(bundle_dir),
        "start_hour": 0,
        "hours": 1,
        "steps_per_hour": 1,
        "dt_sec": 300.0,
        "disable_aero": True,
        "disable_cldproc": True,
        "no_prefetch": True,
        "no_checkpoint_chunks": True,
        "no_checkpoint_operators": True,
        "vdiff_n_substeps": 2,
        "hadv_n_substeps": 1,
        "hdiff_n_substeps": 1,
    }

    # 3. EBI rejected in all sensitivity modes (adjoint, hvp, ddm, hddm)
    for bad_mode in ("adjoint", "hvp", "ddm", "hddm"):
        cfg = tmp_path / f"run_{bad_mode}_ebi.json"
        cfg.write_text(
            json.dumps(
                {
                    **base_run,
                    "output_dir": str(tmp_path / f"out_{bad_mode}"),
                    "mode": bad_mode,
                    "chem_solver": "ebi",
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="forward-only"):
            runner_mod.main([str(cfg)])

    # 4. EBI forward run saves checkpoint_meta.json with chem_solver="ebi" and clean run_summary.json
    fwd_out = tmp_path / "out_fwd_ebi"
    fwd_ckpt = tmp_path / "ckpt_fwd_ebi"
    fwd_cfg = tmp_path / "run_fwd_ebi.json"
    fwd_cfg.write_text(
        json.dumps(
            {
                **base_run,
                "output_dir": str(fwd_out),
                "mode": "forward",
                "chem_solver": "ebi",
                "save_forward_checkpoints": str(fwd_ckpt),
            }
        ),
        encoding="utf-8",
    )
    runner_mod.main([str(fwd_cfg)])

    meta = json.loads((fwd_ckpt / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert meta["chem_solver"] == "ebi"

    summary = json.loads((fwd_out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["chem_solver"] == "ebi"
    assert summary["ros3_unfinished_cells_total"] is None
    assert summary["ros3_max_shortfall_s"] is None
    assert summary["ros3_max_steps_used"] is None
    assert summary["ros3_diag_coverage"] is None
    assert summary["ebi_total_iterations"] > 0
    assert summary["ebi_failed_cells_total"] == 0
    assert summary["ebi_diag_coverage"] == "1/1 hours"

    # 5. ROS3 adjoint must reject reusing EBI forward checkpoints
    adj_cfg = tmp_path / "run_adj_reuse_ebi.json"
    adj_cfg.write_text(
        json.dumps(
            {
                **base_run,
                "output_dir": str(tmp_path / "out_adj_reuse"),
                "mode": "adjoint",
                "chem_solver": "ros3",
                "reuse_forward_dir": str(fwd_ckpt),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="chem_solver"):
        runner_mod.main([str(adj_cfg)])

    # 6. Guardrail fail_on_ros3_unfinished stops on EBI convergence failures
    with pytest.raises(RuntimeError, match="EBI failed convergence"):
        runner_mod._check_ebi_failed_guard(
            fail_on_unfinished=True, failed_cells=3, mode="forward"
        )
