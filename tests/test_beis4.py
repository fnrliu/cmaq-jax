"""Fortran-parity, AD-gradient, and physics-invariant tests for BEIS4 biogenic emissions."""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.beis4 import (
    HR2SEC,
    N_BEIS4_BVOC,
    beis4_compute_bvoc,
    beis4_speciated_emissions,
    compute_fseas,
    fertilizer_adj,
    growseason_day,
    hrno_compute_no,
    hrno_precip_adj,
    hrno_step,
    init_soil_no_state,
    ioapi_to_epoch_sec,
    load_beis4_table,
    soil_wsat_from_sltyp,
    veg_adj,
)
from cmaq_jax.box import CB6r5Model

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_BIN = REPO_ROOT / "reference" / "fortran_beis4" / "build" / "eval_beis4"
FORTRAN_HRNO_BIN = REPO_ROOT / "reference" / "fortran_hrno" / "build" / "eval_hrno"


def _run_fortran_beis4(cases: list[dict], semis: np.ndarray) -> np.ndarray:
    if not FORTRAN_BIN.exists():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_BIN}")
    lines = [str(len(cases))]
    for i, c in enumerate(cases):
        met_vals = [
            c["temp2"], c["tempg"], c["q2"], c["rh2"], c["prsfc"],
            c["rgrnd"], c["coszen"], c["ustar"], c["ra"], c["rs"], c["lai"],
        ]
        lines.append(" ".join(f"{v:.16e}" for v in met_vals))
        lines.append(" ".join(f"{v:.16e}" for v in semis[i]))
    proc = subprocess.run(
        [str(FORTRAN_BIN)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    rows = [
        [float(tok) for tok in line.split()]
        for line in proc.stdout.strip().splitlines()
        if line.strip()
    ]
    return np.asarray(rows, dtype=np.float64)


def _diverse_beis4_cases() -> list[dict[str, float]]:
    """5 atmospheric regimes covering clear sun, cloudy, low-LAI, hot (>315 K cap), and night."""
    return [
        # 0: Bright summer afternoon, lush deciduous forest (LAI=4.8, RATIO > 0.89)
        dict(
            temp2=304.0, tempg=307.0, q2=0.015, rh2=55.0, prsfc=101000.0,
            rgrnd=880.0, coszen=0.88, ustar=0.45, ra=32.0, rs=110.0, lai=4.8,
        ),
        # 1: Partly cloudy mid-morning (0.21 < RATIO < 0.89, LAI=2.1)
        dict(
            temp2=294.5, tempg=295.5, q2=0.012, rh2=72.0, prsfc=100400.0,
            rgrnd=320.0, coszen=0.55, ustar=0.35, ra=45.0, rs=180.0, lai=2.1,
        ),
        # 2: Low-LAI sparse scrub (LAI=0.06 <= 0.1 branch in CLNEW_SUB)
        dict(
            temp2=299.0, tempg=302.0, q2=0.009, rh2=42.0, prsfc=99200.0,
            rgrnd=620.0, coszen=0.72, ustar=0.40, ra=38.0, rs=250.0, lai=0.06,
        ),
        # 3: Very hot heatwave triggering 315 K monoterpene/OVOC cap
        dict(
            temp2=313.5, tempg=318.0, q2=0.014, rh2=30.0, prsfc=100800.0,
            rgrnd=950.0, coszen=0.92, ustar=0.50, ra=28.0, rs=300.0, lai=3.6,
        ),
        # 4: Nighttime (rgrnd=0, coszen=-0.3 -> zero ISOP/MBO/METH, nonzero dark terpenes)
        dict(
            temp2=291.0, tempg=289.5, q2=0.011, rh2=85.0, prsfc=101300.0,
            rgrnd=0.0, coszen=-0.30, ustar=0.22, ra=75.0, rs=5000.0, lai=4.0,
        ),
    ]


def test_beis4_fortran_parity() -> None:
    """Verify exact float64 parity against untouched CMAQ v6.0 beis.F + getparb.f."""
    cases = _diverse_beis4_cases()
    rng = np.random.default_rng(42)
    semis = rng.uniform(50.0, 2500.0, size=(len(cases), N_BEIS4_BVOC))
    arr = lambda k: jnp.array([c[k] for c in cases], dtype=jnp.float64)

    bipol_jax = np.asarray(
        beis4_compute_bvoc(
            jnp.asarray(semis),
            temp2=arr("temp2"),
            tempg=arr("tempg"),
            q2=arr("q2"),
            rh2=arr("rh2"),
            prsfc=arr("prsfc"),
            rgrnd=arr("rgrnd"),
            coszen=arr("coszen"),
            ustar=arr("ustar"),
            ra=arr("ra"),
            rs=arr("rs"),
            lai=arr("lai"),
        )
    )
    bipol_fort = _run_fortran_beis4(cases, semis)

    rel_err = np.max(np.abs(bipol_jax - bipol_fort) / np.maximum(np.abs(bipol_fort), 1.0e-30))
    assert rel_err < 1.0e-11, f"BEIS4 max rel err vs Fortran: {rel_err:.3e}"


def test_beis4_speciation_grad_and_invariants() -> None:
    """Verify CB6r5 speciation, jax.grad vs finite differences, and physics invariants."""
    model = CB6r5Model.from_def()
    table = load_beis4_table(model.mech)
    cases = _diverse_beis4_cases()
    rng = np.random.default_rng(7)
    avgemis_s = jnp.asarray(rng.uniform(100.0, 2000.0, size=(len(cases), N_BEIS4_BVOC)))
    avgemis_w = 0.25 * avgemis_s
    soit2 = jnp.array([296.0, 286.0, 292.0, 298.0, 280.0], dtype=jnp.float64)
    arr = lambda k: jnp.array([c[k] for c in cases], dtype=jnp.float64)

    def loss_fn(temp2, rgrnd, lai, coszen, soit2_in):
        emis = beis4_speciated_emissions(
            table,
            avgemis_s=avgemis_s,
            avgemis_w=avgemis_w,
            soit2=soit2_in,
            temp2=temp2,
            tempg=arr("tempg"),
            q2=arr("q2"),
            rh2=arr("rh2"),
            prsfc=arr("prsfc"),
            rgrnd=rgrnd,
            coszen=coszen,
            ustar=arr("ustar"),
            ra=arr("ra"),
            rs=arr("rs"),
            lai=lai,
        )
        return jnp.sum(emis)

    inputs = (arr("temp2"), arr("rgrnd"), arr("lai"), arr("coszen"), soit2)
    grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4))(*inputs)
    for k, g in enumerate(grads):
        assert np.all(np.isfinite(np.asarray(g))), f"Non-finite gradient at arg {k}"

    # Finite-difference checks on smooth interior cells (0: bright forest, 1: cloudy + mid-FSEAS)
    checks = [
        (0, 0, 1.0e-4, "temp2[0]"),
        (0, 1, 1.0e-4, "temp2[1]"),
        (1, 0, 1.0e-3, "rgrnd[0]"),
        (1, 1, 1.0e-3, "rgrnd[1]"),
        (2, 0, 1.0e-4, "lai[0]"),
        (3, 1, 1.0e-5, "coszen[1]"),
        (4, 1, 1.0e-4, "soit2[1]"),
    ]
    for arg_i, cell_i, eps, label in checks:
        xp = inputs[arg_i].at[cell_i].add(eps)
        xm = inputs[arg_i].at[cell_i].add(-eps)
        ap = list(inputs); ap[arg_i] = xp
        am = list(inputs); am[arg_i] = xm
        fd = float((loss_fn(*ap) - loss_fn(*am)) / (2.0 * eps))
        ad = float(grads[arg_i][cell_i])
        np.testing.assert_allclose(ad, fd, rtol=1.0e-5, atol=1.0e-10, err_msg=f"Grad mismatch {label}")

    # Physics invariants
    emis = np.asarray(
        beis4_speciated_emissions(
            table,
            avgemis_s=avgemis_s,
            avgemis_w=avgemis_w,
            soit2=soit2,
            temp2=arr("temp2"),
            tempg=arr("tempg"),
            q2=arr("q2"),
            rh2=arr("rh2"),
            prsfc=arr("prsfc"),
            rgrnd=arr("rgrnd"),
            coszen=arr("coszen"),
            ustar=arr("ustar"),
            ra=arr("ra"),
            rs=arr("rs"),
            lai=arr("lai"),
        )
    )
    assert np.all(np.isfinite(emis)) and np.all(emis >= 0.0)

    idx = {s: i for i, s in enumerate(model.mech.species)}
    # Nighttime (cell 4): ISOP == 0, TERP > 0 (temperature-driven dark monoterpenes)
    assert emis[4, idx["ISOP"]] == 0.0
    assert emis[4, idx["TERP"]] > 0.0
    # Daytime forest (cell 0): strong ISOP, TERP, APIN, SESQ, MEOH
    for spc in ("ISOP", "TERP", "APIN", "SESQ", "MEOH"):
        assert emis[0, idx[spc]] > 0.0
    # Soil NO (hrno.F) explicitly omitted -> biogenic NO is identically zero
    assert np.all(emis[:, idx["NO"]] == 0.0)
    # FSEAS bounds
    fseas_np = np.asarray(compute_fseas(soit2))
    assert fseas_np[0] == 1.0 and 0.0 < fseas_np[1] < 1.0 and fseas_np[4] == 0.0


def _run_fortran_hrno(
    *,
    stdate: int,
    sttime: int,
    new_start: bool,
    px_lsm: bool,
    cells: list[dict[str, float | int]],
    init_rain_24h: np.ndarray,
    steps: list[tuple[int, int, list[dict[str, float]]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run untouched CMAQ v6.0 hrno.F harness and return (nopol, ptype, pulse_sec)."""
    if not FORTRAN_HRNO_BIN.exists():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_HRNO_BIN}")
    n_cells = len(cells)
    n_steps = len(steps)
    lines = [f"{n_cells} {n_steps} {stdate} {sttime} {1 if new_start else 0} {1 if px_lsm else 0}"]
    for i, c in enumerate(cells):
        lines.append(
            f"{c['growagno']:.16e} {c['ngrowagno']:.16e} {c['nonagno']:.16e} "
            f"{int(c['sltyp'])} {c['wsat']:.16e} "
            f"{int(c.get('ptype', 0))} {int(c.get('pulsedate', 0))} {int(c.get('pulsetime', 0))}"
        )
        lines.append(" ".join(f"{v:.16e}" for v in init_rain_24h[:, i]))
    for jdate, jtime, met_list in steps:
        lines.append(f"{jdate} {jtime}")
        for m in met_list:
            lines.append(
                f"{m['temp2']:.16e} {m['soit1']:.16e} {m['soim1']:.16e} "
                f"{m['rn']:.16e} {m['rc']:.16e}"
            )
    proc = subprocess.run(
        [str(FORTRAN_HRNO_BIN)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == n_steps * n_cells
    nopol = np.zeros((n_steps, n_cells), dtype=np.float64)
    ptype = np.zeros((n_steps, n_cells), dtype=np.int32)
    pulse_sec = np.zeros((n_steps, n_cells), dtype=np.int64)
    idx = 0
    for s in range(n_steps):
        for i in range(n_cells):
            toks = out_lines[idx].split()
            nopol[s, i] = float(toks[0])
            ptype[s, i] = int(toks[1])
            pulse_sec[s, i] = ioapi_to_epoch_sec(int(toks[2]), int(toks[3]))
            idx += 1
    return nopol, ptype, pulse_sec


def _diverse_hrno_cells() -> list[dict[str, float | int]]:
    """8 soil/landcover cells: dry/wet/hot/saturated crop, forest, frozen, ocean, cold grass."""
    return [
        # 0: Warm dry agricultural crop (loam, SLTYP=6)
        dict(growagno=4200.0, ngrowagno=1100.0, nonagno=350.0, sltyp=6, wsat=0.451),
        # 1: Cool wet crop (silt loam, SLTYP=4 -> TSOI <= 10 C linear wet branch)
        dict(growagno=3100.0, ngrowagno=900.0, nonagno=250.0, sltyp=4, wsat=0.485),
        # 2: Hot crop above 303.16 K / 303 K clamps (sandy loam, SLTYP=3)
        dict(growagno=5000.0, ngrowagno=1500.0, nonagno=400.0, sltyp=3, wsat=0.435),
        # 3: Saturated crop (SOIM1 >= 0.95 * WSAT -> FAC2=0, falls back to FAC3 + FAC4)
        dict(growagno=3800.0, ngrowagno=1200.0, nonagno=600.0, sltyp=12, wsat=0.482),
        # 4: Forest / non-agricultural dominated (GROWAGNO=0, NONAGNO>0)
        dict(growagno=0.0, ngrowagno=0.0, nonagno=2100.0, sltyp=7, wsat=0.420),
        # 5: Frozen soil (SOIT1 <= 273.16 K -> TSOI=0 -> NOPOL=0 in growing season)
        dict(growagno=2500.0, ngrowagno=800.0, nonagno=500.0, sltyp=4, wsat=0.485),
        # 6: Ocean / water (SLTYP=14 -> LSM_WATER -> TSOI=0 -> NOPOL=0 even with nonzero factors)
        dict(growagno=1000.0, ngrowagno=500.0, nonagno=500.0, sltyp=14, wsat=1.0),
        # 7: Cold air (< 268.869 K -> CFNOGRASS=0) over unfrozen warm soil
        dict(growagno=2800.0, ngrowagno=900.0, nonagno=700.0, sltyp=2, wsat=0.410),
    ]


def test_hrno_fortran_parity() -> None:
    """Verify <1e-11 float64 parity against untouched CMAQ v6.0 hrno.F across all regimes."""
    cells = _diverse_hrno_cells()
    n_cells = len(cells)
    grow = jnp.array([c["growagno"] for c in cells], dtype=jnp.float64)
    ngrow = jnp.array([c["ngrowagno"] for c in cells], dtype=jnp.float64)
    nonag = jnp.array([c["nonagno"] for c in cells], dtype=jnp.float64)
    sltyp = jnp.array([c["sltyp"] for c in cells], dtype=jnp.float64)
    wsat = jnp.array([c["wsat"] for c in cells], dtype=jnp.float64)

    def _base_met(rain_rn: list[float], rain_rc: list[float]) -> list[dict[str, float]]:
        specs = [
            (300.5, 301.2, 0.08),   # 0: warm dry crop
            (284.0, 279.5, 0.36),   # 1: cool wet crop (TSOI = 6.34 C <= 10 C)
            (309.0, 308.5, 0.22),   # 2: hot > 303.16 K cap
            (298.0, 297.0, 0.470),  # 3: saturated (0.470 >= 0.95 * 0.482 = 0.4579)
            (296.0, 294.5, 0.20),   # 4: forest
            (280.0, 271.0, 0.25),   # 5: frozen soil
            (299.0, 299.0, 1.00),   # 6: ocean
            (267.0, 286.0, 0.15),   # 7: cold air (< 268.869 K), unfrozen soil
        ]
        return [
            dict(temp2=t2, soit1=ts, soim1=sm, rn=rain_rn[i], rc=rain_rc[i])
            for i, (t2, ts, sm) in enumerate(specs)
        ]

    # Scenario A: Growing season (July 1 2022, gday=92), PX_LSM=True, NEW_START=False,
    # multi-step with pulse initiation (PTYPE 0->1->2->3), decay, and expiration.
    init_rain_a = np.zeros((24, n_cells), dtype=np.float64)
    init_rain_a[0, 0] = 0.25  # triggers PTYPE 1 on cell 0 at step 0
    init_rain_a[0, 1] = 0.80  # triggers PTYPE 2 on cell 1 at step 0
    init_rain_a[0, 2] = 2.00  # triggers PTYPE 3 on cell 2 at step 0
    init_rain_a[0, 3] = 2.50  # cell 3 is saturated -> FAC2=0, PTYPE stays 0

    steps_a = [
        (2022182, 0, _base_met([0.0] * n_cells, [0.0] * n_cells)),
        # Step 1 (+1 hr): pulse decays; cell 0 receives heavy storm -> upgrades PTYPE 1->3
        (2022182, 10000, _base_met([1.4, 0.0, 0.0, 0.0, 0.2, 0.0, 0.5, 0.3], [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        # Step 2 (+2 hr): pulse continues decaying for cells 0,1,2,4,7
        (2022182, 20000, _base_met([0.0] * n_cells, [0.0] * n_cells)),
    ]
    nopol_fa, pt_fa, ps_fa = _run_fortran_hrno(
        stdate=2022182, sttime=0, new_start=False, px_lsm=True,
        cells=cells, init_rain_24h=init_rain_a, steps=steps_a,
    )
    state_a = init_soil_no_state(
        (n_cells,), new_start=False, start_hour=0, rainfall_24h=init_rain_a
    )
    for s, (jd, jt, mlist) in enumerate(steps_a):
        nopol_j, state_a = hrno_step(
            state_a,
            growagno=grow,
            ngrowagno=ngrow,
            nonagno=nonag,
            temp2=jnp.array([m["temp2"] for m in mlist], dtype=jnp.float64),
            rain_hr_cm=jnp.array([m["rn"] + m["rc"] for m in mlist], dtype=jnp.float64),
            jdate=jd,
            jtime=jt,
            soit1=jnp.array([m["soit1"] for m in mlist], dtype=jnp.float64),
            soim1=jnp.array([m["soim1"] for m in mlist], dtype=jnp.float64),
            wsat=wsat,
            sltyp=sltyp,
            px_lsm=True,
        )
        rel = np.max(np.abs(np.asarray(nopol_j) - nopol_fa[s]) / np.maximum(np.abs(nopol_fa[s]), 1.0e-30))
        assert rel < 1.0e-11, f"Scenario A step {s} max rel err vs Fortran: {rel:.3e}"
        np.testing.assert_array_equal(np.asarray(state_a.ptype), pt_fa[s])
        np.testing.assert_array_equal(np.asarray(state_a.pulse_sec), ps_fa[s])

    # Scenario B: Day 1 cold start (NEW_START=True, STTIME=000000, PX_LSM=True)
    # Heavy rain falls during Day 1, yet RNTOT stays 0 (no pulses on Day 1),
    # while saturated cell 3 still gets FAC2=0.
    steps_b = [
        (2022182, 0, _base_met([1.8] * n_cells, [0.4] * n_cells)),
        (2022182, 10000, _base_met([0.9] * n_cells, [0.2] * n_cells)),
    ]
    nopol_fb, pt_fb, ps_fb = _run_fortran_hrno(
        stdate=2022182, sttime=0, new_start=True, px_lsm=True,
        cells=cells, init_rain_24h=np.zeros((24, n_cells)), steps=steps_b,
    )
    state_b = init_soil_no_state((n_cells,), new_start=True, start_hour=0)
    for s, (jd, jt, mlist) in enumerate(steps_b):
        nopol_j, state_b = hrno_step(
            state_b,
            growagno=grow,
            ngrowagno=ngrow,
            nonagno=nonag,
            temp2=jnp.array([m["temp2"] for m in mlist], dtype=jnp.float64),
            rain_hr_cm=jnp.array([m["rn"] + m["rc"] for m in mlist], dtype=jnp.float64),
            jdate=jd,
            jtime=jt,
            soit1=jnp.array([m["soit1"] for m in mlist], dtype=jnp.float64),
            soim1=jnp.array([m["soim1"] for m in mlist], dtype=jnp.float64),
            wsat=wsat,
            sltyp=sltyp,
            px_lsm=True,
        )
        rel = np.max(np.abs(np.asarray(nopol_j) - nopol_fb[s]) / np.maximum(np.abs(nopol_fb[s]), 1.0e-30))
        assert rel < 1.0e-11, f"Scenario B step {s} max rel err vs Fortran: {rel:.3e}"
        np.testing.assert_array_equal(np.asarray(state_b.ptype), pt_fb[s])
        np.testing.assert_array_equal(np.asarray(state_b.pulse_sec), ps_fb[s])

    # Scenario C: Non-PX LSM, mid-May (2022130 -> gday=40, linear VEG_ADJ & FERTILIZER_ADJ)
    # Include an already-active pulse from 3 days earlier so PTYPE=1 expires (>2d) while PTYPE=2 persists (<6d)!
    cells_c = [dict(c) for c in cells]
    cells_c[0].update(ptype=1, pulsedate=2022127, pulsetime=0)  # 3 days ago -> expires to PTYPE=0
    cells_c[1].update(ptype=2, pulsedate=2022127, pulsetime=0)  # 3 days ago -> decays (DAYDIFF=3 < 6)
    cells_c[2].update(ptype=3, pulsedate=2022117, pulsetime=0)  # 13 days ago -> expires (>= 13)
    steps_c = [
        (2022130, 0, _base_met([0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0], [0.0] * n_cells)),
        (2022130, 10000, _base_met([0.0] * n_cells, [0.0] * n_cells)),
    ]
    nopol_fc, pt_fc, ps_fc = _run_fortran_hrno(
        stdate=2022130, sttime=0, new_start=False, px_lsm=False,
        cells=cells_c, init_rain_24h=np.zeros((24, n_cells)), steps=steps_c,
    )
    init_pt_c = np.array([int(c.get("ptype", 0)) for c in cells_c], dtype=np.int32)
    init_ps_c = np.array(
        [ioapi_to_epoch_sec(int(c.get("pulsedate", 0)), int(c.get("pulsetime", 0))) for c in cells_c],
        dtype=np.int64,
    )
    state_c = init_soil_no_state(
        (n_cells,), new_start=False, start_hour=0, ptype=init_pt_c, pulse_sec=init_ps_c
    )
    for s, (jd, jt, mlist) in enumerate(steps_c):
        nopol_j, state_c = hrno_step(
            state_c,
            growagno=grow,
            ngrowagno=ngrow,
            nonagno=nonag,
            temp2=jnp.array([m["temp2"] for m in mlist], dtype=jnp.float64),
            rain_hr_cm=jnp.array([m["rn"] + m["rc"] for m in mlist], dtype=jnp.float64),
            jdate=jd,
            jtime=jt,
            px_lsm=False,
        )
        rel = np.max(np.abs(np.asarray(nopol_j) - nopol_fc[s]) / np.maximum(np.abs(nopol_fc[s]), 1.0e-30))
        assert rel < 1.0e-11, f"Scenario C step {s} max rel err vs Fortran: {rel:.3e}"
        np.testing.assert_array_equal(np.asarray(state_c.ptype), pt_fc[s])
        np.testing.assert_array_equal(np.asarray(state_c.pulse_sec), ps_fc[s])

    # Scenario D: Non-growing season (Jan 15, 2022015 -> GROWSEASON=0)
    steps_d = [(2022015, 0, _base_met([0.0] * n_cells, [0.0] * n_cells))]
    nopol_fd, _, _ = _run_fortran_hrno(
        stdate=2022015, sttime=0, new_start=True, px_lsm=True,
        cells=cells, init_rain_24h=np.zeros((24, n_cells)), steps=steps_d,
    )
    nopol_jd, _, _ = hrno_compute_no(
        growagno=grow,
        ngrowagno=ngrow,
        nonagno=nonag,
        temp2=jnp.array([m["temp2"] for m in steps_d[0][2]], dtype=jnp.float64),
        jdate=2022015,
        soit1=jnp.array([m["soit1"] for m in steps_d[0][2]], dtype=jnp.float64),
        soim1=jnp.array([m["soim1"] for m in steps_d[0][2]], dtype=jnp.float64),
        wsat=wsat,
        sltyp=sltyp,
        px_lsm=True,
    )
    rel_d = np.max(np.abs(np.asarray(nopol_jd) - nopol_fd[0]) / np.maximum(np.abs(nopol_fd[0]), 1.0e-30))
    assert rel_d < 1.0e-11, f"Scenario D max rel err vs Fortran: {rel_d:.3e}"


def test_hrno_grad_and_physics_invariants() -> None:
    """Verify jax.grad vs central finite differences and soil NO physics invariants."""
    cells = _diverse_hrno_cells()
    grow = jnp.array([c["growagno"] for c in cells], dtype=jnp.float64)
    ngrow = jnp.array([c["ngrowagno"] for c in cells], dtype=jnp.float64)
    nonag = jnp.array([c["nonagno"] for c in cells], dtype=jnp.float64)
    sltyp = jnp.array([c["sltyp"] for c in cells], dtype=jnp.float64)
    wsat = jnp.array([c["wsat"] for c in cells], dtype=jnp.float64)
    temp2 = jnp.array([300.5, 284.0, 309.0, 298.0, 296.0, 280.0, 299.0, 267.0], dtype=jnp.float64)
    soit1 = jnp.array([301.2, 279.5, 308.5, 297.0, 294.5, 271.0, 299.0, 286.0], dtype=jnp.float64)
    soim1 = jnp.array([0.08, 0.36, 0.22, 0.470, 0.20, 0.25, 1.00, 0.15], dtype=jnp.float64)
    rntot = jnp.array([0.3, 0.8, 0.0, 2.0, 0.0, 0.0, 0.5, 0.0], dtype=jnp.float64)
    now_sec = ioapi_to_epoch_sec(2022182, 120000)

    def loss_fn(t2_in, ts_in, sm_in, ws_in, g_in, ng_in, na_in):
        nopol, _, _ = hrno_compute_no(
            growagno=g_in,
            ngrowagno=ng_in,
            nonagno=na_in,
            temp2=t2_in,
            jdate=2022182,
            now_sec=now_sec,
            soit1=ts_in,
            soim1=sm_in,
            wsat=ws_in,
            sltyp=sltyp,
            rntot=rntot,
            px_lsm=True,
        )
        return jnp.sum(nopol)

    inputs = (temp2, soit1, soim1, wsat, grow, ngrow, nonag)
    grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5, 6))(*inputs)
    for k, g in enumerate(grads):
        assert np.all(np.isfinite(np.asarray(g))), f"Non-finite hrno gradient at arg {k}"

    # Finite-difference checks on smooth interior cells:
    # cell 0 (warm dry crop, active pulse), cell 1 (cool wet crop, linear CFNOWET), cell 4 (forest)
    checks = [
        (0, 0, 1.0e-4, "temp2[0]"),
        (0, 4, 1.0e-4, "temp2[4]"),
        (1, 0, 1.0e-4, "soit1[0]"),
        (1, 1, 1.0e-4, "soit1[1]"),
        (2, 0, 1.0e-5, "soim1[0]"),
        (2, 1, 1.0e-5, "soim1[1]"),
        (3, 0, 1.0e-5, "wsat[0]"),
        (4, 0, 1.0e-2, "growagno[0]"),
        (5, 3, 1.0e-2, "ngrowagno[3]"),
        (6, 4, 1.0e-2, "nonagno[4]"),
    ]
    for arg_i, cell_i, eps, label in checks:
        xp = inputs[arg_i].at[cell_i].add(eps)
        xm = inputs[arg_i].at[cell_i].add(-eps)
        ap = list(inputs); ap[arg_i] = xp
        am = list(inputs); am[arg_i] = xm
        fd = float((loss_fn(*ap) - loss_fn(*am)) / (2.0 * eps))
        ad = float(grads[arg_i][cell_i])
        np.testing.assert_allclose(ad, fd, rtol=1.0e-5, atol=1.0e-10, err_msg=f"hrno grad mismatch {label}")

    # Physics invariants
    nopol_np = np.asarray(
        hrno_compute_no(
            growagno=grow, ngrowagno=ngrow, nonagno=nonag, temp2=temp2,
            jdate=2022182, now_sec=now_sec, soit1=soit1, soim1=soim1,
            wsat=wsat, sltyp=sltyp, rntot=rntot, px_lsm=True,
        )[0]
    )
    assert np.all(np.isfinite(nopol_np)) and np.all(nopol_np >= 0.0)
    assert nopol_np[5] == 0.0  # frozen soil (SOIT1 <= 273.16 K)
    assert nopol_np[6] == 0.0  # ocean (SLTYP == 14)
    assert nopol_np[0] > 0.0 and nopol_np[4] > 0.0

    # Zero normalized inputs -> identically zero NO
    zeros = jnp.zeros_like(grow)
    nopol_z, _, _ = hrno_compute_no(
        growagno=zeros, ngrowagno=zeros, nonagno=zeros, temp2=temp2,
        jdate=2022182, now_sec=now_sec, soit1=soit1, soim1=soim1,
        wsat=wsat, sltyp=sltyp, rntot=rntot, px_lsm=True,
    )
    assert np.all(np.asarray(nopol_z) == 0.0)

    # Monotonicity in soil temperature within (273.16, 303.16) when crop FAC1*FAC2 dominates
    nopol_warm, _, _ = hrno_compute_no(
        growagno=grow[:1], ngrowagno=jnp.zeros((1,)), nonagno=nonag[:1], temp2=temp2[:1],
        jdate=2022182, now_sec=now_sec, soit1=soit1[:1] + 1.0, soim1=soim1[:1],
        wsat=wsat[:1], sltyp=sltyp[:1], rntot=jnp.zeros((1,)), px_lsm=True,
    )
    nopol_base, _, _ = hrno_compute_no(
        growagno=grow[:1], ngrowagno=jnp.zeros((1,)), nonagno=nonag[:1], temp2=temp2[:1],
        jdate=2022182, now_sec=now_sec, soit1=soit1[:1], soim1=soim1[:1],
        wsat=wsat[:1], sltyp=sltyp[:1], rntot=jnp.zeros((1,)), px_lsm=True,
    )
    assert float(nopol_warm[0]) > float(nopol_base[0])

    # Calendar / adjustment bounds & leap-year check (2024 is leap: Apr 1 = DOY 92)
    assert growseason_day(2022090) == 0 and growseason_day(2022091) == 1
    assert growseason_day(2024091) == 0 and growseason_day(2024092) == 1
    assert fertilizer_adj(2022015) == 0.0 and fertilizer_adj(2022100) == 1.0
    assert veg_adj(2022100) == 1.0 and 0.5 < veg_adj(2022130) < 1.0 and veg_adj(2022182) == 0.5

    # Pulse amplification (> 1 on initiation) and decay back to 1.0 after 13 days
    t0 = ioapi_to_epoch_sec(2022182, 0)
    f_init, pt1, ps1 = hrno_precip_adj(
        jnp.array([2.0]), now_sec=t0, ptype=jnp.array([0], dtype=jnp.int32),
        pulse_sec=jnp.array([0], dtype=jnp.int64),
        soim1=jnp.array([0.2]), wsat=jnp.array([0.45]), sltyp=jnp.array([6.0]),
    )
    assert int(pt1[0]) == 3 and float(f_init[0]) > 10.0
    f_mid, pt2, _ = hrno_precip_adj(
        jnp.array([0.0]), now_sec=t0 + 3 * 86400, ptype=pt1, pulse_sec=ps1,
        soim1=jnp.array([0.2]), wsat=jnp.array([0.45]), sltyp=jnp.array([6.0]),
    )
    assert int(pt2[0]) == 3 and 1.0 < float(f_mid[0]) < float(f_init[0])
    f_exp, pt3, _ = hrno_precip_adj(
        jnp.array([0.0]), now_sec=t0 + 13 * 86400, ptype=pt1, pulse_sec=ps1,
        soim1=jnp.array([0.2]), wsat=jnp.array([0.45]), sltyp=jnp.array([6.0]),
    )
    assert int(pt3[0]) == 0 and float(f_exp[0]) == 1.0

    # WSAT lookup helper matches LSM_MOD.F
    np.testing.assert_allclose(soil_wsat_from_sltyp(np.array([1, 6, 12])), [0.395, 0.451, 0.482])

    # Speciated BEIS4 with soil NO returns exact NO [mol/s] = NOPOL [gN/hr] / 3600 / 14
    model = CB6r5Model.from_def()
    table = load_beis4_table(model.mech)
    bvoc_cases = _diverse_beis4_cases()
    arr = lambda k: jnp.array([c[k] for c in bvoc_cases], dtype=jnp.float64)
    semis = jnp.full((len(bvoc_cases), N_BEIS4_BVOC), 250.0, dtype=jnp.float64)
    emis_bvoc_only = beis4_speciated_emissions(
        table, semis=semis,
        temp2=arr("temp2"), tempg=arr("tempg"), q2=arr("q2"), rh2=arr("rh2"),
        prsfc=arr("prsfc"), rgrnd=arr("rgrnd"), coszen=arr("coszen"),
        ustar=arr("ustar"), ra=arr("ra"), rs=arr("rs"), lai=arr("lai"),
    )
    emis_with_no = beis4_speciated_emissions(
        table, semis=semis,
        temp2=arr("temp2"), tempg=arr("tempg"), q2=arr("q2"), rh2=arr("rh2"),
        prsfc=arr("prsfc"), rgrnd=arr("rgrnd"), coszen=arr("coszen"),
        ustar=arr("ustar"), ra=arr("ra"), rs=arr("rs"), lai=arr("lai"),
        growagno=grow[:5], ngrowagno=ngrow[:5], nonagno=nonag[:5],
        jdate=2022182, now_sec=now_sec,
        soit1=soit1[:5], soim1=soim1[:5], wsat=wsat[:5], sltyp=sltyp[:5],
    )
    no_i = model.mech.species_index["NO"]
    expected_no_mol_s, _, _ = hrno_compute_no(
        growagno=grow[:5], ngrowagno=ngrow[:5], nonagno=nonag[:5],
        temp2=arr("temp2"), jdate=2022182, now_sec=now_sec,
        soit1=soit1[:5], soim1=soim1[:5], wsat=wsat[:5], sltyp=sltyp[:5],
    )
    expected_no_mol_s = np.asarray(expected_no_mol_s) * HR2SEC / 14.0
    np.testing.assert_allclose(np.asarray(emis_with_no)[:, no_i], expected_no_mol_s, rtol=1.0e-13)
    assert np.all(np.asarray(emis_with_no)[:, no_i] > 0.0)
    # All non-NO species must be bit-identical
    mask_other = np.arange(model.mech.n_species) != no_i
    np.testing.assert_array_equal(
        np.asarray(emis_with_no)[:, mask_other], np.asarray(emis_bvoc_only)[:, mask_other]
    )
