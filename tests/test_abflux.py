"""Comprehensive verification tests for CMAQ v6.0 STAGE EPIC NH3 BIDI (CTM_ABFLUX).

Covers:
1. Exact float64 Fortran parity against untouched CMAQ v6.0 ``NH3_BIDI_MOD.F`` +
   ``STAGE_MOD.F`` + ``STAGE_FUNCTIONS.F`` + ``depv_data_module.F`` + ``hlconst.F``
   via ``reference/fortran_abflux/build/eval_abflux`` (cold-start & Day-2 restart).
2. Real 12SE1 EPIC/BELD4 initialization parity vs. EPA reference ``CCTM_MEDIA_CONC``.
3. 1st- and 2nd-order AD accuracy (``jax.grad``, ``jax.jvp(jax.grad)``,
   ``jax.jvp(jax.jvp)`` vs. centered FD) through ``stage_nh3_bidi_step -> vdiff_3d_step``
   plus ``(1 - exp(-u)) / u`` Taylor seam check at ``u = 1e-2``.
4. Extreme edge-case 1st- and 2nd-order AD finiteness (zero crop, ocean, calm wind,
   zero NH3, Canadian ``gamma=0``, ``knit=0``, near-total pool evasion, ``vd=0``).
5. Physics invariants & NR ``NH3`` channel isolation in ``vdiff_3d_step``.
6. Multi-day zero-recompile ``run_hourly_adjoint`` / ``run_hourly_hvp`` across a
   simulated day boundary (``apply_daily_fert: False -> False -> True -> False``),
   hourly emission accumulator reset vs. persistent ``gamma1``/``gamma2``, and
   bundle/restart round-trip serialization.
7. DESID ``NH3_FERT`` subtraction (``CTM_BIDI_FERT_NH3=Y`` vs. ``N``).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import AeroState, load_aero_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    HourlyStepOutput,
    Met3D,
    StageAeroDepMet2D,
    State3D,
    run_hourly_adjoint,
    run_hourly_hvp,
    vdiff_3d_step,
)
from cmaq_jax.io_cmaq import (
    DesidRule,
    _load_epic_abflux_daily,
    load_hourly_met_bundle,
    load_init_state_bundle,
    save_hourly_met_bundle,
    save_init_state_bundle,
)
from cmaq_jax.stage import (
    E2C_CATS,
    AbfluxState,
    StageBidiMet2D,
    _one_minus_exp_neg_over_u,
    apply_daily_abflux_fert,
    init_nh3_bidi_epic_np,
    stage_nh3_bidi_step,
)
from cmaq_jax.state import ColumnMet, ColumnState
from cmaq_jax.vdiff import vdiff_step

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_ABFLUX_BIN = REPO_ROOT / "reference" / "fortran_abflux" / "build" / "eval_abflux"
RAW_12SE1_EPIC_DIR = (
    REPO_ROOT
    / "data"
    / "12se1_raw"
    / "CMAQv6.0_2022_12SE1_Benchmark_2day"
    / "2022_12SE1"
    / "epic"
)
REF_12SE1_OUT_DIR = (
    REPO_ROOT
    / "data"
    / "12se1_ref_output"
    / "CMAQv6.0_2022_12SE1_Benchmark_2day"
    / "output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq"
)


def _ensure_fortran_abflux_built() -> Path:
    if not FORTRAN_ABFLUX_BIN.is_file():
        fortran_dir = REPO_ROOT / "reference" / "fortran_abflux"
        if not fortran_dir.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(
            ["make", "-C", str(fortran_dir)],
            check=True,
        )
    assert FORTRAN_ABFLUX_BIN.is_file()
    return FORTRAN_ABFLUX_BIN


def _make_synthetic_abflux_cases() -> dict[str, np.ndarray]:
    """Six heterogeneous cells covering evasion, deposition, L2 dry soil, forest, Canada, ocean."""
    n = 6
    beld_pct = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    p1 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    p2 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    nh41 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    nh42 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    nit1 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    nit2 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    on1 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    on2 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    gmn = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    bd1 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    bd2 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    f1 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)
    f2 = np.zeros((E2C_CATS, n, 1), dtype=np.float64)

    # Cell 0: mixed corn + irrigated soybeans (strong evasion)
    for idx, pct, ph, n1, n2, ni1, ni2 in [
        (10, 25.0, 6.4, 8.0, 12.0, 0.8, 0.5),
        (31, 15.0, 6.8, 4.0, 6.0, 0.4, 0.3),
    ]:
        beld_pct[idx, 0, 0] = pct
        p1[idx, 0, 0] = ph
        p2[idx, 0, 0] = ph - 0.1
        nh41[idx, 0, 0] = n1
        nh42[idx, 0, 0] = n2
        nit1[idx, 0, 0] = ni1
        nit2[idx, 0, 0] = ni2
        on1[idx, 0, 0] = 50.0
        on2[idx, 0, 0] = 150.0
        gmn[idx, 0, 0] = 1.2
        bd1[idx, 0, 0] = 1.35
        bd2[idx, 0, 0] = 1.45
        f1[idx, 0, 0] = 2.0
        f2[idx, 0, 0] = 1.0

    # Cell 1: ag with high ambient NH3 (net deposition to soil)
    beld_pct[0, 1, 0] = 40.0
    p1[0, 1, 0] = 5.8
    p2[0, 1, 0] = 5.9
    nh41[0, 1, 0] = 1.5
    nh42[0, 1, 0] = 2.0
    nit1[0, 1, 0] = 0.2
    nit2[0, 1, 0] = 0.1
    on1[0, 1, 0] = 40.0
    on2[0, 1, 0] = 120.0
    gmn[0, 1, 0] = 0.5
    bd1[0, 1, 0] = 1.4
    bd2[0, 1, 0] = 1.5
    f1[0, 1, 0] = 0.4
    f2[0, 1, 0] = 0.3

    # Cell 2: dry soil -> ldry1 > zsoil1 (selects L2 soil layer)
    beld_pct[14, 2, 0] = 50.0
    p1[14, 2, 0] = 6.5
    p2[14, 2, 0] = 6.6
    nh41[14, 2, 0] = 5.0
    nh42[14, 2, 0] = 15.0
    nit1[14, 2, 0] = 0.5
    nit2[14, 2, 0] = 0.15
    on1[14, 2, 0] = 30.0
    on2[14, 2, 0] = 100.0
    gmn[14, 2, 0] = 0.8
    bd1[14, 2, 0] = 1.5
    bd2[14, 2, 0] = 1.55
    f1[14, 2, 0] = 1.0
    f2[14, 2, 0] = 1.5

    # Cell 3: biogenic forest (no EPIC crops, lu_ag = 0)
    # Cell 4: Canadian ag cell (lu_ag > 0, no EPIC -> gamma1 = gamma2 = 0 -> C_gam fallback)
    # Cell 5: pure ocean (lu_water = 1.0, lwmask = 0.0)

    lu = np.zeros((n, 11), dtype=np.float64)
    lu[0] = [0.0, 0.0, 0.0, 0.05, 0.15, 0.60, 0.0, 0.0, 0.0, 0.0, 0.20]
    lu[1] = [0.0, 0.0, 0.0, 0.0, 0.20, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0]
    lu[2] = [0.0, 0.0, 0.10, 0.0, 0.10, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0]
    lu[3] = [0.05, 0.0, 0.0, 0.0, 0.10, 0.0, 0.05, 0.40, 0.0, 0.0, 0.40]
    lu[4] = [0.0, 0.0, 0.0, 0.0, 0.20, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0]
    lu[5] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    return {
        "beld_pct": beld_pct,
        "p1": p1,
        "p2": p2,
        "nh41": nh41,
        "nh42": nh42,
        "nit1": nit1,
        "nit2": nit2,
        "on1": on1,
        "on2": on2,
        "gmn": gmn,
        "bd1": bd1,
        "bd2": bd2,
        "f1": f1,
        "f2": f2,
        "dens1": np.array([1.18, 1.19, 1.15, 1.20, 1.22, 1.18]),
        "temp2": np.array([299.0, 292.0, 304.0, 295.0, 290.0, 297.0]),
        "tempg": np.array([302.0, 291.0, 309.0, 294.0, 292.0, 297.0]),
        "q2": np.array([0.014, 0.012, 0.008, 0.013, 0.010, 0.016]),
        "qss": np.array([0.022, 0.015, 0.030, 0.018, 0.014, 0.019]),
        "ustar": np.array([0.35, 0.25, 0.40, 0.45, 0.30, 0.28]),
        "ra": np.array([45.0, 70.0, 35.0, 30.0, 55.0, 60.0]),
        "rs": np.array([120.0, 250.0, 400.0, 180.0, 150.0, 9999.0]),
        "rgrnd": np.array([650.0, 100.0, 800.0, 500.0, 400.0, 700.0]),
        "lai": np.array([2.5, 1.8, 1.2, 4.5, 2.0, 0.0]),
        "veg": np.array([0.75, 0.65, 0.50, 0.90, 0.70, 0.0]),
        "z0": np.array([0.12, 0.10, 0.08, 0.90, 0.10, 1.0e-3]),
        "zh1": np.full(n, 18.0),
        "zf1": np.full(n, 36.0),
        "soim1": np.array([0.24, 0.28, 0.08, 0.25, 0.20, 0.435]),
        "soim2": np.array([0.14, 0.26, 0.12, 0.24, 0.22, 0.435]),
        "soit1": np.array([298.5, 291.5, 305.0, 293.0, 291.0, 297.0]),
        "soit2": np.array([296.0, 291.0, 301.0, 292.0, 290.0, 297.0]),
        "wr": np.array([1e-5, 2e-4, 0.0, 5e-5, 1e-5, 0.0]),
        "rn": np.zeros(n),
        "rc": np.zeros(n),
        "snocov": np.zeros(n),
        "seaice": np.zeros(n),
        "lwmask": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
        "wsat": np.full(n, 0.435),
        "wfc": np.full(n, 0.27),
        "wwlt": np.full(n, 0.114),
        "wres": np.full(n, 0.05),
        "bslp": np.full(n, 4.90),
        "ocean": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        "szone": np.zeros(n),
        "lu": lu,
        "c_seq": np.array(
            [
                [0.001, 0.0015, 0.0008],
                [0.050, 0.045, 0.040],
                [0.002, 0.0018, 0.0022],
                [0.003, 0.003, 0.003],
                [0.001, 0.001, 0.001],
                [0.0005, 0.0005, 0.0005],
            ],
            dtype=np.float64,
        ),
    }


@pytest.mark.parametrize("medc_avail", [False, True])
def test_abflux_fortran_parity_synthetic_and_restart(medc_avail: bool) -> None:
    """Float64 parity (< 1e-11) vs. untouched CMAQ v6.0 NH3_BIDI_MOD + STAGE_MOD."""
    exe = _ensure_fortran_abflux_built()
    d = _make_synthetic_abflux_cases()
    n_cells = d["lu"].shape[0]
    n_steps = d["c_seq"].shape[1]
    dt_sec = 300.0
    jdate = 2022182

    g1_in = np.array([1500.0, 700.0, 900.0, 0.0, 0.0, 0.0]) if medc_avail else np.zeros(n_cells)
    g2_in = np.array([800.0, 650.0, 1200.0, 0.0, 0.0, 0.0]) if medc_avail else np.zeros(n_cells)

    lines = [f"{jdate} {int(medc_avail)} 1 1 {n_cells} {n_steps} {dt_sec:.16e}"]
    for i in range(n_cells):
        act = [k for k in range(E2C_CATS) if d["beld_pct"][k, i, 0] > 0.0]
        lines.append(f"{g1_in[i]:.16e} {g2_in[i]:.16e} {len(act)}")
        for k in act:
            lines.append(
                f"{k + 1} "
                + " ".join(
                    f"{d[key][k, i, 0]:.16e}"
                    for key in (
                        "beld_pct", "p1", "p2", "nh41", "nh42", "nit1", "nit2",
                        "on1", "on2", "gmn", "bd1", "bd2", "f1", "f2",
                    )
                )
            )
        lines.append(
            " ".join(
                f"{d[key][i]:.16e}"
                for key in (
                    "dens1", "temp2", "tempg", "q2", "qss", "ustar", "ra", "rs",
                    "rgrnd", "lai", "veg", "z0", "zh1", "zf1", "soim1", "soim2",
                    "soit1", "soit2", "wr", "rn", "rc", "snocov", "seaice", "lwmask",
                )
            )
        )
        lines.append(
            " ".join(
                f"{d[key][i]:.16e}"
                for key in ("wsat", "wfc", "wwlt", "wres", "bslp", "ocean", "szone")
            )
        )
        lines.append(" ".join(f"{x:.16e}" for x in d["lu"][i]))
        lines.append(" ".join(f"{x:.16e}" for x in d["c_seq"][i]))

    proc = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    f_init: dict[int, np.ndarray] = {}
    f_step: dict[tuple[int, int], np.ndarray] = {}
    for ln in proc.stdout.strip().splitlines():
        toks = ln.split()
        if toks[0] == "INIT":
            f_init[int(toks[1]) - 1] = np.array([float(x) for x in toks[2:]], dtype=np.float64)
        elif toks[0] == "STEP":
            f_step[(int(toks[1]) - 1, int(toks[2]) - 1)] = np.array(
                [float(x) for x in toks[3:]], dtype=np.float64
            )

    ep = init_nh3_bidi_epic_np(
        beld_ag_pct=d["beld_pct"],
        phs1=d["p1"],
        phs2=d["p2"],
        nh4ps1=d["nh41"],
        nh4ps2=d["nh42"],
        nit1=d["nit1"],
        nit2=d["nit2"],
        l1_on=d["on1"],
        l2_on=d["on2"],
        bdc1=d["bd1"],
        bdc2=d["bd2"],
        gmn=d["gmn"],
        f1_nh4=d["f1"],
        f2_nh4=d["f2"],
        jdate=jdate,
        medc_avail=medc_avail,
        gamma1_prev=g1_in[:, None],
        gamma2_prev=g2_in[:, None],
    )
    j_init = np.stack(
        [ep["gamma1"][:, 0], ep["gamma2"][:, 0], ep["mhp1"][:, 0], ep["mhp2"][:, 0], ep["frac_ir"][:, 0]],
        axis=-1,
    )
    ref_init = np.stack([f_init[i] for i in range(n_cells)], axis=0)
    np.testing.assert_allclose(j_init, ref_init, rtol=1.0e-12, atol=1.0e-15)

    g1_j = jnp.asarray(ep["gamma1"][:, 0])
    g2_j = jnp.asarray(ep["gamma2"][:, 0])
    for s in range(n_steps):
        vd, be, be_ag, be_bio, g1_j, g2_j = stage_nh3_bidi_step(
            c_nh3=d["c_seq"][:, s],
            gamma1=g1_j,
            gamma2=g2_j,
            dt_sec=dt_sec,
            dens1=d["dens1"],
            temp2=d["temp2"],
            tempg=d["tempg"],
            q2=d["q2"],
            qss_grnd=d["qss"],
            ustar=d["ustar"],
            ra=d["ra"],
            rs=d["rs"],
            rgrnd=d["rgrnd"],
            lai=d["lai"],
            veg=d["veg"],
            z0=d["z0"],
            zh1=d["zh1"],
            soim1=d["soim1"],
            soim2=d["soim2"],
            soit1=d["soit1"],
            soit2=d["soit2"],
            wsat=d["wsat"],
            wfc=d["wfc"],
            wwlt=d["wwlt"],
            wres=d["wres"],
            bslp=d["bslp"],
            snocov=d["snocov"],
            lwmask=d["lwmask"],
            ocean=d["ocean"],
            szone=d["szone"],
            seaice=d["seaice"],
            stage_lufrac=d["lu"],
            mhp1=ep["mhp1"][:, 0],
            mhp2=ep["mhp2"][:, 0],
            bds1=ep["bds1"][:, 0],
            bds2=ep["bds2"][:, 0],
            knit1=ep["knit1"][:, 0],
            knit2=ep["knit2"][:, 0],
            frac_ag=ep["frac_ag"][:, 0],
            frac_ir=ep["frac_ir"][:, 0],
            c_gam=ep["c_gam"],
            wr=d["wr"],
            rn=d["rn"],
            rc=d["rc"],
        )
        j_out = np.stack(
            [np.asarray(vd), np.asarray(be), np.asarray(be_ag), np.asarray(be_bio), np.asarray(g1_j), np.asarray(g2_j)],
            axis=-1,
        )
        r_out = np.stack([f_step[(s, i)] for i in range(n_cells)], axis=0)
        np.testing.assert_allclose(j_out, r_out, rtol=1.0e-11, atol=1.0e-15)


def test_abflux_real_12se1_epic_init_vs_epa_media_conc() -> None:
    """Verify real 12SE1 EPIC/BELD4 initialization matches EPA CCTM_MEDIA_CONC MHp & Gamma1."""
    soil_p = RAW_12SE1_EPIC_DIR / "2022r1_EPIC0509_12SE1_soil.nc"
    lu_p = RAW_12SE1_EPIC_DIR / "beld4_12SE1_2011.nc"
    chem1_p = RAW_12SE1_EPIC_DIR / "2022r1_EPIC0509_12SE1_time20220701.nc"
    chem2_p = RAW_12SE1_EPIC_DIR / "2022r1_EPIC0509_12SE1_time20220702.nc"
    ref_mc_p = (
        REF_12SE1_OUT_DIR
        / "CCTM_MEDIA_CONC_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220701.nc"
    )
    if not (soil_p.is_file() and lu_p.is_file() and chem1_p.is_file() and ref_mc_p.is_file()):
        pytest.skip("Local 12SE1 EPIC or EPA reference MEDIA_CONC files not present.")

    import netCDF4

    init_ab, epic_by_jdate, jdates = _load_epic_abflux_daily(
        e2c_lu_path=lu_p,
        e2c_soil_path=soil_p,
        e2c_chem_paths=[chem1_p, chem2_p],
        ny=80,
        nx=100,
        start_jdate=2022182,
    )
    assert jdates == [2022182, 2022183]
    ep1 = epic_by_jdate[2022182]
    ep2 = epic_by_jdate[2022183]
    assert np.all(np.isfinite(np.asarray(init_ab.gamma1)))
    assert np.all(np.isfinite(np.asarray(init_ab.gamma2)))
    assert float(np.max(ep2["delta_gamma1_day"])) > 0.0

    with netCDF4.Dataset(ref_mc_p, "r") as ds:
        ref_mhp1 = np.asarray(ds.variables["MHpsl1"][0, 0], dtype=np.float64)
        ref_mhp2 = np.asarray(ds.variables["MHpsl2"][0, 0], dtype=np.float64)
        ref_g1_h1 = np.asarray(ds.variables["Gamma1"][0, 0], dtype=np.float64)

    # MHpsl1/MHpsl2 are time-invariant within Day 1 -> exact float32 parity vs. EPA!
    np.testing.assert_allclose(ep1["mhp1"], ref_mhp1, rtol=1.0e-5, atol=1.0e-12)
    np.testing.assert_allclose(ep1["mhp2"], ref_mhp2, rtol=1.0e-5, atol=1.0e-12)
    # Initial Gamma1 at t=0 matches hour-1 EPA Gamma1 within ~1% (1h nitrification/evasion drift)
    g1_0 = np.asarray(init_ab.gamma1)
    assert int(np.sum(g1_0 > 0.0)) == int(np.sum(ref_g1_h1 > 0.0))
    corr = float(np.corrcoef(g1_0.ravel(), ref_g1_h1.ravel())[0, 1])
    assert corr > 0.999


def test_one_minus_exp_neg_over_u_taylor_seam() -> None:
    """Verify (1 - exp(-u)) / u primal, 1st, and 2nd derivatives are ~1e-13 across u=1e-2."""
    f = _one_minus_exp_neg_over_u
    df = jax.grad(f)
    d2f = jax.grad(df)

    # Exact values at u = 0: f=1, f'=-1/2, f''=1/3
    assert abs(float(f(jnp.asarray(0.0))) - 1.0) < 1.0e-15
    assert abs(float(df(jnp.asarray(0.0))) - (-0.5)) < 1.0e-15
    assert abs(float(d2f(jnp.asarray(0.0))) - (1.0 / 3.0)) < 1.0e-15

    # Exact 50-digit reference derivatives at u = 1e-2 and across the u = 0.1 Taylor/exact seam
    import decimal

    for u_str in ("0.01", "0.1"):
        with decimal.localcontext() as ctx:
            ctx.prec = 50
            ud = decimal.Decimal(u_str)
            ed = (-ud).exp()
            f_exact = float((1 - ed) / ud)
            df_exact = float((ud * ed - (1 - ed)) / (ud**2))
            d2f_exact = float((-(ud**2) * ed - 2 * ud * ed + 2 * (1 - ed)) / (ud**3))

        u0 = float(u_str)
        u_lo = jnp.asarray(u0)
        u_hi = jnp.asarray(u0 + 1.0e-15)
        assert abs(float(f(u_lo)) - f_exact) < 1.0e-14
        assert abs(float(f(u_hi)) - f_exact) < 1.0e-14
        assert abs(float(df(u_lo)) - df_exact) < 1.0e-13
        assert abs(float(df(u_hi)) - df_exact) < 1.0e-13
        assert abs(float(d2f(u_lo)) - d2f_exact) < 2.0e-13
        assert abs(float(d2f(u_hi)) - d2f_exact) < 1.0e-12
        assert abs(float(f(u_lo)) - float(f(u_hi))) < 1.0e-14
        assert abs(float(df(u_lo)) - float(df(u_hi))) < 1.0e-13
        assert abs(float(d2f(u_lo)) - float(d2f(u_hi))) < 1.0e-12


def _build_mini_vdiff_grid_and_state() -> tuple[State3D, Met3D, int]:
    """Build a 2x2x4 mini 3D grid with 2 gas species, 2 NR species (NH3 at idx 0), and AERO7."""
    nz, ny, nx, n_spc, n_nr = 4, 2, 2, 2, 2
    aero_table = load_aero_table()
    n_ae = aero_table.n_aerospc
    d = _make_synthetic_abflux_cases()
    # Use cells 0 (L1 evasion), 1 (L1 deposition), 2 (L2 dry soil), 5 (ocean) arranged into (2, 2)
    idx4 = [0, 1, 2, 5]
    ep = init_nh3_bidi_epic_np(
        beld_ag_pct=d["beld_pct"][:, idx4, :],
        phs1=d["p1"][:, idx4, :],
        phs2=d["p2"][:, idx4, :],
        nh4ps1=d["nh41"][:, idx4, :],
        nh4ps2=d["nh42"][:, idx4, :],
        nit1=d["nit1"][:, idx4, :],
        nit2=d["nit2"][:, idx4, :],
        l1_on=d["on1"][:, idx4, :],
        l2_on=d["on2"][:, idx4, :],
        bdc1=d["bd1"][:, idx4, :],
        bdc2=d["bd2"][:, idx4, :],
        gmn=d["gmn"][:, idx4, :],
        f1_nh4=d["f1"][:, idx4, :],
        f2_nh4=d["f2"][:, idx4, :],
        jdate=2022182,
        medc_avail=False,
    )

    def _r2(arr: np.ndarray) -> jnp.ndarray:
        return jnp.asarray(arr[idx4].reshape(ny, nx), dtype=jnp.float64)

    def _ep2(key: str) -> jnp.ndarray:
        return jnp.asarray(np.asarray(ep[key])[:, 0].reshape(ny, nx), dtype=jnp.float64)

    zf_1d = np.array([36.0, 90.0, 180.0, 320.0])
    zh_1d = np.array([18.0, 63.0, 135.0, 250.0])
    zf = jnp.broadcast_to(zf_1d[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(zh_1d[:, None, None], (nz, ny, nx))
    kz = jnp.broadcast_to(np.array([5.0, 4.0, 2.0, 0.0])[:, None, None], (nz, ny, nx))

    conc0 = jnp.full((nz, ny, nx, n_spc), 0.04, dtype=jnp.float64)
    nr0 = jnp.zeros((nz, ny, nx, n_nr), dtype=jnp.float64)
    nr0 = nr0.at[:, :, :, 0].set(jnp.array([[0.002, 0.045], [0.0025, 0.003]]))
    nr0 = nr0.at[:, :, :, 1].set(0.001)

    aero_mass = jnp.where(
        jnp.asarray(aero_table.mode_present)[None, None, None, :, :],
        0.5,
        0.0,
    )
    aero_mass = jnp.broadcast_to(aero_mass, (nz, ny, nx, n_ae, 3))
    aero_num = jnp.broadcast_to(jnp.array([1e9, 2e9, 1e6])[None, None, None, :], (nz, ny, nx, 3))
    aero_srf = jnp.broadcast_to(jnp.array([1e-5, 2e-4, 5e-5])[None, None, None, :], (nz, ny, nx, 3))
    aero0 = AeroState(mass=aero_mass, num=aero_num, srf=aero_srf)

    ab0 = AbfluxState.from_gammas(_ep2("gamma1"), _ep2("gamma2"))
    state0 = replace(State3D.from_conc(conc0, aero=aero0, nr_conc=nr0), abflux_state=ab0)

    sam = StageAeroDepMet2D(
        temp2=_r2(d["temp2"]),
        tempg=_r2(d["tempg"]),
        prsfc=jnp.full((ny, nx), 101325.0),
        ustar=_r2(d["ustar"]),
        ra=_r2(d["ra"]),
        lai=_r2(d["lai"]),
        veg=_r2(d["veg"]),
        z0=_r2(d["z0"]),
        soim1=_r2(d["soim1"]),
        soit2=_r2(d["soit2"]),
        wfc=_r2(d["wfc"]),
        seaice=_r2(d["seaice"]),
        stage_lufrac=jnp.asarray(d["lu"][idx4].reshape(ny, nx, 11), dtype=jnp.float64),
        wr=_r2(d["wr"]),
        q2=_r2(d["q2"]),
        qss_grnd=_r2(d["qss"]),
        rn=_r2(d["rn"]),
        rc=_r2(d["rc"]),
    )
    sbm = StageBidiMet2D(
        rs=_r2(d["rs"]),
        rgrnd=_r2(d["rgrnd"]),
        lwmask=_r2(d["lwmask"]),
        soit1=_r2(d["soit1"]),
        soim2=_r2(d["soim2"]),
        wsat=_r2(d["wsat"]),
        wwlt=_r2(d["wwlt"]),
        wres=_r2(d["wres"]),
        bslp=_r2(d["bslp"]),
        snocov=_r2(d["snocov"]),
        q2=_r2(d["q2"]),
        qss_grnd=_r2(d["qss"]),
        mhp1=_ep2("mhp1"),
        mhp2=_ep2("mhp2"),
        bds1=_ep2("bds1"),
        bds2=_ep2("bds2"),
        knit1=_ep2("knit1"),
        knit2=_ep2("knit2"),
        frac_ag=_ep2("frac_ag"),
        frac_ir=_ep2("frac_ir"),
        c_gam=jnp.asarray(ep["c_gam"], dtype=jnp.float64),
        delta_gamma1_day=jnp.full((ny, nx), 120.0),
        delta_gamma2_day=jnp.full((ny, nx), 40.0),
        apply_daily_fert=jnp.asarray(False, dtype=jnp.bool_),
    )
    met = Met3D(
        rhoj=jnp.ones((nz, ny, nx), dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=kz,
        pbl=jnp.full((ny, nx), 200.0),
        hol=jnp.full((ny, nx), -0.5),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
        temp=jnp.full((nz, ny, nx), 296.0),
        pres=jnp.full((nz, ny, nx), 1.0),
        h2o=jnp.full((nz, ny, nx), 1.5e4),
        rj=None,
        het=jnp.zeros((nz, ny, nx, 1), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.full((ny, nx, n_spc), 0.005),
        emis=jnp.full((ny, ny, n_spc), 1.0e-7),
        airdens=jnp.full((nz, ny, nx), 1.18),
        nr_vd=jnp.full((ny, nx, n_nr), 0.004),
        nr_emis=jnp.full((ny, nx, n_nr), 2.0e-8),
        stage_aero_met=sam,
        stage_bidi_met=sbm,
    )
    return state0, met, 0


def test_abflux_first_and_second_order_ad_vs_fd() -> None:
    """Verify jax.grad, jax.jvp(jax.grad), and jax.jvp(jax.jvp) vs. centered FD."""
    state0, met0, nh3_idx = _build_mini_vdiff_grid_and_state()
    aero_table = load_aero_table()
    assert state0.nr_conc is not None and state0.abflux_state is not None
    assert met0.nr_emis is not None and met0.stage_aero_met is not None and met0.stage_bidi_met is not None

    x0 = (
        state0.nr_conc[0, :, :, nh3_idx],
        state0.abflux_state.gamma1,
        state0.abflux_state.gamma2,
        met0.nr_emis[:, :, nh3_idx],
        met0.stage_aero_met.soim1,
        met0.stage_bidi_met.soit1,
    )

    def loss_fn(params):
        c_nh3_0, g1, g2, e_nh3, sm1, st1 = params
        st = replace(
            state0,
            nr_conc=state0.nr_conc.at[0, :, :, nh3_idx].set(c_nh3_0),
            abflux_state=replace(state0.abflux_state, gamma1=g1, gamma2=g2),
        )
        m = replace(
            met0,
            nr_emis=met0.nr_emis.at[:, :, nh3_idx].set(e_nh3),
            stage_aero_met=replace(met0.stage_aero_met, soim1=sm1),
            stage_bidi_met=replace(met0.stage_bidi_met, soit1=st1),
        )
        st1_out = vdiff_3d_step(st, m, 300.0, n_substeps=4, aero_table=aero_table, nh3_nr_idx=nh3_idx)
        assert st1_out.nr_conc is not None and st1_out.nr_ddep is not None and st1_out.abflux_state is not None
        return (
            1.0e3 * jnp.sum(st1_out.nr_conc[0, :, :, nh3_idx] ** 2)
            + 1.0e2 * jnp.sum(st1_out.nr_ddep[:, :, nh3_idx])
            + 1.0e2 * jnp.sum(st1_out.abflux_state.nh3_bidi_emis)
            + 1.0e-5 * jnp.sum(st1_out.abflux_state.gamma1)
            + 1.0e-5 * jnp.sum(st1_out.abflux_state.gamma2)
        )

    # 1. First-order jax.grad vs. centered FD
    grad_fn = jax.grad(loss_fn)
    g_ad = grad_fn(x0)
    rng = np.random.default_rng(7)
    v_dir = tuple(
        jnp.asarray(rng.standard_normal(a.shape) * (np.abs(np.asarray(a)) * 0.05 + 1.0e-4))
        for a in x0
    )
    # Keep zero gamma cells at 0 perturbation so we don't step across gamma == 0 discrete Canadian switch
    v_dir = (
        v_dir[0],
        jnp.where(x0[1] > 0.0, v_dir[1], 0.0),
        jnp.where(x0[2] > 0.0, v_dir[2], 0.0),
        v_dir[3],
        v_dir[4],
        v_dir[5],
    )

    eps = 1.0e-6
    xp = tuple(a + eps * d for a, d in zip(x0, v_dir))
    xm = tuple(a - eps * d for a, d in zip(x0, v_dir))
    d1_fd = float((loss_fn(xp) - loss_fn(xm)) / (2.0 * eps))
    d1_ad = float(sum(jnp.sum(g * d) for g, d in zip(g_ad, v_dir)))
    assert abs(d1_ad - d1_fd) / max(abs(d1_fd), 1.0e-12) < 1.0e-7

    # 2. Second-order HVP (jvp of grad) & jvp(jvp) vs. centered FD of grad
    _, hvp_ad = jax.jvp(grad_fn, (x0,), (v_dir,))
    gp = grad_fn(xp)
    gm = grad_fn(xm)
    hvp_fd = tuple((a - b) / (2.0 * eps) for a, b in zip(gp, gm))
    for h_a, h_f in zip(hvp_ad, hvp_fd):
        assert np.all(np.isfinite(np.asarray(h_a)))
        np.testing.assert_allclose(np.asarray(h_a), np.asarray(h_f), rtol=1.0e-5, atol=1.0e-9)

    def _d1_fn(p):
        return jax.jvp(loss_fn, (p,), (v_dir,))[1]

    _, d2_jvp2 = jax.jvp(_d1_fn, (x0,), (v_dir,))
    d2_hvp = sum(jnp.sum(h * d) for h, d in zip(hvp_ad, v_dir))
    assert abs(float(d2_jvp2) - float(d2_hvp)) / max(abs(float(d2_hvp)), 1.0e-12) < 1.0e-12


def test_abflux_edge_cases_zero_nan_first_and_second_order_ad() -> None:
    """Zero NaN/Inf in 1st & 2nd-order AD on extreme edge cases (zero crop, ocean, ustar=0, vd=0, depletion)."""
    # 1. vdiff_step with vd = 0 and bidi_emis > 0
    nz, n_spc = 3, 2
    col_st = ColumnState(conc=jnp.full((nz, n_spc), 0.01), ddep=jnp.zeros((n_spc,)))
    col_met = ColumnMet(
        zf=jnp.array([30.0, 80.0, 160.0]),
        zh=jnp.array([15.0, 55.0, 120.0]),
        kz=jnp.array([2.0, 1.0, 0.0]),
        pbl=jnp.asarray(100.0),
        hol=jnp.asarray(0.5),
        convct=jnp.asarray(False),
        lcbl=jnp.asarray(1, dtype=jnp.int32),
        temp=jnp.full((nz,), 295.0),
        pres=jnp.full((nz,), 1.0),
        h2o=jnp.full((nz,), 1.0e4),
        rj=None,
        het=jnp.zeros((nz, 1)),
        seawater=jnp.zeros((nz,)),
        lsunlight=jnp.ones((nz,), dtype=jnp.bool_),
        vd=jnp.zeros((n_spc,)),
        emis=jnp.zeros((n_spc,)),
    )

    def _vdiff_zero_vd(vd_b, bidi_b):
        out = vdiff_step(col_st, replace(col_met, vd=vd_b), 300.0, n_substeps=4, bidi_emis=bidi_b)
        return jnp.sum(out.conc ** 2) + jnp.sum(out.ddep)

    vd0 = jnp.zeros((n_spc,))
    bidi0 = jnp.array([1.0e-4, 0.0])
    g_vd, g_bi = jax.grad(_vdiff_zero_vd, argnums=(0, 1))(vd0, bidi0)
    _, (h_vd, h_bi) = jax.jvp(
        jax.grad(_vdiff_zero_vd, argnums=(0, 1)),
        (vd0, bidi0),
        (jnp.ones_like(vd0), jnp.ones_like(bidi0)),
    )
    for arr in (g_vd, g_bi, h_vd, h_bi):
        assert np.all(np.isfinite(np.asarray(arr)))

    # 2. stage_nh3_bidi_step extreme cells:
    #    0: ocean + ustar=0; 1: zero NH3 + Canadian gamma=0; 2: knit=0 + deposition;
    #    3: extreme evasion (high gamma1 + tiny soil moisture -> approaches 1s depletion guard)
    lu = jnp.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )

    def _edge_loss(c_nh3, g1, g2, ustar):
        vd, be, be_ag, be_bio, g1n, g2n = stage_nh3_bidi_step(
            c_nh3=c_nh3,
            gamma1=g1,
            gamma2=g2,
            dt_sec=300.0,
            dens1=jnp.full((4,), 1.18),
            temp2=jnp.array([295.0, 290.0, 292.0, 318.0]),
            tempg=jnp.array([295.0, 290.0, 292.0, 320.0]),
            q2=jnp.full((4,), 0.01),
            qss_grnd=jnp.full((4,), 0.02),
            ustar=ustar,
            ra=jnp.array([50.0, 40.0, 50.0, 5.0]),
            rs=jnp.array([9999.0, 200.0, 200.0, 100.0]),
            rgrnd=jnp.full((4,), 500.0),
            lai=jnp.array([0.0, 0.0, 2.0, 0.0]),
            veg=jnp.array([0.0, 0.0, 0.7, 0.0]),
            z0=jnp.array([1e-3, 0.1, 0.1, 0.1]),
            zh1=jnp.full((4,), 18.0),
            soim1=jnp.array([0.4, 0.25, 0.28, 0.35]),
            soim2=jnp.array([0.4, 0.25, 0.28, 0.35]),
            soit1=jnp.array([295.0, 290.0, 292.0, 325.0]),
            soit2=jnp.array([295.0, 290.0, 292.0, 320.0]),
            wsat=jnp.full((4,), 0.435),
            wfc=jnp.full((4,), 0.27),
            wwlt=jnp.full((4,), 0.114),
            wres=jnp.full((4,), 0.05),
            bslp=jnp.full((4,), 4.9),
            snocov=jnp.zeros((4,)),
            lwmask=jnp.array([0.0, 1.0, 1.0, 1.0]),
            ocean=jnp.array([1.0, 0.0, 0.0, 0.0]),
            szone=jnp.zeros((4,)),
            seaice=jnp.zeros((4,)),
            stage_lufrac=lu,
            mhp1=jnp.array([0.0, 0.0, 1.0e-6, 1.0e-8]),
            mhp2=jnp.array([0.0, 0.0, 1.0e-6, 1.0e-8]),
            bds1=jnp.full((4,), 1.5),
            bds2=jnp.full((4,), 1.5),
            knit1=jnp.array([0.0, 0.0, 0.0, 0.1]),
            knit2=jnp.array([0.0, 0.0, 0.0, 0.1]),
            frac_ag=jnp.array([0.0, 0.0, 0.5, 0.8]),
            frac_ir=jnp.zeros((4,)),
            c_gam=630.0,
        )
        return jnp.sum(vd + be + be_ag + be_bio + g1n + g2n)

    p0 = (
        jnp.array([0.0, 0.0, 0.1, 0.0]),
        jnp.array([0.0, 0.0, 700.0, 1.0e7]),
        jnp.array([0.0, 0.0, 700.0, 1.0e7]),
        jnp.array([0.0, 0.3, 0.3, 1.0]),
    )
    g1 = jax.grad(_edge_loss, argnums=(0, 1, 2, 3))(*p0)
    _, h1 = jax.jvp(
        lambda a, b, c, d: jax.grad(_edge_loss, argnums=(0, 1, 2, 3))(a, b, c, d),
        p0,
        tuple(jnp.ones_like(x) for x in p0),
    )
    for arr in (*g1, *h1):
        assert np.all(np.isfinite(np.asarray(arr)))


def test_abflux_physics_invariants_and_nr_channel_isolation() -> None:
    """Verify compensation equilibrium, non-negativity, mass balance, and NR NH3 channel isolation."""
    state0, met0, nh3_idx = _build_mini_vdiff_grid_and_state()
    aero_table = load_aero_table()
    dt = 300.0

    # 1. Run with ABFLUX active vs. ABFLUX disabled (keeping exact same NH3 Vd)
    st_bidi = vdiff_3d_step(state0, met0, dt, n_substeps=4, aero_table=aero_table, nh3_nr_idx=nh3_idx)
    assert st_bidi.abflux_state is not None and st_bidi.nr_conc is not None and st_bidi.nr_ddep is not None
    # Non-negativity invariants
    assert np.all(np.asarray(st_bidi.nr_conc) >= 0.0)
    assert np.all(np.asarray(st_bidi.abflux_state.gamma1) >= 0.0)
    assert np.all(np.asarray(st_bidi.abflux_state.gamma2) >= 0.0)
    assert np.all(np.asarray(st_bidi.abflux_state.nh3_bidi_emis) >= 0.0)
    assert float(jnp.max(st_bidi.abflux_state.nh3_bidi_emis)) > 0.0

    # Exact NR NH3 channel isolation: gas conc/ddep, non-NH3 NR conc/ddep, and aerosol conc/ddep
    # MUST be bit-for-bit identical when ABFLUX is disabled!
    st_nobidi = vdiff_3d_step(
        replace(state0, abflux_state=None),
        replace(met0, stage_bidi_met=None),
        dt,
        n_substeps=4,
        aero_table=aero_table,
        nh3_nr_idx=nh3_idx,
    )
    assert st_nobidi.nr_conc is not None and st_nobidi.nr_ddep is not None
    assert st_bidi.aero is not None and st_nobidi.aero is not None
    np.testing.assert_array_equal(np.asarray(st_bidi.conc), np.asarray(st_nobidi.conc))
    np.testing.assert_array_equal(np.asarray(st_bidi.ddep), np.asarray(st_nobidi.ddep))
    np.testing.assert_array_equal(np.asarray(st_bidi.nr_conc[..., 1]), np.asarray(st_nobidi.nr_conc[..., 1]))
    np.testing.assert_array_equal(np.asarray(st_bidi.nr_ddep[..., 1]), np.asarray(st_nobidi.nr_ddep[..., 1]))
    np.testing.assert_array_equal(np.asarray(st_bidi.aero.mass), np.asarray(st_nobidi.aero.mass))
    # Compare against unidirectional deposition using the EXACT same online vd_eff:
    # cells with bidi_emis > 0 must strictly increase NH3 conc; ocean cell (bidi_emis == 0) must match.
    assert state0.nr_conc is not None and state0.abflux_state is not None
    assert met0.stage_bidi_met is not None and met0.stage_aero_met is not None and met0.nr_vd is not None
    from cmaq_jax.vdiff import air_density_kg_m3

    sam = met0.stage_aero_met
    sbm = met0.stage_bidi_met
    rho0 = air_density_kg_m3(met0.temp[0], met0.pres[0], met0.h2o[0])
    z2d = jnp.zeros_like(rho0)
    vd_eff, bidi_e, _, _, _, _ = stage_nh3_bidi_step(
        c_nh3=state0.nr_conc[0, :, :, nh3_idx],
        gamma1=state0.abflux_state.gamma1,
        gamma2=state0.abflux_state.gamma2,
        dt_sec=dt,
        dens1=rho0,
        temp2=sam.temp2,
        tempg=sam.tempg,
        q2=sbm.q2,
        qss_grnd=sbm.qss_grnd,
        ustar=sam.ustar,
        ra=sam.ra,
        rs=sbm.rs,
        rgrnd=sbm.rgrnd,
        lai=sam.lai,
        veg=sam.veg,
        z0=sam.z0,
        zh1=met0.zh[0],
        soim1=sam.soim1,
        soim2=sbm.soim2,
        soit1=sbm.soit1,
        soit2=sam.soit2,
        wsat=sbm.wsat,
        wfc=sam.wfc,
        wwlt=sbm.wwlt,
        wres=sbm.wres,
        bslp=sbm.bslp,
        snocov=sbm.snocov,
        lwmask=sbm.lwmask,
        ocean=z2d,
        szone=z2d,
        seaice=sam.seaice,
        stage_lufrac=sam.stage_lufrac,
        mhp1=sbm.mhp1,
        mhp2=sbm.mhp2,
        bds1=sbm.bds1,
        bds2=sbm.bds2,
        knit1=sbm.knit1,
        knit2=sbm.knit2,
        frac_ag=sbm.frac_ag,
        frac_ir=sbm.frac_ir,
        c_gam=sbm.c_gam,
        wr=sam.wr,
        rn=sam.rn,
        rc=sam.rc,
    )
    st_same_vd = vdiff_3d_step(
        replace(state0, abflux_state=None),
        replace(
            met0,
            stage_bidi_met=None,
            nr_vd=met0.nr_vd.at[:, :, nh3_idx].set(vd_eff),
        ),
        dt,
        n_substeps=4,
        aero_table=aero_table,
        nh3_nr_idx=nh3_idx,
    )
    assert st_same_vd.nr_conc is not None
    bidi_pos = np.asarray(bidi_e) > 0.0
    assert bool(np.any(bidi_pos)) and bool(np.any(~bidi_pos))
    assert np.all(
        np.asarray(st_bidi.nr_conc[0, :, :, 0])[bidi_pos]
        > np.asarray(st_same_vd.nr_conc[0, :, :, 0])[bidi_pos]
    )
    np.testing.assert_allclose(
        np.asarray(st_bidi.nr_conc[0, :, :, 0])[~bidi_pos],
        np.asarray(st_same_vd.nr_conc[0, :, :, 0])[~bidi_pos],
        rtol=1.0e-14,
        atol=1.0e-15,
    )

    # 2. Exact compensation-point equilibrium in vdiff_step:
    #    When c0 == bidi_emis / vd (and kz=0, emis=0), c0 is a fixed point and
    #    gross ddep == dt * bidi_emis (so net flux ddep - dt * bidi_emis == 0)!
    vd_eq = jnp.array([0.012, 0.005])
    bidi_eq = jnp.array([6.0e-5, 0.0])
    c_comp = jnp.array([6.0e-5 / 0.012, 0.01])
    st_eq = ColumnState(conc=jnp.broadcast_to(c_comp[None, :], (3, 2)), ddep=jnp.zeros((2,)))
    met_eq = ColumnMet(
        zf=jnp.array([30.0, 80.0, 160.0]),
        zh=jnp.array([15.0, 55.0, 120.0]),
        kz=jnp.zeros((3,)),
        pbl=jnp.asarray(100.0),
        hol=jnp.asarray(0.5),
        convct=jnp.asarray(False),
        lcbl=jnp.asarray(1, dtype=jnp.int32),
        temp=jnp.full((3,), 295.0),
        pres=jnp.full((3,), 1.0),
        h2o=jnp.full((3,), 1.0e4),
        rj=None,
        het=jnp.zeros((3, 1)),
        seawater=jnp.zeros((3,)),
        lsunlight=jnp.ones((3,), dtype=jnp.bool_),
        vd=vd_eq,
        emis=jnp.zeros((2,)),
    )
    out_eq = vdiff_step(st_eq, met_eq, dt, n_substeps=6, bidi_emis=bidi_eq)
    np.testing.assert_allclose(float(out_eq.conc[0, 0]), float(c_comp[0]), rtol=1.0e-14, atol=1.0e-15)
    np.testing.assert_allclose(float(out_eq.ddep[0]), float(dt * bidi_eq[0]), rtol=1.0e-14, atol=1.0e-15)

    # 3. Exact bit-for-bit identity of vdiff_step(bidi_emis=None) vs. zero bidi_emis
    out_none = vdiff_step(st_eq, met_eq, dt, n_substeps=6, bidi_emis=None)
    out_zero = vdiff_step(st_eq, met_eq, dt, n_substeps=6, bidi_emis=jnp.zeros((2,)))
    np.testing.assert_allclose(np.asarray(out_none.conc), np.asarray(out_zero.conc), rtol=1.0e-15, atol=1.0e-15)


def test_abflux_multi_day_zero_recompile_adjoint_hvp_and_roundtrip(tmp_path: Path) -> None:
    """Zero hour-0->hour-1->day-2 recompiles in adjoint/HVP, hourly reset, and .npz roundtrip."""
    state0, met0, nh3_idx = _build_mini_vdiff_grid_and_state()
    aero_table = load_aero_table()
    assert state0.abflux_state is not None and met0.stage_bidi_met is not None

    # Bundle round-trip check (init_state + hourly met)
    init_p = save_init_state_bundle(tmp_path / "init_state.npz", state0, dtype=np.float64)
    state_rt, _ = load_init_state_bundle(init_p)
    assert state_rt.abflux_state is not None
    np.testing.assert_array_equal(np.asarray(state_rt.abflux_state.gamma1), np.asarray(state0.abflux_state.gamma1))
    np.testing.assert_array_equal(np.asarray(state_rt.abflux_state.gamma2), np.asarray(state0.abflux_state.gamma2))

    met_p = save_hourly_met_bundle(tmp_path / "hour_0000.npz", met0, dtype=np.float64)
    met_rt = load_hourly_met_bundle(met_p, n_spc=2)
    assert met_rt.stage_bidi_met is not None
    np.testing.assert_array_equal(np.asarray(met_rt.stage_bidi_met.mhp1), np.asarray(met0.stage_bidi_met.mhp1))
    assert bool(met_rt.stage_bidi_met.apply_daily_fert) is False

    # 4-hour sequence spanning a simulated day boundary at hour 2 (apply_daily_fert=True)
    met_hours = [
        replace(
            met0,
            stage_bidi_met=replace(
                met0.stage_bidi_met,
                apply_daily_fert=jnp.asarray(h == 2, dtype=jnp.bool_),
            ),
        )
        for h in range(4)
    ]

    trace_count = {"n": 0}

    def _hour_step(st: State3D, u: jax.Array, m_pair: tuple[Met3D, Met3D]) -> HourlyStepOutput:
        trace_count["n"] += 1
        ms, _ = m_pair
        st_in = st
        if st_in.abflux_state is not None and ms.stage_bidi_met is not None:
            st_in = replace(
                st_in,
                abflux_state=apply_daily_abflux_fert(st_in.abflux_state, ms.stage_bidi_met),
            )
        m_scaled = replace(ms, nr_emis=ms.nr_emis * u)
        st_end = vdiff_3d_step(st_in, m_scaled, 300.0, n_substeps=2, aero_table=aero_table, nh3_nr_idx=nh3_idx)
        assert st_end.abflux_state is not None and st_in.abflux_state is not None
        assert st_end.nr_ddep is not None and st_in.nr_ddep is not None
        return HourlyStepOutput(
            state_end=st_end,
            aconc=st_end.conc,
            nr_aconc=st_end.nr_conc,
            aero_aconc=st_end.aero,
            ddep_hour=st_end.ddep - st_in.ddep,
            nr_ddep_hour=st_end.nr_ddep - st_in.nr_ddep,
            aero_ddep_hour=None,
            nh3_bidi_emis_hour=st_end.abflux_state.nh3_bidi_emis - st_in.abflux_state.nh3_bidi_emis,
            nh3_bidi_emis_ag_hour=st_end.abflux_state.nh3_bidi_emis_ag - st_in.abflux_state.nh3_bidi_emis_ag,
            nh3_bidi_emis_bio_hour=st_end.abflux_state.nh3_bidi_emis_bio - st_in.abflux_state.nh3_bidi_emis_bio,
        )

    def _hour_loss(hr_out: HourlyStepOutput, aux: jax.Array) -> jax.Array:
        assert hr_out.nr_aconc is not None and hr_out.nh3_bidi_emis_hour is not None
        return aux * (
            jnp.sum(hr_out.nr_aconc[0, :, :, nh3_idx] ** 2)
            + jnp.sum(hr_out.nh3_bidi_emis_hour)
        )

    ctrl = [jnp.asarray(1.0, dtype=jnp.float64) for _ in range(4)]
    aux = [jnp.asarray(0.25, dtype=jnp.float64) for _ in range(4)]
    static_fn = lambda h: (met_hours[h], met_hours[min(h + 1, 3)])

    # Adjoint across 4 hours (including Day-2 fert switch at h=2) -> must trace only twice (fwd + vjp)
    trace_count["n"] = 0
    adj_res = run_hourly_adjoint(
        _hour_step,
        state0,
        ctrl,
        n_hours=4,
        hour_static=static_fn,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=aux,
        keep_outputs=True,
    )
    assert trace_count["n"] == 2, f"Expected zero recompilation (2 traces), got {trace_count['n']}"
    assert np.isfinite(float(adj_res.loss))
    assert all(np.isfinite(float(g)) for g in adj_res.hour_grads)
    assert adj_res.outputs is not None
    # Verify Day-2 fert pulse jumped gamma1 upward at hour 2 vs. hour 1 end!
    g1_h1 = float(adj_res.outputs[1].state_end.abflux_state.gamma1[0, 0])
    g1_h2 = float(adj_res.outputs[2].state_end.abflux_state.gamma1[0, 0])
    assert g1_h2 > g1_h1 + 50.0
    # Verify hourly nh3_bidi_emis_hour resets cleanly per hour and sums to cumulative total
    tot_from_hours = sum(np.asarray(o.nh3_bidi_emis_hour) for o in adj_res.outputs)
    np.testing.assert_allclose(
        tot_from_hours,
        np.asarray(adj_res.state_final.abflux_state.nh3_bidi_emis),
        rtol=1.0e-14,
        atol=1.0e-15,
    )

    # 2nd-order HVP across all 4 hours -> must also trace only twice!
    trace_count["n"] = 0
    s0_dot = jax.tree_util.tree_map(jnp.zeros_like, state0)
    v_ctrl = [jnp.asarray(1.0, dtype=jnp.float64) for _ in range(4)]
    hvp_res = run_hourly_hvp(
        _hour_step,
        state0,
        s0_dot,
        ctrl,
        v_ctrl,
        n_hours=4,
        hour_static=static_fn,
        hour_loss_fn=_hour_loss,
        hour_loss_aux=aux,
    )
    assert trace_count["n"] == 2, f"Expected zero HVP recompilation (2 traces), got {trace_count['n']}"
    assert all(np.isfinite(float(h)) for h in hvp_res.hour_hvps)


def test_abflux_desid_nh3_fert_subtraction() -> None:
    """Verify DESID online rule subtracts NH3_FERT from NH3 matching desid_util.F L287-297."""
    from types import SimpleNamespace

    from cmaq_jax.io_cmaq import apply_desid_and_aero_emis

    class _FakeReader:
        def __init__(self, arrays: dict[str, np.ndarray]):
            self._arrays = arrays
            self.variables = list(arrays.keys())
            self.datasets = [SimpleNamespace(dimensions={"LAY": SimpleNamespace(size=1)})]

        def read(self, name: str, t_idx: int, target_ts: tuple[int, int] | None) -> np.ndarray:
            return self._arrays[name]

        def var_units(self, name: str) -> str:
            return "moles/s"

    ny, nx = 2, 2
    nh3_tot = np.full((1, ny, nx), 10.0, dtype=np.float64)
    nh3_fert = np.full((1, ny, nx), 3.5, dtype=np.float64)
    reader = _FakeReader({"NH3": nh3_tot, "NH3_FERT": nh3_fert})
    base_rules = [
        DesidRule("EVERYWHERE", "ALL", "NH3", "NH3", "GAS", 1.0, "UNIT", "a"),
    ]
    abflux_rules = base_rules + [
        DesidRule("EVERYWHERE", "ALL", "NH3_FERT", "NH3", "GAS", -1.0, "UNIT", "a"),
    ]
    species_mw = {"NH3": 17.0, "NH3_FERT": 17.0}

    _, nr_no_sub, *_ = apply_desid_and_aero_emis(
        [("GRIDDED_EMIS", reader)],
        t_idx=0,
        target_ts=(2022182, 0),
        ny=ny,
        nx=nx,
        dx1=12000.0,
        dx2=12000.0,
        mech_species=("O3",),
        nr_names=("NH3",),
        aero_table=None,
        rules=base_rules,
        species_mw=species_mw,
    )
    _, nr_sub, *_ = apply_desid_and_aero_emis(
        [("GRIDDED_EMIS", reader)],
        t_idx=0,
        target_ts=(2022182, 0),
        ny=ny,
        nx=nx,
        dx1=12000.0,
        dx2=12000.0,
        mech_species=("O3",),
        nr_names=("NH3",),
        aero_table=None,
        rules=abflux_rules,
        species_mw=species_mw,
    )
    np.testing.assert_allclose(nr_no_sub[..., 0], 10.0, rtol=1.0e-14)
    np.testing.assert_allclose(nr_sub[..., 0], 6.5, rtol=1.0e-14)


def test_abflux_run_3d_hour_inactive_guard_when_stage_aero_met_none() -> None:
    """When stage_aero_met is None, run_3d_hour must not mutate gamma1/gamma2 or emit zero nh3_bidi_emis."""
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.driver_3d import Grid3D, run_3d_hour
    from cmaq_jax.solvers.ros3 import ROS3Config

    model = CB6r5Model.from_def()
    state_mini, met_mini, _ = _build_mini_vdiff_grid_and_state()
    nz, ny, nx, _ = state_mini.conc.shape
    n_spc = model.mech.n_species
    assert state_mini.abflux_state is not None and met_mini.stage_bidi_met is not None

    state0 = replace(
        state_mini,
        conc=jnp.full((nz, ny, nx, n_spc), 1.0e-6, dtype=jnp.float64),
        ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        aero=None,
        aero_ddep=None,
    )
    met_no_sam = replace(
        met_mini,
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=jnp.zeros((1, ny, nx, n_spc), dtype=jnp.float64),
        rj=jnp.zeros((nz, ny, nx, len(model.mech.photab)), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=jnp.float64),
        stage_aero_met=None,
        stage_bidi_met=replace(
            met_mini.stage_bidi_met,
            apply_daily_fert=jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.linspace(1.0, 0.0, nz + 1, dtype=jnp.float64),
    )
    out = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met_no_sam,
        grid,
        n_steps=1,
        dt_sec=10.0,
        ros3_config=ROS3Config(rtol=1.0e-2, atol=1.0e-6, max_steps=8),
        sparse_pattern=model.sparse_lu,
        enable_aero=False,
        enable_inline_phot=False,
        enable_cldproc=False,
    )
    assert out.state_end.abflux_state is not None
    # gamma1/gamma2 MUST remain untouched (apply_daily_abflux_fert gated on stage_aero_met != None)
    np.testing.assert_array_equal(
        np.asarray(out.state_end.abflux_state.gamma1),
        np.asarray(state0.abflux_state.gamma1),
    )
    np.testing.assert_array_equal(
        np.asarray(out.state_end.abflux_state.gamma2),
        np.asarray(state0.abflux_state.gamma2),
    )
    # Hourly nh3_bidi_emis* outputs MUST be None so evaluate_12se1.py does not score fake zeros
    assert out.nh3_bidi_emis_hour is None
    assert out.nh3_bidi_emis_ag_hour is None
    assert out.nh3_bidi_emis_bio_hour is None


def test_evaluate_12se1_scores_nh3_bidi_emis_breakdown(tmp_path: Path) -> None:
    """Verify evaluate_12se1.py scores NH3, NH3_Emis, NH3_Emis_Ag, NH3_Emis_Bio, and NH3_Flux."""
    import importlib.util
    import sys

    import netCDF4

    from cmaq_jax.aelmo import save_aconc_and_aelmo_npz
    from cmaq_jax.box import CB6r5Model

    eval_path = REPO_ROOT / "scripts" / "evaluate_12se1.py"
    spec = importlib.util.spec_from_file_location("eval_12se1_abflux_test", eval_path)
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = eval_mod
    spec.loader.exec_module(eval_mod)

    model = CB6r5Model.from_def()
    ny, nx, nz = 2, 2, 2
    n_spc = model.mech.n_species
    rho1 = 1.2  # kg m^-3
    nh3_scale = (17.0 / 28.9628) * rho1 * 1.0e-2  # [ppmV*m] -> [kg ha^-1]

    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "hourly").mkdir(parents=True)
    jax_dir = tmp_path / "jax_out"
    jax_dir.mkdir()
    ref_dir = tmp_path / "ref_out"
    ref_dir.mkdir()
    out_dir = tmp_path / "report"

    nh3_dep_raw = np.array([[0.40, 0.30], [0.20, 0.10]], dtype=np.float64)
    ag_raw = np.array([[0.25, 0.15], [0.10, 0.00]], dtype=np.float64)
    bio_raw = np.array([[0.05, 0.05], [0.02, 0.01]], dtype=np.float64)
    emis_raw = ag_raw + bio_raw

    for h in range(2):
        np.savez(
            bundle_dir / "hourly" / f"hour_{h:04d}.npz",
            airdens=np.full((nz, ny, nx), rho1, dtype=np.float32),
        )
        fac = 1.0 + 0.2 * h
        save_aconc_and_aelmo_npz(
            jax_dir / f"aconc_aelmo_hour_{h:04d}.npz",
            gas_aconc=np.full((nz, ny, nx, n_spc), 1.0e-3, dtype=np.float64),
            nr_aconc=np.full((nz, ny, nx, 1), 2.0e-3, dtype=np.float64),
            ddep=np.zeros((ny, nx, n_spc), dtype=np.float64),
            nr_ddep=(nh3_dep_raw * fac)[:, :, None],
            nh3_bidi_emis=emis_raw * fac,
            nh3_bidi_emis_ag=ag_raw * fac,
            nh3_bidi_emis_bio=bio_raw * fac,
            gas_species=model.mech.species,
            nr_species=("NH3",),
        )

    def _mk_nc(path: Path, data_map: dict[str, np.ndarray]) -> None:
        with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
            ds.createDimension("TSTEP", 2)
            ds.createDimension("LAY", 1)
            ds.createDimension("ROW", ny)
            ds.createDimension("COL", nx)
            for k, arr in data_map.items():
                ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = arr

    t_fac = np.array([1.0, 1.2], dtype=np.float64).reshape(2, 1, 1, 1)
    _mk_nc(
        ref_dir / "CCTM_DRYDEP_v6_20220701.nc",
        {
            "NH3": t_fac * (nh3_dep_raw * nh3_scale)[None, None, :, :],
            "NH3_Emis": t_fac * (emis_raw * nh3_scale)[None, None, :, :],
            "NH3_Emis_Ag": t_fac * (ag_raw * nh3_scale)[None, None, :, :],
            "NH3_Emis_Bio": t_fac * (bio_raw * nh3_scale)[None, None, :, :],
            "NH3_Flux": t_fac * ((nh3_dep_raw - emis_raw) * nh3_scale)[None, None, :, :],
        },
    )

    import json

    eval_cfg = tmp_path / "eval_abflux.json"
    eval_cfg.write_text(
        json.dumps(
            {
                "jax_dir": str(jax_dir),
                "ref_dir": str(ref_dir),
                "bundle_dir": str(bundle_dir),
                "output_dir": str(out_dir),
                "dates": "2022-07-01",
                "no_plots": True,
            }
        ),
        encoding="utf-8",
    )
    summary = eval_mod.main([str(eval_cfg)])
    dd = summary["drydep_kg_ha"]
    for key in ("NH3", "NH3_Emis", "NH3_Emis_Ag", "NH3_Emis_Bio", "NH3_Flux"):
        assert key in dd, f"Missing {key} in drydep_kg_ha summary"
        assert abs(dd[key]["nmb_pct"]) < 1.0e-5
        assert dd[key]["rmse"] < 1.0e-7
