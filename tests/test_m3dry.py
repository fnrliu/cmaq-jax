"""Fortran-parity, AD-gradient, and physics-invariant tests for M3Dry gas dry deposition."""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.m3dry import (
    M3DryTable,
    compute_mcip_surface_rh_and_resistances,
    load_m3dry_table,
    m3dry_compute_surrogate_vd,
    m3dry_from_mcip,
    soil_wfc_from_sltyp,
)

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_BIN = REPO_ROOT / "reference" / "fortran_m3dry" / "build" / "eval_m3dry"


def _run_fortran_m3dry(
    active_1based: tuple[int, ...],
    cases: list[dict[str, float]],
    wr_avail: bool = True,
) -> np.ndarray:
    if not FORTRAN_BIN.exists():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_BIN}")
    lines = [
        f"{len(cases)} {len(active_1based)} {1 if wr_avail else 0}",
        " ".join(str(i) for i in active_1based),
    ]
    for c in cases:
        vals = [
            c["temp2"], c["tempg"], c["q2"], c["prsfc"], c["ustar"],
            c["ra"], c["rs"], c["lai"], c["veg"], c["z0"],
            c["soim1"], c["wfc"], c["snocov"], c["lwmask"],
            c["ocean"], c["szone"], c["seaice"], c["wr"],
            c["rn"], c["rc"], c["wspd10"],
        ]
        lines.append(" ".join(f"{v:.16e}" for v in vals))
    stdin_str = "\n".join(lines) + "\n"
    proc = subprocess.run(
        [str(FORTRAN_BIN)],
        input=stdin_str,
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


def _diverse_cases() -> list[dict[str, float]]:
    """6 diverse atmospheric/surface regimes covering every branch in m3dry.F."""
    return [
        # 0: Warm dry vegetated land (typical SE US summer afternoon)
        dict(
            temp2=301.5, tempg=304.0, q2=0.014, prsfc=101200.0, ustar=0.45,
            ra=35.0, rs=120.0, lai=4.2, veg=0.85, z0=0.40,
            soim1=0.22, wfc=0.255, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wr=0.0, rn=0.0, rc=0.0, wspd10=3.5,
        ),
        # 1: Humid wet-canopy vegetated land (WR > 0, RH2 > 70% for O3 rcut blend)
        dict(
            temp2=295.0, tempg=296.0, q2=0.0155, prsfc=100500.0, ustar=0.35,
            ra=45.0, rs=180.0, lai=3.5, veg=0.75, z0=0.25,
            soim1=0.30, wfc=0.260, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wr=0.00025, rn=0.1, rc=0.0, wspd10=2.0,
        ),
        # 2: Bare dry land (veg=0, lai=0 — tests smooth AD-safe g_stom & wrmax)
        dict(
            temp2=308.0, tempg=312.0, q2=0.006, prsfc=99000.0, ustar=0.55,
            ra=25.0, rs=5000.0, lai=0.0, veg=0.0, z0=0.02,
            soim1=0.08, wfc=0.195, snocov=0.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wr=0.0, rn=0.0, rc=0.0, wspd10=5.0,
        ),
        # 3: Freezing snow-covered land (tempg < 273.15, snocov = 1, melting snow xm > 0)
        dict(
            temp2=273.6, tempg=270.0, q2=0.0032, prsfc=101800.0, ustar=0.28,
            ra=65.0, rs=5000.0, lai=1.2, veg=0.50, z0=0.15,
            soim1=0.25, wfc=0.322, snocov=1.0, lwmask=1.0,
            ocean=0.0, szone=0.0, seaice=0.0, wr=0.0001, rn=0.0, rc=0.0, wspd10=4.0,
        ),
        # 4: Open ocean (Chang et al. 2004 iodide O3 enhancement, lwmask=0)
        dict(
            temp2=298.5, tempg=299.2, q2=0.017, prsfc=101400.0, ustar=0.32,
            ra=40.0, rs=1.0e30, lai=0.0, veg=0.0, z0=0.0002,
            soim1=0.0, wfc=0.367, snocov=0.0, lwmask=0.0,
            ocean=1.0, szone=0.0, seaice=0.0, wr=0.0, rn=0.0, rc=0.0, wspd10=7.5,
        ),
        # 5: Inland lake / sea-ice water (lwmask=0, ocean=0 -> non-Chang O3 water branch)
        dict(
            temp2=282.0, tempg=281.0, q2=0.006, prsfc=101000.0, ustar=0.22,
            ra=55.0, rs=1.0e30, lai=0.0, veg=0.0, z0=0.0002,
            soim1=0.0, wfc=0.367, snocov=0.0, lwmask=0.0,
            ocean=0.0, szone=0.0, seaice=0.0, wr=0.0, rn=0.0, rc=0.0, wspd10=4.0,
        ),
    ]


@pytest.fixture(scope="module")
def cb6r5_m3dry_table() -> M3DryTable:
    return load_m3dry_table(CB6r5Model.from_def().mech)


def test_m3dry_fortran_parity_wr_avail_and_wesely(cb6r5_m3dry_table: M3DryTable) -> None:
    """Verify exact float64 parity against untouched CMAQ m3dry.F + hlconst.F."""
    cases = _diverse_cases()
    arr = lambda k: jnp.array([c[k] for c in cases], dtype=jnp.float64)

    qss_grnd, rh2, ra, rs = compute_mcip_surface_rh_and_resistances(
        temp2=arr("temp2"),
        tempg=arr("tempg"),
        q2=arr("q2"),
        prsfc=arr("prsfc"),
        ra=arr("ra"),
        rs=arr("rs"),
    )

    # 1) WR_AVAIL = True (standard WRF/PX 12SE1)
    vd_jax_wr = np.asarray(
        m3dry_compute_surrogate_vd(
            cb6r5_m3dry_table,
            temp2=arr("temp2"),
            tempg=arr("tempg"),
            q2=arr("q2"),
            qss_grnd=qss_grnd,
            rh2=rh2,
            ustar=arr("ustar"),
            ra=ra,
            rs=rs,
            lai=arr("lai"),
            veg=arr("veg"),
            z0=arr("z0"),
            soim1=arr("soim1"),
            wfc=arr("wfc"),
            snocov=arr("snocov"),
            lwmask=arr("lwmask"),
            ocean=arr("ocean"),
            szone=arr("szone"),
            seaice=arr("seaice"),
            wr=arr("wr"),
        )
    )
    vd_fort_wr = _run_fortran_m3dry(cb6r5_m3dry_table.surr_depvvars_idx, cases, wr_avail=True)

    rel_err_wr = np.max(np.abs(vd_jax_wr - vd_fort_wr) / np.maximum(np.abs(vd_fort_wr), 1.0e-30))
    assert rel_err_wr < 1.0e-12, f"WR_AVAIL=True M3Dry max rel err {rel_err_wr:.3e}"

    # 2) WR_AVAIL = False (Wesely precip/dew wetness fallback)
    vd_jax_nowr = np.asarray(
        m3dry_compute_surrogate_vd(
            cb6r5_m3dry_table,
            temp2=arr("temp2"),
            tempg=arr("tempg"),
            q2=arr("q2"),
            qss_grnd=qss_grnd,
            rh2=rh2,
            ustar=arr("ustar"),
            ra=ra,
            rs=rs,
            lai=arr("lai"),
            veg=arr("veg"),
            z0=arr("z0"),
            soim1=arr("soim1"),
            wfc=arr("wfc"),
            snocov=arr("snocov"),
            lwmask=arr("lwmask"),
            ocean=arr("ocean"),
            szone=arr("szone"),
            seaice=arr("seaice"),
            wr=None,
            rn=arr("rn"),
            rc=arr("rc"),
            wspd10=arr("wspd10"),
        )
    )
    vd_fort_nowr = _run_fortran_m3dry(cb6r5_m3dry_table.surr_depvvars_idx, cases, wr_avail=False)

    rel_err_nowr = np.max(
        np.abs(vd_jax_nowr - vd_fort_nowr) / np.maximum(np.abs(vd_fort_nowr), 1.0e-30)
    )
    assert rel_err_nowr < 1.0e-12, f"WR_AVAIL=False M3Dry max rel err {rel_err_nowr:.3e}"


def test_m3dry_grad_vs_finite_difference(cb6r5_m3dry_table: M3DryTable) -> None:
    """Verify jax.grad parity against central FD across land, bare, snow, and ocean cells."""
    cases = _diverse_cases()
    # Slightly shift tempg on case 3 away from 273.15 K discontinuity if needed (already 270.0 K)
    # and slightly perturb case 1 wr so delta < 1.0 (not at clip boundary)
    cases[1]["wr"] = 0.00018

    def loss_fn(temp2, ustar, ra, rs, lai, soim1, wr):
        vd_gas, vd_nr = m3dry_from_mcip(
            cb6r5_m3dry_table,
            temp2=temp2,
            tempg=jnp.array([c["tempg"] for c in cases], dtype=jnp.float64),
            q2=jnp.array([c["q2"] for c in cases], dtype=jnp.float64),
            prsfc=jnp.array([c["prsfc"] for c in cases], dtype=jnp.float64),
            ustar=ustar,
            ra=ra,
            rs=rs,
            lai=lai,
            veg=jnp.array([c["veg"] for c in cases], dtype=jnp.float64),
            z0=jnp.array([c["z0"] for c in cases], dtype=jnp.float64),
            soim1=soim1,
            wfc=jnp.array([c["wfc"] for c in cases], dtype=jnp.float64),
            snocov=jnp.array([c["snocov"] for c in cases], dtype=jnp.float64),
            lwmask=jnp.array([c["lwmask"] for c in cases], dtype=jnp.float64),
            ocean=jnp.array([c["ocean"] for c in cases], dtype=jnp.float64),
            szone=jnp.array([c["szone"] for c in cases], dtype=jnp.float64),
            seaice=jnp.array([c["seaice"] for c in cases], dtype=jnp.float64),
            wr=wr,
        )
        return jnp.sum(vd_gas) + jnp.sum(vd_nr)

    inputs = (
        jnp.array([c["temp2"] for c in cases], dtype=jnp.float64),
        jnp.array([c["ustar"] for c in cases], dtype=jnp.float64),
        jnp.array([c["ra"] for c in cases], dtype=jnp.float64),
        jnp.array([c["rs"] for c in cases], dtype=jnp.float64),
        jnp.array([c["lai"] for c in cases], dtype=jnp.float64),
        jnp.array([c["soim1"] for c in cases], dtype=jnp.float64),
        jnp.array([c["wr"] for c in cases], dtype=jnp.float64),
    )
    grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5, 6))(*inputs)
    names = ("temp2", "ustar", "ra", "rs", "lai", "soim1", "wr")
    eps_list = (1.0e-5, 1.0e-6, 1.0e-4, 1.0e-3, 1.0e-5, 1.0e-6, 1.0e-8)

    for k, (name, g, eps) in enumerate(zip(names, grads, eps_list)):
        g_np = np.asarray(g)
        assert np.all(np.isfinite(g_np)), f"Non-finite gradient for {name}: {g_np}"
        # Check FD on interior differentiable entries (avoid lai=0 / wr=0 one-sided kink)
        for i in range(len(cases)):
            if name == "lai" and cases[i]["lai"] == 0.0:
                continue
            if name == "wr" and cases[i]["wr"] == 0.0:
                continue
            x_plus = inputs[k].at[i].add(eps)
            x_minus = inputs[k].at[i].add(-eps)
            args_p = list(inputs)
            args_m = list(inputs)
            args_p[k] = x_plus
            args_m[k] = x_minus
            fd = float((loss_fn(*args_p) - loss_fn(*args_m)) / (2.0 * eps))
            np.testing.assert_allclose(
                g_np[i], fd, rtol=1.0e-6, atol=1.0e-10,
                err_msg=f"Grad mismatch for {name}[{i}]: ad={g_np[i]} vs fd={fd}",
            )


def test_m3dry_physics_invariants(cb6r5_m3dry_table: M3DryTable) -> None:
    """Verify positivity, aerodynamic ceiling, zero-Vd radicals, and HNO3 > O3 > NO ordering."""
    cases = _diverse_cases()
    arr = lambda k: jnp.array([c[k] for c in cases], dtype=jnp.float64)
    vd_gas, vd_nr = m3dry_from_mcip(
        cb6r5_m3dry_table,
        temp2=arr("temp2"),
        tempg=arr("tempg"),
        q2=arr("q2"),
        prsfc=arr("prsfc"),
        ustar=arr("ustar"),
        radyni=1.0 / arr("ra"),
        rstomi=1.0 / arr("rs"),
        lai=arr("lai"),
        veg=arr("veg"),
        z0=arr("z0"),
        soim1=arr("soim1"),
        wfc=jnp.asarray(soil_wfc_from_sltyp(np.array([4, 5, 3, 8, 14, 14]))),
        snocov=arr("snocov"),
        lwmask=arr("lwmask"),
        ocean=arr("ocean"),
        szone=arr("szone"),
        seaice=arr("seaice"),
        wr=arr("wr"),
    )
    vd_gas_np = np.asarray(vd_gas)
    vd_nr_np = np.asarray(vd_nr)

    assert np.all(np.isfinite(vd_gas_np)) and np.all(vd_gas_np >= 0.0)
    assert np.all(np.isfinite(vd_nr_np)) and np.all(vd_nr_np >= 0.0)

    # Aerodynamic ceiling: Vd <= 1 / RA for every species (with fac <= 1)
    ra_np = np.asarray(arr("ra"))[:, None]
    assert np.all(vd_gas_np <= 1.0 / ra_np + 1.0e-12)
    assert np.all(vd_nr_np <= 1.0 / ra_np + 1.0e-12)

    # Non-depositing short-lived radicals have exactly zero Vd
    gas_idx = {name: i for i, name in enumerate(cb6r5_m3dry_table.gas_names)}
    for rad in ("OH", "HO2", "O", "O1D"):
        assert np.all(vd_gas_np[:, gas_idx[rad]] == 0.0)

    # Physical ordering on warm vegetated land (case 0): HNO3 >> O3 >> NO
    assert vd_gas_np[0, gas_idx["HNO3"]] > vd_gas_np[0, gas_idx["O3"]] > vd_gas_np[0, gas_idx["NO"]] > 0.0
    # NH3 deposits actively in NR
    nr_idx = {name: i for i, name in enumerate(cb6r5_m3dry_table.nr_names)}
    assert vd_nr_np[0, nr_idx["NH3"]] > 1.0e-3
    # Ocean Chang iodide enhancement makes O3 deposit faster over open ocean (case 4) than lake (case 5)
    assert vd_gas_np[4, gas_idx["O3"]] > vd_gas_np[5, gas_idx["O3"]]
