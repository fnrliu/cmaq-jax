"""Fortran-parity, AD-gradient, and physics-invariant tests for AERO_DEPV."""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import AeroState, AeroTable, load_aero_table
from cmaq_jax.aero_depv import compute_aero_depv, get_aero_depv_moments

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_BIN = REPO_ROOT / "reference" / "fortran_aero_depv" / "build" / "eval_aero_depv"


def _run_fortran_aero_depv(
    cases: list[dict],
    n_lufrac: int,
) -> np.ndarray:
    if not FORTRAN_BIN.exists():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_BIN}")
    lines = [f"{len(cases)} {n_lufrac}"]
    for c in cases:
        met_vals = [
            c["temp2"], c["prsfc"], c["dens1"], c["ustar"], c["ra"],
            c["lai"], c["veg"], c["lwmask"], c["seaice"], c["wspd10"], c["tseasfc"],
        ]
        aero_vals = [*c["dg"], *c["lnsg"], *c["pdens"]]
        lines.append(" ".join(f"{v:.16e}" for v in met_vals))
        lines.append(" ".join(f"{v:.16e}" for v in aero_vals))
        lines.append(" ".join(f"{v:.16e}" for v in c["lufrac"]))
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


def _make_cases(n_lufrac: int) -> list[dict]:
    lu_forest = np.zeros(n_lufrac, dtype=np.float64)
    lu_grass_urban = np.zeros(n_lufrac, dtype=np.float64)
    lu_bare = np.zeros(n_lufrac, dtype=np.float64)
    lu_water = np.zeros(n_lufrac, dtype=np.float64)
    if n_lufrac == 40:
        lu_forest[0] = 0.6; lu_forest[28] = 0.4  # needleleaf + evergreen
        lu_grass_urban[9] = 0.5; lu_grass_urban[24] = 0.5  # grass + urban
        lu_bare[15] = 1.0
        lu_water[16] = 1.0
    elif n_lufrac == 20:
        lu_forest[0] = 0.7; lu_forest[3] = 0.3
        lu_grass_urban[9] = 0.6; lu_grass_urban[12] = 0.4
        lu_bare[15] = 1.0
        lu_water[16] = 1.0
    else:  # USGS24
        lu_forest[13] = 0.6; lu_forest[10] = 0.4
        lu_grass_urban[6] = 0.5; lu_grass_urban[0] = 0.5
        lu_bare[18] = 1.0
        lu_water[15] = 1.0

    dg_std = [2.5e-8, 1.4e-7, 2.5e-6]
    lnsg_std = [np.log(1.7), np.log(2.0), np.log(2.2)]
    pdens_std = [1650.0, 1750.0, 2200.0]

    return [
        # 0: Vegetated forest land
        dict(
            temp2=299.0, prsfc=101000.0, dens1=1.18, ustar=0.48, ra=32.0,
            lai=4.5, veg=0.88, lwmask=1.0, seaice=0.0, wspd10=4.2, tseasfc=300.0,
            dg=dg_std, lnsg=lnsg_std, pdens=pdens_std, lufrac=lu_forest,
        ),
        # 1: Mixed grass/urban land
        dict(
            temp2=293.0, prsfc=100200.0, dens1=1.20, ustar=0.36, ra=44.0,
            lai=1.8, veg=0.45, lwmask=1.0, seaice=0.0, wspd10=3.1, tseasfc=295.0,
            dg=[1.8e-8, 1.1e-7, 3.2e-6], lnsg=[np.log(1.65), np.log(1.95), np.log(2.15)],
            pdens=[1500.0, 1700.0, 2400.0], lufrac=lu_grass_urban,
        ),
        # 2: Bare land (veg=0, fnv=1)
        dict(
            temp2=306.0, prsfc=98500.0, dens1=1.12, ustar=0.52, ra=28.0,
            lai=0.2, veg=0.0, lwmask=1.0, seaice=0.0, wspd10=5.8, tseasfc=310.0,
            dg=dg_std, lnsg=lnsg_std, pdens=pdens_std, lufrac=lu_bare,
        ),
        # 3: Warm open ocean with whitecaps (lwmask=0, seaice=0)
        dict(
            temp2=297.0, prsfc=101500.0, dens1=1.19, ustar=0.38, ra=38.0,
            lai=0.0, veg=0.0, lwmask=0.0, seaice=0.0, wspd10=8.5, tseasfc=298.5,
            dg=[3.0e-8, 1.8e-7, 4.0e-6], lnsg=lnsg_std, pdens=[1600.0, 1800.0, 2100.0],
            lufrac=lu_water,
        ),
        # 4: Ice-covered water (seaice=0.9 -> no whitecap enhancement)
        dict(
            temp2=265.0, prsfc=102000.0, dens1=1.34, ustar=0.25, ra=60.0,
            lai=0.0, veg=0.0, lwmask=0.0, seaice=0.9, wspd10=6.0, tseasfc=266.0,
            dg=dg_std, lnsg=lnsg_std, pdens=pdens_std, lufrac=lu_water,
        ),
    ]


@pytest.mark.parametrize("n_lufrac", [40, 20, 24])
def test_aero_depv_fortran_parity_all_lu_schemes(n_lufrac: int) -> None:
    """Verify float64 parity against untouched CMAQ aero_depv.F (GETDEP_V) for NLCD40, MODIS20, USGS24."""
    cases = _make_cases(n_lufrac)
    arr = lambda k: jnp.array([c[k] for c in cases], dtype=jnp.float64)

    vd_num, vd_srf, vd_mass = get_aero_depv_moments(
        dg=arr("dg"),
        lnsg=arr("lnsg"),
        pdens=arr("pdens"),
        temp2=arr("temp2"),
        prsfc=arr("prsfc"),
        dens1=arr("dens1"),
        ustar=arr("ustar"),
        ra=arr("ra"),
        lai=arr("lai"),
        veg=arr("veg"),
        lwmask=arr("lwmask"),
        seaice=arr("seaice"),
        wspd10=arr("wspd10"),
        tseasfc=arr("tseasfc"),
        lufrac=arr("lufrac"),
    )
    # Match Fortran order: VDN(1..3), VDM(1..3), VDS(1..3)
    vd_jax = np.concatenate([np.asarray(vd_num), np.asarray(vd_mass), np.asarray(vd_srf)], axis=-1)
    vd_fort = _run_fortran_aero_depv(cases, n_lufrac)

    rel_err = np.max(np.abs(vd_jax - vd_fort) / np.maximum(np.abs(vd_fort), 1.0e-30))
    assert rel_err < 1.0e-11, f"n_lufrac={n_lufrac} AERO_DEPV max rel err {rel_err:.3e}"


def test_aero_depv_end_to_end_grad_and_invariants() -> None:
    """Verify full compute_aero_depv (through getpar) jax.grad vs FD and physics invariants."""
    table: AeroTable = load_aero_table()
    cases = _make_cases(40)
    n_cells = len(cases)
    arr = lambda k: jnp.array([c[k] for c in cases], dtype=jnp.float64)

    # Construct realistic modal surface AeroState across all 5 cells
    aero_cell = AeroState.from_dict(
        table,
        {
            "ASO4I": 0.4, "ANH4I": 0.15, "APOCI": 0.3, "AECI": 0.1,
            "ASO4J": 3.5, "ANO3J": 1.2, "ANH4J": 1.5, "APOCJ": 2.5, "AECJ": 0.5, "AH2OJ": 2.0,
            "ASOIL": 8.0, "ACORS": 4.0, "ASEACAT": 2.0, "AH2OK": 1.0,
        },
        num=(4.0e9, 1.5e9, 8.0e5),
        srf=(3.0e-5, 1.4e-4, 2.5e-5),
    )
    aero_sfc = AeroState(
        mass=jnp.broadcast_to(aero_cell.mass, (n_cells,) + aero_cell.mass.shape).copy(),
        num=jnp.broadcast_to(aero_cell.num, (n_cells,) + aero_cell.num.shape).copy(),
        srf=jnp.broadcast_to(aero_cell.srf, (n_cells,) + aero_cell.srf.shape).copy(),
    )

    def loss_fn(mass, num, srf, temp2, ustar, ra, lai, wspd10):
        st = AeroState(mass=mass, num=num, srf=srf)
        vd = compute_aero_depv(
            table,
            st,
            temp2=temp2,
            prsfc=arr("prsfc"),
            dens1=arr("dens1"),
            ustar=ustar,
            ra=ra,
            lai=lai,
            veg=arr("veg"),
            lwmask=arr("lwmask"),
            seaice=arr("seaice"),
            wspd10=wspd10,
            tseasfc=arr("tseasfc"),
            lufrac=arr("lufrac"),
        )
        return jnp.sum(vd.num) + jnp.sum(vd.srf) + jnp.sum(vd.mass)

    inputs = (
        aero_sfc.mass,
        aero_sfc.num,
        aero_sfc.srf,
        arr("temp2"),
        arr("ustar"),
        arr("ra"),
        arr("lai"),
        arr("wspd10"),
    )
    grads = jax.grad(loss_fn, argnums=tuple(range(len(inputs))))(*inputs)
    for idx, g in enumerate(grads):
        assert np.all(np.isfinite(np.asarray(g))), f"Non-finite gradient at arg {idx}"

    # Finite-difference check on scalar meteorology and aerosol moments (cell 0: forest, cell 3: ocean)
    checks = [
        (3, (0,), 1.0e-4, "temp2[0]"),
        (4, (0,), 1.0e-5, "ustar[0]"),
        (5, (0,), 1.0e-3, "ra[0]"),
        (6, (0,), 1.0e-4, "lai[0]"),
        (7, (3,), 1.0e-4, "wspd10[3]"),
        (1, (0, 1), 1.0e4, "num[0, J]"),
        (2, (0, 2), 1.0e-9, "srf[0, K]"),
        (0, (0, table.aso4_idx, 1), 1.0e-4, "mass[0, ASO4J]"),
    ]
    for arg_i, sl, eps, label in checks:
        x = inputs[arg_i]
        xp = x.at[sl].add(eps)
        xm = x.at[sl].add(-eps)
        ap = list(inputs); ap[arg_i] = xp
        am = list(inputs); am[arg_i] = xm
        fd = float((loss_fn(*ap) - loss_fn(*am)) / (2.0 * eps))
        ad = float(grads[arg_i][sl])
        np.testing.assert_allclose(ad, fd, rtol=1.0e-5, atol=1.0e-10, err_msg=f"Grad mismatch {label}")

    # Physics invariants
    vd = compute_aero_depv(
        table,
        aero_sfc,
        temp2=arr("temp2"),
        prsfc=arr("prsfc"),
        dens1=arr("dens1"),
        ustar=arr("ustar"),
        ra=arr("ra"),
        lai=arr("lai"),
        veg=arr("veg"),
        lwmask=arr("lwmask"),
        seaice=arr("seaice"),
        wspd10=arr("wspd10"),
        tseasfc=arr("tseasfc"),
        lufrac=arr("lufrac"),
    )
    vd_num_np = np.asarray(vd.num)
    vd_srf_np = np.asarray(vd.srf)
    vd_mass_np = np.asarray(vd.mass)
    assert np.all(np.isfinite(vd_num_np)) and np.all(vd_num_np > 0.0)
    assert np.all(np.isfinite(vd_srf_np)) and np.all(vd_srf_np > 0.0)
    assert np.all(np.isfinite(vd_mass_np)) and np.all(vd_mass_np >= 0.0)

    # Inactive mode slots must be identically zero
    inactive = ~np.asarray(table.mode_present)
    assert np.all(vd_mass_np[:, inactive] == 0.0)

    # Coarse-mode mass deposition velocity (gravitational settling + impaction) exceeds accumulation-mode mass Vd
    vd_mass_j = vd_mass_np[:, table.aso4_idx, 1]
    vd_mass_k = vd_mass_np[:, table.aso4_idx, 2]
    assert np.all(vd_mass_k > vd_mass_j)

    # Open ocean with whitecaps (case 3) has larger Aitken number Vd than ice-covered water (case 4)
    assert vd_num_np[3, 0] > vd_num_np[4, 0]
