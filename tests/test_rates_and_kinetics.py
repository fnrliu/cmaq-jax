"""Phase 2 tests: JAX rate constants vs Fortran CALC_RCONST, tendencies, and Jacobian."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax._cmaq_data import resolve_cmaq_file
from cmaq_jax.kinetics import build_kinetics_table, jacobian, reaction_rates, tendencies
from cmaq_jax.mechparse import parse_def_file
from cmaq_jax.rates import build_rate_table, calc_rconst

ROOT = Path(__file__).resolve().parents[1]
DEF_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/mech_cb6r5_ae7_aq.def")
FORTRAN_BIN = ROOT / "reference/fortran_box/build/eval_rconst"

# Reactions where CMAQ's chemmech rounded >5-digit `.def` parameters to ES11.4 in RXNS_FUNC_MODULE.F90
CHEMMECH_ROUNDED_LABELS = {
    "HAL_Ozone",
    "OLIG_AROMATIC1",
    "OLIG_AROMATIC2",
    "OLIG_AROMATIC3",
    "OLIG_ISOPRENE1",
    "OLIG_ISOPRENE2",
    "OLIG_SESQT1",
}


@pytest.fixture(scope="module")
def mech():
    return parse_def_file(DEF_PATH)


@pytest.fixture(scope="module")
def rtab(mech):
    return build_rate_table(mech)


@pytest.fixture(scope="module")
def ktab(mech):
    return build_kinetics_table(mech)


def _run_fortran_rconst(
    tmp_path: Path,
    temp: np.ndarray,
    pres: np.ndarray,
    h2o: np.ndarray,
    seawater: np.ndarray,
    rj: np.ndarray,
    het: np.ndarray,
    lsunlight: bool,
) -> np.ndarray:
    if not FORTRAN_BIN.exists():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_BIN}")
    ncase = len(temp)
    in_file = tmp_path / f"rconst_in_{int(lsunlight)}.bin"
    out_file = tmp_path / f"rconst_out_{int(lsunlight)}.bin"

    with open(in_file, "wb") as f:
        f.write(struct.pack("<ii", ncase, int(lsunlight)))
        np.ascontiguousarray(temp, dtype=np.float64).tofile(f)
        np.ascontiguousarray(pres, dtype=np.float64).tofile(f)
        np.ascontiguousarray(h2o, dtype=np.float64).tofile(f)
        np.ascontiguousarray(seawater, dtype=np.float64).tofile(f)
        np.ascontiguousarray(rj, dtype=np.float64).tofile(f)
        np.ascontiguousarray(het, dtype=np.float64).tofile(f)

    subprocess.run([str(FORTRAN_BIN), str(in_file), str(out_file)], check=True)
    return np.fromfile(out_file, dtype=np.float64).reshape(ncase, -1)


@pytest.mark.parametrize("lsunlight", [True, False])
def test_calc_rconst_matches_fortran(mech, rtab, tmp_path, lsunlight):
    rng = np.random.default_rng(42)
    # Cover surface to upper troposphere, dry to humid, land & ocean
    temp = np.array([210.0, 250.0, 273.15, 298.15, 315.0, 330.0], dtype=np.float64)
    pres = np.array([0.2, 0.5, 0.85, 1.0, 1.02, 0.95], dtype=np.float64)
    h2o = np.array([100.0, 2000.0, 8000.0, 15000.0, 30000.0, 5000.0], dtype=np.float64)
    seawater = np.array([0.0, 0.0005, 0.002, 0.5, 1.0, 0.0], dtype=np.float64)
    ncase = len(temp)
    rj = rng.uniform(1e-5, 0.5, size=(ncase, rtab.n_photab))
    het = rng.uniform(1e-6, 1e-1, size=(ncase, rtab.n_hetero))

    rki_fortran = _run_fortran_rconst(
        tmp_path, temp, pres, h2o, seawater, rj, het, lsunlight
    )

    batched_calc = jax.jit(
        jax.vmap(calc_rconst, in_axes=(None, 0, 0, 0, 0, 0, 0, None))
    )
    rki_jax = np.asarray(
        batched_calc(rtab, temp, pres, h2o, rj, het, seawater, lsunlight)
    )

    assert rki_jax.shape == rki_fortran.shape == (ncase, mech.n_reactions)

    exact_mask = np.array(
        [r.label not in CHEMMECH_ROUNDED_LABELS for r in mech.reactions]
    )
    rounded_mask = ~exact_mask

    # Machine-precision agreement on all reactions without chemmech 5-digit truncation
    np.testing.assert_allclose(
        rki_jax[:, exact_mask],
        rki_fortran[:, exact_mask],
        rtol=1e-12,
        atol=0.0,
    )
    # 5-sig-fig agreement on the 7 reactions truncated by chemmech's ES11.4 output
    np.testing.assert_allclose(
        rki_jax[:, rounded_mask],
        rki_fortran[:, rounded_mask],
        rtol=1e-3,
        atol=0.0,
    )


def test_analytic_jacobian_matches_jacfwd(mech, rtab, ktab):
    rng = np.random.default_rng(123)
    rj = jnp.asarray(rng.uniform(1e-5, 0.5, size=(rtab.n_photab,)), dtype=jnp.float64)
    het = jnp.asarray(rng.uniform(1e-6, 1e-2, size=(rtab.n_hetero,)), dtype=jnp.float64)
    rki = calc_rconst(rtab, 298.15, 1.0, 15000.0, rj, het, seawater=0.5, lsunlight=True)

    # Strictly positive random concentrations across realistic atmospheric dynamic range
    conc = jnp.asarray(10.0 ** rng.uniform(-9.0, -1.0, size=(mech.n_species,)), dtype=jnp.float64)

    jac_analytic = jax.jit(jacobian)(ktab, conc, rki)
    jac_ad = jax.jit(jax.jacfwd(lambda c: tendencies(ktab, c, rki)))(conc)

    np.testing.assert_allclose(
        np.asarray(jac_analytic), np.asarray(jac_ad), rtol=1e-12, atol=1e-15
    )


def test_kinetics_jit_and_vmap(mech, rtab, ktab):
    rng = np.random.default_rng(7)
    n_cells = 16
    temp = jnp.full((n_cells,), 298.15)
    pres = jnp.full((n_cells,), 1.0)
    h2o = jnp.full((n_cells,), 15000.0)
    rj = jnp.asarray(rng.uniform(0.0, 0.5, size=(n_cells, rtab.n_photab)))
    het = jnp.zeros((n_cells, rtab.n_hetero))
    seawater = jnp.zeros((n_cells,))
    conc = jnp.asarray(rng.uniform(1e-8, 1e-2, size=(n_cells, mech.n_species)))

    rki_batch = jax.vmap(calc_rconst, in_axes=(None, 0, 0, 0, 0, 0, 0, None))(
        rtab, temp, pres, h2o, rj, het, seawater, True
    )
    rxrat_batch = jax.jit(jax.vmap(reaction_rates, in_axes=(None, 0, 0)))(
        ktab, conc, rki_batch
    )
    dcdt_batch = jax.jit(jax.vmap(tendencies, in_axes=(None, 0, 0)))(
        ktab, conc, rki_batch
    )

    assert rxrat_batch.shape == (n_cells, mech.n_reactions)
    assert dcdt_batch.shape == (n_cells, mech.n_species)
    assert np.all(np.isfinite(np.asarray(dcdt_batch)))
