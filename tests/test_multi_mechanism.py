"""Phase 6.3 tests: verify parser, kinetics, ROS3, and AD generalize to CB6r5m and CRACMM3."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax._cmaq_data import resolve_cmaq_file
from cmaq_jax.box import CB6r5Model, chem_step
from cmaq_jax.mechparse import parse_def_file
from cmaq_jax.mechparse.rxns_fortran import read_rxns_data_module
from cmaq_jax.solvers.ros3 import ROS3Config

MECHS_DIR = Path(__file__).resolve().parents[1] / "external/CMAQ/CCTM/src/MECHS"

EXTRA_MECHS = [
    ("cb6r5m_ae7_aq", "mech_cb6r5m_ae7_aq.def"),
    ("cracmm2", "mech_cracmm2.def"),
    ("cracmm3", "mech_cracmm3.def"),
]


@pytest.mark.parametrize("mech_dir,def_name", EXTRA_MECHS)
def test_parser_matches_rxns_data(mech_dir, def_name):
    base = MECHS_DIR / mech_dir
    rxns_path = base / "RXNS_DATA_MODULE.F90"
    if not rxns_path.is_file():
        pytest.skip(f"Upstream EPA CMAQ {rxns_path.name} not present")
    mech = parse_def_file(base / def_name)
    fdata = read_rxns_data_module(rxns_path)

    assert mech.n_species == fdata.numb_mech_spc
    assert mech.n_reactions == fdata.nrxns
    assert mech.species == fdata.chemistry_spc
    assert tuple(r.label for r in mech.reactions) == fdata.rxlabel
    assert np.array_equal([r.ktype for r in mech.reactions], fdata.ktype)
    assert np.array_equal([r.iorder for r in mech.reactions], fdata.iorder)
    assert np.array_equal([r.nreact for r in mech.reactions], fdata.nreact)
    assert np.array_equal([r.nprdct for r in mech.reactions], fdata.nprdct)


@pytest.mark.parametrize("mech_dir,def_name", EXTRA_MECHS)
def test_ros3_and_grad_on_other_mechanisms(mech_dir, def_name):
    def_path = resolve_cmaq_file(f"MECHS/{mech_dir}/{def_name}")
    if not def_path.is_file():
        pytest.skip(f"Mechanism definition not bundled: {mech_dir}/{def_name}")
    model = CB6r5Model.from_def(def_path)
    spc = model.mech.species_index

    init = {"O3": 0.040, "NO": 0.020, "NO2": 0.015, "CO": 0.400}
    if "ISO" in spc:
        init["ISO"] = 0.003
    elif "ISOP" in spc:
        init["ISOP"] = 0.003
    y0 = model.make_conc(init)

    rj = jnp.full((len(model.mech.photab),), 0.05, dtype=jnp.float64)
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    config = ROS3Config(rtol=1.0e-3, atol=1.0e-8, max_steps=256)

    def o3_after_15m(y_init):
        y_end = chem_step(
            model.rtab, model.ktab, y_init, 298.15, 1.0, 15000.0, rj, het, 0.0, True, 15.0, config=config
        )
        return y_end[spc["O3"]]

    o3_end, grad_y0 = jax.jit(jax.value_and_grad(o3_after_15m))(y0)
    assert np.isfinite(float(o3_end)) and float(o3_end) > 0.0
    assert np.all(np.isfinite(np.asarray(grad_y0)))
