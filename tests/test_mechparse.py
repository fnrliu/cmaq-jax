"""Phase 1 tests: verify `.def` parser against CMAQ v6.0 `RXNS_DATA_MODULE.F90`."""

from pathlib import Path

import numpy as np
import pytest

from cmaq_jax._cmaq_data import resolve_cmaq_file
from cmaq_jax.mechparse import parse_def_file
from cmaq_jax.mechparse.rxns_fortran import read_rxns_data_module

CMAQ_MECH_DIR = (
    Path(__file__).resolve().parents[1]
    / "external"
    / "CMAQ"
    / "CCTM"
    / "src"
    / "MECHS"
    / "cb6r5_ae7_aq"
)
DEF_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/mech_cb6r5_ae7_aq.def")
RXNS_DATA_PATH = CMAQ_MECH_DIR / "RXNS_DATA_MODULE.F90"


@pytest.fixture(scope="module")
def mech():
    return parse_def_file(DEF_PATH)


@pytest.fixture(scope="module")
def fortran_data():
    if not RXNS_DATA_PATH.is_file():
        pytest.skip("Upstream EPA CMAQ RXNS_DATA_MODULE.F90 not present")
    return read_rxns_data_module(RXNS_DATA_PATH)


def test_standalone_bundled_cb6r5_def_parse(mech):
    """Verify bundled CB6r5_AE7_AQ .def parses cleanly without external/CMAQ."""
    assert mech.name == "CB6R5_AE7_AQ"
    assert mech.kunits == 2
    assert mech.n_species == 155
    assert mech.n_reactions == 361
    assert len(mech.photab) == 32
    assert len(mech.hetero) == 28
    assert "O3" in mech.species_index and "NO2" in mech.species_index


def test_dimensions_and_metadata(mech, fortran_data):
    assert mech.name == fortran_data.mechname == "CB6R5_AE7_AQ"
    assert mech.kunits == 2
    assert mech.n_species == fortran_data.numb_mech_spc == 155
    assert mech.n_reactions == fortran_data.nrxns == 361
    assert len(mech.photab) == fortran_data.nphotab == 32
    assert len(mech.hetero) == fortran_data.nhetero == 28


def test_species_list_exact_order(mech, fortran_data):
    assert mech.species == fortran_data.chemistry_spc


def test_reaction_labels_exact_order(mech, fortran_data):
    parsed_labels = tuple(r.label for r in mech.reactions)
    assert parsed_labels == fortran_data.rxlabel


def test_ktype_iorder_nreact_nprdct(mech, fortran_data):
    assert np.array_equal([r.ktype for r in mech.reactions], fortran_data.ktype)
    assert np.array_equal([r.iorder for r in mech.reactions], fortran_data.iorder)
    assert np.array_equal([r.nreact for r in mech.reactions], fortran_data.nreact)
    assert np.array_equal([r.nprdct for r in mech.reactions], fortran_data.nprdct)


def test_reactants_products_and_stoichiometry(mech, fortran_data):
    spc_idx = mech.species_index
    for r in mech.reactions:
        i = r.index
        # Reactants (IRR columns 0..2, 1-based species indices)
        parsed_r = [spc_idx[s] + 1 for s in r.reactants]
        f_r = [int(fortran_data.irr[i, k]) for k in range(fortran_data.nreact[i])]
        assert parsed_r == f_r, f"Reactants mismatch in <{r.label}>: {parsed_r} != {f_r}"

        # Products (IRR columns 3.., SC columns 0..)
        parsed_p = [spc_idx[s] + 1 for _, s in r.products]
        f_p = [
            int(fortran_data.irr[i, 3 + k]) for k in range(fortran_data.nprdct[i])
        ]
        assert parsed_p == f_p, f"Products mismatch in <{r.label}>: {parsed_p} != {f_p}"

        parsed_sc = np.array([c for c, _ in r.products], dtype=np.float64)
        f_sc = fortran_data.sc[i, : fortran_data.nprdct[i]]
        np.testing.assert_allclose(
            parsed_sc, f_sc, rtol=1e-12, atol=1e-15, err_msg=f"SC mismatch in <{r.label}>"
        )


def test_rtdat_and_rfdat(mech, fortran_data):
    # chemmech writes RTDAT/RFDAT with 5 significant digits (ES11.4),
    # so we check relative agreement within 1e-4 (e.g. 9.48816e-6 -> 9.4882e-6,
    # 10.7435 -> 1.0743e+1).
    parsed_rtdat = np.array([r.rtdat for r in mech.reactions], dtype=np.float64).T
    np.testing.assert_allclose(parsed_rtdat, fortran_data.rtdat, rtol=1e-4, atol=0.0)

    falloff_rxns = [r for r in mech.reactions if r.rfdat is not None]
    assert len(falloff_rxns) == fortran_data.nfalloff == 24
    assert np.array_equal([r.index + 1 for r in falloff_rxns], fortran_data.irrfall)

    parsed_rfdat = np.array([r.rfdat for r in falloff_rxns], dtype=np.float64).T
    np.testing.assert_allclose(parsed_rfdat, fortran_data.rfdat, rtol=1e-4, atol=0.0)


def test_photolysis_and_hetero_tables(mech, fortran_data):
    assert mech.photab == fortran_data.photab
    assert mech.hetero == fortran_data.hetero

    phot_idx = mech.photab_index
    phot_rxns = [r for r in mech.reactions if r.ktype == 0]
    assert len(phot_rxns) == fortran_data.nmphot == 41
    for row, r in enumerate(phot_rxns):
        assert r.index + 1 == fortran_data.iph[row, 0]
        assert phot_idx[r.phot_name] + 1 == fortran_data.iph[row, 1]

    het_idx = mech.hetero_index
    het_rxns = [r for r in mech.reactions if r.ktype == -1]
    assert len(het_rxns) == fortran_data.mhetero == 30
    for row, r in enumerate(het_rxns):
        assert r.index + 1 == fortran_data.ihetero[row, 0]
        assert het_idx[r.het_name] + 1 == fortran_data.ihetero[row, 1]


def test_constant_species_and_rxn_pointers(mech, fortran_data):
    assert mech.constants == fortran_data.constants
    assert np.array_equal(
        [i + 1 for i in mech.const_rxn_indices("M")], fortran_data.nrxwm
    )
    assert np.array_equal(
        [i + 1 for i in mech.const_rxn_indices("H2O")], fortran_data.nrxww
    )
    assert np.array_equal(
        [i + 1 for i in mech.const_rxn_indices("O2")], fortran_data.nrxwo2
    )
    assert np.array_equal(
        [i + 1 for i in mech.const_rxn_indices("N2")], fortran_data.nrxwn2
    )
    assert np.array_equal(
        [i + 1 for i in mech.const_rxn_indices("CH4")], fortran_data.nrxwch4
    )
    assert np.array_equal(
        [i + 1 for i in mech.const_rxn_indices("H2")], fortran_data.nrxwh2
    )
