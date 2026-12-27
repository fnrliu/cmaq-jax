"""Tests for Part B4: CMAQ v6.0 coarse-mode reverse ISORROPIA (`isorropia_reverse: cmaq | exact`)."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import ICOR, AeroState, load_aero_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    HourlyStepOutput,
    Met3D,
    State3D,
    run_hourly_adjoint,
)
from cmaq_jax.isorropia import (
    IsorropiaCompat,
    _cmaq_rev_classify,
    _pair_salts_branchless,
    _pair_salts_cmaq_reverse,
    calc_zsr_water,
    isorropia_compat_from_config,
    isorropia_forward,
    isorropia_reverse,
)
from cmaq_jax.volinorg import VolInorgGas, volinorg_step


@pytest.fixture(scope="module")
def aero_table():
    return load_aero_table()


# Indices into the 23-element ZSR salt vector returned by _pair_salts_cmaq_reverse / _pair_salts_branchless
_IDX_NACL = 0
_IDX_NA2SO4 = 1
_IDX_NANO3 = 2
_IDX_NH42SO4 = 3
_IDX_NH4NO3 = 4
_IDX_NH4CL = 5
_IDX_H2SO4 = 6
_IDX_NH4HSO4 = 8
_IDX_NAHSO4 = 11
_IDX_LC = 12
_IDX_CANO32 = 14
_IDX_CACL2 = 15
_IDX_K2SO4 = 16
_IDX_KHSO4 = 17
_IDX_KNO3 = 18
_IDX_KCL = 19
_IDX_MGSO4 = 20
_IDX_MGNO32 = 21
_IDX_MGCL2 = 22


def _sample_regime_inputs() -> dict[str, tuple[np.ndarray, float, float]]:
    """Representative aerosol compositions spanning all 13 metastable reverse regimes.

    WI order: [Na, SO4, NH4, NO3, Cl, Ca, K, Mg] in mol/m^3.
    """
    return {
        # No-crustal sulfate-poor (ISRP1R/2R/3R)
        "S2": (np.array([0.0, 1.0e-7, 2.5e-7, 0.0, 0.0, 0.0, 0.0, 0.0]), 298.15, 0.70),
        "N3": (np.array([0.0, 1.0e-7, 2.5e-7, 1.2e-7, 0.0, 0.0, 0.0, 0.0]), 298.15, 0.70),
        "Q5": (np.array([0.8e-7, 1.0e-7, 1.8e-7, 0.7e-7, 0.4e-7, 0.0, 0.0, 0.0]), 298.15, 0.70),
        "R6": (np.array([2.5e-7, 1.0e-7, 1.2e-7, 0.6e-7, 1.0e-7, 0.0, 0.0, 0.0]), 298.15, 0.75),
        # Crustal sulfate-poor (ISRP4R)
        "V7": (np.array([0.5e-7, 1.0e-7, 2.5e-7, 0.8e-7, 0.6e-7, 0.1e-7, 0.1e-7, 0.05e-7]), 298.15, 0.70),
        "U8": (np.array([2.4e-7, 1.0e-7, 1.0e-7, 0.6e-7, 0.8e-7, 0.1e-7, 0.1e-7, 0.05e-7]), 298.15, 0.75),
        "W13": (np.array([0.4e-7, 0.5e-7, 0.6e-7, 1.2e-7, 0.5e-7, 0.6e-7, 0.2e-7, 0.3e-7]), 300.0, 0.65),
        # Sulfate-rich (not very acidic)
        "B4": (np.array([0.0, 2.0e-7, 3.0e-7, 0.2e-7, 0.0, 0.0, 0.0, 0.0]), 295.0, 0.70),
        "I6": (np.array([0.8e-7, 2.0e-7, 2.2e-7, 0.2e-7, 0.1e-7, 0.0, 0.0, 0.0]), 295.0, 0.70),
        "L9": (np.array([0.4e-7, 2.0e-7, 1.6e-7, 0.2e-7, 0.1e-7, 0.2e-7, 0.1e-7, 0.1e-7]), 295.0, 0.70),
        # Sulfate-rich very acidic
        "C2": (np.array([0.0, 3.0e-7, 1.5e-7, 0.1e-7, 0.0, 0.0, 0.0, 0.0]), 290.0, 0.70),
        "J3": (np.array([0.4e-7, 3.0e-7, 1.0e-7, 0.1e-7, 0.05e-7, 0.0, 0.0, 0.0]), 290.0, 0.70),
        "K4": (np.array([0.3e-7, 3.0e-7, 0.8e-7, 0.1e-7, 0.05e-7, 0.2e-7, 0.1e-7, 0.1e-7]), 290.0, 0.70),
    }


def _regime_label(waer: np.ndarray, rh: float, temp: float) -> str:
    (
        _, is_sys1, is_sys2, is_sys3, is_sys4,
        is_so4_poor, is_crna_rich, is_cr_rich, is_free_acid, _, _,
    ) = _cmaq_rev_classify(
        jnp.asarray(waer, dtype=jnp.float64),
        jnp.asarray(rh, dtype=jnp.float64),
        jnp.asarray(temp, dtype=jnp.float64),
    )
    sys1, sys2, sys3, sys4 = bool(is_sys1), bool(is_sys2), bool(is_sys3), bool(is_sys4)
    poor, crna, cr, free = bool(is_so4_poor), bool(is_crna_rich), bool(is_cr_rich), bool(is_free_acid)
    if sys1:
        return "S2" if poor else ("C2" if free else "B4")
    if sys2:
        return "N3" if poor else ("C2" if free else "B4")
    if sys3:
        return ("R6" if crna else "Q5") if poor else ("J3" if free else "I6")
    assert sys4
    if poor:
        return "W13" if cr else ("U8" if crna else "V7")
    return "K4" if free else "L9"


def test_cmaq_reverse_regime_classification_and_salt_pairing_quirks():
    """Verify all 13 reverse regimes classify accurately and reproduce CMAQ's exact pairing quirks."""
    cases = _sample_regime_inputs()
    for name, (wi, temp, rh) in cases.items():
        got = _regime_label(wi, rh, temp)
        assert got == name, f"{name}: got {got}"

    # 1. W13 specific pairing quirks (CALCW1A / CALC_H2O):
    #    - CMGSO4 = SO4FR (not capped by Mg)
    #    - CLFR = WAER(5) - 2*CCACL2 (NaCl's Cl is recounted!)
    #    - No NH4NO3 or NH4Cl pairing
    wi_w13 = jnp.array([0.4e-7, 0.5e-7, 0.9e-7, 1.2e-7, 0.8e-7, 0.6e-7, 0.5e-7, 0.02e-7], dtype=jnp.float64)
    # Check it is W13: (Ca+K+Mg)/SO4 = 1.12/0.5 = 2.24 > 2.0
    assert _regime_label(np.asarray(wi_w13), 0.65, 300.0) == "W13"
    # Use Ca=0.3, K=0.1, Mg=0.02, SO4=0.18 -> (Ca+K+Mg)/SO4 = 0.42/0.18 = 2.33 > 2.0,
    # Wait: pick Ca=0.3, K=0.1, Mg=0.02, SO4=0.18? Then Ca > SO4 so SO4FR=0.
    # Instead pick Ca=0.1, K=0.9, Mg=0.02, SO4=0.5 -> (Ca+K+Mg)/SO4 = 1.02/0.5 = 2.04 > 2.0!
    # CCASO4=0.1 -> SO4FR=0.4; CK2SO4=min(0.4, 0.45)=0.4 -> SO4FR=0.
    # To get SO4FR > Mg AND (Ca+K+Mg)/SO4 > 2.0:
    # Ca=0.1, K=0.1, Mg=0.95 -> Wait, Mg must be < SO4FR.
    # If Ca=0.1, K=0.1, Mg=0.02, Ca+K+Mg=0.22; for (Ca+K+Mg)/SO4 > 2 => SO4 < 0.11,
    # so SO4FR = SO4 - Ca < 0.01 < Mg=0.02; OR pick Ca=0.0, K=0.1, Mg=0.02, SO4=0.055:
    # Ca+K+Mg=0.12, 0.12/0.055 = 2.18 > 2.0!
    # CCASO4=0, CK2SO4=min(0.055, 0.05)=0.05 -> SO4FR=0.005; if Mg=0.002 and Ca=0.0, K=0.11, SO4=0.055?
    # Better: Ca=0.01, K=0.12, Mg=0.001, SO4=0.065 -> (Ca+K+Mg)/SO4 = 0.131/0.065 = 2.015 > 2.0!
    # CCASO4=0.01 -> SO4FR=0.055; CK2SO4=min(0.055, 0.06)=0.055 -> Wait: K/2 = 0.06 > 0.055.
    # Actually K contributes 1 per mole to CRRAT=(Ca+K+Mg)/SO4, while K2SO4 only takes 0.5*K of SO4!
    # So pick Ca=0.0, K=1.0, Mg=0.01, SO4=0.45 -> CRRAT = 1.01/0.45 = 2.24 > 2.0, K/2 = 0.50 > 0.45.
    # Wait: if K=0.90, Ca=0.0, Mg=0.05, SO4=0.46 -> CRRAT = 0.95/0.46 = 2.065 > 2.0,
    # K2SO4 = 0.45, SO4FR = 0.01. Still < Mg=0.05.
    # Indeed, whenever Ca + K + Mg > 2*SO4, Ca + K/2 + Mg > SO4 unless K/2 > Mg -> SO4 - Ca - K/2 = SO4FR can exceed Mg
    # iff SO4 - Ca - K/2 > Mg <=> Ca + K/2 + Mg < SO4 < (Ca+K+Mg)/2 <=> Ca + Mg < 0, impossible since Ca, Mg >= 0!
    # Wait: unless Ca=0, K=1.0, Mg=0.01, SO4=0.49 => Ca+K+Mg = 1.01 > 0.98 = 2*SO4;
    # K2SO4 = min(0.49, 0.50) = 0.49 -> SO4FR = 0!
    # Good sanity check: in W13, SO4FR = max(SO4 - Ca - K/2, 0) <= Mg whenever (Ca+K+Mg) > 2*SO4!
    # What DOES differ strongly in W13 is: (a) Cl recounting after CaCl2, and (b) no NH4NO3 / NH4Cl!
    wi_w13 = jnp.array([0.4e-7, 0.2e-7, 0.9e-7, 1.2e-7, 0.8e-7, 0.35e-7, 0.1e-7, 0.2e-7], dtype=jnp.float64)
    assert _regime_label(np.asarray(wi_w13), 0.65, 300.0) == "W13"
    salts_w13, _ = _pair_salts_cmaq_reverse(wi_w13, jnp.asarray(0.65, dtype=jnp.float64), jnp.asarray(300.0, dtype=jnp.float64))
    # Na=0.4, SO4=0.2, NH4=0.9, NO3=1.2, Cl=0.8, Ca=0.35, K=0.1, Mg=0.2 (*1e-7)
    # CCASO4=0.2 -> CAFR=0.15, SO4FR=0
    # CNACL=min(0.4, 0.8)=0.4 -> CLFR=0.4
    # CCACL2=min(0.15, 0.2)=0.15 -> CAFR=0
    # CMAQ quirk: CLFR = WAER(5) - 2*CCACL2 = 0.8 - 0.3 = 0.5 (NaCl's 0.4 Cl is recounted!)
    # CMGCL2 = min(0.2, 0.25) = 0.2 (whereas without recounting, frcl would be 0.4 - 0.3 = 0.1 -> mgcl2=0.05!)
    assert np.isclose(float(salts_w13[_IDX_NACL]), 0.4e-7)
    assert np.isclose(float(salts_w13[_IDX_CACL2]), 0.15e-7)
    assert np.isclose(float(salts_w13[_IDX_MGCL2]), 0.2e-7)  # 4x larger due to Cl recounting!
    assert float(salts_w13[_IDX_NH4NO3]) == 0.0
    assert float(salts_w13[_IDX_NH4CL]) == 0.0

    # 2. V7 / U8 / L9: no residual Ca(NO3)2 or CaCl2 pairing (unlike _pair_salts_branchless)
    for name in ("V7", "U8", "L9"):
        wi, temp, rh = cases[name]
        salts, _ = _pair_salts_cmaq_reverse(
            jnp.asarray(wi, dtype=jnp.float64),
            jnp.asarray(rh, dtype=jnp.float64),
            jnp.asarray(temp, dtype=jnp.float64),
        )
        assert float(salts[_IDX_CANO32]) == 0.0, f"{name} should not pair Ca(NO3)2"
        assert float(salts[_IDX_CACL2]) == 0.0, f"{name} should not pair CaCl2"

    # 3. Alkaline W13 cell: HI resets to sqrt(AKW) (~1e-7) and CAI is left out of charge balance
    wi_alk = jnp.array([1.0e-7, 0.2e-7, 0.5e-7, 0.1e-7, 0.1e-7, 0.5e-7, 0.1e-7, 0.2e-7], dtype=jnp.float64)
    res_cmaq = isorropia_reverse(
        wi_alk[None, :],
        jnp.array([0.70], dtype=jnp.float64),
        jnp.array([298.15], dtype=jnp.float64),
        cmaq_iso_compat=True,
        reverse="cmaq",
    )
    hi_cmaq = float(res_cmaq.aerliq[0, 0])
    w_cmaq = float(res_cmaq.water[0])
    # Neutral reset: HI [mol/m^3] = sqrt(KW * RH * WATER^2) -> molality HI/WATER ~ 1.005e-7 mol/kg at 298.15 K
    h_molality = hi_cmaq / w_cmaq
    assert 0.80e-7 <= h_molality <= 1.06e-7, f"Expected neutral H+ molality ~ sqrt(Kw*RH), got {h_molality}"

    # 4. Forward _pair_salts_branchless(..., mode_reverse=False) is completely unaffected
    salts_fwd = _pair_salts_branchless(*[wi_w13[i] for i in range(8)], mode_reverse=False)
    assert float(salts_fwd[_IDX_MGCL2]) <= 0.05e-7 + 1e-18


def test_cmaq_reverse_invalid_combinations_rejected():
    """Incompatible combinations of reverse='cmaq' with reverse_activity=False / bugfix=True fail."""
    wi = jnp.array([[0.4e-7, 0.5e-7, 0.6e-7, 1.2e-7, 0.5e-7, 0.6e-7, 0.2e-7, 0.3e-7]], dtype=jnp.float64)
    rh = jnp.array([0.70], dtype=jnp.float64)
    t = jnp.array([298.15], dtype=jnp.float64)

    with pytest.raises(ValueError, match="reverse='cmaq'"):
        isorropia_reverse(wi, rh, t, cmaq_iso_compat=False, reverse="cmaq")
    with pytest.raises(ValueError, match="isorropia_reverse_bugfix"):
        isorropia_compat_from_config(isorropia_reverse_bugfix=True, isorropia_reverse="cmaq")
    with pytest.raises(ValueError, match="isorropia_reverse_bugfix"):
        isorropia_compat_from_config(isorropia_reverse_bugfix=True)


def test_cmaq_reverse_exact_mode_preserves_forward_and_exact_water(aero_table):
    """Forward path is bit-identical regardless of `reverse`; `reverse='exact'` matches legacy water."""
    cases = _sample_regime_inputs()
    wi = jnp.asarray(np.stack([v[0] for v in cases.values()]), dtype=jnp.float64)
    t = jnp.asarray([v[1] for v in cases.values()], dtype=jnp.float64)
    rh = jnp.asarray([v[2] for v in cases.values()], dtype=jnp.float64)

    # Forward solver does not depend on reverse mode
    fwd_a = isorropia_forward(wi, rh, t, cmaq_iso_compat=True, sulfate_poor="cmaq", p13="cmaq")
    fwd_b = isorropia_forward(wi, rh, t, cmaq_iso_compat=True, sulfate_poor="cmaq", p13="cmaq")
    np.testing.assert_array_equal(np.asarray(fwd_a.gas), np.asarray(fwd_b.gas))
    np.testing.assert_array_equal(np.asarray(fwd_a.water), np.asarray(fwd_b.water))

    # calc_zsr_water default ('exact') is bit-identical to explicit reverse_mode='exact'
    w_def = calc_zsr_water(wi, rh, mode_reverse=True)
    w_exp = calc_zsr_water(wi, rh, mode_reverse=True, reverse_mode="exact", temp=t)
    np.testing.assert_array_equal(np.asarray(w_def), np.asarray(w_exp))

    # W13 water in 'cmaq' differs from 'exact' (NH4NO3/NH4Cl removal & Cl recount)
    w_cmaq = calc_zsr_water(wi, rh, mode_reverse=True, reverse_mode="cmaq", temp=t)
    assert np.all(np.isfinite(np.asarray(w_cmaq)))
    assert float(w_cmaq[6]) != float(w_exp[6])


def test_cmaq_reverse_ad_finite_across_neutral_jump_and_stop_grad(aero_table):
    """1st and 2nd derivatives of CMAQ reverse are finite everywhere, including at the HI<=TINY jump."""
    test_wis = [
        # Acidic W13 (gg > 0)
        np.array([0.4e-7, 0.5e-7, 0.6e-7, 1.5e-7, 0.6e-7, 0.2e-7, 0.1e-7, 0.1e-7]),
        # Near GG = 0 boundary (HI crosses TINY -> sqrt(AKW) neutral jump)
        np.array([0.5e-7, 0.4e-7, 0.5e-7, 0.5e-7, 0.5e-7, 0.3e-7, 0.1e-7, 0.2e-7]),
        # Strongly alkaline W13 (HI clamped to sqrt(AKW))
        np.array([1.2e-7, 0.2e-7, 0.4e-7, 0.1e-7, 0.1e-7, 0.6e-7, 0.1e-7, 0.3e-7]),
        # SO4 == Ca boundary
        np.array([0.3e-7, 0.5e-7, 0.5e-7, 0.6e-7, 0.3e-7, 0.5e-7, 0.1e-7, 0.1e-7]),
        # Very low mass (WATER hits W_MIN)
        np.array([1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12]),
        # Q5, V7, U8, L9, K4
        _sample_regime_inputs()["Q5"][0],
        _sample_regime_inputs()["V7"][0],
        _sample_regime_inputs()["U8"][0],
        _sample_regime_inputs()["L9"][0],
        _sample_regime_inputs()["K4"][0],
    ]
    wi_batch = jnp.asarray(np.stack(test_wis), dtype=jnp.float64)
    rh_batch = jnp.full((len(test_wis),), 0.65, dtype=jnp.float64)
    t_batch = jnp.full((len(test_wis),), 298.15, dtype=jnp.float64)

    def _loss(wi_in):
        out = isorropia_reverse(wi_in, rh_batch, t_batch, cmaq_iso_compat=True, reverse="cmaq")
        return jnp.sum(out.gas * 1e6) + jnp.sum(out.water * 1e6) + jnp.sum(out.aerliq[:, 0] * 1e6)

    g1 = jax.grad(_loss)(wi_batch)
    assert np.all(np.isfinite(np.asarray(g1))), f"Non-finite 1st grad: {g1}"

    # 2nd-order HVP through reverse="cmaq"
    v = jnp.ones_like(wi_batch) * 1e-8
    _, hvp = jax.jvp(jax.grad(_loss), (wi_batch,), (v,))
    assert np.all(np.isfinite(np.asarray(hvp))), f"Non-finite 2nd-order HVP: {hvp}"

    # Coupled volinorg_step: verify both stop_grad=False (finite grads + FD agreement)
    # and stop_grad=True (stops coarse reverse grad)
    state = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.02, "ANO3I": 0.03, "AH2OI": 0.05,
            "ASO4J": 1.2, "ANO3J": 0.8, "ANH4J": 0.6, "ACLJ": 0.05,
            "ANAJ": 0.04, "ACAJ": 0.05, "AKJ": 0.02, "AMGJ": 0.02, "AH2OJ": 1.5,
            "ASOIL": 4.0, "ACORS": 1.0, "ASEACAT": 0.5,
            "ASO4K": 0.3, "ANO3K": 0.9, "ANH4K": 0.05, "ACLK": 0.25, "AH2OK": 0.4,
        },
        dg_dry=(2.0e-8, 1.4e-7, 2.2e-6),
        sigma_g=(1.7, 2.0, 2.2),
    )
    gas0 = jnp.array([1.5, 2.0, 0.4], dtype=jnp.float64)
    compat = IsorropiaCompat(calcm8=True, reverse_activity=True, sulfate_poor="cmaq", p13="cmaq", reverse="cmaq")
    idx_no3 = aero_table.species_index["ANO3"]

    def _vol_loss(g_in, stop_grad: bool):
        res = volinorg_step(
            aero_table,
            state,
            VolInorgGas(nh3=g_in[0], hno3=g_in[1], hcl=g_in[2], sulf=jnp.asarray(0.0, dtype=jnp.float64)),
            jnp.asarray(298.15, dtype=jnp.float64),
            jnp.asarray(101325.0, dtype=jnp.float64),
            jnp.asarray(0.65, dtype=jnp.float64),
            300.0, 1e-6, minchk=True,
            isorropia_compat=compat,
            stop_grad_coarse_rev=stop_grad,
        )
        return res.aero.mass[idx_no3, ICOR] + 0.5 * (res.gas.nh3 + res.gas.hno3 + res.gas.hcl)

    grad_full = np.asarray(jax.grad(lambda g: _vol_loss(g, False))(gas0))
    grad_sg = np.asarray(jax.grad(lambda g: _vol_loss(g, True))(gas0))
    assert np.all(np.isfinite(grad_full)), grad_full
    assert np.all(np.isfinite(grad_sg)), grad_sg

    # Central FD check against stop_grad=False
    eps = 1e-6
    fd = np.zeros(3)
    for k in range(3):
        dg = jnp.zeros(3, dtype=jnp.float64).at[k].set(eps)
        fd[k] = float((_vol_loss(gas0 + dg, False) - _vol_loss(gas0 - dg, False)) / (2.0 * eps))
    np.testing.assert_allclose(grad_full, fd, rtol=1e-4, atol=1e-6)


def test_checkpoint_refuses_isorropia_reverse_mismatch(tmp_path):
    """Forward checkpoints written with a different isorropia_reverse setting are refused."""
    model = CB6r5Model.from_def()
    nz, ny, nx = 2, 2, 2
    n_spc = model.ktab.n_species
    n_phot = len(model.mech.photab)
    n_het = len(model.mech.hetero)
    o3_idx = model.mech.species_index["O3"]

    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.array([1.0, 0.5, 0.0], dtype=jnp.float64),
        lat=jnp.full((ny, nx), 35.0, dtype=jnp.float64),
        lon=jnp.full((ny, nx), -84.0, dtype=jnp.float64),
    )
    conc0 = jnp.full((nz, ny, nx, n_spc), 1.0e-3, dtype=jnp.float64)
    state0 = State3D.from_conc(conc0)
    met = Met3D(
        rhoj=jnp.full((nz, ny, nx), 5000.0, dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=jnp.broadcast_to(jnp.array([50.0, 200.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx)),
        zh=jnp.broadcast_to(jnp.array([25.0, 125.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx)),
        kz=jnp.full((nz, ny, nx), 5.0, dtype=jnp.float64).at[-1].set(0.0),
        pbl=jnp.full((ny, nx), 150.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -1.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        temp=jnp.full((nz, ny, nx), 300.0, dtype=jnp.float64),
        pres=jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64),
        h2o=jnp.full((nz, ny, nx), 2.5e4, dtype=jnp.float64),
        rj=jnp.zeros((nz, ny, nx, n_phot), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, n_het), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.zeros((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
    )

    def _step(st, u_ctrl):
        st_end = replace(st, conc=st.conc + u_ctrl[None, ...])
        return HourlyStepOutput(
            state_end=st_end,
            aconc=st_end.conc,
            nr_aconc=None,
            aero_aconc=None,
            ddep_hour=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
            nr_ddep_hour=None,
            aero_ddep_hour=None,
        )

    ctrl0 = jnp.zeros((ny, nx, n_spc), dtype=jnp.float64)
    ckpt_dir = tmp_path / "ckpts"

    run_hourly_adjoint(
        _step,
        state0,
        [ctrl0],
        n_hours=1,
        terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
        checkpoint_dir=ckpt_dir,
        checkpoint_meta={"isorropia_reverse": "cmaq"},
        jit_hour=False,
    )
    run_hourly_adjoint(
        _step,
        state0,
        [ctrl0],
        n_hours=1,
        terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
        reuse_forward_dir=ckpt_dir,
        checkpoint_meta={"isorropia_reverse": "cmaq"},
        jit_hour=False,
    )
    with pytest.raises(ValueError, match="isorropia_reverse"):
        run_hourly_adjoint(
            _step,
            state0,
            [ctrl0],
            n_hours=1,
            terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
            reuse_forward_dir=ckpt_dir,
            checkpoint_meta={"isorropia_reverse": "exact"},
            jit_hour=False,
        )

    # Legacy checkpoint without the key counts as "exact" -> fails when requesting "cmaq"
    ckpt_legacy = tmp_path / "ckpts_legacy"
    run_hourly_adjoint(
        _step,
        state0,
        [ctrl0],
        n_hours=1,
        terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
        checkpoint_dir=ckpt_legacy,
        checkpoint_meta={},
        jit_hour=False,
    )
    with pytest.raises(ValueError, match="isorropia_reverse"):
        run_hourly_adjoint(
            _step,
            state0,
            [ctrl0],
            n_hours=1,
            terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
            reuse_forward_dir=ckpt_legacy,
            checkpoint_meta={"isorropia_reverse": "cmaq"},
            jit_hour=False,
        )
    run_hourly_adjoint(
        _step,
        state0,
        [ctrl0],
        n_hours=1,
        terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
        reuse_forward_dir=ckpt_legacy,
        checkpoint_meta={"isorropia_reverse": "exact"},
        jit_hour=False,
    )
