"""Unit tests for vertical air columns and overlap matrices (Validation Tests 3 & 4, §4 & §6)."""

from __future__ import annotations

import numpy as np
import pytest

from cmaq_jax.obs.vertical import (
    GRAV,
    M_AIR_KG_MOL,
    build_logp_interp_matrix,
    build_pressure_overlap_matrix,
    compute_interface_pressures,
    compute_layer_air_mass,
    compute_layer_air_mass_from_rhoj,
    crosscheck_air_mass,
    crosscheck_hydrostatic_pressure,
    partial_column_mol_m2,
    tm5_midpoint_to_edges,
    tm5_pressure_edges,
)


def test_3_air_column_and_hydrostatic_surface_pressure() -> None:
    """Validation Test 3 (§4.1 / §6.3): uniform 1 ppmV column and hydrostatic surface pressure."""
    nz, ny, nx = 10, 3, 4
    vgtop = 5000.0
    prsfc_true = np.full((ny, nx), 101_000.0, dtype=np.float64)
    # Construct sigma interfaces x3face from 1.0 (surface) to 0.0 (top)
    x3face = np.linspace(1.0, 0.0, nz + 1)
    p_edges_true = vgtop + x3face[:, None, None] * (prsfc_true[None, :, :] - vgtop)
    dp_true = p_edges_true[:-1] - p_edges_true[1:]  # (nz, ny, nx) [Pa]

    # Exact hydrostatic layer air mass m_l = dp / g [kg m^-2]
    m_true = dp_true / GRAV
    # Construct consistent airdens and zf
    dz = np.linspace(50.0, 2000.0, nz)[:, None, None] * np.ones((1, ny, nx))
    zf = np.cumsum(dz, axis=0)
    airdens = m_true / dz

    # Consistent DENSA_J = m_l / (|dx3| * msfx2) with non-unit map scale factor msfd2
    msfd2 = np.full((ny + 1, nx + 1), 1.04, dtype=np.float64)
    ds = np.abs(np.diff(x3face))
    rhoj = m_true / (ds[:, None, None] * 1.04)

    m_from_dens = compute_layer_air_mass(zf, airdens)
    m_from_rhoj = compute_layer_air_mass_from_rhoj(rhoj, x3face, msfd2=msfd2)
    m_fallback = compute_layer_air_mass(zf=None, airdens=None, rhoj=rhoj, x3face=x3face, msfd2=msfd2)

    np.testing.assert_allclose(m_from_dens, m_true, rtol=1.0e-13)
    np.testing.assert_allclose(m_from_rhoj, m_true, rtol=1.0e-13)
    np.testing.assert_allclose(m_fallback, m_true, rtol=1.0e-13)

    chk_m = crosscheck_air_mass(m_from_dens, m_from_rhoj, rtol=0.01)
    assert chk_m["within_tol"] is True
    assert float(chk_m["max_layer_rel_diff"]) < 1.0e-12

    # Uniform 1 ppmV field gives total column = 1e-6 * sum(m_l) / M_air
    x_1ppm = np.ones((nz, ny, nx), dtype=np.float64)
    c_layers = partial_column_mol_m2(x_1ppm, m_from_dens)
    total_col = np.sum(c_layers, axis=0)
    expected_col = 1.0e-6 * np.sum(m_from_dens, axis=0) / M_AIR_KG_MOL
    np.testing.assert_allclose(total_col, expected_col, rtol=1.0e-14)

    # Hydrostatic interface pressures match input surface pressure and midpoints
    p_edges = compute_interface_pressures(m_from_dens, vgtop=vgtop)
    np.testing.assert_allclose(p_edges[0], prsfc_true, rtol=1.0e-13)
    np.testing.assert_allclose(p_edges[-1], vgtop, rtol=1.0e-13)
    np.testing.assert_allclose(p_edges, p_edges_true, rtol=1.0e-13)

    pres_mid_atm = 0.5 * (p_edges_true[:-1] + p_edges_true[1:]) / 101_325.0
    chk_p = crosscheck_hydrostatic_pressure(p_edges, prsfc_pa=prsfc_true, pres_atm=pres_mid_atm)
    assert chk_p["sfc_within_tol"] is True
    assert float(chk_p["max_sfc_rel_diff"]) < 1.0e-12
    assert float(chk_p["max_mid_rel_diff"]) < 1.0e-12


def test_4_overlap_matrix_mass_conservation() -> None:
    """Validation Test 4 (§4.2 / §6.4): overlap matrix P conserves mass over shared bounds."""
    # Model grid: 15 layers from 101325 Pa to 5000 Pa (vgtop)
    model_p = np.geomspace(101_325.0, 5_000.0, 16)
    rng = np.random.default_rng(7)
    c_model = rng.uniform(1.0e-7, 5.0e-5, size=15)  # partial columns [mol m^-2]

    # Case A: Retrieval grid extending ABOVE model top (to 100 Pa) with same surface pressure
    ret_edges_a = np.geomspace(101_325.0, 100.0, 21)
    P_a = build_pressure_overlap_matrix(
        model_p, ret_edges_a[:-1], ret_edges_a[1:], surface_handling="clip"
    )
    assert P_a.shape == (20, 15)
    # Retrieval layers completely above vgtop (5000 Pa) get exact zero
    above_top = ret_edges_a[:-1] <= 5_000.0
    assert np.any(above_top)
    np.testing.assert_array_equal(P_a[above_top], 0.0)
    # Summing over retrieval layers recovers the entire model column exactly
    np.testing.assert_allclose(np.sum(P_a @ c_model), np.sum(c_model), rtol=1.0e-13)

    # Case B: Retrieval grid covering only a sub-range [95000, 20000] Pa (clip mode)
    ret_edges_b = np.linspace(95_000.0, 20_000.0, 9)
    P_b = build_pressure_overlap_matrix(
        model_p, ret_edges_b[:-1], ret_edges_b[1:], surface_handling="clip"
    )
    # Analytic model column between shared pressure bounds [20000, 95000] Pa
    m_bot, m_top = model_p[:-1], model_p[1:]
    shared_overlap = np.maximum(0.0, np.minimum(m_bot, 95_000.0) - np.maximum(m_top, 20_000.0))
    expected_shared_col = float(np.sum(c_model * (shared_overlap / (m_bot - m_top))))
    np.testing.assert_allclose(np.sum(P_b @ c_model), expected_shared_col, rtol=1.0e-13)

    # Case C: Differing surface pressure (model 101325 Pa vs retrieval 97500 Pa)
    # Under "stretch", surface aligns to surface so 100% of model mass below retrieval top is conserved
    # Construct hybrid coefficients spanning 97500 Pa down to 100 Pa with multiple layers above 5000 Pa
    n_ret_c = 25
    tm5_b_1d = np.geomspace(1.0, 1.0e-3, n_ret_c + 1)
    tm5_b_1d[-1] = 0.0
    tm5_a_1d = np.linspace(0.0, 100.0, n_ret_c + 1)
    rb, rt = tm5_pressure_edges(tm5_a_1d, tm5_b_1d, 97_500.0)
    P_stretch = build_pressure_overlap_matrix(model_p, rb, rt, surface_handling="stretch")
    np.testing.assert_allclose(np.sum(P_stretch @ c_model), np.sum(c_model), rtol=1.0e-13)
    # Retrieval layers above vgtop=5000 Pa still get exact zero
    above_top_s = rb <= 5_000.0
    assert np.any(above_top_s)
    np.testing.assert_array_equal(P_stretch[above_top_s], 0.0)

    # Under "clip", exact mass between [5000, 97500] Pa is conserved
    P_clip = build_pressure_overlap_matrix(model_p, rb, rt, surface_handling="clip")
    ov_c = np.maximum(0.0, np.minimum(m_bot, 97_500.0) - np.maximum(m_top, 5_000.0))
    exp_clip = float(np.sum(c_model * (ov_c / (m_bot - m_top))))
    np.testing.assert_allclose(np.sum(P_clip @ c_model), exp_clip, rtol=1.0e-13)


def test_logp_interp_matrix_exact_on_log_linear_profile() -> None:
    """Linear interpolation in ln(p) reproduces a + b*ln(p) exactly and has unit row sums."""
    p_mid = np.array([100_000.0, 85_000.0, 70_000.0, 50_000.0, 30_000.0, 10_000.0])
    p_ret = np.array([102_000.0, 92_000.0, 60_000.0, 20_000.0, 5_000.0])
    L = build_logp_interp_matrix(p_mid, p_ret, extrapolate="clamp")
    assert L.shape == (5, 6)
    np.testing.assert_allclose(np.sum(L, axis=1), 1.0, atol=1.0e-14)

    # Interior points reproduce affine function of ln(p) identically
    prof = 2.5 - 0.7 * np.log(p_mid)
    interp = L @ prof
    np.testing.assert_allclose(interp[1:4], 2.5 - 0.7 * np.log(p_ret[1:4]), rtol=1.0e-13)
    # Out-of-range points clamped to boundary model layers
    np.testing.assert_allclose(interp[0], prof[0], rtol=1.0e-14)
    np.testing.assert_allclose(interp[-1], prof[-1], rtol=1.0e-14)


def test_tm5_midpoint_to_edges_round_trip() -> None:
    """TM5 midpoint hybrid coefficients (TROPOMI HCHO) invert exactly to interface pairs."""
    a_edge_ref = np.array([0.0, 22.8359375, 424.4140625, 1387.546875, 5000.0, 1000.0, 0.0])
    b_edge_ref = np.array([1.0, 0.99198401, 0.969513, 0.93188101, 0.5, 0.0, 0.0])
    a_mid = 0.5 * (a_edge_ref[:-1] + a_edge_ref[1:])
    b_mid = 0.5 * (b_edge_ref[:-1] + b_edge_ref[1:])

    a_pairs, b_pairs = tm5_midpoint_to_edges(a_mid[None, :], b_mid[None, :])
    assert a_pairs.shape == (6, 2)
    assert b_pairs.shape == (6, 2)
    np.testing.assert_allclose(a_pairs[:, 0], a_edge_ref[:-1], atol=1.0e-12)
    np.testing.assert_allclose(a_pairs[:, 1], a_edge_ref[1:], atol=1.0e-12)
    np.testing.assert_allclose(b_pairs[:, 0], b_edge_ref[:-1], atol=1.0e-12)
    np.testing.assert_allclose(b_pairs[:, 1], b_edge_ref[1:], atol=1.0e-12)

    # Pass-through when already (n_layer, 2)
    a_pt, b_pt = tm5_midpoint_to_edges(a_pairs, b_pairs)
    np.testing.assert_array_equal(a_pt, a_pairs)
    np.testing.assert_array_equal(b_pt, b_pairs)
