"""Validation Test 1 (§7.1): Background covariance square-root transform B^{1/2}."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cmaq_jax.inversion.background import (
    build_background_transform,
    sigma_b_from_rel_error,
)


def _explicit_b_sqrt_matrix(bg) -> np.ndarray:
    """Materialize full ``(N, N)`` matrix ``B^{1/2}`` by applying ``apply_sqrt`` to unit vectors."""
    n = bg.size
    cols = []
    for k in range(n):
        e = np.zeros((n,), dtype=np.float64)
        e[k] = 1.0
        cols.append(bg.apply_sqrt(e).ravel())
    return np.stack(cols, axis=1)


@pytest.mark.parametrize("correlation", ["exponential", "gaussian", "none"])
def test_1_b_sqrt_reproduces_b_and_adjoint_identity(correlation: str) -> None:
    """B^{1/2} B^{1/2}^T == B to < 1e-8 and <B^{1/2} v, g> == <v, (B^{1/2})^T g>."""
    ny, nx = 4, 5
    dx_m = 12_000.0
    dy_m = 12_000.0
    L_km = 24.0  # 2 grid cells

    # Leave two cells with zero prior emission to verify zero_emission_cells='fix'
    active_mask = np.ones((ny, nx, 2), dtype=np.bool_)
    active_mask[0, 0, 0] = False
    active_mask[3, 4, 1] = False

    bg = build_background_transform(
        n_blocks=2,
        group_names=("NOX", "SO2"),
        spatial=True,
        ny=ny,
        nx=nx,
        prior_rel_error={"NOX": 0.5, "SO2": 0.3},
        correlation=correlation,
        length_scale_km=L_km,
        dx_m=dx_m,
        dy_m=dy_m,
        active_mask=active_mask,
        zero_emission_cells="fix",
    )

    # Check exact B^{1/2} B^{1/2}^T == B on each (block, group) slice
    M = _explicit_b_sqrt_matrix(bg)
    B_reconstructed = M @ M.T

    # Build expected full block-diagonal B across (block, group)
    n_cells = ny * nx
    for b in range(2):
        for g in range(2):
            B_expected_blk = bg.explicit_covariance_block(block_idx=b, group_idx=g)
            # Extract corresponding indices from full flattened layout (b, y, x, g)
            idx = [
                np.ravel_multi_index((b, j, i, g), bg.u_shape)
                for j in range(ny)
                for i in range(nx)
            ]
            B_sub = B_reconstructed[np.ix_(idx, idx)]
            np.testing.assert_allclose(B_sub, B_expected_blk, rtol=1.0e-12, atol=1.0e-12)
            # Strictly tighter than spec's 1e-8 requirement
            assert float(np.max(np.abs(B_sub - B_expected_blk))) < 1.0e-8

    # Verify cross-block and cross-group covariances are strictly zero
    idx_b0_g0 = [
        np.ravel_multi_index((0, j, i, 0), bg.u_shape) for j in range(ny) for i in range(nx)
    ]
    idx_b1_g0 = [
        np.ravel_multi_index((1, j, i, 0), bg.u_shape) for j in range(ny) for i in range(nx)
    ]
    idx_b0_g1 = [
        np.ravel_multi_index((0, j, i, 1), bg.u_shape) for j in range(ny) for i in range(nx)
    ]
    np.testing.assert_allclose(B_reconstructed[np.ix_(idx_b0_g0, idx_b1_g0)], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(B_reconstructed[np.ix_(idx_b0_g0, idx_b0_g1)], 0.0, atol=1.0e-14)

    # Verify zero-emission cells stay strictly fixed at u_b = 0 for any v
    rng = np.random.default_rng(42)
    v = rng.standard_normal(bg.u_shape)
    u = bg.v_to_u(v)
    assert u[0, 0, 0, 0] == 0.0
    assert u[1, 0, 0, 0] == 0.0
    assert u[0, 3, 4, 1] == 0.0
    assert u[1, 3, 4, 1] == 0.0

    # Verify exact adjoint inner-product identity <B^{1/2} v, g_u> == <v, (B^{1/2})^T g_u>
    g_u = rng.standard_normal(bg.u_shape)
    lhs = float(np.sum(bg.apply_sqrt(v) * g_u))
    rhs = float(np.sum(v * bg.apply_sqrt_transpose(g_u)))
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-13, atol=1.0e-13)


def test_1_correlation_length_exponential_and_gaussian() -> None:
    """Correlation at distance L along grid axes is e^{-1} for exponential and e^{-1/2} for gaussian."""
    dx_m = 10_000.0
    L_km = 30.0  # exactly 3 cells
    sigma_b = sigma_b_from_rel_error(0.5)
    np.testing.assert_allclose(sigma_b, math.log(1.5), rtol=1.0e-15)

    # Exponential correlation
    bg_exp = build_background_transform(
        n_blocks=1,
        group_names=("NOX",),
        spatial=True,
        ny=5,
        nx=5,
        prior_rel_error=0.5,
        correlation="exponential",
        length_scale_km=L_km,
        dx_m=dx_m,
        dy_m=dx_m,
        zero_emission_cells="free",
    )
    M_exp = _explicit_b_sqrt_matrix(bg_exp)
    B_exp = M_exp @ M_exp.T
    C_exp = B_exp / (sigma_b ** 2)

    # Diagonal entries are 1.0
    np.testing.assert_allclose(np.diag(C_exp), 1.0, rtol=1.0e-12, atol=1.0e-12)
    # Two cells separated by dx = 3 cells = L along x: (y=1, x=0) and (y=1, x=3)
    i0 = np.ravel_multi_index((1, 0), (5, 5))
    i_x = np.ravel_multi_index((1, 3), (5, 5))
    i_y = np.ravel_multi_index((4, 0), (5, 5))
    np.testing.assert_allclose(C_exp[i0, i_x], math.exp(-1.0), rtol=1.0e-12)
    np.testing.assert_allclose(C_exp[i0, i_y], math.exp(-1.0), rtol=1.0e-12)

    # Gaussian correlation: isotropic exp(-d^2 / (2 L^2))
    bg_gau = build_background_transform(
        n_blocks=1,
        group_names=("NOX",),
        spatial=True,
        ny=5,
        nx=5,
        prior_rel_error=0.5,
        correlation="gaussian",
        length_scale_km=L_km,
        dx_m=dx_m,
        dy_m=dx_m,
        zero_emission_cells="free",
    )
    M_gau = _explicit_b_sqrt_matrix(bg_gau)
    B_gau = M_gau @ M_gau.T
    C_gau = B_gau / (sigma_b ** 2)
    np.testing.assert_allclose(C_gau[i0, i_x], math.exp(-0.5), rtol=1.0e-12)
    # Check diagonal cell (y=1+3, x=0+4): Euclidean distance = 50 km -> exp(-0.5*(50/30)^2)
    i_diag = np.ravel_multi_index((4, 4), (5, 5))
    np.testing.assert_allclose(C_gau[i0, i_diag], math.exp(-0.5 * (50.0 / 30.0) ** 2), rtol=1.0e-12)


def test_1_domain_wide_and_first_step_scale_and_cost() -> None:
    """Domain-wide diagonal B^{1/2}, J_b = 0.5 v^T v, and first-step cap max|Delta u| <= 0.5 sigma_b."""
    bg = build_background_transform(
        n_blocks=3,
        group_names=("NOX", "SO2"),
        spatial=False,
        prior_rel_error={"NOX": 0.5, "SO2": 1.0},
    )
    v = np.array([[0.3, -0.4], [0.1, 0.2], [-0.5, 0.0]], dtype=np.float64)
    jb, g_b = bg.cost_and_grad(v)
    np.testing.assert_allclose(jb, 0.5 * float(np.sum(v * v)), rtol=1.0e-15)
    np.testing.assert_allclose(g_b, v.ravel(), rtol=1.0e-15)

    u = bg.v_to_u(v)
    np.testing.assert_allclose(u[:, 0], math.log(1.5) * v[:, 0], rtol=1.0e-15)
    np.testing.assert_allclose(u[:, 1], math.log(2.0) * v[:, 1], rtol=1.0e-15)

    # First-step cap on a huge search direction
    p_big = np.full((bg.size,), 100.0, dtype=np.float64)
    alpha0 = bg.max_first_step_scale(p_big, max_sigma_frac=0.5)
    du = bg.apply_sqrt(alpha0 * p_big)
    for g in range(2):
        assert float(np.max(np.abs(du[..., g]))) <= 0.5 * bg.sigma_b_groups[g] + 1.0e-14

    # Verify default correlation is gaussian
    bg_def = build_background_transform(
        n_blocks=1,
        group_names=("NOX_LOW", "NOX_LIGHTNING"),
        spatial=True,
        ny=3,
        nx=3,
        prior_rel_error={"NOX_LOW": 0.5, "NOX_LIGHTNING": 1.0},
    )
    assert bg_def.correlation == "gaussian"

    # Small direction is not amplified above 1.0
    p_small = np.full((bg.size,), 0.01, dtype=np.float64)
    assert bg.max_first_step_scale(p_small, max_sigma_frac=0.5) == 1.0
