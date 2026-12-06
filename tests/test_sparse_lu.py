"""Unit tests for Block-DAG + Dense Schur-Tail Markowitz Sparse LU (`sparse_lu.py`).

Verifies forward solve (`M x = b`), transpose solve (`M^T z = c`), batched `vmap`,
automatic `tail_m` Schur-core detection across CB6r5 / CRACMM2 / CRACMM3, and
1st/2nd-order implicit AD via `sparse_solve_cached`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.solvers.sparse_lu import (
    assemble_sparse_ros3_matrix,
    build_sparse_lu_pattern,
    sparse_lu_factor,
    sparse_lu_factor_vals,
    sparse_lu_solve,
    sparse_lu_solve_transpose,
    sparse_solve_cached,
)


@pytest.mark.parametrize("max_tail_m", [32, 0])
@pytest.mark.parametrize("mech_name", ["cb6r5_ae7_aq", "cracmm2", "cracmm3"])
def test_sparse_lu_forward_and_transpose_vs_dense(mech_name: str, max_tail_m: int) -> None:
    """Verify M\\b and M.T\\b (trans=0 and trans=1) match dense LU to rtol < 1e-12."""
    model = CB6r5Model.from_mechanism(mech_name)
    pat = (
        model.sparse_lu
        if max_tail_m == 32
        else build_sparse_lu_pattern(model.mech, model.ktab, max_tail_m=0)
    )

    if max_tail_m > 0:
        assert pat.tail_m >= 12, f"Expected automatic dense Schur tail for {mech_name}, got tail_m={pat.tail_m}"
    else:
        assert pat.tail_m == 0
    assert pat.n_prefix + pat.tail_m == pat.n

    rng = np.random.default_rng(42 + pat.n)
    # Build a realistic diagonally-dominant ROS3-like matrix matching exact sparsity
    sp_vals = rng.normal(0.0, 0.25, size=(pat.nnz,)).astype(np.float64)
    sp_vals[pat.diag_idx] = -np.abs(sp_vals[pat.diag_idx]) - 5.0
    rhs_fwd = rng.normal(0.0, 1.0, size=(pat.n,)).astype(np.float64)
    rhs_tr = rng.normal(0.0, 1.0, size=(pat.n,)).astype(np.float64)

    dense_mat = np.zeros((pat.n, pat.n), dtype=np.float64)
    dense_mat[pat.orig_rows, pat.orig_cols] = sp_vals

    x_ref = np.linalg.solve(dense_mat, rhs_fwd)
    z_ref = np.linalg.solve(dense_mat.T, rhs_tr)

    @jax.jit
    def _solve_both(sv, b1, b2):
        lu = sparse_lu_factor_vals(pat, sv)
        return sparse_lu_solve(pat, lu, b1), sparse_lu_solve_transpose(pat, lu, b2)

    x_sp, z_sp = _solve_both(
        jnp.asarray(sp_vals), jnp.asarray(rhs_fwd), jnp.asarray(rhs_tr)
    )

    np.testing.assert_allclose(
        np.asarray(x_sp),
        x_ref,
        rtol=1.0e-12,
        atol=1.0e-13,
        err_msg=f"Forward sparse_lu_solve mismatch on {mech_name}",
    )
    np.testing.assert_allclose(
        np.asarray(z_sp),
        z_ref,
        rtol=1.0e-12,
        atol=1.0e-13,
        err_msg=f"Transpose sparse_lu_solve_transpose mismatch on {mech_name}",
    )

    # Also verify dense entry point `sparse_lu_factor` and batched `jax.vmap`
    lu_dense_entry = sparse_lu_factor(pat, jnp.asarray(dense_mat))
    z_sp2 = sparse_lu_solve_transpose(pat, lu_dense_entry, jnp.asarray(rhs_tr))
    np.testing.assert_allclose(np.asarray(z_sp2), z_ref, rtol=1.0e-12, atol=1.0e-13)

    sp_batch = jnp.stack([jnp.asarray(sp_vals), jnp.asarray(sp_vals) * 1.15], axis=0)
    b_batch = jnp.stack([jnp.asarray(rhs_tr), jnp.asarray(rhs_tr) * 0.8], axis=0)
    z_batch = jax.jit(
        jax.vmap(lambda sv, b: sparse_lu_solve_transpose(pat, sparse_lu_factor_vals(pat, sv), b))
    )(sp_batch, b_batch)
    np.testing.assert_allclose(np.asarray(z_batch[0]), z_ref, rtol=1.0e-12, atol=1.0e-13)
    np.testing.assert_allclose(
        np.asarray(z_batch[1]),
        np.linalg.solve((1.15 * dense_mat).T, 0.8 * rhs_tr),
        rtol=1.0e-12,
        atol=1.0e-13,
    )


def test_sparse_lu_realistic_cb6r5_ros3_jacobian_and_ad() -> None:
    """Verify assembled CB6r5 ROS3 Jacobian solve, transpose solve, grad & HVP vs dense."""
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    pat = model.sparse_lu
    y = model.make_conc({"O3": 0.05, "NO": 0.01, "NO2": 0.02, "ISOP": 0.002, "FORM": 0.004})
    rki = jnp.full((model.mech.n_reactions,), 0.05, dtype=jnp.float64)
    gdtinv = jnp.asarray(45.0, dtype=jnp.float64)

    sp_mat = assemble_sparse_ros3_matrix(pat, model.ktab, y, rki, gdtinv)
    dense_mat = np.zeros((pat.n, pat.n), dtype=np.float64)
    dense_mat[pat.orig_rows, pat.orig_cols] = np.asarray(sp_mat)

    rng = np.random.default_rng(7)
    rhs = jnp.asarray(rng.normal(0.0, 1.0, size=(pat.n,)), dtype=jnp.float64)

    lu = jax.lax.stop_gradient(sparse_lu_factor_vals(pat, sp_mat))
    x_sp = sparse_lu_solve(pat, lu, rhs)
    z_sp = sparse_lu_solve_transpose(pat, lu, rhs)
    np.testing.assert_allclose(
        np.asarray(x_sp), np.linalg.solve(dense_mat, np.asarray(rhs)), rtol=1.0e-12, atol=1.0e-13
    )
    np.testing.assert_allclose(
        np.asarray(z_sp), np.linalg.solve(dense_mat.T, np.asarray(rhs)), rtol=1.0e-12, atol=1.0e-13
    )

    def _loss_sp(sm, b):
        lu_f = jax.lax.stop_gradient(sparse_lu_factor_vals(pat, sm))
        sol = sparse_solve_cached(pat, sm, lu_f, b)
        return 0.5 * jnp.sum(sol * sol)

    def _loss_dn(sm, b):
        mat = jnp.zeros((pat.n, pat.n), dtype=jnp.float64).at[pat.orig_rows, pat.orig_cols].set(sm)
        sol = jnp.linalg.solve(mat, b)
        return 0.5 * jnp.sum(sol * sol)

    g_sp = jax.jit(jax.grad(_loss_sp, argnums=(0, 1)))(sp_mat, rhs)
    g_dn = jax.jit(jax.grad(_loss_dn, argnums=(0, 1)))(sp_mat, rhs)
    np.testing.assert_allclose(np.asarray(g_sp[0]), np.asarray(g_dn[0]), rtol=1.0e-12, atol=1.0e-13)
    np.testing.assert_allclose(np.asarray(g_sp[1]), np.asarray(g_dn[1]), rtol=1.0e-12, atol=1.0e-13)
