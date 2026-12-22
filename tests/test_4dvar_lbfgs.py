"""Validation Test 3 (§7.3): Host-side L-BFGS on analytic quadratics and exact resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cmaq_jax.inversion.lbfgs import LBFGSConfig, LBFGSState, run_lbfgs


def _make_spd_quadratic(n: int = 12, cond: float = 40.0, seed: int = 7):
    """Build a strictly convex quadratic ``0.5 (x - x*)^T A (x - x*) + c`` with known minimum."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.geomspace(1.0, cond, n)
    A = (q * eigs[None, :]) @ q.T
    A = 0.5 * (A + A.T)
    x_star = rng.uniform(-2.0, 2.0, size=(n,))
    c0 = 3.5

    def eval_fn(v: np.ndarray, eval_idx: int):
        diff = v - x_star
        cost = c0 + 0.5 * float(diff @ (A @ diff))
        grad = A @ diff
        return cost, grad, {"eval_idx": eval_idx}

    return A, x_star, c0, eval_fn


def test_3_lbfgs_quadratic_convergence() -> None:
    """L-BFGS on an SPD quadratic converges to the known minimum within expected iterations."""
    n = 12
    _, x_star, c0, eval_fn = _make_spd_quadratic(n=n, cond=30.0, seed=11)
    cfg = LBFGSConfig(
        max_iter=30,
        gtol_rel=1.0e-6,
        ftol_rel=0.0,  # rely on gtol_rel so we verify accurate recovery of x_star
        memory=8,
    )
    res = run_lbfgs(eval_fn, np.zeros((n,), dtype=np.float64), cfg)

    assert res.converged
    assert res.stop_reason == "gtol_rel"
    assert res.state.iteration <= 30
    assert res.state.n_evals <= 35
    np.testing.assert_allclose(res.state.v, x_star, rtol=1.0e-5, atol=1.0e-5)
    np.testing.assert_allclose(res.state.cost, c0, rtol=1.0e-10, atol=1.0e-10)
    # Monotonic cost decrease
    costs = np.asarray(res.state.cost_history)
    assert np.all(np.diff(costs) <= 0.0)


def test_3_lbfgs_resume_matches_uninterrupted_path(tmp_path: Path) -> None:
    """Resuming from a saved iteration produces the bit-for-bit same path as an uninterrupted run."""
    n = 16
    _, x_star, _, eval_fn = _make_spd_quadratic(n=n, cond=50.0, seed=23)
    cfg = LBFGSConfig(
        max_iter=35,
        gtol_rel=1.0e-4,
        ftol_rel=0.0,
        memory=8,
    )

    # Full uninterrupted run
    full_trace: list[tuple[int, float, np.ndarray]] = []

    def _on_iter_full(st: LBFGSState, _aux, _acc: bool) -> None:
        full_trace.append((st.iteration, st.cost, st.v.copy()))

    res_full = run_lbfgs(
        eval_fn,
        np.zeros((n,), dtype=np.float64),
        cfg,
        on_iteration=_on_iter_full,
    )
    assert res_full.converged
    assert res_full.state.iteration >= 6

    # Run first 4 iterations and persist state + L-BFGS memory to disk
    split_iter = 4
    ckpt_file = tmp_path / f"iter_{split_iter:04d}_lbfgs.npz"
    cfg_part1 = LBFGSConfig(
        max_iter=split_iter,
        gtol_rel=cfg.gtol_rel,
        ftol_rel=cfg.ftol_rel,
        memory=cfg.memory,
    )
    res_part1 = run_lbfgs(eval_fn, np.zeros((n,), dtype=np.float64), cfg_part1)
    assert res_part1.state.iteration == split_iter
    res_part1.state.save_npz(ckpt_file)

    # Reload from disk and resume to full max_iter
    restored = LBFGSState.load_npz(ckpt_file)
    resumed_trace: list[tuple[int, float, np.ndarray]] = []

    def _on_iter_resumed(st: LBFGSState, _aux, _acc: bool) -> None:
        resumed_trace.append((st.iteration, st.cost, st.v.copy()))

    res_resumed = run_lbfgs(
        eval_fn,
        np.zeros((n,), dtype=np.float64),
        cfg,
        initial_state=restored,
        on_iteration=_on_iter_resumed,
    )

    assert res_resumed.stop_reason == res_full.stop_reason
    assert res_resumed.state.iteration == res_full.state.iteration
    assert res_resumed.state.n_evals == res_full.state.n_evals
    np.testing.assert_array_equal(res_resumed.state.v, res_full.state.v)
    np.testing.assert_array_equal(res_resumed.state.cost_history, res_full.state.cost_history)
    np.testing.assert_array_equal(res_resumed.state.grad_norm_history, res_full.state.grad_norm_history)
    np.testing.assert_array_equal(res_resumed.state.eval_history, res_full.state.eval_history)

    # Compare every post-resume iteration point-by-point against the uninterrupted trace
    expected_tail = full_trace[split_iter + 1 :]
    assert len(resumed_trace) == len(expected_tail)
    for (it_r, c_r, v_r), (it_f, c_f, v_f) in zip(resumed_trace, expected_tail):
        assert it_r == it_f
        assert c_r == c_f
        np.testing.assert_array_equal(v_r, v_f)


def test_3_lbfgs_stopping_criteria() -> None:
    """Verify zero-gradient, ftol_rel, max_iter, and two consecutive line-search failures."""
    # 1. Zero initial gradient -> immediate stop with 1 eval and v == 0
    def zero_eval(v: np.ndarray, _idx: int):
        return 0.0, np.zeros_like(v), None

    res_zero = run_lbfgs(zero_eval, np.zeros((4,)), LBFGSConfig(max_iter=10))
    assert res_zero.converged
    assert res_zero.stop_reason == "gtol_rel"
    assert res_zero.state.iteration == 0
    assert res_zero.state.n_evals == 1
    np.testing.assert_array_equal(res_zero.state.v, 0.0)

    # 2. ftol_rel stop when cost decrease over last 2 iterations is negligible relative to J
    _, _, _, quad6_eval = _make_spd_quadratic(n=6, cond=100.0, seed=31)

    def slow_eval(v: np.ndarray, idx: int):
        c, g, aux = quad6_eval(v, idx)
        return 1.0e6 + c, g, aux

    res_ftol = run_lbfgs(
        slow_eval,
        np.zeros((6,)),
        LBFGSConfig(max_iter=10, gtol_rel=1.0e-12, ftol_rel=1.0e-3),
    )
    assert res_ftol.converged
    assert res_ftol.stop_reason == "ftol_rel"
    assert res_ftol.state.iteration == 2

    # 3. Line search fails twice in a row (inconsistent gradient pointing uphill)
    def broken_grad_eval(v: np.ndarray, _idx: int):
        # True cost increases for any v != 0, but reported gradient claims nonzero slope
        return 1.0 + float(np.sum(v * v)), np.ones_like(v), None

    res_ls = run_lbfgs(
        broken_grad_eval,
        np.zeros((3,)),
        LBFGSConfig(max_iter=10, gtol_rel=1.0e-12, ftol_rel=0.0, max_ls_evals=3),
    )
    assert not res_ls.converged
    assert res_ls.stop_reason == "line_search_failed"
    assert res_ls.state.consec_ls_failures == 2
    assert res_ls.state.iteration == 2

    # 4. first_step_scale_fn caps iteration 0 step
    step_seen: list[float] = []

    def quad_1d(v: np.ndarray, _idx: int):
        return 0.5 * float((v[0] - 10.0) ** 2), np.array([v[0] - 10.0]), None

    res_cap = run_lbfgs(
        quad_1d,
        np.array([0.0]),
        LBFGSConfig(max_iter=1, gtol_rel=1.0e-12, ftol_rel=0.0),
        first_step_scale_fn=lambda p: 0.05,
        on_iteration=lambda st, _a, _acc: step_seen.append(st.step_history[-1]),
    )
    assert res_cap.stop_reason == "max_iter"
    np.testing.assert_allclose(step_seen[-1], 0.05)
    np.testing.assert_allclose(res_cap.state.v[0], 0.5)
