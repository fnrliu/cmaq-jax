"""Host-side ``float64`` L-BFGS optimizer with safeguarded backtracking and exact restart.

Implements §3.2, §3.3, and §4 of ``docs/dev/FOURDVAR_SPEC.md`` using only NumPy
(no ``scipy``, ``optax``, or ``jaxopt`` dependency):
  - Two-loop L-BFGS recursion with configurable memory ``m`` (default 8).
  - Safeguarded cubic/quadratic Armijo backtracking line search designed to
    minimize expensive forward+adjoint evaluations (first trial step ``alpha=1``
    once curvature pairs exist; optional ``first_step_scale_fn`` on iteration 0).
  - Exact ``float64`` serialization of optimizer state and L-BFGS curvature pairs
    to ``.npz`` so a resumed run follows the exact same path as an uninterrupted run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class LBFGSConfig:
    """Hyperparameters and stopping criteria for host-side L-BFGS (§3.2–§3.3)."""

    max_iter: int = 20
    gtol_rel: float = 1.0e-2
    ftol_rel: float = 1.0e-3
    memory: int = 8
    c1: float = 1.0e-4
    max_ls_evals: int = 8
    ls_min_step: float = 1.0e-12
    ls_shrink_lo: float = 0.1
    ls_shrink_hi: float = 0.5
    curvature_tol: float = 1.0e-12

    def __post_init__(self) -> None:
        if self.max_iter < 0:
            raise ValueError(f"max_iter must be >= 0, got {self.max_iter}.")
        if self.gtol_rel < 0.0:
            raise ValueError(f"gtol_rel must be >= 0, got {self.gtol_rel}.")
        if self.ftol_rel < 0.0:
            raise ValueError(f"ftol_rel must be >= 0, got {self.ftol_rel}.")
        if self.memory < 1:
            raise ValueError(f"memory must be >= 1, got {self.memory}.")
        if not (0.0 < self.c1 < 0.5):
            raise ValueError(f"c1 must be in (0, 0.5), got {self.c1}.")
        if self.max_ls_evals < 1:
            raise ValueError(f"max_ls_evals must be >= 1, got {self.max_ls_evals}.")


@dataclass
class LBFGSState:
    """Complete mutable state of an L-BFGS run, serializable for bit-exact restart."""

    iteration: int
    v: np.ndarray                     # (n,) float64
    cost: float
    grad: np.ndarray                  # (n,) float64
    g0_norm: float
    n_evals: int
    consec_ls_failures: int = 0
    s_hist: list[np.ndarray] = field(default_factory=list)
    y_hist: list[np.ndarray] = field(default_factory=list)
    rho_hist: list[float] = field(default_factory=list)
    cost_history: list[float] = field(default_factory=list)
    grad_norm_history: list[float] = field(default_factory=list)
    step_history: list[float] = field(default_factory=list)
    eval_history: list[int] = field(default_factory=list)

    def save_npz(self, path: str | Path) -> Path:
        """Atomically save full ``float64`` optimizer state and L-BFGS memory to ``.npz``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        n = int(self.v.size)
        m = len(self.s_hist)
        s_mat = np.stack(self.s_hist, axis=0) if m > 0 else np.zeros((0, n), dtype=np.float64)
        y_mat = np.stack(self.y_hist, axis=0) if m > 0 else np.zeros((0, n), dtype=np.float64)
        rho_arr = np.asarray(self.rho_hist, dtype=np.float64) if m > 0 else np.zeros((0,), dtype=np.float64)

        tmp = target.with_name(f".{target.name}.tmp.npz")
        np.savez(
            tmp,
            iteration=np.asarray(int(self.iteration), dtype=np.int64),
            v=np.asarray(self.v, dtype=np.float64),
            cost=np.asarray(float(self.cost), dtype=np.float64),
            grad=np.asarray(self.grad, dtype=np.float64),
            g0_norm=np.asarray(float(self.g0_norm), dtype=np.float64),
            n_evals=np.asarray(int(self.n_evals), dtype=np.int64),
            consec_ls_failures=np.asarray(int(self.consec_ls_failures), dtype=np.int64),
            s_hist=s_mat,
            y_hist=y_mat,
            rho_hist=rho_arr,
            cost_history=np.asarray(self.cost_history, dtype=np.float64),
            grad_norm_history=np.asarray(self.grad_norm_history, dtype=np.float64),
            step_history=np.asarray(self.step_history, dtype=np.float64),
            eval_history=np.asarray(self.eval_history, dtype=np.int64),
        )
        tmp.replace(target)
        return target

    @classmethod
    def load_npz(cls, path: str | Path) -> LBFGSState:
        """Restore exact ``float64`` :class:`LBFGSState` from ``.npz``."""
        with np.load(Path(path)) as d:
            s_mat = np.asarray(d["s_hist"], dtype=np.float64)
            y_mat = np.asarray(d["y_hist"], dtype=np.float64)
            rho_arr = np.asarray(d["rho_hist"], dtype=np.float64)
            return cls(
                iteration=int(d["iteration"].item()),
                v=np.asarray(d["v"], dtype=np.float64).copy(),
                cost=float(d["cost"].item()),
                grad=np.asarray(d["grad"], dtype=np.float64).copy(),
                g0_norm=float(d["g0_norm"].item()),
                n_evals=int(d["n_evals"].item()),
                consec_ls_failures=int(d["consec_ls_failures"].item()),
                s_hist=[s_mat[i].copy() for i in range(s_mat.shape[0])],
                y_hist=[y_mat[i].copy() for i in range(y_mat.shape[0])],
                rho_hist=[float(x) for x in rho_arr.ravel()],
                cost_history=[float(x) for x in np.asarray(d["cost_history"], dtype=np.float64).ravel()],
                grad_norm_history=[float(x) for x in np.asarray(d["grad_norm_history"], dtype=np.float64).ravel()],
                step_history=[float(x) for x in np.asarray(d["step_history"], dtype=np.float64).ravel()],
                eval_history=[int(x) for x in np.asarray(d["eval_history"], dtype=np.int64).ravel()],
            )


@dataclass
class LBFGSResult:
    """Final result of :func:`run_lbfgs`."""

    state: LBFGSState
    stop_reason: str
    converged: bool
    last_aux: Any = None


def lbfgs_direction(
    grad: np.ndarray,
    s_hist: Sequence[np.ndarray],
    y_hist: Sequence[np.ndarray],
    rho_hist: Sequence[float],
) -> np.ndarray:
    """Compute L-BFGS search direction ``p = -H_k g_k`` via Nocedal & Wright two-loop recursion."""
    m = len(s_hist)
    if m == 0:
        return -np.asarray(grad, dtype=np.float64)

    q = np.asarray(grad, dtype=np.float64).copy()
    alphas = np.zeros((m,), dtype=np.float64)
    for i in range(m - 1, -1, -1):
        a_i = rho_hist[i] * float(np.dot(s_hist[i], q))
        alphas[i] = a_i
        q -= a_i * y_hist[i]

    yy = float(np.dot(y_hist[-1], y_hist[-1]))
    sy = float(np.dot(s_hist[-1], y_hist[-1]))
    gamma = (sy / yy) if yy > 0.0 and sy > 0.0 else 1.0
    r = gamma * q

    for i in range(m):
        beta = rho_hist[i] * float(np.dot(y_hist[i], r))
        r += s_hist[i] * (alphas[i] - beta)
    return -r


def _safeguarded_step_interp(
    alpha_prev: float,
    f0: float,
    dg0: float,
    f_trial: float,
    dg_trial: float,
    *,
    lo_frac: float = 0.1,
    hi_frac: float = 0.5,
) -> float:
    """Propose a smaller backtracking step using safeguarded cubic/quadratic interpolation."""
    lo = lo_frac * alpha_prev
    hi = hi_frac * alpha_prev

    # If trial evaluation was non-finite, bisect conservatively
    if not (np.isfinite(f_trial) and np.isfinite(dg_trial)):
        return 0.25 * alpha_prev

    # Cubic Hermite interpolation on [0, alpha_prev] using (f0, dg0, f_trial, dg_trial)
    cand: float | None = None
    if alpha_prev > 0.0:
        d1 = dg0 + dg_trial - 3.0 * (f_trial - f0) / alpha_prev
        disc = d1 * d1 - dg0 * dg_trial
        if disc >= 0.0 and np.isfinite(disc):
            d2 = float(np.sqrt(disc))
            denom = dg_trial - dg0 + 2.0 * d2
            if abs(denom) > 1.0e-30:
                a_cub = alpha_prev * (1.0 - (dg_trial + d2 - d1) / denom)
                if np.isfinite(a_cub) and lo <= a_cub <= hi:
                    cand = float(a_cub)

    if cand is None:
        # Fallback: quadratic interpolation using (f0, dg0, f_trial)
        denom_q = 2.0 * (f_trial - f0 - dg0 * alpha_prev)
        if np.isfinite(denom_q) and denom_q > 1.0e-30:
            a_quad = -(dg0 * alpha_prev * alpha_prev) / denom_q
            if np.isfinite(a_quad):
                cand = float(np.clip(a_quad, lo, hi))

    if cand is None:
        cand = 0.5 * alpha_prev
    return float(np.clip(cand, lo, hi))


def check_convergence(
    state: LBFGSState,
    config: LBFGSConfig,
) -> tuple[bool, str | None]:
    """Evaluate stopping criteria from spec §3.2.

    Returns:
        ``(should_stop, reason)``.
    """
    g_norm = float(np.linalg.norm(state.grad))
    if state.g0_norm == 0.0:
        return True, "gtol_rel"
    if g_norm / state.g0_norm < config.gtol_rel:
        return True, "gtol_rel"
    if state.consec_ls_failures >= 2:
        return True, "line_search_failed"
    if len(state.cost_history) >= 3 and state.consec_ls_failures == 0:
        j_prev2 = state.cost_history[-3]
        j_curr = state.cost_history[-1]
        denom = max(abs(j_prev2), 1.0e-30)
        rel_dec = (j_prev2 - j_curr) / denom
        if rel_dec < config.ftol_rel:
            return True, "ftol_rel"
    if state.iteration >= config.max_iter:
        return True, "max_iter"
    return False, None


def run_lbfgs(
    eval_fn: Callable[[np.ndarray, int], tuple[float, np.ndarray, Any]],
    v0: np.ndarray,
    config: LBFGSConfig = LBFGSConfig(),
    *,
    initial_state: LBFGSState | None = None,
    first_step_scale_fn: Callable[[np.ndarray], float] | None = None,
    on_iteration: Callable[[LBFGSState, Any, bool], None] | None = None,
) -> LBFGSResult:
    """Run host-side ``float64`` L-BFGS minimization with optional exact resume.

    Args:
        eval_fn: Callable ``(v, eval_idx) -> (cost, grad, aux)`` evaluated once per
            trial point. ``eval_idx`` is a 0-based monotonic counter.
        v0: Initial control vector ``(n,)`` (ignored when ``initial_state`` is given).
        config: :class:`LBFGSConfig` hyperparameters and convergence tolerances.
        initial_state: Optional restored :class:`LBFGSState` to resume from an exact
            saved iteration (skips re-evaluating iteration 0 and continues from
            ``initial_state.iteration + 1``).
        first_step_scale_fn: Optional callable ``(p_0) -> alpha_0`` used when L-BFGS
            has no curvature pairs yet (iteration 0, or immediately after a reset),
            e.g. capping ``max |Delta u| <= 0.5 * sigma_b``.
        on_iteration: Optional callback ``(state, aux, accepted)`` invoked at the end
            of iteration 0 and each subsequent iteration before convergence checks.

    Returns:
        :class:`LBFGSResult` with final state, ``stop_reason``, and ``converged`` flag.
    """
    last_aux: Any = None

    if initial_state is None:
        v_init = np.asarray(v0, dtype=np.float64).ravel().copy()
        cost0, grad0_raw, aux0 = eval_fn(v_init, 0)
        grad0 = np.asarray(grad0_raw, dtype=np.float64).ravel().copy()
        if not (np.isfinite(cost0) and np.all(np.isfinite(grad0))):
            raise RuntimeError(
                f"Initial evaluation returned non-finite cost ({cost0}) or gradient."
            )
        g0_norm = float(np.linalg.norm(grad0))
        state = LBFGSState(
            iteration=0,
            v=v_init,
            cost=float(cost0),
            grad=grad0,
            g0_norm=g0_norm,
            n_evals=1,
            consec_ls_failures=0,
            cost_history=[float(cost0)],
            grad_norm_history=[g0_norm],
            step_history=[0.0],
            eval_history=[1],
        )
        last_aux = aux0
        if on_iteration is not None:
            on_iteration(state, last_aux, True)
    else:
        state = initial_state

    should_stop, reason = check_convergence(state, config)
    if should_stop:
        assert reason is not None
        return LBFGSResult(
            state=state,
            stop_reason=reason,
            converged=(reason in ("gtol_rel", "ftol_rel")),
            last_aux=last_aux,
        )

    while state.iteration < config.max_iter:
        # Compute L-BFGS search direction; fall back to steepest descent if not descent
        p = lbfgs_direction(state.grad, state.s_hist, state.y_hist, state.rho_hist)
        dg0 = float(np.dot(state.grad, p))
        if not np.isfinite(dg0) or dg0 >= 0.0:
            state.s_hist.clear()
            state.y_hist.clear()
            state.rho_hist.clear()
            p = -state.grad.copy()
            dg0 = float(np.dot(state.grad, p))
            if dg0 >= 0.0:
                return LBFGSResult(
                    state=state,
                    stop_reason="gtol_rel",
                    converged=True,
                    last_aux=last_aux,
                )

        # Initial trial step: 1.0 once L-BFGS has curvature pairs; else apply first_step_scale_fn
        if len(state.s_hist) == 0 and first_step_scale_fn is not None:
            alpha = float(first_step_scale_fn(p))
            if not (np.isfinite(alpha) and alpha > 0.0):
                alpha = 1.0
        else:
            alpha = 1.0

        accepted = False
        v_new = state.v
        f_new = state.cost
        g_new = state.grad
        aux_new = last_aux
        alpha_acc = 0.0

        for _ls in range(config.max_ls_evals):
            if alpha < config.ls_min_step:
                break
            v_trial = state.v + alpha * p
            eval_idx = state.n_evals
            state.n_evals += 1
            f_trial, g_trial_raw, aux_trial = eval_fn(v_trial, eval_idx)
            g_trial = np.asarray(g_trial_raw, dtype=np.float64).ravel()

            if (
                np.isfinite(f_trial)
                and np.all(np.isfinite(g_trial))
                and float(f_trial) <= state.cost + config.c1 * alpha * dg0
            ):
                accepted = True
                v_new = v_trial
                f_new = float(f_trial)
                g_new = g_trial.copy()
                aux_new = aux_trial
                alpha_acc = float(alpha)
                break

            dg_trial = float(np.dot(g_trial, p)) if np.all(np.isfinite(g_trial)) else float("nan")
            alpha = _safeguarded_step_interp(
                alpha,
                state.cost,
                dg0,
                float(f_trial),
                dg_trial,
                lo_frac=config.ls_shrink_lo,
                hi_frac=config.ls_shrink_hi,
            )

        state.iteration += 1
        if accepted:
            s_k = v_new - state.v
            y_k = g_new - state.grad
            sy = float(np.dot(s_k, y_k))
            s_norm = float(np.linalg.norm(s_k))
            y_norm = float(np.linalg.norm(y_k))
            if sy > config.curvature_tol * s_norm * y_norm and sy > 0.0:
                if len(state.s_hist) >= config.memory:
                    state.s_hist.pop(0)
                    state.y_hist.pop(0)
                    state.rho_hist.pop(0)
                state.s_hist.append(s_k)
                state.y_hist.append(y_k)
                state.rho_hist.append(1.0 / sy)

            state.v = v_new
            state.cost = f_new
            state.grad = g_new
            state.consec_ls_failures = 0
            last_aux = aux_new
            state.cost_history.append(f_new)
            state.grad_norm_history.append(float(np.linalg.norm(g_new)))
            state.step_history.append(alpha_acc)
            state.eval_history.append(state.n_evals)
        else:
            state.consec_ls_failures += 1
            # Clear curvature memory after a line-search failure so next try uses steepest descent
            state.s_hist.clear()
            state.y_hist.clear()
            state.rho_hist.clear()
            state.cost_history.append(state.cost)
            state.grad_norm_history.append(float(np.linalg.norm(state.grad)))
            state.step_history.append(0.0)
            state.eval_history.append(state.n_evals)

        if on_iteration is not None:
            on_iteration(state, last_aux, accepted)

        should_stop, reason = check_convergence(state, config)
        if should_stop:
            assert reason is not None
            return LBFGSResult(
                state=state,
                stop_reason=reason,
                converged=(reason in ("gtol_rel", "ftol_rel")),
                last_aux=last_aux,
            )

    return LBFGSResult(
        state=state,
        stop_reason="max_iter",
        converged=False,
        last_aux=last_aux,
    )
