"""CMAQ-compatible 3-stage Rosenbrock (ROS3) stiff ODE solver in JAX.

Implements the exact Sandu/KPP ROS3 tableau and step-size controller used in
CMAQ's `CCTM/src/gas/ros3/rbsolver.F`, wrapped in a bounded checkpointed loop
(`equinox.internal.while_loop(kind="bounded")`) so both forward-mode (`jax.jvp`)
and reverse-mode (`jax.grad`) automatic differentiation work natively.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import equinox.internal as eqxi
import jax
import jax.numpy as jnp

from ..kinetics import KineticsTable, jacobian, tendencies
from .sparse_lu import (
    SparseLUPattern,
    assemble_sparse_ros3_matrix,
    sparse_lu_factor_vals,
    sparse_solve_cached,
)

# Exact ROS3 coefficients from CMAQ rbsolver.F (Sandu et al., 1997 / KPP)
_GAM = 0.43586652150845899941601945119356
_C21 = -1.0156171083877702091975600115545
_C31 = 4.0759956452537699824805835358067
_C32 = 9.2076794298330791242156818474003
_B1 = 1.0
_B2 = 6.1697947043828245592553615689730
_B3 = -0.42772256543218573326238373806514
_D1 = 0.5
_D2 = -2.9079558716805469821718236208017
_D3 = 0.22354069897811569627360909276199
_GROW = 1.0 / 3.0
_RGAM = 1.0 / _GAM

_UROUND = 1.0e-18
_FACMAX = 10.0
_FACMIN = 0.1
_FACONE = 1.0
_CONMIN = 1.0e-30


@dataclass(frozen=True)
class ROS3Config:
    """Configuration for the adaptive ROS3 integrator.

    Note:
        ``dt_min`` defaults to ``1.0e-15`` min (rather than legacy CMAQ
        ``DTMIN = 1.0e-8`` min) so cells with ultra-fast EPA ``HETERO_SO2O``
        loss rates (up to ``~2e13 min^-1`` in high-pH wet aerosol) can step down
        past the transient and finish within ``max_steps`` instead of stalling
        at ``t = 0``.
    """

    rtol: float = 1.0e-3
    atol: float = 1.0e-7  # ppm
    dt_start: float = 0.05  # min
    dt_min: float = 1.0e-15  # min
    dt_max: float = 10.0  # min
    max_steps: int = 128
    checkpoints: int | None = None  # None -> sqrt(max_steps) binomial checkpointing


class ROS3Diagnostics(NamedTuple):
    """Non-differentiable convergence diagnostics for :func:`ros3_integrate`.

    Attributes:
        n_steps: Number of accepted internal ROS3 steps, ``int32`` scalar.
        t_final: Final integration time reached ``[min]`` (wrapped in ``stop_gradient``).
        unfinished: ``True`` if ``t_final < chemstep`` (step budget ``max_steps`` exhausted).
        time_shortfall_min: Remaining unintegrated interval ``max(0, chemstep - t_final)``
            ``[min]`` (wrapped in ``stop_gradient``).
        clamped_mass: Per-species accumulated positivity-clamped concentration
            ``sum(max(CONMIN - yp, 0))`` over **accepted** steps only, shape
            ``(n_species,)`` ``[ppmV]`` (wrapped in ``stop_gradient``).
    """

    n_steps: jax.Array
    t_final: jax.Array
    unfinished: jax.Array
    time_shortfall_min: jax.Array
    clamped_mass: jax.Array


def ros3_integrate(
    ktab: KineticsTable,
    y0: jax.Array,
    rki: jax.Array,
    chemstep: jax.Array | float,
    config: ROS3Config = ROS3Config(),
    sparse_pattern: SparseLUPattern | None = None,
    *,
    return_diagnostics: bool = False,
    track_clamped_mass: bool | None = None,
) -> tuple[jax.Array, jax.Array | ROS3Diagnostics]:
    """Integrate `dC/dt = f(C, rki)` over `[0, chemstep]` (minutes) with ROS3.

    Args:
        ktab: Compiled `KineticsTable`.
        y0: Initial concentrations (ppm), shape `(n_species,)`.
        rki: Reaction rate constants (ppm^(1-n)/min), shape `(n_reactions,)`.
        chemstep: Integration interval in minutes.
        config: `ROS3Config` tolerances and step bounds.
        sparse_pattern: Optional `SparseLUPattern` for Markowitz sparse LU
            (if `None`, uses dense `jax.scipy.linalg.lu_factor`).
        return_diagnostics: If ``True``, return ``(y_final, ROS3Diagnostics(...))``
            reporting accepted steps, final time reached, whether ``max_steps``
            was exhausted before ``chemstep``, and the remaining time shortfall.
        track_clamped_mass: Static flag controlling whether per-species positivity-
            clamped mass is carried through the ``while_loop``. Defaults to
            ``return_diagnostics`` when ``None``; set ``False`` to omit the
            ``(n_species,)`` accumulator from the loop carry and save reverse-mode
            checkpoint VRAM.

    Returns:
        `(y_final, n_steps)` by default, or `(y_final, ROS3Diagnostics)` when
        `return_diagnostics=True`.
    """
    y0 = jnp.asarray(y0, dtype=jnp.float64)
    rki = jnp.asarray(rki, dtype=jnp.float64)
    chemstep = jnp.asarray(chemstep, dtype=jnp.float64)

    n_spec = ktab.n_species
    rnspec = 1.0 / float(n_spec)
    eye = jnp.eye(n_spec, dtype=jnp.float64)
    atol = jnp.asarray(config.atol, dtype=jnp.float64)
    rtol = jnp.asarray(config.rtol, dtype=jnp.float64)
    do_clamp_track = bool(return_diagnostics if track_clamped_mass is None else track_clamped_mass)

    dt0 = jnp.maximum(jnp.asarray(config.dt_min, dtype=jnp.float64), config.dt_start)
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    lpass0 = jnp.asarray(False, dtype=jnp.bool_)
    nsteps0 = jnp.asarray(0, dtype=jnp.int32)

    if do_clamp_track:
        init_carry = (y0, t0, dt0, lpass0, nsteps0, jnp.zeros((n_spec,), dtype=jnp.float64))
    else:
        init_carry = (y0, t0, dt0, lpass0, nsteps0)

    def cond_fn(carry):
        tnow = carry[1]
        return tnow < chemstep

    def body_fn(carry):
        if do_clamp_track:
            y, tnow, dt, lpass, nsteps, clamped = carry
        else:
            y, tnow, dt, lpass, nsteps = carry

        ydot0 = tendencies(ktab, y, rki)

        active = tnow < chemstep
        # Keep the step-size floor strictly above float64 ULP at tnow so
        # tnow + dt_floor > tnow even when dt_min = 1e-15 min and tnow > 1 min.
        dt_floor = jnp.maximum(
            jnp.asarray(config.dt_min, dtype=jnp.float64),
            4.0 * jnp.finfo(jnp.float64).eps * tnow,
        )
        tend = tnow + dt
        hit_end = tend > chemstep
        dt_eff = jnp.where(hit_end, chemstep - tnow, dt)
        # Guard against dt_eff == 0 for already-finished cells under vmap + grad
        dt_eff_safe = jnp.maximum(dt_eff, dt_floor)
        tend = jnp.where(hit_end, chemstep, tend)

        dtinv = 1.0 / dt_eff_safe
        gdtinv = dtinv * _RGAM

        # Assemble (J - I / (gamma * dt)) and factor once for all 3 stages
        if sparse_pattern is not None:
            sp_mat = assemble_sparse_ros3_matrix(sparse_pattern, ktab, y, rki, gdtinv)
            # Factor once with stop_gradient; `sparse_solve_cached` supplies exact implicit VJP w.r.t. `sp_mat`
            lu_val = jax.lax.stop_gradient(sparse_lu_factor_vals(sparse_pattern, sp_mat))
            k1 = sparse_solve_cached(sparse_pattern, sp_mat, lu_val, -ydot0)

            yp1 = y + k1
            ydot1 = tendencies(ktab, yp1, rki)
            k2 = sparse_solve_cached(
                sparse_pattern, sp_mat, lu_val, -ydot1 - (_C21 * dtinv) * k1
            )

            rhs3 = -ydot1 - (_C31 * dtinv) * k1 - (_C32 * dtinv) * k2
            k3 = sparse_solve_cached(sparse_pattern, sp_mat, lu_val, rhs3)
        else:
            jac = jacobian(ktab, y, rki)
            mat = jac - gdtinv * eye
            lu_piv = jax.scipy.linalg.lu_factor(mat)

            # Stage 1
            k1 = jax.scipy.linalg.lu_solve(lu_piv, -ydot0)

            # Stage 2
            yp1 = y + k1
            ydot1 = tendencies(ktab, yp1, rki)
            k2 = jax.scipy.linalg.lu_solve(lu_piv, -ydot1 - (_C21 * dtinv) * k1)

            # Stage 3 (reuses ydot1 because A31=1, A32=0)
            rhs3 = -ydot1 - (_C31 * dtinv) * k1 - (_C32 * dtinv) * k2
            k3 = jax.scipy.linalg.lu_solve(lu_piv, rhs3)

        # Final 3rd-order prediction
        yp = y + _B1 * k1 + _B2 * k2 + _B3 * k3

        # Embedded error estimate and step-size controller (non-differentiable heuristic;
        # stop_gradient avoids sqrt(0) NaNs and noisy step-boundary derivatives).
        yp_sg = jax.lax.stop_gradient(yp)
        k1_sg = jax.lax.stop_gradient(k1)
        k2_sg = jax.lax.stop_gradient(k2)
        k3_sg = jax.lax.stop_gradient(k3)
        dt_eff_sg = jax.lax.stop_gradient(dt_eff_safe)

        ytol = atol + rtol * jnp.abs(yp_sg)
        err_vec = (_D1 * k1_sg + _D2 * k2_sg + _D3 * k3_sg) / ytol
        err = jnp.sqrt(jnp.maximum(jnp.sum(err_vec * err_vec) * rnspec, _UROUND * _UROUND))
        maxerr = jnp.maximum(_UROUND, err)

        accept = active & (maxerr <= 1.0)
        dtfac_raw = 0.9 / (maxerr ** _GROW)
        fac_hi = jnp.where(lpass, _FACMAX, _FACONE)
        dtfac_acc = jnp.clip(dtfac_raw, _FACMIN, fac_hi)
        dt_acc = jnp.clip(dtfac_acc * dt_eff_sg, dt_floor, config.dt_max)
        dt_rej = jnp.maximum(_FACMIN * dt_eff_sg, dt_floor)

        y_next = jnp.where(accept, jnp.maximum(yp, _CONMIN), y)
        t_next = jax.lax.stop_gradient(jnp.where(accept, tend, tnow))
        dt_next = jax.lax.stop_gradient(jnp.where(accept, dt_acc, dt_rej))
        lpass_next = accept
        nsteps_next = nsteps + jnp.where(accept, 1, 0)

        if do_clamp_track:
            clamp_inc = jnp.where(accept, jnp.maximum(_CONMIN - yp_sg, 0.0), 0.0)
            clamped_next = jax.lax.stop_gradient(clamped + clamp_inc)
            return (y_next, t_next, dt_next, lpass_next, nsteps_next, clamped_next)
        return (y_next, t_next, dt_next, lpass_next, nsteps_next)

    final_carry = eqxi.while_loop(
        cond_fn,
        body_fn,
        init_carry,
        kind="bounded",
        max_steps=config.max_steps,
        checkpoints=config.checkpoints,
    )
    if do_clamp_track:
        y_final, t_final, _, _, n_steps, clamped_final = final_carry
    else:
        y_final, t_final, _, _, n_steps = final_carry
        clamped_final = jnp.zeros((n_spec,), dtype=jnp.float64)
    if return_diagnostics:
        t_fin_sg = jax.lax.stop_gradient(t_final)
        chemstep_sg = jax.lax.stop_gradient(chemstep)
        shortfall = jnp.maximum(jnp.asarray(0.0, dtype=jnp.float64), chemstep_sg - t_fin_sg)
        unfinished = t_fin_sg < chemstep_sg
        return y_final, ROS3Diagnostics(
            n_steps=n_steps,
            t_final=t_fin_sg,
            unfinished=unfinished,
            time_shortfall_min=shortfall,
            clamped_mass=jax.lax.stop_gradient(clamped_final),
        )
    return y_final, n_steps
