"""CMAQ v6.0 3D WRF mass-consistent vertical advection (`ZADV`) in JAX.

Faithful `float64`, `jax.jit`-able, `jax.vmap`-able, and `jax.grad`-differentiable
port of CMAQ's `wrf_cons` vertical advection module:
- `external/CMAQ/CCTM/src/vadv/wrf_cons/zadvppmwrf.F`
- `external/CMAQ/CCTM/src/vadv/local_cons/vppm.F`

3D Transport Conventions:
- Prognostic mixing ratios `conc` have shape `(nz, ny, nx, n_spc)` `[ppmV]`.
- Air-density Jacobian `rhoj` (horizontally advected `RJT`, stored in
  `CGRID(..., RHOJ_LOC)`) has shape `(nz, ny, nx)` `[kg m^-2]`.
- Start-of-step meteorological `DENSA_J` (`rhoj_met_start`, CMAQ `RHOJM1`) has
  shape `(nz, ny, nx)` `[kg m^-2]`.
- Vertical layer interfaces `x3face` (CMAQ `X3FACE_GD`) have shape `(nz + 1,)`
  `[dimensionless]` (bottom-up from surface `1.0` to model top `0.0`), yielding
  positive layer thicknesses `ds = |diff(x3face)|` of shape `(nz,)`. The
  column-mean mass-convergence rate is normalized by `sum(ds)`, so mass
  consistency and zero-flux top/bottom boundaries hold for both standard
  normalized CMAQ sigma coordinates (`sum(ds) = 1.0`, bit-for-bit identical to
  `zadvppmwrf.F`) and arbitrary positive `ds` scalings (e.g., partial columns
  or meters).

Differentiability notes:
- `VPPM` velocity adjustment uses a fixed-length `jax.lax.scan` (converged
  faces become identity no-ops) with double-`where` safe division and `sqrt`
  guards so `jax.grad` is strictly finite at flat gradients and zero vertical
  velocities.
- CMAQ's default stopping tolerance `epsf = 1e-3` introduces an `O(5e-4)`
  stopping-threshold jump in adjusted velocity when inputs cross the tolerance
  boundary; pass a tighter `epsf` (e.g., `1e-10`) for smooth adjoint
  optimization.
"""

from __future__ import annotations

from functools import partial

import equinox.internal as eqxi
import jax
import jax.numpy as jnp

from cmaq_jax.ppm import (
    compute_nonuniform_ppm_weights,
    ppm_cell_outfluxes,
    ppm_reconstruct_nonuniform,
)
from cmaq_jax.profiling import op_scope

_VPPM_EPSF: float = 1.0e-3  # Relative mass-flux tolerance in vppm.F
_VPPM_MAXCNT: int = 50  # Max velocity-adjustment iterations in vppm.F
_ZADV_MAXITER: int = 30  # Max CFL subcycling iterations in zadvppmwrf.F
_TWO3RDS: float = 2.0 / 3.0


def _resolve_ds(
    nz: int,
    *,
    x3face: jax.Array | None = None,
    ds: jax.Array | None = None,
    dtype: jnp.dtype = jnp.float64,
) -> jax.Array:
    """Resolve and validate 1D positive layer thicknesses `ds` of shape `(nz,)`.

    Args:
        nz: Number of vertical layers (`>= 2`).
        x3face: Optional vertical interface coordinates (`X3FACE_GD`),
            shape `(nz + 1,)` `[dimensionless]` (or `[m]`).
        ds: Optional layer thicknesses `|diff(x3face)|`, shape `(nz,)`
            `[dimensionless]` (or `[m]`).

    Returns:
        Strictly positive vertical layer thicknesses `ds_arr`, shape `(nz,)`
        in the same coordinate units as the input.
    """
    if (x3face is None) == (ds is None):
        raise ValueError("Provide exactly one of `x3face` or `ds`.")
    if x3face is not None:
        xf = jnp.asarray(x3face, dtype=dtype)
        if xf.shape != (nz + 1,):
            raise ValueError(
                f"x3face must have shape {(nz + 1,)}, got {xf.shape}"
            )
        ds_arr = jnp.abs(jnp.diff(xf))
    else:
        ds_arr = jnp.asarray(ds, dtype=dtype)
        if ds_arr.shape != (nz,):
            raise ValueError(f"ds must have shape {(nz,)}, got {ds_arr.shape}")

    invalid_ds = jnp.any((~jnp.isfinite(ds_arr)) | (ds_arr <= 0.0))
    return eqxi.error_if(
        ds_arr,
        invalid_ds,
        "zadv_step: all vertical layer thicknesses `ds` must be finite and > 0.",
    )


def _adjust_vppm_velocity(
    rjt: jax.Array,
    flx: jax.Array,
    vel_init: jax.Array,
    ds: jax.Array,
    dt: jax.Array,
    weights: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    epsf: float = _VPPM_EPSF,
    max_vel_iter: int = _VPPM_MAXCNT,
) -> jax.Array:
    """Adjust vertical face velocities so PPM `RHOJ` fluxes match continuity (`vppm.F`).

    Implements the iterative square-root velocity adjustment in `vppm.F` lines
    179-246 simultaneously across all vertical faces `1 .. nz` (surface face `0`
    remains `0.0`). Uses double-`where` guards on division and `jnp.sqrt` so
    zero-velocity / zero-flux faces produce exact finite `0.0` gradients, and
    raises a runtime error via `eqxi.error_if` if any face fails to converge
    within `max_vel_iter` iterations (matching `vppm.F` `MAXCNT` `M3EXIT`).

    Args:
        rjt: Column air-density Jacobian, shape `(nz,)` `[kg m^-2]`.
        flx: Continuity-diagnosed vertical mass fluxes at interfaces, shape
            `(nz + 1,)` `[kg m^-2 * ds_unit s^-1]`.
        vel_init: Upwind initial vertical velocities at interfaces, shape
            `(nz + 1,)` `[ds_unit s^-1]`.
        ds: Vertical layer thicknesses, shape `(nz,)` `[ds_unit]`.
        dt: Substep duration, shape `()` `[s]`.
        weights: Precomputed non-uniform PPM weights from
            `compute_nonuniform_ppm_weights(ds)`.
        epsf: Relative flux mismatch tolerance (CMAQ default `1e-3`).
        max_vel_iter: Maximum adjustment iterations (CMAQ default `50`).

    Returns:
        Adjusted vertical velocities `vel_adj`, shape `(nz + 1,)` `[ds_unit s^-1]`.
    """
    nz = rjt.shape[0]
    cl, cr, dc, c6 = ppm_reconstruct_nonuniform(rjt, ds, weights=weights)

    # Face arrays for faces k = 1 .. nz (length nz):
    # - Upward flow (vel[k] > 0) draws from cell k - 1 (indices 0 .. nz - 1)
    # - Downward flow (vel[k] < 0, k = 1 .. nz - 1) draws from cell k
    #   (indices 1 .. nz - 1; top face k = nz is not adjusted when vel < 0)
    flx_f = flx[1:]
    not_top = jnp.arange(nz) < (nz - 1)

    cl_dn = jnp.concatenate([cl[1:], cl[-1:]], axis=0)
    dc_dn = jnp.concatenate([dc[1:], dc[-1:]], axis=0)
    c6_dn = jnp.concatenate([c6[1:], c6[-1:]], axis=0)
    ds_dn = jnp.concatenate([ds[1:], ds[-1:]], axis=0)

    f_target_up = flx_f * dt
    f_target_dn = -flx_f * dt

    f_pos_floor = 1.0e-18 if rjt.dtype == jnp.float32 else 0.0

    def _eval_masks(vel_f: jax.Array):
        is_up = vel_f > 0.0
        y_up = jnp.maximum(vel_f * dt, 0.0)
        x_up = y_up / ds
        f_ppm_up = y_up * (
            cr - 0.5 * x_up * (dc - c6 * (1.0 - _TWO3RDS * x_up))
        )
        need_up = (
            is_up
            & (jnp.abs(f_ppm_up - f_target_up) > epsf * f_target_up)
            & (f_target_up > f_pos_floor)
            & (f_ppm_up > f_pos_floor)
        )

        is_dn = (vel_f < 0.0) & not_top
        y_dn = jnp.maximum(-vel_f * dt, 0.0)
        x_dn = y_dn / ds_dn
        f_ppm_dn = y_dn * (
            cl_dn + 0.5 * x_dn * (dc_dn + c6_dn * (1.0 - _TWO3RDS * x_dn))
        )
        need_dn = (
            is_dn
            & (jnp.abs(f_ppm_dn - f_target_dn) > epsf * f_target_dn)
            & (f_target_dn > f_pos_floor)
            & (f_ppm_dn > f_pos_floor)
        )
        return need_up, f_ppm_up, need_dn, f_ppm_dn

    def _scan_body(vel_f: jax.Array, _):
        need_up, f_ppm_up, need_dn, f_ppm_dn = _eval_masks(vel_f)

        # Double-where safe division and sqrt to keep jax.grad NaN-free
        safe_f_up = jnp.where(need_up, f_ppm_up, 1.0)
        safe_ratio_up = jnp.where(need_up, f_target_up / safe_f_up, 1.0)
        vel_up = vel_f * jnp.sqrt(safe_ratio_up)

        safe_f_dn = jnp.where(need_dn, f_ppm_dn, 1.0)
        safe_ratio_dn = jnp.where(need_dn, f_target_dn / safe_f_dn, 1.0)
        vel_dn = vel_f * jnp.sqrt(safe_ratio_dn)

        vel_next = jnp.where(need_up, vel_up, jnp.where(need_dn, vel_dn, vel_f))
        return vel_next, None

    vel_f_adj, _ = jax.lax.scan(
        _scan_body,
        vel_init[1:],
        None,
        length=max_vel_iter,
    )
    need_up_end, _, need_dn_end, _ = _eval_masks(vel_f_adj)
    vel_f_adj = eqxi.error_if(
        vel_f_adj,
        jnp.any(need_up_end | need_dn_end),
        "zadv_step: VPPM velocity adjustment did not converge within `max_vel_iter`; "
        "increase `max_vel_iter` or reduce horizontal convergence.",
    )
    return jnp.concatenate([vel_init[:1], vel_f_adj], axis=0)


def _vppm_column_step(
    state: jax.Array,
    flx: jax.Array,
    vel_init: jax.Array,
    ds: jax.Array,
    dt: jax.Array,
    weights: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    epsf: float = _VPPM_EPSF,
    max_vel_iter: int = _VPPM_MAXCNT,
) -> tuple[jax.Array, jax.Array]:
    """Advance one 1D vertical column through CMAQ `VPPM` (`vppm.F`).

    Adjusts interface velocities using `rjt = state[:, -1]`, then reconstructs
    and advects all `n_spc + 1` coupled channels (`[q, rhoj]`) with the
    adjusted velocity field.

    Args:
        state: Column coupled state `[q, rhoj]`, shape `(nz, n_spc + 1)`.
        flx: Continuity-diagnosed interface mass fluxes, shape `(nz + 1,)`
            `[kg m^-2 * ds_unit s^-1]`.
        vel_init: Upwind initial vertical velocities, shape `(nz + 1,)`
            `[ds_unit s^-1]`.
        ds: Layer thicknesses, shape `(nz,)` `[ds_unit]`.
        dt: Substep duration, shape `()` `[s]`.
        weights: Precomputed non-uniform PPM weights.
        epsf: Relative flux tolerance in velocity adjustment.
        max_vel_iter: Maximum velocity-adjustment iterations.

    Returns:
        Tuple `(state_next, vel_adj)`:
            - `state_next`: Updated column coupled state, shape `(nz, n_spc + 1)`.
            - `vel_adj`: Adjusted interface vertical velocities, shape `(nz + 1,)`
              `[ds_unit s^-1]`.
    """
    vel_adj = _adjust_vppm_velocity(
        state[:, -1],
        flx,
        vel_init,
        ds,
        dt,
        weights,
        epsf=epsf,
        max_vel_iter=max_vel_iter,
    )

    cl, cr, dc, c6 = ppm_reconstruct_nonuniform(state, ds, weights=weights)
    ds_2d = ds[:, None]
    vel_2d = vel_adj[:, None]

    fm_int, fp_int = ppm_cell_outfluxes(
        cl, cr, dc, c6, vel_2d[:-1], vel_2d[1:], ds_2d, dt
    )

    # Bottom face FP(0) = 0 (impermeable ground), top inflow FM(nz + 1) (vppm.F lines 279-283)
    fp_0 = jnp.zeros_like(fp_int[:1])
    fm_top = jnp.maximum(-vel_2d[-1:] * dt, 0.0) * state[-1:]

    fp = jnp.concatenate([fp_0, fp_int], axis=0)  # FP(0 .. nz), len nz + 1
    fm = jnp.concatenate([fm_int, fm_top], axis=0)  # FM(1 .. nz + 1), len nz + 1

    state_next = state + (fp[:-1] - fp[1:] + fm[1:] - fm[:-1]) / ds_2d
    return state_next, vel_adj


def _vel_and_courant(
    rjt: jax.Array,
    flx: jax.Array,
    ds: jax.Array,
    delt: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute upwind vertical velocities and maximum Courant number (`zadvppmwrf.F`).

    Matches `zadvppmwrf.F` lines 376-410.

    Args:
        rjt: Current column air-density Jacobian, shape `(nz,)` `[kg m^-2]`.
        flx: Interface mass fluxes (`flx[0] = 0`), shape `(nz + 1,)`
            `[kg m^-2 * ds_unit s^-1]`.
        ds: Layer thicknesses, shape `(nz,)` `[ds_unit]`.
        delt: Remaining time step, shape `()` `[s]`.

    Returns:
        Tuple `(vel, cc)`:
            - `vel`: Upwind interface velocities, shape `(nz + 1,)` `[ds_unit s^-1]`.
            - `cc`: Maximum vertical Courant number, shape `()` `[dimensionless]`.
    """
    vel_0 = jnp.zeros((1,), dtype=rjt.dtype)
    vel_int = jnp.where(flx[1:-1] >= 0.0, flx[1:-1] / rjt[:-1], flx[1:-1] / rjt[1:])
    vel_top = flx[-1:] / rjt[-1:]
    vel = jnp.concatenate([vel_0, vel_int, vel_top], axis=0)

    cc_int = jnp.where(
        vel_int > 0.0,
        vel_int * delt / ds[:-1],
        -vel_int * delt / ds[1:],
    )
    cc_top = jnp.where(
        vel_top[0] > 0.0,
        vel_top[0] * delt / ds[-1],
        -vel_top[0] * delt / ds[-1],
    )
    cc = jnp.maximum(jnp.max(cc_int), cc_top)
    cc = jnp.maximum(cc, 0.0)
    return vel, cc


def _zadv_column(
    state0: jax.Array,
    rj1: jax.Array,
    ds: jax.Array,
    dt_sec: jax.Array,
    weights: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    epsf: float = _VPPM_EPSF,
    max_vel_iter: int = _VPPM_MAXCNT,
    max_cfl_iter: int = _ZADV_MAXITER,
    zero_top_flux: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Advance one 1D vertical column through CMAQ `wrf_cons` `ZADV` (`zadvppmwrf.F`).

    Args:
        state0: Initial column coupled state `[q, rhoj_init]`, shape
            `(nz, n_spc + 1)`.
        rj1: Start-of-step meteorological `DENSA_J`, shape `(nz,)` `[kg m^-2]`.
        ds: Layer thicknesses, shape `(nz,)` `[ds_unit]`.
        dt_sec: Synchronization time step, shape `()` `[s]`.
        weights: Precomputed non-uniform PPM weights.
        epsf: Relative flux tolerance in `VPPM`.
        max_vel_iter: Maximum `VPPM` velocity-adjustment iterations.
        max_cfl_iter: Maximum CFL subcycling iterations (`MAXITER = 30`).
        zero_top_flux: If `True`, enforce exact `flx[-1] = 0.0` at model top
            (eliminating `O(eps)` `cumsum` floating-point cancellation).

    Returns:
        Tuple `(state_final, vel_final)`:
            - `state_final`: Updated coupled state `[q_out, rhoj_out]`, shape
              `(nz, n_spc + 1)`.
            - `vel_final`: Final adjusted vertical velocities, shape
              `(nz + 1,)` `[ds_unit s^-1]`.
    """
    rjt0 = state0[:, -1]

    # Safe handling for dt_sec == 0 (no-op with finite gradients)
    is_zero_dt = dt_sec == 0.0
    safe_dt = jnp.where(is_zero_dt, 1.0, dt_sec)

    # Continuity-diagnosed horizontal mass divergence & vertical mass flux
    # (zadvppmwrf.F lines 341-374, with FBLN = 1.0).
    # Dividing by sum(ds) preserves exact zero top flux for any positive ds
    # scaling and is bit-for-bit identical to zadvppmwrf.F when sum(ds) == 1.0.
    divv = jnp.where(is_zero_dt, 0.0, (rj1 - rjt0) * (ds / safe_dt))
    drj = -jnp.sum(divv) / jnp.sum(ds)
    flx_upper = jnp.cumsum(-ds * drj - divv)
    if zero_top_flux:
        flx = jnp.concatenate(
            [
                jnp.zeros((1,), dtype=state0.dtype),
                flx_upper[:-1],
                jnp.zeros((1,), dtype=state0.dtype),
            ],
            axis=0,
        )
    else:
        flx = jnp.concatenate([jnp.zeros((1,), dtype=state0.dtype), flx_upper], axis=0)

    vel0, cc0 = _vel_and_courant(rjt0, flx, ds, dt_sec)

    def _cond(carry):
        _, _, cc, _ = carry
        return cc > 1.0

    @partial(jax.checkpoint, prevent_cse=False)
    def _body(carry):
        st, delt, cc, vel = carry
        safe_cc = jnp.where(cc > 1.0, cc, 1.0)
        # Strictly CFL-stable substep (CC_sub = 0.9 < 1.0) that never exceeds
        # remaining delt even when delt < 1.0 s (avoids backward-time stepping).
        dt_new = 0.9 * delt / safe_cc
        st_next, _ = _vppm_column_step(
            st, flx, vel, ds, dt_new, weights, epsf=epsf, max_vel_iter=max_vel_iter
        )
        delt_next = delt - dt_new
        vel_next, cc_next = _vel_and_courant(st_next[:, -1], flx, ds, delt_next)
        return (st_next, delt_next, cc_next, vel_next)

    st_loop, delt_loop, cc_loop, vel_loop = eqxi.while_loop(
        _cond,
        _body,
        (state0, dt_sec, cc0, vel0),
        max_steps=max_cfl_iter,
        kind="bounded",
        base=4,
    )

    st_loop = eqxi.error_if(
        st_loop,
        cc_loop > 1.0,
        "zadv_step: vertical CFL subcycling exceeded `max_cfl_iter` with CC > 1; "
        "increase `max_cfl_iter` or reduce horizontal mass divergence.",
    )

    state_final, vel_final = _vppm_column_step(
        st_loop,
        flx,
        vel_loop,
        ds,
        delt_loop,
        weights,
        epsf=epsf,
        max_vel_iter=max_vel_iter,
    )
    return state_final, vel_final


@op_scope("zadv")
def zadv_coupled_step(
    q: jax.Array,
    rhoj: jax.Array,
    rhoj_met_start: jax.Array,
    dt_sec: float | jax.Array,
    *,
    x3face: jax.Array | None = None,
    ds: jax.Array | None = None,
    epsf: float = _VPPM_EPSF,
    max_vel_iter: int = _VPPM_MAXCNT,
    max_cfl_iter: int = _ZADV_MAXITER,
    zero_top_flux: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance coupled 3D concentrations `q = rhoj * conc` and `rhoj` via CMAQ `ZADV` (`wrf_cons`).

    Matches `external/CMAQ/CCTM/src/vadv/wrf_cons/zadvppmwrf.F` and
    `external/CMAQ/CCTM/src/vadv/local_cons/vppm.F`. Diagnoses vertical mass
    fluxes from the difference between start-of-step met `DENSA_J`
    (`rhoj_met_start`) and horizontally advected `rhoj`, normalizes the
    column-mean convergence rate by `sum(ds)` so both normalized sigma grids
    (`sum(ds) = 1.0`) and general positive `ds` grids conserve column mass,
    subcycles per column whenever `CC > 1.0` (raising via `eqxi.error_if` if
    `max_cfl_iter` or `max_vel_iter` is exceeded), and advects all species
    together with `rhoj`.

    Args:
        q: Coupled species concentrations (`rhoj * conc`), shape
            `(nz, ny, nx, n_spc)` `[kg m^-2 ppmV]`.
        rhoj: Horizontally advected air-density Jacobian (`RJT` from `HADV`),
            shape `(nz, ny, nx)` `[kg m^-2]`.
        rhoj_met_start: Start-of-sync-step meteorological `DENSA_J` (`RHOJM1`),
            shape `(nz, ny, nx)` `[kg m^-2]`.
        dt_sec: Synchronization time step (`>= 0`), shape `()` `[s]`.
        x3face: Vertical interface coordinates (`X3FACE_GD`), shape `(nz + 1,)`
            `[dimensionless]` (or `[m]`). Provide exactly one of `x3face` or `ds`.
        ds: Vertical layer thicknesses `|diff(x3face)|`, shape `(nz,)`
            `[dimensionless]` (or `[m]`). Provide exactly one of `x3face` or `ds`.
        epsf: Relative flux tolerance for `VPPM` velocity adjustment
            (default `1e-3`; tighten e.g. to `1e-10` for smooth AD optimization).
        max_vel_iter: Maximum `VPPM` velocity-adjustment iterations (default `50`).
        max_cfl_iter: Maximum per-column CFL subcycling iterations (default `30`).
        zero_top_flux: If `True` (default), clamp the top-face flux `flx[-1]`
            to exact `0.0` (removing `O(eps)` `cumsum` cancellation for exact
            column mass conservation); set `False` to retain raw `cumsum`
            roundoff matching untouched `zadvppmwrf.F`.

    Returns:
        Tuple `(q_out, rhoj_out, w_vel)`:
            - `q_out`: Updated coupled concentrations, shape `(nz, ny, nx, n_spc)`
              `[kg m^-2 ppmV]`.
            - `rhoj_out`: Vertically advected air-density Jacobian, shape
              `(nz, ny, nx)` `[kg m^-2]`.
            - `w_vel`: Final adjusted vertical velocity at layer interfaces
              (positive upward, `w_vel[0] = 0`), shape `(nz + 1, ny, nx)`
              `[ds_unit s^-1]` (`[s^-1]` for sigma coordinates).
    """
    if max_vel_iter < 1:
        raise ValueError(f"max_vel_iter must be >= 1, got {max_vel_iter}")
    if max_cfl_iter < 1:
        raise ValueError(f"max_cfl_iter must be >= 1, got {max_cfl_iter}")
    if epsf <= 0.0:
        raise ValueError(f"epsf must be > 0, got {epsf}")

    q_in = jnp.asarray(q)
    dtype = q_in.dtype if jnp.issubdtype(q_in.dtype, jnp.floating) else jnp.float64
    q0 = q_in.astype(dtype)
    rhoj0 = jnp.asarray(rhoj, dtype=dtype)
    rj1 = jnp.asarray(rhoj_met_start, dtype=dtype)
    dt_arr = jnp.asarray(dt_sec, dtype=dtype)

    if q0.ndim != 4:
        raise ValueError(f"q must have shape (nz, ny, nx, n_spc), got {q0.shape}")
    nz, ny, nx, n_spc = q0.shape
    if rhoj0.shape != (nz, ny, nx):
        raise ValueError(f"rhoj must have shape {(nz, ny, nx)}, got {rhoj0.shape}")
    if rj1.shape != (nz, ny, nx):
        raise ValueError(
            f"rhoj_met_start must have shape {(nz, ny, nx)}, got {rj1.shape}"
        )

    dt_arr = eqxi.error_if(
        dt_arr,
        (~jnp.isfinite(dt_arr)) | (dt_arr < 0.0),
        "zadv_step: `dt_sec` must be finite and >= 0.",
    )

    ds_arr = _resolve_ds(nz, x3face=x3face, ds=ds, dtype=dtype)
    weights = compute_nonuniform_ppm_weights(ds_arr)

    # Scan over y-rows (with per-row checkpointing) and vmap over nx columns per row
    # so reverse-mode AD never holds all ny*nx VPPM intermediates simultaneously.
    state0 = jnp.concatenate([q0, rhoj0[..., None]], axis=-1)
    state_rows = jnp.moveaxis(state0, 0, 2)  # (ny, nx, nz, n_spc + 1)
    rj1_rows = jnp.moveaxis(rj1, 0, 2)  # (ny, nx, nz)

    def _run_col(st_col: jax.Array, rj1_col: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _zadv_column(
            st_col,
            rj1_col,
            ds_arr,
            dt_arr,
            weights,
            epsf=epsf,
            max_vel_iter=max_vel_iter,
            max_cfl_iter=max_cfl_iter,
            zero_top_flux=zero_top_flux,
        )

    @partial(jax.checkpoint, prevent_cse=False)
    def _scan_row(
        _carry: None,
        row_in: tuple[jax.Array, jax.Array],
    ) -> tuple[None, tuple[jax.Array, jax.Array]]:
        st_row, rj1_row = row_in
        return None, jax.vmap(_run_col)(st_row, rj1_row)

    _, (state_out_rows, vel_out_rows) = jax.lax.scan(
        _scan_row, None, (state_rows, rj1_rows)
    )

    state_out = jnp.moveaxis(state_out_rows, 2, 0)
    w_vel = jnp.moveaxis(vel_out_rows, 2, 0)
    return state_out[..., :-1], state_out[..., -1], w_vel


def zadv_step(
    conc: jax.Array,
    rhoj: jax.Array,
    rhoj_met_start: jax.Array,
    dt_sec: float | jax.Array,
    *,
    x3face: jax.Array | None = None,
    ds: jax.Array | None = None,
    epsf: float = _VPPM_EPSF,
    max_vel_iter: int = _VPPM_MAXCNT,
    max_cfl_iter: int = _ZADV_MAXITER,
    zero_top_flux: bool = True,
    return_wvel: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
    """Advance uncoupled 3D mixing ratios through one CMAQ `wrf_cons` vertical advection step.

    Couples `conc` with horizontally advected `rhoj` (`q = rhoj * conc`),
    delegates to `zadv_coupled_step`, and uncouples `conc_out = q_out / rhoj_out`.

    Args:
        conc: Input gas-phase mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`.
        rhoj: Horizontally advected air-density Jacobian (`RJT` from `HADV`),
            shape `(nz, ny, nx)` `[kg m^-2]`.
        rhoj_met_start: Start-of-sync-step meteorological `DENSA_J` (`RHOJM1`),
            shape `(nz, ny, nx)` `[kg m^-2]`.
        dt_sec: Synchronization time step (`>= 0`), shape `()` `[s]`.
        x3face: Vertical interface coordinates (`X3FACE_GD`), shape `(nz + 1,)`
            `[dimensionless]` (or `[m]`). Provide exactly one of `x3face` or `ds`.
        ds: Vertical layer thicknesses `|diff(x3face)|`, shape `(nz,)`
            `[dimensionless]` (or `[m]`). Provide exactly one of `x3face` or `ds`.
        epsf: Relative flux tolerance for `VPPM` velocity adjustment
            (default `1e-3`).
        max_vel_iter: Maximum `VPPM` velocity-adjustment iterations (default `50`).
        max_cfl_iter: Maximum per-column CFL subcycling iterations (default `30`).
        zero_top_flux: If `True` (default), clamp top-face flux `flx[-1]` to
            exact `0.0`; set `False` to retain raw `cumsum` roundoff.
        return_wvel: If `True`, also return interface vertical velocity `w_vel`.

    Returns:
        `(conc_out, rhoj_out)` by default, or `(conc_out, rhoj_out, w_vel)` when
        `return_wvel=True`:
            - `conc_out`: Updated gas-phase mixing ratios, shape
              `(nz, ny, nx, n_spc)` `[ppmV]`.
            - `rhoj_out`: Vertically advected `DENSA_J`, shape `(nz, ny, nx)`
              `[kg m^-2]`.
            - `w_vel`: Adjusted vertical velocity at layer interfaces,
              shape `(nz + 1, ny, nx)` `[ds_unit s^-1]` (`[s^-1]` for sigma grids).
    """
    c_in = jnp.asarray(conc)
    dtype = c_in.dtype if jnp.issubdtype(c_in.dtype, jnp.floating) else jnp.float64
    conc0 = c_in.astype(dtype)
    rhoj0 = jnp.asarray(rhoj, dtype=dtype)
    if conc0.ndim != 4:
        raise ValueError(
            f"conc must have shape (nz, ny, nx, n_spc), got {conc0.shape}"
        )
    if rhoj0.shape != conc0.shape[:3]:
        raise ValueError(
            f"rhoj must have shape {conc0.shape[:3]}, got {rhoj0.shape}"
        )

    q_out, rhoj_out, w_vel = zadv_coupled_step(
        rhoj0[..., None] * conc0,
        rhoj0,
        rhoj_met_start,
        dt_sec,
        x3face=x3face,
        ds=ds,
        epsf=epsf,
        max_vel_iter=max_vel_iter,
        max_cfl_iter=max_cfl_iter,
        zero_top_flux=zero_top_flux,
    )
    conc_out = q_out / rhoj_out[..., None]
    if return_wvel:
        return conc_out, rhoj_out, w_vel
    return conc_out, rhoj_out
