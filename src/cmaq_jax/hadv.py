"""CMAQ v6.0 3D PPM horizontal advection (`HADV`) in JAX.

Faithful `float64`, `jax.jit`-able, `jax.vmap`-able, and `jax.grad`-differentiable
port of CMAQ's Piecewise Parabolic Method horizontal advection module:
- `external/CMAQ/CCTM/src/hadv/ppm/hadvppm.F`
- `external/CMAQ/CCTM/src/hadv/ppm/x_ppm.F`
- `external/CMAQ/CCTM/src/hadv/ppm/y_ppm.F`
- `external/CMAQ/CCTM/src/hadv/ppm/hppm.F`
- `external/CMAQ/CCTM/src/hadv/ppm/zfdbc.f`
- `external/CMAQ/CCTM/src/hadv/ppm/hcontvel.F`
- `external/CMAQ/CCTM/src/hadv/ppm/rdbcon.F`
- `external/CMAQ/CCTM/src/driver/advstep.F` (CFL / HDIV subcycling)

3D Transport Conventions:
- Prognostic mixing ratios `conc` have shape `(nz, ny, nx, n_spc)` `[ppmV]`.
- Air-density Jacobian `rhoj` (CMAQ `DENSA_J`) has shape `(nz, ny, nx)` `[kg m^-2]`.
- Coupled transport concentrations `q = rhoj * conc` have shape
  `(nz, ny, nx, n_spc)` `[kg m^-2 ppmV]`.
- Arakawa-C staggered contravariant horizontal winds have shapes:
  - `u` (CMAQ `UWINDC`): `(nz, ny, nx + 1)` `[m s^-1]`
  - `v` (CMAQ `VWINDC`): `(nz, ny + 1, nx)` `[m s^-1]`
- Horizontal grid spacing: supports both conformal grids (`dx1`, `dx2` scalar
  `()` `[m]`, `GDTYP=2/5/6`) and Lat-Lon grids (`GDTYP=1`, `LATGRD3`, where
  `dx2 = DG2M * YCELL` is scalar `()` `[m]` and zonal spacing
  `dx1(y) = DG2M * XCELL * cos(lat(y))` has shape `(ny,)` `[m]`).
- Conservation note: on `LATGRD3` grids with 1D `dx1(y)`, the X-sweep is uniform
  along each latitude row `y` and the Y-sweep uses scalar `dx2` (matching CMAQ
  `y_ppm.F` where `DENSA_J = rho * J` carries the metric Jacobian); under closed
  boundaries, both sweeps conserve unweighted `sum_{z,y,x} q` (not spherical
  area-weighted `sum A(y) q`) and preserve well-mixed uniformity `q / rhoj = const`.

Design notes vs. CMAQ Fortran:
- Within a single sync step, `u`, `v`, and `bcon` are held static across
  substeps (whereas CMAQ `hcontvel.F` and `rdbcon.F` re-interpolate to each
  substep midpoint `FTIME + ASTEP / 2`).
- `compute_hadv_substeps` uses exact fractional substeps `dt_sub = dt_sec / n_sub`
  (whereas CMAQ `advstep.F` restricts `ASTEP(LVL)` to integer-second divisors of
  `SYNCSTEP`).
- For consecutive multi-sync-step integration matching CMAQ's persistent
  `SAVE :: XYFIRST(:)` alternation when `n_substeps` is odd, pass
  `return_xy_first=True` to `hadv_step` (or use `hadv_coupled_step`) and thread
  `xy_first` into the next sync step.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import equinox.internal as eqxi
import jax
import jax.numpy as jnp

from cmaq_jax.ppm import hppm_1d
from cmaq_jax.profiling import op_scope

_ZFDBC_SMALL: float = 1.0e-3  # Minimum wind speed for ZFDBC extrapolation [m s^-1]
_DEFAULT_CFL_MAX: float = 0.75  # CMAQ default horizontal advection CFL limit
_DEFAULT_HDIV_LIM: float = 0.90  # CMAQ default horizontal divergence stability limit
_INT32_MAX: int = 2**31 - 1
_INT32_MAX_F64: float = float(_INT32_MAX)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "west",
        "east",
        "south",
        "north",
        "rhoj_west",
        "rhoj_east",
        "rhoj_south",
        "rhoj_north",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class HadvBcon:
    """Lateral boundary concentrations and air-density Jacobians for 3D `HADV`.

    Matches CMAQ `RDBCON` perimeter data for gas-phase species (`[ppmV]`) and
    boundary `DENSA_J` (`[kg m^-2]`). Registered as a JAX PyTree so gradients
    can be taken with respect to lateral boundary conditions.

    Attributes:
        west: West-boundary mixing ratios, shape `(nz, ny, n_spc)` `[ppmV]`.
        east: East-boundary mixing ratios, shape `(nz, ny, n_spc)` `[ppmV]`.
        south: South-boundary mixing ratios, shape `(nz, nx, n_spc)` `[ppmV]`.
        north: North-boundary mixing ratios, shape `(nz, nx, n_spc)` `[ppmV]`.
        rhoj_west: West-boundary `DENSA_J`, shape `(nz, ny)` `[kg m^-2]`.
        rhoj_east: East-boundary `DENSA_J`, shape `(nz, ny)` `[kg m^-2]`.
        rhoj_south: South-boundary `DENSA_J`, shape `(nz, nx)` `[kg m^-2]`.
        rhoj_north: North-boundary `DENSA_J`, shape `(nz, nx)` `[kg m^-2]`.
    """

    west: jax.Array
    east: jax.Array
    south: jax.Array
    north: jax.Array
    rhoj_west: jax.Array
    rhoj_east: jax.Array
    rhoj_south: jax.Array
    rhoj_north: jax.Array

    @classmethod
    def from_interior(cls, conc: jax.Array, rhoj: jax.Array) -> HadvBcon:
        """Build initial-edge Dirichlet lateral BCs by replicating interior edge cells.

        Note: The resulting `HadvBcon` holds the edge values from `(conc, rhoj)`
        fixed across all X/Y substeps of a sync step (it is not dynamically
        re-synced to evolving edge cells between substeps).

        Args:
            conc: Interior mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`.
            rhoj: Interior air-density Jacobian, shape `(nz, ny, nx)` `[kg m^-2]`.

        Returns:
            `HadvBcon` populated from the outermost interior cells.
        """
        c_in = jnp.asarray(conc)
        dtype = c_in.dtype if jnp.issubdtype(c_in.dtype, jnp.floating) else jnp.float64
        c = c_in.astype(dtype)
        rj = jnp.asarray(rhoj, dtype=dtype)
        return cls(
            west=c[:, :, 0, :],
            east=c[:, :, -1, :],
            south=c[:, 0, :, :],
            north=c[:, -1, :, :],
            rhoj_west=rj[:, :, 0],
            rhoj_east=rj[:, :, -1],
            rhoj_south=rj[:, 0, :],
            rhoj_north=rj[:, -1, :],
        )


def contravariant_winds_from_mass_flux(
    uhat_jd: jax.Array,
    vhat_jd: jax.Array,
    rhoj: jax.Array,
    *,
    rhoj_halo: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Convert coupled horizontal mass fluxes (`UHAT_JD`, `VHAT_JD`) to contravariant winds.

    Matches CMAQ `external/CMAQ/CCTM/src/hadv/ppm/hcontvel.F` (`CSTAGUV = .FALSE.`
    path, lines 340-368) by dividing face mass fluxes by face-averaged `DENSA_J`.

    Args:
        uhat_jd: Coupled contravariant x-velocity (`u * rho * J`) on x-faces,
            shape `(nz, ny, nx + 1)` `[kg m^-1 s^-1]`.
        vhat_jd: Coupled contravariant y-velocity (`v * rho * J`) on y-faces,
            shape `(nz, ny + 1, nx)` `[kg m^-1 s^-1]`.
        rhoj: Interior air-density Jacobian (`DENSA_J`), shape `(nz, ny, nx)`
            `[kg m^-2]`.
        rhoj_halo: Optional 1-cell laterally padded `DENSA_J`, shape
            `(nz, ny + 2, nx + 2)` `[kg m^-2]`. Defaults to edge replication
            of `rhoj`.

    Returns:
        Tuple `(u, v)` of C-staggered contravariant horizontal velocities:
            - `u`: shape `(nz, ny, nx + 1)` `[m s^-1]`
            - `v`: shape `(nz, ny + 1, nx)` `[m s^-1]`
    """
    u_in = jnp.asarray(uhat_jd)
    dtype = u_in.dtype if jnp.issubdtype(u_in.dtype, jnp.floating) else jnp.float64
    uhat = u_in.astype(dtype)
    vhat = jnp.asarray(vhat_jd, dtype=dtype)
    rhoj_arr = jnp.asarray(rhoj, dtype=dtype)
    if rhoj_arr.ndim != 3:
        raise ValueError(f"rhoj must have shape (nz, ny, nx), got {rhoj_arr.shape}")
    nz, ny, nx = rhoj_arr.shape
    if uhat.shape != (nz, ny, nx + 1):
        raise ValueError(
            f"uhat_jd must have shape {(nz, ny, nx + 1)}, got {uhat.shape}"
        )
    if vhat.shape != (nz, ny + 1, nx):
        raise ValueError(
            f"vhat_jd must have shape {(nz, ny + 1, nx)}, got {vhat.shape}"
        )

    if rhoj_halo is None:
        rhoj_pad = jnp.pad(rhoj_arr, ((0, 0), (1, 1), (1, 1)), mode="edge")
    else:
        halo = jnp.asarray(rhoj_halo, dtype=dtype)
        if halo.shape != (nz, ny + 2, nx + 2):
            raise ValueError(
                f"rhoj_halo must have shape {(nz, ny + 2, nx + 2)}, got {halo.shape}"
            )
        rhoj_pad = halo.at[:, 1:-1, 1:-1].set(rhoj_arr)

    dj_u = 0.5 * (rhoj_pad[:, 1:-1, 1:] + rhoj_pad[:, 1:-1, :-1])
    dj_v = 0.5 * (rhoj_pad[:, 1:, 1:-1] + rhoj_pad[:, :-1, 1:-1])
    return uhat / dj_u, vhat / dj_v


def zfdbc(
    c1: jax.Array,
    c2: jax.Array,
    v1: jax.Array,
    v2: jax.Array,
) -> jax.Array:
    """Zero Flux Divergence Boundary Condition (`zfdbc.f`, Pleim 1991).

    Extrapolates outflow ghost-cell concentrations using:
        if |v1| >= 1e-3 and v1 * v2 > 0:
            out = max(0, c1 - (v2 / v1) * (c2 - c1))
        else:
            out = c1
    Uses a double-`where` denominator guard so `jax.grad` never produces `NaN`
    at `v1 = 0`. Note that CMAQ's exact `|v1| >= 1e-3` switch is piecewise
    discontinuous at `|v1| = 1e-3 m s^-1`.

    Args:
        c1: Outermost interior coupled value, shape `(..., n_var)` `[kg m^-2 ppmV]`.
        c2: Second interior coupled value, shape `(..., n_var)` `[kg m^-2 ppmV]`.
        v1: Boundary face contravariant velocity, broadcastable to `c1` `[m s^-1]`.
        v2: Adjacent interior face contravariant velocity, broadcastable to `c1`
            `[m s^-1]`.

    Returns:
        Extrapolated outflow ghost-cell value, shape matching `c1` `[kg m^-2 ppmV]`.
    """
    active = (jnp.abs(v1) >= _ZFDBC_SMALL) & (v1 * v2 > 0.0)
    safe_v1 = jnp.where(active, v1, 1.0)
    extrap = jnp.maximum(0.0, c1 - (v2 / safe_v1) * (c2 - c1))
    return jnp.where(active, extrap, c1)


def _validate_dx1(dx1_arr: jax.Array, ny: int) -> None:
    """Validate that `dx1_arr` is scalar `()` (conformal) or 1D `(ny,)` (`LATGRD3`)."""
    if dx1_arr.ndim == 0:
        return
    if dx1_arr.ndim == 1 and dx1_arr.shape[0] == ny:
        return
    raise ValueError(
        f"dx1 must be scalar () or 1D ({ny},) for LATGRD3, got shape {dx1_arr.shape}"
    )


def compute_hadv_substeps(
    u: jax.Array,
    v: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    cfl_max: float = _DEFAULT_CFL_MAX,
    hdiv_lim: float = _DEFAULT_HDIV_LIM,
    max_substeps: int | None = None,
) -> jax.Array:
    """Compute per-layer horizontal advection substep counts (`advstep.F`).

    Enforces both the horizontal Courant condition
    `max(|u|/dx1, |v|/dx2) * dt_sub < cfl_max` and the horizontal divergence
    stability criterion `max(du/dx + dv/dy) * dt_sub < hdiv_lim` independently
    for each vertical layer. Raises a runtime error via `eqxi.error_if` if
    inputs are invalid (`dt_sec < 0`, `dx1 <= 0`, `dx2 <= 0`) or if required
    substeps exceed `max_substeps` / `int32` range.

    Args:
        u: Contravariant x-velocity on x-faces, shape `(nz, ny, nx + 1)` `[m s^-1]`.
        v: Contravariant y-velocity on y-faces, shape `(nz, ny + 1, nx)` `[m s^-1]`.
        dx1: Horizontal grid spacing in x (`> 0`), shape `()` (conformal) or
            `(ny,)` (`LATGRD3`) `[m]`.
        dx2: Horizontal grid spacing in y (`> 0`), shape `()` `[m]`.
        dt_sec: Synchronization time step (`>= 0`), shape `()` `[s]`.
        cfl_max: Maximum Courant number per substep (CMAQ default `0.75`)
            `[dimensionless]`.
        hdiv_lim: Maximum positive horizontal divergence product per substep
            (CMAQ default `0.90`) `[dimensionless]`.
        max_substeps: Optional upper bound enforced via `eqxi.error_if`.

    Returns:
        Per-layer substep count `n_substeps`, shape `(nz,)` `[int32]`, `>= 1`.
    """
    if cfl_max <= 0.0:
        raise ValueError(f"cfl_max must be > 0, got {cfl_max}")
    if hdiv_lim <= 0.0:
        raise ValueError(f"hdiv_lim must be > 0, got {hdiv_lim}")
    if max_substeps is not None and max_substeps < 1:
        raise ValueError(f"max_substeps must be >= 1, got {max_substeps}")

    u_arr = jnp.asarray(u, dtype=jnp.float64)
    v_arr = jnp.asarray(v, dtype=jnp.float64)
    dx1_arr = jnp.asarray(dx1, dtype=jnp.float64)
    dx2_arr = jnp.asarray(dx2, dtype=jnp.float64)
    dt_arr = jnp.asarray(dt_sec, dtype=jnp.float64)
    _validate_dx1(dx1_arr, u_arr.shape[1])

    invalid = (
        (~jnp.isfinite(dt_arr))
        | (dt_arr < 0.0)
        | jnp.any((~jnp.isfinite(dx1_arr)) | (dx1_arr <= 0.0))
        | (~jnp.isfinite(dx2_arr))
        | (dx2_arr <= 0.0)
    )
    safe_dx1 = jnp.where(invalid, 1.0, dx1_arr)
    safe_dx2 = jnp.where(invalid, 1.0, dx2_arr)
    safe_dt = jnp.where(invalid, 0.0, dt_arr)

    if safe_dx1.ndim == 0:
        max_u_rate = jnp.max(jnp.abs(u_arr), axis=(1, 2)) / safe_dx1
        dx1_3d = safe_dx1
    else:
        dx1_3d = safe_dx1[None, :, None]
        max_u_rate = jnp.max(jnp.abs(u_arr) / dx1_3d, axis=(1, 2))
    max_v_rate = jnp.max(jnp.abs(v_arr), axis=(1, 2)) / safe_dx2
    wind_idx = jnp.maximum(max_u_rate, max_v_rate)

    hdiv = (
        (u_arr[:, :, 1:] - u_arr[:, :, :-1]) / dx1_3d
        + (v_arr[:, 1:, :] - v_arr[:, :-1, :]) / safe_dx2
    )
    max_hdiv = jnp.maximum(jnp.max(hdiv, axis=(1, 2)), 0.0)

    cfl_ratio = safe_dt * wind_idx / jnp.asarray(cfl_max, dtype=jnp.float64)
    hdiv_ratio = safe_dt * max_hdiv / jnp.asarray(hdiv_lim, dtype=jnp.float64)
    raw_steps = jnp.maximum(
        jnp.floor(jax.lax.stop_gradient(cfl_ratio)) + 1.0,
        jnp.floor(jax.lax.stop_gradient(hdiv_ratio)) + 1.0,
    )

    limit_f64 = (
        _INT32_MAX_F64
        if max_substeps is None
        else float(min(max_substeps, _INT32_MAX))
    )
    exceeds = jnp.any((~jnp.isfinite(raw_steps)) | (raw_steps > limit_f64))

    raw_steps = eqxi.error_if(
        raw_steps,
        invalid,
        "compute_hadv_substeps: requires finite dt_sec >= 0, dx1 > 0, and dx2 > 0.",
    )
    overflow_msg = (
        "compute_hadv_substeps: required substeps `n_substeps` overflows int32."
        if max_substeps is None
        else "hadv_step: required HADV substeps exceeds `max_substeps`; "
        "increase `max_substeps` or supply a fixed `n_substeps`."
    )
    raw_steps = eqxi.error_if(raw_steps, exceeds, overflow_msg)

    return jnp.clip(raw_steps, 1.0, limit_f64).astype(jnp.int32)


def _x_ppm_layer(
    state: jax.Array,
    u_layer: jax.Array,
    bcon_west: jax.Array,
    bcon_east: jax.Array,
    dx1: jax.Array,
    dt_sub: jax.Array,
) -> jax.Array:
    """Single-layer 1D X-sweep (`x_ppm.F`) over coupled `[q, rhoj]`.

    Args:
        state: Layer coupled state `[q, rhoj]`, shape `(ny, nx, n_spc + 1)`.
        u_layer: Layer contravariant x-velocity, shape `(ny, nx + 1)` `[m s^-1]`.
        bcon_west: Coupled west BC `[bcon_w * rhoj_w, rhoj_w]`, shape `(ny, n_spc + 1)`.
        bcon_east: Coupled east BC `[bcon_e * rhoj_e, rhoj_e]`, shape `(ny, n_spc + 1)`.
        dx1: Grid spacing in x, shape `()` `[m]`.
        dt_sub: Substep length, shape `()` `[s]`.

    Returns:
        Updated layer coupled state, shape `(ny, nx, n_spc + 1)`.
    """
    nx = state.shape[1]
    u_w = u_layer[:, 0:1]
    u_e = u_layer[:, -1:]

    if nx >= 2:
        outflow_w = zfdbc(state[:, 0, :], state[:, 1, :], u_w, u_layer[:, 1:2])
        outflow_e = zfdbc(state[:, -1, :], state[:, -2, :], u_e, u_layer[:, -2:-1])
    else:
        outflow_w = state[:, 0, :]
        outflow_e = state[:, -1, :]

    ghost_w = jnp.where(u_w < 0.0, outflow_w, bcon_west)[:, None, :]
    ghost_e = jnp.where(u_e > 0.0, outflow_e, bcon_east)[:, None, :]

    # SWP = 3 ghost cells on each side (x_ppm.F lines 421-441)
    con_pad = jnp.concatenate(
        [ghost_w, ghost_w, ghost_w, state, ghost_e, ghost_e, ghost_e],
        axis=1,
    )
    ds_x = dx1 if dx1.ndim == 0 else dx1[:, None, None]
    return hppm_1d(con_pad, u_layer, dt_sub, ds_x, domain_lo=True, domain_hi=True)


def _y_ppm_layer(
    state: jax.Array,
    v_layer: jax.Array,
    bcon_south: jax.Array,
    bcon_north: jax.Array,
    dx2: jax.Array,
    dt_sub: jax.Array,
) -> jax.Array:
    """Single-layer 1D Y-sweep (`y_ppm.F`) over coupled `[q, rhoj]`.

    Args:
        state: Layer coupled state `[q, rhoj]`, shape `(ny, nx, n_spc + 1)`.
        v_layer: Layer contravariant y-velocity, shape `(ny + 1, nx)` `[m s^-1]`.
        bcon_south: Coupled south BC `[bcon_s * rhoj_s, rhoj_s]`, shape `(nx, n_spc + 1)`.
        bcon_north: Coupled north BC `[bcon_n * rhoj_n, rhoj_n]`, shape `(nx, n_spc + 1)`.
        dx2: Grid spacing in y, shape `()` `[m]`.
        dt_sub: Substep length, shape `()` `[s]`.

    Returns:
        Updated layer coupled state, shape `(ny, nx, n_spc + 1)`.
    """
    ny = state.shape[0]
    # Transpose to (nx, ny, n_var) so y is axis -2 for hppm_1d
    state_t = jnp.swapaxes(state, 0, 1)
    v_t = jnp.swapaxes(v_layer, 0, 1)  # (nx, ny + 1)

    v_s = v_t[:, 0:1]
    v_n = v_t[:, -1:]

    if ny >= 2:
        outflow_s = zfdbc(state_t[:, 0, :], state_t[:, 1, :], v_s, v_t[:, 1:2])
        outflow_n = zfdbc(state_t[:, -1, :], state_t[:, -2, :], v_n, v_t[:, -2:-1])
    else:
        outflow_s = state_t[:, 0, :]
        outflow_n = state_t[:, -1, :]

    ghost_s = jnp.where(v_s < 0.0, outflow_s, bcon_south)[:, None, :]
    ghost_n = jnp.where(v_n > 0.0, outflow_n, bcon_north)[:, None, :]

    # SWP = 3 ghost cells on each side (y_ppm.F lines 417-437)
    con_pad = jnp.concatenate(
        [ghost_s, ghost_s, ghost_s, state_t, ghost_n, ghost_n, ghost_n],
        axis=1,
    )
    out_t = hppm_1d(con_pad, v_t, dt_sub, dx2, domain_lo=True, domain_hi=True)
    return jnp.swapaxes(out_t, 0, 1)


def _pack_coupled_bcon(
    q: jax.Array,
    rhoj: jax.Array,
    bcon: HadvBcon | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Couple lateral boundary concentrations with boundary `DENSA_J` (`rdbcon.F`).

    Appends `rhoj_bdy` as the final channel (`n_spc`) matching `rdbcon.F` line 470.
    When `bcon is None`, freezes the initial interior perimeter `(q0, rhoj0)` as
    a fixed initial-edge Dirichlet BC across all substeps of the sync step.

    Args:
        q: Coupled interior concentrations, shape `(nz, ny, nx, n_spc)` `[kg m^-2 ppmV]`.
        rhoj: Interior air-density Jacobian, shape `(nz, ny, nx)` `[kg m^-2]`.
        bcon: Optional `HadvBcon` lateral boundary data. When `None`, frozen
            initial interior edge cells are used for inflow faces.

    Returns:
        Tuple `(bw, be, bs, bn)` of coupled boundary arrays:
            - `bw`, `be`: shape `(nz, ny, n_spc + 1)`
            - `bs`, `bn`: shape `(nz, nx, n_spc + 1)`
    """
    nz, ny, nx, n_spc = q.shape
    if bcon is None:
        bw = jnp.concatenate([q[:, :, 0, :], rhoj[:, :, 0, None]], axis=-1)
        be = jnp.concatenate([q[:, :, -1, :], rhoj[:, :, -1, None]], axis=-1)
        bs = jnp.concatenate([q[:, 0, :, :], rhoj[:, 0, :, None]], axis=-1)
        bn = jnp.concatenate([q[:, -1, :, :], rhoj[:, -1, :, None]], axis=-1)
        return bw, be, bs, bn

    dtype = q.dtype
    w = jnp.asarray(bcon.west, dtype=dtype)
    e = jnp.asarray(bcon.east, dtype=dtype)
    s = jnp.asarray(bcon.south, dtype=dtype)
    n = jnp.asarray(bcon.north, dtype=dtype)
    rjw = jnp.asarray(bcon.rhoj_west, dtype=dtype)
    rje = jnp.asarray(bcon.rhoj_east, dtype=dtype)
    rjs = jnp.asarray(bcon.rhoj_south, dtype=dtype)
    rjn = jnp.asarray(bcon.rhoj_north, dtype=dtype)

    if w.shape != (nz, ny, n_spc) or e.shape != (nz, ny, n_spc):
        raise ValueError(
            f"bcon west/east must have shape {(nz, ny, n_spc)}, got {w.shape}, {e.shape}"
        )
    if s.shape != (nz, nx, n_spc) or n.shape != (nz, nx, n_spc):
        raise ValueError(
            f"bcon south/north must have shape {(nz, nx, n_spc)}, got {s.shape}, {n.shape}"
        )
    if rjw.shape != (nz, ny) or rje.shape != (nz, ny):
        raise ValueError(
            f"bcon rhoj_west/east must have shape {(nz, ny)}, got {rjw.shape}, {rje.shape}"
        )
    if rjs.shape != (nz, nx) or rjn.shape != (nz, nx):
        raise ValueError(
            f"bcon rhoj_south/north must have shape {(nz, nx)}, got {rjs.shape}, {rjn.shape}"
        )

    bw = jnp.concatenate([w * rjw[..., None], rjw[..., None]], axis=-1)
    be = jnp.concatenate([e * rje[..., None], rje[..., None]], axis=-1)
    bs = jnp.concatenate([s * rjs[..., None], rjs[..., None]], axis=-1)
    bn = jnp.concatenate([n * rjn[..., None], rjn[..., None]], axis=-1)
    return bw, be, bs, bn


@op_scope("hadv")
def hadv_coupled_step(
    q: jax.Array,
    rhoj: jax.Array,
    u: jax.Array,
    v: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    bcon: HadvBcon | None = None,
    xy_first: jax.Array | bool | None = None,
    cfl_max: float = _DEFAULT_CFL_MAX,
    hdiv_lim: float = _DEFAULT_HDIV_LIM,
    max_substeps: int = 256,
    n_substeps: int | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance coupled 3D concentrations `q = rhoj * conc` and `rhoj` via CMAQ `HADV`.

    Matches `external/CMAQ/CCTM/src/hadv/ppm/hadvppm.F`: advects all `n_spc`
    coupled species together with `rhoj` in the `(n_spc + 1)`-th channel using
    X-Y alternating operator splitting (`X→Y`, then `Y→X`, ...) and per-layer
    CFL/divergence subcycling. Raises via `eqxi.error_if` if required substeps
    exceed `max_substeps` or if `dt_sec < 0` / `dx1 <= 0` / `dx2 <= 0`.

    Differentiability:
        - When `n_substeps=None`, adaptive integer substep counts are executed
          via `eqxi.while_loop(..., kind="bounded")` (exact discrete adjoint away
          from CFL integer jump thresholds).
        - Pass a fixed Python `int` `n_substeps` to use `jax.lax.scan` for
          smooth, jump-free gradients across CFL substep thresholds.

    Args:
        q: Coupled species concentrations (`rhoj * conc`), shape
            `(nz, ny, nx, n_spc)` `[kg m^-2 ppmV]`.
        rhoj: Air-density Jacobian (`DENSA_J`), shape `(nz, ny, nx)` `[kg m^-2]`.
        u: Contravariant x-velocity (`UWINDC`) on x-faces, shape
            `(nz, ny, nx + 1)` `[m s^-1]`.
        v: Contravariant y-velocity (`VWINDC`) on y-faces, shape
            `(nz, ny + 1, nx)` `[m s^-1]`.
        dx1: Horizontal grid spacing in x (`> 0`), shape `()` (conformal) or `(ny,)` (`LATGRD3`) `[m]`.
        dx2: Conformal grid spacing in y (`> 0`), shape `()` `[m]`.
        dt_sec: Synchronization time step (`>= 0`), shape `()` `[s]`.
        bcon: Optional `HadvBcon` lateral boundary conditions (held fixed over
            substeps of this sync step). When `None`, inflow faces use frozen
            initial interior edge values `(q0, rhoj0)` across all substeps
            (initial-edge Dirichlet BC).
        xy_first: Optional boolean flag(s) controlling X-first vs Y-first sweep
            order on the first substep, scalar `bool` or shape `(nz,)` `[bool]`.
            Defaults to all `True` (matching `XYFIRST(:) = .TRUE.` on the first
            call in `hadvppm.F`). Thread `xy_first_out` across consecutive sync
            steps to preserve CMAQ alternation when `n_substeps` is odd.
        cfl_max: Horizontal CFL limit when `n_substeps is None` (default `0.75`).
        hdiv_lim: Horizontal divergence stability limit when `n_substeps is None`
            (default `0.90`).
        max_substeps: Static upper bound for `eqxi.while_loop` when substeps
            are adaptive or per-layer arrays (default `256`); exceeding this
            raises a runtime error via `eqxi.error_if`.
        n_substeps: Optional substep override: a static Python `int` (uses
            `jax.lax.scan` uniformly across layers) or a 1D integer array of
            shape `(nz,)` specifying per-layer substep counts (matching CMAQ
            `SYNCSTEP / ASTEP(LVL)`).

    Returns:
        Tuple `(q_out, rhoj_out, xy_first_out)`:
            - `q_out`: Updated coupled concentrations, shape `(nz, ny, nx, n_spc)`
              `[kg m^-2 ppmV]`.
            - `rhoj_out`: Horizontally advected air-density Jacobian, shape
              `(nz, ny, nx)` `[kg m^-2]`.
            - `xy_first_out`: Updated alternating split flags for the next sync
              step, shape `(nz,)` `[bool]`.
    """
    if max_substeps < 1:
        raise ValueError(f"max_substeps must be >= 1, got {max_substeps}")

    q_in = jnp.asarray(q)
    dtype = q_in.dtype if jnp.issubdtype(q_in.dtype, jnp.floating) else jnp.float64
    q0 = q_in.astype(dtype)
    rhoj0 = jnp.asarray(rhoj, dtype=dtype)
    u_arr = jnp.asarray(u, dtype=dtype)
    v_arr = jnp.asarray(v, dtype=dtype)
    dx1_arr = jnp.asarray(dx1, dtype=dtype)
    dx2_arr = jnp.asarray(dx2, dtype=dtype)
    dt_arr = jnp.asarray(dt_sec, dtype=dtype)

    if q0.ndim != 4:
        raise ValueError(f"q must have shape (nz, ny, nx, n_spc), got {q0.shape}")
    nz, ny, nx, _ = q0.shape
    if rhoj0.shape != (nz, ny, nx):
        raise ValueError(f"rhoj must have shape {(nz, ny, nx)}, got {rhoj0.shape}")
    if u_arr.shape != (nz, ny, nx + 1):
        raise ValueError(f"u must have shape {(nz, ny, nx + 1)}, got {u_arr.shape}")
    if v_arr.shape != (nz, ny + 1, nx):
        raise ValueError(f"v must have shape {(nz, ny + 1, nx)}, got {v_arr.shape}")
    _validate_dx1(dx1_arr, ny)

    invalid_scalars = (
        (~jnp.isfinite(dt_arr))
        | (dt_arr < 0.0)
        | jnp.any((~jnp.isfinite(dx1_arr)) | (dx1_arr <= 0.0))
        | (~jnp.isfinite(dx2_arr))
        | (dx2_arr <= 0.0)
    )
    dt_arr = eqxi.error_if(
        dt_arr,
        invalid_scalars,
        "hadv_step: requires finite dt_sec >= 0, dx1 > 0, and dx2 > 0.",
    )

    if xy_first is None:
        xy_init = jnp.ones((nz,), dtype=jnp.bool_)
    else:
        xy_arr = jnp.asarray(xy_first, dtype=jnp.bool_)
        xy_init = jnp.broadcast_to(xy_arr, (nz,))

    state0 = jnp.concatenate([q0, rhoj0[..., None]], axis=-1)
    bw, be, bs, bn = _pack_coupled_bcon(q0, rhoj0, bcon)

    def _one_substep_layer(
        state_l: jax.Array,
        xy_flag: jax.Array,
        u_l: jax.Array,
        v_l: jax.Array,
        bw_l: jax.Array,
        be_l: jax.Array,
        bs_l: jax.Array,
        bn_l: jax.Array,
        dt_sub: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        def _do_xy(st: jax.Array) -> jax.Array:
            st_x = _x_ppm_layer(st, u_l, bw_l, be_l, dx1_arr, dt_sub)
            return _y_ppm_layer(st_x, v_l, bs_l, bn_l, dx2_arr, dt_sub)

        def _do_yx(st: jax.Array) -> jax.Array:
            st_y = _y_ppm_layer(st, v_l, bs_l, bn_l, dx2_arr, dt_sub)
            return _x_ppm_layer(st_y, u_l, bw_l, be_l, dx1_arr, dt_sub)

        next_state = jax.lax.cond(xy_flag, _do_xy, _do_yx, state_l)
        return next_state, jnp.logical_not(xy_flag)

    if isinstance(n_substeps, int):
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")
        dt_sub = dt_arr / float(n_substeps)

        @partial(jax.checkpoint, prevent_cse=False)
        def _scan_layer_step(
            _carry: None,
            layer_in: tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ],
        ) -> tuple[None, tuple[jax.Array, jax.Array]]:
            state_l, xy_l, u_l, v_l, bw_l, be_l, bs_l, bn_l = layer_in

            @partial(jax.checkpoint, prevent_cse=False)
            def _body(carry, _):
                st, flag = carry
                return _one_substep_layer(
                    st, flag, u_l, v_l, bw_l, be_l, bs_l, bn_l, dt_sub
                ), None

            (st_f, flag_f), _ = jax.lax.scan(
                _body, (state_l, xy_l), None, length=n_substeps
            )
            return None, (st_f, flag_f)

        _, (state_out, xy_out) = jax.lax.scan(
            _scan_layer_step,
            None,
            (state0, xy_init, u_arr, v_arr, bw, be, bs, bn),
        )
    else:
        if n_substeps is None:
            n_sub_arr = compute_hadv_substeps(
                u_arr,
                v_arr,
                dx1_arr,
                dx2_arr,
                dt_arr,
                cfl_max=cfl_max,
                hdiv_lim=hdiv_lim,
                max_substeps=max_substeps,
            )
        else:
            n_sub_arr = jnp.broadcast_to(
                jnp.asarray(n_substeps, dtype=jnp.int32), (nz,)
            )
            bad_nsub = jnp.any(
                (n_sub_arr < jnp.int32(1)) | (n_sub_arr > jnp.int32(max_substeps))
            )
            n_sub_arr = eqxi.error_if(
                n_sub_arr,
                bad_nsub,
                "hadv_step: per-layer `n_substeps` must satisfy 1 <= n_substeps <= max_substeps.",
            )

        @partial(jax.checkpoint, prevent_cse=False)
        def _while_layer_step(
            _carry: None,
            layer_in: tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ],
        ) -> tuple[None, tuple[jax.Array, jax.Array]]:
            state_l, xy_l, u_l, v_l, bw_l, be_l, bs_l, bn_l, n_l = layer_in
            n_safe = jnp.maximum(n_l, jnp.int32(1))
            dt_sub = dt_arr / n_safe.astype(dtype)

            def _cond(carry):
                step, _, _ = carry
                return step < n_safe

            @partial(jax.checkpoint, prevent_cse=False)
            def _body(carry):
                step, st, flag = carry
                st_next, flag_next = _one_substep_layer(
                    st, flag, u_l, v_l, bw_l, be_l, bs_l, bn_l, dt_sub
                )
                return (step + jnp.int32(1), st_next, flag_next)

            _, st_f, flag_f = eqxi.while_loop(
                _cond,
                _body,
                (jnp.int32(0), state_l, xy_l),
                max_steps=max_substeps,
                kind="bounded",
                base=4,
            )
            return None, (st_f, flag_f)

        _, (state_out, xy_out) = jax.lax.scan(
            _while_layer_step,
            None,
            (state0, xy_init, u_arr, v_arr, bw, be, bs, bn, n_sub_arr),
        )

    q_out = state_out[..., :-1]
    rhoj_out = state_out[..., -1]
    return q_out, rhoj_out, xy_out


def hadv_step(
    conc: jax.Array,
    rhoj: jax.Array,
    u: jax.Array,
    v: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    bcon: HadvBcon | None = None,
    xy_first: jax.Array | bool | None = None,
    cfl_max: float = _DEFAULT_CFL_MAX,
    hdiv_lim: float = _DEFAULT_HDIV_LIM,
    max_substeps: int = 256,
    n_substeps: int | jax.Array | None = None,
    return_xy_first: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
    """Advance uncoupled 3D mixing ratios through one CMAQ PPM horizontal advection step.

    Couples `conc` with `rhoj` (`q = rhoj * conc`), delegates to
    `hadv_coupled_step` (advecting `q` and `rhoj` identically), and uncouples
    `conc_out = q_out / rhoj_out`. Returns `rhoj_out` alongside `conc_out`
    because CMAQ `ZADV` (`wrf_cons`) diagnoses vertical mass fluxes directly
    from the horizontally advected `rhoj_out`.

    Note on multi-sync-step X-Y alternation:
        When calling `hadv_step` repeatedly in a multi-sync-step loop with odd
        substep counts, set `return_xy_first=True` and pass the returned
        `xy_first_out` back as `xy_first` on the next sync step so X-first /
        Y-first ordering alternates continuously as in CMAQ `hadvppm.F`.

    Args:
        conc: Input gas-phase mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`.
        rhoj: Air-density Jacobian (`DENSA_J`), shape `(nz, ny, nx)` `[kg m^-2]`.
        u: Contravariant x-velocity (`UWINDC`) on x-faces, shape
            `(nz, ny, nx + 1)` `[m s^-1]`.
        v: Contravariant y-velocity (`VWINDC`) on y-faces, shape
            `(nz, ny + 1, nx)` `[m s^-1]`.
        dx1: Horizontal grid spacing in x (`> 0`), shape `()` (conformal) or `(ny,)` (`LATGRD3`) `[m]`.
        dx2: Conformal grid spacing in y (`> 0`), shape `()` `[m]`.
        dt_sec: Synchronization time step (`>= 0`), shape `()` `[s]`.
        bcon: Optional `HadvBcon` lateral boundary conditions (static over
            substeps). When `None`, inflow faces use frozen initial interior
            edge values `(conc, rhoj)` across all substeps (initial-edge
            Dirichlet BC).
        xy_first: Optional per-layer or scalar boolean X-first split flag(s),
            default `True`.
        cfl_max: Horizontal CFL limit when `n_substeps is None` (default `0.75`).
        hdiv_lim: Horizontal divergence stability limit when `n_substeps is None`
            (default `0.90`).
        max_substeps: Static upper bound for bounded `while_loop` subcycling
            (raises via `eqxi.error_if` if exceeded).
        n_substeps: Optional static `int` or `(nz,)` integer substep override.
        return_xy_first: If `True`, return `(conc_out, rhoj_out, xy_first_out)`.

    Returns:
        `(conc_out, rhoj_out)` by default, or `(conc_out, rhoj_out, xy_first_out)`
        when `return_xy_first=True`:
            - `conc_out`: Updated gas-phase mixing ratios, shape
              `(nz, ny, nx, n_spc)` `[ppmV]`.
            - `rhoj_out`: Horizontally advected `DENSA_J`, shape `(nz, ny, nx)`
              `[kg m^-2]`.
            - `xy_first_out`: Updated split flags, shape `(nz,)` `[bool]`.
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

    q_out, rhoj_out, xy_out = hadv_coupled_step(
        rhoj0[..., None] * conc0,
        rhoj0,
        u,
        v,
        dx1,
        dx2,
        dt_sec,
        bcon=bcon,
        xy_first=xy_first,
        cfl_max=cfl_max,
        hdiv_lim=hdiv_lim,
        max_substeps=max_substeps,
        n_substeps=n_substeps,
    )
    conc_out = q_out / rhoj_out[..., None]
    if return_xy_first:
        return conc_out, rhoj_out, xy_out
    return conc_out, rhoj_out
