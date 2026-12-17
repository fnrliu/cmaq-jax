"""CMAQ v6.0 multiscale 3D horizontal diffusion (`HDIFF`) in JAX.

Faithful `float64`, `jax.jit`-able, `jax.vmap`-able, and `jax.grad`-differentiable
port of CMAQ's multiscale horizontal diffusion module:
- `external/CMAQ/CCTM/src/hdiff/multiscale/deform.F`
- `external/CMAQ/CCTM/src/hdiff/multiscale/hcdiff3d.F`
- `external/CMAQ/CCTM/src/hdiff/multiscale/hdiff.F`
- `external/CMAQ/CCTM/src/hdiff/multiscale/rho_j.F`

3D Transport Conventions:
- Prognostic mixing ratios `conc` have shape `(nz, ny, nx, n_spc)` `[ppmV]`.
- Air-density Jacobian `rhoj` (CMAQ `DENSA_J`) has shape `(nz, ny, nx)` `[kg m^-2]`.
- Arakawa-C staggered horizontal face fields have shapes:
  - $x$-faces (`uhat_jd`, `k11bar`, `rk11`): `(nz, ny, nx + 1)`
  - $y$-faces (`vhat_jd`, `k22bar`, `rk22`): `(nz, ny + 1, nx)`
- Horizontal dot-grid fields (`msfd2`, `eddyh3d`) have shape `(ny + 1, nx + 1)`
  or `(nz, ny + 1, nx + 1)`.
- Horizontal grid spacing: supports both conformal grids (`dx1`, `dx2` scalar
  `()` `[m]`, `GDTYP=2/5/6`) and Lat-Lon grids (`GDTYP=1`, `LATGRD3`, where
  `dx2 = DG2M * YCELL` is scalar `()` `[m]` and zonal spacing
  `dx1(y) = DG2M * XCELL * cos(lat(y))` has shape `(ny,)` `[m]`).
- Conservation & metric notes for 1D `dx1(y)`:
  - `bc="zero_flux"` conserves unweighted `sum_{z,y,x} q` (matching CMAQ's
    non-spherical y-flux divergence with scalar `dx2`) rather than spherical
    area-weighted `sum A(y) q`, and preserves well-mixed uniformity `conc = const`.
  - In `compute_hdiff_coeffs`, cell-center `dx1: (ny,)` is padded at the north
    dot-row (`dx1_dot = concat([dx1, dx1[-1:]])`, 0th-order boundary approximation
    matching `deform_dot`'s north-edge zero padding), and `dt_cfl` enforces the
    anisotropic 2D FTCS stability bound across all latitude rows.
"""

from __future__ import annotations

from functools import partial
from typing import Literal

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from cmaq_jax.profiling import op_scope

# Exact CMAQ v6.0 hcdiff3d.F multiscale diffusivity & CFL parameters
_KH: float = 2000.0  # Base eddy diffusivity at DXB = 4 km [m^2 s^-1]
_KHMIN: float = 200.0  # Minimum deformation eddy diffusivity [m^2 s^-1]
_DXB: float = 4000.0  # Reference grid spacing [m]
_ALP: float = 0.28  # Smagorinsky deformation constant [dimensionless]
_CFC: float = 0.300  # Explicit diffusion CFL stability factor [dimensionless]
_INT32_MAX: int = 2**31 - 1
_INT32_MAX_F64: float = float(_INT32_MAX)

BoundaryCondition = Literal["cmaq_dirichlet", "zero_flux"]
_ANISO_FTCS_MAX: float = 0.45  # Strict 2D FTCS stability cap for anisotropic dx1(y) < dx2


def _validate_dx1(dx1_arr: jax.Array, ny: int) -> None:
    """Validate that `dx1_arr` is scalar `()` (conformal) or 1D `(ny,)` (`LATGRD3`)."""
    if dx1_arr.ndim == 0:
        return
    if dx1_arr.ndim == 1 and dx1_arr.shape[0] == ny:
        return
    raise ValueError(
        f"dx1 must be scalar () or 1D ({ny},) for LATGRD3, got shape {dx1_arr.shape}"
    )


def _compute_dt_cfl_from_kbar(
    k11bar: jax.Array,
    k22bar: jax.Array,
    dx1_arr: jax.Array,
    dx2_arr: jax.Array,
    nx: int,
    ny: int,
    *,
    guard_zero: bool,
) -> jax.Array:
    """Compute scalar explicit HDIFF CFL limit for scalar `dx1` (CMAQ) or 1D `dx1(y)`."""
    if dx1_arr.ndim == 0:
        effkb = jnp.maximum(jnp.max(k11bar[:, :, :nx]), jnp.max(k22bar[:, :ny, :]))
        if not guard_zero:
            return _CFC * dx1_arr * dx2_arr / effkb
        bad_dx = (
            (~jnp.isfinite(dx1_arr))
            | (dx1_arr <= 0.0)
            | (~jnp.isfinite(dx2_arr))
            | (dx2_arr <= 0.0)
        )
        return jnp.where(
            bad_dx,
            -1.0,
            jnp.where(
                effkb > 0.0,
                _CFC * dx1_arr * dx2_arr / jnp.where(effkb > 0.0, effkb, 1.0),
                jnp.where(effkb == 0.0, jnp.inf, -1.0),
            ),
        )

    # Row-varying LATGRD3: enforce both directional CFC and 2D FTCS stability (<= 0.45)
    bad_dx = (
        jnp.any((~jnp.isfinite(dx1_arr)) | (dx1_arr <= 0.0))
        | (~jnp.isfinite(dx2_arr))
        | (dx2_arr <= 0.0)
    )
    safe_dx1 = jnp.where(bad_dx, 1.0, dx1_arr)
    safe_dx2 = jnp.where(bad_dx, 1.0, dx2_arr)
    rate_x = jnp.max(k11bar[:, :, :nx], axis=(0, 2)) / (safe_dx1 * safe_dx1)
    rate_y = jnp.max(k22bar[:, :ny, :], axis=(0, 2)) / (safe_dx2 * safe_dx2)
    max_dir = jnp.max(jnp.maximum(rate_x, rate_y))
    max_sum = jnp.max(rate_x + rate_y)
    if not guard_zero:
        return jnp.where(
            bad_dx,
            -1.0,
            jnp.minimum(_CFC / max_dir, _ANISO_FTCS_MAX / max_sum),
        )
    pos = (max_dir > 0.0) & (max_sum > 0.0)
    dt_pos = jnp.minimum(
        _CFC / jnp.where(pos, max_dir, 1.0),
        _ANISO_FTCS_MAX / jnp.where(pos, max_sum, 1.0),
    )
    return jnp.where(
        bad_dx,
        -1.0,
        jnp.where(
            pos,
            dt_pos,
            jnp.where((max_dir == 0.0) & (max_sum == 0.0), jnp.inf, -1.0),
        ),
    )


def _pad_rhoj_halo(
    rhoj: jax.Array,
    rhoj_halo: jax.Array | None = None,
) -> jax.Array:
    """Build 1-cell horizontally padded `rhoj` of shape `(nz, ny + 2, nx + 2)`.

    When `rhoj_halo` is `None`, the 1-cell lateral halo is edge-replicated from
    interior `rhoj`. When `rhoj_halo` is supplied, its perimeter halo is used
    while interior cells `[:, 1:-1, 1:-1]` are taken from `rhoj` so gradients
    w.r.t. interior `rhoj` are always preserved.

    Args:
        rhoj: Interior air-density Jacobian, shape `(nz, ny, nx)` `[kg m^-2]`.
        rhoj_halo: Optional padded air-density Jacobian including 1-cell
            perimeter halo, shape `(nz, ny + 2, nx + 2)` `[kg m^-2]`.

    Returns:
        Padded air-density Jacobian `rhoj_pad`, shape `(nz, ny + 2, nx + 2)`
        `[kg m^-2]`.
    """
    rj_in = jnp.asarray(rhoj)
    dtype = rj_in.dtype if jnp.issubdtype(rj_in.dtype, jnp.floating) else jnp.float64
    rhoj_arr = rj_in.astype(dtype)
    if rhoj_arr.ndim != 3:
        raise ValueError(f"rhoj must have shape (nz, ny, nx), got {rhoj_arr.shape}")
    nz, ny, nx = rhoj_arr.shape

    if rhoj_halo is None:
        return jnp.pad(rhoj_arr, ((0, 0), (1, 1), (1, 1)), mode="edge")

    halo_arr = jnp.asarray(rhoj_halo, dtype=dtype)
    expected = (nz, ny + 2, nx + 2)
    if halo_arr.shape != expected:
        raise ValueError(f"rhoj_halo must have shape {expected}, got {halo_arr.shape}")
    return halo_arr.at[:, 1:-1, 1:-1].set(rhoj_arr)


def compute_wind_deformation(
    uhat_jd: jax.Array,
    vhat_jd: jax.Array,
    rhoj: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    *,
    rhoj_halo: jax.Array | None = None,
) -> jax.Array:
    """Compute 3D horizontal wind deformation (`DEFORM` in CMAQ `deform.F`).

    Retrieves contravariant velocities on Arakawa-C faces by dividing coupled
    mass fluxes (`UHAT_JD`, `VHAT_JD`) by face-averaged `rhoj`, evaluates
    stretching (`du/dx - dv/dy`) and shearing (`dv/dx + du/dy`) terms at cell
    centers (with zero `du/dy` on south/north rows and zero `dv/dx` on
    west/east columns per CMAQ `deform.F`), and returns `sqrt(df1^2 + df2^2)`
    using a smooth zero-safe norm so reverse-mode AD never emits `NaN`.

    Args:
        uhat_jd: Coupled contravariant x-velocity (`u * rho * J`) on x-faces,
            shape `(nz, ny, nx + 1)` `[kg m^-1 s^-1]`.
        vhat_jd: Coupled contravariant y-velocity (`v * rho * J`) on y-faces,
            shape `(nz, ny + 1, nx)` `[kg m^-1 s^-1]`.
        rhoj: Interior air-density Jacobian (`DENSA_J`), shape `(nz, ny, nx)`
            `[kg m^-2]`.
        dx1: Horizontal grid spacing in x, shape `()` (conformal) or `(ny,)` (`LATGRD3`) `[m]`.
        dx2: Conformal grid spacing in y, shape `()` `[m]`.
        rhoj_halo: Optional 1-cell padded `DENSA_J`, shape
            `(nz, ny + 2, nx + 2)` `[kg m^-2]`. Defaults to edge replication
            of `rhoj`.

    Returns:
        Cell-center horizontal wind deformation `deform`, shape `(nz, ny, nx)`
        `[s^-1]`.
    """
    u_in = jnp.asarray(uhat_jd)
    dtype = u_in.dtype if jnp.issubdtype(u_in.dtype, jnp.floating) else jnp.float64
    uhat = u_in.astype(dtype)
    vhat = jnp.asarray(vhat_jd, dtype=dtype)
    rhoj_arr = jnp.asarray(rhoj, dtype=dtype)
    dx1_arr = jnp.asarray(dx1, dtype=dtype)
    dx2_arr = jnp.asarray(dx2, dtype=dtype)

    nz, ny, nx = rhoj_arr.shape
    if uhat.shape != (nz, ny, nx + 1):
        raise ValueError(
            f"uhat_jd must have shape {(nz, ny, nx + 1)}, got {uhat.shape}"
        )
    if vhat.shape != (nz, ny + 1, nx):
        raise ValueError(
            f"vhat_jd must have shape {(nz, ny + 1, nx)}, got {vhat.shape}"
        )
    _validate_dx1(dx1_arr, ny)

    rhoj_pad = _pad_rhoj_halo(rhoj_arr, rhoj_halo)

    # Face-averaged RHOJ and contravariant velocities [m s^-1] (deform.F lines 311-332)
    dj_u = 0.5 * (rhoj_pad[:, 1:-1, 1:] + rhoj_pad[:, 1:-1, :-1])
    dj_v = 0.5 * (rhoj_pad[:, 1:, 1:-1] + rhoj_pad[:, :-1, 1:-1])
    u = uhat / dj_u
    v = vhat / dj_v

    rdx1 = 1.0 / dx1_arr if dx1_arr.ndim == 0 else (1.0 / dx1_arr)[None, :, None]
    rdx2 = 1.0 / dx2_arr
    rdx1o4 = 0.25 * rdx1
    rdx2o4 = 0.25 * rdx2

    # Stretching derivatives over full interior domain (deform.F lines 381-388)
    dudx = (u[:, :, 1:] - u[:, :, :-1]) * rdx1
    dvdy = (v[:, 1:, :] - v[:, :-1, :]) * rdx2

    # Shearing derivatives: zero on boundary rows (dudy) and columns (dvdx)
    # (deform.F lines 397-421)
    if ny > 2:
        u_bar = u[:, :, :-1] + u[:, :, 1:]
        dudy_int = (u_bar[:, 2:, :] - u_bar[:, :-2, :]) * rdx2o4
        dudy = jnp.pad(dudy_int, ((0, 0), (1, 1), (0, 0)), mode="constant")
    else:
        dudy = jnp.zeros((nz, ny, nx), dtype=dtype)

    if nx > 2:
        v_bar = v[:, 1:, :] + v[:, :-1, :]
        dvdx_int = (v_bar[:, :, 2:] - v_bar[:, :, :-2]) * rdx1o4
        dvdx = jnp.pad(dvdx_int, ((0, 0), (0, 0), (1, 1)), mode="constant")
    else:
        dvdx = jnp.zeros((nz, ny, nx), dtype=dtype)

    df1 = dudx - dvdy
    df2 = dvdx + dudy
    sq = df1 * df1 + df2 * df2
    # Double-where guards reverse-mode AD against 0 * inf = NaN (and subnormal underflow in float32)
    sq_floor = 1.0e-30 if dtype == jnp.float32 else 0.0
    return jnp.where(sq > sq_floor, jnp.sqrt(jnp.where(sq > sq_floor, sq, 1.0)), 0.0)


def compute_hdiff_coeffs(
    deform: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    *,
    msfd2: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute contravariant face eddy diffusivities and CFL limit (`HCDIFF3D`).

    Matches CMAQ `hcdiff3d.F`: blends resolution-scaled base diffusivity `KHA`
    with Smagorinsky deformation diffusivity `KHD = max(KHMIN, ALP^2 * dx1 * dx2 * deform)`,
    scales by squared dot-point map-scale factor `msfd2`, averages dot-grid
    diffusivities to x/y cell faces (`k11bar`, `k22bar`), and computes the
    explicit diffusion stability limit `dt_cfl = CFC * dx1 * dx2 / effkb`.

    Args:
        deform: Cell-center horizontal wind deformation, shape `(nz, ny, nx)`
            `[s^-1]`.
        dx1: Horizontal grid spacing in x, shape `()` (conformal) or `(ny,)` (`LATGRD3`) `[m]`.
        dx2: Conformal grid spacing in y, shape `()` `[m]`.
        msfd2: Squared dot-point map-scale factor (`MSFD2`), shape
            `(ny + 1, nx + 1)` `[dimensionless]`. Defaults to ones.

    Returns:
        Tuple `(k11bar, k22bar, dt_cfl)`:
            - `k11bar`: Contravariant x-face eddy diffusivity, shape
              `(nz, ny, nx + 1)` `[m^2 s^-1]`.
            - `k22bar`: Contravariant y-face eddy diffusivity, shape
              `(nz, ny + 1, nx)` `[m^2 s^-1]`.
            - `dt_cfl`: Explicit stability time step limit, shape `()` `[s]`.
    """
    def_in = jnp.asarray(deform)
    dtype = def_in.dtype if jnp.issubdtype(def_in.dtype, jnp.floating) else jnp.float64
    deform_arr = def_in.astype(dtype)
    if deform_arr.ndim != 3:
        raise ValueError(
            f"deform must have shape (nz, ny, nx), got {deform_arr.shape}"
        )
    _, ny, nx = deform_arr.shape
    dx1_arr = jnp.asarray(dx1, dtype=dtype)
    dx2_arr = jnp.asarray(dx2, dtype=dtype)
    _validate_dx1(dx1_arr, ny)

    if msfd2 is None:
        msfd2_arr = jnp.ones((ny + 1, nx + 1), dtype=dtype)
    else:
        msfd2_arr = jnp.asarray(msfd2, dtype=dtype)
        if msfd2_arr.shape != (ny + 1, nx + 1):
            raise ValueError(
                f"msfd2 must have shape {(ny + 1, nx + 1)}, got {msfd2_arr.shape}"
            )

    if dx1_arr.ndim == 0:
        dx1_dx2 = dx1_arr * dx2_arr
    else:
        # 0th-order north-edge padding of dx1(y) to dot rows (ny + 1,), matching deform_dot
        dx1_dot = jnp.concatenate([dx1_arr, dx1_arr[-1:]])
        dx1_dx2 = dx1_dot[None, :, None] * dx2_arr
    kha = (_DXB * _DXB) / dx1_dx2 * _KH
    acoef = (_ALP * _ALP) * dx1_dx2

    # DEFORM3D(NCOLS+1, :, :) = 0 and DEFORM3D(:, NROWS+1, :) = 0 (deform.F lines 338-344)
    deform_dot = jnp.pad(deform_arr, ((0, 0), (0, 1), (0, 1)), mode="constant")
    khd = jnp.maximum(_KHMIN, acoef * deform_dot)
    eddyh3d = msfd2_arr[None, :, :] * kha * khd / (kha + khd)

    # Face-averaged contravariant diffusivities (hcdiff3d.F lines 218-237)
    k11bar = 0.5 * (eddyh3d[:, 1:, :] + eddyh3d[:, :-1, :])
    k22bar = 0.5 * (eddyh3d[:, :, :-1] + eddyh3d[:, :, 1:])

    # EFFKB scans COL = 1..NCOLS, ROW = 1..NROWS (hcdiff3d.F lines 239-253)
    dt_cfl = _compute_dt_cfl_from_kbar(
        k11bar, k22bar, dx1_arr, dx2_arr, nx, ny, guard_zero=False
    )
    return k11bar, k22bar, dt_cfl


def compute_hdiff_substeps(
    dt_cfl: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    max_substeps: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute CMAQ explicit HDIFF substep count `NSTEPS` and substep size `DT`.

    Matches `hdiff.F` lines 334–335:
        `NSTEPS = INT(DTSEC / DT_CFL) + 1`
        `DT = DTSEC / FLOAT(NSTEPS)`

    Validates `dt_sec >= 0` (finite), `dt_cfl > 0` (non-NaN; `+inf` is allowed
    for identically zero diffusivity), and bounds `nsteps` in `float64` before
    casting to `int32` so extreme ratios (`dt_sec / dt_cfl >= 2**31 - 1`) or
    invalid `dt_cfl <= 0` raise a runtime error instead of silently wrapping to
    `1`. Uses `stop_gradient` on the discrete integer substep count `nsteps` so
    reverse-mode AD differentiates smoothly through `dt = dt_sec / nsteps` away
    from CFL step-count jump thresholds.

    Args:
        dt_cfl: Explicit diffusion stability time step limit, shape `()` `[s]`.
        dt_sec: Synchronization time step, shape `()` `[s]`.
        max_substeps: Optional upper bound (`>= 1`) on `nsteps`. If provided,
            raises a runtime error when `nsteps > max_substeps`.

    Returns:
        Tuple `(nsteps, dt)`:
            - `nsteps`: Integer substep count (`>= 1`), shape `()` `[int32]`.
            - `dt`: Substep duration `dt_sec / nsteps`, shape `()` `[s]`.
    """
    if max_substeps is not None and max_substeps < 1:
        raise ValueError(f"max_substeps must be >= 1, got {max_substeps}")

    dt_cfl_arr = jnp.asarray(dt_cfl, dtype=jnp.float64)
    dt_sec_arr = jnp.asarray(dt_sec, dtype=jnp.float64)

    invalid = (
        (dt_sec_arr < 0.0)
        | (~jnp.isfinite(dt_sec_arr))
        | (dt_cfl_arr <= 0.0)
        | jnp.isnan(dt_cfl_arr)
    )
    safe_dt_cfl = jnp.where(invalid, 1.0, dt_cfl_arr)
    ratio = jnp.where(invalid, 0.0, dt_sec_arr / safe_dt_cfl)
    nsteps_f64 = jnp.floor(jax.lax.stop_gradient(ratio)) + 1.0

    limit_f64 = (
        _INT32_MAX_F64
        if max_substeps is None
        else float(min(max_substeps, _INT32_MAX))
    )
    exceeds = (~jnp.isfinite(nsteps_f64)) | (nsteps_f64 > limit_f64)

    nsteps_f64 = eqxi.error_if(
        nsteps_f64,
        invalid,
        "compute_hdiff_substeps: requires finite dt_sec >= 0 and dt_cfl > 0.",
    )
    overflow_msg = (
        "compute_hdiff_substeps: required substeps `nsteps` overflows int32."
        if max_substeps is None
        else "hdiff_step: required HDIFF substeps `nsteps` exceeds `max_substeps`; "
        "increase `max_substeps` or supply a fixed `n_substeps`."
    )
    nsteps_f64 = eqxi.error_if(nsteps_f64, exceeds, overflow_msg)

    nsteps = jnp.clip(nsteps_f64, 1.0, limit_f64).astype(jnp.int32)
    dt = dt_sec_arr / nsteps.astype(jnp.float64)
    return nsteps, dt


@op_scope("hdiff")
def hdiff_coupled_step(
    q: jax.Array,
    rhoj: jax.Array,
    k11bar: jax.Array,
    k22bar: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    dt_cfl: float | jax.Array | None = None,
    rhoj_halo: jax.Array | None = None,
    bc: BoundaryCondition = "cmaq_dirichlet",
    max_substeps: int = 1024,
    n_substeps: int | None = None,
) -> jax.Array:
    """Advance coupled 3D tracer mass `q = rhoj * conc` through one CMAQ HDIFF step.

    Operates directly in CMAQ's coupled transport representation `CGRID = rhoj * conc`
    `[ppmV * kg m^-2]` (matching CMAQ `COUPLE -> HADV -> ZADV -> HDIFF -> DECOUPLE`
    without redundant uncouple/recouple round-trips), using `rhoj` (midpoint
    `RHOJ(t + dt/2)`) to evaluate mixing-ratio gradients on each substep.

    Boundary Conditions:
        - `bc="cmaq_dirichlet"` (default): Matches untouched CMAQ `hdiff.F`
          lines 352–400 and 484–492. Ghost-cell mixing ratios on the four
          lateral faces are initialized once from `q / rhoj` before the substep
          loop and held fixed across all substeps (zero-flux on substep 1;
          frozen Dirichlet thereafter). Note: for `nsteps > 1`, lateral flux is
          nonzero when boundary cells evolve; 3D science/adjoint drivers should
          generally prefer `bc="zero_flux"` for exact mass conservation.
        - `bc="zero_flux"`: Homogeneous Neumann zero-flux updated at every
          substep (`c_ghost = c_edge`), strictly conserving domain-integrated
          tracer mass `sum_{z,y,x} q` `[ppmV * kg m^-2]` for any substep count.

    Differentiability:
        - When `n_substeps=None` (default), CMAQ's adaptive integer `nsteps` is
          executed via `equinox.internal.while_loop(..., kind="bounded")`
          (exact discrete adjoint away from CFL jump thresholds; raises a
          runtime error if `nsteps > max_substeps` or `dt_cfl <= 0`).
        - Pass a fixed static `n_substeps` (`int >= 1`) to use `jax.lax.scan`
          for smooth, jump-free gradients across CFL substep thresholds.

    Args:
        q: Coupled tracer mass (`rhoj * conc`), shape `(nz, ny, nx, n_spc)`
            `[ppmV * kg m^-2]`.
        rhoj: Air-density Jacobian (`DENSA_J`, midpoint `RHOJ(t + dt/2)` in
            coupled 3D transport), shape `(nz, ny, nx)` `[kg m^-2]`.
        k11bar: Contravariant x-face eddy diffusivity, shape `(nz, ny, nx + 1)`
            `[m^2 s^-1]`.
        k22bar: Contravariant y-face eddy diffusivity, shape `(nz, ny + 1, nx)`
            `[m^2 s^-1]`.
        dx1: Horizontal grid spacing in x, shape `()` (conformal) or `(ny,)` (`LATGRD3`) `[m]`.
        dx2: Conformal grid spacing in y, shape `()` `[m]`.
        dt_sec: Synchronization time step, shape `()` `[s]`.
        dt_cfl: Optional explicit stability limit, shape `()` `[s]`. If `None`,
            computed from `k11bar`, `k22bar`, `dx1`, `dx2` per `hcdiff3d.F`.
        rhoj_halo: Optional 1-cell padded `DENSA_J`, shape
            `(nz, ny + 2, nx + 2)` `[kg m^-2]`. Defaults to edge replication
            of `rhoj`.
        bc: Lateral boundary condition (`"cmaq_dirichlet"` or `"zero_flux"`).
        max_substeps: Maximum bounded substep budget when `n_substeps is None`.
        n_substeps: Optional static substep count overriding adaptive `nsteps`.

    Returns:
        Updated coupled tracer mass `q_out`, shape `(nz, ny, nx, n_spc)`
        `[ppmV * kg m^-2]`.
    """
    if bc not in ("cmaq_dirichlet", "zero_flux"):
        raise ValueError(f"Unsupported bc={bc!r}; expected 'cmaq_dirichlet' or 'zero_flux'")
    if n_substeps is not None and n_substeps < 1:
        raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")
    if max_substeps < 1:
        raise ValueError(f"max_substeps must be >= 1, got {max_substeps}")

    q_in = jnp.asarray(q)
    dtype = q_in.dtype if jnp.issubdtype(q_in.dtype, jnp.floating) else jnp.float64
    q0 = q_in.astype(dtype)
    rhoj_arr = jnp.asarray(rhoj, dtype=dtype)
    k11 = jnp.asarray(k11bar, dtype=dtype)
    k22 = jnp.asarray(k22bar, dtype=dtype)
    dx1_arr = jnp.asarray(dx1, dtype=dtype)
    dx2_arr = jnp.asarray(dx2, dtype=dtype)
    dt_sec_arr = jnp.asarray(dt_sec, dtype=dtype)

    if q0.ndim != 4:
        raise ValueError(f"q must have shape (nz, ny, nx, n_spc), got {q0.shape}")
    nz, ny, nx, _ = q0.shape
    if rhoj_arr.shape != (nz, ny, nx):
        raise ValueError(
            f"rhoj must have shape {(nz, ny, nx)}, got {rhoj_arr.shape}"
        )
    if k11.shape != (nz, ny, nx + 1):
        raise ValueError(
            f"k11bar must have shape {(nz, ny, nx + 1)}, got {k11.shape}"
        )
    if k22.shape != (nz, ny + 1, nx):
        raise ValueError(
            f"k22bar must have shape {(nz, ny + 1, nx)}, got {k22.shape}"
        )
    _validate_dx1(dx1_arr, ny)

    invalid_grid = (
        (~jnp.isfinite(dt_sec_arr))
        | (dt_sec_arr < 0.0)
        | jnp.any((~jnp.isfinite(dx1_arr)) | (dx1_arr <= 0.0))
        | (~jnp.isfinite(dx2_arr))
        | (dx2_arr <= 0.0)
    )
    dt_sec_arr = eqxi.error_if(
        dt_sec_arr,
        invalid_grid,
        "hdiff_coupled_step: requires finite dt_sec >= 0, dx1 > 0, and dx2 > 0.",
    )
    safe_dx1 = jnp.where(invalid_grid, 1.0, dx1_arr)
    safe_dx2 = jnp.where(invalid_grid, 1.0, dx2_arr)

    rhoj_pad = _pad_rhoj_halo(rhoj_arr, rhoj_halo)

    # Face-averaged RHOJ * contravariant K [kg s^-1] (hdiff.F lines 317-347)
    rk11 = 0.5 * (rhoj_pad[:, 1:-1, 1:] + rhoj_pad[:, 1:-1, :-1]) * k11
    rk22 = 0.5 * (rhoj_pad[:, 1:, 1:-1] + rhoj_pad[:, :-1, 1:-1]) * k22

    if n_substeps is None:
        if dt_cfl is None:
            dt_cfl_eff = _compute_dt_cfl_from_kbar(
                k11, k22, safe_dx1, safe_dx2, nx, ny, guard_zero=True
            )
        else:
            dt_cfl_eff = jnp.asarray(dt_cfl, dtype=jnp.float64)
        nsteps, dt_f64 = compute_hdiff_substeps(
            dt_cfl_eff, dt_sec_arr, max_substeps=max_substeps
        )
        dt = dt_f64.astype(dtype)
    else:
        nsteps = jnp.asarray(n_substeps, dtype=jnp.int32)
        dt = dt_sec_arr / jnp.asarray(n_substeps, dtype=dtype)

    dtdx1s = (
        dt / (safe_dx1 * safe_dx1)
        if safe_dx1.ndim == 0
        else (dt / (safe_dx1 * safe_dx1))[:, None, None]
    )
    dtdx2s = dt / (safe_dx2 * safe_dx2)

    # Scan over independent vertical layers z with per-layer and per-substep
    # checkpointing so reverse-mode AD through coupled (q, rhoj) never retains
    # all (base, nz, ny, nx, n_spc) diffusion intermediates simultaneously.
    @partial(jax.checkpoint, prevent_cse=False)
    def _scan_layer(
        _carry: None,
        layer_in: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, jax.Array]:
        q_l, rhoj_l, rk11_l, rk22_l = layer_in
        rhoj_3d = rhoj_l[:, :, None]
        rk11_3d = rk11_l[:, :, None]
        rk22_3d = rk22_l[:, :, None]

        # Frozen initial perimeter halos for CMAQ Dirichlet BC (hdiff.F lines 352-400)
        halo_west = q_l[:, 0:1, :] / rhoj_3d[:, 0:1, :]
        halo_east = q_l[:, -1:, :] / rhoj_3d[:, -1:, :]
        halo_south = q_l[0:1, :, :] / rhoj_3d[0:1, :, :]
        halo_north = q_l[-1:, :, :] / rhoj_3d[-1:, :, :]

        def _one_substep(q_cur: jax.Array) -> jax.Array:
            c = q_cur / rhoj_3d
            if bc == "cmaq_dirichlet":
                c_x = jnp.concatenate([halo_west, c, halo_east], axis=1)
                c_y = jnp.concatenate([halo_south, c, halo_north], axis=0)
            else:
                c_x = jnp.concatenate([c[:, 0:1, :], c, c[:, -1:, :]], axis=1)
                c_y = jnp.concatenate([c[0:1, :, :], c, c[-1:, :, :]], axis=0)

            flux_x = rk11_3d * (c_x[:, 1:, :] - c_x[:, :-1, :])
            flux_y = rk22_3d * (c_y[1:, :, :] - c_y[:-1, :, :])
            return (
                rhoj_3d * c
                + dtdx1s * (flux_x[:, 1:, :] - flux_x[:, :-1, :])
                + dtdx2s * (flux_y[1:, :, :] - flux_y[:-1, :, :])
            )

        if n_substeps is None:
            def _cond(carry):
                step, _ = carry
                return step < nsteps

            @partial(jax.checkpoint, prevent_cse=False)
            def _body(carry):
                step, q_cur = carry
                return (step + jnp.int32(1), _one_substep(q_cur))

            _, q_layer_out = eqxi.while_loop(
                _cond,
                _body,
                (jnp.int32(0), q_l),
                max_steps=max_substeps,
                kind="bounded",
                base=4,
            )
        else:
            @partial(jax.checkpoint, prevent_cse=False)
            def _scan_body(q_cur, _):
                return _one_substep(q_cur), None

            q_layer_out, _ = jax.lax.scan(_scan_body, q_l, None, length=n_substeps)

        return None, q_layer_out

    _, q_final = jax.lax.scan(_scan_layer, None, (q0, rhoj_arr, rk11, rk22))
    return q_final


def hdiff_step(
    conc: jax.Array,
    rhoj: jax.Array,
    k11bar: jax.Array,
    k22bar: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    dt_cfl: float | jax.Array | None = None,
    rhoj_halo: jax.Array | None = None,
    bc: BoundaryCondition = "cmaq_dirichlet",
    max_substeps: int = 1024,
    n_substeps: int | None = None,
) -> jax.Array:
    """Advance uncoupled 3D mixing ratios through one CMAQ explicit horizontal diffusion step.

    Couples `conc` with `rhoj` (`q = rhoj * conc`), delegates to
    `hdiff_coupled_step`, and uncouples `conc_out = q_final / rhoj`. For
    coupled 3D transport (`COUPLE -> HADV -> ZADV -> HDIFF -> DECOUPLE`), call
    `hdiff_coupled_step` directly on `q = rhoj * conc`.

    Args:
        conc: Input gas-phase mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`.
        rhoj: Air-density Jacobian (`DENSA_J`), shape `(nz, ny, nx)` `[kg m^-2]`.
        k11bar: Contravariant x-face eddy diffusivity, shape `(nz, ny, nx + 1)`
            `[m^2 s^-1]`.
        k22bar: Contravariant y-face eddy diffusivity, shape `(nz, ny + 1, nx)`
            `[m^2 s^-1]`.
        dx1: Horizontal grid spacing in x, shape `()` (conformal) or `(ny,)` (`LATGRD3`) `[m]`.
        dx2: Conformal grid spacing in y, shape `()` `[m]`.
        dt_sec: Synchronization time step, shape `()` `[s]`.
        dt_cfl: Optional explicit stability limit, shape `()` `[s]`. If `None`,
            computed from `k11bar`, `k22bar`, `dx1`, `dx2` per `hcdiff3d.F`.
        rhoj_halo: Optional 1-cell padded `DENSA_J`, shape
            `(nz, ny + 2, nx + 2)` `[kg m^-2]`. Defaults to edge replication
            of `rhoj`.
        bc: Lateral boundary condition (`"cmaq_dirichlet"` or `"zero_flux"`).
        max_substeps: Maximum bounded substep budget when `n_substeps is None`.
        n_substeps: Optional static substep count overriding adaptive `nsteps`.

    Returns:
        Updated gas-phase mixing ratios `conc_out`, shape `(nz, ny, nx, n_spc)`
        `[ppmV]`.
    """
    c_in = jnp.asarray(conc)
    dtype = c_in.dtype if jnp.issubdtype(c_in.dtype, jnp.floating) else jnp.float64
    conc0 = c_in.astype(dtype)
    rhoj_arr = jnp.asarray(rhoj, dtype=dtype)
    if conc0.ndim != 4:
        raise ValueError(
            f"conc must have shape (nz, ny, nx, n_spc), got {conc0.shape}"
        )
    if rhoj_arr.shape != conc0.shape[:3]:
        raise ValueError(
            f"rhoj must have shape {conc0.shape[:3]}, got {rhoj_arr.shape}"
        )
    rhoj_4d = rhoj_arr[:, :, :, None]
    q_final = hdiff_coupled_step(
        rhoj_4d * conc0,
        rhoj_arr,
        k11bar,
        k22bar,
        dx1,
        dx2,
        dt_sec,
        dt_cfl=dt_cfl,
        rhoj_halo=rhoj_halo,
        bc=bc,
        max_substeps=max_substeps,
        n_substeps=n_substeps,
    )
    return q_final / rhoj_4d


def hdiff_multiscale_step(
    conc: jax.Array,
    rhoj: jax.Array,
    uhat_jd: jax.Array,
    vhat_jd: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    msfd2: jax.Array | None = None,
    rhoj_halo: jax.Array | None = None,
    rhoj_deform: jax.Array | None = None,
    rhoj_deform_halo: jax.Array | None = None,
    bc: BoundaryCondition = "cmaq_dirichlet",
    max_substeps: int = 1024,
    n_substeps: int | None = None,
) -> jax.Array:
    """End-to-end CMAQ v6.0 multiscale horizontal diffusion step (`DEFORM` -> `HCDIFF3D` -> `HDIFF`).

    Computes horizontal wind deformation from staggered mass-flux winds
    (`uhat_jd`, `vhat_jd`), derives Smagorinsky-blended contravariant face
    diffusivities (`k11bar`, `k22bar`) and CFL limit `dt_cfl`, and integrates
    the explicit subcycled horizontal diffusion equation.

    Note on time-level `rhoj` and boundary conditions:
        - In CMAQ, `DEFORM` uses start-of-step `DENSA_J(t)` while `HDIFF` uses
          midpoint `RHOJ(t + dt/2)`. Pass `rhoj_deform` (and optionally
          `rhoj_deform_halo`) when those differ; by default `rhoj` is used for
          both.
        - `bc="cmaq_dirichlet"` matches untouched CMAQ `hdiff.F` for Fortran
          parity; for closed-domain mass conservation across `nsteps > 1` or
          adjoint optimization over winds/grid spacing near CFL thresholds,
          prefer `bc="zero_flux"` and a fixed `n_substeps`.

    Args:
        conc: Input gas-phase mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`.
        rhoj: Interior air-density Jacobian (`RHOJ(t + dt/2)` for diffusion),
            shape `(nz, ny, nx)` `[kg m^-2]`.
        uhat_jd: Coupled contravariant x-velocity (`u * rho * J`) on x-faces,
            shape `(nz, ny, nx + 1)` `[kg m^-1 s^-1]`.
        vhat_jd: Coupled contravariant y-velocity (`v * rho * J`) on y-faces,
            shape `(nz, ny + 1, nx)` `[kg m^-1 s^-1]`.
        dx1: Horizontal grid spacing in x, shape `()` (conformal) or `(ny,)` (`LATGRD3`) `[m]`.
        dx2: Conformal grid spacing in y, shape `()` `[m]`.
        dt_sec: Synchronization time step, shape `()` `[s]`.
        msfd2: Optional squared dot-point map-scale factor (`MSFD2`), shape
            `(ny + 1, nx + 1)` `[dimensionless]`. Defaults to ones.
        rhoj_halo: Optional 1-cell padded `DENSA_J` for diffusion, shape
            `(nz, ny + 2, nx + 2)` `[kg m^-2]`. Defaults to edge replication
            of `rhoj`.
        rhoj_deform: Optional start-of-step `DENSA_J(t)` for `DEFORM`, shape
            `(nz, ny, nx)` `[kg m^-2]`. Defaults to `rhoj`.
        rhoj_deform_halo: Optional 1-cell padded `DENSA_J(t)` for `DEFORM`,
            shape `(nz, ny + 2, nx + 2)` `[kg m^-2]`. Defaults to `rhoj_halo`
            when `rhoj_deform is None`, else edge replication of `rhoj_deform`.
        bc: Lateral boundary condition (`"cmaq_dirichlet"` or `"zero_flux"`).
        max_substeps: Maximum bounded substep budget when `n_substeps is None`.
        n_substeps: Optional static substep count overriding adaptive `nsteps`.

    Returns:
        Updated gas-phase mixing ratios `conc_out`, shape `(nz, ny, nx, n_spc)`
        `[ppmV]`.
    """
    deform_rhoj = rhoj if rhoj_deform is None else rhoj_deform
    deform_halo = (
        rhoj_halo
        if (rhoj_deform is None and rhoj_deform_halo is None)
        else rhoj_deform_halo
    )
    deform = compute_wind_deformation(
        uhat_jd, vhat_jd, deform_rhoj, dx1, dx2, rhoj_halo=deform_halo
    )
    k11bar, k22bar, dt_cfl = compute_hdiff_coeffs(deform, dx1, dx2, msfd2=msfd2)
    return hdiff_step(
        conc,
        rhoj,
        k11bar,
        k22bar,
        dx1,
        dx2,
        dt_sec,
        dt_cfl=dt_cfl,
        rhoj_halo=rhoj_halo,
        bc=bc,
        max_substeps=max_substeps,
        n_substeps=n_substeps,
    )
