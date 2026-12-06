"""Shared 1D Colella-Woodward (1984) Piecewise Parabolic Method (PPM) kernel in JAX.

Implements the exact monotonic PPM reconstruction, parabolic overshoot limiters,
and cubic flux integrals used by CMAQ v6.0 horizontal and vertical advection:
- `external/CMAQ/CCTM/src/hadv/ppm/hppm.F` (uniform grid with 3-cell halo)
- `external/CMAQ/CCTM/src/vadv/local_cons/vppm.F` (non-uniform vertical grid)

Differentiability (`jax.grad`) guarantees:
- Slope limiting (Eq. 1.8) is written in the algebraically identical sign-split
  form using `jnp.minimum` / `jnp.maximum` without `jnp.abs` or `jnp.sign`,
  producing exact finite `0.0` gradients at flat profiles (`c0 = c1 = 0`).
- Parabolic overshoot limiting (Eq. 1.10) uses pure polynomial inequalities and
  `jnp.where` with no divisions or radicals.
- Outgoing flux integrals (Eq. 1.12) use `jnp.maximum(±vel * dt, 0.0)` with
  strictly positive `ds`, keeping one-sided derivatives finite at `vel = 0`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

_TWO3RDS: float = 2.0 / 3.0
_SIXTH: float = 1.0 / 6.0


def ppm_slope_limit(
    c0: jax.Array,
    c1: jax.Array,
    dc_avg: jax.Array,
) -> jax.Array:
    """Apply Colella-Woodward Eq. (1.8) monotonic slope limiter without `abs`/`sign`.

    Algebraically identical to CMAQ's:
        if c0 * c1 > 0:
            dc = sign(1, dc_avg) * min(|dc_avg|, 2*|c0|, 2*|c1|)
        else:
            dc = 0
    When `c0 > 0` and `c1 > 0` (with positive interpolation weights), `dc_avg > 0`
    and the formula reduces to `min(dc_avg, 2*c0, 2*c1)`. Symmetrically, when
    `c0 < 0` and `c1 < 0`, it reduces to `max(dc_avg, 2*c0, 2*c1)`.

    Args:
        c0: Backward cell difference `c[i] - c[i - 1]`, arbitrary shape `[units]`.
        c1: Forward cell difference `c[i + 1] - c[i]`, same shape as `c0` `[units]`.
        dc_avg: Unlimited centered slope estimate (Eq. 1.7), same shape `[units]`.

    Returns:
        Monotonicity-limited cell slope `dc`, same shape and units as `c0`.
    """
    pos = (c0 > 0.0) & (c1 > 0.0)
    neg = (c0 < 0.0) & (c1 < 0.0)
    dc_pos = jnp.minimum(dc_avg, 2.0 * jnp.minimum(c0, c1))
    dc_neg = jnp.maximum(dc_avg, 2.0 * jnp.maximum(c0, c1))
    return jnp.where(pos, dc_pos, jnp.where(neg, dc_neg, 0.0))


def ppm_limit_parabola(
    c: jax.Array,
    cl: jax.Array,
    cr: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Apply Colella-Woodward Eq. (1.10) parabolic monotonicity & overshoot limiter.

    Matches `hppm.F` lines 327-352 and `vppm.F` lines 518-538 identically.
    Local extrema (`(cr - c) * (c - cl) <= 0`) collapse to constant cells
    `cl = cr = c`; overshoot cases adjust the opposite face intercept so the
    parabola remains monotone across the cell.

    Args:
        c: Cell-average values, arbitrary shape `[units]`.
        cl: Trial left-face intercepts `CM[i]`, same shape as `c` `[units]`.
        cr: Trial right-face intercepts `CM[i + 1]`, same shape as `c` `[units]`.

    Returns:
        Tuple `(cl_lim, cr_lim, dc, c6)` each of the same shape and units as `c`:
            - `cl_lim`: Monotone left-face intercept.
            - `cr_lim`: Monotone right-face intercept.
            - `dc`: `cr_lim - cl_lim` (Eq. 1.5).
            - `c6`: `6 * (c - 0.5 * (cl_lim + cr_lim))`, quadratic coefficient.
    """
    monotone_ok = (cr - c) * (c - cl) > 0.0

    dc_tmp = cr - cl
    c6_tmp = 6.0 * (c - 0.5 * (cl + cr))
    dc2 = dc_tmp * dc_tmp
    dc_c6 = dc_tmp * c6_tmp

    cl_adj = jnp.where(dc_c6 > dc2, 3.0 * c - 2.0 * cr, cl)
    cr_adj = jnp.where((dc_c6 <= dc2) & (-dc2 > dc_c6), 3.0 * c - 2.0 * cl, cr)

    cl_lim = jnp.where(monotone_ok, cl_adj, c)
    cr_lim = jnp.where(monotone_ok, cr_adj, c)

    dc = cr_lim - cl_lim
    c6 = 6.0 * (c - 0.5 * (cl_lim + cr_lim))
    return cl_lim, cr_lim, dc, c6


def ppm_cell_outfluxes(
    cl: jax.Array,
    cr: jax.Array,
    dc: jax.Array,
    c6: jax.Array,
    vel_lo: jax.Array,
    vel_hi: jax.Array,
    ds: jax.Array,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute Colella-Woodward Eq. (1.12) parabolic slab outfluxes for each cell.

    Evaluates the mass/quantity leaving each cell across its lower face when
    `vel_lo < 0` (`fm`) and across its upper face when `vel_hi > 0` (`fp`):
        - `fm = y_m * (cl + 0.5 * x_m * (dc + c6 * (1 - 2/3 * x_m)))`
          with `y_m = max(-vel_lo * dt, 0)`, `x_m = y_m / ds`.
        - `fp = y_p * (cr - 0.5 * x_p * (dc - c6 * (1 - 2/3 * x_p)))`
          with `y_p = max(vel_hi * dt, 0)`, `x_p = y_p / ds`.

    Args:
        cl: Limited left-face intercepts, broadcastable shape `[units]`.
        cr: Limited right-face intercepts, same shape as `cl` `[units]`.
        dc: `cr - cl`, same shape as `cl` `[units]`.
        c6: Quadratic parabolic coefficient, same shape as `cl` `[units]`.
        vel_lo: Velocity at each cell's lower face, broadcastable to `cl`
            `[ds_unit s^-1]`.
        vel_hi: Velocity at each cell's upper face, broadcastable to `cl`
            `[ds_unit s^-1]`.
        ds: Strictly positive cell widths, broadcastable to `cl` `[ds_unit]`.
        dt: Time step, shape `()` `[s]`.

    Returns:
        Tuple `(fm, fp)` of outgoing integrated fluxes across lower and upper
        cell faces, shape matching `cl` `[units * ds_unit]`.
    """
    y_m = jnp.maximum(-vel_lo * dt, 0.0)
    x_m = y_m / ds
    fm = y_m * (cl + 0.5 * x_m * (dc + c6 * (1.0 - _TWO3RDS * x_m)))

    y_p = jnp.maximum(vel_hi * dt, 0.0)
    x_p = y_p / ds
    fp = y_p * (cr - 0.5 * x_p * (dc - c6 * (1.0 - _TWO3RDS * x_p)))
    return fm, fp


def hppm_1d(
    con_pad: jax.Array,
    vel: jax.Array,
    dt: float | jax.Array,
    ds: float | jax.Array,
    *,
    domain_lo: bool = True,
    domain_hi: bool = True,
) -> jax.Array:
    """Advance 1D uniform-grid coupled concentrations using CMAQ `HPPM` (`hppm.F`).

    Expects `SWP = 3` ghost cells on each end along axis `-2`, matching CMAQ
    `x_ppm.F` / `y_ppm.F` / `hppm.F`. On domain boundaries (`domain_lo=True`,
    `domain_hi=True`), inflow boundary fluxes use the donor ghost cell value
    (`FP(0) = vel[0]*dt*con_pad[2]`, `FM(n+1) = -vel[n]*dt*con_pad[n+3]`),
    matching `hppm.F` lines 422-439 with `BNDY_LO_PE = BNDY_HI_PE = .TRUE.`.

    Args:
        con_pad: Padded coupled concentrations (including 3 ghost cells on each
            side), shape `(..., n + 6, n_var)` `[kg m^-2 ppmV]` (with optional
            `rhoj` `[kg m^-2]` in the last channel).
        vel: Face-centered contravariant velocities along the 1D line, shape
            `(..., n + 1)` `[m s^-1]`.
        dt: Advection substep, shape `()` `[s]`.
        ds: Uniform grid spacing (`dx1` or `dx2`), shape `()` `[m]`.
        domain_lo: If `True`, apply domain-boundary lower inflow flux override.
        domain_hi: If `True`, apply domain-boundary upper inflow flux override.

    Returns:
        Updated interior coupled concentrations `con_out`, shape `(..., n, n_var)`
        `[kg m^-2 ppmV]` (same units as `con_pad`).
    """
    con_in = jnp.asarray(con_pad)
    dtype = con_in.dtype if jnp.issubdtype(con_in.dtype, jnp.floating) else jnp.float64
    con = con_in.astype(dtype)
    vel_arr = jnp.asarray(vel, dtype=dtype)
    dt_arr = jnp.asarray(dt, dtype=dtype)
    ds_arr = jnp.asarray(ds, dtype=dtype)

    if con.ndim < 2:
        raise ValueError(
            f"con_pad must have shape (..., n + 6, n_var), got {con.shape}"
        )
    n = con.shape[-2] - 6
    if n < 1:
        raise ValueError(f"con_pad axis -2 must be >= 7 (n >= 1), got {con.shape[-2]}")
    if vel_arr.shape != con.shape[:-2] + (n + 1,):
        raise ValueError(
            f"vel must have shape {con.shape[:-2] + (n + 1,)}, got {vel_arr.shape}"
        )

    # Eq. (1.7)-(1.8): monotone slopes for Fortran I = -1 .. NI + 2 (len n + 4)
    c0 = con[..., 1:-1, :] - con[..., :-2, :]
    c1 = con[..., 2:, :] - con[..., 1:-1, :]
    dc_avg = 0.5 * (c0 + c1)
    dc_slope = ppm_slope_limit(c0, c1, dc_avg)

    # Eq. (1.6): trial face intercepts CM(0 .. NI + 2) (len n + 3)
    cm = 0.5 * (con[..., 2:-1, :] + con[..., 1:-2, :]) - _SIXTH * (
        dc_slope[..., 1:, :] - dc_slope[..., :-1, :]
    )

    # Eq. (1.15) & (1.10): limited parabolas for Fortran I = 0 .. NI + 1 (len n + 2)
    c_mid = con[..., 2:-2, :]
    cl, cr, dc, c6 = ppm_limit_parabola(c_mid, cm[..., :-1, :], cm[..., 1:, :])

    # Eq. (1.12): interior cell outfluxes FM(1..NI) and FP(1..NI)
    vel_4d = vel_arr[..., :, None]
    fm_int, fp_int = ppm_cell_outfluxes(
        cl[..., 1:-1, :],
        cr[..., 1:-1, :],
        dc[..., 1:-1, :],
        c6[..., 1:-1, :],
        vel_4d[..., :-1, :],
        vel_4d[..., 1:, :],
        ds_arr,
        dt_arr,
    )

    # Boundary inflow fluxes FP(0) and FM(NI + 1)
    if domain_lo:
        fp_0 = jnp.maximum(vel_4d[..., :1, :] * dt_arr, 0.0) * con[..., 2:3, :]
    else:
        y_p0 = jnp.maximum(vel_4d[..., :1, :] * dt_arr, 0.0)
        x_p0 = y_p0 / ds_arr
        fp_0 = y_p0 * (
            cr[..., :1, :]
            - 0.5 * x_p0 * (dc[..., :1, :] - c6[..., :1, :] * (1.0 - _TWO3RDS * x_p0))
        )

    if domain_hi:
        fm_n1 = jnp.maximum(-vel_4d[..., -1:, :] * dt_arr, 0.0) * con[..., -3:-2, :]
    else:
        y_mn = jnp.maximum(-vel_4d[..., -1:, :] * dt_arr, 0.0)
        x_mn = y_mn / ds_arr
        fm_n1 = y_mn * (
            cl[..., -1:, :]
            + 0.5 * x_mn * (dc[..., -1:, :] + c6[..., -1:, :] * (1.0 - _TWO3RDS * x_mn))
        )

    fp = jnp.concatenate([fp_0, fp_int], axis=-2)  # FP(0 .. NI), len n + 1
    fm = jnp.concatenate([fm_int, fm_n1], axis=-2)  # FM(1 .. NI + 1), len n + 1

    # Eq. (1.13): conservative flux-divergence update for interior cells I = 1 .. NI
    return (
        con[..., 3:-3, :]
        + (fp[..., :-1, :] - fp[..., 1:, :] + fm[..., 1:, :] - fm[..., :-1, :]) / ds_arr
    )


def compute_nonuniform_ppm_weights(
    ds: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Precompute Colella-Woodward non-uniform grid lattice weights (`vppm.F` `PPM`).

    Matches `external/CMAQ/CCTM/src/vadv/local_cons/vppm.F` lines 452-468.

    Args:
        ds: Strictly positive non-uniform layer thicknesses, shape `(nz,)`
            `[dimensionless]` (or `[m]`), with `nz >= 2`.

    Returns:
        Tuple `(chi, psi, lam, mu, nu)`:
            - `chi`, `psi`: Slope weights for interior cells `1 .. nz - 2`,
              shape `(max(nz - 2, 0),)` `[dimensionless]`.
            - `lam`, `mu`, `nu`: Interface weights for interior faces
              `2 .. nz - 2`, shape `(max(nz - 3, 0),)` `[dimensionless]`.
    """
    ds_in = jnp.asarray(ds)
    dtype = ds_in.dtype if jnp.issubdtype(ds_in.dtype, jnp.floating) else jnp.float64
    ds_arr = ds_in.astype(dtype)
    if ds_arr.ndim != 1 or ds_arr.shape[0] < 2:
        raise ValueError(f"ds must be 1D with length >= 2, got shape {ds_arr.shape}")
    nz = ds_arr.shape[0]

    if nz >= 3:
        ds_m = ds_arr[:-2]
        ds_0 = ds_arr[1:-1]
        ds_p = ds_arr[2:]
        alpha = ds_0 + ds_p
        beta = ds_m + ds_0
        c_w = ds_0 / (beta + ds_p)
        chi = c_w * (ds_m + beta) / alpha
        psi = c_w * (alpha + ds_p) / beta
    else:
        chi = jnp.zeros((0,), dtype=dtype)
        psi = jnp.zeros((0,), dtype=dtype)

    if nz >= 4:
        ds_im1 = ds_arr[:-3]
        ds_i = ds_arr[1:-2]
        ds_ip1 = ds_arr[2:-1]
        ds_ip2 = ds_arr[3:]
        alpha_i = ds_i + ds_ip1
        a = ds_i / alpha_i
        b = 2.0 * ds_ip1 / alpha_i
        c_f = 1.0 / (ds_im1 + alpha_i + ds_ip2)
        mu = c_f * ds_i * (ds_im1 + ds_i) / (ds_i + alpha_i)
        nu = c_f * ds_ip1 * (ds_ip1 + ds_ip2) / (ds_ip1 + alpha_i)
        lam = a + mu * b - 2.0 * nu * a
    else:
        lam = jnp.zeros((0,), dtype=dtype)
        mu = jnp.zeros((0,), dtype=dtype)
        nu = jnp.zeros((0,), dtype=dtype)

    return chi, psi, lam, mu, nu


def ppm_reconstruct_nonuniform(
    cn: jax.Array,
    ds: jax.Array,
    weights: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Reconstruct monotone 1D PPM parabolas on a non-uniform grid (`vppm.F` `PPM`).

    Matches `external/CMAQ/CCTM/src/vadv/local_cons/vppm.F` lines 472-540,
    including zeroth-order boundary cells (`CM[0] = cn[0]`, `CM[nz] = cn[-1]`)
    and thickness-weighted linear adjacent interfaces (`CM[1]`, `CM[nz - 1]`).

    Args:
        cn: Cell-average values along axis 0, shape `(nz,)` or `(nz, n_var)`
            `[units]`.
        ds: Strictly positive layer thicknesses, shape `(nz,)` `[dimensionless]`
            (or `[m]`).
        weights: Optional precomputed `(chi, psi, lam, mu, nu)` from
            `compute_nonuniform_ppm_weights(ds)`.

    Returns:
        Tuple `(cl, cr, dc, c6)` each having the same shape and units as `cn`.
    """
    cn_in = jnp.asarray(cn)
    dtype = cn_in.dtype if jnp.issubdtype(cn_in.dtype, jnp.floating) else jnp.float64
    cn_arr = cn_in.astype(dtype)
    ds_arr = jnp.asarray(ds, dtype=dtype)
    nz = ds_arr.shape[0]
    if cn_arr.shape[0] != nz:
        raise ValueError(
            f"cn axis 0 ({cn_arr.shape[0]}) must match ds length ({nz})"
        )

    chi, psi, lam, mu, nu = (
        compute_nonuniform_ppm_weights(ds_arr) if weights is None else weights
    )

    # Reshape 1D vertical weights to broadcast over any trailing axes of cn
    extra_dims = (1,) * (cn_arr.ndim - 1)
    b_chi = chi.reshape((-1,) + extra_dims)
    b_psi = psi.reshape((-1,) + extra_dims)
    b_lam = lam.reshape((-1,) + extra_dims)
    b_mu = mu.reshape((-1,) + extra_dims)
    b_nu = nu.reshape((-1,) + extra_dims)

    # Boundary and adjacent-face trial intercepts (vppm.F lines 475-480)
    cm_0 = cn_arr[0:1]
    cm_1 = (ds_arr[0] * cn_arr[1:2] + ds_arr[1] * cn_arr[0:1]) / (ds_arr[0] + ds_arr[1])
    cm_nm1 = (ds_arr[-2] * cn_arr[-1:] + ds_arr[-1] * cn_arr[-2:-1]) / (
        ds_arr[-2] + ds_arr[-1]
    )
    cm_n = cn_arr[-1:]

    if nz == 2:
        cm = jnp.concatenate([cm_0, cm_1, cm_n], axis=0)
    elif nz == 3:
        cm = jnp.concatenate([cm_0, cm_1, cm_nm1, cm_n], axis=0)
    else:
        # Eq. (1.7)-(1.8): monotone slopes for cells 1 .. nz - 2
        c1 = cn_arr[2:] - cn_arr[1:-1]
        c0 = cn_arr[1:-1] - cn_arr[:-2]
        dc_avg = b_chi * c1 + b_psi * c0
        dc_slope = ppm_slope_limit(c0, c1, dc_avg)

        # Eq. (1.6): interior face intercepts CM(2 .. nz - 2)
        cm_int = (
            cn_arr[1:-2]
            + b_lam * (cn_arr[2:-1] - cn_arr[1:-2])
            - b_mu * dc_slope[1:]
            + b_nu * dc_slope[:-1]
        )
        cm = jnp.concatenate([cm_0, cm_1, cm_int, cm_nm1, cm_n], axis=0)

    return ppm_limit_parabola(cn_arr, cm[:-1], cm[1:])
