"""CMAQ v6.0 ACM2 vertical turbulent diffusion, dry deposition, and emissions in JAX.

Faithful `float64`, `jax.jit`-able, `jax.vmap`-able, and `jax.grad`-differentiable
port of CMAQ's Z-coordinate Asymmetric Convective Model v2 (ACM2):
- `external/CMAQ/CCTM/src/vdiff/acm2/vdiffacmx.F`
- `external/CMAQ/CCTM/src/vdiff/acm2/matrix1.F`
- `external/CMAQ/CCTM/src/vdiff/acm2/tri.F`

Vertical indexing follows CMAQ's bottom-up convention:
- Layer `0` is the surface layer.
- Layer `nz - 1` is the model top (zero-flux top boundary condition).

Scope & Physics Notes:
- Like CMAQ v6.0 Z-coordinate `vdiffacmx.F` (which runs on uncoupled gas mixing
  ratios `[ppmV]` prior to `RHOJ` coupling in `sciproc.F`), vertical eddy and
  ACM1 flux divergences omit `rho(z)` weighting. With zero emissions and zero
  dry deposition, the operator therefore conserves height-integrated mixing
  ratio `sum_k dzh[k] * conc[k, s]` `[ppmV * m]` (equivalent to column tracer
  mass under constant air density; aerosol modes would additionally require
  `CONV_CGRID`/`REV_CGRID` density conversions).
- Unidirectional gas-phase dry deposition is the default (`bidi_emis=None`,
  `PLDV = 0`). Optional bidirectional surface evasion (`bidi_emis`, matching
  CMAQ `STAGE_vdiffacmx.F` `PLDV`) is supported via singularity-free affine
  relaxation, and optional coupled surface heterogeneous `2 NO2 -> HONO + HNO3`
  (`CTM_SFC_HONO`, matching `m3dry.F` L713-785, `STAGE_MOD.F` L675-732,
  `vdiffacmx.F` L634-738/1058-1099, and `STAGE_vdiffacmx.F` L681-867/1126-1195)
  is supported via `sfc_hono_indices`, `sfc_hono_lai`, and `sfc_hono_purb`.
  Upstream turbulence/unit-conversion drivers (`eddyx.F`, `conv_cgrid.F`) live
  in dedicated modules.
- Time-unit boundary: `vdiff_step` operates strictly in **seconds** (`dt_sec` `[s]`,
  `kz` `[m^2 s^-1]`, `vd` `[m s^-1]`, `emis` `[ppmV s^-1]`), whereas `chem_step`
  operates in **minutes** (`dt` `[min]`, `rj`/`het` `[min^-1]`).
"""

from __future__ import annotations

from functools import partial

import equinox.internal as eqxi
import jax
import jax.numpy as jnp

from .state import ColumnMet, ColumnState

# Exact CMAQ v6.0 vdiffacmx.F / ASX_DATA_MOD.F / DEPV_DEFN.F / const_mod.f90 constants
_THETA: float = 0.5
_THBAR: float = 1.0 - _THETA
_KARMAN: float = 0.40
_FNL_EXP: float = 0.3333
_FNL_COEF: float = 0.72

_DAVO: float = 6.02214076e23  # NIST 2019 Avogadro constant [mol^-1]
_DKBOLTZ: float = 1.380649e-23  # NIST 2019 Boltzmann constant [J K^-1]
_RGAS_UNIV: float = _DAVO * _DKBOLTZ  # CMAQ const_mod.f90 DRGASUNIV [J mol^-1 K^-1]
_MWAIR: float = 28.9628  # Mean molecular weight of dry air [g mol^-1]
_MWWAT: float = 18.0153  # Molecular weight of water vapor [g mol^-1]
_PA_PER_ATM: float = 101325.0  # Standard atmosphere [Pa atm^-1]
_M2PHA: float = 1.0e4  # Square meters per hectare [m^2 ha^-1]
_CMLMR: float = 1.0e6  # ppmV to mol/mol conversion [ppmV]
_CNVTD: float = _M2PHA / _CMLMR / _MWAIR  # CMAQ DEPV_DEFN.F CNVTD factor
_SFC_HONO_RATE_COEF: float = 5.0e-5  # Vogel et al. (2003) 3.0e-3 / 60 [m s^-1]
_SFC_HONO_BLDG_SCALE: float = 0.002  # Svensson et al. (1987) 0.2 / 100 [m^-1 %^-1]
_SFC_HONO_CONMIN: float = 1.0e-30  # CMAQ CONMIN floor guarding PLDV_HONO / NO2 [ppmV]


def compute_sfc_hono_kno2(
    lai: jax.Array | float,
    purb: jax.Array | float,
    zf1: jax.Array | float,
) -> jax.Array:
    """Compute CMAQ v6.0 surface heterogeneous ``NO2 -> HONO`` pseudo-first-order rate ``kno2``.

    Matches untouched CMAQ ``m3dry.F`` (L729-750) and ``STAGE_MOD.F`` (L691-711):
        ``surf_leaf = 2.0 * lai / zf1``
        ``surf_bldg = purb * 0.002``
        ``kno2 = max(0.0, 5.0e-5 * (surf_leaf + surf_bldg))``

    Args:
        lai: Leaf area index (``METCRO2D: LAI``), shape ``(...)`` ``[m^2 m^-2]``.
        purb: Urban land-cover percentage (``GRIDCRO2D: PURB`` in ``0..100``),
            shape ``(...)`` ``[%]``.
        zf1: Layer-0 top height above ground (``ZF[0]``), shape ``(...)`` ``[m]``.

    Returns:
        Pseudo-first-order surface reaction rate ``kno2``, shape ``(...)`` ``[s^-1]``.
    """
    lai_in = jnp.asarray(lai)
    dtype = lai_in.dtype if jnp.issubdtype(lai_in.dtype, jnp.floating) else jnp.float64
    lai_arr = lai_in.astype(dtype)
    purb_arr = jnp.asarray(purb, dtype=dtype)
    zf1_arr = jnp.asarray(zf1, dtype=dtype)
    surf_leaf = 2.0 * lai_arr / zf1_arr
    surf_bldg = purb_arr * _SFC_HONO_BLDG_SCALE
    return jnp.maximum(0.0, _SFC_HONO_RATE_COEF * (surf_leaf + surf_bldg))


def compute_sfc_hono_pldv(
    conc_no2: jax.Array | float,
    lai: jax.Array | float,
    purb: jax.Array | float,
    zf1: jax.Array | float,
) -> jax.Array:
    """Compute CMAQ v6.0 surface heterogeneous ``HONO`` production flux ``PLDV_HONO``.

    Matches untouched CMAQ ``m3dry.F`` (L776-777) and ``STAGE_MOD.F`` (L724-725):
        ``PLDV_HONO = kno2 * max(conc_no2, 0.0) * zf1``

    Args:
        conc_no2: Start-of-step layer-0 ``NO2`` mixing ratio, shape ``(...)`` ``[ppmV]``.
        lai: Leaf area index (``METCRO2D: LAI``), shape ``(...)`` ``[m^2 m^-2]``.
        purb: Urban land-cover percentage (``GRIDCRO2D: PURB`` in ``0..100``),
            shape ``(...)`` ``[%]``.
        zf1: Layer-0 top height above ground (``ZF[0]``), shape ``(...)`` ``[m]``.

    Returns:
        Surface heterogeneous ``HONO`` upward flux ``pldv_hono``, shape ``(...)``
        ``[ppmV m s^-1]``.
    """
    c_in = jnp.asarray(conc_no2)
    dtype = c_in.dtype if jnp.issubdtype(c_in.dtype, jnp.floating) else jnp.float64
    kno2 = compute_sfc_hono_kno2(
        jnp.asarray(lai, dtype=dtype),
        jnp.asarray(purb, dtype=dtype),
        jnp.asarray(zf1, dtype=dtype),
    )
    c_no2 = jnp.maximum(c_in.astype(dtype), 0.0)
    zf1_arr = jnp.asarray(zf1, dtype=dtype)
    return kno2 * c_no2 * zf1_arr


def air_density_kg_m3(
    temp: jax.Array | float,
    pres: jax.Array | float,
    h2o: jax.Array | float = 0.0,
) -> jax.Array:
    """Compute moist-air mass density from `(temp, pres, h2o)` via ideal gas law.

    Uses CMAQ v6.0 `const_mod.f90` NIST-2019 `DRGASUNIV = DAVO * DKBOLTZ`,
    `MWAIR = 28.9628`, and `MWWAT = 18.0153`. Reduces identically to dry-air
    density when `h2o = 0.0`.

    Args:
        temp: Air temperature, shape `(...)` `[K]`.
        pres: Air pressure, shape `(...)` `[atm]`.
        h2o: Water vapor volume mixing ratio, shape `(...)` `[ppmV]`.

    Returns:
        Moist-air mass density `rho`, shape `(...)` `[kg m^-3]`.
    """
    t_in = jnp.asarray(temp)
    dtype = t_in.dtype if jnp.issubdtype(t_in.dtype, jnp.floating) else jnp.float64
    t = t_in.astype(dtype)
    p_pa = jnp.asarray(pres, dtype=dtype) * _PA_PER_ATM
    x_h2o = jnp.asarray(h2o, dtype=dtype) * 1.0e-6
    mw_moist = _MWAIR - x_h2o * (_MWAIR - _MWWAT)
    return p_pa * (mw_moist * 1.0e-3) / (_RGAS_UNIV * t)


def cmaq_dd_conv(molwt: jax.Array) -> jax.Array:
    """Compute CMAQ `DD_CONV` factors converting `[ppmV * m * kg_air m^-3]` to `[kg ha^-1]`.

    Matches `DEPV_DEFN.F` line 244: `DD_CONV = (M2PHA / CMLMR / MWAIR) * MOLWT`.

    Args:
        molwt: Species molecular weights, shape `(n_spc,)` `[g mol^-1]`.

    Returns:
        Dry-deposition unit conversion factors `dd_conv`, shape `(n_spc,)`
        `[kg ha^-1 / (ppmV * m * kg m^-3)]`.
    """
    return _CNVTD * jnp.asarray(molwt, dtype=jnp.float64)


def acm1_solve(
    a: jax.Array,
    b: jax.Array,
    e: jax.Array,
    d: jax.Array,
) -> jax.Array:
    """Solve the ACM1 convective nonlocal linear system (`MATRIX1` in CMAQ).

    Solves `M @ X = D` where `M` has diagonal `b`, column-1 entries `a[1:]`,
    and superdiagonal entries `e[1:]` (row `k` couples `X[0]`, `X[k]`, and
    `X[k + 1]`):

        b[0] * X[0] + e[1] * X[1]                       = d[0]
        a[k] * X[0] + b[k] * X[k] + e[k+1] * X[k+1]     = d[k]   (1 <= k < nz - 1)
        a[nz-1] * X[0] + b[nz-1] * X[nz-1]              = d[nz-1]

    To support dynamic `lcbl` without dynamic slicing, layers `k >= lcbl` are
    identity-padded (`a[k] = 0`, `b[k] = 1`, `e[k] = 0`), leaving `X[k] = d[k]`
    untouched above the convective boundary layer.

    Args:
        a: Column-1 sub-coefficients, shape `(nz,)` `[dimensionless]`, with `a[0] = 0`.
        b: Main diagonal entries, shape `(nz,)` `[dimensionless]`.
        e: Superdiagonal entries (shifted: row `k` uses `e[k + 1]`),
            shape `(nz,)` `[dimensionless]`, with `e[0] = 0`.
        d: Right-hand side concentrations, shape `(nz, n_spc)` `[ppmV]`.

    Returns:
        Solution concentrations `x`, shape `(nz, n_spc)` `[ppmV]`.
    """
    a = jnp.asarray(a, dtype=jnp.float64)
    b = jnp.asarray(b, dtype=jnp.float64)
    e = jnp.asarray(e, dtype=jnp.float64)
    d = jnp.asarray(d, dtype=jnp.float64)

    def _fwd_step(carry, inputs):
        alpha, gama, beta = carry
        a_k, b_k, e_k, d_k = inputs
        alpha_new = -alpha * e_k / b_k
        beta_new = beta + alpha_new * d_k
        gama_new = gama + alpha_new * a_k
        return (alpha_new, gama_new, beta_new), None

    init_fwd = (jnp.asarray(1.0, dtype=jnp.float64), b[0], d[0])
    (_, gama, beta), _ = jax.lax.scan(_fwd_step, init_fwd, (a[1:], b[1:], e[1:], d[1:]))

    x0 = beta / gama

    # Superdiagonal coupling for row k (k = 1..nz-1) is e[k + 1], with e[nz] = 0.
    e_above = jnp.concatenate([e[2:], jnp.zeros((1,), dtype=jnp.float64)])

    def _bwd_step(x_above, inputs):
        a_k, b_k, e_abv_k, d_k = inputs
        x_k = (d_k - a_k * x0 - e_abv_k * x_above) / b_k
        return x_k, x_k

    init_bwd = jnp.zeros_like(x0)
    _, x_rest = jax.lax.scan(
        _bwd_step,
        init_bwd,
        (a[1:], b[1:], e_above, d[1:]),
        reverse=True,
    )

    return jnp.concatenate([x0[None, :], x_rest], axis=0)


def tri_solve(
    dl: jax.Array,
    d: jax.Array,
    du: jax.Array,
    b: jax.Array,
) -> jax.Array:
    """Solve the tridiagonal local eddy-diffusion linear system (`TRI` in CMAQ).

    Solves `T @ X = B` for a diagonally dominant tridiagonal matrix `T` with
    subdiagonal `dl`, main diagonal `d`, and superdiagonal `du` using a
    pure-JAX Thomas algorithm (`jax.lax.scan`, matching CMAQ `tri.F` lines
    96-115). Unlike `jax.lax.linalg.tridiagonal_solve` (which falls back to
    unbatched serial `cusparseDgtsv2` calls on CUDA when `n_rhs > 1`), this
    scan vectorizes natively across all `(ny, nx, n_spc)` columns on GPU and
    supports arbitrary-order AD (`jax.grad`, `jax.jvp`, HVP).

    Args:
        dl: Subdiagonal entries, shape `(nz,)` `[dimensionless]`, with `dl[0] = 0`.
        d: Main diagonal entries, shape `(nz,)` `[dimensionless]`.
        du: Superdiagonal entries, shape `(nz,)` `[dimensionless]`, with `du[-1] = 0`.
        b: Right-hand side concentrations, shape `(nz, n_spc)` `[ppmV]` (or
            packed multi-species/aerosol fields with arbitrary trailing dims).

    Returns:
        Solution concentrations `x`, shape `(nz, n_spc)` (matching `b`).
    """
    dl = jnp.asarray(dl, dtype=jnp.float64)
    d = jnp.asarray(d, dtype=jnp.float64)
    du = jnp.asarray(du, dtype=jnp.float64)
    b = jnp.asarray(b, dtype=jnp.float64)

    nz = d.shape[0]
    bet0 = 1.0 / d[0]
    x0 = bet0 * b[0]
    if nz == 1:
        return x0[None, ...]

    # Forward elimination & substitution (tri.F lines 101-107)
    def _fwd_step(carry, inputs):
        bet_prev, x_prev = carry
        dl_k, d_k, du_prev, b_k = inputs
        gam_k = bet_prev * du_prev
        bet_k = 1.0 / (d_k - dl_k * gam_k)
        x_k = bet_k * (b_k - dl_k * x_prev)
        return (bet_k, x_k), (gam_k, x_k)

    _, (gam_tail, x_fwd_tail) = jax.lax.scan(
        _fwd_step,
        (bet0, x0),
        (dl[1:], d[1:], du[:-1], b[1:]),
    )
    x_fwd = jnp.concatenate([x0[None, ...], x_fwd_tail], axis=0)

    # Back-substitution (tri.F lines 111-115)
    def _bwd_step(x_above, inputs):
        gam_above, x_k_fwd = inputs
        x_k = x_k_fwd - gam_above * x_above
        return x_k, x_k

    _, x_bwd = jax.lax.scan(
        _bwd_step,
        x_fwd[-1],
        (gam_tail, x_fwd[:-1]),
        reverse=True,
    )
    return jnp.concatenate([x_bwd, x_fwd[-1:]], axis=0)


def compute_vdiff_substeps(
    zf: jax.Array,
    zh: jax.Array,
    kz: jax.Array,
    pbl: jax.Array,
    hol: jax.Array,
    convct: jax.Array,
    lcbl: jax.Array,
    dt_sec: float | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute CMAQ ACM2 substep count `nlp` and substep length `dts`.

    Mirrors `vdiffacmx.F` lines 457-516 using the CFL stability criteria for
    both local eddy diffusion and convective nonlocal mixing.

    Note on AD: `nlp` is an integer count wrapped in `stop_gradient`, so
    `dts = dt_sec / nlp` is piecewise-smooth in `(kz, pbl, hol, zf, zh)` with
    step discontinuities where `dt_sec / dtlim + 0.99` crosses an integer.
    For smooth gradient-based optimization across CFL boundaries, pass a fixed
    static `n_substeps` to `vdiff_step`.

    Args:
        zf: Full-level (layer-top) heights above ground, shape `(nz,)` `[m]`.
        zh: Half-level (layer-midpoint) heights above ground, shape `(nz,)` `[m]`.
        kz: Vertical eddy diffusivity at layer-top interfaces,
            shape `(nz,)` `[m^2 s^-1]` (top entry `kz[-1]` is ignored).
        pbl: Planetary boundary layer height, shape `()` `[m]`.
        hol: Stability parameter `PBL / MOL`, shape `()` `[dimensionless]`.
        convct: Convective mixing flag, shape `()` `[bool]`.
        lcbl: 1-based PBL top layer index (`1 <= lcbl < nz`; `lcbl > 3` in CMAQ
            when `convct=True`), shape `()` `[int32]`.
        dt_sec: Synchronization time step, shape `()` `[s]`.

    Returns:
        `(nlp, dts)` where `nlp` has shape `()` `[int32]` (substep count `>= 1`)
        and `dts` has shape `()` `[s]` (`dt_sec / nlp`).
    """
    zf = jnp.asarray(zf, dtype=jnp.float64)
    zh = jnp.asarray(zh, dtype=jnp.float64)
    kz = jnp.asarray(kz, dtype=jnp.float64)
    pbl = jnp.asarray(pbl, dtype=jnp.float64)
    hol = jnp.asarray(hol, dtype=jnp.float64)
    convct = jnp.asarray(convct, dtype=jnp.bool_)
    lcbl = jnp.asarray(lcbl, dtype=jnp.int32)
    dt_sec = jnp.asarray(dt_sec, dtype=jnp.float64)

    nz = zf.shape[0]
    dzh = jnp.concatenate([zf[:1], zf[1:] - zf[:-1]])
    dzhi = 1.0 / dzh
    dzfi_int = 1.0 / (zh[1:] - zh[:-1])
    dzfi = jnp.concatenate([dzfi_int, dzfi_int[-1:]])

    eddy_rate = kz[:-1] * dzhi[:-1] * dzfi[:-1]
    dt_eddy = jnp.where(eddy_rate > 0.0, 0.75 / jnp.maximum(eddy_rate, 1.0e-30), dt_sec)
    dtlim = jnp.minimum(dt_sec, jnp.min(dt_eddy))

    delp_safe = jnp.where(convct, jnp.maximum(pbl - zf[0], 1.0e-12), 1.0)
    neg_hol_safe = jnp.where(convct, jnp.maximum(-hol, 1.0e-12), 1.0)
    meddy = jnp.where(convct, kz[0] * dzfi[0] / delp_safe, 0.0)
    fnl = jnp.where(
        convct,
        1.0 / (1.0 + ((_KARMAN / neg_hol_safe) ** _FNL_EXP) / (_FNL_COEF * _KARMAN)),
        0.0,
    )
    mbar = meddy * fnl

    lcbl_idx = jnp.clip(lcbl - 1, 0, nz - 1)
    rz = (zf[lcbl_idx] - zf[0]) * dzhi[0]
    mbar_rz = mbar * rz
    dtacm = jnp.where(
        convct & (mbar_rz > 0.0),
        0.75 / jnp.maximum(mbar_rz, 1.0e-30),
        dt_sec,
    )
    dtlim = jnp.minimum(dtlim, dtacm)

    dtlim_pos = dtlim > 0.0
    dtlim_safe = jnp.where(dtlim_pos, dtlim, 1.0)
    ratio = jnp.where(dtlim_pos, dt_sec / dtlim_safe, 0.0)
    nlp = jnp.maximum(
        jnp.floor(jax.lax.stop_gradient(ratio) + 0.99).astype(jnp.int32),
        1,
    )
    dts = dt_sec / nlp.astype(jnp.float64)
    return nlp, dts


def _one_minus_exp_neg_over_u(u: jax.Array) -> jax.Array:
    """Compute ``(1 - exp(-u)) / u`` smoothly across ``u -> 0`` for 1st/2nd-order AD.

    Uses a 7-term Taylor polynomial for ``|u| <= 1e-2`` so primal, 1st, and 2nd
    derivatives remain accurate to ~1e-13 across the switch with zero ``0/0``
    singularity.
    """
    small = jnp.abs(u) <= 1.0e-2
    u_safe = jnp.where(small, 1.0, u)
    exact = -jnp.expm1(-u_safe) / u_safe
    taylor = (
        1.0
        + u
        * (
            -0.5
            + u
            * (
                1.0 / 6.0
                + u * (-1.0 / 24.0 + u * (1.0 / 120.0 + u * (-1.0 / 720.0 + u / 5040.0)))
            )
        )
    )
    return jnp.where(small, taylor, exact)


def vdiff_step(
    state: ColumnState,
    met: ColumnMet,
    dt_sec: float | jax.Array,
    max_substeps: int = 1024,
    *,
    n_substeps: int | None = None,
    dd_conv: jax.Array | None = None,
    dens1: jax.Array | float | None = None,
    bidi_emis: jax.Array | None = None,
    sfc_hono_indices: tuple[int, int, int] | None = None,
    sfc_hono_lai: jax.Array | float | None = None,
    sfc_hono_purb: jax.Array | float | None = None,
) -> ColumnState:
    """Advance a 1D atmospheric column through one CMAQ ACM2 vertical diffusion step.

    Performs operator-split surface dry deposition (`THETA = 0.5`), optional
    ACM1 nonlocal convective mixing (`MATRIX1` when `met.convct` is `True`),
    Crank-Nicolson local eddy diffusion with surface or multi-layer emissions
    (`TRI`), and the closing half-step dry deposition across internal substeps.

    Note on differentiability:
        - Zero-flux top BC is enforced on `seddy[-1] = 0.0` before assembling
          `TRI`, so `jax.grad` w.r.t. `met.kz[-1]` is identically `0.0`.
        - Discrete `met.lcbl` and `met.convct` are held fixed when differentiating
          w.r.t. `met.pbl` or `met.hol`.
        - When `n_substeps=None` (default), CMAQ's adaptive integer `nlp` is used
          with `stop_gradient` (exact discrete adjoint away from CFL thresholds;
          raises a runtime error if `nlp > max_substeps`). Pass a fixed static
          `n_substeps` for smooth, jump-free gradients across CFL thresholds.

    Args:
        state: Input prognostic column state:
            - `state.conc`: Gas mixing ratios, shape `(nz, n_spc)` `[ppmV]`.
            - `state.ddep`: Accumulated dry-deposition loss, shape `(n_spc,)`,
              in `[ppmV * m]` when `dd_conv` and `dens1` are `None`, or
              `[kg ha^-1]` when CMAQ `dd_conv` (`cmaq_dd_conv(molwt)`) is given.
        met: Column meteorology and surface-exchange inputs:
            - `met.zf`: Full-level (layer-top) heights, shape `(nz,)` `[m]`.
            - `met.zh`: Half-level (layer-midpoint) heights, shape `(nz,)` `[m]`.
            - `met.kz`: Eddy diffusivity at layer-top interfaces, shape `(nz,)` `[m^2 s^-1]`
              (top entry `met.kz[-1]` is forced to `0.0` for zero-flux top BC).
            - `met.pbl`: Planetary boundary layer height, shape `()` `[m]`.
            - `met.hol`: Stability parameter `PBL / MOL`, shape `()` `[dimensionless]`.
            - `met.convct`: Convective ACM2 flag, shape `()` `[bool]`.
            - `met.lcbl`: 1-based PBL top layer index (`1 <= lcbl < nz`; CMAQ sets
              `convct=True` only when `lcbl > 3` and `hol < -0.02`), shape `()` `[int32]`.
            - `met.temp`: Air temperature, shape `(nz,)` `[K]` (layer 0 used if
              `dd_conv` is given and `dens1` is `None`).
            - `met.pres`: Air pressure, shape `(nz,)` `[atm]` (layer 0 used if
              `dd_conv` is given and `dens1` is `None`).
            - `met.vd`: Surface dry-deposition velocities (`>= 0`), shape `(n_spc,)` `[m s^-1]`.
            - `met.emis`: Emission tendency `[ppmV s^-1]`, either surface-only of
              shape `(n_spc,)` or multi-layer of shape `(desid_lays, n_spc)` with
              `1 <= desid_lays <= nz` (applied to layers `0 .. min(desid_lays, nz-1) - 1`).
        dt_sec: Synchronization time step, shape `()` `[s]`.
        max_substeps: Static upper bound on adaptive `NLP` for reverse-mode AD
            (`equinox.internal.while_loop(kind="bounded")`). Raises a runtime
            error if `nlp > max_substeps` (never silently truncates).
        n_substeps: Optional static positive integer overriding CMAQ's adaptive
            `NLP` with a fixed `jax.lax.scan` substep count for jump-free
            optimization across CFL boundaries.
        dd_conv: Optional CMAQ dry-deposition conversion factor, shape `(n_spc,)`
            `[kg ha^-1 / (ppmV * m * kg m^-3)]` (see `cmaq_dd_conv`). If `None`,
            `dens1` must also be `None` and `ddep` accumulates in `[ppmV * m]`.
        dens1: Optional layer-1 air mass density, shape `()` `[kg m^-3]`. Only
            valid when `dd_conv` is provided; if omitted while `dd_conv` is
            provided, computed from `air_density_kg_m3(met.temp[0], met.pres[0], met.h2o[0])`.
        bidi_emis: Optional surface bidirectional upward emission flux
            (`Tile_Data%Bidi_Emis` in CMAQ `STAGE_vdiffacmx.F`), shape `(n_spc,)`
            `[ppmV m s^-1]`. When `None` (default), pure unidirectional dry
            deposition is performed bit-identically. When provided, applies the
            exact CMAQ affine relaxation `c0 <- c0 * exp(-vd * r) + bidi_emis * r * (1 - exp(-vd * r)) / (vd * r)`
            on both opening (`r = rp`) and closing (`r = rq`) half-steps, while
            `state.ddep` accumulates gross downward dry deposition `THETA/THBAR * dd_fac * c0`.
        sfc_hono_indices: Optional static 3-tuple `(no2_idx, hono_idx, hno3_idx)`
            enabling CMAQ `CTM_SFC_HONO` coupled surface heterogeneous
            `2 NO2 -> HONO + HNO3` reaction (`vdiffacmx.F` L634-738/1058-1099,
            `STAGE_vdiffacmx.F` L681-867/1126-1195). When `None` (default),
            the `SFC_HONO` path is not traced and execution is bit-identical.
        sfc_hono_lai: Leaf area index `LAI`, shape `()` `[m^2 m^-2]` (required
            when `sfc_hono_indices` is provided).
        sfc_hono_purb: Urban land-cover fraction `PURB` in `0..100`, shape `()`
            `[%]` (required when `sfc_hono_indices` is provided).

    Returns:
        Updated `ColumnState` with:
            - `conc`: Updated gas mixing ratios, shape `(nz, n_spc)` `[ppmV]`.
            - `ddep`: Updated accumulated dry deposition, shape `(n_spc,)`
              `[ppmV * m]` (when `dd_conv is None`) or `[kg ha^-1]` (with `dd_conv`).
    """
    if n_substeps is not None and n_substeps < 1:
        raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")
    if dd_conv is None and dens1 is not None:
        raise ValueError(
            "dens1 cannot be specified when dd_conv is None (would produce ambiguous "
            "hybrid ddep units). Pass dd_conv=cmaq_dd_conv(molwt) for [kg ha^-1], "
            "or omit both dd_conv and dens1 for [ppmV * m]."
        )

    c_in = jnp.asarray(state.conc)
    dtype = c_in.dtype if jnp.issubdtype(c_in.dtype, jnp.floating) else jnp.float64
    conc0 = c_in.astype(dtype)
    d_in = jnp.asarray(state.ddep)
    ddep_dtype = d_in.dtype if jnp.issubdtype(d_in.dtype, jnp.floating) else jnp.float64
    ddep0 = d_in.astype(ddep_dtype)

    zf = jnp.asarray(met.zf, dtype=dtype)
    zh = jnp.asarray(met.zh, dtype=dtype)
    kz = jnp.asarray(met.kz, dtype=dtype)
    pbl = jnp.asarray(met.pbl, dtype=dtype)
    hol = jnp.asarray(met.hol, dtype=dtype)
    convct = jnp.asarray(met.convct, dtype=jnp.bool_)
    lcbl = jnp.asarray(met.lcbl, dtype=jnp.int32)
    vd = jnp.asarray(met.vd, dtype=dtype)
    emis = jnp.asarray(met.emis, dtype=dtype)
    dt_sec = jnp.asarray(dt_sec, dtype=dtype)

    nz = zf.shape[0]
    idx = jnp.arange(nz, dtype=jnp.int32)

    # Vertical grid metrics (vdiffacmx.F lines 445-454)
    dzh = jnp.concatenate([zf[:1], zf[1:] - zf[:-1]])
    dzhi = 1.0 / dzh
    dzfi_int = 1.0 / (zh[1:] - zh[:-1])
    dzfi = jnp.concatenate([dzfi_int, dzfi_int[-1:]])

    # Stability substep count NLP and substep dt (vdiffacmx.F lines 457-519)
    if n_substeps is None:
        nlp, dts = compute_vdiff_substeps(zf, zh, kz, pbl, hol, convct, lcbl, dt_sec)
        nlp = eqxi.error_if(
            nlp,
            nlp > max_substeps,
            "vdiff_step: required ACM2 substeps `nlp` exceeds `max_substeps`; "
            "increase `max_substeps` or supply a fixed `n_substeps`.",
        )
        # Re-bind dts through the checked nlp so XLA never elides the error check.
        dts = dt_sec / nlp.astype(dtype)
    else:
        nlp = jnp.asarray(n_substeps, dtype=jnp.int32)
        dts = dt_sec / float(n_substeps)

    dfacp = _THETA * dts
    dfacq = _THBAR * dts

    # ACM2 nonlocal vs. local partitioning (vdiffacmx.F lines 471-510)
    # Double-where guards ensure NaN-free jax.grad when convct is False.
    delp_safe = jnp.where(convct, jnp.maximum(pbl - zf[0], 1.0e-12), 1.0)
    neg_hol_safe = jnp.where(convct, jnp.maximum(-hol, 1.0e-12), 1.0)
    meddy = jnp.where(convct, kz[0] * dzfi[0] / delp_safe, 0.0)
    fnl = jnp.where(
        convct,
        1.0 / (1.0 + ((_KARMAN / neg_hol_safe) ** _FNL_EXP) / (_FNL_COEF * _KARMAN)),
        0.0,
    )
    mbar = meddy * fnl

    in_cbl = convct & (idx < lcbl)
    in_cbl_above0 = convct & (idx >= 1) & (idx < lcbl)
    at_lcbl_top = convct & (idx == (lcbl - 1))

    # Enforce zero-flux top boundary condition directly on seddy[-1] before
    # assembling eddy/ee2/bb2 so kz[-1] has zero forward or gradient influence.
    seddy = jnp.where(in_cbl, (1.0 - fnl) * kz, kz).at[-1].set(0.0)

    zf_prev = jnp.concatenate([jnp.zeros((1,), dtype=dtype), zf[:-1]])
    mdwn = jnp.where(in_cbl_above0, mbar * (pbl - zf_prev) * dzhi, 0.0)

    mbarks = jnp.where(in_cbl, mbar, 0.0)
    mbarks = jnp.where(at_lcbl_top, mdwn, mbarks)

    # Precomputed substep-invariant factors (vdiffacmx.F lines 612-680)
    dfsp = dfacp * dzhi
    dfsq = dfacq * dzhi
    eddy = seddy * dzfi

    rdepvht = dzhi[0]
    rp = dfacp * rdepvht
    rq = dfacq * rdepvht

    if dd_conv is None:
        dd_fac = dts * vd
        dd_scale_vec = None
    else:
        dens1_val = (
            air_density_kg_m3(
                jnp.asarray(met.temp[0], dtype=dtype),
                jnp.asarray(met.pres[0], dtype=dtype),
                jnp.asarray(met.h2o[0], dtype=dtype),
            )
            if dens1 is None
            else jnp.asarray(dens1, dtype=dtype)
        )
        dd_conv_val = jnp.asarray(dd_conv, dtype=dtype)
        dd_scale_vec = dts * dens1_val * dd_conv_val
        dd_fac = dd_scale_vec * vd

    efac1 = jnp.exp(-vd * rp)
    efac2 = jnp.exp(-vd * rq)
    bidi_emis_arr: jax.Array | None = None
    if bidi_emis is not None:
        bidi_emis_arr = jnp.asarray(bidi_emis, dtype=dtype)
        bidi_add1: jax.Array | None = bidi_emis_arr * rp * _one_minus_exp_neg_over_u(vd * rp)
        bidi_add2: jax.Array | None = bidi_emis_arr * rq * _one_minus_exp_neg_over_u(vd * rq)
    else:
        bidi_add1 = None
        bidi_add2 = None

    # Emissions increment per substep: supports (n_spc,) surface-only or
    # (desid_lays, n_spc) multi-layer (CMAQ applies EMIS on layers 0..nz-2 only).
    n_spc = conc0.shape[-1]

    # Optional CMAQ v6.0 CTM_SFC_HONO setup (m3dry.F L713-785 / STAGE_MOD.F L675-732)
    sfc_hono_active = sfc_hono_indices is not None
    no2_idx = hono_idx = hno3_idx = -1
    pldv_hono: jax.Array | None = None
    dd_scale_hno3: jax.Array | None = None
    if sfc_hono_active:
        assert sfc_hono_indices is not None
        if len(sfc_hono_indices) != 3:
            raise ValueError(
                f"sfc_hono_indices must be a 3-tuple (no2_idx, hono_idx, hno3_idx), got {sfc_hono_indices}"
            )
        no2_idx, hono_idx, hno3_idx = (int(i) for i in sfc_hono_indices)
        if len({no2_idx, hono_idx, hno3_idx}) != 3 or any(
            i < 0 or i >= n_spc for i in (no2_idx, hono_idx, hno3_idx)
        ):
            raise ValueError(
                f"sfc_hono_indices {(no2_idx, hono_idx, hno3_idx)} must be 3 distinct indices in [0, {n_spc})"
            )
        if sfc_hono_lai is None or sfc_hono_purb is None:
            raise ValueError(
                "sfc_hono_lai and sfc_hono_purb must both be provided when sfc_hono_indices is set."
            )
        pldv_hono = compute_sfc_hono_pldv(
            conc0[0, no2_idx], sfc_hono_lai, sfc_hono_purb, zf[0]
        )
        dd_scale_hno3 = dts if dd_scale_vec is None else dd_scale_vec[hno3_idx]
        hono_add1 = pldv_hono * rp * _one_minus_exp_neg_over_u(vd[hono_idx] * rp)
        hono_add2 = pldv_hono * rq * _one_minus_exp_neg_over_u(vd[hono_idx] * rq)
        if bidi_add1 is None:
            bidi_add1 = jnp.zeros((n_spc,), dtype=dtype).at[hono_idx].set(hono_add1)
            bidi_add2 = jnp.zeros((n_spc,), dtype=dtype).at[hono_idx].set(hono_add2)
        else:
            assert bidi_add2 is not None
            bidi_add1 = bidi_add1.at[hono_idx].add(hono_add1)
            bidi_add2 = bidi_add2.at[hono_idx].add(hono_add2)
    if emis.ndim == 1:
        if emis.shape[0] != n_spc:
            raise ValueError(f"1D met.emis must have shape ({n_spc},), got {emis.shape}")
        emis_col = jnp.zeros_like(conc0).at[0].set(dts * emis)
    elif emis.ndim == 2:
        if emis.shape[0] < 1 or emis.shape[0] > nz or emis.shape[1] != n_spc:
            raise ValueError(
                f"2D met.emis must have shape (desid_lays, {n_spc}) with "
                f"1 <= desid_lays <= {nz}, got {emis.shape}"
            )
        n_apply = min(emis.shape[0], nz - 1)
        emis_col = jnp.zeros_like(conc0).at[:n_apply].set(dts * emis[:n_apply])
    else:
        raise ValueError(
            f"met.emis must be 1D (n_spc,) or 2D (desid_lays, n_spc), got {emis.shape}"
        )

    # ACM1 MATRIX1 coefficients (identity-padded for k >= lcbl or convct=False)
    delp_eff = jnp.where(convct, delp_safe, 0.0)
    aa = jnp.where(in_cbl_above0, -dfacp * mbarks, 0.0)
    bb1 = jnp.where(in_cbl_above0, 1.0 + dfacp * mdwn, 1.0).at[0].set(
        1.0 + delp_eff * dfsp[0] * mbarks[0]
    )
    dfsp_prev = jnp.concatenate([jnp.zeros((1,), dtype=dtype), dfsp[:-1]])
    ee1 = jnp.where(in_cbl_above0, -dfsp_prev * dzh * mdwn, 0.0)

    lfac1_0 = dfsq[0] * delp_eff * mbarks[0]
    lfac2_0 = dfsq[0] * mdwn[1] * dzh[1]
    dzh_next = jnp.concatenate([dzh[1:], jnp.zeros((1,), dtype=dtype)])
    mdwn_next = jnp.concatenate([mdwn[1:], jnp.zeros((1,), dtype=dtype)])
    mfac = jnp.where(in_cbl_above0, dzh_next * dzhi * mdwn_next, 0.0)

    # Tridiagonal TRI coefficients (vdiffacmx.F lines 670-680); eddy[-1] == 0.0
    ee2 = -dfsp * eddy
    lfac3 = dfsq * eddy
    eddy_prev = jnp.concatenate([jnp.zeros((1,), dtype=dtype), eddy[:-1]])
    cc = -dfsp * eddy_prev
    bb2 = 1.0 - cc - ee2
    lfac4 = dfsq * eddy_prev

    # Precompute substep-invariant fused (nz, nz) transition matrix P and (nz, n_spc)
    # effective emissions ONCE before the substep loop, fusing Step 2 (ACM1 when convct)
    # and Step 3 (local Crank-Nicolson TRI + emissions) into a single GEMM per substep:
    #   A_acm1   = M_acm1^{-1} @ R_acm1   (if convct else I)
    #   P        = M_tri^{-1}  @ (R_tri @ A_acm1)
    #   emis_eff = M_tri^{-1}  @ emis_col
    eye_nz = jnp.eye(nz, dtype=dtype)
    m_acm1 = jnp.diag(bb1)
    r_acm1 = jnp.diag(1.0 - dfacq * mdwn)
    if nz > 1:
        idx_sub = jnp.arange(1, nz, dtype=jnp.int32)
        idx_sup = jnp.arange(0, nz - 1, dtype=jnp.int32)
        m_acm1 = m_acm1.at[idx_sub, 0].set(aa[1:])
        m_acm1 = m_acm1.at[idx_sup, idx_sub].set(ee1[1:])
        r_acm1 = r_acm1.at[idx_sub, 0].set(dfacq * mbarks[1:])
        if nz > 2:
            r_acm1 = r_acm1.at[idx_sub[:-1], idx_sub[1:]].set(dfacq * mfac[1:-1])
        r_acm1 = r_acm1.at[0, 1].set(lfac2_0)
    r_acm1 = r_acm1.at[0, 0].set(1.0 - lfac1_0)
    a_acm1 = jnp.where(convct, jnp.linalg.solve(m_acm1, r_acm1), eye_nz)

    m_tri = jnp.diag(bb2)
    r_tri = jnp.diag(1.0 - lfac3 - lfac4)
    if nz > 1:
        m_tri = m_tri.at[idx_sub, idx_sup].set(cc[1:])
        m_tri = m_tri.at[idx_sup, idx_sub].set(ee2[:-1])
        r_tri = r_tri.at[idx_sub, idx_sup].set(lfac4[1:])
        r_tri = r_tri.at[idx_sup, idx_sub].set(lfac3[:-1])

    # Single LU solve of M_tri for both P and emis_eff
    tri_rhs = jnp.concatenate(
        [jnp.matmul(r_tri, a_acm1, precision=jax.lax.Precision.HIGHEST), emis_col],
        axis=1,
    )
    tri_sol = jnp.linalg.solve(m_tri, tri_rhs)
    p_step = tri_sol[:, :nz]
    emis_eff = tri_sol[:, nz:]

    # Float32-safe CONMIN floor: (1e-18)^2 = 1e-36 > float32 min normal (1.175e-38)
    # so d(pldv / c_no2)/dc_no2 never underflows to 0/0 = NaN in float32 jax.grad.
    sfc_hono_conmin = 1.0e-18 if dtype == jnp.float32 else _SFC_HONO_CONMIN

    def _one_substep(conc: jax.Array, ddep: jax.Array) -> tuple[jax.Array, jax.Array]:
        # 1. Opening half-step dry deposition (vdiffacmx.F L684-799 / STAGE_vdiffacmx.F L742-869)
        if not sfc_hono_active:
            c0 = conc[0] * efac1 if bidi_add1 is None else conc[0] * efac1 + bidi_add1
            ddep = ddep + (_THETA * dd_fac * c0).astype(ddep_dtype)
            conc = conc.at[0].set(c0)
        else:
            assert pldv_hono is not None and dd_scale_hno3 is not None
            assert bidi_add1 is not None and bidi_add2 is not None
            c0_pre = conc[0]
            c0_no2_pre = c0_pre[no2_idx]
            no2_pos = c0_no2_pre > sfc_hono_conmin
            c0_no2_safe = jnp.where(no2_pos, c0_no2_pre, 1.0)
            vd_no2_eff = vd[no2_idx] + jnp.where(
                no2_pos, 2.0 * pldv_hono / c0_no2_safe, 0.0
            )
            efac1_no2 = jnp.exp(-vd_no2_eff * rp)
            efac2_no2 = jnp.exp(-vd_no2_eff * rq)
            if bidi_emis_arr is None:
                c0_no2_open = c0_no2_pre * efac1_no2
                no2_add2 = None
            else:
                no2_add1 = bidi_emis_arr[no2_idx] * rp * _one_minus_exp_neg_over_u(
                    vd_no2_eff * rp
                )
                no2_add2 = bidi_emis_arr[no2_idx] * rq * _one_minus_exp_neg_over_u(
                    vd_no2_eff * rq
                )
                c0_no2_open = c0_no2_pre * efac1_no2 + no2_add1

            c0 = (c0_pre * efac1 + bidi_add1).at[no2_idx].set(c0_no2_open)

            # Match CMAQ DV2DF_SPC loop order: NO2 precedes HNO3 in cb6r5/cracmm2/cracmm3
            c0_no2_ref = c0_no2_open if no2_idx < hno3_idx else c0_no2_pre
            no2_ref_pos = c0_no2_ref > sfc_hono_conmin
            c0_no2_ref_safe = jnp.where(no2_ref_pos, c0_no2_ref, 1.0)
            vd_hno3_eff = vd[hno3_idx] + jnp.where(
                no2_ref_pos, pldv_hono / c0_no2_ref_safe, 0.0
            )
            dd_fac_step = dd_fac.at[hno3_idx].set(dd_scale_hno3 * vd_hno3_eff)
            ddep = ddep + (_THETA * dd_fac_step * c0).astype(ddep_dtype)
            conc = conc.at[0].set(c0)

        # 2 & 3. Fused ACM1 convective nonlocal mixing + local Crank-Nicolson TRI + emissions
        conc = jnp.matmul(p_step, conc, precision=jax.lax.Precision.HIGHEST) + emis_eff

        # 4. Closing half-step dry deposition (vdiffacmx.F L1058-1118 / STAGE_vdiffacmx.F L1126-1195)
        if not sfc_hono_active:
            c0 = conc[0] * efac2 if bidi_add2 is None else conc[0] * efac2 + bidi_add2
            ddep = ddep + (_THBAR * dd_fac * c0).astype(ddep_dtype)
            conc = conc.at[0].set(c0)
        else:
            assert bidi_add2 is not None
            c0_close_pre = conc[0]
            c0_no2_close = (
                c0_close_pre[no2_idx] * efac2_no2
                if no2_add2 is None
                else c0_close_pre[no2_idx] * efac2_no2 + no2_add2
            )
            c0_close = (c0_close_pre * efac2 + bidi_add2).at[no2_idx].set(c0_no2_close)
            ddep = ddep + (_THBAR * dd_fac_step * c0_close).astype(ddep_dtype)
            conc = conc.at[0].set(c0_close)

        return conc, ddep

    if n_substeps is None:
        def _substep_cond(carry):
            nl, _, _ = carry
            return nl < nlp

        @partial(jax.checkpoint, prevent_cse=False)
        def _substep_body(carry):
            nl, conc, ddep = carry
            conc, ddep = _one_substep(conc, ddep)
            return (nl + 1, conc, ddep)

        init_carry = (jnp.asarray(0, dtype=jnp.int32), conc0, ddep0)
        _, conc_final, ddep_final = eqxi.while_loop(
            _substep_cond,
            _substep_body,
            init_carry,
            max_steps=max_substeps,
            kind="bounded",
            base=4,
        )
    else:
        @partial(jax.checkpoint, prevent_cse=False)
        def _scan_body(carry, _):
            conc, ddep = carry
            return _one_substep(conc, ddep), None

        (conc_final, ddep_final), _ = jax.lax.scan(
            _scan_body,
            (conc0, ddep0),
            None,
            length=n_substeps,
        )

    return ColumnState(conc=conc_final, ddep=ddep_final)
