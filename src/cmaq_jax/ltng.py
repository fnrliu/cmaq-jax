"""Differentiable JAX port of CMAQ v6.0 inline lightning NO emissions (``LTNG_DEFN.F``).

Implements CMAQ's inline lightning NO production and bimodal Gaussian vertical
distribution matching untouched ``external/CMAQ/CCTM/src/emis/emis/LTNG_DEFN.F``:
  - Mode 1 (``use_ltng_data=True``, ``LNO_OPTION=1``, used in ``12SE1`` with
    hourly WWLLN/NLDN strike densities ``LNT`` / ``WLNsfl`` ``[flashes km^-2 hr^-1]``):
    ``COLUMN_LTNG_NO = LNT * SQUAREKM * OCNMASK * (MOLSNCG + MOLSNIC * ICCG) / 3600``.
  - Mode 2 (``use_ltng_data=False``): parameterized convective precipitation
    (``RC``/``RCA``) log-linear / linear regression using ``LTNG_AllParms``
    (``SLOPE``, ``INTERCEPT``, ``SLOPE_lg``, ``INTERCEPT_lg``, ``OCNMASK``).
  - Vertical distribution across all ``nz`` model layers via CMAQ's bimodal
    pressure-space Gaussian CDF (``WMU = 350 hPa, WSIGMA = 200 hPa, SFACTOR1 = 0.95``;
    ``W2MU = 600 hPa, W2SIGMA = 50 hPa, SFACTOR2 = 0.12``), renormalized by
    ``SUM_FRAC`` so vertical column emissions are conserved exactly.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import erf as jax_erf

# Exact CMAQ v6.0 RUNTIME_VARS.F L260-261 defaults
DEFAULT_MOLSNCG: float = 350.0  # [mol NO flash^-1] cloud-to-ground
DEFAULT_MOLSNIC: float = 350.0  # [mol NO flash^-1] intracloud

# Exact CMAQ v6.0 LTNG_DEFN.F L526-533 bimodal Gaussian vertical profile constants
_CONVPA: float = 1.0e-2  # [hPa Pa^-1]
_WMU: float = 350.0  # [hPa]
_WSIGMA: float = 200.0  # [hPa]
_W2MU: float = 600.0  # [hPa]
_W2SIGMA: float = 50.0  # [hPa]
_SQRT2: float = 1.414213562731
_SFACTOR1: float = 0.95
_SFACTOR2: float = 0.12

# Standard CMAQ air molar mass [kg mol^-1] (const_mod.f90: MWAIR = 28.9628 g/mol)
_MWAIR_KG_MOL: float = 28.9628e-3

# CMAQ LTNG_DEFN.F L622 tests `OCEAN_MASK .GT. 0.2` in REAL(4) where LTNG_AllParms stores
# open-ocean cells as REAL(4) 0.2 (= 0.20000000298023224 in float64). Comparing against
# float32(0.2) preserves CMAQ's exact linear branch on open-ocean cells when promoted to float64.
_OCNMASK_LOG_THRESH: float = 0.20000000298023224  # == float(np.float32(0.2))


def select_seasonal_iccg(
    iccg_sum: jax.Array,
    iccg_win: jax.Array,
    jdate: int,
) -> jax.Array:
    """Select summer vs. winter IC/CG ratio following ``LTNG_DEFN.F`` L361-365.

    Args:
        iccg_sum: Summer intercloud-to-cloud-to-ground ratio, shape ``(ny, nx)``
            ``[dimensionless]``.
        iccg_win: Winter intercloud-to-cloud-to-ground ratio, shape ``(ny, nx)``
            ``[dimensionless]``.
        jdate: IOAPI Julian date ``YYYYDDD`` (e.g. ``2022182`` for July 1, 2022).

    Returns:
        Seasonal ``ICCG`` array of shape ``(ny, nx)`` ``[dimensionless]``.
    """
    doy = int(jdate) % 1000
    if 90 < doy < 274:
        return jnp.asarray(iccg_sum, dtype=jnp.float64)
    return jnp.asarray(iccg_win, dtype=jnp.float64)


def compute_ltng_column_no_from_strikes(
    ltng_strikes: jax.Array,
    ocean_mask: jax.Array,
    iccg: jax.Array,
    *,
    cell_area_km2: float | jax.Array,
    molsncg: float = DEFAULT_MOLSNCG,
    molsnic: float = DEFAULT_MOLSNIC,
) -> jax.Array:
    """Compute column-total lightning NO production from hourly strike counts (``LNO_OPTION=1``).

    Matches ``LTNG_DEFN.F`` L629-635.

    Args:
        ltng_strikes: Hourly lightning strike density (``LNT`` / ``WLNsfl``),
            shape ``(...)`` ``[flashes km^-2 hr^-1]``.
        ocean_mask: Offshore strike reduction factor (``OCNMASK``),
            shape ``(...)`` ``[dimensionless]``.
        iccg: Seasonal IC/CG strike ratio, shape ``(...)`` ``[dimensionless]``.
        cell_area_km2: Horizontal grid-cell area ``XCELL * YCELL * 1e-6``,
            scalar ``()`` or shape ``(...)`` ``[km^2]``.
        molsncg: Moles NO produced per CG flash ``[mol flash^-1]`` (default 350.0).
        molsnic: Moles NO produced per IC flash ``[mol flash^-1]`` (default 350.0).

    Returns:
        Column-total lightning NO emission rate, shape ``(...)`` ``[mol s^-1]``.
    """
    strikes = jnp.asarray(ltng_strikes, dtype=jnp.float64)
    om = jnp.asarray(ocean_mask, dtype=jnp.float64)
    ic = jnp.asarray(iccg, dtype=jnp.float64)
    area = jnp.asarray(cell_area_km2, dtype=jnp.float64)
    col_no = strikes * area * om * (float(molsncg) + float(molsnic) * ic) / 3600.0
    return jnp.maximum(col_no, 0.0)


def compute_ltng_column_no_from_rc(
    rc: jax.Array,
    ocean_mask: jax.Array,
    iccg: jax.Array,
    slope: jax.Array,
    intercept: jax.Array,
    slope_lg: jax.Array,
    intercept_lg: jax.Array,
    *,
    cell_area_km2: float | jax.Array,
    molsncg: float = DEFAULT_MOLSNCG,
    molsnic: float = DEFAULT_MOLSNIC,
) -> jax.Array:
    """Compute column-total lightning NO from convective precipitation (``LTNGON_DATA=False``).

    Matches ``LTNG_DEFN.F`` L668-692 (linear + log-linear regression on ``RC``).

    Args:
        rc: Hourly convective precipitation (``METCRO2D: RC`` or ``RCA``),
            shape ``(...)`` ``[cm hr^-1]``.
        ocean_mask: Offshore reduction factor (``OCNMASK``), shape ``(...)``
            ``[dimensionless]``.
        iccg: Seasonal IC/CG ratio, shape ``(...)`` ``[dimensionless]``.
        slope: Linear regression slope (``SLOPE``), shape ``(...)`` ``[flashes km^-2 cm^-1]``.
        intercept: Linear regression intercept (``INTERCEPT``), shape ``(...)``
            ``[flashes km^-2 hr^-1]``.
        slope_lg: Log-linear regression slope (``SLOPE_lg``), shape ``(...)``
            ``[dimensionless]``.
        intercept_lg: Log-linear regression intercept (``INTERCEPT_lg``),
            shape ``(...)`` ``[dimensionless]``.
        cell_area_km2: Grid-cell area ``XCELL * YCELL * 1e-6``, scalar ``()``
            or shape ``(...)`` ``[km^2]``.
        molsncg: Moles NO per CG flash ``[mol flash^-1]`` (default 350.0).
        molsnic: Moles NO per IC flash ``[mol flash^-1]`` (default 350.0).

    Returns:
        Column-total lightning NO emission rate, shape ``(...)`` ``[mol s^-1]``.
    """
    rc_a = jnp.asarray(rc, dtype=jnp.float64)
    om = jnp.asarray(ocean_mask, dtype=jnp.float64)
    ic = jnp.asarray(iccg, dtype=jnp.float64)
    slp = jnp.asarray(slope, dtype=jnp.float64)
    icp = jnp.asarray(intercept, dtype=jnp.float64)
    slp_lg = jnp.asarray(slope_lg, dtype=jnp.float64)
    icp_lg = jnp.asarray(intercept_lg, dtype=jnp.float64)
    area = jnp.asarray(cell_area_km2, dtype=jnp.float64)

    rc_pos = rc_a > 0.0
    rc_safe = jnp.where(rc_pos, rc_a, 1.0)
    scl_factor = jnp.exp(icp_lg)
    use_log = (rc_a > scl_factor) & (om > _OCNMASK_LOG_THRESH)

    flashes_log = jnp.exp(slp_lg * jnp.log(rc_safe) + icp_lg)
    flashes_lin = slp * rc_a + icp
    flashes = jnp.where(rc_pos, jnp.where(use_log, flashes_log, flashes_lin), 0.0)

    col_no = flashes * area * om * (float(molsncg) + float(molsnic) * ic) / 3600.0
    return jnp.maximum(col_no, 0.0)


def distribute_ltng_vertically(
    column_ltng_no: jax.Array,
    prsfc: jax.Array,
    vglvs: jax.Array,
    *,
    vgtop: float = 5000.0,
) -> jax.Array:
    """Distribute 2D column lightning NO across ``nz`` vertical layers via CMAQ bimodal Gaussian.

    Matches ``LTNG_DEFN.F`` L715-770 exactly.

    Args:
        column_ltng_no: Column-total lightning NO emission rate, shape ``(ny, nx)``
            (or arbitrary ``(...)``) ``[mol s^-1]``.
        prsfc: Surface pressure (``METCRO2D: PRSFC``), shape matching
            ``column_ltng_no`` ``[Pa]``.
        vglvs: Vertical coordinate full-level sigma/hybrid interface values
            ``VGLVLS``, shape ``(nz + 1,)`` ``[dimensionless]`` decreasing from
            ``1.0`` at the surface to ``0.0`` at model top.
        vgtop: Model-top pressure ``VGTOP`` ``[Pa]`` (default ``5000.0``).

    Returns:
        3D layer-resolved lightning NO emission rate, shape ``(nz, *column_ltng_no.shape)``
        ``[mol s^-1]``, satisfying ``sum_k vdemis_lt[k] == column_ltng_no`` wherever
        ``column_ltng_no > 0``.
    """
    col_no = jnp.asarray(column_ltng_no, dtype=jnp.float64)
    psfc = jnp.asarray(prsfc, dtype=jnp.float64)
    vg = jnp.asarray(vglvs, dtype=jnp.float64)
    ptop = float(vgtop)

    # Broadcast vglvs (nz,) against trailing spatial dimensions of psfc
    expand_axes = (slice(None),) + (None,) * psfc.ndim
    vg_bot = vg[:-1][expand_axes]
    vg_top = vg[1:][expand_axes]
    dp_col = (psfc - ptop)[None, ...]

    bottom = (vg_bot * dp_col + ptop) * _CONVPA  # [hPa]
    top = (vg_top * dp_col + ptop) * _CONVPA  # [hPa]

    # Mode 1: WMU = 350 hPa, WSIGMA = 200 hPa, SFACTOR1 = 0.95
    inv_s1 = 1.0 / (_WSIGMA * _SQRT2)
    bot_f1 = 0.5 * (1.0 + jax_erf((bottom - _WMU) * inv_s1))
    top_f1 = 0.5 * (1.0 + jax_erf((top - _WMU) * inv_s1))

    # Mode 2: W2MU = 600 hPa, W2SIGMA = 50 hPa, SFACTOR2 = 0.12
    inv_s2 = 1.0 / (_W2SIGMA * _SQRT2)
    bot_f2 = 0.5 * (1.0 + jax_erf((bottom - _W2MU) * inv_s2))
    top_f2 = 0.5 * (1.0 + jax_erf((top - _W2MU) * inv_s2))

    weight = (bot_f1 - top_f1) * _SFACTOR1 + (bot_f2 - top_f2) * _SFACTOR2
    sum_frac = jnp.sum(weight, axis=0, keepdims=True)
    sum_safe = jnp.where(sum_frac > 0.0, sum_frac, 1.0)
    norm_weight = jnp.where(sum_frac > 0.0, weight / sum_safe, 0.0)

    active = col_no > 0.0
    col_pos = jnp.where(active, col_no, 0.0)
    return norm_weight * col_pos[None, ...]


def compute_ltng_no(
    ltng_strikes: jax.Array | None,
    ocean_mask: jax.Array,
    iccg: jax.Array,
    prsfc: jax.Array,
    vglvs: jax.Array,
    *,
    vgtop: float = 5000.0,
    cell_area_km2: float | jax.Array = 144.0,
    molsncg: float = DEFAULT_MOLSNCG,
    molsnic: float = DEFAULT_MOLSNIC,
    use_ltng_data: bool = True,
    rc: jax.Array | None = None,
    slope: jax.Array | None = None,
    intercept: jax.Array | None = None,
    slope_lg: jax.Array | None = None,
    intercept_lg: jax.Array | None = None,
) -> jax.Array:
    """Compute 3D CMAQ v6.0 lightning NO emission rates ``VDEMIS_LT``.

    Args:
        ltng_strikes: Hourly strike density ``LNT`` / ``WLNsfl``, shape ``(ny, nx)``
            ``[flashes km^-2 hr^-1]`` (required when ``use_ltng_data=True``).
        ocean_mask: Offshore reduction factor ``OCNMASK``, shape ``(ny, nx)``
            ``[dimensionless]``.
        iccg: Seasonal IC/CG ratio, shape ``(ny, nx)`` ``[dimensionless]``.
        prsfc: Surface pressure ``PRSFC``, shape ``(ny, nx)`` ``[Pa]``.
        vglvs: Vertical coordinate full levels ``VGLVLS``, shape ``(nz + 1,)``
            ``[dimensionless]``.
        vgtop: Model-top pressure ``VGTOP`` ``[Pa]``.
        cell_area_km2: Horizontal cell area ``XCELL * YCELL * 1e-6`` ``[km^2]``.
        molsncg: Moles NO per CG flash ``[mol flash^-1]`` (default 350.0).
        molsnic: Moles NO per IC flash ``[mol flash^-1]`` (default 350.0).
        use_ltng_data: ``True`` for observed strike data (``LNO_OPTION=1``),
            ``False`` for parameterized ``RC`` regression.
        rc, slope, intercept, slope_lg, intercept_lg: Required when
            ``use_ltng_data=False``, each of shape ``(ny, nx)``.

    Returns:
        3D lightning NO emission rate ``VDEMIS_LT``, shape ``(nz, ny, nx)`` ``[mol s^-1]``.
    """
    if use_ltng_data:
        if ltng_strikes is None:
            raise ValueError("ltng_strikes must be provided when use_ltng_data=True.")
        col_no = compute_ltng_column_no_from_strikes(
            ltng_strikes,
            ocean_mask,
            iccg,
            cell_area_km2=cell_area_km2,
            molsncg=molsncg,
            molsnic=molsnic,
        )
    else:
        if any(x is None for x in (rc, slope, intercept, slope_lg, intercept_lg)):
            raise ValueError(
                "rc, slope, intercept, slope_lg, and intercept_lg are required when use_ltng_data=False."
            )
        col_no = compute_ltng_column_no_from_rc(
            rc,  # type: ignore[arg-type]
            ocean_mask,
            iccg,
            slope,  # type: ignore[arg-type]
            intercept,  # type: ignore[arg-type]
            slope_lg,  # type: ignore[arg-type]
            intercept_lg,  # type: ignore[arg-type]
            cell_area_km2=cell_area_km2,
            molsncg=molsncg,
            molsnic=molsnic,
        )

    return distribute_ltng_vertically(col_no, prsfc, vglvs, vgtop=vgtop)


def ltng_mol_s_to_ppmv_s(
    vdemis_lt: jax.Array,
    airdens: jax.Array,
    dx_m: float,
    dy_m: float,
    dz_m: jax.Array,
) -> jax.Array:
    """Convert 3D lightning NO emissions from ``[mol s^-1]`` to ``[ppmV s^-1]``.

    Args:
        vdemis_lt: 3D lightning NO emission rate, shape ``(nz, ny, nx)`` ``[mol s^-1]``.
        airdens: 3D air mass density, shape ``(nz, ny, nx)`` ``[kg m^-3]``.
        dx_m: Grid spacing in x ``[m]``.
        dy_m: Grid spacing in y ``[m]``.
        dz_m: Layer geometric thicknesses, shape ``(nz, ny, nx)`` ``[m]``.

    Returns:
        3D lightning NO mixing-ratio tendency, shape ``(nz, ny, nx)`` ``[ppmV s^-1]``.
    """
    v_mol = jnp.asarray(vdemis_lt, dtype=jnp.float64)
    rho = jnp.asarray(airdens, dtype=jnp.float64)
    dz = jnp.asarray(dz_m, dtype=jnp.float64)
    vol = float(dx_m) * float(dy_m) * dz  # [m^3]
    mol_air_per_m3 = rho / _MWAIR_KG_MOL  # [mol m^-3]
    return (v_mol / (vol * mol_air_per_m3)) * 1.0e6
