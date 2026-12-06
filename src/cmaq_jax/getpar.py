"""Differentiable CMAQ modal aerosol parameter calculation (``GETPAR`` + ``CALCMOMENTS``).

Ports CMAQ v6.0 ``AERO_DATA.F`` (``extract_aero`` / ``calcmoments``) and
``getpar.f`` (``GETPAR``) to float64 JAX with smooth AD-safe floors so
``jax.grad`` remains finite even when a mode has zero or near-zero mass,
number, or surface area.

All routines support either a single grid cell (no leading batch dims) or
arbitrary leading spatial/batch dimensions ``(...,)`` (e.g., ``(nz, ny, nx)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from .aero_data import (
    DENSMIN,
    F6PI,
    MAX_L2SG,
    MIN_L2SG,
    MIN_M2CONC,
    MIN_M3CONC,
    MIN_NUMCONC,
    PI,
    AeroState,
    AeroTable,
)

_ONE3: float = 1.0 / 3.0
_TWO3: float = 2.0 / 3.0
_PI6: float = PI / 6.0


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "dg",
        "lnsg",
        "sigma_g",
        "m0",
        "m2",
        "m3",
        "srf",
        "vol",
        "mass",
        "dens",
        "de_wet",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class AeroModalParams:
    """Diagnosed lognormal modal parameters from ``getpar`` for all 3 modes.

    Attributes:
        dg: Number-distribution geometric mean diameter, shape ``(..., 3)`` ``[m]``.
        lnsg: Natural log of geometric standard deviation ``ln(sigma_g)``,
            shape ``(..., 3)`` ``[dimensionless]``.
        sigma_g: Geometric standard deviation ``exp(lnsg)``,
            shape ``(..., 3)`` ``[dimensionless]``, bounded in ``[1.05, 2.5001]``.
        m0: Lower-bounded 0th moment (number concentration constrained so
            ``dg <= 100 um``), shape ``(..., 3)`` ``[# m^-3]``.
        m2: Adjusted 2nd moment (wet when ``wet=True``, dry when ``wet=False``),
            shape ``(..., 3)`` ``[m^2 m^-3]``.
        m3: 3rd moment ``(6/pi) * vol``, shape ``(..., 3)`` ``[m^3 m^-3]``.
        srf: Modal surface area ``pi * m2``, shape ``(..., 3)`` ``[m^2 m^-3]``.
        vol: Modal physical volume ``(pi/6) * m3``, shape ``(..., 3)`` ``[m^3 m^-3]``.
        mass: Total active modal mass (excluding tracers, and excluding water when
            ``wet=False``), shape ``(..., 3)`` ``[ug m^-3]``.
        dens: Modal average particle density (floored at ``1000 kg m^-3``),
            shape ``(..., 3)`` ``[kg m^-3]``.
        de_wet: Effective diameter ``dg * exp(1.5 * lnsg^2)`` (Eq. 3 of Pleim et al.
            1995, used in ``HETCHEM``), shape ``(..., 3)`` ``[m]``.
    """

    dg: jax.Array
    lnsg: jax.Array
    sigma_g: jax.Array
    m0: jax.Array
    m2: jax.Array
    m3: jax.Array
    srf: jax.Array
    vol: jax.Array
    mass: jax.Array
    dens: jax.Array
    de_wet: jax.Array


def sanitize_aero_mass(
    table: AeroTable,
    mass: jax.Array,
    *,
    minchk: bool = True,
) -> jax.Array:
    """Apply CMAQ ``extract_aero`` species availability mask and minimum floor.

    Args:
        table: Static ``AeroTable``.
        mass: Raw speciated aerosol mass, shape ``(..., n_aerospc, 3)`` ``[ug m^-3]``.
        minchk: If ``True`` (CMAQ default), floor active species at ``table.min_conc``
            (``1e-23 ug m^-3``); otherwise floor at ``0.0`` for active species.

    Returns:
        Masked speciated mass, shape ``(..., n_aerospc, 3)`` ``[ug m^-3]``.
    """
    mass_f64 = jnp.asarray(mass, dtype=jnp.float64)
    present = table.mode_present
    if minchk:
        floored = jnp.maximum(mass_f64, table.min_conc)
    else:
        floored = jnp.maximum(mass_f64, 0.0)
    return jnp.where(present, floored, 0.0)


def calc_dry_wet_moments(
    table: AeroTable,
    state: AeroState,
    *,
    minchk: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute dry and wet 2nd/3rd moments matching CMAQ ``extract_aero`` + ``calcmoments``.

    Converts dry surface area ``state.srf`` ``[m^2 m^-3]`` to dry 2nd moment
    ``M2_dry = srf / pi`` and scales it to wet 2nd moment via constant-``sigma_g``
    hygroscopic growth: ``M2_wet = M2_dry * (M3_wet / M3_dry)^(2/3)``.

    Args:
        table: Static ``AeroTable``.
        state: Prognostic ``AeroState`` with ``mass: (..., n_aerospc, 3) [ug m^-3]``,
            ``num: (..., 3) [# m^-3]``, ``srf: (..., 3) [m^2 m^-3]``.
        minchk: If ``True``, enforce CMAQ ``conmin`` floors on species mass, ``M0``,
            and ``M2_dry`` (matching ``extract_aero(conc, .true.)``).

    Returns:
        Tuple ``(m0, m2_dry, m3_dry, m2_wet, m3_wet)``, each of shape ``(..., 3)``:
        - ``m0``: 0th moment ``[# m^-3]`` (guarded ``>= MIN_NUMCONC``).
        - ``m2_dry``: dry 2nd moment ``[m^2 m^-3]`` (guarded ``>= MIN_M2CONC``).
        - ``m3_dry``: dry 3rd moment ``[m^3 m^-3]`` (guarded ``>= MIN_M3CONC``).
        - ``m2_wet``: wet 2nd moment ``[m^2 m^-3]`` (guarded ``>= MIN_M2CONC``).
        - ``m3_wet``: wet 3rd moment ``[m^3 m^-3]`` (guarded ``>= MIN_M3CONC``).
    """
    mass_clean = sanitize_aero_mass(table, state.mass, minchk=minchk)
    m3_fac = table.m3_factor[:, None]  # (n_aerospc, 1)

    dry_sum_m3 = jnp.sum(jnp.where(table.dry_mass_mask, mass_clean * m3_fac, 0.0), axis=-2)
    wet_sum_m3 = jnp.sum(jnp.where(table.wet_mass_mask, mass_clean * m3_fac, 0.0), axis=-2)

    m3_dry = jnp.maximum(dry_sum_m3, MIN_M3CONC)
    m3_wet = jnp.maximum(wet_sum_m3, MIN_M3CONC)

    # Guard M0 and M2_dry strictly positive so log() and **(2/3) never hit NaN in jax.grad.
    m0 = jnp.maximum(jnp.asarray(state.num, dtype=jnp.float64), MIN_NUMCONC)
    m2_dry_raw = jnp.asarray(state.srf, dtype=jnp.float64) / PI
    m2_dry = jnp.maximum(m2_dry_raw, MIN_M2CONC)

    # Match CMAQ calcmoments(.true.) (AERO_DATA.F L1735):
    #   m2_wet = initialM2 * (wetsumM3 / initialM3)**(2/3)
    # where initialM3 = max(drysumM3, min_m3conc) and wetsumM3 is unclamped.
    # Floor at 1e-300 (far below conmin*m3_factor ~ 1e-35) so jax.grad never hits
    # log(0) even when minchk=False and all masses are exact 0.0.
    wet_sum_safe = jnp.maximum(wet_sum_m3, 1.0e-300)
    log_ratio = jnp.log(wet_sum_safe) - jnp.log(m3_dry)
    m2_wet = jnp.maximum(m2_dry * jnp.exp(_TWO3 * log_ratio), 1.0e-300)

    return m0, m2_dry, m3_dry, m2_wet, m3_wet


def getpar(
    table: AeroTable,
    state: AeroState,
    *,
    wet: bool = True,
    fixed_sg: bool = False,
    lnsg_fixed: jax.Array | None = None,
    minchk: bool = True,
) -> AeroModalParams:
    """Differentiable CMAQ ``GETPAR`` modal size-distribution diagnosis.

    Follows CMAQ ``extract_aero`` -> ``calcmoments`` -> ``getpar(fixed_sg)``:
    1. Computes dry and wet 3rd moments and wet 2nd moment from ``state``.
    2. Selects wet (``wet=True``) or dry (``wet=False``) active mass, ``M3``, and ``M2``.
    3. Computes modal average density ``dens = max(1e-9 * (6/pi) * mass / M3, 1000)``.
    4. Solves ``ln^2(sigma_g) = (1/3) ln(M0) + (2/3) ln(M3) - ln(M2)``, clipped to
       ``[ln^2(1.05), ln^2(2.5001)]``, and adjusts ``M2 = exp(xfsum - l2sg)``
       (or preserves ``lnsg_fixed`` when ``fixed_sg=True``).
    5. Applies CMAQ's ``D_g <= 100 um`` lower bound on ``M0`` and computes
       ``D_g = (M3 / (M0 * exp(4.5 * l2sg)))^(1/3)`` via log-exp form for smooth AD.

    Args:
        table: Static ``AeroTable`` for the aerosol mechanism.
        state: Prognostic ``AeroState``:
            - ``mass``: ``(..., n_aerospc, 3)`` ``[ug m^-3]``
            - ``num``:  ``(..., 3)`` ``[# m^-3]``
            - ``srf``:  ``(..., 3)`` ``[m^2 m^-3]`` (dry surface area ``pi * M2_dry``)
        wet: If ``True`` (default, matching ``HETCHEM_EXTRACT_AERO``), diagnose wet
            aerosol parameters including ``AH2O`` and ``AORGH2O``. If ``False``,
            diagnose dry parameters excluding ``no_m2wet`` species.
        fixed_sg: If ``True``, keep ``lnsg = lnsg_fixed`` and recompute ``M2``
            accordingly; if ``False`` (CMAQ default ``FIXED_sg = .FALSE.``), diagnose
            ``lnsg`` from ``(M0, M2, M3)`` and clamp within ``[1.05, 2.5001]``.
        lnsg_fixed: Required when ``fixed_sg=True``; shape ``(..., 3)`` ``[dimensionless]``.
        minchk: If ``True`` (default), enforce CMAQ ``conmin`` floors on species mass.

    Returns:
        ``AeroModalParams`` PyTree with all modal fields of shape ``(..., 3)``.
    """
    mass_clean = sanitize_aero_mass(table, state.mass, minchk=minchk)
    m0_in, m2_dry, m3_dry, m2_wet, m3_wet = calc_dry_wet_moments(
        table, state, minchk=minchk
    )

    if wet:
        active_mask = table.wet_mass_mask
        m3 = m3_wet
        m2_in = m2_wet
    else:
        active_mask = table.dry_mass_mask
        m3 = m3_dry
        m2_in = m2_dry

    # Modal total mass [ug m^-3] and average density [kg m^-3]
    mode_mass = jnp.sum(jnp.where(active_mask, mass_clean, 0.0), axis=-2)
    dens_raw = 1.0e-9 * F6PI * mode_mass / m3
    dens = jnp.maximum(dens_raw, DENSMIN)

    # Geometric standard deviation ln^2(sigma_g) = (1/3) ln(M0) + (2/3) ln(M3) - ln(M2)
    log_m0 = jnp.log(m0_in)
    log_m3 = jnp.log(m3)
    xfsum = _ONE3 * log_m0 + _TWO3 * log_m3

    if fixed_sg:
        if lnsg_fixed is None:
            raise ValueError("lnsg_fixed must be provided when fixed_sg=True")
        lnsg_in = jnp.asarray(lnsg_fixed, dtype=jnp.float64)
        l2sg = lnsg_in * lnsg_in
        # Match CMAQ getpar.f (squares input aeromode_lnsg without clamping) while
        # avoiding sqrt(0) gradient singularity via jnp.abs (grad(abs)(0) == 0).
        lnsg = jnp.abs(lnsg_in)
    else:
        lxfm2_in = jnp.log(m2_in)
        l2sg = jnp.clip(xfsum - lxfm2_in, MIN_L2SG, MAX_L2SG)
        lnsg = jnp.sqrt(l2sg)  # strictly > 0 since MIN_L2SG = ln(1.05)^2 > 0

    # Adjusted M2 [m^2 m^-3] and sigma_g
    m2_out = jnp.exp(xfsum - l2sg)
    sigma_g = jnp.exp(lnsg)

    es36 = jnp.exp(4.5 * l2sg)

    # Lower-bound on number concentration constraining mean diameter D_g <= 100 um
    # (getpar.f L176-177: moment0 = max(moment0, moment3 / (1e-12 * es36)))
    m0_min_diam = m3 / (1.0e-12 * es36)
    m0_out = jnp.maximum(m0_in, m0_min_diam)

    # Log-exp form of (M3 / (M0 * es36))**(1/3): algebraically identical and AD-safe
    dg = jnp.exp(_ONE3 * (log_m3 - jnp.log(m0_out) - 4.5 * l2sg))

    srf_out = PI * m2_out
    vol_out = _PI6 * m3
    de_wet = dg * jnp.exp(1.5 * l2sg)

    return AeroModalParams(
        dg=dg,
        lnsg=lnsg,
        sigma_g=sigma_g,
        m0=m0_out,
        m2=m2_out,
        m3=m3,
        srf=srf_out,
        vol=vol_out,
        mass=mode_mass,
        dens=dens,
        de_wet=de_wet,
    )
