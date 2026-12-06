"""CMAQ v6.0 upper-troposphere/stratosphere Potential Vorticity O3 scaling (`PVO3`).

Faithful `float64`, `jax.jit`-able, `jax.vmap`-able, and 1st/2nd-order
AD-differentiable port of:
- ``external/CMAQ/CCTM/src/pv_o3/pvo3.F`` (Mathur et al., CMAQ v6.0)

In CMAQ ``sciproc.F`` (lines 313-320), ``PVO3`` runs immediately after gas
chemistry (``CHEM``) and before aerosol microphysics (``AERO``) when
``CTM_PVO3 = Y``, overwriting ``O3`` in layers with ``PRES < 11000.0 Pa``
(~110 hPa) using a latitude-, pressure-, and season-dependent PV-to-O3
relationship.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

# Exact CMAQ v6.0 pvo3.F & const_mod.f90 constants (PI = 3.14159265)
_PI180: float = 3.14159265 / 180.0
_PA_PER_ATM: float = 101325.0
PPVT_PA: float = 11000.0  # Pressure threshold [Pa] below which PV scaling applies
_P_REF_PA: float = 5856.0  # Reference pressure (~58.56 hPa) [Pa]

_AX: float = 203.53
_BX: float = -13.622
_CX: float = 5.4157e-1
_DX: float = -9.4264e-3
_EX: float = 7.299e-5
_FX: float = -2.0214e-7

_AY: float = -2.1902e-2
_BY: float = 4.5507e-4
_CY: float = -2.4557e-6


def pvo3_season_factor(jdate: int) -> float:
    """Compute CMAQ ``pvo3.F`` seasonal modulation factor ``GC`` from ``YYYYDDD``.

    Matches ``pvo3.F`` lines 159-168 identically (including ``MOD(YEAR, 4) == 0``
    leap-year check).

    Args:
        jdate: Julian date integer ``YYYYDDD`` (e.g., ``2022182`` for 2022-07-01).

    Returns:
        Dimensionless seasonal factor ``gc`` ``[dimensionless]``.
    """
    jd_int = int(jdate)
    year = int(float(jd_int) / 1000.0)
    jday = jd_int - year * 1000
    mfrc = float(jday) / (366.0 if (year % 4) == 0 else 365.0)
    return 1.0 + 0.22 * math.sin(_PI180 * 12.0 * (mfrc * 30.0 + 2.0))


def pvo3_target_o3(
    pres_pa: jax.Array,
    pv: jax.Array,
    lat: jax.Array,
    gc: jax.Array | float,
) -> jax.Array:
    """Compute CMAQ ``pvo3.F`` target stratospheric O3 mixing ratio ``[ppmV]``.

    Args:
        pres_pa: Air pressure, shape ``(nz, ny, nx)`` ``[Pa]``.
        pv: Potential vorticity from ``MET_CRO_3D`` (``PV``), shape
            ``(nz, ny, nx)`` ``[PVU = 1e-6 K m^2 kg^-1 s^-1]``.
        lat: Grid-cell latitude from ``GRID_CRO_2D`` (``LAT``), shape
            ``(ny, nx)`` ``[deg]``.
        gc: Seasonal modulation factor from :func:`pvo3_season_factor`,
            shape ``()`` ``[dimensionless]``.

    Returns:
        Target PV-scaled O3 mixing ratio ``o3_pv``, shape ``(nz, ny, nx)``
        ``[ppmV]`` (unmasked; callers apply ``pres_pa < PPVT_PA``).
    """
    p_pa = jnp.asarray(pres_pa, dtype=jnp.float64)
    pv_arr = jnp.asarray(pv, dtype=jnp.float64)
    lat_abs = jnp.abs(jnp.asarray(lat, dtype=jnp.float64))
    gc_arr = jnp.asarray(gc, dtype=jnp.float64)

    cstarz = _AX + lat_abs * (
        _BX + lat_abs * (_CX + lat_abs * (_DX + lat_abs * (_EX + lat_abs * _FX)))
    )
    cxx = _AY + lat_abs * (_BY + lat_abs * _CY)

    # Broadcast (ny, nx) -> (1, ny, nx) across vertical layers
    fc = cstarz[None, :, :] + (p_pa - _P_REF_PA) * cxx[None, :, :]
    cstar = jnp.maximum(30.0, jnp.abs(fc * gc_arr))
    return 0.001 * cstar * jnp.abs(pv_arr)


def pvo3_step(
    conc: jax.Array,
    pres: jax.Array,
    pv: jax.Array,
    lat: jax.Array,
    gc: jax.Array | float,
    *,
    o3_idx: int,
    pres_in_atm: bool = True,
) -> jax.Array:
    """Apply CMAQ v6.0 ``PVO3`` stratospheric O3 scaling to 3D gas concentrations.

    Overwrites ``conc[k, j, i, o3_idx]`` with ``0.001 * CSTAR * |PV|`` strictly
    where ``pres_pa[k, j, i] < 11000.0 Pa``; all lower layers
    (``pres_pa >= 11000.0 Pa``) and all non-``O3`` species are preserved
    bit-for-bit.

    Args:
        conc: 3D gas-phase mixing ratios, shape ``(nz, ny, nx, n_spc)`` ``[ppmV]``.
        pres: 3D air pressure, shape ``(nz, ny, nx)``, in ``[atm]`` when
            ``pres_in_atm=True`` (matching ``Met3D.pres``) or ``[Pa]`` when
            ``pres_in_atm=False``.
        pv: 3D potential vorticity, shape ``(nz, ny, nx)`` ``[PVU]``.
        lat: 2D grid-cell latitude, shape ``(ny, nx)`` ``[deg]``.
        gc: Seasonal modulation factor from :func:`pvo3_season_factor`,
            shape ``()`` ``[dimensionless]``.
        o3_idx: Static species index of ``O3`` in axis ``-1`` of ``conc``.
        pres_in_atm: If ``True`` (default), multiply ``pres`` by ``101325.0``
            to convert ``[atm] -> [Pa]``.

    Returns:
        Updated gas concentrations, shape ``(nz, ny, nx, n_spc)`` ``[ppmV]``.
    """
    c_arr = jnp.asarray(conc, dtype=jnp.float64)
    p_pa = (
        jnp.asarray(pres, dtype=jnp.float64) * _PA_PER_ATM
        if pres_in_atm
        else jnp.asarray(pres, dtype=jnp.float64)
    )
    o3_target = pvo3_target_o3(p_pa, pv, lat, gc)
    o3_old = c_arr[:, :, :, o3_idx]
    o3_new = jnp.where(p_pa < PPVT_PA, o3_target, o3_old)
    return c_arr.at[:, :, :, o3_idx].set(o3_new)
