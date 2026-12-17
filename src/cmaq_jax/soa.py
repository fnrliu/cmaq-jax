"""Differentiable, GPU-vectorizable CMAQ v6.0 secondary organic aerosol module (``ORGAER``).

Ports CMAQ v6.0 ``ORG_DEFN.F`` (formerly ``SOA_DEFN.F``) to float64 JAX,
compatible with :class:`cmaq_jax.aero_data.AeroTable`,
:class:`cmaq_jax.aero_data.AeroState`, and
:class:`cmaq_jax.getpar.AeroModalParams`.

Physics ported verbatim from CMAQ v6.0 ``ORG_DEFN.F``:
1. **AERO7 / CB6r5 organic species mapping** (all 87 ``oa_list`` entries mapped
   dynamically against ``AeroTable``, ``GC_*.nml``, and ``NR_*.nml``; 33 active
   OA species for ``cb6r5_ae7_aq``: 8 non-volatile including ``APOC``,
   ``APNCOM``, ``AISO3``, ``AOLGA``, ``AOLGB``, ``AORGC``, ``AMTHYD``, ``AGLY``,
   and 25 semivolatile species).
2. **Temperature-dependent effective saturation concentration** ``C*(T)`` via
   Clausius–Clapeyron (Sheehan & Bowman 2001, Eq. 6) and reactive organic gas
   (ROG) reaction-counter yields (including direct non-volatile products when
   ``nonvol & alpha > 0``).
3. **1D Absorptive Partitioning** (Pankow 1994; Schell et al. 2001; Pye 2011)
   for total organic aerosol moles ``N`` ``[umol m^-3]`` using a branchless
   bracketed Newton–Raphson / RTSAFE solver with geometric-mean bisection
   fallback and an exact recursive 1D Implicit Function Theorem ``@jax.custom_jvp``
   (zero unrolled solver iterations across 1st- and 2nd-order AD).
4. **Modal condensation / evaporation redistribution** across Aitken (``I``) and
   Accumulation (``J``) modes using Binkowski & Shankar (1995) ``HCOND3``
   3rd-moment growth fractions ``GR3FRAC`` (condensation) and initial modal mass
   fractions ``Phi`` (evaporation).
5. **Hydrophilic organic aerosol water uptake** (``AORGH2O``, Petters &
   Kreidenweis 2007; Pye et al. 2017) onto accumulation-mode organic matter
   including the ``APOC``/``APNCOM`` hygroscopicity parameterization and Kelvin
   water activity ``activityw``.
6. **Constant-``sigma_g`` wet 2nd-moment update**, post-``ORGAER`` wet
   ``GETPAR``, and ``UPDATE_AERO`` drying back to dry surface area
   ``srf = pi * M2_dry``.

All routines are branchless, ``jax.jit`` + ``jax.vmap`` compatible over
arbitrary leading batch/spatial dimensions ``(...,)`` (including 3D
``(nz, ny, nx)`` grids), and use double-``jnp.where`` guards at all floors,
divisions, logs, and exponentials so ``jax.grad`` never leaks ``NaN`` or
zero-tie subgradients.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

from .aero_data import (
    AEROLIST_META,
    CONMIN,
    DEFAULT_AE_NML_PATH,
    DENSMIN,
    F6PI,
    IACC,
    IAIT,
    ICOR,
    MAX_L2SG,
    MIN_L2SG,
    MIN_M2CONC,
    MIN_M3CONC,
    MIN_NUMCONC,
    N_MODE,
    PI,
    AeroState,
    AeroTable,
)
from .getpar import AeroModalParams
from .volinorg import hcond3

# ---------------------------------------------------------------------------
# Physical & CMAQ ORGAER constants (const_mod.f90, AEROMET_DATA.F, ORG_DEFN.F)
# ---------------------------------------------------------------------------
AVO: float = 6.02214076e23  # [molec mol^-1]
KBOLTZ: float = 1.380649e-23  # [J K^-1]
RGASUNIV: float = AVO * KBOLTZ  # [J mol^-1 K^-1]
RGAS1: float = 1.0 / RGASUNIV  # [mol K J^-1]
STDATMPA: float = 101325.0  # [Pa]
PREFM1: float = 1.0 / STDATMPA  # [Pa^-1]
TREF: float = 298.0  # [K] reference temperature for C*
TREFM1: float = 1.0 / TREF  # [K^-1]
CONVFAC_298: float = STDATMPA * RGAS1 * TREFM1  # [mol m^-3] P/(R*T) at 1 atm, 298 K
MWAIR: float = 28.9628  # [g mol^-1]
INV_MWAIR: float = 1.0e3 / MWAIR  # [mol kg^-1] (CMAQ const_mod.f90: 1e3 / MWAIR)

DIFFORG: float = 9.36e-6  # [m^2 s^-1] representative organic vapor diffusivity
ALPHORG: float = 1.0  # [1] organic accommodation coefficient
THRESHMIN: float = 1.0e-19  # [umol m^-3] partitioning threshold floor (ORG_DEFN.F L1018)
MIN_GASCONC: float = 1.0e-30  # [ug m^-3] / [ppmV] floor (AEROMET_DATA.F L36)
RH_ORG_MAX: float = 0.95  # [1] RH cap for organic water uptake (ORG_DEFN.F L1591)
KAPPA_MIN: float = 1.0e-6  # [1] minimum aggregate kappa for AORGH2O (ORG_DEFN.F L1593)
# Physical POA OM/OC bounds matching Simon & Bhave (2012) / CMAQ PNCOM_LOSS:
# lower bound 1.0 (pure carbon, APNCOM = 0), upper bound 11/3 (fully functionalized POA).
POA_OM_OC_MIN: float = 1.0
POA_OM_OC_MAX: float = 11.0 / 3.0

# Kelvin water activity constants (ORG_DEFN.F L2566-2568)
SURFTENS_WATER: float = 0.072  # [J m^-2]
MWT_WATER_KG: float = 0.018  # [kg mol^-1]
DENS_WATER: float = 1000.0  # [kg m^-3]

_ONE3: float = 1.0 / 3.0
_TWO3: float = 2.0 / 3.0
_PI6: float = PI / 6.0
_RTSAFE_MAX_ITER: int = 64

_CMAQ_MECH_DIR = Path(DEFAULT_AE_NML_PATH).parent
DEFAULT_GC_NML_PATH = _CMAQ_MECH_DIR / "GC_cb6r5_ae7_aq.nml"
DEFAULT_NR_NML_PATH = _CMAQ_MECH_DIR / "NR_cb6r5_ae7_aq.nml"


# ---------------------------------------------------------------------------
# Static CMAQ v6.0 OA species table (exact match to ORG_DEFN.F L109-202)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OaSpeciesMeta:
    """Static metadata for one organic aerosol species from CMAQ v6.0 ``ORG_DEFN.F``."""

    name: str  # Aerosol bulk name (e.g., 'AMT1', 'APOC')
    gas_name: str  # Condensable vapor name ('' if nonvolatile)
    ctr_name: str  # Reaction counter name in GC namelist ('' if direct)
    alpha: float  # Mass-based stoichiometric yield [ug m^-3 / ug m^-3]
    cstar: float  # Effective saturation concentration at 298 K [ug m^-3]
    enth: float  # Enthalpy of vaporization [J mol^-1]
    otoc: float  # O:C atomic ratio [1]
    om_to_oc: float  # OM:OC mass ratio [1]
    primary: bool  # Primary organic aerosol flag
    anthro: bool  # Anthropogenic flag
    biog: bool  # Biogenic flag
    nonvol: bool  # Nonvolatile flag


OA_LIST_META: tuple[OaSpeciesMeta, ...] = (
    OaSpeciesMeta("AALK1", "SVALK1", "ALKRXN", 0.0334, 0.1472, 53.0e3, 0.315, 1.56, False, True, False, False),
    OaSpeciesMeta("AALK2", "SVALK2", "ALKRXN", 0.2164, 51.8775, 53.0e3, 0.203, 1.42, False, True, False, False),
    OaSpeciesMeta("AXYL1", "SVXYL1", "XYLNRXN", 0.0310, 1.3140, 32.0e3, 1.002, 2.42, False, True, False, False),
    OaSpeciesMeta("AXYL2", "SVXYL2", "XYLNRXN", 0.0900, 34.4830, 32.0e3, 0.611, 1.93, False, True, False, False),
    OaSpeciesMeta("ATOL1", "SVTOL1", "TOLNRXN", 0.0580, 2.3260, 18.0e3, 0.875, 2.26, False, True, False, False),
    OaSpeciesMeta("ATOL2", "SVTOL2", "TOLNRXN", 0.1130, 21.2770, 18.0e3, 0.523, 1.82, False, True, False, False),
    OaSpeciesMeta("ABNZ1", "SVBNZ1", "BNZNRXN", 0.0720, 0.3020, 18.0e3, 1.211, 2.68, False, True, False, False),
    OaSpeciesMeta("ABNZ2", "SVBNZ2", "BNZNRXN", 0.8880, 111.1100, 18.0e3, 0.851, 2.23, False, True, False, False),
    OaSpeciesMeta("APAH1", "SVPAH1", "PAHNRXN", 0.2100, 1.6598, 18.0e3, 0.371, 1.63, False, True, False, False),
    OaSpeciesMeta("APAH2", "SVPAH2", "PAHNRXN", 1.0700, 264.6675, 18.0e3, 0.259, 1.49, False, True, False, False),
    OaSpeciesMeta("ATRP1", "SVTRP1", "TRPRXN", 0.1393, 14.7920, 40.0e3, 0.539, 1.84, False, False, True, False),
    OaSpeciesMeta("ATRP2", "SVTRP2", "TRPRXN", 0.4542, 133.7297, 40.0e3, 0.531, 1.83, False, False, True, False),
    OaSpeciesMeta("AMT1", "SVMT1", "TRPRXN", 0.040, 0.010, 102.0e3, 0.400, 1.67, False, False, True, False),
    OaSpeciesMeta("AMT2", "SVMT2", "TRPRXN", 0.032, 0.100, 91.0e3, 0.400, 1.67, False, False, True, False),
    OaSpeciesMeta("AMT3", "SVMT3", "TRPRXN", 0.032, 1.000, 80.0e3, 0.444, 1.72, False, False, True, False),
    OaSpeciesMeta("AMT4", "SVMT4", "TRPRXN", 0.103, 10.000, 69.0e3, 0.300, 1.53, False, False, True, False),
    OaSpeciesMeta("AMT5", "SVMT5", "TRPRXN", 0.143, 100.000, 58.0e3, 0.333, 1.57, False, False, True, False),
    OaSpeciesMeta("AMT6", "SVMT6", "TRPRXN", 0.285, 1000.000, 47.0e3, 0.200, 1.40, False, False, True, False),
    OaSpeciesMeta("AMT7", "SVMT7", "TRPRXN", 0.160, 10000.000, 36.0e3, 0.222, 1.43, False, False, True, False),
    OaSpeciesMeta("AHOM", "VHOM", "", 0.0, 6.3e-3, 130.0e3, 0.700, 2.08, False, False, True, False),
    OaSpeciesMeta("AELHOM", "VELHOM", "", 0.0, 1.0e-5, 160.0e3, 0.400, 1.67, False, False, True, False),
    OaSpeciesMeta("AMTNO3", "MTNO3", "", 0.0, 12.0, 40.0e3, 0.587, 1.90, False, False, True, False),
    OaSpeciesMeta("AISOPNN", "ISOPNN", "", 0.0, 8.9, 40.0e3, 2.107, 3.80, False, False, True, False),
    OaSpeciesMeta("AMTHYD", "", "", 0.0, 1.0e-10, 1.0, 0.299, 1.54, False, False, True, True),
    OaSpeciesMeta("AIETET", "", "", 0.0, 1.0e-10, 1.0, 0.883, 2.27, False, False, True, True),
    OaSpeciesMeta("AIEOS", "", "", 0.0, 1.0e-10, 1.0, 1.947, 3.60, False, False, True, True),
    OaSpeciesMeta("ADIM", "", "", 0.0, 1.0e-10, 1.0, 0.723, 2.07, False, False, True, True),
    OaSpeciesMeta("AIMGA", "", "", 0.0, 1.0e-10, 1.0, 1.067, 2.50, False, False, True, True),
    OaSpeciesMeta("AIMOS", "", "", 0.0, 1.0e-10, 1.0, 2.403, 4.17, False, False, True, True),
    OaSpeciesMeta("AISO3NOS", "", "", 0.0, 1.0e-10, 1.0, 0.8, 2.27, False, False, True, True),
    OaSpeciesMeta("AISO3OS", "", "", 0.0, 1.0e-10, 1.0, 1.4, 3.60, False, False, True, True),
    OaSpeciesMeta("AISO1", "SVISO1", "ISOPRXN", 0.2320, 116.0100, 40.0e3, 0.827, 2.20, False, False, True, False),
    OaSpeciesMeta("AISO2", "SVISO2", "ISOPRXN", 0.0288, 0.6170, 40.0e3, 0.851, 2.23, False, False, True, False),
    OaSpeciesMeta("AISO3", "", "", 0.0, 1.0e-10, 1.0, 1.307, 2.80, False, False, True, True),
    OaSpeciesMeta("ASQT", "SVSQT", "SESQRXN", 1.5370, 24.9840, 40.0e3, 0.283, 1.52, False, False, True, False),
    OaSpeciesMeta("AGLY", "", "", 0.0, 1.0e-10, 1.0, 0.771, 2.13, False, False, False, True),
    OaSpeciesMeta("AORGC", "", "", 0.0, 1.0e-10, 1.0, 0.667, 2.00, False, False, False, True),
    OaSpeciesMeta("AXYL3", "", "XYLHRXN", 0.3600, 1.0e-10, 1.0, 0.907, 2.30, False, True, False, True),
    OaSpeciesMeta("ATOL3", "", "TOLHRXN", 0.3000, 1.0e-10, 1.0, 1.227, 2.70, False, True, False, True),
    OaSpeciesMeta("ABNZ3", "", "BNZHRXN", 0.3700, 1.0e-10, 1.0, 1.467, 3.00, False, True, False, True),
    OaSpeciesMeta("APAH3", "", "PAHHRXN", 0.7300, 1.0e-10, 1.0, 0.483, 1.77, False, True, False, True),
    OaSpeciesMeta("APOC", "", "", 0.0, 1.0e-10, 1.0, 0.000, 1.00, True, True, False, True),
    OaSpeciesMeta("APNCOM", "", "", 0.0, 1.0e-10, 1.0, -1.0, -1.0, True, True, False, True),
    OaSpeciesMeta("APCSO", "LVPCSOG", "PCSOARXN", 1.0, 1.0e-5, 40.0e3, 0.667, 2.00, False, True, False, False),
    OaSpeciesMeta("ALVPO1", "VLVPO1", "", 0.0, 1.0e-1, 96.0e3, 0.185, 1.39, True, True, False, False),
    OaSpeciesMeta("ASVPO1", "VSVPO1", "", 0.0, 1.0e0, 85.0e3, 0.123, 1.32, True, True, False, False),
    OaSpeciesMeta("ASVPO2", "VSVPO2", "", 0.0, 1.0e1, 74.0e3, 0.073, 1.26, True, True, False, False),
    OaSpeciesMeta("ASVPO3", "VSVPO3", "", 0.0, 1.0e2, 63.0e3, 0.032, 1.21, True, True, False, False),
    OaSpeciesMeta("AIVPO1", "VIVPO1", "", 0.0, 1.0e3, 52.0e3, 0.000, 1.17, True, True, False, False),
    OaSpeciesMeta("ALVOO1", "VLVOO1", "", 0.0, 1.0e-2, 107.0e3, 0.886, 2.27, False, True, False, False),
    OaSpeciesMeta("ALVOO2", "VLVOO2", "", 0.0, 1.0e-1, 96.0e3, 0.711, 2.06, False, True, False, False),
    OaSpeciesMeta("ASVOO1", "VSVOO1", "", 0.0, 1.0e0, 85.0e3, 0.567, 1.88, False, True, False, False),
    OaSpeciesMeta("ASVOO2", "VSVOO2", "", 0.0, 1.0e1, 74.0e3, 0.447, 1.73, False, True, False, False),
    OaSpeciesMeta("ASVOO3", "VSVOO3", "", 0.0, 1.0e2, 63.0e3, 0.345, 1.60, False, True, False, False),
    OaSpeciesMeta("AAVB1", "SVAVB1", "", 0.0, 0.010, 18.0e3, 1.227, 2.70, False, True, False, False),
    OaSpeciesMeta("AAVB2", "SVAVB2", "", 0.0, 1.000, 18.0e3, 0.947, 2.35, False, True, False, False),
    OaSpeciesMeta("AAVB3", "SVAVB3", "", 0.0, 10.000, 18.0e3, 0.803, 2.17, False, True, False, False),
    OaSpeciesMeta("AAVB4", "SVAVB4", "", 0.0, 100.000, 18.0e3, 0.659, 1.99, False, True, False, False),
    OaSpeciesMeta("AOLGA", "", "", 0.0, 1.0e-10, 1.0, 1.067, 2.50, False, True, False, True),
    OaSpeciesMeta("AOLGB", "", "", 0.0, 1.0e-10, 1.0, 0.747, 2.10, False, False, True, True),
    OaSpeciesMeta("AOP3", "VOP3", "", 0.0, 1.0e1, 81.0e3, 0.600, 1.92, False, True, False, False),
    OaSpeciesMeta("ASOAT", "", "", 0.0, 1.0e-10, 1.0, 0.857, 2.31, False, True, False, True),
    OaSpeciesMeta("AROCN2ALK", "VROCN2ALK", "", 0.0, 1.0e-2, 104.0e3, 0.000, 1.39, True, True, False, False),
    OaSpeciesMeta("AROCN1ALK", "VROCN1ALK", "", 0.0, 1.0e-1, 96.0e3, 0.000, 1.32, True, True, False, False),
    OaSpeciesMeta("AROCP0ALK", "VROCP0ALK", "", 0.0, 1.0e0, 85.0e3, 0.000, 1.17, True, True, False, False),
    OaSpeciesMeta("AROCP1ALK", "VROCP1ALK", "", 0.0, 1.0e1, 81.0e3, 0.000, 1.17, True, True, False, False),
    OaSpeciesMeta("AROCP2ALK", "VROCP2ALK", "", 0.0, 1.0e2, 77.0e3, 0.000, 1.17, True, True, False, False),
    OaSpeciesMeta("AROCP3ALK", "VROCP3ALK", "", 0.0, 1.0e3, 73.0e3, 0.000, 1.17, True, True, False, False),
    OaSpeciesMeta("AROCN2OXY2", "VROCN2OXY2", "", 0.0, 1.0e-2, 93.0e3, 0.200, 1.42, False, True, False, False),
    OaSpeciesMeta("AROCN2OXY4", "VROCN2OXY4", "", 0.0, 1.0e-2, 93.0e3, 0.400, 1.67, False, True, False, False),
    OaSpeciesMeta("AROCN2OXY8", "VROCN2OXY8", "", 0.0, 1.0e-2, 93.0e3, 0.800, 2.17, False, True, False, False),
    OaSpeciesMeta("AROCN1OXY1", "VROCN1OXY1", "", 0.0, 1.0e-1, 89.0e3, 0.100, 1.29, False, True, False, False),
    OaSpeciesMeta("AROCN1OXY3", "VROCN1OXY3", "", 0.0, 1.0e-1, 89.0e3, 0.300, 1.54, False, True, False, False),
    OaSpeciesMeta("AROCN1OXY6", "VROCN1OXY6", "", 0.0, 1.0e-1, 89.0e3, 0.600, 1.92, False, True, False, False),
    OaSpeciesMeta("AROCP0OXY2", "VROCP0OXY2", "", 0.0, 1.0e0, 85.0e3, 0.200, 1.42, False, True, False, False),
    OaSpeciesMeta("AROCP0OXY4", "VROCP0OXY4", "", 0.0, 1.0e0, 85.0e3, 0.400, 1.67, False, True, False, False),
    OaSpeciesMeta("AROCP1OXY1", "VROCP1OXY1", "", 0.0, 1.0e1, 81.0e3, 0.100, 1.29, False, True, False, False),
    OaSpeciesMeta("AROCP1OXY3", "VROCP1OXY3", "", 0.0, 1.0e1, 81.0e3, 0.300, 1.54, False, True, False, False),
    OaSpeciesMeta("AROCP2OXY2", "VROCP2OXY2", "", 0.0, 1.0e2, 77.0e3, 0.200, 1.42, False, True, False, False),
    OaSpeciesMeta("AROCP3OXY2", "VROCP3OXY2", "", 0.0, 1.0e3, 73.0e3, 0.200, 1.42, False, True, False, False),
    OaSpeciesMeta("ABENAPY", "BENAPY", "", 0.0, 0.0396, 105.0e3, 0.000, 1.00, False, True, False, False),
    OaSpeciesMeta("AISO4", "", "", 0.0, 1.0e-10, 1.0, 1.2, 2.80, False, False, True, True),
    OaSpeciesMeta("AISO5", "", "", 0.0, 1.0e-10, 1.0, 1.0, 2.50, False, False, True, True),
    OaSpeciesMeta("ATRPN", "VTRPN", "", 0.0, 1410.0, 89.1e3, 0.400, 1.79, False, False, True, False),
    OaSpeciesMeta("AHONIT", "VHONIT", "", 0.0, 0.0413, 121.0e3, 0.700, 2.21, False, False, True, False),
    OaSpeciesMeta("AGLYOLIG", "", "", 0.0, 1.0e-10, 1.0, 0.771, 2.13, False, False, False, True),
    OaSpeciesMeta("AMTN1", "VMTN1", "", 0.0, 1.0e-1, 85.0e3, 1.0, 2.43, False, False, True, False),
)


# ---------------------------------------------------------------------------
# AD-safe double-where numerical primitives (zero NaN / tie-subgradient leaks)
# ---------------------------------------------------------------------------
def _safe_clip(x: jax.Array, lo: float, hi: float) -> jax.Array:
    """Clamp ``x`` to ``[lo, hi]`` with exact zero gradient outside ``[lo, hi]``.

    Args:
        x: Input array, shape ``(...,)`` ``[any]``.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        Clamped array, shape ``(...,)`` ``[same as x]``.
    """
    x_lo = jnp.where(x >= lo, x, lo)
    return jnp.where(x_lo <= hi, x_lo, hi)


def _clip_nonneg(x: jax.Array) -> jax.Array:
    """Clamp ``x`` to ``[0, +inf)`` avoiding ``jnp.maximum`` tie subgradient at ``0``."""
    return jnp.where(x >= 0.0, x, 0.0)


def _safe_floor(x: jax.Array, floor: float | jax.Array) -> jax.Array:
    """AD-safe ``max(x, floor)`` without tie subgradient leakage."""
    return jnp.where(x >= floor, x, floor)


def _safe_div(
    num: jax.Array,
    den: jax.Array,
    *,
    floor: float = 1.0e-300,
    fallback: float | jax.Array = 0.0,
) -> jax.Array:
    """AD-safe division ``num / den`` returning ``fallback`` where ``|den| <= floor``."""
    ok = jnp.abs(den) > floor
    safe_den = jnp.where(ok, den, 1.0)
    return jnp.where(ok, num / safe_den, fallback)


def _safe_sqrt(x: jax.Array) -> jax.Array:
    """AD-safe ``sqrt(max(x, 0))`` with exact ``0`` gradient for ``x <= 0``."""
    pos = x > 0.0
    safe_x = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.sqrt(safe_x), 0.0)


def _safe_log(x: jax.Array, floor: float = 1.0e-300) -> jax.Array:
    """AD-safe ``log(max(x, floor))`` (never evaluates ``log`` on ``<= floor``)."""
    pos = x > floor
    safe_x = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.log(safe_x), float(np.log(floor)))


def _safe_exp(z: jax.Array, lo: float = -300.0, hi: float = 300.0) -> jax.Array:
    """AD-safe ``exp(clip(z, lo, hi))`` preventing float64 overflow/underflow NaNs."""
    return jnp.exp(_safe_clip(z, lo, hi))


def _safe_pow23_ratio(num: jax.Array, den: jax.Array, floor: float = 1.0e-300) -> jax.Array:
    """AD-safe ``(max(num, floor) / max(den, floor))**(2/3)`` via log-exp form."""
    return jnp.exp(_TWO3 * (_safe_log(num, floor) - _safe_log(den, floor)))


# ---------------------------------------------------------------------------
# PyTree containers
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "oa_aero_idx",
        "sv_oa_idx",
        "sv_aero_idx",
        "cstar_298",
        "enth",
        "alpha",
        "op_mw",
        "op_mwinv",
        "og_mw",
        "rog_mw",
        "rog_ppm2ug",
        "is_nonvol",
        "is_tracer",
        "has_vapor",
        "has_ctr",
        "nonvol_aero_mask",
        "nonvol_prod_mask",
        "sv_mode_present",
        "sv_is_nontracer",
        "sv_cstar_298",
        "sv_enth",
        "sv_alpha",
        "sv_mw",
        "sv_mwinv",
        "sv_og_mw",
    ],
    meta_fields=[
        "oa_names",
        "gas_names",
        "ctr_names",
        "sv_names",
        "n_oa",
        "n_oa_nontracers",
        "n_svol",
        "n_svol_nontracers",
    ],
)
@dataclass(frozen=True)
class SoaTable:
    """Immutable JAX PyTree holding static OA partitioning tables for a mechanism.

    Matches the exact ordering and properties built by CMAQ v6.0
    ``ORG_DEFN.F`` ``map_oa()``.

    Attributes:
        oa_names: Bulk aerosol names of active OA species, length ``n_oa``.
        gas_names: Condensable organic vapor names (``''`` if nonvolatile), length ``n_oa``.
        ctr_names: ROG reaction counter names (``''`` if none), length ``n_oa``.
        sv_names: Bulk aerosol names of semivolatile OA species, length ``n_svol``.
        n_oa: Total active OA species (33 for CB6r5-AE7).
        n_oa_nontracers: Non-tracer OA species count (33 for CB6r5-AE7).
        n_svol: Total semivolatile OA species (25 for CB6r5-AE7).
        n_svol_nontracers: Non-tracer semivolatile OA species count (25 for CB6r5-AE7).
        oa_aero_idx: Index into ``AeroTable.species`` for each OA species, shape ``(n_oa,)``.
        sv_oa_idx: Index into ``0..n_oa-1`` for each semivolatile species, shape ``(n_svol,)``.
        sv_aero_idx: Index into ``AeroTable.species`` for each semivolatile, shape ``(n_svol,)``.
        cstar_298: Saturation concentrations at ``298 K``, shape ``(n_oa,)`` ``[ug m^-3]``.
        enth: Vaporization enthalpies, shape ``(n_oa,)`` ``[J mol^-1]``.
        alpha: Mass-based stoichiometric yields, shape ``(n_oa,)`` ``[1]``.
        op_mw: Particle-phase molecular weights, shape ``(n_oa,)`` ``[g mol^-1]``.
        op_mwinv: Reciprocal particle-phase molecular weights, shape ``(n_oa,)`` ``[mol g^-1]``.
        og_mw: Vapor-phase molecular weights, shape ``(n_oa,)`` ``[g mol^-1]``.
        rog_mw: Counter species molecular weights, shape ``(n_oa,)`` ``[g mol^-1]``.
        rog_ppm2ug: Reference conversion ``rog_mw * CONVFAC_298``, shape ``(n_oa,)``
            ``[ug m^-3 ppmV^-1]`` at ``298 K, 1 atm``.
        is_nonvol: Nonvolatile OA flags, shape ``(n_oa,)`` ``[bool]``.
        is_tracer: Tracer OA flags, shape ``(n_oa,)`` ``[bool]``.
        has_vapor: True when OA species has a mapped vapor, shape ``(n_oa,)`` ``[bool]``.
        has_ctr: True when OA species has a mapped ROG counter, shape ``(n_oa,)`` ``[bool]``.
        nonvol_aero_mask: Mask over ``AeroTable.species`` identifying non-tracer
            nonvolatile OA (``lnonvol_oa``), shape ``(n_aerospc,)`` ``[bool]``.
        nonvol_prod_mask: Mask over ``n_oa`` identifying non-tracer nonvolatile
            species with ``alpha > 0``, shape ``(n_oa,)`` ``[bool]``.
        sv_mode_present: Active ``(Aitken, Accum)`` mode flags for each SVOC,
            shape ``(n_svol, 2)`` ``[bool]``.
        sv_is_nontracer: Non-tracer flag for each SVOC, shape ``(n_svol,)`` ``[bool]``.
        sv_cstar_298: Semivolatile ``C*(298 K)``, shape ``(n_svol,)`` ``[ug m^-3]``.
        sv_enth: Semivolatile vaporization enthalpy, shape ``(n_svol,)`` ``[J mol^-1]``.
        sv_alpha: Semivolatile mass yield, shape ``(n_svol,)`` ``[1]``.
        sv_mw: Semivolatile particle MW, shape ``(n_svol,)`` ``[g mol^-1]``.
        sv_mwinv: Semivolatile reciprocal particle MW, shape ``(n_svol,)`` ``[mol g^-1]``.
        sv_og_mw: Semivolatile vapor MW, shape ``(n_svol,)`` ``[g mol^-1]``.
    """

    oa_names: tuple[str, ...]
    gas_names: tuple[str, ...]
    ctr_names: tuple[str, ...]
    sv_names: tuple[str, ...]
    n_oa: int
    n_oa_nontracers: int
    n_svol: int
    n_svol_nontracers: int

    oa_aero_idx: jax.Array
    sv_oa_idx: jax.Array
    sv_aero_idx: jax.Array
    cstar_298: jax.Array
    enth: jax.Array
    alpha: jax.Array
    op_mw: jax.Array
    op_mwinv: jax.Array
    og_mw: jax.Array
    rog_mw: jax.Array
    rog_ppm2ug: jax.Array
    is_nonvol: jax.Array
    is_tracer: jax.Array
    has_vapor: jax.Array
    has_ctr: jax.Array
    nonvol_aero_mask: jax.Array
    nonvol_prod_mask: jax.Array
    sv_mode_present: jax.Array
    sv_is_nontracer: jax.Array
    sv_cstar_298: jax.Array
    sv_enth: jax.Array
    sv_alpha: jax.Array
    sv_mw: jax.Array
    sv_mwinv: jax.Array
    sv_og_mw: jax.Array

    @property
    def oa_index(self) -> dict[str, int]:
        """Mapping from uppercase OA aerosol bulk name to 0-based OA index."""
        return {name: i for i, name in enumerate(self.oa_names)}

    @property
    def gas_index(self) -> dict[str, int]:
        """Mapping from uppercase vapor species name to 0-based OA index."""
        return {name: i for i, name in enumerate(self.gas_names) if name}

    def vapors_from_dict(
        self,
        vapor_ugm3: Mapping[str, float],
        batch_shape: tuple[int, ...] = (),
        *,
        floor: float = 0.0,
    ) -> jax.Array:
        """Build ``og_conc`` array ``(*batch_shape, n_oa) [ug m^-3]`` from vapor names.

        Args:
            vapor_ugm3: Mapping from vapor name (e.g. ``'SVMT1'``, ``'VLVPO1'``)
                to mass concentration ``[ug m^-3]``.
            batch_shape: Leading batch/spatial dimensions (default ``()``).
            floor: Default concentration for mapped vapors not in ``vapor_ugm3``
                ``[ug m^-3]`` (nonvolatile entries remain ``0.0``).

        Returns:
            Array ``og_conc`` of shape ``(*batch_shape, n_oa)`` ``[ug m^-3]``.
        """
        has_vap = np.asarray(self.has_vapor, dtype=bool)
        arr = np.where(has_vap, float(floor), 0.0).astype(np.float64)
        lookup = self.gas_index
        for raw_name, val in vapor_ugm3.items():
            key = raw_name.strip().upper()
            if key not in lookup:
                raise KeyError(f"Unknown OA vapor species {raw_name!r}")
            arr[lookup[key]] = float(val)
        return jnp.broadcast_to(jnp.asarray(arr, dtype=jnp.float64), (*batch_shape, self.n_oa)).copy()

    def counters_from_dict(
        self,
        ctr_ppm: Mapping[str, float],
        batch_shape: tuple[int, ...] = (),
    ) -> jax.Array:
        """Build ``rog_dconc`` array ``(*batch_shape, n_oa) [ppmV]`` from counter names.

        A counter shared by multiple OA species (e.g., ``TRPRXN`` shared by
        ``AMT1``–``AMT6``, ``ISOPRXN`` shared by ``AISO1``–``AISO2``) is
        broadcast to every OA entry referencing that counter, matching CMAQ
        ``extract_soa()``.

        Args:
            ctr_ppm: Mapping from counter name (e.g. ``'TRPRXN'``, ``'ISOPRXN'``,
                ``'SESQRXN'``, ``'PCSOARXN'``) to reacted increment ``[ppmV]``.
            batch_shape: Leading batch/spatial dimensions (default ``()``).

        Returns:
            Array ``rog_dconc`` of shape ``(*batch_shape, n_oa)`` ``[ppmV]``.
        """
        arr = np.zeros(self.n_oa, dtype=np.float64)
        known_ctrs = {c for c in self.ctr_names if c}
        for raw_name, val in ctr_ppm.items():
            key = raw_name.strip().upper()
            if key not in known_ctrs:
                raise KeyError(f"Unknown OA reaction counter {raw_name!r}")
            for i, cname in enumerate(self.ctr_names):
                if cname == key:
                    arr[i] = float(val)
        return jnp.broadcast_to(jnp.asarray(arr, dtype=jnp.float64), (*batch_shape, self.n_oa)).copy()

    def vapors_from_ppm(
        self,
        og_ppm: jax.Array,
        airdens: jax.Array,
        *,
        apply_floor: bool = False,
    ) -> jax.Array:
        """Convert organic vapor mixing ratios ``[ppmV]`` to ``[ug m^-3]`` (``extract_soa``).

        Args:
            og_ppm: Organic vapor mixing ratios, shape ``(..., n_oa)`` ``[ppmV]``.
            airdens: Dry air density, shape ``(...,)`` ``[kg m^-3]``.
            apply_floor: If ``True``, floor active vapors at ``MIN_GASCONC = 1e-30``.

        Returns:
            Organic vapor mass concentrations ``og_conc``, shape ``(..., n_oa)`` ``[ug m^-3]``.
        """
        gasconv = jnp.asarray(airdens, dtype=jnp.float64)[..., None] * INV_MWAIR
        raw = jnp.asarray(og_ppm, dtype=jnp.float64) * gasconv * self.og_mw
        if apply_floor:
            raw = _safe_floor(raw, MIN_GASCONC)
        return jnp.where(self.has_vapor, raw, 0.0)

    def vapors_to_ppm(
        self,
        og_conc: jax.Array,
        airdens: jax.Array,
        *,
        apply_floor: bool = False,
    ) -> jax.Array:
        """Convert organic vapor mass ``[ug m^-3]`` to ``[ppmV]`` (``update_orgvapor``).

        Args:
            og_conc: Organic vapor mass concentrations, shape ``(..., n_oa)`` ``[ug m^-3]``.
            airdens: Dry air density, shape ``(...,)`` ``[kg m^-3]``.
            apply_floor: If ``True``, floor active vapors at ``MIN_GASCONC = 1e-30``.

        Returns:
            Organic vapor mixing ratios, shape ``(..., n_oa)`` ``[ppmV]``.
        """
        gasconv = jnp.asarray(airdens, dtype=jnp.float64)[..., None] * INV_MWAIR
        raw = _safe_div(jnp.asarray(og_conc, dtype=jnp.float64), gasconv * self.og_mw)
        if apply_floor:
            raw = _safe_floor(raw, MIN_GASCONC)
        return jnp.where(self.has_vapor, raw, 0.0)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["aero", "og_conc", "orgmoles", "modal_wet"],
    meta_fields=[],
)
@dataclass(frozen=True)
class SoaResult:
    """Output PyTree returned by :func:`soa_step`.

    Attributes:
        aero: Updated prognostic ``AeroState`` with ``mass: (..., n_aerospc, 3) [ug m^-3]``,
            ``num: (..., 3) [# m^-3]``, and dry surface area ``srf: (..., 3) [m^2 m^-3]``
            (matching CMAQ ``UPDATE_AERO``).
        og_conc: Updated condensable organic vapor concentrations,
            shape ``(..., n_oa)`` ``[ug m^-3]``.
        orgmoles: Equilibrium total organic aerosol moles ``N*`` solved by the
            1D absorptive partitioning equation (``0.0`` when below threshold),
            shape ``(...,)`` ``[umol m^-3]``.
        modal_wet: Post-``ORGAER`` wet modal size-distribution parameters from
            ``GETPAR(fixed_sg=False)``, all fields shape ``(..., 3)``.
    """

    aero: AeroState
    og_conc: jax.Array
    orgmoles: jax.Array
    modal_wet: AeroModalParams


# ---------------------------------------------------------------------------
# Namelist parser & SoaTable builder (matching ORG_DEFN.F map_oa)
# ---------------------------------------------------------------------------
_NML_MW_RE = re.compile(
    r"^\s*'([^']+)'\s*,\s*([+-]?\d+(?:\.\d*)?(?:[eEdD][+-]?\d+)?)"
)


def _parse_gas_mw_namelist(path: Path) -> dict[str, float]:
    """Parse species molecular weights ``[g mol^-1]`` from a CMAQ GC or NR namelist."""
    mws: dict[str, float] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("!"):
                continue
            m = _NML_MW_RE.match(stripped)
            if not m:
                continue
            name = m.group(1).strip().upper()
            mw = float(m.group(2).replace("D", "E").replace("d", "e"))
            mws[name] = mw
    return mws


def load_soa_table(
    aero_table: AeroTable,
    gc_nml_path: str | Path = DEFAULT_GC_NML_PATH,
    nr_nml_path: str | Path = DEFAULT_NR_NML_PATH,
) -> SoaTable:
    """Build an immutable :class:`SoaTable` matching CMAQ v6.0 ``ORG_DEFN.F`` ``map_oa``.

    Args:
        aero_table: Compiled :class:`AeroTable` for the aerosol mechanism.
        gc_nml_path: Path to CMAQ ``GC_*.nml`` gas-phase species namelist.
        nr_nml_path: Path to CMAQ ``NR_*.nml`` non-reactive species namelist.

    Returns:
        Compiled immutable :class:`SoaTable` PyTree in exact CMAQ ``oaspc`` order.
    """
    gc_mw = _parse_gas_mw_namelist(Path(gc_nml_path))
    nr_mw = _parse_gas_mw_namelist(Path(nr_nml_path))

    spc_idx = aero_table.species_index
    om_mask_np = np.asarray(aero_table.om_mask, dtype=bool)
    tracer_np = np.asarray(aero_table.is_tracer, dtype=bool)
    aero_mw_np = np.asarray(aero_table.mw, dtype=np.float64)
    present_np = np.asarray(aero_table.mode_present, dtype=bool)

    # Exact ORG_DEFN.F map_oa ordering: non-tracers first, then OA tracers at end.
    selected: list[tuple[OaSpeciesMeta, int, bool]] = []
    for meta in OA_LIST_META:
        iaer = spc_idx.get(meta.name.upper(), -1)
        if iaer >= 0 and om_mask_np[iaer] and not tracer_np[iaer]:
            selected.append((meta, iaer, False))

    n_oa_nontracers = len(selected)
    raw_om_by_name = {m.bulkname.upper(): m.is_om for m in AEROLIST_META}
    for meta in OA_LIST_META:
        key = meta.name.upper()
        iaer = spc_idx.get(key, -1)
        if iaer >= 0 and tracer_np[iaer] and raw_om_by_name.get(key, False):
            selected.append((meta, iaer, True))

    n_oa = len(selected)
    if n_oa == 0 or n_oa_nontracers == 0:
        raise ValueError("No non-tracer organic aerosol species found in AeroTable")

    oa_names: list[str] = []
    gas_names: list[str] = []
    ctr_names: list[str] = []
    oa_aero_idx = np.zeros(n_oa, dtype=np.int32)
    cstar_298 = np.zeros(n_oa, dtype=np.float64)
    enth = np.zeros(n_oa, dtype=np.float64)
    alpha = np.zeros(n_oa, dtype=np.float64)
    op_mw = np.full(n_oa, 200.0, dtype=np.float64)
    og_mw = np.full(n_oa, 200.0, dtype=np.float64)
    rog_mw = np.full(n_oa, 200.0, dtype=np.float64)
    is_nonvol = np.zeros(n_oa, dtype=bool)
    is_tracer = np.zeros(n_oa, dtype=bool)
    has_vapor = np.zeros(n_oa, dtype=bool)
    has_ctr = np.zeros(n_oa, dtype=bool)
    nonvol_aero_mask = np.zeros(aero_table.n_aerospc, dtype=bool)

    for i, (meta, iaer, trc) in enumerate(selected):
        oa_names.append(meta.name.upper())
        gname = meta.gas_name.strip().upper()
        cname = meta.ctr_name.strip().upper()
        gas_names.append(gname)
        ctr_names.append(cname)

        oa_aero_idx[i] = iaer
        cstar_298[i] = meta.cstar
        enth[i] = meta.enth
        alpha[i] = meta.alpha
        op_mw[i] = aero_mw_np[iaer]
        is_nonvol[i] = meta.nonvol
        is_tracer[i] = trc
        if meta.nonvol and not trc:
            nonvol_aero_mask[iaer] = True

        if cname:
            if cname not in gc_mw:
                raise ValueError(
                    f"SOA reaction counter {cname!r} required for {meta.name!r} "
                    f"not found in {gc_nml_path}"
                )
            rog_mw[i] = gc_mw[cname]
            has_ctr[i] = True

        if gname:
            # Match ORG_DEFN.F L427-437: check NR first, then GC (GC overrides if in both)
            found = False
            if gname in nr_mw:
                og_mw[i] = nr_mw[gname]
                found = True
            if gname in gc_mw:
                og_mw[i] = gc_mw[gname]
                found = True
            if not found:
                raise ValueError(
                    f"SOA vapor {gname!r} required for {meta.name!r} "
                    f"not found in {gc_nml_path} or {nr_nml_path}"
                )
            has_vapor[i] = True

    sv_indices = [i for i in range(n_oa) if not is_nonvol[i]]
    n_svol = len(sv_indices)
    sv_oa_idx = np.asarray(sv_indices, dtype=np.int32)
    sv_aero_idx = oa_aero_idx[sv_oa_idx]
    sv_names = tuple(oa_names[i] for i in sv_indices)
    sv_is_nontracer = ~is_tracer[sv_oa_idx]
    n_svol_nontracers = int(np.sum(sv_is_nontracer))
    sv_mode_present = present_np[sv_aero_idx, :2]  # (n_svol, 2) for (Aitken, Accum)
    nonvol_prod_mask = is_nonvol & (~is_tracer) & (alpha > 0.0)

    return SoaTable(
        oa_names=tuple(oa_names),
        gas_names=tuple(gas_names),
        ctr_names=tuple(ctr_names),
        sv_names=sv_names,
        n_oa=n_oa,
        n_oa_nontracers=n_oa_nontracers,
        n_svol=n_svol,
        n_svol_nontracers=n_svol_nontracers,
        oa_aero_idx=jnp.asarray(oa_aero_idx, dtype=jnp.int32),
        sv_oa_idx=jnp.asarray(sv_oa_idx, dtype=jnp.int32),
        sv_aero_idx=jnp.asarray(sv_aero_idx, dtype=jnp.int32),
        cstar_298=jnp.asarray(cstar_298, dtype=jnp.float64),
        enth=jnp.asarray(enth, dtype=jnp.float64),
        alpha=jnp.asarray(alpha, dtype=jnp.float64),
        op_mw=jnp.asarray(op_mw, dtype=jnp.float64),
        op_mwinv=jnp.asarray(1.0 / op_mw, dtype=jnp.float64),
        og_mw=jnp.asarray(og_mw, dtype=jnp.float64),
        rog_mw=jnp.asarray(rog_mw, dtype=jnp.float64),
        rog_ppm2ug=jnp.asarray(rog_mw * CONVFAC_298, dtype=jnp.float64),
        is_nonvol=jnp.asarray(is_nonvol, dtype=jnp.bool_),
        is_tracer=jnp.asarray(is_tracer, dtype=jnp.bool_),
        has_vapor=jnp.asarray(has_vapor, dtype=jnp.bool_),
        has_ctr=jnp.asarray(has_ctr, dtype=jnp.bool_),
        nonvol_aero_mask=jnp.asarray(nonvol_aero_mask, dtype=jnp.bool_),
        nonvol_prod_mask=jnp.asarray(nonvol_prod_mask, dtype=jnp.bool_),
        sv_mode_present=jnp.asarray(sv_mode_present, dtype=jnp.bool_),
        sv_is_nontracer=jnp.asarray(sv_is_nontracer, dtype=jnp.bool_),
        sv_cstar_298=jnp.asarray(cstar_298[sv_oa_idx], dtype=jnp.float64),
        sv_enth=jnp.asarray(enth[sv_oa_idx], dtype=jnp.float64),
        sv_alpha=jnp.asarray(alpha[sv_oa_idx], dtype=jnp.float64),
        sv_mw=jnp.asarray(op_mw[sv_oa_idx], dtype=jnp.float64),
        sv_mwinv=jnp.asarray(1.0 / op_mw[sv_oa_idx], dtype=jnp.float64),
        sv_og_mw=jnp.asarray(og_mw[sv_oa_idx], dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# Temperature-dependent C*, Kelvin activity, and 1D IFT partitioning solver
# ---------------------------------------------------------------------------
def calc_cstar(
    cstar_298: jax.Array,
    enth: jax.Array,
    temp: jax.Array,
) -> jax.Array:
    """Adjust effective saturation concentration ``C*`` to ambient temperature.

    Implements Sheehan & Bowman (2001) Eq. 6 (CMAQ ``ORG_DEFN.F`` L1294-1295):
    ``C*(T) = C*(298) * (298 / T) * exp((dH_vap / R) * (1/298 - 1/T))``.

    Args:
        cstar_298: Saturation concentrations at ``298 K``, shape ``(...,)`` ``[ug m^-3]``.
        enth: Vaporization enthalpies ``dH_vap``, shape ``(...,)`` ``[J mol^-1]``.
        temp: Ambient air temperature, shape ``(...,)`` ``[K]``.

    Returns:
        Temperature-adjusted ``C*(T)``, shape broadcast of inputs ``[ug m^-3]``.
    """
    t_safe = _safe_clip(jnp.asarray(temp, dtype=jnp.float64), 100.0, 500.0)
    tt1 = TREF / t_safe
    tt2 = TREFM1 - 1.0 / t_safe
    expo = enth * RGAS1 * tt2
    return cstar_298 * tt1 * _safe_exp(expo, lo=-300.0, hi=300.0)


def calc_activity_water(
    rh: jax.Array,
    temp: jax.Array,
    diam: jax.Array,
) -> jax.Array:
    """Kelvin-corrected water activity ``a_w`` (Petters & Kreidenweis 2007 Eq. 1).

    Ports CMAQ ``ORG_DEFN.F`` ``activityw`` (L2539-2574) in AD-safe form:
    ``a_w = RH * exp(-4 * sigma_w * M_w / (R * T * rho_w * D))``.

    Args:
        rh: Relative humidity (already capped at ``0.95``), shape ``(...,)`` ``[1]``.
        temp: Ambient air temperature, shape ``(...,)`` ``[K]``.
        diam: Volume-equivalent wet particle diameter, shape ``(...,)`` ``[m]``.

    Returns:
        Water activity ``a_w``, shape ``(...,)`` ``[1]`` in ``[0, 0.95]``.
    """
    t_safe = _safe_clip(jnp.asarray(temp, dtype=jnp.float64), 100.0, 500.0)
    partial_aw = (
        4.0 * SURFTENS_WATER * MWT_WATER_KG / (RGASUNIV * t_safe * DENS_WATER)
    )
    kelvin_arg = _safe_div(partial_aw, diam, floor=1.0e-300, fallback=300.0)
    return rh * _safe_exp(-kelvin_arg, lo=-300.0, hi=0.0)


def soa_residual(
    orgmoles: jax.Array,
    nonvol_mol: jax.Array,
    ctot_sv: jax.Array,
    cstar_sv: jax.Array,
    mw_sv: jax.Array,
) -> jax.Array:
    """Evaluate CMAQ 1D absorptive partitioning residual ``f(N)`` (``soaequation``).

    .. math::
        f(N) = \\sum_{i=1}^{n_{\\text{sv}}} \\frac{C_{\\text{tot},i}}{C^*_i + \\mathrm{MW}_i N}
               + \\frac{N_{\\text{nv}}}{N} - 1

    Args:
        orgmoles: Candidate total organic aerosol moles ``N > 0``, shape ``()`` ``[umol m^-3]``.
        nonvol_mol: Non-volatile OA moles ``N_nv >= 0``, shape ``()`` ``[umol m^-3]``.
        ctot_sv: Total (gas + aerosol + produced) SVOC mass, shape ``(n_sv,)`` ``[ug m^-3]``.
        cstar_sv: Effective saturation concentration ``C*(T)``, shape ``(n_sv,)`` ``[ug m^-3]``.
        mw_sv: Particle-phase SVOC molecular weights, shape ``(n_sv,)`` ``[g mol^-1]``.

    Returns:
        Dimensionless equilibrium residual ``f(N)``, shape ``()`` ``[1]``.
    """
    n_safe = _safe_floor(orgmoles, 1.0e-300)
    return jnp.sum(ctot_sv / (cstar_sv + mw_sv * n_safe)) + nonvol_mol / n_safe - 1.0


@jax.custom_jvp
def solve_orgmoles(
    nonvol_mol: jax.Array,
    ctot_sv: jax.Array,
    cstar_sv: jax.Array,
    mw_sv: jax.Array,
    nontracer_mask: jax.Array,
) -> jax.Array:
    """Solve 1D absorptive partitioning equation for total organic moles ``N*``.

    Solves the strictly decreasing, strictly convex equation (Pankow 1994;
    Schell et al. 2001; CMAQ ``ORG_DEFN.F`` ``soabisect``):

    .. math::
        f(N) = \\sum_{i \\in \\mathcal{S}} \\frac{C_{\\text{tot},i}}{C^*_i + \\mathrm{MW}_i N}
               + \\frac{N_{\\text{nv}}}{N} - 1 = 0

    using a 64-iteration branchless safeguarded Newton–Raphson (RTSAFE) solver
    combining monotone ``N``-space Newton (for ``f(N) > 0``, exploiting strict
    convexity ``f''(N) > 0``) and monotone reciprocal ``u = 1/N``-space Newton
    (for ``f(N) < 0``, exploiting strict concavity ``g''(u) <= 0``), with
    geometric/arithmetic bisection fallback. This achieves ``< 1e-14`` residual
    across ``N in [1e-24, 1e3] umol m^-3``, including wide-bracket
    ``N* ~= N_nv`` and near-threshold regimes.

    Differentiation uses an exact recursive 1D Implicit Function Theorem
    ``@jax.custom_jvp`` supporting arbitrary-order forward (`jvp`, `jvp(jvp)`),
    reverse (`grad`), and mixed 2nd-order (`jvp(grad)`, `grad(jvp)`) AD with
    zero unrolled solver iterations.

    Args:
        nonvol_mol: Non-volatile OA moles ``N_nv``, shape ``()`` ``[umol m^-3]``.
        ctot_sv: Total SVOC mass ``C_tot``, shape ``(n_svol,)`` ``[ug m^-3]``.
        cstar_sv: Effective saturation concentrations ``C*(T)``,
            shape ``(n_svol,)`` ``[ug m^-3]``.
        mw_sv: Particle-phase SVOC molecular weights ``MW``,
            shape ``(n_svol,)`` ``[g mol^-1]``.
        nontracer_mask: Boolean mask selecting non-tracer SVOCs participating in
            the absorbing phase, shape ``(n_svol,)`` ``[bool]``.

    Returns:
        Equilibrium total organic aerosol moles ``N*`` (``0.0`` when below the
        Schell partitioning threshold), shape ``()`` ``[umol m^-3]``.
    """
    n_star, _ = _solve_orgmoles_impl(nonvol_mol, ctot_sv, cstar_sv, mw_sv, nontracer_mask)
    return n_star


def _solve_orgmoles_impl(
    nonvol_mol: jax.Array,
    ctot_sv: jax.Array,
    cstar_sv: jax.Array,
    mw_sv: jax.Array,
    nontracer_mask: jax.Array,
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Shared primal implementation for ``solve_orgmoles`` forward and VJP."""
    nv_pos = _clip_nonneg(nonvol_mol)
    ctot_pos = jnp.where(nontracer_mask, _clip_nonneg(ctot_sv), 0.0)
    cstar_pos = _safe_floor(cstar_sv, 1.0e-300)
    mw_pos = _safe_floor(mw_sv, 1.0e-300)

    threshold = jnp.sum(ctot_pos / cstar_pos)
    sv_moles = jnp.sum(ctot_pos / mw_pos)

    active = (threshold > 1.0) | (nv_pos > THRESHMIN)
    need_solve = active & (sv_moles >= THRESHMIN)

    # Exact strictly-positive analytical lower bound when threshold > 1:
    # sum_i C_i / (C*_i + MW_i N) >= threshold / (1 + alpha_max * N) = 1
    # => N >= (threshold - 1) / max_i(MW_i / C*_i), where f(N_lo) >= 0 holds strictly.
    ratios = jnp.where(nontracer_mask, mw_pos / cstar_pos, 0.0)
    alpha_max = _safe_floor(jnp.max(ratios), 1.0e-300)
    th_excess = jnp.where(threshold > 1.0, threshold - 1.0, 0.0)
    lo_th = th_excess / alpha_max

    lo_cand = jnp.where(nv_pos >= lo_th, nv_pos, lo_th)
    lo_raw = _safe_floor(lo_cand, 1.0e-300)
    hi_cand = (nv_pos + sv_moles) * (1.0 + 1.0e-12)
    hi_raw = jnp.where(hi_cand > lo_raw * (1.0 + 1.0e-12), hi_cand, lo_raw * (1.0 + 1.0e-12))

    # Substitute well-conditioned dummy problem on inactive cells so the
    # fixed-count RTSAFE loop never touches zero/degenerate numbers.
    lo0 = jnp.where(need_solve, lo_raw, 1.0)
    hi0 = jnp.where(need_solve, hi_raw, 2.0)
    nv_s = jnp.where(need_solve, nv_pos, 0.5)
    ctot_s = jnp.where(need_solve, ctot_pos, 0.0)
    cstar_s = jnp.where(need_solve, cstar_pos, 1.0)
    mw_s = jnp.where(need_solve, mw_pos, 100.0)

    use_geom0 = hi0 > 2.0 * lo0
    n0 = jnp.where(
        use_geom0,
        jnp.exp(0.5 * (jnp.log(lo0) + jnp.log(hi0))),
        0.5 * (lo0 + hi0),
    )

    def _rtsafe_body(_i: int, carry: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        lo, hi, n = carry
        denom = cstar_s + mw_s * n
        inv_denom = 1.0 / denom
        nv_over_n = jnp.where(nv_s > 0.0, nv_s / n, 0.0)
        f_val = jnp.sum(ctot_s * inv_denom) + nv_over_n - 1.0
        # Scale-invariant positive slope s1 = -n * f'(n) > 0 (avoids n*n underflow).
        #   - When f(n) > 0 (n < N*): f is strictly convex => N-space Newton
        #       n_newt = n * (1 + f / s1) in (n, N*] converges quadratically from below.
        #   - When f(n) < 0 (n > N*): g(u)=f(1/u) is strictly concave => u=1/N Newton
        #       n_newt = n / (1 - f / s1) in [N*, n) converges quadratically from above
        #       (and hits N* = N_nv in 1 step when sum(C_tot/C*) << 1).
        s1 = jnp.sum((ctot_s * inv_denom) * ((n * mw_s) * inv_denom)) + nv_over_n

        # Monotone bracket contraction (f is strictly decreasing on (0, +inf))
        lo_new = jnp.where(f_val > 0.0, n, lo)
        hi_new = jnp.where(f_val < 0.0, n, hi)
        exact = f_val == 0.0
        lo_new = jnp.where(exact, n, lo_new)
        hi_new = jnp.where(exact, n, hi_new)

        s1_ok = s1 > 1.0e-300
        s1_safe = jnp.where(s1_ok, s1, 1.0)
        ratio = f_val / s1_safe
        n_newt_pos = n * (1.0 + ratio)  # f > 0 => ratio > 0 => n_newt > n
        u_denom = 1.0 - ratio  # f < 0 => ratio < 0 => u_denom > 1
        n_newt_neg = n / jnp.where(u_denom > 1.0, u_denom, 1.0)
        n_newt = jnp.where(f_val > 0.0, n_newt_pos, n_newt_neg)
        newt_ok = s1_ok & (n_newt > lo_new) & (n_newt < hi_new) & jnp.isfinite(n_newt)

        # Geometric-mean bisection when bracket spans >2x (rapidly crosses 20+ decades),
        # switching to arithmetic bisection once bracket is within 2x.
        use_geom = hi_new > 2.0 * lo_new
        n_bisect = jnp.where(
            use_geom,
            jnp.exp(0.5 * (jnp.log(lo_new) + jnp.log(hi_new))),
            0.5 * (lo_new + hi_new),
        )
        n_next = jnp.where(exact, n, jnp.where(newt_ok, n_newt, n_bisect))
        return lo_new, hi_new, n_next

    _, _, n_solved = jax.lax.fori_loop(0, _RTSAFE_MAX_ITER, _rtsafe_body, (lo0, hi0, n0))

    # Match ORG_DEFN.F L1388-1394:
    # - active & sv_moles < threshmin: orgmoles = nonvol_mol + 0.5 * sv_moles
    # - inactive: orgmoles = 0.0
    n_trivial = nv_pos + 0.5 * sv_moles
    n_star = jnp.where(active, jnp.where(need_solve, n_solved, n_trivial), 0.0)
    res = (n_star, nonvol_mol, ctot_sv, cstar_sv, mw_sv, nontracer_mask, active, need_solve)
    return n_star, res


@solve_orgmoles.defjvp
def _solve_orgmoles_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Exact recursive 1D Implicit Function Theorem JVP for ``solve_orgmoles``.

    Calling ``solve_orgmoles`` recursively on ``primals`` ensures 2nd- and
    higher-order AD differentiates ``N*`` analytically via the 1st-order IFT
    without tracing through the 64-iteration RTSAFE ``fori_loop``.
    """
    nonvol_mol, ctot_sv, cstar_sv, mw_sv, nontracer_mask = primals
    nv_dot, ctot_dot, cstar_dot, mw_dot, _ = tangents

    n_star = solve_orgmoles(nonvol_mol, ctot_sv, cstar_sv, mw_sv, nontracer_mask)

    nv_ok = nonvol_mol >= 0.0
    ctot_ok = nontracer_mask & (ctot_sv >= 0.0)
    cstar_ok = nontracer_mask & (cstar_sv >= 1.0e-300)
    mw_ok = nontracer_mask & (mw_sv >= 1.0e-300)

    nv_pos = jnp.where(nv_ok, nonvol_mol, 0.0)
    ctot_pos = jnp.where(ctot_ok, ctot_sv, 0.0)
    cstar_pos = jnp.where(cstar_ok, cstar_sv, 1.0)
    mw_pos = jnp.where(mw_ok, mw_sv, 1.0)

    # Active / nonlinear-solve regime masks (purely primal boolean predicates)
    threshold = jnp.sum(jnp.where(nontracer_mask, _clip_nonneg(ctot_sv) / _safe_floor(cstar_sv, 1.0e-300), 0.0))
    sv_moles = jnp.sum(jnp.where(nontracer_mask, _clip_nonneg(ctot_sv) / _safe_floor(mw_sv, 1.0e-300), 0.0))
    active = (threshold > 1.0) | (_clip_nonneg(nonvol_mol) > THRESHMIN)
    need_solve = active & (sv_moles >= THRESHMIN)

    # Scale-invariant slope s1 = -N* * f'(N*) = sum_i (N* * MW_i * C_tot,i / d_i^2) + N_nv / N*
    # Avoids 1 / (N*)^2 overflow/underflow across the full float64 range [1e-300, 1e300].
    n_safe = jnp.where(need_solve & (n_star > 1.0e-300), n_star, 1.0)
    denom = cstar_pos + mw_pos * n_safe
    inv_denom = jnp.where(need_solve & nontracer_mask, 1.0 / denom, 0.0)
    n_inv_d = n_safe * inv_denom
    nv_over_n = jnp.where(need_solve & (nv_pos > 0.0), nv_pos / n_safe, 0.0)

    s1 = jnp.sum((ctot_pos * inv_denom) * (mw_pos * n_inv_d)) + nv_over_n
    ift_valid = need_solve & (n_star > 1.0e-300) & (s1 > 1.0e-300)
    s1_safe = jnp.where(ift_valid, s1, 1.0)

    # Strictly linear tangent combinations in (nv_dot, ctot_dot, cstar_dot, mw_dot)
    nv_d = jnp.where(nv_ok, nv_dot, 0.0)
    ctot_d = jnp.where(ctot_ok, ctot_dot, 0.0)
    cstar_d = jnp.where(cstar_ok, cstar_dot, 0.0)
    mw_d = jnp.where(mw_ok, mw_dot, 0.0)

    # Exact IFT tangent (need_solve == True)
    num_ift = nv_d + jnp.sum(
        n_inv_d * ctot_d
        - (ctot_pos * inv_denom) * n_inv_d * cstar_d
        - ctot_pos * (n_inv_d * n_inv_d) * mw_d
    )
    n_dot_ift = jnp.where(ift_valid, num_ift / s1_safe, 0.0)

    # Trivial-branch tangent (active & ~need_solve: N* = N_nv + 0.5 * sum(C_tot / MW))
    trivial = active & (~need_solve)
    n_dot_triv = jnp.where(
        trivial,
        nv_d
        + 0.5 * jnp.sum(ctot_d / mw_pos - (ctot_pos / (mw_pos * mw_pos)) * mw_d),
        0.0,
    )

    n_dot = jnp.where(need_solve, n_dot_ift, n_dot_triv)
    return n_star, n_dot


# ---------------------------------------------------------------------------
# Local AD-safe (double-where, zero tie-subgradient) sanitize & GETPAR helpers
# ---------------------------------------------------------------------------
def _sanitize_aero_mass_ad(
    table: AeroTable,
    mass: jax.Array,
    *,
    minchk: bool,
) -> jax.Array:
    """Apply CMAQ ``extract_aero`` mask & floor without ``jnp.maximum`` tie subgradients.

    Args:
        table: Static :class:`AeroTable`.
        mass: Raw speciated aerosol mass, shape ``(..., n_aerospc, 3)`` ``[ug m^-3]``.
        minchk: Floor active species at ``table.min_conc`` if ``True``, else ``0.0``.

    Returns:
        Masked speciated mass, shape ``(..., n_aerospc, 3)`` ``[ug m^-3]``.
    """
    mass_f64 = jnp.asarray(mass, dtype=jnp.float64)
    floored = _safe_floor(mass_f64, table.min_conc) if minchk else _clip_nonneg(mass_f64)
    return jnp.where(table.mode_present, floored, 0.0)


def _initial_getpar_wet_ad(
    table: AeroTable,
    state: AeroState,
    *,
    minchk: bool,
) -> tuple[jax.Array, AeroModalParams]:
    """Double-``jnp.where`` port of ``extract_aero`` -> ``calcmoments(.true.)`` -> ``getpar(.false.)``.

    Avoids ``jnp.maximum`` / ``jnp.clip`` 0.5 tie-subgradient leaks at ``CONMIN``,
    ``MIN_NUMCONC``, ``MIN_M2CONC``, ``MIN_M3CONC``, ``DENSMIN``, and ``MIN_L2SG``/``MAX_L2SG``
    while producing identical forward values to :func:`cmaq_jax.getpar.getpar`.

    Args:
        table: Static :class:`AeroTable`.
        state: Single-cell :class:`AeroState` (dry ``srf``).
        minchk: Enforce CMAQ ``CONMIN`` floors on species mass.

    Returns:
        Tuple ``(mass_clean, modal_wet)`` where ``mass_clean`` has shape
        ``(n_aerospc, 3)`` ``[ug m^-3]`` and ``modal_wet`` is wet :class:`AeroModalParams`.
    """
    mass_clean = _sanitize_aero_mass_ad(table, state.mass, minchk=minchk)
    m3_fac = table.m3_factor[:, None]  # (n_aerospc, 1)

    dry_sum_m3 = jnp.sum(jnp.where(table.dry_mass_mask, mass_clean * m3_fac, 0.0), axis=-2)
    wet_sum_m3 = jnp.sum(jnp.where(table.wet_mass_mask, mass_clean * m3_fac, 0.0), axis=-2)

    m3_dry = _safe_floor(dry_sum_m3, MIN_M3CONC)
    m3_wet = _safe_floor(wet_sum_m3, MIN_M3CONC)
    m0_in = _safe_floor(jnp.asarray(state.num, dtype=jnp.float64), MIN_NUMCONC)
    m2_dry = _safe_floor(jnp.asarray(state.srf, dtype=jnp.float64) / PI, MIN_M2CONC)

    m2_wet = _safe_floor(m2_dry * _safe_pow23_ratio(wet_sum_m3, m3_dry, 1.0e-300), 1.0e-300)
    mode_mass_wet = jnp.sum(jnp.where(table.wet_mass_mask, mass_clean, 0.0), axis=-2)
    modal0 = _getpar_from_wet_moments(m0_in, m2_wet, m3_wet, mode_mass_wet)
    return mass_clean, modal0


def _getpar_from_wet_moments(
    m0_in: jax.Array,
    m2_wet_in: jax.Array,
    m3_wet_in: jax.Array,
    mode_mass_wet: jax.Array,
) -> AeroModalParams:
    """Compute wet ``AeroModalParams`` from ``(m0, m2_wet, m3_wet, mode_mass_wet)``.

    Matches CMAQ ``GETPAR(FIXED_sg=.FALSE.)`` (``getpar.f``) with double-``jnp.where``
    bounds for AD safety.

    Args:
        m0_in: Wet 0th moment, shape ``(3,)`` ``[# m^-3]``.
        m2_wet_in: Wet 2nd moment, shape ``(3,)`` ``[m^2 m^-3]``.
        m3_wet_in: Wet 3rd moment (floored ``>= MIN_M3CONC``), shape ``(3,)`` ``[m^3 m^-3]``.
        mode_mass_wet: Wet active modal mass, shape ``(3,)`` ``[ug m^-3]``.

    Returns:
        ``AeroModalParams`` with all fields of shape ``(3,)``.
    """
    m0_safe = _safe_floor(m0_in, MIN_NUMCONC)
    m3 = _safe_floor(m3_wet_in, MIN_M3CONC)
    m2_safe = _safe_floor(m2_wet_in, 1.0e-300)

    dens = _safe_floor(1.0e-9 * F6PI * mode_mass_wet / m3, DENSMIN)

    log_m0 = _safe_log(m0_safe, MIN_NUMCONC)
    log_m3 = _safe_log(m3, MIN_M3CONC)
    xfsum = _ONE3 * log_m0 + _TWO3 * log_m3

    l2sg = _safe_clip(xfsum - _safe_log(m2_safe, 1.0e-300), MIN_L2SG, MAX_L2SG)
    lnsg = jnp.sqrt(l2sg)  # strictly > 0 since MIN_L2SG = ln(1.05)^2 > 0

    m2_out = jnp.exp(xfsum - l2sg)
    sigma_g = jnp.exp(lnsg)
    es36 = jnp.exp(4.5 * l2sg)

    m0_min_diam = m3 / (1.0e-12 * es36)
    m0_out = _safe_floor(m0_safe, m0_min_diam)
    dg = jnp.exp(_ONE3 * (log_m3 - _safe_log(m0_out, MIN_NUMCONC) - 4.5 * l2sg))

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
        mass=mode_mass_wet,
        dens=dens,
        de_wet=de_wet,
    )


# ---------------------------------------------------------------------------
# Single-cell CMAQ v6.0 ORGAER kernel
# ---------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("minchk",))
def _soa_single(
    aero_table: AeroTable,
    soa_table: SoaTable,
    state: AeroState,
    og_conc: jax.Array,
    rog_dconc: jax.Array,
    temp: jax.Array,
    pres: jax.Array,
    rh: jax.Array,
    dt: jax.Array,
    *,
    minchk: bool,
) -> SoaResult:
    """Single-cell CMAQ v6.0 ``ORGAER`` step (float64, completely branchless).

    Args:
        aero_table: Static :class:`AeroTable`.
        soa_table: Static :class:`SoaTable`.
        state: Single-cell ``AeroState`` with ``mass: (n_aerospc, 3) [ug m^-3]``,
            ``num: (3,) [# m^-3]``, ``srf: (3,) [m^2 m^-3]`` (dry).
        og_conc: Initial condensable organic vapor concentrations,
            shape ``(n_oa,)`` ``[ug m^-3]``.
        rog_dconc: Reacted ROG counter increments over ``dt``,
            shape ``(n_oa,)`` ``[ppmV]``.
        temp: Ambient air temperature, shape ``()`` ``[K]``.
        pres: Ambient air pressure, shape ``()`` ``[Pa]``.
        rh: Ambient fractional relative humidity, shape ``()`` ``[1]``.
        dt: Synchronization timestep (accepted for API parity with CMAQ ``ORGAER``),
            shape ``()`` ``[s]``.
        minchk: Enforce CMAQ ``CONMIN`` floors matching ``extract_aero``/``update_aero``.

    Returns:
        Single-cell :class:`SoaResult`.
    """
    del dt  # CMAQ v6.0 ORGAER uses instantaneous equilibrium partitioning (oligomerization is in mech.def)

    t_safe = _safe_clip(jnp.asarray(temp, dtype=jnp.float64), 100.0, 500.0)
    p_safe = _safe_clip(jnp.asarray(pres, dtype=jnp.float64), 100.0, 2.0e6)
    rh_in = jnp.asarray(rh, dtype=jnp.float64)

    og_in = jnp.where(soa_table.has_vapor, _clip_nonneg(jnp.asarray(og_conc, dtype=jnp.float64)), 0.0)
    rog_in = jnp.where(soa_table.has_ctr, _clip_nonneg(jnp.asarray(rog_dconc, dtype=jnp.float64)), 0.0)

    # 1. Extract sanitized aerosol mass and diagnose initial wet GETPAR(FIXED_sg=.FALSE.)
    mass, modal0 = _initial_getpar_wet_ad(aero_table, state, minchk=minchk)

    m0_init = modal0.m0  # (3,) [# m^-3]
    m2_wet_init = modal0.m2  # (3,) [m^2 m^-3]
    m3_wet_init = modal0.m3  # (3,) [m^3 m^-3]

    # 2. Mass-transfer properties & HCOND3 modal growth split GR3FRAC (ORG_DEFN.F L1171-1215)
    tt1 = TREF / t_safe
    convfac = tt1 * p_safe * PREFM1

    dv_org = DIFFORG * (STDATMPA / p_safe) * jnp.exp(1.75 * jnp.log(t_safe / 273.16))  # [m^2 s^-1]
    cbar_sv = jnp.sqrt(8.0 * RGASUNIV * t_safe / (PI * soa_table.sv_og_mw * 1.0e-3))  # (n_svol,) [m s^-1]

    m1_wet_01 = m0_init[:2] * modal0.dg[:2] * jnp.exp(0.5 * modal0.lnsg[:2] * modal0.lnsg[:2])  # (2,)
    _, gr3_raw = hcond3(
        m0_init[None, :2],
        m1_wet_01[None, :],
        m2_wet_init[None, :2],
        dv_org,
        ALPHORG,
        cbar_sv[:, None],
    )  # (n_svol, 2) [m^3 m^-3 s^-1]
    gr3 = jnp.where(soa_table.sv_mode_present, gr3_raw, 0.0)
    gr3_sum = gr3[:, 0] + gr3[:, 1]
    gr3_fallback = jnp.asarray([0.0, 1.0], dtype=jnp.float64)[None, :]
    gr3frac = _safe_div(gr3, gr3_sum[:, None], floor=1.0e-300, fallback=gr3_fallback)  # (n_svol, 2)

    # 3. Convert ROG counters [ppmV] -> [ug m^-3] and add direct non-volatile SOA products (L1221-1244)
    totrog = rog_in * soa_table.rog_ppm2ug * convfac  # (n_oa,) [ug m^-3]
    nonvol_prod = jnp.where(soa_table.nonvol_prod_mask, soa_table.alpha * totrog, 0.0)
    mass = mass.at[soa_table.oa_aero_idx, IACC].add(nonvol_prod)

    # 4. Non-volatile absorbing OA moles totorgnv [umol m^-3] (ORG_DEFN.F L1263-1264)
    fine_sum = mass[:, IAIT] + mass[:, IACC]  # (n_aerospc,) [ug m^-3]
    totorgnv = jnp.sum(
        jnp.where(soa_table.nonvol_aero_mask, fine_sum * aero_table.mwinv, 0.0)
    )  # () [umol m^-3]

    # 5. Semivolatile C*(T), total mass ctotf, and 1D absorptive partitioning (L1272-1412)
    sv_aero_idx = soa_table.sv_aero_idx
    sv_oa_idx = soa_table.sv_oa_idx

    mass_sv_ij = mass[sv_aero_idx, :2]  # (n_svol, 2) [ug m^-3]
    caer0 = mass_sv_ij[:, IAIT] + mass_sv_ij[:, IACC]  # (n_svol,) [ug m^-3]
    og_sv = og_in[sv_oa_idx]  # (n_svol,) [ug m^-3]
    prod_sv = soa_table.sv_alpha * totrog[sv_oa_idx]  # (n_svol,) [ug m^-3]
    ctotf = og_sv + caer0 + prod_sv  # (n_svol,) [ug m^-3]

    c0 = calc_cstar(soa_table.sv_cstar_298, soa_table.sv_enth, t_safe)  # (n_svol,) [ug m^-3]

    threshold = jnp.sum(
        jnp.where(soa_table.sv_is_nontracer, _safe_div(ctotf, c0), 0.0)
    )
    above_threshold = (threshold > 1.0) | (totorgnv > THRESHMIN)

    # Exact 1D RTSAFE solve + 1D IFT custom VJP
    orgmoles = solve_orgmoles(
        totorgnv, ctotf, c0, soa_table.sv_mw, soa_table.sv_is_nontracer
    )  # () [umol m^-3]

    # Partition each semivolatile (non-tracers and any tracers) using solved orgmoles (L1397-1411)
    mw_n = soa_table.sv_mw * orgmoles
    faer = _safe_div(mw_n, c0 + mw_n, floor=1.0e-300, fallback=0.0)  # (n_svol,)
    caer_raw = ctotf * faer  # (n_svol,) [ug m^-3]

    # Clamp caer in [0, ctotf] matching ORG_DEFN.F L1441-1469 (preserving exact mass conservation)
    caer = jnp.where(caer_raw > ctotf, ctotf, _clip_nonneg(caer_raw))
    dcaer = caer - caer0  # (n_svol,) [ug m^-3]

    # Modal redistribution when above threshold (ORG_DEFN.F L1472-1514):
    # - Evaporation (dcaer < 0): split by initial modal mass fraction Phi
    # - Condensation (dcaer >= 0): split by HCOND3 growth fraction GR3FRAC
    totaer_safe = jnp.where(caer0 > 1.0e-300, caer0, 1.0)
    phi = jnp.where(caer0[:, None] > 1.0e-300, mass_sv_ij / totaer_safe[:, None], 0.0)
    evap_mask = dcaer[:, None] < 0.0
    delta_ij = jnp.where(evap_mask, dcaer[:, None] * phi, dcaer[:, None] * gr3frac)
    mass_sv_above = jnp.where(soa_table.sv_mode_present, _clip_nonneg(mass_sv_ij + delta_ij), 0.0)
    og_sv_above = _clip_nonneg(ctotf - caer)

    # Below-threshold branch (ORG_DEFN.F L1523-1549):
    # Active modes reset to CONMIN (capped so ctotf >= sum_m mass_sv_below when minchk=False)
    n_active_modes = jnp.sum(soa_table.sv_mode_present.astype(jnp.float64), axis=1)  # (n_svol,)
    n_active_safe = _safe_floor(n_active_modes, 1.0)
    min_tot = n_active_modes * CONMIN
    per_mode_below = jnp.where(ctotf >= min_tot, CONMIN, ctotf / n_active_safe)
    mass_sv_below = jnp.where(soa_table.sv_mode_present, per_mode_below[:, None], 0.0)
    og_sv_below = _clip_nonneg(ctotf - jnp.sum(mass_sv_below, axis=1))

    mass_sv_final = jnp.where(above_threshold, mass_sv_above, mass_sv_below)
    og_sv_final = jnp.where(above_threshold, og_sv_above, og_sv_below)

    mass = mass.at[sv_aero_idx, :2].set(mass_sv_final)
    og_out = og_in.at[sv_oa_idx].set(og_sv_final)

    # 6. Hydrophilic organic aerosol water uptake AORGH2O (ORG_DEFN.F L1556-1598)
    if aero_table.aorgh2o_idx >= 0:
        i_orgh2o = aero_table.aorgh2o_idx
        mass = mass.at[i_orgh2o, :].set(
            jnp.where(aero_table.mode_present[i_orgh2o], CONMIN, 0.0)
        )
        mass_j = mass[:, IACC]  # (n_aerospc,) [ug m^-3]
        j_nontracer = (~aero_table.is_tracer) & aero_table.mode_present[:, IACC]

        totvol = jnp.sum(
            jnp.where(j_nontracer, mass_j * aero_table.vol_factor, 0.0)
        )  # [m^3 m^-3]

        spc_arange = jnp.arange(aero_table.n_aerospc)
        om_other = (
            j_nontracer
            & aero_table.om_mask
            & (spc_arange != aero_table.apoc_idx)
            & (spc_arange != aero_table.apncom_idx)
        )
        kappa_vorg = jnp.sum(
            jnp.where(om_other, aero_table.kappa_org * mass_j * aero_table.vol_factor, 0.0)
        )

        # Nonvolatile POA (APOC + APNCOM) kappa term (ORG_DEFN.F L1579-1583).
        # Guard against mechanisms without APOC/APNCOM (e.g., CRACMM2/CRACMM3, where
        # apoc_idx == -1 / apncom_idx == -1 would silently index the last aerosol species).
        # Documented safety net: clamp OM/OC = (APOC + APNCOM) / APOC to [1, 11/3]
        # (Simon & Bhave 2012 / CMAQ PNCOM_LOSS bounds) so degenerate or CONMIN-floored
        # APOC paired with nonzero APNCOM cannot produce unbounded kappa_poa and blow up
        # AORGH2O. Bit-identical to CMAQ ORG_DEFN.F for all physical POA (1 <= OM/OC <= 11/3).
        if aero_table.apoc_idx >= 0 and aero_table.apncom_idx >= 0:
            apoc_j = mass_j[aero_table.apoc_idx]
            apncom_j = mass_j[aero_table.apncom_idx]
            poa = apoc_j + apncom_j
            has_apoc = apoc_j > 1.0e-100
            has_poa = has_apoc | (apncom_j > 1.0e-100)
            above_max = (~has_apoc) | (poa > POA_OM_OC_MAX * apoc_j)
            below_min = has_apoc & (poa < POA_OM_OC_MIN * apoc_j)
            in_range = has_apoc & (~above_max) & (~below_min)
            apoc_safe = jnp.where(in_range, apoc_j, 1.0)
            om_oc = jnp.where(
                in_range,
                poa / apoc_safe,
                jnp.where(below_min, POA_OM_OC_MIN, POA_OM_OC_MAX),
            )
            kappa_poa = jnp.where(has_poa, 0.11 * om_oc - 0.10, 0.0)
            vol_poa = (
                apncom_j * aero_table.vol_factor[aero_table.apncom_idx]
                + apoc_j * aero_table.vol_factor[aero_table.apoc_idx]
            )
            kappa_vorg = kappa_vorg + kappa_poa * vol_poa

        overall_kappa = _safe_div(kappa_vorg, totvol, floor=1.0e-300, fallback=0.0)
        num_j = _safe_floor(m0_init[IACC], MIN_NUMCONC)
        diam = jnp.exp(
            _ONE3 * (_safe_log(6.0 * totvol, 1.0e-300) - _safe_log(PI * num_j, 1.0e-300))
        )  # [m]

        relhumid = _safe_clip(rh_in, 0.0, RH_ORG_MAX)
        aw = calc_activity_water(relhumid, t_safe, diam)
        one_m_aw = _safe_floor(1.0 - aw, 1.0e-6)
        aorgh2o_raw = (
            aero_table.density[i_orgh2o] * (aw / one_m_aw) * kappa_vorg * 1.0e9
        )
        do_orgh2o = (overall_kappa > KAPPA_MIN) & (totvol > 1.0e-300)
        aorgh2o_j = jnp.where(do_orgh2o, _clip_nonneg(aorgh2o_raw), CONMIN)
        mass = mass.at[i_orgh2o, IACC].set(aorgh2o_j)

    # 7. Final wet moments & constant-sigma_g M2 update (ORG_DEFN.F L1606-1612)
    wetsum_m3_final = jnp.sum(
        jnp.where(aero_table.wet_mass_mask, mass * aero_table.m3_factor[:, None], 0.0),
        axis=0,
    )  # (3,)
    m3_wet_final = _safe_floor(wetsum_m3_final, MIN_M3CONC)
    m2_wet_final_01 = m2_wet_init[:2] * _safe_pow23_ratio(m3_wet_final[:2], m3_wet_init[:2])
    m2_wet_final = jnp.concatenate([m2_wet_final_01, m2_wet_init[ICOR : ICOR + 1]])

    mode_mass_wet = jnp.sum(jnp.where(aero_table.wet_mass_mask, mass, 0.0), axis=0)
    modal_wet = _getpar_from_wet_moments(m0_init, m2_wet_final, m3_wet_final, mode_mass_wet)

    # 8. UPDATE_AERO write-back: floor masses/num and dry M2 -> SRF = pi * M2_dry
    mass_out = _sanitize_aero_mass_ad(aero_table, mass, minchk=minchk)
    num_out = _safe_floor(modal_wet.m0, MIN_NUMCONC) if minchk else modal_wet.m0

    drysum_m3_final = jnp.sum(
        jnp.where(aero_table.dry_mass_mask, mass * aero_table.m3_factor[:, None], 0.0),
        axis=0,
    )  # (3,)
    m2_dry_final = modal_wet.m2 * _safe_pow23_ratio(drysum_m3_final, modal_wet.m3)
    srf_out = PI * m2_dry_final

    return SoaResult(
        aero=AeroState(mass=mass_out, num=num_out, srf=srf_out),
        og_conc=og_out,
        orgmoles=orgmoles,
        modal_wet=modal_wet,
    )


# ---------------------------------------------------------------------------
# Public batch/3D-grid entry point (supports (), (n,), (nz, ny, nx), ...)
# ---------------------------------------------------------------------------
def soa_step(
    aero_table: AeroTable,
    soa_table: SoaTable,
    state: AeroState,
    og_conc: jax.Array,
    rog_dconc: jax.Array,
    temp: jax.Array | float,
    pres: jax.Array | float,
    rh: jax.Array | float,
    dt: jax.Array | float = 60.0,
    *,
    minchk: bool = True,
) -> SoaResult:
    """Advance CMAQ v6.0 ``ORGAER`` organic aerosol partitioning over a cell or 3D grid.

    Supports single-cell inputs (batch shape ``()``) or arbitrary leading
    batch/spatial dimensions (e.g., 1D column ``(nz,)`` or 3D grid
    ``(nz, ny, nx)``) via flat ``jax.vmap`` + ``jax.jit``.

    Args:
        aero_table: Static :class:`AeroTable` for the aerosol mechanism.
        soa_table: Static :class:`SoaTable` built by :func:`load_soa_table`.
        state: Prognostic ``AeroState`` with:
            - ``mass``: ``(*batch, n_aerospc, 3)`` ``[ug m^-3]``
            - ``num``:  ``(*batch, 3)`` ``[# m^-3]``
            - ``srf``:  ``(*batch, 3)`` ``[m^2 m^-3]`` (dry surface area)
        og_conc: Initial condensable organic vapor concentrations,
            shape ``(*batch, n_oa)`` ``[ug m^-3]``.
        rog_dconc: Reacted ROG counter increments over ``dt``,
            shape ``(*batch, n_oa)`` ``[ppmV]``.
        temp: Ambient air temperature, shape ``(*batch,)`` ``[K]``.
        pres: Ambient air pressure, shape ``(*batch,)`` ``[Pa]``.
        rh: Ambient fractional relative humidity, shape ``(*batch,)`` ``[1]``.
        dt: Synchronization timestep, shape ``(*batch,)`` or scalar ``[s]``.
        minchk: Enforce CMAQ ``CONMIN`` floors matching ``extract_aero``/``update_aero``
            (default ``True``).

    Returns:
        :class:`SoaResult` with all fields matching ``batch`` shape:
        - ``aero``: updated ``AeroState`` (dry ``srf``)
        - ``og_conc``: ``(*batch, n_oa)`` ``[ug m^-3]``
        - ``orgmoles``: ``(*batch,)`` ``[umol m^-3]``
        - ``modal_wet``: post-``ORGAER`` wet ``AeroModalParams`` ``(*batch, 3)``
    """
    mass = jnp.asarray(state.mass, dtype=jnp.float64)
    num = jnp.asarray(state.num, dtype=jnp.float64)
    srf = jnp.asarray(state.srf, dtype=jnp.float64)
    batch_shape = mass.shape[:-2]

    og_arr = jnp.broadcast_to(
        jnp.asarray(og_conc, dtype=jnp.float64), (*batch_shape, soa_table.n_oa)
    )
    rog_arr = jnp.broadcast_to(
        jnp.asarray(rog_dconc, dtype=jnp.float64), (*batch_shape, soa_table.n_oa)
    )
    temp_arr = jnp.broadcast_to(jnp.asarray(temp, dtype=jnp.float64), batch_shape)
    pres_arr = jnp.broadcast_to(jnp.asarray(pres, dtype=jnp.float64), batch_shape)
    rh_arr = jnp.broadcast_to(jnp.asarray(rh, dtype=jnp.float64), batch_shape)
    dt_arr = jnp.broadcast_to(jnp.asarray(dt, dtype=jnp.float64), batch_shape)

    if batch_shape == ():
        return _soa_single(
            aero_table,
            soa_table,
            AeroState(mass=mass, num=num, srf=srf),
            og_arr,
            rog_arr,
            temp_arr,
            pres_arr,
            rh_arr,
            dt_arr,
            minchk=minchk,
        )

    n_cells = int(np.prod(batch_shape))
    state_flat = AeroState(
        mass=mass.reshape((n_cells, aero_table.n_aerospc, N_MODE)),
        num=num.reshape((n_cells, N_MODE)),
        srf=srf.reshape((n_cells, N_MODE)),
    )
    og_flat = og_arr.reshape((n_cells, soa_table.n_oa))
    rog_flat = rog_arr.reshape((n_cells, soa_table.n_oa))
    temp_flat = temp_arr.reshape((n_cells,))
    pres_flat = pres_arr.reshape((n_cells,))
    rh_flat = rh_arr.reshape((n_cells,))
    dt_flat = dt_arr.reshape((n_cells,))

    vmapped = jax.vmap(
        lambda st, og, rog, t, p, r, d: _soa_single(
            aero_table,
            soa_table,
            st,
            og,
            rog,
            t,
            p,
            r,
            d,
            minchk=minchk,
        )
    )
    res_flat = vmapped(
        state_flat, og_flat, rog_flat, temp_flat, pres_flat, rh_flat, dt_flat
    )

    return jax.tree_util.tree_map(
        lambda leaf: leaf.reshape((*batch_shape, *leaf.shape[1:])),
        res_flat,
    )
