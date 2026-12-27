"""Differentiable, GPU-vectorizable CMAQ ISORROPIA II (metastable Forward & Reverse).

Ports CMAQ v6.0 ISORROPIA II (``isocom.f``, ``isofwd.f``, ``isorev.f``,
``isrpia.inc``) in metastable mode (``CNTRL(2) = 1``) to float64 JAX:

- **Forward mode** (``isorropia_forward``, ``CNTRL(1) = 0, CNTRL(2) = 1``):
  Fine-mode total (gas + aerosol) molar inputs ``wi: (..., 8) [mol m^-3]`` ->
  equilibrium gas ``(NH3, HNO3, HCl)``, aqueous ions ``aerliq: (..., 15)``,
  insoluble ``CaSO4(s)`` in ``aersld: (..., 19)``, aerosol liquid water
  ``water [kg H2O m^-3]``, ``H+ [mol m^-3]``, ``pH``, ionic strength
  ``ionic [mol kg^-1]``, and mean ionic activity coefficients ``gama: (..., 23)``.
- **Reverse mode** (``isorropia_reverse``, ``CNTRL(1) = 1, CNTRL(2) = 1``):
  Coarse-mode aerosol-phase molar inputs ``waer: (..., 8) [mol m^-3]`` ->
  equilibrium gas vapor concentrations ``(NH3, HNO3, HCl) [mol m^-3]``,
  aqueous ions, ``water [kg H2O m^-3]``, and ``H+ [mol m^-3]``.

Architecture highlights:
1. **Unified branchless equilibrium in ``y = ln([H+])`` space**: Collapses all
   20+ legacy Fortran regime subroutines into a single strictly-monotone 1D
   electroneutrality equation (guaranteed unique global root, exact sigmoid
   mass conservation, smooth acid/alkaline transition across ``Delta Q = 0``),
   paired with damped fixed-point warm-start + safeguarded coupled Newton
   polishing on the full coupled system ``F(x*, theta) = 0``.
2. **Exact CMAQ thermodynamics**: Exact ``INIT4`` van 't Hoff equilibrium
   constants, exact ``BLKISO`` 100-point ZSR tables evaluated with C1 monotone
   PCHIP cubic Hermite interpolation + branchless CMAQ ion pairing, and smooth
   analytic Kusik-Meissner / Bromley activity coefficients (``KMFUL4`` +
   ``CALCACT4`` including CMAQ's exact ``F2A``/``F2B`` split and insoluble
   ``CaSO4(s)`` precipitation).
3. **Implicit Function Theorem (IFT) AD via ``@jax.custom_jvp``**: Never unrolls
   solver iterations into ``jax.grad``, ``jax.jvp``, or 2nd-order AD.
   Differentiates the converged 7D (Forward) or 6D (Reverse) coupled equilibrium
   residual ``F(x*, theta) = 0`` with row-0 equilibration for O(1) Jacobian
   conditioning even at the reverse-mode electroneutrality cliff ``Delta Q = 0``.
4. **GPU vectorization & AD safety**: Fixed-iteration ``jax.lax.fori_loop`` with
   per-element convergence freezing (zero warp divergence under ``jax.vmap``)
   and double-``jnp.where`` safeguards on all clamps, roots, logs, and powers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import functools
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------------------
# Fundamental constants & indices (matching CMAQ isrpia.inc / isocom.f)
# ---------------------------------------------------------------------------
N_COMP: int = 8  # Na, SO4, NH4, NO3, Cl, Ca, K, Mg
N_GAS: int = 3  # NH3, HNO3, HCl
N_IONS: int = 10  # H+, Na+, NH4+, Cl-, SO4--, HSO4-, NO3-, Ca++, K+, Mg++
N_AERLIQ: int = 15
N_AERSLD: int = 19
N_PAIR: int = 23

# Component indices (0-based)
IDX_NA: int = 0
IDX_SO4: int = 1
IDX_NH4: int = 2
IDX_NO3: int = 3
IDX_CL: int = 4
IDX_CA: int = 5
IDX_K: int = 6
IDX_MG: int = 7

# Gas constant in CMAQ BLKISO [m^3 atm mol^-1 K^-1]
R_GAS_ISO: float = 82.0567e-6
T0_ISO: float = 298.15  # [K]
LN10: float = float(np.log(10.0))

# Numerical safety bounds
TINY_ISO: float = 1.0e-20  # [mol m^-3] or [kg m^-3] CMAQ TINY
W_MIN: float = 1.0e-20  # [kg H2O m^-3] minimum aerosol liquid water
I_MIN: float = 1.0e-12  # [mol kg^-1] safe ionic strength lower floor for AD
I_MAX: float = 100.0  # [mol kg^-1] CMAQ CALCACT4 ionic strength upper cap
LOG10_GAMA_MIN: float = -5.0  # CMAQ CALCACT4 lower cap on log10(gamma)
LOG10_GAMA_MAX: float = 5.0  # CMAQ CALCACT4 upper cap on log10(gamma)
RH_ZSR_MIN: float = 0.01  # ZSR table lower RH bound
RH_ZSR_MAX: float = 1.00  # ZSR table upper RH bound
RH_EFF_MIN: float = 1.0e-4  # Lower guard for Kw * RH water activity

# Active activity-coefficient indices (0-based in GAMA(1..23)) that appear in
# metastable equilibrium constants:
#   4: GAMA(5)  NH4NO3
#   6: GAMA(7)  2H-SO4
#   7: GAMA(8)  H-HSO4
#   9: GAMA(10) HNO3
#  10: GAMA(11) HCl
_ACT_GAMA_IDX = np.array([4, 6, 7, 9, 10], dtype=np.int32)
N_ACT_GAMA: int = 5

# Ion valences for MOLAL(1..10): H+, Na+, NH4+, Cl-, SO4^2-, HSO4-, NO3-, Ca^2+, K+, Mg^2+
_Z_IONS = jnp.asarray([1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 2.0], dtype=jnp.float64)
_Z_IONS_SQ = _Z_IONS * _Z_IONS

# Cation & anion valences for CALCACT4 (6 cations x 4 anions)
# Cations: (H+, Na+, NH4+, Ca2+, K+, Mg2+)
# Anions:  (Cl-, SO4^2-, HSO4-, NO3-)
_Z_CAT = jnp.asarray([1.0, 1.0, 1.0, 2.0, 1.0, 2.0], dtype=jnp.float64)
_Z_ANI = jnp.asarray([1.0, 2.0, 1.0, 1.0], dtype=jnp.float64)
_Z_CAT_A = _Z_CAT[:3]  # H+, Na+, NH4+
_Z_CAT_B = _Z_CAT[3:]  # Ca2+, K+, Mg2+
_Z_SUM_A = _Z_CAT_A[:, None] + _Z_ANI[None, :]  # (3, 4)
_Z_PROD_A = _Z_CAT_A[:, None] * _Z_ANI[None, :]  # (3, 4)
_Z_SUM_B = _Z_CAT_B[:, None] + _Z_ANI[None, :]  # (3, 4)
_Z_PROD_B = _Z_CAT_B[:, None] * _Z_ANI[None, :]  # (3, 4)
# Mask for CALCACT4 DO 330 loop: skips (Ca2+, HSO4-) and (Mg2+, HSO4-) -> [0, 2] and [2, 2]
_MASK_B = jnp.asarray(
    [
        [1.0, 1.0, 0.0, 1.0],  # Ca2+
        [1.0, 1.0, 1.0, 1.0],  # K+
        [1.0, 1.0, 0.0, 1.0],  # Mg2+
    ],
    dtype=jnp.float64,
)

# Kusik-Meissner binary q and z_+*z_- parameters for the 18 primary salts in KMFUL4
# Order: G01, G02, G03, G04, G05, G06, G07, G08, G10, G11, G15, G16, G17, G19, G20, G21, G22, G23
_KM_Q = jnp.asarray(
    [
        2.230, -0.190, -0.390, -0.250, -1.150, 0.820,
        -0.100, 8.000, 2.600, 6.000,
        0.930, 2.400, -0.250, -2.330, 0.920, 0.150, 2.320, 2.900,
    ],
    dtype=jnp.float64,
)
_KM_ZIP = jnp.asarray(
    [
        1.0, 2.0, 1.0, 2.0, 1.0, 1.0,
        2.0, 1.0, 1.0, 1.0,
        2.0, 2.0, 2.0, 1.0, 1.0, 4.0, 2.0, 2.0,
    ],
    dtype=jnp.float64,
)
_KM_B = 0.75 - 0.065 * _KM_Q

# Pair valences ZZ(1..23) from BLKISO
_ZZ_PAIR = jnp.asarray(
    [
        1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 2.0, 4.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0,
        4.0, 2.0, 2.0,
    ],
    dtype=jnp.float64,
)

# ---------------------------------------------------------------------------
# Exact CMAQ BLKISO ZSR single-solute molality tables [mol kg^-1] on RH=0.01..1.00
# ---------------------------------------------------------------------------
_ZSR_RAW: dict[str, tuple[float, ...]] = {
    "AWAB": (
        312.84, 312.84, 312.84, 312.84, 312.84, 312.84, 312.84, 312.84, 312.84, 312.84,
        271.43, 237.19, 208.52, 184.28, 163.64, 145.97, 130.79, 117.72, 106.42, 96.64,
        88.16, 80.77, 74.33, 68.67, 63.7, 59.3, 55.39, 51.89, 48.76, 45.93,
        43.38, 41.05, 38.92, 36.97, 35.18, 33.52, 31.98, 30.55, 29.22, 27.98,
        26.81, 25.71, 24.67, 23.7, 22.77, 21.9, 21.06, 20.27, 19.52, 18.8,
        18.11, 17.45, 16.82, 16.21, 15.63, 15.07, 14.53, 14.01, 13.51, 13.02,
        12.56, 12.1, 11.66, 11.24, 10.82, 10.42, 10.04, 9.66, 9.29, 8.93,
        8.58, 8.24, 7.91, 7.58, 7.26, 6.95, 6.65, 6.35, 6.05, 5.76,
        5.48, 5.2, 4.92, 4.64, 4.37, 4.09, 3.82, 3.54, 3.27, 2.99,
        2.7, 2.42, 2.12, 1.83, 1.52, 1.22, 0.9, 0.59, 0.28, 0.1,
    ),
    "AWAC": (
        1209.0, 1209.0, 1209.0, 1209.0, 1209.0, 1209.0, 1209.0, 1209.0, 1209.0, 1209.0,
        1067.6, 949.27, 848.62, 761.82, 686.04, 619.16, 559.55, 505.92, 457.25, 412.69,
        371.55, 333.21, 297.13, 262.81, 229.78, 197.59, 165.98, 135.49, 108.57, 88.29,
        74.4, 64.75, 57.69, 52.25, 47.9, 44.3, 41.27, 38.65, 36.36, 34.34,
        32.52, 30.88, 29.39, 28.02, 26.76, 25.6, 24.51, 23.5, 22.55, 21.65,
        20.8, 20.0, 19.24, 18.52, 17.83, 17.17, 16.54, 15.93, 15.35, 14.79,
        14.25, 13.73, 13.22, 12.73, 12.26, 11.8, 11.35, 10.92, 10.49, 10.08,
        9.67, 9.28, 8.89, 8.51, 8.14, 7.77, 7.42, 7.06, 6.72, 6.37,
        6.03, 5.7, 5.37, 5.05, 4.72, 4.4, 4.08, 3.77, 3.45, 3.14,
        2.82, 2.51, 2.2, 1.89, 1.57, 1.26, 0.94, 0.62, 0.31, 0.1,
    ),
    "AWAN": (
        960.19, 960.19, 960.19, 960.19, 960.19, 960.19, 960.19, 960.19, 960.19, 960.19,
        853.15, 763.85, 688.2, 623.27, 566.92, 517.54, 473.91, 435.06, 400.26, 368.89,
        340.48, 314.63, 291.01, 269.36, 249.46, 231.11, 214.17, 198.5, 184.0, 170.58,
        158.15, 146.66, 136.04, 126.25, 117.24, 108.97, 101.39, 94.45, 88.11, 82.33,
        77.06, 72.25, 67.85, 63.84, 60.16, 56.78, 53.68, 50.81, 48.17, 45.71,
        43.43, 41.31, 39.32, 37.46, 35.71, 34.06, 32.5, 31.03, 29.63, 28.3,
        27.03, 25.82, 24.67, 23.56, 22.49, 21.47, 20.48, 19.53, 18.61, 17.72,
        16.86, 16.02, 15.2, 14.41, 13.64, 12.89, 12.15, 11.43, 10.73, 10.05,
        9.38, 8.73, 8.09, 7.47, 6.86, 6.27, 5.7, 5.15, 4.61, 4.09,
        3.6, 3.12, 2.66, 2.23, 1.81, 1.41, 1.03, 0.67, 0.32, 0.1,
    ),
    "AWAS": (
        187.72, 187.72, 187.72, 187.72, 187.72, 187.72, 187.72, 187.72, 187.72, 187.72,
        158.13, 134.41, 115.37, 100.1, 87.86, 78.0, 70.0, 63.45, 58.02, 53.46,
        49.59, 46.26, 43.37, 40.84, 38.59, 36.59, 34.79, 33.16, 31.67, 30.31,
        29.07, 27.91, 26.84, 25.84, 24.91, 24.03, 23.21, 22.44, 21.7, 21.01,
        20.34, 19.71, 19.11, 18.54, 17.99, 17.46, 16.95, 16.46, 15.99, 15.54,
        15.1, 14.67, 14.26, 13.86, 13.47, 13.09, 12.72, 12.36, 12.01, 11.67,
        11.33, 11.0, 10.68, 10.37, 10.06, 9.75, 9.45, 9.15, 8.86, 8.57,
        8.29, 8.01, 7.73, 7.45, 7.18, 6.91, 6.64, 6.37, 6.1, 5.83,
        5.56, 5.29, 5.02, 4.74, 4.47, 4.19, 3.91, 3.63, 3.34, 3.05,
        2.75, 2.45, 2.14, 1.83, 1.51, 1.19, 0.87, 0.56, 0.26, 0.1,
    ),
    "AWCC": (
        19.9, 19.0, 18.15, 17.35, 16.6, 15.89, 15.22, 14.58, 13.99, 13.43,
        12.9, 12.41, 11.94, 11.5, 11.09, 10.7, 10.34, 9.99, 9.67, 9.37,
        9.09, 8.83, 8.57, 8.34, 8.12, 7.91, 7.71, 7.53, 7.35, 7.19,
        7.03, 6.88, 6.74, 6.6, 6.47, 6.35, 6.23, 6.12, 6.01, 5.9,
        5.8, 5.7, 5.61, 5.51, 5.42, 5.33, 5.24, 5.16, 5.07, 4.99,
        4.91, 4.82, 4.74, 4.66, 4.58, 4.5, 4.42, 4.34, 4.26, 4.19,
        4.11, 4.03, 3.95, 3.87, 3.79, 3.72, 3.64, 3.56, 3.48, 3.41,
        3.33, 3.25, 3.17, 3.09, 3.01, 2.93, 2.85, 2.76, 2.68, 2.59,
        2.5, 2.41, 2.32, 2.23, 2.13, 2.03, 1.93, 1.82, 1.71, 1.59,
        1.47, 1.35, 1.22, 1.07, 0.93, 0.77, 0.61, 0.44, 0.25, 0.1,
    ),
    "AWCN": (
        32.89, 31.46, 30.12, 28.84, 27.64, 26.51, 25.44, 24.44, 23.49, 22.59,
        21.75, 20.96, 20.22, 19.51, 18.85, 18.23, 17.64, 17.09, 16.56, 16.07,
        15.61, 15.17, 14.75, 14.36, 13.99, 13.63, 13.3, 12.98, 12.68, 12.39,
        12.11, 11.84, 11.59, 11.35, 11.11, 10.88, 10.66, 10.45, 10.24, 10.04,
        9.84, 9.65, 9.46, 9.28, 9.1, 8.92, 8.74, 8.57, 8.4, 8.23,
        8.06, 7.9, 7.73, 7.57, 7.41, 7.25, 7.1, 6.94, 6.79, 6.63,
        6.48, 6.33, 6.18, 6.03, 5.89, 5.74, 5.6, 5.46, 5.32, 5.17,
        5.04, 4.9, 4.76, 4.62, 4.49, 4.35, 4.22, 4.08, 3.94, 3.8,
        3.66, 3.52, 3.38, 3.23, 3.08, 2.93, 2.77, 2.6, 2.43, 2.25,
        2.07, 1.87, 1.67, 1.45, 1.22, 0.97, 0.72, 0.44, 0.14, 0.1,
    ),
    "AWLC": (
        125.37, 125.37, 125.37, 125.37, 125.37, 125.37, 125.37, 125.37, 125.37, 125.37,
        110.1, 97.5, 86.98, 78.08, 70.49, 63.97, 58.33, 53.43, 49.14, 45.36,
        42.03, 39.07, 36.44, 34.08, 31.97, 30.06, 28.33, 26.76, 25.32, 24.01,
        22.81, 21.7, 20.67, 19.71, 18.83, 18.0, 17.23, 16.5, 15.82, 15.18,
        14.58, 14.01, 13.46, 12.95, 12.46, 11.99, 11.55, 11.13, 10.72, 10.33,
        9.96, 9.6, 9.26, 8.93, 8.61, 8.3, 8.0, 7.72, 7.44, 7.17,
        6.91, 6.66, 6.42, 6.19, 5.96, 5.74, 5.52, 5.31, 5.11, 4.91,
        4.71, 4.53, 4.34, 4.16, 3.99, 3.81, 3.64, 3.48, 3.31, 3.15,
        2.99, 2.84, 2.68, 2.53, 2.37, 2.22, 2.06, 1.91, 1.75, 1.6,
        1.44, 1.28, 1.12, 0.95, 0.79, 0.62, 0.45, 0.29, 0.14, 0.1,
    ),
    "AWMC": (
        11.24, 10.99, 10.74, 10.5, 10.26, 10.03, 9.81, 9.59, 9.38, 9.18,
        8.98, 8.79, 8.6, 8.42, 8.25, 8.07, 7.91, 7.75, 7.59, 7.44,
        7.29, 7.15, 7.01, 6.88, 6.75, 6.62, 6.5, 6.38, 6.27, 6.16,
        6.05, 5.94, 5.85, 5.75, 5.65, 5.56, 5.47, 5.38, 5.3, 5.22,
        5.14, 5.06, 4.98, 4.91, 4.84, 4.77, 4.7, 4.63, 4.57, 4.5,
        4.44, 4.37, 4.31, 4.25, 4.19, 4.13, 4.07, 4.01, 3.95, 3.89,
        3.83, 3.77, 3.71, 3.65, 3.58, 3.52, 3.46, 3.39, 3.33, 3.26,
        3.19, 3.12, 3.05, 2.98, 2.9, 2.82, 2.75, 2.67, 2.58, 2.49,
        2.41, 2.32, 2.22, 2.13, 2.03, 1.92, 1.82, 1.71, 1.6, 1.48,
        1.36, 1.24, 1.11, 0.98, 0.84, 0.7, 0.56, 0.41, 0.25, 0.1,
    ),
    "AWMN": (
        12.0, 11.84, 11.68, 11.52, 11.36, 11.2, 11.04, 10.88, 10.72, 10.56,
        10.4, 10.25, 10.09, 9.93, 9.78, 9.63, 9.47, 9.32, 9.17, 9.02,
        8.87, 8.72, 8.58, 8.43, 8.29, 8.15, 8.01, 7.87, 7.73, 7.59,
        7.46, 7.33, 7.2, 7.07, 6.94, 6.82, 6.69, 6.57, 6.45, 6.33,
        6.21, 6.01, 5.98, 5.87, 5.76, 5.65, 5.55, 5.44, 5.34, 5.24,
        5.14, 5.04, 4.94, 4.84, 4.75, 4.66, 4.56, 4.47, 4.38, 4.29,
        4.21, 4.12, 4.03, 3.95, 3.86, 3.78, 3.69, 3.61, 3.53, 3.45,
        3.36, 3.28, 3.19, 3.11, 3.03, 2.94, 2.85, 2.76, 2.67, 2.58,
        2.49, 2.39, 2.3, 2.2, 2.1, 1.99, 1.88, 1.77, 1.66, 1.54,
        1.42, 1.29, 1.16, 1.02, 0.88, 0.73, 0.58, 0.42, 0.25, 0.1,
    ),
    "AWMS": (
        0.93, 2.5, 3.94, 5.25, 6.45, 7.54, 8.52, 9.4, 10.19, 10.89,
        11.5, 12.04, 12.51, 12.9, 13.23, 13.5, 13.72, 13.88, 13.99, 14.07,
        14.1, 14.09, 14.05, 13.98, 13.88, 13.75, 13.6, 13.43, 13.25, 13.05,
        12.83, 12.61, 12.37, 12.13, 11.88, 11.63, 11.37, 11.12, 10.86, 10.6,
        10.35, 10.09, 9.85, 9.6, 9.36, 9.13, 8.9, 8.68, 8.47, 8.26,
        8.07, 7.87, 7.69, 7.52, 7.35, 7.19, 7.03, 6.89, 6.75, 6.62,
        6.49, 6.37, 6.26, 6.15, 6.04, 5.94, 5.84, 5.75, 5.65, 5.56,
        5.47, 5.38, 5.29, 5.2, 5.11, 5.01, 4.92, 4.82, 4.71, 4.6,
        4.49, 4.36, 4.24, 4.1, 3.96, 3.81, 3.65, 3.48, 3.3, 3.11,
        2.92, 2.71, 2.49, 2.26, 2.02, 1.76, 1.5, 1.22, 0.94, 0.64,
    ),
    "AWPB": (
        55.99, 55.99, 55.99, 55.99, 55.99, 55.99, 55.99, 55.99, 55.99, 55.99,
        53.79, 51.81, 49.99, 48.31, 46.75, 45.28, 43.91, 42.62, 41.39, 40.22,
        39.1, 38.02, 36.99, 36.0, 35.04, 34.11, 33.21, 32.34, 31.49, 30.65,
        29.84, 29.04, 28.27, 27.5, 26.75, 26.01, 25.29, 24.57, 23.87, 23.17,
        22.49, 21.81, 21.15, 20.49, 19.84, 19.21, 18.58, 17.97, 17.37, 16.77,
        16.19, 15.63, 15.08, 14.54, 14.01, 13.51, 13.01, 12.53, 12.07, 11.62,
        11.19, 10.77, 10.36, 9.97, 9.59, 9.23, 8.87, 8.53, 8.2, 7.88,
        7.57, 7.27, 6.97, 6.69, 6.41, 6.14, 5.88, 5.62, 5.36, 5.11,
        4.87, 4.63, 4.39, 4.15, 3.92, 3.68, 3.45, 3.21, 2.98, 2.74,
        2.49, 2.24, 1.98, 1.72, 1.44, 1.16, 0.87, 0.57, 0.28, 0.1,
    ),
    "AWPC": (
        172.62, 165.75, 159.1, 152.67, 146.46, 140.45, 134.64, 129.03, 123.61, 118.38,
        113.34, 108.48, 103.79, 99.27, 94.93, 90.74, 86.71, 82.84, 79.11, 75.53,
        72.09, 68.79, 65.63, 62.59, 59.68, 56.9, 54.23, 51.68, 49.24, 46.91,
        44.68, 42.56, 40.53, 38.6, 36.76, 35.0, 33.33, 31.75, 30.24, 28.81,
        27.45, 26.16, 24.94, 23.78, 22.68, 21.64, 20.66, 19.74, 18.86, 18.03,
        17.25, 16.51, 15.82, 15.16, 14.54, 13.96, 13.41, 12.89, 12.4, 11.94,
        11.5, 11.08, 10.69, 10.32, 9.96, 9.62, 9.3, 8.99, 8.69, 8.4,
        8.12, 7.85, 7.59, 7.33, 7.08, 6.83, 6.58, 6.33, 6.08, 5.84,
        5.59, 5.34, 5.09, 4.83, 4.57, 4.31, 4.04, 3.76, 3.48, 3.19,
        2.9, 2.6, 2.29, 1.98, 1.66, 1.33, 0.99, 0.65, 0.3, 0.1,
    ),
    "AWPN": (
        1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0,
        1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0,
        1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0,
        1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0,
        1000.0, 1000.0, 1000.0, 1000.0, 953.05, 881.09, 813.39, 749.78, 690.09, 634.14,
        581.77, 532.83, 487.16, 444.61, 405.02, 368.26, 334.18, 302.64, 273.51, 246.67,
        221.97, 199.31, 178.56, 159.6, 142.33, 126.63, 112.4, 99.54, 87.96, 77.55,
        68.24, 59.92, 52.53, 45.98, 40.2, 35.11, 30.65, 26.75, 23.35, 20.4,
        17.85, 15.63, 13.72, 12.06, 10.61, 9.35, 8.24, 7.25, 6.37, 5.56,
        4.82, 4.12, 3.47, 2.86, 2.28, 1.74, 1.24, 0.79, 0.4, 0.1,
    ),
    "AWPS": (
        1014.82, 969.72, 926.16, 884.11, 843.54, 804.41, 766.68, 730.32, 695.3, 661.58,
        629.14, 597.93, 567.92, 539.09, 511.41, 484.83, 459.34, 434.89, 411.47, 389.04,
        367.58, 347.05, 327.43, 308.69, 290.8, 273.73, 257.47, 241.98, 227.24, 213.22,
        199.9, 187.26, 175.27, 163.91, 153.15, 142.97, 133.36, 124.28, 115.73, 107.66,
        100.08, 92.95, 86.26, 79.99, 74.12, 68.63, 63.5, 58.73, 54.27, 50.14,
        46.3, 42.74, 39.44, 36.4, 33.59, 31.0, 28.63, 26.45, 24.45, 22.62,
        20.95, 19.43, 18.05, 16.79, 15.64, 14.61, 13.66, 12.81, 12.03, 11.33,
        10.68, 10.09, 9.55, 9.06, 8.6, 8.17, 7.76, 7.38, 7.02, 6.66,
        6.32, 5.98, 5.65, 5.31, 4.98, 4.64, 4.31, 3.96, 3.62, 3.27,
        2.92, 2.57, 2.22, 1.87, 1.53, 1.2, 0.87, 0.57, 0.28, 0.1,
    ),
    "AWSA": (
        34.0, 33.56, 29.22, 26.55, 24.61, 23.11, 21.89, 20.87, 19.99, 18.45,
        17.83, 17.26, 16.73, 16.25, 15.8, 15.38, 14.98, 14.61, 14.26, 13.93,
        13.61, 13.3, 13.01, 12.73, 12.47, 12.21, 11.96, 11.72, 11.49, 11.26,
        11.04, 10.83, 10.62, 10.42, 10.23, 10.03, 9.85, 9.67, 9.49, 9.31,
        9.14, 8.97, 8.81, 8.65, 8.49, 8.33, 8.18, 8.02, 7.87, 7.73,
        7.58, 7.44, 7.29, 7.15, 7.01, 6.88, 6.74, 6.61, 6.47, 6.34,
        6.21, 6.07, 5.94, 5.81, 5.68, 5.55, 5.43, 5.3, 5.17, 5.04,
        4.91, 4.78, 4.65, 4.52, 4.39, 4.26, 4.13, 4.0, 3.86, 3.73,
        3.59, 3.45, 3.31, 3.17, 3.02, 2.87, 2.71, 2.56, 2.39, 2.22,
        2.05, 1.87, 1.68, 1.48, 1.27, 1.04, 0.8, 0.55, 0.28, 0.1,
    ),
    "AWSB": (
        55.99, 55.99, 55.99, 55.99, 55.99, 55.99, 55.99, 55.99, 55.99, 55.99,
        53.79, 51.81, 49.99, 48.31, 46.75, 45.28, 43.91, 42.62, 41.39, 40.22,
        39.1, 38.02, 36.99, 36.0, 35.04, 34.11, 33.21, 32.34, 31.49, 30.65,
        29.84, 29.04, 28.27, 27.5, 26.75, 26.01, 25.29, 24.57, 23.87, 23.17,
        22.49, 21.81, 21.15, 20.49, 19.84, 19.21, 18.58, 17.97, 17.37, 16.77,
        16.19, 15.63, 15.08, 14.54, 14.01, 13.51, 13.01, 12.53, 12.07, 11.62,
        11.19, 10.77, 10.36, 9.97, 9.59, 9.23, 8.87, 8.53, 8.2, 7.88,
        7.57, 7.27, 6.97, 6.69, 6.41, 6.14, 5.88, 5.62, 5.36, 5.11,
        4.87, 4.63, 4.39, 4.15, 3.92, 3.68, 3.45, 3.21, 2.98, 2.74,
        2.49, 2.24, 1.98, 1.72, 1.44, 1.16, 0.87, 0.57, 0.28, 0.1,
    ),
    "AWSC": (
        28.16, 28.16, 28.16, 28.16, 28.16, 28.16, 28.16, 28.16, 28.16, 28.16,
        27.17, 26.27, 25.45, 24.69, 23.98, 23.33, 22.72, 22.14, 21.59, 21.08,
        20.58, 20.12, 19.67, 19.24, 18.82, 18.43, 18.04, 17.67, 17.32, 16.97,
        16.63, 16.31, 15.99, 15.68, 15.38, 15.08, 14.79, 14.51, 14.24, 13.97,
        13.7, 13.44, 13.18, 12.93, 12.68, 12.44, 12.2, 11.96, 11.73, 11.5,
        11.27, 11.05, 10.82, 10.6, 10.38, 10.16, 9.95, 9.74, 9.52, 9.31,
        9.1, 8.89, 8.69, 8.48, 8.27, 8.07, 7.86, 7.65, 7.45, 7.24,
        7.04, 6.83, 6.62, 6.42, 6.21, 6.0, 5.79, 5.58, 5.36, 5.15,
        4.93, 4.71, 4.48, 4.26, 4.03, 3.8, 3.56, 3.32, 3.07, 2.82,
        2.57, 2.3, 2.04, 1.76, 1.48, 1.2, 0.91, 0.61, 0.3, 0.1,
    ),
    "AWSN": (
        394.54, 394.54, 394.54, 394.54, 394.54, 394.54, 394.54, 394.54, 394.54, 394.54,
        338.91, 293.01, 254.73, 222.61, 195.56, 172.76, 153.53, 137.32, 123.65, 112.08,
        102.26, 93.88, 86.68, 80.45, 75.02, 70.24, 66.02, 62.26, 58.89, 55.85,
        53.09, 50.57, 48.26, 46.14, 44.17, 42.35, 40.65, 39.06, 37.57, 36.17,
        34.85, 33.6, 32.42, 31.29, 30.22, 29.2, 28.22, 27.28, 26.39, 25.52,
        24.69, 23.89, 23.12, 22.37, 21.65, 20.94, 20.26, 19.6, 18.96, 18.33,
        17.72, 17.12, 16.53, 15.96, 15.4, 14.85, 14.31, 13.78, 13.26, 12.75,
        12.25, 11.75, 11.26, 10.77, 10.29, 9.82, 9.35, 8.88, 8.42, 7.97,
        7.52, 7.07, 6.62, 6.18, 5.75, 5.32, 4.89, 4.47, 4.05, 3.64,
        3.24, 2.84, 2.45, 2.07, 1.7, 1.34, 0.99, 0.65, 0.31, 0.1,
    ),
    "AWSS": (
        24.1, 24.1, 24.1, 24.1, 24.1, 24.1, 24.1, 24.1, 24.1, 24.1,
        23.17, 22.34, 21.58, 20.9, 20.27, 19.69, 19.15, 18.64, 18.17, 17.72,
        17.3, 16.9, 16.52, 16.16, 15.81, 15.48, 15.16, 14.85, 14.55, 14.27,
        13.99, 13.73, 13.47, 13.21, 12.97, 12.73, 12.5, 12.27, 12.05, 11.84,
        11.62, 11.42, 11.21, 11.01, 10.82, 10.63, 10.44, 10.25, 10.07, 9.89,
        9.71, 9.53, 9.36, 9.19, 9.02, 8.85, 8.68, 8.51, 8.35, 8.19,
        8.02, 7.86, 7.7, 7.54, 7.38, 7.22, 7.06, 6.9, 6.74, 6.58,
        6.42, 6.26, 6.1, 5.94, 5.78, 5.61, 5.45, 5.28, 5.11, 4.93,
        4.76, 4.58, 4.39, 4.2, 4.01, 3.81, 3.6, 3.39, 3.16, 2.93,
        2.68, 2.41, 2.13, 1.83, 1.52, 1.19, 0.86, 0.54, 0.25, 0.1,
    ),
}

# Mapping of 0-based CMAQ M0(1..23) pairs to ZSR table keys (None -> 1e5, negligible water)
_ZSR_PAIR_KEYS: tuple[str | None, ...] = (
    "AWSC",  # 0:  NaCl
    "AWSS",  # 1:  Na2SO4
    "AWSN",  # 2:  NaNO3
    "AWAS",  # 3:  (NH4)2SO4
    "AWAN",  # 4:  NH4NO3
    "AWAC",  # 5:  NH4Cl
    "AWSA",  # 6:  2H-SO4 (H2SO4)
    "AWSA",  # 7:  H-HSO4
    "AWAB",  # 8:  NH4HSO4
    None,    # 9:  HNO3 (1e5)
    None,    # 10: HCl (1e5)
    "AWSB",  # 11: NaHSO4
    "AWLC",  # 12: (NH4)3H(SO4)2
    None,    # 13: CaSO4 (1e5, insoluble)
    "AWCN",  # 14: Ca(NO3)2
    "AWCC",  # 15: CaCl2
    "AWPS",  # 16: K2SO4
    "AWPB",  # 17: KHSO4
    "AWPN",  # 18: KNO3
    "AWPC",  # 19: KCl
    "AWMS",  # 20: MgSO4
    "AWMN",  # 21: Mg(NO3)2
    "AWMC",  # 22: MgCl2
)


def _compute_pchip_slopes_uniform(y: np.ndarray, h: float = 0.01) -> np.ndarray:
    """Fritsch-Carlson monotone PCHIP slopes on a uniform grid of spacing ``h``.

    Args:
        y: Tabulated values, shape ``(n_curves, n_knots)``.
        h: Uniform knot spacing (``0.01`` for CMAQ ZSR tables).

    Returns:
        Slopes ``dy/dx`` at each knot, shape ``(n_curves, n_knots)``.
    """
    n_curves, n = y.shape
    delta = (y[:, 1:] - y[:, :-1]) / h  # (n_curves, n - 1)
    d = np.zeros_like(y)

    # Interior knots: harmonic mean when adjacent secants share sign, else 0
    d_left = delta[:, :-1]
    d_right = delta[:, 1:]
    same_sign = (d_left * d_right) > 0.0
    denom = np.where(same_sign, d_left + d_right, 1.0)
    d[:, 1:-1] = np.where(same_sign, 2.0 * d_left * d_right / denom, 0.0)

    # One-sided shape-preserving endpoint slopes
    def _endpoint_slope(d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        s = 1.5 * d0 - 0.5 * d1
        s = np.where(np.sign(s) != np.sign(d0), 0.0, s)
        s = np.where(
            (np.sign(d0) != np.sign(d1)) & (np.abs(s) > 3.0 * np.abs(d0)),
            3.0 * d0,
            s,
        )
        return s

    d[:, 0] = _endpoint_slope(delta[:, 0], delta[:, 1])
    d[:, -1] = _endpoint_slope(delta[:, -1], delta[:, -2])
    return d


def _build_zsr_pchip_tables() -> tuple[jax.Array, jax.Array]:
    """Assemble ``(23, 100)`` ZSR knot values and scaled PCHIP slopes ``h * d``."""
    vals = np.full((N_PAIR, 100), 1.0e5, dtype=np.float64)
    for i, key in enumerate(_ZSR_PAIR_KEYS):
        if key is not None:
            vals[i] = np.asarray(_ZSR_RAW[key], dtype=np.float64)
    slopes_h = 0.01 * _compute_pchip_slopes_uniform(vals, h=0.01)
    return jnp.asarray(vals, dtype=jnp.float64), jnp.asarray(slopes_h, dtype=jnp.float64)


_ZSR_VALS, _ZSR_SLOPES_H = _build_zsr_pchip_tables()


# ---------------------------------------------------------------------------
# AD-safe double-where primitives
# ---------------------------------------------------------------------------
def _safe_clip(x: jax.Array, lo: float, hi: float) -> jax.Array:
    """Clamp ``x`` to ``[lo, hi]`` with exact zero gradient outside ``[lo, hi]``.

    Uses inclusive bounds ``>= lo`` and ``<= hi`` so one-sided interior
    derivatives are preserved at exact endpoints (e.g., ``RH = 0.01`` or ``1.0``).
    """
    x_lo = jnp.where(x >= lo, x, lo)
    return jnp.where(x_lo <= hi, x_lo, hi)


def _clip_nonneg(x: jax.Array) -> jax.Array:
    """Clamp ``x`` to ``[0, +inf)`` preserving exact right-sided derivative ``1.0`` at ``0.0``."""
    return jnp.where(x >= 0.0, x, 0.0)


def _safe_min_nonneg(a: jax.Array, b: jax.Array) -> jax.Array:
    """AD-safe ``min(a, b)`` for non-negative inputs with exact ``0.0`` gradient at ``(0, 0)``.

    Avoids JAX's ``0.5`` tie-breaking subgradient when both pairing partners are
    zero (e.g., ``Ca = 0, Cl = 0`` in ``L9`` or ``frnh4 = 0, Cl = 0`` in ``O7``),
    while preserving exact right-sided derivatives for ``(0, >0)`` and ``(>0, 0)``.
    """
    return jnp.where((a <= 0.0) & (b <= 0.0), 0.0, jnp.minimum(a, b))


def _safe_log(x: jax.Array, floor: float = W_MIN) -> jax.Array:
    """AD-safe ``log(max(x, floor))`` (never evaluates ``log`` on ``<= floor``)."""
    mask = x > floor
    safe_x = jnp.where(mask, x, 1.0)
    return jnp.where(mask, jnp.log(safe_x), float(np.log(floor)))


def _safe_exp(z: jax.Array, lo: float = -300.0, hi: float = 300.0) -> jax.Array:
    """AD-safe ``exp(clip(z, lo, hi))`` preventing float64 overflow/underflow NaNs."""
    return jnp.exp(_safe_clip(z, lo, hi))


def _sigmoid_and_deriv(z: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Overflow-safe ``(sigma(z), sigma(-z), sigma'(z))``."""
    s_pos = jax.nn.sigmoid(z)
    s_neg = jax.nn.sigmoid(-z)
    return s_pos, s_neg, s_pos * s_neg


# ---------------------------------------------------------------------------
# Output PyTree container
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "gas",
        "aerliq",
        "aersld",
        "water",
        "h_plus",
        "ph",
        "ionic",
        "gama",
        "residual_norm",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class IsorropiaResult:
    """Metastable ISORROPIA II thermodynamic equilibrium result.

    Attributes:
        gas: Equilibrium gas concentrations ``(NH3, HNO3, HCl)``,
            shape ``(..., 3)`` ``[mol m^-3]``.
        aerliq: Liquid aerosol species matching CMAQ ``AERLIQ(1..15)`` ordering
            ``(H+, Na+, NH4+, Cl-, SO4^2-, HSO4-, NO3-, H2O, NH3(aq), HCl(aq),
            HNO3(aq), OH-, Ca^2+, K+, Mg^2+)``, shape ``(..., 15)`` ``[mol m^-3]``,
            where ``aerliq[..., 7] = water * 1e3 / 18.0``.
        aersld: Solid aerosol species matching CMAQ ``AERSLD(1..19)`` ordering,
            shape ``(..., 19)`` ``[mol m^-3]`` (only ``aersld[..., 9] = CaSO4(s)``
            is non-zero in metastable mode).
        water: Aerosol liquid water content ``W``, shape ``(...,)`` ``[kg H2O m^-3]``.
        h_plus: Equilibrium aqueous ``H+`` concentration (``aerliq[..., 0]``),
            shape ``(...,)`` ``[mol m^-3]``.
        ph: Aerosol aqueous pH ``-log10([H+] / W)``, shape ``(...,)`` ``[1]``.
        ionic: Clamped aqueous ionic strength ``I`` in ``[1e-12, 100.0]``,
            shape ``(...,)`` ``[mol kg^-1]``.
        gama: Mean ionic activity coefficients matching CMAQ ``GAMA(1..23)``,
            shape ``(..., 23)`` ``[1]``.
        residual_norm: Converged equilibrium residual ``||F(x*, theta)||_inf``,
            shape ``(...,)`` ``[1]``.
    """

    gas: jax.Array
    aerliq: jax.Array
    aersld: jax.Array
    water: jax.Array
    h_plus: jax.Array
    ph: jax.Array
    ionic: jax.Array
    gama: jax.Array
    residual_norm: jax.Array


# ---------------------------------------------------------------------------
# Equilibrium constants (CMAQ isocom.f INIT4, continuous across 298 K)
# ---------------------------------------------------------------------------
def calc_equilibrium_log_constants(
    temp: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute natural logs of CMAQ ``INIT4`` aqueous/gas equilibrium constants.

    Args:
        temp: Ambient temperature, shape ``(...,)`` ``[K]``.

    Returns:
        Tuple ``(ln_k1, ln_k21, ln_k22, ln_k3, ln_k32, ln_k4, ln_k42, ln_kw)``
        each of shape ``(...,)`` ``[1]``, corresponding to:
        - ``K1``  (``HSO4- <-> H+ + SO4^2-``) ``[mol kg^-1]``
        - ``K21`` (``NH3(g) <-> NH3(aq)``) ``[mol kg^-1 atm^-1]``
        - ``K22`` (``NH3(aq) <-> NH4+ + OH-``) ``[mol kg^-1]``
        - ``K3``  (``HCl(g) <-> H+ + Cl-``) ``[mol^2 kg^-2 atm^-1]``
        - ``K32`` (``HCl(aq) <-> H+ + Cl-``) ``[mol kg^-1]``
        - ``K4``  (``HNO3(g) <-> H+ + NO3-``) ``[mol^2 kg^-2 atm^-1]``
        - ``K42`` (``HNO3(aq) <-> H+ + NO3-``) ``[mol kg^-1]``
        - ``Kw``  (``H2O <-> H+ + OH-``) ``[mol^2 kg^-2]``
    """
    t_safe = _safe_clip(temp, 150.0, 400.0)
    t0t = T0_ISO / t_safe
    dtm1 = t0t - 1.0
    coef = 1.0 + jnp.log(t0t) - t0t

    ln_k1 = float(np.log(1.015e-2)) + 8.85 * dtm1 + 25.140 * coef
    ln_k21 = float(np.log(57.639)) + 13.79 * dtm1 - 5.393 * coef
    ln_k22 = float(np.log(1.805e-5)) - 1.50 * dtm1 + 26.920 * coef
    ln_k3 = float(np.log(1.971e6)) + 30.20 * dtm1 + 19.910 * coef
    ln_k31 = float(np.log(2.500e3)) + 30.20 * dtm1 + 19.910 * coef
    ln_k4 = float(np.log(2.511e6)) + 29.17 * dtm1 + 16.830 * coef
    ln_k41 = float(np.log(2.100e5)) + 29.17 * dtm1 + 16.830 * coef
    ln_kw = float(np.log(1.010e-14)) - 22.52 * dtm1 + 26.920 * coef

    ln_k32 = ln_k3 - ln_k31  # constant ln(788.4)
    ln_k42 = ln_k4 - ln_k41  # constant ln(2.511e6 / 2.100e5)
    return ln_k1, ln_k21, ln_k22, ln_k3, ln_k32, ln_k4, ln_k42, ln_kw


# ---------------------------------------------------------------------------
# ZSR single-solute molalities & branchless CMAQ ion pairing
# ---------------------------------------------------------------------------
def calc_zsr_m0(rh: jax.Array) -> jax.Array:
    """Evaluate CMAQ ``BLKISO`` ZSR single-solute molalities ``M0(1..23)``.

    Uses C1 monotone PCHIP cubic Hermite interpolation over the exact 100-point
    CMAQ ``BLKISO`` tables on ``RH = 0.01, 0.02, ..., 1.00`` (bit-exact at all
    1% RH knots, continuously differentiable between knots, and safely clamped
    outside ``[0.01, 1.00]``).

    Args:
        rh: Fractional relative humidity, shape ``(...,)`` ``[1]``.

    Returns:
        Single-solute molalities ``M0``, shape ``(..., 23)`` ``[mol kg^-1]``.
    """
    rh_c = _safe_clip(rh, RH_ZSR_MIN, RH_ZSR_MAX)
    u = (rh_c - 0.01) * 100.0  # in [0, 99]
    idx = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, 98)
    t = u - idx.astype(jnp.float64)
    t2 = t * t
    t3 = t2 * t

    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2

    # Gather (..., 23) along knot axis 1 of (23, 100)
    y0 = _ZSR_VALS[:, idx]  # (23, ...)
    y1 = _ZSR_VALS[:, idx + 1]
    m0 = _ZSR_SLOPES_H[:, idx]
    m1 = _ZSR_SLOPES_H[:, idx + 1]

    res = (
        h00[None, ...] * y0
        + h10[None, ...] * m0
        + h01[None, ...] * y1
        + h11[None, ...] * m1
    )
    # Move pair axis 0 -> last axis (..., 23)
    res = jnp.moveaxis(res, 0, -1)
    return jnp.maximum(res, 0.1)


def _pair_salts_branchless(
    m_na: jax.Array,
    so4_tot: jax.Array,
    m_nh4: jax.Array,
    m_no3: jax.Array,
    m_cl: jax.Array,
    ca_tot: jax.Array,
    m_k: jax.Array,
    m_mg: jax.Array,
    w_regime: jax.Array | None = None,
    mode_reverse: bool = False,
) -> jax.Array:
    """Compute CMAQ metastable ZSR salt pairs ``MOLALR(1..23)`` branchlessly.

    Covers all 14 CMAQ metastable regimes via the 5 unified 8-component regimes
    (``O7/V7``, ``M8/U8``, ``P13/W13``, ``L9``, ``K4``), selected with
    division-free multiplicative inequalities (safe at ``so4_tot = 0``).

    Note on reverse-mode ``SULRATW`` boundary:
        CMAQ ``ISRP4R`` uses a dynamic ``SULRATW <= 2.0`` via ``GETASR(FRSO4, RH)``
        which drops below 2.0 at very low sulfate (``SO4 <= 1e-7 mol m^-3``).
        Here we intentionally use the fixed thermodynamic boundary ``2.0`` so
        Forward and Reverse share identical, smooth ZSR boundaries (differing by
        ~1.5% in ZSR water only inside the narrow ``SULRATW <= SO4RAT < 2`` band).

    Note on residual ``Ca^2+`` outside ``P13/W13``:
        When ``Ca > SO4`` while ``CRRAT = (Ca + K + Mg) / SO4 <= 2`` (possible in
        ``O7/V7``, ``M8/U8``, ``L9``), any residual ``ca_free0 = max(ca_tot - caso4, 0)``
        is paired with remaining free ``NO3-`` / ``Cl-`` into ``Ca(NO3)2`` and
        ``CaCl2`` so ZSR water does not collapse to ``W_MIN = 1e-20``. Whenever
        ``Ca <= SO4``, ``ca_free0 == 0`` and pairing is bit-identical to CMAQ.

    Args:
        m_na: Aqueous ``Na+``, shape ``()`` ``[mol m^-3]``.
        so4_tot: Total sulfate (``SO4^2- + HSO4- + CaSO4``), shape ``()`` ``[mol m^-3]``.
        m_nh4: Aqueous ``NH4+``, shape ``()`` ``[mol m^-3]``.
        m_no3: Aqueous ``NO3-``, shape ``()`` ``[mol m^-3]``.
        m_cl: Aqueous ``Cl-``, shape ``()`` ``[mol m^-3]``.
        ca_tot: Total calcium (``Ca^2+ + CaSO4``), shape ``()`` ``[mol m^-3]``.
        m_k: Aqueous ``K+``, shape ``()`` ``[mol m^-3]``.
        m_mg: Aqueous ``Mg^2+``, shape ``()`` ``[mol m^-3]``.
        w_regime: Optional ``(8,)`` ``[mol m^-3]`` reference vector used to
            evaluate CMAQ's ``SO4RAT / CRNARAT / CRRAT`` regime boundaries
            (forward mode passes total ``wi``; reverse mode uses ``None``).
        mode_reverse: If True, match CMAQ ``CALCW1A`` Cl-before-NO3 pairing order
            in the crustal-rich ``W13`` regime; otherwise match forward ``CALCP13``.

    Returns:
        Salt pair concentrations ``molalr``, shape ``(23,)`` ``[mol m^-3]``.
    """
    zero = jnp.zeros_like(so4_tot)
    if w_regime is None:
        r_na, r_so4, r_nh4, r_ca, r_k, r_mg = m_na, so4_tot, m_nh4, ca_tot, m_k, m_mg
    else:
        r_na = w_regime[IDX_NA]
        r_so4 = w_regime[IDX_SO4]
        r_nh4 = w_regime[IDX_NH4]
        r_ca = w_regime[IDX_CA]
        r_k = w_regime[IDX_K]
        r_mg = w_regime[IDX_MG]

    # Division-free CMAQ regime flags (exact match to ISRP4F / ISRP4R at SULRATW = 2)
    sum_cr = r_ca + r_k + r_mg
    sum_crna = r_na + sum_cr
    sum_cat = r_nh4 + sum_crna

    is_so4_poor = sum_cat >= 2.0 * r_so4
    is_crna_rich = sum_crna >= 2.0 * r_so4
    is_cr_rich = sum_cr > 2.0 * r_so4
    is_free_acid = sum_cat < r_so4

    # Shared insoluble CaSO4 precipitation
    caso4 = _safe_min_nonneg(ca_tot, so4_tot)
    so4_after_ca = _clip_nonneg(so4_tot - caso4)
    ca_free0 = _clip_nonneg(ca_tot - caso4)

    def _pair_ca_residual(
        ca_rem: jax.Array, no3_rem: jax.Array, cl_rem: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Pair residual free Ca^2+ with remaining NO3-/Cl- into Ca(NO3)2 and CaCl2."""
        if mode_reverse:
            cacl2_r = _safe_min_nonneg(ca_rem, 0.5 * cl_rem)
            ca_rem2 = _clip_nonneg(ca_rem - cacl2_r)
            cano32_r = _safe_min_nonneg(ca_rem2, 0.5 * no3_rem)
        else:
            cano32_r = _safe_min_nonneg(ca_rem, 0.5 * no3_rem)
            ca_rem2 = _clip_nonneg(ca_rem - cano32_r)
            cacl2_r = _safe_min_nonneg(ca_rem2, 0.5 * cl_rem)
        return cano32_r, cacl2_r

    # ---- Branch 1: O7 / V7 (sulfate-poor, Cr+Na-poor) ----
    k2so4_o = _safe_min_nonneg(0.5 * m_k, so4_after_ca)
    s_o = _clip_nonneg(so4_after_ca - k2so4_o)
    na2so4_o = _safe_min_nonneg(0.5 * m_na, s_o)
    s_o = _clip_nonneg(s_o - na2so4_o)
    mgso4_o = _safe_min_nonneg(m_mg, s_o)
    s_o = _clip_nonneg(s_o - mgso4_o)
    nh42so4_o = _safe_min_nonneg(s_o, 0.5 * m_nh4) if mode_reverse else s_o
    frnh4_o = _clip_nonneg(m_nh4 - 2.0 * nh42so4_o)
    nh4no3_o = _safe_min_nonneg(m_no3, frnh4_o)
    frnh4_o = _clip_nonneg(frnh4_o - nh4no3_o)
    nh4cl_o = _safe_min_nonneg(m_cl, frnh4_o)
    cano32_o, cacl2_o = _pair_ca_residual(
        ca_free0,
        _clip_nonneg(m_no3 - nh4no3_o),
        _clip_nonneg(m_cl - nh4cl_o),
    )

    # ---- Branch 2: M8 / U8 (sulfate-poor, Cr+Na-rich, Cr-poor) ----
    k2so4_m = _safe_min_nonneg(0.5 * m_k, so4_after_ca)
    s_m = _clip_nonneg(so4_after_ca - k2so4_m)
    mgso4_m = _safe_min_nonneg(m_mg, s_m)
    s_m = _clip_nonneg(s_m - mgso4_m)
    na2so4_m = _safe_min_nonneg(0.5 * m_na, s_m)
    frna_m = _clip_nonneg(m_na - 2.0 * na2so4_m)
    nano3_m = _safe_min_nonneg(frna_m, m_no3)
    frno3_m = _clip_nonneg(m_no3 - nano3_m)
    frna_m = _clip_nonneg(frna_m - nano3_m)
    nacl_m = _safe_min_nonneg(frna_m, m_cl)
    frcl_m = _clip_nonneg(m_cl - nacl_m)
    nh4no3_m = _safe_min_nonneg(m_nh4, frno3_m)
    frnh4_m = _clip_nonneg(m_nh4 - nh4no3_m)
    nh4cl_m = _safe_min_nonneg(frcl_m, frnh4_m)
    cano32_m, cacl2_m = _pair_ca_residual(
        ca_free0,
        _clip_nonneg(frno3_m - nh4no3_m),
        _clip_nonneg(frcl_m - nh4cl_m),
    )

    # ---- Branch 3: P13 / W13 (sulfate-poor, Cr+Na-rich, Cr-rich) ----
    k2so4_p = _safe_min_nonneg(0.5 * m_k, so4_after_ca)
    frk_p = _clip_nonneg(m_k - 2.0 * k2so4_p)
    s_p = _clip_nonneg(so4_after_ca - k2so4_p)
    mgso4_p = _safe_min_nonneg(m_mg, s_p)
    frmg_p = _clip_nonneg(m_mg - mgso4_p)
    nacl_p = _safe_min_nonneg(m_na, m_cl)
    frna_p = _clip_nonneg(m_na - nacl_p)
    frcl_p = _clip_nonneg(m_cl - nacl_p)
    frca_p = ca_free0
    frno3_p = m_no3

    if mode_reverse:
        # Match CMAQ CALCW1A ordering: CaCl2 -> Ca(NO3)2 -> MgCl2 -> Mg(NO3)2
        cacl2_p = _safe_min_nonneg(frca_p, 0.5 * frcl_p)
        frca_p = _clip_nonneg(frca_p - cacl2_p)
        frcl_p = _clip_nonneg(frcl_p - 2.0 * cacl2_p)
        cano32_p = _safe_min_nonneg(frca_p, 0.5 * frno3_p)
        frca_p = _clip_nonneg(frca_p - cano32_p)
        frno3_p = _clip_nonneg(frno3_p - 2.0 * cano32_p)
        mgcl2_p = _safe_min_nonneg(frmg_p, 0.5 * frcl_p)
        frmg_p = _clip_nonneg(frmg_p - mgcl2_p)
        frcl_p = _clip_nonneg(frcl_p - 2.0 * mgcl2_p)
        mgno32_p = _safe_min_nonneg(frmg_p, 0.5 * frno3_p)
        frmg_p = _clip_nonneg(frmg_p - mgno32_p)
        frno3_p = _clip_nonneg(frno3_p - 2.0 * mgno32_p)
    else:
        # Match CMAQ CALCP13 ordering: Ca(NO3)2 -> CaCl2 -> Mg(NO3)2 -> MgCl2
        cano32_p = _safe_min_nonneg(frca_p, 0.5 * frno3_p)
        frca_p = _clip_nonneg(frca_p - cano32_p)
        frno3_p = _clip_nonneg(frno3_p - 2.0 * cano32_p)
        cacl2_p = _safe_min_nonneg(frca_p, 0.5 * frcl_p)
        frca_p = _clip_nonneg(frca_p - cacl2_p)
        frcl_p = _clip_nonneg(frcl_p - 2.0 * cacl2_p)
        mgno32_p = _safe_min_nonneg(frmg_p, 0.5 * frno3_p)
        frmg_p = _clip_nonneg(frmg_p - mgno32_p)
        frno3_p = _clip_nonneg(frno3_p - 2.0 * mgno32_p)
        mgcl2_p = _safe_min_nonneg(frmg_p, 0.5 * frcl_p)
        frmg_p = _clip_nonneg(frmg_p - mgcl2_p)
        frcl_p = _clip_nonneg(frcl_p - 2.0 * mgcl2_p)

    nano3_p = _safe_min_nonneg(frna_p, frno3_p)
    frno3_p = _clip_nonneg(frno3_p - nano3_p)
    kcl_p = _safe_min_nonneg(frk_p, frcl_p)
    frk_p = _clip_nonneg(frk_p - kcl_p)
    frcl_p = _clip_nonneg(frcl_p - kcl_p)
    kno3_p = _safe_min_nonneg(frk_p, frno3_p)
    frno3_p = _clip_nonneg(frno3_p - kno3_p)
    nh4no3_p = _safe_min_nonneg(m_nh4, frno3_p)
    frnh4_p = _clip_nonneg(m_nh4 - nh4no3_p)
    nh4cl_p = _safe_min_nonneg(frcl_p, frnh4_p)

    # ---- Branch 4: L9 (sulfate-rich, no free acid: 1 <= R_SO4 < 2) ----
    k2so4_l = _safe_min_nonneg(0.5 * m_k, so4_after_ca)
    s_l = _clip_nonneg(so4_after_ca - k2so4_l)
    na2so4_l = _safe_min_nonneg(0.5 * m_na, s_l)
    s_l = _clip_nonneg(s_l - na2so4_l)
    mgso4_l = _safe_min_nonneg(m_mg, s_l)
    s_l = _clip_nonneg(s_l - mgso4_l)

    lc_0 = _safe_min_nonneg(m_nh4 / 3.0, s_l / 2.0)
    frs_l = _clip_nonneg(s_l - 2.0 * lc_0)
    frnh4_l = _clip_nonneg(m_nh4 - 3.0 * lc_0)

    # Excess NH4 converts LC -> (NH4)2SO4
    lc_a = _clip_nonneg(lc_0 - frnh4_l)
    nh42so4_a = 2.0 * _safe_min_nonneg(lc_0, frnh4_l)
    # Excess SO4 converts LC -> NH4HSO4, then Na2SO4 -> NaHSO4, then K2SO4 -> KHSO4
    nh4hso4_b = 3.0 * _safe_min_nonneg(frs_l, lc_0)
    lc_b = _clip_nonneg(lc_0 - frs_l)
    frs_rem1 = _clip_nonneg(frs_l - nh4hso4_b / 3.0)
    d_na = _safe_min_nonneg(frs_rem1, na2so4_l)
    nahso4_b = 2.0 * d_na
    na2so4_b = _clip_nonneg(na2so4_l - d_na)
    frs_rem2 = _clip_nonneg(frs_rem1 - d_na)
    d_k = _safe_min_nonneg(frs_rem2, k2so4_l)
    khso4_b = 2.0 * d_k
    k2so4_b = _clip_nonneg(k2so4_l - d_k)

    excess_nh4 = frnh4_l >= frs_l
    lc_l = jnp.where(excess_nh4, lc_a, lc_b)
    nh42so4_l = jnp.where(excess_nh4, nh42so4_a, 0.0)
    nh4hso4_l = jnp.where(excess_nh4, 0.0, nh4hso4_b)
    nahso4_l = jnp.where(excess_nh4, 0.0, nahso4_b)
    na2so4_lf = jnp.where(excess_nh4, na2so4_l, na2so4_b)
    khso4_l = jnp.where(excess_nh4, 0.0, khso4_b)
    k2so4_lf = jnp.where(excess_nh4, k2so4_l, k2so4_b)
    cano32_l, cacl2_l = _pair_ca_residual(ca_free0, m_no3, m_cl)

    # ---- Branch 5: K4 (sulfate-rich, free acid: R_SO4 < 1) ----
    nh4hso4_k = m_nh4
    nahso4_k = m_na
    khso4_k = m_k
    mgso4_k = m_mg
    h2so4_k = _clip_nonneg(so4_tot - m_nh4 - m_na - ca_tot - m_k - m_mg)

    # Pack each branch into (23,) and select cleanly with jnp.where
    def _pack(
        nacl=zero, na2so4=zero, nano3=zero, nh42so4=zero, nh4no3=zero, nh4cl=zero,
        h2so4=zero, nh4hso4=zero, nahso4=zero, lc=zero, cano32=zero, cacl2=zero,
        k2so4=zero, khso4=zero, kno3=zero, kcl=zero, mgso4=zero, mgno32=zero, mgcl2=zero,
    ) -> jax.Array:
        return jnp.stack(
            [
                nacl, na2so4, nano3, nh42so4, nh4no3, nh4cl,
                h2so4, zero, nh4hso4, zero, zero, nahso4, lc, zero,
                cano32, cacl2, k2so4, khso4, kno3, kcl, mgso4, mgno32, mgcl2,
            ]
        )

    pairs_o = _pack(
        na2so4=na2so4_o, nh42so4=nh42so4_o, nh4no3=nh4no3_o, nh4cl=nh4cl_o,
        cano32=cano32_o, cacl2=cacl2_o, k2so4=k2so4_o, mgso4=mgso4_o,
    )
    pairs_m = _pack(
        nacl=nacl_m, na2so4=na2so4_m, nano3=nano3_m, nh4no3=nh4no3_m, nh4cl=nh4cl_m,
        cano32=cano32_m, cacl2=cacl2_m, k2so4=k2so4_m, mgso4=mgso4_m,
    )
    pairs_p = _pack(
        nacl=nacl_p, nano3=nano3_p, nh4no3=nh4no3_p, nh4cl=nh4cl_p,
        cano32=cano32_p, cacl2=cacl2_p, k2so4=k2so4_p, kno3=kno3_p, kcl=kcl_p,
        mgso4=mgso4_p, mgno32=mgno32_p, mgcl2=mgcl2_p,
    )
    pairs_l = _pack(
        na2so4=na2so4_lf, nh42so4=nh42so4_l, nh4hso4=nh4hso4_l, nahso4=nahso4_l,
        lc=lc_l, cano32=cano32_l, cacl2=cacl2_l, k2so4=k2so4_lf, khso4=khso4_l, mgso4=mgso4_l,
    )
    pairs_k = _pack(
        h2so4=h2so4_k, nh4hso4=nh4hso4_k, nahso4=nahso4_k, khso4=khso4_k, mgso4=mgso4_k,
    )

    pairs_crna_rich = jnp.where(is_cr_rich, pairs_p, pairs_m)
    pairs_so4_poor = jnp.where(is_crna_rich, pairs_crna_rich, pairs_o)
    pairs_so4_rich = jnp.where(is_free_acid, pairs_k, pairs_l)
    return jnp.where(is_so4_poor, pairs_so4_poor, pairs_so4_rich)


# Exact CMAQ BLKISO AERSR table for GETASR (isocom.f:2761-2800)
_GETASR_SO4 = jnp.asarray(
    [
        1.0e-9, 2.5e-9, 5.0e-9, 7.5e-9, 1.0e-8,
        2.5e-8, 5.0e-8, 7.5e-8, 1.0e-7, 2.5e-7,
        5.0e-7, 7.5e-7, 1.0e-6, 5.0e-6,
    ],
    dtype=jnp.float64,
)
_GETASR_ASRAT = jnp.asarray(
    [
        [1.020464, 0.9998130, 0.9960167, 0.9984423, 1.004004, 1.010885, 1.018356, 1.026726, 1.034268, 1.043846,
         1.052933, 1.062230, 1.062213, 1.080050, 1.088350, 1.096603, 1.104289, 1.111745, 1.094662, 1.121594],
        [1.268909, 1.242444, 1.233815, 1.232088, 1.234020, 1.238068, 1.243455, 1.250636, 1.258734, 1.267543,
         1.276948, 1.286642, 1.293337, 1.305592, 1.314726, 1.323463, 1.333258, 1.343604, 1.344793, 1.355571],
        [1.431463, 1.405204, 1.395791, 1.393190, 1.394403, 1.398107, 1.403811, 1.411744, 1.420560, 1.429990,
         1.439742, 1.449507, 1.458986, 1.468403, 1.477394, 1.487373, 1.495385, 1.503854, 1.512281, 1.520394],
        [1.514464, 1.489699, 1.480686, 1.478187, 1.479446, 1.483310, 1.489316, 1.497517, 1.506501, 1.515816,
         1.524724, 1.533950, 1.542758, 1.551730, 1.559587, 1.568343, 1.575610, 1.583140, 1.590440, 1.596481],
        [1.567743, 1.544426, 1.535928, 1.533645, 1.535016, 1.539003, 1.545124, 1.553283, 1.561886, 1.570530,
         1.579234, 1.587813, 1.595956, 1.603901, 1.611349, 1.618833, 1.625819, 1.632543, 1.639032, 1.645276],
        [1.707390, 1.689553, 1.683198, 1.681810, 1.683490, 1.687477, 1.693148, 1.700084, 1.706917, 1.713507,
         1.719952, 1.726190, 1.731985, 1.737544, 1.742673, 1.747756, 1.752431, 1.756890, 1.761141, 1.765190],
        [1.785657, 1.771851, 1.767063, 1.766229, 1.767901, 1.771455, 1.776223, 1.781769, 1.787065, 1.792081,
         1.796922, 1.801561, 1.805832, 1.809896, 1.813622, 1.817292, 1.820651, 1.823841, 1.826871, 1.829745],
        [1.822215, 1.810497, 1.806496, 1.805898, 1.807480, 1.810684, 1.814860, 1.819613, 1.824093, 1.828306,
         1.832352, 1.836209, 1.839748, 1.843105, 1.846175, 1.849192, 1.851948, 1.854574, 1.857038, 1.859387],
        [1.844588, 1.834208, 1.830701, 1.830233, 1.831727, 1.834665, 1.838429, 1.842658, 1.846615, 1.850321,
         1.853869, 1.857243, 1.860332, 1.863257, 1.865928, 1.868550, 1.870942, 1.873208, 1.875355, 1.877389],
        [1.899556, 1.892637, 1.890367, 1.890165, 1.891317, 1.893436, 1.896036, 1.898872, 1.901485, 1.903908,
         1.906212, 1.908391, 1.910375, 1.912248, 1.913952, 1.915621, 1.917140, 1.918576, 1.919934, 1.921220],
        [1.928264, 1.923245, 1.921625, 1.921523, 1.922421, 1.924016, 1.925931, 1.927991, 1.929875, 1.931614,
         1.933262, 1.934816, 1.936229, 1.937560, 1.938769, 1.939951, 1.941026, 1.942042, 1.943003, 1.943911],
        [1.941205, 1.937060, 1.935734, 1.935666, 1.936430, 1.937769, 1.939359, 1.941061, 1.942612, 1.944041,
         1.945393, 1.946666, 1.947823, 1.948911, 1.949900, 1.950866, 1.951744, 1.952574, 1.953358, 1.954099],
        [1.948985, 1.945372, 1.944221, 1.944171, 1.944850, 1.946027, 1.947419, 1.948902, 1.950251, 1.951494,
         1.952668, 1.953773, 1.954776, 1.955719, 1.956576, 1.957413, 1.958174, 1.958892, 1.959571, 1.960213],
        [1.977193, 1.975540, 1.975023, 1.975015, 1.975346, 1.975903, 1.976547, 1.977225, 1.977838, 1.978401,
         1.978930, 1.979428, 1.979879, 1.980302, 1.980686, 1.981060, 1.981401, 1.981722, 1.982025, 1.982312],
    ],
    dtype=jnp.float64,
)


def _getasr_cmaq(so4i: jax.Array, rh: jax.Array) -> jax.Array:
    """Exact port of CMAQ ``GETASR(SO4I, RHI)`` (``isocom.f:2700-2740``)."""
    so4_sg = jax.lax.stop_gradient(jnp.maximum(so4i, W_MIN))
    rh_sg = jax.lax.stop_gradient(rh)
    rat = so4_sg / 1.0e-9
    a1 = jnp.trunc(jnp.log10(jnp.maximum(rat, 1.0e-30)))
    ia1 = jnp.trunc(rat / (2.5 * (10.0 ** a1)))
    inds = jnp.clip(jnp.trunc(4.0 * a1 + jnp.minimum(ia1, 4.0)).astype(jnp.int32), 0, 13)
    indr = jnp.clip(jnp.trunc(99.0 - rh_sg * 100.0).astype(jnp.int32), 0, 19)
    indsh = jnp.minimum(inds + 1, 13)
    so4_l = _GETASR_SO4[inds]
    so4_h = _GETASR_SO4[indsh]
    wf = _safe_clip((so4i - so4_l) / (so4_h - so4_l + 1.0e-7), 0.0, 1.0)
    return wf * _GETASR_ASRAT[indsh, indr] + (1.0 - wf) * _GETASR_ASRAT[inds, indr]


def _cmaq_rev_classify(
    waer: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
    *,
    try_liq: bool = True,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array, jax.Array,
    jax.Array, jax.Array, jax.Array,
]:
    """Classify reverse-mode aerosol into CMAQ ``ISRP1R..4R`` / ``GETSC`` subcases.

    Returns ``(wc, is_sys1, is_sys2, is_sys3, is_sys4, is_so4_poor, is_crna_rich,
    is_cr_rich, is_free_acid, sulratw, so4rat)``.
    """
    na0, so40, nh40, no30, cl0, ca0, k0, mg0 = (waer[i] for i in range(8))
    is_sys1 = (na0 + no30 + cl0 + ca0 + k0 + mg0) <= W_MIN
    is_sys2 = (~is_sys1) & ((na0 + cl0 + ca0 + k0 + mg0) <= W_MIN)
    is_sys3 = (~is_sys1) & (~is_sys2) & ((ca0 + k0 + mg0) <= W_MIN)
    is_sys4 = (ca0 + k0 + mg0) > W_MIN

    # CMAQ GETSC and INIT1..4 floor all components at TINY = 1e-20 before ratios
    wc = jnp.maximum(waer, W_MIN)
    na, so4, nh4, _, _, ca, k, mg = (wc[i] for i in range(8))

    t_safe = _safe_clip(temp, 150.0, 400.0)
    t_ne_298 = jnp.trunc(jax.lax.stop_gradient(t_safe)) != 298.0
    tcf = 1.0 / t_safe - 1.0 / 298.15
    dr_as = jnp.where(t_ne_298, 0.7997 * jnp.exp(80.0 * tcf), 0.7997)
    dr_an = jnp.where(t_ne_298, jnp.minimum(0.6183 * jnp.exp(852.0 * tcf), dr_as), 0.6183)
    dr_nacl = jnp.where(t_ne_298, 0.7528 * jnp.exp(25.0 * tcf), 0.7528)
    dr_nano3 = jnp.where(t_ne_298, 0.7379 * jnp.exp(304.0 * tcf), 0.7379)
    dr_nh4cl = jnp.where(t_ne_298, 0.7710 * jnp.exp(239.0 * tcf), 0.7710)
    dr_an3 = jnp.where(
        t_ne_298,
        jnp.minimum(dr_an, jnp.minimum(dr_nh4cl, jnp.minimum(dr_nano3, dr_nacl))),
        dr_an,
    )

    if try_liq:
        frso4_4 = jnp.maximum(so4 - 0.5 * na - ca - 0.5 * k - mg, W_MIN)
        sw4 = jnp.minimum((na + frso4_4 * _getasr_cmaq(frso4_4, rh) + ca + k + mg) / so4, 2.0)
        frso4_3 = jnp.maximum(so4 - 0.5 * na, W_MIN)
        sw3 = jnp.where(
            rh >= dr_an3,
            jnp.minimum((na + frso4_3 * _getasr_cmaq(frso4_3, rh)) / so4, 2.0),
            2.0,
        )
        sw2 = jnp.where(rh >= dr_an, _getasr_cmaq(so4, rh), 2.0)
        sw1 = jnp.where(rh >= dr_as, _getasr_cmaq(so4, rh), 2.0)
        sulratw = jnp.where(
            is_sys4, sw4, jnp.where(is_sys3, sw3, jnp.where(is_sys2, sw2, sw1))
        )
    else:
        sulratw = jnp.asarray(2.0, dtype=jnp.float64)

    so4rat_4 = (na + nh4 + ca + k + mg) / so4
    so4rat_3 = (na + nh4) / so4
    so4rat_12 = nh4 / so4
    so4rat = jnp.where(is_sys4, so4rat_4, jnp.where(is_sys3, so4rat_3, so4rat_12))

    crnarat = jnp.where(is_sys4, (na + ca + k + mg) / so4, jnp.where(is_sys3, na / so4, 0.0))
    crrat = jnp.where(is_sys4, (ca + k + mg) / so4, 0.0)

    is_so4_poor = so4rat >= sulratw
    is_crna_rich = crnarat >= 2.0
    is_cr_rich = is_sys4 & (crrat > 2.0)
    is_free_acid = so4rat < 1.0
    return (
        wc, is_sys1, is_sys2, is_sys3, is_sys4,
        is_so4_poor, is_crna_rich, is_cr_rich, is_free_acid, sulratw, so4rat,
    )


def _pair_salts_cmaq_reverse(
    waer: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
    *,
    try_liq: bool = True,
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Exact CMAQ v6.0 reverse-mode salt pairing (``CALC_H2O`` & ``ISRP1R..4R``).

    Matches ``mass_transfer.F:CALC_H2O`` and ``isorev.f`` (``CALCV1A``,
    ``CALCU1A``, ``CALCW1A``, ``CALCQ1A``, ``CALCR1A``, ``CALCL1A``, ``CALCK4``)
    across all 13 metastable subcases, including CMAQ's ``W13`` pairing quirks
    (no ``NH4NO3``/``NH4Cl``, ``CLFR = Cl - 2*CaCl2``, ``CMGSO4 = SO4FR``),
    absence of residual ``Ca`` pairing in ``V7``/``U8``/``L9``, and ``CALCL1A``'s
    ``KHSO4`` stoichiometry.
    """
    (
        wc, is_sys1, is_sys2, is_sys3, is_sys4,
        is_so4_poor, is_crna_rich, is_cr_rich, is_free_acid, sulratw, so4rat,
    ) = _cmaq_rev_classify(waer, rh, temp, try_liq=try_liq)
    m_na, so4_tot, m_nh4, m_no3, m_cl, ca_tot, m_k, m_mg = (wc[i] for i in range(8))
    zero = jnp.zeros_like(so4_tot)

    # Zero out species absent in lower-dimensional systems (ISRP1R/2R/3R)
    ca_s = jnp.where(is_sys4, ca_tot, 0.0)
    k_s = jnp.where(is_sys4, m_k, 0.0)
    mg_s = jnp.where(is_sys4, m_mg, 0.0)
    na_s = jnp.where(is_sys4 | is_sys3, m_na, 0.0)
    cl_s = jnp.where(is_sys4 | is_sys3, m_cl, 0.0)
    no3_s = jnp.where(is_sys4 | is_sys3 | is_sys2, m_no3, 0.0)

    caso4 = _safe_min_nonneg(ca_s, so4_tot)
    so4_after_ca = _clip_nonneg(so4_tot - caso4)
    ca_free0 = _clip_nonneg(ca_s - caso4)

    # ---- Branch 1: V7 / Q5 / N3 / S2 (sulfate-poor, Cr+Na-poor; NO residual Ca pairing) ----
    k2so4_v = _safe_min_nonneg(0.5 * k_s, so4_after_ca)
    s_v = _clip_nonneg(so4_after_ca - k2so4_v)
    na2so4_v = _safe_min_nonneg(0.5 * na_s, s_v)
    s_v = _clip_nonneg(s_v - na2so4_v)
    mgso4_v = _safe_min_nonneg(mg_s, s_v)
    s_v = _clip_nonneg(s_v - mgso4_v)
    nh42so4_v = jnp.where(
        is_sys4 | is_sys3,
        jnp.maximum(_safe_min_nonneg(s_v, 0.5 * m_nh4), W_MIN),
        _safe_min_nonneg(s_v, 0.5 * m_nh4),
    )
    frnh4_v = _clip_nonneg(m_nh4 - 2.0 * nh42so4_v)
    nh4no3_v = _safe_min_nonneg(frnh4_v, no3_s)
    frnh4_v = _clip_nonneg(frnh4_v - nh4no3_v)
    nh4cl_v = _safe_min_nonneg(frnh4_v, cl_s)

    # ---- Branch 2: U8 / R6 (sulfate-poor, Cr+Na-rich, Cr-poor; NO residual Ca pairing) ----
    k2so4_u = _safe_min_nonneg(0.5 * k_s, so4_after_ca)
    s_u = _clip_nonneg(so4_after_ca - k2so4_u)
    mgso4_u = _safe_min_nonneg(mg_s, s_u)
    s_u = _clip_nonneg(s_u - mgso4_u)
    na2so4_u = _clip_nonneg(s_u)  # CALCU1A / CALCR1A: CNA2SO4 = MAX(SO4FR, ZERO)
    frna_u = _clip_nonneg(na_s - 2.0 * na2so4_u)
    nano3_u = _safe_min_nonneg(frna_u, no3_s)
    frno3_u = _clip_nonneg(no3_s - nano3_u)
    frna_u = _clip_nonneg(frna_u - nano3_u)
    nacl_u = _safe_min_nonneg(frna_u, cl_s)
    frcl_u = _clip_nonneg(cl_s - nacl_u)
    nh4no3_u = _safe_min_nonneg(frno3_u, m_nh4)
    frnh4_u = _clip_nonneg(m_nh4 - nh4no3_u)
    nh4cl_u = _safe_min_nonneg(frcl_u, frnh4_u)

    # ---- Branch 3: W13 (CALCW1A / CALC_H2O:W13 exact CMAQ quirks) ----
    k2so4_w = _safe_min_nonneg(so4_after_ca, 0.5 * k_s)
    frk_w = _clip_nonneg(k_s - 2.0 * k2so4_w)
    s_w = _clip_nonneg(so4_after_ca - k2so4_w)
    mgso4_w = s_w  # CMAQ CALCW1A / CALC_H2O: CMGSO4 = SO4FR (unclamped by Mg)
    frmg_w = _clip_nonneg(mg_s - mgso4_w)
    nacl_w = _safe_min_nonneg(na_s, cl_s)
    frna_w = _clip_nonneg(na_s - nacl_w)
    frcl_w = _clip_nonneg(cl_s - nacl_w)
    cacl2_w = _safe_min_nonneg(ca_free0, 0.5 * frcl_w)
    frca_w = _clip_nonneg(ca_free0 - cacl2_w)
    # CMAQ CALCW1A L11920 / CALC_H2O L1643: CLFR = MAX(WAER(5) - 2*CCACL2, ZERO)
    frcl_w = _clip_nonneg(cl_s - 2.0 * cacl2_w)
    cano32_w = _safe_min_nonneg(frca_w, 0.5 * no3_s)
    frno3_w = _clip_nonneg(no3_s - 2.0 * cano32_w)
    mgcl2_w = _safe_min_nonneg(frmg_w, 0.5 * frcl_w)
    frmg_w = _clip_nonneg(frmg_w - mgcl2_w)
    frcl_w = _clip_nonneg(frcl_w - 2.0 * mgcl2_w)
    mgno32_w = _safe_min_nonneg(frmg_w, 0.5 * frno3_w)
    frno3_w = _clip_nonneg(frno3_w - 2.0 * mgno32_w)
    nano3_w = _safe_min_nonneg(frna_w, frno3_w)
    frno3_w = _clip_nonneg(frno3_w - nano3_w)
    kcl_w = _safe_min_nonneg(frk_w, frcl_w)
    frk_w = _clip_nonneg(frk_w - kcl_w)
    kno3_w = _safe_min_nonneg(frk_w, frno3_w)
    # CMAQ CALCW1A / CALC_H2O:W13 NEVER pairs NH4NO3 or NH4Cl!

    # ---- Branch 4: L9 / I6 / B4 (CALCL1A / CALC_H2O:L9 exact; NO residual Ca pairing) ----
    k2so4_l0 = _safe_min_nonneg(0.5 * k_s, so4_after_ca)
    s_l = _clip_nonneg(so4_after_ca - k2so4_l0)
    na2so4_l0 = _safe_min_nonneg(0.5 * na_s, s_l)
    s_l = _clip_nonneg(s_l - na2so4_l0)
    mgso4_l = _safe_min_nonneg(mg_s, s_l)
    s_l = _clip_nonneg(s_l - mgso4_l)
    lc_0 = _safe_min_nonneg(m_nh4 / 3.0, s_l / 2.0)
    frs_l = _clip_nonneg(s_l - 2.0 * lc_0)
    frnh4_l = _clip_nonneg(m_nh4 - 3.0 * lc_0)

    # Branch 4a: frs_l <= TINY -> convert LC to (NH4)2SO4
    lc_a = _clip_nonneg(lc_0 - frnh4_l)
    nh42so4_a = 2.0 * frnh4_l
    # Branch 4b: frnh4_l <= TINY -> convert LC to NH4HSO4, then Na2SO4 -> NaHSO4, K2SO4 -> KHSO4
    nh4hs4_b = 3.0 * _safe_min_nonneg(frs_l, lc_0)
    lc_b = _clip_nonneg(lc_0 - frs_l)
    has_na2so4 = na2so4_l0 > W_MIN
    frs_1 = jnp.where(has_na2so4, _clip_nonneg(frs_l - nh4hs4_b / 3.0), frs_l)
    nahso4_b = jnp.where(has_na2so4, 2.0 * frs_1, 0.0)
    na2so4_b = jnp.where(has_na2so4, _clip_nonneg(na2so4_l0 - frs_1), na2so4_l0)
    has_k2so4 = k2so4_l0 > W_MIN
    # Exact CALCL1A L18620 & CALC_H2O L1700: subtracts CNH4HS4/3 again
    frs_2 = jnp.where(has_k2so4, _clip_nonneg(frs_1 - nh4hs4_b / 3.0), frs_1)
    khso4_b = jnp.where(has_k2so4, 2.0 * frs_2, 0.0)
    k2so4_b = jnp.where(has_k2so4, _clip_nonneg(k2so4_l0 - frs_2), k2so4_l0)

    is_4a = frs_l <= W_MIN
    is_4b = (~is_4a) & (frnh4_l <= W_MIN)
    lc_l = jnp.where(is_4a, lc_a, jnp.where(is_4b, lc_b, lc_0))
    nh42so4_l = jnp.where(is_4a, nh42so4_a, 0.0)
    nh4hs4_l = jnp.where(is_4b, nh4hs4_b, 0.0)
    nahso4_l = jnp.where(is_4b, nahso4_b, 0.0)
    na2so4_lf = jnp.where(is_4b, na2so4_b, na2so4_l0)
    khso4_l = jnp.where(is_4b, khso4_b, 0.0)
    k2so4_lf = jnp.where(is_4b, k2so4_b, k2so4_l0)

    # ---- Branch 5: K4 / J3 / C2 (free acid) ----
    nh4hs4_k = m_nh4
    nahso4_k = na_s
    khso4_k = k_s
    mgso4_k = mg_s
    h2so4_k = _clip_nonneg(so4_tot - m_nh4 - na_s - ca_s - k_s - mg_s)

    def _pack(
        nacl=zero, na2so4=zero, nano3=zero, nh42so4=zero, nh4no3=zero, nh4cl=zero,
        h2so4=zero, nh4hso4=zero, nahso4=zero, lc=zero, cano32=zero, cacl2=zero,
        k2so4=zero, khso4=zero, kno3=zero, kcl=zero, mgso4=zero, mgno32=zero, mgcl2=zero,
    ) -> jax.Array:
        return jnp.stack(
            [
                nacl, na2so4, nano3, nh42so4, nh4no3, nh4cl,
                h2so4, zero, nh4hso4, zero, zero, nahso4, lc, zero,
                cano32, cacl2, k2so4, khso4, kno3, kcl, mgso4, mgno32, mgcl2,
            ]
        )

    pairs_v = _pack(
        na2so4=na2so4_v, nh42so4=nh42so4_v, nh4no3=nh4no3_v, nh4cl=nh4cl_v,
        k2so4=k2so4_v, mgso4=mgso4_v,
    )
    pairs_u = _pack(
        nacl=nacl_u, na2so4=na2so4_u, nano3=nano3_u, nh4no3=nh4no3_u, nh4cl=nh4cl_u,
        k2so4=k2so4_u, mgso4=mgso4_u,
    )
    pairs_w = _pack(
        nacl=nacl_w, nano3=nano3_w, cano32=cano32_w, cacl2=cacl2_w,
        k2so4=k2so4_w, kno3=kno3_w, kcl=kcl_w, mgso4=mgso4_w, mgno32=mgno32_w, mgcl2=mgcl2_w,
    )
    pairs_l = _pack(
        na2so4=na2so4_lf, nh42so4=nh42so4_l, nh4hso4=nh4hs4_l, nahso4=nahso4_l,
        lc=lc_l, k2so4=k2so4_lf, khso4=khso4_l, mgso4=mgso4_l,
    )
    pairs_k = _pack(
        h2so4=h2so4_k, nh4hso4=nh4hs4_k, nahso4=nahso4_k, khso4=khso4_k, mgso4=mgso4_k,
    )

    pairs_crna_rich = jnp.where(is_cr_rich, pairs_w, pairs_u)
    pairs_so4_poor = jnp.where(is_crna_rich, pairs_crna_rich, pairs_v)
    pairs_so4_rich = jnp.where(is_free_acid, pairs_k, pairs_l)
    pairs = jnp.where(is_so4_poor, pairs_so4_poor, pairs_so4_rich)
    l_psis = (nh4hs4_l, lc_l, nahso4_l, na2so4_lf, nh42so4_l, k2so4_lf, mgso4_l, khso4_l)
    meta = (
        wc, is_sys1, is_sys2, is_sys3, is_sys4,
        is_so4_poor, is_crna_rich, is_cr_rich, is_free_acid, sulratw, so4rat, caso4,
        *l_psis,
    )
    return pairs, meta


def calc_zsr_water(
    m_comp: jax.Array,
    rh: jax.Array,
    w_regime: jax.Array | None = None,
    mode_reverse: bool = False,
    *,
    reverse_mode: str = "exact",
    temp: jax.Array | None = None,
) -> jax.Array:
    """Compute aerosol liquid water ``W`` via CMAQ ZSR mixing rule.

    Supports both single-cell ``(8,)`` and arbitrary leading batch dimensions
    ``(..., 8)``.

    Args:
        m_comp: Component aqueous+CaSO4 molar concentrations
            ``(Na, SO4_tot, NH4, NO3, Cl, Ca_tot, K, Mg)``,
            shape ``(..., 8)`` ``[mol m^-3]``.
        rh: Fractional relative humidity in ``(0, 1)``, shape ``(...,)`` ``[1]``.
        w_regime: Optional reference concentrations ``(..., 8)`` ``[mol m^-3]``
            for regime classification (defaults to ``m_comp``).
        mode_reverse: Whether to use reverse-mode salt pairing.
        reverse_mode: When ``mode_reverse=True``, ``'cmaq'`` matches CMAQ v6.0
            ``CALC_H2O`` / ``ISRP1R..4R`` salt pairing exactly; ``'exact'``
            keeps the branchless exact pairing. Forward mode (``mode_reverse=False``)
            is always unaffected.
        temp: Optional ambient temperature ``[K]`` used by ``reverse_mode='cmaq'``
            for temperature-adjusted deliquescence thresholds in ``GETSC``
            (defaults to ``298.15 K`` if omitted).

    Returns:
        Aerosol liquid water ``W``, shape ``(...,)`` ``[kg H2O m^-3]``,
        floored safely at ``W_MIN = 1e-20 kg m^-3``.
    """
    use_cmaq_rev = bool(mode_reverse) and (_normalize_reverse(reverse_mode) == "cmaq")
    m_comp = _clip_nonneg(jnp.asarray(m_comp, dtype=jnp.float64))
    rh = jnp.asarray(rh, dtype=jnp.float64)
    t_arr = jnp.asarray(298.15 if temp is None else temp, dtype=jnp.float64)

    def _single(
        mc: jax.Array, r: jax.Array, wr: jax.Array | None, t: jax.Array
    ) -> jax.Array:
        m0 = calc_zsr_m0(r)  # (23,)
        if use_cmaq_rev:
            pairs, _ = _pair_salts_cmaq_reverse(mc, r, t, try_liq=True)
        else:
            pairs = _pair_salts_branchless(
                mc[IDX_NA], mc[IDX_SO4], mc[IDX_NH4], mc[IDX_NO3],
                mc[IDX_CL], mc[IDX_CA], mc[IDX_K], mc[IDX_MG],
                w_regime=wr,
                mode_reverse=mode_reverse,
            )
        w_raw = jnp.sum(pairs / m0)
        return jnp.where(w_raw > W_MIN, w_raw, W_MIN)

    if m_comp.ndim == 1 and rh.ndim == 0 and t_arr.ndim == 0:
        return _single(m_comp, rh, w_regime, t_arr)

    batch_shape = jnp.broadcast_shapes(m_comp.shape[:-1], rh.shape, t_arr.shape)
    mc_b = jnp.broadcast_to(m_comp, batch_shape + (N_COMP,)).reshape(-1, N_COMP)
    rh_b = jnp.broadcast_to(rh, batch_shape).reshape(-1)
    t_b = jnp.broadcast_to(t_arr, batch_shape).reshape(-1)
    if w_regime is None:
        w_flat = jax.vmap(lambda mc, r, t: _single(mc, r, None, t))(mc_b, rh_b, t_b)
    else:
        wr_b = jnp.broadcast_to(
            jnp.asarray(w_regime, dtype=jnp.float64), batch_shape + (N_COMP,)
        ).reshape(-1, N_COMP)
        w_flat = jax.vmap(_single)(mc_b, rh_b, wr_b, t_b)
    return w_flat.reshape(batch_shape)


# ---------------------------------------------------------------------------
# Kusik-Meissner / Bromley multicomponent activity coefficients (KMFUL4 + CALCACT4)
# ---------------------------------------------------------------------------
def _calc_log_gama_and_ionic_single(
    molal: jax.Array,
    water: jax.Array,
    temp: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute natural-log activity coefficients ``ln(GAMA(1..23))`` and ionic strength.

    Matches CMAQ ``KMFUL4`` + ``CALCACT4`` (including exact ``F2A``/``F2B`` split)
    with smooth continuous temperature & ionic-strength transitions and
    double-``jnp.where`` safeguards on all clamps, roots, and powers.

    Args:
        molal: Aqueous ion concentrations ``(H+, Na+, NH4+, Cl-, SO4^2-, HSO4-,
            NO3-, Ca^2+, K+, Mg^2+)``, shape ``(10,)`` ``[mol m^-3]``.
        water: Aerosol liquid water ``W``, shape ``()`` ``[kg H2O m^-3]``.
        temp: Ambient temperature, shape ``()`` ``[K]``.

    Returns:
        Tuple ``(ln_gama, ionic)`` where ``ln_gama`` has shape ``(23,)`` ``[1]``
        (natural log of ``GAMA(1..23)``) and ``ionic`` has shape ``()`` ``[mol kg^-1]``.
    """
    w_safe = jnp.where(water > W_MIN, water, W_MIN)
    m_kg = molal / w_safe  # [mol kg^-1]
    ionic_raw = 0.5 * jnp.sum(m_kg * _Z_IONS_SQ)

    # Double-where safe clamp of ionic strength to [I_MIN, I_MAX]
    gt_min = ionic_raw > I_MIN
    lt_max = ionic_raw < I_MAX
    i_inner = jnp.where(gt_min & lt_max, ionic_raw, 1.0)
    ionic = jnp.where(gt_min, jnp.where(lt_max, i_inner, I_MAX), I_MIN)
    sion = jnp.sqrt(ionic)

    # Smooth Kusik-Meissner MKBI for 18 primary binary pairs
    # Smooth continuation of exp(-0.023 * I^3) across I = 6 (C^inf, <0.05% diff at I=6)
    exp_arg = jnp.minimum(0.023 * ionic * ionic * ionic, 700.0)
    c_km = 1.0 + 0.055 * _KM_Q * jnp.exp(-exp_arg)
    xx_km = -0.5107 * sion / (1.0 + c_km * sion)
    bi_arg = 1.0 + _KM_B * ((1.0 + 0.1 * ionic) ** _KM_Q - 1.0)
    bi_safe = jnp.where(bi_arg > 1.0e-12, bi_arg, 1.0e-12)
    g_bin = _KM_ZIP * (jnp.log(bi_safe) / LN10 + xx_km)

    # Smooth temperature correction across T = 298 K (exact at T = 298 K)
    t_safe = _safe_clip(temp, 150.0, 400.0)
    ti = t_safe - 273.0
    cf1 = 1.125 - 0.005 * ti
    cf2 = (0.125 - 0.005 * ti) * (0.039 * (ionic ** 0.92) - 0.41 * sion / (1.0 + sion))
    g_bin = cf1 * g_bin - cf2 * _KM_ZIP

    # Unpack 18 primary + 3 derived bisulfate binary log10(gamma_0)
    (
        g01, g02, g03, g04, g05, g06,
        g07, g08, g10, g11,
        g15, g16, g17, g19, g20, g21, g22, g23,
    ) = g_bin
    g09 = g06 + g08 - g11  # NH4HSO4
    g12 = g01 + g08 - g11  # NaHSO4
    g18 = g08 + g20 - g11  # KHSO4
    z0 = jnp.zeros_like(ionic)

    # Assemble G0_A (3 x 4) for (H+, Na+, NH4+) and G0_B (3 x 4) for (Ca2+, K+, Mg2+)
    # Anion columns: (Cl-, SO4^2-, HSO4-, NO3-)
    g0_a = jnp.array(
        [
            [g11, g07, g08, g10],  # H+
            [g01, g02, g12, g03],  # Na+
            [g06, g04, g09, g05],  # NH4+
        ]
    )
    g0_b = jnp.array(
        [
            [g16, z0, z0, g15],    # Ca2+ (G0(4,2)=0, (4,3) masked)
            [g20, g17, g18, g19],  # K+
            [g23, g21, z0, g22],   # Mg2+ ((6,3) masked)
        ]
    )

    # Multicomponent Bromley mixing (exact CALCACT4 F1, F2A, F2B split)
    agama = 0.511 * ((298.0 / t_safe) ** 1.5)
    h_dh = agama * sion / (1.0 + sion)

    m_cat_a = m_kg[0:3]  # H+, Na+, NH4+
    m_ani = m_kg[3:7]  # Cl-, SO4^2-, HSO4-, NO3-
    m_cat_b = m_kg[7:10]  # Ca2+, K+, Mg2+

    inv_i = 0.25 / ionic
    ch_a = (_Z_SUM_A * _Z_SUM_A) * inv_i  # (3, 4)
    term_a = g0_a + _Z_PROD_A * h_dh  # (3, 4)
    f1_a = jnp.sum(ch_a * m_ani[None, :] * term_a, axis=1)  # (3,)
    f2_a = jnp.sum(ch_a * m_cat_a[:, None] * term_a, axis=0)  # (4,)

    ch_b = (_Z_SUM_B * _Z_SUM_B) * inv_i * _MASK_B  # (3, 4)
    term_b = g0_b + _Z_PROD_B * h_dh  # (3, 4)
    f1_b = jnp.sum(ch_b * m_ani[None, :] * term_b, axis=1)  # (3,)
    f2_b = jnp.sum(ch_b * m_cat_b[:, None] * term_b, axis=0)  # (4,)

    # GA(i, j) for i in 0..2, j in 0..3; GB(i, j) for i in 0..2 (Ca,K,Mg), j in 0..3
    ga = (f1_a[:, None] / _Z_CAT_A[:, None] + f2_a[None, :] / _Z_ANI[None, :]) / _Z_SUM_A - h_dh
    gb = (f1_b[:, None] / _Z_CAT_B[:, None] + f2_b[None, :] / _Z_ANI[None, :]) / _Z_SUM_B - h_dh

    # Assemble log10(GAMA(1..23)) exactly matching CALCACT4 L4884-4908
    lg01 = ga[1, 0] * _ZZ_PAIR[0]   # NaCl
    lg02 = ga[1, 1] * _ZZ_PAIR[1]   # Na2SO4
    lg03 = ga[1, 3] * _ZZ_PAIR[2]   # NaNO3
    lg04 = ga[2, 1] * _ZZ_PAIR[3]   # (NH4)2SO4
    lg05 = ga[2, 3] * _ZZ_PAIR[4]   # NH4NO3
    lg06 = ga[2, 0] * _ZZ_PAIR[5]   # NH4Cl
    lg07 = ga[0, 1] * _ZZ_PAIR[6]   # 2H-SO4
    lg08 = ga[0, 2] * _ZZ_PAIR[7]   # H-HSO4
    lg09 = ga[2, 2] * _ZZ_PAIR[8]   # NH4HSO4
    lg10 = ga[0, 3] * _ZZ_PAIR[9]   # HNO3
    lg11 = ga[0, 0] * _ZZ_PAIR[10]  # HCl
    lg12 = ga[1, 2] * _ZZ_PAIR[11]  # NaHSO4
    lg13 = 0.20 * (3.0 * lg04 + 2.0 * lg09)  # LC
    lg14 = z0                        # CaSO4
    lg15 = gb[0, 3] * _ZZ_PAIR[14]  # Ca(NO3)2
    lg16 = gb[0, 0] * _ZZ_PAIR[15]  # CaCl2
    lg17 = gb[1, 1] * _ZZ_PAIR[16]  # K2SO4
    lg18 = gb[1, 2] * _ZZ_PAIR[17]  # KHSO4
    lg19 = gb[1, 3] * _ZZ_PAIR[18]  # KNO3
    lg20 = gb[1, 0] * _ZZ_PAIR[19]  # KCl
    lg21 = gb[2, 1] * _ZZ_PAIR[20]  # MgSO4
    lg22 = gb[2, 3] * _ZZ_PAIR[21]  # Mg(NO3)2
    lg23 = gb[2, 0] * _ZZ_PAIR[22]  # MgCl2

    log10_gama = jnp.stack(
        [
            lg01, lg02, lg03, lg04, lg05, lg06, lg07, lg08, lg09, lg10,
            lg11, lg12, lg13, lg14, lg15, lg16, lg17, lg18, lg19, lg20,
            lg21, lg22, lg23,
        ]
    )
    log10_gama = _safe_clip(log10_gama, LOG10_GAMA_MIN, LOG10_GAMA_MAX)
    return log10_gama * LN10, ionic


VALID_SULFATE_POOR_MODES: tuple[str, ...] = ("cmaq", "exact")


def _normalize_sulfate_poor(mode: str) -> str:
    """Validate and normalize the ``isorropia_sulfate_poor`` mode string."""
    if not isinstance(mode, str):
        raise ValueError(
            f"isorropia_sulfate_poor must be one of {VALID_SULFATE_POOR_MODES}, got {mode!r}."
        )
    norm = mode.strip().lower()
    if norm not in VALID_SULFATE_POOR_MODES:
        raise ValueError(
            f"isorropia_sulfate_poor must be one of {VALID_SULFATE_POOR_MODES}, got {mode!r}."
        )
    return norm


VALID_P13_MODES: tuple[str, ...] = ("exact", "cmaq")


def _normalize_p13(mode: str) -> str:
    """Validate and normalize the ``isorropia_p13`` mode string."""
    if not isinstance(mode, str) or mode.strip().lower() not in VALID_P13_MODES:
        raise ValueError(f"isorropia_p13 must be one of {VALID_P13_MODES}, got {mode!r}.")
    return mode.strip().lower()


VALID_REVERSE_MODES: tuple[str, ...] = ("cmaq", "exact")


def _normalize_reverse(mode: str) -> str:
    """Validate and normalize the ``isorropia_reverse`` mode string."""
    if not isinstance(mode, str) or mode.strip().lower() not in VALID_REVERSE_MODES:
        raise ValueError(
            f"isorropia_reverse must be one of {VALID_REVERSE_MODES}, got {mode!r}."
        )
    return mode.strip().lower()


def _resolve_rev_compat(
    cmaq_iso_compat: bool,
    reverse: str | None = None,
) -> tuple[bool, bool]:
    """Validate and resolve reverse-mode switches ``(use_calcact1_bug, use_cmaq_reverse)``."""
    use_bug = bool(cmaq_iso_compat)
    rev_str = "exact" if reverse is None else _normalize_reverse(reverse)
    use_cmaq_rev = rev_str == "cmaq"
    if use_cmaq_rev and not use_bug:
        raise ValueError(
            "isorropia_reverse='cmaq' reproduces CMAQ v6.0 ISRP4R (including its "
            "CALCACT1 GAMA(5,10,11)=0.1 bug) and cannot be combined with "
            "isorropia_reverse_bugfix=True (reverse_activity=False). Set "
            "isorropia_reverse='exact' to apply the reverse-activity bugfix."
        )
    return use_bug, use_cmaq_rev


def _resolve_fwd_compat(
    cmaq_iso_compat: bool,
    sulfate_poor: str | None = None,
    p13: str | None = None,
) -> "tuple[bool, bool] | tuple[bool, bool, bool]":
    """Resolve forward-mode CMAQ compatibility switches.

    Returns ``(use_m8, use_o7, True)`` when ``P13`` uses CMAQ ``CALCP13``
    (``p13='cmaq'``, or ``p13=None`` when ``cmaq_iso_compat=True``), or
    ``(use_m8, use_o7)`` when ``P13`` solves exact simultaneous equilibrium
    (``p13='exact'``, or ``p13=None`` when ``cmaq_iso_compat=False``).
    """
    use_m8 = bool(cmaq_iso_compat)
    if sulfate_poor is None:
        use_o7 = use_m8
    else:
        sp = _normalize_sulfate_poor(sulfate_poor)
        use_o7 = sp == "cmaq"
        if use_o7 and not use_m8:
            raise ValueError(
                "sulfate_poor='cmaq' requires cmaq_iso_compat=True (CALCM8 enabled)."
            )
    if p13 is None:
        use_p13 = use_m8
    else:
        use_p13 = _normalize_p13(p13) == "cmaq"
    if use_p13:
        return (use_m8, use_o7, True)
    return (use_m8, use_o7)


def _unpack_fwd_compat(
    flag: "bool | tuple[bool, ...]",
) -> tuple[bool, bool, bool]:
    """Normalize internal forward compat flag to ``(use_m8, use_o7, use_p13)``.

    A plain ``bool`` never enables ``P13`` CMAQ mode (``cmaq_iso_compat=True``
    keeps the exact ``P13`` solve).
    """
    if isinstance(flag, tuple):
        use_p13 = bool(flag[2]) if len(flag) > 2 else False
        return (bool(flag[0]), bool(flag[1]), use_p13)
    b = bool(flag)
    return (b, b, False)


class IsorropiaCompat(NamedTuple):
    """ISORROPIA II behaviour switches passed down to the fine- and coarse-mode solvers.

    Attributes:
        calcm8: Forward mode ``M8`` (``isofwd.f:647-653, 9266-9493``). ``True``
            (always used in runs) applies ISORROPIA II's sequential sodium
            allocation in ``CALCM8`` (``NaNO3`` first, then ``NaCl``) and
            post-convergence ``CALCHS4``, the design used by both CMAQ v6.0 and
            GEOS-Chem. ``False`` (simultaneous equilibrium) exists only for
            low-level solver tests.
        reverse_activity: Reverse mode (coarse particles). ``True`` reproduces CMAQ
            v6.0's ``ISRP4R`` bug: in the sulfate-poor branches (``CALCV7``/``CALCU8``/
            ``CALCW13``) ``W`` is never copied from ``WAER``, so ``CALCACT`` falls back to
            ``CALCACT1`` with ``GAMA(5,10,11) = 0.1``, lowering equilibrium HNO3 and HCl
            by about 100x. ``False`` applies the fix (``CALCACT4`` in all regimes).
        sulfate_poor: Forward-mode sulfate-poor (``SO4RAT >= 2``, ``CRNARAT < 2``)
            treatment in subcase ``O7``:
            - ``'cmaq'`` (default): reproduces EPA CMAQ v6.0 Fortran ``CALCO7``
              (``isofwd.f:608-613, 7285-7520``): ``PSI4 = max(min(PSI4, CHI4), 0)``
              (line 7459), ``HSO4- = 0`` held throughout ``FUNCO7`` (line 7470),
              and ``CALCHS4`` applied once after convergence adjusting ``H+``,
              ``SO4=``, and ``HSO4-`` only with no re-equilibration of ``NH3``,
              ``HNO3``, or ``HCl`` (lines 7391-7396).
            - ``'exact'``: solves exact simultaneous gas-aerosol equilibrium
              (coupled ``HSO4-/SO4=`` and unclamped ``NH4+/NH3``) in ``O7``
              while keeping ``CALCM8`` on.
        p13: Forward-mode crustal-rich subcase ``P13`` (``SO4RAT >= 2``,
            ``CRNARAT >= 2``, ``CRRAT > 2``):
            - ``'cmaq'`` (default): CMAQ v6.0 ``CALCP13``/``FUNCP13``
              (``isofwd.f:11572-11862``). ``CALCP13`` first pre-allocates Ca, K,
              Mg and Na to sulfate, nitrate and chloride salts; it holds the
              chloride and nitrate in those salts as non-volatile, and only the
              remainder exchanges with the gas.
            - ``'exact'``: exact simultaneous gas-aerosol equilibrium.
        reverse: Coarse-mode reverse ISORROPIA II & ``CALC_H2O`` behavior:
            - ``'cmaq'`` (default): reproduces CMAQ v6.0 ``ISRP1R..4R``
              (``CALCV7``/``CALCU8``/``CALCW13``/``CALCL9``/``CALCK4``/``CALCQ5``/
              ``CALCR6``) and ``CALC_H2O`` salt pairing, ``CAI = 0`` in
              sulfate-poor charge balance, neutral ``H+ = sqrt(AKW)`` reset,
              and closed-form 4-sweep activity loops (requires
              ``reverse_activity=True`` / ``isorropia_reverse_bugfix=False``).
            - ``'exact'``: simultaneous Newton/IFT reverse solver and
              residual-Ca salt pairing (v1.1.0 behavior).
    """

    calcm8: bool = True
    reverse_activity: bool = True
    sulfate_poor: str = "cmaq"
    p13: str = "cmaq"
    reverse: str = "cmaq"


def as_isorropia_compat(flag: "bool | IsorropiaCompat") -> IsorropiaCompat:
    """Return an :class:`IsorropiaCompat`; a plain ``bool`` sets all CMAQ compatibility fields."""
    if isinstance(flag, IsorropiaCompat):
        _resolve_rev_compat(flag.reverse_activity, flag.reverse)
        return flag
    b = bool(flag)
    return IsorropiaCompat(
        calcm8=b,
        reverse_activity=b,
        sulfate_poor="cmaq" if b else "exact",
        p13="cmaq" if b else "exact",
        reverse="cmaq" if b else "exact",
    )


def isorropia_compat_from_config(
    *,
    isorropia_reverse_bugfix: bool = False,
    isorropia_sulfate_poor: str = "cmaq",
    isorropia_p13: str = "cmaq",
    isorropia_reverse: str = "cmaq",
) -> IsorropiaCompat:
    """Build run settings from the ``isorropia_*`` config keys.

    ``CALCM8`` sequential allocation is always used. ``isorropia_sulfate_poor='cmaq'``
    (default) reproduces CMAQ v6.0 ``CALCO7`` (``isofwd.f:7285-7520``);
    ``'exact'`` uses exact simultaneous equilibrium in ``O7``.
    ``isorropia_p13='cmaq'`` (default) reproduces CMAQ v6.0 ``CALCP13``
    (``isofwd.f:11572-11862``) in crustal-rich ``P13``; ``'exact'`` solves exact
    simultaneous equilibrium in ``P13``.
    ``isorropia_reverse='cmaq'`` (default) reproduces CMAQ v6.0 coarse-mode
    ``ISRP1R..4R`` and ``CALC_H2O``; it cannot be combined with
    ``isorropia_reverse_bugfix=True`` (set ``isorropia_reverse='exact'`` when
    enabling ``isorropia_reverse_bugfix=True``).
    """
    sp = _normalize_sulfate_poor(isorropia_sulfate_poor)
    p13 = _normalize_p13(isorropia_p13)
    rev = _normalize_reverse(isorropia_reverse)
    rev_act = not bool(isorropia_reverse_bugfix)
    _resolve_rev_compat(rev_act, rev)
    return IsorropiaCompat(
        calcm8=True,
        reverse_activity=rev_act,
        sulfate_poor=sp,
        p13=p13,
        reverse=rev,
    )


def _rev_is_so4_poor(waer: jax.Array) -> jax.Array:
    """Return True when reverse-mode aerosol composition is sulfate-poor (ISRP4R V7/U8/W13)."""
    sum_cat = (
        waer[IDX_NA] + waer[IDX_NH4] + waer[IDX_CA] + waer[IDX_K] + waer[IDX_MG]
    )
    return sum_cat >= 2.0 * waer[IDX_SO4]


def _calc_log_gama_calcact1_single(
    molal: jax.Array,
    water: jax.Array,
    temp: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute CMAQ v6.0 ``CALCACT1`` activity coefficients and ionic strength.

    Reproduces EPA CMAQ v6.0 ``isocom.f`` ``CALCACT1`` (called by ``ISRP4R``
    sulfate-poor reverse-mode branches ``CALCV7``, ``CALCU8``, ``CALCW13`` because
    ``W(1..8)`` remains zero from ``INIT4``):
    - Ionic strength includes only ``(H+, NH4+, SO4^2-, HSO4-)``.
    - Bromley mixing updates only ``GAMA(4, 7, 8, 9, 13)`` (0-based indices
      ``3, 6, 7, 8, 12``); all other 18 pairs remain at ``INIT4``'s ``GAMA = 0.1``
      (``log10(GAMA) = -1.0``), including ``GAMA(5)`` (NH4NO3), ``GAMA(10)``
      (HNO3), and ``GAMA(11)`` (HCl).
    """
    w_safe = jnp.where(water > W_MIN, water, W_MIN)
    m_kg = molal / w_safe  # [mol kg^-1]
    ionic_raw = 0.5 * (m_kg[0] + m_kg[2] + 4.0 * m_kg[4] + m_kg[5])

    gt_min = ionic_raw > I_MIN
    lt_max = ionic_raw < I_MAX
    i_inner = jnp.where(gt_min & lt_max, ionic_raw, 1.0)
    ionic = jnp.where(gt_min, jnp.where(lt_max, i_inner, I_MAX), I_MIN)
    sion = jnp.sqrt(ionic)

    exp_arg = jnp.minimum(0.023 * ionic * ionic * ionic, 700.0)
    c_km = 1.0 + 0.055 * _KM_Q * jnp.exp(-exp_arg)
    xx_km = -0.5107 * sion / (1.0 + c_km * sion)
    bi_arg = 1.0 + _KM_B * ((1.0 + 0.1 * ionic) ** _KM_Q - 1.0)
    bi_safe = jnp.where(bi_arg > 1.0e-12, bi_arg, 1.0e-12)
    g_bin = _KM_ZIP * (jnp.log(bi_safe) / LN10 + xx_km)

    t_safe = _safe_clip(temp, 150.0, 400.0)
    ti = t_safe - 273.0
    cf1 = 1.125 - 0.005 * ti
    cf2 = (0.125 - 0.005 * ti) * (0.039 * (ionic ** 0.92) - 0.41 * sion / (1.0 + sion))
    g_bin = cf1 * g_bin - cf2 * _KM_ZIP

    g04 = g_bin[3]   # (NH4)2SO4
    g06 = g_bin[5]   # NH4Cl
    g07 = g_bin[6]   # 2H-SO4
    g08 = g_bin[7]   # H-HSO4
    g11 = g_bin[9]   # HCl
    g09 = g06 + g08 - g11  # NH4HSO4

    agama = 0.511 * ((298.0 / t_safe) ** 1.5)
    h_dh = agama * sion / (1.0 + sion)

    # Cations: (H+, NH4+), Anions: (SO4^2-, HSO4-)
    m_cat_1 = jnp.array([m_kg[0], m_kg[2]])
    m_ani_1 = jnp.array([m_kg[4], m_kg[5]])
    z_cat_1 = jnp.array([1.0, 1.0], dtype=jnp.float64)
    z_ani_1 = jnp.array([2.0, 1.0], dtype=jnp.float64)
    z_sum_1 = jnp.array([[3.0, 2.0], [3.0, 2.0]], dtype=jnp.float64)
    z_prod_1 = jnp.array([[2.0, 1.0], [2.0, 1.0]], dtype=jnp.float64)
    g0_1 = jnp.array([[g07, g08], [g04, g09]])

    ch_1 = (z_sum_1 * z_sum_1) * (0.25 / ionic)
    term_1 = g0_1 + z_prod_1 * h_dh
    f1_1 = jnp.sum(ch_1 * m_ani_1[None, :] * term_1, axis=1)
    f2_1 = jnp.sum(ch_1 * m_cat_1[:, None] * term_1, axis=0)
    ga_1 = (
        f1_1[:, None] / z_cat_1[:, None] + f2_1[None, :] / z_ani_1[None, :]
    ) / z_sum_1 - h_dh

    lg04 = ga_1[1, 0] * _ZZ_PAIR[3]
    lg07 = ga_1[0, 0] * _ZZ_PAIR[6]
    lg08 = ga_1[0, 1] * _ZZ_PAIR[7]
    lg09 = ga_1[1, 1] * _ZZ_PAIR[8]
    lg13 = 0.20 * (3.0 * lg04 + 2.0 * lg09)

    log10_gama = jnp.full((N_PAIR,), -1.0, dtype=jnp.float64)
    log10_gama = (
        log10_gama.at[3].set(lg04)
        .at[6].set(lg07)
        .at[7].set(lg08)
        .at[8].set(lg09)
        .at[12].set(lg13)
    )
    log10_gama = _safe_clip(log10_gama, LOG10_GAMA_MIN, LOG10_GAMA_MAX)
    return log10_gama * LN10, ionic


def _rev_log_gama_and_ionic_single(
    molal: jax.Array,
    waer: jax.Array,
    water: jax.Array,
    temp: jax.Array,
    cmaq_iso_compat: bool,
) -> tuple[jax.Array, jax.Array]:
    """Dispatch reverse-mode activity coefficients (CALCACT4 vs. CMAQ v6.0 CALCACT1)."""
    ln_g4, i4 = _calc_log_gama_and_ionic_single(molal, water, temp)
    if not cmaq_iso_compat:
        return ln_g4, i4
    ln_g1, i1 = _calc_log_gama_calcact1_single(molal, water, temp)
    is_so4_poor = _rev_is_so4_poor(waer)
    return jnp.where(is_so4_poor, ln_g1, ln_g4), jnp.where(is_so4_poor, i1, i4)


def calc_activity_coeffs(
    molal: jax.Array,
    water: jax.Array,
    temp: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute CMAQ Kusik-Meissner / Bromley mean ionic activity coefficients.

    Supports both single-cell ``(10,)`` and arbitrary leading batch dimensions
    ``(..., 10)``.

    Args:
        molal: Aqueous ion concentrations ``(H+, Na+, NH4+, Cl-, SO4^2-, HSO4-,
            NO3-, Ca^2+, K+, Mg^2+)``, shape ``(..., 10)`` ``[mol m^-3]``.
        water: Aerosol liquid water ``W``, shape ``(...,)`` ``[kg H2O m^-3]``.
        temp: Ambient temperature, shape ``(...,)`` ``[K]``.

    Returns:
        Tuple ``(gama, ionic)`` where ``gama`` has shape ``(..., 23)`` ``[1]``
        and ``ionic`` has shape ``(...,)`` ``[mol kg^-1]``.
    """
    molal = jnp.asarray(molal, dtype=jnp.float64)
    water = jnp.asarray(water, dtype=jnp.float64)
    temp = jnp.asarray(temp, dtype=jnp.float64)

    if molal.ndim == 1 and water.ndim == 0 and temp.ndim == 0:
        ln_g, ionic = _calc_log_gama_and_ionic_single(molal, water, temp)
        return jnp.exp(ln_g), ionic

    batch_shape = jnp.broadcast_shapes(molal.shape[:-1], water.shape, temp.shape)
    m_b = jnp.broadcast_to(molal, batch_shape + (N_IONS,)).reshape(-1, N_IONS)
    w_b = jnp.broadcast_to(water, batch_shape).reshape(-1)
    t_b = jnp.broadcast_to(temp, batch_shape).reshape(-1)
    ln_g_b, i_b = jax.vmap(_calc_log_gama_and_ionic_single)(m_b, w_b, t_b)
    return jnp.exp(ln_g_b).reshape(batch_shape + (N_PAIR,)), i_b.reshape(batch_shape)


# ---------------------------------------------------------------------------
# Unified Forward-mode equilibrium physics & residual F_fwd(x, theta) = 0
# ---------------------------------------------------------------------------
def _fwd_effective_log_k(
    omega: jax.Array,
    ln_g_act: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute effective log equilibrium constants for Forward mode.

    Args:
        omega: Natural log of aerosol liquid water ``ln(W)``, shape ``()`` ``[1]``
            where ``W`` is in ``[kg H2O m^-3]``.
        ln_g_act: Natural logs of active activity coefficients
            ``(ln g5, ln g7, ln g8, ln g10, ln g11)``, shape ``(5,)`` ``[1]``.
        rh: Ambient fractional relative humidity, shape ``()`` ``[1]``.
        temp: Ambient temperature, shape ``()`` ``[K]``.

    Returns:
        Tuple ``(ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl)``, each shape ``()`` ``[1]``
        (in natural-log concentration units consistent with ``[mol m^-3]``):
        - ``ln_a1``: ``ln(K1 * W * g8^2 / g7^3)``
        - ``ln_aw``: ``ln(Kw * RH * W^2)``
        - ``ln_anh3``: ``ln((K21 * K22 / Kw) * R * T * (g10 / g5)^2)``
        - ``ln_ahno3``: ``ln(K4 * R * T * (W / g10)^2)``
        - ``ln_ahcl``: ``ln(K3 * R * T * (W / g11)^2)``
    """
    ln_k1, ln_k21, ln_k22, ln_k3, _, ln_k4, _, ln_kw = calc_equilibrium_log_constants(temp)
    t_safe = _safe_clip(temp, 150.0, 400.0)
    ln_rt = jnp.log(R_GAS_ISO * t_safe)
    rh_eff = _safe_clip(rh, RH_EFF_MIN, 1.0)
    ln_rh = jnp.log(rh_eff)

    # ln_g_act = (ln_g5, ln_g7, ln_g8, ln_g10, ln_g11)
    lg5, lg7, lg8, lg10, lg11 = ln_g_act[0], ln_g_act[1], ln_g_act[2], ln_g_act[3], ln_g_act[4]

    ln_a1 = ln_k1 + omega + 2.0 * lg8 - 3.0 * lg7
    ln_aw = ln_kw + ln_rh + 2.0 * omega
    ln_anh3 = (ln_k21 + ln_k22 - ln_kw) + ln_rt + 2.0 * (lg10 - lg5)
    ln_ahno3 = ln_k4 + ln_rt + 2.0 * (omega - lg10)
    ln_ahcl = ln_k3 + ln_rt + 2.0 * (omega - lg11)
    return ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl


def _cmaq_m8_prealloc(
    wi: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Compute CMAQ v6.0 ``CALCM8`` (``isofwd.f:647-653, 9279-9296``) pre-allocations.

    Active strictly in the metastable marine/Na-rich regime ``M8``:
    ``SO4RAT >= 2.0``, ``CRNARAT >= 2.0``, ``CRRAT <= 2.0``, and ``w_so4 > 0``.

    Args:
        wi: Non-negative total component concentrations ``(Na, SO4, NH4, NO3, Cl,
            Ca, K, Mg)``, shape ``(8,)`` ``[mol m^-3]``.

    Returns:
        Tuple ``(is_m8, na_m8, k_m8, mg_m8, so4_m8, chi8, chi5, chi7, chi6)``,
        each scalar ``()`` (``is_m8`` bool, others ``[mol m^-3]``).
    """
    w_na, w_so4, w_nh4, w_no3, w_cl, w_ca, w_k, w_mg = (
        wi[IDX_NA], wi[IDX_SO4], wi[IDX_NH4], wi[IDX_NO3],
        wi[IDX_CL], wi[IDX_CA], wi[IDX_K], wi[IDX_MG],
    )
    sum_cr = w_ca + w_k + w_mg
    sum_crna = w_na + sum_cr
    sum_cat = w_nh4 + sum_crna
    is_m8 = (
        (w_so4 > 0.0)
        & (sum_cat >= 2.0 * w_so4)
        & (sum_crna >= 2.0 * w_so4)
        & (sum_cr <= 2.0 * w_so4)
    )
    chi11 = _safe_min_nonneg(w_ca, w_so4)
    so4fr = _clip_nonneg(w_so4 - chi11)
    chi9 = _safe_min_nonneg(0.5 * w_k, so4fr)
    so4fr = _clip_nonneg(so4fr - chi9)
    chi10 = _safe_min_nonneg(w_mg, so4fr)
    so4fr = _clip_nonneg(so4fr - chi10)
    chi1 = so4fr
    frna = _clip_nonneg(w_na - 2.0 * chi1)
    chi8 = _safe_min_nonneg(frna, w_no3)
    chi5 = _clip_nonneg(w_no3 - chi8)
    chi7 = _safe_min_nonneg(_clip_nonneg(frna - chi8), w_cl)
    chi6 = _clip_nonneg(w_cl - chi7)
    na_m8 = chi8 + chi7 + 2.0 * chi1
    k_m8 = 2.0 * chi9
    mg_m8 = chi10
    so4_m8 = chi1 + chi9 + chi10
    return is_m8, na_m8, k_m8, mg_m8, so4_m8, chi8, chi5, chi7, chi6


def _cmaq_o7_prealloc(
    wi: jax.Array,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Compute CMAQ v6.0 ``CALCO7`` (``isofwd.f:608-613, 7297-7313, 7466-7474``) pre-allocations.

    Active strictly in the metastable sulfate-poor, crustal+sodium-poor regime ``O7``:
    ``SO4RAT >= 2.0``, ``CRNARAT < 2.0``, and ``w_so4 > 0``.

    Args:
        wi: Non-negative total component concentrations ``(Na, SO4, NH4, NO3, Cl,
            Ca, K, Mg)``, shape ``(8,)`` ``[mol m^-3]``.

    Returns:
        Tuple ``(is_o7, na_o7, k_o7, mg_o7, so4_o7, chi9, chi2, chi4)``,
        each scalar ``()`` (``is_o7`` bool, others ``[mol m^-3]``).
    """
    w_na, w_so4, w_nh4, _, _, w_ca, w_k, w_mg = (
        wi[IDX_NA], wi[IDX_SO4], wi[IDX_NH4], wi[IDX_NO3],
        wi[IDX_CL], wi[IDX_CA], wi[IDX_K], wi[IDX_MG],
    )
    sum_cr = w_ca + w_k + w_mg
    sum_crna = w_na + sum_cr
    sum_cat = w_nh4 + sum_crna
    is_o7 = (w_so4 > 0.0) & (sum_cat >= 2.0 * w_so4) & (sum_crna < 2.0 * w_so4)

    chi9 = _safe_min_nonneg(w_ca, w_so4)         # CCASO4 (isofwd.f:7297)
    so4fr = _clip_nonneg(w_so4 - chi9)
    chi7 = _safe_min_nonneg(0.5 * w_k, so4fr)    # CK2SO4 (isofwd.f:7300)
    so4fr = _clip_nonneg(so4fr - chi7)
    chi1 = _safe_min_nonneg(0.5 * w_na, so4fr)   # NA2SO4 (isofwd.f:7303)
    so4fr = _clip_nonneg(so4fr - chi1)
    chi8 = _safe_min_nonneg(w_mg, so4fr)         # CMGSO4 (isofwd.f:7306)
    so4fr = _clip_nonneg(so4fr - chi8)
    chi2 = so4fr                                 # (NH4)2SO4 (isofwd.f:7312)
    chi4 = _clip_nonneg(w_nh4 - 2.0 * chi2)      # free NH3 (isofwd.f:7313)

    na_o7 = 2.0 * chi1
    k_o7 = 2.0 * chi7
    mg_o7 = chi8
    so4_o7 = chi1 + chi2 + chi7 + chi8
    return is_o7, na_o7, k_o7, mg_o7, so4_o7, chi9, chi2, chi4


# CMAQ ISORROPIA II constants used only by the ``P13`` CMAQ path.
_ISO_TINY = 1.0e-20       # TINY (isocom.f:472)
_P13_CMAQ_FLOOR = 1.0e-10  # ISRP4F floors on total NH4 and Cl (isofwd.f, ISRP4F "TOO LITTLE AMMONIUM AND CHLORIDE")


class _P13Prealloc(NamedTuple):
    """CMAQ v6.0 ``CALCP13`` pre-allocation (``isofwd.f:11584-11620``), all ``[mol m^-3]``."""

    is_p13: jax.Array   # bool, regime test on the unfloored totals
    chi4: jax.Array     # total NH3 (floored at 1e-10)
    chi5: jax.Array     # volatile HNO3
    chi6: jax.Array     # volatile HCl
    cl_fix: jax.Array   # chloride held in NaCl, CaCl2, MgCl2, KCl
    no3_fix: jax.Array  # nitrate held in NaNO3, Ca(NO3)2, Mg(NO3)2, KNO3
    na_aq: jax.Array    # MOLAL(2) = PSI7 + PSI8
    so4_aq: jax.Array   # MOLAL(5) = PSI9 + PSI10
    ca_aq: jax.Array    # MOLAL(8) = PSI12 + PSI17
    k_aq: jax.Array     # MOLAL(9) = 2 PSI9 + PSI13 + PSI14
    mg_aq: jax.Array    # MOLAL(10) = PSI10 + PSI15 + PSI16


def _cmaq_p13_prealloc(wi: jax.Array) -> _P13Prealloc:
    """Compute CMAQ v6.0 ``CALCP13`` pre-allocations (``isofwd.f:11584-11620``).

    The regime test ``SO4RAT >= 2``, ``CRNARAT >= 2``, ``CRRAT > 2`` and
    ``w_so4 > 0`` uses the same boundary conventions as :func:`_cmaq_m8_prealloc`,
    on the unfloored totals. Inside the ``P13`` CMAQ path only, total NH4 and Cl are
    raised to ``1e-10 mol m^-3`` as ``ISRP4F`` does before ``CALCP13``. The
    ``ISRP4F`` trimming of excess Ca, Na, Mg or K is not reproduced.

    Args:
        wi: Non-negative total component concentrations ``(Na, SO4, NH4, NO3, Cl,
            Ca, K, Mg)``, shape ``(8,)`` ``[mol m^-3]``.

    Returns:
        :class:`_P13Prealloc` of scalars.
    """
    w_na, w_so4, w_nh4, w_no3, w_cl, w_ca, w_k, w_mg = (
        wi[IDX_NA], wi[IDX_SO4], wi[IDX_NH4], wi[IDX_NO3],
        wi[IDX_CL], wi[IDX_CA], wi[IDX_K], wi[IDX_MG],
    )
    sum_cr = w_ca + w_k + w_mg
    sum_crna = w_na + sum_cr
    sum_cat = w_nh4 + sum_crna
    is_p13 = (
        (w_so4 > 0.0)
        & (sum_cat >= 2.0 * w_so4)
        & (sum_crna >= 2.0 * w_so4)
        & (sum_cr > 2.0 * w_so4)
    )
    nh4_f = jnp.maximum(w_nh4, _P13_CMAQ_FLOOR)
    cl_f = jnp.maximum(w_cl, _P13_CMAQ_FLOOR)

    chi11 = _safe_min_nonneg(w_so4, w_ca)                 # CaSO4
    frca = _clip_nonneg(w_ca - chi11)
    frso4 = _clip_nonneg(w_so4 - chi11)
    chi9 = _safe_min_nonneg(frso4, 0.5 * w_k)             # K2SO4
    frk = _clip_nonneg(w_k - 2.0 * chi9)
    frso4 = _clip_nonneg(frso4 - chi9)
    chi10 = frso4                                         # MgSO4
    frmg = _clip_nonneg(w_mg - chi10)
    chi7 = _safe_min_nonneg(w_na, cl_f)                   # NaCl
    frna = _clip_nonneg(w_na - chi7)
    frcl = _clip_nonneg(cl_f - chi7)
    chi12 = _safe_min_nonneg(frca, 0.5 * w_no3)           # Ca(NO3)2
    frca = _clip_nonneg(frca - chi12)
    frno3 = _clip_nonneg(w_no3 - 2.0 * chi12)
    chi17 = _safe_min_nonneg(frca, 0.5 * frcl)            # CaCl2
    frca = _clip_nonneg(frca - chi17)
    frcl = _clip_nonneg(frcl - 2.0 * chi17)
    chi15 = _safe_min_nonneg(frmg, 0.5 * frno3)           # Mg(NO3)2
    frmg = _clip_nonneg(frmg - chi15)
    frno3 = _clip_nonneg(frno3 - 2.0 * chi15)
    chi16 = _safe_min_nonneg(frmg, 0.5 * frcl)            # MgCl2
    frmg = _clip_nonneg(frmg - chi16)
    frcl = _clip_nonneg(frcl - 2.0 * chi16)
    chi8 = _safe_min_nonneg(frna, frno3)                  # NaNO3
    frna = _clip_nonneg(frna - chi8)
    frno3 = _clip_nonneg(frno3 - chi8)
    chi14 = _safe_min_nonneg(frk, frcl)                   # KCl
    frk = _clip_nonneg(frk - chi14)
    frcl = _clip_nonneg(frcl - chi14)
    chi13 = _safe_min_nonneg(frk, frno3)                  # KNO3
    frno3 = _clip_nonneg(frno3 - chi13)

    return _P13Prealloc(
        is_p13=is_p13,
        chi4=nh4_f,
        chi5=frno3,
        chi6=frcl,
        cl_fix=chi7 + chi14 + 2.0 * chi16 + 2.0 * chi17,
        no3_fix=chi8 + 2.0 * chi12 + chi13 + 2.0 * chi15,
        na_aq=chi7 + chi8,
        so4_aq=chi9 + chi10,
        ca_aq=chi12 + chi17,
        k_aq=2.0 * chi9 + chi13 + chi14,
        mg_aq=chi10 + chi15 + chi16,
    )


def _p13_cmaq_partition(
    y: jax.Array,
    pre: _P13Prealloc,
    omega: jax.Array,
    ln_anh3: jax.Array,
    ln_ahno3: jax.Array,
    ln_ahcl: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """CMAQ ``FUNCP13`` partition (``isofwd.f:11736-11826``) parameterised by ``y = ln[H+]``.

    For given activities and water, ``CALCP13``'s 1-D problem in the volatile particle
    chloride ``psi6`` is solved here as a 1-D problem in ``y``:

    - ``psi6 = max(min(Cl_eq(y) - Cl_fix, chi6 - TINY), TINY)``, where ``Cl_eq`` is the
      chloride in HCl equilibrium at ``[H+]`` (so ``FUNCP13 = 0`` between the limits).
      At the lower limit ``psi6`` is constant: no root exists and the HCl equation is
      not imposed, as in ``CALCP13``.
    - ``psi5`` from the ``HNO3/HCl`` ratio (``isofwd.f:11765-11769``), with the gas term
      ``chi6 - psi6`` floored at zero.
    - ``u = psi5 + psi6 - psi4`` as the positive root of
      ``u^2 + (chi4 - s + 1/A4) u - s/A4 = 0`` with ``s = psi5 + psi6`` (the ``NH4``
      quadratic of ``isofwd.f:11771-11779`` rewritten in ``u``), in cancellation-free form.

    With ``HSO4- = 0`` every pre-allocated salt is neutral, so ``CALCPH``'s charge
    ``SMIN`` reduces exactly to ``u`` and the charge row is ``H - OH - u = 0``.

    Returns:
        Tuple ``(psi4, psi5, psi6, u)``, each scalar ``[mol m^-3]``.
    """
    tiny = _ISO_TINY
    chi4, chi5, chi6 = pre.chi4, pre.chi5, pre.chi6
    cl_tot = pre.cl_fix + chi6
    s_clm, s_hclg, _ = _sigmoid_and_deriv(ln_ahcl - y)
    # Cl_eq - Cl_fix, cancellation-free on both sides of s = 0.5
    x6 = jnp.where(s_clm > 0.5, chi6 - cl_tot * s_hclg, cl_tot * s_clm - pre.cl_fix)
    psi6 = jnp.maximum(jnp.minimum(x6, chi6 - tiny), tiny)

    cl_m = psi6 + pre.cl_fix                      # >= TINY > 0
    g_cl = _clip_nonneg(chi6 - psi6)
    r65 = _safe_exp(ln_ahcl - ln_ahno3)           # A6 / A5
    psi5 = (chi5 * cl_m - r65 * pre.no3_fix * g_cl) / (r65 * g_cl + cl_m)
    psi5 = jnp.minimum(jnp.maximum(psi5, tiny), chi5)

    s = psi5 + psi6
    inv_a4 = _safe_exp(-ln_anh3)
    b = chi4 - s + inv_a4
    q = s * inv_a4
    d = jnp.sqrt(jnp.maximum(b * b + 4.0 * q, 1.0e-300))
    b_pos = b > 0.0
    u = jnp.where(b_pos, 2.0 * q / jnp.where(b_pos, b + d, 1.0), 0.5 * (d - b))
    u = jnp.minimum(jnp.maximum(u, s - chi4), s)  # psi4 = s - u in [0, chi4]
    # FUNCP13: PSI4 = TINY when there is no NH4 or no water (isofwd.f:11777-11778)
    dry = _safe_exp(omega) <= tiny
    u = jnp.where(dry, s - tiny, u)
    psi4 = s - u
    return psi4, psi5, psi6, u


def _p13_cmaq_charge(
    y: jax.Array,
    pre: _P13Prealloc,
    omega: jax.Array,
    ln_aw: jax.Array,
    ln_anh3: jax.Array,
    ln_ahno3: jax.Array,
    ln_ahcl: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """``P13`` CMAQ charge row ``f(y) = H - OH - u`` and ``df/dy`` (``df/dy >= H + OH > 0``)."""

    def _u_of_y(yy):
        return _p13_cmaq_partition(yy, pre, omega, ln_anh3, ln_ahno3, ln_ahcl)[3]

    u, du_dy = jax.jvp(_u_of_y, (y,), (jnp.ones_like(y),))
    h = _safe_exp(y)
    oh = _safe_exp(ln_aw - y)
    return h - oh - u, h + oh - du_dy


def _fwd_charge_and_deriv(
    y: jax.Array,
    wi: jax.Array,
    ln_a1: jax.Array,
    ln_aw: jax.Array,
    ln_anh3: jax.Array,
    ln_ahno3: jax.Array,
    ln_ahcl: jax.Array,
    *,
    cmaq_iso_compat: "bool | tuple[bool, ...]" = False,
    omega: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Cancellation-free forward-mode electroneutrality ``(f(y), df/dy)``.

    Strictly increasing in ``y = ln([H+])`` with ``df/dy > 0`` everywhere.
    Uses per-species major/minor splitting across ``s_i = 0.5`` so all neutral-salt
    counterions (``NaCl``, ``(NH4)2SO4``, ``NH4NO3``, ``NH4Cl``, ``NH4HSO4``)
    cancel analytically in ``q_base`` before adding minor-species corrections.

    Args:
        y: ``ln([H+])`` with ``[H+]`` in ``[mol m^-3]``, shape ``()`` ``[1]``.
        wi: Non-negative total component concentrations ``(Na, SO4, NH4, NO3, Cl,
            Ca, K, Mg)``, shape ``(8,)`` ``[mol m^-3]``.
        ln_a1: Effective log bisulfate constant, shape ``()`` ``[1]``.
        ln_aw: Effective log water autoprotolysis constant, shape ``()`` ``[1]``.
        ln_anh3: Effective log ``NH3`` partitioning constant, shape ``()`` ``[1]``.
        ln_ahno3: Effective log ``HNO3`` partitioning constant, shape ``()`` ``[1]``.
        ln_ahcl: Effective log ``HCl`` partitioning constant, shape ``()`` ``[1]``.

    Returns:
        Tuple ``(f_val, df_dy)``, each shape ``()`` ``[mol m^-3]``.
    """
    w_na, w_so4, w_nh4, w_no3, w_cl, w_ca, w_k, w_mg = (
        wi[IDX_NA], wi[IDX_SO4], wi[IDX_NH4], wi[IDX_NO3],
        wi[IDX_CL], wi[IDX_CA], wi[IDX_K], wi[IDX_MG],
    )

    caso4 = _safe_min_nonneg(w_ca, w_so4)
    s_tot = w_so4 - caso4
    ca_aq = w_ca - caso4
    q_nv = w_na + w_k + 2.0 * w_mg + 2.0 * ca_aq

    h = _safe_exp(y)
    oh = _safe_exp(ln_aw - y)

    s_hso4, s_so4, ds_hso4 = _sigmoid_and_deriv(y - ln_a1)
    s_nh4, s_nh3g, ds_nh4 = _sigmoid_and_deriv(y + ln_anh3)
    s_no3m, s_hno3g, ds_no3 = _sigmoid_and_deriv(ln_ahno3 - y)
    s_clm, s_hclg, ds_cl = _sigmoid_and_deriv(ln_ahcl - y)

    # Algebraically identical per-species major/minor splitting: every dominant ion
    # (s_i > 0.5) cancels analytically in q_base while minor terms stay <= 0.5 * w_i.
    base_nh4 = jnp.where(s_nh4 > 0.5, w_nh4, 0.0)
    minor_nh4 = jnp.where(s_nh4 > 0.5, -w_nh4 * s_nh3g, w_nh4 * s_nh4)

    base_so4 = jnp.where(s_so4 > 0.5, -2.0 * s_tot, -s_tot)
    minor_so4 = jnp.where(s_so4 > 0.5, s_tot * s_hso4, -s_tot * s_so4)

    base_no3 = jnp.where(s_no3m > 0.5, -w_no3, 0.0)
    minor_no3 = jnp.where(s_no3m > 0.5, w_no3 * s_hno3g, -w_no3 * s_no3m)

    base_cl = jnp.where(s_clm > 0.5, -w_cl, 0.0)
    minor_cl = jnp.where(s_clm > 0.5, w_cl * s_hclg, -w_cl * s_clm)

    q_base = q_nv + base_nh4 + base_so4 + base_no3 + base_cl
    f_val = q_base + h - oh + minor_nh4 + minor_so4 + minor_no3 + minor_cl

    df_dy = (
        h
        + oh
        + w_nh4 * ds_nh4
        + s_tot * ds_hso4
        + w_no3 * ds_no3
        + w_cl * ds_cl
    )
    use_m8, use_o7, use_p13 = _unpack_fwd_compat(cmaq_iso_compat)
    if not (use_m8 or use_o7 or use_p13):
        return f_val, df_dy

    f_out = f_val
    df_out = df_dy

    if use_m8:
        # CMAQ v6.0 CALCM8 compatibility (isofwd.f:9279-9493):
        # enforces NO3- >= chi8 (NaNO3 floor) and Cl- >= chi7 (NaCl floor) with
        # zero net fixed charge and post-convergence HSO4- splitting (CALCHS4).
        is_m8, _, _, _, _, chi8, chi5, chi7, chi6 = _cmaq_m8_prealloc(wi)
        psi5_raw = jnp.where(s_no3m > 0.5, chi5 - w_no3 * s_hno3g, w_no3 * s_no3m - chi8)
        psi6_raw = jnp.where(s_clm > 0.5, chi6 - w_cl * s_hclg, w_cl * s_clm - chi7)
        psi5_pos = psi5_raw > 0.0
        psi6_pos = psi6_raw > 0.0
        psi5 = jnp.where(psi5_pos, psi5_raw, 0.0)
        psi6 = jnp.where(psi6_pos, psi6_raw, 0.0)
        f_m8 = h - oh + w_nh4 * s_nh4 - psi5 - psi6
        df_m8 = (
            h
            + oh
            + w_nh4 * ds_nh4
            + jnp.where(psi5_pos, w_no3 * ds_no3, 0.0)
            + jnp.where(psi6_pos, w_cl * ds_cl, 0.0)
        )
        f_out = jnp.where(is_m8, f_m8, f_out)
        df_out = jnp.where(is_m8, df_m8, df_out)

    if use_o7:
        # CMAQ v6.0 CALCO7 compatibility (isofwd.f:7285-7520):
        # PSI4 = max(min(PSI4, CHI4), 0) (L7459), HSO4- = 0 during iteration (L7470),
        # and post-convergence CALCHS4 applied once in _fwd_postprocess_single (L7391-7396).
        is_o7, _, _, _, _, _, chi2_o7, chi4_o7 = _cmaq_o7_prealloc(wi)
        psi4_raw = chi4_o7 * s_nh4 - (2.0 * chi2_o7) * s_nh3g
        psi4_pos = psi4_raw > 0.0
        psi4 = jnp.where(psi4_pos, psi4_raw, 0.0)
        f_o7 = h - oh + psi4 - w_no3 * s_no3m - w_cl * s_clm
        df_o7 = (
            h
            + oh
            + jnp.where(psi4_pos, (chi4_o7 + 2.0 * chi2_o7) * ds_nh4, 0.0)
            + w_no3 * ds_no3
            + w_cl * ds_cl
        )
        f_out = jnp.where(is_o7, f_o7, f_out)
        df_out = jnp.where(is_o7, df_o7, df_out)

    if use_p13:
        # CMAQ v6.0 CALCP13 (isofwd.f:11572-11862); see _p13_cmaq_partition.
        if omega is None:
            raise ValueError("P13 CMAQ mode needs omega = ln(water).")
        pre = _cmaq_p13_prealloc(wi)
        f_p13, df_p13 = _p13_cmaq_charge(y, pre, omega, ln_aw, ln_anh3, ln_ahno3, ln_ahcl)
        f_out = jnp.where(pre.is_p13, f_p13, f_out)
        df_out = jnp.where(pre.is_p13, df_p13, df_out)

    return f_out, df_out


def _solve_1d_y_bracketed(
    f_and_df,
    y_lo: jax.Array,
    y_hi: jax.Array,
    y_init: jax.Array,
    n_iter: int = 36,
) -> jax.Array:
    """Branchless safeguarded Newton-bisection (standard RTSAFE) in ``y = ln([H+])``.

    Uses both the standard RTSAFE step-size test ``|2 * f| > |dx_old * df|`` and
    a residual-reduction check after Newton steps (``|f| > 0.25 * |f_prev|``) to
    eliminate exponential-wall linear creep (where ``|f_new / f_old| = 1/e ≈ 0.37``),
    bisects whenever ``df <= 1e-300`` or non-finite, and applies the final valid
    Newton update on the converging step.

    Args:
        f_and_df: Callable ``y -> (f(y), df/dy)`` with ``df/dy >= 0``.
        y_lo: Lower bracket with ``f(y_lo) <= 0``, shape ``()`` ``[1]``.
        y_hi: Upper bracket with ``f(y_hi) >= 0``, shape ``()`` ``[1]``.
        y_init: Initial guess for ``y = ln([H+])``, shape ``()`` ``[1]``.
        n_iter: Fixed iteration count for ``jax.lax.fori_loop``.

    Returns:
        Converged root ``y_star``, shape ``()`` ``[1]``.
    """
    span0 = jnp.maximum(y_hi - y_lo, 1.0e-12)
    y0 = jnp.clip(y_init, y_lo + 1.0e-12 * span0, y_hi - 1.0e-12 * span0)

    def _body(_, carry):
        y, lo, hi, dx_old, f_prev, prev_newt, done = carry
        f, df = f_and_df(y)
        lo_new = jnp.where(f < 0.0, y, lo)
        hi_new = jnp.where(f > 0.0, y, hi)
        span = hi_new - lo_new

        valid_df = (df > 1.0e-300) & jnp.isfinite(df) & jnp.isfinite(f)
        df_safe = jnp.where(valid_df, df, 1.0)
        dy = jnp.where(valid_df, f / df_safe, 0.0)
        y_newt = y - dy

        in_bracket = (y_newt > lo_new) & (y_newt < hi_new) & jnp.isfinite(y_newt)
        # Standard RTSAFE step check + exponential-wall check (|f_new/f_old| > 0.25)
        slow_newt = (jnp.abs(2.0 * f) > jnp.abs(dx_old * df)) | (
            prev_newt & (jnp.abs(f) > 0.25 * jnp.abs(f_prev))
        )
        use_newt = valid_df & in_bracket & (~slow_newt)

        y_mid = 0.5 * (lo_new + hi_new)
        y_next = jnp.where(use_newt, y_newt, y_mid)
        # Standard Press et al. RTSAFE sets dx_old = full bracket width on bisection
        # so the next step accepts quadratic Newton whenever |dy| <= 0.5 * span.
        dx_next = jnp.where(use_newt, jnp.abs(dy), span)

        converged = (
            (span <= 1.0e-14 * (1.0 + jnp.abs(y)))
            | (valid_df & (jnp.abs(f) <= 1.0e-15 * df_safe))
            | (valid_df & (jnp.abs(dy) <= 1.0e-14 * (1.0 + jnp.abs(y))))
        )
        # Apply final valid interior Newton step on the converging iteration instead of
        # discarding it (if y_newt == lo/hi within 1 ULP, retain y cleanly).
        y_step = jnp.where(converged & use_newt, y_newt, jnp.where(converged, y, y_next))
        y_out = jnp.where(done, y, y_step)
        return (
            y_out,
            jnp.where(done, lo, lo_new),
            jnp.where(done, hi, hi_new),
            jnp.where(done, dx_old, dx_next),
            jnp.where(done, f_prev, f),
            jnp.where(done, prev_newt, use_newt),
            done | converged,
        )

    y_star, _, _, _, _, _, _ = jax.lax.fori_loop(
        0,
        n_iter,
        _body,
        (y0, y_lo, y_hi, span0, jnp.asarray(1.0e300), jnp.asarray(False), jnp.asarray(False)),
    )
    return y_star


def _fwd_y_bracket(
    wi: jax.Array, ln_aw: jax.Array, use_p13: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Guaranteed analytic bracket ``[y_lo, y_hi]`` with ``f_fwd(y_lo) < 0 < f_fwd(y_hi)``.

    Args:
        wi: Non-negative total component concentrations, shape ``(8,)`` ``[mol m^-3]``.
        ln_aw: Effective log water autoprotolysis constant, shape ``()`` ``[1]``.

    Returns:
        Tuple ``(y_lo, y_hi)``, each shape ``()`` ``[1]``.
    """
    w_na, w_so4, w_nh4, w_no3, w_cl, w_ca, w_k, w_mg = (
        wi[IDX_NA], wi[IDX_SO4], wi[IDX_NH4], wi[IDX_NO3],
        wi[IDX_CL], wi[IDX_CA], wi[IDX_K], wi[IDX_MG],
    )

    caso4 = _safe_min_nonneg(w_ca, w_so4)
    s_tot = w_so4 - caso4
    ca_aq = w_ca - caso4

    q_plus = w_na + w_k + 2.0 * w_mg + 2.0 * ca_aq + w_nh4
    q_minus = 2.0 * s_tot + w_no3 + w_cl
    if use_p13:
        # P13 CMAQ path raises total NH4 and Cl to 1e-10 (ISRP4F); keep the bracket valid.
        is_p13 = _cmaq_p13_prealloc(wi).is_p13
        q_plus = jnp.where(is_p13, q_plus + _P13_CMAQ_FLOOR, q_plus)
        q_minus = jnp.where(is_p13, q_minus + _P13_CMAQ_FLOOR, q_minus)

    sqrt_aw = _safe_exp(0.5 * ln_aw)
    h_hi = jnp.maximum(q_minus + jnp.hypot(q_minus, 2.0 * sqrt_aw), 2.0 * sqrt_aw) * 2.0
    oh_lo = jnp.maximum(q_plus + jnp.hypot(q_plus, 2.0 * sqrt_aw), 2.0 * sqrt_aw) * 2.0

    y_hi = _safe_clip(_safe_log(h_hi, 1.0e-120) + 1.5, -200.0, 50.0)
    y_lo = _safe_clip(ln_aw - _safe_log(oh_lo, 1.0e-120) - 1.5, -250.0, 40.0)
    # Guarantee strict ordering
    y_lo = jnp.minimum(y_lo, y_hi - 2.0)
    return y_lo, y_hi


def _fwd_speciate_from_x(
    x: jax.Array,
    theta: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unpack forward state ``x = (y, omega, ln_g5, ln_g7, ln_g8, ln_g10, ln_g11)``.

    Args:
        x: Forward equilibrium state vector, shape ``(7,)`` ``[1]``.
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.

    Returns:
        Tuple ``(molal, gas, oh, caso4, m_comp_zsr, water)`` with shapes
        ``(10,), (3,), (), (), (8,), ()`` in ``[mol m^-3]`` and ``[kg H2O m^-3]``.
    """
    y = x[0]
    omega = x[1]
    ln_g_act = x[2:7]

    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]
    water = _safe_exp(omega)

    ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl = _fwd_effective_log_k(omega, ln_g_act, rh, temp)

    w_na, w_so4, w_nh4, w_no3, w_cl, w_ca, w_k, w_mg = (
        wi[0], wi[1], wi[2], wi[3], wi[4], wi[5], wi[6], wi[7]
    )
    caso4 = _safe_min_nonneg(w_ca, w_so4)
    s_tot = w_so4 - caso4
    ca_aq = w_ca - caso4

    h = _safe_exp(y)
    oh = _safe_exp(ln_aw - y)

    s_hso4, s_so4, _ = _sigmoid_and_deriv(y - ln_a1)
    s_nh4, s_nh3g, _ = _sigmoid_and_deriv(y + ln_anh3)
    s_no3m, s_hno3g, _ = _sigmoid_and_deriv(ln_ahno3 - y)
    s_clm, s_hclg, _ = _sigmoid_and_deriv(ln_ahcl - y)

    so4_m = s_tot * s_so4
    hso4_m = s_tot * s_hso4
    nh4_m = w_nh4 * s_nh4
    no3_m = w_no3 * s_no3m
    cl_m = w_cl * s_clm

    g_nh3 = w_nh4 * s_nh3g
    g_hno3 = w_no3 * s_hno3g
    g_hcl = w_cl * s_hclg

    molal = jnp.stack([h, w_na, nh4_m, cl_m, so4_m, hso4_m, no3_m, ca_aq, w_k, w_mg])
    gas = jnp.stack([g_nh3, g_hno3, g_hcl])
    m_comp_zsr = jnp.stack([w_na, w_so4, nh4_m, no3_m, cl_m, w_ca, w_k, w_mg])
    use_m8, use_o7, use_p13 = _unpack_fwd_compat(cmaq_iso_compat)
    if not (use_m8 or use_o7 or use_p13):
        return molal, gas, oh, caso4, m_comp_zsr, water

    zero = jnp.zeros_like(h)
    molal_out = molal
    gas_out = gas
    m_zsr_out = m_comp_zsr

    if use_m8:
        is_m8, na_m8, k_m8, mg_m8, so4_m8, chi8, chi5, chi7, chi6 = _cmaq_m8_prealloc(wi)
        psi5_raw = jnp.where(s_no3m > 0.5, chi5 - w_no3 * s_hno3g, w_no3 * s_no3m - chi8)
        psi6_raw = jnp.where(s_clm > 0.5, chi6 - w_cl * s_hclg, w_cl * s_clm - chi7)
        psi5 = _clip_nonneg(psi5_raw)
        psi6 = _clip_nonneg(psi6_raw)
        no3_m8 = chi8 + psi5
        cl_m8 = chi7 + psi6
        g_hno3_m8 = _clip_nonneg(chi5 - psi5)
        g_hcl_m8 = _clip_nonneg(chi6 - psi6)
        molal_m8 = jnp.stack([h, na_m8, nh4_m, cl_m8, so4_m8, zero, no3_m8, zero, k_m8, mg_m8])
        gas_m8 = jnp.stack([g_nh3, g_hno3_m8, g_hcl_m8])
        m_zsr_m8 = jnp.stack([na_m8, w_so4, nh4_m, no3_m8, cl_m8, w_ca, k_m8, mg_m8])
        molal_out = jnp.where(is_m8, molal_m8, molal_out)
        gas_out = jnp.where(is_m8, gas_m8, gas_out)
        m_zsr_out = jnp.where(is_m8, m_zsr_m8, m_zsr_out)

    if use_o7:
        # CALCO7 (isofwd.f:7459-7488): MOLAL(3) = 2*chi2 + psi4, HSO4- = 0, GNH3 = chi4 - psi4
        is_o7, na_o7, k_o7, mg_o7, so4_o7, chi9_o7, chi2_o7, chi4_o7 = _cmaq_o7_prealloc(wi)
        psi4_raw = chi4_o7 * s_nh4 - (2.0 * chi2_o7) * s_nh3g
        psi4_pos = psi4_raw > 0.0
        psi4 = jnp.where(psi4_pos, psi4_raw, 0.0)
        nh4_o7 = 2.0 * chi2_o7 + psi4
        g_nh3_o7 = jnp.where(psi4_pos, (chi4_o7 + 2.0 * chi2_o7) * s_nh3g, chi4_o7)
        molal_o7 = jnp.stack([h, na_o7, nh4_o7, cl_m, so4_o7, zero, no3_m, zero, k_o7, mg_o7])
        gas_o7 = jnp.stack([g_nh3_o7, g_hno3, g_hcl])
        m_zsr_o7 = jnp.stack([na_o7, w_so4, nh4_o7, no3_m, cl_m, chi9_o7, k_o7, mg_o7])
        molal_out = jnp.where(is_o7, molal_o7, molal_out)
        gas_out = jnp.where(is_o7, gas_o7, gas_out)
        m_zsr_out = jnp.where(is_o7, m_zsr_o7, m_zsr_out)

    if use_p13:
        # FUNCP13 speciation (isofwd.f:11783-11826): MOLAL holds only the dissolved
        # pre-allocated salts plus the volatile NH4, NO3 and Cl; HSO4- = 0.
        pre = _cmaq_p13_prealloc(wi)
        psi4, psi5, psi6, _ = _p13_cmaq_partition(y, pre, omega, ln_anh3, ln_ahno3, ln_ahcl)
        no3_p13 = psi5 + pre.no3_fix
        cl_p13 = psi6 + pre.cl_fix
        molal_p13 = jnp.stack(
            [h, pre.na_aq, psi4, cl_p13, pre.so4_aq, zero, no3_p13, pre.ca_aq, pre.k_aq, pre.mg_aq]
        )
        gas_p13 = jnp.stack(
            [
                _clip_nonneg(pre.chi4 - psi4),
                _clip_nonneg(pre.chi5 - psi5),
                _clip_nonneg(pre.chi6 - psi6),
            ]
        )
        # ZSR pairing in the P13 branch reproduces CALCMR case 'P' (isocom.f) from these ions.
        m_zsr_p13 = jnp.stack([w_na, w_so4, psi4, no3_p13, cl_p13, w_ca, w_k, w_mg])
        molal_out = jnp.where(pre.is_p13, molal_p13, molal_out)
        gas_out = jnp.where(pre.is_p13, gas_p13, gas_out)
        m_zsr_out = jnp.where(pre.is_p13, m_zsr_p13, m_zsr_out)

    return molal_out, gas_out, oh, caso4, m_zsr_out, water


def _fwd_residual(
    x: jax.Array,
    theta: jax.Array,
    row0_scale: jax.Array | None = None,
    *,
    cmaq_iso_compat: bool = False,
) -> jax.Array:
    """7D coupled metastable equilibrium residual ``F_fwd(x, theta) = 0``.

    State ``x = (y, omega, ln_g5, ln_g7, ln_g8, ln_g10, ln_g11)`` (shape ``(7,)``):
    - ``F[0]``: Row-equilibrated charge balance ``f_fwd(y) / s_0``
    - ``F[1]``: Log-water fixed-point ``omega - ln(W_zsr(m(x), RH))``
    - ``F[2:7]``: Log-activity fixed-point ``ln_g_act - ln_g_km(m(x), exp(omega), T)``

    Args:
        x: Forward state vector, shape ``(7,)`` ``[1]``.
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        row0_scale: Optional fixed row-0 scaling factor ``s_0``, shape ``()`` ``[mol m^-3]``.

    Returns:
        Dimensionless residual vector ``F_fwd``, shape ``(7,)`` ``[1]``.
    """
    y = x[0]
    omega = x[1]
    ln_g_act = x[2:7]

    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]

    ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl = _fwd_effective_log_k(omega, ln_g_act, rh, temp)
    f0, df0_dy = _fwd_charge_and_deriv(
        y, wi, ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl, cmaq_iso_compat=cmaq_iso_compat,
        omega=omega,
    )

    if row0_scale is None:
        s0 = jax.lax.stop_gradient(jnp.maximum(df0_dy, 1.0e-300))
    else:
        s0 = row0_scale

    molal, _, _, _, m_comp_zsr, water = _fwd_speciate_from_x(
        x, theta, cmaq_iso_compat=cmaq_iso_compat
    )
    w_zsr = calc_zsr_water(m_comp_zsr, rh, w_regime=wi, mode_reverse=False)
    ln_w_zsr = _safe_log(w_zsr, W_MIN)

    ln_g_all, _ = _calc_log_gama_and_ionic_single(molal, water, temp)
    ln_g_km = ln_g_all[_ACT_GAMA_IDX]

    return jnp.concatenate(
        [
            jnp.array([f0 / s0, omega - ln_w_zsr]),
            ln_g_act - ln_g_km,
        ]
    )


@partial(jax.jit, static_argnums=(6, 7))
def _fwd_solve_inner_y(
    omega: jax.Array,
    ln_g_act: jax.Array,
    wi: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
    y_init: jax.Array,
    n_inner: int = 32,
    cmaq_iso_compat: bool = False,
) -> jax.Array:
    """Solve inner 1D charge neutrality ``f_fwd(y) = 0`` for fixed ``(omega, ln_g_act)``."""
    ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl = _fwd_effective_log_k(omega, ln_g_act, rh, temp)
    y_lo, y_hi = _fwd_y_bracket(wi, ln_aw, use_p13=_unpack_fwd_compat(cmaq_iso_compat)[2])
    return _solve_1d_y_bracketed(
        lambda y: _fwd_charge_and_deriv(
            y, wi, ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl, cmaq_iso_compat=cmaq_iso_compat,
            omega=omega,
        ),
        y_lo,
        y_hi,
        y_init,
        n_iter=n_inner,
    )


@partial(jax.jit, static_argnums=(3, 4))
def _eval_fwd_G(
    z: jax.Array,
    y_hint: jax.Array,
    theta: jax.Array,
    n_inner: int = 24,
    cmaq_iso_compat: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate Forward fixed-point map ``G_fwd(z) = (ln W_zsr, ln gamma_KM)`` on ``f0(y*, z) = 0``.

    Args:
        z: Reduced state ``(omega, ln_g5, ln_g7, ln_g8, ln_g10, ln_g11)``, shape ``(6,)`` ``[1]``.
        y_hint: Initial guess for ``y = ln[H+]``, shape ``()`` ``[1]``.
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        n_inner: Inner 1D safeguarded Newton-bisection iterations.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        Tuple ``(y_star, g_z)`` with ``y_star`` shape ``()`` ``[1]`` and ``g_z`` shape ``(6,)`` ``[1]``.
    """
    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]
    omega = z[0]
    ln_g = z[1:6]

    y_star = _fwd_solve_inner_y(
        omega, ln_g, wi, rh, temp, y_hint, n_inner=n_inner, cmaq_iso_compat=cmaq_iso_compat
    )
    x = jnp.concatenate([jnp.array([y_star]), z])
    molal, _, _, _, m_comp_zsr, water = _fwd_speciate_from_x(
        x, theta, cmaq_iso_compat=cmaq_iso_compat
    )
    w_zsr = calc_zsr_water(m_comp_zsr, rh, w_regime=wi, mode_reverse=False)
    ln_w_zsr = _safe_log(w_zsr, W_MIN)
    ln_g_all, _ = _calc_log_gama_and_ionic_single(molal, water, temp)
    g_z = jnp.concatenate([jnp.array([ln_w_zsr]), ln_g_all[_ACT_GAMA_IDX]])
    return y_star, g_z


def _schur_lm_loop(
    z0: jax.Array,
    y0: jax.Array,
    res_fn: Callable[[jax.Array], jax.Array],
    eval_G: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    z_lo: jax.Array,
    z_hi: jax.Array,
    n_iter: int | jax.Array,
    max_step: float = 6.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Adaptive Schur-complement Marquardt-LM solver on the exact charge manifold ``f0(y*(z), z) = 0``.

    Computes the exact reduced Jacobian ``J_red = J_zz - J_zy J_yy^{-1} J_yz`` from
    a single forward-mode Jacobian of ``res_fn`` (never differentiating through
    inner 1D RTSAFE), then takes an exact Newton step (when ``lam <= 1e-8``) or a
    Marquardt-damped LM step with 3-point first-accept Armijo backtracking.

    Args:
        z0: Initial reduced state ``z``, shape ``(d,)`` ``[1]``.
        y0: Initial ``y = ln[H+]`` on the charge manifold, shape ``()`` ``[1]``.
        res_fn: Full ``(d+1)``-D residual ``F(x)`` where ``x = (y, z)``.
        eval_G: Fixed-point map ``(z, y_hint) -> (y_star, G(z))`` on ``f0 = 0``.
        z_lo: Lower physical bounds for ``z``, shape ``(d,)`` ``[1]``.
        z_hi: Upper physical bounds for ``z``, shape ``(d,)`` ``[1]``.
        n_iter: Number of Schur-LM iterations (static or traced scalar integer).
        max_step: Maximum infinity-norm step size in ``z`` ``[1]``.

    Returns:
        Tuple ``(z_star, y_star, res_inf)`` with ``z_star`` shape ``(d,)``,
        ``y_star`` shape ``()``, and final reduced residual infinity norm ``res_inf`` shape ``()``.
    """
    d = z0.shape[0]
    eye_d = jnp.eye(d, dtype=jnp.float64)
    ls_fracs = jnp.array([1.0, 0.25, 0.015625], dtype=jnp.float64)

    y_init, g_init = eval_G(z0, y0)
    r_init = z0 - g_init
    res0_inf = jnp.max(jnp.abs(r_init))
    m_init = 0.5 * jnp.sum(r_init * r_init)
    m_init = jnp.where(jnp.isfinite(m_init), m_init, 1.0e300)
    done0 = res0_inf < 1.0e-13

    def _step_fn(carry):
        z, y, r, m0, lam, _ = carry
        x_cur = jnp.concatenate([jnp.array([y]), z])
        jx = jax.jacfwd(res_fn)(x_cur)

        j_yy = jx[0, 0]
        j_yy_safe = jnp.where(jnp.abs(j_yy) > 1.0e-30, j_yy, 1.0)
        j_yz = jx[0, 1:]
        j_zy = jx[1:, 0]
        j_zz = jx[1:, 1:]
        j_red = j_zz - jnp.outer(j_zy, j_yz) / j_yy_safe

        # Pure Newton when lam <= 1e-8; Marquardt-scaled LM otherwise
        dz_newt = -jnp.linalg.solve(j_red + 1.0e-14 * eye_d, r)
        jtj = j_red.T @ j_red
        g_vec = j_red.T @ r
        diag_scale = jnp.diag(jnp.diag(jtj) + 1.0)
        dz_lm = -jnp.linalg.solve(jtj + lam * diag_scale, g_vec)

        use_newt = (lam <= 1.0e-8) & jnp.all(jnp.isfinite(dz_newt))
        dz_raw = jnp.where(use_newt, dz_newt, dz_lm)
        dz_raw = jnp.where(jnp.all(jnp.isfinite(dz_raw)), dz_raw, jnp.zeros_like(z))

        step_norm = jnp.max(jnp.abs(dz_raw))
        scale = jnp.where(
            step_norm > max_step, max_step / jnp.maximum(step_norm, 1.0e-30), 1.0
        )
        dz = dz_raw * scale

        # Compact 3-point first-accept Armijo backtracking (single HLO copy of eval_G)
        def _ls_eval(ls_carry, k):
            z_b, y_b, r_b, m_b, _, _ = ls_carry
            frac = ls_fracs[k]
            zc = _safe_clip(z + frac * dz, z_lo, z_hi)
            dy_pred = _safe_clip(-jnp.dot(j_yz, zc - z) / j_yy_safe, -20.0, 20.0)
            yc, gc = eval_G(zc, y + dy_pred)
            rc = zc - gc
            mc = 0.5 * jnp.sum(rc * rc)
            mc = jnp.where(jnp.isfinite(mc), mc, 1.0e300)
            ok = mc < m0
            return (
                jnp.where(ok, zc, z_b),
                jnp.where(ok, yc, y_b),
                jnp.where(ok, rc, r_b),
                jnp.where(ok, mc, m_b),
                ok,
                jnp.where(ok, k, jnp.asarray(-1, dtype=jnp.int32)),
            )

        def _ls_body(k, ls_carry):
            accepted = ls_carry[4]
            return jax.lax.cond(
                accepted, lambda c: c, lambda c: _ls_eval(c, k), ls_carry
            )

        ls_init = (z, y, r, m0, jnp.asarray(False), jnp.asarray(-1, dtype=jnp.int32))
        z_next, y_next, r_next, m_next, accepted, acc_idx = jax.lax.fori_loop(
            0, 3, _ls_body, ls_init
        )

        lam_next = jnp.where(
            acc_idx == 0,
            jnp.maximum(lam * 0.1, 1.0e-12),
            jnp.where(
                accepted,
                jnp.maximum(lam * 0.5, 1.0e-12),
                jnp.minimum(jnp.maximum(lam * 10.0, 1.0e-2), 1.0e10),
            ),
        )
        done_next = jnp.max(jnp.abs(r_next)) < 1.0e-13
        return (z_next, y_next, r_next, m_next, lam_next, done_next)

    def _body(_, carry):
        done = carry[5]
        return jax.lax.cond(done, lambda c: c, _step_fn, carry)

    init_carry = (z0, y_init, r_init, m_init, jnp.asarray(1.0e-10, dtype=jnp.float64), done0)
    z_out, y_out, r_out, _, _, _ = jax.lax.fori_loop(0, n_iter, _body, init_carry)
    return z_out, y_out, jnp.max(jnp.abs(r_out))


def _schur_newton_fast_loop(
    z0: jax.Array,
    y0: jax.Array,
    res_fn,
    eval_G,
    z_lo: jax.Array,
    z_hi: jax.Array,
    n_iter: int,
    max_step: float = 6.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fast branchless 1-point Schur-Newton loop for Pass-1 GPU throughput.

    Avoids ``vmap(lax.cond)`` 3-point Armijo line-search duplication inside Pass 1:
    takes a single monotonic-descent Schur-Newton step per iteration and leaves the
    ``<1%`` difficult cells to the untouched ``_packed_rescue_batch`` solver.

    Args:
        z0: Initial reduced state ``z``, shape ``(d,)`` ``[1]``.
        y0: Initial ``y = ln[H+]``, shape ``()`` ``[1]``.
        res_fn: Full ``(d+1)``-D residual ``F(x)`` where ``x = (y, z)``.
        eval_G: Fixed-point map ``(z, y_hint) -> (y_star, G(z))`` on ``f0 = 0``.
        z_lo: Lower physical bounds for ``z``, shape ``(d,)`` ``[1]``.
        z_hi: Upper physical bounds for ``z``, shape ``(d,)`` ``[1]``.
        n_iter: Static Newton iteration budget.
        max_step: Maximum infinity-norm step size in ``z`` ``[1]``.

    Returns:
        Tuple ``(z_star, y_star, res_inf)`` with ``z_star`` shape ``(d,)``,
        ``y_star`` shape ``()``, and final reduced residual infinity norm ``res_inf``.
    """
    d = z0.shape[0]
    eye_d = jnp.eye(d, dtype=jnp.float64)

    y_init, g_init = eval_G(z0, y0)
    r_init = z0 - g_init
    m_raw0 = 0.5 * jnp.sum(r_init * r_init)
    m_init = jnp.where(jnp.isfinite(m_raw0), m_raw0, 1.0e300)

    def _body(_, carry):
        z, y, r, m0, alpha = carry
        done = jnp.max(jnp.abs(r)) < 1.0e-15
        x_cur = jnp.concatenate([jnp.array([y]), z])
        jx = jax.jacfwd(res_fn)(x_cur)

        j_yy = jx[0, 0]
        j_yy_safe = jnp.where(jnp.abs(j_yy) > 1.0e-30, j_yy, 1.0)
        j_yz = jx[0, 1:]
        j_zy = jx[1:, 0]
        j_zz = jx[1:, 1:]
        j_red = j_zz - jnp.outer(j_zy, j_yz) / j_yy_safe

        dz_raw = -jnp.linalg.solve(j_red + 1.0e-14 * eye_d, r)
        dz_raw = jnp.where(jnp.all(jnp.isfinite(dz_raw)), dz_raw, jnp.zeros_like(z))
        step_norm = jnp.max(jnp.abs(dz_raw))
        scale = jnp.where(
            step_norm > max_step, max_step / jnp.maximum(step_norm, 1.0e-30), 1.0
        )
        dz = dz_raw * scale

        zc = _safe_clip(z + alpha * dz, z_lo, z_hi)
        dy_pred = _safe_clip(-jnp.dot(j_yz, zc - z) / j_yy_safe, -20.0, 20.0)
        yc, gc = eval_G(zc, y + dy_pred)
        rc = zc - gc
        mc_raw = 0.5 * jnp.sum(rc * rc)
        mc = jnp.where(jnp.isfinite(mc_raw), mc_raw, 1.0e300)
        accept = (~done) & (mc < m0)
        alpha_next = jnp.where(
            done,
            alpha,
            jnp.where(
                accept,
                jnp.minimum(alpha * 2.0, 1.0),
                jnp.maximum(alpha * 0.25, 1.0 / 64.0),
            ),
        )
        return (
            jnp.where(accept, zc, z),
            jnp.where(accept, yc, y),
            jnp.where(accept, rc, r),
            jnp.where(accept, mc, m0),
            alpha_next,
        )

    z_out, y_out, r_out, _, _ = jax.lax.fori_loop(
        0, n_iter, _body, (z0, y_init, r_init, m_init, jnp.asarray(1.0, dtype=jnp.float64))
    )
    return z_out, y_out, jnp.max(jnp.abs(r_out))


def _adaptive_picard_loop(
    z0: jax.Array,
    y0: jax.Array,
    eval_G: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    z_lo: jax.Array,
    z_hi: jax.Array,
    n_iter: int = 200,
    alpha_init: float = 0.20,
    alpha_min: float = 0.005,
    alpha_max: float = 0.35,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-Jacobian adaptive-damping fixed-point solver on ``z = G(z)``.

    Automatically adapts the relaxation factor ``alpha`` using the directional
    residual inner product ``dot(r_next, r)``:
    - When ``dot(r_next, r) < 0`` (sign-flip oscillation on steep high-``I``
      cliffs with ``eig(J_red) ~ 10-150``), halves ``alpha`` down to ``alpha_min``
      until ``|1 - alpha * lambda_max| < 1``.
    - When ``dot(r_next, r) >= 0`` (monotone march across bisulfate saddles or
      evaporation ramps), grows ``alpha`` up to ``alpha_max`` to traverse
      long ramps rapidly without stalling in non-zero merit dips.

    Args:
        z0: Initial reduced state ``z``, shape ``(d,)`` ``[1]``.
        y0: Initial ``y = ln[H+]``, shape ``()`` ``[1]``.
        eval_G: Fixed-point map ``(z, y_hint) -> (y_star, G(z))`` on ``f0 = 0``.
        z_lo: Lower physical bounds for ``z``, shape ``(d,)`` ``[1]``.
        z_hi: Upper physical bounds for ``z``, shape ``(d,)`` ``[1]``.
        n_iter: Maximum damped fixed-point iterations (default ``200``).
        alpha_init: Initial relaxation factor (default ``0.20``).
        alpha_min: Minimum relaxation factor for steep cliffs (default ``0.005``).
        alpha_max: Maximum relaxation factor for smooth ramps (default ``0.35``).

    Returns:
        Tuple ``(z_pol, y_pol, best_z, best_y, best_res_inf)`` where
        ``(z_pol, y_pol)`` is ``(best_z, best_y)`` if ``best_res_inf < 1e-3``
        else the final iterate ``(z_end, y_end)`` so Schur-LM polishes from
        the far side of traversed saddles.
    """
    y_init, g_init = eval_G(z0, y0)
    r_init = z0 - g_init
    res_init = jnp.max(jnp.abs(r_init))
    res_init = jnp.where(jnp.isfinite(res_init), res_init, 1.0e300)

    def _step_fn(carry):
        z, y, r, alpha, best_z, best_y, best_res, _ = carry

        z_next = _safe_clip(z - alpha * r, z_lo, z_hi)
        y_next, g_next = eval_G(z_next, y)
        r_next = z_next - g_next
        res_next = jnp.max(jnp.abs(r_next))
        res_next = jnp.where(jnp.isfinite(res_next), res_next, 1.0e300)
        res_cur = jnp.max(jnp.abs(r))

        # Halve alpha on sign-flip oscillation or sharp residual jump; otherwise ramp up
        oscillating = (jnp.dot(r_next, r) < 0.0) | (res_next > 1.8 * jnp.maximum(res_cur, 1.0e-15))
        alpha_next = jnp.where(
            oscillating,
            jnp.maximum(alpha * 0.5, alpha_min),
            jnp.minimum(alpha * 1.08, alpha_max),
        )

        is_better = res_next < best_res
        best_z_next = jnp.where(is_better, z_next, best_z)
        best_y_next = jnp.where(is_better, y_next, best_y)
        best_res_next = jnp.where(is_better, res_next, best_res)
        done_next = res_next < 1.0e-12

        return (
            z_next,
            y_next,
            r_next,
            alpha_next,
            best_z_next,
            best_y_next,
            best_res_next,
            done_next,
        )

    def _body(_, carry):
        done = carry[7]
        return jax.lax.cond(done, lambda c: c, _step_fn, carry)

    init_carry = (
        z0,
        y_init,
        r_init,
        jnp.asarray(alpha_init, dtype=jnp.float64),
        z0,
        y_init,
        res_init,
        res_init < 1.0e-12,
    )
    z_end, y_end, _, _, best_z, best_y, best_res, _ = jax.lax.fori_loop(
        0, n_iter, _body, init_carry
    )
    use_best = best_res < 1.0e-3
    z_pol = jnp.where(use_best, best_z, z_end)
    y_pol = jnp.where(use_best, best_y, y_end)
    return z_pol, y_pol, best_z, best_y, best_res


def _picard_warmstart(
    z0: jax.Array,
    y0: jax.Array,
    eval_G: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    z_lo: jax.Array,
    z_hi: jax.Array,
    n_iter: int = 6,
    alpha: float = 0.75,
) -> tuple[jax.Array, jax.Array]:
    """Run ``n_iter`` damped fixed-point warm-start steps on ``z = G(z)``.

    Args:
        z0: Initial reduced state ``z``, shape ``(d,)`` ``[1]``.
        y0: Initial ``y = ln[H+]``, shape ``()`` ``[1]``.
        eval_G: Fixed-point map ``(z, y_hint) -> (y_star, G(z))`` on ``f0 = 0``.
        z_lo: Lower physical bounds for ``z``, shape ``(d,)`` ``[1]``.
        z_hi: Upper physical bounds for ``z``, shape ``(d,)`` ``[1]``.
        n_iter: Number of damped fixed-point iterations (default ``6``).
        alpha: Relaxation factor in ``(0, 1]`` (default ``0.75``).

    Returns:
        Tuple ``(z_out, y_out)`` with shapes ``(d,)`` ``[1]`` and ``()`` ``[1]``.
    """

    def _step_fn(carry):
        z, y, _ = carry
        y_new, g_z = eval_G(z, y)
        res_inf = jnp.max(jnp.abs(z - g_z))
        is_conv = res_inf < 1.0e-12
        z_next = _safe_clip((1.0 - alpha) * z + alpha * g_z, z_lo, z_hi)
        return (jnp.where(is_conv, z, z_next), y_new, is_conv)

    def _body(_, carry):
        done = carry[2]
        return jax.lax.cond(done, lambda c: c, _step_fn, carry)

    z_out, y_out, _ = jax.lax.fori_loop(
        0, n_iter, _body, (z0, y0, jnp.asarray(False))
    )
    return z_out, y_out


def _packed_rescue_batch(
    theta_flat: jax.Array,
    x1_all: jax.Array,
    res1_all: jax.Array,
    rescue_fn: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
    chunk_max: int = 256,
) -> jax.Array:
    """Rescue only unconverged cells in a batch via static-chunk gather/scatter.

    Avoids evaluating expensive rescue stages across the >99.5% of cells that
    already converged in Pass 1 under ``jax.vmap``, while remaining 100% static-
    shape XLA/GPU-compilable and bit-for-bit identical to single-cell rescue.

    Args:
        theta_flat: Flattened parameter batch, shape ``(N, p)``.
        x1_all: Pass-1 state batch, shape ``(N, d)`` ``[1]``.
        res1_all: Pass-1 reduced residual infinity norms, shape ``(N,)`` ``[1]``.
        rescue_fn: Mini-batch rescue callable ``(theta, x1, res1) -> x_star`` over ``chunk``
            cells. Empty slots are passed with ``res1 = 0``, i.e. already converged.
        chunk_max: Static gather/scatter mini-batch width (default ``256``).

    Returns:
        Converged state batch ``x_out``, shape ``(N, d)`` ``[1]``.
    """
    n_cells = int(theta_flat.shape[0])
    if n_cells == 0:
        return x1_all
    chunk = min(n_cells, chunk_max)
    max_chunks = (n_cells + chunk - 1) // chunk
    bad0 = (res1_all >= 1.0e-10) | (~jnp.isfinite(res1_all))

    def _cond(carry):
        _, bad, step = carry
        return jnp.any(bad) & (step < max_chunks)

    def _body(carry):
        x_all, bad, step = carry
        # Pad inactive slots with out-of-bounds index n_cells so mode='drop'
        # scatters strictly to unique valid unconverged cells with zero overlap
        idx = jnp.nonzero(bad, size=chunk, fill_value=n_cells)[0]
        idx_safe = jnp.minimum(idx, n_cells - 1)
        res_sub = jnp.where(idx < n_cells, res1_all[idx_safe], 0.0)
        x_sub = rescue_fn(theta_flat[idx_safe], x_all[idx_safe], res_sub)
        x_all_next = x_all.at[idx].set(x_sub, mode="drop")
        bad_next = bad.at[idx].set(False, mode="drop")
        return (x_all_next, bad_next, step + 1)

    x_out, _, _ = jax.lax.while_loop(
        _cond, _body, (x1_all, bad0, jnp.asarray(0, dtype=jnp.int32))
    )
    return x_out


@partial(jax.jit, static_argnums=(5,))
def _fwd_schur_lm_stage(
    z0: jax.Array,
    y0: jax.Array,
    theta: jax.Array,
    tau: jax.Array,
    n_iter: jax.Array,
    cmaq_iso_compat: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single compiled Schur-LM stage for Forward mode (shared across all 4 passes).

    Parameterizes activity-coefficient coupling by ``tau in (0, 1]`` (``tau = 1.0``
    for the physical equilibrium, ``tau < 1.0`` for homotopy continuation), so XLA
    compiles the ``jacfwd`` Schur-LM loop once instead of duplicating it across passes.

    Args:
        z0: Initial reduced state ``(omega, ln_g[0..4])``, shape ``(6,)`` ``[1]``.
        y0: Initial ``y = ln[H+]``, shape ``()`` ``[1]``.
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        tau: Homotopy scaling factor for activity coefficients, shape ``()`` ``[1]``.
        n_iter: Number of Schur-LM iterations, scalar int32.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        Tuple ``(z_star, y_star, res_inf)`` with shapes ``(6,)``, ``()``, ``()``.
    """
    om_min = float(np.log(W_MIN))
    g_lo = LOG10_GAMA_MIN * LN10
    g_hi = LOG10_GAMA_MAX * LN10
    z_lo = jnp.array([om_min, g_lo, g_lo, g_lo, g_lo, g_lo], dtype=jnp.float64)
    z_hi = jnp.array([20.0, g_hi, g_hi, g_hi, g_hi, g_hi], dtype=jnp.float64)

    def _eval_G_tau(zz: jax.Array, yh: jax.Array) -> tuple[jax.Array, jax.Array]:
        yn, gz = _eval_fwd_G(zz, yh, theta, n_inner=24, cmaq_iso_compat=cmaq_iso_compat)
        return yn, jnp.concatenate([gz[0:1], tau * gz[1:6]])

    def _res_fn_tau(xx: jax.Array) -> jax.Array:
        r = _fwd_residual(xx, theta, cmaq_iso_compat=cmaq_iso_compat)
        return jnp.concatenate([r[0:2], (1.0 - tau) * xx[2:7] + tau * r[2:7]])

    return _schur_lm_loop(z0, y0, _res_fn_tau, _eval_G_tau, z_lo, z_hi, n_iter=n_iter)


def _fwd_final_y_sync(
    x_star: jax.Array,
    theta: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> jax.Array:
    """Conditional final 1D charge-balance sync for Forward state ``x_star``.

    Args:
        x_star: Converged forward state ``(y, omega, ln_g[0..4])``, shape ``(7,)`` ``[1]``.
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        Synchronized forward state ``x_star``, shape ``(7,)`` ``[1]``.
    """
    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]
    ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl = _fwd_effective_log_k(
        x_star[1], x_star[2:7], rh, temp
    )
    f0, df0_dy = _fwd_charge_and_deriv(
        x_star[0], wi, ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl, cmaq_iso_compat=cmaq_iso_compat,
        omega=x_star[1],
    )
    need_sync = jnp.abs(f0) > 1.0e-13 * jnp.maximum(df0_dy, 1.0e-300)
    y_synced = jax.lax.cond(
        need_sync,
        lambda _: _fwd_solve_inner_y(
            x_star[1],
            x_star[2:7],
            wi,
            rh,
            temp,
            x_star[0],
            n_inner=32,
            cmaq_iso_compat=cmaq_iso_compat,
        ),
        lambda _: x_star[0],
        None,
    )
    return x_star.at[0].set(y_synced)


def _fwd_pass1_single(
    theta: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fast Pass-1 Forward solver (2 Picard + 5 single-point Schur-Newton from neutral seed).

    Converges >99% of atmospheric states directly with ~10x fewer inner RTSAFE
    evaluations than full LM, handing the remaining <1% to ``_packed_rescue_batch``.

    Args:
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        Tuple ``(x1, res1)`` where ``x1`` has shape ``(7,)`` ``[1]`` and ``res1``
        is the reduced residual infinity norm, shape ``()`` ``[1]``.
    """
    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]

    om_min = float(np.log(W_MIN))
    g_lo = LOG10_GAMA_MIN * LN10
    g_hi = LOG10_GAMA_MAX * LN10
    z_lo = jnp.array([om_min, g_lo, g_lo, g_lo, g_lo, g_lo], dtype=jnp.float64)
    z_hi = jnp.array([20.0, g_hi, g_hi, g_hi, g_hi, g_hi], dtype=jnp.float64)
    eval_G = lambda zz, yh: _eval_fwd_G(
        zz, yh, theta, n_inner=14, cmaq_iso_compat=cmaq_iso_compat
    )
    res_fn = lambda xx: _fwd_residual(xx, theta, cmaq_iso_compat=cmaq_iso_compat)

    w0 = calc_zsr_water(wi, rh, w_regime=wi, mode_reverse=False)
    omega0 = _safe_log(w0, W_MIN)
    ln_g0 = jnp.zeros((N_ACT_GAMA,), dtype=jnp.float64)
    z0 = jnp.concatenate([jnp.array([omega0]), ln_g0])
    _, ln_aw0, _, _, _ = _fwd_effective_log_k(omega0, ln_g0, rh, temp)
    y0 = _fwd_solve_inner_y(
        omega0, ln_g0, wi, rh, temp, 0.5 * ln_aw0, n_inner=24, cmaq_iso_compat=cmaq_iso_compat
    )

    z_w1, y_w1 = _picard_warmstart(z0, y0, eval_G, z_lo, z_hi, n_iter=3, alpha=0.75)
    z1, y1, res1 = _schur_newton_fast_loop(z_w1, y_w1, res_fn, eval_G, z_lo, z_hi, n_iter=7)
    return jnp.concatenate([jnp.array([y1]), z1]), res1


def _fwd_rescue_setup(
    theta: jax.Array,
    x1: jax.Array,
    res1: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Per-cell seeds and initial carry for ``_fwd_rescue_stage`` (computed once).

    Args:
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        x1: Pass-1 state ``(y1, z1)``, shape ``(7,)`` ``[1]``.
        res1: Pass-1 reduced residual infinity norm, shape ``()`` ``[1]``.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        ``(seeds, carry)`` with ``seeds = (z0, y0, om_flr, p1_z, p1_y)`` and
        ``carry = (best_z, best_y, best_res, hom_z, hom_y, done)``.
    """
    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]
    om_min = float(np.log(W_MIN))

    w0 = calc_zsr_water(wi, rh, w_regime=wi, mode_reverse=False)
    omega0 = _safe_log(w0, W_MIN)
    ln_g0 = jnp.zeros((N_ACT_GAMA,), dtype=jnp.float64)
    z0 = jnp.concatenate([jnp.array([omega0]), ln_g0])
    _, ln_aw0, _, _, _ = _fwd_effective_log_k(omega0, ln_g0, rh, temp)
    y0 = _fwd_solve_inner_y(
        omega0, ln_g0, wi, rh, temp, 0.5 * ln_aw0, n_inner=32, cmaq_iso_compat=cmaq_iso_compat
    )

    # Dry non-volatile water floor (shared by Pass 2 and Pass 3)
    z_dry = jnp.array([om_min, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    _, ln_aw_dry, _, _, _ = _fwd_effective_log_k(
        jnp.asarray(om_min, dtype=jnp.float64), ln_g0, rh, temp
    )
    _, g_dry = _eval_fwd_G(
        z_dry, 0.5 * ln_aw_dry, theta, n_inner=28, cmaq_iso_compat=cmaq_iso_compat
    )
    om_flr = g_dry[0]

    p1_y = x1[0]
    p1_z = x1[1:7]
    return (z0, y0, om_flr, p1_z, p1_y), (p1_z, p1_y, res1, z0, y0, res1 < 1.0e-10)


def _fwd_rescue_stage(
    k: jax.Array,
    theta: jax.Array,
    seeds: tuple[jax.Array, ...],
    carry: tuple[jax.Array, ...],
    *,
    cmaq_iso_compat: bool = False,
) -> tuple[jax.Array, ...]:
    """One forward rescue stage for one cell; a cell that is already done is unchanged.

    Stages (Passes 2–5), all through one ``_fwd_schur_lm_stage`` call in the HLO graph:
    - ``k = 0`` (Pass 2): targeted basin seed (dry-floor evaporation or bisulfate saddle)
    - ``k = 1`` (Pass 3): high-``I`` clamped-``gamma`` basin seed (solves fold/Hopf dips)
    - ``k = 2`` (Pass 4): adaptive-damping Picard (``alpha_min = 0.005``, ``n_iter = 200``)
      + Schur-LM polish (solves steep negative-feedback cliffs with ``eig ~ 20-150``)
    - ``k = 3..6`` (Pass 5): activity-coefficient homotopy ``tau = 0.20 -> 0.50 -> 0.80 -> 1.0``

    Args:
        k: Stage index, scalar int. Must stay unbatched under ``vmap`` (``in_axes=None``).
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        seeds: Per-cell seeds from ``_fwd_rescue_setup``.
        carry: Per-cell state from ``_fwd_rescue_setup`` or the previous stage.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        Updated carry, same structure as ``carry``.
    """
    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]
    z0, y0, om_flr, p1_z, p1_y = seeds
    omega0 = z0[0]
    ln_g0 = z0[1:6]

    om_min = float(np.log(W_MIN))
    g_lo = LOG10_GAMA_MIN * LN10
    g_hi = LOG10_GAMA_MAX * LN10
    z_lo = jnp.array([om_min, g_lo, g_lo, g_lo, g_lo, g_lo], dtype=jnp.float64)
    z_hi = jnp.array([20.0, g_hi, g_hi, g_hi, g_hi, g_hi], dtype=jnp.float64)
    taus = jnp.array([1.0, 1.0, 1.0, 0.20, 0.50, 0.80, 1.0], dtype=jnp.float64)
    n_iters = jnp.array([18, 28, 16, 12, 12, 12, 12], dtype=jnp.int32)
    eval_G = lambda zz, yh: _eval_fwd_G(
        zz, yh, theta, n_inner=24, cmaq_iso_compat=cmaq_iso_compat
    )

    def _prep_pass2(_):
        is_alk_cliff = (p1_z[3] > 5.0) & (p1_y < -40.0)
        is_evap = (~is_alk_cliff) & (om_flr < omega0 - 1.5) & (p1_z[0] > om_flr + 0.5)
        z_alk = jnp.array([om_flr, -11.0, 0.0, 11.0, 0.0, 11.0], dtype=jnp.float64)
        z_flr = jnp.concatenate([jnp.array([om_flr]), ln_g0])
        z_sad = jnp.array([omega0, 0.0, -3.0, 2.0, 0.0, 0.0], dtype=jnp.float64)
        z_p2 = jnp.where(is_alk_cliff, z_alk, jnp.where(is_evap, z_flr, z_sad))
        _, ln_aw_p2, _, _, _ = _fwd_effective_log_k(z_p2[0], z_p2[1:6], rh, temp)
        y_p2 = _fwd_solve_inner_y(
            z_p2[0],
            z_p2[1:6],
            wi,
            rh,
            temp,
            0.5 * ln_aw_p2,
            n_inner=32,
            cmaq_iso_compat=cmaq_iso_compat,
        )
        return z_p2, y_p2

    def _prep_pass3_hi_clamp(_):
        om_hi = _safe_clip(om_flr - 1.5, om_min, 20.0)
        z_hc = jnp.array([om_hi, -8.0, 11.0, 11.5, 10.0, 11.5], dtype=jnp.float64)
        _, ln_aw_hc, _, _, _ = _fwd_effective_log_k(z_hc[0], z_hc[1:6], rh, temp)
        y_hc = _fwd_solve_inner_y(
            z_hc[0],
            z_hc[1:6],
            wi,
            rh,
            temp,
            0.5 * ln_aw_hc,
            n_inner=32,
            cmaq_iso_compat=cmaq_iso_compat,
        )
        return z_hc, y_hc

    def _prep_pass4_picard(_):
        return _adaptive_picard_loop(
            z0, y0, eval_G, z_lo, z_hi, n_iter=200, alpha_init=0.20, alpha_min=0.005, alpha_max=0.35
        )

    best_z, best_y, best_res, hom_z, hom_y, done = carry

    z_p2, y_p2 = jax.lax.cond(k == 0, _prep_pass2, lambda _: (z0, y0), None)
    z_p3, y_p3 = jax.lax.cond(k == 1, _prep_pass3_hi_clamp, lambda _: (z0, y0), None)
    z_pol4, y_pol4, z_ap4, y_ap4, r_ap4 = jax.lax.cond(
        k == 2,
        _prep_pass4_picard,
        lambda _: (z0, y0, z0, y0, jnp.asarray(1.0e300, dtype=jnp.float64)),
        None,
    )

    z_hom_in = jnp.where(k == 3, z0, hom_z)
    y_hom_in = jnp.where(k == 3, y0, hom_y)
    z_seed = jnp.where(
        k == 0, z_p2, jnp.where(k == 1, z_p3, jnp.where(k == 2, z_pol4, z_hom_in))
    )
    y_seed = jnp.where(
        k == 0, y_p2, jnp.where(k == 1, y_p3, jnp.where(k == 2, y_pol4, y_hom_in))
    )

    z_out, y_out, r_out = _fwd_schur_lm_stage(
        z_seed, y_seed, theta, taus[k], n_iters[k], cmaq_iso_compat
    )

    # For Pass 4 (k=2), retain best pre-polish Picard iterate if it had lower residual
    pre_better = (k == 2) & (r_ap4 < r_out)
    z_cand = jnp.where(pre_better, z_ap4, z_out)
    y_cand = jnp.where(pre_better, y_ap4, y_out)
    r_cand = jnp.where(pre_better, r_ap4, r_out)

    is_phys = (k <= 2) | (k == 6)
    use_cand = is_phys & (r_cand < best_res)
    best_z_n = jnp.where(use_cand, z_cand, best_z)
    best_y_n = jnp.where(use_cand, y_cand, best_y)
    best_res_n = jnp.where(use_cand, r_cand, best_res)

    hom_z_n = jnp.where(k >= 3, z_out, hom_z)
    hom_y_n = jnp.where(k >= 3, y_out, hom_y)
    done_n = best_res_n < 1.0e-10
    out = (best_z_n, best_y_n, best_res_n, hom_z_n, hom_y_n, done_n)
    # A finished cell keeps its state while other cells of the batch continue.
    return jax.tree_util.tree_map(lambda old, new: jnp.where(done, old, new), carry, out)


def _fwd_rescue_loop(
    stage_fn: Callable[[jax.Array, tuple[jax.Array, ...]], tuple[jax.Array, ...]],
    carry: tuple[jax.Array, ...],
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """Run rescue stages ``k = 0..6`` until every cell in ``carry`` is done.

    Do not put this loop inside a ``vmap``, and do not wrap the stage in
    ``lax.cond(done, ...)``. ``done`` differs by cell, so either one makes ``vmap``
    batch the stage index ``k``. The ``k == 0/1/2`` conds in ``_fwd_rescue_stage`` then
    become selects, and the 200-iteration Picard loop runs in every stage. Put the
    ``vmap`` inside ``stage_fn``, with ``k`` unbatched, as in ``_fwd_rescue_batch``.

    Args:
        stage_fn: ``(k, carry) -> carry`` for one cell or for a whole batch.
        carry: Initial carry, one cell or batched along axis 0.

    Returns:
        ``(carry, n_stages)`` with the number of stages run.
    """
    (k_end, carry) = jax.lax.while_loop(
        lambda kc: (kc[0] < 7) & jnp.any(~kc[1][5]),
        lambda kc: (kc[0] + 1, stage_fn(kc[0], kc[1])),
        (jnp.asarray(0, dtype=jnp.int32), carry),
    )
    return carry, k_end


def _fwd_rescue_single(
    theta: jax.Array,
    x1: jax.Array,
    res1: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> jax.Array:
    """Multi-stage Forward rescue for one cell that missed Pass 1 (see ``_fwd_rescue_stage``).

    Do not ``vmap`` this function (see ``_fwd_rescue_loop``); use ``_fwd_rescue_batch``.

    Args:
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        x1: Pass-1 state ``(y1, z1)``, shape ``(7,)`` ``[1]``.
        res1: Pass-1 reduced residual infinity norm, shape ``()`` ``[1]``.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        Converged forward state ``x_star``, shape ``(7,)`` ``[1]``.
    """
    seeds, carry = _fwd_rescue_setup(theta, x1, res1, cmaq_iso_compat=cmaq_iso_compat)

    def _stage(k, c):
        # The loop already stops when `done`, so this cond never skips a stage. It keeps the
        # stage in its own XLA computation; without it CPU results move by ~2e-15.
        return jax.lax.cond(
            c[5],
            lambda c: c,
            lambda c: _fwd_rescue_stage(k, theta, seeds, c, cmaq_iso_compat=cmaq_iso_compat),
            c,
        )

    carry, _ = _fwd_rescue_loop(_stage, carry)
    return jnp.concatenate([jnp.array([carry[1]]), carry[0]])


def _fwd_rescue_batch(
    theta: jax.Array,
    x1: jax.Array,
    res1: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> jax.Array:
    """Multi-stage Forward rescue for a mini-batch, stopping once every cell is done.

    Args:
        theta: Non-negative parameter batch, shape ``(N, 10)``.
        x1: Pass-1 state batch, shape ``(N, 7)`` ``[1]``.
        res1: Pass-1 reduced residual infinity norms, shape ``(N,)`` ``[1]``.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        Converged forward state batch ``x_star``, shape ``(N, 7)`` ``[1]``.
    """
    seeds, carry = jax.vmap(partial(_fwd_rescue_setup, cmaq_iso_compat=cmaq_iso_compat))(
        theta, x1, res1
    )
    stage_v = jax.vmap(
        partial(_fwd_rescue_stage, cmaq_iso_compat=cmaq_iso_compat), in_axes=(None, 0, 0, 0)
    )
    carry, _ = _fwd_rescue_loop(lambda k, c: stage_v(k, theta, seeds, c), carry)
    return jnp.concatenate([carry[1][:, None], carry[0]], axis=1)


@partial(jax.jit, static_argnames=("cmaq_iso_compat",))
def _solve_forward_raw_core(
    theta: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> jax.Array:
    """JIT-compiled single-cell Forward solver core for bit-identical eager/JIT dispatch."""
    x1, res1 = _fwd_pass1_single(theta, cmaq_iso_compat=cmaq_iso_compat)
    x_star = jax.lax.cond(
        res1 < 1.0e-10,
        lambda _: x1,
        lambda _: _fwd_rescue_single(theta, x1, res1, cmaq_iso_compat=cmaq_iso_compat),
        None,
    )
    return _fwd_final_y_sync(x_star, theta, cmaq_iso_compat=cmaq_iso_compat)


def _solve_forward_raw(
    theta: jax.Array,
    *,
    cmaq_iso_compat: "bool | tuple[bool, ...]" = False,
) -> jax.Array:
    """Single-cell metastable Forward equilibrium solver (Pass 1 + conditional rescue).

    Args:
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        cmaq_iso_compat: Forward CMAQ compatibility switches ``(use_m8, use_o7)`` or
            ``(use_m8, use_o7, use_p13)``, or bool (``True`` -> ``(True, True)``,
            ``False`` -> ``(False, False)``; a bool never enables ``P13`` CMAQ mode).

    Returns:
        Converged forward state ``x_star = (y, omega, ln_g[0..4])``, shape ``(7,)`` ``[1]``.
    """
    use_m8, use_o7, use_p13 = _unpack_fwd_compat(cmaq_iso_compat)
    if not (use_m8 or use_o7 or use_p13):
        return _solve_forward_raw_core(theta, cmaq_iso_compat=(False, False))
    wi = theta[0:8]
    use_compat = jnp.asarray(False)
    if use_m8:
        use_compat = use_compat | _cmaq_m8_prealloc(wi)[0]
    if use_o7:
        use_compat = use_compat | _cmaq_o7_prealloc(wi)[0]
    if use_p13:
        use_compat = use_compat | _cmaq_p13_prealloc(wi).is_p13
    mode = (use_m8, use_o7, True) if use_p13 else (use_m8, use_o7)
    return jax.lax.cond(
        use_compat,
        lambda _: _solve_forward_raw_core(theta, cmaq_iso_compat=mode),
        lambda _: _solve_forward_raw_core(theta, cmaq_iso_compat=(False, False)),
        None,
    )


def _solve_forward_batch_raw(
    theta_flat: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> jax.Array:
    """Batched metastable Forward solver with packed active-subset rescue.

    Runs Pass 1 across all ``N`` cells, then gathers only unconverged cells
    (typically <0.5%) into static mini-batches for multi-stage rescue.

    Args:
        theta_flat: Non-negative parameter batch, shape ``(N, 10)``.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        Converged forward state batch ``x_star``, shape ``(N, 7)`` ``[1]``.
    """
    x1_all, res1_all = jax.vmap(
        lambda th: _fwd_pass1_single(th, cmaq_iso_compat=cmaq_iso_compat)
    )(theta_flat)
    x_all = _packed_rescue_batch(
        theta_flat,
        x1_all,
        res1_all,
        lambda th, x1, r1: _fwd_rescue_batch(th, x1, r1, cmaq_iso_compat=cmaq_iso_compat),
    )
    return jax.vmap(
        lambda xs, th: _fwd_final_y_sync(xs, th, cmaq_iso_compat=cmaq_iso_compat)
    )(x_all, theta_flat)


def _fwd_ift_jvp_single(
    x_star: jax.Array,
    theta: jax.Array,
    theta_dot: jax.Array,
    *,
    cmaq_iso_compat: bool = False,
) -> jax.Array:
    """Per-cell Forward Implicit Function Theorem JVP ``-(dF/dx)^{-1} (dF/dtheta) theta_dot``.

    Guarding ``(dF/dx)^{-1}`` solely on primal values keeps the tangent map
    strictly linear in ``theta_dot`` so JAX can transpose it for ``jax.grad``
    and differentiate it cleanly for 2nd-order ``jvp(jvp)``, ``jvp(grad)``,
    and ``grad(jvp)``.

    Args:
        x_star: Converged forward state, shape ``(7,)`` ``[1]``.
        theta: Non-negative parameter vector ``(wi[0..7], rh, temp)``, shape ``(10,)``.
        theta_dot: Parameter tangent ``dtheta``, shape ``(10,)``.
        cmaq_iso_compat: If True, match CMAQ v6.0 ``CALCM8`` marine NaNO3/NaCl clamping.

    Returns:
        State tangent ``dx_star``, shape ``(7,)`` ``[1]``.
    """
    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]

    ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl = _fwd_effective_log_k(
        x_star[1], x_star[2:7], rh, temp
    )
    _, df0_dy = _fwd_charge_and_deriv(
        x_star[0],
        wi,
        ln_a1,
        ln_aw,
        ln_anh3,
        ln_ahno3,
        ln_ahcl,
        cmaq_iso_compat=cmaq_iso_compat,
        omega=x_star[1],
    )
    s0 = jax.lax.stop_gradient(jnp.maximum(df0_dy, 1.0e-300))

    jx = jax.jacfwd(
        lambda xx: _fwd_residual(xx, theta, row0_scale=s0, cmaq_iso_compat=cmaq_iso_compat)
    )(x_star)
    eye7 = jnp.eye(7, dtype=jnp.float64)
    inv_jx = jnp.linalg.solve(jx + 1.0e-14 * eye7, eye7)
    inv_jx = jnp.where(jnp.all(jnp.isfinite(inv_jx)), inv_jx, jnp.zeros_like(eye7))

    _, f_th_dot = jax.jvp(
        lambda th: _fwd_residual(x_star, th, row0_scale=s0, cmaq_iso_compat=cmaq_iso_compat),
        (theta,),
        (theta_dot,),
    )
    return -(inv_jx @ f_th_dot)


@jax.custom_jvp
def _solve_forward_eq(theta: jax.Array) -> jax.Array:
    """Implicitly-differentiable 7D metastable Forward equilibrium solver."""
    return _solve_forward_raw(theta)


@_solve_forward_eq.defjvp
def _solve_forward_eq_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Recursive Implicit Function Theorem JVP for single-cell Forward solver."""
    (theta,) = primals
    (theta_dot,) = tangents
    x_star = _solve_forward_eq(theta)
    return x_star, _fwd_ift_jvp_single(x_star, theta, theta_dot)


@jax.custom_jvp
def _solve_forward_batch_eq(theta_flat: jax.Array) -> jax.Array:
    """Implicitly-differentiable batched Forward solver with packed active-subset rescue."""
    return _solve_forward_batch_raw(theta_flat)


@_solve_forward_batch_eq.defjvp
def _solve_forward_batch_eq_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Recursive batched IFT JVP mapped cell-by-cell over converged states."""
    (theta_flat,) = primals
    (theta_dot,) = tangents
    x_star = _solve_forward_batch_eq(theta_flat)
    return x_star, jax.vmap(_fwd_ift_jvp_single)(x_star, theta_flat, theta_dot)


@jax.custom_jvp
def _solve_forward_eq_m8(theta: jax.Array) -> jax.Array:
    """Implicitly-differentiable 7D Forward solver with CMAQ ``CALCM8`` only (``O7`` exact)."""
    return _solve_forward_raw(theta, cmaq_iso_compat=(True, False))


@_solve_forward_eq_m8.defjvp
def _solve_forward_eq_m8_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Recursive IFT JVP for single-cell ``CALCM8``-only Forward solver."""
    (theta,) = primals
    (theta_dot,) = tangents
    x_star = _solve_forward_eq_m8(theta)
    return x_star, _fwd_ift_jvp_single(x_star, theta, theta_dot, cmaq_iso_compat=(True, False))


@jax.custom_jvp
def _solve_forward_batch_eq_m8(theta_flat: jax.Array) -> jax.Array:
    """Implicitly-differentiable batched Forward solver with CMAQ ``CALCM8`` only (``O7`` exact)."""
    return _solve_forward_batch_raw(theta_flat, cmaq_iso_compat=(True, False))


@_solve_forward_batch_eq_m8.defjvp
def _solve_forward_batch_eq_m8_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Recursive batched IFT JVP for ``CALCM8``-only Forward solver."""
    (theta_flat,) = primals
    (theta_dot,) = tangents
    x_star = _solve_forward_batch_eq_m8(theta_flat)
    return x_star, jax.vmap(
        lambda xs, th, td: _fwd_ift_jvp_single(xs, th, td, cmaq_iso_compat=(True, False))
    )(x_star, theta_flat, theta_dot)


@jax.custom_jvp
def _solve_forward_eq_compat(theta: jax.Array) -> jax.Array:
    """Implicitly-differentiable 7D Forward solver with CMAQ ``CALCM8`` and ``CALCO7``."""
    return _solve_forward_raw(theta, cmaq_iso_compat=(True, True))


@_solve_forward_eq_compat.defjvp
def _solve_forward_eq_compat_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Recursive IFT JVP for single-cell CMAQ ``CALCM8`` + ``CALCO7`` Forward solver."""
    (theta,) = primals
    (theta_dot,) = tangents
    x_star = _solve_forward_eq_compat(theta)
    return x_star, _fwd_ift_jvp_single(x_star, theta, theta_dot, cmaq_iso_compat=(True, True))


@jax.custom_jvp
def _solve_forward_batch_eq_compat(theta_flat: jax.Array) -> jax.Array:
    """Implicitly-differentiable batched Forward solver with CMAQ ``CALCM8`` and ``CALCO7``."""
    return _solve_forward_batch_raw(theta_flat, cmaq_iso_compat=(True, True))


@_solve_forward_batch_eq_compat.defjvp
def _solve_forward_batch_eq_compat_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Recursive batched IFT JVP for CMAQ ``CALCM8`` + ``CALCO7`` Forward solver."""
    (theta_flat,) = primals
    (theta_dot,) = tangents
    x_star = _solve_forward_batch_eq_compat(theta_flat)
    return x_star, jax.vmap(
        lambda xs, th, td: _fwd_ift_jvp_single(xs, th, td, cmaq_iso_compat=(True, True))
    )(x_star, theta_flat, theta_dot)


@functools.lru_cache(maxsize=None)
def _p13_forward_eq_solvers(mode: tuple[bool, bool, bool]):
    """Implicitly-differentiable single-cell and batched solvers for a ``P13`` CMAQ mode.

    ``mode = (use_m8, use_o7, True)``. Built once per mode; the exact-``P13`` modes keep
    their dedicated solvers above, so default results are unchanged.
    """

    @jax.custom_jvp
    def _single(theta: jax.Array) -> jax.Array:
        return _solve_forward_raw(theta, cmaq_iso_compat=mode)

    @_single.defjvp
    def _single_jvp(primals, tangents):
        (theta,) = primals
        (theta_dot,) = tangents
        x_star = _single(theta)
        return x_star, _fwd_ift_jvp_single(x_star, theta, theta_dot, cmaq_iso_compat=mode)

    @jax.custom_jvp
    def _batch(theta_flat: jax.Array) -> jax.Array:
        return _solve_forward_batch_raw(theta_flat, cmaq_iso_compat=mode)

    @_batch.defjvp
    def _batch_jvp(primals, tangents):
        (theta_flat,) = primals
        (theta_dot,) = tangents
        x_star = _batch(theta_flat)
        return x_star, jax.vmap(
            lambda xs, th, td: _fwd_ift_jvp_single(xs, th, td, cmaq_iso_compat=mode)
        )(x_star, theta_flat, theta_dot)

    return _single, _batch


def _fwd_postprocess_single(
    x_star: jax.Array,
    theta: jax.Array,
    *,
    cmaq_iso_compat: "bool | tuple[bool, ...]" = False,
) -> IsorropiaResult:
    """Explicit Forward speciation post-processing outside ``custom_vjp``."""
    wi = theta[0:8]
    rh = theta[8]
    temp = theta[9]
    use_m8, use_o7, use_p13 = _unpack_fwd_compat(cmaq_iso_compat)
    fwd_mode = (use_m8, use_o7, True) if use_p13 else (use_m8, use_o7)
    molal, gas, oh, caso4, _, water = _fwd_speciate_from_x(
        x_star, theta, cmaq_iso_compat=fwd_mode
    )
    ln_g_all, ionic = _calc_log_gama_and_ionic_single(molal, water, temp)
    gama = jnp.exp(ln_g_all)
    res_norm = jnp.max(jnp.abs(_fwd_residual(x_star, theta, cmaq_iso_compat=fwd_mode)))

    if use_m8 or use_o7 or use_p13:
        # Match CMAQ v6.0 post-convergence CALCHS4 bisulfate split without re-equilibrating
        # NH3, HNO3, or HCl:
        #   - CALCM8 (isofwd.f:9362-9367)
        #   - CALCO7 (isofwd.f:7391-7396)
        #   - CALCP13 (isofwd.f:11690-11695)
        use_post_hs4 = jnp.asarray(False)
        if use_m8:
            use_post_hs4 = use_post_hs4 | _cmaq_m8_prealloc(wi)[0]
        if use_o7:
            use_post_hs4 = use_post_hs4 | _cmaq_o7_prealloc(wi)[0]
        if use_p13:
            use_post_hs4 = use_post_hs4 | _cmaq_p13_prealloc(wi).is_p13
        ln_a1, _, _, _, _ = _fwd_effective_log_k(x_star[1], x_star[2:7], rh, temp)
        a1 = _safe_exp(ln_a1)
        h_in = molal[0]
        so4_in = molal[4]
        b_hs4 = h_in + so4_in + a1
        # Cancellation-free Citardauq root with strictly positive radicand >= a1^2 > 0
        disc_hs4 = (h_in - so4_in) ** 2 + 2.0 * a1 * (h_in + so4_in) + a1 * a1
        sq_hs4 = jnp.sqrt(jnp.maximum(disc_hs4, 1.0e-300))
        denom_hs4 = b_hs4 + sq_hs4
        active_hs4 = use_post_hs4 & (water > 1.0e-19) & (h_in > 1.0e-20) & (so4_in > 1.0e-20)
        delta_hs4 = jnp.where(
            active_hs4,
            (2.0 * h_in * so4_in) / jnp.where(denom_hs4 > 1.0e-300, denom_hs4, 1.0),
            0.0,
        )
        # Cancellation-free h_post = h_in - delta_hs4 (avoids loss of precision when so4_in >> a1)
        h_ge_so4 = h_in >= so4_in
        h_post_hi = h_in * (h_in - so4_in + a1 + sq_hs4) / jnp.where(denom_hs4 > 1.0e-300, denom_hs4, 1.0)
        denom_lo = sq_hs4 + a1 + so4_in - h_in
        h_post_lo = (2.0 * a1 * h_in) / jnp.where(denom_lo > 1.0e-300, denom_lo, 1.0)
        h_post = jnp.where(active_hs4, jnp.where(h_ge_so4, h_post_hi, h_post_lo), h_in)
        so4_post = _clip_nonneg(so4_in - delta_hs4)
        molal = jnp.where(
            use_post_hs4,
            molal.at[0].set(h_post).at[4].set(so4_post).at[5].set(delta_hs4),
            molal,
        )
        ph = jnp.where(
            use_post_hs4,
            -(_safe_log(h_post, 1.0e-120) - x_star[1]) / LN10,
            -(x_star[0] - x_star[1]) / LN10,
        )
    else:
        ph = -(x_star[0] - x_star[1]) / LN10

    zero = jnp.zeros_like(water)
    h2o_mol = water * (1.0e3 / 18.0)
    aerliq = jnp.stack(
        [
            molal[0],  # 0: H+
            molal[1],  # 1: Na+
            molal[2],  # 2: NH4+
            molal[3],  # 3: Cl-
            molal[4],  # 4: SO4^2-
            molal[5],  # 5: HSO4-
            molal[6],  # 6: NO3-
            h2o_mol,   # 7: H2O [mol m^-3]
            zero,      # 8: NH3(aq)
            zero,      # 9: HCl(aq)
            zero,      # 10: HNO3(aq)
            oh,        # 11: OH-
            molal[7],  # 12: Ca^2+
            molal[8],  # 13: K+
            molal[9],  # 14: Mg^2+
        ]
    )
    aersld = jnp.zeros((N_AERSLD,), dtype=jnp.float64).at[9].set(caso4)

    return IsorropiaResult(
        gas=gas,
        aerliq=aerliq,
        aersld=aersld,
        water=water,
        h_plus=molal[0],
        ph=ph,
        ionic=ionic,
        gama=gama,
        residual_norm=res_norm,
    )


def _isorropia_forward_single(
    wi: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
    *,
    cmaq_iso_compat: bool = True,
    sulfate_poor: str | None = None,
    p13: str | None = None,
) -> IsorropiaResult:
    """Single-cell metastable Forward ISORROPIA II equilibrium."""
    wi_pos = _clip_nonneg(wi)
    theta = jnp.concatenate([wi_pos, jnp.array([rh, temp])])
    fwd_mode = _resolve_fwd_compat(cmaq_iso_compat, sulfate_poor, p13)
    if len(fwd_mode) == 3:
        x_star = _p13_forward_eq_solvers(fwd_mode)[0](theta)
    elif fwd_mode == (True, True):
        x_star = _solve_forward_eq_compat(theta)
    elif fwd_mode == (True, False):
        x_star = _solve_forward_eq_m8(theta)
    else:
        x_star = _solve_forward_eq(theta)
    return _fwd_postprocess_single(x_star, theta, cmaq_iso_compat=fwd_mode)


def isorropia_forward(
    wi: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
    *,
    cmaq_iso_compat: bool = True,
    sulfate_poor: str | None = None,
    p13: str | None = None,
) -> IsorropiaResult:
    """Differentiable metastable Forward ISORROPIA II (``CNTRL = [0, 1]``).

    Equilibrates fine-mode total (gas + aerosol) inorganic precursors into
    equilibrium gas ``(NH3, HNO3, HCl)``, aqueous ions, aerosol liquid water,
    ``H+``, and insoluble ``CaSO4(s)``.

    Supports both a single cell (``wi: (8,)``, scalar ``rh, temp``) and
    arbitrary leading batch/grid dimensions ``(...,)`` (e.g., ``(nz, ny, nx)``)
    via ``jax.vmap`` with packed active-subset rescue for high throughput.

    Args:
        wi: Total (gas + aerosol) component concentrations
            ``(Na, SO4, NH4, NO3, Cl, Ca, K, Mg)``,
            shape ``(..., 8)`` ``[mol m^-3]``.
        rh: Ambient fractional relative humidity in ``(0, 1)``,
            shape ``(...,)`` ``[1]``.
        temp: Ambient temperature, shape ``(...,)`` ``[K]``.
        cmaq_iso_compat: If ``True`` (default), reproduces EPA CMAQ v6.0
            ISORROPIA II forward sulfate-poor behavior (``CALCM8`` sequential
            ``NaNO3``/``NaCl`` allocation, plus ``CALCO7`` unless
            ``sulfate_poor='exact'``). If ``False``, solves exact simultaneous
            gas-aerosol equilibrium in all regimes.
        sulfate_poor: Optional override for sulfate-poor subcase ``O7``
            (``'cmaq'`` or ``'exact'``; ``None`` follows ``cmaq_iso_compat``).
            - ``'cmaq'``: CMAQ v6.0 ``CALCO7`` (``isofwd.f:7285-7520``:
              ``PSI4 = max(min(PSI4, CHI4), 0)`` at line 7459, ``HSO4- = 0``
              during iteration at line 7470, single post-convergence ``CALCHS4``
              at lines 7391-7396).
            - ``'exact'``: exact simultaneous equilibrium in ``O7``
              (keeping ``CALCM8`` active when ``cmaq_iso_compat=True``).
        p13: Optional crustal-rich subcase ``P13`` mode (``'cmaq'`` or ``'exact'``;
            ``None`` follows ``cmaq_iso_compat``, defaulting to ``'cmaq'``).
            - ``'cmaq'``: CMAQ v6.0 ``CALCP13`` (``isofwd.f:11572-11862``), which
              holds the chloride and nitrate of its pre-allocated Na, Ca, K and
              Mg salts as non-volatile.
            - ``'exact'``: exact simultaneous gas-aerosol equilibrium.

    Returns:
        ``IsorropiaResult`` with matching leading batch shape ``(...,)``.
    """
    wi = jnp.asarray(wi, dtype=jnp.float64)
    rh = jnp.asarray(rh, dtype=jnp.float64)
    temp = jnp.asarray(temp, dtype=jnp.float64)
    fwd_mode = _resolve_fwd_compat(cmaq_iso_compat, sulfate_poor, p13)

    if wi.ndim == 1 and rh.ndim == 0 and temp.ndim == 0:
        return _isorropia_forward_single(
            wi, rh, temp, cmaq_iso_compat=cmaq_iso_compat, sulfate_poor=sulfate_poor, p13=p13
        )

    batch_shape = jnp.broadcast_shapes(wi.shape[:-1], rh.shape, temp.shape)
    wi_b = jnp.broadcast_to(wi, batch_shape + (N_COMP,)).reshape(-1, N_COMP)
    rh_b = jnp.broadcast_to(rh, batch_shape).reshape(-1)
    t_b = jnp.broadcast_to(temp, batch_shape).reshape(-1)
    wi_pos = _clip_nonneg(wi_b)
    theta_flat = jnp.concatenate([wi_pos, rh_b[:, None], t_b[:, None]], axis=-1)
    if len(fwd_mode) == 3:
        x_star_flat = _p13_forward_eq_solvers(fwd_mode)[1](theta_flat)
    elif fwd_mode == (True, True):
        x_star_flat = _solve_forward_batch_eq_compat(theta_flat)
    elif fwd_mode == (True, False):
        x_star_flat = _solve_forward_batch_eq_m8(theta_flat)
    else:
        x_star_flat = _solve_forward_batch_eq(theta_flat)
    out_flat = jax.vmap(
        lambda xs, th: _fwd_postprocess_single(xs, th, cmaq_iso_compat=fwd_mode)
    )(x_star_flat, theta_flat)
    return jax.tree_util.tree_map(
        lambda leaf: leaf.reshape(batch_shape + leaf.shape[1:]), out_flat
    )


# ---------------------------------------------------------------------------
# Unified Reverse-mode equilibrium physics & residual F_rev(x, theta_tilde) = 0
# ---------------------------------------------------------------------------
def _rev_effective_log_k(
    omega: jax.Array,
    ln_g_act: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]:
    """Compute effective log equilibrium constants for Reverse mode.

    Args:
        omega: Natural log of aerosol liquid water ``ln(W)``, shape ``()`` ``[1]``
            where ``W`` is in ``[kg H2O m^-3]``.
        ln_g_act: Natural logs of active activity coefficients
            ``(ln g5, ln g7, ln g8, ln g10, ln g11)``, shape ``(5,)`` ``[1]``.
        rh: Ambient fractional relative humidity, shape ``()`` ``[1]``.
        temp: Ambient temperature, shape ``()`` ``[K]``.

    Returns:
        Tuple ``(ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl, ln_ka_nh4, ln_a42, ln_a32)``,
        each shape ``()`` ``[1]`` (natural-log concentration units consistent with
        ``[mol m^-3]``), including undissociated aqueous acid-base constants.
    """
    ln_k1, ln_k21, ln_k22, ln_k3, ln_k32, ln_k4, ln_k42, ln_kw = calc_equilibrium_log_constants(
        temp
    )
    t_safe = _safe_clip(temp, 150.0, 400.0)
    ln_rt = jnp.log(R_GAS_ISO * t_safe)
    rh_eff = _safe_clip(rh, RH_EFF_MIN, 1.0)
    ln_rh = jnp.log(rh_eff)

    lg5, lg7, lg8, lg10, lg11 = ln_g_act[0], ln_g_act[1], ln_g_act[2], ln_g_act[3], ln_g_act[4]

    ln_a1 = ln_k1 + omega + 2.0 * lg8 - 3.0 * lg7
    ln_aw = ln_kw + ln_rh + 2.0 * omega
    ln_anh3 = (ln_k21 + ln_k22 - ln_kw) + ln_rt + 2.0 * (lg10 - lg5)
    ln_ahno3 = ln_k4 + ln_rt + 2.0 * (omega - lg10)
    ln_ahcl = ln_k3 + ln_rt + 2.0 * (omega - lg11)

    # Undissociated aqueous acid-base constants:
    # NH4+ <-> NH3(aq) + H+: Ka_nh4 = (Kw * W / K22) * (g5 / g10)^2.
    # Note: the Bromley identity g9/g8 == g5/g10 holds when log10(gama) is unclamped
    # (deviating if g8 hits the +/-5 clamp at extreme I); using (g5 / g10)^2 directly
    # keeps the NH3(g) <-> NH3(aq) <-> NH4+ Henry's Law cycle thermodynamically closed.
    ln_ka_nh4 = (ln_kw - ln_k22) + omega + 2.0 * (lg5 - lg10)
    ln_a42 = ln_k42 + omega - 2.0 * lg10  # HNO3(aq) <-> H+ + NO3-
    ln_a32 = ln_k32 + omega - 2.0 * lg11  # HCl(aq)  <-> H+ + Cl-
    return ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl, ln_ka_nh4, ln_a42, ln_a32


def _rev_charge_and_deriv(
    y: jax.Array,
    waer: jax.Array,
    ln_a1: jax.Array,
    ln_aw: jax.Array,
    ln_ka_nh4: jax.Array,
    ln_a42: jax.Array,
    ln_a32: jax.Array,
    include_undissociated_aq: bool,
) -> tuple[jax.Array, jax.Array]:
    """Cancellation-free reverse-mode electroneutrality ``(f_rev(y), df_rev/dy)``.

    Strictly increasing in ``y = ln([H+])`` across the electroneutrality cliff
    ``Delta Q = 0``. Uses per-species major/minor splitting across ``s_i = 0.5``
    so undissociated dry acids/bases (``HNO3(aq)``, ``HCl(aq)``, ``NH3(aq)``)
    and neutral salts never suffer catastrophic cancellation.

    Args:
        y: ``ln([H+])`` with ``[H+]`` in ``[mol m^-3]``, shape ``()`` ``[1]``.
        waer: Non-negative aerosol component concentrations ``(Na, SO4, NH4, NO3,
            Cl, Ca, K, Mg)``, shape ``(8,)`` ``[mol m^-3]``.
        ln_a1: Effective log bisulfate constant, shape ``()`` ``[1]``.
        ln_aw: Effective log water autoprotolysis constant, shape ``()`` ``[1]``.
        ln_ka_nh4: Effective log ``NH4+ <-> NH3(aq) + H+`` constant, shape ``()`` ``[1]``.
        ln_a42: Effective log ``HNO3(aq) <-> H+ + NO3-`` constant, shape ``()`` ``[1]``.
        ln_a32: Effective log ``HCl(aq) <-> H+ + Cl-`` constant, shape ``()`` ``[1]``.
        include_undissociated_aq: Whether aqueous undissociated species are active.

    Returns:
        Tuple ``(f_val, df_dy)``, each shape ``()`` ``[mol m^-3]``.
    """
    w_na, w_so4, w_nh4, w_no3, w_cl, w_ca, w_k, w_mg = (
        waer[0], waer[1], waer[2], waer[3], waer[4], waer[5], waer[6], waer[7]
    )
    caso4 = _safe_min_nonneg(w_ca, w_so4)
    s_tot = w_so4 - caso4
    ca_aq = w_ca - caso4
    q_nv = w_na + w_k + 2.0 * w_mg + 2.0 * ca_aq

    h = _safe_exp(y)
    oh = _safe_exp(ln_aw - y)
    s_hso4, s_so4, ds_hso4 = _sigmoid_and_deriv(y - ln_a1)

    base_so4 = jnp.where(s_so4 > 0.5, -2.0 * s_tot, -s_tot)
    minor_so4 = jnp.where(s_so4 > 0.5, s_tot * s_hso4, -s_tot * s_so4)

    if include_undissociated_aq:
        s_nh3aq, s_nh4_ion, ds_nh3aq = _sigmoid_and_deriv(ln_ka_nh4 - y)
        s_hno3aq, s_no3_ion, ds_hno3aq = _sigmoid_and_deriv(y - ln_a42)
        s_hclaq, s_cl_ion, ds_hclaq = _sigmoid_and_deriv(y - ln_a32)

        base_nh4 = jnp.where(s_nh4_ion > 0.5, w_nh4, 0.0)
        minor_nh4 = jnp.where(s_nh4_ion > 0.5, -w_nh4 * s_nh3aq, w_nh4 * s_nh4_ion)

        base_no3 = jnp.where(s_no3_ion > 0.5, -w_no3, 0.0)
        minor_no3 = jnp.where(s_no3_ion > 0.5, w_no3 * s_hno3aq, -w_no3 * s_no3_ion)

        base_cl = jnp.where(s_cl_ion > 0.5, -w_cl, 0.0)
        minor_cl = jnp.where(s_cl_ion > 0.5, w_cl * s_hclaq, -w_cl * s_cl_ion)

        q_base = q_nv + base_nh4 + base_so4 + base_no3 + base_cl
        f_val = q_base + h - oh + minor_nh4 + minor_so4 + minor_no3 + minor_cl
        df_dy = (
            h + oh + s_tot * ds_hso4
            + w_nh4 * ds_nh3aq + w_no3 * ds_hno3aq + w_cl * ds_hclaq
        )
    else:
        q_base = q_nv + w_nh4 + base_so4 - w_no3 - w_cl
        f_val = q_base + h - oh + minor_so4
        df_dy = h + oh + s_tot * ds_hso4

    return f_val, df_dy


def _rev_y_bracket(
    waer: jax.Array,
    ln_aw: jax.Array,
    include_undissociated_aq: bool,
) -> tuple[jax.Array, jax.Array]:
    """Guaranteed analytic bracket ``[y_lo, y_hi]`` for reverse-mode ``f_rev(y) = 0``."""
    w_na, w_so4, w_nh4, w_no3, w_cl, w_ca, w_k, w_mg = (
        waer[0], waer[1], waer[2], waer[3], waer[4], waer[5], waer[6], waer[7]
    )
    caso4 = _safe_min_nonneg(w_ca, w_so4)
    s_tot = w_so4 - caso4
    ca_aq = w_ca - caso4

    delta_q = (2.0 * s_tot + w_no3 + w_cl) - (
        w_na + w_nh4 + w_k + 2.0 * w_mg + 2.0 * ca_aq
    )
    q_hi = jnp.maximum(delta_q, 0.0) + (w_nh4 if include_undissociated_aq else 0.0)
    q_lo = jnp.maximum(-delta_q, 0.0) + s_tot + (
        (w_no3 + w_cl) if include_undissociated_aq else 0.0
    )

    sqrt_aw = _safe_exp(0.5 * ln_aw)
    h_hi = jnp.maximum(q_hi + jnp.hypot(q_hi, 2.0 * sqrt_aw), 2.0 * sqrt_aw) * 2.0
    oh_lo = jnp.maximum(q_lo + jnp.hypot(q_lo, 2.0 * sqrt_aw), 2.0 * sqrt_aw) * 2.0

    y_hi = _safe_clip(_safe_log(h_hi, 1.0e-120) + 1.5, -200.0, 50.0)
    y_lo = _safe_clip(ln_aw - _safe_log(oh_lo, 1.0e-120) - 1.5, -250.0, 40.0)
    y_lo = jnp.minimum(y_lo, y_hi - 2.0)
    return y_lo, y_hi


def _rev_speciate_from_x(
    x: jax.Array,
    theta_tilde: jax.Array,
    include_undissociated_aq: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unpack reverse state ``x = (y, ln_g5, ln_g7, ln_g8, ln_g10, ln_g11)``.

    ``theta_tilde = (waer[0..7], rh, temp, water)`` of shape ``(11,)``.
    Returns ``(molal, gas, gasaq, oh, caso4)``.
    """
    y = x[0]
    ln_g_act = x[1:6]

    waer = theta_tilde[0:8]
    rh = theta_tilde[8]
    temp = theta_tilde[9]
    water = jnp.where(theta_tilde[10] > W_MIN, theta_tilde[10], W_MIN)
    omega = _safe_log(water, W_MIN)

    ln_a1, ln_aw, ln_anh3, ln_ahno3, ln_ahcl, ln_ka_nh4, ln_a42, ln_a32 = (
        _rev_effective_log_k(omega, ln_g_act, rh, temp)
    )

    w_na, w_so4, w_nh4, w_no3, w_cl, w_ca, w_k, w_mg = (
        waer[0], waer[1], waer[2], waer[3], waer[4], waer[5], waer[6], waer[7]
    )
    caso4 = _safe_min_nonneg(w_ca, w_so4)
    s_tot = w_so4 - caso4
    ca_aq = w_ca - caso4

    h = _safe_exp(y)
    oh = _safe_exp(ln_aw - y)
    s_hso4, s_so4, _ = _sigmoid_and_deriv(y - ln_a1)
    so4_m = s_tot * s_so4
    hso4_m = s_tot * s_hso4

    if include_undissociated_aq:
        s_nh3aq, s_nh4_ion, _ = _sigmoid_and_deriv(ln_ka_nh4 - y)
        s_hno3aq, s_no3_ion, _ = _sigmoid_and_deriv(y - ln_a42)
        s_hclaq, s_cl_ion, _ = _sigmoid_and_deriv(y - ln_a32)
        nh4_m = w_nh4 * s_nh4_ion
        no3_m = w_no3 * s_no3_ion
        cl_m = w_cl * s_cl_ion
        nh3_aq = w_nh4 * s_nh3aq
        hcl_aq = w_cl * s_hclaq
        hno3_aq = w_no3 * s_hno3aq
    else:
        nh4_m = w_nh4
        no3_m = w_no3
        cl_m = w_cl
        zero = jnp.zeros_like(water)
        nh3_aq, hcl_aq, hno3_aq = zero, zero, zero

    # Equilibrium vapor pressures [mol m^-3] with overflow-safe exponent clamp
    g_nh3 = nh4_m * _safe_exp(-y - ln_anh3, lo=-300.0, hi=200.0)
    g_hno3 = no3_m * _safe_exp(y - ln_ahno3, lo=-300.0, hi=200.0)
    g_hcl = cl_m * _safe_exp(y - ln_ahcl, lo=-300.0, hi=200.0)

    molal = jnp.stack([h, w_na, nh4_m, cl_m, so4_m, hso4_m, no3_m, ca_aq, w_k, w_mg])
    gas = jnp.stack([g_nh3, g_hno3, g_hcl])
    gasaq = jnp.stack([nh3_aq, hcl_aq, hno3_aq])
    return molal, gas, gasaq, oh, caso4


def _rev_residual(
    x: jax.Array,
    theta_tilde: jax.Array,
    include_undissociated_aq: bool,
    row0_scale: jax.Array | None = None,
    cmaq_iso_compat: bool = True,
) -> jax.Array:
    """6D coupled metastable Reverse residual ``F_rev(x, theta_tilde) = 0``.

    State ``x = (y, ln_g5, ln_g7, ln_g8, ln_g10, ln_g11)`` (shape ``(6,)``):
    - ``F[0]``: Row-equilibrated charge balance ``f_rev(y) / s_0``
    - ``F[1:6]``: Log-activity fixed-point ``ln_g_act - ln_g_km(m(x), W, T)``
    """
    y = x[0]
    ln_g_act = x[1:6]
    waer = theta_tilde[0:8]
    rh = theta_tilde[8]
    temp = theta_tilde[9]
    water = jnp.where(theta_tilde[10] > W_MIN, theta_tilde[10], W_MIN)
    omega = _safe_log(water, W_MIN)

    ln_a1, ln_aw, _, _, _, ln_ka_nh4, ln_a42, ln_a32 = _rev_effective_log_k(
        omega, ln_g_act, rh, temp
    )
    f0, df0_dy = _rev_charge_and_deriv(
        y, waer, ln_a1, ln_aw, ln_ka_nh4, ln_a42, ln_a32, include_undissociated_aq
    )
    if row0_scale is None:
        s0 = jax.lax.stop_gradient(jnp.maximum(df0_dy, 1.0e-300))
    else:
        s0 = row0_scale

    molal, _, _, _, _ = _rev_speciate_from_x(x, theta_tilde, include_undissociated_aq)
    ln_g_all, _ = _rev_log_gama_and_ionic_single(molal, waer, water, temp, cmaq_iso_compat)
    ln_g_km = ln_g_all[_ACT_GAMA_IDX]

    return jnp.concatenate([jnp.array([f0 / s0]), ln_g_act - ln_g_km])


@partial(jax.jit, static_argnums=(3, 4))
def _rev_solve_inner_y(
    ln_g_act: jax.Array,
    theta_tilde: jax.Array,
    y_init: jax.Array,
    include_undissociated_aq: bool,
    n_inner: int = 32,
) -> jax.Array:
    """Solve inner 1D reverse electroneutrality ``f_rev(y) = 0`` for fixed ``ln_g_act``."""
    waer = theta_tilde[0:8]
    rh = theta_tilde[8]
    temp = theta_tilde[9]
    water = jnp.where(theta_tilde[10] > W_MIN, theta_tilde[10], W_MIN)
    omega = _safe_log(water, W_MIN)

    ln_a1, ln_aw, _, _, _, ln_ka_nh4, ln_a42, ln_a32 = _rev_effective_log_k(
        omega, ln_g_act, rh, temp
    )
    y_lo, y_hi = _rev_y_bracket(waer, ln_aw, include_undissociated_aq)
    return _solve_1d_y_bracketed(
        lambda y: _rev_charge_and_deriv(
            y, waer, ln_a1, ln_aw, ln_ka_nh4, ln_a42, ln_a32, include_undissociated_aq
        ),
        y_lo,
        y_hi,
        y_init,
        n_iter=n_inner,
    )


@partial(jax.jit, static_argnums=(3, 4, 5))
def _eval_rev_G(
    z: jax.Array,
    y_hint: jax.Array,
    theta_tilde: jax.Array,
    include_undissociated_aq: bool,
    n_inner: int = 24,
    cmaq_iso_compat: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate Reverse fixed-point map ``G_rev(z) = ln gamma_KM`` on ``f0(y*, z) = 0``.

    Args:
        z: Reduced state ``ln_g_act = (ln_g5, ln_g7, ln_g8, ln_g10, ln_g11)``, shape ``(5,)`` ``[1]``.
        y_hint: Initial guess for ``y = ln[H+]``, shape ``()`` ``[1]``.
        theta_tilde: Augmented reverse parameter vector ``(waer[0..7], rh, temp, water)``, shape ``(11,)``.
        include_undissociated_aq: Whether undissociated aqueous gases are modeled.
        n_inner: Inner 1D safeguarded Newton-bisection iterations.
        cmaq_iso_compat: If True, match CMAQ v6.0 sulfate-poor ``CALCACT1`` activity dispatch.

    Returns:
        Tuple ``(y_star, g_z)`` with ``y_star`` shape ``()`` ``[1]`` and ``g_z`` shape ``(5,)`` ``[1]``.
    """
    waer = theta_tilde[0:8]
    temp = theta_tilde[9]
    water = jnp.where(theta_tilde[10] > W_MIN, theta_tilde[10], W_MIN)

    y_star = _rev_solve_inner_y(
        z, theta_tilde, y_hint, include_undissociated_aq, n_inner=n_inner
    )
    x = jnp.concatenate([jnp.array([y_star]), z])
    molal, _, _, _, _ = _rev_speciate_from_x(x, theta_tilde, include_undissociated_aq)
    ln_g_all, _ = _rev_log_gama_and_ionic_single(molal, waer, water, temp, cmaq_iso_compat)
    return y_star, ln_g_all[_ACT_GAMA_IDX]


@partial(jax.jit, static_argnums=(4, 5))
def _rev_schur_lm_stage(
    z0: jax.Array,
    y0: jax.Array,
    theta_tilde: jax.Array,
    n_iter: jax.Array,
    include_undissociated_aq: bool,
    cmaq_iso_compat: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single compiled Schur-LM stage for Reverse mode (shared across all passes).

    Args:
        z0: Initial reduced state ``ln_g[0..4]``, shape ``(5,)`` ``[1]``.
        y0: Initial ``y = ln[H+]``, shape ``()`` ``[1]``.
        theta_tilde: Augmented reverse parameters ``(waer[0..7], rh, temp, water)``, shape ``(11,)``.
        n_iter: Number of Schur-LM iterations, scalar int32.
        include_undissociated_aq: Static flag for undissociated aqueous gases.
        cmaq_iso_compat: Static flag for CMAQ v6.0 ISORROPIA compatibility.

    Returns:
        Tuple ``(z_star, y_star, res_inf)`` with shapes ``(5,)``, ``()``, ``()``.
    """
    g_lo = LOG10_GAMA_MIN * LN10
    g_hi = LOG10_GAMA_MAX * LN10
    z_lo = jnp.full((N_ACT_GAMA,), g_lo, dtype=jnp.float64)
    z_hi = jnp.full((N_ACT_GAMA,), g_hi, dtype=jnp.float64)
    res_fn = lambda xx: _rev_residual(
        xx, theta_tilde, include_undissociated_aq, cmaq_iso_compat=cmaq_iso_compat
    )
    eval_G = lambda zz, yh: _eval_rev_G(
        zz, yh, theta_tilde, include_undissociated_aq, n_inner=24, cmaq_iso_compat=cmaq_iso_compat
    )
    return _schur_lm_loop(z0, y0, res_fn, eval_G, z_lo, z_hi, n_iter=n_iter)


def _rev_final_y_sync(
    x_star: jax.Array,
    theta_tilde: jax.Array,
    include_undissociated_aq: bool,
) -> jax.Array:
    """Conditional final 1D charge-balance sync for Reverse state ``x_star``.

    Args:
        x_star: Converged reverse state ``(y, ln_g[0..4])``, shape ``(6,)`` ``[1]``.
        theta_tilde: Augmented reverse parameters ``(waer[0..7], rh, temp, water)``, shape ``(11,)``.
        include_undissociated_aq: Whether undissociated aqueous gases are modeled.

    Returns:
        Synchronized reverse state ``x_star``, shape ``(6,)`` ``[1]``.
    """
    waer = theta_tilde[0:8]
    rh = theta_tilde[8]
    temp = theta_tilde[9]
    water = jnp.where(theta_tilde[10] > W_MIN, theta_tilde[10], W_MIN)
    omega = _safe_log(water, W_MIN)
    ln_a1, ln_aw, _, _, _, ln_ka_nh4, ln_a42, ln_a32 = _rev_effective_log_k(
        omega, x_star[1:6], rh, temp
    )
    f0, df0_dy = _rev_charge_and_deriv(
        x_star[0], waer, ln_a1, ln_aw, ln_ka_nh4, ln_a42, ln_a32, include_undissociated_aq
    )
    need_sync = jnp.abs(f0) > 1.0e-13 * jnp.maximum(df0_dy, 1.0e-300)
    y_synced = jax.lax.cond(
        need_sync,
        lambda _: _rev_solve_inner_y(
            x_star[1:6], theta_tilde, x_star[0], include_undissociated_aq, n_inner=32
        ),
        lambda _: x_star[0],
        None,
    )
    return x_star.at[0].set(y_synced)


def _rev_pass1_single(
    theta_tilde: jax.Array,
    include_undissociated_aq: bool,
    x_hint: jax.Array | None = None,
    cmaq_iso_compat: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Fast Pass-1 Reverse solver (cold: 3 Picard + 7 damped Newton; warm: 3 damped Newton).

    Args:
        theta_tilde: Augmented reverse parameters ``(waer[0..7], rh, temp, water)``, shape ``(11,)``.
        include_undissociated_aq: Whether undissociated aqueous gases are modeled.
        x_hint: Optional warm-start state ``(y_hint, ln_g_hint[0..4])``, shape ``(6,)`` ``[1]``.
            When provided, skips cold ``y0`` and Picard warm-start and runs 3 fast Schur-Newton
            iterations before ``_packed_rescue_batch``.
        cmaq_iso_compat: Whether to match CMAQ v6.0 sulfate-poor ``CALCACT1`` activity dispatch.

    Returns:
        Tuple ``(x1, res1)`` where ``x1`` has shape ``(6,)`` ``[1]`` and ``res1``
        is the reduced residual infinity norm, shape ``()`` ``[1]``.
    """
    rh = theta_tilde[8]
    temp = theta_tilde[9]
    water = jnp.where(theta_tilde[10] > W_MIN, theta_tilde[10], W_MIN)
    omega = _safe_log(water, W_MIN)

    g_lo = LOG10_GAMA_MIN * LN10
    g_hi = LOG10_GAMA_MAX * LN10
    z_lo = jnp.full((N_ACT_GAMA,), g_lo, dtype=jnp.float64)
    z_hi = jnp.full((N_ACT_GAMA,), g_hi, dtype=jnp.float64)
    res_fn = lambda xx: _rev_residual(
        xx, theta_tilde, include_undissociated_aq, cmaq_iso_compat=cmaq_iso_compat
    )
    if x_hint is None:
        eval_G = lambda zz, yh: _eval_rev_G(
            zz, yh, theta_tilde, include_undissociated_aq, n_inner=14, cmaq_iso_compat=cmaq_iso_compat
        )
        z0 = jnp.zeros((N_ACT_GAMA,), dtype=jnp.float64)
        _, ln_aw0, _, _, _, _, _, _ = _rev_effective_log_k(omega, z0, rh, temp)
        y0 = _rev_solve_inner_y(
            z0, theta_tilde, 0.5 * ln_aw0, include_undissociated_aq, n_inner=24
        )
        z_w1, y_w1 = _picard_warmstart(z0, y0, eval_G, z_lo, z_hi, n_iter=3, alpha=0.75)
        z1, y1, res1 = _schur_newton_fast_loop(z_w1, y_w1, res_fn, eval_G, z_lo, z_hi, n_iter=7)
    else:
        eval_G = lambda zz, yh: _eval_rev_G(
            zz, yh, theta_tilde, include_undissociated_aq, n_inner=12, cmaq_iso_compat=cmaq_iso_compat
        )
        xh = jax.lax.stop_gradient(jnp.asarray(x_hint, dtype=jnp.float64))
        z0 = _safe_clip(jnp.where(jnp.isfinite(xh[1:6]), xh[1:6], 0.0), z_lo, z_hi)
        y0 = _safe_clip(jnp.where(jnp.isfinite(xh[0]), xh[0], -10.0), -80.0, 40.0)
        z1, y1, res1 = _schur_newton_fast_loop(z0, y0, res_fn, eval_G, z_lo, z_hi, n_iter=3)
    return jnp.concatenate([jnp.array([y1]), z1]), res1


def _rev_rescue_single(
    theta_tilde: jax.Array,
    x1: jax.Array,
    res1: jax.Array,
    include_undissociated_aq: bool,
    cmaq_iso_compat: bool = True,
) -> jax.Array:
    """Multi-stage Reverse rescue solver for the <0.5% of cells that miss Pass 1.

    Args:
        theta_tilde: Augmented reverse parameters ``(waer[0..7], rh, temp, water)``, shape ``(11,)``.
        x1: Pass-1 state ``(y1, z1)``, shape ``(6,)`` ``[1]``.
        res1: Pass-1 reduced residual infinity norm, shape ``()`` ``[1]``.
        include_undissociated_aq: Whether undissociated aqueous gases are modeled.
        cmaq_iso_compat: Whether to match CMAQ v6.0 sulfate-poor ``CALCACT1`` activity dispatch.

    Returns:
        Converged reverse state ``x_star``, shape ``(6,)`` ``[1]``.
    """
    waer = theta_tilde[0:8]
    rh = theta_tilde[8]
    temp = theta_tilde[9]
    water = jnp.where(theta_tilde[10] > W_MIN, theta_tilde[10], W_MIN)
    omega = _safe_log(water, W_MIN)

    g_lo = LOG10_GAMA_MIN * LN10
    g_hi = LOG10_GAMA_MAX * LN10
    z_lo = jnp.full((N_ACT_GAMA,), g_lo, dtype=jnp.float64)
    z_hi = jnp.full((N_ACT_GAMA,), g_hi, dtype=jnp.float64)
    eval_G = lambda zz, yh: _eval_rev_G(
        zz, yh, theta_tilde, include_undissociated_aq, n_inner=24, cmaq_iso_compat=cmaq_iso_compat
    )

    z0 = jnp.zeros((N_ACT_GAMA,), dtype=jnp.float64)
    _, ln_aw0, _, _, _, _, _, _ = _rev_effective_log_k(omega, z0, rh, temp)
    y0 = _rev_solve_inner_y(
        z0, theta_tilde, 0.5 * ln_aw0, include_undissociated_aq, n_inner=32
    )
    p1_y = x1[0]
    p1_z = x1[1:6]

    n_stages = 2 if include_undissociated_aq else 1
    n_iters = (
        jnp.array([18, 16], dtype=jnp.int32)
        if include_undissociated_aq
        else jnp.array([16], dtype=jnp.int32)
    )

    def _prep_pass2(_):
        z_sad = jnp.array([0.0, -3.0, 2.0, 0.0, 0.0], dtype=jnp.float64)
        if not include_undissociated_aq:
            z_p2 = z_sad
        else:
            caso4 = _safe_min_nonneg(waer[IDX_CA], waer[IDX_SO4])
            s_tot = waer[IDX_SO4] - caso4
            is_alk_cliff = (p1_z[2] > 5.0) & (p1_y < -40.0)
            is_so4_rich = (~is_alk_cliff) & (
                s_tot > 0.1 * (s_tot + waer[IDX_NO3] + waer[IDX_CL])
            )
            z_alk = jnp.array([-11.0, 11.0, 11.0, 0.0, 11.0], dtype=jnp.float64)
            z_hi_seed = jnp.array([0.0, 0.0, 8.0, 3.0, 6.0], dtype=jnp.float64)
            z_p2 = jnp.where(is_alk_cliff, z_alk, jnp.where(is_so4_rich, z_sad, z_hi_seed))
        _, ln_aw_p2, _, _, _, _, _, _ = _rev_effective_log_k(omega, z_p2, rh, temp)
        y_p2 = _rev_solve_inner_y(
            z_p2, theta_tilde, 0.5 * ln_aw_p2, include_undissociated_aq, n_inner=32
        )
        return z_p2, y_p2

    def _prep_pass3(_):
        return _adaptive_picard_loop(
            z0, y0, eval_G, z_lo, z_hi, n_iter=200, alpha_init=0.20, alpha_min=0.005, alpha_max=0.35
        )

    def _run_stage(k, carry):
        best_z, best_y, best_res, _ = carry
        z_p2, y_p2 = jax.lax.cond(k == 0, _prep_pass2, lambda _: (z0, y0), None)
        if include_undissociated_aq:
            z_pol3, y_pol3, z_ap3, y_ap3, r_ap3 = jax.lax.cond(
                k == 1,
                _prep_pass3,
                lambda _: (z0, y0, z0, y0, jnp.asarray(1.0e300, dtype=jnp.float64)),
                None,
            )
            z_seed = jnp.where(k == 0, z_p2, z_pol3)
            y_seed = jnp.where(k == 0, y_p2, y_pol3)
        else:
            z_ap3, y_ap3, r_ap3 = z0, y0, jnp.asarray(1.0e300, dtype=jnp.float64)
            z_seed = z_p2
            y_seed = y_p2

        z_out, y_out, r_out = _rev_schur_lm_stage(
            z_seed, y_seed, theta_tilde, n_iters[k], include_undissociated_aq, cmaq_iso_compat
        )
        pre_better = (k == 1) & (r_ap3 < r_out)
        z_cand = jnp.where(pre_better, z_ap3, z_out)
        y_cand = jnp.where(pre_better, y_ap3, y_out)
        r_cand = jnp.where(pre_better, r_ap3, r_out)

        use_cand = r_cand < best_res
        best_z_n = jnp.where(use_cand, z_cand, best_z)
        best_y_n = jnp.where(use_cand, y_cand, best_y)
        best_res_n = jnp.where(use_cand, r_cand, best_res)
        return (best_z_n, best_y_n, best_res_n, best_res_n < 1.0e-10)

    def _stage_body(k, carry):
        # jnp.where, not lax.cond(done, ...): see _fwd_rescue_loop.
        # An outer cond would batch `k` under vmap and turn the inner conds into selects.
        done = carry[3]
        out = _run_stage(k, carry)
        return jax.tree_util.tree_map(lambda old, new: jnp.where(done, old, new), carry, out)

    init_carry = (p1_z, p1_y, res1, res1 < 1.0e-10)
    z_star, y_star, _, _ = jax.lax.fori_loop(0, n_stages, _stage_body, init_carry)
    return jnp.concatenate([jnp.array([y_star]), z_star])


def _solve_reverse_raw(
    theta_tilde: jax.Array,
    include_undissociated_aq: bool,
    x_hint: jax.Array | None = None,
    cmaq_iso_compat: bool = True,
) -> jax.Array:
    """Single-cell metastable Reverse equilibrium solver (Pass 1 + conditional rescue).

    Args:
        theta_tilde: Augmented reverse parameters ``(waer[0..7], rh, temp, water)``, shape ``(11,)``.
        include_undissociated_aq: Whether undissociated aqueous gases are modeled.
        x_hint: Optional warm-start state ``(y, ln_g[0..4])``, shape ``(6,)`` ``[1]``.
        cmaq_iso_compat: Whether to match CMAQ v6.0 sulfate-poor ``CALCACT1`` activity dispatch.

    Returns:
        Converged reverse state ``x_star = (y, ln_g[0..4])``, shape ``(6,)`` ``[1]``.
    """
    x1, res1 = _rev_pass1_single(
        theta_tilde, include_undissociated_aq, x_hint=x_hint, cmaq_iso_compat=cmaq_iso_compat
    )
    x_star = jax.lax.cond(
        res1 < 1.0e-10,
        lambda _: x1,
        lambda _: _rev_rescue_single(
            theta_tilde, x1, res1, include_undissociated_aq, cmaq_iso_compat=cmaq_iso_compat
        ),
        None,
    )
    return _rev_final_y_sync(x_star, theta_tilde, include_undissociated_aq)


def _solve_reverse_batch_raw(
    theta_tilde_flat: jax.Array,
    include_undissociated_aq: bool,
    x_hint_flat: jax.Array | None = None,
    cmaq_iso_compat: bool = True,
) -> jax.Array:
    """Batched metastable Reverse solver with packed active-subset rescue.

    Args:
        theta_tilde_flat: Augmented reverse parameter batch, shape ``(N, 11)``.
        include_undissociated_aq: Whether undissociated aqueous gases are modeled.
        x_hint_flat: Optional warm-start state batch ``(N, 6)`` ``[1]``.
        cmaq_iso_compat: Whether to match CMAQ v6.0 sulfate-poor ``CALCACT1`` activity dispatch.

    Returns:
        Converged reverse state batch ``x_star``, shape ``(N, 6)`` ``[1]``.
    """
    rescue_fn = partial(
        _rev_rescue_single,
        include_undissociated_aq=include_undissociated_aq,
        cmaq_iso_compat=cmaq_iso_compat,
    )
    sync_fn = partial(_rev_final_y_sync, include_undissociated_aq=include_undissociated_aq)

    if x_hint_flat is None:
        pass1_fn = partial(
            _rev_pass1_single,
            include_undissociated_aq=include_undissociated_aq,
            cmaq_iso_compat=cmaq_iso_compat,
        )
        x1_all, res1_all = jax.vmap(pass1_fn)(theta_tilde_flat)
    else:
        x1_all, res1_all = jax.vmap(
            lambda th, xh: _rev_pass1_single(
                th, include_undissociated_aq, x_hint=xh, cmaq_iso_compat=cmaq_iso_compat
            )
        )(theta_tilde_flat, jax.lax.stop_gradient(x_hint_flat))
    x_all = _packed_rescue_batch(theta_tilde_flat, x1_all, res1_all, jax.vmap(rescue_fn))
    return jax.vmap(sync_fn)(x_all, theta_tilde_flat)


def _rev_ift_jvp_single(
    x_star: jax.Array,
    theta_tilde: jax.Array,
    theta_dot: jax.Array,
    include_undissociated_aq: bool,
    cmaq_iso_compat: bool = True,
) -> jax.Array:
    """Per-cell Reverse Implicit Function Theorem JVP ``-(dF/dx)^{-1} (dF/dtheta) theta_dot``.

    Args:
        x_star: Converged reverse state, shape ``(6,)`` ``[1]``.
        theta_tilde: Augmented parameter vector ``(waer[0..7], rh, temp, water)``, shape ``(11,)``.
        theta_dot: Parameter tangent ``dtheta_tilde``, shape ``(11,)``.
        include_undissociated_aq: Whether undissociated aqueous gases are modeled.
        cmaq_iso_compat: Whether to match CMAQ v6.0 sulfate-poor ``CALCACT1`` activity dispatch.

    Returns:
        State tangent ``dx_star``, shape ``(6,)`` ``[1]``.
    """
    waer = theta_tilde[0:8]
    rh = theta_tilde[8]
    temp = theta_tilde[9]
    water = jnp.where(theta_tilde[10] > W_MIN, theta_tilde[10], W_MIN)
    omega = _safe_log(water, W_MIN)

    ln_a1, ln_aw, _, _, _, ln_ka_nh4, ln_a42, ln_a32 = _rev_effective_log_k(
        omega, x_star[1:6], rh, temp
    )
    _, df0_dy = _rev_charge_and_deriv(
        x_star[0], waer, ln_a1, ln_aw, ln_ka_nh4, ln_a42, ln_a32,
        include_undissociated_aq,
    )
    s0 = jax.lax.stop_gradient(jnp.maximum(df0_dy, 1.0e-300))

    jx = jax.jacfwd(
        lambda xx: _rev_residual(
            xx, theta_tilde, include_undissociated_aq, row0_scale=s0, cmaq_iso_compat=cmaq_iso_compat
        )
    )(x_star)
    eye6 = jnp.eye(6, dtype=jnp.float64)
    inv_jx = jnp.linalg.solve(jx + 1.0e-14 * eye6, eye6)
    inv_jx = jnp.where(jnp.all(jnp.isfinite(inv_jx)), inv_jx, jnp.zeros_like(eye6))

    _, f_th_dot = jax.jvp(
        lambda th: _rev_residual(
            x_star, th, include_undissociated_aq, row0_scale=s0, cmaq_iso_compat=cmaq_iso_compat
        ),
        (theta_tilde,),
        (theta_dot,),
    )
    return -(inv_jx @ f_th_dot)


def _make_reverse_eq_solver(include_undissociated_aq: bool, cmaq_iso_compat: bool):
    """Build single-cell and batched ``@jax.custom_jvp`` reverse solvers for static flags."""

    @jax.custom_jvp
    def _solve_rev(theta_tilde: jax.Array) -> jax.Array:
        return _solve_reverse_raw(
            theta_tilde, include_undissociated_aq, cmaq_iso_compat=cmaq_iso_compat
        )

    @_solve_rev.defjvp
    def _jvp(
        primals: tuple[jax.Array],
        tangents: tuple[jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        (theta_tilde,) = primals
        (theta_dot,) = tangents
        x_star = _solve_rev(theta_tilde)
        return x_star, _rev_ift_jvp_single(
            x_star, theta_tilde, theta_dot, include_undissociated_aq, cmaq_iso_compat=cmaq_iso_compat
        )

    @jax.custom_jvp
    def _solve_rev_batch(theta_tilde_flat: jax.Array) -> jax.Array:
        return _solve_reverse_batch_raw(
            theta_tilde_flat, include_undissociated_aq, cmaq_iso_compat=cmaq_iso_compat
        )

    @_solve_rev_batch.defjvp
    def _jvp_b(
        primals: tuple[jax.Array],
        tangents: tuple[jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        (theta_tilde_flat,) = primals
        (theta_dot,) = tangents
        x_star = _solve_rev_batch(theta_tilde_flat)
        jvp_fn = partial(
            _rev_ift_jvp_single,
            include_undissociated_aq=include_undissociated_aq,
            cmaq_iso_compat=cmaq_iso_compat,
        )
        return x_star, jax.vmap(jvp_fn)(x_star, theta_tilde_flat, theta_dot)

    @jax.custom_jvp
    def _solve_rev_warm(theta_tilde: jax.Array, x_hint: jax.Array) -> jax.Array:
        return _solve_reverse_raw(
            theta_tilde,
            include_undissociated_aq,
            x_hint=jax.lax.stop_gradient(x_hint),
            cmaq_iso_compat=cmaq_iso_compat,
        )

    @_solve_rev_warm.defjvp
    def _jvp_w(
        primals: tuple[jax.Array, jax.Array],
        tangents: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        theta_tilde, x_hint = primals
        theta_dot, _ = tangents  # dx*/dx_hint = 0 at the converged root
        x_star = _solve_rev_warm(theta_tilde, jax.lax.stop_gradient(x_hint))
        return x_star, _rev_ift_jvp_single(
            x_star, theta_tilde, theta_dot, include_undissociated_aq, cmaq_iso_compat=cmaq_iso_compat
        )

    @jax.custom_jvp
    def _solve_rev_batch_warm(
        theta_tilde_flat: jax.Array, x_hint_flat: jax.Array
    ) -> jax.Array:
        return _solve_reverse_batch_raw(
            theta_tilde_flat,
            include_undissociated_aq,
            x_hint_flat=jax.lax.stop_gradient(x_hint_flat),
            cmaq_iso_compat=cmaq_iso_compat,
        )

    @_solve_rev_batch_warm.defjvp
    def _jvp_bw(
        primals: tuple[jax.Array, jax.Array],
        tangents: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        theta_tilde_flat, x_hint_flat = primals
        theta_dot, _ = tangents  # dx*/dx_hint = 0 at the converged root
        x_star = _solve_rev_batch_warm(theta_tilde_flat, jax.lax.stop_gradient(x_hint_flat))
        jvp_fn = partial(
            _rev_ift_jvp_single,
            include_undissociated_aq=include_undissociated_aq,
            cmaq_iso_compat=cmaq_iso_compat,
        )
        return x_star, jax.vmap(jvp_fn)(x_star, theta_tilde_flat, theta_dot)

    return _solve_rev, _solve_rev_batch, _solve_rev_warm, _solve_rev_batch_warm


(
    _SOLVE_REV_NO_AQ_EXACT,
    _SOLVE_REV_NO_AQ_EXACT_BATCH,
    _SOLVE_REV_NO_AQ_EXACT_WARM,
    _SOLVE_REV_NO_AQ_EXACT_BATCH_WARM,
) = _make_reverse_eq_solver(False, False)
(
    _SOLVE_REV_WITH_AQ_EXACT,
    _SOLVE_REV_WITH_AQ_EXACT_BATCH,
    _SOLVE_REV_WITH_AQ_EXACT_WARM,
    _SOLVE_REV_WITH_AQ_EXACT_BATCH_WARM,
) = _make_reverse_eq_solver(True, False)
(
    _SOLVE_REV_NO_AQ_COMPAT,
    _SOLVE_REV_NO_AQ_COMPAT_BATCH,
    _SOLVE_REV_NO_AQ_COMPAT_WARM,
    _SOLVE_REV_NO_AQ_COMPAT_BATCH_WARM,
) = _make_reverse_eq_solver(False, True)
(
    _SOLVE_REV_WITH_AQ_COMPAT,
    _SOLVE_REV_WITH_AQ_COMPAT_BATCH,
    _SOLVE_REV_WITH_AQ_COMPAT_WARM,
    _SOLVE_REV_WITH_AQ_COMPAT_BATCH_WARM,
) = _make_reverse_eq_solver(True, True)


def _rev_postprocess_single(
    x_star: jax.Array,
    theta_tilde: jax.Array,
    include_undissociated_aq: bool,
    cmaq_iso_compat: bool = True,
) -> IsorropiaResult:
    """Explicit Reverse speciation post-processing outside ``custom_vjp``."""
    waer = theta_tilde[0:8]
    temp = theta_tilde[9]
    water = theta_tilde[10]
    molal, gas, gasaq, oh, caso4 = _rev_speciate_from_x(
        x_star, theta_tilde, include_undissociated_aq
    )
    ln_g_all, ionic = _rev_log_gama_and_ionic_single(
        molal, waer, water, temp, cmaq_iso_compat
    )
    gama = jnp.exp(ln_g_all)

    h2o_mol = water * (1.0e3 / 18.0)
    aerliq = jnp.stack(
        [
            molal[0],   # 0: H+
            molal[1],   # 1: Na+
            molal[2],   # 2: NH4+
            molal[3],   # 3: Cl-
            molal[4],   # 4: SO4^2-
            molal[5],   # 5: HSO4-
            molal[6],   # 6: NO3-
            h2o_mol,    # 7: H2O [mol m^-3]
            gasaq[0],   # 8: NH3(aq)
            gasaq[1],   # 9: HCl(aq)
            gasaq[2],   # 10: HNO3(aq)
            oh,         # 11: OH-
            molal[7],   # 12: Ca^2+
            molal[8],   # 13: K+
            molal[9],   # 14: Mg^2+
        ]
    )
    aersld = jnp.zeros((N_AERSLD,), dtype=jnp.float64).at[9].set(caso4)
    ph = -(x_star[0] - _safe_log(water, W_MIN)) / LN10
    res_norm = jnp.max(
        jnp.abs(
            _rev_residual(
                x_star, theta_tilde, include_undissociated_aq, cmaq_iso_compat=cmaq_iso_compat
            )
        )
    )

    return IsorropiaResult(
        gas=gas,
        aerliq=aerliq,
        aersld=aersld,
        water=water,
        h_plus=molal[0],
        ph=ph,
        ionic=ionic,
        gama=gama,
        residual_norm=res_norm,
    )


def _safe_sqrt_pos(x: jax.Array) -> jax.Array:
    """AD-safe square root clamped cleanly at 0 (zero derivative for x <= 0)."""
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def _cmaq_rev_calcnhp_nh3p(
    molal_in: jax.Array,
    no3_s: jax.Array,
    cl_s: jax.Array,
    water: jax.Array,
    water_gt_tiny: jax.Array,
    temp: jax.Array,
    gama: jax.Array,
    k3: jax.Array,
    k32: jax.Array,
    k4: jax.Array,
    k42: jax.Array,
    xk2: jax.Array,
    kw: jax.Array,
    is_sys1: jax.Array,
    has_cl: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact CMAQ ``CALCNHP``/``CALCNAP`` + ``CALCNH3P`` (``isocom.f:3005,3105,3257``)."""
    rt = R_GAS_ISO * temp
    g5 = jnp.maximum(gama[4], 1.0e-12)
    g10 = jnp.maximum(gama[9], 1.0e-12)
    g11 = jnp.maximum(gama[10], 1.0e-12)

    hi = molal_in[0] + no3_s + cl_s
    # CALCNIAQ (isocom.f:3580-3625)
    a42 = k42 * water / (g10 * g10)
    bb_n = -(no3_s + hi + a42)
    dd_n = _safe_sqrt_pos(bb_n * bb_n - 4.0 * no3_s * hi)
    d1_n = 0.5 * (-bb_n - dd_n)
    d2_n = 0.5 * (-bb_n + dd_n)
    ok1_n = (d1_n >= 0.0) & (d1_n <= hi) & (d1_n <= no3_s)
    ok2_n = (d2_n >= 0.0) & (d2_n <= hi) & (d2_n <= no3_s)
    delt_n = jnp.where(is_sys1, 0.0, jnp.where(ok1_n, d1_n, jnp.where(ok2_n, d2_n, 0.0)))
    hi = hi - delt_n
    no3_i = no3_s - delt_n

    # CALCCLAQ (isocom.f:3487-3520), called with MOLAL(1) + MOLAL(7) + MOLAL(4)
    a32 = k32 * water / (g11 * g11)
    hi_cl_arg = hi + no3_i
    bb_c = -(cl_s + hi_cl_arg + a32)
    dd_c = _safe_sqrt_pos(bb_c * bb_c - 4.0 * cl_s * hi_cl_arg)
    d1_c = 0.5 * (-bb_c - dd_c)
    d2_c = 0.5 * (-bb_c + dd_c)
    ok1_c = (d1_c >= 0.0) & (d1_c <= hi_cl_arg) & (d1_c <= cl_s)
    ok2_c = (d2_c >= 0.0) & (d2_c <= hi_cl_arg) & (d2_c <= cl_s)
    delt_c = jnp.where(has_cl, jnp.where(ok1_c, d1_c, jnp.where(ok2_c, d2_c, 0.0)), 0.0)
    hi = hi - delt_c
    cl_i = cl_s - delt_c

    a1_g = (xk2 / kw) * rt * (g10 / g5) ** 2
    a3_g = k3 * rt * (water / g11) ** 2
    a4_g = k4 * rt * (water / g10) ** 2
    hi_safe = jnp.where(hi > 1.0e-300, hi, 1.0)
    gnh3 = jnp.where(water_gt_tiny & (hi > 1.0e-300), molal_in[2] / hi_safe / a1_g, 0.0)
    ghno3 = jnp.where(water_gt_tiny & (~is_sys1), hi * no3_i / a4_g, 0.0)
    ghcl = jnp.where(water_gt_tiny & has_cl, hi * cl_i / a3_g, 0.0)

    molal_out = molal_in.at[0].set(hi).at[3].set(cl_i).at[6].set(no3_i)
    gas_out = jnp.stack([gnh3, ghno3, ghcl])
    gasaq_out = jnp.stack([jnp.zeros_like(hi), delt_c, delt_n])
    return molal_out, gas_out, gasaq_out


def _solve_reverse_cmaq_single(
    waer: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
) -> tuple[IsorropiaResult, jax.Array]:
    """Closed-form 4-sweep CMAQ v6.0 Reverse ISORROPIA II (all 13 metastable cases).

    Reproduces CMAQ v6.0 ``ISOROPIA(CNTRL=[1, 1])`` across ``ISRP1R``
    (``S2``/``B4``/``C2``), ``ISRP2R`` (``N3``/``B4``/``C2``), ``ISRP3R``
    (``Q5``/``R6``/``I6``/``J3``), and ``ISRP4R``
    (``V7``/``U8``/``W13``/``L9``/``K4``) without any Newton solve. All square
    roots and divisions are double-``where`` guarded so derivatives remain
    finite everywhere, including at the neutral ``HI <= TINY -> sqrt(AKW)``
    reset.
    """
    waer_pos = _clip_nonneg(waer)
    is_empty = jnp.sum(waer_pos) <= W_MIN
    m0 = calc_zsr_m0(rh)

    # First pass (TRYLIQ = .TRUE.) and optional retry (TRYLIQ = .FALSE.)
    pairs1, meta1 = _pair_salts_cmaq_reverse(waer_pos, rh, temp, try_liq=True)
    w_raw1 = jnp.sum(pairs1 / m0)
    _, is_sys1_1, is_sys2_1, is_sys3_1, is_sys4_1, _, _, _, _, sulratw1, so4rat1, *_ = meta1
    need_retry = (
        (is_sys4_1 | is_sys3_1 | is_sys2_1)
        & (sulratw1 <= so4rat1)
        & (so4rat1 < 2.0)
        & (w_raw1 <= W_MIN)
    )
    pairs2, meta2 = _pair_salts_cmaq_reverse(waer_pos, rh, temp, try_liq=False)
    w_raw2 = jnp.sum(pairs2 / m0)
    w_raw = jnp.where(need_retry, w_raw2, w_raw1)
    water_gt_tiny = w_raw > W_MIN
    water = jnp.where(water_gt_tiny, w_raw, W_MIN)
    meta = tuple(jnp.where(need_retry, b, a) for a, b in zip(meta1, meta2))
    (
        wc, is_sys1, is_sys2, is_sys3, is_sys4,
        is_so4_poor, _is_crna_rich, _is_cr_rich, is_free_acid, _sulratw, _so4rat, caso4,
        psi1_l, psi2_l, psi3_l, psi4_l, psi5_l, psi6_l, psi7_l, psi8_l,
    ) = meta

    na, so4, nh4, no3, cl, ca, k, mg = (wc[i] for i in range(8))
    has_cl = is_sys4 | is_sys3
    ca_s = jnp.where(is_sys4, ca, 0.0)
    k_s = jnp.where(is_sys4, k, 0.0)
    mg_s = jnp.where(is_sys4, mg, 0.0)
    na_s = jnp.where(has_cl, na, 0.0)
    cl_s = jnp.where(has_cl, cl, 0.0)
    no3_s = jnp.where(has_cl | is_sys2, no3, 0.0)

    ln_k1, ln_k21, ln_k22, ln_k3, ln_k32, ln_k4, ln_k42, ln_kw = (
        calc_equilibrium_log_constants(temp)
    )
    k1 = jnp.exp(ln_k1)
    k21 = jnp.exp(ln_k21)
    k22 = jnp.exp(ln_k22)
    xk2 = k21 * k22
    k3 = jnp.exp(ln_k3)
    k32 = jnp.exp(ln_k32)
    k4 = jnp.exp(ln_k4)
    k42 = jnp.exp(ln_k42)
    kw = jnp.exp(ln_kw)
    rt = R_GAS_ISO * temp
    akw = kw * jnp.maximum(rh, 1.0e-12) * water * water
    sqrt_akw = _safe_sqrt_pos(akw)
    zero = jnp.zeros_like(water)
    gama_init = jnp.full((N_PAIR,), 0.1, dtype=jnp.float64)

    # ------------------------------------------------------------------
    # Branch A: ISRP4R sulfate-poor (V7, U8, W13) — CAI=0, neutral reset, CALCACT1
    # ------------------------------------------------------------------
    so4_a0 = _clip_nonneg(so4 - ca)
    gg_a = 2.0 * so4_a0 + no3 + cl - na - nh4 - k - 2.0 * mg
    rad_a = _safe_sqrt_pos(gg_a * gg_a + 4.0 * akw)
    den_alk_a = 0.5 * (-gg_a + rad_a)
    hi_aq = jnp.where(
        gg_a > W_MIN,
        0.5 * (gg_a + rad_a),
        akw / jnp.where(den_alk_a > 1.0e-300, den_alk_a, 1.0),
    )
    oh_aq = akw / jnp.where(hi_aq > 1.0e-300, hi_aq, 1.0)
    do_hs4_a = (hi_aq > oh_aq) & (water > 10.0 * W_MIN)

    gama_a = gama_init
    mol_a = jnp.zeros((10,), dtype=jnp.float64)
    oh_a = oh_aq
    ion_a = jnp.asarray(I_MIN, dtype=jnp.float64)
    still_a = jnp.asarray(True)
    cal_a = jnp.asarray(True)
    for _ in range(4):
        g7 = gama_a[6]
        g8 = gama_a[7]
        a8 = k1 * water / g7 * (g8 / g7) ** 2
        bb = -(hi_aq + so4_a0 + a8)
        d_s = jnp.where(
            do_hs4_a,
            0.5 * (-bb - _safe_sqrt_pos(bb * bb - 4.0 * hi_aq * so4_a0)),
            0.0,
        )
        so4_s = so4_a0 - d_s
        hi_s = hi_aq - d_s
        hi_s = jnp.where(hi_s <= W_MIN, sqrt_akw, hi_s)
        oh_s = akw / jnp.where(hi_s > 1.0e-300, hi_s, 1.0)
        mol_s = jnp.stack([hi_s, na, nh4, cl, so4_s, d_s, no3, zero, k, mg])
        mol_a = jnp.where(still_a, mol_s, mol_a)
        oh_a = jnp.where(still_a, oh_s, oh_a)
        do_act = still_a & cal_a
        lg_n, ion_n = _calc_log_gama_calcact1_single(mol_s, water, temp)
        g_n = jnp.exp(lg_n)
        idx_c1 = jnp.array([3, 6, 7, 8, 12])
        err_a = jnp.max(jnp.abs(gama_a[idx_c1] - g_n[idx_c1]) / jnp.maximum(gama_a[idx_c1], 1.0e-30))
        gama_a = jnp.where(do_act, g_n, gama_a)
        ion_a = jnp.where(do_act, ion_n, ion_a)
        still_a = do_act
        cal_a = do_act & (err_a >= 0.05)

    a2_a = (xk2 / kw) * rt
    a3_a = k4 * rt * (water / 0.1) ** 2
    a4_a = k3 * rt * (water / 0.1) ** 2
    hi_af = mol_a[0]
    gas_a = jnp.stack([
        nh4 / jnp.where(hi_af > 1.0e-300, hi_af, 1.0) / a2_a,
        hi_af * no3 / a3_a,
        hi_af * cl / a4_a,
    ])
    gasaq_a = jnp.zeros((3,), dtype=jnp.float64)

    # ------------------------------------------------------------------
    # Branch B: ISRP1R/2R/3R sulfate-poor (S2, N3, Q5, R6) — CALCAMAQ2/CL/NI + CALCACT1
    # ------------------------------------------------------------------
    gg_b = 2.0 * so4 + no3_s + cl_s - na_s - nh4
    rad_b = _safe_sqrt_pos(gg_b * gg_b + 4.0 * akw)
    den_alk_b = 0.5 * (-gg_b + rad_b)
    hi_bq = jnp.where(
        gg_b > W_MIN,
        0.5 * (gg_b + rad_b),
        akw / jnp.where(den_alk_b > 1.0e-300, den_alk_b, 1.0),
    )
    oh_bq = akw / jnp.where(hi_bq > 1.0e-300, hi_bq, 1.0)
    is_alk_b = hi_bq < oh_bq
    ggno3_b = _clip_nonneg(2.0 * so4 + no3_s - na_s - nh4)
    ggcl_b = _clip_nonneg(gg_b - ggno3_b)

    gama_b = gama_init
    mol_b = jnp.zeros((10,), dtype=jnp.float64)
    oh_b = oh_bq
    gasaq_b = jnp.zeros((3,), dtype=jnp.float64)
    ion_b = jnp.asarray(I_MIN, dtype=jnp.float64)
    still_b = jnp.asarray(True)
    cal_b = jnp.asarray(True)
    for _ in range(4):
        g7 = gama_b[6]
        g8 = gama_b[7]
        g9 = gama_b[8]
        # Alkaline sub-branch: CALCAMAQ (S2) or CALCAMAQ2 (N3/Q5/R6)
        a22 = k22 / kw / water * (g8 / g9) ** 2
        alf1_a = nh4 + gg_b
        alf2_a = -gg_b
        bb_a2 = alf1_a + a22 * akw
        cc_a2 = -a22 * akw * alf2_a
        del_a2 = 0.5 * (-bb_a2 + _safe_sqrt_pos(bb_a2 * bb_a2 - 4.0 * cc_a2))
        nh4_alk2 = alf1_a + del_a2
        oh_alk2 = jnp.where(del_a2 <= W_MIN, sqrt_akw, del_a2)
        hi_alk2 = akw / jnp.where(oh_alk2 > 1.0e-300, oh_alk2, 1.0)
        nh3aq_alk2 = alf2_a - del_a2

        bb_s2 = -(nh4 + oh_bq + a22 * akw)
        del_s2 = 0.5 * (-bb_s2 - _safe_sqrt_pos(bb_s2 * bb_s2 - 4.0 * nh4 * oh_bq))
        nh4_alk1 = _clip_nonneg(nh4 - del_s2)
        oh_alk1 = jnp.maximum(oh_bq - del_s2, W_MIN)
        hi_alk1 = akw / oh_alk1
        nh3aq_alk1 = del_s2

        nh4_alk = jnp.where(is_sys1, nh4_alk1, nh4_alk2)
        oh_alk = jnp.where(is_sys1, oh_alk1, oh_alk2)
        hi_alk = jnp.where(is_sys1, hi_alk1, hi_alk2)
        nh3aq_alk = jnp.where(is_sys1, nh3aq_alk1, nh3aq_alk2)

        # Acidic sub-branch: CALCCLAQ2 + CALCNIAQ2 + CALCHS4
        has_ggcl = is_sys3 & (ggcl_b > W_MIN)
        a32 = k32 * water / 0.01
        alf1_c = cl_s - ggcl_b
        coef_c = alf1_c + a32
        del_c = 0.5 * (-coef_c + _safe_sqrt_pos(coef_c * coef_c + 4.0 * a32 * ggcl_b))
        cl_ac = jnp.where(has_ggcl, alf1_c + del_c, cl_s)
        hi_c = jnp.where(has_ggcl, jnp.where(del_c <= W_MIN, sqrt_akw, del_c), hi_bq)
        claq_ac = jnp.where(has_ggcl, ggcl_b - del_c, 0.0)

        has_ggno3 = (is_sys3 | is_sys2) & (ggno3_b > W_MIN)
        hi_n_in = jnp.where(has_ggcl, hi_c, 0.0)
        a42 = k42 * water / 0.01
        alf1_n = no3_s - ggno3_b
        bb_n = hi_n_in + alf1_n + a42
        cc_n = hi_n_in * alf1_n - a42 * ggno3_b
        del_n = 0.5 * (-bb_n + _safe_sqrt_pos(bb_n * bb_n - 4.0 * cc_n))
        no3_ac = jnp.where(has_ggno3, alf1_n + del_n, no3_s)
        hi_n_raw = hi_n_in + del_n
        hi_ac0 = jnp.where(has_ggno3, jnp.where(hi_n_raw <= W_MIN, sqrt_akw, hi_n_raw), hi_c)
        no3aq_ac = jnp.where(has_ggno3, ggno3_b - del_n, 0.0)

        hi_for_hs4 = jnp.where(is_alk_b, hi_alk, hi_ac0)
        do_hs4_b = ((~is_alk_b) | is_sys1) & (water > 10.0 * W_MIN)
        a8 = k1 * water / g7 * (g8 / g7) ** 2
        bb_h = -(hi_for_hs4 + so4 + a8)
        d_b = jnp.where(
            do_hs4_b,
            0.5 * (-bb_h - _safe_sqrt_pos(bb_h * bb_h - 4.0 * hi_for_hs4 * so4)),
            0.0,
        )
        so4_bs = so4 - d_b
        hi_bs = hi_for_hs4 - d_b
        oh_bs = jnp.where(
            is_alk_b,
            oh_alk,
            akw / jnp.where(hi_bs > 1.0e-300, hi_bs, 1.0),
        )
        nh4_bs = jnp.where(is_alk_b, nh4_alk, nh4)
        cl_bs = jnp.where(is_alk_b, cl_s, cl_ac)
        no3_bs = jnp.where(is_alk_b, no3_s, no3_ac)
        gasaq_bs = jnp.stack([
            jnp.where(is_alk_b, nh3aq_alk, 0.0),
            jnp.where(is_alk_b, 0.0, claq_ac),
            jnp.where(is_alk_b, 0.0, no3aq_ac),
        ])
        mol_bs = jnp.stack([hi_bs, na_s, nh4_bs, cl_bs, so4_bs, d_b, no3_bs, zero, zero, zero])

        mol_b = jnp.where(still_b, mol_bs, mol_b)
        oh_b = jnp.where(still_b, oh_bs, oh_b)
        gasaq_b = jnp.where(still_b, gasaq_bs, gasaq_b)
        do_act = still_b & cal_b
        lg_n, ion_n = _calc_log_gama_calcact1_single(mol_bs, water, temp)
        g_n = jnp.exp(lg_n)
        idx_c1 = jnp.array([3, 6, 7, 8, 12])
        err_b = jnp.max(jnp.abs(gama_b[idx_c1] - g_n[idx_c1]) / jnp.maximum(gama_b[idx_c1], 1.0e-30))
        gama_b = jnp.where(do_act, g_n, gama_b)
        ion_b = jnp.where(do_act, ion_n, ion_b)
        still_b = do_act
        cal_b = do_act & (err_b >= 0.05)

    g8_bf = gama_b[7]
    g9_bf = gama_b[8]
    a2_b3 = (xk2 / kw) * rt
    a2_b12 = (xk2 / kw / jnp.maximum(rh, 1.0e-12)) * rt * (g8_bf / g9_bf) ** 2
    a2_b = jnp.where(is_sys3, a2_b3, a2_b12)
    a3_b = k4 * rt * (water / 0.1) ** 2
    a4_b = k3 * rt * (water / 0.1) ** 2
    hi_bf = mol_b[0]
    gas_b = jnp.stack([
        mol_b[2] / jnp.where(hi_bf > 1.0e-300, hi_bf, 1.0) / a2_b,
        jnp.where(is_sys1, 0.0, hi_bf * mol_b[6] / a3_b),
        jnp.where(is_sys3, hi_bf * mol_b[3] / a4_b, 0.0),
    ])

    # ------------------------------------------------------------------
    # Branch C: Sulfate-rich, no free acid (L9, I6, B4) — closed-form LAMDA + CALCNHP
    # ------------------------------------------------------------------
    gama_c = gama_init
    mol_c = jnp.zeros((10,), dtype=jnp.float64)
    ion_c = jnp.asarray(I_MIN, dtype=jnp.float64)
    still_c = jnp.asarray(True)
    cal_c = jnp.asarray(True)
    hso4_tot_l = psi8_l + psi3_l + psi2_l + psi1_l
    so4_base_l = psi7_l + psi6_l + psi5_l + psi4_l + psi2_l
    for _ in range(4):
        g7 = gama_c[6]
        g8 = gama_c[7]
        a9 = k1 * water / g7 * (g8 / g7) ** 2
        bb = so4_base_l + a9
        cc = -a9 * hso4_tot_l
        lam = 0.5 * (-bb + _safe_sqrt_pos(bb * bb - 4.0 * cc))
        lam = jnp.minimum(jnp.maximum(lam, W_MIN), jnp.maximum(hso4_tot_l, W_MIN))
        mol_cs = jnp.stack([
            lam,
            2.0 * psi4_l + psi3_l,
            3.0 * psi2_l + 2.0 * psi5_l + psi1_l,
            zero,
            so4_base_l + lam,
            _clip_nonneg(hso4_tot_l - lam),
            zero,
            zero,
            psi8_l + 2.0 * psi6_l,
            psi7_l,
        ])
        mol_c = jnp.where(still_c, mol_cs, mol_c)
        do_act = still_c & cal_c
        lg1, ion1 = _calc_log_gama_calcact1_single(mol_cs, water, temp)
        lg4, ion4 = _calc_log_gama_and_ionic_single(mol_cs, water, temp)
        lg_n = jnp.where(is_sys1, lg1, lg4)
        ion_n = jnp.where(is_sys1, ion1, ion4)
        g_n = jnp.exp(lg_n)
        rel_all = jnp.abs(gama_c - g_n) / jnp.maximum(gama_c, 1.0e-30)
        idx_c1 = jnp.array([3, 6, 7, 8, 12])
        err_c = jnp.where(
            is_sys1,
            jnp.max(rel_all[idx_c1]),
            jnp.where(is_sys4, jnp.max(rel_all), jnp.max(rel_all[:13])),
        )
        gama_c = jnp.where(do_act, g_n, gama_c)
        ion_c = jnp.where(do_act, ion_n, ion_c)
        still_c = do_act
        cal_c = do_act & (err_c >= 0.05)

    mol_c, gas_c, gasaq_c = _cmaq_rev_calcnhp_nh3p(
        mol_c, no3_s, cl_s, water, water_gt_tiny, temp, gama_c,
        k3, k32, k4, k42, xk2, kw, is_sys1, has_cl,
    )
    oh_c = akw / jnp.where(mol_c[0] > 1.0e-300, mol_c[0], 1.0)

    # ------------------------------------------------------------------
    # Branch D: Sulfate-rich, free acid (K4, J3, C2) — closed-form KAPA + CALCNHP
    # ------------------------------------------------------------------
    lam_k = jnp.maximum(so4 - nh4 - na_s - ca_s - k_s - mg_s, W_MIN)
    psi1_k, psi2_k, psi3_k, psi4_k = nh4, na_s, k_s, mg_s
    gama_d = gama_init
    mol_d = jnp.zeros((10,), dtype=jnp.float64)
    ion_d = jnp.asarray(I_MIN, dtype=jnp.float64)
    still_d = jnp.asarray(True)
    cal_d = jnp.asarray(True)
    for _ in range(4):
        g7 = gama_d[6]
        g8 = gama_d[7]
        a4_k = k1 * water / g7 * (g8 / g7) ** 2
        bb = a4_k + lam_k + psi4_k
        cc = -a4_k * (lam_k + psi3_k + psi2_k + psi1_k) + lam_k * psi4_k
        kapa = 0.5 * (-bb + _safe_sqrt_pos(bb * bb - 4.0 * cc))
        mol_ds = jnp.stack([
            jnp.maximum(lam_k + kapa, W_MIN),
            psi2_k,
            psi1_k,
            zero,
            _clip_nonneg(kapa + psi4_k),
            _clip_nonneg(lam_k + psi1_k + psi2_k + psi3_k - kapa),
            zero,
            zero,
            psi3_k,
            psi4_k,
        ])
        mol_d = jnp.where(still_d, mol_ds, mol_d)
        do_act = still_d & cal_d
        lg1, ion1 = _calc_log_gama_calcact1_single(mol_ds, water, temp)
        lg4, ion4 = _calc_log_gama_and_ionic_single(mol_ds, water, temp)
        lg_n = jnp.where(is_sys1, lg1, lg4)
        ion_n = jnp.where(is_sys1, ion1, ion4)
        g_n = jnp.exp(lg_n)
        rel_all = jnp.abs(gama_d - g_n) / jnp.maximum(gama_d, 1.0e-30)
        idx_c1 = jnp.array([3, 6, 7, 8, 12])
        err_d = jnp.where(
            is_sys1,
            jnp.max(rel_all[idx_c1]),
            jnp.where(is_sys4, jnp.max(rel_all), jnp.max(rel_all[:13])),
        )
        gama_d = jnp.where(do_act, g_n, gama_d)
        ion_d = jnp.where(do_act, ion_n, ion_d)
        still_d = do_act
        cal_d = do_act & (err_d >= 0.05)

    mol_d, gas_d, gasaq_d = _cmaq_rev_calcnhp_nh3p(
        mol_d, no3_s, cl_s, water, water_gt_tiny, temp, gama_d,
        k3, k32, k4, k42, xk2, kw, is_sys1, has_cl,
    )
    oh_d = akw / jnp.where(mol_d[0] > 1.0e-300, mol_d[0], 1.0)

    # ------------------------------------------------------------------
    # Select active CMAQ reverse regime
    # ------------------------------------------------------------------
    def _sel(a, b, c, d):
        poor = jnp.where(is_sys4, a, b)
        rich = jnp.where(is_free_acid, d, c)
        return jnp.where(is_so4_poor, poor, rich)

    molal = _sel(mol_a, mol_b, mol_c, mol_d)
    gas = _sel(gas_a, gas_b, gas_c, gas_d)
    gasaq = _sel(gasaq_a, gasaq_b, gasaq_c, gasaq_d)
    oh = _sel(oh_a, oh_b, oh_c, oh_d)
    gama = _sel(gama_a, gama_b, gama_c, gama_d)
    ionic = _sel(ion_a, ion_b, ion_c, ion_d)

    # Empty cell fallback (INIT1)
    molal = jnp.where(is_empty, jnp.zeros_like(molal), molal)
    gas = jnp.where(is_empty, jnp.zeros_like(gas), gas)
    gasaq = jnp.where(is_empty, jnp.zeros_like(gasaq), gasaq)
    oh = jnp.where(is_empty, zero, oh)
    water = jnp.where(is_empty, jnp.asarray(W_MIN, dtype=jnp.float64), water)
    gama = jnp.where(is_empty, gama_init, gama)
    ionic = jnp.where(is_empty, jnp.asarray(I_MIN, dtype=jnp.float64), ionic)
    caso4 = jnp.where(is_empty, zero, caso4)

    h2o_mol = water * (1.0e3 / 18.0)
    aerliq = jnp.stack(
        [
            molal[0],   # 0: H+
            molal[1],   # 1: Na+
            molal[2],   # 2: NH4+
            molal[3],   # 3: Cl-
            molal[4],   # 4: SO4^2-
            molal[5],   # 5: HSO4-
            molal[6],   # 6: NO3-
            h2o_mol,    # 7: H2O [mol m^-3]
            gasaq[0],   # 8: NH3(aq)
            gasaq[1],   # 9: HCl(aq)
            gasaq[2],   # 10: HNO3(aq)
            oh,         # 11: OH-
            molal[7],   # 12: Ca^2+
            molal[8],   # 13: K+
            molal[9],   # 14: Mg^2+
        ]
    )
    aersld = jnp.zeros((N_AERSLD,), dtype=jnp.float64).at[9].set(caso4)
    ph = -(_safe_log(molal[0], W_MIN) - _safe_log(water, W_MIN)) / LN10
    res = IsorropiaResult(
        gas=gas,
        aerliq=aerliq,
        aersld=aersld,
        water=water,
        h_plus=molal[0],
        ph=ph,
        ionic=ionic,
        gama=gama,
        residual_norm=jnp.asarray(0.0, dtype=jnp.float64),
    )
    return res, jnp.zeros((6,), dtype=jnp.float64)


def _isorropia_reverse_single_with_x(
    waer: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
    include_undissociated_aq: bool = False,
    x_hint: jax.Array | None = None,
    cmaq_iso_compat: bool = True,
    reverse: str = "exact",
) -> tuple[IsorropiaResult, jax.Array]:
    """Single-cell metastable Reverse ISORROPIA II returning ``(result, stop_gradient(x_star))``."""
    use_bug, use_cmaq_rev = _resolve_rev_compat(cmaq_iso_compat, reverse)
    if use_cmaq_rev:
        return _solve_reverse_cmaq_single(waer, rh, temp)

    waer_pos = _clip_nonneg(waer)
    # In reverse mode, ZSR water depends explicitly on fixed aerosol moles & RH
    water = calc_zsr_water(waer_pos, rh, w_regime=None, mode_reverse=True)
    theta_tilde = jnp.concatenate([waer_pos, jnp.array([rh, temp, water])])

    if use_bug:
        if x_hint is None:
            solver = _SOLVE_REV_WITH_AQ_COMPAT if include_undissociated_aq else _SOLVE_REV_NO_AQ_COMPAT
            x_star = solver(theta_tilde)
        else:
            solver_w = _SOLVE_REV_WITH_AQ_COMPAT_WARM if include_undissociated_aq else _SOLVE_REV_NO_AQ_COMPAT_WARM
            x_star = solver_w(theta_tilde, jax.lax.stop_gradient(jnp.asarray(x_hint, dtype=jnp.float64)))
    else:
        if x_hint is None:
            solver = _SOLVE_REV_WITH_AQ_EXACT if include_undissociated_aq else _SOLVE_REV_NO_AQ_EXACT
            x_star = solver(theta_tilde)
        else:
            solver_w = _SOLVE_REV_WITH_AQ_EXACT_WARM if include_undissociated_aq else _SOLVE_REV_NO_AQ_EXACT_WARM
            x_star = solver_w(theta_tilde, jax.lax.stop_gradient(jnp.asarray(x_hint, dtype=jnp.float64)))
    return (
        _rev_postprocess_single(
            x_star, theta_tilde, include_undissociated_aq, cmaq_iso_compat=use_bug
        ),
        jax.lax.stop_gradient(x_star),
    )


def _isorropia_reverse_with_x(
    waer: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
    *,
    include_undissociated_aq: bool = False,
    x_hint: jax.Array | None = None,
    cmaq_iso_compat: bool = True,
    reverse: str = "exact",
) -> tuple[IsorropiaResult, jax.Array]:
    """Differentiable Reverse ISORROPIA II also returning stop-gradient ``x_star: (..., 6)`` for warm-starting."""
    use_bug, use_cmaq_rev = _resolve_rev_compat(cmaq_iso_compat, reverse)
    waer = jnp.asarray(waer, dtype=jnp.float64)
    rh = jnp.asarray(rh, dtype=jnp.float64)
    temp = jnp.asarray(temp, dtype=jnp.float64)

    if waer.ndim == 1 and rh.ndim == 0 and temp.ndim == 0:
        return _isorropia_reverse_single_with_x(
            waer,
            rh,
            temp,
            include_undissociated_aq=include_undissociated_aq,
            x_hint=x_hint,
            cmaq_iso_compat=use_bug,
            reverse=reverse,
        )

    batch_shape = jnp.broadcast_shapes(waer.shape[:-1], rh.shape, temp.shape)
    wa_b = jnp.broadcast_to(waer, batch_shape + (N_COMP,)).reshape(-1, N_COMP)
    rh_b = jnp.broadcast_to(rh, batch_shape).reshape(-1)
    t_b = jnp.broadcast_to(temp, batch_shape).reshape(-1)

    if use_cmaq_rev:
        out_flat, x_flat = jax.vmap(_solve_reverse_cmaq_single)(wa_b, rh_b, t_b)
        out = jax.tree_util.tree_map(
            lambda leaf: leaf.reshape(batch_shape + leaf.shape[1:]), out_flat
        )
        return out, jax.lax.stop_gradient(x_flat.reshape(batch_shape + (6,)))

    wa_pos = _clip_nonneg(wa_b)
    water_flat = jax.vmap(
        lambda w, r: calc_zsr_water(w, r, w_regime=None, mode_reverse=True)
    )(wa_pos, rh_b)
    theta_tilde_flat = jnp.concatenate(
        [wa_pos, rh_b[:, None], t_b[:, None], water_flat[:, None]], axis=-1
    )
    if use_bug:
        if x_hint is None:
            batch_solver = (
                _SOLVE_REV_WITH_AQ_COMPAT_BATCH
                if include_undissociated_aq
                else _SOLVE_REV_NO_AQ_COMPAT_BATCH
            )
            x_star_flat = batch_solver(theta_tilde_flat)
        else:
            xh_flat = jax.lax.stop_gradient(
                jnp.broadcast_to(
                    jnp.asarray(x_hint, dtype=jnp.float64), batch_shape + (6,)
                ).reshape(-1, 6)
            )
            batch_solver_w = (
                _SOLVE_REV_WITH_AQ_COMPAT_BATCH_WARM
                if include_undissociated_aq
                else _SOLVE_REV_NO_AQ_COMPAT_BATCH_WARM
            )
            x_star_flat = batch_solver_w(theta_tilde_flat, xh_flat)
    else:
        if x_hint is None:
            batch_solver = (
                _SOLVE_REV_WITH_AQ_EXACT_BATCH
                if include_undissociated_aq
                else _SOLVE_REV_NO_AQ_EXACT_BATCH
            )
            x_star_flat = batch_solver(theta_tilde_flat)
        else:
            xh_flat = jax.lax.stop_gradient(
                jnp.broadcast_to(
                    jnp.asarray(x_hint, dtype=jnp.float64), batch_shape + (6,)
                ).reshape(-1, 6)
            )
            batch_solver_w = (
                _SOLVE_REV_WITH_AQ_EXACT_BATCH_WARM
                if include_undissociated_aq
                else _SOLVE_REV_NO_AQ_EXACT_BATCH_WARM
            )
            x_star_flat = batch_solver_w(theta_tilde_flat, xh_flat)
    post_fn = partial(
        _rev_postprocess_single,
        include_undissociated_aq=include_undissociated_aq,
        cmaq_iso_compat=use_bug,
    )
    out_flat = jax.vmap(post_fn)(x_star_flat, theta_tilde_flat)
    out = jax.tree_util.tree_map(
        lambda leaf: leaf.reshape(batch_shape + leaf.shape[1:]), out_flat
    )
    x_star_out = jax.lax.stop_gradient(x_star_flat.reshape(batch_shape + (6,)))
    return out, x_star_out


def isorropia_reverse(
    waer: jax.Array,
    rh: jax.Array,
    temp: jax.Array,
    *,
    include_undissociated_aq: bool = False,
    x_hint: jax.Array | None = None,
    cmaq_iso_compat: bool = True,
    reverse: str = "exact",
) -> IsorropiaResult:
    """Differentiable metastable Reverse ISORROPIA II (``CNTRL = [1, 1]``).

    Computes equilibrium gas partial pressures ``(NH3, HNO3, HCl)``, aerosol
    liquid water, and ``H+`` from fixed coarse-mode aerosol ion concentrations.

    Supports both a single cell (``waer: (8,)``, scalar ``rh, temp``) and
    arbitrary leading batch/grid dimensions ``(...,)`` (e.g., ``(nz, ny, nx)``)
    via ``jax.vmap`` with packed active-subset rescue for high throughput.

    Args:
        waer: Aerosol-phase component concentrations
            ``(Na, SO4, NH4, NO3, Cl, Ca, K, Mg)``,
            shape ``(..., 8)`` ``[mol m^-3]``.
        rh: Ambient fractional relative humidity in ``(0, 1)``,
            shape ``(...,)`` ``[1]``.
        temp: Ambient temperature, shape ``(...,)`` ``[K]``.
        include_undissociated_aq: If ``False`` (default), aligns with CMAQ v6.0's
            active 8-species ``VOLINORG`` coarse-mode path (``ISRP4R``: ``CALCV7``,
            ``CALCU8``, ``CALCW13``), where undissociated aqueous gases
            ``NH3(aq)``, ``HCl(aq)``, ``HNO3(aq)`` are omitted. If ``True``,
            includes simultaneous aqueous undissociated equilibria (used only
            when ``reverse='exact'``).
        x_hint: Optional warm-start state ``(y, ln_g[0..4])``, shape ``(..., 6)``
            ``[dimensionless]``. Wrapped in ``jax.lax.stop_gradient`` with zero
            tangent in the IFT ``custom_jvp`` rule (``dx*/dx_hint = 0`` at the
            converged root). Unused when ``reverse='cmaq'``.
        cmaq_iso_compat: If ``True`` (default), reproduces EPA CMAQ v6.0
            ``ISRP4R`` behavior (sulfate-poor ``CALCV7``/``CALCU8``/``CALCW13``
            calling ``CALCACT1`` with ``GAMA(5,10,11) = 0.1`` because ``W(1..8)``
            remains zero from ``INIT4``). If ``False``, evaluates full 8-species
            ``CALCACT4`` activity coefficients in all reverse-mode regimes
            (requires ``reverse='exact'``).
        reverse: ``'cmaq'`` reproduces CMAQ v6.0 ``ISRP1R..4R`` + ``CALC_H2O``
            with closed-form 4-sweep loops (requires ``cmaq_iso_compat=True``);
            ``'exact'`` (default for direct low-level calls; ``IsorropiaCompat``
            defaults to ``'cmaq'``) runs the simultaneous Newton/IFT reverse
            solver.

    Returns:
        ``IsorropiaResult`` with matching leading batch shape ``(...,)``.
    """
    out, _ = _isorropia_reverse_with_x(
        waer,
        rh,
        temp,
        include_undissociated_aq=include_undissociated_aq,
        x_hint=x_hint,
        cmaq_iso_compat=cmaq_iso_compat,
        reverse=reverse,
    )
    return out
