"""Differentiable CMAQ heterogeneous aerosol chemistry (``HETCHEM_RATES``).

Ports CMAQ v6.0 ``AEROSOL_CHEMISTRY.F`` to float64 JAX, computing heterogeneous
reaction rate constants in the exact units (``[ppm^(1 - nreact) min^-1]``) and
reaction ordering expected by ``cmaq_jax.rates.calc_rconst(..., het=het)``.

Supported heterogeneous rate labels include all 28 CB6r5-AE7 rates:
- ``HETERO_CLN3_WAI``, ``HETERO_CLN3_WAJ``: ClNO3 uptake on Aitken/Accum aerosol
- ``HETERO_NTR2``: Organic nitrate (NTR2) aerosol hydrolysis (Rollins et al. 2013)
- ``HETERO_N2O5IJ``, ``HETERO_N2O5K``: N2O5 uptake on fine (Davis et al. 2008)
  and coarse (Bertram & Thornton 2009) aerosol
- ``HETERO_H2NO3PAIJ``, ``HETERO_H2NO3PAK``, ``HETERO_H2NO3PBIJ``,
  ``HETERO_H2NO3PBK``: N2O5 product branching to HNO3 vs. ClNO2
- ``HETERO_NO2``: NO2 heterogeneous conversion to HONO + HNO3 (Vogel et al. 2003)
- ``HETERO_IEPOX``, ``HETERO_IEPOXOS``, ``HETERO_TETROL``: Acid-catalyzed IEPOX
  uptake & branching (Pye et al. 2013; Eddingsaas et al. 2010)
- ``HETERO_GLY``, ``HETERO_MGLY``: Glyoxal & methylglyoxal uptake (Liggio et al. 2005)
- ``HETERO_PNCOMLI``, ``HETERO_PNCOMLJ``: POA aging / PNCOM oxidation by OH
- ``HETERO_ANO3``: Particulate nitrate photolysis enhancement
- ``HETERO_SO2H``, ``HETERO_SO2O``, ``HETERO_SO2M``, ``HETERO_SO2P``,
  ``HETERO_SO2N``, ``HETERO_SO2T``, ``HETERO_HMSP``, ``HETERO_HNO4``,
  ``HETERO_HMSL1``, ``HETERO_HMSL2``: Heterogeneous SO2 oxidation and HMS
  chemistry in aerosol liquid water (``CALCSO2GAMMAS``)
plus additional standard CMAQ rates (``HETERO_NO3``, ``HETERO_HO2``,
``HETERO_N2O5I``, ``HETERO_N2O5J``, ``HETERO_N2O5IJY``, ``HETERO_N2O5KY``,
``HETERO_H2NO3PAI``, ``HETERO_H2NO3PBI``, ``HETERO_H2NO3PAJ``, ``HETERO_H2NO3PBJ``).

Every conditional division and singular limit (``q/tanh(q) - 1``, ``coth(x) - 1/x``,
zero aerosol/gas mass, dry/frozen regimes) uses AD-safe double-``jnp.where`` or
small-argument Taylor expansions so ``jax.grad`` never produces ``NaN``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from .aero_data import (
    CONMIN,
    F6PI,
    PI,
    AeroState,
    AeroTable,
)
from .getpar import AeroModalParams, getpar, sanitize_aero_mass
from .mechparse.ir import Mechanism

# ---------------------------------------------------------------------------
# Exact CB6r5-AE7 HETERO table order (matches RXNS_DATA_MODULE.F90 & mech.hetero)
# ---------------------------------------------------------------------------
CB6R5_HETERO_NAMES: tuple[str, ...] = (
    "HETERO_CLN3_WAI",
    "HETERO_CLN3_WAJ",
    "HETERO_NTR2",
    "HETERO_N2O5IJ",
    "HETERO_N2O5K",
    "HETERO_H2NO3PAIJ",
    "HETERO_H2NO3PAK",
    "HETERO_H2NO3PBIJ",
    "HETERO_H2NO3PBK",
    "HETERO_NO2",
    "HETERO_IEPOX",
    "HETERO_IEPOXOS",
    "HETERO_TETROL",
    "HETERO_GLY",
    "HETERO_MGLY",
    "HETERO_PNCOMLI",
    "HETERO_PNCOMLJ",
    "HETERO_ANO3",
    "HETERO_SO2H",
    "HETERO_SO2O",
    "HETERO_SO2M",
    "HETERO_SO2P",
    "HETERO_SO2N",
    "HETERO_SO2T",
    "HETERO_HMSP",
    "HETERO_HNO4",
    "HETERO_HMSL1",
    "HETERO_HMSL2",
)

# ---------------------------------------------------------------------------
# Physical constants from CMAQ const_mod.f90 & AEROSOL_CHEMISTRY.F
# ---------------------------------------------------------------------------
AVO: float = 6.02214076e23  # [molec mol^-1]
KBOLTZ: float = 1.380649e-23  # [J K^-1]
RGASUNIV: float = AVO * KBOLTZ  # [J mol^-1 K^-1]
STDATMPA: float = 101325.0  # [Pa]
STDTEMP: float = 273.15  # [K]
MWAIR: float = 28.9628  # [g mol^-1]
MWWAT: float = 18.0153  # [g mol^-1]
RGAS_LATM: float = 0.08206  # [L atm mol^-1 K^-1]

SMALL: float = 1.0e-30
# Safe positive-denominator floor for reverse-mode AD (prevents 1/x^2 and 1/x^3
# float64 overflow at sub-1e-100 trace residuals while staying far below CONMIN=1e-23).
_SAFE_EPS: float = 1.0e-60
AQUEOUS_FREQUENCY: float = 1.0e9  # [s^-1]
UGM3_CONV_FAC: float = 8.31251724585556  # 1e-3 * AIRDENS_STD * (P_STD / T_STD)
COEF1_HET: float = 7.24382926227485e10  # [molec cm^-3 -> ppm] factor in AEROSOL_CHEMISTRY.F
CFACTOR: float = 8.0 * 1.0e3 * RGASUNIV / PI  # [(m^2 s^-2) * (g mol^-1) / K]

# Reciprocal sqrt(MW) constants from AEROSOL_CHEMISTRY.F L478-501
INV_SQRT_MWNO2: float = 1.47425932467825e-1
INV_SQRT_MWN2O5: float = 9.62161363758323e-2
INV_SQRT_MWCLNO3: float = 1.012739360000e-1
INV_SQRT_MWOH: float = 2.42535625e-1
INV_SQRT_MWH2O2: float = 1.71498585e-1
INV_SQRT_MWO3: float = 1.44337567e-1
INV_SQRT_MWSO2: float = 1.2500000e-1
INV_SQRT_MWMEPX: float = 1.44337567e-1
INV_SQRT_MWPACD: float = 1.14707866e-1
INV_SQRT_MWHCHO: float = 1.82495e-1
INV_SQRT_MWHNO4: float = 1.125e-1

# Gas species molecular weights for CB6r5-AE7 (from RXNS_DATA_MODULE.F90 & AEROSOL_CHEMISTRY.F)
MWT_IEPOX: float = 118.10
MWT_NO3: float = 62.00
MWT_GLY: float = 58.00
MWT_MGLY: float = 72.00
MWT_HO2: float = 33.00

CFACTOR_IEPOX: float = float(jnp.sqrt(8.0e3 * RGASUNIV / (MWT_IEPOX * PI)))
CFACTOR_NO3: float = float(jnp.sqrt(8.0e3 * RGASUNIV / (MWT_NO3 * PI)))
CFACTOR_GLY: float = float(jnp.sqrt(8.0e3 * RGASUNIV / (MWT_GLY * PI)))
CFACTOR_MGLY: float = float(jnp.sqrt(8.0e3 * RGASUNIV / (MWT_MGLY * PI)))
CFACTOR_HO2: float = float(jnp.sqrt(8.0e3 * RGASUNIV / (MWT_HO2 * PI)))

# Standard molecular diffusivities at 101325 Pa, 273.15 K [m^2 s^-1]
STD_DIFF_N2O5: float = 0.0855e-4
STD_DIFF_CLNO3: float = 9.2970e-6
STD_DIFF_OH: float = 2.4818e-5
STD_DIFF_NO2: float = 1.920e-5
STD_DIFF_H2O2: float = 1.460e-5
STD_DIFF_O3: float = 1.480e-5
STD_DIFF_SO2: float = 1.280e-5
STD_DIFF_MEPX: float = 1.310e-5
STD_DIFF_PACD: float = 1.020e-5
STD_DIFF_HCHO: float = 1.640e-5
STD_DIFF_HNO4: float = 1.300e-5

# Uptake probabilities (gamma)
GAMMA_NO3: float = 1.0e-3
GAMMA_GLY: float = 2.9e-3
GAMMA_HO2: float = 0.2
INV_GAMMA_CLNO3_H2O: float = 1.0 / 0.024
GAMMA_CLNO3_ACL: float = 0.0244  # Dieber et al., ACP 2004 (AEROSOL_CHEMISTRY.F L514)
INV_GAMMA_CLNO3_ACL: float = 1.0 / GAMMA_CLNO3_ACL
MIN_VALUE_MARINE: float = 1.0e-9  # [ppm] AEROSOL_CHEMISTRY.F L602

# NTR2 hydrolysis parameters (Rollins et al. 2013)
ON_ALPHA1: float = 0.34
ON_ALPHA2: float = 0.66
ON_CSTAR1: float = 0.73
ON_CSTAR2: float = 1000.0
MIN_TOA: float = 0.0001  # [ug m^-3]
KHON: float = 2.7778e-3  # [min^-1]

# IEPOX acid-catalyzed ring-opening rate constants [M^-2 s^-1] (Eddingsaas 2010 / Piletic 2013)
K_H_WATER: float = 9.0e-4
K_H_NUC: float = 2.0e-4
K_H_SO4: float = 8.83e-3
K_HSO4_WATER: float = 1.31e-5
K_HSO4_NUC: float = 2.92e-6
IEPOX_INV_ALPHA: float = 1.0 / 0.02
IEPOX_DA: float = 1.0e-9  # [m^2 s^-1]
HLC_IEPOX_A: float = 3.0e7  # [M atm^-1] (hlconst.F SUBNAME(133), E=0)

# Henry's Law table (A [M atm^-1] at 298.15 K, E [K] = -dH/R) from CMAQ hlconst.F
_HLC_SO2: tuple[float, float] = (1.4, 2.9e3)
_HLC_H2O2: tuple[float, float] = (1.1e5, 7.4e3)
_HLC_O3: tuple[float, float] = (1.14e-2, 2.3e3)
_HLC_NO2: tuple[float, float] = (1.2e-2, 2.5e3)
_HLC_MHYDPOX: tuple[float, float] = (3.1e2, 5.2e3)
_HLC_PEROXYACET: tuple[float, float] = (8.4e2, 5.3e3)
_HLC_HCHO: tuple[float, float] = (3.2e3, 6.8e3)
_HLC_HNO4: tuple[float, float] = (1.2e4, 6.9e3)
_HLC_OH: tuple[float, float] = (3.0e1, 4.5e3)

# Accommodation coefficients for heterogeneous SO2/HMS chemistry (CALCSO2GAMMAS)
_ALPHA_H2O2: float = 1.532e-1
_ALPHA_O3: float = 1.00e-1
_ALPHA_MEPX: float = 6.758e-3
_ALPHA_PACD: float = 1.90e-2
_ALPHA_NO2: float = 1.50e-3
_ALPHA_SO2: float = 1.10e-1
_ALPHA_HCHO: float = 2.00e-2
_ALPHA_HNO4: float = 1.00e-1
_ALPHA_OH: float = 5.00e-2
_DA_AQ: float = 1.0e-9  # [m^2 s^-1]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["so2", "no2", "oh", "h2o2", "form", "pna", "o3", "mepx", "pacd"],
    meta_fields=[],
)
@dataclass(frozen=True)
class HetGasConc:
    """Gas-phase species concentrations required by heterogeneous SO2/HMS chemistry.

    All fields have matching scalar or batch shape ``(...,)`` in units ``[ppmV]``.

    Attributes:
        so2: Sulfur dioxide ``SO2`` ``[ppmV]``.
        no2: Nitrogen dioxide ``NO2`` ``[ppmV]``.
        oh: Hydroxyl radical ``OH`` ``[ppmV]``.
        h2o2: Hydrogen peroxide ``H2O2`` ``[ppmV]``.
        form: Formaldehyde ``FORM`` (``HCHO``) ``[ppmV]``.
        pna: Peroxynitric acid ``PNA`` (``HNO4``) ``[ppmV]``.
        o3: Ozone ``O3`` ``[ppmV]``.
        mepx: Methyl hydroperoxide ``MEPX`` (``MHP``) ``[ppmV]``.
        pacd: Peroxyacetic acid ``PACD`` (``PAA``) ``[ppmV]``.
    """

    so2: jax.Array | float = 0.0
    no2: jax.Array | float = 0.0
    oh: jax.Array | float = 0.0
    h2o2: jax.Array | float = 0.0
    form: jax.Array | float = 0.0
    pna: jax.Array | float = 0.0
    o3: jax.Array | float = 0.0
    mepx: jax.Array | float = 0.0
    pacd: jax.Array | float = 0.0

    @classmethod
    def zeros(cls, shape: tuple[int, ...] = ()) -> HetGasConc:
        """Create a zero-valued ``HetGasConc`` PyTree of shape ``shape`` ``[ppmV]``."""
        z = jnp.zeros(shape, dtype=jnp.float64)
        return cls(so2=z, no2=z, oh=z, h2o2=z, form=z, pna=z, o3=z, mepx=z, pacd=z)

    @classmethod
    def from_conc(cls, conc: jax.Array, mech: Mechanism) -> HetGasConc:
        """Extract ``HetGasConc`` from a mechanism concentration array ``(..., n_spc) [ppmV]``.

        Args:
            conc: Gas-phase mixing ratios, shape ``(..., n_spc)`` ``[ppmV]``.
            mech: Parsed ``Mechanism`` providing ``species_index``.

        Returns:
            ``HetGasConc`` with each field of shape ``(...,)`` ``[ppmV]``.
        """
        c = jnp.asarray(conc, dtype=jnp.float64)
        idx = mech.species_index
        z = jnp.zeros(c.shape[:-1], dtype=jnp.float64)

        def _get(*aliases: str) -> jax.Array:
            for name in aliases:
                if name in idx:
                    return c[..., idx[name]]
            return z

        return cls(
            so2=_get("SO2"),
            no2=_get("NO2"),
            oh=_get("OH", "HO"),
            h2o2=_get("H2O2"),
            form=_get("FORM", "HCHO"),
            pna=_get("PNA", "HNO4"),
            o3=_get("O3"),
            mepx=_get("MEPX", "OP1"),
            pacd=_get("PACD", "PAA"),
        )


# ---------------------------------------------------------------------------
# AD-safe mathematical utilities
# ---------------------------------------------------------------------------
def _safe_div(num: jax.Array, den: jax.Array, cond: jax.Array) -> jax.Array:
    """Evaluate ``where(cond, num / den, 0.0)`` without NaN gradients when ``den == 0``."""
    safe_den = jnp.where(cond, den, 1.0)
    return jnp.where(cond, num / safe_den, 0.0)


def _inv_esatl(temp: jax.Array) -> jax.Array:
    """Reciprocal saturation vapor pressure of water ``[Pa^-1]`` (CMAQ ``const_mod.f90``)."""
    return (1.0 / 610.94) * jnp.exp(17.625 * (273.15 - temp) / (temp - 273.15 + 243.04))


def _hlconst(temp: jax.Array, a_const: float, e_const: float) -> jax.Array:
    """Temperature-adjusted Henry's Law constant ``[M atm^-1]`` (CMAQ ``hlconst.F``)."""
    tfac = (298.0 - temp) / (298.0 * temp)
    return a_const * jnp.exp(e_const * tfac)


def _q_coth_minus_one(q: jax.Array) -> jax.Array:
    """Smooth, AD-safe evaluation of ``q / tanh(q) - 1`` for ``q >= 0``."""
    q2 = q * q
    # 5-term Taylor series accurate to < 2e-17 for q < 0.1, eliminating
    # catastrophic cancellation in q/tanh(q) - 1 near small q.
    taylor = q2 * (
        1.0 / 3.0
        + q2 * (-1.0 / 45.0 + q2 * (2.0 / 945.0 + q2 * (-1.0 / 4725.0 + q2 * (2.0 / 93555.0))))
    )
    small = q < 0.1
    q_safe = jnp.where(small, 1.0, q)
    exact = q_safe / jnp.tanh(q_safe) - 1.0
    return jnp.where(small, taylor, exact)


def _coth_minus_inv(x: jax.Array) -> jax.Array:
    """Smooth, AD-safe evaluation of ``1 / tanh(x) - 1 / x`` for ``x >= 0``."""
    x2 = x * x
    # 5-term Taylor series accurate to < 2e-17 for x < 0.1, eliminating
    # catastrophic cancellation in 1/tanh(x) - 1/x near small x.
    taylor = x * (
        1.0 / 3.0
        + x2 * (-1.0 / 45.0 + x2 * (2.0 / 945.0 + x2 * (-1.0 / 4725.0 + x2 * (2.0 / 93555.0))))
    )
    small = x < 0.1
    x_safe = jnp.where(small, 1.0, x)
    exact = 1.0 / jnp.tanh(x_safe) - 1.0 / x_safe
    return jnp.where(small, taylor, exact)


# ---------------------------------------------------------------------------
# Sub-models ported from AEROSOL_CHEMISTRY.F
# ---------------------------------------------------------------------------
def _freezes(temp: jax.Array, rh: jax.Array) -> jax.Array:
    """Return boolean mask whether ambient RH exceeds ice-formation RH (Goff-Gratch)."""
    tst = 373.16
    t0 = 273.16
    logpst = 3.0057149
    logp0 = 0.78583503

    t_safe = jnp.maximum(temp, 1.0)
    eirh = 1.61299 + t_safe * (4.4117437e-5 * t_safe - 1.4293888e-2)
    lirh = eirh - 0.005
    uirh = eirh + 0.005

    tsdt = tst / t_safe
    tdts = t_safe / tst
    t0dt = t0 / t_safe
    tdt0 = t_safe / t0

    logpw = (
        -7.90298 * (tsdt - 1.0)
        + 5.02808 * jnp.log10(tsdt)
        - 1.3816e-7 * (10.0 ** (11.344 * (1.0 - tdts)) - 1.0)
        + 8.1328e-3 * (10.0 ** (-3.49149 * (tsdt - 1.0)) - 1.0)
        + logpst
    )
    logpi = (
        -9.09718 * (t0dt - 1.0)
        - 3.56654 * jnp.log10(t0dt)
        + 0.876793 * (1.0 - tdt0)
        + logp0
    )
    irh = 10.0 ** (logpi - logpw)

    exact_freeze = rh > irh
    cold_freeze = jnp.where(rh > uirh, True, jnp.where(rh < lirh, False, exact_freeze))
    return jnp.where(temp < t0, cold_freeze, False)


def _crystalized(
    rh: jax.Array,
    nso4: jax.Array,
    nno3: jax.Array,
    nnh4: jax.Array,
) -> jax.Array:
    """Return boolean mask whether RH <= complete crystallization RH (Martin et al. 2003)."""
    ncat = jnp.maximum(nnh4, 2.0 * nso4 + nno3)
    nani = nno3 + nso4
    x = _safe_div(nnh4, ncat, ncat > _SAFE_EPS)
    y = _safe_div(nso4, nani, nani > _SAFE_EPS)

    x2 = x * x
    xy = x * y
    x2y = x2 * y
    y2 = y * y
    xy2 = x * y2
    rden = 1.0 / (25.0 + (x - 0.7) * (y - 0.5))

    crh = (
        3143.44
        + 63.07 * x
        + 0.114 * x2
        + 87.97 * y
        - 125.73 * xy
        + 0.586 * x2y
        + 0.95 * y2
        - 1.384 * xy2
        - 79692.5 * rden
    )

    in_poly_region = (x >= 0.50) & (y >= 0.22)
    mid_cryst = jnp.where(in_poly_region, rh <= crh, False)
    return jnp.where(rh <= 0.01, True, jnp.where(rh > 0.351, False, mid_cryst))


def n2o5_gamma_fine(
    temp: jax.Array,
    rh: jax.Array,
    aso4_ij: jax.Array,
    ano3_ij: jax.Array,
    anh4_ij: jax.Array,
    mw_so4: jax.Array,
    mw_no3: jax.Array,
    mw_nh4: jax.Array,
) -> jax.Array:
    """Fine-mode N2O5 reaction probability ``gamma`` (Davis et al. 2008, Appendix A).

    Args:
        temp: Air temperature, shape ``()`` ``[K]``.
        rh: Fractional relative humidity in ``[0.005, 0.99]``, shape ``()`` ``[-]``.
        aso4_ij, ano3_ij, anh4_ij: Fine-mode (I+J) sulfate, nitrate, ammonium mass
            ``[ug m^-3]``, shape ``()``.
        mw_so4, mw_no3, mw_nh4: Molecular weights ``[g mol^-1]``, shape ``()``.

    Returns:
        Reaction probability ``gamma_N2O5_fine``, shape ``()`` ``[dimensionless]``.
    """
    nno3 = ano3_ij / mw_no3
    nso4 = aso4_ij / mw_so4
    nnh4 = anh4_ij / mw_nh4
    nani = nno3 + nso4

    frozen = _freezes(temp, rh)
    crystal = _crystalized(rh, nso4, nno3, nnh4)

    has_ani = nani > _SAFE_EPS
    x3 = _safe_div(nno3, nani, has_ani)
    nh4_ratio = _safe_div(nnh4, nani, has_ani)
    x2 = jnp.maximum(0.0, jnp.minimum(1.0 - x3, nh4_ratio - 1.0))
    x1 = 1.0 - (x2 + x3)

    # Pure NH4NO3 (Eqs. 6 & 8)
    lam3 = -8.10774 + 4.902 * rh
    gam3 = jnp.minimum(jax.nn.sigmoid(lam3), 0.0154)

    # Dry crystallized particles (Eqs. 9, 10, 13)
    t293 = jnp.maximum(0.0, temp - 293.0)
    lamd = -6.13376 + 3.592 * rh - 0.19688 * t293
    gamd = jnp.minimum(jax.nn.sigmoid(lamd), 0.0124)
    gam_dry = (x1 + x2) * gamd + x3 * jnp.minimum(gamd, gam3)

    # Aqueous particles (Appendix A Eqs. A1, A2, 8, 9, 12)
    t291 = jnp.maximum(0.0, temp - 291.0)
    rh46 = jnp.minimum(0.0, rh - 0.46)
    lam2 = -3.64849 + 9.553 * rh46
    lam1 = lam2 + 0.97579 - 0.20427 * t291
    gam1 = jnp.minimum(jax.nn.sigmoid(lam1), 0.08585)
    gam2 = jnp.minimum(jax.nn.sigmoid(lam2), 0.053)
    gam_aq = x1 * gam1 + x2 * gam2 + x3 * gam3

    return jnp.where(frozen, 0.02, jnp.where(crystal, gam_dry, gam_aq))


def n2o5_gamma_coarse(
    ah2o_k: jax.Array,
    acl_k: jax.Array,
    ano3_k: jax.Array,
    wet_m3_k: jax.Array,
    mw_h2o: jax.Array,
    mw_cl: jax.Array,
    mw_no3: jax.Array,
) -> jax.Array:
    """Coarse-mode N2O5 reaction probability ``gamma`` (Bertram & Thornton 2009, GPARAM=5).

    Args:
        ah2o_k, acl_k, ano3_k: Coarse-mode H2O, Cl-, NO3- mass ``[ug m^-3]``, shape ``()``.
        wet_m3_k: Coarse-mode wet 3rd moment ``[m^3 m^-3]``, shape ``()``.
        mw_h2o, mw_cl, mw_no3: Molecular weights ``[g mol^-1]``, shape ``()``.

    Returns:
        Reaction probability ``gamma_N2O5_coarse``, shape ``()`` ``[dimensionless]``.
    """
    a_bt = 3.2e-8  # [s]
    beta_bt = 1.15e6  # [s^-1]
    delta_bt = 1.3e-1  # [M^-1]
    k3ok2b = 6.0e-2
    k4ok2b = 29.0

    inv_vol = 1.0e-9 * F6PI / wet_m3_k  # [m^3 air / (L particle * 1e6)] -> [M / (umol/m^3)]
    ah2om = ah2o_k * inv_vol / mw_h2o
    aclm = acl_k * inv_vol / mw_cl
    ano3m = ano3_k * inv_vol / mw_no3

    k2fp = beta_bt * (1.0 - jnp.exp(-delta_bt * ah2om))

    # Algebraically identical to (1 - 1 / (1 + k3ok2b*ah2om/ano3m + k4ok2b*aclm/ano3m))
    # while remaining finite and differentiable even when ano3m -> 0.
    num = k3ok2b * ah2om + k4ok2b * aclm
    den = ano3m + num
    frac = _safe_div(num, den, den > _SAFE_EPS)
    return a_bt * k2fp * frac


def _yield_clno2(
    ah2o: jax.Array,
    acl: jax.Array,
    mw_cl: jax.Array,
    mw_h2o: jax.Array,
) -> jax.Array:
    """Nitryl chloride (ClNO2) yield from N2O5 uptake on chloride-containing aerosol."""
    mw_cl_h2o = mw_cl / mw_h2o
    mw_h2o_cl = mw_h2o / mw_cl
    active = (ah2o > 0.5) & (acl > 1.0e-4) & (mw_h2o_cl * acl > 1.0e-4 * ah2o)
    safe_acl = jnp.where(active, acl, 1.0)
    y = 1.0 / (1.0 + (1.0 / 483.0) * (ah2o / safe_acl) * mw_cl_h2o)
    return jnp.where(active, y, 0.0)


def _pncom_loss(poc: jax.Array, pncom: jax.Array) -> jax.Array:
    """POA aging PNCOM + OH rate constant ``[cm^3 molec^-1 s^-1]`` (``PNCOM_LOSS``)."""
    koheff = 2.5e-12
    lower = 7.0 / 6.0
    upper = 11.0 / 3.0
    max_rate = (15.0 / 16.0) * koheff

    has_poc = poc > 1.0e-30
    safe_poc = jnp.where(has_poc, poc, 1.0)
    ratio = jnp.where(has_poc, (poc + pncom) / safe_poc, 0.0)

    # Exact simplification of 15*koheff / (16 + (11/3 - r)/(r - 7/6)) = koheff*(r - 7/6)/(r - 1),
    # which has zero singularity at r -> 7/6.
    in_mid = (ratio > lower) & (ratio < upper)
    safe_den = jnp.where(in_mid, ratio - 1.0, 1.0)
    mid_rate = koheff * (ratio - lower) / safe_den

    rate = jnp.where(ratio >= upper, max_rate, jnp.where(in_mid, mid_rate, 0.0))
    return jnp.where(has_poc, rate, 0.0)


def _calc_isop_gammas(
    table: AeroTable,
    mass_clean: jax.Array,
    radius_j: jax.Array,
    temp: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute IEPOX uptake coefficient ``gamma`` and hydrolysis/OS branching fractions.

    Ports ``CALCISOPGAMMAS`` (``AEROSOL_CHEMISTRY.F`` L2883-3142) for standard AERO6/7
    (6 acid-nucleophile pairs: ``ACID_NUC_PAIRS_AE``).

    Args:
        table: Static ``AeroTable``.
        mass_clean: Masked aerosol mass, shape ``(n_aerospc, 3)`` ``[ug m^-3]``.
        radius_j: Accumulation-mode effective wet radius ``0.5 * de_wet[1]``, shape ``()`` ``[m]``.
        temp: Air temperature, shape ``()`` ``[K]``.

    Returns:
        Tuple ``(gamma_iepox, f_tetrol, f_os)``, each shape ``()`` ``[dimensionless]``.
    """
    mass_j = mass_clean[:, 1]  # (n_aerospc,) [ug m^-3]
    j_active = table.wet_mass_mask[:, 1]  # non-tracer & present in J-mode

    # [H+] in mol m^-3 air
    hplus = jnp.maximum(mass_j[table.ah3op_idx] * table.mwinv[table.ah3op_idx] * 1.0e-6, 0.0)

    # Charge balance [umol m^-3] -> [HSO4-] in mol m^-3 air
    charge = -jnp.sum(jnp.where(j_active, table.charge * mass_j * table.mwinv, 0.0))
    hso4 = jnp.maximum(charge * 1.0e-6 - hplus, 0.0)

    # J-mode particle volume [L m^-3 air] * 1e6 = sum(mass_j / density)
    vol_scaled = jnp.sum(jnp.where(j_active, mass_j / table.density, 0.0))
    has_vol = vol_scaled > _SAFE_EPS
    inv_vol = _safe_div(1.0e6, vol_scaled, has_vol)  # [m^3 air / L particle]
    inv_vol2 = inv_vol * inv_vol

    # Nucleophile concentrations [mol m^-3 air]
    nuc_h2o = mass_j[table.ah2o_idx] * table.mwinv[table.ah2o_idx] * 1.0e-6
    nuc_so4_tot = mass_j[table.aso4_idx] * table.mwinv[table.aso4_idx] * 1.0e-6
    nuc_so4 = jnp.maximum(nuc_so4_tot - hso4, 0.0)
    nuc_no3 = mass_j[table.ano3_idx] * table.mwinv[table.ano3_idx] * 1.0e-6

    # 6 acid-nucleophile pairs (ACID_NUC_PAIRS_AE)
    k_tet = (
        K_H_WATER * nuc_h2o * hplus
        + K_H_NUC * nuc_no3 * hplus
        + K_HSO4_WATER * nuc_h2o * hso4
        + K_HSO4_NUC * nuc_no3 * hso4
    ) * inv_vol2
    k_os = (K_H_SO4 * nuc_so4 * hplus + K_HSO4_NUC * nuc_so4 * hso4) * inv_vol2
    k_particle = k_tet + k_os

    # Diffuso-reactive parameter q = r * sqrt(k_particle / D_a)
    has_k = k_particle > _SAFE_EPS
    k_safe = jnp.where(has_k, k_particle, 1.0)
    q = jnp.where(has_k, radius_j * jnp.sqrt(k_safe / IEPOX_DA), 0.0)
    qc_m1 = _q_coth_minus_one(q)

    # Match Fortran `If (q / Tanh(q) .Gt. 1.0d0)` (true when qc_m1 exceeds float64 eps ~ 1e-16)
    active = has_vol & has_k & ((1.0 + qc_m1) > 1.0)
    safe_qc_m1 = jnp.where(active, qc_m1, 1.0)

    nu = CFACTOR_IEPOX * jnp.sqrt(temp)
    denom = IEPOX_INV_ALPHA + (nu * radius_j) / (
        4.0 * HLC_IEPOX_A * RGAS_LATM * temp * IEPOX_DA * safe_qc_m1
    )
    gamma_iepox = jnp.where(active, 1.0 / denom, 0.0)
    f_tet = _safe_div(k_tet, k_particle, active)
    f_os = _safe_div(k_os, k_particle, active)
    return gamma_iepox, f_tet, f_os


def _so2_gamma_single(
    radius: jax.Array,
    alpha: float,
    cbar: jax.Array,
    hlc: jax.Array,
    temp: jax.Array,
    k_chem: jax.Array,
) -> jax.Array:
    """Uptake coefficient for aqueous SO2/HMS chemistry (CMAQ ``SO2_GAMMA``)."""
    has_k = k_chem > _SAFE_EPS
    k_safe = jnp.where(has_k, k_chem, 1.0)
    length = jnp.sqrt(_DA_AQ / k_safe)  # reacto-diffusive length scale [m]
    x = radius / length  # dimensionless

    fr = _coth_minus_inv(x)  # coth(x) - 1/x
    active = has_k & (fr > _SAFE_EPS)
    safe_fr = jnp.where(active, fr, 1.0)
    safe_hlc = jnp.where(active, jnp.maximum(hlc, SMALL), 1.0)

    term1 = 1.0 / alpha
    term2 = cbar / (4.0 * safe_hlc * RGAS_LATM * temp * jnp.sqrt(_DA_AQ * k_safe) * safe_fr)
    gamma_val = jnp.where(active, 1.0 / (term1 + term2), SMALL)
    return jnp.maximum(gamma_val, SMALL)


def _calc_so2_gammas(
    table: AeroTable,
    mass_clean: jax.Array,
    radius: jax.Array,
    temp: jax.Array,
    pres_pa: jax.Array,
    gas: HetGasConc,
    cbar_map: dict[str, jax.Array],
    inv_diff_map: dict[str, jax.Array],
    dark: jax.Array,
    active_so2: jax.Array,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    """Compute uptake coefficients and mass-transfer rates for heterogeneous SO2/HMS chemistry.

    Ports ``CALCSO2GAMMAS`` (``AEROSOL_CHEMISTRY.F`` L3145-3886) with CMAQ v6.0
    defaults (``TVOL = 3``, ``IONEFF = 1``, ``FEMNprec = 1``, ``HMSlo = 0``).

    Args:
        table: Static ``AeroTable``.
        mass_clean: Masked aerosol mass, shape ``(n_aerospc, 3)`` ``[ug m^-3]``.
        radius: Accumulation-mode effective wet radius ``[m]``, shape ``()``.
        temp: Air temperature ``[K]``, shape ``()``.
        pres_pa: Air pressure ``[Pa]``, shape ``()``.
        gas: Gas-phase mixing ratios ``HetGasConc`` ``[ppmV]``.
        cbar_map: Mean molecular speeds ``[m s^-1]`` keyed by species name.
        inv_diff_map: Reciprocal gas diffusivities ``[s m^-2]`` keyed by species name.
        dark: Boolean night flag (``not lsunlight``), shape ``()``.
        active_so2: Boolean mask ``(so2 > 0) & (alw >= 0.1) & (airrh >= 0.5)``, shape ``()``.

    Returns:
        Tuple ``(gammas, j_rates)`` mapping oxidant keys to scalar ``jax.Array``s.
    """
    mass_j = mass_clean[:, 1]
    j_active = table.wet_mass_mask[:, 1]

    pa2atm_ppm = (pres_pa / STDATMPA) * 1.0e-6
    so2_atm = jnp.maximum(gas.so2, 0.0) * pa2atm_ppm

    tfac = (298.0 - temp) / (298.0 * temp)
    tfac297 = (297.0 - temp) / (297.0 * temp)

    # TVOL = 3: total J-mode particle volume [L m^-3 air]
    volume = jnp.sum(jnp.where(j_active, (mass_j / table.density) * 1.0e-6, 0.0))
    has_vol = volume > _SAFE_EPS
    inv_volume = _safe_div(1.0, volume, has_vol)

    ah2o_j = mass_j[table.ah2o_idx]
    aorgh2o_j = mass_j[table.aorgh2o_idx] if table.aorgh2o_idx >= 0 else jnp.asarray(0.0, dtype=jnp.float64)
    totwater = ah2o_j + aorgh2o_j

    mw_h2o = table.mw[table.ah2o_idx]
    mw_h3op = table.mw[table.ah3op_idx]
    wconc = totwater * inv_volume / (mw_h2o * 1.0e6)  # [M]

    h2ow = 1.8e-16 * jnp.exp(-6.8e3 * tfac)

    # Guard totwater and hplus strictly positive for log10 / division AD safety
    ah3op_j = mass_j[table.ah3op_idx]
    has_h = (ah3op_j > _SAFE_EPS) & (totwater > _SAFE_EPS) & has_vol
    safe_totwater = jnp.where(totwater > _SAFE_EPS, totwater, 1.0)
    hplus_molal = jnp.where(has_h, ah3op_j * 1.0e3 / (safe_totwater * mw_h3op), 1.0e-7)
    hplus = jnp.where(has_h, ah3op_j * inv_volume / (mw_h3op * 1.0e6), 1.0e-7)
    safe_hplus = jnp.maximum(hplus, SMALL)
    ohminus = (h2ow / safe_hplus) * wconc
    safe_ohminus = jnp.maximum(ohminus, SMALL)
    ph = -jnp.log10(jnp.maximum(hplus_molal, SMALL))

    # Fe and Mn in J-mode [M]
    afe_m = mass_j[table.afe_idx] * inv_volume / (table.mw[table.afe_idx] * 1.0e6)
    amn_m = mass_j[table.amn_idx] * inv_volume / (table.mw[table.amn_idx] * 1.0e6)
    fe_iii = jnp.where(dark, 0.9, 0.1)
    fe_ox = jnp.minimum(fe_iii * 0.1 * afe_m, 6.0e-38 / (safe_ohminus**3))
    mn_ox = jnp.minimum(1.0 * 0.5 * amn_m, 1.6e-13 / (safe_ohminus**2))

    # Total sulfate -> SO4^2- and HSO4- [M]
    ts6 = mass_j[table.aso4_idx] * inv_volume / (table.mw[table.aso4_idx] * 1.0e6)
    k2_so4 = 1.02e-2 * jnp.exp(2.72e3 * tfac)
    so42m = ts6 / (1.0 + safe_hplus / k2_so4)
    hso4m = ts6 - so42m

    # Ionic strength [M]
    def _molar(idx: int) -> jax.Array:
        return mass_j[idx] * table.mwinv[idx] * inv_volume * 1.0e-6

    ionic = (
        0.5 * safe_hplus
        + 0.5 * _molar(table.ana_idx)
        + 0.5 * _molar(table.ak_idx)
        + 0.5 * _molar(table.amg_idx) * 4.0
        + 0.5 * _molar(table.anh4_idx)
        + 0.5 * _molar(table.ano3_idx)
        + 0.5 * _molar(table.acl_idx)
        + 0.5 * _molar(table.aca_idx) * 4.0
        + 0.5 * ohminus
        + 0.5 * fe_ox * 9.0
        + 0.5 * mn_ox * 4.0
        + 0.5 * so42m * 4.0
        + 0.5 * hso4m
    )
    ionic_pos = jnp.maximum(ionic, 0.0)
    ionic_fe = jnp.minimum(ionic_pos, 2.0)
    ionic_1 = jnp.minimum(ionic_pos, 5.0)
    ionic_2 = jnp.minimum(ionic_pos, 6.0)
    ionic_3 = jnp.minimum(ionic_pos, 1.2)
    ionic_4 = jnp.minimum(ionic_pos, 1.14)

    # Safe sqrt for ionic strength terms (d/dx sqrt(0) = inf otherwise)
    def _safe_sqrt(v: jax.Array) -> jax.Array:
        pos = v > _SAFE_EPS
        return jnp.where(pos, jnp.sqrt(jnp.where(pos, v, 1.0)), 0.0)

    sqrt_ionic_fe = _safe_sqrt(ionic_fe)
    sqrt_ionic_1 = _safe_sqrt(ionic_1)
    sqrt_ionic_2 = _safe_sqrt(ionic_2)

    # Henry's Law coefficients [M atm^-1]
    h_so2 = _hlconst(temp, *_HLC_SO2)
    h_h2o2 = _hlconst(temp, *_HLC_H2O2)
    h_o3 = _hlconst(temp, *_HLC_O3)
    h_no2 = _hlconst(temp, *_HLC_NO2)
    h_mepx = _hlconst(temp, *_HLC_MHYDPOX)
    h_pacd = _hlconst(temp, *_HLC_PEROXYACET)
    h_hcho_raw = _hlconst(temp, *_HLC_HCHO)
    khyd_hcho = 1.8e-1 * jnp.exp(4.03e3 * tfac) / 5.1e-3 * wconc
    h_hcho = h_hcho_raw / (1.0 + khyd_hcho)
    h_hno4 = _hlconst(temp, *_HLC_HNO4)
    h_oh = _hlconst(temp, *_HLC_OH)

    # S(IV) equilibrium + IONEFF=1 ionic strength corrections
    akeq1 = 1.3e-2 * jnp.exp(1.96e3 * tfac) / 55.5 * wconc
    akeq2 = 6.6e-8 * jnp.exp(1.50e3 * tfac)

    h_so2 = h_so2 * (10.0 ** ((22.3 / temp - 0.0997) * ionic_2))
    h_h2o2 = h_h2o2 * (1.0 - 1.414e-3 * ionic_1 * ionic_1 + 1.21e-1 * ionic_1)
    akeq1 = akeq1 * (10.0 ** (0.50 * sqrt_ionic_2 - 0.31 * ionic_2))
    akeq2 = akeq2 * (10.0 ** (1.052 * sqrt_ionic_2 - 0.36 * ionic_2))

    h_so2_eff = h_so2 * (1.0 + akeq1 / safe_hplus + akeq1 * akeq2 / (safe_hplus * safe_hplus))
    h2so3 = so2_atm * h_so2
    hso3 = so2_atm * h_so2 * akeq1 / safe_hplus
    so3 = so2_atm * h_so2 * akeq1 * akeq2 / (safe_hplus * safe_hplus)
    siv = h2so3 + hso3 + so3

    has_siv = siv > _SAFE_EPS
    fsiv1 = _safe_div(h2so3, siv, has_siv)
    fsiv2 = _safe_div(hso3, siv, has_siv)
    fsiv3 = _safe_div(so3, siv, has_siv)

    # Aqueous oxidant concentrations [M]
    h2o2_aq = h_h2o2 * jnp.maximum(gas.h2o2, 0.0) * pa2atm_ppm
    o3_aq = h_o3 * jnp.maximum(gas.o3, 0.0) * pa2atm_ppm
    no2_aq = h_no2 * jnp.maximum(gas.no2, 0.0) * pa2atm_ppm
    mepx_aq = h_mepx * jnp.maximum(gas.mepx, 0.0) * pa2atm_ppm
    pacd_aq = h_pacd * jnp.maximum(gas.pacd, 0.0) * pa2atm_ppm
    hcho_aq = h_hcho * jnp.maximum(gas.form, 0.0) * pa2atm_ppm
    hno4_aq = h_hno4 * jnp.maximum(gas.pna, 0.0) * pa2atm_ppm

    # Mass transfer rates J_i = aq_conc / (r^2/(3*D_g) + 4*r/(3*alpha*cbar))
    r2_3 = (radius * radius) / 3.0

    def _mt_rate(key: str, alpha: float, aq_conc: jax.Array) -> jax.Array:
        return aq_conc / (r2_3 * inv_diff_map[key] + 4.0 * radius / (3.0 * alpha * cbar_map[key]))

    j_so2 = _mt_rate("SO2", _ALPHA_SO2, siv)
    j_h2o2 = _mt_rate("H2O2", _ALPHA_H2O2, h2o2_aq)
    j_o3 = _mt_rate("O3", _ALPHA_O3, o3_aq)
    j_no2 = _mt_rate("NO2", _ALPHA_NO2, no2_aq)
    j_mepx = _mt_rate("MEPX", _ALPHA_MEPX, mepx_aq)
    j_pacd = _mt_rate("PACD", _ALPHA_PACD, pacd_aq)
    j_hcho = _mt_rate("HCHO", _ALPHA_HCHO, hcho_aq)
    j_hno4 = _mt_rate("HNO4", _ALPHA_HNO4, hno4_aq)

    t298_m1 = (298.0 / temp) - 1.0

    # 1. H2O2 + S(IV)
    k1_h2o2 = 7.45e7 * jnp.exp(-15.96 * t298_m1)
    so2_lim_h2o2 = j_so2 < j_h2o2
    k_chem_h2o2 = jnp.where(
        so2_lim_h2o2,
        k1_h2o2 * h2o2_aq * fsiv2 * safe_hplus / (1.0 + 13.0 * safe_hplus),
        k1_h2o2 * hso3 * safe_hplus / (1.0 + 13.0 * safe_hplus),
    )
    k_chem_h2o2 = k_chem_h2o2 * (
        10.0 ** (0.36 * ionic_1 - (1.018 * sqrt_ionic_1) / (1.0 + 0.17 * sqrt_ionic_1))
    )

    # 2. O3 + S(IV)
    k1_o3 = 2.4e4
    k2_o3 = 3.7e5 * jnp.exp(-18.56 * t298_m1)
    k3_o3 = 1.5e9 * jnp.exp(-17.72 * t298_m1)
    so2_lim_o3 = j_so2 < j_o3
    k_chem_o3 = jnp.where(
        so2_lim_o3,
        o3_aq * (k1_o3 * fsiv1 + k2_o3 * fsiv2 + k3_o3 * fsiv3),
        k1_o3 * h2so3 + k2_o3 * hso3 + k3_o3 * so3,
    ) * (1.0 + 1.94 * ionic_3)

    # 3. MEPX + S(IV)
    k1_mepx = 1.97e7 * jnp.exp(-12.75 * t298_m1)
    so2_lim_mepx = j_so2 < j_mepx
    k_chem_mepx = jnp.where(
        so2_lim_mepx,
        mepx_aq * k1_mepx * fsiv2 * safe_hplus,
        k1_mepx * safe_hplus * hso3,
    )

    # 4. PACD + S(IV)
    k1_pacd = 3.60e7 * jnp.exp(-13.42 * t298_m1)
    so2_lim_pacd = j_so2 < j_pacd
    k_chem_pacd = jnp.where(
        so2_lim_pacd,
        pacd_aq * fsiv2 * (k1_pacd * safe_hplus + 700.0),
        (k1_pacd * safe_hplus + 700.0) * hso3,
    )

    # 5. TMI-catalyzed SO2 + O2 (average of 2 expressions)
    ts6_pos = ts6 > _SAFE_EPS
    ts6_pow = jnp.where(ts6_pos, jnp.where(ts6_pos, ts6, 1.0) ** 0.67, 0.0)
    ion_inhib = 10.0 ** (-4.07 * sqrt_ionic_fe / (1.0 + sqrt_ionic_fe))
    k_chem_so2_1 = (
        (750.0 * mn_ox + 2600.0 * fe_ox + 1.0e10 * mn_ox * fe_ox)
        / (1.0 + 75.0 * ts6_pow)
        * ion_inhib
    )
    k6_tmi = (
        jnp.where(
            ph <= 4.2,
            3.72e7 * jnp.exp(-8431.6 * tfac297) * (safe_hplus ** (-0.74)),
            2.51e13 * jnp.exp(-8431.6 * tfac297) * (safe_hplus**0.67),
        )
        * ion_inhib
    )
    k_chem_so2 = 0.5 * (k_chem_so2_1 + k6_tmi * mn_ox * fe_ox)

    # 6. NO2 + S(IV) (average of 3 rates)
    klow_no2 = jnp.where(
        ph < 5.0,
        1.4e5,
        jnp.where(ph > 5.8, 2.0e6, 1.4e5 + (2.0e6 - 1.4e5) * (ph - 5.0) / 0.8),
    )
    khigh_no2 = jnp.where(
        ph < 5.3,
        1.24e7,
        jnp.where(ph > 8.7, 1.67e7, 1.24e7 + (1.67e7 - 1.24e7) * (ph - 5.3) / 3.4),
    )
    k_ion_no2 = 10.0 ** ((3.1 * ionic_4 / (ionic_4 + 0.2)) + 6.1)
    k1_no2 = (klow_no2 + khigh_no2 + k_ion_no2) / 3.0
    so2_lim_no2 = j_so2 < j_no2
    k_chem_no2 = jnp.where(so2_lim_no2, k1_no2 * no2_aq, k1_no2 * siv)

    # 7. HMS + OH
    if table.ahms_idx >= 0:
        ahms_m = mass_j[table.ahms_idx] * inv_volume / (table.mw[table.ahms_idx] * 1.0e6)
        k_chem_oh = 3.0e8 * ahms_m
    else:
        k_chem_oh = jnp.asarray(0.0, dtype=jnp.float64)

    # 8. HCHO + S(IV) -> HMS (HMSlo = 0)
    k1_hcho = 7.90e2 * jnp.exp(-2.90e3 * tfac)
    k2_hcho = 2.50e7 * jnp.exp(-2.45e3 * tfac)
    so2_lim_hcho = j_so2 < j_hcho
    k_chem_hcho = jnp.where(
        so2_lim_hcho,
        hcho_aq * (fsiv2 * k1_hcho + fsiv3 * k2_hcho),
        k1_hcho * hso3 + k2_hcho * so3,
    )

    # 9. HNO4 + S(IV)
    so2_lim_hno4 = j_so2 < j_hno4
    k_chem_hno4 = jnp.where(so2_lim_hno4, 3.3e5 * fsiv2 * hno4_aq, 3.3e5 * hso3)

    # Helper choosing SO2-limited vs oxidant-limited gamma
    def _pair_gamma(
        so2_lim: jax.Array,
        ox_alpha: float,
        ox_key: str,
        ox_hlc: jax.Array,
        k_chem: jax.Array,
    ) -> jax.Array:
        g_so2 = _so2_gamma_single(radius, _ALPHA_SO2, cbar_map["SO2"], h_so2_eff, temp, k_chem)
        g_ox = _so2_gamma_single(radius, ox_alpha, cbar_map[ox_key], ox_hlc, temp, k_chem)
        g = jnp.where(so2_lim, g_so2, g_ox)
        return jnp.where(active_so2, g, SMALL)

    gammas = {
        "H2O2": _pair_gamma(so2_lim_h2o2, _ALPHA_H2O2, "H2O2", h_h2o2, k_chem_h2o2),
        "O3": _pair_gamma(so2_lim_o3, _ALPHA_O3, "O3", h_o3, k_chem_o3),
        "MEPX": _pair_gamma(so2_lim_mepx, _ALPHA_MEPX, "MEPX", h_mepx, k_chem_mepx),
        "PACD": _pair_gamma(so2_lim_pacd, _ALPHA_PACD, "PACD", h_pacd, k_chem_pacd),
        "NO2": _pair_gamma(so2_lim_no2, _ALPHA_NO2, "NO2", h_no2, k_chem_no2),
        "TMI": jnp.where(
            active_so2,
            _so2_gamma_single(radius, _ALPHA_SO2, cbar_map["SO2"], h_so2_eff, temp, k_chem_so2),
            SMALL,
        ),
        "HCHO": _pair_gamma(so2_lim_hcho, _ALPHA_HCHO, "HCHO", h_hcho, k_chem_hcho),
        "HNO4": _pair_gamma(so2_lim_hno4, _ALPHA_HNO4, "HNO4", h_hno4, k_chem_hno4),
        "OH": jnp.where(
            active_so2,
            _so2_gamma_single(radius, _ALPHA_OH, cbar_map["OH"], h_oh, temp, k_chem_oh),
            SMALL,
        ),
    }
    j_rates = {
        "SO2": j_so2,
        "H2O2": j_h2o2,
        "O3": j_o3,
        "NO2": j_no2,
        "MEPX": j_mepx,
        "PACD": j_pacd,
        "HCHO": j_hcho,
        "HNO4": j_hno4,
    }
    return gammas, j_rates


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def calc_hetchem_rates(
    aero_table: AeroTable,
    aero_state: AeroState,
    temp: jax.Array | float,
    pres: jax.Array | float,
    h2o: jax.Array | float,
    *,
    het_names: tuple[str, ...] = CB6R5_HETERO_NAMES,
    airdens: jax.Array | float | None = None,
    gas_conc: HetGasConc | None = None,
    j_hno3: jax.Array | float = 0.0,
    lsunlight: jax.Array | bool = True,
    minchk: bool = True,
    marine_mech: bool = False,
    marine_area: jax.Array | float = 0.0,
    return_params: bool = False,
) -> jax.Array | tuple[jax.Array, AeroModalParams]:
    """Compute heterogeneous aerosol reaction rate constants for a single grid cell.

    Matches CMAQ v6.0 ``HETCHEM_RATES`` (``AEROSOL_CHEMISTRY.F``) and returns
    rates in the exact native units (``[ppm^(1 - nreact) min^-1]``) and order
    expected by ``cmaq_jax.rates.calc_rconst(..., het=het)``.

    Args:
        aero_table: Static ``AeroTable`` from ``load_aero_table()``.
        aero_state: Single-cell prognostic ``AeroState``:
            - ``mass``: ``(n_aerospc, 3)`` ``[ug m^-3]``
            - ``num``:  ``(3,)`` ``[# m^-3]``
            - ``srf``:  ``(3,)`` ``[m^2 m^-3]`` (dry surface area ``pi * M2_dry``)
        temp: Air temperature, shape ``()`` ``[K]``.
        pres: Air pressure, shape ``()`` ``[atm]`` (matches ``rates.py``;
            converted internally to ``Pa = pres * 101325.0``).
        h2o: Water vapor mixing ratio, shape ``()`` ``[ppmV]`` (matches ``rates.py``).
        het_names: Ordered tuple of CMAQ ``HETERO_*`` rate labels to return
            (defaults to ``CB6R5_HETERO_NAMES``, length 28, matching ``mech.hetero``).
        airdens: Optional dry/moist air density, shape ``()`` ``[kg m^-3]``.
            When provided, ``ppm_factor = 1e-3 * MWAIR / airdens`` (matching CMAQ
            ``HETCHEM_RATES(..., DENS=dens)``); when ``None``, uses the ideal-gas
            fallback ``UGM3_CONV_FAC * temp / pres_pa``.
        gas_conc: Optional ``HetGasConc`` ``[ppmV]`` required for heterogeneous
            SO2/HMS reactions (``HETERO_SO2*``, ``HETERO_HMSP``, ``HETERO_HNO4``,
            ``HETERO_HMSL1``). Defaults to zeros when omitted.
        j_hno3: Gas-phase HNO3 photolysis frequency ``[min^-1]``, shape ``()``,
            used for particulate nitrate photolysis (``HETERO_ANO3``).
        lsunlight: Daytime flag (``cos_sza > 0``), shape ``()`` ``[bool]``.
            Controls ``HETERO_ANO3`` and day/night Fe(III) partitioning in
            TMI-catalyzed SO2 oxidation.
        minchk: If ``True`` (default, matching CMAQ ``HETCHEM_EXTRACT_AERO``),
            apply ``conmin`` floors when extracting aerosol concentrations.
        return_params: If ``True``, return ``(het, modal_params)`` where
            ``modal_params`` is the diagnosed wet ``AeroModalParams``.

    Returns:
        ``het`` of shape ``(len(het_names),)`` ``[ppm^(1 - nreact) min^-1]``
        (or ``(het, modal_params)`` when ``return_params=True``).
    """
    t = jnp.asarray(temp, dtype=jnp.float64)
    p_atm = jnp.asarray(pres, dtype=jnp.float64)
    p_pa = p_atm * STDATMPA
    h2o_ppm = jnp.maximum(jnp.asarray(h2o, dtype=jnp.float64), 0.0)
    sun = jnp.asarray(lsunlight, dtype=jnp.bool_)
    dark = ~sun
    jhno3 = jnp.asarray(j_hno3, dtype=jnp.float64)

    if gas_conc is None:
        gas = HetGasConc.zeros()
    else:
        gas = HetGasConc(
            so2=jnp.asarray(gas_conc.so2, dtype=jnp.float64),
            no2=jnp.asarray(gas_conc.no2, dtype=jnp.float64),
            oh=jnp.asarray(gas_conc.oh, dtype=jnp.float64),
            h2o2=jnp.asarray(gas_conc.h2o2, dtype=jnp.float64),
            form=jnp.asarray(gas_conc.form, dtype=jnp.float64),
            pna=jnp.asarray(gas_conc.pna, dtype=jnp.float64),
            o3=jnp.asarray(gas_conc.o3, dtype=jnp.float64),
            mepx=jnp.asarray(gas_conc.mepx, dtype=jnp.float64),
            pacd=jnp.asarray(gas_conc.pacd, dtype=jnp.float64),
        )

    # 1. Extract sanitized aerosol mass and diagnose wet modal parameters (GETPAR)
    mass_clean = sanitize_aero_mass(aero_table, aero_state.mass, minchk=minchk)
    params = getpar(aero_table, aero_state, wet=True, fixed_sg=False, minchk=minchk)

    wet_m2 = params.m2  # (3,) [m^2 m^-3]
    wet_m3 = params.m3  # (3,) [m^3 m^-3]
    de_wet = params.de_wet  # (3,) [m]
    radius_i = 0.5 * de_wet[0]
    radius_j = 0.5 * de_wet[1]

    # 2. Relative humidity & molecular kinetic factors
    h2o_frac = h2o_ppm * 1.0e-6
    h2ovp = p_pa * h2o_frac / (1.0 + h2o_frac)  # exact equivalent of P * qv / (eps + qv)
    airrh = jnp.clip(h2ovp * _inv_esatl(t), 0.005, 0.99)

    sqrt_t = jnp.sqrt(t)
    cbar_coeff = jnp.sqrt(CFACTOR * t)
    adjust_diff = ((t / STDTEMP) ** 1.75) * (STDATMPA / p_pa)

    if airdens is not None:
        ppm_factor = 1.0e-3 * MWAIR / jnp.asarray(airdens, dtype=jnp.float64)
    else:
        ppm_factor = UGM3_CONV_FAC * (t / p_pa)

    rfactor = 60.0 * COEF1_HET * (p_pa / t)

    # Molecular speeds [m s^-1]
    cbar_n2o5 = cbar_coeff * INV_SQRT_MWN2O5
    cbar_no3 = CFACTOR_NO3 * sqrt_t
    cbar_gly = CFACTOR_GLY * sqrt_t
    cbar_mgly = CFACTOR_MGLY * sqrt_t
    cbar_ho2 = CFACTOR_HO2 * sqrt_t
    cbar_iepox = CFACTOR_IEPOX * sqrt_t
    cbar_clno3 = cbar_coeff * INV_SQRT_MWCLNO3

    cbar_map = {
        "NO2": cbar_coeff * INV_SQRT_MWNO2,
        "H2O2": cbar_coeff * INV_SQRT_MWH2O2,
        "O3": cbar_coeff * INV_SQRT_MWO3,
        "SO2": cbar_coeff * INV_SQRT_MWSO2,
        "MEPX": cbar_coeff * INV_SQRT_MWMEPX,
        "PACD": cbar_coeff * INV_SQRT_MWPACD,
        "HCHO": cbar_coeff * INV_SQRT_MWHCHO,
        "HNO4": cbar_coeff * INV_SQRT_MWHNO4,
        "OH": cbar_coeff * INV_SQRT_MWOH,
    }

    # Reciprocal diffusivities [s m^-2]
    inv_diff_n2o5 = 1.0 / (STD_DIFF_N2O5 * adjust_diff)
    inv_diff_clno3 = 1.0 / (STD_DIFF_CLNO3 * adjust_diff)
    inv_diff_map = {
        "NO2": 1.0 / (STD_DIFF_NO2 * adjust_diff),
        "H2O2": 1.0 / (STD_DIFF_H2O2 * adjust_diff),
        "O3": 1.0 / (STD_DIFF_O3 * adjust_diff),
        "SO2": 1.0 / (STD_DIFF_SO2 * adjust_diff),
        "MEPX": 1.0 / (STD_DIFF_MEPX * adjust_diff),
        "PACD": 1.0 / (STD_DIFF_PACD * adjust_diff),
        "HCHO": 1.0 / (STD_DIFF_HCHO * adjust_diff),
        "HNO4": 1.0 / (STD_DIFF_HNO4 * adjust_diff),
        "OH": 1.0 / (STD_DIFF_OH * adjust_diff),
    }

    # 3. N2O5 gamma, Fuchs-Sutugin uptake rates, and ClNO2 yields
    aso4_m = mass_clean[aero_table.aso4_idx]  # (3,)
    ano3_m = mass_clean[aero_table.ano3_idx]
    anh4_m = mass_clean[aero_table.anh4_idx]
    acl_m = mass_clean[aero_table.acl_idx]
    ah2o_m = mass_clean[aero_table.ah2o_idx]

    gamma_n2o5_ij = n2o5_gamma_fine(
        t,
        airrh,
        aso4_m[0] + aso4_m[1],
        ano3_m[0] + ano3_m[1],
        anh4_m[0] + anh4_m[1],
        aero_table.mw[aero_table.aso4_idx],
        aero_table.mw[aero_table.ano3_idx],
        aero_table.mw[aero_table.anh4_idx],
    )
    gamma_n2o5_k = n2o5_gamma_coarse(
        ah2o_m[2],
        acl_m[2],
        ano3_m[2],
        wet_m3[2],
        aero_table.mw[aero_table.ah2o_idx],
        aero_table.mw[aero_table.acl_idx],
        aero_table.mw[aero_table.ano3_idx],
    )
    gamma_n2o5 = jnp.stack([gamma_n2o5_ij, gamma_n2o5_ij, gamma_n2o5_k])

    kn2o5 = (
        cbar_n2o5
        * PI
        * gamma_n2o5
        * wet_m2
        / (4.0 + 0.5 * de_wet * gamma_n2o5 * cbar_n2o5 * inv_diff_n2o5)
    )  # (3,) [s^-1]

    kno3 = (
        GAMMA_NO3
        * wet_m2
        / (4.0 + 0.5 * de_wet * GAMMA_NO3 * cbar_no3 * inv_diff_n2o5)
        * cbar_no3
        * PI
    )
    kgly = (
        GAMMA_GLY
        * wet_m2
        / (4.0 + 0.5 * de_wet * GAMMA_GLY * cbar_gly * inv_diff_n2o5)
        * cbar_gly
        * PI
    )
    kmgly = (
        0.09
        * GAMMA_GLY
        * wet_m2
        / (4.0 + 0.5 * de_wet * 0.09 * GAMMA_GLY * cbar_mgly * inv_diff_n2o5)
        * cbar_mgly
        * PI
    )
    kho2 = (
        GAMMA_HO2
        * wet_m2
        / (4.0 + 0.5 * de_wet * GAMMA_HO2 * cbar_ho2 * inv_diff_n2o5)
        * cbar_ho2
        * PI
    )

    mw_cl = aero_table.mw[aero_table.acl_idx]
    mw_h2o = aero_table.mw[aero_table.ah2o_idx]
    yield_mode = _yield_clno2(ah2o_m, acl_m, mw_cl, mw_h2o)  # (3,)
    yield_ij = _yield_clno2(ah2o_m[0] + ah2o_m[1], acl_m[0] + acl_m[1], mw_cl, mw_h2o)

    cl_ppm = ppm_factor * acl_m * aero_table.mwinv[aero_table.acl_idx]  # (3,) [ppm]
    fe_ppm = ppm_factor * mass_clean[aero_table.afe_idx] * aero_table.mwinv[aero_table.afe_idx]
    mn_ppm = ppm_factor * mass_clean[aero_table.amn_idx] * aero_table.mwinv[aero_table.amn_idx]
    if aero_table.ahms_idx >= 0:
        hms_ppm_j = (
            ppm_factor
            * mass_clean[aero_table.ahms_idx, 1]
            * aero_table.mwinv[aero_table.ahms_idx]
        )
    else:
        hms_ppm_j = jnp.asarray(0.0, dtype=jnp.float64)

    # 4. NO2 surface uptake (Vogel et al. 2003)
    totsurfa = (wet_m2[0] + wet_m2[1]) * PI
    kno2 = jnp.maximum(0.0, 1.0e-4 * totsurfa)

    # 5. ClNO3 uptake on Aitken and Accumulation aerosol water & marine sea-salt Cl-
    clno3_rxn_time = 4.0 * INV_GAMMA_CLNO3_H2O / cbar_clno3
    k_cln3_wai = 60.0 * wet_m2[0] * PI / (radius_i * inv_diff_clno3 + clno3_rxn_time)
    k_cln3_waj = 60.0 * wet_m2[1] * PI / (radius_j * inv_diff_clno3 + clno3_rxn_time)
    # HETERO_CLN3_ACLJ (AEROSOL_CHEMISTRY.F L1315-1335, L1360, L1863-1868):
    # Active only in marine halogen mechanisms (MARINE_MECH=.TRUE., e.g. CRACMM3M/CB6R5M)
    # over ocean/surf-zone cells (marine_area > 0); identically 0.0 in non-marine CRACMM3.
    if marine_mech:
        m_area = jnp.asarray(marine_area, dtype=jnp.float64)
        exp_lnsg_j = jnp.exp(0.5 * params.lnsg[1] * params.lnsg[1])
        if aero_table.aseast_idx >= 0:
            ssalt_vol = 1.0e-9 * mass_clean[aero_table.aseast_idx, 1] / aero_table.density[aero_table.aseast_idx]
        else:
            ssalt_vol = 1.0e-9 * (
                mass_clean[aero_table.ana_idx, 1] / aero_table.density[aero_table.ana_idx]
                + mass_clean[aero_table.acl_idx, 1] / aero_table.density[aero_table.acl_idx]
                + mass_clean[aero_table.amg_idx, 1] / aero_table.density[aero_table.amg_idx]
                + mass_clean[aero_table.ak_idx, 1] / aero_table.density[aero_table.ak_idx]
                + mass_clean[aero_table.aca_idx, 1] / aero_table.density[aero_table.aca_idx]
                + 0.2514 * mass_clean[aero_table.ana_idx, 1] / aero_table.density[aero_table.aso4_idx]
            )
        ssalt_surfa = jnp.where(
            m_area > 0.0,
            (3.0 * ssalt_vol / jnp.maximum(radius_j, 1.0e-30)) * exp_lnsg_j,
            0.0,
        )
        clno3_cl_rxn_time = 4.0 * INV_GAMMA_CLNO3_ACL / cbar_clno3
        k_cln3_aclj = _safe_div(
            60.0 * ssalt_surfa * PI / (radius_j * inv_diff_clno3 + clno3_cl_rxn_time),
            cl_ppm[1],
            cl_ppm[1] > MIN_VALUE_MARINE,
        )
    else:
        k_cln3_aclj = jnp.asarray(0.0, dtype=jnp.float64)

    # 6. NTR2 organic nitrate hydrolysis
    con_toa = jnp.sum(
        jnp.where(aero_table.om_mask[:, None], mass_clean[:, :2], 0.0)
    )
    has_toa = con_toa >= MIN_TOA
    safe_toa = jnp.where(has_toa, con_toa, 1.0)
    f_part_ntr2 = jnp.where(
        has_toa,
        ON_ALPHA1 / (1.0 + ON_CSTAR1 / safe_toa) + ON_ALPHA2 / (1.0 + ON_CSTAR2 / safe_toa),
        0.0,
    )
    rh_ntr2_fac = jnp.clip(5.0 * airrh - 1.0, 0.0, 1.0)
    k_ntr2 = f_part_ntr2 * KHON * rh_ntr2_fac

    # 7. POA aging (PNCOM_LOSS) — guarded when APOC/APNCOM are absent (CRACMM2/3)
    if aero_table.apoc_idx >= 0 and aero_table.apncom_idx >= 0:
        k_pncomli = rfactor * _pncom_loss(
            mass_clean[aero_table.apoc_idx, 0], mass_clean[aero_table.apncom_idx, 0]
        )
        k_pncomlj = rfactor * _pncom_loss(
            mass_clean[aero_table.apoc_idx, 1], mass_clean[aero_table.apncom_idx, 1]
        )
    else:
        k_pncomli = jnp.asarray(0.0, dtype=jnp.float64)
        k_pncomlj = jnp.asarray(0.0, dtype=jnp.float64)

    # 8. IEPOX uptake & branching
    gamma_iepox, f_tetrol, f_os = _calc_isop_gammas(aero_table, mass_clean, radius_j, t)
    iepox_active = gamma_iepox > 1.0e-72
    safe_g_iepox = jnp.where(iepox_active, gamma_iepox, 1.0)
    k_iepox_s = jnp.where(
        iepox_active,
        wet_m2[1] * PI / (radius_j * inv_diff_n2o5 + 4.0 / (cbar_iepox * safe_g_iepox)),
        0.0,
    )
    aso4j_ppm = jnp.where(
        iepox_active,
        ppm_factor * aso4_m[1] * aero_table.mwinv[aero_table.aso4_idx],
        0.0,
    )
    k_iepox = 60.0 * k_iepox_s
    k_tetrol = 60.0 * AQUEOUS_FREQUENCY * f_tetrol
    k_iepoxos = _safe_div(60.0 * AQUEOUS_FREQUENCY * f_os, aso4j_ppm, aso4j_ppm > _SAFE_EPS)

    # 9. Particulate nitrate photolysis (HETERO_ANO3)
    ano3_mol = (ano3_m[0] + ano3_m[1]) * aero_table.mwinv[aero_table.ano3_idx]
    if aero_table.aseast_idx >= 0:
        aseast_mol = (
            mass_clean[aero_table.aseast_idx, 1] * aero_table.mwinv[aero_table.aseast_idx]
        )
    else:
        aseast_mol = jnp.asarray(0.0, dtype=jnp.float64)
    denom_ano3 = aseast_mol + ano3_mol
    fac_hno3 = jnp.maximum(10.0, _safe_div(100.0 * aseast_mol, denom_ano3, denom_ano3 > _SAFE_EPS))
    k_ano3 = jnp.where(dark, 0.0, jhno3 * fac_hno3)

    # 10. Heterogeneous SO2/HMS chemistry in ALW
    alw_j = ah2o_m[1]
    alw_rh_ok = (alw_j >= 0.1) & (airrh >= 0.5)
    active_so2 = (gas.so2 > SMALL) & alw_rh_ok

    so2_gammas, j_rates = _calc_so2_gammas(
        aero_table,
        mass_clean,
        radius_j,
        t,
        p_pa,
        gas,
        cbar_map,
        inv_diff_map,
        dark,
        active_so2,
    )

    # Matches CMAQ v6.0 aero6/AEROSOL_CHEMISTRY.F (CASE IA_SO2N ... IA_HMSL1): the pseudo-first-order
    # uptake K1 is divided by the non-limiting reactant (SO2 or the oxidant, chosen by J_SO2 < J_OX) to
    # form the bimolecular KHETERO used by the mechanism, and TMI uses K1 / Fe / Mn. CMAQ's only guard
    # is conc > 0, so very large rate constants at tiny concentrations are inherited by design (the
    # product k*[X] stays finite but the reaction is stiff). The `> SMALL` (1e-30) guard here is slightly
    # stricter than CMAQ; solver floors keep concentrations >= ~1e-30 in practice. The SO2/oxidant-limited
    # switch is a discontinuity, so derivatives jump at the crossover.
    def _so2_pair_rate(ox_key: str, ox_conc: jax.Array) -> jax.Array:
        rxn_time = 4.0 / (cbar_map[ox_key] * so2_gammas[ox_key])
        cond = (gas.so2 > SMALL) & (ox_conc > SMALL) & alw_rh_ok
        so2_lim = j_rates["SO2"] < j_rates[ox_key]
        k1_so2 = (
            wet_m2[1]
            * PI
            / (radius_j * inv_diff_map["SO2"] + rxn_time * cbar_map[ox_key] / cbar_map["SO2"])
        )
        k1_ox = wet_m2[1] * PI / (radius_j * inv_diff_map[ox_key] + rxn_time)
        rate_so2_lim = _safe_div(60.0 * k1_so2, ox_conc, cond)
        rate_ox_lim = _safe_div(60.0 * k1_ox, gas.so2, cond)
        return jnp.where(so2_lim, rate_so2_lim, rate_ox_lim)

    k_so2h = _so2_pair_rate("H2O2", gas.h2o2)
    k_so2o = _so2_pair_rate("O3", gas.o3)
    k_so2m = _so2_pair_rate("MEPX", gas.mepx)
    k_so2p = _so2_pair_rate("PACD", gas.pacd)
    k_so2n = _so2_pair_rate("NO2", gas.no2)
    k_hmsp = _so2_pair_rate("HCHO", gas.form)
    k_hno4 = _so2_pair_rate("HNO4", gas.pna)

    tmi_rxn_time = 4.0 / (cbar_map["SO2"] * so2_gammas["TMI"])
    k1_tmi = wet_m2[1] * PI / (radius_j * inv_diff_map["SO2"] + tmi_rxn_time)
    tmi_cond = (fe_ppm[1] > SMALL) & (mn_ppm[1] > SMALL) & alw_rh_ok
    k_so2t = _safe_div(60.0 * k1_tmi, fe_ppm[1] * mn_ppm[1], tmi_cond)

    hms_oh_rxn_time = 4.0 / (cbar_map["OH"] * so2_gammas["OH"])
    k1_hmsl1 = wet_m2[1] * PI / (radius_j * inv_diff_map["OH"] + hms_oh_rxn_time)
    hmsl1_cond = (hms_ppm_j > SMALL) & alw_rh_ok
    k_hmsl1 = _safe_div(60.0 * k1_hmsl1, hms_ppm_j, hmsl1_cond)
    k_hmsl2 = jnp.asarray(0.0, dtype=jnp.float64)

    # Assemble complete dictionary of supported CMAQ heterogeneous rates
    cl_ij_ppm = cl_ppm[0] + cl_ppm[1]
    rate_map: dict[str, jax.Array] = {
        "HETERO_CLN3_WAI": k_cln3_wai,
        "HETERO_CLN3_WAJ": k_cln3_waj,
        "HETERO_CLN3_ACLJ": k_cln3_aclj,
        "HETERO_NTR2": k_ntr2,
        "HETERO_N2O5IJ": 60.0 * (kn2o5[0] + kn2o5[1]),
        "HETERO_N2O5K": 60.0 * kn2o5[2],
        "HETERO_N2O5I": 60.0 * kn2o5[0],
        "HETERO_N2O5J": 60.0 * kn2o5[1],
        "HETERO_N2O5IJY": 60.0 * yield_ij * (kn2o5[0] + kn2o5[1]),
        "HETERO_N2O5KY": 60.0 * yield_mode[2] * kn2o5[2],
        "HETERO_H2NO3PAIJ": 60.0 * AQUEOUS_FREQUENCY * jnp.maximum(1.0 - yield_ij, 0.0),
        "HETERO_H2NO3PAK": 60.0 * AQUEOUS_FREQUENCY * jnp.maximum(1.0 - yield_mode[2], 0.0),
        "HETERO_H2NO3PBIJ": _safe_div(
            60.0 * AQUEOUS_FREQUENCY * yield_ij, cl_ij_ppm, (yield_ij > 0.0) & (cl_ij_ppm > SMALL)
        ),
        "HETERO_H2NO3PBK": _safe_div(
            60.0 * AQUEOUS_FREQUENCY * yield_mode[2],
            cl_ppm[2],
            (yield_mode[2] > 0.0) & (cl_ppm[2] > SMALL),
        ),
        "HETERO_H2NO3PAI": 60.0 * AQUEOUS_FREQUENCY * jnp.maximum(1.0 - yield_mode[0], 0.0),
        "HETERO_H2NO3PBI": _safe_div(
            60.0 * AQUEOUS_FREQUENCY * yield_mode[0],
            cl_ppm[0],
            (yield_mode[0] > 0.0) & (cl_ppm[0] > SMALL),
        ),
        "HETERO_H2NO3PAJ": 60.0 * AQUEOUS_FREQUENCY * jnp.maximum(1.0 - yield_mode[1], 0.0),
        "HETERO_H2NO3PBJ": _safe_div(
            60.0 * AQUEOUS_FREQUENCY * yield_mode[1],
            cl_ppm[1],
            (yield_mode[1] > 0.0) & (cl_ppm[1] > SMALL),
        ),
        "HETERO_NO2": 60.0 * kno2,
        "HETERO_NO3": 60.0 * (kno3[0] + kno3[1]),
        "HETERO_HO2": 60.0 * kho2[1],
        "HETERO_IEPOX": k_iepox,
        "HETERO_IEPOXOS": k_iepoxos,
        "HETERO_TETROL": k_tetrol,
        "HETERO_ISO3NOSJ": k_tetrol,
        "HETERO_ISO3OSJ": k_iepoxos,
        "HETERO_GLY": 60.0 * kgly[1],
        "HETERO_MGLY": 60.0 * kmgly[1],
        "HETERO_PNCOMLI": k_pncomli,
        "HETERO_PNCOMLJ": k_pncomlj,
        "HETERO_ANO3": k_ano3,
        "HETERO_SO2H": k_so2h,
        "HETERO_SO2O": k_so2o,
        "HETERO_SO2M": k_so2m,
        "HETERO_SO2P": k_so2p,
        "HETERO_SO2N": k_so2n,
        "HETERO_SO2T": k_so2t,
        "HETERO_HMSP": k_hmsp,
        "HETERO_HNO4": k_hno4,
        "HETERO_HMSL1": k_hmsl1,
        "HETERO_HMSL2": k_hmsl2,
    }

    missing = [name for name in het_names if name not in rate_map]
    if missing:
        raise NotImplementedError(f"Unsupported heterogeneous reaction label(s): {missing}")

    het = jnp.stack([rate_map[name] for name in het_names])
    if return_params:
        return het, params
    return het


def hetchem_3d_step(
    aero_table: AeroTable,
    aero_state: AeroState,
    temp: jax.Array,
    pres: jax.Array,
    h2o: jax.Array,
    *,
    het_names: tuple[str, ...] = CB6R5_HETERO_NAMES,
    airdens: jax.Array | None = None,
    gas_conc: HetGasConc | None = None,
    j_hno3: jax.Array | None = None,
    lsunlight: jax.Array | None = None,
    minchk: bool = True,
) -> jax.Array:
    """Vectorized 3D heterogeneous rate evaluation over shape ``(nz, ny, nx)``.

    Args:
        aero_table: Static ``AeroTable``.
        aero_state: 3D ``AeroState`` with ``mass: (nz, ny, nx, n_aerospc, 3) [ug m^-3]``,
            ``num: (nz, ny, nx, 3) [# m^-3]``, ``srf: (nz, ny, nx, 3) [m^2 m^-3]``.
        temp: Air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres: Air pressure, shape ``(nz, ny, nx)`` ``[atm]``.
        h2o: Water vapor mixing ratio, shape ``(nz, ny, nx)`` ``[ppmV]``.
        het_names: Ordered tuple of heterogeneous reaction labels (default 28 CB6r5).
        airdens: Optional air density, shape ``(nz, ny, nx)`` ``[kg m^-3]``.
        gas_conc: Optional 3D ``HetGasConc`` with each field of shape ``(nz, ny, nx)`` ``[ppmV]``.
        j_hno3: Optional HNO3 photolysis rate, shape ``(nz, ny, nx)`` ``[min^-1]``.
        lsunlight: Optional daytime flag, shape ``(nz, ny, nx)`` ``[bool]``.
        minchk: Enforce CMAQ ``conmin`` floors (default ``True``).

    Returns:
        Heterogeneous rate constants, shape ``(nz, ny, nx, len(het_names))``
        ``[ppm^(1 - nreact) min^-1]``.
    """
    grid_shape = temp.shape
    if j_hno3 is None:
        j_hno3 = jnp.zeros(grid_shape, dtype=jnp.float64)
    if lsunlight is None:
        lsunlight = jnp.ones(grid_shape, dtype=jnp.bool_)
    if gas_conc is None:
        gas_conc = HetGasConc.zeros(grid_shape)

    def _cell(st, t_c, p_c, w_c, d_c, g_c, j_c, sun_c):
        return calc_hetchem_rates(
            aero_table,
            st,
            t_c,
            p_c,
            w_c,
            het_names=het_names,
            airdens=d_c,
            gas_conc=g_c,
            j_hno3=j_c,
            lsunlight=sun_c,
            minchk=minchk,
        )

    d_axis = None if airdens is None else 0
    fn_x = jax.vmap(_cell, in_axes=(0, 0, 0, 0, d_axis, 0, 0, 0))
    fn_yx = jax.vmap(fn_x, in_axes=(0, 0, 0, 0, d_axis, 0, 0, 0))
    fn_zyx = jax.vmap(fn_yx, in_axes=(0, 0, 0, 0, d_axis, 0, 0, 0))
    return fn_zyx(aero_state, temp, pres, h2o, airdens, gas_conc, j_hno3, lsunlight)
