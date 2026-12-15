"""CMAQ v6.0 Euler Backward Iterative (EBI) gas-phase solver for ``cb6r5_ae7_aq``.

Faithful float64 port of CMAQ v6.0's ``CCTM/src/gas/ebi_cb6r5_ae7_aq/``
(``hrdriver.F``, ``hrsolver.F``, ``hrinit.F``, ``hrg1.F``--``hrg4.F``,
``hrrates.F``, ``hrprodloss.F``). Forward-only (uses ``jax.lax.while_loop``;
not differentiable).

Deviations from Fortran forced by JAX / 3D batching:
  1. ``hrsolver.F`` L412--425 calls ``M3EXIT`` (fatal abort) when step halving
     reaches ``DTC <= DTMIN``. Under ``jax.vmap`` we cannot abort a single cell
     mid-batch, so we set ``failed = True``, preserve the last converged ``YC``,
     and exit the outer loop cleanly; callers inspect ``EBIDiagnostics.failed``.
  2. ``hrdriver.F`` L378--381 casts single-precision ``CGRID`` with
     ``CONCMIN = 1.0E-30`` before promotion to ``REAL(8)``, and L452 casts
     output back to ``REAL(4)``. Because cmaq-jax carries concentrations in
     ``float64``, both entry and exit floors use ``float64(1.0e-30)``
     (``DCONMIN``) without float32 rounding.
  3. ``N_INR_STEPS = 2 ** NBKUPS`` (``hrsolver.F`` L408) is held in ``int64``
     instead of Fortran default 32-bit ``INTEGER`` to avoid overflow if a test
     uses a very large ``chemstep`` requiring >30 halvings.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .ebi_cb6r5_generated import (
    CMAQ_REF_SHA,
    EBI_NAME_TO_JAX_INDEX,
    EBISP_INDICES,
    N_RXNS,
    N_SPEC,
    RTOL_BY_JAX_INDEX,
    hrprodloss,
    hrrates,
)

# Constants from hrdata_mod.F L36-38, hrdriver.F L104, and hrsolver.F L70-74
_NEBITER: int = 1000
_DELTAT: float = 2.5
_DELT_SEC: int = int(_DELTAT * 60.0 + 0.1)  # 150 s (hrdriver.F L299)
_DTMIN: float = 1.0e-8       # hrsolver.F L70 (min)
_EPSLON: float = 1.0e-30     # hrsolver.F L71
_MAXPRED: float = 1.0e3      # hrsolver.F L72
_ZERO: float = 1.0e-40       # hrsolver.F L73
_FLOOR: float = 1.0e-8       # hrsolver.F L74
_AERROR_TOL: float = 1.0e-5  # hrsolver.F L317
_DCONMIN: float = 1.0e-30    # hrdriver.F L104

# Named 0-based cmaq-jax species indices resolved from hrdata_mod.F via EBI_NAME_TO_JAX_INDEX
_I = EBI_NAME_TO_JAX_INDEX
_NO2 = _I["NO2"]
_NO = _I["NO"]
_O = _I["O"]
_O3 = _I["O3"]
_NO3 = _I["NO3"]
_O1D = _I["O1D"]
_OH = _I["OH"]
_HO2 = _I["HO2"]
_H2O2 = _I["H2O2"]
_N2O5 = _I["N2O5"]
_HNO3 = _I["HNO3"]
_HONO = _I["HONO"]
_PNA = _I["PNA"]
_SO2 = _I["SO2"]
_C2O3 = _I["C2O3"]
_MEO2 = _I["MEO2"]
_RO2 = _I["RO2"]
_PAN = _I["PAN"]
_PACD = _I["PACD"]
_AACD = _I["AACD"]
_CXO3 = _I["CXO3"]
_ALD2 = _I["ALD2"]
_XO2H = _I["XO2H"]
_PANX = _I["PANX"]
_FORM = _I["FORM"]
_MEPX = _I["MEPX"]
_MEOH = _I["MEOH"]
_ROOH = _I["ROOH"]
_XO2 = _I["XO2"]
_XO2N = _I["XO2N"]
_NTR1 = _I["NTR1"]
_FACD = _I["FACD"]
_CO = _I["CO"]
_HCO3 = _I["HCO3"]
_ALDX = _I["ALDX"]
_GLYD = _I["GLYD"]
_GLY = _I["GLY"]
_MGLY = _I["MGLY"]
_ETHA = _I["ETHA"]
_ETOH = _I["ETOH"]
_PAR = _I["PAR"]
_ACET = _I["ACET"]
_PRPA = _I["PRPA"]
_ROR = _I["ROR"]
_ETHY = _I["ETHY"]
_ETH = _I["ETH"]
_OLE = _I["OLE"]
_IOLE = _I["IOLE"]
_ISOP = _I["ISOP"]
_ISO2 = _I["ISO2"]
_ISPD = _I["ISPD"]
_INTR = _I["INTR"]
_ISPX = _I["ISPX"]
_HPLD = _I["HPLD"]
_OPO3 = _I["OPO3"]
_EPOX = _I["EPOX"]
_EPX2 = _I["EPX2"]
_TERP = _I["TERP"]
_APIN = _I["APIN"]
_BENZENE = _I["BENZENE"]
_CRES = _I["CRES"]
_BZO2 = _I["BZO2"]
_OPEN = _I["OPEN"]
_TOL = _I["TOL"]
_TO2 = _I["TO2"]
_XOPN = _I["XOPN"]
_XYLMN = _I["XYLMN"]
_XLO2 = _I["XLO2"]
_NAPH = _I["NAPH"]
_CRO = _I["CRO"]
_CAT1 = _I["CAT1"]
_CRON = _I["CRON"]
_OPAN = _I["OPAN"]
_ECH4 = _I["ECH4"]
_CL = _I["CL"]
_CLO = _I["CLO"]
_FMCL = _I["FMCL"]
_HCL = _I["HCL"]
_CLNO3 = _I["CLNO3"]
_DMS = _I["DMS"]
_AHMSJ = _I["AHMSJ"]


class EBIDiagnostics(NamedTuple):
    """Per-cell convergence and step-halving diagnostics for :func:`ebi_integrate`.

    Attributes:
        n_iter: Total backward-Euler iterations executed across all EBI steps
            and substeps (``N_EBI_IT`` in ``hrsolver.F``), ``int32`` scalar.
        max_nbkups: Maximum step-halving depth (``NBKUPS``) reached in any EBI
            step of this cell, ``int32`` scalar.
        failed: ``True`` if step halving reached ``DTC <= DTMIN`` (where CMAQ's
            ``hrsolver.F`` L423 calls ``M3EXIT``), ``bool_`` scalar.
        extra_min: Extra chemistry time ``[min]`` integrated beyond
            ``chemstep`` due to CMAQ's ``hrsolver.F`` L243/L404--410 substep-
            restart quirk (when substep ``NINR > 1`` fails and restarts a full
            ``EBI_TMSTEP`` from ``YC0``), ``float64`` scalar.
        total_integrated_min: Total chemistry time ``[min]`` summed over all
            converged substeps, ``float64`` scalar.
    """

    n_iter: jax.Array
    max_nbkups: jax.Array
    failed: jax.Array
    extra_min: jax.Array
    total_integrated_min: jax.Array


def _fortran_sign_one(x: jax.Array) -> jax.Array:
    """Fortran ``SIGN(1.0D0, x)``: returns ``+1.0`` for ``x >= 0`` and ``-1.0`` for ``x < 0``."""
    return jnp.where(x < 0.0, -1.0, 1.0)


def _hrg1(
    yc: tuple[jax.Array, ...],
    yc0: tuple[jax.Array, ...],
    rki: jax.Array,
    rxrat: dict[int, jax.Array],
    dtc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Group 1 algebraic solution for ``NO, NO2, O3, O, O1D`` (``hrg1.F`` L91--343)."""
    # O1D section (hrg1.F L91-96)
    o1d_s = rki[9] + rki[10]
    o3p_s = rki[9]
    o3p_s = o3p_s / o1d_s

    # NO section (hrg1.F L106-125)
    r1_2 = (
        rki[0]
        + rki[4] * yc[_O]
    )
    r1_2 = r1_2 * dtc

    p1 = (
        rxrat[28]
        + rxrat[30]
        + rxrat[42]
        + rxrat[43]
    )
    p1 = yc0[_NO] + p1 * dtc

    l1 = (
        rki[39] * yc[_OH]
        + rki[40] * yc[_NO2]
        + rki[82] * yc[_XO2N]
        + 1.0000e-01 * rki[150] * yc[_ISO2]
        + 8.2000e-02 * rki[179] * yc[_BZO2]
        + 1.4000e-01 * rki[184] * yc[_TO2]
        + 1.4000e-01 * rki[190] * yc[_XLO2]
    )
    l1 = 1.0 + l1 * dtc

    # NO2 section (hrg1.F L139-213)
    r2_1 = (
        rki[3] * yc[_O]
        + 2.0000e+00 * rki[23] * yc[_NO]
        + rki[24] * yc[_HO2]
        + rki[28] * yc[_NO3]
        + rki[52] * yc[_C2O3]
        + rki[60] * yc[_CXO3]
        + rki[70] * yc[_MEO2]
        + rki[74] * yc[_XO2H]
        + rki[78] * yc[_XO2]
        + rki[102] * yc[_HCO3]
        + 9.0000e-01 * rki[150] * yc[_ISO2]
        + rki[166] * yc[_EPX2]
        + 9.1800e-01 * rki[179] * yc[_BZO2]
        + 8.6000e-01 * rki[184] * yc[_TO2]
        + 8.6000e-01 * rki[190] * yc[_XLO2]
        + rki[211] * yc[_OPO3]
        + rki[229] * yc[_CLO]
    )
    r2_1 = r2_1 * dtc

    p2 = (
        rxrat[27]
        + rxrat[29]
        + rxrat[31]
        + rxrat[32]
        + rxrat[33]
        + rxrat[34]
        + 2.0000e+00 * rxrat[35]
        + rxrat[37]
        + rxrat[38]
        + rxrat[42]
        + rxrat[44]
        + rxrat[47]
        + rxrat[49]
        + 5.9000e-01 * rxrat[50]
        + rxrat[51]
        + rxrat[55]
        + 6.0000e-01 * rxrat[56]
        + rxrat[63]
        + 6.0000e-01 * rxrat[64]
        + rxrat[92]
        + 5.0000e-01 * rxrat[140]
        + 5.0000e-01 * rxrat[144]
        + 5.0000e-01 * rxrat[148]
        + 3.5000e-01 * rxrat[157]
        + 1.4200e-01 * rxrat[160]
        + 4.4400e-01 * rxrat[170]
        + 4.7000e-01 * rxrat[174]
        + 4.7000e-01 * rxrat[178]
        + 5.0000e-01 * rxrat[205]
        + rxrat[214]
        + 5.0000e-01 * rxrat[218]
        + rxrat[219]
        + rxrat[252]
        + rxrat[254]
        + 3.3000e-01 * rxrat[350]
        + 3.3000e-01 * rxrat[351]
    )
    p2 = yc0[_NO2] + p2 * dtc

    l2 = (
        rki[5] * yc[_O]
        + rki[25] * yc[_O3]
        + rki[35] * yc[_NO3]
        + rki[40] * yc[_NO]
        + rki[44] * yc[_OH]
        + rki[47] * yc[_HO2]
        + rki[53] * yc[_C2O3]
        + rki[61] * yc[_CXO3]
        + rki[134] * yc[_ROR]
        + rki[196] * yc[_CRO]
        + rki[212] * yc[_OPO3]
        + rki[224] * yc[_OH]
        + rki[252] * yc[_CLO]
        + rki[277]
        + rki[355] * yc[_SO2]
    )
    l2 = 1.0 + l2 * dtc

    # O3 section (hrg1.F L221-246)
    p3 = (
        1.3000e-01 * rxrat[57]
        + 1.3000e-01 * rxrat[65]
        + 1.3000e-01 * rxrat[215]
    )
    p3 = yc0[_O3] + p3 * dtc

    l3 = (
        rki[6] * yc[_O]
        + rki[7]
        + rki[8]
        + rki[11] * yc[_OH]
        + rki[12] * yc[_HO2]
        + rki[25] * yc[_NO2]
        + rki[33] * yc[_NO3]
        + rki[138] * yc[_ETH]
        + rki[142] * yc[_OLE]
        + rki[146] * yc[_IOLE]
        + rki[155] * yc[_ISOP]
        + rki[158] * yc[_ISPD]
        + rki[172] * yc[_TERP]
        + rki[176] * yc[_APIN]
        + rki[203] * yc[_XOPN]
        + rki[207] * yc[_OPEN]
        + rki[227] * yc[_CL]
        + rki[278]
        + rki[352] * yc[_SO2]
    )
    l3 = 1.0 + l3 * dtc

    # O3P section (hrg1.F L254-279)
    p12 = (
        rxrat[8]
        + o3p_s * rxrat[9]
        + rxrat[16]
        + rxrat[27]
    )
    p12 = yc0[_O] + p12 * dtc

    l12 = (
        rki[1]
        + rki[3] * yc[_NO]
        + rki[4] * yc[_NO2]
        + rki[5] * yc[_NO2]
        + rki[6] * yc[_O3]
        + rki[13] * yc[_OH]
        + rki[14] * yc[_HO2]
        + rki[22] * yc[_H2O2]
        + rki[30] * yc[_NO3]
        + rki[98] * yc[_FORM]
        + rki[104] * yc[_ALD2]
        + rki[108] * yc[_ALDX]
        + rki[136] * yc[_ETH]
        + rki[140] * yc[_OLE]
        + rki[144] * yc[_IOLE]
        + rki[149] * yc[_ISOP]
        + rki[170] * yc[_TERP]
        + rki[174] * yc[_APIN]
    )
    l12 = 1.0 + l12 * dtc

    # Solution section (hrg1.F L286-342)
    l1_inv = 1.0 / l1
    l2_inv = 1.0 / l2
    l3_inv = 1.0 / l3
    l12_inv = 1.0 / l12
    _ = l3_inv  # Computed in hrg1.F L288, unused afterwards

    rk1 = rki[0] * dtc
    rk2 = rki[1] * dtc
    rk3 = rki[2] * dtc

    t1 = rk1 * l2_inv
    t2 = r1_2 * l2_inv
    t3 = r2_1 * l1_inv
    t4 = rk2 * l12_inv
    t5 = t3 * p1 - t2 * p2

    f1 = 1.0 + t2 + t3
    f2 = t1 * t4
    f3 = l3 * l1 + rk3 * p1

    po3 = p3 + p12 * t4

    a = rk3 * (f1 - f2)
    b = f1 * f3 + rk3 * (f2 * (p2 - p1) + po3 + t5)
    c = rk3 * p1 * (po3 + p2 * f2) + f3 * t5

    q = -0.5 * (b + _fortran_sign_one(b) * jnp.sqrt(b * b - 4.0 * a * c))
    xx = jnp.maximum(q / a, c / q)

    ycp_no = jnp.maximum(0.0, (p1 + xx) * l1_inv)
    ycp_no2 = jnp.maximum(0.0, (p2 - xx) * l2_inv)
    s1 = p12 + rk1 * ycp_no2
    s2 = t4 * s1
    ycp_o3 = (p3 + s2) / (l3 + rk3 * ycp_no)
    ycp_o = s1 * l12_inv
    ycp_o1d = (yc0[_O1D] + rki[8] * ycp_o3 * dtc) / (1.0 + o1d_s * dtc)
    return ycp_no, ycp_no2, ycp_o3, ycp_o, ycp_o1d


def _hrg2(
    yc: tuple[jax.Array, ...],
    yc0: tuple[jax.Array, ...],
    ycp_no2: jax.Array,
    rki: jax.Array,
    rxrat: dict[int, jax.Array],
    dtc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Group 2 algebraic solution for ``HO2, OH, PNA, HONO`` (``hrg2.F`` L81--372)."""
    # O1D HOx yield (hrg2.F L81-86)
    o1d_s = rki[9] + rki[10]
    oh_s = 2.0000e+00 * rki[10]
    oh_s = oh_s / o1d_s

    # R4_5 (hrg2.F L90-101)
    r4_5 = (
        rki[12] * yc[_O3]
        + rki[14] * yc[_O]
        + rki[24] * yc[_NO]
        + rki[32] * yc[_NO3]
        + 5.0000e-01 * rki[56] * yc[_C2O3]
        + 5.0000e-01 * rki[64] * yc[_CXO3]
        + 2.0000e-01 * rki[103] * yc[_HCO3]
        + 1.2000e-01 * rki[151] * yc[_ISO2]
        + 1.7500e-01 * rki[165] * yc[_EPX2]
        + 5.0000e-01 * rki[214] * yc[_OPO3]
    )
    r4_5 = r4_5 * dtc

    # R4_19 (hrg2.F L104-106)
    r4_19 = rki[42]
    r4_19 = r4_19 * dtc

    # P4 (hrg2.F L109-141)
    p4 = (
        oh_s * rxrat[9]
        + 2.0000e+00 * rxrat[21]
        + rxrat[23]
        + rxrat[47]
        + 4.1000e-01 * rxrat[50]
        + rxrat[88]
        + rxrat[90]
        + rxrat[99]
        + rxrat[105]
        + rxrat[109]
        + 1.9000e-01 * rxrat[114]
        + 3.0000e-01 * rxrat[137]
        + 1.7000e-01 * rxrat[139]
        + 1.0000e-01 * rxrat[141]
        + 3.3400e-01 * rxrat[143]
        + 5.0000e-01 * rxrat[147]
        + 2.6600e-01 * rxrat[156]
        + 4.6100e-01 * rxrat[159]
        + rxrat[163]
        + 9.5000e-01 * rxrat[166]
        + 1.2500e-01 * rxrat[167]
        + 1.0000e-01 * rxrat[168]
        + 1.2500e-01 * rxrat[169]
        + 5.7000e-01 * rxrat[173]
        + 5.7000e-01 * rxrat[177]
        + 5.0000e-01 * rxrat[204]
        + 5.0000e-01 * rxrat[208]
        + rxrat[227]
        + 1.0000e-01 * rxrat[249]
        + 2.4400e-01 * rxrat[250]
        + 2.4400e-01 * rxrat[251]
    )
    p4 = yc0[_OH] + p4 * dtc

    # R5_4 (hrg2.F L144-167)
    r5_4 = (
        rki[11] * yc[_O3]
        + rki[13] * yc[_O]
        + rki[21] * yc[_H2O2]
        + rki[31] * yc[_NO3]
        + rki[51] * yc[_SO2]
        + rki[92] * yc[_FACD]
        + rki[95] * yc[_FORM]
        + 2.0000e-01 * rki[112] * yc[_GLYD]
        + rki[115] * yc[_GLY]
        + rki[121]
        + rki[122] * yc[_CO]
        + rki[125] * yc[_MEOH]
        + 9.0000e-01 * rki[126] * yc[_ETOH]
        + 3.0000e-01 * rki[135] * yc[_ETHY]
        + 1.3700e-01 * rki[157] * yc[_ISPD]
        + 5.3000e-01 * rki[178] * yc[_BENZENE]
        + 1.8000e-01 * rki[183] * yc[_TOL]
        + 1.5500e-01 * rki[188] * yc[_XYLMN]
        + 1.5500e-01 * rki[189] * yc[_NAPH]
        + rki[194] * yc[_CRES]
        + 2.0000e-01 * rki[209] * yc[_CAT1]
        + rki[359] * yc[_AHMSJ]
    )
    r5_4 = r5_4 * dtc

    # R5_21 (hrg2.F L170-173)
    r5_21 = (
        rki[48]
        + 5.9000e-01 * rki[49]
    )
    r5_21 = r5_21 * dtc

    # P5 (hrg2.F L176-238)
    p5 = (
        rxrat[23]
        + rxrat[71]
        + 9.0000e-01 * rxrat[73]
        + 3.7000e-01 * rxrat[74]
        + rxrat[75]
        + 8.0000e-01 * rxrat[77]
        + 6.0000e-01 * rxrat[78]
        + 8.0000e-01 * rxrat[85]
        + rxrat[90]
        + 2.0000e+00 * rxrat[97]
        + rxrat[99]
        + rxrat[100]
        + rxrat[102]
        + rxrat[103]
        + rxrat[108]
        + rxrat[112]
        + 1.4000e+00 * rxrat[114]
        + 2.0000e+00 * rxrat[117]
        + rxrat[118]
        + rxrat[119]
        + rxrat[134]
        + rxrat[137]
        + 2.7000e-01 * rxrat[139]
        + 1.0000e-01 * rxrat[141]
        + 8.0000e-02 * rxrat[143]
        + 2.5000e-01 * rxrat[150]
        + 8.1800e-01 * rxrat[151]
        + 7.2800e-01 * rxrat[153]
        + 7.2800e-01 * rxrat[154]
        + rxrat[155]
        + 6.6000e-02 * rxrat[156]
        + 3.9800e-01 * rxrat[159]
        + 7.6000e-01 * rxrat[161]
        + 8.2500e-01 * rxrat[167]
        + 6.6000e-01 * rxrat[168]
        + 8.2500e-01 * rxrat[169]
        + 9.1800e-01 * rxrat[180]
        + rxrat[181]
        + rxrat[183]
        + 8.6000e-01 * rxrat[185]
        + rxrat[186]
        + rxrat[188]
        + 8.6000e-01 * rxrat[191]
        + rxrat[193]
        + rxrat[194]
        + rxrat[201]
        + 7.0000e-01 * rxrat[202]
        + rxrat[206]
        + 5.6000e-01 * rxrat[208]
        + 8.0000e-01 * rxrat[212]
        + rxrat[232]
        + rxrat[234]
        + rxrat[239]
        + rxrat[240]
        + rxrat[241]
        + rxrat[243]
        + rxrat[246]
        + rxrat[247]
        + 1.8000e-01 * rxrat[249]
        + 1.5500e-01 * rxrat[250]
        + 1.5500e-01 * rxrat[251]
    )
    p5 = yc0[_HO2] + p5 * dtc

    # R19_4 and P19 (hrg2.F L242-252)
    r19_4 = rki[39] * yc[_NO] * dtc

    p19 = (
        2.0000e+00 * rxrat[41]
        + rxrat[201]
        + 5.0000e-01 * rxrat[278]
        + 6.7000e-01 * rxrat[350]
        + 6.7000e-01 * rxrat[351]
        + rxrat[356]
    )
    p19 = yc0[_HONO] + p19 * dtc

    # R21_5 uses YCP(NO2) from HRG1 (hrg2.F L256-259)
    r21_5 = rki[47] * ycp_no2 * dtc
    p21 = yc0[_PNA]

    # L4 (hrg2.F L262-311)
    l4 = (
        2.0000e+00 * rki[15] * yc[_OH]
        + 2.0000e+00 * rki[16] * yc[_OH]
        + rki[17] * yc[_HO2]
        + rki[43] * yc[_HONO]
        + rki[44] * yc[_NO2]
        + rki[45] * yc[_HNO3]
        + rki[50] * yc[_PNA]
        + 6.0000e-01 * rki[86] * yc[_MEPX]
        + 6.0000e-01 * rki[88] * yc[_ROOH]
        + rki[90] * yc[_NTR1]
        + rki[93] * yc[_AACD]
        + rki[94] * yc[_PACD]
        + rki[105] * yc[_ALD2]
        + rki[109] * yc[_ALDX]
        + 8.0000e-01 * rki[112] * yc[_GLYD]
        + rki[120] * yc[_MGLY]
        + rki[123]
        + rki[124] * yc[_ETHA]
        + 1.0000e-01 * rki[126] * yc[_ETOH]
        + rki[129] * yc[_ACET]
        + rki[130] * yc[_PRPA]
        + rki[131] * yc[_PAR]
        + rki[137] * yc[_ETH]
        + rki[141] * yc[_OLE]
        + rki[145] * yc[_IOLE]
        + rki[148] * yc[_ISOP]
        + 8.6300e-01 * rki[157] * yc[_ISPD]
        + 6.7000e-02 * rki[161] * yc[_ISPX]
        + rki[164] * yc[_EPOX]
        + rki[169] * yc[_INTR]
        + rki[171] * yc[_TERP]
        + rki[175] * yc[_APIN]
        + 3.5200e-01 * rki[178] * yc[_BENZENE]
        + 7.2000e-01 * rki[183] * yc[_TOL]
        + 6.0100e-01 * rki[188] * yc[_XYLMN]
        + 6.0100e-01 * rki[189] * yc[_NAPH]
        + rki[198] * yc[_CRON]
        + rki[202] * yc[_XOPN]
        + rki[206] * yc[_OPEN]
        + 8.0000e-01 * rki[209] * yc[_CAT1]
        + rki[217] * yc[_OPAN]
        + rki[218] * yc[_PANX]
        + rki[219] * yc[_ECH4]
        + rki[224] * yc[_NO2]
        + rki[232] * yc[_FMCL]
        + rki[247] * yc[_HCL]
        + rki[345] * yc[_DMS]
        + rki[346] * yc[_DMS]
    )
    l4 = 1.0 + l4 * dtc + r5_4 + r19_4

    # L5 (hrg2.F L314-331)
    l5 = (
        rki[17] * yc[_OH]
        + 5.0000e-01 * rki[56] * yc[_C2O3]
        + 5.0000e-01 * rki[64] * yc[_CXO3]
        + rki[71] * yc[_MEO2]
        + rki[75] * yc[_XO2H]
        + rki[79] * yc[_XO2]
        + rki[83] * yc[_XO2N]
        + rki[100] * yc[_FORM]
        + 6.0000e-01 * rki[103] * yc[_HCO3]
        + 7.6000e-01 * rki[151] * yc[_ISO2]
        + rki[181] * yc[_BZO2]
        + rki[186] * yc[_TO2]
        + rki[191] * yc[_XLO2]
        + rki[197] * yc[_CRO]
        + 5.0000e-01 * rki[214] * yc[_OPO3]
        + rki[230] * yc[_CLO]
    )
    l5 = 1.0 + l5 * dtc + r4_5 + r21_5

    # L19 (hrg2.F L334-337)
    l19 = (
        2.0000e+00 * rki[41] * yc[_HONO]
        + rki[43] * yc[_OH]
    )
    l19 = 1.0 + l19 * dtc + r4_19

    # L21 (hrg2.F L340-344)
    l21 = (
        4.1000e-01 * rki[49]
        + rki[50] * yc[_OH]
        + rki[358] * yc[_SO2]
    )
    l21 = 1.0 + l21 * dtc + r5_21

    # Solution section (hrg2.F L351-372)
    l21_inv = 1.0 / l21
    t1 = 1.0 / (l4 * l19 - r4_19 * r19_4)
    t2 = r5_4 * t1
    t3 = r5_21 * l21_inv

    a = 2.0 * (rki[18] + rki[19]) * dtc
    b = l5 - t3 * r21_5 - t2 * r4_5 * l19
    c = p5 + t3 * p21 + t2 * (p4 * l19 + p19 * r4_19)

    q = -0.5 * (b + _fortran_sign_one(b) * jnp.sqrt(b * b + 4.0 * a * c))
    ycp_ho2 = jnp.maximum(q / a, -c / q)
    ycp_oh = ((p4 + r4_5 * ycp_ho2) * l19 + r4_19 * p19) * t1
    ycp_pna = (p21 + r21_5 * ycp_ho2) * l21_inv
    ycp_hono = (p19 + r19_4 * ycp_oh) / l19
    return ycp_ho2, ycp_oh, ycp_pna, ycp_hono


def _hrg3(
    yc: tuple[jax.Array, ...],
    yc0: tuple[jax.Array, ...],
    rki: jax.Array,
    rxrat: dict[int, jax.Array],
    dtc: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Group 3 algebraic solution for ``C2O3, PAN`` (``hrg3.F`` L69--128)."""
    # P8 (hrg3.F L69-87)
    p8 = (
        rxrat[95]
        + rxrat[105]
        + rxrat[106]
        + rxrat[107]
        + 8.0000e-01 * rxrat[113]
        + rxrat[115]
        + rxrat[119]
        + rxrat[120]
        + rxrat[121]
        + 5.0000e-01 * rxrat[128]
        + 6.2000e-01 * rxrat[129]
        + rxrat[130]
        + 2.6900e-01 * rxrat[158]
        + 1.4300e-01 * rxrat[159]
        + 2.0800e-01 * rxrat[161]
        + 3.0000e-01 * rxrat[202]
        + 6.0000e-01 * rxrat[204]
        + 1.2000e-01 * rxrat[208]
        + rxrat[244]
    )

    # L8 (hrg3.F L90-104)
    l8 = (
        rki[52] * yc[_NO]
        + rki[53] * yc[_NO2]
        + rki[56] * yc[_HO2]
        + rki[57] * yc[_RO2]
        + rki[59] * yc[_CXO3]
        + rki[72] * yc[_MEO2]
        + rki[76] * yc[_XO2H]
        + rki[80] * yc[_XO2]
        + rki[84] * yc[_XO2N]
        + rki[152] * yc[_ISO2]
        + rki[167] * yc[_EPX2]
        + rki[180] * yc[_BZO2]
        + rki[185] * yc[_TO2]
        + rki[192] * yc[_XLO2]
        + rki[215] * yc[_OPO3]
    )

    # L9 (hrg3.F L107-108)
    l9 = rki[54] + rki[55]

    # K8_8, R8_9, R9_8 (hrg3.F L111-116)
    k8_8 = rki[58] * dtc
    r8_9 = (rki[54] + rki[55]) * dtc
    r9_8 = (rki[53] * yc[_NO2]) * dtc

    # Quadratic solution (hrg3.F L119-128)
    cmn = 1.0 + l9 * dtc
    a = 2.0 * k8_8 * cmn
    b = cmn * (1.0 + l8 * dtc) - r8_9 * r9_8
    c = cmn * (yc0[_C2O3] + p8 * dtc) + r8_9 * yc0[_PAN]

    q = -0.5 * (b + _fortran_sign_one(b) * jnp.sqrt(b * b + 4.0 * a * c))
    ycp_c2o3 = jnp.maximum(q / a, -c / q)
    ycp_pan = (yc0[_PAN] + r9_8 * ycp_c2o3) / cmn
    return ycp_c2o3, ycp_pan


def _hrg4(
    yc: tuple[jax.Array, ...],
    yc0: tuple[jax.Array, ...],
    ycp_no: jax.Array,
    ycp_no2: jax.Array,
    ycp_o3: jax.Array,
    ycp_o: jax.Array,
    ycp_oh: jax.Array,
    ycp_ho2: jax.Array,
    rki: jax.Array,
    dtc: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Group 4 algebraic solution for ``NO3, N2O5`` (``hrg4.F`` L71--135)."""
    # P15 uses YCP(O, NO2, O3, OH) from HRG1/HRG2 and YC(HNO3, PNA, PAN, PANX, INTR, CLNO3) (hrg4.F L71-78)
    p15 = (
        rki[5] * ycp_o * ycp_no2
        + rki[25] * ycp_no2 * ycp_o3
        + rki[45] * yc[_HNO3] * ycp_oh
        + 4.1000e-01 * rki[49] * yc[_PNA]
        + 4.0000e-01 * rki[55] * yc[_PAN]
        + 4.0000e-01 * rki[63] * yc[_PANX]
        + 1.8500e-01 * rki[169] * yc[_INTR] * ycp_oh
        + rki[254] * yc[_CLNO3]
    )

    # L15 uses YCP(NO, NO2, O, OH, HO2, O3) from HRG1/HRG2 (hrg4.F L81-109)
    l15 = (
        rki[26]
        + rki[27]
        + rki[28] * ycp_no
        + rki[29] * ycp_no2
        + rki[30] * ycp_o
        + rki[31] * ycp_oh
        + rki[32] * ycp_ho2
        + rki[33] * ycp_o3
        + rki[35] * ycp_no2
        + rki[99] * yc[_FORM]
        + rki[106] * yc[_ALD2]
        + rki[110] * yc[_ALDX]
        + rki[114] * yc[_GLYD]
        + rki[117] * yc[_GLY]
        + rki[119] * yc[_MGLY]
        + rki[139] * yc[_ETH]
        + rki[143] * yc[_OLE]
        + rki[147] * yc[_IOLE]
        + rki[156] * yc[_ISOP]
        + rki[159] * yc[_ISPD]
        + rki[163] * yc[_HPLD]
        + rki[173] * yc[_TERP]
        + rki[177] * yc[_APIN]
        + rki[195] * yc[_CRES]
        + rki[199] * yc[_CRON]
        + rki[204] * yc[_XOPN]
        + rki[208] * yc[_OPEN]
        + rki[210] * yc[_CAT1]
        + rki[347] * yc[_DMS]
    )

    # L16 (hrg4.F L112-116)
    l16 = (
        rki[36]
        + rki[37]
        + rki[38]
        + rki[270]
        + rki[271]
    )

    # K15_15, R15_16, R16_15 (hrg4.F L119-125)
    k15_15 = rki[34] * dtc
    r15_16 = (rki[36] + rki[37]) * dtc
    r16_15 = rki[35] * ycp_no2 * dtc

    # Quadratic solution (hrg4.F L128-135)
    cmn = 1.0 + l16 * dtc
    a = 2.0 * k15_15 * cmn
    b = cmn * (1.0 + l15 * dtc) - r15_16 * r16_15
    c = cmn * (yc0[_NO3] + p15 * dtc) + r15_16 * yc0[_N2O5]

    q = -0.5 * (b + _fortran_sign_one(b) * jnp.sqrt(b * b + 4.0 * a * c))
    ycp_no3 = jnp.maximum(q / a, -c / q)
    ycp_n2o5 = (yc0[_N2O5] + r16_15 * ycp_no3) / cmn
    return ycp_no3, ycp_n2o5


def _ebi_single_iteration(
    yc: jax.Array,
    yc0: jax.Array,
    rki: jax.Array,
    dtc: jax.Array,
    rtol: jax.Array,
    notmax: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Execute one iteration of ``ITER_SUBSTEP`` (``hrsolver.F`` L249--328)."""
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    yc_s = tuple(yc[i] for i in range(N_SPEC))
    yc0_s = tuple(yc0[i] for i in range(N_SPEC))

    # 1. Active reaction rates (hrsolver.F L249)
    rxrat = hrrates(yc_s, rki)

    # 2. Group 1-4 algebraic solutions in exact Fortran order (hrsolver.F L274-280)
    ycp_no, ycp_no2, ycp_o3, ycp_o, ycp_o1d = _hrg1(yc_s, yc0_s, rki, rxrat, dtc)
    ycp_ho2, ycp_oh, ycp_pna, ycp_hono = _hrg2(yc_s, yc0_s, ycp_no2, rki, rxrat, dtc)
    ycp_c2o3, ycp_pan = _hrg3(yc_s, yc0_s, rki, rxrat, dtc)
    ycp_no3, ycp_n2o5 = _hrg4(
        yc_s, yc0_s, ycp_no, ycp_no2, ycp_o3, ycp_o, ycp_oh, ycp_ho2, rki, dtc
    )

    # 3. EBI species production/loss + backward Euler update (hrsolver.F L286-292)
    prod, loss, pneg_par = hrprodloss(rxrat, zero)

    ycp_slots: list[jax.Array | None] = [None] * N_SPEC
    ycp_slots[_NO] = ycp_no
    ycp_slots[_NO2] = ycp_no2
    ycp_slots[_O3] = ycp_o3
    ycp_slots[_O] = ycp_o
    ycp_slots[_O1D] = ycp_o1d
    ycp_slots[_HO2] = ycp_ho2
    ycp_slots[_OH] = ycp_oh
    ycp_slots[_PNA] = ycp_pna
    ycp_slots[_HONO] = ycp_hono
    ycp_slots[_C2O3] = ycp_c2o3
    ycp_slots[_PAN] = ycp_pan
    ycp_slots[_NO3] = ycp_no3
    ycp_slots[_N2O5] = ycp_n2o5

    for s_idx in EBISP_INDICES:
        ycp_slots[s_idx] = yc_s[s_idx] * (
            (yc0_s[s_idx] + prod[s_idx] * dtc) / (yc_s[s_idx] + loss[s_idx] * dtc)
        )

    # 4. Special PAR update for negative stoichiometry (hrsolver.F L295-304)
    fxdloss = pneg_par * dtc
    par_rhs = yc0_s[_PAR] + prod[_PAR] * dtc
    varloss = jnp.maximum(loss[_PAR] - pneg_par, _ZERO)
    ycp_par_neg = jnp.where(
        fxdloss >= par_rhs,
        0.0,
        (par_rhs - fxdloss) / (1.0 + varloss * dtc / yc_s[_PAR]),
    )
    assert ycp_slots[_PAR] is not None
    ycp_slots[_PAR] = jnp.where(pneg_par > 0.0, ycp_par_neg, ycp_slots[_PAR])

    # Sanity guarantee at trace time that all 155 species were populated
    assert all(v is not None for v in ycp_slots)
    ycp = jnp.stack([v for v in ycp_slots if v is not None])

    # 5. Convergence & MAXPRED check across all 155 species (hrsolver.F L309-328)
    ycp = jnp.maximum(_ZERO, ycp)
    aerror = jnp.maximum(jnp.abs(yc - ycp), _EPSLON)
    rerror = aerror / jnp.maximum(_FLOOR, jnp.abs(yc + ycp))
    conv_fail = (rerror > rtol) | (aerror > _AERROR_TOL)
    mxfl = jnp.any((ycp > _MAXPRED) & notmax)
    lebi_conv = (~jnp.any(conv_fail)) & (~mxfl)
    return ycp, lebi_conv, mxfl


def compute_ebi_step_schedule(chemstep: jax.Array | float) -> tuple[jax.Array, jax.Array]:
    """Compute ``(N_EBI_STEPS, EBI_TMSTEP)`` matching ``hrdriver.F`` L295--310.

    Args:
        chemstep: Chemistry integration interval ``[min]`` (``dt_sec / 60``).

    Returns:
        ``(n_ebi_steps [int32], ebi_tmstep [float64 min])``.
    """
    chemstep_f = jnp.asarray(chemstep, dtype=jnp.float64)
    itmstep = jnp.rint(chemstep_f * 60.0).astype(jnp.int64)
    delt_sec = jnp.int64(_DELT_SEC)
    is_short = delt_sec >= itmstep
    q = itmstep // delt_sec
    rem = itmstep % delt_sec
    n_long = jnp.where(rem == 0, q, q + 1)
    n_ebi_steps = jnp.where(is_short, jnp.int64(2), n_long).astype(jnp.int32)
    ebi_tmstep = jnp.where(
        is_short, 0.5 * chemstep_f, chemstep_f / n_ebi_steps.astype(jnp.float64)
    )
    return n_ebi_steps, ebi_tmstep


def ebi_integrate(
    y0: jax.Array,
    rki: jax.Array,
    chemstep: jax.Array | float,
    *,
    return_diagnostics: bool = False,
) -> tuple[jax.Array, jax.Array | EBIDiagnostics]:
    """Integrate CB6r5_AE7_AQ gas-phase chemistry over ``[0, chemstep]`` [min] using CMAQ v6.0 EBI.

    Args:
        y0: Initial concentrations ``[ppmV]`` in cmaq-jax species order, shape ``(155,)``.
        rki: Reaction rate constants ``[ppm^(1-n)/min]``, shape ``(361,)``.
        chemstep: Synchronization interval in minutes (``dt_sec / 60``).
        return_diagnostics: If ``True``, return ``(y_final, EBIDiagnostics)``;
            otherwise return ``(y_final, n_iter)``.

    Returns:
        ``(y_final, n_iter)`` or ``(y_final, EBIDiagnostics)``.
    """
    y0_arr = jnp.asarray(y0, dtype=jnp.float64)
    rki_arr = jnp.asarray(rki, dtype=jnp.float64)
    if y0_arr.shape != (N_SPEC,):
        raise ValueError(
            f"ebi_cb6r5 requires cb6r5_ae7_aq state of shape ({N_SPEC},), got {y0_arr.shape}"
        )
    if rki_arr.shape != (N_RXNS,):
        raise ValueError(
            f"ebi_cb6r5 requires cb6r5_ae7_aq rate constants of shape ({N_RXNS},), got {rki_arr.shape}"
        )

    n_ebi_steps, ebi_tmstep = compute_ebi_step_schedule(chemstep)
    rtol = jnp.asarray(RTOL_BY_JAX_INDEX, dtype=jnp.float64)

    # Entry floor (hrdriver.F L378-382; float64 DCONMIN instead of float32 CONCMIN)
    yc_init = jnp.maximum(y0_arr, _DCONMIN)
    # NOTMAX evaluated once before TSTEP_EBI (hrsolver.F L226-233)
    notmax = yc_init <= _MAXPRED

    # Initial state for TSTEP_EBI (hrsolver.F L212-218)
    init_outer = (
        yc_init,                                 # yc
        yc_init,                                 # yc0
        ebi_tmstep,                              # dtc
        jnp.asarray(1, dtype=jnp.int64),         # n_inr_steps (int64; hrsolver.F L408)
        jnp.asarray(0, dtype=jnp.int32),         # nbkups
        jnp.asarray(0, dtype=jnp.int32),         # max_nbkups
        jnp.asarray(1, dtype=jnp.int32),         # nebi
        jnp.asarray(0, dtype=jnp.int32),         # n_ebi_it
        jnp.asarray(True, dtype=jnp.bool_),      # lebi_conv
        jnp.asarray(False, dtype=jnp.bool_),     # failed
        jnp.asarray(0.0, dtype=jnp.float64),     # extra_min (quirk diagnostic)
        jnp.asarray(0.0, dtype=jnp.float64),     # total_integrated_min
        yc_init,                                 # last_conv_yc
    )

    def _outer_cond(outer_carry):
        nebi = outer_carry[6]
        failed = outer_carry[9]
        return (nebi <= n_ebi_steps) & (~failed)

    def _outer_body(outer_carry):
        (
            yc,
            yc0,
            dtc,
            n_inr_steps,
            nbkups,
            max_nbkups,
            nebi,
            n_ebi_it,
            lebi_conv,
            failed,
            extra_min,
            total_integrated_min,
            last_conv_yc,
        ) = outer_carry

        # SUBSTEP_EBI: DO NINR = 1, N_INR_STEPS (hrsolver.F L240-427)
        init_sub = (
            yc,
            yc0,
            dtc,
            n_inr_steps,
            nbkups,
            max_nbkups,
            jnp.asarray(1, dtype=jnp.int64),     # ninr
            n_ebi_it,
            lebi_conv,
            jnp.asarray(False, dtype=jnp.bool_), # substep_exit
            failed,
            extra_min,
            total_integrated_min,
            last_conv_yc,
        )

        def _sub_cond(sub_carry):
            n_inr = sub_carry[3]
            ninr = sub_carry[6]
            sub_exit = sub_carry[9]
            sub_failed = sub_carry[10]
            return (ninr <= n_inr) & (~sub_exit) & (~sub_failed)

        def _sub_body(sub_carry):
            (
                s_yc,
                s_yc0,
                s_dtc,
                s_n_inr_steps,
                s_nbkups,
                s_max_nbkups,
                s_ninr,
                s_n_ebi_it,
                s_lebi_conv,
                _s_exit,
                _s_failed,
                s_extra_min,
                s_tot_min,
                s_last_conv_yc,
            ) = sub_carry

            # hrsolver.F L243: IF ( LEBI_CONV ) YC0 = YC
            # Note: reproduces the CMAQ quirk where YC0 advances to the start of the
            # current substep (NINR > 1), so a failure on NINR > 1 restarts a full
            # EBI_TMSTEP from that later substep's start.
            s_yc0 = jnp.where(s_lebi_conv, s_yc, s_yc0)

            # ITER_SUBSTEP: DO ITER = 1, NEBITER (hrsolver.F L245-382)
            init_iter = (
                s_yc,
                jnp.asarray(0, dtype=jnp.int32),     # iter_count
                s_n_ebi_it,
                jnp.asarray(False, dtype=jnp.bool_), # iter_lebi_conv
                jnp.asarray(False, dtype=jnp.bool_), # iter_done (conv or mxfl)
            )

            def _iter_cond(it_carry):
                it_cnt = it_carry[1]
                it_done = it_carry[4]
                return (it_cnt < _NEBITER) & (~it_done)

            def _iter_body(it_carry):
                i_yc, i_cnt, i_n_ebi_it, _i_conv, _i_done = it_carry
                i_n_ebi_it_next = i_n_ebi_it + 1  # hrsolver.F L248
                i_yc_next, i_conv_next, i_mxfl = _ebi_single_iteration(
                    i_yc, s_yc0, rki_arr, s_dtc, rtol, notmax
                )
                i_done_next = i_mxfl | i_conv_next  # hrsolver.F L330, L353/L378
                return (i_yc_next, i_cnt + 1, i_n_ebi_it_next, i_conv_next, i_done_next)

            it_yc, _it_cnt, it_n_ebi_it, it_conv, _it_done = jax.lax.while_loop(
                _iter_cond, _iter_body, init_iter
            )

            # Branch on substep convergence (hrsolver.F L353-425)
            # Converged: CYCLE SUBSTEP_EBI (L378)
            # Failed: NBKUPS += 1 (L384); IF (DTC > DTMIN) halve & EXIT SUBSTEP_EBI (L387-410);
            #         ELSE fatal failure (L412-425; JAX deviation: record failed & return last_conv_yc).
            nbkups_fail = s_nbkups + 1
            can_halve = s_dtc > _DTMIN
            fatal_fail = (~it_conv) & (~can_halve)
            halve_fail = (~it_conv) & can_halve

            # Quirk accounting: when substep NINR > 1 fails and halves, (NINR - 1) * s_dtc
            # minutes already converged in this EBI step attempt and the restart will integrate
            # another full EBI_TMSTEP (2**NBKUPS * 0.5 * s_dtc == EBI_TMSTEP).
            extra_inc = jnp.where(
                halve_fail,
                (s_ninr - 1).astype(jnp.float64) * s_dtc,
                0.0,
            )

            next_yc = jnp.where(
                it_conv,
                it_yc,
                jnp.where(can_halve, s_yc0, s_last_conv_yc),
            )
            next_last_conv_yc = jnp.where(it_conv, it_yc, s_last_conv_yc)
            next_dtc = jnp.where(halve_fail, 0.5 * s_dtc, s_dtc)
            next_nbkups = jnp.where(it_conv, s_nbkups, nbkups_fail)
            next_max_nbkups = jnp.maximum(s_max_nbkups, next_nbkups)
            # Guard shift count when fatal_fail occurs so shift stays in valid [0, 62] range
            shift_exp = jnp.minimum(nbkups_fail.astype(jnp.int64), jnp.int64(62))
            next_n_inr_steps = jnp.where(
                halve_fail,
                jnp.left_shift(jnp.int64(1), shift_exp),
                s_n_inr_steps,
            )
            next_ninr = jnp.where(it_conv, s_ninr + 1, s_ninr)
            next_sub_exit = ~it_conv
            next_tot_min = s_tot_min + jnp.where(it_conv, s_dtc, 0.0)
            next_extra_min = s_extra_min + extra_inc

            return (
                next_yc,
                s_yc0,
                next_dtc,
                next_n_inr_steps,
                next_nbkups,
                next_max_nbkups,
                next_ninr,
                it_n_ebi_it,
                it_conv,
                next_sub_exit,
                fatal_fail,
                next_extra_min,
                next_tot_min,
                next_last_conv_yc,
            )

        (
            yc,
            yc0,
            dtc,
            n_inr_steps,
            nbkups,
            max_nbkups,
            _ninr,
            n_ebi_it,
            lebi_conv,
            _sub_exit,
            failed,
            extra_min,
            total_integrated_min,
            last_conv_yc,
        ) = jax.lax.while_loop(_sub_cond, _sub_body, init_sub)

        # hrsolver.F L429-439: IF ( LEBI_CONV ) THEN NEBI += 1; reset backups if any
        step_done = lebi_conv & (~failed)
        nebi = jnp.where(step_done, nebi + 1, nebi)
        nbkups = jnp.where(step_done, jnp.asarray(0, dtype=jnp.int32), nbkups)
        n_inr_steps = jnp.where(step_done, jnp.asarray(1, dtype=jnp.int64), n_inr_steps)
        dtc = jnp.where(step_done, ebi_tmstep, dtc)

        return (
            yc,
            yc0,
            dtc,
            n_inr_steps,
            nbkups,
            max_nbkups,
            nebi,
            n_ebi_it,
            lebi_conv,
            failed,
            extra_min,
            total_integrated_min,
            last_conv_yc,
        )

    final_outer = jax.lax.while_loop(_outer_cond, _outer_body, init_outer)
    (
        yc_fin,
        _yc0,
        _dtc,
        _n_inr,
        _nbkups,
        max_nbkups_fin,
        _nebi,
        n_ebi_it_fin,
        _lebi_conv,
        failed_fin,
        extra_min_fin,
        total_integrated_min_fin,
        last_conv_yc_fin,
    ) = final_outer

    # On fatal failure return last converged YC; apply exit floor (hrdriver.F L452)
    yc_selected = jnp.where(failed_fin, last_conv_yc_fin, yc_fin)
    y_out = jnp.maximum(yc_selected, _DCONMIN)

    if return_diagnostics:
        return y_out, EBIDiagnostics(
            n_iter=n_ebi_it_fin,
            max_nbkups=max_nbkups_fin,
            failed=failed_fin,
            extra_min=extra_min_fin,
            total_integrated_min=total_integrated_min_fin,
        )
    return y_out, n_ebi_it_fin


__all__ = [
    "CMAQ_REF_SHA",
    "EBIDiagnostics",
    "compute_ebi_step_schedule",
    "ebi_integrate",
]
