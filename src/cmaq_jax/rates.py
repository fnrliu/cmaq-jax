"""CMAQ-compatible reaction rate constant calculations in JAX (float64).

Units follow CMAQ's internal chemistry convention:
- Temperature: K
- Pressure: atm
- H2O: ppm (mixing ratio)
- Photolysis rates `rj`: 1/min (length `n_photab`, 32 for CB6r5)
- Heterogeneous rates `het`: CMAQ native units/min (length `n_hetero`, 28 for CB6r5)
- Output `rki`: ppm^(1 - nreact) / min (length `n_reactions`, 361 for CB6r5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .mechparse.ir import Mechanism

# Exact constants from CMAQ RXNS_FUNC_MODULE.F90
COEF1 = 7.33981e15  # (molec/cm^3) / (atm/K) * 1e-6  (see CAIR = 1e6 * COEF1 * P / T)
TI300 = 1.0 / 300.0
SFACT = 60.0  # s / min


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "iorder",
        "idx_het",
        "het_tab",
        "het_scale",
        "idx_phot",
        "phot_tab",
        "phot_scale",
        "idx_k1",
        "k1_a",
        "idx_k2",
        "k2_a",
        "k2_b",
        "idx_k3",
        "k3_a",
        "k3_c",
        "idx_k4",
        "k4_a",
        "k4_b",
        "k4_c",
        "idx_k8",
        "k8_params",
        "idx_k9",
        "k9_params",
        "idx_k10",
        "k10_params",
        "idx_k12",
        "k12_params",
        "k5_levels",
        "k6_levels",
        "idx_m",
        "idx_o2",
        "idx_n2",
        "idx_h2o",
        "idx_h2",
        "idx_ch4",
    ],
    meta_fields=[
        "n_reactions",
        "n_photab",
        "n_hetero",
        "kunits",
        "atm_air",
        "atm_o2",
        "atm_n2",
        "atm_h2",
        "atm_ch4",
    ],
)
@dataclass(frozen=True)
class RateTable:
    """JAX PyTree of mechanism rate tables pre-indexed for vectorized evaluation."""

    n_reactions: int
    n_photab: int
    n_hetero: int
    kunits: int

    # Unit-conversion order per reaction (IORDER: 1 -> SFACT, 2 -> CFACT, 3 -> CFACT_SQU)
    iorder: jax.Array  # (nrxns,)

    # Grouped reaction indices (0-based) and parameter arrays by CMAQ KTYPE
    idx_het: jax.Array
    het_tab: jax.Array
    het_scale: jax.Array

    idx_phot: jax.Array
    phot_tab: jax.Array
    phot_scale: jax.Array

    idx_k1: jax.Array
    k1_a: jax.Array

    idx_k2: jax.Array
    k2_a: jax.Array
    k2_b: jax.Array

    idx_k3: jax.Array
    k3_a: jax.Array
    k3_c: jax.Array

    idx_k4: jax.Array
    k4_a: jax.Array
    k4_b: jax.Array
    k4_c: jax.Array

    idx_k8: jax.Array
    k8_params: jax.Array  # (n8, 6): A0, C0, A2, C2, A3, C3

    idx_k9: jax.Array
    k9_params: jax.Array  # (n9, 4): A1, C1, A2, C2

    idx_k10: jax.Array
    k10_params: jax.Array  # (n10, 8): A0, C0, B0, A1, C1, B1, N, Fc

    idx_k12: jax.Array
    k12_params: jax.Array  # (n12, 5): A1, B1, A2, B2, A3

    # KTYPE 5 (equilibrium reverse *E<label>) and KTYPE 6 (rate multiples *K<label>)
    # ordered in topological levels so chains resolve cleanly.
    # Each K5 level is (dst, src, inv_a, neg_e, idiff_order).
    k5_levels: tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], ...]
    k6_levels: tuple[tuple[jax.Array, jax.Array, jax.Array], ...]

    # Post-multiplication constant-species reaction indices and constants
    idx_m: jax.Array
    idx_o2: jax.Array
    idx_n2: jax.Array
    idx_h2o: jax.Array
    idx_h2: jax.Array
    idx_ch4: jax.Array
    atm_air: float
    atm_o2: float
    atm_n2: float
    atm_h2: float
    atm_ch4: float


def build_rate_table(mech: Mechanism) -> RateTable:
    """Compile a `Mechanism` IR into static arrays for `calc_rconst`."""
    phot_map = mech.photab_index
    het_map = mech.hetero_index

    idx_het, het_tab, het_scale = [], [], []
    idx_phot, phot_tab, phot_scale = [], [], []
    idx_k1, k1_a = [], []
    idx_k2, k2_a, k2_b = [], [], []
    idx_k3, k3_a, k3_c = [], [], []
    idx_k4, k4_a, k4_b, k4_c = [], [], [], []
    idx_k8, k8_params = [], []
    idx_k9, k9_params = [], []
    idx_k10, k10_params = [], []
    idx_k12, k12_params = [], []
    k5_raw: list[tuple[int, int, float, float, int]] = []
    k6_raw: list[tuple[int, int, float]] = []

    for r in mech.reactions:
        kt = r.ktype
        if kt == -1:
            idx_het.append(r.index)
            het_tab.append(het_map[r.het_name])
            het_scale.append(r.rtdat[0])
        elif kt == 0:
            idx_phot.append(r.index)
            phot_tab.append(phot_map[r.phot_name])
            phot_scale.append(r.rtdat[0])
        elif kt == 1:
            idx_k1.append(r.index)
            k1_a.append(r.rtdat[0])
        elif kt == 2:
            idx_k2.append(r.index)
            k2_a.append(r.rtdat[0])
            k2_b.append(r.rtdat[1])
        elif kt == 3:
            idx_k3.append(r.index)
            k3_a.append(r.rtdat[0])
            k3_c.append(r.rtdat[2])
        elif kt == 4:
            idx_k4.append(r.index)
            k4_a.append(r.rtdat[0])
            k4_b.append(r.rtdat[1])
            k4_c.append(r.rtdat[2])
        elif kt == 5:
            assert r.ref_index is not None
            idiff = r.iorder - mech.reactions[r.ref_index].iorder
            k5_raw.append((r.index, r.ref_index, 1.0 / r.rtdat[0], -r.rtdat[1], idiff))
        elif kt == 6:
            assert r.ref_index is not None
            k6_raw.append((r.index, r.ref_index, r.rtdat[0]))
        elif kt == 8:
            assert r.rfdat is not None
            idx_k8.append(r.index)
            # A0, C0, A2, C2, A3, C3
            k8_params.append(
                (r.rtdat[0], r.rtdat[1], r.rtdat[2], r.rfdat[0], r.rfdat[1], r.rfdat[2])
            )
        elif kt == 9:
            assert r.rfdat is not None
            idx_k9.append(r.index)
            # A1, B1, C1, A2, B2, C2, D1, D2 (general FALLOFF_T11; reduces to T09 when B1=B2=D1=0)
            k9_params.append(
                (
                    r.rtdat[0],
                    r.rfdat[1],
                    r.rtdat[1],
                    r.rtdat[2],
                    r.rfdat[2],
                    r.rfdat[0],
                    r.rfdat[3],
                    r.rfdat[4],
                )
            )
        elif kt == 10:
            assert r.rfdat is not None
            idx_k10.append(r.index)
            # A0, C0, B0, A1, C1, B1, N, Fc (matching FALLOFF_T10 arguments)
            k10_params.append(
                (
                    r.rtdat[0],
                    r.rtdat[2],
                    r.rtdat[1],
                    r.rfdat[0],
                    r.rfdat[2],
                    r.rfdat[1],
                    r.rfdat[4],
                    r.rfdat[3],
                )
            )
        elif kt == 12:
            assert r.rfdat is not None
            idx_k12.append(r.index)
            # A1, B1, A2, B2, A3
            k12_params.append(
                (r.rtdat[0], r.rfdat[0], r.rtdat[1], r.rfdat[1], r.rtdat[2])
            )
        else:
            raise NotImplementedError(f"Unsupported CMAQ KTYPE={kt} in <{r.label}>")

    # Group KTYPE=5 and KTYPE=6 into topological levels.
    k5_set = {dst for dst, _, _, _, _ in k5_raw}
    k6_set = {dst for dst, _, _ in k6_raw}
    resolved: set[int] = set(range(mech.n_reactions)) - k5_set - k6_set

    rem5 = list(k5_raw)
    k5_levels: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    while rem5:
        ready5 = [item for item in rem5 if item[1] in resolved]
        if not ready5:
            raise ValueError("Cyclic E<label> equilibrium rate reference detected")
        k5_levels.append(
            (
                np.array([x[0] for x in ready5], dtype=np.int32),
                np.array([x[1] for x in ready5], dtype=np.int32),
                np.array([x[2] for x in ready5], dtype=np.float64),
                np.array([x[3] for x in ready5], dtype=np.float64),
                np.array([x[4] for x in ready5], dtype=np.int32),
            )
        )
        for x in ready5:
            resolved.add(x[0])
        rem5 = [item for item in rem5 if item[0] not in resolved]

    remaining = list(k6_raw)
    k6_levels: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    while remaining:
        ready = [item for item in remaining if item[1] in resolved]
        if not ready:
            raise ValueError("Cyclic K<label> rate reference detected")
        k6_levels.append(
            (
                np.array([x[0] for x in ready], dtype=np.int32),
                np.array([x[1] for x in ready], dtype=np.int32),
                np.array([x[2] for x in ready], dtype=np.float64),
            )
        )
        for x in ready:
            resolved.add(x[0])
        remaining = [item for item in remaining if item[0] not in resolved]

    return RateTable(
        n_reactions=mech.n_reactions,
        n_photab=len(mech.photab),
        n_hetero=len(mech.hetero),
        kunits=mech.kunits,
        iorder=np.array([r.iorder for r in mech.reactions], dtype=np.int32),
        idx_het=np.array(idx_het, dtype=np.int32),
        het_tab=np.array(het_tab, dtype=np.int32),
        het_scale=np.array(het_scale, dtype=np.float64),
        idx_phot=np.array(idx_phot, dtype=np.int32),
        phot_tab=np.array(phot_tab, dtype=np.int32),
        phot_scale=np.array(phot_scale, dtype=np.float64),
        idx_k1=np.array(idx_k1, dtype=np.int32),
        k1_a=np.array(k1_a, dtype=np.float64),
        idx_k2=np.array(idx_k2, dtype=np.int32),
        k2_a=np.array(k2_a, dtype=np.float64),
        k2_b=np.array(k2_b, dtype=np.float64),
        idx_k3=np.array(idx_k3, dtype=np.int32),
        k3_a=np.array(k3_a, dtype=np.float64),
        k3_c=np.array(k3_c, dtype=np.float64),
        idx_k4=np.array(idx_k4, dtype=np.int32),
        k4_a=np.array(k4_a, dtype=np.float64),
        k4_b=np.array(k4_b, dtype=np.float64),
        k4_c=np.array(k4_c, dtype=np.float64),
        idx_k8=np.array(idx_k8, dtype=np.int32),
        k8_params=np.array(k8_params, dtype=np.float64).reshape(-1, 6),
        idx_k9=np.array(idx_k9, dtype=np.int32),
        k9_params=np.array(k9_params, dtype=np.float64).reshape(-1, 8),
        idx_k10=np.array(idx_k10, dtype=np.int32),
        k10_params=np.array(k10_params, dtype=np.float64).reshape(-1, 8),
        idx_k12=np.array(idx_k12, dtype=np.int32),
        k12_params=np.array(k12_params, dtype=np.float64).reshape(-1, 5),
        k5_levels=tuple(k5_levels),
        k6_levels=tuple(k6_levels),
        idx_m=np.array(mech.const_rxn_indices("M"), dtype=np.int32),
        idx_o2=np.array(mech.const_rxn_indices("O2"), dtype=np.int32),
        idx_n2=np.array(mech.const_rxn_indices("N2"), dtype=np.int32),
        idx_h2o=np.array(mech.const_rxn_indices("H2O"), dtype=np.int32),
        idx_h2=np.array(mech.const_rxn_indices("H2"), dtype=np.int32),
        idx_ch4=np.array(mech.const_rxn_indices("CH4"), dtype=np.int32),
        atm_air=mech.constants.get("ATM_AIR", 1.0e6),
        atm_o2=mech.constants.get("ATM_O2", 2.095e5),
        atm_n2=mech.constants.get("ATM_N2", 7.808e5),
        atm_h2=mech.constants.get("ATM_H2", 0.56),
        atm_ch4=mech.constants.get("ATM_CH4", 1.85),
    )


def _unit_conv(iorder: np.ndarray, sfact: jax.Array, cfact: jax.Array, cfact_squ: jax.Array) -> jax.Array:
    """Return CMAQ unit conversion factor (SFACT, CFACT, or CFACT_SQU) per reaction."""
    factors = jnp.stack([jnp.ones_like(sfact), sfact, cfact, cfact_squ])
    return factors[iorder]


def calc_rconst(
    table: RateTable,
    temp: jax.Array | float,
    pres: jax.Array | float,
    h2o: jax.Array | float,
    rj: jax.Array,
    het: jax.Array | None = None,
    seawater: jax.Array | float = 0.0,
    lsunlight: jax.Array | bool = True,
) -> jax.Array:
    """Compute all reaction rate constants `rki` (shape `(n_reactions,)`) for a single cell.

    Use `jax.vmap(calc_rconst, in_axes=(None, 0, 0, 0, 0, 0, 0, 0))` for batched cells.
    """
    temp = jnp.asarray(temp, dtype=jnp.float64)
    pres = jnp.asarray(pres, dtype=jnp.float64)
    h2o = jnp.asarray(h2o, dtype=jnp.float64)
    rj = jnp.asarray(rj, dtype=jnp.float64)
    seawater = jnp.asarray(seawater, dtype=jnp.float64)
    lsunlight = jnp.asarray(lsunlight, dtype=jnp.bool_)
    if het is None:
        het = jnp.zeros((table.n_hetero,), dtype=jnp.float64)
    else:
        het = jnp.asarray(het, dtype=jnp.float64)

    inv_temp = 1.0 / temp
    cair = 1.0e6 * COEF1 * pres * inv_temp
    sfact = jnp.asarray(SFACT, dtype=jnp.float64)
    cfact = 6.0e-5 * cair
    cfact_squ = 6.0e-11 * cair * cair
    tempot300 = temp * TI300

    conv = _unit_conv(table.iorder, sfact, cfact, cfact_squ)
    rki = jnp.zeros((table.n_reactions,), dtype=jnp.float64)

    # KTYPE 0: Photolysis (zeroed when lsunlight is False)
    if len(table.idx_phot) > 0:
        k_phot = jnp.where(lsunlight, table.phot_scale * rj[table.phot_tab], 0.0)
        rki = rki.at[table.idx_phot].set(k_phot)

    # KTYPE -1: Heterogeneous reactions
    if len(table.idx_het) > 0:
        rki = rki.at[table.idx_het].set(table.het_scale * het[table.het_tab])

    # KTYPE 1: Constant
    if len(table.idx_k1) > 0:
        rki = rki.at[table.idx_k1].set(table.k1_a * conv[table.idx_k1])

    # KTYPE 2: Power of T/300
    if len(table.idx_k2) > 0:
        k2 = table.k2_a * (tempot300 ** table.k2_b)
        rki = rki.at[table.idx_k2].set(k2 * conv[table.idx_k2])

    # KTYPE 3: Arrhenius A * exp(C / T)
    if len(table.idx_k3) > 0:
        k3 = table.k3_a * jnp.exp(table.k3_c * inv_temp)
        rki = rki.at[table.idx_k3].set(k3 * conv[table.idx_k3])

    # KTYPE 4: Modified Arrhenius A * exp(C / T) * (T/300)^B
    if len(table.idx_k4) > 0:
        k4 = table.k4_a * jnp.exp(table.k4_c * inv_temp) * (tempot300 ** table.k4_b)
        rki = rki.at[table.idx_k4].set(k4 * conv[table.idx_k4])

    # KTYPE 8: FALLOFF_T08 (%2, e.g. HNO3 + OH)
    if len(table.idx_k8) > 0:
        a0, c0, a2, c2, a3, c3 = [table.k8_params[:, i] for i in range(6)]
        k0 = a0 * jnp.exp(c0 * inv_temp)
        k2_ = a2 * jnp.exp(c2 * inv_temp)
        k3_ = a3 * jnp.exp(c3 * inv_temp) * cair
        k8 = k0 + k3_ / (1.0 + k3_ / k2_)
        rki = rki.at[table.idx_k8].set(k8 * conv[table.idx_k8])

    # KTYPE 9: FALLOFF_T09 / FALLOFF_T11 (%3, e.g. HO2 + HO2, CO + OH, CRACMM3)
    if len(table.idx_k9) > 0:
        a1, b1, c1, a2, b2, c2, d1, d2 = [table.k9_params[:, i] for i in range(8)]
        k9 = (
            a1 * jnp.exp(c1 * inv_temp) * (tempot300 ** b1)
            + a2 * jnp.exp(c2 * inv_temp) * (tempot300 ** b2) * cair
            + d1 * jnp.exp(d2 * inv_temp)
        )
        rki = rki.at[table.idx_k9].set(k9 * conv[table.idx_k9])

    # KTYPE 10: FALLOFF_T10 (Troe falloff)
    if len(table.idx_k10) > 0:
        a0, c0, b0, a1, c1, b1, ce, cf = [table.k10_params[:, i] for i in range(8)]
        k0 = a0 * cair * jnp.exp(c0 * inv_temp) * (tempot300 ** b0)
        k1 = a1 * jnp.exp(c1 * inv_temp) * (tempot300 ** b1)
        kend = 1.0 / (1.0 + ((1.0 / ce) * jnp.log10(k0 / k1)) ** 2)
        k10 = (k0 / (1.0 + k0 / k1)) * (cf ** kend)
        rki = rki.at[table.idx_k10].set(k10 * conv[table.idx_k10])

    # KTYPE 12: HALOGEN_FALLOFF (%H, active when lsunlight and seawater > 0.001)
    if len(table.idx_k12) > 0:
        a1, b1, a2, b2, a3 = [table.k12_params[:, i] for i in range(5)]
        k_hal = jnp.minimum(a3, a1 * jnp.exp(b1 * pres) + a2 * jnp.exp(b2 * pres))
        active = lsunlight & (seawater > 0.001)
        k12 = jnp.where(active, seawater * conv[table.idx_k12] * k_hal, 0.0)
        rki = rki.at[table.idx_k12].set(k12)

    # KTYPE 5: Equilibrium reverse reactions (*E<label>)
    rfact = 1.0e6 / cair
    for dst, src, inv_a, neg_e, idiff in table.k5_levels:
        conv_diff = rfact ** (-idiff.astype(jnp.float64))
        rki = rki.at[dst].set(conv_diff * rki[src] * inv_a * jnp.exp(neg_e * inv_temp))

    # KTYPE 6: Rate multiples (*K<label>), resolved in topological order
    for dst, src, scale in table.k6_levels:
        rki = rki.at[dst].set(scale * rki[src])

    # Post-multiply by constant / background species concentrations (in ppm)
    if len(table.idx_m) > 0:
        rki = rki.at[table.idx_m].multiply(table.atm_air, unique_indices=True)
    if len(table.idx_o2) > 0:
        rki = rki.at[table.idx_o2].multiply(table.atm_o2, unique_indices=True)
    if len(table.idx_n2) > 0:
        rki = rki.at[table.idx_n2].multiply(table.atm_n2, unique_indices=True)
    if len(table.idx_h2o) > 0:
        rki = rki.at[table.idx_h2o].multiply(h2o, unique_indices=True)
    if len(table.idx_h2) > 0:
        rki = rki.at[table.idx_h2].multiply(table.atm_h2, unique_indices=True)
    if len(table.idx_ch4) > 0:
        rki = rki.at[table.idx_ch4].multiply(table.atm_ch4, unique_indices=True)

    return rki
