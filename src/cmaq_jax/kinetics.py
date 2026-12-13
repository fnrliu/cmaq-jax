"""Vectorized reaction rates, ODE tendencies dC/dt, and analytic Jacobian in JAX."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .mechparse.ir import Mechanism


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "stoich",
        "stoich_rows",
        "stoich_cols",
        "stoich_vals",
        "stoich_s_cols",
        "stoich_s_vals",
        "stoich_b_cols",
        "stoich_b_vals",
        "stoich_out_perm",
        "rxn_inv_perm",
        "idx_r0",
        "idx_r1",
        "r1_s0",
        "idx_r2",
        "r2_s0",
        "r2_s1",
        "idx_r3",
        "r3_s0",
        "r3_s1",
        "r3_s2",
    ],
    meta_fields=["n_species", "n_reactions", "stoich_n_zero"],
)
@dataclass(frozen=True)
class KineticsTable:
    """JAX PyTree of stoichiometry and reactant-index tables for fast kinetics."""

    n_species: int
    n_reactions: int
    stoich_n_zero: int

    # Net stoichiometry matrix S[i, r] = prod_coeff(i, r) - loss_count(i, r)
    stoich: jax.Array  # (n_species, n_reactions), float64
    # Row-sorted sparse COO representation of `stoich`
    stoich_rows: jax.Array  # (nnz_stoich,), int32, sorted non-decreasing
    stoich_cols: jax.Array  # (nnz_stoich,), int32
    stoich_vals: jax.Array  # (nnz_stoich,), float64
    # Zero-scatter 2-bucket padded gather-sum tables for deterministic GPU tendencies
    stoich_s_cols: jax.Array  # (n_small, max_small_deg), int32
    stoich_s_vals: jax.Array  # (n_small, max_small_deg), float64
    stoich_b_cols: jax.Array  # (n_big, max_big_deg), int32
    stoich_b_vals: jax.Array  # (n_big, max_big_deg), float64
    stoich_out_perm: jax.Array  # (n_species,), int32
    # Inverse permutation mapping concatenated [r0, r1, r2, r3] -> reaction index 0..n_reactions-1
    rxn_inv_perm: jax.Array  # (n_reactions,), int32

    # Reactions grouped by number of active ODE reactants (0, 1, 2, or 3)
    idx_r0: jax.Array  # (n0,)
    idx_r1: jax.Array  # (n1,)
    r1_s0: jax.Array  # (n1,)
    idx_r2: jax.Array  # (n2,)
    r2_s0: jax.Array  # (n2,)
    r2_s1: jax.Array  # (n2,)
    idx_r3: jax.Array  # (n3,)
    r3_s0: jax.Array  # (n3,)
    r3_s1: jax.Array  # (n3,)
    r3_s2: jax.Array  # (n3,)


def build_kinetics_table(mech: Mechanism) -> KineticsTable:
    """Compile a `Mechanism` IR into stoichiometry and reactant lookup tables."""
    spc_map = mech.species_index
    n_spc = mech.n_species
    n_rxn = mech.n_reactions

    stoich = np.zeros((n_spc, n_rxn), dtype=np.float64)
    idx_r0: list[int] = []
    idx_r1, r1_s0 = [], []
    idx_r2, r2_s0, r2_s1 = [], [], []
    idx_r3, r3_s0, r3_s1, r3_s2 = [], [], [], []

    for r in mech.reactions:
        i = r.index
        r_indices = [spc_map[s] for s in r.reactants]
        for s_idx in r_indices:
            stoich[s_idx, i] -= 1.0
        for coeff, spc in r.products:
            stoich[spc_map[spc], i] += coeff

        nr = len(r_indices)
        if nr == 0:
            idx_r0.append(i)
        elif nr == 1:
            idx_r1.append(i)
            r1_s0.append(r_indices[0])
        elif nr == 2:
            idx_r2.append(i)
            r2_s0.append(r_indices[0])
            r2_s1.append(r_indices[1])
        elif nr == 3:
            idx_r3.append(i)
            r3_s0.append(r_indices[0])
            r3_s1.append(r_indices[1])
            r3_s2.append(r_indices[2])
        else:
            raise ValueError(f"Reaction <{r.label}> has {nr} active reactants (>3)")

    s_rows, s_cols = np.nonzero(stoich)
    s_vals = stoich[s_rows, s_cols].astype(np.float64)

    # Pack 2-bucket padded gather-sum tables so forward `tendencies` has zero scatters
    # (deterministic summation order on GPU, no atomicAdd contention).
    small_thresh = 12
    row_entries: list[list[tuple[int, float]]] = [[] for _ in range(n_spc)]
    for rr, cc, vv in zip(s_rows, s_cols, s_vals):
        row_entries[int(rr)].append((int(cc), float(vv)))

    small_ids = [i for i, e in enumerate(row_entries) if 0 < len(e) <= small_thresh]
    big_ids = [i for i, e in enumerate(row_entries) if len(e) > small_thresh]
    zero_ids = [i for i, e in enumerate(row_entries) if len(e) == 0]

    max_s = max((len(row_entries[i]) for i in small_ids), default=0)
    max_b = max((len(row_entries[i]) for i in big_ids), default=0)
    s_c = np.zeros((len(small_ids), max_s), dtype=np.int32)
    s_v = np.zeros((len(small_ids), max_s), dtype=np.float64)
    for k, i in enumerate(small_ids):
        for m, (cc, vv) in enumerate(row_entries[i]):
            s_c[k, m] = cc
            s_v[k, m] = vv

    b_c = np.zeros((len(big_ids), max_b), dtype=np.int32)
    b_v = np.zeros((len(big_ids), max_b), dtype=np.float64)
    for k, i in enumerate(big_ids):
        for m, (cc, vv) in enumerate(row_entries[i]):
            b_c[k, m] = cc
            b_v[k, m] = vv

    out_perm = np.zeros((n_spc,), dtype=np.int32)
    for k, i in enumerate(small_ids):
        out_perm[i] = k
    off_b = len(small_ids)
    for k, i in enumerate(big_ids):
        out_perm[i] = off_b + k
    zero_slot = off_b + len(big_ids)
    for i in zero_ids:
        out_perm[i] = zero_slot

    rxn_order = np.concatenate(
        [
            np.array(idx_r0, dtype=np.int32),
            np.array(idx_r1, dtype=np.int32),
            np.array(idx_r2, dtype=np.int32),
            np.array(idx_r3, dtype=np.int32),
        ]
    )
    rxn_inv_perm = np.argsort(rxn_order).astype(np.int32)

    return KineticsTable(
        n_species=n_spc,
        n_reactions=n_rxn,
        stoich_n_zero=len(zero_ids),
        stoich=stoich,
        stoich_rows=s_rows.astype(np.int32),
        stoich_cols=s_cols.astype(np.int32),
        stoich_vals=s_vals,
        stoich_s_cols=s_c,
        stoich_s_vals=s_v,
        stoich_b_cols=b_c,
        stoich_b_vals=b_v,
        stoich_out_perm=out_perm,
        rxn_inv_perm=rxn_inv_perm,
        idx_r0=np.array(idx_r0, dtype=np.int32),
        idx_r1=np.array(idx_r1, dtype=np.int32),
        r1_s0=np.array(r1_s0, dtype=np.int32),
        idx_r2=np.array(idx_r2, dtype=np.int32),
        r2_s0=np.array(r2_s0, dtype=np.int32),
        r2_s1=np.array(r2_s1, dtype=np.int32),
        idx_r3=np.array(idx_r3, dtype=np.int32),
        r3_s0=np.array(r3_s0, dtype=np.int32),
        r3_s1=np.array(r3_s1, dtype=np.int32),
        r3_s2=np.array(r3_s2, dtype=np.int32),
    )


def reaction_rates(ktab: KineticsTable, conc: jax.Array, rki: jax.Array) -> jax.Array:
    """Compute reaction rates ``rxrat`` from species concentrations and rate constants.

    Args:
        ktab: Compiled ``KineticsTable``.
        conc: Species mixing ratios, shape ``(n_species,)`` ``[ppm]``.
        rki: Reaction rate constants, shape ``(n_reactions,)`` ``[ppm^(1-n) min^-1]``.

    Returns:
        Reaction rates ``rxrat``, shape ``(n_reactions,)`` ``[ppm min^-1]``.
    """
    parts = []
    if len(ktab.idx_r0) > 0:
        parts.append(rki[ktab.idx_r0])
    if len(ktab.idx_r1) > 0:
        parts.append(rki[ktab.idx_r1] * conc[ktab.r1_s0])
    if len(ktab.idx_r2) > 0:
        parts.append(rki[ktab.idx_r2] * conc[ktab.r2_s0] * conc[ktab.r2_s1])
    if len(ktab.idx_r3) > 0:
        parts.append(
            rki[ktab.idx_r3] * conc[ktab.r3_s0] * conc[ktab.r3_s1] * conc[ktab.r3_s2]
        )
    if not parts:
        return jnp.zeros((ktab.n_reactions,), dtype=jnp.float64)
    return jnp.concatenate(parts, axis=0)[ktab.rxn_inv_perm]


def tendencies(ktab: KineticsTable, conc: jax.Array, rki: jax.Array) -> jax.Array:
    """Compute species tendencies ``dC/dt`` via zero-scatter 2-bucket padded gather-sum.

    Avoids both the dense ``(n_species, n_reactions)`` GEMM (~97% zeros on
    CB6r5/CRACMM) and non-deterministic GPU ``atomicAdd`` scatters from
    ``segment_sum``, while remaining bit-accurate and natively differentiable
    for 1st- and 2nd-order AD.

    Args:
        ktab: Compiled ``KineticsTable``.
        conc: Species mixing ratios, shape ``(n_species,)`` ``[ppm]``.
        rki: Reaction rate constants, shape ``(n_reactions,)`` ``[ppm^(1-n) min^-1]``.

    Returns:
        Species tendencies ``dC/dt``, shape ``(n_species,)`` ``[ppm min^-1]``.
    """
    rxrat = reaction_rates(ktab, conc, rki)
    if len(ktab.stoich_rows) == 0:
        return jnp.zeros((ktab.n_species,), dtype=jnp.float64)
    parts = []
    if ktab.stoich_s_cols.shape[0] > 0:
        parts.append(
            jnp.sum(
                jnp.asarray(ktab.stoich_s_vals, dtype=jnp.float64) * rxrat[ktab.stoich_s_cols],
                axis=-1,
            )
        )
    if ktab.stoich_b_cols.shape[0] > 0:
        parts.append(
            jnp.sum(
                jnp.asarray(ktab.stoich_b_vals, dtype=jnp.float64) * rxrat[ktab.stoich_b_cols],
                axis=-1,
            )
        )
    if ktab.stoich_n_zero > 0:
        parts.append(jnp.zeros((1,), dtype=jnp.float64))
    return jnp.concatenate(parts, axis=0)[ktab.stoich_out_perm]


def jacobian(ktab: KineticsTable, conc: jax.Array, rki: jax.Array) -> jax.Array:
    """Compute analytic Jacobian `J[i, j] = d(dC_i/dt)/dC_j` (1/min, shape `(n_species, n_species)`)."""
    dr_dc = jnp.zeros((ktab.n_reactions, ktab.n_species), dtype=jnp.float64)

    if len(ktab.idx_r1) > 0:
        dr_dc = dr_dc.at[ktab.idx_r1, ktab.r1_s0].add(rki[ktab.idx_r1])

    if len(ktab.idx_r2) > 0:
        k2 = rki[ktab.idx_r2]
        dr_dc = dr_dc.at[ktab.idx_r2, ktab.r2_s0].add(k2 * conc[ktab.r2_s1])
        dr_dc = dr_dc.at[ktab.idx_r2, ktab.r2_s1].add(k2 * conc[ktab.r2_s0])

    if len(ktab.idx_r3) > 0:
        k3 = rki[ktab.idx_r3]
        c0 = conc[ktab.r3_s0]
        c1 = conc[ktab.r3_s1]
        c2 = conc[ktab.r3_s2]
        dr_dc = dr_dc.at[ktab.idx_r3, ktab.r3_s0].add(k3 * c1 * c2)
        dr_dc = dr_dc.at[ktab.idx_r3, ktab.r3_s1].add(k3 * c0 * c2)
        dr_dc = dr_dc.at[ktab.idx_r3, ktab.r3_s2].add(k3 * c0 * c1)

    return jnp.asarray(ktab.stoich, dtype=jnp.float64) @ dr_dc
