"""Static Markowitz-reordered Sparse Jacobian Assembly + Zero-Scatter Block-DAG Sparse LU in pure JAX.

Exploits the ~93% sparsity of atmospheric chemical Jacobians (e.g., CB6r5:
1,626 nonzeros out of 24,025 dense entries) with DAG level-scheduled prefix
elimination, padded 2D gather-sum updates (ZERO ``stablehlo.scatter`` /
``atomicAdd`` ops), and an optional batched dense Schur-complement tail solver.
Never allocates a dense ``(n, n)`` matrix in the sparse path. All operations
are pure JAX array ops (``jit``, ``vmap``, ``jvp``, ``grad``, and 2nd-order HVP
compatible).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..kinetics import KineticsTable
from ..mechparse.ir import Mechanism


@dataclass(frozen=True)
class SparseLUPattern:
    """Symbolic Markowitz-reordered sparse Jacobian + LU schedule."""

    n: int
    nnz: int
    perm: np.ndarray  # (n,) new_idx -> old_idx
    inv_perm: np.ndarray  # (n,) old_idx -> new_idx
    orig_rows: np.ndarray  # (nnz,)
    orig_cols: np.ndarray  # (nnz,)
    diag_idx: np.ndarray  # (n,) position of diagonal (k, k) in `val`

    # Direct sparse Jacobian assembly tables (kept for inspection/compatibility):
    jac_val_idx: np.ndarray  # (n_terms,)
    jac_pd_idx: np.ndarray  # (n_terms,)
    jac_stoich: np.ndarray  # (n_terms,)
    # Zero-scatter 2-bucket padded gather-sum tables for `assemble_sparse_ros3_matrix`:
    # (pd_small: (Us, Ks), stoich_small: (Us, Ks), pd_big: (Ub, Kb), stoich_big: (Ub, Kb),
    #  n_fill_zeros: int, out_perm: (nnz,), diag_mask: (nnz,) float64)
    jac_gather: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray
    ]
    # Zero-scatter 2-bucket padded gather-sum tables for `sparse_matvec`:
    # (val_small, col_small, mask_small, val_big, col_big, mask_big, n_zero_rows, out_perm)
    mv_gather: tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
        np.ndarray,
    ]

    # Pivot elimination steps (only pivots with non-empty L column):
    # Each tuple: (k, l_val_idx, upd_dst_idx, upd_l_local_idx, upd_u_val_idx)
    factor_steps: tuple[
        tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...
    ]

    # Forward substitution steps (L is unit lower triangular):
    # Each tuple: (k, l_rows, l_val_idx)
    fwd_steps: tuple[tuple[int, np.ndarray, np.ndarray], ...]

    # Backward substitution steps (U is upper triangular, k from n-1 down to 0):
    # Each tuple: (k, u_cols, u_val_idx, diag_val_idx)
    bwd_steps: tuple[tuple[int, np.ndarray, np.ndarray, int], ...]

    # Block-DAG schedule: sparse prefix [0 .. n_prefix-1] + dense Schur tail [n_prefix .. n-1]
    n_prefix: int
    tail_m: int
    # Zero-scatter factor DAG levels on prefix [0 .. n_prefix-1]:
    # Each tuple: (l_val_idx, l_diag_idx, l_is_target, l_slot,
    #              upd_l_2d, upd_u_2d, upd_mask_2d, upd_dst_slot)
    factor_levels: tuple[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ],
        ...,
    ]
    # Zero-scatter forward substitution DAG levels on L11 (levels >= 1):
    # Each tuple: (val_2d, col_2d, mask_2d, dst_slot)
    fwd_levels: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]
    # Zero-scatter transpose backward substitution DAG levels on L11^T:
    # Each tuple: (val_2d, row_2d, mask_2d, dst_slot)
    fwd_t_levels: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]
    # Zero-scatter backward substitution DAG levels on U11 (levels 0 .. L_bwd):
    # Each tuple: (diag_mask, diag_val_full, off_val_2d, off_col_2d, off_mask_2d, off_dst_slot)
    bwd_levels: tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...
    ]
    # Zero-scatter transpose forward substitution DAG levels on U11^T:
    # Each tuple: (diag_mask, diag_val_full, off_val_2d, off_row_2d, off_mask_2d, off_dst_slot)
    bwd_t_levels: tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...
    ]
    # Zero-scatter prefix-tail coupling blocks (L21, U12, L21^T, U12^T):
    # Each tuple: (val_2d, src_2d, mask_2d, dst_slot)
    l21_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    u12_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    l21_t_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    u12_t_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    # Zero-scatter 2D gather tables for trailing (tail_m, tail_m) Schur complement S22
    tail_val_2d: np.ndarray  # (tail_m, tail_m) int32
    tail_present_2d: np.ndarray  # (tail_m, tail_m) bool


SparseLUFactors = jax.Array | tuple[jax.Array, tuple[jax.Array, jax.Array]]


def _pack_gather_sub(
    dst: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    arr_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack ``arr[dst] -= a[a_idx] * b[b_idx]`` into a zero-scatter padded 2D gather-sum.

    Returns ``(a_2d, b_2d, mask_2d, dst_slot)`` where ``a_2d, b_2d`` have shape ``(U, K)``,
    ``mask_2d`` has shape ``(U, K)`` (bool), and ``dst_slot`` has shape ``(arr_len,)``
    mapping each output element to ``0..U-1`` (active) or ``U`` (zero padding slot).
    """
    dst_a = np.asarray(dst, dtype=np.int32)
    if len(dst_a) == 0:
        return (
            np.zeros((0, 0), dtype=np.int32),
            np.zeros((0, 0), dtype=np.int32),
            np.zeros((0, 0), dtype=bool),
            np.zeros(0, dtype=np.int32),
        )
    a_a = np.asarray(a_idx, dtype=np.int32)
    b_a = np.asarray(b_idx, dtype=np.int32)
    order = np.argsort(dst_a, kind="stable")
    dst_s, a_s, b_s = dst_a[order], a_a[order], b_a[order]
    uniq_dst, counts = np.unique(dst_s, return_counts=True)
    u_cnt = len(uniq_dst)
    k_max = int(counts.max())

    a_2d = np.zeros((u_cnt, k_max), dtype=np.int32)
    b_2d = np.zeros((u_cnt, k_max), dtype=np.int32)
    mask_2d = np.zeros((u_cnt, k_max), dtype=bool)
    pos = 0
    for u_i, cnt in enumerate(counts):
        c = int(cnt)
        a_2d[u_i, :c] = a_s[pos : pos + c]
        b_2d[u_i, :c] = b_s[pos : pos + c]
        mask_2d[u_i, :c] = True
        pos += c

    dst_slot = np.full((arr_len,), u_cnt, dtype=np.int32)
    dst_slot[uniq_dst] = np.arange(u_cnt, dtype=np.int32)
    return a_2d, b_2d, mask_2d, dst_slot


def _apply_gather_sub(
    arr: jax.Array,
    a: jax.Array,
    b: jax.Array,
    a_2d: np.ndarray,
    b_2d: np.ndarray,
    mask_2d: np.ndarray,
    dst_slot: np.ndarray,
) -> jax.Array:
    """Apply ``arr[dst] -= sum(a[a_idx] * b[b_idx])`` with ZERO ``stablehlo.scatter`` ops."""
    if a_2d.shape[0] == 0:
        return arr
    if a_2d.shape[1] == 1:
        delta = a[a_2d[:, 0]] * b[b_2d[:, 0]]
    else:
        terms = a[a_2d] * b[b_2d]
        delta = jnp.sum(jnp.where(mask_2d, terms, 0.0), axis=-1)
    ext = jnp.concatenate([delta, jnp.zeros((1,), dtype=arr.dtype)], axis=0)
    return arr - ext[dst_slot]


def _pack_two_bucket_weighted_gather(
    dst: np.ndarray,
    src_idx: np.ndarray,
    weights: np.ndarray,
    arr_len: int,
    small_thresh: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Pack ``out[dst] = sum(weights * src[src_idx])`` into 2 zero-scatter padded buckets."""
    dst_a = np.asarray(dst, dtype=np.int32)
    src_a = np.asarray(src_idx, dtype=np.int32)
    w_a = np.asarray(weights, dtype=np.float64)
    if len(dst_a) == 0:
        return (
            np.zeros((0, 0), dtype=np.int32),
            np.zeros((0, 0), dtype=np.float64),
            np.zeros((0, 0), dtype=np.int32),
            np.zeros((0, 0), dtype=np.float64),
            arr_len,
            np.zeros((arr_len,), dtype=np.int32),
        )
    order = np.argsort(dst_a, kind="stable")
    dst_s, src_s, w_s = dst_a[order], src_a[order], w_a[order]
    uniq_dst, counts = np.unique(dst_s, return_counts=True)

    small_ids, big_ids = [], []
    small_slices, big_slices = [], []
    pos = 0
    for d_i, cnt in zip(uniq_dst, counts):
        c = int(cnt)
        sl = (pos, pos + c)
        if c <= small_thresh:
            small_ids.append(int(d_i))
            small_slices.append(sl)
        else:
            big_ids.append(int(d_i))
            big_slices.append(sl)
        pos += c

    def _build_bucket(slices: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        if not slices:
            return np.zeros((0, 0), dtype=np.int32), np.zeros((0, 0), dtype=np.float64)
        k_max = max(e - s for s, e in slices)
        idx_2d = np.zeros((len(slices), k_max), dtype=np.int32)
        w_2d = np.zeros((len(slices), k_max), dtype=np.float64)
        for row_i, (s, e) in enumerate(slices):
            c = e - s
            idx_2d[row_i, :c] = src_s[s:e]
            w_2d[row_i, :c] = w_s[s:e]
        return idx_2d, w_2d

    s_idx, s_w = _build_bucket(small_slices)
    b_idx, b_w = _build_bucket(big_slices)

    n_small, n_big = len(small_ids), len(big_ids)
    has_fill = (n_small + n_big) < arr_len
    n_fill = 1 if has_fill else 0
    out_perm = np.full((arr_len,), n_small + n_big, dtype=np.int32)
    for loc, d_i in enumerate(small_ids):
        out_perm[d_i] = loc
    for loc, d_i in enumerate(big_ids):
        out_perm[d_i] = n_small + loc
    return s_idx, s_w, b_idx, b_w, n_fill, out_perm


def _pack_two_bucket_matvec(
    rows: np.ndarray,
    val_idx: np.ndarray,
    cols: np.ndarray,
    n_rows: int,
    small_thresh: int = 12,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray
]:
    """Pack ``out[rows] = sum(sp_mat[val_idx] * vec[cols])`` into 2 zero-scatter padded buckets."""
    r_a = np.asarray(rows, dtype=np.int32)
    v_a = np.asarray(val_idx, dtype=np.int32)
    c_a = np.asarray(cols, dtype=np.int32)
    order = np.argsort(r_a, kind="stable")
    r_s, v_s, c_s = r_a[order], v_a[order], c_a[order]
    uniq_r, counts = np.unique(r_s, return_counts=True)

    small_ids, big_ids = [], []
    small_slices, big_slices = [], []
    pos = 0
    for ri, cnt in zip(uniq_r, counts):
        c = int(cnt)
        sl = (pos, pos + c)
        if c <= small_thresh:
            small_ids.append(int(ri))
            small_slices.append(sl)
        else:
            big_ids.append(int(ri))
            big_slices.append(sl)
        pos += c

    def _build_bucket(
        slices: list[tuple[int, int]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not slices:
            return (
                np.zeros((0, 0), dtype=np.int32),
                np.zeros((0, 0), dtype=np.int32),
                np.zeros((0, 0), dtype=bool),
            )
        k_max = max(e - s for s, e in slices)
        v_2d = np.zeros((len(slices), k_max), dtype=np.int32)
        c_2d = np.zeros((len(slices), k_max), dtype=np.int32)
        m_2d = np.zeros((len(slices), k_max), dtype=bool)
        for row_i, (s, e) in enumerate(slices):
            cnt_i = e - s
            v_2d[row_i, :cnt_i] = v_s[s:e]
            c_2d[row_i, :cnt_i] = c_s[s:e]
            m_2d[row_i, :cnt_i] = True
        return v_2d, c_2d, m_2d

    vs, cs, ms = _build_bucket(small_slices)
    vb, cb, mb = _build_bucket(big_slices)
    n_small, n_big = len(small_ids), len(big_ids)
    n_zero = 1 if (n_small + n_big) < n_rows else 0
    out_perm = np.full((n_rows,), n_small + n_big, dtype=np.int32)
    for loc, ri in enumerate(small_ids):
        out_perm[ri] = loc
    for loc, ri in enumerate(big_ids):
        out_perm[ri] = n_small + loc
    return vs, cs, ms, vb, cb, mb, n_zero, out_perm


def build_sparse_lu_pattern(
    mech: Mechanism,
    ktab: KineticsTable,
    *,
    max_tail_m: int = 32,
) -> SparseLUPattern:
    """Compute Markowitz minimum-degree permutation, sparse assembly, and LU schedule."""
    n = ktab.n_species
    adj = np.eye(n, dtype=bool)
    stoich = np.asarray(ktab.stoich)
    spc_map = mech.species_index

    for r in mech.reactions:
        r_idx = [spc_map[s] for s in r.reactants]
        affected = np.where(stoich[:, r.index] != 0.0)[0]
        for j in r_idx:
            adj[affected, j] = True

    # Greedy Markowitz minimum-degree ordering
    active = list(range(n))
    perm_list: list[int] = []
    work = adj.copy()
    for _ in range(n):
        best_p = active[0]
        best_score = 10**12
        for p in active:
            rdeg = int(work[p, active].sum()) - 1
            cdeg = int(work[active, p].sum()) - 1
            score = rdeg * cdeg
            if score < best_score:
                best_score = score
                best_p = p
                if score == 0:
                    break
        perm_list.append(best_p)
        active.remove(best_p)
        rows = [i for i in active if work[i, best_p]]
        cols = [j for j in active if work[best_p, j]]
        for i in rows:
            for j in cols:
                work[i, j] = True

    perm = np.array(perm_list, dtype=np.int32)
    inv_perm = np.argsort(perm).astype(np.int32)
    w_perm = work[np.ix_(perm, perm)]

    # Assign flat index 0..nnz-1 to every nonzero in permuted (i, j) coordinates
    nz_i, nz_j = np.nonzero(w_perm)
    nnz = len(nz_i)
    pos_map: dict[tuple[int, int], int] = {
        (int(i), int(j)): idx for idx, (i, j) in enumerate(zip(nz_i, nz_j))
    }

    orig_rows = perm[nz_i].astype(np.int32)
    orig_cols = perm[nz_j].astype(np.int32)
    diag_idx = np.array([pos_map[(k, k)] for k in range(n)], dtype=np.int32)

    # Build direct sparse Jacobian assembly index tables aligned with KineticsTable groups:
    # pd_vals layout: [r1 (n1), r2_a (n2), r2_b (n2), r3_a (n3), r3_b (n3), r3_c (n3)]
    idx_r1 = np.asarray(ktab.idx_r1)
    r1_s0 = np.asarray(ktab.r1_s0)
    idx_r2 = np.asarray(ktab.idx_r2)
    r2_s0 = np.asarray(ktab.r2_s0)
    r2_s1 = np.asarray(ktab.r2_s1)
    idx_r3 = np.asarray(ktab.idx_r3)
    r3_s0 = np.asarray(ktab.r3_s0)
    r3_s1 = np.asarray(ktab.r3_s1)
    r3_s2 = np.asarray(ktab.r3_s2)

    n1, n2, n3 = len(idx_r1), len(idx_r2), len(idx_r3)
    jac_val_list: list[int] = []
    jac_pd_list: list[int] = []
    jac_sc_list: list[float] = []

    def _add_group(rxn_indices: np.ndarray, col_species: np.ndarray, pd_offset: int) -> None:
        for k_loc, (rxn_i, spc_j) in enumerate(zip(rxn_indices, col_species)):
            pd_id = pd_offset + k_loc
            col_new = int(inv_perm[int(spc_j)])
            affected = np.where(stoich[:, int(rxn_i)] != 0.0)[0]
            for spc_i in affected:
                row_new = int(inv_perm[int(spc_i)])
                jac_val_list.append(pos_map[(row_new, col_new)])
                jac_pd_list.append(pd_id)
                jac_sc_list.append(float(stoich[int(spc_i), int(rxn_i)]))

    _add_group(idx_r1, r1_s0, 0)
    _add_group(idx_r2, r2_s0, n1)
    _add_group(idx_r2, r2_s1, n1 + n2)
    _add_group(idx_r3, r3_s0, n1 + 2 * n2)
    _add_group(idx_r3, r3_s1, n1 + 2 * n2 + n3)
    _add_group(idx_r3, r3_s2, n1 + 2 * n2 + 2 * n3)

    factor_steps = []
    fwd_steps = []
    for k in range(n):
        l_rows = np.where(w_perm[k + 1 :, k])[0] + (k + 1)
        if len(l_rows) == 0:
            continue
        l_val_idx = np.array([pos_map[(int(i), k)] for i in l_rows], dtype=np.int32)
        fwd_steps.append((k, l_rows.astype(np.int32), l_val_idx))

        u_cols = np.where(w_perm[k, k + 1 :])[0] + (k + 1)
        if len(u_cols) > 0:
            dst_list, l_loc_list, u_val_list = [], [], []
            for l_loc, i in enumerate(l_rows):
                for j in u_cols:
                    dst_list.append(pos_map[(int(i), int(j))])
                    l_loc_list.append(l_loc)
                    u_val_list.append(pos_map[(k, int(j))])
            factor_steps.append(
                (
                    k,
                    l_val_idx,
                    np.array(dst_list, dtype=np.int32),
                    np.array(l_loc_list, dtype=np.int32),
                    np.array(u_val_list, dtype=np.int32),
                )
            )
        else:
            factor_steps.append(
                (
                    k,
                    l_val_idx,
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.int32),
                )
            )

    bwd_steps = []
    for k in range(n - 1, -1, -1):
        u_cols = np.where(w_perm[k, k + 1 :])[0] + (k + 1)
        u_val_idx = np.array([pos_map[(k, int(j))] for j in u_cols], dtype=np.int32)
        bwd_steps.append((k, u_cols.astype(np.int32), u_val_idx, int(diag_idx[k])))

    # Detect dense trailing Schur-complement core S22 (largest m in [12, max_tail_m] with density >= 75%)
    tail_m = 0
    if max_tail_m >= 12:
        for mm in range(12, min(max_tail_m + 1, n)):
            if float(w_perm[n - mm :, n - mm :].mean()) >= 0.75:
                tail_m = mm
    n_prefix = n - tail_m

    # Build level-scheduled DAG for prefix factorization (pivots k < n_prefix)
    last_write = np.full(nnz, -1, dtype=np.int32)
    fac_groups: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for k, l_val_idx, upd_dst, upd_l_loc, upd_u_val in factor_steps:
        if k >= n_prefix:
            break
        reads = np.concatenate(
            [np.array([diag_idx[k]], dtype=np.int32), l_val_idx, upd_u_val]
        )
        lvl = int(last_write[reads].max()) + 1
        fac_groups.setdefault(lvl, []).append(
            (k, l_val_idx, upd_dst, upd_l_loc, upd_u_val)
        )
        last_write[l_val_idx] = np.maximum(last_write[l_val_idx], lvl)
        if len(upd_dst) > 0:
            last_write[upd_dst] = np.maximum(last_write[upd_dst], lvl)

    factor_levels_list = []
    for lvl in sorted(fac_groups.keys()):
        l_idx_parts, l_diag_parts = [], []
        dst_parts, l_loc_parts, u_val_parts = [], [], []
        l_offset = 0
        for k, l_val_idx, upd_dst, upd_l_loc, upd_u_val in fac_groups[lvl]:
            l_idx_parts.append(l_val_idx)
            l_diag_parts.append(np.full(len(l_val_idx), int(diag_idx[k]), dtype=np.int32))
            if len(upd_dst) > 0:
                dst_parts.append(upd_dst)
                l_loc_parts.append(upd_l_loc + l_offset)
                u_val_parts.append(upd_u_val)
            l_offset += len(l_val_idx)
        l_idx_cat = np.concatenate(l_idx_parts).astype(np.int32)
        l_diag_cat = np.concatenate(l_diag_parts).astype(np.int32)
        l_is_target = np.zeros((nnz,), dtype=bool)
        l_is_target[l_idx_cat] = True
        l_slot = np.full((nnz,), len(l_idx_cat), dtype=np.int32)
        l_slot[l_idx_cat] = np.arange(len(l_idx_cat), dtype=np.int32)
        if dst_parts:
            dst_cat = np.concatenate(dst_parts).astype(np.int32)
            l_loc_cat = np.concatenate(l_loc_parts).astype(np.int32)
            u_val_cat = np.concatenate(u_val_parts).astype(np.int32)
            upd_l_2d, upd_u_2d, upd_mask_2d, upd_dst_slot = _pack_gather_sub(
                dst_cat, l_loc_cat, u_val_cat, nnz
            )
        else:
            upd_l_2d = np.zeros((0, 0), dtype=np.int32)
            upd_u_2d = np.zeros((0, 0), dtype=np.int32)
            upd_mask_2d = np.zeros((0, 0), dtype=bool)
            upd_dst_slot = np.zeros(0, dtype=np.int32)
        factor_levels_list.append(
            (
                l_idx_cat,
                l_diag_cat,
                l_is_target,
                l_slot,
                upd_l_2d,
                upd_u_2d,
                upd_mask_2d,
                upd_dst_slot,
            )
        )

    # Build row-level DAG for prefix L11 forward substitution (levels >= 1) + L11^T transpose
    fwd_lvl = np.zeros(n_prefix, dtype=np.int32)
    for i in range(n_prefix):
        cols_i = np.where(w_perm[i, :i])[0]
        if len(cols_i) > 0:
            fwd_lvl[i] = int(fwd_lvl[cols_i].max()) + 1

    fwd_levels_list = []
    fwd_t_levels_list = []
    max_fwd_lvl = int(fwd_lvl.max()) if n_prefix > 0 else 0
    for lvl in range(1, max_fwd_lvl + 1):
        rows_l, val_l, cols_l = [], [], []
        for i in np.where(fwd_lvl == lvl)[0]:
            ii = int(i)
            for k in np.where(w_perm[ii, :ii])[0]:
                kk = int(k)
                rows_l.append(ii)
                val_l.append(pos_map[(ii, kk)])
                cols_l.append(kk)
        r_arr = np.array(rows_l, dtype=np.int32)
        v_arr = np.array(val_l, dtype=np.int32)
        c_arr = np.array(cols_l, dtype=np.int32)
        fwd_levels_list.append(_pack_gather_sub(r_arr, v_arr, c_arr, n))
        fwd_t_levels_list.append(_pack_gather_sub(c_arr, v_arr, r_arr, n))

    # Build row-level DAG for prefix U11 backward substitution (levels 0 .. max_bwd_lvl) + U11^T
    bwd_lvl = np.zeros(n_prefix, dtype=np.int32)
    for i in range(n_prefix - 1, -1, -1):
        cols_i = np.where(w_perm[i, i + 1 : n_prefix])[0] + (i + 1)
        if len(cols_i) > 0:
            bwd_lvl[i] = int(bwd_lvl[cols_i].max()) + 1

    bwd_levels_list = []
    bwd_t_levels_list = []
    max_bwd_lvl = int(bwd_lvl.max()) if n_prefix > 0 else -1
    for lvl in range(0, max_bwd_lvl + 1):
        rows_arr = np.where(bwd_lvl == lvl)[0].astype(np.int32)
        diag_mask = np.zeros((n,), dtype=bool)
        diag_mask[rows_arr] = True
        diag_val_full = np.zeros((n,), dtype=np.int32)
        diag_val_full[rows_arr] = diag_idx[rows_arr]
        off_r, off_v, off_c = [], [], []
        for i in rows_arr:
            ii = int(i)
            for j in np.where(w_perm[ii, ii + 1 : n_prefix])[0] + (ii + 1):
                jj = int(j)
                off_r.append(ii)
                off_v.append(pos_map[(ii, jj)])
                off_c.append(jj)
        or_arr = np.array(off_r, dtype=np.int32)
        ov_arr = np.array(off_v, dtype=np.int32)
        oc_arr = np.array(off_c, dtype=np.int32)
        ov_2d, oc_2d, om_2d, od_slot = _pack_gather_sub(or_arr, ov_arr, oc_arr, n)
        bwd_levels_list.append((diag_mask, diag_val_full, ov_2d, oc_2d, om_2d, od_slot))
        ovt_2d, ort_2d, omt_2d, odt_slot = _pack_gather_sub(oc_arr, ov_arr, or_arr, n)
        bwd_t_levels_list.append((diag_mask, diag_val_full, ovt_2d, ort_2d, omt_2d, odt_slot))

    # Coupling blocks L21, U12 (zero-scatter padded gather-sum) and dense tail S22 gather map
    l21_r, l21_v, l21_c = [], [], []
    u12_r, u12_v, u12_c = [], [], []
    tail_val_2d = np.zeros((tail_m, tail_m), dtype=np.int32)
    tail_present_2d = np.zeros((tail_m, tail_m), dtype=bool)
    if tail_m > 0:
        r_l21, c_l21 = np.nonzero(w_perm[n_prefix:, :n_prefix])
        for rr, cc in zip(r_l21, c_l21):
            ii = int(rr) + n_prefix
            kk = int(cc)
            l21_r.append(ii)
            l21_v.append(pos_map[(ii, kk)])
            l21_c.append(kk)
        r_u12, c_u12 = np.nonzero(w_perm[:n_prefix, n_prefix:])
        for rr, cc in zip(r_u12, c_u12):
            ii = int(rr)
            jj = int(cc) + n_prefix
            u12_r.append(ii)
            u12_v.append(pos_map[(ii, jj)])
            u12_c.append(jj)
        r_t, c_t = np.nonzero(w_perm[n_prefix:, n_prefix:])
        for rr, cc in zip(r_t, c_t):
            ri, ci = int(rr), int(cc)
            tail_val_2d[ri, ci] = pos_map[(ri + n_prefix, ci + n_prefix)]
            tail_present_2d[ri, ci] = True

    l21_r_a, l21_v_a, l21_c_a = (
        np.array(l21_r, dtype=np.int32),
        np.array(l21_v, dtype=np.int32),
        np.array(l21_c, dtype=np.int32),
    )
    u12_r_a, u12_v_a, u12_c_a = (
        np.array(u12_r, dtype=np.int32),
        np.array(u12_v, dtype=np.int32),
        np.array(u12_c, dtype=np.int32),
    )
    l21_pack = _pack_gather_sub(l21_r_a, l21_v_a, l21_c_a, n)
    u12_pack = _pack_gather_sub(u12_r_a, u12_v_a, u12_c_a, n)
    l21_t_pack = _pack_gather_sub(l21_c_a, l21_v_a, l21_r_a, n)
    u12_t_pack = _pack_gather_sub(u12_c_a, u12_v_a, u12_r_a, n)

    # Zero-scatter 2-bucket padded gather-sum for `assemble_sparse_ros3_matrix`
    jac_val_arr = np.array(jac_val_list, dtype=np.int32)
    jac_pd_arr = np.array(jac_pd_list, dtype=np.int32)
    jac_sc_arr = np.array(jac_sc_list, dtype=np.float64)
    js_pd, js_w, jb_pd, jb_w, j_nfill, j_out_perm = _pack_two_bucket_weighted_gather(
        jac_val_arr, jac_pd_arr, jac_sc_arr, nnz, small_thresh=8
    )
    diag_mask_full = np.zeros((nnz,), dtype=np.float64)
    diag_mask_full[diag_idx] = 1.0
    jac_gather = (js_pd, js_w, jb_pd, jb_w, j_nfill, j_out_perm, diag_mask_full)

    # Zero-scatter 2-bucket padded gather-sum for `sparse_matvec`
    mv_gather = _pack_two_bucket_matvec(
        orig_rows, np.arange(nnz, dtype=np.int32), orig_cols, n, small_thresh=12
    )

    return SparseLUPattern(
        n=n,
        nnz=nnz,
        perm=perm,
        inv_perm=inv_perm,
        orig_rows=orig_rows,
        orig_cols=orig_cols,
        diag_idx=diag_idx,
        jac_val_idx=jac_val_arr,
        jac_pd_idx=jac_pd_arr,
        jac_stoich=jac_sc_arr,
        jac_gather=jac_gather,
        mv_gather=mv_gather,
        factor_steps=tuple(factor_steps),
        fwd_steps=tuple(fwd_steps),
        bwd_steps=tuple(bwd_steps),
        n_prefix=n_prefix,
        tail_m=tail_m,
        factor_levels=tuple(factor_levels_list),
        fwd_levels=tuple(fwd_levels_list),
        fwd_t_levels=tuple(fwd_t_levels_list),
        bwd_levels=tuple(bwd_levels_list),
        bwd_t_levels=tuple(bwd_t_levels_list),
        l21_pack=l21_pack,
        u12_pack=u12_pack,
        l21_t_pack=l21_t_pack,
        u12_t_pack=u12_t_pack,
        tail_val_2d=tail_val_2d,
        tail_present_2d=tail_present_2d,
    )


def assemble_sparse_ros3_matrix(
    pattern: SparseLUPattern,
    ktab: KineticsTable,
    conc: jax.Array,
    rki: jax.Array,
    gdtinv: jax.Array,
) -> jax.Array:
    """Assemble ``J(conc, rki) - gdtinv * I`` into flat sparse ``val: (nnz,)`` with zero scatters.

    Args:
        pattern: Static ``SparseLUPattern`` with 2-bucket padded gather-sum tables.
        ktab: Compiled ``KineticsTable``.
        conc: Species mixing ratios, shape ``(n,)`` ``[ppm]``.
        rki: Reaction rate constants, shape ``(n_reactions,)`` ``[ppm^(1-n) min^-1]``.
        gdtinv: ROS3 diagonal shift ``1 / (gamma * dt)``, shape ``()`` ``[min^-1]``.

    Returns:
        Flat sparse matrix values ``val``, shape ``(nnz,)`` ``[min^-1]``.
    """
    pd_parts = []
    if len(ktab.idx_r1) > 0:
        pd_parts.append(rki[ktab.idx_r1])
    if len(ktab.idx_r2) > 0:
        k2 = rki[ktab.idx_r2]
        pd_parts.append(k2 * conc[ktab.r2_s1])
        pd_parts.append(k2 * conc[ktab.r2_s0])
    if len(ktab.idx_r3) > 0:
        k3 = rki[ktab.idx_r3]
        c0, c1, c2 = conc[ktab.r3_s0], conc[ktab.r3_s1], conc[ktab.r3_s2]
        pd_parts.append(k3 * c1 * c2)
        pd_parts.append(k3 * c0 * c2)
        pd_parts.append(k3 * c0 * c1)

    js_pd, js_w, jb_pd, jb_w, j_nfill, j_out_perm, diag_mask = pattern.jac_gather
    if pd_parts and (js_pd.shape[0] > 0 or jb_pd.shape[0] > 0):
        pd_vals = jnp.concatenate(pd_parts, axis=0)
        parts = []
        if js_pd.shape[0] > 0:
            parts.append(jnp.sum(js_w * pd_vals[js_pd], axis=-1))
        if jb_pd.shape[0] > 0:
            parts.append(jnp.sum(jb_w * pd_vals[jb_pd], axis=-1))
        if j_nfill > 0:
            parts.append(jnp.zeros((1,), dtype=pd_vals.dtype))
        val = jnp.concatenate(parts, axis=0)[j_out_perm]
    else:
        val = jnp.zeros((pattern.nnz,), dtype=jnp.float64)
    return val - gdtinv * diag_mask


def sparse_lu_factor_vals(
    pattern: SparseLUPattern, val: jax.Array
) -> SparseLUFactors:
    """Factor pre-assembled flat sparse matrix ``val: (nnz,)`` via zero-scatter DAG + dense tail.

    Eliminates sparse prefix pivots ``0 .. n_prefix - 1`` in level-batched DAG
    order using padded 2D gather-sums (ZERO ``stablehlo.scatter`` / ``atomicAdd``),
    then optionally factors the remaining dense ``(tail_m, tail_m)`` Schur
    complement ``S22 = M22 - L21 U12`` with pivoted ``jax.scipy.linalg.lu_factor``.

    Args:
        pattern: Static ``SparseLUPattern`` with zero-scatter DAG and tail maps.
        val: Flat nonzero entries of ``M = J - I / (gamma * dt)``, shape ``(nnz,)`` ``[min^-1]``.

    Returns:
        When ``pattern.tail_m > 0``: tuple ``(lu_prefix, (tail_lu, tail_piv))`` with
        ``lu_prefix: (nnz,)`` ``[min^-1]``, ``tail_lu: (tail_m, tail_m)`` ``[min^-1]``,
        and ``tail_piv: (tail_m,)`` ``[int32]``.
        When ``pattern.tail_m == 0``: flat array ``lu_prefix: (nnz,)`` ``[min^-1]``.
    """
    for (
        l_val_idx,
        l_diag_idx,
        l_is_target,
        l_slot,
        upd_l_2d,
        upd_u_2d,
        upd_mask_2d,
        upd_dst_slot,
    ) in pattern.factor_levels:
        l_vals = val[l_val_idx] / val[l_diag_idx]
        ext_l = jnp.concatenate([l_vals, jnp.zeros((1,), dtype=val.dtype)], axis=0)
        val = jnp.where(l_is_target, ext_l[l_slot], val)
        val = _apply_gather_sub(
            val, l_vals, val, upd_l_2d, upd_u_2d, upd_mask_2d, upd_dst_slot
        )

    if pattern.tail_m == 0:
        return val

    s22 = jnp.where(pattern.tail_present_2d, val[pattern.tail_val_2d], 0.0)
    tail_lu_piv = jax.scipy.linalg.lu_factor(s22)
    return (val, tail_lu_piv)


def sparse_lu_factor(
    pattern: SparseLUPattern, dense_mat: jax.Array
) -> SparseLUFactors:
    """Factor ``dense_mat: (n, n)`` ``[min^-1]`` into block-DAG sparse LU factors."""
    return sparse_lu_factor_vals(pattern, dense_mat[pattern.orig_rows, pattern.orig_cols])


def _unpack_lu_factors(
    pattern: SparseLUPattern, lu_val: SparseLUFactors
) -> tuple[jax.Array, tuple[jax.Array, jax.Array] | None]:
    """Unpack ``SparseLUFactors`` into ``(prefix_val, tail_lu_piv)``."""
    if pattern.tail_m > 0:
        val, tail_lu_piv = lu_val  # type: ignore[misc]
        return val, tail_lu_piv
    return lu_val, None  # type: ignore[return-value]


def sparse_lu_solve(
    pattern: SparseLUPattern, lu_val: SparseLUFactors, rhs: jax.Array
) -> jax.Array:
    """Solve ``M @ x = rhs`` given zero-scatter block-DAG factors from ``sparse_lu_factor_vals``.

    Args:
        pattern: Static ``SparseLUPattern``.
        lu_val: Block-DAG sparse LU factors from ``sparse_lu_factor_vals``.
        rhs: Right-hand-side vector in original species order, shape ``(n,)`` ``[ppm min^-1]``.

    Returns:
        Solution vector ``x`` in original species order, shape ``(n,)`` ``[ppm]``.
    """
    val, tail_lu_piv = _unpack_lu_factors(pattern, lu_val)
    x = rhs[pattern.perm]

    # 1. Level-batched zero-scatter forward substitution on L11 (unit lower triangular)
    for v_2d, c_2d, m_2d, dst_slot in pattern.fwd_levels:
        x = _apply_gather_sub(x, val, x, v_2d, c_2d, m_2d, dst_slot)

    # 2. Schur-complement RHS update y2 = b2 - L21 @ y1, dense tail solve, and U12 back-coupling
    if pattern.tail_m > 0:
        x = _apply_gather_sub(x, val, x, *pattern.l21_pack)
        x2 = jax.scipy.linalg.lu_solve(tail_lu_piv, x[pattern.n_prefix :], trans=0)
        x = jnp.concatenate([x[: pattern.n_prefix], x2], axis=0)
        x = _apply_gather_sub(x, val, x, *pattern.u12_pack)

    # 3. Level-batched zero-scatter backward substitution on U11 (upper triangular)
    for diag_mask, diag_val_full, ov_2d, oc_2d, om_2d, od_slot in pattern.bwd_levels:
        x = _apply_gather_sub(x, val, x, ov_2d, oc_2d, om_2d, od_slot)
        x = jnp.where(diag_mask, x / val[diag_val_full], x)

    return x[pattern.inv_perm]


def sparse_lu_solve_transpose(
    pattern: SparseLUPattern, lu_val: SparseLUFactors, rhs: jax.Array
) -> jax.Array:
    """Solve ``M^T @ z = rhs`` given zero-scatter block-DAG factors from ``sparse_lu_factor_vals``.

    Uses the exact block transpose factorization:
    ``P M^T P^T = [[U11^T, 0], [U12^T, S22^T]] @ [[L11^T, L21^T], [0, I]]``,
    running ``bwd_t_levels`` and ``fwd_t_levels`` in reverse DAG order plus
    ``lu_solve(..., trans=1)`` on the dense Schur tail with ZERO scatters.

    Args:
        pattern: Static ``SparseLUPattern``.
        lu_val: Block-DAG sparse LU factors from ``sparse_lu_factor_vals``.
        rhs: Adjoint right-hand-side vector in original species order, shape ``(n,)`` ``[ppm^-1]``.

    Returns:
        Solution vector ``z = M^-T @ rhs`` in original species order, shape ``(n,)`` ``[min ppm^-1]``.
    """
    val, tail_lu_piv = _unpack_lu_factors(pattern, lu_val)
    z = rhs[pattern.perm]

    # 1. Level-batched zero-scatter forward solve on U11^T (reverse of bwd_t_levels)
    for diag_mask, diag_val_full, ov_2d, or_2d, om_2d, od_slot in reversed(pattern.bwd_t_levels):
        z = jnp.where(diag_mask, z / val[diag_val_full], z)
        z = _apply_gather_sub(z, val, z, ov_2d, or_2d, om_2d, od_slot)

    # 2. Coupling w2 = c2 - U12^T @ w1, dense tail transpose solve S22^T z2 = w2, and -L21^T @ z2
    if pattern.tail_m > 0:
        z = _apply_gather_sub(z, val, z, *pattern.u12_t_pack)
        z2 = jax.scipy.linalg.lu_solve(tail_lu_piv, z[pattern.n_prefix :], trans=1)
        z = jnp.concatenate([z[: pattern.n_prefix], z2], axis=0)
        z = _apply_gather_sub(z, val, z, *pattern.l21_t_pack)

    # 3. Level-batched zero-scatter backward solve on L11^T (reverse of fwd_t_levels, unit diag)
    for v_2d, r_2d, m_2d, dst_slot in reversed(pattern.fwd_t_levels):
        z = _apply_gather_sub(z, val, z, v_2d, r_2d, m_2d, dst_slot)

    return z[pattern.inv_perm]


def sparse_matvec(
    pattern: SparseLUPattern, sp_mat: jax.Array, vec: jax.Array
) -> jax.Array:
    """Compute sparse matrix-vector product ``M @ vec`` in original species order with zero scatters.

    Args:
        pattern: Static ``SparseLUPattern`` with 2-bucket padded gather-sum matvec tables.
        sp_mat: Flat nonzero matrix values, shape ``(nnz,)`` ``[units]``.
        vec: Input vector in original species order, shape ``(n,)`` ``[units]``.

    Returns:
        Result vector ``M @ vec``, shape ``(n,)`` ``[units]``.
    """
    vs, cs, ms, vb, cb, mb, n_zero, out_perm = pattern.mv_gather
    parts = []
    if vs.shape[0] > 0:
        parts.append(jnp.sum(jnp.where(ms, sp_mat[vs] * vec[cs], 0.0), axis=-1))
    if vb.shape[0] > 0:
        parts.append(jnp.sum(jnp.where(mb, sp_mat[vb] * vec[cb], 0.0), axis=-1))
    if n_zero > 0:
        parts.append(jnp.zeros((1,), dtype=sp_mat.dtype))
    return jnp.concatenate(parts, axis=0)[out_perm]


def sparse_solve_cached(
    pattern: SparseLUPattern,
    sp_mat: jax.Array,
    lu_val: SparseLUFactors,
    rhs: jax.Array,
) -> jax.Array:
    """Solve `M @ x = rhs` using pre-factored `lu_val` with exact arbitrary-order implicit AD.

    Passing both `sp_mat` (the assembled sparse matrix values before factorization)
    and `lu_val = stop_gradient(sparse_lu_factor_vals(pattern, sp_mat))` lets ROS3
    factor `M` once per step and reuse `lu_val` across all 3 stages while
    `jax.lax.custom_linear_solve` supplies exact arbitrary-order forward-mode
    (`jvp`, `jvp(jvp)`), reverse-mode (`grad`), and mixed 2nd-order (`jvp(grad)`,
    `grad(jvp)`) derivatives via `sparse_matvec`, `sparse_lu_solve`, and
    `sparse_lu_solve_transpose` — avoiding backprop through the 100+ LU pivots.

    Args:
        pattern: Static `SparseLUPattern`.
        sp_mat: Flat pre-factorization sparse matrix values, shape `(nnz,)`.
        lu_val: Pre-factored sparse LU values (`stop_gradient`), shape `(nnz,)`.
        rhs: Right-hand-side vector in original species order, shape `(n,)`.

    Returns:
        Solution vector `x = M^-1 @ rhs`, shape `(n,)`.
    """
    return jax.lax.custom_linear_solve(
        lambda v: sparse_matvec(pattern, sp_mat, v),
        rhs,
        solve=lambda _mv, b: sparse_lu_solve(pattern, lu_val, b),
        transpose_solve=lambda _mv_t, b: sparse_lu_solve_transpose(pattern, lu_val, b),
    )
