"""Cheap stop_gradient runtime sanity diagnostics for CMAQ-JAX 3D forward runs.

Computes domain-wide max/min/count reductions (with flat 3D cell indices) inside
the jitted hourly step, wrapped in ``jax.lax.stop_gradient`` so they never affect
primal physics outputs (bitwise identical) or enter AD / HVP / DDM paths.

Default thresholds live in :class:`SanityConfig` (~10x the maximum observed in
EPA's CMAQ v6.0 12SE1 2-day benchmark,
``s3://cmas-cmaq/CMAQv6.0_2022_12SE1_Benchmark_2day/``, ``cb6r5_ae7_aq``) and are
warning-only: they never abort a simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .aero_data import IAIT, IACC, N_MODE, AeroState, AeroTable

TRANSPORT_OP_NAMES: tuple[str, ...] = ("vdiff", "grav_setl", "hadv", "zadv", "hdiff")
TRANSPORT_GROUP_NAMES: tuple[str, ...] = ("gas", "aero_mass", "aero_num")

OP_VDIFF: int = 0
OP_GRAV_SETL: int = 1
OP_HADV: int = 2
OP_ZADV: int = 3
OP_HDIFF: int = 4

GRP_GAS: int = 0
GRP_AERO_MASS: int = 1
GRP_AERO_NUM: int = 2

_N_TRANS_OPS: int = len(TRANSPORT_OP_NAMES)
_N_TRANS_GROUPS: int = len(TRANSPORT_GROUP_NAMES)

# Instantaneous AQUEOUS_FREQUENCY (1e9 s^-1 = 6e10 min^-1) product-branching
# pseudo-reactions in CMAQ AEROSOL_CHEMISTRY.F. Their rate constants are scaled
# by 6e10 / [Cl- or SO4] and reach ~1e16-1e18 in normal EPA 12SE1 runs.
_KHETERO_BRANCHING_PREFIXES: tuple[str, ...] = (
    "HETERO_H2NO3PA",
    "HETERO_H2NO3PB",
    "HETERO_TETROL",
    "HETERO_IEPOXOS",
    "HETERO_ISO3NOS",
    "HETERO_ISO3OS",
)


@dataclass(frozen=True)
class SanityConfig:
    """YAML-configured runtime sanity thresholds (enabled by default, warning-only).

    Default values are set to ~10x the maximum of each quantity observed in EPA's
    CMAQ v6.0 12SE1 2-day benchmark output
    (``s3://cmas-cmaq/CMAQv6.0_2022_12SE1_Benchmark_2day/``,
    ``output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq`` CGRID/ACONC/ELMO1 +
    ``ICON_v60_intel23.2_2022hd_12SE1_20220630.nc`` + ``METCRO3D``).
    Setting any numeric threshold to ``None`` disables that individual check.
    """

    # Master switch: enabled by default, warning-only, never stops the run.
    enabled: bool = True

    # Max total aerosol water (AH2O + AORGH2O across I+J+K modes) [ug m^-3].
    # EPA 12SE1 benchmark max: 583.4 ug/m3 in CCTM_CGRID_20220701 at (lay=7, row=18, col=78)
    # (423.7 on 20220702; 430.8 in 48h surface ACONC; 504.0 in ICON). ~10x -> 6.0e3.
    max_aerosol_water_ugm3: float | None = 6.0e3

    # Max accumulation (J) mode wet surface area 2nd moment M2 [m^2 m^-3] (CMAQ WET_M2_ACC).
    # EPA 12SE1 benchmark max: 1.408e-4 m^2/m^3 in 48h CCTM_ELMO1_DEFAULT (20220701 hr 11,
    # (0, 24, 17)); 1.436e-4 via getpar on 48h ACONC; 8.90e-5 in 3D CGRID; 9.58e-5 in ICON.
    # ~10x -> 1.5e-3.
    max_j_m2: float | None = 1.5e-3

    # Max N2O5 heterogeneous uptake rate constant (HETERO_N2O5*) [min^-1].
    # EPA 12SE1 benchmark max (compute_khetero_3d on CGRID/ICON/ACONC + METCRO3D):
    # 4.39e-2 min^-1 (HETERO_N2O5IJ on CCTM_CGRID_20220701 at (15, 0, 61)). ~10x -> 5.0e-1.
    max_khetero_n2o5: float | None = 5.0e-1

    # Max bimolecular SO2 heterogeneous oxidation rate constant (HETERO_SO2H/O/M/P/N) [ppm^-1 min^-1].
    # EPA 12SE1 benchmark max: 1.53e2 ppm^-1 min^-1 (HETERO_SO2N on CCTM_CGRID_20220701 at
    # (32, 76, 53); HETERO_SO2O max 5.65, HETERO_SO2P max 8.20). ~10x -> 1.5e3.
    max_khetero_so2: float | None = 1.5e3

    # Max termolecular TMI-catalyzed SO2 heterogeneous rate (HETERO_SO2T) [ppm^-2 min^-1].
    # EPA 12SE1 benchmark max: 2.13e11 ppm^-2 min^-1 (CCTM_CGRID_20220702 at (32, 66, 61)).
    # Separated from bimolecular SO2 so its 1e11 scale cannot mask SO2O/SO2N blowups. ~10x -> 2.0e12.
    max_khetero_so2_tmi: float | None = 2.0e12

    # Max of other kinetic KHETERO rate constants (CLN3, NTR2, NO2, IEPOX, GLY, MGLY,
    # PNCOML, ANO3, HMSP, HNO4, HMSL; excluding instantaneous AQUEOUS_FREQUENCY branching).
    # EPA 12SE1 benchmark max: 3.47e7 ppm^-1 min^-1 (HETERO_HMSL1 on ICON; 2.39e7 on CGRID_20220702).
    # ~10x -> 3.5e8.
    max_khetero_other: float | None = 3.5e8

    # Max of instantaneous AQUEOUS_FREQUENCY (6e10 min^-1) product-branching pseudo-reactions
    # (HETERO_H2NO3PA*, HETERO_H2NO3PB*, HETERO_TETROL, HETERO_IEPOXOS, HETERO_ISO3*).
    # EPA 12SE1 benchmark max: 1.70e18 ppm^-1 min^-1 (HETERO_IEPOXOS on CCTM_CGRID_20220701
    # at (4, 9, 56); HETERO_H2NO3PBIJ max 3.92e16). ~10x -> 2.0e19.
    max_khetero_branching: float | None = 2.0e19

    # Max accumulation-mode aerosol number concentration NUMACC [# m^-3].
    # EPA 12SE1 benchmark max: 2.80e10 #/m^3 in CCTM_CGRID_20220702 at (32, 25, 68)
    # (6.77e9 in ICON; 2.22e9 in 48h ACONC). ~10x -> 3.0e11.
    max_numacc: float | None = 3.0e11

    # Max Aitken-mode aerosol number concentration NUMATKN [# m^-3].
    # EPA 12SE1 benchmark max: 7.92e10 #/m^3 in CCTM_CGRID_20220702 at (31, 49, 96)
    # (3.07e10 in ICON; 1.48e10 in 48h ACONC). ~10x -> 8.0e11.
    max_numatkn: float | None = 8.0e11

    # Maximum allowed negative concentration magnitude after any transport operator
    # (vdiff, grav_setl, hadv, zadv, hdiff), before any floor; warns if min < -threshold.
    # EPA 12SE1 CGRID/ACONC min is 0.0 (floored before output); defaults sit safely above
    # float64 roundoff (~1e-16 ppmV, ~1e-15 ug/m^3, ~2e-5 #/m^3 at NUMATKN ~ 8e10).
    max_neg_gas_ppm: float | None = 1.0e-12
    max_neg_aero_mass_ugm3: float | None = 1.0e-9
    max_neg_aero_num_m3: float | None = 1.0e-3

    # Max EBI step-halving depth (NBKUPS, reused from EBIStepDiagnostics.max_nbkups).
    # EPA 12SE1 CTM_LOG_000 had 0 fatal EBI failures (per-cell NBKUPS is not written to
    # NetCDF); CMAQ-JAX's 240-cell parity benchmark had max NBKUPS = 0. Threshold 5
    # (2^5 = 32x step reduction) flags stalling well before NBKUPS = 28 (DTC <= DTMIN).
    max_ebi_halvings: int | None = 5

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> SanityConfig:
        """Parse and strictly validate a YAML ``sanity:`` mapping into :class:`SanityConfig`."""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Config block 'sanity' must be a mapping, got {type(raw).__name__}."
            )
        valid_fields = {f.name: f for f in fields(cls)}
        normalized: dict[str, Any] = {}
        unknown: list[str] = []
        for raw_k, val in raw.items():
            key = str(raw_k).strip().replace("-", "_")
            if key not in valid_fields:
                unknown.append(key)
                continue
            if key in normalized:
                raise ValueError(f"Duplicate key {key!r} in 'sanity' config block.")
            normalized[key] = val
        if unknown:
            raise ValueError(
                f"Unknown key(s) in 'sanity' config block: {sorted(unknown)}. "
                f"Valid keys: {sorted(valid_fields.keys())}."
            )

        kwargs: dict[str, Any] = {}
        for key, val in normalized.items():
            if key == "enabled":
                if not isinstance(val, bool):
                    raise ValueError(
                        f"Config key 'sanity.enabled' expects a boolean (true/false), "
                        f"got {val!r} ({type(val).__name__})."
                    )
                kwargs[key] = val
            elif key == "max_ebi_halvings":
                if val is None:
                    kwargs[key] = None
                elif isinstance(val, bool):
                    raise ValueError(
                        f"Config key 'sanity.{key}' expects a non-negative integer or null, "
                        f"got boolean {val!r}."
                    )
                else:
                    ival = int(val)
                    if ival < 0:
                        raise ValueError(
                            f"Config key 'sanity.{key}' must be >= 0, got {ival}."
                        )
                    kwargs[key] = ival
            else:
                if val is None:
                    kwargs[key] = None
                elif isinstance(val, bool):
                    raise ValueError(
                        f"Config key 'sanity.{key}' expects a non-negative float or null, "
                        f"got boolean {val!r}."
                    )
                else:
                    fval = float(val)
                    if not np.isfinite(fval) or fval < 0.0:
                        raise ValueError(
                            f"Config key 'sanity.{key}' must be a finite number >= 0, got {val!r}."
                        )
                    kwargs[key] = fval
        return cls(**kwargs)


class TransportNegStat(NamedTuple):
    """Per-operator post-transport negativity statistics for `(gas, aero_mass, aero_num)`.

    Attributes:
        min_val: Minimum physical concentration per group, shape ``(3,)`` ``float64``
            (``+inf`` when inactive; wrapped in ``stop_gradient``).
        min_idx: Flat 3D cell index ``k * (ny * nx) + j * nx + i`` of ``min_val``,
            shape ``(3,)`` ``int32``.
        count: Total count of negative entries (``< 0.0``) across cells and species,
            shape ``(3,)`` ``int64``.
    """

    min_val: jax.Array
    min_idx: jax.Array
    count: jax.Array


class SanityDiagnostics(NamedTuple):
    """Non-differentiable per-step / per-hour runtime sanity reductions.

    All floating leaves are wrapped in ``jax.lax.stop_gradient``; all index/count
    leaves are integer arrays. Returned on :attr:`HourlyStepOutput.sanity_diag`.
    """

    max_aero_water: jax.Array
    max_aero_water_idx: jax.Array
    max_j_m2: jax.Array
    max_j_m2_idx: jax.Array
    max_khetero: jax.Array
    max_khetero_idx: jax.Array
    max_numacc: jax.Array
    max_numacc_idx: jax.Array
    max_numatkn: jax.Array
    max_numatkn_idx: jax.Array
    trans_neg_min: jax.Array
    trans_neg_idx: jax.Array
    trans_neg_count: jax.Array
    ebi_max_nbkups_idx: jax.Array


def _merge_max_pair(
    a_val: jax.Array,
    a_idx: jax.Array,
    b_val: jax.Array,
    b_idx: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Elementwise max of ``(val, idx)`` pairs, propagating ``NaN`` and its cell index."""
    a_v = jax.lax.stop_gradient(a_val)
    b_v = jax.lax.stop_gradient(b_val)
    take_b = (b_v > a_v) | (jnp.isnan(b_v) & (~jnp.isnan(a_v)))
    out_v = jax.lax.stop_gradient(jnp.where(take_b, b_v, a_v))
    out_i = jnp.where(take_b, b_idx, a_idx)
    return out_v, out_i


def _merge_min_pair(
    a_val: jax.Array,
    a_idx: jax.Array,
    b_val: jax.Array,
    b_idx: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Elementwise min of ``(val, idx)`` pairs, propagating ``NaN`` and its cell index."""
    a_v = jax.lax.stop_gradient(a_val)
    b_v = jax.lax.stop_gradient(b_val)
    take_b = (b_v < a_v) | (jnp.isnan(b_v) & (~jnp.isnan(a_v)))
    out_v = jax.lax.stop_gradient(jnp.where(take_b, b_v, a_v))
    out_i = jnp.where(take_b, b_idx, a_idx)
    return out_v, out_i


def _reduce_max_3d(field_3d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Single-pass global max and flat cell index over a 3D ``(nz, ny, nx)`` array."""
    flat = jax.lax.stop_gradient(field_3d).reshape((-1,))
    idx = jnp.argmax(flat).astype(jnp.int32)
    val = jax.lax.stop_gradient(jnp.asarray(flat[idx], dtype=jnp.float64))
    return val, idx


def _reduce_min_3d(field_3d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Single-pass global min and flat cell index over a 3D ``(nz, ny, nx)`` array."""
    flat = jax.lax.stop_gradient(field_3d).reshape((-1,))
    idx = jnp.argmin(flat).astype(jnp.int32)
    val = jax.lax.stop_gradient(jnp.asarray(flat[idx], dtype=jnp.float64))
    return val, idx


def empty_transport_neg_stat() -> TransportNegStat:
    """Identity element for :class:`TransportNegStat` reductions."""
    return TransportNegStat(
        min_val=jax.lax.stop_gradient(jnp.full((_N_TRANS_GROUPS,), jnp.inf, dtype=jnp.float64)),
        min_idx=jnp.zeros((_N_TRANS_GROUPS,), dtype=jnp.int32),
        count=jnp.zeros((_N_TRANS_GROUPS,), dtype=jnp.int64),
    )


def merge_transport_neg_stat(a: TransportNegStat, b: TransportNegStat) -> TransportNegStat:
    """Merge two :class:`TransportNegStat` structs (elementwise min and summed counts)."""
    min_val, min_idx = _merge_min_pair(a.min_val, a.min_idx, b.min_val, b.min_idx)
    return TransportNegStat(
        min_val=min_val,
        min_idx=min_idx,
        count=a.count + b.count,
    )


def compute_transport_neg_unpacked(
    conc: jax.Array | None,
    nr_conc: jax.Array | None,
    aero: AeroState | None,
) -> TransportNegStat:
    """Compute post-transport negativity stats on unpacked physical concentrations.

    All reductions are wrapped in ``jax.lax.stop_gradient``.
    """
    inf64 = jax.lax.stop_gradient(jnp.asarray(jnp.inf, dtype=jnp.float64))
    z32 = jnp.asarray(0, dtype=jnp.int32)
    z64 = jnp.asarray(0, dtype=jnp.int64)

    if conc is not None:
        c_sg = jax.lax.stop_gradient(conc)
        gas_cell_min = jnp.min(c_sg, axis=-1)
        gas_count = jnp.sum(c_sg < 0.0, dtype=jnp.int64)
        if nr_conc is not None:
            nr_sg = jax.lax.stop_gradient(nr_conc)
            gas_cell_min = jnp.minimum(gas_cell_min, jnp.min(nr_sg, axis=-1))
            gas_count = gas_count + jnp.sum(nr_sg < 0.0, dtype=jnp.int64)
        gas_min, gas_idx = _reduce_min_3d(gas_cell_min)
    else:
        gas_min, gas_idx, gas_count = inf64, z32, z64

    if aero is not None:
        m_sg = jax.lax.stop_gradient(aero.mass)
        m_cell_min = jnp.min(m_sg, axis=(-2, -1))
        m_count = jnp.sum(m_sg < 0.0, dtype=jnp.int64)
        m_min, m_idx = _reduce_min_3d(m_cell_min)

        n_sg = jax.lax.stop_gradient(aero.num)
        n_cell_min = jnp.min(n_sg, axis=-1)
        n_count = jnp.sum(n_sg < 0.0, dtype=jnp.int64)
        n_min, n_idx = _reduce_min_3d(n_cell_min)
    else:
        m_min, m_idx, m_count = inf64, z32, z64
        n_min, n_idx, n_count = inf64, z32, z64

    return TransportNegStat(
        min_val=jax.lax.stop_gradient(jnp.stack([gas_min, m_min, n_min])),
        min_idx=jnp.stack([gas_idx, m_idx, n_idx]),
        count=jnp.stack([gas_count, m_count, n_count]),
    )


def compute_transport_neg_packed(
    q: jax.Array,
    rhoj: jax.Array,
    jacobm: jax.Array | None,
    *,
    n_spc: int,
    n_nr: int,
    n_aerospc: int,
    has_nr: bool,
    has_aero: bool,
) -> TransportNegStat:
    """Compute physical post-transport negativity stats directly from coupled ``q``.

    Uses the exact identity ``min_s(q[k,j,i,s] / scale[k,j,i]) == min_s(q[k,j,i,s]) / scale[k,j,i]``
    for strictly positive ``scale`` (``rhoj`` for gas+NR, ``JACOBM = rhoj / rho`` for aerosols)
    so division is performed only on 3D ``(nz, ny, nx)`` arrays rather than 4D species tensors.
    """
    q_sg = jax.lax.stop_gradient(q)
    rhoj_sg = jax.lax.stop_gradient(rhoj)
    inf64 = jax.lax.stop_gradient(jnp.asarray(jnp.inf, dtype=jnp.float64))
    z32 = jnp.asarray(0, dtype=jnp.int32)
    z64 = jnp.asarray(0, dtype=jnp.int64)

    n_gas = int(n_spc) + (int(n_nr) if has_nr else 0)
    q_gas = q_sg[..., :n_gas]
    gas_count = jnp.sum(q_gas < 0.0, dtype=jnp.int64)
    gas_cell_min = jnp.min(q_gas, axis=-1) / rhoj_sg
    gas_min, gas_idx = _reduce_min_3d(gas_cell_min)

    if has_aero:
        assert jacobm is not None
        jac_sg = jax.lax.stop_gradient(jacobm)
        n_mass_ch = int(n_aerospc) * N_MODE
        q_mass = q_sg[..., n_gas : n_gas + n_mass_ch]
        q_num = q_sg[..., n_gas + n_mass_ch : n_gas + n_mass_ch + N_MODE]

        m_count = jnp.sum(q_mass < 0.0, dtype=jnp.int64)
        m_cell_min = jnp.min(q_mass, axis=-1) / jac_sg
        m_min, m_idx = _reduce_min_3d(m_cell_min)

        n_count = jnp.sum(q_num < 0.0, dtype=jnp.int64)
        n_cell_min = jnp.min(q_num, axis=-1) / jac_sg
        n_min, n_idx = _reduce_min_3d(n_cell_min)
    else:
        m_min, m_idx, m_count = inf64, z32, z64
        n_min, n_idx, n_count = inf64, z32, z64

    return TransportNegStat(
        min_val=jax.lax.stop_gradient(jnp.stack([gas_min, m_min, n_min])),
        min_idx=jnp.stack([gas_idx, m_idx, n_idx]),
        count=jnp.stack([gas_count, m_count, n_count]),
    )


def compute_aero_sanity_scalars(
    aero_table: AeroTable,
    aero: AeroState,
    *,
    wet_m2_j: jax.Array | None = None,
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
    """Compute max aerosol water, J-mode M2, NUMACC, and NUMATKN (all ``stop_gradient``)."""
    mass_sg = jax.lax.stop_gradient(aero.mass)
    num_sg = jax.lax.stop_gradient(aero.num)
    ninf64 = jax.lax.stop_gradient(jnp.asarray(-jnp.inf, dtype=jnp.float64))
    z32 = jnp.asarray(0, dtype=jnp.int32)

    water_3d: jax.Array | None = None
    if aero_table.ah2o_idx >= 0:
        water_3d = jnp.sum(mass_sg[..., aero_table.ah2o_idx, :], axis=-1)
    if aero_table.aorgh2o_idx >= 0:
        org_w = jnp.sum(mass_sg[..., aero_table.aorgh2o_idx, :], axis=-1)
        water_3d = org_w if water_3d is None else (water_3d + org_w)
    if water_3d is not None:
        max_w, max_w_idx = _reduce_max_3d(water_3d)
    else:
        max_w, max_w_idx = ninf64, z32

    if wet_m2_j is not None:
        max_m2, max_m2_idx = _reduce_max_3d(wet_m2_j)
    else:
        max_m2, max_m2_idx = ninf64, z32

    max_numacc, max_numacc_idx = _reduce_max_3d(num_sg[..., IACC])
    max_numatkn, max_numatkn_idx = _reduce_max_3d(num_sg[..., IAIT])
    return (
        max_w,
        max_w_idx,
        max_m2,
        max_m2_idx,
        max_numacc,
        max_numacc_idx,
        max_numatkn,
        max_numatkn_idx,
    )


def compute_khetero_sanity(het_3d: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute per-reaction max and flat cell index over ``het_3d: (nz, ny, nx, n_hetero)``."""
    h_sg = jax.lax.stop_gradient(het_3d)
    n_het = h_sg.shape[-1]
    if n_het == 0:
        return (
            jax.lax.stop_gradient(jnp.zeros((0,), dtype=jnp.float64)),
            jnp.zeros((0,), dtype=jnp.int32),
        )
    h_flat = h_sg.reshape((-1, n_het))
    idx = jnp.argmax(h_flat, axis=0).astype(jnp.int32)
    vals = jax.lax.stop_gradient(
        jnp.asarray(h_flat[idx, jnp.arange(n_het, dtype=jnp.int32)], dtype=jnp.float64)
    )
    return vals, idx


def zero_sanity_diagnostics(n_hetero: int) -> SanityDiagnostics:
    """Identity element for :class:`SanityDiagnostics` scan aggregation."""
    ninf64 = jax.lax.stop_gradient(jnp.asarray(-jnp.inf, dtype=jnp.float64))
    z32 = jnp.asarray(0, dtype=jnp.int32)
    return SanityDiagnostics(
        max_aero_water=ninf64,
        max_aero_water_idx=z32,
        max_j_m2=ninf64,
        max_j_m2_idx=z32,
        max_khetero=jax.lax.stop_gradient(jnp.full((int(n_hetero),), -jnp.inf, dtype=jnp.float64)),
        max_khetero_idx=jnp.zeros((int(n_hetero),), dtype=jnp.int32),
        max_numacc=ninf64,
        max_numacc_idx=z32,
        max_numatkn=ninf64,
        max_numatkn_idx=z32,
        trans_neg_min=jax.lax.stop_gradient(
            jnp.full((_N_TRANS_OPS, _N_TRANS_GROUPS), jnp.inf, dtype=jnp.float64)
        ),
        trans_neg_idx=jnp.zeros((_N_TRANS_OPS, _N_TRANS_GROUPS), dtype=jnp.int32),
        trans_neg_count=jnp.zeros((_N_TRANS_OPS, _N_TRANS_GROUPS), dtype=jnp.int64),
        ebi_max_nbkups_idx=jnp.asarray(-1, dtype=jnp.int32),
    )


def assemble_step_sanity_diagnostics(
    *,
    vdiff_neg: TransportNegStat,
    grav_neg: TransportNegStat,
    hadv_neg: TransportNegStat,
    zadv_neg: TransportNegStat,
    hdiff_neg: TransportNegStat,
    max_aero_water: jax.Array,
    max_aero_water_idx: jax.Array,
    max_j_m2: jax.Array,
    max_j_m2_idx: jax.Array,
    max_khetero: jax.Array,
    max_khetero_idx: jax.Array,
    max_numacc: jax.Array,
    max_numacc_idx: jax.Array,
    max_numatkn: jax.Array,
    max_numatkn_idx: jax.Array,
    ebi_max_nbkups_idx: jax.Array,
) -> SanityDiagnostics:
    """Pack per-operator sanity stats from one ``step_3d`` into :class:`SanityDiagnostics`."""
    ops = (vdiff_neg, grav_neg, hadv_neg, zadv_neg, hdiff_neg)
    return SanityDiagnostics(
        max_aero_water=jax.lax.stop_gradient(max_aero_water),
        max_aero_water_idx=max_aero_water_idx,
        max_j_m2=jax.lax.stop_gradient(max_j_m2),
        max_j_m2_idx=max_j_m2_idx,
        max_khetero=jax.lax.stop_gradient(max_khetero),
        max_khetero_idx=max_khetero_idx,
        max_numacc=jax.lax.stop_gradient(max_numacc),
        max_numacc_idx=max_numacc_idx,
        max_numatkn=jax.lax.stop_gradient(max_numatkn),
        max_numatkn_idx=max_numatkn_idx,
        trans_neg_min=jax.lax.stop_gradient(jnp.stack([o.min_val for o in ops], axis=0)),
        trans_neg_idx=jnp.stack([o.min_idx for o in ops], axis=0),
        trans_neg_count=jnp.stack([o.count for o in ops], axis=0),
        ebi_max_nbkups_idx=ebi_max_nbkups_idx,
    )


def merge_sanity_diagnostics(
    a: SanityDiagnostics,
    b: SanityDiagnostics,
    *,
    ebi_nbkups_a: jax.Array | None = None,
    ebi_nbkups_b: jax.Array | None = None,
) -> SanityDiagnostics:
    """Merge two :class:`SanityDiagnostics` PyTrees across sync steps inside ``jax.lax.scan``."""
    mw, mwi = _merge_max_pair(a.max_aero_water, a.max_aero_water_idx, b.max_aero_water, b.max_aero_water_idx)
    m2, m2i = _merge_max_pair(a.max_j_m2, a.max_j_m2_idx, b.max_j_m2, b.max_j_m2_idx)
    kh, khi = _merge_max_pair(a.max_khetero, a.max_khetero_idx, b.max_khetero, b.max_khetero_idx)
    na, nai = _merge_max_pair(a.max_numacc, a.max_numacc_idx, b.max_numacc, b.max_numacc_idx)
    nt, nti = _merge_max_pair(a.max_numatkn, a.max_numatkn_idx, b.max_numatkn, b.max_numatkn_idx)
    tmin, tidx = _merge_min_pair(a.trans_neg_min, a.trans_neg_idx, b.trans_neg_min, b.trans_neg_idx)
    if ebi_nbkups_a is not None and ebi_nbkups_b is not None:
        take_b_ebi = (ebi_nbkups_b > ebi_nbkups_a) | (
            (a.ebi_max_nbkups_idx < 0) & (b.ebi_max_nbkups_idx >= 0)
        )
        ebi_idx = jnp.where(take_b_ebi, b.ebi_max_nbkups_idx, a.ebi_max_nbkups_idx)
    else:
        ebi_idx = jnp.where(b.ebi_max_nbkups_idx >= 0, b.ebi_max_nbkups_idx, a.ebi_max_nbkups_idx)
    return SanityDiagnostics(
        max_aero_water=mw,
        max_aero_water_idx=mwi,
        max_j_m2=m2,
        max_j_m2_idx=m2i,
        max_khetero=kh,
        max_khetero_idx=khi,
        max_numacc=na,
        max_numacc_idx=nai,
        max_numatkn=nt,
        max_numatkn_idx=nti,
        trans_neg_min=tmin,
        trans_neg_idx=tidx,
        trans_neg_count=a.trans_neg_count + b.trans_neg_count,
        ebi_max_nbkups_idx=ebi_idx,
    )


def classify_khetero_group(het_name: str) -> str:
    """Classify a CMAQ ``HETERO_*`` reaction name into its sanity-threshold group."""
    u = str(het_name).upper()
    if any(u.startswith(p) for p in _KHETERO_BRANCHING_PREFIXES):
        return "branching"
    if "N2O5" in u:
        return "n2o5"
    if u == "HETERO_SO2T":
        return "so2_tmi"
    if "SO2" in u:
        return "so2"
    return "other"


def _unravel_cell(flat_idx: int, grid_shape: tuple[int, int, int]) -> tuple[int, int, int]:
    nz, ny, nx = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    total = nz * ny * nx
    idx = int(flat_idx)
    if idx < 0 or idx >= total:
        return (-1, -1, -1)
    k, rem = divmod(idx, ny * nx)
    j, i = divmod(rem, nx)
    return (k, j, i)


def _json_opt_float(val: float, *, inactive_sign: int) -> float | None:
    """Convert inactive ``-inf`` (max) or ``+inf`` (min) to ``None`` for JSON summaries."""
    if inactive_sign < 0 and np.isneginf(val):
        return None
    if inactive_sign > 0 and np.isposinf(val):
        return None
    return float(val)


def format_sanity_warnings(
    diag: SanityDiagnostics | None,
    cfg: SanityConfig,
    *,
    grid_shape: tuple[int, int, int],
    het_names: Sequence[str] = (),
    ebi_diag: Any | None = None,
    hour: int | None = None,
) -> tuple[list[str], dict[str, object]]:
    """Evaluate host-synced :class:`SanityDiagnostics` against :class:`SanityConfig`.

    Never raises or aborts a run: returns ``(warning_lines, summary_dict)``.
    Every warning message names the quantity, value, threshold, and ``(layer, row, col)``.
    """
    prefix = f"[Hour {int(hour):04d}] SANITY WARNING:" if hour is not None else "SANITY WARNING:"
    warn_lines: list[str] = []
    rec: dict[str, object] = {}

    if not cfg.enabled:
        return warn_lines, rec

    d_host = jax.device_get(diag) if diag is not None else None

    if d_host is not None:
        # 1. Scalar aerosol maxima: aerosol water, J-mode M2, NUMACC, NUMATKN
        scalar_checks = (
            ("aerosol_water", "ug/m3", float(d_host.max_aero_water), int(d_host.max_aero_water_idx), cfg.max_aerosol_water_ugm3),
            ("j_mode_m2", "m2/m3", float(d_host.max_j_m2), int(d_host.max_j_m2_idx), cfg.max_j_m2),
            ("NUMACC", "#/m3", float(d_host.max_numacc), int(d_host.max_numacc_idx), cfg.max_numacc),
            ("NUMATKN", "#/m3", float(d_host.max_numatkn), int(d_host.max_numatkn_idx), cfg.max_numatkn),
        )
        for name, unit, val, idx, thresh in scalar_checks:
            jval = _json_opt_float(val, inactive_sign=-1)
            cell = _unravel_cell(idx, grid_shape) if jval is not None else None
            rec[f"max_{name}"] = jval
            rec[f"max_{name}_cell"] = list(cell) if cell is not None else None
            if jval is None or thresh is None:
                continue
            if (not np.isfinite(val)) or (val > thresh):
                lay, row, col = cell if cell is not None else (-1, -1, -1)
                warn_lines.append(
                    f"{prefix} max {name} = {val:.3e} {unit} (> {thresh:.3e} {unit}) "
                    f"at (layer={lay}, row={row}, col={col})"
                )

        # 2. Heterogeneous rate constants KHETERO (N2O5, SO2, SO2_TMI, other, branching)
        khet_vals = np.asarray(d_host.max_khetero, dtype=np.float64).ravel()
        khet_idxs = np.asarray(d_host.max_khetero_idx, dtype=np.int32).ravel()
        khet_thresh_map: dict[str, float | None] = {
            "n2o5": cfg.max_khetero_n2o5,
            "so2": cfg.max_khetero_so2,
            "so2_tmi": cfg.max_khetero_so2_tmi,
            "other": cfg.max_khetero_other,
            "branching": cfg.max_khetero_branching,
        }
        khet_group_summary: dict[str, dict[str, object]] = {}
        for i in range(khet_vals.size):
            val = float(khet_vals[i])
            jval = _json_opt_float(val, inactive_sign=-1)
            if jval is None:
                continue
            rname = str(het_names[i]) if i < len(het_names) else f"KHETERO_{i}"
            grp = classify_khetero_group(rname)
            cell = _unravel_cell(int(khet_idxs[i]), grid_shape)
            prev = khet_group_summary.get(grp)
            if (
                prev is None
                or (not np.isfinite(val))
                or (np.isfinite(float(prev["max"])) and val > float(prev["max"]))
            ):
                khet_group_summary[grp] = {
                    "reaction": rname,
                    "max": val,
                    "cell": list(cell),
                }
            thresh = khet_thresh_map[grp]
            if thresh is not None and ((not np.isfinite(val)) or (val > thresh)):
                lay, row, col = cell
                warn_lines.append(
                    f"{prefix} max khetero[{rname}] ({grp}) = {val:.3e} (> {thresh:.3e}) "
                    f"at (layer={lay}, row={row}, col={col})"
                )
        rec["khetero_max_by_group"] = khet_group_summary

        # 3. Post-transport negative concentrations (vdiff, grav_setl, hadv, zadv, hdiff)
        t_min = np.asarray(d_host.trans_neg_min, dtype=np.float64)
        t_idx = np.asarray(d_host.trans_neg_idx, dtype=np.int32)
        t_cnt = np.asarray(d_host.trans_neg_count, dtype=np.int64)
        group_meta = (
            ("gas", "ppmV", cfg.max_neg_gas_ppm),
            ("aero_mass", "ug/m3", cfg.max_neg_aero_mass_ugm3),
            ("aero_num", "#/m3", cfg.max_neg_aero_num_m3),
        )
        trans_summary: dict[str, dict[str, object]] = {}
        for op_i, op_name in enumerate(TRANSPORT_OP_NAMES):
            op_rec: dict[str, object] = {}
            for g_i, (g_name, unit, thresh) in enumerate(group_meta):
                val = float(t_min[op_i, g_i])
                cnt = int(t_cnt[op_i, g_i])
                jval = _json_opt_float(val, inactive_sign=+1)
                cell = _unravel_cell(int(t_idx[op_i, g_i]), grid_shape) if jval is not None else None
                op_rec[g_name] = {
                    "min": jval,
                    "neg_count": cnt,
                    "cell": list(cell) if cell is not None else None,
                }
                if jval is None or thresh is None:
                    continue
                if (not np.isfinite(val)) or (val < -thresh):
                    lay, row, col = cell if cell is not None else (-1, -1, -1)
                    warn_lines.append(
                        f"{prefix} {op_name} negative {g_name} min = {val:.3e} {unit} "
                        f"(< -{thresh:.3e} {unit}, count={cnt}) "
                        f"at (layer={lay}, row={row}, col={col})"
                    )
            trans_summary[op_name] = op_rec
        rec["transport_negatives"] = trans_summary

    # 4. EBI halving counts (reusing existing EBIStepDiagnostics.max_nbkups)
    if ebi_diag is not None:
        ebi_host = jax.device_get(ebi_diag)
        max_nbkups = int(ebi_host.max_nbkups)
        ebi_cell: tuple[int, int, int] | None = None
        if d_host is not None and int(d_host.ebi_max_nbkups_idx) >= 0:
            ebi_cell = _unravel_cell(int(d_host.ebi_max_nbkups_idx), grid_shape)
        rec["ebi_max_nbkups"] = max_nbkups
        rec["ebi_max_nbkups_cell"] = list(ebi_cell) if ebi_cell is not None else None
        if cfg.max_ebi_halvings is not None and max_nbkups > cfg.max_ebi_halvings:
            lay, row, col = ebi_cell if ebi_cell is not None else (-1, -1, -1)
            warn_lines.append(
                f"{prefix} max ebi_halvings (NBKUPS) = {max_nbkups} (> {cfg.max_ebi_halvings}) "
                f"at (layer={lay}, row={row}, col={col})"
            )

    rec["n_warnings"] = len(warn_lines)
    rec["warnings"] = list(warn_lines)
    return warn_lines, rec
