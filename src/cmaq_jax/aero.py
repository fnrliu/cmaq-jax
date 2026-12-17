"""Unified Differentiable CMAQ v6.0 Aerosol Driver (``AERO_DRIVER`` / ``AEROPROC``).

Orchestrates all verified AERO7/AERO6 submodules into single-cell, arbitrary-batch,
and 3D ``(nz, ny, nx)`` drivers matching CMAQ v6.0 ``aero_driver.F``, ``aero_subs.F``
(``AEROPROC``), ``PRECURSOR_DATA.F``, ``ORG_DEFN.F``, ``rbdriver.F``, and
``aerosol_chemistry_utils.F``:

1. **Exact ``AEROPROC`` sub-operator order** (``aero_subs.F`` L318-705):
   - Coarse-mode minimum number floor (``AEROMODE_MINNUM(3)``).
   - ``ORGAER`` (:func:`cmaq_jax.soa.soa_step`): initial wet ``GETPAR``,
     semivolatile absorptive partitioning, non-volatile ROG yields, ``AORGH2O``.
   - ``VOLINORG`` (:func:`cmaq_jax.volinorg.volinorg_step`): wet ``GETPAR``,
     Vehkamaki ``NEWPART3``, ``H2SO4`` condensation, ISORROPIA II fine equilibrium
     & coarse dynamic mass transfer, returning condensational growth rates ``cgr``.
   - ``COAG`` + ``MODEMERGE`` (:func:`cmaq_jax.microphysics.microphysics_step`):
     Brownian coagulation (``GETCOAGS`` / Gauss-Hermite) and Aitken-to-Accumulation
     mode merging driven by ``VOLINORG`` ``cgr``, followed by final wet ``GETPAR``
     and ``UPDATE_AERO`` dry surface area write-back.
2. **Heterogeneous chemistry & CHEM <-> AERO bridge**:
   - :func:`compute_khetero_3d`: 3D ``(nz, ny, nx, n_hetero)`` ``KHETERO`` evaluation
     for gas-phase ROS3 ``CHEM``.
   - :func:`inject_aero_into_chem_conc` / :func:`extract_aero_from_chem_conc` /
     :func:`hetchem_update_aero_srf`: exact ``rbdriver.F`` ``CONVERT_CONC`` unit
     conversions and ``HETCHEM_UPDATE_AERO`` dry surface area rescaling for the 25
     modal aerosol species participating in CB6r5-AE7 heterogeneous reactions.
3. **Memory-safe 3D execution**:
   - :func:`aero_3d_step` and :func:`compute_khetero_3d` support optional vertical
     layer chunking (``chunk_z``) via ``jax.lax.scan`` (with edge-padding when
     ``nz % chunk_z != 0``) to bound peak XLA memory on CONUS-scale grids.

All clamps and floors use branchless ``jnp.where`` (never ``jnp.clip``) to avoid
tie-subgradient discontinuities in reverse-mode AD (``jax.grad``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .aero_data import (
    DEFAULT_AE_NML_PATH,
    IAIT,
    IACC,
    ICOR,
    N_MODE,
    PI,
    AeroState,
    AeroTable,
    load_aero_table,
)
from .getpar import AeroModalParams, calc_dry_wet_moments, getpar, sanitize_aero_mass
from .hetchem import CB6R5_HETERO_NAMES, HetGasConc, calc_hetchem_rates
from .mechanisms import get_mechanism_spec, infer_mechanism_name
from .mechparse.ir import Mechanism
from .microphysics import calc_aeromode_min_moments, microphysics_step
from .soa import (
    DEFAULT_GC_NML_PATH,
    DEFAULT_NR_NML_PATH,
    SoaTable,
    load_soa_table,
    soa_step,
)
from .isorropia import IsorropiaCompat
from .vdiff import air_density_kg_m3
from .volinorg import (
    AERO_DYN_TSTEP,
    MW_HCL_DEFAULT,
    MW_HNO3_DEFAULT,
    MW_NH3_DEFAULT,
    MW_SULF_DEFAULT,
    VolInorgGas,
    volinorg_step,
)
from cmaq_jax.profiling import op_scope

# Physical & CMAQ unit-conversion constants (const_mod.f90 / aero_driver.F / aerosol_inlets.F)
MWAIR: float = 28.9628  # Mean molecular weight of dry air [g mol^-1]
INV_MWAIR: float = 1.0e3 / MWAIR  # [mol kg^-1] (CMAQ const_mod.f90: 1e3 / MWAIR)
STDATMPA: float = 101325.0  # Standard atmospheric pressure [Pa atm^-1]
RH_MIN: float = 0.005  # Minimum fractional RH in CMAQ aero_driver.F L342 [1]
RH_MAX: float = 0.99  # Maximum fractional RH in CMAQ aero_driver.F L342 [1]
B_SLIP_M: float = 0.21470e-6  # Cunningham slip-correction param B [m] (Jiang et al. 2006 / aerosol_inlets.F)

_HET_GAS_NAMES: tuple[str, ...] = (
    "SO2",
    "NO2",
    "OH",
    "H2O2",
    "FORM",
    "PNA",
    "O3",
    "MEPX",
    "PACD",
)

# Mechanism-aware gas species aliases for HetGasConc (CB6r5 vs. CRACMM2/CRACMM3)
_HET_GAS_ALIASES: tuple[tuple[str, ...], ...] = (
    ("SO2",),
    ("NO2",),
    ("OH", "HO"),
    ("H2O2",),
    ("FORM", "HCHO"),
    ("PNA", "HNO4"),
    ("O3",),
    ("MEPX", "OP1"),
    ("PACD", "PAA"),
)

# All CMAQ reaction counter species reset to 0.0 by UPDATE_PRECURSOR (PRECURSOR_DATA.F)
_RXN_COUNTER_NAMES: tuple[str, ...] = (
    "SULRXN",
    "ISOPRXN",
    "TRPRXN",
    "SESQRXN",
    "PCSOARXN",
    "SO4HRXN",
    "HGIIAER",
    "PHGRXN",
    "ALK5RXN",
    "ALKRXN",
    "TOLNRXN",
    "TOLHRXN",
    "XYLNRXN",
    "XYLHRXN",
    "BNZNRXN",
    "BNZHRXN",
    "PAHNRXN",
    "PAHHRXN",
)

_NML_LINE_RE = re.compile(
    r"^\s*'([^']+)'\s*,\s*([+-]?\d+(?:\.\d*)?(?:[eEdD][+-]?\d+)?)"
)


# ---------------------------------------------------------------------------
# Tie-subgradient-free AD utilities
# ---------------------------------------------------------------------------
def _safe_clip(x: jax.Array, lo: float | jax.Array, hi: float | jax.Array) -> jax.Array:
    """Clamp ``x`` to ``[lo, hi]`` using ``jnp.where`` (zero tie-subgradient artifacts)."""
    return jnp.where(x < lo, lo, jnp.where(x > hi, hi, x))


def _safe_floor(x: jax.Array, lo: float | jax.Array) -> jax.Array:
    """Lower-bound ``x >= lo`` using ``jnp.where``."""
    return jnp.where(x > lo, x, lo)


def _clip_nonneg(x: jax.Array) -> jax.Array:
    """Non-negative floor ``x >= 0`` using ``jnp.where``."""
    return jnp.where(x > 0.0, x, 0.0)


def _safe_div(
    num: jax.Array,
    den: jax.Array,
    *,
    floor: float = 1.0e-300,
    fallback: float = 0.0,
) -> jax.Array:
    """AD-safe division ``where(den > floor, num / den, fallback)``."""
    ok = den > floor
    safe_den = jnp.where(ok, den, 1.0)
    return jnp.where(ok, num / safe_den, fallback)


def calc_rh_from_h2o(
    temp: jax.Array | float,
    pres_atm: jax.Array | float,
    h2o_ppm: jax.Array | float,
) -> jax.Array:
    """Compute CMAQ fractional relative humidity ``[0.005, 0.99]`` from ``(temp, pres, h2o)``.

    Matches ``aero_driver.F`` lines 340-342 and ``hetchem.py`` using exact Goff-Gratch /
    Alduchov-Eskridge ``ESATL`` and branchless ``jnp.where`` clamping.

    Args:
        temp: Air temperature, shape ``(...)`` ``[K]``.
        pres_atm: Air pressure, shape ``(...)`` ``[atm]``.
        h2o_ppm: Water vapor volume mixing ratio, shape ``(...)`` ``[ppmV]``.

    Returns:
        Fractional relative humidity ``rh`` in ``[0.005, 0.99]``, shape ``(...)`` ``[1]``.
    """
    t = jnp.asarray(temp, dtype=jnp.float64)
    p_pa = jnp.asarray(pres_atm, dtype=jnp.float64) * STDATMPA
    h2o_frac = _clip_nonneg(jnp.asarray(h2o_ppm, dtype=jnp.float64)) * 1.0e-6
    h2ovp = p_pa * h2o_frac / (1.0 + h2o_frac)
    inv_esatl = (1.0 / 610.94) * jnp.exp(
        17.625 * (273.15 - t) / (t - 273.15 + 243.04)
    )
    return _safe_clip(h2ovp * inv_esatl, RH_MIN, RH_MAX)


def _parse_ordered_namelist(path: Path) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Parse ordered ``(names, molwts [g mol^-1])`` from a CMAQ ``GC`` or ``NR`` namelist."""
    names: list[str] = []
    mws: list[float] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("!"):
                continue
            m = _NML_LINE_RE.match(stripped)
            if not m:
                continue
            names.append(m.group(1).strip().upper())
            mws.append(float(m.group(2).replace("D", "E").replace("d", "e")))
    return tuple(names), tuple(mws)


# ---------------------------------------------------------------------------
# Static mechanism <-> aerosol mapping & output PyTree containers
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "aero_table",
        "soa_table",
        "nr_mw",
        "chem_aero_mw",
    ],
    meta_fields=[
        "nr_names",
        "n_nr",
        "het_names",
        "j_hno3_idx",
        "sulf_gc_idx",
        "sulrxn_gc_idx",
        "hno3_gc_idx",
        "hcl_gc_idx",
        "hcl_nr_idx",
        "nh3_nr_idx",
        "nh3_gc_idx",
        "gas_mw",
        "het_gas_gc_idx",
        "og_gc_oa_idx",
        "og_gc_spc_idx",
        "og_nr_oa_idx",
        "og_nr_spc_idx",
        "rog_gc_oa_idx",
        "rog_gc_spc_idx",
        "rxn_counter_gc_idx",
        "chem_aero_gc_idx",
        "chem_aero_spc_idx",
        "chem_aero_mode_idx",
    ],
)
@dataclass(frozen=True)
class AeroMechMap:
    """Immutable JAX PyTree mapping between a gas ``Mechanism``, ``NR`` gases, and AERO tables.

    All index tuples live in ``meta_fields`` (compile-time static for XLA), while
    ``aero_table``, ``soa_table``, ``nr_mw``, and ``chem_aero_mw`` live in
    ``data_fields`` so ``AeroMechMap`` can be passed directly into ``jax.jit``,
    ``jax.checkpoint``, and ``jax.grad``.

    Attributes:
        aero_table: Static :class:`AeroTable` (56 species x 3 modes for CB6r5-AE7).
        soa_table: Static :class:`SoaTable` (33 OA species, 25 SVOCs for CB6r5-AE7).
        nr_mw: Molecular weights of ``NR`` non-reactive gas species, shape ``(n_nr,)`` ``[g mol^-1]``.
        chem_aero_mw: Molecular weights of mechanism-embedded modal aerosol species,
            shape ``(n_chem_aero,)`` ``[g mol^-1]``.
        nr_names: Ordered tuple of ``NR`` species names (11 for CB6r5-AE7: ``NH3``,
            ``SVISO1``, ``SVISO2``, ``SVSQT``, ``LVPCSOG``, ``SVMT1``-``SVMT6``).
        n_nr: Number of ``NR`` species.
        het_names: Ordered tuple of mechanism ``HETERO_*`` rate labels (28 for CB6r5-AE7).
        j_hno3_idx: Index of ``HNO3`` photolysis rate in ``mech.photab`` (``-1`` if absent).
        sulf_gc_idx: Index of ``SULF`` (``H2SO4(g)``) in ``conc`` (``-1`` if absent).
        sulrxn_gc_idx: Index of ``SULRXN`` (``SULPRD``) counter in ``conc`` (``-1`` if absent).
        hno3_gc_idx: Index of ``HNO3`` in ``conc`` (``-1`` if absent).
        hcl_gc_idx: Index of ``HCL`` in ``conc`` (``-1`` if absent).
        hcl_nr_idx: Index of ``HCL`` in ``nr_conc`` (``-1`` if absent; used by ``cracmm2``).
        nh3_nr_idx: Index of ``NH3`` in ``nr_conc`` (``-1`` if absent).
        nh3_gc_idx: Fallback index of ``NH3`` in ``conc`` if present in gas mechanism.
        gas_mw: Tuple ``(MW_SULF, MW_NH3, MW_HNO3, MW_HCL)`` ``[g mol^-1]``.
        het_gas_gc_idx: 9-tuple of ``conc`` indices for ``(SO2, NO2, OH/HO, H2O2,
            FORM/HCHO, PNA/HNO4, O3, MEPX/OP1, PACD/PAA)`` (``-1`` if absent).
        og_gc_oa_idx: OA indices whose semivolatile vapor lives in ``conc`` (15 for CB6r5-AE7).
        og_gc_spc_idx: Matching ``conc`` species indices for ``og_gc_oa_idx``.
        og_nr_oa_idx: OA indices whose semivolatile vapor lives in ``nr_conc`` (10 for CB6r5-AE7).
        og_nr_spc_idx: Matching ``nr_conc`` species indices for ``og_nr_oa_idx``.
        rog_gc_oa_idx: OA indices that consume a ROG reaction counter from ``conc``.
        rog_gc_spc_idx: Matching ``conc`` species indices for ``rog_gc_oa_idx``.
        rxn_counter_gc_idx: Unique ``conc`` indices of all reaction counters reset to ``0.0``
            at the end of ``AERO`` (``SULRXN``, ``ISOPRXN``, ``TRPRXN``, ``SESQRXN``,
            ``PCSOARXN``, ``SO4HRXN``).
        chem_aero_gc_idx: ``conc`` indices of the modal aerosol species participating in
            ROS3 heterogeneous chemistry (25 for CB6r5-AE7).
        chem_aero_spc_idx: Matching ``AeroTable`` species indices for ``chem_aero_gc_idx``.
        chem_aero_mode_idx: Matching mode indices ``(0, 1, 2)`` for ``chem_aero_gc_idx``.
    """

    aero_table: AeroTable
    soa_table: SoaTable
    nr_mw: jax.Array
    chem_aero_mw: jax.Array

    nr_names: tuple[str, ...]
    n_nr: int
    het_names: tuple[str, ...]
    j_hno3_idx: int
    sulf_gc_idx: int
    sulrxn_gc_idx: int
    hno3_gc_idx: int
    hcl_gc_idx: int
    hcl_nr_idx: int
    nh3_nr_idx: int
    nh3_gc_idx: int
    gas_mw: tuple[float, float, float, float]
    het_gas_gc_idx: tuple[int, ...]
    og_gc_oa_idx: tuple[int, ...]
    og_gc_spc_idx: tuple[int, ...]
    og_nr_oa_idx: tuple[int, ...]
    og_nr_spc_idx: tuple[int, ...]
    rog_gc_oa_idx: tuple[int, ...]
    rog_gc_spc_idx: tuple[int, ...]
    rxn_counter_gc_idx: tuple[int, ...]
    chem_aero_gc_idx: tuple[int, ...]
    chem_aero_spc_idx: tuple[int, ...]
    chem_aero_mode_idx: tuple[int, ...]

    @property
    def nr_index(self) -> dict[str, int]:
        """Mapping from uppercase ``NR`` species name to 0-based index."""
        return {name: i for i, name in enumerate(self.nr_names)}


def build_aero_mech_map(
    mech: Mechanism,
    *,
    aero_table: AeroTable | None = None,
    soa_table: SoaTable | None = None,
    mech_name: str | None = None,
    ae_nml_path: str | Path | None = None,
    gc_nml_path: str | Path | None = None,
    nr_nml_path: str | Path | None = None,
) -> AeroMechMap:
    """Compile an :class:`AeroMechMap` coupling a gas ``Mechanism`` with AERO/SOA/NR tables.

    Args:
        mech: Parsed gas-phase ``Mechanism`` (e.g., ``CB6r5Model.from_mechanism().mech``).
        aero_table: Optional pre-loaded :class:`AeroTable` (loaded from ``ae_nml_path`` if ``None``).
        soa_table: Optional pre-loaded :class:`SoaTable` (loaded from ``gc_nml_path`` /
            ``nr_nml_path`` if ``None``).
        mech_name: Optional canonical mechanism name (e.g., ``"cb6r5_ae7_aq"``,
            ``"cracmm2"``, ``"cracmm3"``). When omitted, inferred from ``mech.name``
            for any omitted namelist paths (falling back to ``cb6r5_ae7_aq``).
        ae_nml_path: Path to CMAQ ``AE_*.nml`` species namelist.
        gc_nml_path: Path to CMAQ ``GC_*.nml`` gas-phase species namelist.
        nr_nml_path: Path to CMAQ ``NR_*.nml`` non-reactive species namelist.

    Returns:
        Compiled immutable :class:`AeroMechMap`.
    """
    resolved_mech = mech_name if mech_name is not None else infer_mechanism_name(mech.name)
    spec = get_mechanism_spec(resolved_mech) if resolved_mech is not None else None
    ae_path = Path(ae_nml_path) if ae_nml_path is not None else (spec.ae_nml_path if spec is not None else DEFAULT_AE_NML_PATH)
    gc_path = Path(gc_nml_path) if gc_nml_path is not None else (spec.gc_nml_path if spec is not None else DEFAULT_GC_NML_PATH)
    nr_path = Path(nr_nml_path) if nr_nml_path is not None else (spec.nr_nml_path if spec is not None else DEFAULT_NR_NML_PATH)

    a_tab = aero_table if aero_table is not None else load_aero_table(ae_path)
    s_tab = (
        soa_table
        if soa_table is not None
        else load_soa_table(a_tab, gc_nml_path=gc_path, nr_nml_path=nr_path)
    )

    gc_names, gc_mws = _parse_ordered_namelist(gc_path)
    nr_names_raw, nr_mws_raw = _parse_ordered_namelist(nr_path)
    gc_mw_map = dict(zip(gc_names, gc_mws))
    nr_mw_map = dict(zip(nr_names_raw, nr_mws_raw))
    gc_idx_map = mech.species_index

    # Non-reactive species declared in GC_*.nml that do not appear in mech_*.def
    # (e.g., VROCN2ALK/VROCN1ALK/VROCP0ALK in CRACMM2/3 and VMTN1 in CRACMM3) are
    # carried in nr_conc so transport, dry/wet deposition, and ORGAER vapor
    # partitioning conserve mass without altering the ROS3 mechanism state.
    nr_names_list = list(nr_names_raw)
    nr_mws_list = list(nr_mws_raw)
    nr_seen = set(nr_names_list)
    for gname, gmw in zip(gc_names, gc_mws):
        if gname not in gc_idx_map and gname not in nr_seen:
            nr_names_list.append(gname)
            nr_mws_list.append(gmw)
            nr_seen.add(gname)
            nr_mw_map[gname] = gmw
    nr_names = tuple(nr_names_list)
    nr_mws = tuple(nr_mws_list)
    nr_idx_map = {name: i for i, name in enumerate(nr_names)}

    # HNO3 photolysis index for HETERO_ANO3
    j_hno3_idx = -1
    for i, pname in enumerate(mech.photab):
        if "HNO3" in pname.upper():
            j_hno3_idx = i
            break

    # Inorganic precursor indices and molecular weights
    sulf_gc_idx = gc_idx_map.get("SULF", -1)
    sulrxn_gc_idx = gc_idx_map.get("SULRXN", gc_idx_map.get("SULPRD", -1))
    hno3_gc_idx = gc_idx_map.get("HNO3", -1)
    hcl_gc_idx = gc_idx_map.get("HCL", -1)
    hcl_nr_idx = nr_idx_map.get("HCL", -1)
    nh3_nr_idx = nr_idx_map.get("NH3", -1)
    nh3_gc_idx = gc_idx_map.get("NH3", -1)

    mw_sulf = gc_mw_map.get("SULF", MW_SULF_DEFAULT)
    mw_nh3 = nr_mw_map.get("NH3", gc_mw_map.get("NH3", MW_NH3_DEFAULT))
    mw_hno3 = gc_mw_map.get("HNO3", MW_HNO3_DEFAULT)
    mw_hcl = gc_mw_map.get("HCL", nr_mw_map.get("HCL", MW_HCL_DEFAULT))
    gas_mw = (float(mw_sulf), float(mw_nh3), float(mw_hno3), float(mw_hcl))

    # HetGasConc species indices in conc (with CB6r5 / CRACMM2 / CRACMM3 aliases)
    het_gas_gc_idx = tuple(
        next((gc_idx_map[alias] for alias in aliases if alias in gc_idx_map), -1)
        for aliases in _HET_GAS_ALIASES
    )

    # Organic vapors (OG) mapped to GC conc or NR nr_conc
    og_gc_oa: list[int] = []
    og_gc_spc: list[int] = []
    og_nr_oa: list[int] = []
    og_nr_spc: list[int] = []
    for oa_i, vname in enumerate(s_tab.gas_names):
        if not vname:
            continue
        if vname in gc_idx_map:
            og_gc_oa.append(oa_i)
            og_gc_spc.append(gc_idx_map[vname])
        elif vname in nr_idx_map:
            og_nr_oa.append(oa_i)
            og_nr_spc.append(nr_idx_map[vname])

    # ROG reaction counters mapped to GC conc
    rog_gc_oa: list[int] = []
    rog_gc_spc: list[int] = []
    for oa_i, cname in enumerate(s_tab.ctr_names):
        if cname and cname in gc_idx_map:
            rog_gc_oa.append(oa_i)
            rog_gc_spc.append(gc_idx_map[cname])

    # All reaction counters to zero at end of AERO (and before CHEM)
    ctr_set: list[int] = []
    for cname in _RXN_COUNTER_NAMES:
        if cname in gc_idx_map and gc_idx_map[cname] not in ctr_set:
            ctr_set.append(gc_idx_map[cname])
    for spc_i in rog_gc_spc:
        if spc_i not in ctr_set:
            ctr_set.append(spc_i)
    if sulrxn_gc_idx >= 0 and sulrxn_gc_idx not in ctr_set:
        ctr_set.append(sulrxn_gc_idx)

    # Modal aerosol species embedded in mech.species (for heterogeneous reactions in ROS3)
    present_np = np.asarray(a_tab.mode_present, dtype=bool)
    mw_aero_np = np.asarray(a_tab.mw, dtype=np.float64)
    chem_aero_gc: list[int] = []
    chem_aero_spc: list[int] = []
    chem_aero_mode: list[int] = []
    chem_aero_mw_list: list[float] = []
    for spc_i in range(a_tab.n_aerospc):
        for m in range(N_MODE):
            if not present_np[spc_i, m]:
                continue
            mname = a_tab.modal_name(spc_i, m).upper()
            if mname in gc_idx_map:
                chem_aero_gc.append(gc_idx_map[mname])
                chem_aero_spc.append(spc_i)
                chem_aero_mode.append(m)
                chem_aero_mw_list.append(float(mw_aero_np[spc_i]))

    het_names = tuple(mech.hetero) if len(mech.hetero) > 0 else CB6R5_HETERO_NAMES

    return AeroMechMap(
        aero_table=a_tab,
        soa_table=s_tab,
        nr_mw=jnp.asarray(nr_mws, dtype=jnp.float64),
        chem_aero_mw=jnp.asarray(chem_aero_mw_list, dtype=jnp.float64),
        nr_names=nr_names,
        n_nr=len(nr_names),
        het_names=het_names,
        j_hno3_idx=j_hno3_idx,
        sulf_gc_idx=sulf_gc_idx,
        sulrxn_gc_idx=sulrxn_gc_idx,
        hno3_gc_idx=hno3_gc_idx,
        hcl_gc_idx=hcl_gc_idx,
        hcl_nr_idx=hcl_nr_idx,
        nh3_nr_idx=nh3_nr_idx,
        nh3_gc_idx=nh3_gc_idx,
        gas_mw=gas_mw,
        het_gas_gc_idx=het_gas_gc_idx,
        og_gc_oa_idx=tuple(og_gc_oa),
        og_gc_spc_idx=tuple(og_gc_spc),
        og_nr_oa_idx=tuple(og_nr_oa),
        og_nr_spc_idx=tuple(og_nr_spc),
        rog_gc_oa_idx=tuple(rog_gc_oa),
        rog_gc_spc_idx=tuple(rog_gc_spc),
        rxn_counter_gc_idx=tuple(ctr_set),
        chem_aero_gc_idx=tuple(chem_aero_gc),
        chem_aero_spc_idx=tuple(chem_aero_spc),
        chem_aero_mode_idx=tuple(chem_aero_mode),
    )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "aero",
        "inorg_gas",
        "og_conc",
        "modal_wet",
        "cgr",
        "orgmoles",
        "merge_fracs",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class AeroStepResult:
    """Output PyTree returned by :func:`aero_step`.

    Attributes:
        aero: Updated prognostic ``AeroState`` with dry surface area ``srf``:
            - ``mass``: ``(*batch, n_aerospc, 3)`` ``[ug m^-3]``
            - ``num``:  ``(*batch, 3)`` ``[# m^-3]``
            - ``srf``:  ``(*batch, 3)`` ``[m^2 m^-3]``
        inorg_gas: Updated inorganic precursor gases ``VolInorgGas``, each field
            shape ``(*batch,)`` ``[ug m^-3]``.
        og_conc: Updated condensable organic vapor concentrations, shape
            ``(*batch, n_oa)`` ``[ug m^-3]``.
        modal_wet: Final wet modal size-distribution parameters from post-``AEROPROC``
            wet ``GETPAR``, all fields shape ``(*batch, 3)``.
        cgr: 3rd-moment sulfate condensational growth rates ``(Aitken, Accum)``
            from ``VOLINORG``, shape ``(*batch, 2)`` ``[m^3 m^-3 s^-1]``.
        orgmoles: Equilibrium absorbing organic aerosol moles from ``ORGAER``,
            shape ``(*batch,)`` ``[umol m^-3]``.
        merge_fracs: Aitken-to-Accumulation mode-merge fractions ``(fnum, fm2, fm3)``,
            shape ``(*batch, 3)`` ``[1]``.
    """

    aero: AeroState
    inorg_gas: VolInorgGas
    og_conc: jax.Array
    modal_wet: AeroModalParams
    cgr: jax.Array
    orgmoles: jax.Array
    merge_fracs: jax.Array


# ---------------------------------------------------------------------------
# Vertical-layer chunked scan helper for memory-safe 3D / CONUS execution
# ---------------------------------------------------------------------------
def _apply_chunked_z(fn, trees, chunk_z: int | None, *, checkpoint_chunks: bool = False):
    """Apply ``fn`` across leading vertical axis ``nz``, optionally chunked via ``jax.lax.scan``.

    Args:
        fn: Callable taking ``*trees`` with leading axis ``cz`` and returning a PyTree
            with matching leading axis ``cz``.
        trees: Tuple of input PyTrees whose non-``None`` array leaves share leading
            axis ``nz``.
        chunk_z: Optional vertical chunk size ``>= 1``. If ``None`` or ``>= nz``,
            executes ``fn(*trees)`` directly without scanning.
        checkpoint_chunks: If ``True`` and chunking is active, wrap each scanned
            chunk in ``jax.checkpoint`` to minimize reverse-mode AD activation memory.

    Returns:
        Output PyTree with leading axis ``nz``.
    """
    leaves = [x for x in jax.tree_util.tree_leaves(trees) if x is not None]
    nz = leaves[0].shape[0]

    if chunk_z is None:
        return fn(*trees)

    cz = int(chunk_z)
    if cz < 1:
        raise ValueError(f"chunk_z must be a positive integer or None, got {chunk_z}")
    if cz >= nz:
        return fn(*trees)

    n_chunks = (nz + cz - 1) // cz
    nz_pad = n_chunks * cz
    pad = nz_pad - nz

    def _chunk_leaf(arr: jax.Array) -> jax.Array:
        if pad > 0:
            pad_width = ((0, pad),) + ((0, 0),) * (arr.ndim - 1)
            arr = jnp.pad(arr, pad_width, mode="edge")
        return arr.reshape((n_chunks, cz) + arr.shape[1:])

    chunked_trees = jax.tree_util.tree_map(_chunk_leaf, trees)

    def _scan_body(_carry, chunk_in):
        out = fn(*chunk_in)
        return None, out

    if checkpoint_chunks:
        _scan_body = jax.checkpoint(_scan_body)

    _, chunked_out = jax.lax.scan(_scan_body, None, chunked_trees)

    def _unchunk_leaf(arr: jax.Array) -> jax.Array:
        return arr.reshape((nz_pad,) + arr.shape[2:])[:nz]

    return jax.tree_util.tree_map(_unchunk_leaf, chunked_out)


# ---------------------------------------------------------------------------
# 0D / arbitrary-batch AEROPROC orchestrator
# ---------------------------------------------------------------------------
def aero_step(
    aero_table: AeroTable,
    soa_table: SoaTable,
    state: AeroState,
    inorg_gas: VolInorgGas,
    og_conc: jax.Array,
    rog_dconc: jax.Array,
    temp: jax.Array | float,
    pres_pa: jax.Array | float,
    rh: jax.Array | float,
    dt_sec: jax.Array | float,
    so4rate: jax.Array | float = 0.0,
    *,
    volinorg_dt_substep_max: float = AERO_DYN_TSTEP,
    volinorg_n_substeps: int | None = None,
    fastcoag: bool = True,
    coag_moments: int = 2,
    do_modemerge: bool = True,
    minchk: bool = True,
    gas_mw: tuple[float, float, float, float] = (
        MW_SULF_DEFAULT,
        MW_NH3_DEFAULT,
        MW_HNO3_DEFAULT,
        MW_HCL_DEFAULT,
    ),
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    volinorg_stop_grad_coarse_rev: bool = False,
) -> AeroStepResult:
    """Advance full CMAQ v6.0 ``AEROPROC`` over a single cell or arbitrary batch ``(*batch,)``.

    Executes the exact ``aero_subs.F`` operator sequence:
        1. Enforce coarse-mode minimum number floor (``aero_subs.F`` L319-320).
        2. ``ORGAER`` (:func:`cmaq_jax.soa.soa_step`): initial wet ``GETPAR``,
           equilibrium SVOC partitioning, non-volatile ROG yields, and ``AORGH2O``.
        3. ``VOLINORG`` (:func:`cmaq_jax.volinorg.volinorg_step`): wet ``GETPAR``,
           ``NEWPART3``, ``H2SO4`` condensation, fine ISORROPIA II equilibrium, and
           coarse dynamic sub-stepping, producing growth rates ``cgr``.
        4. ``COAG`` + ``MODEMERGE`` (:func:`cmaq_jax.microphysics.microphysics_step`):
           coagulation and Aitken-to-Accumulation mode merging driven by ``cgr``,
           followed by final wet ``GETPAR`` and ``UPDATE_AERO`` dry ``srf`` write-back.

    Args:
        aero_table: Static :class:`AeroTable` from ``load_aero_table()``.
        soa_table: Static :class:`SoaTable` from ``load_soa_table()``.
        state: Prognostic ``AeroState``:
            - ``mass``: ``(*batch, n_aerospc, 3)`` ``[ug m^-3]``
            - ``num``:  ``(*batch, 3)`` ``[# m^-3]``
            - ``srf``:  ``(*batch, 3)`` ``[m^2 m^-3]`` (dry surface area ``pi * M2_dry``)
        inorg_gas: Inorganic precursor gases ``VolInorgGas`` ``(sulf, nh3, hno3, hcl)``,
            each shape ``(*batch,)`` ``[ug m^-3]``.
        og_conc: Condensable organic vapor concentrations, shape ``(*batch, n_oa)`` ``[ug m^-3]``.
        rog_dconc: Reacted ROG counter increments over ``dt_sec``, shape ``(*batch, n_oa)`` ``[ppmV]``.
        temp: Ambient air temperature, shape ``(*batch,)`` ``[K]``.
        pres_pa: Ambient air pressure, shape ``(*batch,)`` ``[Pa]``.
        rh: Ambient fractional relative humidity in ``[0.005, 0.99]``, shape ``(*batch,)`` ``[1]``.
        dt_sec: Synchronization time step, scalar or shape ``(*batch,)`` ``[s]``.
        so4rate: Gas-phase ``H2SO4`` production rate from ``SULRXN / dt_sec``,
            scalar or shape ``(*batch,)`` ``[ug H2SO4 m^-3 s^-1]``.
        volinorg_dt_substep_max: Maximum coarse-mode ``VOLINORG`` sub-step ``[s]`` (default ``90.0``).
        volinorg_n_substeps: Optional static sub-step count for ``VOLINORG`` (required when
            ``dt_sec`` is a JAX tracer).
        fastcoag: Use ``GETCOAGS`` (``True``, CMAQ default) or Gauss-Hermite quadrature (``False``).
        coag_moments: Number of coagulating moments (``2`` CMAQ v6.0 default, or ``3``).
        do_modemerge: Enable Aitken-to-Accumulation mode merging (default ``True``).
        minchk: Enforce CMAQ ``CONMIN`` / ``aeromode_minNum`` floors (default ``True``;
            set ``False`` for raw machine-precision elemental mass-balance verification).
        gas_mw: Molecular weights ``(SULF, NH3, HNO3, HCl)`` ``[g mol^-1]``.
        isorropia_compat: ISORROPIA II switches (:class:`IsorropiaCompat`); default reproduces CMAQ v6.0.
        volinorg_stop_grad_coarse_rev: If ``True``, stop gradients through both
            ``iso_rev.h_plus`` and ``iso_rev.gas`` in ``VOLINORG`` coarse-mode
            dynamic sub-stepping (bit-for-bit identical forward output;
            unconditionally stabilizes multi-hour adjoints).

    Returns:
        :class:`AeroStepResult` with leading shape ``(*batch,)``.
    """
    # 0. Coarse-mode minimum number floor (aero_subs.F L319-320)
    num_in = jnp.asarray(state.num, dtype=jnp.float64)
    if minchk:
        min_num, _ = calc_aeromode_min_moments(aero_table)
        num_in = num_in.at[..., ICOR].set(_safe_floor(num_in[..., ICOR], min_num[ICOR]))
    state_in = AeroState(
        mass=jnp.asarray(state.mass, dtype=jnp.float64),
        num=num_in,
        srf=jnp.asarray(state.srf, dtype=jnp.float64),
    )

    # 1. ORGAER: secondary organic aerosol partitioning & AORGH2O (aero_subs.F L329)
    soa_res = soa_step(
        aero_table,
        soa_table,
        state_in,
        og_conc,
        rog_dconc,
        temp,
        pres_pa,
        rh,
        dt_sec,
        minchk=minchk,
    )

    # 2. GETPAR + VOLINORG: NPF, H2SO4 condensation, fine equilibrium & coarse mass transfer (L341-346)
    vol_res = volinorg_step(
        aero_table,
        soa_res.aero,
        inorg_gas,
        temp,
        pres_pa,
        rh,
        dt_sec,
        so4rate,
        dt_substep_max=volinorg_dt_substep_max,
        n_substeps=volinorg_n_substeps,
        minchk=minchk,
        gas_mw=gas_mw,
        isorropia_compat=isorropia_compat,
        stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
    )

    # 3. COAG + MODEMERGE + final wet GETPAR + UPDATE_AERO dry srf (L348-705)
    micro_res = microphysics_step(
        aero_table,
        vol_res.aero,
        temp,
        pres_pa,
        dt_sec,
        vol_res.cgr,
        fastcoag=fastcoag,
        coag_moments=coag_moments,
        do_modemerge=do_modemerge,
        minchk=minchk,
    )

    return AeroStepResult(
        aero=micro_res.aero,
        inorg_gas=vol_res.gas,
        og_conc=soa_res.og_conc,
        modal_wet=micro_res.modal_wet,
        cgr=vol_res.cgr,
        orgmoles=soa_res.orgmoles,
        merge_fracs=micro_res.merge_fracs,
    )


# ---------------------------------------------------------------------------
# CHEM <-> AERO helpers (KHETERO, CONVERT_CONC, HETCHEM_UPDATE_AERO)
# ---------------------------------------------------------------------------
def _extract_het_gas_conc(aero_map: AeroMechMap, conc: jax.Array) -> HetGasConc:
    """Extract :class:`HetGasConc` ``[ppmV]`` from ``conc: (*batch, n_spc)`` via static indices."""
    c = jnp.asarray(conc, dtype=jnp.float64)
    z = jnp.zeros(c.shape[:-1], dtype=jnp.float64)
    fields = [c[..., idx] if idx >= 0 else z for idx in aero_map.het_gas_gc_idx]
    return HetGasConc(
        so2=fields[0],
        no2=fields[1],
        oh=fields[2],
        h2o2=fields[3],
        form=fields[4],
        pna=fields[5],
        o3=fields[6],
        mepx=fields[7],
        pacd=fields[8],
    )


@op_scope("hetchem")
def compute_khetero_3d(
    aero_map: AeroMechMap,
    aero: AeroState,
    conc: jax.Array,
    temp: jax.Array,
    pres: jax.Array,
    h2o: jax.Array,
    *,
    rj: jax.Array | None = None,
    lsunlight: jax.Array | None = None,
    airdens: jax.Array | None = None,
    chunk_z: int | None = None,
    checkpoint_chunks: bool = False,
    minchk: bool = True,
    return_wet_m2: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Compute 3D CMAQ heterogeneous reaction rates ``KHETERO`` for gas-phase ``CHEM``.

    Ports the ``HETCHEM_RATES`` call in CMAQ ``rbdriver.F`` L410: extracts gas-phase
    oxidants (``SO2``, ``NO2``, ``OH``, ``H2O2``, ``FORM``, ``PNA``, ``O3``, ``MEPX``,
    ``PACD``) and ``J(HNO3)`` from ``(conc, rj)`` and evaluates all mechanism
    ``HETERO_*`` rates over ``(nz, ny, nx)`` with optional vertical-layer chunking.

    Args:
        aero_map: Compiled :class:`AeroMechMap`.
        aero: 3D prognostic ``AeroState`` with ``mass: (nz, ny, nx, n_aerospc, 3) [ug m^-3]``,
            ``num: (nz, ny, nx, 3) [# m^-3]``, ``srf: (nz, ny, nx, 3) [m^2 m^-3]``.
        conc: 3D gas-phase mixing ratios, shape ``(nz, ny, nx, n_spc)`` ``[ppmV]``.
        temp: 3D air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres: 3D air pressure, shape ``(nz, ny, nx)`` ``[atm]``.
        h2o: 3D water vapor mixing ratio, shape ``(nz, ny, nx)`` ``[ppmV]``.
        rj: Optional 3D photolysis rates, shape ``(nz, ny, nx, n_photab)`` ``[min^-1]``
            (used to extract ``j_hno3`` for ``HETERO_ANO3``).
        lsunlight: Optional 3D daytime mask, shape ``(nz, ny, nx)`` ``[bool]``
            (defaults to ``True`` everywhere).
        airdens: Optional 3D air mass density, shape ``(nz, ny, nx)`` ``[kg m^-3]``
            (computed via ``air_density_kg_m3(temp, pres, h2o)`` when ``None``).
        chunk_z: Optional vertical chunk size for memory-safe ``jax.lax.scan`` over ``nz``.
        checkpoint_chunks: If ``True``, checkpoint each vertical scan chunk for AD.
        minchk: Enforce CMAQ ``CONMIN`` floors matching ``HETCHEM_EXTRACT_AERO``.

    Returns:
        Heterogeneous rate constants ``het``, shape ``(nz, ny, nx, len(het_names))``
        ``[ppm^(1 - nreact) min^-1]``.
    """
    temp_f64 = jnp.asarray(temp, dtype=jnp.float64)
    pres_f64 = jnp.asarray(pres, dtype=jnp.float64)
    h2o_f64 = jnp.asarray(h2o, dtype=jnp.float64)
    conc_f64 = jnp.asarray(conc, dtype=jnp.float64)
    grid_shape = temp_f64.shape

    rho = (
        jnp.asarray(airdens, dtype=jnp.float64)
        if airdens is not None
        else air_density_kg_m3(temp_f64, pres_f64, h2o_f64)
    )
    sun = (
        jnp.asarray(lsunlight, dtype=jnp.bool_)
        if lsunlight is not None
        else jnp.ones(grid_shape, dtype=jnp.bool_)
    )
    if rj is not None and aero_map.j_hno3_idx >= 0:
        j_hno3 = jnp.asarray(rj, dtype=jnp.float64)[..., aero_map.j_hno3_idx]
    else:
        j_hno3 = jnp.zeros(grid_shape, dtype=jnp.float64)

    gas_conc = _extract_het_gas_conc(aero_map, conc_f64)
    aero_f64 = AeroState(
        mass=jnp.asarray(aero.mass, dtype=jnp.float64),
        num=jnp.asarray(aero.num, dtype=jnp.float64),
        srf=jnp.asarray(aero.srf, dtype=jnp.float64),
    )

    def _eval_block(st_b, t_b, p_b, w_b, d_b, g_b, j_b, sun_b):
        b_shape = t_b.shape
        n_cells = int(math.prod(b_shape))
        st_flat = jax.tree_util.tree_map(lambda a: a.reshape((n_cells,) + a.shape[len(b_shape):]), st_b)
        g_flat = jax.tree_util.tree_map(lambda a: a.reshape((n_cells,)), g_b)
        if return_wet_m2:
            def _het_and_m2(st_c, t_c, p_c, w_c, d_c, g_c, j_c, s_c):
                h_c, p_out = calc_hetchem_rates(
                    aero_map.aero_table,
                    st_c,
                    t_c,
                    p_c,
                    w_c,
                    het_names=aero_map.het_names,
                    airdens=d_c,
                    gas_conc=g_c,
                    j_hno3=j_c,
                    lsunlight=s_c,
                    minchk=minchk,
                    return_params=True,
                )
                return h_c, jax.lax.stop_gradient(p_out.m2[IACC])

            het_flat, m2_j_flat = jax.vmap(_het_and_m2)(
                st_flat,
                t_b.reshape((n_cells,)),
                p_b.reshape((n_cells,)),
                w_b.reshape((n_cells,)),
                d_b.reshape((n_cells,)),
                g_flat,
                j_b.reshape((n_cells,)),
                sun_b.reshape((n_cells,)),
            )
            return het_flat.reshape(b_shape + (len(aero_map.het_names),)), m2_j_flat.reshape(b_shape)
        het_flat = jax.vmap(
            lambda st_c, t_c, p_c, w_c, d_c, g_c, j_c, s_c: calc_hetchem_rates(
                aero_map.aero_table,
                st_c,
                t_c,
                p_c,
                w_c,
                het_names=aero_map.het_names,
                airdens=d_c,
                gas_conc=g_c,
                j_hno3=j_c,
                lsunlight=s_c,
                minchk=minchk,
            )
        )(
            st_flat,
            t_b.reshape((n_cells,)),
            p_b.reshape((n_cells,)),
            w_b.reshape((n_cells,)),
            d_b.reshape((n_cells,)),
            g_flat,
            j_b.reshape((n_cells,)),
            sun_b.reshape((n_cells,)),
        )
        return het_flat.reshape(b_shape + (len(aero_map.het_names),))

    return _apply_chunked_z(
        _eval_block,
        (aero_f64, temp_f64, pres_f64, h2o_f64, rho, gas_conc, j_hno3, sun),
        chunk_z,
        checkpoint_chunks=checkpoint_chunks,
    )


def inject_aero_into_chem_conc(
    aero_map: AeroMechMap,
    conc: jax.Array,
    aero: AeroState,
    airdens: jax.Array,
    *,
    zero_counters: bool = True,
) -> jax.Array:
    """Inject mechanism-embedded modal aerosol species from ``aero.mass`` into ``conc``.

    Matches CMAQ ``rbdriver.F`` L486-488 (``FORWARD_CONV * (1/DENS) * CONC``):
    converts the 25 CB6r5-AE7 modal aerosol species participating in heterogeneous
    reactions from ``[ug m^-3]`` to ``[ppmV]`` via ``ppm = mass / (gasconv * mw)``,
    and optionally zeroes reaction counters before ROS3 integration.

    Args:
        aero_map: Compiled :class:`AeroMechMap`.
        conc: Gas-phase mixing ratios, shape ``(*batch, n_spc)`` ``[ppmV]``.
        aero: Prognostic ``AeroState`` with ``mass: (*batch, n_aerospc, 3)`` ``[ug m^-3]``.
        airdens: Air mass density, shape ``(*batch,)`` ``[kg m^-3]``.
        zero_counters: If ``True`` (default), reset ``rxn_counter_gc_idx`` slots to ``0.0``
            so ROS3 accumulates fresh per-step production.

    Returns:
        Updated ``conc`` ready for ``chem_step`` / ``chem_3d_step``, shape
        ``(*batch, n_spc)`` ``[ppmV]``.
    """
    c = jnp.asarray(conc, dtype=jnp.float64)
    if zero_counters and len(aero_map.rxn_counter_gc_idx) > 0:
        ctr_idx = jnp.asarray(aero_map.rxn_counter_gc_idx, dtype=jnp.int32)
        c = c.at[..., ctr_idx].set(0.0)

    if len(aero_map.chem_aero_gc_idx) == 0:
        return c

    gc_idx = jnp.asarray(aero_map.chem_aero_gc_idx, dtype=jnp.int32)
    spc_idx = jnp.asarray(aero_map.chem_aero_spc_idx, dtype=jnp.int32)
    mode_idx = jnp.asarray(aero_map.chem_aero_mode_idx, dtype=jnp.int32)

    gasconv = jnp.asarray(airdens, dtype=jnp.float64)[..., None] * INV_MWAIR
    aero_ugm3 = jnp.asarray(aero.mass, dtype=jnp.float64)[..., spc_idx, mode_idx]
    aero_ppm = _safe_div(aero_ugm3, gasconv * aero_map.chem_aero_mw)
    return c.at[..., gc_idx].set(_clip_nonneg(aero_ppm))


def extract_aero_from_chem_conc(
    aero_map: AeroMechMap,
    conc: jax.Array,
    aero: AeroState,
    airdens: jax.Array,
) -> AeroState:
    """Write ROS3-updated mechanism-embedded aerosol species back into ``aero.mass``.

    Matches CMAQ ``rbdriver.F`` L589-591 (``REVERSE_CONV * DENS * Y``): converts the
    25 CB6r5-AE7 modal aerosol species from ``[ppmV]`` back to ``[ug m^-3]`` via
    ``mass = ppm * gasconv * mw``.

    Args:
        aero_map: Compiled :class:`AeroMechMap`.
        conc: Post-ROS3 mixing ratios, shape ``(*batch, n_spc)`` ``[ppmV]``.
        aero: Pre-ROS3 ``AeroState`` with ``mass: (*batch, n_aerospc, 3)`` ``[ug m^-3]``.
        airdens: Air mass density, shape ``(*batch,)`` ``[kg m^-3]``.

    Returns:
        ``AeroState`` with updated ``mass`` ``[ug m^-3]`` (``num`` and ``srf`` unchanged;
        call :func:`hetchem_update_aero_srf` next to update ``srf``).
    """
    if len(aero_map.chem_aero_gc_idx) == 0:
        return aero

    gc_idx = jnp.asarray(aero_map.chem_aero_gc_idx, dtype=jnp.int32)
    spc_idx = jnp.asarray(aero_map.chem_aero_spc_idx, dtype=jnp.int32)
    mode_idx = jnp.asarray(aero_map.chem_aero_mode_idx, dtype=jnp.int32)

    gasconv = jnp.asarray(airdens, dtype=jnp.float64)[..., None] * INV_MWAIR
    aero_ppm = _clip_nonneg(jnp.asarray(conc, dtype=jnp.float64)[..., gc_idx])
    aero_ugm3 = aero_ppm * gasconv * aero_map.chem_aero_mw
    mass_new = jnp.asarray(aero.mass, dtype=jnp.float64).at[..., spc_idx, mode_idx].set(aero_ugm3)
    return AeroState(mass=mass_new, num=aero.num, srf=aero.srf)


def hetchem_update_aero_srf(
    aero_table: AeroTable,
    aero_pre: AeroState,
    aero_post: AeroState,
    *,
    minchk: bool = True,
) -> AeroState:
    """Update dry aerosol surface area after heterogeneous chemistry (``HETCHEM_UPDATE_AERO``).

    Matches CMAQ ``aerosol_chemistry_utils.F`` lines 80-100 (``HETCHEM_EXTRACT_AERO``)
    and 144-159 (``HETCHEM_UPDATE_AERO``): runs wet ``GETPAR(fixed_sg=False)`` to
    clamp any out-of-range ``sigma_g`` before extracting ``M2_dry_init``, then holds
    ``sigma_g`` fixed and rescales dry 2nd moment by ``(M3_dry_post / M3_dry_pre)^(2/3)``.

    Args:
        aero_table: Static :class:`AeroTable`.
        aero_pre: Pre-``CHEM`` ``AeroState`` with ``mass: (*batch, n_aerospc, 3) [ug m^-3]``,
            ``num: (*batch, 3) [# m^-3]``, ``srf: (*batch, 3) [m^2 m^-3]``.
        aero_post: Post-``CHEM`` ``AeroState`` with updated ``mass``.
        minchk: Enforce CMAQ ``CONMIN`` floors when computing dry/wet moments.

    Returns:
        Updated ``AeroState`` with rescaled dry ``srf = pi * M2_dry_final`` ``[m^2 m^-3]``.
    """
    modal_pre_wet = getpar(aero_table, aero_pre, wet=True, fixed_sg=False, minchk=minchk)
    _, _, m3_dry_init, _, _ = calc_dry_wet_moments(
        aero_table, aero_pre, minchk=minchk
    )
    m2_dry_init = modal_pre_wet.m2 * jnp.exp(
        (2.0 / 3.0) * (jnp.log(m3_dry_init) - jnp.log(modal_pre_wet.m3))
    )
    _, _, m3_dry_final, _, _ = calc_dry_wet_moments(
        aero_table, aero_post, minchk=minchk
    )
    log_ratio = jnp.log(m3_dry_final) - jnp.log(m3_dry_init)
    m2_dry_final = m2_dry_init * jnp.exp((2.0 / 3.0) * log_ratio)
    return AeroState(
        mass=aero_post.mass,
        num=aero_post.num,
        srf=PI * m2_dry_final,
    )


# ---------------------------------------------------------------------------
# 3D AERO_DRIVER entry point with optional vertical-layer chunked scan
# ---------------------------------------------------------------------------
@op_scope("aero")
def aero_3d_step(
    aero_map: AeroMechMap,
    conc: jax.Array,
    nr_conc: jax.Array | None,
    aero: AeroState,
    temp: jax.Array,
    pres: jax.Array,
    h2o: jax.Array,
    dt_sec: float | jax.Array,
    *,
    airdens: jax.Array | None = None,
    chunk_z: int | None = None,
    checkpoint_chunks: bool = False,
    volinorg_dt_substep_max: float = AERO_DYN_TSTEP,
    volinorg_n_substeps: int | None = None,
    fastcoag: bool = True,
    coag_moments: int = 2,
    do_modemerge: bool = True,
    minchk: bool = True,
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    volinorg_stop_grad_coarse_rev: bool = False,
    return_wet_m2: bool = False,
) -> tuple[jax.Array, jax.Array | None, AeroState] | tuple[jax.Array, jax.Array | None, AeroState, jax.Array]:
    """Advance full 3D CMAQ v6.0 ``AERO_DRIVER`` over a ``(nz, ny, nx)`` domain.

    Performs CMAQ ``aero_driver.F`` lines 330-420 across all grid cells:
    1. Converts pressure ``[atm] -> [Pa]``, computes air density ``[kg m^-3]`` (if
       omitted) and fractional ``RH in [0.005, 0.99]`` via ``jnp.where`` clamping.
    2. Extracts inorganic precursors (``SULF``, ``NH3``, ``HNO3``, ``HCl``) and
       condensable organic vapors (15 GC + 10 NR) from ``[ppmV]`` to ``[ug m^-3]``,
       computes ``so4rate = SULRXN_ugm3 / dt_sec`` ``[ug H2SO4 m^-3 s^-1]``, and
       extracts ROG reaction counters (``TRPRXN``, ``ISOPRXN``, ``SESQRXN``,
       ``PCSOARXN``) in ``[ppmV]``.
    3. Runs :func:`aero_step` (``ORGAER -> VOLINORG -> COAG/MODEMERGE``), optionally
       chunked along vertical axis ``nz`` via ``jax.lax.scan`` when ``chunk_z`` is set.
    4. Writes updated inorganic and organic gases back to ``(conc, nr_conc)`` in
       ``[ppmV]``, resets all reaction counters (``SULRXN``, ``ISOPRXN``, ``TRPRXN``,
       ``SESQRXN``, ``PCSOARXN``, ``SO4HRXN``) to ``0.0``, and syncs mechanism-embedded
       aerosol slots in ``conc``.

    Args:
        aero_map: Compiled :class:`AeroMechMap`.
        conc: 3D gas-phase mixing ratios, shape ``(nz, ny, nx, n_spc)`` ``[ppmV]``.
        nr_conc: Optional 3D non-reactive gas mixing ratios (``NH3``, ``SVISO1``-``SVMT6``),
            shape ``(nz, ny, nx, n_nr)`` ``[ppmV]``. When ``None``, ``NH3`` and NR
            organic vapors default to ``0.0`` and ``None`` is returned.
        aero: 3D prognostic ``AeroState``:
            - ``mass``: ``(nz, ny, nx, n_aerospc, 3)`` ``[ug m^-3]``
            - ``num``:  ``(nz, ny, nx, 3)`` ``[# m^-3]``
            - ``srf``:  ``(nz, ny, nx, 3)`` ``[m^2 m^-3]`` (dry surface area)
        temp: 3D air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres: 3D air pressure, shape ``(nz, ny, nx)`` ``[atm]``.
        h2o: 3D water vapor mixing ratio, shape ``(nz, ny, nx)`` ``[ppmV]``.
        dt_sec: Synchronization time step, scalar ``()`` ``[s]``.
        airdens: Optional 3D air mass density, shape ``(nz, ny, nx)`` ``[kg m^-3]``.
        chunk_z: Optional vertical chunk size for memory-safe ``jax.lax.scan`` over ``nz``
            (``None`` evaluates all ``nz`` layers in one flat ``vmap``).
        checkpoint_chunks: If ``True`` and ``chunk_z`` is active, wrap scanned chunks
            in ``jax.checkpoint``.
        volinorg_dt_substep_max: Maximum coarse-mode ``VOLINORG`` sub-step ``[s]`` (default ``90.0``).
        volinorg_n_substeps: Optional static ``VOLINORG`` sub-step count (auto-computed
            when ``dt_sec`` is concrete; required if ``dt_sec`` is a JAX tracer).
        fastcoag: Use ``GETCOAGS`` (``True``) or Gauss-Hermite quadrature (``False``).
        coag_moments: Number of coagulating moments (``2`` or ``3``).
        do_modemerge: Enable Aitken-to-Accumulation mode merging (default ``True``).
        minchk: Enforce CMAQ minimum concentration floors (default ``True``).
        isorropia_compat: ISORROPIA II switches (:class:`IsorropiaCompat`); default reproduces CMAQ v6.0.
        volinorg_stop_grad_coarse_rev: If ``True``, stop gradients through both
            ``iso_rev.h_plus`` and ``iso_rev.gas`` in ``VOLINORG`` coarse-mode
            dynamic sub-stepping (bit-for-bit identical forward output;
            unconditionally stabilizes multi-hour adjoints).

    Returns:
        Tuple ``(conc_out, nr_conc_out, aero_out)``:
            - ``conc_out``: Updated gas mixing ratios, shape ``(nz, ny, nx, n_spc)`` ``[ppmV]``.
            - ``nr_conc_out``: Updated NR mixing ratios, shape ``(nz, ny, nx, n_nr)`` ``[ppmV]``
              (or ``None`` if input ``nr_conc`` was ``None``).
            - ``aero_out``: Updated 3D ``AeroState`` with dry ``srf``.
    """
    conc_f64 = jnp.asarray(conc, dtype=jnp.float64)
    nr_f64 = None if nr_conc is None else jnp.asarray(nr_conc, dtype=jnp.float64)
    aero_f64 = AeroState(
        mass=jnp.asarray(aero.mass, dtype=jnp.float64),
        num=jnp.asarray(aero.num, dtype=jnp.float64),
        srf=jnp.asarray(aero.srf, dtype=jnp.float64),
    )
    temp_f64 = jnp.asarray(temp, dtype=jnp.float64)
    pres_f64 = jnp.asarray(pres, dtype=jnp.float64)
    h2o_f64 = jnp.asarray(h2o, dtype=jnp.float64)
    # Resolve static VOLINORG sub-step count once before any chunked scan.
    # Check dt_sec before jnp.asarray so concrete Python/NumPy floats stay static inside jax.jit.
    if volinorg_n_substeps is None:
        if isinstance(dt_sec, jax.core.Tracer):
            raise ValueError(
                "volinorg_n_substeps must be passed as a static int when dt_sec is a JAX tracer"
            )
        dt_val = float(np.max(np.asarray(dt_sec)))
        resolved_n_substeps = max(
            1, int(math.ceil(max(dt_val, 0.0) / float(volinorg_dt_substep_max)))
        )
    else:
        resolved_n_substeps = int(volinorg_n_substeps)

    dt_f64 = jnp.asarray(dt_sec, dtype=jnp.float64)

    rho_3d = (
        jnp.asarray(airdens, dtype=jnp.float64)
        if airdens is not None
        else air_density_kg_m3(temp_f64, pres_f64, h2o_f64)
    )
    pres_pa_3d = pres_f64 * STDATMPA
    rh_3d = calc_rh_from_h2o(temp_f64, pres_f64, h2o_f64)

    a_tab = aero_map.aero_table
    s_tab = aero_map.soa_table
    mw_sulf, mw_nh3, mw_hno3, mw_hcl = aero_map.gas_mw

    og_gc_oa_idx = jnp.asarray(aero_map.og_gc_oa_idx, dtype=jnp.int32)
    og_gc_spc_idx = jnp.asarray(aero_map.og_gc_spc_idx, dtype=jnp.int32)
    og_nr_oa_idx = jnp.asarray(aero_map.og_nr_oa_idx, dtype=jnp.int32)
    og_nr_spc_idx = jnp.asarray(aero_map.og_nr_spc_idx, dtype=jnp.int32)
    rog_gc_oa_idx = jnp.asarray(aero_map.rog_gc_oa_idx, dtype=jnp.int32)
    rog_gc_spc_idx = jnp.asarray(aero_map.rog_gc_spc_idx, dtype=jnp.int32)
    ctr_gc_idx = jnp.asarray(aero_map.rxn_counter_gc_idx, dtype=jnp.int32)

    def _aero_block(c_b, nr_b, st_b, t_b, p_pa_b, rh_b, rho_b):
        b_shape = t_b.shape
        gasconv = rho_b * INV_MWAIR  # (*b_shape,) [mol_air m^-3]
        zeros_b = jnp.zeros(b_shape, dtype=jnp.float64)

        # 1. Extract inorganic precursors [ppmV] -> [ug m^-3] (PRECURSOR_DATA.F)
        sulf_ppm = _clip_nonneg(c_b[..., aero_map.sulf_gc_idx]) if aero_map.sulf_gc_idx >= 0 else zeros_b
        hno3_ppm = _clip_nonneg(c_b[..., aero_map.hno3_gc_idx]) if aero_map.hno3_gc_idx >= 0 else zeros_b
        if aero_map.hcl_gc_idx >= 0:
            hcl_ppm = _clip_nonneg(c_b[..., aero_map.hcl_gc_idx])
        elif nr_b is not None and aero_map.hcl_nr_idx >= 0:
            hcl_ppm = _clip_nonneg(nr_b[..., aero_map.hcl_nr_idx])
        else:
            hcl_ppm = zeros_b
        if nr_b is not None and aero_map.nh3_nr_idx >= 0:
            nh3_ppm = _clip_nonneg(nr_b[..., aero_map.nh3_nr_idx])
        elif aero_map.nh3_gc_idx >= 0:
            nh3_ppm = _clip_nonneg(c_b[..., aero_map.nh3_gc_idx])
        else:
            nh3_ppm = zeros_b

        inorg_gas = VolInorgGas.from_ppm(
            sulf_ppm, nh3_ppm, hno3_ppm, hcl_ppm, rho_b, gas_mw=aero_map.gas_mw
        )

        # SULRXN counter -> so4rate [ug H2SO4 m^-3 s^-1] (aero_driver.F L367)
        if aero_map.sulrxn_gc_idx >= 0:
            sulrxn_ppm = _clip_nonneg(c_b[..., aero_map.sulrxn_gc_idx])
            sulrxn_ugm3 = sulrxn_ppm * gasconv * mw_sulf
            so4rate = _safe_div(sulrxn_ugm3, dt_f64)
        else:
            so4rate = zeros_b

        # 2. Extract organic vapors [ppmV] -> [ug m^-3] & ROG counters [ppmV] (ORG_DEFN.F)
        og_ppm = jnp.zeros(b_shape + (s_tab.n_oa,), dtype=jnp.float64)
        if len(aero_map.og_gc_oa_idx) > 0:
            og_ppm = og_ppm.at[..., og_gc_oa_idx].set(_clip_nonneg(c_b[..., og_gc_spc_idx]))
        if nr_b is not None and len(aero_map.og_nr_oa_idx) > 0:
            og_ppm = og_ppm.at[..., og_nr_oa_idx].set(_clip_nonneg(nr_b[..., og_nr_spc_idx]))
        og_ugm3 = s_tab.vapors_from_ppm(og_ppm, rho_b, apply_floor=False)

        rog_dconc = jnp.zeros(b_shape + (s_tab.n_oa,), dtype=jnp.float64)
        if len(aero_map.rog_gc_oa_idx) > 0:
            rog_dconc = rog_dconc.at[..., rog_gc_oa_idx].set(
                _clip_nonneg(c_b[..., rog_gc_spc_idx])
            )

        # 3. Full AEROPROC step (ORGAER -> VOLINORG -> COAG/MODEMERGE)
        res = aero_step(
            a_tab,
            s_tab,
            st_b,
            inorg_gas,
            og_ugm3,
            rog_dconc,
            t_b,
            p_pa_b,
            rh_b,
            dt_f64,
            so4rate,
            volinorg_dt_substep_max=volinorg_dt_substep_max,
            volinorg_n_substeps=resolved_n_substeps,
            fastcoag=fastcoag,
            coag_moments=coag_moments,
            do_modemerge=do_modemerge,
            minchk=minchk,
            gas_mw=aero_map.gas_mw,
            isorropia_compat=isorropia_compat,
            volinorg_stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
        )

        # 4. Write updated gases back to (conc, nr_conc) [ppmV] & zero counters
        sulf_out, nh3_out, hno3_out, hcl_out = res.inorg_gas.to_ppm(
            rho_b, gas_mw=aero_map.gas_mw
        )
        og_ppm_out = s_tab.vapors_to_ppm(res.og_conc, rho_b, apply_floor=False)

        c_out = c_b
        if aero_map.sulf_gc_idx >= 0:
            c_out = c_out.at[..., aero_map.sulf_gc_idx].set(_clip_nonneg(sulf_out))
        if aero_map.hno3_gc_idx >= 0:
            c_out = c_out.at[..., aero_map.hno3_gc_idx].set(_clip_nonneg(hno3_out))
        if aero_map.hcl_gc_idx >= 0:
            c_out = c_out.at[..., aero_map.hcl_gc_idx].set(_clip_nonneg(hcl_out))
        if nr_b is None and aero_map.nh3_gc_idx >= 0:
            c_out = c_out.at[..., aero_map.nh3_gc_idx].set(_clip_nonneg(nh3_out))
        if len(aero_map.og_gc_oa_idx) > 0:
            c_out = c_out.at[..., og_gc_spc_idx].set(_clip_nonneg(og_ppm_out[..., og_gc_oa_idx]))

        # Reset all reaction counters to 0.0 (UPDATE_PRECURSOR)
        if len(aero_map.rxn_counter_gc_idx) > 0:
            c_out = c_out.at[..., ctr_gc_idx].set(0.0)

        # Keep mechanism-embedded aerosol slots synced with aero_out.mass [ppmV]
        c_out = inject_aero_into_chem_conc(
            aero_map, c_out, res.aero, rho_b, zero_counters=False
        )

        nr_out = nr_b
        if nr_out is not None:
            if aero_map.nh3_nr_idx >= 0:
                nr_out = nr_out.at[..., aero_map.nh3_nr_idx].set(_clip_nonneg(nh3_out))
            if aero_map.hcl_gc_idx < 0 and aero_map.hcl_nr_idx >= 0:
                nr_out = nr_out.at[..., aero_map.hcl_nr_idx].set(_clip_nonneg(hcl_out))
            if len(aero_map.og_nr_oa_idx) > 0:
                nr_out = nr_out.at[..., og_nr_spc_idx].set(
                    _clip_nonneg(og_ppm_out[..., og_nr_oa_idx])
                )

        if return_wet_m2:
            return c_out, nr_out, res.aero, jax.lax.stop_gradient(res.modal_wet.m2[..., IACC])
        return c_out, nr_out, res.aero

    return _apply_chunked_z(
        _aero_block,
        (conc_f64, nr_f64, aero_f64, temp_f64, pres_pa_3d, rh_3d, rho_3d),
        chunk_z,
        checkpoint_chunks=checkpoint_chunks,
    )


# ---------------------------------------------------------------------------
# Differentiable PM2.5 diagnostic
# ---------------------------------------------------------------------------
def compute_pm25(
    aero_table: AeroTable,
    aero: AeroState,
    *,
    dry: bool = True,
    aerodynamic: bool = True,
    cutoff_m: float = 2.5e-6,
    minchk: bool = True,
) -> jax.Array:
    """Compute modal PM2.5 mass concentration ``[ug m^-3]`` across arbitrary batch shape.

    When ``aerodynamic=True`` (default, matching CMAQ ``aerosol_inlets.F`` ``AERO_INLET``
    and Jiang et al. 2006 Eq. 2), converts aerodynamic cutpoint ``D_ad = cutoff_m`` ``[m]``
    to equivalent Stokes diameter with Cunningham slip parameter ``B = 0.21470 um``:
    ``D_st = 0.5 * (sqrt(B^2 + 4 * D_ad * (D_ad + B) * (1000 / rhop)) - B)``
    and weights each lognormal mode ``m in {I, J, K}`` by
    ``f_m = 0.5 * (1 + erf((ln(D_st) - ln(dg_wet)) / (sqrt(2) * lnsg) - 3 * lnsg / sqrt(2)))``.
    When ``aerodynamic=False``, returns the direct sum of fine-mode (Aitken + Accum)
    non-tracer mass.

    Args:
        aero_table: Static :class:`AeroTable`.
        aero: Prognostic ``AeroState`` with ``mass: (*batch, n_aerospc, 3) [ug m^-3]``,
            ``num: (*batch, 3) [# m^-3]``, ``srf: (*batch, 3) [m^2 m^-3]``.
        dry: If ``True`` (default), exclude water (``AH2O``, ``AORGH2O``) and tracers;
            if ``False``, include aerosol water (still excluding tracers).
        aerodynamic: If ``True`` (default), apply CMAQ ``AERO_INLET`` aerodynamic cutoff
            fractions (with Cunningham slip correction) across all 3 modes; if ``False``,
            sum Aitken + Accum modes.
        cutoff_m: Aerodynamic diameter cutoff ``[m]`` (default ``2.5e-6`` for PM2.5).
        minchk: Apply ``CONMIN`` floors when diagnosing modal parameters.

    Returns:
        PM2.5 mass concentration, shape ``(*batch,)`` ``[ug m^-3]``.
    """
    mass_clean = sanitize_aero_mass(aero_table, aero.mass, minchk=minchk)
    mask = aero_table.dry_mass_mask if dry else aero_table.wet_mass_mask
    mode_mass = jnp.sum(jnp.where(mask, mass_clean, 0.0), axis=-2)  # (*batch, 3)

    if not aerodynamic:
        return mode_mass[..., IAIT] + mode_mass[..., IACC]

    modal_wet = getpar(aero_table, aero, wet=True, fixed_sg=False, minchk=minchk)
    d_ad = jnp.asarray(cutoff_m, dtype=jnp.float64)
    d_st = 0.5 * (
        jnp.sqrt(
            B_SLIP_M * B_SLIP_M
            + 4.0 * d_ad * (d_ad + B_SLIP_M) * (1000.0 / modal_wet.dens)
        )
        - B_SLIP_M
    )
    lnsg = modal_wet.lnsg
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    z = (jnp.log(d_st) - jnp.log(modal_wet.dg)) * (inv_sqrt2 / lnsg) - 3.0 * lnsg * inv_sqrt2
    f_pm25 = 0.5 * (1.0 + jax.lax.erf(z))
    return jnp.sum(f_pm25 * mode_mass, axis=-1)
