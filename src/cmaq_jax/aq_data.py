"""CMAQ v6.0 ``ACM_AE7`` aqueous-chemistry and wet-scavenging species metadata & mapping.

Ports CMAQ v6.0 ``AQ_DATA.F`` and ``aq_map.F`` (plus the ``scavwdep.F`` namelist
mapping tables) for ``cb6r5_ae7_aq`` and general CMAQ mechanism namelists.

Array shapes & units (matching CMAQ ``AQ_DATA.F`` / ``aq_map.F`` / ``scavwdep.F``):
- ``polc``, ``cend``: ``(..., n_cgrid)``
  - Gas & NR species: ``[mol mol_air^-1]``
  - Aerosol chemical mass species: ``[mol mol_air^-1]``
  - Aerosol number (``NUMATKN``, ``NUMACC``, ``NUMCOR``): ``[# mol_air^-1]``
  - Aerosol surface area (``SRFATKN``, ``SRFACC``, ``SRFCOR``): ``[m^2 mol_air^-1]``
- ``remov``: ``(..., n_cgrid)`` wet deposition integrated over ``taucld``
  - Gas, NR, and aerosol chemical species: ``[mol m^-2]`` (``= mm mol L^-1``)
  - Aerosol number: ``[# m^-2]``
  - Aerosol surface area: ``[m^2 m^-2]``
- ``gas``: ``(..., 15)`` ``[mol mol_air^-1]`` (``N_AQ_GAS = 15``)
- ``aerosol``: ``(..., 32, 3)`` ``[mol mol_air^-1]`` (``N_AQ_AER = 32``, modes ``I/J/K``)
- ``gaswdep``: ``(..., 15)`` ``[mm mol L^-1]`` (``= mol m^-2``)
- ``aerwdep``: ``(..., 32, 3)`` ``[mm mol L^-1]`` (``= mol m^-2``)
- ``fracait``: ``(..., 32)`` ``[1]`` fraction of accumulation-mode surrogate originating
  from scavenged Aitken-mode aerosol.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .aero_data import (
    CONMIN,
    DEFAULT_AE_NML_PATH,
    DEF_DIAM,
    DEF_SIGMA_G,
    IACC,
    IAIT,
    ICOR,
    MODE_NAMES,
    MODE_SUFFIXES,
    N_MODE,
    AeroTable,
    load_aero_table,
)
from .m3dry import (
    DEFAULT_GC_NML_PATH,
    DEFAULT_HLCONST_PATH,
    DEFAULT_NR_NML_PATH,
    _HL_DISSOC_SPEC,
    _parse_fortran_float,
    parse_hlconst_table,
)

# ---------------------------------------------------------------------------
# CMAQ AQ_DATA.F / const_mod.f90 / AERO_DATA.F constants
# ---------------------------------------------------------------------------
DPI: float = 3.14159265358979324  # CMAQ const_mod.f90 DPI
F6DPI: float = 6.0 / DPI
ONETHIRD: float = 1.0 / 3.0
TWOTHIRDS: float = 2.0 / 3.0

N_AQ_GAS: int = 15
N_AQ_AER: int = 32
N_AQ_LIQS: int = 67

# 0-based indices into AQCHEM GAS(15) (matching AQ_DATA.F L84-98)
LSO2: int = 0
LHNO3: int = 1
LN2O5: int = 2
LCO2: int = 3
LNH3: int = 4
LH2O2: int = 5
LO3: int = 6
LFOA: int = 7
LMHP: int = 8
LPAA: int = 9
LH2SO4: int = 10
LHCL: int = 11
LGLY: int = 12
LMGLY: int = 13
LHO: int = 14

SRGGAS_NAMES: tuple[str, ...] = (
    "SO2",
    "HNO3",
    "N2O5",
    "CO2",
    "NH3",
    "H2O2",
    "O3",
    "FOA",
    "MHP",
    "PAA",
    "H2SO4",
    "HCL",
    "GLY",
    "MGLY",
    "HO",
)
# Background concentrations [ppm] from AQ_DATA.F L63-80
SRGGAS_BACKGND: tuple[float, ...] = (
    0.0,
    0.0,
    0.0,
    340.0,  # CO2 background [ppm]
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)

# 0-based indices into AQCHEM AEROSOL(32, 3) (matching AQ_DATA.F L150-181)
LSO4: int = 0
LNH4: int = 1
LNO3: int = 2
LSOA: int = 3
LORGC: int = 4
LPOA: int = 5
LEC: int = 6
LPRI: int = 7
LNA: int = 8
LCL: int = 9
LCA: int = 10
LMG: int = 11
LK: int = 12
LFE: int = 13
LMN: int = 14
LSOIL: int = 15
LANTH: int = 16
LSEAS: int = 17
LTRACER: int = 18
LPHG: int = 19
LCACO3: int = 20
LMGCO3: int = 21
LA3FE: int = 22
LB2MN: int = 23
LSO4AQH2O2: int = 24
LSO4AQO3: int = 25
LSO4AQFEMN: int = 26
LSO4AQMHP: int = 27
LSO4AQPAA: int = 28
LSTMTRACER: int = 29
LNUM: int = 30
LSRF: int = 31

SRGAER_NAMES: tuple[str, ...] = (
    "SO4",
    "NH4",
    "NO3",
    "SOA",
    "AORGC",
    "POA",
    "EC",
    "PRI",
    "NA",
    "CL",
    "CA",
    "MG",
    "K",
    "FE",
    "MN",
    "SOIL",
    "ANTH",
    "SEAS",
    "TRACER",
    "PHG",
    "CACO3",
    "MGCO3",
    "A3FE",
    "B2MN",
    "SO4_AQH2O2",
    "SO4_AQO3",
    "SO4_AQFEMN",
    "SO4_AQMHP",
    "SO4_AQPAA",
    "STMTRACER",
    "NUM",
    "SRF",
)

# 0-based indices into AQCHEM LIQUID(67) and WETDEP(67) (matching AQ_DATA.F L184-255)
LACL: int = 0
LNH4ACCL: int = 1
LCACORL: int = 2
LNAACCL: int = 3
LOHL: int = 4
LSO4ACCL: int = 5
LHSO4ACCL: int = 6
LSO3L: int = 7
LHSO3L: int = 8
LSO2L: int = 9
LCO3L: int = 10
LHCO3L: int = 11
LCO2L: int = 12
LNO3ACCL: int = 13
LNH3L: int = 14
LCLACCL: int = 15
LH2O2L: int = 16
LO3L: int = 17
LFECORL: int = 18
LMNCORL: int = 19
LAL: int = 20
LFOAL: int = 21
LHCO2L: int = 22
LMHPL: int = 23
LPAAL: int = 24
LHCLL: int = 25
LPRIML: int = 26
LMGCORL: int = 27
LKCORL: int = 28
LBL: int = 29
LHNO3L: int = 30
LNUMCORL: int = 31
LTS6CORL: int = 32
LNACORL: int = 33
LCLCORL: int = 34
LNO3CORL: int = 35
LNH4CORL: int = 36
LSOAL: int = 37
LORGCL: int = 38
LPOAL: int = 39
LECL: int = 40
LGLYL: int = 41
LMGLYL: int = 42
LCAACCL: int = 43
LMGACCL: int = 44
LKACCL: int = 45
LSOILCL: int = 46
LANTHCL: int = 47
LSEASCL: int = 48
LFEACCL: int = 49
LMNACCL: int = 50
LTRACERL: int = 51
LTRACERCORL: int = 52
LPHGFINEL: int = 53
LPHGCORL: int = 54
LTS6AQH2O2L: int = 55
LTS6AQO3L: int = 56
LTS6AQFEMNL: int = 57
LTS6AQMHPL: int = 58
LTS6AQPAAL: int = 59
LTRACIL: int = 60
LPOAIL: int = 61
LPRIIL: int = 62
LSOAIL: int = 63
LSTMTRACIL: int = 64
LSTMTRACL: int = 65
LSTMTRACCORL: int = 66

# 13 Henry's law species queried in aqchem.F L592-604 (order matches aqchem_hl_idx)
AQCHEM_HL_SUBNAMES: tuple[str, ...] = (
    "SO2",
    "CO2",
    "NH3",
    "H2O2",
    "O3",
    "HCL",
    "HNO3",
    "METHYLHYDROPEROX",
    "PEROXYACETIC_ACI",
    "FORMIC_ACID",
    "GLYOXAL",
    "METHYL_GLYOXAL",
    "OH",
)

# Coarse-mode soluble speciation mass fractions from CMAQ AERO_DATA.F L603-639
ASOIL_RENORM: float = 1.0 - 0.04642
ACORSEM_RENORM: float = 1.0 - 0.00100 - 0.00048 - 0.00145 - 0.00032
ASCAT_NA_FAC: float = 0.8373
ASCAT_MG_FAC: float = 0.0997
ASCAT_K_FAC: float = 0.0310
ASCAT_CA_FAC: float = 0.0320
ASOIL_NA_FAC: float = 0.0626
ASOIL_MG_FAC: float = 0.0170
ASOIL_K_FAC: float = 0.0242
ASOIL_CA_FAC: float = 0.0838
ASOIL_FE_FAC: float = 0.02695
ASOIL_MN_FAC: float = 0.00075
ACORS_NA_FAC: float = 0.0023
ACORS_MG_FAC: float = 0.0032
ACORS_K_FAC: float = 0.0176
ACORS_CA_FAC: float = 0.0562
ACORS_FE_FAC: float = 0.0467
ACORS_MN_FAC: float = 0.0011

_COARSE_NO_SUFFIX: frozenset[str] = frozenset({"ACORS", "ASOIL", "ASEACAT", "ADE_CORS"})


# ---------------------------------------------------------------------------
# Namelist parsers (GC, AE, NR)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GasNrNmlRow:
    """One parsed row from ``GC_*.nml`` or ``NR_*.nml``."""

    name: str
    molwt: float
    scav_surr: str
    scav_fac: float
    aq_surr: str


@dataclass(frozen=True)
class AeNmlRow:
    """One parsed row from ``AE_*.nml``."""

    bulkname: str
    molwt: float
    modes: tuple[bool, bool, bool]
    scav_surr: str
    scav_fac: float
    aq_surr: str


def parse_gc_or_nr_nml(nml_path: Path | str) -> list[GasNrNmlRow]:
    """Parse ``GC_*.nml`` or ``NR_*.nml`` rows for MW, wet scavenging, and AQ surrogates."""
    rows: list[GasNrNmlRow] = []
    for line in Path(nml_path).read_text().splitlines():
        s = line.strip()
        if not s or not s.startswith("'"):
            continue
        tokens = [t.strip() for t in s.rstrip(",").split(",")]
        if len(tokens) < 12:
            continue
        name = tokens[0].strip("'\" ").upper()
        molwt = _parse_fortran_float(tokens[1])
        scav_surr = tokens[8].strip("'\" ").upper()
        scav_fac = _parse_fortran_float(tokens[9])
        aq_surr = tokens[11].strip("'\" ").upper()
        rows.append(
            GasNrNmlRow(
                name=name,
                molwt=molwt,
                scav_surr=scav_surr,
                scav_fac=scav_fac if scav_surr else 0.0,
                aq_surr=aq_surr,
            )
        )
    if not rows:
        raise ValueError(f"No species rows parsed from {nml_path}")
    return rows


def parse_ae_nml_cloud(nml_path: Path | str = DEFAULT_AE_NML_PATH) -> list[AeNmlRow]:
    """Parse ``AE_*.nml`` rows for modal availability, MW, wet scavenging, and AQ surrogates."""
    rows: list[AeNmlRow] = []
    for line in Path(nml_path).read_text().splitlines():
        s = line.strip()
        if not s or not s.startswith("'"):
            continue
        tokens = [t.strip() for t in s.rstrip(",").split(",")]
        if len(tokens) < 15:
            continue
        bulk = tokens[0].strip("'\" ").upper()
        molwt = _parse_fortran_float(tokens[1])
        modes = (
            tokens[2].upper().startswith("T"),
            tokens[3].upper().startswith("T"),
            tokens[4].upper().startswith("T"),
        )
        scav_surr = tokens[12].strip("'\" ").upper()
        scav_fac = _parse_fortran_float(tokens[13])
        aq_surr = tokens[14].strip("'\" ").upper()
        rows.append(
            AeNmlRow(
                bulkname=bulk,
                molwt=molwt,
                modes=modes,
                scav_surr=scav_surr,
                scav_fac=scav_fac if scav_surr else 0.0,
                aq_surr=aq_surr,
            )
        )
    if not rows:
        raise ValueError(f"No aerosol species rows parsed from {nml_path}")
    return rows


def _ae_cgrid_name(bulk: str, mode: int) -> str:
    if bulk == "NUM":
        return ("NUMATKN", "NUMACC", "NUMCOR")[mode]
    if bulk == "SRF":
        return ("SRFATKN", "SRFACC", "SRFCOR")[mode]
    if mode == ICOR and bulk in _COARSE_NO_SUFFIX:
        return bulk
    return f"{bulk}{MODE_SUFFIXES[mode]}"


# ---------------------------------------------------------------------------
# AqDataTable PyTree
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "cgrid_mw",
        "srggas_backgnd_mol",
        "aq_hl_a",
        "aq_hl_e",
        "coarse_fac",
        "scav_is_gas_nr",
        "scav_is_aero",
        "scav_is_aitken",
        "scav_is_num",
        "scav_is_srf",
        "scav_fac",
        "scav_hl_a",
        "scav_hl_e",
        "scav_hl_dissoc_type",
        "scav_hl_b1",
        "scav_hl_d1",
        "scav_hl_b2",
        "scav_hl_d2",
        "ait_num_mask",
        "ait_mass_mask",
        "ait_srf_mask",
        "map_cgrid_to_aqgas",
        "map_cgrid_to_aqaero",
        "map_cgrid_to_aqmode",
        "map_acc_to_ait",
        "n_aqsrg_gas",
        "n_aqsrg_aer",
        "m3_cgrid_mask_acc",
        "m3_cgrid_mask_cor",
        "m3_cgrid_mw_over_dens",
        "aeronum_idx",
        "aerosrf_idx",
        "aeromode_min_num",
        "aeromode_min_m2",
        "cgrid_is_gas_nr",
        "cgrid_is_aero_mass",
        "cgrid_is_num_srf",
        "ae_cgrid_spc_idx",
        "ae_cgrid_mode_idx",
        "ae_cgrid_kind",
        "ae_mass_cgrid_idx",
        "ae_concmin",
    ],
    meta_fields=[
        "cgrid_names",
        "n_cgrid",
        "n_gc",
        "n_ae",
        "n_nr",
        "gc_start",
        "ae_start",
        "nr_start",
        "n_aerospc",
    ],
)
@dataclass(frozen=True)
class AqDataTable:
    """Static PyTree holding CMAQ ``ACM_AE7`` aqueous chemistry & wet scavenging tables.

    All CGRID-indexed arrays have length ``n_cgrid = n_gc + n_ae + n_nr``.

    Attributes:
        cgrid_names: Ordered tuple of CGRID species names ``(GC..., AE..., NR...)``.
        cgrid_mw: Species molecular weights, shape ``(n_cgrid,)`` ``[g mol^-1]``.
        srggas_backgnd_mol: Background gas mixing ratios for unmapped AQ surrogates,
            shape ``(15,)`` ``[mol mol^-1]`` (``CO2 = 340e-6``).
        aq_hl_a: Physical Henry's Law ``A`` at 298 K for the 13 ``aqchem`` gases,
            shape ``(13,)`` ``[M atm^-1]``.
        aq_hl_e: Physical Henry's Law enthalpy ``E`` for the 13 ``aqchem`` gases,
            shape ``(13,)`` ``[K]``.
        coarse_fac: 16 coarse-mode soluble cation molar conversion factors
            ``[soil_fe, cors_fe, soil_mn, cors_mn, seas_na, soil_na, cors_na,
               seas_mg, soil_mg, cors_mg, seas_ca, soil_ca, cors_ca,
               seas_k, soil_k, cors_k]``, shape ``(16,)`` ``[mol mol^-1]``.
        scav_is_gas_nr: Mask of gas/NR species participating in ``scavwdep``,
            shape ``(n_cgrid,)`` ``[bool]``.
        scav_is_aero: Mask of aerosol species participating in ``scavwdep``,
            shape ``(n_cgrid,)`` ``[bool]``.
        scav_is_aitken: Mask of Aitken-mode scavenged aerosol species,
            shape ``(n_cgrid,)`` ``[bool]``.
        scav_is_num: Mask of scavenged aerosol number species, shape ``(n_cgrid,)``.
        scav_is_srf: Mask of scavenged aerosol surface area species, shape ``(n_cgrid,)``.
        scav_fac: Wet scavenging scaling factor per CGRID species,
            shape ``(n_cgrid,)`` ``[1]``.
        scav_hl_a, scav_hl_e, scav_hl_dissoc_type, scav_hl_b1, scav_hl_d1,
            scav_hl_b2, scav_hl_d2: Per-CGRID Henry's law parameters for ``scavwdep``,
            each shape ``(n_cgrid,)``.
        ait_num_mask: Mask selecting Aitken number species in CGRID, shape ``(n_cgrid,)``.
        ait_mass_mask: Mask selecting Aitken mass species (excluding NUM/SRF/H2O/TRACER)
            for ``GETALPHA``, shape ``(n_cgrid,)``.
        ait_srf_mask: Mask selecting Aitken surface area species in CGRID, shape ``(n_cgrid,)``.
        map_cgrid_to_aqgas: 0-based AQ gas index (``-1`` if unmapped), shape ``(n_cgrid,)``.
        map_cgrid_to_aqaero: 0-based AQ aerosol index (``-1`` if unmapped), shape ``(n_cgrid,)``.
        map_cgrid_to_aqmode: 0-based mode index (``-1`` if unmapped), shape ``(n_cgrid,)``.
        map_acc_to_ait: 0-based CGRID index of Aitken counterpart for accumulation species
            (``-1`` if none), shape ``(n_cgrid,)``.
        n_aqsrg_gas: Number of CGRID species mapped to each AQ gas surrogate, shape ``(15,)``.
        n_aqsrg_aer: Number of CGRID species mapped to each AQ aerosol surrogate/mode,
            shape ``(32, 3)``.
        m3_cgrid_mask_acc: Non-tracer, non-water accumulation species mask for ``M3OLD``/``M3NEW``,
            shape ``(n_cgrid,)``.
        m3_cgrid_mask_cor: Non-tracer, non-water coarse species mask for ``M3OLD``/``M3NEW``,
            shape ``(n_cgrid,)``.
        m3_cgrid_mw_over_dens: ``MW / density`` per CGRID species ``[g mol^-1 / (kg m^-3)]``
            (``= m^3 kmol^-1``), shape ``(n_cgrid,)``.
        aeronum_idx: CGRID indices for ``(NUMATKN, NUMACC, NUMCOR)``, shape ``(3,)``.
        aerosrf_idx: CGRID indices for ``(SRFATKN, SRFACC, SRFCOR)``, shape ``(3,)``.
        aeromode_min_num: CMAQ ``aeromode_minNum(1:3)`` ``[# m^-3]``, shape ``(3,)``.
        aeromode_min_m2: CMAQ ``aeromode_minM2(1:3)`` ``[m^2 m^-3]``, shape ``(3,)``.
    """

    cgrid_names: tuple[str, ...]
    n_cgrid: int
    n_gc: int
    n_ae: int
    n_nr: int
    gc_start: int
    ae_start: int
    nr_start: int
    n_aerospc: int

    cgrid_mw: jax.Array
    srggas_backgnd_mol: jax.Array
    aq_hl_a: jax.Array
    aq_hl_e: jax.Array
    coarse_fac: jax.Array

    scav_is_gas_nr: jax.Array
    scav_is_aero: jax.Array
    scav_is_aitken: jax.Array
    scav_is_num: jax.Array
    scav_is_srf: jax.Array
    scav_fac: jax.Array
    scav_hl_a: jax.Array
    scav_hl_e: jax.Array
    scav_hl_dissoc_type: jax.Array
    scav_hl_b1: jax.Array
    scav_hl_d1: jax.Array
    scav_hl_b2: jax.Array
    scav_hl_d2: jax.Array
    ait_num_mask: jax.Array
    ait_mass_mask: jax.Array
    ait_srf_mask: jax.Array

    map_cgrid_to_aqgas: jax.Array
    map_cgrid_to_aqaero: jax.Array
    map_cgrid_to_aqmode: jax.Array
    map_acc_to_ait: jax.Array
    n_aqsrg_gas: jax.Array
    n_aqsrg_aer: jax.Array

    m3_cgrid_mask_acc: jax.Array
    m3_cgrid_mask_cor: jax.Array
    m3_cgrid_mw_over_dens: jax.Array
    aeronum_idx: jax.Array
    aerosrf_idx: jax.Array
    aeromode_min_num: jax.Array
    aeromode_min_m2: jax.Array
    cgrid_is_gas_nr: jax.Array
    cgrid_is_aero_mass: jax.Array
    cgrid_is_num_srf: jax.Array
    ae_cgrid_spc_idx: jax.Array
    ae_cgrid_mode_idx: jax.Array
    ae_cgrid_kind: jax.Array
    ae_mass_cgrid_idx: jax.Array
    ae_concmin: jax.Array

    @property
    def cgrid_index(self) -> dict[str, int]:
        """Mapping from uppercase CGRID species name to 0-based index."""
        return {name: i for i, name in enumerate(self.cgrid_names)}


def build_aq_data_table(
    *,
    gc_nml_path: Path | str = DEFAULT_GC_NML_PATH,
    ae_nml_path: Path | str = DEFAULT_AE_NML_PATH,
    nr_nml_path: Path | str = DEFAULT_NR_NML_PATH,
    hlconst_path: Path | str = DEFAULT_HLCONST_PATH,
    aero_table: AeroTable | None = None,
    gc_species_override: Sequence[str] | None = None,
    nr_species_override: Sequence[str] | None = None,
) -> AqDataTable:
    """Build :class:`AqDataTable` directly from CMAQ mechanism namelists & ``hlconst.F``.

    Args:
        gc_nml_path: Path to ``GC_*.nml``.
        ae_nml_path: Path to ``AE_*.nml``.
        nr_nml_path: Path to ``NR_*.nml``.
        hlconst_path: Path to CMAQ ``hlconst.F``.
        aero_table: Optional pre-built :class:`AeroTable`; built from ``ae_nml_path`` if omitted.
        gc_species_override: Optional ordered gas species names to subset/reorder GC rows
            (defaults to all rows in ``GC_*.nml``).

    Returns:
        Frozen :class:`AqDataTable` PyTree ready for ``scavwdep``, ``aqchem``, and ``aq_map_step``.
    """
    if aero_table is None:
        aero_table = load_aero_table(ae_nml_path)

    gc_rows_all = parse_gc_or_nr_nml(gc_nml_path)
    if gc_species_override is not None:
        by_name = {r.name: r for r in gc_rows_all}
        gc_rows = [
            by_name[s.upper()]
            if s.upper() in by_name
            else GasNrNmlRow(name=s.upper(), molwt=1.0, scav_surr="", scav_fac=0.0, aq_surr="")
            for s in gc_species_override
        ]
    else:
        gc_rows = gc_rows_all

    ae_rows = parse_ae_nml_cloud(ae_nml_path)
    nr_rows_all = parse_gc_or_nr_nml(nr_nml_path)
    if nr_species_override is not None:
        nr_by_name = {r.name: r for r in gc_rows_all}
        nr_by_name.update({r.name: r for r in nr_rows_all})
        nr_rows = [
            nr_by_name[s.upper()]
            if s.upper() in nr_by_name
            else GasNrNmlRow(name=s.upper(), molwt=1.0, scav_surr="", scav_fac=0.0, aq_surr="")
            for s in nr_species_override
        ]
    else:
        nr_rows = list(nr_rows_all)
        if gc_species_override is not None:
            # Mirror aero.build_aero_mech_map: append non-reactive GC_*.nml species
            # absent from gc_species_override (e.g., CRACMM2/3 SVOC vapors) to nr_rows.
            gc_override_set = {s.upper() for s in gc_species_override}
            nr_seen = {r.name for r in nr_rows}
            for r in gc_rows_all:
                if r.name not in gc_override_set and r.name not in nr_seen:
                    nr_rows.append(r)
                    nr_seen.add(r.name)
    hl_entries, dissoc_bd = parse_hlconst_table(hlconst_path)

    # Build expanded AE modal species list matching CMAQ CGRID_SPCS expansion
    # (for each row in AE_*.nml, append active modes I, J, K in order).
    ae_expanded: list[tuple[str, str, int, float, str, float, str]] = []
    for row in ae_rows:
        for im in range(N_MODE):
            if not row.modes[im]:
                continue
            cname = _ae_cgrid_name(row.bulkname, im)
            scav_full = f"{row.scav_surr}_{MODE_NAMES[im]}" if row.scav_surr else ""
            aq_full = f"{row.aq_surr}_{MODE_NAMES[im]}" if row.aq_surr else ""
            ae_expanded.append((cname, row.bulkname, im, row.molwt, scav_full, row.scav_fac, aq_full))

    n_gc = len(gc_rows)
    n_ae = len(ae_expanded)
    n_nr = len(nr_rows)
    n_cgrid = n_gc + n_ae + n_nr
    gc_start = 0
    ae_start = n_gc
    nr_start = n_gc + n_ae

    cgrid_names_list: list[str] = (
        [r.name for r in gc_rows]
        + [item[0] for item in ae_expanded]
        + [r.name for r in nr_rows]
    )
    cgrid_idx_by_name = {name: i for i, name in enumerate(cgrid_names_list)}

    cgrid_mw = np.zeros(n_cgrid, dtype=np.float64)
    scav_is_gas_nr = np.zeros(n_cgrid, dtype=np.bool_)
    scav_is_aero = np.zeros(n_cgrid, dtype=np.bool_)
    scav_is_aitken = np.zeros(n_cgrid, dtype=np.bool_)
    scav_is_num = np.zeros(n_cgrid, dtype=np.bool_)
    scav_is_srf = np.zeros(n_cgrid, dtype=np.bool_)
    scav_fac = np.zeros(n_cgrid, dtype=np.float64)

    scav_hl_a = np.zeros(n_cgrid, dtype=np.float64)
    scav_hl_e = np.zeros(n_cgrid, dtype=np.float64)
    scav_hl_dissoc_type = np.zeros(n_cgrid, dtype=np.int32)
    scav_hl_b1 = np.zeros(n_cgrid, dtype=np.float64)
    scav_hl_d1 = np.zeros(n_cgrid, dtype=np.float64)
    scav_hl_b2 = np.zeros(n_cgrid, dtype=np.float64)
    scav_hl_d2 = np.zeros(n_cgrid, dtype=np.float64)

    ait_num_mask = np.zeros(n_cgrid, dtype=np.bool_)
    ait_mass_mask = np.zeros(n_cgrid, dtype=np.bool_)
    ait_srf_mask = np.zeros(n_cgrid, dtype=np.bool_)

    map_cgrid_to_aqgas = np.full(n_cgrid, -1, dtype=np.int32)
    map_cgrid_to_aqaero = np.full(n_cgrid, -1, dtype=np.int32)
    map_cgrid_to_aqmode = np.full(n_cgrid, -1, dtype=np.int32)
    map_acc_to_ait = np.full(n_cgrid, -1, dtype=np.int32)
    n_aqsrg_gas = np.zeros(N_AQ_GAS, dtype=np.int32)
    n_aqsrg_aer = np.zeros((N_AQ_AER, N_MODE), dtype=np.int32)

    srggas_idx = {name: i for i, name in enumerate(SRGGAS_NAMES)}
    srgaer_mode_idx = {
        f"{name}_{MODE_NAMES[im]}": (i, im)
        for i, name in enumerate(SRGAER_NAMES)
        for im in range(N_MODE)
    }

    def _populate_hl(slot: int, subname: str) -> None:
        if subname not in hl_entries:
            raise ValueError(f"Wet-scavenging surrogate {subname!r} not found in hlconst.F")
        _, a_v, e_v = hl_entries[subname]
        scav_hl_a[slot] = a_v
        scav_hl_e[slot] = e_v
        if subname in _HL_DISSOC_SPEC:
            dtype_code, k1_key, k2_key = _HL_DISSOC_SPEC[subname]
            scav_hl_dissoc_type[slot] = dtype_code
            scav_hl_b1[slot], scav_hl_d1[slot] = dissoc_bd[k1_key]
            if k2_key is not None:
                scav_hl_b2[slot], scav_hl_d2[slot] = dissoc_bd[k2_key]

    # Populate GC
    for i, r in enumerate(gc_rows):
        slot = gc_start + i
        cgrid_mw[slot] = r.molwt
        if r.scav_surr:
            scav_is_gas_nr[slot] = True
            scav_fac[slot] = r.scav_fac
            _populate_hl(slot, r.scav_surr)
        if r.aq_surr:
            if r.aq_surr not in srggas_idx:
                raise ValueError(f"GC AQ surrogate {r.aq_surr!r} for {r.name!r} not in SRGGAS")
            igas = srggas_idx[r.aq_surr]
            map_cgrid_to_aqgas[slot] = igas
            n_aqsrg_gas[igas] += 1

    # Populate AE
    for i, (cname, bulk, im, molwt, scav_full, sfac, aq_full) in enumerate(ae_expanded):
        slot = ae_start + i
        cgrid_mw[slot] = molwt
        if scav_full:
            scav_is_aero[slot] = True
            scav_fac[slot] = sfac
            if "NUM" in scav_full:
                scav_is_num[slot] = True
            if "SRF" in scav_full:
                scav_is_srf[slot] = True
            if "AITKEN" in scav_full:
                scav_is_aitken[slot] = True
            if scav_full == "NUM_AITKEN":
                ait_num_mask[slot] = True
            if scav_full == "SRF_AITKEN":
                ait_srf_mask[slot] = True
            if (
                "AITKEN" in scav_full
                and "NUM" not in scav_full
                and "SRF" not in scav_full
                and "H2O" not in scav_full
                and "TRACER" not in scav_full
            ):
                ait_mass_mask[slot] = True
        if aq_full:
            if aq_full not in srgaer_mode_idx:
                raise ValueError(f"AE AQ surrogate {aq_full!r} for {cname!r} not in SRGAER")
            iaer, imode = srgaer_mode_idx[aq_full]
            map_cgrid_to_aqaero[slot] = iaer
            map_cgrid_to_aqmode[slot] = imode
            n_aqsrg_aer[iaer, imode] += 1

    # Populate NR
    for i, r in enumerate(nr_rows):
        slot = nr_start + i
        cgrid_mw[slot] = r.molwt
        if r.scav_surr:
            scav_is_gas_nr[slot] = True
            scav_fac[slot] = r.scav_fac
            _populate_hl(slot, r.scav_surr)
        if r.aq_surr:
            if r.aq_surr not in srggas_idx:
                raise ValueError(f"NR AQ surrogate {r.aq_surr!r} for {r.name!r} not in SRGGAS")
            igas = srggas_idx[r.aq_surr]
            map_cgrid_to_aqgas[slot] = igas
            n_aqsrg_gas[igas] += 1

    # Link accumulation species to Aitken counterparts (AQ_DATA.F L414-431)
    aero_density_np = np.asarray(aero_table.density, dtype=np.float64)
    aero_mw_np = np.asarray(aero_table.mw, dtype=np.float64)
    aero_is_tracer_np = np.asarray(aero_table.is_tracer, dtype=np.bool_)
    aero_no_m2wet_np = np.asarray(aero_table.no_m2wet, dtype=np.bool_)
    aero_present_np = np.asarray(aero_table.mode_present, dtype=np.bool_)

    m3_cgrid_mask_acc = np.zeros(n_cgrid, dtype=np.bool_)
    m3_cgrid_mask_cor = np.zeros(n_cgrid, dtype=np.bool_)
    m3_cgrid_mw_over_dens = np.zeros(n_cgrid, dtype=np.float64)

    for spc_i in range(aero_table.n_aerospc):
        # MAP_ACCtoAIT
        if aero_present_np[spc_i, IACC] and aero_present_np[spc_i, IAIT]:
            jacc_name = aero_table.modal_name(spc_i, IACC)
            jait_name = aero_table.modal_name(spc_i, IAIT)
            if jacc_name in cgrid_idx_by_name and jait_name in cgrid_idx_by_name:
                jacc = cgrid_idx_by_name[jacc_name]
                jait = cgrid_idx_by_name[jait_name]
                jaq_acc = map_cgrid_to_aqaero[jacc]
                jaq_ait = map_cgrid_to_aqaero[jait]
                if jaq_acc >= 0 and jaq_acc == jaq_ait:
                    map_acc_to_ait[jacc] = jait

        # M3OLD / M3NEW masks (aq_map.F L356-369: non-tracer, non-NO_M2WET)
        if not aero_is_tracer_np[spc_i] and not aero_no_m2wet_np[spc_i]:
            if aero_present_np[spc_i, IACC]:
                cname = aero_table.modal_name(spc_i, IACC)
                if cname in cgrid_idx_by_name:
                    idx = cgrid_idx_by_name[cname]
                    m3_cgrid_mask_acc[idx] = True
                    m3_cgrid_mw_over_dens[idx] = aero_mw_np[spc_i] / aero_density_np[spc_i]
            if aero_present_np[spc_i, ICOR]:
                cname = aero_table.modal_name(spc_i, ICOR)
                if cname in cgrid_idx_by_name:
                    idx = cgrid_idx_by_name[cname]
                    m3_cgrid_mask_cor[idx] = True
                    m3_cgrid_mw_over_dens[idx] = aero_mw_np[spc_i] / aero_density_np[spc_i]

    aeronum_idx = np.array(
        [cgrid_idx_by_name["NUMATKN"], cgrid_idx_by_name["NUMACC"], cgrid_idx_by_name["NUMCOR"]],
        dtype=np.int32,
    )
    aerosrf_idx = np.array(
        [cgrid_idx_by_name["SRFATKN"], cgrid_idx_by_name["SRFACC"], cgrid_idx_by_name["SRFCOR"]],
        dtype=np.int32,
    )

    # Compute aeromode_minNum and aeromode_minM2 exactly as in AERO_DATA.F L1315-1333
    so4_dens = float(aero_density_np[aero_table.aso4_idx])
    cors_dens = float(aero_density_np[aero_table.acors_idx])
    so4_min = np.asarray(aero_table.min_conc[aero_table.aso4_idx], dtype=np.float64)
    cors_min = np.asarray(aero_table.min_conc[aero_table.acors_idx], dtype=np.float64)
    so4fac = 1.0e-9 * F6DPI / so4_dens
    anthfac = 1.0e-9 * F6DPI / cors_dens

    aeromode_min_num = np.zeros(N_MODE, dtype=np.float64)
    aeromode_min_m2 = np.zeros(N_MODE, dtype=np.float64)
    for m in range(N_MODE):
        l2sg = np.log(DEF_SIGMA_G[m]) ** 2
        if m < ICOR:
            mnum = so4_min[m] / (DEF_DIAM[m] ** 3 * np.exp(4.5 * l2sg)) * so4fac
        else:
            mnum = cors_min[m] / (DEF_DIAM[m] ** 3 * np.exp(4.5 * l2sg)) * anthfac
        mnum = max(float(mnum), CONMIN)
        aeromode_min_num[m] = mnum
        aeromode_min_m2[m] = mnum * (DEF_DIAM[m] ** 2) * np.exp(2.0 * l2sg)

    # 13 Henry's law constants for aqchem.F L592-604
    aq_hl_a = np.zeros(len(AQCHEM_HL_SUBNAMES), dtype=np.float64)
    aq_hl_e = np.zeros(len(AQCHEM_HL_SUBNAMES), dtype=np.float64)
    for idx_h, subname in enumerate(AQCHEM_HL_SUBNAMES):
        _, a_v, e_v = hl_entries[subname]
        aq_hl_a[idx_h] = a_v
        aq_hl_e[idx_h] = e_v

    # Coarse mineral & sea-salt molar conversion factors (aqchem.F L507-543)
    mw_soil = float(aero_mw_np[aero_table.asoil_idx])
    mw_cors = float(aero_mw_np[aero_table.acors_idx])
    mw_seas = float(aero_mw_np[aero_table.aseacat_idx])
    mw_fe = float(aero_mw_np[aero_table.afe_idx])
    mw_mn = float(aero_mw_np[aero_table.amn_idx])
    mw_na = float(aero_mw_np[aero_table.ana_idx])
    mw_mg = float(aero_mw_np[aero_table.amg_idx])
    mw_ca = float(aero_mw_np[aero_table.aca_idx])
    mw_k = float(aero_mw_np[aero_table.ak_idx])

    coarse_fac = np.array(
        [
            ASOIL_FE_FAC * mw_soil / mw_fe / ASOIL_RENORM,
            ACORS_FE_FAC * mw_cors / mw_fe / ACORSEM_RENORM,
            ASOIL_MN_FAC * mw_soil / mw_mn / ASOIL_RENORM,
            ACORS_MN_FAC * mw_cors / mw_mn / ACORSEM_RENORM,
            ASCAT_NA_FAC * mw_seas / mw_na,
            ASOIL_NA_FAC * mw_soil / mw_na / ASOIL_RENORM,
            ACORS_NA_FAC * mw_cors / mw_na / ACORSEM_RENORM,
            ASCAT_MG_FAC * mw_seas / mw_mg,
            ASOIL_MG_FAC * mw_soil / mw_mg / ASOIL_RENORM,
            ACORS_MG_FAC * mw_cors / mw_mg / ACORSEM_RENORM,
            ASCAT_CA_FAC * mw_seas / mw_ca,
            ASOIL_CA_FAC * mw_soil / mw_ca / ASOIL_RENORM,
            ACORS_CA_FAC * mw_cors / mw_ca / ACORSEM_RENORM,
            ASCAT_K_FAC * mw_seas / mw_k,
            ASOIL_K_FAC * mw_soil / mw_k / ASOIL_RENORM,
            ACORS_K_FAC * mw_cors / mw_k / ACORSEM_RENORM,
        ],
        dtype=np.float64,
    )

    srggas_backgnd_mol = np.array(SRGGAS_BACKGND, dtype=np.float64) * 1.0e-6

    # CGRID <-> State3D conversion masks & CMAQ AQ_DATA.F::set_aeconcmin
    mwair_cmaq = 28.9628
    cgrid_is_gas_nr = np.zeros(n_cgrid, dtype=np.bool_)
    cgrid_is_gas_nr[gc_start : gc_start + n_gc] = True
    cgrid_is_gas_nr[nr_start : nr_start + n_nr] = True

    cgrid_is_num_srf = np.zeros(n_cgrid, dtype=np.bool_)
    cgrid_is_num_srf[aeronum_idx] = True
    cgrid_is_num_srf[aerosrf_idx] = True

    cgrid_is_aero_mass = np.zeros(n_cgrid, dtype=np.bool_)
    cgrid_is_aero_mass[ae_start : ae_start + n_ae] = True
    cgrid_is_aero_mass[aeronum_idx] = False
    cgrid_is_aero_mass[aerosrf_idx] = False

    ae_cgrid_spc_idx = np.full(n_ae, -1, dtype=np.int32)
    ae_cgrid_mode_idx = np.zeros(n_ae, dtype=np.int32)
    ae_cgrid_kind = np.zeros(n_ae, dtype=np.int32)  # 0=mass, 1=num, 2=srf
    ae_mass_cgrid_idx = np.full((aero_table.n_aerospc, N_MODE), -1, dtype=np.int32)
    ae_concmin = np.zeros(n_ae, dtype=np.float64)
    aero_min_conc_np = np.asarray(aero_table.min_conc, dtype=np.float64)
    aero_spc_index = aero_table.species_index

    num_mode_map = {"NUMATKN": IAIT, "NUMACC": IACC, "NUMCOR": ICOR}
    srf_mode_map = {"SRFATKN": IAIT, "SRFACC": IACC, "SRFCOR": ICOR}

    for j, (cname, bulkname, im, mw_ae, _, _, _) in enumerate(ae_expanded):
        c_idx = ae_start + j
        if cname in num_mode_map:
            m_i = num_mode_map[cname]
            ae_cgrid_kind[j] = 1
            ae_cgrid_mode_idx[j] = m_i
            ae_concmin[j] = aeromode_min_num[m_i] * mwair_cmaq * 1.0e-3
        elif cname in srf_mode_map:
            m_i = srf_mode_map[cname]
            ae_cgrid_kind[j] = 2
            ae_cgrid_mode_idx[j] = m_i
            ae_concmin[j] = aeromode_min_m2[m_i] * mwair_cmaq * 1.0e-3
        else:
            ae_cgrid_kind[j] = 0
            ae_cgrid_mode_idx[j] = im
            sp_i = aero_spc_index.get(bulkname, -1)
            ae_cgrid_spc_idx[j] = sp_i
            if sp_i >= 0:
                ae_mass_cgrid_idx[sp_i, im] = c_idx
                ae_concmin[j] = aero_min_conc_np[sp_i, im] * mwair_cmaq * 1.0e-9 / mw_ae
            else:
                ae_concmin[j] = CONMIN * mwair_cmaq * 1.0e-9 / max(mw_ae, 1.0)

    return AqDataTable(
        cgrid_names=tuple(cgrid_names_list),
        n_cgrid=n_cgrid,
        n_gc=n_gc,
        n_ae=n_ae,
        n_nr=n_nr,
        gc_start=gc_start,
        ae_start=ae_start,
        nr_start=nr_start,
        n_aerospc=aero_table.n_aerospc,
        cgrid_mw=jnp.asarray(cgrid_mw, dtype=jnp.float64),
        srggas_backgnd_mol=jnp.asarray(srggas_backgnd_mol, dtype=jnp.float64),
        aq_hl_a=jnp.asarray(aq_hl_a, dtype=jnp.float64),
        aq_hl_e=jnp.asarray(aq_hl_e, dtype=jnp.float64),
        coarse_fac=jnp.asarray(coarse_fac, dtype=jnp.float64),
        scav_is_gas_nr=jnp.asarray(scav_is_gas_nr, dtype=jnp.bool_),
        scav_is_aero=jnp.asarray(scav_is_aero, dtype=jnp.bool_),
        scav_is_aitken=jnp.asarray(scav_is_aitken, dtype=jnp.bool_),
        scav_is_num=jnp.asarray(scav_is_num, dtype=jnp.bool_),
        scav_is_srf=jnp.asarray(scav_is_srf, dtype=jnp.bool_),
        scav_fac=jnp.asarray(scav_fac, dtype=jnp.float64),
        scav_hl_a=jnp.asarray(scav_hl_a, dtype=jnp.float64),
        scav_hl_e=jnp.asarray(scav_hl_e, dtype=jnp.float64),
        scav_hl_dissoc_type=jnp.asarray(scav_hl_dissoc_type, dtype=jnp.int32),
        scav_hl_b1=jnp.asarray(scav_hl_b1, dtype=jnp.float64),
        scav_hl_d1=jnp.asarray(scav_hl_d1, dtype=jnp.float64),
        scav_hl_b2=jnp.asarray(scav_hl_b2, dtype=jnp.float64),
        scav_hl_d2=jnp.asarray(scav_hl_d2, dtype=jnp.float64),
        ait_num_mask=jnp.asarray(ait_num_mask, dtype=jnp.bool_),
        ait_mass_mask=jnp.asarray(ait_mass_mask, dtype=jnp.bool_),
        ait_srf_mask=jnp.asarray(ait_srf_mask, dtype=jnp.bool_),
        map_cgrid_to_aqgas=jnp.asarray(map_cgrid_to_aqgas, dtype=jnp.int32),
        map_cgrid_to_aqaero=jnp.asarray(map_cgrid_to_aqaero, dtype=jnp.int32),
        map_cgrid_to_aqmode=jnp.asarray(map_cgrid_to_aqmode, dtype=jnp.int32),
        map_acc_to_ait=jnp.asarray(map_acc_to_ait, dtype=jnp.int32),
        n_aqsrg_gas=jnp.asarray(n_aqsrg_gas, dtype=jnp.int32),
        n_aqsrg_aer=jnp.asarray(n_aqsrg_aer, dtype=jnp.int32),
        m3_cgrid_mask_acc=jnp.asarray(m3_cgrid_mask_acc, dtype=jnp.bool_),
        m3_cgrid_mask_cor=jnp.asarray(m3_cgrid_mask_cor, dtype=jnp.bool_),
        m3_cgrid_mw_over_dens=jnp.asarray(m3_cgrid_mw_over_dens, dtype=jnp.float64),
        aeronum_idx=jnp.asarray(aeronum_idx, dtype=jnp.int32),
        aerosrf_idx=jnp.asarray(aerosrf_idx, dtype=jnp.int32),
        aeromode_min_num=jnp.asarray(aeromode_min_num, dtype=jnp.float64),
        aeromode_min_m2=jnp.asarray(aeromode_min_m2, dtype=jnp.float64),
        cgrid_is_gas_nr=jnp.asarray(cgrid_is_gas_nr, dtype=jnp.bool_),
        cgrid_is_aero_mass=jnp.asarray(cgrid_is_aero_mass, dtype=jnp.bool_),
        cgrid_is_num_srf=jnp.asarray(cgrid_is_num_srf, dtype=jnp.bool_),
        ae_cgrid_spc_idx=jnp.asarray(ae_cgrid_spc_idx, dtype=jnp.int32),
        ae_cgrid_mode_idx=jnp.asarray(ae_cgrid_mode_idx, dtype=jnp.int32),
        ae_cgrid_kind=jnp.asarray(ae_cgrid_kind, dtype=jnp.int32),
        ae_mass_cgrid_idx=jnp.asarray(ae_mass_cgrid_idx, dtype=jnp.int32),
        ae_concmin=jnp.asarray(ae_concmin, dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# AQ_MAP forward aggregation & inverse unmapping (aq_map.F)
# ---------------------------------------------------------------------------
def _safe_div(num: jax.Array, den: jax.Array, default: float | jax.Array = 0.0) -> jax.Array:
    ok = den > 0.0
    return jnp.where(ok, num / jnp.where(ok, den, 1.0), default)


def aq_map_to_surrogates(
    table: AqDataTable,
    polc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Map CGRID cloud concentrations ``POLC`` into AQCHEM ``(GAS, AEROSOL)`` and weights.

    Ports ``aq_map.F`` L238-341. Supports single-cell ``(n_cgrid,)`` or arbitrary
    leading batch dimensions ``(..., n_cgrid)``.

    Args:
        table: :class:`AqDataTable`.
        polc: Pre-cloud CGRID concentrations, shape ``(..., n_cgrid)``
            (``[mol mol_air^-1]`` for gas/NR/aero mass, ``[# mol_air^-1]`` for NUM,
            ``[m^2 mol_air^-1]`` for SRF).

    Returns:
        Tuple ``(gas, aerosol, wsrgaq)``:
        - ``gas``: shape ``(..., 15)`` ``[mol mol_air^-1]`` (unmapped CO2 set to 340e-6).
        - ``aerosol``: shape ``(..., 32, 3)`` ``[mol mol_air^-1]`` (or ``#``/``m^2`` per mol air).
        - ``wsrgaq``: surrogate apportionment weights per CGRID species,
          shape ``(..., n_cgrid)`` ``[1]``.
    """
    p = jnp.asarray(polc, dtype=jnp.float64)
    batch_shape = p.shape[:-1]

    # Gas aggregation: scatter-add over mapped gas/NR species
    gas_mask = table.map_cgrid_to_aqgas >= 0
    gas_idx_safe = jnp.where(gas_mask, table.map_cgrid_to_aqgas, 0)
    p_gas = jnp.where(gas_mask, p, 0.0)
    gas = jnp.zeros(batch_shape + (N_AQ_GAS,), dtype=jnp.float64)
    gas = gas.at[..., gas_idx_safe].add(p_gas)
    # Unmapped AQ gases (CO2) initialized to background [mol mol^-1]
    gas = jnp.where(table.n_aqsrg_gas == 0, table.srggas_backgnd_mol, gas)

    # Aerosol aggregation: scatter-add over mapped aerosol species/modes
    aer_mask = table.map_cgrid_to_aqaero >= 0
    aer_idx_safe = jnp.where(aer_mask, table.map_cgrid_to_aqaero, 0)
    mod_idx_safe = jnp.where(aer_mask, table.map_cgrid_to_aqmode, 0)
    p_aer = jnp.where(aer_mask, p, 0.0)
    aerosol = jnp.zeros(batch_shape + (N_AQ_AER, N_MODE), dtype=jnp.float64)
    aerosol = aerosol.at[..., aer_idx_safe, mod_idx_safe].add(p_aer)

    # Surrogate weights WSRGAQ (aq_map.F L298-341)
    gas_tot_for_spc = gas[..., gas_idx_safe]
    n_gas_for_spc = jnp.maximum(table.n_aqsrg_gas[gas_idx_safe], 1).astype(jnp.float64)
    w_gas = _safe_div(p, gas_tot_for_spc, 1.0 / n_gas_for_spc)

    aer_tot_for_spc = aerosol[..., aer_idx_safe, mod_idx_safe]
    n_aer_for_spc = jnp.maximum(table.n_aqsrg_aer[aer_idx_safe, mod_idx_safe], 1).astype(jnp.float64)
    w_aer = _safe_div(p, aer_tot_for_spc, 1.0 / n_aer_for_spc)

    wsrgaq = jnp.where(gas_mask, w_gas, jnp.where(aer_mask, w_aer, 0.0))
    return gas, aerosol, wsrgaq


def aq_map_from_surrogates(
    table: AqDataTable,
    polc: jax.Array,
    cend_init: jax.Array,
    remov_init: jax.Array,
    wsrgaq: jax.Array,
    gas: jax.Array,
    aerosol: jax.Array,
    gaswdep: jax.Array,
    aerwdep: jax.Array,
    fracait: jax.Array,
    betaso4: jax.Array,
    alfa2: jax.Array,
    taucld: jax.Array,
    airm: jax.Array,
    cthk1: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Unmap post-AQCHEM ``(GAS, AEROSOL, GASWDEP, AERWDEP)`` back into ``(CEND, REMOV)``.

    Ports ``aq_map.F`` L352-532 including Aitken-to-Accumulation transfer via
    ``FRACAIT``, modal number minimums, pseudo 3rd-moment ``M3OLD``/``M3NEW``
    ratios, and modal surface-area updates.

    Args:
        table: :class:`AqDataTable`.
        polc: Pre-cloud CGRID concentrations, shape ``(..., n_cgrid)`` ``[mol mol^-1]``.
        cend_init: Existing ``CEND`` (typically from ``scavwdep``; non-AQ species are
            preserved verbatim), shape ``(..., n_cgrid)`` ``[mol mol^-1]``.
        remov_init: Existing ``REMOV`` (typically from ``scavwdep``; non-AQ species are
            preserved verbatim), shape ``(..., n_cgrid)`` ``[mol m^-2]``.
        wsrgaq: Surrogate weights from :func:`aq_map_to_surrogates`, shape ``(..., n_cgrid)``.
        gas: Post-AQCHEM gases, shape ``(..., 15)`` ``[mol mol^-1]``.
        aerosol: Post-AQCHEM aerosols, shape ``(..., 32, 3)`` ``[mol mol^-1]``.
        gaswdep: Gas wet deposition, shape ``(..., 15)`` ``[mm mol L^-1]``.
        aerwdep: Aerosol wet deposition, shape ``(..., 32, 3)`` ``[mm mol L^-1]``.
        fracait: Aitken fraction in accumulation surrogates, shape ``(..., 32)`` ``[1]``.
        betaso4: Accumulation sulfate scavenging rate, shape ``(...,)`` ``[s^-1]``.
        alfa2: Aitken surface-area scavenging rate, shape ``(...,)`` ``[s^-1]``.
        taucld: Cloud integration duration, shape ``(...,)`` ``[s]``.
        airm: Total cloud air column density, shape ``(...,)`` ``[mol m^-2]``.
        cthk1: Cloud thickness, shape ``(...,)`` ``[m]``.

    Returns:
        Tuple ``(cend, remov)``, each shape ``(..., n_cgrid)``.
    """
    p = jnp.asarray(polc, dtype=jnp.float64)
    cend = jnp.asarray(cend_init, dtype=jnp.float64)
    remov = jnp.asarray(remov_init, dtype=jnp.float64)
    w = jnp.asarray(wsrgaq, dtype=jnp.float64)

    betaso4_a = jnp.asarray(betaso4, dtype=jnp.float64)
    alfa2_a = jnp.asarray(alfa2, dtype=jnp.float64)
    taucld_a = jnp.asarray(taucld, dtype=jnp.float64)
    airm_a = jnp.asarray(airm, dtype=jnp.float64)
    cthk1_a = jnp.asarray(cthk1, dtype=jnp.float64)

    # Pre-cloud pseudo 3rd moment M3OLD and density-weighted mass (aq_map.F L354-370)
    m3old_acc = jnp.sum(jnp.where(table.m3_cgrid_mask_acc, p * table.m3_cgrid_mw_over_dens, 0.0), axis=-1)
    m3old_cor = jnp.sum(jnp.where(table.m3_cgrid_mask_cor, p * table.m3_cgrid_mw_over_dens, 0.0), axis=-1)
    mass_old_acc = jnp.sum(jnp.where(table.m3_cgrid_mask_acc, p * table.cgrid_mw, 0.0), axis=-1)
    mass_old_cor = jnp.sum(jnp.where(table.m3_cgrid_mask_cor, p * table.cgrid_mw, 0.0), axis=-1)
    dens_old_acc = _safe_div(mass_old_acc, m3old_acc, 1800.0)
    dens_old_cor = _safe_div(mass_old_cor, m3old_cor, 2200.0)

    # Re-apportion gases
    gas_mask = table.map_cgrid_to_aqgas >= 0
    gas_idx_safe = jnp.where(gas_mask, table.map_cgrid_to_aqgas, 0)
    cend_gas = gas[..., gas_idx_safe] * w
    remov_gas = gaswdep[..., gas_idx_safe] * w
    cend = jnp.where(gas_mask, cend_gas, cend)
    remov = jnp.where(gas_mask, remov_gas, remov)

    # Re-apportion aerosols (with Aitken -> Accumulation FRACAIT transfer for IACC)
    aer_mask = table.map_cgrid_to_aqaero >= 0
    aer_idx_safe = jnp.where(aer_mask, table.map_cgrid_to_aqaero, 0)
    mod_idx_safe = jnp.where(aer_mask, table.map_cgrid_to_aqmode, 0)
    is_acc = aer_mask & (table.map_cgrid_to_aqmode == IACC)

    has_ait = table.map_acc_to_ait >= 0
    ait_idx_safe = jnp.where(has_ait, table.map_acc_to_ait, 0)
    w_ait = jnp.where(has_ait, w[..., ait_idx_safe], 0.0)
    fa = fracait[..., aer_idx_safe]

    aer_val = aerosol[..., aer_idx_safe, mod_idx_safe]
    awd_val = aerwdep[..., aer_idx_safe, mod_idx_safe]

    cend_aer_plain = aer_val * w
    remov_aer_plain = awd_val * w
    cend_aer_acc = (1.0 - fa) * aer_val * w + jnp.where(has_ait, fa * aer_val * w_ait, 0.0)
    remov_aer_acc = (1.0 - fa) * awd_val * w + jnp.where(has_ait, fa * awd_val * w_ait, 0.0)

    cend_aer = jnp.where(is_acc, cend_aer_acc, cend_aer_plain)
    remov_aer = jnp.where(is_acc, remov_aer_acc, remov_aer_plain)
    cend = jnp.where(aer_mask, cend_aer, cend)
    remov = jnp.where(aer_mask, remov_aer, remov)

    # Post-cloud pseudo 3rd moment M3NEW (aq_map.F L471-486)
    m3new_acc = jnp.sum(jnp.where(table.m3_cgrid_mask_acc, cend * table.m3_cgrid_mw_over_dens, 0.0), axis=-1)
    m3new_cor = jnp.sum(jnp.where(table.m3_cgrid_mask_cor, cend * table.m3_cgrid_mw_over_dens, 0.0), axis=-1)
    mass_new_acc = jnp.sum(jnp.where(table.m3_cgrid_mask_acc, cend * table.cgrid_mw, 0.0), axis=-1)
    mass_new_cor = jnp.sum(jnp.where(table.m3_cgrid_mask_cor, cend * table.cgrid_mw, 0.0), axis=-1)

    mol_air_per_m3 = airm_a / cthk1_a
    # Enforce modal number minimums (aq_map.F L489-491)
    for m in range(N_MODE):
        n_idx = table.aeronum_idx[m]
        n_min = table.aeromode_min_num[m] / mol_air_per_m3
        cur = cend[..., n_idx]
        cend = cend.at[..., n_idx].set(jnp.where(cur > n_min, cur, n_min))

    # M3OLD / M3NEW minimums (aq_map.F L502-508)
    acc_pos = m3new_acc > 0.0
    dens_new_acc = _safe_div(mass_new_acc, m3new_acc, 1800.0)
    m3old_acc_flr = CONMIN * 1.0e-6 / (dens_old_acc * mol_air_per_m3)
    m3new_acc_flr = CONMIN * 1.0e-6 / (dens_new_acc * mol_air_per_m3)
    m3old_acc_s = jnp.where(acc_pos, jnp.where(m3old_acc > m3old_acc_flr, m3old_acc, m3old_acc_flr), m3old_acc)
    m3new_acc_s = jnp.where(acc_pos, jnp.where(m3new_acc > m3new_acc_flr, m3new_acc, m3new_acc_flr), m3new_acc)

    cor_pos = m3new_cor > 0.0
    dens_new_cor = _safe_div(mass_new_cor, m3new_cor, 2200.0)
    m3old_cor_flr = CONMIN * 1.0e-6 / (dens_old_cor * mol_air_per_m3)
    m3new_cor_flr = CONMIN * 1.0e-6 / (dens_new_cor * mol_air_per_m3)
    m3old_cor_s = jnp.where(cor_pos, jnp.where(m3old_cor > m3old_cor_flr, m3old_cor, m3old_cor_flr), m3old_cor)
    m3new_cor_s = jnp.where(cor_pos, jnp.where(m3new_cor > m3new_cor_flr, m3new_cor, m3new_cor_flr), m3new_cor)

    # Update surface areas (aq_map.F L512-524)
    ealfa2t = jnp.exp(-alfa2_a * taucld_a)

    s_ait_idx = table.aerosrf_idx[IAIT]
    s_ait_min = table.aeromode_min_m2[IAIT] * DPI / mol_air_per_m3
    s_ait = p[..., s_ait_idx] * ealfa2t
    cend = cend.at[..., s_ait_idx].set(jnp.where(s_ait > s_ait_min, s_ait, s_ait_min))

    s_acc_idx = table.aerosrf_idx[IACC]
    s_acc_min = table.aeromode_min_m2[IACC] * DPI / mol_air_per_m3
    ratio_acc = _safe_div(m3new_acc_s, m3old_acc_s, 0.0)
    ratio_acc_pos = ratio_acc > 0.0
    ratio_acc_23 = jnp.where(ratio_acc_pos, jnp.where(ratio_acc_pos, ratio_acc, 1.0) ** TWOTHIRDS, 0.0)
    s_acc = p[..., s_acc_idx] * jnp.exp(-betaso4_a * taucld_a * ONETHIRD) * ratio_acc_23
    cend = cend.at[..., s_acc_idx].set(jnp.where(s_acc > s_acc_min, s_acc, s_acc_min))

    s_cor_idx = table.aerosrf_idx[ICOR]
    n_cor_idx = table.aeronum_idx[ICOR]
    s_cor_min = table.aeromode_min_m2[ICOR] * DPI / mol_air_per_m3
    num_ratio_cor = _safe_div(cend[..., n_cor_idx], p[..., n_cor_idx], 0.0)
    num_ratio_pos = num_ratio_cor > 0.0
    num_ratio_13 = jnp.where(num_ratio_pos, jnp.where(num_ratio_pos, num_ratio_cor, 1.0) ** ONETHIRD, 0.0)
    ratio_cor = _safe_div(m3new_cor_s, m3old_cor_s, 0.0)
    ratio_cor_pos = ratio_cor > 0.0
    ratio_cor_23 = jnp.where(ratio_cor_pos, jnp.where(ratio_cor_pos, ratio_cor, 1.0) ** TWOTHIRDS, 0.0)
    s_cor = p[..., s_cor_idx] * num_ratio_13 * ratio_cor_23
    cend = cend.at[..., s_cor_idx].set(jnp.where(s_cor > s_cor_min, s_cor, s_cor_min))

    return cend, remov
