"""Differentiable, GPU-vectorizable CMAQ v6.0 unidirectional gas dry deposition (``M3Dry``).

Ports CMAQ v6.0 ``m3dry.F`` (unidirectional mode: ``ABFLUX=False``, ``SFC_HONO=False``,
``HGBIDI=False``), ``hlconst.F`` (``HLCONST``), ``DEPVVARS.F``, ``ASX_DATA_MOD.F``,
and ``LSM_MOD.F`` soil field capacity tables to float64 JAX.

Tables are parsed directly from the untouched CMAQ v6.0 source files in
``external/CMAQ/CCTM/src/`` so surrogate properties, Henry's Law constants,
acid-base dissociation constants, and mechanism namelist mappings
(``GC_*.nml`` / ``NR_*.nml``) stay bit-faithful to CMAQ.

Units & shapes:
- Grid surface meteorology: ``(ny, nx)`` (or arbitrary batch shape ``(...,)``):
  - ``temp2``, ``tempg``: 2-m air and ground/SST temperatures ``[K]``
  - ``q2``: 2-m water vapor mixing ratio ``[kg kg^-1]``
  - ``prsfc``: surface pressure ``[Pa]``
  - ``ustar``: friction velocity ``[m s^-1]``
  - ``ra``: aerodynamic resistance ``[s m^-1]``
  - ``rs``: bulk stomatal resistance ``[s m^-1]``
  - ``lai``: leaf area index ``[m^2 m^-2]``
  - ``veg``: vegetation coverage fraction ``[1]`` (``0..1``)
  - ``z0``: surface roughness length ``[m]``
  - ``soim1``: top-layer volumetric soil moisture ``[m^3 m^-3]``
  - ``wfc``: soil field capacity ``[m^3 m^-3]``
  - ``wr``: canopy water content ``[m]`` (optional; if omitted uses Wesely precip/dew wetness)
  - ``snocov``: snow cover flag/fraction (``NINT(snocov) >= 1`` -> snow covered)
  - ``lwmask``: land-water mask (``0`` = water, ``!= 0`` = land)
  - ``ocean``, ``szone``, ``seaice``: open-ocean, surf-zone, and sea-ice fractions ``[1]``
- Outputs:
  - ``vd_surr``: ``(..., n_surr)`` ``[m s^-1]`` for active M3Dry surrogates
  - ``vd_gas``: ``(..., n_gas)`` ``[m s^-1]`` for mechanism gas species
  - ``vd_nr``: ``(..., n_nr)`` ``[m s^-1]`` for non-reactive species (``NH3``, ``SV*``, ``LVPCSOG``)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ._cmaq_data import resolve_cmaq_file
from .mechparse.ir import Mechanism

DEFAULT_DEPVVARS_PATH = resolve_cmaq_file("depv/depv/DEPVVARS.F")
DEFAULT_ASX_DATA_PATH = resolve_cmaq_file("vdiff/acm2/ASX_DATA_MOD.F")
DEFAULT_HLCONST_PATH = resolve_cmaq_file("cloud/acm_ae6/hlconst.F")
DEFAULT_GC_NML_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/GC_cb6r5_ae7_aq.nml")
DEFAULT_NR_NML_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/NR_cb6r5_ae7_aq.nml")

# Exact CMAQ v6.0 const_mod.f90 & ASX_DATA_MOD.F constants
A0: float = 8.0
D3: float = 1.38564e-2
DWAT: float = 0.2178  # [cm^2 s^-1] at 273.15 K
HPLUS_AP: float = 1.0e-6  # leaf apoplast pH = 6.0 [mol L^-1]
HPLUS_DEF: float = 1.0e-5  # default rain pH = 5.0 [mol L^-1]
HPLUS_H2O: float = 7.94328e-9  # seawater pH = 8.1 [mol L^-1]
KVIS: float = 0.132  # [cm^2 s^-1] at 273.15 K
PR: float = 0.709  # Prandtl number [1]
RCUT0: float = 3000.0  # [s m^-1]
RCW0: float = 125000.0  # [s m^-1]
RESIST_MAX: float = 1.0e30  # [s m^-1]
COND_MIN: float = 1.0 / RESIST_MAX  # [m s^-1]
RG0: float = 1000.0  # [s m^-1]
RGWET0: float = 25000.0  # [s m^-1]
RSNDIFF: float = 10.0  # [s m^-1]
RSNOW0: float = 10000.0  # [s m^-1]
STDTEMP: float = 273.15  # [K]
RT25INK: float = 1.0 / (STDTEMP + 25.0)  # [K^-1]
TWOTHIRDS: float = 2.0 / 3.0
VP0: float = 611.29  # [Pa]
SVP2: float = 17.67
SVP3: float = 29.65
LV0: float = 2.501e6  # [J kg^-1]
DLVDT: float = 2370.0  # [J kg^-1 K^-1]
CLMINUS: float = 2.0e-3  # [mol L^-1] chloride conc in hlconst.F

# Dissociation type codes for vectorized HLCONST
DISSOC_NONE: int = 0
DISSOC_MONOPROTIC: int = 1  # 1 + K1 / H+
DISSOC_DIPROTIC: int = 2  # 1 + K1 / H+ + K1 * K2 / H+^2
DISSOC_BASE: int = 3  # 1 + K1 * H+ / K2
DISSOC_CL2: int = 4  # 1 + K1 / (H+ * Cl-) + K1 * K2 / (H+^2 * Cl-)

# Soil field capacity WFC [m^3 m^-3] by 1-based WRF soil type (LSM_MOD.F)
WFC_WRFV4P = np.array(
    [
        0.135, 0.150, 0.195, 0.255, 0.260, 0.240, 0.255, 0.322,
        0.325, 0.310, 0.370, 0.367, 0.240, 0.367, 0.367, 0.255,
    ],
    dtype=np.float64,
)
WFC_WRFV3 = np.array(
    [
        0.135, 0.150, 0.195, 0.255, 0.240, 0.255, 0.322,
        0.325, 0.310, 0.370, 0.367,
    ],
    dtype=np.float64,
)

# Mapping from HLCONST SUBNAME (uppercased, stripped) to (dissoc_type, k1_key, k2_key)
_HL_DISSOC_SPEC: dict[str, tuple[int, str, str | None]] = {
    "SO2": (DISSOC_DIPROTIC, "MSO2", "MHSO3"),
    "HNO2": (DISSOC_MONOPROTIC, "MHNO2", None),
    "HNO3": (DISSOC_MONOPROTIC, "MHNO3", None),
    "CO2": (DISSOC_DIPROTIC, "MCO2", "MHCO3"),
    "H2O2": (DISSOC_MONOPROTIC, "MH2O2", None),
    "FORMIC_ACID": (DISSOC_MONOPROTIC, "MHCOOH", None),
    "HO2": (DISSOC_MONOPROTIC, "MHO2", None),
    "NH3": (DISSOC_BASE, "MNH4OH", "MH2O"),
    "HYDRAZINE": (DISSOC_BASE, "MHYDRAZINE", "MH2O"),
    "ATRA": (DISSOC_MONOPROTIC, "MATRA", None),
    "DATRA": (DISSOC_MONOPROTIC, "MATRA", None),
    "CL2": (DISSOC_CL2, "MCL2", "MHOCL"),
    "HCL": (DISSOC_MONOPROTIC, "MHCL", None),
    "HOCL": (DISSOC_MONOPROTIC, "MHOCL", None),
    "HBR": (DISSOC_MONOPROTIC, "MHBR", None),
    "HI": (DISSOC_MONOPROTIC, "MHI", None),
    "ACRYACID": (DISSOC_MONOPROTIC, "MACRYACID", None),
}


def _parse_fortran_float(tok: str) -> float:
    return float(tok.strip().replace("D", "E").replace("d", "e"))


def parse_depvvars(path: Path | str = DEFAULT_DEPVVARS_PATH) -> list[str]:
    """Parse ordered ``DEPSPC`` surrogate names from CMAQ ``DEPVVARS.F``."""
    text = Path(path).read_text()
    pat = re.compile(r"^\s*DEPSPC\(\s*(\d+)\s*\)\s*=\s*'([^']+)'", flags=re.IGNORECASE | re.MULTILINE)
    entries: dict[int, str] = {}
    for m in pat.finditer(text):
        entries[int(m.group(1))] = m.group(2).strip().upper()
    if not entries:
        raise ValueError(f"Could not find DEPSPC(...) assignments in {path}")
    max_idx = max(entries)
    return [entries[i] for i in range(1, max_idx + 1)]


def parse_asx_m3dry_data(
    path: Path | str = DEFAULT_ASX_DATA_PATH,
) -> dict[int, tuple[str, float, float, float, float]]:
    """Parse ``DATA depname(i), dif0(i), ar(i), meso(i), lebas(i)`` from ``ASX_DATA_MOD.F``.

    Returns 1-based index -> ``(depname, dif0, ar, meso, lebas)``.
    """
    text = Path(path).read_text()
    pat = re.compile(
        r"DATA\s+depname\(\s*(\d+)\s*\)\s*,\s*dif0\(\s*\1\s*\)\s*,\s*ar\(\s*\1\s*\)\s*,"
        r"\s*meso\(\s*\1\s*\)\s*,\s*lebas\(\s*\1\s*\)\s*/\s*'([^']+)'\s*,"
        r"\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^/]+?)\s*/",
        flags=re.IGNORECASE,
    )
    out: dict[int, tuple[str, float, float, float, float]] = {}
    for m in pat.finditer(text):
        idx = int(m.group(1))
        depname = m.group(2).strip().upper()
        dif0 = _parse_fortran_float(m.group(3))
        ar = _parse_fortran_float(m.group(4))
        meso = _parse_fortran_float(m.group(5))
        lebas = _parse_fortran_float(m.group(6))
        out[idx] = (depname, dif0, ar, meso, lebas)
    if not out:
        raise ValueError(f"No M3Dry DATA entries parsed from {path}")
    return out


def parse_hlconst_table(
    path: Path | str = DEFAULT_HLCONST_PATH,
) -> tuple[dict[str, tuple[int, float, float]], dict[str, tuple[float, float]]]:
    """Parse Henry's Law table ``(SUBNAME, A, E)`` and dissociation ``(B, D)`` from ``hlconst.F``."""
    text = Path(path).read_text()
    sub_pat = re.compile(
        r"DATA\s+SUBNAME\(\s*(\d+)\s*\)\s*,\s*A\(\s*\1\s*\)\s*,\s*E\(\s*\1\s*\)\s*/\s*'([^']+)'\s*,"
        r"\s*([^,]+)\s*,\s*([^/]+?)\s*/",
        flags=re.IGNORECASE,
    )
    hl_entries: dict[str, tuple[int, float, float]] = {}
    for m in sub_pat.finditer(text):
        idx = int(m.group(1))
        name = m.group(2).strip().upper()
        a_val = _parse_fortran_float(m.group(3))
        e_val = _parse_fortran_float(m.group(4))
        # Preserve first occurrence matching Fortran INDEX1
        if name not in hl_entries:
            hl_entries[name] = (idx, a_val, e_val)

    bd_pat = re.compile(
        r"DATA\s+B\(\s*(\w+)\s*\)\s*,\s*D\(\s*\1\s*\)\s*/\s*([^,]+)\s*,\s*([^/]+?)\s*/",
        flags=re.IGNORECASE,
    )
    dissoc_bd: dict[str, tuple[float, float]] = {}
    for m in bd_pat.finditer(text):
        key = m.group(1).strip().upper()
        b_val = _parse_fortran_float(m.group(2))
        d_val = _parse_fortran_float(m.group(3))
        dissoc_bd[key] = (b_val, d_val)

    if not hl_entries or not dissoc_bd:
        raise ValueError(f"Failed to parse HLCONST entries from {path}")
    return hl_entries, dissoc_bd


def parse_species_depv_nml(nml_path: Path | str) -> dict[str, tuple[str, float]]:
    """Parse ``GC_*.nml`` or ``NR_*.nml`` returning ``species -> (depv_surr, depv_fac)``.

    Only species with a non-empty ``DRYDEP SURR`` field are included.
    ``depv_surr`` has the leading ``'VD_'`` prefix stripped and uppercased.
    """
    text = Path(nml_path).read_text()
    out: dict[str, tuple[str, float]] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("!") or s.startswith("&") or s.startswith("/"):
            continue
        if not s.startswith("'"):
            continue
        # Parse comma-separated namelist row tokens (quoted strings and numbers)
        tokens = [t.strip() for t in s.rstrip(",").split(",")]
        if len(tokens) < 8:
            continue
        spc = tokens[0].strip("'\" ").upper()
        surr_raw = tokens[6].strip("'\" ").upper()
        if not surr_raw:
            continue
        fac = _parse_fortran_float(tokens[7])
        if surr_raw.startswith("VD_"):
            surr = surr_raw[3:]
        else:
            surr = surr_raw
        out[spc] = (surr, fac)
    return out


def parse_nr_species_names(nml_path: Path | str = DEFAULT_NR_NML_PATH) -> tuple[str, ...]:
    """Parse ordered NR species names from ``NR_*.nml``."""
    text = Path(nml_path).read_text()
    names: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("'"):
            tokens = [t.strip() for t in s.rstrip(",").split(",")]
            names.append(tokens[0].strip("'\" ").upper())
    return tuple(names)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "dif0",
        "ar",
        "meso",
        "lebas",
        "scc_pr_23",
        "dw25",
        "hl_a",
        "hl_e",
        "hl_dissoc_type",
        "hl_b1",
        "hl_d1",
        "hl_b2",
        "hl_d2",
        "is_o3",
        "is_nh3",
        "is_hg",
        "gc_surr_idx",
        "gc_depv_fac",
        "nr_surr_idx",
        "nr_depv_fac",
    ],
    meta_fields=[
        "surr_names",
        "surr_depvvars_idx",
        "gas_names",
        "nr_names",
    ],
)
@dataclass(frozen=True)
class M3DryTable:
    """Immutable JAX PyTree holding CMAQ M3Dry surrogate & Henry's Law tables.

    All arrays are indexed over the ``n_surr`` active unique surrogates (in
    exact CMAQ ``DEPVVARS.F`` order) plus mechanism gas and NR species maps.
    """

    # Static metadata
    surr_names: tuple[str, ...]
    surr_depvvars_idx: tuple[int, ...]  # 1-based DEPVVARS indices
    gas_names: tuple[str, ...]
    nr_names: tuple[str, ...]

    # Per-surrogate parameters, shape (n_surr,)
    dif0: jax.Array  # [cm^2 s^-1]
    ar: jax.Array  # [dimensionless] reactivity relative to HNO3
    meso: jax.Array  # [dimensionless] mesophyll reactivity factor
    lebas: jax.Array  # [cm^3 mol^-1] Le Bas molar volume
    scc_pr_23: jax.Array  # [dimensionless] ((kvis / dif0) / pr) ** (2/3)
    dw25: jax.Array  # [cm^2 s^-1] Hayduk-Laudie aqueous diffusivity at 25 C
    hl_a: jax.Array  # [M atm^-1] Henry's law prefactor at 298 K
    hl_e: jax.Array  # [K] Henry's law temperature factor -dH/R
    hl_dissoc_type: jax.Array  # int32 code in {0, 1, 2, 3, 4}
    hl_b1: jax.Array  # 1st dissociation prefactor
    hl_d1: jax.Array  # 1st dissociation temperature factor [K]
    hl_b2: jax.Array  # 2nd dissociation prefactor
    hl_d2: jax.Array  # 2nd dissociation temperature factor [K]
    is_o3: jax.Array  # bool mask (n_surr,)
    is_nh3: jax.Array  # bool mask (n_surr,)
    is_hg: jax.Array  # bool mask (n_surr,)

    # Species -> surrogate lookup tables
    gc_surr_idx: jax.Array  # int32 (n_gas,), -1 for non-depositing species
    gc_depv_fac: jax.Array  # float64 (n_gas,)
    nr_surr_idx: jax.Array  # int32 (n_nr,), -1 for non-depositing species
    nr_depv_fac: jax.Array  # float64 (n_nr,)


def load_m3dry_table(
    mech: Mechanism | Sequence[str],
    nr_names: Sequence[str] | None = None,
    *,
    gc_nml_path: Path | str = DEFAULT_GC_NML_PATH,
    nr_nml_path: Path | str = DEFAULT_NR_NML_PATH,
    depvvars_path: Path | str = DEFAULT_DEPVVARS_PATH,
    asx_data_path: Path | str = DEFAULT_ASX_DATA_PATH,
    hlconst_path: Path | str = DEFAULT_HLCONST_PATH,
    include_all_depvvars: bool = False,
) -> M3DryTable:
    """Build an :class:`M3DryTable` directly from CMAQ v6.0 source tables.

    Args:
        mech: Parsed :class:`Mechanism` or ordered gas species name list.
        nr_names: Ordered NR species names; defaults to ``NR_cb6r5_ae7_aq.nml`` order.
        gc_nml_path: Path to ``GC_*.nml``.
        nr_nml_path: Path to ``NR_*.nml``.
        depvvars_path: Path to ``DEPVVARS.F``.
        asx_data_path: Path to ``ASX_DATA_MOD.F``.
        hlconst_path: Path to ``hlconst.F``.
        include_all_depvvars: If True, include all 266 DEPVVARS surrogates
            (useful for full-table Fortran verification).

    Returns:
        :class:`M3DryTable` PyTree ready for JIT/AD execution.
    """
    gas_names = tuple(
        s.upper() for s in (mech.species if isinstance(mech, Mechanism) else mech)
    )
    if nr_names is None:
        nr_names_tuple = parse_nr_species_names(nr_nml_path)
    else:
        nr_names_tuple = tuple(s.upper() for s in nr_names)

    depspc_list = parse_depvvars(depvvars_path)
    asx_data = parse_asx_m3dry_data(asx_data_path)
    hl_entries, dissoc_bd = parse_hlconst_table(hlconst_path)
    gc_map = parse_species_depv_nml(gc_nml_path)
    nr_map = parse_species_depv_nml(nr_nml_path)

    # First-occurrence lookup (matches Fortran INDEX1)
    depspc_first_1based: dict[str, int] = {}
    for idx0, name in enumerate(depspc_list):
        if name not in depspc_first_1based:
            depspc_first_1based[name] = idx0 + 1

    used_1based: set[int] = set()
    if include_all_depvvars:
        for i in range(1, len(depspc_list) + 1):
            if i in asx_data:
                used_1based.add(i)
    else:
        for spc in gas_names:
            if spc in gc_map:
                surr, _ = gc_map[spc]
                if surr not in depspc_first_1based:
                    raise ValueError(f"Gas species {spc!r} surrogate {surr!r} not in DEPVVARS")
                used_1based.add(depspc_first_1based[surr])
        for spc in nr_names_tuple:
            entry = nr_map.get(spc)
            if entry is None:
                entry = gc_map.get(spc)
            if entry is not None:
                surr, _ = entry
                if surr not in depspc_first_1based:
                    raise ValueError(f"NR species {spc!r} surrogate {surr!r} not in DEPVVARS")
                used_1based.add(depspc_first_1based[surr])

    # Sort active surrogates in exact DEPVVARS order (matches GAS_DEPV_MAP L108-122)
    sorted_1based = sorted(used_1based)
    pos_by_1based = {idx1: pos for pos, idx1 in enumerate(sorted_1based)}
    n_surr = len(sorted_1based)

    surr_names_list: list[str] = []
    dif0 = np.zeros(n_surr, dtype=np.float64)
    ar = np.zeros(n_surr, dtype=np.float64)
    meso = np.zeros(n_surr, dtype=np.float64)
    lebas = np.zeros(n_surr, dtype=np.float64)
    scc_pr_23 = np.zeros(n_surr, dtype=np.float64)
    dw25 = np.zeros(n_surr, dtype=np.float64)
    hl_a = np.zeros(n_surr, dtype=np.float64)
    hl_e = np.zeros(n_surr, dtype=np.float64)
    hl_dissoc_type = np.zeros(n_surr, dtype=np.int32)
    hl_b1 = np.zeros(n_surr, dtype=np.float64)
    hl_d1 = np.zeros(n_surr, dtype=np.float64)
    hl_b2 = np.zeros(n_surr, dtype=np.float64)
    hl_d2 = np.zeros(n_surr, dtype=np.float64)
    is_o3 = np.zeros(n_surr, dtype=np.bool_)
    is_nh3 = np.zeros(n_surr, dtype=np.bool_)
    is_hg = np.zeros(n_surr, dtype=np.bool_)

    for pos, idx1 in enumerate(sorted_1based):
        sname = depspc_list[idx1 - 1]
        surr_names_list.append(sname)
        depname, d0, ar_v, meso_v, leb_v = asx_data[idx1]
        dif0[pos] = d0
        ar[pos] = ar_v
        meso[pos] = meso_v
        lebas[pos] = leb_v
        scc_pr_23[pos] = ((KVIS / d0) / PR) ** TWOTHIRDS if d0 > 0.0 else 0.0
        dw25[pos] = 13.26e-5 / (0.8904 ** 1.14 * (leb_v ** 0.589)) if leb_v > 0.0 else 0.0

        if depname not in hl_entries:
            raise ValueError(f"M3Dry depname {depname!r} (surrogate {sname!r}) not in hlconst.F")
        _, a_v, e_v = hl_entries[depname]
        hl_a[pos] = a_v
        hl_e[pos] = e_v
        if depname in _HL_DISSOC_SPEC:
            dtype_code, k1_key, k2_key = _HL_DISSOC_SPEC[depname]
            hl_dissoc_type[pos] = dtype_code
            hl_b1[pos], hl_d1[pos] = dissoc_bd[k1_key]
            if k2_key is not None:
                hl_b2[pos], hl_d2[pos] = dissoc_bd[k2_key]

        is_o3[pos] = sname == "O3"
        is_nh3[pos] = sname == "NH3"
        is_hg[pos] = sname == "HG"

    gc_surr_idx = np.full(len(gas_names), -1, dtype=np.int32)
    gc_depv_fac = np.zeros(len(gas_names), dtype=np.float64)
    for i, spc in enumerate(gas_names):
        if spc in gc_map:
            surr, fac = gc_map[spc]
            gc_surr_idx[i] = pos_by_1based[depspc_first_1based[surr]]
            gc_depv_fac[i] = fac

    nr_surr_idx = np.full(len(nr_names_tuple), -1, dtype=np.int32)
    nr_depv_fac = np.zeros(len(nr_names_tuple), dtype=np.float64)
    for i, spc in enumerate(nr_names_tuple):
        entry = nr_map.get(spc)
        if entry is None:
            entry = gc_map.get(spc)
        if entry is not None:
            surr, fac = entry
            nr_surr_idx[i] = pos_by_1based[depspc_first_1based[surr]]
            nr_depv_fac[i] = fac

    return M3DryTable(
        surr_names=tuple(surr_names_list),
        surr_depvvars_idx=tuple(sorted_1based),
        gas_names=gas_names,
        nr_names=nr_names_tuple,
        dif0=jnp.asarray(dif0, dtype=jnp.float64),
        ar=jnp.asarray(ar, dtype=jnp.float64),
        meso=jnp.asarray(meso, dtype=jnp.float64),
        lebas=jnp.asarray(lebas, dtype=jnp.float64),
        scc_pr_23=jnp.asarray(scc_pr_23, dtype=jnp.float64),
        dw25=jnp.asarray(dw25, dtype=jnp.float64),
        hl_a=jnp.asarray(hl_a, dtype=jnp.float64),
        hl_e=jnp.asarray(hl_e, dtype=jnp.float64),
        hl_dissoc_type=jnp.asarray(hl_dissoc_type, dtype=jnp.int32),
        hl_b1=jnp.asarray(hl_b1, dtype=jnp.float64),
        hl_d1=jnp.asarray(hl_d1, dtype=jnp.float64),
        hl_b2=jnp.asarray(hl_b2, dtype=jnp.float64),
        hl_d2=jnp.asarray(hl_d2, dtype=jnp.float64),
        is_o3=jnp.asarray(is_o3, dtype=jnp.bool_),
        is_nh3=jnp.asarray(is_nh3, dtype=jnp.bool_),
        is_hg=jnp.asarray(is_hg, dtype=jnp.bool_),
        gc_surr_idx=jnp.asarray(gc_surr_idx, dtype=jnp.int32),
        gc_depv_fac=jnp.asarray(gc_depv_fac, dtype=jnp.float64),
        nr_surr_idx=jnp.asarray(nr_surr_idx, dtype=jnp.int32),
        nr_depv_fac=jnp.asarray(nr_depv_fac, dtype=jnp.float64),
    )


def hlconst_from_params(
    hl_a: jax.Array,
    hl_e: jax.Array,
    hl_dissoc_type: jax.Array,
    hl_b1: jax.Array,
    hl_d1: jax.Array,
    hl_b2: jax.Array,
    hl_d2: jax.Array,
    temp: jax.Array,
    hplus: float | jax.Array = 1.0e-4,
    *,
    effective: bool = True,
) -> jax.Array:
    """Compute physical or effective Henry's Law constants ``[M atm^-1]`` matching CMAQ ``HLCONST``.

    Args:
        hl_a: Henry's Law constants at 298 K, shape ``(n_spc,)`` ``[M atm^-1]``.
        hl_e: Enthalpy parameter ``-dH/R``, shape ``(n_spc,)`` ``[K]``.
        hl_dissoc_type: Dissociation mode codes (``DISSOC_*``), shape ``(n_spc,)`` ``[int32]``.
        hl_b1: First dissociation constant at 298 K, shape ``(n_spc,)`` ``[M]``.
        hl_d1: First dissociation enthalpy ``-dH/R``, shape ``(n_spc,)`` ``[K]``.
        hl_b2: Second dissociation constant at 298 K, shape ``(n_spc,)`` ``[M]``.
        hl_d2: Second dissociation enthalpy ``-dH/R``, shape ``(n_spc,)`` ``[K]``.
        temp: Temperature, shape ``(...,)`` ``[K]``.
        hplus: Hydrogen ion concentration ``[H+]``, scalar or shape ``(...,)`` ``[mol L^-1]``.
            Unused when ``effective=False``.
        effective: If ``True``, include acid/base/Cl2 dissociation enhancement;
            if ``False``, return pure physical Henry's Law constant ``KH``.

    Returns:
        Henry's Law constants, shape ``(..., n_spc)`` ``[M atm^-1]``.
    """
    t = jnp.asarray(temp, dtype=jnp.float64)[..., None]
    tfac = (298.0 - t) / (298.0 * t)
    kh = hl_a * jnp.exp(hl_e * tfac)
    if not effective:
        return kh

    hp = jnp.asarray(hplus, dtype=jnp.float64)
    if hp.ndim < t.ndim:
        hp = hp[..., None]
    hplusi = 1.0 / hp
    hplus2i = hplusi * hplusi
    clminusi = 1.0 / CLMINUS

    akeq1 = hl_b1 * jnp.exp(hl_d1 * tfac)
    akeq2 = hl_b2 * jnp.exp(hl_d2 * tfac)

    # Compute all 5 dissociation factors branchlessly
    fac_mono = 1.0 + akeq1 * hplusi
    fac_di = 1.0 + akeq1 * hplusi + akeq1 * akeq2 * hplus2i
    ohion = jnp.where(hl_dissoc_type == DISSOC_BASE, akeq2 * hplusi, 1.0)
    fac_base = 1.0 + akeq1 / ohion
    fac_cl2 = 1.0 + akeq1 * hplusi * clminusi + akeq1 * akeq2 * hplus2i * clminusi

    fac = jnp.where(
        hl_dissoc_type == DISSOC_MONOPROTIC,
        fac_mono,
        jnp.where(
            hl_dissoc_type == DISSOC_DIPROTIC,
            fac_di,
            jnp.where(
                hl_dissoc_type == DISSOC_BASE,
                fac_base,
                jnp.where(hl_dissoc_type == DISSOC_CL2, fac_cl2, 1.0),
            ),
        ),
    )
    return kh * fac


def hlconst_effective(
    table: M3DryTable,
    temp: jax.Array,
    hplus: float | jax.Array,
) -> jax.Array:
    """Compute effective Henry's Law constants ``[M atm^-1]`` matching CMAQ ``HLCONST``.

    Args:
        table: :class:`M3DryTable` with ``n_surr`` surrogates.
        temp: Temperature, shape ``(...,)`` ``[K]``.
        hplus: Hydrogen ion concentration ``[H+]``, scalar or shape ``(...,)`` ``[mol L^-1]``.

    Returns:
        Effective Henry's Law constants, shape ``(..., n_surr)`` ``[M atm^-1]``.
    """
    return hlconst_from_params(
        table.hl_a,
        table.hl_e,
        table.hl_dissoc_type,
        table.hl_b1,
        table.hl_d1,
        table.hl_b2,
        table.hl_d2,
        temp,
        hplus,
        effective=True,
    )


def compute_mcip_surface_rh_and_resistances(
    temp2: jax.Array,
    tempg: jax.Array,
    q2: jax.Array,
    prsfc: jax.Array,
    *,
    radyni: jax.Array | None = None,
    rstomi: jax.Array | None = None,
    ra: jax.Array | None = None,
    rs: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``qss_grnd``, ``rh2``, ``ra``, and ``rs`` exactly as in ``ASX_DATA_MOD.F`` L1015-1065.

    Args:
        temp2: 2-m air temperature, shape ``(...,)`` ``[K]``.
        tempg: Ground / skin temperature, shape ``(...,)`` ``[K]``.
        q2: 2-m water vapor mixing ratio, shape ``(...,)`` ``[kg kg^-1]``.
        prsfc: Surface pressure, shape ``(...,)`` ``[Pa]``.
        radyni: Inverse aerodynamic resistance ``1 / RA``, shape ``(...,)`` ``[m s^-1]``.
        rstomi: Inverse stomatal resistance ``1 / RS``, shape ``(...,)`` ``[m s^-1]``.
        ra: Aerodynamic resistance ``[s m^-1]`` (used directly if provided).
        rs: Stomatal resistance ``[s m^-1]`` (used directly if provided).

    Returns:
        Tuple ``(qss_grnd [kg kg^-1], rh2 [%], ra [s m^-1], rs [s m^-1])``,
        each of shape ``(...,)``.
    """
    t2 = jnp.asarray(temp2, dtype=jnp.float64)
    tg = jnp.asarray(tempg, dtype=jnp.float64)
    q = jnp.asarray(q2, dtype=jnp.float64)
    p = jnp.asarray(prsfc, dtype=jnp.float64)

    es_g = jnp.where(
        tg < STDTEMP,
        VP0 * jnp.exp(22.514 - 6.15e3 / tg),
        VP0 * jnp.exp(SVP2 * (tg - STDTEMP) / (tg - SVP3)),
    )
    qss_grnd = es_g * 0.622 / (p - es_g)

    es_2 = jnp.where(
        t2 < STDTEMP,
        VP0 * jnp.exp(22.514 - 6.15e3 / t2),
        VP0 * jnp.exp(SVP2 * (t2 - STDTEMP) / (t2 - SVP3)),
    )
    rh2_raw = q / (es_2 * 0.622 / (p - es_2)) * 100.0
    rh2 = jnp.where(rh2_raw > 100.0, 100.0, jnp.where(rh2_raw < 0.0, 0.0, rh2_raw))

    if ra is not None:
        ra_out = jnp.asarray(ra, dtype=jnp.float64)
    elif radyni is not None:
        ri = jnp.asarray(radyni, dtype=jnp.float64)
        ra_out = jnp.where(ri > COND_MIN, 1.0 / jnp.where(ri > COND_MIN, ri, 1.0), RESIST_MAX)
    else:
        raise ValueError("Either `ra` or `radyni` must be provided.")

    if rs is not None:
        rs_out = jnp.asarray(rs, dtype=jnp.float64)
    elif rstomi is not None:
        si = jnp.asarray(rstomi, dtype=jnp.float64)
        rs_out = jnp.where(si > COND_MIN, 1.0 / jnp.where(si > COND_MIN, si, 1.0), RESIST_MAX)
    else:
        raise ValueError("Either `rs` or `rstomi` must be provided.")

    return qss_grnd, rh2, ra_out, rs_out


def soil_wfc_from_sltyp(
    sltyp: np.ndarray | jax.Array,
    *,
    wrf_v4p: bool = True,
) -> np.ndarray:
    """Map 1-based MCIP ``SLTYP`` soil category array ``(...,)`` to field capacity ``WFC [m^3 m^-3]``.

    Follows CMAQ ``LSM_MOD.F`` (``WFC_WRFV4P`` / ``WFC_WRFV3``). Out-of-range
    indices (e.g., water = 0) are clamped to the table bounds.
    """
    lut = WFC_WRFV4P if wrf_v4p else WFC_WRFV3
    idx = np.rint(np.asarray(sltyp, dtype=np.float64)).astype(np.int32) - 1
    idx = np.clip(idx, 0, len(lut) - 1)
    return lut[idx]


def m3dry_compute_surrogate_vd(
    table: M3DryTable,
    *,
    temp2: jax.Array,
    tempg: jax.Array,
    q2: jax.Array,
    qss_grnd: jax.Array,
    rh2: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    rs: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    z0: jax.Array,
    soim1: jax.Array,
    wfc: jax.Array,
    snocov: jax.Array,
    lwmask: jax.Array,
    ocean: jax.Array,
    szone: jax.Array,
    seaice: jax.Array,
    wr: jax.Array | None = None,
    rn: jax.Array | None = None,
    rc: jax.Array | None = None,
    wspd10: jax.Array | None = None,
) -> jax.Array:
    """Compute unidirectional M3Dry surrogate deposition velocities ``[m s^-1]``.

    Ports CMAQ v6.0 ``m3dry.F`` lines 417-693 (``ABFLUX=False``, ``SFC_HONO=False``,
    ``HGBIDI=False``) verbatim in float64 JAX with AD-safe guards.

    Args:
        table: :class:`M3DryTable` with ``n_surr`` active surrogates.
        temp2: 2-m air temperature, shape ``(...,)`` ``[K]``.
        tempg: Ground / SST skin temperature, shape ``(...,)`` ``[K]``.
        q2: 2-m water vapor mixing ratio, shape ``(...,)`` ``[kg kg^-1]``.
        qss_grnd: Saturation mixing ratio at ``tempg``, shape ``(...,)`` ``[kg kg^-1]``.
        rh2: 2-m relative humidity, shape ``(...,)`` ``[%]`` (``0..100``).
        ustar: Friction velocity, shape ``(...,)`` ``[m s^-1]``.
        ra: Aerodynamic resistance, shape ``(...,)`` ``[s m^-1]``.
        rs: Bulk stomatal resistance, shape ``(...,)`` ``[s m^-1]``.
        lai: Leaf area index, shape ``(...,)`` ``[m^2 m^-2]``.
        veg: Vegetation fraction, shape ``(...,)`` ``[1]`` (``0..1``).
        z0: Surface roughness length, shape ``(...,)`` ``[m]``.
        soim1: Top-layer volumetric soil moisture, shape ``(...,)`` ``[m^3 m^-3]``.
        wfc: Soil field capacity, shape ``(...,)`` ``[m^3 m^-3]``.
        snocov: Snow cover indicator/fraction, shape ``(...,)`` (``NINT >= 1`` -> snow).
        lwmask: Land-water mask, shape ``(...,)`` (``NINT == 0`` -> water, else land).
        ocean: Open-ocean fraction, shape ``(...,)`` ``[1]``.
        szone: Surf-zone fraction, shape ``(...,)`` ``[1]``.
        seaice: Sea-ice fraction, shape ``(...,)`` ``[1]``.
        wr: Optional canopy water content, shape ``(...,)`` ``[m]``. When provided,
            uses CMAQ ``WR_AVAIL=True`` SiB canopy wetness ``delta = min(WR/wrmax, 1)``.
        rn: Non-convective precipitation, shape ``(...,)`` ``[cm]`` (used if ``wr is None``).
        rc: Convective precipitation, shape ``(...,)`` ``[cm]`` (used if ``wr is None``).
        wspd10: 10-m wind speed, shape ``(...,)`` ``[m s^-1]`` (used if ``wr is None``).

    Returns:
        Surrogate dry deposition velocities ``vd_surr``, shape ``(..., n_surr)`` ``[m s^-1]``.
    """
    t2 = jnp.asarray(temp2, dtype=jnp.float64)
    tg = jnp.asarray(tempg, dtype=jnp.float64)
    q = jnp.asarray(q2, dtype=jnp.float64)
    qss = jnp.asarray(qss_grnd, dtype=jnp.float64)
    rh2_arr = jnp.asarray(rh2, dtype=jnp.float64)
    ust = jnp.asarray(ustar, dtype=jnp.float64)
    ra_arr = jnp.asarray(ra, dtype=jnp.float64)
    rs_arr = jnp.asarray(rs, dtype=jnp.float64)
    lai_arr = jnp.asarray(lai, dtype=jnp.float64)
    veg_arr = jnp.asarray(veg, dtype=jnp.float64)
    z0_arr = jnp.asarray(z0, dtype=jnp.float64)
    soim_arr = jnp.asarray(soim1, dtype=jnp.float64)
    wfc_arr = jnp.asarray(wfc, dtype=jnp.float64)
    snocov_arr = jnp.asarray(snocov, dtype=jnp.float64)
    lw_arr = jnp.asarray(lwmask, dtype=jnp.float64)
    ocean_arr = jnp.asarray(ocean, dtype=jnp.float64)
    szone_arr = jnp.asarray(szone, dtype=jnp.float64)
    seaice_arr = jnp.asarray(seaice, dtype=jnp.float64)

    is_water = jnp.rint(lw_arr) == 0.0
    ifsnow = jnp.maximum(0.0, jnp.rint(snocov_arr))
    ust_safe = jnp.where(ust > 0.0, ust, 1.0)
    wfc_safe = jnp.where(wfc_arr > 0.0, wfc_arr, 1.0)

    # Ground RH [%]
    rh_grnd = jnp.minimum(100.0, 100.0 * q / jnp.where(qss > 0.0, qss, 1.0))

    # Canopy wetness fraction delta [0..1]
    if wr is not None:
        wr_arr = jnp.asarray(wr, dtype=jnp.float64)
        veg_eff = jnp.where(veg_arr == 0.0, 1.0e-3, veg_arr)
        wrmax = 0.2e-3 * veg_eff * lai_arr
        wrmax_safe = jnp.where(wrmax > 0.0, wrmax, 1.0)
        delta_raw = wr_arr / wrmax_safe
        delta = jnp.where(
            (wr_arr <= 0.0) | (wrmax <= 0.0),
            0.0,
            jnp.where(delta_raw > 1.0, 1.0, delta_raw),
        )
    else:
        rn_arr = jnp.zeros_like(t2) if rn is None else jnp.asarray(rn, dtype=jnp.float64)
        rc_arr = jnp.zeros_like(t2) if rc is None else jnp.asarray(rc, dtype=jnp.float64)
        w10_arr = jnp.zeros_like(t2) if wspd10 is None else jnp.asarray(wspd10, dtype=jnp.float64)
        wet_now = ((rn_arr + rc_arr) > 0.025) | (((0.6 + w10_arr) * (100.0 - rh_grnd)) <= 19.0)
        delta = jnp.where(wet_now, 1.0, 0.0)

    # ------------------------------------------------------------------
    # WATER BRANCH (m3dry.F L501-581)
    # ------------------------------------------------------------------
    ctemp2 = t2 - STDTEMP
    lv = LV0 - DLVDT * ctemp2
    cp_air = 1004.67 * (1.0 + 0.84 * q)
    tw = ((4.71e4 * cp_air / lv) - 0.870) + STDTEMP

    heff_w = hlconst_effective(table, tw, HPLUS_H2O) * 0.08205 * tw[..., None]
    kvisw = 0.017 * jnp.exp(-0.025 * (tw - STDTEMP))
    dw = table.dw25 * (tw[..., None] * RT25INK) * (0.009025 / kvisw[..., None])
    dw_safe = jnp.where(dw > 0.0, dw, 1.0)
    scw_pr_23 = ((kvisw[..., None] / dw_safe) / PR) ** TWOTHIRDS

    heff_w_safe = jnp.where(heff_w > 0.0, heff_w, 1.0)
    rgw_water_std = scw_pr_23 / (heff_w_safe * D3 * ust_safe[..., None])

    # Chang et al. (2004) iodide enhancement for O3 over ice-free ocean/surf-zone
    p_chang = 1.75
    kw_chang = (D3 * ust[..., None]) / jnp.where(scw_pr_23 > 0.0, scw_pr_23, 1.0)
    tg_safe = jnp.where(tg > 1.0, tg, 273.15)
    ciodide = 1.46e6 * jnp.exp(-9134.0 / tg_safe)
    qiodide_arg = 2.0e9 * ciodide[..., None] * dw * 1.0e-4
    qiodide = jnp.sqrt(jnp.where(qiodide_arg > 0.0, qiodide_arg, 1.0e-30)) * heff_w
    is_open_ocean = ((ocean_arr + szone_arr) > 0.0) & (seaice_arr <= 0.0)
    rgw_o3_ocean = 1.0 / jnp.where(
        (p_chang * kw_chang + qiodide) > 0.0,
        p_chang * kw_chang + qiodide,
        1.0,
    )
    rgw_water = jnp.where(
        table.is_o3 & is_open_ocean[..., None],
        rgw_o3_ocean,
        rgw_water_std,
    )
    rsurf_water = jnp.where(table.is_hg, RESIST_MAX, rgw_water)

    # ------------------------------------------------------------------
    # LAND BRANCH (m3dry.F L583-685)
    # ------------------------------------------------------------------
    heff_l = hlconst_effective(table, t2, HPLUS_DEF) * 0.08205 * t2[..., None]
    heff_l_safe = jnp.where(heff_l > 0.0, heff_l, 1.0)

    rwet = jnp.where(table.is_o3, 1250.0, RCW0 / heff_l_safe)
    ar_safe = jnp.where(table.ar > 0.0, table.ar, 1.0)
    rsnow = RSNOW0 * A0 / ar_safe
    is_cold = (tg < STDTEMP)[..., None]
    rwetsfc = jnp.where(is_cold, rsnow, rwet)

    # Dry cuticle resistance
    rh_func_raw = (rh2_arr - 70.0) / 30.0
    rh_func = jnp.where(rh_func_raw > 0.0, rh_func_raw, 0.0)[..., None]
    rcut_std = RCUT0 * A0 / ar_safe
    rcut_o3 = rcut_std * (1.0 - rh_func) + rwetsfc * rh_func
    rh2_ge60 = jnp.where(rh2_arr > 60.0, rh2_arr, 60.0)[..., None]
    rcut_nh3 = rwetsfc + (100.0 - rh2_ge60) * lai_arr[..., None]
    rcut = jnp.where(table.is_o3, rcut_o3, jnp.where(table.is_nh3, rcut_nh3, rcut_std))

    # In-canopy and ground resistance
    hcan = z0_arr * 10.0
    rinc = (14.0 * lai_arr * hcan / ust_safe)[..., None]

    soim_ratio = (soim_arr / wfc_safe)[..., None]
    rgnd_std = RG0 * A0 / ar_safe
    rgw_std = RGWET0 / heff_l_safe

    rgnd_o3_warm_raw = 200.0 + 300.0 * soim_ratio
    rgnd_o3_warm = jnp.where(rgnd_o3_warm_raw < 500.0, rgnd_o3_warm_raw, 500.0)
    rgnd_o3_cold_raw = 200.0 + (rsnow - 200.0) * soim_ratio
    rgnd_o3_cold = jnp.where(rgnd_o3_cold_raw < rsnow, rgnd_o3_cold_raw, rsnow)
    rgnd_o3 = jnp.where(is_cold, rgnd_o3_cold, rgnd_o3_warm)
    rgnd = jnp.where(table.is_o3, rgnd_o3, rgnd_std)

    rgw_land = jnp.where(is_cold, rsnow, jnp.where(table.is_o3, 500.0, rgw_std))

    # Snow liquid water mass fraction xm in [0.0, 0.5]
    xm_raw = 0.02 * (t2 - (STDTEMP - 1.0)) ** 2
    xm = jnp.where(
        t2 < (STDTEMP - 1.0),
        0.0,
        jnp.where(xm_raw > 0.5, 0.5, jnp.where(xm_raw < 0.0, 0.0, xm_raw)),
    )[..., None]

    delta_e = delta[..., None]
    ifsnow_e = ifsnow[..., None]
    g_ground = (1.0 - ifsnow_e) * ((1.0 - delta_e) / rgnd + delta_e / rgw_land) + ifsnow_e * (
        (1.0 - xm) / rsnow + xm / (RSNDIFF + rgw_land)
    )
    rgndc = rinc + 1.0 / jnp.where(g_ground > 0.0, g_ground, 1.0e-30)

    # Bulk stomatal + mesophyll conductance: 1 / rstom rewritten smoothly for lai == 0
    heff_ap = hlconst_effective(table, t2, HPLUS_AP)
    dif0_safe = jnp.where(table.dif0 > 0.0, table.dif0, 1.0)
    rmeso_inv = heff_ap / 3000.0 + 100.0 * table.meso
    rmeso_inv_safe = jnp.where(rmeso_inv > 0.0, rmeso_inv, 1.0e-30)
    lai_e = lai_arr[..., None]
    rs_e = rs_arr[..., None]
    g_stom = lai_e / (rs_e * (DWAT / dif0_safe) * lai_e + 1.0 / rmeso_inv_safe)

    veg_e = veg_arr[..., None]
    rci = veg_e * (
        g_stom
        + (1.0 - delta_e) * lai_e / rcut
        + delta_e * lai_e / rwetsfc
        + 1.0 / rgndc
    ) + (1.0 - veg_e) * g_ground
    rsurf_land = 1.0 / jnp.where(rci > 0.0, rci, 1.0e-30)

    # Combine land and water
    rsurf = jnp.where(is_water[..., None], rsurf_water, rsurf_land)

    # Quasi-laminar boundary-layer and aerodynamic resistances
    rbc = (5.0 / ust_safe)[..., None] * table.scc_pr_23
    rac = ra_arr[..., None] + rbc

    vd_surr = 1.0 / (rsurf + rac)
    return jnp.where(ust[..., None] > 0.0, vd_surr, 0.0)


def map_surrogate_vd_to_species(
    table: M3DryTable,
    vd_surr: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Map surrogate deposition velocities ``(..., n_surr)`` to gas and NR species.

    Args:
        table: :class:`M3DryTable`.
        vd_surr: Surrogate deposition velocities, shape ``(..., n_surr)`` ``[m s^-1]``.

    Returns:
        Tuple ``(vd_gas, vd_nr)`` with shapes ``(..., n_gas)`` and ``(..., n_nr)``
        in ``[m s^-1]`` (zero for non-depositing species).
    """
    gc_valid = table.gc_surr_idx >= 0
    gc_idx_safe = jnp.where(gc_valid, table.gc_surr_idx, 0)
    vd_gas = jnp.where(gc_valid, vd_surr[..., gc_idx_safe] * table.gc_depv_fac, 0.0)

    nr_valid = table.nr_surr_idx >= 0
    nr_idx_safe = jnp.where(nr_valid, table.nr_surr_idx, 0)
    vd_nr = jnp.where(nr_valid, vd_surr[..., nr_idx_safe] * table.nr_depv_fac, 0.0)
    return vd_gas, vd_nr


def m3dry_from_mcip(
    table: M3DryTable,
    *,
    temp2: jax.Array,
    tempg: jax.Array,
    q2: jax.Array,
    prsfc: jax.Array,
    ustar: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    z0: jax.Array,
    soim1: jax.Array,
    wfc: jax.Array,
    snocov: jax.Array,
    lwmask: jax.Array,
    ocean: jax.Array,
    szone: jax.Array,
    seaice: jax.Array,
    radyni: jax.Array | None = None,
    rstomi: jax.Array | None = None,
    ra: jax.Array | None = None,
    rs: jax.Array | None = None,
    wr: jax.Array | None = None,
    rn: jax.Array | None = None,
    rc: jax.Array | None = None,
    wspd10: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """End-to-end MCIP -> unidirectional M3Dry gas & NR deposition velocities ``[m s^-1]``.

    Args:
        table: :class:`M3DryTable` built via :func:`load_m3dry_table`.
        temp2..wspd10: Surface meteorology fields of shape ``(...,)`` (e.g. ``(ny, nx)``).

    Returns:
        Tuple ``(vd_gas, vd_nr)`` with shapes ``(..., n_gas)`` and ``(..., n_nr)`` ``[m s^-1]``.
    """
    qss_grnd, rh2, ra_val, rs_val = compute_mcip_surface_rh_and_resistances(
        temp2=temp2,
        tempg=tempg,
        q2=q2,
        prsfc=prsfc,
        radyni=radyni,
        rstomi=rstomi,
        ra=ra,
        rs=rs,
    )
    vd_surr = m3dry_compute_surrogate_vd(
        table,
        temp2=temp2,
        tempg=tempg,
        q2=q2,
        qss_grnd=qss_grnd,
        rh2=rh2,
        ustar=ustar,
        ra=ra_val,
        rs=rs_val,
        lai=lai,
        veg=veg,
        z0=z0,
        soim1=soim1,
        wfc=wfc,
        snocov=snocov,
        lwmask=lwmask,
        ocean=ocean,
        szone=szone,
        seaice=seaice,
        wr=wr,
        rn=rn,
        rc=rc,
        wspd10=wspd10,
    )
    return map_surrogate_vd_to_species(table, vd_surr)
