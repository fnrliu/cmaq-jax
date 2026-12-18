"""Differentiable, GPU-vectorizable CMAQ v6.0 STAGE Dry Deposition (``STAGE_MOD`` / ``STAGE_FUNCTIONS``).

Ports CMAQ v6.0 ``STAGE_MOD.F`` (``GAS_X`` unidirectional deposition velocity and
``AERO_X`` Emerson et al. 2020 ``STAGE_E20`` modal aerosol deposition velocity),
``STAGE_FUNCTIONS.F`` (``Resist_Funcs``), ``STAGE_DATA.F``, ``STAGE_LU_MOD.F``,
and ``MOSAIC_MOD.F`` to pure float64 JAX with 1st- and 2nd-order AD safety.

Key physical improvements over ``m3dry.py`` / ``aero_depv.py`` (matching official
EPA CMAQ v6.0 ``12SE1`` benchmark defaults ``CTM_USE_STAGE=Y``, ``CTM_STAGE_E20=Y``):

1. **Sub-grid tiled land-use exchange (11 STAGE PFT/surface tiles):**
   Maps MCIP meteorological land-use fractions (``NLCD40``, ``MODIS20``, ``USGS24``,
   ``NLCD50``, or pre-mapped 11-tile STAGE fractions) via ``CMAQ_Control_STAGE.nml``
   and computes tile-specific ``z0``, ``ustar``, ``Ra``, ``LAI``, ``VEG``, and ``Rstw``.
2. **Nighttime micro-wetness & soil aqueous diffusion:**
   Applies Burkhardt et al. (2009) RH-driven leaf micro-wetness
   ``lwet = max(3.68e-4 * exp(0.079 * RH), lwet)`` and Kondo/Sakaguchi-Zeng
   soil-pore diffusion ``rgdiff + Rwet``, resolving the M3Dry nighttime deposition
   deficit for soluble organics (``FORM``, ``ALD2``) and ``SO2``.
3. **Emerson et al. (2020) modal aerosol dry deposition (``STAGE_E20``):**
   Computes smooth, AD-safe 0th- (number), 2nd- (surface area), and 3rd-moment
   (mass) deposition velocities on live or reference wet modal aerosol distributions
   (``getpar(fixed_sg=False)``), resolving the Pleim (2022) micro-hair impaction
   overprediction vs. EPA STAGE ``DRYDEP``.

Units & shapes:
- Grid meteorology inputs have arbitrary leading batch/spatial shape ``(...,)``
  (e.g. ``(ny, nx)``):
  - ``temp2``, ``tempg``, ``soit2``: ``(...,)`` ``[K]``
  - ``q2``, ``qss_grnd``: ``(...,)`` ``[kg kg^-1]``
  - ``prsfc``: ``(...,)`` ``[Pa]``
  - ``dens1``: ``(...,)`` ``[kg m^-3]``
  - ``ustar``: ``(...,)`` ``[m s^-1]``
  - ``ra``, ``rs``: ``(...,)`` ``[s m^-1]``
  - ``rgrnd``: ``(...,)`` ``[W m^-2]``
  - ``lai``: ``(...,)`` ``[m^2 m^-2]``
  - ``veg``, ``snocov``, ``ocean``, ``szone``, ``seaice``: ``(...,)`` ``[1]``
  - ``z0``, ``zh1``, ``wr``: ``(...,)`` ``[m]``
  - ``soim1``, ``soim2``, ``wsat``, ``wfc``, ``wwlt``, ``wres``: ``(...,)`` ``[m^3 m^-3]``
  - ``bslp``: ``(...,)`` ``[1]``
  - ``rn``, ``rc``: ``(...,)`` ``[cm]``
  - ``stage_lufrac``: ``(..., 11)`` ``[1]``
- Outputs:
  - ``vd_surr``: ``(..., n_surr)`` ``[m s^-1]``
  - ``vd_gas``: ``(..., n_gas)`` ``[m s^-1]``, ``vd_nr``: ``(..., n_nr)`` ``[m s^-1]``
  - ``aero_vd`` (:class:`AeroState`): ``mass: (..., n_aerospc, 3)``,
    ``num: (..., 3)``, ``srf: (..., 3)`` ``[m s^-1]``
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
import re
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ._cmaq_data import resolve_cmaq_file
from .aero_data import AeroState, AeroTable
from .getpar import getpar
from .m3dry import (
    DEFAULT_GC_NML_PATH,
    DEFAULT_HLCONST_PATH,
    DEFAULT_NR_NML_PATH,
    DISSOC_BASE,
    DISSOC_NONE,
    DLVDT,
    DWAT,
    HPLUS_AP,
    HPLUS_DEF,
    HPLUS_H2O,
    KVIS,
    LV0,
    PR,
    STDTEMP,
    TWOTHIRDS,
    _HL_DISSOC_SPEC,
    hlconst_effective,
    hlconst_from_params,
    parse_hlconst_table,
    parse_nr_species_names,
    parse_species_depv_nml,
)
from .mechparse.ir import Mechanism

DEFAULT_STAGE_NML_PATH = resolve_cmaq_file("depv/depv/CMAQ_Control_STAGE.nml")

# Exact CMAQ v6.0 const_mod.f90, STAGE_MOD.F, STAGE_FUNCTIONS.F constants
PI_CMAQ: float = 3.14159265
DKBOLTZ: float = 1.380649e-23  # [J K^-1]
AVO: float = 6.02214076e23     # [mol^-1]
RGASUNIV: float = AVO * DKBOLTZ  # [J mol^-1 K^-1]
MWAIR: float = 28.9628         # [g mol^-1]
RDGAS: float = 1.0e3 * RGASUNIV / MWAIR  # [J kg^-1 K^-1]
CPD: float = 7.0 * RDGAS / 2.0  # [J kg^-1 K^-1]
GRAV: float = 9.80622          # [m s^-2]
STDATMPA: float = 101325.0     # [Pa]
T0_MFP: float = 288.15         # [K]
BHAT: float = 1.246            # Cunningham slip correction slope
THREEPI: float = 3.0 * PI_CMAQ
DIFF_VOL_AIR: float = 20.1     # Fuller-Schettler-Giddings diffusion volume of air [cm^3 mol^-1]
A0_STAGE: float = 8.0          # Relative reactivity reference (STAGE_FUNCTIONS.F L27)
RCUT0_STAGE: float = 3000.0    # [s m^-1]
RG0_STAGE: float = 1000.0      # [s m^-1]
RSNOW0_STAGE: float = 10000.0  # [s m^-1]
RSNDIFF_STAGE: float = 10.0    # [s m^-1]
RAD_WAT: float = 1.9e-4        # Water droplet radius [m] (Calc_Rwet L618)
KARMAN: float = 0.4            # von Karman constant (Calc_Rbg L755)
LDRY_MAX: float = 0.02         # Max soil dry diffusion length [m] (Calc_ldry L435)
RT25INK: float = 1.0 / (STDTEMP + 25.0)
D3_WATER: float = 1.38564e-2   # Empirical water transfer coeff (Calc_Rwater L498)
RSMAX_JARVIS: float = 5000.0   # [s m^-1] (Calc_Rstw L321)
F3MIN_JARVIS: float = 0.25     # (Calc_Rstw L319)
FTMIN_JARVIS: float = 1.0e-7   # [m s^-1] (Calc_Rstw L320)

# Emerson et al. (2020) aerosol dry deposition constants (STAGE_FUNCTIONS.F L1131-1182)
CIB_E20: float = 0.2
CIM_E20: float = 0.4
CIN_E20: float = 2.5
BETA_E20: float = 1.7
ALPHA_SMOOTH_E20: float = 100.0

# Exact 11 STAGE tiled land-use categories from CMAQ_Control_STAGE.nml (&STAGE_LU)
N_STAGE_LU: int = 11
STAGE_LU_NAMES: tuple[str, ...] = (
    "Water", "Ice", "Barren", "Urban", "Grassland", "Cropland",
    "Shrub", "EvrgrnNeedleLeaf", "EvrgrnBroadLeaf", "DecNeedleLeaf", "DecBroadLeaf",
)
STAGE_LU_TAGS: tuple[str, ...] = (
    "WATER", "SNOWICE", "BARREN", "URBAN", "GRASS", "AG",
    "SHRUB", "EVEFORN", "EVEFORB", "DECFORN", "DECFORB",
)
STAGE_RSMIN = np.array(
    [9999.0, 100.0, 100.0, 9999.0, 100.0, 70.0, 200.0, 175.0, 120.0, 175.0, 200.0],
    dtype=np.float64,
)
STAGE_Z00 = np.array(
    [1.0e-3, 1.2e-2, 5.0e-2, 1.0, 7.0e-2, 1.0e-1, 1.5e-1, 1.0, 9.0e-1, 1.0, 1.0],
    dtype=np.float64,
)
STAGE_VEG0 = np.array(
    [0.0, 10.0, 10.0, 0.0, 90.0, 90.0, 90.0, 93.0, 92.0, 90.0, 91.0],
    dtype=np.float64,
)
STAGE_VEGMN0 = np.array(
    [0.0, 0.1, 0.5, 0.0, 10.0, 10.0, 10.0, 93.0, 92.0, 60.0, 91.0],
    dtype=np.float64,
)
STAGE_LAI0 = np.array(
    [0.0, 1.7, 1.7, 0.0, 1.7, 3.6, 2.1, 5.5, 5.7, 4.6, 5.1],
    dtype=np.float64,
)
STAGE_LAIMN0 = np.array(
    [0.0, 0.1, 0.1, 0.0, 1.7, 1.5, 1.0, 3.5, 3.6, 1.5, 1.5],
    dtype=np.float64,
)
STAGE_L_WIDTH = np.array(
    [0.0, 1.05e-2, 1.05e-2, 0.0, 1.05e-2, 1.05e-2, 2.04e-3, 9.00e-4, 1.10e-2, 7.20e-4, 3.88e-2],
    dtype=np.float64,
)
STAGE_ALPHA = np.array(
    [0.0, 1.2, 1.2, 0.0, 1.2, 1.2, 1.3, 1.0, 1.0, 0.8, 1.0],
    dtype=np.float64,
)
# NH3 emission potentials [NH4+]/[H+] from CMAQ_Control_STAGE.nml L358-368
STAGE_NH3_GAM_GRND = np.array(
    [0.0, 438.0, 438.0, 0.0, 438.0, 438.0, 52.0, 13.0, 46.0, 67.0, 198.0],
    dtype=np.float64,
)
STAGE_NH3_GAM_ST = np.array(
    [0.0, 797.0, 797.0, 0.0, 797.0, 797.0, 81.0, 18.0, 71.0, 107.0, 340.0],
    dtype=np.float64,
)
STAGE_IS_WATER = np.array([t == "WATER" for t in STAGE_LU_TAGS], dtype=bool)
STAGE_IS_AG = np.array([t == "AG" for t in STAGE_LU_TAGS], dtype=bool)
STAGE_IS_AGMOS = np.array([t == "AGMOS" for t in STAGE_LU_TAGS], dtype=bool)
STAGE_AG_IDX = 5  # 0-based index of 'Cropland' ('AG') in the 11 STAGE tiles

# Exact 42 EPIC/BELD4 agricultural crop categories (depv_data_module.F L36-79)
E2C_CATS = 42
BELD4_E2C_NAMES: tuple[str, ...] = (
    "Hay", "Hay_ir",
    "Alfalfa", "Alfalfa_ir",
    "Other_Grass", "Other_Grass_ir",
    "Barley", "Barley_ir",
    "BeansEdible", "BeansEdible_ir",
    "CornGrain", "CornGrain_ir",
    "CornSilage", "CornSilage_ir",
    "Cotton", "Cotton_ir",
    "Oats", "Oats_ir",
    "Peanuts", "Peanuts_ir",
    "Potatoes", "Potatoes_ir",
    "Rice", "Rice_ir",
    "Rye", "Rye_ir",
    "SorghumGrain", "SorghumGrain_ir",
    "SorghumSilage", "SorghumSilage_ir",
    "Soybeans", "Soybeans_ir",
    "Wheat_Spring", "Wheat_Spring_ir",
    "Wheat_Winter", "Wheat_Winter_ir",
    "Other_Crop", "Other_Crop_ir",
    "Canola", "Canola_ir",
    "Beans", "Beans_ir",
)

# Exact NH3_BIDI_MOD.F constants
_ABFLUX_CONVL1 = 7.142857e-04   # ha/m^2 * mol/g N * 1/z_soil_l1 (NH3_BIDI_MOD.F L108)
_ABFLUX_CONVL2 = 7.142857e-05   # ha/m^2 * mol/g N * 1/z_soil_l2 (NH3_BIDI_MOD.F L109)
_ABFLUX_MAXGAM = 2.0e5          # Maximum non-ag soil/litter gamma (NH3_BIDI_MOD.F L66)
_ABFLUX_GAM_FLOOR = 630.0       # Minimum agricultural soil gamma (NH3_BIDI_MOD.F L267/591)
_ABFLUX_GAM_SOIL = 20.0         # Bare non-ag soil emission potential (NH3_BIDI_MOD.F L433)
_ABFLUX_HALF_SOL = 124.0        # Half-max sorption [mg N L^-1] (Alnosour 2020, L430)
_ABFLUX_MAX_SORP = 426.0        # Max NH4 sorption [mg N kg^-1] (Alnosour 2020, L432)
_ABFLUX_MOLN = 14.007           # g/mol N (NH3_BIDI_MOD.F L422)
# NH3 chemical/Henry constants (CMAQ_Control_STAGE.nml L48 & hlconst.F L92, L402-403)
_NH3_REL_RX = 7.5
_NH3_F0 = 0.0
_NH3_LEBASM = 28.0
_NH3_M_AC = 0.091
_NH3_HL_A = 61.0
_NH3_HL_E = 4200.0
_NH3_HL_B1 = 1.70e-5
_NH3_HL_D1 = -450.0
_NH3_HL_B2 = 1.00e-14
_NH3_HL_D2 = -6710.0

# Exact WRF-PX soil hydrology tables from STAGE_LU_MOD.F L148-203 & MOSAIC_MOD.F L265-267
WSAT_PX_WRFV4P = np.array(
    [0.395, 0.410, 0.435, 0.485, 0.480, 0.451, 0.420, 0.477,
     0.476, 0.426, 0.482, 0.482, 0.451, 0.482, 0.482, 0.420],
    dtype=np.float64,
)
WWLT_PX_WRFV4P = np.array(
    [0.068, 0.075, 0.114, 0.179, 0.150, 0.155, 0.175, 0.218,
     0.250, 0.219, 0.283, 0.286, 0.155, 0.286, 0.286, 0.175],
    dtype=np.float64,
)
BSLP_PX_WRFV4P = np.array(
    [4.05, 4.38, 4.90, 5.30, 5.30, 5.39, 7.12, 7.75,
     8.52, 10.40, 10.40, 11.40, 5.39, 11.40, 11.40, 7.12],
    dtype=np.float64,
)

WSAT_PX_WRFV3 = np.array(
    [0.395, 0.410, 0.435, 0.485, 0.451, 0.420, 0.477, 0.476, 0.426, 0.482, 0.482],
    dtype=np.float64,
)
WWLT_PX_WRFV3 = np.array(
    [0.068, 0.075, 0.114, 0.179, 0.155, 0.175, 0.218, 0.250, 0.219, 0.283, 0.286],
    dtype=np.float64,
)
BSLP_PX_WRFV3 = np.array(
    [4.05, 4.38, 4.90, 5.30, 5.39, 7.12, 7.75, 8.52, 10.40, 10.40, 11.40],
    dtype=np.float64,
)

_LU_SECTION_BY_COUNT: dict[int, str] = {
    20: "STAGE_MODIS_20",
    21: "STAGE_CUSTOM",
    24: "STAGE_USGS_24",
    40: "STAGE_NLCD_40",
    50: "STAGE_NLCD_50",
}


# ---------------------------------------------------------------------------
# Namelist parsers & static table builders
# ---------------------------------------------------------------------------
def parse_stage_chem_nml(
    stage_nml_path: Path = DEFAULT_STAGE_NML_PATH,
) -> list[tuple[str, float, float, float, float]]:
    """Parse ``&STAGE_DATA`` (``STAGE_CHEM_DATA``) from ``CMAQ_Control_STAGE.nml``.

    Returns ordered list of ``(vd_name, rel_rx, f0, lebasm [cm^3 mol^-1], m_ac)`` tuples.
    """
    text = Path(stage_nml_path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"&STAGE_DATA\b(.*?)^\s*/\s*$", text, flags=re.IGNORECASE | re.DOTALL | re.MULTILINE)
    if m is None:
        raise ValueError(f"&STAGE_DATA block not found in {stage_nml_path}")
    block = m.group(1)
    row_re = re.compile(
        r"^\s*'([^']+)'\s*,\s*([0-9eEdD.+-]+)\s*,\s*([0-9eEdD.+-]+)\s*,\s*([0-9eEdD.+-]+)\s*,\s*([0-9eEdD.+-]+)",
    )
    rows: list[tuple[str, float, float, float, float]] = []
    for raw_line in block.splitlines():
        line = raw_line.split("!", 1)[0]
        rm = row_re.match(line)
        if rm:
            name = rm.group(1).strip().upper()
            rel_rx = float(rm.group(2).replace("d", "e").replace("D", "e"))
            f0 = float(rm.group(3).replace("d", "e").replace("D", "e"))
            lebasm = float(rm.group(4).replace("d", "e").replace("D", "e"))
            m_ac = float(rm.group(5).replace("d", "e").replace("D", "e"))
            rows.append((name, rel_rx, f0, lebasm, m_ac))
    if not rows:
        raise ValueError(f"No STAGE_CHEM_DATA entries parsed from {stage_nml_path}")
    return rows


def load_stage_lu_mapping_matrix(
    n_met_lu: int,
    *,
    stage_nml_path: Path = DEFAULT_STAGE_NML_PATH,
    section_name: str | None = None,
) -> np.ndarray:
    """Build ``(n_met_lu, 11)`` linear mapping matrix from meteorological LU to 11 STAGE tiles.

    Matches ``MOSAIC_MOD.F`` lines 340-346 and ``CMAQ_Control_STAGE.nml``.
    If ``n_met_lu == 11`` and ``section_name is None``, returns ``np.eye(11)``.
    """
    if n_met_lu == N_STAGE_LU and section_name is None:
        return np.eye(N_STAGE_LU, dtype=np.float64)
    sec = section_name or _LU_SECTION_BY_COUNT.get(int(n_met_lu))
    if sec is None:
        raise ValueError(
            f"Unsupported n_met_lu={n_met_lu}; expected one of {sorted(_LU_SECTION_BY_COUNT)} or 11."
        )
    text = Path(stage_nml_path).read_text(encoding="utf-8", errors="replace")
    m = re.search(
        rf"&{re.escape(sec)}\b(.*?)^\s*/\s*$",
        text,
        flags=re.IGNORECASE | re.DOTALL | re.MULTILINE,
    )
    if m is None:
        raise ValueError(f"Land-use mapping section &{sec} not found in {stage_nml_path}")
    block = m.group(1)
    row_re = re.compile(
        r"^\s*'[^']+'\s*,\s*(\d+)\s*,\s*'[^']+'\s*,\s*(\d+)\s*,\s*([0-9eEdD.+-]+)",
    )
    mat = np.zeros((n_met_lu, N_STAGE_LU), dtype=np.float64)
    for raw_line in block.splitlines():
        line = raw_line.split("!", 1)[0]
        rm = row_re.match(line)
        if rm:
            met_idx = int(rm.group(1)) - 1
            dep_idx = int(rm.group(2)) - 1
            fac = float(rm.group(3).replace("d", "e").replace("D", "e"))
            if 0 <= met_idx < n_met_lu and 0 <= dep_idx < N_STAGE_LU:
                mat[met_idx, dep_idx] += fac
    return mat


def map_met_lufrac_to_stage(
    lufrac: np.ndarray | jax.Array,
    *,
    stage_nml_path: Path = DEFAULT_STAGE_NML_PATH,
    section_name: str | None = None,
) -> jax.Array:
    """Map meteorological land-use fractions ``(..., n_met_lu)`` to 11 STAGE tiles ``(..., 11)`` ``[1]``.

    Args:
        lufrac: Meteorological fractional land-use categories, shape ``(..., n_met_lu)`` ``[1]``
            with ``n_met_lu in {11, 20, 21, 24, 40, 50}``.
        stage_nml_path: Path to ``CMAQ_Control_STAGE.nml``.
        section_name: Optional explicit namelist section override (e.g. ``"STAGE_NLCD_40"``).

    Returns:
        STAGE 11-tile land-use fractions, shape ``(..., 11)`` ``[1]``.
    """
    lu = jnp.asarray(lufrac, dtype=jnp.float64)
    n_met = int(lu.shape[-1])
    mat = jnp.asarray(
        load_stage_lu_mapping_matrix(n_met, stage_nml_path=stage_nml_path, section_name=section_name),
        dtype=jnp.float64,
    )
    return jnp.einsum("...m,ms->...s", jnp.maximum(lu, 0.0), mat)


def soil_hydrology_from_sltyp(
    sltyp: np.ndarray | jax.Array,
    *,
    wrf_v4p: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PX-LSM soil hydraulic arrays ``(wsat, wfc, wwlt, wres, bslp)`` from 1-based ``SLTYP``.

    Ports CMAQ v6.0 ``MOSAIC_MOD.F`` lines 265-287 and ``STAGE_LU_MOD.F`` lines 148-203 verbatim:
    - ``psi_sat = 1500.0 * (wwlt / wsat) ** bslp``
    - ``wfc = wsat * (33.0 / psi_sat) ** (-1.0 / bslp)``
    - ``wres = wsat * (3.0e5 / psi_sat) ** (-1.0 / bslp)``
    Out-of-range soil indices (``> N_SOIL_TYPE`` or ``<= 0``) fall back to soil type 3 (Sandy Loam),
    matching ``MOSAIC_MOD.F`` L278-285 (and clamping ``<= 0`` safely for water cells).

    Args:
        sltyp: 1-based MCIP ``SLTYP`` soil category array, shape ``(...,)`` ``[1]``.
        wrf_v4p: Use WRF v4+ 16-category PX table (default ``True``); else 11-category WRF v3 table.

    Returns:
        Tuple ``(wsat, wfc, wwlt, wres, bslp)``, each shape ``(...,)`` with units
        ``[m^3 m^-3, m^3 m^-3, m^3 m^-3, m^3 m^-3, 1]``.
    """
    wsat_tab = WSAT_PX_WRFV4P if wrf_v4p else WSAT_PX_WRFV3
    wwlt_tab = WWLT_PX_WRFV4P if wrf_v4p else WWLT_PX_WRFV3
    bslp_tab = BSLP_PX_WRFV4P if wrf_v4p else BSLP_PX_WRFV3

    psi_sat = 1500.0 * (wwlt_tab / wsat_tab) ** bslp_tab
    wfc_tab = wsat_tab * (33.0 / psi_sat) ** (-1.0 / bslp_tab)
    wres_tab = wsat_tab * (3.0e5 / psi_sat) ** (-1.0 / bslp_tab)

    raw_idx = np.rint(np.asarray(sltyp, dtype=np.float64)).astype(np.int32) - 1
    n_soil = len(wsat_tab)
    # Match MOSAIC_MOD.F L271/278: out-of-range -> category 3 (0-based index 2)
    idx = np.where((raw_idx >= 0) & (raw_idx < n_soil), raw_idx, 2)
    return wsat_tab[idx], wfc_tab[idx], wwlt_tab[idx], wres_tab[idx], bslp_tab[idx]


def _parse_gc_nr_scav_and_mw(nml_path: Path) -> dict[str, tuple[float, str]]:
    """Parse ``SPECIES -> (MOLWT [g mol^-1], WET-SCAV SURR)`` from CMAQ GC/NR namelist."""
    text = Path(nml_path).read_text(encoding="utf-8", errors="replace")
    out: dict[str, tuple[float, str]] = {}
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if not s or not s.startswith("'"):
            continue
        tokens = [t.strip() for t in s.rstrip(",").split(",")]
        if len(tokens) < 9:
            continue
        spc = tokens[0].strip("'\" ").upper()
        mw = float(tokens[1].replace("d", "e").replace("D", "e"))
        scav = tokens[8].strip("'\" ").upper()
        out[spc] = (mw, scav)
    return out


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "rel_rx",
        "f0",
        "lebasm",
        "m_ac",
        "molwt",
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
        "is_hcho",
        "gc_surr_idx",
        "gc_depv_fac",
        "nr_surr_idx",
        "nr_depv_fac",
    ],
    meta_fields=["surr_names", "h_names", "gc_names", "nr_names"],
)
@dataclass(frozen=True)
class StageTable:
    """Static CMAQ v6.0 STAGE gas dry-deposition surrogate & species mapping table.

    Compatible with ``m3dry.hlconst_effective`` via matching ``hl_*`` attributes.
    """

    surr_names: tuple[str, ...]
    h_names: tuple[str, ...]
    gc_names: tuple[str, ...]
    nr_names: tuple[str, ...]
    rel_rx: jax.Array       # (n_surr,) [1]
    f0: jax.Array           # (n_surr,) [1]
    lebasm: jax.Array       # (n_surr,) [cm^3 mol^-1]
    m_ac: jax.Array         # (n_surr,) [1]
    molwt: jax.Array        # (n_surr,) [g mol^-1]
    hl_a: jax.Array         # (n_surr,) [M atm^-1]
    hl_e: jax.Array         # (n_surr,) [K]
    hl_dissoc_type: jax.Array  # (n_surr,) int32
    hl_b1: jax.Array        # (n_surr,)
    hl_d1: jax.Array        # (n_surr,)
    hl_b2: jax.Array        # (n_surr,)
    hl_d2: jax.Array        # (n_surr,)
    is_o3: jax.Array        # (n_surr,) bool
    is_nh3: jax.Array       # (n_surr,) bool
    is_hg: jax.Array        # (n_surr,) bool
    is_hcho: jax.Array      # (n_surr,) bool
    gc_surr_idx: jax.Array  # (n_gas,) int32 (-1 if non-depositing)
    gc_depv_fac: jax.Array  # (n_gas,) float64
    nr_surr_idx: jax.Array  # (n_nr,) int32 (-1 if non-depositing)
    nr_depv_fac: jax.Array  # (n_nr,) float64

    @property
    def n_surr(self) -> int:
        return len(self.surr_names)


def load_stage_table(
    mech: Mechanism | Sequence[str],
    nr_names: Sequence[str] | None = None,
    *,
    stage_nml_path: Path | str = DEFAULT_STAGE_NML_PATH,
    gc_nml_path: Path | str = DEFAULT_GC_NML_PATH,
    nr_nml_path: Path | str = DEFAULT_NR_NML_PATH,
    hlconst_path: Path | str = DEFAULT_HLCONST_PATH,
) -> StageTable:
    """Build :class:`StageTable` matching CMAQ v6.0 ``STAGE_DATA.F`` (``Map_STAGE``).

    Args:
        mech: Parsed gas-phase :class:`Mechanism` or ordered gas species name list.
        nr_names: Optional ordered NR species names; defaults to ``NR_*.nml`` order.
        stage_nml_path: Path to ``CMAQ_Control_STAGE.nml``.
        gc_nml_path: Path to ``GC_<mech>.nml``.
        nr_nml_path: Path to ``NR_<mech>.nml``.
        hlconst_path: Path to ``hlconst.F``.

    Returns:
        :class:`StageTable` ready for :func:`stage_compute_surrogate_vd`.
    """
    stage_nml_p = Path(stage_nml_path)
    gc_nml_p = Path(gc_nml_path)
    nr_nml_p = Path(nr_nml_path)
    hlconst_p = Path(hlconst_path)
    chem_rows = parse_stage_chem_nml(stage_nml_p)
    hl_entries, dissoc_bd = parse_hlconst_table(hlconst_p)
    gc_depv = parse_species_depv_nml(gc_nml_p)
    nr_depv = parse_species_depv_nml(nr_nml_p)
    gc_scav = _parse_gc_nr_scav_and_mw(gc_nml_p)
    nr_scav = _parse_gc_nr_scav_and_mw(nr_nml_p)

    # Match STAGE_DATA.F L185-224: iterate GC then NR namelist entries in file order,
    # activating any STAGE_CHEM_DATA surrogate matched by 'VD_' // vd_name and storing
    # the last matching species' MW and Henry's law surrogate name.
    chem_by_vd: dict[str, tuple[int, float, float, float, float]] = {}
    for idx_r, (vname, rx, f0_v, lebas, mac) in enumerate(chem_rows):
        if vname not in chem_by_vd:
            chem_by_vd[vname] = (idx_r, rx, f0_v, lebas, mac)

    active_info: dict[str, tuple[int, float, float, float, float, float, str]] = {}
    for dep_map, scav_map in ((gc_depv, gc_scav), (nr_depv, nr_scav)):
        for spc, (surr, _fac) in dep_map.items():
            vname = surr[3:] if surr.startswith("VD_") else surr
            if vname not in chem_by_vd:
                continue
            if spc not in scav_map:
                continue
            mw, h_name = scav_map[spc]
            if not h_name or h_name not in hl_entries:
                continue
            idx_r, rx, f0_v, lebas, mac = chem_by_vd[vname]
            active_info[vname] = (idx_r, rx, f0_v, lebas, mac, mw, h_name)

    ordered = sorted(active_info.items(), key=lambda kv: kv[1][0])
    surr_names = tuple(k for k, _ in ordered)
    h_names = tuple(v[6] for _, v in ordered)
    surr_idx_map = {name: i for i, name in enumerate(surr_names)}

    n_s = len(surr_names)
    rel_rx = np.zeros(n_s, dtype=np.float64)
    f0_arr = np.zeros(n_s, dtype=np.float64)
    lebasm = np.zeros(n_s, dtype=np.float64)
    m_ac = np.zeros(n_s, dtype=np.float64)
    molwt = np.zeros(n_s, dtype=np.float64)
    hl_a = np.zeros(n_s, dtype=np.float64)
    hl_e = np.zeros(n_s, dtype=np.float64)
    hl_dissoc_type = np.zeros(n_s, dtype=np.int32)
    hl_b1 = np.ones(n_s, dtype=np.float64)
    hl_d1 = np.zeros(n_s, dtype=np.float64)
    hl_b2 = np.ones(n_s, dtype=np.float64)
    hl_d2 = np.zeros(n_s, dtype=np.float64)

    for i, (_vname, (_idx_r, rx, f0_v, lebas, mac, mw, h_name)) in enumerate(ordered):
        rel_rx[i] = rx
        f0_arr[i] = f0_v
        lebasm[i] = lebas
        m_ac[i] = mac
        molwt[i] = mw
        _, hl_a[i], hl_e[i] = hl_entries[h_name]
        spec = _HL_DISSOC_SPEC.get(h_name)
        if spec is not None:
            dtype_i, k1_key, k2_key = spec
            hl_dissoc_type[i] = dtype_i
            hl_b1[i], hl_d1[i] = dissoc_bd[k1_key]
            if k2_key is not None:
                hl_b2[i], hl_d2[i] = dissoc_bd[k2_key]
        else:
            hl_dissoc_type[i] = DISSOC_NONE

    gc_names = tuple(
        s.upper() for s in (mech.species if isinstance(mech, Mechanism) else mech)
    )
    gc_surr_idx = np.full(len(gc_names), -1, dtype=np.int32)
    gc_depv_fac = np.zeros(len(gc_names), dtype=np.float64)
    for i, spc in enumerate(gc_names):
        entry = gc_depv.get(spc.upper())
        if entry is None:
            continue
        surr, fac = entry
        vname = surr[3:] if surr.startswith("VD_") else surr
        if vname in surr_idx_map:
            gc_surr_idx[i] = surr_idx_map[vname]
            gc_depv_fac[i] = fac

    nr_names_tuple = (
        tuple(s.upper() for s in nr_names)
        if nr_names is not None
        else parse_nr_species_names(nr_nml_p)
    )
    nr_surr_idx = np.full(len(nr_names_tuple), -1, dtype=np.int32)
    nr_depv_fac = np.zeros(len(nr_names_tuple), dtype=np.float64)
    for i, spc in enumerate(nr_names_tuple):
        entry = nr_depv.get(spc.upper())
        if entry is None:
            entry = gc_depv.get(spc.upper())
        if entry is None:
            continue
        surr, fac = entry
        vname = surr[3:] if surr.startswith("VD_") else surr
        if vname in surr_idx_map:
            nr_surr_idx[i] = surr_idx_map[vname]
            nr_depv_fac[i] = fac

    return StageTable(
        surr_names=surr_names,
        h_names=h_names,
        gc_names=gc_names,
        nr_names=nr_names_tuple,
        rel_rx=jnp.asarray(rel_rx, dtype=jnp.float64),
        f0=jnp.asarray(f0_arr, dtype=jnp.float64),
        lebasm=jnp.asarray(lebasm, dtype=jnp.float64),
        m_ac=jnp.asarray(m_ac, dtype=jnp.float64),
        molwt=jnp.asarray(molwt, dtype=jnp.float64),
        hl_a=jnp.asarray(hl_a, dtype=jnp.float64),
        hl_e=jnp.asarray(hl_e, dtype=jnp.float64),
        hl_dissoc_type=jnp.asarray(hl_dissoc_type, dtype=jnp.int32),
        hl_b1=jnp.asarray(hl_b1, dtype=jnp.float64),
        hl_d1=jnp.asarray(hl_d1, dtype=jnp.float64),
        hl_b2=jnp.asarray(hl_b2, dtype=jnp.float64),
        hl_d2=jnp.asarray(hl_d2, dtype=jnp.float64),
        is_o3=jnp.asarray([n == "O3" for n in surr_names], dtype=jnp.bool_),
        is_nh3=jnp.asarray([n == "NH3" for n in surr_names], dtype=jnp.bool_),
        is_hg=jnp.asarray([n == "HG" for n in surr_names], dtype=jnp.bool_),
        is_hcho=jnp.asarray([n == "HCHO" for n in surr_names], dtype=jnp.bool_),
        gc_surr_idx=jnp.asarray(gc_surr_idx, dtype=jnp.int32),
        gc_depv_fac=jnp.asarray(gc_depv_fac, dtype=jnp.float64),
        nr_surr_idx=jnp.asarray(nr_surr_idx, dtype=jnp.int32),
        nr_depv_fac=jnp.asarray(nr_depv_fac, dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# AD-safe smooth math helpers (1st & 2nd-order safe across zero/floor states)
# ---------------------------------------------------------------------------
def _safe_sqrt(x: jax.Array, eps: float = 1.0e-30) -> jax.Array:
    """Double-where guarded ``sqrt(x)`` returning 0 with zero 1st/2nd derivatives for ``x <= eps``."""
    pos = x > eps
    x_safe = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.sqrt(x_safe), 0.0)


def _safe_pow(x: jax.Array, p: jax.Array | float, eps: float = 1.0e-30) -> jax.Array:
    """Double-where guarded ``x**p`` returning 0 with zero 1st/2nd derivatives for ``x <= eps``."""
    pos = x > eps
    x_safe = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.power(x_safe, p), 0.0)


def _safe_div(num: jax.Array, den: jax.Array, eps: float = 1.0e-30, fallback: float = 0.0) -> jax.Array:
    """Double-where guarded division ``num / den`` returning ``fallback`` for ``|den| <= eps``."""
    ok = jnp.abs(den) > eps
    den_safe = jnp.where(ok, den, 1.0)
    return jnp.where(ok, num / den_safe, fallback)


def _venkatram_pleim_vd_smooth(vghat: jax.Array, r_tot: jax.Array) -> jax.Array:
    """Compute ``vghat / (1 - exp(-vghat * r_tot))`` with C^inf Taylor continuation as ``x -> 0``."""
    r_ok = r_tot > 1.0e-30
    r_safe = jnp.where(r_ok, r_tot, 1.0)
    x = vghat * r_safe
    # Switch at 1e-2: 4th-order Bernoulli truncation error x^6/30240 < 3.3e-17 (< eps_mach)
    # while eliminating float64 catastrophic cancellation in 2nd derivatives of `exact`.
    large = x > 1.0e-2
    x_safe = jnp.where(large, x, 1.0)
    exact = vghat / (-jnp.expm1(-x_safe))
    # Exact Bernoulli expansion: x / (1 - exp(-x)) = 1 + x/2 + x^2/12 - x^4/720
    taylor = (1.0 + 0.5 * x + (x * x) / 12.0 - (x * x * x * x) / 720.0) / r_safe
    return jnp.where(r_ok, jnp.where(large, exact, taylor), 0.0)


# ---------------------------------------------------------------------------
# Sub-grid tiled meteorology helpers (STAGE_FUNCTIONS.F L33-423)
# ---------------------------------------------------------------------------
def _calc_ag_seas(ts2: jax.Array) -> jax.Array:
    mid = 1.0 - ((290.0 - ts2) ** 2) / 49.0
    return jnp.where(ts2 >= 290.0, 1.0, jnp.where(ts2 > 283.0, mid, 0.0))


def _calc_veg_seas(ts2: jax.Array) -> jax.Array:
    mid = 1.0 - 0.015625 * ((290.0 - ts2) ** 2)
    return jnp.where(ts2 >= 290.0, 1.0, jnp.where(ts2 > 282.0, mid, 0.0))


def _compute_tile_met(
    *,
    stage_lufrac: jax.Array,
    grid_z0: jax.Array,
    grid_zh1: jax.Array,
    grid_ustar: jax.Array,
    grid_ra: jax.Array,
    grid_lai: jax.Array,
    grid_veg: jax.Array,
    soit2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute tiled ``(z0, ustar, ra, lai, veg)`` of shape ``(..., 11)`` matching ``STAGE_FUNCTIONS.F``."""
    lu = stage_lufrac  # (..., 11)
    is_water = jnp.asarray(STAGE_IS_WATER, dtype=jnp.bool_)
    is_ag = jnp.asarray(STAGE_IS_AG, dtype=jnp.bool_)
    is_agmos = jnp.asarray(STAGE_IS_AGMOS, dtype=jnp.bool_)

    tile_z00 = jnp.asarray(STAGE_Z00, dtype=jnp.float64)
    tile_laimn = jnp.asarray(STAGE_LAIMN0, dtype=jnp.float64)
    tile_laimx = jnp.asarray(STAGE_LAI0, dtype=jnp.float64)
    tile_vegmn = jnp.asarray(STAGE_VEGMN0, dtype=jnp.float64)
    tile_vegmx = jnp.asarray(STAGE_VEG0, dtype=jnp.float64)

    ag_seas = _calc_ag_seas(soit2)[..., None]    # (..., 1)
    veg_seas = _calc_veg_seas(soit2)[..., None]  # (..., 1)
    full_tile = lu == 1.0

    # 1. Calc_z0 (STAGE_FUNCTIONS.F L73-111)
    lai_ag = tile_laimn + ag_seas * (tile_laimx - tile_laimn)
    d_inner = _safe_pow(lai_ag, 1.0 / 1.923) / 2.273
    disc = 0.0184 * 0.0184 - 4.0 * 1.057e-4 * d_inner
    d_past_emer = (0.0184 - _safe_sqrt(jnp.where(disc > 0.0, disc, 0.0))) / (2.0 * 1.057e-4)
    z0_ag_mid = (5.00 + 0.23 * d_past_emer - 1.32e-3 * d_past_emer * d_past_emer) / 100.0
    z0_ag = jnp.where(d_past_emer > 87.0, 0.15, jnp.where(d_past_emer > 0.0, z0_ag_mid, 0.05))
    z0_ag_eff = jnp.where(is_agmos, 0.5 * (z0_ag + tile_z00), z0_ag)
    z0_nonfull = jnp.where(is_water | (~is_ag), tile_z00, z0_ag_eff)
    z0_tile = jnp.where(full_tile, grid_z0[..., None], z0_nonfull)

    # 2. Calc_USTAR & Calc_Ra (STAGE_FUNCTIONS.F L238-281)
    zh_e = grid_zh1[..., None]
    gz0_e = grid_z0[..., None]
    # Guard log ratios against pathological z0 >= zh1
    ln_g = jnp.log(jnp.where(zh_e / jnp.where(gz0_e > 1.0e-12, gz0_e, 1.0) > 1.0001, zh_e / jnp.where(gz0_e > 1.0e-12, gz0_e, 1.0), 1.0001))
    ln_t = jnp.log(jnp.where(zh_e / jnp.where(z0_tile > 1.0e-12, z0_tile, 1.0) > 1.0001, zh_e / jnp.where(z0_tile > 1.0e-12, z0_tile, 1.0), 1.0001))
    ustar_tile = jnp.where(
        full_tile,
        grid_ustar[..., None],
        grid_ustar[..., None] * _safe_sqrt(ln_g / ln_t),
    )
    ra_ratio_sqrt = _safe_sqrt(ln_t / ln_g)
    ra_tile = jnp.where(
        full_tile,
        grid_ra[..., None],
        grid_ra[..., None] * (ra_ratio_sqrt * ra_ratio_sqrt * ra_ratio_sqrt),
    )

    # 3. Calc_Veg (STAGE_FUNCTIONS.F L116-164)
    tmp_veg = jnp.where(
        is_water,
        0.0,
        jnp.where(
            is_ag,
            (tile_vegmn + ag_seas * (tile_vegmx - tile_vegmn)) / 100.0,
            jnp.where(
                is_agmos,
                (tile_vegmn + 0.5 * (ag_seas + veg_seas) * (tile_vegmx - tile_vegmn)) / 100.0,
                (tile_vegmn + veg_seas * (tile_vegmx - tile_vegmn)) / 100.0,
            ),
        ),
    )
    tot_veg = jnp.sum(tmp_veg * lu, axis=-1, keepdims=True)
    gveg_e = grid_veg[..., None]
    can_scale_veg = (~is_water) & (tot_veg > 0.0) & (gveg_e > 0.0)
    veg_scaled = jnp.where(
        can_scale_veg,
        tmp_veg * gveg_e / jnp.where(tot_veg > 0.0, tot_veg, 1.0),
        tmp_veg,
    )
    veg_nonfull = jnp.where(veg_scaled < 1.0, veg_scaled, 1.0)
    veg_tile = jnp.where(full_tile, gveg_e, veg_nonfull)

    # 4. Calc_LAI (STAGE_FUNCTIONS.F L169-233)
    tmp_lai = jnp.where(
        is_water,
        0.0,
        jnp.where(
            is_ag,
            tile_laimn + ag_seas * (tile_laimx - tile_laimn),
            jnp.where(
                is_agmos,
                tile_laimn + 0.5 * (ag_seas + veg_seas) * (tile_laimx - tile_laimn),
                tile_laimn + veg_seas * (tile_laimx - tile_laimn),
            ),
        ),
    )
    tot_lai = jnp.sum(tmp_lai * lu, axis=-1, keepdims=True)
    glai_e = grid_lai[..., None]
    can_scale_lai = (~is_water) & (tot_lai > 0.0) & (glai_e > 0.0)
    lai_scaled = tmp_lai * glai_e / jnp.where(tot_lai > 0.0, tot_lai, 1.0)
    lai_nonfull = jnp.where(
        can_scale_lai,
        jnp.where(lai_scaled < 6.0, lai_scaled, 6.0),
        0.0,
    )
    lai_tile = jnp.where(full_tile, glai_e, lai_nonfull)

    return z0_tile, ustar_tile, ra_tile, lai_tile, veg_tile


def _calc_canwat_tile(
    veg_tile: jax.Array,
    lai_tile: jax.Array,
    *,
    wr: jax.Array | None,
    q2: jax.Array | None,
    qss_grnd: jax.Array | None,
    rn: jax.Array | None,
    rc: jax.Array | None,
) -> jax.Array:
    """Compute canopy wetness fraction ``CanWat`` in ``[0, 1]``, shape ``(..., 11)`` (``Calc_CanWat``)."""
    if wr is not None:
        wr_e = jnp.asarray(wr, dtype=jnp.float64)[..., None]
        denom = 0.2e-3 * veg_tile * lai_tile
        active = (veg_tile > 0.0) & (lai_tile > 0.0) & (wr_e > 0.0) & (denom > 0.0)
        raw = wr_e / jnp.where(active, denom, 1.0)
        cw = jnp.where(active, raw, 0.0)
    else:
        q2_a = jnp.zeros(veg_tile.shape[:-1], dtype=jnp.float64) if q2 is None else jnp.asarray(q2, dtype=jnp.float64)
        qss_a = jnp.ones(veg_tile.shape[:-1], dtype=jnp.float64) if qss_grnd is None else jnp.asarray(qss_grnd, dtype=jnp.float64)
        rn_a = jnp.zeros(veg_tile.shape[:-1], dtype=jnp.float64) if rn is None else jnp.asarray(rn, dtype=jnp.float64)
        rc_a = jnp.zeros(veg_tile.shape[:-1], dtype=jnp.float64) if rc is None else jnp.asarray(rc, dtype=jnp.float64)
        rh_g = 100.0 * q2_a / jnp.where(qss_a > 0.0, qss_a, 1.0)
        rh_g = jnp.where(rh_g < 100.0, rh_g, 100.0)
        cw_2d = jnp.where((rn_a + rc_a) > 0.025, 1.0, 3.68e-4 * jnp.exp(0.079 * rh_g))
        cw = jnp.broadcast_to(cw_2d[..., None], veg_tile.shape)
    return jnp.where(cw > 1.0, 1.0, jnp.where(cw > 0.0, cw, 0.0))


def _calc_rb_leaf(
    k_vis: jax.Array,
    dif_t: jax.Array,
    ustar: jax.Array,
    l_leaf: jax.Array,
    lai: jax.Array,
) -> jax.Array:
    """Jensen & Hummelshoj (1995/1997) leaf boundary-layer resistance ``Calc_Rb_leaf`` ``[s m^-1]``."""
    lai_eff = jnp.where(lai > 1.0, lai, 1.0)
    ok = (dif_t > 0.0) & (ustar > 0.0) & (k_vis > 0.0) & (l_leaf > 0.0)
    dif_s = jnp.where(ok, dif_t, 1.0)
    ust_s = jnp.where(ok, ustar, 1.0)
    kv_s = jnp.where(ok, k_vis, 1.0)
    ll_s = jnp.where(ok, l_leaf, 1.0)
    re_term = 100.0 * ll_s * ust_s / (kv_s * lai_eff * lai_eff)
    val = (kv_s / (dif_s * ust_s * lai_eff)) * _safe_pow(re_term, 1.0 / 3.0)
    return jnp.where(ok, val, 1.0e6)


def _calc_rstw_tile(
    *,
    stage_lufrac: jax.Array,
    grid_rs: jax.Array,
    lai_tile: jax.Array,
    ustar_tile: jax.Array,
    ra_tile: jax.Array,
    rgrnd: jax.Array,
    sm_v1m: jax.Array,
    wwlt: jax.Array,
    wfc: jax.Array,
    temp2: jax.Array,
    qss_grnd: jax.Array,
    q2: jax.Array,
    lwmask: jax.Array,
    k_vis: jax.Array,
    dwat_t: jax.Array,
) -> jax.Array:
    """Compute tiled bulk stomatal resistance for water vapor ``Rstw`` ``(..., 11)`` ``[s m^-1]``."""
    lu = stage_lufrac
    rsmin = jnp.asarray(STAGE_RSMIN, dtype=jnp.float64)
    l_width = jnp.asarray(STAGE_L_WIDTH, dtype=jnp.float64)

    full_tile = lu == 1.0
    grs_e = grid_rs[..., None]

    # Standard land scaling branch (STAGE_FUNCTIONS.F L326-342)
    valid_rs = (lu > 0.0) & (rsmin < 9999.0)
    gstm_sum = jnp.sum(jnp.where(valid_rs, lu / rsmin, 0.0), axis=-1, keepdims=True)
    lu_tot = jnp.sum(jnp.where(valid_rs, lu, 0.0), axis=-1, keepdims=True)
    grid_gstm = _safe_div(gstm_sum, lu_tot, eps=0.0, fallback=0.0)
    rstw_scaled = jnp.where(lu_tot > 0.0, rsmin * grid_gstm * grs_e, 1.0e6)

    # Coastal/water-grid Jarvis fallback branch (STAGE_FUNCTIONS.F L343-377)
    w2avail = sm_v1m - wwlt
    w2mxav = wfc - wwlt
    w2mxav_s = jnp.where(jnp.abs(w2mxav) > 1.0e-12, w2mxav, 1.0)
    f2_arg = -5.0 * (w2avail / w2mxav_s - (w2mxav / 3.0 + wwlt))
    f2 = 1.0 / (1.0 + jnp.exp(jnp.clip(f2_arg, -80.0, 80.0)))
    f4_cold = 1.0 / (1.0 + jnp.exp(jnp.clip(-0.41 * (temp2 - 282.05), -80.0, 80.0)))
    f4_warm = 1.0 / (1.0 + jnp.exp(jnp.clip(0.5 * (temp2 - 314.0), -80.0, 80.0)))
    f4 = jnp.where(temp2 <= 302.15, f4_cold, f4_warm)

    par = 0.45 * rgrnd * 4.566
    f1max = jnp.where(rsmin > 130.0, 1.0 - 0.02 * lai_tile, 1.0 - 0.07 * lai_tile)
    f1_raw = f1max * (1.0 - jnp.exp(jnp.clip(-0.0017 * par[..., None], -80.0, 0.0)))
    f1_floor = rsmin / RSMAX_JARVIS
    f1 = jnp.where(f1_raw > f1_floor, f1_raw, f1_floor)

    ftot_raw = lai_tile * f1 * f2[..., None] * f4[..., None]
    ftot = jnp.where(ftot_raw > FTMIN_JARVIS, ftot_raw, FTMIN_JARVIS)
    gs = ftot / rsmin
    rb_leaf_w = _calc_rb_leaf(k_vis[..., None], dwat_t[..., None], ustar_tile, l_width, lai_tile)
    ga = 1.0 / jnp.where((ra_tile + rb_leaf_w) > 0.0, ra_tile + rb_leaf_w, 1.0)
    rh_ratio = q2[..., None] / jnp.where(qss_grnd[..., None] > 0.0, qss_grnd[..., None], 1.0)
    f3_disc = ga * ga + ga * gs * (4.0 * rh_ratio - 2.0) + gs * gs
    f3_raw = 0.5 * (gs - ga + _safe_sqrt(jnp.where(f3_disc > 0.0, f3_disc, 0.0))) / jnp.where(gs > 0.0, gs, 1.0)
    f3 = jnp.where(f3_raw > 1.0, 1.0, jnp.where(f3_raw > F3MIN_JARVIS, f3_raw, F3MIN_JARVIS))
    rstw_jarvis_raw = 1.0 / jnp.where(gs * f3 > 0.0, gs * f3, 1.0e-30)
    lai_safe = jnp.where(lai_tile > 0.0, lai_tile, 1.0)
    rstw_jarvis = jnp.where(
        rstw_jarvis_raw * lai_tile < rsmin,
        rsmin / lai_safe,
        rstw_jarvis_raw,
    )

    use_scaled = (lu >= 0.0) & (lai_tile > 0.0) & (grs_e < 1.0e30)
    use_jarvis = (lwmask[..., None] == 0.0) & (lai_tile > 0.0)
    return jnp.where(
        full_tile,
        grs_e,
        jnp.where(use_scaled, rstw_scaled, jnp.where(use_jarvis, rstw_jarvis, 1.0e6)),
    )


def _calc_ldry(
    sm_v1cm: jax.Array,
    sm_v5cm: jax.Array,
    sm_vsat: jax.Array,
    zsoil1: float,
) -> jax.Array:
    """Soil dry diffusion length ``Calc_ldry`` ``[m]`` (Sakaguchi & Zeng 2009 Eq. 10)."""
    vsat_s = jnp.where(sm_vsat > 0.0, sm_vsat, 1.0)
    d1 = 1.0 - sm_v1cm / vsat_s
    ldry1 = LDRY_MAX * jnp.expm1(d1 ** 5) / 1.718
    d5 = 1.0 - sm_v5cm / vsat_s
    ldry2 = zsoil1 + (LDRY_MAX - zsoil1) * jnp.expm1(d5 ** 5) / 1.718
    return jnp.where(ldry1 > zsoil1, ldry2, ldry1)


# ---------------------------------------------------------------------------
# 1. Unidirectional STAGE Gas Dry Deposition (STAGE_MOD.F GAS_X)
# ---------------------------------------------------------------------------
def stage_compute_surrogate_vd_and_hcho_bidi(
    table: StageTable,
    *,
    temp2: jax.Array,
    tempg: jax.Array,
    q2: jax.Array,
    qss_grnd: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    rs: jax.Array,
    rgrnd: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    z0: jax.Array,
    zh1: jax.Array,
    soim1: jax.Array,
    soim2: jax.Array,
    soit2: jax.Array,
    wsat: jax.Array,
    wfc: jax.Array,
    wwlt: jax.Array,
    wres: jax.Array,
    bslp: jax.Array,
    snocov: jax.Array,
    lwmask: jax.Array,
    ocean: jax.Array,
    szone: jax.Array,
    seaice: jax.Array,
    stage_lufrac: jax.Array,
    wr: jax.Array | None = None,
    rn: jax.Array | None = None,
    rc: jax.Array | None = None,
    frac_ir: jax.Array | None = None,
    zsoil1: float = 0.01,
    zsoil2: float = 0.05,
    px_lsm: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute STAGE gas surrogate ``Vd`` ``[m s^-1]`` and stomatal ``HCHO`` bidi flux ``[ppmV m s^-1]``.

    Ports CMAQ v6.0 ``STAGE_MOD.F`` (``GAS_X`` lines 369-662) and ``STAGE_FUNCTIONS.F``
    verbatim in float64 JAX with 1st- and 2nd-order AD safety (``ABFLUX=False``,
    ``HGBIDI=False``, ``SFC_HONO=False``), including the unconditional Shutter et al.
    (2024) Eq. 8 stomatal ``HCHO`` compensation point (``STAGE_MOD.F`` L578-581 & L626-648):
    ``c_stom = 3.32e-4 + 1.89e-4 * exp(0.194 * (tempg - STDTEMP - 30.0))`` ``[ppmV]``.

    Because ``c_cut = c_grnd = c_ll = 0`` for ``HCHO``, the ambient concentration ``c_atm``
    cancels identically from ``LU_Emis = max(vd * c_atm - LU_Flux, 0.0)``:
    ``LU_Emis = veg * c_stom / (Ra * Rb_leaf * Rst * denom_leaf)`` ``[ppmV m s^-1]``.

    Returns:
        Tuple ``(vd_surr, hcho_bidi_emis)``:
        - ``vd_surr``: Surrogate dry deposition velocities, shape ``(..., n_surr)`` ``[m s^-1]``.
        - ``hcho_bidi_emis``: Area-weighted stomatal ``HCHO`` upward flux ``Tile_Data%Bidi_Emis``
          for surrogate ``HCHO``, shape ``(...,)`` ``[ppmV m s^-1]`` (zero when ``HCHO`` is not
          in ``table.surr_names``).
    """
    t2 = jnp.asarray(temp2, dtype=jnp.float64)
    tg = jnp.asarray(tempg, dtype=jnp.float64)
    q = jnp.asarray(q2, dtype=jnp.float64)
    qss = jnp.asarray(qss_grnd, dtype=jnp.float64)
    ust = jnp.asarray(ustar, dtype=jnp.float64)
    ra_a = jnp.asarray(ra, dtype=jnp.float64)
    rs_a = jnp.asarray(rs, dtype=jnp.float64)
    rgr_a = jnp.asarray(rgrnd, dtype=jnp.float64)
    lai_a = jnp.asarray(lai, dtype=jnp.float64)
    veg_a = jnp.asarray(veg, dtype=jnp.float64)
    z0_a = jnp.asarray(z0, dtype=jnp.float64)
    zh1_a = jnp.asarray(zh1, dtype=jnp.float64)
    sm1 = jnp.asarray(soim1, dtype=jnp.float64)
    sm2 = jnp.asarray(soim2, dtype=jnp.float64)
    st2 = jnp.asarray(soit2, dtype=jnp.float64)
    vsat = jnp.asarray(wsat, dtype=jnp.float64)
    vfc = jnp.asarray(wfc, dtype=jnp.float64)
    vwlt = jnp.asarray(wwlt, dtype=jnp.float64)
    vres = jnp.asarray(wres, dtype=jnp.float64)
    bslp_a = jnp.where(jnp.asarray(bslp, dtype=jnp.float64) > 1.0, jnp.asarray(bslp, dtype=jnp.float64), 1.0)
    snow_a = jnp.asarray(snocov, dtype=jnp.float64)
    lw_a = jnp.asarray(lwmask, dtype=jnp.float64)
    ocn_a = jnp.asarray(ocean, dtype=jnp.float64)
    szn_a = jnp.asarray(szone, dtype=jnp.float64)
    ice_a = jnp.asarray(seaice, dtype=jnp.float64)
    lu = jnp.asarray(stage_lufrac, dtype=jnp.float64)

    # Grid-level meteorology & soil moisture (STAGE_MOD.F L370-427)
    rh_raw = 100.0 * q / jnp.where(qss > 0.0, qss, 1.0)
    rh = jnp.where(rh_raw > 100.0, 100.0, jnp.where(rh_raw > 0.0, rh_raw, 0.0))

    sm_v1cm = jnp.where(sm1 < vsat, sm1, vsat)
    sm_v1cm = jnp.where(sm_v1cm > vres, sm_v1cm, vres)
    if px_lsm:
        sm_v5cm_raw = sm_v1cm * jnp.exp((0.05 - zsoil1) * GRAV / bslp_a)
        sm_v5cm = jnp.where(sm_v5cm_raw < vsat, sm_v5cm_raw, vsat)
        sm_v5cm = jnp.where(sm_v5cm > vres, sm_v5cm, vres)
        sm_v1m = jnp.where(sm2 < vsat, sm2, vsat)
        sm_v1m = jnp.where(sm_v1m > vres, sm_v1m, vres)
    else:
        sm_v5cm = jnp.where(sm2 < vsat, sm2, vsat)
        sm_v5cm = jnp.where(sm_v5cm > vres, sm_v5cm, vres)
        sm_v1m_raw = sm_v5cm * jnp.exp((1.0 - zsoil2) * GRAV / bslp_a)
        sm_v1m = jnp.where(sm_v1m_raw < vsat, sm_v1m_raw, vsat)
        sm_v1m = jnp.where(sm_v1m > vres, sm_v1m, vres)

    vfc_safe = jnp.where(vfc > 0.0, vfc, 1.0)
    swet = jnp.where(sm_v1cm / vfc_safe > 1.0, 1.0, 0.0)
    sdry = 1.0 - swet
    snow = jnp.where(snow_a > 0.0, snow_a, 0.0)
    no_snow = 1.0 - snow
    sea_ice_flag = ~(((ocn_a + szn_a) > 0.0) & (ice_a <= 0.0))

    ctemp2 = t2 - STDTEMP
    lv = LV0 - DLVDT * ctemp2
    cp_air = CPD * (1.0 + 0.84 * q)
    tw = ((4.71e4 * cp_air / lv) - 0.870) + STDTEMP
    t_ratio_181 = _safe_pow(jnp.where(t2 > 1.0, t2 / STDTEMP, 1.0), 1.81)
    k_vis = KVIS * 1.0e-4 * t_ratio_181   # [m^2 s^-1]
    dwat_t = DWAT * 1.0e-4 * t_ratio_181  # [m^2 s^-1]

    # Tiled land-use meteorology: shape (..., 11)
    _, ustar_t, ra_t, lai_t, veg_t = _compute_tile_met(
        stage_lufrac=lu,
        grid_z0=z0_a,
        grid_zh1=zh1_a,
        grid_ustar=ust,
        grid_ra=ra_a,
        grid_lai=lai_a,
        grid_veg=veg_a,
        soit2=st2,
    )
    lwet_can = _calc_canwat_tile(veg_t, lai_t, wr=wr, q2=q, qss_grnd=qss, rn=rn, rc=rc)
    # Burkhardt et al. (2009) leaf micro-wetness floor (STAGE_MOD.F L536)
    lwet_rh = 3.68e-4 * jnp.exp(0.079 * rh)[..., None]
    lwet_t = jnp.where(lwet_rh > lwet_can, lwet_rh, lwet_can)
    ldry_t = 1.0 - lwet_t
    no_veg_t = 1.0 - veg_t

    rstw_t = _calc_rstw_tile(
        stage_lufrac=lu,
        grid_rs=rs_a,
        lai_tile=lai_t,
        ustar_tile=ustar_t,
        ra_tile=ra_t,
        rgrnd=rgr_a,
        sm_v1m=sm_v1m,
        wwlt=vwlt,
        wfc=vfc,
        temp2=t2,
        qss_grnd=qss,
        q2=q,
        lwmask=lw_a,
        k_vis=k_vis,
        dwat_t=dwat_t,
    )

    # Soil dry diffusive length & O3 soil moisture term (STAGE_FUNCTIONS.F L818-834)
    if frac_ir is not None:
        ir_a = jnp.asarray(frac_ir, dtype=jnp.float64)
        use_ir_soil = (ir_a > 0.0) & (sm_v5cm <= 0.60 * vfc)
        sm_v1cm_ir = jnp.where(use_ir_soil, (1.0 - ir_a) * sm_v1cm + ir_a * 0.60 * vfc, sm_v1cm)
        sm_v5cm_ir = jnp.where(use_ir_soil, (1.0 - ir_a) * sm_v5cm + ir_a * 0.60 * vfc, sm_v5cm)
    else:
        sm_v1cm_ir = sm_v1cm
        sm_v5cm_ir = sm_v5cm
    ldry_soil = _calc_ldry(sm_v1cm_ir, sm_v5cm_ir, vsat, zsoil1)
    vsat_s = jnp.where(vsat > 0.0, vsat, 1.0)
    soil_porosity_fac = (vsat_s * vsat_s) * _safe_pow(
        jnp.where(1.0 - vres / vsat_s > 0.0, 1.0 - vres / vsat_s, 0.0),
        2.0 + 3.0 / bslp_a,
    )

    # O3 soil dry resistance (STAGE_FUNCTIONS.F L842-844)
    sm_v10cm_raw = sm_v1cm * jnp.exp(0.09 * GRAV / bslp_a)
    sm_v10cm = jnp.where(sm_v10cm_raw < vsat, sm_v10cm_raw, vsat)
    sm_func_raw = (sm_v10cm - vwlt) / vfc_safe
    sm_func_pos = sm_func_raw > 1.0e-12
    sm_func_pow = jnp.where(sm_func_pos, _safe_pow(jnp.where(sm_func_pos, sm_func_raw, 1.0), bslp_a), 0.0)
    rgdry_o3 = 250.0 + 2000.0 * jnp.arctan(sm_func_pow) / PI_CMAQ  # (...,)

    # Species-level physical chemistry: shape (..., n_surr)
    t2_safe = jnp.where(t2 > 1.0, t2, STDTEMP)
    molwt_s = jnp.where(table.molwt > 0.0, table.molwt, 1.0)
    lebas_s = jnp.where(table.lebasm > 0.0, table.lebasm, 1.0)
    dif_t = (
        1.0e-7
        * _safe_pow(t2_safe, 1.75)[..., None]
        * jnp.sqrt(1.0 / MWAIR + 1.0 / molwt_s)
        / ((DIFF_VOL_AIR ** (1.0 / 3.0) + lebas_s ** (1.0 / 3.0)) ** 2)
    )  # (..., n_surr) [m^2 s^-1]
    scc_pr_23 = _safe_pow((k_vis[..., None] / dif_t) / PR, TWOTHIRDS)

    heff_wat = hlconst_effective(table, tw, HPLUS_H2O) * 0.08205 * tw[..., None]
    heff_ap = hlconst_effective(table, t2, HPLUS_AP)
    heff = hlconst_effective(table, t2, HPLUS_DEF) * 0.08205 * t2[..., None]
    heff_wat_s = jnp.where(heff_wat > 0.0, heff_wat, 1.0)
    heff_s = jnp.where(heff > 0.0, heff, 1.0)

    # Wet/ice/snow resistances: shape (..., n_surr)
    rx_s = jnp.where(table.rel_rx > 0.0, table.rel_rx, 1.0)
    rice = RSNOW0_STAGE * A0_STAGE / rx_s  # (n_surr,)

    tg_pos = jnp.where(tg > 1.0, tg, STDTEMP)
    rmsv = jnp.sqrt(3.0 * RGASUNIV * 1.0e3 * tg_pos[..., None] / molwt_s)
    mac_s = jnp.where(table.m_ac > 0.0, table.m_ac, 1.0)
    rawmt = RAD_WAT / dif_t + 4.0 / (rmsv * mac_s)
    rwet_warm = rawmt + rawmt / (heff_s * RAD_WAT)
    rwet_std = jnp.where((tg > STDTEMP)[..., None], rwet_warm, rice)
    rwet_cut = jnp.where(table.is_o3 & (tg > STDTEMP)[..., None], 1250.0, rwet_std)

    # Calc_Rsnow (STAGE_FUNCTIONS.F L562-602)
    dt_freeze = STDTEMP - tg
    melt_cold = 0.025 / _safe_pow(jnp.where(dt_freeze > 0.002, dt_freeze, 1.0), 1.0 / 3.0)
    melt_cold = jnp.where(melt_cold > 0.2, 0.2, jnp.where(melt_cold < 0.01, 0.01, melt_cold))
    melt_snow = jnp.where(snow > 0.0, jnp.where(dt_freeze > 0.002, melt_cold, 0.2), 0.0)[..., None]
    ice_snow = 1.0 - melt_snow
    rsnow = 1.0 / (ice_snow / rice + melt_snow / (RSNDIFF_STAGE + rwet_std))

    # Soil resistance Rg (tile-independent part): shape (..., n_surr)
    dp_soil = dif_t * soil_porosity_fac[..., None]
    rgdiff_raw = _safe_div(ldry_soil[..., None], dp_soil, eps=1.0e-30, fallback=1.0e6)
    rgdiff = jnp.where(rgdiff_raw > 1.0e-6, rgdiff_raw, 1.0e-6)
    rgdry_std = 1.0 / (1.0 / (RG0_STAGE * A0_STAGE / rx_s) + 1.0 / (rgdiff + rwet_std))
    rgdry = jnp.where(table.is_o3, rgdry_o3[..., None], rgdry_std)
    g_soil_nosnow = sdry[..., None] / rgdry + swet[..., None] / rwet_std
    rg_base = 1.0 / (no_snow[..., None] * g_soil_nosnow + snow[..., None] / rsnow)

    # Water surface resistance Rwat (uses water tile ustar_t[..., 0]): shape (..., n_surr)
    ust_wat = ustar_t[..., 0]
    ust_wat_s = jnp.where(ust_wat > 0.0, ust_wat, 1.0)
    dw25 = 13.26e-5 / ((0.8904 ** 1.14) * _safe_pow(lebas_s, 0.589))
    kvisw = 0.017 * jnp.exp(-0.025 * (tw - STDTEMP))
    dw = dw25 * (tw[..., None] * RT25INK) * (0.009025 / kvisw[..., None])
    scw_pr_23 = _safe_pow((kvisw[..., None] / jnp.where(dw > 0.0, dw, 1.0)) / PR, TWOTHIRDS)
    rwat_std = scw_pr_23 / (heff_wat_s * D3_WATER * ust_wat_s[..., None])
    kw_chang = (D3_WATER * ust_wat[..., None]) / jnp.where(scw_pr_23 > 0.0, scw_pr_23, 1.0)
    ciodide = 1.46e6 * jnp.exp(-9134.0 / tg_pos)
    qiodide = _safe_sqrt(2.0e9 * ciodide[..., None] * dw * 1.0e-4) * heff_wat
    rwat_o3_open = 1.0 / jnp.where(
        (1.75 * kw_chang + qiodide) > 0.0,
        1.75 * kw_chang + qiodide,
        1.0,
    )
    rwat = jnp.where(
        table.is_hg,
        1.0e6,
        jnp.where(table.is_o3 & (~sea_ice_flag)[..., None], rwat_o3_open, rwat_std),
    )
    rb_wat = (5.0 / ust_wat_s)[..., None] * scc_pr_23
    vd_wat = jnp.where(
        (ust_wat > 0.0)[..., None],
        1.0 / (ra_t[..., 0:1] + rb_wat + rwat),
        0.0,
    )  # (..., n_surr)

    # Land tiles (tiles 1..10, i.e. non-WATER): vectorize across (..., 10, n_surr)
    lu_land = lu[..., 1:]       # (..., 10)
    ust_l = ustar_t[..., 1:, None]    # (..., 10, 1)
    ra_l = ra_t[..., 1:, None]        # (..., 10, 1)
    lai_l = lai_t[..., 1:, None]      # (..., 10, 1)
    veg_l = veg_t[..., 1:, None]      # (..., 10, 1)
    noveg_l = no_veg_t[..., 1:, None] # (..., 10, 1)
    lwet_l = lwet_t[..., 1:, None]    # (..., 10, 1)
    ldry_l = ldry_t[..., 1:, None]    # (..., 10, 1)
    rstw_l = rstw_t[..., 1:, None]    # (..., 10, 1)
    lwidth_l = jnp.asarray(STAGE_L_WIDTH[1:], dtype=jnp.float64)[:, None]  # (10, 1)

    has_lai = lai_l > 0.0
    lai_l_s = jnp.where(has_lai, lai_l, 1.0)

    # Leaf boundary layer resistance Rb_leaf: (..., 10, n_surr)
    rb_leaf_val = _calc_rb_leaf(
        k_vis[..., None, None],
        dif_t[..., None, :],
        ust_l,
        lwidth_l,
        lai_l_s,
    )
    rb_leaf = jnp.where(has_lai, rb_leaf_val, 1.0e6)

    # Stomatal resistance Rst: (..., 10, n_surr)
    meso_inv = heff_ap[..., None, :] / 3000.0 + 100.0 * table.f0
    meso_inv_s = jnp.where(meso_inv > 1.0e-30, meso_inv, 1.0e-30)
    rst_val = rstw_l * (dwat_t[..., None, None] / dif_t[..., None, :]) + (1.0 / meso_inv_s) / lai_l_s
    rst = jnp.where(has_lai, rst_val, 1.0e6)

    # Cuticular resistance Rcut: (..., 10, n_surr)
    rcdry = RCUT0_STAGE * A0_STAGE / rx_s
    gcns = lai_l_s * (ldry_l / rcdry + lwet_l / rwet_cut[..., None, :])
    g_cut = no_snow[..., None, None] * gcns + snow[..., None, None] / rsnow[..., None, :]
    rcut = jnp.where(has_lai, 1.0 / jnp.where(g_cut > 1.0e-30, g_cut, 1.0e-30), 1.0e6)

    # Under-canopy and bare-soil total resistance Rgc / Rg: (..., 10, n_surr)
    scn = k_vis[..., None, None] / dif_t[..., None, :]

    def _rbg(lai_arg: jax.Array) -> jax.Array:
        ustg_raw = ust_l * jnp.exp(-0.5 * lai_arg)
        ustg = jnp.where(ustg_raw > 0.001, ustg_raw, 0.001)
        del0 = dif_t[..., None, :] / (KARMAN * ustg)
        del0_s = jnp.where(del0 > 1.0e-30, del0, 1.0e-30)
        return (scn - jnp.log(del0_s / 0.10)) / (KARMAN * ustg)

    rinc = ra_l * jnp.expm1(0.5 * lai_l)
    rgc = rg_base[..., None, :] + _rbg(lai_l) + rinc
    rg_bare = rg_base[..., None, :] + _rbg(jnp.zeros_like(lai_l))

    # Nemitz (2001) unidirectional canopy + bare-soil conductance (STAGE_MOD.F L615-616)
    g_leaf = 1.0 / (rb_leaf + 1.0 / (1.0 / rcut + 1.0 / rst))
    rcan = 1.0 / (g_leaf + 1.0 / rgc)
    vd_land = veg_l / (ra_l + rcan) + noveg_l / (ra_l + rg_bare)
    vd_land = jnp.where((ust_l > 0.0) & (lu_land[..., None] > 0.0), vd_land, 0.0)

    # Area-weighted sum across water (tile 0) and 10 land tiles
    vd_tot = jnp.where((lu[..., 0:1] > 0.0), lu[..., 0:1] * vd_wat, 0.0) + jnp.sum(
        lu_land[..., None] * vd_land, axis=-2
    )
    vd_out = jnp.where((ust > 0.0)[..., None], vd_tot, 0.0)

    # Unconditional CMAQ v6.0 HCHO stomatal compensation point (STAGE_MOD.F L578-581 & L626-648;
    # Shutter et al. 2024 Eq. 8, adjusted from ppb to ppm).
    # With c_cut = c_grnd = c_ll = 0, c_atm cancels identically from vd*c_atm - LU_Flux:
    #   LU_Emis = veg * c_stom / (Ra * Rb_leaf * Rst * denom_leaf)  [ppmV m s^-1]
    if "HCHO" in table.surr_names:
        i_hcho = table.surr_names.index("HCHO")
        ra_h = ra_l[..., 0]
        rbl_h = rb_leaf[..., i_hcho]
        rst_h = rst[..., i_hcho]
        rcut_h = rcut[..., i_hcho]
        rgc_h = rgc[..., i_hcho]
        veg_h = veg_l[..., 0]
        ust_h = ust_l[..., 0]
        c_stom_hcho = 3.32e-4 + 1.89e-4 * jnp.exp(0.194 * (tg_pos - STDTEMP - 30.0))
        inv_ra_h = 1.0 / ra_h
        inv_rbl_h = 1.0 / rbl_h
        inv_rst_h = 1.0 / rst_h
        inv_rcut_h = 1.0 / rcut_h
        inv_rgc_h = 1.0 / rgc_h
        denom_h = (
            inv_ra_h * inv_rbl_h
            + inv_ra_h * inv_rst_h
            + inv_ra_h * inv_rcut_h
            + inv_rbl_h * inv_rgc_h
            + inv_rbl_h * inv_rcut_h
            + inv_rbl_h * inv_rst_h
            + inv_rgc_h * inv_rst_h
            + inv_rgc_h * inv_rcut_h
        )
        lu_emis_h = veg_h * c_stom_hcho[..., None] / (ra_h * rbl_h * rst_h * denom_h)
        lu_emis_h = jnp.where((ust_h > 0.0) & (lu_land > 0.0), lu_emis_h, 0.0)
        hcho_bidi_emis = jnp.where(ust > 0.0, jnp.sum(lu_land * lu_emis_h, axis=-1), 0.0)
    else:
        hcho_bidi_emis = jnp.zeros_like(ust)

    return vd_out, hcho_bidi_emis


def stage_compute_surrogate_vd(
    table: StageTable,
    *,
    temp2: jax.Array,
    tempg: jax.Array,
    q2: jax.Array,
    qss_grnd: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    rs: jax.Array,
    rgrnd: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    z0: jax.Array,
    zh1: jax.Array,
    soim1: jax.Array,
    soim2: jax.Array,
    soit2: jax.Array,
    wsat: jax.Array,
    wfc: jax.Array,
    wwlt: jax.Array,
    wres: jax.Array,
    bslp: jax.Array,
    snocov: jax.Array,
    lwmask: jax.Array,
    ocean: jax.Array,
    szone: jax.Array,
    seaice: jax.Array,
    stage_lufrac: jax.Array,
    wr: jax.Array | None = None,
    rn: jax.Array | None = None,
    rc: jax.Array | None = None,
    frac_ir: jax.Array | None = None,
    zsoil1: float = 0.01,
    zsoil2: float = 0.05,
    px_lsm: bool = True,
) -> jax.Array:
    """Compute unidirectional STAGE gas surrogate dry deposition velocities ``[m s^-1]``.

    Wrapper around :func:`stage_compute_surrogate_vd_and_hcho_bidi` returning only ``vd_surr``.
    """
    vd_surr, _ = stage_compute_surrogate_vd_and_hcho_bidi(
        table,
        temp2=temp2,
        tempg=tempg,
        q2=q2,
        qss_grnd=qss_grnd,
        ustar=ustar,
        ra=ra,
        rs=rs,
        rgrnd=rgrnd,
        lai=lai,
        veg=veg,
        z0=z0,
        zh1=zh1,
        soim1=soim1,
        soim2=soim2,
        soit2=soit2,
        wsat=wsat,
        wfc=wfc,
        wwlt=wwlt,
        wres=wres,
        bslp=bslp,
        snocov=snocov,
        lwmask=lwmask,
        ocean=ocean,
        szone=szone,
        seaice=seaice,
        stage_lufrac=stage_lufrac,
        wr=wr,
        rn=rn,
        rc=rc,
        frac_ir=frac_ir,
        zsoil1=zsoil1,
        zsoil2=zsoil2,
        px_lsm=px_lsm,
    )
    return vd_surr


def map_stage_hcho_bidi_to_species(
    table: StageTable,
    hcho_bidi_emis: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Map STAGE stomatal ``HCHO`` upward flux ``(...,)`` to gas and NR species.

    Matches CMAQ v6.0 ``STAGE_DEFN.F`` L334-350 and ``STAGE_vdiffacmx.F`` L652-661:
    every model species mapped to the ``VD_HCHO`` / ``HCHO`` surrogate (both ``FORM``
    and ``FORM_PRIMARY`` in ``cb6r5_ae7_aq``; ``HCHO`` in ``cracmm2``/``cracmm3``)
    receives ``Tile_Data%Bidi_Emis(C, R, n_HCHO)`` unscaled by ``DEPV_FAC``.

    Returns:
        Tuple ``(bidi_gas, bidi_nr)`` with shapes ``(..., n_gas)`` and ``(..., n_nr)``
        in ``[ppmV m s^-1]``.
    """
    if table.n_surr == 0:
        lead = hcho_bidi_emis.shape
        return (
            jnp.zeros(lead + (len(table.gc_names),), dtype=jnp.float64),
            jnp.zeros(lead + (len(table.nr_names),), dtype=jnp.float64),
        )
    gc_valid = table.gc_surr_idx >= 0
    gc_idx_safe = jnp.where(gc_valid, table.gc_surr_idx, 0)
    gc_is_hcho = gc_valid & table.is_hcho[gc_idx_safe]
    bidi_gas = jnp.where(gc_is_hcho, hcho_bidi_emis[..., None], 0.0)

    nr_valid = table.nr_surr_idx >= 0
    nr_idx_safe = jnp.where(nr_valid, table.nr_surr_idx, 0)
    nr_is_hcho = nr_valid & table.is_hcho[nr_idx_safe]
    bidi_nr = jnp.where(nr_is_hcho, hcho_bidi_emis[..., None], 0.0)
    return bidi_gas, bidi_nr


def map_stage_surrogate_vd_to_species(
    table: StageTable,
    vd_surr: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Map STAGE surrogate deposition velocities ``(..., n_surr)`` to gas and NR species.

    Args:
        table: :class:`StageTable`.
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


# ---------------------------------------------------------------------------
# 2. STAGE Emerson et al. (2020) Modal Aerosol Dry Deposition (STAGE_MOD.F AERO_X)
# ---------------------------------------------------------------------------
def _e20_moment_depv(
    *,
    sc: jax.Array,
    vghat: jax.Array,
    einhat: jax.Array,
    dg: jax.Array,
    nu: jax.Array,
    ustar_t: jax.Array,
    ra_t: jax.Array,
    lai_t: jax.Array,
    veg_t: jax.Array,
    lwet_t: jax.Array,
    swet_t: jax.Array,
    stage_lufrac: jax.Array,
) -> jax.Array:
    """Compute STAGE Emerson et al. (2020) deposition velocity for one aerosol moment.

    Shapes:
        - ``sc``, ``vghat``, ``einhat``, ``dg``: ``(..., 3)`` (Aitken, Accumulation, Coarse)
        - ``nu``: ``(...,)`` ``[m^2 s^-1]``
        - ``ustar_t``, ``ra_t``, ``lai_t``, ``veg_t``, ``lwet_t``, ``swet_t``,
          ``stage_lufrac``: ``(..., 11)``

    Returns:
        Area-weighted modal deposition velocity, shape ``(..., 3)`` ``[m s^-1]``.
    """
    # Broadcast to (..., 11, 3)
    sc_e = sc[..., None, :]
    vg_e = vghat[..., None, :]
    ein_e = einhat[..., None, :]
    dg_e = dg[..., None, :]
    nu_e = nu[..., None, None]

    ust_e = ustar_t[..., :, None]
    ra_e = ra_t[..., :, None]
    lai_e = lai_t[..., :, None]
    veg_e = veg_t[..., :, None]
    lwet_e = lwet_t[..., :, None]
    swet_e = swet_t[..., :, None]
    lu_e = stage_lufrac[..., :, None]

    l_width = jnp.asarray(STAGE_L_WIDTH, dtype=jnp.float64)[:, None]  # (11, 1)
    alpha_lu = jnp.asarray(STAGE_ALPHA, dtype=jnp.float64)[:, None]   # (11, 1)

    eib = CIB_E20 * _safe_pow(sc_e, -TWOTHIRDS)

    def _rd_smooth(lai_arg: jax.Array) -> jax.Array:
        ustg_raw = ust_e * jnp.exp(-0.5 * lai_arg)
        ustg = jnp.where(ustg_raw > 0.001, ustg_raw, 0.001)
        st = vg_e * (ustg * ustg) / (GRAV * jnp.where(nu_e > 0.0, nu_e, 1.0))
        r1 = jnp.exp(-jnp.minimum(_safe_sqrt(st), 46.0))
        r1 = jnp.where(r1 > 1.0e-20, r1, 1.0e-20)
        eim = CIM_E20 * _safe_pow(st / (ALPHA_SMOOTH_E20 + st), BETA_E20)
        eff = (eib + eim) * (swet_e + (1.0 - swet_e) * r1)
        denom = 3.0 * ustg * eff
        return 1.0 / jnp.where(denom > 1.0e-30, denom, 1.0e-30)

    rd_gw = _rd_smooth(jnp.zeros_like(lai_e))

    # Vegetated canopy branch (lai > 0 and veg > 0 and l_width > 0)
    has_veg = (lai_e > 0.0) & (veg_e > 0.0) & (l_width > 0.0)
    lw_safe = jnp.where(l_width > 0.0, l_width, 1.0)
    alpha_safe = jnp.where(alpha_lu > 0.0, alpha_lu, 1.0)

    veg_ust_raw = (4.0 - (2.0 * lai_e + 4.0) * jnp.exp(-0.5 * lai_e)) * ust_e
    veg_ust = jnp.where(veg_ust_raw > 1.0e-3, veg_ust_raw, 1.0e-3)
    st_v = vg_e * ust_e / (GRAV * lw_safe)
    r1_v = jnp.exp(-jnp.minimum(_safe_sqrt(st_v), 46.0))
    r1_v = jnp.where(r1_v > 1.0e-20, r1_v, 1.0e-20)
    ein_v = CIN_E20 * _safe_pow(dg_e / lw_safe, 0.8) * ein_e
    eim_v = CIM_E20 * _safe_pow(st_v / (alpha_safe + st_v), BETA_E20)
    eff_v = (eib + ein_v + eim_v) * (lwet_e + (1.0 - lwet_e) * r1_v)
    denom_v = veg_ust * eff_v
    rd_vegl = 1.0 / jnp.where(denom_v > 1.0e-30, denom_v, 1.0e-30)

    rinc = ra_e * jnp.expm1(0.5 * lai_e)
    rd_vegg = _rd_smooth(lai_e)
    rc_can = 1.0 / (1.0 / (rinc + rd_vegg) + 1.0 / rd_vegl)

    vd_veg_tile = veg_e * _venkatram_pleim_vd_smooth(vg_e, ra_e + rc_can) + (
        1.0 - veg_e
    ) * _venkatram_pleim_vd_smooth(vg_e, ra_e + rd_gw)
    vd_bare_tile = _venkatram_pleim_vd_smooth(vg_e, ra_e + rd_gw)
    vd_tile = jnp.where(has_veg, vd_veg_tile, vd_bare_tile)
    vd_tile = jnp.where((lu_e > 0.0) & (ust_e > 0.0), vd_tile, 0.0)
    return jnp.sum(lu_e * vd_tile, axis=-2)


def stage_get_aero_depv_e20_moments(
    *,
    dg: jax.Array,
    lnsg: jax.Array,
    pdens: jax.Array,
    temp2: jax.Array,
    tempg: jax.Array,
    prsfc: jax.Array,
    dens1: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    z0: jax.Array,
    zh1: jax.Array,
    soim1: jax.Array,
    soit2: jax.Array,
    wfc: jax.Array,
    seaice: jax.Array,
    stage_lufrac: jax.Array,
    wr: jax.Array | None = None,
    q2: jax.Array | None = None,
    qss_grnd: jax.Array | None = None,
    rn: jax.Array | None = None,
    rc: jax.Array | None = None,
    match_fortran_swet_carry: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute STAGE Emerson et al. (2020) modal aerosol ``(vd_num, vd_srf, vd_mass)`` ``[m s^-1]``.

    Ports CMAQ v6.0 ``STAGE_MOD.F`` (``AERO_X``, ``STAGE_E20=.TRUE.``) and
    ``STAGE_FUNCTIONS.F`` (``aero_depv_E20``, ``RD_Veg_E20``, ``RD_Smooth_E20``)
    in float64 JAX with 1st- and 2nd-order AD safety.

    Args:
        dg: Wet geometric mean diameter, shape ``(..., 3)`` ``[m]``.
        lnsg: Natural log of geometric standard deviation ``ln(sigma_g)``, shape ``(..., 3)`` ``[1]``.
        pdens: Modal average wet particle density, shape ``(..., 3)`` ``[kg m^-3]``.
        temp2, tempg, soit2: 2-m air, skin, and layer-2 soil temperatures, shape ``(...,)`` ``[K]``.
        prsfc: Surface pressure, shape ``(...,)`` ``[Pa]``.
        dens1: Layer-1 air density, shape ``(...,)`` ``[kg m^-3]``.
        ustar: Grid friction velocity, shape ``(...,)`` ``[m s^-1]``.
        ra: Grid aerodynamic resistance, shape ``(...,)`` ``[s m^-1]``.
        lai: Grid leaf area index, shape ``(...,)`` ``[m^2 m^-2]``.
        veg: Grid vegetation fraction, shape ``(...,)`` ``[1]``.
        z0, zh1: Grid roughness length and layer-1 midpoint height, shape ``(...,)`` ``[m]``.
        soim1, wfc: Top-layer soil moisture and field capacity, shape ``(...,)`` ``[m^3 m^-3]``.
        seaice: Sea-ice fraction, shape ``(...,)`` ``[1]``.
        stage_lufrac: 11-tile STAGE land-use fractions, shape ``(..., 11)`` ``[1]``.
        wr, q2, qss_grnd, rn, rc: Optional canopy wetness inputs matching ``Calc_CanWat``.
        match_fortran_swet_carry: When ``True`` (default), reproduces ``STAGE_MOD.F``
            L982-999 where ``swet = 1 - SeaIce`` set on ``WATER`` tile ``L=1`` carries
            to subsequent warm land tiles in coastal mixed cells.

    Returns:
        Tuple ``(vd_num, vd_srf, vd_mass)``, each shape ``(..., 3)`` ``[m s^-1]``.
    """
    dg_a = jnp.asarray(dg, dtype=jnp.float64)
    lnsg_a = jnp.asarray(lnsg, dtype=jnp.float64)
    pdens_a = jnp.asarray(pdens, dtype=jnp.float64)

    t2 = jnp.asarray(temp2, dtype=jnp.float64)
    tg = jnp.asarray(tempg, dtype=jnp.float64)
    p = jnp.asarray(prsfc, dtype=jnp.float64)
    rho = jnp.asarray(dens1, dtype=jnp.float64)
    ust = jnp.asarray(ustar, dtype=jnp.float64)
    ra_a = jnp.asarray(ra, dtype=jnp.float64)
    lai_a = jnp.asarray(lai, dtype=jnp.float64)
    veg_a = jnp.asarray(veg, dtype=jnp.float64)
    z0_a = jnp.asarray(z0, dtype=jnp.float64)
    zh1_a = jnp.asarray(zh1, dtype=jnp.float64)
    sm1 = jnp.asarray(soim1, dtype=jnp.float64)
    st2 = jnp.asarray(soit2, dtype=jnp.float64)
    vfc = jnp.asarray(wfc, dtype=jnp.float64)
    ice_a = jnp.asarray(seaice, dtype=jnp.float64)
    lu = jnp.asarray(stage_lufrac, dtype=jnp.float64)

    # Air mean free path [m], dynamic & kinematic viscosity (STAGE_MOD.F L910-915)
    t2_s = jnp.where(t2 > 1.0, t2, STDTEMP)
    p_s = jnp.where(p > 1.0, p, STDATMPA)
    rho_s = jnp.where(rho > 1.0e-6, rho, 1.0)
    xlm = 6.6328e-8 * STDATMPA * t2_s / (T0_MFP * p_s)
    amu = 1.458e-6 * t2_s * jnp.sqrt(t2_s) / (t2_s + 110.4)
    nu = amu / rho_s

    # Modal moment factors (STAGE_MOD.F L918-965)
    dg_s = jnp.where(dg_a > 1.0e-12, dg_a, 1.0e-9)
    kn = (2.0 * xlm[..., None]) / dg_s
    l2sg = lnsg_a * lnsg_a
    e1 = jnp.exp(0.125 * l2sg)
    es04 = e1 ** 4
    es08 = es04 * es04
    es12 = es04 * es08
    es16 = es08 * es08
    es20 = es16 * es04
    es28 = es20 * es08
    es32 = es16 * es16
    es36 = es16 * es20
    es48 = es36 * es12
    es64 = es32 * es32

    esm12 = 1.0 / es12
    esm16 = 1.0 / es16
    esm20 = 1.0 / es20
    esm32 = 1.0 / es32

    dconst = DKBOLTZ * t2_s[..., None] / (THREEPI * amu[..., None])
    dconst1 = dconst / dg_s
    dconst2 = GRAV / (18.0 * amu[..., None])
    dconst3 = dconst2 * pdens_a * dg_s * dg_s

    dchat0 = dconst1 * (es04 + BHAT * kn * es16)
    dchat2 = dconst1 * (esm12 + BHAT * kn * esm16)
    dchat3 = dconst1 * (esm20 + BHAT * kn * esm32)

    vghat0 = dconst3 * (es16 + BHAT * kn * es04)
    vghat2 = dconst3 * (es48 + BHAT * kn * es20)
    vghat3 = dconst3 * (es64 + BHAT * kn * es28)

    einhat0 = jnp.exp(l2sg * (0.64 / 2.0))
    einhat2 = jnp.exp(l2sg * ((1.6 * 2.0 + 0.64) / 2.0))
    einhat3 = jnp.exp(l2sg * ((1.6 * 3.0 + 0.64) / 2.0))

    sc0 = nu[..., None] / jnp.where(dchat0 > 0.0, dchat0, 1.0)
    sc2 = nu[..., None] / jnp.where(dchat2 > 0.0, dchat2, 1.0)
    sc3 = nu[..., None] / jnp.where(dchat3 > 0.0, dchat3, 1.0)

    # Tiled meteorology (STAGE_MOD.F L968-1000)
    _, ustar_t, ra_t, lai_t, veg_t = _compute_tile_met(
        stage_lufrac=lu,
        grid_z0=z0_a,
        grid_zh1=zh1_a,
        grid_ustar=ust,
        grid_ra=ra_a,
        grid_lai=lai_a,
        grid_veg=veg_a,
        soit2=st2,
    )
    is_water = jnp.asarray(STAGE_IS_WATER, dtype=jnp.bool_)
    lai_t = jnp.where(is_water, 0.0, lai_t)
    veg_t = jnp.where(is_water, 0.0, veg_t)

    lwet_raw = _calc_canwat_tile(veg_t, lai_t, wr=wr, q2=q2, qss_grnd=qss_grnd, rn=rn, rc=rc)
    is_cold = (tg < STDTEMP)[..., None]
    lwet_t = jnp.where(is_water | is_cold, 0.0, lwet_raw)

    vfc_safe = jnp.where(vfc > 0.0, vfc, 1.0)
    swet_soil = jnp.where(sm1 / vfc_safe > 1.0, 1.0, 0.0)[..., None]
    swet_wat = (1.0 - ice_a)[..., None]
    if match_fortran_swet_carry:
        has_water_tile = (lu[..., 0:1] > 0.0)
        swet_land_warm = jnp.where(has_water_tile, swet_wat, swet_soil)
    else:
        swet_land_warm = swet_soil
    swet_t = jnp.where(is_water, swet_wat, jnp.where(is_cold, 0.0, swet_land_warm))

    common = dict(
        dg=dg_s,
        nu=nu,
        ustar_t=ustar_t,
        ra_t=ra_t,
        lai_t=lai_t,
        veg_t=veg_t,
        lwet_t=lwet_t,
        swet_t=swet_t,
        stage_lufrac=lu,
    )
    vd_num = _e20_moment_depv(sc=sc0, vghat=vghat0, einhat=einhat0, **common)
    vd_srf = _e20_moment_depv(sc=sc2, vghat=vghat2, einhat=einhat2, **common)
    vd_mass = _e20_moment_depv(sc=sc3, vghat=vghat3, einhat=einhat3, **common)
    return vd_num, vd_srf, vd_mass


def stage_compute_aero_depv_e20(
    table: AeroTable,
    aero_sfc: AeroState,
    *,
    temp2: jax.Array,
    tempg: jax.Array,
    prsfc: jax.Array,
    dens1: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    z0: jax.Array,
    zh1: jax.Array,
    soim1: jax.Array,
    soit2: jax.Array,
    wfc: jax.Array,
    seaice: jax.Array,
    stage_lufrac: jax.Array,
    wr: jax.Array | None = None,
    q2: jax.Array | None = None,
    qss_grnd: jax.Array | None = None,
    rn: jax.Array | None = None,
    rc: jax.Array | None = None,
    match_fortran_swet_carry: bool = True,
) -> AeroState:
    """Compute full :class:`AeroState` STAGE Emerson (2020) dry deposition velocities ``[m s^-1]``.

    Designed to be called either offline during preprocessing or **online** inside
    ``driver_3d.py`` on live layer-0 ``state.aero`` at every synchronization step.
    Diagnoses wet modal parameters via ``getpar(table, aero_sfc, fixed_sg=False)``
    matching CMAQ ``STAGE_MOD.F`` L900-907.

    Args:
        table: Static :class:`AeroTable`.
        aero_sfc: Layer-0 :class:`AeroState` with leading shape ``(...,)``:
            ``mass: (..., n_aerospc, 3) [ug m^-3]``, ``num: (..., 3) [# m^-3]``,
            ``srf: (..., 3) [m^2 m^-3]``.
        temp2..rc: Surface meteorology arrays, shape ``(...,)`` and
            ``stage_lufrac: (..., 11) [1]``.

    Returns:
        :class:`AeroState` ``aero_vd`` with shapes ``mass: (..., n_aerospc, 3)``,
        ``num: (..., 3)``, ``srf: (..., 3)`` in ``[m s^-1]`` (zero for inactive
        species-mode slots where ``table.mode_present`` is False).
    """
    params = getpar(table, aero_sfc, fixed_sg=False)
    vd_num, vd_srf, vd_mass = stage_get_aero_depv_e20_moments(
        dg=params.dg,
        lnsg=params.lnsg,
        pdens=params.dens,
        temp2=temp2,
        tempg=tempg,
        prsfc=prsfc,
        dens1=dens1,
        ustar=ustar,
        ra=ra,
        lai=lai,
        veg=veg,
        z0=z0,
        zh1=zh1,
        soim1=soim1,
        soit2=soit2,
        wfc=wfc,
        seaice=seaice,
        stage_lufrac=stage_lufrac,
        wr=wr,
        q2=q2,
        qss_grnd=qss_grnd,
        rn=rn,
        rc=rc,
        match_fortran_swet_carry=match_fortran_swet_carry,
    )
    present = jnp.asarray(table.mode_present, dtype=jnp.bool_)
    vd_mass_full = jnp.where(
        present,
        jnp.broadcast_to(vd_mass[..., None, :], aero_sfc.mass.shape),
        0.0,
    )
    return AeroState(mass=vd_mass_full, num=vd_num, srf=vd_srf)


# ---------------------------------------------------------------------------
# 3. CMAQ v6.0 STAGE Bidirectional NH3 Exchange (NH3_BIDI_MOD.F + STAGE_MOD.F)
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "gamma1",
        "gamma2",
        "nh3_bidi_emis",
        "nh3_bidi_emis_ag",
        "nh3_bidi_emis_bio",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class AbfluxState:
    """Prognostic soil ammonium pools and cumulative bidirectional NH3 emissions.

    Registered as a JAX PyTree attached optionally to ``State3D.abflux_state``.
    Persists ``gamma1``/``gamma2`` across sync steps, hours, and restarts while
    accumulating bidirectional NH3 emissions (reset/differenced per hour in
    ``HourlyStepOutput`` matching ``State3D.ddep``/``nr_ddep``).

    Attributes:
        gamma1: Soil layer-1 (1 cm) emission potential ``[NH4+]/[H+]``, shape
            ``(ny, nx)`` ``[dimensionless]``.
        gamma2: Soil layer-2 (5 cm) emission potential ``[NH4+]/[H+]``, shape
            ``(ny, nx)`` ``[dimensionless]``.
        nh3_bidi_emis: Cumulative gross upward bidirectional NH3 emission,
            shape ``(ny, nx)`` ``[ppmV * m]``.
        nh3_bidi_emis_ag: Cumulative agricultural (``AG``) upward bidirectional
            NH3 emission, shape ``(ny, nx)`` ``[ppmV * m]``.
        nh3_bidi_emis_bio: Cumulative biogenic (non-``AG``) upward bidirectional
            NH3 emission, shape ``(ny, nx)`` ``[ppmV * m]``.
    """

    gamma1: jax.Array
    gamma2: jax.Array
    nh3_bidi_emis: jax.Array
    nh3_bidi_emis_ag: jax.Array
    nh3_bidi_emis_bio: jax.Array

    @classmethod
    def from_gammas(cls, gamma1: jax.Array, gamma2: jax.Array) -> AbfluxState:
        """Construct an :class:`AbfluxState` with zero cumulative NH3 emissions."""
        g1 = jnp.asarray(gamma1, dtype=jnp.float64)
        g2 = jnp.asarray(gamma2, dtype=jnp.float64)
        return cls(
            gamma1=g1,
            gamma2=g2,
            nh3_bidi_emis=jnp.zeros_like(g1, dtype=jnp.float64),
            nh3_bidi_emis_ag=jnp.zeros_like(g1, dtype=jnp.float64),
            nh3_bidi_emis_bio=jnp.zeros_like(g1, dtype=jnp.float64),
        )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "rs",
        "rgrnd",
        "lwmask",
        "soit1",
        "soim2",
        "wsat",
        "wwlt",
        "wres",
        "bslp",
        "snocov",
        "q2",
        "qss_grnd",
        "mhp1",
        "mhp2",
        "bds1",
        "bds2",
        "knit1",
        "knit2",
        "frac_ag",
        "frac_ir",
        "c_gam",
        "delta_gamma1_day",
        "delta_gamma2_day",
        "apply_daily_fert",
        "rstomi",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class StageBidiMet2D:
    """Hourly met + daily EPIC/BELD4 soil forcing for online STAGE NH3 BIDI.

    Attached optionally to ``Met3D.stage_bidi_met`` alongside
    ``Met3D.stage_aero_met`` so ``vdiff_3d_step`` can evaluate online
    :func:`stage_nh3_bidi_step` per sync step with zero multi-hour/multi-day
    recompilation.

    Attributes:
        rs: Bulk stomatal resistance, shape ``(ny, nx)`` ``[s m^-1]``.
        rgrnd: Downward shortwave radiation at ground, shape ``(ny, nx)`` ``[W m^-2]``.
        lwmask: Land-water mask (``0`` = water, else land), shape ``(ny, nx)`` ``[1]``.
        soit1: Top-layer (1 cm) soil temperature, shape ``(ny, nx)`` ``[K]``.
        soim2: Deep-layer volumetric soil moisture, shape ``(ny, nx)`` ``[m^3 m^-3]``.
        wsat, wwlt, wres: Soil saturation, wilting point, residual water,
            shape ``(ny, nx)`` ``[m^3 m^-3]``.
        bslp: Campbell soil retention slope, shape ``(ny, nx)`` ``[1]``.
        snocov: Snow cover fraction, shape ``(ny, nx)`` ``[1]``.
        q2, qss_grnd: 2-m and surface saturation water vapor mixing ratios,
            shape ``(ny, nx)`` ``[kg kg^-1]``.
        mhp1, mhp2: Crop-weighted molar soil ``[H+]`` in layers 1 and 2,
            shape ``(ny, nx)`` ``[mol L^-1]``.
        bds1, bds2: Crop-weighted agricultural soil bulk density in layers 1 and 2
            (floored to ``1.6`` when ``< 1.0``), shape ``(ny, nx)`` ``[kg L^-1]``.
        knit1, knit2: Daily EPIC nitrification rates in layers 1 and 2,
            shape ``(ny, nx)`` ``[day^-1]``.
        frac_ag: Total BELD4 agricultural crop area fraction, shape ``(ny, nx)`` ``[1]``.
        frac_ir: Irrigated fraction of agricultural land, shape ``(ny, nx)`` ``[1]``.
        c_gam: Seasonal Canadian soil gamma fallback, shape ``()`` ``[1]``.
        delta_gamma1_day, delta_gamma2_day: Daily fertilizer + mineralization
            additive increment ``fagam / frac_ag`` applied at day boundaries
            (Day 2+ ``INIT_MEDC_1`` restart equivalent), shape ``(ny, nx)`` ``[1]``.
        apply_daily_fert: Traced boolean scalar flag, shape ``()`` ``[bool]``:
            ``True`` on the first hour of Day 2+ (``hour = 24, 48, ...``),
            ``False`` on hour 0 and intra-day hours.
    """

    rs: jax.Array
    rgrnd: jax.Array
    lwmask: jax.Array
    soit1: jax.Array
    soim2: jax.Array
    wsat: jax.Array
    wwlt: jax.Array
    wres: jax.Array
    bslp: jax.Array
    snocov: jax.Array
    q2: jax.Array
    qss_grnd: jax.Array
    mhp1: jax.Array
    mhp2: jax.Array
    bds1: jax.Array
    bds2: jax.Array
    knit1: jax.Array
    knit2: jax.Array
    frac_ag: jax.Array
    frac_ir: jax.Array
    c_gam: jax.Array
    delta_gamma1_day: jax.Array
    delta_gamma2_day: jax.Array
    apply_daily_fert: jax.Array
    # MCIP RSTOMI [m s^-1]; when present Rs = 1/RSTOMI is formed after time interpolation
    # (CMAQ ASX_DATA_MOD.F interpolates the conductance), else `rs` is used.
    rstomi: jax.Array | None = None


def canadian_c_gam_from_jdate(jdate: int) -> float:
    """Return CMAQ ``NH3_BIDI_MOD.F`` L125-146 Canadian fertilizer factor ``C_gam``.

    Matches CMAQ v6.0 ``Select Case( jdate )`` verbatim (note that 7-digit
    ``YYYYDDD`` dates such as ``2022182`` fall into ``Case Default -> 630.0``
    in untouched CMAQ v6.0, whereas 3-digit day-of-year values match the
    monthly lookup table).
    """
    d = int(jdate)
    if 60 <= d <= 90:
        return 811.5
    if 91 <= d <= 120:
        return 3447.3
    if 121 <= d <= 151:
        return 8702.8
    if 152 <= d <= 181:
        return 1269.3
    if 182 <= d <= 212:
        return 667.1
    if 213 <= d <= 243:
        return 704.2
    if 244 <= d <= 273:
        return 811.5
    if 274 <= d <= 304:
        return 1376.7
    if 305 <= d <= 334:
        return 1079.6
    return 630.0


def init_nh3_bidi_epic_np(
    *,
    beld_ag_pct: np.ndarray,
    phs1: np.ndarray,
    phs2: np.ndarray,
    nh4ps1: np.ndarray,
    nh4ps2: np.ndarray,
    nit1: np.ndarray,
    nit2: np.ndarray,
    l1_on: np.ndarray,
    l2_on: np.ndarray,
    bdc1: np.ndarray,
    bdc2: np.ndarray,
    gmn: np.ndarray | None = None,
    f1_nh4: np.ndarray | None = None,
    f2_nh4: np.ndarray | None = None,
    l1_on_yest: np.ndarray | None = None,
    l2_on_yest: np.ndarray | None = None,
    f1_on: np.ndarray | None = None,
    f2_on: np.ndarray | None = None,
    jdate: int = 2022182,
    medc_avail: bool = False,
    gamma1_prev: np.ndarray | None = None,
    gamma2_prev: np.ndarray | None = None,
    beld_names: Sequence[str] = BELD4_E2C_NAMES,
) -> dict[str, np.ndarray | float]:
    """Aggregate 42-crop EPIC + BELD4 fields matching ``NH3_BIDI_MOD.F`` ``Init_NH3_Bidi``.

    Args:
        beld_ag_pct: BELD4 agricultural crop percentages, shape ``(e2c_cats, ny, nx)`` ``[%]``.
        phs1, phs2: EPIC layer 1 & 2 soil pH (``L1_PH``, ``L2_PH``), shape ``(e2c_cats, ny, nx)`` ``[1]``.
        nh4ps1, nh4ps2: EPIC layer 1 & 2 soil NH4 (``L1_NH3``, ``L2_NH3``), shape ``(e2c_cats, ny, nx)`` ``[kg ha^-1]``.
        nit1, nit2: EPIC layer 1 & 2 nitrification (``L1_NITR``, ``L2_NITR``), shape ``(e2c_cats, ny, nx)`` ``[kg ha^-1]``.
        l1_on, l2_on: EPIC layer 1 & 2 organic N (``L1_ON``, ``L2_ON``), shape ``(e2c_cats, ny, nx)`` ``[kg ha^-1]``.
        bdc1, bdc2: EPIC layer 1 & 2 soil bulk density (``L1_BD``, ``L2_BD``), shape ``(e2c_cats, ny, nx)`` ``[t m^-3]``.
        gmn: Optional EPIC gross N mineralization (``GMN``), shape ``(e2c_cats, ny, nx)`` ``[kg ha^-1]``.
        f1_nh4, f2_nh4: Optional EPIC applied fertilizer NH3 (``L1_ANH3``, ``L2_ANH3``),
            used for Day-2+ restart increments (``medc_avail=True``), shape ``(e2c_cats, ny, nx)`` ``[kg ha^-1]``.
        l1_on_yest, l2_on_yest, f1_on, f2_on: Optional legacy (non-GMN) mineralization inputs.
        jdate: Simulation date (``YYYYDDD`` or ``DDD``) for ``C_gam``.
        medc_avail: ``False`` for Day-1 cold start (``NH3_BIDI_MOD.F`` L216-292);
            ``True`` for Day-2+ restart/daily increment (``NH3_BIDI_MOD.F`` L293-374).
        gamma1_prev, gamma2_prev: Previous day's ``gamma1``/``gamma2`` when ``medc_avail=True``
            (optional; if omitted, ``gamma1``/``gamma2`` equal ``delta_gamma1_day``/``delta_gamma2_day``
            before adding to live state).
        beld_names: Ordered crop names of length ``e2c_cats`` (default :data:`BELD4_E2C_NAMES`).

    Returns:
        Dictionary of 2D float64 arrays ``(ny, nx)`` (plus scalar ``c_gam``):
        ``gamma1``, ``gamma2``, ``delta_gamma1_day``, ``delta_gamma2_day``,
        ``mhp1``, ``mhp2``, ``bds1``, ``bds2``, ``knit1``, ``knit2``,
        ``frac_ag``, ``frac_ir``, ``c_gam``.
    """
    beld_ag = 0.01 * np.asarray(beld_ag_pct, dtype=np.float64)
    n_cats, ny, nx = beld_ag.shape

    def _clean_nonneg(arr: np.ndarray | None) -> np.ndarray:
        if arr is None:
            return np.zeros((n_cats, ny, nx), dtype=np.float64)
        out = np.asarray(arr, dtype=np.float64).copy()
        out = np.where(np.isnan(out) | (out < 0.0), 0.0, out)
        return out

    nit1_c = _clean_nonneg(nit1)
    nit2_c = _clean_nonneg(nit2)
    f1_in = _clean_nonneg(f1_nh4)
    f2_in = _clean_nonneg(f2_nh4)
    nh4_1 = _clean_nonneg(nh4ps1)
    nh4_2 = _clean_nonneg(nh4ps2)

    p1 = np.asarray(phs1, dtype=np.float64).copy()
    p2 = np.asarray(phs2, dtype=np.float64).copy()
    p1 = np.where(np.isnan(p1), 0.0, p1)
    p2 = np.where(np.isnan(p2), 0.0, p2)

    on1 = np.asarray(l1_on, dtype=np.float64)
    on2 = np.asarray(l2_on, dtype=np.float64)
    bd1 = np.asarray(bdc1, dtype=np.float64)
    bd2 = np.asarray(bdc2, dtype=np.float64)

    l1_min = np.zeros((n_cats, ny, nx), dtype=np.float64)
    l2_min = np.zeros((n_cats, ny, nx), dtype=np.float64)
    if not medc_avail:
        if gmn is not None:
            gmn_a = np.asarray(gmn, dtype=np.float64)
            denom = on1 + on2
            m1 = (gmn_a > 0.0) & (on1 > 0.0)
            m2 = (gmn_a > 0.0) & (on2 > 0.0)
            l1_min = np.where(m1, gmn_a * on1 / np.where(m1, denom, 1.0), 0.0)
            l2_min = np.where(m2, gmn_a * on2 / np.where(m2, denom, 1.0), 0.0)
        f1_eff = nit1_c / 0.95 + l1_min
        f2_eff = nit2_c / 0.95 + l2_min
    else:
        if gmn is not None:
            gmn_a = np.asarray(gmn, dtype=np.float64)
            m_both = (gmn_a > 0.0) & (on1 > 0.0) & (on2 > 0.0)
            denom = np.where(m_both, on1 + on2, 1.0)
            l1_min = np.where(m_both, gmn_a * on1 / denom, 0.0)
            l2_min = np.where(m_both, gmn_a * on2 / denom, 0.0)
        elif l1_on_yest is not None and l2_on_yest is not None and f1_on is not None and f2_on is not None:
            l1_min = np.clip(
                np.asarray(l1_on_yest, dtype=np.float64) - on1 - np.asarray(f1_on, dtype=np.float64),
                0.0,
                0.3,
            )
            l2_min = np.clip(
                np.asarray(l2_on_yest, dtype=np.float64) - on2 - np.asarray(f2_on, dtype=np.float64),
                0.0,
                0.3,
            )
        f1_eff = f1_in + l1_min
        f2_eff = f2_in + l2_min

    # Crop-weighted aggregation (NH3_BIDI_MOD.F L244-292 / L325-373)
    valid = (p1 > 4.0) & (p1 < 9.0) & (beld_ag > 0.0)
    h1 = np.where(valid, np.power(10.0, -np.where(valid, p1, 7.0)), 1.0)
    h2 = np.where(valid, np.power(10.0, -np.where(valid, p2, 7.0)), 1.0)
    w = np.where(valid, beld_ag, 0.0)

    frac_ag = np.sum(beld_ag, axis=0)
    ir_mask = np.array(["_ir" in name for name in beld_names], dtype=bool)[:, None, None]
    frac_ir = np.sum(np.where(ir_mask, beld_ag, 0.0), axis=0)

    mhp1 = np.sum(w * h1, axis=0)
    mhp2 = np.sum(w * h2, axis=0)
    bds1 = np.sum(w * bd1, axis=0)
    bds2 = np.sum(w * bd2, axis=0)
    knit1_sum = np.sum(w * nit1_c, axis=0)
    knit2_sum = np.sum(w * nit2_c, axis=0)
    nh4_g1 = np.sum(w * nh4_1, axis=0)
    nh4_g2 = np.sum(w * nh4_2, axis=0)
    fagam1 = np.sum(_ABFLUX_CONVL1 * f1_eff / h1 * w, axis=0)
    fagam2 = np.sum(_ABFLUX_CONVL2 * f2_eff / h2 * w, axis=0)

    has_ag = frac_ag > 0.0
    fag_s = np.where(has_ag, frac_ag, 1.0)

    mhp1 = np.where(has_ag, mhp1 / fag_s, 0.0)
    mhp2 = np.where(has_ag, mhp2 / fag_s, 0.0)
    bds1 = np.where(has_ag, bds1 / fag_s, 0.0)
    bds2 = np.where(has_ag, bds2 / fag_s, 0.0)
    frac_ir = np.where(has_ag, frac_ir / fag_s, 0.0)
    bds1 = np.where(bds1 < 1.0, 1.6, bds1)
    bds2 = np.where(bds2 < 1.0, 1.6, bds2)

    delta_gamma1_day = np.where(has_ag, fagam1 / fag_s, 0.0)
    delta_gamma2_day = np.where(has_ag, fagam2 / fag_s, 0.0)

    if not medc_avail:
        gam1_raw = np.sum(_ABFLUX_CONVL1 * nh4_1 / h1 * w, axis=0)
        gam2_raw = np.sum(_ABFLUX_CONVL2 * nh4_2 / h2 * w, axis=0)
        gamma1 = np.where(has_ag, np.maximum((gam1_raw + fagam1) / fag_s, _ABFLUX_GAM_FLOOR), 0.0)
        gamma2 = np.where(has_ag, np.maximum((gam2_raw + fagam2) / fag_s, _ABFLUX_GAM_FLOOR), 0.0)
    else:
        g1_p = np.zeros((ny, nx), dtype=np.float64) if gamma1_prev is None else np.asarray(gamma1_prev, dtype=np.float64)
        g2_p = np.zeros((ny, nx), dtype=np.float64) if gamma2_prev is None else np.asarray(gamma2_prev, dtype=np.float64)
        gamma1 = np.where(has_ag, np.maximum(g1_p + delta_gamma1_day, _ABFLUX_GAM_FLOOR), g1_p)
        gamma2 = np.where(has_ag, np.maximum(g2_p + delta_gamma2_day, _ABFLUX_GAM_FLOOR), g2_p)

    # Zero mismatched cells (NH3_BIDI_MOD.F L277-280 / L358-361)
    bad_mhp = (mhp1 == 0.0) | (mhp2 == 0.0)
    gamma1 = np.where(bad_mhp, 0.0, gamma1)
    gamma2 = np.where(bad_mhp, 0.0, gamma2)
    delta_gamma1_day = np.where(bad_mhp, 0.0, delta_gamma1_day)
    delta_gamma2_day = np.where(bad_mhp, 0.0, delta_gamma2_day)

    max_knit = -np.log(0.5)
    denom_k1 = np.where(nh4_g1 > 0.0, nh4_g1 + knit1_sum, 1.0)
    denom_k2 = np.where(nh4_g2 > 0.0, nh4_g2 + knit2_sum, 1.0)
    knit1 = np.where(
        nh4_g1 > 0.0,
        np.minimum(-np.log(np.where(nh4_g1 > 0.0, nh4_g1 / denom_k1, 1.0)), max_knit),
        0.0,
    )
    knit2 = np.where(
        nh4_g2 > 0.0,
        np.minimum(-np.log(np.where(nh4_g2 > 0.0, nh4_g2 / denom_k2, 1.0)), max_knit),
        0.0,
    )

    return {
        "gamma1": gamma1,
        "gamma2": gamma2,
        "delta_gamma1_day": delta_gamma1_day,
        "delta_gamma2_day": delta_gamma2_day,
        "mhp1": mhp1,
        "mhp2": mhp2,
        "bds1": bds1,
        "bds2": bds2,
        "knit1": knit1,
        "knit2": knit2,
        "frac_ag": frac_ag,
        "frac_ir": frac_ir,
        "c_gam": float(canadian_c_gam_from_jdate(jdate)),
    }


def apply_daily_abflux_fert(
    abflux_state: AbfluxState,
    bidi_met: StageBidiMet2D,
) -> AbfluxState:
    """Apply Day-2+ daily EPIC fertilizer + mineralization increment without recompilation.

    Mirrors ``NH3_BIDI_MOD.F`` L344-361 (``MEDC_AVAIL=.TRUE.``) using traced
    ``jnp.where`` on ``bidi_met.apply_daily_fert`` so hour-0, intra-day hours,
    and day-boundary hours (``hour = 24, 48, ...``) share one compiled XLA graph.

    Args:
        abflux_state: Current :class:`AbfluxState` with ``gamma1``, ``gamma2``
            of shape ``(ny, nx)`` ``[1]``.
        bidi_met: Hourly :class:`StageBidiMet2D` carrying ``apply_daily_fert``
            (scalar ``[bool]``), ``delta_gamma1_day``/``delta_gamma2_day``,
            ``frac_ag``, ``mhp1``, and ``mhp2`` of shape ``(ny, nx)``.

    Returns:
        Updated :class:`AbfluxState` with daily increments applied iff
        ``bidi_met.apply_daily_fert`` is ``True``.
    """
    apply_flag = jnp.asarray(bidi_met.apply_daily_fert, dtype=jnp.bool_)
    has_ag = bidi_met.frac_ag > 0.0
    valid_mhp = (bidi_met.mhp1 > 0.0) & (bidi_met.mhp2 > 0.0)

    g1_cand = jnp.where(
        has_ag,
        jnp.maximum(abflux_state.gamma1 + bidi_met.delta_gamma1_day, _ABFLUX_GAM_FLOOR),
        abflux_state.gamma1,
    )
    g2_cand = jnp.where(
        has_ag,
        jnp.maximum(abflux_state.gamma2 + bidi_met.delta_gamma2_day, _ABFLUX_GAM_FLOOR),
        abflux_state.gamma2,
    )
    g1_day = jnp.where(valid_mhp, g1_cand, 0.0)
    g2_day = jnp.where(valid_mhp, g2_cand, 0.0)

    g1_out = jnp.where(apply_flag, g1_day, abflux_state.gamma1)
    g2_out = jnp.where(apply_flag, g2_day, abflux_state.gamma2)
    return AbfluxState(
        gamma1=g1_out,
        gamma2=g2_out,
        nh3_bidi_emis=abflux_state.nh3_bidi_emis,
        nh3_bidi_emis_ag=abflux_state.nh3_bidi_emis_ag,
        nh3_bidi_emis_bio=abflux_state.nh3_bidi_emis_bio,
    )


def _one_minus_exp_neg_over_u(u: jax.Array) -> jax.Array:
    """Smooth ``(1 - exp(-u)) / u`` for 1st/2nd-order AD (~1e-14 accuracy across ``u = 0.1``)."""
    small = jnp.abs(u) <= 1.0e-1
    u_safe = jnp.where(small, 1.0, u)
    exact = -jnp.expm1(-u_safe) / u_safe
    taylor = (
        1.0
        + u
        * (
            -0.5
            + u
            * (
                1.0 / 6.0
                + u
                * (
                    -1.0 / 24.0
                    + u
                    * (
                        1.0 / 120.0
                        + u
                        * (
                            -1.0 / 720.0
                            + u
                            * (
                                1.0 / 5040.0
                                + u
                                * (
                                    -1.0 / 40320.0
                                    + u
                                    * (
                                        1.0 / 362880.0
                                        + u * (-1.0 / 3628800.0 + u / 39916800.0)
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    return jnp.where(small, taylor, exact)


def _solve_soil_sorption_gamma(
    gam: jax.Array,
    mhp: jax.Array,
    bd: jax.Array,
    w_soil: jax.Array,
    ka: jax.Array,
) -> jax.Array:
    """Solve Venterea (2015) / Alnosour (2020) soil NH4+ sorption quadratic (NH3_BIDI_MOD.F L483-526).

    Uses cancellation-free Citardauq form for ``coef_b >= 0`` and standard root
    for ``coef_b < 0`` with double-where guards for 1st- and 2nd-order AD safety.

    Args:
        gam: Total soil emission potential ``[NH4+]/[H+]``, shape ``(...,)`` ``[1]``.
        mhp: Soil molar ``[H+]``, shape ``(...,)`` ``[mol L^-1]``.
        bd: Soil bulk density, shape ``(...,)`` ``[kg L^-1]``.
        w_soil: Volumetric soil moisture, shape ``(...,)`` ``[m^3 m^-3]``.
        ka: Temperature-dependent NH4+ acid dissociation constant, shape ``(...,)`` ``[mol L^-1]``.

    Returns:
        Soil-solution emission potential ``[NHx_sol]/[H+]``, shape ``(...,)`` ``[1]``.
    """
    mhp_s = jnp.where(mhp > 1.0e-30, mhp, 1.0e-7)
    bd_s = jnp.where(bd > 1.0e-30, bd, 1.6)
    cg = w_soil / bd_s
    mnh4 = gam * mhp_s / bd_s * _ABFLUX_MOLN * 1.0e3
    fac = 1.0 + ka / mhp_s
    coef_a = cg * fac
    coef_b = _ABFLUX_MAX_SORP + cg * _ABFLUX_HALF_SOL * fac - mnh4
    coef_c = -_ABFLUX_HALF_SOL * mnh4
    disc = coef_b * coef_b - 4.0 * coef_a * coef_c
    sqrt_disc = _safe_sqrt(disc, eps=0.0)
    nh4_pos = _safe_div(-2.0 * coef_c, coef_b + sqrt_disc, eps=1.0e-30, fallback=0.0)
    nh4_neg = _safe_div(-coef_b + sqrt_disc, 2.0 * coef_a, eps=1.0e-30, fallback=0.0)
    nh4_sol = jnp.where(coef_b >= 0.0, nh4_pos, nh4_neg)
    nh3_sol = nh4_sol * ka / mhp_s
    return (nh4_sol + nh3_sol) * 1.0e-3 / _ABFLUX_MOLN / mhp_s


def _nh3_hlconst_effective(temp: jax.Array, hplus: float) -> jax.Array:
    """Effective Henry's Law constant ``[M atm^-1]`` for NH3 matching ``hlconst.F`` L92, 677-682."""
    return hlconst_from_params(
        jnp.asarray([_NH3_HL_A], dtype=jnp.float64),
        jnp.asarray([_NH3_HL_E], dtype=jnp.float64),
        jnp.asarray([DISSOC_BASE], dtype=jnp.int32),
        jnp.asarray([_NH3_HL_B1], dtype=jnp.float64),
        jnp.asarray([_NH3_HL_D1], dtype=jnp.float64),
        jnp.asarray([_NH3_HL_B2], dtype=jnp.float64),
        jnp.asarray([_NH3_HL_D2], dtype=jnp.float64),
        temp,
        hplus,
    )[..., 0]


def stage_nh3_bidi_step(
    *,
    c_nh3: jax.Array,
    gamma1: jax.Array,
    gamma2: jax.Array,
    dt_sec: float | jax.Array,
    dens1: jax.Array,
    temp2: jax.Array,
    tempg: jax.Array,
    q2: jax.Array,
    qss_grnd: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    rs: jax.Array,
    rgrnd: jax.Array,
    lai: jax.Array,
    veg: jax.Array,
    z0: jax.Array,
    zh1: jax.Array,
    soim1: jax.Array,
    soim2: jax.Array,
    soit1: jax.Array,
    soit2: jax.Array,
    wsat: jax.Array,
    wfc: jax.Array,
    wwlt: jax.Array,
    wres: jax.Array,
    bslp: jax.Array,
    snocov: jax.Array,
    lwmask: jax.Array,
    ocean: jax.Array,
    szone: jax.Array,
    seaice: jax.Array,
    stage_lufrac: jax.Array,
    mhp1: jax.Array,
    mhp2: jax.Array,
    bds1: jax.Array,
    bds2: jax.Array,
    knit1: jax.Array,
    knit2: jax.Array,
    frac_ag: jax.Array,
    frac_ir: jax.Array,
    c_gam: float | jax.Array = 630.0,
    wr: jax.Array | None = None,
    rn: jax.Array | None = None,
    rc: jax.Array | None = None,
    zsoil1: float = 0.01,
    zsoil2: float = 0.05,
    px_lsm: bool = True,
    molwt_nh3: float = 17.0,
    vd_fac_nh3: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute one online CMAQ v6.0 STAGE NH3 bidirectional step (``GAS_X`` + ``NH3_BIDI_MOD``).

    Ports untouched CMAQ v6.0 ``STAGE_MOD.F`` (``GAS_X`` for ``NH3`` with ``ABFLUX=.TRUE.``)
    and ``NH3_BIDI_MOD.F`` (``Get_NH3_Comp`` + ``Calc_Nitrif``) to float64 JAX with
    1st- and 2nd-order AD safety across zero-crop, ocean, dry-soil, and zero-wind cells.

    Args:
        c_nh3: Layer-1 ambient NH3 mixing ratio, shape ``(...,)`` ``[ppmV]``.
        gamma1, gamma2: Prognostic soil layer-1/2 NH3 emission potentials
            ``[NH4+]/[H+]``, shape ``(...,)`` ``[1]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.
        dens1: Layer-1 air mass density, shape ``(...,)`` ``[kg m^-3]``.
        temp2, tempg, soit1, soit2: Temperatures, shape ``(...,)`` ``[K]``.
        q2, qss_grnd: 2-m and surface saturation water vapor mixing ratios,
            shape ``(...,)`` ``[kg kg^-1]``.
        ustar: Friction velocity, shape ``(...,)`` ``[m s^-1]``.
        ra, rs: Aerodynamic and bulk stomatal resistances, shape ``(...,)`` ``[s m^-1]``.
        rgrnd: Surface shortwave radiation, shape ``(...,)`` ``[W m^-2]``.
        lai, veg, snocov, lwmask, ocean, szone, seaice: Surface properties, shape ``(...,)`` ``[1]``.
        z0, zh1: Roughness length and layer-1 midpoint height, shape ``(...,)`` ``[m]``.
        soim1, soim2, wsat, wfc, wwlt, wres: Volumetric soil moisture/hydraulics,
            shape ``(...,)`` ``[m^3 m^-3]``.
        bslp: Campbell soil retention slope, shape ``(...,)`` ``[1]``.
        stage_lufrac: 11-tile STAGE land-use fractions, shape ``(..., 11)`` ``[1]``.
        mhp1, mhp2: Soil molar ``[H+]``, shape ``(...,)`` ``[mol L^-1]``.
        bds1, bds2: Soil bulk density, shape ``(...,)`` ``[kg L^-1]``.
        knit1, knit2: Daily EPIC nitrification rates, shape ``(...,)`` ``[day^-1]``.
        frac_ag, frac_ir: Agricultural and irrigated fractions, shape ``(...,)`` ``[1]``.
        c_gam: Canadian soil gamma fallback, shape ``()`` ``[1]``.
        wr, rn, rc: Optional canopy wetness ``[m]`` and rainfall ``[cm]``.
        zsoil1, zsoil2: Soil layer thicknesses ``[m]`` (default ``0.01``, ``0.05``).
        px_lsm: Use PX-LSM soil moisture profile (default ``True``).
        molwt_nh3: NH3 molecular weight ``[g mol^-1]`` (``NR_cb6r5_ae7_aq.nml``: ``17.0``).
        vd_fac_nh3: Dry-deposition scaling factor (default ``1.0``).

    Returns:
        Tuple ``(vd_nh3, bidi_emis, bidi_emis_ag, bidi_emis_bio, gamma1_new, gamma2_new)``:
        - ``vd_nh3``: Area-weighted NH3 deposition velocity, shape ``(...,)`` ``[m s^-1]``.
        - ``bidi_emis``: Total gross upward NH3 bidirectional emission flux,
          shape ``(...,)`` ``[ppmV m s^-1]``.
        - ``bidi_emis_ag``: Agricultural (``AG``) upward NH3 emission flux,
          shape ``(...,)`` ``[ppmV m s^-1]``.
        - ``bidi_emis_bio``: Biogenic (non-``AG``) upward NH3 emission flux,
          shape ``(...,)`` ``[ppmV m s^-1]``.
        - ``gamma1_new``, ``gamma2_new``: Updated soil NH3 emission potentials,
          shape ``(...,)`` ``[1]``.
    """
    c_nh3_a = jnp.asarray(c_nh3, dtype=jnp.float64)
    g1 = jnp.asarray(gamma1, dtype=jnp.float64)
    g2 = jnp.asarray(gamma2, dtype=jnp.float64)
    dt = jnp.asarray(dt_sec, dtype=jnp.float64)
    dens1_a = jnp.asarray(dens1, dtype=jnp.float64)
    t2 = jnp.asarray(temp2, dtype=jnp.float64)
    tg = jnp.asarray(tempg, dtype=jnp.float64)
    q = jnp.asarray(q2, dtype=jnp.float64)
    qss = jnp.asarray(qss_grnd, dtype=jnp.float64)
    ust = jnp.asarray(ustar, dtype=jnp.float64)
    ra_a = jnp.asarray(ra, dtype=jnp.float64)
    rs_a = jnp.asarray(rs, dtype=jnp.float64)
    rgr_a = jnp.asarray(rgrnd, dtype=jnp.float64)
    lai_a = jnp.asarray(lai, dtype=jnp.float64)
    veg_a = jnp.asarray(veg, dtype=jnp.float64)
    z0_a = jnp.asarray(z0, dtype=jnp.float64)
    zh1_a = jnp.asarray(zh1, dtype=jnp.float64)
    sm1 = jnp.asarray(soim1, dtype=jnp.float64)
    sm2 = jnp.asarray(soim2, dtype=jnp.float64)
    st1 = jnp.asarray(soit1, dtype=jnp.float64)
    st2 = jnp.asarray(soit2, dtype=jnp.float64)
    vsat = jnp.asarray(wsat, dtype=jnp.float64)
    vfc = jnp.asarray(wfc, dtype=jnp.float64)
    vwlt = jnp.asarray(wwlt, dtype=jnp.float64)
    vres = jnp.asarray(wres, dtype=jnp.float64)
    bslp_raw = jnp.asarray(bslp, dtype=jnp.float64)
    bslp_a = jnp.where(bslp_raw > 1.0, bslp_raw, 1.0)
    snow_a = jnp.asarray(snocov, dtype=jnp.float64)
    lw_a = jnp.asarray(lwmask, dtype=jnp.float64)
    lu = jnp.asarray(stage_lufrac, dtype=jnp.float64)
    mhp1_a = jnp.asarray(mhp1, dtype=jnp.float64)
    mhp2_a = jnp.asarray(mhp2, dtype=jnp.float64)
    bds1_a = jnp.asarray(bds1, dtype=jnp.float64)
    bds2_a = jnp.asarray(bds2, dtype=jnp.float64)
    knit1_a = jnp.asarray(knit1, dtype=jnp.float64)
    knit2_a = jnp.asarray(knit2, dtype=jnp.float64)
    fag = jnp.asarray(frac_ag, dtype=jnp.float64)
    fir = jnp.asarray(frac_ir, dtype=jnp.float64)
    cgam = jnp.asarray(c_gam, dtype=jnp.float64)
    # Silence unused ocean/szone/seaice (not needed for NH3 Rwat, kept for API parity)
    _ = (ocean, szone, seaice)

    # 1. Grid meteorology & NH3 physical chemistry (STAGE_MOD.F L370-462)
    rh_raw = 100.0 * q / jnp.where(qss > 0.0, qss, 1.0)
    rh = jnp.where(rh_raw > 100.0, 100.0, jnp.where(rh_raw > 0.0, rh_raw, 0.0))

    sm_v1cm = jnp.where(sm1 < vsat, sm1, vsat)
    sm_v1cm = jnp.where(sm_v1cm > vres, sm_v1cm, vres)
    if px_lsm:
        sm_v5cm_raw = sm_v1cm * jnp.exp((0.05 - zsoil1) * GRAV / bslp_a)
        sm_v5cm = jnp.where(sm_v5cm_raw < vsat, sm_v5cm_raw, vsat)
        sm_v5cm = jnp.where(sm_v5cm > vres, sm_v5cm, vres)
        sm_v1m = jnp.where(sm2 < vsat, sm2, vsat)
        sm_v1m = jnp.where(sm_v1m > vres, sm_v1m, vres)
    else:
        sm_v5cm = jnp.where(sm2 < vsat, sm2, vsat)
        sm_v5cm = jnp.where(sm_v5cm > vres, sm_v5cm, vres)
        sm_v1m_raw = sm_v5cm * jnp.exp((1.0 - zsoil2) * GRAV / bslp_a)
        sm_v1m = jnp.where(sm_v1m_raw < vsat, sm_v1m_raw, vsat)
        sm_v1m = jnp.where(sm_v1m > vres, sm_v1m, vres)

    vfc_safe = jnp.where(vfc > 0.0, vfc, 1.0)
    swet = jnp.where(sm_v1cm / vfc_safe > 1.0, 1.0, 0.0)
    sdry = 1.0 - swet
    snow = jnp.where(snow_a > 0.0, snow_a, 0.0)
    no_snow = 1.0 - snow

    ctemp2 = t2 - STDTEMP
    lv = LV0 - DLVDT * ctemp2
    cp_air = CPD * (1.0 + 0.84 * q)
    tw = ((4.71e4 * cp_air / lv) - 0.870) + STDTEMP
    t_ratio_181 = _safe_pow(jnp.where(t2 > 1.0, t2 / STDTEMP, 1.0), 1.81)
    k_vis = KVIS * 1.0e-4 * t_ratio_181
    dwat_t = DWAT * 1.0e-4 * t_ratio_181

    t2_safe = jnp.where(t2 > 1.0, t2, STDTEMP)
    dif_t = (
        1.0e-7
        * _safe_pow(t2_safe, 1.75)
        * np.sqrt(1.0 / MWAIR + 1.0 / molwt_nh3)
        / ((DIFF_VOL_AIR ** (1.0 / 3.0) + _NH3_LEBASM ** (1.0 / 3.0)) ** 2)
    )
    scc_pr_23 = _safe_pow((k_vis / dif_t) / PR, TWOTHIRDS)

    heff_wat = _nh3_hlconst_effective(tw, HPLUS_H2O) * 0.08205 * tw
    heff_ap = _nh3_hlconst_effective(t2, HPLUS_AP)
    heff = _nh3_hlconst_effective(t2, HPLUS_DEF) * 0.08205 * t2
    heff_wat_s = jnp.where(heff_wat > 0.0, heff_wat, 1.0)
    heff_s = jnp.where(heff > 0.0, heff, 1.0)

    # 2. Tiled meteorology & resistances for NH3 (STAGE_MOD.F L491-590)
    _, ustar_t, ra_t, lai_t, veg_t = _compute_tile_met(
        stage_lufrac=lu,
        grid_z0=z0_a,
        grid_zh1=zh1_a,
        grid_ustar=ust,
        grid_ra=ra_a,
        grid_lai=lai_a,
        grid_veg=veg_a,
        soit2=st2,
    )
    lwet_can = _calc_canwat_tile(veg_t, lai_t, wr=wr, q2=q, qss_grnd=qss, rn=rn, rc=rc)
    lwet_rh = 3.68e-4 * jnp.exp(0.079 * rh)[..., None]
    lwet_t = jnp.where(lwet_rh > lwet_can, lwet_rh, lwet_can)
    ldry_t = 1.0 - lwet_t
    no_veg_t = 1.0 - veg_t

    rstw_t = _calc_rstw_tile(
        stage_lufrac=lu,
        grid_rs=rs_a,
        lai_tile=lai_t,
        ustar_tile=ustar_t,
        ra_tile=ra_t,
        rgrnd=rgr_a,
        sm_v1m=sm_v1m,
        wwlt=vwlt,
        wfc=vfc,
        temp2=t2,
        qss_grnd=qss,
        q2=q,
        lwmask=lw_a,
        k_vis=k_vis,
        dwat_t=dwat_t,
    )

    # Soil resistance Rg base with irrigated moisture adjustment (STAGE_FUNCTIONS.F L818-850)
    use_ir_rg = (fir > 0.0) & (sm_v5cm <= 0.60 * vfc)
    sm_v1cm_ir = jnp.where(use_ir_rg, (1.0 - fir) * sm_v1cm + fir * 0.60 * vfc, sm_v1cm)
    sm_v5cm_ir = jnp.where(use_ir_rg, (1.0 - fir) * sm_v5cm + fir * 0.60 * vfc, sm_v5cm)
    ldry_soil = _calc_ldry(sm_v1cm_ir, sm_v5cm_ir, vsat, zsoil1)

    vsat_s = jnp.where(vsat > 0.0, vsat, 1.0)
    soil_porosity_fac = (vsat_s * vsat_s) * _safe_pow(
        jnp.where(1.0 - vres / vsat_s > 0.0, 1.0 - vres / vsat_s, 0.0),
        2.0 + 3.0 / bslp_a,
    )
    rice = RSNOW0_STAGE * A0_STAGE / _NH3_REL_RX
    tg_pos = jnp.where(tg > 1.0, tg, STDTEMP)
    rmsv = jnp.sqrt(3.0 * RGASUNIV * 1.0e3 * tg_pos / molwt_nh3)
    rawmt = RAD_WAT / dif_t + 4.0 / (rmsv * _NH3_M_AC)
    rwet_warm = rawmt + rawmt / (heff_s * RAD_WAT)
    rwet_std = jnp.where(tg > STDTEMP, rwet_warm, rice)

    dt_freeze = STDTEMP - tg
    melt_cold = 0.025 / _safe_pow(jnp.where(dt_freeze > 0.002, dt_freeze, 1.0), 1.0 / 3.0)
    melt_cold = jnp.where(melt_cold > 0.2, 0.2, jnp.where(melt_cold < 0.01, 0.01, melt_cold))
    melt_snow = jnp.where(snow > 0.0, jnp.where(dt_freeze > 0.002, melt_cold, 0.2), 0.0)
    rsnow = 1.0 / ((1.0 - melt_snow) / rice + melt_snow / (RSNDIFF_STAGE + rwet_std))

    dp_soil = dif_t * soil_porosity_fac
    rgdiff_raw = _safe_div(ldry_soil, dp_soil, eps=1.0e-30, fallback=1.0e6)
    rgdiff = jnp.where(rgdiff_raw > 1.0e-6, rgdiff_raw, 1.0e-6)
    rgdry = 1.0 / (1.0 / (RG0_STAGE * A0_STAGE / _NH3_REL_RX) + 1.0 / (rgdiff + rwet_std))
    rg_base = 1.0 / (no_snow * (sdry / rgdry + swet / rwet_std) + snow / rsnow)

    # Water tile resistance & Vd (c_wat = 0 for NH3)
    ust_wat = ustar_t[..., 0]
    ust_wat_s = jnp.where(ust_wat > 0.0, ust_wat, 1.0)
    dw25 = 13.26e-5 / ((0.8904 ** 1.14) * (_NH3_LEBASM ** 0.589))
    kvisw = 0.017 * jnp.exp(-0.025 * (tw - STDTEMP))
    dw = dw25 * (tw * RT25INK) * (0.009025 / kvisw)
    scw_pr_23 = _safe_pow((kvisw / jnp.where(dw > 0.0, dw, 1.0)) / PR, TWOTHIRDS)
    rwat = scw_pr_23 / (heff_wat_s * D3_WATER * ust_wat_s)
    rb_wat = (5.0 / ust_wat_s) * scc_pr_23
    vd_wat = jnp.where(ust_wat > 0.0, 1.0 / (ra_t[..., 0] + rb_wat + rwat), 0.0)

    # Land tiles (1..10 -> 10 tiles)
    lu_land = lu[..., 1:]       # (..., 10)
    ust_l = ustar_t[..., 1:]
    ra_l = ra_t[..., 1:]
    lai_l = lai_t[..., 1:]
    veg_l = veg_t[..., 1:]
    noveg_l = no_veg_t[..., 1:]
    lwet_l = lwet_t[..., 1:]
    ldry_l = ldry_t[..., 1:]
    rstw_l = rstw_t[..., 1:]
    lwidth_l = jnp.asarray(STAGE_L_WIDTH[1:], dtype=jnp.float64)

    has_lai = lai_l > 0.0
    lai_l_s = jnp.where(has_lai, lai_l, 1.0)
    rb_leaf = jnp.where(
        has_lai,
        _calc_rb_leaf(k_vis[..., None], dif_t[..., None], ust_l, lwidth_l, lai_l_s),
        1.0e6,
    )
    meso_inv = heff_ap[..., None] / 3000.0 + 100.0 * _NH3_F0
    meso_inv_s = jnp.where(meso_inv > 1.0e-30, meso_inv, 1.0e-30)
    rst = jnp.where(
        has_lai,
        rstw_l * (dwat_t[..., None] / dif_t[..., None]) + (1.0 / meso_inv_s) / lai_l_s,
        1.0e6,
    )
    rcdry = RCUT0_STAGE * A0_STAGE / _NH3_REL_RX
    gcns = lai_l_s * (ldry_l / rcdry + lwet_l / rwet_std[..., None])
    g_cut = no_snow[..., None] * gcns + snow[..., None] / rsnow[..., None]
    rcut = jnp.where(has_lai, 1.0 / jnp.where(g_cut > 1.0e-30, g_cut, 1.0e-30), 1.0e6)

    scn = k_vis[..., None] / dif_t[..., None]

    def _rbg(lai_arg: jax.Array) -> jax.Array:
        ustg_raw = ust_l * jnp.exp(-0.5 * lai_arg)
        ustg = jnp.where(ustg_raw > 0.001, ustg_raw, 0.001)
        del0 = dif_t[..., None] / (KARMAN * ustg)
        del0_s = jnp.where(del0 > 1.0e-30, del0, 1.0e-30)
        return (scn - jnp.log(del0_s / 0.10)) / (KARMAN * ustg)

    rinc = ra_l * jnp.expm1(0.5 * lai_l)
    rgc = rg_base[..., None] + _rbg(lai_l) + rinc
    rg_bare = rg_base[..., None] + _rbg(jnp.zeros_like(lai_l))

    # 3. Get_NH3_Comp across 10 land tiles (NH3_BIDI_MOD.F L435-550)
    if px_lsm:
        bslp_comp = jnp.where(bslp_raw > 1.0e-30, bslp_raw, 1.0)
        w5cm_0 = sm1 * jnp.exp(0.04 * GRAV / bslp_comp)
        w5cm_0 = jnp.where(w5cm_0 < vsat, w5cm_0, vsat)
        w5cm_0 = jnp.where(w5cm_0 > vres, w5cm_0, vres)
    else:
        w5cm_0 = jnp.where(sm2 < vsat, sm2, vsat)
        w5cm_0 = jnp.where(w5cm_0 > vres, w5cm_0, vres)

    use_ir_comp = (fir > 0.0) & (sm2 <= 0.60 * vfc)
    wg_ir_raw = jnp.where(use_ir_comp, (1.0 - fir) * sm1 + fir * 0.60 * vfc, sm1)
    w5cm = jnp.where(use_ir_comp, (1.0 - fir) * w5cm_0 + fir * 0.60 * vfc, w5cm_0)
    wg_ir = jnp.where(wg_ir_raw < vsat, wg_ir_raw, vsat)
    wg_ir = jnp.where(wg_ir > vres, wg_ir, vres)

    d_moist = jnp.where(1.0 - wg_ir / vsat_s > 0.0, 1.0 - wg_ir / vsat_s, 0.0)
    d5 = d_moist * d_moist * d_moist * d_moist * d_moist
    ldry1 = 0.02 * jnp.expm1(d5) / 1.718

    st1_s = jnp.where(st1 > 1.0, st1, STDTEMP)
    a1 = (161512.0 / st1_s) * jnp.power(10.0, -4507.11 / st1_s) * 24.5e6  # [ppmV]
    ka = 5.68853e-10 * jnp.exp(-6248.151 * (1.0 / st1_s - 1.0 / 298.15))

    # Agricultural tile (STAGE_AG_IDX = 5 -> index 4 in the 10 land tiles)
    g1_zero = g1 == 0.0
    g2_zero = g2 == 0.0
    g1_eff = jnp.where(g1_zero, cgam, g1)
    mhp1_eff = jnp.where(g1_zero, 1.0e-7, mhp1_a)
    bd1_eff = jnp.where(g1_zero, 1.6, bds1_a)
    g2_eff = jnp.where(g2_zero, cgam, g2)
    mhp2_eff = jnp.where(g2_zero, 1.0e-7, mhp2_a)
    bd2_eff = jnp.where(g2_zero, 1.6, bds2_a)

    cnh3g1_ag = _solve_soil_sorption_gamma(g1_eff, mhp1_eff, bd1_eff, wg_ir, ka)
    cnh3g2_ag = _solve_soil_sorption_gamma(g2_eff, mhp2_eff, bd2_eff, w5cm, ka)
    nh3_st_ag_massad = a1 * (g2_eff * 1.0e-7 * w5cm * _ABFLUX_MOLN * zsoil2 * 1.0e4 * 12.3 + 20.3)

    # All 10 land tiles compensation points: shape (..., 10)
    gam_st_land = jnp.asarray(STAGE_NH3_GAM_ST[1:], dtype=jnp.float64)
    gam_grnd_land = jnp.asarray(STAGE_NH3_GAM_GRND[1:], dtype=jnp.float64)
    is_ag_land = jnp.asarray(STAGE_IS_AG[1:], dtype=jnp.bool_)

    wg_ir_s = jnp.where(wg_ir > 1.0e-30, wg_ir, 1.0)
    w5cm_s = jnp.where(w5cm > 1.0e-30, w5cm, 1.0)
    cnh3ll1_nonag = jnp.minimum(gam_grnd_land / wg_ir_s[..., None], _ABFLUX_MAXGAM)
    cnh3g1_nonag = jnp.minimum(_ABFLUX_GAM_SOIL / wg_ir_s[..., None], _ABFLUX_MAXGAM)
    cnh3g2_nonag = jnp.minimum(_ABFLUX_GAM_SOIL / w5cm_s[..., None], _ABFLUX_MAXGAM)

    cnh3ll1_raw = jnp.where(is_ag_land, cnh3g1_ag[..., None], cnh3ll1_nonag)
    cnh3g1_raw = jnp.where(is_ag_land, cnh3g1_ag[..., None], cnh3g1_nonag)
    cnh3g2_raw = jnp.where(is_ag_land, cnh3g2_ag[..., None], cnh3g2_nonag)

    cnh3ll1 = a1[..., None] * jnp.where(cnh3ll1_raw > 0.01, cnh3ll1_raw, 0.01)
    cnh3g1 = a1[..., None] * jnp.where(cnh3g1_raw > 0.01, cnh3g1_raw, 0.01)
    cnh3g2 = a1[..., None] * jnp.where(cnh3g2_raw > 0.01, cnh3g2_raw, 0.01)

    c_stom_base = a1[..., None] * gam_st_land
    c_stom_ag = jnp.where(
        nh3_st_ag_massad > a1 * STAGE_NH3_GAM_ST[STAGE_AG_IDX],
        nh3_st_ag_massad,
        a1 * STAGE_NH3_GAM_ST[STAGE_AG_IDX],
    )
    c_stom = jnp.where(is_ag_land, c_stom_ag[..., None], c_stom_base)

    use_l1 = ldry1 <= zsoil1
    c_grnd = jnp.where(use_l1[..., None], cnh3g1, cnh3g2)
    c_ll = jnp.where(use_l1[..., None], cnh3ll1, cnh3g2)

    # 4. Nemitz (2001) canopy compensation point & fluxes (STAGE_MOD.F L596-660)
    c_atm = jnp.where(c_nh3_a > 1.0e-30, c_nh3_a, 1.0e-30)
    c_atm_l = c_atm[..., None]

    inv_ra = 1.0 / ra_l
    inv_rbl = 1.0 / rb_leaf
    inv_rst = 1.0 / rst
    inv_rcut = 1.0 / rcut
    inv_rgc = 1.0 / rgc

    denom_leaf = (
        inv_ra * inv_rbl
        + inv_ra * inv_rst
        + inv_ra * inv_rcut
        + inv_rbl * inv_rgc
        + inv_rbl * inv_rcut
        + inv_rbl * inv_rst
        + inv_rgc * inv_rst
        + inv_rgc * inv_rcut
    )
    num_leaf = (
        c_atm_l * (inv_ra * inv_rbl)
        + c_stom * (inv_ra * inv_rst + inv_rbl * inv_rst + inv_rgc * inv_rst)
        + c_ll * (inv_rbl * inv_rgc)
    )
    c_leaf = num_leaf / denom_leaf
    c_z0 = (c_atm_l * inv_ra + c_leaf * inv_rbl + c_ll * inv_rgc) / (inv_ra + inv_rbl + inv_rgc)

    lu_flux = veg_l * (c_atm_l - c_z0) * inv_ra + noveg_l * (c_atm_l - c_grnd) / (ra_l + rg_bare)
    g_leaf = 1.0 / (rb_leaf + 1.0 / (inv_rcut + inv_rst))
    rcan = 1.0 / (g_leaf + inv_rgc)
    vd_land_raw = veg_l / (ra_l + rcan) + noveg_l / (ra_l + rg_bare)

    tile_active = (ust_l > 0.0) & (lu_land > 0.0)
    vd_land = jnp.where(tile_active, vd_land_raw, 0.0)
    has_comp = (c_stom > 0.0) | (c_grnd > 0.0) | (c_ll > 0.0)
    lu_emis_raw = vd_land_raw * c_atm_l - lu_flux
    lu_emis = jnp.where(tile_active & has_comp & (lu_emis_raw > 0.0), lu_emis_raw, 0.0)

    # Tile-weighted Vd and bidirectional emissions (STAGE_MOD.F L636-659)
    vd_tot = (
        jnp.where(lu[..., 0] > 0.0, lu[..., 0] * vd_wat, 0.0)
        + jnp.sum(lu_land * vd_land, axis=-1)
    ) * vd_fac_nh3
    vd_nh3 = jnp.where(ust > 0.0, vd_tot, 0.0)

    bidi_emis_ag = jnp.where(ust > 0.0, jnp.sum(jnp.where(is_ag_land, lu_land * lu_emis, 0.0), axis=-1), 0.0)
    bidi_emis_bio = jnp.where(ust > 0.0, jnp.sum(jnp.where(~is_ag_land, lu_land * lu_emis, 0.0), axis=-1), 0.0)
    bidi_emis = bidi_emis_ag + bidi_emis_bio

    # Agricultural soil flux (STAGE_MOD.F L621-624: NOT multiplied by frac_lu)
    ag_lidx = STAGE_AG_IDX - 1  # index 4 in 10 land tiles
    lu_ag = lu_land[..., ag_lidx]
    has_lu_ag = (lu_ag > 0.0) & (ust > 0.0)
    soil_flux_ag = jnp.where(
        tile_active[..., ag_lidx],
        veg_l[..., ag_lidx] * (c_ll[..., ag_lidx] - c_z0[..., ag_lidx]) * inv_rgc[..., ag_lidx]
        + noveg_l[..., ag_lidx] * (c_grnd[..., ag_lidx] - c_atm) / (ra_l[..., ag_lidx] + rg_bare[..., ag_lidx]),
        0.0,
    )

    # 5. Calc_Nitrif soil ammonium pool update (NH3_BIDI_MOD.F L557-674)
    # Inactive layer decays unconditionally inside Calc_Nitrif (matching Fortran L594/600 quirk).
    g2_inactive = jnp.where(has_lu_ag, g2 * jnp.exp(-knit2_a * dt), g2)
    g1_inactive = jnp.where(has_lu_ag, g1 * jnp.exp(-knit1_a * dt), g1)

    gam_act_raw = jnp.where(use_l1, g1, g2)
    gam_act = jnp.where(gam_act_raw > _ABFLUX_GAM_FLOOR, gam_act_raw, _ABFLUX_GAM_FLOOR)
    mhp_act = jnp.where(use_l1, mhp1_a, mhp2_a)
    knit_act = jnp.where(use_l1, knit1_a, knit2_a)
    zsoil_act = jnp.where(use_l1, zsoil1, zsoil2)

    do_nitrif = has_lu_ag & (mhp_act > 0.0) & (fag >= 1.0e-3)
    mhp_act_s = jnp.where(do_nitrif, mhp_act, 1.0e-7)
    dens1_s = jnp.where(dens1_a > 1.0e-30, dens1_a, 1.18)
    mv_air = MWAIR / dens1_s  # [L mol^-1]
    nh3_flux = soil_flux_ag * 1.0e-6 / mv_air / zsoil_act  # [mol L^-1 s^-1]
    mnhx = gam_act * mhp_act_s
    kn_nitr = knit_act / 86400.0  # [s^-1]

    # Deposition branch (nh3_flux < 0): smooth (1 - exp(-u)) / u continuation as Kn -> 0
    u_dep = kn_nitr * dt
    mnhx_dep_upd = mnhx * jnp.exp(-u_dep) - nh3_flux * dt * _one_minus_exp_neg_over_u(u_dep)
    mnhx_dep = jnp.where(kn_nitr > 0.0, mnhx_dep_upd, mnhx)

    # Evasion branch (nh3_flux >= 0): smooth double-where guard preventing log(<=0)
    mnhx_s = jnp.where(mnhx > 1.0e-30, mnhx, 1.0)
    ev_ratio_raw = jnp.where(nh3_flux > 0.0, nh3_flux / mnhx_s, 0.0)
    ev_ratio = jnp.where(ev_ratio_raw < 1.0 - 1.0e-12, ev_ratio_raw, 1.0 - 1.0e-12)
    kvs = -jnp.log1p(-ev_ratio)
    kn_ev = kn_nitr + kvs
    mnhx_ev = jnp.where(kn_ev > 0.0, mnhx * jnp.exp(-kn_ev * dt), mnhx)

    mnhx_new = jnp.where(nh3_flux < 0.0, mnhx_dep, mnhx_ev)
    gam_act_new = jnp.where(do_nitrif, mnhx_new / mhp_act_s, gam_act_raw)

    gamma1_new = jnp.where(use_l1, gam_act_new, g1_inactive)
    gamma2_new = jnp.where(use_l1, g2_inactive, gam_act_new)

    return vd_nh3, bidi_emis, bidi_emis_ag, bidi_emis_bio, gamma1_new, gamma2_new


# ---------------------------------------------------------------------------
# Per-sync-step (online) STAGE gas deposition velocities
# ---------------------------------------------------------------------------
#
# CMAQ v6.0 calls ``GET_DEPV`` every synchronization step at the step midpoint
# (``STAGE_vdiffproc.F`` L413) from met linearly interpolated in time
# (``ASX_DATA_MOD.F`` ``GET_MET``; ``RADYNI``/``RSTOMI`` are interpolated as
# conductances and inverted afterwards). Computing ``Vd`` once per hour and
# interpolating it lowers SO2/NH3-like ``Vd`` by 3-4 % in the evening and
# morning transition hours (12SE1, July 2022). ``StageGasMet2D`` carries the
# hourly STAGE inputs on ``Met3D`` so the driver evaluates ``Vd`` (and the
# stomatal HCHO bidi flux) per step via :func:`stage_online_gas_vd`.


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "temp2",
        "tempg",
        "q2",
        "prsfc",
        "ustar",
        "radyni",
        "rstomi",
        "rgrnd",
        "lai",
        "veg",
        "z0",
        "soim1",
        "soim2",
        "soit2",
        "wsat",
        "wfc",
        "wwlt",
        "wres",
        "bslp",
        "snocov",
        "lwmask",
        "ocean",
        "szone",
        "seaice",
        "stage_lufrac",
        "table",
        "wr",
        "rn",
        "rc",
        "frac_ir",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class StageGasMet2D:
    """Hourly STAGE gas-deposition inputs for per-sync-step ``Vd`` (``Met3D.stage_gas_met``).

    All 2D fields have shape ``(ny, nx)``; ``stage_lufrac`` is ``(ny, nx, 11)``.
    ``radyni``/``rstomi`` are MCIP conductances ``[m s^-1]`` (CMAQ interpolates
    these, then inverts with ``COND_MIN``/``RESIST_MAX``); soil hydraulic
    parameters, land use and ``table`` are static. ``wr``/``rn``/``rc`` are canopy
    water ``[m]`` and hourly rain ``[cm]``; ``frac_ir`` is the EPIC irrigated
    fraction (all optional).
    """

    temp2: jax.Array
    tempg: jax.Array
    q2: jax.Array
    prsfc: jax.Array
    ustar: jax.Array
    radyni: jax.Array
    rstomi: jax.Array
    rgrnd: jax.Array
    lai: jax.Array
    veg: jax.Array
    z0: jax.Array
    soim1: jax.Array
    soim2: jax.Array
    soit2: jax.Array
    wsat: jax.Array
    wfc: jax.Array
    wwlt: jax.Array
    wres: jax.Array
    bslp: jax.Array
    snocov: jax.Array
    lwmask: jax.Array
    ocean: jax.Array
    szone: jax.Array
    seaice: jax.Array
    stage_lufrac: jax.Array
    table: StageTable
    wr: jax.Array | None = None
    rn: jax.Array | None = None
    rc: jax.Array | None = None
    frac_ir: jax.Array | None = None


def stage_online_gas_vd(
    sgm: StageGasMet2D,
    zh1: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """STAGE gas ``Vd`` and stomatal HCHO bidi flux at one sync step from interpolated inputs.

    Args:
        sgm: Time-interpolated :class:`StageGasMet2D`.
        zh1: Layer-1 mid-height at the same time, shape ``(ny, nx)`` ``[m]``.

    Returns:
        ``(vd_gas (ny, nx, n_gas), vd_nr (ny, nx, n_nr))`` ``[m s^-1]`` and
        ``(hcho_gas (ny, nx, n_gas), hcho_nr (ny, nx, n_nr))`` ``[ppmV m s^-1]``.
    """
    from .m3dry import compute_mcip_surface_rh_and_resistances

    qss, _, ra, rs = compute_mcip_surface_rh_and_resistances(
        sgm.temp2, sgm.tempg, sgm.q2, sgm.prsfc, radyni=sgm.radyni, rstomi=sgm.rstomi
    )
    vd_surr, hcho = stage_compute_surrogate_vd_and_hcho_bidi(
        sgm.table,
        temp2=sgm.temp2,
        tempg=sgm.tempg,
        q2=sgm.q2,
        qss_grnd=qss,
        ustar=sgm.ustar,
        ra=ra,
        rs=rs,
        rgrnd=sgm.rgrnd,
        lai=sgm.lai,
        veg=sgm.veg,
        z0=sgm.z0,
        zh1=zh1,
        soim1=sgm.soim1,
        soim2=sgm.soim2,
        soit2=sgm.soit2,
        wsat=sgm.wsat,
        wfc=sgm.wfc,
        wwlt=sgm.wwlt,
        wres=sgm.wres,
        bslp=sgm.bslp,
        snocov=sgm.snocov,
        lwmask=sgm.lwmask,
        ocean=sgm.ocean,
        szone=sgm.szone,
        seaice=sgm.seaice,
        stage_lufrac=sgm.stage_lufrac,
        wr=sgm.wr,
        rn=sgm.rn,
        rc=sgm.rc,
        frac_ir=sgm.frac_ir,
    )
    vd_gas, vd_nr = map_stage_surrogate_vd_to_species(sgm.table, vd_surr)
    hc_gas, hc_nr = map_stage_hcho_bidi_to_species(sgm.table, hcho)
    return vd_gas, vd_nr, hc_gas, hc_nr
