"""Parsers for CMAQ inline photolysis data tables (`CSQY_DATA` and `PHOT_OPTICS.dat`).

Parses CMAQ v6.0 ASCII photolysis cross-section/quantum-yield tables
(`CSQY_DATA_<mech>`) and optical-property lookup tables (`PHOT_OPTICS.dat`)
into immutable JAX PyTrees (`PhotTable` and `OpticsTable`) registered with
`jax.tree_util.register_dataclass`.

Units follow CMAQ's inline photolysis conventions (`CSQY_DATA.F`, `PHOT_MOD.F`):
- Wavelengths (`wl_start`, `wl_eff`, `wl_end`): `[nm]`
- Extraterrestrial solar photon flux (`fext`): `[photons cm^-2 s^-1]`
- Reference temperatures (`temp_ref`, `temp_o3_strat`): `[K]`
- Absorption & Rayleigh cross sections (`cs_ref`, `xo3cs`, `srayl`): `[cm^2]`
- Quantum yields (`qy_ref`): `[dimensionless]`
- Cloud mass extinction (`cld_beta_lwc`, `liq_ext`, `ice_ext`): `[m^2 g^-1]`
  (equivalently `[m^-1 / (g m^-3)]`)
- Cloud droplet radii (`radius_liquid`) and ice effective diameters
  (`diameter_ice`): `[um]`
- Asymmetry factors, co-albedos, delta-transmission, refractive indices,
  and surface albedos: `[dimensionless]`
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import gzip
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ._cmaq_data import resolve_cmaq_file
from .mechparse.ir import Mechanism

DEFAULT_CSQY_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/CSQY_DATA_cb6r5_ae7_aq")
DEFAULT_OPTICS_PATH = resolve_cmaq_file("phot/inline/PHOT_OPTICS.dat")
_DEFAULT_OMI_RAW = resolve_cmaq_file("phot/inline/omi_cmaq_2005through2024_27x27.dat")
DEFAULT_OMI_PATH = (
    _DEFAULT_OMI_RAW
    if _DEFAULT_OMI_RAW.is_file()
    else resolve_cmaq_file("phot/inline/omi_cmaq_2005through2024_27x27.dat.gz")
)
DEFAULT_SEAS_STRAT_O3_PATH = resolve_cmaq_file("phot/inline/seas_strat_o3_min.npz")
_SEAS_STRAT_MBAR_PER_PA: float = 9.86923267e-3  # Exact SEAS_STRAT_O3_MIN.F L2458 (1000 / STDATMPA)

# CMAQ CSQY_DATA.F density/pressure adjustment codes (0..19)
ADJ_NONE = 0
ADJ_ACETALDEHYDE = 1
ADJ_HIGHER_ALDEHYDES = 2
ADJ_METHYL_VINYL_KETONE = 3
ADJ_METHYL_ACROLEIN = 4
ADJ_METHYL_ETHYL_KETONE = 5
ADJ_METHYL_GLYOXAL_IUPAC04 = 6
ADJ_ACROLEIN = 7
ADJ_FORMALDEHYDE_MOLECULAR = 8
ADJ_ACETONE = 9
ADJ_KETONE_LEGACY = 10
ADJ_KETONE_RACM2 = 11
ADJ_GLYOXAL_RACM2 = 12
ADJ_METHYL_GLYOXAL_LEGACY = 13
ADJ_NBUTYRALDEHYDE = 14
ADJ_BIACETYL = 15
ADJ_ACETONE_CH3CO = 16
ADJ_GLYOXAL_IUPAC_2013 = 17
ADJ_CH3CHO_IUPAC2013 = 18
ADJ_METHYL_VINYL_KETONE_JPL19 = 19

# Exact Cameron-Smith (2000) acetone parameters for 7-band Fast-JX (CSQY_DATA.F)
_ACETONE_OP0 = np.array(
    [
        [2.982e-20, 1.301e-20, 4.321e-21, 1.038e-21, 5.878e-23, 1.529e-25, 0.0],
        [3.255e-20, 1.476e-20, 5.179e-21, 1.304e-21, 9.619e-23, 2.671e-25, 0.0],
    ],
    dtype=np.float64,
)
_ACETONE_YY30 = np.array(
    [5.651e-20, 1.595e-19, 2.134e-19, 1.262e-19, 1.306e-19, 1.548e-19, 0.0],
    dtype=np.float64,
)

# Exact reaction-name -> adjustment-code table from CSQY_DATA.F (DEFINE_CSQY_ADJUST)
_CSQY_ADJUST_MAP: dict[str, int] = {
    # ACETALDEHYDE
    "CCHO_R": ADJ_ACETALDEHYDE,
    "CCHO_R_SAPRC99": ADJ_ACETALDEHYDE,
    "CH3CHO_RACM2": ADJ_ACETALDEHYDE,
    "ALD2_R_IUPAC10": ADJ_ACETALDEHYDE,
    "ALD2_R_IUPAC13": ADJ_ACETALDEHYDE,
    # CH3CHO_IUPAC2013
    "CCHO_R1_MCMv32": ADJ_CH3CHO_IUPAC2013,
    "CCHO_R2_MCMv32": ADJ_CH3CHO_IUPAC2013,
    # NBUTYRALDEHYDE
    "NC3CHO_R_MCMv32": ADJ_NBUTYRALDEHYDE,
    "NC3CHO_M_MCMv32": ADJ_NBUTYRALDEHYDE,
    # HIGHER_ALDEHYDES
    "C2CHO": ADJ_HIGHER_ALDEHYDES,
    "ALD_RACM2": ADJ_HIGHER_ALDEHYDES,
    "BALD_RACM2": ADJ_HIGHER_ALDEHYDES,
    "UALD_RACM2": ADJ_HIGHER_ALDEHYDES,
    "ALDX_R_IUPAC10": ADJ_HIGHER_ALDEHYDES,
    "ALDX_R_IUPAC13": ADJ_HIGHER_ALDEHYDES,
    # METHYL_VINYL_KETONE
    "MVK_06": ADJ_METHYL_VINYL_KETONE,
    "MVK_JPL19": ADJ_METHYL_VINYL_KETONE_JPL19,
    # METHYL_ACROLEIN
    "MACR_06": ADJ_METHYL_ACROLEIN,
    "MACR_RACM2": ADJ_METHYL_ACROLEIN,
    "MACR_MCMv32": ADJ_METHYL_ACROLEIN,
    # METHYL_ETHYL_KETONE
    "MEK_06": ADJ_METHYL_ETHYL_KETONE,
    "MEK_MCMv32": ADJ_METHYL_ETHYL_KETONE,
    # METHYL_GLYOXAL_IUPAC04
    "MGLY_06": ADJ_METHYL_GLYOXAL_IUPAC04,
    "BACL_07": ADJ_METHYL_GLYOXAL_IUPAC04,
    "MGLY_IUPAC04": ADJ_METHYL_GLYOXAL_IUPAC04,
    "MGLY_IUPAC10": ADJ_METHYL_GLYOXAL_IUPAC04,
    # ACROLEIN
    "ACRO_09": ADJ_ACROLEIN,
    # BIACETYL
    "BIACET_MCMv32": ADJ_BIACETYL,
    # FORMALDEHYDE_MOLECULAR
    "HCHO_M_MCMv32": ADJ_FORMALDEHYDE_MOLECULAR,
    "HCHOM_06": ADJ_FORMALDEHYDE_MOLECULAR,
    "HCHO_M_SAPRC99": ADJ_FORMALDEHYDE_MOLECULAR,
    "HCHO_MOL_RACM2": ADJ_FORMALDEHYDE_MOLECULAR,
    "FORM_M_IUPAC10": ADJ_FORMALDEHYDE_MOLECULAR,
    "FORM_M_IUPAC13": ADJ_FORMALDEHYDE_MOLECULAR,
    "HCHO_MOL_JPL19": ADJ_FORMALDEHYDE_MOLECULAR,
    # ACETONE
    "ACET_06": ADJ_ACETONE,
    "ACETONE": ADJ_ACETONE,
    "CH3COCH3_RACM2": ADJ_ACETONE,
    "ACET_IUPAC10": ADJ_ACETONE,
    # KETONE_LEGACY
    "KETONE": ADJ_KETONE_LEGACY,
    # KETONE_RACM2
    "KET_RACM2": ADJ_KETONE_RACM2,
    "KET_JGR19": ADJ_KETONE_RACM2,
    "HKET_RACM2": ADJ_KETONE_RACM2,
    "MEK_RACM2": ADJ_KETONE_RACM2,
    "MEK_JGR19": ADJ_KETONE_RACM2,
    "MVK_RACM2": ADJ_KETONE_RACM2,
    # GLYOXAL_RACM2
    "GLYH2_RACM2": ADJ_GLYOXAL_RACM2,
    "GLYF_RACM2": ADJ_GLYOXAL_RACM2,
    "GLYHX_RACM2": ADJ_GLYOXAL_RACM2,
    "MGLY_RACM2": ADJ_GLYOXAL_RACM2,
    # GLYOXAL_IUPAC_2013
    "GLYOX_R_CRI": ADJ_GLYOXAL_IUPAC_2013,
    "GLY_R_IUPAC10": ADJ_GLYOXAL_IUPAC_2013,
    "GLY_R_IUPAC13": ADJ_GLYOXAL_IUPAC_2013,
    "GLYHX_JPL19": ADJ_GLYOXAL_IUPAC_2013,
    # METHYL_GLYOXAL_LEGACY
    "MGLY_ADJ": ADJ_METHYL_GLYOXAL_LEGACY,
    "MGLY_ABS": ADJ_METHYL_GLYOXAL_LEGACY,
    # ACETONE_CH3CO
    "ACET_R2_CRI": ADJ_ACETONE_CH3CO,
    "CH3COCH3A_JPL19": ADJ_ACETONE_CH3CO,
}

_NO2_NAMES = frozenset({"NO2", "NO2_SAPRC99", "NO2_06", "NO2_RACM2", "NO2_IUPAC10"})
_O3O3P_NAMES = frozenset(
    {"O3O3P", "O3O3P_SAPRC99", "O3O3P_06", "O3_O3P_IUPAC04", "O3O3P_NASA06", "O3_O3P_IUPAC10"}
)
_O3O1D_NAMES = frozenset(
    {"O3O1D", "O3O1D_SAPRC99", "O3O1D_06", "O3_O1D_IUPAC04", "O3O1D_NASA06", "O3_O1D_IUPAC10"}
)
_FORM_R_NAMES = frozenset(
    {
        "HCHOR_06",
        "HCHO_R_SAPRC99",
        "HCHO_RAD_RACM2",
        "FORM_R_IUPAC10",
        "FORM_R_IUPAC13",
        "HCHO_R_MCMv32",
        "HCHO_RAD_JPL19",
    }
)
_ACET_FJX_NAMES = frozenset({"ACETONE", "CH3COCH3_RACM2", "ACET_IUPAC10"})


def compute_rayleigh_cross_section(wl_nm: np.ndarray) -> np.ndarray:
    """Compute Nicolet (1984) molecular Rayleigh scattering cross sections (`GETSRAY`).

    Args:
        wl_nm: Effective wavelengths, shape `(n_wl,)` `[nm]`.

    Returns:
        Rayleigh scattering cross sections `srayl`, shape `(n_wl,)` `[cm^2]`.
    """
    wmicrn = 1.0e-3 * np.asarray(wl_nm, dtype=np.float64)
    wmicrn1 = 1.0 / wmicrn
    xx = np.where(
        wmicrn <= 0.55,
        3.6772 + 0.389 * wmicrn + 0.09426 * wmicrn1,
        4.04,
    )
    return 4.02e-28 * (wmicrn1 ** xx)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "wl_start",
        "wl_eff",
        "wl_end",
        "wavenumber",
        "fext",
        "srayl",
        "temp_ref",
        "cs_ref",
        "qy_ref",
        "temp_o3_strat",
        "xo3cs",
        "iphi0_mgly",
        "kmgly",
        "iphi0_ch3cho",
        "iphis_ch3cho",
        "kch3cho",
        "max_gly_r",
        "acetone_op0",
        "acetone_yy30",
    ],
    meta_fields=[
        "mechanism_name",
        "phot_names",
        "n_wl",
        "n_temp",
        "n_phot",
        "n_temp_strat",
        "idx_no2",
        "idx_o3o3p",
        "idx_o3o1d",
        "idx_form_r",
        "idx_acet",
        "csqy_adjust",
    ],
)
@dataclass(frozen=True)
class PhotTable:
    """Immutable JAX PyTree of CMAQ `CSQY_DATA` cross sections and quantum yields.

    Attributes:
        mechanism_name: Mechanism identifier from `CSQY_DATA` header.
        phot_names: Photolysis rate names aligned with `mech.photab`, length `n_phot`.
        n_wl: Number of inline spectral wavelength bins (`7` in CMAQ Fast-JX).
        n_temp: Number of reference temperatures for CS/QY (`6` in CMAQ).
        n_phot: Number of mechanism photolysis rates (`32` for CB6r5).
        n_temp_strat: Number of stratospheric O3 reference temperatures (`6`).
        idx_no2: 0-based index of NO2 photolysis rate in `phot_names`.
        idx_o3o3p: 0-based index of O3 -> O(3P) photolysis rate in `phot_names`.
        idx_o3o1d: 0-based index of O3 -> O(1D) photolysis rate (`-1` if absent).
        idx_form_r: 0-based index of radical formaldehyde channel (`-1` if absent).
        idx_acet: 0-based index of 7-band Cameron-Smith acetone channel (`-1` if absent).
        csqy_adjust: Tuple of length `n_phot` of CMAQ `CSQY_ADJUST` integer codes.
        wl_start: Bin start wavelengths, shape `(n_wl,)` `[nm]`.
        wl_eff: Bin effective wavelengths, shape `(n_wl,)` `[nm]`.
        wl_end: Bin end wavelengths, shape `(n_wl,)` `[nm]`.
        wavenumber: Effective wavenumbers `1e7 / wl_eff`, shape `(n_wl,)` `[cm^-1]`.
        fext: Top-of-atmosphere solar photon flux at 1 AU, shape `(n_wl,)`
            `[photons cm^-2 s^-1]`.
        srayl: Nicolet (1984) Rayleigh scattering cross sections, shape `(n_wl,)` `[cm^2]`.
        temp_ref: Reference temperature grid for CS/QY, shape `(n_temp,)` `[K]`.
        cs_ref: Absorption cross sections, shape `(n_temp, n_wl, n_phot)` `[cm^2]`.
        qy_ref: Effective quantum yields, shape `(n_temp, n_wl, n_phot)` `[dimensionless]`.
        temp_o3_strat: Stratospheric O3 reference temperatures, shape `(n_temp_strat,)` `[K]`.
        xo3cs: Stratospheric O3 cross sections, shape `(n_temp_strat, n_wl)` `[cm^2]`.
        iphi0_mgly: Precomputed methyl-glyoxal zero-pressure inverse QY, shape `(n_wl,)` `[-]`.
        kmgly: Precomputed methyl-glyoxal quenching coeff, shape `(n_wl,)` `[Torr^-1]`.
        iphi0_ch3cho: Precomputed IUPAC 2013 acetaldehyde zero-P inv QY, shape `(n_wl,)` `[-]`.
        iphis_ch3cho: Precomputed IUPAC 2013 acetaldehyde sfc-P inv QY, shape `(n_wl,)` `[-]`.
        kch3cho: Precomputed IUPAC 2013 acetaldehyde quenching coeff, shape `(n_wl,)` `[cm^3]`.
        max_gly_r: Maximum allowed radical glyoxal QY, shape `(n_wl,)` `[-]`.
        acetone_op0: Cameron-Smith (2000) acetone effective CS params, shape `(2, 7)` `[cm^2]`.
        acetone_yy30: Cameron-Smith (2000) acetone density params, shape `(7,)` `[cm^3]`.
    """

    mechanism_name: str
    phot_names: tuple[str, ...]
    n_wl: int
    n_temp: int
    n_phot: int
    n_temp_strat: int
    idx_no2: int
    idx_o3o3p: int
    idx_o3o1d: int
    idx_form_r: int
    idx_acet: int
    csqy_adjust: tuple[int, ...]

    wl_start: jax.Array
    wl_eff: jax.Array
    wl_end: jax.Array
    wavenumber: jax.Array
    fext: jax.Array
    srayl: jax.Array
    temp_ref: jax.Array
    cs_ref: jax.Array
    qy_ref: jax.Array
    temp_o3_strat: jax.Array
    xo3cs: jax.Array
    iphi0_mgly: jax.Array
    kmgly: jax.Array
    iphi0_ch3cho: jax.Array
    iphis_ch3cho: jax.Array
    kch3cho: jax.Array
    max_gly_r: jax.Array
    acetone_op0: jax.Array
    acetone_yy30: jax.Array


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "wl_start",
        "wl_eff",
        "wl_end",
        "fsolar",
        "cld_beta_lwc",
        "cld_g",
        "cld_coalbedo",
        "refract_real",
        "refract_imag",
        "radius_liquid",
        "liq_ext",
        "liq_asy",
        "liq_coa",
        "diameter_ice",
        "ice_ext",
        "ice_asy",
        "ice_coa",
        "ice_del",
        "zenith_coeff",
        "season_coeff",
        "snow_coeff",
        "landuse_albedo_ref",
        "default_alb",
    ],
    meta_fields=[
        "n_wl",
        "n_refract",
        "refract_names",
        "n_radius_liquid",
        "n_diameter_ice",
        "n_landuse_ref",
        "landuse_names",
        "index_grassland_ref",
        "index_ocean_ref",
        "index_sea_ice",
        "albmap_nlcd50",
        "albfac_nlcd50",
        "albmap_usgs24",
        "albfac_usgs24",
        "albmap_modis",
        "albfac_modis",
        "albmap_nlcd40",
        "albfac_nlcd40",
    ],
)
@dataclass(frozen=True)
class OpticsTable:
    """Immutable JAX PyTree of CMAQ `PHOT_OPTICS.dat` cloud, aerosol, and albedo LUTs.

    Attributes:
        n_wl: Number of inline spectral wavelength bins (`7`).
        n_refract: Number of aerosol refractive-index species (`16`).
        refract_names: Aerosol refractive-index species names.
        n_radius_liquid: Number of liquid cloud droplet radius bins (`58`).
        n_diameter_ice: Number of ice particle effective diameter bins (`46`).
        n_landuse_ref: Number of MODIS reference land-use albedo categories (`20`).
        landuse_names: MODIS reference land-use category names.
        index_grassland_ref: 0-based MODIS reference index for generic grassland (`9`).
        index_ocean_ref: 0-based MODIS reference index for open ocean water (`16`).
        index_sea_ice: 0-based MODIS reference index for sea ice (`19`).
        albmap_nlcd50: 1-based MODIS reference indices for NLCD50 (50 classes).
        albfac_nlcd50: Albedo scaling factors for NLCD50 (50 classes).
        albmap_usgs24: 1-based MODIS reference indices for USGS24 (24 classes).
        albfac_usgs24: Albedo scaling factors for USGS24 (24 classes).
        albmap_modis: 1-based MODIS reference indices for MODIS-NOAH (33 classes;
            unassigned classes 21..30 carry `-1`).
        albfac_modis: Albedo scaling factors for MODIS-NOAH (33 classes).
        albmap_nlcd40: 1-based MODIS reference indices for NLCD40 (40 classes).
        albfac_nlcd40: Albedo scaling factors for NLCD40 (40 classes).
        wl_start: Bin start wavelengths, shape `(n_wl,)` `[nm]`.
        wl_eff: Bin effective wavelengths, shape `(n_wl,)` `[nm]`.
        wl_end: Bin end wavelengths, shape `(n_wl,)` `[nm]`.
        fsolar: Reference solar photon flux, shape `(n_wl,)` `[photons cm^-2 s^-1]`.
        cld_beta_lwc: 10-um reference cloud extinction / LWC, shape `(n_wl,)` `[m^2 g^-1]`.
        cld_g: 10-um reference cloud asymmetry factor, shape `(n_wl,)` `[dimensionless]`.
        cld_coalbedo: 10-um reference cloud co-albedo, shape `(n_wl,)` `[dimensionless]`.
        refract_real: Aerosol real refractive index, shape `(n_refract, n_wl)` `[-]`.
        refract_imag: Aerosol imaginary refractive index, shape `(n_refract, n_wl)` `[-]`.
        radius_liquid: Liquid droplet radius grid, shape `(n_radius_liquid,)` `[um]`.
        liq_ext: Liquid mass extinction coeff, shape `(n_radius_liquid, n_wl)` `[m^2 g^-1]`.
        liq_asy: Liquid asymmetry factor, shape `(n_radius_liquid, n_wl)` `[-]`.
        liq_coa: Liquid co-albedo, shape `(n_radius_liquid, n_wl)` `[-]`.
        diameter_ice: Ice generalized effective diameter grid, shape `(n_diameter_ice,)` `[um]`.
        ice_ext: Ice mass extinction coeff, shape `(n_diameter_ice, n_wl)` `[m^2 g^-1]`.
        ice_asy: Ice asymmetry factor, shape `(n_diameter_ice, n_wl)` `[-]`.
        ice_coa: Ice co-albedo, shape `(n_diameter_ice, n_wl)` `[-]`.
        ice_del: Ice delta-transmission fraction, shape `(n_diameter_ice, n_wl)` `[-]`.
        zenith_coeff: MODIS albedo SZA adjustment coeff, shape `(n_landuse_ref,)` `[-]`.
        season_coeff: MODIS albedo seasonal adjustment coeff, shape `(n_landuse_ref,)` `[-]`.
        snow_coeff: MODIS albedo snow-cover multiplier, shape `(n_landuse_ref,)` `[-]`.
        landuse_albedo_ref: MODIS reference spectral albedos,
            shape `(n_landuse_ref, n_wl)` `[-]`.
        default_alb: CMAQ fallback spectral surface albedo (`0.05` for
            `wl_eff <= 380.1 nm`, else `0.10`), shape `(n_wl,)` `[-]`.
    """

    n_wl: int
    n_refract: int
    refract_names: tuple[str, ...]
    n_radius_liquid: int
    n_diameter_ice: int
    n_landuse_ref: int
    landuse_names: tuple[str, ...]

    wl_start: jax.Array
    wl_eff: jax.Array
    wl_end: jax.Array
    fsolar: jax.Array
    cld_beta_lwc: jax.Array
    cld_g: jax.Array
    cld_coalbedo: jax.Array
    refract_real: jax.Array
    refract_imag: jax.Array
    radius_liquid: jax.Array
    liq_ext: jax.Array
    liq_asy: jax.Array
    liq_coa: jax.Array
    diameter_ice: jax.Array
    ice_ext: jax.Array
    ice_asy: jax.Array
    ice_coa: jax.Array
    ice_del: jax.Array
    zenith_coeff: jax.Array
    season_coeff: jax.Array
    snow_coeff: jax.Array
    landuse_albedo_ref: jax.Array
    default_alb: jax.Array

    index_grassland_ref: int = 9
    index_ocean_ref: int = 16
    index_sea_ice: int = 19
    albmap_nlcd50: tuple[int, ...] = ()
    albfac_nlcd50: tuple[float, ...] = ()
    albmap_usgs24: tuple[int, ...] = ()
    albfac_usgs24: tuple[float, ...] = ()
    albmap_modis: tuple[int, ...] = ()
    albfac_modis: tuple[float, ...] = ()
    albmap_nlcd40: tuple[int, ...] = ()
    albfac_nlcd40: tuple[float, ...] = ()


def _parse_kv_int(line: str, expected_key: str) -> int:
    if "=" not in line:
        raise ValueError(f"Expected '{expected_key} = <int>', got: {line!r}")
    key, val = line.split("=", 1)
    if expected_key not in key.strip():
        raise ValueError(f"Expected key containing {expected_key!r}, got: {line!r}")
    return int(val.strip().rstrip(","))


def _split_csv_or_ws(line: str) -> list[str]:
    return [tok for tok in line.replace(",", " ").split() if tok]


def load_csqy_data(
    mech: Mechanism | None = None,
    path: str | Path = DEFAULT_CSQY_PATH,
) -> PhotTable:
    """Parse CMAQ's `CSQY_DATA` file into an immutable `PhotTable` JAX PyTree.

    When `mech` is provided, photolysis reactions are reordered to match
    `mech.photab` 1-to-1 so output arrays `rj[..., i]` align directly with
    `RateTable.phot_tab` in `rates.py`.

    Args:
        mech: Optional parsed `Mechanism` IR whose `photab` defines reaction
            ordering. If `None`, preserves the order in `CSQY_DATA`.
        path: Path to a CMAQ `CSQY_DATA_<mech>` ASCII table.

    Returns:
        Immutable `PhotTable` JAX PyTree with `float64` arrays.
    """
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    n_lines = len(lines)
    idx = 0

    def next_line() -> str:
        nonlocal idx
        if idx >= n_lines:
            raise ValueError(f"Unexpected EOF while parsing {path}")
        line = lines[idx]
        idx += 1
        return line

    # Line 1: Table for Mechanism = <MECHNAME>
    header = next_line()
    if "=" not in header:
        raise ValueError(f"Invalid CSQY_DATA header: {header!r}")
    mechanism_name = header.split("=", 1)[1].strip()

    # Line 2: NPHOTAB = <N>
    n_phot_file = _parse_kv_int(next_line(), "NPHOTAB")
    next_line()  # comment line

    file_phot_names: list[str] = []
    for _ in range(n_phot_file):
        file_phot_names.append(next_line().strip())

    # NTEMP = <NT>
    n_temp = _parse_kv_int(next_line(), "NTEMP")
    next_line()  # comment line
    temp_ref = np.zeros((n_temp,), dtype=np.float64)
    for it in range(n_temp):
        toks = _split_csv_or_ws(next_line())
        temp_ref[it] = float(toks[1])

    # Advance to N_INLINE_BAND = <NWL>
    while idx < n_lines and "N_INLINE_BAND" not in lines[idx]:
        idx += 1
    n_wl = _parse_kv_int(next_line(), "N_INLINE_BAND")
    next_line()  # column header comment

    wl_start = np.zeros((n_wl,), dtype=np.float64)
    wl_eff = np.zeros((n_wl,), dtype=np.float64)
    wl_end = np.zeros((n_wl,), dtype=np.float64)
    fext = np.zeros((n_wl,), dtype=np.float64)
    for iw in range(n_wl):
        toks = _split_csv_or_ws(next_line())
        wl_start[iw] = float(toks[1])
        wl_eff[iw] = float(toks[2])
        wl_end[iw] = float(toks[3])
        fext[iw] = float(toks[4])

    # Skip comment lines until CS/EQY table begins
    while idx < n_lines and lines[idx].lstrip().startswith("!"):
        idx += 1

    cs_file = np.zeros((n_temp, n_wl, n_phot_file), dtype=np.float64)
    qy_file = np.zeros((n_temp, n_wl, n_phot_file), dtype=np.float64)
    for ip in range(n_phot_file):
        expected_name = file_phot_names[ip]
        for it in range(n_temp):
            cs_toks = _split_csv_or_ws(next_line())
            if cs_toks[0] != expected_name or cs_toks[1] != "CS":
                raise ValueError(
                    f"Expected CS row for {expected_name!r}, got {cs_toks[:2]!r}"
                )
            cs_file[it, :, ip] = [float(x) for x in cs_toks[3 : 3 + n_wl]]

            qy_toks = _split_csv_or_ws(next_line())
            if qy_toks[0] != expected_name or qy_toks[1] not in ("EQY", "QY"):
                raise ValueError(
                    f"Expected EQY row for {expected_name!r}, got {qy_toks[:2]!r}"
                )
            qy_file[it, :, ip] = [float(x) for x in qy_toks[3 : 3 + n_wl]]

    # Advance to NTEMP_STRAT = <NTS>
    while idx < n_lines and "NTEMP_STRAT" not in lines[idx]:
        idx += 1
    n_temp_strat = _parse_kv_int(next_line(), "NTEMP_STRAT")
    next_line()  # column header comment

    temp_o3_strat = np.zeros((n_temp_strat,), dtype=np.float64)
    xo3cs = np.zeros((n_temp_strat, n_wl), dtype=np.float64)
    for it in range(n_temp_strat):
        toks = _split_csv_or_ws(next_line())
        if toks[0] != "O3_STRAT":
            raise ValueError(f"Expected O3_STRAT row, got {toks[0]!r}")
        temp_o3_strat[it] = float(toks[2])
        xo3cs[it, :] = [float(x) for x in toks[3 : 3 + n_wl]]

    # Reorder to match mech.photab if supplied (mirrors CMAQ INDEXR lookup)
    file_index = {name: i for i, name in enumerate(file_phot_names)}
    if mech is not None:
        target_names = tuple(mech.photab)
        order = []
        for pname in target_names:
            if pname not in file_index:
                raise KeyError(
                    f"Photolysis rate {pname!r} from mechanism {mech.name!r} "
                    f"not found in {path}"
                )
            order.append(file_index[pname])
        cs_ref = cs_file[:, :, order]
        qy_ref = qy_file[:, :, order]
        phot_names = target_names
    else:
        cs_ref = cs_file
        qy_ref = qy_file
        phot_names = tuple(file_phot_names)

    n_phot = len(phot_names)

    # Identify special CMAQ photolysis reaction indices
    idx_no2 = -1
    idx_o3o3p = -1
    idx_o3o1d = -1
    idx_form_r = -1
    idx_acet = -1
    idx_glyh2 = -1
    idx_glyf = -1
    adjust_codes: list[int] = []

    for ip, name in enumerate(phot_names):
        if name in _NO2_NAMES:
            idx_no2 = ip
        if name in _O3O3P_NAMES:
            idx_o3o3p = ip
        if name in _O3O1D_NAMES:
            idx_o3o1d = ip
        if name in _FORM_R_NAMES:
            idx_form_r = ip
        if name in _ACET_FJX_NAMES and n_wl == 7:
            idx_acet = ip
        if name == "GLYH2_JPL19":
            idx_glyh2 = ip
        if name == "GLYF_JPL19":
            idx_glyf = ip
        adjust_codes.append(_CSQY_ADJUST_MAP.get(name, ADJ_NONE))

    if idx_no2 < 0 or idx_o3o3p < 0:
        raise ValueError(
            f"Mandatory NO2 ({idx_no2}) or O3_O3P ({idx_o3o3p}) cross section "
            f"missing from {path}"
        )

    # Precompute wavelength-dependent coefficients for GET_CSQY adjustments
    wavenumber = 1.0e7 / wl_eff
    srayl = compute_rayleigh_cross_section(wl_eff)

    # Methyl glyoxal IUPAC 2004/2010 quenching coefficients (CSQY_DATA.F lines 2006-2012)
    iphi0_mgly = np.where(
        wl_eff < 380.41,
        1.0,
        np.maximum(2.755e6 * np.exp(-5639.0 / wl_eff), 1.0e3),
    )
    kmgly = np.where(
        wl_eff < 380.41,
        7.08021e-3,
        np.maximum(1.93e4 * np.exp(-5639.0 / wl_eff), 7.00590),
    )

    # Acetaldehyde IUPAC 2013 coefficients (CSQY_DATA.F lines 1975-1986)
    inv_wl = 1.0 / wl_eff
    kch3cho = np.where(
        wl_eff <= 608.0,
        1.0e-21 * (1.04e27 * np.exp(-1.792e4 * inv_wl) + 1.48e6 * np.exp(-3.211e3 * inv_wl)),
        1.64731e-7,
    )
    iphi0_ch3cho = np.where(
        wl_eff <= 608.0,
        1.0 + np.exp(0.2627801 * (wl_eff - 320.56)),
        5.50947e32,
    )
    iphis_ch3cho = np.where(
        wl_eff <= 608.0,
        iphi0_ch3cho + 2.465e19 * kch3cho,
        5.50946e32,
    )

    # Maximum glyoxal radical QY (CSQY_DATA.F lines 2034-2043)
    max_gly_r = np.ones((n_wl,), dtype=np.float64)
    if idx_glyh2 >= 0 and idx_glyf >= 0:
        max_gly_r = np.maximum(0.0, 1.0 - (qy_ref[0, :, idx_glyh2] + qy_ref[0, :, idx_glyf]))
    elif idx_glyh2 >= 0:
        max_gly_r = np.maximum(0.0, 1.0 - qy_ref[0, :, idx_glyh2])
    elif idx_glyf >= 0:
        max_gly_r = np.maximum(0.0, 1.0 - qy_ref[0, :, idx_glyf])

    return PhotTable(
        mechanism_name=mechanism_name,
        phot_names=phot_names,
        n_wl=n_wl,
        n_temp=n_temp,
        n_phot=n_phot,
        n_temp_strat=n_temp_strat,
        idx_no2=idx_no2,
        idx_o3o3p=idx_o3o3p,
        idx_o3o1d=idx_o3o1d,
        idx_form_r=idx_form_r,
        idx_acet=idx_acet,
        csqy_adjust=tuple(adjust_codes),
        wl_start=jnp.asarray(wl_start, dtype=jnp.float64),
        wl_eff=jnp.asarray(wl_eff, dtype=jnp.float64),
        wl_end=jnp.asarray(wl_end, dtype=jnp.float64),
        wavenumber=jnp.asarray(wavenumber, dtype=jnp.float64),
        fext=jnp.asarray(fext, dtype=jnp.float64),
        srayl=jnp.asarray(srayl, dtype=jnp.float64),
        temp_ref=jnp.asarray(temp_ref, dtype=jnp.float64),
        cs_ref=jnp.asarray(cs_ref, dtype=jnp.float64),
        qy_ref=jnp.asarray(qy_ref, dtype=jnp.float64),
        temp_o3_strat=jnp.asarray(temp_o3_strat, dtype=jnp.float64),
        xo3cs=jnp.asarray(xo3cs, dtype=jnp.float64),
        iphi0_mgly=jnp.asarray(iphi0_mgly, dtype=jnp.float64),
        kmgly=jnp.asarray(kmgly, dtype=jnp.float64),
        iphi0_ch3cho=jnp.asarray(iphi0_ch3cho, dtype=jnp.float64),
        iphis_ch3cho=jnp.asarray(iphis_ch3cho, dtype=jnp.float64),
        kch3cho=jnp.asarray(kch3cho, dtype=jnp.float64),
        max_gly_r=jnp.asarray(max_gly_r, dtype=jnp.float64),
        acetone_op0=jnp.asarray(_ACETONE_OP0, dtype=jnp.float64),
        acetone_yy30=jnp.asarray(_ACETONE_YY30, dtype=jnp.float64),
    )


def load_optics_data(path: str | Path = DEFAULT_OPTICS_PATH) -> OpticsTable:
    """Parse CMAQ's `PHOT_OPTICS.dat` file into an immutable `OpticsTable` JAX PyTree.

    Args:
        path: Path to CMAQ `PHOT_OPTICS.dat`.

    Returns:
        Immutable `OpticsTable` JAX PyTree with `float64` arrays.
    """
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    n_lines = len(lines)
    idx = 0

    def next_line() -> str:
        nonlocal idx
        if idx >= n_lines:
            raise ValueError(f"Unexpected EOF while parsing {path}")
        line = lines[idx]
        idx += 1
        return line

    def advance_to(token: str) -> str:
        nonlocal idx
        while idx < n_lines and token not in lines[idx]:
            idx += 1
        return next_line()

    # 1. Wavelength bands & 10-um reference cloud properties
    n_wl = _parse_kv_int(advance_to("N_INLINE_BAND"), "N_INLINE_BAND")
    while idx < n_lines and lines[idx].lstrip().startswith("!"):
        idx += 1

    wl_start = np.zeros((n_wl,), dtype=np.float64)
    wl_eff = np.zeros((n_wl,), dtype=np.float64)
    wl_end = np.zeros((n_wl,), dtype=np.float64)
    fsolar = np.zeros((n_wl,), dtype=np.float64)
    cld_beta_lwc = np.zeros((n_wl,), dtype=np.float64)
    cld_g = np.zeros((n_wl,), dtype=np.float64)
    cld_coalbedo = np.zeros((n_wl,), dtype=np.float64)

    for iw in range(n_wl):
        toks = _split_csv_or_ws(next_line())
        wl_start[iw] = float(toks[1])
        wl_eff[iw] = float(toks[2])
        wl_end[iw] = float(toks[3])
        fsolar[iw] = float(toks[4])
        cld_beta_lwc[iw] = float(toks[5])
        cld_g[iw] = float(toks[6])
        cld_coalbedo[iw] = float(toks[7])

    # 2. Aerosol complex refractive indices
    n_refract = _parse_kv_int(advance_to("NAERO_REFRACT"), "NAERO_REFRACT")
    names_line = advance_to("NAMES_REFRACT_INDX")
    refract_names = tuple(_split_csv_or_ws(names_line.split("=", 1)[1]))
    if len(refract_names) != n_refract:
        raise ValueError(
            f"Expected {n_refract} refractive index names, got {len(refract_names)}"
        )
    while idx < n_lines and lines[idx].lstrip().startswith("!"):
        idx += 1

    refract_real = np.zeros((n_refract, n_wl), dtype=np.float64)
    refract_imag = np.zeros((n_refract, n_wl), dtype=np.float64)
    for iw in range(n_wl):
        toks = _split_csv_or_ws(next_line())
        vals = [float(x) for x in toks[4 : 4 + 2 * n_refract]]
        for ir in range(n_refract):
            refract_real[ir, iw] = vals[2 * ir]
            refract_imag[ir, iw] = vals[2 * ir + 1]

    # 3. Liquid droplet optical LUT (Hu & Stamnes 1993)
    n_radius_liquid = _parse_kv_int(advance_to("NRADIUS_LIQUID"), "NRADIUS_LIQUID")
    radius_liquid = np.zeros((n_radius_liquid,), dtype=np.float64)
    liq_ext = np.zeros((n_radius_liquid, n_wl), dtype=np.float64)
    liq_asy = np.zeros((n_radius_liquid, n_wl), dtype=np.float64)
    liq_coa = np.zeros((n_radius_liquid, n_wl), dtype=np.float64)

    for expected_qty, arr in (("LIQ_EXT", liq_ext), ("LIQ_ASY", liq_asy), ("LIQ_COA", liq_coa)):
        advance_to("QUANTITY")
        for ir in range(n_radius_liquid):
            toks = _split_csv_or_ws(next_line())
            if toks[0] != expected_qty:
                raise ValueError(f"Expected {expected_qty}, got {toks[0]!r}")
            radius_liquid[ir] = float(toks[1])
            arr[ir, :] = [float(x) for x in toks[2 : 2 + n_wl]]

    # 4. Ice crystal optical LUT (Fu 1996)
    n_diameter_ice = _parse_kv_int(advance_to("NDIAM_ICE"), "NDIAM_ICE")
    diameter_ice = np.zeros((n_diameter_ice,), dtype=np.float64)
    ice_ext = np.zeros((n_diameter_ice, n_wl), dtype=np.float64)
    ice_asy = np.zeros((n_diameter_ice, n_wl), dtype=np.float64)
    ice_coa = np.zeros((n_diameter_ice, n_wl), dtype=np.float64)
    ice_del = np.zeros((n_diameter_ice, n_wl), dtype=np.float64)

    for expected_qty, arr in (
        ("ICE_EXT", ice_ext),
        ("ICE_ASY", ice_asy),
        ("ICE_COA", ice_coa),
        ("ICE_DEL", ice_del),
    ):
        advance_to("QUANTITY")
        for ii in range(n_diameter_ice):
            toks = _split_csv_or_ws(next_line())
            if toks[0] != expected_qty:
                raise ValueError(f"Expected {expected_qty}, got {toks[0]!r}")
            diameter_ice[ii] = float(toks[1])
            arr[ii, :] = [float(x) for x in toks[2 : 2 + n_wl]]

    # 5. MODIS reference surface albedo table
    n_landuse_ref = _parse_kv_int(advance_to("NUMB_LANDUSE_MODIS"), "NUMB_LANDUSE_MODIS")
    index_grassland_ref = _parse_kv_int(advance_to("INDEX_GRASSLAND"), "INDEX_GRASSLAND") - 1
    index_ocean_ref = _parse_kv_int(advance_to("INDEX_OCEAN_WATER"), "INDEX_OCEAN_WATER") - 1
    index_sea_ice = _parse_kv_int(advance_to("INDEX_SEA_ICE"), "INDEX_SEA_ICE") - 1
    advance_to("LANDUSE_CATEGORY")

    landuse_names: list[str] = []
    zenith_coeff = np.zeros((n_landuse_ref,), dtype=np.float64)
    season_coeff = np.zeros((n_landuse_ref,), dtype=np.float64)
    snow_coeff = np.zeros((n_landuse_ref,), dtype=np.float64)
    for il in range(n_landuse_ref):
        line = next_line()
        # Fixed format in CMAQ CSQY_DATA.F: 4X,A30,1X,3(F8.3,2X)
        landuse_names.append(line[4:34].strip())
        nums = _split_csv_or_ws(line[34:])
        zenith_coeff[il] = float(nums[0])
        season_coeff[il] = float(nums[1])
        snow_coeff[il] = float(nums[2])

    advance_to("LANDUSE CATEGORY")
    landuse_albedo_ref = np.zeros((n_landuse_ref, n_wl), dtype=np.float64)
    for il in range(n_landuse_ref):
        line = next_line()
        # Fixed format in CMAQ CSQY_DATA.F: A30,1X,40(1PE13.6,2X)
        nums = _split_csv_or_ws(line[31:])
        landuse_albedo_ref[il, :] = [float(x) for x in nums[:n_wl]]

    # 6. Land-use scheme -> MODIS reference albedo class maps (INDEX_ALBREF, FAC_ALBREF)
    def _parse_scheme_map(count_key: str) -> tuple[tuple[int, ...], tuple[float, ...]]:
        n_cls = _parse_kv_int(advance_to(count_key), count_key)
        advance_to("INDEX_ALBREF")
        idxs: list[int] = []
        facs: list[float] = []
        for _ in range(n_cls):
            toks = next_line().split()
            idxs.append(int(toks[-2]))
            facs.append(float(toks[-1]))
        return tuple(idxs), tuple(facs)

    albmap_nlcd50, albfac_nlcd50 = _parse_scheme_map("NUMB_NLCD_MODIS")
    albmap_usgs24, albfac_usgs24 = _parse_scheme_map("NUMB_USGS")
    albmap_modis, albfac_modis = _parse_scheme_map("NUMB_MODIS_NOAH")
    albmap_nlcd40, albfac_nlcd40 = _parse_scheme_map("NUMB_NLCD40_MODIS")

    # CMAQ default albedo fallback (CSQY_DATA.F lines 1389-1395)
    default_alb = np.where(wl_eff <= 380.1, 0.05, 0.10)

    return OpticsTable(
        n_wl=n_wl,
        n_refract=n_refract,
        refract_names=refract_names,
        n_radius_liquid=n_radius_liquid,
        n_diameter_ice=n_diameter_ice,
        n_landuse_ref=n_landuse_ref,
        landuse_names=tuple(landuse_names),
        wl_start=jnp.asarray(wl_start, dtype=jnp.float64),
        wl_eff=jnp.asarray(wl_eff, dtype=jnp.float64),
        wl_end=jnp.asarray(wl_end, dtype=jnp.float64),
        fsolar=jnp.asarray(fsolar, dtype=jnp.float64),
        cld_beta_lwc=jnp.asarray(cld_beta_lwc, dtype=jnp.float64),
        cld_g=jnp.asarray(cld_g, dtype=jnp.float64),
        cld_coalbedo=jnp.asarray(cld_coalbedo, dtype=jnp.float64),
        refract_real=jnp.asarray(refract_real, dtype=jnp.float64),
        refract_imag=jnp.asarray(refract_imag, dtype=jnp.float64),
        radius_liquid=jnp.asarray(radius_liquid, dtype=jnp.float64),
        liq_ext=jnp.asarray(liq_ext, dtype=jnp.float64),
        liq_asy=jnp.asarray(liq_asy, dtype=jnp.float64),
        liq_coa=jnp.asarray(liq_coa, dtype=jnp.float64),
        diameter_ice=jnp.asarray(diameter_ice, dtype=jnp.float64),
        ice_ext=jnp.asarray(ice_ext, dtype=jnp.float64),
        ice_asy=jnp.asarray(ice_asy, dtype=jnp.float64),
        ice_coa=jnp.asarray(ice_coa, dtype=jnp.float64),
        ice_del=jnp.asarray(ice_del, dtype=jnp.float64),
        zenith_coeff=jnp.asarray(zenith_coeff, dtype=jnp.float64),
        season_coeff=jnp.asarray(season_coeff, dtype=jnp.float64),
        snow_coeff=jnp.asarray(snow_coeff, dtype=jnp.float64),
        landuse_albedo_ref=jnp.asarray(landuse_albedo_ref, dtype=jnp.float64),
        default_alb=jnp.asarray(default_alb, dtype=jnp.float64),
        index_grassland_ref=index_grassland_ref,
        index_ocean_ref=index_ocean_ref,
        index_sea_ice=index_sea_ice,
        albmap_nlcd50=albmap_nlcd50,
        albfac_nlcd50=albfac_nlcd50,
        albmap_usgs24=albmap_usgs24,
        albfac_usgs24=albfac_usgs24,
        albmap_modis=albmap_modis,
        albfac_modis=albfac_modis,
        albmap_nlcd40=albmap_nlcd40,
        albfac_nlcd40=albfac_nlcd40,
    )


def get_albedo_scheme_map(
    optics: OpticsTable,
    scheme: str,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Return `(albmap_1based, albfac)` from `PHOT_OPTICS.dat` for a land-use scheme.

    Matches CMAQ `PHOTOLYSIS_ALBEDO.F` (`INITIALIZE_ALBEDO` L237-257) for
    `NLCD40`, `NLCD50`, `MODIS`, `MODIS20`, `USGS24`, and `UNKNOWN`.
    """
    key = str(scheme).strip().upper()
    if key == "NLCD40":
        return optics.albmap_nlcd40, optics.albfac_nlcd40
    if key in ("NLCD50", "NLCD-MODIS"):
        return optics.albmap_nlcd50, optics.albfac_nlcd50
    if key == "USGS24":
        return optics.albmap_usgs24, optics.albfac_usgs24
    if key == "MODIS":
        return optics.albmap_modis, optics.albfac_modis
    if key == "MODIS20":
        return optics.albmap_modis[:20], optics.albfac_modis[:20]
    if key == "UNKNOWN":
        return (
            (optics.index_grassland_ref + 1, optics.index_ocean_ref + 1),
            (1.0, 1.0),
        )
    raise ValueError(
        f"Unsupported photolysis albedo land-use scheme {scheme!r}; "
        "expected one of 'NLCD40', 'NLCD50', 'MODIS', 'MODIS20', 'USGS24', 'UNKNOWN'."
    )


def compute_scheme_max_albedo(
    optics: OpticsTable,
    scheme: str = "NLCD40",
) -> np.ndarray:
    """Compute CMAQ `MAXIMUM_ALBEDO(n_wl)` for a land-use scheme (`PHOTOLYSIS_ALBEDO.F` L488-493)."""
    albmap, albfac = get_albedo_scheme_map(optics, scheme)
    ref_alb = np.asarray(optics.landuse_albedo_ref, dtype=np.float64)
    max_alb = np.zeros((optics.n_wl,), dtype=np.float64)
    for ref_idx_1based, fac in zip(albmap, albfac):
        if ref_idx_1based < 1 or fac <= 0.0:
            continue
        max_alb = np.maximum(max_alb, float(fac) * ref_alb[ref_idx_1based - 1])
    return max_alb


def detect_lufrac_scheme(
    n_lu: int,
    *,
    filedesc: str = "",
    dluse_desc: str = "",
) -> str:
    """Detect CMAQ land-use scheme matching `centralized_io_module.F` L832-855 and `PHOTOLYSIS_ALBEDO.F`."""
    desc = f"{dluse_desc} {filedesc}".upper()
    scheme = "UNKNOWN"
    if "USGS24" in desc:
        scheme = "USGS24"
    elif "NLCD40" in desc:
        scheme = "NLCD40"
    elif "NLCD50" in desc or "NLCD-MODIS" in desc:
        scheme = "NLCD50"
    elif "MODIS" in desc:
        scheme = "MODIS"

    n_lu_i = int(n_lu)
    if scheme == "UNKNOWN":
        if n_lu_i == 40:
            return "NLCD40"
        if n_lu_i == 50:
            return "NLCD50"
        if n_lu_i == 24:
            return "USGS24"
        if n_lu_i == 33:
            return "MODIS"
        if n_lu_i == 20:
            return "MODIS20"
        return "UNKNOWN"

    if scheme == "MODIS" and n_lu_i == 20:
        return "MODIS20"
    expected = {"NLCD40": 40, "NLCD50": 50, "USGS24": 24, "MODIS": 33}[scheme]
    if n_lu_i != expected:
        raise ValueError(
            f"Land-use scheme {scheme!r} expects {expected} LUFRAC classes, got {n_lu_i}."
        )
    return scheme


def collapse_lufrac_to_albedo_ref(
    lufrac: np.ndarray,
    optics: OpticsTable,
    *,
    scheme: str | None = None,
    filedesc: str = "",
    dluse_desc: str = "",
    lwmask: np.ndarray | None = None,
    lufrac_axis: int = -1,
) -> tuple[np.ndarray, str]:
    """Collapse gridded `LUFRAC` into MODIS reference weights `(20, ny, nx)`.

    Computes `phot_alb_ref[L - 1] = sum_{V: INDEX_ALBREF(V) == L} FAC_ALBREF(V) * LUFRAC[V]`
    for each 1-based MODIS reference class `L = 1..20` (`PHOT_OPTICS.dat` /
    `PHOTOLYSIS_ALBEDO.F` `INITIALIZE_ALBEDO`). Unassigned classes (`INDEX_ALBREF < 1`,
    such as MODIS classes 21..30) are skipped.

    Args:
        lufrac: Gridded fractional land use, default shape `(ny, nx, n_lu)`
            matching :func:`cmaq_jax.io_cmaq._read_lufrac_from_ds` (or pass
            `lufrac_axis=0` for `(n_lu, ny, nx)`).
        optics: Parsed :class:`OpticsTable` from :func:`load_optics_data`.
        scheme: Optional explicit scheme name (`NLCD40`, `NLCD50`, `MODIS`,
            `MODIS20`, `USGS24`, `UNKNOWN`). Auto-detected if `None`.
        filedesc: Optional IOAPI `FILEDESC` attribute string for auto-detection.
        dluse_desc: Optional IOAPI `DLUSE` `var_desc` string for auto-detection.
        lwmask: Optional `(ny, nx)` land-water mask used only when `scheme == "UNKNOWN"`.
        lufrac_axis: Axis holding land-use classes in `lufrac` (default `-1`,
            i.e., `(ny, nx, n_lu)`).

    Returns:
        Tuple `(phot_alb_ref, scheme_name)` where `phot_alb_ref` has shape
        `(optics.n_landuse_ref, ny, nx)` (`float64`).
    """
    lu_raw = np.asarray(lufrac, dtype=np.float64)
    if lu_raw.ndim != 3:
        raise ValueError(f"Expected 3D lufrac array, got shape {lu_raw.shape}.")
    lu = np.moveaxis(lu_raw, int(lufrac_axis), 0)
    n_lu, ny, nx = lu.shape
    resolved_scheme = (
        detect_lufrac_scheme(n_lu, filedesc=filedesc, dluse_desc=dluse_desc)
        if scheme is None
        else str(scheme).strip().upper()
    )
    if resolved_scheme == "MODIS" and n_lu == 20:
        resolved_scheme = "MODIS20"

    weights = np.zeros((optics.n_landuse_ref, ny, nx), dtype=np.float64)
    if resolved_scheme == "UNKNOWN":
        if lwmask is None:
            raise ValueError(
                "collapse_lufrac_to_albedo_ref requires lwmask when land-use scheme is 'UNKNOWN'."
            )
        lw = np.asarray(lwmask, dtype=np.float64)
        is_water = lw < 0.5
        weights[optics.index_ocean_ref] = np.where(is_water, 1.0, 0.0)
        weights[optics.index_grassland_ref] = np.where(is_water, 0.0, 1.0)
        return weights, "UNKNOWN"

    albmap, albfac = get_albedo_scheme_map(optics, resolved_scheme)
    if len(albmap) != n_lu:
        raise ValueError(
            f"Scheme {resolved_scheme!r} has {len(albmap)} classes in PHOT_OPTICS.dat, "
            f"but lufrac has {n_lu}."
        )
    for v, (ref_idx_1based, fac) in enumerate(zip(albmap, albfac)):
        if ref_idx_1based < 1 or fac == 0.0:
            continue
        weights[ref_idx_1based - 1] += float(fac) * lu[v]
    return weights, resolved_scheme


@dataclass(frozen=True)
class OMITable:
    """Parsed CMAQ OMI/TOMS total ozone column lookup table (`o3totcol.f`).

    Attributes:
        times: Decimal-year timestamps, shape `(nt,)` `[yr]`, monotonically increasing.
        lats: Grid latitudes ordered North-to-South, shape `(nlat,)` `[deg]`.
        lons: Grid longitudes ordered `-180 .. +180`, shape `(nlon,)` `[deg]`.
        ozone: Total column ozone grid, shape `(nt, nlat, nlon)` `[DU]`
            (missing values <= 0.0; cyclic dateline enforced `ozone[:, :, -1] = ozone[:, :, 0]`).
    """

    times: np.ndarray
    lats: np.ndarray
    lons: np.ndarray
    ozone: np.ndarray


def _yr2day(year: int) -> float:
    """Return reciprocal days in calendar year (`1/366` for leap years, else `1/365`)."""
    is_leap = (year % 4 == 0) and ((year % 100 != 0) or (year % 400 == 0))
    return 1.0 / (366.0 if is_leap else 365.0)


def load_omi_table(omi_path: str | Path = DEFAULT_OMI_PATH) -> OMITable:
    """Load a CMAQ ASCII OMI/TOMS total ozone column file (`omi_cmaq_*.dat`).

    Args:
        omi_path: Path to CMAQ OMI file (defaults to
            `external/CMAQ/CCTM/src/phot/inline/omi_cmaq_2005through2024_27x27.dat`).

    Returns:
        :class:`OMITable` with `times: (nt,)`, `lats: (nlat,)`, `lons: (nlon,)`,
        and `ozone: (nt, nlat, nlon)` `[DU]`.
    """
    path = Path(omi_path)
    if not path.is_file() and path.with_suffix(path.suffix + ".gz").is_file():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        line1 = fh.readline()
        line2 = fh.readline()
        _header = fh.readline()
        body = fh.read()

    nlat = int(line1.split()[-1])
    nlon = int(line2.split()[-1])
    raw = np.fromstring(body, sep=" ", dtype=np.float64)
    n_cols = nlon + 2
    if raw.size == 0 or raw.size % n_cols != 0:
        raise ValueError(
            f"Unexpected OMI table layout in {path}: size={raw.size}, expected multiple of {n_cols}"
        )
    table = raw.reshape((-1, n_cols))
    if table.shape[0] % nlat != 0:
        raise ValueError(
            f"OMI row count {table.shape[0]} is not divisible by nlat={nlat} in {path}"
        )
    nt = table.shape[0] // nlat
    grid = table.reshape((nt, nlat, n_cols))

    times = grid[:, 0, 0].copy()
    lats = grid[0, :, 1].copy()
    lons = -180.0 + (360.0 / float(nlon - 1)) * np.arange(nlon, dtype=np.float64)
    ozone = grid[:, :, 2 : 2 + nlon].copy()
    # Match o3totcol.f lines 316, 321: wrap International Dateline column
    ozone[:, :, -1] = ozone[:, :, 0]
    return OMITable(times=times, lats=lats, lons=lons, ozone=ozone)


def interp_omi_o3_column(
    omi: OMITable,
    lat: np.ndarray | float,
    lon: np.ndarray | float,
    jdate: int,
    jtime: int = 0,
) -> np.ndarray:
    """Interpolate total column ozone `[DU]` matching CMAQ `o3totcol.f` exactly.

    Performs trilinear (time, latitude, longitude) interpolation with missing-data
    masking (`oz <= 0`), out-of-range year wrapping, 1994–1996 satellite-gap
    fallback, polar-cap blending, and `[100, 800] DU` clamping.

    Args:
        omi: Parsed :class:`OMITable` from :func:`load_omi_table`.
        lat: Geographic latitudes, scalar or shape `(...)` `[deg]` (North positive).
        lon: Geographic longitudes, scalar or shape `(...)` `[deg]` (East positive, `[-180, 180]`).
        jdate: Julian date in `YYYYDDD` format (e.g., `2022182` for July 1, 2022).
        jtime: UTC time in `HHMMSS` format (e.g., `120000` for 12:00 UTC).

    Returns:
        Interpolated total ozone column `[DU]` with broadcasted shape of `(lat, lon)`.
    """
    lat_arr, lon_arr = np.broadcast_arrays(
        np.asarray(lat, dtype=np.float64),
        np.asarray(lon, dtype=np.float64),
    )
    out_shape = lat_arr.shape
    lat_flat = lat_arr.ravel()
    lon_flat = np.where(lon_arr.ravel() > 180.0, lon_arr.ravel() - 360.0, lon_arr.ravel())

    jyear = int(jdate) // 1000
    jday = int(jdate) - jyear * 1000
    jt = int(jtime)
    sec = (jt % 100) + 60 * ((jt // 100) % 100) + 3600 * (jt // 10000)
    tdate = float(jyear) + (float(jday) + float(sec) / 86400.0) * _yr2day(jyear)

    strdate = float(omi.times[0])
    enddate = float(omi.times[-1])
    tdate_temp = tdate
    if tdate >= enddate:
        tdate_temp = float(int(enddate)) + (tdate - float(int(tdate)))
        if tdate_temp > enddate:
            tdate_temp -= 1.0
    elif tdate <= strdate:
        tdate_temp = float(int(strdate)) + (tdate - float(int(tdate)))
        if tdate_temp < strdate:
            tdate_temp += 1.0
    elif 1994.899 <= tdate <= 1996.557:
        tdate_temp = tdate - 1.0 if tdate <= 1995.738 else tdate + 1.0

    # Find bounding time bracket t[it] <= tdate_temp <= t[it + 1]
    it = int(np.searchsorted(omi.times, tdate_temp, side="right") - 1)
    it = max(0, min(it, len(omi.times) - 2))
    x1 = (tdate_temp - float(omi.times[it])) / (float(omi.times[it + 1]) - float(omi.times[it]))

    oz1 = omi.ozone[it]      # (nlat, nlon)
    oz2 = omi.ozone[it + 1]  # (nlat, nlon)
    nlat, nlon = oz1.shape
    max_lat = float(np.max(omi.lats))
    min_lat = float(np.min(omi.lats))

    latm = np.clip(lat_flat, min_lat, max_lat)
    # omi.lats is descending (North -> South); negate for ascending searchsorted
    ilat = np.searchsorted(-omi.lats, -latm, side="right") - 1
    ilat = np.clip(ilat, 0, nlat - 2)
    x2 = (latm - omi.lats[ilat + 1]) / (omi.lats[ilat] - omi.lats[ilat + 1])

    lon_clamped = np.clip(lon_flat, float(omi.lons[0]), float(omi.lons[-1]))
    ilon = np.searchsorted(omi.lons, lon_clamped, side="right") - 1
    ilon = np.clip(ilon, 0, nlon - 2)
    x3 = (lon_clamped - omi.lons[ilon]) / (omi.lons[ilon + 1] - omi.lons[ilon])

    # 8 corners with missing-data (<= 0.0) weight exclusion matching o3totcol.f L372-439
    corners = (
        (oz2[ilat, ilon + 1], x1 * x2 * x3),
        (oz2[ilat, ilon], x1 * x2 * (1.0 - x3)),
        (oz2[ilat + 1, ilon + 1], x1 * (1.0 - x2) * x3),
        (oz2[ilat + 1, ilon], x1 * (1.0 - x2) * (1.0 - x3)),
        (oz1[ilat, ilon + 1], (1.0 - x1) * x2 * x3),
        (oz1[ilat, ilon], (1.0 - x1) * x2 * (1.0 - x3)),
        (oz1[ilat + 1, ilon + 1], (1.0 - x1) * (1.0 - x2) * x3),
        (oz1[ilat + 1, ilon], (1.0 - x1) * (1.0 - x2) * (1.0 - x3)),
    )
    ozone = np.zeros_like(lat_flat)
    total = np.zeros_like(lat_flat)
    for val, w in corners:
        valid = val > 0.0
        ozone += np.where(valid, w * val, 0.0)
        total += np.where(valid, w, 0.0)

    # Polar-cap zonal average blending matching o3totcol.f L443-507
    np_valid = (oz1[0, :] > 0.0) & (oz2[0, :] > 0.0)
    np_cnt = int(np.sum(np_valid))
    np_mean = (
        float(np.mean((1.0 - x1) * oz1[0, np_valid] + x1 * oz2[0, np_valid]))
        if np_cnt > 0
        else 0.0
    )
    sp_valid = (oz1[-1, :] > 0.0) & (oz2[-1, :] > 0.0)
    sp_cnt = int(np.sum(sp_valid))
    sp_mean = (
        float(np.mean((1.0 - x1) * oz1[-1, sp_valid] + x1 * oz2[-1, sp_valid]))
        if sp_cnt > 0
        else 0.0
    )

    out = np.empty_like(lat_flat)
    for k in range(lat_flat.size):
        lk = float(lat_flat[k])
        tk = float(total[k])
        if lk >= max_lat and np_cnt == 0:
            ok = float(ozone[k])
        elif lk <= min_lat and sp_cnt == 0:
            ok = float(ozone[k])
        elif tk <= 0.0:
            ok = 300.0
        elif lk >= max_lat:
            f = (lk - max_lat) * 0.1
            ok = f * (np_mean / tk) + (1.0 - f) * (float(ozone[k]) / tk)
        elif lk <= min_lat:
            f = (lk - min_lat) * 0.1
            ok = f * (sp_mean / tk) + (1.0 - f) * (float(ozone[k]) / tk)
        else:
            ok = float(ozone[k]) / tk
        out[k] = min(800.0, max(100.0, ok))

    return out.reshape(out_shape)


def _omi_wrap_tdate(tdate: float, strdate: float, enddate: float) -> float:
    """Wrap decimal-year date into OMI table coverage matching `o3totcol.f` L195-248."""
    tdate_temp = tdate
    if tdate >= enddate:
        tdate_temp = float(int(enddate)) + (tdate - float(int(tdate)))
        if tdate_temp > enddate:
            tdate_temp -= 1.0
    elif tdate <= strdate:
        tdate_temp = float(int(strdate)) + (tdate - float(int(tdate)))
        if tdate_temp < strdate:
            tdate_temp += 1.0
    elif 1994.899 <= tdate <= 1996.557:
        tdate_temp = tdate - 1.0 if tdate <= 1995.738 else tdate + 1.0
    return tdate_temp


def _regrid_omi_slice_2d(
    oz_slice: np.ndarray,
    omi_lats: np.ndarray,
    omi_lons: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Spatially regrid a single OMI `(nlat, nlon)` slice onto `(ny, nx)` preserving missing-data weights.

    Returns `(oz_num, oz_den)` of shape `(ny, nx)` (`float64`) such that for any
    time weight `x1`, CMAQ `o3totcol.f` lines 372-441 equal:
        `ozone_num = (1 - x1) * oz_num_prev + x1 * oz_num_next`
        `total     = (1 - x1) * oz_den_prev + x1 * oz_den_next`
    """
    lat_arr, lon_arr = np.broadcast_arrays(
        np.asarray(lat, dtype=np.float64),
        np.asarray(lon, dtype=np.float64),
    )
    out_shape = lat_arr.shape
    lat_flat = lat_arr.ravel()
    lon_flat = np.where(lon_arr.ravel() > 180.0, lon_arr.ravel() - 360.0, lon_arr.ravel())

    nlat, nlon = oz_slice.shape
    latm = np.clip(lat_flat, float(np.min(omi_lats)), float(np.max(omi_lats)))
    # omi_lats is descending (North -> South); negate for ascending searchsorted
    ilat = np.searchsorted(-omi_lats, -latm, side="right") - 1
    ilat = np.clip(ilat, 0, nlat - 2)
    x2 = (latm - omi_lats[ilat + 1]) / (omi_lats[ilat] - omi_lats[ilat + 1])

    lon_clamped = np.clip(lon_flat, float(omi_lons[0]), float(omi_lons[-1]))
    ilon = np.searchsorted(omi_lons, lon_clamped, side="right") - 1
    ilon = np.clip(ilon, 0, nlon - 2)
    x3 = (lon_clamped - omi_lons[ilon]) / (omi_lons[ilon + 1] - omi_lons[ilon])

    corners = (
        (oz_slice[ilat, ilon + 1], x2 * x3),
        (oz_slice[ilat, ilon], x2 * (1.0 - x3)),
        (oz_slice[ilat + 1, ilon + 1], (1.0 - x2) * x3),
        (oz_slice[ilat + 1, ilon], (1.0 - x2) * (1.0 - x3)),
    )
    oz_num = np.zeros_like(lat_flat)
    oz_den = np.zeros_like(lat_flat)
    for val, w in corners:
        valid = val > 0.0
        oz_num += np.where(valid, w * val, 0.0)
        oz_den += np.where(valid, w, 0.0)

    return oz_num.reshape(out_shape), oz_den.reshape(out_shape)


def build_daily_omi_maps(
    omi: OMITable,
    lat: np.ndarray,
    lon: np.ndarray,
    jdates: Sequence[int],
) -> dict[str, np.ndarray]:
    """Precompute regridded daily OMI ozone map pairs for CMAQ `o3totcol.f` timing.

    For each unique UTC date `jdate` (`YYYYDDD`), selects the OMI map pair
    `(it, it + 1)` that CMAQ's `o3totcol.f` picks at 00:00 UTC of that date
    (matching a CMAQ run starting at 00 UTC and remaining invariant across
    mid-day restarts). Stores deduplicated regridded 2D `(oz_num, oz_den)` maps,
    decimal-year timestamps, and polar-cap means for serialization into `grid.npz`.

    Args:
        omi: Parsed :class:`OMITable` from :func:`load_omi_table`.
        lat: Cell-center latitude `(ny, nx)` `[deg N]`.
        lon: Cell-center longitude `(ny, nx)` `[deg E]`.
        jdates: Sequence of IOAPI Julian dates (`YYYYDDD`) covered by the bundle.

    Returns:
        Dictionary of NumPy arrays keyed as `phot_omi_*` ready for `grid.npz`.
    """
    unique_dates = sorted({int(jd) for jd in jdates if int(jd) > 0})
    if not unique_dates:
        raise ValueError("build_daily_omi_maps requires at least one valid YYYYDDD date.")

    strdate = float(omi.times[0])
    enddate = float(omi.times[-1])
    min_lat = float(np.min(omi.lats))
    max_lat = float(np.max(omi.lats))

    n_dates = len(unique_dates)
    t_prev = np.zeros((n_dates,), dtype=np.float64)
    t_next = np.zeros((n_dates,), dtype=np.float64)
    prev_omi_idx = np.zeros((n_dates,), dtype=np.int32)
    next_omi_idx = np.zeros((n_dates,), dtype=np.int32)
    polar = np.zeros((n_dates, 6), dtype=np.float64)

    for di, jd in enumerate(unique_dates):
        jyear = jd // 1000
        jday = jd - jyear * 1000
        # 00:00:00 UTC of this date (identical bracket to 00:02:30 UTC first midpoint
        # because OMI daily maps are dated near 12 UTC).
        tdate_00 = float(jyear) + float(jday) * _yr2day(jyear)
        tdate_temp = _omi_wrap_tdate(tdate_00, strdate, enddate)
        it = int(np.searchsorted(omi.times, tdate_temp, side="right") - 1)
        it = max(0, min(it, len(omi.times) - 2))
        t_prev[di] = float(omi.times[it])
        t_next[di] = float(omi.times[it + 1])
        prev_omi_idx[di] = it
        next_omi_idx[di] = it + 1

        oz1 = omi.ozone[it]
        oz2 = omi.ozone[it + 1]
        np_valid = (oz1[0, :] > 0.0) & (oz2[0, :] > 0.0)
        if int(np.sum(np_valid)) > 0:
            polar[di, 0] = float(np.mean(oz1[0, np_valid]))
            polar[di, 1] = float(np.mean(oz2[0, np_valid]))
            polar[di, 2] = 1.0
        sp_valid = (oz1[-1, :] > 0.0) & (oz2[-1, :] > 0.0)
        if int(np.sum(sp_valid)) > 0:
            polar[di, 3] = float(np.mean(oz1[-1, sp_valid]))
            polar[di, 4] = float(np.mean(oz2[-1, sp_valid]))
            polar[di, 5] = 1.0

    # Deduplicate unique OMI time slices across all dates
    unique_slices = sorted(set(prev_omi_idx.tolist()) | set(next_omi_idx.tolist()))
    slice_to_pos = {s: idx for idx, s in enumerate(unique_slices)}
    prev_pos = np.asarray([slice_to_pos[int(s)] for s in prev_omi_idx], dtype=np.int32)
    next_pos = np.asarray([slice_to_pos[int(s)] for s in next_omi_idx], dtype=np.int32)

    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    ny, nx = lat_arr.shape
    maps = np.zeros((len(unique_slices), ny, nx), dtype=np.float64)
    weights = np.zeros((len(unique_slices), ny, nx), dtype=np.float64)
    for pos, omi_i in enumerate(unique_slices):
        m_num, m_den = _regrid_omi_slice_2d(
            omi.ozone[omi_i], omi.lats, omi.lons, lat_arr, lon_arr
        )
        maps[pos] = m_num
        weights[pos] = m_den

    return {
        "phot_omi_jdates": np.asarray(unique_dates, dtype=np.int32),
        "phot_omi_t_prev": t_prev,
        "phot_omi_t_next": t_next,
        "phot_omi_prev_idx": prev_pos,
        "phot_omi_next_idx": next_pos,
        "phot_omi_maps": maps,
        "phot_omi_weights": weights,
        "phot_omi_polar": polar,
        "phot_omi_meta": np.asarray([min_lat, max_lat, strdate, enddate], dtype=np.float64),
    }


@lru_cache(maxsize=2)
def _load_seas_strat_o3_arrays(
    path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return (
            np.asarray(data["lev_profile"], dtype=np.float64),
            np.asarray(data["time_profile"], dtype=np.float64),
            np.asarray(data["frac_o3_column"], dtype=np.float64),
        )


def seasonal_strat_o3_min(
    jdate: int,
    vgtop_pa: float,
    *,
    table_path: str | Path = DEFAULT_SEAS_STRAT_O3_PATH,
) -> float:
    """Compute CMAQ `MIN_STRATO3_FRAC` (`SEAS_STRAT_O3_MIN.F: SEASONAL_STRAT_O3`).

    Exact port of CMAQ v6.0 `SEAS_STRAT_O3_MIN.F` (McPeters & Labow 2012
    climatology), including the Fortran conversion constant
    `MBAR_PER_PA = 9.86923267e-3` (`1000 / STDATMPA`) used for `PTOP`.

    Args:
        jdate: Julian date in `YYYYDDD` format (e.g., `2022182` for July 1, 2022).
        vgtop_pa: Model top pressure `VGTOP` `[Pa]` (e.g., `5000.0` for 12SE1).
        table_path: Path to bundled `seas_strat_o3_min.npz` climatology table.

    Returns:
        Minimum acceptable stratospheric O3 column fraction (`MONTH_STRAT_03_FRAC`),
        scalar `float` (e.g., `0.439109` for `jdate=2022182`, `vgtop_pa=5000.0`).
    """
    lev_profile, time_profile, frac_o3_column = _load_seas_strat_o3_arrays(str(Path(table_path)))
    nlev = len(lev_profile)
    ntime = len(time_profile)

    jd = int(jdate)
    day = jd % 1000
    year = jd // 1000
    is_leap = ((year % 4) == 0 and (year % 100) != 0) or ((year % 400) == 0)
    time_frac = float(day) / (366.0 if is_leap else 365.0)

    if time_frac < float(time_profile[0]):
        it_lo = ntime - 1
        it_hi = 0
        t_lo = float(time_profile[ntime - 1]) - 1.0
        t_hi = float(time_profile[0])
    elif time_frac > float(time_profile[ntime - 1]):
        it_lo = ntime - 1
        it_hi = 0
        t_lo = float(time_profile[ntime - 1])
        t_hi = float(time_profile[0]) + 1.0
    else:
        it_lo = 0
        it_hi = 1
        t_lo = float(time_profile[0])
        t_hi = float(time_profile[1])
        for i in range(ntime - 1):
            if float(time_profile[i]) <= time_frac <= float(time_profile[i + 1]):
                it_lo = i
                it_hi = i + 1
                t_lo = float(time_profile[i])
                t_hi = float(time_profile[i + 1])
                break

    freq = 1.0 / (t_hi - t_lo)
    dt_hi = t_hi - time_frac
    dt_lo = time_frac - t_lo

    ptop = _SEAS_STRAT_MBAR_PER_PA * float(vgtop_pa)
    if ptop > float(lev_profile[0]):
        ilev = -1
    elif ptop <= float(lev_profile[nlev - 1]):
        ilev = nlev - 1
    else:
        ilev = nlev - 1
        for k in range(nlev - 1):
            if ptop <= float(lev_profile[k]) and ptop > float(lev_profile[k + 1]):
                ilev = k
                break

    if ilev < 0 or ilev >= nlev - 1:
        k_eff = max(ilev, 0)
        xcross = freq * (
            dt_hi * frac_o3_column[:, k_eff, it_lo]
            + dt_lo * frac_o3_column[:, k_eff, it_hi]
        )
    else:
        k_lo = ilev
        k_hi = ilev + 1
        dl_hi = float(lev_profile[k_hi]) - ptop
        dl_lo = ptop - float(lev_profile[k_lo])
        norm = freq / (float(lev_profile[k_hi]) - float(lev_profile[k_lo]))
        q_lo = dl_hi * (
            dt_hi * frac_o3_column[:, k_lo, it_lo]
            + dt_lo * frac_o3_column[:, k_lo, it_hi]
        )
        q_hi = dl_lo * (
            dt_hi * frac_o3_column[:, k_hi, it_lo]
            + dt_lo * frac_o3_column[:, k_hi, it_hi]
        )
        xcross = norm * (q_lo + q_hi)

    return float(np.min(xcross))
