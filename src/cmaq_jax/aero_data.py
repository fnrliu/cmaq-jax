"""CMAQ AERO7/AERO6 aerosol species metadata and immutable JAX PyTree state.

Ports the aerosol species property definitions, modal constants, and namelist
mapping from CMAQ v6.0 ``AERO_DATA.F`` and ``AE_cb6r5_ae7_aq.nml``.

Modes (last axis of length 3, matching CMAQ ``iait=1, iacc=2, icor=3``):
- ``0``: Aitken mode (``I``)
- ``1``: Accumulation mode (``J``)
- ``2``: Coarse mode (``K``)

Units (matching CMAQ ``CGRID`` / ``AERO_DATA`` conventions):
- ``mass``: ``(..., n_aerospc, 3)`` ``[ug m^-3]``
- ``num``:  ``(..., 3)`` ``[# m^-3]`` (0th moment ``M0``)
- ``srf``:  ``(..., 3)`` ``[m^2 m^-3]`` (dry surface area ``pi * M2_dry``)
- ``mw``:   ``(n_aerospc,)`` ``[g mol^-1]``
- ``density``: ``(n_aerospc,)`` ``[kg m^-3]``
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Mapping

import jax
import jax.numpy as jnp
import numpy as np

# Mode indices (0-based)
N_MODE: int = 3
IAIT: int = 0
IACC: int = 1
ICOR: int = 2
MODE_SUFFIXES: tuple[str, str, str] = ("I", "J", "K")
MODE_NAMES: tuple[str, str, str] = ("AITKEN", "ACCUM", "COARSE")

# Fundamental & modal constants from CMAQ const_mod.f90 & AERO_DATA.F
PI: float = float(np.pi)
F6PI: float = 6.0 / PI

CONMIN: float = 1.0e-23  # [ug m^-3] minimum aerosol species concentration
EVAPMIN: float = 1.0e-20  # [ug m^-3]
MIN_NUMCONC: float = CONMIN  # [# m^-3]
MIN_M2CONC: float = CONMIN  # [m^2 m^-3]
MIN_M3CONC: float = CONMIN  # [m^3 m^-3]
DENSMIN: float = 1000.0  # [kg m^-3] minimum modal density in GETPAR

DEF_DIAM: tuple[float, float, float] = (15.0e-9, 80.0e-9, 600.0e-9)  # [m]
MIN_DG_DRY: tuple[float, float, float] = (1.0e-9, 30.0e-9, 120.0e-9)  # [m]
MAX_DG_DRY: tuple[float, float, float] = (80.0e-9, 500.0e-9, 100.0e-6)  # [m]
MIN_DG_WET: tuple[float, float, float] = (1.0e-9, 30.0e-9, 120.0e-9)  # [m]
MAX_DG_WET: tuple[float, float, float] = (160.0e-9, 1500.0e-9, 300.0e-6)  # [m]

DEF_SIGMA_G: tuple[float, float, float] = (1.70, 2.0, 2.2)  # [dimensionless]
MIN_SIGMA_G: float = 1.05  # [dimensionless]
MAX_SIGMA_G: float = 2.5001  # [dimensionless]
MIN_L2SG: float = float(np.log(MIN_SIGMA_G) ** 2)
MAX_L2SG: float = float(np.log(MAX_SIGMA_G) ** 2)
DEF_L2SG: tuple[float, float, float] = tuple(float(np.log(s) ** 2) for s in DEF_SIGMA_G)

from ._cmaq_data import resolve_cmaq_file

DEFAULT_AE_NML_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/AE_cb6r5_ae7_aq.nml")

# Species whose coarse-mode CGRID name omits the 'K' suffix (AERO_DATA.F L1013-1016)
_COARSE_NO_SUFFIX: frozenset[str] = frozenset({"ACORS", "ASOIL", "ASEACAT", "ADE_CORS"})


@dataclass(frozen=True)
class AeroSpeciesMeta:
    """Static metadata for one bulk aerosol species from CMAQ ``AERO_DATA.F`` ``aerolist``."""

    bulkname: str
    density: float  # [kg m^-3]
    no_m2wet: bool  # True for water / H3O+ (excluded from dry M2/M3)
    is_tracer: bool  # True for diagnostic tracers (excluded from mass/M3)
    charge: int  # Ionic valence for electroneutrality charge balance
    is_om: bool  # True for organic matter species
    kappa_org: float  # Hygroscopicity parameter for OA [dimensionless]
    optic_surr: str = "DUST"  # Refractive-index optical surrogate (AERO_DATA.F aerolist%optic_surr)
    min_conc: float = CONMIN  # [ug m^-3]


# Master species table in exact CMAQ AERO_DATA.F `aerolist` order.
# Densities [kg m^-3], flags, charges, kappaorg, and optic_surr values match AERO_DATA.F L239-417.
AEROLIST_META: tuple[AeroSpeciesMeta, ...] = (
    AeroSpeciesMeta("ASO4", 1800.0, False, False, -2, False, 0.00, "SOLUTE"),
    AeroSpeciesMeta("ANO3", 1800.0, False, False, -1, False, 0.00, "SOLUTE"),
    AeroSpeciesMeta("ACL", 2200.0, False, False, -1, False, 0.00, "SOLUTE"),
    AeroSpeciesMeta("ANH4", 1800.0, False, False, 1, False, 0.00, "SOLUTE"),
    AeroSpeciesMeta("ANA", 2200.0, False, False, 1, False, 0.00, "SOLUTE"),
    AeroSpeciesMeta("AMG", 2200.0, False, False, 2, False, 0.00, "DUST"),
    AeroSpeciesMeta("AK", 2200.0, False, False, 1, False, 0.00, "DUST"),
    AeroSpeciesMeta("ACA", 2200.0, False, False, 2, False, 0.00, "DUST"),
    AeroSpeciesMeta("APOC", 1400.0, False, False, 0, True, 0.00, "DUST"),
    AeroSpeciesMeta("APNCOM", 1400.0, False, False, 0, True, 0.00, "DUST"),
    AeroSpeciesMeta("AEC", 2200.0, False, False, 0, False, 0.00, "SOOT"),
    AeroSpeciesMeta("AFE", 2200.0, False, False, 0, False, 0.00, "DUST"),
    AeroSpeciesMeta("AOTHR", 2200.0, False, False, 0, False, 0.00, "DUST"),
    AeroSpeciesMeta("AAL", 2200.0, False, False, 0, False, 0.00, "DUST"),
    AeroSpeciesMeta("ASI", 2200.0, False, False, 0, False, 0.00, "DUST"),
    AeroSpeciesMeta("ATI", 2200.0, False, False, 0, False, 0.00, "DUST"),
    AeroSpeciesMeta("AMN", 2200.0, False, False, 0, False, 0.00, "DUST"),
    AeroSpeciesMeta("AH2O", 1000.0, True, False, 0, False, 0.00, "WATER"),
    AeroSpeciesMeta("AORGH2O", 1000.0, True, False, 0, False, 0.00, "WATER"),
    AeroSpeciesMeta("AH3OP", 1000.0, True, True, 0, False, 0.00, "WATER"),
    AeroSpeciesMeta("AALK1", 1400.0, False, False, 0, True, 0.07, "DUST"),
    AeroSpeciesMeta("AALK2", 1400.0, False, False, 0, True, 0.06, "DUST"),
    AeroSpeciesMeta("AXYL1", 1480.0, False, False, 0, True, 0.17, "DUST"),
    AeroSpeciesMeta("AXYL2", 1480.0, False, False, 0, True, 0.11, "DUST"),
    AeroSpeciesMeta("AXYL3", 1330.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("ATOL1", 1240.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("ATOL2", 1240.0, False, False, 0, True, 0.10, "DUST"),
    AeroSpeciesMeta("ATOL3", 1450.0, False, False, 0, True, 0.20, "DUST"),
    AeroSpeciesMeta("ABNZ1", 1400.0, False, False, 0, True, 0.19, "DUST"),
    AeroSpeciesMeta("ABNZ2", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("ABNZ3", 1400.0, False, False, 0, True, 0.23, "DUST"),
    AeroSpeciesMeta("ATRP1", 1400.0, False, False, 0, True, 0.10, "DUST"),
    AeroSpeciesMeta("ATRP2", 1400.0, False, False, 0, True, 0.10, "DUST"),
    AeroSpeciesMeta("AISO1", 1400.0, False, False, 0, True, 0.14, "DUST"),
    AeroSpeciesMeta("AISO2", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("AISO3", 1400.0, False, False, 0, True, 0.21, "DUST"),
    AeroSpeciesMeta("ASQT", 1400.0, False, False, 0, True, 0.07, "DUST"),
    AeroSpeciesMeta("AHOM", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("AELHOM", 1400.0, False, False, 0, True, 0.09, "DUST"),
    AeroSpeciesMeta("APAH1", 1480.0, False, False, 0, True, 0.08, "DUST"),
    AeroSpeciesMeta("APAH2", 1480.0, False, False, 0, True, 0.06, "DUST"),
    AeroSpeciesMeta("APAH3", 1550.0, False, False, 0, True, 0.09, "DUST"),
    AeroSpeciesMeta("AOLGA", 1400.0, False, False, 0, True, 0.18, "DUST"),
    AeroSpeciesMeta("AOLGB", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("AORGC", 1400.0, False, False, 0, True, 0.12, "DUST"),
    AeroSpeciesMeta("ASOIL", 2600.0, False, False, 0, False, 0.00, "DUST"),
    AeroSpeciesMeta("ACORS", 2200.0, False, False, 0, False, 0.00, "DUST"),
    AeroSpeciesMeta("ASEACAT", 2200.0, False, False, 1, False, 0.00, "SOLUTE"),
    AeroSpeciesMeta("ASEAST", 2200.0, False, True, -1, False, 0.00, "SOLUTE"),
    AeroSpeciesMeta("AMTNO3", 1400.0, False, False, 0, True, 0.11, "DUST"),
    AeroSpeciesMeta("AISOPNN", 1400.0, False, False, 0, True, 0.32, "DUST"),
    AeroSpeciesMeta("AMTHYD", 1400.0, False, False, 0, True, 0.07, "DUST"),
    AeroSpeciesMeta("AIETET", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("AIEOS", 1400.0, False, False, 0, True, 0.30, "DUST"),
    AeroSpeciesMeta("ADIM", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("AIMGA", 1400.0, False, False, 0, True, 0.18, "DUST"),
    AeroSpeciesMeta("AIMOS", 1400.0, False, False, 0, True, 0.36, "DUST"),
    AeroSpeciesMeta("AISO3NOS", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("AISO3OS", 1400.0, False, False, 0, True, 0.30, "DUST"),
    AeroSpeciesMeta("AMT1", 1400.0, False, False, 0, True, 0.08, "DUST"),
    AeroSpeciesMeta("AMT2", 1400.0, False, False, 0, True, 0.08, "DUST"),
    AeroSpeciesMeta("AMT3", 1400.0, False, False, 0, True, 0.09, "DUST"),
    AeroSpeciesMeta("AMT4", 1400.0, False, False, 0, True, 0.07, "DUST"),
    AeroSpeciesMeta("AMT5", 1400.0, False, False, 0, True, 0.07, "DUST"),
    AeroSpeciesMeta("AMT6", 1400.0, False, False, 0, True, 0.05, "DUST"),
    AeroSpeciesMeta("AMT7", 1400.0, False, False, 0, True, 0.06, "DUST"),
    AeroSpeciesMeta("AGLY", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("ALVPO1", 1400.0, False, False, 0, True, 0.05, "DUST"),
    AeroSpeciesMeta("ASVPO1", 1400.0, False, False, 0, True, 0.05, "DUST"),
    AeroSpeciesMeta("ASVPO2", 1400.0, False, False, 0, True, 0.04, "DUST"),
    AeroSpeciesMeta("ASVPO3", 1400.0, False, False, 0, True, 0.03, "DUST"),
    AeroSpeciesMeta("AIVPO1", 1400.0, False, False, 0, True, 0.03, "DUST"),
    AeroSpeciesMeta("ALVOO1", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("ALVOO2", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("ASVOO1", 1400.0, False, False, 0, True, 0.11, "DUST"),
    AeroSpeciesMeta("ASVOO2", 1400.0, False, False, 0, True, 0.09, "DUST"),
    AeroSpeciesMeta("ASVOO3", 1400.0, False, False, 0, True, 0.08, "DUST"),
    AeroSpeciesMeta("APCSO", 1400.0, False, False, 0, True, 0.12, "DUST"),
    AeroSpeciesMeta("AAVB1", 1400.0, False, False, 0, True, 0.20, "DUST"),
    AeroSpeciesMeta("AAVB2", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("AAVB3", 1400.0, False, False, 0, True, 0.14, "DUST"),
    AeroSpeciesMeta("AAVB4", 1400.0, False, False, 0, True, 0.12, "DUST"),
    # CRACMM SVOCs and LVOCs (AERO_DATA.F L340-359)
    AeroSpeciesMeta("AOP3", 1400.0, False, False, 0, True, 0.05, "DUST"),
    AeroSpeciesMeta("AROCN2ALK", 1400.0, False, False, 0, True, 0.05, "DUST"),
    AeroSpeciesMeta("AROCN1ALK", 1400.0, False, False, 0, True, 0.05, "DUST"),
    AeroSpeciesMeta("AROCP0ALK", 1400.0, False, False, 0, True, 0.04, "DUST"),
    AeroSpeciesMeta("AROCP1ALK", 1400.0, False, False, 0, True, 0.03, "DUST"),
    AeroSpeciesMeta("AROCP2ALK", 1400.0, False, False, 0, True, 0.03, "DUST"),
    AeroSpeciesMeta("AROCP3ALK", 1400.0, False, False, 0, True, 0.03, "DUST"),
    AeroSpeciesMeta("AROCN2OXY2", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("AROCN2OXY4", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("AROCN2OXY8", 1400.0, False, False, 0, True, 0.15, "DUST"),
    AeroSpeciesMeta("AROCN1OXY1", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("AROCN1OXY3", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("AROCN1OXY6", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("AROCP0OXY2", 1400.0, False, False, 0, True, 0.11, "DUST"),
    AeroSpeciesMeta("AROCP0OXY4", 1400.0, False, False, 0, True, 0.11, "DUST"),
    AeroSpeciesMeta("AROCP1OXY1", 1400.0, False, False, 0, True, 0.09, "DUST"),
    AeroSpeciesMeta("AROCP1OXY3", 1400.0, False, False, 0, True, 0.09, "DUST"),
    AeroSpeciesMeta("AROCP2OXY2", 1400.0, False, False, 0, True, 0.08, "DUST"),
    AeroSpeciesMeta("AROCP3OXY2", 1400.0, False, False, 0, True, 0.08, "DUST"),
    AeroSpeciesMeta("ABR", 2200.0, False, False, -1, False, 0.00, "SOLUTE"),
    # Species created for CRACMM (AERO_DATA.F L382, L408-413)
    AeroSpeciesMeta("ASOAT", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("AISO4", 1400.0, False, False, 0, True, 0.21, "DUST"),
    AeroSpeciesMeta("AISO5", 1400.0, False, False, 0, True, 0.18, "DUST"),
    AeroSpeciesMeta("ATRPN", 1400.0, False, False, 0, True, 0.10, "DUST"),
    AeroSpeciesMeta("AHONIT", 1400.0, False, False, 0, True, 0.14, "DUST"),
    AeroSpeciesMeta("AGLYOLIG", 1400.0, False, False, 0, True, 0.13, "DUST"),
    AeroSpeciesMeta("AMTN1", 1400.0, False, False, 0, True, 0.17, "DUST"),
    AeroSpeciesMeta("AHMS", 1800.0, False, False, 0, False, 0.00, "SOLUTE"),
)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "mw",
        "mwinv",
        "density",
        "m3_factor",
        "vol_factor",
        "min_conc",
        "charge",
        "kappa_org",
        "mode_present",
        "wet_mass_mask",
        "dry_mass_mask",
        "om_mask",
        "is_tracer",
        "no_m2wet",
    ],
    meta_fields=[
        "species",
        "optic_surr",
        "n_aerospc",
        "aso4_idx",
        "ano3_idx",
        "acl_idx",
        "anh4_idx",
        "ana_idx",
        "amg_idx",
        "ak_idx",
        "aca_idx",
        "afe_idx",
        "amn_idx",
        "apoc_idx",
        "apncom_idx",
        "ah2o_idx",
        "aorgh2o_idx",
        "ah3op_idx",
        "asoil_idx",
        "acors_idx",
        "aseacat_idx",
        "aseast_idx",
        "ahms_idx",
        "abr_idx",
    ],
)
@dataclass(frozen=True)
class AeroTable:
    """Immutable JAX PyTree holding static aerosol species properties for a mechanism.

    Attributes:
        species: Bulk aerosol species names in ``AERO_DATA.F`` order, length ``n_aerospc``.
        species_index: Mapping from uppercase bulk name to 0-based species index.
        n_aerospc: Number of bulk aerosol chemical species (56 for CB6r5-AE7).
        mw: Molecular weights, shape ``(n_aerospc,)`` ``[g mol^-1]``.
        mwinv: Reciprocal molecular weights, shape ``(n_aerospc,)`` ``[mol g^-1]``.
        density: Component particle densities, shape ``(n_aerospc,)`` ``[kg m^-3]``.
        m3_factor: Conversion ``1e-9 * (6/pi) / density`` from mass ``[ug m^-3]`` to
            3rd moment ``M3`` ``[m^3 m^-3]``, shape ``(n_aerospc,)``.
        vol_factor: Conversion ``1e-9 / density`` from mass ``[ug m^-3]`` to
            physical volume ``[m^3 m^-3]``, shape ``(n_aerospc,)``.
        min_conc: Species minimum concentrations, shape ``(n_aerospc, 3)`` ``[ug m^-3]``.
        charge: Ionic charge per species, shape ``(n_aerospc,)`` ``[dimensionless]``.
        kappa_org: Organic hygroscopicity parameter, shape ``(n_aerospc,)`` ``[dimensionless]``.
        mode_present: Boolean availability across ``(Aitken, Accum, Coarse)``,
            shape ``(n_aerospc, 3)`` ``[bool]``.
        wet_mass_mask: Active non-tracer species per mode for wet ``M3``/mass,
            shape ``(n_aerospc, 3)`` ``[bool]``.
        dry_mass_mask: Active non-tracer, non-water species per mode for dry ``M3``/mass,
            shape ``(n_aerospc, 3)`` ``[bool]``.
        om_mask: Non-tracer organic matter species mask, shape ``(n_aerospc,)`` ``[bool]``.
        is_tracer: Tracer species mask (e.g. ``AH3OP``, ``ASEAST``), shape ``(n_aerospc,)``.
        no_m2wet: Water/wet-only species mask (``AH2O``, ``AORGH2O``, ``AH3OP``),
            shape ``(n_aerospc,)``.
    """

    species: tuple[str, ...]
    optic_surr: tuple[str, ...]
    n_aerospc: int

    mw: jax.Array
    mwinv: jax.Array
    density: jax.Array
    m3_factor: jax.Array
    vol_factor: jax.Array
    min_conc: jax.Array
    charge: jax.Array
    kappa_org: jax.Array
    mode_present: jax.Array
    wet_mass_mask: jax.Array
    dry_mass_mask: jax.Array
    om_mask: jax.Array
    is_tracer: jax.Array
    no_m2wet: jax.Array

    # Named 0-based species indices (-1 when optional species is absent)
    aso4_idx: int
    ano3_idx: int
    acl_idx: int
    anh4_idx: int
    ana_idx: int
    amg_idx: int
    ak_idx: int
    aca_idx: int
    afe_idx: int
    amn_idx: int
    apoc_idx: int
    apncom_idx: int
    ah2o_idx: int
    aorgh2o_idx: int
    ah3op_idx: int
    asoil_idx: int
    acors_idx: int
    aseacat_idx: int
    aseast_idx: int
    ahms_idx: int
    abr_idx: int

    @property
    def species_index(self) -> dict[str, int]:
        """Mapping from uppercase bulk name to 0-based species index."""
        return {name: i for i, name in enumerate(self.species)}

    def modal_name(self, spc_idx: int, mode: int) -> str:
        """Return CMAQ CGRID modal species name (e.g. ``'ASO4J'``, ``'ASOIL'``)."""
        bulk = self.species[spc_idx]
        if mode == ICOR and bulk in _COARSE_NO_SUFFIX:
            return bulk
        return f"{bulk}{MODE_SUFFIXES[mode]}"


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["mass", "num", "srf"],
    meta_fields=[],
)
@dataclass(frozen=True)
class AeroState:
    """Prognostic modal aerosol state separating mass, number, and surface area.

    Supports single-cell shapes or arbitrary leading batch/spatial dimensions
    (e.g., 1D column ``(nz, ...)`` or 3D grid ``(nz, ny, nx, ...)``).

    Attributes:
        mass: Speciated aerosol mass concentrations, shape ``(..., n_aerospc, 3)``
            ``[ug m^-3]`` across Aitken (0), Accumulation (1), and Coarse (2) modes.
        num: Modal number concentrations (0th moment ``M0``), shape ``(..., 3)``
            ``[# m^-3]``.
        srf: Modal dry surface area concentrations (``pi * M2_dry``),
            shape ``(..., 3)`` ``[m^2 m^-3]``, matching CMAQ ``CGRID``
            ``SRFATKN``/``SRFACC``/``SRFCOR``.
    """

    mass: jax.Array
    num: jax.Array
    srf: jax.Array

    @classmethod
    def zeros(
        cls,
        table: AeroTable,
        batch_shape: tuple[int, ...] = (),
        *,
        floor: float = CONMIN,
    ) -> AeroState:
        """Construct a clean background ``AeroState`` with masked minimum concentrations.

        Args:
            table: Static ``AeroTable`` for the mechanism.
            batch_shape: Optional leading batch/spatial dimensions (default ``()``).
            floor: Minimum concentration floor ``[ug m^-3, # m^-3, m^2 m^-3]`` applied
                to active species/modes (default ``CONMIN = 1e-23``).

        Returns:
            ``AeroState`` with ``float64`` arrays of shapes
            ``mass: (*batch_shape, n_aerospc, 3)``, ``num: (*batch_shape, 3)``,
            ``srf: (*batch_shape, 3)``.
        """
        present = jnp.asarray(table.mode_present, dtype=jnp.bool_)
        mass_cell = jnp.where(present, jnp.asarray(floor, dtype=jnp.float64), 0.0)
        mass = jnp.broadcast_to(mass_cell, (*batch_shape, table.n_aerospc, N_MODE)).copy()
        num = jnp.full((*batch_shape, N_MODE), floor, dtype=jnp.float64)
        srf = jnp.full((*batch_shape, N_MODE), floor * PI, dtype=jnp.float64)
        return cls(mass=mass, num=num, srf=srf)

    @classmethod
    def from_dict(
        cls,
        table: AeroTable,
        species_ugm3: Mapping[str, float],
        num: tuple[float, float, float] | jax.Array | np.ndarray,
        srf: tuple[float, float, float] | jax.Array | np.ndarray,
        *,
        floor: float = CONMIN,
    ) -> AeroState:
        """Construct a single-cell ``AeroState`` from CMAQ modal species names.

        Args:
            table: Static ``AeroTable``.
            species_ugm3: Mapping of modal species names (e.g. ``{'ASO4J': 5.0,
                'ANO3J': 2.0, 'ASOIL': 1.0}``) to mass concentrations ``[ug m^-3]``.
            num: Modal number concentrations ``(3,)`` ``[# m^-3]``.
            srf: Modal dry surface area concentrations ``(3,)`` ``[m^2 m^-3]``.
            floor: Background concentration floor for unspecified active species
                ``[ug m^-3]``.

        Returns:
            Single-cell ``AeroState`` with ``mass: (n_aerospc, 3)``,
            ``num: (3,)``, ``srf: (3,)``.
        """
        present = np.asarray(table.mode_present, dtype=bool)
        mass_np = np.where(present, float(floor), 0.0).astype(np.float64)

        modal_lookup: dict[str, tuple[int, int]] = {}
        for i in range(table.n_aerospc):
            for m in range(N_MODE):
                if present[i, m]:
                    modal_lookup[table.modal_name(i, m).upper()] = (i, m)

        for raw_name, val in species_ugm3.items():
            key = raw_name.strip().upper()
            if key not in modal_lookup:
                raise KeyError(f"Unknown or inactive modal aerosol species {raw_name!r}")
            i, m = modal_lookup[key]
            mass_np[i, m] = float(val)

        return cls(
            mass=jnp.asarray(mass_np, dtype=jnp.float64),
            num=jnp.asarray(num, dtype=jnp.float64),
            srf=jnp.asarray(srf, dtype=jnp.float64),
        )

    @classmethod
    def from_modal_params(
        cls,
        table: AeroTable,
        species_ugm3: Mapping[str, float],
        dg_dry: tuple[float, float, float] = DEF_DIAM,
        sigma_g: tuple[float, float, float] = DEF_SIGMA_G,
        *,
        floor: float = CONMIN,
    ) -> AeroState:
        """Construct a consistent single-cell ``AeroState`` from mass + dry ``(D_g, sigma_g)``.

        Computes ``num`` ``[# m^-3]`` and dry ``srf = pi * M2_dry`` ``[m^2 m^-3]``
        using exact lognormal moment closure from dry ``M3``:
        ``M0 = M3_dry / (D_g^3 * exp(4.5 * ln^2(sigma_g)))`` and
        ``M2_dry = M0 * D_g^2 * exp(2.0 * ln^2(sigma_g))``.

        Args:
            table: Static ``AeroTable``.
            species_ugm3: Modal species mass concentrations ``[ug m^-3]``.
            dg_dry: Dry geometric mean diameters ``(3,)`` ``[m]``.
            sigma_g: Geometric standard deviations ``(3,)`` ``[dimensionless]``.
            floor: Background concentration floor ``[ug m^-3]``.

        Returns:
            Self-consistent single-cell ``AeroState``.
        """
        tmp = cls.from_dict(table, species_ugm3, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), floor=floor)
        dry_mask = jnp.asarray(table.dry_mass_mask, dtype=jnp.bool_)
        m3_fac = jnp.asarray(table.m3_factor, dtype=jnp.float64)[:, None]
        m3_dry = jnp.maximum(jnp.sum(jnp.where(dry_mask, tmp.mass * m3_fac, 0.0), axis=0), MIN_M3CONC)

        dg = jnp.asarray(dg_dry, dtype=jnp.float64)
        l2sg = jnp.log(jnp.asarray(sigma_g, dtype=jnp.float64)) ** 2
        num = jnp.maximum(m3_dry / (dg**3 * jnp.exp(4.5 * l2sg)), MIN_NUMCONC)
        m2_dry = jnp.maximum(num * dg**2 * jnp.exp(2.0 * l2sg), MIN_M2CONC)
        srf = PI * m2_dry
        return cls(mass=tmp.mass, num=num, srf=srf)


_AE_LINE_RE = re.compile(
    r"^\s*'([^']+)'\s*,\s*([+-]?\d+(?:\.\d*)?(?:[eEdD][+-]?\d+)?)\s*,\s*([TFtf])\s*,\s*([TFtf])\s*,\s*([TFtf])(?:\s*,\s*'([^']*)')?"
)


def _parse_ae_namelist(path: Path) -> dict[str, tuple[float, tuple[bool, bool, bool], str]]:
    """Parse species MW [g/mol], (Aitken, Accum, Coarse) flags, and OPTICS override from AE namelist."""
    parsed: dict[str, tuple[float, tuple[bool, bool, bool], str]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("!"):
                continue
            m = _AE_LINE_RE.match(stripped)
            if not m:
                continue
            name = m.group(1).strip().upper()
            if name in ("NUM", "SRF"):
                continue
            mw = float(m.group(2).replace("D", "E").replace("d", "e"))
            modes = (
                m.group(3).upper() == "T",
                m.group(4).upper() == "T",
                m.group(5).upper() == "T",
            )
            optics_override = (m.group(6) or "").strip().upper()
            parsed[name] = (mw, modes, optics_override)
    return parsed


def load_aero_table(ae_nml_path: str | Path = DEFAULT_AE_NML_PATH) -> AeroTable:
    """Build an ``AeroTable`` matching CMAQ ``AERO_DATA.F`` ``map_aero`` ordering.

    Args:
        ae_nml_path: Path to a CMAQ ``AE_*.nml`` species namelist
            (defaults to ``AE_cb6r5_ae7_aq.nml``).

    Returns:
        Compiled immutable ``AeroTable`` PyTree with exact CMAQ MWs, densities,
        charges, optical surrogates, and mode-availability masks.
    """
    nml_map = _parse_ae_namelist(Path(ae_nml_path))

    species: list[str] = []
    optic_surr_list: list[str] = []
    mw_list: list[float] = []
    dens_list: list[float] = []
    min_conc_list: list[tuple[float, float, float]] = []
    charge_list: list[int] = []
    korg_list: list[float] = []
    present_list: list[tuple[bool, bool, bool]] = []
    tracer_list: list[bool] = []
    no_m2wet_list: list[bool] = []
    om_list: list[bool] = []

    seen: set[str] = set()
    for meta in AEROLIST_META:
        key = meta.bulkname.upper()
        if key not in nml_map:
            continue
        mw, modes, optics_override = nml_map[key]
        if not any(modes):
            continue
        seen.add(key)
        species.append(key)
        optic_surr_list.append(optics_override if optics_override else meta.optic_surr.strip().upper())
        mw_list.append(mw)
        dens_list.append(meta.density)
        min_conc_list.append((meta.min_conc, meta.min_conc, meta.min_conc))
        charge_list.append(meta.charge)
        korg_list.append(meta.kappa_org)
        present_list.append(modes)
        tracer_list.append(meta.is_tracer)
        no_m2wet_list.append(meta.no_m2wet)
        om_list.append(meta.is_om)

    missing_meta = sorted(set(nml_map.keys()) - seen)
    if missing_meta:
        raise ValueError(
            f"AE namelist {ae_nml_path} contains species missing from AEROLIST_META: {missing_meta}"
        )

    n_spc = len(species)
    spc_idx = {name: i for i, name in enumerate(species)}

    mw_arr = np.asarray(mw_list, dtype=np.float64)
    dens_arr = np.asarray(dens_list, dtype=np.float64)
    present_arr = np.asarray(present_list, dtype=bool)
    tracer_arr = np.asarray(tracer_list, dtype=bool)
    no_m2wet_arr = np.asarray(no_m2wet_list, dtype=bool)
    om_arr = np.asarray(om_list, dtype=bool)

    wet_mass_mask = present_arr & (~tracer_arr[:, None])
    dry_mass_mask = wet_mass_mask & (~no_m2wet_arr[:, None])
    om_mask = om_arr & (~tracer_arr)

    def _req(name: str) -> int:
        if name not in spc_idx:
            raise ValueError(f"Required CMAQ aerosol species {name!r} missing from {ae_nml_path}")
        return spc_idx[name]

    def _opt(name: str) -> int:
        return spc_idx.get(name, -1)

    return AeroTable(
        species=tuple(species),
        optic_surr=tuple(optic_surr_list),
        n_aerospc=n_spc,
        mw=jnp.asarray(mw_arr, dtype=jnp.float64),
        mwinv=jnp.asarray(1.0 / mw_arr, dtype=jnp.float64),
        density=jnp.asarray(dens_arr, dtype=jnp.float64),
        m3_factor=jnp.asarray(1.0e-9 * F6PI / dens_arr, dtype=jnp.float64),
        vol_factor=jnp.asarray(1.0e-9 / dens_arr, dtype=jnp.float64),
        min_conc=jnp.asarray(min_conc_list, dtype=jnp.float64),
        charge=jnp.asarray(charge_list, dtype=jnp.float64),
        kappa_org=jnp.asarray(korg_list, dtype=jnp.float64),
        mode_present=jnp.asarray(present_arr, dtype=jnp.bool_),
        wet_mass_mask=jnp.asarray(wet_mass_mask, dtype=jnp.bool_),
        dry_mass_mask=jnp.asarray(dry_mass_mask, dtype=jnp.bool_),
        om_mask=jnp.asarray(om_mask, dtype=jnp.bool_),
        is_tracer=jnp.asarray(tracer_arr, dtype=jnp.bool_),
        no_m2wet=jnp.asarray(no_m2wet_arr, dtype=jnp.bool_),
        aso4_idx=_req("ASO4"),
        ano3_idx=_req("ANO3"),
        acl_idx=_req("ACL"),
        anh4_idx=_req("ANH4"),
        ana_idx=_req("ANA"),
        amg_idx=_req("AMG"),
        ak_idx=_req("AK"),
        aca_idx=_req("ACA"),
        afe_idx=_req("AFE"),
        amn_idx=_req("AMN"),
        apoc_idx=_opt("APOC"),
        apncom_idx=_opt("APNCOM"),
        ah2o_idx=_req("AH2O"),
        aorgh2o_idx=_opt("AORGH2O"),
        ah3op_idx=_req("AH3OP"),
        asoil_idx=_req("ASOIL"),
        acors_idx=_req("ACORS"),
        aseacat_idx=_req("ASEACAT"),
        aseast_idx=_opt("ASEAST"),
        ahms_idx=_opt("AHMS"),
        abr_idx=_opt("ABR"),
    )


_ICBC_MOMENT_FLOOR: float = 1.1e-30
_ONE_THIRD: float = 1.0 / 3.0
_TWO_THIRDS: float = 2.0 / 3.0
_KGPMG: float = 1.0e-9


def check_aero_icbc(
    aero: AeroState,
    table: AeroTable,
    *,
    lm2wet: bool = False,
    use_m2: bool = True,
    is_bc: bool = False,
    jacobm: jax.Array | float | None = None,
    return_lstat: bool = False,
) -> AeroState | tuple[AeroState, jax.Array]:
    """Check and repair aerosol IC/BC modal size distributions (CMAQ ``CHECK_AERO_ICBC``).

    Direct differentiable JAX port of ``SUBROUTINE CHECK_AERO_ICBC`` in CMAQ v6.0
    ``CCTM/src/aero/aero6/AERO_DATA.F`` (L1788-2215). For each mode (Aitken,
    Accumulation, Coarse), diagnoses ``ln^2(sigma_g)`` and dry geometric mean
    diameter ``D_g,dry`` from ``(num, M2 = srf / pi, M3_dry, M3_wet)`` and enforces
    moment floors and ``[MIN_L2SG, MAX_L2SG]`` / ``[MIN_DG_DRY, MAX_DG_DRY]`` limits:

    - ``LSTAT = 0``: All parameters within limits (bitwise unchanged).
    - ``LSTAT = 4 / 14``: ``l2sg`` barely / strongly out of ``[MIN_L2SG, MAX_L2SG]``;
      clamps ``l2sg`` and recomputes ``srf`` (and ``num`` via ``D_g,dry``).
    - ``LSTAT = 5 / 15``: ``D_g,dry`` barely / strongly out of ``[MIN_DG_DRY, MAX_DG_DRY]``;
      clamps ``D_g,dry`` and recomputes ``num`` and ``srf``.
    - ``LSTAT = 6 / 16``: Both ``l2sg`` and ``D_g,dry`` out of bounds; clamps both
      and recomputes ``num`` and ``srf``.
    - ``LSTAT = 11``: ``M3_dry < 1.1e-30`` or ``M3_wet < 1.1e-30``; computes moments
      from ``max(mass, CONMIN)`` with ``DEF_DIAM`` / ``DEF_L2SG`` (leaves output
      ``mass`` untouched, matching CMAQ ``AERO_DATA.F``).
    - ``LSTAT = 12``: ``num < 1.1e-30``; resets to ``DEF_DIAM`` / ``DEF_L2SG`` and
      recomputes ``num`` and ``srf``.
    - ``LSTAT = 13``: ``M2 < 1.1e-30`` or ``not use_m2``; keeps ``num``, sets
      ``l2sg = DEF_L2SG``, and recomputes ``srf``.

    Uses double-``where`` guards on every ``log`` and fractional power so reverse-mode
    adjoints and HVPs remain finite (no ``NaN`` gradients) even on degenerate inputs.

    Args:
        aero: Modal aerosol state with ``mass: (*batch, n_aerospc, 3)`` ``[ug m^-3]``,
            ``num: (*batch, 3)`` ``[# m^-3]``, ``srf: (*batch, 3)`` ``[m^2 m^-3]``.
        table: Static :class:`AeroTable` providing species densities and dry/wet masks.
        lm2wet: If ``False`` (CMAQ default), input/output ``srf`` corresponds to dry
            second moment ``M2_dry``; if ``True``, wet second moment ``M2_wet``
            (``BC_AERO_M2WET``).
        use_m2: If ``True`` (CMAQ default), diagnose ``sigma_g`` from input ``srf``;
            if ``False``, overwrite ``srf`` using ``DEF_L2SG`` (``BC_AERO_M2USE``).
        is_bc: ``True`` when checking lateral boundary conditions (``rdbcon.F`` path,
            mass in ``kg m^-3`` or coupled ``kg m^-2`` when ``jacobm`` is given);
            ``False`` when checking initial conditions (``load_cgrid.F`` path,
            ``ug m^-3``).
        jacobm: Optional boundary vertical Jacobian ``JACOBM_BND`` ``[m]`` of shape
            ``(*batch,)`` used only when ``is_bc=True`` to match ``rdbcon.F``'s
            post-coupling threshold/floor scaling. ``None`` uses ``1.0``.
        return_lstat: If ``True``, also return integer ``LSTAT`` codes of shape
            ``(*batch, 3)`` ``[int32]``.

    Returns:
        Checked :class:`AeroState` (or ``(checked_aero, lstat)`` when
        ``return_lstat=True``).
    """
    num_orig = jnp.asarray(aero.num)
    srf_orig = jnp.asarray(aero.srf)
    mass_in = jnp.asarray(aero.mass, dtype=jnp.float64)
    num_in = jnp.asarray(num_orig, dtype=jnp.float64)
    srf_in = jnp.asarray(srf_orig, dtype=jnp.float64)

    has_jac = is_bc and (jacobm is not None)
    if is_bc:
        if jacobm is not None:
            jac_arr = jnp.asarray(jacobm, dtype=jnp.float64)
            jac_m = jac_arr[..., None, None]
            jac_s = jac_arr[..., None]
            mass_work = mass_in * (_KGPMG * jac_m)
            num_work = num_in * jac_s
            srf_work = srf_in * jac_s
        else:
            jac_s = None
            mass_work = mass_in * _KGPMG
            num_work = num_in
            srf_work = srf_in
    else:
        jac_s = None
        mass_work = mass_in
        num_work = num_in
        srf_work = srf_in

    f1pi = 1.0 / PI
    m2_work = srf_work * f1pi

    rhoinv_f6pi = (F6PI / jnp.asarray(table.density, dtype=jnp.float64))[:, None]
    dry_mask = jnp.asarray(table.dry_mass_mask, dtype=jnp.bool_)
    wet_mask = jnp.asarray(table.wet_mass_mask, dtype=jnp.bool_)

    m3dry_raw = jnp.sum(jnp.where(dry_mask, mass_work * rhoinv_f6pi, 0.0), axis=-2)
    m3wet_raw = jnp.sum(jnp.where(wet_mask, mass_work * rhoinv_f6pi, 0.0), axis=-2)
    if is_bc:
        m3dry = m3dry_raw
        m3wet = m3wet_raw
    else:
        m3dry = m3dry_raw * _KGPMG
        m3wet = m3wet_raw * _KGPMG

    cond_11 = (m3dry < _ICBC_MOMENT_FLOOR) | (m3wet < _ICBC_MOMENT_FLOOR)
    cond_12 = (~cond_11) & (num_work < _ICBC_MOMENT_FLOOR)
    cond_13 = (~cond_11) & (~cond_12) & ((m2_work < _ICBC_MOMENT_FLOOR) | (not use_m2))
    cond_else = (~cond_11) & (~cond_12) & (~cond_13)

    # Double-where guards so log/pow never see <= 0 on inactive branches
    safe_m3dry = jnp.where(m3dry >= _ICBC_MOMENT_FLOOR, m3dry, 1.0)
    safe_m3wet = jnp.where(m3wet >= _ICBC_MOMENT_FLOOR, m3wet, 1.0)
    safe_num = jnp.where(num_work >= _ICBC_MOMENT_FLOOR, num_work, 1.0)
    safe_m2 = jnp.where(m2_work >= _ICBC_MOMENT_FLOOR, m2_work, 1.0)

    def_l2sg = jnp.asarray(DEF_L2SG, dtype=jnp.float64)
    def_diam = jnp.asarray(DEF_DIAM, dtype=jnp.float64)
    min_dg_dry = jnp.asarray(MIN_DG_DRY, dtype=jnp.float64)
    max_dg_dry = jnp.asarray(MAX_DG_DRY, dtype=jnp.float64)
    min_l2sg = jnp.asarray(MIN_L2SG, dtype=jnp.float64)
    max_l2sg = jnp.asarray(MAX_L2SG, dtype=jnp.float64)

    # Branch 11: dry or wet M3 below limit (AERO_DATA.F L2031-2068)
    # Note: CMAQ floors local IBCON to CONMIND and recomputes M3 without multiplying
    # by KGPMG (and never writes floored masses back to IBCON0).
    mass_11 = jnp.where(wet_mask, jnp.maximum(mass_work, CONMIN), mass_work)
    m3dry_11 = jnp.sum(jnp.where(dry_mask, mass_11 * rhoinv_f6pi, 0.0), axis=-2)
    m3wet_11 = jnp.sum(jnp.where(wet_mask, mass_11 * rhoinv_f6pi, 0.0), axis=-2)
    safe_m3dry_11 = jnp.where(m3dry_11 > 0.0, m3dry_11, 1.0)
    safe_m3wet_11 = jnp.where(m3wet_11 > 0.0, m3wet_11, 1.0)
    num_11 = safe_m3dry_11 * jnp.exp(-4.5 * def_l2sg) / (def_diam**3)
    m3_11_sel = safe_m3wet_11 if lm2wet else safe_m3dry_11
    m2_11 = jnp.exp(_ONE_THIRD * jnp.log(num_11) + _TWO_THIRDS * jnp.log(m3_11_sel) - def_l2sg)

    # Branch 12: number below limit (AERO_DATA.F L2069-2083)
    num_12 = safe_m3dry * jnp.exp(-4.5 * def_l2sg) / (def_diam**3)
    m3_ref = safe_m3wet if lm2wet else safe_m3dry
    m2_12 = jnp.exp(_ONE_THIRD * jnp.log(num_12) + _TWO_THIRDS * jnp.log(m3_ref) - def_l2sg)

    # Branch 13: M2 below limit or USE_M2=False (AERO_DATA.F L2084-2100)
    num_13 = safe_num
    m2_13 = jnp.exp(_ONE_THIRD * jnp.log(safe_num) + _TWO_THIRDS * jnp.log(m3_ref) - def_l2sg)

    # Branch ELSE: diagnose L2SG and DGDRY against limits (AERO_DATA.F L2101-2161)
    l2sg_raw = _ONE_THIRD * jnp.log(safe_num) + _TWO_THIRDS * jnp.log(m3_ref) - jnp.log(safe_m2)
    sg_barely = ((l2sg_raw < min_l2sg) & (l2sg_raw > 0.95 * min_l2sg)) | (
        (l2sg_raw > max_l2sg) & (l2sg_raw < 1.05 * max_l2sg)
    )
    sg_bad = (l2sg_raw < 0.95 * min_l2sg) | (l2sg_raw > 1.05 * max_l2sg)
    lstat_sg = jnp.where(sg_barely, 4, jnp.where(sg_bad, 14, 0))
    l2sg_c = jnp.clip(l2sg_raw, min_l2sg, max_l2sg)

    dgdry_raw = (safe_m3dry / safe_num * jnp.exp(-4.5 * l2sg_c)) ** _ONE_THIRD
    dg_barely = ((dgdry_raw > 0.95 * min_dg_dry) & (dgdry_raw < min_dg_dry)) | (
        (dgdry_raw > max_dg_dry) & (dgdry_raw < 1.05 * max_dg_dry)
    )
    dg_bad = (dgdry_raw < 0.95 * min_dg_dry) | (dgdry_raw > 1.05 * max_dg_dry)
    # Matches AERO_DATA.F L2130-2147 verbatim (L2142 tests LSTAT .EQ. 4 .OR. .EQ. 12,
    # so LSTAT=14 stays 14 when DGDRY is also strongly out of bounds; NUM/M2 are identical
    # because both satisfy LSTAT > 0).
    lstat_else = jnp.where(
        dg_barely,
        jnp.where(lstat_sg == 4, 6, jnp.where(lstat_sg == 0, 5, lstat_sg)),
        jnp.where(
            dg_bad,
            jnp.where(lstat_sg == 4, 16, jnp.where(lstat_sg == 0, 15, lstat_sg)),
            lstat_sg,
        ),
    )
    dgdry_c = jnp.clip(dgdry_raw, min_dg_dry, max_dg_dry)

    num_else = jnp.where(
        lstat_else > 0,
        safe_m3dry * jnp.exp(-4.5 * l2sg_c) / (dgdry_c**3),
        safe_num,
    )
    m2_else = jnp.exp(_ONE_THIRD * jnp.log(num_else) + _TWO_THIRDS * jnp.log(m3_ref) - l2sg_c)

    lstat = jnp.where(
        cond_11,
        11,
        jnp.where(cond_12, 12, jnp.where(cond_13, 13, lstat_else)),
    ).astype(jnp.int32)

    num_work_fixed = jnp.where(
        cond_11,
        num_11,
        jnp.where(cond_12, num_12, jnp.where(cond_13, num_13, num_else)),
    )
    m2_work_fixed = jnp.where(
        cond_11,
        m2_11,
        jnp.where(cond_12, m2_12, jnp.where(cond_13, m2_13, m2_else)),
    )
    srf_work_fixed = m2_work_fixed * PI

    if has_jac:
        assert jac_s is not None
        safe_jac = jnp.where(jac_s > 0.0, jac_s, 1.0)
        num_fixed = num_work_fixed / safe_jac
        srf_fixed = srf_work_fixed / safe_jac
    else:
        num_fixed = num_work_fixed
        srf_fixed = srf_work_fixed

    # Bitwise identity for distributions already within limits
    in_limits = (
        cond_else
        & (l2sg_raw >= min_l2sg)
        & (l2sg_raw <= max_l2sg)
        & (dgdry_raw >= min_dg_dry)
        & (dgdry_raw <= max_dg_dry)
    )
    num_out = jnp.where(in_limits, num_orig, num_fixed.astype(num_orig.dtype))
    srf_out = jnp.where(in_limits, srf_orig, srf_fixed.astype(srf_orig.dtype))

    aero_out = AeroState(mass=aero.mass, num=num_out, srf=srf_out)
    if return_lstat:
        return aero_out, lstat
    return aero_out

