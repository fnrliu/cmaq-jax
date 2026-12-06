"""Central registry for selectable EPA CMAQ v6.0 chemical mechanisms.

Supports full 3D coupled simulation and end-to-end automatic differentiation for:
- ``cb6r5_ae7_aq`` (default; 155 gas/het species, 361 reactions, 56 AE, 11 NR)
- ``cracmm2`` (189 gas/het species, 531 reactions, 53 AE, 2 NR)
- ``cracmm3`` (213 gas/het species, 614 reactions, 56 AE, 1 NR)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ._cmaq_data import resolve_cmaq_file

DEFAULT_MECHANISM: str = "cb6r5_ae7_aq"


@dataclass(frozen=True)
class MechanismSpec:
    """Metadata and CMAQ table paths for a supported chemical mechanism.

    Attributes:
        name: Canonical lowercase mechanism directory name (e.g., ``"cracmm3"``).
        beis4_profile: Biogenic GSPRO speciation profile in ``gspro_biogenics.txt``.
        isop_species: Canonical isoprene gas species name (``"ISOP"`` or ``"ISO"``).
        form_species: Canonical formaldehyde gas species name (``"FORM"`` or ``"HCHO"``).
        def_rel: Relative path under ``CCTM/src/`` to ``mech_<name>.def``.
        gc_nml_rel: Relative path under ``CCTM/src/`` to ``GC_<name>.nml``.
        ae_nml_rel: Relative path under ``CCTM/src/`` to ``AE_<name>.nml``.
        nr_nml_rel: Relative path under ``CCTM/src/`` to ``NR_<name>.nml``.
        csqy_rel: Relative path under ``CCTM/src/`` to ``CSQY_DATA_<name>``.
        chem_control_rel: Relative path under ``CCTM/src/`` to ``CMAQ_Chem_Control_<name>.nml``.
    """

    name: str
    beis4_profile: str
    isop_species: str
    form_species: str
    def_rel: str
    gc_nml_rel: str
    ae_nml_rel: str
    nr_nml_rel: str
    csqy_rel: str
    chem_control_rel: str

    @property
    def def_path(self) -> Path:
        return resolve_cmaq_file(self.def_rel)

    @property
    def gc_nml_path(self) -> Path:
        return resolve_cmaq_file(self.gc_nml_rel)

    @property
    def ae_nml_path(self) -> Path:
        return resolve_cmaq_file(self.ae_nml_rel)

    @property
    def nr_nml_path(self) -> Path:
        return resolve_cmaq_file(self.nr_nml_rel)

    @property
    def csqy_path(self) -> Path:
        return resolve_cmaq_file(self.csqy_rel)

    @property
    def chem_control_path(self) -> Path:
        return resolve_cmaq_file(self.chem_control_rel)


def _make_spec(
    name: str,
    *,
    beis4_profile: str,
    isop_species: str,
    form_species: str,
) -> MechanismSpec:
    prefix = f"MECHS/{name}"
    return MechanismSpec(
        name=name,
        beis4_profile=beis4_profile,
        isop_species=isop_species,
        form_species=form_species,
        def_rel=f"{prefix}/mech_{name}.def",
        gc_nml_rel=f"{prefix}/GC_{name}.nml",
        ae_nml_rel=f"{prefix}/AE_{name}.nml",
        nr_nml_rel=f"{prefix}/NR_{name}.nml",
        csqy_rel=f"{prefix}/CSQY_DATA_{name}",
        chem_control_rel=f"{prefix}/CMAQ_Chem_Control_{name}.nml",
    )


MECHANISM_REGISTRY: dict[str, MechanismSpec] = {
    "cb6r5_ae7_aq": _make_spec(
        "cb6r5_ae7_aq",
        beis4_profile="B10C6AE7",
        isop_species="ISOP",
        form_species="FORM",
    ),
    "cracmm2": _make_spec(
        "cracmm2",
        beis4_profile="CRACMM2",
        isop_species="ISO",
        form_species="HCHO",
    ),
    "cracmm3": _make_spec(
        "cracmm3",
        beis4_profile="CRACMM3",
        isop_species="ISO",
        form_species="HCHO",
    ),
}

SUPPORTED_MECHANISMS: tuple[str, ...] = tuple(MECHANISM_REGISTRY.keys())

_ALIASES: dict[str, str] = {
    "cb6r5": "cb6r5_ae7_aq",
    "cb6r5-ae7-aq": "cb6r5_ae7_aq",
    "cb6r5_ae7_aq": "cb6r5_ae7_aq",
    "cracmm2": "cracmm2",
    "cracmm2_aq": "cracmm2",
    "cracmm3": "cracmm3",
    "cracmm3_aq": "cracmm3",
}


def normalize_mechanism_name(name: str) -> str:
    """Normalize a user-supplied mechanism name to its canonical registry key."""
    key = name.strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(
        f"Unsupported chemical mechanism {name!r}. "
        f"Supported mechanisms: {', '.join(SUPPORTED_MECHANISMS)}."
    )


def get_mechanism_spec(name: str = DEFAULT_MECHANISM) -> MechanismSpec:
    """Look up the :class:`MechanismSpec` for ``name`` (case-insensitive)."""
    canonical = normalize_mechanism_name(name)
    return MECHANISM_REGISTRY[canonical]


def list_mechanisms() -> tuple[str, ...]:
    """Return the tuple of supported canonical chemical mechanism names."""
    return SUPPORTED_MECHANISMS


def infer_mechanism_name(mech_name: str) -> str | None:
    """Best-effort canonical mechanism lookup from a parsed ``Mechanism.name`` string."""
    key = mech_name.strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    for canonical in SUPPORTED_MECHANISMS:
        if canonical in key:
            return canonical
    return None
