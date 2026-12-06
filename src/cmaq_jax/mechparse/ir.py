"""Intermediate representation (IR) for CMAQ chemical mechanisms."""

from __future__ import annotations

from dataclasses import dataclass

# Constant/background species in CMAQ mechanisms that are NOT ODE state variables.
# Their concentrations are folded into reaction rate constants RKI after evaluation.
CONST_SPECIES: frozenset[str] = frozenset({"M", "O2", "N2", "H2O", "CH4", "H2"})


@dataclass(frozen=True)
class Reaction:
    """Single chemical reaction in CMAQ chemmech conventions."""

    index: int
    label: str
    reactants: tuple[str, ...]
    const_reactants: tuple[str, ...]
    products: tuple[tuple[float, str], ...]
    ktype: int
    iorder: int
    rtdat: tuple[float, float, float]
    rfdat: tuple[float, float, float, float, float] | None = None
    phot_name: str | None = None
    het_name: str | None = None
    ref_label: str | None = None
    ref_index: int | None = None

    @property
    def nreact(self) -> int:
        return len(self.reactants)

    @property
    def nprdct(self) -> int:
        return len(self.products)


@dataclass(frozen=True)
class Mechanism:
    """Complete parsed CMAQ chemical mechanism."""

    name: str
    kunits: int  # 2 = [CM] (molec/cm3, s), 1 = [PPM] (ppm, min)
    species: tuple[str, ...]
    reactions: tuple[Reaction, ...]
    constants: dict[str, float]
    photab: tuple[str, ...]
    hetero: tuple[str, ...]

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def n_reactions(self) -> int:
        return len(self.reactions)

    @property
    def species_index(self) -> dict[str, int]:
        return {s: i for i, s in enumerate(self.species)}

    @property
    def reaction_index(self) -> dict[str, int]:
        return {r.label: r.index for r in self.reactions}

    @property
    def photab_index(self) -> dict[str, int]:
        return {p: i for i, p in enumerate(self.photab)}

    @property
    def hetero_index(self) -> dict[str, int]:
        return {h: i for i, h in enumerate(self.hetero)}

    def const_rxn_indices(self, const_spc: str) -> tuple[int, ...]:
        """0-based reaction indices that consume constant species `const_spc`."""
        return tuple(
            r.index for r in self.reactions if const_spc in r.const_reactants
        )
