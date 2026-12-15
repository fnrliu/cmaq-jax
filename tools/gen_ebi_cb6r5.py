#!/usr/bin/env python3
"""Mechanically generate JAX EBI rate and prod/loss kernels from CMAQ v6.0 Fortran.

Reads CMAQ v6.0's untouched CB6r5_AE7_AQ EBI sources:
  - ``CCTM/src/MECHS/cb6r5_ae7_aq/RXNS_DATA_MODULE.F90`` (validation)
  - ``CCTM/src/gas/ebi_cb6r5_ae7_aq/hrdata_mod.F`` (EBI species parameters)
  - ``CCTM/src/gas/ebi_cb6r5_ae7_aq/hrinit.F`` (EBISP list & per-species RTOL)
  - ``CCTM/src/gas/ebi_cb6r5_ae7_aq/hrrates.F`` (active RXRAT assignments)
  - ``CCTM/src/gas/ebi_cb6r5_ae7_aq/hrprodloss.F`` (PROD, LOSS, PNEG(PAR))

Maps every EBI-local species name to cmaq-jax's 0-based species index (failing
loudly if any species name is missing or any reaction label differs from
``RXNS_DATA_MODULE.F90``), preserves Fortran's exact left-to-right term order
and double-precision literals, and writes:
  ``src/cmaq_jax/solvers/ebi_cb6r5_generated.py``

Usage:
  python tools/gen_ebi_cb6r5.py [--cmaq-root external/CMAQ] [--output src/cmaq_jax/solvers/ebi_cb6r5_generated.py]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cmaq_jax.box import CB6r5Model  # noqa: E402
from cmaq_jax.mechparse.rxns_fortran import read_rxns_data_module  # noqa: E402

_BOILERPLATE = {"SUBROUTINE HRRATES", "SUBROUTINE HRPRODLOSS", "USE HRDATA", "IMPLICIT NONE", "RETURN", "END"}


def _git_sha(repo: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "UNKNOWN"


def _join_fixed_fortran_statements(path: Path) -> list[tuple[int, str]]:
    """Join fixed-form Fortran 77/90 statements, tracking starting 1-based line numbers."""
    stmts: list[tuple[int, str]] = []
    cur_line = 0
    cur_text = ""
    for lineno, raw in enumerate(path.read_text().splitlines(), 1):
        if not raw.strip():
            continue
        if raw[0] in ("C", "c", "*", "!"):
            continue
        code = raw.split("!", 1)[0]
        if not code.strip():
            continue
        # Fixed-form continuation: column 6 (index 5) non-blank and not '0'
        if len(code) >= 6 and code[5] not in (" ", "0"):
            cur_text += " " + code[6:].strip()
        else:
            if cur_text:
                stmts.append((cur_line, cur_text))
            cur_line = lineno
            cur_text = code[6:].strip() if len(code) > 6 else code.strip()
    if cur_text:
        stmts.append((cur_line, cur_text))
    return stmts


def _fortran_d_to_float_literal(tok: str) -> str:
    """Convert a Fortran D-exponent literal (e.g. '4.0000D-02') to Python float literal."""
    s = tok.strip().replace("D", "e").replace("d", "e")
    # Validate parseability as IEEE float64
    float(s)
    return s


def _parse_hrdata_species(path: Path) -> list[tuple[str, int]]:
    txt = path.read_text()
    marker = "c..Species indices"
    if marker not in txt:
        raise ValueError(f"Could not find {marker!r} section in {path}")
    section = txt.split(marker, 1)[1]
    pairs = re.findall(r"INTEGER\s*,\s*PARAMETER\s*::\s*(\w+)\s*=\s*(\d+)", section)
    if not pairs:
        raise ValueError(f"No species parameters parsed from {path}")
    out = [(name.upper(), int(idx)) for name, idx in pairs]
    # Verify contiguous 1..N
    for expected, (name, idx) in enumerate(out, 1):
        if idx != expected:
            raise ValueError(f"Non-contiguous EBI species index for {name}: expected {expected}, got {idx}")
    return out


def _parse_hrinit(path: Path) -> tuple[list[str], dict[str, str]]:
    txt = path.read_text()
    ebisp_matches = re.findall(r"EBISP\s*\(\s*(\d+)\s*\)\s*=\s*(\w+)", txt)
    ebisp_matches_sorted = sorted(((int(i), name.upper()) for i, name in ebisp_matches), key=lambda x: x[0])
    for expected, (idx, name) in enumerate(ebisp_matches_sorted, 1):
        if idx != expected:
            raise ValueError(f"Non-contiguous EBISP index for {name}: expected {expected}, got {idx}")
    ebisp = [name for _, name in ebisp_matches_sorted]

    rtol_matches = re.findall(r"RTOL\s*\(\s*(\w+)\s*\)\s*=\s*([0-9.+\-DdEe]+)", txt)
    rtol: dict[str, str] = {}
    for name, val in rtol_matches:
        rtol[name.upper()] = _fortran_d_to_float_literal(val)
    return ebisp, rtol


def _parse_hrrates(path: Path) -> list[tuple[int, int, list[str]]]:
    """Return list of (lineno, rxn_1based, [reactant_names...]) in Fortran order."""
    stmts = _join_fixed_fortran_statements(path)
    out: list[tuple[int, int, list[str]]] = []
    for lineno, stmt in stmts:
        if stmt.upper() in _BOILERPLATE:
            continue
        m = re.fullmatch(
            r"RXRAT\s*\(\s*(\d+)\s*\)\s*=\s*RKI\s*\(\s*(\d+)\s*\)(.*)",
            stmt,
            flags=re.IGNORECASE,
        )
        if not m:
            raise ValueError(f"Unrecognized statement in {path}:{lineno}: {stmt!r}")
        rxn_lhs = int(m.group(1))
        rxn_rhs = int(m.group(2))
        if rxn_lhs != rxn_rhs:
            raise ValueError(f"Reaction index mismatch in {path}:{lineno}: {rxn_lhs} != {rxn_rhs}")
        rest = m.group(3).strip()
        reactants = re.findall(r"\*\s*YC\s*\(\s*(\w+)\s*\)", rest, flags=re.IGNORECASE)
        reconstructed = " ".join(f"* YC({sp})" for sp in reactants)
        if re.sub(r"\s+", "", rest).upper() != re.sub(r"\s+", "", reconstructed).upper():
            raise ValueError(f"Failed to parse full reactant product in {path}:{lineno}: {stmt!r}")
        if not reactants:
            raise ValueError(f"Expected >=1 reactant in {path}:{lineno}: {stmt!r}")
        out.append((lineno, rxn_lhs, [sp.upper() for sp in reactants]))
    return out


def _parse_sum_terms(rhs: str, path: Path, lineno: int) -> list[tuple[str | None, int]] | None:
    """Parse a PROD/LOSS/PNEG RHS into [(coeff_str_or_None, rxn_1based), ...] or None for 0.0D0."""
    rhs_clean = rhs.strip()
    if re.fullmatch(r"0\.0+[DdEe][+-]?0*|0\.0+[Dd]0", rhs_clean):
        return None
    # Split on '+' that is NOT immediately preceded by D/d/E/e (exponent sign)
    parts = re.split(r"(?<![DdEe])\+", rhs_clean)
    terms: list[tuple[str | None, int]] = []
    for part in parts:
        p = part.strip()
        m_bare = re.fullmatch(r"RXRAT\s*\(\s*(\d+)\s*\)", p, flags=re.IGNORECASE)
        if m_bare:
            terms.append((None, int(m_bare.group(1))))
            continue
        m_scaled = re.fullmatch(
            r"([0-9]+\.?[0-9]*(?:[DdEe][+-]?[0-9]+)?)\s*\*\s*RXRAT\s*\(\s*(\d+)\s*\)",
            p,
            flags=re.IGNORECASE,
        )
        if m_scaled:
            terms.append((_fortran_d_to_float_literal(m_scaled.group(1)), int(m_scaled.group(2))))
            continue
        raise ValueError(f"Unrecognized PROD/LOSS term in {path}:{lineno}: {p!r} (full RHS: {rhs!r})")
    return terms


def _parse_hrprodloss(
    path: Path,
) -> tuple[
    list[tuple[int, str, list[tuple[str | None, int]] | None]],
    list[tuple[int, str, list[tuple[str | None, int]] | None]],
    tuple[int, str, list[tuple[str | None, int]]],
]:
    stmts = _join_fixed_fortran_statements(path)
    prods: list[tuple[int, str, list[tuple[str | None, int]] | None]] = []
    losses: list[tuple[int, str, list[tuple[str | None, int]] | None]] = []
    pnegs: list[tuple[int, str, list[tuple[str | None, int]]]] = []
    for lineno, stmt in stmts:
        if stmt.upper() in _BOILERPLATE:
            continue
        m = re.fullmatch(r"(PROD|LOSS|PNEG)\s*\(\s*(\w+)\s*\)\s*=\s*(.+)", stmt, flags=re.IGNORECASE)
        if not m:
            raise ValueError(f"Unrecognized statement in {path}:{lineno}: {stmt!r}")
        kind = m.group(1).upper()
        spc = m.group(2).upper()
        terms = _parse_sum_terms(m.group(3), path, lineno)
        if kind == "PROD":
            prods.append((lineno, spc, terms))
        elif kind == "LOSS":
            losses.append((lineno, spc, terms))
        elif kind == "PNEG":
            if terms is None:
                raise ValueError(f"Unexpected zero PNEG in {path}:{lineno}")
            pnegs.append((lineno, spc, terms))
    if len(pnegs) != 1 or pnegs[0][1] != "PAR":
        raise ValueError(f"Expected exactly one PNEG(PAR) statement, got {[(s, l) for l, s, _ in pnegs]}")
    return prods, losses, pnegs[0]


def generate(cmaq_root: Path, output_path: Path) -> None:
    ebi_dir = cmaq_root / "CCTM" / "src" / "gas" / "ebi_cb6r5_ae7_aq"
    mech_dir = cmaq_root / "CCTM" / "src" / "MECHS" / "cb6r5_ae7_aq"
    cmaq_sha = _git_sha(cmaq_root)

    # 1. Load cmaq-jax CB6r5_AE7_AQ mechanism & verify against CMAQ RXNS_DATA_MODULE.F90
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    rxns_f = read_rxns_data_module(mech_dir / "RXNS_DATA_MODULE.F90")
    if model.mech.n_reactions != rxns_f.nrxns:
        raise ValueError(
            f"Reaction count mismatch: cmaq-jax={model.mech.n_reactions} vs CMAQ={rxns_f.nrxns}"
        )
    for k, (rxn, f_lbl) in enumerate(zip(model.mech.reactions, rxns_f.rxlabel)):
        if rxn.label.strip().upper() != f_lbl.strip().upper():
            raise ValueError(
                f"Reaction {k} label mismatch: cmaq-jax={rxn.label!r} vs CMAQ RKI({k + 1})={f_lbl!r}"
            )

    # 2. Parse hrdata_mod.F species and map by name to cmaq-jax 0-based species indices
    ebi_species = _parse_hrdata_species(ebi_dir / "hrdata_mod.F")
    if len(ebi_species) != model.mech.n_species:
        raise ValueError(
            f"Species count mismatch: hrdata_mod.F={len(ebi_species)} vs cmaq-jax={model.mech.n_species}"
        )
    name_to_jax: dict[str, int] = {}
    for sp_name, _ebi_idx in ebi_species:
        if sp_name not in model.mech.species_index:
            raise KeyError(
                f"EBI species {sp_name!r} from hrdata_mod.F not found in cmaq-jax cb6r5_ae7_aq mechanism"
            )
        name_to_jax[sp_name] = int(model.mech.species_index[sp_name])

    # 3. Parse hrinit.F EBISP and RTOL
    ebisp_names, rtol_by_name = _parse_hrinit(ebi_dir / "hrinit.F")
    if len(rtol_by_name) != len(ebi_species):
        raise ValueError(f"RTOL count {len(rtol_by_name)} != N_SPEC {len(ebi_species)}")
    for sp_name, _ in ebi_species:
        if sp_name not in rtol_by_name:
            raise KeyError(f"Missing RTOL for species {sp_name!r} in hrinit.F")
    rtol_by_jax: list[str] = [""] * model.mech.n_species
    for sp_name, val in rtol_by_name.items():
        rtol_by_jax[name_to_jax[sp_name]] = val

    # 4. Parse hrrates.F and hrprodloss.F
    rates = _parse_hrrates(ebi_dir / "hrrates.F")
    prods, losses, pneg_par = _parse_hrprodloss(ebi_dir / "hrprodloss.F")

    defined_rxrats = {rxn_1 for _, rxn_1, _ in rates}
    if {s for _, s, _ in prods} != set(ebisp_names):
        raise ValueError("PROD species set in hrprodloss.F does not match EBISP in hrinit.F")
    if {s for _, s, _ in losses} != set(ebisp_names):
        raise ValueError("LOSS species set in hrprodloss.F does not match EBISP in hrinit.F")

    for kind_list in (prods, losses):
        for lineno, spc, terms in kind_list:
            if terms is None:
                continue
            for _, rxn_1 in terms:
                if rxn_1 not in defined_rxrats:
                    raise ValueError(
                        f"hrprodloss.F:{lineno} ({spc}) references RXRAT({rxn_1}) which is not computed in hrrates.F"
                    )
    for _, rxn_1 in pneg_par[2]:
        if rxn_1 not in defined_rxrats:
            raise ValueError(f"hrprodloss.F:{pneg_par[0]} (PNEG(PAR)) references undefined RXRAT({rxn_1})")

    # 5. Emit src/cmaq_jax/solvers/ebi_cb6r5_generated.py
    lines: list[str] = []
    lines.append('"""AUTO-GENERATED CMAQ v6.0 EBI kernels for ``cb6r5_ae7_aq``.')
    lines.append("")
    lines.append("DO NOT EDIT BY HAND. Regenerate with:")
    lines.append("    python tools/gen_ebi_cb6r5.py")
    lines.append("")
    lines.append(f"CMAQ v6.0 reference SHA: {cmaq_sha}")
    lines.append("Reference sources:")
    lines.append("  - CCTM/src/MECHS/cb6r5_ae7_aq/RXNS_DATA_MODULE.F90")
    lines.append("  - CCTM/src/gas/ebi_cb6r5_ae7_aq/hrdata_mod.F")
    lines.append("  - CCTM/src/gas/ebi_cb6r5_ae7_aq/hrinit.F")
    lines.append("  - CCTM/src/gas/ebi_cb6r5_ae7_aq/hrrates.F")
    lines.append("  - CCTM/src/gas/ebi_cb6r5_ae7_aq/hrprodloss.F")
    lines.append('"""')
    lines.append("")
    lines.append("from __future__ import annotations")
    lines.append("")
    lines.append("import jax")
    lines.append("")
    lines.append(f'CMAQ_REF_SHA: str = "{cmaq_sha}"')
    lines.append(f"N_SPEC: int = {len(ebi_species)}")
    lines.append(f"N_RXNS: int = {rxns_f.nrxns}")
    lines.append(f"N_EBISP: int = {len(ebisp_names)}")
    lines.append("")
    lines.append("# Species names in CMAQ hrdata_mod.F 1-based EBI order (index k -> EBI_SPECIES_NAMES[k-1]).")
    lines.append("EBI_SPECIES_NAMES: tuple[str, ...] = (")
    for i in range(0, len(ebi_species), 6):
        chunk = ", ".join(f'"{name}"' for name, _ in ebi_species[i : i + 6])
        lines.append(f"    {chunk},")
    lines.append(")")
    lines.append("")
    lines.append("# Explicit name map from EBI species parameters (hrdata_mod.F) to cmaq-jax 0-based indices.")
    lines.append("EBI_NAME_TO_JAX_INDEX: dict[str, int] = {")
    for sp_name, ebi_idx in ebi_species:
        lines.append(f'    "{sp_name}": {name_to_jax[sp_name]},  # hrdata_mod.F: {sp_name} = {ebi_idx}')
    lines.append("}")
    lines.append("")
    lines.append("# 0-based cmaq-jax indices of the 142 EBI species (hrinit.F EBISP(1:142)).")
    lines.append("EBISP_INDICES: tuple[int, ...] = (")
    for i in range(0, len(ebisp_names), 8):
        chunk = ", ".join(str(name_to_jax[nm]) for nm in ebisp_names[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append(")")
    lines.append("")
    lines.append("# Per-species relative tolerances ordered by cmaq-jax 0-based species index (hrinit.F L296-450).")
    lines.append("RTOL_BY_JAX_INDEX: tuple[float, ...] = (")
    for i in range(0, len(rtol_by_jax), 6):
        chunk = ", ".join(rtol_by_jax[i : i + 6])
        lines.append(f"    {chunk},")
    lines.append(")")
    lines.append("")
    lines.append("")
    lines.append(
        "def hrrates(yc: tuple[jax.Array, ...], rki: jax.Array) -> dict[int, jax.Array]:"
    )
    lines.append(
        '    """Compute active reaction rates ``RXRAT(k)`` (1-based Fortran keys; ``hrrates.F``)."""'
    )
    lines.append("    rxrat: dict[int, jax.Array] = {}")
    for lineno, rxn_1, reactants in rates:
        rhs_parts = [f"rki[{rxn_1 - 1}]"] + [f"yc[{name_to_jax[sp]}]" for sp in reactants]
        rhs_expr = " * ".join(rhs_parts)
        sp_comment = " * ".join(reactants)
        lines.append(f"    rxrat[{rxn_1}] = {rhs_expr}  # hrrates.F L{lineno}: RKI({rxn_1}) * {sp_comment}")
    lines.append("    return rxrat")
    lines.append("")
    lines.append("")

    def _format_terms(terms: list[tuple[str | None, int]] | None) -> str:
        if terms is None:
            return "zero"
        rendered = []
        for coeff, rxn_1 in terms:
            if coeff is None:
                rendered.append(f"rxrat[{rxn_1}]")
            else:
                rendered.append(f"{coeff} * rxrat[{rxn_1}]")
        if len(rendered) == 1:
            return rendered[0]
        return "(\n        " + "\n        + ".join(rendered) + "\n    )"

    lines.append(
        "def hrprodloss("
    )
    lines.append("    rxrat: dict[int, jax.Array], zero: jax.Array")
    lines.append(") -> tuple[dict[int, jax.Array], dict[int, jax.Array], jax.Array]:")
    lines.append(
        '    """Compute ``PROD(s)``, ``LOSS(s)``, and ``PNEG(PAR)`` (``hrprodloss.F``)."""'
    )
    lines.append("    prod: dict[int, jax.Array] = {}")
    lines.append("    loss: dict[int, jax.Array] = {}")
    prod_map = {spc: (lineno, terms) for lineno, spc, terms in prods}
    loss_map = {spc: (lineno, terms) for lineno, spc, terms in losses}
    for spc in ebisp_names:
        jidx = name_to_jax[spc]
        p_line, p_terms = prod_map[spc]
        l_line, l_terms = loss_map[spc]
        lines.append(f"    # {spc} (jax_idx={jidx}; hrprodloss.F L{p_line}, L{l_line})")
        lines.append(f"    prod[{jidx}] = {_format_terms(p_terms)}")
        lines.append(f"    loss[{jidx}] = {_format_terms(l_terms)}")
    pneg_line, _, pneg_terms = pneg_par
    lines.append(f"    # PNEG(PAR) (hrprodloss.F L{pneg_line})")
    lines.append(f"    pneg_par = {_format_terms(pneg_terms)}")
    lines.append("    return prod, loss, pneg_par")
    lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    print(
        f"Generated {output_path} ({len(lines)} lines): "
        f"{len(rates)} active RXRATs, {len(ebisp_names)} EBISP PROD/LOSS pairs, CMAQ SHA {cmaq_sha}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cmaq-root", type=Path, default=REPO_ROOT / "external" / "CMAQ")
    p.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "src" / "cmaq_jax" / "solvers" / "ebi_cb6r5_generated.py",
    )
    args = p.parse_args()
    generate(args.cmaq_root, args.output)


if __name__ == "__main__":
    main()
