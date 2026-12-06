"""Parser for CMAQ chemmech `.def` chemical mechanism files."""

from __future__ import annotations

import re
from pathlib import Path

from .ir import CONST_SPECIES, Mechanism, Reaction

# Matches standard floats as well as Fortran shorthand missing 'E', e.g. `8.3-11`.
_FORTRAN_EXP_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$")


def _parse_float(token: str) -> float:
    s = token.strip().replace("D", "E").replace("d", "e")
    m = _FORTRAN_EXP_RE.match(s)
    if m:
        s = f"{m.group(1)}e{m.group(2)}"
    return float(s)


def _parse_arrhenius_term(term: str) -> tuple[float, float, float, bool, bool]:
    """Parse an Arrhenius-like term `A [^ B] [@ E]`.

    Returns `(A, B, neg_E, has_B, has_E)` using CMAQ's sign convention where
    `@E` is stored as `-E` so `exp(neg_E / T)` is evaluated directly.
    """
    s = term.strip()
    has_b = "^" in s
    has_e = "@" in s

    # Split on ^ and @ while remembering delimiters.
    parts = re.split(r"([\^@])", s)
    a_val = _parse_float(parts[0])
    b_val = 0.0
    neg_e = 0.0
    idx = 1
    while idx < len(parts):
        delim = parts[idx]
        val = _parse_float(parts[idx + 1])
        if delim == "^":
            b_val = val
        elif delim == "@":
            neg_e = -val
        idx += 2

    return a_val, b_val, neg_e, has_b, has_e


def _parse_products(
    prod_str: str, ignored: frozenset[str] = CONST_SPECIES
) -> list[tuple[float, str]]:
    """Parse the product side of a reaction, handling `+`, `-`, and `coeff*SPC`."""
    s = prod_str.strip()
    if not s:
        return []

    # Tokenize signed terms: e.g. "+ 0.5*NO2 - 2.5*PAR + RO2"
    tokens = re.findall(r"([+-]?)\s*([^+-]+)", s)
    accum: dict[str, float] = {}
    for sign, body in tokens:
        body = body.strip()
        if not body:
            continue
        sign_mult = -1.0 if sign == "-" else 1.0
        if "*" in body:
            coeff_s, spc = body.split("*", 1)
            coeff = sign_mult * _parse_float(coeff_s)
            spc_name = spc.strip().upper()
        else:
            coeff = sign_mult * 1.0
            spc_name = body.strip().upper()
        if spc_name not in ignored:
            accum[spc_name] = accum.get(spc_name, 0.0) + coeff
    return [(coeff, spc) for spc, coeff in accum.items()]


def _parse_reactants(react_str: str) -> tuple[list[str], list[str]]:
    """Parse LHS reactants into `(active_reactants, const_reactants)`."""
    active: list[str] = []
    const: list[str] = []
    for raw in react_str.split("+"):
        tok = raw.strip().upper()
        if not tok:
            continue
        if tok in CONST_SPECIES:
            const.append(tok)
        else:
            active.append(tok)
    return active, const


def parse_def_text(text: str) -> Mechanism:
    """Parse CMAQ `.def` mechanism text into a `Mechanism` IR."""
    # Strip `!` comments and blank lines.
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        code = line.split("!", 1)[0].strip()
        if code:
            cleaned_lines.append(code)

    # Extract header, optional ELIMINATE block, REACTIONS[...] block, and optional CONSTANTS block.
    mech_name = ""
    kunits = 2
    elim_lines: list[str] = []
    rxn_lines: list[str] = []
    const_lines: list[str] = []

    state = "HEADER"
    for line in cleaned_lines:
        upper = line.upper()
        if state == "HEADER":
            if upper.startswith("ELIMINATE"):
                state = "ELIMINATE"
            elif upper.startswith("REACTIONS"):
                m = re.search(r"\[(CM|PPM)\]", upper)
                if m:
                    kunits = 2 if m.group(1) == "CM" else 1
                state = "REACTIONS"
            elif not mech_name:
                mech_name = line.strip()
        elif state == "ELIMINATE":
            if upper.startswith("END ELIMINATE"):
                state = "HEADER"
            else:
                elim_lines.append(line)
        elif state == "REACTIONS":
            if upper.startswith("END MECH"):
                state = "POST_MECH"
            else:
                rxn_lines.append(line)
        elif state == "POST_MECH":
            if upper.startswith("CONSTANTS"):
                state = "CONSTANTS"
        elif state == "CONSTANTS":
            if upper.startswith("END CONSTANTS"):
                state = "DONE"
            else:
                const_lines.append(line)

    eliminated = {
        tok.strip().upper()
        for tok in re.split(r"[;,\s]+", " ".join(elim_lines))
        if tok.strip()
    }
    ignored_products = CONST_SPECIES | eliminated

    # Parse CONSTANTS block.
    constants: dict[str, float] = {}
    for line in const_lines:
        m = re.match(r"^(?:<[^>]+>\s*)?(\w+)\s*=\s*([^\s;]+)", line)
        if m:
            constants[m.group(1).upper()] = _parse_float(m.group(2))

    # Join reaction block and split on `;`.
    rxn_blob = " ".join(rxn_lines)
    raw_rxns = [r.strip() for r in rxn_blob.split(";") if r.strip()]

    species_list: list[str] = []
    species_seen: set[str] = set()
    photab_list: list[str] = []
    photab_seen: set[str] = set()
    hetero_list: list[str] = []
    hetero_seen: set[str] = set()
    label_to_idx: dict[str, int] = {}

    def _register_species(name: str) -> None:
        if name not in species_seen:
            species_seen.add(name)
            species_list.append(name)

    parsed_rxns: list[Reaction] = []
    # Keep unresolved K<label> references for a second pass if ever forward-referenced.
    pending_refs: list[tuple[int, str]] = []

    for idx, raw in enumerate(raw_rxns):
        m = re.match(r"^<([^>]+)>\s*(.+?)#(.+)$", raw)
        if not m:
            raise ValueError(f"Could not parse reaction #{idx + 1}: {raw!r}")

        label = m.group(1).strip()
        eq_part = m.group(2).strip()
        rate_part = m.group(3).strip()

        if "=" not in eq_part:
            raise ValueError(f"Missing '=' in reaction <{label}>: {eq_part!r}")
        lhs_str, rhs_str = eq_part.split("=", 1)

        # Check for rate-type prefix `%2`, `%3`, `%H` at end of RHS.
        rate_flag: str | None = None
        flag_match = re.search(r"%([0-9A-Za-z]+)\s*$", rhs_str)
        if flag_match:
            rate_flag = flag_match.group(1).upper()
            rhs_str = rhs_str[: flag_match.start()].strip()

        active_reacts, const_reacts = _parse_reactants(lhs_str)
        products = _parse_products(rhs_str, ignored=ignored_products)

        for spc in active_reacts:
            _register_species(spc)
        for _, spc in products:
            _register_species(spc)

        iorder = len(active_reacts) + len(const_reacts)
        label_to_idx[label] = idx

        ktype: int
        rtdat: tuple[float, float, float]
        rfdat: tuple[float, float, float, float, float] | None = None
        phot_name: str | None = None
        het_name: str | None = None
        ref_label: str | None = None
        ref_index: int | None = None

        # Dispatch rate expression.
        phot_m = re.match(r"^([^/]+)/\s*<([^>]+)>$", rate_part)
        het_m = re.match(r"^([^~]+)~\s*<([^>]+)>$", rate_part)
        kref_m = re.match(r"^([^*]+)\*\s*K\s*<([^>]+)>$", rate_part, re.IGNORECASE)
        eref_m = re.match(r"^(.+?)\*\s*E\s*<([^>]+)>$", rate_part, re.IGNORECASE)

        if phot_m:
            ktype = 0
            scale = _parse_float(phot_m.group(1))
            phot_name = phot_m.group(2).strip()
            rtdat = (scale, 0.0, 0.0)
            if phot_name not in photab_seen:
                photab_seen.add(phot_name)
                photab_list.append(phot_name)
        elif het_m:
            ktype = -1
            scale = _parse_float(het_m.group(1))
            het_name = het_m.group(2).strip()
            rtdat = (scale, 0.0, 0.0)
            if het_name not in hetero_seen:
                hetero_seen.add(het_name)
                hetero_list.append(het_name)
        elif kref_m:
            ktype = 6
            scale = _parse_float(kref_m.group(1))
            ref_label = kref_m.group(2).strip()
            ref_index = label_to_idx.get(ref_label)
            if ref_index is None:
                pending_refs.append((idx, ref_label))
                rtdat = (scale, -1.0, 0.0)
            else:
                rtdat = (scale, float(ref_index + 1), 0.0)
        elif eref_m:
            ktype = 5
            a_eq, _, neg_e_eq, _, _ = _parse_arrhenius_term(eref_m.group(1))
            ref_label = eref_m.group(2).strip()
            ref_index = label_to_idx.get(ref_label)
            if ref_index is None:
                pending_refs.append((idx, ref_label))
                rtdat = (a_eq, neg_e_eq, -1.0)
            else:
                rtdat = (a_eq, neg_e_eq, float(ref_index + 1))
        elif rate_flag == "2":
            ktype = 8
            segs = [seg.strip() for seg in rate_part.split("&")]
            if len(segs) != 3:
                raise ValueError(f"Expected 3 '&' terms for %2 in <{label}>: {rate_part!r}")
            a0, _, c0, _, _ = _parse_arrhenius_term(segs[0])
            a2, _, c2, _, _ = _parse_arrhenius_term(segs[1])
            a3, _, c3, _, _ = _parse_arrhenius_term(segs[2])
            rtdat = (a0, c0, a2)
            rfdat = (c2, a3, c3, 0.0, 0.0)
        elif rate_flag == "3":
            ktype = 9
            segs = [seg.strip() for seg in rate_part.split("&")]
            if len(segs) not in (2, 3):
                raise ValueError(f"Expected 2 or 3 '&' terms for %3 in <{label}>: {rate_part!r}")
            a1, b1, c1, _, _ = _parse_arrhenius_term(segs[0])
            a2, b2, c2, _, _ = _parse_arrhenius_term(segs[1])
            if len(segs) == 3:
                d1, _, d2, _, _ = _parse_arrhenius_term(segs[2])
            else:
                d1, d2 = 0.0, 0.0
            rtdat = (a1, c1, a2)
            rfdat = (c2, b1, b2, d1, d2)
        elif rate_flag == "H":
            ktype = 12
            segs = [seg.strip() for seg in rate_part.split("&")]
            if len(segs) != 3:
                raise ValueError(f"Expected 3 '&' terms for %H in <{label}>: {rate_part!r}")
            a1, _, b1, _, _ = _parse_arrhenius_term(segs[0])
            a2, _, b2, _, _ = _parse_arrhenius_term(segs[1])
            a3 = _parse_float(segs[2])
            rtdat = (a1, a2, a3)
            rfdat = (b1, b2, 0.0, 0.0, 0.0)
        elif "&" in rate_part:
            ktype = 10
            segs = [seg.strip() for seg in rate_part.split("&")]
            if len(segs) < 2 or len(segs) > 4:
                raise ValueError(f"Expected 2..4 '&' terms for Troe in <{label}>: {rate_part!r}")
            a0, b0, c0, _, _ = _parse_arrhenius_term(segs[0])
            a1, b1, c1, _, _ = _parse_arrhenius_term(segs[1])
            fc = _parse_float(segs[2]) if len(segs) >= 3 else 0.6
            n_exp = _parse_float(segs[3]) if len(segs) >= 4 else 1.0
            rtdat = (a0, b0, c0)
            rfdat = (a1, b1, c1, fc, n_exp)
        else:
            a, b, neg_e, has_b, has_e = _parse_arrhenius_term(rate_part)
            if not has_b and not has_e:
                ktype = 1
                rtdat = (a, 0.0, 0.0)
            elif has_b and not has_e:
                ktype = 2
                rtdat = (a, b, 0.0)
            elif not has_b and has_e:
                ktype = 3
                rtdat = (a, 0.0, neg_e)
            else:
                ktype = 4
                rtdat = (a, b, neg_e)

        parsed_rxns.append(
            Reaction(
                index=idx,
                label=label,
                reactants=tuple(active_reacts),
                const_reactants=tuple(const_reacts),
                products=tuple(products),
                ktype=ktype,
                iorder=iorder,
                rtdat=rtdat,
                rfdat=rfdat,
                phot_name=phot_name,
                het_name=het_name,
                ref_label=ref_label,
                ref_index=ref_index,
            )
        )

    # Resolve any forward K<label> or E<label> references.
    for rxn_idx, ref_lbl in pending_refs:
        if ref_lbl not in label_to_idx:
            raise ValueError(
                f"Reaction <{parsed_rxns[rxn_idx].label}> references unknown reaction <{ref_lbl}>"
            )
        target = label_to_idx[ref_lbl]
        old = parsed_rxns[rxn_idx]
        new_rtdat = (
            (old.rtdat[0], old.rtdat[1], float(target + 1))
            if old.ktype == 5
            else (old.rtdat[0], float(target + 1), old.rtdat[2])
        )
        parsed_rxns[rxn_idx] = Reaction(
            index=old.index,
            label=old.label,
            reactants=old.reactants,
            const_reactants=old.const_reactants,
            products=old.products,
            ktype=old.ktype,
            iorder=old.iorder,
            rtdat=new_rtdat,
            rfdat=old.rfdat,
            phot_name=old.phot_name,
            het_name=old.het_name,
            ref_label=old.ref_label,
            ref_index=target,
        )

    return Mechanism(
        name=mech_name,
        kunits=kunits,
        species=tuple(species_list),
        reactions=tuple(parsed_rxns),
        constants=constants,
        photab=tuple(photab_list),
        hetero=tuple(hetero_list),
    )


def parse_def_file(path: str | Path) -> Mechanism:
    """Read and parse a CMAQ `.def` file from disk."""
    return parse_def_text(Path(path).read_text(encoding="utf-8"))
