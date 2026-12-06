"""Reader for CMAQ's generated `RXNS_DATA_MODULE.F90` for automated cross-checking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FortranRxnsData:
    mechname: str
    numb_mech_spc: int
    n_gas_chem_spc: int
    nrxns: int
    nfalloff: int
    nmphot: int
    nphotab: int
    mhetero: int
    nhetero: int
    mxprd: int
    chemistry_spc: tuple[str, ...]
    species_type: tuple[str, ...]
    species_molwt: np.ndarray
    rxlabel: tuple[str, ...]
    ktype: np.ndarray
    iorder: np.ndarray
    nreact: np.ndarray
    nprdct: np.ndarray
    irr: np.ndarray  # shape (nrxns, mxprd + 3), 1-based species indices (0 = unused)
    sc: np.ndarray  # shape (nrxns, mxprd)
    rtdat: np.ndarray  # shape (3, nrxns)
    irrfall: np.ndarray  # shape (nfalloff,), 1-based reaction indices
    rfdat: np.ndarray  # shape (5, nfalloff)
    photab: tuple[str, ...]
    iph: np.ndarray  # shape (nmphot, 3)
    hetero: tuple[str, ...]
    ihetero: np.ndarray  # shape (mhetero, 2)
    nrxwm: np.ndarray
    nrxww: np.ndarray
    nrxwo2: np.ndarray
    nrxwn2: np.ndarray
    nrxwch4: np.ndarray
    nrxwh2: np.ndarray
    constants: dict[str, float]


def _join_fortran_continuations(text: str) -> list[str]:
    """Strip Fortran `!` comments (outside quotes) and join `&` continuation lines."""
    raw_lines: list[str] = []
    for line in text.splitlines():
        # Remove inline comments outside single/double quotes.
        in_sq = False
        in_dq = False
        out_chars: list[str] = []
        for ch in line:
            if ch == "'" and not in_dq:
                in_sq = not in_sq
            elif ch == '"' and not in_sq:
                in_dq = not in_dq
            elif ch == "!" and not in_sq and not in_dq:
                break
            out_chars.append(ch)
        s = "".join(out_chars).strip()
        if s:
            raw_lines.append(s)

    joined: list[str] = []
    buf = ""
    for s in raw_lines:
        if buf:
            if s.startswith("&"):
                s = s[1:].strip()
            buf = buf + " " + s
        else:
            buf = s
        if buf.endswith("&"):
            buf = buf[:-1].strip()
        else:
            joined.append(buf)
            buf = ""
    if buf:
        joined.append(buf)
    return joined


def _f_float(tok: str) -> float:
    return float(tok.strip().replace("D", "E").replace("d", "e"))


def _parse_int_list(body: str) -> list[int]:
    return [int(x.strip()) for x in body.split(",") if x.strip()]


def _parse_float_list(body: str) -> list[float]:
    return [_f_float(x) for x in body.split(",") if x.strip()]


def _parse_str_list(body: str) -> list[str]:
    return [m.strip() for m in re.findall(r"'([^']*)'", body)]


def read_rxns_data_module(path: str | Path) -> FortranRxnsData:
    """Parse CMAQ's `RXNS_DATA_MODULE.F90` into structured arrays."""
    stmts = _join_fortran_continuations(Path(path).read_text(encoding="utf-8"))

    params_int: dict[str, int] = {}
    params_float: dict[str, float] = {}
    mechname = ""
    species_list: list[tuple[str, str, float]] = []

    # First pass: scalar parameters and SPECIES_LIST.
    for s in stmts:
        m_name = re.search(r"PARAMETER\s*::\s*MECHNAME\s*=\s*'([^']*)'", s, re.I)
        if m_name:
            mechname = m_name.group(1).strip()

        m_int = re.match(
            r"^INTEGER\s*,\s*PARAMETER\s*::\s*(\w+)\s*=\s*([+-]?\d+)$", s, re.I
        )
        if m_int:
            params_int[m_int.group(1).upper()] = int(m_int.group(2))

        m_flt = re.match(
            r"^REAL\s*\(\s*8\s*\)\s*,\s*PARAMETER\s*::\s*(\w+)\s*=\s*([^\s]+)$", s, re.I
        )
        if m_flt:
            params_float[m_flt.group(1).upper()] = _f_float(m_flt.group(2))

        if "SPECIES_LIST" in s and "MEMBER(" in s:
            for mm in re.finditer(
                r'MEMBER\(\s*"([^"]+)"\s*,\s*\d+\s*,\s*"([^"]+)"\s*,\s*([^,\s]+)\s*,',
                s,
            ):
                species_list.append(
                    (mm.group(1).strip(), mm.group(2).strip(), _f_float(mm.group(3)))
                )

    nrxns = params_int["NRXNS"]
    nfalloff = params_int["NFALLOFF"]
    nmphot = params_int["NMPHOT"]
    nphotab = params_int["NPHOTAB"]
    mhetero = params_int["MHETERO"]
    nhetero = params_int["NHETERO"]
    mxprd = params_int["MXPRD"]

    ktype = np.zeros(nrxns, dtype=np.int64)
    iorder = np.zeros(nrxns, dtype=np.int64)
    nreact = np.zeros(nrxns, dtype=np.int64)
    nprdct = np.zeros(nrxns, dtype=np.int64)
    irr = np.zeros((nrxns, mxprd + 3), dtype=np.int64)
    sc = np.zeros((nrxns, mxprd), dtype=np.float64)
    rtdat = np.zeros((3, nrxns), dtype=np.float64)
    irrfall = np.zeros(nfalloff, dtype=np.int64)
    rfdat = np.zeros((5, nfalloff), dtype=np.float64)
    iph = np.zeros((nmphot, 3), dtype=np.int64)
    ihetero = np.zeros((mhetero, 2), dtype=np.int64)

    rxlabel: list[str] = []
    photab: list[str] = []
    hetero: list[str] = []
    const_rxns: dict[str, np.ndarray] = {
        "NRXWM": np.zeros(0, dtype=np.int64),
        "NRXWW": np.zeros(0, dtype=np.int64),
        "NRXWO2": np.zeros(0, dtype=np.int64),
        "NRXWN2": np.zeros(0, dtype=np.int64),
        "NRXWCH4": np.zeros(0, dtype=np.int64),
        "NRXWH2": np.zeros(0, dtype=np.int64),
    }

    # Second pass: DATA statements.
    data_re = re.compile(r"^DATA\s*\((.+?)\)\s*/(.+)/$", re.I)
    for s in stmts:
        m = data_re.match(s)
        if not m:
            continue
        lhs, body = m.group(1).strip(), m.group(2).strip()
        lhs_u = lhs.upper()

        if lhs_u.startswith("KTYPE("):
            ktype[:] = _parse_int_list(body)
        elif lhs_u.startswith("IORDER("):
            iorder[:] = _parse_int_list(body)
        elif lhs_u.startswith("NREACT("):
            nreact[:] = _parse_int_list(body)
        elif lhs_u.startswith("NPRDCT("):
            nprdct[:] = _parse_int_list(body)
        elif lhs_u.startswith("IRR("):
            col = int(re.search(r",\s*(\d+)\s*\)", lhs_u).group(1)) - 1
            irr[:, col] = _parse_int_list(body)
        elif lhs_u.startswith("SC("):
            col = int(re.search(r",\s*(\d+)\s*\)", lhs_u).group(1)) - 1
            sc[:, col] = _parse_float_list(body)
        elif lhs_u.startswith("RTDAT("):
            row = int(re.search(r"\(\s*(\d+)\s*,", lhs_u).group(1)) - 1
            rtdat[row, :] = _parse_float_list(body)
        elif lhs_u.startswith("IRRFALL("):
            irrfall[:] = _parse_int_list(body)
        elif lhs_u.startswith("RFDAT("):
            row = int(re.search(r"\(\s*(\d+)\s*,", lhs_u).group(1)) - 1
            rfdat[row, :] = _parse_float_list(body)
        elif lhs_u.startswith("IPH("):
            col = int(re.search(r",\s*(\d+)\s*\)", lhs_u).group(1)) - 1
            iph[:, col] = _parse_int_list(body)
        elif lhs_u.startswith("IHETERO("):
            col = int(re.search(r",\s*(\d+)\s*\)", lhs_u).group(1)) - 1
            ihetero[:, col] = _parse_int_list(body)
        elif lhs_u.startswith("RXLABEL("):
            rxlabel = _parse_str_list(body)
        elif lhs_u.startswith("PHOTAB("):
            photab = _parse_str_list(body)
        elif lhs_u.startswith("HETERO("):
            hetero = _parse_str_list(body)
        else:
            for key in const_rxns:
                if lhs_u.startswith(f"{key}("):
                    const_rxns[key] = np.array(_parse_int_list(body), dtype=np.int64)

    constants = {
        k: v
        for k, v in params_float.items()
        if k in {"ATM_AIR", "ATM_H2", "ATM_N2", "ATM_O2", "ATM_CH4"}
    }

    return FortranRxnsData(
        mechname=mechname,
        numb_mech_spc=params_int["NUMB_MECH_SPC"],
        n_gas_chem_spc=params_int["N_GAS_CHEM_SPC"],
        nrxns=nrxns,
        nfalloff=nfalloff,
        nmphot=nmphot,
        nphotab=nphotab,
        mhetero=mhetero,
        nhetero=nhetero,
        mxprd=mxprd,
        chemistry_spc=tuple(x[0] for x in species_list),
        species_type=tuple(x[1] for x in species_list),
        species_molwt=np.array([x[2] for x in species_list], dtype=np.float64),
        rxlabel=tuple(rxlabel),
        ktype=ktype,
        iorder=iorder,
        nreact=nreact,
        nprdct=nprdct,
        irr=irr,
        sc=sc,
        rtdat=rtdat,
        irrfall=irrfall,
        rfdat=rfdat,
        photab=tuple(photab),
        iph=iph,
        hetero=tuple(hetero),
        ihetero=ihetero,
        nrxwm=const_rxns["NRXWM"],
        nrxww=const_rxns["NRXWW"],
        nrxwo2=const_rxns["NRXWO2"],
        nrxwn2=const_rxns["NRXWN2"],
        nrxwch4=const_rxns["NRXWCH4"],
        nrxwh2=const_rxns["NRXWH2"],
        constants=constants,
    )
