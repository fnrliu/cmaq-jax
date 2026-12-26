#!/usr/bin/env python3
"""Domain-general offline CPU preprocessor CLI for CMAQ IOAPI NetCDF inputs.

Auto-discovers standard EPA CMAQ directory layouts (``12SE1``, ``12US1``, urban
nests, hemispheric grids, or flat directories) by inspecting ``GRIDCRO2D``'s
``GDNAM`` attribute (or ``--domain``), with explicit file/glob overrides for
every input stream. Runs :func:`preprocess_cmaq_netcdf_case`, audits the
exported ``.npz`` bundle for finiteness, prints a structured
``Input / Output / Physics / Next-Step`` summary, and writes
``<output_dir>/BUNDLE_MANIFEST.txt``.

Example usage::

    # Auto-discover domain from GRIDCRO2D GDNAM
    python scripts/preprocess_cmaq.py \\
        --input-dir /data/CMAQ_12US1_2022 \\
        --output-dir /data/bundle_12us1_48h \\
        --dates 2022-07-01,2022-07-02 \\
        --depv-scheme stage --online-aero-depv

    # Explicit overrides for a custom urban domain
    python scripts/preprocess_cmaq.py \\
        --input-dir /data/la_4km --domain 4km_LA \\
        --output-dir /data/bundle_la4km \\
        --metcro3d "/data/la_4km/mcip/METCRO3D_*.nc" \\
        --emis "GRIDDED_EMIS=/data/la_4km/emis/emis_*.ncf" \\
        --disable-beis4
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import glob as pyglob
import json
from pathlib import Path
import re
import time
from typing import Sequence

import numpy as np

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import format_cmaq_jax_banner, parse_yaml_only_config, save_resolved_config
from cmaq_jax.io_cmaq import (
    load_grid_metadata,
    preprocess_cmaq_netcdf_case,
)
from cmaq_jax.mechanisms import (
    DEFAULT_MECHANISM,
    SUPPORTED_MECHANISMS,
    get_mechanism_spec,
)
from cmaq_jax.phot_data import DEFAULT_OMI_PATH

_GDTYP_NAMES: dict[int, str] = {
    1: "Lat-Lon (GDTYP=1)",
    2: "Lambert Conformal Conic (GDTYP=2)",
    5: "Mercator (GDTYP=5)",
    6: "Polar Stereographic (GDTYP=6)",
}

# Standard EPA inline elevated point-source & fire streams:
# (DESID stream label, subdir/filename prefix pattern, daily_stack_groups)
_PT3D_CATALOG: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("PT_NONEGU", ("ptnonipm",), False),
    ("PT_EGU", ("ptegu",), False),
    ("PT_OTHER", ("canmex_point",), False),
    ("PT_AGFIRES", ("ptagfire",), True),
    ("PT_FIRES", ("ptfire-wild", "ptfire"), True),
    ("PT_RXFIRES", ("ptfire-rx",), True),
    ("PT_OTHFIRES", ("ptfire_othna",), True),
    ("PT_OILGAS", ("pt_oilgas",), False),
    ("PT_CMV_C1C2", ("cmv_c1c2*",), False),
    ("PT_CMV_C3", ("cmv_c3*",), False),
    ("PT_NONEGU_HR", ("ptnonipm_hr",), False),
)


def _has_glob_magic(text: str) -> bool:
    return any(ch in text for ch in ("*", "?", "["))


def _expand_path_specs(specs: Sequence[str | Path], label: str) -> list[Path]:
    """Expand explicit file paths or glob patterns into a sorted list of existing files."""
    out: list[Path] = []
    seen: set[Path] = set()
    for raw in specs:
        s = str(raw)
        if _has_glob_magic(s):
            matches = sorted(Path(m) for m in pyglob.glob(s, recursive=True) if Path(m).is_file())
            if not matches:
                raise FileNotFoundError(f"Glob for {label} matched no files: {s!r}")
            for p in matches:
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    out.append(p)
        else:
            p = Path(s)
            if not p.is_file():
                raise FileNotFoundError(f"Override file for {label} not found: {p}")
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(p)
    return out


def _find_first(
    search_roots: Sequence[Path],
    candidates: Sequence[Path],
    globs: Sequence[str],
    label: str,
) -> Path:
    for cand in candidates:
        if cand.is_file():
            return cand
    for pattern in globs:
        for r in search_roots:
            if not r.is_dir():
                continue
            matches = sorted(p for p in r.rglob(pattern) if p.is_file())
            if matches:
                return matches[0]
    raise FileNotFoundError(
        f"Could not locate required {label} file under {[str(r) for r in search_roots]}. "
        f"Tried candidates {[str(c) for c in candidates[:6]]} and globs {list(globs)}."
    )


def _find_optional(
    search_roots: Sequence[Path],
    candidates: Sequence[Path],
    globs: Sequence[str],
) -> Path | None:
    for cand in candidates:
        if cand.is_file():
            return cand
    for pattern in globs:
        for r in search_roots:
            if not r.is_dir():
                continue
            matches = sorted(p for p in r.rglob(pattern) if p.is_file())
            if matches:
                return matches[0]
    return None


def _parse_dates(dates_str: str) -> list[datetime]:
    out = []
    for tok in dates_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(datetime.strptime(tok, "%Y-%m-%d"))
    if not out:
        raise ValueError("At least one YYYY-MM-DD date must be supplied via --dates.")
    return out


def _ioapi_jdate_to_datetime(jdate: int, jtime: int = 0) -> datetime | None:
    if jdate <= 0:
        return None
    yr = jdate // 1000
    doy = jdate % 1000
    if yr <= 0 or doy <= 0:
        return None
    hh = jtime // 10000
    mm = (jtime // 100) % 100
    ss = jtime % 100
    return datetime(yr, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)


def _read_gdnam_from_netcdf(path: Path) -> str | None:
    """Read trimmed IOAPI ``GDNAM`` global attribute from a NetCDF file, if present."""
    try:
        import netCDF4

        with netCDF4.Dataset(path, "r") as ds:
            raw = getattr(ds, "GDNAM", None)
            if raw is None:
                return None
            if isinstance(raw, bytes):
                val = raw.decode("utf-8", errors="ignore").strip()
            else:
                val = str(raw).strip()
            return val if val else None
    except Exception:
        return None


def _infer_dates_from_metcro3d(paths: Sequence[Path]) -> list[datetime]:
    """Infer sorted unique calendar dates from ``METCRO3D`` timestamps or filenames."""
    dates: list[datetime] = []
    seen: set[tuple[int, int, int]] = set()
    try:
        import netCDF4

        for p in paths:
            with netCDF4.Dataset(p, "r") as ds:
                dt: datetime | None = None
                if "TFLAG" in ds.variables and ds.variables["TFLAG"].shape[0] > 0:
                    jd = int(ds.variables["TFLAG"][0, 0, 0])
                    jt = int(ds.variables["TFLAG"][0, 0, 1])
                    dt = _ioapi_jdate_to_datetime(jd, jt)
                elif hasattr(ds, "SDATE"):
                    dt = _ioapi_jdate_to_datetime(int(getattr(ds, "SDATE")), 0)
                if dt is not None:
                    day = datetime(dt.year, dt.month, dt.day)
                    key = (day.year, day.month, day.day)
                    if key not in seen:
                        seen.add(key)
                        dates.append(day)
    except Exception:
        pass

    if dates:
        return sorted(dates)

    # Filename fallback (YYYYMMDD or YYMMDD)
    for p in paths:
        m8 = re.search(r"(20\d{2})(\d{2})(\d{2})", p.name)
        if m8:
            day = datetime(int(m8.group(1)), int(m8.group(2)), int(m8.group(3)))
            key = (day.year, day.month, day.day)
            if key not in seen:
                seen.add(key)
                dates.append(day)
            continue
        m6 = re.search(r"(\d{2})(\d{2})(\d{2})", p.name)
        if m6:
            day = datetime(2000 + int(m6.group(1)), int(m6.group(2)), int(m6.group(3)))
            key = (day.year, day.month, day.day)
            if key not in seen:
                seen.add(key)
                dates.append(day)
    if not dates:
        raise ValueError(
            "Could not infer simulation dates from METCRO3D files; pass --dates YYYY-MM-DD[,...]."
        )
    return sorted(dates)


def _discover_mcip_dirs(root: Path) -> list[Path]:
    """Return candidate MCIP directories ordered from most-specific to broadest."""
    dirs: list[Path] = []
    met_root = root / "met"
    if met_root.is_dir():
        mcip_subs = sorted(
            (p for p in met_root.iterdir() if p.is_dir() and p.name.lower().startswith("mcip")),
            reverse=True,
        )
        dirs.extend(mcip_subs)
        dirs.append(met_root)
    mcip_top = root / "mcip"
    if mcip_top.is_dir():
        dirs.append(mcip_top)
    dirs.append(root)
    return dirs


def _discover_subdir_candidates(root: Path, rel_paths: Sequence[str]) -> list[Path]:
    out = [root / rp for rp in rel_paths if (root / rp).is_dir()]
    if root not in out:
        out.append(root)
    return out


def _domain_globs(domain: str | None, templates_with_dom: Sequence[str], generic: Sequence[str]) -> list[str]:
    globs: list[str] = []
    if domain:
        for tpl in templates_with_dom:
            globs.append(tpl.format(dom=domain))
    globs.extend(generic)
    return globs


def _parse_emis_overrides(raw_specs: Sequence[str]) -> list[tuple[str, list[Path]]]:
    """Parse ``--emis [STREAM=]PATH_OR_GLOB`` specs into ``[(LABEL, [Path, ...])]``."""
    streams: list[tuple[str, list[Path]]] = []
    for idx, spec in enumerate(raw_specs):
        if "=" in spec:
            label, pat = spec.split("=", 1)
            label = label.strip().upper() or f"EMIS_{idx + 1}"
            pat = pat.strip()
        else:
            label = "GRIDDED_EMIS" if idx == 0 else f"GRIDDED_EMIS_{idx + 1}"
            pat = spec.strip()
        paths = _expand_path_specs([pat], f"--emis ({label})")
        streams.append((label, paths))
    return streams


def _parse_pt3d_overrides(raw_specs: Sequence[str]) -> list[tuple[str, list[Path], list[Path]]]:
    """Parse ``pt3d_overrides`` entries ``LABEL:STACK_GROUPS_GLOB:INLN_GLOB``."""
    streams: list[tuple[str, list[Path], list[Path]]] = []
    for spec in raw_specs:
        parts = spec.split(":", 2)
        if len(parts) != 3:
            raise ValueError(
                f"Invalid pt3d_overrides entry {spec!r}; expected 'LABEL:STACK_GROUPS_PATH_OR_GLOB:INLN_PATH_OR_GLOB'."
            )
        label = parts[0].strip().upper()
        sg_paths = _expand_path_specs([parts[1].strip()], f"pt3d_overrides stack_groups ({label})")
        inln_paths = _expand_path_specs([parts[2].strip()], f"pt3d_overrides inln ({label})")
        streams.append((label, sg_paths, inln_paths))
    return streams


def discover_cmaq_inputs(
    input_dir: Path | None,
    dates: Sequence[datetime] | None = None,
    *,
    domain: str | None = None,
    mech: str = "cb6r5_ae7_aq",
    gridcro2d_override: Path | None = None,
    griddot2d_override: Path | None = None,
    metcro3d_override: Sequence[str | Path] | None = None,
    metdot3d_override: Sequence[str | Path] | None = None,
    metcro2d_override: Sequence[str | Path] | None = None,
    metbdy3d_override: Sequence[str | Path] | None = None,
    icon_override: Path | None = None,
    cgrid_override: Path | None = None,
    skip_icon: bool = False,
    bcon_override: Path | None = None,
    ocean_override: Path | None = None,
    beis_override: Path | None = None,
    lufrac_override: Path | None = None,
    emis_overrides: Sequence[str] | None = None,
    pt3d_overrides: Sequence[str] | None = None,
    ltng_data_override: Sequence[str | Path] | None = None,
    ltng_parms_override: Path | None = None,
    e2c_soil_override: Path | None = None,
    e2c_chem_override: Sequence[str | Path] | None = None,
    e2c_lu_override: Path | None = None,
    pv_avg_override: Path | None = None,
    npv_avg_override: Path | None = None,
) -> dict[str, object]:
    """Auto-discover raw CMAQ IOAPI inputs for any domain under ``input_dir``.

    Supports standard EPA CMAQ directory layouts (``12SE1``, ``12US1``, urban
    nests, hemispheric grids) and flat layouts, prioritizing filenames matching
    ``--domain`` or ``GRIDCRO2D``'s ``GDNAM`` attribute before generic fallbacks.
    """
    root: Path | None = Path(input_dir) if input_dir is not None else None
    if root is not None and not root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {root}")

    mcip_dirs = _discover_mcip_dirs(root) if root is not None else []
    icbc_dirs = (
        _discover_subdir_candidates(root, [f"icbc/{mech}", "icbc"])
        if root is not None
        else []
    )
    sfc_dirs = (
        _discover_subdir_candidates(root, ["surface", "sfc", "land"])
        if root is not None
        else []
    )
    emis_dirs = (
        _discover_subdir_candidates(
            root,
            [f"emis/{mech}/cmaq_ready", f"emis/{mech}", "emis/cmaq_ready", "emis"],
        )
        if root is not None
        else []
    )
    ltng_dirs = (
        _discover_subdir_candidates(root, ["lightning", "ltng"])
        if root is not None
        else []
    )
    epic_dirs = (
        _discover_subdir_candidates(root, ["epic"])
        if root is not None
        else []
    )
    root_seq = [root] if root is not None else []

    # 1) Resolve GRIDCRO2D first so we can auto-detect GDNAM when --domain is omitted
    if gridcro2d_override is not None:
        gridcro2d = _expand_path_specs([gridcro2d_override], "GRIDCRO2D")[0]
    else:
        if root is None:
            raise ValueError("Specify --input-dir or explicit --gridcro2d.")
        yy0 = dates[0].strftime("%y%m%d") if dates else None
        ymd0 = dates[0].strftime("%Y%m%d") if dates else None
        gc_cands: list[Path] = []
        for md in mcip_dirs:
            if yy0:
                gc_cands.append(md / f"GRIDCRO2D_{yy0}.nc")
            if ymd0:
                gc_cands.append(md / f"GRIDCRO2D_{ymd0}.nc")
            gc_cands.append(md / "GRIDCRO2D.nc")
        gc_globs: list[str] = []
        if yy0:
            gc_globs.append(f"GRIDCRO2D*{yy0}*.nc*")
        if ymd0:
            gc_globs.append(f"GRIDCRO2D*{ymd0}*.nc*")
        gc_globs.append("GRIDCRO2D*.nc*")
        gridcro2d = _find_first(mcip_dirs, gc_cands, gc_globs, "GRIDCRO2D")

    detected_gdnam = _read_gdnam_from_netcdf(gridcro2d)
    eff_domain: str | None = (
        domain.strip() if (domain is not None and domain.strip()) else detected_gdnam
    )

    # 2) Resolve METCRO3D and infer dates if --dates was omitted
    if metcro3d_override is not None:
        metcro3d_list = _expand_path_specs(metcro3d_override, "METCRO3D")
        eff_dates = list(dates) if dates else _infer_dates_from_metcro3d(metcro3d_list)
    else:
        if root is None:
            raise ValueError("Specify --input-dir or explicit --metcro3d.")
        if dates:
            eff_dates = list(dates)
            metcro3d_list = []
            for dt in eff_dates:
                yy = dt.strftime("%y%m%d")
                ymd = dt.strftime("%Y%m%d")
                cands = [md / f"METCRO3D_{yy}.nc" for md in mcip_dirs] + [
                    md / f"METCRO3D_{ymd}.nc" for md in mcip_dirs
                ]
                metcro3d_list.append(
                    _find_first(
                        mcip_dirs,
                        cands,
                        [f"METCRO3D*{yy}*.nc*", f"METCRO3D*{ymd}*.nc*"],
                        f"METCRO3D ({ymd})",
                    )
                )
        else:
            all_m3d: list[Path] = []
            for md in mcip_dirs:
                found = sorted(p for p in md.rglob("METCRO3D*.nc*") if p.is_file())
                if found:
                    all_m3d = found
                    break
            if not all_m3d:
                raise FileNotFoundError(
                    f"Could not auto-discover any METCRO3D*.nc* files under {root}."
                )
            metcro3d_list = all_m3d
            eff_dates = _infer_dates_from_metcro3d(metcro3d_list)

    d0 = eff_dates[0]
    yy0 = d0.strftime("%y%m%d")
    ymd0 = d0.strftime("%Y%m%d")
    mm0 = d0.strftime("%m")
    ym0 = d0.strftime("%Y%m")
    yyyy0 = d0.strftime("%Y")

    # 3) GRIDDOT2D
    if griddot2d_override is not None:
        griddot2d = _expand_path_specs([griddot2d_override], "GRIDDOT2D")[0]
    else:
        gd_cands = [md / f"GRIDDOT2D_{yy0}.nc" for md in mcip_dirs] + [
            md / f"GRIDDOT2D_{ymd0}.nc" for md in mcip_dirs
        ] + [md / "GRIDDOT2D.nc" for md in mcip_dirs]
        griddot2d = _find_first(
            mcip_dirs,
            gd_cands,
            [f"GRIDDOT2D*{yy0}*.nc*", f"GRIDDOT2D*{ymd0}*.nc*", "GRIDDOT2D*.nc*"],
            "GRIDDOT2D",
        )

    # 4) Daily MCIP sequences
    if metdot3d_override is not None:
        metdot3d_list = _expand_path_specs(metdot3d_override, "METDOT3D")
    else:
        metdot3d_list = []
        for dt in eff_dates:
            yy, ymd = dt.strftime("%y%m%d"), dt.strftime("%Y%m%d")
            cands = [md / f"METDOT3D_{yy}.nc" for md in mcip_dirs] + [
                md / f"METDOT3D_{ymd}.nc" for md in mcip_dirs
            ]
            metdot3d_list.append(
                _find_first(
                    mcip_dirs,
                    cands,
                    [f"METDOT3D*{yy}*.nc*", f"METDOT3D*{ymd}*.nc*"],
                    f"METDOT3D ({ymd})",
                )
            )

    if metcro2d_override is not None:
        metcro2d_list = _expand_path_specs(metcro2d_override, "METCRO2D")
    else:
        metcro2d_list = []
        for dt in eff_dates:
            yy, ymd = dt.strftime("%y%m%d"), dt.strftime("%Y%m%d")
            cands = [md / f"METCRO2D_{yy}.nc" for md in mcip_dirs] + [
                md / f"METCRO2D_{ymd}.nc" for md in mcip_dirs
            ]
            metcro2d_list.append(
                _find_first(
                    mcip_dirs,
                    cands,
                    [f"METCRO2D*{yy}*.nc*", f"METCRO2D*{ymd}*.nc*"],
                    f"METCRO2D ({ymd})",
                )
            )

    if metbdy3d_override is not None:
        metbdy3d_list = _expand_path_specs(metbdy3d_override, "METBDY3D")
    else:
        metbdy3d_list = []
        for dt in eff_dates:
            yy, ymd = dt.strftime("%y%m%d"), dt.strftime("%Y%m%d")
            cands = [md / f"METBDY3D_{yy}.nc" for md in mcip_dirs] + [
                md / f"METBDY3D_{ymd}.nc" for md in mcip_dirs
            ]
            mbdy = _find_optional(
                mcip_dirs, cands, [f"METBDY3D*{yy}*.nc*", f"METBDY3D*{ymd}*.nc*"]
            )
            if mbdy is not None:
                metbdy3d_list.append(mbdy)

    lufrac_final: Path | list[Path] | None
    if lufrac_override is not None:
        lufrac_final = lufrac_override
    else:
        lufrac_list: list[Path] = []
        for dt in eff_dates:
            yy, ymd = dt.strftime("%y%m%d"), dt.strftime("%Y%m%d")
            cands = [md / f"LUFRAC_CRO_{yy}.nc" for md in mcip_dirs] + [
                md / f"LUFRAC_CRO_{ymd}.nc" for md in mcip_dirs
            ] + [md / "LUFRAC_CRO.nc" for md in mcip_dirs]
            lu = _find_optional(
                mcip_dirs,
                cands,
                [f"LUFRAC_CRO*{yy}*.nc*", f"LUFRAC_CRO*{ymd}*.nc*", "LUFRAC_CRO*.nc*"],
            )
            if lu is not None:
                lufrac_list.append(lu)
        lufrac_final = lufrac_list if lufrac_list else None

    # 5) Gridded emissions streams
    if emis_overrides:
        emis_streams = _parse_emis_overrides(emis_overrides)
    else:
        gridded_emis_list: list[Path] = []
        rwc_emis_list: list[Path] = []
        for dt in eff_dates:
            ymd = dt.strftime("%Y%m%d")
            gr_emis = _find_optional(
                emis_dirs,
                [],
                _domain_globs(
                    eff_domain,
                    [
                        f"emis_mole_all_{ymd}*{{dom}}*nobeis_norwc*{mech}*.nc*",
                        f"emis_mole_all_{ymd}*{{dom}}*nobeis_norwc*.nc*",
                        f"emis_mole_all_{ymd}*{{dom}}*.nc*",
                    ],
                    [
                        f"emis_mole_all_{ymd}*nobeis_norwc*.nc*",
                        f"emis_mole_all_{ymd}*.nc*",
                    ],
                ),
            )
            if gr_emis is not None:
                gridded_emis_list.append(gr_emis)

            rwc_emis = _find_optional(
                emis_dirs,
                [],
                _domain_globs(
                    eff_domain,
                    [
                        f"emis_mole_rwc_{ymd}*{{dom}}*{mech}*.nc*",
                        f"emis_mole_rwc_{ymd}*{{dom}}*.nc*",
                    ],
                    [f"emis_mole_rwc_{ymd}*.nc*"],
                ),
            )
            if rwc_emis is not None:
                rwc_emis_list.append(rwc_emis)

        emis_streams = []
        if gridded_emis_list:
            emis_streams.append(("GRIDDED_EMIS", gridded_emis_list))
        if rwc_emis_list:
            emis_streams.append(("GR_RES_FIRES", rwc_emis_list))

    # 6) ICON / CGRID / BCON / OCEAN / BEIS4
    cgrid_path: Path | None = None
    if cgrid_override is not None:
        cgrid_path = _expand_path_specs([cgrid_override], "CGRID")[0]

    icon_path: Path | None = None
    if icon_override is not None:
        icon_path = _expand_path_specs([icon_override], "ICON")[0]
    elif cgrid_path is None and not skip_icon:
        icon_cands = [d / "ICON.nc" for d in icbc_dirs]
        icon_path = _find_first(
            icbc_dirs,
            icon_cands,
            _domain_globs(
                eff_domain,
                [f"ICON*{{dom}}*{ymd0}*.nc*", "ICON*{dom}*.nc*"],
                [f"ICON*{ymd0}*.nc*", "ICON*.nc*"],
            ),
            "ICON",
        )

    if bcon_override is not None:
        bcon_path: Path | None = _expand_path_specs([bcon_override], "BCON")[0]
    else:
        bcon_cands = [d / "BCON.nc" for d in icbc_dirs]
        bcon_path = _find_optional(
            icbc_dirs,
            bcon_cands,
            _domain_globs(
                eff_domain,
                [f"BCON*{{dom}}*{ym0}*.nc*", "BCON*{dom}*.nc*"],
                [f"BCON*{ym0}*.nc*", "BCON*.nc*"],
            ),
        )

    if ocean_override is not None:
        ocean_path: Path | None = _expand_path_specs([ocean_override], "OCEAN")[0]
    else:
        ocean_cands = [d / "OCEAN.nc" for d in sfc_dirs]
        ocean_path = _find_optional(
            sfc_dirs,
            ocean_cands,
            _domain_globs(
                eff_domain,
                [f"OCEAN_{mm0}*{{dom}}*.nc*", "OCEAN*{dom}*.nc*"],
                [f"OCEAN_{mm0}*.nc*", "OCEAN*.nc*"],
            ),
        )

    if beis_override is not None:
        beis_path: Path | None = _expand_path_specs([beis_override], "BEIS_NORM_EMIS")[0]
    else:
        beis_cands = [d / "BEIS_NORM_EMIS.nc" for d in sfc_dirs]
        beis_path = _find_optional(
            sfc_dirs,
            beis_cands,
            _domain_globs(
                eff_domain,
                ["beis4*norm_emis*{dom}*.nc*", "BEIS_NORM_EMIS*{dom}*.nc*"],
                ["beis4*norm_emis*.nc*", "BEIS_NORM_EMIS*.nc*"],
            ),
        )

    # 7) Inline elevated point-source & fire streams
    if pt3d_overrides:
        pt3d_streams = _parse_pt3d_overrides(pt3d_overrides)
    else:
        pt3d_streams = []
        primary_emis_dir = emis_dirs[0] if emis_dirs else None
        for label, sub_pats, daily_sg in _PT3D_CATALOG:
            # Resolve matching sector subdirectory if present
            sector_roots: list[Path] = []
            matched_tag = sub_pats[0].rstrip("*")
            if primary_emis_dir is not None and primary_emis_dir.is_dir():
                for sp in sub_pats:
                    for sub in sorted(primary_emis_dir.glob(sp)):
                        if sub.is_dir():
                            sector_roots.append(sub)
                            matched_tag = sub.name
            if not sector_roots:
                sector_roots = list(emis_dirs) if emis_dirs else list(root_seq)

            inln_list: list[Path] = []
            sg_list: list[Path] = []
            for dt in eff_dates:
                ymd = dt.strftime("%Y%m%d")
                inln_globs: list[str] = []
                for tag in dict.fromkeys((matched_tag, *(p.rstrip("*") for p in sub_pats))):
                    inln_globs.extend(
                        [
                            f"inln_mole_{tag}*{ymd}*{mech}*.nc*",
                            f"inln_mole_{tag}*{ymd}*.nc*",
                        ]
                    )
                inln_p = _find_optional(sector_roots, [], inln_globs)
                if inln_p is None:
                    continue

                sg_globs: list[str] = []
                for tag in dict.fromkeys((matched_tag, *(p.rstrip("*") for p in sub_pats))):
                    if daily_sg:
                        sg_globs.extend(
                            [
                                f"stack_groups_{tag}*{ymd}*{mech}*.nc*",
                                f"stack_groups_{tag}*{ymd}*.nc*",
                            ]
                        )
                    else:
                        sg_globs.extend(
                            [
                                f"stack_groups_{tag}*{mech}*.nc*",
                                f"stack_groups_{tag}*.nc*",
                            ]
                        )
                sg_p = _find_optional(sector_roots, [], sg_globs)
                if sg_p is not None:
                    inln_list.append(inln_p)
                    if daily_sg or not sg_list:
                        sg_list.append(sg_p)
            if inln_list and sg_list:
                pt3d_streams.append((label, sg_list, inln_list))

    # 8) Lightning NO inputs
    if ltng_data_override is not None:
        ltng_data_list = _expand_path_specs(ltng_data_override, "LTNG_DATA")
    else:
        ltng_data_list = []
        for dt in eff_dates:
            ymd = dt.strftime("%Y%m%d")
            lt_p = _find_optional(
                ltng_dirs,
                [],
                [f"WWLLNs_*{ymd}*.nc*", f"NLDN_*{ymd}*.nc*", f"LTNG_DATA*{ymd}*.nc*"],
            )
            if lt_p is not None:
                ltng_data_list.append(lt_p)

    if ltng_parms_override is not None:
        ltng_parms_path: Path | None = _expand_path_specs([ltng_parms_override], "LTNG_PARMS")[0]
    else:
        ltng_parms_path = _find_optional(
            ltng_dirs,
            [d / "LTNGPARMS_FILE.nc" for d in ltng_dirs],
            _domain_globs(
                eff_domain,
                ["LTNG_AllParms*{dom}*.nc*", "LTNGPARMS*{dom}*.nc*"],
                ["LTNG_AllParms*.nc*", "LTNGPARMS*.nc*"],
            ),
        )

    # 9) EPIC + BELD4 files for STAGE NH3 bidirectional exchange
    if e2c_soil_override is not None:
        e2c_soil_path: Path | None = _expand_path_specs([e2c_soil_override], "E2C_SOIL")[0]
    else:
        e2c_soil_path = _find_optional(
            epic_dirs,
            [d / "E2C_SOIL.nc" for d in epic_dirs],
            _domain_globs(
                eff_domain,
                [f"*{yyyy0}*EPIC*{{dom}}*soil*.nc*", "*EPIC*{dom}*soil*.nc*"],
                [f"*{yyyy0}*EPIC*soil*.nc*", "*EPIC*soil*.nc*"],
            ),
        )

    if e2c_lu_override is not None:
        e2c_lu_path: Path | None = _expand_path_specs([e2c_lu_override], "E2C_LU")[0]
    else:
        e2c_lu_path = _find_optional(
            epic_dirs,
            [d / "E2C_LU.nc" for d in epic_dirs],
            _domain_globs(eff_domain, ["beld4*{dom}*.nc*"], ["beld4*.nc*"]),
        )

    if e2c_chem_override is not None:
        e2c_chem_list = _expand_path_specs(e2c_chem_override, "E2C_CHEM")
    else:
        e2c_chem_list = []
        for dt in eff_dates:
            ymd, yyyy = dt.strftime("%Y%m%d"), dt.strftime("%Y")
            ep_p = _find_optional(
                epic_dirs,
                [],
                _domain_globs(
                    eff_domain,
                    [f"*{yyyy}*EPIC*{{dom}}*time{ymd}*.nc*", f"*EPIC*{{dom}}*{ymd}*.nc*"],
                    [f"*EPIC*time{ymd}*.nc*", f"E2C_CHEM*{ymd}*.nc*"],
                ),
            )
            if ep_p is not None:
                e2c_chem_list.append(ep_p)

    # 10) Global photosynthetic/non-photosynthetic vegetation files for WBDUST brown veg
    if pv_avg_override is not None:
        pv_avg_path: Path | None = _expand_path_specs([pv_avg_override], "pv_avg.dat")[0]
    else:
        pv_avg_path = _find_optional(sfc_dirs, [d / "pv_avg.dat" for d in sfc_dirs], ["pv_avg.dat"])

    if npv_avg_override is not None:
        npv_avg_path: Path | None = _expand_path_specs([npv_avg_override], "npv_avg.dat")[0]
    else:
        npv_avg_path = _find_optional(
            sfc_dirs, [d / "npv_avg.dat" for d in sfc_dirs], ["npv_avg.dat"]
        )

    return {
        "domain": eff_domain,
        "dates": eff_dates,
        "gridcro2d_path": gridcro2d,
        "griddot2d_path": griddot2d,
        "metcro3d_path": metcro3d_list,
        "metdot3d_path": metdot3d_list,
        "metcro2d_path": metcro2d_list,
        "metbdy3d_path": metbdy3d_list if metbdy3d_list else None,
        "lufrac_cro_path": lufrac_final,
        "icon_path": icon_path,
        "cgrid_path": cgrid_path,
        "bcon_path": bcon_path,
        "ocean_path": ocean_path,
        "beis_norm_emis_path": beis_path,
        "emis_paths": emis_streams,
        "pt3d_streams": pt3d_streams,
        "ltng_data_path": ltng_data_list if ltng_data_list else None,
        "ltng_parms_path": ltng_parms_path,
        "e2c_soil_path": e2c_soil_path,
        "e2c_chem_path": e2c_chem_list if e2c_chem_list else None,
        "e2c_lu_path": e2c_lu_path,
        "pv_avg_path": pv_avg_path,
        "npv_avg_path": npv_avg_path,
    }


def validate_and_summarize_bundle(
    bundle_dir: Path,
    mech_species: Sequence[str],
) -> dict[str, object]:
    """Audit every exported ``.npz`` file for NaN/Inf, bundle size, and active emissions."""
    bundle_dir = Path(bundle_dir)
    grid_p = bundle_dir / "grid.npz"
    init_p = bundle_dir / "init_state.npz"
    hourly_files = sorted((bundle_dir / "hourly").glob("hour_*.npz"))
    if not grid_p.is_file() or not init_p.is_file() or not hourly_files:
        raise RuntimeError(
            f"Incomplete bundle in {bundle_dir}: found {len(hourly_files)} hourly files."
        )

    all_files = [grid_p, init_p, *hourly_files]
    total_bytes = sum(p.stat().st_size for p in all_files)
    total_mb = total_bytes / (1024.0 * 1024.0)

    non_finite_keys: list[str] = []

    def _audit_npz(path: Path) -> None:
        with np.load(path) as data:
            for k in data.files:
                arr = data[k]
                if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                    n_bad = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
                    non_finite_keys.append(f"{path.name}:{k} ({n_bad} non-finite)")

    _audit_npz(grid_p)
    _audit_npz(init_p)

    with np.load(init_p) as d_init:
        nz, ny, nx, _ = d_init["conc"].shape

    active_gas_idx: set[int] = set()
    max_emis_lays = 1
    has_rj_on_disk = False
    has_phot_met = True
    has_cloud_met = True
    has_stage_aero_met = True
    has_stage_bidi_met = True
    has_pvo3 = True
    has_aero_vd = True
    has_aero_emis = False
    max_o3_vd = 0.0
    o3_i = [s.upper() for s in mech_species].index("O3") if "O3" in mech_species else 0

    for hp in hourly_files:
        _audit_npz(hp)
        with np.load(hp) as data:
            if "emis_idx" in data:
                for idx in np.asarray(data["emis_idx"], dtype=np.int64).ravel():
                    active_gas_idx.add(int(idx))
            if "emis_vals" in data and data["emis_vals"].ndim == 4:
                max_emis_lays = max(max_emis_lays, int(data["emis_vals"].shape[0]))
            if "rj" in data:
                has_rj_on_disk = True
            if "phot_cos_sza" not in data:
                has_phot_met = False
            if "cld_qc" not in data:
                has_cloud_met = False
            if "stage_ae_lufrac" not in data:
                has_stage_aero_met = False
            if "stage_bidi_mhp1" not in data:
                has_stage_bidi_met = False
            if "pv" not in data or "pvo3_lat" not in data or "pvo3_gc" not in data:
                has_pvo3 = False
            if "aero_vd_mass" not in data:
                has_aero_vd = False
            if "aero_emis_mass" in data and float(np.max(np.abs(data["aero_emis_mass"]))) > 0.0:
                has_aero_emis = True
            if "vd" in data:
                max_o3_vd = max(max_o3_vd, float(np.max(data["vd"][..., o3_i])))

    if non_finite_keys:
        raise RuntimeError(
            "Non-finite (NaN/Inf) entries detected in exported bundle: "
            + ", ".join(non_finite_keys[:10])
        )

    active_species_names = [
        mech_species[i] for i in sorted(active_gas_idx) if i < len(mech_species)
    ]
    summary: dict[str, object] = {
        "bundle_dir": str(bundle_dir),
        "grid_shape": [int(nz), int(ny), int(nx)],
        "n_hourly_files": len(hourly_files),
        "total_size_mb": round(total_mb, 2),
        "n_active_gas_emis_species": len(active_species_names),
        "active_gas_emis_species": active_species_names,
        "max_emis_lays": max_emis_lays,
        "has_rj_on_disk": has_rj_on_disk,
        "has_phot_met": has_phot_met,
        "has_cloud_met": has_cloud_met,
        "has_stage_aero_met": has_stage_aero_met,
        "has_stage_bidi_met": has_stage_bidi_met,
        "has_pvo3": has_pvo3,
        "has_aero_vd": has_aero_vd,
        "has_aero_emis": has_aero_emis,
        "max_o3_vd_m_s": max_o3_vd,
        "all_finite": True,
    }
    return summary


def _format_crs_summary(grid_meta: dict[str, object]) -> str:
    gdtyp = grid_meta.get("gdtyp")
    dx_raw = grid_meta.get("xcell", grid_meta.get("dx1", 0.0))
    dx = (
        float(dx_raw[dx_raw.shape[0] // 2])
        if isinstance(dx_raw, np.ndarray) and dx_raw.ndim > 0
        else float(dx_raw)
    )
    dy = float(grid_meta.get("ycell", grid_meta.get("dx2", 0.0)))
    if gdtyp is None:
        return f"Unspecified CRS (dx={dx:.1f} m, dy={dy:.1f} m)"
    name = _GDTYP_NAMES.get(int(gdtyp), f"GDTYP={gdtyp}")
    parts = [name]
    if "p_alp" in grid_meta and "p_bet" in grid_meta:
        parts.append(f"P_ALP={grid_meta['p_alp']:.3f}, P_BET={grid_meta['p_bet']:.3f}")
    if "p_gam" in grid_meta:
        parts.append(f"P_GAM={grid_meta['p_gam']:.3f}")
    if "xcent" in grid_meta and "ycent" in grid_meta:
        parts.append(f"center=({grid_meta['ycent']:.3f}N, {grid_meta['xcent']:.3f}E)")
    unit = "deg" if int(gdtyp) == 1 else "m"
    parts.append(f"cell={dx:.1f}x{dy:.1f} {unit}")
    return " | ".join(parts)


def _format_time_range(grid_meta: dict[str, object], n_hourly: int) -> str:
    jdates = grid_meta.get("hour_jdate")
    jtimes = grid_meta.get("hour_jtime")
    if jdates is not None and jtimes is not None and len(jdates) > 0:
        dt0 = _ioapi_jdate_to_datetime(int(jdates[0]), int(jtimes[0]))
        dt1 = _ioapi_jdate_to_datetime(int(jdates[-1]), int(jtimes[-1]))
        if dt0 is not None and dt1 is not None:
            return f"{dt0.strftime('%Y-%m-%d %H:%M:%S')}Z -> {dt1.strftime('%Y-%m-%d %H:%M:%S')}Z ({len(jdates)} frames)"
    if "sdate" in grid_meta:
        dt0 = _ioapi_jdate_to_datetime(int(grid_meta["sdate"]), int(grid_meta.get("stime", 0)))
        if dt0 is not None:
            return f"start {dt0.strftime('%Y-%m-%d %H:%M:%S')}Z ({n_hourly} frames)"
    return f"{n_hourly} hourly frames"


def _write_bundle_manifest(
    bundle_dir: Path,
    *,
    summary: dict[str, object],
    grid_meta: dict[str, object],
    discovered: dict[str, object],
    physics: dict[str, object],
    next_steps: dict[str, str],
) -> Path:
    """Write human-readable ``<bundle_dir>/BUNDLE_MANIFEST.txt``."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    nz, ny, nx = summary["grid_shape"]  # type: ignore[misc]
    domain_str = str(discovered.get("domain") or grid_meta.get("gdnam") or "unknown")
    crs_str = _format_crs_summary(grid_meta)
    time_str = _format_time_range(grid_meta, int(summary["n_hourly_files"]))

    lines: list[str] = [
        "========================================================================",
        "CMAQ-JAX BUNDLE MANIFEST",
        "========================================================================",
        f"Generated UTC  : {now_utc}",
        f"Config file    : {physics.get('config_file')}",
        f"Bundle dir     : {bundle_dir}",
        f"Domain (GDNAM) : {domain_str}",
        f"Grid shape     : nz={nz}, ny={ny}, nx={nx} ({nz * ny * nx:,} cells)",
        f"CRS            : {crs_str}",
        f"Time span      : {time_str}",
        f"Elapsed time   : {float(summary.get('total_wall_s', 0.0)):.2f}s",
        "",
        "[Input Sources]",
        f"  GRIDCRO2D    : {discovered['gridcro2d_path']}",
        f"  GRIDDOT2D    : {discovered['griddot2d_path']}",
        f"  METCRO3D     : {[str(p) for p in discovered['metcro3d_path']]}",
        f"  METDOT3D     : {[str(p) for p in discovered['metdot3d_path']]}",
        f"  METCRO2D     : {[str(p) for p in discovered['metcro2d_path']]}",
        f"  METBDY3D     : {[str(p) for p in (discovered['metbdy3d_path'] or [])]}",
        f"  LUFRAC_CRO   : {discovered['lufrac_cro_path']}",
        f"  ICON         : {discovered['icon_path']}",
        f"  CGRID        : {physics.get('cgrid')}",
        f"  CONTINUE_FROM: {physics.get('continue_from')}",
        f"  MEDIA_CONC   : {physics.get('media_conc')}",
        f"  BEIS_SOILINP : {physics.get('beis_soilinp')}",
        f"  NEW_START    : {physics.get('new_start')}",
        f"  BCON         : {discovered['bcon_path']}",
        f"  OCEAN        : {discovered['ocean_path']}",
        f"  BEIS_NORM    : {discovered['beis_norm_emis_path']}",
        f"  EMIS streams : {[(lbl, [p.name for p in ps]) for lbl, ps in discovered['emis_paths']]}",
        f"  PT3D streams : {[lbl for lbl, _, _ in discovered['pt3d_streams']]}",
        f"  LTNG parms   : {discovered['ltng_parms_path']}",
        f"  LTNG data    : {[p.name for p in (discovered['ltng_data_path'] or [])]}",
        f"  EPIC inputs  : soil={discovered['e2c_soil_path']}, lu={discovered['e2c_lu_path']}, "
        f"chem={[p.name for p in (discovered['e2c_chem_path'] or [])]}",
        "",
        "[Output Bundle]",
        f"  Hourly frames        : {summary['n_hourly_files']}",
        f"  Total size           : {summary['total_size_mb']:.2f} MB (compressed={physics['compress']})",
        f"  Max emission layers  : {summary['max_emis_lays']}",
        f"  Active gas emis spc  : {summary['n_active_gas_emis_species']}",
        f"  Active species list  : {', '.join(summary['active_gas_emis_species'])}",
        f"  Max surface O3 Vd    : {summary['max_o3_vd_m_s']:.4e} m/s",
        f"  All arrays finite    : {summary['all_finite']}",
        "",
        "[Physics Configuration]",
        f"  Mechanism            : {physics['mech']} "
        f"({physics['n_gas']} gas/het, {physics['n_aero']} AE, {physics['n_nr']} NR)",
        f"  Dry deposition       : scheme={physics['depv_scheme']}, "
        f"online_aero_depv={physics['online_aero_depv']}, "
        f"abflux={physics['abflux']} (bidi_fert_nh3={physics['bidi_fert_nh3']})",
        f"  Inline photolysis    : True (on_disk_rj={summary['has_rj_on_disk']}, PhotMet3D={summary['has_phot_met']}, "
        f"phot_alb_scheme={grid_meta.get('phot_alb_scheme', 'none')}, "
        f"phot_omi_dates={len(grid_meta['phot_omi_jdates']) if 'phot_omi_jdates' in grid_meta else 0})",
        f"  Clouds (CLDPROC)     : {summary['has_cloud_met']}",
        f"  Biogenics (BEIS4)    : {physics['beis4']} (soil_no={physics['soil_no']})",
        f"  Per-step BEIS4/STAGE : beis4_per_step={physics.get('beis4_per_step', False)}, "
        f"stage_gas_per_step={physics.get('stage_gas_per_step', False)}",
        f"  Point sources (PT3D) : {physics['pt3d']} ({len(discovered['pt3d_streams'])} streams, ipvert={physics['pt3d_ipvert']})",
        f"  Sea spray (SSEMIS)   : {physics['ssemis']}",
        f"  Marine DMS (MGEMIS)  : {physics['mgemis']}",
        f"  Windblown dust       : {physics['wbdust']} (brown_veg={physics['wbdust_brown_veg']})",
        f"  Lightning NO (LTNG)  : {physics['ltng']}",
        f"  Upper-trop PV O3     : {summary['has_pvo3']}",
        "",
        "[Next Step Commands]",
        f"  Forward run  : {next_steps['run_forward']}",
        f"  Inspect NPZ  : {next_steps['view_info']}",
        f"  Export CF-NC : {next_steps['export_nc']}",
        "",
    ]
    manifest_path = bundle_dir / "BUNDLE_MANIFEST.txt"
    manifest_path.write_text("\n".join(lines), encoding="utf-8")
    return manifest_path


def build_arg_parser(*, default_dates: str | None = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Preprocess raw CMAQ IOAPI NetCDF inputs for any domain into a "
            "self-describing hourly .npz bundle."
        )
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML or JSON configuration file (CLI flags override config values).",
    )
    p.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Root directory of raw CMAQ inputs (any standard EPA or flat layout).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for the .npz bundle.",
    )
    p.add_argument(
        "--domain",
        type=str,
        default=None,
        help="Optional CMAQ grid/domain name (e.g. 12SE1, 12US1, 4km_LA); auto-detected from GRIDCRO2D GDNAM if omitted.",
    )
    p.add_argument(
        "--dates",
        type=str,
        default=default_dates,
        help=(
            "Comma-separated YYYY-MM-DD dates to stitch "
            + (f"(default: {default_dates})." if default_dates else "(auto-inferred from METCRO3D if omitted).")
        ),
    )
    p.add_argument(
        "--mech",
        type=str,
        default=DEFAULT_MECHANISM,
        choices=SUPPORTED_MECHANISMS,
        help=f"Chemical mechanism to use (default: {DEFAULT_MECHANISM}).",
    )
    p.add_argument(
        "--hours",
        type=int,
        default=None,
        help="Optional cap on hourly frames to export (e.g. 49 for a 48h simulation needing met_end).",
    )
    p.add_argument(
        "--compress",
        action="store_true",
        help="Use np.savez_compressed (smaller disk, slower load).",
    )
    # Explicit file / glob overrides
    p.add_argument("--gridcro2d", type=Path, default=None, help="Explicit path to GRIDCRO2D NetCDF.")
    p.add_argument("--griddot2d", type=Path, default=None, help="Explicit path to GRIDDOT2D NetCDF.")
    p.add_argument("--metcro3d", type=str, nargs="+", default=None, help="Explicit path(s) or glob(s) for METCRO3D NetCDF.")
    p.add_argument("--metdot3d", type=str, nargs="+", default=None, help="Explicit path(s) or glob(s) for METDOT3D NetCDF.")
    p.add_argument("--metcro2d", type=str, nargs="+", default=None, help="Explicit path(s) or glob(s) for METCRO2D NetCDF.")
    p.add_argument("--metbdy3d", type=str, nargs="+", default=None, help="Explicit path(s) or glob(s) for METBDY3D NetCDF.")
    p.add_argument(
        "--emis",
        type=str,
        action="append",
        default=None,
        help="Explicit gridded emission stream '[STREAM=]PATH_OR_GLOB' (repeatable).",
    )
    p.add_argument(
        "--pt3d-overrides",
        type=str,
        action="append",
        default=None,
        help="Explicit PT3D stream 'LABEL:STACK_GROUPS_GLOB:INLN_GLOB' (repeatable). "
        "YAML key `pt3d_overrides`; the module toggle is `pt3d: true/false`.",
    )
    p.add_argument("--ltng-data", type=str, nargs="+", default=None, help="Explicit path(s) or glob(s) for lightning strike NetCDFs.")
    p.add_argument("--icon", type=Path, default=None, help="Optional override path for ICON NetCDF (new start).")
    p.add_argument(
        "--cgrid",
        type=Path,
        default=None,
        help="Optional CMAQ CCTM_CGRID restart NetCDF file (restart mode; mutually exclusive with icon/cmaq_restart_dir/continue_from).",
    )
    p.add_argument(
        "--cmaq-restart-dir",
        type=Path,
        default=None,
        help=(
            "Optional EPA CMAQ output directory from the prior day: auto-discovers CCTM_CGRID*.nc "
            "(plus optional CCTM_MEDIA_CONC and BEIS_SOILOUT when present and enabled)."
        ),
    )
    p.add_argument(
        "--continue-from",
        type=Path,
        default=None,
        help=(
            "Optional prior CMAQ-JAX run output directory (or restart_hour_*.npz): loads its latest "
            "restart_hour_*.npz into init_state.npz (plus optional beis_soilout.npz from its bundle)."
        ),
    )
    p.add_argument(
        "--new-start",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Explicitly set CMAQ NEW_START semantics (default: auto — True for ICON, "
            "False when cgrid, cmaq_restart_dir, or continue_from is supplied)."
        ),
    )
    p.add_argument(
        "--init-tstep",
        type=int,
        default=None,
        help="Optional explicit timestep index when reading ICON or CGRID NetCDF.",
    )
    p.add_argument("--bcon", type=Path, default=None, help="Optional override path for BCON NetCDF.")
    p.add_argument("--ocean", type=Path, default=None, help="Optional override path for OCEAN NetCDF.")
    p.add_argument("--beis-norm-emis", type=Path, default=None, help="Optional override path for BEIS_NORM_EMIS.")
    p.add_argument(
        "--beis-soilinp",
        type=Path,
        default=None,
        help="Optional CMAQ BEIS_SOILINP/BEIS_SOILOUT NetCDF or CMAQ-JAX beis_soilout.npz for soil NO restart.",
    )
    p.add_argument(
        "--beis-soilout",
        type=Path,
        default=None,
        help="Optional output path to also write a CMAQ-compatible IOAPI BEIS_SOILOUT NetCDF (beis_soilout.npz is always saved when soil NO is enabled).",
    )
    p.add_argument(
        "--media-conc",
        type=Path,
        default=None,
        help="Optional CMAQ CCTM_MEDIA_CONC NetCDF or CMAQ-JAX restart_hour_*.npz for STAGE NH3 bidirectional soil restart (Gamma1/Gamma2).",
    )
    p.add_argument("--lufrac-cro", type=Path, default=None, help="Optional override path for LUFRAC_CRO.")
    p.add_argument(
        "--desid-nml",
        type=Path,
        default=None,
        help="Optional override path for CMAQ DESID control namelist (defaults to mechanism's CMAQ_Chem_Control_*.nml).",
    )
    p.add_argument("--omi", type=Path, default=DEFAULT_OMI_PATH, help="CMAQ OMI ozone column table.")
    p.add_argument("--disable-beis4", action="store_true", help="Skip inline BEIS4 if BEIS_NORM_EMIS is absent.")
    p.add_argument(
        "--stage-gas-hourly",
        action="store_true",
        help=(
            "Legacy: hourly STAGE gas Vd (and stomatal HCHO bidi) interpolated in time. Default "
            "(YAML stage_gas_per_step: true) recomputes them every sync step like CMAQ GET_DEPV."
        ),
    )
    p.add_argument(
        "--beis4-hourly",
        action="store_true",
        help=(
            "Legacy: fold BEIS4 biogenic VOCs into hourly emis (interpolated in time). Default "
            "(YAML beis4_per_step: true) evaluates BEIS every sync step at the step midpoint like CMAQ GET_BEIS."
        ),
    )
    p.add_argument("--disable-soil-no", action="store_true", help="Skip BEIS4 soil NO (hrno.F) while keeping BVOCs.")
    p.add_argument("--disable-pt3d", action="store_true", help="Skip inline PT3D elevated point-source & fire plumes.")
    p.add_argument("--disable-ssemis", action="store_true", help="Skip inline sea-spray aerosol emissions (SSEMIS.F).")
    p.add_argument("--disable-mgemis", action="store_true", help="Skip inline marine DMS gas emissions (MGEMIS.F).")
    p.add_argument("--disable-ltng", action="store_true", help="Skip inline lightning NO emissions (LTNG_DEFN.F).")
    p.add_argument("--disable-cldproc", action="store_true", help="Skip packing CloudMet3D fields for inline CLDPROC.")
    p.add_argument("--ltng-parms", type=Path, default=None, help="Optional override path for LTNG_AllParms NetCDF.")
    p.add_argument(
        "--depv-scheme",
        type=str,
        choices=("m3dry", "stage"),
        default="stage",
        help="Dry deposition scheme: 'stage' (CMAQ v6.0 STAGE + Emerson 2020 aerosol; default, as in EPA run_cctm) or 'm3dry' (M3Dry + Pleim 2022 aerosol).",
    )
    p.add_argument(
        "--online-aero-depv",
        action="store_true",
        default=True,  # EPA run_cctm: CTM_STAGE_E20=Y
        help="Pack StageAeroDepMet2D fields so driver_3d.py computes Emerson (2020) aerosol Vd online from live layer-0 AeroState.",
    )
    p.add_argument(
        "--enable-abflux",
        action="store_true",
        default=True,  # EPA run_cctm: CTM_ABFLUX=Y
        help="Enable CMAQ v6.0 STAGE EPIC NH3 bidirectional exchange (CTM_ABFLUX=Y; requires --depv-scheme stage).",
    )
    p.add_argument(
        "--no-bidi-fert-nh3",
        action="store_true",
        help="Disable DESID NH3_FERT subtraction when --enable-abflux is set (default: subtract NH3_FERT per CTM_BIDI_FERT_NH3=Y).",
    )
    p.add_argument("--e2c-soil", type=Path, default=None, help="Optional override path for EPIC E2C_SOIL NetCDF.")
    p.add_argument("--e2c-chem", type=Path, nargs="+", default=None, help="Optional override path(s) for daily EPIC E2C_CHEM NetCDFs.")
    p.add_argument("--e2c-lu", type=Path, default=None, help="Optional override path for BELD4 E2C_LU NetCDF.")
    p.add_argument(
        "--enable-wbdust",
        action="store_true",
        default=True,  # EPA run_cctm: CTM_WB_DUST=Y
        help="Enable CMAQ v6.0 windblown dust emissions (CTM_WB_DUST=Y, offline CPU/NumPy into aero_emis).",
    )
    p.add_argument(
        "--disable-brown-veg",
        action="store_true",
        help="Disable global PV/NPV brown vegetation scaling in WBDUST (CTM_BROWN_VEG=N).",
    )
    p.add_argument("--pv-avg", type=Path, default=None, help="Optional override path for surface/pv_avg.dat (WBDUST brown veg).")
    p.add_argument("--npv-avg", type=Path, default=None, help="Optional override path for surface/npv_avg.dat (WBDUST brown veg).")
    p.add_argument(
        "--enable-pvo3",
        action="store_true",
        help="Pack METCRO3D PV + PVO3 latitude/grid-cell arrays for upper-tropospheric PV O3 scaling (CTM_PVO3=Y).",
    )
    p.add_argument(
        "--pt3d-ipvert",
        type=int,
        choices=(0, 1),
        default=0,
        help="CMAQ PT3D vertical spread method: 0=Turner default, 1=Gillani PLSPRD.",
    )
    p.add_argument(
        "--emis-source-diagnostics",
        action="store_true",
        help=(
            "Write per-source hourly domain totals [mol/s] and vertical layer profiles of "
            "NO, NO2, HONO, SO2, ISOP, FORM, and DMS to <output_dir>/emis_source_diagnostics.npz."
        ),
    )
    return p


def _resolve_continue_from(continue_from: Path) -> tuple[Path, Path | None]:
    """Resolve ``continue_from`` (CMAQ-JAX run dir or ``restart_hour_*.npz``) -> ``(restart_npz, optional_beis_soilout)``."""
    p = Path(continue_from)
    if p.is_file():
        restart_npz = p
        run_dir = p.parent
    elif p.is_dir():
        cands = sorted(p.glob("restart_hour_*.npz"))
        if not cands:
            raise FileNotFoundError(
                f"continue_from directory {p} contains no restart_hour_*.npz checkpoints."
            )
        restart_npz = cands[-1]
        run_dir = p
    else:
        raise FileNotFoundError(f"continue_from path does not exist: {p}")

    beis_soilout: Path | None = None
    cfg_p = run_dir / "resolved_config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            bdir = cfg.get("options", {}).get("bundle_dir")
            if bdir:
                cand = Path(bdir) / "beis_soilout.npz"
                if cand.is_file():
                    beis_soilout = cand
        except Exception:
            pass
    return restart_npz, beis_soilout


def _resolve_cmaq_restart_dir(
    restart_dir: Path,
    *,
    start_date: datetime | None,
    enable_abflux: bool,
    enable_soil_no: bool,
) -> dict[str, Path | None]:
    """Auto-discover ``CCTM_CGRID`` (required) + optional ``CCTM_MEDIA_CONC`` / ``BEIS_SOILOUT`` in an EPA CMAQ output dir."""
    rdir = Path(restart_dir)
    if not rdir.is_dir():
        raise FileNotFoundError(f"cmaq_restart_dir does not exist or is not a directory: {rdir}")

    date_tags: list[str] = []
    if start_date is not None:
        date_tags.append((start_date - timedelta(days=1)).strftime("%Y%m%d"))
        date_tags.append(start_date.strftime("%Y%m%d"))

    def _pick(prefixes: Sequence[str], required: bool) -> Path | None:
        for tag in date_tags:
            for pref in prefixes:
                hits = sorted(p for p in rdir.glob(f"{pref}*{tag}*.nc*") if p.is_file())
                if hits:
                    return hits[-1]
        for pref in prefixes:
            hits = sorted(p for p in rdir.glob(f"{pref}*.nc*") if p.is_file())
            if hits:
                return hits[-1]
        if required:
            raise FileNotFoundError(
                f"Could not find any {prefixes[0]}*.nc* file in cmaq_restart_dir={rdir}."
            )
        return None

    cgrid_p = _pick(("CCTM_CGRID", "CGRID"), required=True)
    media_p = _pick(("CCTM_MEDIA_CONC", "MEDIA_CONC"), required=False) if enable_abflux else None
    soil_p = (
        _pick(
            ("CCTM_BSOILOUT", "BEIS_SOILOUT", "CCTM_SOILOUT", "BSOILOUT", "SOILOUT"),
            required=False,
        )
        if enable_soil_no
        else None
    )
    return {"cgrid": cgrid_p, "media_conc": media_p, "beis_soilinp": soil_p}


def main(
    argv: Sequence[str] | str | Path | None = None,
    *,
    default_dates: str | None = None,
    default_domain: str | None = None,
) -> dict[str, object]:
    t_pre_start = time.perf_counter()
    args = parse_yaml_only_config(
        build_arg_parser(default_dates=default_dates),
        argv,
        section="preprocess",
        required_fields=("output_dir",),
        description="CMAQ-JAX offline CPU preprocessor (YAML config driven).",
        template_hint="configs/preprocess_12se1.yaml",
    )
    if args.input_dir is None and (
        args.gridcro2d is None or args.griddot2d is None or args.metcro3d is None
    ):
        raise ValueError(
            "Specify `input_dir` (or explicit `gridcro2d`, `griddot2d`, `metcro3d`, "
            "`metdot3d`, and `metcro2d`) in the preprocess YAML config."
        )

    # Enforce strict mutual exclusivity among initial-condition / restart sources
    init_sources_set = [
        name
        for name, val in (
            ("icon", args.icon),
            ("cgrid", args.cgrid),
            ("cmaq_restart_dir", args.cmaq_restart_dir),
            ("continue_from", args.continue_from),
        )
        if val is not None
    ]
    if len(init_sources_set) > 1:
        raise ValueError(
            f"Restart/initial-condition keys {init_sources_set} are mutually exclusive. "
            "Specify at most one of: icon (new start), cgrid, cmaq_restart_dir, or continue_from."
        )

    has_restart_source = any(
        val is not None for val in (args.cgrid, args.cmaq_restart_dir, args.continue_from)
    )
    if args.new_start is True and has_restart_source:
        raise ValueError(
            f"restart.new_start=true cannot be combined with restart source {init_sources_set[0]!r}. "
            "Set new_start=false (or omit it) for a restart, or remove the restart source for a new start from ICON."
        )
    if args.new_start is False and not has_restart_source:
        raise ValueError(
            "restart.new_start=false requires one of `cgrid`, `cmaq_restart_dir`, or `continue_from` "
            "(matching EPA CMAQ NEW_START=FALSE)."
        )

    dates = _parse_dates(args.dates) if args.dates else None
    eff_domain_arg = args.domain if args.domain is not None else default_domain

    discovered = discover_cmaq_inputs(
        args.input_dir,
        dates,
        domain=eff_domain_arg,
        mech=args.mech,
        gridcro2d_override=args.gridcro2d,
        griddot2d_override=args.griddot2d,
        metcro3d_override=args.metcro3d,
        metdot3d_override=args.metdot3d,
        metcro2d_override=args.metcro2d,
        metbdy3d_override=args.metbdy3d,
        icon_override=args.icon,
        cgrid_override=args.cgrid,
        skip_icon=(args.continue_from is not None or args.cmaq_restart_dir is not None),
        bcon_override=args.bcon,
        ocean_override=args.ocean,
        beis_override=args.beis_norm_emis,
        lufrac_override=args.lufrac_cro,
        emis_overrides=args.emis,
        pt3d_overrides=args.pt3d_overrides,
        ltng_data_override=args.ltng_data,
        ltng_parms_override=args.ltng_parms,
        e2c_soil_override=args.e2c_soil,
        e2c_chem_override=args.e2c_chem,
        e2c_lu_override=args.e2c_lu,
        pv_avg_override=args.pv_avg,
        npv_avg_override=args.npv_avg,
    )

    enable_abflux = bool(args.enable_abflux)
    bidi_fert_nh3 = not bool(args.no_bidi_fert_nh3)
    effective_online_aero_depv = bool(args.online_aero_depv or enable_abflux)
    enable_wbdust = bool(args.enable_wbdust)
    wbdust_brown_veg = not bool(args.disable_brown_veg)
    enable_pvo3 = bool(args.enable_pvo3)
    if enable_abflux:
        if args.depv_scheme != "stage":
            raise ValueError("`abflux: true` requires `depv_scheme: stage` (or set `abflux: false`).")
        if (
            discovered["e2c_soil_path"] is None
            or discovered["e2c_chem_path"] is None
            or discovered["e2c_lu_path"] is None
        ):
            raise FileNotFoundError(
                "EPIC files (E2C_SOIL, E2C_CHEM, E2C_LU) not found under `input_dir`. "
                "Set `e2c_soil`, `e2c_chem` and `e2c_lu`, or set `abflux: false` (EPA default is true)."
            )
    if enable_wbdust and wbdust_brown_veg:
        if discovered["pv_avg_path"] is None or discovered["npv_avg_path"] is None:
            raise FileNotFoundError(
                "WBDUST brown vegetation files (pv_avg.dat, npv_avg.dat) not found under `input_dir`. "
                "Set `pv_avg` and `npv_avg`, or set `brown_veg: false` / `wbdust: false` (EPA default is true)."
            )

    enable_beis4 = (not args.disable_beis4) and (discovered["beis_norm_emis_path"] is not None)
    enable_soil_no = enable_beis4 and (not args.disable_soil_no)
    enable_pt3d = (not args.disable_pt3d) and bool(discovered["pt3d_streams"])
    enable_ssemis = (not args.disable_ssemis) and (discovered["ocean_path"] is not None)
    enable_mgemis = (not args.disable_mgemis) and (discovered["ocean_path"] is not None)
    enable_ltng = (not args.disable_ltng) and (discovered["ltng_parms_path"] is not None)
    enable_cldproc = not args.disable_cldproc
    if not args.disable_beis4 and discovered["beis_norm_emis_path"] is None:
        raise FileNotFoundError(
            "BEIS_NORM_EMIS file not found under --input-dir. "
            "Pass --beis-norm-emis <path> or --disable-beis4."
        )

    mech_spec = get_mechanism_spec(args.mech)
    model = CB6r5Model.from_mechanism(mech_spec.name)
    aero_map = build_aero_mech_map(model.mech, mech_name=mech_spec.name)
    desid_nml_eff = args.desid_nml if args.desid_nml is not None else mech_spec.chem_control_path

    domain_label = discovered["domain"] or "auto"
    eff_dates: list[datetime] = discovered["dates"]  # type: ignore[assignment]
    eff_new_start = bool(args.new_start) if args.new_start is not None else (not has_restart_source)

    eff_cgrid_path: Path | None = discovered["cgrid_path"]  # type: ignore[assignment]
    eff_init_npz_path: Path | None = None
    eff_media_conc_path: Path | None = args.media_conc
    eff_beis_soilinp_path: Path | None = args.beis_soilinp

    if args.continue_from is not None:
        eff_init_npz_path, auto_soil_npz = _resolve_continue_from(args.continue_from)
        if eff_beis_soilinp_path is None and enable_soil_no and auto_soil_npz is not None:
            eff_beis_soilinp_path = auto_soil_npz
    elif args.cmaq_restart_dir is not None:
        cmaq_rst = _resolve_cmaq_restart_dir(
            args.cmaq_restart_dir,
            start_date=eff_dates[0] if eff_dates else None,
            enable_abflux=enable_abflux,
            enable_soil_no=enable_soil_no,
        )
        eff_cgrid_path = cmaq_rst["cgrid"]
        if eff_media_conc_path is None:
            eff_media_conc_path = cmaq_rst["media_conc"]
        if eff_beis_soilinp_path is None:
            eff_beis_soilinp_path = cmaq_rst["beis_soilinp"]

    if eff_init_npz_path is not None:
        init_mode_label = f"RESTART (continue_from={eff_init_npz_path})"
    elif eff_cgrid_path is not None:
        init_mode_label = f"RESTART (CGRID={eff_cgrid_path})"
    else:
        assert discovered["icon_path"] is not None
        init_mode_label = f"NEW_START (ICON={discovered['icon_path'].name})"

    def _fmt_paths(val: object) -> str:
        if isinstance(val, (list, tuple)):
            return str([Path(p).name for p in val])
        return Path(val).name  # type: ignore[arg-type]

    print(format_cmaq_jax_banner(f"CPU Preprocessor (domain={domain_label})"), flush=True)
    if getattr(args, "config", None) is not None:
        print(f"Config       : {args.config}", flush=True)
    print(f"Input dir    : {args.input_dir}", flush=True)
    print(f"Output dir   : {args.output_dir}", flush=True)
    print(f"Dates        : {[d.strftime('%Y-%m-%d') for d in eff_dates]}", flush=True)
    print(f"Mechanism    : {mech_spec.name} ({model.mech.n_species} gas/het, {aero_map.aero_table.n_aerospc} AE, {aero_map.n_nr} NR)", flush=True)
    print(f"Init mode    : {init_mode_label}", flush=True)
    if eff_media_conc_path is not None:
        print(f"MEDIA_CONC   : {eff_media_conc_path}", flush=True)
    if eff_beis_soilinp_path is not None:
        print(f"BEIS_SOILINP : {eff_beis_soilinp_path}", flush=True)
    print(f"GRIDCRO2D    : {_fmt_paths(discovered['gridcro2d_path'])}", flush=True)
    print(f"GRIDDOT2D    : {_fmt_paths(discovered['griddot2d_path'])}", flush=True)
    print(f"METCRO3D     : {_fmt_paths(discovered['metcro3d_path'])}", flush=True)
    print(f"METDOT3D     : {_fmt_paths(discovered['metdot3d_path'])}", flush=True)
    print(f"METCRO2D     : {_fmt_paths(discovered['metcro2d_path'])}", flush=True)
    if discovered["metbdy3d_path"]:
        print(f"METBDY3D     : {_fmt_paths(discovered['metbdy3d_path'])}", flush=True)
    if discovered["lufrac_cro_path"]:
        print(f"LUFRAC_CRO   : {_fmt_paths(discovered['lufrac_cro_path'])}", flush=True)
    if discovered["bcon_path"]:
        print(f"BCON         : {_fmt_paths(discovered['bcon_path'])}", flush=True)
    if discovered["ocean_path"]:
        print(f"OCEAN        : {_fmt_paths(discovered['ocean_path'])}", flush=True)
    print(f"EMIS streams : {[(lbl, [p.name for p in ps]) for lbl, ps in discovered['emis_paths']]}", flush=True)
    print(
        f"PT3D streams : {len(discovered['pt3d_streams'])} discovered "
        f"(enabled={enable_pt3d}, ipvert={args.pt3d_ipvert}): "
        f"{[lbl for lbl, _, _ in discovered['pt3d_streams']]}",
        flush=True,
    )
    if enable_beis4 and discovered["beis_norm_emis_path"] is not None:
        print(f"BEIS_NORM    : {_fmt_paths(discovered['beis_norm_emis_path'])}", flush=True)
    if enable_ltng and discovered["ltng_parms_path"] is not None:
        print(
            f"LTNG files   : parms={_fmt_paths(discovered['ltng_parms_path'])}, "
            f"data={_fmt_paths(discovered['ltng_data_path'] or [])}",
            flush=True,
        )
    if enable_abflux:
        print(
            f"EPIC files   : soil={_fmt_paths(discovered['e2c_soil_path'])}, "
            f"lu={_fmt_paths(discovered['e2c_lu_path'])}, "
            f"chem={_fmt_paths(discovered['e2c_chem_path'] or [])}",
            flush=True,
        )
    if enable_wbdust and wbdust_brown_veg:
        print(
            f"WBDUST veg   : pv={_fmt_paths(discovered['pv_avg_path'])}, "
            f"npv={_fmt_paths(discovered['npv_avg_path'])}",
            flush=True,
        )
    if desid_nml_eff is not None:
        print(f"DESID nml    : {Path(desid_nml_eff).name}", flush=True)
    preprocess_cmaq_netcdf_case(
        args.output_dir,
        gridcro2d_path=discovered["gridcro2d_path"],
        griddot2d_path=discovered["griddot2d_path"],
        metcro3d_path=discovered["metcro3d_path"],
        metdot3d_path=discovered["metdot3d_path"],
        metcro2d_path=discovered["metcro2d_path"],
        metbdy3d_path=discovered["metbdy3d_path"],
        lufrac_cro_path=discovered["lufrac_cro_path"],
        icon_path=discovered["icon_path"] if (eff_cgrid_path is None and eff_init_npz_path is None) else None,
        cgrid_path=eff_cgrid_path,
        init_state_npz_path=eff_init_npz_path,
        new_start=eff_new_start,
        init_tstep=args.init_tstep,
        bcon_path=discovered["bcon_path"],
        ocean_path=discovered["ocean_path"],
        emis_paths=discovered["emis_paths"],
        pt3d_streams=discovered["pt3d_streams"],
        enable_pt3d=enable_pt3d,
        pt3d_ipvert=args.pt3d_ipvert,
        mech_species=model.mech.species,
        mech_name=mech_spec.name,
        aero_table=aero_map.aero_table,
        nr_names=aero_map.nr_names,
        n_hours=args.hours,
        enable_inline_phot=True,
        omi_path=args.omi,
        omit_rj=True,
        enable_cldproc=enable_cldproc,
        enable_m3dry=True,
        depv_scheme=args.depv_scheme,
        enable_aero_depv=True,
        online_aero_depv=effective_online_aero_depv,
        enable_beis4=enable_beis4,
        beis_norm_emis_path=discovered["beis_norm_emis_path"],
        beis4_profile=mech_spec.beis4_profile,
        beis4_per_step=not args.beis4_hourly,
        stage_gas_per_step=not args.stage_gas_hourly,
        enable_soil_no=enable_soil_no,
        beis_soilinp_path=eff_beis_soilinp_path,
        beis_soilout_path=args.beis_soilout,
        enable_ssemis=enable_ssemis,
        enable_mgemis=enable_mgemis,
        enable_ltng=enable_ltng,
        ltng_data_path=discovered["ltng_data_path"],
        ltng_parms_path=discovered["ltng_parms_path"],
        enable_desid=True,
        desid_nml_path=desid_nml_eff,
        gc_nml_path=mech_spec.gc_nml_path,
        nr_nml_path=mech_spec.nr_nml_path,
        enable_abflux=enable_abflux,
        bidi_fert_nh3=bidi_fert_nh3,
        e2c_soil_path=discovered["e2c_soil_path"] if enable_abflux else None,
        e2c_chem_path=discovered["e2c_chem_path"] if enable_abflux else None,
        e2c_lu_path=discovered["e2c_lu_path"] if enable_abflux else None,
        media_conc_path=eff_media_conc_path,
        enable_wbdust=enable_wbdust,
        wbdust_brown_veg=wbdust_brown_veg,
        pv_avg_path=discovered["pv_avg_path"] if (enable_wbdust and wbdust_brown_veg) else None,
        npv_avg_path=discovered["npv_avg_path"] if (enable_wbdust and wbdust_brown_veg) else None,
        enable_pvo3=enable_pvo3,
        emis_source_diagnostics=bool(args.emis_source_diagnostics),
        compress=args.compress,
    )

    summary = validate_and_summarize_bundle(args.output_dir, model.mech.species)
    resolved_cfg_path = save_resolved_config(args.output_dir, section="preprocess", args=args)
    grid_meta = load_grid_metadata(args.output_dir)

    sim_hours = max(1, int(summary["n_hourly_files"]) - 1) if int(summary["n_hourly_files"]) > 1 else 1
    out_run_dir = Path("outputs") / f"{args.output_dir.name}_forward"
    next_steps = {
        "run_forward": (
            f"python scripts/run_12se1_gpu.py {args.config}"
            if getattr(args, "config", None) is not None
            else "python scripts/run_12se1_gpu.py configs/run_12se1.yaml"
        ),
        "view_info": f"python scripts/view_npz.py {args.output_dir} --info",
        "export_nc": (
            f"python scripts/export_netcdf.py --input {out_run_dir} "
            f"--bundle-dir {args.output_dir} --output {out_run_dir / 'cmaq_jax_out.nc'} --surface-only"
        ),
    }

    total_wall_s = time.perf_counter() - t_pre_start
    summary["total_wall_s"] = total_wall_s
    summary["config_file"] = str(args.config) if getattr(args, "config", None) is not None else None

    physics_info = {
        "config_file": summary["config_file"],
        "mech": mech_spec.name,
        "new_start": eff_new_start,
        "cgrid": str(eff_cgrid_path) if eff_cgrid_path is not None else None,
        "continue_from": str(eff_init_npz_path) if eff_init_npz_path is not None else None,
        "media_conc": str(eff_media_conc_path) if eff_media_conc_path is not None else None,
        "beis_soilinp": str(eff_beis_soilinp_path) if eff_beis_soilinp_path is not None else None,
        "n_gas": model.mech.n_species,
        "n_aero": aero_map.aero_table.n_aerospc,
        "n_nr": aero_map.n_nr,
        "depv_scheme": args.depv_scheme,
        "online_aero_depv": effective_online_aero_depv,
        "abflux": enable_abflux,
        "bidi_fert_nh3": bidi_fert_nh3,
        "beis4": enable_beis4,
        "beis4_per_step": bool(enable_beis4 and not args.beis4_hourly),
        "stage_gas_per_step": bool(args.depv_scheme == "stage" and not args.stage_gas_hourly),
        "soil_no": enable_soil_no,
        "pt3d": enable_pt3d,
        "pt3d_ipvert": args.pt3d_ipvert,
        "ssemis": enable_ssemis,
        "mgemis": enable_mgemis,
        "wbdust": enable_wbdust,
        "wbdust_brown_veg": wbdust_brown_veg,
        "ltng": enable_ltng,
        "pvo3": enable_pvo3,
        "emis_source_diagnostics": bool(args.emis_source_diagnostics),
        "compress": bool(args.compress),
    }

    manifest_path = _write_bundle_manifest(
        args.output_dir,
        summary=summary,
        grid_meta=grid_meta,
        discovered=discovered,
        physics=physics_info,
        next_steps=next_steps,
    )

    summary["domain"] = discovered["domain"] or grid_meta.get("gdnam")
    summary["manifest_path"] = str(manifest_path)
    summary["mech"] = mech_spec.name
    summary["depv_scheme"] = args.depv_scheme
    summary["online_aero_depv"] = effective_online_aero_depv
    summary["abflux_enabled"] = enable_abflux
    summary["wbdust_enabled"] = enable_wbdust
    summary["wbdust_brown_veg"] = wbdust_brown_veg
    summary["pvo3_enabled"] = enable_pvo3
    summary["emis_source_diagnostics"] = bool(args.emis_source_diagnostics)

    nz, ny, nx = summary["grid_shape"]  # type: ignore[misc]
    print("\n--- [Input] ---")
    print(f"  Domain / Grid : {summary['domain'] or 'unknown'} | nz={nz}, ny={ny}, nx={nx}")
    print(f"  CRS           : {_format_crs_summary(grid_meta)}")
    print(f"  Time window   : {_format_time_range(grid_meta, int(summary['n_hourly_files']))}")
    print("\n--- [Output] ---")
    print(f"  Bundle dir    : {args.output_dir}")
    print(f"  Frames / Size : {summary['n_hourly_files']} hourly files | {summary['total_size_mb']:.2f} MB")
    print(f"  Emissions     : {summary['n_active_gas_emis_species']} active gas spc | max_lays={summary['max_emis_lays']} | aero_emis={summary['has_aero_emis']}")
    print(f"  Sanity audit  : all_finite={summary['all_finite']} | max_O3_Vd={summary['max_o3_vd_m_s']:.4e} m/s")
    print(f"  Elapsed time  : {total_wall_s:.2f}s")
    print(f"  Manifest      : {manifest_path}")
    print(f"  Resolved cfg  : {resolved_cfg_path}")
    print("\n--- [Physics] ---")
    print(f"  Mechanism     : {mech_spec.name} ({model.mech.n_species} gas/het, {aero_map.aero_table.n_aerospc} AE, {aero_map.n_nr} NR)")
    print(f"  Dry dep       : scheme={args.depv_scheme}, online_aero_depv={effective_online_aero_depv}, abflux={enable_abflux}")
    print(
        f"  Modules       : BEIS4={enable_beis4}(soil_no={enable_soil_no}), PT3D={enable_pt3d}({len(discovered['pt3d_streams'])}), "
        f"SSEMIS={enable_ssemis}, MGEMIS={enable_mgemis}, WBDUST={enable_wbdust}, LTNG={enable_ltng}, "
        f"CLDPROC={summary['has_cloud_met']}, PVO3={summary['has_pvo3']}, inline_PHOT={summary['has_phot_met']}"
    )
    print("\n--- [Next Step] ---")
    print(f"  Run forward   : {next_steps['run_forward']}")
    print(f"  Inspect       : {next_steps['view_info']}")
    print(f"  Export CF-NC  : {next_steps['export_nc']}")
    return summary


if __name__ == "__main__":
    main()
