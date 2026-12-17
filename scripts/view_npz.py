#!/usr/bin/env python3
"""Lightweight inspection and quick-plot CLI for CMAQ-JAX ``.npz`` bundles & outputs.

Works with pure ``numpy`` + ``matplotlib`` (zero JAX import overhead) and uses
``cartopy`` automatically when installed, falling back cleanly to plain
``matplotlib`` ``pcolormesh``. Headless-safe (``Agg`` backend) by default for
Google Colab, SSH, and CI; pass ``--show`` for an interactive Matplotlib window
(with an interactive hour slider on multi-hour datasets).

Supported targets (file or directory):
  - Preprocessed bundle directory (``grid.npz``, ``init_state.npz``, ``hourly/``)
  - Forward output directory (``aconc_aelmo_hour_*.npz``, ``conc_hour_*.npz``, ``restart_hour_*.npz``)
  - Adjoint / HVP / sensitivity output directory (``adjoint_sensitivities.npz``, ``hvp_sensitivities.npz``, ``sens_*.npz``)
  - Any single ``.npz`` file

Example usage::

    # Audit keys, shapes, units, min/mean/max, and NaN counts
    python scripts/view_npz.py outputs/bench_48h_forward --info

    # Quick PNG map of surface O3 at hour 18
    python scripts/view_npz.py outputs/bench_48h_forward \\
        --species O3 --hour 18 --out o3_h18.png

    # Signed diverging 0-centered adjoint footprint with receptor overlay
    python scripts/view_npz.py outputs/atlanta_o3_adjoint \\
        --species NO --hour total --out atlanta_dO3_dNO.png

    # Receptor time series at nearest (lat, lon)
    python scripts/view_npz.py outputs/bench_48h_forward \\
        --plot timeseries --species O3,NO2,PM25_TOT --lat 33.75 --lon -84.39 --out ts.png
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

_KNOWN_UNITS: dict[str, str] = {
    "gas_aconc": "ppmV",
    "conc": "ppmV",
    "nr_aconc": "ppmV",
    "nr_conc": "ppmV",
    "ddep": "ppmV m",
    "nr_ddep": "ppmV m",
    "wdep": "kg ha-1",
    "nr_wdep": "kg ha-1",
    "hp_wdep": "mm mol L-1",
    "aero_mass": "ug m-3",
    "aero_num": "m-3",
    "aero_srf": "m2 m-3",
    "aero_ddep_mass": "ug m-2",
    "aero_wdep_mass": "kg ha-1",
    "nh3_bidi_emis": "ppmV m",
    "temp": "K",
    "pres": "atm",
    "h2o": "ppmV",
    "airdens": "kg m-3",
    "rhoj": "kg m-2",
    "u": "m s-1",
    "v": "m s-1",
    "zf": "m",
    "zh": "m",
    "pbl": "m",
    "kz": "m2 s-1",
    "vd": "m s-1",
    "lat": "deg N",
    "lon": "deg E",
    "dx1": "m",
    "dx2": "m",
    "xcell": "m",
    "ycell": "m",
    "vgtop": "Pa",
    "receptor_mask": "1",
    "hour_weights": "1",
}


def _infer_unit(key: str) -> str:
    if key in _KNOWN_UNITS:
        return _KNOWN_UNITS[key]
    ku = key.upper()
    if ku.startswith("AELMO_"):
        sub = ku[6:]
        if sub.startswith(("PM", "AWATER")):
            return "ug m-3"
        if sub.startswith("DG_"):
            return "um"
        if sub.startswith("NUM_"):
            return "m-3"
        if sub.startswith("SRF_"):
            return "m2 m-3"
        if sub.startswith("DENS_"):
            return "kg m-3"
        return "1"
    if ku.startswith(("HOUR_GRADS", "TOTAL_GRAD", "HOUR_HVPS", "TOTAL_HVP", "G_", "HVP_")):
        return "dJ/du"
    if ku.startswith("STATE0_GRAD_"):
        return "dJ/dC0"
    return "-"


def _ioapi_to_datetime(jdate: int, jtime: int) -> datetime | None:
    if jdate <= 0:
        return None
    yr = int(jdate) // 1000
    doy = int(jdate) % 1000
    if yr <= 0 or doy <= 0:
        return None
    hh = int(jtime) // 10000
    mm = (int(jtime) // 100) % 100
    ss = int(jtime) % 100
    return datetime(yr, 1, 1) + timedelta(days=doy - 1, hours=hh, minutes=mm, seconds=ss)


def _resolve_grid_npz(target: Path, bundle_dir: Path | None) -> Path | None:
    if bundle_dir is not None:
        p = Path(bundle_dir)
        cand = p / "grid.npz" if p.is_dir() else p
        return cand if cand.is_file() else None
    search_dir = target if target.is_dir() else target.parent
    for cand in (search_dir / "grid.npz", search_dir.parent / "grid.npz"):
        if cand.is_file():
            return cand
    cfg_path = search_dir / "resolved_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            bdir = cfg.get("options", {}).get("bundle_dir")
            if bdir:
                cand = Path(bdir) / "grid.npz"
                if cand.is_file():
                    return cand
        except Exception:
            pass
    return None


def _load_grid_meta(grid_npz: Path | None) -> dict[str, Any]:
    if grid_npz is None or not grid_npz.is_file():
        return {}
    meta: dict[str, Any] = {}
    with np.load(grid_npz) as data:
        for k in ("dx1", "dx2", "p_alp", "p_bet", "p_gam", "xcent", "ycent", "xorig", "yorig", "xcell", "ycell"):
            if k in data:
                arr = np.asarray(data[k], dtype=np.float64)
                meta[k] = float(arr.item()) if arr.ndim == 0 else arr
        for k in ("gdtyp", "sdate", "stime", "tstep", "n_hours"):
            if k in data:
                meta[k] = int(np.asarray(data[k]).item())
        for k in ("gdnam", "mech_name"):
            if k in data:
                meta[k] = str(np.asarray(data[k]).item())
        for k in ("lat", "lon", "x3face"):
            if k in data:
                meta[k] = np.asarray(data[k], dtype=np.float64)
        for k in ("hour_jdate", "hour_jtime"):
            if k in data:
                meta[k] = np.asarray(data[k], dtype=np.int32)
        for k in ("species_names", "nr_names", "aero_species_names"):
            if k in data:
                meta[k] = tuple(str(x) for x in np.asarray(data[k]).tolist())
    return meta


def _hour_label(hour_idx: int, grid_meta: dict[str, Any]) -> str:
    jdates = grid_meta.get("hour_jdate")
    jtimes = grid_meta.get("hour_jtime")
    if jdates is not None and jtimes is not None and 0 <= hour_idx < len(jdates):
        dt = _ioapi_to_datetime(int(jdates[hour_idx]), int(jtimes[hour_idx]))
        if dt is not None:
            return dt.strftime("%Y-%m-%d %H:%MZ")
    if "sdate" in grid_meta:
        dt0 = _ioapi_to_datetime(int(grid_meta["sdate"]), int(grid_meta.get("stime", 0)))
        if dt0 is not None:
            dt = dt0 + timedelta(hours=int(hour_idx))
            return dt.strftime("%Y-%m-%d %H:%MZ")
    return f"Hour {hour_idx}"


def _classify_target(target: Path) -> tuple[str, list[Path]]:
    """Classify ``target`` into ``('bundle' | 'forward' | 'adjoint' | 'file', files)``."""
    if target.is_file():
        stem = target.stem.lower()
        if "sensitivities" in stem or stem.startswith("sens_"):
            return "adjoint", [target]
        with np.load(target) as d:
            if any(k in d.files for k in ("hour_grads", "total_grad", "hour_hvps", "total_hvp", "g_emis", "g_conc")):
                return "adjoint", [target]
        return "file", [target]

    if not target.is_dir():
        raise FileNotFoundError(f"Target path not found: {target}")

    if (target / "grid.npz").is_file() and (target / "hourly").is_dir():
        hourly = sorted((target / "hourly").glob("hour_*.npz"))
        if hourly:
            return "bundle", hourly

    fwd = sorted(target.glob("aconc_aelmo_hour_*.npz")) or sorted(target.glob("conc_hour_*.npz"))
    if fwd:
        return "forward", fwd

    sens = sorted(
        p
        for pat in (
            "adjoint_sensitivities.npz",
            "hvp_sensitivities.npz",
            "ddm_sensitivities.npz",
            "hddm_sensitivities.npz",
            "sens_*.npz",
        )
        for p in target.glob(pat)
    )
    sens = list(dict.fromkeys(sens))
    if sens:
        return "adjoint", sens

    restarts = sorted(target.glob("restart_hour_*.npz"))
    if restarts:
        return "forward", restarts

    any_npz = sorted(target.glob("*.npz"))
    if any_npz:
        return "file", any_npz
    raise FileNotFoundError(f"No .npz files found in {target}")


def _extract_hour_idx(path: Path, fallback: int) -> int:
    m = re.search(r"hour_(\d+)", path.stem)
    return int(m.group(1)) if m else fallback


def inspect_target(target: Path, bundle_dir: Path | None = None) -> dict[str, Any]:
    """Print and return structured stats (keys, shapes, units, min/mean/max, NaN count)."""
    kind, files = _classify_target(target)
    grid_npz = _resolve_grid_npz(target, bundle_dir)
    grid_meta = _load_grid_meta(grid_npz)

    print(f"=== CMAQ-JAX NPZ Inspector ({kind}) ===")
    print(f"Target    : {target} ({len(files)} primary file(s))")
    if grid_meta:
        gdnam = grid_meta.get("gdnam", "unknown")
        gdtyp = grid_meta.get("gdtyp", "?")
        lat_s = grid_meta["lat"].shape if "lat" in grid_meta else None
        print(
            f"Grid meta : GDNAM={gdnam} | GDTYP={gdtyp} | mech={grid_meta.get('mech_name', '?')} "
            f"| lat/lon={lat_s} | n_hours={grid_meta.get('n_hours', '?')}"
        )

    inspect_files: list[Path] = []
    if kind == "bundle":
        for static_name in ("grid.npz", "init_state.npz"):
            sp = target / static_name
            if sp.is_file():
                inspect_files.append(sp)
        inspect_files.append(files[0])
    else:
        inspect_files.append(files[0])

    all_entries: list[dict[str, Any]] = []
    for fp in inspect_files:
        print(f"\n[{fp.name}]")
        header = f"{'Key':<28} {'Shape':<18} {'Dtype':<10} {'Units':<10} {'Min':>11} {'Mean':>11} {'Max':>11} {'NaN/Inf':>8}"
        print(header)
        print("-" * len(header))
        with np.load(fp) as d:
            for k in sorted(d.files):
                arr = d[k]
                unit = _infer_unit(k)
                shape_s = str(arr.shape)
                dtype_s = str(arr.dtype)
                if np.issubdtype(arr.dtype, np.number) and arr.size > 0:
                    finite = np.isfinite(arr)
                    n_bad = int(arr.size - np.count_nonzero(finite))
                    if np.any(finite):
                        vals = arr[finite].astype(np.float64, copy=False)
                        vmin, vmean, vmax = float(np.min(vals)), float(np.mean(vals)), float(np.max(vals))
                    else:
                        vmin = vmean = vmax = float("nan")
                    print(
                        f"{k:<28} {shape_s:<18} {dtype_s:<10} {unit:<10} "
                        f"{vmin:>11.4g} {vmean:>11.4g} {vmax:>11.4g} {n_bad:>8d}"
                    )
                    all_entries.append(
                        {
                            "file": fp.name,
                            "key": k,
                            "shape": list(arr.shape),
                            "dtype": dtype_s,
                            "units": unit,
                            "min": vmin,
                            "mean": vmean,
                            "max": vmax,
                            "non_finite": n_bad,
                        }
                    )
                else:
                    preview = str(arr.item()) if arr.ndim == 0 else f"len={arr.size}"
                    print(f"{k:<28} {shape_s:<18} {dtype_s:<10} {unit:<10} {preview}")
                    all_entries.append(
                        {
                            "file": fp.name,
                            "key": k,
                            "shape": list(arr.shape),
                            "dtype": dtype_s,
                            "units": unit,
                            "non_finite": 0,
                        }
                    )

    return {
        "kind": kind,
        "target": str(target),
        "n_files": len(files),
        "grid_meta_present": bool(grid_meta),
        "entries": all_entries,
    }


def _extract_2d_field_from_file(
    fp: Path,
    var_spec: str,
    *,
    layer: int,
    gas_units: str,
    grid_meta: dict[str, Any],
) -> tuple[np.ndarray, str, str, bool]:
    """Extract a 2D ``(ny, nx)`` slice from a single forward/bundle/generic ``.npz`` file.

    Returns:
        ``(field_2d, label, units, is_signed)``.
    """
    with np.load(fp) as d:
        raw = var_spec.strip()
        low = raw.lower()
        up = raw.upper()

        # Prefix selectors: ddep:SPC, wdep:SPC, vd:SPC, conc:SPC
        if ":" in raw:
            prefix, spc = raw.split(":", 1)
            pl = prefix.strip().lower()
            su = spc.strip().upper()
            gas_names = (
                [str(s).upper() for s in d["gas_species"].tolist()]
                if "gas_species" in d
                else [str(s).upper() for s in grid_meta.get("species_names", ())]
            )
            nr_names = (
                [str(s).upper() for s in d["nr_species"].tolist()]
                if "nr_species" in d
                else [str(s).upper() for s in grid_meta.get("nr_names", ())]
            )
            if pl == "ddep":
                if "ddep" in d and su in gas_names:
                    return np.asarray(d["ddep"][:, :, gas_names.index(su)], dtype=np.float64), f"DDEP {su}", "ppmV m", False
                if "nr_ddep" in d and su in nr_names:
                    return np.asarray(d["nr_ddep"][:, :, nr_names.index(su)], dtype=np.float64), f"DDEP {su}", "ppmV m", False
            elif pl == "wdep":
                if "wdep" in d and su in gas_names:
                    return np.asarray(d["wdep"][:, :, gas_names.index(su)], dtype=np.float64), f"WDEP {su}", "kg ha-1", False
                if "nr_wdep" in d and su in nr_names:
                    return np.asarray(d["nr_wdep"][:, :, nr_names.index(su)], dtype=np.float64), f"WDEP {su}", "kg ha-1", False
            elif pl == "vd" and "vd" in d and su in gas_names:
                return np.asarray(d["vd"][:, :, gas_names.index(su)], dtype=np.float64), f"Vd {su}", "m s-1", False
            elif pl == "conc":
                arr_k = "gas_aconc" if "gas_aconc" in d else ("conc" if "conc" in d else None)
                if arr_k and su in gas_names:
                    scale = 1.0e3 if gas_units == "ppb" else 1.0
                    u = "ppbV" if gas_units == "ppb" else "ppmV"
                    return np.asarray(d[arr_k][layer, :, :, gas_names.index(su)], dtype=np.float64) * scale, su, u, False
            raise KeyError(f"Could not resolve selector {var_spec!r} in {fp.name}.")

        # Direct key match
        if raw in d.files:
            arr = np.asarray(d[raw], dtype=np.float64)
            unit = _infer_unit(raw)
            is_signed = low.startswith(("g_", "hvp_", "state0_grad_", "hour_grad", "total_grad"))
            if arr.ndim == 2:
                return arr, raw, unit, is_signed
            if arr.ndim == 3:
                return arr[layer], f"{raw}[L{layer}]", unit, is_signed
            raise ValueError(f"Raw key {raw!r} has shape {arr.shape}; specify a species or 2D/3D key.")

        # AELMO diagnostic match (e.g., PM25_TOT -> aelmo_PM25_TOT)
        aelmo_key = f"aelmo_{up}"
        if aelmo_key in d.files:
            arr = np.asarray(d[aelmo_key], dtype=np.float64)
            field = arr[layer] if arr.ndim == 3 else arr
            return field, up, _infer_unit(aelmo_key), False

        # Gas / NR species match
        gas_names = (
            [str(s).upper() for s in d["gas_species"].tolist()]
            if "gas_species" in d
            else [str(s).upper() for s in grid_meta.get("species_names", ())]
        )
        nr_names = (
            [str(s).upper() for s in d["nr_species"].tolist()]
            if "nr_species" in d
            else [str(s).upper() for s in grid_meta.get("nr_names", ())]
        )
        gas_arr_key = "gas_aconc" if "gas_aconc" in d else ("conc" if "conc" in d else None)
        if gas_arr_key is not None and up in gas_names:
            idx = gas_names.index(up)
            scale = 1.0e3 if gas_units == "ppb" else 1.0
            u = "ppbV" if gas_units == "ppb" else "ppmV"
            return np.asarray(d[gas_arr_key][layer, :, :, idx], dtype=np.float64) * scale, up, u, False
        nr_arr_key = "nr_aconc" if "nr_aconc" in d else ("nr_conc" if "nr_conc" in d else None)
        if nr_arr_key is not None and up in nr_names:
            idx = nr_names.index(up)
            scale = 1.0e3 if gas_units == "ppb" else 1.0
            u = "ppbV" if gas_units == "ppb" else "ppmV"
            return np.asarray(d[nr_arr_key][layer, :, :, idx], dtype=np.float64) * scale, up, u, False

    raise KeyError(f"Variable/species {var_spec!r} not found in {fp.name}.")


def _load_adjoint_frames(
    sens_file: Path,
    var_spec: str | None,
    *,
    hour_spec: str | None,
    layer: int,
    grid_meta: dict[str, Any],
) -> tuple[list[np.ndarray], list[str], str, str, np.ndarray | None]:
    """Load 2D sensitivity map frame(s) and optional receptor_mask from a sensitivity ``.npz``."""
    run_summary: dict[str, Any] = {}
    rs_path = sens_file.parent / "run_summary.json"
    if rs_path.is_file():
        try:
            run_summary = json.loads(rs_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    obj = run_summary.get("objective")
    obj_u = "ppbV" if obj == "o3" else ("ug m-3" if obj == "pm25" else ("ppbV + ug m-3" if obj == "o3_pm25" else "dJ/du"))

    with np.load(sens_file) as d:
        receptor_mask = np.asarray(d["receptor_mask"], dtype=np.float64) if ("receptor_mask" in d and d["receptor_mask"].ndim == 2) else None
        ctrl_species = [str(s).upper() for s in d["ctrl_species"].tolist()] if "ctrl_species" in d else []
        hours_arr = [int(h) for h in d["hours"].ravel()] if "hours" in d else []

        # Default variable: first control species or first 2D/3D spatial sensitivity array
        if var_spec is None:
            if ctrl_species:
                var_spec = ctrl_species[0]
            else:
                for k in d.files:
                    if d[k].ndim >= 2 and np.issubdtype(d[k].dtype, np.floating):
                        var_spec = k
                        break
        if var_spec is None:
            raise ValueError(f"No plottable 2D sensitivity arrays found in {sens_file.name}.")

        raw = var_spec.strip()
        up = raw.upper()

        # Direct 2D/3D/4D key (e.g. state0_grad_o3_sfc, receptor_mask, g_emis, g_conc)
        if raw in d.files:
            arr = np.asarray(d[raw], dtype=np.float64)
            if arr.ndim == 2:
                return [arr], [raw], raw, _infer_unit(raw), receptor_mask
            if arr.ndim == 3:
                return [arr[layer]], [f"{raw}[L{layer}]"], raw, _infer_unit(raw), receptor_mask
            if arr.ndim == 4:
                frames = [arr[i, :, :, 0] for i in range(arr.shape[0])]
                labels = [f"{raw}[{i}]" for i in range(arr.shape[0])]
                return frames, labels, raw, _infer_unit(raw), receptor_mask

        # Control species lookup (supports 'NO', 'grad:NO', 'hvp:NO')
        use_hvp = False
        spc = up
        if ":" in raw:
            pref, spc_part = raw.split(":", 1)
            use_hvp = pref.strip().lower() == "hvp"
            spc = spc_part.strip().upper()
        if spc in ctrl_species:
            ci = ctrl_species.index(spc)
            total_key = "total_hvp" if (use_hvp and "total_hvp" in d) else "total_grad"
            hour_key = "hour_hvps" if (use_hvp and "hour_hvps" in d) else "hour_grads"
            tag = "HVP" if use_hvp else "Adjoint dJ/dE"

            if hour_spec in (None, "total") and total_key in d and d[total_key].ndim == 3:
                return (
                    [np.asarray(d[total_key][:, :, ci], dtype=np.float64)],
                    [f"Total ({hours_arr[0]}..{hours_arr[-1]})" if hours_arr else "Total"],
                    f"{tag} ({spc})",
                    obj_u,
                    receptor_mask,
                )
            if hour_key in d and d[hour_key].ndim == 4:
                hg = np.asarray(d[hour_key][:, :, :, ci], dtype=np.float64)
                if hour_spec == "mean":
                    return [np.mean(hg, axis=0)], ["Mean over hours"], f"{tag} ({spc})", obj_u, receptor_mask
                if hour_spec is not None and hour_spec != "total":
                    h_req = int(hour_spec)
                    t_idx = hours_arr.index(h_req) if h_req in hours_arr else h_req
                    lbl = _hour_label(hours_arr[t_idx] if t_idx < len(hours_arr) else t_idx, grid_meta)
                    return [hg[t_idx]], [lbl], f"{tag} ({spc})", obj_u, receptor_mask
                frames = [hg[i] for i in range(hg.shape[0])]
                labels = [_hour_label(hours_arr[i] if i < len(hours_arr) else i, grid_meta) for i in range(hg.shape[0])]
                return frames, labels, f"{tag} ({spc})", obj_u, receptor_mask

    raise KeyError(
        f"Could not extract 2D spatial sensitivity for {var_spec!r} from {sens_file.name} "
        f"(ctrl_species={ctrl_species})."
    )


def _setup_matplotlib(show: bool):
    import os

    if not show:
        os.environ["MPLBACKEND"] = "Agg"  # ignore an inherited notebook backend; read at import time
    import matplotlib

    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    return plt, mcolors, Slider


def _maybe_cartopy(use_cartopy: bool, grid_meta: dict[str, Any]):
    if not use_cartopy:
        return None, None, None
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError:
        return None, None, None

    gdtyp = grid_meta.get("gdtyp")
    proj = ccrs.PlateCarree()
    if gdtyp == 2:
        proj = ccrs.LambertConformal(
            central_longitude=float(grid_meta.get("p_gam", grid_meta.get("xcent", -97.0))),
            central_latitude=float(grid_meta.get("ycent", 40.0)),
            standard_parallels=(
                float(grid_meta.get("p_alp", 33.0)),
                float(grid_meta.get("p_bet", 45.0)),
            ),
        )
    elif gdtyp == 6:
        hem = 90.0 if float(grid_meta.get("p_alp", 1.0)) >= 0.0 else -90.0
        proj = (
            ccrs.NorthPolarStereo(central_longitude=float(grid_meta.get("p_gam", -98.0)))
            if hem > 0
            else ccrs.SouthPolarStereo(central_longitude=float(grid_meta.get("p_gam", 0.0)))
        )
    elif gdtyp == 5:
        proj = ccrs.Mercator(central_longitude=float(grid_meta.get("p_gam", 0.0)))
    return ccrs, cfeature, proj


def _draw_receptor_overlay(ax, receptor_mask: np.ndarray | None, lat: np.ndarray | None, lon: np.ndarray | None, transform=None) -> None:
    if receptor_mask is None or receptor_mask.ndim != 2:
        return
    # Skip uniform full-domain mask
    if np.allclose(receptor_mask, receptor_mask.flat[0]):
        return
    ys, xs = np.nonzero(receptor_mask > 0.0)
    if ys.size == 0:
        return
    cy = float(np.mean(ys))
    cx = float(np.mean(xs))
    kw = {"transform": transform} if transform is not None else {}
    if lat is not None and lon is not None:
        py = float(np.mean(lat[ys, xs]))
        px = float(np.mean(lon[ys, xs]))
        ax.plot(px, py, marker="*", color="black", markeredgecolor="white", markersize=12, zorder=10, **kw)
    else:
        ax.plot(cx, cy, marker="*", color="black", markeredgecolor="white", markersize=12, zorder=10)


def plot_spatial_map(
    target: Path,
    *,
    var_spec: str | None,
    hour_spec: str | None,
    layer: int,
    bundle_dir: Path | None,
    gas_units: str,
    vmin: float | None,
    vmax: float | None,
    cmap: str | None,
    force_diverging: bool,
    no_cartopy: bool,
    out_path: Path | None,
    show: bool,
) -> dict[str, Any]:
    """Render a 2D spatial map (PNG or interactive Matplotlib window with hour slider)."""
    kind, files = _classify_target(target)
    grid_npz = _resolve_grid_npz(target, bundle_dir)
    grid_meta = _load_grid_meta(grid_npz)
    lat = grid_meta.get("lat")
    lon = grid_meta.get("lon")

    receptor_mask: np.ndarray | None = None
    is_signed = force_diverging

    if kind == "adjoint":
        frames, frame_labels, var_label, unit_label, receptor_mask = _load_adjoint_frames(
            files[0], var_spec, hour_spec=hour_spec, layer=layer, grid_meta=grid_meta
        )
        is_signed = True
    else:
        eff_var = var_spec or ("O3" if kind == "forward" else "temp")
        hour_indices = [_extract_hour_idx(fp, i) for i, fp in enumerate(files)]
        if hour_spec == "mean":
            arrs = []
            for fp in files:
                f2d, var_label, unit_label, sgn = _extract_2d_field_from_file(
                    fp, eff_var, layer=layer, gas_units=gas_units, grid_meta=grid_meta
                )
                arrs.append(f2d)
                is_signed = is_signed or sgn
            frames = [np.mean(np.stack(arrs, axis=0), axis=0)]
            frame_labels = [f"Mean ({len(files)}h)"]
        elif show and len(files) > 1 and hour_spec is None:
            frames = []
            frame_labels = []
            for fp, hi in zip(files, hour_indices):
                f2d, var_label, unit_label, sgn = _extract_2d_field_from_file(
                    fp, eff_var, layer=layer, gas_units=gas_units, grid_meta=grid_meta
                )
                frames.append(f2d)
                frame_labels.append(_hour_label(hi, grid_meta))
                is_signed = is_signed or sgn
        else:
            if hour_spec is None or hour_spec == "total":
                sel_i = 0
            else:
                req_h = int(hour_spec)
                sel_i = hour_indices.index(req_h) if req_h in hour_indices else req_h
            f2d, var_label, unit_label, sgn = _extract_2d_field_from_file(
                files[sel_i], eff_var, layer=layer, gas_units=gas_units, grid_meta=grid_meta
            )
            frames = [f2d]
            frame_labels = [_hour_label(hour_indices[sel_i], grid_meta)]
            is_signed = is_signed or sgn

    # Auto-detect diverging if negative & positive values coexist
    stacked = np.stack(frames, axis=0)
    finite_vals = stacked[np.isfinite(stacked)]
    data_min = float(np.min(finite_vals)) if finite_vals.size else 0.0
    data_max = float(np.max(finite_vals)) if finite_vals.size else 1.0
    if (not is_signed) and data_min < 0.0 and data_max > 0.0:
        is_signed = True

    plt, mcolors, Slider = _setup_matplotlib(show)
    eff_cmap = cmap or ("RdBu_r" if is_signed else "viridis")
    norm = None
    if is_signed:
        max_abs = max(abs(data_min), abs(data_max))
        lim = max(abs(vmin) if vmin is not None else 0.0, abs(vmax) if vmax is not None else 0.0)
        if lim <= 0.0:
            lim = max_abs if max_abs > 0.0 else 1.0
        lo = vmin if vmin is not None else -lim
        hi = vmax if vmax is not None else lim
        if lo < 0.0 < hi:
            norm = mcolors.TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)
        else:
            norm = mcolors.Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1.0)
    else:
        lo = vmin if vmin is not None else data_min
        hi = vmax if vmax is not None else (data_max if data_max > lo else lo + 1.0)
        norm = mcolors.Normalize(vmin=lo, vmax=hi)

    ny, nx = frames[0].shape
    has_geo = lat is not None and lon is not None and lat.shape == (ny, nx) and lon.shape == (ny, nx)
    ccrs, cfeature, proj = _maybe_cartopy(use_cartopy=(has_geo and not no_cartopy), grid_meta=grid_meta)

    fig = plt.figure(figsize=(8.5, 6.2))
    if ccrs is not None and proj is not None:
        ax = fig.add_subplot(1, 1, 1, projection=proj)
        mesh = ax.pcolormesh(
            lon, lat, frames[0], cmap=eff_cmap, norm=norm, shading="auto", transform=ccrs.PlateCarree()
        )
        ax.add_feature(cfeature.COASTLINE, linewidth=0.7)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5)
        ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="0.4")
        _draw_receptor_overlay(ax, receptor_mask, lat, lon, transform=ccrs.PlateCarree())
    else:
        ax = fig.add_subplot(1, 1, 1)
        if has_geo:
            mesh = ax.pcolormesh(lon, lat, frames[0], cmap=eff_cmap, norm=norm, shading="auto")
            ax.set_xlabel("Longitude [deg E]")
            ax.set_ylabel("Latitude [deg N]")
            mean_lat = float(np.mean(lat))
            cos_l = max(float(np.cos(np.deg2rad(mean_lat))), 0.1)
            ax.set_aspect(1.0 / cos_l)
            _draw_receptor_overlay(ax, receptor_mask, lat, lon)
        else:
            mesh = ax.pcolormesh(frames[0], cmap=eff_cmap, norm=norm, shading="auto")
            ax.set_xlabel("Grid Column (x)")
            ax.set_ylabel("Grid Row (y)")
            ax.set_aspect("equal")
            _draw_receptor_overlay(ax, receptor_mask, None, None)

    cb = fig.colorbar(mesh, ax=ax, pad=0.03, shrink=0.88)
    cb.set_label(f"{var_label} [{unit_label}]")
    gdnam = grid_meta.get("gdnam", "")
    dom_tag = f" | {gdnam}" if gdnam else ""
    title_obj = ax.set_title(f"{var_label} (L{layer}){dom_tag} — {frame_labels[0]}")

    if show and len(frames) > 1:
        fig.subplots_adjust(bottom=0.16)
        ax_sl = fig.add_axes([0.16, 0.04, 0.68, 0.035])
        slider = Slider(ax_sl, "Hour", 0, len(frames) - 1, valinit=0, valstep=1)

        def _on_slide(val: float) -> None:
            idx = int(val)
            mesh.set_array(frames[idx].ravel())
            title_obj.set_text(f"{var_label} (L{layer}){dom_tag} — {frame_labels[idx]}")
            fig.canvas.draw_idle()

        slider.on_changed(_on_slide)
    else:
        fig.tight_layout()

    saved_path: str | None = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        saved_path = str(out_path)
    elif not show:
        safe_var = re.sub(r"[^A-Za-z0-9_.-]+", "_", var_label)
        default_out = Path(f"{target.stem}_{safe_var}.png")
        fig.savefig(default_out, dpi=150)
        saved_path = str(default_out)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "plot": "map",
        "kind": kind,
        "var": var_label,
        "units": unit_label,
        "diverging": is_signed,
        "cmap": eff_cmap,
        "n_frames": len(frames),
        "out_path": saved_path,
    }


def _resolve_receptor_ij(
    ny: int,
    nx: int,
    *,
    iy: int | None,
    ix: int | None,
    req_lat: float | None,
    req_lon: float | None,
    grid_meta: dict[str, Any],
) -> tuple[int | None, int | None, str]:
    if req_lat is not None and req_lon is not None:
        lat = grid_meta.get("lat")
        lon = grid_meta.get("lon")
        if lat is None or lon is None or lat.shape != (ny, nx):
            raise ValueError("--lat/--lon requires lat/lon arrays in grid.npz (pass --bundle-dir).")
        d2 = (lat - req_lat) ** 2 + (lon - req_lon) ** 2
        flat_idx = int(np.argmin(d2))
        ry, rx = divmod(flat_idx, nx)
        return ry, rx, f"({lat[ry, rx]:.2f}N, {lon[ry, rx]:.2f}E) [iy={ry}, ix={rx}]"
    if iy is not None and ix is not None:
        if not (0 <= iy < ny and 0 <= ix < nx):
            raise ValueError(f"Receptor (iy={iy}, ix={ix}) out of bounds for ({ny}, {nx}).")
        return iy, ix, f"iy={iy}, ix={ix}"
    if (iy is None) != (ix is None):
        raise ValueError("Specify both --iy and --ix together.")
    if (req_lat is None) != (req_lon is None):
        raise ValueError("Specify both --lat and --lon together.")
    return None, None, "Domain Mean"


def plot_timeseries(
    target: Path,
    *,
    var_spec: str | None,
    layer: int,
    bundle_dir: Path | None,
    gas_units: str,
    iy: int | None,
    ix: int | None,
    radius: int,
    req_lat: float | None,
    req_lon: float | None,
    out_path: Path | None,
    show: bool,
) -> dict[str, Any]:
    """Render hourly receptor (or domain-mean) time series to PNG or interactive window."""
    kind, files = _classify_target(target)
    grid_npz = _resolve_grid_npz(target, bundle_dir)
    grid_meta = _load_grid_meta(grid_npz)

    species_list = [s.strip() for s in (var_spec or "O3").split(",") if s.strip()]
    series_data: dict[str, tuple[np.ndarray, str]] = {}
    x_labels: list[str] = []
    loc_label = "Domain Mean"

    if kind == "adjoint":
        with np.load(files[0]) as d:
            hours_arr = [int(h) for h in d["hours"].ravel()] if "hours" in d else list(range(int(d["hour_grads"].shape[0])))
            x_labels = [_hour_label(h, grid_meta) for h in hours_arr]
            ctrl_species = [str(s).upper() for s in d["ctrl_species"].tolist()] if "ctrl_species" in d else []
            hg = np.asarray(d["hour_grads"], dtype=np.float64)
            if var_spec is None and ctrl_species:
                species_list = ctrl_species
            for sp in species_list:
                su = sp.upper()
                if su not in ctrl_species:
                    raise KeyError(f"Control species {su!r} not in {ctrl_species}.")
                ci = ctrl_species.index(su)
                if hg.ndim == 4:
                    _, ny, nx, _ = hg.shape
                    ry, rx, loc_label = _resolve_receptor_ij(
                        ny, nx, iy=iy, ix=ix, req_lat=req_lat, req_lon=req_lon, grid_meta=grid_meta
                    )
                    if ry is not None and rx is not None:
                        y0, y1 = max(0, ry - radius), min(ny, ry + radius + 1)
                        x0, x1 = max(0, rx - radius), min(nx, rx + radius + 1)
                        vals = np.sum(hg[:, y0:y1, x0:x1, ci], axis=(1, 2))
                    else:
                        vals = np.sum(hg[:, :, :, ci], axis=(1, 2))
                        loc_label = "Domain Sum"
                else:
                    vals = hg[:, ci]
                    loc_label = "Domain Uniform"
                series_data[su] = (vals, "dJ/du")
    else:
        hour_indices = [_extract_hour_idx(fp, i) for i, fp in enumerate(files)]
        x_labels = [_hour_label(hi, grid_meta) for hi in hour_indices]
        # Peek shape on first species / file
        f0, _, _, _ = _extract_2d_field_from_file(
            files[0], species_list[0], layer=layer, gas_units=gas_units, grid_meta=grid_meta
        )
        ny, nx = f0.shape
        ry, rx, loc_label = _resolve_receptor_ij(
            ny, nx, iy=iy, ix=ix, req_lat=req_lat, req_lon=req_lon, grid_meta=grid_meta
        )
        for sp in species_list:
            vals_list = []
            u_lbl = ""
            v_lbl = sp
            for fp in files:
                f2d, v_lbl, u_lbl, _ = _extract_2d_field_from_file(
                    fp, sp, layer=layer, gas_units=gas_units, grid_meta=grid_meta
                )
                if ry is not None and rx is not None:
                    y0, y1 = max(0, ry - radius), min(ny, ry + radius + 1)
                    x0, x1 = max(0, rx - radius), min(nx, rx + radius + 1)
                    vals_list.append(float(np.mean(f2d[y0:y1, x0:x1])))
                else:
                    vals_list.append(float(np.mean(f2d)))
            series_data[v_lbl] = (np.asarray(vals_list, dtype=np.float64), u_lbl)

    plt, _, _ = _setup_matplotlib(show)
    n_sp = len(series_data)
    fig, axes = plt.subplots(n_sp, 1, figsize=(9.0, max(3.4, 2.6 * n_sp)), sharex=True)
    if n_sp == 1:
        axes = [axes]
    x_idx = np.arange(len(x_labels))
    for ax, (sp_lbl, (vals, u_lbl)) in zip(axes, series_data.items()):
        ax.plot(x_idx, vals, marker="o", linewidth=1.8, markersize=4)
        ax.set_ylabel(f"{sp_lbl} [{u_lbl}]")
        ax.grid(True, alpha=0.35)
        if np.min(vals) < 0.0 < np.max(vals):
            ax.axhline(0.0, color="0.3", linestyle="--", linewidth=0.9)

    step = max(1, len(x_labels) // 8)
    axes[-1].set_xticks(x_idx[::step])
    axes[-1].set_xticklabels(x_labels[::step], rotation=25, ha="right")
    axes[0].set_title(f"CMAQ-JAX Time Series (L{layer}) — {loc_label}")
    fig.tight_layout()

    saved_path: str | None = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        saved_path = str(out_path)
    elif not show:
        default_out = Path(f"{target.stem}_timeseries.png")
        fig.savefig(default_out, dpi=150)
        saved_path = str(default_out)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return {
        "plot": "timeseries",
        "kind": kind,
        "species": list(series_data.keys()),
        "n_hours": len(x_labels),
        "location": loc_label,
        "out_path": saved_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Inspect and quick-plot CMAQ-JAX .npz bundles, forward outputs, and adjoint sensitivities."
    )
    p.add_argument(
        "target",
        type=Path,
        help="Path to a .npz file, preprocessed bundle directory, forward output directory, or sensitivity output directory.",
    )
    p.add_argument(
        "--info",
        action="store_true",
        help="Print inventory table (keys, shapes, dtypes, units, min/mean/max, NaN count) without plotting.",
    )
    p.add_argument(
        "--plot",
        type=str,
        choices=("map", "timeseries"),
        default="map",
        help="Plot mode: 'map' (2D spatial slice) or 'timeseries' (hourly receptor series; default: map).",
    )
    p.add_argument(
        "--species",
        "--var",
        dest="var",
        type=str,
        default=None,
        help="Species, diagnostic, or raw .npz key (e.g. O3, PM25_TOT, NO, ddep:O3; comma-separated for timeseries).",
    )
    p.add_argument(
        "--hour",
        type=str,
        default=None,
        help="Hour selector for map mode: integer hour index, 'mean', or 'total' (default: 0 for forward, total for adjoint).",
    )
    p.add_argument(
        "--layer",
        type=int,
        default=0,
        help="Vertical layer index 0..nz-1 (default: 0 = surface).",
    )
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Optional bundle directory (or grid.npz) for lat/lon, CRS, and timestamps.",
    )
    p.add_argument(
        "--units",
        type=str,
        choices=("ppb", "ppm"),
        default="ppb",
        help="Gas concentration display units (default: ppb).",
    )
    p.add_argument("--iy", type=int, default=None, help="Receptor row index for --plot timeseries.")
    p.add_argument("--ix", type=int, default=None, help="Receptor column index for --plot timeseries.")
    p.add_argument("--lat", type=float, default=None, help="Receptor latitude [deg N] (nearest cell, requires grid.npz).")
    p.add_argument("--lon", type=float, default=None, help="Receptor longitude [deg E] (nearest cell, requires grid.npz).")
    p.add_argument("--radius", type=int, default=0, help="Square half-width around receptor cell (default: 0).")
    p.add_argument("--vmin", type=float, default=None, help="Optional colorbar minimum.")
    p.add_argument("--vmax", type=float, default=None, help="Optional colorbar maximum.")
    p.add_argument("--cmap", type=str, default=None, help="Optional Matplotlib colormap name (default: viridis or RdBu_r).")
    p.add_argument("--diverging", action="store_true", help="Force diverging 0-centered RdBu_r colorscale.")
    p.add_argument("--no-cartopy", action="store_true", help="Use plain Matplotlib pcolormesh even if cartopy is installed.")
    p.add_argument("--out", type=Path, default=None, help="Output PNG path (headless Agg backend).")
    p.add_argument("--show", action="store_true", help="Display interactive Matplotlib window (with hour slider if multi-hour).")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    if args.info:
        return inspect_target(args.target, bundle_dir=args.bundle_dir)

    if args.plot == "timeseries":
        res = plot_timeseries(
            args.target,
            var_spec=args.var,
            layer=args.layer,
            bundle_dir=args.bundle_dir,
            gas_units=args.units,
            iy=args.iy,
            ix=args.ix,
            radius=args.radius,
            req_lat=args.lat,
            req_lon=args.lon,
            out_path=args.out,
            show=args.show,
        )
    else:
        res = plot_spatial_map(
            args.target,
            var_spec=args.var,
            hour_spec=args.hour,
            layer=args.layer,
            bundle_dir=args.bundle_dir,
            gas_units=args.units,
            vmin=args.vmin,
            vmax=args.vmax,
            cmap=args.cmap,
            force_diverging=args.diverging,
            no_cartopy=args.no_cartopy,
            out_path=args.out,
            show=args.show,
        )
    if res.get("out_path"):
        print(f"Saved plot -> {res['out_path']}")
    return res


if __name__ == "__main__":
    main()
