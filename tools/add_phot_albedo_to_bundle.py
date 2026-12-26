#!/usr/bin/env python3
"""Add collapsed photolysis surface albedo weights to an existing CMAQ-JAX bundle.

Reads gridded land-use fractions from a CMAQ ``LUFRAC_CRO`` (or ``GRIDCRO2D``)
NetCDF file, collapses them to the 20 MODIS reference albedo categories from
``PHOT_OPTICS.dat`` (``sum_V FAC_ALBREF(V) * LUFRAC(V)``), and writes:

  1. A new grid archive beside ``<bundle_dir>/grid.npz`` (default:
     ``<bundle_dir>/grid_with_albedo.npz``) containing all original keys plus
     ``phot_alb_ref`` ``(20, ny, nx)`` ``float64`` and ``phot_alb_scheme``.
  2. A new manifest beside ``<bundle_dir>/BUNDLE_MANIFEST.txt`` (default:
     ``<bundle_dir>/BUNDLE_MANIFEST_with_albedo.txt``) when the original
     manifest exists.

The original ``grid.npz`` and ``BUNDLE_MANIFEST.txt`` are NEVER overwritten or
modified. Hourly ``hour_*.npz`` files are untouched.

Usage (YAML-only)::

    python tools/add_phot_albedo_to_bundle.py --config patch_albedo.yaml

YAML keys::

    bundle_dir: /path/to/bundle_12se1_48h_v3
    lufrac_cro: /path/to/LUFRAC_CRO_220701.nc
    grid_out_name: grid_with_albedo.npz           # optional, must differ from grid.npz
    manifest_out_name: BUNDLE_MANIFEST_with_albedo.txt  # optional
    scheme: null                                  # optional override (NLCD40|NLCD50|MODIS|USGS24)
    gridcro2d: null                               # optional GRIDCRO2D for DLUSE/LWMASK metadata
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import netCDF4
import numpy as np

from cmaq_jax.config import load_config_file
from cmaq_jax.io_cmaq import _read_lufrac_from_ds, _read_nc_var
from cmaq_jax.phot_data import collapse_lufrac_to_albedo_ref, load_optics_data


def _update_manifest_text(
    orig_text: str,
    *,
    lufrac_path: Path,
    grid_out_name: str,
    scheme: str,
    shape: tuple[int, int, int],
) -> str:
    """Insert/update photolysis surface albedo lines in a copy of BUNDLE_MANIFEST.txt."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = orig_text.splitlines()
    out_lines: list[str] = []
    updated_phot = False
    for line in lines:
        if line.strip().startswith("Inline photolysis") and "phot_alb_scheme=" not in line:
            if line.rstrip().endswith(")"):
                line = line.rstrip()[:-1] + f", phot_alb_scheme={scheme})"
            else:
                line = f"{line} (phot_alb_scheme={scheme})"
            updated_phot = True
        out_lines.append(line)

    out_lines.extend(
        [
            "",
            "[Photolysis Surface Albedo Patch]",
            f"  Patched UTC          : {now_utc}",
            f"  Grid file            : {grid_out_name} (original grid.npz untouched)",
            f"  LUFRAC_CRO source    : {lufrac_path}",
            f"  Land-use scheme      : {scheme}",
            f"  phot_alb_ref shape   : {shape} (float64)",
        ]
    )
    if not updated_phot:
        out_lines.append(f"  Inline photolysis    : phot_alb_scheme={scheme}")
    return "\n".join(out_lines) + "\n"


def add_phot_albedo_to_bundle(
    bundle_dir: str | Path,
    lufrac_cro: str | Path,
    *,
    grid_out_name: str = "grid_with_albedo.npz",
    manifest_out_name: str = "BUNDLE_MANIFEST_with_albedo.txt",
    scheme: str | None = None,
    gridcro2d: str | Path | None = None,
) -> dict[str, object]:
    """Write a new ``grid.npz`` + manifest beside the originals with ``phot_alb_ref``.

    Refuses to overwrite ``grid.npz`` or ``BUNDLE_MANIFEST.txt``.
    """
    bdir = Path(bundle_dir)
    orig_grid = bdir / "grid.npz"
    if not orig_grid.is_file():
        raise FileNotFoundError(f"Original grid.npz not found: {orig_grid}")

    out_grid = bdir / grid_out_name
    if out_grid.resolve() == orig_grid.resolve():
        raise ValueError(
            f"Refusing to overwrite original {orig_grid}; choose a different grid_out_name."
        )
    if out_grid.parent.resolve() != orig_grid.parent.resolve():
        raise ValueError(
            f"grid_out_name must be a filename beside {orig_grid}, got {grid_out_name!r}."
        )

    orig_manifest = bdir / "BUNDLE_MANIFEST.txt"
    out_manifest = bdir / manifest_out_name
    if out_manifest.resolve() == orig_manifest.resolve():
        raise ValueError(
            f"Refusing to overwrite original {orig_manifest}; choose a different manifest_out_name."
        )
    if out_manifest.parent.resolve() != orig_manifest.parent.resolve():
        raise ValueError(
            f"manifest_out_name must be a filename beside {orig_manifest}, got {manifest_out_name!r}."
        )

    lu_path = Path(lufrac_cro)
    if not lu_path.is_file():
        raise FileNotFoundError(f"LUFRAC_CRO file not found: {lu_path}")

    with np.load(orig_grid) as data:
        payload = {k: np.asarray(data[k]) for k in data.files}

    if "lat" in payload:
        ny, nx = int(payload["lat"].shape[0]), int(payload["lat"].shape[1])
    elif "seawater" in payload:
        ny, nx = int(payload["seawater"].shape[0]), int(payload["seawater"].shape[1])
    elif "msfd2" in payload:
        ny, nx = int(payload["msfd2"].shape[0]) - 1, int(payload["msfd2"].shape[1]) - 1
    else:
        raise ValueError(f"Cannot infer (ny, nx) horizontal grid shape from {orig_grid}.")

    dluse_desc = ""
    lwmask_2d = None
    if gridcro2d is not None:
        gcro_path = Path(gridcro2d)
        with netCDF4.Dataset(gcro_path, "r") as ds_gcro:
            if "DLUSE" in ds_gcro.variables:
                dluse_desc = str(getattr(ds_gcro.variables["DLUSE"], "var_desc", "") or "")
            if "LWMASK" in ds_gcro.variables:
                lwmask_2d = _read_nc_var(ds_gcro, "LWMASK", t_idx=0)[0]

    with netCDF4.Dataset(lu_path, "r") as ds_lu:
        lufrac_3d = _read_lufrac_from_ds(ds_lu, ny=ny, nx=nx)
        filedesc = str(getattr(ds_lu, "FILEDESC", "") or "")
        if not dluse_desc and "DLUSE" in ds_lu.variables:
            dluse_desc = str(getattr(ds_lu.variables["DLUSE"], "var_desc", "") or "")

    if lufrac_3d is None:
        raise ValueError(f"No LUFRAC variable found in {lu_path}.")

    optics = load_optics_data()
    phot_alb_ref, resolved_scheme = collapse_lufrac_to_albedo_ref(
        lufrac_3d,
        optics,
        scheme=scheme,
        filedesc=filedesc,
        dluse_desc=dluse_desc,
        lwmask=lwmask_2d,
    )

    payload["phot_alb_ref"] = np.asarray(phot_alb_ref, dtype=np.float64)
    payload["phot_alb_scheme"] = np.asarray(str(resolved_scheme))

    # Atomic write beside original grid.npz (never touching original)
    tmp_grid = out_grid.with_name(out_grid.name + ".tmp.npz")
    np.savez(tmp_grid, **payload)
    tmp_grid.replace(out_grid)

    manifest_written: Path | None = None
    if orig_manifest.is_file():
        updated_text = _update_manifest_text(
            orig_manifest.read_text(encoding="utf-8"),
            lufrac_path=lu_path,
            grid_out_name=grid_out_name,
            scheme=resolved_scheme,
            shape=tuple(int(s) for s in phot_alb_ref.shape),
        )
        tmp_manifest = out_manifest.with_name(out_manifest.name + ".tmp")
        tmp_manifest.write_text(updated_text, encoding="utf-8")
        tmp_manifest.replace(out_manifest)
        manifest_written = out_manifest

    return {
        "orig_grid": str(orig_grid),
        "out_grid": str(out_grid),
        "out_manifest": str(manifest_written) if manifest_written is not None else None,
        "scheme": resolved_scheme,
        "shape": list(phot_alb_ref.shape),
        "sum_min": float(np.min(np.sum(phot_alb_ref, axis=0))),
        "sum_max": float(np.max(np.sum(phot_alb_ref, axis=0))),
    }


def main(argv: Sequence[str] | None = None) -> dict[str, object]:
    p = argparse.ArgumentParser(
        description="Add collapsed photolysis surface albedo weights to an existing bundle (YAML-only)."
    )
    p.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML/JSON config with bundle_dir, lufrac_cro, and optional grid_out_name/manifest_out_name/scheme/gridcro2d.",
    )
    args = p.parse_args(argv)
    cfg = load_config_file(args.config)
    allowed = {
        "bundle_dir",
        "lufrac_cro",
        "grid_out_name",
        "manifest_out_name",
        "scheme",
        "gridcro2d",
    }
    unknown = sorted(set(cfg.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {args.config}: {unknown}; allowed: {sorted(allowed)}")
    if "bundle_dir" not in cfg or "lufrac_cro" not in cfg:
        raise ValueError(f"Config {args.config} must specify both 'bundle_dir' and 'lufrac_cro'.")

    res = add_phot_albedo_to_bundle(
        bundle_dir=cfg["bundle_dir"],
        lufrac_cro=cfg["lufrac_cro"],
        grid_out_name=str(cfg.get("grid_out_name", "grid_with_albedo.npz")),
        manifest_out_name=str(cfg.get("manifest_out_name", "BUNDLE_MANIFEST_with_albedo.txt")),
        scheme=cfg.get("scheme"),
        gridcro2d=cfg.get("gridcro2d"),
    )
    print(
        f"Wrote {res['out_grid']} (scheme={res['scheme']}, shape={res['shape']}, "
        f"weight_sum=[{res['sum_min']:.4f}, {res['sum_max']:.4f}])",
        flush=True,
    )
    if res["out_manifest"]:
        print(f"Wrote {res['out_manifest']} (originals untouched)", flush=True)
    return res


if __name__ == "__main__":
    main()
