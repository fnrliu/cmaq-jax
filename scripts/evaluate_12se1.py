#!/usr/bin/env python3
"""Comprehensive 48-hour CMAQ-JAX vs. Official EPA CMAQ v6.0 ``12SE1`` evaluator.

Compares CMAQ-JAX hourly outputs (``aconc_aelmo_hour_*.npz`` and optional
``restart_hour_*.npz`` checkpoints) against official EPA CMAQ v6.0 ``12SE1``
NetCDF outputs:
  1. Surface hourly gas mixing ratios (``CCTM_ACONC_*``) ``[ppbV]``
  2. Surface hourly PM2.5 / PM10 diagnostics (``CCTM_ELMO1_DEFAULT_*``) ``[ug m^-3]``
  3. Hourly & 48h-accumulated wet deposition (``CCTM_WETDEP1_*``) ``[kg ha^-1]``
  4. Hourly & 48h-accumulated dry deposition (``CCTM_DRYDEP_*``) ``[kg ha^-1]``
  5. 3D 35-layer vertical profiles at Day 1 / Day 2 end (``CCTM_CGRID_*`` vs.
     ``restart_hour_0024.npz`` / ``restart_hour_0048.npz``)
  6. Optional before-vs.-after delta table against a previous baseline
     ``surface_48h.npz`` (e.g. ``data/eval_48h/surface_48h.npz``).

Example usage::

    python scripts/evaluate_12se1.py \\
        --jax-dir /path/to/bench_48h_forward \\
        --ref-dir data/12se1_ref_output/CMAQv6.0_2022_12SE1_Benchmark_2day/output_CCTM_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq \\
        --bundle-dir data/bundle_12se1_48h \\
        --baseline-npz data/eval_48h/surface_48h.npz \\
        --output-dir outputs/eval_48h_full
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import format_cmaq_jax_banner, parse_yaml_only_config, save_resolved_config
from cmaq_jax.io_cmaq import load_bundle_mech_name, load_init_state_bundle, parse_species_mw_nml
from cmaq_jax.mechanisms import (
    DEFAULT_MECHANISM,
    SUPPORTED_MECHANISMS,
    get_mechanism_spec,
    normalize_mechanism_name,
)

_MWAIR_G_MOL: float = 28.9628
# Note on CMAQ WETDEP1 HPLUS units: aqchem.F (HPWDEP) -> aq_map.F (REMOVAC) ->
# rescld.F / convcld_acm.F -> cldproc_acm.F writes HPLUS numerically in
# [mm mol L^-1] (= [mol m^-2]) without converting by MW_H * M2PHA_OVER_GPKG,
# even though opwdep.F stamps the NetCDF metadata attribute 'kg ha-1'.
# CMAQ-JAX cldproc.py outputs hp_wdep in the exact same raw [mm mol L^-1] unit.
_UG_M2_TO_KG_HA: float = 1.0e-5  # 1 ug m^-2 = 1e-9 kg m^-2 * 1e4 m^2 ha^-1

_SURFACE_GAS_SPECIES: tuple[str, ...] = (
    "O3", "NO2", "NO", "SO2", "CO", "HNO3", "HCL", "ISOP", "ISO", "FORM", "HCHO", "H2O2", "PAN", "ALD2", "ACD", "TOL", "ETH", "N2O5",
)
_SURFACE_NR_SPECIES: tuple[str, ...] = ("NH3", "HCL")

# (display_name, jax_aelmo_key, epa_elmo1_key_candidates)
_SURFACE_ELMO_SPECIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("PM25_TOT", "aelmo_PM25_TOT", ("PM25", "PM25_TOT")),
    ("PM25_SO4", "aelmo_PM25_SO4", ("PM25_SO4",)),
    ("PM25_NO3", "aelmo_PM25_NO3", ("PM25_NO3",)),
    ("PM25_NH4", "aelmo_PM25_NH4", ("PM25_NH4",)),
    ("PM25_OM", "aelmo_PM25_OM", ("PM25_OA", "PM25_OM")),
    ("PM25_EC", "aelmo_PM25_EC", ("PM25_EC",)),
    ("PM25_NA", "aelmo_PM25_NA", ("PM25_NA",)),
    ("PM25_CL", "aelmo_PM25_CL", ("PM25_CL",)),
    ("PM25_SOIL", "aelmo_PM25_SOIL", ("PM25_SOIL", "PM25_RCSOIL")),
    ("PM10_TOT", "aelmo_PM10_TOT", ("PM10", "PM10_TOT")),
)

_WETDEP_GAS_SPECIES: tuple[str, ...] = ("SO2", "HNO3", "HCL", "H2O2", "O3", "FORM", "HCHO")
_WETDEP_NR_SPECIES: tuple[str, ...] = ("NH3", "HCL")
_WETDEP_AERO_SPECIES: tuple[tuple[str, str, int], ...] = (
    ("ASO4J", "ASO4", 1),
    ("ANO3J", "ANO3", 1),
    ("ANH4J", "ANH4", 1),
    ("ACLJ", "ACL", 1),
    ("ANAJ", "ANA", 1),
)
_DRYDEP_GAS_SPECIES: tuple[str, ...] = (
    "O3", "NO2", "SO2", "HNO3", "HCL", "H2O2", "FORM", "HCHO", "ALD2", "ACD",
)
_DRYDEP_NR_SPECIES: tuple[str, ...] = ("NH3", "HCL")
_DRYDEP_AERO_SPECIES: tuple[tuple[str, str, int], ...] = (
    ("ASO4J", "ASO4", 1),
    ("ANO3J", "ANO3", 1),
    ("ANH4J", "ANH4", 1),
)
_ALOFT_GAS_SPECIES: tuple[str, ...] = ("O3", "NO2", "NO", "SO2", "HNO3", "HCL", "CO", "ISOP", "ISO")
_ALOFT_NR_SPECIES: tuple[str, ...] = ("NH3", "HCL")
_ALOFT_AERO_SPECIES: tuple[tuple[str, str, int], ...] = (
    ("ASO4J", "ASO4", 1),
    ("ANO3J", "ANO3", 1),
    ("ANH4J", "ANH4", 1),
    ("ANAJ", "ANA", 1),
    ("ACLJ", "ACL", 1),
)


def compute_error_metrics(mod: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Compute NMB [%], NME [%], MB, RMSE, R^2, and mean values for paired arrays.

    Args:
        mod: CMAQ-JAX array of arbitrary shape (same shape as ``ref``).
        ref: Official EPA CMAQ reference array of the same shape/units.

    Returns:
        Dictionary with ``mean_ref``, ``mean_jax``, ``mb``, ``rmse``,
        ``nmb_pct``, ``nme_pct``, ``r2``, and ``max_abs_diff``.
    """
    m = np.asarray(mod, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    finite = np.isfinite(m) & np.isfinite(r)
    m = m[finite]
    r = r[finite]
    if m.size == 0:
        return {
            "mean_ref": float("nan"),
            "mean_jax": float("nan"),
            "mb": float("nan"),
            "rmse": float("nan"),
            "nmb_pct": float("nan"),
            "nme_pct": float("nan"),
            "r2": float("nan"),
            "p95_abs_diff": float("nan"),
            "p99_abs_diff": float("nan"),
            "max_abs_diff": float("nan"),
        }
    diff = m - r
    abs_diff = np.abs(diff)
    ref_sum = float(np.sum(r))
    denom = ref_sum if abs(ref_sum) > 1.0e-30 else float("nan")
    nmb = 100.0 * float(np.sum(diff)) / denom if np.isfinite(denom) else float("nan")
    nme = 100.0 * float(np.sum(abs_diff)) / abs(denom) if np.isfinite(denom) else float("nan")
    if np.std(m) > 1.0e-30 and np.std(r) > 1.0e-30:
        r2 = float(np.corrcoef(m, r)[0, 1] ** 2)
    else:
        r2 = float("nan")
    return {
        "mean_ref": float(np.mean(r)),
        "mean_jax": float(np.mean(m)),
        "mb": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "nmb_pct": nmb,
        "nme_pct": nme,
        "r2": r2,
        "p95_abs_diff": float(np.percentile(abs_diff, 95.0)),
        "p99_abs_diff": float(np.percentile(abs_diff, 99.0)),
        "max_abs_diff": float(np.max(abs_diff)),
    }


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _collect_ref_provenance(
    *,
    aconc_files: Sequence[Path],
    elmo_files: Sequence[Path],
    wetdep_files: Sequence[Path],
    drydep_files: Sequence[Path],
    cgrid_files: Sequence[Path],
    ref_solver: str | None,
    ref_sync_step: str | None,
) -> dict[str, object]:
    """Record EPA CMAQ reference metadata, solver/sync-step labels, and file checksums."""
    import netCDF4

    all_files: list[Path] = []
    seen: set[Path] = set()
    for grp in (aconc_files, elmo_files, wetdep_files, drydep_files, cgrid_files):
        for p in grp:
            if p not in seen and p.is_file():
                seen.add(p)
                all_files.append(p)

    file_checksums: dict[str, dict[str, object]] = {}
    for p in all_files:
        file_checksums[p.name] = {
            "sha256": _sha256_file(p),
            "size_bytes": int(p.stat().st_size),
        }

    nc_attrs: dict[str, object] = {}
    if aconc_files and aconc_files[0].is_file():
        with netCDF4.Dataset(aconc_files[0], "r") as ds:
            for attr in (
                "EXEC_ID", "UPNAM", "SDATE", "STIME", "TSTEP",
                "NCOLS", "NROWS", "NLAYS", "GDTYP", "XCELL", "YCELL", "FILEDESC",
            ):
                if attr in ds.ncattrs():
                    val = ds.getncattr(attr)
                    if isinstance(val, (np.generic,)):
                        val = val.item()
                    elif isinstance(val, str):
                        val = val.strip()[:240]
                    nc_attrs[attr] = val

    return {
        "ref_solver": ref_solver,
        "ref_sync_step": ref_sync_step,
        "aconc_global_attrs": nc_attrs,
        "files": file_checksums,
    }


def _find_daily_ref_files(ref_dir: Path, prefix: str, dates: Sequence[str]) -> list[Path]:
    found: list[Path] = []
    for d_str in dates:
        ymd = datetime.strptime(d_str.strip(), "%Y-%m-%d").strftime("%Y%m%d")
        matches = sorted(ref_dir.glob(f"{prefix}*{ymd}.nc*"))
        if matches:
            found.append(matches[0])
    return found


def _parse_hour_files(jax_dir: Path) -> tuple[list[Path], list[int]]:
    """Parse and sort ``aconc_aelmo_hour_<H>.npz`` files by explicit integer hour index."""
    raw_files = list(Path(jax_dir).glob("aconc_aelmo_hour_*.npz"))
    if not raw_files:
        raise FileNotFoundError(f"No aconc_aelmo_hour_*.npz files found in {jax_dir}")
    indexed: dict[int, Path] = {}
    for fp in raw_files:
        m = re.fullmatch(r"aconc_aelmo_hour_(\d+)\.npz", fp.name)
        if m is None:
            raise ValueError(
                f"Invalid hourly output filename {fp.name!r} in {jax_dir}: "
                "expected 'aconc_aelmo_hour_<digits>.npz'."
            )
        h_idx = int(m.group(1))
        if h_idx in indexed:
            raise ValueError(
                f"Duplicate hour index {h_idx} in {jax_dir}: {indexed[h_idx].name!r} and {fp.name!r}."
            )
        indexed[h_idx] = fp
    sorted_hours = sorted(indexed)
    return [indexed[h] for h in sorted_hours], sorted_hours


def _pack_hourly_surface(arr: np.ndarray, hour_indices: Sequence[int]) -> np.ndarray:
    """Pack ``(H, ny, nx)`` hourly fields into ``(max(hour_indices)+1, ny, nx)`` float32 with NaN fill."""
    arr32 = np.asarray(arr, dtype=np.float32)
    n_slots = (max(hour_indices) + 1) if hour_indices else 0
    out = np.full((n_slots, arr32.shape[1], arr32.shape[2]), np.nan, dtype=np.float32)
    if hour_indices:
        idx = np.asarray(hour_indices[: arr32.shape[0]], dtype=np.int64)
        out[idx] = arr32
    return out


def _concat_ref_var(
    paths: Sequence[Path],
    var_candidates: Sequence[str],
    hour_indices: int | Sequence[int],
    *,
    layer: int | None = 0,
) -> tuple[str | None, np.ndarray | None]:
    """Read and concatenate a variable across daily EPA IOAPI NetCDF files at ``hour_indices``."""
    import netCDF4

    idx = list(range(hour_indices)) if isinstance(hour_indices, int) else [int(h) for h in hour_indices]
    chunks: list[np.ndarray] = []
    chosen: str | None = None
    for p in paths:
        with netCDF4.Dataset(p, "r") as ds:
            if chosen is None:
                chosen = next((k for k in var_candidates if k in ds.variables), None)
                if chosen is None:
                    return None, None
            elif chosen not in ds.variables:
                return None, None
            raw = np.asarray(ds.variables[chosen][:], dtype=np.float64)
            if layer is not None:
                raw = raw[:, layer]
            chunks.append(raw)
    if not chunks:
        return None, None
    combined = np.concatenate(chunks, axis=0)
    if idx and (min(idx) < 0 or max(idx) >= combined.shape[0]):
        raise IndexError(
            f"Requested hour indices {idx} out of range for EPA reference variable {chosen!r} "
            f"with {combined.shape[0]} available hour(s)."
        )
    out = combined[idx]
    return chosen, out


def _load_surface_rho1(
    bundle_dir: Path | None, hour_indices: int | Sequence[int], ny: int, nx: int
) -> tuple[np.ndarray, str]:
    """Load hourly layer-1 air density ``(H, ny, nx)`` ``[kg m^-3]`` from bundle, or fallback ``1.18``."""
    idx = list(range(hour_indices)) if isinstance(hour_indices, int) else [int(h) for h in hour_indices]
    n_hours = len(idx)
    if bundle_dir is None:
        print(
            "WARNING: --bundle-dir was not provided; falling back to constant layer-1 air density "
            "rho1=1.18 kg/m^3 for gas DRYDEP [ppmV*m -> kg/ha] conversion (may bias summer DRYDEP "
            "by ~4-5%). Pass --bundle-dir <unpacked_bundle_dir> for exact airdens[0]."
        )
        return np.full((n_hours, ny, nx), 1.18, dtype=np.float64), "constant_fallback_1.18"
    hourly_dir = Path(bundle_dir) / "hourly"
    out: list[np.ndarray] = []
    n_fallback = 0
    for h in idx:
        hp = hourly_dir / f"hour_{h:04d}.npz"
        if not hp.is_file():
            out.append(np.full((ny, nx), 1.18, dtype=np.float64))
            n_fallback += 1
            continue
        with np.load(hp) as d:
            if "airdens" in d:
                out.append(np.asarray(d["airdens"][0], dtype=np.float64))
            else:
                out.append(np.full((ny, nx), 1.18, dtype=np.float64))
                n_fallback += 1
    if n_fallback > 0:
        print(
            f"WARNING: --bundle-dir '{bundle_dir}' was missing 'airdens' for {n_fallback}/{n_hours} "
            f"hours under '{hourly_dir}'; fell back to constant rho1=1.18 kg/m^3 for gas DRYDEP "
            f"conversion. Verify that '{hourly_dir}/hour_{idx[0]:04d}.npz' exists."
        )
        source = (
            "constant_fallback_1.18"
            if n_fallback == n_hours
            else f"partial_bundle_airdens_fallback_{n_fallback}_of_{n_hours}"
        )
    else:
        source = "bundle_airdens"
    return np.stack(out, axis=0), source


def _format_table(title: str, rows: list[tuple[str, dict[str, float]]], unit: str) -> str:
    lines = [
        f"\n### {title} ({unit})",
        f"{'Species':<14s} | {'Mean Ref':>9s} | {'Mean JAX':>9s} | {'NMB [%]':>8s} | {'NME [%]':>8s} | {'RMSE':>9s} | {'P99':>9s} | {'R2':>6s}",
        "-" * 91,
    ]
    for name, m in rows:
        lines.append(
            f"{name:<14s} | {m['mean_ref']:9.4g} | {m['mean_jax']:9.4g} | "
            f"{m['nmb_pct']:+8.2f} | {m['nme_pct']:8.2f} | {m['rmse']:9.4g} | {m['p99_abs_diff']:9.4g} | {m['r2']:6.3f}"
        )
    return "\n".join(lines)


def _save_diagnostic_plots(
    out_dir: Path,
    *,
    hours: np.ndarray,
    jax_o3: np.ndarray | None,
    ref_o3: np.ndarray | None,
    jax_pm25: np.ndarray | None,
    ref_pm25: np.ndarray | None,
    jax_so2: np.ndarray | None,
    ref_so2: np.ndarray | None,
    jax_no2: np.ndarray | None,
    ref_no2: np.ndarray | None,
    cgrid_profiles: dict[str, tuple[np.ndarray, np.ndarray]],
) -> list[str]:
    """Write diurnal timeseries, spatial bias maps, and vertical profile PNGs."""
    import os

    # Override an inherited notebook backend (Colab/Jupyter export MPLBACKEND=module://matplotlib_inline...),
    # which this environment cannot import; matplotlib reads MPLBACKEND at import time.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: list[str] = []

    # 1. Diurnal mean timeseries (O3, NO2, SO2, PM2.5)
    panels = [
        ("Surface O3 [ppbV]", jax_o3, ref_o3),
        ("Surface NO2 [ppbV]", jax_no2, ref_no2),
        ("Surface SO2 [ppbV]", jax_so2, ref_so2),
        ("Surface PM2.5 [ug/m3]", jax_pm25, ref_pm25),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (label, jm, rm) in zip(axes.ravel(), panels):
        if jm is not None:
            ax.plot(hours, np.mean(jm, axis=(1, 2)), "-o", ms=3, label="CMAQ-JAX")
        if rm is not None:
            ax.plot(hours[: len(rm)], np.mean(rm, axis=(1, 2)), "--k", lw=1.6, label="EPA CMAQ v6.0")
        if jm is not None and rm is not None:
            m = compute_error_metrics(jm[: len(rm)], rm)
            ax.set_title(f"{label} | NMB={m['nmb_pct']:+.1f}%, NME={m['nme_pct']:.1f}%, R2={m['r2']:.3f}")
        else:
            ax.set_title(label)
        ax.set_xlabel("Simulation Hour [UTC]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    ts_path = out_dir / "eval_timeseries.png"
    plt.savefig(ts_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(str(ts_path))

    # 2. Time-mean spatial bias maps for O3 and PM2.5
    if jax_o3 is not None and ref_o3 is not None and jax_pm25 is not None and ref_pm25 is not None:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
        for row_i, (title, jm, rm, cmap) in enumerate(
            [
                ("Mean O3 [ppbV]", jax_o3[: len(ref_o3)], ref_o3, "viridis"),
                ("Mean PM2.5 [ug/m3]", jax_pm25[: len(ref_pm25)], ref_pm25, "magma"),
            ]
        ):
            j_mean = np.mean(jm, axis=0)
            r_mean = np.mean(rm, axis=0)
            bias = j_mean - r_mean
            vmax = float(np.percentile(np.concatenate([j_mean.ravel(), r_mean.ravel()]), 99.0))
            bmax = float(np.percentile(np.abs(bias), 99.0)) or 1e-6

            im0 = axes[row_i, 0].imshow(r_mean, origin="lower", cmap=cmap, vmin=0.0, vmax=vmax)
            axes[row_i, 0].set_title(f"EPA CMAQ: {title}")
            plt.colorbar(im0, ax=axes[row_i, 0], shrink=0.82)

            im1 = axes[row_i, 1].imshow(j_mean, origin="lower", cmap=cmap, vmin=0.0, vmax=vmax)
            axes[row_i, 1].set_title(f"CMAQ-JAX: {title}")
            plt.colorbar(im1, ax=axes[row_i, 1], shrink=0.82)

            im2 = axes[row_i, 2].imshow(bias, origin="lower", cmap="RdBu_r", vmin=-bmax, vmax=bmax)
            axes[row_i, 2].set_title(f"Bias (JAX - EPA): {title}")
            plt.colorbar(im2, ax=axes[row_i, 2], shrink=0.82)

        plt.tight_layout()
        map_path = out_dir / "eval_spatial_maps.png"
        plt.savefig(map_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(map_path))

    # 3. 35-layer vertical profiles (if restart checkpoint + CGRID available)
    if cgrid_profiles:
        n_prof = len(cgrid_profiles)
        ncols = min(4, n_prof)
        nrows = (n_prof + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 4.2 * nrows), sharey=True)
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (label, (j_prof, r_prof)) in zip(axes_flat, cgrid_profiles.items()):
            lays = np.arange(1, len(j_prof) + 1)
            ax.plot(r_prof, lays, "--k", lw=1.6, label="EPA CMAQ")
            ax.plot(j_prof, lays, "-o", ms=2.5, label="CMAQ-JAX")
            ax.set_title(label, fontsize=9)
            ax.set_xlabel("Domain Mean")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        for ax in axes_flat[n_prof:]:
            ax.axis("off")
        axes_flat[0].set_ylabel("Model Layer (1 = Surface)")
        plt.tight_layout()
        vp_path = out_dir / "eval_vertical_profiles.png"
        plt.savefig(vp_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(vp_path))

    return saved


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate CMAQ-JAX hourly outputs against official EPA CMAQ v6.0 12SE1 NetCDFs."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML or JSON configuration file (CLI flags override config values).",
    )
    p.add_argument("--jax-dir", type=Path, default=None, help="Directory with aconc_aelmo_hour_*.npz and optional restart_hour_*.npz.")
    p.add_argument("--ref-dir", type=Path, default=None, help="Directory with official EPA CCTM_ACONC/ELMO1/WETDEP1/DRYDEP/CGRID NetCDFs.")
    p.add_argument("--output-dir", type=Path, default=None, help="Directory for eval_summary.json and diagnostic PNGs.")
    p.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Required preprocessed bundle dir (for exact layer-1 airdens in DRYDEP unit conversion).",
    )
    p.add_argument(
        "--allow-constant-rho1",
        action="store_true",
        help="Explicitly allow omitting --bundle-dir and falling back to constant rho1=1.18 kg/m^3 for gas DRYDEP.",
    )
    p.add_argument(
        "--ref-solver",
        type=str,
        default=None,
        help="Optional EPA CMAQ reference gas solver label recorded in eval_summary.json (e.g. 'ebi' or 'ros3').",
    )
    p.add_argument(
        "--ref-sync-step",
        type=str,
        default=None,
        help="Optional EPA CMAQ reference sync-step setting recorded in eval_summary.json (e.g. 'advstep' or '300s').",
    )
    p.add_argument(
        "--mech",
        type=str,
        default=None,
        choices=SUPPORTED_MECHANISMS,
        help=f"Chemical mechanism (auto-detected from bundle grid.npz if omitted; default fallback: {DEFAULT_MECHANISM}).",
    )
    p.add_argument("--baseline-npz", type=Path, default=None, help="Optional previous surface_48h.npz for before-vs.-after delta comparison.")
    p.add_argument("--dates", type=str, default="2022-07-01,2022-07-02", help="Comma-separated YYYY-MM-DD dates matching EPA ref files.")
    p.add_argument("--no-plots", action="store_true", help="Skip generating matplotlib PNG figures.")
    return p


def main(argv: Sequence[str] | str | Path | None = None) -> dict[str, object]:
    args = parse_yaml_only_config(
        build_arg_parser(),
        argv,
        section="evaluate",
        required_fields=("jax_dir", "ref_dir", "output_dir"),
        description="Evaluate CMAQ-JAX hourly outputs against EPA CMAQ NetCDFs (YAML config driven).",
        template_hint="configs/12se1_cmaq_v6.0_benchmark_parity.yaml",
    )
    if args.bundle_dir is None and not args.allow_constant_rho1:
        raise ValueError(
            "evaluate_12se1.py requires 'bundle_dir' for exact layer-1 air density in gas DRYDEP "
            "unit conversion (omitting it uses rho1=1.18 kg/m^3, ~5.6% higher than July SE US "
            "surface air density, biasing gas DRYDEP by ~5-6% and up to +10% NMB for NH3). "
            "Pass bundle_dir, or set allow_constant_rho1: true to explicitly opt in to the fallback."
        )
    if args.ref_solver is None or args.ref_sync_step is None:
        missing_ref_meta = [
            k
            for k, v in (("ref_solver", args.ref_solver), ("ref_sync_step", args.ref_sync_step))
            if v is None
        ]
        print(
            f"WARNING: {', '.join(missing_ref_meta)} not set; recording null in eval_summary.json "
            "ref_provenance. Set ref_solver (e.g. 'ebi'/'ros3') and ref_sync_step (e.g. 'advstep'/'300s') "
            "for reproducible CMAQ comparisons.",
            flush=True,
        )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(out_dir, section="evaluate", args=args)
    dates = [d.strip() for d in args.dates.split(",") if d.strip()]

    hour_files, hour_indices = _parse_hour_files(Path(args.jax_dir))
    n_hours = len(hour_files)
    bundle_mech = load_bundle_mech_name(args.bundle_dir) if args.bundle_dir is not None else None
    if args.mech is not None and bundle_mech is not None:
        if normalize_mechanism_name(args.mech) != normalize_mechanism_name(bundle_mech):
            raise ValueError(
                f"Mechanism mismatch: requested --mech={args.mech!r} but bundle "
                f"{args.bundle_dir} was preprocessed for {bundle_mech!r}."
            )
    resolved_mech_name = args.mech or bundle_mech or DEFAULT_MECHANISM
    mech_spec = get_mechanism_spec(resolved_mech_name)

    model = CB6r5Model.from_mechanism(mech_spec.name)
    aero_map = build_aero_mech_map(model.mech, mech_name=mech_spec.name)
    aero_table = aero_map.aero_table
    aero_idx = aero_table.species_index
    default_nr_names = tuple(str(s).upper() for s in aero_map.nr_names)
    default_nr_map = {s: i for i, s in enumerate(default_nr_names)}

    species_mw: dict[str, float] = {}
    species_mw.update(parse_species_mw_nml(mech_spec.gc_nml_path))
    species_mw.update(parse_species_mw_nml(mech_spec.nr_nml_path))

    # Stack surface gas ACONC, NR ACONC, AELMO, DRYDEP, and WETDEP from CMAQ-JAX hourly .npz files
    gas_sfc: dict[str, list[np.ndarray]] = {s: [] for s in (*_SURFACE_GAS_SPECIES, *_SURFACE_NR_SPECIES)}
    elmo_sfc: dict[str, list[np.ndarray]] = {k: [] for _, k, _ in _SURFACE_ELMO_SPECIES}
    wdep_gas: dict[str, list[np.ndarray]] = {s: [] for s in (*_WETDEP_GAS_SPECIES, *_WETDEP_NR_SPECIES)}
    wdep_aero: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in _WETDEP_AERO_SPECIES}
    wdep_hplus: list[np.ndarray] = []
    ddep_gas_raw: dict[str, list[np.ndarray]] = {s: [] for s in (*_DRYDEP_GAS_SPECIES, *_DRYDEP_NR_SPECIES)}
    ddep_aero_raw: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in _DRYDEP_AERO_SPECIES}
    ddep_nh3_bidi_emis_raw: list[np.ndarray] = []
    ddep_nh3_bidi_emis_ag_raw: list[np.ndarray] = []
    ddep_nh3_bidi_emis_bio_raw: list[np.ndarray] = []

    non_finite_count = 0
    ny = nx = 0
    for hf in hour_files:
        with np.load(hf) as d:
            for k in d.files:
                arr_k = np.asarray(d[k])
                if np.issubdtype(arr_k.dtype, np.number):
                    non_finite_count += int(arr_k.size - np.count_nonzero(np.isfinite(arr_k)))

            spcs = [str(s).upper() for s in d["gas_species"]]
            spc_map = {s: i for i, s in enumerate(spcs)}
            nr_map = (
                {str(s).upper(): i for i, s in enumerate(d["nr_species"])}
                if "nr_species" in d
                else default_nr_map
            )
            ga = np.asarray(d["gas_aconc"], dtype=np.float64)
            ny, nx = int(ga.shape[1]), int(ga.shape[2])

            for s in _SURFACE_GAS_SPECIES:
                if s in spc_map:
                    gas_sfc[s].append(ga[0, :, :, spc_map[s]] * 1.0e3)  # [ppbV]
            if "nr_aconc" in d:
                nra = np.asarray(d["nr_aconc"], dtype=np.float64)
                for s in _SURFACE_NR_SPECIES:
                    if s in nr_map and s not in spc_map:
                        gas_sfc[s].append(nra[0, :, :, nr_map[s]] * 1.0e3)  # [ppbV]

            for _, akey, _ in _SURFACE_ELMO_SPECIES:
                if akey in d:
                    arr = np.asarray(d[akey], dtype=np.float64)
                    elmo_sfc[akey].append(arr[0] if arr.ndim == 3 else arr)

            if "wdep" in d:
                wd = np.asarray(d["wdep"], dtype=np.float64)
                for s in _WETDEP_GAS_SPECIES:
                    if s in spc_map:
                        wdep_gas[s].append(wd[:, :, spc_map[s]])
            if "nr_wdep" in d:
                nr_wd = np.asarray(d["nr_wdep"], dtype=np.float64)
                for s in _WETDEP_NR_SPECIES:
                    if s in nr_map and s not in spc_map:
                        wdep_gas[s].append(nr_wd[:, :, nr_map[s]])
            if "aero_wdep_mass" in d:
                awd = np.asarray(d["aero_wdep_mass"], dtype=np.float64)
                for lbl, bulk, mode in _WETDEP_AERO_SPECIES:
                    if bulk in aero_idx:
                        wdep_aero[lbl].append(awd[:, :, aero_idx[bulk], mode])
            if "hp_wdep" in d:
                # Raw [mm mol L^-1] matching EPA CCTM_WETDEP1 HPLUS (rescld.F / convcld_acm.F)
                wdep_hplus.append(np.asarray(d["hp_wdep"], dtype=np.float64))

            if "ddep" in d:
                dd = np.asarray(d["ddep"], dtype=np.float64)
                for s in _DRYDEP_GAS_SPECIES:
                    if s in spc_map:
                        ddep_gas_raw[s].append(dd[:, :, spc_map[s]])
            if "nr_ddep" in d:
                nr_dd = np.asarray(d["nr_ddep"], dtype=np.float64)
                for s in _DRYDEP_NR_SPECIES:
                    if s in nr_map and s not in spc_map:
                        ddep_gas_raw[s].append(nr_dd[:, :, nr_map[s]])
            if "aero_ddep_mass" in d:
                add = np.asarray(d["aero_ddep_mass"], dtype=np.float64)
                for lbl, bulk, mode in _DRYDEP_AERO_SPECIES:
                    if bulk in aero_idx:
                        ddep_aero_raw[lbl].append(add[:, :, aero_idx[bulk], mode] * _UG_M2_TO_KG_HA)
            if "nh3_bidi_emis" in d:
                ddep_nh3_bidi_emis_raw.append(np.asarray(d["nh3_bidi_emis"], dtype=np.float64))
            if "nh3_bidi_emis_ag" in d:
                ddep_nh3_bidi_emis_ag_raw.append(np.asarray(d["nh3_bidi_emis_ag"], dtype=np.float64))
            if "nh3_bidi_emis_bio" in d:
                ddep_nh3_bidi_emis_bio_raw.append(np.asarray(d["nh3_bidi_emis_bio"], dtype=np.float64))

    ref_dir = Path(args.ref_dir)
    aconc_files = _find_daily_ref_files(ref_dir, "CCTM_ACONC", dates)
    elmo_files = _find_daily_ref_files(ref_dir, "CCTM_ELMO1_DEFAULT", dates)
    wetdep_files = _find_daily_ref_files(ref_dir, "CCTM_WETDEP1", dates)
    drydep_files = _find_daily_ref_files(ref_dir, "CCTM_DRYDEP", dates)
    cgrid_files = _find_daily_ref_files(ref_dir, "CCTM_CGRID", dates)

    ref_provenance = _collect_ref_provenance(
        aconc_files=aconc_files,
        elmo_files=elmo_files,
        wetdep_files=wetdep_files,
        drydep_files=drydep_files,
        cgrid_files=cgrid_files,
        ref_solver=args.ref_solver,
        ref_sync_step=args.ref_sync_step,
    )

    jax_run_provenance: dict[str, object] = {"git_sha": None, "git_dirty": None}
    jax_run_summary_path = Path(args.jax_dir) / "run_summary.json"
    if jax_run_summary_path.is_file():
        try:
            jax_rs = json.loads(jax_run_summary_path.read_text(encoding="utf-8"))
            if isinstance(jax_rs, dict):
                for key in ("git_sha", "git_dirty", "precision", "rtol", "atol", "ros3_dt_min", "ros3_max_steps"):
                    if key in jax_rs:
                        jax_run_provenance[key] = jax_rs[key]
        except Exception:
            pass

    summary: dict[str, object] = {
        "mech": mech_spec.name,
        "jax_dir": str(args.jax_dir),
        "jax_run_provenance": jax_run_provenance,
        "ref_dir": str(ref_dir),
        "ref_provenance": ref_provenance,
        "bundle_dir": str(args.bundle_dir) if args.bundle_dir is not None else None,
        "drydep_rho1_source": None,
        "n_hours": n_hours,
        "hours": hour_indices,
        "grid_2d": [ny, nx],
        "non_finite_count": non_finite_count,
        "surface_gas_ppb": {},
        "surface_elmo_ugm3": {},
        "wetdep_kg_ha": {},
        "drydep_kg_ha": {},
        "aloft_cgrid": {},
    }

    export: dict[str, object] = {
        "hour_indices": np.asarray(hour_indices, dtype=np.int64),
        "mech": np.asarray(mech_spec.name),
    }

    # 1. Surface Gas ACONC (GC + NR e.g. NH3, CRACMM2 HCL)
    gas_rows: list[tuple[str, dict[str, float]]] = []
    plot_refs: dict[str, np.ndarray | None] = {"O3": None, "NO2": None, "SO2": None, "PM25": None}
    plot_jax: dict[str, np.ndarray | None] = {"O3": None, "NO2": None, "SO2": None, "PM25": None}
    for s in dict.fromkeys((*_SURFACE_GAS_SPECIES, *_SURFACE_NR_SPECIES)):
        if not gas_sfc[s]:
            continue
        jm = np.stack(gas_sfc[s], axis=0)
        export[f"gas_{s}"] = _pack_hourly_surface(jm * 1.0e-3, hour_indices)
        if s in plot_jax:
            plot_jax[s] = jm
        _, rm = _concat_ref_var(aconc_files, (s,), hour_indices, layer=0)
        if rm is not None:
            export[f"ref_gas_{s}"] = _pack_hourly_surface(rm, hour_indices)
            rm_ppb = rm * 1.0e3
            if s in plot_refs:
                plot_refs[s] = rm_ppb
            m = compute_error_metrics(jm[: len(rm_ppb)], rm_ppb)
            summary["surface_gas_ppb"][s] = m  # type: ignore[index]
            gas_rows.append((s, m))

    # 2. Surface PM2.5 / PM10 ELMO1
    elmo_rows: list[tuple[str, dict[str, float]]] = []
    for disp, akey, ref_cands in _SURFACE_ELMO_SPECIES:
        if not elmo_sfc[akey]:
            continue
        jm = np.stack(elmo_sfc[akey], axis=0)
        export[akey] = _pack_hourly_surface(jm, hour_indices)
        if disp == "PM25_TOT":
            plot_jax["PM25"] = jm
        _, rm = _concat_ref_var(elmo_files, ref_cands, hour_indices, layer=0)
        if rm is not None:
            export[f"ref_{akey}"] = _pack_hourly_surface(rm, hour_indices)
            if disp == "PM25_TOT":
                plot_refs["PM25"] = rm
            m = compute_error_metrics(jm[: len(rm)], rm)
            summary["surface_elmo_ugm3"][disp] = m  # type: ignore[index]
            elmo_rows.append((disp, m))

    # 3. Accumulated WETDEP1 [kg ha^-1; HPLUS in raw CMAQ mm mol L^-1]
    wdep_rows: list[tuple[str, dict[str, float]]] = []
    for s in dict.fromkeys((*_WETDEP_GAS_SPECIES, *_WETDEP_NR_SPECIES)):
        if not wdep_gas[s]:
            continue
        jm_tot = np.sum(np.stack(wdep_gas[s], axis=0), axis=0)
        _, rm = _concat_ref_var(wetdep_files, (s,), hour_indices, layer=0)
        if rm is not None:
            rm_tot = np.sum(rm, axis=0)
            m = compute_error_metrics(jm_tot, rm_tot)
            summary["wetdep_kg_ha"][s] = m  # type: ignore[index]
            wdep_rows.append((s, m))
            export[f"wdep_{s}"] = np.asarray(jm_tot, dtype=np.float32)
            export[f"ref_wdep_{s}"] = np.asarray(rm_tot, dtype=np.float32)
    for lbl, _, _ in _WETDEP_AERO_SPECIES:
        if not wdep_aero[lbl]:
            continue
        jm_tot = np.sum(np.stack(wdep_aero[lbl], axis=0), axis=0)
        _, rm = _concat_ref_var(wetdep_files, (lbl,), hour_indices, layer=0)
        if rm is not None:
            rm_tot = np.sum(rm, axis=0)
            m = compute_error_metrics(jm_tot, rm_tot)
            summary["wetdep_kg_ha"][lbl] = m  # type: ignore[index]
            wdep_rows.append((lbl, m))
            export[f"wdep_{lbl}"] = np.asarray(jm_tot, dtype=np.float32)
            export[f"ref_wdep_{lbl}"] = np.asarray(rm_tot, dtype=np.float32)
    if wdep_hplus:
        jm_tot = np.sum(np.stack(wdep_hplus, axis=0), axis=0)
        _, rm = _concat_ref_var(wetdep_files, ("HPLUS",), hour_indices, layer=0)
        if rm is not None:
            rm_tot = np.sum(rm, axis=0)
            m = compute_error_metrics(jm_tot, rm_tot)
            summary["wetdep_kg_ha"]["HPLUS"] = m  # type: ignore[index]
            wdep_rows.append(("HPLUS", m))
            export["wdep_HPLUS"] = np.asarray(jm_tot, dtype=np.float32)
            export["ref_wdep_HPLUS"] = np.asarray(rm_tot, dtype=np.float32)

    # 4. Accumulated DRYDEP [kg ha^-1]
    rho1, rho1_source = _load_surface_rho1(args.bundle_dir, hour_indices, ny, nx)
    summary["drydep_rho1_source"] = rho1_source
    ddep_rows: list[tuple[str, dict[str, float]]] = []
    for s in dict.fromkeys((*_DRYDEP_GAS_SPECIES, *_DRYDEP_NR_SPECIES)):
        if not ddep_gas_raw[s]:
            continue
        mw_s = species_mw.get(s, _MWAIR_G_MOL)
        # Convert [ppmV * m] -> [kg ha^-1] via (MW / MWAIR) * rho1 * 1e-2
        jm_hr = np.stack(ddep_gas_raw[s], axis=0) * (mw_s / _MWAIR_G_MOL) * rho1 * 1.0e-2
        jm_tot = np.sum(jm_hr, axis=0)
        _, rm = _concat_ref_var(drydep_files, (s,), hour_indices, layer=0)
        if rm is not None:
            rm_tot = np.sum(rm, axis=0)
            m = compute_error_metrics(jm_tot, rm_tot)
            summary["drydep_kg_ha"][s] = m  # type: ignore[index]
            ddep_rows.append((s, m))
            export[f"ddep_{s}"] = np.asarray(jm_tot, dtype=np.float32)
            export[f"ref_ddep_{s}"] = np.asarray(rm_tot, dtype=np.float32)
    if ddep_nh3_bidi_emis_raw:
        mw_nh3 = species_mw.get("NH3", 17.0)
        nh3_scale = (mw_nh3 / _MWAIR_G_MOL) * rho1 * 1.0e-2
        jm_emis_hr = np.stack(ddep_nh3_bidi_emis_raw, axis=0) * nh3_scale
        jm_emis_tot = np.sum(jm_emis_hr, axis=0)
        _, rm_emis = _concat_ref_var(drydep_files, ("NH3_Emis",), hour_indices, layer=0)
        if rm_emis is not None:
            rm_emis_tot = np.sum(rm_emis, axis=0)
            m = compute_error_metrics(jm_emis_tot, rm_emis_tot)
            summary["drydep_kg_ha"]["NH3_Emis"] = m  # type: ignore[index]
            ddep_rows.append(("NH3_Emis", m))
            export["ddep_NH3_Emis"] = np.asarray(jm_emis_tot, dtype=np.float32)
            export["ref_ddep_NH3_Emis"] = np.asarray(rm_emis_tot, dtype=np.float32)
        for disp_lbl, raw_list in (
            ("NH3_Emis_Ag", ddep_nh3_bidi_emis_ag_raw),
            ("NH3_Emis_Bio", ddep_nh3_bidi_emis_bio_raw),
        ):
            if raw_list:
                jm_comp_tot = np.sum(np.stack(raw_list, axis=0) * nh3_scale, axis=0)
                _, rm_comp = _concat_ref_var(drydep_files, (disp_lbl,), hour_indices, layer=0)
                if rm_comp is not None:
                    rm_comp_tot = np.sum(rm_comp, axis=0)
                    m = compute_error_metrics(jm_comp_tot, rm_comp_tot)
                    summary["drydep_kg_ha"][disp_lbl] = m  # type: ignore[index]
                    ddep_rows.append((disp_lbl, m))
                    export[f"ddep_{disp_lbl}"] = np.asarray(jm_comp_tot, dtype=np.float32)
                    export[f"ref_ddep_{disp_lbl}"] = np.asarray(rm_comp_tot, dtype=np.float32)
        if ddep_gas_raw["NH3"]:
            jm_nh3_dep = np.sum(
                np.stack(ddep_gas_raw["NH3"], axis=0) * nh3_scale,
                axis=0,
            )
            jm_flux_tot = jm_nh3_dep - jm_emis_tot
            _, rm_flux = _concat_ref_var(drydep_files, ("NH3_Flux",), hour_indices, layer=0)
            if rm_flux is not None:
                rm_flux_tot = np.sum(rm_flux, axis=0)
                m = compute_error_metrics(jm_flux_tot, rm_flux_tot)
                summary["drydep_kg_ha"]["NH3_Flux"] = m  # type: ignore[index]
                ddep_rows.append(("NH3_Flux", m))
                export["ddep_NH3_Flux"] = np.asarray(jm_flux_tot, dtype=np.float32)
                export["ref_ddep_NH3_Flux"] = np.asarray(rm_flux_tot, dtype=np.float32)
    for lbl, _, _ in _DRYDEP_AERO_SPECIES:
        if not ddep_aero_raw[lbl]:
            continue
        jm_tot = np.sum(np.stack(ddep_aero_raw[lbl], axis=0), axis=0)
        _, rm = _concat_ref_var(drydep_files, (lbl,), hour_indices, layer=0)
        if rm is not None:
            rm_tot = np.sum(rm, axis=0)
            m = compute_error_metrics(jm_tot, rm_tot)
            summary["drydep_kg_ha"][lbl] = m  # type: ignore[index]
            ddep_rows.append((lbl, m))
            export[f"ddep_{lbl}"] = np.asarray(jm_tot, dtype=np.float32)
            export[f"ref_ddep_{lbl}"] = np.asarray(rm_tot, dtype=np.float32)

    # 5. 3D Aloft Vertical Profiles (restart_hour_0024/0048 vs. CCTM_CGRID_20220701/02)
    cgrid_profiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    import netCDF4

    for day_idx, cg_path in enumerate(cgrid_files):
        target_hr = (day_idx + 1) * 24
        ckpt = Path(args.jax_dir) / f"restart_hour_{target_hr:04d}.npz"
        if not ckpt.is_file():
            continue
        st_end, ae_end = load_init_state_bundle(ckpt)
        conc_3d = np.asarray(st_end.conc, dtype=np.float64)
        day_metrics: dict[str, dict[str, float]] = {}
        with netCDF4.Dataset(cg_path, "r") as ds_cg:
            for s in _ALOFT_GAS_SPECIES:
                if s not in ds_cg.variables or s not in model.mech.species_index:
                    continue
                si = model.mech.species_index[s]
                j3d = conc_3d[:, :, :, si] * 1.0e3  # [ppbV]
                r3d = np.asarray(ds_cg.variables[s][0], dtype=np.float64) * 1.0e3
                if j3d.shape != r3d.shape:
                    continue
                day_metrics[f"{s}_3d"] = compute_error_metrics(j3d, r3d)
                day_metrics[f"{s}_upper15_35"] = compute_error_metrics(j3d[14:], r3d[14:])
                if day_idx == len(cgrid_files) - 1 or not cgrid_profiles:
                    cgrid_profiles[f"{s} [ppbV] (H{target_hr})"] = (
                        np.mean(j3d, axis=(1, 2)),
                        np.mean(r3d, axis=(1, 2)),
                    )
            if st_end.nr_conc is not None:
                nr_3d = np.asarray(st_end.nr_conc, dtype=np.float64)
                for s in _ALOFT_NR_SPECIES:
                    if (
                        s in model.mech.species_index
                        or s not in ds_cg.variables
                        or s not in default_nr_map
                    ):
                        continue
                    ni = default_nr_map[s]
                    j3d = nr_3d[:, :, :, ni] * 1.0e3  # [ppbV]
                    r3d = np.asarray(ds_cg.variables[s][0], dtype=np.float64) * 1.0e3
                    if j3d.shape != r3d.shape:
                        continue
                    day_metrics[f"{s}_3d"] = compute_error_metrics(j3d, r3d)
                    day_metrics[f"{s}_upper15_35"] = compute_error_metrics(j3d[14:], r3d[14:])
                    if day_idx == len(cgrid_files) - 1 or not cgrid_profiles:
                        cgrid_profiles[f"{s} [ppbV] (H{target_hr})"] = (
                            np.mean(j3d, axis=(1, 2)),
                            np.mean(r3d, axis=(1, 2)),
                        )
            if ae_end is not None:
                am3d = np.asarray(ae_end.mass, dtype=np.float64)
                for lbl, bulk, mode in _ALOFT_AERO_SPECIES:
                    if lbl not in ds_cg.variables or bulk not in aero_idx:
                        continue
                    j3d = am3d[:, :, :, aero_idx[bulk], mode]
                    r3d = np.asarray(ds_cg.variables[lbl][0], dtype=np.float64)
                    if j3d.shape != r3d.shape:
                        continue
                    day_metrics[f"{lbl}_3d"] = compute_error_metrics(j3d, r3d)
                    if day_idx == len(cgrid_files) - 1 or len(cgrid_profiles) < 8:
                        cgrid_profiles[f"{lbl} [ug/m3] (H{target_hr})"] = (
                            np.mean(j3d, axis=(1, 2)),
                            np.mean(r3d, axis=(1, 2)),
                        )
        summary["aloft_cgrid"][f"hour_{target_hr:04d}"] = day_metrics  # type: ignore[index]

    export["profile_labels"] = np.asarray(list(cgrid_profiles.keys()), dtype=str)
    for i, (_, (j_prof, r_prof)) in enumerate(cgrid_profiles.items()):
        export[f"profile_{i:02d}_jax"] = np.asarray(j_prof, dtype=np.float32)
        export[f"profile_{i:02d}_ref"] = np.asarray(r_prof, dtype=np.float32)

    surface_npz_path = out_dir / "surface_48h.npz"
    np.savez_compressed(surface_npz_path, **export)
    summary["surface_npz"] = str(surface_npz_path)
    print(f"Saved surface evaluation arrays -> {surface_npz_path}")

    # 6. Optional Before-vs.-After Delta against previous baseline surface_48h.npz
    baseline_delta: dict[str, dict[str, float]] = {}
    if args.baseline_npz is not None and Path(args.baseline_npz).is_file():
        with np.load(args.baseline_npz) as bd:
            for s in ("O3", "NO2", "SO2", "HNO3", mech_spec.isop_species):
                bkey = f"gas_{s}"
                if bkey in bd and s in summary["surface_gas_ppb"]:  # type: ignore[operator]
                    _, rm = _concat_ref_var(aconc_files, (s,), hour_indices, layer=0)
                    if rm is not None:
                        bm = compute_error_metrics(
                            np.asarray(bd[bkey][hour_indices], dtype=np.float64) * 1.0e3,
                            rm * 1.0e3,
                        )
                        cur = summary["surface_gas_ppb"][s]  # type: ignore[index]
                        baseline_delta[s] = {
                            "old_nmb_pct": bm["nmb_pct"],
                            "new_nmb_pct": cur["nmb_pct"],
                            "old_r2": bm["r2"],
                            "new_r2": cur["r2"],
                        }
            for disp, akey, ref_cands in _SURFACE_ELMO_SPECIES[:8]:
                if akey in bd and disp in summary["surface_elmo_ugm3"]:  # type: ignore[operator]
                    _, rm = _concat_ref_var(elmo_files, ref_cands, hour_indices, layer=0)
                    if rm is not None:
                        bm = compute_error_metrics(
                            np.asarray(bd[akey][hour_indices], dtype=np.float64), rm
                        )
                        cur = summary["surface_elmo_ugm3"][disp]  # type: ignore[index]
                        baseline_delta[disp] = {
                            "old_nmb_pct": bm["nmb_pct"],
                            "new_nmb_pct": cur["nmb_pct"],
                            "old_r2": bm["r2"],
                            "new_r2": cur["r2"],
                        }
        summary["baseline_delta"] = baseline_delta

    # Print formatted tables
    print(
        format_cmaq_jax_banner(
            f"Evaluation vs. EPA CMAQ v6.0 ({n_hours}h, non_finite={non_finite_count})"
        )
    )
    if gas_rows:
        print(_format_table("Surface Gas ACONC", gas_rows, "ppbV"))
    if elmo_rows:
        print(_format_table("Surface Aerosol ELMO1", elmo_rows, "ug m^-3"))
    if wdep_rows:
        print(_format_table("Accumulated WETDEP1", wdep_rows, "kg ha^-1; HPLUS: mm mol L^-1"))
    if ddep_rows:
        print(_format_table("Accumulated DRYDEP (CMAQ-JAX vs. EPA STAGE)", ddep_rows, "kg ha^-1"))
    if baseline_delta:
        print("\n### Before vs. After Delta (Baseline -> Current Full Stack)")
        print(f"{'Species':<14s} | {'Old NMB%':>9s} | {'New NMB%':>9s} | {'Old R2':>7s} | {'New R2':>7s}")
        print("-" * 58)
        for k, v in baseline_delta.items():
            print(
                f"{k:<14s} | {v['old_nmb_pct']:+9.2f} | {v['new_nmb_pct']:+9.2f} | "
                f"{v['old_r2']:7.3f} | {v['new_r2']:7.3f}"
            )

    if not args.no_plots:
        saved_plots = _save_diagnostic_plots(
            out_dir,
            hours=np.asarray(hour_indices, dtype=np.float64),
            jax_o3=plot_jax["O3"],
            ref_o3=plot_refs["O3"],
            jax_pm25=plot_jax["PM25"],
            ref_pm25=plot_refs["PM25"],
            jax_so2=plot_jax["SO2"],
            ref_so2=plot_refs["SO2"],
            jax_no2=plot_jax["NO2"],
            ref_no2=plot_refs["NO2"],
            cgrid_profiles=cgrid_profiles,
        )
        summary["plots"] = saved_plots

    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved evaluation summary -> {summary_path}")
    return summary


if __name__ == "__main__":
    main()
