"""4D-Var observation diagnostics, before/after statistics, and matplotlib figures (§5).

Produces:
  - ``obs_summary_prior.json`` and ``obs_summary_posterior.json`` via
    :class:`~cmaq_jax.obs.cost.ObsEvalAccumulator` (n, mean, NMB, NME, R, RMSE per product).
  - Matplotlib figures (when ``plots=True``):
      1. Cost history split into ``J``, ``J_b``, and ``J_obs`` (plus per-product curves).
      2. Posterior scale-factor maps per species group.
      3. Prior vs posterior model-minus-observation maps for each satellite product.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import jax
import numpy as np

from ..aero_data import AeroTable
from ..driver_3d import HourlyStepOutput, State3D
from ..obs.batch import ObsBatch, ObsHourMeta
from ..obs.cost import ObsEvalAccumulator, compute_obs_equivalents


@dataclass
class ObsResidualCollector:
    """Collects unmasked ``(y, h, sigma, lat, lon, cell_j, cell_i)`` per product across hours."""

    acc: ObsEvalAccumulator = field(default_factory=ObsEvalAccumulator)
    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    def add_hour_batches(
        self,
        hr_out: HourlyStepOutput,
        batches: Sequence[ObsBatch],
        metas: Sequence[ObsHourMeta] | None = None,
        *,
        aero_table: AeroTable | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate model equivalents for one hour and append to accumulator + spatial collector."""
        h_map = compute_obs_equivalents(hr_out, batches, aero_table=aero_table)
        for idx, batch in enumerate(batches):
            h_vals = h_map[batch.product]
            meta = metas[idx] if metas is not None else default_obs_meta(batch)
            self.acc.add_hour(batch, meta, h_vals)

            m = np.asarray(jax.device_get(batch.mask), dtype=np.bool_).ravel()
            rec = self.records.setdefault(
                str(batch.product),
                {
                    "units": str(batch.units),
                    "is_surface": bool(meta.is_surface),
                    "y": [],
                    "h": [],
                    "sigma": [],
                    "lat": [],
                    "lon": [],
                    "cell_j": [],
                    "cell_i": [],
                },
            )
            if not np.any(m):
                continue
            rec["y"].append(np.asarray(jax.device_get(batch.y), dtype=np.float64).ravel()[m])
            rec["h"].append(np.asarray(h_vals, dtype=np.float64).ravel()[m])
            rec["sigma"].append(np.asarray(jax.device_get(batch.sigma), dtype=np.float64).ravel()[m])
            rec["lat"].append(np.asarray(meta.lat, dtype=np.float64).ravel()[m])
            rec["lon"].append(np.asarray(meta.lon, dtype=np.float64).ravel()[m])
            rec["cell_j"].append(np.asarray(meta.cell_j, dtype=np.int32).ravel()[m])
            rec["cell_i"].append(np.asarray(meta.cell_i, dtype=np.int32).ravel()[m])
        return h_map

    def summarize(self) -> dict[str, Any]:
        return self.acc.summarize()

    def write_summary(self, path: str | Path) -> dict[str, Any]:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summarize()
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    def to_compact_arrays(self) -> dict[str, dict[str, Any]]:
        """Concatenate per-hour residual arrays into one flat array per product."""
        out: dict[str, dict[str, Any]] = {}
        for prod, rec in sorted(self.records.items()):
            out[prod] = {
                "units": rec["units"],
                "is_surface": rec["is_surface"],
                "y": np.concatenate(rec["y"]) if rec["y"] else np.zeros((0,), dtype=np.float64),
                "h": np.concatenate(rec["h"]) if rec["h"] else np.zeros((0,), dtype=np.float64),
                "sigma": np.concatenate(rec["sigma"]) if rec["sigma"] else np.zeros((0,), dtype=np.float64),
                "lat": np.concatenate(rec["lat"]) if rec["lat"] else np.zeros((0,), dtype=np.float64),
                "lon": np.concatenate(rec["lon"]) if rec["lon"] else np.zeros((0,), dtype=np.float64),
                "cell_j": np.concatenate(rec["cell_j"]) if rec["cell_j"] else np.zeros((0,), dtype=np.int32),
                "cell_i": np.concatenate(rec["cell_i"]) if rec["cell_i"] else np.zeros((0,), dtype=np.int32),
            }
        return out


def default_obs_meta(batch: ObsBatch) -> ObsHourMeta:
    """Construct fallback :class:`ObsHourMeta` when caller only supplies ``ObsBatch`` objects."""
    n_o = int(np.asarray(batch.y).shape[0])
    is_sfc = batch.operator_kind == "point" or str(batch.product).startswith("surface_")
    return ObsHourMeta(
        lat=np.full((n_o,), np.nan, dtype=np.float64),
        lon=np.full((n_o,), np.nan, dtype=np.float64),
        time_utc=np.full((n_o,), np.nan, dtype=np.float64),
        cell_j=np.full((n_o,), -1, dtype=np.int32),
        cell_i=np.full((n_o,), -1, dtype=np.int32),
        n_pixels=np.ones((n_o,), dtype=np.int32),
        site_id=np.asarray([""] * n_o, dtype=str),
        is_surface=is_sfc,
    )


def evaluate_forward_obs_diagnostics(
    *,
    hour_step_fn: Callable[..., HourlyStepOutput],
    state0: State3D,
    s_hours: Sequence[jax.Array],
    n_hours: int,
    hour_static: Sequence[Any] | Callable[[int], Any] | None,
    hour_obs_batches: Sequence[Sequence[ObsBatch]] | Callable[[int], Sequence[ObsBatch]],
    hour_obs_metas: Sequence[Sequence[ObsHourMeta]] | Callable[[int], Sequence[ObsHourMeta]] | None = None,
    aero_table: AeroTable | None = None,
    fwd_step_jit: Callable[..., HourlyStepOutput] | None = None,
) -> ObsResidualCollector:
    """Run one forward trajectory and collect observation diagnostics across all hours."""
    has_static = hour_static is not None
    step_fn = fwd_step_jit if fwd_step_jit is not None else jax.jit(hour_step_fn)

    collector = ObsResidualCollector()
    state = state0
    for h in range(int(n_hours)):
        static_h = hour_static(h) if callable(hour_static) else (hour_static[h] if has_static else None)
        hr_out = step_fn(state, s_hours[h], static_h) if has_static else step_fn(state, s_hours[h])
        batches_h = hour_obs_batches(h) if callable(hour_obs_batches) else hour_obs_batches[h]
        metas_h = (
            (hour_obs_metas(h) if callable(hour_obs_metas) else hour_obs_metas[h])
            if hour_obs_metas is not None
            else None
        )
        collector.add_hour_batches(hr_out, batches_h, metas_h, aero_table=aero_table)
        state = hr_out.state_end
    return collector


def _try_import_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def plot_cost_history(
    iterations: Sequence[Mapping[str, Any]],
    out_path: str | Path,
) -> Path | None:
    """Plot total cost ``J``, background ``J_b``, and observation ``J_obs`` per iteration."""
    plt = _try_import_pyplot()
    if plt is None or not iterations:
        return None

    iters = [int(rec["iteration"]) for rec in iterations]
    j_tot = [float(rec["J"]) for rec in iterations]
    j_b = [float(rec["J_b"]) for rec in iterations]
    j_obs = [float(rec["J_obs"]) for rec in iterations]

    prod_names: list[str] = []
    for rec in iterations:
        by_p = rec.get("J_obs_by_product") or {}
        for k in by_p:
            if k not in prod_names:
                prod_names.append(str(k))

    n_panels = 2 if len(prod_names) > 1 else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 4.2), squeeze=False)
    ax0 = axes[0, 0]
    ax0.plot(iters, j_tot, "o-", label="Total J", linewidth=2.0)
    ax0.plot(iters, j_obs, "s--", label="J_obs", linewidth=1.6)
    ax0.plot(iters, j_b, "^:", label="J_b", linewidth=1.6)
    ax0.set_xlabel("Iteration")
    ax0.set_ylabel("Cost")
    ax0.set_title("4D-Var Cost History")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    if n_panels == 2:
        ax1 = axes[0, 1]
        for pname in prod_names:
            vals = [float((rec.get("J_obs_by_product") or {}).get(pname, 0.0)) for rec in iterations]
            ax1.plot(iters, vals, "o-", label=pname, linewidth=1.6)
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("J_obs by product")
        ax1.set_title("Observation Cost Breakdown")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_posterior_scale_maps(
    posterior_scale: np.ndarray,
    group_names: Sequence[str],
    block_labels: Sequence[str],
    *,
    spatial: bool,
    out_dir: str | Path,
) -> list[Path]:
    """Plot posterior emission scale-factor maps (spatial) or bar charts (domain-wide) per group."""
    plt = _try_import_pyplot()
    if plt is None:
        return []

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if not spatial:
        # Shape: (n_blocks, n_groups)
        fig, ax = plt.subplots(figsize=(max(5.0, 1.4 * len(group_names) + 2.0), 4.0))
        x = np.arange(len(block_labels))
        width = 0.8 / max(1, len(group_names))
        for g_idx, g_name in enumerate(group_names):
            offset = (g_idx - 0.5 * (len(group_names) - 1)) * width
            ax.bar(x + offset, posterior_scale[:, g_idx], width=width, label=g_name)
        ax.axhline(1.0, color="k", linestyle="--", linewidth=1.0, label="Prior (1.0)")
        ax.set_xticks(x)
        ax.set_xticklabels(block_labels, rotation=20, ha="right")
        ax.set_ylabel("Posterior emission scale factor")
        ax.set_title("Posterior Domain-Wide Scale Factors")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p = out_root / "posterior_scale_groups.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)
        return saved

    # Spatial shape: (n_blocks, ny, nx, n_groups)
    n_blocks = int(posterior_scale.shape[0])
    for g_idx, g_name in enumerate(group_names):
        s_g = np.asarray(posterior_scale[:, :, :, g_idx], dtype=np.float64)
        # Symmetric log-scale bounds around 1.0 (e.g. [1/vmax, vmax])
        max_dev = float(np.max(np.abs(np.log(np.maximum(s_g, 1.0e-6)))))
        v_hi = max(1.2, float(np.exp(max_dev)))
        v_lo = max(0.05, 1.0 / v_hi)

        # Plot up to 4 blocks side-by-side (or time-mean if > 4 blocks)
        if n_blocks <= 4:
            panels = [(block_labels[b], s_g[b]) for b in range(n_blocks)]
        else:
            panels = [(f"Mean ({n_blocks} blocks)", np.mean(s_g, axis=0))]

        fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), squeeze=False)
        for p_idx, (label, field_2d) in enumerate(panels):
            ax = axes[0, p_idx]
            im = ax.imshow(
                field_2d,
                origin="lower",
                cmap="RdBu_r",
                vmin=v_lo,
                vmax=v_hi,
                aspect="auto",
            )
            ax.set_title(f"{g_name} posterior scale ({label})")
            ax.set_xlabel("Grid X (col)")
            ax.set_ylabel("Grid Y (row)")
            fig.colorbar(im, ax=ax, label="Scale factor s")
        fig.tight_layout()
        safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(g_name))
        p = out_root / f"posterior_scale_{safe_name}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    return saved


def plot_satellite_obs_diff_maps(
    prior_records: Mapping[str, Mapping[str, Any]],
    posterior_records: Mapping[str, Mapping[str, Any]],
    *,
    grid_shape_2d: tuple[int, int],
    out_dir: str | Path,
) -> list[Path]:
    """Plot prior vs posterior model-minus-observation maps for each satellite (non-surface) product."""
    plt = _try_import_pyplot()
    if plt is None:
        return []

    ny, nx = int(grid_shape_2d[0]), int(grid_shape_2d[1])
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for prod in sorted(set(prior_records.keys()) & set(posterior_records.keys())):
        pr = prior_records[prod]
        po = posterior_records[prod]
        if bool(pr.get("is_surface", False)):
            continue
        y_pr = np.asarray(pr["y"], dtype=np.float64)
        h_pr = np.asarray(pr["h"], dtype=np.float64)
        y_po = np.asarray(po["y"], dtype=np.float64)
        h_po = np.asarray(po["h"], dtype=np.float64)
        if y_pr.size == 0 or y_po.size == 0:
            continue

        diff_pr = h_pr - y_pr
        diff_po = h_po - y_po
        vmax = float(max(np.max(np.abs(diff_pr)), np.max(np.abs(diff_po)), 1.0e-12))
        units = str(pr.get("units", ""))

        cj_pr = np.asarray(pr["cell_j"], dtype=np.int32)
        ci_pr = np.asarray(pr["cell_i"], dtype=np.int32)
        cj_po = np.asarray(po["cell_j"], dtype=np.int32)
        ci_po = np.asarray(po["cell_i"], dtype=np.int32)
        use_grid = (
            np.all((cj_pr >= 0) & (cj_pr < ny) & (ci_pr >= 0) & (ci_pr < nx))
            and np.all((cj_po >= 0) & (cj_po < ny) & (ci_po >= 0) & (ci_po < nx))
        )

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), squeeze=False)
        if use_grid:
            for ax, title, cj, ci, diff in (
                (axes[0, 0], f"{prod}: Prior (Model - Obs)", cj_pr, ci_pr, diff_pr),
                (axes[0, 1], f"{prod}: Posterior (Model - Obs)", cj_po, ci_po, diff_po),
            ):
                grid_sum = np.zeros((ny, nx), dtype=np.float64)
                grid_cnt = np.zeros((ny, nx), dtype=np.int32)
                np.add.at(grid_sum, (cj, ci), diff)
                np.add.at(grid_cnt, (cj, ci), 1)
                grid_mean = np.where(grid_cnt > 0, grid_sum / np.maximum(grid_cnt, 1), np.nan)
                im = ax.imshow(
                    grid_mean,
                    origin="lower",
                    cmap="RdBu_r",
                    vmin=-vmax,
                    vmax=vmax,
                    aspect="auto",
                )
                ax.set_title(title)
                ax.set_xlabel("Grid X (col)")
                ax.set_ylabel("Grid Y (row)")
                fig.colorbar(im, ax=ax, label=f"Model - Obs [{units}]" if units else "Model - Obs")
        else:
            lat_pr = np.asarray(pr["lat"], dtype=np.float64)
            lon_pr = np.asarray(pr["lon"], dtype=np.float64)
            lat_po = np.asarray(po["lat"], dtype=np.float64)
            lon_po = np.asarray(po["lon"], dtype=np.float64)
            has_latlon = bool(np.all(np.isfinite(lat_pr)) and np.all(np.isfinite(lon_pr)))
            for ax, title, x_val, y_val, diff in (
                (
                    axes[0, 0],
                    f"{prod}: Prior (Model - Obs)",
                    lon_pr if has_latlon else np.arange(diff_pr.size),
                    lat_pr if has_latlon else np.zeros_like(diff_pr),
                    diff_pr,
                ),
                (
                    axes[0, 1],
                    f"{prod}: Posterior (Model - Obs)",
                    lon_po if has_latlon else np.arange(diff_po.size),
                    lat_po if has_latlon else np.zeros_like(diff_po),
                    diff_po,
                ),
            ):
                sc = ax.scatter(x_val, y_val, c=diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=28)
                ax.set_title(title)
                ax.set_xlabel("Longitude" if has_latlon else "Obs index")
                ax.set_ylabel("Latitude" if has_latlon else "")
                fig.colorbar(sc, ax=ax, label=f"Model - Obs [{units}]" if units else "Model - Obs")

        fig.tight_layout()
        safe_prod = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(prod))
        p = out_root / f"obs_diff_{safe_prod}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p)

    return saved


def generate_inversion_figures(
    *,
    inversion_dir: str | Path,
    iterations: Sequence[Mapping[str, Any]],
    posterior_scale: np.ndarray,
    group_names: Sequence[str],
    block_labels: Sequence[str],
    spatial: bool,
    grid_shape_2d: tuple[int, int],
    prior_obs_records: Mapping[str, Mapping[str, Any]] | None = None,
    posterior_obs_records: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[Path]:
    """Generate all §5 inversion figures under ``<inversion_dir>/figures/``."""
    fig_dir = Path(inversion_dir) / "figures"
    paths: list[Path] = []

    p_cost = plot_cost_history(iterations, fig_dir / "cost_history.png")
    if p_cost is not None:
        paths.append(p_cost)

    paths.extend(
        plot_posterior_scale_maps(
            posterior_scale,
            group_names,
            block_labels,
            spatial=spatial,
            out_dir=fig_dir,
        )
    )

    if prior_obs_records is not None and posterior_obs_records is not None:
        paths.extend(
            plot_satellite_obs_diff_maps(
                prior_obs_records,
                posterior_obs_records,
                grid_shape_2d=grid_shape_2d,
                out_dir=fig_dir,
            )
        )
    return paths
