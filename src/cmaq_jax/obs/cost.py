"""Observation cost function, error models, and forward-mode evaluation diagnostics (§5).

Implements:
  - ``J_obs = sum_hours sum_products w_p * 0.5 * sum_i mask_i * ((h_i - y_i) / sigma_i)^2``
  - :func:`obs_hour_loss` / :func:`make_obs_hour_loss` compatible with
    ``run_hourly_adjoint`` and ``run_hourly_hvp`` as ``hour_loss_fn``.
  - Observation error models (§5.3) for surface monitors, satellite pixels, and
    super-observations.
  - Forward-mode ``obs_equiv_hour_XXXX.npz`` writer and ``obs_summary.json``
    evaluator (N, mean obs, mean model, MB, NMB, NME, R, RMSE, plus day/night
    splits for surface products).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..aero_data import AeroTable
from .batch import ObsBatch, ObsHourMeta
from .operators import apply_operator

# Spec §5.3 default absolute error floors for surface monitors
DEFAULT_SURFACE_ABS_FLOOR: dict[str, float] = {
    "O3": 2.0,     # [ppbV]
    "NO2": 1.0,    # [ppbV]
    "CO": 20.0,    # [ppbV]
    "SO2": 0.5,    # [ppbV]
    "PM25": 1.0,   # [ug m^-3]
}

# Default absolute error floors for satellite products (configurable via error.abs_floor)
DEFAULT_SATELLITE_ABS_FLOOR: dict[str, float] = {
    "aod": 0.03,            # [1]
    "tropomi_hcho": 2.0e-5, # [mol m^-2]
    "tempo_hcho": 2.0e-5,   # [mol m^-2]
    "tropomi_no2": 3.0e-6,  # [mol m^-2]
    "tempo_no2": 3.0e-6,    # [mol m^-2]
}


def resolve_satellite_abs_floor(
    product_type: str,
    error_cfg: dict[str, Any] | None = None,
) -> float:
    """Resolve configurable ``abs_floor`` for a satellite product type."""
    ptype = str(product_type).strip().lower()
    if error_cfg is not None and error_cfg.get("abs_floor") is not None:
        floor = float(error_cfg["abs_floor"])
    else:
        floor = float(DEFAULT_SATELLITE_ABS_FLOOR.get(ptype, 0.0))
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError(
            f"Satellite error abs_floor for {product_type!r} must be finite and >= 0, got {floor!r}."
        )
    return floor


def compute_surface_sigma(
    y: np.ndarray | float,
    *,
    species: str,
    rel: float = 0.1,
    abs_floor: float | None = None,
) -> np.ndarray:
    """Compute surface monitor observation error ``sigma = max(abs_floor, rel * |y|)`` (§5.3)."""
    sp = str(species).strip().upper()
    if abs_floor is None:
        if sp not in DEFAULT_SURFACE_ABS_FLOOR:
            raise ValueError(
                f"No default abs_floor for surface species {species!r}; provide abs_floor explicitly."
            )
        floor = DEFAULT_SURFACE_ABS_FLOOR[sp]
    else:
        floor = float(abs_floor)
    if floor <= 0.0:
        raise ValueError(f"Surface error abs_floor must be > 0, got {floor}.")
    y_arr = np.asarray(y, dtype=np.float64)
    return np.maximum(floor, float(rel) * np.abs(y_arr))


def compute_satellite_sigma(
    y: np.ndarray | float,
    precision: np.ndarray | float,
    *,
    rel_repr: float = 0.1,
    abs_floor: float = 0.0,
) -> np.ndarray:
    """Compute per-pixel satellite error ``sigma = max(abs_floor, sqrt(precision^2 + (rel_repr * y)^2))`` (§5.3)."""
    floor = float(abs_floor)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError(f"Satellite error abs_floor must be finite and >= 0, got {abs_floor!r}.")
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(precision, dtype=np.float64)
    return np.maximum(floor, np.sqrt(p_arr * p_arr + (float(rel_repr) * y_arr) ** 2))


def compute_superob_sigma(
    y_mean: np.ndarray | float,
    precisions: np.ndarray,
    *,
    rel_repr: float = 0.1,
    abs_floor: float = 0.0,
) -> float:
    """Compute super-observation error ``max(abs_floor, sqrt(mean(precision^2)/n + (rel_repr * y_mean)^2))`` (§5.3).

    When all ``n`` pixels share the same ``precision``, reduces identically to
    ``max(abs_floor, sqrt(precision^2 / n + (rel_repr * y_mean)^2))``: the random precision term
    averages down as ``1/n`` while the representation error does not.
    """
    floor = float(abs_floor)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError(f"Satellite error abs_floor must be finite and >= 0, got {abs_floor!r}.")
    p = np.asarray(precisions, dtype=np.float64).ravel()
    if p.size == 0:
        raise ValueError("precisions must be non-empty.")
    rand_var = float(np.sum(p * p)) / float(p.size * p.size)
    repr_var = (float(rel_repr) * float(y_mean)) ** 2
    return float(max(floor, float(np.sqrt(rand_var + repr_var))))


def obs_batch_cost(h: jax.Array, batch: ObsBatch) -> jax.Array:
    """Compute weighted observation cost ``0.5 * w * sum_i mask_i * ((h_i - y_i)/sigma_i)^2``.

    Returns ``0.0`` immediately when ``batch.evaluate_only`` is ``True`` so
    diagnostic-only products never contribute to ``J_obs`` or its gradients.
    """
    if bool(batch.evaluate_only):
        return jnp.asarray(0.0, dtype=jnp.float64)
    h64 = jnp.asarray(h, dtype=jnp.float64)
    y = jax.lax.stop_gradient(jnp.asarray(batch.y, dtype=jnp.float64))
    sigma = jax.lax.stop_gradient(jnp.asarray(batch.sigma, dtype=jnp.float64))
    mask = jax.lax.stop_gradient(jnp.asarray(batch.mask, dtype=jnp.bool_))

    safe_sigma = jnp.where(mask, sigma, 1.0)
    diff = jnp.where(mask, h64 - y, 0.0)
    resid = diff / safe_sigma
    return jnp.asarray(0.5 * float(batch.weight), dtype=jnp.float64) * jnp.sum(
        jnp.where(mask, resid * resid, 0.0)
    )


def obs_hour_loss(
    out_h,
    aux_h: ObsBatch | Sequence[ObsBatch],
    *,
    aero_table: AeroTable | None = None,
) -> jax.Array:
    """Per-hour scalar observation cost ``J_obs,h`` for ``run_hourly_adjoint`` / ``run_hourly_hvp``.

    Products with ``batch.evaluate_only == True`` are skipped so they do not
    enter ``J_obs`` or the reverse-mode differentiation graph.

    Args:
        out_h: :class:`~cmaq_jax.driver_3d.HourlyStepOutput` for hour ``h``.
        aux_h: Tuple/sequence of :class:`ObsBatch` objects for hour ``h`` (or a
            single :class:`ObsBatch`).
        aero_table: Static :class:`AeroTable` (required only if a batch uses
            ``field_source="pm25"``).

    Returns:
        Scalar ``float64`` observation cost for hour ``h``.
    """
    batches: Sequence[ObsBatch] = (aux_h,) if isinstance(aux_h, ObsBatch) else aux_h
    total = jnp.asarray(0.0, dtype=jnp.float64)
    for batch in batches:
        if bool(batch.evaluate_only):
            continue
        h_val = apply_operator(out_h, batch, aero_table=aero_table)
        total = total + obs_batch_cost(h_val, batch)
    return total


def make_obs_hour_loss(
    *,
    aero_table: AeroTable | None = None,
) -> Callable[[Any, Any], jax.Array]:
    """Return a 2-argument ``(out_h, aux_h) -> scalar`` loss closure for ``run_hourly_adjoint``."""

    def _loss(out_h, aux_h) -> jax.Array:
        return obs_hour_loss(out_h, aux_h, aero_table=aero_table)

    return _loss


def compute_obs_equivalents(
    hr_out,
    batches: Sequence[ObsBatch],
    *,
    aero_table: AeroTable | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate model equivalents ``h`` (host NumPy float64 arrays) for all batches in an hour."""
    results: dict[str, np.ndarray] = {}
    for batch in batches:
        h_val = apply_operator(hr_out, batch, aero_table=aero_table)
        results[batch.product] = np.asarray(jax.device_get(h_val), dtype=np.float64)
    return results


def save_obs_equiv_hour(
    out_dir: str | Path,
    product: str,
    hour_idx: int,
    *,
    y: np.ndarray,
    h: np.ndarray,
    sigma: np.ndarray,
    mask: np.ndarray,
    meta: ObsHourMeta,
    units: str = "",
) -> Path:
    """Write ``<out_dir>/obs_equiv/<product>/obs_equiv_hour_XXXX.npz`` for real observations (§5.2)."""
    target = Path(out_dir) / "obs_equiv" / str(product) / f"obs_equiv_hour_{int(hour_idx):04d}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    m = np.asarray(mask, dtype=np.bool_).ravel()
    y_v = np.asarray(y, dtype=np.float64).ravel()[m]
    h_v = np.asarray(h, dtype=np.float64).ravel()[m]
    s_v = np.asarray(sigma, dtype=np.float64).ravel()[m]
    np.savez(
        target,
        product=np.asarray(str(product)),
        units=np.asarray(str(units)),
        hour=np.asarray(int(hour_idx), dtype=np.int32),
        n_obs=np.asarray(int(y_v.size), dtype=np.int32),
        y=y_v,
        h=h_v,
        sigma=s_v,
        lat=np.asarray(meta.lat, dtype=np.float64).ravel()[m],
        lon=np.asarray(meta.lon, dtype=np.float64).ravel()[m],
        time_utc=np.asarray(meta.time_utc, dtype=np.float64).ravel()[m],
        cell_j=np.asarray(meta.cell_j, dtype=np.int32).ravel()[m],
        cell_i=np.asarray(meta.cell_i, dtype=np.int32).ravel()[m],
        n_pixels=np.asarray(meta.n_pixels, dtype=np.int32).ravel()[m],
        site_id=np.asarray(meta.site_id, dtype=str).ravel()[m],
    )
    return target


def solar_elevation_deg(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    epoch_utc_s: np.ndarray,
) -> np.ndarray:
    """Approximate solar elevation angle ``[deg]`` for day/night splitting (pure NumPy)."""
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    t_s = np.asarray(epoch_utc_s, dtype=np.float64)
    out = np.full_like(lat, np.nan, dtype=np.float64)
    valid = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(t_s)
    if not np.any(valid):
        return out

    # Compute fractional day-of-year and UTC hour cleanly from Unix epoch
    # Reference: 2000-01-01 12:00:00 UTC is J2000 (epoch 946728000.0)
    days_j2000 = (t_s[valid] - 946728000.0) / 86400.0
    # Mean solar longitude and anomaly (low-precision NOAA/USNO formula, accurate ~0.01 deg)
    g_rad = np.deg2rad((357.529 + 0.98560028 * days_j2000) % 360.0)
    q_deg = (280.459 + 0.98564736 * days_j2000) % 360.0
    l_rad = np.deg2rad((q_deg + 1.915 * np.sin(g_rad) + 0.020 * np.sin(2.0 * g_rad)) % 360.0)
    eps_rad = np.deg2rad(23.439 - 0.00000036 * days_j2000)
    sin_dec = np.sin(eps_rad) * np.sin(l_rad)
    cos_dec = np.sqrt(np.maximum(0.0, 1.0 - sin_dec * sin_dec))

    utc_hours = (t_s[valid] % 86400.0) / 3600.0
    solar_time_h = (utc_hours + lon[valid] / 15.0) % 24.0
    hour_angle = np.deg2rad(15.0 * (solar_time_h - 12.0))

    lat_r = np.deg2rad(lat[valid])
    sin_alt = np.sin(lat_r) * sin_dec + np.cos(lat_r) * cos_dec * np.cos(hour_angle)
    out[valid] = np.rad2deg(np.arcsin(np.clip(sin_alt, -1.0, 1.0)))
    return out


def compute_obs_metrics(
    y: np.ndarray,
    h: np.ndarray,
    *,
    sigma: np.ndarray | None = None,
    weight: float = 1.0,
) -> dict[str, float | int | None]:
    """Compute observation-space evaluation metrics: n, mean_obs, mean_model, MB, NMB, NME, R, RMSE."""
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    h_arr = np.asarray(h, dtype=np.float64).ravel()
    valid = np.isfinite(y_arr) & np.isfinite(h_arr)
    y_v = y_arr[valid]
    h_v = h_arr[valid]
    n = int(y_v.size)
    if n == 0:
        return {
            "n": 0,
            "mean_obs": None,
            "mean_model": None,
            "mb": None,
            "nmb_pct": None,
            "nme_pct": None,
            "r": None,
            "rmse": None,
            "cost": 0.0,
        }
    diff = h_v - y_v
    mean_obs = float(np.mean(y_v))
    mean_model = float(np.mean(h_v))
    mb = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    sum_y = float(np.sum(y_v))
    nmb_pct = (100.0 * float(np.sum(diff)) / sum_y) if abs(sum_y) > 1.0e-30 else None
    nme_pct = (100.0 * float(np.sum(np.abs(diff))) / abs(sum_y)) if abs(sum_y) > 1.0e-30 else None
    if n >= 2 and float(np.std(y_v)) > 1.0e-30 and float(np.std(h_v)) > 1.0e-30:
        r_val: float | None = float(np.corrcoef(y_v, h_v)[0, 1])
    else:
        r_val = None

    cost_val = 0.0
    if sigma is not None:
        s_v = np.asarray(sigma, dtype=np.float64).ravel()[valid]
        cost_val = float(0.5 * float(weight) * np.sum((diff / s_v) ** 2))

    return {
        "n": n,
        "mean_obs": mean_obs,
        "mean_model": mean_model,
        "mb": mb,
        "nmb_pct": nmb_pct,
        "nme_pct": nme_pct,
        "r": r_val,
        "rmse": rmse,
        "cost": cost_val,
    }


class ObsEvalAccumulator:
    """Accumulates forward-mode ``(y, h, sigma, meta)`` across hours and writes ``obs_summary.json``."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}

    def add_hour(
        self,
        batch: ObsBatch,
        meta: ObsHourMeta,
        h_vals: np.ndarray,
    ) -> None:
        """Append one hour's unmasked observations for ``batch.product``."""
        prod = str(batch.product)
        rec = self._records.setdefault(
            prod,
            {
                "units": str(batch.units),
                "weight": float(batch.weight),
                "evaluate_only": bool(batch.evaluate_only),
                "is_surface": bool(meta.is_surface),
                "y": [],
                "h": [],
                "sigma": [],
                "lat": [],
                "lon": [],
                "time_utc": [],
            },
        )
        m = np.asarray(jax.device_get(batch.mask), dtype=np.bool_).ravel()
        if not np.any(m):
            return
        rec["y"].append(np.asarray(jax.device_get(batch.y), dtype=np.float64).ravel()[m])
        rec["h"].append(np.asarray(h_vals, dtype=np.float64).ravel()[m])
        rec["sigma"].append(np.asarray(jax.device_get(batch.sigma), dtype=np.float64).ravel()[m])
        rec["lat"].append(np.asarray(meta.lat, dtype=np.float64).ravel()[m])
        rec["lon"].append(np.asarray(meta.lon, dtype=np.float64).ravel()[m])
        rec["time_utc"].append(np.asarray(meta.time_utc, dtype=np.float64).ravel()[m])

    def summarize(self) -> dict[str, Any]:
        """Compute summary metrics per product, including day/night splits for surface products."""
        products_out: dict[str, Any] = {}
        total_cost = 0.0
        for prod, rec in sorted(self._records.items()):
            y_all = np.concatenate(rec["y"]) if rec["y"] else np.zeros((0,), dtype=np.float64)
            h_all = np.concatenate(rec["h"]) if rec["h"] else np.zeros((0,), dtype=np.float64)
            s_all = np.concatenate(rec["sigma"]) if rec["sigma"] else np.zeros((0,), dtype=np.float64)
            w = float(rec["weight"])
            eval_only = bool(rec.get("evaluate_only", False))
            cost_w = 0.0 if eval_only else w
            metrics = compute_obs_metrics(y_all, h_all, sigma=s_all, weight=cost_w)
            metrics["units"] = rec["units"]
            metrics["weight"] = w
            metrics["evaluate_only"] = eval_only
            if not eval_only:
                total_cost += float(metrics["cost"] or 0.0)

            if rec["is_surface"]:
                lat_all = np.concatenate(rec["lat"]) if rec["lat"] else np.zeros((0,), dtype=np.float64)
                lon_all = np.concatenate(rec["lon"]) if rec["lon"] else np.zeros((0,), dtype=np.float64)
                t_all = (
                    np.concatenate(rec["time_utc"])
                    if rec["time_utc"]
                    else np.zeros((0,), dtype=np.float64)
                )
                # Evaluate solar elevation at midpoint of the hour [t, t + 3600)
                elev = solar_elevation_deg(lat_all, lon_all, t_all + 1800.0)
                day_mask = np.isfinite(elev) & (elev > 0.0)
                night_mask = np.isfinite(elev) & (elev <= 0.0)
                metrics["day"] = compute_obs_metrics(
                    y_all[day_mask], h_all[day_mask], sigma=s_all[day_mask], weight=cost_w
                )
                metrics["night"] = compute_obs_metrics(
                    y_all[night_mask], h_all[night_mask], sigma=s_all[night_mask], weight=cost_w
                )
            products_out[prod] = metrics

        return {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "total_cost": total_cost,
            "products": products_out,
        }

    def write_summary(self, out_dir: str | Path) -> Path:
        """Write ``<out_dir>/obs_summary.json`` and return its path."""
        target = Path(out_dir) / "obs_summary.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summarize()
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return target
