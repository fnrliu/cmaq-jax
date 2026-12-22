#!/usr/bin/env python3
"""Preprocess surface monitor (AQS) and satellite (TROPOMI NO2) observations into a CMAQ-JAX obs bundle.

Takes exactly one argument: a YAML/JSON configuration file (positional or
``--config CONFIG.yaml``) containing ``bundle_dir`` (or ``shared.bundle_dir``)
and an ``observations:`` block (§7 of ``docs/dev/OBS_OPERATOR_SPEC.md``).

Reads ``<bundle_dir>/grid.npz`` and hourly meteorology from
``<bundle_dir>/hourly/hour_XXXX.npz`` on CPU using pure NumPy (+ stdlib ``csv``
for AQS and optional ``netCDF4`` for TROPOMI), builds static-padded sparse
observation operators for every hour, and writes:
  - ``<obs_bundle_dir>/<product>/hour_XXXX.npz``
  - ``<obs_bundle_dir>/MANIFEST.txt``
  - ``<obs_bundle_dir>/resolved_config.json``
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from cmaq_jax.config import (
    KNOWN_SECTIONS,
    build_yaml_cli_parser,
    format_cmaq_jax_banner,
    load_config_file,
)
from cmaq_jax.io_cmaq import (
    ioapi_to_epoch_sec,
    load_grid_metadata,
    resolve_bundle_hour_timestamp,
)
from cmaq_jax.obs.batch import (
    IMPLEMENTED_PRODUCT_TYPES,
    ObservationsConfig,
    ObsProductConfig,
    pad_obs_batch,
    save_obs_hour_npz,
    write_obs_bundle_manifest,
)
from cmaq_jax.obs.grid_map import LCCProjection
from cmaq_jax.obs.readers.aod import (
    VIIRSAODPixels,
    build_aod_hour_operator,
    read_viirs_aod_directory,
)
from cmaq_jax.obs.readers.aqs import (
    build_aqs_hourly_operators,
    filter_and_average_aqs_records,
    map_utc_to_model_hour,
    read_aqs_directory,
)
from cmaq_jax.obs.readers.cris import (
    CrISNH3Soundings,
    build_cris_nh3_hour_operator,
    read_cris_nh3_directory,
)
from cmaq_jax.obs.readers.tempo import (
    TEMPOPixels,
    build_tempo_hour_operator,
    read_tempo_directory,
)
from cmaq_jax.obs.readers.tropomi import (
    TROPOMIHCHOPixels,
    TROPOMINO2Pixels,
    build_tropomi_hcho_hour_operator,
    build_tropomi_no2_hour_operator,
    read_tropomi_hcho_directory,
    read_tropomi_no2_directory,
)
from cmaq_jax.obs.vertical import (
    compute_interface_pressures,
    compute_layer_air_mass,
    compute_layer_air_mass_from_rhoj,
    crosscheck_air_mass,
    crosscheck_hydrostatic_pressure,
    extract_surface_pressure,
)


def _extract_obs_preprocess_config(
    raw: Mapping[str, Any],
    cfg_path: Path,
) -> tuple[Path, ObservationsConfig, bool]:
    """Resolve ``(bundle_dir, ObservationsConfig, compress)`` from standalone or unified YAML."""
    shared = raw.get("shared") or raw.get("common") or {}
    if shared and not isinstance(shared, Mapping):
        raise ValueError(f"'shared' section in {cfg_path} must be a mapping.")
    run_sec = raw.get("run") or {}
    if run_sec and not isinstance(run_sec, Mapping):
        raise ValueError(f"'run' section in {cfg_path} must be a mapping.")

    # Validate top-level keys for standalone observation configs
    is_multi_stage = any(k in raw for k in (*KNOWN_SECTIONS, "shared", "common"))
    if not is_multi_stage:
        allowed_top = {"bundle_dir", "observations", "compress"}
        unknown = sorted(str(k) for k in raw if str(k).strip().replace("-", "_") not in allowed_top)
        if unknown:
            raise ValueError(
                f"Unknown config key(s) in {cfg_path}: {unknown}. "
                f"Allowed top-level keys: {sorted(allowed_top)}."
            )

    bundle_dir_raw = raw.get("bundle_dir")
    if bundle_dir_raw is None and isinstance(shared, Mapping):
        bundle_dir_raw = shared.get("bundle_dir")
    if bundle_dir_raw is None and isinstance(run_sec, Mapping):
        bundle_dir_raw = run_sec.get("bundle_dir")
    if bundle_dir_raw is None:
        raise ValueError(
            f"Missing required 'bundle_dir' (top-level or under 'shared:') in {cfg_path}."
        )
    bundle_dir = Path(str(bundle_dir_raw)).expanduser()

    obs_raw = raw.get("observations")
    if obs_raw is None and isinstance(run_sec, Mapping):
        obs_raw = run_sec.get("observations")
    if obs_raw is None and isinstance(shared, Mapping):
        obs_raw = shared.get("observations")
    if obs_raw is None:
        raise ValueError(f"Missing required 'observations:' block in {cfg_path}.")
    obs_cfg = ObservationsConfig.from_mapping(obs_raw)
    if not obs_cfg.products:
        raise ValueError(f"'observations.products' must list at least one product in {cfg_path}.")

    compress_val = raw.get("compress", False)
    if not isinstance(compress_val, bool):
        raise ValueError(f"'compress' must be a boolean, got {compress_val!r}.")
    return bundle_dir, obs_cfg, compress_val


def _infer_bundle_grid_and_hours(
    bundle_dir: Path,
    grid_meta: Mapping[str, object],
) -> tuple[tuple[int, int, int], np.ndarray, np.ndarray | None]:
    """Return ``((nz, ny, nx), hour_start_epochs, msfd2)`` from the model bundle."""
    hourly_dir = bundle_dir / "hourly"
    hourly_files = sorted(hourly_dir.glob("hour_*.npz"))
    if not hourly_files:
        raise FileNotFoundError(f"No hourly bundle files found in {hourly_dir}.")

    with np.load(hourly_files[0]) as h0:
        nz, ny, nx = (int(v) for v in h0["temp"].shape)

    # Number of simulation hours: grid_meta['n_hours'] if present, else len(hourly_files)
    # Note: CMAQ-JAX bundles store N+1 hourly met frames (0..N) for N simulation hours when
    # n_hours is recorded in grid.npz, or N frames in minimal synthetic bundles.
    n_hours_meta = grid_meta.get("n_hours")
    if n_hours_meta is not None and int(n_hours_meta) > 0:  # type: ignore[arg-type]
        n_hours = int(n_hours_meta)  # type: ignore[arg-type]
    else:
        n_hours = len(hourly_files)

    epochs = np.empty((n_hours,), dtype=np.float64)
    for h in range(n_hours):
        ts = resolve_bundle_hour_timestamp(grid_meta, h)
        if ts is None:
            raise ValueError(
                f"Model bundle {bundle_dir}/grid.npz lacks valid sdate/stime or hour_jdate/hour_jtime "
                "timestamps required for observation time matching."
            )
        epochs[h] = float(ioapi_to_epoch_sec(ts[0], ts[1]))

    msfd2: np.ndarray | None = None
    with np.load(bundle_dir / "grid.npz") as gdata:
        if "msfd2" in gdata:
            msfd2 = np.asarray(gdata["msfd2"], dtype=np.float64)
    return (nz, ny, nx), epochs, msfd2


def _slice_tropomi_pixels(pix: TROPOMINO2Pixels, mask: np.ndarray) -> TROPOMINO2Pixels:
    """Subset a :class:`TROPOMINO2Pixels` object by a boolean index mask."""
    return TROPOMINO2Pixels(
        y=pix.y[mask],
        precision=pix.precision[mask],
        ak_total=pix.ak_total[mask],
        amf_trop=pix.amf_trop[mask],
        amf_total=pix.amf_total[mask],
        tropopause_idx=pix.tropopause_idx[mask],
        tm5_a=pix.tm5_a,
        tm5_b=pix.tm5_b,
        surface_pressure=pix.surface_pressure[mask],
        qa_value=pix.qa_value[mask],
        lat=pix.lat[mask],
        lon=pix.lon[mask],
        lat_corners=pix.lat_corners[mask],
        lon_corners=pix.lon_corners[mask],
        time_utc=pix.time_utc[mask],
        n_total_raw=int(np.sum(mask)),
        n_qa_rejected=0,
        precision_var=pix.precision_var,
    )


def _slice_tropomi_hcho_pixels(pix: TROPOMIHCHOPixels, mask: np.ndarray) -> TROPOMIHCHOPixels:
    """Subset a :class:`TROPOMIHCHOPixels` object by a boolean index mask."""
    return TROPOMIHCHOPixels(
        y=pix.y[mask],
        precision=pix.precision[mask],
        ak=pix.ak[mask],
        apriori_vmr=pix.apriori_vmr[mask],
        tropopause_idx=pix.tropopause_idx[mask],
        tm5_a=pix.tm5_a,
        tm5_b=pix.tm5_b,
        surface_pressure=pix.surface_pressure[mask],
        qa_value=pix.qa_value[mask],
        lat=pix.lat[mask],
        lon=pix.lon[mask],
        lat_corners=pix.lat_corners[mask],
        lon_corners=pix.lon_corners[mask],
        time_utc=pix.time_utc[mask],
        n_total_raw=int(np.sum(mask)),
        n_qa_rejected=0,
        precision_var=pix.precision_var,
    )


def _slice_viirs_aod_pixels(pix: VIIRSAODPixels, mask: np.ndarray) -> VIIRSAODPixels:
    """Subset a :class:`VIIRSAODPixels` object by a boolean index mask."""
    return VIIRSAODPixels(
        y=pix.y[mask],
        precision=pix.precision[mask],
        qa_flag=pix.qa_flag[mask],
        lat=pix.lat[mask],
        lon=pix.lon[mask],
        lat_corners=pix.lat_corners[mask],
        lon_corners=pix.lon_corners[mask],
        time_utc=pix.time_utc[mask],
        n_total_raw=int(np.sum(mask)),
        n_qa_rejected=0,
        aod_var=pix.aod_var,
        precision_var=pix.precision_var,
    )


def _slice_cris_soundings(snd: CrISNH3Soundings, mask: np.ndarray) -> CrISNH3Soundings:
    """Subset a :class:`CrISNH3Soundings` object by a boolean index mask."""
    return CrISNH3Soundings(
        x=snd.x[mask],
        xa=snd.xa[mask],
        ak=snd.ak[mask],
        obs_err=snd.obs_err[mask],
        pressure_pa=snd.pressure_pa[mask],
        signal_dof=snd.signal_dof[mask],
        lat=snd.lat[mask],
        lon=snd.lon[mask],
        time_utc=snd.time_utc[mask],
        target_id=snd.target_id[mask],
        n_total_raw=int(np.sum(mask)),
        n_qa_rejected=0,
        error_var=snd.error_var,
    )


def _slice_tempo_pixels(pix: TEMPOPixels, mask: np.ndarray) -> TEMPOPixels:
    """Subset a :class:`TEMPOPixels` object by a boolean index mask."""
    return TEMPOPixels(
        species=pix.species,
        y=pix.y[mask],
        precision=pix.precision[mask],
        scattering_weights=pix.scattering_weights[mask],
        amf=pix.amf[mask],
        eta_a_pa=pix.eta_a_pa,
        eta_b=pix.eta_b,
        surface_pressure=pix.surface_pressure[mask],
        tropopause_pressure=pix.tropopause_pressure[mask],
        quality_flag=pix.quality_flag[mask],
        lat=pix.lat[mask],
        lon=pix.lon[mask],
        lat_corners=pix.lat_corners[mask],
        lon_corners=pix.lon_corners[mask],
        time_utc=pix.time_utc[mask],
        n_total_raw=int(np.sum(mask)),
        n_qa_rejected=0,
        column_var=pix.column_var,
        uncertainty_var=pix.uncertainty_var,
    )


def _save_padded_product_hours(
    obs_bundle_dir: Path,
    hourly_ops: Sequence[Mapping[str, Any]],
    *,
    product_type: str,
    qa_rejection_fraction: float | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    compress: bool = False,
) -> dict[str, Any]:
    """Compute global ``(n_obs_max, n_nnz_max)``, pad all hours, and save ``hour_XXXX.npz``."""
    n_hours = len(hourly_ops)
    counts = [int(op["y"].size) for op in hourly_ops]
    nnzs = [int(op["row"].size) for op in hourly_ops]
    n_obs_max = max(1, max(counts) if counts else 0)
    n_nnz_max = max(1, max(nnzs) if nnzs else 0)

    prod_name = str(hourly_ops[0]["product"])
    units = str(hourly_ops[0]["units"])
    weight = float(hourly_ops[0]["weight"])

    prod_dir = obs_bundle_dir / prod_name
    prod_dir.mkdir(parents=True, exist_ok=True)
    for h, op in enumerate(hourly_ops):
        batch, meta = pad_obs_batch(
            y=op["y"],
            sigma=op["sigma"],
            row=op["row"],
            flat_idx=op["flat_idx"],
            w=op["w"],
            offset=op.get("offset"),
            n_obs_max=n_obs_max,
            n_nnz_max=n_nnz_max,
            product=prod_name,
            species_index=int(op["species_index"]),
            field_source=str(op["field_source"]),
            operator_kind=str(op["operator_kind"]),
            weight=weight,
            units=units,
            cris_ln_xa=op.get("cris_ln_xa"),
            cris_ak=op.get("cris_ak"),
            cris_col_w=op.get("cris_col_w"),
            cris_floor=float(op.get("cris_floor", 1.0e-6)),
            lat=op.get("lat"),
            lon=op.get("lon"),
            time_utc=op.get("time_utc"),
            cell_j=op.get("cell_j"),
            cell_i=op.get("cell_i"),
            n_pixels=op.get("n_pixels"),
            site_id=op.get("site_id"),
            is_surface=bool(op.get("is_surface", False)),
            as_jax=False,
        )
        save_obs_hour_npz(prod_dir / f"hour_{h:04d}.npz", batch, meta, compress=compress)

    info: dict[str, Any] = {
        "product": prod_name,
        "type": product_type,
        "units": units,
        "weight": weight,
        "counts_per_hour": counts,
        "total_obs": int(sum(counts)),
        "n_obs_max": n_obs_max,
        "n_nnz_max": n_nnz_max,
        "qa_rejection_fraction": qa_rejection_fraction,
    }
    if extra_meta:
        info.update(extra_meta)
    return info


def preprocess_observations(
    bundle_dir: Path,
    obs_cfg: ObservationsConfig,
    *,
    config_file: Path | None = None,
    compress: bool = False,
) -> dict[str, Any]:
    """Run CPU observation preprocessing and write ``obs_bundle_dir``."""
    t0 = time.perf_counter()
    grid_meta = load_grid_metadata(bundle_dir)
    grid_shape, hour_start_epochs, msfd2 = _infer_bundle_grid_and_hours(bundle_dir, grid_meta)
    nz, ny, nx = grid_shape
    n_hours = int(hour_start_epochs.size)
    proj = LCCProjection.from_grid_meta(grid_meta, ny=ny, nx=nx)

    x3face = np.asarray(grid_meta["x3face"], dtype=np.float64)
    vgtop = float(grid_meta.get("vgtop", 5000.0))  # type: ignore[arg-type]
    species_names = grid_meta.get("species_names")
    if species_names is None:
        raise ValueError(
            f"Model bundle {bundle_dir}/grid.npz lacks 'species_names' metadata; "
            "re-preprocess with current preprocess_cmaq.py."
        )
    species_index_map = {str(s): i for i, s in enumerate(species_names)}  # type: ignore[arg-type]
    nr_names = grid_meta.get("nr_names")
    nr_index_map = (
        {str(s): i for i, s in enumerate(nr_names)}  # type: ignore[arg-type]
        if nr_names is not None
        else {}
    )

    t_min_utc = float(hour_start_epochs[0])
    t_max_utc = float(hour_start_epochs[-1]) + 3600.0

    # Domain lat/lon bounding box with 1-deg margin for fast satellite pre-filtering
    lat_grid, lon_grid = proj.cell_center_latlon()
    lat_bounds = (float(np.min(lat_grid)) - 1.0, float(np.max(lat_grid)) + 1.0)
    lon_bounds = (float(np.min(lon_grid)) - 1.0, float(np.max(lon_grid)) + 1.0)

    products_info: list[dict[str, Any]] = []
    obs_dir = obs_cfg.obs_bundle_dir
    obs_dir.mkdir(parents=True, exist_ok=True)

    for prod in obs_cfg.products:
        if prod.type not in IMPLEMENTED_PRODUCT_TYPES:
            raise NotImplementedError(
                f"Observation product type {prod.type!r} is not implemented yet "
                f"(implemented: {sorted(IMPLEMENTED_PRODUCT_TYPES)})."
            )
        if prod.input_dir is None:
            raise ValueError(f"Product {prod.type!r} requires 'input_dir' for preprocessing.")

        if prod.type == "surface_aqs":
            sp_list = prod.species if prod.species else ("O3", "NO2", "CO", "SO2", "PM25")
            records, read_stats = read_aqs_directory(
                prod.input_dir,
                species=sp_list,
                include_non_frm_pm25=prod.include_non_frm_pm25,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
                drop_qualified=prod.drop_qualified,
            )
            abs_floor_cfg = prod.error.get("abs_floor") if isinstance(prod.error, Mapping) else None
            floor_overrides: dict[str, float] = {}
            if isinstance(abs_floor_cfg, Mapping):
                floor_overrides = {str(k).upper(): float(v) for k, v in abs_floor_cfg.items()}
            elif abs_floor_cfg is not None:
                floor_overrides = {str(s).upper(): float(abs_floor_cfg) for s in sp_list}
            merged_records, poc_filter_stats = filter_and_average_aqs_records(
                records,
                abs_floor_by_species=floor_overrides or None,
            )
            by_prod = build_aqs_hourly_operators(
                merged_records,
                proj=proj,
                hour_start_epochs=hour_start_epochs,
                species_list=sp_list,
                species_index_map=species_index_map,
                horizontal=prod.horizontal,
                boundary_cells=prod.boundary_cells,
                error_cfg=prod.error,
                weight=prod.weight,
            )
            for pname, h_ops in by_prod.items():
                info = _save_padded_product_hours(
                    obs_dir,
                    h_ops,
                    product_type="surface_aqs",
                    extra_meta={
                        "horizontal": prod.horizontal,
                        "boundary_cells": prod.boundary_cells,
                        "read_stats": read_stats,
                        "poc_filter_stats": poc_filter_stats,
                    },
                    compress=compress,
                )
                products_info.append(info)

        elif prod.type == "tropomi_no2":
            if "NO2" not in species_index_map:
                raise ValueError("Model bundle species_names lacks 'NO2' required for tropomi_no2.")
            no2_idx = int(species_index_map["NO2"])
            rel_repr = float(prod.error.get("rel_repr", 0.1))

            pixels = read_tropomi_no2_directory(
                prod.input_dir,
                qa_min=prod.qa_min,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
            )
            qa_rej_frac = (
                float(pixels.n_qa_rejected) / float(pixels.n_total_raw)
                if pixels.n_total_raw > 0
                else 0.0
            )
            h_idx_pix = map_utc_to_model_hour(pixels.time_utc, hour_start_epochs)

            hourly_ops: list[dict[str, Any]] = []
            max_air_mass_rel = 0.0
            max_psfc_rel = 0.0
            for h in range(n_hours):
                in_h = h_idx_pix == h
                if not np.any(in_h):
                    pix_h = _slice_tropomi_pixels(pixels, in_h)
                    # Build empty hour op without loading met
                    hourly_ops.append(
                        {
                            "y": np.zeros((0,), dtype=np.float64),
                            "sigma": np.zeros((0,), dtype=np.float64),
                            "row": np.zeros((0,), dtype=np.int32),
                            "flat_idx": np.zeros((0,), dtype=np.int32),
                            "w": np.zeros((0,), dtype=np.float64),
                            "offset": np.zeros((0,), dtype=np.float64),
                            "lat": np.zeros((0,), dtype=np.float64),
                            "lon": np.zeros((0,), dtype=np.float64),
                            "time_utc": np.zeros((0,), dtype=np.float64),
                            "cell_j": np.zeros((0,), dtype=np.int32),
                            "cell_i": np.zeros((0,), dtype=np.int32),
                            "n_pixels": np.zeros((0,), dtype=np.int32),
                            "site_id": np.zeros((0,), dtype=str),
                            "product": "tropomi_no2",
                            "species_index": no2_idx,
                            "field_source": "aconc",
                            "operator_kind": "linear",
                            "weight": float(prod.weight),
                            "units": "mol m^-2",
                            "is_surface": False,
                        }
                    )
                    continue

                pix_h = _slice_tropomi_pixels(pixels, in_h)
                hp = bundle_dir / "hourly" / f"hour_{h:04d}.npz"
                with np.load(hp) as hd:
                    zf = np.asarray(hd["zf"], dtype=np.float64) if "zf" in hd else None
                    airdens = np.asarray(hd["airdens"], dtype=np.float64) if "airdens" in hd else None
                    rhoj = np.asarray(hd["rhoj"], dtype=np.float64) if "rhoj" in hd else None
                    pres_atm = np.asarray(hd["pres"], dtype=np.float64) if "pres" in hd else None
                    h2o_ppmv = np.asarray(hd["h2o"], dtype=np.float64) if "h2o" in hd else None
                    prsfc = extract_surface_pressure(hd)

                air_mass = compute_layer_air_mass(
                    zf, airdens, rhoj=rhoj, x3face=x3face, msfd2=msfd2
                )
                if airdens is not None and zf is not None and rhoj is not None:
                    m_rj = compute_layer_air_mass_from_rhoj(rhoj, x3face, msfd2=msfd2)
                    chk_m = crosscheck_air_mass(air_mass, m_rj)
                    max_air_mass_rel = max(max_air_mass_rel, float(chk_m["max_layer_rel_diff"]))
                p_edges = compute_interface_pressures(
                    air_mass, vgtop=vgtop, h2o_ppmv=h2o_ppmv
                )
                if prsfc is not None:
                    chk_p = crosscheck_hydrostatic_pressure(
                        p_edges, prsfc_pa=prsfc, pres_atm=pres_atm
                    )
                    if chk_p["max_sfc_rel_diff"] is not None:
                        max_psfc_rel = max(max_psfc_rel, float(chk_p["max_sfc_rel_diff"]))

                op_h = build_tropomi_no2_hour_operator(
                    pix_h,
                    proj=proj,
                    air_mass_3d=air_mass,
                    p_edges_3d=p_edges,
                    no2_species_idx=no2_idx,
                    footprint=prod.footprint,
                    subsample_n=prod.subsample_n,
                    boundary_cells=prod.boundary_cells,
                    superobs=prod.superobs,
                    surface_handling=prod.surface_handling,
                    rel_repr=rel_repr,
                    weight=prod.weight,
                )
                hourly_ops.append(op_h)

            info = _save_padded_product_hours(
                obs_dir,
                hourly_ops,
                product_type="tropomi_no2",
                qa_rejection_fraction=qa_rej_frac,
                extra_meta={
                    "qa_min": prod.qa_min,
                    "precision_var": pixels.precision_var,
                    "footprint": prod.footprint,
                    "subsample_n": prod.subsample_n,
                    "superobs": prod.superobs,
                    "surface_handling": prod.surface_handling,
                    "boundary_cells": prod.boundary_cells,
                    "pixels_in_roi": pixels.n_total_raw,
                    "pixels_qa_rejected": pixels.n_qa_rejected,
                    "max_air_mass_crosscheck_rel_diff": max_air_mass_rel,
                    "max_hydrostatic_psfc_rel_diff": max_psfc_rel,
                },
                compress=compress,
            )
            products_info.append(info)

        elif prod.type == "aod":
            rel_repr = float(prod.error.get("rel_repr", 0.1))
            pixels_aod = read_viirs_aod_directory(
                prod.input_dir,
                qa_min=prod.qa_min,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
            )
            qa_rej_frac = (
                float(pixels_aod.n_qa_rejected) / float(pixels_aod.n_total_raw)
                if pixels_aod.n_total_raw > 0
                else 0.0
            )
            h_idx_pix = map_utc_to_model_hour(pixels_aod.time_utc, hour_start_epochs)

            hourly_ops = []
            for h in range(n_hours):
                in_h = h_idx_pix == h
                pix_h = _slice_viirs_aod_pixels(pixels_aod, in_h)
                op_h = build_aod_hour_operator(
                    pix_h,
                    proj=proj,
                    footprint=prod.footprint,
                    subsample_n=prod.subsample_n,
                    boundary_cells=prod.boundary_cells,
                    superobs=prod.superobs,
                    rel_repr=rel_repr,
                    weight=prod.weight,
                )
                hourly_ops.append(op_h)

            info = _save_padded_product_hours(
                obs_dir,
                hourly_ops,
                product_type="aod",
                qa_rejection_fraction=qa_rej_frac,
                extra_meta={
                    "qa_min": prod.qa_min,
                    "aod_var": pixels_aod.aod_var,
                    "precision_var": pixels_aod.precision_var,
                    "footprint": prod.footprint,
                    "subsample_n": prod.subsample_n,
                    "superobs": prod.superobs,
                    "boundary_cells": prod.boundary_cells,
                    "pixels_in_roi": pixels_aod.n_total_raw,
                    "pixels_qa_rejected": pixels_aod.n_qa_rejected,
                },
                compress=compress,
            )
            products_info.append(info)

        elif prod.type == "cris_nh3":
            if "NH3" in species_index_map:
                nh3_idx = int(species_index_map["NH3"])
                nh3_src = "aconc"
            elif "NH3" in nr_index_map:
                nh3_idx = int(nr_index_map["NH3"])
                nh3_src = "nr_aconc"
            else:
                raise ValueError(
                    "Model bundle lacks 'NH3' in both species_names and nr_names required for cris_nh3."
                )
            rel_repr = float(prod.error.get("rel_repr", 0.1))

            soundings = read_cris_nh3_directory(
                prod.input_dir,
                qa_min=prod.qa_min,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
            )
            qa_rej_frac = (
                float(soundings.n_qa_rejected) / float(soundings.n_total_raw)
                if soundings.n_total_raw > 0
                else 0.0
            )
            h_idx_snd = map_utc_to_model_hour(soundings.time_utc, hour_start_epochs)
            n_lev_cris = int(soundings.x.shape[1])

            hourly_ops = []
            for h in range(n_hours):
                in_h = h_idx_snd == h
                if not np.any(in_h):
                    hourly_ops.append(
                        {
                            "y": np.zeros((0,), dtype=np.float64),
                            "sigma": np.zeros((0,), dtype=np.float64),
                            "row": np.zeros((0,), dtype=np.int32),
                            "flat_idx": np.zeros((0,), dtype=np.int32),
                            "w": np.zeros((0,), dtype=np.float64),
                            "offset": np.zeros((0,), dtype=np.float64),
                            "cris_ln_xa": np.zeros((0, n_lev_cris), dtype=np.float64),
                            "cris_ak": np.zeros((0, n_lev_cris, n_lev_cris), dtype=np.float64),
                            "cris_col_w": np.zeros((0, n_lev_cris), dtype=np.float64),
                            "cris_floor": 1.0e-15,
                            "lat": np.zeros((0,), dtype=np.float64),
                            "lon": np.zeros((0,), dtype=np.float64),
                            "time_utc": np.zeros((0,), dtype=np.float64),
                            "cell_j": np.zeros((0,), dtype=np.int32),
                            "cell_i": np.zeros((0,), dtype=np.int32),
                            "n_pixels": np.zeros((0,), dtype=np.int32),
                            "site_id": np.zeros((0,), dtype=str),
                            "product": "cris_nh3",
                            "species_index": nh3_idx,
                            "field_source": nh3_src,
                            "operator_kind": "cris_log",
                            "weight": float(prod.weight),
                            "units": "ln(VMR)",
                            "is_surface": False,
                        }
                    )
                    continue

                snd_h = _slice_cris_soundings(soundings, in_h)
                hp = bundle_dir / "hourly" / f"hour_{h:04d}.npz"
                with np.load(hp) as hd:
                    if "pres" in hd:
                        p_mid_3d = np.asarray(hd["pres"], dtype=np.float64) * 101325.0
                    else:
                        zf = np.asarray(hd["zf"], dtype=np.float64) if "zf" in hd else None
                        airdens = np.asarray(hd["airdens"], dtype=np.float64) if "airdens" in hd else None
                        rhoj = np.asarray(hd["rhoj"], dtype=np.float64) if "rhoj" in hd else None
                        h2o_ppmv = np.asarray(hd["h2o"], dtype=np.float64) if "h2o" in hd else None
                        am = compute_layer_air_mass(zf, airdens, rhoj=rhoj, x3face=x3face, msfd2=msfd2)
                        pe = compute_interface_pressures(am, vgtop=vgtop, h2o_ppmv=h2o_ppmv)
                        p_mid_3d = 0.5 * (pe[:-1] + pe[1:])

                op_h = build_cris_nh3_hour_operator(
                    snd_h,
                    proj=proj,
                    p_mid_3d=p_mid_3d,
                    nh3_species_idx=nh3_idx,
                    field_source=nh3_src,
                    horizontal=prod.horizontal,
                    boundary_cells=prod.boundary_cells,
                    rel_repr=rel_repr,
                    weight=prod.weight,
                )
                hourly_ops.append(op_h)

            info = _save_padded_product_hours(
                obs_dir,
                hourly_ops,
                product_type="cris_nh3",
                qa_rejection_fraction=qa_rej_frac,
                extra_meta={
                    "qa_min_signal_dof": prod.qa_min,
                    "field_source": nh3_src,
                    "horizontal": prod.horizontal,
                    "boundary_cells": prod.boundary_cells,
                    "error_var": soundings.error_var,
                    "soundings_in_roi": soundings.n_total_raw,
                    "soundings_qa_rejected": soundings.n_qa_rejected,
                },
                compress=compress,
            )
            products_info.append(info)

        elif prod.type in ("tempo_no2", "tempo_hcho"):
            tempo_sp = "NO2" if prod.type == "tempo_no2" else "HCHO"
            cmaq_sp = "NO2" if tempo_sp == "NO2" else "FORM"
            if cmaq_sp not in species_index_map:
                raise ValueError(
                    f"Model bundle species_names lacks {cmaq_sp!r} required for {prod.type}."
                )
            sp_idx = int(species_index_map[cmaq_sp])
            rel_repr = float(prod.error.get("rel_repr", 0.1))

            pixels_tempo = read_tempo_directory(
                prod.input_dir,
                species=tempo_sp,
                qa_min=prod.qa_min,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
            )
            qa_rej_frac = (
                float(pixels_tempo.n_qa_rejected) / float(pixels_tempo.n_total_raw)
                if pixels_tempo.n_total_raw > 0
                else 0.0
            )
            h_idx_pix = map_utc_to_model_hour(pixels_tempo.time_utc, hour_start_epochs)

            hourly_ops = []
            max_air_mass_rel = 0.0
            max_psfc_rel = 0.0
            for h in range(n_hours):
                in_h = h_idx_pix == h
                if not np.any(in_h):
                    hourly_ops.append(
                        {
                            "y": np.zeros((0,), dtype=np.float64),
                            "sigma": np.zeros((0,), dtype=np.float64),
                            "row": np.zeros((0,), dtype=np.int32),
                            "flat_idx": np.zeros((0,), dtype=np.int32),
                            "w": np.zeros((0,), dtype=np.float64),
                            "offset": np.zeros((0,), dtype=np.float64),
                            "lat": np.zeros((0,), dtype=np.float64),
                            "lon": np.zeros((0,), dtype=np.float64),
                            "time_utc": np.zeros((0,), dtype=np.float64),
                            "cell_j": np.zeros((0,), dtype=np.int32),
                            "cell_i": np.zeros((0,), dtype=np.int32),
                            "n_pixels": np.zeros((0,), dtype=np.int32),
                            "site_id": np.zeros((0,), dtype=str),
                            "product": prod.type,
                            "species_index": sp_idx,
                            "field_source": "aconc",
                            "operator_kind": "linear",
                            "weight": float(prod.weight),
                            "units": "mol m^-2",
                            "is_surface": False,
                        }
                    )
                    continue

                pix_h = _slice_tempo_pixels(pixels_tempo, in_h)
                hp = bundle_dir / "hourly" / f"hour_{h:04d}.npz"
                with np.load(hp) as hd:
                    zf = np.asarray(hd["zf"], dtype=np.float64) if "zf" in hd else None
                    airdens = np.asarray(hd["airdens"], dtype=np.float64) if "airdens" in hd else None
                    rhoj = np.asarray(hd["rhoj"], dtype=np.float64) if "rhoj" in hd else None
                    pres_atm = np.asarray(hd["pres"], dtype=np.float64) if "pres" in hd else None
                    h2o_ppmv = np.asarray(hd["h2o"], dtype=np.float64) if "h2o" in hd else None
                    prsfc = extract_surface_pressure(hd)

                air_mass = compute_layer_air_mass(
                    zf, airdens, rhoj=rhoj, x3face=x3face, msfd2=msfd2
                )
                if airdens is not None and zf is not None and rhoj is not None:
                    m_rj = compute_layer_air_mass_from_rhoj(rhoj, x3face, msfd2=msfd2)
                    chk_m = crosscheck_air_mass(air_mass, m_rj)
                    max_air_mass_rel = max(max_air_mass_rel, float(chk_m["max_layer_rel_diff"]))
                p_edges = compute_interface_pressures(
                    air_mass, vgtop=vgtop, h2o_ppmv=h2o_ppmv
                )
                if prsfc is not None:
                    chk_p = crosscheck_hydrostatic_pressure(
                        p_edges, prsfc_pa=prsfc, pres_atm=pres_atm
                    )
                    if chk_p["max_sfc_rel_diff"] is not None:
                        max_psfc_rel = max(max_psfc_rel, float(chk_p["max_sfc_rel_diff"]))

                op_h = build_tempo_hour_operator(
                    pix_h,
                    proj=proj,
                    air_mass_3d=air_mass,
                    p_edges_3d=p_edges,
                    species_idx=sp_idx,
                    footprint=prod.footprint,
                    subsample_n=prod.subsample_n,
                    boundary_cells=prod.boundary_cells,
                    superobs=prod.superobs,
                    surface_handling=prod.surface_handling,
                    rel_repr=rel_repr,
                    weight=prod.weight,
                    product_name=prod.type,
                )
                hourly_ops.append(op_h)

            info = _save_padded_product_hours(
                obs_dir,
                hourly_ops,
                product_type=prod.type,
                qa_rejection_fraction=qa_rej_frac,
                extra_meta={
                    "qa_min": prod.qa_min,
                    "column_var": pixels_tempo.column_var,
                    "uncertainty_var": pixels_tempo.uncertainty_var,
                    "footprint": prod.footprint,
                    "subsample_n": prod.subsample_n,
                    "superobs": prod.superobs,
                    "surface_handling": prod.surface_handling,
                    "boundary_cells": prod.boundary_cells,
                    "pixels_in_roi": pixels_tempo.n_total_raw,
                    "pixels_qa_rejected": pixels_tempo.n_qa_rejected,
                    "max_air_mass_crosscheck_rel_diff": max_air_mass_rel,
                    "max_hydrostatic_psfc_rel_diff": max_psfc_rel,
                },
                compress=compress,
            )
            products_info.append(info)

        elif prod.type == "tropomi_hcho":
            if "FORM" not in species_index_map:
                raise ValueError("Model bundle species_names lacks 'FORM' required for tropomi_hcho.")
            form_idx = int(species_index_map["FORM"])
            rel_repr = float(prod.error.get("rel_repr", 0.1))

            pixels_hcho = read_tropomi_hcho_directory(
                prod.input_dir,
                qa_min=prod.qa_min,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
            )
            qa_rej_frac = (
                float(pixels_hcho.n_qa_rejected) / float(pixels_hcho.n_total_raw)
                if pixels_hcho.n_total_raw > 0
                else 0.0
            )
            h_idx_pix = map_utc_to_model_hour(pixels_hcho.time_utc, hour_start_epochs)

            hourly_ops = []
            max_air_mass_rel = 0.0
            max_psfc_rel = 0.0
            for h in range(n_hours):
                in_h = h_idx_pix == h
                if not np.any(in_h):
                    hourly_ops.append(
                        {
                            "y": np.zeros((0,), dtype=np.float64),
                            "sigma": np.zeros((0,), dtype=np.float64),
                            "row": np.zeros((0,), dtype=np.int32),
                            "flat_idx": np.zeros((0,), dtype=np.int32),
                            "w": np.zeros((0,), dtype=np.float64),
                            "offset": np.zeros((0,), dtype=np.float64),
                            "lat": np.zeros((0,), dtype=np.float64),
                            "lon": np.zeros((0,), dtype=np.float64),
                            "time_utc": np.zeros((0,), dtype=np.float64),
                            "cell_j": np.zeros((0,), dtype=np.int32),
                            "cell_i": np.zeros((0,), dtype=np.int32),
                            "n_pixels": np.zeros((0,), dtype=np.int32),
                            "site_id": np.zeros((0,), dtype=str),
                            "product": "tropomi_hcho",
                            "species_index": form_idx,
                            "field_source": "aconc",
                            "operator_kind": "linear",
                            "weight": float(prod.weight),
                            "units": "mol m^-2",
                            "is_surface": False,
                        }
                    )
                    continue

                pix_h = _slice_tropomi_hcho_pixels(pixels_hcho, in_h)
                hp = bundle_dir / "hourly" / f"hour_{h:04d}.npz"
                with np.load(hp) as hd:
                    zf = np.asarray(hd["zf"], dtype=np.float64) if "zf" in hd else None
                    airdens = np.asarray(hd["airdens"], dtype=np.float64) if "airdens" in hd else None
                    rhoj = np.asarray(hd["rhoj"], dtype=np.float64) if "rhoj" in hd else None
                    pres_atm = np.asarray(hd["pres"], dtype=np.float64) if "pres" in hd else None
                    h2o_ppmv = np.asarray(hd["h2o"], dtype=np.float64) if "h2o" in hd else None
                    prsfc = extract_surface_pressure(hd)

                air_mass = compute_layer_air_mass(
                    zf, airdens, rhoj=rhoj, x3face=x3face, msfd2=msfd2
                )
                if airdens is not None and zf is not None and rhoj is not None:
                    m_rj = compute_layer_air_mass_from_rhoj(rhoj, x3face, msfd2=msfd2)
                    chk_m = crosscheck_air_mass(air_mass, m_rj)
                    max_air_mass_rel = max(max_air_mass_rel, float(chk_m["max_layer_rel_diff"]))
                p_edges = compute_interface_pressures(
                    air_mass, vgtop=vgtop, h2o_ppmv=h2o_ppmv
                )
                if prsfc is not None:
                    chk_p = crosscheck_hydrostatic_pressure(
                        p_edges, prsfc_pa=prsfc, pres_atm=pres_atm
                    )
                    if chk_p["max_sfc_rel_diff"] is not None:
                        max_psfc_rel = max(max_psfc_rel, float(chk_p["max_sfc_rel_diff"]))

                op_h = build_tropomi_hcho_hour_operator(
                    pix_h,
                    proj=proj,
                    air_mass_3d=air_mass,
                    p_edges_3d=p_edges,
                    form_species_idx=form_idx,
                    footprint=prod.footprint,
                    subsample_n=prod.subsample_n,
                    boundary_cells=prod.boundary_cells,
                    superobs=prod.superobs,
                    surface_handling=prod.surface_handling,
                    rel_repr=rel_repr,
                    weight=prod.weight,
                )
                hourly_ops.append(op_h)

            info = _save_padded_product_hours(
                obs_dir,
                hourly_ops,
                product_type="tropomi_hcho",
                qa_rejection_fraction=qa_rej_frac,
                extra_meta={
                    "qa_min": prod.qa_min,
                    "precision_var": pixels_hcho.precision_var,
                    "footprint": prod.footprint,
                    "subsample_n": prod.subsample_n,
                    "superobs": prod.superobs,
                    "surface_handling": prod.surface_handling,
                    "boundary_cells": prod.boundary_cells,
                    "pixels_in_roi": pixels_hcho.n_total_raw,
                    "pixels_qa_rejected": pixels_hcho.n_qa_rejected,
                    "max_air_mass_crosscheck_rel_diff": max_air_mass_rel,
                    "max_hydrostatic_psfc_rel_diff": max_psfc_rel,
                },
                compress=compress,
            )
            products_info.append(info)

        elif prod.type == "aod":
            rel_repr = float(prod.error.get("rel_repr", 0.1))
            pixels_aod = read_viirs_aod_directory(
                prod.input_dir,
                qa_min=prod.qa_min,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
            )
            qa_rej_frac = (
                float(pixels_aod.n_qa_rejected) / float(pixels_aod.n_total_raw)
                if pixels_aod.n_total_raw > 0
                else 0.0
            )
            h_idx_pix = map_utc_to_model_hour(pixels_aod.time_utc, hour_start_epochs)

            hourly_ops = []
            for h in range(n_hours):
                in_h = h_idx_pix == h
                pix_h = _slice_viirs_aod_pixels(pixels_aod, in_h)
                op_h = build_aod_hour_operator(
                    pix_h,
                    proj=proj,
                    footprint=prod.footprint,
                    subsample_n=prod.subsample_n,
                    boundary_cells=prod.boundary_cells,
                    superobs=prod.superobs,
                    rel_repr=rel_repr,
                    weight=prod.weight,
                )
                hourly_ops.append(op_h)

            info = _save_padded_product_hours(
                obs_dir,
                hourly_ops,
                product_type="aod",
                qa_rejection_fraction=qa_rej_frac,
                extra_meta={
                    "qa_min": prod.qa_min,
                    "aod_var": pixels_aod.aod_var,
                    "precision_var": pixels_aod.precision_var,
                    "footprint": prod.footprint,
                    "subsample_n": prod.subsample_n,
                    "superobs": prod.superobs,
                    "boundary_cells": prod.boundary_cells,
                    "pixels_in_roi": pixels_aod.n_total_raw,
                    "pixels_qa_rejected": pixels_aod.n_qa_rejected,
                },
                compress=compress,
            )
            products_info.append(info)

        elif prod.type == "cris_nh3":
            if "NH3" in species_index_map:
                nh3_idx = int(species_index_map["NH3"])
                nh3_src = "aconc"
            elif "NH3" in nr_index_map:
                nh3_idx = int(nr_index_map["NH3"])
                nh3_src = "nr_aconc"
            else:
                raise ValueError(
                    "Model bundle lacks 'NH3' in both species_names and nr_names required for cris_nh3."
                )
            rel_repr = float(prod.error.get("rel_repr", 0.1))

            soundings = read_cris_nh3_directory(
                prod.input_dir,
                qa_min=prod.qa_min,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
            )
            qa_rej_frac = (
                float(soundings.n_qa_rejected) / float(soundings.n_total_raw)
                if soundings.n_total_raw > 0
                else 0.0
            )
            h_idx_snd = map_utc_to_model_hour(soundings.time_utc, hour_start_epochs)
            n_lev_cris = int(soundings.x.shape[1])

            hourly_ops = []
            for h in range(n_hours):
                in_h = h_idx_snd == h
                if not np.any(in_h):
                    hourly_ops.append(
                        {
                            "y": np.zeros((0,), dtype=np.float64),
                            "sigma": np.zeros((0,), dtype=np.float64),
                            "row": np.zeros((0,), dtype=np.int32),
                            "flat_idx": np.zeros((0,), dtype=np.int32),
                            "w": np.zeros((0,), dtype=np.float64),
                            "offset": np.zeros((0,), dtype=np.float64),
                            "cris_ln_xa": np.zeros((0, n_lev_cris), dtype=np.float64),
                            "cris_ak": np.zeros((0, n_lev_cris, n_lev_cris), dtype=np.float64),
                            "cris_col_w": np.zeros((0, n_lev_cris), dtype=np.float64),
                            "cris_floor": 1.0e-15,
                            "lat": np.zeros((0,), dtype=np.float64),
                            "lon": np.zeros((0,), dtype=np.float64),
                            "time_utc": np.zeros((0,), dtype=np.float64),
                            "cell_j": np.zeros((0,), dtype=np.int32),
                            "cell_i": np.zeros((0,), dtype=np.int32),
                            "n_pixels": np.zeros((0,), dtype=np.int32),
                            "site_id": np.zeros((0,), dtype=str),
                            "product": "cris_nh3",
                            "species_index": nh3_idx,
                            "field_source": nh3_src,
                            "operator_kind": "cris_log",
                            "weight": float(prod.weight),
                            "units": "ln(VMR)",
                            "is_surface": False,
                        }
                    )
                    continue

                snd_h = _slice_cris_soundings(soundings, in_h)
                hp = bundle_dir / "hourly" / f"hour_{h:04d}.npz"
                with np.load(hp) as hd:
                    if "pres" in hd:
                        p_mid_3d = np.asarray(hd["pres"], dtype=np.float64) * 101325.0
                    else:
                        zf = np.asarray(hd["zf"], dtype=np.float64) if "zf" in hd else None
                        airdens = np.asarray(hd["airdens"], dtype=np.float64) if "airdens" in hd else None
                        rhoj = np.asarray(hd["rhoj"], dtype=np.float64) if "rhoj" in hd else None
                        h2o_ppmv = np.asarray(hd["h2o"], dtype=np.float64) if "h2o" in hd else None
                        am = compute_layer_air_mass(zf, airdens, rhoj=rhoj, x3face=x3face, msfd2=msfd2)
                        pe = compute_interface_pressures(am, vgtop=vgtop, h2o_ppmv=h2o_ppmv)
                        p_mid_3d = 0.5 * (pe[:-1] + pe[1:])

                op_h = build_cris_nh3_hour_operator(
                    snd_h,
                    proj=proj,
                    p_mid_3d=p_mid_3d,
                    nh3_species_idx=nh3_idx,
                    field_source=nh3_src,
                    horizontal=prod.horizontal,
                    boundary_cells=prod.boundary_cells,
                    rel_repr=rel_repr,
                    weight=prod.weight,
                )
                hourly_ops.append(op_h)

            info = _save_padded_product_hours(
                obs_dir,
                hourly_ops,
                product_type="cris_nh3",
                qa_rejection_fraction=qa_rej_frac,
                extra_meta={
                    "qa_min_signal_dof": prod.qa_min,
                    "field_source": nh3_src,
                    "horizontal": prod.horizontal,
                    "boundary_cells": prod.boundary_cells,
                    "error_var": soundings.error_var,
                    "soundings_in_roi": soundings.n_total_raw,
                    "soundings_qa_rejected": soundings.n_qa_rejected,
                },
                compress=compress,
            )
            products_info.append(info)

        elif prod.type in ("tempo_no2", "tempo_hcho"):
            tempo_sp = "NO2" if prod.type == "tempo_no2" else "HCHO"
            cmaq_sp = "NO2" if tempo_sp == "NO2" else "FORM"
            if cmaq_sp not in species_index_map:
                raise ValueError(
                    f"Model bundle species_names lacks {cmaq_sp!r} required for {prod.type}."
                )
            sp_idx = int(species_index_map[cmaq_sp])
            rel_repr = float(prod.error.get("rel_repr", 0.1))

            pixels_tempo = read_tempo_directory(
                prod.input_dir,
                species=tempo_sp,
                qa_min=prod.qa_min,
                lat_bounds=lat_bounds,
                lon_bounds=lon_bounds,
                t_min_utc=t_min_utc,
                t_max_utc=t_max_utc,
            )
            qa_rej_frac = (
                float(pixels_tempo.n_qa_rejected) / float(pixels_tempo.n_total_raw)
                if pixels_tempo.n_total_raw > 0
                else 0.0
            )
            h_idx_pix = map_utc_to_model_hour(pixels_tempo.time_utc, hour_start_epochs)

            hourly_ops = []
            max_air_mass_rel = 0.0
            max_psfc_rel = 0.0
            for h in range(n_hours):
                in_h = h_idx_pix == h
                if not np.any(in_h):
                    hourly_ops.append(
                        {
                            "y": np.zeros((0,), dtype=np.float64),
                            "sigma": np.zeros((0,), dtype=np.float64),
                            "row": np.zeros((0,), dtype=np.int32),
                            "flat_idx": np.zeros((0,), dtype=np.int32),
                            "w": np.zeros((0,), dtype=np.float64),
                            "offset": np.zeros((0,), dtype=np.float64),
                            "lat": np.zeros((0,), dtype=np.float64),
                            "lon": np.zeros((0,), dtype=np.float64),
                            "time_utc": np.zeros((0,), dtype=np.float64),
                            "cell_j": np.zeros((0,), dtype=np.int32),
                            "cell_i": np.zeros((0,), dtype=np.int32),
                            "n_pixels": np.zeros((0,), dtype=np.int32),
                            "site_id": np.zeros((0,), dtype=str),
                            "product": prod.type,
                            "species_index": sp_idx,
                            "field_source": "aconc",
                            "operator_kind": "linear",
                            "weight": float(prod.weight),
                            "units": "mol m^-2",
                            "is_surface": False,
                        }
                    )
                    continue

                pix_h = _slice_tempo_pixels(pixels_tempo, in_h)
                hp = bundle_dir / "hourly" / f"hour_{h:04d}.npz"
                with np.load(hp) as hd:
                    zf = np.asarray(hd["zf"], dtype=np.float64) if "zf" in hd else None
                    airdens = np.asarray(hd["airdens"], dtype=np.float64) if "airdens" in hd else None
                    rhoj = np.asarray(hd["rhoj"], dtype=np.float64) if "rhoj" in hd else None
                    pres_atm = np.asarray(hd["pres"], dtype=np.float64) if "pres" in hd else None
                    h2o_ppmv = np.asarray(hd["h2o"], dtype=np.float64) if "h2o" in hd else None
                    prsfc = extract_surface_pressure(hd)

                air_mass = compute_layer_air_mass(
                    zf, airdens, rhoj=rhoj, x3face=x3face, msfd2=msfd2
                )
                if airdens is not None and zf is not None and rhoj is not None:
                    m_rj = compute_layer_air_mass_from_rhoj(rhoj, x3face, msfd2=msfd2)
                    chk_m = crosscheck_air_mass(air_mass, m_rj)
                    max_air_mass_rel = max(max_air_mass_rel, float(chk_m["max_layer_rel_diff"]))
                p_edges = compute_interface_pressures(
                    air_mass, vgtop=vgtop, h2o_ppmv=h2o_ppmv
                )
                if prsfc is not None:
                    chk_p = crosscheck_hydrostatic_pressure(
                        p_edges, prsfc_pa=prsfc, pres_atm=pres_atm
                    )
                    if chk_p["max_sfc_rel_diff"] is not None:
                        max_psfc_rel = max(max_psfc_rel, float(chk_p["max_sfc_rel_diff"]))

                op_h = build_tempo_hour_operator(
                    pix_h,
                    proj=proj,
                    air_mass_3d=air_mass,
                    p_edges_3d=p_edges,
                    species_idx=sp_idx,
                    footprint=prod.footprint,
                    subsample_n=prod.subsample_n,
                    boundary_cells=prod.boundary_cells,
                    superobs=prod.superobs,
                    surface_handling=prod.surface_handling,
                    rel_repr=rel_repr,
                    weight=prod.weight,
                    product_name=prod.type,
                )
                hourly_ops.append(op_h)

            info = _save_padded_product_hours(
                obs_dir,
                hourly_ops,
                product_type=prod.type,
                qa_rejection_fraction=qa_rej_frac,
                extra_meta={
                    "qa_min": prod.qa_min,
                    "column_var": pixels_tempo.column_var,
                    "uncertainty_var": pixels_tempo.uncertainty_var,
                    "footprint": prod.footprint,
                    "subsample_n": prod.subsample_n,
                    "superobs": prod.superobs,
                    "surface_handling": prod.surface_handling,
                    "boundary_cells": prod.boundary_cells,
                    "pixels_in_roi": pixels_tempo.n_total_raw,
                    "pixels_qa_rejected": pixels_tempo.n_qa_rejected,
                    "max_air_mass_crosscheck_rel_diff": max_air_mass_rel,
                    "max_hydrostatic_psfc_rel_diff": max_psfc_rel,
                },
                compress=compress,
            )
            products_info.append(info)

    manifest_path, resolved_path = write_obs_bundle_manifest(
        obs_dir,
        model_bundle_dir=bundle_dir,
        grid_meta=grid_meta,
        grid_shape=grid_shape,
        n_hours=n_hours,
        products_info=products_info,
        config_file=config_file,
    )
    elapsed = time.perf_counter() - t0
    return {
        "obs_bundle_dir": str(obs_dir),
        "manifest_path": str(manifest_path),
        "resolved_config_path": str(resolved_path),
        "n_hours": n_hours,
        "grid_shape": list(grid_shape),
        "products": products_info,
        "elapsed_s": elapsed,
    }


def main(argv: Sequence[str] | str | Path | None = None) -> dict[str, Any]:
    if isinstance(argv, (str, Path)):
        argv_list: Sequence[str] | None = [str(argv)]
    else:
        argv_list = argv

    cli_parser = build_yaml_cli_parser(
        description="Preprocess surface and satellite observations into a CMAQ-JAX obs bundle.",
        section="observations",
        template_hint="configs/obs_12se1.yaml",
    )
    cli_args = cli_parser.parse_args(argv_list)
    if cli_args.config_pos is not None and cli_args.config_opt is not None:
        cli_parser.error("Specify the config file either positionally or via --config, not both.")
    cfg_path = cli_args.config_opt if cli_args.config_opt is not None else cli_args.config_pos
    if cfg_path is None:
        cli_parser.error(
            "A YAML/JSON configuration file is required (e.g. `CONFIG.yaml` or `--config CONFIG.yaml`)."
        )

    raw = load_config_file(cfg_path)
    bundle_dir, obs_cfg, compress = _extract_obs_preprocess_config(raw, cfg_path)

    print(format_cmaq_jax_banner("Observation Operator Preprocessor (CPU)"), flush=True)
    print(f"Config       : {cfg_path}", flush=True)
    print(f"Model bundle : {bundle_dir}", flush=True)
    print(f"Obs bundle   : {obs_cfg.obs_bundle_dir}", flush=True)

    summary = preprocess_observations(
        bundle_dir,
        obs_cfg,
        config_file=cfg_path,
        compress=compress,
    )
    print(f"Preprocessed {summary['n_hours']} hours in {summary['elapsed_s']:.2f}s:", flush=True)
    for p in summary["products"]:
        qa_s = (
            f" | qa_rej={100.0 * float(p['qa_rejection_fraction']):.1f}%"
            if p.get("qa_rejection_fraction") is not None
            else ""
        )
        print(
            f"  - {p['product']:18s} | total={p['total_obs']:6d} | "
            f"n_obs_max={p['n_obs_max']:4d} | n_nnz_max={p['n_nnz_max']:6d}{qa_s}",
            flush=True,
        )
    print(f"Manifest     : {summary['manifest_path']}", flush=True)
    return summary


if __name__ == "__main__":
    main()
