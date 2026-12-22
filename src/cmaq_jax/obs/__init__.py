"""Observation operators, preprocessing, and cost functions for CMAQ-JAX.

Maps CMAQ-JAX 3D model fields to surface monitor and satellite retrieval
observation spaces with static-shaped sparse operators for JIT/AD efficiency.
"""

from __future__ import annotations

from .batch import (
    ObsBatch,
    ObsBundleLoader,
    ObsHourMeta,
    ObsProductConfig,
    ObservationsConfig,
    pad_obs_batch,
    validate_obs_bundle_compatibility,
)
from .cost import (
    DEFAULT_SATELLITE_ABS_FLOOR,
    DEFAULT_SURFACE_ABS_FLOOR,
    ObsEvalAccumulator,
    compute_obs_equivalents,
    compute_satellite_sigma,
    compute_superob_sigma,
    compute_surface_sigma,
    make_obs_hour_loss,
    obs_batch_cost,
    obs_hour_loss,
    resolve_satellite_abs_floor,
    save_obs_equiv_hour,
)
from .grid_map import (
    REARTH_M,
    FootprintWeights,
    LCCProjection,
    PointWeights,
    compute_footprint_weights,
    compute_point_weights,
    superob_linear_rows,
)
from .operators import (
    apply_aod,
    apply_cris_log,
    apply_linear,
    apply_operator,
    apply_point,
)
from .vertical import (
    GRAV,
    M_AIR_KG_MOL,
    build_logp_interp_matrix,
    build_pressure_overlap_matrix,
    compute_interface_pressures,
    compute_layer_air_mass,
    compute_layer_air_mass_from_rhoj,
    crosscheck_air_mass,
    extract_surface_pressure,
    partial_column_mol_m2,
    tm5_midpoint_to_edges,
    tm5_pressure_edges,
)

__all__ = [
    "DEFAULT_SATELLITE_ABS_FLOOR",
    "DEFAULT_SURFACE_ABS_FLOOR",
    "FootprintWeights",
    "GRAV",
    "LCCProjection",
    "M_AIR_KG_MOL",
    "ObsBatch",
    "ObsBundleLoader",
    "ObsEvalAccumulator",
    "ObsHourMeta",
    "PointWeights",
    "REARTH_M",
    "apply_aod",
    "apply_cris_log",
    "apply_linear",
    "apply_operator",
    "apply_point",
    "build_logp_interp_matrix",
    "build_pressure_overlap_matrix",
    "compute_footprint_weights",
    "compute_interface_pressures",
    "compute_layer_air_mass",
    "compute_layer_air_mass_from_rhoj",
    "compute_obs_equivalents",
    "compute_point_weights",
    "compute_satellite_sigma",
    "compute_superob_sigma",
    "compute_surface_sigma",
    "crosscheck_air_mass",
    "extract_surface_pressure",
    "make_obs_hour_loss",
    "obs_batch_cost",
    "obs_hour_loss",
    "pad_obs_batch",
    "partial_column_mol_m2",
    "resolve_satellite_abs_floor",
    "save_obs_equiv_hour",
    "superob_linear_rows",
    "tm5_midpoint_to_edges",
    "tm5_pressure_edges",
    "validate_obs_bundle_compatibility",
]
