"""Observation data readers for CMAQ-JAX preprocessing."""

from __future__ import annotations

from .aod import (
    VIIRSAODPixels,
    build_aod_hour_operator,
    read_viirs_aod_directory,
    read_viirs_aod_file,
    swath_centers_to_corners,
    tai93_to_utc_epoch,
)
from .aqs import (
    AQS_SPECIES_SPEC,
    AQSRecord,
    aqs_gmt_to_utc_epoch,
    aqs_local_to_utc_epoch,
    build_aqs_hourly_operators,
    filter_and_average_aqs_records,
    map_utc_to_model_hour,
    read_aqs_csv_file,
    read_aqs_directory,
)
from .cris import (
    DEFAULT_CRIS_FLOOR_VMR,
    CrISNH3Soundings,
    build_cris_nh3_hour_operator,
    compute_cris_rvmr_weights_and_obs,
    read_cris_nh3_directory,
    read_cris_nh3_file,
)
from .tropomi import (
    TROPOMIHCHOPixels,
    TROPOMINO2Pixels,
    build_tropomi_hcho_hour_operator,
    build_tropomi_no2_hour_operator,
    compute_tropomi_hcho_ak_and_offset,
    compute_tropomi_no2_ak_trop,
    read_tropomi_hcho_directory,
    read_tropomi_hcho_file,
    read_tropomi_no2_directory,
    read_tropomi_no2_file,
)

__all__ = [
    "AQS_SPECIES_SPEC",
    "AQSRecord",
    "CrISNH3Soundings",
    "DEFAULT_CRIS_FLOOR_VMR",
    "TROPOMIHCHOPixels",
    "TROPOMINO2Pixels",
    "VIIRSAODPixels",
    "aqs_gmt_to_utc_epoch",
    "aqs_local_to_utc_epoch",
    "build_aod_hour_operator",
    "build_aqs_hourly_operators",
    "build_cris_nh3_hour_operator",
    "build_tropomi_hcho_hour_operator",
    "build_tropomi_no2_hour_operator",
    "compute_cris_rvmr_weights_and_obs",
    "compute_tropomi_hcho_ak_and_offset",
    "compute_tropomi_no2_ak_trop",
    "map_utc_to_model_hour",
    "read_aqs_csv_file",
    "read_aqs_directory",
    "read_cris_nh3_directory",
    "read_cris_nh3_file",
    "read_tropomi_hcho_directory",
    "read_tropomi_hcho_file",
    "read_tropomi_no2_directory",
    "read_tropomi_no2_file",
    "read_viirs_aod_directory",
    "read_viirs_aod_file",
    "swath_centers_to_corners",
    "tai93_to_utc_epoch",
]
