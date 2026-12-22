"""Observation data readers for CMAQ-JAX preprocessing."""

from __future__ import annotations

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
    "TROPOMIHCHOPixels",
    "TROPOMINO2Pixels",
    "aqs_gmt_to_utc_epoch",
    "aqs_local_to_utc_epoch",
    "build_aqs_hourly_operators",
    "build_tropomi_hcho_hour_operator",
    "build_tropomi_no2_hour_operator",
    "compute_tropomi_hcho_ak_and_offset",
    "compute_tropomi_no2_ak_trop",
    "map_utc_to_model_hour",
    "read_aqs_csv_file",
    "read_aqs_directory",
    "read_tropomi_hcho_directory",
    "read_tropomi_hcho_file",
    "read_tropomi_no2_directory",
    "read_tropomi_no2_file",
]
