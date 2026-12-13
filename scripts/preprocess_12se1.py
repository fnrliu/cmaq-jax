#!/usr/bin/env python3
"""Backward-compatible ``12SE1`` wrapper delegating to ``scripts/preprocess_cmaq.py``.

Preserves all existing ``12SE1`` CLI flags, defaults (``--dates 2022-07-01,2022-07-02``),
and Python module exports (``build_arg_parser``, ``discover_12se1_inputs``,
``validate_and_summarize_bundle``, ``main``) used by Colab notebooks, YAML configs,
and ``tests/test_12se1_cli.py``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
from pathlib import Path
from typing import Sequence


def _load_preprocess_cmaq():
    sibling = Path(__file__).resolve().with_name("preprocess_cmaq.py")
    spec = importlib.util.spec_from_file_location("_cmaq_jax_preprocess_cmaq", sibling)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CORE = _load_preprocess_cmaq()

_DEFAULT_12SE1_DATES: str = "2022-07-01,2022-07-02"
validate_and_summarize_bundle = _CORE.validate_and_summarize_bundle
_parse_dates = _CORE._parse_dates


def discover_12se1_inputs(
    input_dir: Path,
    dates: Sequence[datetime],
    *,
    mech: str = "cb6r5_ae7_aq",
    icon_override: Path | None = None,
    bcon_override: Path | None = None,
    ocean_override: Path | None = None,
    beis_override: Path | None = None,
    lufrac_override: Path | None = None,
    ltng_data_override: list[Path] | None = None,
    ltng_parms_override: Path | None = None,
    e2c_soil_override: Path | None = None,
    e2c_chem_override: list[Path] | None = None,
    e2c_lu_override: Path | None = None,
    pv_avg_override: Path | None = None,
    npv_avg_override: Path | None = None,
) -> dict[str, object]:
    """Auto-discover raw EPA CMAQ v6.0 ``12SE1`` files under ``input_dir``."""
    return _CORE.discover_cmaq_inputs(
        input_dir,
        dates,
        domain="12SE1",
        mech=mech,
        icon_override=icon_override,
        bcon_override=bcon_override,
        ocean_override=ocean_override,
        beis_override=beis_override,
        lufrac_override=lufrac_override,
        ltng_data_override=ltng_data_override,
        ltng_parms_override=ltng_parms_override,
        e2c_soil_override=e2c_soil_override,
        e2c_chem_override=e2c_chem_override,
        e2c_lu_override=e2c_lu_override,
        pv_avg_override=pv_avg_override,
        npv_avg_override=npv_avg_override,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build argument parser with ``12SE1`` default dates for backward compatibility."""
    return _CORE.build_arg_parser(default_dates=_DEFAULT_12SE1_DATES)


def main(argv: Sequence[str] | str | Path | None = None) -> dict[str, object]:
    """Run ``preprocess_cmaq`` with ``12SE1`` default dates (YAML config driven)."""
    return _CORE.main(argv, default_dates=_DEFAULT_12SE1_DATES)


if __name__ == "__main__":
    main()
