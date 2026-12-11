"""Tests for YAML/JSON configuration loading, CLI precedence, and bundled config templates."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from cmaq_jax.config import (
    load_config_file,
    parse_args_with_config,
    save_resolved_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_bundled_parity_yaml_valid_for_all_four_scripts():
    cfg_path = REPO_ROOT / "configs" / "12se1_cmaq_v6.0_benchmark_parity.yaml"
    assert cfg_path.is_file()

    pre_mod = _load_script_module("scripts/preprocess_12se1.py", "_test_pre_cfg")
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_cfg")
    eval_mod = _load_script_module("scripts/evaluate_12se1.py", "_test_eval_cfg")
    ver_mod = _load_script_module("scripts/verify_12se1_sensitivities.py", "_test_ver_cfg")

    pre_args = parse_args_with_config(
        pre_mod.build_arg_parser(),
        ["--config", str(cfg_path)],
        section="preprocess",
        required_fields=("input_dir", "output_dir"),
    )
    assert pre_args.depv_scheme == "stage"
    assert pre_args.online_aero_depv is True
    assert pre_args.enable_abflux is True
    assert pre_args.enable_wbdust is True
    assert pre_args.enable_pvo3 is True
    assert pre_args.dates == "2022-07-01,2022-07-02"

    run_args = parse_args_with_config(
        run_mod.build_arg_parser(),
        ["--config", str(cfg_path)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert run_args.mode == "forward"
    assert run_args.hours == 48
    assert run_args.enable_sfc_hono is True
    assert run_args.cmaq_iso_compat is True
    assert run_args.chem_chunk_size == 16384
    assert run_args.bundle_dir == Path("./data/bundle_12se1_48h")
    assert run_args.cache_dir == Path("./outputs/xla_cache")

    eval_args = parse_args_with_config(
        eval_mod.build_arg_parser(),
        ["--config", str(cfg_path)],
        section="evaluate",
        required_fields=("jax_dir", "ref_dir", "output_dir"),
    )
    assert eval_args.dates == "2022-07-01,2022-07-02"
    assert eval_args.bundle_dir == Path("./data/bundle_12se1_48h")

    ver_args = parse_args_with_config(
        ver_mod.build_arg_parser(),
        ["--config", str(cfg_path)],
        section="verify",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert ver_args.ctrl_species == "NO,NO2,SO2,NH3"
    assert ver_args.taylor_deltas == "-0.2,-0.5"
    assert ver_args.enable_sfc_hono is True
    assert ver_args.cmaq_iso_compat is True


def test_bundled_atlanta_adjoint_yaml():
    cfg_path = REPO_ROOT / "configs" / "12se1_atlanta_o3_adjoint.yaml"
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_atl_cfg")

    args = parse_args_with_config(
        run_mod.build_arg_parser(),
        ["--config", str(cfg_path)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert args.mode == "adjoint"
    assert args.start_hour == 0
    assert args.hours == 23
    assert args.enable_sfc_hono is True
    assert args.cmaq_iso_compat is True
    assert args.objective == "o3"
    assert args.receptor_y == 39
    assert args.receptor_x == 30
    assert args.receptor_radius == 2
    assert args.objective_hours == "15:23"
    assert args.spatial_controls is True
    assert args.ctrl_species == "NO,NO2,ISOP,TERP,FORM,OLE,TOL,XYLMN,NH3,SO2"


def test_bundled_atlanta_hvp_yaml():
    cfg_path = REPO_ROOT / "configs" / "12se1_atlanta_o3_hvp.yaml"
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_atl_hvp_cfg")

    args = parse_args_with_config(
        run_mod.build_arg_parser(),
        ["--config", str(cfg_path)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert args.mode == "hvp"
    assert args.precision == "fp64"
    assert args.start_hour == 15
    assert args.hours == 8
    assert args.resume_from == Path("./outputs/fwd_spinup_15h/restart_hour_0015.npz")
    assert args.enable_sfc_hono is True
    assert args.cmaq_iso_compat is True
    assert args.objective == "o3"
    assert args.objective_hours == "15:23"
    assert args.spatial_controls is True
    assert args.tangent_weights == "NO:1.0,NO2:1.0"


def test_json_config_cli_override_precedence_and_resolved_save(tmp_path: Path):
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_json_cfg")
    cfg_json = tmp_path / "case.json"
    cfg_json.write_text(
        json.dumps(
            {
                "bundle_dir": str(tmp_path / "bundle"),
                "output_dir": str(tmp_path / "out_cfg"),
                "mode": "forward",
                "hours": 24,
                "physics": {"cmaq_iso_compat": True},
                "sensitivity": {"ctrl_species": ["NO", "ISOP"]},
            }
        ),
        encoding="utf-8",
    )

    out_override = tmp_path / "out_cli"
    args = parse_args_with_config(
        run_mod.build_arg_parser(),
        [
            "--config",
            str(cfg_json),
            "--mode",
            "adjoint",
            "--hours",
            "3",
            "--no-cmaq-iso-compat",
            "--output-dir",
            str(out_override),
        ],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert args.mode == "adjoint"
    assert args.hours == 3
    assert args.output_dir == out_override
    assert args.cmaq_iso_compat is False
    assert args.ctrl_species == "NO,ISOP"

    resolved_path = save_resolved_config(out_override, section="run", args=args)
    saved = json.loads(resolved_path.read_text(encoding="utf-8"))
    assert saved["section"] == "run"
    assert saved["config_file"] == str(cfg_json)
    assert saved["options"]["mode"] == "adjoint"
    assert saved["options"]["hours"] == 3
    assert saved["options"]["cmaq_iso_compat"] is False


def test_config_validation_rejects_unknown_keys_bad_types_and_missing_required(tmp_path: Path):
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_err_cfg")

    bad_key_cfg = tmp_path / "bad_key.yaml"
    bad_key_cfg.write_text("run:\n  bundle_dir: ./b\n  output_dir: ./o\n  nonexistent_flag: 1\n")
    with pytest.raises(ValueError, match="Unknown config key"):
        parse_args_with_config(
            run_mod.build_arg_parser(),
            ["--config", str(bad_key_cfg)],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )

    bad_bool_cfg = tmp_path / "bad_bool.json"
    bad_bool_cfg.write_text(json.dumps({"cmaq_iso_compat": "yes"}))
    with pytest.raises(ValueError, match="expects a boolean"):
        parse_args_with_config(
            run_mod.build_arg_parser(),
            ["--config", str(bad_bool_cfg)],
            section="run",
        )

    bad_choice_cfg = tmp_path / "bad_choice.json"
    bad_choice_cfg.write_text(json.dumps({"mode": "invalid_mode"}))
    with pytest.raises(ValueError, match="allowed choices"):
        parse_args_with_config(
            run_mod.build_arg_parser(),
            ["--config", str(bad_choice_cfg)],
            section="run",
        )

    with pytest.raises(SystemExit):
        parse_args_with_config(
            run_mod.build_arg_parser(),
            [],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )

    bad_ext = tmp_path / "bad.toml"
    bad_ext.write_text("a = 1\n")
    with pytest.raises(ValueError, match="Unsupported config format"):
        load_config_file(bad_ext)


def test_yaml_preserves_unquoted_chemical_species_no(tmp_path: Path):
    """YAML 1.2 bool rules ensure unquoted `NO` (nitric oxide) is never parsed as False."""
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_no_cfg")
    cfg = tmp_path / "unquoted_no.yaml"
    cfg.write_text(
        "run:\n"
        "  bundle_dir: ./b\n"
        "  output_dir: ./o\n"
        "  ctrl_species: [NO, NO2, SO2, NH3]\n"
        "  cmaq_iso_compat: true\n"
    )
    args = parse_args_with_config(
        run_mod.build_arg_parser(),
        ["--config", str(cfg)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert args.ctrl_species == "NO,NO2,SO2,NH3"
    assert args.cmaq_iso_compat is True
