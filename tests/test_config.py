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
    parse_yaml_only_config,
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
    assert pre_args.enable_pvo3 is False  # CTM_PVO3=N, as in the EPA 12SE1 run script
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
    assert run_args.isorropia_reverse_bugfix is False
    assert run_args.disable_pvo3 is True  # PVO3 off, as in the EPA run script
    assert run_args.hadv_cfl == 0.95
    assert run_args.chem_chunk_size == "auto"
    assert run_args.aero_chunk_z == "auto"
    assert run_args.checkpoint_chunks == "auto"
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
    assert ver_args.isorropia_reverse_bugfix is False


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
    assert args.isorropia_reverse_bugfix is False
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
    assert args.isorropia_reverse_bugfix is False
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
                "physics": {"isorropia_reverse_bugfix": False},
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
            "--isorropia-reverse-bugfix",
            "--output-dir",
            str(out_override),
        ],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert args.mode == "adjoint"
    assert args.hours == 3
    assert args.output_dir == out_override
    assert args.isorropia_reverse_bugfix is True
    assert args.ctrl_species == "NO,ISOP"

    resolved_path = save_resolved_config(out_override, section="run", args=args)
    saved = json.loads(resolved_path.read_text(encoding="utf-8"))
    assert saved["section"] == "run"
    assert saved["config_file"] == str(cfg_json)
    assert saved["options"]["mode"] == "adjoint"
    assert saved["options"]["hours"] == 3
    assert saved["options"]["isorropia_reverse_bugfix"] is True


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
    bad_bool_cfg.write_text(json.dumps({"isorropia_reverse_bugfix": "yes"}))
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


def test_standalone_preprocess_and_run_yamls_and_yaml_only_cli(tmp_path: Path):
    """Standalone preprocess_12se1.yaml & run_12se1.yaml parse cleanly; YAML-only CLI rejects stray flags."""
    pre_mod = _load_script_module("scripts/preprocess_cmaq.py", "_test_pre_standalone_cfg")
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_standalone_cfg")

    pre_yaml = REPO_ROOT / "configs" / "preprocess_12se1.yaml"
    run_yaml = REPO_ROOT / "configs" / "run_12se1.yaml"
    assert pre_yaml.is_file() and run_yaml.is_file()

    # Positional config path works
    pre_args = parse_yaml_only_config(
        pre_mod.build_arg_parser(),
        [str(pre_yaml)],
        section="preprocess",
        required_fields=("output_dir",),
    )
    assert pre_args.new_start is True
    assert pre_args.icon is None and pre_args.cgrid is None
    assert pre_args.cmaq_restart_dir is None and pre_args.continue_from is None
    assert pre_args.depv_scheme == "stage"
    assert pre_args.enable_abflux is True

    # --config flag form also works
    run_args = parse_yaml_only_config(
        run_mod.build_arg_parser(),
        ["--config", str(run_yaml)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert run_args.mode == "forward"
    assert run_args.start_hour is None
    assert run_args.hours == 48
    assert run_args.isorropia_reverse_bugfix is False

    # Passing per-option CLI flags is rejected
    with pytest.raises(SystemExit):
        parse_yaml_only_config(
            run_mod.build_arg_parser(),
            [str(run_yaml), "--hours", "1"],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )

    # Missing config file argument is rejected
    with pytest.raises(SystemExit):
        parse_yaml_only_config(
            run_mod.build_arg_parser(),
            [],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )


def test_yaml_preserves_unquoted_chemical_species_no(tmp_path: Path):
    """YAML 1.2 bool rules ensure unquoted `NO` (nitric oxide) is never parsed as False."""
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_no_cfg")
    cfg = tmp_path / "unquoted_no.yaml"
    cfg.write_text(
        "run:\n"
        "  bundle_dir: ./b\n"
        "  output_dir: ./o\n"
        "  ctrl_species: [NO, NO2, SO2, NH3]\n"
        "  isorropia_reverse_bugfix: false\n"
    )
    args = parse_args_with_config(
        run_mod.build_arg_parser(),
        ["--config", str(cfg)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert args.ctrl_species == "NO,NO2,SO2,NH3"
    assert args.isorropia_reverse_bugfix is False


def test_positive_boolean_aliases_and_conflict_rejection(tmp_path: Path):
    """Positive CMAQ-style YAML flags map cleanly, legacy disable_* stays compatible, and conflicts fail."""
    pre_mod = _load_script_module("scripts/preprocess_cmaq.py", "_test_pre_pos_cfg")
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_pos_cfg")

    pre_pos = tmp_path / "pre_pos.yaml"
    pre_pos.write_text(
        "input_dir: ./in\n"
        "output_dir: ./out\n"
        "deposition:\n"
        "  abflux: true\n"
        "  bidi_fert_nh3: false\n"
        "emissions:\n"
        "  beis4: false\n"
        "  soil_no: false\n"
        "  pt3d: true\n"
        "  ssemis: false\n"
        "  mgemis: false\n"
        "  ltng: false\n"
        "  wbdust: true\n"
        "  brown_veg: false\n"
        "  pvo3: true\n"
        "  cldproc: false\n"
    )
    pa = parse_yaml_only_config(pre_mod.build_arg_parser(), [str(pre_pos)], section="preprocess")
    assert pa.enable_abflux is True
    assert pa.no_bidi_fert_nh3 is True
    assert pa.disable_beis4 is True
    assert pa.disable_soil_no is True
    assert pa.disable_pt3d is False
    assert pa.pt3d_overrides is None  # `pt3d: true` must not leak into the stream list
    assert pa.disable_ssemis is True
    assert pa.disable_mgemis is True
    assert pa.disable_ltng is True
    assert pa.enable_wbdust is True
    assert pa.disable_brown_veg is True
    assert pa.enable_pvo3 is True
    assert pa.disable_cldproc is True

    # Conflicting positive + legacy key raises ValueError
    pre_conflict = tmp_path / "pre_conflict.yaml"
    pre_conflict.write_text(
        "input_dir: ./in\noutput_dir: ./out\nbeis4: true\ndisable_beis4: true\n"
    )
    with pytest.raises(ValueError, match="Conflicting config keys"):
        parse_yaml_only_config(pre_mod.build_arg_parser(), [str(pre_conflict)], section="preprocess")

    run_pos = tmp_path / "run_pos.yaml"
    run_pos.write_text(
        "bundle_dir: ./b\n"
        "output_dir: ./o\n"
        "physics:\n"
        "  aero: false\n"
        "  sfc_hono: true\n"
        "  cldproc: false\n"
        "advanced:\n"
        "  prefetch: false\n"
        "  checkpoint_chunks: false\n"
        "  checkpoint_operators: auto\n"
        "  chem_chunk_size: auto\n"
    )
    ra = parse_yaml_only_config(run_mod.build_arg_parser(), [str(run_pos)], section="run")
    assert ra.disable_aero is True
    assert ra.enable_sfc_hono is True
    assert ra.disable_cldproc is True
    assert ra.no_prefetch is True
    assert ra.checkpoint_chunks is False
    assert ra.checkpoint_operators == "auto"
    assert ra.chem_chunk_size == "auto"

    # Legacy no_checkpoint_chunks=true translates to checkpoint_chunks=False
    run_leg = tmp_path / "run_leg.yaml"
    run_leg.write_text("bundle_dir: ./b\noutput_dir: ./o\nno_checkpoint_chunks: true\n")
    rl = parse_yaml_only_config(run_mod.build_arg_parser(), [str(run_leg)], section="run")
    assert rl.checkpoint_chunks is False


def test_hardware_auto_chunk_profile_continuous_scaling_and_overrides():
    """Continuous memory-budget auto-chunking scales smoothly through H200/B200, large domains, and overrides."""
    from cmaq_jax.hardware import (
        HardwareInfo,
        _parse_vram_gb_from_device_kind,
        format_auto_chunk_summary,
        resolve_auto_chunk_profile,
    )

    assert _parse_vram_gb_from_device_kind("NVIDIA H200") == 141.0
    assert _parse_vram_gb_from_device_kind("NVIDIA B200") == 192.0
    assert _parse_vram_gb_from_device_kind("NVIDIA H100 NVL") == 94.0

    t4 = HardwareInfo(platform="gpu", device_kind="Tesla T4", vram_gb=15.0, cpu_ram_gb=12.0, cpu_count=2)
    l4 = HardwareInfo(platform="gpu", device_kind="NVIDIA L4", vram_gb=22.5, cpu_ram_gb=50.0, cpu_count=12)
    a100_40 = HardwareInfo(platform="gpu", device_kind="NVIDIA A100-PCIE-40GB", vram_gb=40.0, cpu_ram_gb=128.0, cpu_count=32)
    h100_80 = HardwareInfo(platform="gpu", device_kind="NVIDIA H100 80GB HBM3", vram_gb=80.0, cpu_ram_gb=256.0, cpu_count=64)
    h200 = HardwareInfo(platform="gpu", device_kind="NVIDIA H200", vram_gb=141.0, cpu_ram_gb=512.0, cpu_count=96)
    b200 = HardwareInfo(platform="gpu", device_kind="NVIDIA B200", vram_gb=192.0, cpu_ram_gb=512.0, cpu_count=96)
    cpu = HardwareInfo(platform="cpu", device_kind="cpu", vram_gb=None, cpu_ram_gb=32.0, cpu_count=10)

    # 12SE1 (35x80x100) forward fp64 scales monotonically with VRAM
    fwd_profiles = [
        resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="forward", precision="fp64", hardware=hw)
        for hw in (t4, l4, a100_40, h100_80, h200, b200)
    ]
    for lo, hi in zip(fwd_profiles, fwd_profiles[1:]):
        assert lo.work_budget_gb < hi.work_budget_gb
        assert lo.chem_chunk_size <= hi.chem_chunk_size
        assert lo.aero_chunk_z <= hi.aero_chunk_z
        assert lo.phot_chunk_y <= hi.phot_chunk_y
        assert lo.cld_chunk_y <= hi.cld_chunk_y

    p_t4, p_l4, p_a100, p_h100, p_h200, p_b200 = fwd_profiles
    # Forward mode keeps no reverse tape, so rematerialization stays off even on small GPUs
    assert p_t4.checkpoint_chunks is False and p_t4.checkpoint_operators is False
    # Chemistry chunk = min(memory cap, ~18 cells per SM): L4 (58 SMs) -> 1024, H200 (132 SMs) -> 2368
    assert (p_l4.chem_chunk_size, p_l4.chem_chunk_basis) == (1024, "speed")
    assert (p_h200.chem_chunk_size, p_h200.chem_chunk_basis) == (2368, "speed")
    assert p_t4.chem_chunk_size < p_l4.chem_chunk_size < p_a100.chem_chunk_size < p_h100.chem_chunk_size
    assert p_h200.aero_chunk_z == 35 and p_h200.phot_chunk_y == 80
    assert p_h200.checkpoint_chunks is False and p_h200.checkpoint_operators is False
    assert "H200" in format_auto_chunk_summary(p_h200) and "budget=" in format_auto_chunk_summary(p_h200)

    # Mixed precision increases available chunks on constrained GPUs
    p_l4_mix = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="forward", precision="mixed", hardware=l4)
    assert p_l4_mix.chem_chunk_size >= p_l4.chem_chunk_size
    assert p_l4_mix.aero_chunk_z > p_l4.aero_chunk_z

    # Reverse AD (adjoint / hvp) enables rematerialization and uses the fitted compile model
    p_adj_a100 = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="adjoint", precision="fp64", hardware=a100_40)
    p_adj_h100 = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="adjoint", precision="fp64", hardware=h100_80)
    p_adj_h200 = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="adjoint", precision="fp64", hardware=h200)
    assert p_adj_h100.checkpoint_chunks is True and p_adj_h100.checkpoint_operators is True
    assert p_adj_a100.chem_chunk_size <= p_adj_h100.chem_chunk_size <= p_adj_h200.chem_chunk_size
    assert p_adj_a100.aero_chunk_z <= p_adj_h100.aero_chunk_z <= p_adj_h200.aero_chunk_z <= 7
    assert p_adj_a100.phot_chunk_y <= p_adj_h100.phot_chunk_y <= p_adj_h200.phot_chunk_y

    p_hvp_h100 = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="hvp", precision="fp64", hardware=h100_80)
    p_hvp_h200 = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="hvp", precision="fp64", hardware=h200)
    p_hvp_b200 = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="hvp", precision="fp64", hardware=b200)
    assert p_hvp_h100.checkpoint_chunks is True and p_hvp_h100.checkpoint_operators is True
    assert p_hvp_h100.chem_chunk_size <= p_hvp_h200.chem_chunk_size < p_hvp_b200.chem_chunk_size
    assert p_hvp_h100.aero_chunk_z <= p_hvp_h200.aero_chunk_z <= p_hvp_b200.aero_chunk_z <= 7
    assert p_hvp_h100.phot_chunk_y <= p_hvp_h200.phot_chunk_y <= p_hvp_b200.phot_chunk_y

    # Large CONUS domain (12US1: 35x299x459) scales down automatically and benefits smoothly from H200/B200
    p_conus_h100 = resolve_auto_chunk_profile(nz=35, ny=299, nx=459, mode="forward", precision="fp64", hardware=h100_80)
    p_conus_h200 = resolve_auto_chunk_profile(nz=35, ny=299, nx=459, mode="forward", precision="fp64", hardware=h200)
    p_conus_b200 = resolve_auto_chunk_profile(nz=35, ny=299, nx=459, mode="forward", precision="fp64", hardware=b200)
    assert p_conus_h100.aero_chunk_z < p_h100.aero_chunk_z
    assert p_conus_h100.phot_chunk_y < p_h100.phot_chunk_y
    assert p_conus_h100.checkpoint_chunks is False  # forward: no rematerialization
    assert p_conus_h100.chem_chunk_basis == "memory"  # 12US1 on 80 GB is memory-bound
    assert p_conus_h200.chem_chunk_size > p_conus_h100.chem_chunk_size
    assert p_conus_b200.phot_chunk_y > p_conus_h200.phot_chunk_y

    # Explicit user overrides always win over auto-detection (including 0 -> None / unchunked)
    p_ovr = resolve_auto_chunk_profile(
        nz=35, ny=80, nx=100, mode="forward", hardware=cpu,
        chem_chunk_size=1234, aero_chunk_z=0, checkpoint_chunks=True,
    )
    assert p_ovr.chem_chunk_size == 1234
    assert p_ovr.chem_chunk_basis == "user"
    assert p_ovr.aero_chunk_z is None
    assert p_ovr.checkpoint_chunks is True
    assert p_ovr.checkpoint_operators is False

    # Strict bool enforcement in resolve_auto_chunk_profile too
    with pytest.raises(ValueError, match="Expected YAML boolean"):
        resolve_auto_chunk_profile(nz=35, ny=80, nx=100, hardware=cpu, checkpoint_chunks="yes")

    # Balanced scan tightening eliminates heavy lax.scan padding waste and stays strictly monotonic
    import math
    from cmaq_jax.hardware import _tighten_axis_chunk, _tighten_cell_chunk

    for n in (35, 37, 80, 299):
        vals = [_tighten_axis_chunk(n, c) for c in range(1, n + 1)]
        for c_max, chosen in enumerate(vals, 1):
            assert 1 <= chosen <= c_max
        assert vals == sorted(vals)
    # Specifically verify no wasteful near-full chunks on 12SE1 (nz=35, ny=80)
    assert _tighten_axis_chunk(35, 34) == 18  # 2x18=36 (1 pad) instead of 2x34=68 (33 pad)
    assert _tighten_axis_chunk(35, 6) == 5    # exact divisor 7x5=35 (0 pad)
    assert _tighten_axis_chunk(35, 9) == 7    # exact divisor 5x7=35 (0 pad)
    assert _tighten_axis_chunk(80, 59) == 40  # exact divisor 2x40=80 (0 pad)
    assert _tighten_axis_chunk(299, 81) == 75 # 4x75=300 (1 pad) instead of 4x81=324 (25 pad)

    # All resolved GPU profiles keep lax.scan padding overhead tightly bounded
    for p in (*fwd_profiles, p_adj_h100, p_adj_h200, p_hvp_h100, p_hvp_h200, p_hvp_b200):
        n_cells = 35 * 80 * 100
        chem_pad = (math.ceil(n_cells / p.chem_chunk_size) * p.chem_chunk_size - n_cells) / n_cells
        aero_pad = (math.ceil(35 / p.aero_chunk_z) * p.aero_chunk_z - 35) / 35
        phot_pad = (math.ceil(80 / p.phot_chunk_y) * p.phot_chunk_y - 80) / 80
        assert chem_pad <= 0.02
        assert aero_pad <= 0.03
        assert phot_pad <= 0.05

    # Cell chunk tightening is monotonic and warp-aligned
    prev_c = 0
    for r in range(256, 33000, 127):
        c = _tighten_cell_chunk(280000, float(r), low=256, high=32768)
        assert c >= prev_c
        assert c % 64 == 0
        prev_c = c


def test_hardware_auto_chunk_cards_24_80_96_141_192_and_aero_divisors():
    """Auto-chunk profiles for 24, 80, 96, 141, and 192 GB cards enforce nz divisors and fitted reverse costs."""
    from cmaq_jax.hardware import (
        HardwareInfo,
        _largest_divisor_le,
        estimate_reverse_peak_gb,
        resolve_auto_chunk_profile,
    )

    valid_35 = {1, 5, 7, 35}
    valid_rev_35 = {1, 5, 7}
    for cap in range(1, 40):
        d = _largest_divisor_le(35, cap)
        assert d in valid_35 and d <= cap

    cards = [
        HardwareInfo(platform="gpu", device_kind="NVIDIA L4", vram_gb=24.0, cpu_ram_gb=64.0, cpu_count=12, sm_count=58),
        HardwareInfo(platform="gpu", device_kind="NVIDIA H100 80GB HBM3", vram_gb=80.0, cpu_ram_gb=256.0, cpu_count=64, sm_count=132),
        HardwareInfo(platform="gpu", device_kind="NVIDIA GH200 96GB", vram_gb=96.0, cpu_ram_gb=256.0, cpu_count=64, sm_count=132),
        HardwareInfo(platform="gpu", device_kind="NVIDIA H200", vram_gb=141.0, cpu_ram_gb=512.0, cpu_count=96, sm_count=132),
        HardwareInfo(platform="gpu", device_kind="NVIDIA B200", vram_gb=192.0, cpu_ram_gb=512.0, cpu_count=96, sm_count=148),
    ]

    for mode in ("forward", "adjoint", "hvp"):
        profiles = [
            resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode=mode, precision="fp64", hardware=hw)
            for hw in cards
        ]
        for p in profiles:
            allowed = valid_rev_35 if mode in ("adjoint", "hvp") else valid_35
            assert p.aero_chunk_z in allowed, (
                f"{mode} {p.hardware.vram_gb}GB picked {p.aero_chunk_z}, expected in {allowed}"
            )
        for lo, hi in zip(profiles, profiles[1:]):
            assert lo.chem_chunk_size <= hi.chem_chunk_size
            assert lo.aero_chunk_z <= hi.aero_chunk_z
            assert lo.phot_chunk_y <= hi.phot_chunk_y
            assert lo.cld_chunk_y <= hi.cld_chunk_y
        if mode in ("adjoint", "hvp"):
            for p in profiles:
                assert p.saved_steps_gb is not None and p.estimated_peak_gb is not None
                peak_chk, saved_chk, op_costs = estimate_reverse_peak_gb(
                    nz=35,
                    ny=80,
                    nx=100,
                    mode=mode,
                    precision="fp64",
                    chem_chunk_size=p.chem_chunk_size,
                    aero_chunk_z=p.aero_chunk_z,
                    phot_chunk_y=p.phot_chunk_y,
                    cld_chunk_y=p.cld_chunk_y,
                )
                assert p.saved_steps_gb == pytest.approx(saved_chk)
                assert p.estimated_peak_gb == pytest.approx(peak_chk)
                assert peak_chk == pytest.approx(saved_chk + max(op_costs.values()))

    # Reverse budget = 0.95 * bytes_limit; HVP base = 41.5 GiB calibrated to GPU runs; aero_z capped at 7
    adj_by_gb = {
        int(hw.vram_gb): resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="adjoint", precision="fp64", hardware=hw)
        for hw in cards
    }
    assert adj_by_gb[24].aero_chunk_z == 1
    assert adj_by_gb[80].aero_chunk_z == 7 and adj_by_gb[80].estimated_peak_gb < 0.95 * 80.0
    assert adj_by_gb[96].aero_chunk_z == 7 and adj_by_gb[141].aero_chunk_z == 7 and adj_by_gb[192].aero_chunk_z == 7

    # 24 GB HVP keeps chem_chunk_size floor of 1024 and warns instead of shrinking
    with pytest.warns(UserWarning, match="minimum chem_chunk_size=1024"):
        p_hvp_24 = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="hvp", precision="fp64", hardware=cards[0])
    assert p_hvp_24.chem_chunk_size == 1024
    assert p_hvp_24.aero_chunk_z == 1

    # 96 GB GH200 with 71.3 GiB JAX limit, 132 SMs, HVP -> chem between 1500 and 2000
    gh200_71 = HardwareInfo(
        platform="gpu",
        device_kind="NVIDIA GH200 480GB",
        vram_gb=71.3,
        vram_total_gb=95.58,
        cpu_ram_gb=480.0,
        cpu_count=72,
        sm_count=132,
        vram_source="cudart",
    )
    p_gh200_hvp = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="hvp", precision="fp64", hardware=gh200_71)
    assert 1500 < p_gh200_hvp.chem_chunk_size < 2000
    assert p_gh200_hvp.aero_chunk_z in valid_rev_35
    assert p_gh200_hvp.estimated_peak_gb <= 0.95 * 71.3

    # HVP across 80 / 96 / 141 / 192 GB fits inside 0.95 * limit with aero_z <= 7
    for hw in cards[1:]:
        p_hvp = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="hvp", precision="fp64", hardware=hw)
        assert p_hvp.aero_chunk_z == 7
        assert p_hvp.estimated_peak_gb <= 0.95 * hw.vram_gb

    # User-set non-divisor aero_chunk_z warns (does not raise) so archived v1.0.0 runs (aero_z=3) still run
    with pytest.warns(UserWarning, match="does not evenly divide nz=35"):
        p_user_az3 = resolve_auto_chunk_profile(
            nz=35, ny=80, nx=100, mode="hvp", hardware=cards[3], aero_chunk_z=3
        )
    assert p_user_az3.aero_chunk_z == 3


def test_hardware_auto_chunk_offload_steps_and_checkpoint_segments():
    """Auto-chunking drops saved-step memory with offload_steps and scales it with checkpoint_segments."""
    from cmaq_jax.hardware import (
        HardwareInfo,
        _REV_SAVED_BASE_GB_REF,
        _REV_SAVED_PER_STEP_GB_REF,
        _reverse_saved_step_count,
        estimate_reverse_peak_gb,
        resolve_auto_chunk_profile,
    )

    # Exact saved-state counts for 12 steps
    assert _reverse_saved_step_count(12) == 12
    assert _reverse_saved_step_count(12, offload_steps=True) == 0
    assert _reverse_saved_step_count(12, checkpoint_segments=1) == 12
    assert _reverse_saved_step_count(12, checkpoint_segments=2) == 8
    assert _reverse_saved_step_count(12, checkpoint_segments=3) == 7
    assert _reverse_saved_step_count(12, checkpoint_segments=4) == 7
    assert _reverse_saved_step_count(12, checkpoint_segments=5) == 8
    assert _reverse_saved_step_count(12, checkpoint_segments=12) == 12

    gh200_71 = HardwareInfo(
        platform="gpu",
        device_kind="NVIDIA GH200 480GB",
        vram_gb=71.3,
        vram_total_gb=95.58,
        cpu_ram_gb=480.0,
        cpu_count=72,
        sm_count=132,
        vram_source="cudart",
    )

    for mode in ("adjoint", "hvp"):
        base_ref = _REV_SAVED_BASE_GB_REF[mode]
        step_ref = _REV_SAVED_PER_STEP_GB_REF[mode]

        p_flat = resolve_auto_chunk_profile(
            nz=35, ny=80, nx=100, mode=mode, precision="fp64", hardware=gh200_71, n_steps=12
        )
        p_seg3 = resolve_auto_chunk_profile(
            nz=35,
            ny=80,
            nx=100,
            mode=mode,
            precision="fp64",
            hardware=gh200_71,
            n_steps=12,
            checkpoint_segments=3,
        )
        p_off = resolve_auto_chunk_profile(
            nz=35,
            ny=80,
            nx=100,
            mode=mode,
            precision="fp64",
            hardware=gh200_71,
            n_steps=12,
            offload_steps=True,
        )

        # Saved-step term scales to 12 (flat), 7 (seg=3), and 0 (offload_steps)
        assert p_flat.saved_steps_gb == pytest.approx(base_ref + 12 * step_ref)
        assert p_seg3.saved_steps_gb == pytest.approx(base_ref + 7 * step_ref)
        assert p_off.saved_steps_gb == pytest.approx(base_ref)
        assert p_off.saved_steps_gb < p_seg3.saved_steps_gb < p_flat.saved_steps_gb
        assert p_off.work_budget_gb > p_seg3.work_budget_gb > p_flat.work_budget_gb
        assert p_flat.chem_chunk_size <= p_seg3.chem_chunk_size <= p_off.chem_chunk_size
        assert p_flat.aero_chunk_z <= p_seg3.aero_chunk_z <= p_off.aero_chunk_z

        # estimate_reverse_peak_gb matches resolve_auto_chunk_profile for both options
        peak_seg, saved_seg, _ = estimate_reverse_peak_gb(
            nz=35,
            ny=80,
            nx=100,
            mode=mode,
            precision="fp64",
            chem_chunk_size=p_seg3.chem_chunk_size,
            aero_chunk_z=p_seg3.aero_chunk_z,
            phot_chunk_y=p_seg3.phot_chunk_y,
            cld_chunk_y=p_seg3.cld_chunk_y,
            n_steps=12,
            checkpoint_segments=3,
        )
        assert saved_seg == pytest.approx(p_seg3.saved_steps_gb)
        assert peak_seg == pytest.approx(p_seg3.estimated_peak_gb)

        peak_off, saved_off, _ = estimate_reverse_peak_gb(
            nz=35,
            ny=80,
            nx=100,
            mode=mode,
            precision="fp64",
            chem_chunk_size=p_off.chem_chunk_size,
            aero_chunk_z=p_off.aero_chunk_z,
            phot_chunk_y=p_off.phot_chunk_y,
            cld_chunk_y=p_off.cld_chunk_y,
            n_steps=12,
            offload_steps=True,
        )
        assert saved_off == pytest.approx(p_off.saved_steps_gb)
        assert peak_off == pytest.approx(p_off.estimated_peak_gb)

    # On GH200 71.3 GiB HVP, offload_steps frees 13.6 GiB -> strictly larger chem chunk than flat
    p_hvp_flat = resolve_auto_chunk_profile(
        nz=35, ny=80, nx=100, mode="hvp", precision="fp64", hardware=gh200_71, n_steps=12
    )
    p_hvp_off = resolve_auto_chunk_profile(
        nz=35,
        ny=80,
        nx=100,
        mode="hvp",
        precision="fp64",
        hardware=gh200_71,
        n_steps=12,
        offload_steps=True,
    )
    assert p_hvp_off.chem_chunk_size > p_hvp_flat.chem_chunk_size

    # Combining offload_steps and checkpoint_segments raises ValueError
    with pytest.raises(ValueError, match="Cannot combine offload_steps"):
        resolve_auto_chunk_profile(
            nz=35,
            ny=80,
            nx=100,
            mode="adjoint",
            hardware=gh200_71,
            checkpoint_segments=3,
            offload_steps=True,
        )


def test_strict_yaml12_booleans_reject_cmaq_and_yaml11_variants(tmp_path: Path):
    """Only YAML 1.2 booleans (true/True/TRUE, false/False/FALSE) are accepted; Y/N/T/F/yes/no/1/0 fail."""
    pre_mod = _load_script_module("scripts/preprocess_cmaq.py", "_test_pre_strict_bool")
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_strict_bool")

    # Valid YAML 1.2 case spellings all succeed
    ok_yaml = tmp_path / "ok_bools.yaml"
    ok_yaml.write_text(
        "bundle_dir: ./b\n"
        "output_dir: ./o\n"
        "physics:\n"
        "  aero: True\n"
        "  cldproc: FALSE\n"
        "  sfc_hono: TRUE\n"
        "  isorropia_reverse_bugfix: True\n"
        "advanced:\n"
        "  checkpoint_chunks: true\n"
        "  checkpoint_operators: auto\n"
    )
    ra = parse_yaml_only_config(
        run_mod.build_arg_parser(), [str(ok_yaml)], section="run", required_fields=("bundle_dir", "output_dir")
    )
    assert ra.disable_aero is False
    assert ra.disable_cldproc is True
    assert ra.enable_sfc_hono is True
    assert ra.isorropia_reverse_bugfix is True
    assert ra.checkpoint_chunks is True
    assert ra.checkpoint_operators == "auto"

    # Reject CMAQ (Y/N/T/F), YAML 1.1 (yes/no/on/off), numeric (1/0), and quoted strings ("true"/"false")
    bad_variants = ["Y", "N", "T", "F", "yes", "no", "on", "off", "1", "0", '"true"', '"false"']
    for raw_val in bad_variants:
        # 1) Direct boolean flag
        p_direct = tmp_path / "bad_direct.yaml"
        p_direct.write_text(f"bundle_dir: ./b\noutput_dir: ./o\nisorropia_reverse_bugfix: {raw_val}\n")
        with pytest.raises(ValueError, match="expects a boolean"):
            parse_yaml_only_config(run_mod.build_arg_parser(), [str(p_direct)], section="run")

        # 2) Inverted positive alias (beis4 -> disable_beis4)
        p_alias = tmp_path / "bad_alias.yaml"
        p_alias.write_text(f"input_dir: ./in\noutput_dir: ./out\nbeis4: {raw_val}\n")
        with pytest.raises(ValueError, match="expects a boolean"):
            parse_yaml_only_config(pre_mod.build_arg_parser(), [str(p_alias)], section="preprocess")

        # 3) bool-or-auto flag (checkpoint_chunks)
        p_auto = tmp_path / "bad_auto.yaml"
        p_auto.write_text(f"bundle_dir: ./b\noutput_dir: ./o\ncheckpoint_chunks: {raw_val}\n")
        with pytest.raises(ValueError, match="Expected boolean"):
            parse_yaml_only_config(run_mod.build_arg_parser(), [str(p_auto)], section="run")


def test_blank_and_null_config_values_fail_clearly_on_non_nullable_keys(tmp_path: Path):
    """Blank (`key:`) or `null` values fail clearly on non-nullable keys, while optional nullable keys still work."""
    pre_mod = _load_script_module("scripts/preprocess_cmaq.py", "_test_pre_blank_cfg")
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_blank_cfg")

    # Non-nullable run keys with blank value (parsed as None by YAML) must fail clearly
    for bad_line in (
        "hours:",
        "hours: null",
        "mode:",
        "isorropia_reverse_bugfix:",
        "aero:",
        "sfc_hono:",
        "chem_chunk_size:",
        "checkpoint_chunks:",
    ):
        cfg = tmp_path / "blank_run.yaml"
        cfg.write_text(f"bundle_dir: ./b\noutput_dir: ./o\n{bad_line}\n")
        with pytest.raises(ValueError, match="cannot be blank/null"):
            parse_yaml_only_config(
                run_mod.build_arg_parser(), [str(cfg)], section="run", required_fields=("bundle_dir", "output_dir")
            )

    # Non-nullable preprocess inverted alias with blank value must fail clearly
    cfg_pre = tmp_path / "blank_pre.yaml"
    cfg_pre.write_text("input_dir: ./in\noutput_dir: ./out\nbeis4:\n")
    with pytest.raises(ValueError, match="cannot be blank/null"):
        parse_yaml_only_config(
            pre_mod.build_arg_parser(), [str(cfg_pre)], section="preprocess", required_fields=("output_dir",)
        )

    # Blank required key raises Missing required config key
    cfg_req = tmp_path / "blank_req.yaml"
    cfg_req.write_text("bundle_dir:\noutput_dir: ./o\n")
    with pytest.raises(ValueError, match="Missing required config key"):
        parse_yaml_only_config(
            run_mod.build_arg_parser(), [str(cfg_req)], section="run", required_fields=("bundle_dir", "output_dir")
        )

    # Empty path string fails clearly
    cfg_empty_path = tmp_path / "empty_path.yaml"
    cfg_empty_path.write_text('bundle_dir: ./b\noutput_dir: ""\n')
    with pytest.raises(ValueError, match="empty path string"):
        parse_yaml_only_config(
            run_mod.build_arg_parser(),
            [str(cfg_empty_path)],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )

    # Genuinely nullable optional keys still accept null cleanly
    cfg_nullable = tmp_path / "nullable_ok.yaml"
    cfg_nullable.write_text(
        "bundle_dir: ./b\n"
        "output_dir: ./o\n"
        "start_hour: null\n"
        "resume_from: null\n"
        "restart_hours: null\n"
    )
    ra = parse_yaml_only_config(
        run_mod.build_arg_parser(), [str(cfg_nullable)], section="run", required_fields=("bundle_dir", "output_dir")
    )
    assert ra.start_hour is None
    assert ra.resume_from is None
    assert ra.restart_hours is None

    # Bundled cracmm3_template.yaml also parses cleanly
    cracmm_cfg = REPO_ROOT / "configs" / "cracmm3_template.yaml"
    ca = parse_yaml_only_config(
        pre_mod.build_arg_parser(), [str(cracmm_cfg)], section="preprocess", required_fields=("output_dir",)
    )
    assert ca.mech == "cracmm3"


def test_removed_cmaq_iso_compat_key_gives_clear_message(tmp_path: Path):
    """`cmaq_iso_compat` was removed; old configs fail with an explanation, not just "unknown key"."""
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_removed_iso_key")
    cfg = tmp_path / "old.yaml"
    cfg.write_text("bundle_dir: ./b\noutput_dir: ./o\nphysics:\n  cmaq_iso_compat: true\n")
    with pytest.raises(ValueError, match="cmaq_iso_compat` was removed.*isorropia_reverse_bugfix"):
        parse_yaml_only_config(run_mod.build_arg_parser(), [str(cfg)], section="run")
    ok = tmp_path / "new.yaml"
    ok.write_text("bundle_dir: ./b\noutput_dir: ./o\nphysics:\n  isorropia_reverse_bugfix: true\n")
    args = parse_yaml_only_config(run_mod.build_arg_parser(), [str(ok)], section="run")
    assert args.isorropia_reverse_bugfix is True


def test_minimal_run_yaml_defaults_match_epa_run_script(tmp_path: Path) -> None:
    """A run YAML with only paths gets the EPA CMAQ v6.0 run-script settings (run_cctm_Bench_2022_12SE1.csh)."""
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_minimal")
    ver_mod = _load_script_module("scripts/verify_12se1_sensitivities.py", "_test_ver_minimal")
    cfg = tmp_path / "minimal.yaml"
    cfg.write_text("bundle_dir: /x/bundle\noutput_dir: /x/out\n", encoding="utf-8")
    for mod, section in ((run_mod, "run"), (ver_mod, "verify")):
        a = parse_args_with_config(
            mod.build_arg_parser(), ["--config", str(cfg)], section=section, required_fields=("bundle_dir", "output_dir")
        )
        assert a.enable_sfc_hono == "auto"  # CTM_SFC_HONO Y whenever the bundle has PURB/LAI
        assert a.disable_pvo3 is True  # CTM_PVO3 N
        assert a.hadv_cfl == 0.95  # CTM_ADV_CFL 0.95
        assert a.disable_abflux is False and a.disable_grav_setl is False  # CTM_ABFLUX Y, CTM_GRAV_SETL Y
        assert a.isorropia_reverse_bugfix is False
        assert a.isorropia_sulfate_poor == "cmaq"
    run_args = parse_args_with_config(
        run_mod.build_arg_parser(), ["--config", str(cfg)], section="run", required_fields=("bundle_dir", "output_dir")
    )
    assert run_args.chem_solver == "ros3" and run_args.dt_sec == 300.0
    cfg_on = tmp_path / "pvo3_on.yaml"
    cfg_on.write_text("bundle_dir: /x\noutput_dir: /y\nphysics:\n  pvo3: true\n  sfc_hono: false\n", encoding="utf-8")
    on = parse_args_with_config(
        run_mod.build_arg_parser(), ["--config", str(cfg_on)], section="run", required_fields=("bundle_dir", "output_dir")
    )
    assert on.disable_pvo3 is False and on.enable_sfc_hono is False
    minimal_template = Path(__file__).resolve().parents[1] / "configs" / "minimal_12se1.yaml"
    t = parse_args_with_config(
        run_mod.build_arg_parser(), ["--config", str(minimal_template)], section="run", required_fields=("bundle_dir", "output_dir")
    )
    assert t.enable_sfc_hono == "auto" and t.disable_pvo3 is True and t.hadv_cfl == 0.95


@pytest.mark.parametrize(
    "template",
    ["configs/preprocess_12se1.yaml", "configs/cracmm3_template.yaml", "configs/12se1_cmaq_v6.0_benchmark_parity.yaml"],
)
def test_shipped_preprocess_templates_parse_pt3d_toggle(template: str):
    """Shipped templates set `pt3d: true`; it must enable PT3D, not become an explicit stream spec."""
    root = Path(__file__).resolve().parents[1]
    pre_mod = _load_script_module("scripts/preprocess_cmaq.py", "_test_pre_templates")
    pa = parse_yaml_only_config(pre_mod.build_arg_parser(), [str(root / template)], section="preprocess")
    assert pa.disable_pt3d is False
    assert pa.pt3d_overrides is None


@pytest.mark.parametrize(
    "script,section",
    [("scripts/preprocess_cmaq.py", "preprocess"), ("scripts/run_12se1_gpu.py", "run")],
)
def test_section_aliases_do_not_shadow_parser_dests(script: str, section: str):
    """An alias key that is also a parser dest is ambiguous; keep the two name sets disjoint."""
    from cmaq_jax.config import _SECTION_KEY_ALIASES

    mod = _load_script_module(script, f"_test_alias_shadow_{section}")
    dests = {a.dest for a in mod.build_arg_parser()._actions}
    clash = sorted(k for k in _SECTION_KEY_ALIASES.get(section, {}) if k in dests)
    assert clash == []


# Keys whose parser default intentionally differs from the EPA parity template.
_PARITY_DEFAULT_EXCEPTIONS = {
    "preprocess": {
        "new_start": "None = auto (fresh start from ICON unless a restart source is given)",
    },
    "run": {
        "chem_solver": "ROS3 is the default (adjoint-capable); the parity template selects EBI like EPA",
        "enable_sfc_hono": "'auto' enables surface HONO whenever PURB/LAI are in the bundle (true for 12SE1)",
        "restart_hours": "run control, not physics",
        "start_hour": "run control, not physics",
    },
}


@pytest.mark.parametrize(
    "script,section,required",
    [
        ("scripts/preprocess_cmaq.py", "preprocess", ("output_dir",)),
        ("scripts/run_12se1_gpu.py", "run", ("bundle_dir", "output_dir")),
    ],
)
def test_parser_defaults_match_epa_parity_template(tmp_path: Path, script: str, section: str, required):
    """Omitting a key must give EPA's run_cctm value: defaults follow configs/12se1_cmaq_v6.0_benchmark_parity.yaml."""
    import yaml

    from cmaq_jax.config import _resolve_section_aliases, extract_section_config

    root = Path(__file__).resolve().parents[1]
    template = root / "configs" / "12se1_cmaq_v6.0_benchmark_parity.yaml"
    raw = yaml.safe_load(template.read_text())
    mod = _load_script_module(script, f"_test_parity_defaults_{section}")
    actions = {a.dest: a for a in mod.build_arg_parser()._actions}
    flat = extract_section_config(raw, section)
    template_keys = _resolve_section_aliases(flat, section=section, actions_by_dest=actions, strict=False)

    full = parse_yaml_only_config(mod.build_arg_parser(), [str(template)], section=section, required_fields=required)
    minimal = {k: flat[k] for k in ("input_dir", "output_dir", "bundle_dir", "dates", "mech") if k in flat}
    min_cfg = tmp_path / "minimal.yaml"
    min_cfg.write_text(yaml.safe_dump({section: minimal, "shared": raw.get("shared", {})}))
    dflt = parse_yaml_only_config(mod.build_arg_parser(), [str(min_cfg)], section=section, required_fields=required)

    allowed = _PARITY_DEFAULT_EXCEPTIONS[section]
    mismatches = {
        k: (getattr(full, k), getattr(dflt, k))
        for k in sorted(template_keys)
        if k not in allowed and getattr(full, k) != getattr(dflt, k)
    }
    assert mismatches == {}, f"{section} defaults differ from the EPA parity template (template, default): {mismatches}"
    # The exception list must stay minimal: every listed key must still be a real, differing template key.
    for k in allowed:
        assert k in template_keys, f"stale exception {section}.{k}: not set in the parity template"


def test_yaml12_config_loader_does_not_mutate_global_safeloader(tmp_path: Path):
    """Loading a config must leave yaml.safe_load's YAML 1.1 booleans intact for other code."""
    import yaml

    from cmaq_jax.config import load_config_file

    cfg = tmp_path / "c.yaml"
    cfg.write_text("species: [NO, NO2]\nflag: true\n")
    loaded = load_config_file(cfg)
    assert loaded["species"] == ["NO", "NO2"] and loaded["flag"] is True
    assert yaml.safe_load("a: true\nb: no\n") == {"a": True, "b": False}
def test_isorropia_sulfate_poor_yaml_config(tmp_path: Path):
    """`isorropia_sulfate_poor` defaults to 'cmaq', accepts 'exact', rejects invalid values."""
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_iso_sp")
    ver_mod = _load_script_module("scripts/verify_12se1_sensitivities.py", "_test_ver_iso_sp")
    hvp_mod = _load_script_module("scripts/verify_hvp_bruteforce_sweep.py", "_test_hvp_iso_sp")

    cfg_exact = tmp_path / "exact.yaml"
    cfg_exact.write_text(
        "bundle_dir: ./b\noutput_dir: ./o\nadvanced:\n  isorropia_sulfate_poor: exact\n",
        encoding="utf-8",
    )
    for mod, section in ((run_mod, "run"), (ver_mod, "verify"), (hvp_mod, "run")):
        args = parse_yaml_only_config(
            mod.build_arg_parser(), [str(cfg_exact)], section=section, required_fields=("bundle_dir", "output_dir")
        )
        assert args.isorropia_sulfate_poor == "exact"

    cfg_bad = tmp_path / "bad.yaml"
    cfg_bad.write_text(
        "bundle_dir: ./b\noutput_dir: ./o\nadvanced:\n  isorropia_sulfate_poor: bogus\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="isorropia_sulfate_poor"):
        parse_yaml_only_config(
            run_mod.build_arg_parser(), [str(cfg_bad)], section="run", required_fields=("bundle_dir", "output_dir")
        )

    # Shipped configs parse cleanly with isorropia_sulfate_poor == 'cmaq'
    root = Path(__file__).resolve().parents[1]
    for cfg_rel, section in (
        ("configs/12se1_cmaq_v6.0_benchmark_parity.yaml", "run"),
        ("configs/12se1_cmaq_v6.0_benchmark_parity.yaml", "verify"),
        ("configs/run_12se1.yaml", "run"),
        ("configs/12se1_atlanta_o3_adjoint.yaml", "run"),
        ("configs/12se1_atlanta_o3_hvp.yaml", "run"),
        ("configs/cracmm3_template.yaml", "run"),
    ):
        mod = ver_mod if section == "verify" else run_mod
        a = parse_yaml_only_config(
            mod.build_arg_parser(), [str(root / cfg_rel)], section=section, required_fields=("bundle_dir", "output_dir")
        )
        assert a.isorropia_sulfate_poor == "cmaq"


def test_aero_icbc_check_yaml_config(tmp_path: Path):
    """`physics.aero_icbc_check` / `bc_aero_m2wet` / `bc_aero_m2use` default to EPA values and validate booleans."""
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_aero_icbc")

    cfg_min = tmp_path / "min.yaml"
    cfg_min.write_text("bundle_dir: ./b\noutput_dir: ./o\n", encoding="utf-8")
    dflt = parse_yaml_only_config(
        run_mod.build_arg_parser(),
        [str(cfg_min)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert dflt.aero_icbc_check is True
    assert dflt.bc_aero_m2wet is False
    assert dflt.bc_aero_m2use is True

    cfg_ovr = tmp_path / "ovr.yaml"
    cfg_ovr.write_text(
        "bundle_dir: ./b\noutput_dir: ./o\nphysics:\n"
        "  aero_icbc_check: false\n  bc_aero_m2wet: true\n  bc_aero_m2use: false\n",
        encoding="utf-8",
    )
    ovr = parse_yaml_only_config(
        run_mod.build_arg_parser(),
        [str(cfg_ovr)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert ovr.aero_icbc_check is False
    assert ovr.bc_aero_m2wet is True
    assert ovr.bc_aero_m2use is False

    cfg_bad = tmp_path / "bad.yaml"
    cfg_bad.write_text(
        "bundle_dir: ./b\noutput_dir: ./o\nphysics:\n  aero_icbc_check: maybe\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="aero_icbc_check"):
        parse_yaml_only_config(
            run_mod.build_arg_parser(),
            [str(cfg_bad)],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )

    root = Path(__file__).resolve().parents[1]
    for cfg_rel in (
        "configs/12se1_cmaq_v6.0_benchmark_parity.yaml",
        "configs/run_12se1.yaml",
        "configs/12se1_atlanta_o3_adjoint.yaml",
        "configs/12se1_atlanta_o3_hvp.yaml",
        "configs/cracmm3_template.yaml",
    ):
        a = parse_yaml_only_config(
            run_mod.build_arg_parser(),
            [str(root / cfg_rel)],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )
        assert a.aero_icbc_check is True
        assert a.bc_aero_m2wet is False
        assert a.bc_aero_m2use is True


def test_phot_aero_optics_yaml_config(tmp_path: Path):
    """`physics.phot_aero_optics` defaults to True (EPA parity), accepts bools in YAML, no new CLI flags."""
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "_test_run_phot_aero_cfg")

    # Omitted -> True (EPA default)
    cfg_default = tmp_path / "default.yaml"
    cfg_default.write_text("bundle_dir: ./b\noutput_dir: ./o\n", encoding="utf-8")
    args_default = parse_yaml_only_config(
        run_mod.build_arg_parser(), [str(cfg_default)], section="run", required_fields=("bundle_dir", "output_dir")
    )
    assert args_default.phot_aero_optics is True

    # Explicit false -> False (previous aerosol-free photolysis)
    cfg_off = tmp_path / "off.yaml"
    cfg_off.write_text(
        "bundle_dir: ./b\noutput_dir: ./o\nphysics:\n  phot_aero_optics: false\n",
        encoding="utf-8",
    )
    args_off = parse_yaml_only_config(
        run_mod.build_arg_parser(), [str(cfg_off)], section="run", required_fields=("bundle_dir", "output_dir")
    )
    assert args_off.phot_aero_optics is False

    # Non-boolean rejected
    cfg_bad = tmp_path / "bad.yaml"
    cfg_bad.write_text(
        "bundle_dir: ./b\noutput_dir: ./o\nphysics:\n  phot_aero_optics: yes\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expects a boolean"):
        parse_yaml_only_config(
            run_mod.build_arg_parser(), [str(cfg_bad)], section="run", required_fields=("bundle_dir", "output_dir")
        )

    # CLI flags rejected (YAML-only)
    with pytest.raises(SystemExit):
        parse_yaml_only_config(
            run_mod.build_arg_parser(),
            [str(cfg_default), "--no-phot-aero-optics"],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )

    # Shipped run configs parse with phot_aero_optics=True
    root = Path(__file__).resolve().parents[1]
    for cfg_rel in (
        "configs/12se1_cmaq_v6.0_benchmark_parity.yaml",
        "configs/run_12se1.yaml",
        "configs/12se1_atlanta_o3_adjoint.yaml",
        "configs/12se1_atlanta_o3_hvp.yaml",
        "configs/cracmm3_template.yaml",
    ):
        a = parse_yaml_only_config(
            run_mod.build_arg_parser(), [str(root / cfg_rel)], section="run", required_fields=("bundle_dir", "output_dir")
        )
        assert a.phot_aero_optics is True
