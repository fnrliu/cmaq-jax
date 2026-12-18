"""verify_hvp_bruteforce_sweep.py: auto chunk sizing and per-scenario ROS3 step-budget diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

from test_12se1_cli import LEGACY_PRE_PHYSICS, _build_epa_layout_mini_12se1, _load_script_module


def test_sweep_auto_chunks_and_ros3_diagnostics(tmp_path: Path, monkeypatch) -> None:
    prep = _load_script_module("scripts/preprocess_12se1.py", "preprocess_12se1_sweep")
    sweep = _load_script_module("scripts/verify_hvp_bruteforce_sweep.py", "verify_sweep_t")
    parser = sweep.build_arg_parser()
    for k in ("chem_chunk_size", "aero_chunk_z", "phot_chunk_y", "cld_chunk_y"):
        assert parser.get_default(k) == "auto", k

    raw = _build_epa_layout_mini_12se1(tmp_path / "raw")
    bundle = tmp_path / "bundle"
    cfg = tmp_path / "prep.json"
    cfg.write_text(json.dumps({**LEGACY_PRE_PHYSICS, "input_dir": str(raw), "output_dir": str(bundle),
                               "dates": "2022-07-01,2022-07-02"}))
    prep.main([str(cfg)])

    # New start: the sweep must apply the same IC size-distribution check as run_12se1_gpu.py.
    calls = {"ic": 0}
    real_check = sweep.check_aero_icbc

    def counting(*a, **k):
        if k.get("is_bc") is False:
            calls["ic"] += 1
        return real_check(*a, **k)

    monkeypatch.setattr(sweep, "check_aero_icbc", counting)
    out = tmp_path / "sweep"
    payload = sweep.main([
        "--bundle-dir", str(bundle), "--output-dir", str(out), "--cache-dir", str(tmp_path / "xla"),
        "--start-hour", "0", "--hours", "1", "--steps-per-hour", "1", "--dt-sec", "60",
        "--objective-hours", "0:1", "--receptor-y", "1", "--receptor-x", "1", "--receptor-radius", "0",
        "--nox-scales", "1.0", "--ros3-max-steps", "4",   # tiny budget: some cells must run out
    ])
    rec = payload["scenarios"][0]
    assert rec["ros3_unfinished_cells"] > 0
    assert rec["ros3_max_steps_used"] == 4
    total = sum(r["ros3_unfinished_cells"] for r in payload["scenarios"])
    assert payload["ros3_unfinished_cells_total"] == total
    chunks = payload["config"]["chunks"]
    assert set(chunks) == {"chem_chunk_size", "aero_chunk_z", "phot_chunk_y", "cld_chunk_y"}
    assert calls["ic"] == 1
    saved = json.loads((out / "sweep_results.json").read_text())
    assert saved["ros3_unfinished_cells_total"] == total
