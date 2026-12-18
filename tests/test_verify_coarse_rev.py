"""verify_12se1_sensitivities.py --compare-coarse-rev-stop-grad: runs with aerosol on, and records
(instead of raising) a failure of the adjoint without the coarse-mode reverse-ISORROPIA stop-gradient."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("fail_alt", [False, True])
def test_compare_coarse_rev_stop_grad(tmp_path: Path, monkeypatch, fail_alt: bool) -> None:
    cli = _load("tests/test_12se1_cli.py", f"cli_helper_cr_{fail_alt}")
    prep = _load("scripts/preprocess_12se1.py", f"prep_cr_{fail_alt}")
    ver = _load("scripts/verify_12se1_sensitivities.py", f"ver_cr_{fail_alt}")

    raw = cli._build_epa_layout_mini_12se1(tmp_path / "raw")
    bundle = tmp_path / "bundle"
    pc = tmp_path / "prep.json"
    pc.write_text(json.dumps({**cli.LEGACY_PRE_PHYSICS, "input_dir": str(raw), "output_dir": str(bundle),
                              "dates": "2022-07-01", "hours": 2, "disable_cldproc": True}))
    prep.main([str(pc)])

    if fail_alt:
        real = ver.run_hourly_adjoint
        calls = {"n": 0}

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:  # the second adjoint is the stop_grad=False comparison
                raise FloatingPointError("simulated blow-up")
            return real(*a, **k)

        monkeypatch.setattr(ver, "run_hourly_adjoint", flaky)

    out = tmp_path / "out"
    vc = tmp_path / "ver.json"
    vc.write_text(json.dumps({
        "bundle_dir": str(bundle), "output_dir": str(out), "start_hour": 0, "hours": 1, "steps_per_hour": 1,
        "dt_sec": 60.0, "objective": "o3_pm25", "ctrl_species": "NO,NH3", "fd_eps": 1e-4, "taylor_deltas": "-0.2",
        "rtol": 1e-6, "atol": 1e-10, "ros3_max_steps": 64, "disable_cldproc": True, "skip_second_order": True,
        "compare_coarse_rev_stop_grad": True, "vdiff_n_substeps": 2, "hadv_n_substeps": 1, "hdiff_n_substeps": 1,
        "no_checkpoint_chunks": True, "no_checkpoint_operators": True, "no_prefetch": True,
    }))
    summary = ver.main([str(vc)])
    cmp_ = summary["coarse_rev_stop_grad_comparison"]
    assert cmp_ is not None
    if fail_alt:
        assert "simulated blow-up" in cmp_["error"]
    else:
        assert set(cmp_["by_species"]) == {"NO", "NH3"}
        assert "total_adj_stop_grad_false" in cmp_
    assert summary["first_order"]["rel_diff_ddm_adj"] < 1e-8
    assert (out / "sensitivity_verification.json").is_file()
