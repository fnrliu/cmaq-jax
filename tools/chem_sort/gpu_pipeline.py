"""GPU timing test of `advanced.chem_sort`: steps A, B and C in order. Settings come from YAML.

  python tools/chem_sort/gpu_pipeline.py CONFIG.yaml

  chem_inputs / prev_counts / restart / bundle_dir: input files on local disk
  work_dir: local outputs        results_dir: small results are copied here after each step
  steps: [A, B, C]               start_hour, hours, repeats

A times one captured chemistry step. B runs the full model for `none` and for the faster sorted
setting from A. C repeats the ROS3 `none` run and compares the sorted run with that noise.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "chem_sort"


def run_config(cfg: dict, solver: str, chem_sort: str, out_dir: Path) -> dict:
    """Full-model YAML: the 48 h ROS3 forward settings, shortened and started from the restart."""
    base = yaml.safe_load((REPO / "runs/h200/configs/02_ros3_forward_48h.yaml").read_text())
    run = dict(base["run"])
    end = int(cfg["start_hour"]) + int(cfg["hours"])
    run.update(output_dir=str(out_dir), start_hour=int(cfg["start_hour"]), hours=int(cfg["hours"]))
    run["restart"] = {"restart_every": 0, "restart_hours": [end], "resume_from": cfg["restart"]}
    run["advanced"] = {**run["advanced"], "chem_solver": solver, "chem_sort": chem_sort}
    shared = {"bundle_dir": cfg["bundle_dir"], "cache_dir": str(Path(cfg["work_dir"]) / "xla_cache"),
              "dates": base["shared"]["dates"]}
    return {"shared": shared, "run": run}


def best_sorted(timing: dict, solver: str) -> str:
    """Faster of the two sorted settings at the default chunk size."""
    cases = [c for c in timing["cases"] if c["solver"] == solver and c["setting"] != "none"
             and c["chunk"] == timing["auto_chunk"]]
    return min(cases, key=lambda c: c["chem_median_s"])["setting"]


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    work, res = Path(cfg["work_dir"]), Path(cfg["results_dir"])
    work.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONUNBUFFERED": "1",
           "PYTHONPATH": str(REPO / "src"), "JAX_COMPILATION_CACHE_DIR": str(work / "xla_cache")}

    def status(msg: str) -> None:
        with open(res / "PIPELINE_STATUS.txt", "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")

    def call(name: str, script: Path, conf: dict) -> None:
        conf_path, log = work / f"{name}.yaml", work / f"{name}.log"
        conf_path.write_text(yaml.safe_dump(conf, sort_keys=False))
        status(f"{name} start")
        with open(log, "w") as fh:
            rc = subprocess.run([sys.executable, str(script), str(conf_path)], stdout=fh,
                                stderr=subprocess.STDOUT, env=env, cwd=REPO).returncode
        shutil.copy2(log, res / log.name)
        shutil.copy2(conf_path, res / conf_path.name)
        status(f"{name} exit {rc}")
        if rc:
            raise SystemExit(f"{name} failed; see {log}")

    def model_run(name: str, solver: str, setting: str) -> None:
        out = work / name
        call(name, REPO / "scripts/run_12se1_gpu.py", run_config(cfg, solver, setting, out))
        shutil.copy2(out / "run_summary.json", res / f"{name}_run_summary.json")
        hourly = json.loads((out / "run_summary.json").read_text())["hourly"]
        path = res / "full_model_timing.json"
        rows = json.loads(path.read_text()) if path.is_file() else {}
        rows[name] = {"solver": solver, "setting": setting, "hour_wall_s": [h["wall_s"] for h in hourly]}
        path.write_text(json.dumps(rows, indent=1))

    timing_path = res / "chem_timing.json"
    if "A" in cfg["steps"]:
        call("A_chem_timing", TOOLS / "time_chem.py", {
            "inputs": cfg["chem_inputs"], "prev_counts": cfg["prev_counts"],
            "solvers": ["ebi", "ros3"], "settings": ["none", "no_conc", "step_count"],
            "chunks": ["auto", "auto_x2"], "repeats": int(cfg["repeats"]),
            "out": str(work / "chem_timing.json")})
        shutil.copy2(work / "chem_timing.json", timing_path)
    timing = json.loads(timing_path.read_text())
    if "B" in cfg["steps"]:
        for solver in ("ebi", "ros3"):
            model_run(f"B_{solver}_none", solver, "none")
            model_run(f"B_{solver}_sorted", solver, best_sorted(timing, solver))
    if "C" in cfg["steps"]:
        model_run("C_ros3_none_repeat", "ros3", "none")
        last = f"restart_hour_{int(cfg['start_hour']) + int(cfg['hours']):04d}.npz"
        call("C_compare", TOOLS / "compare_runs.py", {
            "none_1": str(work / "B_ros3_none" / last),
            "none_2": str(work / "C_ros3_none_repeat" / last),
            "sorted": str(work / "B_ros3_sorted" / last),
            "out": str(work / "same_results.json")})
        shutil.copy2(work / "same_results.json", res / "same_results.json")
    status("all steps done")


if __name__ == "__main__":
    main(sys.argv[1])
