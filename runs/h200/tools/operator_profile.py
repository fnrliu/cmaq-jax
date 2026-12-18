"""Step 7: operator time profile on this GPU (EBI and ROS3, one traced daytime hour each).

Re-runs three model hours from the step-2 restart at 15 UTC (11 EDT) with each solver, traces
the middle hour with the JAX profiler, and splits the GPU time by model operator using
tools/profiling/operator_breakdown.py. Writes OUT_ROOT/07_operator_profile/operator_profile.txt.
Keeps each trace and a compressed copy of the optimized HLO (needed to redo the attribution);
the rest of the HLO dump is deleted because it is large.

Usage: python runs/h200/tools/operator_profile.py OUT_ROOT
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]


def main() -> int:
    out_root = Path(sys.argv[1])
    start = out_root / "02_ros3_forward_48h" / "restart_hour_0015.npz"
    if not start.is_file():
        raise SystemExit(f"{start} is missing: run step 2 first")
    base = out_root / "07_operator_profile"
    base.mkdir(parents=True, exist_ok=True)
    report = []
    failed = []
    for solver, src in (("ebi", "01_ebi_forward_48h.yaml"), ("ros3", "02_ros3_forward_48h.yaml")):
        cfg = yaml.safe_load((out_root / "configs" / src).read_text())
        for k in ("evaluate", "verify"):
            cfg.pop(k, None)
        run = cfg["run"]
        for k in ("start_hour", "restart"):
            run.pop(k, None)
        out = base / solver
        shutil.rmtree(out, ignore_errors=True)
        run.update(output_dir=str(out), hours=3, resume_from=str(start), profile_dir=str(out / "trace"))
        run.setdefault("advanced", {})["chem_solver"] = solver
        cfg_path = out_root / "configs" / f"07_profile_{solver}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false",
                   XLA_FLAGS=f"--xla_dump_to={out / 'hlo'} --xla_dump_hlo_as_text")
        print(f"--- {solver}: 3 hours from {start.name}, hour 16 traced", flush=True)
        r = subprocess.run([sys.executable, "scripts/run_12se1_gpu.py", str(cfg_path)], cwd=REPO, env=env,
                           capture_output=True, text=True)
        log = r.stdout + r.stderr
        (base / f"{solver}_run.log").write_text(log)
        hours = [l.strip() for l in log.splitlines() if "[Hour" in l]
        if r.returncode != 0:
            print(log[-3000:])
            failed.append(solver)
            continue
        bd = subprocess.run([sys.executable, "tools/profiling/operator_breakdown.py", str(out / "trace"), str(out / "hlo")],
                            cwd=REPO, capture_output=True, text=True)
        txt = (f"===== {solver.upper()} (hours 15-17 UTC; hour 16 traced)\n" + "\n".join(hours) + "\n"
               + bd.stdout + bd.stderr[-1500:])
        print(txt, flush=True)
        report.append(txt)
        hlo = out / "hlo"
        keep = sorted(hlo.glob("*after_optimizations.txt")) if hlo.is_dir() else []
        if keep:
            with tarfile.open(out / "hlo_after_opt.tar.gz", "w:gz") as tf:
                for f in keep:
                    tf.add(f, arcname=f.name)
        shutil.rmtree(hlo, ignore_errors=True)
    (base / "operator_profile.txt").write_text("\n\n".join(report))
    print("wrote", base / "operator_profile.txt")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
