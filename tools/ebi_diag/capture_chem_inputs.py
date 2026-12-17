"""Record the per-cell gas-chemistry inputs of one model hour, for diagnosing the EBI solver.

Replays one hour with ROS3 from a restart file and saves, for each 5-minute sync step, exactly
what the 3D driver passes to the chemistry: concentrations, temperature, pressure, water vapor,
photolysis rates, heterogeneous rates, seawater fraction and the sunlight flag. These inputs are
computed before the solver is chosen, so they are the same inputs EBI would see.

Usage (after a forward run that wrote restart_hour_0012.npz):
  python tools/ebi_diag/capture_chem_inputs.py \
      --config /content/out/configs/02_ros3_forward_48h.yaml \
      --restart /content/out/02_ros3_forward_48h/restart_hour_0012.npz \
      --hour 12 --out-dir /content/out/ebi_diag

Writes OUT_DIR/chem_inputs_step{00..11}.npz (about 0.4 GB each for 12SE1) and the config it ran.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cmaq_jax.driver_3d as d3  # noqa: E402


def _load_run_script():
    spec = importlib.util.spec_from_file_location("run_12se1_gpu", REPO / "scripts" / "run_12se1_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True, help="Rendered forward-run YAML (e.g. 02_ros3_forward_48h.yaml).")
    p.add_argument("--restart", type=Path, required=True, help="restart_hour_HHHH.npz at the start of --hour.")
    p.add_argument("--hour", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", default="all", help="Sync steps to save, e.g. '0,6' (default: all).")
    a = p.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text())
    run = dict(raw["run"])
    run.update(start_hour=a.hour, hours=1, output_dir=str(a.out_dir / "replay_run"))
    run["restart"] = {"resume_from": str(a.restart)}
    adv = dict(run.get("advanced") or {})
    adv["chem_solver"] = "ros3"
    run["advanced"] = adv
    cfg = {"shared": raw.get("shared", {}), "run": run}
    cfg_path = a.out_dir / "capture_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    steps = None if a.steps == "all" else {int(s) for s in a.steps.split(",")}
    counter = {"n": 0}

    def _save(conc, temp, pres, h2o, rj, het, sw, sun):
        k = counter["n"]
        counter["n"] += 1
        if steps is None or k in steps:
            path = a.out_dir / f"chem_inputs_step{k:02d}.npz"
            np.savez(
                path,
                conc=np.asarray(conc, dtype=np.float64),
                temp=np.asarray(temp, dtype=np.float64),
                pres=np.asarray(pres, dtype=np.float64),
                h2o=np.asarray(h2o, dtype=np.float64),
                rj=np.asarray(rj, dtype=np.float64),
                het=np.asarray(het, dtype=np.float64),
                seawater=np.asarray(sw, dtype=np.float64),
                lsunlight=np.asarray(sun, dtype=bool),
                hour=np.int64(a.hour),
                step=np.int64(k),
            )
            print(f"saved {path.name}", flush=True)

    orig = d3.chem_3d_step

    def chem_3d_step_recording(rtab, ktab, conc, met, dt_sec, **kw):
        rj = kw.get("rj_override")
        rj = met.rj if rj is None else rj
        het = kw.get("het_override")
        het = met.het if het is None else het
        sun = kw.get("lsunlight_override")
        sun = met.lsunlight if sun is None else sun
        sw = met.seawater if met.seawater is not None else met.temp * 0.0
        jax.debug.callback(_save, conc, met.temp, met.pres, met.h2o, rj, het, sw, sun)
        return orig(rtab, ktab, conc, met, dt_sec, **kw)

    d3.chem_3d_step = chem_3d_step_recording
    _load_run_script().main([str(cfg_path)])
    print(f"captured {counter['n']} chemistry calls into {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
