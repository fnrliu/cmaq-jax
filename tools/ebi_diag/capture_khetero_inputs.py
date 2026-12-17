"""Record the inputs of the heterogeneous-rate calculation (KHETERO) in a window of columns at one sync step.

Replays one hour with ROS3 from a restart file (like capture_chem_inputs.py) and, at sync step
--step, saves the aerosol state, gas concentrations, temperature, pressure, water vapor, air
density, photolysis rates and sunlight flag that `compute_khetero_3d` receives, for all layers in
rows/cols of the window. `probe_hetchem.py` then recomputes the rates there and prints the
intermediate quantities (aerosol water, wet surface area, radius, RH, pH, uptake coefficients).

Usage:
  python tools/ebi_diag/capture_khetero_inputs.py --config CFG.yaml --restart restart_hour_0012.npz \
      --hour 12 --step 8 --rows 50:60 --cols 60:70 --out /content/out/ebi_diag/khetero_step08.npz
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


def _slice(spec: str) -> slice:
    a, b = spec.split(":")
    return slice(int(a), int(b))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--restart", type=Path, required=True)
    p.add_argument("--hour", type=int, required=True)
    p.add_argument("--step", type=int, required=True, help="Sync step within the hour (0-based).")
    p.add_argument("--rows", default="0:9999")
    p.add_argument("--cols", default="0:9999")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rs, cs = _slice(a.rows), _slice(a.cols)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text())
    run = dict(raw["run"])
    run.update(start_hour=a.hour, hours=1, output_dir=str(a.out.parent / "replay_khetero"))
    run["restart"] = {"resume_from": str(a.restart)}
    adv = dict(run.get("advanced") or {})
    adv["chem_solver"] = "ros3"
    run["advanced"] = adv
    cfg_path = a.out.with_suffix(".yaml")
    cfg_path.write_text(yaml.safe_dump({"shared": raw.get("shared", {}), "run": run}, sort_keys=False))

    counter = {"n": 0}

    def _save(mass, num, srf, conc, temp, pres, h2o, rho, rj, sun, has_rho, has_rj):
        k = counter["n"]
        counter["n"] += 1
        if k != a.step:
            return
        w = lambda x: np.asarray(x)[:, rs, cs]  # noqa: E731
        np.savez(
            a.out, mass=w(mass), num=w(num), srf=w(srf), conc=w(conc), temp=w(temp), pres=w(pres),
            h2o=w(h2o), airdens=w(rho) if bool(has_rho) else np.array([]),
            rj=w(rj) if bool(has_rj) else np.array([]), lsunlight=w(sun),
            row0=np.int64(rs.start), col0=np.int64(cs.start), hour=np.int64(a.hour), step=np.int64(a.step),
        )
        print(f"saved {a.out} (window {tuple(np.asarray(temp)[:, rs, cs].shape)})", flush=True)

    orig = d3.compute_khetero_3d

    def compute_khetero_3d_recording(aero_map, aero, conc, temp, pres, h2o, **kw):
        rho, rj, sun = kw.get("airdens"), kw.get("rj"), kw.get("lsunlight")
        jax.debug.callback(
            _save, aero.mass, aero.num, aero.srf, conc, temp, pres, h2o,
            temp * 0.0 if rho is None else rho, temp[..., None] * 0.0 if rj is None else rj,
            temp > -1.0 if sun is None else sun, rho is not None, rj is not None,
        )
        return orig(aero_map, aero, conc, temp, pres, h2o, **kw)

    d3.compute_khetero_3d = compute_khetero_3d_recording
    spec = importlib.util.spec_from_file_location("run_12se1_gpu", REPO / "scripts" / "run_12se1_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main([str(cfg_path)])
    print(f"heterogeneous-rate calls seen: {counter['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
