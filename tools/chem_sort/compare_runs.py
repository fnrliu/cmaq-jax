"""Compare a sorted run with two runs of `chem_sort: none`, using the float64 restart files.

  python tools/chem_sort/compare_runs.py CONFIG.yaml

  none_1: run_a/restart_hour_0019.npz
  none_2: run_b/restart_hour_0019.npz
  sorted: run_c/restart_hour_0019.npz
  out: same_results.json

The two `none` runs give the run-to-run noise. The sorted run passes for a species when neither its
largest nor its mean absolute difference from `none_1` exceeds that noise. The hourly output files
are float32, so they are not used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from cmaq_jax.aero import build_aero_mech_map, compute_pm25  # noqa: E402
from cmaq_jax.aero_data import AeroState  # noqa: E402
from cmaq_jax.box import CB6r5Model  # noqa: E402


def load_fields(path: str) -> dict[str, np.ndarray]:
    """O3 and NO [ppbV] and dry PM2.5 [ug m-3] on the full 3D grid."""
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    spc = model.mech.species_index
    with np.load(path) as d:
        aero = AeroState(mass=d["aero_mass"], num=d["aero_num"], srf=d["aero_srf"])
        out = {s: 1.0e3 * d["conc"][..., spc[s]] for s in ("O3", "NO")}
    out["PM25"] = np.asarray(compute_pm25(build_aero_mech_map(model.mech).aero_table, aero))
    return out


def diff(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    d = np.abs(a - b)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "cells_different": int((d > 0).sum())}


def compare(none_1: dict, none_2: dict, sorted_run: dict) -> dict:
    res = {}
    for k in none_1:
        noise, s1, s2 = (diff(none_1[k], none_2[k]), diff(none_1[k], sorted_run[k]),
                         diff(none_2[k], sorted_run[k]))
        res[k] = {"none_vs_none": noise, "sorted_vs_none_1": s1, "sorted_vs_none_2": s2,
                  "within_noise": all(s1[q] <= noise[q] for q in ("max_abs", "mean_abs"))}
    return res


def main(cfg_path: str) -> dict:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    res = compare(*(load_fields(cfg[k]) for k in ("none_1", "none_2", "sorted")))
    Path(cfg["out"]).write_text(json.dumps(res, indent=1))
    for k, r in res.items():
        print(f"{k:5s} {'within noise' if r['within_noise'] else 'LARGER THAN NOISE'}")
        for q in ("none_vs_none", "sorted_vs_none_1", "sorted_vs_none_2"):
            print(f"      {q:17s} max {r[q]['max_abs']:.3e}  mean {r[q]['mean_abs']:.3e}  "
                  f"cells different {r[q]['cells_different']}")
    return res


if __name__ == "__main__":
    main(sys.argv[1])
