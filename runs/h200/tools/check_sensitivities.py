"""Cross-check the 8-hour DDM, HDDM and HVP runs (steps 4 and 5), which share one objective,
start state and NOx direction v. They are computed by different AD paths, so they should agree:

  J        : loss                        (HVP, DDM, HDDM)
  dJ/du.v  : loss_dot (HVP, DDM), d1_loss (HDDM)
  v.H.v    : sum_k w_k * total_hvp_by_species[k] (HVP), d2_loss (HDDM)

Usage: python runs/h200/tools/check_sensitivities.py OUT_ROOT
Writes OUT_ROOT/05_sensitivity_crosscheck.json and prints a table.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _weights(spec: str) -> dict[str, float]:
    out = {}
    for item in spec.split(","):
        k, v = item.split(":")
        out[k.strip()] = float(v)
    return out


def main() -> int:
    root = Path(sys.argv[1])
    w = _weights("NO:1.0,NO2:1.0")  # must match tangent_weights in configs 04/05
    files = {
        "hvp": root / "04_hvp_8h_atlanta" / "hvp_sensitivities.npz",
        "ddm": root / "05_ddm_8h_atlanta" / "ddm_sensitivities.npz",
        "hddm": root / "05_hddm_8h_atlanta" / "hddm_sensitivities.npz",
    }
    missing = [k for k, p in files.items() if not p.is_file()]
    if missing:
        print(f"missing outputs for {missing}; skipping cross-check")
        return 0
    d = {k: dict(np.load(p, allow_pickle=False)) for k, p in files.items()}

    ctrl = [str(s) for s in d["hvp"]["ctrl_species"]]
    hvp_by_sp = np.asarray(d["hvp"]["total_hvp_by_species"], dtype=np.float64)
    vhv_hvp = float(sum(w.get(s, 0.0) * hvp_by_sp[i] for i, s in enumerate(ctrl)))

    rows = {
        "J": {
            "hvp": float(d["hvp"]["loss"]),
            "ddm": float(d["ddm"]["loss"]),
            "hddm": float(d["hddm"]["loss"]),
        },
        "dJ/du.v": {
            "hvp": float(d["hvp"]["loss_dot"]),
            "ddm": float(d["ddm"]["loss_dot"]),
            "hddm": float(d["hddm"]["d1_loss"]),
        },
        "v.H.v": {
            "hvp": vhv_hvp,
            "hddm": float(d["hddm"]["d2_loss"]),
        },
    }
    report = {}
    print(f"{'quantity':10s} {'HVP':>14s} {'DDM':>14s} {'HDDM':>14s} {'max rel diff':>13s}")
    for name, vals in rows.items():
        arr = np.array(list(vals.values()))
        ref = max(abs(arr).max(), 1e-300)
        rel = float((arr.max() - arr.min()) / ref)
        report[name] = {**vals, "max_rel_diff": rel}
        cells = [f"{vals.get(k, float('nan')):14.6e}" for k in ("hvp", "ddm", "hddm")]
        print(f"{name:10s} {' '.join(cells)} {rel:13.2e}")
    (root / "05_sensitivity_crosscheck.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
