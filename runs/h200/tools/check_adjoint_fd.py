"""Compare the 23-hour adjoint (step 3) with brute-force central differences (step 3b).

Step 3b runs the full forward model from hour 0 for 23 hours with domain-wide NOx (NO+NO2)
emissions scaled by 0.95, 1.00, 1.05 and ISOP by 0.90 and 1.10 (at NOx 1.00), and records the
same objective as the adjoint: mean surface O3 [ppb] over the Atlanta 5x5 box, hours 15-22.

Because every hour and cell of a species is scaled together, dJ/d(scale) equals the adjoint's
total_grad_by_species summed over the scaled species:

  NOx : (J(1.05) - J(0.95)) / 0.10   vs  g[NO] + g[NO2]
  ISOP: (J(1.10) - J(0.90)) / 0.20   vs  g[ISOP]

The baseline J(1.00) must equal the adjoint's loss, which confirms both use the same objective.
Brute force includes every path the adjoint leaves out (e.g. the stop-gradient through
coarse-mode reverse ISORROPIA), so agreement bounds what that omission costs.

Usage: python runs/h200/tools/check_adjoint_fd.py OUT_ROOT
Writes OUT_ROOT/03_adjoint_fd_check.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    root = Path(sys.argv[1])
    adj_path = root / "03_adjoint_23h_atlanta" / "adjoint_sensitivities.npz"
    sweep_path = root / "03b_adjoint_bruteforce_23h" / "sweep_results.json"
    if not adj_path.is_file() or not sweep_path.is_file():
        print(f"missing {adj_path if not adj_path.is_file() else sweep_path}; skipping check")
        return 0
    z = np.load(adj_path, allow_pickle=True)
    ctrl = [str(s) for s in z["ctrl_species"]]
    g = np.asarray(z["total_grad_by_species"], dtype=np.float64)
    loss = float(z["loss"])
    sweep = json.loads(sweep_path.read_text())
    by_label = {str(r["label"]): float(r["o3_ppb"]) for r in sweep["scenarios"]}

    def j(label: str) -> float:
        if label not in by_label:
            raise KeyError(f"sweep has no scenario {label!r}; found {sorted(by_label)}")
        return by_label[label]

    checks = {
        "NOx": ((j("nox_1.05") - j("nox_0.95")) / 0.10, g[ctrl.index("NO")] + g[ctrl.index("NO2")]),
        "ISOP": ((j("nox_1.00_isop_1.10") - j("nox_1.00_isop_0.90")) / 0.20, g[ctrl.index("ISOP")]),
    }
    report = {
        "objective": {
            "adjoint_loss": loss,
            "bruteforce_baseline": j("nox_1.00"),
            "rel_diff": abs(j("nox_1.00") - loss) / max(abs(loss), 1e-300),
        }
    }
    print(f"objective J: adjoint {loss:.6f}  brute force {j('nox_1.00'):.6f}  "
          f"rel diff {report['objective']['rel_diff']:.2e}")
    print(f"{'direction':10s} {'brute-force dJ/ds':>18s} {'adjoint':>14s} {'rel diff':>10s}")
    for name, (fd, adj) in checks.items():
        rel = abs(fd - adj) / max(abs(fd), abs(adj), 1e-300)
        report[name] = {"bruteforce_ppb": fd, "adjoint_ppb": float(adj), "rel_diff": rel}
        print(f"{name:10s} {fd:18.6e} {adj:14.6e} {rel:10.2e}")
    (root / "03_adjoint_fd_check.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
