"""Compare two forward runs hour by hour (surface O3 and PM2.5).

Usage: python runs/h200/tools/compare_forward.py RUN_A_DIR RUN_B_DIR OUT_JSON
Used for step 6 (ROS3 with ros3_max_steps 128 vs 512). Reads aconc_aelmo_hour_*.npz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _surface(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as z:
        species = [str(s) for s in z["gas_species"]]
        o3 = np.asarray(z["gas_aconc"][0, :, :, species.index("O3")], dtype=np.float64) * 1.0e3
        pm = np.asarray(z["aelmo_PM25_TOT"][0], dtype=np.float64) if "aelmo_PM25_TOT" in z else None
    return o3, pm


def main() -> int:
    a, b, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    hours = sorted(p.name for p in a.glob("aconc_aelmo_hour_*.npz") if (b / p.name).is_file())
    if not hours:
        print("no matching hourly files")
        return 1
    rec = {"hours": len(hours), "o3": {}, "pm25": {}}
    o3_abs, o3_rel, pm_abs, pm_rel = [], [], [], []
    for name in hours:
        oa, pa = _surface(a / name)
        ob, pb = _surface(b / name)
        o3_abs.append(np.abs(ob - oa).max())
        o3_rel.append(np.median(np.abs(ob - oa) / np.maximum(np.abs(oa), 1e-6)))
        if pa is not None and pb is not None:
            pm_abs.append(np.abs(pb - pa).max())
            pm_rel.append(np.median(np.abs(pb - pa) / np.maximum(np.abs(pa), 1e-6)))
    rec["o3"] = {"max_abs_ppb": float(max(o3_abs)), "max_hourly_median_rel": float(max(o3_rel))}
    if pm_abs:
        rec["pm25"] = {"max_abs_ugm3": float(max(pm_abs)), "max_hourly_median_rel": float(max(pm_rel))}
    out.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
