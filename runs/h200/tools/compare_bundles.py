#!/usr/bin/env python3
"""Compare two preprocessed bundles array by array (optional reproducibility check).

    python runs/h200/tools/compare_bundles.py /path/to/bundle_A /path/to/bundle_B

Compares grid.npz, init_state.npz, beis_soilout.npz and every hourly/hour_*.npz: same keys, shapes and
dtypes, and the largest relative difference of each array (|a - b| / max(|b|, 1e-30 + 1e-6 * max|b|)).
Bundles are stored in float32, and two builds on different machines can differ in the last bits, so the
verdict is "identical", "match (float32 level, <= 1e-5)" or "DIFFER". Prints a one-line summary per file,
the worst arrays overall, and exits 0 only if every file matches.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TOL = 1.0e-5


def _cmp_file(a: Path, b: Path) -> tuple[float, list[str], list[tuple[float, str]]]:
    problems: list[str] = []
    per_key: list[tuple[float, str]] = []
    worst = 0.0
    with np.load(a, allow_pickle=False) as da, np.load(b, allow_pickle=False) as db:
        ka, kb = set(da.files), set(db.files)
        for k in sorted(ka ^ kb):
            problems.append(f"key only in {'A' if k in ka else 'B'}: {k}")
        for k in sorted(ka & kb):
            x, y = da[k], db[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                problems.append(f"{k}: shape/dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}")
                continue
            if x.dtype.kind in "biuSU":
                rel = 0.0 if np.array_equal(x, y) else float("inf")
            else:
                xf, yf = x.astype(np.float64), y.astype(np.float64)
                if not np.array_equal(np.isfinite(xf), np.isfinite(yf)):
                    rel = float("inf")
                else:
                    ok = np.isfinite(xf)
                    scale = np.abs(yf[ok]).max() if ok.any() else 0.0
                    den = np.maximum(np.abs(yf[ok]), 1e-30 + 1e-6 * scale)
                    rel = float(np.max(np.abs(xf[ok] - yf[ok]) / den)) if ok.any() else 0.0
            per_key.append((rel, f"{a.name}:{k}"))
            worst = max(worst, rel)
    return worst, problems, per_key


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    A, B = (Path(p).expanduser() for p in argv)
    names = ["grid.npz", "init_state.npz", "beis_soilout.npz"]
    hours_a = sorted(p.name for p in (A / "hourly").glob("hour_*.npz"))
    hours_b = sorted(p.name for p in (B / "hourly").glob("hour_*.npz"))
    ok_all = True
    if hours_a != hours_b:
        print(f"!! hourly files differ: {len(hours_a)} vs {len(hours_b)}")
        ok_all = False
    worst_list: list[tuple[float, str]] = []
    for rel_path in names + [f"hourly/{h}" for h in hours_a if h in hours_b]:
        pa, pb = A / rel_path, B / rel_path
        if not (pa.is_file() and pb.is_file()):
            print(f"{rel_path:24s} MISSING in {'A' if not pa.is_file() else 'B'}")
            ok_all = False
            continue
        worst, problems, per_key = _cmp_file(pa, pb)
        worst_list += per_key
        verdict = "identical" if worst == 0.0 and not problems else (
            "match" if worst <= TOL and not problems else "DIFFER")
        ok_all &= verdict != "DIFFER"
        print(f"{rel_path:24s} {verdict:9s} max rel diff {worst:.2e}" + (f"  ({len(problems)} structural)" if problems else ""))
        for p in problems[:5]:
            print("    " + p)
    print("\nlargest differences:")
    for rel, name in sorted(worst_list, reverse=True)[:10]:
        print(f"  {rel:.2e}  {name}")
    print("\nVERDICT:", "bundles match" if ok_all else "bundles DIFFER (send this output to Jiachen)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
