"""Recompute the synchronization step CMAQ v6.0 would pick for each hour of a bundle.

CMAQ logs its per-hour choice ("Computed synchronization step"), but the EPA 12SE1 reference
ships without logs. This applies advstep.F's rule to the bundle's hourly winds instead:

  * ADVLAYR: the layer whose top interface is nearest SIGMA_SYNC_TOP (default 0.7), same search
    as advstep.F.
  * WIND_IDX(L) = max over the domain of |u|/dx1 and |v|/dx2, taken at the start and the end of
    the hour (advstep.F uses max(WIND_IDX_BEG, WIND_IDX_END)).
  * SYNC = the largest 3600/REP <= CTM_MAXSYNC with max(WIND_IDX(1:ADVLAYR)) * SYNC < CTM_ADV_CFL,
    raised to CTM_MINSYNC if smaller (advection is then substepped inside it).

CMAQ uses contravariant winds (UHAT_JD/DJ), which include the map-scale factor. Bundles built from
UWINDC/VWINDC hold true winds, so when grid.npz has msfd2 the step is also reported with winds
multiplied by the face map-scale factor. If both columns agree, the conclusion does not depend on
which winds the bundle holds. All faces are included, which can only make the estimate stricter.

Usage: python runs/h200/tools/cmaq_sync_steps.py BUNDLE_DIR [--out sync_steps.json]
       [--cfl 0.95] [--maxsync 300] [--minsync 60] [--sigma-top 0.7]
Defaults are the EPA 12SE1 and 12US1 run-script values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def advlayr(vglvs: np.ndarray, sigst: float) -> int:
    """1-based number of layers that set the sync step (advstep.F logic)."""
    nlays = len(vglvs) - 1
    if sigst == vglvs[nlays]:
        return nlays
    for k in range(1, nlays + 1):  # Fortran K = 1..NLAYS, VGLVS_GD(K+1) -> vglvs[k]
        if sigst >= vglvs[k]:
            return k if (sigst - vglvs[k]) <= (vglvs[k - 1] - sigst) else k - 1
    return nlays


def cmaq_sync(mx_uovdx: float, *, cfl: float, maxsync: int, minsync: int, ostep: int = 3600) -> int | None:
    """advstep.F: largest divisor step of the output step that satisfies MAXSYNC and the CFL limit."""
    for rep in range(1, ostep + 1):
        if ostep % rep:
            continue
        sync = ostep // rep
        if sync <= maxsync and mx_uovdx * sync < cfl:
            return sync if sync >= minsync else minsync
    return None


def wind_index(u: np.ndarray, v: np.ndarray, dx1: float, dx2: float, nl: int) -> np.ndarray:
    """Per-layer max(|u|/dx1, |v|/dx2) over the domain for the lowest `nl` layers."""
    uu = np.abs(np.asarray(u[:nl], dtype=np.float64)).reshape(nl, -1).max(axis=1) / dx1
    vv = np.abs(np.asarray(v[:nl], dtype=np.float64)).reshape(nl, -1).max(axis=1) / dx2
    return np.maximum(uu, vv)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("bundle_dir", type=Path)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--cfl", type=float, default=0.95)
    p.add_argument("--maxsync", type=int, default=300)
    p.add_argument("--minsync", type=int, default=60)
    p.add_argument("--sigma-top", type=float, default=0.7)
    a = p.parse_args(argv)

    g = np.load(a.bundle_dir / "grid.npz", allow_pickle=True)
    vglvs = np.asarray(g["x3face"], dtype=np.float64)
    dx1 = float(np.asarray(g["dx1"]).ravel()[0])
    dx2 = float(np.asarray(g["dx2"]).ravel()[0])
    if not (vglvs[0] > vglvs[-1]):
        print("WARNING: x3face is not decreasing sigma (1 -> 0); ADVLAYR may be wrong.", file=sys.stderr)
    nl = advlayr(vglvs, a.sigma_top)
    msf_u = msf_v = None
    if "msfd2" in g.files:
        m = np.sqrt(np.asarray(g["msfd2"], dtype=np.float64))
        if m.ndim == 3:
            m = m[0]
        msf_u = 0.5 * (m[:-1, :] + m[1:, :])  # (ny, nx+1) x-faces
        msf_v = 0.5 * (m[:, :-1] + m[:, 1:])  # (ny+1, nx) y-faces

    files = sorted((a.bundle_dir / "hourly").glob("hour_*.npz"))
    if not files:
        print(f"no hourly files under {a.bundle_dir / 'hourly'}", file=sys.stderr)
        return 1

    def load(path: Path):
        z = np.load(path, allow_pickle=True)
        u, v = np.asarray(z["u"]), np.asarray(z["v"])
        raw = wind_index(u, v, dx1, dx2, nl)
        if msf_u is not None and msf_u.shape == u.shape[1:] and msf_v.shape == v.shape[1:]:
            scaled = wind_index(u * msf_u, v * msf_v, dx1, dx2, nl)
        else:
            scaled = None
        return raw, scaled

    idx = [load(f) for f in files]
    kw = dict(cfl=a.cfl, maxsync=a.maxsync, minsync=a.minsync)
    thresh_ms = a.cfl * min(dx1, dx2) / a.maxsync
    rows = []
    for h in range(len(files)):
        raw0, sc0 = idx[h]
        has_end = h + 1 < len(files)
        raw = np.maximum(raw0, idx[h + 1][0]) if has_end else raw0
        sc = None
        if sc0 is not None:
            sc = np.maximum(sc0, idx[h + 1][1]) if has_end else sc0
        mx = float(raw.max())
        row = {
            "hour": h,
            "sync_s": cmaq_sync(mx, **kw),
            "max_wind_component_ms": mx * min(dx1, dx2),
            "layer_of_max": int(raw.argmax()) + 1,
            "end_of_hour_winds": has_end,
        }
        if sc is not None:
            row["sync_s_map_scaled"] = cmaq_sync(float(sc.max()), **kw)
            row["max_wind_component_map_scaled_ms"] = float(sc.max()) * min(dx1, dx2)
        rows.append(row)

    def short(key):
        vals = [r[key] for r in rows if key in r]
        return {"hours": len(vals), "below_maxsync": sum(1 for s in vals if s is None or s < a.maxsync),
                "min_sync_s": min((s for s in vals if s is not None), default=None)}

    summary = {
        "settings": {"cfl": a.cfl, "maxsync": a.maxsync, "minsync": a.minsync, "sigma_sync_top": a.sigma_top,
                     "advlayr": nl, "sigma_at_advlayr_top": float(vglvs[nl]), "dx1_m": dx1, "dx2_m": dx2,
                     "wind_threshold_at_maxsync_ms": thresh_ms},
        "raw_winds": short("sync_s"),
        "map_scaled_winds": short("sync_s_map_scaled") if msf_u is not None else None,
        "hours": rows,
    }
    if a.out:
        a.out.write_text(json.dumps(summary, indent=2))

    print(f"CMAQ sync step from bundle winds: layers 1-{nl} (sigma >= {vglvs[nl]:.3f}), CFL {a.cfl}, "
          f"max {a.maxsync} s -> threshold {thresh_ms:.1f} m/s")
    peak = max(rows, key=lambda r: r["max_wind_component_ms"])
    print(f"  fastest wind component in those layers: {peak['max_wind_component_ms']:.1f} m/s "
          f"(hour {peak['hour']}, layer {peak['layer_of_max']})")
    for label, key in (("raw winds", "sync_s"), ("map-scaled winds", "sync_s_map_scaled")):
        vals = [r for r in rows if key in r]
        if not vals:
            continue
        short_hours = [r["hour"] for r in vals if r[key] is None or r[key] < a.maxsync]
        if short_hours:
            steps = sorted({r[key] for r in vals if r[key] is not None and r[key] < a.maxsync})
            print(f"  {label}: CMAQ would use < {a.maxsync} s in {len(short_hours)}/{len(vals)} hours "
                  f"(steps {steps}; hours {short_hours[:20]}{' ...' if len(short_hours) > 20 else ''})")
        else:
            print(f"  {label}: CMAQ would use {a.maxsync} s in all {len(vals)} hours "
                  f"(same as cmaq-jax's fixed step)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
