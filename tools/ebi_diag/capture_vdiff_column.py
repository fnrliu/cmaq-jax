"""Save the exact inputs and outputs of VDIFF for chosen grid columns at chosen sync steps.

Replays one hour with ROS3 from a restart file. At each requested sync step it saves, for each
requested (row, col), every array leaf of the `vdiff_3d_step` inputs (State3D and Met3D) and of its
output State3D, sliced to that column, plus dt and the scalar keyword arguments. The file lets a
single-column VDIFF call be replayed and compared offline.

Usage:
  python tools/ebi_diag/capture_vdiff_column.py --config CFG.yaml --restart restart_hour_0012.npz \
      --hour 12 --steps 7,9 --columns "54,65;1,48" --out /content/out/ebi_diag/vdiff_columns.npz

Keys: "s{step:02d}_r{row}_c{col}/{in|out}/{path}" with path like "state.aero.mass" or "met.kz";
array leaves with a (ny, nx) pair of axes are sliced at (row, col) on those axes, others are saved whole.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import jax
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cmaq_jax.driver_3d as d3  # noqa: E402


def _keystr(path) -> str:
    out = []
    for k in path:
        out.append(str(getattr(k, "name", getattr(k, "key", getattr(k, "idx", k)))))
    return ".".join(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--restart", type=Path, required=True)
    p.add_argument("--hour", type=int, required=True)
    p.add_argument("--steps", default="7")
    p.add_argument("--columns", default="54,65")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    steps = {int(s) for s in a.steps.split(",")}
    cols = [tuple(int(v) for v in c.split(",")) for c in a.columns.split(";") if c]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text())
    run = dict(raw["run"])
    run.update(start_hour=a.hour, hours=1, output_dir=str(a.out.parent / "replay_vdiff"))
    run["restart"] = {"resume_from": str(a.restart)}
    adv = dict(run.get("advanced") or {})
    adv["chem_solver"] = "ros3"
    run["advanced"] = adv
    cfg_path = a.out.with_suffix(".yaml")
    cfg_path.write_text(yaml.safe_dump({"shared": raw.get("shared", {}), "run": run}, sort_keys=False))

    saved: dict[str, np.ndarray] = {}
    meta: dict[str, object] = {"hour": a.hour, "columns": cols, "steps": sorted(steps)}
    counter = {"n": 0}
    grid = {}

    def _slice(x: np.ndarray, r: int, c: int) -> np.ndarray:
        ny, nx = grid["ny"], grid["nx"]
        for ax in range(x.ndim - 1):
            if x.shape[ax] == ny and x.shape[ax + 1] == nx:
                return np.take(np.take(x, r, axis=ax), c, axis=ax)
        return x

    def _make_cb(tag: str, paths: list[str], step_ref: dict):
        def cb(*leaves):
            step = step_ref["step"]
            if step not in steps:
                return
            for (r, c) in cols:
                for pth, leaf in zip(paths, leaves):
                    saved[f"s{step:02d}_r{r}_c{c}/{tag}/{pth}"] = _slice(np.asarray(leaf), r, c)
        return cb

    orig = d3.vdiff_3d_step

    def vdiff_w(state, met, dt_sec, *args, **kw):
        if not grid:
            nz, ny, nx = state.conc.shape[:3]
            grid.update(nz=nz, ny=ny, nx=nx)
        step_ref = {"step": None}

        def tick():
            step_ref["step"] = counter["n"]
            counter["n"] += 1

        jax.debug.callback(lambda *_: tick(), state.conc[0, 0, 0, 0])
        flat_in = jax.tree_util.tree_flatten_with_path({"state": state, "met": met, "dt": dt_sec})[0]
        flat_in = [(leaf, _keystr(pth)) for pth, leaf in flat_in if hasattr(leaf, "shape")]
        lv_in, paths_in = [l for l, _ in flat_in], [k for _, k in flat_in]
        jax.debug.callback(_make_cb("in", paths_in, step_ref), *lv_in)
        if "scalars" not in meta:
            meta["scalars"] = {k: v for k, v in kw.items() if isinstance(v, (bool, int, float, str, type(None)))}
            meta["positional_extra"] = len(args)
        out = orig(state, met, dt_sec, *args, **kw)
        flat_out = [(leaf, _keystr(pth)) for pth, leaf in jax.tree_util.tree_flatten_with_path(out)[0] if hasattr(leaf, "shape")]
        jax.debug.callback(_make_cb("out", ["state." + p for _, p in flat_out], step_ref), *[l for l, _ in flat_out])
        return out

    d3.vdiff_3d_step = vdiff_w
    spec = importlib.util.spec_from_file_location("run_12se1_gpu", REPO / "scripts" / "run_12se1_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main([str(cfg_path)])

    meta["grid"] = grid
    np.savez_compressed(a.out, _meta_json=np.array(json.dumps(meta)), **saved)
    print(f"VDIFF calls seen: {counter['n']}; saved {len(saved)} arrays to {a.out}")
    for k in sorted(saved)[:12]:
        print(f"  {k}: {saved[k].shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
