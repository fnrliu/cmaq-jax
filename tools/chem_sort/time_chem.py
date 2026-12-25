"""Time one captured chemistry step for each `chem_sort` setting. Everything is set in a YAML file.

  python tools/chem_sort/time_chem.py CONFIG.yaml

  inputs: chem_inputs_step01.npz     # from tools/ebi_diag/capture_chem_inputs.py
  prev_counts: prev_counts.npz       # last step's solver counts per cell: arrays `ebi` and `ros3`
  solvers: [ebi, ros3]
  settings: [none, no_conc, step_count]
  chunks: [auto, auto_x2]            # or integers
  repeats: 5                         # warm repeats, taken in turn across the settings
  out: timing.json

`passes` is the sum over chunks of the largest per-cell iteration count in the chunk. The sort
(key, argsort, reordering all inputs) and the unsort (concentrations back to grid order) are also
timed on their own. Results are rewritten after every solver and chunk size.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import cmaq_jax  # noqa: E402
from cmaq_jax.box import CB6r5Model  # noqa: E402
from cmaq_jax.driver_3d import _chem_sort_permutation, chem_3d_step  # noqa: E402
from cmaq_jax.hardware import resolve_auto_chunk_profile  # noqa: E402
from cmaq_jax.solvers.ros3 import ROS3Config  # noqa: E402

FIELDS = ("conc", "temp", "pres", "h2o", "rj", "het", "seawater", "lsunlight")


def count_passes(counts: np.ndarray, order: np.ndarray, chunk: int) -> int:
    x = counts.ravel()[order]
    x = np.concatenate([x, np.repeat(x[-1:], (-x.size) % chunk)])
    return int(x.reshape(-1, chunk).max(axis=1).sum())


def timed(fn, *args) -> tuple[float, object]:
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    return time.perf_counter() - t0, out


def main(cfg_path: str) -> dict:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    no_idx = model.mech.species_index["NO"]
    with np.load(cfg["inputs"]) as d:
        fields = tuple(jnp.asarray(d[k]) for k in FIELDS)
    prev = np.load(cfg["prev_counts"])
    shape = fields[0].shape[:3]
    n = int(np.prod(shape))
    auto = resolve_auto_chunk_profile(nz=shape[0], ny=shape[1], nx=shape[2]).chem_chunk_size or n
    chunks = [{"auto": auto, "auto_x2": 2 * auto}.get(c, c) for c in cfg["chunks"]]
    ros3 = ROS3Config(rtol=1.0e-3, atol=1.0e-7, max_steps=128)
    res = {"device": str(jax.devices()[0]), "device_kind": jax.devices()[0].device_kind,
           "cmaq_jax": cmaq_jax.__file__, "auto_chunk": int(auto), "cells": n, "cases": []}
    print(json.dumps(res), flush=True)

    for solver in cfg["solvers"]:
        counts_prev = jnp.asarray(prev[solver].reshape(shape), dtype=jnp.int32)

        def sort_only(f, cnt, mode):
            perm = _chem_sort_permutation(mode, f[0], no_idx, cnt)
            inv = jnp.zeros_like(perm).at[perm].set(
                jnp.arange(n, dtype=perm.dtype), unique_indices=True)
            return inv, tuple(
                jnp.take(a.reshape((n,) + a.shape[3:]), perm, axis=0, mode="clip",
                         unique_indices=True) for a in f)

        sort_jit = jax.jit(sort_only, static_argnums=2)
        unsort_jit = jax.jit(
            lambda y, inv: jnp.take(y, inv, axis=0, mode="clip", unique_indices=True))

        for chunk in chunks:
            def step(f, cnt, mode, chunk=int(chunk)):
                c, t, p, w, j, h, sw, sun = f
                met = SimpleNamespace(temp=t, pres=p, h2o=w, rj=j, het=h, seawater=sw,
                                      lsunlight=sun)
                return chem_3d_step(
                    model.rtab, model.ktab, c, met, 300.0, config=ros3, chem_solver=solver,
                    sparse_pattern=model.sparse_lu, chunk_size=chunk, return_diagnostics=True,
                    chem_sort=mode, no_idx=no_idx, step_counts=cnt,
                    return_step_counts=mode == "step_count")

            step_jit = jax.jit(step, static_argnums=2)
            compiled = {m: step_jit.lower(fields, counts_prev, m).compile() for m in cfg["settings"]}
            times: dict[str, list[float]] = {m: [] for m in compiled}
            counts = None
            for rep in range(int(cfg["repeats"]) + 1):  # the first round warms up
                for m, fn in compiled.items():
                    dt, out = timed(fn, fields, counts_prev)
                    if m == "step_count" and counts is None:
                        counts = np.asarray(out[-1])
                    if rep:
                        times[m].append(dt)
                    del out
            for m, ts in times.items():
                case = {"solver": solver, "chunk": int(chunk), "setting": m,
                        "chem_s": ts, "chem_median_s": float(np.median(ts))}
                order = np.arange(n)
                if m != "none":
                    order = np.asarray(_chem_sort_permutation(m, fields[0], no_idx, counts_prev))
                    ss, us = [], []
                    for rep in range(int(cfg["repeats"]) + 1):
                        dt, (inv, srt) = timed(sort_jit, fields, counts_prev, m)
                        du, _ = timed(unsort_jit, srt[0], inv)
                        if rep:
                            ss.append(dt)
                            us.append(du)
                    case.update(sort_median_s=float(np.median(ss)),
                                unsort_median_s=float(np.median(us)))
                if counts is not None:
                    case["passes"] = count_passes(counts, order, int(chunk))
                res["cases"].append(case)
                print(json.dumps(case), flush=True)
            Path(cfg["out"]).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main(sys.argv[1])
