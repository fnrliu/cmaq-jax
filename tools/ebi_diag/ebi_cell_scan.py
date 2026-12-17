"""Run CMAQ's EBI (cmaq-jax port) on every grid cell of recorded chemistry inputs, per cell.

For each cell: EBI iterations, step halvings (NBKUPS), failure flag and the extra minutes from
CMAQ's substep-restart quirk. Reports where EBI works hard, how much the GPU's batch-at-a-time
execution costs for several batch sizes, and writes the hardest cells (concentrations and rate
constants) in the input format of the CMAQ Fortran EBI harness (tools/ebi_harness), which it
runs on them when the harness can be built (gfortran + external/CMAQ sources).

Usage:
  python tools/ebi_diag/ebi_cell_scan.py /content/out/ebi_diag/chem_inputs_step00.npz [--chunk 256] [--worst 200]
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from cmaq_jax.box import CB6r5Model  # noqa: E402
from cmaq_jax.rates import calc_rconst  # noqa: E402
from cmaq_jax.solvers.ebi_cb6r5 import ebi_integrate  # noqa: E402

HARNESS = REPO / "tools" / "ebi_harness"
FOCUS = ["O3", "NO", "NO2", "NO3", "N2O5", "HNO3", "HONO", "PNA", "OH", "HO2", "ISOP", "FORM", "PAN", "SO2"]


def _fortran_ebi(y0: np.ndarray, rki: np.ndarray, itmstep: int):
    exe = HARNESS / "build" / "ebi_box_driver"
    if not exe.is_file():
        if shutil.which("gfortran") is None or not (REPO / "external/CMAQ/CCTM/src/gas/ebi_cb6r5_ae7_aq/hrsolver.F").is_file():
            return None
        subprocess.run(["bash", str(HARNESS / "build.sh")], check=True, capture_output=True)
    n, n_spc = y0.shape
    with tempfile.TemporaryDirectory() as td:
        inp, out = Path(td) / "in.bin", Path(td) / "out.bin"
        with open(inp, "wb") as f:
            f.write(struct.pack("<iii", n, int(itmstep), 1))
            for i in range(n):
                np.ascontiguousarray(y0[i], dtype=np.float64).tofile(f)
                np.ascontiguousarray(rki[i], dtype=np.float64).tofile(f)
        subprocess.run([str(exe), str(inp), str(out)], check=True)
        raw = out.read_bytes()
    rec = n_spc * 8 + 16
    yc = np.empty((n, n_spc))
    it = np.empty(n, dtype=np.int64)
    tot = np.empty(n)
    for i in range(n):
        c = raw[i * rec:(i + 1) * rec]
        yc[i] = np.frombuffer(c[: n_spc * 8], dtype=np.float64)
        it[i], _sub, tot[i] = struct.unpack("<iid", c[n_spc * 8:])
    return yc, it, tot


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("inputs", type=Path)
    p.add_argument("--mech", default="cb6r5_ae7_aq")
    p.add_argument("--chunk", type=int, default=256, help="Cells per GPU batch for this scan (small = less waiting on hard cells).")
    p.add_argument("--worst", type=int, default=200, help="Hardest cells to save and compare with the Fortran EBI.")
    p.add_argument("--dt-sec", type=float, default=300.0)
    a = p.parse_args()

    d = np.load(a.inputs)
    conc = d["conc"]
    nz, ny, nx, n_spc = conc.shape
    n = nz * ny * nx
    model = CB6r5Model.from_mechanism(a.mech)
    spc = list(model.mech.species)
    flat = lambda k: jnp.asarray(d[k].reshape((n,) + d[k].shape[3:]))  # noqa: E731
    Y = jnp.asarray(conc.reshape(n, n_spc))
    T, P, W, RJ, HET, SW, SUN = (flat(k) for k in ("temp", "pres", "h2o", "rj", "het", "seawater", "lsunlight"))

    rates = jax.jit(jax.vmap(lambda t, p_, w, j, h, s, u: calc_rconst(model.rtab, t, p_, w, j, h, s, u)))
    ebi = jax.jit(jax.vmap(lambda y, r: ebi_integrate(y, r, a.dt_sec / 60.0, return_diagnostics=True)))

    n_iter = np.zeros(n, dtype=np.int64)
    nbk = np.zeros(n, dtype=np.int64)
    failed = np.zeros(n, dtype=bool)
    extra = np.zeros(n)
    rki_list = []
    t0 = time.time()
    slow = []
    for s in range(0, n, a.chunk):
        e = min(s + a.chunk, n)
        sl = slice(s, e)
        r = rates(T[sl], P[sl], W[sl], RJ[sl], HET[sl], SW[sl], SUN[sl])
        tc = time.time()
        _, dg = ebi(Y[sl], r)
        jax.block_until_ready(dg.n_iter)
        dt = time.time() - tc
        n_iter[sl] = np.asarray(dg.n_iter)
        nbk[sl] = np.asarray(dg.max_nbkups)
        failed[sl] = np.asarray(dg.failed)
        extra[sl] = np.asarray(dg.extra_min)
        rki_list.append(np.asarray(r))
        if dt > 2.0:
            slow.append((s, e, dt, int(n_iter[sl].max())))
            print(f"  slow batch cells {s}-{e}: {dt:.1f} s, max iterations {int(n_iter[sl].max())}, "
                  f"max halvings {int(nbk[sl].max())}", flush=True)
        if (s // a.chunk) % 200 == 0:
            print(f"  {e}/{n} cells, {time.time() - t0:.0f} s", flush=True)
    rki_all = np.concatenate(rki_list)
    wall = time.time() - t0

    kji = np.stack(np.unravel_index(np.arange(n), (nz, ny, nx)), axis=1)
    pct = {q: int(np.percentile(n_iter, q)) for q in (50, 90, 99, 99.9, 100)}
    report = {
        "inputs": str(a.inputs), "cells": n, "scan_wall_s": round(wall, 1), "batch": a.chunk,
        "iterations_percentiles": pct,
        "cells_with_halvings": int((nbk > 0).sum()), "max_halvings": int(nbk.max()),
        "failed_cells": int(failed.sum()), "cells_with_extra_minutes": int((extra > 0).sum()),
        "sunlit_cells": int(np.asarray(SUN).sum()),
    }
    # GPU batch penalty: each batch runs as long as its hardest cell
    report["batch_cost_vs_ideal"] = {
        str(c): round(float(sum(n_iter[i:i + c].max() * len(n_iter[i:i + c]) for i in range(0, n, c)) / max(n_iter.sum(), 1)), 2)
        for c in (64, 256, 1024, 2368)
    }
    order = np.argsort(-n_iter)[: a.worst]
    print(json.dumps(report, indent=2))
    print("\nHardest cells (layer, row, col are 0-based):")
    print(f"{'layer':>5s} {'row':>4s} {'col':>4s} {'iters':>7s} {'halv':>5s} {'extra':>6s} {'T':>6s} {'sun':>4s}  " + " ".join(f"{s:>9s}" for s in FOCUS if s in spc))
    for i in order[:25]:
        k, j, x = kji[i]
        vals = " ".join(f"{conc.reshape(n, n_spc)[i, spc.index(s)]:9.2e}" for s in FOCUS if s in spc)
        print(f"{k:5d} {j:4d} {x:4d} {n_iter[i]:7d} {nbk[i]:5d} {extra[i]:6.2f} {float(T[i]):6.1f} {int(bool(SUN[i])):4d}  {vals}")
    by_layer = np.bincount(kji[order, 0], minlength=nz)
    print("hardest-cell count by layer:", {int(k): int(c) for k, c in enumerate(by_layer) if c})

    out = a.inputs.with_name(a.inputs.stem + "_ebi_scan.npz")
    np.savez(out, n_iter=n_iter.reshape(nz, ny, nx), nbkups=nbk.reshape(nz, ny, nx),
             failed=failed.reshape(nz, ny, nx), extra_min=extra.reshape(nz, ny, nx),
             worst_index=order, worst_kji=kji[order], worst_y0=np.asarray(Y)[order], worst_rki=rki_all[order])
    print("saved", out)

    fr = _fortran_ebi(np.asarray(Y)[order], rki_all[order], int(a.dt_sec))
    if fr is None:
        print("Fortran harness not available here (needs gfortran and external/CMAQ); hardest cells saved for comparison.")
    else:
        _, it_f, tot_f = fr
        same = int((it_f == n_iter[order]).sum())
        print(f"\nCMAQ Fortran EBI on the {len(order)} hardest cells: same iteration count in {same}/{len(order)} cells")
        print(f"  iterations  cmaq-jax max {int(n_iter[order].max())}, Fortran max {int(it_f.max())}")
        print(f"  Fortran integrated more than {a.dt_sec / 60:.1f} min (restart quirk) in {int((tot_f > a.dt_sec / 60 + 1e-9).sum())} cells")
        report["fortran_same_iterations"] = f"{same}/{len(order)}"
        report["fortran_max_iterations"] = int(it_f.max())
    a.inputs.with_name(a.inputs.stem + "_ebi_scan.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
