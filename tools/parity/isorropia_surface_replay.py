"""Replay CMAQ surface cells in forward subcase P13 through Fortran ISORROPIA II, ``exact`` and ``cmaq``.

Usage::

    PYTHONPATH=src python tools/parity/isorropia_surface_replay.py CONFIG.yaml

Config (YAML)::

    inputs: /path/replay_inputs.npz        # W (..., 8) [mol m^-3] Na,SO4,NH4,NO3,Cl,Ca,K,Mg; RH; T
    fortran_bin: /path/eval_isorropia      # CMAQ v6.0 ISORROPIA II driver (tests/test_isorropia.py protocol)
    output: /path/replay_result.json       # summary and per-cell list
    fortran: {iacalc: 0, nsweep: 50, maxit: 500, eps: 1.0e-10, epsact: 1.0e-6}   # optional
    chunk: 2048                             # optional JAX batch size

Cells are selected with the JAX ``P13`` regime test (``SO4RAT >= 2``, ``CRNARAT >= 2``,
``CRRAT > 2``, ``SO4 > 0``). Cells that Fortran does not solve as ``P13`` (``ISRP4F`` trims
excess Ca, Na, Mg or K before choosing the case; JAX does not) are listed and excluded.

Pass limits for ``cmaq`` vs Fortran, per species (NO3, NH4, Cl): median |relative difference|
< 0.1 % and 99th percentile < 1 %, ignoring cells where the Fortran value is < 0.001 ug m^-3.
Every cell with |dNO3| > 0.05 ug m^-3 is listed.
"""
from __future__ import annotations

import json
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
import yaml  # noqa: E402

import cmaq_jax  # noqa: E402
from cmaq_jax.isorropia import _cmaq_p13_prealloc, isorropia_forward  # noqa: E402

SPECIES = {"NO3": (6, 62.0049), "NH4": (2, 18.0385), "Cl": (3, 35.453)}  # aerliq index, g/mol
MIN_UG = 1.0e-3
LIMIT_MED_PCT, LIMIT_P99_PCT = 0.1, 1.0
LIST_DNO3_UG = 0.05


def run_fortran(binary: Path, wi, rh, temp, *, iacalc=0, nsweep=50, maxit=500, eps=1e-10, epsact=1e-6, nadj=1):
    """Forward metastable ISORROPIA II via the eval_isorropia driver; returns aerliq, gas, water, scase."""
    n = len(wi)
    with tempfile.TemporaryDirectory() as td:
        fin, fout = Path(td) / "in.bin", Path(td) / "out.bin"
        with fin.open("wb") as f:
            f.write(struct.pack("<iiiiddi", n, iacalc, nsweep, maxit, eps, epsact, nadj))
            for k in range(n):
                f.write(np.asarray(wi[k], dtype=np.float64).tobytes())
                f.write(struct.pack("<dddd", float(rh[k]), float(temp[k]), 0.0, 1.0))
        subprocess.run([str(binary), str(fin), str(fout)], check=True, capture_output=True)
        raw = fout.read_bytes()
    fmt = "<124di16s"
    size = struct.calcsize(fmt)
    if len(raw) != n * size:
        raise RuntimeError(f"unexpected Fortran output size {len(raw)} for {n} cases (need the SCASI driver)")
    aerliq, gas, water, scase = [], [], [], []
    for k in range(n):
        v = struct.unpack(fmt, raw[k * size:(k + 1) * size])
        d = np.asarray(v[:124])
        gas.append(d[8:11]); aerliq.append(d[11:26]); water.append(d[54]); scase.append(v[125].decode().strip())
    return np.array(aerliq), np.array(gas), np.array(water), np.array(scase)


def run_jax(wi, rh, temp, p13: str, chunk: int):
    """Batched forward ISORROPIA in fixed-size chunks (one compile); returns aerliq, gas, water."""
    fn = jax.jit(lambda w, r, t: isorropia_forward(w, r, t, p13=p13))
    out_a, out_g, out_w = [], [], []
    for s in range(0, len(wi), chunk):
        w, r, t = wi[s:s + chunk], rh[s:s + chunk], temp[s:s + chunk]
        pad = chunk - len(w)
        if pad:
            w = np.concatenate([w, np.repeat(w[-1:], pad, 0)])
            r = np.concatenate([r, np.repeat(r[-1:], pad)])
            t = np.concatenate([t, np.repeat(t[-1:], pad)])
        res = fn(jnp.asarray(w), jnp.asarray(r), jnp.asarray(t))
        keep = chunk - pad
        out_a.append(np.asarray(res.aerliq)[:keep]); out_g.append(np.asarray(res.gas)[:keep])
        out_w.append(np.asarray(res.water)[:keep])
    return np.concatenate(out_a), np.concatenate(out_g), np.concatenate(out_w)


def rel_stats(jax_v, ftn_v, mw):
    big = ftn_v * mw * 1e6 >= MIN_UG
    rel = np.abs(jax_v[big] / ftn_v[big] - 1.0) * 100.0
    if rel.size == 0:
        return {"n": 0}
    return {"n": int(big.sum()), "median_pct": float(np.median(rel)), "p99_pct": float(np.percentile(rel, 99)),
            "max_pct": float(rel.max()), "max_abs_ug": float(np.max(np.abs(jax_v - ftn_v)) * mw * 1e6)}


def main(cfg_path: str) -> int:
    print("cmaq_jax:", cmaq_jax.__file__, flush=True)
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    z = np.load(cfg["inputs"])
    W, RH, T = z["W"], z["RH"], z["T"]
    chunk = int(cfg.get("chunk", 2048))
    fopts = dict(iacalc=0, nsweep=50, maxit=500, eps=1e-10, epsact=1e-6)
    fopts.update(cfg.get("fortran", {}))

    is_p13 = np.asarray(jax.vmap(lambda w: _cmaq_p13_prealloc(w).is_p13)(jnp.asarray(W.reshape(-1, 8)))).reshape(W.shape[:-1])
    idx = np.argwhere(is_p13)
    wi, rh, temp = W[is_p13], RH[is_p13], T[is_p13]
    print(f"P13 cells (JAX regime test): {len(wi)}", flush=True)

    t0 = time.time()
    fa, fg, fw, sc = run_fortran(Path(cfg["fortran_bin"]), wi, rh, temp, **fopts)
    t_f = time.time() - t0
    t0 = time.time(); ea, eg, ew = run_jax(wi, rh, temp, "exact", chunk); t_e = time.time() - t0
    t0 = time.time(); ca, cg, cw = run_jax(wi, rh, temp, "cmaq", chunk); t_c = time.time() - t0
    print(f"wall: Fortran {t_f:.1f} s, exact {t_e:.1f} s, cmaq {t_c:.1f} s (JAX times include compile)", flush=True)

    not_p13 = sc != "P13"
    excluded = [{"cell": idx[k].tolist(), "fortran_case": str(sc[k]), "W": wi[k].tolist(), "RH": float(rh[k]),
                 "T": float(temp[k])} for k in np.flatnonzero(not_p13)]
    print(f"excluded (Fortran case != P13): {len(excluded)}")
    for e in excluded:
        print("   ", e["cell"], e["fortran_case"])
    keep = ~not_p13

    pre = jax.vmap(_cmaq_p13_prealloc)(jnp.asarray(wi))
    cl_fix = np.asarray(pre.cl_fix)
    lower = (ca[:, 3] - cl_fix) < 1e-18
    band298 = (temp >= 298.0) & (temp < 299.0)

    summary = {"cells_p13_jax": int(len(wi)), "cells_compared": int(keep.sum()), "excluded": excluded,
               "lower_limit_cells": int((lower & keep).sum()), "fortran_options": fopts,
               "limits": {"median_pct": LIMIT_MED_PCT, "p99_pct": LIMIT_P99_PCT, "min_ug": MIN_UG}, "species": {}}
    passed = True
    for sp, (j, mw) in SPECIES.items():
        st_c = rel_stats(ca[keep, j], fa[keep, j], mw)
        st_e = rel_stats(ea[keep, j], fa[keep, j], mw)
        st_c_nb = rel_stats(ca[keep & ~band298, j], fa[keep & ~band298, j], mw)
        ok = st_c["median_pct"] < LIMIT_MED_PCT and st_c["p99_pct"] < LIMIT_P99_PCT
        passed &= ok
        summary["species"][sp] = {"cmaq": st_c, "exact": st_e, "cmaq_outside_298K_band": st_c_nb, "pass": bool(ok)}
        print(f"{sp:4s} cmaq  n={st_c['n']:5d} median {st_c['median_pct']:.4f}% p99 {st_c['p99_pct']:.4f}% "
              f"max {st_c['max_pct']:.3f}% max|d| {st_c['max_abs_ug']:.4f} ug -> {'PASS' if ok else 'FAIL'}")
        print(f"     exact n={st_e['n']:5d} median {st_e['median_pct']:.3f}% p99 {st_e['p99_pct']:.2f}% "
              f"max|d| {st_e['max_abs_ug']:.3f} ug")
        print(f"     cmaq outside 298<=T<299 K: median {st_c_nb['median_pct']:.4f}% p99 {st_c_nb['p99_pct']:.4f}%")

    d_no3 = np.abs(ca[:, 6] - fa[:, 6]) * 62.0049e6
    big = np.flatnonzero(keep & (d_no3 > LIST_DNO3_UG))
    summary["cells_dNO3_gt_0p05ug"] = [
        {"cell": idx[k].tolist(), "dNO3_ug": float(d_no3[k]), "fortran_NO3_ug": float(fa[k, 6] * 62.0049e6),
         "cmaq_NO3_ug": float(ca[k, 6] * 62.0049e6), "exact_NO3_ug": float(ea[k, 6] * 62.0049e6),
         "T": float(temp[k]), "RH": float(rh[k]), "lower_limit": bool(lower[k]), "T_in_298_band": bool(band298[k]),
         "W": wi[k].tolist()}
        for k in big
    ]
    print(f"cells with |dNO3| > {LIST_DNO3_UG} ug m^-3: {len(big)}")
    for c in summary["cells_dNO3_gt_0p05ug"]:
        print("   ", c["cell"], f"dNO3 {c['dNO3_ug']:.4f} ug (F {c['fortran_NO3_ug']:.3f}, cmaq {c['cmaq_NO3_ug']:.3f}, "
              f"exact {c['exact_NO3_ug']:.3f}) T {c['T']:.2f} RH {c['RH']:.3f} lower_limit={c['lower_limit']}")
    summary["pass"] = bool(passed)
    summary["timing_s"] = {"fortran": t_f, "exact": t_e, "cmaq": t_c}
    Path(cfg["output"]).write_text(json.dumps(summary, indent=1))
    print("PASS" if passed else "FAIL", "->", cfg["output"])
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
