"""Trace accumulation-mode aerosol water through the operators of one model hour.

Replays one hour with ROS3 from a restart file and records, at chosen cells and as a domain
maximum, the J-mode organic water (AORGH2O), inorganic water (AH2O), APOC and ASO4 going into and
out of the cloud step (CLDPROC), into the heterogeneous-rate calculation (KHETERO), and into and out
of the aerosol step (AERO), at each sync step. Comparing "AERO out" of step n with "CLDPROC in" of
step n+1 isolates vertical diffusion/emissions plus transport; "CLDPROC in" vs "out" isolates clouds.

Usage:
  python tools/ebi_diag/trace_aerosol_water.py --config CFG.yaml --restart restart_hour_0012.npz \
      --hour 12 --steps 6:10 --cells "0,54,66;10,55,65" --out-dir /content/out/ebi_diag/trace
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cmaq_jax.driver_3d as d3  # noqa: E402
from cmaq_jax.aero import build_aero_mech_map  # noqa: E402
from cmaq_jax.box import CB6r5Model  # noqa: E402

STAGES = ["CLDPROC in", "CLDPROC out", "KHETERO in", "AERO in", "AERO out"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--restart", type=Path, required=True)
    p.add_argument("--hour", type=int, required=True)
    p.add_argument("--steps", default="0:12", help="Sync steps to report, a:b (default all).")
    p.add_argument("--cells", default="0,54,66;10,55,65")
    p.add_argument("--mech", default="cb6r5_ae7_aq")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    s0, s1 = (int(v) for v in a.steps.split(":"))
    cells = [tuple(int(v) for v in c.split(",")) for c in a.cells.split(";") if c]

    tab = build_aero_mech_map(CB6r5Model.from_mechanism(a.mech).mech, mech_name=a.mech).aero_table
    spc = list(tab.species)
    idx = {s: spc.index(s) for s in ("AORGH2O", "AH2O", "APOC", "APNCOM", "ASO4")}

    a.out_dir.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text())
    run = dict(raw["run"])
    run.update(start_hour=a.hour, hours=1, output_dir=str(a.out_dir / "replay_trace"))
    run["restart"] = {"resume_from": str(a.restart)}
    adv = dict(run.get("advanced") or {})
    adv["chem_solver"] = "ros3"
    run["advanced"] = adv
    cfg_path = a.out_dir / "trace_config.yaml"
    cfg_path.write_text(yaml.safe_dump({"shared": raw.get("shared", {}), "run": run}, sort_keys=False))

    counters = {s: 0 for s in STAGES}
    records: list[tuple[int, int, str]] = []

    def _record(stage):
        def cb(mass_j):  # mass_j: (nz, ny, nx, n_aerospc) J-mode mass [ug m^-3]
            step = counters[stage]
            counters[stage] += 1
            if not (s0 <= step < s1):
                return
            m = np.asarray(mass_j)
            w = m[..., idx["AORGH2O"]]
            k, j, i = np.unravel_index(np.argmax(w), w.shape)
            poc, nc = m[..., idx["APOC"]], m[..., idx["APNCOM"]]
            ratio = nc / np.maximum(poc, 1e-300)
            rk, rj, ri = np.unravel_index(np.argmax(ratio), ratio.shape)
            parts = [f"max AORGH2O {w.max():9.3g} at ({k},{j},{i}); max APNCOM/APOC {ratio[rk, rj, ri]:8.2g} at "
                     f"({rk},{rj},{ri}) [APOC {poc[rk, rj, ri]:.2g}, APNCOM {nc[rk, rj, ri]:.2g}]"]
            for (ck, cj, ci) in cells:
                c = m[ck, cj, ci]
                parts.append(f"({ck},{cj},{ci}) AORGH2O {c[idx['AORGH2O']]:9.3g} AH2O {c[idx['AH2O']]:8.3g} "
                             f"APOC {c[idx['APOC']]:8.3g} APNCOM {c[idx['APNCOM']]:8.3g} ASO4 {c[idx['ASO4']]:8.3g}")
            records.append((step, STAGES.index(stage), f"step {step:02d} {stage:<12s} " + " | ".join(parts)))
        return cb

    def _emit(stage, aero):
        if aero is not None:
            jax.debug.callback(_record(stage), aero.mass[..., 1])

    orig_cld, orig_aero, orig_khet = d3.cldproc_3d_step, d3.aero_3d_step, d3.compute_khetero_3d

    def cld_wrap(table, conc, nr_conc, aero, *args, **kw):
        _emit("CLDPROC in", aero)
        res = orig_cld(table, conc, nr_conc, aero, *args, **kw)
        _emit("CLDPROC out", res.aero)
        return res

    def khet_wrap(aero_map, aero, *args, **kw):
        _emit("KHETERO in", aero)
        return orig_khet(aero_map, aero, *args, **kw)

    def aero_wrap(aero_map, conc, nr, aero, *args, **kw):
        _emit("AERO in", aero)
        out = orig_aero(aero_map, conc, nr, aero, *args, **kw)
        _emit("AERO out", out[2])
        return out

    d3.cldproc_3d_step, d3.compute_khetero_3d, d3.aero_3d_step = cld_wrap, khet_wrap, aero_wrap
    spec = importlib.util.spec_from_file_location("run_12se1_gpu", REPO / "scripts" / "run_12se1_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main([str(cfg_path)])

    print(f"\noperator calls seen: {counters}")
    print("(between 'AERO out' of one step and 'CLDPROC in' of the next: vertical diffusion/emissions + transport)\n")
    for _, _, line in sorted(records):
        print(line)
    (a.out_dir / "trace.txt").write_text("\n".join(line for _, _, line in sorted(records)) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
