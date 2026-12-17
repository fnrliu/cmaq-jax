"""Find which transport operator drives accumulation-mode aerosol mass negative.

Replays one hour with ROS3 from a restart file and records, for each sync step in --steps, the
J-mode APOC/APNCOM/ASO4 at chosen cells and the domain count/minimum of negative J-mode APOC,
APNCOM and ASO4, going into and out of: gravitational settling (GRAV_SETL), vertical diffusion
(VDIFF, which contains settling, emissions and dry deposition), horizontal advection (HADV),
vertical advection (ZADV) and horizontal diffusion (HDIFF). Transport values are the coupled
quantities (JACOBM * mass), whose sign equals the mass's sign.

Usage:
  python tools/ebi_diag/trace_transport_negatives.py --config CFG.yaml --restart restart_hour_0012.npz \
      --hour 12 --steps 6:10 --cells "10,54,65;6,1,48" --out-dir /content/out/ebi_diag/trace_tr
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

ORDER = ["VDIFF in", "GRAV_SETL in", "GRAV_SETL out", "VDIFF out", "HADV in", "HADV out", "ZADV out", "HDIFF out"]
N_MODE = 3


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--restart", type=Path, required=True)
    p.add_argument("--hour", type=int, required=True)
    p.add_argument("--steps", default="0:12")
    p.add_argument("--cells", default="10,54,65;6,1,48")
    p.add_argument("--mech", default="cb6r5_ae7_aq")
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    s0, s1 = (int(v) for v in a.steps.split(":"))
    cells = [tuple(int(v) for v in c.split(",")) for c in a.cells.split(";") if c]

    tab = build_aero_mech_map(CB6r5Model.from_mechanism(a.mech).mech, mech_name=a.mech).aero_table
    spc = list(tab.species)
    n_aer = len(spc)
    watch = {s: spc.index(s) for s in ("APOC", "APNCOM", "ASO4")}

    a.out_dir.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text())
    run = dict(raw["run"])
    run.update(start_hour=a.hour, hours=1, output_dir=str(a.out_dir / "replay"))
    run["restart"] = {"resume_from": str(a.restart)}
    adv = dict(run.get("advanced") or {})
    adv["chem_solver"] = "ros3"
    run["advanced"] = adv
    cfg_path = a.out_dir / "trace_config.yaml"
    cfg_path.write_text(yaml.safe_dump({"shared": raw.get("shared", {}), "run": run}, sort_keys=False))

    counters = {s: 0 for s in ORDER}
    records: list[tuple[int, int, str]] = []

    def _rec(stage):
        def cb(field):  # field: (nz, ny, nx, n_aer) J-mode values (mass or coupled mass)
            step = counters[stage]
            counters[stage] += 1
            if not (s0 <= step < s1):
                return
            f = np.asarray(field)
            parts = []
            for s, ix in watch.items():
                x = f[..., ix]
                neg = x < 0
                parts.append(f"{s} neg {int(neg.sum()):5d} min {x.min():9.2g}")
            for (k, j, i) in cells:
                c = f[k, j, i]
                parts.append(f"({k},{j},{i}) " + " ".join(f"{s} {c[ix]:9.3g}" for s, ix in watch.items()))
            records.append((step, ORDER.index(stage), f"step {step:02d} {stage:<14s} " + " | ".join(parts)))
        return cb

    def _emit_aero(stage, aero):
        if aero is not None:
            jax.debug.callback(_rec(stage), aero.mass[..., 1])

    def _emit_q(stage, q):
        # aerosol block is packed last: [mass (n_aer*3, species-major), num (3), srf (3)]
        base = q.shape[-1] - (n_aer * N_MODE + 2 * N_MODE)
        jmass = q[..., base: base + n_aer * N_MODE].reshape(q.shape[:-1] + (n_aer, N_MODE))[..., 1]
        jax.debug.callback(_rec(stage), jmass)

    o_vdiff, o_grav = d3.vdiff_3d_step, d3.grav_setl_3d_step
    o_hadv, o_zadv, o_hdiff = d3.hadv_coupled_step, d3.zadv_coupled_step, d3.hdiff_coupled_step

    def vdiff_w(state, *args, **kw):
        _emit_aero("VDIFF in", state.aero)
        out = o_vdiff(state, *args, **kw)
        _emit_aero("VDIFF out", out.aero)
        return out

    def grav_w(table, aero, *args, **kw):
        _emit_aero("GRAV_SETL in", aero)
        out = o_grav(table, aero, *args, **kw)
        _emit_aero("GRAV_SETL out", out)
        return out

    def hadv_w(q, *args, **kw):
        _emit_q("HADV in", q)
        out = o_hadv(q, *args, **kw)
        _emit_q("HADV out", out[0])
        return out

    def zadv_w(q, *args, **kw):
        out = o_zadv(q, *args, **kw)
        _emit_q("ZADV out", out[0])
        return out

    def hdiff_w(q, *args, **kw):
        out = o_hdiff(q, *args, **kw)
        _emit_q("HDIFF out", out)
        return out

    d3.vdiff_3d_step, d3.grav_setl_3d_step = vdiff_w, grav_w
    d3.hadv_coupled_step, d3.zadv_coupled_step, d3.hdiff_coupled_step = hadv_w, zadv_w, hdiff_w
    spec = importlib.util.spec_from_file_location("run_12se1_gpu", REPO / "scripts" / "run_12se1_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main([str(cfg_path)])

    print(f"\noperator calls seen: {counters}")
    print("(transport rows show JACOBM*mass; sign = sign of the mass)\n")
    lines = [line for _, _, line in sorted(records)]
    print("\n".join(lines))
    (a.out_dir / "trace_transport.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
