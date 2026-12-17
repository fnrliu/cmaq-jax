"""Attribute profiled device time to CMAQ-JAX operators (scopes added by cmaq_jax.profiling.op_scope).

Usage: python tools/profiling/operator_breakdown.py TRACE_DIR HLO_DUMP_DIR

TRACE_DIR    directory written by jax.profiler.trace (run config `profile_dir`); the newest *.xplane.pb is used.
HLO_DUMP_DIR directory written with XLA_FLAGS="--xla_dump_to=DIR --xla_dump_hlo_as_text" during the same run.
Each traced op is mapped to the innermost `cmaq_<operator>` scope in its op_name metadata, from the event's
own `tf_op` stat when the trace has one (typical on GPU), otherwise from the optimized HLO dump
(program id + op name). Control-flow container ops (while/conditional/call) are skipped so that time is
counted once, on the kernels they run.
"""
from __future__ import annotations

import glob
import os
import re
import sys
from collections import defaultdict

import warnings

import jax

warnings.filterwarnings("ignore", category=DeprecationWarning)

SCOPE_RE = re.compile(r"cmaq_([A-Za-z0-9_]+)")
CONTAINER = ("while", "conditional", "call", "async")


def innermost_scope(op_name: str) -> str | None:
    hits = SCOPE_RE.findall(op_name or "")
    return hits[-1] if hits else None


def load_hlo_maps(dump_dir: str):
    """(program_id, op) -> scope and (module_name, op) -> scope from *after_optimizations.txt dumps.

    An op whose own op_name carries no cmaq scope (e.g. a fusion named after an unscoped root such as a
    reduction) takes the most common scope among the instructions of the computations it calls.
    """
    comp_re = re.compile(r"^(?:ENTRY\s+)?%?([\w.\-]+)\s*\(.*\)\s*->.*\{\s*$")
    inst_re = re.compile(r"^\s*(?:ROOT\s+)?%?([\w.\-]+)\s*=")
    opn_re = re.compile(r'op_name="([^"]*)"')
    call_re = re.compile(r"(?:calls|to_apply|body|condition|true_computation|false_computation|branch_computations)=\{?%?([\w.\-]+(?:,\s*%?[\w.\-]+)*)")
    by_pid, by_mod = {}, {}
    files = [f for f in glob.glob(os.path.join(dump_dir, "*after_optimizations.txt"))]
    for path in files:
        m = re.match(r"module_(\d+)\.", os.path.basename(path))
        pid = str(int(m.group(1))) if m else None
        mod, comp = None, None
        comp_scopes = defaultdict(lambda: defaultdict(int))   # computation -> scope -> count
        insts = []                                            # (name, own_scope, [called computations])
        with open(path, errors="replace") as fh:
            for line in fh:
                if mod is None and line.startswith("HloModule "):
                    mod = line.split()[1].rstrip(",")
                mc = comp_re.match(line)
                if mc:
                    comp = mc.group(1); continue
                mi = inst_re.match(line)
                if not mi:
                    continue
                mo = opn_re.search(line)
                sc = innermost_scope(mo.group(1)) if mo else None
                calls = [c.strip().lstrip("%") for mc2 in call_re.finditer(line) for c in mc2.group(1).split(",")]
                if sc and comp:
                    comp_scopes[comp][sc] += 1
                insts.append((mi.group(1), sc, calls))
        def comp_scope(c):
            counts = comp_scopes.get(c, {})
            return max(counts, key=counts.get) if counts else None
        for name, sc, calls in insts:
            if sc is None:
                found = [comp_scope(c) for c in calls]
                found = [f for f in found if f]
                sc = max(set(found), key=found.count) if found else None
            if sc:
                if pid is not None:
                    by_pid[(pid, name)] = sc
                if mod is not None:
                    by_mod[(mod, name)] = sc
    return by_pid, by_mod


def main(trace_dir: str, dump_dir: str) -> None:
    pbs = sorted(glob.glob(os.path.join(trace_dir, "**", "*.xplane.pb"), recursive=True), key=os.path.getmtime)
    if not pbs:
        sys.exit(f"no *.xplane.pb under {trace_dir}")
    pd = jax.profiler.ProfileData.from_file(pbs[-1])
    by_pid, by_mod = load_hlo_maps(dump_dir) if dump_dir else ({}, {})
    planes = [p for p in pd.planes if p.name.startswith("/device:GPU")] or [p for p in pd.planes if p.name == "/host:CPU"]
    tot = defaultdict(float); cnt = defaultdict(int); unscoped = defaultdict(float)
    for pl in planes:
        lines = list(pl.lines)
        ops_lines = [ln for ln in lines if ln.name == "XLA Ops"] or lines
        for ln in ops_lines:
            for e in ln.events:
                st = dict(e.stats)
                op = str(st.get("hlo_op", "")) or (e.name if ln.name == "XLA Ops" else "")
                if not op or e.duration_ns <= 0 or op.startswith(CONTAINER):
                    continue
                sc = innermost_scope(str(st.get("tf_op", ""))) or innermost_scope(str(st.get("long_name", "")))
                if sc is None:
                    sc = by_pid.get((str(st.get("program_id", "")), op)) or by_mod.get((str(st.get("hlo_module", "")), op))
                key = sc or "(unscoped)"
                tot[key] += e.duration_ns * 1e-9; cnt[key] += 1
                if sc is None:
                    unscoped[op] += e.duration_ns * 1e-9
    total = sum(tot.values())
    print(f"trace: {pbs[-1]}\nplanes: {[p.name for p in planes]}   device time attributed: {total:.3f} s")
    print(f"{'operator':14s} {'seconds':>10s} {'share':>7s} {'events':>9s}")
    for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"{k:14s} {v:10.3f} {100 * v / max(total, 1e-30):6.1f}% {cnt[k]:9d}")
    if unscoped:
        print("\nlargest unscoped ops:", ", ".join(f"{k} {v:.3f}s" for k, v in sorted(unscoped.items(), key=lambda kv: -kv[1])[:8]))
    if total == 0:
        for p in planes:
            print("diagnostic: plane", p.name, "lines", [ln.name for ln in p.lines][:10])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
