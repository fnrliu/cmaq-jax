"""Fill the ${...} paths into runs/h200/configs/*.yaml and check each file with the real config parser.

Usage: python runs/h200/tools/render_configs.py OUT_CONFIG_DIR
Reads BUNDLE_DIR, REF_DIR, OUT_ROOT, CACHE_DIR from the environment (set by common.sh).
Exits non-zero if any key is unknown or any value fails to parse, before anything is run.
"""
from __future__ import annotations

import importlib.util
import os
import string
import sys
from pathlib import Path

H200 = Path(__file__).resolve().parents[1]
REPO = H200.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from cmaq_jax.config import load_config_file, load_config_namespace  # noqa: E402

SECTION_SCRIPT = {
    "run": "run_12se1_gpu",
    "evaluate": "evaluate_12se1",
    "verify": "verify_12se1_sensitivities",
}


def _parser(script: str):
    spec = importlib.util.spec_from_file_location(script, REPO / "scripts" / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_arg_parser()


def main() -> int:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {k: os.environ[k] for k in ("BUNDLE_DIR", "REF_DIR", "OUT_ROOT", "CACHE_DIR")}
    parsers = {}
    bad = 0
    for tmpl in sorted((H200 / "configs").glob("*.yaml")):
        text = string.Template(tmpl.read_text()).substitute(env)
        dst = out_dir / tmpl.name
        # Atomic replace: several jobs (one per GPU) may render the same folder at once.
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        tmp.write_text(text)
        os.replace(tmp, dst)
        raw = load_config_file(dst)
        for section, script in SECTION_SCRIPT.items():
            if section not in raw:
                continue
            if script not in parsers:
                parsers[script] = _parser(script)
            try:
                load_config_namespace(dst, parsers[script], section=section)
            except Exception as exc:  # noqa: BLE001
                bad += 1
                print(f"CONFIG ERROR {tmpl.name} [{section}]: {exc}")
    if bad:
        return 1
    print(f"configs ok: {len(list(out_dir.glob('*.yaml')))} files in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
