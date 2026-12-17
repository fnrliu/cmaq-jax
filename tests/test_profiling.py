"""op_scope labels operators for profiling without changing numerics; the breakdown tool attributes time."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cmaq_jax.profiling import op_scope

ROOT = Path(__file__).resolve().parents[1]


def _chem_raw(x):
    return jnp.sin(x) @ jnp.cos(x).T


chem_scoped = op_scope("chem")(_chem_raw)


def test_op_scope_is_bitwise_and_labels_hlo():
    x = jnp.linspace(0.0, 1.0, 64 * 64, dtype=jnp.float64).reshape(64, 64)
    a = np.asarray(jax.jit(_chem_raw)(x))
    b = np.asarray(jax.jit(chem_scoped)(x))
    assert np.array_equal(a, b)
    assert chem_scoped.__name__ == "_chem_raw" and chem_scoped.__wrapped__ is _chem_raw
    assert "cmaq_chem" in jax.jit(chem_scoped).lower(x).as_text(debug_info=True)
    g = jax.grad(lambda y: chem_scoped(y).sum())(x)
    g0 = jax.grad(lambda y: _chem_raw(y).sum())(x)
    assert np.array_equal(np.asarray(g), np.asarray(g0))


def test_model_operators_are_scoped():
    from cmaq_jax import aero, cldproc, driver_3d, grav_setl, hadv, hdiff, phot, zadv

    for fn in (driver_3d.vdiff_3d_step, driver_3d.chem_3d_step, aero.aero_3d_step, aero.compute_khetero_3d,
               cldproc.cldproc_3d_step, grav_setl.grav_setl_3d_step, hadv.hadv_coupled_step,
               hdiff.hdiff_coupled_step, phot.phot_3d_step, zadv.zadv_coupled_step):
        assert hasattr(fn, "__wrapped__"), fn.__name__


def test_operator_breakdown_attributes_cpu_trace(tmp_path: Path):
    trace, dump = tmp_path / "trace", tmp_path / "hlo"
    prog = f"""
import sys; sys.path.insert(0, {str(ROOT / 'src')!r})
import jax, jax.numpy as jnp
from cmaq_jax.profiling import op_scope
chem = op_scope("chem")(lambda x: jnp.sin(x) @ jnp.cos(x).T)
aero = op_scope("aero")(lambda x: jnp.exp(x).sum(0))
step = jax.jit(lambda x: chem(x).sum() + aero(x).sum())
x = jnp.ones((256, 256)); step(x).block_until_ready()
with jax.profiler.trace({str(trace)!r}):
    for _ in range(3): step(x).block_until_ready()
"""
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS=f"--xla_dump_to={dump} --xla_dump_hlo_as_text")
    subprocess.run([sys.executable, "-c", prog], check=True, env=env)
    out = subprocess.run([sys.executable, str(ROOT / "tools/profiling/operator_breakdown.py"), str(trace), str(dump)],
                         check=True, capture_output=True, text=True, env=dict(os.environ, JAX_PLATFORMS="cpu")).stdout
    rows = {ln.split()[0]: ln for ln in out.splitlines() if ln[:4] in ("chem", "aero")}
    assert "chem" in rows and "aero" in rows, out
