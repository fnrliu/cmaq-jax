"""Write golden forward-ISORROPIA values and derivatives for the default (exact P13) mode.

Run with ``PYTHONPATH`` pointing at the reference source (e.g. a checkout of e633db5):

    PYTHONPATH=<checkout>/src python tools/parity/isorropia_forward_golden.py OUT.npz

``tests/test_isorropia.py::test_p13_exact_default_bit_identical_to_golden`` reruns the same
inputs with the current code and requires bit-identical results (CPU, float64).
"""
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import cmaq_jax  # noqa: E402
from cmaq_jax.isorropia import isorropia_forward  # noqa: E402

U = 1.0e-9
# (Na, SO4, NH4, NO3, Cl, Ca, K, Mg) [mol m^-3], RH, T [K]; one or more cells per Fortran case.
CASES = {
    "O7": ([0.5 * U, 20 * U, 60 * U, 30 * U, 2 * U, 0.2 * U, 0.1 * U, 0.1 * U], 0.70, 290.0),
    "M8": ([30 * U, 8 * U, 10 * U, 20 * U, 25 * U, 1 * U, 0.5 * U, 1 * U], 0.80, 292.0),
    "L9": ([0.5 * U, 30 * U, 40 * U, 5 * U, 1 * U, 0.2 * U, 0.1 * U, 0.1 * U], 0.60, 288.0),
    "K4": ([0.1 * U, 40 * U, 10 * U, 2 * U, 0.5 * U, 0.0, 0.1 * U, 0.1 * U], 0.55, 295.0),
    "P13_interior": ([2 * U, 5 * U, 40 * U, 40 * U, 12 * U, 9 * U, 1 * U, 3 * U], 0.80, 290.0),
    "P13_lowerlim": ([5 * U, 5 * U, 20 * U, 40 * U, 4 * U, 12 * U, 1 * U, 4 * U], 0.75, 290.0),
    "P13_cl0": ([0.0, 5 * U, 40 * U, 40 * U, 0.0, 9 * U, 0.0, 3 * U], 0.80, 290.0),
    "P13_krich": ([1 * U, 5 * U, 30 * U, 30 * U, 8 * U, 2 * U, 12 * U, 1 * U], 0.80, 290.0),
}
FIELDS = ("gas", "aerliq", "water", "h_plus", "ph", "ionic", "gama")


def _outputs(res):
    return jnp.concatenate([res.aerliq, res.gas, jnp.atleast_1d(res.water)], axis=-1)


def compute(wi, rh, temp, **kw):
    """Values (single and batch paths), forward Jacobians, batch VJP and an HVP.

    ``kw`` is passed to ``isorropia_forward`` (empty when writing the golden file).
    """
    out = {}
    single = [isorropia_forward(jnp.asarray(w), jnp.asarray(r), jnp.asarray(t), **kw) for w, r, t in zip(wi, rh, temp)]
    for f in FIELDS:
        out["single_" + f] = np.stack([np.asarray(getattr(s, f)) for s in single])
    batch = isorropia_forward(jnp.asarray(wi), jnp.asarray(rh), jnp.asarray(temp), **kw)
    for f in FIELDS:
        out["batch_" + f] = np.asarray(getattr(batch, f))

    def f_theta(th):
        return _outputs(isorropia_forward(th[:8], th[8], th[9], **kw))

    thetas = np.concatenate([wi, rh[:, None], temp[:, None]], axis=1)
    out["jacfwd"] = np.stack([np.asarray(jax.jacfwd(f_theta)(jnp.asarray(th))) for th in thetas])

    def objective(w):
        r = isorropia_forward(w, jnp.asarray(rh), jnp.asarray(temp), **kw)
        return jnp.sum(r.aerliq[:, 6] * 1e9 + r.aerliq[:, 2] * 1e9 + r.gas[:, 2] * 1e9)

    out["batch_grad_wi"] = np.asarray(jax.grad(objective)(jnp.asarray(wi)))
    v = np.linspace(0.5, 1.5, wi.size).reshape(wi.shape) * wi
    out["batch_hvp_wi"] = np.asarray(jax.jvp(jax.grad(objective), (jnp.asarray(wi),), (jnp.asarray(v),))[1])
    return out


def inputs():
    wi = np.array([c[0] for c in CASES.values()], dtype=np.float64)
    rh = np.array([c[1] for c in CASES.values()], dtype=np.float64)
    temp = np.array([c[2] for c in CASES.values()], dtype=np.float64)
    return wi, rh, temp


if __name__ == "__main__":
    print("cmaq_jax:", cmaq_jax.__file__, flush=True)
    wi, rh, temp = inputs()
    out = compute(wi, rh, temp)
    np.savez(sys.argv[1], names=np.array(list(CASES)), wi=wi, rh=rh, temp=temp, **out)
    print("wrote", sys.argv[1], sorted(out))
