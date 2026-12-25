"""`advanced.chem_sort` changes which cells share a chemistry chunk, and nothing else."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import parse_yaml_only_config
from cmaq_jax.driver_3d import (
    CHEM_SORT_MODES,
    Grid3D,
    Met3D,
    State3D,
    _chem_sort_permutation,
    chem_3d_step,
    run_3d_hour,
)
from cmaq_jax.photolysis import midday_photolysis_rates
from cmaq_jax.solvers.ros3 import ROS3Config

ROOT = Path(__file__).resolve().parents[1]
NZ, NY, NX = 2, 3, 4  # 24 cells
CFG = ROS3Config(rtol=1.0e-3, atol=1.0e-7, max_steps=64)


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def problem(model: CB6r5Model) -> tuple[State3D, Met3D, Grid3D]:
    """Small grid with NO spread over four decades in random order, so sorting really reorders."""
    rng = np.random.default_rng(3)
    shape = (NZ, NY, NX)
    spc = model.mech.species_index
    conc = np.full(shape + (model.mech.n_species,), 1.0e-12)
    for k, v in {"O3": 0.045, "NO2": 0.01, "SO2": 0.004, "HNO3": 0.002, "ISOP": 0.002,
                 "TERP": 0.001, "FORM": 0.004, "CO": 0.3}.items():
        conc[..., spc[k]] = v * rng.uniform(0.3, 1.7, shape)
    conc[..., spc["NO"]] = 10.0 ** rng.uniform(-5.0, -1.3, shape)
    zf = np.broadcast_to(np.array([100.0, 300.0])[:, None, None], shape)
    zh = np.broadcast_to(np.array([50.0, 200.0])[:, None, None], shape)
    rj = np.asarray(midday_photolysis_rates(model.mech))
    kz = np.zeros(shape)
    kz[0] = 5.0
    u, v = np.zeros((NZ, NY, NX + 1)), np.zeros((NZ, NY + 1, NX))
    u[:, :, 1:-1], v[:, 1:-1, :] = 2.0, 1.5
    met = Met3D(
        zf=jnp.asarray(zf), zh=jnp.asarray(zh), kz=jnp.asarray(kz),
        rhoj=jnp.full(shape, 350.0), u=jnp.asarray(u), v=jnp.asarray(v),
        temp=jnp.asarray(296.0 + rng.uniform(-6, 6, shape)), pres=jnp.full(shape, 0.98),
        h2o=jnp.full(shape, 1.5e4), rj=jnp.asarray(np.broadcast_to(rj, shape + rj.shape)),
        het=jnp.zeros(shape + (len(model.mech.hetero),)), seawater=jnp.full(shape, 0.1),
        lsunlight=jnp.ones(shape, dtype=bool),
        vd=jnp.full((NY, NX, model.mech.n_species), 2.0e-3),
        emis=jnp.zeros((NY, NX, model.mech.n_species)),
        bcon=None, pbl=jnp.full((NY, NX), 300.0), hol=jnp.full((NY, NX), -1.0),
        convct=jnp.zeros((NY, NX), dtype=bool), lcbl=jnp.ones((NY, NX), dtype=jnp.int32),
    )
    grid = Grid3D(dx1=12000.0, dx2=12000.0, x3face=jnp.asarray([1.0, 0.66, 0.0]))
    return State3D.from_conc(jnp.asarray(conc)), met, grid


def _chem(model, problem, solver, **kw):
    st, met, _ = problem
    return jax.jit(
        lambda c: chem_3d_step(
            model.rtab, model.ktab, c, met, 300.0, config=CFG, chem_solver=solver,
            sparse_pattern=model.sparse_lu, no_idx=model.mech.species_index["NO"],
            return_diagnostics=True, return_ebi_nbkups_idx=True, return_step_counts=True, **kw,
        )
    )(st.conc)


@pytest.mark.parametrize("solver", ["ebi", "ros3"])
@pytest.mark.parametrize("chunk", [7, 8, 24, 100, None])
def test_sorted_chemistry_matches_grid_order(model, problem, solver, chunk) -> None:
    """Uneven chunks, even chunks, one chunk, a chunk larger than the grid and no chunking."""
    ref = _chem(model, problem, solver, chunk_size=chunk)
    prev = ref[-1]
    for kw in (
        {"chem_sort": "no_conc"},
        {"chem_sort": "step_count", "step_counts": jnp.full((NZ, NY, NX), -1, jnp.int32)},
        {"chem_sort": "step_count", "step_counts": prev},
    ):
        out = _chem(model, problem, solver, chunk_size=chunk, **kw)
        np.testing.assert_array_equal(out[-1], ref[-1])
        np.testing.assert_allclose(out[0], ref[0], rtol=1.0e-12, atol=0.0)
        for name, a, b in zip(ref[1]._fields, out[1], ref[1]):
            if jnp.issubdtype(a.dtype, jnp.integer):
                assert int(a) == int(b), name
            else:
                np.testing.assert_allclose(a, b, rtol=1.0e-9, atol=1.0e-25, err_msg=name)
        if solver == "ebi":
            assert int(out[2]) == int(ref[2])


def test_backup_cell_position_is_in_grid_order(model, problem) -> None:
    """`ebi_nbkups_idx` names the first grid cell with the most EBI step halvings, ties included."""
    st, met, grid = problem
    spc = model.mech.species_index
    conc = np.array(st.conc)
    flat = conc.reshape(-1, conc.shape[-1])
    for cell, no in ((5, 1.0e-3), (13, 5.0e-3), (20, 2.0e-3)):
        flat[cell] = flat[5]  # identical stiff cells apart from their place in the NO order
        for name, v in (("ISOP", 10.0), ("PAR", 2.0), ("FORM", 1.0), ("SO2", 50.0), ("NO", no)):
            flat[cell, spc[name]] = v
    stiff = (State3D.from_conc(jnp.asarray(conc)), met, grid)
    ref = _chem(model, stiff, "ebi", chunk_size=7)
    assert int(ref[1].max_nbkups) > 0 and int(ref[2]) >= 0
    for kw in (
        {"chem_sort": "no_conc"},
        {"chem_sort": "step_count", "step_counts": ref[-1]},
    ):
        out = _chem(model, stiff, "ebi", chunk_size=7, **kw)
        assert int(out[1].max_nbkups) == int(ref[1].max_nbkups)
        assert int(out[2]) == int(ref[2])
        np.testing.assert_array_equal(out[-1], ref[-1])
        np.testing.assert_allclose(out[0], ref[0], rtol=1.0e-12, atol=0.0)


def test_permutation_keys(problem, model) -> None:
    """NO key on the first step, 3x3 maximum then own count afterwards, stable for ties."""
    conc = problem[0].conc
    no = model.mech.species_index["NO"]
    by_no = np.argsort(-np.asarray(conc[..., no]).ravel(), kind="stable")
    assert _chem_sort_permutation("none", conc, no, None) is None
    np.testing.assert_array_equal(_chem_sort_permutation("no_conc", conc, no, None), by_no)
    first = jnp.full((NZ, NY, NX), -1, jnp.int32)
    np.testing.assert_array_equal(_chem_sort_permutation("step_count", conc, no, first), by_no)

    cnt = np.random.default_rng(0).integers(3, 40, (NZ, NY, NX)).astype(np.int32)
    hi = np.zeros_like(cnt)
    for k, j, i in np.ndindex(cnt.shape):
        hi[k, j, i] = cnt[k, max(j - 1, 0): j + 2, max(i - 1, 0): i + 2].max()
    want = np.argsort(-(1000 * hi + cnt).ravel(), kind="stable")
    np.testing.assert_array_equal(
        _chem_sort_permutation("step_count", conc, no, jnp.asarray(cnt)), want
    )


def test_missing_no_falls_back_to_grid_order(problem) -> None:
    conc = problem[0].conc
    with pytest.warns(UserWarning, match="grid order"):
        assert _chem_sort_permutation("no_conc", conc, None, None) is None
    with pytest.warns(UserWarning, match="grid order"):
        perm = _chem_sort_permutation(
            "step_count", conc, None, jnp.full((NZ, NY, NX), -1, jnp.int32)
        )
    np.testing.assert_array_equal(perm, np.arange(NZ * NY * NX))


def test_bad_mode_raises(model, problem) -> None:
    with pytest.raises(ValueError, match="chem_sort"):
        _chem(model, problem, "ros3", chunk_size=7, chem_sort="bogus")


@pytest.mark.parametrize("kind", ["adjoint", "ddm", "hddm", "hvp"])
def test_hour_derivatives_match_grid_order(model, problem, kind) -> None:
    """Two-step hour, so `step_count` uses real counts in the second step."""
    st, met, grid = problem
    spc = model.mech.species_index
    c0 = st.conc
    direction = jnp.zeros_like(c0)
    for s in ("NO", "NO2", "FORM", "ISOP"):
        direction = direction.at[..., spc[s]].set(0.1 * c0[..., spc[s]])

    def result(mode):
        def loss(c):
            out = run_3d_hour(
                model.rtab, model.ktab, dataclasses.replace(st, conc=c), met, grid,
                n_steps=2, dt_sec=300.0, ros3_config=CFG, sparse_pattern=model.sparse_lu,
                chem_chunk_size=7, chem_checkpoint_chunks=True, checkpoint_operators=True,
                vdiff_n_substeps=1, hadv_n_substeps=1, hdiff_n_substeps=1,
                chem_sort=mode, no_idx=spc["NO"],
            )
            return 1.0e3 * jnp.sum(out.aconc[..., spc["O3"]])

        if kind == "adjoint":
            return jax.jit(jax.grad(loss))(c0)
        if kind == "ddm":
            return jax.jit(lambda c: jax.jvp(loss, (c,), (direction,))[1])(c0)
        if kind == "hddm":
            return jax.jit(lambda c: jax.jvp(
                lambda x: jax.jvp(loss, (x,), (direction,))[1], (c,), (direction,))[1])(c0)
        return jax.jit(lambda c: jax.jvp(jax.grad(loss), (c,), (direction,))[1])(c0)

    ref = np.asarray(result("none"))
    assert np.all(np.isfinite(ref)) and np.any(ref != 0.0)
    for mode in CHEM_SORT_MODES[1:]:
        np.testing.assert_allclose(
            np.asarray(result(mode)), ref, rtol=1.0e-10, atol=0.0, err_msg=mode
        )


def test_yaml_option(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("run_gpu_sort", ROOT / "scripts/run_12se1_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def parse(line: str):
        cfg = tmp_path / "c.yaml"
        cfg.write_text(f"bundle_dir: ./b\noutput_dir: ./o\nadvanced:\n  chem_solver: ros3\n{line}")
        return parse_yaml_only_config(mod.build_arg_parser(), [str(cfg)], section="run").chem_sort

    assert parse("") == "none"
    for mode in CHEM_SORT_MODES:
        assert parse(f"  chem_sort: {mode}\n") == mode
    with pytest.raises(ValueError, match="chem_sort"):
        parse("  chem_sort: bogus\n")
