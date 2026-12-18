"""End-to-end `run_3d_hour` with per-step BEIS4 and STAGE gas deposition: the hour runs, both
per-step paths change the result, and reverse-mode gradients w.r.t. a biogenic ISOP control match
central finite differences (the adjoint path Shannon's H200 steps 3-5 use)."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.beis4 import BEIS4_BVOC_TYPES, N_BEIS4_BVOC, load_beis4_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import run_3d_hour, scale_met_biog_emissions
from cmaq_jax.io_cmaq import _build_beis_met_2d
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.stage import N_STAGE_LU, StageGasMet2D, load_stage_table, soil_hydrology_from_sltyp

jax.config.update("jax_enable_x64", True)

_spec = importlib.util.spec_from_file_location(
    "_tsm", Path(__file__).with_name("test_streaming_and_memory.py"))
_tsm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_tsm)


@pytest.fixture(scope="module")
def setup():
    model = CB6r5Model.from_def()
    amap = build_aero_mech_map(model.mech)
    state0, met0, grid = _tsm._make_small_3d_problem(model, amap, nz=3, ny=2, nx=2)
    return model, amap, state0, met0, grid


def _attach(model, amap, met, *, jtime: int, rgrnd: float, rstomi: float):
    ny, nx = met.temp.shape[1:]
    f = lambda v: np.full((ny, nx), v, dtype=np.float64)  # noqa: E731
    rng = np.random.default_rng(5)
    avg_s = rng.uniform(50.0, 400.0, size=(ny, nx, N_BEIS4_BVOC))
    avg_s[..., list(BEIS4_BVOC_TYPES).index("ISOP")] = 2.0e5   # isoprene dominates, as in the southeast
    bm = _build_beis_met_2d(
        jdate=2022182, jtime=jtime, year0=2022, temp2=f(300.0), tempg=f(302.0), q2=f(0.015), prsfc=f(1.0e5),
        rgrnd=f(rgrnd), ustar=f(0.3), ra_kw={"radyni": f(0.03)}, rs_kw={"rstomi": f(rstomi)}, lai=f(4.0),
        soit2=f(298.0), lat=np.array([[33.0, 34.0], [35.0, 36.0]]), lon=np.array([[-85.0, -84.0], [-83.0, -82.0]]),
        avgemis_s=avg_s, avgemis_w=0.3 * avg_s, mlfac=np.asarray(load_beis4_table(model.mech).mlfac))
    wsat, wfc, wwlt, wres, bslp = (jnp.asarray(a) for a in soil_hydrology_from_sltyp(np.full((ny, nx), 4.0)))
    lu = np.zeros((ny, nx, N_STAGE_LU)); lu[..., 4] = 1.0
    j = lambda v: jnp.asarray(f(v))  # noqa: E731
    sgm = StageGasMet2D(
        temp2=j(300.0), tempg=j(302.0), q2=j(0.015), prsfc=j(1.0e5), ustar=j(0.3), radyni=j(0.03), rstomi=j(rstomi),
        rgrnd=j(rgrnd), lai=j(4.0), veg=j(0.9), z0=j(0.5), soim1=j(0.25), soim2=j(0.28), soit2=j(298.0),
        wsat=wsat, wfc=wfc, wwlt=wwlt, wres=wres, bslp=bslp, snocov=j(0.0), lwmask=j(1.0), ocean=j(0.0),
        szone=j(0.0), seaice=j(0.0), stage_lufrac=jnp.asarray(lu),
        table=load_stage_table(model.mech, nr_names=amap.nr_names), wr=j(0.0), rn=j(0.0), rc=j(0.0))
    return dataclasses.replace(met, beis_met=bm, stage_gas_met=sgm)


def test_run_3d_hour_with_per_step_beis_and_stage_and_its_gradient(setup):
    model, amap, state0, met0, grid = setup
    # 15-16 UTC on 1 July (mid-morning in the southeast): isoprene emission and stomatal uptake both active
    ms = _attach(model, amap, met0, jtime=150000, rgrnd=600.0, rstomi=0.006)
    me = _attach(model, amap, met0, jtime=160000, rgrnd=750.0, rstomi=0.008)
    isop = model.mech.species_index["ISOP"]
    o3 = model.mech.species_index["O3"]
    common = dict(n_steps=3, dt_sec=1200.0, splitting="sequential",
                  ros3_config=ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64), sparse_pattern=model.sparse_lu,
                  vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1, aero_map=amap, enable_aero=True,
                  volinorg_n_substeps=2)

    def run(scale, a=ms, b=me):
        a_s = scale_met_biog_emissions(a, scale, [isop])
        b_s = scale_met_biog_emissions(b, scale, [isop])
        return run_3d_hour(model.rtab, model.ktab, state0, a_s, grid, met_end=b_s, **common)

    out = run(jnp.array([1.0]))
    assert bool(jnp.all(jnp.isfinite(out.aconc)))
    # Both per-step paths act: removing either changes surface ISOP / dry deposition
    no_beis = run_3d_hour(model.rtab, model.ktab, state0, dataclasses.replace(ms, beis_met=None), grid,
                          met_end=dataclasses.replace(me, beis_met=None), **common)
    no_sgas = run_3d_hour(model.rtab, model.ktab, state0, dataclasses.replace(ms, stage_gas_met=None), grid,
                          met_end=dataclasses.replace(me, stage_gas_met=None), **common)
    assert float(jnp.sum(out.aconc[0, ..., isop])) > float(jnp.sum(no_beis.aconc[0, ..., isop]))
    assert float(jnp.max(jnp.abs(out.ddep_hour[..., o3] - no_sgas.ddep_hour[..., o3]))) > 0.0

    def loss(s):
        o = run(s)
        return jnp.mean(o.aconc[0, ..., o3]) * 1.0e3 + jnp.mean(o.aconc[0, ..., isop]) * 1.0e3

    g = jax.grad(loss)(jnp.array([1.0]))
    h = 1.0e-3
    fd = (loss(jnp.array([1.0 + h])) - loss(jnp.array([1.0 - h]))) / (2 * h)
    assert float(g[0]) != 0.0
    np.testing.assert_allclose(float(g[0]), float(fd), rtol=2.0e-3)
