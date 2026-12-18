"""Per-sync-step STAGE gas deposition (CMAQ ``GET_DEPV`` timing): equality with the hourly path at
identical inputs, conductance interpolation, HCHO bidi placement, bundle round trip."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import Met3D, _apply_online_stage_gas_vd, _interp_met_3d
from cmaq_jax.io_cmaq import _pack_stage_gas_met_payload, _unpack_stage_gas_met_payload
from cmaq_jax.m3dry import compute_mcip_surface_rh_and_resistances
from cmaq_jax.stage import (
    N_STAGE_LU,
    StageGasMet2D,
    load_stage_table,
    map_stage_hcho_bidi_to_species,
    map_stage_surrogate_vd_to_species,
    soil_hydrology_from_sltyp,
    stage_compute_surrogate_vd_and_hcho_bidi,
    stage_online_gas_vd,
)

jax.config.update("jax_enable_x64", True)
NY, NX = 2, 3


@pytest.fixture(scope="module")
def tables():
    mech = CB6r5Model.from_def().mech
    nr = build_aero_mech_map(mech, mech_name="cb6r5_ae7_aq").nr_names
    return load_stage_table(mech, nr_names=nr), mech


def _sgm(table, *, rgrnd: float, rstomi: float, radyni: float, temp2: float) -> StageGasMet2D:
    f = lambda v: jnp.full((NY, NX), v, dtype=jnp.float64)  # noqa: E731
    wsat, wfc, wwlt, wres, bslp = (jnp.asarray(a) for a in soil_hydrology_from_sltyp(np.full((NY, NX), 4.0)))
    lu = np.zeros((NY, NX, N_STAGE_LU)); lu[..., 4] = 0.6; lu[..., 2] = 0.4
    return StageGasMet2D(
        temp2=f(temp2), tempg=f(temp2 + 1.5), q2=f(0.014), prsfc=f(1.0e5), ustar=f(0.25), radyni=f(radyni),
        rstomi=f(rstomi), rgrnd=f(rgrnd), lai=f(3.5), veg=f(0.8), z0=f(0.4), soim1=f(0.25), soim2=f(0.28),
        soit2=f(297.0), wsat=wsat, wfc=wfc, wwlt=wwlt, wres=wres, bslp=bslp, snocov=f(0.0), lwmask=f(1.0),
        ocean=f(0.0), szone=f(0.0), seaice=f(0.0), stage_lufrac=jnp.asarray(lu), table=table,
        wr=f(1.0e-5), rn=f(0.0), rc=f(0.0),
    )


def _met3d(sgm: StageGasMet2D, n_spc: int, n_nr: int, emis_lays: int | None = None) -> Met3D:
    nz = 3
    z = lambda *s: jnp.zeros(s, dtype=jnp.float64)  # noqa: E731
    emis = z(NY, NX, n_spc) if emis_lays is None else z(emis_lays, NY, NX, n_spc)
    return Met3D(
        rhoj=jnp.full((nz, NY, NX), 1.1e4), u=z(nz, NY, NX + 1), v=z(nz, NY + 1, NX), bcon=None,
        zf=jnp.broadcast_to(jnp.array([40.0, 100.0, 200.0])[:, None, None], (nz, NY, NX)),
        zh=jnp.broadcast_to(jnp.array([20.0, 70.0, 150.0])[:, None, None], (nz, NY, NX)),
        kz=jnp.ones((nz, NY, NX)), pbl=jnp.full((NY, NX), 500.0), hol=z(NY, NX),
        convct=jnp.zeros((NY, NX), dtype=jnp.bool_), lcbl=jnp.full((NY, NX), 2, dtype=jnp.int32),
        temp=jnp.full((nz, NY, NX), 295.0), pres=jnp.ones((nz, NY, NX)), h2o=jnp.full((nz, NY, NX), 1.0e4),
        rj=None, het=z(nz, NY, NX, 1), seawater=z(nz, NY, NX), lsunlight=jnp.zeros((nz, NY, NX), dtype=jnp.bool_),
        vd=jnp.full((NY, NX, n_spc), 123.0), emis=emis, nr_vd=jnp.full((NY, NX, n_nr), 123.0),
        nr_emis=z(NY, NX, n_nr), stage_gas_met=sgm,
    )


def test_online_matches_hourly_stage_at_same_inputs(tables):
    table, _ = tables
    sgm = _sgm(table, rgrnd=600.0, rstomi=0.006, radyni=0.03, temp2=302.0)
    zh1 = jnp.full((NY, NX), 20.0)
    qss, _, ra, rs = compute_mcip_surface_rh_and_resistances(sgm.temp2, sgm.tempg, sgm.q2, sgm.prsfc,
                                                             radyni=sgm.radyni, rstomi=sgm.rstomi)
    vd_s, hc = stage_compute_surrogate_vd_and_hcho_bidi(
        table, temp2=sgm.temp2, tempg=sgm.tempg, q2=sgm.q2, qss_grnd=qss, ustar=sgm.ustar, ra=ra, rs=rs,
        rgrnd=sgm.rgrnd, lai=sgm.lai, veg=sgm.veg, z0=sgm.z0, zh1=zh1, soim1=sgm.soim1, soim2=sgm.soim2,
        soit2=sgm.soit2, wsat=sgm.wsat, wfc=sgm.wfc, wwlt=sgm.wwlt, wres=sgm.wres, bslp=sgm.bslp,
        snocov=sgm.snocov, lwmask=sgm.lwmask, ocean=sgm.ocean, szone=sgm.szone, seaice=sgm.seaice,
        stage_lufrac=sgm.stage_lufrac, wr=sgm.wr, rn=sgm.rn, rc=sgm.rc)
    ref_g, ref_n = map_stage_surrogate_vd_to_species(table, vd_s)
    ref_hg, ref_hn = map_stage_hcho_bidi_to_species(table, hc)
    g, n, hg, hn = stage_online_gas_vd(sgm, zh1)
    assert float(jnp.max(g)) > 0.0
    for a, b in [(g, ref_g), (n, ref_n), (hg, ref_hg), (hn, ref_hn)]:
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=0.0)


def test_sunrise_interpolates_stomatal_conductance_not_resistance(tables):
    """Night RSTOMI = 0 (RS = 1e30): halfway to day, CMAQ has RS = 2/g, not ~5e29."""
    table, mech = tables
    n_nr = len(table.nr_names)
    night = _met3d(_sgm(table, rgrnd=0.0, rstomi=0.0, radyni=0.01, temp2=295.0), mech.n_species, n_nr)
    day = _met3d(_sgm(table, rgrnd=300.0, rstomi=0.008, radyni=0.02, temp2=297.0), mech.n_species, n_nr)
    mid = _interp_met_3d(night, day, jnp.asarray(0.5))
    np.testing.assert_allclose(np.asarray(mid.stage_gas_met.rstomi), 0.004)
    o3 = mech.species.index("O3")
    vd_mid = _apply_online_stage_gas_vd(mid).vd[..., o3]
    vd_night = _apply_online_stage_gas_vd(night).vd[..., o3]
    assert np.all(np.asarray(vd_mid) > np.asarray(vd_night))


def test_apply_replaces_vd_and_adds_hcho_bidi_to_layer1(tables):
    table, mech = tables
    n_nr = len(table.nr_names)
    sgm = _sgm(table, rgrnd=600.0, rstomi=0.006, radyni=0.03, temp2=305.0)
    for lays in (None, 2):
        met = _met3d(sgm, mech.n_species, n_nr, emis_lays=lays)
        out = _apply_online_stage_gas_vd(met)
        g, n, hg, hn = stage_online_gas_vd(sgm, met.zh[0])
        np.testing.assert_allclose(np.asarray(out.vd), np.asarray(g))
        np.testing.assert_allclose(np.asarray(out.nr_vd), np.asarray(n))
        e1 = np.asarray(out.emis if lays is None else out.emis[0])
        np.testing.assert_allclose(e1, np.asarray(hg) / 40.0, rtol=1e-12)
        form = mech.species.index("FORM")
        assert e1[..., form].min() > 0.0
        if lays is not None:
            assert float(jnp.max(jnp.abs(out.emis[1]))) == 0.0


def test_stage_gas_payload_round_trip(tables):
    table, _ = tables
    sgm = _sgm(table, rgrnd=150.0, rstomi=0.003, radyni=0.02, temp2=299.0)
    back = _unpack_stage_gas_met_payload(_pack_stage_gas_met_payload(sgm, np.float64))
    assert back.table.surr_names == table.surr_names and back.table.nr_names == table.nr_names
    for a, b in zip(jax.tree_util.tree_leaves(sgm), jax.tree_util.tree_leaves(back)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    g1 = stage_online_gas_vd(sgm, jnp.full((NY, NX), 20.0))[0]
    g2 = stage_online_gas_vd(back, jnp.full((NY, NX), 20.0))[0]
    np.testing.assert_array_equal(np.asarray(g1), np.asarray(g2))
    assert _unpack_stage_gas_met_payload({"vd": np.zeros(1)}) is None


def test_online_aero_and_bidi_resistances_come_from_interpolated_conductances():
    """StageAeroDepMet2D.radyni / StageBidiMet2D.rstomi: R = 1/G after interpolation (CMAQ GET_MET)."""
    import dataclasses

    from cmaq_jax.driver_3d import StageAeroDepMet2D, _stage_ra, _stage_rs
    from cmaq_jax.io_cmaq import (_pack_stage_aero_met_payload, _pack_stage_bidi_met_payload,
                                  _unpack_stage_aero_met_payload, _unpack_stage_bidi_met_payload)
    from cmaq_jax.m3dry import RESIST_MAX
    from cmaq_jax.stage import StageBidiMet2D

    f = lambda v: jnp.full((NY, NX), v, dtype=jnp.float64)  # noqa: E731
    sam = StageAeroDepMet2D(temp2=f(295.0), tempg=f(296.0), prsfc=f(1e5), ustar=f(0.2), ra=f(50.0), lai=f(3.0),
                            veg=f(0.8), z0=f(0.3), soim1=f(0.2), soit2=f(296.0), wfc=f(0.3), seaice=f(0.0),
                            stage_lufrac=jnp.ones((NY, NX, N_STAGE_LU)) / N_STAGE_LU)
    names = [fl.name for fl in dataclasses.fields(StageBidiMet2D)]
    sbm = StageBidiMet2D(**{n: (jnp.asarray(False) if n == "apply_daily_fert" else f(1.0))
                            for n in names if n != "rstomi"})
    # Legacy bundles (no conductance): unchanged behaviour
    assert _stage_ra(sam) is sam.ra and _stage_rs(sbm) is sbm.rs
    sam_g = dataclasses.replace(sam, radyni=f(0.0))
    sam_d = dataclasses.replace(sam, radyni=f(0.04))
    sbm_g = dataclasses.replace(sbm, rstomi=f(0.0))
    sbm_d = dataclasses.replace(sbm, rstomi=f(0.008))
    np.testing.assert_allclose(np.asarray(_stage_ra(sam_g)), RESIST_MAX)
    mid_a = jax.tree_util.tree_map(lambda a, b: 0.5 * a + 0.5 * b, sam_g, sam_d)
    mid_b = jax.tree_util.tree_map(lambda a, b: 0.5 * a + 0.5 * b, sbm_g, sbm_d)
    np.testing.assert_allclose(np.asarray(_stage_ra(mid_a)), 1.0 / 0.02)
    np.testing.assert_allclose(np.asarray(_stage_rs(mid_b)), 1.0 / 0.004)
    # Optional conductances survive the bundle round trip; absent in old payloads
    assert _unpack_stage_aero_met_payload(_pack_stage_aero_met_payload(sam_d, np.float64)).radyni is not None
    assert _unpack_stage_aero_met_payload(_pack_stage_aero_met_payload(sam, np.float64)).radyni is None
    sbm_d2 = dataclasses.replace(sbm_d, mhp1=f(1e-6), mhp2=f(1e-6))
    assert _unpack_stage_bidi_met_payload(_pack_stage_bidi_met_payload(sbm_d2, np.float64)).rstomi is not None
