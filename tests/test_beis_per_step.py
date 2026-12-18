"""Per-sync-step BEIS4 (CMAQ ``GET_BEIS`` timing): CZANGLE, bundle round trip, interpolation,
online emissions, emission-control scaling, and layer-1 unit conversion."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.beis4 import (
    N_BEIS4_BVOC,
    BeisMet2D,
    beis4_online_mol_s,
    beis4_online_ppmv_s,
    beis4_speciated_emissions,
    czangle_cosz,
    load_beis4_table,
)
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    _add_online_beis4,
    _interp_met_3d,
    scale_met_biog_emissions,
)
from cmaq_jax.io_cmaq import (
    _beis_dad,
    _build_beis_met_2d,
    _pack_beis_met_payload,
    _unpack_beis_met_payload,
    convert_emis_mol_s_to_ppmv_s,
)

jax.config.update("jax_enable_x64", True)

NY, NX = 2, 3
LAT = np.array([[30.0, 33.0, 36.0], [31.0, 34.0, 37.0]])
LON = np.array([[-90.0, -85.0, -80.0], [-89.0, -84.0, -79.0]])


@pytest.fixture(scope="module")
def table():
    return load_beis4_table(CB6r5Model.from_def().mech)


def _czangle_ref(jdate: int, gmt: float) -> np.ndarray:
    """Independent float64 transcription of CMAQ beis4/czangle.F."""
    pi180 = np.pi / 180.0
    dad = gmt / 24.0 + (jdate % 1000)
    df = 360.0 / 365.242 * pi180 * dad
    sig = df + pi180 * (279.9348 + 1.914827 * np.sin(df) - 0.079525 * np.cos(df)
                        + 0.019938 * np.sin(2 * df) - 0.00162 * np.cos(2 * df))
    ds = 0.39784984 * np.sin(sig)
    dc = np.sqrt(1.0 - ds * ds)
    eqt = (0.123470 * np.sin(df) - 0.004289 * np.cos(df)
           + 0.153809 * np.sin(2 * df) + 0.060783 * np.cos(2 * df))
    tst = gmt + LON / 15.0 - eqt
    cz = ds * np.sin(pi180 * LAT) + dc * np.cos(pi180 * LAT) * np.cos(pi180 * 15.0 * np.abs(tst - 12.0))
    return np.clip(cz, -1.0, 1.0)


def _met_fields(rgrnd: float, temp2: float) -> dict[str, np.ndarray]:
    f = lambda v: np.full((NY, NX), v, dtype=np.float64)  # noqa: E731
    return dict(temp2=f(temp2), tempg=f(temp2 + 2.0), q2=f(0.015), prsfc=f(1.0e5), rgrnd=f(rgrnd),
                ustar=f(0.3), ra_kw={"radyni": f(0.02)}, rs_kw={"rstomi": f(0.004)}, lai=f(4.0),
                soit2=f(298.0))


def _beis_met(table, jdate: int, jtime: int, rgrnd: float, temp2: float) -> BeisMet2D:
    rng = np.random.default_rng(3)
    avg_s = rng.uniform(100.0, 2000.0, size=(NY, NX, N_BEIS4_BVOC))
    return _build_beis_met_2d(jdate=jdate, jtime=jtime, year0=jdate // 1000, lat=LAT, lon=LON,
                              avgemis_s=avg_s, avgemis_w=0.3 * avg_s,
                              mlfac=np.asarray(table.mlfac), **_met_fields(rgrnd, temp2))


def _met3d(bm: BeisMet2D | None, n_spc: int, emis: np.ndarray | None = None) -> Met3D:
    nz = 3
    z = lambda *s: jnp.zeros(s, dtype=jnp.float64)  # noqa: E731
    return Met3D(
        rhoj=jnp.full((nz, NY, NX), 1.1e4), u=z(nz, NY, NX + 1), v=z(nz, NY + 1, NX), bcon=None,
        zf=jnp.broadcast_to(jnp.array([40.0, 100.0, 200.0])[:, None, None], (nz, NY, NX)),
        zh=jnp.broadcast_to(jnp.array([20.0, 70.0, 150.0])[:, None, None], (nz, NY, NX)),
        kz=jnp.ones((nz, NY, NX)), pbl=jnp.full((NY, NX), 500.0), hol=z(NY, NX),
        convct=jnp.zeros((NY, NX), dtype=jnp.bool_), lcbl=jnp.full((NY, NX), 2, dtype=jnp.int32),
        temp=jnp.full((nz, NY, NX), 295.0), pres=jnp.ones((nz, NY, NX)), h2o=jnp.full((nz, NY, NX), 1.0e4),
        rj=None, het=z(nz, NY, NX, 1), seawater=z(nz, NY, NX),
        lsunlight=jnp.zeros((nz, NY, NX), dtype=jnp.bool_), vd=z(NY, NX, n_spc),
        emis=jnp.asarray(emis if emis is not None else np.zeros((NY, NX, n_spc))), beis_met=bm,
    )


def test_czangle_matches_fortran_transcription():
    for jdate, jtime in [(2022182, 103000), (2022182, 0), (2022355, 174500)]:
        gmt = jtime // 10000 + (jtime // 100 % 100) / 60.0
        dad = _beis_dad(jdate, jtime, jdate // 1000)
        lat_r = np.deg2rad(LAT)
        got = czangle_cosz(dad, np.sin(lat_r), np.cos(lat_r), LON)
        np.testing.assert_allclose(np.asarray(got), _czangle_ref(jdate, gmt), atol=1e-12)


def test_dad_is_linear_across_midnight_and_new_year():
    assert _beis_dad(2022182, 230000, 2022) + 1.0 / 24.0 == pytest.approx(_beis_dad(2022183, 0, 2022))
    assert _beis_dad(2022365, 230000, 2022) + 1.0 / 24.0 == pytest.approx(_beis_dad(2023001, 0, 2022))
    assert _beis_dad(2023001, 0, 2022) == pytest.approx(366.0)


def test_online_equals_hourly_beis_at_same_inputs(table):
    bm = _beis_met(table, 2022182, 180000, rgrnd=800.0, temp2=303.0)
    cosz = czangle_cosz(bm.dad, bm.sinlat, bm.coslat, bm.lon)
    from cmaq_jax.m3dry import compute_mcip_surface_rh_and_resistances
    _, rh2, ra, rs = compute_mcip_surface_rh_and_resistances(
        bm.temp2, bm.tempg, bm.q2, bm.prsfc, radyni=bm.radyni, rstomi=bm.rstomi)
    ref = beis4_speciated_emissions(
        table, avgemis_s=bm.avgemis_s, avgemis_w=bm.avgemis_w, soit2=bm.soit2, temp2=bm.temp2,
        tempg=bm.tempg, q2=bm.q2, rh2=rh2, prsfc=bm.prsfc, rgrnd=bm.rgrnd, coszen=cosz,
        ustar=bm.ustar, ra=ra, rs=rs, lai=bm.lai)
    got = beis4_online_mol_s(bm)
    assert float(jnp.max(got)) > 0.0
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-13, atol=0.0)


def test_bundle_payload_round_trip(table):
    bm = _beis_met(table, 2022182, 120000, rgrnd=300.0, temp2=298.0)
    bm = dataclasses.replace(bm, biog_scale=jnp.full((NY, NX, bm.mlfac.shape[1]), 1.5))
    back = _unpack_beis_met_payload(_pack_beis_met_payload(bm, np.float64))
    for a, b in zip(jax.tree_util.tree_leaves(bm), jax.tree_util.tree_leaves(back)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert _unpack_beis_met_payload({"emis": np.zeros(1)}) is None


def test_sunrise_step_is_dark_until_the_sun_is_up(table):
    """10-11 UTC on 1 July at 33-37 N: hourly interpolation emits from 10:00, CMAQ timing does not."""
    n_gas = table.mlfac.shape[1]
    ma = _met3d(_beis_met(table, 2022182, 100000, rgrnd=0.0, temp2=296.0), n_gas)
    mb = _met3d(_beis_met(table, 2022182, 110000, rgrnd=150.0, temp2=297.0), n_gas)
    w = 0.5 / 12.0
    mk = _interp_met_3d(ma, mb, jnp.asarray(w))
    assert float(mk.beis_met.dad) == pytest.approx(182.0 + (10.0 + w) / 24.0)
    cz = czangle_cosz(mk.beis_met.dad, mk.beis_met.sinlat, mk.beis_met.coslat, mk.beis_met.lon)
    dark = np.asarray(cz) <= 0.0
    assert dark.any()
    isop = table.gas_names.index("ISOP")
    online = np.asarray(beis4_online_mol_s(mk.beis_met))[..., isop]
    hourly_b = np.asarray(beis4_online_mol_s(mb.beis_met))[..., isop]
    # Cells still dark at 10:02:30 UTC but sunlit by 11 UTC: interpolating the hourly
    # emissions already emits w * E(11 UTC) > 0, CMAQ timing emits no isoprene yet.
    early = dark & (hourly_b > 0.0)
    assert early.any()
    assert np.all(online[early] == 0.0)


def test_add_online_beis4_conversion_and_scaling(table):
    n_gas = table.mlfac.shape[1]
    bm = _beis_met(table, 2022182, 180000, rgrnd=800.0, temp2=303.0)
    base = np.full((NY, NX, n_gas), 1.0e-6)
    met = _met3d(bm, n_gas, emis=base)
    x3 = jnp.asarray([1.0, 0.995, 0.985, 0.97])
    grid = Grid3D(dx1=jnp.asarray(12000.0), dx2=jnp.asarray(12000.0), x3face=x3)
    out = _add_online_beis4(met, grid)
    mol = np.asarray(beis4_online_mol_s(bm))
    ref = convert_emis_mol_s_to_ppmv_s(mol, np.asarray(met.rhoj)[0], 12000.0, 12000.0, ds=np.array([0.005]))
    np.testing.assert_allclose(np.asarray(out.emis) - base, ref, rtol=1e-12)
    # 4D (multi-layer) emis: biogenics go to layer 1 only
    met4 = _met3d(bm, n_gas, emis=np.zeros((2, NY, NX, n_gas)))
    out4 = _add_online_beis4(met4, grid)
    np.testing.assert_allclose(np.asarray(out4.emis)[0], ref, rtol=1e-12)
    assert float(jnp.max(jnp.abs(out4.emis[1]))) == 0.0
    # Controls scale biogenic ISOP (scalar and spatial), elevated mode leaves biogenics alone
    isop = table.gas_names.index("ISOP")
    s_scalar = scale_met_biog_emissions(met, jnp.array([2.0]), [isop])
    np.testing.assert_allclose(np.asarray(beis4_online_mol_s(s_scalar.beis_met))[..., isop], 2.0 * mol[..., isop])
    sp = jnp.arange(1.0, 1.0 + NY * NX).reshape(NY, NX, 1)
    s_sp = scale_met_biog_emissions(met, sp, [isop, -1][:1])
    np.testing.assert_allclose(np.asarray(beis4_online_mol_s(s_sp.beis_met))[..., isop],
                               np.asarray(sp)[..., 0] * mol[..., isop])
    other = [i for i in range(n_gas) if i != isop and mol[..., i].max() > 0][0]
    np.testing.assert_allclose(np.asarray(beis4_online_mol_s(s_sp.beis_met))[..., other], mol[..., other])
    assert scale_met_biog_emissions(met, jnp.array([2.0]), [isop], emis_layer_mode="elevated") is met
    # Gradient of total biogenic ISOP w.r.t. the control equals the unscaled ISOP total
    g = jax.grad(lambda s: jnp.sum(beis4_online_mol_s(
        scale_met_biog_emissions(met, s, [isop]).beis_met)[..., isop]))(jnp.array([1.0]))
    assert float(g[0]) == pytest.approx(float(mol[..., isop].sum()), rel=1e-12)
