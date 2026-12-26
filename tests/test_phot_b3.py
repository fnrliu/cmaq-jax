"""Tests for Part B3: CMAQ OMI ozone column timing, SEASONAL_STRAT_O3, phot air density, and defaults-in-use."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    PhotMet3D,
    PhotOmiMaps,
    State3D,
    collect_bundle_defaults_in_use,
    resolve_phot_o3_column_timing,
    run_3d_hour,
    run_hourly_adjoint,
)
from cmaq_jax.io_cmaq import load_grid_bundle, save_grid_bundle
from cmaq_jax.phot import (
    DENS_CONV,
    compute_omi_o3_column_cmaq,
    phot_3d_step,
    solar_geometry,
)
from cmaq_jax.phot_data import (
    OMITable,
    build_daily_omi_maps,
    interp_omi_o3_column,
    load_csqy_data,
    load_omi_table,
    load_optics_data,
    seasonal_strat_o3_min,
)


def _to_phot_omi_pytree(d: dict[str, np.ndarray]) -> PhotOmiMaps:
    return PhotOmiMaps(
        jdates=jnp.asarray(d["phot_omi_jdates"], dtype=jnp.int32),
        t_prev=jnp.asarray(d["phot_omi_t_prev"], dtype=jnp.float64),
        t_next=jnp.asarray(d["phot_omi_t_next"], dtype=jnp.float64),
        prev_idx=jnp.asarray(d["phot_omi_prev_idx"], dtype=jnp.int32),
        next_idx=jnp.asarray(d["phot_omi_next_idx"], dtype=jnp.int32),
        maps=jnp.asarray(d["phot_omi_maps"], dtype=jnp.float64),
        weights=jnp.asarray(d["phot_omi_weights"], dtype=jnp.float64),
        polar=jnp.asarray(d["phot_omi_polar"], dtype=jnp.float64),
        meta=jnp.asarray(d["phot_omi_meta"], dtype=jnp.float64),
    )


def test_seasonal_strat_o3_min_matches_epa_july1_and_edge_cases():
    # EPA CMAQ v6.0 12SE1 log value for 2022182 with VGTOP = 5000 Pa
    val_12se1 = seasonal_strat_o3_min(2022182, 5000.0)
    assert f"{val_12se1:.6f}" == "0.439109"

    # Boundary pressure cases (above 1000 mbar and below 0.1 mbar) and cyclic winter dates
    v_surf = seasonal_strat_o3_min(2022001, 110000.0)
    v_top = seasonal_strat_o3_min(2022365, 5.0)
    v_leap = seasonal_strat_o3_min(2024183, 5000.0)
    assert v_surf == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < v_top < 0.001
    assert 0.3 < v_leap < 0.6


def test_omi_cmaq_extrapolation_missing_data_polar_and_finite_grad():
    # Construct a synthetic 4-date OMI table with a missing corner and polar latitudes
    lats = np.array([80.0, 40.0, 0.0, -40.0, -80.0], dtype=np.float64)
    lons = np.linspace(-180.0, 180.0, 5, dtype=np.float64)
    times = np.array(
        [
            2022.0 + 181.5 / 365.0,
            2022.0 + 182.5 / 365.0,
            2022.0 + 183.5 / 365.0,
            2022.0 + 184.5 / 365.0,
        ],
        dtype=np.float64,
    )
    ozone = np.zeros((4, 5, 5), dtype=np.float64)
    for it in range(4):
        ozone[it] = 280.0 + 10.0 * it + 0.2 * lats[:, None] + 0.05 * lons[None, :]
    # Inject missing value (-1.0) on one corner of map 0 and one polar lon on map 1
    ozone[0, 1, 1] = -1.0
    ozone[1, 0, 2] = -1.0
    ozone[:, :, -1] = ozone[:, :, 0]
    omi = OMITable(times=times, lats=lats, lons=lons, ozone=ozone)

    lat_g = np.array([[85.0, 35.0], [-85.0, 20.0]], dtype=np.float64)
    lon_g = np.array([[-95.0, 30.0], [-120.0, -70.0]], dtype=np.float64)

    omi_dict = build_daily_omi_maps(omi, lat_g, lon_g, [2022182, 2022183])
    om = _to_phot_omi_pytree(omi_dict)

    # Morning (06:00 UTC, x1 = 0.75 < 1): matches interp_omi_o3_column identically!
    got_am = np.asarray(
        compute_omi_o3_column_cmaq(
            om.jdates, om.t_prev, om.t_next, om.prev_idx, om.next_idx,
            om.maps, om.weights, om.polar, om.meta, jnp.asarray(lat_g),
            2022.0, 182.0, 6.0,
        )
    )
    ref_am = interp_omi_o3_column(omi, lat_g, lon_g, 2022182, 60000)
    np.testing.assert_allclose(got_am, ref_am, rtol=1e-13, atol=1e-12)

    # Afternoon (18:00 UTC, x1 = 1.25 > 1): extrapolates from (181.5, 182.5) instead of switching to (182.5, 183.5)
    got_pm = np.asarray(
        compute_omi_o3_column_cmaq(
            om.jdates, om.t_prev, om.t_next, om.prev_idx, om.next_idx,
            om.maps, om.weights, om.polar, om.meta, jnp.asarray(lat_g),
            2022.0, 182.0, 18.0,
        )
    )
    # Check unclipped linear extrapolation with missing-corner renormalization on cell (1, 1):
    # maps[0] is day 181.5 (corner (1, 1) missing -> weight < 1), maps[1] is day 182.5 -> at 182 + 0.75, x1 = 1.25
    oz_num_11 = (1.0 - 1.25) * omi_dict["phot_omi_maps"][0, 1, 1] + 1.25 * omi_dict["phot_omi_maps"][1, 1, 1]
    oz_den_11 = (1.0 - 1.25) * omi_dict["phot_omi_weights"][0, 1, 1] + 1.25 * omi_dict["phot_omi_weights"][1, 1, 1]
    expected_pm_11 = oz_num_11 / oz_den_11
    assert got_pm[1, 1] == pytest.approx(expected_pm_11, rel=1e-13)
    # Also check clean cell (0, 1) where all 8 corners are valid (weight == 1.0)
    assert omi_dict["phot_omi_weights"][0, 0, 1] == pytest.approx(1.0, rel=1e-13)
    expected_pm_01 = (1.0 - 1.25) * omi_dict["phot_omi_maps"][0, 0, 1] + 1.25 * omi_dict["phot_omi_maps"][1, 0, 1]
    assert got_pm[0, 1] == pytest.approx(expected_pm_01, rel=1e-13)

    # Midnight switch: 2022183 00:02:30 UTC switches to pair (182.5, 183.5) cleanly
    got_d2 = np.asarray(
        compute_omi_o3_column_cmaq(
            om.jdates, om.t_prev, om.t_next, om.prev_idx, om.next_idx,
            om.maps, om.weights, om.polar, om.meta, jnp.asarray(lat_g),
            2022.0, 183.0, 2.5 / 60.0,
        )
    )
    ref_d2 = interp_omi_o3_column(omi, lat_g, lon_g, 2022183, 230)
    np.testing.assert_allclose(got_d2, ref_d2, rtol=1e-13, atol=1e-12)

    # Finite AD derivative w.r.t. utc_hr matches central FD
    def _f(u):
        return jnp.sum(
            compute_omi_o3_column_cmaq(
                om.jdates, om.t_prev, om.t_next, om.prev_idx, om.next_idx,
                om.maps, om.weights, om.polar, om.meta, jnp.asarray(lat_g),
                2022.0, 182.0, u,
            )
        )

    u0 = jnp.asarray(17.5, dtype=jnp.float64)
    g_ad = float(jax.grad(_f)(u0))
    eps = 1.0e-2
    g_fd = (float(_f(u0 + eps)) - float(_f(u0 - eps))) / (2.0 * eps)
    assert np.isfinite(g_ad)
    assert g_ad == pytest.approx(g_fd, rel=1e-7)


def test_resolve_phot_o3_column_timing_warning_and_defaults_in_use(capsys):
    ny, nx = 2, 2
    grid_bare = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.linspace(1.0, 0.0, 4),
        lat=jnp.full((ny, nx), 33.75),
        lon=jnp.full((ny, nx), -84.39),
    )
    met_dummy = Met3D(
        rhoj=jnp.ones((3, ny, nx)),
        u=jnp.zeros((3, ny, nx + 1)),
        v=jnp.zeros((3, ny + 1, nx)),
        bcon=None,
        zf=jnp.ones((3, ny, nx)),
        zh=jnp.ones((3, ny, nx)),
        kz=jnp.ones((3, ny, nx)),
        pbl=jnp.full((ny, nx), 500.0),
        hol=jnp.zeros((ny, nx)),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        temp=jnp.full((3, ny, nx), 295.0),
        pres=jnp.ones((3, ny, nx)),
        h2o=jnp.full((3, ny, nx), 1.0e4),
        rj=None,
        het=jnp.zeros((3, ny, nx, 1)),
        seawater=jnp.zeros((3, ny, nx)),
        lsunlight=jnp.ones((3, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, 1)),
        emis=jnp.zeros((ny, nx, 1)),
        solar_jdate=jnp.asarray(2022182, dtype=jnp.int32),
        solar_jtime=jnp.asarray(170000, dtype=jnp.int32),
    )

    assert resolve_phot_o3_column_timing("interpolate", grid_bare, met_dummy) == ("interpolate", "hourly")
    assert capsys.readouterr().out == ""

    assert resolve_phot_o3_column_timing("cmaq", grid_bare, met_dummy) == ("interpolate", "hourly_fallback")
    out = capsys.readouterr().out
    assert "WARNING:" in out and "phot_omi_maps" in out

    defs = collect_bundle_defaults_in_use(
        grid_bare,
        met_dummy,
        {},
        kz_per_step_enabled=False,
        solar_per_step_enabled=True,
        phot_surface_albedo_enabled=False,
        phot_o3_column_timing="interpolate",
        phot_o3_column_timing_source="hourly_fallback",
        min_strat_o3_source="default",
    )
    assert "phot_alb_ref (grid.npz)" in defs
    assert "phot_omi_maps (grid.npz)" in defs
    assert "vgtop / solar_jdate (grid.npz)" in defs
    assert "airdens (hourly)" in defs


def test_phot_air_density_and_omi_checkpoint_mismatch(tmp_path: Path):
    """Verify B3c air density scaling in _run_phot and checkpoint refusal on phot_o3_column_timing."""
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    nz, ny, nx = 2, 2, 2
    n_spc = model.ktab.n_species
    n_phot = len(model.mech.photab)
    n_het = len(model.mech.hetero)
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    no2_idx = spc["NO2"]

    lat = jnp.full((ny, nx), 33.75, dtype=jnp.float64)
    lon = jnp.full((ny, nx), -84.39, dtype=jnp.float64)
    omi = load_omi_table()
    omi_dict = build_daily_omi_maps(omi, np.asarray(lat), np.asarray(lon), [2022182])
    om = _to_phot_omi_pytree(omi_dict)

    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.array([1.0, 0.5, 0.0], dtype=jnp.float64),
        lat=lat,
        lon=lon,
        phot_omi_maps=om,
    )
    # Round-trip save/load of PhotOmiMaps in grid.npz
    save_grid_bundle(tmp_path / "grid.npz", grid, lat=np.asarray(lat), lon=np.asarray(lon))
    grid_rt, extras_rt = load_grid_bundle(tmp_path / "grid.npz")
    assert grid_rt.phot_omi_maps is not None
    np.testing.assert_array_equal(np.asarray(grid_rt.phot_omi_maps.jdates), np.array([2022182], dtype=np.int32))
    np.testing.assert_allclose(np.asarray(grid_rt.phot_omi_maps.maps), omi_dict["phot_omi_maps"])

    # Verify B3c air density: dry-air airdens (2.6% lower than moist ideal gas) raises acetone/ALD2 J-values
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()
    t = jnp.full((nz, ny, nx), 300.0, dtype=jnp.float64)
    p = jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64)
    zf = jnp.broadcast_to(jnp.array([50.0, 200.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(jnp.array([25.0, 125.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx))
    o3 = jnp.full((nz, ny, nx), 0.05, dtype=jnp.float64)
    no2 = jnp.full((nz, ny, nx), 0.005, dtype=jnp.float64)
    cos_sza, _, rsqd, lsun = solar_geometry(2022.0, 182.0, 17.5, lat, lon)
    rho_moist_ideal = (p * 101325.0) / (8.314462618 * t) * 28.9628e-3
    rho_dry = rho_moist_ideal / 1.026  # 2.6% lower dry-air density
    rj_moist = np.asarray(phot_3d_step(phot_table, optics_table, t, p, zf, zh, o3, no2, cos_sza, rsqd))
    rj_dry = np.asarray(
        phot_3d_step(phot_table, optics_table, t, p, zf, zh, o3, no2, cos_sza, rsqd, air_dens=rho_dry * DENS_CONV)
    )
    i_acet = list(phot_table.phot_names).index("ACET_IUPAC10")
    rel_gain = float(np.mean(rj_dry[0, ..., i_acet] / rj_moist[0, ..., i_acet] - 1.0))
    assert 0.015 < rel_gain < 0.040, rel_gain

    # Checkpoint reuse refusal on phot_o3_column_timing mismatch
    conc0 = jnp.full((nz, ny, nx, n_spc), 1.0e-3, dtype=jnp.float64)
    state0 = State3D.from_conc(conc0)
    met = Met3D(
        rhoj=jnp.full((nz, ny, nx), 5000.0, dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=jnp.full((nz, ny, nx), 5.0, dtype=jnp.float64).at[-1].set(0.0),
        pbl=jnp.full((ny, nx), 150.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -1.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        temp=t,
        pres=p,
        h2o=jnp.full((nz, ny, nx), 2.5e4, dtype=jnp.float64),
        rj=jnp.zeros((nz, ny, nx, n_phot), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, n_het), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.broadcast_to(lsun[None, :, :], (nz, ny, nx)),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        airdens=rho_dry,
        phot_met=PhotMet3D(cos_sza=cos_sza, rsqd=rsqd, total_o3_col=jnp.full((ny, nx), 300.0)),
        solar_jdate=jnp.asarray(2022182, dtype=jnp.int32),
        solar_jtime=jnp.asarray(170000, dtype=jnp.int32),
    )

    def _make_step(timing: str):
        def _step(st, u_ctrl):
            return run_3d_hour(
                model.rtab,
                model.ktab,
                st,
                replace(met, emis=met.emis + u_ctrl),
                grid_rt,
                met_end=met,
                n_steps=1,
                dt_sec=60.0,
                phot_table=phot_table,
                optics_table=optics_table,
                o3_idx=o3_idx,
                no2_idx=no2_idx,
                enable_inline_phot=True,
                solar_per_step=True,
                phot_o3_column_timing=timing,
                min_strat_o3_frac=jnp.asarray(seasonal_strat_o3_min(2022182, 5000.0)),
            )

        return _step

    u0 = [jnp.zeros((ny, nx, n_spc), dtype=jnp.float64)]
    fwd_dir = tmp_path / "fwd_ckpt_legacy"
    run_hourly_adjoint(
        _make_step("interpolate"),
        state0,
        u0,
        n_hours=1,
        terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
        checkpoint_dir=fwd_dir,
        checkpoint_meta={"solar_per_step": True},  # absent phot_o3_column_timing -> legacy "interpolate"
        jit_hour=False,
    )
    with pytest.raises(ValueError, match="phot_o3_column_timing"):
        run_hourly_adjoint(
            _make_step("cmaq"),
            state0,
            u0,
            n_hours=1,
            terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
            reuse_forward_dir=fwd_dir,
            checkpoint_meta={"solar_per_step": True, "phot_o3_column_timing": "cmaq"},
            jit_hour=False,
        )
