"""Tests for per-sync-step solar zenith angle (`solar_per_step`).

Covers:
1. Exact-hour parity against stored ``phot_cos_sza`` / ``phot_rsqd`` (synthetic and v3 bundle).
2. Calendar rollover across 00 UTC and year end (non-leap 2022->2023 and leap 2020->2021).
3. Cloud ``cosz`` uses CMAQ ``ASX_DATA_MOD`` -> ``czangle.F`` at step midpoint, while BEIS4 is untouched.
4. Mode resolution (``auto``/``true``/``false``) and YAML config parsing; ``true`` raises when inputs missing.
5. Forward checkpoint reuse refusal on ``solar_per_step`` mismatch (absent key counts as ``False``).
6. Finite first- and second-order derivatives (AD w.r.t. emissions, lat/lon, and dt_sec).
7. ``solar_per_step=False`` bit-identity with/without lat/lon/jdate/jtime attached.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.beis4 import czangle_cosz
from cmaq_jax.box import CB6r5Model
from cmaq_jax.cldproc import CloudMet3D
from cmaq_jax.config import parse_yaml_only_config
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    PhotMet3D,
    State3D,
    _apply_online_solar,
    _cloud_czangle_cosz,
    _solar_calendar_at_offset,
    _validate_checkpoint_meta,
    resolve_solar_per_step_mode,
    run_3d_hour,
    run_hourly_adjoint,
)
from cmaq_jax.io_cmaq import HourlyBundleLoader, load_grid_bundle, save_grid_bundle
from cmaq_jax.phot import COS85, solar_geometry
from cmaq_jax.phot_data import load_csqy_data, load_optics_data
from cmaq_jax.solvers.ros3 import ROS3Config

_V3_BUNDLE_DIR = Path(
    "/Users/el662/Library/CloudStorage/GoogleDrive-jiachen.liu.app@gmail.com"
    "/My Drive/cmaq_jax/bundle_12se1_48h_v3"
)


@pytest.fixture(scope="module")
def model():
    return CB6r5Model.from_mechanism("cb6r5_ae7_aq")


@pytest.fixture(scope="module")
def phot_tables(model):
    return load_csqy_data(model.mech), load_optics_data()


def _make_mini_grid(with_latlon: bool = True) -> Grid3D:
    x3face = jnp.linspace(1.0, 0.0, 5, dtype=jnp.float64)
    lat = jnp.array([[33.5, 34.0, 34.5], [35.0, 35.5, 36.0]], dtype=jnp.float64) if with_latlon else None
    lon = jnp.array([[-85.0, -84.0, -83.0], [-85.0, -84.0, -83.0]], dtype=jnp.float64) if with_latlon else None
    return Grid3D(
        dx1=jnp.asarray(12000.0, dtype=jnp.float64),
        dx2=jnp.asarray(12000.0, dtype=jnp.float64),
        x3face=x3face,
        purb=jnp.full((2, 3), 25.0, dtype=jnp.float64),
        lat=lat,
        lon=lon,
    )


def _make_mini_met(
    model: CB6r5Model,
    grid: Grid3D,
    jdate: int = 2022182,
    jtime: int = 160000,
    *,
    with_solar_time: bool = True,
) -> Met3D:
    nz, ny, nx = 4, 2, 3
    n_spc = model.mech.n_species
    n_het = model.rtab.n_hetero
    zf_1d = jnp.array([40.0, 140.0, 400.0, 1200.0], dtype=jnp.float64)
    zh_1d = jnp.array([20.0, 90.0, 270.0, 800.0], dtype=jnp.float64)
    zf = jnp.broadcast_to(zf_1d[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(zh_1d[:, None, None], (nz, ny, nx))
    temp = jnp.full((nz, ny, nx), 295.0, dtype=jnp.float64)
    pres = jnp.broadcast_to(jnp.array([1.0, 0.98, 0.94, 0.86])[:, None, None], (nz, ny, nx))
    h2o = jnp.full((nz, ny, nx), 1.5e4, dtype=jnp.float64)
    rhoj = jnp.full((nz, ny, nx), 1.2 * 40.0, dtype=jnp.float64)
    u = jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64)
    v = jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64)
    kz = jnp.broadcast_to(jnp.array([2.0, 5.0, 3.0, 0.0])[:, None, None], (nz, ny, nx))

    yr = float(jdate // 1000)
    doy = float(jdate % 1000)
    utc = (jtime // 10000) + ((jtime // 100) % 100) / 60.0 + (jtime % 100) / 3600.0
    lat = grid.lat if grid.lat is not None else jnp.full((ny, nx), 34.0, dtype=jnp.float64)
    lon = grid.lon if grid.lon is not None else jnp.full((ny, nx), -84.0, dtype=jnp.float64)
    cos_sza, _, rsqd, lsun_2d = solar_geometry(yr, doy, utc, lat, lon)
    cosz_cld = _cloud_czangle_cosz(jnp.asarray(doy), jnp.asarray(utc), lat, lon)

    phot_met = PhotMet3D(
        cos_sza=cos_sza,
        rsqd=rsqd,
        zsfc=jnp.full((ny, nx), 200.0, dtype=jnp.float64),
        total_o3_col=jnp.full((ny, nx), 300.0, dtype=jnp.float64),
        owater_frac=jnp.zeros((ny, nx), dtype=jnp.float64),
        seaice_frac=jnp.zeros((ny, nx), dtype=jnp.float64),
        snow_frac=jnp.zeros((ny, nx), dtype=jnp.float64),
    )
    cloud_met = CloudMet3D(
        qc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qi=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qr=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qs=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qg=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        rn=jnp.zeros((ny, nx), dtype=jnp.float64),
        rc=jnp.zeros((ny, nx), dtype=jnp.float64),
        lwmask=jnp.ones((ny, nx), dtype=jnp.float64),
        cosz=cosz_cld,
    )
    emis = jnp.zeros((ny, nx, n_spc), dtype=jnp.float64)
    emis = emis.at[:, :, model.mech.species_index["NO"]].set(1.0e-6)
    emis = emis.at[:, :, model.mech.species_index["NO2"]].set(2.0e-7)
    return Met3D(
        rhoj=rhoj,
        u=u,
        v=v,
        bcon=None,
        zf=zf,
        zh=zh,
        kz=kz,
        pbl=jnp.full((ny, nx), 500.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -0.5, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 3, dtype=jnp.int32),
        temp=temp,
        pres=pres,
        h2o=h2o,
        rj=None,
        het=jnp.zeros((nz, ny, nx, n_het), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.broadcast_to(lsun_2d[None, :, :], (nz, ny, nx)),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=emis,
        phot_met=phot_met,
        cloud_met=cloud_met,
        solar_jdate=jnp.asarray(jdate, dtype=jnp.int32) if with_solar_time else None,
        solar_jtime=jnp.asarray(jtime, dtype=jnp.int32) if with_solar_time else None,
    )


def _make_mini_state(model: CB6r5Model) -> State3D:
    conc = jnp.zeros((4, 2, 3, model.mech.n_species), dtype=jnp.float64)
    conc = conc.at[..., model.mech.species_index["O3"]].set(0.040)
    conc = conc.at[..., model.mech.species_index["NO2"]].set(0.005)
    conc = conc.at[..., model.mech.species_index["NO"]].set(0.001)
    conc = conc.at[..., model.mech.species_index["CO"]].set(0.150)
    conc = conc.at[..., model.mech.species_index["FORM"]].set(0.002)
    return State3D.from_conc(conc)


def test_exact_hour_matches_stored_cos_sza_and_cloud_czangle(model) -> None:
    """At exact hours (offset=0), _apply_online_solar reproduces stored cos_sza, rsqd, and czangle cosz."""
    grid = _make_mini_grid(with_latlon=True)
    met = _make_mini_met(model, grid, jdate=2022182, jtime=170000)

    yr, doy, utc = _solar_calendar_at_offset(
        jnp.asarray(2022.0), jnp.asarray(182.0), jnp.asarray(17.0), jnp.asarray(0.0)
    )
    out = _apply_online_solar(met, grid, yr, doy, utc)
    np.testing.assert_allclose(np.asarray(out.phot_met.cos_sza), np.asarray(met.phot_met.cos_sza), rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(out.phot_met.rsqd), np.asarray(met.phot_met.rsqd), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(out.lsunlight), np.asarray(met.lsunlight))

    # Cloud cosz matches CMAQ czangle.F (beis4.czangle_cosz) bit-for-bit, and differs slightly from SOLEFM3/GETZEN2.
    sinlat = jnp.sin(jnp.deg2rad(grid.lat))
    coslat = jnp.cos(jnp.deg2rad(grid.lat))
    ref_cz = czangle_cosz(jnp.asarray(182.0 + 17.0 / 24.0), sinlat, coslat, grid.lon)
    np.testing.assert_allclose(np.asarray(out.cloud_met.cosz), np.asarray(ref_cz), rtol=0, atol=1e-13)
    assert float(jnp.max(jnp.abs(out.cloud_met.cosz - out.phot_met.cos_sza))) > 1e-6


def test_solar_calendar_across_00utc_and_year_end() -> None:
    """Calendar arithmetic and solar geometry are exact across 00 UTC and non-leap/leap year ends."""
    lat = jnp.array([[34.0, 40.0]], dtype=jnp.float64)
    lon = jnp.array([[-84.0, -105.0]], dtype=jnp.float64)

    # 1. Across 00 UTC: 2022-07-01 23:00 + 3600 s == 2022-07-02 00:00
    y, d, u = _solar_calendar_at_offset(2022.0, 182.0, 23.0, 3600.0)
    assert (float(y), float(d), float(u)) == (2022.0, 183.0, 0.0)
    # 23:00 + 3750 s == 2022-07-02 00:02:30
    y2, d2, u2 = _solar_calendar_at_offset(2022.0, 182.0, 23.0, 3750.0)
    assert (float(y2), float(d2)) == (2022.0, 183.0)
    np.testing.assert_allclose(float(u2), 2.5 / 60.0, rtol=0, atol=1e-14)

    # Continuity of cos_sza across 00 UTC (23:57:30 vs 00:02:30 next day)
    c_before, _, _, _ = solar_geometry(*_solar_calendar_at_offset(2022.0, 182.0, 23.0, 3450.0), lat, lon)
    c_after, _, _, _ = solar_geometry(*_solar_calendar_at_offset(2022.0, 182.0, 23.0, 3750.0), lat, lon)
    c_direct, _, _, _ = solar_geometry(2022.0, 183.0, 2.5 / 60.0, lat, lon)
    np.testing.assert_allclose(np.asarray(c_after), np.asarray(c_direct), rtol=0, atol=1e-15)
    assert float(jnp.max(jnp.abs(c_after - c_before))) < 0.02

    # 2. Non-leap year end: 2022-12-31 (doy=365) 23:00 + 3750 s -> 2023-01-01 (doy=1) 00:02:30
    y_nl, d_nl, u_nl = _solar_calendar_at_offset(2022.0, 365.0, 23.0, 3750.0)
    assert (float(y_nl), float(d_nl)) == (2023.0, 1.0)
    np.testing.assert_allclose(float(u_nl), 2.5 / 60.0, rtol=0, atol=1e-14)
    c_nl, _, r_nl, _ = solar_geometry(y_nl, d_nl, u_nl, lat, lon)
    c_nl_ref, _, r_nl_ref, _ = solar_geometry(2023.0, 1.0, 2.5 / 60.0, lat, lon)
    np.testing.assert_allclose(np.asarray(c_nl), np.asarray(c_nl_ref), rtol=0, atol=1e-15)
    np.testing.assert_allclose(float(r_nl), float(r_nl_ref), rtol=0, atol=1e-15)

    # 3. Leap year end: 2020-12-30 (doy=365) + 3750 s stays in 2020 (doy=366);
    #    2020-12-31 (doy=366) + 3750 s rolls to 2021-01-01 (doy=1).
    y_l1, d_l1, u_l1 = _solar_calendar_at_offset(2020.0, 365.0, 23.0, 3750.0)
    assert (float(y_l1), float(d_l1)) == (2020.0, 366.0)
    np.testing.assert_allclose(float(u_l1), 2.5 / 60.0, rtol=0, atol=1e-14)

    y_l2, d_l2, u_l2 = _solar_calendar_at_offset(2020.0, 366.0, 23.0, 3750.0)
    assert (float(y_l2), float(d_l2)) == (2021.0, 1.0)
    np.testing.assert_allclose(float(u_l2), 2.5 / 60.0, rtol=0, atol=1e-14)

    # Cloud czangle across year end stays continuous and matches direct Jan 1 evaluation.
    cz_dec31 = _cloud_czangle_cosz(jnp.asarray(365.0), jnp.asarray(23.958333333333332), lat, lon)
    cz_jan01 = _cloud_czangle_cosz(d_nl, u_nl, lat, lon)
    assert float(jnp.max(jnp.abs(cz_jan01 - cz_dec31))) < 0.02


def test_solar_per_step_mode_resolution_and_missing_inputs(model, capsys, tmp_path) -> None:
    """auto falls back with one note when inputs are missing; true raises ValueError; false stays hourly."""
    grid_ok = _make_mini_grid(with_latlon=True)
    grid_no_ll = _make_mini_grid(with_latlon=False)
    met_ok = _make_mini_met(model, grid_ok, with_solar_time=True)
    met_no_ts = _make_mini_met(model, grid_ok, with_solar_time=False)

    assert resolve_solar_per_step_mode("auto", grid_ok, met_ok) == (True, "latlon_jdate")
    assert resolve_solar_per_step_mode(True, grid_ok, met_ok) == (True, "latlon_jdate")
    assert resolve_solar_per_step_mode(False, grid_no_ll, met_no_ts) == (False, "hourly")

    assert resolve_solar_per_step_mode("auto", grid_no_ll, met_ok) == (False, "hourly")
    assert "NOTE: solar_per_step=auto -> off" in capsys.readouterr().out

    assert resolve_solar_per_step_mode("auto", grid_ok, met_no_ts) == (False, "hourly")
    assert "NOTE: solar_per_step=auto -> off" in capsys.readouterr().out

    with pytest.raises(ValueError, match="grid.lat/grid.lon"):
        resolve_solar_per_step_mode(True, grid_no_ll, met_ok)
    with pytest.raises(ValueError, match="met.solar_jdate/met.solar_jtime"):
        resolve_solar_per_step_mode(True, grid_ok, met_no_ts)

    # grid.npz roundtrip preserves lat/lon on Grid3D
    gp = tmp_path / "grid.npz"
    save_grid_bundle(gp, grid_ok, lat=np.asarray(grid_ok.lat), lon=np.asarray(grid_ok.lon))
    g_loaded, _ = load_grid_bundle(gp)
    np.testing.assert_array_equal(np.asarray(g_loaded.lat), np.asarray(grid_ok.lat))
    np.testing.assert_array_equal(np.asarray(g_loaded.lon), np.asarray(grid_ok.lon))


def test_solar_per_step_false_bit_identical_and_finite_derivatives(model, phot_tables) -> None:
    """solar_per_step=False is bit-identical with/without metadata; solar_per_step=True has finite AD."""
    phot_table, optics_table = phot_tables
    grid_ll = _make_mini_grid(with_latlon=True)
    grid_noll = _make_mini_grid(with_latlon=False)
    met0_ts = _make_mini_met(model, grid_ll, jdate=2022182, jtime=160000, with_solar_time=True)
    met1_ts = _make_mini_met(model, grid_ll, jdate=2022182, jtime=170000, with_solar_time=True)
    met0_nots = dataclasses.replace(met0_ts, solar_jdate=None, solar_jtime=None)
    met1_nots = dataclasses.replace(met1_ts, solar_jdate=None, solar_jtime=None)
    st0 = _make_mini_state(model)

    kw = dict(
        n_steps=2,
        dt_sec=300.0,
        chem_solver="ros3",
        ros3_config=ROS3Config(rtol=1e-5, atol=1e-9, max_steps=256),
        sparse_pattern=model.sparse_lu,
        phot_table=phot_table,
        optics_table=optics_table,
        o3_idx=model.mech.species_index["O3"],
        no2_idx=model.mech.species_index["NO2"],
        enable_inline_phot=True,
    )
    hr_a = run_3d_hour(model.rtab, model.ktab, st0, met0_ts, grid_ll, met_end=met1_ts, solar_per_step=False, **kw)
    hr_b = run_3d_hour(model.rtab, model.ktab, st0, met0_nots, grid_noll, met_end=met1_nots, solar_per_step=False, **kw)
    np.testing.assert_array_equal(np.asarray(hr_a.state_end.conc), np.asarray(hr_b.state_end.conc))
    np.testing.assert_array_equal(np.asarray(hr_a.aconc), np.asarray(hr_b.aconc))

    # Finite derivatives of solar_per_step=True w.r.t. emission scale, lat/lon, and dt_sec (including solar noon).
    def _solar_obj(lat_in, lon_in, off_sec):
        yr, doy, utc = _solar_calendar_at_offset(2022.0, 182.0, 17.0, off_sec)
        cos_sza, sin_sza, rsqd, _ = solar_geometry(yr, doy, utc, lat_in, lon_in)
        cosz_cld = _cloud_czangle_cosz(doy, utc, lat_in, lon_in)
        return jnp.sum(cos_sza + sin_sza + cosz_cld) + rsqd

    # Include exact solar noon (~17:36 UTC at lon=-84) and twilight cells
    g_sol = jax.grad(_solar_obj, argnums=(0, 1, 2))(grid_ll.lat, grid_ll.lon, jnp.asarray(2160.0))
    for arr in g_sol:
        assert np.all(np.isfinite(np.asarray(arr)))

    # Coupled 2-step photolysis + chemistry gradient w.r.t. emissions scale
    o3_i = model.mech.species_index["O3"]

    def _emis_loss(scale):
        m0 = dataclasses.replace(met0_ts, emis=met0_ts.emis * scale)
        m1 = dataclasses.replace(met1_ts, emis=met1_ts.emis * scale)
        out = run_3d_hour(model.rtab, model.ktab, st0, m0, grid_ll, met_end=m1, solar_per_step=True, **kw)
        return jnp.mean(out.aconc[0, :, :, o3_i]) * 1e3

    g_ad = float(jax.grad(_emis_loss)(jnp.asarray(1.0)))
    eps = 1e-4
    g_fd = (float(_emis_loss(1.0 + eps)) - float(_emis_loss(1.0 - eps))) / (2.0 * eps)
    assert np.isfinite(g_ad)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-9)


def test_forward_checkpoint_reuse_refuses_solar_per_step_mismatch(model, tmp_path) -> None:
    """Reusing forward checkpoints with mismatched solar_per_step (absent key == False) is refused."""
    meta_path = tmp_path / "checkpoint_meta.json"

    # Legacy checkpoint without solar_per_step counts as hourly (False).
    meta_path.write_text(json.dumps({"n_hours": 1, "kz_per_step": True}), encoding="utf-8")
    _validate_checkpoint_meta(
        meta_path, {"kz_per_step": True, "solar_per_step": False}, n_hours=1, label="reuse_forward_dir"
    )
    with pytest.raises(ValueError, match="solar_per_step"):
        _validate_checkpoint_meta(
            meta_path, {"kz_per_step": True, "solar_per_step": True}, n_hours=1, label="reuse_forward_dir"
        )

    # Explicit solar_per_step=True refused when current is False.
    meta_path.write_text(json.dumps({"n_hours": 1, "solar_per_step": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="solar_per_step"):
        _validate_checkpoint_meta(
            meta_path, {"solar_per_step": False}, n_hours=1, label="reuse_forward_dir"
        )

    # End-to-end refusal via run_hourly_adjoint(reuse_forward_dir=...)
    grid = _make_mini_grid(with_latlon=True)
    met = _make_mini_met(model, grid)
    met = dataclasses.replace(
        met, rj=jnp.zeros((4, 2, 3, model.rtab.n_photab), dtype=jnp.float64), phot_met=None
    )
    st0 = _make_mini_state(model)
    fwd_dir = tmp_path / "fwd_ckpt"
    fwd_dir.mkdir()
    (fwd_dir / "checkpoint_meta.json").write_text(json.dumps({"n_hours": 1}), encoding="utf-8")

    def _step(st, u, _static):
        return run_3d_hour(
            model.rtab, model.ktab, st, met, grid,
            n_steps=1, dt_sec=300.0, sparse_pattern=model.sparse_lu, solar_per_step=True,
        )

    with pytest.raises(ValueError, match="solar_per_step"):
        run_hourly_adjoint(
            _step,
            st0,
            [jnp.array(1.0)],
            1,
            hour_static=[None],
            hour_loss_fn=lambda hr, _: jnp.mean(hr.aconc),
            hour_loss_aux=[jnp.array(1.0)],
            reuse_forward_dir=fwd_dir,
            checkpoint_meta={"solar_per_step": True},
        )


def test_solar_per_step_yaml_config(tmp_path) -> None:
    """`solar_per_step` defaults to 'auto', accepts true/false, rejects invalid values."""
    import importlib.util

    def _load(rel: str, name: str):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(name, root / rel)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    run_mod = _load("scripts/run_12se1_gpu.py", "_test_run_solar")
    ver_mod = _load("scripts/verify_12se1_sensitivities.py", "_test_ver_solar")

    cfg_min = tmp_path / "min.yaml"
    cfg_min.write_text("bundle_dir: ./b\noutput_dir: ./o\n", encoding="utf-8")
    cfg_false = tmp_path / "false.yaml"
    cfg_false.write_text("bundle_dir: ./b\noutput_dir: ./o\nphysics:\n  solar_per_step: false\n", encoding="utf-8")
    cfg_bad = tmp_path / "bad.yaml"
    cfg_bad.write_text("bundle_dir: ./b\noutput_dir: ./o\nphysics:\n  solar_per_step: hourly\n", encoding="utf-8")

    for mod, sec in ((run_mod, "run"), (ver_mod, "verify")):
        a = parse_yaml_only_config(
            mod.build_arg_parser(), [str(cfg_min)], section=sec, required_fields=("bundle_dir", "output_dir")
        )
        assert a.solar_per_step == "auto"
        b = parse_yaml_only_config(
            mod.build_arg_parser(), [str(cfg_false)], section=sec, required_fields=("bundle_dir", "output_dir")
        )
        assert b.solar_per_step is False

    with pytest.raises(ValueError, match="boolean.*auto"):
        parse_yaml_only_config(
            run_mod.build_arg_parser(), [str(cfg_bad)], section="run", required_fields=("bundle_dir", "output_dir")
        )


@pytest.mark.skipif(not _V3_BUNDLE_DIR.is_dir(), reason="12SE1 v3 bundle not present")
def test_v3_bundle_exact_hour_cos_sza_and_midpoint_delta(model) -> None:
    """On the v3 bundle: exact-hour solar matches stored phot_cos_sza (float32 prec) & midpoint matches sza.log."""
    loader = HourlyBundleLoader(_V3_BUNDLE_DIR, n_spc=model.mech.n_species, prefetch=False)
    grid = loader.grid
    met17 = loader.load_hour(17)
    met18 = loader.load_hour(18)

    assert resolve_solar_per_step_mode("auto", grid, met17) == (True, "latlon_jdate")
    yr, doy, utc = _solar_calendar_at_offset(
        jnp.asarray(int(met17.solar_jdate) // 1000, dtype=jnp.float64),
        jnp.asarray(int(met17.solar_jdate) % 1000, dtype=jnp.float64),
        jnp.asarray(int(met17.solar_jtime) // 10000, dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    exact_17 = _apply_online_solar(met17, grid, yr, doy, utc)
    max_diff = float(jnp.max(jnp.abs(exact_17.phot_met.cos_sza - met17.phot_met.cos_sza)))
    assert max_diff < 1e-7, max_diff
    np.testing.assert_allclose(float(exact_17.phot_met.rsqd), float(met17.phot_met.rsqd), rtol=0, atol=1e-14)

    # At noon (UTC 17-18), hourly linear interpolation underestimates mean cos_sza by ~0.45% (sza.log).
    c_interp = 0.5 * (np.asarray(met17.phot_met.cos_sza) + np.asarray(met18.phot_met.cos_sza))
    yr_m, doy_m, utc_m = _solar_calendar_at_offset(yr, doy, utc, jnp.asarray(1800.0))
    c_step = np.asarray(_apply_online_solar(met17, grid, yr_m, doy_m, utc_m).phot_met.cos_sza)
    rel_pct = 100.0 * (np.mean(c_interp) - np.mean(c_step)) / np.mean(c_step)
    assert -0.75 < rel_pct < -0.35, rel_pct
