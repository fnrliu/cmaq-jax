"""Tests for CMAQ-style new-start vs. restart workflows and day-by-day bundle chaining.

Covers:
1. IOAPI epoch/timestamp helpers and ``resolve_bundle_hour_timestamp``.
2. BEIS4 soil NO ``BEIS_SOILINP`` / ``BEIS_SOILOUT`` round-trips (``.npz`` and IOAPI NetCDF).
3. STAGE NH3 bidirectional ``MEDIA_CONC`` restart loading (NetCDF and ``.npz``) and daily
   fertilization increment behavior on cold start vs. restart.
4. IOAPI ``CCTM_CGRID`` + ``CCTM_MEDIA_CONC`` export (``scripts/export_netcdf.py --cgrid``)
   and round-trip loading via ``load_cmaq_cgrid_state``.
5. ``scripts/preprocess_cmaq.py --cgrid`` (restart without ``ICON``) and ``init_state.npz`` metadata.
6. ``scripts/run_12se1_gpu.py`` cross-bundle timestamp-verified chaining (including midnight
   ABFLUX fertilization activation) and direct runtime ``--resume-from CCTM_CGRID.nc``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.aero_data import AeroState, N_MODE
from cmaq_jax.beis4 import (
    MXRHRS,
    epoch_sec_to_ioapi,
    init_soil_no_state,
    ioapi_to_epoch_sec,
)
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import Grid3D, HourlyStepOutput, Met3D, StageAeroDepMet2D, State3D
from cmaq_jax.hadv import HadvBcon
from cmaq_jax.io_cmaq import (
    _load_epic_abflux_daily,
    _read_beis_soilinp,
    load_cmaq_cgrid_state,
    load_init_state_bundle,
    load_init_state_metadata,
    load_media_conc,
    resolve_bundle_hour_timestamp,
    save_beis_soilout_npz,
    save_grid_bundle,
    save_hourly_met_bundle,
    save_init_state_bundle,
    write_beis_soilout_netcdf,
)
from cmaq_jax.stage import AbfluxState, BELD4_E2C_NAMES, N_STAGE_LU, StageBidiMet2D, apply_daily_abflux_fert

# These synthetic fixtures have no EPIC (E2C_*) or WBDUST vegetation inputs, so they pin the
# pre-EPA-default physics explicitly; the EPA defaults are checked in test_config.py.
LEGACY_PRE_PHYSICS = {"depv_scheme": "m3dry", "online_aero_depv": False, "abflux": False, "wbdust": False}

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_epoch_ioapi_and_bundle_hour_timestamp_resolution() -> None:
    """``epoch_sec_to_ioapi`` inverts ``ioapi_to_epoch_sec`` and resolves cross-midnight bundle hours."""
    assert epoch_sec_to_ioapi(0) == (0, 0)
    for jd, jt in [(2022182, 0), (2022182, 150000), (2022365, 230000), (2024060, 123045)]:
        sec = ioapi_to_epoch_sec(jd, jt)
        assert epoch_sec_to_ioapi(sec) == (jd, jt)

    # 24:00:00 canonicalizes into next day 00:00:00
    assert epoch_sec_to_ioapi(ioapi_to_epoch_sec(2022182, 240000)) == (2022183, 0)

    grid_meta = {
        "sdate": 2022182,
        "stime": 0,
        "tstep": 10000,
        "hour_jdate": np.array([2022182] * 24, dtype=np.int32),
        "hour_jtime": np.array([h * 10000 for h in range(24)], dtype=np.int32),
    }
    assert resolve_bundle_hour_timestamp(grid_meta, 0) == (2022182, 0)
    assert resolve_bundle_hour_timestamp(grid_meta, 23) == (2022182, 230000)
    # Extrapolation past end of 24-element array yields Day 2 00:00:00
    assert resolve_bundle_hour_timestamp(grid_meta, 24) == (2022183, 0)

    # Fallback when only sdate/stime/tstep exist
    assert resolve_bundle_hour_timestamp({"sdate": 2022182, "stime": 220000, "tstep": 10000}, 3) == (
        2022183,
        10000,
    )
    assert resolve_bundle_hour_timestamp({}, 0) is None


def test_beis_soilout_npz_and_netcdf_roundtrip(tmp_path: Path) -> None:
    """``save_beis_soilout_npz`` and ``write_beis_soilout_netcdf`` round-trip via ``_read_beis_soilinp``."""
    ny, nx = 3, 4
    rng = np.random.default_rng(7)
    rain = rng.uniform(0.0, 1.2, size=(MXRHRS, ny, nx)).astype(np.float64)
    ptype = np.array([[0, 1, 2, 3], [2, 0, 1, 0], [3, 1, 0, 2]], dtype=np.int32)
    t_pulse = ioapi_to_epoch_sec(2022182, 140000)
    pulse_sec = np.where(ptype > 0, t_pulse, 0).astype(np.int64)

    soil0 = init_soil_no_state(
        (ny, nx),
        new_start=False,
        start_hour=0,
        rainfall_24h=rain,
        ptype=ptype,
        pulse_sec=pulse_sec,
    )

    # 1) NPZ round-trip (exact float64)
    npz_p = save_beis_soilout_npz(
        tmp_path / "beis_soilout.npz",
        soil0,
        metadata={"restart_timestamp": [2022183, 0]},
    )
    loaded_npz = _read_beis_soilinp(npz_p, ny=ny, nx=nx, start_hour=0)
    np.testing.assert_allclose(np.asarray(loaded_npz.rainfall_24h), rain, rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(np.asarray(loaded_npz.ptype), ptype)
    np.testing.assert_array_equal(np.asarray(loaded_npz.pulse_sec), pulse_sec)
    assert loaded_npz.new_start is False
    assert loaded_npz.hours_recorded == MXRHRS

    # 2) IOAPI NetCDF round-trip (float32 rainfall, exact integer PTYPE/PULSEDATE/PULSETIME)
    nc_p = write_beis_soilout_netcdf(
        tmp_path / "BEIS_SOILOUT_20220701.nc",
        soil0,
        crs_meta={"gdtyp": 2, "xcell": 12000.0, "ycell": 12000.0, "gdnam": "TEST_12KM"},
        jdate=2022183,
        jtime=0,
    )
    loaded_nc = _read_beis_soilinp(nc_p, ny=ny, nx=nx, start_hour=0)
    np.testing.assert_allclose(np.asarray(loaded_nc.rainfall_24h), rain, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(loaded_nc.ptype), ptype)
    np.testing.assert_array_equal(np.asarray(loaded_nc.pulse_sec), pulse_sec)
    assert loaded_nc.new_start is False


def test_cgrid_and_media_conc_export_roundtrip_full_cb6r5(tmp_path: Path) -> None:
    """``export_netcdf.py --cgrid --media-conc-out`` writes valid IOAPI NetCDFs that round-trip via ``load_cmaq_cgrid_state``."""
    export_mod = _load_script_module("scripts/export_netcdf.py", "export_netcdf_cgrid_test")

    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    amap = build_aero_mech_map(model.mech, mech_name="cb6r5_ae7_aq")
    atab = amap.aero_table
    nz, ny, nx = 2, 3, 4
    rng = np.random.default_rng(123)

    conc = rng.uniform(1.0e-5, 5.0e-2, size=(nz, ny, nx, model.mech.n_species)).astype(np.float64)
    present = np.asarray(atab.mode_present, dtype=bool)
    aero_mass = np.where(
        present[None, None, None, :, :],
        rng.uniform(1.0e-3, 5.0, size=(nz, ny, nx, atab.n_aerospc, N_MODE)),
        0.0,
    ).astype(np.float64)
    aero_num = rng.uniform(1.0e6, 1.0e9, size=(nz, ny, nx, N_MODE)).astype(np.float64)
    aero_srf = rng.uniform(1.0e-6, 1.0e-4, size=(nz, ny, nx, N_MODE)).astype(np.float64)
    nr_conc = rng.uniform(1.0e-5, 1.0e-2, size=(nz, ny, nx, amap.n_nr)).astype(np.float64)
    g1 = rng.uniform(50.0, 2000.0, size=(ny, nx)).astype(np.float64)
    g2 = rng.uniform(25.0, 1200.0, size=(ny, nx)).astype(np.float64)

    state_orig = State3D.from_conc(
        jnp.asarray(conc),
        aero=AeroState(mass=jnp.asarray(aero_mass), num=jnp.asarray(aero_num), srf=jnp.asarray(aero_srf)),
        nr_conc=jnp.asarray(nr_conc),
    )
    state_orig = state_orig.__class__(
        **{
            **{f: getattr(state_orig, f) for f in state_orig.__dataclass_fields__},
            "abflux_state": AbfluxState.from_gammas(jnp.asarray(g1), jnp.asarray(g2)),
        }
    )

    bundle_dir = tmp_path / "bundle"
    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.linspace(1.0, 0.8, nz + 1, dtype=jnp.float64),
    )
    save_grid_bundle(
        bundle_dir / "grid.npz",
        grid,
        mech_name="cb6r5_ae7_aq",
        crs_meta={
            "gdtyp": 2,
            "p_alp": 33.0,
            "p_bet": 45.0,
            "p_gam": -97.0,
            "xcent": -97.0,
            "ycent": 40.0,
            "xorig": 0.0,
            "yorig": 0.0,
            "xcell": 12000.0,
            "ycell": 12000.0,
            "vgtyp": 7,
            "vgtop": 5000.0,
            "gdnam": "TEST_12KM",
            "sdate": 2022182,
            "stime": 0,
            "tstep": 10000,
            "n_hours": 24,
        },
        species_names=model.mech.species,
        nr_names=amap.nr_names,
        aero_species_names=atab.species,
    )

    restart_npz = tmp_path / "fwd" / "restart_hour_0024.npz"
    save_init_state_bundle(
        restart_npz,
        state_orig,
        dtype=np.float64,
        metadata={
            "restart_hour": 24,
            "restart_timestamp": [2022183, 0],
            "mech": "cb6r5_ae7_aq",
            "grid_shape": [nz, ny, nx],
        },
    )

    cgrid_nc = tmp_path / "CCTM_CGRID_20220701.nc"
    media_nc = tmp_path / "CCTM_MEDIA_CONC_20220701.nc"
    res = export_mod.main(
        [
            "--input",
            str(restart_npz),
            "--bundle-dir",
            str(bundle_dir),
            "--output",
            str(cgrid_nc),
            "--cgrid",
            "--media-conc-out",
            str(media_nc),
            "--float64",
        ]
    )
    assert res["mode"] == "cgrid"
    assert res["timestamp"] == [2022183, 0]
    assert cgrid_nc.is_file()
    assert media_nc.is_file()

    # Check IOAPI attributes in exported CGRID
    with netCDF4.Dataset(cgrid_nc, "r") as ds:
        assert int(ds.SDATE) == 2022183
        assert int(ds.STIME) == 0
        assert int(ds.NLAYS) == nz and int(ds.NROWS) == ny and int(ds.NCOLS) == nx
        assert "O3" in ds.variables
        assert "ASO4J" in ds.variables
        assert "NUMACC" in ds.variables
        assert "SRFACC" in ds.variables
        assert "NH3" in ds.variables

    # Round-trip load via load_cmaq_cgrid_state + media_conc_path
    loaded_state, loaded_meta = load_cmaq_cgrid_state(
        cgrid_nc,
        model.mech.species,
        aero_table=atab,
        nr_names=amap.nr_names,
        spatial_shape=(nz, ny, nx),
        target_ts=(2022183, 0),
        media_conc_path=media_nc,
    )
    assert loaded_meta["restart_timestamp"] == [2022183, 0]
    # Pure gas species match conc bit-for-bit; heterogeneous species overlapping modal aerosol
    # names (e.g. ASO4J, ANO3J, ACLJ) carry authoritative modal aero_mass values in CCTM_CGRID.
    modal_names = {
        atab.modal_name(i, m)
        for i in range(atab.n_aerospc)
        for m in range(N_MODE)
        if present[i, m]
    }
    pure_gas_idx = [i for i, s in enumerate(model.mech.species) if s not in modal_names]
    np.testing.assert_allclose(
        np.asarray(loaded_state.conc)[..., pure_gas_idx],
        conc[..., pure_gas_idx],
        rtol=0.0,
        atol=0.0,
    )
    assert loaded_state.aero is not None
    np.testing.assert_allclose(np.asarray(loaded_state.aero.mass), aero_mass, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(loaded_state.aero.num), aero_num, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(loaded_state.aero.srf), aero_srf, rtol=0.0, atol=0.0)
    assert loaded_state.nr_conc is not None
    np.testing.assert_allclose(np.asarray(loaded_state.nr_conc), nr_conc, rtol=0.0, atol=0.0)
    assert loaded_state.abflux_state is not None
    np.testing.assert_allclose(np.asarray(loaded_state.abflux_state.gamma1), g1, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(loaded_state.abflux_state.gamma2), g2, rtol=0.0, atol=0.0)

    # load_media_conc also reads directly from restart_hour_*.npz
    g1_npz, g2_npz = load_media_conc(restart_npz, ny=ny, nx=nx)
    np.testing.assert_allclose(g1_npz, g1, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(g2_npz, g2, rtol=0.0, atol=0.0)


def _write_cfg(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_preprocess_cmaq_with_cgrid_without_icon_and_mutual_exclusivity(tmp_path: Path) -> None:
    """YAML ``restart:`` supports ``cgrid``/``cmaq_restart_dir``/``continue_from``, ignores stray CGRID on new start, and rejects conflicting keys."""
    prep_mod = _load_script_module("scripts/preprocess_cmaq.py", "preprocess_cmaq_cgrid_test")
    meta_test_mod = _load_script_module(
        "tests/test_preprocess_cmaq_and_metadata.py",
        "meta_test_helper_for_cgrid",
    )

    raw_root = tmp_path / "raw_restart"
    meta_test_mod._build_synthetic_domain(raw_root, domain="12SE1_TEST", mcip_subdir="mcip", flat=True)
    icon_orig = next(raw_root.glob("ICON*.nc*"))
    cgrid_dir = tmp_path / "epa_prev_out"
    cgrid_dir.mkdir()
    cgrid_path = cgrid_dir / "CCTM_CGRID_20220630.nc"
    with netCDF4.Dataset(icon_orig, "r") as src, netCDF4.Dataset(cgrid_path, "w") as dst:
        for dname, dim in src.dimensions.items():
            dst.createDimension(dname, len(dim))
        for attr in src.ncattrs():
            setattr(dst, attr, getattr(src, attr))
        for vname, var in src.variables.items():
            dv = dst.createVariable(vname, var.datatype, var.dimensions)
            for a in var.ncattrs():
                setattr(dv, a, getattr(var, a))
            if vname == "O3":
                dv[:] = 0.0777
            elif vname == "TFLAG":
                arr = np.array(var[:])
                arr[0, :, 0] = 2022182
                arr[0, :, 1] = 160000
                dv[:] = arr
            else:
                dv[:] = var[:]

    # 1) Stray CGRID placed right inside raw_root is IGNORED on a new start (uses ICON!)
    stray_cgrid = raw_root / "CCTM_CGRID_20220630.nc"
    stray_cgrid.write_bytes(cgrid_path.read_bytes())
    out_new = tmp_path / "bundle_new_start"
    prep_mod.main(
        [
            str(
                _write_cfg(
                    tmp_path / "prep_new.json",
                    {
                        **LEGACY_PRE_PHYSICS,
                        "input_dir": str(raw_root),
                        "output_dir": str(out_new),
                        "restart": {"new_start": True},
                        "disable_beis4": True,
                        "disable_pt3d": True,
                        "disable_ssemis": True,
                        "disable_ltng": True,
                        "disable_cldproc": True,
                    },
                )
            )
        ]
    )
    meta_new = load_init_state_metadata(out_new / "init_state.npz")
    assert meta_new["new_start"] is True
    assert meta_new["init_source"] == "icon"
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    o3_idx = model.mech.species.index("O3")
    st_new, _ = load_init_state_bundle(out_new / "init_state.npz")
    assert not np.allclose(np.asarray(st_new.conc[..., o3_idx]), 0.0777)

    # 2) Passing BOTH icon and cgrid is strictly rejected
    with pytest.raises(ValueError, match="mutually exclusive"):
        prep_mod.main(
            [
                str(
                    _write_cfg(
                        tmp_path / "prep_both.json",
                        {
                            **LEGACY_PRE_PHYSICS,
                            "input_dir": str(raw_root),
                            "output_dir": str(tmp_path / "bad_both"),
                            "restart": {"icon": str(icon_orig), "cgrid": str(cgrid_path)},
                            "disable_beis4": True,
                        },
                    )
                )
            ]
        )

    # 3) new_start=true with cgrid is strictly rejected; new_start=false with no restart source is rejected
    with pytest.raises(ValueError, match="new_start=true"):
        prep_mod.main(
            [
                str(
                    _write_cfg(
                        tmp_path / "prep_bad_ns_t.json",
                        {
                            **LEGACY_PRE_PHYSICS,
                            "input_dir": str(raw_root),
                            "output_dir": str(tmp_path / "bad_ns_t"),
                            "restart": {"new_start": True, "cgrid": str(cgrid_path)},
                            "disable_beis4": True,
                        },
                    )
                )
            ]
        )
    with pytest.raises(ValueError, match="new_start=false"):
        prep_mod.main(
            [
                str(
                    _write_cfg(
                        tmp_path / "prep_bad_ns_f.json",
                        {
                            **LEGACY_PRE_PHYSICS,
                            "input_dir": str(raw_root),
                            "output_dir": str(tmp_path / "bad_ns_f"),
                            "restart": {"new_start": False},
                            "disable_beis4": True,
                        },
                    )
                )
            ]
        )

    # 4) Remove ICON completely: restart via explicit cgrid AND via cmaq_restart_dir both succeed!
    icon_orig.unlink()
    stray_cgrid.unlink()

    out_cgrid = tmp_path / "bundle_from_cgrid"
    prep_mod.main(
        [
            str(
                _write_cfg(
                    tmp_path / "prep_cgrid.json",
                    {
                        **LEGACY_PRE_PHYSICS,
                        "input_dir": str(raw_root),
                        "output_dir": str(out_cgrid),
                        "restart": {"new_start": False, "cgrid": str(cgrid_path)},
                        "disable_beis4": True,
                        "disable_pt3d": True,
                        "disable_ssemis": True,
                        "disable_ltng": True,
                        "disable_cldproc": True,
                    },
                )
            )
        ]
    )
    init_meta = load_init_state_metadata(out_cgrid / "init_state.npz")
    assert init_meta["new_start"] is False
    assert init_meta["init_source"] == "cgrid"
    assert init_meta["restart_timestamp"] == [2022182, 160000]
    st0, _ = load_init_state_bundle(out_cgrid / "init_state.npz")
    np.testing.assert_allclose(np.asarray(st0.conc[..., o3_idx]), 0.0777, rtol=1e-5)

    out_cmaq_dir = tmp_path / "bundle_from_cmaq_restart_dir"
    prep_mod.main(
        [
            str(
                _write_cfg(
                    tmp_path / "prep_cmaq_dir.json",
                    {
                        **LEGACY_PRE_PHYSICS,
                        "input_dir": str(raw_root),
                        "output_dir": str(out_cmaq_dir),
                        "restart": {"cmaq_restart_dir": str(cgrid_dir)},
                        "disable_beis4": True,
                        "disable_pt3d": True,
                        "disable_ssemis": True,
                        "disable_ltng": True,
                        "disable_cldproc": True,
                    },
                )
            )
        ]
    )
    st_dir, _ = load_init_state_bundle(out_cmaq_dir / "init_state.npz")
    np.testing.assert_allclose(np.asarray(st_dir.conc[..., o3_idx]), 0.0777, rtol=1e-5)

    # 5) continue_from a prior CMAQ-JAX run dir loads restart_hour_*.npz directly into init_state.npz
    prev_run_dir = tmp_path / "prev_jax_run"
    prev_run_dir.mkdir()
    st_prev = st0.__class__(
        **{
            **{f: getattr(st0, f) for f in st0.__dataclass_fields__},
            "conc": st0.conc.at[..., o3_idx].set(0.09123),
        }
    )
    save_init_state_bundle(
        prev_run_dir / "restart_hour_0024.npz",
        st_prev,
        dtype=np.float64,
        metadata={"restart_hour": 24, "restart_timestamp": [2022182, 160000]},
    )
    out_cont = tmp_path / "bundle_continue_from"
    prep_mod.main(
        [
            str(
                _write_cfg(
                    tmp_path / "prep_cont.json",
                    {
                        **LEGACY_PRE_PHYSICS,
                        "input_dir": str(raw_root),
                        "output_dir": str(out_cont),
                        "restart": {"continue_from": str(prev_run_dir)},
                        "disable_beis4": True,
                        "disable_pt3d": True,
                        "disable_ssemis": True,
                        "disable_ltng": True,
                        "disable_cldproc": True,
                    },
                )
            )
        ]
    )
    cont_meta = load_init_state_metadata(out_cont / "init_state.npz")
    assert cont_meta["new_start"] is False
    assert cont_meta["init_source"] == "continue_from"
    st_cont, _ = load_init_state_bundle(out_cont / "init_state.npz")
    np.testing.assert_allclose(np.asarray(st_cont.conc[..., o3_idx]), 0.09123, rtol=1e-12)


def test_runner_cross_bundle_chaining_and_direct_cgrid_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Runner supports timestamp-verified cross-bundle chaining, midnight ABFLUX fert, and direct CGRID ``--resume-from``."""
    runner_mod = _load_script_module("scripts/run_12se1_gpu.py", "runner_chaining_test")
    export_mod = _load_script_module("scripts/export_netcdf.py", "export_chaining_test")

    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    amap = build_aero_mech_map(model.mech, mech_name="cb6r5_ae7_aq")
    nz, ny, nx = 2, 2, 2
    n_spc = model.mech.n_species
    n_phot = len(model.mech.photab)
    o3_idx = model.mech.species.index("O3")

    def _make_mini_bundle(
        name: str,
        *,
        sdate: int,
        stime: int,
        o3_init: float,
        with_abflux: bool = False,
        delta_g1: float = 100.0,
    ) -> Path:
        bdir = tmp_path / name
        (bdir / "hourly").mkdir(parents=True)
        grid = Grid3D(
            dx1=12000.0,
            dx2=12000.0,
            x3face=jnp.linspace(1.0, 0.0, nz + 1, dtype=jnp.float64),
            msfd2=jnp.ones((ny, nx), dtype=jnp.float64),
        )
        conc = np.full((nz, ny, nx, n_spc), 1.0e-3, dtype=np.float64)
        conc[..., o3_idx] = o3_init
        atab = amap.aero_table
        aero_init = (
            AeroState(
                mass=jnp.full((nz, ny, nx, atab.n_aerospc, N_MODE), 0.1, dtype=jnp.float64),
                num=jnp.full((nz, ny, nx, N_MODE), 1.0e8, dtype=jnp.float64),
                srf=jnp.full((nz, ny, nx, N_MODE), 1.0e-5, dtype=jnp.float64),
            )
            if with_abflux
            else None
        )
        st0 = State3D.from_conc(
            jnp.asarray(conc),
            aero=aero_init,
            nr_conc=jnp.full((nz, ny, nx, amap.n_nr), 1.0e-3, dtype=jnp.float64)
            if with_abflux
            else None,
        )
        if with_abflux:
            st0 = st0.__class__(
                **{
                    **{f: getattr(st0, f) for f in st0.__dataclass_fields__},
                    "abflux_state": AbfluxState.from_gammas(
                        jnp.full((ny, nx), 700.0, dtype=jnp.float64),
                        jnp.full((ny, nx), 650.0, dtype=jnp.float64),
                    ),
                }
            )
        bcon = HadvBcon(
            west=jnp.zeros((nz, ny, n_spc), dtype=jnp.float64),
            east=jnp.zeros((nz, ny, n_spc), dtype=jnp.float64),
            south=jnp.zeros((nz, nx, n_spc), dtype=jnp.float64),
            north=jnp.zeros((nz, nx, n_spc), dtype=jnp.float64),
            rhoj_west=jnp.ones((nz, ny), dtype=jnp.float64),
            rhoj_east=jnp.ones((nz, ny), dtype=jnp.float64),
            rhoj_south=jnp.ones((nz, nx), dtype=jnp.float64),
            rhoj_north=jnp.ones((nz, nx), dtype=jnp.float64),
        )
        stage_aero = None
        stage_bidi = None
        if with_abflux:
            ones2 = jnp.ones((ny, nx), dtype=jnp.float64)
            zeros2 = jnp.zeros((ny, nx), dtype=jnp.float64)
            lu11 = np.zeros((ny, nx, N_STAGE_LU), dtype=np.float64)
            lu11[..., 4] = 1.0
            stage_aero = StageAeroDepMet2D(
                temp2=ones2 * 295.0,
                tempg=ones2 * 295.0,
                prsfc=ones2 * 101325.0,
                ustar=ones2 * 0.3,
                ra=ones2 * 50.0,
                lai=ones2 * 2.0,
                veg=ones2 * 0.5,
                z0=ones2 * 0.1,
                soim1=ones2 * 0.2,
                wfc=ones2 * 0.35,
                soit2=ones2 * 293.0,
                seaice=zeros2,
                stage_lufrac=jnp.asarray(lu11),
            )
            stage_bidi = StageBidiMet2D(
                rs=ones2 * 100.0,
                rgrnd=ones2 * 200.0,
                lwmask=ones2,
                soit1=ones2 * 295.0,
                soim2=ones2 * 0.25,
                wsat=ones2 * 0.45,
                wwlt=ones2 * 0.10,
                wres=ones2 * 0.05,
                bslp=ones2 * 5.0,
                snocov=zeros2,
                q2=ones2 * 0.01,
                qss_grnd=ones2 * 0.015,
                mhp1=ones2 * 1e-6,
                mhp2=ones2 * 1e-6,
                bds1=ones2 * 1.4,
                bds2=ones2 * 1.4,
                knit1=ones2 * 0.05,
                knit2=ones2 * 0.05,
                frac_ag=ones2 * 0.5,
                frac_ir=zeros2,
                c_gam=jnp.asarray(1000.0, dtype=jnp.float64),
                delta_gamma1_day=jnp.full((ny, nx), delta_g1, dtype=jnp.float64),
                delta_gamma2_day=jnp.full((ny, nx), 50.0, dtype=jnp.float64),
                apply_daily_fert=jnp.asarray(False, dtype=jnp.bool_),
            )
        met = Met3D(
            rhoj=jnp.ones((nz, ny, nx), dtype=jnp.float64),
            u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
            v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
            bcon=bcon,
            zf=jnp.linspace(1000.0, 2000.0, nz, dtype=jnp.float64)[:, None, None]
            * jnp.ones((1, ny, nx), dtype=jnp.float64),
            zh=jnp.linspace(500.0, 1500.0, nz, dtype=jnp.float64)[:, None, None]
            * jnp.ones((1, ny, nx), dtype=jnp.float64),
            kz=jnp.zeros((nz - 1, ny, nx), dtype=jnp.float64),
            pbl=jnp.full((ny, nx), 1000.0, dtype=jnp.float64),
            hol=jnp.full((ny, nx), -5.0, dtype=jnp.float64),
            convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
            lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
            temp=jnp.full((nz, ny, nx), 298.15, dtype=jnp.float64),
            pres=jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64),
            h2o=jnp.full((nz, ny, nx), 1.5e4, dtype=jnp.float64),
            rj=jnp.zeros((nz, ny, nx, n_phot), dtype=jnp.float64),
            het=jnp.zeros((nz, ny, nx, 2), dtype=jnp.float64),
            seawater=jnp.zeros((ny, nx), dtype=jnp.float64),
            lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
            vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
            emis=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
            airdens=jnp.full((nz, ny, nx), 1.18, dtype=jnp.float64),
            stage_aero_met=stage_aero,
            stage_bidi_met=stage_bidi,
        )
        t0_sec = ioapi_to_epoch_sec(sdate, stime)
        ts0 = epoch_sec_to_ioapi(t0_sec)
        ts1 = epoch_sec_to_ioapi(t0_sec + 3600)
        save_grid_bundle(
            bdir / "grid.npz",
            grid,
            mech_name="cb6r5_ae7_aq",
            crs_meta={
                "sdate": ts0[0],
                "stime": ts0[1],
                "tstep": 10000,
                "n_hours": 2,
                "hour_jdate": np.array([ts0[0], ts1[0]], dtype=np.int32),
                "hour_jtime": np.array([ts0[1], ts1[1]], dtype=np.int32),
            },
            species_names=model.mech.species,
            nr_names=amap.nr_names,
        )
        save_init_state_bundle(bdir / "init_state.npz", st0, dtype=np.float64)
        save_hourly_met_bundle(bdir / "hourly" / "hour_0000.npz", met)
        save_hourly_met_bundle(bdir / "hourly" / "hour_0001.npz", met)
        return bdir

    # Bundle Day 1 ends at 2022183 00:00:00 (after 1h from 2022182 23:00:00)
    b_day1 = _make_mini_bundle("bundle_d1", sdate=2022182, stime=230000, o3_init=0.050, with_abflux=True)
    # Bundle Day 2 starts at 2022183 00:00:00 (different bundle_fingerprint!)
    b_day2 = _make_mini_bundle("bundle_d2", sdate=2022183, stime=0, o3_init=0.010, with_abflux=True, delta_g1=120.0)
    # Bundle Day 3 starts at 2022184 00:00:00 (timestamp mismatch vs Day 1 restart!)
    b_day3 = _make_mini_bundle("bundle_d3", sdate=2022184, stime=0, o3_init=0.010, with_abflux=False)

    # Stub run_3d_hour that increments O3 by +0.01 and applies apply_daily_abflux_fert when present
    def _stub_run_3d_hour(_rtab, _ktab, state_in, met_s, _grid, **_kwargs):
        st = state_in
        if st.abflux_state is not None and met_s.stage_bidi_met is not None:
            st = st.__class__(
                **{
                    **{f: getattr(st, f) for f in st.__dataclass_fields__},
                    "abflux_state": apply_daily_abflux_fert(st.abflux_state, met_s.stage_bidi_met),
                }
            )
        new_conc = st.conc.at[..., o3_idx].add(0.01)
        st_out = st.__class__(
            **{
                **{f: getattr(st, f) for f in st.__dataclass_fields__},
                "conc": new_conc,
            }
        )
        return HourlyStepOutput(
            state_end=st_out,
            aconc=new_conc,
            nr_aconc=st_out.nr_conc,
            aero_aconc=st_out.aero,
            ddep_hour=st_out.ddep,
            nr_ddep_hour=st_out.nr_ddep,
            aero_ddep_hour=st_out.aero_ddep,
        )

    monkeypatch.setattr(runner_mod, "run_3d_hour", _stub_run_3d_hour)

    # Step 1: Run Day 1 (hour 0 = 2022182 23Z -> restart_hour_0001.npz at 2022183 00Z)
    out_d1 = tmp_path / "out_d1"
    runner_mod.main(
        [
            str(
                _write_cfg(
                    tmp_path / "run_d1.json",
                    {
                        "bundle_dir": str(b_day1),
                        "output_dir": str(out_d1),
                        "mode": "forward",
                        "hours": 1,
                        "no_prefetch": True,
                    },
                )
            )
        ]
    )
    ckpt_d1 = out_d1 / "restart_hour_0001.npz"
    meta_d1 = load_init_state_metadata(ckpt_d1)
    assert meta_d1["restart_timestamp"] == [2022183, 0]
    st_d1, _ = load_init_state_bundle(ckpt_d1)
    np.testing.assert_allclose(np.asarray(st_d1.conc[..., o3_idx]), 0.060, rtol=1e-12)
    assert st_d1.abflux_state is not None
    np.testing.assert_allclose(np.asarray(st_d1.abflux_state.gamma1), 700.0, rtol=1e-12)

    # Step 2: Chain into Day 2 bundle passing the DIRECTORY `out_d1` with `start_hour` omitted (auto-inferred!)
    out_d2 = tmp_path / "out_d2"
    capsys.readouterr()
    runner_mod.main(
        [
            str(
                _write_cfg(
                    tmp_path / "run_d2.json",
                    {
                        "bundle_dir": str(b_day2),
                        "output_dir": str(out_d2),
                        "mode": "forward",
                        "hours": 1,
                        "restart": {"resume_from": str(out_d1)},
                        "no_prefetch": True,
                    },
                )
            )
        ]
    )
    txt_d2 = capsys.readouterr().out
    assert "Cross-bundle restart verified by UTC timestamp (2022183 000000)" in txt_d2
    assert "Config       :" in txt_d2
    assert f"Bundle dir   : {b_day2}" in txt_d2
    assert f"Output dir   : {out_d2}" in txt_d2
    assert "Init state   : resume_from=" in txt_d2
    assert "cold compile+h0=" in txt_d2
    assert "Summary      :" in txt_d2
    sum_d2 = json.loads((out_d2 / "run_summary.json").read_text(encoding="utf-8"))
    assert sum_d2["bundle_dir"] == str(b_day2)
    assert sum_d2["output_dir"] == str(out_d2)
    assert sum_d2["init_state_source"] == str(ckpt_d1)
    assert sum_d2["config_file"] == str(tmp_path / "run_d2.json")

    st_d2, _ = load_init_state_bundle(out_d2 / "restart_hour_0001.npz")
    # O3 continued from Day 1 (0.060 + 0.010 = 0.070), NOT Day 2's ICON (0.010)!
    np.testing.assert_allclose(np.asarray(st_d2.conc[..., o3_idx]), 0.070, rtol=1e-12)
    # Midnight cross-bundle restart automatically applied Day 2's ABFLUX daily fert (700 + 120 = 820)!
    assert st_d2.abflux_state is not None
    np.testing.assert_allclose(np.asarray(st_d2.abflux_state.gamma1), 820.0, rtol=1e-12)

    # Step 3: Wrong-day bundle (Day 3) rejects Day 1 restart by timestamp mismatch
    with pytest.raises(ValueError, match="restart_timestamp"):
        runner_mod.main(
            [
                str(
                    _write_cfg(
                        tmp_path / "run_d3_bad.json",
                        {
                            "bundle_dir": str(b_day3),
                            "output_dir": str(tmp_path / "out_d3_bad"),
                            "mode": "forward",
                            "start_hour": 0,
                            "hours": 1,
                            "restart": {"resume_from": str(ckpt_d1)},
                            "disable_aero": True,
                            "no_prefetch": True,
                        },
                    )
                )
            ]
        )

    # Step 4: Export Day 1 restart to IOAPI CCTM_CGRID + CCTM_MEDIA_CONC and resume Day 2 directly from NetCDF!
    cgrid_d1 = tmp_path / "CCTM_CGRID_d1.nc"
    media_d1 = tmp_path / "CCTM_MEDIA_CONC_d1.nc"
    export_mod.main(
        [
            "--input", str(ckpt_d1),
            "--bundle-dir", str(b_day1),
            "--output", str(cgrid_d1),
            "--cgrid",
            "--media-conc-out", str(media_d1),
            "--float64",
        ]
    )

    out_d2_nc = tmp_path / "out_d2_from_cgrid"
    runner_mod.main(
        [
            str(
                _write_cfg(
                    tmp_path / "run_d2_nc.json",
                    {
                        "bundle_dir": str(b_day2),
                        "output_dir": str(out_d2_nc),
                        "mode": "forward",
                        "hours": 1,
                        "restart": {"resume_from": str(cgrid_d1), "media_conc": str(media_d1)},
                        "no_prefetch": True,
                    },
                )
            )
        ]
    )
    st_d2_nc, _ = load_init_state_bundle(out_d2_nc / "restart_hour_0001.npz")
    np.testing.assert_allclose(np.asarray(st_d2_nc.conc[..., o3_idx]), 0.070, rtol=1e-12)
    assert st_d2_nc.abflux_state is not None
    np.testing.assert_allclose(np.asarray(st_d2_nc.abflux_state.gamma1), 820.0, rtol=1e-12)

    # Direct CGRID resume into wrong-day bundle also fails timestamp validation
    with pytest.raises(ValueError, match="CGRID timestamp mismatch"):
        runner_mod.main(
            [
                str(
                    _write_cfg(
                        tmp_path / "run_d3_bad_nc.json",
                        {
                            "bundle_dir": str(b_day3),
                            "output_dir": str(tmp_path / "out_d3_bad_nc"),
                            "mode": "forward",
                            "start_hour": 0,
                            "hours": 1,
                            "restart": {"resume_from": str(cgrid_d1)},
                            "disable_aero": True,
                            "no_prefetch": True,
                        },
                    )
                )
            ]
        )


def test_epic_abflux_daily_cold_start_vs_media_conc_restart(tmp_path: Path) -> None:
    """``_load_epic_abflux_daily`` preserves ``medc_avail=True`` deltas on cold start and loads ``MEDIA_CONC`` on restart."""
    ny, nx = 2, 2
    n_cats = len(BELD4_E2C_NAMES)

    lu_p = tmp_path / "e2c_lu.nc"
    with netCDF4.Dataset(lu_p, "w") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for i, cname in enumerate(BELD4_E2C_NAMES):
            v = ds.createVariable(cname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = 50.0 if i == 0 else 0.0

    soil_p = tmp_path / "e2c_soil.nc"
    with netCDF4.Dataset(soil_p, "w") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", n_cats)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        ds.createVariable("L1_PH", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 6.5
        ds.createVariable("L2_PH", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 6.8

    chem_p = tmp_path / "e2c_chem_d2.nc"
    with netCDF4.Dataset(chem_p, "w") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", n_cats)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        ds.SDATE = 2022183
        for vname, val in (
            ("L1_NH3", 10.0),
            ("L2_NH3", 20.0),
            ("L1_NITR", 1.0),
            ("L2_NITR", 1.0),
            ("L1_ON", 50.0),
            ("L2_ON", 80.0),
            ("L1_BD", 1.4),
            ("L2_BD", 1.5),
            ("GMN", 0.5),
            ("L1_ANH3", 15.0),
            ("L2_ANH3", 5.0),
        ):
            ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    media_p = tmp_path / "CCTM_MEDIA_CONC_d1.nc"
    with netCDF4.Dataset(media_p, "w") as ds:
        ds.createDimension("TSTEP", 2)
        ds.createDimension("DATE-TIME", 2)
        ds.createDimension("LAY", 1)
        ds.createDimension("VAR", 2)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        tf = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
        tf[0, :, 0], tf[0, :, 1] = 2022182, 230000
        tf[1, :, 0], tf[1, :, 1] = 2022183, 0
        g1_v = ds.createVariable("Gamma1", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        g2_v = ds.createVariable("Gamma2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        g1_v[0, 0] = 111.0
        g1_v[1, 0] = 777.0
        g2_v[0, 0] = 222.0
        g2_v[1, 0] = 444.0

    # Cold start: init_abflux comes from EPIC, yet delta_gamma1_day matches medc_avail=True
    ab_cold, ep_cold_map, _ = _load_epic_abflux_daily(
        e2c_lu_path=lu_p,
        e2c_soil_path=soil_p,
        e2c_chem_paths=[chem_p],
        ny=ny,
        nx=nx,
        start_jdate=2022183,
    )
    # Restart with MEDIA_CONC: init_abflux loads exact t_idx=1 (2022183 00:00:00) Gamma1/Gamma2
    ab_rst, ep_rst_map, _ = _load_epic_abflux_daily(
        e2c_lu_path=lu_p,
        e2c_soil_path=soil_p,
        e2c_chem_paths=[chem_p],
        ny=ny,
        nx=nx,
        start_jdate=2022183,
        media_conc_path=media_p,
        new_start=False,
        target_ts0=(2022183, 0),
    )

    np.testing.assert_allclose(np.asarray(ab_rst.gamma1), 777.0, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(ab_rst.gamma2), 444.0, rtol=1e-6)
    assert not np.allclose(np.asarray(ab_cold.gamma1), 777.0)
    # Cold-start bundle carries identical medc_avail=True delta_gamma*_day for cross-bundle handoff
    np.testing.assert_allclose(
        ep_cold_map[2022183]["delta_gamma1_day"],
        ep_rst_map[2022183]["delta_gamma1_day"],
        rtol=0.0,
        atol=0.0,
    )
    assert float(np.min(ep_rst_map[2022183]["delta_gamma1_day"])) > 0.0

