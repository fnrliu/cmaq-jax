"""Unit and integration tests for scripts/export_netcdf.py and scripts/view_npz.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import netCDF4
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_mock_grid_npz(
    bundle_dir: Path,
    *,
    gdtyp: int = 2,
    ny: int = 4,
    nx: int = 5,
    nz: int = 3,
    n_hours: int = 3,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.meshgrid(
        np.linspace(33.0, 34.5, ny, dtype=np.float32),
        np.linspace(-85.0, -83.0, nx, dtype=np.float32),
        indexing="ij",
    )
    payload = {
        "dx1": np.asarray(12000.0 if gdtyp != 1 else 0.25, dtype=np.float64),
        "dx2": np.asarray(12000.0 if gdtyp != 1 else 0.25, dtype=np.float64),
        "x3face": np.linspace(1.0, 0.7, nz + 1, dtype=np.float64),
        "lat": yy,
        "lon": xx,
        "mech_name": np.asarray("cb6r5_ae7_aq"),
        "gdtyp": np.asarray(gdtyp, dtype=np.int32),
        "p_alp": np.asarray(33.0 if gdtyp == 2 else (1.0 if gdtyp == 6 else (30.0 if gdtyp == 5 else 0.0)), dtype=np.float64),
        "p_bet": np.asarray(45.0, dtype=np.float64),
        "p_gam": np.asarray(-97.0, dtype=np.float64),
        "xcent": np.asarray(-97.0, dtype=np.float64),
        "ycent": np.asarray(40.0, dtype=np.float64),
        "xorig": np.asarray(-85.0 if gdtyp == 1 else 792000.0, dtype=np.float64),
        "yorig": np.asarray(33.0 if gdtyp == 1 else -1080000.0, dtype=np.float64),
        "xcell": np.asarray(0.25 if gdtyp == 1 else 12000.0, dtype=np.float64),
        "ycell": np.asarray(0.25 if gdtyp == 1 else 12000.0, dtype=np.float64),
        "vgtop": np.asarray(5000.0, dtype=np.float64),
        "vgtyp": np.asarray(7, dtype=np.int32),
        "gdnam": np.asarray("TEST_GRID"),
        "sdate": np.asarray(2022182, dtype=np.int32),
        "stime": np.asarray(0, dtype=np.int32),
        "tstep": np.asarray(10000, dtype=np.int32),
        "n_hours": np.asarray(n_hours, dtype=np.int32),
        "hour_jdate": np.asarray([2022182] * n_hours, dtype=np.int32),
        "hour_jtime": np.asarray([h * 10000 for h in range(n_hours)], dtype=np.int32),
        "species_names": np.asarray(["O3", "NO", "NO2", "SO2"], dtype=str),
        "nr_names": np.asarray(["NH3"], dtype=str),
        "aero_species_names": np.asarray(["ASO4", "ANO3"], dtype=str),
    }
    p = bundle_dir / "grid.npz"
    np.savez(p, **payload)
    return p


def _write_mock_forward_dir(fwd_dir: Path, bundle_dir: Path, *, nz: int = 3, ny: int = 4, nx: int = 5, n_hours: int = 3) -> None:
    fwd_dir.mkdir(parents=True, exist_ok=True)
    (fwd_dir / "resolved_config.json").write_text(
        json.dumps({"section": "run", "options": {"bundle_dir": str(bundle_dir)}}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(42)
    for h in range(n_hours):
        gas = np.zeros((nz, ny, nx, 4), dtype=np.float32)
        gas[..., 0] = 0.04 + 0.005 * h + 0.001 * rng.random((nz, ny, nx))  # O3 [ppmV]
        gas[..., 1] = 0.002 + 0.0005 * h
        gas[..., 2] = 0.010 + 0.002 * h
        gas[..., 3] = 0.001
        nr = np.full((nz, ny, nx, 1), 0.003 + 0.0002 * h, dtype=np.float32)
        pm25 = np.full((nz, ny, nx), 8.0 + 1.5 * h, dtype=np.float32)
        pm25[0, 1, 2] += 4.0
        ddep = np.full((ny, nx, 4), 0.001 * (h + 1), dtype=np.float32)
        wdep = np.full((ny, nx, 4), 0.05 * (h + 1), dtype=np.float32)
        hp_wdep = np.full((ny, nx), 1.0e-3, dtype=np.float32)
        np.savez(
            fwd_dir / f"aconc_aelmo_hour_{h:04d}.npz",
            gas_aconc=gas,
            gas_species=np.asarray(["O3", "NO", "NO2", "SO2"], dtype=str),
            nr_aconc=nr,
            nr_species=np.asarray(["NH3"], dtype=str),
            aelmo_PM25_TOT=pm25,
            aelmo_PM25_SO4=0.4 * pm25,
            ddep=ddep,
            wdep=wdep,
            hp_wdep=hp_wdep,
        )


def _write_mock_adjoint_dir(adj_dir: Path, bundle_dir: Path, *, ny: int = 4, nx: int = 5, spatial: bool = True) -> None:
    adj_dir.mkdir(parents=True, exist_ok=True)
    (adj_dir / "resolved_config.json").write_text(
        json.dumps({"section": "run", "options": {"bundle_dir": str(bundle_dir)}}),
        encoding="utf-8",
    )
    (adj_dir / "run_summary.json").write_text(
        json.dumps({"mode": "adjoint", "objective": "o3", "receptor": {"y": 2, "x": 2, "radius": 0}}),
        encoding="utf-8",
    )
    mask = np.zeros((ny, nx), dtype=np.float64)
    mask[2, 2] = 1.0
    if spatial:
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, ny), np.linspace(-1.0, 1.0, nx), indexing="ij")
        hg = np.zeros((2, ny, nx, 2), dtype=np.float64)
        hg[0, :, :, 0] = 2.0 * xx - 0.5 * yy  # signed positive & negative NO sensitivity
        hg[1, :, :, 0] = 1.5 * xx
        hg[:, :, :, 1] = 0.8 * yy  # ISOP sensitivity
        tg = np.sum(hg, axis=0)
    else:
        hg = np.array([[1.2, -0.4], [0.8, 0.3]], dtype=np.float64)
        tg = np.sum(hg, axis=0)

    np.savez(
        adj_dir / "adjoint_sensitivities.npz",
        loss=np.asarray(52.3, dtype=np.float64),
        hour_grads=hg,
        total_grad=tg,
        total_grad_by_species=np.sum(tg, axis=(0, 1)) if spatial else tg,
        ctrl_species=np.asarray(["NO", "ISOP"], dtype=str),
        spatial_controls=np.asarray(spatial, dtype=np.bool_),
        receptor_mask=mask,
        hour_weights=np.asarray([0.5, 0.5], dtype=np.float64),
        hours=np.asarray([1, 2], dtype=np.int32),
        state0_grad_o3_sfc=np.full((ny, nx), 0.12, dtype=np.float64),
        state0_grad_no2_sfc=np.full((ny, nx), -0.05, dtype=np.float64),
    )


def test_export_forward_cf18_netcdf_full_and_surface(tmp_path: Path) -> None:
    """Verify CF-1.8 forward export (full 3D + deposition and surface-only ppbV)."""
    exp_mod = _load_script_module("scripts/export_netcdf.py", "export_netcdf_fwd")
    bundle_dir = tmp_path / "bundle"
    fwd_dir = tmp_path / "fwd"
    _write_mock_grid_npz(bundle_dir, gdtyp=2)
    _write_mock_forward_dir(fwd_dir, bundle_dir)

    # 1) Surface-only subset in ppbV (auto-discover bundle_dir from resolved_config.json)
    out_sfc = tmp_path / "fwd_sfc.nc"
    res_sfc = exp_mod.main(
        [
            "--input", str(fwd_dir),
            "--output", str(out_sfc),
            "--species", "O3,NO2,PM25_TOT",
            "--surface-only",
            "--ppb",
        ]
    )
    assert res_sfc["mode"] == "forward"
    assert set(res_sfc["variables"]) == {"O3", "NO2", "PM25_TOT"}

    with netCDF4.Dataset(out_sfc, "r") as ds:
        assert ds.Conventions == "CF-1.8"
        assert ds.GDNAM == "TEST_GRID"
        assert "lay" not in ds.dimensions
        assert ds.variables["time"].units == "hours since 2022-07-01 00:00:00"
        assert ds.variables["time"].calendar == "proleptic_gregorian"
        np.testing.assert_allclose(ds.variables["time"][:], [0.0, 1.0, 2.0])
        assert ds.variables["O3"].dimensions == ("time", "y", "x")
        assert ds.variables["O3"].units == "ppbV"
        assert ds.variables["O3"].coordinates == "lat lon"
        assert ds.variables["O3"].grid_mapping == "crs"
        assert ds.variables["PM25_TOT"].units == "ug m-3"
        assert ds.variables["crs"].grid_mapping_name == "lambert_conformal_conic"
        np.testing.assert_allclose(ds.variables["crs"].standard_parallel, [33.0, 45.0])
        # Exact numeric parity vs hour 1 source npz (x1000 for ppbV)
        with np.load(fwd_dir / "aconc_aelmo_hour_0001.npz") as d1:
            np.testing.assert_allclose(ds.variables["O3"][1], d1["gas_aconc"][0, :, :, 0] * 1e3, rtol=1e-6)
            np.testing.assert_allclose(ds.variables["PM25_TOT"][1], d1["aelmo_PM25_TOT"][0], rtol=1e-6)

    # 2) Full 3D ALL species + deposition
    out_3d = tmp_path / "fwd_3d.nc"
    exp_mod.main(
        [
            "--input", str(fwd_dir),
            "--bundle-dir", str(bundle_dir),
            "--output", str(out_3d),
            "--species", "ALL",
            "--include-dep",
        ]
    )
    with netCDF4.Dataset(out_3d, "r") as ds:
        assert ds.dimensions["lay"].size == 3
        assert "sigma_mid" in ds.variables and "sigma_face" in ds.variables
        assert ds.variables["O3"].dimensions == ("time", "lay", "y", "x")
        assert ds.variables["O3"].units == "ppmV"
        assert "NH3" in ds.variables
        assert "DDEP_O3" in ds.variables and ds.variables["DDEP_O3"].units == "ppmV m"
        assert "WDEP_SO2" in ds.variables and ds.variables["WDEP_SO2"].units == "kg ha-1"
        assert "WDEP_HPLUS" in ds.variables


def test_export_split_conc_aero_ddep_wdep_layout(tmp_path: Path) -> None:
    """Verify split conc_hour_*.npz + aero_hour_*.npz + ddep_hour_*.npz + wdep_hour_*.npz export."""
    exp_mod = _load_script_module("scripts/export_netcdf.py", "export_netcdf_split")
    bundle_dir = tmp_path / "bundle"
    split_dir = tmp_path / "split_fwd"
    split_dir.mkdir()
    _write_mock_grid_npz(bundle_dir, gdtyp=2, ny=3, nx=4, nz=2, n_hours=2)

    for h in range(2):
        np.savez(split_dir / f"conc_hour_{h:04d}.npz", conc=np.full((2, 3, 4, 4), 0.05 + 0.01 * h, dtype=np.float32))
        np.savez(split_dir / f"aero_hour_{h:04d}.npz", PM25_TOT=np.full((2, 3, 4), 10.0 + h, dtype=np.float32))
        np.savez(split_dir / f"ddep_hour_{h:04d}.npz", ddep=np.full((3, 4, 4), 0.002, dtype=np.float32))
        np.savez(split_dir / f"wdep_hour_{h:04d}.npz", wdep=np.full((3, 4, 4), 0.03, dtype=np.float32))

    out_nc = tmp_path / "split_out.nc"
    exp_mod.main(
        [
            "--input", str(split_dir),
            "--bundle-dir", str(bundle_dir),
            "--output", str(out_nc),
            "--species", "O3,PM25_TOT",
            "--include-dep",
        ]
    )
    with netCDF4.Dataset(out_nc, "r") as ds:
        assert "O3" in ds.variables and "PM25_TOT" in ds.variables
        assert "DDEP_O3" in ds.variables and "WDEP_O3" in ds.variables
        np.testing.assert_allclose(ds.variables["PM25_TOT"][1, 0, 0, 0], 11.0)


@pytest.mark.parametrize(
    ("gdtyp", "expected_mapping"),
    [
        (2, "lambert_conformal_conic"),
        (6, "polar_stereographic"),
        (5, "mercator"),
        (1, "latitude_longitude"),
    ],
)
def test_export_all_four_ioapi_crs_projections(tmp_path: Path, gdtyp: int, expected_mapping: str) -> None:
    """Verify CF-1.8 crs grid_mapping for GDTYP 1 (Lat-Lon), 2 (LCC), 5 (Mercator), 6 (Polar Stereo)."""
    exp_mod = _load_script_module("scripts/export_netcdf.py", f"export_netcdf_crs_{gdtyp}")
    bundle_dir = tmp_path / f"bundle_{gdtyp}"
    fwd_dir = tmp_path / f"fwd_{gdtyp}"
    _write_mock_grid_npz(bundle_dir, gdtyp=gdtyp, n_hours=1)
    _write_mock_forward_dir(fwd_dir, bundle_dir, n_hours=1)

    out_nc = tmp_path / f"out_{gdtyp}.nc"
    exp_mod.main(["--input", str(fwd_dir), "--bundle-dir", str(bundle_dir), "--output", str(out_nc), "--surface-only"])
    with netCDF4.Dataset(out_nc, "r") as ds:
        crs = ds.variables["crs"]
        assert crs.grid_mapping_name == expected_mapping
        assert float(crs.earth_radius) == pytest.approx(6370000.0)
        if gdtyp == 1:
            assert ds.variables["x"].units == "degrees_east"
            assert ds.variables["y"].units == "degrees_north"
        else:
            assert ds.variables["x"].units == "m"
            assert ds.variables["y"].units == "m"
        if gdtyp == 6:
            assert float(crs.latitude_of_projection_origin) == 90.0
            assert float(crs.standard_parallel) == 45.0
        elif gdtyp == 5:
            assert float(crs.standard_parallel) == 30.0


def test_export_adjoint_hvp_and_custom_sens_cf18(tmp_path: Path) -> None:
    """Verify CF-1.8 export for spatial adjoint, domain-uniform HVP, and custom sens_*.npz."""
    exp_mod = _load_script_module("scripts/export_netcdf.py", "export_netcdf_adj")
    bundle_dir = tmp_path / "bundle"
    _write_mock_grid_npz(bundle_dir, gdtyp=2, ny=4, nx=5, nz=3, n_hours=3)

    # 1) Spatial adjoint_sensitivities.npz
    adj_dir = tmp_path / "adj_spatial"
    _write_mock_adjoint_dir(adj_dir, bundle_dir, ny=4, nx=5, spatial=True)
    out_adj = tmp_path / "adj_spatial.nc"
    res_adj = exp_mod.main(["--input", str(adj_dir), "--output", str(out_adj)])
    assert res_adj["mode"] == "adjoint"

    with netCDF4.Dataset(out_adj, "r") as ds:
        assert ds.Conventions == "CF-1.8"
        assert ds.objective == "o3"
        np.testing.assert_allclose(ds.variables["time"][:], [1.0, 2.0])
        assert ds.variables["grad_NO"].dimensions == ("time", "y", "x")
        assert ds.variables["grad_NO"].units == "ppbV"
        assert ds.variables["grad_NO"].coordinates == "lat lon"
        assert ds.variables["grad_NO"].grid_mapping == "crs"
        assert ds.variables["total_grad_NO"].dimensions == ("y", "x")
        assert "total_grad_ISOP" in ds.variables
        assert "receptor_mask" in ds.variables
        assert "state0_grad_o3_sfc" in ds.variables
        with np.load(adj_dir / "adjoint_sensitivities.npz") as d:
            np.testing.assert_allclose(ds.variables["total_grad_NO"][:], d["total_grad"][:, :, 0], rtol=1e-6)

    # 2) Domain-uniform HVP
    hvp_dir = tmp_path / "hvp_uniform"
    hvp_dir.mkdir()
    np.savez(
        hvp_dir / "hvp_sensitivities.npz",
        loss=np.asarray(40.0),
        loss_dot=np.asarray(1.5),
        hour_grads=np.array([[0.5, 0.2], [0.6, 0.2]], dtype=np.float64),
        hour_hvps=np.array([[-0.1, 0.05], [-0.2, 0.04]], dtype=np.float64),
        total_grad=np.array([1.1, 0.4], dtype=np.float64),
        total_hvp=np.array([-0.3, 0.09], dtype=np.float64),
        ctrl_species=np.asarray(["NO", "SO2"], dtype=str),
        spatial_controls=np.asarray(False, dtype=np.bool_),
        hours=np.asarray([0, 1], dtype=np.int32),
    )
    out_hvp = tmp_path / "hvp_uniform.nc"
    exp_mod.main(["--input", str(hvp_dir), "--bundle-dir", str(bundle_dir), "--output", str(out_hvp)])
    with netCDF4.Dataset(out_hvp, "r") as ds:
        assert ds.variables["grad_NO"].dimensions == ("time",)
        assert ds.variables["hvp_NO"].dimensions == ("time",)
        assert float(ds.total_hvp_NO) == pytest.approx(-0.3, rel=1e-5)

    # 3) Custom sens_custom.npz (g_emis, g_conc)
    sens_file = tmp_path / "sens_custom.npz"
    np.savez(
        sens_file,
        g_emis=np.ones((4, 5, 2), dtype=np.float32),
        g_conc=np.full((3, 4, 5, 4), -0.25, dtype=np.float32),
        ctrl_species=np.asarray(["NO", "NO2"], dtype=str),
    )
    out_sens = tmp_path / "sens_custom.nc"
    exp_mod.main(["--input", str(sens_file), "--bundle-dir", str(bundle_dir), "--output", str(out_sens)])
    with netCDF4.Dataset(out_sens, "r") as ds:
        assert "g_emis_NO" in ds.variables
        assert "g_conc_O3" in ds.variables
        assert ds.variables["g_conc_O3"].dimensions == ("lay", "y", "x")


def test_export_legacy_grid_without_crs(tmp_path: Path) -> None:
    """Export succeeds gracefully when grid.npz has no CRS, lat/lon, or time metadata."""
    exp_mod = _load_script_module("scripts/export_netcdf.py", "export_netcdf_legacy")
    bundle_dir = tmp_path / "legacy_bundle"
    bundle_dir.mkdir()
    np.savez(
        bundle_dir / "grid.npz",
        dx1=np.asarray(12000.0, dtype=np.float64),
        dx2=np.asarray(12000.0, dtype=np.float64),
        x3face=np.asarray([1.0, 0.9, 0.7, 0.5], dtype=np.float64),
    )
    fwd_dir = tmp_path / "fwd"
    _write_mock_forward_dir(fwd_dir, bundle_dir, n_hours=1)

    out_nc = tmp_path / "legacy.nc"
    exp_mod.main(["--input", str(fwd_dir), "--bundle-dir", str(bundle_dir), "--output", str(out_nc), "--surface-only"])
    with netCDF4.Dataset(out_nc, "r") as ds:
        assert ds.Conventions == "CF-1.8"
        assert "crs" not in ds.variables
        assert "lat" not in ds.variables
        assert "O3" in ds.variables


def test_export_xarray_cf_roundtrip(tmp_path: Path) -> None:
    """Optional xarray CF-decoding round-trip verification (skipped if xarray absent)."""
    xr = pytest.importorskip("xarray")
    exp_mod = _load_script_module("scripts/export_netcdf.py", "export_netcdf_xr")
    bundle_dir = tmp_path / "bundle"
    fwd_dir = tmp_path / "fwd"
    adj_dir = tmp_path / "adj"
    _write_mock_grid_npz(bundle_dir, gdtyp=2)
    _write_mock_forward_dir(fwd_dir, bundle_dir)
    _write_mock_adjoint_dir(adj_dir, bundle_dir, spatial=True)

    out_fwd = tmp_path / "xr_fwd.nc"
    out_adj = tmp_path / "xr_adj.nc"
    exp_mod.main(["--input", str(fwd_dir), "--output", str(out_fwd), "--species", "O3,PM25_TOT", "--surface-only"])
    exp_mod.main(["--input", str(adj_dir), "--output", str(out_adj)])

    with xr.open_dataset(out_fwd, decode_cf=True) as ds_f:
        assert "O3" in ds_f and "PM25_TOT" in ds_f
        assert "lat" in ds_f.coords and "lon" in ds_f.coords
        assert np.issubdtype(ds_f["time"].dtype, np.datetime64)

    with xr.open_dataset(out_adj, decode_cf=True) as ds_a:
        assert "grad_NO" in ds_a and "total_grad_NO" in ds_a
        assert np.issubdtype(ds_a["time"].dtype, np.datetime64)


def test_view_npz_info_and_headless_plots(tmp_path: Path) -> None:
    """Verify scripts/view_npz.py --info, forward map, diverging adjoint map, and timeseries PNGs."""
    view_mod = _load_script_module("scripts/view_npz.py", "view_npz_test")
    bundle_dir = tmp_path / "bundle"
    fwd_dir = tmp_path / "fwd"
    adj_dir = tmp_path / "adj"
    _write_mock_grid_npz(bundle_dir, gdtyp=2)
    _write_mock_forward_dir(fwd_dir, bundle_dir)
    _write_mock_adjoint_dir(adj_dir, bundle_dir, spatial=True)

    # 1) --info on forward dir, adjoint dir, and a single .npz containing a NaN
    info_fwd = view_mod.main([str(fwd_dir), "--info"])
    assert info_fwd["kind"] == "forward"
    assert info_fwd["grid_meta_present"] is True
    assert any(e["key"] == "gas_aconc" and e["non_finite"] == 0 for e in info_fwd["entries"])

    info_adj = view_mod.main([str(adj_dir), "--info"])
    assert info_adj["kind"] == "adjoint"

    nan_file = tmp_path / "with_nan.npz"
    arr_nan = np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32)
    np.savez(nan_file, test_field=arr_nan)
    info_nan = view_mod.main([str(nan_file), "--info"])
    assert info_nan["entries"][0]["non_finite"] == 1

    # 2) Forward spatial map PNG (with lat/lon from grid.npz and without cartopy)
    png_o3 = tmp_path / "o3_map.png"
    res_o3 = view_mod.main([str(fwd_dir), "--species", "O3", "--hour", "1", "--no-cartopy", "--out", str(png_o3)])
    assert png_o3.is_file() and png_o3.stat().st_size > 1000
    assert res_o3["diverging"] is False and res_o3["cmap"] == "viridis"

    # Forward spatial map without grid.npz (grid-index fallback)
    isolated_npz = tmp_path / "iso_hour_0000.npz"
    np.savez(isolated_npz, aelmo_PM25_TOT=np.ones((2, 4, 5), dtype=np.float32) * 12.0)
    png_iso = tmp_path / "iso_pm25.png"
    view_mod.main([str(isolated_npz), "--species", "PM25_TOT", "--out", str(png_iso)])
    assert png_iso.is_file() and png_iso.stat().st_size > 1000

    # 3) Signed diverging adjoint footprint PNG (RdBu_r centered at 0 + receptor marker)
    png_adj = tmp_path / "adj_no.png"
    res_adj = view_mod.main([str(adj_dir), "--species", "NO", "--hour", "total", "--no-cartopy", "--out", str(png_adj)])
    assert png_adj.is_file() and png_adj.stat().st_size > 1000
    assert res_adj["diverging"] is True and res_adj["cmap"] == "RdBu_r"

    # 4) Receptor time series by (--iy, --ix) and by (--lat, --lon)
    png_ts_ij = tmp_path / "ts_ij.png"
    res_ts_ij = view_mod.main(
        [
            str(fwd_dir),
            "--plot", "timeseries",
            "--species", "O3,NO2,PM25_TOT",
            "--iy", "1", "--ix", "2",
            "--out", str(png_ts_ij),
        ]
    )
    assert png_ts_ij.is_file() and png_ts_ij.stat().st_size > 1000
    assert res_ts_ij["n_hours"] == 3 and len(res_ts_ij["species"]) == 3

    png_ts_ll = tmp_path / "ts_ll.png"
    res_ts_ll = view_mod.main(
        [
            str(fwd_dir),
            "--plot", "timeseries",
            "--species", "O3,PM25_TOT",
            "--lat", "33.75", "--lon", "-84.0",
            "--out", str(png_ts_ll),
        ]
    )
    assert png_ts_ll.is_file() and png_ts_ll.stat().st_size > 1000
    assert "iy=" in res_ts_ll["location"]
