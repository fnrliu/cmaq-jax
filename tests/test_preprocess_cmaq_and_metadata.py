"""Unit and integration tests for IOAPI CRS metadata in grid.npz and scripts/preprocess_cmaq.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import jax.numpy as jnp
import netCDF4
import numpy as np

from cmaq_jax.driver_3d import Grid3D
from cmaq_jax.io_cmaq import load_grid_bundle, load_grid_metadata, save_grid_bundle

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


def _mk_ioapi(
    path: Path,
    *,
    timestamps: list[tuple[int, int]],
    dims: dict[str, int],
    attrs: dict[str, object] | None = None,
) -> netCDF4.Dataset:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = netCDF4.Dataset(path, "w")
    ds.createDimension("TSTEP", len(timestamps))
    ds.createDimension("DATE-TIME", 2)
    ds.createDimension("VAR", 1)
    for k, v in dims.items():
        ds.createDimension(k, v)
    tf = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
    for i, (jd, jt) in enumerate(timestamps):
        tf[i, 0, 0] = jd
        tf[i, 0, 1] = jt
    if attrs:
        for k, v in attrs.items():
            setattr(ds, k, v)
    return ds


def _build_synthetic_domain(
    root: Path,
    *,
    domain: str,
    mcip_subdir: str,
    flat: bool = False,
) -> Path:
    """Create a tiny 3x2x3 synthetic CMAQ domain with full IOAPI LCC CRS attributes."""
    nz, ny, nx = 3, 2, 3
    perim = 2 * nx + 2 * ny + 4
    x3face = np.array([1.0, 0.96, 0.88, 0.75], dtype=np.float32)
    dx = 4000.0 if "4km" in domain else 12000.0

    met_dir = root if flat else (root / "met" / mcip_subdir)
    icbc_dir = root if flat else (root / "icbc" / "cb6r5_ae7_aq")
    sfc_dir = root if flat else (root / "surface")
    emis_dir = root if flat else (root / "emis" / "cb6r5_ae7_aq" / "cmaq_ready" / "merged_nobeis_norwc")

    crs_attrs = {
        "GDTYP": 2,
        "P_ALP": 33.0,
        "P_BET": 45.0,
        "P_GAM": -97.0,
        "XCENT": -97.0,
        "YCENT": 40.0,
        "XORIG": -120000.0,
        "YORIG": -60000.0,
        "XCELL": dx,
        "YCELL": dx,
        "GDNAM": f"{domain:<16}",
        "SDATE": 2022182,
        "STIME": 160000,
        "TSTEP": 10000,
    }
    ts_day1 = [(2022182, 160000), (2022182, 170000)]

    with _mk_ioapi(
        met_dir / "GRIDCRO2D_220701.nc",
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny, "COL": nx},
        attrs=crs_attrs,
    ) as ds:
        lat_2d = np.array([[33.5, 33.5, 33.5], [33.7, 33.7, 33.7]], dtype=np.float32)
        lon_2d = np.array([[-84.5, -84.3, -84.1], [-84.5, -84.3, -84.1]], dtype=np.float32)
        ds.createVariable("LAT", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = lat_2d[None, None, :, :]
        ds.createVariable("LON", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = lon_2d[None, None, :, :]
        for name, val in [("PURB", 15.0), ("HT", 180.0), ("MSFX2", 1.0), ("LWMASK", 1.0)]:
            ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    with _mk_ioapi(
        met_dir / "GRIDDOT2D_220701.nc",
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny + 1, "COL": nx + 1},
        attrs=crs_attrs,
    ) as ds:
        ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 1.0

    with _mk_ioapi(
        met_dir / "METCRO3D_220701.nc",
        timestamps=ts_day1,
        dims={"LAY": nz, "ROW": ny, "COL": nx},
        attrs={**crs_attrs, "VGLVLS": x3face, "VGTOP": 5000.0, "VGTYP": 7},
    ) as ds:
        zf = np.array([40.0, 220.0, 800.0], dtype=np.float32)
        zh = np.array([20.0, 130.0, 510.0], dtype=np.float32)
        ta = np.array([300.0, 297.0, 292.0], dtype=np.float32)
        pr = np.array([100800.0, 98500.0, 92000.0], dtype=np.float32)
        dn = pr / (287.075 * ta)
        for name, a1d in [("ZF", zf), ("ZH", zh), ("TA", ta), ("PRES", pr), ("DENS", dn)]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = np.broadcast_to(a1d[None, :, None, None], (len(ts_day1), nz, ny, nx))
        for name, val in [("DENSA_J", 8500.0), ("QV", 0.012), ("QC", 0.0), ("QI", 0.0), ("CFRAC_3D", 0.0)]:
            ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    with _mk_ioapi(
        met_dir / "METDOT3D_220701.nc",
        timestamps=ts_day1,
        dims={"LAY": nz, "ROW": ny + 1, "COL": nx + 1},
    ) as ds:
        ds.createVariable("UWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 1.5
        ds.createVariable("VWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 0.5

    with _mk_ioapi(
        met_dir / "METCRO2D_220701.nc",
        timestamps=ts_day1,
        dims={"LAY": 1, "ROW": ny, "COL": nx},
    ) as ds:
        for name, val in [
            ("PBL", 900.0), ("USTAR", 0.35), ("HFX", 120.0), ("LH", 150.0),
            ("TEMP2", 300.0), ("TEMPG", 302.0), ("Q2", 0.012), ("PRSFC", 101000.0),
            ("RADYNI", 1.0 / 35.0), ("RSTOMI", 1.0 / 120.0), ("LAI", 3.0),
            ("ZRUF", 0.3), ("SOIM1", 0.2), ("SLTYP", 4.0), ("SOIT2", 295.0),
            ("WR", 0.0), ("SNOCOV", 0.0), ("SEAICE", 0.0), ("WSPD10", 3.5),
            ("RGRND", 700.0), ("VEG", 0.7),
        ]:
            ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    if not flat:
        with _mk_ioapi(
            sfc_dir / f"beis4_beld6_norm_emis.{domain}.ncf",
            timestamps=[(0, 0)],
            dims={"LAY": 1, "ROW": ny, "COL": nx},
        ) as ds:
            for btype, val in [("ISOP", 1000.0), ("APIN", 200.0)]:
                ds.createVariable(f"AVG_{btype}S", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val
                ds.createVariable(f"AVG_{btype}W", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 0.2 * val

    with _mk_ioapi(
        emis_dir / f"emis_mole_all_20220701_{domain}_nobeis_norwc_cb6r5_ae7_aq.ncf",
        timestamps=ts_day1,
        dims={"LAY": 1, "ROW": ny, "COL": nx},
    ) as ds:
        for name, val, units in [("NO", 4.0, "moles/s"), ("NO2", 1.0, "moles/s"), ("SO2", 2.0, "moles/s")]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = units
            v[:] = val

    with _mk_ioapi(
        icbc_dir / f"ICON_v60_{domain}_20220701.nc",
        timestamps=[(2022182, 160000)],
        dims={"LAY": nz, "ROW": ny, "COL": nx},
    ) as ds:
        for spc, val in [
            ("O3", 0.045), ("NO2", 0.008), ("NH3", 0.002),
            ("ASO4J", 2.5), ("NUMACC", 1.0e9), ("SRFACC", 1.0e-4),
        ]:
            ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    with _mk_ioapi(
        icbc_dir / f"BCON_v60_{domain}_202207.nc",
        timestamps=ts_day1,
        dims={"LAY": nz, "PERIM": perim},
    ) as ds:
        ds.createVariable("O3", "f4", ("TSTEP", "LAY", "PERIM"))[:] = 0.04

    return root


def test_grid_bundle_crs_time_species_roundtrip(tmp_path: Path) -> None:
    """Verify full IOAPI CRS, vertical, time, and species metadata persist in grid.npz."""
    grid = Grid3D(
        dx1=jnp.asarray(12000.0, dtype=jnp.float64),
        dx2=jnp.asarray(12000.0, dtype=jnp.float64),
        x3face=jnp.asarray([1.0, 0.96, 0.88, 0.75], dtype=jnp.float64),
    )
    lat = np.array([[33.5, 33.5], [33.7, 33.7]], dtype=np.float32)
    lon = np.array([[-84.5, -84.3], [-84.5, -84.3]], dtype=np.float32)
    crs_meta = {
        "gdtyp": 2,
        "p_alp": 33.0,
        "p_bet": 45.0,
        "p_gam": -97.0,
        "xcent": -97.0,
        "ycent": 40.0,
        "xorig": 792000.0,
        "yorig": -1080000.0,
        "xcell": 12000.0,
        "ycell": 12000.0,
        "vgtop": 5000.0,
        "vgtyp": 7,
        "gdnam": "12SE1",
        "sdate": 2022182,
        "stime": 0,
        "tstep": 10000,
        "n_hours": 3,
        "hour_jdate": np.array([2022182, 2022182, 2022182], dtype=np.int32),
        "hour_jtime": np.array([0, 10000, 20000], dtype=np.int32),
    }

    p = save_grid_bundle(
        tmp_path / "grid.npz",
        grid,
        lat=lat,
        lon=lon,
        mech_name="cb6r5_ae7_aq",
        crs_meta=crs_meta,
        species_names=("O3", "NO", "NO2"),
        nr_names=("NH3", "SV_ISO1"),
        aero_species_names=("ASO4", "ANO3", "ANH4"),
    )

    loaded_grid, extras = load_grid_bundle(p)
    np.testing.assert_allclose(loaded_grid.dx1, 12000.0)
    assert extras["gdtyp"] == 2
    assert extras["p_alp"] == 33.0
    assert extras["p_bet"] == 45.0
    assert extras["p_gam"] == -97.0
    assert extras["xcent"] == -97.0
    assert extras["ycent"] == 40.0
    assert extras["xorig"] == 792000.0
    assert extras["yorig"] == -1080000.0
    assert extras["xcell"] == 12000.0
    assert extras["ycell"] == 12000.0
    assert extras["vgtop"] == 5000.0
    assert extras["vgtyp"] == 7
    assert extras["gdnam"] == "12SE1"
    assert extras["sdate"] == 2022182
    assert extras["stime"] == 0
    assert extras["tstep"] == 10000
    assert extras["n_hours"] == 3
    assert extras["mech_name"] == "cb6r5_ae7_aq"
    assert extras["species_names"] == ("O3", "NO", "NO2")
    assert extras["nr_names"] == ("NH3", "SV_ISO1")
    assert extras["aero_species_names"] == ("ASO4", "ANO3", "ANH4")
    np.testing.assert_array_equal(extras["hour_jtime"], np.array([0, 10000, 20000], dtype=np.int32))

    # Also verify pure-NumPy metadata reader accepts bundle directory
    meta = load_grid_metadata(tmp_path)
    assert meta["gdnam"] == "12SE1"
    assert meta["gdtyp"] == 2
    assert meta["species_names"] == ("O3", "NO", "NO2")


def test_legacy_grid_bundle_backward_compatible(tmp_path: Path) -> None:
    """Older grid.npz files without CRS/time/species keys load cleanly."""
    np.savez(
        tmp_path / "grid.npz",
        dx1=np.asarray(12000.0, dtype=np.float64),
        dx2=np.asarray(12000.0, dtype=np.float64),
        x3face=np.asarray([1.0, 0.9, 0.7], dtype=np.float64),
    )
    grid, extras = load_grid_bundle(tmp_path / "grid.npz")
    assert float(grid.dx1) == 12000.0
    assert "gdtyp" not in extras
    meta = load_grid_metadata(tmp_path)
    assert meta["xcell"] == 12000.0
    assert "gdtyp" not in meta


def test_preprocess_cmaq_auto_domain_12us1_and_manifest(tmp_path: Path) -> None:
    """Auto-discover a non-12SE1 domain (12US1, mcipv5.4) without explicit domain or dates."""
    prep_mod = _load_script_module("scripts/preprocess_cmaq.py", "preprocess_cmaq_test")
    raw_dir = _build_synthetic_domain(tmp_path / "raw_12us1", domain="12US1", mcip_subdir="mcipv5.4")
    bundle_dir = tmp_path / "bundle_12us1"
    cfg_p = tmp_path / "prep_12us1.json"
    cfg_p.write_text(json.dumps({**LEGACY_PRE_PHYSICS, "input_dir": str(raw_dir), "output_dir": str(bundle_dir)}), encoding="utf-8")

    summary = prep_mod.main([str(cfg_p)])
    assert summary["all_finite"] is True
    assert summary["domain"] == "12US1"
    assert summary["n_hourly_files"] == 2

    # Check persisted CRS/time/species metadata in grid.npz
    meta = load_grid_metadata(bundle_dir)
    assert meta["gdnam"] == "12US1"
    assert meta["gdtyp"] == 2
    assert meta["p_alp"] == 33.0 and meta["p_bet"] == 45.0
    assert meta["vgtop"] == 5000.0 and meta["vgtyp"] == 7
    assert meta["sdate"] == 2022182 and meta["stime"] == 160000
    assert meta["n_hours"] == 2
    assert "O3" in meta["species_names"]
    assert "NH3" in meta["nr_names"]
    assert "ASO4" in meta["aero_species_names"]

    # Check BUNDLE_MANIFEST.txt content
    manifest = bundle_dir / "BUNDLE_MANIFEST.txt"
    assert manifest.is_file()
    txt = manifest.read_text(encoding="utf-8")
    assert "12US1" in txt
    assert "Lambert Conformal Conic (GDTYP=2)" in txt
    assert "run_12se1_gpu.py" in txt
    assert "export_netcdf.py" in txt
    assert "view_npz.py" in txt


def test_preprocess_cmaq_flat_urban_glob_overrides(tmp_path: Path) -> None:
    """Explicit file/glob overrides work on a flat urban domain without input_dir."""
    prep_mod = _load_script_module("scripts/preprocess_cmaq.py", "preprocess_cmaq_flat")
    raw_dir = _build_synthetic_domain(tmp_path / "raw_la4km", domain="4km_LA", mcip_subdir="", flat=True)
    bundle_dir = tmp_path / "bundle_la4km"
    cfg_p = tmp_path / "prep_la4km.json"
    cfg_p.write_text(
        json.dumps(
            {
                **LEGACY_PRE_PHYSICS,
                "output_dir": str(bundle_dir),
                "domain": "4km_LA",
                "gridcro2d": str(raw_dir / "GRIDCRO2D_220701.nc"),
                "griddot2d": str(raw_dir / "GRIDDOT2D_220701.nc"),
                "metcro3d": str(raw_dir / "METCRO3D_*.nc"),
                "metdot3d": str(raw_dir / "METDOT3D_*.nc"),
                "metcro2d": str(raw_dir / "METCRO2D_*.nc"),
                "icon": str(raw_dir / "ICON_v60_4km_LA_20220701.nc"),
                "bcon": str(raw_dir / "BCON_v60_4km_LA_202207.nc"),
                "emis": [f"GRIDDED_EMIS={raw_dir / 'emis_mole_all_*.ncf'}"],
                "disable_beis4": True,
            }
        ),
        encoding="utf-8",
    )

    summary = prep_mod.main([str(cfg_p)])
    assert summary["all_finite"] is True
    assert summary["domain"] == "4km_LA"
    assert float(summary["total_wall_s"]) >= 0.0
    assert summary["config_file"] == str(cfg_p)
    manifest_txt = (bundle_dir / "BUNDLE_MANIFEST.txt").read_text(encoding="utf-8")
    assert "Elapsed time" in manifest_txt
    assert str(cfg_p) in manifest_txt
    meta = load_grid_metadata(bundle_dir)
    assert meta["xcell"] == 4000.0


def test_preprocess_12se1_wrapper_backward_compatibility() -> None:
    """Thin preprocess_12se1.py wrapper preserves parser defaults and helper exports."""
    w_mod = _load_script_module("scripts/preprocess_12se1.py", "preprocess_12se1_compat")
    parser = w_mod.build_arg_parser()
    args = parser.parse_args(["--input-dir", "/tmp/in", "--output-dir", "/tmp/out"])
    assert args.dates == "2022-07-01,2022-07-02"
    assert hasattr(w_mod, "discover_12se1_inputs")
    assert hasattr(w_mod, "validate_and_summarize_bundle")
    assert hasattr(w_mod, "main")
