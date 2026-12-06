"""Tests for offline CMAQ CPU preprocessing and hourly streaming bundle I/O."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import AeroState, load_aero_table
from cmaq_jax.driver_3d import Met3D
from cmaq_jax.hadv import HadvBcon
from cmaq_jax.io_cmaq import (
    HourlyBundleLoader,
    MWAIR_G_MOL,
    MWWAT_G_MOL,
    PA_PER_ATM,
    convert_emis_mol_s_to_ppmv_s,
    convert_mcip_units,
    crop_cstagger_winds,
    interp_bstagger_to_cstagger_winds,
    load_hourly_met_bundle,
    pack_sparse_emis,
    preprocess_cmaq_netcdf_case,
    save_hourly_met_bundle,
    unpack_ioapi_bcon_perim,
    unpack_sparse_emis,
)
from cmaq_jax.state import AeroBcon


def test_unpack_ioapi_bcon_perim_corners_and_order():
    """Verify exact CMAQ rdbcon.F / x_ppm.F / y_ppm.F IOAPI PERIM unpacking."""
    nz, ny, nx, n_spc = 3, 4, 5, 2
    perim_len = 2 * nx + 2 * ny + 4
    arr = np.zeros((nz, perim_len, n_spc), dtype=np.float64)

    # Populate per rdbcon.F L245-273 / hcontvel.F L310-333:
    # South (COL=1..nx, ROW=0), then SE corner (COL=nx+1, ROW=0)
    # East  (ROW=1..ny, COL=nx+1), then NE corner (ROW=ny+1, COL=nx+1)
    # North (NW corner COL=0, ROW=ny+1, then COL=1..nx, ROW=ny+1)
    # West  (SW corner COL=0, ROW=0, then ROW=1..ny, COL=0)
    arr[:, 0:nx, :] = 100.0 + np.arange(nx)[None, :, None]
    arr[:, nx, :] = -999.0  # SE corner
    arr[:, nx + 1 : nx + 1 + ny, :] = 200.0 + np.arange(ny)[None, :, None]
    arr[:, nx + 1 + ny, :] = -999.0  # NE corner
    arr[:, nx + ny + 2, :] = -999.0  # NW corner (first cell of North segment!)
    arr[:, nx + ny + 3 : 2 * nx + ny + 3, :] = 300.0 + np.arange(nx)[None, :, None]
    arr[:, 2 * nx + ny + 3, :] = -999.0  # SW corner (first cell of West segment!)
    arr[:, 2 * nx + ny + 4 : 2 * nx + 2 * ny + 4, :] = 400.0 + np.arange(ny)[None, :, None]

    south, east, north, west = unpack_ioapi_bcon_perim(arr, ny=ny, nx=nx)
    assert south.shape == (nz, nx, n_spc)
    assert east.shape == (nz, ny, n_spc)
    assert north.shape == (nz, nx, n_spc)
    assert west.shape == (nz, ny, n_spc)
    np.testing.assert_array_equal(
        south, np.broadcast_to(100.0 + np.arange(nx)[None, :, None], (nz, nx, n_spc))
    )
    np.testing.assert_array_equal(
        east, np.broadcast_to(200.0 + np.arange(ny)[None, :, None], (nz, ny, n_spc))
    )
    np.testing.assert_array_equal(
        north, np.broadcast_to(300.0 + np.arange(nx)[None, :, None], (nz, nx, n_spc))
    )
    np.testing.assert_array_equal(
        west, np.broadcast_to(400.0 + np.arange(ny)[None, :, None], (nz, ny, n_spc))
    )


def test_unit_conversions_and_sparse_emis_roundtrip():
    """Verify MCIP unit conversion, DESID emission scaling with |dx3|, winds, and sparse packing."""
    pres_atm, h2o_ppmv = convert_mcip_units(
        np.array([PA_PER_ATM]), np.array([0.01])
    )
    np.testing.assert_allclose(pres_atm, [1.0], rtol=1e-12)
    np.testing.assert_allclose(h2o_ppmv, [0.01 * (MWAIR_G_MOL / MWWAT_G_MOL) * 1e6], rtol=1e-12)

    u_raw = np.ones((4, 6, 7))
    v_raw = np.ones((4, 6, 7)) * 2.0
    u, v = crop_cstagger_winds(u_raw, v_raw, ny=5, nx=6)
    assert u.shape == (4, 5, 7)
    assert v.shape == (4, 6, 6)

    # B-stagger to C-stagger interpolation
    u_dot = np.broadcast_to(np.arange(6, dtype=np.float64)[None, :, None], (4, 6, 7))
    v_dot = np.broadcast_to(np.arange(7, dtype=np.float64)[None, None, :], (4, 6, 7))
    u_c, v_c = interp_bstagger_to_cstagger_winds(u_dot, v_dot, ny=5, nx=6)
    assert u_c.shape == (4, 5, 7)
    assert v_c.shape == (4, 6, 6)
    np.testing.assert_allclose(u_c[0, :, 0], np.arange(5) + 0.5)
    np.testing.assert_allclose(v_c[0, 0, :], np.arange(6) + 0.5)

    # DESID emission conversion with CMAQ sigma vertical coordinates VGLVLS
    x3face = np.array([1.0, 0.995, 0.985, 0.960], dtype=np.float64)  # ds = [0.005, 0.010, 0.025]
    rhoj = np.full((3, 2, 2), 12000.0)  # typical CMAQ DENSA_J [kg/m^2 per unit sigma]
    emis_mol = np.zeros((2, 2, 10))
    emis_mol[:, :, 2] = 5.0
    emis_mol[:, :, 7] = 1.5
    with pytest.raises(ValueError, match="Provide exactly one of"):
        convert_emis_mol_s_to_ppmv_s(emis_mol, rhoj, dx1=12000.0, dx2=12000.0)

    emis_ppmv_s = convert_emis_mol_s_to_ppmv_s(
        emis_mol, rhoj, dx1=12000.0, dx2=12000.0, x3face=x3face
    )
    # Exact desid_module.F L1300: CNVTC = (MWAIR*1e-3) / (|dx3| * dx1 * dx2 * DENSA_J)
    expected_n_air = (12000.0 * 0.005 * 1e3 / MWAIR_G_MOL) * 12000.0 * 12000.0
    np.testing.assert_allclose(emis_ppmv_s[:, :, 2], 5.0 * 1e6 / expected_n_air, rtol=1e-12)

    # Multi-layer 4D emissions use per-layer ds
    emis_4d = np.zeros((2, 2, 2, 10))
    emis_4d[0, :, :, 2] = 5.0
    emis_4d[1, :, :, 2] = 5.0
    emis_4d_ppmv = convert_emis_mol_s_to_ppmv_s(
        emis_4d, rhoj, dx1=12000.0, dx2=12000.0, x3face=x3face
    )
    # Layer 1 has 2x larger ds (0.010 vs 0.005) -> 0.5x tendency for identical mol/s
    np.testing.assert_allclose(emis_4d_ppmv[1, :, :, 2], 0.5 * emis_4d_ppmv[0, :, :, 2], rtol=1e-12)

    idx, vals = pack_sparse_emis(emis_ppmv_s)
    np.testing.assert_array_equal(idx, np.array([2, 7], dtype=np.int32))
    restored = unpack_sparse_emis(idx, vals, n_spc=10)
    np.testing.assert_allclose(restored, emis_ppmv_s, rtol=1e-6)


def test_preprocess_netcdf_end_to_end_and_hourly_loader(tmp_path):
    """Build minimal synthetic IOAPI NetCDF files, preprocess, and stream via HourlyBundleLoader."""
    netCDF4 = pytest.importorskip("netCDF4")

    nt, nz, ny, nx = 2, 6, 3, 4
    perim = 2 * nx + 2 * ny + 4
    species = ["NO", "NO2", "O3", "ISOP"]
    aero_table = load_aero_table()

    def _make_nc(name):
        return netCDF4.Dataset(tmp_path / name, "w")

    # GRIDCRO2D
    with _make_nc("GRIDCRO2D.nc") as ds:
        ds.XCELL = 12000.0
        ds.YCELL = 12000.0
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for vname, val in [("LAT", 35.0), ("LON", -84.0), ("PURB", 20.0)]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = val

    # GRIDDOT2D
    with _make_nc("GRIDDOT2D.nc") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny + 1)
        ds.createDimension("COL", nx + 1)
        v = ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 1.0

    # OCEAN (OPEN + SURF, matches rbdriver.F)
    with _make_nc("OCEAN.nc") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        v = ds.createVariable("OPEN", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 0.25
        v = ds.createVariable("SURF", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 0.15

    # METCRO3D
    zf_1d = np.array([50.0, 120.0, 250.0, 500.0, 1000.0, 2000.0], dtype=np.float32)
    zh_1d = 0.5 * (np.concatenate([[0.0], zf_1d[:-1]]) + zf_1d)
    vglvls = np.array([1.0, 0.99, 0.96, 0.90, 0.80, 0.50, 0.0], dtype=np.float32)
    with _make_nc("METCRO3D.nc") as ds:
        ds.VGLVLS = vglvls
        ds.createDimension("TSTEP", nt)
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for vname, data in [
            ("DENSA_J", np.full((nt, nz, ny, nx), 12000.0, dtype=np.float32)),
            ("ZF", np.broadcast_to(zf_1d[None, :, None, None], (nt, nz, ny, nx))),
            ("ZH", np.broadcast_to(zh_1d[None, :, None, None], (nt, nz, ny, nx))),
            ("TA", np.full((nt, nz, ny, nx), 295.0, dtype=np.float32)),
            ("PRES", np.full((nt, nz, ny, nx), 101325.0, dtype=np.float32)),
            ("QV", np.full((nt, nz, ny, nx), 0.01, dtype=np.float32)),
            ("DENS", np.full((nt, nz, ny, nx), 1.2, dtype=np.float32)),
        ]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = data

    # METDOT3D
    with _make_nc("METDOT3D.nc") as ds:
        ds.createDimension("TSTEP", nt)
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny + 1)
        ds.createDimension("COL", nx + 1)
        v = ds.createVariable("UWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 4.0
        v = ds.createVariable("VWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 2.0

    # METCRO2D (including SEAICE)
    with _make_nc("METCRO2D.nc") as ds:
        ds.createDimension("TSTEP", nt)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for vname, val in [
            ("PBL", 900.0), ("USTAR", 0.4), ("HFX", 150.0), ("LH", 100.0), ("SEAICE", 0.10),
        ]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = val

    # ICON (gas + aerosol)
    with _make_nc("ICON.nc") as ds:
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        v = ds.createVariable("O3", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 0.045
        v = ds.createVariable("ASO4J", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 3.5

    # BCON + METBDY3D
    with _make_nc("BCON.nc") as ds:
        ds.createDimension("TSTEP", nt)
        ds.createDimension("LAY", nz)
        ds.createDimension("PERIM", perim)
        v = ds.createVariable("O3", "f4", ("TSTEP", "LAY", "PERIM"))
        v[:] = 0.04

    with _make_nc("METBDY3D.nc") as ds:
        ds.createDimension("TSTEP", nt)
        ds.createDimension("LAY", nz)
        ds.createDimension("PERIM", perim)
        v = ds.createVariable("DENSA_J", "f4", ("TSTEP", "LAY", "PERIM"))
        v[:] = 12000.0

    # EMIS (surface NO only)
    with _make_nc("EMIS.nc") as ds:
        ds.createDimension("TSTEP", nt)
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        v = ds.createVariable("NO", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 10.0

    bundle_dir = preprocess_cmaq_netcdf_case(
        tmp_path / "bundle",
        gridcro2d_path=tmp_path / "GRIDCRO2D.nc",
        griddot2d_path=tmp_path / "GRIDDOT2D.nc",
        metcro3d_path=tmp_path / "METCRO3D.nc",
        metdot3d_path=tmp_path / "METDOT3D.nc",
        metcro2d_path=tmp_path / "METCRO2D.nc",
        icon_path=tmp_path / "ICON.nc",
        bcon_path=tmp_path / "BCON.nc",
        metbdy3d_path=tmp_path / "METBDY3D.nc",
        ocean_path=tmp_path / "OCEAN.nc",
        emis_paths=[tmp_path / "EMIS.nc"],
        mech_species=species,
        aero_table=aero_table,
    )

    loader = HourlyBundleLoader(bundle_dir, n_spc=len(species), prefetch=True)
    assert len(loader) == nt
    assert float(loader.grid.dx1) == 12000.0
    assert loader.init_state.conc.shape == (nz, ny, nx, len(species))
    assert loader.init_state.aero is not None
    assert loader.init_state.aero_ddep is not None
    np.testing.assert_allclose(float(loader.init_state.conc[0, 0, 0, 2]), 0.045, rtol=1e-6)
    np.testing.assert_allclose(
        float(loader.init_state.aero.mass[0, 0, 0, aero_table.aso4_idx, 1]), 3.5, rtol=1e-6
    )

    hours = list(loader.iter_hours())
    assert len(hours) == nt
    _, met0 = hours[0]
    assert met0.u.shape == (nz, ny, nx + 1)
    assert met0.v.shape == (nz, ny + 1, nx)
    assert met0.bcon is not None
    assert met0.bcon.west.shape == (nz, ny, len(species))
    assert met0.emis.shape == (ny, nx, len(species))
    expected_n_air = (12000.0 * 0.01 * 1e3 / MWAIR_G_MOL) * 12000.0 * 12000.0
    np.testing.assert_allclose(float(met0.emis[0, 0, 0]), 10.0 * 1e6 / expected_n_air, rtol=1e-5)
    assert float(met0.emis[0, 0, 1]) == 0.0
    # Seawater = clip(OPEN 0.25 + SURF 0.15 - SEAICE 0.10, 0, 1) = 0.30
    np.testing.assert_allclose(float(met0.seawater[0, 0, 0]), 0.30, rtol=1e-6)
    np.testing.assert_allclose(float(met0.pres[0, 0, 0]), 1.0, rtol=1e-6)
    assert met0.airdens is not None
    np.testing.assert_allclose(float(met0.airdens[0, 0, 0]), 1.2, rtol=1e-6)

    # Round-trip optional Phase 4 aerosol/NR fields on Met3D
    n_nr = 2
    aero_vd = AeroState.zeros(aero_table, (ny, nx), floor=1e-3)
    aero_bcon = AeroBcon.from_interior(loader.init_state.aero)
    nr_bcon = HadvBcon.from_interior(jnp.ones((nz, ny, nx, n_nr)), met0.rhoj)
    met_full = Met3D(
        **{
            **{f: getattr(met0, f) for f in Met3D.__dataclass_fields__},
            "aero_vd": aero_vd,
            "aero_bcon": aero_bcon,
            "nr_vd": jnp.full((ny, nx, n_nr), 2e-3),
            "nr_emis": jnp.full((ny, nx, n_nr), 1e-6),
            "nr_bcon": nr_bcon,
        }
    )
    p4_path = save_hourly_met_bundle(tmp_path / "p4.npz", met_full)
    met_loaded = load_hourly_met_bundle(p4_path, n_spc=len(species))
    assert met_loaded.aero_vd is not None
    assert met_loaded.aero_bcon is not None
    assert met_loaded.nr_vd is not None
    assert met_loaded.nr_emis is not None
    assert met_loaded.nr_bcon is not None
    np.testing.assert_allclose(
        np.asarray(met_loaded.aero_bcon.west.mass),
        np.asarray(aero_bcon.west.mass),
        rtol=1e-6,
    )
