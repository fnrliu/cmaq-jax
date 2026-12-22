"""Unit tests for observation operators, padding, readers, and time matching (Tests 5–8, §6)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.obs.batch import (
    ObsBundleLoader,
    load_obs_hour_npz,
    pad_obs_batch,
    save_obs_hour_npz,
    validate_obs_bundle_compatibility,
    write_obs_bundle_manifest,
)
from cmaq_jax.obs.cost import obs_batch_cost
from cmaq_jax.obs.grid_map import LCCProjection
from cmaq_jax.obs.operators import apply_aod, apply_cris_log, apply_linear, apply_point
from cmaq_jax.obs.readers.aqs import (
    aqs_local_to_utc_epoch,
    build_aqs_hourly_operators,
    map_utc_to_model_hour,
    read_aqs_csv_file,
)
from cmaq_jax.obs.readers.tropomi import (
    TROPOMINO2Pixels,
    build_tropomi_no2_hour_operator,
    compute_tropomi_no2_ak_trop,
    read_tropomi_no2_file,
)
from cmaq_jax.obs.vertical import (
    GRAV,
    M_AIR_KG_MOL,
    build_pressure_overlap_matrix,
    compute_interface_pressures,
    partial_column_mol_m2,
    tm5_pressure_edges,
)

jax.config.update("jax_enable_x64", True)


def _small_proj(ny: int = 8, nx: int = 8) -> LCCProjection:
    return LCCProjection(
        p_alp=33.0,
        p_bet=45.0,
        p_gam=-97.0,
        xcent=-97.0,
        ycent=40.0,
        xorig=792_000.0,
        yorig=-1_080_000.0,
        xcell=12_000.0,
        ycell=12_000.0,
        ny=ny,
        nx=nx,
    )


def test_5_tropomi_kernel_sanity_and_apriori_recovery() -> None:
    """Validation Test 5 (§6.5): A_trop=1 gives tropospheric column; operator on x_a gives x_a column."""
    proj = _small_proj(ny=8, nx=8)
    nz, ny, nx = 10, proj.ny, proj.nx
    vgtop = 5_000.0
    psfc = 100_000.0

    # Model pressure grid and consistent hydrostatic air mass
    p_edges_1d = np.linspace(psfc, vgtop, nz + 1)
    m_1d = (p_edges_1d[:-1] - p_edges_1d[1:]) / GRAV
    air_mass_3d = np.broadcast_to(m_1d[:, None, None], (nz, ny, nx)).copy()
    p_edges_3d = np.broadcast_to(p_edges_1d[:, None, None], (nz + 1, ny, nx)).copy()

    # Retrieval TM5 layers aligned with model interfaces up to vgtop + 2 stratospheric layers above
    ret_edges = np.concatenate([p_edges_1d, [2_500.0, 500.0]])
    n_ret = ret_edges.size - 1
    tm5_a = np.stack([ret_edges[:-1], ret_edges[1:]], axis=1)
    tm5_b = np.zeros_like(tm5_a)
    l_tp = 6  # 0-based inclusive -> layers 0..6 are tropospheric (7 layers)

    # Single pixel covering cell (j=4, i=4) exactly
    j0, i0 = 4, 4
    xc = proj.xorig + np.array([i0, i0 + 1, i0 + 1, i0], dtype=np.float64) * proj.xcell
    yc = proj.yorig + np.array([j0, j0, j0 + 1, j0 + 1], dtype=np.float64) * proj.ycell
    lat_c, lon_c = proj.xy_to_latlon(xc, yc)
    lat_m, lon_m = proj.xy_to_latlon(
        proj.xorig + (i0 + 0.5) * proj.xcell,
        proj.yorig + (j0 + 0.5) * proj.ycell,
    )

    # Part A: A_trop = 1 in every tropospheric layer (ak_total = amf_trop / amf_total = 0.5)
    amf_trop = 1.2
    amf_total = 2.4
    ak_unit_trop = np.full((1, n_ret), amf_trop / amf_total, dtype=np.float64)
    ak_trop_check = compute_tropomi_no2_ak_trop(ak_unit_trop[0], amf_total, amf_trop, l_tp)
    np.testing.assert_allclose(ak_trop_check[: l_tp + 1], 1.0, rtol=1.0e-14)
    np.testing.assert_array_equal(ak_trop_check[l_tp + 1 :], 0.0)

    pix_unit = TROPOMINO2Pixels(
        y=np.array([5.0e-5]),
        precision=np.array([5.0e-6]),
        ak_total=ak_unit_trop,
        amf_trop=np.array([amf_trop]),
        amf_total=np.array([amf_total]),
        tropopause_idx=np.array([l_tp], dtype=np.int32),
        tm5_a=tm5_a,
        tm5_b=tm5_b,
        surface_pressure=np.array([psfc]),
        qa_value=np.array([1.0]),
        lat=np.array([lat_m]),
        lon=np.array([lon_m]),
        lat_corners=lat_c[None, :],
        lon_corners=lon_c[None, :],
        time_utc=np.array([1_656_698_400.0]),
    )
    op_unit = build_tropomi_no2_hour_operator(
        pix_unit,
        proj=proj,
        air_mass_3d=air_mass_3d,
        p_edges_3d=p_edges_3d,
        no2_species_idx=0,
        footprint="subsample",
        subsample_n=5,
        boundary_cells=1,
        superobs=False,
    )
    batch_unit, _ = pad_obs_batch(
        y=op_unit["y"],
        sigma=op_unit["sigma"],
        row=op_unit["row"],
        flat_idx=op_unit["flat_idx"],
        w=op_unit["w"],
        n_obs_max=1,
        n_nnz_max=max(1, op_unit["row"].size),
        product="tropomi_no2",
        species_index=0,
        field_source="aconc",
        operator_kind="linear",
    )

    rng = np.random.default_rng(11)
    no2_field = rng.uniform(1.0e-4, 5.0e-3, size=(nz, ny, nx))  # [ppmV]
    h_unit = apply_linear(jnp.asarray(no2_field), batch_unit)
    # Exact tropospheric partial column in cell (j0, i0) across layers 0..l_tp
    c_cell = partial_column_mol_m2(no2_field[:, j0, i0], air_mass_3d[:, j0, i0])
    expected_trop_col = float(np.sum(c_cell[: l_tp + 1]))
    np.testing.assert_allclose(float(h_unit[0]), expected_trop_col, rtol=1.0e-13)

    # Part B: A-priori profile recovery: A_l = m_l / M_total, M_trop = sum(m_l * x_a) / sum(x_a)
    box_amf = np.linspace(0.6, 2.8, n_ret)
    x_a_col = np.zeros(n_ret, dtype=np.float64)
    x_a_col[: nz] = np.geomspace(2.0e-5, 1.0e-6, nz)  # partial column [mol m^-2]
    x_a_col[nz:] = 5.0e-7
    m_trop_xa = float(np.sum(box_amf[: l_tp + 1] * x_a_col[: l_tp + 1]) / np.sum(x_a_col[: l_tp + 1]))
    m_total_xa = float(np.sum(box_amf * x_a_col) / np.sum(x_a_col))
    ak_xa = (box_amf / m_total_xa)[None, :]

    pix_xa = TROPOMINO2Pixels(
        y=np.array([float(np.sum(x_a_col[: l_tp + 1]))]),
        precision=np.array([5.0e-6]),
        ak_total=ak_xa,
        amf_trop=np.array([m_trop_xa]),
        amf_total=np.array([m_total_xa]),
        tropopause_idx=np.array([l_tp], dtype=np.int32),
        tm5_a=tm5_a,
        tm5_b=tm5_b,
        surface_pressure=np.array([psfc]),
        qa_value=np.array([1.0]),
        lat=np.array([lat_m]),
        lon=np.array([lon_m]),
        lat_corners=lat_c[None, :],
        lon_corners=lon_c[None, :],
        time_utc=np.array([1_656_698_400.0]),
    )
    op_xa = build_tropomi_no2_hour_operator(
        pix_xa,
        proj=proj,
        air_mass_3d=air_mass_3d,
        p_edges_3d=p_edges_3d,
        no2_species_idx=0,
        footprint="center",
        boundary_cells=1,
        superobs=False,
    )
    batch_xa, _ = pad_obs_batch(
        y=op_xa["y"],
        sigma=op_xa["sigma"],
        row=op_xa["row"],
        flat_idx=op_xa["flat_idx"],
        w=op_xa["w"],
        n_obs_max=1,
        n_nnz_max=max(1, op_xa["row"].size),
        product="tropomi_no2",
        species_index=0,
        field_source="aconc",
        operator_kind="linear",
    )
    # Convert x_a_col [mol m^-2] back to model mixing ratio [ppmV]
    no2_xa_3d = np.zeros((nz, ny, nx), dtype=np.float64)
    no2_xa_3d[:, j0, i0] = x_a_col[:nz] * M_AIR_KG_MOL / (1.0e-6 * m_1d)
    h_xa = apply_linear(jnp.asarray(no2_xa_3d), batch_xa)
    np.testing.assert_allclose(float(h_xa[0]), float(np.sum(x_a_col[: l_tp + 1])), rtol=1.0e-13)


def test_5b_tropomi_netcdf_reader_qa_and_variables(tmp_path: Path) -> None:
    """Synthetic S5P L2 NO2 NetCDF-4 file round-trip verifying group paths, QA filter, and time."""
    netCDF4 = pytest.importorskip("netCDF4")
    nc_path = tmp_path / "S5P_RPRO_L2__NO2____20220701T180000.nc"
    n_scan, n_pix, n_layer = 2, 3, 5
    with netCDF4.Dataset(str(nc_path), "w") as ds:
        prod = ds.createGroup("PRODUCT")
        prod.createDimension("time", 1)
        prod.createDimension("scanline", n_scan)
        prod.createDimension("ground_pixel", n_pix)
        prod.createDimension("layer", n_layer)
        prod.createDimension("vertices", 2)
        prod.createDimension("corner", 4)

        v_time = prod.createVariable("time", "f8", ("time",))
        v_time.units = "seconds since 2010-01-01 00:00:00"
        t_ref_2010 = datetime(2010, 1, 1, tzinfo=timezone.utc).timestamp()
        t_20220701_00 = datetime(2022, 7, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
        v_time[:] = [t_20220701_00 - t_ref_2010]

        v_dt = prod.createVariable("delta_time", "f8", ("time", "scanline"))
        v_dt.units = "milliseconds"
        # Scanline 0 at 18:15 UTC, scanline 1 at 18:45 UTC
        v_dt[0, :] = [18.25 * 3600.0 * 1000.0, 18.75 * 3600.0 * 1000.0]

        prod.createVariable("latitude", "f4", ("time", "scanline", "ground_pixel"))[0] = np.full((n_scan, n_pix), 34.0)
        prod.createVariable("longitude", "f4", ("time", "scanline", "ground_pixel"))[0] = np.full((n_scan, n_pix), -84.0)
        prod.createVariable("nitrogendioxide_tropospheric_column", "f4", ("time", "scanline", "ground_pixel"))[0] = 4.0e-5
        prod.createVariable("nitrogendioxide_tropospheric_column_precision", "f4", ("time", "scanline", "ground_pixel"))[0] = 8.0e-6
        prod.createVariable("averaging_kernel", "f4", ("time", "scanline", "ground_pixel", "layer"))[0] = 0.5
        prod.createVariable("air_mass_factor_troposphere", "f4", ("time", "scanline", "ground_pixel"))[0] = 1.0
        prod.createVariable("air_mass_factor_total", "f4", ("time", "scanline", "ground_pixel"))[0] = 2.0
        prod.createVariable("tm5_tropopause_layer_index", "i4", ("time", "scanline", "ground_pixel"))[0] = 3

        edges = np.linspace(100_000.0, 10_000.0, n_layer + 1)
        prod.createVariable("tm5_constant_a", "f4", ("layer", "vertices"))[:] = np.stack([edges[:-1], edges[1:]], axis=1)
        prod.createVariable("tm5_constant_b", "f4", ("layer", "vertices"))[:] = 0.0

        # 4 pixels pass qa >= 0.75, 2 pixels fail (qa = 0.5 and 0.1)
        qa = np.array([[0.9, 0.8, 0.5], [0.75, 0.1, 1.0]], dtype=np.float32)
        prod.createVariable("qa_value", "f4", ("time", "scanline", "ground_pixel"))[0] = qa

        sup = prod.createGroup("SUPPORT_DATA")
        geo = sup.createGroup("GEOLOCATIONS")
        geo.createVariable("latitude_bounds", "f4", ("time", "scanline", "ground_pixel", "corner"))[0] = 34.0
        geo.createVariable("longitude_bounds", "f4", ("time", "scanline", "ground_pixel", "corner"))[0] = -84.0
        inp = sup.createGroup("INPUT_DATA")
        inp.createVariable("surface_pressure", "f4", ("time", "scanline", "ground_pixel"))[0] = 100_000.0

    pix = read_tropomi_no2_file(nc_path, qa_min=0.75)
    assert pix.n_total_raw == 6
    assert pix.n_qa_rejected == 2
    assert pix.y.size == 4
    assert pix.precision_var == "PRODUCT/nitrogendioxide_tropospheric_column_precision"
    np.testing.assert_allclose(pix.precision, 8.0e-6, rtol=1.0e-6)
    expected_h18 = datetime(2022, 7, 1, 18, 0, 0, tzinfo=timezone.utc).timestamp()
    np.testing.assert_allclose(pix.time_utc[0], expected_h18 + 900.0, atol=1.0e-3)
    np.testing.assert_allclose(pix.time_utc[-1], expected_h18 + 2700.0, atol=1.0e-3)

    # When DETAILED_RESULTS/nitrogendioxide_tropospheric_column_precision_kernel is present, prefer it
    with netCDF4.Dataset(str(nc_path), "a") as ds:
        det = ds.groups["PRODUCT"].groups["SUPPORT_DATA"].createGroup("DETAILED_RESULTS")
        det.createVariable(
            "nitrogendioxide_tropospheric_column_precision_kernel",
            "f4",
            ("time", "scanline", "ground_pixel"),
        )[0] = 5.5e-6

    pix_kern = read_tropomi_no2_file(nc_path, qa_min=0.75)
    assert (
        pix_kern.precision_var
        == "PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/nitrogendioxide_tropospheric_column_precision_kernel"
    )
    np.testing.assert_allclose(pix_kern.precision, 5.5e-6, rtol=1.0e-6)

    # Actual S5P RPRO v2.4.0 location: PRODUCT/nitrogendioxide_tropospheric_column_precision_kernel
    with netCDF4.Dataset(str(nc_path), "a") as ds:
        ds.groups["PRODUCT"].createVariable(
            "nitrogendioxide_tropospheric_column_precision_kernel",
            "f4",
            ("time", "scanline", "ground_pixel"),
        )[0] = 4.2e-6

    pix_prod_kern = read_tropomi_no2_file(nc_path, qa_min=0.75)
    assert (
        pix_prod_kern.precision_var
        == "PRODUCT/nitrogendioxide_tropospheric_column_precision_kernel"
    )
    np.testing.assert_allclose(pix_prod_kern.precision, 4.2e-6, rtol=1.0e-6)


def test_6_linearity_of_linear_point_and_aod_operators() -> None:
    """Validation Test 6 (§6.6): H(a*x1 + b*x2) = a*H(x1) + b*H(x2) to 1e-12."""
    rng = np.random.default_rng(123)
    nz, ny, nx = 5, 4, 4
    x1 = jnp.asarray(rng.uniform(0.0, 1.0, size=(nz, ny, nx)))
    x2 = jnp.asarray(rng.uniform(0.0, 1.0, size=(nz, ny, nx)))
    a, b = 2.7, -1.35

    # Linear 3D operator (covers TROPOMI NO2/HCHO, TEMPO)
    row = np.array([0, 0, 0, 1, 1, 2], dtype=np.int32)
    flat_idx = np.array([0, 17, 35, 5, 22, 63], dtype=np.int32)
    w = rng.uniform(0.1, 2.5, size=6)
    batch_lin, _ = pad_obs_batch(
        y=np.ones(3),
        sigma=np.ones(3),
        row=row,
        flat_idx=flat_idx,
        w=w,
        n_obs_max=5,
        n_nnz_max=10,
        product="tropomi_no2",
        species_index=0,
        field_source="aconc",
        operator_kind="linear",
    )
    lhs = apply_linear(a * x1 + b * x2, batch_lin)
    rhs = a * apply_linear(x1, batch_lin) + b * apply_linear(x2, batch_lin)
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-12, atol=1.0e-12)

    # Surface point bilinear operator (P1)
    batch_pt, _ = pad_obs_batch(
        y=np.ones(2),
        sigma=np.ones(2),
        row=np.array([0, 0, 0, 0, 1], dtype=np.int32),
        flat_idx=np.array([0, 1, 4, 5, 10], dtype=np.int32),
        w=np.array([250.0, 250.0, 250.0, 250.0, 1000.0]),
        n_obs_max=4,
        n_nnz_max=8,
        product="surface_aqs_O3",
        species_index=0,
        field_source="aconc",
        operator_kind="point",
    )
    lhs_pt = apply_point(a * x1 + b * x2, batch_pt)
    rhs_pt = a * apply_point(x1, batch_pt) + b * apply_point(x2, batch_pt)
    np.testing.assert_allclose(lhs_pt, rhs_pt, rtol=1.0e-12, atol=1.0e-12)

    # 2D AOD operator (P5)
    aod1 = jnp.asarray(rng.uniform(0.0, 1.0, size=(ny, nx)))
    aod2 = jnp.asarray(rng.uniform(0.0, 1.0, size=(ny, nx)))
    batch_aod, _ = pad_obs_batch(
        y=np.ones(2),
        sigma=np.ones(2),
        row=np.array([0, 0, 1], dtype=np.int32),
        flat_idx=np.array([2, 3, 9], dtype=np.int32),
        w=np.array([0.4, 0.6, 1.0]),
        n_obs_max=3,
        n_nnz_max=6,
        product="aod",
        species_index=-1,
        field_source="aod_550",
        operator_kind="aod",
    )
    lhs_aod = apply_aod(a * aod1 + b * aod2, batch_aod)
    rhs_aod = a * apply_aod(aod1, batch_aod) + b * apply_aod(aod2, batch_aod)
    np.testing.assert_allclose(lhs_aod, rhs_aod, rtol=1.0e-12, atol=1.0e-12)


def test_7_padding_invariance_cost_and_gradient() -> None:
    """Validation Test 7 (§6.7): two different padding sizes give identical cost and gradient."""
    rng = np.random.default_rng(77)
    field = jnp.asarray(rng.uniform(0.01, 0.2, size=(4, 3, 3)))
    y = np.array([12.0, 25.0])
    sigma = np.array([2.0, 3.5])
    row = np.array([0, 0, 1, 1], dtype=np.int32)
    flat_idx = np.array([0, 9, 4, 13], dtype=np.int32)
    w = np.array([150.0, 350.0, 200.0, 400.0])

    b_small, _ = pad_obs_batch(
        y=y, sigma=sigma, row=row, flat_idx=flat_idx, w=w,
        n_obs_max=2, n_nnz_max=4,
        product="tropomi_no2", species_index=0, field_source="aconc", operator_kind="linear",
    )
    b_large, _ = pad_obs_batch(
        y=y, sigma=sigma, row=row, flat_idx=flat_idx, w=w,
        n_obs_max=11, n_nnz_max=37,
        product="tropomi_no2", species_index=0, field_source="aconc", operator_kind="linear",
    )

    def loss_lin(f, b):
        return obs_batch_cost(apply_linear(f, b), b)

    v_s, g_s = jax.value_and_grad(loss_lin)(field, b_small)
    v_l, g_l = jax.value_and_grad(loss_lin)(field, b_large)
    np.testing.assert_allclose(v_s, v_l, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(g_s, g_l, rtol=0.0, atol=1.0e-15)

    # All-padding empty hour gives exact 0 cost and 0 gradient
    b_empty, _ = pad_obs_batch(
        y=np.zeros((0,)), sigma=np.zeros((0,)),
        row=np.zeros((0,), dtype=np.int32), flat_idx=np.zeros((0,), dtype=np.int32), w=np.zeros((0,)),
        n_obs_max=11, n_nnz_max=37,
        product="tropomi_no2", species_index=0, field_source="aconc", operator_kind="linear",
    )
    v_e, g_e = jax.value_and_grad(loss_lin)(field, b_empty)
    assert float(v_e) == 0.0
    np.testing.assert_array_equal(g_e, 0.0)

    # CrIS log-space operator padding invariance
    n_lev = 3
    row_c = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    fi_c = np.array([0, 9, 18, 1, 10, 19], dtype=np.int32)
    w_c = np.full(6, 1000.0)
    ln_xa = np.log(np.array([[1.0, 0.5, 0.2], [2.0, 1.0, 0.4]]))
    ak = np.broadcast_to(np.eye(n_lev)[None, :, :] * 0.7, (2, n_lev, n_lev)).copy()
    col_w = np.full((2, n_lev), 1.0 / n_lev)

    bc_small, _ = pad_obs_batch(
        y=np.array([0.5, 1.2]), sigma=np.array([0.3, 0.4]),
        row=row_c, flat_idx=fi_c, w=w_c,
        cris_ln_xa=ln_xa, cris_ak=ak, cris_col_w=col_w,
        n_obs_max=2, n_nnz_max=6,
        product="cris_nh3", species_index=0, field_source="aconc", operator_kind="cris_log",
    )
    bc_large, _ = pad_obs_batch(
        y=np.array([0.5, 1.2]), sigma=np.array([0.3, 0.4]),
        row=row_c, flat_idx=fi_c, w=w_c,
        cris_ln_xa=ln_xa, cris_ak=ak, cris_col_w=col_w,
        n_obs_max=9, n_nnz_max=25,
        product="cris_nh3", species_index=0, field_source="aconc", operator_kind="cris_log",
    )

    def loss_cris(f, b):
        return obs_batch_cost(apply_cris_log(f, b), b)

    vc_s, gc_s = jax.value_and_grad(loss_cris)(field, bc_small)
    vc_l, gc_l = jax.value_and_grad(loss_cris)(field, bc_large)
    np.testing.assert_allclose(vc_s, vc_l, rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(gc_s, gc_l, rtol=0.0, atol=1.0e-15)


def test_8_aqs_time_matching_and_unit_conversion(tmp_path: Path) -> None:
    """Validation Test 8 (§4.5 / §6.8): 14:00 LST at GMT-5 maps to model hour starting 19:00 UTC."""
    t0_utc = datetime(2022, 7, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    hour_starts = t0_utc + np.arange(48, dtype=np.float64) * 3600.0

    # Direct conversion check: 2022-07-01 14:00 LST at GMT-5 -> 2022-07-01 19:00 UTC (hour 19)
    t_obs = aqs_local_to_utc_epoch("2022-07-01", "14:00", -5.0)
    expected_19utc = datetime(2022, 7, 1, 19, 0, 0, tzinfo=timezone.utc).timestamp()
    assert t_obs == expected_19utc
    h_mapped = int(map_utc_to_model_hour(t_obs, hour_starts))
    assert h_mapped == 19

    # Date rollover: 2022-07-01 21:00 LST at GMT-5 -> 2022-07-02 02:00 UTC (hour 26)
    t_roll = aqs_local_to_utc_epoch("2022-07-01", "21:00", -5.0)
    assert int(map_utc_to_model_hour(t_roll, hour_starts)) == 26

    # Satellite overpass at 18:37:12 UTC -> floor((t - t0)/3600) = hour 18
    t_sat = datetime(2022, 7, 1, 18, 37, 12, tzinfo=timezone.utc).timestamp()
    assert int(map_utc_to_model_hour(t_sat, hour_starts)) == 18

    # End-to-end AQS CSV reader (both GMT Offset form and Date GMT form) + CO ppm -> ppb conversion
    proj = _small_proj(ny=8, nx=8)
    lat_c, lon_c = proj.xy_to_latlon(proj.xorig + 4.5 * proj.xcell, proj.yorig + 4.5 * proj.ycell)
    csv_path = tmp_path / "hourly_aqs.csv"
    csv_path.write_text(
        "State Code,County Code,Site Num,Parameter Code,POC,Latitude,Longitude,Date Local,Time Local,GMT Offset,Sample Measurement,Units of Measure\n"
        f"13,121,0055,44201,1,{lat_c:.6f},{lon_c:.6f},2022-07-01,14:00,-5,0.055,Parts per million\n"
        f"13,121,0055,42101,1,{lat_c:.6f},{lon_c:.6f},2022-07-01,14:00,-5,0.420,Parts per million\n"
        f"13,121,0055,42602,1,{lat_c:.6f},{lon_c:.6f},2022-07-01,14:00,-5,12.5,Parts per billion\n"
        f"13,121,0055,88101,1,{lat_c:.6f},{lon_c:.6f},2022-07-01,14:00,-5,9.3,Micrograms/cubic meter (LC)\n",
        encoding="utf-8",
    )
    recs, stats = read_aqs_csv_file(csv_path, species=("O3", "CO", "NO2", "PM25"))
    assert stats["rows_accepted"] == 4
    by_sp = {r.species: r for r in recs}
    np.testing.assert_allclose(by_sp["O3"].value, 55.0)
    np.testing.assert_allclose(by_sp["CO"].value, 420.0)
    np.testing.assert_allclose(by_sp["NO2"].value, 12.5)
    np.testing.assert_allclose(by_sp["PM25"].value, 9.3)
    for r in recs:
        assert int(map_utc_to_model_hour(r.time_utc, hour_starts)) == 19

    ops = build_aqs_hourly_operators(
        recs,
        proj=proj,
        hour_start_epochs=hour_starts,
        species_list=("O3", "CO", "PM25"),
        species_index_map={"O3": 0, "CO": 1, "NO2": 2},
        horizontal="nearest",
        boundary_cells=1,
    )
    assert ops["surface_aqs_O3"][19]["y"].tolist() == [55.0]
    assert ops["surface_aqs_CO"][19]["y"].tolist() == [420.0]
    assert ops["surface_aqs_PM25"][19]["y"].tolist() == [9.3]
    assert ops["surface_aqs_O3"][18]["y"].size == 0

    # Collocated POC averaging & dropping values strictly below -abs_floor
    csv_poc = tmp_path / "hourly_aqs_poc.csv"
    csv_poc.write_text(
        "State Code,County Code,Site Num,Parameter Code,POC,Latitude,Longitude,Date GMT,Time GMT,Sample Measurement,Units of Measure\n"
        # Two collocated PM2.5 POCs at same site-hour (10.0 and 14.0 -> avg 12.0), plus one invalid -1.5 (< -1.0 floor) dropped
        f"13,121,0055,88101,1,{lat_c:.6f},{lon_c:.6f},2022-07-01,19:00,10.0,Micrograms/cubic meter (LC)\n"
        f"13,121,0055,88101,2,{lat_c:.6f},{lon_c:.6f},2022-07-01,19:00,14.0,Micrograms/cubic meter (LC)\n"
        f"13,121,0055,88101,3,{lat_c:.6f},{lon_c:.6f},2022-07-01,19:00,-1.5,Micrograms/cubic meter (LC)\n"
        # Small negative within [-abs_floor, 0) for SO2 (abs_floor=0.5) is kept, while -0.8 is dropped
        f"13,121,0055,42401,1,{lat_c:.6f},{lon_c:.6f},2022-07-01,19:00,-0.4,Parts per billion\n"
        f"13,121,0055,42401,2,{lat_c:.6f},{lon_c:.6f},2022-07-01,19:00,-0.8,Parts per billion\n",
        encoding="utf-8",
    )
    recs_poc, _ = read_aqs_csv_file(csv_poc, species=("PM25", "SO2"))
    ops_poc = build_aqs_hourly_operators(
        recs_poc,
        proj=proj,
        hour_start_epochs=hour_starts,
        species_list=("PM25", "SO2"),
        species_index_map={"SO2": 0},
        horizontal="nearest",
        boundary_cells=1,
    )
    assert ops_poc["surface_aqs_PM25"][19]["y"].tolist() == [12.0]
    assert ops_poc["surface_aqs_PM25"][19]["n_pixels"].tolist() == [2]
    assert ops_poc["surface_aqs_PM25"][19]["site_id"].tolist() == ["13-121-0055"]
    np.testing.assert_allclose(ops_poc["surface_aqs_SO2"][19]["y"], [-0.4])
    assert ops_poc["surface_aqs_SO2"][19]["n_pixels"].tolist() == [1]


def test_obs_bundle_save_load_and_manifest_mismatch_rejection(tmp_path: Path) -> None:
    """ObsBundleLoader refuses an obs bundle built for a different model bundle (§4.3)."""
    model_dir = tmp_path / "model_bundle"
    model_dir.mkdir()
    np.savez(
        model_dir / "grid.npz",
        dx1=np.asarray(12_000.0),
        dx2=np.asarray(12_000.0),
        x3face=np.array([1.0, 0.5, 0.0]),
        gdnam=np.asarray("12SE1"),
        sdate=np.asarray(2022182, dtype=np.int32),
        stime=np.asarray(0, dtype=np.int32),
        n_hours=np.asarray(2, dtype=np.int32),
        mech_name=np.asarray("cb6r5_ae7_aq"),
    )
    (model_dir / "BUNDLE_MANIFEST.txt").write_text("manifest v1\n", encoding="utf-8")

    obs_dir = tmp_path / "obs_bundle"
    b, m = pad_obs_batch(
        y=np.array([40.0]), sigma=np.array([4.0]),
        row=np.array([0], dtype=np.int32), flat_idx=np.array([0], dtype=np.int32), w=np.array([1000.0]),
        n_obs_max=1, n_nnz_max=1,
        product="surface_aqs_O3", species_index=0, field_source="aconc", operator_kind="point",
        units="ppbV", is_surface=True,
    )
    for h in range(2):
        save_obs_hour_npz(obs_dir / "surface_aqs_O3" / f"hour_{h:04d}.npz", b, m)

    write_obs_bundle_manifest(
        obs_dir,
        model_bundle_dir=model_dir,
        grid_meta={"gdnam": "12SE1", "sdate": 2022182, "stime": 0, "mech_name": "cb6r5_ae7_aq"},
        grid_shape=(2, 4, 4),
        n_hours=2,
        products_info=[
            {
                "product": "surface_aqs_O3",
                "type": "surface_aqs",
                "units": "ppbV",
                "counts_per_hour": [1, 1],
                "n_obs_max": 1,
                "n_nnz_max": 1,
                "weight": 1.0,
            }
        ],
    )

    # Matching bundle loads cleanly
    loader = ObsBundleLoader(obs_dir, model_bundle_dir=model_dir, expected_grid_shape=(2, 4, 4))
    assert loader.products == ("surface_aqs_O3",)
    batches_h0 = loader.load_hour_batches(0)
    assert len(batches_h0) == 1
    np.testing.assert_allclose(batches_h0[0].y, [40.0])

    # Different model bundle (changed sdate / manifest) is rejected
    bad_model = tmp_path / "other_model"
    bad_model.mkdir()
    np.savez(
        bad_model / "grid.npz",
        dx1=np.asarray(12_000.0),
        dx2=np.asarray(12_000.0),
        x3face=np.array([1.0, 0.5, 0.0]),
        gdnam=np.asarray("12SE1"),
        sdate=np.asarray(2022185, dtype=np.int32),
        stime=np.asarray(0, dtype=np.int32),
        n_hours=np.asarray(2, dtype=np.int32),
    )
    (bad_model / "BUNDLE_MANIFEST.txt").write_text("manifest v2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible"):
        validate_obs_bundle_compatibility(obs_dir, bad_model)


def test_preprocess_obs_cli_and_yaml_config_parsing(tmp_path: Path) -> None:
    """End-to-end YAML-only preprocess_obs.py and config.py observations: / objective: obs checks."""
    import importlib.util
    import json

    netCDF4 = pytest.importorskip("netCDF4")

    # 1. Create a tiny synthetic model bundle (nz=4, ny=8, nx=8, 2 hours)
    proj = _small_proj(ny=8, nx=8)
    nz, ny, nx = 4, proj.ny, proj.nx
    model_dir = tmp_path / "model_bundle"
    (model_dir / "hourly").mkdir(parents=True)
    lat_c, lon_c = proj.cell_center_latlon()
    x3face = np.linspace(1.0, 0.0, nz + 1)
    vgtop = 5_000.0
    psfc = np.full((ny, nx), 100_000.0, dtype=np.float64)
    p_edges_1d = np.linspace(100_000.0, vgtop, nz + 1)
    m_1d = (p_edges_1d[:-1] - p_edges_1d[1:]) / GRAV
    dz_1d = np.array([100.0, 500.0, 2000.0, 6000.0])
    zf = np.broadcast_to(np.cumsum(dz_1d)[:, None, None], (nz, ny, nx)).copy()
    airdens = np.broadcast_to((m_1d / dz_1d)[:, None, None], (nz, ny, nx)).copy()
    rhoj = np.broadcast_to((m_1d / np.abs(np.diff(x3face)))[:, None, None], (nz, ny, nx)).copy()
    pres = np.broadcast_to(
        (0.5 * (p_edges_1d[:-1] + p_edges_1d[1:]) / 101_325.0)[:, None, None], (nz, ny, nx)
    ).copy()

    np.savez(
        model_dir / "grid.npz",
        dx1=np.asarray(proj.xcell),
        dx2=np.asarray(proj.ycell),
        x3face=x3face,
        lat=lat_c.astype(np.float32),
        lon=lon_c.astype(np.float32),
        gdtyp=np.asarray(2, dtype=np.int32),
        p_alp=np.asarray(proj.p_alp),
        p_bet=np.asarray(proj.p_bet),
        p_gam=np.asarray(proj.p_gam),
        xcent=np.asarray(proj.xcent),
        ycent=np.asarray(proj.ycent),
        xorig=np.asarray(proj.xorig),
        yorig=np.asarray(proj.yorig),
        xcell=np.asarray(proj.xcell),
        ycell=np.asarray(proj.ycell),
        vgtop=np.asarray(vgtop),
        gdnam=np.asarray("TEST_OBS"),
        mech_name=np.asarray("cb6r5_ae7_aq"),
        sdate=np.asarray(2022182, dtype=np.int32),
        stime=np.asarray(180000, dtype=np.int32),
        tstep=np.asarray(10000, dtype=np.int32),
        n_hours=np.asarray(2, dtype=np.int32),
        hour_jdate=np.asarray([2022182, 2022182], dtype=np.int32),
        hour_jtime=np.asarray([180000, 190000], dtype=np.int32),
        species_names=np.asarray(["O3", "NO2", "CO", "SO2"], dtype=str),
    )
    (model_dir / "BUNDLE_MANIFEST.txt").write_text("synthetic model bundle manifest\n", encoding="utf-8")
    for h in range(2):
        np.savez(
            model_dir / "hourly" / f"hour_{h:04d}.npz",
            temp=np.full((nz, ny, nx), 295.0, dtype=np.float32),
            pres=pres.astype(np.float32),
            zf=zf.astype(np.float32),
            airdens=airdens.astype(np.float32),
            rhoj=rhoj.astype(np.float32),
            sgas_prsfc=psfc.astype(np.float32),
        )

    # 2. Synthetic AQS CSV (1 site at cell (4,4) in hour 19:00 UTC)
    aqs_dir = tmp_path / "raw_aqs"
    aqs_dir.mkdir()
    lat_s, lon_s = float(lat_c[4, 4]), float(lon_c[4, 4])
    (aqs_dir / "hourly_aqs.csv").write_text(
        "State Code,County Code,Site Num,Parameter Code,POC,Latitude,Longitude,Date Local,Time Local,GMT Offset,Sample Measurement,Units of Measure\n"
        f"13,121,0001,44201,1,{lat_s:.6f},{lon_s:.6f},2022-07-01,14:00,-5,0.060,Parts per million\n"
        f"13,121,0001,42602,1,{lat_s:.6f},{lon_s:.6f},2022-07-01,14:00,-5,15.0,Parts per billion\n",
        encoding="utf-8",
    )

    # 3. Synthetic TROPOMI NO2 NetCDF (2 pixels over cell (4,4) in hour 18:00 UTC -> 1 superob)
    trop_dir = tmp_path / "raw_tropomi"
    trop_dir.mkdir()
    nc_path = trop_dir / "S5P_TEST_NO2.nc"
    xc4 = proj.xorig + np.array([4.0, 5.0, 5.0, 4.0]) * proj.xcell
    yc4 = proj.yorig + np.array([4.0, 4.0, 5.0, 5.0]) * proj.ycell
    lat_b4, lon_b4 = proj.xy_to_latlon(xc4, yc4)
    with netCDF4.Dataset(str(nc_path), "w") as ds:
        prod = ds.createGroup("PRODUCT")
        prod.createDimension("time", 1)
        prod.createDimension("scanline", 1)
        prod.createDimension("ground_pixel", 2)
        prod.createDimension("layer", nz)
        prod.createDimension("vertices", 2)
        prod.createDimension("corner", 4)
        vt = prod.createVariable("time", "f8", ("time",))
        vt.units = "seconds since 2010-01-01 00:00:00"
        vt[:] = [
            datetime(2022, 7, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
            - datetime(2010, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
        ]
        vdt = prod.createVariable("delta_time", "f8", ("time", "scanline"))
        vdt.units = "milliseconds"
        vdt[0, 0] = 18.5 * 3600.0 * 1000.0  # 18:30 UTC -> hour 0 (18:00-19:00 UTC)
        prod.createVariable("latitude", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = lat_s
        prod.createVariable("longitude", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = lon_s
        prod.createVariable("nitrogendioxide_tropospheric_column", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = [4.0e-5, 6.0e-5]
        prod.createVariable("nitrogendioxide_tropospheric_column_precision", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = [1.0e-5, 1.0e-5]
        prod.createVariable("averaging_kernel", "f4", ("time", "scanline", "ground_pixel", "layer"))[0, 0, :, :] = 0.5
        prod.createVariable("air_mass_factor_troposphere", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = 1.0
        prod.createVariable("air_mass_factor_total", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = 2.0
        prod.createVariable("tm5_tropopause_layer_index", "i4", ("time", "scanline", "ground_pixel"))[0, 0, :] = nz - 1
        prod.createVariable("tm5_constant_a", "f4", ("layer", "vertices"))[:] = np.stack([p_edges_1d[:-1], p_edges_1d[1:]], axis=1)
        prod.createVariable("tm5_constant_b", "f4", ("layer", "vertices"))[:] = 0.0
        prod.createVariable("qa_value", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = [0.95, 0.90]
        sup = prod.createGroup("SUPPORT_DATA")
        geo = sup.createGroup("GEOLOCATIONS")
        geo.createVariable("latitude_bounds", "f4", ("time", "scanline", "ground_pixel", "corner"))[0, 0, :, :] = lat_b4
        geo.createVariable("longitude_bounds", "f4", ("time", "scanline", "ground_pixel", "corner"))[0, 0, :, :] = lon_b4
        inp = sup.createGroup("INPUT_DATA")
        inp.createVariable("surface_pressure", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = 100_000.0

    obs_dir = tmp_path / "obs_bundle"
    cfg_yaml = tmp_path / "obs_cfg.yaml"
    cfg_yaml.write_text(
        f"bundle_dir: {model_dir}\n"
        "observations:\n"
        f"  obs_bundle_dir: {obs_dir}\n"
        "  products:\n"
        "    - type: surface_aqs\n"
        f"      input_dir: {aqs_dir}\n"
        "      species: [O3, NO2]\n"
        "      horizontal: nearest\n"
        "      boundary_cells: 1\n"
        "      error: {rel: 0.1}\n"
        "    - type: tropomi_no2\n"
        f"      input_dir: {trop_dir}\n"
        "      qa_min: 0.75\n"
        "      footprint: subsample\n"
        "      subsample_n: 4\n"
        "      boundary_cells: 1\n"
        "      superobs: true\n"
        "      error: {rel_repr: 0.1}\n"
        "  write_obs_equiv: true\n",
        encoding="utf-8",
    )

    # Load and invoke scripts/preprocess_obs.py via YAML-only CLI
    spec_p = importlib.util.spec_from_file_location(
        "_preprocess_obs_mod", Path(__file__).resolve().parents[1] / "scripts" / "preprocess_obs.py"
    )
    mod_p = importlib.util.module_from_spec(spec_p)  # type: ignore[arg-type]
    spec_p.loader.exec_module(mod_p)  # type: ignore[union-attr]

    # Rejects unknown CLI flags (YAML-only ground rule 3)
    with pytest.raises(SystemExit):
        mod_p.main([str(cfg_yaml), "--qa-min", "0.5"])

    res = mod_p.main([str(cfg_yaml)])
    assert Path(res["manifest_path"]).is_file()
    assert Path(res["resolved_config_path"]).is_file()
    manifest_text = Path(res["manifest_path"]).read_text(encoding="utf-8")
    assert "hourly-mean ACONC" in manifest_text

    # Verify ObsBundleLoader loads all 3 products with uniform static shapes across hours
    loader = ObsBundleLoader(obs_dir, model_bundle_dir=model_dir, expected_grid_shape=(nz, ny, nx))
    assert set(loader.products) == {"surface_aqs_O3", "surface_aqs_NO2", "tropomi_no2"}
    b0 = loader.load_hour_batches(0)
    b1 = loader.load_hour_batches(1)
    for x0, x1 in zip(b0, b1):
        assert x0.y.shape == x1.y.shape
        assert x0.w.shape == x1.w.shape
    by_p0 = {b.product: b for b in b0}
    by_p1 = {b.product: b for b in b1}
    # TROPOMI had 2 pixels superobbed into 1 cell at hour 0 (18:30 UTC), 0 at hour 1
    assert int(np.sum(by_p0["tropomi_no2"].mask)) == 1
    assert int(np.sum(by_p1["tropomi_no2"].mask)) == 0
    np.testing.assert_allclose(by_p0["tropomi_no2"].y[0], 5.0e-5)
    # AQS had 1 site at hour 1 (19:00 UTC), 0 at hour 0
    assert int(np.sum(by_p0["surface_aqs_O3"].mask)) == 0
    assert int(np.sum(by_p1["surface_aqs_O3"].mask)) == 1
    np.testing.assert_allclose(by_p1["surface_aqs_O3"].y[0], 60.0)

    # Verify config.py parsing for `run:` with `observations:` and `objective: obs`
    spec_r = importlib.util.spec_from_file_location(
        "_run_12se1_mod", Path(__file__).resolve().parents[1] / "scripts" / "run_12se1_gpu.py"
    )
    mod_r = importlib.util.module_from_spec(spec_r)  # type: ignore[arg-type]
    spec_r.loader.exec_module(mod_r)  # type: ignore[union-attr]
    from cmaq_jax.config import load_config_namespace

    run_yaml = tmp_path / "run_obs.yaml"
    run_yaml.write_text(
        "run:\n"
        f"  bundle_dir: {model_dir}\n"
        f"  output_dir: {tmp_path / 'out'}\n"
        "  mode: adjoint\n"
        "  objective: obs\n"
        "  observations:\n"
        f"    obs_bundle_dir: {obs_dir}\n"
        "    write_obs_equiv: true\n",
        encoding="utf-8",
    )
    ns = load_config_namespace(run_yaml, mod_r.build_arg_parser(), section="run")
    assert ns.objective == "obs"
    assert ns.observations is not None
    assert ns.observations.obs_bundle_dir == obs_dir

    # Unknown key inside observations block is rejected
    bad_yaml = tmp_path / "bad_obs.yaml"
    bad_yaml.write_text(
        "run:\n"
        f"  bundle_dir: {model_dir}\n"
        f"  output_dir: {tmp_path / 'out'}\n"
        "  observations:\n"
        f"    obs_bundle_dir: {obs_dir}\n"
        "    bogus_key: 123\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key"):
        load_config_namespace(bad_yaml, mod_r.build_arg_parser(), section="run")


def test_p3_tropomi_hcho_kernel_apriori_linearity_and_reader(tmp_path: Path) -> None:
    """P3 TROPOMI HCHO: A=1 recovery, a-priori recovery via offset, affine linearity, NetCDF reader, and CLI."""
    import importlib.util

    netCDF4 = pytest.importorskip("netCDF4")

    from cmaq_jax.obs.batch import ObservationsConfig
    from cmaq_jax.obs.readers.tropomi import (
        TROPOMIHCHOPixels,
        build_tropomi_hcho_hour_operator,
        compute_tropomi_hcho_ak_and_offset,
        read_tropomi_hcho_file,
    )

    proj = _small_proj(ny=8, nx=8)
    nz, ny, nx = 5, proj.ny, proj.nx
    p_edges_1d = np.array([100_000.0, 85_000.0, 65_000.0, 40_000.0, 20_000.0, 5_000.0])
    m_1d = (p_edges_1d[:-1] - p_edges_1d[1:]) / GRAV
    air_mass_3d = np.broadcast_to(m_1d[:, None, None], (nz, ny, nx)).copy()
    p_edges_3d = np.broadcast_to(p_edges_1d[:, None, None], (nz + 1, ny, nx)).copy()

    # Exact cell (4, 4) footprint
    xc = proj.xorig + np.array([4.0, 5.0, 5.0, 4.0]) * proj.xcell
    yc = proj.yorig + np.array([4.0, 4.0, 5.0, 5.0]) * proj.ycell
    lat_c, lon_c = proj.xy_to_latlon(xc, yc)
    lat_mid, lon_mid = proj.xy_to_latlon(proj.xorig + 4.5 * proj.xcell, proj.yorig + 4.5 * proj.ycell)

    # TM5 hybrid layers matching model layers 0..4 + 1 stratospheric layer above vgtop
    a_edge = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 5_000.0, 0.0])
    b_edge = np.array([1.0, 0.85, 0.65, 0.40, 0.20, 0.0, 0.0])
    a_pairs = np.stack([a_edge[:-1], a_edge[1:]], axis=1)
    b_pairs = np.stack([b_edge[:-1], b_edge[1:]], axis=1)
    a_mid = 0.5 * (a_edge[:-1] + a_edge[1:])
    b_mid = 0.5 * (b_edge[:-1] + b_edge[1:])

    # 1. A = 1 in tropospheric layers (0..3), arbitrary AK in stratosphere (4..5) -> zero offset & exact trop column
    ap_vmr = np.array([2.0e-9, 1.5e-9, 1.0e-9, 0.4e-9, 0.1e-9, 0.02e-9])
    ak_ones = np.array([1.0, 1.0, 1.0, 1.0, 3.5, 3.8])
    pix_ones = TROPOMIHCHOPixels(
        y=np.array([1.5e-4]),
        precision=np.array([2.0e-5]),
        ak=ak_ones[None, :],
        apriori_vmr=ap_vmr[None, :],
        tropopause_idx=np.array([3], dtype=np.int32),
        tm5_a=a_pairs,
        tm5_b=b_pairs,
        surface_pressure=np.array([100_000.0]),
        qa_value=np.array([0.9]),
        lat=np.array([float(lat_mid)]),
        lon=np.array([float(lon_mid)]),
        lat_corners=lat_c[None, :],
        lon_corners=lon_c[None, :],
        time_utc=np.array([1_656_700_000.0]),
    )
    op_ones = build_tropomi_hcho_hour_operator(
        pix_ones,
        proj=proj,
        air_mass_3d=air_mass_3d,
        p_edges_3d=p_edges_3d,
        form_species_idx=0,
        footprint="subsample",
        subsample_n=4,
        boundary_cells=1,
        superobs=False,
    )
    np.testing.assert_allclose(op_ones["offset"], 0.0, atol=1.0e-18)
    b_ones, _ = pad_obs_batch(
        y=op_ones["y"],
        sigma=op_ones["sigma"],
        row=op_ones["row"],
        flat_idx=op_ones["flat_idx"],
        w=op_ones["w"],
        offset=op_ones["offset"],
        n_obs_max=1,
        n_nnz_max=max(1, op_ones["row"].size),
        product="tropomi_hcho",
        species_index=0,
        field_source="aconc",
        operator_kind="linear",
    )
    x_form = np.zeros((nz, ny, nx), dtype=np.float64)
    profile_ppmv = np.array([3.0e-3, 2.0e-3, 1.0e-3, 0.5e-3, 0.2e-3])
    x_form[:, 4, 4] = profile_ppmv
    h_ones = float(apply_linear(jnp.asarray(x_form), b_ones)[0])
    expected_trop = float(np.sum(partial_column_mol_m2(profile_ppmv[:4], m_1d[:4])))
    np.testing.assert_allclose(h_ones, expected_trop, rtol=1.0e-12)

    # 2. Non-unit realistic AK (with non-zero (1 - A) c_a offset):
    #    Applying operator to the a-priori profile recovers the EXACT a-priori tropospheric column!
    ak_real = np.array([0.30, 0.55, 0.95, 1.60, 3.20, 3.60])
    ak_trop, off_val, c_a = compute_tropomi_hcho_ak_and_offset(
        ak_real, ap_vmr, p_edges_1d[:-1][:4].tolist() + [20_000.0, 5_000.0],
        p_edges_1d[1:][:4].tolist() + [5_000.0, 0.0], 3,
    )
    assert off_val != 0.0
    assert ak_trop[4] == 0.0 and ak_trop[5] == 0.0
    pix_real = TROPOMIHCHOPixels(
        y=np.array([1.5e-4]),
        precision=np.array([2.0e-5]),
        ak=ak_real[None, :],
        apriori_vmr=ap_vmr[None, :],
        tropopause_idx=np.array([3], dtype=np.int32),
        tm5_a=a_pairs,
        tm5_b=b_pairs,
        surface_pressure=np.array([100_000.0]),
        qa_value=np.array([0.8]),
        lat=np.array([float(lat_mid)]),
        lon=np.array([float(lon_mid)]),
        lat_corners=lat_c[None, :],
        lon_corners=lon_c[None, :],
        time_utc=np.array([1_656_700_000.0]),
    )
    op_real = build_tropomi_hcho_hour_operator(
        pix_real,
        proj=proj,
        air_mass_3d=air_mass_3d,
        p_edges_3d=p_edges_3d,
        form_species_idx=0,
        footprint="subsample",
        subsample_n=4,
        boundary_cells=1,
        superobs=False,
    )
    b_real, _ = pad_obs_batch(
        y=op_real["y"],
        sigma=op_real["sigma"],
        row=op_real["row"],
        flat_idx=op_real["flat_idx"],
        w=op_real["w"],
        offset=op_real["offset"],
        n_obs_max=1,
        n_nnz_max=max(1, op_real["row"].size),
        product="tropomi_hcho",
        species_index=0,
        field_source="aconc",
        operator_kind="linear",
    )
    x_ap = np.zeros((nz, ny, nx), dtype=np.float64)
    x_ap[:, 4, 4] = ap_vmr[:nz] * 1.0e6  # mol/mol -> ppmV
    h_ap = float(apply_linear(jnp.asarray(x_ap), b_real)[0])
    np.testing.assert_allclose(h_ap, float(np.sum(c_a[:4])), rtol=1.0e-12)

    # 3. Affine linearity: H(a*x1 + b*x2) - offset = a*(H(x1) - offset) + b*(H(x2) - offset)
    rng = np.random.default_rng(303)
    x1 = jnp.asarray(rng.uniform(0.0, 5.0e-3, size=(nz, ny, nx)))
    x2 = jnp.asarray(rng.uniform(0.0, 5.0e-3, size=(nz, ny, nx)))
    a_sc, b_sc = 1.7, -0.4
    off_arr = b_real.offset
    lhs = apply_linear(a_sc * x1 + b_sc * x2, b_real) - off_arr
    rhs = a_sc * (apply_linear(x1, b_real) - off_arr) + b_sc * (apply_linear(x2, b_real) - off_arr)
    np.testing.assert_allclose(np.asarray(lhs), np.asarray(rhs), rtol=1.0e-12, atol=1.0e-15)

    # 4. Synthetic S5P L2 HCHO NetCDF-4 file matching real v02.04.01 layout:
    #    INPUT_DATA/tm5_constant_a/b (1, 6) midpoints, 3D delta_time (1, 1, 3),
    #    DETAILED_RESULTS/averaging_kernel & formaldehyde_profile_apriori, uint8 qa_value * 0.01
    hcho_dir = tmp_path / "raw_hcho"
    hcho_dir.mkdir()
    nc_path = hcho_dir / "S5P_RPRO_L2__HCHO_TEST.nc"
    with netCDF4.Dataset(str(nc_path), "w") as ds:
        prod = ds.createGroup("PRODUCT")
        prod.createDimension("time", 1)
        prod.createDimension("scanline", 1)
        prod.createDimension("ground_pixel", 3)
        prod.createDimension("layer", 6)
        prod.createDimension("corner", 4)
        vt = prod.createVariable("time", "i4", ("time",))
        vt.units = "seconds since 2010-01-01 00:00:00"
        vt[:] = [
            int(
                datetime(2022, 7, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
                - datetime(2010, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp()
            )
        ]
        vdt = prod.createVariable("delta_time", "i4", ("time", "scanline", "ground_pixel"))
        vdt.units = "milliseconds since 2022-07-01 00:00:00Z"
        vdt[0, 0, :] = int(18.5 * 3600.0 * 1000.0)
        prod.createVariable("latitude", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = float(lat_mid)
        prod.createVariable("longitude", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = float(lon_mid)
        prod.createVariable(
            "formaldehyde_tropospheric_vertical_column", "f4", ("time", "scanline", "ground_pixel")
        )[0, 0, :] = [1.2e-4, 1.8e-4, 5.0e-4]
        prod.createVariable(
            "formaldehyde_tropospheric_vertical_column_precision", "f4", ("time", "scanline", "ground_pixel")
        )[0, 0, :] = [4.0e-5, 4.0e-5, 9.0e-5]
        vqa = prod.createVariable("qa_value", "u1", ("time", "scanline", "ground_pixel"))
        vqa.scale_factor = np.float32(0.01)
        vqa.add_offset = np.float32(0.0)
        vqa[0, 0, :] = [0.80, 0.50, 0.49]  # 2 accepted (>=0.5), 1 rejected (<0.5)

        sup = prod.createGroup("SUPPORT_DATA")
        geo = sup.createGroup("GEOLOCATIONS")
        geo.createVariable("latitude_bounds", "f4", ("time", "scanline", "ground_pixel", "corner"))[0, 0, :, :] = lat_c
        geo.createVariable("longitude_bounds", "f4", ("time", "scanline", "ground_pixel", "corner"))[0, 0, :, :] = lon_c
        inp = sup.createGroup("INPUT_DATA")
        inp.createVariable("surface_pressure", "f4", ("time", "scanline", "ground_pixel"))[0, 0, :] = 100_000.0
        inp.createVariable("tm5_constant_a", "f4", ("time", "layer"))[0, :] = a_mid.astype(np.float32)
        inp.createVariable("tm5_constant_b", "f4", ("time", "layer"))[0, :] = b_mid.astype(np.float32)
        inp.createVariable("tm5_tropopause_layer_index", "i4", ("time", "scanline", "ground_pixel"))[0, 0, :] = 3
        det = sup.createGroup("DETAILED_RESULTS")
        det.createVariable("averaging_kernel", "f4", ("time", "scanline", "ground_pixel", "layer"))[0, 0, :, :] = ak_real
        det.createVariable("formaldehyde_profile_apriori", "f4", ("time", "scanline", "ground_pixel", "layer"))[0, 0, :, :] = ap_vmr

    pix_nc = read_tropomi_hcho_file(nc_path, qa_min=0.5)
    assert pix_nc.n_total_raw == 3
    assert pix_nc.n_qa_rejected == 1
    assert pix_nc.y.size == 2
    np.testing.assert_allclose(pix_nc.tm5_a, a_pairs, atol=1.0e-2)
    np.testing.assert_allclose(pix_nc.tm5_b, b_pairs, atol=1.0e-5)

    # Superob of the 2 accepted pixels over cell (4,4) preserves average y and offset
    op_so = build_tropomi_hcho_hour_operator(
        pix_nc,
        proj=proj,
        air_mass_3d=air_mass_3d,
        p_edges_3d=p_edges_3d,
        form_species_idx=0,
        footprint="subsample",
        subsample_n=4,
        boundary_cells=1,
        superobs=True,
    )
    assert op_so["y"].size == 1
    np.testing.assert_allclose(op_so["y"][0], 1.5e-4, rtol=1.0e-6)
    np.testing.assert_allclose(op_so["offset"][0], off_val, rtol=1.0e-5)

    # Verify ObsProductConfig defaults qa_min to 0.5 for tropomi_hcho and 0.75 for tropomi_no2
    cfg_hcho = ObservationsConfig.from_mapping(
        {"obs_bundle_dir": str(tmp_path / "b"), "products": [{"type": "tropomi_hcho", "input_dir": str(hcho_dir)}]}
    )
    assert cfg_hcho.products[0].qa_min == 0.5
    cfg_no2 = ObservationsConfig.from_mapping(
        {"obs_bundle_dir": str(tmp_path / "b"), "products": [{"type": "tropomi_no2", "input_dir": str(hcho_dir)}]}
    )
    assert cfg_no2.products[0].qa_min == 0.75

    # End-to-end preprocess_obs.py with tropomi_hcho
    model_dir = tmp_path / "model_hcho"
    (model_dir / "hourly").mkdir(parents=True)
    lat_grid, lon_grid = proj.cell_center_latlon()
    x3face = np.linspace(1.0, 0.0, nz + 1)
    dz_1d = np.array([100.0, 500.0, 1500.0, 3500.0, 6000.0])
    zf = np.broadcast_to(np.cumsum(dz_1d)[:, None, None], (nz, ny, nx)).copy()
    airdens = np.broadcast_to((m_1d / dz_1d)[:, None, None], (nz, ny, nx)).copy()
    np.savez(
        model_dir / "grid.npz",
        dx1=np.asarray(proj.xcell),
        dx2=np.asarray(proj.ycell),
        x3face=x3face,
        lat=lat_grid.astype(np.float32),
        lon=lon_grid.astype(np.float32),
        gdtyp=np.asarray(2, dtype=np.int32),
        p_alp=np.asarray(proj.p_alp),
        p_bet=np.asarray(proj.p_bet),
        p_gam=np.asarray(proj.p_gam),
        xcent=np.asarray(proj.xcent),
        ycent=np.asarray(proj.ycent),
        xorig=np.asarray(proj.xorig),
        yorig=np.asarray(proj.yorig),
        xcell=np.asarray(proj.xcell),
        ycell=np.asarray(proj.ycell),
        vgtop=np.asarray(5_000.0),
        gdnam=np.asarray("TEST_HCHO"),
        mech_name=np.asarray("cb6r5_ae7_aq"),
        sdate=np.asarray(2022182, dtype=np.int32),
        stime=np.asarray(180000, dtype=np.int32),
        tstep=np.asarray(10000, dtype=np.int32),
        n_hours=np.asarray(2, dtype=np.int32),
        hour_jdate=np.asarray([2022182, 2022182], dtype=np.int32),
        hour_jtime=np.asarray([180000, 190000], dtype=np.int32),
        species_names=np.asarray(["O3", "NO2", "FORM"], dtype=str),
    )
    for h in range(2):
        np.savez(
            model_dir / "hourly" / f"hour_{h:04d}.npz",
            temp=np.full((nz, ny, nx), 295.0, dtype=np.float32),
            zf=zf.astype(np.float32),
            airdens=airdens.astype(np.float32),
        )
    obs_out = tmp_path / "obs_hcho_out"
    cfg_yaml = tmp_path / "hcho.yaml"
    cfg_yaml.write_text(
        f"bundle_dir: {model_dir}\n"
        "observations:\n"
        f"  obs_bundle_dir: {obs_out}\n"
        "  products:\n"
        "    - type: tropomi_hcho\n"
        f"      input_dir: {hcho_dir}\n"
        "      boundary_cells: 1\n"
        "      superobs: true\n",
        encoding="utf-8",
    )
    spec_p = importlib.util.spec_from_file_location(
        "_preprocess_obs_hcho", Path(__file__).resolve().parents[1] / "scripts" / "preprocess_obs.py"
    )
    mod_p = importlib.util.module_from_spec(spec_p)  # type: ignore[arg-type]
    spec_p.loader.exec_module(mod_p)  # type: ignore[union-attr]
    res = mod_p.main([str(cfg_yaml)])
    assert res["products"][0]["product"] == "tropomi_hcho"
    assert res["products"][0]["counts_per_hour"] == [1, 0]
    loader = ObsBundleLoader(obs_out, model_bundle_dir=model_dir, expected_grid_shape=(nz, ny, nx))
    b0 = loader.load_hour_batches(0)[0]
    assert b0.species_index == 2
    assert b0.field_source == "aconc"
    np.testing.assert_allclose(float(b0.offset[0]), off_val, rtol=1.0e-5)


def test_p5_viirs_deep_blue_aod_reader_operator_and_return_aod_550(tmp_path: Path) -> None:
    """P5 VIIRS Deep Blue AOD: swath corners, TAI93->UTC, QA filtering, 2D operator, CLI, and return_aod_550."""
    import importlib.util

    netCDF4 = pytest.importorskip("netCDF4")

    from cmaq_jax.obs.batch import ObservationsConfig
    from cmaq_jax.obs.readers.aod import (
        TAI93_TO_UTC_LEAP_S,
        TAI93_UNIX_EPOCH,
        build_aod_hour_operator,
        read_viirs_aod_file,
        swath_centers_to_corners,
        tai93_to_utc_epoch,
    )

    # 1. TAI93 -> UTC conversion matches 2022-07-01 18:30:00Z
    t_utc_ref = datetime(2022, 7, 1, 18, 30, 0, tzinfo=timezone.utc).timestamp()
    tai93_val = (t_utc_ref - TAI93_UNIX_EPOCH) + TAI93_TO_UTC_LEAP_S
    np.testing.assert_allclose(tai93_to_utc_epoch(np.array([tai93_val]))[0], t_utc_ref, atol=1.0e-9)

    # 2. Synthetic 2x2 VIIRS Deep Blue swath over interior of an 8x8 LCC grid
    proj = _small_proj(ny=8, nx=8)
    ny, nx = proj.ny, proj.nx
    lat_grid, lon_grid = proj.cell_center_latlon()

    # Build a 2x2 swath whose centers sit at cells (3,3), (3,4), (4,3), (4,4)
    lat_sw = lat_grid[3:5, 3:5].copy()
    lon_sw = lon_grid[3:5, 3:5].copy()
    lat_c, lon_c = swath_centers_to_corners(lat_sw, lon_sw)
    assert lat_c.shape == (2, 2, 4) and lon_c.shape == (2, 2, 4)
    # Center of synthesized pixel corners equals swath cell center
    np.testing.assert_allclose(np.mean(lat_c, axis=-1), lat_sw, atol=1.0e-4)
    np.testing.assert_allclose(np.mean(lon_c, axis=-1), lon_sw, atol=1.0e-4)

    aod_dir = tmp_path / "raw_viirs"
    aod_dir.mkdir()
    nc_path = aod_dir / "AERDB_L2_VIIRS_NOAA20.A2022182.1830.021.TEST.nc"
    with netCDF4.Dataset(str(nc_path), "w") as ds:
        ds.createDimension("Idx_Atrack", 2)
        ds.createDimension("Idx_Xtrack", 2)
        ds.createVariable("Latitude", "f4", ("Idx_Atrack", "Idx_Xtrack"))[:] = lat_sw.astype(np.float32)
        ds.createVariable("Longitude", "f4", ("Idx_Atrack", "Idx_Xtrack"))[:] = lon_sw.astype(np.float32)
        ds.createVariable("Scan_Start_Time", "f8", ("Idx_Atrack", "Idx_Xtrack"))[:] = tai93_val
        v_be = ds.createVariable(
            "Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate",
            "f4",
            ("Idx_Atrack", "Idx_Xtrack"),
            fill_value=np.float32(-999.0),
        )
        # (3,3): land QA=3 good, (3,4): land QA=2 moderate, (4,3): ocean QA=3 good, (4,4): QA=1 poor (fill in Best_Estimate)
        v_be[:] = np.array([[0.20, 0.30], [0.15, -999.0]], dtype=np.float32)
        v_all = ds.createVariable(
            "Aerosol_Optical_Thickness_550_Land_Ocean",
            "f4",
            ("Idx_Atrack", "Idx_Xtrack"),
            fill_value=np.float32(-999.0),
        )
        v_all[:] = np.array([[0.20, 0.30], [0.15, 0.50]], dtype=np.float32)
        ds.createVariable("Aerosol_Optical_Thickness_QA_Flag_Land", "i4", ("Idx_Atrack", "Idx_Xtrack"))[:] = np.array(
            [[3, 2], [0, 1]], dtype=np.int32
        )
        ds.createVariable("Aerosol_Optical_Thickness_QA_Flag_Ocean", "i4", ("Idx_Atrack", "Idx_Xtrack"))[:] = np.array(
            [[0, 0], [3, 0]], dtype=np.int32
        )
        v_ul = ds.createVariable(
            "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land",
            "f4",
            ("Idx_Atrack", "Idx_Xtrack"),
            fill_value=np.float32(-999.0),
        )
        v_ul[:] = np.array([[0.06, 0.08], [-999.0, 0.12]], dtype=np.float32)
        v_uo = ds.createVariable(
            "Aerosol_Optical_Thickness_550_Expected_Uncertainty_Ocean",
            "f4",
            ("Idx_Atrack", "Idx_Xtrack"),
            fill_value=np.float32(-999.0),
        )
        v_uo[:] = np.array([[-999.0, -999.0], [0.04, -999.0]], dtype=np.float32)

    # Default qa_min=0.5 (Best_Estimate: Land QA>=2 or Ocean QA==3) accepts 3 of 4 pixels
    pix_be = read_viirs_aod_file(nc_path, qa_min=0.5)
    assert pix_be.n_total_raw == 4
    assert pix_be.n_qa_rejected == 1
    assert pix_be.y.size == 3
    np.testing.assert_allclose(pix_be.y, [0.20, 0.30, 0.15], rtol=1.0e-6)
    np.testing.assert_allclose(pix_be.precision, [0.06, 0.08, 0.04], rtol=1.0e-6)

    # Strict qa_min=1.0 accepts only QA==3 (2 of 4 pixels)
    pix_strict = read_viirs_aod_file(nc_path, qa_min=1.0)
    assert pix_strict.y.size == 2
    assert pix_strict.n_qa_rejected == 2

    # 3. 2D operator preserves constant AOD field exactly and satisfies linearity
    op = build_aod_hour_operator(
        pix_be,
        proj=proj,
        footprint="subsample",
        subsample_n=4,
        boundary_cells=1,
        superobs=True,
    )
    assert op["field_source"] == "aod_550"
    assert op["operator_kind"] == "aod"
    assert op["species_index"] == -1
    b_aod, _ = pad_obs_batch(
        y=op["y"],
        sigma=op["sigma"],
        row=op["row"],
        flat_idx=op["flat_idx"],
        w=op["w"],
        offset=op["offset"],
        n_obs_max=op["y"].size,
        n_nnz_max=max(1, op["row"].size),
        product="aod",
        species_index=-1,
        field_source="aod_550",
        operator_kind="aod",
    )
    const_field = jnp.full((ny, nx), 0.42, dtype=jnp.float64)
    np.testing.assert_allclose(np.asarray(apply_aod(const_field, b_aod)), 0.42, rtol=1.0e-12)

    rng = np.random.default_rng(505)
    f1 = jnp.asarray(rng.uniform(0.0, 1.0, size=(ny, nx)))
    f2 = jnp.asarray(rng.uniform(0.0, 1.0, size=(ny, nx)))
    np.testing.assert_allclose(
        np.asarray(apply_aod(1.3 * f1 - 0.5 * f2, b_aod)),
        np.asarray(1.3 * apply_aod(f1, b_aod) - 0.5 * apply_aod(f2, b_aod)),
        rtol=1.0e-12,
        atol=1.0e-15,
    )

    # 4. End-to-end preprocess_obs.py + ObsBundleLoader.requires_aod_550 + ObservationsConfig.return_aod_550
    model_dir = tmp_path / "model_aod"
    (model_dir / "hourly").mkdir(parents=True)
    nz = 2
    np.savez(
        model_dir / "grid.npz",
        dx1=np.asarray(proj.xcell),
        dx2=np.asarray(proj.ycell),
        x3face=np.array([1.0, 0.5, 0.0]),
        lat=lat_grid.astype(np.float32),
        lon=lon_grid.astype(np.float32),
        gdtyp=np.asarray(2, dtype=np.int32),
        p_alp=np.asarray(proj.p_alp),
        p_bet=np.asarray(proj.p_bet),
        p_gam=np.asarray(proj.p_gam),
        xcent=np.asarray(proj.xcent),
        ycent=np.asarray(proj.ycent),
        xorig=np.asarray(proj.xorig),
        yorig=np.asarray(proj.yorig),
        xcell=np.asarray(proj.xcell),
        ycell=np.asarray(proj.ycell),
        vgtop=np.asarray(5_000.0),
        gdnam=np.asarray("TEST_AOD"),
        mech_name=np.asarray("cb6r5_ae7_aq"),
        sdate=np.asarray(2022182, dtype=np.int32),
        stime=np.asarray(180000, dtype=np.int32),
        tstep=np.asarray(10000, dtype=np.int32),
        n_hours=np.asarray(2, dtype=np.int32),
        hour_jdate=np.asarray([2022182, 2022182], dtype=np.int32),
        hour_jtime=np.asarray([180000, 190000], dtype=np.int32),
        species_names=np.asarray(["O3", "NO2"], dtype=str),
    )
    for h in range(2):
        np.savez(model_dir / "hourly" / f"hour_{h:04d}.npz", temp=np.full((nz, ny, nx), 295.0, dtype=np.float32))

    obs_out = tmp_path / "obs_aod_out"
    cfg_yaml = tmp_path / "aod.yaml"
    cfg_yaml.write_text(
        f"bundle_dir: {model_dir}\n"
        "observations:\n"
        f"  obs_bundle_dir: {obs_out}\n"
        "  return_aod_550: true\n"
        "  products:\n"
        "    - type: aod\n"
        f"      input_dir: {aod_dir}\n"
        "      boundary_cells: 1\n"
        "      superobs: true\n",
        encoding="utf-8",
    )
    spec_p = importlib.util.spec_from_file_location(
        "_preprocess_obs_aod", Path(__file__).resolve().parents[1] / "scripts" / "preprocess_obs.py"
    )
    mod_p = importlib.util.module_from_spec(spec_p)  # type: ignore[arg-type]
    spec_p.loader.exec_module(mod_p)  # type: ignore[union-attr]
    res = mod_p.main([str(cfg_yaml)])
    assert res["products"][0]["product"] == "aod"
    assert res["products"][0]["counts_per_hour"] == [3, 0]

    loader = ObsBundleLoader(obs_out, model_bundle_dir=model_dir, expected_grid_shape=(nz, ny, nx))
    assert loader.requires_aod_550 is True

    cfg_obj = ObservationsConfig.from_mapping({"obs_bundle_dir": str(obs_out), "return_aod_550": True})
    assert cfg_obj.return_aod_550 is True
    cfg_def = ObservationsConfig.from_mapping({"obs_bundle_dir": str(obs_out)})
    assert cfg_def.return_aod_550 is False

    # 5. Forward-mode return_aod_550=True returns finite 2D aod_550 even when phot_aero_optics=False
    #    and keeps aconc bitwise identical to return_aod_550=None
    from cmaq_jax.aero import build_aero_mech_map
    from cmaq_jax.driver_3d import run_3d_hour
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.phot_data import load_optics_data

    spec_sm = importlib.util.spec_from_file_location(
        "_small_3d_prob_aod", Path(__file__).resolve().parent / "test_streaming_and_memory.py"
    )
    mod_sm = importlib.util.module_from_spec(spec_sm)  # type: ignore[arg-type]
    spec_sm.loader.exec_module(mod_sm)  # type: ignore[union-attr]
    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    state0, met0, grid = mod_sm._make_small_3d_problem(model, aero_map, nz=3, ny=2, nx=2)
    optics_table = load_optics_data()

    hr_off = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met0,
        grid,
        n_steps=2,
        dt_sec=300.0,
        chem_solver="ebi",
        aero_map=aero_map,
        enable_aero=True,
        optics_table=optics_table,
        enable_inline_phot=False,
        enable_phot_aero_optics=False,
        return_aod_550=None,
    )
    assert hr_off.aod_550 is None

    hr_on = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met0,
        grid,
        n_steps=2,
        dt_sec=300.0,
        chem_solver="ebi",
        aero_map=aero_map,
        enable_aero=True,
        optics_table=optics_table,
        enable_inline_phot=False,
        enable_phot_aero_optics=False,
        return_aod_550=True,
    )
    assert hr_on.aod_550 is not None
    assert hr_on.aod_550.shape == (2, 2)
    assert bool(np.all(np.isfinite(np.asarray(hr_on.aod_550))))
    assert float(np.min(np.asarray(hr_on.aod_550))) >= 0.0
    # Bitwise-identical physics: return_aod_550=True does not alter aconc
    assert np.asarray(hr_off.aconc).tobytes() == np.asarray(hr_on.aconc).tobytes()


def test_p4_tropess_cris_nh3_reader_operator_gradient_and_cli(tmp_path: Path) -> None:
    """P4 NASA TROPESS CrIS NH3 V1: reader, missing bottom level, exact a-priori recovery, AD grad vs FD, and CLI."""
    import importlib.util

    netCDF4 = pytest.importorskip("netCDF4")

    from cmaq_jax.obs.cost import obs_batch_cost
    from cmaq_jax.obs.operators import apply_cris_log
    from cmaq_jax.obs.readers.aod import TAI93_TO_UTC_LEAP_S, TAI93_UNIX_EPOCH
    from cmaq_jax.obs.readers.cris import (
        build_cris_nh3_hour_operator,
        read_cris_nh3_file,
    )

    proj = _small_proj(ny=8, nx=8)
    nz, ny, nx = 5, proj.ny, proj.nx
    lat_grid, lon_grid = proj.cell_center_latlon()
    p_mid_1d = np.array([980_000.0, 850_000.0, 700_000.0, 500_000.0, 250_000.0]) * 0.1  # Pa: 980..250 hPa
    p_mid_3d = np.broadcast_to(p_mid_1d[:, None, None], (nz, ny, nx)).copy()

    # Create a synthetic TROPESS CrIS NH3 V1 NetCDF-4 file with 3 soundings (n_lev=5):
    #   sounding 0: all 5 levels valid, DOF=0.8 (accepted)
    #   sounding 1: level 0 missing (-999.0, elevated terrain), DOF=0.5 (accepted)
    #   sounding 2: DOF=0.02 < 0.1 (rejected)
    cris_dir = tmp_path / "raw_cris"
    cris_dir.mkdir()
    nc_path = cris_dir / "TROPESS_CrIS-JPSS1_L2_Standard_NH3_20220701_TEST.nc"
    t_utc_ref = datetime(2022, 7, 1, 18, 25, 0, tzinfo=timezone.utc).timestamp()
    tai93_val = (t_utc_ref - TAI93_UNIX_EPOCH) + TAI93_TO_UTC_LEAP_S

    p_hpa = np.array(
        [
            [980.0, 850.0, 700.0, 500.0, 250.0],
            [-999.0, 850.0, 700.0, 500.0, 250.0],
            [980.0, 850.0, 700.0, 500.0, 250.0],
        ],
        dtype=np.float32,
    )
    xa_arr = np.array(
        [
            [1.0e-8, 5.0e-9, 2.0e-9, 5.0e-10, 5.0e-11],
            [-999.0, 4.0e-9, 1.5e-9, 4.0e-10, 4.0e-11],
            [1.0e-8, 5.0e-9, 2.0e-9, 5.0e-10, 5.0e-11],
        ],
        dtype=np.float32,
    )
    x_arr = xa_arr.copy()
    x_arr[0] = xa_arr[0] * 1.5
    x_arr[1, 1:] = xa_arr[1, 1:] * 0.8

    ak_base = np.array(
        [
            [0.05, 0.05, 0.02, 0.00, 0.00],
            [0.05, 0.25, 0.15, 0.05, 0.00],
            [0.02, 0.15, 0.35, 0.10, 0.02],
            [0.00, 0.05, 0.10, 0.12, 0.02],
            [0.00, 0.00, 0.02, 0.02, 0.01],
        ],
        dtype=np.float32,
    )
    ak_arr = np.stack([ak_base, ak_base.copy(), ak_base.copy()], axis=0)
    ak_arr[1, 0, :] = -999.0
    ak_arr[1, :, 0] = -999.0

    # Positive-definite observation error covariance in ln(VMR)
    oe_base = np.diag([0.16, 0.25, 0.36, 0.25, 0.09]).astype(np.float32)
    oe_base[1, 2] = oe_base[2, 1] = 0.10
    oe_arr = np.stack([oe_base, oe_base.copy(), oe_base.copy()], axis=0)
    oe_arr[1, 0, :] = -999.0
    oe_arr[1, :, 0] = -999.0

    with netCDF4.Dataset(str(nc_path), "w") as ds:
        ds.createDimension("target", 3)
        ds.createDimension("level", 5)
        ds.createVariable("latitude", "f4", ("target",))[:] = [
            lat_grid[4, 4],
            lat_grid[4, 5],
            lat_grid[3, 3],
        ]
        ds.createVariable("longitude", "f4", ("target",))[:] = [
            lon_grid[4, 4],
            lon_grid[4, 5],
            lon_grid[3, 3],
        ]
        ds.createVariable("time", "f8", ("target",))[:] = tai93_val
        ds.createVariable("target_id", "i8", ("target",))[:] = [1001, 1002, 1003]
        vp = ds.createVariable("pressure", "f4", ("target", "level"), fill_value=np.float32(-999.0))
        vp.units = "hPa"
        vp[:] = p_hpa
        ds.createVariable("x", "f4", ("target", "level"), fill_value=np.float32(-999.0))[:] = x_arr
        ops = ds.createGroup("observation_ops")
        ops.createVariable("xa", "f4", ("target", "level"), fill_value=np.float32(-999.0))[:] = xa_arr
        ops.createVariable(
            "averaging_kernel", "f4", ("target", "level", "level"), fill_value=np.float32(-999.0)
        )[:] = ak_arr
        ops.createVariable(
            "observation_error", "f4", ("target", "level", "level"), fill_value=np.float32(-999.0)
        )[:] = oe_arr
        ops.createVariable("signal_dof", "f4", ("target",))[:] = [0.80, 0.50, 0.02]

    snd = read_cris_nh3_file(nc_path, qa_min=0.1)
    assert snd.n_total_raw == 3
    assert snd.n_qa_rejected == 1
    assert snd.lat.size == 2

    op = build_cris_nh3_hour_operator(
        snd,
        proj=proj,
        p_mid_3d=p_mid_3d,
        nh3_species_idx=0,
        field_source="nr_aconc",
        horizontal="nearest",
        boundary_cells=1,
        rel_repr=0.1,
    )
    assert op["operator_kind"] == "cris_log"
    assert op["field_source"] == "nr_aconc"
    assert op["y"].size == 2
    assert op["cris_ak"].shape == (2, 5, 5)

    batch, _ = pad_obs_batch(
        y=op["y"],
        sigma=op["sigma"],
        row=op["row"],
        flat_idx=op["flat_idx"],
        w=op["w"],
        offset=op["offset"],
        cris_ln_xa=op["cris_ln_xa"],
        cris_ak=op["cris_ak"],
        cris_col_w=op["cris_col_w"],
        cris_floor=op["cris_floor"],
        n_obs_max=4,
        n_nnz_max=max(1, op["row"].size + 5),
        product="cris_nh3",
        species_index=0,
        field_source="nr_aconc",
        operator_kind="cris_log",
    )

    # 1. Exact a-priori recovery when model NH3 == xa (converted from VMR to ppmV via * 1e6)
    nh3_ap = np.full((nz, ny, nx), 1.0e-3, dtype=np.float64)
    nh3_ap[:, 4, 4] = xa_arr[0].astype(np.float64) * 1.0e6
    nh3_ap[1:, 4, 5] = xa_arr[1, 1:].astype(np.float64) * 1.0e6
    nh3_ap[0, 4, 5] = 999.0  # Below-surface level must have ZERO effect on sounding 1!
    h_ap = np.asarray(apply_cris_log(jnp.asarray(nh3_ap), batch))
    expected_ln_xa = np.sum(op["cris_col_w"] * op["cris_ln_xa"], axis=-1)
    np.testing.assert_allclose(h_ap[:2], expected_ln_xa, rtol=1.0e-12, atol=1.0e-13)

    # 2. Gradient of obs_batch_cost w.r.t. model NH3 matches central finite differences (rtol 1e-5)
    rng = np.random.default_rng(404)
    nh3_test = jnp.asarray(rng.uniform(1.0e-4, 2.0e-2, size=(nz, ny, nx)), dtype=jnp.float64)
    grad_fn = jax.grad(lambda f: obs_batch_cost(apply_cris_log(f, batch), batch))
    g_ad = np.asarray(grad_fn(nh3_test))
    assert np.all(np.isfinite(g_ad))
    # Below-surface cell (0, 4, 5) has zero gradient because level 0 is masked for sounding 1
    assert g_ad[0, 4, 5] == 0.0
    eps = 1.0e-6
    for k, j, i in [(2, 4, 4), (1, 4, 5), (3, 4, 5)]:
        f_p = nh3_test.at[k, j, i].add(eps)
        f_m = nh3_test.at[k, j, i].add(-eps)
        fd = float((obs_batch_cost(apply_cris_log(f_p, batch), batch) - obs_batch_cost(apply_cris_log(f_m, batch), batch)) / (2.0 * eps))
        np.testing.assert_allclose(g_ad[k, j, i], fd, rtol=1.0e-5, atol=1.0e-10)

    # 3. End-to-end preprocess_obs.py with NH3 in nr_names + uniform padded shapes on empty hour 1
    model_dir = tmp_path / "model_cris"
    (model_dir / "hourly").mkdir(parents=True)
    np.savez(
        model_dir / "grid.npz",
        dx1=np.asarray(proj.xcell),
        dx2=np.asarray(proj.ycell),
        x3face=np.linspace(1.0, 0.0, nz + 1),
        lat=lat_grid.astype(np.float32),
        lon=lon_grid.astype(np.float32),
        gdtyp=np.asarray(2, dtype=np.int32),
        p_alp=np.asarray(proj.p_alp),
        p_bet=np.asarray(proj.p_bet),
        p_gam=np.asarray(proj.p_gam),
        xcent=np.asarray(proj.xcent),
        ycent=np.asarray(proj.ycent),
        xorig=np.asarray(proj.xorig),
        yorig=np.asarray(proj.yorig),
        xcell=np.asarray(proj.xcell),
        ycell=np.asarray(proj.ycell),
        vgtop=np.asarray(5_000.0),
        gdnam=np.asarray("TEST_CRIS"),
        mech_name=np.asarray("cb6r5_ae7_aq"),
        sdate=np.asarray(2022182, dtype=np.int32),
        stime=np.asarray(180000, dtype=np.int32),
        tstep=np.asarray(10000, dtype=np.int32),
        n_hours=np.asarray(2, dtype=np.int32),
        hour_jdate=np.asarray([2022182, 2022182], dtype=np.int32),
        hour_jtime=np.asarray([180000, 190000], dtype=np.int32),
        species_names=np.asarray(["O3", "NO2"], dtype=str),
        nr_names=np.asarray(["NH3"], dtype=str),
    )
    for h in range(2):
        np.savez(
            model_dir / "hourly" / f"hour_{h:04d}.npz",
            temp=np.full((nz, ny, nx), 295.0, dtype=np.float32),
            pres=(p_mid_3d / 101_325.0).astype(np.float32),
        )
    obs_out = tmp_path / "obs_cris_out"
    cfg_yaml = tmp_path / "cris.yaml"
    cfg_yaml.write_text(
        f"bundle_dir: {model_dir}\n"
        "observations:\n"
        f"  obs_bundle_dir: {obs_out}\n"
        "  products:\n"
        "    - type: cris_nh3\n"
        f"      input_dir: {cris_dir}\n"
        "      boundary_cells: 1\n",
        encoding="utf-8",
    )
    spec_p = importlib.util.spec_from_file_location(
        "_preprocess_obs_cris", Path(__file__).resolve().parents[1] / "scripts" / "preprocess_obs.py"
    )
    mod_p = importlib.util.module_from_spec(spec_p)  # type: ignore[arg-type]
    spec_p.loader.exec_module(mod_p)  # type: ignore[union-attr]
    res = mod_p.main([str(cfg_yaml)])
    assert res["products"][0]["product"] == "cris_nh3"
    assert res["products"][0]["counts_per_hour"] == [2, 0]

    loader = ObsBundleLoader(obs_out, model_bundle_dir=model_dir, expected_grid_shape=(nz, ny, nx))
    b0 = loader.load_hour_batches(0)[0]
    b1 = loader.load_hour_batches(1)[0]
    assert b0.field_source == "nr_aconc" and b0.species_index == 0
    assert b0.cris_ak.shape == b1.cris_ak.shape == (2, 5, 5)
    assert b0.cris_ln_xa.shape == b1.cris_ln_xa.shape == (2, 5)
    assert float(obs_batch_cost(apply_cris_log(nh3_test, b1), b1)) == 0.0


def test_p6_tempo_no2_and_hcho_synthetic_readers_operators_and_cli(tmp_path: Path) -> None:
    """P6 TEMPO NO2 & HCHO (synthetic NetCDF-4 only): unit conversion, SW/AMF kernel, linearity, QA, and CLI."""
    import importlib.util

    netCDF4 = pytest.importorskip("netCDF4")

    from cmaq_jax.obs.readers.tempo import (
        MOLEC_CM2_TO_MOL_M2,
        build_tempo_hour_operator,
        read_tempo_file,
    )

    proj = _small_proj(ny=8, nx=8)
    nz, ny, nx = 5, proj.ny, proj.nx
    p_edges_1d = np.array([100_000.0, 85_000.0, 65_000.0, 40_000.0, 20_000.0, 5_000.0])
    m_1d = (p_edges_1d[:-1] - p_edges_1d[1:]) / GRAV
    air_mass_3d = np.broadcast_to(m_1d[:, None, None], (nz, ny, nx)).copy()
    p_edges_3d = np.broadcast_to(p_edges_1d[:, None, None], (nz + 1, ny, nx)).copy()
    lat_grid, lon_grid = proj.cell_center_latlon()

    # Exact cell (4, 4) footprint
    xc = proj.xorig + np.array([4.0, 5.0, 5.0, 4.0]) * proj.xcell
    yc = proj.yorig + np.array([4.0, 4.0, 5.0, 5.0]) * proj.ycell
    lat_c, lon_c = proj.xy_to_latlon(xc, yc)
    lat_mid, lon_mid = proj.xy_to_latlon(proj.xorig + 4.5 * proj.xcell, proj.yorig + 4.5 * proj.ycell)

    # Hybrid edges matching model layers 0..4 (in hPa)
    eta_a_hpa = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 50.0], dtype=np.float32)
    eta_b = np.array([1.0, 0.85, 0.65, 0.40, 0.20, 0.0], dtype=np.float32)
    gps_epoch = datetime(1980, 1, 6, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    t_obs = datetime(2023, 8, 15, 18, 20, 0, tzinfo=timezone.utc).timestamp()

    # Build realistic scattering weights + exact a-priori profile c_a so AMF_trop = sum(SW * c_a) / sum(c_a)
    sw_vec = np.array([0.50, 0.90, 1.40, 2.10, 3.00], dtype=np.float64)
    ap_ppmv = np.array([2.0e-3, 1.2e-3, 0.6e-3, 0.2e-3, 0.05e-3], dtype=np.float64)
    c_ap = partial_column_mol_m2(ap_ppmv, m_1d)
    # Tropopause at 200 hPa -> layers 0..3 (midpoints 925, 750, 525, 300 hPa >= 200 hPa), layer 4 (125 hPa) masked out
    amf_exact = float(np.sum(sw_vec[:4] * c_ap[:4]) / np.sum(c_ap[:4]))

    no2_dir = tmp_path / "raw_tempo_no2"
    hcho_dir = tmp_path / "raw_tempo_hcho"
    no2_dir.mkdir()
    hcho_dir.mkdir()

    def _write_tempo_nc(fp: Path, sp: str) -> None:
        with netCDF4.Dataset(str(fp), "w") as ds:
            ds.createDimension("mirror_step", 1)
            ds.createDimension("xtrack", 3)
            ds.createDimension("swt_level", nz)
            ds.createDimension("corner", 4)

            geo = ds.createGroup("geolocation")
            vt = geo.createVariable("time", "f8", ("mirror_step",))
            vt.units = "seconds since 1980-01-06T00:00:00Z"
            vt[:] = [t_obs - gps_epoch]
            geo.createVariable("latitude", "f4", ("mirror_step", "xtrack"))[0, :] = float(lat_mid)
            geo.createVariable("longitude", "f4", ("mirror_step", "xtrack"))[0, :] = float(lon_mid)
            geo.createVariable("latitude_bounds", "f4", ("mirror_step", "xtrack", "corner"))[0, :, :] = lat_c
            geo.createVariable("longitude_bounds", "f4", ("mirror_step", "xtrack", "corner"))[0, :, :] = lon_c

            prod = ds.createGroup("product")
            col_nm = "vertical_column_troposphere" if sp == "NO2" else "vertical_column"
            unc_nm = "vertical_column_troposphere_uncertainty" if sp == "NO2" else "vertical_column_uncertainty"
            vc = prod.createVariable(col_nm, "f4", ("mirror_step", "xtrack"))
            vc.units = "molecules/cm^2"
            vc[0, :] = [2.0e15, 4.0e15, 9.0e15]
            vu = prod.createVariable(unc_nm, "f4", ("mirror_step", "xtrack"))
            vu.units = "molecules/cm^2"
            vu[0, :] = [4.0e14, 4.0e14, 9.0e14]
            prod.createVariable("main_data_quality_flag", "i2", ("mirror_step", "xtrack"))[0, :] = [0, 0, 1]

            sup = ds.createGroup("support_data")
            sup.createVariable("scattering_weights", "f4", ("mirror_step", "xtrack", "swt_level"))[0, :, :] = sw_vec
            amf_nm = "amf_troposphere" if sp == "NO2" else "amf"
            sup.createVariable(amf_nm, "f4", ("mirror_step", "xtrack"))[0, :] = amf_exact
            vps = sup.createVariable("surface_pressure", "f4", ("mirror_step", "xtrack"))
            vps.units = "hPa"
            vps.Eta_A = eta_a_hpa
            vps.Eta_B = eta_b
            vps[0, :] = 1000.0
            vtp = sup.createVariable("tropopause_pressure", "f4", ("mirror_step", "xtrack"))
            vtp.units = "hPa"
            vtp[0, :] = 200.0

    no2_nc = no2_dir / "TEMPO_NO2_L2_V03_20230815T182000Z_TEST.nc"
    hcho_nc = hcho_dir / "TEMPO_HCHO_L2_V03_20230815T182000Z_TEST.nc"
    _write_tempo_nc(no2_nc, "NO2")
    _write_tempo_nc(hcho_nc, "HCHO")

    # 1. Reader QA filtering (flag==0 accepts 2 of 3) and molecules/cm^2 -> mol m^-2 conversion
    pix_no2 = read_tempo_file(no2_nc, species="NO2", qa_min=0.75)
    assert pix_no2.n_total_raw == 3 and pix_no2.n_qa_rejected == 1 and pix_no2.y.size == 2
    np.testing.assert_allclose(pix_no2.y, np.array([2.0e15, 4.0e15]) * MOLEC_CM2_TO_MOL_M2, rtol=1.0e-6)

    pix_hcho = read_tempo_file(hcho_nc, species="HCHO", qa_min=0.75)
    assert pix_hcho.n_total_raw == 3 and pix_hcho.n_qa_rejected == 1 and pix_hcho.y.size == 2

    # 2. A-priori recovery (SW/AMF on c_ap recovers exact tropospheric column) + linearity to 1e-12
    op_no2 = build_tempo_hour_operator(
        pix_no2,
        proj=proj,
        air_mass_3d=air_mass_3d,
        p_edges_3d=p_edges_3d,
        species_idx=1,
        footprint="subsample",
        subsample_n=4,
        boundary_cells=1,
        superobs=True,
    )
    assert op_no2["y"].size == 1
    np.testing.assert_allclose(op_no2["y"][0], 3.0e15 * MOLEC_CM2_TO_MOL_M2, rtol=1.0e-6)

    b_no2, _ = pad_obs_batch(
        y=op_no2["y"],
        sigma=op_no2["sigma"],
        row=op_no2["row"],
        flat_idx=op_no2["flat_idx"],
        w=op_no2["w"],
        offset=op_no2["offset"],
        n_obs_max=1,
        n_nnz_max=max(1, op_no2["row"].size),
        product="tempo_no2",
        species_index=1,
        field_source="aconc",
        operator_kind="linear",
    )
    x_ap = np.zeros((nz, ny, nx), dtype=np.float64)
    x_ap[:, 4, 4] = ap_ppmv
    x_ap[4, 4, 4] = 999.0  # Above tropopause (125 hPa < 200 hPa) must contribute zero!
    h_ap = float(apply_linear(jnp.asarray(x_ap), b_no2)[0])
    np.testing.assert_allclose(h_ap, float(np.sum(c_ap[:4])), rtol=1.0e-6)

    rng = np.random.default_rng(606)
    x1 = jnp.asarray(rng.uniform(0.0, 5.0e-3, size=(nz, ny, nx)))
    x2 = jnp.asarray(rng.uniform(0.0, 5.0e-3, size=(nz, ny, nx)))
    np.testing.assert_allclose(
        np.asarray(apply_linear(2.1 * x1 - 0.7 * x2, b_no2)),
        np.asarray(2.1 * apply_linear(x1, b_no2) - 0.7 * apply_linear(x2, b_no2)),
        rtol=1.0e-12,
        atol=1.0e-15,
    )

    # 3. End-to-end preprocess_obs.py for both tempo_no2 and tempo_hcho
    model_dir = tmp_path / "model_tempo"
    (model_dir / "hourly").mkdir(parents=True)
    dz_1d = np.array([100.0, 500.0, 1500.0, 3500.0, 6000.0])
    zf = np.broadcast_to(np.cumsum(dz_1d)[:, None, None], (nz, ny, nx)).copy()
    airdens = np.broadcast_to((m_1d / dz_1d)[:, None, None], (nz, ny, nx)).copy()
    np.savez(
        model_dir / "grid.npz",
        dx1=np.asarray(proj.xcell),
        dx2=np.asarray(proj.ycell),
        x3face=np.linspace(1.0, 0.0, nz + 1),
        lat=lat_grid.astype(np.float32),
        lon=lon_grid.astype(np.float32),
        gdtyp=np.asarray(2, dtype=np.int32),
        p_alp=np.asarray(proj.p_alp),
        p_bet=np.asarray(proj.p_bet),
        p_gam=np.asarray(proj.p_gam),
        xcent=np.asarray(proj.xcent),
        ycent=np.asarray(proj.ycent),
        xorig=np.asarray(proj.xorig),
        yorig=np.asarray(proj.yorig),
        xcell=np.asarray(proj.xcell),
        ycell=np.asarray(proj.ycell),
        vgtop=np.asarray(5_000.0),
        gdnam=np.asarray("TEST_TEMPO"),
        mech_name=np.asarray("cb6r5_ae7_aq"),
        sdate=np.asarray(2023227, dtype=np.int32),  # 2023-08-15
        stime=np.asarray(180000, dtype=np.int32),
        tstep=np.asarray(10000, dtype=np.int32),
        n_hours=np.asarray(2, dtype=np.int32),
        hour_jdate=np.asarray([2023227, 2023227], dtype=np.int32),
        hour_jtime=np.asarray([180000, 190000], dtype=np.int32),
        species_names=np.asarray(["O3", "NO2", "FORM"], dtype=str),
    )
    for h in range(2):
        np.savez(
            model_dir / "hourly" / f"hour_{h:04d}.npz",
            temp=np.full((nz, ny, nx), 295.0, dtype=np.float32),
            zf=zf.astype(np.float32),
            airdens=airdens.astype(np.float32),
        )
    obs_out = tmp_path / "obs_tempo_out"
    cfg_yaml = tmp_path / "tempo.yaml"
    cfg_yaml.write_text(
        f"bundle_dir: {model_dir}\n"
        "observations:\n"
        f"  obs_bundle_dir: {obs_out}\n"
        "  products:\n"
        "    - type: tempo_no2\n"
        f"      input_dir: {no2_dir}\n"
        "      boundary_cells: 1\n"
        "      superobs: true\n"
        "    - type: tempo_hcho\n"
        f"      input_dir: {hcho_dir}\n"
        "      boundary_cells: 1\n"
        "      superobs: true\n",
        encoding="utf-8",
    )
    spec_p = importlib.util.spec_from_file_location(
        "_preprocess_obs_tempo", Path(__file__).resolve().parents[1] / "scripts" / "preprocess_obs.py"
    )
    mod_p = importlib.util.module_from_spec(spec_p)  # type: ignore[arg-type]
    spec_p.loader.exec_module(mod_p)  # type: ignore[union-attr]
    res = mod_p.main([str(cfg_yaml)])
    by_p = {p["product"]: p for p in res["products"]}
    assert by_p["tempo_no2"]["counts_per_hour"] == [1, 0]
    assert by_p["tempo_hcho"]["counts_per_hour"] == [1, 0]

    loader = ObsBundleLoader(obs_out, model_bundle_dir=model_dir, expected_grid_shape=(nz, ny, nx))
    b_map = {b.product: b for b in loader.load_hour_batches(0)}
    assert b_map["tempo_no2"].species_index == 1
    assert b_map["tempo_hcho"].species_index == 2


def test_p4_cris_sigma_formula_ln_vmr_daytime_only_and_quality_flag(tmp_path: Path) -> None:
    """Verify CrIS y and sigma=sqrt(w^T S_obs w + r_repr^2) in ln(VMR), daytime_only (SZA), and quality flag."""
    netCDF4 = pytest.importorskip("netCDF4")

    from cmaq_jax.obs.batch import ObservationsConfig
    from cmaq_jax.obs.readers.aod import TAI93_TO_UTC_LEAP_S, TAI93_UNIX_EPOCH
    from cmaq_jax.obs.readers.cris import (
        build_cris_nh3_hour_operator,
        read_cris_nh3_file,
    )

    proj = _small_proj(ny=8, nx=8)
    nz, ny, nx = 5, proj.ny, proj.nx
    lat_grid, lon_grid = proj.cell_center_latlon()
    p_mid_1d = np.array([98_000.0, 85_000.0, 70_000.0, 50_000.0, 25_000.0])
    p_mid_3d = np.broadcast_to(p_mid_1d[:, None, None], (nz, ny, nx)).copy()

    # Sounding times over Southeast US (~84W, 33N):
    #   0: 2022-07-01 18:00 UTC (~13:00 LST -> daytime, SZA < 90, quality=1)
    #   1: 2022-07-01 06:00 UTC (~01:00 LST -> nighttime, SZA > 90, quality=1)
    #   2: 2022-07-01 18:00 UTC (daytime, quality=0 -> rejected by quality flag)
    t_day = datetime(2022, 7, 1, 18, 0, 0, tzinfo=timezone.utc).timestamp()
    t_night = datetime(2022, 7, 1, 6, 0, 0, tzinfo=timezone.utc).timestamp()
    tai_day = (t_day - TAI93_UNIX_EPOCH) + TAI93_TO_UTC_LEAP_S
    tai_night = (t_night - TAI93_UNIX_EPOCH) + TAI93_TO_UTC_LEAP_S

    p_hpa = np.tile(np.array([980.0, 850.0, 700.0, 500.0, 250.0], dtype=np.float32), (3, 1))
    xa_row = np.array([1.0e-8, 5.0e-9, 2.0e-9, 5.0e-10, 5.0e-11], dtype=np.float64)
    x_row = np.array([1.5e-8, 7.0e-9, 3.0e-9, 6.0e-10, 5.5e-11], dtype=np.float64)

    ak_m = np.array(
        [
            [0.05, 0.05, 0.00, 0.00, 0.00],
            [0.05, 0.25, 0.10, 0.00, 0.00],
            [0.00, 0.15, 0.30, 0.05, 0.00],
            [0.00, 0.00, 0.05, 0.10, 0.00],
            [0.00, 0.00, 0.00, 0.00, 0.00],
        ],
        dtype=np.float64,
    )
    # Symmetric covariance S_obs with non-zero off-diagonals in ln(VMR)^2
    s_obs = np.array(
        [
            [0.16, 0.04, 0.01, 0.00, 0.00],
            [0.04, 0.25, 0.12, 0.02, 0.00],
            [0.01, 0.12, 0.36, 0.05, 0.00],
            [0.00, 0.02, 0.05, 0.20, 0.00],
            [0.00, 0.00, 0.00, 0.00, 0.04],
        ],
        dtype=np.float64,
    )

    nc_path = tmp_path / "cris_day_night_qual.nc"
    with netCDF4.Dataset(str(nc_path), "w") as ds:
        ds.createDimension("target", 3)
        ds.createDimension("level", 5)
        ds.createVariable("latitude", "f4", ("target",))[:] = [lat_grid[4, 4]] * 3
        ds.createVariable("longitude", "f4", ("target",))[:] = [lon_grid[4, 4]] * 3
        ds.createVariable("time", "f8", ("target",))[:] = [tai_day, tai_night, tai_day]
        ds.createVariable("target_id", "i8", ("target",))[:] = [1, 2, 3]
        vp = ds.createVariable("pressure", "f4", ("target", "level"))
        vp.units = "hPa"
        vp[:] = p_hpa
        ds.createVariable("x", "f8", ("target", "level"))[:] = np.tile(x_row, (3, 1))
        ds.createVariable("quality", "i2", ("target",))[:] = [1, 1, 0]
        ops = ds.createGroup("observation_ops")
        ops.createVariable("xa", "f8", ("target", "level"))[:] = np.tile(xa_row, (3, 1))
        ops.createVariable("averaging_kernel", "f8", ("target", "level", "level"))[:] = np.tile(ak_m, (3, 1, 1))
        ops.createVariable("observation_error", "f8", ("target", "level", "level"))[:] = np.tile(s_obs, (3, 1, 1))
        ops.createVariable("signal_dof", "f4", ("target",))[:] = [0.75, 0.70, 0.80]

    # 1. Default daytime_only=True keeps sounding 0 (daytime, quality=1); drops sounding 1 (night) & 2 (quality=0)
    snd_day = read_cris_nh3_file(nc_path, qa_min=0.1, daytime_only=True)
    assert snd_day.quality_var == "quality"
    assert snd_day.n_total_raw == 3
    assert snd_day.n_day_roi == 2 and snd_day.n_night_roi == 1
    assert snd_day.n_day_accepted == 1 and snd_day.n_night_accepted == 0
    assert snd_day.n_quality_flag_rejected == 1
    assert snd_day.target_id.tolist() == [1]

    # 2. daytime_only=False keeps both sounding 0 (day) and sounding 1 (night), still rejecting quality=0
    snd_all = read_cris_nh3_file(nc_path, qa_min=0.1, daytime_only=False)
    assert snd_all.n_day_accepted == 1 and snd_all.n_night_accepted == 1
    assert snd_all.n_quality_flag_rejected == 1
    assert snd_all.target_id.tolist() == [1, 2]

    # 3. Verify y and sigma = sqrt(w^T S_obs w + r_repr^2) in ln(VMR) units for two rel_repr values
    row_sums = np.maximum(np.sum(ak_m, axis=1), 0.0)
    w_expected = row_sums / np.sum(row_sums)
    y_expected = float(np.sum(w_expected * np.log(x_row)))
    var_obs_expected = float(w_expected @ s_obs @ w_expected)

    for r_repr in (0.0, 0.1, 0.25):
        op = build_cris_nh3_hour_operator(
            snd_day,
            proj=proj,
            p_mid_3d=p_mid_3d,
            nh3_species_idx=0,
            field_source="nr_aconc",
            horizontal="nearest",
            boundary_cells=1,
            rel_repr=r_repr,
        )
        assert op["units"] == "ln(VMR)"
        np.testing.assert_allclose(op["y"][0], y_expected, rtol=1.0e-12, atol=1.0e-14)
        # Verify y is genuinely in ln(VMR) (~ -19.2 for ~4.6 ppbV)
        assert -25.0 < float(op["y"][0]) < -15.0
        sig_expected = float(np.sqrt(var_obs_expected + r_repr * r_repr))
        np.testing.assert_allclose(op["sigma"][0], sig_expected, rtol=1.0e-12, atol=1.0e-14)

    # 4. Verify ObsProductConfig defaults daytime_only=True for cris_nh3 and respects explicit false
    cfg_def = ObservationsConfig.from_mapping(
        {"obs_bundle_dir": str(tmp_path / "b"), "products": [{"type": "cris_nh3", "input_dir": str(tmp_path)}]}
    )
    assert cfg_def.products[0].daytime_only is True
    cfg_false = ObservationsConfig.from_mapping(
        {
            "obs_bundle_dir": str(tmp_path / "b"),
            "products": [{"type": "cris_nh3", "input_dir": str(tmp_path), "daytime_only": False}],
        }
    )
    assert cfg_false.products[0].daytime_only is False


def test_satellite_abs_floor_defaults_and_overrides() -> None:
    """Verify configurable satellite abs_floor (AOD=0.03, HCHO=2e-5, NO2=3e-6) on pixel & superob sigma."""
    from cmaq_jax.obs.cost import (
        DEFAULT_SATELLITE_ABS_FLOOR,
        compute_satellite_sigma,
        compute_superob_sigma,
        resolve_satellite_abs_floor,
    )
    from cmaq_jax.obs.grid_map import superob_linear_rows
    from cmaq_jax.obs.readers.aod import VIIRSAODPixels, build_aod_hour_operator
    from cmaq_jax.obs.readers.tempo import TEMPOPixels, build_tempo_hour_operator
    from cmaq_jax.obs.readers.tropomi import (
        TROPOMIHCHOPixels,
        TROPOMINO2Pixels,
        build_tropomi_hcho_hour_operator,
        build_tropomi_no2_hour_operator,
    )

    assert DEFAULT_SATELLITE_ABS_FLOOR["aod"] == pytest.approx(0.03)
    assert DEFAULT_SATELLITE_ABS_FLOOR["tropomi_hcho"] == pytest.approx(2.0e-5)
    assert DEFAULT_SATELLITE_ABS_FLOOR["tempo_hcho"] == pytest.approx(2.0e-5)
    assert DEFAULT_SATELLITE_ABS_FLOOR["tropomi_no2"] == pytest.approx(3.0e-6)
    assert DEFAULT_SATELLITE_ABS_FLOOR["tempo_no2"] == pytest.approx(3.0e-6)

    # Resolver defaults and explicit overrides
    assert resolve_satellite_abs_floor("aod") == pytest.approx(0.03)
    assert resolve_satellite_abs_floor("aod", {"abs_floor": 0.05}) == pytest.approx(0.05)
    assert resolve_satellite_abs_floor("tropomi_hcho") == pytest.approx(2.0e-5)
    assert resolve_satellite_abs_floor("tropomi_no2") == pytest.approx(3.0e-6)
    assert resolve_satellite_abs_floor("tropomi_no2", {"abs_floor": 0.0}) == 0.0

    # Direct helper checks (floor binds when sqrt(...) < abs_floor, inactive otherwise)
    s_pix = compute_satellite_sigma(
        np.array([0.05, 0.50]), np.array([0.005, 0.05]), rel_repr=0.1, abs_floor=0.03
    )
    np.testing.assert_allclose(s_pix, [0.03, np.sqrt(0.05**2 + 0.05**2)], rtol=1.0e-12)

    s_so = compute_superob_sigma(0.05, np.array([0.01, 0.01, 0.01, 0.01]), rel_repr=0.1, abs_floor=0.03)
    assert s_so == pytest.approx(0.03)

    # superob_linear_rows applies abs_floor
    so_out = superob_linear_rows(
        cell_j=np.array([2, 2], dtype=np.int32),
        cell_i=np.array([3, 3], dtype=np.int32),
        y=np.array([0.02, 0.02]),
        precision=np.array([0.005, 0.005]),
        row=np.array([0, 1], dtype=np.int32),
        flat_idx=np.array([10, 10], dtype=np.int32),
        w=np.array([1.0, 1.0]),
        rel_repr=0.1,
        abs_floor=0.03,
    )
    assert so_out["sigma"][0] == pytest.approx(0.03)

    # Verify default floors and custom overrides in every satellite hour operator builder
    proj = _small_proj(ny=8, nx=8)
    lat_c, lon_c = proj.xy_to_latlon(proj.xorig + 4.5 * proj.xcell, proj.yorig + 4.5 * proj.ycell)
    xc = proj.xorig + np.array([4.2, 4.8, 4.8, 4.2], dtype=np.float64) * proj.xcell
    yc = proj.yorig + np.array([4.2, 4.2, 4.8, 4.8], dtype=np.float64) * proj.ycell
    lat_box, lon_box = proj.xy_to_latlon(xc, yc)
    nz, ny, nx = 4, 8, 8
    air_mass = np.full((nz, ny, nx), 2500.0, dtype=np.float64)
    p_edges = np.broadcast_to(
        np.array([101_325.0, 80_000.0, 50_000.0, 20_000.0, 5_000.0])[:, None, None],
        (nz + 1, ny, nx),
    ).copy()
    tm5_a = np.array([[0.0, 0.0], [0.0, 5000.0]], dtype=np.float64)
    tm5_b = np.array([[1.0, 0.5], [0.5, 0.0]], dtype=np.float64)

    # AOD: tiny precision -> default 0.03 floor binds; custom 0.06 override binds
    aod_pix = VIIRSAODPixels(
        y=np.array([0.05]),
        precision=np.array([0.004]),
        qa_flag=np.array([3], dtype=np.int32),
        lat=np.array([lat_c]),
        lon=np.array([lon_c]),
        lat_corners=lat_box[None, :],
        lon_corners=lon_box[None, :],
        time_utc=np.array([1_656_698_400.0]),
    )
    for superobs in (True, False):
        op_def = build_aod_hour_operator(aod_pix, proj=proj, boundary_cells=1, superobs=superobs, rel_repr=0.1)
        assert op_def["sigma"][0] == pytest.approx(0.03)
        op_ovr = build_aod_hour_operator(
            aod_pix, proj=proj, boundary_cells=1, superobs=superobs, rel_repr=0.1, abs_floor=0.06
        )
        assert op_ovr["sigma"][0] == pytest.approx(0.06)

    # TROPOMI NO2: default 3e-6 floor binds; custom 8e-6 override binds
    no2_pix = TROPOMINO2Pixels(
        y=np.array([5.0e-6]),
        precision=np.array([1.0e-6]),
        ak_total=np.array([[1.0, 1.0]]),
        amf_trop=np.array([1.0]),
        amf_total=np.array([1.0]),
        tropopause_idx=np.array([1], dtype=np.int32),
        tm5_a=tm5_a,
        tm5_b=tm5_b,
        surface_pressure=np.array([101_325.0]),
        qa_value=np.array([1.0]),
        lat=np.array([lat_c]),
        lon=np.array([lon_c]),
        lat_corners=lat_box[None, :],
        lon_corners=lon_box[None, :],
        time_utc=np.array([1_656_698_400.0]),
    )
    for superobs in (True, False):
        op_no2 = build_tropomi_no2_hour_operator(
            no2_pix, proj=proj, air_mass_3d=air_mass, p_edges_3d=p_edges,
            no2_species_idx=0, boundary_cells=1, superobs=superobs, rel_repr=0.1,
        )
        assert op_no2["sigma"][0] == pytest.approx(3.0e-6)
        op_no2_ovr = build_tropomi_no2_hour_operator(
            no2_pix, proj=proj, air_mass_3d=air_mass, p_edges_3d=p_edges,
            no2_species_idx=0, boundary_cells=1, superobs=superobs, rel_repr=0.1, abs_floor=8.0e-6,
        )
        assert op_no2_ovr["sigma"][0] == pytest.approx(8.0e-6)

    # TROPOMI HCHO: default 2e-5 floor binds; custom 5e-5 override binds
    hcho_pix = TROPOMIHCHOPixels(
        y=np.array([3.0e-5]),
        precision=np.array([5.0e-6]),
        ak=np.array([[1.0, 1.0]]),
        apriori_vmr=np.array([[1.0e-9, 5.0e-10]]),
        tropopause_idx=np.array([1], dtype=np.int32),
        tm5_a=tm5_a,
        tm5_b=tm5_b,
        surface_pressure=np.array([101_325.0]),
        qa_value=np.array([1.0]),
        lat=np.array([lat_c]),
        lon=np.array([lon_c]),
        lat_corners=lat_box[None, :],
        lon_corners=lon_box[None, :],
        time_utc=np.array([1_656_698_400.0]),
    )
    for superobs in (True, False):
        op_hcho = build_tropomi_hcho_hour_operator(
            hcho_pix, proj=proj, air_mass_3d=air_mass, p_edges_3d=p_edges,
            form_species_idx=0, boundary_cells=1, superobs=superobs, rel_repr=0.1,
        )
        assert op_hcho["sigma"][0] == pytest.approx(2.0e-5)
        op_hcho_ovr = build_tropomi_hcho_hour_operator(
            hcho_pix, proj=proj, air_mass_3d=air_mass, p_edges_3d=p_edges,
            form_species_idx=0, boundary_cells=1, superobs=superobs, rel_repr=0.1, abs_floor=5.0e-5,
        )
        assert op_hcho_ovr["sigma"][0] == pytest.approx(5.0e-5)

    # TEMPO NO2 & HCHO defaults (3e-6 and 2e-5)
    for sp, exp_fl in (("NO2", 3.0e-6), ("HCHO", 2.0e-5)):
        tpix = TEMPOPixels(
            species=sp,
            y=np.array([1.0e-6]),
            precision=np.array([1.0e-7]),
            scattering_weights=np.array([[1.0, 1.0]]),
            amf=np.array([1.0]),
            eta_a_pa=np.array([0.0, 0.0, 5000.0]),
            eta_b=np.array([1.0, 0.5, 0.0]),
            surface_pressure=np.array([101_325.0]),
            tropopause_pressure=np.array([0.0]),
            quality_flag=np.array([0], dtype=np.int32),
            lat=np.array([lat_c]),
            lon=np.array([lon_c]),
            lat_corners=lat_box[None, :],
            lon_corners=lon_box[None, :],
            time_utc=np.array([1_656_698_400.0]),
        )
        op_t = build_tempo_hour_operator(
            tpix, proj=proj, air_mass_3d=air_mass, p_edges_3d=p_edges,
            species_idx=0, boundary_cells=1, superobs=True, rel_repr=0.1,
        )
        assert op_t["sigma"][0] == pytest.approx(exp_fl)


def test_evaluate_only_diagnostics_cost_gradient_and_persistence(tmp_path: Path) -> None:
    """Verify evaluate_only per product: in diagnostics, excluded from J_obs/grads, default True for cris_nh3."""
    from types import SimpleNamespace

    from cmaq_jax.obs.batch import (
        ObsBundleLoader,
        ObservationsConfig,
        load_obs_hour_npz,
        save_obs_hour_npz,
    )
    from cmaq_jax.obs.cost import ObsEvalAccumulator, compute_obs_equivalents, obs_batch_cost, obs_hour_loss

    # 1. Config defaults: True for cris_nh3, False for all others; explicit override works
    cfg = ObservationsConfig.from_mapping(
        {
            "obs_bundle_dir": str(tmp_path / "obs_b"),
            "products": [
                {"type": "surface_aqs", "species": ["O3"]},
                {"type": "tropomi_no2"},
                {"type": "aod", "evaluate_only": True},
                {"type": "cris_nh3"},
            ],
        }
    )
    ev_map = cfg.product_evaluate_only_map()
    assert ev_map == {
        "surface_aqs_O3": False,
        "tropomi_no2": False,
        "aod": True,
        "cris_nh3": True,
    }
    cfg_cris_active = ObservationsConfig.from_mapping(
        {
            "obs_bundle_dir": str(tmp_path / "obs_b"),
            "products": [{"type": "cris_nh3", "evaluate_only": False}],
        }
    )
    assert cfg_cris_active.products[0].evaluate_only is False

    # 2. Build one active linear batch (O3) and one evaluate_only linear batch (NO2)
    b_active, m_active = pad_obs_batch(
        y=np.array([40.0]),
        sigma=np.array([2.0]),
        row=np.array([0], dtype=np.int32),
        flat_idx=np.array([0], dtype=np.int32),
        w=np.array([1000.0]),
        n_obs_max=1,
        n_nnz_max=1,
        product="surface_aqs_O3",
        species_index=0,
        field_source="aconc",
        operator_kind="point",
        weight=1.0,
        units="ppbV",
        evaluate_only=False,
        lat=np.array([35.0]),
        lon=np.array([-84.0]),
        time_utc=np.array([1_656_698_400.0]),
        is_surface=True,
    )
    b_eval, m_eval = pad_obs_batch(
        y=np.array([10.0]),
        sigma=np.array([1.0]),
        row=np.array([0], dtype=np.int32),
        flat_idx=np.array([0], dtype=np.int32),
        w=np.array([1000.0]),
        n_obs_max=1,
        n_nnz_max=1,
        product="surface_aqs_NO2",
        species_index=1,
        field_source="aconc",
        operator_kind="point",
        weight=1.0,
        units="ppbV",
        evaluate_only=True,
        lat=np.array([35.0]),
        lon=np.array([-84.0]),
        time_utc=np.array([1_656_698_400.0]),
        is_surface=True,
    )

    aconc = jnp.zeros((2, 2, 2, 2), dtype=jnp.float64).at[0, 0, 0, 0].set(0.050).at[0, 0, 0, 1].set(0.020)
    out_h = SimpleNamespace(aconc=aconc, nr_aconc=None, aero_aconc=None, aod_550=None)

    # Active batch contributes 0.5 * ((50 - 40)/2)^2 = 12.5; evaluate_only contributes 0.0
    assert float(obs_batch_cost(jnp.array([20.0]), b_eval)) == 0.0
    j_total = obs_hour_loss(out_h, (b_active, b_eval))
    np.testing.assert_allclose(float(j_total), 12.5, rtol=1.0e-12)

    # Gradient w.r.t. species 0 (active) is nonzero; w.r.t. species 1 (evaluate_only) is strictly 0.0
    g = jax.grad(lambda a: obs_hour_loss(SimpleNamespace(aconc=a, nr_aconc=None, aero_aconc=None, aod_550=None), (b_active, b_eval)))(aconc)
    assert float(g[0, 0, 0, 0]) == pytest.approx(2500.0)
    assert float(jnp.max(jnp.abs(g[..., 1]))) == 0.0

    # Forward diagnostics still evaluate BOTH products, while total_cost excludes evaluate_only
    h_map = compute_obs_equivalents(out_h, (b_active, b_eval))
    assert float(h_map["surface_aqs_O3"][0]) == pytest.approx(50.0)
    assert float(h_map["surface_aqs_NO2"][0]) == pytest.approx(20.0)

    acc = ObsEvalAccumulator()
    acc.add_hour(b_active, m_active, h_map["surface_aqs_O3"])
    acc.add_hour(b_eval, m_eval, h_map["surface_aqs_NO2"])
    summ = acc.summarize()
    assert summ["total_cost"] == pytest.approx(12.5)
    assert summ["products"]["surface_aqs_O3"]["evaluate_only"] is False
    assert summ["products"]["surface_aqs_O3"]["cost"] == pytest.approx(12.5)
    assert summ["products"]["surface_aqs_NO2"]["evaluate_only"] is True
    assert summ["products"]["surface_aqs_NO2"]["n"] == 1
    assert summ["products"]["surface_aqs_NO2"]["mean_model"] == pytest.approx(20.0)
    assert summ["products"]["surface_aqs_NO2"]["mb"] == pytest.approx(10.0)
    assert summ["products"]["surface_aqs_NO2"]["cost"] == 0.0

    # 3. NPZ persistence & runtime override via load_obs_hour_npz / ObsBundleLoader
    npz_path = tmp_path / "hour_0000.npz"
    save_obs_hour_npz(npz_path, b_eval, m_eval)
    b_loaded, _ = load_obs_hour_npz(npz_path, as_jax=False)
    assert b_loaded.evaluate_only is True
    b_override, _ = load_obs_hour_npz(npz_path, evaluate_only_override=False, as_jax=False)
    assert b_override.evaluate_only is False


def test_obs_equiv_offline_matches_online_operators(tmp_path: Path) -> None:
    """Verify scripts/obs_equiv_offline.py matches online compute_obs_equivalents across all field sources."""
    import importlib.util
    import json
    from types import SimpleNamespace

    from cmaq_jax.obs.batch import save_obs_hour_npz, write_obs_bundle_manifest
    from cmaq_jax.obs.cost import ObsEvalAccumulator, compute_obs_equivalents

    nz, ny, nx, ns, n_nr = 3, 4, 4, 2, 1
    rng = np.random.default_rng(123)
    gas_f64 = rng.uniform(0.01, 0.10, size=(nz, ny, nx, ns))
    nr_f64 = rng.uniform(0.001, 0.010, size=(nz, ny, nx, n_nr))
    aod_f64 = rng.uniform(0.05, 0.40, size=(ny, nx))
    pm25_f64 = rng.uniform(2.0, 15.0, size=(nz, ny, nx))

    # Build a synthetic obs bundle with 4 products covering aconc, pm25, aod_550, nr_aconc (cris_log evaluate_only)
    obs_dir = tmp_path / "obs_bundle"
    b_o3, m_o3 = pad_obs_batch(
        y=np.array([45.0]),
        sigma=np.array([4.5]),
        row=np.array([0], dtype=np.int32),
        flat_idx=np.array([1 * nx + 2], dtype=np.int32),
        w=np.array([1000.0]),
        n_obs_max=1,
        n_nnz_max=1,
        product="surface_aqs_O3",
        species_index=0,
        field_source="aconc",
        operator_kind="point",
        weight=1.0,
        units="ppbV",
        lat=np.array([35.0]),
        lon=np.array([-84.0]),
        time_utc=np.array([1_656_698_400.0]),
        is_surface=True,
        as_jax=False,
    )
    b_pm, m_pm = pad_obs_batch(
        y=np.array([8.0]),
        sigma=np.array([1.0]),
        row=np.array([0], dtype=np.int32),
        flat_idx=np.array([2 * nx + 1], dtype=np.int32),
        w=np.array([1.0]),
        n_obs_max=1,
        n_nnz_max=1,
        product="surface_aqs_PM25",
        species_index=-1,
        field_source="pm25",
        operator_kind="point",
        weight=1.0,
        units="ug m^-3",
        lat=np.array([35.0]),
        lon=np.array([-84.0]),
        time_utc=np.array([1_656_698_400.0]),
        is_surface=True,
        as_jax=False,
    )
    b_aod, m_aod = pad_obs_batch(
        y=np.array([0.20]),
        sigma=np.array([0.03]),
        row=np.array([0, 0], dtype=np.int32),
        flat_idx=np.array([1 * nx + 1, 1 * nx + 2], dtype=np.int32),
        w=np.array([0.4, 0.6]),
        n_obs_max=1,
        n_nnz_max=2,
        product="aod",
        species_index=-1,
        field_source="aod_550",
        operator_kind="aod",
        weight=1.0,
        units="1",
        lat=np.array([35.0]),
        lon=np.array([-84.0]),
        time_utc=np.array([1_656_698_400.0]),
        as_jax=False,
    )
    b_cris, m_cris = pad_obs_batch(
        y=np.array([-19.0]),
        sigma=np.array([2.5]),
        row=np.array([0, 1], dtype=np.int32),
        flat_idx=np.array([0 * ny * nx + 5, 1 * ny * nx + 5], dtype=np.int32),
        w=np.array([1.0e-6, 1.0e-6]),
        n_obs_max=1,
        n_nnz_max=2,
        product="cris_nh3",
        species_index=0,
        field_source="nr_aconc",
        operator_kind="cris_log",
        weight=1.0,
        units="ln(VMR)",
        cris_ln_xa=np.array([[-19.5, -20.5]]),
        cris_ak=np.array([[[0.7, 0.1], [0.1, 0.5]]]),
        cris_col_w=np.array([[0.6, 0.4]]),
        cris_floor=1.0e-15,
        evaluate_only=True,
        lat=np.array([35.0]),
        lon=np.array([-84.0]),
        time_utc=np.array([1_656_698_400.0]),
        as_jax=False,
    )
    prods_info = []
    for b, m, ptype in (
        (b_o3, m_o3, "surface_aqs"),
        (b_pm, m_pm, "surface_aqs"),
        (b_aod, m_aod, "aod"),
        (b_cris, m_cris, "cris_nh3"),
    ):
        save_obs_hour_npz(obs_dir / b.product / "hour_0000.npz", b, m)
        prods_info.append(
            {
                "product": b.product,
                "type": ptype,
                "units": b.units,
                "weight": b.weight,
                "evaluate_only": b.evaluate_only,
                "counts_per_hour": [1],
                "total_obs": 1,
                "n_obs_max": 1,
                "n_nnz_max": int(b.row.size),
            }
        )
    write_obs_bundle_manifest(
        obs_dir,
        model_bundle_dir=tmp_path / "dummy_model",
        grid_meta={"gdnam": "TEST", "sdate": 2022182, "stime": 0, "mech_name": "cb6r5_ae7_aq"},
        grid_shape=(nz, ny, nx),
        n_hours=1,
        products_info=prods_info,
    )

    # Save float32 aconc_aelmo_hour_0000.npz just like run_12se1_gpu.py
    aconc_dir = tmp_path / "aconc"
    aconc_dir.mkdir()
    np.savez(
        aconc_dir / "aconc_aelmo_hour_0000.npz",
        gas_aconc=gas_f64.astype(np.float32),
        nr_aconc=nr_f64.astype(np.float32),
        aod_550=aod_f64.astype(np.float32),
        aelmo_PM25_TOT=pm25_f64.astype(np.float32),
    )

    # Run scripts/obs_equiv_offline.py via YAML config
    out_dir = tmp_path / "offline_out"
    cfg_path = tmp_path / "offline.yaml"
    cfg_path.write_text(
        f"aconc_dir: {aconc_dir}\n"
        f"obs_bundle_dir: {obs_dir}\n"
        f"output_dir: {out_dir}\n"
        "write_obs_equiv: true\n",
        encoding="utf-8",
    )
    import sys

    spec_o = importlib.util.spec_from_file_location(
        "_obs_equiv_offline_test",
        Path(__file__).resolve().parents[1] / "scripts" / "obs_equiv_offline.py",
    )
    mod_o = importlib.util.module_from_spec(spec_o)  # type: ignore[arg-type]
    sys.modules[spec_o.name] = mod_o  # type: ignore[union-attr]
    try:
        spec_o.loader.exec_module(mod_o)  # type: ignore[union-attr]
    finally:
        sys.modules.pop(spec_o.name, None)  # type: ignore[union-attr]
    res = mod_o.main([str(cfg_path)])
    assert res["hours_evaluated"] == [0]
    assert res["equiv_files_written"] == 4

    # Online reference on exact float64 state
    hr_online = SimpleNamespace(
        aconc=jnp.asarray(gas_f64, dtype=jnp.float64),
        nr_aconc=jnp.asarray(nr_f64, dtype=jnp.float64),
        aero_aconc=None,
        aod_550=jnp.asarray(aod_f64, dtype=jnp.float64),
        pm25_tot=jnp.asarray(pm25_f64, dtype=jnp.float64),
    )
    batches_jax = tuple(
        pad_obs_batch(
            y=b.y, sigma=b.sigma, row=b.row, flat_idx=b.flat_idx, w=b.w,
            n_obs_max=1, n_nnz_max=int(b.row.size), product=b.product,
            species_index=b.species_index, field_source=b.field_source,
            operator_kind=b.operator_kind, weight=b.weight, units=b.units,
            cris_ln_xa=b.cris_ln_xa, cris_ak=b.cris_ak, cris_col_w=b.cris_col_w,
            cris_floor=b.cris_floor, evaluate_only=b.evaluate_only, as_jax=True,
        )[0]
        for b in (b_o3, b_pm, b_aod, b_cris)
    )
    h_online = compute_obs_equivalents(hr_online, batches_jax)
    for b in (b_o3, b_pm, b_aod, b_cris):
        eq_p = out_dir / "obs_equiv" / b.product / "obs_equiv_hour_0000.npz"
        assert eq_p.is_file()
        with np.load(eq_p) as d:
            np.testing.assert_allclose(d["h"], h_online[b.product], rtol=1.0e-6, atol=1.0e-6)

    summ = json.loads((out_dir / "obs_summary.json").read_text())
    assert summ["products"]["cris_nh3"]["evaluate_only"] is True
    assert summ["products"]["cris_nh3"]["cost"] == 0.0
    assert summ["products"]["cris_nh3"]["n"] == 1
    assert summ["total_cost"] > 0.0
    assert summ["total_cost"] == pytest.approx(
        summ["products"]["surface_aqs_O3"]["cost"]
        + summ["products"]["surface_aqs_PM25"]["cost"]
        + summ["products"]["aod"]["cost"]
    )
