"""Unit tests for horizontal grid mapping (Validation Tests 1 & 2, §3 & §6)."""

from __future__ import annotations

import numpy as np
import pytest

from cmaq_jax.obs.grid_map import (
    LCCProjection,
    compute_footprint_weights,
    compute_point_weights,
    superob_linear_rows,
)


def _make_12se1_projection() -> LCCProjection:
    """Official EPA CMAQ v6.0 12SE1 Lambert Conformal grid parameters."""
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
        ny=80,
        nx=100,
    )


def test_1_projection_round_trip_12se1() -> None:
    """Validation Test 1 (§3.1 / §6.1): LCC round trip on 12SE1 grid parameters within 50 m."""
    proj = _make_12se1_projection()
    xc, yc = proj.cell_center_xy()
    lat_f64, lon_f64 = proj.xy_to_latlon(xc, yc)

    # Exact float64 round trip
    x_rt64, y_rt64 = proj.latlon_to_xy(lat_f64, lon_f64)
    err_f64 = np.hypot(x_rt64 - xc, y_rt64 - yc)
    assert float(np.max(err_f64)) < 1.0e-6

    # Float32 lat/lon (as stored in grid.npz) recovers cell centers within 50 m
    lat_f32 = lat_f64.astype(np.float32)
    lon_f32 = lon_f64.astype(np.float32)
    x_rt32, y_rt32 = proj.latlon_to_xy(lat_f32, lon_f32)
    err_f32 = np.hypot(x_rt32 - xc, y_rt32 - yc)
    assert float(np.max(err_f32)) < 50.0

    # Verify projection origin (xcent, ycent) maps to (0, 0)
    xo, yo = proj.latlon_to_xy(proj.ycent, proj.xcent)
    np.testing.assert_allclose([xo, yo], [0.0, 0.0], atol=1.0e-8)

    # Also test tangent-cone LCC (p_alp == p_bet) and xcent != p_gam offset
    proj_tan = LCCProjection(
        p_alp=38.0,
        p_bet=38.0,
        p_gam=-95.0,
        xcent=-90.0,
        ycent=38.0,
        xorig=-120_000.0,
        yorig=-120_000.0,
        xcell=12_000.0,
        ycell=12_000.0,
        ny=20,
        nx=20,
    )
    xo_t, yo_t = proj_tan.latlon_to_xy(proj_tan.ycent, proj_tan.xcent)
    np.testing.assert_allclose([xo_t, yo_t], [0.0, 0.0], atol=1.0e-7)
    xct, yct = proj_tan.cell_center_xy()
    lat_t, lon_t = proj_tan.xy_to_latlon(xct, yct)
    xrt_t, yrt_t = proj_tan.latlon_to_xy(lat_t, lon_t)
    assert float(np.max(np.hypot(xrt_t - xct, yrt_t - yct))) < 1.0e-6


def test_2_footprint_fractions_single_cell_and_four_cell_straddle() -> None:
    """Validation Test 2 (§3.3 / §6.2): exact 1-cell footprint and 4-cell straddling footprint."""
    proj = _make_12se1_projection()

    # Pixel 0: exactly covers cell (j=10, i=15) -> x in [15, 16], y in [10, 11]
    j0, i0 = 10, 15
    x_corners_0 = proj.xorig + np.array([i0, i0 + 1, i0 + 1, i0], dtype=np.float64) * proj.xcell
    y_corners_0 = proj.yorig + np.array([j0, j0, j0 + 1, j0 + 1], dtype=np.float64) * proj.ycell
    lat_c0, lon_c0 = proj.xy_to_latlon(x_corners_0, y_corners_0)
    lat_m0, lon_m0 = proj.xy_to_latlon(
        proj.xorig + (i0 + 0.5) * proj.xcell,
        proj.yorig + (j0 + 0.5) * proj.ycell,
    )

    # Pixel 1: straddles 4 cells around vertex (i=20, j=12): x in [19.5, 20.5], y in [11.5, 12.5]
    x_corners_1 = proj.xorig + np.array([19.5, 20.5, 20.5, 19.5], dtype=np.float64) * proj.xcell
    y_corners_1 = proj.yorig + np.array([11.5, 11.5, 12.5, 12.5], dtype=np.float64) * proj.ycell
    lat_c1, lon_c1 = proj.xy_to_latlon(x_corners_1, y_corners_1)
    lat_m1, lon_m1 = proj.xy_to_latlon(
        proj.xorig + 20.0 * proj.xcell,
        proj.yorig + 12.0 * proj.ycell,
    )

    fw = compute_footprint_weights(
        proj,
        lat_center=np.array([lat_m0, lat_m1]),
        lon_center=np.array([lon_m0, lon_m1]),
        lat_corners=np.stack([lat_c0, lat_c1], axis=0),
        lon_corners=np.stack([lon_c0, lon_c1], axis=0),
        footprint="subsample",
        subsample_n=6,  # even n splits [19.5, 20.5] symmetrically into 0.25 each
        boundary_cells=3,
    )

    assert fw.obs_indices.tolist() == [0, 1]

    # Pixel 0: fraction 1.0 in cell (10, 15)
    m0 = fw.row == 0
    assert int(np.sum(m0)) == 1
    assert int(fw.j_idx[m0][0]) == j0
    assert int(fw.i_idx[m0][0]) == i0
    np.testing.assert_allclose(fw.frac[m0][0], 1.0, atol=1.0e-12)

    # Pixel 1: straddles (11,19), (11,20), (12,19), (12,20), fractions sum to 1.0
    m1 = fw.row == 1
    cells_1 = set(zip(fw.j_idx[m1].tolist(), fw.i_idx[m1].tolist()))
    assert cells_1 == {(11, 19), (11, 20), (12, 19), (12, 20)}
    np.testing.assert_allclose(np.sum(fw.frac[m1]), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(fw.frac[m1], 0.25, atol=1.0e-12)

    # Odd subsample_n=5 also sums strictly to 1.0 (within lattice resolution of 0.25)
    fw5 = compute_footprint_weights(
        proj,
        lat_center=np.array([lat_m1]),
        lon_center=np.array([lon_m1]),
        lat_corners=lat_c1[None, :],
        lon_corners=lon_c1[None, :],
        footprint="subsample",
        subsample_n=5,
        boundary_cells=3,
    )
    np.testing.assert_allclose(np.sum(fw5.frac), 1.0, atol=1.0e-12)

    # footprint="center" assigns full weight 1.0 to the center cell
    fw_ctr = compute_footprint_weights(
        proj,
        lat_center=np.array([lat_m0]),
        lon_center=np.array([lon_m0]),
        footprint="center",
        boundary_cells=3,
    )
    assert fw_ctr.j_idx.tolist() == [j0]
    assert fw_ctr.i_idx.tolist() == [i0]
    np.testing.assert_allclose(fw_ctr.frac, [1.0], atol=1.0e-12)


def test_point_weights_nearest_bilinear_and_boundary_buffer() -> None:
    """Point mapping drops out-of-domain and boundary-buffer sites; bilinear reproduces linear fields."""
    proj = _make_12se1_projection()
    # Site 0: interior at (i=10.75, j=15.25) -> nearest cell (15, 10); bilinear over (14..15, 10..11)
    # Site 1: inside boundary buffer (i=1.5, j=15.5) -> dropped for boundary_cells=3
    # Site 2: outside domain (i=-5.0, j=15.5) -> dropped
    fx = np.array([10.75, 1.5, -5.0])
    fy = np.array([15.25, 15.5, 15.5])
    lat, lon = proj.xy_to_latlon(proj.xorig + fx * proj.xcell, proj.yorig + fy * proj.ycell)

    pw_near = compute_point_weights(proj, lat, lon, horizontal="nearest", boundary_cells=3)
    assert pw_near.obs_indices.tolist() == [0]
    assert pw_near.cell_j.tolist() == [15]
    assert pw_near.cell_i.tolist() == [10]
    np.testing.assert_allclose(pw_near.weight, [1.0])

    pw_bil = compute_point_weights(proj, lat, lon, horizontal="bilinear", boundary_cells=3)
    assert pw_bil.obs_indices.tolist() == [0]
    np.testing.assert_allclose(np.sum(pw_bil.weight), 1.0, atol=1.0e-12)

    # Bilinear interpolation reproduces an arbitrary affine function a*i_c + b*j_c + c exactly
    ii, jj = np.meshgrid(np.arange(proj.nx, dtype=np.float64) + 0.5,
                         np.arange(proj.ny, dtype=np.float64) + 0.5,
                         indexing="xy")
    field = 3.0 * ii - 2.0 * jj + 7.5
    interp_val = float(np.sum(pw_bil.weight * field[pw_bil.j_idx, pw_bil.i_idx]))
    exact_val = 3.0 * 10.75 - 2.0 * 15.25 + 7.5
    np.testing.assert_allclose(interp_val, exact_val, atol=1.0e-11)


def test_superob_linear_rows_averages_operator_and_error() -> None:
    """Superob averages linear operator rows and applies precision^2/n + (rel_repr*y)^2."""
    # Two pixels in cell (4, 5), one pixel in cell (6, 7)
    y = np.array([2.0e-5, 4.0e-5, 5.0e-5])
    prec = np.array([1.0e-5, 1.0e-5, 2.0e-5])
    cj = np.array([4, 4, 6], dtype=np.int32)
    ci = np.array([5, 5, 7], dtype=np.int32)
    # Pixel 0 has weights on flat_idx [10, 11]; Pixel 1 on [10, 12]; Pixel 2 on [20]
    row = np.array([0, 0, 1, 1, 2], dtype=np.int32)
    flat_idx = np.array([10, 11, 10, 12, 20], dtype=np.int32)
    w = np.array([0.6, 0.4, 0.2, 0.8, 1.0], dtype=np.float64)

    so = superob_linear_rows(
        cell_j=cj,
        cell_i=ci,
        y=y,
        precision=prec,
        row=row,
        flat_idx=flat_idx,
        w=w,
        rel_repr=0.1,
    )

    assert so["y"].shape == (2,)
    np.testing.assert_allclose(so["y"], [3.0e-5, 5.0e-5])
    assert so["n_pixels"].tolist() == [2, 1]

    # Superob 0 error: sqrt(prec^2 / 2 + (0.1 * 3e-5)^2)
    exp_sig0 = np.sqrt((1.0e-5) ** 2 / 2.0 + (0.1 * 3.0e-5) ** 2)
    exp_sig1 = np.sqrt((2.0e-5) ** 2 / 1.0 + (0.1 * 5.0e-5) ** 2)
    np.testing.assert_allclose(so["sigma"], [exp_sig0, exp_sig1], rtol=1.0e-12)

    # Check averaged operator equals average of individual pixel operators on random field
    rng = np.random.default_rng(42)
    field = rng.uniform(0.0, 10.0, size=30)
    h_pix = np.zeros(3)
    for r, fi, ww in zip(row, flat_idx, w):
        h_pix[r] += ww * field[fi]
    h_so = np.zeros(2)
    for r, fi, ww in zip(so["row"], so["flat_idx"], so["w"]):
        h_so[r] += ww * field[fi]
    np.testing.assert_allclose(h_so, [0.5 * (h_pix[0] + h_pix[1]), h_pix[2]], rtol=1.0e-13)
