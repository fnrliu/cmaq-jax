"""Horizontal grid mapping for CMAQ-JAX observation operators (NumPy-only).

Implements:
  - Spherical Lambert Conformal Conic (IOAPI ``GDTYP=2``) forward and inverse
    projection on a sphere of radius ``R = 6,370,000 m`` (CMAQ/WRF default).
  - Point observation weights (``nearest`` or ``bilinear``) with domain and
    boundary-buffer filtering.
  - Satellite pixel footprint-to-grid overlap fractions via ``n x n`` lattice
    sub-sampling in projected coordinates (with exact bilinear-quad Jacobian
    area weighting) or fast pixel-centre assignment (``footprint="center"``).
  - Super-observation averaging of linear operator rows by grid cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

# CMAQ/WRF spherical Earth radius [m] (matches cmaq_jax.io_cmaq.REARTH_M)
REARTH_M: float = 6_370_000.0


def _wrap_lon_deg(lon_deg: np.ndarray) -> np.ndarray:
    """Wrap longitudes to ``[-180, 180)`` degrees."""
    return (np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _wrap_delta_rad(dlon_rad: np.ndarray) -> np.ndarray:
    """Wrap longitude differences to ``(-pi, pi]`` radians."""
    return (np.asarray(dlon_rad, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class LCCProjection:
    """Spherical Lambert Conformal Conic projection matching IOAPI ``GDTYP=2``.

    Cell ``(j, i)`` (row ``j in 0..ny-1`` along y, column ``i in 0..nx-1`` along x)
    spans ``x in [xorig + i * xcell, xorig + (i + 1) * xcell]`` and
    ``y in [yorig + j * ycell, yorig + (j + 1) * ycell]``.

    Attributes:
        p_alp: First standard parallel ``P_ALP`` ``[deg N]``.
        p_bet: Second standard parallel ``P_BET`` ``[deg N]``.
        p_gam: Central meridian ``P_GAM`` ``[deg E]``.
        xcent: Projection origin longitude ``XCENT`` ``[deg E]``.
        ycent: Projection origin latitude ``YCENT`` ``[deg N]``.
        xorig: Southwest grid corner x-coordinate ``XORIG`` ``[m]``.
        yorig: Southwest grid corner y-coordinate ``YORIG`` ``[m]``.
        xcell: Grid spacing in x ``XCELL`` ``[m]``.
        ycell: Grid spacing in y ``YCELL`` ``[m]``.
        ny: Number of grid rows (y-direction).
        nx: Number of grid columns (x-direction).
        r_earth: Spherical Earth radius ``[m]`` (default ``6_370_000.0``).
    """

    p_alp: float
    p_bet: float
    p_gam: float
    xcent: float
    ycent: float
    xorig: float
    yorig: float
    xcell: float
    ycell: float
    ny: int
    nx: int
    r_earth: float = REARTH_M

    def __post_init__(self) -> None:
        if self.xcell <= 0.0 or self.ycell <= 0.0:
            raise ValueError(f"xcell and ycell must be > 0, got ({self.xcell}, {self.ycell}).")
        if self.ny <= 0 or self.nx <= 0:
            raise ValueError(f"ny and nx must be > 0, got ({self.ny}, {self.nx}).")
        if self.r_earth <= 0.0:
            raise ValueError(f"r_earth must be > 0, got {self.r_earth}.")

    @classmethod
    def from_grid_meta(
        cls,
        grid_meta: Mapping[str, object],
        *,
        ny: int | None = None,
        nx: int | None = None,
    ) -> LCCProjection:
        """Construct from ``load_grid_metadata()`` output (requires ``gdtyp == 2``)."""
        gdtyp = int(grid_meta.get("gdtyp", 2))
        if gdtyp != 2:
            raise ValueError(
                f"LCCProjection requires IOAPI Lambert conformal gdtyp=2, got gdtyp={gdtyp}."
            )
        if ny is None or nx is None:
            lat = grid_meta.get("lat")
            if lat is None:
                raise ValueError("Cannot infer (ny, nx) without 'lat' in grid_meta; pass ny and nx.")
            lat_arr = np.asarray(lat)
            ny = int(lat_arr.shape[0])
            nx = int(lat_arr.shape[1])

        req = ("p_alp", "p_bet", "p_gam", "xcent", "ycent", "xorig", "yorig", "xcell", "ycell")
        missing = [k for k in req if k not in grid_meta or grid_meta[k] is None]
        if missing:
            raise ValueError(f"Missing required LCC grid metadata keys: {missing}.")

        return cls(
            p_alp=float(grid_meta["p_alp"]),  # type: ignore[arg-type]
            p_bet=float(grid_meta["p_bet"]),  # type: ignore[arg-type]
            p_gam=float(grid_meta["p_gam"]),  # type: ignore[arg-type]
            xcent=float(grid_meta["xcent"]),  # type: ignore[arg-type]
            ycent=float(grid_meta["ycent"]),  # type: ignore[arg-type]
            xorig=float(grid_meta["xorig"]),  # type: ignore[arg-type]
            yorig=float(grid_meta["yorig"]),  # type: ignore[arg-type]
            xcell=float(grid_meta["xcell"]),  # type: ignore[arg-type]
            ycell=float(grid_meta["ycell"]),  # type: ignore[arg-type]
            ny=int(ny),
            nx=int(nx),
        )

    def _constants(self) -> tuple[float, float, float, float, float, float]:
        """Compute Snyder spherical LCC constants ``(n, F, rho0, lam0, x_off, y_off)``."""
        phi1 = np.deg2rad(self.p_alp)
        phi2 = np.deg2rad(self.p_bet)
        phi0 = np.deg2rad(self.ycent)
        lam0 = np.deg2rad(self.p_gam)
        lam_c = np.deg2rad(self.xcent)

        t1 = np.tan(0.25 * np.pi + 0.5 * phi1)
        t2 = np.tan(0.25 * np.pi + 0.5 * phi2)
        if abs(phi1 - phi2) < 1.0e-10:
            n = float(np.sin(phi1))
        else:
            n = float(np.log(np.cos(phi1) / np.cos(phi2)) / np.log(t2 / t1))
        if abs(n) < 1.0e-12:
            raise ValueError(
                f"Degenerate Lambert cone constant n={n} for p_alp={self.p_alp}, p_bet={self.p_bet}."
            )

        f_const = float(np.cos(phi1) * (t1**n) / n)
        t0 = np.tan(0.25 * np.pi + 0.5 * phi0)
        rho0 = float(self.r_earth * f_const / (t0**n))

        # Offset so (xcent, ycent) always maps strictly to (0, 0), even if xcent != p_gam
        dlam_c = float(_wrap_delta_rad(np.asarray(lam_c - lam0)))
        theta_c = n * dlam_c
        x_off = float(rho0 * np.sin(theta_c))
        y_off = float(rho0 - rho0 * np.cos(theta_c))
        return n, f_const, rho0, float(lam0), x_off, y_off

    def latlon_to_xy(
        self,
        lat_deg: np.ndarray | float,
        lon_deg: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project geographic ``(lat, lon)`` ``[deg]`` to Lambert ``(x, y)`` ``[m]``."""
        lat = np.asarray(lat_deg, dtype=np.float64)
        lon = np.asarray(lon_deg, dtype=np.float64)
        n, f_const, rho0, lam0, x_off, y_off = self._constants()

        phi = np.deg2rad(lat)
        lam = np.deg2rad(lon)
        t = np.tan(0.25 * np.pi + 0.5 * phi)
        rho = self.r_earth * f_const / np.power(t, n)
        theta = n * _wrap_delta_rad(lam - lam0)

        x = rho * np.sin(theta) - x_off
        y = (rho0 - rho * np.cos(theta)) - y_off
        return x, y

    def xy_to_latlon(
        self,
        x_m: np.ndarray | float,
        y_m: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inverse-project Lambert ``(x, y)`` ``[m]`` to geographic ``(lat, lon)`` ``[deg]``."""
        x = np.asarray(x_m, dtype=np.float64)
        y = np.asarray(y_m, dtype=np.float64)
        n, f_const, rho0, lam0, x_off, y_off = self._constants()

        xr = x + x_off
        yr = y + y_off
        dy = rho0 - yr
        sign_n = 1.0 if n > 0.0 else -1.0
        rho = sign_n * np.hypot(xr, dy)

        if n > 0.0:
            theta = np.arctan2(xr, dy)
        else:
            theta = np.arctan2(-xr, -dy)

        lam = lam0 + theta / n
        # phi = 2 * atan((R * F / rho)^(1/n)) - pi/2
        ratio = np.where(rho != 0.0, (self.r_earth * f_const) / np.where(rho != 0.0, rho, 1.0), np.inf)
        phi = np.where(
            rho == 0.0,
            sign_n * 0.5 * np.pi,
            2.0 * np.arctan(np.power(np.maximum(ratio, 0.0), 1.0 / n)) - 0.5 * np.pi,
        )
        return np.rad2deg(phi), _wrap_lon_deg(np.rad2deg(lam))

    def map_scale_factor(self, lat_deg: np.ndarray | float) -> np.ndarray:
        """Conformal map scale factor ``m(lat)`` ``[dimensionless]`` on the LCC sphere."""
        n, f_const, _, _, _, _ = self._constants()
        phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
        t = np.tan(0.25 * np.pi + 0.5 * phi)
        return (n * f_const) / (np.cos(phi) * np.power(t, n))

    def xy_to_grid_frac(
        self,
        x_m: np.ndarray | float,
        y_m: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert projected ``(x, y)`` ``[m]`` to fractional cell coords ``(fx, fy)``.

        Cell ``(j, i)`` spans ``fx in [i, i + 1)``, ``fy in [j, j + 1)``, with
        cell center at ``(i + 0.5, j + 0.5)``.
        """
        fx = (np.asarray(x_m, dtype=np.float64) - self.xorig) / self.xcell
        fy = (np.asarray(y_m, dtype=np.float64) - self.yorig) / self.ycell
        return fx, fy

    def latlon_to_grid_frac(
        self,
        lat_deg: np.ndarray | float,
        lon_deg: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project ``(lat, lon)`` ``[deg]`` directly to fractional cell coords ``(fx, fy)``."""
        x, y = self.latlon_to_xy(lat_deg, lon_deg)
        return self.xy_to_grid_frac(x, y)

    def cell_center_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D ``(x_c, y_c)`` ``[m]`` arrays of shape ``(ny, nx)`` at cell centers."""
        xc_1d = self.xorig + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.xcell
        yc_1d = self.yorig + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.ycell
        xc, yc = np.meshgrid(xc_1d, yc_1d, indexing="xy")
        return xc, yc

    def cell_center_latlon(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D ``(lat_c, lon_c)`` ``[deg]`` arrays of shape ``(ny, nx)`` at cell centers."""
        xc, yc = self.cell_center_xy()
        return self.xy_to_latlon(xc, yc)


@dataclass(frozen=True)
class PointWeights:
    """Horizontal mapping weights for accepted point observations.

    Attributes:
        obs_indices: Indices into the original input observation array ``(n_acc,)``.
        cell_j: Nearest row index ``j`` for each accepted observation ``(n_acc,)``.
        cell_i: Nearest col index ``i`` for each accepted observation ``(n_acc,)``.
        row: COO observation row index in ``0..n_acc-1``, shape ``(nnz,)``.
        j_idx: Grid row index for each COO entry, shape ``(nnz,)``.
        i_idx: Grid col index for each COO entry, shape ``(nnz,)``.
        weight: Horizontal interpolation weight for each COO entry, shape ``(nnz,)``.
    """

    obs_indices: np.ndarray
    cell_j: np.ndarray
    cell_i: np.ndarray
    row: np.ndarray
    j_idx: np.ndarray
    i_idx: np.ndarray
    weight: np.ndarray


def compute_point_weights(
    proj: LCCProjection,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    *,
    horizontal: str = "nearest",
    boundary_cells: int = 3,
) -> PointWeights:
    """Map point observations ``(lat, lon)`` onto the model horizontal grid.

    Drops observations outside the domain or within ``boundary_cells`` of any edge.

    Args:
        proj: Target :class:`LCCProjection`.
        lat_deg: Observation latitudes ``(n,)`` ``[deg N]``.
        lon_deg: Observation longitudes ``(n,)`` ``[deg E]``.
        horizontal: ``"nearest"`` (default) or ``"bilinear"`` over the 4
            surrounding cell centers.
        boundary_cells: Number of perimeter cells to exclude on each edge (default ``3``).

    Returns:
        :class:`PointWeights` with COO horizontal weights summing to ``1.0`` per site.
    """
    mode = str(horizontal).strip().lower()
    if mode not in ("nearest", "bilinear"):
        raise ValueError(f"horizontal must be 'nearest' or 'bilinear', got {horizontal!r}.")
    buf = int(boundary_cells)
    if buf < 0:
        raise ValueError(f"boundary_cells must be >= 0, got {boundary_cells}.")

    lat = np.asarray(lat_deg, dtype=np.float64).ravel()
    lon = np.asarray(lon_deg, dtype=np.float64).ravel()
    if lat.shape != lon.shape:
        raise ValueError(f"lat and lon shape mismatch: {lat.shape} vs {lon.shape}.")

    finite = np.isfinite(lat) & np.isfinite(lon)
    fx, fy = proj.latlon_to_grid_frac(
        np.where(finite, lat, 0.0),
        np.where(finite, lon, 0.0),
    )
    i_near = np.floor(fx).astype(np.int64)
    j_near = np.floor(fy).astype(np.int64)

    valid = (
        finite
        & (i_near >= buf)
        & (i_near < proj.nx - buf)
        & (j_near >= buf)
        & (j_near < proj.ny - buf)
    )
    obs_indices = np.nonzero(valid)[0].astype(np.int32)
    n_acc = int(obs_indices.size)
    if n_acc == 0:
        empty_i32 = np.zeros((0,), dtype=np.int32)
        empty_f64 = np.zeros((0,), dtype=np.float64)
        return PointWeights(
            obs_indices=empty_i32,
            cell_j=empty_i32,
            cell_i=empty_i32,
            row=empty_i32,
            j_idx=empty_i32,
            i_idx=empty_i32,
            weight=empty_f64,
        )

    cj = j_near[obs_indices].astype(np.int32)
    ci = i_near[obs_indices].astype(np.int32)

    if mode == "nearest":
        return PointWeights(
            obs_indices=obs_indices,
            cell_j=cj,
            cell_i=ci,
            row=np.arange(n_acc, dtype=np.int32),
            j_idx=cj.copy(),
            i_idx=ci.copy(),
            weight=np.ones((n_acc,), dtype=np.float64),
        )

    # Bilinear interpolation across the 4 surrounding cell centers (i+0.5, j+0.5)
    fx_a = fx[obs_indices]
    fy_a = fy[obs_indices]
    ux = fx_a - 0.5
    uy = fy_a - 0.5
    if proj.nx == 1:
        i0 = np.zeros((n_acc,), dtype=np.int32)
        i1 = np.zeros((n_acc,), dtype=np.int32)
        tx = np.zeros((n_acc,), dtype=np.float64)
    else:
        i0 = np.clip(np.floor(ux).astype(np.int32), 0, proj.nx - 2)
        i1 = i0 + 1
        tx = np.clip(ux - i0, 0.0, 1.0)
    if proj.ny == 1:
        j0 = np.zeros((n_acc,), dtype=np.int32)
        j1 = np.zeros((n_acc,), dtype=np.int32)
        ty = np.zeros((n_acc,), dtype=np.float64)
    else:
        j0 = np.clip(np.floor(uy).astype(np.int32), 0, proj.ny - 2)
        j1 = j0 + 1
        ty = np.clip(uy - j0, 0.0, 1.0)

    w00 = (1.0 - ty) * (1.0 - tx)
    w01 = (1.0 - ty) * tx
    w10 = ty * (1.0 - tx)
    w11 = ty * tx

    rows_list: list[np.ndarray] = []
    j_list: list[np.ndarray] = []
    i_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    obs_row = np.arange(n_acc, dtype=np.int32)
    for jj, ii, ww in ((j0, i0, w00), (j0, i1, w01), (j1, i0, w10), (j1, i1, w11)):
        nz_mask = ww > 0.0
        rows_list.append(obs_row[nz_mask])
        j_list.append(jj[nz_mask].astype(np.int32))
        i_list.append(ii[nz_mask].astype(np.int32))
        w_list.append(ww[nz_mask])

    row_all = np.concatenate(rows_list)
    j_all = np.concatenate(j_list)
    i_all = np.concatenate(i_list)
    w_all = np.concatenate(w_list)

    # Order cleanly by (row, j, i) and combine duplicates (e.g. nx==1 or ny==1)
    order = np.lexsort((i_all, j_all, row_all))
    row_all, j_all, i_all, w_all = row_all[order], j_all[order], i_all[order], w_all[order]
    row_m, j_m, i_m, w_m = _merge_duplicate_2d_coo(row_all, j_all, i_all, w_all)
    return PointWeights(
        obs_indices=obs_indices,
        cell_j=cj,
        cell_i=ci,
        row=row_m,
        j_idx=j_m,
        i_idx=i_m,
        weight=w_m,
    )


def _merge_duplicate_2d_coo(
    row: np.ndarray,
    j_idx: np.ndarray,
    i_idx: np.ndarray,
    weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sum weights for duplicate ``(row, j_idx, i_idx)`` entries in sorted COO arrays."""
    if row.size == 0:
        return row, j_idx, i_idx, weight
    same_as_prev = (
        (row[1:] == row[:-1]) & (j_idx[1:] == j_idx[:-1]) & (i_idx[1:] == i_idx[:-1])
    )
    if not np.any(same_as_prev):
        return row, j_idx, i_idx, weight
    starts = np.concatenate(([0], np.nonzero(~same_as_prev)[0] + 1))
    return (
        row[starts],
        j_idx[starts],
        i_idx[starts],
        np.add.reduceat(weight, starts),
    )


def _order_quad_ccw(fx4: np.ndarray, fy4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order 4 corners of each convex quad counter-clockwise around their centroid.

    Args:
        fx4: Fractional x-coordinates of shape ``(n_pix, 4)``.
        fy4: Fractional y-coordinates of shape ``(n_pix, 4)``.
    """
    cx = np.mean(fx4, axis=-1, keepdims=True)
    cy = np.mean(fy4, axis=-1, keepdims=True)
    ang = np.arctan2(fy4 - cy, fx4 - cx)
    order = np.argsort(ang, axis=-1)
    return np.take_along_axis(fx4, order, axis=-1), np.take_along_axis(fy4, order, axis=-1)


@dataclass(frozen=True)
class FootprintWeights:
    """Horizontal cell-overlap weights for accepted satellite pixels.

    Attributes:
        obs_indices: Indices into the original input pixel array ``(n_acc,)``.
        center_j: Row index ``j`` of each accepted pixel's center ``(n_acc,)``.
        center_i: Col index ``i`` of each accepted pixel's center ``(n_acc,)``.
        row: COO accepted-pixel index in ``0..n_acc-1``, shape ``(nnz,)``.
        j_idx: Grid row index ``j`` for each overlap entry, shape ``(nnz,)``.
        i_idx: Grid col index ``i`` for each overlap entry, shape ``(nnz,)``.
        frac: Area fraction of pixel ``row`` over cell ``(j_idx, i_idx)``, shape ``(nnz,)``.
    """

    obs_indices: np.ndarray
    center_j: np.ndarray
    center_i: np.ndarray
    row: np.ndarray
    j_idx: np.ndarray
    i_idx: np.ndarray
    frac: np.ndarray


def compute_footprint_weights(
    proj: LCCProjection,
    lat_center: np.ndarray,
    lon_center: np.ndarray,
    lat_corners: np.ndarray | None = None,
    lon_corners: np.ndarray | None = None,
    *,
    footprint: str = "subsample",
    subsample_n: int = 5,
    boundary_cells: int = 3,
) -> FootprintWeights:
    """Estimate grid-cell overlap fractions for satellite pixel footprints.

    For ``footprint="subsample"``, projects each pixel's 4 corners into the model's
    Lambert grid coordinates and evaluates an ``n x n`` cell-centered lattice
    ``u_a = (a + 0.5)/n``, ``v_b = (b + 0.5)/n`` inside the bilinearly mapped
    quadrilateral, weighting each sub-point by its exact bilinear Jacobian area
    ``|det J(u, v)|`` (which reduces to uniform ``1/n^2`` on any rectangle or
    parallelogram and stays area-accurate on trapezoidal swath-edge pixels).

    Pixels whose center falls outside ``[boundary_cells, nx - boundary_cells) x
    [boundary_cells, ny - boundary_cells)`` are dropped. Any sub-sample points
    falling outside ``[0, nx) x [0, ny)`` are excluded and remaining in-domain
    fractions are renormalized to sum to ``1.0`` (if all sub-points fall outside,
    the pixel is dropped).

    Args:
        proj: Target :class:`LCCProjection`.
        lat_center: Pixel center latitudes ``(n_pix,)`` ``[deg N]``.
        lon_center: Pixel center longitudes ``(n_pix,)`` ``[deg E]``.
        lat_corners: Pixel 4-corner latitudes ``(n_pix, 4)`` ``[deg N]`` (required
            when ``footprint="subsample"``).
        lon_corners: Pixel 4-corner longitudes ``(n_pix, 4)`` ``[deg E]``.
        footprint: ``"subsample"`` (default) or ``"center"``.
        subsample_n: Sub-sampling lattice size ``n`` per axis (default ``5``).
        boundary_cells: Perimeter buffer width in grid cells (default ``3``).

    Returns:
        :class:`FootprintWeights` with per-pixel overlap fractions summing to ``1.0``.
    """
    mode = str(footprint).strip().lower()
    if mode not in ("subsample", "center"):
        raise ValueError(f"footprint must be 'subsample' or 'center', got {footprint!r}.")
    n_sub = int(subsample_n)
    if n_sub < 1:
        raise ValueError(f"subsample_n must be >= 1, got {subsample_n}.")
    buf = int(boundary_cells)
    if buf < 0:
        raise ValueError(f"boundary_cells must be >= 0, got {boundary_cells}.")

    lat_c = np.asarray(lat_center, dtype=np.float64).ravel()
    lon_c = np.asarray(lon_center, dtype=np.float64).ravel()
    if lat_c.shape != lon_c.shape:
        raise ValueError(f"lat_center and lon_center shape mismatch: {lat_c.shape} vs {lon_c.shape}.")
    n_pix = int(lat_c.size)

    finite_c = np.isfinite(lat_c) & np.isfinite(lon_c)
    fx_c, fy_c = proj.latlon_to_grid_frac(
        np.where(finite_c, lat_c, 0.0),
        np.where(finite_c, lon_c, 0.0),
    )
    i_c = np.floor(fx_c).astype(np.int64)
    j_c = np.floor(fy_c).astype(np.int64)
    in_dom = (
        finite_c
        & (i_c >= buf)
        & (i_c < proj.nx - buf)
        & (j_c >= buf)
        & (j_c < proj.ny - buf)
    )

    if mode == "center":
        obs_indices = np.nonzero(in_dom)[0].astype(np.int32)
        n_acc = int(obs_indices.size)
        cj = j_c[obs_indices].astype(np.int32)
        ci = i_c[obs_indices].astype(np.int32)
        return FootprintWeights(
            obs_indices=obs_indices,
            center_j=cj,
            center_i=ci,
            row=np.arange(n_acc, dtype=np.int32),
            j_idx=cj.copy(),
            i_idx=ci.copy(),
            frac=np.ones((n_acc,), dtype=np.float64),
        )

    if lat_corners is None or lon_corners is None:
        raise ValueError("footprint='subsample' requires lat_corners and lon_corners of shape (n_pix, 4).")
    lc_lat = np.asarray(lat_corners, dtype=np.float64)
    lc_lon = np.asarray(lon_corners, dtype=np.float64)
    if lc_lat.shape != (n_pix, 4) or lc_lon.shape != (n_pix, 4):
        raise ValueError(
            f"Expected corner shapes {(n_pix, 4)}, got lat={lc_lat.shape}, lon={lc_lon.shape}."
        )

    corners_finite = np.all(np.isfinite(lc_lat) & np.isfinite(lc_lon), axis=-1)
    cand_idx = np.nonzero(in_dom & corners_finite)[0].astype(np.int32)
    if cand_idx.size == 0:
        empty_i32 = np.zeros((0,), dtype=np.int32)
        empty_f64 = np.zeros((0,), dtype=np.float64)
        return FootprintWeights(
            obs_indices=empty_i32,
            center_j=empty_i32,
            center_i=empty_i32,
            row=empty_i32,
            j_idx=empty_i32,
            i_idx=empty_i32,
            frac=empty_f64,
        )

    # Project candidate corners into fractional cell coordinates and ensure CCW cyclic order
    fx4, fy4 = proj.latlon_to_grid_frac(lc_lat[cand_idx], lc_lon[cand_idx])
    fx4, fy4 = _order_quad_ccw(fx4, fy4)  # (n_cand, 4)

    # Cell-centered n x n lattice on [0, 1]^2
    u1d = (np.arange(n_sub, dtype=np.float64) + 0.5) / float(n_sub)
    uu, vv = np.meshgrid(u1d, u1d, indexing="xy")
    u = uu.ravel()[None, :]  # (1, M)
    v = vv.ravel()[None, :]  # (1, M)

    # Bilinear quad map: c0=(0,0), c1=(1,0), c2=(1,1), c3=(0,1)
    x0, x1, x2, x3 = fx4[:, 0:1], fx4[:, 1:2], fx4[:, 2:3], fx4[:, 3:4]
    y0, y1, y2, y3 = fy4[:, 0:1], fy4[:, 1:2], fy4[:, 2:3], fy4[:, 3:4]

    w0 = (1.0 - u) * (1.0 - v)
    w1 = u * (1.0 - v)
    w2 = u * v
    w3 = (1.0 - u) * v

    px = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3  # (n_cand, M)
    py = w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3  # (n_cand, M)

    # Exact bilinear Jacobian determinant |dx/du * dy/dv - dx/dv * dy/du|
    dx_du = (1.0 - v) * (x1 - x0) + v * (x2 - x3)
    dy_du = (1.0 - v) * (y1 - y0) + v * (y2 - y3)
    dx_dv = (1.0 - u) * (x3 - x0) + u * (x2 - x1)
    dy_dv = (1.0 - u) * (y3 - y0) + u * (y2 - y1)
    jac = np.abs(dx_du * dy_dv - dx_dv * dy_du)
    # Guard degenerate zero-area quads with uniform sub-point weights
    zero_area = np.sum(jac, axis=-1, keepdims=True) <= 1.0e-24
    sub_w = np.where(zero_area, 1.0, jac)

    pi = np.floor(px).astype(np.int32)
    pj = np.floor(py).astype(np.int32)
    valid_pt = (pi >= 0) & (pi < proj.nx) & (pj >= 0) & (pj < proj.ny)
    sub_w = np.where(valid_pt, sub_w, 0.0)
    w_sum = np.sum(sub_w, axis=-1)

    keep_cand = w_sum > 0.0
    obs_indices = cand_idx[keep_cand]
    n_acc = int(obs_indices.size)
    if n_acc == 0:
        empty_i32 = np.zeros((0,), dtype=np.int32)
        empty_f64 = np.zeros((0,), dtype=np.float64)
        return FootprintWeights(
            obs_indices=empty_i32,
            center_j=empty_i32,
            center_i=empty_i32,
            row=empty_i32,
            j_idx=empty_i32,
            i_idx=empty_i32,
            frac=empty_f64,
        )

    pi = pi[keep_cand]
    pj = pj[keep_cand]
    sub_w = sub_w[keep_cand] / w_sum[keep_cand, None]
    valid_pt = valid_pt[keep_cand]

    n_pts = pi.shape[1]
    row_grid = np.broadcast_to(np.arange(n_acc, dtype=np.int32)[:, None], (n_acc, n_pts))
    mask_flat = valid_pt.ravel() & (sub_w.ravel() > 0.0)
    row_all = row_grid.ravel()[mask_flat]
    j_all = pj.ravel()[mask_flat]
    i_all = pi.ravel()[mask_flat]
    f_all = sub_w.ravel()[mask_flat]

    order = np.lexsort((i_all, j_all, row_all))
    row_m, j_m, i_m, f_m = _merge_duplicate_2d_coo(
        row_all[order], j_all[order], i_all[order], f_all[order]
    )

    return FootprintWeights(
        obs_indices=obs_indices,
        center_j=j_c[obs_indices].astype(np.int32),
        center_i=i_c[obs_indices].astype(np.int32),
        row=row_m,
        j_idx=j_m,
        i_idx=i_m,
        frac=f_m,
    )


def superob_linear_rows(
    *,
    cell_j: np.ndarray,
    cell_i: np.ndarray,
    y: np.ndarray,
    precision: np.ndarray,
    row: np.ndarray,
    flat_idx: np.ndarray,
    w: np.ndarray,
    offset: np.ndarray | None = None,
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    time_utc: np.ndarray | None = None,
    rel_repr: float = 0.1,
    abs_floor: float = 0.0,
) -> dict[str, np.ndarray]:
    """Average accepted satellite pixels falling in the same grid cell ``(j, i)``.

    Because the observation operator is linear, each super-observation's sparse
    operator row is the exact equal-weight average of its constituent pixels'
    operator rows. Observation error follows §5.3:
    ``sigma = max(abs_floor, sqrt(mean(precision_p^2) / n + (rel_repr * y_mean)^2))``
    so the random precision term averages down as ``1 / n`` while the
    representation error does not.

    Args:
        cell_j: Pixel center row indices ``(n_pix,)``.
        cell_i: Pixel center col indices ``(n_pix,)``.
        y: Pixel observed values ``(n_pix,)``.
        precision: Pixel retrieval precision ``(n_pix,)``.
        row: Sparse COO pixel row indices ``(nnz,)`` in ``0..n_pix-1``.
        flat_idx: Sparse COO flattened 3D grid indices ``(nnz,)``.
        w: Sparse COO operator weights ``(nnz,)``.
        offset: Optional per-pixel additive constant ``(n_pix,)``.
        lat: Optional per-pixel latitudes ``(n_pix,)``.
        lon: Optional per-pixel longitudes ``(n_pix,)``.
        time_utc: Optional per-pixel UTC epoch seconds ``(n_pix,)``.
        rel_repr: Relative representation error fraction (default ``0.1``).
        abs_floor: Minimum absolute error floor applied to ``sigma`` (default ``0.0``).

    Returns:
        Dictionary with keys ``y``, ``sigma``, ``precision``, ``row``, ``flat_idx``,
        ``w``, ``offset``, ``cell_j``, ``cell_i``, ``n_pixels``, ``lat``, ``lon``,
        ``time_utc``.
    """
    cj = np.asarray(cell_j, dtype=np.int32).ravel()
    ci = np.asarray(cell_i, dtype=np.int32).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    prec_arr = np.asarray(precision, dtype=np.float64).ravel()
    off_arr = (
        np.zeros_like(y_arr)
        if offset is None
        else np.asarray(offset, dtype=np.float64).ravel()
    )
    lat_arr = (
        np.full_like(y_arr, np.nan)
        if lat is None
        else np.asarray(lat, dtype=np.float64).ravel()
    )
    lon_arr = (
        np.full_like(y_arr, np.nan)
        if lon is None
        else np.asarray(lon, dtype=np.float64).ravel()
    )
    time_arr = (
        np.full_like(y_arr, np.nan)
        if time_utc is None
        else np.asarray(time_utc, dtype=np.float64).ravel()
    )

    n_pix = int(y_arr.size)
    if n_pix == 0:
        empty_i32 = np.zeros((0,), dtype=np.int32)
        empty_f64 = np.zeros((0,), dtype=np.float64)
        return {
            "y": empty_f64,
            "sigma": empty_f64,
            "precision": empty_f64,
            "row": empty_i32,
            "flat_idx": empty_i32,
            "w": empty_f64,
            "offset": empty_f64,
            "cell_j": empty_i32,
            "cell_i": empty_i32,
            "n_pixels": empty_i32,
            "lat": empty_f64,
            "lon": empty_f64,
            "time_utc": empty_f64,
        }

    # Group pixels deterministically by (cell_j, cell_i)
    keys = cj.astype(np.int64) * 1_000_000 + ci.astype(np.int64)
    uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_so = int(uniq_keys.size)
    counts_f = counts.astype(np.float64)

    so_j = (uniq_keys // 1_000_000).astype(np.int32)
    so_i = (uniq_keys % 1_000_000).astype(np.int32)

    so_y = np.bincount(inv, weights=y_arr, minlength=n_so) / counts_f
    so_off = np.bincount(inv, weights=off_arr, minlength=n_so) / counts_f
    floor = float(abs_floor)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError(f"superob abs_floor must be finite and >= 0, got {abs_floor!r}.")
    # Random variance of mean of n independent pixels: (1 / n^2) * sum(prec_p^2)
    sum_prec2 = np.bincount(inv, weights=prec_arr * prec_arr, minlength=n_so)
    so_prec_eff = np.sqrt(sum_prec2 / (counts_f * counts_f))
    so_sigma = np.maximum(floor, np.sqrt(so_prec_eff * so_prec_eff + (float(rel_repr) * so_y) ** 2))

    so_lat = np.bincount(inv, weights=lat_arr, minlength=n_so) / counts_f
    so_lon = np.bincount(inv, weights=lon_arr, minlength=n_so) / counts_f
    so_time = np.bincount(inv, weights=time_arr, minlength=n_so) / counts_f

    # Remap COO rows from pixel index -> superob index and scale weights by 1 / n_pixels
    r_in = np.asarray(row, dtype=np.int32).ravel()
    fi_in = np.asarray(flat_idx, dtype=np.int32).ravel()
    w_in = np.asarray(w, dtype=np.float64).ravel()

    if r_in.size == 0:
        so_row = np.zeros((0,), dtype=np.int32)
        so_fi = np.zeros((0,), dtype=np.int32)
        so_w = np.zeros((0,), dtype=np.float64)
    else:
        mapped_row = inv[r_in].astype(np.int32)
        scaled_w = w_in / counts_f[mapped_row]
        order = np.lexsort((fi_in, mapped_row))
        mr = mapped_row[order]
        mf = fi_in[order]
        mw = scaled_w[order]
        same = (mr[1:] == mr[:-1]) & (mf[1:] == mf[:-1])
        if np.any(same):
            starts = np.concatenate(([0], np.nonzero(~same)[0] + 1))
            so_row = mr[starts]
            so_fi = mf[starts]
            so_w = np.add.reduceat(mw, starts)
        else:
            so_row, so_fi, so_w = mr, mf, mw

    return {
        "y": so_y,
        "sigma": so_sigma,
        "precision": so_prec_eff,
        "row": so_row,
        "flat_idx": so_fi,
        "w": so_w,
        "offset": so_off,
        "cell_j": so_j,
        "cell_i": so_i,
        "n_pixels": counts.astype(np.int32),
        "lat": so_lat,
        "lon": so_lon,
        "time_utc": so_time,
    }
