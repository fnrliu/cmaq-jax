"""Background error covariance square-root transform ``B^{1/2}`` and cost ``J_b``.

Implements §2.2 of ``docs/dev/FOURDVAR_SPEC.md``:
  - Control-variable transform ``u = u_b + B^{1/2} v`` so ``J_b(v) = 0.5 v^T v``
    and ``dJ/dv = v + (B^{1/2})^T dJ_obs/du``.
  - Never forms ``B^{-1}`` explicitly on the full 2D grid.
  - Uses a **separable Kronecker spatial correlation** ``C = C_y (x) C_x`` with
    exact 1D symmetric square roots ``C_y^{1/2}`` and ``C_x^{1/2}`` via ``eigh``:
      - ``exponential``: ``C_1d(d) = exp(-|d| / L)`` (correlation at distance ``L`` along axes is ``e^{-1}``).
      - ``gaussian``: ``C_1d(d) = exp(-d^2 / (2 L^2))`` (exact isotropic 2D Gaussian).
      - ``none``: ``C_1d = I`` (uncorrelated diagonal prior).
  - Supports ``zero_emission_cells: fix`` by setting ``sigma_cell = 0`` on inactive
    cells so ``B = D C D`` and ``B^{1/2} = D (C_y^{1/2} (x) C_x^{1/2})``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

VALID_CORRELATIONS: frozenset[str] = frozenset({"exponential", "gaussian", "none"})


def sigma_b_from_rel_error(prior_rel_error: float) -> float:
    """Convert relative prior error ``rel_err > 0`` to log-space std dev ``ln(1 + rel_err)``."""
    rel = float(prior_rel_error)
    if not np.isfinite(rel) or rel <= 0.0:
        raise ValueError(f"prior_rel_error must be finite and > 0, got {prior_rel_error!r}.")
    return math.log1p(rel)


def _build_1d_correlation_matrix(
    n: int,
    spacing_km: float,
    length_scale_km: float,
    correlation: str,
) -> np.ndarray:
    """Build 1D symmetric correlation matrix ``(n, n)`` in ``float64``."""
    n_i = int(n)
    if n_i < 1:
        raise ValueError(f"Grid dimension n must be >= 1, got {n}.")
    corr = str(correlation).strip().lower()
    if corr not in VALID_CORRELATIONS:
        raise ValueError(
            f"Unsupported correlation {correlation!r}; expected one of {sorted(VALID_CORRELATIONS)}."
        )
    if corr == "none" or n_i == 1 or length_scale_km <= 0.0:
        return np.eye(n_i, dtype=np.float64)

    dx = float(spacing_km)
    L = float(length_scale_km)
    if not (np.isfinite(dx) and dx > 0.0):
        raise ValueError(f"spacing_km must be finite and > 0, got {spacing_km!r}.")
    if not np.isfinite(L):
        raise ValueError(f"length_scale_km must be finite, got {length_scale_km!r}.")

    coords = np.arange(n_i, dtype=np.float64) * dx
    dist = np.abs(coords[:, None] - coords[None, :])
    if corr == "exponential":
        return np.exp(-dist / L)
    # gaussian
    return np.exp(-0.5 * (dist / L) ** 2)


def _symmetric_matrix_sqrt(C: np.ndarray) -> np.ndarray:
    """Compute exact symmetric positive semi-definite square root ``C^{1/2}`` via ``eigh``."""
    w, q = np.linalg.eigh(C)
    # Guard against tiny numerical roundoff (< 0) for very smooth Gaussian kernels
    w_clamped = np.maximum(w, 0.0)
    return (q * np.sqrt(w_clamped)[None, :]) @ q.T


@dataclass(frozen=True)
class BackgroundTransform:
    """Control-variable transform ``u = u_b + B^{1/2} v`` and background cost ``J_b(v)``.

    Works in NumPy ``float64`` on the host. ``v`` and ``u`` share the same shape:
      - ``(n_blocks, ny, nx, n_groups)`` for ``spatial=True``
      - ``(n_blocks, n_groups)`` for ``spatial=False``
    """

    u_shape: tuple[int, ...]
    spatial: bool
    sigma_b_groups: np.ndarray        # (n_groups,) float64
    sigma_field: np.ndarray           # matches u_shape (0 on fixed zero-emission cells)
    u_b: np.ndarray                   # matches u_shape
    correlation: str                  # exponential | gaussian | none
    length_scale_km: float
    dx_km: float
    dy_km: float
    cy_sqrt: np.ndarray | None = None  # (ny, ny) symmetric C_y^{1/2} when spatial=True
    cx_sqrt: np.ndarray | None = None  # (nx, nx) symmetric C_x^{1/2} when spatial=True
    cy: np.ndarray | None = None       # (ny, ny) exact 1D correlation along y
    cx: np.ndarray | None = None       # (nx, nx) exact 1D correlation along x

    @property
    def size(self) -> int:
        return int(np.prod(self.u_shape))

    @property
    def n_blocks(self) -> int:
        return int(self.u_shape[0])

    @property
    def n_groups(self) -> int:
        return int(self.u_shape[-1])

    def apply_sqrt(self, v: np.ndarray) -> np.ndarray:
        """Compute ``B^{1/2} v`` (same shape as ``u_shape``)."""
        v_arr = np.asarray(v, dtype=np.float64).reshape(self.u_shape)
        if not self.spatial or self.correlation == "none":
            return self.sigma_field * v_arr

        assert self.cy_sqrt is not None and self.cx_sqrt is not None
        # Apply C_y^{1/2} along y (axis 1) and C_x^{1/2} along x (axis 2):
        # tmp[b, y, x, g] = sum_{y', x'} cy_sqrt[y, y'] * v[b, y', x', g] * cx_sqrt[x, x']
        tmp = np.einsum("ij,bjkg,lk->bilg", self.cy_sqrt, v_arr, self.cx_sqrt, optimize=True)
        return self.sigma_field * tmp

    def apply_sqrt_transpose(self, g_u: np.ndarray) -> np.ndarray:
        """Compute ``(B^{1/2})^T g_u`` (same shape as ``u_shape``)."""
        gu_arr = np.asarray(g_u, dtype=np.float64).reshape(self.u_shape)
        scaled = self.sigma_field * gu_arr
        if not self.spatial or self.correlation == "none":
            return scaled

        assert self.cy_sqrt is not None and self.cx_sqrt is not None
        # Since C_y^{1/2} and C_x^{1/2} are symmetric, (C^{1/2})^T == C^{1/2}
        return np.einsum("ji,bjkg,kl->bilg", self.cy_sqrt, scaled, self.cx_sqrt, optimize=True)

    def v_to_u(self, v: np.ndarray) -> np.ndarray:
        """Transform preconditioned variable ``v`` to log scale factors ``u = u_b + B^{1/2} v``."""
        return self.u_b + self.apply_sqrt(v)

    def cost_and_grad(self, v: np.ndarray) -> tuple[float, np.ndarray]:
        """Return background cost ``J_b = 0.5 v^T v`` and gradient ``dJ_b/dv = v`` (flat 1D)."""
        v_flat = np.asarray(v, dtype=np.float64).ravel()
        if v_flat.size != self.size:
            raise ValueError(f"v size {v_flat.size} != expected {self.size}.")
        jb = 0.5 * float(np.dot(v_flat, v_flat))
        return jb, v_flat.copy()

    def total_grad_v(self, v: np.ndarray, g_u_obs: np.ndarray) -> np.ndarray:
        """Return total gradient ``dJ/dv = v + (B^{1/2})^T dJ_obs/du`` as flat 1D ``float64``."""
        v_flat = np.asarray(v, dtype=np.float64).ravel()
        if v_flat.size != self.size:
            raise ValueError(f"v size {v_flat.size} != expected {self.size}.")
        g_obs_v = self.apply_sqrt_transpose(g_u_obs).ravel()
        return v_flat + g_obs_v

    def max_first_step_scale(
        self,
        p_v: np.ndarray,
        *,
        max_sigma_frac: float = 0.5,
    ) -> float:
        """Compute initial step cap ``alpha_0 <= 1`` so ``max |Delta u_g| <= max_sigma_frac * sigma_b[g]``.

        Implements §3.3: for the first iteration, scale the step so the largest
        change in ``u`` is no more than ``0.5 * sigma_b``.
        """
        du = self.apply_sqrt(p_v)
        alpha = 1.0
        for g in range(self.n_groups):
            sig_g = float(self.sigma_b_groups[g])
            if sig_g <= 0.0:
                continue
            max_du_g = float(np.max(np.abs(du[..., g])))
            limit = float(max_sigma_frac) * sig_g
            if max_du_g > limit and max_du_g > 0.0:
                alpha = min(alpha, limit / max_du_g)
        return float(alpha)

    def explicit_covariance_block(self, block_idx: int = 0, group_idx: int = 0) -> np.ndarray:
        """Form explicit ``(ny*nx, ny*nx)`` covariance ``B`` for one ``(block, group)`` (testing only).

        Only intended for small verification grids (e.g. Validation Test 1).
        """
        if not self.spatial:
            sig = float(self.sigma_field[block_idx, group_idx])
            return np.array([[sig * sig]], dtype=np.float64)
        assert self.cy is not None and self.cx is not None
        C_full = np.kron(self.cy, self.cx)
        d = self.sigma_field[block_idx, :, :, group_idx].ravel()
        return (d[:, None] * C_full) * d[None, :]


def build_background_transform(
    *,
    n_blocks: int,
    group_names: Sequence[str],
    spatial: bool,
    ny: int = 1,
    nx: int = 1,
    prior_rel_error: float | Mapping[str, float] = 0.5,
    correlation: str = "exponential",
    length_scale_km: float = 50.0,
    dx_m: float = 12_000.0,
    dy_m: float = 12_000.0,
    active_mask: np.ndarray | None = None,
    zero_emission_cells: str = "fix",
    u_b: np.ndarray | None = None,
) -> BackgroundTransform:
    """Construct a :class:`BackgroundTransform` from inversion configuration parameters.

    Args:
        n_blocks: Number of temporal control blocks.
        group_names: Ordered control group names.
        spatial: ``True`` for 2D grid-cell controls, ``False`` for domain-wide.
        ny, nx: Horizontal grid dimensions (used when ``spatial=True``).
        prior_rel_error: Scalar relative prior error (default ``0.5`` -> ``sigma_b = ln(1.5)``)
            or mapping ``group_name -> prior_rel_error``.
        correlation: Spatial correlation kernel: ``"exponential"``, ``"gaussian"``, or ``"none"``.
        length_scale_km: Spatial correlation length scale ``L`` in km (default ``50.0``).
        dx_m: Grid cell spacing in x ``[m]`` (default ``12000.0``).
        dy_m: Grid cell spacing in y ``[m]`` (default ``12000.0``).
        active_mask: Optional boolean ``(ny, nx, n_groups)`` mask of cells with
            nonzero prior emission. Used when ``spatial=True`` and
            ``zero_emission_cells="fix"``.
        zero_emission_cells: ``"fix"`` (set ``sigma_b = 0`` on zero-emission cells)
            or ``"free"`` (keep ``sigma_b`` everywhere).
        u_b: Optional prior log-control array matching ``u_shape`` (default zeros).

    Returns:
        Configured :class:`BackgroundTransform`.
    """
    n_b = int(n_blocks)
    n_g = len(group_names)
    if n_b < 1:
        raise ValueError(f"n_blocks must be >= 1, got {n_blocks}.")
    if n_g < 1:
        raise ValueError("group_names must be non-empty.")

    zero_mode = str(zero_emission_cells).strip().lower()
    if zero_mode not in ("fix", "free"):
        raise ValueError(
            f"zero_emission_cells must be 'fix' or 'free', got {zero_emission_cells!r}."
        )

    corr = str(correlation).strip().lower()
    if corr not in VALID_CORRELATIONS:
        raise ValueError(
            f"Unsupported correlation {correlation!r}; expected one of {sorted(VALID_CORRELATIONS)}."
        )

    if isinstance(prior_rel_error, Mapping):
        sig_list = []
        for gn in group_names:
            if gn not in prior_rel_error:
                raise ValueError(
                    f"prior_rel_error mapping is missing group {gn!r} "
                    f"(provided: {sorted(prior_rel_error.keys())})."
                )
            sig_list.append(sigma_b_from_rel_error(float(prior_rel_error[gn])))
        sigma_b_groups = np.asarray(sig_list, dtype=np.float64)
    else:
        sig_val = sigma_b_from_rel_error(float(prior_rel_error))
        sigma_b_groups = np.full((n_g,), sig_val, dtype=np.float64)

    dx_km = float(np.mean(np.asarray(dx_m, dtype=np.float64))) / 1000.0
    dy_km = float(np.mean(np.asarray(dy_m, dtype=np.float64))) / 1000.0

    if not spatial:
        u_shape: tuple[int, ...] = (n_b, n_g)
        sigma_field = np.broadcast_to(sigma_b_groups[None, :], u_shape).copy()
        ub_arr = (
            np.zeros(u_shape, dtype=np.float64)
            if u_b is None
            else np.asarray(u_b, dtype=np.float64).reshape(u_shape).copy()
        )
        return BackgroundTransform(
            u_shape=u_shape,
            spatial=False,
            sigma_b_groups=sigma_b_groups,
            sigma_field=sigma_field,
            u_b=ub_arr,
            correlation="none",
            length_scale_km=0.0,
            dx_km=dx_km,
            dy_km=dy_km,
        )

    ny_i, nx_i = int(ny), int(nx)
    if ny_i < 1 or nx_i < 1:
        raise ValueError(f"Spatial grid dimensions must be >= 1, got ny={ny}, nx={nx}.")
    u_shape = (n_b, ny_i, nx_i, n_g)
    sigma_field = np.broadcast_to(sigma_b_groups[None, None, None, :], u_shape).copy()

    if zero_mode == "fix" and active_mask is not None:
        m = np.asarray(active_mask, dtype=np.bool_)
        if m.shape == (ny_i, nx_i, n_g):
            sigma_field = np.where(m[None, :, :, :], sigma_field, 0.0)
        elif m.shape == u_shape:
            sigma_field = np.where(m, sigma_field, 0.0)
        else:
            raise ValueError(
                f"active_mask shape {m.shape} incompatible with {(ny_i, nx_i, n_g)} or {u_shape}."
            )

    ub_arr = (
        np.zeros(u_shape, dtype=np.float64)
        if u_b is None
        else np.asarray(u_b, dtype=np.float64).reshape(u_shape).copy()
    )

    cy = _build_1d_correlation_matrix(ny_i, dy_km, float(length_scale_km), corr)
    cx = _build_1d_correlation_matrix(nx_i, dx_km, float(length_scale_km), corr)
    cy_sqrt = _symmetric_matrix_sqrt(cy)
    cx_sqrt = _symmetric_matrix_sqrt(cx)

    return BackgroundTransform(
        u_shape=u_shape,
        spatial=True,
        sigma_b_groups=sigma_b_groups,
        sigma_field=sigma_field,
        u_b=ub_arr,
        correlation=corr,
        length_scale_km=float(length_scale_km),
        dx_km=dx_km,
        dy_km=dy_km,
        cy_sqrt=cy_sqrt,
        cx_sqrt=cx_sqrt,
        cy=cy,
        cx=cx,
    )
