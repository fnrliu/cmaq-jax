"""Vertical air columns, hydrostatic pressures, and retrieval-grid mappings (NumPy).

Implements §4.1 and §4.2 of ``docs/dev/OBS_OPERATOR_SPEC.md``:
  - Layer air mass per unit area ``m_l = airdens_l * (zf_l - zf_{l-1})`` ``[kg m^-2]``
    and cross-check / fallback via CMAQ ``rhoj`` (``DENSA_J``), ``x3face``, and
    squared map scale factor ``msfx2`` (averaged from ``msfd2``).
  - Hydrostatic interface pressures integrated downward from ``vgtop`` [Pa].
  - Model partial columns ``c_l = x_l[ppmV] * 1e-6 * m_l / M_air`` ``[mol m^-2]``.
  - Mass-conserving pressure overlap matrix ``P`` (retrieval layers x model layers)
    with explicit surface-pressure mismatch handling (``stretch`` default, or ``clip``).
  - Linear-in-``ln(p)`` vertical interpolation matrix ``L`` for profile retrievals (CrIS).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

# Spec §4.1 constants
M_AIR_KG_MOL: float = 0.0289644  # Dry air molar mass [kg mol^-1]
M_H2O_KG_MOL: float = 0.0180153  # Water vapor molar mass [kg mol^-1] (CMAQ MWWAT)
GRAV: float = 9.80622            # CMAQ CONST%GRAV [m s^-2]
PA_PER_ATM: float = 101325.0     # [Pa atm^-1]

# Candidate keys holding 2D surface pressure PRSFC [Pa] in hourly bundle .npz files
_PRSFC_KEYS: tuple[str, ...] = ("prsfc", "sgas_prsfc", "beis_prsfc", "stage_ae_prsfc")


def msfx2_from_msfd2(msfd2: np.ndarray) -> np.ndarray:
    """Average dot-point squared map scale factor ``(ny+1, nx+1)`` to cell centers ``(ny, nx)``."""
    m = np.asarray(msfd2, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] < 2 or m.shape[1] < 2:
        raise ValueError(f"msfd2 must have shape (ny+1, nx+1) with ny,nx>=1, got {m.shape}.")
    return 0.25 * (m[:-1, :-1] + m[:-1, 1:] + m[1:, :-1] + m[1:, 1:])


def compute_layer_air_mass_from_rhoj(
    rhoj: np.ndarray,
    x3face: np.ndarray,
    *,
    msfd2: np.ndarray | None = None,
    msfx2: np.ndarray | None = None,
) -> np.ndarray:
    """Compute layer air mass per physical area ``[kg m^-2]`` from ``DENSA_J``.

    In CMAQ's conformal coordinate system, ``DENSA_J = rho * J`` where
    ``J = (1 / m^2) * |dz / ds|``, so the physical column air mass per unit Earth
    area in layer ``l`` is ``m_l = rho * dz = DENSA_J * |ds_l| * m^2``.

    Args:
        rhoj: Air-density Jacobian ``DENSA_J``, shape ``(nz, ny, nx)`` or ``(nz,)``
            ``[kg m^-2]``.
        x3face: Vertical interface coordinates ``X3FACE_GD``, shape ``(nz + 1,)``.
        msfd2: Optional dot-point squared map scale factor ``(ny + 1, nx + 1)`` ``[1]``.
        msfx2: Optional cell-center squared map scale factor ``(ny, nx)`` ``[1]``.
            Takes precedence over ``msfd2`` if both are provided.

    Returns:
        Layer air mass per unit area ``m_l`` ``[kg m^-2]``, same shape as ``rhoj``.
    """
    rj = np.asarray(rhoj, dtype=np.float64)
    ds = np.abs(np.diff(np.asarray(x3face, dtype=np.float64)))
    if ds.shape[0] != rj.shape[0]:
        raise ValueError(
            f"x3face defines {ds.shape[0]} layers, but rhoj has {rj.shape[0]} layers."
        )
    if rj.ndim == 1:
        m2 = float(msfx2) if msfx2 is not None else 1.0
        return rj * ds * m2

    if msfx2 is not None:
        m2_arr = np.asarray(msfx2, dtype=np.float64)
    elif msfd2 is not None:
        m2_arr = msfx2_from_msfd2(msfd2)
    else:
        m2_arr = np.ones(rj.shape[1:], dtype=np.float64)
    return rj * ds[:, None, None] * m2_arr[None, :, :]


def compute_layer_air_mass(
    zf: np.ndarray | None = None,
    airdens: np.ndarray | None = None,
    *,
    rhoj: np.ndarray | None = None,
    x3face: np.ndarray | None = None,
    msfd2: np.ndarray | None = None,
    msfx2: np.ndarray | None = None,
) -> np.ndarray:
    """Compute layer air mass per unit area ``m_l`` ``[kg m^-2]``.

    Primary route (when ``airdens`` and ``zf`` are provided):
        ``m_l = airdens_l * (zf_l - zf_{l-1})`` with ``zf_0 = 0``.
    Fallback route (when ``airdens`` is absent):
        ``m_l = rhoj_l * |diff(x3face)|_l * msfx2`` via :func:`compute_layer_air_mass_from_rhoj`.
    """
    if airdens is not None and zf is not None:
        zf_arr = np.asarray(zf, dtype=np.float64)
        rho_arr = np.asarray(airdens, dtype=np.float64)
        if zf_arr.shape != rho_arr.shape:
            raise ValueError(f"zf shape {zf_arr.shape} != airdens shape {rho_arr.shape}.")
        dz = np.empty_like(zf_arr)
        dz[0] = zf_arr[0]
        if zf_arr.shape[0] > 1:
            dz[1:] = zf_arr[1:] - zf_arr[:-1]
        if np.any(dz <= 0.0):
            raise ValueError(f"Layer thicknesses dz from zf must be > 0, got min={float(np.min(dz))}.")
        return rho_arr * dz

    if rhoj is not None and x3face is not None:
        return compute_layer_air_mass_from_rhoj(rhoj, x3face, msfd2=msfd2, msfx2=msfx2)

    raise ValueError(
        "compute_layer_air_mass requires either (zf, airdens) or (rhoj, x3face)."
    )


def crosscheck_air_mass(
    m_airdens: np.ndarray,
    m_rhoj: np.ndarray,
    *,
    rtol: float = 0.01,
) -> dict[str, float | bool]:
    """Cross-check ``airdens * dz`` against ``rhoj * |dx3| * msfx2`` (spec §4.1: <= 1%)."""
    a = np.asarray(m_airdens, dtype=np.float64)
    b = np.asarray(m_rhoj, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in air mass crosscheck: {a.shape} vs {b.shape}.")
    rel = np.abs(a - b) / np.maximum(np.abs(b), 1.0e-30)
    col_a = np.sum(a, axis=0)
    col_b = np.sum(b, axis=0)
    col_rel = np.abs(col_a - col_b) / np.maximum(np.abs(col_b), 1.0e-30)
    max_rel = float(np.max(rel))
    col_max_rel = float(np.max(col_rel))
    return {
        "max_layer_rel_diff": max_rel,
        "mean_layer_rel_diff": float(np.mean(rel)),
        "max_column_rel_diff": col_max_rel,
        "within_tol": bool(max_rel <= rtol),
    }


def compute_interface_pressures(
    air_mass: np.ndarray,
    *,
    vgtop: float = 5000.0,
    grav: float = GRAV,
    h2o_ppmv: np.ndarray | None = None,
) -> np.ndarray:
    """Integrate layer interface pressures hydrostatically downward from ``vgtop`` ``[Pa]``.

    ``p_edge[nz] = vgtop`` (model top), and
    ``p_edge[k] = p_edge[k + 1] + m_hydro[k] * grav`` for ``k = nz - 1 .. 0``.
    Because CMAQ/MCIP ``DENS`` (``airdens``) is dry-air density, passing optional
    ``h2o_ppmv`` (water vapor mixing ratio ``[ppmV]`` from ``hour_XXXX.npz["h2o"]``)
    converts dry air mass to moist air mass
    ``m_hydro = air_mass * (1 + h2o_ppmv * 1e-6 * M_H2O / M_AIR)`` so ``p_edge[0]``
    matches total moist surface pressure ``PRSFC`` within 0.5% (while dry
    ``air_mass`` remains exact for dry-air ``aconc`` partial columns).

    Args:
        air_mass: Layer air mass per unit area ``m_l`` ``[kg m^-2]``, shape ``(nz, ...)``.
        vgtop: Model-top pressure ``[Pa]`` (default ``5000.0`` Pa for 12SE1).
        grav: Gravitational acceleration ``[m s^-2]`` (default CMAQ ``9.80622``).
        h2o_ppmv: Optional water vapor mixing ratio ``[ppmV]``, same shape as ``air_mass``.

    Returns:
        Interface pressures ``p_edge`` ``[Pa]``, shape ``(nz + 1, ...)``.
    """
    m = np.asarray(air_mass, dtype=np.float64)
    if m.ndim < 1 or m.shape[0] < 1:
        raise ValueError(f"air_mass must have leading nz >= 1 axis, got shape {m.shape}.")
    if h2o_ppmv is not None:
        qv = np.asarray(h2o_ppmv, dtype=np.float64) * 1.0e-6 * (M_H2O_KG_MOL / M_AIR_KG_MOL)
        m = m * (1.0 + qv)
    dp = m * float(grav)
    dp_from_top = np.cumsum(dp[::-1], axis=0)[::-1]
    p_edge = np.empty((m.shape[0] + 1, *m.shape[1:]), dtype=np.float64)
    p_edge[:-1] = float(vgtop) + dp_from_top
    p_edge[-1] = float(vgtop)
    return p_edge


def extract_surface_pressure(hour_data: Mapping[str, object]) -> np.ndarray | None:
    """Extract 2D surface pressure ``PRSFC`` ``[Pa]`` from an hourly bundle mapping or ``.npz``."""
    for key in _PRSFC_KEYS:
        if key in hour_data:
            arr = hour_data[key]
            if arr is not None:
                return np.asarray(arr, dtype=np.float64)
    return None


def crosscheck_hydrostatic_pressure(
    p_edge: np.ndarray,
    *,
    prsfc_pa: np.ndarray | None = None,
    pres_atm: np.ndarray | None = None,
    rtol_sfc: float = 0.005,
) -> dict[str, float | bool | None]:
    """Check hydrostatic interface pressures against ``PRSFC`` (within 0.5%) and ``pres`` midpoints."""
    pe = np.asarray(p_edge, dtype=np.float64)
    out: dict[str, float | bool | None] = {
        "max_sfc_rel_diff": None,
        "sfc_within_tol": None,
        "max_mid_rel_diff": None,
    }
    if prsfc_pa is not None:
        ps = np.asarray(prsfc_pa, dtype=np.float64)
        rel_sfc = np.abs(pe[0] - ps) / np.maximum(np.abs(ps), 1.0)
        max_rel_sfc = float(np.max(rel_sfc))
        out["max_sfc_rel_diff"] = max_rel_sfc
        out["sfc_within_tol"] = bool(max_rel_sfc <= rtol_sfc)
    if pres_atm is not None:
        p_mid_hydro = 0.5 * (pe[:-1] + pe[1:])
        p_mid_met = np.asarray(pres_atm, dtype=np.float64) * PA_PER_ATM
        rel_mid = np.abs(p_mid_hydro - p_mid_met) / np.maximum(np.abs(p_mid_met), 1.0)
        out["max_mid_rel_diff"] = float(np.max(rel_mid))
    return out


def partial_column_mol_m2(
    mixing_ratio_ppmv: np.ndarray,
    air_mass_kg_m2: np.ndarray,
) -> np.ndarray:
    """Convert gas mixing ratio ``[ppmV]`` to partial column density ``[mol m^-2]``.

    ``c_l = x_l[ppmV] * 1e-6 * m_l / M_air`` with ``M_air = 0.0289644 kg mol^-1``.
    """
    return (
        np.asarray(mixing_ratio_ppmv, dtype=np.float64)
        * 1.0e-6
        * np.asarray(air_mass_kg_m2, dtype=np.float64)
        / M_AIR_KG_MOL
    )


def tm5_midpoint_to_edges(
    tm5_a: np.ndarray,
    tm5_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert TM5 layer-midpoint hybrid coefficients ``(n_layer,)`` to ``(n_layer, 2)`` edges.

    S5P TROPOMI L2 HCHO stores ``tm5_constant_a`` and ``tm5_constant_b`` at
    layer midpoints ``(1, 34)`` rather than interface pairs ``(34, 2)`` (as in
    TROPOMI NO2). Because TM5 interfaces satisfy ``a_edge[0] = 0``,
    ``b_edge[0] = 1``, and ``c_mid[l] = 0.5 * (c_edge[l] + c_edge[l + 1])``,
    the exact interface pairs are recovered by the forward recurrence
    ``c_edge[l + 1] = 2 * c_mid[l] - c_edge[l]`` (matching S5P NO2's exact
    ``(34, 2)`` edges to ``2e-3 Pa`` and ``1.2e-7`` on ``b``, i.e. float32 ULP).

    If ``tm5_a`` and ``tm5_b`` already have shape ``(n_layer, 2)``, they are
    returned unchanged as ``float64`` arrays.
    """
    a = np.asarray(tm5_a, dtype=np.float64)
    b = np.asarray(tm5_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"tm5_a shape {a.shape} != tm5_b shape {b.shape}.")
    if a.ndim == 2 and a.shape[1] == 2:
        return a, b
    if a.ndim == 2 and a.shape[0] == 1:
        a = a[0]
        b = b[0]
    if a.ndim != 1 or a.size < 1:
        raise ValueError(
            f"Expected 1D TM5 midpoint arrays (n_layer,) or (n_layer, 2), got {a.shape}."
        )
    n_layer = int(a.size)
    a_edge = np.empty((n_layer + 1,), dtype=np.float64)
    b_edge = np.empty((n_layer + 1,), dtype=np.float64)
    a_edge[0] = 0.0
    b_edge[0] = 1.0
    for l in range(n_layer):
        a_edge[l + 1] = 2.0 * a[l] - a_edge[l]
        b_edge[l + 1] = 2.0 * b[l] - b_edge[l]
    # Clamp tiny float32 drift at TOA / strictly zero stratospheric b
    if abs(a_edge[-1]) < 1.0:
        a_edge[-1] = 0.0
    a_edge = np.maximum(a_edge, 0.0)
    b_edge = np.clip(b_edge, 0.0, 1.0)
    a_pairs = np.stack([a_edge[:-1], a_edge[1:]], axis=-1)
    b_pairs = np.stack([b_edge[:-1], b_edge[1:]], axis=-1)
    return a_pairs, b_pairs


def tm5_pressure_edges(
    tm5_a: np.ndarray,
    tm5_b: np.ndarray,
    p_surf_pa: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hybrid-sigma retrieval layer pressure boundaries ``(p_bot, p_top)`` ``[Pa]``.

    Supports both:
      - TROPOMI ``(n_ret, 2)`` arrays (``vertices=0`` lower boundary, ``vertices=1`` upper boundary),
      - 1D interface arrays ``(n_ret + 1,)`` ordered bottom-to-top.

    Returns:
        ``(ret_p_bot, ret_p_top)``, each shape ``(n_ret,)`` in Pa with ``ret_p_bot >= ret_p_top``.
    """
    a = np.asarray(tm5_a, dtype=np.float64)
    b = np.asarray(tm5_b, dtype=np.float64)
    ps = float(p_surf_pa)
    if a.shape != b.shape:
        raise ValueError(f"tm5_a shape {a.shape} != tm5_b shape {b.shape}.")
    if a.ndim == 2 and a.shape[1] == 2:
        p0 = a[:, 0] + b[:, 0] * ps
        p1 = a[:, 1] + b[:, 1] * ps
        return np.maximum(p0, p1), np.minimum(p0, p1)
    if a.ndim == 1 and a.shape[0] >= 2:
        pe = a + b * ps
        return np.maximum(pe[:-1], pe[1:]), np.minimum(pe[:-1], pe[1:])
    raise ValueError(f"Expected tm5_a/b shape (n_ret, 2) or (n_ret + 1,), got {a.shape}.")


def build_pressure_overlap_matrix(
    model_p_edges: np.ndarray,
    ret_p_bot: np.ndarray,
    ret_p_top: np.ndarray,
    *,
    surface_handling: str = "stretch",
) -> np.ndarray:
    """Build mass-conserving vertical pressure-overlap matrix ``P`` of shape ``(n_ret, nz)``.

    Maps model layer partial columns ``c`` ``[mol m^-2]`` (shape ``(nz,)``) onto
    retrieval layers via ``c_ret = P @ c`` assuming well-mixed gas within each
    model layer.

    Surface-pressure mismatch handling (when ``model_p_edges[0] != max(ret_p_bot)``):
      - ``"stretch"`` (default): linearly remaps model pressure interfaces in
        normalized sigma ``(p - p_top_mod) / (p_s_mod - p_top_mod)`` onto
        ``[p_top_mod, p_s_ret]`` while keeping ``p_top_mod`` fixed. This aligns
        model surface to retrieval surface so near-surface boundary-layer NO2 is
        never clipped off when model terrain is lower than the retrieval's
        surface pressure, preserves strict monotonicity for arbitrarily large
        terrain differences, leaves retrieval layers above ``p_top_mod`` strictly
        zero, and conserves 100% of the model column mass below the retrieval top.
      - ``"clip"``: uses the literal unstretched model and retrieval pressure
        interfaces. ``sum_r (P @ c)[r]`` equals the exact model column integrated
        between the shared pressure bounds
        ``[max(p_top_mod, min(ret_p_top)), min(p_s_mod, max(ret_p_bot))]``.

    Retrieval layers entirely above ``model_p_edges[-1]`` (``vgtop``) have all-zero rows.

    Args:
        model_p_edges: Model interface pressures ``[Pa]``, shape ``(nz + 1,)``,
            strictly decreasing from surface ``[0]`` to model top ``[-1]``.
        ret_p_bot: Retrieval layer lower (higher-pressure) bounds ``[Pa]``, shape ``(n_ret,)``.
        ret_p_top: Retrieval layer upper (lower-pressure) bounds ``[Pa]``, shape ``(n_ret,)``.
        surface_handling: ``"stretch"`` (default) or ``"clip"``.

    Returns:
        Overlap matrix ``P`` of shape ``(n_ret, nz)``, dtype ``float64``.
    """
    mode = str(surface_handling).strip().lower()
    if mode not in ("stretch", "clip"):
        raise ValueError(f"surface_handling must be 'stretch' or 'clip', got {surface_handling!r}.")

    mp = np.asarray(model_p_edges, dtype=np.float64).ravel()
    rb = np.asarray(ret_p_bot, dtype=np.float64).ravel()
    rt = np.asarray(ret_p_top, dtype=np.float64).ravel()
    if mp.size < 2:
        raise ValueError(f"model_p_edges must have length >= 2, got {mp.size}.")
    if rb.shape != rt.shape or rb.size < 1:
        raise ValueError(f"ret_p_bot/top shape mismatch or empty: {rb.shape} vs {rt.shape}.")
    if np.any(mp[:-1] <= mp[1:]):
        raise ValueError("model_p_edges must be strictly decreasing from surface [0] to top [-1].")
    if np.any(rb < rt):
        raise ValueError("Each retrieval layer must satisfy ret_p_bot >= ret_p_top.")

    if mode == "stretch":
        p_s_mod = mp[0]
        p_top_mod = mp[-1]
        p_s_ret = float(np.max(rb))
        if p_s_ret > p_top_mod and abs(p_s_ret - p_s_mod) > 0.0:
            scale = (p_s_ret - p_top_mod) / (p_s_mod - p_top_mod)
            mp_eff = p_top_mod + (mp - p_top_mod) * scale
        else:
            mp_eff = mp
    else:
        mp_eff = mp

    m_bot = mp_eff[:-1]  # (nz,)
    m_top = mp_eff[1:]   # (nz,)
    m_dp = m_bot - m_top  # (nz,) > 0

    # Overlap between retrieval layer r [rt[r], rb[r]] and model layer k [m_top[k], m_bot[k]]
    hi = np.minimum(rb[:, None], m_bot[None, :])
    lo = np.maximum(rt[:, None], m_top[None, :])
    overlap = np.maximum(0.0, hi - lo)
    return overlap / m_dp[None, :]


def build_logp_interp_matrix(
    model_p_mid: np.ndarray,
    ret_p_levels: np.ndarray,
    *,
    extrapolate: str = "clamp",
) -> np.ndarray:
    """Build linear-in-``ln(p)`` vertical interpolation matrix ``L`` of shape ``(n_ret, nz)``.

    Maps model layer-midpoint mixing ratios (ordered surface-to-top, decreasing
    pressure) to retrieval pressure levels ``ret_p_levels`` ``[Pa]`` (for CrIS
    profile optimal-estimation operators, §4.2).

    Args:
        model_p_mid: Model layer midpoint pressures ``[Pa]``, shape ``(nz,)``,
            strictly decreasing from surface to top.
        ret_p_levels: Target retrieval pressure levels ``[Pa]``, shape ``(n_ret,)``.
        extrapolate: Out-of-range behavior: ``"clamp"`` (default, uses nearest
            boundary model layer) or ``"zero"``.

    Returns:
        Interpolation matrix ``L`` of shape ``(n_ret, nz)``, dtype ``float64``.
    """
    ext = str(extrapolate).strip().lower()
    if ext not in ("clamp", "zero"):
        raise ValueError(f"extrapolate must be 'clamp' or 'zero', got {extrapolate!r}.")

    pm = np.asarray(model_p_mid, dtype=np.float64).ravel()
    pr = np.asarray(ret_p_levels, dtype=np.float64).ravel()
    nz = int(pm.size)
    n_ret = int(pr.size)
    if nz < 1:
        raise ValueError("model_p_mid must be non-empty.")
    if np.any(pm <= 0.0) or np.any(pr <= 0.0):
        raise ValueError("Pressures for ln(p) interpolation must be strictly positive.")
    if nz > 1 and np.any(pm[:-1] <= pm[1:]):
        raise ValueError("model_p_mid must be strictly decreasing from surface to top.")

    L = np.zeros((n_ret, nz), dtype=np.float64)
    if nz == 1:
        L[:, 0] = 1.0
        return L

    # Work in ascending coordinate z = -ln(p) (increases from surface to top)
    z_mod = -np.log(pm)
    z_ret = -np.log(pr)
    for r in range(n_ret):
        zr = z_ret[r]
        if zr <= z_mod[0]:
            if ext == "clamp":
                L[r, 0] = 1.0
        elif zr >= z_mod[-1]:
            if ext == "clamp":
                L[r, nz - 1] = 1.0
        else:
            k_hi = int(np.searchsorted(z_mod, zr, side="right"))
            k_lo = k_hi - 1
            t = (zr - z_mod[k_lo]) / (z_mod[k_hi] - z_mod[k_lo])
            L[r, k_lo] = 1.0 - t
            L[r, k_hi] = t
    return L
