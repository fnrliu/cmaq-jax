"""Differentiable, vectorized CMAQ v6.0 elevated point-source plume rise (``PT3D``).

Ports CMAQ v6.0 inline point-source plume rise and vertical layer allocation to
``float64`` JAX:
- ``external/CMAQ/CCTM/src/plrise/smoke/preplm.f`` (ambient virtual potential
  temperature lapse rate ``DTHDZ``, wind speed ``WSPD``, stack-top ``TSTK``/``WSTK``
  via degree-3 polynomial interpolation)
- ``external/CMAQ/CCTM/src/plrise/smoke/plmris.F`` (Briggs buoyancy & momentum
  plume rise with iterative multi-layer residual buoyancy ``RBFLX``)
- ``external/CMAQ/CCTM/src/plrise/smoke/fire_plmris.F`` (wildfire / prescribed-fire
  Briggs plume rise from hourly ``HFLUX``)
- ``external/CMAQ/CCTM/src/plrise/smoke/plsprd.f`` (Gillani vertical spread,
  ``IPVERT = 1``)
- ``external/CMAQ/CCTM/src/emis/emis/PT3D_DEFN.F`` (Turner ``IPVERT = 0`` default
  spread, vertical layer fraction ``LFRAC`` overlap, and fire smoldering
  redistribution ``BESIZE``/``SFRACT``)
- ``external/CMAQ/CCTM/src/emis/emis/STK_PRMS.F`` (stack ``XLOCA``/``YLOCA`` to
  grid ``(col, row)`` mapping)

Conventions, shapes & units:
- Stack batch dimension ``n_stk`` (or arbitrary leading batch dimensions ``(...,)``).
- Vertical layer profiles have trailing axis ``emlays`` (``1 <= emlays <= nz``):
  - ``zf``: full-layer face heights above ground, shape ``(..., emlays)`` ``[m]``
    (with implicit surface face ``zzf[..., 0] = 0.0``)
  - ``zh``: half-layer center heights above ground, shape ``(..., emlays)`` ``[m]``
  - ``ta``: ambient air temperature, shape ``(..., emlays)`` ``[K]``
  - ``qv``: water vapor mixing ratio, shape ``(..., emlays)`` ``[kg kg^-1]``
  - ``u_center``, ``v_center``: cell-centered horizontal winds, shape ``(..., emlays)`` ``[m s^-1]``
  - ``pres_face_mb``: full-layer face pressures ``PRESF(0:emlays)``,
    shape ``(..., emlays + 1)`` ``[mb]`` (i.e. ``[hPa]``)
  - ``dthdz``: virtual potential temperature vertical gradient, shape ``(..., emlays)`` ``[K m^-1]``
  - ``wspd``: horizontal wind speed, shape ``(..., emlays)`` ``[m s^-1]``
- Per-stack surface meteorology & stack parameters, shape ``(...,)``:
  - ``hmix``: planetary boundary layer / mixing height ``[m]``
  - ``hfx_kin``: kinematic sensible heat flux ``HFX / (CPD * DENS_0)`` ``[m K s^-1]``
  - ``psfc_mb``: surface pressure ``[mb]``
  - ``tsfc``: surface (2-m) air temperature ``[K]``
  - ``ustar``: friction velocity ``[m s^-1]`` (clamped to ``>= 0.1`` in CMAQ)
  - ``stkht``: stack physical height ``[m]``
  - ``stkdm``: stack inner diameter ``[m]``
  - ``stktk``: stack exhaust temperature ``[K]``
  - ``stkve``: stack exhaust velocity ``[m s^-1]``
  - ``bflx``: fire buoyancy flux ``HFLUX * 9.2752e-3`` ``[m^4 s^-3]``
  - ``acres``: fire area burned ``[acres day^-1]``
- Outputs:
  - ``zplm``: final effective plume centerline height above ground, shape ``(...,)`` ``[m]``
  - ``zbot``, ``ztop``: plume bottom and top heights above ground, shape ``(...,)`` ``[m]``
  - ``lfrac``: vertical layer emission fractions summing to ``1.0``,
    shape ``(..., emlays)`` ``[1]``
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

# Exact CMAQ v6.0 const_mod.f90, PT3D_DEFN.F, preplm.f, plmris.F, fire_plmris.F, plsprd.f constants
GRAV: float = 9.80622  # [m s^-2] CMAQ CONST%GRAV
AVO: float = 6.02214076e23
KBOLTZ: float = 1.380649e-23
RGASUNIV: float = AVO * KBOLTZ
MWAIR: float = 28.9628
RDGAS: float = 1.0e3 * RGASUNIV / MWAIR  # [J kg^-1 K^-1]
CPD: float = 7.0 * RDGAS / 2.0  # [J kg^-1 K^-1]

CTOK: float = 273.15
USTARMIN: float = 0.1  # [m s^-1] PT3D_DEFN.F L928
CONVPA: float = 1.0e-2  # [mb Pa^-1]
BTU2M4PS3: float = 9.2752e-3  # [(m^4 s^-3) / (BTU s^-1)] PT3D_DEFN.F L930

HCRIT: float = 1.0e-4 * 0.03  # [m^2 s^-3] plmris.F L91
SMALL: float = 3.0e-5  # [s^-2] plmris.F L92
D3: float = 1.0 / 3.0
D6: float = 1.0 / 6.0
D45: float = 1.0 / 45.0
D2664: float = 1.0 / 2.664
D59319: float = 1.0 / 59.319
TWOTHD: float = 2.0 / 3.0
FIVETHD: float = 5.0 / 3.0
FIRE_NEUTRL_COEF: float = 1.3327804  # fire_plmris.F L122

SZ0FAC: float = 3.545  # plsprd.f L74
SPRFAC: float = 15.0  # plsprd.f L75
GAMMA_AD: float = -0.0098  # [K m^-1] plsprd.f L76


def map_stacks_to_grid(
    xloca: np.ndarray | None,
    yloca: np.ndarray | None,
    *,
    xorig: float,
    yorig: float,
    xcell: float,
    ycell: float,
    nx: int,
    ny: int,
    col_1based: np.ndarray | None = None,
    row_1based: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map CONUS/file stacks onto a target CMAQ grid matching ``STK_PRMS.F`` lines 160-185.

    Args:
        xloca: Projected stack X coordinates, shape ``(n_src,)`` ``[m]`` (optional if
            ``col_1based``/``row_1based`` are supplied directly on the target grid).
        yloca: Projected stack Y coordinates, shape ``(n_src,)`` ``[m]``.
        xorig, yorig: Target grid SW corner origin ``[m]`` (``GRIDCRO2D`` ``XORIG``/``YORIG``).
        xcell, ycell: Target grid cell spacing ``[m]`` (``GRIDCRO2D`` ``XCELL``/``YCELL``).
        nx, ny: Target grid column and row counts.
        col_1based, row_1based: Optional 1-based grid indices, shape ``(n_src,)`` (fallback
            when ``xloca``/``yloca`` are unavailable).

    Returns:
        Tuple ``(src_idx, col_0, row_0)`` of 1D ``int64`` arrays for stacks inside
        ``0 <= col_0 < nx`` and ``0 <= row_0 < ny``:
        - ``src_idx``: 0-based source indices in the stack file, shape ``(n_in,)``
        - ``col_0``: 0-based grid column index, shape ``(n_in,)``
        - ``row_0``: 0-based grid row index, shape ``(n_in,)``
    """
    if xloca is not None and yloca is not None:
        xa = np.asarray(xloca, dtype=np.float64).ravel()
        ya = np.asarray(yloca, dtype=np.float64).ravel()
        # Match STK_PRMS.F L161-174 (1-based C = 1 + INT(X) for X >= 0 else -1 - INT(-X))
        fx = (xa - float(xorig)) / float(xcell)
        fy = (ya - float(yorig)) / float(ycell)
        c1 = np.where(fx >= 0.0, 1 + np.trunc(fx), -1 - np.trunc(-fx)).astype(np.int64)
        r1 = np.where(fy >= 0.0, 1 + np.trunc(fy), -1 - np.trunc(-fy)).astype(np.int64)
    elif col_1based is not None and row_1based is not None:
        c1 = np.rint(np.asarray(col_1based, dtype=np.float64).ravel()).astype(np.int64)
        r1 = np.rint(np.asarray(row_1based, dtype=np.float64).ravel()).astype(np.int64)
    else:
        raise ValueError("Provide either (xloca, yloca) or (col_1based, row_1based).")

    mask = (c1 >= 1) & (c1 <= int(nx)) & (r1 >= 1) & (r1 <= int(ny))
    src_idx = np.nonzero(mask)[0].astype(np.int64)
    col_0 = (c1[src_idx] - 1).astype(np.int64)
    row_0 = (r1[src_idx] - 1).astype(np.int64)
    return src_idx, col_0, row_0


def poly_interp_deg(
    x: jax.Array,
    xpts: jax.Array,
    ypts: jax.Array,
) -> jax.Array:
    """Exact IOAPI ``POLY(X, XPTS, YPTS, DEG)`` Lagrange interpolation along trailing axis.

    Evaluates the unique polynomial of degree ``M - 1`` passing through the ``M``
    nodes ``(xpts[..., 0..M-1], ypts[..., 0..M-1])`` at query points ``x``.

    Args:
        x: Query coordinates, shape ``(...,)`` ``[m]``.
        xpts: Node coordinates, shape ``(..., M)`` ``[m]`` (``M = 4`` for ``DEG = 3``).
        ypts: Node values, shape ``(..., M)`` ``[K or m s^-1]``.

    Returns:
        Interpolated values, shape ``(...,)``.
    """
    m = xpts.shape[-1]
    result = jnp.zeros_like(x, dtype=jnp.float64)
    for j in range(m):
        xj = xpts[..., j]
        basis = jnp.ones_like(x, dtype=jnp.float64)
        for k in range(m):
            if k == j:
                continue
            xk = xpts[..., k]
            denom = xj - xk
            denom_safe = jnp.where(jnp.abs(denom) > 1.0e-30, denom, 1.0)
            basis = basis * ((x - xk) / denom_safe)
        result = result + ypts[..., j] * basis
    return result


def preplm(
    zf: jax.Array,
    zh: jax.Array,
    ta: jax.Array,
    qv: jax.Array,
    u_center: jax.Array,
    v_center: jax.Array,
    pres_face_mb: jax.Array,
    hmix: jax.Array,
    psfc_mb: jax.Array,
    tsfc: jax.Array,
    stkht: jax.Array,
    *,
    fire_flag: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ambient column quantities for Briggs plume rise (CMAQ ``preplm.f``).

    Args:
        zf: Full-layer top face heights above ground, shape ``(..., emlays)`` ``[m]``.
        zh: Layer center heights above ground, shape ``(..., emlays)`` ``[m]``.
        ta: Ambient air temperature, shape ``(..., emlays)`` ``[K]``.
        qv: Water vapor mixing ratio, shape ``(..., emlays)`` ``[kg kg^-1]``.
        u_center, v_center: Cell-centered wind components, shape ``(..., emlays)`` ``[m s^-1]``.
        pres_face_mb: Full-layer face pressures ``PRESF(0:emlays)``,
            shape ``(..., emlays + 1)`` ``[mb]`` (surface at index ``0``, layer ``L`` top at ``L + 1``).
        hmix: Mixing / PBL height, shape ``(...,)`` ``[m]``.
        psfc_mb: Surface pressure, shape ``(...,)`` ``[mb]``.
        tsfc: Surface (2-m) temperature, shape ``(...,)`` ``[K]``.
        stkht: Physical stack height, shape ``(...,)`` ``[m]`` (ignored if ``fire_flag=True``).
        fire_flag: ``True`` for wildfire / prescribed-fire streams.

    Returns:
        Tuple ``(lstk, lpbl, tstk, wstk, dthdz, wspd)``:
        - ``lstk``: 0-based layer index of stack top (``ZF[lstk] > stkht``), shape ``(...,)`` ``int32``
        - ``lpbl``: 0-based layer index of PBL top (``ZF[lpbl] > hmix``), shape ``(...,)`` ``int32``
        - ``tstk``: ambient temperature at stack top, shape ``(...,)`` ``[K]``
        - ``wstk``: ambient wind speed at stack top (``>= 0.1`` for stacks), shape ``(...,)`` ``[m s^-1]``
        - ``dthdz``: virtual potential temperature vertical gradient, shape ``(..., emlays)`` ``[K m^-1]``
        - ``wspd``: horizontal wind speed, shape ``(..., emlays)`` ``[m s^-1]``
    """
    zf_a = jnp.asarray(zf, dtype=jnp.float64)
    zh_a = jnp.asarray(zh, dtype=jnp.float64)
    ta_a = jnp.asarray(ta, dtype=jnp.float64)
    qv_a = jnp.asarray(qv, dtype=jnp.float64)
    u_a = jnp.asarray(u_center, dtype=jnp.float64)
    v_a = jnp.asarray(v_center, dtype=jnp.float64)
    pf_a = jnp.asarray(pres_face_mb, dtype=jnp.float64)
    hmix_a = jnp.asarray(hmix, dtype=jnp.float64)
    ts_a = jnp.asarray(tsfc, dtype=jnp.float64)
    hts_a = jnp.zeros_like(ts_a) if fire_flag else jnp.asarray(stkht, dtype=jnp.float64)
    _ = psfc_mb  # Kept for exact CMAQ preplm.f signature; DTHDZ(1) overrides surface gradient

    emlays = zf_a.shape[-1]
    if emlays < 2:
        raise ValueError(f"preplm requires emlays >= 2, got {emlays}")

    # Wind speed (AD-safe sqrt at 0) and virtual temperature (preplm.f L137-142)
    uv2 = u_a * u_a + v_a * v_a
    wspd = jnp.where(uv2 > 0.0, jnp.sqrt(jnp.where(uv2 > 0.0, uv2, 1.0)), 0.0)
    tv = ta_a * (1.0 + 0.622 * (qv_a / (1.0 + qv_a)))

    # Layer thickness inverse DDZF(L) = 1 / (ZF(L) - ZF(L-1)) with ZF(0) = 0 (delta_zs.f)
    zf_prev = jnp.concatenate([jnp.zeros_like(zf_a[..., :1]), zf_a[..., :-1]], axis=-1)
    dzf = zf_a - zf_prev
    ddzf = 1.0 / jnp.where(dzf > 1.0e-12, dzf, 1.0)

    # Interpolate virtual temperature to full-layer face heights ZF (preplm.f L152-158)
    delz_mid = zh_a[..., 1:] - zh_a[..., :-1]
    delz_mid_s = jnp.where(jnp.abs(delz_mid) > 1.0e-12, delz_mid, 1.0)
    tf_low = tv[..., :-1] + (tv[..., 1:] - tv[..., :-1]) * (zf_a[..., :-1] - zh_a[..., :-1]) / delz_mid_s
    delz_top = zh_a[..., -1:] - zh_a[..., -2:-1]
    delz_top_s = jnp.where(jnp.abs(delz_top) > 1.0e-12, delz_top, 1.0)
    tf_top = tv[..., -1:] + (tv[..., -1:] - tv[..., -2:-1]) * (zf_a[..., -1:] - zh_a[..., -1:]) / delz_top_s
    tf = jnp.concatenate([tf_low, tf_top], axis=-1)

    # Potential virtual temperature at full-layer faces: PRESF(1:emlays) = pf_a[..., 1:]
    pf_top = jnp.where(pf_a[..., 1:] > 1.0e-6, pf_a[..., 1:], 1000.0)
    thv = tf * (1000.0 / pf_top) ** 0.286
    dthdz_upper = ddzf[..., 1:] * (thv[..., 1:] - thv[..., :-1])
    # preplm.f L179: DTHDZ(1) = DTHDZ(2)
    dthdz = jnp.concatenate([dthdz_upper[..., :1], dthdz_upper], axis=-1)

    # 0-based LPBL & LSTK (preplm.f L148-149, L167-168): last L with var > ZF(L-1), else 0
    # Equivalent to count of ZF(0..emlays-2) strictly less than hmix / hts.
    lpbl = jnp.sum(hmix_a[..., None] > zf_a[..., :-1], axis=-1).astype(jnp.int32)
    lstk = jnp.sum(hts_a[..., None] > zf_a[..., :-1], axis=-1).astype(jnp.int32)

    if fire_flag:
        tstk = ts_a
        wstk = wspd[..., 0]
    else:
        # preplm.f L183-185: 1-based M = MAX(1, LSTK_1 - DEG - 1) -> 0-based m0 = MAX(0, lstk - deg - 1)
        deg = min(3, emlays - 1)
        n_nodes = deg + 1
        m0 = jnp.clip(lstk - deg - 1, 0, emlays - n_nodes)
        offsets = jnp.arange(n_nodes, dtype=jnp.int32)
        node_idx = m0[..., None] + offsets  # (..., n_nodes)
        zh_nodes = jnp.take_along_axis(zh_a, node_idx, axis=-1)
        ta_nodes = jnp.take_along_axis(ta_a, node_idx, axis=-1)
        ws_nodes = jnp.take_along_axis(wspd, node_idx, axis=-1)
        tstk = poly_interp_deg(hts_a, zh_nodes, ta_nodes)
        wstk_raw = poly_interp_deg(hts_a, zh_nodes, ws_nodes)
        wstk = jnp.where(wstk_raw > 0.1, wstk_raw, 0.1)

    return lstk, lpbl, tstk, wstk, dthdz, wspd


def _neutrl_stack(h: jax.Array, b: jax.Array, u: jax.Array, us: jax.Array) -> jax.Array:
    """CMAQ ``plmris.F`` L124-127 neutral-stability plume rise ``NEUTRL(H, B, U, US)``."""
    u_s = jnp.where(u > 1.0e-12, u, 1.0)
    us_s = jnp.where(us > 1.0e-12, us, 0.1)
    b_pos = jnp.where(b > 0.0, b, 1.0)
    q = b_pos / (u_s * us_s * us_s)
    h_pos = jnp.where(h > 0.0, h, 0.0)
    arg2 = h_pos + 1.3 * q
    arg2_s = jnp.where(arg2 > 0.0, arg2, 1.0)
    val = jnp.where(b > 0.0, 1.2 * (q ** 0.6) * (arg2_s ** 0.4), 0.0)
    cap = 10.0 * h_pos
    return jnp.where(cap < val, cap, val)


def _stable_rise(b: jax.Array, u: jax.Array, s: jax.Array) -> jax.Array:
    """CMAQ ``plmris.F`` L128 / ``fire_plmris.F`` L124 stable plume rise ``STABLE(B, U, S)``."""
    u_s = jnp.where(u > 1.0e-12, u, 1.0)
    s_s = jnp.where(s > 1.0e-12, s, SMALL)
    b_pos = jnp.where(b > 0.0, b, 1.0)
    return jnp.where(b > 0.0, 2.6 * ((b_pos / (u_s * s_s)) ** D3), 0.0)


def _unstbl_rise(b: jax.Array, u: jax.Array) -> jax.Array:
    """CMAQ ``plmris.F`` L129 / ``fire_plmris.F`` L125 unstable plume rise ``UNSTBL(B, U)``."""
    u_s = jnp.where(u > 1.0e-12, u, 1.0)
    b_pos = jnp.where(b > 0.0, b, 1.0)
    return jnp.where(b > 0.0, 30.0 * ((b_pos / u_s) ** 0.6), 0.0)


def plmris(
    lstk: jax.Array,
    hfx_kin: jax.Array,
    hmix: jax.Array,
    stkdm: jax.Array,
    stkht: jax.Array,
    stktk: jax.Array,
    stkve: jax.Array,
    tstk: jax.Array,
    ustar: jax.Array,
    dthdz: jax.Array,
    ta: jax.Array,
    wspd: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    wstk: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute final effective plume centerline height ``ZPLM [m]`` (CMAQ ``plmris.F``).

    Vectorized and differentiable in ``float64`` JAX with AD-safe guards for zero/negative
    buoyancy, zero velocity/diameter, and layer-crossing exits.

    Args:
        lstk: 0-based stack-top layer index, shape ``(...,)`` ``int32``.
        hfx_kin: Kinematic sensible heat flux ``HFX / (CPD * DENS[0])``, shape ``(...,)`` ``[m K s^-1]``.
        hmix: Mixing height, shape ``(...,)`` ``[m]``.
        stkdm: Stack diameter, shape ``(...,)`` ``[m]``.
        stkht: Stack physical height, shape ``(...,)`` ``[m]``.
        stktk: Stack exhaust temperature, shape ``(...,)`` ``[K]``.
        stkve: Stack exhaust exit velocity, shape ``(...,)`` ``[m s^-1]``.
        tstk: Ambient temperature at stack top, shape ``(...,)`` ``[K]``.
        ustar: Friction velocity (clamped to ``>= 0.1`` by caller), shape ``(...,)`` ``[m s^-1]``.
        dthdz: Potential temperature gradient, shape ``(..., emlays)`` ``[K m^-1]``.
        ta: Layer temperatures, shape ``(..., emlays)`` ``[K]``.
        wspd: Layer wind speeds, shape ``(..., emlays)`` ``[m s^-1]``.
        zf: Full-layer top heights, shape ``(..., emlays)`` ``[m]``.
        zh: Layer center heights, shape ``(..., emlays)`` ``[m]``.
        wstk: Ambient wind speed at stack top, shape ``(...,)`` ``[m s^-1]``.

    Returns:
        Tuple ``(zplm, wstk_out)`` of shape ``(...,)``:
        - ``zplm``: final effective plume centerline height above ground ``[m]``
        - ``wstk_out``: clamped stack-top wind speed ``max(wstk, 1.0)`` ``[m s^-1]``
    """
    lstk_i = jnp.asarray(lstk, dtype=jnp.int32)
    hfx_a = jnp.asarray(hfx_kin, dtype=jnp.float64)
    hmix_a = jnp.asarray(hmix, dtype=jnp.float64)
    dm_a = jnp.asarray(stkdm, dtype=jnp.float64)
    ht_a = jnp.asarray(stkht, dtype=jnp.float64)
    tk_a = jnp.asarray(stktk, dtype=jnp.float64)
    ve_a = jnp.asarray(stkve, dtype=jnp.float64)
    tstk_a = jnp.asarray(tstk, dtype=jnp.float64)
    ust_a = jnp.asarray(ustar, dtype=jnp.float64)
    dthdz_a = jnp.asarray(dthdz, dtype=jnp.float64)
    ta_a = jnp.asarray(ta, dtype=jnp.float64)
    wspd_a = jnp.asarray(wspd, dtype=jnp.float64)
    zf_a = jnp.asarray(zf, dtype=jnp.float64)
    zh_a = jnp.asarray(zh, dtype=jnp.float64)
    wstk_in = jnp.asarray(wstk, dtype=jnp.float64)

    emlays = zf_a.shape[-1]
    zstk = zf_a - ht_a[..., None]

    # Guard against degenerate/fill stack temperature <= 0
    tk_safe = jnp.where(tk_a > 1.0, tk_a, 293.15)
    hstar = GRAV * hfx_a / ta_a[..., 0]
    bflx_raw = 0.25 * GRAV * (tk_a - tstk_a) * ve_a * dm_a * dm_a / tk_safe
    bflx = jnp.where((tk_a > 1.0) & (ve_a > 0.0) & (dm_a > 0.0), bflx_raw, 0.0)

    wstk_c = jnp.where(wstk_in > 1.0, wstk_in, 1.0)
    dhm_raw = 3.0 * dm_a * ve_a / wstk_c
    dhm = jnp.where((ve_a > 0.0) & (dm_a > 0.0), dhm_raw, 0.0)
    bflx_le0 = bflx <= 0.0
    zplm_mom_only = ht_a + jnp.where(dhm > 2.0, dhm, 2.0)

    # Initial stability classification & plume top DHT (plmris.F L156-234)
    dthdz_stk = jnp.take_along_axis(dthdz_a, lstk_i[..., None], axis=-1)[..., 0]
    sx_init = jnp.where(GRAV * dthdz_stk / tstk_a > SMALL, GRAV * dthdz_stk / tstk_a, SMALL)

    # Branch 1a: HSTAR > HCRIT and ZMIX <= 0 (stack above mixing height)
    t_pos = jnp.where(tstk_a > 0.0, tstk_a, 293.15)
    dth_pos = jnp.where(dthdz_stk > 0.001, dthdz_stk, 1.0)
    mom_arg = (ve_a * ve_a * dm_a * dm_a) / (tk_safe * wstk_c)
    mom_arg_s = jnp.where(mom_arg > 0.0, mom_arg, 1.0)
    dhsm_val = 0.646 * (mom_arg_s ** D3) * jnp.sqrt(t_pos) / (dth_pos ** D6)
    dhsm = jnp.where((dthdz_stk > 0.001) & (mom_arg > 0.0), dhsm_val, dhm)
    dhm_abv = jnp.where(dhsm < dhm, dhsm, dhm)

    dhn_base = _neutrl_stack(ht_a, bflx, wstk_c, ust_a)
    dhs_base = _stable_rise(bflx, wstk_c, sx_init)
    dhu_base = _unstbl_rise(bflx, wstk_c)

    # Above-PBL unstable subbranch
    dh_1a = jnp.where(dhn_base < dhs_base, dhn_base, dhs_base)
    iq_1a = jnp.where(dhn_base < dhs_base, jnp.int32(2), jnp.int32(3))
    use_m_1a = dh_1a < dhm_abv
    dh_1a = jnp.where(use_m_1a, dhm_abv, dh_1a)
    iq_1a = jnp.where(use_m_1a, jnp.int32(4), iq_1a)
    dht_1a = 1.5 * dh_1a

    # Within-PBL unstable subbranch (ZMIX > 0)
    dh_1b = jnp.where(dhn_base < dhu_base, dhn_base, dhu_base)
    iq_1b = jnp.where(dhn_base < dhu_base, jnp.int32(2), jnp.int32(1))
    use_m_1b = dh_1b < dhm
    dh_1b = jnp.where(use_m_1b, dhm, dh_1b)
    iq_1b = jnp.where(use_m_1b, jnp.int32(4), iq_1b)
    dht_1b = 1.5 * dh_1b

    zmix_le0 = (hmix_a - ht_a) <= 0.0
    dht_unst = jnp.where(zmix_le0, dht_1a, dht_1b)
    iq_unst = jnp.where(zmix_le0, iq_1a, iq_1b)

    # Branch 2: Stable (HSTAR < -HCRIT or DTHDZ(LSTK) > 0.001)
    dhn_s = 1.5 * dhn_base
    dht_s = 1.5 * dhs_base
    dht_stab = jnp.where(dhn_s < dht_s, dhn_s, dht_s)
    iq_stab = jnp.where(dhn_s < dht_s, jnp.int32(2), jnp.int32(3))

    # Branch 3: Neutral
    dht_neut = 1.5 * dhn_base
    iq_neut = jnp.int32(2)

    is_unst = hstar > HCRIT
    is_stab = (~is_unst) & ((hstar < -HCRIT) | (dthdz_stk > 0.001))
    dht0 = jnp.where(is_unst, dht_unst, jnp.where(is_stab, dht_stab, dht_neut))
    iq0 = jnp.where(is_unst, iq_unst, jnp.where(is_stab, iq_stab, iq_neut))

    # Iterative multi-layer buoyancy loop (plmris.F L243-318), at most emlays iterations
    active0 = (~bflx_le0) & (iq0 != 4)
    sx0 = sx_init

    def _loop_body(nn: int, carry):
        zplm_c, lplm_c, iq_c, sx_c, active_c = carry
        zstk_cur = jnp.take_along_axis(zstk, lplm_c[..., None], axis=-1)[..., 0]
        rx = zplm_c - zstk_cur

        # Exit when rx <= 0
        still_rising = active_c & (rx > 0.0)
        at_top = still_rising & (lplm_c >= (emlays - 1))
        zplm_top_cap = jnp.where(zplm_c < zstk[..., -1], zplm_c, zstk[..., -1])
        zplm_after_cap = jnp.where(at_top, zplm_top_cap, zplm_c)

        step_mask = still_rising & (~at_top)

        # Residual buoyancy flux RBFLX (plmris.F L259-278)
        wspd_cur = jnp.take_along_axis(wspd_a, lplm_c[..., None], axis=-1)[..., 0]
        wplm_prev = jnp.where(nn == 0, wstk_c, wspd_cur)

        rx_pos = jnp.where(rx > 0.0, rx, 1.0)
        rx_1 = D45 * rx_pos
        rb1 = wplm_prev * (rx_1 ** FIVETHD)

        px = ht_a + TWOTHD * zplm_c
        px_safe = jnp.where(px > 1.0e-12, px, 1.0)
        rb2 = D2664 * (rx_pos ** FIVETHD) * wplm_prev * (ust_a * ust_a) / (px_safe ** TWOTHD)

        rb3 = D59319 * wplm_prev * sx_c * (rx_pos ** 3)
        rbflx = jnp.where(iq_c == 1, rb1, jnp.where(iq_c == 2, rb2, rb3))
        rbflx = jnp.where(step_mask, rbflx, 0.0)

        # Advance layer LPLM -> LPLM + 1 (plmris.F L281-315)
        lplm_next = jnp.where(step_mask, jnp.minimum(lplm_c + 1, emlays - 1), lplm_c)
        wplm_raw = jnp.take_along_axis(wspd_a, lplm_next[..., None], axis=-1)[..., 0]
        tplm_next = jnp.take_along_axis(ta_a, lplm_next[..., None], axis=-1)[..., 0]
        dthdz_next = jnp.take_along_axis(dthdz_a, lplm_next[..., None], axis=-1)[..., 0]
        wplm_next = jnp.where(wplm_raw > 1.0, wplm_raw, 1.0)

        sx_next = GRAV * dthdz_next / tplm_next
        is_up_stab = sx_next > SMALL

        # Upper-layer stable branch
        dhn_us = 1.5 * _neutrl_stack(ht_a, rbflx, wplm_next, ust_a)
        dht_us_st = 1.5 * _stable_rise(rbflx, wplm_next, jnp.where(is_up_stab, sx_next, SMALL))
        dht_up_stab = jnp.where(dhn_us < dht_us_st, dhn_us, dht_us_st)
        iq_up_stab = jnp.where(dhn_us < dht_us_st, jnp.int32(2), jnp.int32(3))

        # Upper-layer neutral/unstable branch
        dhn_uu = _neutrl_stack(ht_a, rbflx, wplm_next, ust_a)
        dhu_uu = _unstbl_rise(rbflx, wplm_next)
        dh_up_un = jnp.where(dhn_uu < dhu_uu, dhn_uu, dhu_uu)
        iq_up_un = jnp.where(dhn_uu < dhu_uu, jnp.int32(2), jnp.int32(1))
        dht_up_un = 1.5 * dh_up_un

        dht_new = jnp.where(is_up_stab, dht_up_stab, dht_up_un)
        iq_new = jnp.where(is_up_stab, iq_up_stab, iq_up_un)

        # ZPLM = ZSTK(LPLM - 1) + DHT (here lplm_c == lplm_next - 1 when step_mask is True)
        zplm_new = zstk_cur + dht_new

        return (
            jnp.where(step_mask, zplm_new, zplm_after_cap),
            lplm_next,
            jnp.where(step_mask, iq_new, iq_c),
            jnp.where(step_mask, sx_next, sx_c),
            step_mask,
        )

    zplm_loop, _, _, _, _ = jax.lax.fori_loop(
        0, emlays, _loop_body, (dht0, lstk_i, iq0, sx0, active0)
    )

    # Layer-1 combustion stack boost (plmris.F L324-329)
    boost = ((ht_a + TWOTHD * zplm_loop) <= zf_a[..., 0]) & (tk_a > ta_a[..., 0])
    zplm_adj = jnp.where(boost, zh_a[..., 1], zplm_loop)
    zplm_buoy = ht_a + TWOTHD * zplm_adj

    zplm_final = jnp.where(bflx_le0, zplm_mom_only, zplm_buoy)
    return zplm_final, wstk_c


def fire_plmris(
    lstk: jax.Array,
    hfx_kin: jax.Array,
    hmix: jax.Array,
    bflx: jax.Array,
    tstk: jax.Array,
    ustar: jax.Array,
    dthdz: jax.Array,
    ta: jax.Array,
    wspd: jax.Array,
    zf: jax.Array,
    wstk: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute wildfire / prescribed-fire plume centerline height ``ZPLM [m]`` (``fire_plmris.F``).

    Args:
        lstk: 0-based fire source layer index (``0``), shape ``(...,)`` ``int32``.
        hfx_kin: Kinematic sensible heat flux ``HFX / (CPD * DENS[0])``, shape ``(...,)`` ``[m K s^-1]``.
        hmix: Mixing height, shape ``(...,)`` ``[m]``.
        bflx: Fire buoyancy flux ``HFLUX * 9.2752e-3``, shape ``(...,)`` ``[m^4 s^-3]``.
        tstk: Surface temperature, shape ``(...,)`` ``[K]``.
        ustar: Friction velocity (``>= 0.1``), shape ``(...,)`` ``[m s^-1]``.
        dthdz: Virtual potential temperature gradient, shape ``(..., emlays)`` ``[K m^-1]``.
        ta: Layer temperatures, shape ``(..., emlays)`` ``[K]``.
        wspd: Layer wind speeds, shape ``(..., emlays)`` ``[m s^-1]``.
        zf: Full-layer top heights, shape ``(..., emlays)`` ``[m]``.
        wstk: Layer-0 wind speed, shape ``(...,)`` ``[m s^-1]``.

    Returns:
        Tuple ``(zplm, wstk_out)`` of shape ``(...,)``:
        - ``zplm``: final effective fire plume centerline height above ground ``[m]``
        - ``wstk_out``: clamped wind speed ``max(wstk, 1.0)`` ``[m s^-1]``
    """
    lstk_i = jnp.asarray(lstk, dtype=jnp.int32)
    hfx_a = jnp.asarray(hfx_kin, dtype=jnp.float64)
    hmix_a = jnp.asarray(hmix, dtype=jnp.float64)
    bflx_a = jnp.asarray(bflx, dtype=jnp.float64)
    tstk_a = jnp.asarray(tstk, dtype=jnp.float64)
    ust_a = jnp.asarray(ustar, dtype=jnp.float64)
    dthdz_a = jnp.asarray(dthdz, dtype=jnp.float64)
    ta_a = jnp.asarray(ta, dtype=jnp.float64)
    wspd_a = jnp.asarray(wspd, dtype=jnp.float64)
    zf_a = jnp.asarray(zf, dtype=jnp.float64)
    wstk_in = jnp.asarray(wstk, dtype=jnp.float64)

    emlays = zf_a.shape[-1]
    wstk_c = jnp.where(wstk_in > 1.0, wstk_in, 1.0)
    bflx_pos = jnp.where(bflx_a > 0.0, bflx_a, 0.0)

    def _fire_neutrl(b: jax.Array, u: jax.Array, us: jax.Array) -> jax.Array:
        u_s = jnp.where(u > 1.0e-12, u, 1.0)
        us_s = jnp.where(us > 1.0e-12, us, 0.1)
        return FIRE_NEUTRL_COEF * b / (u_s * us_s * us_s)

    hstar = GRAV * hfx_a / ta_a[..., 0]
    dthdz_stk = jnp.take_along_axis(dthdz_a, lstk_i[..., None], axis=-1)[..., 0]
    sx_init = jnp.where(GRAV * dthdz_stk / tstk_a > SMALL, GRAV * dthdz_stk / tstk_a, SMALL)

    dhn_base = _fire_neutrl(bflx_pos, wstk_c, ust_a)
    dhs_base = _stable_rise(bflx_pos, wstk_c, sx_init)
    dhu_base = _unstbl_rise(bflx_pos, wstk_c)

    # Unstable branches (fire_plmris.F L142-198)
    dh_1a = jnp.where(dhn_base < dhs_base, dhn_base, dhs_base)
    iq_1a = jnp.where(dhn_base < dhs_base, jnp.int32(2), jnp.int32(3))
    dh_1b = jnp.where(dhn_base < dhu_base, dhn_base, dhu_base)
    iq_1b = jnp.where(dhn_base < dhu_base, jnp.int32(2), jnp.int32(1))
    dht_unst = 1.5 * jnp.where(hmix_a <= 0.0, dh_1a, dh_1b)
    iq_unst = jnp.where(hmix_a <= 0.0, iq_1a, iq_1b)

    # Stable branch (L200-210)
    dhn_s = 1.5 * dhn_base
    dht_s = 1.5 * dhs_base
    dht_stab = jnp.where(dhn_s < dht_s, dhn_s, dht_s)
    iq_stab = jnp.where(dhn_s < dht_s, jnp.int32(2), jnp.int32(3))

    # Neutral branch (L212-215)
    dht_neut = 1.5 * dhn_base
    iq_neut = jnp.int32(2)

    is_unst = hstar > HCRIT
    is_stab = (~is_unst) & ((hstar < -HCRIT) | (dthdz_stk > 0.001))
    dht0 = jnp.where(is_unst, dht_unst, jnp.where(is_stab, dht_stab, dht_neut))
    iq0 = jnp.where(is_unst, iq_unst, jnp.where(is_stab, iq_stab, iq_neut))

    active0 = bflx_a > 0.0

    def _loop_body(nn: int, carry):
        zplm_c, lplm_c, iq_c, sx_c, active_c = carry
        zf_cur = jnp.take_along_axis(zf_a, lplm_c[..., None], axis=-1)[..., 0]
        rx = zplm_c - zf_cur

        still_rising = active_c & (rx > 0.0)
        at_top = still_rising & (lplm_c >= (emlays - 1))
        zplm_top_cap = jnp.where(zplm_c < zf_a[..., -1], zplm_c, zf_a[..., -1])
        zplm_after_cap = jnp.where(at_top, zplm_top_cap, zplm_c)

        step_mask = still_rising & (~at_top)

        wspd_cur = jnp.take_along_axis(wspd_a, lplm_c[..., None], axis=-1)[..., 0]
        wplm_prev = jnp.where(nn == 0, wstk_c, wspd_cur)

        rx_pos = jnp.where(rx > 0.0, rx, 1.0)
        rx_1 = D45 * rx_pos
        rb1 = wplm_prev * (rx_1 ** FIVETHD)

        px = TWOTHD * zplm_c
        px_safe = jnp.where(px > 1.0e-12, px, 1.0)
        rb2 = D2664 * (rx_pos ** FIVETHD) * wplm_prev * (ust_a * ust_a) / (px_safe ** TWOTHD)

        rb3 = D59319 * wplm_prev * sx_c * (rx_pos ** 3)
        rbflx = jnp.where(iq_c == 1, rb1, jnp.where(iq_c == 2, rb2, rb3))
        rbflx = jnp.where(step_mask, rbflx, 0.0)

        lplm_next = jnp.where(step_mask, jnp.minimum(lplm_c + 1, emlays - 1), lplm_c)
        wplm_raw = jnp.take_along_axis(wspd_a, lplm_next[..., None], axis=-1)[..., 0]
        tplm_next = jnp.take_along_axis(ta_a, lplm_next[..., None], axis=-1)[..., 0]
        dthdz_next = jnp.take_along_axis(dthdz_a, lplm_next[..., None], axis=-1)[..., 0]
        # fire_plmris.F L272: IF (WPLM .EQ. 0.0) WPLM = 1.0
        wplm_next = jnp.where(wplm_raw == 0.0, 1.0, wplm_raw)

        sx_next = GRAV * dthdz_next / tplm_next
        is_up_stab = sx_next > SMALL

        dhn_us = 1.5 * _fire_neutrl(rbflx, wplm_next, ust_a)
        dht_us_st = 1.5 * _stable_rise(rbflx, wplm_next, jnp.where(is_up_stab, sx_next, SMALL))
        dht_up_stab = jnp.where(dhn_us < dht_us_st, dhn_us, dht_us_st)
        iq_up_stab = jnp.where(dhn_us < dht_us_st, jnp.int32(2), jnp.int32(3))

        dhn_uu = _fire_neutrl(rbflx, wplm_next, ust_a)
        dhu_uu = _unstbl_rise(rbflx, wplm_next)
        dh_up_un = jnp.where(dhn_uu < dhu_uu, dhn_uu, dhu_uu)
        iq_up_un = jnp.where(dhn_uu < dhu_uu, jnp.int32(2), jnp.int32(1))
        dht_up_un = 1.5 * dh_up_un

        dht_new = jnp.where(is_up_stab, dht_up_stab, dht_up_un)
        iq_new = jnp.where(is_up_stab, iq_up_stab, iq_up_un)
        zplm_new = zf_cur + dht_new

        return (
            jnp.where(step_mask, zplm_new, zplm_after_cap),
            lplm_next,
            jnp.where(step_mask, iq_new, iq_c),
            jnp.where(step_mask, sx_next, sx_c),
            step_mask,
        )

    zplm_loop, _, _, _, _ = jax.lax.fori_loop(
        0, emlays, _loop_body, (dht0, lstk_i, iq0, sx_init, active0)
    )
    zplm_final = jnp.where(bflx_a > 0.0, TWOTHD * zplm_loop, 0.0)
    return zplm_final, wstk_c


def plsprd(
    dthdz: jax.Array,
    zf: jax.Array,
    cefstk: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute initial plume vertical spread ``(pltop, plbot)`` ``[m]`` (CMAQ ``plsprd.f``).

    Used when ``IPVERT = 1`` (Gillani parameterization).

    Args:
        dthdz: Potential temperature lapse rate, shape ``(..., emlays)`` ``[K m^-1]``.
        zf: Full-layer top face heights above ground, shape ``(..., emlays)`` ``[m]``.
        cefstk: Effective plume centerline height ``ZPLM``, shape ``(...,)`` ``[m]``.

    Returns:
        Tuple ``(pltop, plbot)`` of plume top and bottom heights above ground,
        each shape ``(...,)`` ``[m]``.
    """
    dthdz_a = jnp.asarray(dthdz, dtype=jnp.float64)
    zf_a = jnp.asarray(zf, dtype=jnp.float64)
    cef_a = jnp.asarray(cefstk, dtype=jnp.float64)

    emlays = zf_a.shape[-1]
    # First 0-based K such that cefstk <= zf[K], clamped to emlays - 1 (plsprd.f L88-92)
    k_idx = jnp.sum(cef_a[..., None] > zf_a[..., :-1], axis=-1).astype(jnp.int32)
    dtdz = jnp.take_along_axis(dthdz_a, k_idx[..., None], axis=-1)[..., 0] + GAMMA_AD

    # Guard exp(-117 * dtdz) against extreme negative lapse rates
    exp_arg = jnp.clip(-117.0 * dtdz, -700.0, 700.0)
    sig_raw = SPRFAC * jnp.exp(exp_arg)
    sigz0 = jnp.where(sig_raw > 10.0, sig_raw, 10.0)
    dpth = SZ0FAC * sigz0

    pltop_raw = cef_a + 0.5 * dpth
    plbot_raw = cef_a - 0.5 * dpth

    zf_top = zf_a[..., emlays - 1]
    plbot = jnp.where(plbot_raw > 0.0, plbot_raw, 0.0)
    pltop = jnp.where(pltop_raw < zf_top, pltop_raw, zf_top)
    plbot = jnp.where(plbot < (zf_top - 1.0), plbot, zf_top - 1.0)
    return pltop, plbot


def compute_plume_lfrac(
    zbot: jax.Array,
    ztop: jax.Array,
    zf: jax.Array,
    *,
    fire_flag: bool = False,
    acres: jax.Array | None = None,
    bflx: jax.Array | None = None,
) -> jax.Array:
    """Allocate plume ``[zbot, ztop]`` to vertical model layers ``LFRAC`` (``PT3D_DEFN.F``).

    Ports CMAQ ``PT3D_DEFN.F`` lines 1080-1087 and 1252-1371 verbatim:
    - Computes exact linear overlap of ``[zbot, ztop]`` with each layer ``[zzf[L], zzf[L+1]]``.
    - If ``ztop <= zf[lbot]`` or ``lbot == emlays - 1``, assigns ``1.0`` to ``lbot``.
    - If ``ztop <= zbot`` (degenerate thickness) or any layer fraction is negative, resets to
      ``1.0`` in surface layer ``0``.
    - For fires (``fire_flag=True``):
      - If ``bflx <= 0.0``, puts ``1.0`` in layer ``0``.
      - Otherwise computes smoldering fraction ``SFRACT = 1 - min(0.0703*ln(acres)+0.3, 1.0)``
        (with ``SFRACT = 1.0`` when ``acres <= 0.0``) and redistributes ``SFRACT`` uniformly
        over ``[0, zbot]``.

    Args:
        zbot: Plume bottom height above ground, shape ``(...,)`` ``[m]``.
        ztop: Plume top height above ground, shape ``(...,)`` ``[m]``.
        zf: Full-layer top face heights above ground, shape ``(..., emlays)`` ``[m]``.
        fire_flag: ``True`` for wildfire / prescribed-fire streams.
        acres: Optional fire area burned, shape ``(...,)`` ``[acres day^-1]``.
        bflx: Optional fire buoyancy flux, shape ``(...,)`` ``[m^4 s^-3]`` (forces layer 0 if ``<= 0``).

    Returns:
        Vertical emission layer fractions ``lfrac``, shape ``(..., emlays)`` ``[1]``.
    """
    zbot_a = jnp.asarray(zbot, dtype=jnp.float64)
    ztop_a = jnp.asarray(ztop, dtype=jnp.float64)
    zf_a = jnp.asarray(zf, dtype=jnp.float64)

    emlays = zf_a.shape[-1]
    zf_bot = jnp.concatenate([jnp.zeros_like(zf_a[..., :1]), zf_a[..., :-1]], axis=-1)
    zf_top = zf_a
    lay_idx = jnp.arange(emlays, dtype=jnp.int32)

    # 0-based LBOT: first L with zbot <= zf[L], else emlays - 1 (PT3D_DEFN.F L1252-1260)
    lbot = jnp.sum(zbot_a[..., None] > zf_a[..., :-1], axis=-1).astype(jnp.int32)
    # 0-based LTOP: first L >= lbot with ztop <= zf[L], else emlays - 1 (L1283-1289)
    ltop = jnp.sum(ztop_a[..., None] > zf_a[..., :-1], axis=-1).astype(jnp.int32)
    ltop = jnp.maximum(ltop, lbot)

    zf_lbot = jnp.take_along_axis(zf_a, lbot[..., None], axis=-1)[..., 0]
    single_lay = (ztop_a <= zf_lbot) | (lbot == (emlays - 1))
    zdiff = ztop_a - zbot_a
    degen = (~single_lay) & (zdiff <= 0.0)

    ddz = 1.0 / jnp.where(zdiff > 0.0, zdiff, 1.0)
    is_lbot = lay_idx == lbot[..., None]
    is_ltop = lay_idx == ltop[..., None]
    is_mid = (lay_idx > lbot[..., None]) & (lay_idx < ltop[..., None])

    # Multi-layer fractions matching PT3D_DEFN.F L1297-1319 verbatim
    # Note: if ztop > zf[emlays - 1], LTOP = emlays - 1 and TFRAC[LTOP] = (ztop - zf[LTOP-1]) / zdiff
    multi_frac = jnp.where(
        is_lbot,
        ddz[..., None] * (zf_top - zbot_a[..., None]),
        jnp.where(
            is_ltop,
            ddz[..., None] * (ztop_a[..., None] - zf_bot),
            jnp.where(is_mid, ddz[..., None] * (zf_top - zf_bot), 0.0),
        ),
    )

    single_frac = is_lbot.astype(jnp.float64)
    surf_only = (lay_idx == 0).astype(jnp.float64)

    tfrac = jnp.where(
        single_lay[..., None],
        single_frac,
        jnp.where(degen[..., None], surf_only, multi_frac),
    )

    # PT3D_DEFN.F L1324-1337: if any negative fraction, reset to surface layer 0
    has_neg = jnp.any(tfrac < 0.0, axis=-1)
    tfrac = jnp.where(has_neg[..., None], surf_only, tfrac)

    if fire_flag:
        # Smoldering redistribution (PT3D_DEFN.F L1339-1371)
        if acres is None:
            sfract = jnp.ones_like(zbot_a)
        else:
            ac_a = jnp.asarray(acres, dtype=jnp.float64)
            ac_pos = ac_a > 0.0
            ac_safe = jnp.where(ac_pos, ac_a, 1.0)
            besize = jnp.minimum(0.0703 * jnp.log(ac_safe) + 0.3, 1.0)
            sfract = jnp.where(ac_pos, 1.0 - besize, 1.0)

        zdiff_f = zbot_a  # ZZF(0) == 0.0
        has_sub = zdiff_f > 0.0
        ddz_f = 1.0 / jnp.where(has_sub, zdiff_f, 1.0)
        below_lbot = lay_idx < lbot[..., None]
        above_lbot = (lay_idx > lbot[..., None]) & (lay_idx <= ltop[..., None])

        tf_sub = jnp.where(
            below_lbot,
            ddz_f[..., None] * (zf_top - zf_bot) * sfract[..., None],
            jnp.where(
                is_lbot,
                tfrac + (ddz_f[..., None] * (zbot_a[..., None] - zf_bot) - tfrac) * sfract[..., None],
                jnp.where(above_lbot, tfrac * (1.0 - sfract[..., None]), tfrac),
            ),
        )
        tf_nosub = jnp.where(
            is_lbot | above_lbot,
            tfrac * (1.0 - sfract[..., None]),
            tfrac,
        )
        tfrac = jnp.where(has_sub[..., None], tf_sub, tf_nosub)

        # PT3D_DEFN.F L1081-1086: if fire BFLUX <= 0, 100% into surface layer 0
        if bflx is not None:
            bflx_a = jnp.asarray(bflx, dtype=jnp.float64)
            tfrac = jnp.where((bflx_a <= 0.0)[..., None], surf_only, tfrac)

    # PT3D_DEFN.F L761-768: floor negatives and renormalize if any negative remains
    has_neg2 = jnp.any(tfrac < 0.0, axis=-1)
    tfrac_clamped = jnp.where(tfrac > 0.0, tfrac, 0.0)
    tsum = jnp.sum(tfrac_clamped, axis=-1, keepdims=True)
    tfrac_renorm = jnp.where(tsum > 0.0, tfrac_clamped / jnp.where(tsum > 0.0, tsum, 1.0), surf_only)
    tfrac = jnp.where(has_neg2[..., None], tfrac_renorm, tfrac)

    return tfrac


@partial(jax.jit, static_argnames=("fire_flag", "ipvert"))
def _pt3d_plume_kernel(
    zf: jax.Array,
    zh: jax.Array,
    ta: jax.Array,
    qv: jax.Array,
    u_center: jax.Array,
    v_center: jax.Array,
    pres_face_mb: jax.Array,
    hmix: jax.Array,
    hfx_kin: jax.Array,
    psfc_mb: jax.Array,
    tsfc: jax.Array,
    ustar: jax.Array,
    stkht: jax.Array,
    stkdm: jax.Array,
    stktk: jax.Array,
    stkve: jax.Array,
    bflx: jax.Array,
    acres: jax.Array,
    *,
    fire_flag: bool,
    ipvert: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """JIT-compiled batch plume rise + vertical layer fraction kernel over ``(n_stk,)``."""
    lstk, _, tstk, wstk, dthdz, wspd = preplm(
        zf, zh, ta, qv, u_center, v_center, pres_face_mb, hmix, psfc_mb, tsfc, stkht,
        fire_flag=fire_flag,
    )
    ust_c = jnp.where(ustar > USTARMIN, ustar, USTARMIN)

    if fire_flag:
        zplm, _ = fire_plmris(lstk, hfx_kin, hmix, bflx, tstk, ust_c, dthdz, ta, wspd, zf, wstk)
    else:
        zplm, _ = plmris(
            lstk, hfx_kin, hmix, stkdm, stkht, stktk, stkve,
            tstk, ust_c, dthdz, ta, wspd, zf, zh, wstk,
        )

    if ipvert == 0:
        if fire_flag:
            ztop = 1.5 * zplm
            zbot = 0.5 * zplm
        else:
            dh = zplm - stkht
            ztop = stkht + 1.5 * dh
            zbot = stkht + 0.5 * dh
    else:
        ztop, zbot = plsprd(dthdz, zf, zplm)

    lfrac = compute_plume_lfrac(
        zbot, ztop, zf,
        fire_flag=fire_flag,
        acres=acres if fire_flag else None,
        bflx=bflx if fire_flag else None,
    )
    return lfrac, zplm, zbot, ztop


def compute_pt3d_lfrac_batch(
    *,
    col_0: np.ndarray,
    row_0: np.ndarray,
    stkht: np.ndarray,
    stkdm: np.ndarray,
    stktk: np.ndarray,
    stkve: np.ndarray,
    zf: np.ndarray,
    zh: np.ndarray,
    ta: np.ndarray,
    qv: np.ndarray,
    dens: np.ndarray,
    u_cstag: np.ndarray,
    v_cstag: np.ndarray,
    hfx: np.ndarray,
    pbl: np.ndarray,
    temp2: np.ndarray,
    ustar: np.ndarray,
    prsfc: np.ndarray,
    x3face: np.ndarray,
    vgtop: float = 5000.0,
    fire_flag: bool = False,
    hflux: np.ndarray | None = None,
    acres: np.ndarray | None = None,
    ipvert: int = 0,
    emlays: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute CMAQ v6.0 ``PT3D`` vertical layer fractions ``LFRAC`` for a batch of in-domain stacks.

    Gathers cell-column meteorology at ``(row_0, col_0)`` (matching ``PTMET.F`` L294–335,
    averaging C-staggered ``u_cstag``/``v_cstag`` to cell centers), converts ``HFX [W m^-2]``
    to kinematic ``[m K s^-1]`` via ``HFX / (CPD * DENS[0])``, converts fire ``HFLUX`` to
    ``BFLUX = HFLUX * 9.2752e-3 [m^4 s^-3]``, runs JIT-compiled Briggs plume rise, and returns
    layer fractions plus active plume top layer count ``ptlays``.

    Args:
        col_0, row_0: 0-based grid column/row indices, shape ``(n_stk,)`` ``int64``.
        stkht, stkdm, stktk, stkve: Stack parameters, shape ``(n_stk,)``
            ``[m, m, K, m s^-1]``.
        zf, zh, ta, qv, dens: 3D meteorology arrays, shape ``(nz, ny, nx)``
            ``[m, m, K, kg kg^-1, kg m^-3]``.
        u_cstag: C-staggered x-wind, shape ``(nz, ny, nx + 1)`` ``[m s^-1]``.
        v_cstag: C-staggered y-wind, shape ``(nz, ny + 1, nx)`` ``[m s^-1]``.
        hfx, pbl, temp2, ustar, prsfc: 2D surface meteorology, shape ``(ny, nx)``
            ``[W m^-2, m, K, m s^-1, Pa]``.
        x3face: Vertical sigma-coordinate face levels ``VGLVLS``, shape ``(nz + 1,)`` ``[1]``.
        vgtop: Model-top pressure ``VGTOP`` ``[Pa]`` (default ``5000.0``).
        fire_flag: ``True`` for fire streams (uses ``fire_plmris`` + smoldering redistribution).
        hflux: Optional hourly fire heat flux, shape ``(n_stk,)`` (``BTU s^-1`` convention per
            CMAQ ``PT3D_DEFN.F`` L1071).
        acres: Optional daily fire area burned, shape ``(n_stk,)`` ``[acres day^-1]``.
        ipvert: Vertical spread flag: ``0`` = Turner default (CMAQ 12SE1 benchmark default),
            ``1`` = Gillani ``PLSPRD``.
        emlays: Number of emission layers for plume rise (default ``nz``, matching CMAQ
            ``DESID_LAYS = NLAYS``).

    Returns:
        Tuple ``(lfrac, zplm, ptlays)``:
        - ``lfrac``: ``(n_stk, emlays)`` ``[1]`` float64 layer fractions
        - ``zplm``: ``(n_stk,)`` ``[m]`` float64 plume centerline heights
        - ``ptlays``: highest 1-based layer index with any non-zero fraction (``1 <= ptlays <= emlays``)
    """
    nz = int(zf.shape[0])
    nl = nz if emlays is None else min(int(emlays), nz)
    n_stk = int(len(col_0))
    if n_stk == 0:
        return np.zeros((0, nl), dtype=np.float64), np.zeros((0,), dtype=np.float64), 1

    r = np.asarray(row_0, dtype=np.int64)
    c = np.asarray(col_0, dtype=np.int64)

    # Cell-centered winds matching PTMET.F L327-331
    u_cc = 0.5 * (u_cstag[:nl, :, :-1] + u_cstag[:nl, :, 1:])
    v_cc = 0.5 * (v_cstag[:nl, :-1, :] + v_cstag[:nl, 1:, :])

    # Gather per-stack profiles: (n_stk, nl)
    zf_s = np.asarray(zf[:nl, r, c].T, dtype=np.float64)
    zh_s = np.asarray(zh[:nl, r, c].T, dtype=np.float64)
    ta_s = np.asarray(ta[:nl, r, c].T, dtype=np.float64)
    qv_s = np.asarray(qv[:nl, r, c].T, dtype=np.float64)
    u_s = np.asarray(u_cc[:, r, c].T, dtype=np.float64)
    v_s = np.asarray(v_cc[:, r, c].T, dtype=np.float64)
    dens0_s = np.asarray(dens[0, r, c], dtype=np.float64)

    hfx_s = np.asarray(hfx[r, c], dtype=np.float64)
    hfx_kin_s = hfx_s / (CPD * np.where(dens0_s > 1.0e-6, dens0_s, 1.2))
    hmix_s = np.asarray(pbl[r, c], dtype=np.float64)
    tsfc_s = np.asarray(temp2[r, c], dtype=np.float64)
    ustar_s = np.asarray(ustar[r, c], dtype=np.float64)
    prsfc_pa_s = np.asarray(prsfc[r, c], dtype=np.float64)
    psfc_mb_s = prsfc_pa_s * CONVPA

    # Full-layer face pressures PRESF(0:nl) [mb] (PT3D_DEFN.F L1162-1166)
    x3f = np.asarray(x3face[: nl + 1], dtype=np.float64)
    pres_face_mb_s = (x3f[None, :] * (prsfc_pa_s[:, None] - float(vgtop)) + float(vgtop)) * CONVPA

    # Sanitize fill values (e.g. IOAPI BADVAL3 = -9.999e36) on stack/fire inputs
    ht_s = np.zeros(n_stk, dtype=np.float64) if fire_flag else np.where(
        np.isfinite(stkht) & (stkht > 0.0), np.asarray(stkht, dtype=np.float64), 0.0
    )
    dm_s = np.zeros(n_stk, dtype=np.float64) if fire_flag else np.where(
        np.isfinite(stkdm) & (stkdm > 0.0), np.asarray(stkdm, dtype=np.float64), 0.0
    )
    tk_s = np.zeros(n_stk, dtype=np.float64) if fire_flag else np.where(
        np.isfinite(stktk) & (stktk > 0.0), np.asarray(stktk, dtype=np.float64), 0.0
    )
    ve_s = np.zeros(n_stk, dtype=np.float64) if fire_flag else np.where(
        np.isfinite(stkve) & (stkve > 0.0), np.asarray(stkve, dtype=np.float64), 0.0
    )

    if fire_flag:
        hf_arr = (
            np.zeros(n_stk, dtype=np.float64)
            if hflux is None
            else np.where(np.isfinite(hflux) & (hflux > 0.0), np.asarray(hflux, dtype=np.float64), 0.0)
        )
        bflx_s = hf_arr * BTU2M4PS3
        acres_s = (
            np.zeros(n_stk, dtype=np.float64)
            if acres is None
            else np.where(np.isfinite(acres) & (acres > 0.0), np.asarray(acres, dtype=np.float64), 0.0)
        )
    else:
        bflx_s = np.zeros(n_stk, dtype=np.float64)
        acres_s = np.zeros(n_stk, dtype=np.float64)

    lfrac_j, zplm_j, _, _ = _pt3d_plume_kernel(
        jnp.asarray(zf_s),
        jnp.asarray(zh_s),
        jnp.asarray(ta_s),
        jnp.asarray(qv_s),
        jnp.asarray(u_s),
        jnp.asarray(v_s),
        jnp.asarray(pres_face_mb_s),
        jnp.asarray(hmix_s),
        jnp.asarray(hfx_kin_s),
        jnp.asarray(psfc_mb_s),
        jnp.asarray(tsfc_s),
        jnp.asarray(ustar_s),
        jnp.asarray(ht_s),
        jnp.asarray(dm_s),
        jnp.asarray(tk_s),
        jnp.asarray(ve_s),
        jnp.asarray(bflx_s),
        jnp.asarray(acres_s),
        fire_flag=bool(fire_flag),
        ipvert=int(ipvert),
    )

    lfrac_np = np.asarray(lfrac_j, dtype=np.float64)
    zplm_np = np.asarray(zplm_j, dtype=np.float64)

    # Highest 1-based layer with any non-zero fraction (PT3D_DEFN.F L771-774)
    active_layers = np.nonzero(np.any(lfrac_np > 0.0, axis=0))[0]
    ptlays = int(active_layers[-1]) + 1 if active_layers.size > 0 else 1
    return lfrac_np, zplm_np, ptlays
