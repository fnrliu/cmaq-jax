"""CMAQ v6.0 ACM2 vertical eddy diffusivity (``EDDYX``) and PBL stability diagnostics in JAX.

Faithful ``float64``, ``jax.jit``-able, and ``jax.grad``-differentiable port of:
- ``external/CMAQ/CCTM/src/vdiff/acm2/eddyx.F`` (Holtslag & Boville 1993 + Pleim5 local Kz)
- ``external/CMAQ/CCTM/src/vdiff/acm2/ASX_DATA_MOD.F`` (``THETAV``, ``KZMIN``, ``MOL``, ``HOL``,
  ``LPBL``/``lcbl``, ``CONVCT``, and ``WSTAR``)

All 3D arrays follow CMAQ-JAX's bottom-up ``(nz, ny, nx)`` convention (layer ``0`` is the
surface; layer ``nz - 1`` is model top with zero-flux ``kz[-1] = 0.0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

# Exact CMAQ v6.0 const_mod.f90 & ASX_DATA_MOD.F constants (NIST 2019)
KARMAN: float = 0.40
GAMAH: float = 16.0
BETAH: float = 5.0
RLAM: float = 80.0  # Asymptotic mixing length [m]
GRAV: float = 9.80622  # Standard gravity [m s^-2]
DAVO: float = 6.02214076e23  # Avogadro constant [mol^-1]
DKBOLTZ: float = 1.380649e-23  # Boltzmann constant [J K^-1]
RGASUNIV: float = DAVO * DKBOLTZ  # Universal gas constant [J mol^-1 K^-1]
MWAIR: float = 28.9628  # Mean dry-air molecular weight [g mol^-1]
MWWAT: float = 18.0153  # Water vapor molecular weight [g mol^-1]
RDGAS: float = 1.0e3 * RGASUNIV / MWAIR  # Dry air gas constant [J kg^-1 K^-1] (~287.07385)
RWVAP: float = 1.0e3 * RGASUNIV / MWWAT  # Water vapor gas constant [J kg^-1 K^-1] (~461.52230)
CPD: float = 3.5 * RDGAS  # Specific heat of dry air in const_mod.f90 / ASX_DATA_MOD.F [J kg^-1 K^-1]
CPAIR_EDDY_BASE: float = 1004.67  # Hardcoded base cp in eddyx.F L170 moist HIRPBL branch [J kg^-1 K^-1]
P0_PA: float = 100000.0  # Reference pressure for potential temperature [Pa]
STDTEMP: float = 273.15  # 0 C in Kelvin [K]
LV0: float = 2.501e6  # Latent heat of vaporization at 0 C [J kg^-1]
LS0: float = 2.83e6  # Latent heat of sublimation at 0 C [J kg^-1]
KZL_DEFAULT: float = 0.01  # Minimum Kz over non-urban surface [m^2 s^-1]
KZU_DEFAULT: float = 1.0  # Minimum Kz over 100% urban surface within PBL [m^2 s^-1]
KZ_MAX: float = 1000.0  # Upper cap on Kz [m^2 s^-1]
CONVCT_EPS: float = 1.0e-8  # Virtual potential temp inversion threshold [K]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["kz", "pbl", "hol", "moli", "wstar", "lcbl", "convct", "thetav"],
    meta_fields=[],
)
@dataclass(frozen=True)
class EddyMet:
    """Derived vertical turbulence and PBL parameters for ``Met3D``.

    Attributes:
        kz: Vertical eddy diffusivity at layer-top interfaces, shape ``(nz, ny, nx)``
            ``[m^2 s^-1]``, with ``kz[-1] = 0.0``.
        pbl: Planetary boundary layer height, shape ``(ny, nx)`` ``[m]``.
        hol: Stability parameter ``PBL / MOL``, shape ``(ny, nx)`` ``[dimensionless]``.
        moli: Inverse Monin-Obukhov length ``1 / MOL``, shape ``(ny, nx)`` ``[m^-1]``.
        wstar: Convective velocity scale, shape ``(ny, nx)`` ``[m s^-1]``.
        lcbl: 1-based PBL top layer index (``1 <= lcbl < nz``), shape ``(ny, nx)`` ``[int32]``.
        convct: ACM2 convective mixing flag, shape ``(ny, nx)`` ``[bool]``.
        thetav: Virtual potential temperature, shape ``(nz, ny, nx)`` ``[K]``.
    """

    kz: jax.Array
    pbl: jax.Array
    hol: jax.Array
    moli: jax.Array
    wstar: jax.Array
    lcbl: jax.Array
    convct: jax.Array
    thetav: jax.Array


def compute_thetav(
    ta: jax.Array,
    pres_pa: jax.Array,
    qv: jax.Array,
) -> jax.Array:
    """Compute virtual potential temperature matching ``ASX_DATA_MOD.F``.

    Args:
        ta: Air temperature, shape ``(...)`` ``[K]``.
        pres_pa: Air pressure, shape ``(...)`` ``[Pa]``.
        qv: Water vapor mass mixing ratio, shape ``(...)`` ``[kg kg^-1]``.

    Returns:
        Virtual potential temperature ``thetav``, shape ``(...)`` ``[K]``.
    """
    ta_arr = jnp.asarray(ta, dtype=jnp.float64)
    p_arr = jnp.asarray(pres_pa, dtype=jnp.float64)
    qv_arr = jnp.asarray(qv, dtype=jnp.float64)
    tv = ta_arr * (1.0 + 0.608 * qv_arr)
    return tv * (P0_PA / p_arr) ** 0.286


def compute_kzmin(
    zf: jax.Array,
    pbl: jax.Array,
    purb: jax.Array | None = None,
    *,
    minkz: bool = True,
    kzl: float = KZL_DEFAULT,
    kzu: float = KZU_DEFAULT,
) -> jax.Array:
    """Compute minimum vertical eddy diffusivity ``KZMIN`` matching ``ASX_DATA_MOD.F``.

    Args:
        zf: Full-level heights above ground, shape ``(nz, ny, nx)`` ``[m]``.
        pbl: Planetary boundary layer height, shape ``(ny, nx)`` ``[m]``.
        purb: Optional percent urban fraction in ``[0, 100]``, shape ``(ny, nx)`` ``[%]``.
            Defaults to zeros if omitted.
        minkz: If ``True`` (CMAQ default), scale ``kzmin`` between ``kzl`` and ``kzu``
            inside the PBL using ``purb``. If ``False``, return uniform ``kzl``.
        kzl: Background minimum Kz ``[m^2 s^-1]`` (default ``0.01``).
        kzu: Maximum urban minimum Kz ``[m^2 s^-1]`` (default ``1.0``).

    Returns:
        ``kzmin`` of shape ``(nz, ny, nx)`` ``[m^2 s^-1]``.
    """
    zf_arr = jnp.asarray(zf, dtype=jnp.float64)
    pbl_arr = jnp.asarray(pbl, dtype=jnp.float64)
    base = jnp.full_like(zf_arr, kzl, dtype=jnp.float64)
    if not minkz or purb is None:
        return base
    purb_arr = jnp.asarray(purb, dtype=jnp.float64)
    urban_kz = kzl + (kzu - kzl) * 0.01 * purb_arr
    return jnp.where(zf_arr <= pbl_arr[None, :, :], urban_kz[None, :, :], base)


def compute_pbl_params(
    ta: jax.Array,
    pres_pa: jax.Array,
    qv: jax.Array,
    dens: jax.Array,
    zf: jax.Array,
    pbl: jax.Array,
    ustar: jax.Array,
    hfx: jax.Array,
    lh: jax.Array,
    *,
    moli_override: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(thetav, moli, hol, wstar, lcbl, convct)`` matching ``ASX_DATA_MOD.F``.

    Args:
        ta: 3D air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres_pa: 3D air pressure, shape ``(nz, ny, nx)`` ``[Pa]``.
        qv: 3D water vapor mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        dens: 3D (or layer-0 2D) air mass density, shape ``(nz, ny, nx)`` or ``(ny, nx)``
            ``[kg m^-3]``.
        zf: Full-level heights above ground, shape ``(nz, ny, nx)`` ``[m]``.
        pbl: Planetary boundary layer height, shape ``(ny, nx)`` ``[m]``.
        ustar: Surface friction velocity, shape ``(ny, nx)`` ``[m s^-1]``.
        hfx: Surface sensible heat flux, shape ``(ny, nx)`` ``[W m^-2]``.
        lh: Surface latent heat flux, shape ``(ny, nx)`` ``[W m^-2]``.
        moli_override: Optional precomputed inverse Monin-Obukhov length ``1 / MOL``
            from MCIP, shape ``(ny, nx)`` ``[m^-1]``. When omitted, ``MOL`` is
            recomputed from ``(hfx, lh, ustar, dens, ta, qv)`` exactly as in
            ``ASX_DATA_MOD.F`` lines 1105-1135.

    Returns:
        Tuple ``(thetav, moli, hol, wstar, lcbl, convct)``.
    """
    ta_arr = jnp.asarray(ta, dtype=jnp.float64)
    p_arr = jnp.asarray(pres_pa, dtype=jnp.float64)
    qv_arr = jnp.asarray(qv, dtype=jnp.float64)
    zf_arr = jnp.asarray(zf, dtype=jnp.float64)
    pbl_arr = jnp.asarray(pbl, dtype=jnp.float64)
    ustar_arr = jnp.asarray(ustar, dtype=jnp.float64)
    hfx_arr = jnp.asarray(hfx, dtype=jnp.float64)
    lh_arr = jnp.asarray(lh, dtype=jnp.float64)
    dens_arr = jnp.asarray(dens, dtype=jnp.float64)
    dens1 = dens_arr[0] if dens_arr.ndim == 3 else dens_arr

    nz = zf_arr.shape[0]
    thetav = compute_thetav(ta_arr, p_arr, qv_arr)

    if moli_override is not None:
        moli = jnp.asarray(moli_override, dtype=jnp.float64)
    else:
        ta1 = ta_arr[0]
        qv1 = qv_arr[0]
        tv1 = thetav[0]
        cpair = CPD * (1.0 + 0.84 * qv1)
        tmpfx = hfx_arr / (cpair * dens1)
        tmpvtcon = 1.0 + 0.608 * qv1
        ustar_safe = jnp.maximum(ustar_arr, 1.0e-6)
        tst = -tmpfx / ustar_safe
        lv = jnp.where(
            ta1 > STDTEMP,
            LV0 - (0.00237 * (ta1 - STDTEMP)) * 1.0e6,
            LS0,
        )
        qst = -(lh_arr / lv) / (ustar_safe * dens1)
        tstv_raw = tst * tmpvtcon + tv1 * 0.608 * qst
        sign_tstv = jnp.where(tstv_raw >= 0.0, 1.0, -1.0)
        tstv = jnp.where(jnp.abs(tstv_raw) < 1.0e-6, sign_tstv * 1.0e-6, tstv_raw)
        mol = tv1 * (ustar_safe ** 2) / (KARMAN * GRAV * tstv)
        moli = 1.0 / mol

    hol = pbl_arr * moli

    # Convective velocity scale WSTAR = ustar * (pbl * (-moli) / karman)**(1/3)
    # Double-where guards both pbl <= 0 and moli >= 0 so d(x**(1/3))/dx never hits inf/NaN.
    wstar_active = (moli < 0.0) & (pbl_arr > 0.0)
    pbl_safe = jnp.where(wstar_active, pbl_arr, 1.0)
    neg_moli_safe = jnp.where(wstar_active, -moli, 1.0)
    wstar = jnp.where(
        wstar_active,
        ustar_arr * (pbl_safe * neg_moli_safe / KARMAN) ** (1.0 / 3.0),
        0.0,
    )

    # 1-based LPBL: first layer L (1..nz) where PBL < ZF[L-1].
    # Clamped to [1, nz - 1] to satisfy vdiff_step's 1 <= lcbl < nz contract.
    above_pbl = pbl_arr[None, :, :] < zf_arr
    any_above = jnp.any(above_pbl, axis=0)
    first_idx_0 = jnp.argmax(above_pbl, axis=0)  # 0-based
    lcbl_raw = jnp.where(any_above, first_idx_0 + 1, nz - 1)
    lcbl = jnp.clip(lcbl_raw, 1, max(nz - 1, 1)).astype(jnp.int32)

    # ASX_DATA_MOD.F lines 1171-1174
    if nz >= 2:
        convct = (
            ((thetav[0] - thetav[1]) > CONVCT_EPS)
            & (hol < -0.02)
            & (lcbl > 3)
        )
    else:
        convct = jnp.zeros(pbl_arr.shape, dtype=jnp.bool_)

    return thetav, moli, hol, wstar, lcbl, convct


def compute_eddyx(
    u: jax.Array,
    v: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    thetav: jax.Array,
    ta: jax.Array,
    qv: jax.Array,
    pbl: jax.Array,
    ustar: jax.Array,
    moli: jax.Array,
    *,
    qc: jax.Array | None = None,
    kzmin: jax.Array | None = None,
    purb: jax.Array | None = None,
    cstaguv: bool = True,
) -> jax.Array:
    """Compute 3D vertical eddy diffusivity ``Kz`` matching CMAQ v6.0 ``eddyx.F``.

    Args:
        u: Horizontal x-wind ``[m s^-1]``:
            - If ``cstaguv=True`` (default, MCIP ``UWINDC``): shape ``(nz, ny, nx + 1)``.
            - If ``cstaguv=False`` (B-stagger ``UWIND``): shape ``(nz, ny + 1, nx + 1)``.
        v: Horizontal y-wind ``[m s^-1]``:
            - If ``cstaguv=True`` (default, MCIP ``VWINDC``): shape ``(nz, ny + 1, nx)``.
            - If ``cstaguv=False`` (B-stagger ``VWIND``): shape ``(nz, ny + 1, nx + 1)``.
        zf: Full-level heights above ground, shape ``(nz, ny, nx)`` ``[m]``.
        zh: Half-level heights above ground, shape ``(nz, ny, nx)`` ``[m]``.
        thetav: Virtual potential temperature, shape ``(nz, ny, nx)`` ``[K]``.
        ta: Air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        qv: Water vapor mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        pbl: Planetary boundary layer height, shape ``(ny, nx)`` ``[m]``.
        ustar: Surface friction velocity, shape ``(ny, nx)`` ``[m s^-1]``.
        moli: Inverse Monin-Obukhov length ``1 / MOL``, shape ``(ny, nx)`` ``[m^-1]``.
        qc: Optional cloud water mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
            When omitted, dry Richardson number is used (no moist HIRPBL adjustment).
        kzmin: Optional precomputed ``KZMIN``, shape ``(nz, ny, nx)`` ``[m^2 s^-1]``.
            When omitted, computed via ``compute_kzmin(zf, pbl, purb=purb)``.
        purb: Optional percent urban fraction ``[0, 100]``, shape ``(ny, nx)`` ``[%]``
            (used only if ``kzmin is None``).
        cstaguv: If ``True`` (default), use Arakawa-C staggered wind shear; otherwise
            use B-staggered wind shear.

    Returns:
        Vertical eddy diffusivity ``kz`` at layer-top interfaces, shape ``(nz, ny, nx)``
        ``[m^2 s^-1]``, with ``kz[-1] == 0.0``.
    """
    u_arr = jnp.asarray(u, dtype=jnp.float64)
    v_arr = jnp.asarray(v, dtype=jnp.float64)
    zf_arr = jnp.asarray(zf, dtype=jnp.float64)
    zh_arr = jnp.asarray(zh, dtype=jnp.float64)
    tv_arr = jnp.asarray(thetav, dtype=jnp.float64)
    ta_arr = jnp.asarray(ta, dtype=jnp.float64)
    qv_arr = jnp.asarray(qv, dtype=jnp.float64)
    pbl_arr = jnp.asarray(pbl, dtype=jnp.float64)
    ustar_arr = jnp.asarray(ustar, dtype=jnp.float64)
    moli_arr = jnp.asarray(moli, dtype=jnp.float64)

    nz, ny, nx = zf_arr.shape
    if nz < 2:
        return jnp.zeros((nz, ny, nx), dtype=jnp.float64)

    if kzmin is None:
        kzm_full = compute_kzmin(zf_arr, pbl_arr, purb=purb)
    else:
        kzm_full = jnp.asarray(kzmin, dtype=jnp.float64)

    # Active interfaces: L = 0 .. nz - 2 (Fortran L = 1 .. NLAYS - 1)
    zfl = zf_arr[:-1]
    kzm = kzm_full[:-1]
    hpbl = jnp.maximum(pbl_arr, 20.0)[None, :, :]
    moli_3d = moli_arr[None, :, :]
    ustar_3d = ustar_arr[None, :, :]

    # 1. Holtslag & Boville (1993) non-local PBL Kz profile (EDYZ)
    zol = zfl * moli_3d
    in_pbl = zfl < hpbl
    zsol = 0.1 * hpbl * moli_3d
    zol_eff = jnp.where(zfl < 0.1 * hpbl, zol, zsol)
    # Guard argument of sqrt strictly positive in inactive branches for AD safety
    unstable_arg = jnp.where(zol < 0.0, jnp.maximum(1.0 - GAMAH * zol_eff, 1.0e-12), 1.0)
    phih_unstable = 1.0 / jnp.sqrt(unstable_arg)
    phih_stable = jnp.where(zol < 1.0, 1.0 + BETAH * zol, BETAH + zol)
    phih = jnp.where(zol < 0.0, phih_unstable, phih_stable)

    wt = ustar_3d / phih
    zfunc_lin = 1.0 - zfl / hpbl
    zfunc = zfl * zfunc_lin * zfunc_lin
    edyz = jnp.where(in_pbl, jnp.maximum(KARMAN * wt * zfunc, kzm), 0.0)

    # 2. Local wind shear WW2 and WS2
    if cstaguv:
        du = (u_arr[1:, :, 1:] - u_arr[:-1, :, 1:]) + (u_arr[1:, :, :-1] - u_arr[:-1, :, :-1])
        dv = (v_arr[1:, 1:, :] - v_arr[:-1, 1:, :]) + (v_arr[1:, :-1, :] - v_arr[:-1, :-1, :])
        ww2 = 0.25 * (du * du + dv * dv)
    else:
        du = (
            (u_arr[1:, :-1, :-1] - u_arr[:-1, :-1, :-1])
            + (u_arr[1:, :-1, 1:] - u_arr[:-1, :-1, 1:])
            + (u_arr[1:, 1:, :-1] - u_arr[:-1, 1:, :-1])
            + (u_arr[1:, 1:, 1:] - u_arr[:-1, 1:, 1:])
        )
        dv = (
            (v_arr[1:, :-1, :-1] - v_arr[:-1, :-1, :-1])
            + (v_arr[1:, :-1, 1:] - v_arr[:-1, :-1, 1:])
            + (v_arr[1:, 1:, :-1] - v_arr[:-1, 1:, :-1])
            + (v_arr[1:, 1:, 1:] - v_arr[:-1, 1:, 1:])
        )
        ww2 = (1.0 / 16.0) * (du * du + dv * dv)

    dzl = zh_arr[1:] - zh_arr[:-1]
    ws2 = ww2 / (dzl * dzl) + 1.0e-9

    # Bulk Richardson number
    rib = (
        2.0
        * GRAV
        * (tv_arr[1:] - tv_arr[:-1])
        / (dzl * ws2 * (tv_arr[1:] + tv_arr[:-1]))
    )

    # Moist HIRPBL adjustment when cloud liquid water > 0.01 g/kg
    if qc is not None:
        qc_arr = jnp.asarray(qc, dtype=jnp.float64)
        moist = (qc_arr[:-1] > 0.01e-3) | (qc_arr[1:] > 0.01e-3)
        qmean = 0.5 * (qv_arr[:-1] + qv_arr[1:])
        tmean = 0.5 * (ta_arr[:-1] + ta_arr[1:])
        xlv = (2.501 - 0.00237 * (tmean - STDTEMP)) * 1.0e6
        alph = xlv * qmean / (RDGAS * tmean)
        cpair = CPAIR_EDDY_BASE * (1.0 + 0.84 * qv_arr[:-1])
        chi = xlv * xlv * qmean / (cpair * RWVAP * tmean * tmean)
        rib_moist = (1.0 + alph) * (
            rib - (GRAV * GRAV / (ws2 * tmean * cpair)) * ((chi - alph) / (1.0 + chi))
        )
        rib = jnp.where(moist, rib_moist, rib)

    # Asymptotic mixing length squared
    zk = KARMAN * zfl
    sql = zk * RLAM / (RLAM + zk)
    sql = sql * sql

    # Pleim5 stability function
    rib_pos = rib >= 0.0
    rib_s = jnp.where(rib_pos, rib, 0.0)
    fh = 0.0012 + 1.0 / (1.0 + rib_s * (10.0 + rib_s * (50.0 + 5000.0 * rib_s * rib_s)))
    eddv_stable = kzm + jnp.sqrt(ws2) * fh * sql

    rib_u = jnp.where(rib_pos, 0.0, rib)
    eddv_unstable = kzm + jnp.sqrt(ws2 * (1.0 - 25.0 * rib_u)) * sql

    eddv = jnp.where(rib_pos, eddv_stable, eddv_unstable)
    eddv = jnp.where(in_pbl & (edyz > eddv), edyz, eddv)
    eddv = jnp.minimum(KZ_MAX, eddv)

    top_zero = jnp.zeros((1, ny, nx), dtype=jnp.float64)
    return jnp.concatenate([eddv, top_zero], axis=0)


def compute_vdiff_met_from_mcip(
    u: jax.Array,
    v: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    ta: jax.Array,
    pres_pa: jax.Array,
    qv: jax.Array,
    dens: jax.Array,
    pbl: jax.Array,
    ustar: jax.Array,
    hfx: jax.Array,
    lh: jax.Array,
    *,
    qc: jax.Array | None = None,
    purb: jax.Array | None = None,
    moli_override: jax.Array | None = None,
    minkz: bool = True,
    cstaguv: bool = True,
) -> EddyMet:
    """Compute all ACM2 vertical-diffusion turbulence fields directly from MCIP inputs.

    Convenience wrapper combining ``compute_pbl_params``, ``compute_kzmin``, and
    ``compute_eddyx`` into an ``EddyMet`` PyTree whose fields plug directly into
    ``Met3D`` (``kz``, ``pbl``, ``hol``, ``convct``, ``lcbl``).

    Args:
        u: Horizontal x-wind ``[m s^-1]``: shape ``(nz, ny, nx + 1)`` if
            ``cstaguv=True`` or ``(nz, ny + 1, nx + 1)`` if ``cstaguv=False``.
        v: Horizontal y-wind ``[m s^-1]``: shape ``(nz, ny + 1, nx)`` if
            ``cstaguv=True`` or ``(nz, ny + 1, nx + 1)`` if ``cstaguv=False``.
        zf: Full-level heights above ground, shape ``(nz, ny, nx)`` ``[m]``.
        zh: Half-level heights above ground, shape ``(nz, ny, nx)`` ``[m]``.
        ta: Air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres_pa: Air pressure, shape ``(nz, ny, nx)`` ``[Pa]``.
        qv: Water vapor mass mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        dens: Air mass density, shape ``(nz, ny, nx)`` or ``(ny, nx)`` ``[kg m^-3]``.
        pbl: Planetary boundary layer height, shape ``(ny, nx)`` ``[m]``.
        ustar: Surface friction velocity, shape ``(ny, nx)`` ``[m s^-1]``.
        hfx: Surface sensible heat flux, shape ``(ny, nx)`` ``[W m^-2]``.
        lh: Surface latent heat flux, shape ``(ny, nx)`` ``[W m^-2]``.
        qc: Optional cloud liquid water mixing ratio, shape ``(nz, ny, nx)``
            ``[kg kg^-1]``.
        purb: Optional percent urban fraction in ``[0, 100]``, shape ``(ny, nx)`` ``[%]``.
        moli_override: Optional precomputed inverse Monin-Obukhov length ``1 / MOL``,
            shape ``(ny, nx)`` ``[m^-1]``.
        minkz: If ``True``, scale ``kzmin`` inside PBL using ``purb``.
        cstaguv: If ``True``, use Arakawa-C staggered wind shear; else B-stagger.

    Returns:
        ``EddyMet`` PyTree with ``kz``/``thetav: (nz, ny, nx)`` and
        ``pbl``/``hol``/``moli``/``wstar``/``lcbl``/``convct: (ny, nx)``.
    """
    thetav, moli, hol, wstar, lcbl, convct = compute_pbl_params(
        ta=ta,
        pres_pa=pres_pa,
        qv=qv,
        dens=dens,
        zf=zf,
        pbl=pbl,
        ustar=ustar,
        hfx=hfx,
        lh=lh,
        moli_override=moli_override,
    )
    kzmin = compute_kzmin(zf, pbl, purb=purb, minkz=minkz)
    kz = compute_eddyx(
        u=u,
        v=v,
        zf=zf,
        zh=zh,
        thetav=thetav,
        ta=ta,
        qv=qv,
        pbl=pbl,
        ustar=ustar,
        moli=moli,
        qc=qc,
        kzmin=kzmin,
        cstaguv=cstaguv,
    )
    return EddyMet(
        kz=kz,
        pbl=jnp.asarray(pbl, dtype=jnp.float64),
        hol=hol,
        moli=moli,
        wstar=wstar,
        lcbl=lcbl,
        convct=convct,
        thetav=thetav,
    )
