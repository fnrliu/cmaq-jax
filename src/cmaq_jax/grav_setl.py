"""CMAQ v6.0 online aerosol gravitational settling (`CTM_GRAV_SETL`).

Faithful `float64`, `jax.jit`-able, `jax.vmap`-able, and 1st/2nd-order
AD-differentiable port of:
- ``external/CMAQ/CCTM/src/vdiff/acm2/aero_sedv.F`` (``AERO_SEDV`` / ``GET_SEDV``)
- ``external/CMAQ/CCTM/src/vdiff/acm2/sedimentation.F`` (``SEDI``)

Physics & CMAQ v6.0 Conventions:
- Accumulation (`m=1`) and Coarse (`m=2`) aerosol modes settle vertically under
  Stokes + Cunningham slip-corrected lognormal moment-weighted velocities
  (`VNUMACC`, `VNUMCOR`, `VSRFACC`, `VSRFCOR`, `VMASSJ`, `VMASSC`); Aitken
  mode (`m=0`) settling velocity is identically zero (`aero_sedv.F`).
- Wet modal size parameters `(dg, lnsg, pdens)` are diagnosed live at every
  layer and substep via ``getpar(table, aero, wet=True, fixed_sg=False)``.
- First-order upstream sedimentation with CMAQ CFL safety factor `alpha = 1.1`
  runs in pure-JAX ``jax.lax.scan`` (zero ``equinox`` dependency) so 1st- and
  2nd-order forward and reverse AD work natively.
- Layer `0` receives incoming flux from layer `1` with zero bottom sink (dry
  deposition handles surface removal in ``VDIFF``), and layer `nz - 1` has zero
  top source, so column-integrated aerosol mass, number, and surface area
  ``sum_k dz[k] * x[k]`` are conserved to machine precision.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from .aero_data import AeroState, AeroTable
from .getpar import getpar
from cmaq_jax.profiling import op_scope

# Exact CMAQ v6.0 aero_sedv.F / sedimentation.F / const_mod.f90 constants
_STDATMPA: float = 101325.0  # Standard atmospheric pressure [Pa]
_GRAV: float = 9.80622  # Gravitational acceleration [m s^-2]
_T0: float = 288.15  # Standard surface temperature [K]
_XLM_COEF: float = 6.6328e-8  # Mean free path reference at (T0, STDATMPA) [m]
_BHAT: float = 2.492  # 2 * Cunningham slip correction constant (1.246) [-]
_CFL_ALPHA: float = 1.1  # sedimentation.F CFL safety multiplier [-]


def compute_aero_sedv_moments(
    dg: jax.Array,
    lnsg: jax.Array,
    pdens: jax.Array,
    temp: jax.Array,
    pres_pa: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute modal gravitational settling velocities from wet modal parameters.

    Exact port of CMAQ v6.0 ``aero_sedv.F`` (``GET_SEDV``, lines 244-386).

    Args:
        dg: Wet geometric mean diameters, shape ``(..., 3)`` ``[m]``.
        lnsg: Log of wet geometric standard deviations, shape ``(..., 3)`` ``[-]``.
        pdens: Average wet particle densities, shape ``(..., 3)`` ``[kg m^-3]``.
        temp: Air temperature, shape ``(...,)`` ``[K]``.
        pres_pa: Air pressure, shape ``(...,)`` ``[Pa]``.

    Returns:
        Tuple ``(vsed_num, vsed_srf, vsed_mass)``, each shape ``(..., 3)``
        ``[m s^-1]`` with Aitken mode ``[..., 0] == 0.0``.
    """
    t_in = jnp.asarray(temp)
    dtype = t_in.dtype if jnp.issubdtype(t_in.dtype, jnp.floating) else jnp.float64
    t = t_in.astype(dtype)
    p_pa = jnp.asarray(pres_pa, dtype=dtype)
    dg_arr = jnp.asarray(dg, dtype=dtype)
    lnsg_arr = jnp.asarray(lnsg, dtype=dtype)
    pdens_arr = jnp.asarray(pdens, dtype=dtype)

    # Double-where guards for smooth 1st/2nd-order AD on degenerate inputs
    t_pos = t > 1.0
    t_safe = jnp.where(t_pos, t, 288.15)
    p_pos = p_pa > 1.0
    p_safe = jnp.where(p_pos, p_pa, _STDATMPA)

    # Atmospheric mean free path [m] & dynamic viscosity [kg m^-1 s^-1]
    xlm = _XLM_COEF * _STDATMPA * t_safe / (_T0 * p_safe)
    amu = 1.458e-6 * t_safe * jnp.sqrt(t_safe) / (t_safe + 110.4)

    bxlm = (_BHAT * xlm)[..., None]  # (..., 1)
    dg_pos = dg_arr > 1.0e-12
    dg_safe = jnp.where(dg_pos, dg_arr, 1.0e-7)
    bkn = jnp.where(dg_pos, bxlm / dg_safe, 0.0)  # (..., 3)

    l2sg = lnsg_arr * lnsg_arr
    es01 = jnp.exp(0.5 * l2sg)
    es02 = es01 * es01
    es04 = es02 * es02
    es05 = es04 * es01
    es07 = es05 * es02
    es12 = es07 * es05
    es16 = es12 * es04

    dconst2 = (_GRAV / (18.0 * amu))[..., None]
    dconst3 = dconst2 * pdens_arr * dg_arr * dg_arr

    v0 = dconst3 * (es04 + bkn * es01)
    v2 = dconst3 * (es12 + bkn * es05)
    v3 = dconst3 * (es16 + bkn * es07)

    # Aitken mode (index 0) does not undergo gravitational settling in CMAQ
    mode_mask = jnp.array([0.0, 1.0, 1.0], dtype=dtype)
    return v0 * mode_mask, v2 * mode_mask, v3 * mode_mask


def compute_aero_sedv(
    table: AeroTable,
    aero: AeroState,
    temp: jax.Array,
    pres: jax.Array,
    *,
    pres_in_atm: bool = True,
    minchk: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute live wet modal gravitational settling velocities from ``AeroState``.

    Calls ``getpar(table, aero, wet=True, fixed_sg=False, minchk=minchk)``
    followed by :func:`compute_aero_sedv_moments` (matching CMAQ ``aero_sedv.F``).

    Args:
        table: Static :class:`AeroTable`.
        aero: Live aerosol state with arbitrary leading shape ``(...,)``:
            ``mass: (..., n_aerospc, 3) [ug m^-3]``,
            ``num: (..., 3) [# m^-3]``,
            ``srf: (..., 3) [m^2 m^-3]``.
        temp: Air temperature, shape ``(...,)`` ``[K]``.
        pres: Air pressure, shape ``(...,)``, in ``[atm]`` (``pres_in_atm=True``)
            or ``[Pa]`` (``pres_in_atm=False``).
        pres_in_atm: Convert ``pres`` from ``[atm]`` to ``[Pa]`` if ``True``.
        minchk: Enforce CMAQ minimum concentration floors in ``getpar``.

    Returns:
        Tuple ``(vsed_num, vsed_srf, vsed_mass)``, each shape ``(..., 3)``
        ``[m s^-1]`` with Aitken mode ``[..., 0] == 0.0``.
    """
    m_in = jnp.asarray(aero.mass)
    dtype = m_in.dtype if jnp.issubdtype(m_in.dtype, jnp.floating) else jnp.float64
    p_pa = (
        jnp.asarray(pres, dtype=dtype) * _STDATMPA
        if pres_in_atm
        else jnp.asarray(pres, dtype=dtype)
    )
    params = getpar(table, aero, wet=True, fixed_sg=False, minchk=minchk)
    return compute_aero_sedv_moments(
        dg=jnp.asarray(params.dg, dtype=dtype),
        lnsg=jnp.asarray(params.lnsg, dtype=dtype),
        pdens=jnp.asarray(params.dens, dtype=dtype),
        temp=jnp.asarray(temp, dtype=dtype),
        pres_pa=p_pa,
    )


def _apply_sedi_flux_1step(
    x: jax.Array,
    vsed: jax.Array,
    dts: jax.Array,
    dz: jax.Array,
) -> jax.Array:
    """Apply one explicit first-order upstream sedimentation step along axis 0.

    Layer 0 receives downward flux from layer 1 only (no bottom sink);
    layer ``nz - 1`` loses downward flux only (no top source).

    Args:
        x: Aerosol field, shape ``(nz, ny, nx, 3)`` or ``(nz, ny, nx, n_aerospc, 3)``.
        vsed: Settling velocity, shape ``(nz, ny, nx, 3)`` ``[m s^-1]``.
        dts: Per-column substep duration, shape ``(ny, nx)`` ``[s]``.
        dz: Layer geometric thicknesses, shape ``(nz, ny, nx)`` ``[m]``.

    Returns:
        Updated field with identical shape to ``x``.
    """
    nz = x.shape[0]
    if nz <= 1:
        return x

    if x.ndim == 5:
        v_b = vsed[:, :, :, None, :]
        dts_b = dts[None, :, :, None, None]
        dz_b = dz[:, :, :, None, None]
    else:
        v_b = vsed
        dts_b = dts[None, :, :, None]
        dz_b = dz[:, :, :, None]

    # Downward flux leaving layer k (only layers 1..nz-1 lose downward; layer 0 has zero bottom sink)
    flux = dts_b * v_b * x
    zero_bot = jnp.zeros_like(flux[:1])
    zero_top = jnp.zeros_like(flux[:1])

    flux_in = jnp.concatenate([flux[1:], zero_top], axis=0)  # incoming from k+1
    flux_out = jnp.concatenate([zero_bot, flux[1:]], axis=0)  # outgoing from k (0 at k=0)
    return x + (flux_in - flux_out) / dz_b


@op_scope("grav_setl")
def grav_setl_3d_step(
    table: AeroTable,
    aero: AeroState,
    temp: jax.Array,
    pres: jax.Array,
    zf: jax.Array,
    dt_sec: float | jax.Array,
    *,
    pres_in_atm: bool = True,
    max_substeps: int = 11,
    n_substeps: int | None = None,
    minchk: bool = True,
) -> AeroState:
    """Advance 3D aerosol gravitational settling by ``dt_sec`` (CMAQ ``sedimentation.F``).

    Uses pure-JAX ``jax.lax.scan`` (zero ``equinox`` dependency) so 1st- and
    2nd-order forward and reverse AD (``jax.grad``, ``jax.jvp(jax.grad)``) work
    natively.

    Args:
        table: Static :class:`AeroTable`.
        aero: 3D aerosol state:
            - ``mass``: ``(nz, ny, nx, n_aerospc, 3)`` ``[ug m^-3]``
            - ``num``:  ``(nz, ny, nx, 3)`` ``[# m^-3]``
            - ``srf``:  ``(nz, ny, nx, 3)`` ``[m^2 m^-3]``
        temp: 3D air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres: 3D air pressure, shape ``(nz, ny, nx)``, in ``[atm]`` when
            ``pres_in_atm=True`` or ``[Pa]`` when ``pres_in_atm=False``.
        zf: 3D layer-top heights above ground (bottom-up), shape ``(nz, ny, nx)``
            ``[m]``. Layer thicknesses are ``dz[0] = zf[0]``,
            ``dz[k] = zf[k] - zf[k - 1]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.
        pres_in_atm: Convert ``pres`` from ``[atm]`` to ``[Pa]`` if ``True``.
        max_substeps: Static upper bound for adaptive CFL subcycling when
            ``n_substeps is None`` (default ``11``, matching CMAQ
            ``sedimentation.F:293`` ``iter = 0; do while (adts < dtsec .and. iter <= 10)``).
        n_substeps: Optional static substep count for fixed uniform
            ``dts = dt_sec / n_substeps`` (guarantees smooth jump-free 1st/2nd AD
            even across CFL regime transitions).
        minchk: Enforce CMAQ minimum concentration floors in ``getpar``.

    Returns:
        Updated 3D :class:`AeroState` with exact column-integrated mass/number/srf
        conservation and zero settling on Aitken mode (`m=0`) and absent slots.
    """
    m_in = jnp.asarray(aero.mass)
    dtype = m_in.dtype if jnp.issubdtype(m_in.dtype, jnp.floating) else jnp.float64
    mass0 = m_in.astype(dtype)
    num0 = jnp.asarray(aero.num, dtype=dtype)
    srf0 = jnp.asarray(aero.srf, dtype=dtype)
    nz, ny, nx = mass0.shape[:3]
    if nz <= 1:
        return AeroState(mass=mass0, num=num0, srf=srf0)

    t_arr = jnp.asarray(temp, dtype=dtype)
    p_pa = (
        jnp.asarray(pres, dtype=dtype) * _STDATMPA
        if pres_in_atm
        else jnp.asarray(pres, dtype=dtype)
    )
    zf_arr = jnp.asarray(zf, dtype=dtype)
    dz = jnp.concatenate([zf_arr[:1], zf_arr[1:] - zf_arr[:-1]], axis=0)
    dz_safe = jnp.maximum(dz, 1.0e-6)
    rdl = _CFL_ALPHA / dz_safe  # (nz, ny, nx) [m^-1]

    dt_arr = jnp.asarray(dt_sec, dtype=dtype)
    dt_pos = dt_arr > 0.0
    inv_dt = jnp.where(dt_pos, 1.0 / jnp.where(dt_pos, dt_arr, 1.0), 1.0)

    present_mask = jnp.asarray(table.mode_present, dtype=dtype)[None, None, None, :, :]
    n_iter = int(n_substeps) if n_substeps is not None else int(max_substeps)

    # Scan over independent y-rows with per-row and per-substep checkpointing so
    # reverse-mode AD never retains all (n_iter, nz, ny, nx, n_aerospc, 3) intermediates.
    @partial(jax.checkpoint, prevent_cse=False)
    def _scan_row(
        _carry: None,
        row_in: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[None, tuple[jax.Array, jax.Array, jax.Array]]:
        m_r, n_r, s_r, t_r, p_r, dz_r, rdl_r = row_in
        m_3d = m_r[:, None, :, :, :]
        n_3d = n_r[:, None, :, :]
        s_3d = s_r[:, None, :, :]
        t_3d = t_r[:, None, :]
        p_3d = p_r[:, None, :]
        dz_3d = dz_r[:, None, :]
        rdl_3d = rdl_r[:, None, :]

        @partial(jax.checkpoint, prevent_cse=False)
        def _step_body(
            carry: tuple[AeroState, jax.Array],
            _: None,
        ) -> tuple[tuple[AeroState, jax.Array], None]:
            ae_cur, adts = carry
            vsed_num, vsed_srf, vsed_mass = compute_aero_sedv(
                table,
                ae_cur,
                t_3d,
                p_3d,
                pres_in_atm=False,
                minchk=minchk,
            )
            if n_substeps is not None:
                dts = jnp.full((1, nx), dt_arr / float(n_substeps), dtype=dtype)
                adts_next = adts + dts
            else:
                dt_rem = jnp.maximum(dt_arr - adts, 0.0)
                active = dt_pos & (dt_rem > 0.0)
                v_max = jnp.maximum(jnp.maximum(vsed_num, vsed_srf), vsed_mass)
                # Match sedimentation.F:310-315: rdts = max(1/dtsec, max_{l,v} rdl(l)*vsed(v,l))
                fs_max = jnp.max(rdl_3d[..., None] * v_max, axis=(0, -1))  # (1, nx)
                rdts = jnp.maximum(inv_dt, fs_max)
                dts_cand = 1.0 / rdts
                dts = jnp.where(active, jnp.minimum(dts_cand, dt_rem), 0.0)
                adts_next = jnp.where(active, adts + dts, adts)

            mass_next = _apply_sedi_flux_1step(ae_cur.mass, vsed_mass, dts, dz_3d) * present_mask
            num_next = _apply_sedi_flux_1step(ae_cur.num, vsed_num, dts, dz_3d)
            srf_next = _apply_sedi_flux_1step(ae_cur.srf, vsed_srf, dts, dz_3d)
            return (AeroState(mass=mass_next, num=num_next, srf=srf_next), adts_next), None

        adts0 = jnp.zeros((1, nx), dtype=dtype)
        (ae_row, _), _ = jax.lax.scan(
            _step_body,
            (AeroState(mass=m_3d, num=n_3d, srf=s_3d), adts0),
            None,
            length=n_iter,
        )
        return None, (ae_row.mass[:, 0], ae_row.num[:, 0], ae_row.srf[:, 0])

    _, (mass_rows, num_rows, srf_rows) = jax.lax.scan(
        _scan_row,
        None,
        (
            jnp.moveaxis(mass0, 1, 0),
            jnp.moveaxis(num0, 1, 0),
            jnp.moveaxis(srf0, 1, 0),
            jnp.moveaxis(t_arr, 1, 0),
            jnp.moveaxis(p_pa, 1, 0),
            jnp.moveaxis(dz_safe, 1, 0),
            jnp.moveaxis(rdl, 1, 0),
        ),
    )
    return AeroState(
        mass=jnp.moveaxis(mass_rows, 0, 1),
        num=jnp.moveaxis(num_rows, 0, 1),
        srf=jnp.moveaxis(srf_rows, 0, 1),
    )
