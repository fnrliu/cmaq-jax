"""CMAQ v6.0 ``ACM_AE7`` cloud dynamics, convective mixing, and 3D cloud driver in JAX.

Pure ``float64``, ``vmap``-able, AD-safe port of CMAQ v6.0's:
- ``external/CMAQ/CCTM/src/cloud/acm_ae7/acmcld.f`` (``ACMCLD`` convective mixing)
- ``external/CMAQ/CCTM/src/cloud/acm_ae7/rescld.F`` (``RESCLD`` resolved stratiform clouds)
- ``external/CMAQ/CCTM/src/cloud/acm_ae7/convcld_acm.F`` (``CONVCLD_ACM`` subgrid convective clouds)
- ``external/CMAQ/CCTM/src/cloud/acm_ae7/cldproc_acm.F`` (``CLDPROC`` top-level 3D driver)

3D Array Conventions & Units:
- ``conc``: ``(nz, ny, nx, n_spc)`` ``[ppmV]`` (bottom-up: layer ``0`` at surface).
- ``nr_conc``: Optional ``(nz, ny, nx, n_nr)`` ``[ppmV]``.
- ``aero``: Optional :class:`AeroState` with:
  - ``mass``: ``(nz, ny, nx, n_aerospc, 3)`` ``[ug m^-3]``
  - ``num``:  ``(nz, ny, nx, 3)`` ``[# m^-3]``
  - ``srf``:  ``(nz, ny, nx, 3)`` ``[m^2 m^-3]``
- ``cgrd`` (internal CMAQ cloud working array): ``(..., n_cgrid)``
  - Gas, NR, and aerosol chemical species: ``[mol mol_air^-1]``
  - Aerosol number: ``[# mol_air^-1]``
  - Aerosol surface area: ``[m^2 mol_air^-1]``
- Wet deposition outputs (accumulated over ``dt_sec``):
  - ``wdep``: ``(ny, nx, n_spc)`` ``[kg ha^-1]``
  - ``nr_wdep``: ``(ny, nx, n_nr)`` ``[kg ha^-1]``
  - ``aero_wdep``: :class:`AeroState` (``mass [kg ha^-1]``, ``num [# ha^-1]``, ``srf [m^2 ha^-1]``)
  - ``hp_wdep``: ``(ny, nx)`` ``[mm mol L^-1]`` (``= mol m^-2``, CMAQ ``H+`` / ``REMOVAC``)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from .aero_data import AeroState
from .aq_data import AqDataTable
from .aqchem import aq_map_step, scavwdep
from cmaq_jax.profiling import op_scope

# ---------------------------------------------------------------------------
# Exact CMAQ v6.0 const_mod.f90 / rescld.F / convcld_acm.F / cldproc_acm.F constants
# ---------------------------------------------------------------------------
AVO: float = 6.02214076e23
KBOLTZ: float = 1.380649e-23
RGASUNIV: float = AVO * KBOLTZ  # 8.31446261815324 [J mol^-1 K^-1]

MWAIR: float = 28.9628  # [g mol^-1]
MWWAT: float = 18.0153  # [g mol^-1]
STDATMPA: float = 101325.0  # [Pa]
STDTEMP: float = 273.15  # [K]
MOLVOL: float = 22.41410  # [L mol^-1]
GRAV: float = 9.80622  # [m s^-2]

RDGAS: float = 1.0e3 * RGASUNIV / MWAIR  # [J kg^-1 K^-1]
RWVAP: float = 1.0e3 * RGASUNIV / MWWAT  # [J kg^-1 K^-1]
CPD: float = 7.0 * RDGAS / 2.0  # [J kg^-1 K^-1]
LV0: float = 2.501e6  # [J kg^-1]
LF0: float = 3.34e5  # [J kg^-1]

MVOMA: float = MWWAT / MWAIR
ROVCP: float = RDGAS / CPD
LVOCP: float = LV0 / CPD
DALR: float = GRAV / CPD  # [K m^-1]

# convcld_acm.F L215-249 parameters
STORME: float = 0.3
C303: float = 19.83
C302: float = 5417.4
GPKG: float = 1.0e3
M2PHA: float = 1.0e4
M2PHA_OVER_GPKG: float = 10.0
PERT: float = 1.5  # [K]
PERQ: float = 1.5e-3  # [kg kg^-1]
RTHRESH: float = 0.1  # [mm hr^-1]
VP0PA: float = 611.2  # [Pa]
VPINV: float = 1.0 / VP0PA
TCLIFE: float = 3600.0  # [s]

# cldproc_acm.F L115-127 unit conversion factors
CNV1: float = MWAIR * 1.0e-9  # [g mol^-1 * kg ug^-1 * 1e-3]
CNV1I: float = 1.0 / CNV1
CNV2: float = MWAIR * 1.0e-3  # [kg mol^-1]
CNV2I: float = 1.0 / CNV2

# Exact Warner/Walcek bisection iteration count: (30.0 K) / 2^12 = 0.007324 K < TST = 0.01 K
_ENTRAIN_BISECT_ITERS: int = 12

# Default static batch sizes for active-cell / active-column packing in cldproc_3d_step
_DEFAULT_RES_BATCH_SIZE: int = 4096
_DEFAULT_CONV_BATCH_SIZE: int = 512


# ---------------------------------------------------------------------------
# PyTree containers
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "qc",
        "qi",
        "qr",
        "qs",
        "qg",
        "rn",
        "rc",
        "lwmask",
        "cosz",
        "metstep_hr",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class CloudMet3D:
    """Single-step 3D cloud & precipitation inputs for :func:`cldproc_3d_step`.

    Reuses ``Met3D.temp``, ``pres``, ``h2o``, ``zf``, ``zh``, ``airdens``, ``pbl``,
    and ``Grid3D.dx1`` to avoid duplicating meteorological arrays in memory or on disk.

    Attributes:
        qc: Cloud liquid water mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        qi: Cloud ice mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        qr: Rain water mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        qs: Snow mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        qg: Graupel mixing ratio, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        rn: Non-convective accumulated precipitation over ``metstep_hr``, shape
            ``(ny, nx)`` ``[cm]`` (un-interpolated end-of-hour MCIP ``RN``/``RNA``).
        rc: Convective accumulated precipitation over ``metstep_hr``, shape
            ``(ny, nx)`` ``[cm]`` (un-interpolated end-of-hour MCIP ``RC``/``RCA``).
        lwmask: Land/water mask (``1.0`` = land, ``0.0`` = water), shape
            ``(ny, nx)`` ``[1]``.
        cosz: Optional cosine of solar zenith angle, shape ``(ny, nx)`` ``[1]``.
            Defaults to ``met.phot_met.cos_sza`` if present, else ``0.0``.
        metstep_hr: Meteorology precipitation accumulation interval, shape ``()``
            ``[hr]`` (default ``1.0``).
    """

    qc: jax.Array
    qi: jax.Array
    qr: jax.Array
    qs: jax.Array
    qg: jax.Array
    rn: jax.Array
    rc: jax.Array
    lwmask: jax.Array
    cosz: jax.Array | None = None
    metstep_hr: jax.Array | float = 1.0


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "conc",
        "nr_conc",
        "aero",
        "wdep",
        "nr_wdep",
        "aero_wdep",
        "hp_wdep",
        "restrans",
        "subtrans",
        "converged",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class CloudProcResult:
    """Outputs of :func:`cldproc_3d_step` (CMAQ ``cldproc_acm.F``).

    Attributes:
        conc: Post-cloud gas mixing ratios, shape ``(nz, ny, nx, n_spc)`` ``[ppmV]``.
        nr_conc: Optional post-cloud NR gas mixing ratios, shape
            ``(nz, ny, nx, n_nr)`` ``[ppmV]``.
        aero: Optional post-cloud modal :class:`AeroState`
            (``mass [ug m^-3]``, ``num [# m^-3]``, ``srf [m^2 m^-3]``).
        wdep: Gas wet deposition increment over ``dt_sec``, shape
            ``(ny, nx, n_spc)`` ``[kg ha^-1]``.
        nr_wdep: Optional NR gas wet deposition increment over ``dt_sec``, shape
            ``(ny, nx, n_nr)`` ``[kg ha^-1]``.
        aero_wdep: Optional modal aerosol wet deposition increment :class:`AeroState`
            (``mass: (ny, nx, n_aerospc, 3) [kg ha^-1]``, ``num: (ny, nx, 3) [# ha^-1]``,
            ``srf: (ny, nx, 3) [m^2 ha^-1]``).
        hp_wdep: Hydrogen ion (``H+``) wet deposition increment ``TOT_DEP + CONV_DEP``,
            shape ``(ny, nx)`` ``[mm mol L^-1]`` (``= mol m^-2``).
        restrans: Resolved-scale cloud transmissivity, shape ``(ny, nx)`` ``[1]``.
        subtrans: Subgrid convective cloud transmissivity ``(precip, non-precip)``,
            shape ``(ny, nx, 2)`` ``[1]``.
        converged: Boolean scalar ``()`` indicating all active ``aqchem`` cells
            reached ``timew >= taucld`` within ``aqchem_max_substeps``.
    """

    conc: jax.Array
    nr_conc: jax.Array | None
    aero: AeroState | None
    wdep: jax.Array
    nr_wdep: jax.Array | None
    aero_wdep: AeroState | None
    hp_wdep: jax.Array
    restrans: jax.Array
    subtrans: jax.Array
    converged: jax.Array


# ---------------------------------------------------------------------------
# Unit conversion helpers matching cldproc_acm.F L430-513 & L783-824
# ---------------------------------------------------------------------------
def pack_cgrd_from_state(
    table: AqDataTable,
    conc: jax.Array,
    nr_conc: jax.Array | None,
    aero: AeroState | None,
    airdens: jax.Array,
) -> jax.Array:
    """Convert prognostic ``(conc, nr_conc, aero)`` into CMAQ cloud ``CGRD`` molar mixing ratios.

    Matches ``cldproc_acm.F`` L430-513 verbatim.

    Args:
        table: :class:`AqDataTable`.
        conc: Gas mixing ratios, shape ``(..., n_gc)`` ``[ppmV]``.
        nr_conc: Optional NR mixing ratios, shape ``(..., n_nr)`` ``[ppmV]``.
        aero: Optional modal :class:`AeroState` (``mass [ug m^-3]``, ``num [# m^-3]``,
            ``srf [m^2 m^-3]``) with leading shape matching ``conc.shape[:-1]``.
        airdens: Air mass density, shape ``(...,)`` ``[kg m^-3]``.

    Returns:
        ``cgrd`` of shape ``(..., n_cgrid)`` in ``[mol mol_air^-1]`` (gas, NR, aero mass),
        ``[# mol_air^-1]`` (NUM), and ``[m^2 mol_air^-1]`` (SRF).
    """
    conc_f64 = jnp.asarray(conc, dtype=jnp.float64)
    if conc_f64.shape[-1] != table.n_gc:
        raise ValueError(
            f"pack_cgrd_from_state expected conc.shape[-1] == {table.n_gc} "
            f"(table.n_gc), got {conc_f64.shape[-1]}."
        )
    rho = jnp.asarray(airdens, dtype=jnp.float64)
    lead_shape = conc_f64.shape[:-1]

    cgrd_gc = jnp.maximum(conc_f64 * 1.0e-6, 1.0e-36)

    if aero is not None:
        mass_f64 = jnp.asarray(aero.mass, dtype=jnp.float64)
        num_f64 = jnp.asarray(aero.num, dtype=jnp.float64)
        srf_f64 = jnp.asarray(aero.srf, dtype=jnp.float64)

        spc_safe = jnp.maximum(table.ae_cgrid_spc_idx, 0)
        mode_idx = table.ae_cgrid_mode_idx
        mass_vals = mass_f64[..., spc_safe, mode_idx]
        num_vals = num_f64[..., mode_idx]
        srf_vals = srf_f64[..., mode_idx]

        ae_raw = jnp.where(
            table.ae_cgrid_kind == 0,
            mass_vals,
            jnp.where(table.ae_cgrid_kind == 1, num_vals, srf_vals),
        )
        ae_mw = table.cgrid_mw[table.ae_start : table.ae_start + table.n_ae]
        fac_mass = CNV1 / (rho[..., None] * jnp.maximum(ae_mw, 1.0e-30))
        fac_ns = CNV2 / rho[..., None]
        fac = jnp.where(table.ae_cgrid_kind == 0, fac_mass, fac_ns)
        cgrd_ae = fac * jnp.maximum(ae_raw, 1.0e-30 / fac)
    else:
        cgrd_ae = jnp.broadcast_to(
            table.ae_concmin / rho[..., None], lead_shape + (table.n_ae,)
        )

    if nr_conc is not None:
        nr_f64 = jnp.asarray(nr_conc, dtype=jnp.float64)
        if nr_f64.shape[-1] != table.n_nr:
            raise ValueError(
                f"pack_cgrd_from_state expected nr_conc.shape[-1] == {table.n_nr} "
                f"(table.n_nr), got {nr_f64.shape[-1]}."
            )
        cgrd_nr = jnp.maximum(nr_f64 * 1.0e-6, 1.0e-36)
    else:
        cgrd_nr = jnp.full(lead_shape + (table.n_nr,), 1.0e-36, dtype=jnp.float64)

    return jnp.concatenate([cgrd_gc, cgrd_ae, cgrd_nr], axis=-1)


def unpack_cgrd_to_state(
    table: AqDataTable,
    cgrd: jax.Array,
    airdens: jax.Array,
    *,
    has_nr: bool,
    has_aero: bool,
) -> tuple[jax.Array, jax.Array | None, AeroState | None]:
    """Convert CMAQ cloud ``CGRD`` back into prognostic ``(conc, nr_conc, aero)``.

    Matches ``cldproc_acm.F`` L783-824 verbatim.

    Args:
        table: :class:`AqDataTable`.
        cgrd: Post-cloud molar concentrations, shape ``(..., n_cgrid)``.
        airdens: Air mass density, shape ``(...,)`` ``[kg m^-3]``.
        has_nr: Whether to unpack ``nr_conc``.
        has_aero: Whether to unpack modal ``AeroState``.

    Returns:
        Tuple ``(conc [ppmV], nr_conc [ppmV] | None, aero AeroState | None)``.
    """
    rho = jnp.asarray(airdens, dtype=jnp.float64)
    conc_out = cgrd[..., table.gc_start : table.gc_start + table.n_gc] * 1.0e6

    nr_out = (
        cgrd[..., table.nr_start : table.nr_start + table.n_nr] * 1.0e6
        if has_nr
        else None
    )

    aero_out = None
    if has_aero:
        mass_idx = table.ae_mass_cgrid_idx  # (n_aerospc, 3)
        present = mass_idx >= 0
        idx_safe = jnp.maximum(mass_idx, 0)
        mass_cgrd = jnp.where(present, cgrd[..., idx_safe], 0.0)
        mass_mw = jnp.where(present, table.cgrid_mw[idx_safe], 0.0)
        aero_mass = (CNV1I * rho[..., None, None]) * mass_cgrd * mass_mw
        aero_num = (CNV2I * rho[..., None]) * cgrd[..., table.aeronum_idx]
        aero_srf = (CNV2I * rho[..., None]) * cgrd[..., table.aerosrf_idx]
        aero_out = AeroState(mass=aero_mass, num=aero_num, srf=aero_srf)

    return conc_out, nr_out, aero_out


def unpack_cgrid_wdep(
    table: AqDataTable,
    wdep_cgrid: jax.Array,
    *,
    has_nr: bool,
    has_aero: bool,
) -> tuple[jax.Array, jax.Array | None, AeroState | None]:
    """Split CGRID wet deposition ``(..., n_cgrid)`` into gas, NR, and modal aerosol fields.

    Args:
        table: :class:`AqDataTable`.
        wdep_cgrid: Wet deposition on CGRID layout, shape ``(..., n_cgrid)``
            (``[kg ha^-1]`` for gas/NR/aero mass, ``[# ha^-1]`` for NUM,
            ``[m^2 ha^-1]`` for SRF).
        has_nr: Whether to return ``nr_wdep``.
        has_aero: Whether to return ``aero_wdep``.

    Returns:
        Tuple ``(wdep_gas, nr_wdep | None, aero_wdep | None)``.
    """
    wdep_gas = wdep_cgrid[..., table.gc_start : table.gc_start + table.n_gc]
    nr_wdep = (
        wdep_cgrid[..., table.nr_start : table.nr_start + table.n_nr]
        if has_nr
        else None
    )
    aero_wdep = None
    if has_aero:
        mass_idx = table.ae_mass_cgrid_idx
        present = mass_idx >= 0
        idx_safe = jnp.maximum(mass_idx, 0)
        aero_wdep = AeroState(
            mass=jnp.where(present, wdep_cgrid[..., idx_safe], 0.0),
            num=wdep_cgrid[..., table.aeronum_idx],
            srf=wdep_cgrid[..., table.aerosrf_idx],
        )
    return wdep_gas, nr_wdep, aero_wdep


# ---------------------------------------------------------------------------
# 1. ACMCLD (acmcld.f): Convective Vertical Mixing
# ---------------------------------------------------------------------------
def _acmcld_setup(
    f_ent: jax.Array,
    c_in: jax.Array,
    dzh: jax.Array,
    cbelow_in: jax.Array,
    clbase: jax.Array,
    cltop: jax.Array,
    frac: jax.Array,
    tclife: float | jax.Array,
    dtcld: float | jax.Array,
    *,
    max_substeps: int = 128,
) -> tuple[tuple[jax.Array, ...], jax.Array, jax.Array]:
    """Precompute static Crank-Nicolson diagonals, ``nlp``, and initial ``vci0`` for one column.

    Args:
        f_ent: Entrainment fraction per layer, shape ``(nz,)`` ``[1]``.
        c_in: Column concentrations, shape ``(nz, n_spc)`` ``[mol mol_air^-1]``.
        dzh: Layer air column densities ``RHOM2`` with ``dzh[clbase - 1] = AIRMB0``,
            shape ``(nz,)`` ``[mol m^-2]``.
        cbelow_in: Mean concentration below cloud base, shape ``(n_spc,)``
            ``[mol mol_air^-1]``.
        clbase: 0-based cloud base layer index, shape ``()`` ``[int32]``.
        cltop: 0-based cloud top layer index, shape ``()`` ``[int32]``.
        frac: Convective cloud area fraction, shape ``()`` ``[1]``.
        tclife: Assumed convective cloud lifetime, shape ``()`` ``[s]``.
        dtcld: Cloud integration timestep, shape ``()`` ``[s]``.
        max_substeps: Static upper bound on substeps ``NLP``.

    Returns:
        Tuple ``(setup, nlp, vci0)`` where ``nlp`` has shape ``()`` ``[int32]`` and
        ``vci0`` has shape ``(nz, n_spc)`` ``[mol mol_air^-1]``.
    """
    f_arr = jnp.asarray(f_ent, dtype=jnp.float64)
    c_arr = jnp.asarray(c_in, dtype=jnp.float64)
    dzh_arr = jnp.asarray(dzh, dtype=jnp.float64)
    cbelow_arr = jnp.asarray(cbelow_in, dtype=jnp.float64)
    frac_arr = jnp.asarray(frac, dtype=jnp.float64)
    tclife_arr = jnp.asarray(tclife, dtype=jnp.float64)
    dtcld_arr = jnp.asarray(dtcld, dtype=jnp.float64)

    nz, _n_spc = c_arr.shape
    kb = jnp.clip(clbase - 1, 0, nz - 1)
    clb = jnp.clip(clbase, 1, nz - 1)
    clt = jnp.clip(cltop, clb, nz - 1)

    lay_idx = jnp.arange(nz, dtype=jnp.int32)
    in_cld = (lay_idx >= clb) & (lay_idx <= clt)
    is_kb = lay_idx == kb
    is_clt = lay_idx == clt

    dzh_safe = jnp.maximum(dzh_arr, 1.0e-30)
    dzhi = 1.0 / dzh_safe
    dzh_next = jnp.concatenate([dzh_arr[1:], jnp.zeros((1,), dtype=jnp.float64)])
    dzhi_prev = jnp.concatenate([dzhi[:1], dzhi[:-1]])

    mbarks = jnp.where(in_cld, (1.0 - f_arr) * frac_arr / tclife_arr, 0.0)

    # Top-down sweep K = CLTOP .. CLBASE: MDWN, M1UP, DTLIM (acmcld.f L114-120)
    def _down_body(carry, inputs):
        mdwn_above, m1up_cur, dtlim_cur = carry
        in_k, mb_k, dzh_k, dzhi_k, dzh_kp1 = inputs
        mdwn_k = mb_k + mdwn_above * dzh_kp1 * dzhi_k
        m1up_new = m1up_cur + mb_k * dzh_k
        rate_k = m1up_new * dzhi_k
        dt_cand = 0.5 / jnp.where(rate_k > 0.0, rate_k, 1.0)
        dtlim_new = jnp.where(rate_k > 0.0, jnp.minimum(dt_cand, dtlim_cur), dtlim_cur)
        return (
            jnp.where(in_k, mdwn_k, 0.0),
            jnp.where(in_k, m1up_new, m1up_cur),
            jnp.where(in_k, dtlim_new, dtlim_cur),
        ), jnp.where(in_k, mdwn_k, 0.0)

    (_, m1up, dtlim_mid), mdwn = jax.lax.scan(
        _down_body,
        (
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            dtcld_arr,
        ),
        (in_cld, mbarks, dzh_arr, dzhi, dzh_next),
        reverse=True,
    )
    rate_kb = m1up * dzhi[kb]
    dt_kb = 0.5 / jnp.where(rate_kb > 0.0, rate_kb, 1.0)
    dtlim = jnp.where(rate_kb > 0.0, jnp.minimum(dt_kb, dtlim_mid), dtlim_mid)

    has_step = dtcld_arr > 0.0
    nlp_raw = jnp.floor(dtcld_arr / jnp.maximum(dtlim, 1.0e-30) + 1.0).astype(jnp.int32)
    nlp = jnp.where(has_step, jnp.clip(nlp_raw, 1, max_substeps), 0)
    dts = jnp.where(has_step, dtcld_arr / jnp.maximum(nlp, 1).astype(jnp.float64), 0.0)

    # Precompute static Crank-Nicolson (CRANKP = 0.5) matrix diagonals for this column
    crankp = 0.5
    mdwn_next = jnp.concatenate([mdwn[1:], jnp.zeros((1,), dtype=jnp.float64)])
    ei = jnp.where(in_cld, -crankp * mdwn * dts * dzh_arr * dzhi_prev, 0.0)  # (nz,)
    ei_next = jnp.concatenate([ei[1:], jnp.zeros((1,), dtype=jnp.float64)])
    bi = jnp.where(in_cld, 1.0 + crankp * mdwn * dts, 1.0)  # (nz,)
    ai = jnp.where(in_cld, -crankp * mbarks * dts, 0.0)  # (nz,)
    bi_kb = 1.0 + crankp * m1up * dts * dzhi[kb]
    # Note: mdwn[cltop + 1] == 0 so upper-layer term vanishes cleanly at k = cltop
    up_coeff = dzh_next * dzhi * mdwn_next  # (nz,)

    # Initialize VCI(kb) = cbelow, VCI(clbase..cltop) = c_in
    vci0 = jnp.where(is_kb[:, None], cbelow_arr[None, :], c_arr)

    setup = (
        kb,
        clb,
        in_cld,
        is_kb,
        is_clt,
        dzh_arr,
        dzhi,
        mbarks,
        mdwn,
        m1up,
        up_coeff,
        ei,
        ei_next,
        bi,
        ai,
        bi_kb,
        dts,
        nlp,
    )
    return setup, nlp, vci0


def _acmcld_substep(
    step_i: int | jax.Array,
    vci: jax.Array,
    setup: tuple[jax.Array, ...],
    *,
    f32_substep: bool = False,
) -> jax.Array:
    """Execute one Crank-Nicolson convective mixing substep for one column ``(nz, n_spc)``."""
    (
        kb,
        clb,
        in_cld,
        is_kb,
        is_clt,
        dzh_arr,
        dzhi,
        mbarks,
        mdwn,
        m1up,
        up_coeff,
        ei,
        ei_next,
        bi,
        ai,
        bi_kb,
        dts,
        nlp,
    ) = setup
    _nz, n_spc = vci.shape
    crankp = 0.5
    active = step_i < nlp
    vci_kb = vci[kb]  # (n_spc,)
    vci_next = jnp.concatenate(
        [vci[1:], jnp.zeros((1, n_spc), dtype=jnp.float64)], axis=0
    )
    delc = dts * (
        mbarks[:, None] * vci_kb[None, :]
        - mdwn[:, None] * vci
        + up_coeff[:, None] * vci_next
    )
    di = vci + (1.0 - crankp) * delc  # (nz, n_spc)
    f1 = m1up * vci_kb - mdwn[clb] * vci[clb] * dzh_arr[clb]
    di_kb = vci_kb - (1.0 - crankp) * f1 * dzhi[kb] * dts  # (n_spc,)

    # Forward elimination sweep K = CLBASE .. CLTOP (acmcld.f L156-164)
    def _fwd_scan(carry, xs):
        alpha_p, beta_p, gama_p = carry
        in_k, ei_k, bi_k, ai_k, di_k = xs
        alpha_n = -alpha_p * ei_k / bi_k
        beta_n = alpha_n * di_k + beta_p
        gama_n = alpha_n * ai_k + gama_p
        return (
            jnp.where(in_k, alpha_n, alpha_p),
            jnp.where(in_k, beta_n, beta_p),
            jnp.where(in_k, gama_n, gama_p),
        ), None

    (_, beta_end, gama_end), _ = jax.lax.scan(
        _fwd_scan,
        (
            jnp.asarray(1.0, dtype=jnp.float64),
            di_kb,
            bi_kb,
        ),
        (in_cld, ei, bi, ai, di),
    )
    ui_kb = beta_end / gama_end  # (n_spc,)

    # Back substitution K = CLTOP .. CLBASE (acmcld.f L165-175)
    def _bwd_scan(ui_kp1, xs):
        in_k, is_top_k, di_k, ai_k, bi_k, ei_kp1, vci_k = xs
        rhs = jnp.where(
            is_top_k,
            di_k - ai_k * ui_kb,
            di_k - ai_k * ui_kb - ei_kp1 * ui_kp1,
        )
        ui_k = jnp.where(in_k, rhs / bi_k, vci_k)
        return ui_k, ui_k

    _, ui_cld = jax.lax.scan(
        _bwd_scan,
        jnp.zeros((n_spc,), dtype=jnp.float64),
        (in_cld, is_clt, di, ai, bi, ei_next, vci),
        reverse=True,
    )

    vci_new = jnp.where(
        is_kb[:, None],
        ui_kb[None, :],
        jnp.where(in_cld[:, None], ui_cld, vci),
    )
    if f32_substep:
        vci_new = jnp.where(
            (is_kb | in_cld)[:, None],
            vci_new.astype(jnp.float32).astype(jnp.float64),
            vci_new,
        )
    return jnp.where(active, vci_new, vci)


def acmcld_column(
    f_ent: jax.Array,
    c_in: jax.Array,
    dzh: jax.Array,
    cbelow_in: jax.Array,
    clbase: jax.Array,
    cltop: jax.Array,
    frac: jax.Array,
    tclife: float | jax.Array,
    dtcld: float | jax.Array,
    *,
    max_substeps: int = 128,
    f32_substep: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute convective cloud vertical mixing via CMAQ ``acmcld.f`` (Crank-Nicolson ACM).

    Vectorized across all species and boolean-masked over layers ``0..nz-1`` so
    it is 100% ``vmap``-able across columns with zero dynamic slicing.

    Args:
        f_ent: Entrainment fraction per layer, shape ``(nz,)`` ``[1]``.
        c_in: Column concentrations, shape ``(nz, n_spc)`` ``[mol mol_air^-1]``.
        dzh: Layer air column densities ``RHOM2`` with ``dzh[clbase - 1] = AIRMB0``,
            shape ``(nz,)`` ``[mol m^-2]``.
        cbelow_in: Mean concentration below cloud base, shape ``(n_spc,)``
            ``[mol mol_air^-1]``.
        clbase: 0-based cloud base layer index (``1 <= clbase <= nz - 1``), shape ``()`` ``[int32]``.
        cltop: 0-based cloud top layer index (``clbase <= cltop <= nz - 1``), shape ``()`` ``[int32]``.
        frac: Convective cloud area fraction, shape ``()`` ``[1]``.
        tclife: Assumed convective cloud lifetime, shape ``()`` ``[s]`` (``3600.0``).
        dtcld: Cloud integration timestep, shape ``()`` ``[s]`` (e.g., ``300.0``).
        max_substeps: Static upper bound on substeps ``NLP`` (default ``128``).
        f32_substep: If ``True``, emulate CMAQ ``acmcld.f`` L179 ``REAL(UI(K), 4)``
            per-substep float32 truncation (default ``False`` for full ``float64``).

    Returns:
        Tuple ``(c_out, cbelow_out)`` with shapes ``(nz, n_spc)`` and ``(n_spc,)``
        ``[mol mol_air^-1]``.
    """
    c_arr = jnp.asarray(c_in, dtype=jnp.float64)
    setup, nlp, vci0 = _acmcld_setup(
        f_ent,
        c_arr,
        dzh,
        cbelow_in,
        clbase,
        cltop,
        frac,
        tclife,
        dtcld,
        max_substeps=max_substeps,
    )
    kb = setup[0]
    in_cld = setup[2]

    step_ckpt = jax.checkpoint(
        lambda si, v, st: _acmcld_substep(si, v, st, f32_substep=f32_substep)
    )

    def _substep_body(step_i: int, vci: jax.Array) -> jax.Array:
        return jax.lax.cond(
            step_i < nlp,
            lambda args: step_ckpt(args[0], args[1], args[2]),
            lambda args: args[1],
            (step_i, vci, setup),
        )

    vci_fin = jax.lax.fori_loop(0, max_substeps, _substep_body, vci0)
    cbelow_out = vci_fin[kb]
    c_out = jnp.where(in_cld[:, None], vci_fin, c_arr)
    return c_out, cbelow_out


def _acmcld_batch(
    f_ent_b: jax.Array,
    c_in_b: jax.Array,
    dzh_b: jax.Array,
    cbelow_in_b: jax.Array,
    clbase_b: jax.Array,
    cltop_b: jax.Array,
    frac_b: jax.Array,
    tclife: float | jax.Array,
    dtcld_b: jax.Array,
    *,
    max_substeps: int = 128,
    f32_substep: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Batched convective vertical mixing (``acmcld.f``) with hoisted ``fori_loop`` early-exit.

    Hoists the substep loop outside ``vmap`` and gates each substep with
    ``jax.lax.cond(step_i < max_nlp, jax.checkpoint(step_vmap), noop)`` so all
    wasted substeps beyond ``max(nlp)`` (typically 2–5 vs. 128) are skipped in
    forward, reverse AD, and 2nd-order ``jvp(grad)``.

    Args:
        f_ent_b: Entrainment fractions, shape ``(B, nz)`` ``[1]``.
        c_in_b: Column concentrations, shape ``(B, nz, n_spc)`` ``[mol mol_air^-1]``.
        dzh_b: Layer air column densities, shape ``(B, nz)`` ``[mol m^-2]``.
        cbelow_in_b: Mean concentrations below cloud base, shape ``(B, n_spc)``
            ``[mol mol_air^-1]``.
        clbase_b: 0-based cloud base layer indices, shape ``(B,)`` ``[int32]``.
        cltop_b: 0-based cloud top layer indices, shape ``(B,)`` ``[int32]``.
        frac_b: Convective cloud area fractions, shape ``(B,)`` ``[1]``.
        tclife: Assumed convective cloud lifetime, shape ``()`` ``[s]``.
        dtcld_b: Cloud integration timesteps, shape ``(B,)`` ``[s]``.
        max_substeps: Static upper bound on substeps ``NLP`` (default ``128``).
        f32_substep: Emulate ``acmcld.f`` L179 float32 substep cast.

    Returns:
        Tuple ``(c_out_b, cbelow_out_b)`` with shapes ``(B, nz, n_spc)`` and
        ``(B, n_spc)`` ``[mol mol_air^-1]``.
    """
    c_arr_b = jnp.asarray(c_in_b, dtype=jnp.float64)
    setup_b, nlp_b, vci0_b = jax.vmap(
        lambda fe, ci, dz, cb, clb, clt, fr, dt: _acmcld_setup(
            fe, ci, dz, cb, clb, clt, fr, tclife, dt, max_substeps=max_substeps
        )
    )(f_ent_b, c_arr_b, dzh_b, cbelow_in_b, clbase_b, cltop_b, frac_b, dtcld_b)

    kb_b = setup_b[0]  # (B,)
    in_cld_b = setup_b[2]  # (B, nz)
    max_nlp = jnp.max(nlp_b)  # () int32, depends strictly on meteorology/dt

    step_ckpt_b = jax.checkpoint(
        jax.vmap(
            lambda v, st, si: _acmcld_substep(si, v, st, f32_substep=f32_substep),
            in_axes=(0, 0, None),
        )
    )

    def _batch_body(step_i: int, vci_b: jax.Array) -> jax.Array:
        return jax.lax.cond(
            step_i < max_nlp,
            lambda args: step_ckpt_b(args[1], args[2], args[0]),
            lambda args: args[1],
            (step_i, vci_b, setup_b),
        )

    vci_fin_b = jax.lax.fori_loop(0, max_substeps, _batch_body, vci0_b)
    cbelow_out_b = jax.vmap(lambda v, k: v[k])(vci_fin_b, kb_b)
    c_out_b = jnp.where(in_cld_b[:, :, None], vci_fin_b, c_arr_b)
    return c_out_b, cbelow_out_b


# ---------------------------------------------------------------------------
# 2. RESCLD (rescld.F): Resolved-Scale Stratiform Clouds
# ---------------------------------------------------------------------------
def _stephens_transmissivity(lwp_g_m2: jax.Array, frac: jax.Array | float = 1.0) -> jax.Array:
    """Stephens (1978) cloud transmissivity matching ``rescld.F`` L528-542 / ``convcld_acm.F`` L1926-1940."""
    has_lwp = lwp_g_m2 >= 10.0
    lwp_safe = jnp.where(has_lwp, lwp_g_m2, 10.0)
    clod = jnp.where(
        has_lwp,
        10.0 ** (0.2633 + 1.7095 * jnp.log(jnp.log10(lwp_safe))),
        0.0,
    )
    return jnp.where(
        clod >= 5.0,
        1.0 + frac * ((5.0 - jnp.exp(-clod)) / (4.0 + 0.42 * clod) - 1.0),
        1.0,
    )


def _rescld_layer_kernel(
    table: AqDataTable,
    cgrd_lay: jax.Array,
    ta_lay: jax.Array,
    pres_pa_lay: jax.Array,
    dens_lay: jax.Array,
    dzz_lay: jax.Array,
    qc_lay: jax.Array,
    qi_lay: jax.Array,
    qr_lay: jax.Array,
    qs_lay: jax.Array,
    qg_lay: jax.Array,
    rain: jax.Array,
    qcrgcol: jax.Array,
    qcrisgcol: jax.Array,
    qrsgcol: jax.Array,
    cosz: jax.Array,
    dt_sec: jax.Array,
    *,
    valid_mask: jax.Array | None = None,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    check_convergence: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Process one horizontal layer or packed batch of resolved-scale clouds across ``(...,)``.

    Args:
        table: :class:`AqDataTable`.
        cgrd_lay: Layer CGRID concentrations, shape ``(..., n_cgrid)`` ``[mol mol_air^-1]``.
        ta_lay: Layer temperature, shape ``(...,)`` ``[K]``.
        pres_pa_lay: Layer pressure, shape ``(...,)`` ``[Pa]``.
        dens_lay: Layer air density, shape ``(...,)`` ``[kg m^-3]``.
        dzz_lay: Layer thickness, shape ``(...,)`` ``[m]``.
        qc_lay, qi_lay, qr_lay, qs_lay, qg_lay: Clamped ``>= 0`` hydrometeor mixing
            ratios, shape ``(...,)`` ``[kg kg^-1]``.
        rain: Non-convective rainfall rate ``10 * RN / METSTEP``, shape ``(...,)`` ``[mm hr^-1]``.
        qcrgcol, qcrisgcol, qrsgcol: Column-integrated hydrometeor paths, shape ``(...,)``
            ``[kg m^-2]``.
        cosz: Cosine of solar zenith angle, shape ``(...,)`` ``[1]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.
        valid_mask: Optional boolean mask ``(...,)`` indicating non-padding slots in
            packed active-cell batches.
        aqchem_max_substeps: Bounded ``I20C`` kinetic substep cap in :func:`aqchem`.
        aqchem_smooth_ph: Use smooth coupled pH root for 1st/2nd-order AD.
        check_convergence: Forwarded to :func:`aq_map_step`.

    Returns:
        Tuple ``(cgrd_next, dep_inc, hp_inc, converged)``:
        - ``cgrd_next``: ``(..., n_cgrid)`` updated CGRID concentrations.
        - ``dep_inc``: ``(..., n_cgrid)`` wet deposition increment ``[kg ha^-1 / # ha^-1 / m^2 ha^-1]``.
        - ``hp_inc``: ``(...,)`` ``H+`` wet deposition ``[mm mol L^-1]``.
        - ``converged``: ``(...,)`` ``[bool]``.
    """
    qcrg = qc_lay + qr_lay + qg_lay
    lay_active = (qcrgcol > 0.0) & (qcrg > 5.0e-5)
    if valid_mask is not None:
        lay_active = lay_active & valid_mask

    wcbar = qcrg * dens_lay
    wtbar = (qc_lay + qr_lay + qi_lay + qs_lay + qg_lay) * dens_lay
    wpbar = (qr_lay + qs_lay + qg_lay) * dens_lay
    airm = pres_pa_lay * dzz_lay * 1.0e3 / (RDGAS * MWAIR * ta_lay)

    has_qrsg = qrsgcol > 0.0
    prate1 = jnp.where(
        has_qrsg,
        rain * wpbar * dzz_lay / jnp.where(has_qrsg, qrsgcol, 1.0),
        rain * wtbar * dzz_lay / jnp.where(qcrisgcol > 0.0, qcrisgcol, 1.0),
    )

    # Sanitize inactive cells so scavwdep & aq_map_step never divide by 0 or produce NaN AD
    wcbar_s = jnp.where(lay_active, wcbar, 1.0e-4)
    wtbar_s = jnp.where(lay_active, wtbar, 1.0e-4)
    prate_s = jnp.where(lay_active, prate1, 0.0)
    tau_scav = jnp.where(lay_active, dt_sec, 0.0)

    scav_res = scavwdep(
        table,
        cgrd_lay,
        ta_lay,
        pres_pa_lay,
        wcbar_s,
        wtbar_s,
        dzz_lay,
        airm,
        prate_s,
        tau_scav,
    )

    aq_active = lay_active & (wcbar > 1.0e-5)
    tau_aq = jnp.where(aq_active, dt_sec, 0.0)
    wcbar_aq = jnp.where(aq_active, wcbar, 1.0e-4)
    wtbar_aq = jnp.where(aq_active, wtbar, 1.0e-4)
    prate_aq = jnp.where(aq_active, prate1, 0.0)

    aq_res = aq_map_step(
        table,
        cgrd_lay,
        scav_res.cend,
        scav_res.remov,
        ta_lay,
        pres_pa_lay,
        wcbar_aq,
        wtbar_aq,
        dzz_lay,
        airm,
        prate_aq,
        tau_aq,
        scav_res.alfa0,
        scav_res.alfa2,
        scav_res.alfa3,
        cosz,
        max_substeps=aqchem_max_substeps,
        smooth_ph=aqchem_smooth_ph,
        check_convergence=check_convergence,
    )

    cend_fin = jnp.where(aq_active[..., None], aq_res.cend, scav_res.cend)
    remov_fin = jnp.where(aq_active[..., None], aq_res.remov, scav_res.remov)
    remov_ac_fin = jnp.where(aq_active, aq_res.remov_ac, 0.0)

    dep_conv = jnp.where(table.cgrid_is_num_srf, M2PHA, table.cgrid_mw * M2PHA_OVER_GPKG)
    dep_inc = jnp.where(lay_active[..., None], remov_fin * dep_conv, 0.0)
    hp_inc = jnp.where(lay_active, remov_ac_fin, 0.0)
    cgrd_next = jnp.where(lay_active[..., None], cend_fin, cgrd_lay)
    conv_ok = jnp.where(aq_active, aq_res.converged, True)
    return cgrd_next, dep_inc, hp_inc, conv_ok


def rescld_column(
    table: AqDataTable,
    cgrd: jax.Array,
    ta: jax.Array,
    pres_pa: jax.Array,
    dens: jax.Array,
    zf: jax.Array,
    qc: jax.Array,
    qi: jax.Array,
    qr: jax.Array,
    qs: jax.Array,
    qg: jax.Array,
    rn_cm: float | jax.Array,
    cosz: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    metstep_hr: float | jax.Array = 1.0,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    check_convergence: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run CMAQ ``rescld.F`` resolved-scale stratiform clouds on a single column.

    Args:
        table: :class:`AqDataTable`.
        cgrd: Column CGRID concentrations, shape ``(nz, n_cgrid)`` ``[mol mol_air^-1]``.
        ta: Air temperature, shape ``(nz,)`` ``[K]``.
        pres_pa: Air pressure, shape ``(nz,)`` ``[Pa]``.
        dens: Air density, shape ``(nz,)`` ``[kg m^-3]``.
        zf: Full-level (layer-top) heights, shape ``(nz,)`` ``[m]``.
        qc, qi, qr, qs, qg: Hydrometeor mixing ratios, shape ``(nz,)`` ``[kg kg^-1]``.
        rn_cm: Non-convective accumulated rainfall over ``metstep_hr``, shape ``()`` ``[cm]``.
        cosz: Cosine of solar zenith angle, shape ``()`` ``[1]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.
        metstep_hr: Met precipitation interval, shape ``()`` ``[hr]`` (default ``1.0``).
        aqchem_max_substeps: Bounded ``I20C`` kinetic substeps in :func:`aqchem`.
        aqchem_smooth_ph: Use smooth coupled pH solver for exact 1st/2nd-order AD.
        check_convergence: Forwarded to :func:`aq_map_step`.

    Returns:
        Tuple ``(cgrd_out, tot_dep, hp_dep, restrans, converged)``:
        - ``cgrd_out``: ``(nz, n_cgrid)`` post-cloud CGRID concentrations.
        - ``tot_dep``: ``(n_cgrid,)`` resolved wet deposition ``[kg ha^-1 / # ha^-1 / m^2 ha^-1]``.
        - ``hp_dep``: ``()`` ``H+`` wet deposition ``[mm mol L^-1]``.
        - ``restrans``: ``()`` resolved cloud transmissivity ``[1]``.
        - ``converged``: ``()`` ``[bool]``.
    """
    cgrd_a = jnp.asarray(cgrd, dtype=jnp.float64)
    ta_a = jnp.asarray(ta, dtype=jnp.float64)
    pres_a = jnp.asarray(pres_pa, dtype=jnp.float64)
    dens_a = jnp.asarray(dens, dtype=jnp.float64)
    zf_a = jnp.asarray(zf, dtype=jnp.float64)
    qc_a = jnp.maximum(jnp.asarray(qc, dtype=jnp.float64), 0.0)
    qi_a = jnp.maximum(jnp.asarray(qi, dtype=jnp.float64), 0.0)
    qr_a = jnp.maximum(jnp.asarray(qr, dtype=jnp.float64), 0.0)
    qs_a = jnp.maximum(jnp.asarray(qs, dtype=jnp.float64), 0.0)
    qg_a = jnp.maximum(jnp.asarray(qg, dtype=jnp.float64), 0.0)
    rain = 10.0 * jnp.maximum(jnp.asarray(rn_cm, dtype=jnp.float64), 0.0) / jnp.asarray(
        metstep_hr, dtype=jnp.float64
    )
    cosz_a = jnp.asarray(cosz, dtype=jnp.float64)
    dt_a = jnp.asarray(dt_sec, dtype=jnp.float64)

    dzz = jnp.concatenate([zf_a[:1], zf_a[1:] - zf_a[:-1]])
    mass_dz = dens_a * dzz
    qcrgcol = jnp.sum(mass_dz * (qc_a + qr_a + qg_a))
    qcrisgcol = jnp.sum(mass_dz * (qc_a + qr_a + qi_a + qs_a + qg_a))
    qrsgcol = jnp.sum(mass_dz * (qr_a + qs_a + qg_a))
    qcicol = jnp.sum(mass_dz * (qc_a + qi_a))
    restrans = _stephens_transmissivity(qcicol * 1000.0, frac=1.0)

    nz = cgrd_a.shape[0]
    cgrd_next, dep_all, hp_all, conv_all = _rescld_layer_kernel(
        table,
        cgrd_a,
        ta_a,
        pres_a,
        dens_a,
        dzz,
        qc_a,
        qi_a,
        qr_a,
        qs_a,
        qg_a,
        jnp.broadcast_to(rain, (nz,)),
        jnp.broadcast_to(qcrgcol, (nz,)),
        jnp.broadcast_to(qcrisgcol, (nz,)),
        jnp.broadcast_to(qrsgcol, (nz,)),
        jnp.broadcast_to(cosz_a, (nz,)),
        dt_a,
        aqchem_max_substeps=aqchem_max_substeps,
        aqchem_smooth_ph=aqchem_smooth_ph,
        check_convergence=check_convergence,
    )
    return (
        cgrd_next,
        jnp.sum(dep_all, axis=0),
        jnp.sum(hp_all, axis=0),
        restrans,
        jnp.all(conv_all),
    )


# ---------------------------------------------------------------------------
# 3. CONVCLD_ACM (convcld_acm.F): Subgrid Convective Clouds
# ---------------------------------------------------------------------------
def _esat_radm(t_k: jax.Array) -> jax.Array:
    """Empirical saturation vapor pressure ``[Pa]`` (``convcld_acm.F`` L518)."""
    t_safe = jnp.maximum(t_k, 100.0)
    return VP0PA * jnp.exp(C303 - C302 / t_safe)


def _qsat_radm(e_pa: jax.Array, p_pa: jax.Array) -> jax.Array:
    """Saturation water vapor mixing ratio ``[kg kg^-1]`` (``convcld_acm.F`` L520)."""
    return MVOMA * (e_pa / jnp.maximum(p_pa - e_pa, 1.0))


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "cloud_active",
        "is_raining",
        "clbase",
        "cltop",
        "frac",
        "prate1",
        "f_ent",
        "densl",
        "rhom2",
        "tbarc",
        "pbarc",
        "wcbar",
        "wtbar",
        "cthk",
        "airm",
        "subtrans",
        "qlqd_cld",
        "qice_cld",
        "qlqd_bc",
        "qice_bc",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class _ConvCloudDiag:
    """Diagnosed convective cloud structure for one column (Stage 1 of ``convcld_acm.F``)."""

    cloud_active: jax.Array  # () bool
    is_raining: jax.Array  # () bool (ICLDTYPE == 1)
    clbase: jax.Array  # () int32 0-based
    cltop: jax.Array  # () int32 0-based
    frac: jax.Array  # () float64 [1]
    prate1: jax.Array  # () float64 [mm hr^-1]
    f_ent: jax.Array  # (nz,) float64 [1]
    densl: jax.Array  # (nz,) float64 [kg m^-3]
    rhom2: jax.Array  # (nz,) float64 [mol m^-2]
    tbarc: jax.Array  # () float64 [K]
    pbarc: jax.Array  # () float64 [Pa]
    wcbar: jax.Array  # () float64 [kg m^-3]
    wtbar: jax.Array  # () float64 [kg m^-3]
    cthk: jax.Array  # () float64 [m]
    airm: jax.Array  # () float64 [mol m^-2] (sum over 0..cltop, matching convcld_acm.F L1819)
    subtrans: jax.Array  # (2,) float64 [1]
    qlqd_cld: jax.Array  # (nz,) float64 [kg kg^-1] in-cloud liquid water mixing ratio
    qice_cld: jax.Array  # (nz,) float64 [kg kg^-1] in-cloud ice mixing ratio
    qlqd_bc: jax.Array  # (nz,) float64 [kg kg^-1] below-cloud rain liquid mixing ratio
    qice_bc: jax.Array  # (nz,) float64 [kg kg^-1] below-cloud rain ice/graupel mixing ratio


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "acm_clouds",
        "acm_cfrac",
        "acm_qc",
        "acm_qi",
        "acm_qr",
        "acm_qg",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class AcmCloudProps3D:
    """Subgrid convective ACM cloud hydrometeor fields for inline ``PHOT`` (`USE_ACM_CLOUD`).

    Matches ``concld_prop_acm.F`` -> ``PHOT_MET_DATA.F:CAPTURE_ACM_CLOUD`` verbatim.

    Attributes:
        acm_clouds: Column subgrid convective cloud area fraction, shape ``(ny, nx)`` ``[1]``.
        acm_cfrac: Layer subgrid convective cloud fraction, shape ``(nz, ny, nx)`` ``[1]``.
        acm_qc: In-cloud liquid droplet mixing ratio (``clbase..cltop``),
            shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        acm_qi: In-cloud ice crystal mixing ratio (``clbase..cltop``),
            shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        acm_qr: Below-cloud raining liquid mixing ratio (``0..clbase-1``),
            shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        acm_qg: Below-cloud raining graupel/ice mixing ratio (``0..clbase-1``),
            shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
    """

    acm_clouds: jax.Array
    acm_cfrac: jax.Array
    acm_qc: jax.Array
    acm_qi: jax.Array
    acm_qr: jax.Array
    acm_qg: jax.Array


def _diagnose_convcld_column(
    ta: jax.Array,
    pres_pa: jax.Array,
    qv: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    pbl: jax.Array,
    rc_cm: jax.Array,
    lwmask: jax.Array,
    dx1_m: jax.Array,
    metstep_hr: jax.Array,
) -> _ConvCloudDiag:
    """Stage 1 of ``convcld_acm.F``: LCL, moist adiabat, Warner-Walcek entrainment, ``FRAC``."""
    nz = ta.shape[0]
    lay_idx = jnp.arange(nz, dtype=jnp.int32)
    dzzl = jnp.concatenate([zf[:1], zf[1:] - zf[:-1]])
    densl = pres_pa / (RDGAS * ta * (1.0 + RWVAP * qv / RDGAS))
    rhom2 = densl * dzzl * 1.0e3 / MWAIR

    rain = 10.0 * jnp.maximum(rc_cm, 0.0) / metstep_hr
    is_raining = rain >= RTHRESH  # ICLDTYPE == 1

    # 1. Source level SRCLAY: max perturbed EQTH for ZH <= 3000 m (convcld_acm.F L1050-1076)
    tp = ta + PERT
    qp = qv + PERQ
    eqth = tp * ((1.0e5 / pres_pa) ** ROVCP) * jnp.exp(LVOCP * qp / tp)
    # Match Fortran DO LAY = 2..NLAYS: IF (ZH(LAY) > 3000) EXIT
    past_3000 = jnp.cumsum((zh > 3000.0) & (lay_idx >= 1)) > 0
    valid_src = (lay_idx == 0) | (~past_3000)
    srclay = jnp.argmax(jnp.where(valid_src, eqth, -jnp.inf)).astype(jnp.int32)

    tmax = tp[srclay]
    qmax = qp[srclay]
    pmax = pres_pa[srclay]
    zh_src = zh[srclay]

    # 2. LCL via Walcek formula (convcld_acm.F L1085-1116)
    emax = jnp.maximum(qmax * pmax / (MVOMA + qmax), 1.0e-30)
    tdmax = jnp.minimum(C302 / (C303 - jnp.log(emax * VPINV)), tmax)
    dplr = (GRAV * tdmax * tdmax) / (MVOMA * LV0 * tmax)
    damdp = DALR - dplr
    pos_damdp = damdp > 0.0
    damdp_safe = jnp.where(pos_damdp, damdp, 1.0)
    dzlcl = jnp.where(pos_damdp, (tmax - tdmax) / damdp_safe, 0.0)
    tlcl = tmax - DALR * dzlcl
    tbar_lcl = jnp.maximum(tmax - 0.5 * DALR * dzlcl, 150.0)
    plcl_raw = jnp.where(
        pos_damdp,
        pmax * jnp.exp(-(GRAV / RDGAS) * dzlcl / tbar_lcl),
        pmax,
    )
    zlcl = dzlcl + zh_src

    # 3. Cloud base CLBASE >= 1 (0-based; Fortran >= 2) (convcld_acm.F L1125-1140)
    above_top = pres_pa[nz - 1] >= plcl_raw
    plcl = jnp.where(above_top, pres_pa[nz - 1], plcl_raw)
    below_plcl = (lay_idx >= 1) & (pres_pa <= plcl)
    clbase_search = jnp.where(
        jnp.any(below_plcl), jnp.argmax(below_plcl).astype(jnp.int32), jnp.int32(nz - 1)
    )
    clbase = jnp.where(above_top, jnp.int32(nz - 1), clbase_search)

    # 4. Moist adiabat up from CLBASE (convcld_acm.F L1149-1196)
    pres_prev = jnp.concatenate([pres_pa[:1], pres_pa[:-1]])

    def _adiabat_scan(carry, xs):
        tbase_prev, isound_cur, found_top, cltop_cur = carry
        l_i, p_l, p_lm1, ta_l = xs
        is_base = l_i == clbase
        in_loop = (l_i >= clbase) & (~found_top)

        dp = jnp.where(is_base, plcl - p_l, p_lm1 - p_l)
        pbar = jnp.where(is_base, plcl - 0.5 * dp, p_lm1 - 0.5 * dp)
        tbase_in = jnp.where(is_base, tlcl, tbase_prev)

        tbar = jnp.maximum(tbase_in - 0.00065 * dp, 150.0)
        x1 = LV0 * _qsat_radm(_esat_radm(tbar), pbar) / (RDGAS * tbar)
        dtdp = ((RDGAS * tbar) / (jnp.maximum(pbar, 1.0) * CPD)) * (
            (1.0 + x1) / (1.0 + (0.622 * LVOCP / tbar) * x1)
        )
        tsat_l = jnp.maximum(tbase_in - dp * dtdp, 150.0)
        qad_l = _qsat_radm(_esat_radm(tsat_l), p_l)

        hit_unstable = (~isound_cur) & (tsat_l > ta_l)
        hit_top = isound_cur & (tsat_l < ta_l)

        isound_next = jnp.where(in_loop, isound_cur | hit_unstable, isound_cur)
        found_next = jnp.where(in_loop, found_top | hit_top, found_top)
        cltop_next = jnp.where(in_loop & hit_top, l_i - 1, cltop_cur)
        tbase_next = jnp.where(in_loop, tsat_l, tbase_prev)

        return (tbase_next, isound_next, found_next, cltop_next), (
            jnp.where(in_loop, tsat_l, ta_l),
            jnp.where(in_loop, qad_l, 0.0),
        )

    (_, isound, found_top, cltop_ad), (tsat, qad) = jax.lax.scan(
        _adiabat_scan,
        (tlcl, jnp.asarray(False), jnp.asarray(False), jnp.int32(nz - 2)),
        (lay_idx, pres_pa, pres_prev, ta),
    )
    cltop_ustbl = jnp.where(found_top, cltop_ad, jnp.int32(nz - 2))

    # 5. Stable cloud top (ISOUND == 0, ICLDTYPE == 1) (convcld_acm.F L1202-1223)
    rlh_all = qv / _qsat_radm(_esat_radm(ta), pres_pa)
    stable_stop = (lay_idx >= clbase + 1) & ((pres_pa <= 60000.0) | (rlh_all < 0.65))
    cltop_stable = jnp.where(
        jnp.any(stable_stop),
        jnp.argmax(stable_stop).astype(jnp.int32) - 1,
        jnp.int32(nz - 2),
    )
    cltop_init = jnp.where(isound, cltop_ustbl, cltop_stable)

    # 6. Non-precipitating (ICLDTYPE == 2) existence, depth cap, and Sundqvist FRAC (L1233-1299)
    zh_base = zh[clbase]
    within_3000 = (lay_idx >= clbase) & (lay_idx <= cltop_init) & ((zh - zh_base) <= 3000.0)
    # Largest layer index satisfying within_3000
    cltop_pfw = jnp.max(jnp.where(within_3000, lay_idx, clbase))
    cltop_np = jnp.where(cltop_init == clbase, cltop_init, cltop_pfw)
    cltop_np = jnp.where(isound, jnp.minimum(cltop_np, cltop_ustbl), cltop_np)

    cltop = jnp.where(is_raining, cltop_init, cltop_np)

    xkm = dx1_m / 1000.0
    rcritw = 0.879 + jnp.sqrt(1.0 / (100.0 + xkm * xkm))
    rcritl = 0.839 + jnp.sqrt(1.0 / (50.0 + 0.5 * xkm * xkm * xkm))
    rcrit = jnp.where(lwmask == 1.0, rcritl, rcritw)

    rlhsrc = jnp.minimum(1.0, qv[srclay] / _qsat_radm(_esat_radm(ta[srclay]), pres_pa[srclay]))
    sq_arg = (1.0 - rlhsrc) / jnp.maximum(1.0 - rcrit, 1.0e-12)
    sq_pos = sq_arg > 0.0
    frac_np_raw = jnp.where(
        rlhsrc >= rcrit,
        1.0 - jnp.where(sq_pos, jnp.sqrt(jnp.where(sq_pos, sq_arg, 1.0)), 0.0),
        0.0,
    )
    frac_np = jnp.clip(frac_np_raw, 0.0, 0.95)

    np_exists = isound & (zlcl <= pbl) & (frac_np >= 0.01)
    stage1_exists = jnp.where(is_raining, jnp.asarray(True), np_exists) & (cltop >= clbase)

    # 7. Warner profile & Walcek 12-iteration entrainment bisection (L1440-1610)
    # Note: FSIDE(LAY) == 1.0 for all branches in CMAQ convcld_acm.F L1417-1435,
    # so QENT = QVL(LAY) and TENT = TAL(LAY).
    wl = 0.7 * jnp.exp((pres_pa - plcl) * 0.000125) + 0.2
    p1_base = 0.5 * (pres_pa[clbase] + pres_pa[jnp.maximum(clbase - 1, 0)])
    p2_base = 0.5 * (pres_pa[jnp.minimum(clbase + 1, nz - 1)] + pres_pa[clbase])
    p3_base = 0.5 * (p2_base + plcl)
    wl_base_adj = 0.7 * jnp.exp((p3_base - plcl) * 0.000125) + 0.2
    wl = jnp.where((lay_idx == clbase) & (plcl < p1_base), wl_base_adj, wl)

    qwat_cld = jnp.maximum(wl * (qmax - qad), 1.0e-20)
    qdif = qv - qmax
    qdif_safe = jnp.where(qdif == 0.0, 1.0e-10, qdif)

    def _entrain_residual(temp_v: jax.Array, f_lo: float, f_hi: float) -> tuple[jax.Array, jax.Array]:
        f_v = jnp.clip((_qsat_radm(_esat_radm(temp_v), pres_pa) + qwat_cld - qmax) / qdif_safe, f_lo, f_hi)
        ti = tsat * (1.0 - f_v) + ta * f_v
        dql = (qmax - qad) * (1.0 - f_v - wl)
        dqi = jnp.where(
            temp_v <= 255.15,
            qwat_cld,
            jnp.where(temp_v < 273.15, -qwat_cld * (temp_v - 273.15) / 18.0, 0.0),
        )
        res = CPD * (temp_v - ti) + LV0 * dql + LF0 * dqi
        return res, f_v

    tempa0 = tsat - 20.0
    tempb0 = tsat + 10.0
    fa_vec, _ = _entrain_residual(tempa0, 0.0, 1.0)

    def _bisect_body(_i: int, carry):
        ta_lo, tb_hi, _tc, _fv = carry
        tc = 0.5 * (ta_lo + tb_hi)
        fb_vec, f_vec = _entrain_residual(tc, 0.01, 0.99)
        ftst = fa_vec * fb_vec
        ta_next = jnp.where(ftst <= 0.0, ta_lo, tc)
        tb_next = jnp.where(ftst <= 0.0, tc, tb_hi)
        return (ta_next, tb_next, tc, f_vec)

    _, _, tempc_fin, f_ent = jax.lax.fori_loop(
        0,
        _ENTRAIN_BISECT_ITERS,
        _bisect_body,
        (tempa0, tempb0, 0.5 * (tempa0 + tempb0), jnp.full((nz,), 0.5, dtype=jnp.float64)),
    )

    tcld_cld = jnp.maximum(tempc_fin, 150.0)
    qice_cld = jnp.where(
        tcld_cld <= 255.15,
        qwat_cld,
        jnp.where(tcld_cld < 273.15, -qwat_cld * (tcld_cld - 273.15) / 18.0, 0.0),
    )
    qlqd_cld = qwat_cld - qice_cld
    rhoair_cld = pres_pa / (RDGAS * tcld_cld)
    lwc_cld = jnp.maximum(5.0e-6, qlqd_cld * rhoair_cld)
    twc_cld = qwat_cld * rhoair_cld

    in_cld = (lay_idx >= clbase) & (lay_idx <= cltop)
    in_cld_f = in_cld.astype(jnp.float64)

    tbarc_cld = jnp.sum(in_cld_f * tcld_cld * dzzl * lwc_cld)
    pbarc_cld = jnp.sum(in_cld_f * pres_pa * dzzl * lwc_cld)
    wcbar_cld = jnp.sum(in_cld_f * dzzl * lwc_cld)
    wtbar_cld = jnp.sum(in_cld_f * dzzl * twc_cld)
    cthk_cld = jnp.sum(in_cld_f * dzzl)

    t1_cld = jnp.maximum(tcld_cld, ta)
    qvc_cld = _qsat_radm(_esat_radm(t1_cld), pres_pa)
    qxs_cld = jnp.sum(in_cld_f * (qwat_cld + qvc_cld - qv) * rhoair_cld * dzzl)

    # 8. Raining vs. non-raining PRATE1, FRAC, and below-cloud rainwater (L1616-1684)
    prate_rain = jnp.where(is_raining, rain, 1.0)
    prate1_p1 = STORME * qxs_cld * 3600.0 / TCLIFE
    cap1 = prate1_p1 <= 1.001 * prate_rain
    frac_p1 = jnp.where(cap1, 0.999, prate_rain / jnp.where(cap1, 1.0, prate1_p1))
    rain_p1_ok = frac_p1 >= 0.01

    frac_p1_safe = jnp.where(is_raining & rain_p1_ok, frac_p1, 1.0)
    twc_bc = (0.067 * (prate_rain ** 0.846)) / (frac_p1_safe * 1000.0)
    below_cld = lay_idx < clbase
    below_f = below_cld.astype(jnp.float64)

    rhoair_bc = pres_pa / (RDGAS * ta)
    qwat_bc = twc_bc / rhoair_bc
    qice_bc = jnp.where(
        ta <= 255.15,
        qwat_bc,
        jnp.where(ta < 273.15, -qwat_bc * (ta - 273.15) / 18.0, 0.0),
    )
    qlqd_bc = qwat_bc - qice_bc
    lwc_bc = jnp.maximum(5.0e-6, qlqd_bc * rhoair_bc)

    pbarc_r = pbarc_cld + jnp.sum(below_f * pres_pa * dzzl * lwc_bc)
    tbarc_r = tbarc_cld + jnp.sum(below_f * ta * dzzl * lwc_bc)
    wcbar_r = wcbar_cld + jnp.sum(below_f * dzzl * lwc_bc)
    wtbar_r = wtbar_cld + jnp.sum(below_f * dzzl * twc_bc)
    cthk_r = cthk_cld + jnp.sum(below_f * dzzl)
    qxs_r = qxs_cld + jnp.sum(below_f * qwat_bc * rhoair_bc * dzzl)

    prate1_p2 = STORME * qxs_r * 3600.0 / TCLIFE
    cap2 = prate1_p2 <= 1.001 * prate_rain
    frac_p2 = jnp.where(cap2, 0.999, prate_rain / jnp.where(cap2, 1.0, prate1_p2))
    prate1_r = jnp.where(cap2, prate_rain / 0.999, prate1_p2)
    rain_ok = rain_p1_ok & (frac_p2 >= 0.01)

    # Combine raining (ICLDTYPE=1) and non-raining (ICLDTYPE=2)
    cloud_active = stage1_exists & jnp.where(is_raining, rain_ok, jnp.asarray(True))
    frac = jnp.where(is_raining, frac_p2, frac_np)
    prate1 = jnp.where(is_raining, prate1_r, 1.0e-30)

    tbarc_sum = jnp.where(is_raining, tbarc_r, tbarc_cld)
    pbarc_sum = jnp.where(is_raining, pbarc_r, pbarc_cld)
    wcbar_sum = jnp.maximum(jnp.where(is_raining, wcbar_r, wcbar_cld), 1.0e-30)
    wtbar_sum = jnp.maximum(jnp.where(is_raining, wtbar_r, wtbar_cld), 1.0e-30)
    cthk_tot = jnp.maximum(jnp.where(is_raining, cthk_r, cthk_cld), 1.0e-30)

    tbarc = tbarc_sum / wcbar_sum
    pbarc = pbarc_sum / wcbar_sum
    wcbar = wcbar_sum / cthk_tot
    wtbar = wtbar_sum / cthk_tot

    # Matching convcld_acm.F L1608 + L1819: AIRM always sums RHOM2 over 0..cltop (both ICLDTYPE 1 & 2)
    airm = jnp.maximum(jnp.sum(jnp.where(lay_idx <= cltop, rhom2, 0.0)), 1.0e-30)

    # Stephens (1978) subgrid cloud transmissivity (convcld_acm.F L1926-1947)
    strns = _stephens_transmissivity(wtbar * cthk_tot * 1000.0, frac=frac)
    subtrans_0 = jnp.where(cloud_active & is_raining, strns, 1.0)
    subtrans_1 = jnp.where(cloud_active & (~is_raining), strns, 1.0)
    subtrans = jnp.stack([subtrans_0, subtrans_1], axis=-1)

    return _ConvCloudDiag(
        cloud_active=cloud_active,
        is_raining=is_raining,
        clbase=clbase,
        cltop=cltop,
        frac=frac,
        prate1=prate1,
        f_ent=f_ent,
        densl=densl,
        rhom2=rhom2,
        tbarc=tbarc,
        pbarc=pbarc,
        wcbar=wcbar,
        wtbar=wtbar,
        cthk=cthk_tot,
        airm=airm,
        subtrans=subtrans,
        qlqd_cld=qlqd_cld,
        qice_cld=qice_cld,
        qlqd_bc=qlqd_bc,
        qice_bc=qice_bc,
    )


def compute_acm_cloud_props_column(
    ta: jax.Array,
    pres_pa: jax.Array,
    qv: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    pbl: jax.Array,
    rc_cm: jax.Array,
    lwmask: jax.Array,
    dx1_m: jax.Array | float,
    metstep_hr: jax.Array | float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute subgrid ACM convective cloud hydrometeors for one column (`concld_prop_acm.F`).

    Implements ``CONVCLD_PROP_ACM`` + ``PHOT_MET_DATA.F:CAPTURE_ACM_CLOUD`` without
    chemical/aqueous mixing, returning layer-resolved ``ACM_QC/QI/QR/QG`` and
    cloud fractions for inline ``PHOT`` two-pass radiative transfer.

    Args:
        ta: Air temperature (bottom-up), shape ``(nz,)`` ``[K]``.
        pres_pa: Air pressure (bottom-up), shape ``(nz,)`` ``[Pa]``.
        qv: Water vapor mixing ratio (bottom-up), shape ``(nz,)`` ``[kg kg^-1]``.
        zf: Full-level heights AGL (bottom-up), shape ``(nz,)`` ``[m]``.
        zh: Half-level heights AGL (bottom-up), shape ``(nz,)`` ``[m]``.
        pbl: Planetary boundary layer height, shape ``()`` ``[m]``.
        rc_cm: Convective precipitation accumulation over ``metstep_hr``, shape ``()`` ``[cm]``.
        lwmask: Land/water mask (``1.0`` = land, ``0.0`` = water), shape ``()`` ``[1]``.
        dx1_m: Horizontal grid spacing, shape ``()`` ``[m]``.
        metstep_hr: Meteorology precipitation accumulation interval, shape ``()`` ``[hr]``.

    Returns:
        Tuple ``(acm_clouds, acm_cfrac, acm_qc, acm_qi, acm_qr, acm_qg)``:
            - ``acm_clouds``: ``()`` ``[1]`` column subgrid cloud fraction.
            - ``acm_cfrac``: ``(nz,)`` ``[1]`` layer subgrid cloud fraction.
            - ``acm_qc``, ``acm_qi``, ``acm_qr``, ``acm_qg``: ``(nz,)`` ``[kg kg^-1]``.
    """
    cldmin = 1.0e-20
    diag = _diagnose_convcld_column(
        jnp.asarray(ta, dtype=jnp.float64),
        jnp.asarray(pres_pa, dtype=jnp.float64),
        jnp.asarray(qv, dtype=jnp.float64),
        jnp.asarray(zf, dtype=jnp.float64),
        jnp.asarray(zh, dtype=jnp.float64),
        jnp.asarray(pbl, dtype=jnp.float64),
        jnp.asarray(rc_cm, dtype=jnp.float64),
        jnp.asarray(lwmask, dtype=jnp.float64),
        jnp.asarray(dx1_m, dtype=jnp.float64),
        jnp.asarray(metstep_hr, dtype=jnp.float64),
    )
    nz = ta.shape[0]
    lay_idx = jnp.arange(nz, dtype=jnp.int32)
    in_cld = (lay_idx >= diag.clbase) & (lay_idx <= diag.cltop)
    below_cld = (lay_idx < diag.clbase) & diag.is_raining

    # Match CAPTURE_ACM_CLOUD (PHOT_MET_DATA.F L1128-1143)
    in_ok = diag.cloud_active & in_cld & ((diag.qlqd_cld + diag.qice_cld) >= cldmin)
    bc_ok = diag.cloud_active & below_cld & ((diag.qlqd_bc + diag.qice_bc) >= cldmin)

    acm_clouds = jnp.where(diag.cloud_active, diag.frac, 0.0)
    acm_cfrac = jnp.where(in_ok | bc_ok, diag.frac, 0.0)
    acm_qc = jnp.where(in_ok, diag.qlqd_cld, 0.0)
    acm_qi = jnp.where(in_ok, diag.qice_cld, 0.0)
    acm_qr = jnp.where(bc_ok, diag.qlqd_bc, 0.0)
    acm_qg = jnp.where(bc_ok, diag.qice_bc, 0.0)
    return acm_clouds, acm_cfrac, acm_qc, acm_qi, acm_qr, acm_qg


def compute_acm_cloud_props_3d(
    temp: jax.Array,
    pres: jax.Array,
    h2o: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    pbl: jax.Array,
    cloud_met: CloudMet3D,
    dx1_m: jax.Array | float,
) -> AcmCloudProps3D:
    """Vectorized 3D subgrid convective cloud properties (`concld_prop_acm.F`).

    Args:
        temp: Air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres: Air pressure, shape ``(nz, ny, nx)`` ``[atm]``.
        h2o: Water vapor mixing ratio, shape ``(nz, ny, nx)`` ``[ppmV]``.
        zf: Full-level heights AGL, shape ``(nz, ny, nx)`` ``[m]``.
        zh: Half-level heights AGL, shape ``(nz, ny, nx)`` ``[m]``.
        pbl: Planetary boundary layer height, shape ``(ny, nx)`` ``[m]``.
        cloud_met: :class:`CloudMet3D` providing ``rc [cm]``, ``lwmask [1]``,
            and ``metstep_hr [hr]``.
        dx1_m: Horizontal grid spacing, shape ``()`` ``[m]``.

    Returns:
        :class:`AcmCloudProps3D` with ``acm_clouds: (ny, nx)`` and
        ``acm_cfrac/acm_qc/acm_qi/acm_qr/acm_qg: (nz, ny, nx)``.
    """
    ta = jnp.asarray(temp, dtype=jnp.float64)
    pres_pa = jnp.asarray(pres, dtype=jnp.float64) * STDATMPA
    qv = jnp.maximum(jnp.asarray(h2o, dtype=jnp.float64), 0.0) * (1.0e-6 * MVOMA)
    zf_arr = jnp.asarray(zf, dtype=jnp.float64)
    zh_arr = jnp.asarray(zh, dtype=jnp.float64)
    pbl_arr = jnp.asarray(pbl, dtype=jnp.float64)
    rc_arr = jnp.asarray(cloud_met.rc, dtype=jnp.float64)
    lw_arr = jnp.asarray(cloud_met.lwmask, dtype=jnp.float64)
    dx1_arr = jnp.asarray(dx1_m, dtype=jnp.float64)
    mstep_arr = jnp.asarray(cloud_met.metstep_hr, dtype=jnp.float64)

    def _col(ta_c, p_c, qv_c, zf_c, zh_c, pbl_c, rc_c, lw_c):
        return compute_acm_cloud_props_column(
            ta_c, p_c, qv_c, zf_c, zh_c, pbl_c, rc_c, lw_c, dx1_arr, mstep_arr
        )

    vmapped = jax.vmap(
        jax.vmap(
            _col,
            in_axes=(1, 1, 1, 1, 1, 0, 0, 0),
            out_axes=(0, 1, 1, 1, 1, 1),
        ),
        in_axes=(1, 1, 1, 1, 1, 0, 0, 0),
        out_axes=(0, 1, 1, 1, 1, 1),
    )
    acm_clouds, acm_cfrac, acm_qc, acm_qi, acm_qr, acm_qg = vmapped(
        ta, pres_pa, qv, zf_arr, zh_arr, pbl_arr, rc_arr, lw_arr
    )
    return AcmCloudProps3D(
        acm_clouds=acm_clouds,
        acm_cfrac=acm_cfrac,
        acm_qc=acm_qc,
        acm_qi=acm_qi,
        acm_qr=acm_qr,
        acm_qg=acm_qg,
    )


def _convcld_prep_acm_column(
    table: AqDataTable,
    cgrd: jax.Array,
    diag: _ConvCloudDiag,
    dt_sec: jax.Array,
) -> tuple[jax.Array, ...]:
    """Prepare column floors, below-cloud mean ``CBASE0``, and ``ACMCLD`` inputs.

    Args:
        table: :class:`AqDataTable`.
        cgrd: Column CGRID concentrations, shape ``(nz, n_cgrid)`` ``[mol mol_air^-1]``.
        diag: Diagnosed :class:`_ConvCloudDiag` for one column.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.

    Returns:
        Tuple ``(below_cld, in_cld, concminl, conc, cbase0, dzh, frac_safe, dt_acm)``.
    """
    nz, _n_cgrid = cgrd.shape
    lay_idx = jnp.arange(nz, dtype=jnp.int32)
    below_cld = lay_idx < diag.clbase
    in_cld = (lay_idx >= diag.clbase) & (lay_idx <= diag.cltop)

    # Minimum concentration floors CONCMINL (convcld_acm.F L972-996)
    ae_min = table.ae_concmin[None, :] / diag.densl[:, None]  # (nz, n_ae)
    concminl = jnp.concatenate(
        [
            jnp.full((nz, table.n_gc), 1.0e-25, dtype=jnp.float64),
            ae_min,
            jnp.full((nz, table.n_nr), 1.0e-25, dtype=jnp.float64),
        ],
        axis=-1,
    )
    conc = jnp.maximum(cgrd, concminl)

    # Below-cloud air & pollutant average CBASE0 (convcld_acm.F L1334-1372)
    airmb0 = jnp.maximum(jnp.sum(jnp.where(below_cld, diag.rhom2, 0.0)), 1.0e-30)
    bmol = jnp.sum(jnp.where(below_cld[:, None], conc * diag.rhom2[:, None], 0.0), axis=0)
    cbase0 = bmol / airmb0  # (n_cgrid,)

    # ACM convective mixing inputs (convcld_acm.F L1710-1746)
    kb = jnp.maximum(diag.clbase - 1, 0)
    dzh = jnp.where(lay_idx == kb, airmb0, diag.rhom2)
    frac_safe = jnp.where(diag.cloud_active, diag.frac, 0.5)
    dt_acm = jnp.where(diag.cloud_active, dt_sec, 0.0)
    return below_cld, in_cld, concminl, conc, cbase0, dzh, frac_safe, dt_acm


def _convcld_post_acm_column(
    diag: _ConvCloudDiag,
    below_cld: jax.Array,
    in_cld: jax.Array,
    conc: jax.Array,
    cbase0: jax.Array,
    frac_safe: jax.Array,
    ccr: jax.Array,
    cbasef: jax.Array,
    dt_sec: jax.Array,
) -> tuple[jax.Array, ...]:
    """Compute in-cloud/below-cloud ``PCLD``, column-mean ``POLC``, and sanitized SCAV/AQ inputs."""
    # In-cloud & below-cloud parcel concentrations PCLD and column-mean POLC (L1761-1955)
    # Note: FSIDE(LAY) == 1.0 across all branches in convcld_acm.F
    pcld_cld_raw = diag.f_ent[:, None] * conc + (1.0 - diag.f_ent[:, None]) * cbase0[None, :]
    pcld_cld = jnp.minimum(pcld_cld_raw, ccr / frac_safe)

    bcldwt = jnp.where(
        cbase0[None, :] > 0.0,
        conc / jnp.maximum(cbase0[None, :], 1.0e-30),
        1.0,
    )
    pcld_bc = bcldwt * cbasef[None, :]
    pcld = jnp.where(in_cld[:, None], pcld_cld, jnp.where(below_cld[:, None], pcld_bc, 0.0))

    polc_cld = jnp.sum(jnp.where(in_cld[:, None], pcld_cld * diag.rhom2[:, None], 0.0), axis=0)
    polc_bc = jnp.sum(jnp.where(below_cld[:, None], pcld_bc * diag.rhom2[:, None], 0.0), axis=0)
    polc_tot = polc_cld + jnp.where(diag.is_raining, polc_bc, 0.0)
    polc = polc_tot / diag.airm

    # Cloud thickness CTHK1 for SCAVWDEP/AQ_MAP (convcld_acm.F L1969-1971)
    arpres = diag.pbarc / STDATMPA
    rtch = (MOLVOL / STDTEMP) * diag.tbarc
    cthk1 = diag.airm * rtch / (jnp.maximum(arpres, 1.0e-12) * 1000.0)

    # Sanitize inactive columns for AD-safe SCAVWDEP + AQ_MAP
    wcbar_s = jnp.where(diag.cloud_active, diag.wcbar, 1.0e-4)
    wtbar_s = jnp.where(diag.cloud_active, diag.wtbar, 1.0e-4)
    tbarc_s = jnp.where(diag.cloud_active, diag.tbarc, 280.0)
    pbarc_s = jnp.where(diag.cloud_active, diag.pbarc, 85000.0)
    cthk1_s = jnp.where(diag.cloud_active, cthk1, 1000.0)
    airm_s = jnp.where(diag.cloud_active, diag.airm, 40000.0)
    prate_s = jnp.where(diag.cloud_active, diag.prate1, 0.0)
    tau_scav = jnp.where(diag.cloud_active, dt_sec, 0.0)

    aq_active = diag.cloud_active & (diag.wcbar > 1.0e-5)
    tau_aq = jnp.where(aq_active, dt_sec, 0.0)
    wcbar_aq = jnp.where(aq_active, diag.wcbar, 1.0e-4)
    wtbar_aq = jnp.where(aq_active, diag.wtbar, 1.0e-4)
    prate_aq = jnp.where(aq_active, diag.prate1, 0.0)
    return (
        pcld,
        polc,
        tbarc_s,
        pbarc_s,
        wcbar_s,
        wtbar_s,
        cthk1_s,
        airm_s,
        prate_s,
        tau_scav,
        wcbar_aq,
        wtbar_aq,
        prate_aq,
        tau_aq,
        aq_active,
    )


def _convcld_pre_aq_column(
    table: AqDataTable,
    cgrd: jax.Array,
    diag: _ConvCloudDiag,
    dt_sec: jax.Array,
    *,
    acm_max_substeps: int = 128,
    acm_f32_substep: bool = False,
) -> tuple[jax.Array, ...]:
    """Stage 2a of ``convcld_acm.F``: ACM mixing, ``PCLD``/``POLC``, and ``scavwdep``."""
    below_cld, in_cld, concminl, conc, cbase0, dzh, frac_safe, dt_acm = (
        _convcld_prep_acm_column(table, cgrd, diag, dt_sec)
    )
    ccr, cbasef = acmcld_column(
        diag.f_ent,
        conc,
        dzh,
        cbase0,
        diag.clbase,
        diag.cltop,
        frac_safe,
        TCLIFE,
        dt_acm,
        max_substeps=acm_max_substeps,
        f32_substep=acm_f32_substep,
    )
    (
        pcld,
        polc,
        tbarc_s,
        pbarc_s,
        wcbar_s,
        wtbar_s,
        cthk1_s,
        airm_s,
        prate_s,
        tau_scav,
        wcbar_aq,
        wtbar_aq,
        prate_aq,
        tau_aq,
        aq_active,
    ) = _convcld_post_acm_column(
        diag, below_cld, in_cld, conc, cbase0, frac_safe, ccr, cbasef, dt_sec
    )
    scav_res = scavwdep(
        table,
        polc,
        tbarc_s,
        pbarc_s,
        wcbar_s,
        wtbar_s,
        cthk1_s,
        airm_s,
        prate_s,
        tau_scav,
    )
    return (
        below_cld,
        in_cld,
        concminl,
        frac_safe,
        ccr,
        pcld,
        polc,
        tbarc_s,
        pbarc_s,
        wcbar_aq,
        wtbar_aq,
        cthk1_s,
        airm_s,
        prate_aq,
        tau_aq,
        aq_active,
        scav_res.cend,
        scav_res.remov,
        scav_res.alfa0,
        scav_res.alfa2,
        scav_res.alfa3,
    )


def _convcld_post_aq_column(
    table: AqDataTable,
    cgrd: jax.Array,
    diag: _ConvCloudDiag,
    below_cld: jax.Array,
    in_cld: jax.Array,
    concminl: jax.Array,
    frac_safe: jax.Array,
    ccr: jax.Array,
    pcld: jax.Array,
    polc: jax.Array,
    aq_active: jax.Array,
    scav_cend: jax.Array,
    scav_remov: jax.Array,
    aq_cend: jax.Array,
    aq_remov: jax.Array,
    aq_remov_ac: jax.Array,
    aq_converged: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Stage 2b of ``convcld_acm.F``: post-AQ wet deposition and ``CGRD`` update."""
    cend = jnp.where(aq_active, aq_cend, scav_cend)
    remov = jnp.where(aq_active, aq_remov, scav_remov)
    remov_ac = jnp.where(aq_active, aq_remov_ac, 0.0)

    # Wet deposition (convcld_acm.F L2150-2204): species weighted by FRAC, REMOVAC NOT weighted by FRAC
    dep_conv = jnp.where(table.cgrid_is_num_srf, M2PHA, table.cgrid_mw * M2PHA_OVER_GPKG)
    conv_dep = jnp.where(diag.cloud_active, remov * dep_conv * frac_safe, 0.0)
    hp_dep = jnp.where(diag.cloud_active, remov_ac, 0.0)

    # Concentration updates below cloud & inside cloud (convcld_acm.F L2228-2363)
    incloud_all = pcld * cend[None, :] / jnp.maximum(polc[None, :], concminl)
    cgrd_bc_rain = frac_safe * incloud_all + (1.0 - frac_safe) * pcld
    cgrd_bc = jnp.where(diag.is_raining, cgrd_bc_rain, pcld)

    outcloud_cld = jnp.maximum(
        (ccr - frac_safe * pcld) / jnp.maximum(1.0 - frac_safe, 1.0e-12),
        concminl,
    )
    cgrd_cld = frac_safe * incloud_all + (1.0 - frac_safe) * outcloud_cld

    cgrd_updated = jnp.where(
        below_cld[:, None],
        cgrd_bc,
        jnp.where(in_cld[:, None], cgrd_cld, cgrd),
    )
    cgrd_out = jnp.where(diag.cloud_active, cgrd_updated, cgrd)
    conv_ok = jnp.where(aq_active, aq_converged, True)
    return cgrd_out, conv_dep, hp_dep, conv_ok


def _apply_convcld_column(
    table: AqDataTable,
    cgrd: jax.Array,
    diag: _ConvCloudDiag,
    cosz: jax.Array,
    dt_sec: jax.Array,
    *,
    acm_max_substeps: int = 128,
    acm_f32_substep: bool = False,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    check_convergence: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Stage 2 of ``convcld_acm.F``: ACM mixing, ``scavwdep``, ``aq_map_step``, and ``CGRD`` update."""
    (
        below_cld,
        in_cld,
        concminl,
        frac_safe,
        ccr,
        pcld,
        polc,
        tbarc_s,
        pbarc_s,
        wcbar_aq,
        wtbar_aq,
        cthk1_s,
        airm_s,
        prate_aq,
        tau_aq,
        aq_active,
        scav_cend,
        scav_remov,
        alfa0,
        alfa2,
        alfa3,
    ) = _convcld_pre_aq_column(
        table,
        cgrd,
        diag,
        dt_sec,
        acm_max_substeps=acm_max_substeps,
        acm_f32_substep=acm_f32_substep,
    )
    aq_res = aq_map_step(
        table,
        polc,
        scav_cend,
        scav_remov,
        tbarc_s,
        pbarc_s,
        wcbar_aq,
        wtbar_aq,
        cthk1_s,
        airm_s,
        prate_aq,
        tau_aq,
        alfa0,
        alfa2,
        alfa3,
        cosz,
        max_substeps=aqchem_max_substeps,
        smooth_ph=aqchem_smooth_ph,
        check_convergence=check_convergence,
    )
    return _convcld_post_aq_column(
        table,
        cgrd,
        diag,
        below_cld,
        in_cld,
        concminl,
        frac_safe,
        ccr,
        pcld,
        polc,
        aq_active,
        scav_cend,
        scav_remov,
        aq_res.cend,
        aq_res.remov,
        aq_res.remov_ac,
        aq_res.converged,
    )


def convcld_acm_column(
    table: AqDataTable,
    cgrd: jax.Array,
    ta: jax.Array,
    pres_pa: jax.Array,
    qv: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    pbl: float | jax.Array,
    rc_cm: float | jax.Array,
    lwmask: float | jax.Array,
    cosz: float | jax.Array,
    dx1_m: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    metstep_hr: float | jax.Array = 1.0,
    acm_max_substeps: int = 128,
    acm_f32_substep: bool = False,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    check_convergence: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run CMAQ ``convcld_acm.F`` subgrid convective clouds on a single column.

    Args:
        table: :class:`AqDataTable`.
        cgrd: Column CGRID concentrations, shape ``(nz, n_cgrid)`` ``[mol mol_air^-1]``.
        ta: Air temperature, shape ``(nz,)`` ``[K]``.
        pres_pa: Air pressure, shape ``(nz,)`` ``[Pa]``.
        qv: Specific humidity, shape ``(nz,)`` ``[kg kg^-1]``.
        zf: Full-level (layer-top) heights, shape ``(nz,)`` ``[m]``.
        zh: Half-level (layer-midpoint) heights, shape ``(nz,)`` ``[m]``.
        pbl: Planetary boundary layer height, shape ``()`` ``[m]``.
        rc_cm: Convective accumulated rainfall over ``metstep_hr``, shape ``()`` ``[cm]``.
        lwmask: Land/water mask (``1.0`` = land, ``0.0`` = water), shape ``()`` ``[1]``.
        cosz: Cosine of solar zenith angle, shape ``()`` ``[1]``.
        dx1_m: Horizontal grid spacing, shape ``()`` ``[m]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.
        metstep_hr: Met precipitation interval, shape ``()`` ``[hr]`` (default ``1.0``).
        acm_max_substeps: Bounded substep cap in :func:`acmcld_column`.
        acm_f32_substep: Emulate ``acmcld.f`` L179 float32 truncation (default ``False``).
        aqchem_max_substeps: Bounded ``I20C`` kinetic substeps in :func:`aqchem`.
        aqchem_smooth_ph: Use smooth coupled pH solver for exact 1st/2nd-order AD.
        check_convergence: Forwarded to :func:`aq_map_step`.

    Returns:
        Tuple ``(cgrd_out, conv_dep, hp_dep, subtrans, converged)``:
        - ``cgrd_out``: ``(nz, n_cgrid)`` post-cloud CGRID concentrations.
        - ``conv_dep``: ``(n_cgrid,)`` convective wet deposition ``[kg ha^-1 / # ha^-1 / m^2 ha^-1]``.
        - ``hp_dep``: ``()`` ``H+`` wet deposition ``[mm mol L^-1]``.
        - ``subtrans``: ``(2,)`` subgrid cloud transmissivity ``(precip, non-precip)`` ``[1]``.
        - ``converged``: ``()`` ``[bool]``.
    """
    diag = _diagnose_convcld_column(
        jnp.asarray(ta, dtype=jnp.float64),
        jnp.asarray(pres_pa, dtype=jnp.float64),
        jnp.asarray(qv, dtype=jnp.float64),
        jnp.asarray(zf, dtype=jnp.float64),
        jnp.asarray(zh, dtype=jnp.float64),
        jnp.asarray(pbl, dtype=jnp.float64),
        jnp.asarray(rc_cm, dtype=jnp.float64),
        jnp.asarray(lwmask, dtype=jnp.float64),
        jnp.asarray(dx1_m, dtype=jnp.float64),
        jnp.asarray(metstep_hr, dtype=jnp.float64),
    )
    cgrd_out, conv_dep, hp_dep, conv_ok = _apply_convcld_column(
        table,
        jnp.asarray(cgrd, dtype=jnp.float64),
        diag,
        jnp.asarray(cosz, dtype=jnp.float64),
        jnp.asarray(dt_sec, dtype=jnp.float64),
        acm_max_substeps=acm_max_substeps,
        acm_f32_substep=acm_f32_substep,
        aqchem_max_substeps=aqchem_max_substeps,
        aqchem_smooth_ph=aqchem_smooth_ph,
        check_convergence=check_convergence,
    )
    return cgrd_out, conv_dep, hp_dep, diag.subtrans, conv_ok


# ---------------------------------------------------------------------------
# 4. CLDPROC_3D_STEP (cldproc_acm.F): Active-Cell / Active-Column Packed 3D Driver
# ---------------------------------------------------------------------------
def _rescld_packed_3d(
    table: AqDataTable,
    cgrd0: jax.Array,
    ta: jax.Array,
    pres_pa: jax.Array,
    dens: jax.Array,
    zf: jax.Array,
    qc: jax.Array,
    qi: jax.Array,
    qr: jax.Array,
    qs: jax.Array,
    qg: jax.Array,
    rn_cm: jax.Array,
    cosz: jax.Array,
    dt_sec: jax.Array,
    metstep_hr: jax.Array,
    *,
    batch_size: int,
    checkpoint_chunks: bool = False,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    check_convergence: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run CMAQ ``rescld.F`` globally using static-shape active-cell packing.

    Compacts all 3D cells where ``(qcrgcol > 0) & (qc + qr + qg > 5e-5)`` into
    static-size batches of ``batch_size`` via ``jnp.nonzero(..., size=N_3d,
    fill_value=N_3d)``, scans over ``ceil(N_3d / batch_size)`` batches with
    ``jax.lax.cond`` skipping empty tail batches (so zero cells are ever
    dropped even if 100% of the domain is cloudy), and scatters updated cells
    back using ``mode="drop"`` (default ``unique_indices=False`` for duplicate
    out-of-bounds sentinel ``N_3d``).

    Args:
        table: :class:`AqDataTable`.
        cgrd0: Pre-cloud CGRID concentrations, shape ``(nz, ny, nx, n_cgrid)``
            ``[mol mol_air^-1]`` (``#``/``m^2`` per ``mol_air`` for NUM/SRF).
        ta: Air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres_pa: Air pressure, shape ``(nz, ny, nx)`` ``[Pa]``.
        dens: Air mass density, shape ``(nz, ny, nx)`` ``[kg m^-3]``.
        zf: Full-level (layer-top) heights, shape ``(nz, ny, nx)`` ``[m]``.
        qc, qi, qr, qs, qg: Hydrometeor mixing ratios, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        rn_cm: Non-convective accumulated rainfall over ``metstep_hr``, shape ``(ny, nx)`` ``[cm]``.
        cosz: Cosine of solar zenith angle, shape ``(ny, nx)`` ``[1]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.
        metstep_hr: Met precipitation interval, shape ``()`` ``[hr]``.
        batch_size: Static active-cell batch size ``B_res`` (``1 <= B_res <= nz*ny*nx``).
        checkpoint_chunks: If ``True``, also checkpoint the outer scanned batch body.
        aqchem_max_substeps: Bounded ``I20C`` kinetic substep cap in :func:`aqchem`.
        aqchem_smooth_ph: Use smooth coupled pH root for 1st/2nd-order AD.
        check_convergence: Forwarded to :func:`aq_map_step`.

    Returns:
        Tuple ``(cgrd_after_res, res_dep, res_hp, restrans, res_conv)``:
        - ``cgrd_after_res``: ``(nz, ny, nx, n_cgrid)`` post-RESCLD CGRID concentrations.
        - ``res_dep``: ``(ny, nx, n_cgrid)`` resolved wet deposition ``[kg/# /m^2 ha^-1]``.
        - ``res_hp``: ``(ny, nx)`` ``H+`` wet deposition ``[mm mol L^-1]``.
        - ``restrans``: ``(ny, nx)`` resolved cloud transmissivity ``[1]``.
        - ``res_conv``: ``()`` ``[bool]`` convergence flag across all active cells.
    """
    nz, ny, nx, n_cgrid = cgrd0.shape
    n_3d = nz * ny * nx
    n_cols = ny * nx

    dzz = jnp.concatenate([zf[:1], zf[1:] - zf[:-1]], axis=0)  # (nz, ny, nx) [m]
    qc_c = jnp.maximum(qc, 0.0)
    qi_c = jnp.maximum(qi, 0.0)
    qr_c = jnp.maximum(qr, 0.0)
    qs_c = jnp.maximum(qs, 0.0)
    qg_c = jnp.maximum(qg, 0.0)
    rain_res = 10.0 * jnp.maximum(rn_cm, 0.0) / metstep_hr  # (ny, nx) [mm hr^-1]

    mass_dz = dens * dzz
    qcrg = qc_c + qr_c + qg_c
    qcrgcol = jnp.sum(mass_dz * qcrg, axis=0)  # (ny, nx) [kg m^-2]
    qcrisgcol = jnp.sum(mass_dz * (qc_c + qr_c + qi_c + qs_c + qg_c), axis=0)
    qrsgcol = jnp.sum(mass_dz * (qr_c + qs_c + qg_c), axis=0)
    qcicol = jnp.sum(mass_dz * (qc_c + qi_c), axis=0)
    restrans = _stephens_transmissivity(qcicol * 1000.0, frac=1.0)  # (ny, nx) [1]

    # Active mask depends strictly on non-differentiated meteorology -> linear AD gather/scatter
    lay_active_3d = (qcrgcol[None, :, :] > 0.0) & (qcrg > 5.0e-5)  # (nz, ny, nx) [bool]
    active_idx = jnp.nonzero(
        lay_active_3d.reshape((n_3d,)), size=n_3d, fill_value=n_3d
    )[0].astype(jnp.int32)  # (n_3d,) [int32]

    b_res = min(int(batch_size), n_3d)
    n_batches = (n_3d + b_res - 1) // b_res
    n_pad = n_batches * b_res
    pad_len = n_pad - n_3d
    if pad_len > 0:
        active_idx_pad = jnp.pad(active_idx, (0, pad_len), constant_values=n_3d)
    else:
        active_idx_pad = active_idx

    batch_idx = active_idx_pad.reshape((n_batches, b_res))  # (n_batches, b_res)
    batch_valid = batch_idx < n_3d  # (n_batches, b_res) [bool]
    batch_has_work = jnp.any(batch_valid, axis=1)  # (n_batches,) [bool]

    # Flatten views for O(1) gather (closed over by scan; NOT carried in scan state)
    cgrd_flat = cgrd0.reshape((n_3d, n_cgrid))
    ta_flat = ta.reshape((n_3d,))
    pres_flat = pres_pa.reshape((n_3d,))
    dens_flat = dens.reshape((n_3d,))
    dzz_flat = dzz.reshape((n_3d,))
    qc_flat = qc_c.reshape((n_3d,))
    qi_flat = qi_c.reshape((n_3d,))
    qr_flat = qr_c.reshape((n_3d,))
    qs_flat = qs_c.reshape((n_3d,))
    qg_flat = qg_c.reshape((n_3d,))

    rain_flat = rain_res.reshape((n_cols,))
    qcrgcol_flat = qcrgcol.reshape((n_cols,))
    qcrisgcol_flat = qcrisgcol.reshape((n_cols,))
    qrsgcol_flat = qrsgcol.reshape((n_cols,))
    cosz_flat = cosz.reshape((n_cols,))

    # Checkpoint active batch kernel so lax.cond residual union stays compact in grad & jvp(grad)
    @jax.checkpoint
    def _run_res_batch(
        cgrd_src: jax.Array,
        b_idx: jax.Array,
        b_valid: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        safe_i = jnp.where(b_valid, b_idx, 0)
        col_i = safe_i % n_cols
        c_next_b, dep_b, hp_b, conv_b = _rescld_layer_kernel(
            table,
            cgrd_src[safe_i],
            ta_flat[safe_i],
            pres_flat[safe_i],
            dens_flat[safe_i],
            dzz_flat[safe_i],
            qc_flat[safe_i],
            qi_flat[safe_i],
            qr_flat[safe_i],
            qs_flat[safe_i],
            qg_flat[safe_i],
            rain_flat[col_i],
            qcrgcol_flat[col_i],
            qcrisgcol_flat[col_i],
            qrsgcol_flat[col_i],
            cosz_flat[col_i],
            dt_sec,
            valid_mask=b_valid,
            aqchem_max_substeps=aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
            check_convergence=check_convergence,
        )
        return c_next_b, dep_b, hp_b, jnp.all(conv_b)

    def _res_scan_body(carry, xs):
        dep_acc, hp_acc, conv_acc = carry
        b_idx, b_valid, has_work = xs

        def _do_batch(args):
            d_acc, h_acc, c_acc, bi, bv = args
            c_next_b, dep_b, hp_b, ok_b = _run_res_batch(cgrd_flat, bi, bv)
            col_drop = jnp.where(bv, (jnp.where(bv, bi, 0) % n_cols), n_cols)
            # Duplicate col_drop indices (multiple layers in same column + sentinel n_cols):
            # default unique_indices=False with mode="drop" is exact in forward, grad, and jvp(grad).
            d_next = d_acc.at[col_drop].add(dep_b, mode="drop")
            h_next = h_acc.at[col_drop].add(hp_b, mode="drop")
            return (d_next, h_next, c_acc & ok_b), c_next_b

        def _skip_batch(args):
            d_acc, h_acc, c_acc, _bi, _bv = args
            return (d_acc, h_acc, c_acc), jnp.zeros((b_res, n_cgrid), dtype=jnp.float64)

        return jax.lax.cond(
            has_work,
            _do_batch,
            _skip_batch,
            (dep_acc, hp_acc, conv_acc, b_idx, b_valid),
        )

    # Note: _run_res_batch is already wrapped in @jax.checkpoint inside lax.cond so
    # residual memory is bounded to a single batch without redundant double-nested remat.
    _ = checkpoint_chunks

    (res_dep_flat, res_hp_flat, res_conv), c_out_batches = jax.lax.scan(
        _res_scan_body,
        (
            jnp.zeros((n_cols, n_cgrid), dtype=jnp.float64),
            jnp.zeros((n_cols,), dtype=jnp.float64),
            jnp.asarray(True),
        ),
        (batch_idx, batch_valid, batch_has_work),
    )

    # Single scatter back into cgrd_flat; sentinel n_3d entries are dropped cleanly
    # (never pass unique_indices=True because sentinel n_3d is repeated).
    flat_idx = batch_idx.reshape((n_pad,))
    flat_c_out = c_out_batches.reshape((n_pad, n_cgrid))
    cgrd_after_res = cgrd_flat.at[flat_idx].set(flat_c_out, mode="drop").reshape(
        (nz, ny, nx, n_cgrid)
    )
    res_dep = res_dep_flat.reshape((ny, nx, n_cgrid))
    res_hp = res_hp_flat.reshape((ny, nx))
    return cgrd_after_res, res_dep, res_hp, restrans, res_conv


def _convcld_batch(
    table: AqDataTable,
    c_in_cols: jax.Array,
    d_cols: _ConvCloudDiag,
    cz_cols: jax.Array,
    dt_sec: jax.Array,
    *,
    acm_max_substeps: int = 128,
    acm_f32_substep: bool = False,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    check_convergence: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run Stage 2 of ``convcld_acm.F`` on a compact batch of ``B`` columns.

    Uses hoisted :func:`_acmcld_batch` (early-exit on ``step_i < max(nlp)``),
    native batched :func:`scavwdep`, and native batched :func:`aq_map_step`
    (with checkpointed ``jax.lax.cond`` early-exit in :func:`aqchem`).

    Args:
        table: :class:`AqDataTable`.
        c_in_cols: Column CGRID concentrations, shape ``(B, nz, n_cgrid)`` ``[mol mol_air^-1]``.
        d_cols: Batched :class:`_ConvCloudDiag` with leading axis ``B`` (padding slots
            must have ``cloud_active=False``).
        cz_cols: Cosine of solar zenith angle, shape ``(B,)`` ``[1]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.
        acm_max_substeps: Bounded substep cap in :func:`_acmcld_batch`.
        acm_f32_substep: Emulate ``acmcld.f`` L179 float32 substep cast.
        aqchem_max_substeps: Bounded ``I20C`` kinetic substep cap in :func:`aqchem`.
        aqchem_smooth_ph: Use smooth coupled pH root for 1st/2nd-order AD.
        check_convergence: Forwarded to :func:`aq_map_step`.

    Returns:
        Tuple ``(c_out_cols, dep_cols, hp_cols, all_ok)``:
        - ``c_out_cols``: ``(B, nz, n_cgrid)`` post-cloud CGRID concentrations.
        - ``dep_cols``: ``(B, n_cgrid)`` convective wet deposition ``[kg/# /m^2 ha^-1]``.
        - ``hp_cols``: ``(B,)`` ``H+`` wet deposition ``[mm mol L^-1]``.
        - ``all_ok``: ``()`` ``[bool]`` convergence flag across batch.
    """
    (
        below_cld_b,
        in_cld_b,
        concminl_b,
        conc_b,
        cbase0_b,
        dzh_b,
        frac_safe_b,
        dt_acm_b,
    ) = jax.vmap(lambda cc, dc: _convcld_prep_acm_column(table, cc, dc, dt_sec))(
        c_in_cols, d_cols
    )

    ccr_b, cbasef_b = _acmcld_batch(
        d_cols.f_ent,
        conc_b,
        dzh_b,
        cbase0_b,
        d_cols.clbase,
        d_cols.cltop,
        frac_safe_b,
        TCLIFE,
        dt_acm_b,
        max_substeps=acm_max_substeps,
        f32_substep=acm_f32_substep,
    )

    (
        pcld_b,
        polc_b,
        tbarc_s_b,
        pbarc_s_b,
        wcbar_s_b,
        wtbar_s_b,
        cthk1_s_b,
        airm_s_b,
        prate_s_b,
        tau_scav_b,
        wcbar_aq_b,
        wtbar_aq_b,
        prate_aq_b,
        tau_aq_b,
        aq_active_b,
    ) = jax.vmap(
        lambda dc, bc, ic, co, cb0, fs, ccr, cbf: _convcld_post_acm_column(
            dc, bc, ic, co, cb0, fs, ccr, cbf, dt_sec
        )
    )(
        d_cols,
        below_cld_b,
        in_cld_b,
        conc_b,
        cbase0_b,
        frac_safe_b,
        ccr_b,
        cbasef_b,
    )

    scav_res_b = scavwdep(
        table,
        polc_b,
        tbarc_s_b,
        pbarc_s_b,
        wcbar_s_b,
        wtbar_s_b,
        cthk1_s_b,
        airm_s_b,
        prate_s_b,
        tau_scav_b,
    )

    aq_res_b = aq_map_step(
        table,
        polc_b,
        scav_res_b.cend,
        scav_res_b.remov,
        tbarc_s_b,
        pbarc_s_b,
        wcbar_aq_b,
        wtbar_aq_b,
        cthk1_s_b,
        airm_s_b,
        prate_aq_b,
        tau_aq_b,
        scav_res_b.alfa0,
        scav_res_b.alfa2,
        scav_res_b.alfa3,
        cz_cols,
        max_substeps=aqchem_max_substeps,
        smooth_ph=aqchem_smooth_ph,
        check_convergence=check_convergence,
    )

    c_out_c, dep_c, hp_c, ok_c = jax.vmap(
        lambda cc, dc, bc, ic, cm, fs, ccr, pc, po, aa, sc, sr, ac, ar, ah, ok: _convcld_post_aq_column(
            table, cc, dc, bc, ic, cm, fs, ccr, pc, po, aa, sc, sr, ac, ar, ah, ok
        )
    )(
        c_in_cols,
        d_cols,
        below_cld_b,
        in_cld_b,
        concminl_b,
        frac_safe_b,
        ccr_b,
        pcld_b,
        polc_b,
        aq_active_b,
        scav_res_b.cend,
        scav_res_b.remov,
        aq_res_b.cend,
        aq_res_b.remov,
        aq_res_b.remov_ac,
        aq_res_b.converged,
    )
    return c_out_c, dep_c, hp_c, jnp.all(ok_c)


def _convcld_packed_3d(
    table: AqDataTable,
    cgrd_in: jax.Array,
    ta: jax.Array,
    pres_pa: jax.Array,
    qv: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    pbl: jax.Array,
    rc_cm: jax.Array,
    lwmask: jax.Array,
    cosz: jax.Array,
    dx1_m: jax.Array,
    dt_sec: jax.Array,
    metstep_hr: jax.Array,
    *,
    batch_size: int,
    checkpoint_chunks: bool = False,
    acm_max_substeps: int = 128,
    acm_f32_substep: bool = False,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    check_convergence: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run CMAQ ``convcld_acm.F`` globally using static-shape active-column packing.

    Stage 1 diagnoses convective cloud structure across all ``N_cols = ny * nx``
    columns (purely meteorological). Stage 2 compacts active columns
    (``diag.cloud_active``) via ``jnp.nonzero(..., size=N_cols, fill_value=N_cols)``
    into static batches of ``batch_size``, scans over ``ceil(N_cols / batch_size)``
    batches with ``jax.lax.cond`` skipping empty tail batches (zero columns ever
    dropped), and scatters updated columns and wet deposition back using
    ``mode="drop"`` (default ``unique_indices=False``).

    Args:
        table: :class:`AqDataTable`.
        cgrd_in: Post-RESCLD CGRID concentrations, shape ``(nz, ny, nx, n_cgrid)``
            ``[mol mol_air^-1]``.
        ta: Air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres_pa: Air pressure, shape ``(nz, ny, nx)`` ``[Pa]``.
        qv: Specific humidity, shape ``(nz, ny, nx)`` ``[kg kg^-1]``.
        zf: Full-level heights, shape ``(nz, ny, nx)`` ``[m]``.
        zh: Half-level heights, shape ``(nz, ny, nx)`` ``[m]``.
        pbl: Planetary boundary layer height, shape ``(ny, nx)`` ``[m]``.
        rc_cm: Convective accumulated rainfall over ``metstep_hr``, shape ``(ny, nx)`` ``[cm]``.
        lwmask: Land/water mask, shape ``(ny, nx)`` ``[1]``.
        cosz: Cosine of solar zenith angle, shape ``(ny, nx)`` ``[1]``.
        dx1_m: Horizontal grid spacing, shape ``()`` ``[m]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]``.
        metstep_hr: Met precipitation interval, shape ``()`` ``[hr]``.
        batch_size: Static active-column batch size ``B_conv`` (``1 <= B_conv <= ny*nx``).
        checkpoint_chunks: If ``True``, also checkpoint the outer scanned batch body.
        acm_max_substeps: Bounded substep cap in :func:`_acmcld_batch`.
        acm_f32_substep: Emulate ``acmcld.f`` L179 float32 substep cast.
        aqchem_max_substeps: Bounded ``I20C`` kinetic substep cap in :func:`aqchem`.
        aqchem_smooth_ph: Use smooth coupled pH root for 1st/2nd-order AD.
        check_convergence: Forwarded to :func:`aq_map_step`.

    Returns:
        Tuple ``(cgrd_fin, conv_dep, conv_hp, subtrans, conv_ok)``:
        - ``cgrd_fin``: ``(nz, ny, nx, n_cgrid)`` post-cloud CGRID concentrations.
        - ``conv_dep``: ``(ny, nx, n_cgrid)`` convective wet deposition ``[kg/# /m^2 ha^-1]``.
        - ``conv_hp``: ``(ny, nx)`` ``H+`` wet deposition ``[mm mol L^-1]``.
        - ``subtrans``: ``(ny, nx, 2)`` subgrid cloud transmissivity ``[1]``.
        - ``conv_ok``: ``()`` ``[bool]`` convergence flag across all active columns.
    """
    nz, ny, nx, n_cgrid = cgrd_in.shape
    n_cols = ny * nx

    def _to_cols(arr: jax.Array) -> jax.Array:
        # (nz, ny, nx, ...) -> (n_cols, nz, ...)
        moved = jnp.moveaxis(arr, 0, 2)  # (ny, nx, nz, ...)
        return moved.reshape((n_cols, nz) + arr.shape[3:])

    ta_cols = _to_cols(ta)
    p_cols = _to_cols(pres_pa)
    qv_cols = _to_cols(qv)
    zf_cols = _to_cols(zf)
    zh_cols = _to_cols(zh)
    pbl_cols = pbl.reshape((n_cols,))
    rc_cols = rc_cm.reshape((n_cols,))
    lw_cols = lwmask.reshape((n_cols,))
    cosz_cols = cosz.reshape((n_cols,))
    cgrd_cols = _to_cols(cgrd_in)

    # Stage 1: Meteorological convective diagnosis across all columns
    diag_cols = jax.vmap(
        lambda t_c, p_c, q_c, zf_c, zh_c, pb_c, rc_c, lw_c: _diagnose_convcld_column(
            t_c, p_c, q_c, zf_c, zh_c, pb_c, rc_c, lw_c, dx1_m, metstep_hr
        )
    )(ta_cols, p_cols, qv_cols, zf_cols, zh_cols, pbl_cols, rc_cols, lw_cols)

    subtrans = diag_cols.subtrans.reshape((ny, nx, 2))

    # Stage 2: Active-column compaction (mask depends strictly on meteorology)
    active_cidx = jnp.nonzero(
        diag_cols.cloud_active, size=n_cols, fill_value=n_cols
    )[0].astype(jnp.int32)  # (n_cols,) [int32]

    b_conv = min(int(batch_size), n_cols)
    n_batches = (n_cols + b_conv - 1) // b_conv
    n_pad = n_batches * b_conv
    pad_len = n_pad - n_cols
    if pad_len > 0:
        active_cidx_pad = jnp.pad(active_cidx, (0, pad_len), constant_values=n_cols)
    else:
        active_cidx_pad = active_cidx

    batch_idx = active_cidx_pad.reshape((n_batches, b_conv))  # (n_batches, b_conv)
    batch_valid = batch_idx < n_cols  # (n_batches, b_conv) [bool]
    batch_has_work = jnp.any(batch_valid, axis=1)  # (n_batches,) [bool]

    @jax.checkpoint
    def _run_conv_batch(
        cgrd_src: jax.Array,
        b_idx: jax.Array,
        b_valid: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        safe_i = jnp.where(b_valid, b_idx, 0)
        c_b = cgrd_src[safe_i]  # (b_conv, nz, n_cgrid)
        d_b_raw = jax.tree.map(lambda a: a[safe_i], diag_cols)
        # Mask cloud_active on padding slots so dt_acm = tau_scav = tau_aq = dep = hp = 0
        d_b = _ConvCloudDiag(
            cloud_active=d_b_raw.cloud_active & b_valid,
            is_raining=d_b_raw.is_raining,
            clbase=d_b_raw.clbase,
            cltop=d_b_raw.cltop,
            frac=d_b_raw.frac,
            prate1=d_b_raw.prate1,
            f_ent=d_b_raw.f_ent,
            densl=d_b_raw.densl,
            rhom2=d_b_raw.rhom2,
            tbarc=d_b_raw.tbarc,
            pbarc=d_b_raw.pbarc,
            wcbar=d_b_raw.wcbar,
            wtbar=d_b_raw.wtbar,
            cthk=d_b_raw.cthk,
            airm=d_b_raw.airm,
            subtrans=d_b_raw.subtrans,
            qlqd_cld=d_b_raw.qlqd_cld,
            qice_cld=d_b_raw.qice_cld,
            qlqd_bc=d_b_raw.qlqd_bc,
            qice_bc=d_b_raw.qice_bc,
        )
        cz_b = cosz_cols[safe_i]
        return _convcld_batch(
            table,
            c_b,
            d_b,
            cz_b,
            dt_sec,
            acm_max_substeps=acm_max_substeps,
            acm_f32_substep=acm_f32_substep,
            aqchem_max_substeps=aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
            check_convergence=check_convergence,
        )

    def _conv_scan_body(conv_ok_acc, xs):
        b_idx, b_valid, has_work = xs

        def _do_batch(args):
            ok_acc, bi, bv = args
            c_out_b, dep_b, hp_b, ok_b = _run_conv_batch(cgrd_cols, bi, bv)
            return ok_acc & ok_b, (c_out_b, dep_b, hp_b)

        def _skip_batch(args):
            ok_acc, _bi, _bv = args
            return ok_acc, (
                jnp.zeros((b_conv, nz, n_cgrid), dtype=jnp.float64),
                jnp.zeros((b_conv, n_cgrid), dtype=jnp.float64),
                jnp.zeros((b_conv,), dtype=jnp.float64),
            )

        return jax.lax.cond(
            has_work,
            _do_batch,
            _skip_batch,
            (conv_ok_acc, b_idx, b_valid),
        )

    # Note: _run_conv_batch is already wrapped in @jax.checkpoint inside lax.cond so
    # residual memory is bounded to a single batch without redundant double-nested remat.
    _ = checkpoint_chunks

    conv_ok, (c_out_batches, dep_batches, hp_batches) = jax.lax.scan(
        _conv_scan_body,
        jnp.asarray(True),
        (batch_idx, batch_valid, batch_has_work),
    )

    # Single scatter back; repeated sentinel n_cols entries dropped cleanly
    # (never pass unique_indices=True on sentinel-padded scatters).
    flat_cidx = batch_idx.reshape((n_pad,))
    cgrd_fin_cols = cgrd_cols.at[flat_cidx].set(
        c_out_batches.reshape((n_pad, nz, n_cgrid)), mode="drop"
    )
    conv_dep_cols = (
        jnp.zeros((n_cols, n_cgrid), dtype=jnp.float64)
        .at[flat_cidx]
        .set(dep_batches.reshape((n_pad, n_cgrid)), mode="drop")
    )
    conv_hp_cols = (
        jnp.zeros((n_cols,), dtype=jnp.float64)
        .at[flat_cidx]
        .set(hp_batches.reshape((n_pad,)), mode="drop")
    )

    cgrd_fin = jnp.moveaxis(cgrd_fin_cols.reshape((ny, nx, nz, n_cgrid)), 2, 0)
    conv_dep = conv_dep_cols.reshape((ny, nx, n_cgrid))
    conv_hp = conv_hp_cols.reshape((ny, nx))
    return cgrd_fin, conv_dep, conv_hp, subtrans, conv_ok


@op_scope("cldproc")
def cldproc_3d_step(
    table: AqDataTable,
    conc: jax.Array,
    nr_conc: jax.Array | None,
    aero: AeroState | None,
    temp: jax.Array,
    pres_atm: jax.Array,
    h2o_ppmv: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    pbl: jax.Array,
    airdens: jax.Array,
    cloud_met: CloudMet3D,
    dx1_m: float | jax.Array,
    dt_sec: float | jax.Array,
    *,
    cosz_fallback: jax.Array | None = None,
    chunk_y: int | None = None,
    checkpoint_chunks: bool = False,
    res_batch_size: int | None = None,
    conv_batch_size: int | None = None,
    acm_max_substeps: int = 128,
    acm_f32_substep: bool = False,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    check_convergence: bool = True,
) -> CloudProcResult:
    """Run CMAQ v6.0 ``ACM_AE7`` 3D cloud processing (``cldproc_acm.F``: ``RESCLD -> CONVCLD_ACM``).

    Uses static-shape global active-cell packing for ``RESCLD`` and active-column
    packing for ``CONVCLD_ACM`` with ``jax.lax.scan`` + ``jax.lax.cond`` tail-batch
    skipping, hoisted ``acmcld`` substep early-exit, and checkpointed ``aqchem``
    early-exit. All compiled tensor shapes depend solely on static grid dimensions
    and batch sizes (zero recompilation across varying hourly cloud coverage).

    Args:
        table: :class:`AqDataTable` aligned with ``conc``, ``nr_conc``, and ``aero``.
        conc: Gas mixing ratios, shape ``(nz, ny, nx, n_spc)`` ``[ppmV]``.
        nr_conc: Optional NR gas mixing ratios, shape ``(nz, ny, nx, n_nr)`` ``[ppmV]``.
        aero: Optional modal :class:`AeroState` (``mass: (nz, ny, nx, n_aerospc, 3) [ug m^-3]``,
            ``num: (nz, ny, nx, 3) [# m^-3]``, ``srf: (nz, ny, nx, 3) [m^2 m^-3]``).
        temp: Air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres_atm: Air pressure, shape ``(nz, ny, nx)`` ``[atm]``.
        h2o_ppmv: Water vapor volume mixing ratio, shape ``(nz, ny, nx)`` ``[ppmV]``.
        zf: Full-level (layer-top) heights, shape ``(nz, ny, nx)`` ``[m]``.
        zh: Half-level (layer-midpoint) heights, shape ``(nz, ny, nx)`` ``[m]``.
        pbl: Planetary boundary layer height, shape ``(ny, nx)`` ``[m]``.
        airdens: Air mass density, shape ``(nz, ny, nx)`` ``[kg m^-3]``.
        cloud_met: :class:`CloudMet3D` hydrometeors (``qc/qi/qr/qs/qg [kg kg^-1]``),
            accumulated precipitation (``rn/rc [cm]``), ``lwmask [1]``, optional ``cosz``.
        dx1_m: Horizontal grid spacing, shape ``()`` ``[m]``.
        dt_sec: Synchronization time step, shape ``()`` ``[s]`` (e.g., ``300.0``).
        cosz_fallback: Optional ``(ny, nx)`` cosine SZA used when ``cloud_met.cosz is None``.
        chunk_y: Optional legacy row-chunk budget cap along ``ny`` (caps default
            ``res_batch_size`` to ``chunk_y * nx * nz`` and ``conv_batch_size`` to
            ``chunk_y * nx`` when explicit batch sizes are ``None``).
        checkpoint_chunks: If ``True``, wrap each scanned packed batch body in
            ``jax.checkpoint``.
        res_batch_size: Optional static active-cell batch size for ``RESCLD``
            (default ``min(4096, nz * ny * nx)``).
        conv_batch_size: Optional static active-column batch size for ``CONVCLD_ACM``
            (default ``min(512, ny * nx)``).
        acm_max_substeps: Bounded substep cap in :func:`_acmcld_batch`.
        acm_f32_substep: Emulate ``acmcld.f`` L179 float32 truncation (default ``False``).
        aqchem_max_substeps: Bounded ``I20C`` kinetic substep cap in :func:`aqchem`.
        aqchem_smooth_ph: Use smooth coupled pH root for exact 1st/2nd-order AD.
        check_convergence: Enforce ``aqchem`` convergence via ``equinox.error_if``.

    Returns:
        :class:`CloudProcResult` with updated ``(conc, nr_conc, aero)`` and wet deposition
        increments ``(wdep, nr_wdep, aero_wdep, hp_wdep)``.
    """
    if chunk_y is not None and int(chunk_y) < 1:
        raise ValueError(f"chunk_y must be >= 1 or None, got {chunk_y}")
    if res_batch_size is not None and int(res_batch_size) < 1:
        raise ValueError(f"res_batch_size must be >= 1 or None, got {res_batch_size}")
    if conv_batch_size is not None and int(conv_batch_size) < 1:
        raise ValueError(f"conv_batch_size must be >= 1 or None, got {conv_batch_size}")

    conc_a = jnp.asarray(conc, dtype=jnp.float64)
    nz, ny, nx, _ = conc_a.shape
    rho_a = jnp.asarray(airdens, dtype=jnp.float64)
    ta_a = jnp.asarray(temp, dtype=jnp.float64)
    pres_pa = jnp.asarray(pres_atm, dtype=jnp.float64) * STDATMPA
    qv = jnp.asarray(h2o_ppmv, dtype=jnp.float64) * (MVOMA * 1.0e-6)
    zf_a = jnp.asarray(zf, dtype=jnp.float64)
    zh_a = jnp.asarray(zh, dtype=jnp.float64)
    pbl_a = jnp.asarray(pbl, dtype=jnp.float64)

    qc_a = jnp.asarray(cloud_met.qc, dtype=jnp.float64)
    qi_a = jnp.asarray(cloud_met.qi, dtype=jnp.float64)
    qr_a = jnp.asarray(cloud_met.qr, dtype=jnp.float64)
    qs_a = jnp.asarray(cloud_met.qs, dtype=jnp.float64)
    qg_a = jnp.asarray(cloud_met.qg, dtype=jnp.float64)
    rn_a = jnp.asarray(cloud_met.rn, dtype=jnp.float64)
    rc_a = jnp.asarray(cloud_met.rc, dtype=jnp.float64)
    lw_a = jnp.asarray(cloud_met.lwmask, dtype=jnp.float64)
    if cloud_met.cosz is not None:
        cosz_a = jnp.asarray(cloud_met.cosz, dtype=jnp.float64)
    elif cosz_fallback is not None:
        cosz_a = jnp.asarray(cosz_fallback, dtype=jnp.float64)
    else:
        cosz_a = jnp.zeros((ny, nx), dtype=jnp.float64)

    dx1_a = jnp.asarray(dx1_m, dtype=jnp.float64)
    dt_a = jnp.asarray(dt_sec, dtype=jnp.float64)
    metstep_a = jnp.asarray(cloud_met.metstep_hr, dtype=jnp.float64)

    n_3d = nz * ny * nx
    n_cols = ny * nx
    if res_batch_size is not None:
        b_res = min(int(res_batch_size), n_3d)
    else:
        default_res = _DEFAULT_RES_BATCH_SIZE
        if chunk_y is not None:
            default_res = min(default_res, max(int(chunk_y) * nx * nz, 1))
        b_res = min(default_res, n_3d)

    if conv_batch_size is not None:
        b_conv = min(int(conv_batch_size), n_cols)
    else:
        default_conv = _DEFAULT_CONV_BATCH_SIZE
        if chunk_y is not None:
            default_conv = min(default_conv, max(int(chunk_y) * nx, 1))
        b_conv = min(default_conv, n_cols)

    has_nr = nr_conc is not None
    has_aero = aero is not None
    cgrd0 = pack_cgrd_from_state(table, conc_a, nr_conc, aero, rho_a)

    if checkpoint_chunks:
        @jax.checkpoint
        def _run_res(c_in: jax.Array):
            return _rescld_packed_3d(
                table,
                c_in,
                ta_a,
                pres_pa,
                rho_a,
                zf_a,
                qc_a,
                qi_a,
                qr_a,
                qs_a,
                qg_a,
                rn_a,
                cosz_a,
                dt_a,
                metstep_a,
                batch_size=b_res,
                checkpoint_chunks=checkpoint_chunks,
                aqchem_max_substeps=aqchem_max_substeps,
                aqchem_smooth_ph=aqchem_smooth_ph,
                check_convergence=check_convergence,
            )

        @jax.checkpoint
        def _run_conv(c_in: jax.Array):
            return _convcld_packed_3d(
                table,
                c_in,
                ta_a,
                pres_pa,
                qv,
                zf_a,
                zh_a,
                pbl_a,
                rc_a,
                lw_a,
                cosz_a,
                dx1_a,
                dt_a,
                metstep_a,
                batch_size=b_conv,
                checkpoint_chunks=checkpoint_chunks,
                acm_max_substeps=acm_max_substeps,
                acm_f32_substep=acm_f32_substep,
                aqchem_max_substeps=aqchem_max_substeps,
                aqchem_smooth_ph=aqchem_smooth_ph,
                check_convergence=check_convergence,
            )

        cgrd_after_res, res_dep, res_hp, restrans, res_conv = _run_res(cgrd0)
        cgrd_fin, conv_dep, conv_hp, subtrans, conv_ok = _run_conv(cgrd_after_res)
    else:
        cgrd_after_res, res_dep, res_hp, restrans, res_conv = _rescld_packed_3d(
            table,
            cgrd0,
            ta_a,
            pres_pa,
            rho_a,
            zf_a,
            qc_a,
            qi_a,
            qr_a,
            qs_a,
            qg_a,
            rn_a,
            cosz_a,
            dt_a,
            metstep_a,
            batch_size=b_res,
            checkpoint_chunks=checkpoint_chunks,
            aqchem_max_substeps=aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
            check_convergence=check_convergence,
        )

        cgrd_fin, conv_dep, conv_hp, subtrans, conv_ok = _convcld_packed_3d(
            table,
            cgrd_after_res,
            ta_a,
            pres_pa,
            qv,
            zf_a,
            zh_a,
            pbl_a,
            rc_a,
            lw_a,
            cosz_a,
            dx1_a,
            dt_a,
            metstep_a,
            batch_size=b_conv,
            checkpoint_chunks=checkpoint_chunks,
            acm_max_substeps=acm_max_substeps,
            acm_f32_substep=acm_f32_substep,
            aqchem_max_substeps=aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
            check_convergence=check_convergence,
        )

    wdep_cgrid = res_dep + conv_dep
    hp_wdep = res_hp + conv_hp
    all_conv = res_conv & conv_ok

    conc_out, nr_out, aero_out = unpack_cgrd_to_state(
        table, cgrd_fin, rho_a, has_nr=has_nr, has_aero=has_aero
    )
    wdep_gas, nr_wdep, aero_wdep = unpack_cgrid_wdep(
        table, wdep_cgrid, has_nr=has_nr, has_aero=has_aero
    )
    return CloudProcResult(
        conc=conc_out,
        nr_conc=nr_out,
        aero=aero_out,
        wdep=wdep_gas,
        nr_wdep=nr_wdep,
        aero_wdep=aero_wdep,
        hp_wdep=hp_wdep,
        restrans=restrans,
        subtrans=subtrans,
        converged=all_conv,
    )
