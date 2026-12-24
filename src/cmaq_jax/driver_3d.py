"""Differentiable 3D Gas-Phase and Aerosol CMAQ Driver in JAX.

Couples CMAQ's verified 3D transport, gas-phase chemistry, heterogeneous aerosol
chemistry, and modal aerosol microphysics operators inside a checkpointed
`jax.lax.scan` loop:
- Vertical turbulent diffusion, dry deposition, and emissions (`vdiff_step`,
  vectorized over `(ny, nx)` via nested `jax.vmap`), fusing gas, `NR`, and
  density-normalized modal aerosol (`mass`, `num`, `srf`) fields matching CMAQ
  `CONV_CGRID -> VDIFFACMX -> REV_CGRID`, with optional online STAGE Emerson
  (2020) aerosol deposition (`stage_compute_aero_depv_e20`), online STAGE EPIC
  `NH3` bidirectional exchange (`stage_nh3_bidi_step`, `ABFLUX`), and aerosol
  gravitational settling (`grav_setl_3d_step`, `GRAV_SETL`).
- Coupled 3D PPM horizontal advection (`hadv_coupled_step`), WRF mass-consistent
  vertical advection (`zadv_coupled_step`), and multiscale horizontal diffusion
  (`hdiff_coupled_step`) matching CMAQ `COUPLE -> HADV -> ZADV -> HDIFF -> DECOUPLE`
  (with `q_gas = rhoj * conc` and `q_aero = (rhoj / rho) * aero = J * aero`).
- Inline Fast-JX photolysis (`phot_3d_step`) with `CAL_CFRAC_3D`, `QR`/`QS`/`QG`
  aggregate cloud optics, and 2-pass `USE_ACM_CLOUD` convective attenuation
  (`PHOT_CLD`).
- 3D `ACM_AE7` cloud dynamics and aqueous chemistry (`cldproc_3d_step`:
  `RESCLD -> CONVCLD_ACM`, `CLDPROC`) with wet deposition (`WETDEP`).
- Heterogeneous aerosol reaction rate calculation (`compute_khetero_3d`),
  CB6r5 ROS3 gas-phase + heterogeneous chemistry (`chem_step`, vectorized over
  `(nz, ny, nx)` with Markowitz sparse LU via `sparse_pattern`),
  `HETCHEM_UPDATE_AERO` dry surface area update, and optional upper-tropospheric
  potential-vorticity `O3` scaling (`pvo3_step`, `PVO3`).
- Full modal aerosol microphysics & thermodynamics (`aero_3d_step`:
  `ORGAER -> VOLINORG -> COAG/MODEMERGE`, with optional vertical-layer chunked
  `jax.lax.scan` via `aero_chunk_z`).

3D Array Conventions (matching `hadv.py`/`zadv.py`/`hdiff.py`):
- Prognostic gas mixing ratios `conc`: `(nz, ny, nx, n_spc)` `[ppmV]`, bottom-up
  with layer `0` at the surface and layer `nz - 1` at model top.
- Optional non-reactive (`NR`) gas mixing ratios `nr_conc`: `(nz, ny, nx, n_nr)` `[ppmV]`.
- Optional modal aerosol state `aero` (`AeroState`):
  - `mass`: `(nz, ny, nx, n_aerospc, 3)` `[ug m^-3]`
  - `num`:  `(nz, ny, nx, 3)` `[# m^-3]`
  - `srf`:  `(nz, ny, nx, 3)` `[m^2 m^-3]` (dry surface area `pi * M2_dry`)
- Air-density Jacobian `rhoj` (CMAQ `DENSA_J`): `(nz, ny, nx)` `[kg m^-2]`.
- Arakawa-C staggered contravariant horizontal velocities:
  - `u` (`UWINDC`): `(nz, ny, nx + 1)` `[m s^-1]`
  - `v` (`VWINDC`): `(nz, ny + 1, nx)` `[m s^-1]`
- Time-unit boundary: `step_3d` and `run_3d_trajectory` take `dt_sec` in
  **seconds** `[s]` (matching `VDIFF`, `HADV`, `ZADV`, `HDIFF`, `AERO`), while
  `chem_3d_step` converts `dt_min = dt_sec / 60.0` `[min]` before invoking
  `chem_step` (`rj` `[min^-1]`, `het` `[CMAQ native / min]`).
"""

from __future__ import annotations

import contextlib
import contextvars
import gc
import json
import math
import os
import tempfile
import time
import warnings
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .aero import (
    AeroMechMap,
    aero_3d_step,
    compute_khetero_3d,
    extract_aero_from_chem_conc,
    hetchem_update_aero_srf,
    inject_aero_into_chem_conc,
)
from .aero_data import N_MODE, AeroState, AeroTable, check_aero_icbc, load_aero_table
from .aq_data import AqDataTable
from .box import ChemSolver, chem_step
from .cldproc import (
    MVOMA as _CLD_MVOMA,
    STDATMPA as _CLD_STDATMPA,
    CloudMet3D,
    cldproc_3d_step,
    compute_acm_cloud_props_3d,
)
from .eddyx import (
    CONVCT_EPS as _EDDY_CONVCT_EPS,
    MWAIR as _EDDY_MWAIR,
    MWWAT as _EDDY_MWWAT,
    compute_thetav,
)
from .grav_setl import grav_setl_3d_step
from .hadv import HadvBcon, hadv_coupled_step
from .isorropia import IsorropiaCompat
from .hdiff import (
    BoundaryCondition,
    compute_hdiff_coeffs,
    compute_wind_deformation,
    hdiff_coupled_step,
)
from .kinetics import KineticsTable
from .aero_optics import compute_aero_optics_3d
from .phot import COS85, apply_cfrac_2d_filter, compute_cfrac_3d, phot_3d_step
from .phot_data import OpticsTable, PhotTable
from .pvo3 import pvo3_step
from .rates import RateTable
from .sanity import (
    SanityDiagnostics,
    TransportNegStat,
    assemble_step_sanity_diagnostics,
    compute_aero_sanity_scalars,
    compute_khetero_sanity,
    compute_transport_neg_packed,
    compute_transport_neg_unpacked,
    empty_transport_neg_stat,
    merge_sanity_diagnostics,
    merge_transport_neg_stat,
    zero_sanity_diagnostics,
)
from .solvers.ros3 import ROS3Config
from .solvers.sparse_lu import SparseLUPattern
from .beis4 import BeisMet2D, beis4_online_ppmv_s
from .stage import (
    AbfluxState,
    StageBidiMet2D,
    StageGasMet2D,
    apply_daily_abflux_fert,
    stage_compute_aero_depv_e20,
    stage_nh3_bidi_step,
    stage_online_gas_vd,
)
from .state import (
    AeroBcon,
    ColumnMet,
    ColumnState,
    pack_aero_fields,
    pack_transport_state,
    unpack_aero_fields,
    unpack_transport_state,
)
from .vdiff import air_density_kg_m3, vdiff_step
from .volinorg import AERO_DYN_TSTEP
from .zadv import zadv_coupled_step
from cmaq_jax.profiling import op_scope

SplittingScheme = Literal["strang", "sequential"]
PrecisionMode = Literal["fp64", "mixed"]


def _resolve_precision_dtype(precision: PrecisionMode) -> Any:
    """Resolve Tier-1 prognostic/transport dtype for a :data:`PrecisionMode`."""
    if precision == "fp64":
        return jnp.float64
    if precision == "mixed":
        return jnp.float32
    raise ValueError(
        f"Unsupported precision={precision!r}; expected 'fp64' or 'mixed'."
    )


def cast_state3d_for_precision(
    state: State3D,
    precision: PrecisionMode = "fp64",
) -> State3D:
    """Cast a :class:`State3D` to operator-stratified dtypes for ``precision``.

    - Tier-1 prognostic concentrations (``conc``, ``nr_conc``, ``aero``) are cast
      to ``float32`` under ``precision="mixed"`` and ``float64`` under ``"fp64"``.
    - Tier-3 cumulative deposition accumulators (``ddep``, ``nr_ddep``,
      ``aero_ddep``, ``wdep``, ``nr_wdep``, ``aero_wdep``, ``hp_wdep``) and
      ``abflux_state`` are always preserved in ``float64``.
    """
    t1_dtype = _resolve_precision_dtype(precision)
    conc = jnp.asarray(state.conc, dtype=t1_dtype)
    nr_conc = (
        jnp.asarray(state.nr_conc, dtype=t1_dtype)
        if state.nr_conc is not None
        else None
    )
    aero = (
        AeroState(
            mass=jnp.asarray(state.aero.mass, dtype=t1_dtype),
            num=jnp.asarray(state.aero.num, dtype=t1_dtype),
            srf=jnp.asarray(state.aero.srf, dtype=t1_dtype),
        )
        if state.aero is not None
        else None
    )
    aero_ddep = (
        AeroState(
            mass=jnp.asarray(state.aero_ddep.mass, dtype=jnp.float64),
            num=jnp.asarray(state.aero_ddep.num, dtype=jnp.float64),
            srf=jnp.asarray(state.aero_ddep.srf, dtype=jnp.float64),
        )
        if state.aero_ddep is not None
        else None
    )
    aero_wdep = (
        AeroState(
            mass=jnp.asarray(state.aero_wdep.mass, dtype=jnp.float64),
            num=jnp.asarray(state.aero_wdep.num, dtype=jnp.float64),
            srf=jnp.asarray(state.aero_wdep.srf, dtype=jnp.float64),
        )
        if state.aero_wdep is not None
        else None
    )
    abflux = (
        AbfluxState(
            gamma1=jnp.asarray(state.abflux_state.gamma1, dtype=jnp.float64),
            gamma2=jnp.asarray(state.abflux_state.gamma2, dtype=jnp.float64),
            nh3_bidi_emis=jnp.asarray(state.abflux_state.nh3_bidi_emis, dtype=jnp.float64),
            nh3_bidi_emis_ag=jnp.asarray(state.abflux_state.nh3_bidi_emis_ag, dtype=jnp.float64),
            nh3_bidi_emis_bio=jnp.asarray(state.abflux_state.nh3_bidi_emis_bio, dtype=jnp.float64),
        )
        if state.abflux_state is not None
        else None
    )
    return State3D(
        conc=conc,
        ddep=jnp.asarray(state.ddep, dtype=jnp.float64),
        xy_first=jnp.asarray(state.xy_first, dtype=jnp.bool_),
        aero=aero,
        nr_conc=nr_conc,
        aero_ddep=aero_ddep,
        nr_ddep=(
            jnp.asarray(state.nr_ddep, dtype=jnp.float64)
            if state.nr_ddep is not None
            else None
        ),
        wdep=(
            jnp.asarray(state.wdep, dtype=jnp.float64)
            if state.wdep is not None
            else None
        ),
        nr_wdep=(
            jnp.asarray(state.nr_wdep, dtype=jnp.float64)
            if state.nr_wdep is not None
            else None
        ),
        aero_wdep=aero_wdep,
        hp_wdep=(
            jnp.asarray(state.hp_wdep, dtype=jnp.float64)
            if state.hp_wdep is not None
            else None
        ),
        abflux_state=abflux,
    )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["dx1", "dx2", "x3face", "msfd2", "purb"],
    meta_fields=[],
)
@dataclass(frozen=True)
class Grid3D:
    """Time-invariant 3D grid geometry for CMAQ transport operators.

    Registered as a JAX PyTree so grid parameters can be passed through
    `jax.jit`, `jax.grad`, and `jax.lax.scan`.

    Attributes:
        dx1: Horizontal grid spacing in x, shape `()` `[m]` on conformal grids
            (`GDTYP=2/5/6`) or shape `(ny,)` `[m]` on Lat-Lon grids (`GDTYP=1`,
            `DG2M * XCELL * cos(lat(y))`).
        dx2: Horizontal grid spacing in y, shape `()` `[m]` (`YCELL` on conformal
            grids, `DG2M * YCELL` on Lat-Lon grids).
        x3face: Vertical interface coordinates (`X3FACE_GD`), shape `(nz + 1,)`
            `[dimensionless]` (bottom-up sigma coordinates from `1.0` to `0.0`,
            or monotonic `[m]`). Layer thicknesses `ds = |diff(x3face)|` are
            used by `zadv_coupled_step`.
        msfd2: Optional squared dot-point map-scale factor (`MSFD2`), shape
            `(ny + 1, nx + 1)` `[dimensionless]`. Defaults to ones in `HDIFF`.
        purb: Optional urban land-cover percentage (`GRIDCRO2D: PURB`, `0..100`),
            shape `(ny, nx)` `[%]`, used by `CTM_SFC_HONO` when enabled.
    """

    dx1: jax.Array | float
    dx2: jax.Array | float
    x3face: jax.Array
    msfd2: jax.Array | None = None
    purb: jax.Array | None = None


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "conc",
        "ddep",
        "xy_first",
        "aero",
        "nr_conc",
        "aero_ddep",
        "nr_ddep",
        "wdep",
        "nr_wdep",
        "aero_wdep",
        "hp_wdep",
        "abflux_state",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class State3D:
    """Prognostic state of a 3D gas-phase or coupled gas + aerosol CMAQ simulation.

    Attributes:
        conc: Gas-phase volume mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`.
        ddep: Cumulative surface dry deposition, shape `(ny, nx, n_spc)`, in
            `[ppmV * m]` when `dd_conv is None` (default) or physical areal
            mass `[kg ha^-1]` when `dd_conv` is supplied.
        xy_first: Persistent per-layer X-first vs. Y-first horizontal advection
            sweep alternation flag (`XYFIRST` in CMAQ `hadvppm.F`), shape
            `(nz,)` `[bool]`.
        aero: Optional 3D modal aerosol `AeroState`:
            - `mass`: `(nz, ny, nx, n_aerospc, 3)` `[ug m^-3]`
            - `num`:  `(nz, ny, nx, 3)` `[# m^-3]`
            - `srf`:  `(nz, ny, nx, 3)` `[m^2 m^-3]` (dry surface area `pi * M2_dry`)
            When `None` (default), gas-phase-only behavior is preserved.
        nr_conc: Optional 3D non-reactive (`NR`) gas mixing ratios (`NH3`,
            `SVISO1`-`SVMT6`), shape `(nz, ny, nx, n_nr)` `[ppmV]`.
        aero_ddep: Optional cumulative surface aerosol dry deposition `AeroState`:
            - `mass`: `(ny, nx, n_aerospc, 3)` `[ug m^-2]`
            - `num`:  `(ny, nx, 3)` `[# m^-2]`
            - `srf`:  `(ny, nx, 3)` `[m^2 m^-2]`
        nr_ddep: Optional cumulative surface `NR` gas dry deposition, shape
            `(ny, nx, n_nr)` `[ppmV * m]`.
        wdep: Optional cumulative surface gas wet deposition (`CLDPROC`), shape
            `(ny, nx, n_spc)` `[kg ha^-1]`. Cumulative across steps/hours
            (matching `ddep`); hourly increments are returned in
            `HourlyStepOutput.wdep_hour`.
        nr_wdep: Optional cumulative surface `NR` gas wet deposition, shape
            `(ny, nx, n_nr)` `[kg ha^-1]`.
        aero_wdep: Optional cumulative surface aerosol wet deposition `AeroState`:
            - `mass`: `(ny, nx, n_aerospc, 3)` `[kg ha^-1]`
            - `num`:  `(ny, nx, 3)` `[# ha^-1]`
            - `srf`:  `(ny, nx, 3)` `[m^2 ha^-1]`
        hp_wdep: Optional cumulative hydrogen ion (`H+`) wet deposition
            (`REMOVAC = HPWDEP`), shape `(ny, nx)` `[mm mol L^-1]`.
    """

    conc: jax.Array
    ddep: jax.Array
    xy_first: jax.Array
    aero: AeroState | None = None
    nr_conc: jax.Array | None = None
    aero_ddep: AeroState | None = None
    nr_ddep: jax.Array | None = None
    wdep: jax.Array | None = None
    nr_wdep: jax.Array | None = None
    aero_wdep: AeroState | None = None
    hp_wdep: jax.Array | None = None
    abflux_state: AbfluxState | None = None

    @classmethod
    def from_conc(
        cls,
        conc: jax.Array,
        *,
        aero: AeroState | None = None,
        nr_conc: jax.Array | None = None,
    ) -> State3D:
        """Construct a `State3D` with zero dry deposition and `xy_first=True`.

        Args:
            conc: Initial gas-phase mixing ratios, shape `(nz, ny, nx, n_spc)`
                `[ppmV]`.
            aero: Optional initial 3D `AeroState` (`mass: (nz, ny, nx, n_aerospc, 3)
                [ug m^-3]`, `num: (nz, ny, nx, 3) [# m^-3]`, `srf: (nz, ny, nx, 3)
                [m^2 m^-3]`).
            nr_conc: Optional initial 3D `NR` gas mixing ratios, shape
                `(nz, ny, nx, n_nr)` `[ppmV]`.

        Returns:
            `State3D` with `conc` cast to `float64`, `ddep` initialized to
            zeros of shape `(ny, nx, n_spc)` `[ppmV * m]`, `xy_first`
            initialized to `True` of shape `(nz,)` `[bool]`, and matching zero
            aerosol/`NR` dry-deposition arrays when `aero`/`nr_conc` are given.
        """
        conc_arr = jnp.asarray(conc, dtype=jnp.float64)
        if conc_arr.ndim != 4:
            raise ValueError(
                f"conc must have shape (nz, ny, nx, n_spc), got {conc_arr.shape}"
            )
        nz, ny, nx, n_spc = conc_arr.shape

        aero_f64 = None
        aero_ddep = None
        if aero is not None:
            aero_f64 = AeroState(
                mass=jnp.asarray(aero.mass, dtype=jnp.float64),
                num=jnp.asarray(aero.num, dtype=jnp.float64),
                srf=jnp.asarray(aero.srf, dtype=jnp.float64),
            )
            if aero_f64.mass.shape[:3] != (nz, ny, nx):
                raise ValueError(
                    f"aero.mass leading shape must be {(nz, ny, nx)}, got {aero_f64.mass.shape}"
                )
            n_aerospc = aero_f64.mass.shape[3]
            aero_ddep = AeroState(
                mass=jnp.zeros((ny, nx, n_aerospc, N_MODE), dtype=jnp.float64),
                num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
            )

        nr_f64 = None
        nr_ddep = None
        if nr_conc is not None:
            nr_f64 = jnp.asarray(nr_conc, dtype=jnp.float64)
            if nr_f64.ndim != 4 or nr_f64.shape[:3] != (nz, ny, nx):
                raise ValueError(
                    f"nr_conc must have shape ({nz}, {ny}, {nx}, n_nr), got {nr_f64.shape}"
                )
            nr_ddep = jnp.zeros((ny, nx, nr_f64.shape[3]), dtype=jnp.float64)

        return cls(
            conc=conc_arr,
            ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
            xy_first=jnp.ones((nz,), dtype=jnp.bool_),
            aero=aero_f64,
            nr_conc=nr_f64,
            aero_ddep=aero_ddep,
            nr_ddep=nr_ddep,
        )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "cos_sza",
        "rsqd",
        "zsfc",
        "total_o3_col",
        "albedo",
        "lwc",
        "iwc",
        "cldfrac",
        "owater_frac",
        "seaice_frac",
        "snow_frac",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class PhotMet3D:
    """Single-step 3D meteorological and optical inputs for inline :func:`phot_3d_step`.

    All continuous fields are JAX arrays (or scalars) registered as a PyTree so
    `PhotMet3D` can be interpolated across sub-hourly steps in `run_3d_hour`,
    stacked in `run_3d_trajectory`, and differentiated with `jax.grad`/`jax.jvp`.

    Attributes:
        cos_sza: Cosine of solar zenith angle, shape `(ny, nx)` `[dimensionless]`.
        rsqd: Squared Earth-Sun distance, shape `()` `[AU^2]` (default `1.0`).
        zsfc: Surface elevation MSL, shape `()` or `(ny, nx)` `[m]` (default `0.0`).
        total_o3_col: Total column ozone (e.g., from CMAQ OMI `o3totcol.f`),
            shape `()` or `(ny, nx)` `[DU]` (default `300.0`).
        albedo: Optional spectral surface albedo, shape `(n_wl,)` or
            `(ny, nx, n_wl)` `[dimensionless]` (defaults to `optics_table.default_alb`).
        lwc: Optional cloud liquid water content (`QC * DENS * 1000`),
            shape `(nz, ny, nx)` `[g m^-3]`.
        iwc: Optional cloud ice water content (`QI * DENS * 1000`),
            shape `(nz, ny, nx)` `[g m^-3]`.
        cldfrac: Optional 3D resolved cloud fraction in `[0, 1]`,
            shape `(nz, ny, nx)` `[dimensionless]`.
        owater_frac: Open-water fraction, shape `()` or `(ny, nx)` `[dimensionless]`.
        seaice_frac: Sea-ice fraction, shape `()` or `(ny, nx)` `[dimensionless]`.
        snow_frac: Snow-cover fraction, shape `()` or `(ny, nx)` `[dimensionless]`.
    """

    cos_sza: jax.Array
    rsqd: jax.Array | float = 1.0
    zsfc: jax.Array | float = 0.0
    total_o3_col: jax.Array | float = 300.0
    albedo: jax.Array | None = None
    lwc: jax.Array | None = None
    iwc: jax.Array | None = None
    cldfrac: jax.Array | None = None
    owater_frac: jax.Array | float = 0.0
    seaice_frac: jax.Array | float = 0.0
    snow_frac: jax.Array | float = 0.0


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "temp2",
        "tempg",
        "prsfc",
        "ustar",
        "ra",
        "lai",
        "veg",
        "z0",
        "soim1",
        "soit2",
        "wfc",
        "seaice",
        "stage_lufrac",
        "wr",
        "q2",
        "qss_grnd",
        "rn",
        "rc",
        "radyni",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class StageAeroDepMet2D:
    """Surface meteorology & 11-tile STAGE land use for online ``stage_compute_aero_depv_e20``.

    When attached to :class:`Met3D` as ``stage_aero_met``, :func:`vdiff_3d_step`
    computes Emerson et al. (2020) modal aerosol dry deposition velocities live from
    the prognostic layer-0 :class:`AeroState` (differentiable end-to-end through
    ``getpar``) instead of using static precomputed ``met.aero_vd``.

    Shapes & units:
        - ``temp2``, ``tempg``, ``soit2``: ``(ny, nx)`` ``[K]``
        - ``prsfc``: ``(ny, nx)`` ``[Pa]``
        - ``ustar``: ``(ny, nx)`` ``[m s^-1]``
        - ``ra``: ``(ny, nx)`` ``[s m^-1]``
        - ``lai``: ``(ny, nx)`` ``[m^2 m^-2]``
        - ``veg``, ``seaice``: ``(ny, nx)`` ``[1]``
        - ``z0``: ``(ny, nx)`` ``[m]``
        - ``soim1``, ``wfc``: ``(ny, nx)`` ``[m^3 m^-3]``
        - ``stage_lufrac``: ``(ny, nx, 11)`` ``[1]``
        - ``wr``: optional ``(ny, nx)`` ``[m]``
        - ``q2``, ``qss_grnd``: optional ``(ny, nx)`` ``[kg kg^-1]``
        - ``rn``, ``rc``: optional ``(ny, nx)`` ``[cm]``
    """

    temp2: jax.Array
    tempg: jax.Array
    prsfc: jax.Array
    ustar: jax.Array
    ra: jax.Array
    lai: jax.Array
    veg: jax.Array
    z0: jax.Array
    soim1: jax.Array
    soit2: jax.Array
    wfc: jax.Array
    seaice: jax.Array
    stage_lufrac: jax.Array
    wr: jax.Array | None = None
    q2: jax.Array | None = None
    qss_grnd: jax.Array | None = None
    rn: jax.Array | None = None
    rc: jax.Array | None = None
    # MCIP RADYNI [m s^-1]; when present Ra = 1/RADYNI is formed after time
    # interpolation (CMAQ ASX_DATA_MOD.F interpolates the conductance), else `ra` is used.
    radyni: jax.Array | None = None


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "rhoj",
        "u",
        "v",
        "bcon",
        "zf",
        "zh",
        "kz",
        "pbl",
        "hol",
        "convct",
        "lcbl",
        "temp",
        "pres",
        "h2o",
        "rj",
        "het",
        "seawater",
        "lsunlight",
        "vd",
        "emis",
        "airdens",
        "aero_vd",
        "aero_emis",
        "nr_vd",
        "nr_emis",
        "aero_bcon",
        "nr_bcon",
        "phot_met",
        "cloud_met",
        "stage_aero_met",
        "stage_bidi_met",
        "pv",
        "pvo3_lat",
        "pvo3_gc",
        "lai",
        "beis_met",
        "stage_gas_met",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class Met3D:
    """Single-step 3D meteorology, transport, chemistry, emissions, deposition, and BCON inputs.

    Registered as a JAX PyTree so time-stacked sequences `met_seq` with leading
    axis `n_steps` can be scanned directly with `jax.lax.scan` and
    differentiated with `jax.grad`.

    Attributes:
        rhoj: Air-density Jacobian (`DENSA_J`), shape `(nz, ny, nx)` `[kg m^-2]`.
        u: Arakawa-C staggered contravariant x-velocity (`UWINDC`), shape
            `(nz, ny, nx + 1)` `[m s^-1]`.
        v: Arakawa-C staggered contravariant y-velocity (`VWINDC`), shape
            `(nz, ny + 1, nx)` `[m s^-1]`.
        bcon: Optional `HadvBcon` lateral boundary mixing ratios and boundary `rhoj`
            for gas-phase species:
            - `west`, `east`: `(nz, ny, n_spc)` `[ppmV]`
            - `south`, `north`: `(nz, nx, n_spc)` `[ppmV]`
            - `rhoj_west`, `rhoj_east`: `(nz, ny)` `[kg m^-2]`
            - `rhoj_south`, `rhoj_north`: `(nz, nx)` `[kg m^-2]`
            When `None`, `hadv_coupled_step` uses frozen initial-edge Dirichlet
            boundary values on inflow faces.
        zf: Full-level (layer-top) heights above ground, shape `(nz, ny, nx)`
            `[m]`, strictly increasing along axis `0` with `zf[0] > 0`.
        zh: Half-level (layer-midpoint) heights above ground, shape `(nz, ny, nx)`
            `[m]`, strictly increasing along axis `0`.
        kz: Vertical eddy diffusivity at layer-top interfaces, shape
            `(nz, ny, nx)` `[m^2 s^-1]` (`kz[-1] = 0.0` zero-flux top BC).
        pbl: Planetary boundary layer height, shape `(ny, nx)` `[m]`.
        hol: Stability parameter `PBL / MOL`, shape `(ny, nx)` `[dimensionless]`.
        convct: ACM2 convective mixing flag, shape `(ny, nx)` `[bool]`.
        lcbl: 1-based PBL top layer index (`1 <= lcbl < nz`), shape `(ny, nx)`
            `[int32]`.
        temp: Air temperature, shape `(nz, ny, nx)` `[K]`.
        pres: Air pressure, shape `(nz, ny, nx)` `[atm]`.
        h2o: Water vapor volume mixing ratio, shape `(nz, ny, nx)` `[ppmV]`.
        rj: Photolysis rates, shape `(nz, ny, nx, n_photab)` `[min^-1]`.
        het: Heterogeneous reaction rates, shape `(nz, ny, nx, n_hetero)`
            `[CMAQ native / min]` (overridden dynamically by `compute_khetero_3d`
            when aerosol coupling is enabled).
        seawater: Open-ocean fraction in `[0, 1]`, shape `(nz, ny, nx)`
            `[dimensionless]`.
        lsunlight: Daytime photolysis mask, shape `(nz, ny, nx)` `[bool]`.
        vd: Surface dry deposition velocities (`>= 0`), shape `(ny, nx, n_spc)`
            `[m s^-1]`.
        emis: Emission tendency (`VDEMIS_DIFF`) `[ppmV s^-1]`, either
            surface-only of shape `(ny, nx, n_spc)` or multi-layer of shape
            `(desid_lays, ny, nx, n_spc)` with `1 <= desid_lays <= nz`.
        airdens: Optional 3D air mass density, shape `(nz, ny, nx)` `[kg m^-3]`.
            Computed via `air_density_kg_m3(temp, pres, h2o)` when `None`.
        aero_vd: Optional surface aerosol dry deposition velocities (`AeroState`:
            `mass: (ny, nx, n_aerospc, 3)`, `num: (ny, nx, 3)`, `srf: (ny, nx, 3)`
            `[m s^-1]`). Defaults to zeros when `state.aero` is present.
        aero_emis: Optional aerosol emission tendencies (`AeroState` with
            `mass [ug m^-3 s^-1]`, `num [# m^-3 s^-1]`, `srf [m^2 m^-3 s^-1]`),
            either surface-only `(ny, nx, ...)` or multi-layer `(desid_lays, ny, nx, ...)`.
            Defaults to zeros when `state.aero` is present.
        nr_vd: Optional `NR` gas dry deposition velocities, shape `(ny, nx, n_nr)`
            `[m s^-1]`. Defaults to zeros when `state.nr_conc` is present.
        nr_emis: Optional `NR` gas emission tendency, shape `(ny, nx, n_nr)` or
            `(desid_lays, ny, nx, n_nr)` `[ppmV s^-1]`.
        aero_bcon: Optional `AeroBcon` lateral boundary aerosol concentrations
            `[ug m^-3, # m^-3, m^2 m^-3]`.
        nr_bcon: Optional `HadvBcon` lateral boundary `NR` gas concentrations `[ppmV]`.
        phot_met: Optional :class:`PhotMet3D` inputs enabling live inline photolysis
            (`phot_3d_step`) from prognostic `O3` and `NO2` inside `_chem_and_aero_block`.
        beis_met: Optional :class:`BeisMet2D` hourly BEIS4 inputs; when present the
            driver evaluates biogenic VOC emissions every sync step at the step
            midpoint (CMAQ `GET_BEIS`) and adds them to layer-1 `emis`.
        stage_gas_met: Optional :class:`StageGasMet2D` hourly STAGE inputs; when present
            the driver recomputes gas/NR `vd` and the stomatal HCHO bidi flux every sync
            step at the step midpoint (CMAQ `GET_DEPV`).
    """

    rhoj: jax.Array
    u: jax.Array
    v: jax.Array
    bcon: HadvBcon | None
    zf: jax.Array
    zh: jax.Array
    kz: jax.Array
    pbl: jax.Array
    hol: jax.Array
    convct: jax.Array
    lcbl: jax.Array
    temp: jax.Array
    pres: jax.Array
    h2o: jax.Array
    rj: jax.Array | None
    het: jax.Array
    seawater: jax.Array
    lsunlight: jax.Array
    vd: jax.Array
    emis: jax.Array
    airdens: jax.Array | None = None
    aero_vd: AeroState | None = None
    aero_emis: AeroState | None = None
    nr_vd: jax.Array | None = None
    nr_emis: jax.Array | None = None
    aero_bcon: AeroBcon | None = None
    nr_bcon: HadvBcon | None = None
    phot_met: PhotMet3D | None = None
    cloud_met: CloudMet3D | None = None
    stage_aero_met: StageAeroDepMet2D | None = None
    stage_bidi_met: StageBidiMet2D | None = None
    pv: jax.Array | None = None
    pvo3_lat: jax.Array | None = None
    pvo3_gc: jax.Array | None = None
    lai: jax.Array | None = None
    beis_met: BeisMet2D | None = None
    stage_gas_met: StageGasMet2D | None = None


def _get_airdens_3d(met: Met3D, *, dtype: Any = jnp.float64) -> jax.Array:
    """Return 3D air mass density ``(nz, ny, nx)`` ``[kg m^-3]`` from ``met``."""
    if met.airdens is not None:
        return jnp.asarray(met.airdens, dtype=dtype)
    return air_density_kg_m3(
        jnp.asarray(met.temp, dtype=dtype),
        jnp.asarray(met.pres, dtype=dtype),
        jnp.asarray(met.h2o, dtype=dtype),
    )


def _compute_hdiff_coeffs_from_winds(
    u: jax.Array,
    v: jax.Array,
    rhoj: jax.Array,
    dx1: float | jax.Array,
    dx2: float | jax.Array,
    *,
    msfd2: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute multiscale HDIFF face diffusivities and CFL limit from `(u, v, rhoj)`.

    Reconstructs coupled horizontal mass fluxes (`uhat_jd`, `vhat_jd`) from
    contravariant velocities `(u, v)` and edge-replicated face-averaged `rhoj`,
    then delegates to CMAQ's `compute_wind_deformation` (`deform.F`) and
    `compute_hdiff_coeffs` (`hcdiff3d.F`).

    Args:
        u: Contravariant x-velocity on x-faces, shape `(nz, ny, nx + 1)` `[m s^-1]`.
        v: Contravariant y-velocity on y-faces, shape `(nz, ny + 1, nx)` `[m s^-1]`.
        rhoj: Air-density Jacobian (`DENSA_J`), shape `(nz, ny, nx)` `[kg m^-2]`.
        dx1: Conformal grid spacing in x, shape `()` `[m]`.
        dx2: Conformal grid spacing in y, shape `()` `[m]`.
        msfd2: Optional squared dot-point map-scale factor, shape
            `(ny + 1, nx + 1)` `[dimensionless]`.

    Returns:
        Tuple `(k11bar, k22bar, dt_cfl)`:
            - `k11bar`: Contravariant x-face diffusivity, shape `(nz, ny, nx + 1)` `[m^2 s^-1]`.
            - `k22bar`: Contravariant y-face diffusivity, shape `(nz, ny + 1, nx)` `[m^2 s^-1]`.
            - `dt_cfl`: Explicit HDIFF CFL stability time step limit, shape `()` `[s]`.
    """
    u_raw = jnp.asarray(u)
    dtype = u_raw.dtype if jnp.issubdtype(u_raw.dtype, jnp.floating) else jnp.float64
    u_arr = jnp.asarray(u_raw, dtype=dtype)
    v_arr = jnp.asarray(v, dtype=dtype)
    rhoj_arr = jnp.asarray(rhoj, dtype=dtype)

    rhoj_pad = jnp.pad(rhoj_arr, ((0, 0), (1, 1), (1, 1)), mode="edge")
    half = jnp.asarray(0.5, dtype=dtype)
    dj_u = half * (rhoj_pad[:, 1:-1, 1:] + rhoj_pad[:, 1:-1, :-1])
    dj_v = half * (rhoj_pad[:, 1:, 1:-1] + rhoj_pad[:, :-1, 1:-1])

    deform = compute_wind_deformation(u_arr * dj_u, v_arr * dj_v, rhoj_arr, dx1, dx2)
    return compute_hdiff_coeffs(deform, dx1, dx2, msfd2=msfd2)


def _pack_bcon(
    met: Met3D,
    conc: jax.Array,
    nr_conc: jax.Array | None,
    aero: AeroState | None,
    rhoj: jax.Array,
    airdens: jax.Array | None,
    *,
    aero_table: AeroTable | None = None,
    aero_icbc_check: bool = True,
    bc_aero_m2wet: bool = False,
    bc_aero_m2use: bool = True,
) -> HadvBcon | None:
    """Assemble a combined ``HadvBcon`` across packed gas, ``NR``, and aerosol channels."""
    has_nr = nr_conc is not None
    has_aero = aero is not None
    if not has_nr and not has_aero:
        return met.bcon

    if met.bcon is None and met.nr_bcon is None and met.aero_bcon is None:
        return None

    dtype = conc.dtype if jnp.issubdtype(conc.dtype, jnp.floating) else jnp.float64
    gas_bcon = (
        met.bcon if met.bcon is not None else HadvBcon.from_interior(conc, rhoj)
    )
    west_parts = [jnp.asarray(gas_bcon.west, dtype=dtype)]
    east_parts = [jnp.asarray(gas_bcon.east, dtype=dtype)]
    south_parts = [jnp.asarray(gas_bcon.south, dtype=dtype)]
    north_parts = [jnp.asarray(gas_bcon.north, dtype=dtype)]

    if has_nr:
        nr_bc = (
            met.nr_bcon
            if met.nr_bcon is not None
            else HadvBcon.from_interior(nr_conc, rhoj)
        )
        west_parts.append(jnp.asarray(nr_bc.west, dtype=dtype))
        east_parts.append(jnp.asarray(nr_bc.east, dtype=dtype))
        south_parts.append(jnp.asarray(nr_bc.south, dtype=dtype))
        north_parts.append(jnp.asarray(nr_bc.north, dtype=dtype))

    if has_aero:
        assert aero is not None and airdens is not None
        rho_bc = jnp.asarray(airdens, dtype=dtype)
        if met.aero_bcon is not None:
            aero_bc = met.aero_bcon
            if aero_icbc_check and aero_table is not None:
                rho_f64 = jnp.asarray(airdens, dtype=jnp.float64)
                rhoj_w = (
                    jnp.asarray(gas_bcon.rhoj_west, dtype=jnp.float64)
                    if gas_bcon.rhoj_west is not None
                    else jnp.asarray(rhoj[:, :, 0], dtype=jnp.float64)
                )
                rhoj_e = (
                    jnp.asarray(gas_bcon.rhoj_east, dtype=jnp.float64)
                    if gas_bcon.rhoj_east is not None
                    else jnp.asarray(rhoj[:, :, -1], dtype=jnp.float64)
                )
                rhoj_s = (
                    jnp.asarray(gas_bcon.rhoj_south, dtype=jnp.float64)
                    if gas_bcon.rhoj_south is not None
                    else jnp.asarray(rhoj[:, 0, :], dtype=jnp.float64)
                )
                rhoj_n = (
                    jnp.asarray(gas_bcon.rhoj_north, dtype=jnp.float64)
                    if gas_bcon.rhoj_north is not None
                    else jnp.asarray(rhoj[:, -1, :], dtype=jnp.float64)
                )
                aero_bc = AeroBcon(
                    west=check_aero_icbc(
                        aero_bc.west,
                        aero_table,
                        lm2wet=bc_aero_m2wet,
                        use_m2=bc_aero_m2use,
                        is_bc=True,
                        jacobm=rhoj_w / rho_f64[:, :, 0],
                    ),
                    east=check_aero_icbc(
                        aero_bc.east,
                        aero_table,
                        lm2wet=bc_aero_m2wet,
                        use_m2=bc_aero_m2use,
                        is_bc=True,
                        jacobm=rhoj_e / rho_f64[:, :, -1],
                    ),
                    south=check_aero_icbc(
                        aero_bc.south,
                        aero_table,
                        lm2wet=bc_aero_m2wet,
                        use_m2=bc_aero_m2use,
                        is_bc=True,
                        jacobm=rhoj_s / rho_f64[:, 0, :],
                    ),
                    north=check_aero_icbc(
                        aero_bc.north,
                        aero_table,
                        lm2wet=bc_aero_m2wet,
                        use_m2=bc_aero_m2use,
                        is_bc=True,
                        jacobm=rhoj_n / rho_f64[:, -1, :],
                    ),
                )
        else:
            aero_bc = AeroBcon.from_interior(aero)
        west_parts.append(jnp.asarray(pack_aero_fields(aero_bc.west), dtype=dtype) / rho_bc[:, :, 0, None])
        east_parts.append(jnp.asarray(pack_aero_fields(aero_bc.east), dtype=dtype) / rho_bc[:, :, -1, None])
        south_parts.append(jnp.asarray(pack_aero_fields(aero_bc.south), dtype=dtype) / rho_bc[:, 0, :, None])
        north_parts.append(jnp.asarray(pack_aero_fields(aero_bc.north), dtype=dtype) / rho_bc[:, -1, :, None])

    return HadvBcon(
        west=jnp.concatenate(west_parts, axis=-1),
        east=jnp.concatenate(east_parts, axis=-1),
        south=jnp.concatenate(south_parts, axis=-1),
        north=jnp.concatenate(north_parts, axis=-1),
        rhoj_west=(
            jnp.asarray(gas_bcon.rhoj_west, dtype=dtype)
            if gas_bcon.rhoj_west is not None
            else None
        ),
        rhoj_east=(
            jnp.asarray(gas_bcon.rhoj_east, dtype=dtype)
            if gas_bcon.rhoj_east is not None
            else None
        ),
        rhoj_south=(
            jnp.asarray(gas_bcon.rhoj_south, dtype=dtype)
            if gas_bcon.rhoj_south is not None
            else None
        ),
        rhoj_north=(
            jnp.asarray(gas_bcon.rhoj_north, dtype=dtype)
            if gas_bcon.rhoj_north is not None
            else None
        ),
    )


def _pack_vdiff_emis(
    emis: jax.Array,
    nr_emis: jax.Array | None,
    aero_emis: AeroState | None,
    rho: jax.Array | None,
    *,
    ny: int,
    nx: int,
    n_nr: int,
    n_aerospc: int,
    has_nr: bool,
    has_aero: bool,
    dtype: Any = jnp.float64,
) -> jax.Array:
    """Pack gas, optional ``NR``, and density-normalized aerosol emissions for ``vdiff_3d_step``."""
    gas_e = jnp.asarray(emis, dtype=dtype)
    if not has_nr and not has_aero:
        return gas_e

    n_aero_ch = n_aerospc * N_MODE + 2 * N_MODE
    parts: list[jax.Array] = [gas_e]

    if has_nr:
        if nr_emis is None:
            parts.append(jnp.zeros((ny, nx, n_nr), dtype=dtype))
        else:
            parts.append(jnp.asarray(nr_emis, dtype=dtype))

    if has_aero:
        assert rho is not None
        rho_e = jnp.asarray(rho, dtype=dtype)
        if aero_emis is None:
            parts.append(jnp.zeros((ny, nx, n_aero_ch), dtype=dtype))
        else:
            ae_packed = jnp.asarray(pack_aero_fields(aero_emis), dtype=dtype)
            if ae_packed.ndim == 3:
                # Surface-only (ny, nx, n_aero_ch) -> divide by layer-0 air density
                parts.append(ae_packed / rho_e[0, :, :, None])
            elif ae_packed.ndim == 4:
                desid_lays = ae_packed.shape[0]
                parts.append(ae_packed / rho_e[:desid_lays, :, :, None])
            else:
                raise ValueError(
                    f"aero_emis packed ndim must be 3 or 4, got shape {ae_packed.shape}"
                )

    any_4d = any(p.ndim == 4 for p in parts)
    if not any_4d:
        return jnp.concatenate(parts, axis=-1)

    max_lays = max(p.shape[0] if p.ndim == 4 else 1 for p in parts)
    promoted: list[jax.Array] = []
    for p in parts:
        if p.ndim == 3:
            p4 = p[None, ...]
        else:
            p4 = p
        if p4.shape[0] < max_lays:
            pad_lays = max_lays - p4.shape[0]
            p4 = jnp.pad(p4, ((0, pad_lays), (0, 0), (0, 0), (0, 0)))
        promoted.append(p4)
    return jnp.concatenate(promoted, axis=-1)


def _vdiff_3d_packed(
    conc: jax.Array,
    ddep: jax.Array,
    met: Met3D,
    vd: jax.Array,
    emis: jax.Array,
    dt_sec: jax.Array,
    *,
    max_substeps: int,
    n_substeps: int | None,
    dd_conv: jax.Array | None,
    dens1: jax.Array | float | None,
    bidi_emis: jax.Array | None = None,
    sfc_hono_indices: tuple[int, int, int] | None = None,
    sfc_hono_lai: jax.Array | None = None,
    sfc_hono_purb: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run nested-``vmap`` ``vdiff_step`` over a packed ``(nz, ny, nx, n_tot)`` species array."""
    dtype = conc.dtype if jnp.issubdtype(conc.dtype, jnp.floating) else jnp.float64
    zf = jnp.asarray(met.zf, dtype=dtype)
    zh = jnp.asarray(met.zh, dtype=dtype)
    kz = jnp.asarray(met.kz, dtype=dtype)
    pbl = jnp.asarray(met.pbl, dtype=dtype)
    hol = jnp.asarray(met.hol, dtype=dtype)
    convct = jnp.asarray(met.convct, dtype=jnp.bool_)
    lcbl = jnp.asarray(met.lcbl, dtype=jnp.int32)
    temp = jnp.asarray(met.temp, dtype=dtype)
    pres = jnp.asarray(met.pres, dtype=dtype)
    h2o = jnp.asarray(met.h2o, dtype=dtype)
    rj = jnp.asarray(met.rj, dtype=dtype) if met.rj is not None else None
    rj_axis = 1 if rj is not None else None
    het = jnp.asarray(met.het, dtype=dtype)
    seawater = jnp.asarray(met.seawater, dtype=dtype)
    lsunlight = jnp.asarray(met.lsunlight, dtype=jnp.bool_)
    vd = jnp.asarray(vd, dtype=dtype)
    emis = jnp.asarray(emis, dtype=dtype)
    dt_vdiff = jnp.asarray(dt_sec, dtype=dtype)

    _, ny, nx, n_tot = conc.shape

    if emis.ndim == 3:
        if emis.shape != (ny, nx, n_tot):
            raise ValueError(
                f"3D emis must have shape {(ny, nx, n_tot)}, got {emis.shape}"
            )
        emis_y_axis = 0
        emis_x_axis = 0
    elif emis.ndim == 4:
        if emis.shape[1:] != (ny, nx, n_tot):
            raise ValueError(
                f"4D emis must have shape (desid_lays, {ny}, {nx}, {n_tot}), "
                f"got {emis.shape}"
            )
        emis_y_axis = 1
        emis_x_axis = 1
    else:
        raise ValueError(
            f"emis must be 3D (ny, nx, n_tot) or 4D (desid_lays, ny, nx, n_tot), "
            f"got {emis.shape}"
        )

    if dens1 is None:
        dens1_arg = None
        dens1_y_axis = None
        dens1_x_axis = None
    else:
        dens1_arr = jnp.asarray(dens1, dtype=jnp.float64)
        if dens1_arr.ndim == 0:
            dens1_arg = dens1_arr
            dens1_y_axis = None
            dens1_x_axis = None
        elif dens1_arr.shape == (ny, nx):
            dens1_arg = dens1_arr
            dens1_y_axis = 0
            dens1_x_axis = 0
        else:
            raise ValueError(
                f"dens1 must be scalar () or 2D {(ny, nx)}, got {dens1_arr.shape}"
            )

    def _col_vdiff(
        c_col: jax.Array,
        ddep_col: jax.Array,
        zf_col: jax.Array,
        zh_col: jax.Array,
        kz_col: jax.Array,
        pbl_col: jax.Array,
        hol_col: jax.Array,
        convct_col: jax.Array,
        lcbl_col: jax.Array,
        temp_col: jax.Array,
        pres_col: jax.Array,
        h2o_col: jax.Array,
        rj_col: jax.Array,
        het_col: jax.Array,
        sw_col: jax.Array,
        sun_col: jax.Array,
        vd_col: jax.Array,
        emis_col: jax.Array,
        dens1_col: jax.Array | None,
        bidi_col: jax.Array | None,
        lai_col: jax.Array | None,
        purb_col: jax.Array | None,
    ) -> ColumnState:
        col_state = ColumnState(conc=c_col, ddep=ddep_col)
        col_met = ColumnMet(
            zf=zf_col,
            zh=zh_col,
            kz=kz_col,
            pbl=pbl_col,
            hol=hol_col,
            convct=convct_col,
            lcbl=lcbl_col,
            temp=temp_col,
            pres=pres_col,
            h2o=h2o_col,
            rj=rj_col,
            het=het_col,
            seawater=sw_col,
            lsunlight=sun_col,
            vd=vd_col,
            emis=emis_col,
        )
        return vdiff_step(
            col_state,
            col_met,
            dt_vdiff,
            max_substeps=max_substeps,
            n_substeps=n_substeps,
            dd_conv=dd_conv,
            dens1=dens1_col,
            bidi_emis=bidi_col,
            sfc_hono_indices=sfc_hono_indices,
            sfc_hono_lai=lai_col,
            sfc_hono_purb=purb_col,
        )

    bidi_arg = jnp.asarray(bidi_emis, dtype=dtype) if bidi_emis is not None else None
    bidi_axis = 0 if bidi_arg is not None else None
    lai_arg = jnp.asarray(sfc_hono_lai, dtype=dtype) if sfc_hono_lai is not None else None
    lai_axis = 0 if lai_arg is not None else None
    purb_arg = jnp.asarray(sfc_hono_purb, dtype=dtype) if sfc_hono_purb is not None else None
    purb_axis = 0 if purb_arg is not None else None

    x_axes = (
        1, 0,
        1, 1, 1, 0, 0, 0, 0,
        1, 1, 1, rj_axis, 1, 1, 1,
        0, emis_x_axis, dens1_x_axis, bidi_axis, lai_axis, purb_axis,
    )
    y_axes = (
        1, 0,
        1, 1, 1, 0, 0, 0, 0,
        1, 1, 1, rj_axis, 1, 1, 1,
        0, emis_y_axis, dens1_y_axis, bidi_axis, lai_axis, purb_axis,
    )
    out_axes = ColumnState(conc=1, ddep=0)

    vmapped_x = jax.vmap(_col_vdiff, in_axes=x_axes, out_axes=out_axes)

    all_args = (
        conc, ddep,
        zf, zh, kz, pbl, hol, convct, lcbl,
        temp, pres, h2o, rj, het, seawater, lsunlight,
        vd, emis, dens1_arg, bidi_arg, lai_arg, purb_arg,
    )
    row_xs = tuple(
        jnp.moveaxis(a, ax, 0) if (ax is not None and a is not None) else None
        for a, ax in zip(all_args, y_axes)
    )

    # Scan over independent y-rows with per-row checkpointing so reverse-mode AD
    # never retains all (ny, nx, nz, n_tot) ACM2 substep intermediates at once.
    @partial(jax.checkpoint, prevent_cse=False)
    def _scan_row(_carry: None, row_in: tuple[jax.Array | None, ...]) -> tuple[None, ColumnState]:
        call_args = tuple(
            r if (ax is not None and orig is not None) else orig
            for r, orig, ax in zip(row_in, all_args, y_axes)
        )
        return None, vmapped_x(*call_args)

    _, out_rows = jax.lax.scan(_scan_row, None, row_xs)
    return jnp.moveaxis(out_rows.conc, 0, 1), out_rows.ddep


def _resolve_sfc_hono_inputs(
    enable_sfc_hono: bool,
    met: Met3D,
    *,
    ny: int,
    nx: int,
    n_spc: int,
    no2_idx: int | None,
    hono_idx: int | None,
    hno3_idx: int | None,
    sfc_hono_purb: jax.Array | None,
) -> tuple[tuple[int, int, int] | None, jax.Array | None, jax.Array | None]:
    """Validate and resolve `(indices, lai, purb)` for `CTM_SFC_HONO`."""
    if not enable_sfc_hono:
        return None, None, None
    if no2_idx is None or hono_idx is None or hno3_idx is None:
        raise ValueError(
            "enable_sfc_hono=True requires no2_idx, hono_idx, and hno3_idx "
            "(species indices for NO2, HONO, and HNO3)."
        )
    idx_tuple = (int(no2_idx), int(hono_idx), int(hno3_idx))
    if len(set(idx_tuple)) != 3 or any(i < 0 or i >= n_spc for i in idx_tuple):
        raise ValueError(
            f"SFC_HONO gas species indices {idx_tuple} must be 3 distinct indices in [0, {n_spc})."
        )
    if met.lai is not None:
        lai_2d = jnp.asarray(met.lai, dtype=jnp.float64)
    elif met.stage_aero_met is not None:
        lai_2d = jnp.asarray(met.stage_aero_met.lai, dtype=jnp.float64)
    else:
        raise ValueError(
            "enable_sfc_hono=True requires leaf area index `met.lai` "
            "(or `met.stage_aero_met.lai`), but both are None. "
            "Re-preprocess the bundle with LAI populated from METCRO2D."
        )
    if sfc_hono_purb is None:
        raise ValueError(
            "enable_sfc_hono=True requires urban fraction `grid.purb` / `sfc_hono_purb` "
            "of shape (ny, nx) [%], but got None."
        )
    purb_2d = jnp.asarray(sfc_hono_purb, dtype=jnp.float64)
    if lai_2d.shape != (ny, nx):
        raise ValueError(f"SFC_HONO lai must have shape {(ny, nx)}, got {lai_2d.shape}")
    if purb_2d.shape != (ny, nx):
        raise ValueError(f"SFC_HONO purb must have shape {(ny, nx)}, got {purb_2d.shape}")
    return idx_tuple, lai_2d, purb_2d


@op_scope("vdiff")
def vdiff_3d_step(
    state: State3D,
    met: Met3D,
    dt_sec: float | jax.Array,
    *,
    max_substeps: int = 1024,
    n_substeps: int | None = None,
    dd_conv: jax.Array | None = None,
    dens1: jax.Array | float | None = None,
    aero_table: AeroTable | None = None,
    nh3_nr_idx: int = 0,
    enable_grav_setl: bool = False,
    grav_setl_max_substeps: int = 11,
    grav_setl_n_substeps: int | None = None,
    aero_minchk: bool = True,
    enable_sfc_hono: bool = False,
    no2_idx: int | None = None,
    hono_idx: int | None = None,
    hno3_idx: int | None = None,
    sfc_hono_purb: jax.Array | None = None,
    return_sanity: bool = False,
) -> State3D | tuple[State3D, TransportNegStat, TransportNegStat]:
    """Advance ACM2 vertical diffusion, emissions, and dry deposition over all `(ny, nx)` columns.

    Vectorizes `vdiff_step` across horizontal dimensions `(ny, nx)` via nested
    `jax.vmap` without modifying `state.xy_first`. When `state.aero` or
    `state.nr_conc` are present, fuses all gas, `NR`, and density-normalized
    aerosol fields (`aero / rho`, matching CMAQ `CONV_CGRID`/`REV_CGRID`) into
    one vectorized ACM2 solve.

    Args:
        state: Input 3D prognostic state:
            - `state.conc`: Gas mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`.
            - `state.ddep`: Accumulated dry deposition, shape `(ny, nx, n_spc)`
              `[ppmV * m]` (or `[kg ha^-1]` when `dd_conv` is provided).
            - `state.xy_first`: Horizontal advection split flags, shape `(nz,)` `[bool]`.
            - `state.aero`: Optional 3D `AeroState` `[ug m^-3, # m^-3, m^2 m^-3]`.
            - `state.nr_conc`: Optional 3D `NR` gas mixing ratios `(nz, ny, nx, n_nr)` `[ppmV]`.
        met: Single-step `Met3D` meteorology, surface exchange, and optional aerosol/`NR`
            deposition/emission fields.
        dt_sec: Vertical diffusion integration interval, shape `()` `[s]`.
        max_substeps: Static upper bound on adaptive ACM2 substeps per column.
        n_substeps: Optional fixed static ACM2 substep count for jump-free AD
            across CFL thresholds.
        dd_conv: Optional CMAQ dry-deposition conversion factor for gas species,
            shape `(n_spc,)` `[kg ha^-1 / (ppmV * m * kg m^-3)]`. Applies strictly
            to gas `ddep` (`[kg ha^-1]`); `nr_ddep` remains in `[ppmV * m]` and
            `aero_ddep` remains in `[ug m^-2, # m^-2, m^2 m^-2]`.
        dens1: Optional layer-1 air mass density `[kg m^-3]` for gas `dd_conv`
            conversion, either scalar `()` or 2D `(ny, nx)`.

    Returns:
        Updated `State3D` with updated `conc`, `ddep`, and (when present) `aero`,
        `aero_ddep`, `nr_conc`, `nr_ddep`.
    """
    conc_raw = jnp.asarray(state.conc)
    dtype = conc_raw.dtype if jnp.issubdtype(conc_raw.dtype, jnp.floating) else jnp.float64
    conc = jnp.asarray(conc_raw, dtype=dtype)
    ddep = jnp.asarray(state.ddep, dtype=jnp.float64)
    dt_f64 = jnp.asarray(dt_sec, dtype=jnp.float64)
    dt_arr = jnp.asarray(dt_sec, dtype=dtype)

    if conc.ndim != 4:
        raise ValueError(
            f"state.conc must have shape (nz, ny, nx, n_spc), got {conc.shape}"
        )
    _, ny, nx, n_spc = conc.shape

    has_nr = state.nr_conc is not None
    has_aero = state.aero is not None

    sfc_hono_indices, sfc_hono_lai, sfc_hono_purb_2d = _resolve_sfc_hono_inputs(
        enable_sfc_hono,
        met,
        ny=ny,
        nx=nx,
        n_spc=n_spc,
        no2_idx=no2_idx,
        hono_idx=hono_idx,
        hno3_idx=hno3_idx,
        sfc_hono_purb=sfc_hono_purb,
    )

    # Fast untouched gas-only path (100% backward compatible)
    if not has_nr and not has_aero:
        vd = jnp.asarray(met.vd, dtype=dtype)
        emis = jnp.asarray(met.emis, dtype=dtype)
        conc_out, ddep_out = _vdiff_3d_packed(
            conc,
            ddep,
            met,
            vd,
            emis,
            dt_arr,
            max_substeps=max_substeps,
            n_substeps=n_substeps,
            dd_conv=dd_conv,
            dens1=dens1,
            sfc_hono_indices=sfc_hono_indices,
            sfc_hono_lai=sfc_hono_lai,
            sfc_hono_purb=sfc_hono_purb_2d,
        )
        st_out = State3D(
            conc=conc_out,
            ddep=ddep_out,
            xy_first=state.xy_first,
            wdep=state.wdep,
            nr_wdep=state.nr_wdep,
            aero_wdep=state.aero_wdep,
            hp_wdep=state.hp_wdep,
            abflux_state=state.abflux_state,
        )
        if return_sanity:
            return (
                st_out,
                compute_transport_neg_unpacked(conc_out, None, None),
                empty_transport_neg_stat(),
            )
        return st_out

    abflux_active = (
        has_nr
        and (state.abflux_state is not None)
        and (met.stage_bidi_met is not None)
        and (met.stage_aero_met is not None)
    )
    rho_f64 = _get_airdens_3d(met, dtype=jnp.float64) if (has_aero or abflux_active) else None
    rho = jnp.asarray(rho_f64, dtype=dtype) if rho_f64 is not None else None
    n_nr = state.nr_conc.shape[-1] if has_nr else 0
    n_aerospc = state.aero.mass.shape[3] if has_aero else 0
    n_aero_ch = n_aerospc * N_MODE + 2 * N_MODE if has_aero else 0

    # CMAQ vdiffproc.F L495-502 order:
    # 1. GET_DEPV (uses pre-SEDI state.aero; evaluated below)
    # 2. SEDI (gravitational settling updates aero prior to VDIFFACMX)
    aero_for_vdiff = state.aero
    grav_neg = empty_transport_neg_stat() if return_sanity else None
    if enable_grav_setl and has_aero:
        assert state.aero is not None
        eff_grav_table = aero_table if aero_table is not None else load_aero_table()
        aero_for_vdiff = grav_setl_3d_step(
            eff_grav_table,
            state.aero,
            jnp.asarray(met.temp, dtype=dtype),
            jnp.asarray(met.pres, dtype=dtype),
            jnp.asarray(met.zf, dtype=dtype),
            dt_arr,
            pres_in_atm=True,
            max_substeps=grav_setl_max_substeps,
            n_substeps=grav_setl_n_substeps,
            minchk=aero_minchk,
        )
        if return_sanity:
            grav_neg = compute_transport_neg_unpacked(None, None, aero_for_vdiff)

    packed_in = pack_transport_state(conc, state.nr_conc, aero_for_vdiff, rho)
    n_tot = packed_in.shape[-1]

    # Optional online CMAQ v6.0 STAGE NH3 bidirectional exchange (NH3_BIDI_MOD + STAGE_MOD)
    abflux_out = state.abflux_state
    bidi_emis_packed: jax.Array | None = None
    vd_nh3_override: jax.Array | None = None
    if abflux_active:
        assert (
            state.nr_conc is not None
            and state.abflux_state is not None
            and met.stage_bidi_met is not None
            and met.stage_aero_met is not None
            and rho_f64 is not None
        )
        sam = met.stage_aero_met
        sbm = met.stage_bidi_met
        c_nh3_sfc = jnp.asarray(state.nr_conc[0, :, :, nh3_nr_idx], dtype=jnp.float64)
        z2d = jnp.zeros((ny, nx), dtype=jnp.float64)
        (
            vd_nh3_override,
            bidi_nh3,
            bidi_ag,
            bidi_bio,
            g1_new,
            g2_new,
        ) = stage_nh3_bidi_step(
            c_nh3=c_nh3_sfc,
            gamma1=state.abflux_state.gamma1,
            gamma2=state.abflux_state.gamma2,
            dt_sec=dt_f64,
            dens1=rho_f64[0],
            temp2=sam.temp2,
            tempg=sam.tempg,
            q2=sbm.q2,
            qss_grnd=sbm.qss_grnd,
            ustar=sam.ustar,
            ra=_stage_ra(sam),
            rs=_stage_rs(sbm),
            rgrnd=sbm.rgrnd,
            lai=sam.lai,
            veg=sam.veg,
            z0=sam.z0,
            zh1=met.zh[0],
            soim1=sam.soim1,
            soim2=sbm.soim2,
            soit1=sbm.soit1,
            soit2=sam.soit2,
            wsat=sbm.wsat,
            wfc=sam.wfc,
            wwlt=sbm.wwlt,
            wres=sbm.wres,
            bslp=sbm.bslp,
            snocov=sbm.snocov,
            lwmask=sbm.lwmask,
            ocean=z2d,
            szone=z2d,
            seaice=sam.seaice,
            stage_lufrac=sam.stage_lufrac,
            mhp1=sbm.mhp1,
            mhp2=sbm.mhp2,
            bds1=sbm.bds1,
            bds2=sbm.bds2,
            knit1=sbm.knit1,
            knit2=sbm.knit2,
            frac_ag=sbm.frac_ag,
            frac_ir=sbm.frac_ir,
            c_gam=sbm.c_gam,
            wr=sam.wr,
            rn=sam.rn,
            rc=sam.rc,
        )
        # Wire bidi_emis specifically onto the NR NH3 channel (n_spc + nh3_nr_idx)
        bidi_emis_packed = jnp.zeros((ny, nx, n_tot), dtype=dtype).at[
            :, :, n_spc + nh3_nr_idx
        ].set(jnp.asarray(bidi_nh3, dtype=dtype))
        abflux_out = AbfluxState(
            gamma1=g1_new,
            gamma2=g2_new,
            nh3_bidi_emis=state.abflux_state.nh3_bidi_emis + dt_f64 * bidi_nh3,
            nh3_bidi_emis_ag=state.abflux_state.nh3_bidi_emis_ag + dt_f64 * bidi_ag,
            nh3_bidi_emis_bio=state.abflux_state.nh3_bidi_emis_bio + dt_f64 * bidi_bio,
        )

    # Assemble packed surface deposition velocities [m s^-1]
    vd_parts = [jnp.asarray(met.vd, dtype=dtype)]
    if has_nr:
        nr_vd_eff = (
            jnp.asarray(met.nr_vd, dtype=dtype)
            if met.nr_vd is not None
            else jnp.zeros((ny, nx, n_nr), dtype=dtype)
        )
        if vd_nh3_override is not None:
            nr_vd_eff = nr_vd_eff.at[:, :, nh3_nr_idx].set(
                jnp.asarray(vd_nh3_override, dtype=dtype)
            )
        vd_parts.append(nr_vd_eff)
    if has_aero:
        if met.stage_aero_met is not None:
            assert state.aero is not None and rho_f64 is not None
            eff_aero_table = aero_table if aero_table is not None else load_aero_table()
            sam = met.stage_aero_met
            aero_sfc = AeroState(
                mass=jnp.asarray(state.aero.mass[0], dtype=jnp.float64),
                num=jnp.asarray(state.aero.num[0], dtype=jnp.float64),
                srf=jnp.asarray(state.aero.srf[0], dtype=jnp.float64),
            )
            aero_vd_eff = stage_compute_aero_depv_e20(
                eff_aero_table,
                aero_sfc,
                temp2=sam.temp2,
                tempg=sam.tempg,
                prsfc=sam.prsfc,
                dens1=rho_f64[0],
                ustar=sam.ustar,
                ra=_stage_ra(sam),
                lai=sam.lai,
                veg=sam.veg,
                z0=sam.z0,
                zh1=met.zh[0],
                soim1=sam.soim1,
                soit2=sam.soit2,
                wfc=sam.wfc,
                seaice=sam.seaice,
                stage_lufrac=sam.stage_lufrac,
                wr=sam.wr,
                q2=sam.q2,
                qss_grnd=sam.qss_grnd,
                rn=sam.rn,
                rc=sam.rc,
            )
            vd_parts.append(jnp.asarray(pack_aero_fields(aero_vd_eff), dtype=dtype))
        else:
            vd_parts.append(
                jnp.asarray(pack_aero_fields(met.aero_vd), dtype=dtype)
                if met.aero_vd is not None
                else jnp.zeros((ny, nx, n_aero_ch), dtype=dtype)
            )
    vd_packed = jnp.concatenate(vd_parts, axis=-1)

    emis_packed = _pack_vdiff_emis(
        met.emis,
        met.nr_emis,
        met.aero_emis,
        rho,
        ny=ny,
        nx=nx,
        n_nr=n_nr,
        n_aerospc=n_aerospc,
        has_nr=has_nr,
        has_aero=has_aero,
        dtype=dtype,
    )

    # Validate dd_conv / dens1 consistency identically to vdiff_step
    if dd_conv is None and dens1 is not None:
        raise ValueError(
            "dens1 cannot be specified when dd_conv is None (would produce ambiguous "
            "hybrid ddep units). Pass dd_conv=cmaq_dd_conv(molwt) for [kg ha^-1], "
            "or omit both dd_conv and dens1 for [ppmV * m]."
        )

    dens1_gas: jax.Array | None = None
    dd_conv_gas: jax.Array | None = None
    if dd_conv is not None:
        dd_conv_gas = jnp.asarray(dd_conv, dtype=jnp.float64)
        if dens1 is None:
            dens1_gas = air_density_kg_m3(met.temp[0], met.pres[0], met.h2o[0])
        else:
            dens1_arr = jnp.asarray(dens1, dtype=jnp.float64)
            if dens1_arr.ndim == 0:
                dens1_gas = jnp.broadcast_to(dens1_arr, (ny, nx))
            elif dens1_arr.shape == (ny, nx):
                dens1_gas = dens1_arr
            else:
                raise ValueError(
                    f"dens1 must be scalar () or 2D {(ny, nx)}, got {dens1_arr.shape}"
                )

    # Accumulate raw per-step ddep increment [conc_unit * m] from zeros and convert
    # gas, NR, and aerosol dry deposition cleanly in their respective physical units
    # without cross-contaminating NR or aerosol channels with gas dd_conv / dens1.
    ddep_zero = jnp.zeros((ny, nx, n_tot), dtype=jnp.float64)
    packed_out, ddep_inc_raw = _vdiff_3d_packed(
        packed_in,
        ddep_zero,
        met,
        vd_packed,
        emis_packed,
        dt_arr,
        max_substeps=max_substeps,
        n_substeps=n_substeps,
        dd_conv=None,
        dens1=None,
        bidi_emis=bidi_emis_packed,
        sfc_hono_indices=sfc_hono_indices,
        sfc_hono_lai=sfc_hono_lai,
        sfc_hono_purb=sfc_hono_purb_2d,
    )

    conc_out, nr_out, aero_out = unpack_transport_state(
        packed_out,
        rho,
        n_spc=n_spc,
        n_nr=n_nr,
        n_aerospc=n_aerospc,
        has_nr=has_nr,
        has_aero=has_aero,
    )

    offset = n_spc
    gas_inc = ddep_inc_raw[..., :offset]
    if dd_conv_gas is not None:
        assert dens1_gas is not None
        gas_inc = gas_inc * dens1_gas[:, :, None] * dd_conv_gas[None, None, :]
    ddep_out = ddep + gas_inc

    nr_ddep_out = None
    if has_nr:
        nr_ddep_prev = (
            jnp.asarray(state.nr_ddep, dtype=jnp.float64)
            if state.nr_ddep is not None
            else jnp.zeros((ny, nx, n_nr), dtype=jnp.float64)
        )
        # Always [ppmV * m], unaffected by gas dd_conv / dens1
        nr_ddep_out = nr_ddep_prev + ddep_inc_raw[..., offset : offset + n_nr]
        offset += n_nr

    aero_ddep_out = None
    if has_aero:
        assert rho_f64 is not None
        aero_ddep_prev = (
            state.aero_ddep
            if state.aero_ddep is not None
            else AeroState(
                mass=jnp.zeros((ny, nx, n_aerospc, N_MODE), dtype=jnp.float64),
                num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
            )
        )
        # Multiply specific mixing-ratio increment [X kg_air^-1 * m] by the exact
        # layer-0 air density rho_f64[0] in float64 -> [ug m^-2, # m^-2, m^2 m^-2]
        aero_inc_packed = ddep_inc_raw[..., offset:] * rho_f64[0, :, :, None]
        aero_inc = unpack_aero_fields(aero_inc_packed, n_aerospc)
        aero_ddep_out = AeroState(
            mass=jnp.asarray(aero_ddep_prev.mass, dtype=jnp.float64) + aero_inc.mass,
            num=jnp.asarray(aero_ddep_prev.num, dtype=jnp.float64) + aero_inc.num,
            srf=jnp.asarray(aero_ddep_prev.srf, dtype=jnp.float64) + aero_inc.srf,
        )

    st_out = State3D(
        conc=conc_out,
        ddep=ddep_out,
        xy_first=state.xy_first,
        aero=aero_out,
        nr_conc=nr_out,
        aero_ddep=aero_ddep_out,
        nr_ddep=nr_ddep_out,
        wdep=state.wdep,
        nr_wdep=state.nr_wdep,
        aero_wdep=state.aero_wdep,
        hp_wdep=state.hp_wdep,
        abflux_state=abflux_out,
    )
    if return_sanity:
        assert grav_neg is not None
        return st_out, compute_transport_neg_unpacked(conc_out, nr_out, aero_out), grav_neg
    return st_out


class ROS3StepDiagnostics(NamedTuple):
    """Aggregated non-differentiable ROS3 step-budget diagnostics over a 3D step or hour.

    Attributes:
        unfinished_cells: Total count of ``(step, cell)`` evaluations where ROS3
            exhausted ``ros3_config.max_steps`` before reaching ``dt_sec`` (``int32``).
        max_shortfall_s: Largest remaining unintegrated time ``dt_sec - t_final`` ``[s]``
            across all cells/steps (``float64``, wrapped in ``stop_gradient``).
        max_steps_used: Maximum accepted ROS3 internal steps taken by any cell (``int32``).
        clamped_mass_by_species: Per-species accumulated positivity-clamped concentration
            ``sum(max(CONMIN - yp, 0))`` over accepted ROS3 steps summed across valid
            ``(step, cell)`` evaluations, shape ``(n_species,)`` ``[ppmV]``
            (``float64``, wrapped in ``stop_gradient``).
    """

    unfinished_cells: jax.Array
    max_shortfall_s: jax.Array
    max_steps_used: jax.Array
    clamped_mass_by_species: jax.Array


class ROS3UnfinishedError(RuntimeError):
    """Raised when ``fail_on_ros3_unfinished=True`` and ROS3 exhausts ``max_steps``."""

    def __init__(self, message: str, *, ros3_diag: ROS3StepDiagnostics) -> None:
        super().__init__(message)
        self.ros3_diag = ros3_diag


def _zero_ros3_step_diagnostics(n_species: int) -> ROS3StepDiagnostics:
    return ROS3StepDiagnostics(
        unfinished_cells=jnp.asarray(0, dtype=jnp.int32),
        max_shortfall_s=jnp.asarray(0.0, dtype=jnp.float64),
        max_steps_used=jnp.asarray(0, dtype=jnp.int32),
        clamped_mass_by_species=jnp.zeros((int(n_species),), dtype=jnp.float64),
    )


def _merge_ros3_step_diagnostics(
    a: ROS3StepDiagnostics, b: ROS3StepDiagnostics
) -> ROS3StepDiagnostics:
    return ROS3StepDiagnostics(
        unfinished_cells=a.unfinished_cells + b.unfinished_cells,
        max_shortfall_s=jax.lax.stop_gradient(jnp.maximum(a.max_shortfall_s, b.max_shortfall_s)),
        max_steps_used=jnp.maximum(a.max_steps_used, b.max_steps_used),
        clamped_mass_by_species=jax.lax.stop_gradient(
            a.clamped_mass_by_species + b.clamped_mass_by_species
        ),
    )


def _merge_opt_ros3_step_diagnostics(
    acc: ROS3StepDiagnostics | None,
    inc: ROS3StepDiagnostics | None,
    *,
    to_host: bool = True,
) -> ROS3StepDiagnostics | None:
    """Merge an optional :class:`ROS3StepDiagnostics` across multi-hour Python loops."""
    if inc is None:
        return acc
    inc_norm = _to_host_tree(inc) if to_host else inc
    if acc is None:
        return inc_norm
    if to_host:
        return ROS3StepDiagnostics(
            unfinished_cells=np.asarray(
                int(acc.unfinished_cells) + int(inc_norm.unfinished_cells), dtype=np.int32
            ),
            max_shortfall_s=np.asarray(
                max(float(acc.max_shortfall_s), float(inc_norm.max_shortfall_s)),
                dtype=np.float64,
            ),
            max_steps_used=np.asarray(
                max(int(acc.max_steps_used), int(inc_norm.max_steps_used)), dtype=np.int32
            ),
            clamped_mass_by_species=(
                np.asarray(acc.clamped_mass_by_species, dtype=np.float64)
                + np.asarray(inc_norm.clamped_mass_by_species, dtype=np.float64)
            ),
        )
    return _merge_ros3_step_diagnostics(acc, inc_norm)


class EBIStepDiagnostics(NamedTuple):
    """Aggregated per-step/per-hour diagnostics for the CMAQ v6.0 EBI solver.

    Attributes:
        total_iterations: Sum of backward-Euler iterations across all valid
            ``(step, cell)`` evaluations (``int64``).
        max_iterations: Maximum EBI iterations taken by any valid cell (``int32``).
        max_nbkups: Maximum step-halving depth (``NBKUPS``) across valid cells (``int32``).
        failed_cells: Count of valid ``(step, cell)`` evaluations where step halving
            reached ``DTC <= DTMIN`` (``int32``).
        extra_minutes_total: Total extra chemistry time ``[min]`` integrated beyond
            ``dt_sec / 60`` due to CMAQ's ``hrsolver.F`` L243/L404--410 substep-restart
            quirk, summed over valid ``(step, cell)`` evaluations (``float64``).
        max_extra_minutes: Maximum extra chemistry time ``[min]`` in any cell (``float64``).
        cells_with_extra_min: Count of valid ``(step, cell)`` evaluations where the
            substep-restart quirk triggered (``extra_min > 0``) (``int32``).
    """

    total_iterations: jax.Array
    max_iterations: jax.Array
    max_nbkups: jax.Array
    failed_cells: jax.Array
    extra_minutes_total: jax.Array
    max_extra_minutes: jax.Array
    cells_with_extra_min: jax.Array


def _zero_ebi_step_diagnostics() -> EBIStepDiagnostics:
    return EBIStepDiagnostics(
        total_iterations=jnp.asarray(0, dtype=jnp.int64),
        max_iterations=jnp.asarray(0, dtype=jnp.int32),
        max_nbkups=jnp.asarray(0, dtype=jnp.int32),
        failed_cells=jnp.asarray(0, dtype=jnp.int32),
        extra_minutes_total=jnp.asarray(0.0, dtype=jnp.float64),
        max_extra_minutes=jnp.asarray(0.0, dtype=jnp.float64),
        cells_with_extra_min=jnp.asarray(0, dtype=jnp.int32),
    )


def _merge_ebi_step_diagnostics(
    a: EBIStepDiagnostics, b: EBIStepDiagnostics
) -> EBIStepDiagnostics:
    return EBIStepDiagnostics(
        total_iterations=a.total_iterations + b.total_iterations,
        max_iterations=jnp.maximum(a.max_iterations, b.max_iterations),
        max_nbkups=jnp.maximum(a.max_nbkups, b.max_nbkups),
        failed_cells=a.failed_cells + b.failed_cells,
        extra_minutes_total=a.extra_minutes_total + b.extra_minutes_total,
        max_extra_minutes=jnp.maximum(a.max_extra_minutes, b.max_extra_minutes),
        cells_with_extra_min=a.cells_with_extra_min + b.cells_with_extra_min,
    )


def _merge_opt_ebi_step_diagnostics(
    acc: EBIStepDiagnostics | None,
    inc: EBIStepDiagnostics | None,
    *,
    to_host: bool = True,
) -> EBIStepDiagnostics | None:
    """Merge an optional :class:`EBIStepDiagnostics` across multi-hour Python loops."""
    if inc is None:
        return acc
    inc_norm = _to_host_tree(inc) if to_host else inc
    if acc is None:
        return inc_norm
    if to_host:
        return EBIStepDiagnostics(
            total_iterations=np.asarray(
                int(acc.total_iterations) + int(inc_norm.total_iterations), dtype=np.int64
            ),
            max_iterations=np.asarray(
                max(int(acc.max_iterations), int(inc_norm.max_iterations)), dtype=np.int32
            ),
            max_nbkups=np.asarray(
                max(int(acc.max_nbkups), int(inc_norm.max_nbkups)), dtype=np.int32
            ),
            failed_cells=np.asarray(
                int(acc.failed_cells) + int(inc_norm.failed_cells), dtype=np.int32
            ),
            extra_minutes_total=np.asarray(
                float(acc.extra_minutes_total) + float(inc_norm.extra_minutes_total),
                dtype=np.float64,
            ),
            max_extra_minutes=np.asarray(
                max(float(acc.max_extra_minutes), float(inc_norm.max_extra_minutes)),
                dtype=np.float64,
            ),
            cells_with_extra_min=np.asarray(
                int(acc.cells_with_extra_min) + int(inc_norm.cells_with_extra_min),
                dtype=np.int32,
            ),
        )
    return _merge_ebi_step_diagnostics(acc, inc_norm)


@op_scope("chem")
def chem_3d_step(
    rtab: RateTable,
    ktab: KineticsTable,
    conc: jax.Array,
    met: Met3D,
    dt_sec: float | jax.Array,
    *,
    config: ROS3Config = ROS3Config(),
    chem_solver: ChemSolver = "ros3",
    sparse_pattern: SparseLUPattern | None = None,
    het_override: jax.Array | None = None,
    rj_override: jax.Array | None = None,
    lsunlight_override: jax.Array | None = None,
    chunk_size: int | None = None,
    checkpoint_chunks: bool = False,
    return_diagnostics: bool = False,
    track_clamped_mass: bool | None = None,
    return_ebi_nbkups_idx: bool = False,
) -> (
    jax.Array
    | tuple[jax.Array, ROS3StepDiagnostics | EBIStepDiagnostics]
    | tuple[jax.Array, EBIStepDiagnostics, jax.Array]
):
    """Advance gas-phase CB6r5 chemistry across all `(nz, ny, nx)` grid cells.

    Vectorizes `chem_step` over all `nz * ny * nx` cells via `jax.vmap` (or
    memory-bounded `jax.lax.scan` over flattened chunks when `chunk_size` is
    set) and converts `dt_sec` `[s]` to `dt_min = dt_sec / 60.0` `[min]`.

    When `chunk_size` does not evenly divide `nz * ny * nx`, tail padding
    replicates the last real cell (`mode="edge"`) so dummy cells always carry
    physical `(temp, pres, h2o, conc)` and never produce `NaN`/`Inf` in
    `jax.grad`, `jax.jvp`, or 2nd-order AD.

    Args:
        rtab: Compiled `RateTable` for the chemical mechanism.
        ktab: Compiled `KineticsTable` for the chemical mechanism.
        conc: Gas-phase mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`.
        met: Single-step `Met3D` containing 3D chemistry inputs:
            - `met.temp`: Air temperature, shape `(nz, ny, nx)` `[K]`.
            - `met.pres`: Air pressure, shape `(nz, ny, nx)` `[atm]`.
            - `met.h2o`: Water vapor mixing ratio, shape `(nz, ny, nx)` `[ppmV]`.
            - `met.rj`: Photolysis rates, shape `(nz, ny, nx, n_photab)` `[min^-1]`.
            - `met.het`: Heterogeneous rates, shape `(nz, ny, nx, n_hetero)`
              `[CMAQ native / min]` (used when `het_override is None`).
            - `met.seawater`: Open-ocean fraction, shape `(nz, ny, nx)`
              `[dimensionless]`.
            - `met.lsunlight`: Daytime photolysis mask, shape `(nz, ny, nx)`
              `[bool]`.
        dt_sec: Chemistry integration interval, shape `()` `[s]`.
        config: `ROS3Config` tolerances and step bounds.
        sparse_pattern: Optional `SparseLUPattern` (e.g., `model.sparse_lu`)
            for Markowitz sparse LU factorization (dense LU if `None`).
        het_override: Optional dynamically computed `KHETERO` array, shape
            `(nz, ny, nx, n_hetero)` `[ppm^(1 - nreact) min^-1]`.
        chunk_size: Optional flattened cell batch size `>= 1` (e.g., `4096`
            for 280k-cell A100 runs) executed via `jax.lax.scan` to bound peak
            VRAM. `None` or `>= nz * ny * nx` runs a single flat `jax.vmap`.
        checkpoint_chunks: If `True` and `chunk_size` is active, wrap each
            scanned chunk in `jax.checkpoint` to minimize reverse-mode AD VRAM.

    Returns:
        Updated gas-phase mixing ratios `conc_next`, shape
        `(nz, ny, nx, n_spc)` `[ppmV]`.
    """
    conc_arr = jnp.asarray(conc, dtype=jnp.float64)
    if conc_arr.ndim != 4:
        raise ValueError(
            f"conc must have shape (nz, ny, nx, n_spc), got {conc_arr.shape}"
        )
    nz, ny, nx, n_spc = conc_arr.shape
    n_cells = nz * ny * nx
    dt_min = jnp.asarray(dt_sec, dtype=jnp.float64) / 60.0
    het_arr = (
        jnp.asarray(het_override, dtype=jnp.float64)
        if het_override is not None
        else jnp.asarray(met.het, dtype=jnp.float64)
    )
    if rj_override is not None:
        rj_arr = jnp.asarray(rj_override, dtype=jnp.float64)
    elif met.rj is not None:
        rj_arr = jnp.asarray(met.rj, dtype=jnp.float64)
    else:
        raise ValueError(
            "met.rj is None and rj_override was not supplied; either populate met.rj "
            "or enable inline photolysis (phot_met + phot_table + optics_table)."
        )
    lsun_arr = (
        jnp.asarray(lsunlight_override, dtype=jnp.bool_)
        if lsunlight_override is not None
        else jnp.asarray(met.lsunlight, dtype=jnp.bool_)
    )

    if chem_solver not in ("ros3", "ebi"):
        raise ValueError(f"Unsupported chem_solver={chem_solver!r}; expected 'ros3' or 'ebi'.")

    def _cell_chem(
        c: jax.Array,
        t: jax.Array,
        p: jax.Array,
        w: jax.Array,
        j: jax.Array,
        h: jax.Array,
        sw: jax.Array,
        sun: jax.Array,
    ):
        return chem_step(
            rtab,
            ktab,
            c,
            t,
            p,
            w,
            j,
            h,
            sw,
            sun,
            dt_min,
            config=config,
            sparse_pattern=sparse_pattern,
            solver=chem_solver,
            return_diagnostics=return_diagnostics,
            track_clamped_mass=track_clamped_mass,
        )

    def _agg_diag(
        diag, valid_mask: jax.Array | None = None
    ) -> ROS3StepDiagnostics | EBIStepDiagnostics:
        if chem_solver == "ebi":
            n_iter = diag.n_iter if valid_mask is None else jnp.where(valid_mask, diag.n_iter, 0)
            nbkups = (
                diag.max_nbkups if valid_mask is None else jnp.where(valid_mask, diag.max_nbkups, 0)
            )
            failed = diag.failed if valid_mask is None else (diag.failed & valid_mask)
            extra_m = (
                diag.extra_min if valid_mask is None else jnp.where(valid_mask, diag.extra_min, 0.0)
            )
            has_extra = extra_m > 0.0
            return EBIStepDiagnostics(
                total_iterations=jnp.sum(n_iter.astype(jnp.int64), dtype=jnp.int64),
                max_iterations=jnp.max(n_iter.astype(jnp.int32)),
                max_nbkups=jnp.max(nbkups.astype(jnp.int32)),
                failed_cells=jnp.sum(failed.astype(jnp.int32), dtype=jnp.int32),
                extra_minutes_total=jnp.sum(extra_m, dtype=jnp.float64),
                max_extra_minutes=jnp.max(extra_m),
                cells_with_extra_min=jnp.sum(has_extra.astype(jnp.int32), dtype=jnp.int32),
            )
        unfin = diag.unfinished if valid_mask is None else (diag.unfinished & valid_mask)
        shortfall_s = jax.lax.stop_gradient(diag.time_shortfall_min * 60.0)
        clamped_c = jax.lax.stop_gradient(diag.clamped_mass)
        if valid_mask is not None:
            shortfall_s = jnp.where(valid_mask, shortfall_s, 0.0)
            steps_valid = jnp.where(valid_mask, diag.n_steps, 0)
            clamped_c = jnp.where(valid_mask[:, None], clamped_c, 0.0)
        else:
            steps_valid = diag.n_steps
        return ROS3StepDiagnostics(
            unfinished_cells=jnp.sum(unfin.astype(jnp.int32), dtype=jnp.int32),
            max_shortfall_s=jax.lax.stop_gradient(jnp.max(shortfall_s)),
            max_steps_used=jnp.max(steps_valid.astype(jnp.int32)),
            clamped_mass_by_species=jax.lax.stop_gradient(jnp.sum(clamped_c, axis=0)),
        )

    flat_inputs = (
        conc_arr.reshape((n_cells, n_spc)),
        jnp.asarray(met.temp, dtype=jnp.float64).reshape((n_cells,)),
        jnp.asarray(met.pres, dtype=jnp.float64).reshape((n_cells,)),
        jnp.asarray(met.h2o, dtype=jnp.float64).reshape((n_cells,)),
        rj_arr.reshape((n_cells, -1)),
        het_arr.reshape((n_cells, -1)),
        jnp.asarray(met.seawater, dtype=jnp.float64).reshape((n_cells,)),
        lsun_arr.reshape((n_cells,)),
    )

    want_ebi_idx = bool(return_diagnostics and return_ebi_nbkups_idx and chem_solver == "ebi")

    def _ebi_nbkups_argmax(diag_nbkups: jax.Array, valid_mask: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
        nb = (
            diag_nbkups.astype(jnp.int32)
            if valid_mask is None
            else jnp.where(valid_mask, diag_nbkups.astype(jnp.int32), jnp.int32(-1))
        )
        local_idx = jnp.argmax(nb).astype(jnp.int32)
        max_nb = nb[local_idx]
        return max_nb, local_idx

    if chunk_size is None:
        if return_diagnostics:
            out_flat, diag_flat = jax.vmap(_cell_chem)(*flat_inputs)
            agg = _agg_diag(diag_flat)
            if want_ebi_idx:
                max_nb, idx_nb = _ebi_nbkups_argmax(diag_flat.max_nbkups)
                ebi_idx = jnp.where(max_nb > 0, idx_nb, jnp.int32(-1))
                return out_flat.reshape((nz, ny, nx, n_spc)), agg, ebi_idx
            return out_flat.reshape((nz, ny, nx, n_spc)), agg
        out_flat = jax.vmap(_cell_chem)(*flat_inputs)
        return out_flat.reshape((nz, ny, nx, n_spc))

    cs = int(chunk_size)
    if cs < 1:
        raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size}")
    if cs >= n_cells:
        if return_diagnostics:
            out_flat, diag_flat = jax.vmap(_cell_chem)(*flat_inputs)
            agg = _agg_diag(diag_flat)
            if want_ebi_idx:
                max_nb, idx_nb = _ebi_nbkups_argmax(diag_flat.max_nbkups)
                ebi_idx = jnp.where(max_nb > 0, idx_nb, jnp.int32(-1))
                return out_flat.reshape((nz, ny, nx, n_spc)), agg, ebi_idx
            return out_flat.reshape((nz, ny, nx, n_spc)), agg
        out_flat = jax.vmap(_cell_chem)(*flat_inputs)
        return out_flat.reshape((nz, ny, nx, n_spc))

    n_chunks = (n_cells + cs - 1) // cs
    n_pad = n_chunks * cs
    pad = n_pad - n_cells

    def _pad_and_chunk(arr: jax.Array) -> jax.Array:
        if pad > 0:
            # Replicate the last real cell (never zero-pad) so T/P/H2O stay strictly physical
            pad_width = ((0, pad),) + ((0, 0),) * (arr.ndim - 1)
            arr = jnp.pad(arr, pad_width, mode="edge")
        return arr.reshape((n_chunks, cs) + arr.shape[1:])

    chunked_inputs = tuple(_pad_and_chunk(a) for a in flat_inputs)

    if return_diagnostics:
        valid_flat = jnp.arange(n_pad, dtype=jnp.int32) < n_cells
        valid_chunks = valid_flat.reshape((n_chunks, cs))
        merge_diag = (
            _merge_ebi_step_diagnostics if chem_solver == "ebi" else _merge_ros3_step_diagnostics
        )
        zero_diag = (
            _zero_ebi_step_diagnostics()
            if chem_solver == "ebi"
            else _zero_ros3_step_diagnostics(n_spc)
        )

        if want_ebi_idx:
            chunk_offsets = jnp.arange(n_chunks, dtype=jnp.int32) * jnp.int32(cs)

            def _scan_body_diag_ebi(carry, scan_in):
                diag_acc, best_idx = carry
                chunk_in, valid_mask, c_off = scan_in
                y_chunk, d_chunk = jax.vmap(_cell_chem)(*chunk_in)
                c_agg = _agg_diag(d_chunk, valid_mask)
                c_max_nb, c_local_i = _ebi_nbkups_argmax(d_chunk.max_nbkups, valid_mask)
                c_global_i = jnp.where(c_max_nb > 0, c_off + c_local_i, jnp.int32(-1))
                take_c = (c_max_nb > diag_acc.max_nbkups) | ((best_idx < 0) & (c_global_i >= 0))
                best_next = jnp.where(take_c, c_global_i, best_idx)
                diag_next = merge_diag(diag_acc, c_agg)
                return (diag_next, best_next), y_chunk

            if checkpoint_chunks:
                _scan_body_diag_ebi = jax.checkpoint(_scan_body_diag_ebi)

            (diag_tot, best_ebi_idx), out_chunks = jax.lax.scan(
                _scan_body_diag_ebi,
                (zero_diag, jnp.asarray(-1, dtype=jnp.int32)),
                (chunked_inputs, valid_chunks, chunk_offsets),
            )
            out_flat = out_chunks.reshape((n_pad, n_spc))[:n_cells]
            return out_flat.reshape((nz, ny, nx, n_spc)), diag_tot, best_ebi_idx

        def _scan_body_diag(diag_acc, scan_in):
            chunk_in, valid_mask = scan_in
            y_chunk, d_chunk = jax.vmap(_cell_chem)(*chunk_in)
            diag_next = merge_diag(diag_acc, _agg_diag(d_chunk, valid_mask))
            return diag_next, y_chunk

        if checkpoint_chunks:
            _scan_body_diag = jax.checkpoint(_scan_body_diag)

        diag_tot, out_chunks = jax.lax.scan(
            _scan_body_diag, zero_diag, (chunked_inputs, valid_chunks)
        )
        out_flat = out_chunks.reshape((n_pad, n_spc))[:n_cells]
        return out_flat.reshape((nz, ny, nx, n_spc)), diag_tot

    def _scan_body(_carry, chunk_in):
        return None, jax.vmap(_cell_chem)(*chunk_in)

    if checkpoint_chunks:
        _scan_body = jax.checkpoint(_scan_body)

    _, out_chunks = jax.lax.scan(_scan_body, None, chunked_inputs)
    out_flat = out_chunks.reshape((n_pad, n_spc))[:n_cells]
    return out_flat.reshape((nz, ny, nx, n_spc))


class TransportDensityBounds(NamedTuple):
    """Start- and end-of-sync-step air density fields for CMAQ ``COUPLE``/``ZADV``/``DECOUPLE`` timing.

    CMAQ v6.0 (``couplewrf.F``, ``zadvppmwrf.F``, ``sciproc.F``) couples gases with start-of-step
    ``DENSA_J`` and aerosols with start-of-step ``JACOBM``, uses start-of-step ``DENSA_J`` as the
    ``ZADV`` reference (``RHOJM1``), decouples gases by the advected ``RHOJ``, and decouples aerosols
    by end-of-step ``JACOBM``. MCIP writes ``DENSA_J = DENS * JACOBM`` (``ctmproc.f90``), so
    ``JACOBM = DENSA_J / DENS`` is recovered from the bundle's ``rhoj`` and ``airdens``.

    Attributes:
        rhoj_start: Start-of-step ``DENSA_J``, shape ``(nz, ny, nx)`` ``[kg m^-2]``.
        airdens_start: Start-of-step ``DENS``, shape ``(nz, ny, nx)`` ``[kg m^-3]``.
        rhoj_end: End-of-step meteorological ``DENSA_J``, shape ``(nz, ny, nx)`` ``[kg m^-2]``.
        airdens_end: End-of-step ``DENS``, shape ``(nz, ny, nx)`` ``[kg m^-3]``.
    """

    rhoj_start: jax.Array
    airdens_start: jax.Array
    rhoj_end: jax.Array
    airdens_end: jax.Array


def _transport_forward_block(
    conc: jax.Array,
    nr_conc: jax.Array | None,
    aero: AeroState | None,
    xy_first: jax.Array,
    rhoj0: jax.Array,
    rho: jax.Array | None,
    u_arr: jax.Array,
    v_arr: jax.Array,
    k11bar: jax.Array,
    k22bar: jax.Array,
    dt_cfl: jax.Array,
    met: Met3D,
    grid: Grid3D,
    dt_arr: jax.Array,
    *,
    hdiff_bc: BoundaryCondition,
    hadv_max_substeps: int,
    hadv_cfl: float = 0.75,
    hadv_n_substeps: int | jax.Array | None,
    hdiff_max_substeps: int,
    hdiff_n_substeps: int | None,
    zadv_epsf: float,
    zadv_max_vel_iter: int,
    zadv_max_cfl_iter: int,
    zadv_zero_top_flux: bool,
    aero_table: AeroTable | None = None,
    aero_icbc_check: bool = True,
    bc_aero_m2wet: bool = False,
    bc_aero_m2use: bool = True,
    density_bounds: TransportDensityBounds | None = None,
    return_sanity: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, AeroState | None, jax.Array, jax.Array]
    | tuple[
        jax.Array,
        jax.Array | None,
        AeroState | None,
        jax.Array,
        jax.Array,
        TransportNegStat,
        TransportNegStat,
        TransportNegStat,
    ]
):
    """Run ``COUPLE -> HADV -> ZADV -> HDIFF -> DECOUPLE`` on packed gas/NR/aerosol fields.

    ``rhoj0``/``rho`` are the sync-step (mid-step) met values used for the lateral boundary
    coupling, as in CMAQ ``rdbcon.F``. With ``density_bounds``, the interior ``COUPLE`` and the
    ``ZADV`` reference density use start-of-step ``DENSA_J`` (aerosols ``JACOBM``), and aerosols
    are decoupled by end-of-step ``JACOBM`` (see :class:`TransportDensityBounds`). Without it,
    ``rhoj0``/``rho`` are used throughout.
    """
    has_nr = nr_conc is not None
    has_aero = aero is not None
    n_spc = conc.shape[-1]
    n_nr = nr_conc.shape[-1] if has_nr else 0
    n_aerospc = aero.mass.shape[3] if has_aero else 0

    if density_bounds is not None:
        rhoj_cpl = jnp.asarray(density_bounds.rhoj_start, dtype=rhoj0.dtype)
        rho_cpl = (
            jnp.asarray(density_bounds.airdens_start, dtype=rho.dtype) if rho is not None else None
        )
    else:
        rhoj_cpl, rho_cpl = rhoj0, rho

    # COUPLE: gases/NR q = DENSA_J * C; aerosols q = (DENSA_J / DENS) * A = JACOBM * A
    c_packed = pack_transport_state(conc, nr_conc, aero, rho_cpl)
    bcon_packed = _pack_bcon(
        met,
        conc,
        nr_conc,
        aero,
        rhoj0,
        rho,
        aero_table=aero_table,
        aero_icbc_check=aero_icbc_check,
        bc_aero_m2wet=bc_aero_m2wet,
        bc_aero_m2use=bc_aero_m2use,
    )

    q0 = rhoj_cpl[..., None] * c_packed
    q1, rhoj1, xy1 = hadv_coupled_step(
        q0,
        rhoj_cpl,
        u_arr,
        v_arr,
        grid.dx1,
        grid.dx2,
        dt_arr,
        bcon=bcon_packed,
        xy_first=xy_first,
        max_substeps=hadv_max_substeps,
        cfl_max=hadv_cfl,
        n_substeps=hadv_n_substeps,
    )
    hadv_neg = (
        compute_transport_neg_packed(
            q1,
            rhoj1,
            (rhoj_cpl / rho_cpl) if (has_aero and rho_cpl is not None) else None,
            n_spc=n_spc,
            n_nr=n_nr,
            n_aerospc=n_aerospc,
            has_nr=has_nr,
            has_aero=has_aero,
        )
        if return_sanity
        else None
    )
    q2, rhoj_end, _ = zadv_coupled_step(
        q1,
        rhoj1,
        rhoj_cpl,
        dt_arr,
        x3face=grid.x3face,
        epsf=zadv_epsf,
        max_vel_iter=zadv_max_vel_iter,
        max_cfl_iter=zadv_max_cfl_iter,
        zero_top_flux=zadv_zero_top_flux,
    )
    if return_sanity:
        if has_aero and density_bounds is not None:
            jac_zadv = jnp.asarray(density_bounds.rhoj_end, dtype=rhoj_end.dtype) / jnp.asarray(
                density_bounds.airdens_end, dtype=rhoj_end.dtype
            )
        elif has_aero and rho is not None:
            jac_zadv = rhoj_end / rho
        else:
            jac_zadv = None
        zadv_neg = compute_transport_neg_packed(
            q2,
            rhoj_end,
            jac_zadv,
            n_spc=n_spc,
            n_nr=n_nr,
            n_aerospc=n_aerospc,
            has_nr=has_nr,
            has_aero=has_aero,
        )
    else:
        zadv_neg = None
    q3 = hdiff_coupled_step(
        q2,
        rhoj_end,
        k11bar,
        k22bar,
        grid.dx1,
        grid.dx2,
        dt_arr,
        dt_cfl=dt_cfl,
        bc=hdiff_bc,
        max_substeps=hdiff_max_substeps,
        n_substeps=hdiff_n_substeps,
    )
    # DECOUPLE: gases/NR by the advected RHOJ; aerosols by end-of-step JACOBM when bounds are given.
    c_end = q3 / rhoj_end[..., None]
    rho_unpack = rho
    if density_bounds is not None and rho is not None:
        # unpack multiplies aerosols by rho_unpack: (q / rhoj_adv) * rhoj_adv * DENS_end / DENSA_J_end
        # = q / JACOBM_end.
        rho_unpack = (
            rhoj_end
            * jnp.asarray(density_bounds.airdens_end, dtype=rhoj_end.dtype)
            / jnp.asarray(density_bounds.rhoj_end, dtype=rhoj_end.dtype)
        )
    conc_out, nr_out, aero_out = unpack_transport_state(
        c_end,
        rho_unpack,
        n_spc=n_spc,
        n_nr=n_nr,
        n_aerospc=n_aerospc,
        has_nr=has_nr,
        has_aero=has_aero,
    )
    if return_sanity:
        assert hadv_neg is not None and zadv_neg is not None
        hdiff_neg = compute_transport_neg_unpacked(conc_out, nr_out, aero_out)
        return conc_out, nr_out, aero_out, rhoj_end, xy1, hadv_neg, zadv_neg, hdiff_neg
    return conc_out, nr_out, aero_out, rhoj_end, xy1


def _transport_mirrored_block(
    conc: jax.Array,
    nr_conc: jax.Array | None,
    aero: AeroState | None,
    xy_first: jax.Array,
    rhoj_mid: jax.Array,
    rho: jax.Array | None,
    u_arr: jax.Array,
    v_arr: jax.Array,
    k11bar: jax.Array,
    k22bar: jax.Array,
    dt_cfl: jax.Array,
    met: Met3D,
    grid: Grid3D,
    dt_arr: jax.Array,
    *,
    hdiff_bc: BoundaryCondition,
    hadv_max_substeps: int,
    hadv_cfl: float = 0.75,
    hadv_n_substeps: int | jax.Array | None,
    hdiff_max_substeps: int,
    hdiff_n_substeps: int | None,
    zadv_epsf: float,
    zadv_max_vel_iter: int,
    zadv_max_cfl_iter: int,
    zadv_zero_top_flux: bool,
    aero_table: AeroTable | None = None,
    aero_icbc_check: bool = True,
    bc_aero_m2wet: bool = False,
    bc_aero_m2use: bool = True,
    return_sanity: bool = False,
) -> (
    tuple[jax.Array, jax.Array | None, AeroState | None, jax.Array]
    | tuple[
        jax.Array,
        jax.Array | None,
        AeroState | None,
        jax.Array,
        TransportNegStat,
        TransportNegStat,
        TransportNegStat,
    ]
):
    """Run mirrored ``COUPLE -> HDIFF -> HADV -> ZADV -> DECOUPLE`` for Strang post-step."""
    has_nr = nr_conc is not None
    has_aero = aero is not None
    n_spc = conc.shape[-1]
    n_nr = nr_conc.shape[-1] if has_nr else 0
    n_aerospc = aero.mass.shape[3] if has_aero else 0

    c_packed = pack_transport_state(conc, nr_conc, aero, rho)
    bcon_packed = _pack_bcon(
        met,
        conc,
        nr_conc,
        aero,
        rhoj_mid,
        rho,
        aero_table=aero_table,
        aero_icbc_check=aero_icbc_check,
        bc_aero_m2wet=bc_aero_m2wet,
        bc_aero_m2use=bc_aero_m2use,
    )

    q4 = rhoj_mid[..., None] * c_packed
    jac_mid = (rhoj_mid / rho) if (return_sanity and has_aero and rho is not None) else None
    q5 = hdiff_coupled_step(
        q4,
        rhoj_mid,
        k11bar,
        k22bar,
        grid.dx1,
        grid.dx2,
        dt_arr,
        dt_cfl=dt_cfl,
        bc=hdiff_bc,
        max_substeps=hdiff_max_substeps,
        n_substeps=hdiff_n_substeps,
    )
    hdiff_neg = (
        compute_transport_neg_packed(
            q5,
            rhoj_mid,
            jac_mid,
            n_spc=n_spc,
            n_nr=n_nr,
            n_aerospc=n_aerospc,
            has_nr=has_nr,
            has_aero=has_aero,
        )
        if return_sanity
        else None
    )
    q6, rhoj6, xy2 = hadv_coupled_step(
        q5,
        rhoj_mid,
        u_arr,
        v_arr,
        grid.dx1,
        grid.dx2,
        dt_arr,
        bcon=bcon_packed,
        xy_first=xy_first,
        max_substeps=hadv_max_substeps,
        cfl_max=hadv_cfl,
        n_substeps=hadv_n_substeps,
    )
    hadv_neg = (
        compute_transport_neg_packed(
            q6,
            rhoj6,
            jac_mid,
            n_spc=n_spc,
            n_nr=n_nr,
            n_aerospc=n_aerospc,
            has_nr=has_nr,
            has_aero=has_aero,
        )
        if return_sanity
        else None
    )
    q7, rhoj_end, _ = zadv_coupled_step(
        q6,
        rhoj6,
        rhoj_mid,
        dt_arr,
        x3face=grid.x3face,
        epsf=zadv_epsf,
        max_vel_iter=zadv_max_vel_iter,
        max_cfl_iter=zadv_max_cfl_iter,
        zero_top_flux=zadv_zero_top_flux,
    )
    c_post = q7 / rhoj_end[..., None]
    conc_out, nr_out, aero_out = unpack_transport_state(
        c_post,
        rho,
        n_spc=n_spc,
        n_nr=n_nr,
        n_aerospc=n_aerospc,
        has_nr=has_nr,
        has_aero=has_aero,
    )
    if return_sanity:
        assert hadv_neg is not None and hdiff_neg is not None
        zadv_neg = compute_transport_neg_unpacked(conc_out, nr_out, aero_out)
        return conc_out, nr_out, aero_out, xy2, hadv_neg, zadv_neg, hdiff_neg
    return conc_out, nr_out, aero_out, xy2


def _chem_and_aero_block(
    rtab: RateTable,
    ktab: KineticsTable,
    conc: jax.Array,
    nr_conc: jax.Array | None,
    aero: AeroState | None,
    met: Met3D,
    grid: Grid3D,
    rho: jax.Array | None,
    dt_arr: jax.Array,
    *,
    ros3_config: ROS3Config,
    chem_solver: ChemSolver,
    sparse_pattern: SparseLUPattern | None,
    chem_chunk_size: int | None,
    chem_checkpoint_chunks: bool,
    checkpoint_operators: bool,
    phot_active: bool,
    phot_table: PhotTable | None,
    optics_table: OpticsTable | None,
    o3_idx: int | None,
    no2_idx: int | None,
    phot_chunk_y: int | None,
    phot_checkpoint_chunks: bool,
    cldproc_active: bool,
    aq_table: AqDataTable | None,
    cld_chunk_y: int | None,
    cld_checkpoint_chunks: bool,
    cld_res_batch_size: int | None,
    cld_conv_batch_size: int | None,
    acm_max_substeps: int,
    aqchem_max_substeps: int,
    aqchem_smooth_ph: bool,
    cld_check_convergence: bool,
    aero_active: bool,
    aero_map: AeroMechMap | None,
    aero_chunk_z: int | None,
    aero_checkpoint_chunks: bool,
    volinorg_dt_substep_max: float,
    volinorg_n_substeps: int | None,
    aero_fastcoag: bool,
    aero_coag_moments: int,
    aero_do_modemerge: bool,
    aero_minchk: bool,
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    volinorg_stop_grad_coarse_rev: bool = False,
    pvo3_active: bool = False,
    phot_cloud_optics_active: bool = False,
    phot_use_acm_cloud: bool = True,
    phot_aero_optics_active: bool = False,
    return_aod_550: bool = False,
    return_ros3_diagnostics: bool = False,
    track_ros3_clamped_mass: bool | None = None,
    return_sanity: bool = False,
) -> tuple[Any, ...]:
    """Run exact CMAQ ``sciproc.F`` block: ``[PHOT ->] [CLDPROC ->] [KHETERO ->] CHEM [-> PVO3] [-> AERO]``.

    Note on inline ``PHOT`` cloud coupling:
        In CMAQ v6.0, ``RESTRANS`` and ``SUBTRANS`` returned by ``CLDPROC`` are
        diagnostic-only outputs (written solely to ``CTM_WET_DEP_2`` and never
        read by ``phot.F``). Running ``PHOT`` before ``CLDPROC`` matches
        ``sciproc.F`` L291-296. When ``phot_cloud_optics_active=True`` and
        ``met.cloud_met`` is populated, ``phot_3d_step`` additionally computes
        ``CAL_CFRAC_3D`` (when ``pm.cldfrac is None``), resolved ``QR/QS/QG``
        aggregate hydrometeor optics (``GET_AGGREGATE_OPTICS``), and (when
        ``phot_use_acm_cloud=True``) two-pass ``USE_ACM_CLOUD`` subgrid
        convective cloud attenuation via ``compute_acm_cloud_props_3d``.
    """
    out_dtype = conc.dtype if jnp.issubdtype(conc.dtype, jnp.floating) else jnp.float64
    conc = jnp.asarray(conc, dtype=jnp.float64)
    nr_conc = jnp.asarray(nr_conc, dtype=jnp.float64) if nr_conc is not None else None
    aero = (
        AeroState(
            mass=jnp.asarray(aero.mass, dtype=jnp.float64),
            num=jnp.asarray(aero.num, dtype=jnp.float64),
            srf=jnp.asarray(aero.srf, dtype=jnp.float64),
        )
        if aero is not None
        else None
    )
    rho = jnp.asarray(rho, dtype=jnp.float64) if rho is not None else None
    dt_arr = jnp.asarray(dt_arr, dtype=jnp.float64)

    def _cast_tier1_outputs(
        c_out: jax.Array,
        nr_out: jax.Array | None,
        a_out: AeroState | None,
    ) -> tuple[jax.Array, jax.Array | None, AeroState | None]:
        if out_dtype == jnp.float64:
            return c_out, nr_out, a_out
        return (
            jnp.asarray(c_out, dtype=out_dtype),
            jnp.asarray(nr_out, dtype=out_dtype) if nr_out is not None else None,
            (
                AeroState(
                    mass=jnp.asarray(a_out.mass, dtype=out_dtype),
                    num=jnp.asarray(a_out.num, dtype=out_dtype),
                    srf=jnp.asarray(a_out.srf, dtype=out_dtype),
                )
                if a_out is not None
                else None
            ),
        )

    rj_eff: jax.Array | None = None
    lsun_eff: jax.Array | None = None
    aod_550_step: jax.Array | None = None
    if phot_active:
        assert phot_table is not None and optics_table is not None
        assert o3_idx is not None and no2_idx is not None
        assert met.phot_met is not None

        def _run_phot(c_in, a_in, m_in, dx1_in):
            pm = m_in.phot_met
            assert pm is not None
            lwc_eff = pm.lwc
            iwc_eff = pm.iwc
            rwc_eff = None
            swc_eff = None
            gwc_eff = None
            cf_eff = pm.cldfrac
            acm_clouds_eff = None
            acm_cfrac_eff = None
            acm_lwc_eff = None
            acm_iwc_eff = None
            acm_rwc_eff = None
            acm_gwc_eff = None
            tau_aero_eff = None
            ssa_aero_eff = None
            g_aero_eff = None
            aod_550_out = None

            if phot_aero_optics_active:
                assert aero_map is not None and a_in is not None
                aero_opt = compute_aero_optics_3d(
                    aero_map.aero_table,
                    optics_table,
                    a_in,
                    m_in.zf,
                    minchk=aero_minchk,
                    chunk_y=phot_chunk_y,
                    checkpoint_chunks=phot_checkpoint_chunks,
                )
                tau_aero_eff = aero_opt.tau_aero
                ssa_aero_eff = aero_opt.ssa_aero
                g_aero_eff = aero_opt.g_aero
                aod_550_out = aero_opt.aod_550

            if phot_cloud_optics_active and m_in.cloud_met is not None:
                cm = m_in.cloud_met
                rho_p = _get_airdens_3d(m_in)
                mscale = 1.0e3 * rho_p
                lwc_eff = jnp.maximum(cm.qc, 0.0) * mscale
                iwc_eff = jnp.maximum(cm.qi, 0.0) * mscale
                rwc_eff = jnp.maximum(cm.qr, 0.0) * mscale
                swc_eff = jnp.maximum(cm.qs, 0.0) * mscale
                gwc_eff = jnp.maximum(cm.qg, 0.0) * mscale

                if cf_eff is None:
                    qv_p = jnp.maximum(jnp.asarray(m_in.h2o, dtype=jnp.float64), 0.0) * (
                        1.0e-6 * _CLD_MVOMA
                    )
                    cf_eff = compute_cfrac_3d(
                        m_in.temp,
                        m_in.pres * _CLD_STDATMPA,
                        qv_p,
                        cm.qc,
                        cm.qi,
                        cm.qs,
                        cm.qg,
                    )
                cf_eff = apply_cfrac_2d_filter(cf_eff, m_in.zf)

                if phot_use_acm_cloud:
                    acm_props = compute_acm_cloud_props_3d(
                        m_in.temp,
                        m_in.pres,
                        m_in.h2o,
                        m_in.zf,
                        m_in.zh,
                        m_in.pbl,
                        cm,
                        dx1_in,
                    )
                    acm_clouds_eff = acm_props.acm_clouds
                    acm_cfrac_eff = acm_props.acm_cfrac
                    acm_lwc_eff = acm_props.acm_qc * mscale
                    acm_iwc_eff = acm_props.acm_qi * mscale
                    acm_rwc_eff = acm_props.acm_qr * mscale
                    acm_gwc_eff = acm_props.acm_qg * mscale

            rj_out = phot_3d_step(
                phot_table,
                optics_table,
                m_in.temp,
                m_in.pres,
                m_in.zf,
                m_in.zh,
                c_in[..., o3_idx],
                c_in[..., no2_idx],
                pm.cos_sza,
                pm.rsqd,
                zsfc=pm.zsfc,
                total_o3_col=pm.total_o3_col,
                albedo=pm.albedo,
                lwc=lwc_eff,
                iwc=iwc_eff,
                rwc=rwc_eff,
                swc=swc_eff,
                gwc=gwc_eff,
                cldfrac=cf_eff,
                owater_frac=pm.owater_frac,
                seaice_frac=pm.seaice_frac,
                snow_frac=pm.snow_frac,
                tau_aero=tau_aero_eff,
                ssa_aero=ssa_aero_eff,
                g_aero=g_aero_eff,
                acm_clouds=acm_clouds_eff,
                acm_cfrac=acm_cfrac_eff,
                acm_lwc=acm_lwc_eff,
                acm_iwc=acm_iwc_eff,
                acm_rwc=acm_rwc_eff,
                acm_gwc=acm_gwc_eff,
                chunk_y=phot_chunk_y,
                checkpoint_chunks=phot_checkpoint_chunks,
            )
            if return_aod_550 and phot_aero_optics_active:
                return rj_out, aod_550_out
            return rj_out

        if checkpoint_operators:
            _run_phot = jax.checkpoint(_run_phot)

        dx1_cld = (
            grid.dx1
            if jnp.ndim(grid.dx1) == 0
            else jnp.asarray(grid.dx1, dtype=jnp.float64)[jnp.asarray(grid.dx1).shape[0] // 2]
        )
        if return_aod_550 and phot_aero_optics_active:
            rj_eff, aod_550_step = _run_phot(conc, aero, met, dx1_cld)
        else:
            rj_eff = _run_phot(conc, aero, met, dx1_cld)
        cos_sza_2d = jnp.asarray(met.phot_met.cos_sza, dtype=jnp.float64)
        lsun_eff = jnp.broadcast_to((cos_sza_2d > COS85)[None, :, :], conc.shape[:3])

    wdep_inc: jax.Array | None = None
    nr_wdep_inc: jax.Array | None = None
    aero_wdep_inc: AeroState | None = None
    hp_wdep_inc: jax.Array | None = None
    if cldproc_active:
        assert aq_table is not None and met.cloud_met is not None
        rho_cld = rho if rho is not None else _get_airdens_3d(met)
        cosz_fb = met.phot_met.cos_sza if met.phot_met is not None else None

        def _run_cldproc(c_in, nr_in, a_in, m_in, r_in, dx1_in, dt_in):
            assert m_in.cloud_met is not None
            return cldproc_3d_step(
                aq_table,
                c_in,
                nr_in,
                a_in,
                m_in.temp,
                m_in.pres,
                m_in.h2o,
                m_in.zf,
                m_in.zh,
                m_in.pbl,
                r_in,
                m_in.cloud_met,
                dx1_in,
                dt_in,
                cosz_fallback=cosz_fb,
                chunk_y=cld_chunk_y,
                checkpoint_chunks=cld_checkpoint_chunks,
                res_batch_size=cld_res_batch_size,
                conv_batch_size=cld_conv_batch_size,
                acm_max_substeps=acm_max_substeps,
                aqchem_max_substeps=aqchem_max_substeps,
                aqchem_smooth_ph=aqchem_smooth_ph,
                check_convergence=cld_check_convergence,
            )

        if checkpoint_operators:
            _run_cldproc = jax.checkpoint(_run_cldproc)

        dx1_cld = (
            grid.dx1
            if jnp.ndim(grid.dx1) == 0
            else jnp.asarray(grid.dx1, dtype=jnp.float64)[jnp.asarray(grid.dx1).shape[0] // 2]
        )
        cld_res = _run_cldproc(conc, nr_conc, aero, met, rho_cld, dx1_cld, dt_arr)
        conc = cld_res.conc
        nr_conc = cld_res.nr_conc
        aero = cld_res.aero
        wdep_inc = cld_res.wdep
        nr_wdep_inc = cld_res.nr_wdep
        aero_wdep_inc = cld_res.aero_wdep
        hp_wdep_inc = cld_res.hp_wdep

    want_ebi_idx = bool(return_sanity and return_ros3_diagnostics and chem_solver == "ebi")

    def _run_chem(c_in, m_in, h_in, rj_in, lsun_in, dt_in):
        return chem_3d_step(
            rtab,
            ktab,
            c_in,
            m_in,
            dt_in,
            config=ros3_config,
            chem_solver=chem_solver,
            sparse_pattern=sparse_pattern,
            het_override=h_in,
            rj_override=rj_in,
            lsunlight_override=lsun_in,
            chunk_size=chem_chunk_size,
            checkpoint_chunks=chem_checkpoint_chunks,
            return_diagnostics=return_ros3_diagnostics,
            track_clamped_mass=track_ros3_clamped_mass,
            return_ebi_nbkups_idx=want_ebi_idx,
        )

    if checkpoint_operators:
        _run_chem = jax.checkpoint(_run_chem)

    ros3_diag: ROS3StepDiagnostics | EBIStepDiagnostics | None = None
    ebi_nbkups_idx = jnp.asarray(-1, dtype=jnp.int32)
    if not aero_active:
        if want_ebi_idx:
            conc_chem, ros3_diag, ebi_nbkups_idx = _run_chem(conc, met, None, rj_eff, lsun_eff, dt_arr)
        elif return_ros3_diagnostics:
            conc_chem, ros3_diag = _run_chem(conc, met, None, rj_eff, lsun_eff, dt_arr)
        else:
            conc_chem = _run_chem(conc, met, None, rj_eff, lsun_eff, dt_arr)
        if pvo3_active:
            assert (
                o3_idx is not None
                and met.pv is not None
                and met.pvo3_lat is not None
                and met.pvo3_gc is not None
            )
            conc_chem = pvo3_step(
                conc_chem,
                met.pres,
                met.pv,
                met.pvo3_lat,
                met.pvo3_gc,
                o3_idx=o3_idx,
                pres_in_atm=True,
            )
        c_ret, nr_ret, a_ret = _cast_tier1_outputs(conc_chem, nr_conc, aero)
        if return_sanity:
            ninf64 = jax.lax.stop_gradient(jnp.asarray(-jnp.inf, dtype=jnp.float64))
            z32 = jnp.asarray(0, dtype=jnp.int32)
            chem_aero_sanity = (
                ninf64,
                z32,
                ninf64,
                z32,
                jax.lax.stop_gradient(jnp.zeros((0,), dtype=jnp.float64)),
                jnp.zeros((0,), dtype=jnp.int32),
                ninf64,
                z32,
                ninf64,
                z32,
                ebi_nbkups_idx,
            )
            base_out = (
                c_ret,
                nr_ret,
                a_ret,
                wdep_inc,
                nr_wdep_inc,
                aero_wdep_inc,
                hp_wdep_inc,
                ros3_diag,
                chem_aero_sanity,
            )
            return (*base_out, aod_550_step) if return_aod_550 else base_out
        base_out = (c_ret, nr_ret, a_ret, wdep_inc, nr_wdep_inc, aero_wdep_inc, hp_wdep_inc, ros3_diag)
        return (*base_out, aod_550_step) if return_aod_550 else base_out

    assert aero_map is not None and aero is not None and rho is not None

    # 1. Dynamic heterogeneous rates KHETERO from current aerosol, gas & photolysis state
    def _run_khetero(a_in, c_in, m_in, rj_in, lsun_in, r_in):
        rj_k = rj_in if rj_in is not None else m_in.rj
        lsun_k = lsun_in if lsun_in is not None else m_in.lsunlight
        return compute_khetero_3d(
            aero_map,
            a_in,
            c_in,
            m_in.temp,
            m_in.pres,
            m_in.h2o,
            rj=rj_k,
            lsunlight=lsun_k,
            airdens=r_in,
            chunk_z=aero_chunk_z,
            checkpoint_chunks=aero_checkpoint_chunks,
            minchk=aero_minchk,
            return_wet_m2=return_sanity,
        )

    def _run_aero(c_in, nr_in, a_in, m_in, r_in, dt_in):
        # 4. Extract updated aerosol species [ppmV -> ug m^-3] & HETCHEM_UPDATE_AERO srf
        aero_chem_mass = extract_aero_from_chem_conc(aero_map, c_in, a_in, r_in)
        aero_after_chem = hetchem_update_aero_srf(
            aero_map.aero_table, a_in, aero_chem_mass, minchk=aero_minchk
        )
        # 5. Full AEROPROC (ORGAER -> VOLINORG -> COAG/MODEMERGE) + counter reset
        return aero_3d_step(
            aero_map,
            c_in,
            nr_in,
            aero_after_chem,
            m_in.temp,
            m_in.pres,
            m_in.h2o,
            dt_in,
            airdens=r_in,
            chunk_z=aero_chunk_z,
            checkpoint_chunks=aero_checkpoint_chunks,
            volinorg_dt_substep_max=volinorg_dt_substep_max,
            volinorg_n_substeps=volinorg_n_substeps,
            fastcoag=aero_fastcoag,
            coag_moments=aero_coag_moments,
            do_modemerge=aero_do_modemerge,
            minchk=aero_minchk,
            isorropia_compat=isorropia_compat,
            volinorg_stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
            return_wet_m2=return_sanity,
        )

    if checkpoint_operators:
        _run_khetero = jax.checkpoint(_run_khetero)
        _run_aero = jax.checkpoint(_run_aero)

    wet_m2_khet: jax.Array | None = None
    if return_sanity:
        het_3d, wet_m2_khet = _run_khetero(aero, conc, met, rj_eff, lsun_eff, rho)
    else:
        het_3d = _run_khetero(aero, conc, met, rj_eff, lsun_eff, rho)

    # 2. Inject mechanism-embedded aerosol species [ug m^-3 -> ppmV] & zero counters
    conc_in_chem = inject_aero_into_chem_conc(
        aero_map, conc, aero, rho, zero_counters=True
    )

    # 3. Gas-phase + heterogeneous ROS3 chemistry
    if want_ebi_idx:
        conc_after_chem, ros3_diag, ebi_nbkups_idx = _run_chem(
            conc_in_chem, met, het_3d, rj_eff, lsun_eff, dt_arr
        )
    elif return_ros3_diagnostics:
        conc_after_chem, ros3_diag = _run_chem(conc_in_chem, met, het_3d, rj_eff, lsun_eff, dt_arr)
    else:
        conc_after_chem = _run_chem(conc_in_chem, met, het_3d, rj_eff, lsun_eff, dt_arr)

    # 3b. Optional CMAQ v6.0 PVO3 stratospheric O3 scaling (sciproc.F L313-320)
    if pvo3_active:
        assert (
            o3_idx is not None
            and met.pv is not None
            and met.pvo3_lat is not None
            and met.pvo3_gc is not None
        )
        conc_after_chem = pvo3_step(
            conc_after_chem,
            met.pres,
            met.pv,
            met.pvo3_lat,
            met.pvo3_gc,
            o3_idx=o3_idx,
            pres_in_atm=True,
        )

    # 4-5. HETCHEM_UPDATE_AERO + Full AEROPROC (checkpointed as one block)
    wet_m2_aero: jax.Array | None = None
    if return_sanity:
        conc_fin, nr_fin, aero_fin, wet_m2_aero = _run_aero(
            conc_after_chem, nr_conc, aero, met, rho, dt_arr
        )
    else:
        conc_fin, nr_fin, aero_fin = _run_aero(
            conc_after_chem, nr_conc, aero, met, rho, dt_arr
        )
    c_ret, nr_ret, a_ret = _cast_tier1_outputs(conc_fin, nr_fin, aero_fin)
    if return_sanity:
        wet_m2_step = (
            jnp.maximum(wet_m2_khet, wet_m2_aero)
            if (wet_m2_khet is not None and wet_m2_aero is not None)
            else (wet_m2_aero if wet_m2_aero is not None else wet_m2_khet)
        )
        mw, mwi, m2, m2i, na, nai, nt, nti = compute_aero_sanity_scalars(
            aero_map.aero_table, aero_fin, wet_m2_j=wet_m2_step
        )
        kh, khi = compute_khetero_sanity(het_3d)
        chem_aero_sanity = (mw, mwi, m2, m2i, kh, khi, na, nai, nt, nti, ebi_nbkups_idx)
        base_out = (
            c_ret,
            nr_ret,
            a_ret,
            wdep_inc,
            nr_wdep_inc,
            aero_wdep_inc,
            hp_wdep_inc,
            ros3_diag,
            chem_aero_sanity,
        )
        return (*base_out, aod_550_step) if return_aod_550 else base_out
    base_out = (c_ret, nr_ret, a_ret, wdep_inc, nr_wdep_inc, aero_wdep_inc, hp_wdep_inc, ros3_diag)
    return (*base_out, aod_550_step) if return_aod_550 else base_out


def _resolve_cldproc_active(
    met: Met3D,
    aq_table: AqDataTable | None,
    enable_cldproc: bool | None,
) -> bool:
    """Determine whether inline CMAQ ``ACM_AE7`` cloud processing should run and validate inputs."""
    if enable_cldproc is False:
        return False
    if enable_cldproc is True:
        if met.cloud_met is None:
            raise ValueError("enable_cldproc=True requires met.cloud_met (CloudMet3D)")
        if aq_table is None:
            raise ValueError("enable_cldproc=True requires aq_table=build_aq_data_table(...)")
        return True
    if met.cloud_met is not None and aq_table is not None:
        return True
    return False


def _accum_wdep(
    state: State3D,
    wdep_inc: jax.Array | None,
    nr_wdep_inc: jax.Array | None,
    aero_wdep_inc: AeroState | None,
    hp_wdep_inc: jax.Array | None,
) -> tuple[jax.Array | None, jax.Array | None, AeroState | None, jax.Array | None]:
    """Accumulate per-step wet deposition increments onto ``state``'s wetdep fields."""
    if wdep_inc is None:
        return state.wdep, state.nr_wdep, state.aero_wdep, state.hp_wdep
    wdep_out = (
        jnp.asarray(state.wdep, dtype=jnp.float64) + wdep_inc
        if state.wdep is not None
        else wdep_inc
    )
    nr_wdep_out = None
    if nr_wdep_inc is not None:
        nr_wdep_out = (
            jnp.asarray(state.nr_wdep, dtype=jnp.float64) + nr_wdep_inc
            if state.nr_wdep is not None
            else nr_wdep_inc
        )
    aero_wdep_out = None
    if aero_wdep_inc is not None:
        if state.aero_wdep is not None:
            aero_wdep_out = AeroState(
                mass=jnp.asarray(state.aero_wdep.mass, dtype=jnp.float64) + aero_wdep_inc.mass,
                num=jnp.asarray(state.aero_wdep.num, dtype=jnp.float64) + aero_wdep_inc.num,
                srf=jnp.asarray(state.aero_wdep.srf, dtype=jnp.float64) + aero_wdep_inc.srf,
            )
        else:
            aero_wdep_out = aero_wdep_inc
    hp_wdep_out = None
    if hp_wdep_inc is not None:
        hp_wdep_out = (
            jnp.asarray(state.hp_wdep, dtype=jnp.float64) + hp_wdep_inc
            if state.hp_wdep is not None
            else hp_wdep_inc
        )
    return wdep_out, nr_wdep_out, aero_wdep_out, hp_wdep_out


def _resolve_inline_phot_active(
    met: Met3D,
    phot_table: PhotTable | None,
    optics_table: OpticsTable | None,
    o3_idx: int | None,
    no2_idx: int | None,
    enable_inline_phot: bool | None,
) -> bool:
    """Determine whether live inline photolysis (`phot_3d_step`) should run and validate inputs."""
    if enable_inline_phot is False:
        return False
    if enable_inline_phot is True:
        if met.phot_met is None:
            raise ValueError("enable_inline_phot=True requires met.phot_met (PhotMet3D)")
        if phot_table is None or optics_table is None:
            raise ValueError("enable_inline_phot=True requires both phot_table and optics_table")
        if o3_idx is None or no2_idx is None:
            raise ValueError(
                "enable_inline_phot=True requires o3_idx and no2_idx "
                "(e.g., mech.species_index['O3'], mech.species_index['NO2'])"
            )
        return True
    # enable_inline_phot is None (auto): activate when phot_met + tables are supplied
    if met.phot_met is not None and phot_table is not None and optics_table is not None:
        if o3_idx is None or no2_idx is None:
            raise ValueError(
                "Inline photolysis auto-enabled by met.phot_met + phot_table/optics_table, "
                "but o3_idx / no2_idx were not provided."
            )
        return True
    return False


def _resolve_aero_active(
    state: State3D,
    aero_map: AeroMechMap | None,
    enable_aero: bool | None,
) -> bool:
    """Determine whether coupled ``KHETERO + AERO`` physics should run and validate inputs."""
    if enable_aero is False:
        return False
    if enable_aero is True:
        if state.aero is None:
            raise ValueError("enable_aero=True requires state.aero to be populated (not None)")
        if aero_map is None:
            raise ValueError("enable_aero=True requires aero_map=build_aero_mech_map(mech)")
        return True
    # enable_aero is None (auto): activate whenever both state.aero and aero_map are provided
    if state.aero is not None and aero_map is not None:
        return True
    return False


def step_3d(
    rtab: RateTable,
    ktab: KineticsTable,
    state: State3D,
    met: Met3D,
    grid: Grid3D,
    dt_sec: float | jax.Array,
    *,
    splitting: SplittingScheme = "sequential",
    ros3_config: ROS3Config = ROS3Config(),
    chem_solver: ChemSolver = "ros3",
    sparse_pattern: SparseLUPattern | None = None,
    chem_chunk_size: int | None = None,
    chem_checkpoint_chunks: bool = False,
    checkpoint_operators: bool = False,
    hdiff_bc: BoundaryCondition = "zero_flux",
    vdiff_max_substeps: int = 1024,
    vdiff_n_substeps: int | None = None,
    hadv_max_substeps: int = 256,
    hadv_cfl: float = 0.75,
    hadv_n_substeps: int | jax.Array | None = None,
    hdiff_max_substeps: int = 1024,
    hdiff_n_substeps: int | None = None,
    zadv_epsf: float = 1.0e-3,
    zadv_max_vel_iter: int = 50,
    zadv_max_cfl_iter: int = 30,
    zadv_zero_top_flux: bool = True,
    dd_conv: jax.Array | None = None,
    dens1: jax.Array | float | None = None,
    aero_map: AeroMechMap | None = None,
    enable_aero: bool | None = None,
    aero_chunk_z: int | None = None,
    aero_checkpoint_chunks: bool = False,
    volinorg_dt_substep_max: float = AERO_DYN_TSTEP,
    volinorg_n_substeps: int | None = None,
    aero_fastcoag: bool = True,
    aero_coag_moments: int = 2,
    aero_do_modemerge: bool = True,
    aero_minchk: bool = True,
    aero_icbc_check: bool = True,
    bc_aero_m2wet: bool = False,
    bc_aero_m2use: bool = True,
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    volinorg_stop_grad_coarse_rev: bool = False,
    phot_table: PhotTable | None = None,
    optics_table: OpticsTable | None = None,
    o3_idx: int | None = None,
    no2_idx: int | None = None,
    enable_inline_phot: bool | None = None,
    enable_phot_cloud_optics: bool = False,
    phot_use_acm_cloud: bool = True,
    enable_phot_aero_optics: bool = True,
    phot_chunk_y: int | None = None,
    phot_checkpoint_chunks: bool = False,
    aq_table: AqDataTable | None = None,
    enable_cldproc: bool | None = None,
    cld_chunk_y: int | None = None,
    cld_checkpoint_chunks: bool = False,
    cld_res_batch_size: int | None = None,
    cld_conv_batch_size: int | None = None,
    acm_max_substeps: int = 128,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    cld_check_convergence: bool = True,
    enable_grav_setl: bool = False,
    grav_setl_max_substeps: int = 11,
    grav_setl_n_substeps: int | None = None,
    enable_pvo3: bool = False,
    enable_sfc_hono: bool = False,
    hono_idx: int | None = None,
    hno3_idx: int | None = None,
    precision: PrecisionMode = "fp64",
    return_ros3_diagnostics: bool = False,
    track_ros3_clamped_mass: bool | None = None,
    transport_density_bounds: TransportDensityBounds | None = None,
    return_sanity_diagnostics: bool = False,
    return_aod_550: bool = False,
) -> Any:
    """Advance the 3D CMAQ model (gas-only or coupled gas + aerosol) by one sync step `dt_sec`.

    Operator splitting modes:
    - `splitting="sequential"` (default): CMAQ v6.0 `sciproc.F` Lie splitting:
        `VDIFF(dt) -> COUPLE(rhoj) -> HADV(dt) -> ZADV(dt) -> HDIFF(dt) -> DECOUPLE(rhoj_end)`
        `-> [PHOT] -> [CLDPROC] -> [KHETERO] -> CHEM(dt) -> [HETCHEM_UPDATE_AERO -> AERO(dt)]`
    - `splitting="strang"`: Symmetric Strang splitting around chemistry/aerosol:
        1. `VDIFF(dt/2)`
        2. `COUPLE(rhoj) -> HADV(dt/2) -> ZADV(dt/2) -> HDIFF(dt/2) -> DECOUPLE(rhoj_mid)`
        3. `[PHOT] -> [CLDPROC] -> [KHETERO] -> CHEM(dt) -> [HETCHEM_UPDATE_AERO -> AERO(dt)]`
        4. `COUPLE(rhoj_mid) -> HDIFF(dt/2) -> HADV(dt/2) -> ZADV(dt/2) -> DECOUPLE(rhoj_end)`
        5. `VDIFF(dt/2)`

    Inline photolysis scope:
        When enabled, ``PHOT`` runs before ``CLDPROC`` (matching ``sciproc.F``)
        using resolved-cloud ``PhotMet3D`` fields (``lwc``, ``iwc``, ``cldfrac``).
        When ``enable_phot_cloud_optics=True`` and ``met.cloud_met`` is provided,
        ``PHOT`` also computes online ``CAL_CFRAC_3D`` when ``cldfrac is None``,
        includes ``QR``/``QS``/``QG`` aggregate hydrometeor optics
        (``GET_AGGREGATE_OPTICS``), and performs CMAQ's 2-pass subgrid convective
        cloud blend (``USE_ACM_CLOUD``) when ``phot_use_acm_cloud=True``.
        ``CLDPROC`` transmissivities ``RESTRANS``/``SUBTRANS`` remain
        diagnostic-only in CMAQ v6.0.

    Backward compatibility:
        When `state.aero is None` (or `enable_aero=False`), gas-phase-only execution
        matches the original gas-only driver identically.

    Args:
        rtab: Compiled `RateTable` for the chemical mechanism.
        ktab: Compiled `KineticsTable` for the chemical mechanism.
        state: Input prognostic `State3D` (`conc: (nz, ny, nx, n_spc) [ppmV]`,
            optional `aero: AeroState [ug m^-3, # m^-3, m^2 m^-3]`, optional
            `nr_conc: (nz, ny, nx, n_nr) [ppmV]`).
        met: Single-step `Met3D` meteorology, transport, chemistry, emissions,
            deposition, and lateral BCON fields.
        grid: Static `Grid3D` (`dx1 [m]`, `dx2 [m]`, `x3face`, optional `msfd2`).
        dt_sec: Synchronization time step, shape `()` `[s]`.
        splitting: Operator-splitting scheme (`"sequential"` default or `"strang"`).
        ros3_config: `ROS3Config` tolerances and step bounds for chemistry.
        sparse_pattern: Optional `SparseLUPattern` (e.g., `model.sparse_lu`).
        hdiff_bc: Lateral boundary condition for `HDIFF` (`"zero_flux"` or `"cmaq_dirichlet"`).
        vdiff_max_substeps: Bounded substep budget for adaptive `VDIFF`.
        vdiff_n_substeps: Optional static substep override for `VDIFF`.
        hadv_max_substeps: Bounded substep budget for adaptive `HADV`.
        hadv_cfl:
            Courant limit for adaptive `HADV` substeps (CMAQ `CTM_ADV_CFL`; CMAQ v6.0's code default
            is 0.75, and the EPA 12SE1/12US1 run scripts set 0.95).
        hadv_n_substeps: Optional static `int` or `(nz,)` substep override for `HADV`.
        hdiff_max_substeps: Bounded substep budget for adaptive `HDIFF`.
        hdiff_n_substeps: Optional static substep override for `HDIFF`.
        zadv_epsf: Relative flux tolerance in `VPPM` velocity adjustment.
        zadv_max_vel_iter: Maximum `VPPM` velocity-adjustment iterations.
        zadv_max_cfl_iter: Maximum per-column vertical CFL subcycling iterations.
        zadv_zero_top_flux: Enforce exact zero top mass flux in `ZADV`.
        dd_conv: Optional CMAQ dry-deposition conversion factor, shape `(n_spc,)`
            `[kg ha^-1 / (ppmV * m * kg m^-3)]`.
        dens1: Optional layer-1 air density `[kg m^-3]`, scalar `()` or 2D `(ny, nx)`.
        aero_map: Optional compiled `AeroMechMap` enabling `KHETERO` and `AERO`.
        enable_aero: Optional explicit toggle (`None` activates when both `state.aero`
            and `aero_map` are provided; `False` skips `KHETERO` and `AERO`).
        aero_chunk_z: Optional vertical chunk size for memory-safe `jax.lax.scan`
            in `compute_khetero_3d` and `aero_3d_step`.
        aero_checkpoint_chunks: If `True`, checkpoint vertical chunks inside `AERO`.
        volinorg_dt_substep_max: Maximum coarse-mode `VOLINORG` sub-step `[s]` (default `90.0`).
        volinorg_n_substeps: Optional static `VOLINORG` sub-step count.
        aero_fastcoag: Use `GETCOAGS` (`True`) or Gauss-Hermite (`False`) in `COAG`.
        aero_coag_moments: Number of coagulating moments (`2` or `3`).
        aero_do_modemerge: Enable Aitken-to-Accumulation mode merging (`True`).
        aero_minchk: Enforce CMAQ minimum concentration floors in `KHETERO`/`AERO`.
        transport_density_bounds: Optional start/end-of-step `DENSA_J`/`DENS`
            (:class:`TransportDensityBounds`) for CMAQ `COUPLE`/`ZADV`/aerosol `DECOUPLE`
            timing in `splitting="sequential"`; `run_3d_hour` supplies it. `None` uses
            `met.rhoj`/`DENS` throughout (ignored for `"strang"`).

    Returns:
        Updated `State3D` with updated `conc`, `ddep`, `xy_first`, and (when present)
        `aero`, `nr_conc`, `aero_ddep`, `nr_ddep`.
    """
    if splitting not in ("strang", "sequential"):
        raise ValueError(
            f"Unsupported splitting={splitting!r}; expected 'strang' or 'sequential'."
        )

    aero_active = _resolve_aero_active(state, aero_map, enable_aero)
    phot_active = _resolve_inline_phot_active(
        met, phot_table, optics_table, o3_idx, no2_idx, enable_inline_phot
    )
    cldproc_active = _resolve_cldproc_active(met, aq_table, enable_cldproc)
    pvo3_active = bool(enable_pvo3)
    if pvo3_active:
        if met.pv is None or met.pvo3_lat is None or met.pvo3_gc is None:
            raise ValueError(
                "enable_pvo3=True requires met.pv, met.pvo3_lat, and met.pvo3_gc to be populated"
            )
        if o3_idx is None:
            raise ValueError("enable_pvo3=True requires o3_idx (mech.species_index['O3'])")
    resolved_vol_n_substeps = volinorg_n_substeps
    if aero_active and resolved_vol_n_substeps is None and not isinstance(dt_sec, jax.core.Tracer):
        dt_val = float(np.max(np.asarray(dt_sec)))
        resolved_vol_n_substeps = max(
            1, int(math.ceil(max(dt_val, 0.0) / float(volinorg_dt_substep_max)))
        )

    state_dtype = _resolve_precision_dtype(precision)
    state = cast_state3d_for_precision(state, precision)

    dt_f64 = jnp.asarray(dt_sec, dtype=jnp.float64)
    dt_arr = jnp.asarray(dt_sec, dtype=state_dtype)
    rhoj0 = jnp.asarray(met.rhoj, dtype=state_dtype)
    u_arr = jnp.asarray(met.u, dtype=state_dtype)
    v_arr = jnp.asarray(met.v, dtype=state_dtype)
    need_rho = state.aero is not None or cldproc_active
    rho_f64 = _get_airdens_3d(met, dtype=jnp.float64) if need_rho else None
    rho = jnp.asarray(rho_f64, dtype=state_dtype) if rho_f64 is not None else None

    k11bar, k22bar, dt_cfl = _compute_hdiff_coeffs_from_winds(
        u_arr, v_arr, rhoj0, grid.dx1, grid.dx2, msfd2=grid.msfd2
    )

    trans_kwargs = dict(
        hdiff_bc=hdiff_bc,
        hadv_max_substeps=hadv_max_substeps,
        hadv_cfl=hadv_cfl,
        hadv_n_substeps=hadv_n_substeps,
        hdiff_max_substeps=hdiff_max_substeps,
        hdiff_n_substeps=hdiff_n_substeps,
        zadv_epsf=zadv_epsf,
        zadv_max_vel_iter=zadv_max_vel_iter,
        zadv_max_cfl_iter=zadv_max_cfl_iter,
        zadv_zero_top_flux=zadv_zero_top_flux,
        aero_table=aero_map.aero_table if aero_map is not None else None,
        aero_icbc_check=aero_icbc_check,
        bc_aero_m2wet=bc_aero_m2wet,
        bc_aero_m2use=bc_aero_m2use,
    )
    chem_aero_kwargs = dict(
        ros3_config=ros3_config,
        chem_solver=chem_solver,
        sparse_pattern=sparse_pattern,
        chem_chunk_size=chem_chunk_size,
        chem_checkpoint_chunks=chem_checkpoint_chunks,
        checkpoint_operators=checkpoint_operators,
        phot_active=phot_active,
        phot_table=phot_table,
        optics_table=optics_table,
        o3_idx=o3_idx,
        no2_idx=no2_idx,
        phot_chunk_y=phot_chunk_y,
        phot_checkpoint_chunks=phot_checkpoint_chunks,
        cldproc_active=cldproc_active,
        aq_table=aq_table,
        cld_chunk_y=cld_chunk_y,
        cld_checkpoint_chunks=cld_checkpoint_chunks,
        cld_res_batch_size=cld_res_batch_size,
        cld_conv_batch_size=cld_conv_batch_size,
        acm_max_substeps=acm_max_substeps,
        aqchem_max_substeps=aqchem_max_substeps,
        aqchem_smooth_ph=aqchem_smooth_ph,
        cld_check_convergence=cld_check_convergence,
        aero_active=aero_active,
        aero_map=aero_map,
        aero_chunk_z=aero_chunk_z,
        aero_checkpoint_chunks=aero_checkpoint_chunks,
        volinorg_dt_substep_max=volinorg_dt_substep_max,
        volinorg_n_substeps=resolved_vol_n_substeps,
        aero_fastcoag=aero_fastcoag,
        aero_coag_moments=aero_coag_moments,
        aero_do_modemerge=aero_do_modemerge,
        aero_minchk=aero_minchk,
        isorropia_compat=isorropia_compat,
        volinorg_stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
        pvo3_active=pvo3_active,
        phot_cloud_optics_active=(
            phot_active and bool(enable_phot_cloud_optics) and (met.cloud_met is not None)
        ),
        phot_use_acm_cloud=bool(phot_use_acm_cloud),
        phot_aero_optics_active=(
            phot_active
            and bool(enable_phot_aero_optics)
            and (aero_map is not None)
            and (state.aero is not None)
        ),
        return_aod_550=return_aod_550,
        return_ros3_diagnostics=return_ros3_diagnostics,
        track_ros3_clamped_mass=track_ros3_clamped_mass,
        return_sanity=return_sanity_diagnostics,
    )

    def _run_vdiff(st_in, m_in, dt_in):
        return vdiff_3d_step(
            st_in,
            m_in,
            dt_in,
            max_substeps=vdiff_max_substeps,
            n_substeps=vdiff_n_substeps,
            dd_conv=dd_conv,
            dens1=dens1,
            aero_table=aero_map.aero_table if aero_map is not None else None,
            nh3_nr_idx=aero_map.nr_index.get("NH3", 0) if aero_map is not None else 0,
            enable_grav_setl=enable_grav_setl,
            grav_setl_max_substeps=grav_setl_max_substeps,
            grav_setl_n_substeps=grav_setl_n_substeps,
            aero_minchk=aero_minchk,
            enable_sfc_hono=enable_sfc_hono,
            no2_idx=no2_idx,
            hono_idx=hono_idx,
            hno3_idx=hno3_idx,
            sfc_hono_purb=grid.purb,
            return_sanity=return_sanity_diagnostics,
        )

    def _run_trans_fwd(
        c_in, nr_in, a_in, xy_in, rj_in, r_in, u_in, v_in, k11_in, k22_in, dtc_in, m_in, g_in, dt_in, db_in=None
    ):
        return _transport_forward_block(
            c_in, nr_in, a_in, xy_in, rj_in, r_in, u_in, v_in, k11_in, k22_in, dtc_in,
            m_in, g_in, dt_in, density_bounds=db_in, return_sanity=return_sanity_diagnostics, **trans_kwargs,
        )

    def _run_trans_mir(c_in, nr_in, a_in, xy_in, rj_in, r_in, u_in, v_in, k11_in, k22_in, dtc_in, m_in, g_in, dt_in):
        return _transport_mirrored_block(
            c_in, nr_in, a_in, xy_in, rj_in, r_in, u_in, v_in, k11_in, k22_in, dtc_in,
            m_in, g_in, dt_in, return_sanity=return_sanity_diagnostics, **trans_kwargs,
        )

    if checkpoint_operators:
        _run_vdiff = jax.checkpoint(_run_vdiff)
        _run_trans_fwd = jax.checkpoint(_run_trans_fwd)
        _run_trans_mir = jax.checkpoint(_run_trans_mir)

    if splitting == "strang":
        half_dt = jnp.asarray(0.5, dtype=state_dtype) * dt_arr

        # 1. Pre-chemistry VDIFF(dt/2)
        if return_sanity_diagnostics:
            state_v1, vdiff_neg1, grav_neg1 = _run_vdiff(state, met, half_dt)
        else:
            state_v1 = _run_vdiff(state, met, half_dt)

        # 2. Pre-chemistry coupled transport (dt/2)
        if return_sanity_diagnostics:
            conc_pre, nr_pre, aero_pre, rhoj_mid, xy1, hadv_neg1, zadv_neg1, hdiff_neg1 = _run_trans_fwd(
                state_v1.conc,
                state_v1.nr_conc,
                state_v1.aero,
                state_v1.xy_first,
                rhoj0,
                rho,
                u_arr,
                v_arr,
                k11bar,
                k22bar,
                dt_cfl,
                met,
                grid,
                half_dt,
            )
        else:
            conc_pre, nr_pre, aero_pre, rhoj_mid, xy1 = _run_trans_fwd(
                state_v1.conc,
                state_v1.nr_conc,
                state_v1.aero,
                state_v1.xy_first,
                rhoj0,
                rho,
                u_arr,
                v_arr,
                k11bar,
                k22bar,
                dt_cfl,
                met,
                grid,
                half_dt,
            )

        # 3. Full-step [PHOT ->] [CLDPROC ->] [KHETERO ->] CHEM(dt) [-> HETCHEM_UPDATE_AERO -> AERO(dt)]
        chem_res = _chem_and_aero_block(
            rtab,
            ktab,
            conc_pre,
            nr_pre,
            aero_pre,
            met,
            grid,
            rho_f64,
            dt_f64,
            **chem_aero_kwargs,
        )
        aod_550_step: jax.Array | None = None
        if return_aod_550:
            aod_550_step = chem_res[-1]
            chem_res = chem_res[:-1]
        if return_sanity_diagnostics:
            (
                conc_chem,
                nr_chem,
                aero_chem,
                wdep_inc,
                nr_wdep_inc,
                aero_wdep_inc,
                hp_wdep_inc,
                ros3_diag,
                chem_aero_sanity,
            ) = chem_res
        else:
            (
                conc_chem,
                nr_chem,
                aero_chem,
                wdep_inc,
                nr_wdep_inc,
                aero_wdep_inc,
                hp_wdep_inc,
                ros3_diag,
            ) = chem_res
        wdep_fin, nr_wdep_fin, aero_wdep_fin, hp_wdep_fin = _accum_wdep(
            state_v1, wdep_inc, nr_wdep_inc, aero_wdep_inc, hp_wdep_inc
        )

        # 4. Post-chemistry mirrored transport (dt/2)
        if return_sanity_diagnostics:
            conc_post, nr_post, aero_post, xy2, hadv_neg2, zadv_neg2, hdiff_neg2 = _run_trans_mir(
                conc_chem,
                nr_chem,
                aero_chem,
                xy1,
                rhoj_mid,
                rho,
                u_arr,
                v_arr,
                k11bar,
                k22bar,
                dt_cfl,
                met,
                grid,
                half_dt,
            )
        else:
            conc_post, nr_post, aero_post, xy2 = _run_trans_mir(
                conc_chem,
                nr_chem,
                aero_chem,
                xy1,
                rhoj_mid,
                rho,
                u_arr,
                v_arr,
                k11bar,
                k22bar,
                dt_cfl,
                met,
                grid,
                half_dt,
            )

        # 5. Post-chemistry VDIFF(dt/2)
        st_post_in = State3D(
            conc=conc_post,
            ddep=state_v1.ddep,
            xy_first=xy2,
            aero=aero_post,
            nr_conc=nr_post,
            aero_ddep=state_v1.aero_ddep,
            nr_ddep=state_v1.nr_ddep,
            wdep=wdep_fin,
            nr_wdep=nr_wdep_fin,
            aero_wdep=aero_wdep_fin,
            hp_wdep=hp_wdep_fin,
            abflux_state=state_v1.abflux_state,
        )
        if return_sanity_diagnostics:
            state_out, vdiff_neg2, grav_neg2 = _run_vdiff(st_post_in, met, half_dt)
            mw, mwi, m2, m2i, kh, khi, na, nai, nt, nti, ebi_idx = chem_aero_sanity
            sanity_diag = assemble_step_sanity_diagnostics(
                vdiff_neg=merge_transport_neg_stat(vdiff_neg1, vdiff_neg2),
                grav_neg=merge_transport_neg_stat(grav_neg1, grav_neg2),
                hadv_neg=merge_transport_neg_stat(hadv_neg1, hadv_neg2),
                zadv_neg=merge_transport_neg_stat(zadv_neg1, zadv_neg2),
                hdiff_neg=merge_transport_neg_stat(hdiff_neg1, hdiff_neg2),
                max_aero_water=mw,
                max_aero_water_idx=mwi,
                max_j_m2=m2,
                max_j_m2_idx=m2i,
                max_khetero=kh,
                max_khetero_idx=khi,
                max_numacc=na,
                max_numacc_idx=nai,
                max_numatkn=nt,
                max_numatkn_idx=nti,
                ebi_max_nbkups_idx=ebi_idx,
            )
            if return_ros3_diagnostics:
                assert ros3_diag is not None
                return (
                    (state_out, ros3_diag, sanity_diag, aod_550_step)
                    if return_aod_550
                    else (state_out, ros3_diag, sanity_diag)
                )
            return (state_out, sanity_diag, aod_550_step) if return_aod_550 else (state_out, sanity_diag)
        state_out = _run_vdiff(st_post_in, met, half_dt)
        if return_ros3_diagnostics:
            assert ros3_diag is not None
            return (state_out, ros3_diag, aod_550_step) if return_aod_550 else (state_out, ros3_diag)
        return (state_out, aod_550_step) if return_aod_550 else state_out

    # Sequential CMAQ v6.0 sciproc.F order:
    # VDIFF(dt) -> COUPLE -> HADV(dt) -> ZADV(dt) -> HDIFF(dt) -> DECOUPLE -> [PHOT -> CLDPROC -> KHETERO] -> CHEM(dt) -> [AERO(dt)]
    if return_sanity_diagnostics:
        state_v, vdiff_neg, grav_neg = _run_vdiff(state, met, dt_arr)
        conc_trans, nr_trans, aero_trans, _, xy1, hadv_neg, zadv_neg, hdiff_neg = _run_trans_fwd(
            state_v.conc,
            state_v.nr_conc,
            state_v.aero,
            state_v.xy_first,
            rhoj0,
            rho,
            u_arr,
            v_arr,
            k11bar,
            k22bar,
            dt_cfl,
            met,
            grid,
            dt_arr,
            transport_density_bounds,
        )
        chem_res = _chem_and_aero_block(
            rtab,
            ktab,
            conc_trans,
            nr_trans,
            aero_trans,
            met,
            grid,
            rho_f64,
            dt_f64,
            **chem_aero_kwargs,
        )
        aod_550_step = chem_res[-1] if return_aod_550 else None
        if return_aod_550:
            chem_res = chem_res[:-1]
        (
            conc_fin,
            nr_fin,
            aero_fin,
            wdep_inc,
            nr_wdep_inc,
            aero_wdep_inc,
            hp_wdep_inc,
            ros3_diag,
            chem_aero_sanity,
        ) = chem_res
    else:
        state_v = _run_vdiff(state, met, dt_arr)
        conc_trans, nr_trans, aero_trans, _, xy1 = _run_trans_fwd(
            state_v.conc,
            state_v.nr_conc,
            state_v.aero,
            state_v.xy_first,
            rhoj0,
            rho,
            u_arr,
            v_arr,
            k11bar,
            k22bar,
            dt_cfl,
            met,
            grid,
            dt_arr,
            transport_density_bounds,
        )
        chem_res = _chem_and_aero_block(
            rtab,
            ktab,
            conc_trans,
            nr_trans,
            aero_trans,
            met,
            grid,
            rho_f64,
            dt_f64,
            **chem_aero_kwargs,
        )
        aod_550_step = chem_res[-1] if return_aod_550 else None
        if return_aod_550:
            chem_res = chem_res[:-1]
        (
            conc_fin,
            nr_fin,
            aero_fin,
            wdep_inc,
            nr_wdep_inc,
            aero_wdep_inc,
            hp_wdep_inc,
            ros3_diag,
        ) = chem_res
    wdep_fin, nr_wdep_fin, aero_wdep_fin, hp_wdep_fin = _accum_wdep(
        state_v, wdep_inc, nr_wdep_inc, aero_wdep_inc, hp_wdep_inc
    )
    state_out = State3D(
        conc=conc_fin,
        ddep=state_v.ddep,
        xy_first=xy1,
        aero=aero_fin,
        nr_conc=nr_fin,
        aero_ddep=state_v.aero_ddep,
        nr_ddep=state_v.nr_ddep,
        wdep=wdep_fin,
        nr_wdep=nr_wdep_fin,
        aero_wdep=aero_wdep_fin,
        hp_wdep=hp_wdep_fin,
        abflux_state=state_v.abflux_state,
    )
    if return_sanity_diagnostics:
        mw, mwi, m2, m2i, kh, khi, na, nai, nt, nti, ebi_idx = chem_aero_sanity
        sanity_diag = assemble_step_sanity_diagnostics(
            vdiff_neg=vdiff_neg,
            grav_neg=grav_neg,
            hadv_neg=hadv_neg,
            zadv_neg=zadv_neg,
            hdiff_neg=hdiff_neg,
            max_aero_water=mw,
            max_aero_water_idx=mwi,
            max_j_m2=m2,
            max_j_m2_idx=m2i,
            max_khetero=kh,
            max_khetero_idx=khi,
            max_numacc=na,
            max_numacc_idx=nai,
            max_numatkn=nt,
            max_numatkn_idx=nti,
            ebi_max_nbkups_idx=ebi_idx,
        )
        if return_ros3_diagnostics:
            assert ros3_diag is not None
            return (
                (state_out, ros3_diag, sanity_diag, aod_550_step)
                if return_aod_550
                else (state_out, ros3_diag, sanity_diag)
            )
        return (state_out, sanity_diag, aod_550_step) if return_aod_550 else (state_out, sanity_diag)
    if return_ros3_diagnostics:
        assert ros3_diag is not None
        return (state_out, ros3_diag, aod_550_step) if return_aod_550 else (state_out, ros3_diag)
    return (state_out, aod_550_step) if return_aod_550 else state_out


def run_3d_trajectory(
    rtab: RateTable,
    ktab: KineticsTable,
    state0: State3D,
    met_seq: Met3D,
    grid: Grid3D,
    dt_sec: float | jax.Array,
    *,
    splitting: SplittingScheme = "sequential",
    ros3_config: ROS3Config = ROS3Config(),
    chem_solver: ChemSolver = "ros3",
    sparse_pattern: SparseLUPattern | None = None,
    chem_chunk_size: int | None = None,
    chem_checkpoint_chunks: bool = False,
    checkpoint_operators: bool = False,
    hdiff_bc: BoundaryCondition = "zero_flux",
    vdiff_max_substeps: int = 1024,
    vdiff_n_substeps: int | None = None,
    hadv_max_substeps: int = 256,
    hadv_cfl: float = 0.75,
    hadv_n_substeps: int | jax.Array | None = None,
    hdiff_max_substeps: int = 1024,
    hdiff_n_substeps: int | None = None,
    zadv_epsf: float = 1.0e-3,
    zadv_max_vel_iter: int = 50,
    zadv_max_cfl_iter: int = 30,
    zadv_zero_top_flux: bool = True,
    dd_conv: jax.Array | None = None,
    dens1: jax.Array | float | None = None,
    aero_map: AeroMechMap | None = None,
    enable_aero: bool | None = None,
    aero_chunk_z: int | None = None,
    aero_checkpoint_chunks: bool = False,
    volinorg_dt_substep_max: float = AERO_DYN_TSTEP,
    volinorg_n_substeps: int | None = None,
    aero_fastcoag: bool = True,
    aero_coag_moments: int = 2,
    aero_do_modemerge: bool = True,
    aero_minchk: bool = True,
    aero_icbc_check: bool = True,
    bc_aero_m2wet: bool = False,
    bc_aero_m2use: bool = True,
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    volinorg_stop_grad_coarse_rev: bool = False,
    phot_table: PhotTable | None = None,
    optics_table: OpticsTable | None = None,
    o3_idx: int | None = None,
    no2_idx: int | None = None,
    enable_inline_phot: bool | None = None,
    enable_phot_cloud_optics: bool = False,
    phot_use_acm_cloud: bool = True,
    enable_phot_aero_optics: bool = True,
    phot_chunk_y: int | None = None,
    phot_checkpoint_chunks: bool = False,
    aq_table: AqDataTable | None = None,
    enable_cldproc: bool | None = None,
    cld_chunk_y: int | None = None,
    cld_checkpoint_chunks: bool = False,
    cld_res_batch_size: int | None = None,
    cld_conv_batch_size: int | None = None,
    acm_max_substeps: int = 128,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    cld_check_convergence: bool = True,
    enable_grav_setl: bool = False,
    grav_setl_max_substeps: int = 11,
    grav_setl_n_substeps: int | None = None,
    enable_pvo3: bool = False,
    enable_sfc_hono: bool = False,
    hono_idx: int | None = None,
    hno3_idx: int | None = None,
    precision: PrecisionMode = "fp64",
    return_ros3_diagnostics: bool = False,
    track_ros3_clamped_mass: bool | None = None,
) -> State3D | tuple[State3D, ROS3StepDiagnostics]:
    """Integrate a 3D CMAQ trajectory (gas-only or coupled gas + aerosol) via checkpointed `jax.lax.scan`.

    Each synchronization step is wrapped in `@jax.checkpoint` so reverse-mode
    differentiation (`jax.grad`) rematerializes internal transport, ROS3, and
    AERO states per sync step instead of retaining all intermediate activations.

    Args:
        rtab: Compiled `RateTable` for the chemical mechanism.
        ktab: Compiled `KineticsTable` for the chemical mechanism.
        state0: Initial prognostic `State3D` (`conc: (nz, ny, nx, n_spc) [ppmV]`,
            optional `aero: AeroState`, optional `nr_conc: (nz, ny, nx, n_nr) [ppmV]`).
        met_seq: Time-stacked `Met3D` PyTree with leading axis `n_steps` on all
            non-`None` array leaves.
        grid: Static `Grid3D` (`dx1 [m]`, `dx2 [m]`, `x3face`, optional `msfd2`).
        dt_sec: Constant synchronization time step, shape `()` `[s]`.
        splitting: Operator-splitting scheme (`"sequential"` default or `"strang"`).
        ros3_config: `ROS3Config` tolerances and step bounds for chemistry.
        sparse_pattern: Optional `SparseLUPattern` (e.g., `model.sparse_lu`).
        hdiff_bc: Lateral boundary condition for `HDIFF` (`"zero_flux"` or `"cmaq_dirichlet"`).
        vdiff_max_substeps: Bounded substep budget for adaptive `VDIFF`.
        vdiff_n_substeps: Optional static substep override for `VDIFF`.
        hadv_max_substeps: Bounded substep budget for adaptive `HADV`.
        hadv_cfl:
            Courant limit for adaptive `HADV` substeps (CMAQ `CTM_ADV_CFL`; CMAQ v6.0's code default
            is 0.75, and the EPA 12SE1/12US1 run scripts set 0.95).
        hadv_n_substeps: Optional static `int` or `(nz,)` substep override for `HADV`.
        hdiff_max_substeps: Bounded substep budget for adaptive `HDIFF`.
        hdiff_n_substeps: Optional static substep override for `HDIFF`.
        zadv_epsf: Relative flux tolerance in `VPPM` velocity adjustment.
        zadv_max_vel_iter: Maximum `VPPM` velocity-adjustment iterations.
        zadv_max_cfl_iter: Maximum per-column vertical CFL subcycling iterations.
        zadv_zero_top_flux: Enforce exact zero top mass flux in `ZADV`.
        dd_conv: Optional CMAQ dry-deposition conversion factor, shape `(n_spc,)`
            `[kg ha^-1 / (ppmV * m * kg m^-3)]`.
        dens1: Optional layer-1 air mass density `[kg m^-3]`, either scalar `()`,
            time-invariant 2D `(ny, nx)`, or per-step 3D `(n_steps, ny, nx)`.
        aero_map: Optional compiled `AeroMechMap` enabling `KHETERO` and `AERO`.
        enable_aero: Optional explicit aerosol physics toggle.
        aero_chunk_z: Optional vertical chunk size for memory-safe `jax.lax.scan`.
        aero_checkpoint_chunks: If `True`, checkpoint vertical chunks inside `AERO`.
        volinorg_dt_substep_max: Maximum coarse-mode `VOLINORG` sub-step `[s]`.
        volinorg_n_substeps: Optional static `VOLINORG` sub-step count (auto-computed
            before `@jax.checkpoint` / `scan` when `dt_sec` is concrete).
        aero_fastcoag: Use `GETCOAGS` (`True`) or Gauss-Hermite (`False`).
        aero_coag_moments: Number of coagulating moments (`2` or `3`).
        aero_do_modemerge: Enable mode merging (`True`).
        aero_minchk: Enforce CMAQ minimum concentration floors in `KHETERO`/`AERO`.

    Returns:
        `State3D` trajectory including `state0` at index `0`, with leading axis
        `n_steps + 1` on every non-`None` leaf.
    """
    if splitting not in ("strang", "sequential"):
        raise ValueError(
            f"Unsupported splitting={splitting!r}; expected 'strang' or 'sequential'."
        )

    aero_active = _resolve_aero_active(state0, aero_map, enable_aero)
    cldproc_active = _resolve_cldproc_active(met_seq, aq_table, enable_cldproc)

    # Resolve static VOLINORG sub-step count outside @jax.checkpoint / scan.
    # Inspect dt_sec before jnp.asarray so concrete Python/NumPy floats stay static inside jax.jit.
    resolved_vol_n_substeps = volinorg_n_substeps
    if aero_active and resolved_vol_n_substeps is None:
        if isinstance(dt_sec, jax.core.Tracer):
            raise ValueError(
                "volinorg_n_substeps must be passed as a static int when dt_sec is a JAX tracer"
            )
        dt_val = float(np.max(np.asarray(dt_sec)))
        resolved_vol_n_substeps = max(
            1, int(math.ceil(max(dt_val, 0.0) / float(volinorg_dt_substep_max)))
        )

    state_dtype = _resolve_precision_dtype(precision)
    state_init = _normalize_state3d(state0, init_wdep=cldproc_active, state_dtype=state_dtype)

    dens1_is_seq = (
        dens1 is not None and jnp.asarray(dens1, dtype=jnp.float64).ndim == 3
    )

    step_kwargs = dict(
        splitting=splitting,
        ros3_config=ros3_config,
        chem_solver=chem_solver,
        sparse_pattern=sparse_pattern,
        chem_chunk_size=chem_chunk_size,
        chem_checkpoint_chunks=chem_checkpoint_chunks,
        checkpoint_operators=checkpoint_operators,
        hdiff_bc=hdiff_bc,
        vdiff_max_substeps=vdiff_max_substeps,
        vdiff_n_substeps=vdiff_n_substeps,
        hadv_max_substeps=hadv_max_substeps,
        hadv_cfl=hadv_cfl,
        hadv_n_substeps=hadv_n_substeps,
        hdiff_max_substeps=hdiff_max_substeps,
        hdiff_n_substeps=hdiff_n_substeps,
        zadv_epsf=zadv_epsf,
        zadv_max_vel_iter=zadv_max_vel_iter,
        zadv_max_cfl_iter=zadv_max_cfl_iter,
        zadv_zero_top_flux=zadv_zero_top_flux,
        dd_conv=dd_conv,
        aero_map=aero_map,
        enable_aero=enable_aero,
        aero_chunk_z=aero_chunk_z,
        aero_checkpoint_chunks=aero_checkpoint_chunks,
        volinorg_dt_substep_max=volinorg_dt_substep_max,
        volinorg_n_substeps=resolved_vol_n_substeps,
        aero_fastcoag=aero_fastcoag,
        aero_coag_moments=aero_coag_moments,
        aero_do_modemerge=aero_do_modemerge,
        aero_minchk=aero_minchk,
        aero_icbc_check=aero_icbc_check,
        bc_aero_m2wet=bc_aero_m2wet,
        bc_aero_m2use=bc_aero_m2use,
        isorropia_compat=isorropia_compat,
        volinorg_stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
        phot_table=phot_table,
        optics_table=optics_table,
        o3_idx=o3_idx,
        no2_idx=no2_idx,
        enable_inline_phot=enable_inline_phot,
        enable_phot_cloud_optics=enable_phot_cloud_optics,
        phot_use_acm_cloud=phot_use_acm_cloud,
        enable_phot_aero_optics=enable_phot_aero_optics,
        phot_chunk_y=phot_chunk_y,
        phot_checkpoint_chunks=phot_checkpoint_chunks,
        aq_table=aq_table,
        enable_cldproc=enable_cldproc,
        cld_chunk_y=cld_chunk_y,
        cld_checkpoint_chunks=cld_checkpoint_chunks,
        cld_res_batch_size=cld_res_batch_size,
        cld_conv_batch_size=cld_conv_batch_size,
        acm_max_substeps=acm_max_substeps,
        aqchem_max_substeps=aqchem_max_substeps,
        aqchem_smooth_ph=aqchem_smooth_ph,
        cld_check_convergence=cld_check_convergence,
        enable_grav_setl=enable_grav_setl,
        grav_setl_max_substeps=grav_setl_max_substeps,
        grav_setl_n_substeps=grav_setl_n_substeps,
        enable_pvo3=enable_pvo3,
        enable_sfc_hono=enable_sfc_hono,
        hono_idx=hono_idx,
        hno3_idx=hno3_idx,
        precision=precision,
    )

    if dens1_is_seq:
        dens1_seq = jnp.asarray(dens1, dtype=jnp.float64)

        @jax.checkpoint
        def _scan_step(
            carry: State3D,
            step_in: tuple[Met3D, jax.Array],
        ) -> tuple[State3D, State3D]:
            met_t, dens1_t = step_in
            next_state = step_3d(
                rtab,
                ktab,
                carry,
                met_t,
                grid,
                dt_sec,
                dens1=dens1_t,
                **step_kwargs,
            )
            return next_state, next_state

        _, hist = jax.lax.scan(_scan_step, state_init, (met_seq, dens1_seq))
    else:
        @jax.checkpoint
        def _scan_step(
            carry: State3D,
            met_t: Met3D,
        ) -> tuple[State3D, State3D]:
            next_state = step_3d(
                rtab,
                ktab,
                carry,
                met_t,
                grid,
                dt_sec,
                dens1=dens1,
                **step_kwargs,
            )
            return next_state, next_state

        _, hist = jax.lax.scan(_scan_step, state_init, met_seq)

    return jax.tree_util.tree_map(
        lambda init_leaf, hist_leaf: jnp.concatenate(
            [init_leaf[None, ...], hist_leaf], axis=0
        ),
        state_init,
        hist,
    )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "state_end",
        "aconc",
        "nr_aconc",
        "aero_aconc",
        "ddep_hour",
        "nr_ddep_hour",
        "aero_ddep_hour",
        "wdep_hour",
        "nr_wdep_hour",
        "aero_wdep_hour",
        "hp_wdep_hour",
        "nh3_bidi_emis_hour",
        "nh3_bidi_emis_ag_hour",
        "nh3_bidi_emis_bio_hour",
        "ros3_diag",
        "ebi_diag",
        "sanity_diag",
        "aod_550",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class HourlyStepOutput:
    """Output PyTree of one streaming hour from :func:`run_3d_hour`.

    Holds only the end-of-hour prognostic state, step-averaged hourly `ACONC`,
    hourly `DRYDEP` increments, and optional hourly `WETDEP` increments (no
    stacked intermediate sync steps).

    Attributes:
        state_end: End-of-hour prognostic `State3D` (cumulative `ddep` and `wdep` preserved).
        aconc: Hourly-averaged gas mixing ratios, shape `(nz, ny, nx, n_spc)` `[ppmV]`,
            using CMAQ's trapezoidal rule `(0.5*C_0 + C_1 + ... + C_{N-1} + 0.5*C_N) / N`
            (also used for `nr_aconc` and `aero_aconc`).
        nr_aconc: Optional hourly-averaged `NR` gas mixing ratios, shape
            `(nz, ny, nx, n_nr)` `[ppmV]`.
        aero_aconc: Optional hourly-averaged 3D `AeroState`
            (`[ug m^-3, # m^-3, m^2 m^-3]`), ready for offline `compute_aelmo`.
        ddep_hour: Hourly gas dry-deposition increment (`state_end.ddep - state0.ddep`),
            shape `(ny, nx, n_spc)` `[ppmV * m]` or `[kg ha^-1]`.
        nr_ddep_hour: Optional hourly `NR` dry-deposition increment, shape
            `(ny, nx, n_nr)` `[ppmV * m]`.
        aero_ddep_hour: Optional hourly aerosol dry-deposition increment `AeroState`
            (`[ug m^-2, # m^-2, m^2 m^-2]`).
        wdep_hour: Optional hourly gas wet-deposition increment, shape
            `(ny, nx, n_spc)` `[kg ha^-1]`.
        nr_wdep_hour: Optional hourly `NR` wet-deposition increment, shape
            `(ny, nx, n_nr)` `[kg ha^-1]`.
        aero_wdep_hour: Optional hourly aerosol wet-deposition increment `AeroState`
            (`[kg ha^-1, # ha^-1, m^2 ha^-1]`).
        hp_wdep_hour: Optional hourly `H+` wet-deposition increment, shape
            `(ny, nx)` `[mm mol L^-1]`.
    """

    state_end: State3D
    aconc: jax.Array
    nr_aconc: jax.Array | None
    aero_aconc: AeroState | None
    ddep_hour: jax.Array
    nr_ddep_hour: jax.Array | None
    aero_ddep_hour: AeroState | None
    wdep_hour: jax.Array | None = None
    nr_wdep_hour: jax.Array | None = None
    aero_wdep_hour: AeroState | None = None
    hp_wdep_hour: jax.Array | None = None
    nh3_bidi_emis_hour: jax.Array | None = None
    nh3_bidi_emis_ag_hour: jax.Array | None = None
    nh3_bidi_emis_bio_hour: jax.Array | None = None
    ros3_diag: ROS3StepDiagnostics | None = None
    ebi_diag: EBIStepDiagnostics | None = None
    sanity_diag: SanityDiagnostics | None = None
    aod_550: jax.Array | None = None


@dataclass(frozen=True)
class HourlyAdjointResult:
    """Outputs of host-offloaded multi-hour reverse adjoint :func:`run_hourly_adjoint`."""

    loss: jax.Array
    state0_grad: State3D
    hour_grads: list[Any]
    state_final: State3D
    outputs: list[HourlyStepOutput] | None = None
    ros3_diag_fwd: ROS3StepDiagnostics | None = None
    ros3_diag_bwd: ROS3StepDiagnostics | None = None
    ros3_diag_fwd_hours: int = 0
    ros3_diag_bwd_hours: int = 0


@dataclass(frozen=True)
class HourlyHVPResult:
    """Outputs of host-offloaded multi-hour 2nd-order HVP :func:`run_hourly_hvp`."""

    loss: jax.Array
    loss_dot: jax.Array
    state0_grad: State3D
    hour_grads: list[Any]
    state0_hvp: State3D
    hour_hvps: list[Any]
    state_final: State3D
    state_final_dot: State3D
    outputs: list[HourlyStepOutput] | None = None
    ros3_diag_fwd: ROS3StepDiagnostics | None = None
    ros3_diag_bwd: ROS3StepDiagnostics | None = None
    ros3_diag_fwd_hours: int = 0
    ros3_diag_bwd_hours: int = 0


def _align_emis_leaf_pair(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Pad differing-layer 3D/4D emission tensors along axis 0 to ``max(lays_a, lays_b)``."""
    a_arr = jnp.asarray(a, dtype=jnp.float64)
    b_arr = jnp.asarray(b, dtype=jnp.float64)
    if a_arr.shape == b_arr.shape:
        return a_arr, b_arr
    if a_arr.ndim == b_arr.ndim - 1:
        a_arr = a_arr[None, ...]
    elif b_arr.ndim == a_arr.ndim - 1:
        b_arr = b_arr[None, ...]
    if a_arr.ndim != b_arr.ndim or a_arr.shape[1:] != b_arr.shape[1:]:
        raise ValueError(
            f"Incompatible emission shapes between met_start {a.shape} and met_end {b.shape}"
        )
    max_lays = max(a_arr.shape[0], b_arr.shape[0])
    if a_arr.shape[0] < max_lays:
        pad_cfg = [(0, max_lays - a_arr.shape[0])] + [(0, 0)] * (a_arr.ndim - 1)
        a_arr = jnp.pad(a_arr, pad_cfg)
    if b_arr.shape[0] < max_lays:
        pad_cfg = [(0, max_lays - b_arr.shape[0])] + [(0, 0)] * (b_arr.ndim - 1)
        b_arr = jnp.pad(b_arr, pad_cfg)
    return a_arr, b_arr


def _add_online_beis4(met: Met3D, grid: Grid3D) -> Met3D:
    """Add per-step BEIS4 biogenic VOC emissions to the layer-1 ``emis`` tendency.

    ``met`` is the step's time-interpolated :class:`Met3D`; its ``beis_met``
    leaves are therefore at the sync-step midpoint as in CMAQ ``GET_BEIS``.
    Hourly ``emis`` from bundles built with ``beis4_per_step`` excludes these
    biogenic VOCs (soil NO remains hourly), so nothing is double counted.
    """
    assert met.beis_met is not None
    x3 = jnp.asarray(grid.x3face, dtype=jnp.float64)
    biog = beis4_online_ppmv_s(
        met.beis_met,
        jnp.asarray(met.rhoj, dtype=jnp.float64)[0],
        grid.dx1,
        grid.dx2,
        jnp.abs(x3[1] - x3[0]),
    )
    emis = jnp.asarray(met.emis)
    biog = biog.astype(emis.dtype)
    emis_new = emis + biog if emis.ndim == 3 else emis.at[0].add(biog)
    return replace(met, emis=emis_new)


def _inv_conductance(g: jax.Array) -> jax.Array:
    """CMAQ ``ASX_DATA_MOD.F``: ``R = 1/G`` for ``G > COND_MIN``, else ``RESIST_MAX`` ``[s m^-1]``."""
    from .m3dry import COND_MIN, RESIST_MAX

    g = jnp.asarray(g, dtype=jnp.float64)
    return jnp.where(g > COND_MIN, 1.0 / jnp.where(g > COND_MIN, g, 1.0), RESIST_MAX)


def _stage_ra(sam: StageAeroDepMet2D) -> jax.Array:
    """Aerodynamic resistance at the step: from interpolated ``RADYNI`` when the bundle has it."""
    return sam.ra if sam.radyni is None else _inv_conductance(sam.radyni)


def _stage_rs(sbm: StageBidiMet2D) -> jax.Array:
    """Stomatal resistance at the step: from interpolated ``RSTOMI`` when the bundle has it."""
    return sbm.rs if sbm.rstomi is None else _inv_conductance(sbm.rstomi)


def _apply_online_stage_gas_vd(met: Met3D) -> Met3D:
    """Replace hourly ``vd``/``nr_vd`` with STAGE values at the step midpoint (CMAQ ``GET_DEPV``).

    Also adds the stomatal HCHO bidi flux ``Bidi_Emis / ZF(1)`` to layer-1 ``emis``
    (and ``nr_emis``), as ``STAGE_vdiffacmx.F`` L652-661 does each step. Bundles
    built with ``stage_gas_per_step`` leave that flux out of hourly ``emis``.
    NH3 under ABFLUX keeps its own per-step bidirectional ``vd`` in ``vdiff``.
    """
    sgm = met.stage_gas_met
    assert sgm is not None
    zf0 = jnp.asarray(met.zf, dtype=jnp.float64)[0]
    vd_gas, vd_nr, hc_gas, hc_nr = stage_online_gas_vd(sgm, jnp.asarray(met.zh, dtype=jnp.float64)[0])
    inv_zf0 = jnp.where(zf0 > 0.0, 1.0 / jnp.where(zf0 > 0.0, zf0, 1.0), 0.0)[..., None]

    def _add_l1(arr: jax.Array, rate: jax.Array) -> jax.Array:
        a = jnp.asarray(arr)
        r = rate.astype(a.dtype)
        return a + r if a.ndim == 3 else a.at[0].add(r)

    vd_old = jnp.asarray(met.vd)
    out = {
        "vd": vd_gas.astype(vd_old.dtype),
        "emis": _add_l1(met.emis, hc_gas * inv_zf0),
    }
    if met.nr_vd is not None:
        out["nr_vd"] = vd_nr.astype(jnp.asarray(met.nr_vd).dtype)
    if met.nr_emis is not None:
        out["nr_emis"] = _add_l1(met.nr_emis, hc_nr * inv_zf0)
    return replace(met, **out)


def scale_met_biog_emissions(
    met: Met3D,
    scale: jax.Array,
    ctrl_gas_idx: Sequence[int],
    *,
    emis_layer_mode: str = "all",
) -> Met3D:
    """Apply emission-control scale factors to per-step BEIS4 biogenic emissions.

    Companion to the scripts' ``_scale_met_emissions`` (which scale hourly
    ``emis``): when ``met.beis_met`` is present, biogenic VOCs are not in
    ``emis`` and are scaled here through ``BeisMet2D.biog_scale`` so that
    controls such as ``ISOP``/``TERP`` keep covering biogenic sources.

    Args:
        met: Hourly :class:`Met3D`.
        scale: Control factors ``(..., n_ctrl)``; leading dims broadcast to
            ``(ny, nx)`` (scalar per control or spatial ``(ny, nx, n_ctrl)``) ``[1]``.
        ctrl_gas_idx: Mechanism gas species index per control (``-1`` if none).
        emis_layer_mode: ``"all"``/``"surface"`` scale biogenics (layer 1);
            ``"elevated"`` leaves them unchanged.
    """
    bm = met.beis_met
    if bm is None or emis_layer_mode == "elevated":
        return met
    if emis_layer_mode not in ("all", "surface"):
        raise ValueError(f"Unsupported emis_layer_mode {emis_layer_mode!r}.")
    ny, nx = bm.temp2.shape
    n_gas = bm.mlfac.shape[-1]
    bs = (
        jnp.ones((ny, nx, n_gas), dtype=jnp.float64)
        if bm.biog_scale is None
        else jnp.asarray(bm.biog_scale, dtype=jnp.float64)
    )
    for k, gi in enumerate(ctrl_gas_idx):
        if gi >= 0:
            bs = bs.at[..., gi].multiply(jnp.asarray(scale, dtype=jnp.float64)[..., k])
    return replace(met, beis_met=replace(bm, biog_scale=bs))


def _interp_met_3d(
    met_start: Met3D,
    met_end: Met3D | None,
    weight: jax.Array,
) -> Met3D:
    """Interpolate two bounding hourly `Met3D` PyTrees at fractional `weight in [0, 1]`.

    Continuous floating-point leaves are linearly interpolated
    `(1 - weight) * a + weight * b`; `lcbl` and `convct` are recomputed from the
    interpolated `(pbl, zf, temp, pres, h2o, hol)` matching CMAQ `ASX_DATA_MOD.F`
    (`GET_MET`, L1147-1174) so `zf[lcbl - 2] <= pbl < zf[lcbl - 1]` holds on every
    substep; remaining discrete leaves (`lsunlight`) use nearest-hour selection
    `where(weight < 0.5, a, b)`. Differing multi-layer emission depths (`emis`,
    `nr_emis`, `aero_emis`) are cleanly zero-padded along axis 0 to
    `max(lays_start, lays_end)`.
    """
    if met_end is None:
        return met_start

    w = jnp.asarray(weight, dtype=jnp.float64)

    # Align emission layer depths if met_start and met_end differ in desid_lays
    emis_s, emis_e = _align_emis_leaf_pair(met_start.emis, met_end.emis)
    nr_s, nr_e = (
        _align_emis_leaf_pair(met_start.nr_emis, met_end.nr_emis)
        if (met_start.nr_emis is not None and met_end.nr_emis is not None)
        else (met_start.nr_emis, met_end.nr_emis)
    )
    if met_start.aero_emis is not None and met_end.aero_emis is not None:
        am_s, am_e = _align_emis_leaf_pair(met_start.aero_emis.mass, met_end.aero_emis.mass)
        an_s, an_e = _align_emis_leaf_pair(met_start.aero_emis.num, met_end.aero_emis.num)
        as_s, as_e = _align_emis_leaf_pair(met_start.aero_emis.srf, met_end.aero_emis.srf)
        ae_s = AeroState(mass=am_s, num=an_s, srf=as_s)
        ae_e = AeroState(mass=am_e, num=an_e, srf=as_e)
    else:
        ae_s, ae_e = met_start.aero_emis, met_end.aero_emis

    ms_aligned = replace(met_start, emis=emis_s, nr_emis=nr_s, aero_emis=ae_s)
    me_aligned = replace(met_end, emis=emis_e, nr_emis=nr_e, aero_emis=ae_e)

    def _interp_leaf(a: jax.Array, b: jax.Array) -> jax.Array:
        a_arr = jnp.asarray(a)
        b_arr = jnp.asarray(b)
        if jnp.issubdtype(a_arr.dtype, jnp.floating):
            return (1.0 - w) * a_arr + w * b_arr
        return jnp.where(w < 0.5, a_arr, b_arr)

    met_interp = jax.tree_util.tree_map(_interp_leaf, ms_aligned, me_aligned)

    # Match CMAQ ASX_DATA_MOD.F L1147-1174 (GET_MET): recompute LPBL (lcbl) and
    # CONVCT from the interpolated step-midpoint PBL, ZF, THETAV, and HOL instead
    # of nearest-hour selection. Switching lcbl to met_end at w >= 0.5 while pbl
    # is linearly interpolated can leave pbl < zf[lcbl - 2], making ACM2's
    # mdwn[lcbl - 1] = mbar * (pbl - zf[lcbl - 2]) / dzh negative (anti-mixing).
    nz_interp = met_interp.zf.shape[0]
    above_pbl = met_interp.pbl[None, :, :] < met_interp.zf
    any_above = jnp.any(above_pbl, axis=0)
    first_idx_0 = jnp.argmax(above_pbl, axis=0)
    max_lcbl = max(nz_interp - 1, 1)
    lcbl_interp = jnp.clip(
        jnp.where(any_above, first_idx_0 + 1, max_lcbl),
        1,
        max_lcbl,
    ).astype(jnp.int32)
    if nz_interp > 3:
        qv_01 = met_interp.h2o[:2] * (1.0e-6 * _EDDY_MWWAT / _EDDY_MWAIR)
        tv_01 = compute_thetav(
            met_interp.temp[:2],
            met_interp.pres[:2] * _CLD_STDATMPA,
            qv_01,
        )
        convct_interp = (
            ((tv_01[0] - tv_01[1]) > _EDDY_CONVCT_EPS)
            & (met_interp.hol < -0.02)
            & (lcbl_interp > 3)
        )
    elif nz_interp >= 2:
        convct_interp = (
            met_interp.convct
            & (met_interp.hol < -0.02)
            & (lcbl_interp >= 2)
            & (met_interp.pbl > met_interp.zf[0])
        )
    else:
        convct_interp = jnp.zeros_like(met_interp.convct, dtype=jnp.bool_)
    met_interp = replace(met_interp, lcbl=lcbl_interp, convct=convct_interp)

    # Match CMAQ rescld.F L469 / convcld_acm.F L921: MCIP accumulated precipitation
    # (RN, RC) is NOT linearly interpolated — hold constant at end-of-hour met_end.
    if met_start.cloud_met is not None and met_end.cloud_met is not None and met_interp.cloud_met is not None:
        met_interp = replace(
            met_interp,
            cloud_met=replace(
                met_interp.cloud_met,
                rn=jnp.asarray(met_end.cloud_met.rn, dtype=jnp.float64),
                rc=jnp.asarray(met_end.cloud_met.rc, dtype=jnp.float64),
                lwmask=jnp.asarray(met_start.cloud_met.lwmask, dtype=jnp.float64),
                metstep_hr=jnp.asarray(met_end.cloud_met.metstep_hr, dtype=jnp.float64),
            ),
        )
    if (
        met_start.stage_aero_met is not None
        and met_end.stage_aero_met is not None
        and met_interp.stage_aero_met is not None
    ):
        sam_updates: dict[str, jax.Array] = {}
        if met_end.stage_aero_met.rn is not None:
            sam_updates["rn"] = jnp.asarray(met_end.stage_aero_met.rn, dtype=jnp.float64)
        if met_end.stage_aero_met.rc is not None:
            sam_updates["rc"] = jnp.asarray(met_end.stage_aero_met.rc, dtype=jnp.float64)
        if sam_updates:
            met_interp = replace(
                met_interp,
                stage_aero_met=replace(met_interp.stage_aero_met, **sam_updates),
            )
    if (
        met_start.stage_bidi_met is not None
        and met_end.stage_bidi_met is not None
        and met_interp.stage_bidi_met is not None
    ):
        sbm_s = met_start.stage_bidi_met
        met_interp = replace(
            met_interp,
            stage_bidi_met=replace(
                met_interp.stage_bidi_met,
                lwmask=jnp.asarray(sbm_s.lwmask, dtype=jnp.float64),
                wsat=jnp.asarray(sbm_s.wsat, dtype=jnp.float64),
                wwlt=jnp.asarray(sbm_s.wwlt, dtype=jnp.float64),
                wres=jnp.asarray(sbm_s.wres, dtype=jnp.float64),
                bslp=jnp.asarray(sbm_s.bslp, dtype=jnp.float64),
                mhp1=jnp.asarray(sbm_s.mhp1, dtype=jnp.float64),
                mhp2=jnp.asarray(sbm_s.mhp2, dtype=jnp.float64),
                bds1=jnp.asarray(sbm_s.bds1, dtype=jnp.float64),
                bds2=jnp.asarray(sbm_s.bds2, dtype=jnp.float64),
                knit1=jnp.asarray(sbm_s.knit1, dtype=jnp.float64),
                knit2=jnp.asarray(sbm_s.knit2, dtype=jnp.float64),
                frac_ag=jnp.asarray(sbm_s.frac_ag, dtype=jnp.float64),
                frac_ir=jnp.asarray(sbm_s.frac_ir, dtype=jnp.float64),
                c_gam=jnp.asarray(sbm_s.c_gam, dtype=jnp.float64),
                delta_gamma1_day=jnp.asarray(sbm_s.delta_gamma1_day, dtype=jnp.float64),
                delta_gamma2_day=jnp.asarray(sbm_s.delta_gamma2_day, dtype=jnp.float64),
                apply_daily_fert=jnp.asarray(sbm_s.apply_daily_fert, dtype=jnp.bool_),
            ),
        )
    if met_start.pvo3_lat is not None:
        met_interp = replace(
            met_interp, pvo3_lat=jnp.asarray(met_start.pvo3_lat, dtype=jnp.float64)
        )
    if met_start.pvo3_gc is not None:
        met_interp = replace(
            met_interp, pvo3_gc=jnp.asarray(met_start.pvo3_gc, dtype=jnp.float64)
        )
    return met_interp


def _normalize_state3d(
    state0: State3D,
    *,
    init_wdep: bool = False,
    state_dtype: Any | None = None,
) -> State3D:
    """Cast all `State3D` leaves to canonical dtypes and zero-initialize optional `ddep`/`wdep`.

    When ``state_dtype`` is ``None``, Tier-1 prognostic fields (``conc``,
    ``nr_conc``, ``aero``) preserve ``state0.conc.dtype`` (if floating, else
    ``float64``) so mixed-precision ``float32`` states pass cleanly through
    :func:`run_hourly_adjoint` and :func:`run_hourly_hvp`. Tier-3 deposition
    accumulators and ``abflux_state`` are always ``float64``.
    """
    conc_raw = jnp.asarray(state0.conc)
    if state_dtype is None:
        t1_dtype = conc_raw.dtype if jnp.issubdtype(conc_raw.dtype, jnp.floating) else jnp.float64
    else:
        t1_dtype = state_dtype
    conc0 = jnp.asarray(conc_raw, dtype=t1_dtype)
    _, ny, nx, n_spc = conc0.shape
    aero0 = None
    aero_ddep0 = None
    aero_wdep0 = None
    if state0.aero is not None:
        aero0 = AeroState(
            mass=jnp.asarray(state0.aero.mass, dtype=t1_dtype),
            num=jnp.asarray(state0.aero.num, dtype=t1_dtype),
            srf=jnp.asarray(state0.aero.srf, dtype=t1_dtype),
        )
        n_aerospc = aero0.mass.shape[3]
        if state0.aero_ddep is not None:
            aero_ddep0 = AeroState(
                mass=jnp.asarray(state0.aero_ddep.mass, dtype=jnp.float64),
                num=jnp.asarray(state0.aero_ddep.num, dtype=jnp.float64),
                srf=jnp.asarray(state0.aero_ddep.srf, dtype=jnp.float64),
            )
        else:
            aero_ddep0 = AeroState(
                mass=jnp.zeros((ny, nx, n_aerospc, N_MODE), dtype=jnp.float64),
                num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
            )
        if state0.aero_wdep is not None:
            aero_wdep0 = AeroState(
                mass=jnp.asarray(state0.aero_wdep.mass, dtype=jnp.float64),
                num=jnp.asarray(state0.aero_wdep.num, dtype=jnp.float64),
                srf=jnp.asarray(state0.aero_wdep.srf, dtype=jnp.float64),
            )
        elif init_wdep:
            aero_wdep0 = AeroState(
                mass=jnp.zeros((ny, nx, n_aerospc, N_MODE), dtype=jnp.float64),
                num=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
                srf=jnp.zeros((ny, nx, N_MODE), dtype=jnp.float64),
            )

    nr0 = None
    nr_ddep0 = None
    nr_wdep0 = None
    if state0.nr_conc is not None:
        nr0 = jnp.asarray(state0.nr_conc, dtype=t1_dtype)
        if state0.nr_ddep is not None:
            nr_ddep0 = jnp.asarray(state0.nr_ddep, dtype=jnp.float64)
        else:
            nr_ddep0 = jnp.zeros((ny, nx, nr0.shape[3]), dtype=jnp.float64)
        if state0.nr_wdep is not None:
            nr_wdep0 = jnp.asarray(state0.nr_wdep, dtype=jnp.float64)
        elif init_wdep:
            nr_wdep0 = jnp.zeros((ny, nx, nr0.shape[3]), dtype=jnp.float64)

    wdep0 = (
        jnp.asarray(state0.wdep, dtype=jnp.float64)
        if state0.wdep is not None
        else (jnp.zeros((ny, nx, n_spc), dtype=jnp.float64) if init_wdep else None)
    )
    hp_wdep0 = (
        jnp.asarray(state0.hp_wdep, dtype=jnp.float64)
        if state0.hp_wdep is not None
        else (jnp.zeros((ny, nx), dtype=jnp.float64) if init_wdep else None)
    )
    abflux0 = (
        AbfluxState(
            gamma1=jnp.asarray(state0.abflux_state.gamma1, dtype=jnp.float64),
            gamma2=jnp.asarray(state0.abflux_state.gamma2, dtype=jnp.float64),
            nh3_bidi_emis=jnp.asarray(state0.abflux_state.nh3_bidi_emis, dtype=jnp.float64),
            nh3_bidi_emis_ag=jnp.asarray(state0.abflux_state.nh3_bidi_emis_ag, dtype=jnp.float64),
            nh3_bidi_emis_bio=jnp.asarray(state0.abflux_state.nh3_bidi_emis_bio, dtype=jnp.float64),
        )
        if state0.abflux_state is not None
        else None
    )

    return State3D(
        conc=conc0,
        ddep=jnp.asarray(state0.ddep, dtype=jnp.float64),
        xy_first=jnp.asarray(state0.xy_first, dtype=jnp.bool_),
        aero=aero0,
        nr_conc=nr0,
        aero_ddep=aero_ddep0,
        nr_ddep=nr_ddep0,
        wdep=wdep0,
        nr_wdep=nr_wdep0,
        aero_wdep=aero_wdep0,
        hp_wdep=hp_wdep0,
        abflux_state=abflux0,
    )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "state_init",
        "conc_sum0",
        "nr_sum0",
        "aero_sum0",
        "chem_diag0",
        "sanity_diag0",
        "aod_sum0",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class _HourInitPayload:
    """Internal PyTree returned by `run_3d_hour` in stepwise `init` decomposition mode."""

    state_init: State3D
    conc_sum0: jax.Array
    nr_sum0: jax.Array | None
    aero_sum0: AeroState | None
    chem_diag0: ROS3StepDiagnostics | EBIStepDiagnostics | None
    sanity_diag0: SanityDiagnostics | None
    aod_sum0: jax.Array | None


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["state_next", "step_aod", "step_diag", "step_sanity"],
    meta_fields=[],
)
@dataclass(frozen=True)
class _HourSingleStepPayload:
    """Internal PyTree returned by `run_3d_hour` in stepwise `step` decomposition mode."""

    state_next: State3D
    step_aod: jax.Array | None
    step_diag: ROS3StepDiagnostics | EBIStepDiagnostics | None
    step_sanity: SanityDiagnostics | None


@dataclass
class _Run3DHourContext:
    """Execution context allowing `run_hourly_adjoint`/`run_hourly_hvp` to control `run_3d_hour`."""

    mode: Literal["normal", "init", "step", "finalize"] = "normal"
    checkpoint_segments: int | None = None
    step_index: jax.Array | None = None
    expected_state_in: Any = None
    fin_state_init: State3D | None = None
    fin_state_end: State3D | None = None
    fin_conc_sum: jax.Array | None = None
    fin_nr_sum: jax.Array | None = None
    fin_aero_sum: AeroState | None = None
    fin_chem_diag: ROS3StepDiagnostics | EBIStepDiagnostics | None = None
    fin_sanity_diag: SanityDiagnostics | None = None
    fin_aod_sum: jax.Array | None = None
    seen_calls: int = 0
    n_steps: int | None = None
    chem_solver: ChemSolver | None = None


_RUN_3D_HOUR_CTX: contextvars.ContextVar[_Run3DHourContext | None] = contextvars.ContextVar(
    "_RUN_3D_HOUR_CTX", default=None
)


@contextlib.contextmanager
def _run_3d_hour_context(ctx: _Run3DHourContext):
    token = _RUN_3D_HOUR_CTX.set(ctx)
    try:
        yield ctx
    finally:
        _RUN_3D_HOUR_CTX.reset(token)


def _validate_checkpoint_segments(checkpoint_segments: int | None) -> int | None:
    if checkpoint_segments is None:
        return None
    if isinstance(checkpoint_segments, bool):
        raise ValueError(
            f"checkpoint_segments must be a positive integer or None, got {checkpoint_segments!r}"
        )
    seg = int(checkpoint_segments)
    if seg < 1:
        raise ValueError(
            f"checkpoint_segments must be >= 1 or None, got {checkpoint_segments!r}"
        )
    return seg


def run_3d_hour(
    rtab: RateTable,
    ktab: KineticsTable,
    state0: State3D,
    met_start: Met3D,
    grid: Grid3D,
    *,
    met_end: Met3D | None = None,
    n_steps: int = 12,
    dt_sec: float | jax.Array = 300.0,
    interp_midpoint: bool = True,
    splitting: SplittingScheme = "sequential",
    ros3_config: ROS3Config = ROS3Config(),
    chem_solver: ChemSolver = "ros3",
    sparse_pattern: SparseLUPattern | None = None,
    chem_chunk_size: int | None = None,
    chem_checkpoint_chunks: bool = False,
    checkpoint_operators: bool = False,
    checkpoint_segments: int | None = None,
    hdiff_bc: BoundaryCondition = "zero_flux",
    vdiff_max_substeps: int = 1024,
    vdiff_n_substeps: int | None = None,
    hadv_max_substeps: int = 256,
    hadv_cfl: float = 0.75,
    hadv_n_substeps: int | jax.Array | None = None,
    hdiff_max_substeps: int = 1024,
    hdiff_n_substeps: int | None = None,
    zadv_epsf: float = 1.0e-3,
    zadv_max_vel_iter: int = 50,
    zadv_max_cfl_iter: int = 30,
    zadv_zero_top_flux: bool = True,
    dd_conv: jax.Array | None = None,
    dens1: jax.Array | float | None = None,
    aero_map: AeroMechMap | None = None,
    enable_aero: bool | None = None,
    aero_chunk_z: int | None = None,
    aero_checkpoint_chunks: bool = False,
    volinorg_dt_substep_max: float = AERO_DYN_TSTEP,
    volinorg_n_substeps: int | None = None,
    aero_fastcoag: bool = True,
    aero_coag_moments: int = 2,
    aero_do_modemerge: bool = True,
    aero_minchk: bool = True,
    aero_icbc_check: bool = True,
    bc_aero_m2wet: bool = False,
    bc_aero_m2use: bool = True,
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    volinorg_stop_grad_coarse_rev: bool = False,
    phot_table: PhotTable | None = None,
    optics_table: OpticsTable | None = None,
    o3_idx: int | None = None,
    no2_idx: int | None = None,
    enable_inline_phot: bool | None = None,
    enable_phot_cloud_optics: bool = False,
    phot_use_acm_cloud: bool = True,
    enable_phot_aero_optics: bool = True,
    phot_chunk_y: int | None = None,
    phot_checkpoint_chunks: bool = False,
    aq_table: AqDataTable | None = None,
    enable_cldproc: bool | None = None,
    cld_chunk_y: int | None = None,
    cld_checkpoint_chunks: bool = False,
    cld_res_batch_size: int | None = None,
    cld_conv_batch_size: int | None = None,
    acm_max_substeps: int = 128,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
    cld_check_convergence: bool = True,
    enable_grav_setl: bool = False,
    grav_setl_max_substeps: int = 11,
    grav_setl_n_substeps: int | None = None,
    enable_pvo3: bool = False,
    enable_sfc_hono: bool = False,
    hono_idx: int | None = None,
    hno3_idx: int | None = None,
    precision: PrecisionMode = "fp64",
    return_ros3_diagnostics: bool = False,
    track_ros3_clamped_mass: bool | None = None,
    cmaq_transport_density_timing: bool = True,
    return_sanity_diagnostics: bool = False,
    return_aod_550: bool | None = None,
) -> HourlyStepOutput:
    """Stream one hour (`n_steps` sync steps of `dt_sec`) without stacking history in VRAM.

    Each synchronization step is wrapped in `@jax.checkpoint` inside a
    `jax.lax.scan` that accumulates trapezoidal hourly averages (`aconc`,
    `nr_aconc`, `aero_aconc`; CMAQ `driver.F` rule) and returns only the end-of-hour `State3D`,
    hourly-averaged `ACONC`, and hourly `DRYDEP` increments (`ddep_hour`,
    `nr_ddep_hour`, `aero_ddep_hour`).

    Args:
        rtab: Compiled `RateTable` for the chemical mechanism.
        ktab: Compiled `KineticsTable` for the chemical mechanism.
        state0: Start-of-hour `State3D` (`conc: (nz, ny, nx, n_spc) [ppmV]`,
            optional `nr_conc: (nz, ny, nx, n_nr) [ppmV]`, optional
            `aero: AeroState [ug m^-3, # m^-3, m^2 m^-3]`).
        met_start: Start-of-hour `Met3D`.
        grid: Static `Grid3D`.
        met_end: Optional end-of-hour `Met3D`. When provided, continuous fields
            are linearly interpolated across the `n_steps` sub-steps of the hour.
        n_steps: Static number of sync steps per hour (default `12` for `300 s`).
        cmaq_transport_density_timing: If `True` (default) and `met_end` is given with
            `splitting="sequential"`, pass start- and end-of-step `DENSA_J`/`DENS` (linear in
            time between `met_start` and `met_end`) to `step_3d`, so `COUPLE`/`ZADV` use
            start-of-step density and aerosols are decoupled by end-of-step `JACOBM`, as in
            CMAQ v6.0 (see :class:`TransportDensityBounds`). `False` uses the sync-step met
            density throughout.
        dt_sec: Synchronization time step per sub-step, shape `()` `[s]` (default `300.0`).
        interp_midpoint: If `True` (default), evaluate linear `met_start -> met_end`
            interpolation at step midpoints `(k + 0.5) / n_steps`; if `False`,
            at left endpoints `k / n_steps`.
        splitting: `"sequential"` (CMAQ `sciproc.F`) or `"strang"`.
        ros3_config: `ROS3Config` tolerances and step bounds.
        sparse_pattern: Optional Markowitz `SparseLUPattern`.
        chem_chunk_size: Optional flattened cell chunk size for `chem_3d_step`.
        chem_checkpoint_chunks: If `True`, checkpoint scanned chemistry chunks.
        checkpoint_operators: If `True`, wrap `VDIFF`, transport, `KHETERO`,
            `CHEM`, and `AERO` individually in `jax.checkpoint` per step.
        checkpoint_segments: Optional positive integer `S` enabling nested
            checkpointed `jax.lax.scan` over `S` outer segments of sync steps
            (default `None`, flat single scan). Reduces reverse-mode carry
            memory across the hour from `n_steps` to roughly `S + n_steps / S`
            with mathematically identical results.
        hdiff_bc: Lateral BC for `HDIFF`.
        vdiff_max_substeps: Bounded substep budget for `VDIFF`.
        vdiff_n_substeps: Optional static substep count for `VDIFF`.
        hadv_max_substeps: Bounded substep budget for `HADV`.
        hadv_cfl:
            Courant limit for adaptive `HADV` substeps (CMAQ `CTM_ADV_CFL`; CMAQ v6.0's code default
            is 0.75, and the EPA 12SE1/12US1 run scripts set 0.95).
        hadv_n_substeps: Optional static substep count for `HADV`.
        hdiff_max_substeps: Bounded substep budget for `HDIFF`.
        hdiff_n_substeps: Optional static substep count for `HDIFF`.
        zadv_epsf: Relative flux tolerance in `VPPM`.
        zadv_max_vel_iter: Maximum `VPPM` velocity iterations.
        zadv_max_cfl_iter: Maximum vertical CFL subcycling iterations.
        zadv_zero_top_flux: Enforce exact zero top flux in `ZADV`.
        dd_conv: Optional gas dry-deposition conversion `(n_spc,)` `[kg ha^-1 / ...]`.
        dens1: Optional layer-1 air density `[kg m^-3]`, scalar `()` or 2D `(ny, nx)`.
        aero_map: Optional compiled `AeroMechMap`.
        enable_aero: Optional aerosol physics toggle.
        aero_chunk_z: Optional vertical chunk size for `KHETERO` and `AERO`.
        aero_checkpoint_chunks: If `True`, checkpoint vertical chunks inside `AERO`.
        volinorg_dt_substep_max: Maximum coarse-mode `VOLINORG` sub-step `[s]`.
        volinorg_n_substeps: Optional static `VOLINORG` sub-step count.
        aero_fastcoag: Use `GETCOAGS` (`True`) or Gauss-Hermite (`False`).
        aero_coag_moments: Number of coagulating moments (`2` or `3`).
        aero_do_modemerge: Enable mode merging (`True`).
        aero_minchk: Enforce CMAQ minimum concentration floors in `KHETERO`/`AERO`.

    Returns:
        :class:`HourlyStepOutput` containing `state_end` (with cumulative
        `ddep`/`wdep` matching `State3D` conventions), hourly-averaged
        `aconc` / `nr_aconc` / `aero_aconc`, hourly dry-deposition increments
        `ddep_hour` / `nr_ddep_hour` / `aero_ddep_hour`, and (when `CLDPROC` is
        active) hourly wet-deposition increments `wdep_hour` / `nr_wdep_hour` /
        `aero_wdep_hour` / `hp_wdep_hour`.
    """
    n_steps_int = int(n_steps)
    if n_steps_int < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if splitting not in ("strang", "sequential"):
        raise ValueError(
            f"Unsupported splitting={splitting!r}; expected 'strang' or 'sequential'."
        )
    seg_arg = _validate_checkpoint_segments(checkpoint_segments)
    ctx = _RUN_3D_HOUR_CTX.get()
    if ctx is not None:
        ctx.seen_calls += 1
        ctx.n_steps = n_steps_int
        ctx.chem_solver = chem_solver
    eff_segments = (
        seg_arg
        if seg_arg is not None
        else (_validate_checkpoint_segments(ctx.checkpoint_segments) if ctx is not None else None)
    )

    aero_active = _resolve_aero_active(state0, aero_map, enable_aero)
    phot_active = _resolve_inline_phot_active(
        met_start, phot_table, optics_table, o3_idx, no2_idx, enable_inline_phot
    )
    cldproc_active = _resolve_cldproc_active(met_start, aq_table, enable_cldproc)
    phot_aero_optics_active = (
        phot_active
        and bool(enable_phot_aero_optics)
        and (aero_map is not None)
        and (state0.aero is not None)
    )
    resolved_vol_n_substeps = volinorg_n_substeps
    if aero_active and resolved_vol_n_substeps is None:
        if isinstance(dt_sec, jax.core.Tracer):
            raise ValueError(
                "volinorg_n_substeps must be passed as a static int when dt_sec is a JAX tracer"
            )
        dt_val = float(np.max(np.asarray(dt_sec)))
        resolved_vol_n_substeps = max(
            1, int(math.ceil(max(dt_val, 0.0) / float(volinorg_dt_substep_max)))
        )

    state_dtype = _resolve_precision_dtype(precision)

    if ctx is not None and ctx.mode == "finalize":
        assert ctx.fin_state_init is not None and ctx.fin_state_end is not None
        assert ctx.fin_conc_sum is not None
        state_init = ctx.fin_state_init
        state_end = ctx.fin_state_end
        conc_sum = ctx.fin_conc_sum
        nr_sum = ctx.fin_nr_sum
        aero_sum = ctx.fin_aero_sum
        chem_diag_end = ctx.fin_chem_diag
        sanity_diag_end = ctx.fin_sanity_diag
        aod_sum_end = ctx.fin_aod_sum
        abflux_active = (
            state_init.nr_conc is not None
            and state_init.abflux_state is not None
            and met_start.stage_bidi_met is not None
            and met_start.stage_aero_met is not None
        )
    else:
        step_kwargs = dict(
            splitting=splitting,
            ros3_config=ros3_config,
            chem_solver=chem_solver,
            sparse_pattern=sparse_pattern,
            chem_chunk_size=chem_chunk_size,
            chem_checkpoint_chunks=chem_checkpoint_chunks,
            checkpoint_operators=checkpoint_operators,
            hdiff_bc=hdiff_bc,
            vdiff_max_substeps=vdiff_max_substeps,
            vdiff_n_substeps=vdiff_n_substeps,
            hadv_max_substeps=hadv_max_substeps,
            hadv_cfl=hadv_cfl,
            hadv_n_substeps=hadv_n_substeps,
            hdiff_max_substeps=hdiff_max_substeps,
            hdiff_n_substeps=hdiff_n_substeps,
            zadv_epsf=zadv_epsf,
            zadv_max_vel_iter=zadv_max_vel_iter,
            zadv_max_cfl_iter=zadv_max_cfl_iter,
            zadv_zero_top_flux=zadv_zero_top_flux,
            dd_conv=dd_conv,
            dens1=dens1,
            aero_map=aero_map,
            enable_aero=enable_aero,
            aero_chunk_z=aero_chunk_z,
            aero_checkpoint_chunks=aero_checkpoint_chunks,
            volinorg_dt_substep_max=volinorg_dt_substep_max,
            volinorg_n_substeps=resolved_vol_n_substeps,
            aero_fastcoag=aero_fastcoag,
            aero_coag_moments=aero_coag_moments,
            aero_do_modemerge=aero_do_modemerge,
            aero_minchk=aero_minchk,
            aero_icbc_check=aero_icbc_check,
            bc_aero_m2wet=bc_aero_m2wet,
            bc_aero_m2use=bc_aero_m2use,
            isorropia_compat=isorropia_compat,
            volinorg_stop_grad_coarse_rev=volinorg_stop_grad_coarse_rev,
            phot_table=phot_table,
            optics_table=optics_table,
            o3_idx=o3_idx,
            no2_idx=no2_idx,
            enable_inline_phot=enable_inline_phot,
            enable_phot_cloud_optics=enable_phot_cloud_optics,
            phot_use_acm_cloud=phot_use_acm_cloud,
            enable_phot_aero_optics=enable_phot_aero_optics,
            phot_chunk_y=phot_chunk_y,
            phot_checkpoint_chunks=phot_checkpoint_chunks,
            aq_table=aq_table,
            enable_cldproc=enable_cldproc,
            cld_chunk_y=cld_chunk_y,
            cld_checkpoint_chunks=cld_checkpoint_chunks,
            cld_res_batch_size=cld_res_batch_size,
            cld_conv_batch_size=cld_conv_batch_size,
            acm_max_substeps=acm_max_substeps,
            aqchem_max_substeps=aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
            cld_check_convergence=cld_check_convergence,
            enable_grav_setl=enable_grav_setl,
            grav_setl_max_substeps=grav_setl_max_substeps,
            grav_setl_n_substeps=grav_setl_n_substeps,
            enable_pvo3=enable_pvo3,
            enable_sfc_hono=enable_sfc_hono,
            hono_idx=hono_idx,
            hno3_idx=hno3_idx,
            precision=precision,
            return_ros3_diagnostics=return_ros3_diagnostics,
            track_ros3_clamped_mass=track_ros3_clamped_mass,
            return_sanity_diagnostics=return_sanity_diagnostics,
            return_aod_550=phot_aero_optics_active,
        )

        offset = 0.5 if interp_midpoint else 0.0
        use_density_bounds = bool(
            cmaq_transport_density_timing and met_end is not None and splitting == "sequential"
        )
        if use_density_bounds:
            assert met_end is not None
            rhoj_a = jnp.asarray(met_start.rhoj, dtype=jnp.float64)
            rhoj_b = jnp.asarray(met_end.rhoj, dtype=jnp.float64)
            dens_a = _get_airdens_3d(met_start, dtype=jnp.float64)
            dens_b = _get_airdens_3d(met_end, dtype=jnp.float64)

        def _density_bounds_at(ws: jax.Array, we: jax.Array) -> TransportDensityBounds | None:
            if not use_density_bounds:
                return None
            return TransportDensityBounds(
                rhoj_start=(1.0 - ws) * rhoj_a + ws * rhoj_b,
                airdens_start=(1.0 - ws) * dens_a + ws * dens_b,
                rhoj_end=(1.0 - we) * rhoj_a + we * rhoj_b,
                airdens_end=(1.0 - we) * dens_a + we * dens_b,
            )

        def _run_single_step(
            st_cur: State3D, w_k: jax.Array, ws_k: jax.Array, we_k: jax.Array
        ) -> _HourSingleStepPayload:
            met_k = _interp_met_3d(met_start, met_end, w_k)
            if met_k.beis_met is not None:
                met_k = _add_online_beis4(met_k, grid)
            if met_k.stage_gas_met is not None:
                met_k = _apply_online_stage_gas_vd(met_k)
            db_k = _density_bounds_at(ws_k, we_k)
            step_res = step_3d(
                rtab,
                ktab,
                st_cur,
                met_k,
                grid,
                dt_sec,
                transport_density_bounds=db_k,
                **step_kwargs,
            )
            if phot_aero_optics_active:
                step_aod = step_res[-1]
                step_core = step_res[:-1] if len(step_res) > 2 else step_res[0]
            else:
                step_aod = None
                step_core = step_res
            if return_ros3_diagnostics and return_sanity_diagnostics:
                st_next, step_diag, step_sanity = step_core
            elif return_ros3_diagnostics:
                st_next, step_diag = step_core
                step_sanity = None
            elif return_sanity_diagnostics:
                st_next, step_sanity = step_core
                step_diag = None
            else:
                st_next = step_core
                step_diag = None
                step_sanity = None
            return _HourSingleStepPayload(
                state_next=st_next,
                step_aod=step_aod,
                step_diag=step_diag,
                step_sanity=step_sanity,
            )

        if ctx is not None and ctx.mode == "step":
            if ctx.expected_state_in is not None and state0 is not ctx.expected_state_in:
                raise ValueError(
                    "offload_steps=True requires hour_step_fn to pass `state` unchanged into run_3d_hour."
                )
            assert ctx.step_index is not None
            k_f = jnp.asarray(ctx.step_index, dtype=jnp.float64)
            w_k = (k_f + offset) / float(n_steps_int)
            ws_k = k_f / float(n_steps_int)
            we_k = (k_f + 1.0) / float(n_steps_int)
            return _run_single_step(state0, w_k, ws_k, we_k)  # type: ignore[return-value]

        state_init = _normalize_state3d(state0, init_wdep=cldproc_active, state_dtype=state_dtype)
        abflux_active = (
            state_init.nr_conc is not None
            and state_init.abflux_state is not None
            and met_start.stage_bidi_met is not None
            and met_start.stage_aero_met is not None
        )
        if abflux_active:
            assert state_init.abflux_state is not None and met_start.stage_bidi_met is not None
            state_init = replace(
                state_init,
                abflux_state=apply_daily_abflux_fert(
                    state_init.abflux_state, met_start.stage_bidi_met
                ),
            )

        conc_sum0 = jnp.zeros_like(state_init.conc)
        nr_sum0 = jnp.zeros_like(state_init.nr_conc) if state_init.nr_conc is not None else None
        aero_sum0 = (
            jax.tree_util.tree_map(jnp.zeros_like, state_init.aero)
            if state_init.aero is not None
            else None
        )
        chem_diag0 = (
            (
                _zero_ebi_step_diagnostics()
                if chem_solver == "ebi"
                else _zero_ros3_step_diagnostics(ktab.n_species)
            )
            if return_ros3_diagnostics
            else None
        )
        merge_step_diag = (
            _merge_ebi_step_diagnostics if chem_solver == "ebi" else _merge_ros3_step_diagnostics
        )
        n_het_sanity = len(aero_map.het_names) if (aero_active and aero_map is not None) else 0
        sanity_diag0 = zero_sanity_diagnostics(n_het_sanity) if return_sanity_diagnostics else None
        aod_sum0 = (
            jnp.zeros(state_init.conc.shape[1:3], dtype=jnp.float64)
            if phot_aero_optics_active
            else None
        )

        if ctx is not None and ctx.mode == "init":
            return _HourInitPayload(  # type: ignore[return-value]
                state_init=state_init,
                conc_sum0=conc_sum0,
                nr_sum0=nr_sum0,
                aero_sum0=aero_sum0,
                chem_diag0=chem_diag0,
                sanity_diag0=sanity_diag0,
                aod_sum0=aod_sum0,
            )

        weights = (jnp.arange(n_steps_int, dtype=jnp.float64) + offset) / float(n_steps_int)
        # Sync-step boundaries k/N and (k+1)/N for CMAQ COUPLE / ZADV / DECOUPLE density timing
        w_start = jnp.arange(n_steps_int, dtype=jnp.float64) / float(n_steps_int)
        w_end = (jnp.arange(n_steps_int, dtype=jnp.float64) + 1.0) / float(n_steps_int)

        @jax.checkpoint
        def _scan_step(carry, w_in):
            w_k, ws_k, we_k = w_in
            st_cur, c_sum, nr_sum, a_sum, r_diag, s_diag, aod_sum = carry
            step_out = _run_single_step(st_cur, w_k, ws_k, we_k)
            st_next = step_out.state_next
            if phot_aero_optics_active:
                assert aod_sum is not None and step_out.step_aod is not None
                aod_sum_n = aod_sum + step_out.step_aod
            else:
                aod_sum_n = None
            if return_ros3_diagnostics and return_sanity_diagnostics:
                assert (
                    r_diag is not None
                    and s_diag is not None
                    and step_out.step_diag is not None
                    and step_out.step_sanity is not None
                )
                r_diag_n = merge_step_diag(r_diag, step_out.step_diag)
                s_diag_n = merge_sanity_diagnostics(
                    s_diag,
                    step_out.step_sanity,
                    ebi_nbkups_a=r_diag.max_nbkups if chem_solver == "ebi" else None,
                    ebi_nbkups_b=step_out.step_diag.max_nbkups if chem_solver == "ebi" else None,
                )
            elif return_ros3_diagnostics:
                assert r_diag is not None and step_out.step_diag is not None
                r_diag_n = merge_step_diag(r_diag, step_out.step_diag)
                s_diag_n = None
            elif return_sanity_diagnostics:
                assert s_diag is not None and step_out.step_sanity is not None
                r_diag_n = None
                s_diag_n = merge_sanity_diagnostics(s_diag, step_out.step_sanity)
            else:
                r_diag_n = None
                s_diag_n = None
            c_sum_n = c_sum + st_next.conc
            nr_sum_n = (
                nr_sum + st_next.nr_conc
                if (nr_sum is not None and st_next.nr_conc is not None)
                else None
            )
            a_sum_n = (
                jax.tree_util.tree_map(lambda acc, val: acc + val, a_sum, st_next.aero)
                if (a_sum is not None and st_next.aero is not None)
                else None
            )
            return (st_next, c_sum_n, nr_sum_n, a_sum_n, r_diag_n, s_diag_n, aod_sum_n), None

        carry0 = (state_init, conc_sum0, nr_sum0, aero_sum0, chem_diag0, sanity_diag0, aod_sum0)
        scan_xs = (weights, w_start, w_end)
        if eff_segments is None or eff_segments <= 1 or eff_segments >= n_steps_int:
            carry_end, _ = jax.lax.scan(_scan_step, carry0, scan_xs)
        else:
            base_len, rem = divmod(n_steps_int, eff_segments)

            @jax.checkpoint
            def _scan_segment(carry, seg_w_in):
                carry_out, _ = jax.lax.scan(_scan_step, carry, seg_w_in)
                return carry_out, None

            if rem == 0:
                seg_xs = tuple(arr.reshape(eff_segments, base_len) for arr in scan_xs)
                carry_end, _ = jax.lax.scan(_scan_segment, carry0, seg_xs)
            else:
                n_hi = rem * (base_len + 1)
                seg_xs_hi = tuple(arr[:n_hi].reshape(rem, base_len + 1) for arr in scan_xs)
                seg_xs_lo = tuple(
                    arr[n_hi:].reshape(eff_segments - rem, base_len) for arr in scan_xs
                )
                carry_mid, _ = jax.lax.scan(_scan_segment, carry0, seg_xs_hi)
                carry_end, _ = jax.lax.scan(_scan_segment, carry_mid, seg_xs_lo)

        (state_end, conc_sum, nr_sum, aero_sum, chem_diag_end, sanity_diag_end, aod_sum_end) = (
            carry_end
        )

    # Trapezoidal hourly average over the N sync steps, as in CMAQ v6.0 driver.F
    # (AGRID: start-of-hour C_0 plus 2*C_k per step, finalized as 0.5/N*(AGRID - C_N))
    # and ELMO_PROC.F (same rule for AELMO):
    #     ACONC = (0.5*C_0 + C_1 + ... + C_{N-1} + 0.5*C_N) / N.
    # The scan sums end-of-step states C_1 + ... + C_N, so add 0.5*(C_0 - C_N).
    inv_n = jnp.asarray(1.0 / float(n_steps_int), dtype=state_init.conc.dtype)

    def _trapezoid(acc_sum: jax.Array, c_start: jax.Array, c_end: jax.Array) -> jax.Array:
        return (acc_sum + 0.5 * (c_start - c_end)) * inv_n

    aconc = _trapezoid(conc_sum, state_init.conc, state_end.conc)
    nr_aconc = (
        _trapezoid(nr_sum, state_init.nr_conc, state_end.nr_conc)
        if (nr_sum is not None and state_init.nr_conc is not None and state_end.nr_conc is not None)
        else None
    )
    aero_aconc = (
        jax.tree_util.tree_map(_trapezoid, aero_sum, state_init.aero, state_end.aero)
        if (aero_sum is not None and state_init.aero is not None and state_end.aero is not None)
        else None
    )

    ddep_hour = state_end.ddep - state_init.ddep
    nr_ddep_hour = (
        state_end.nr_ddep - state_init.nr_ddep
        if (state_end.nr_ddep is not None and state_init.nr_ddep is not None)
        else None
    )
    aero_ddep_hour = (
        jax.tree_util.tree_map(lambda end_a, init_a: end_a - init_a, state_end.aero_ddep, state_init.aero_ddep)
        if (state_end.aero_ddep is not None and state_init.aero_ddep is not None)
        else None
    )

    wdep_hour = (
        state_end.wdep - state_init.wdep
        if (state_end.wdep is not None and state_init.wdep is not None)
        else None
    )
    nr_wdep_hour = (
        state_end.nr_wdep - state_init.nr_wdep
        if (state_end.nr_wdep is not None and state_init.nr_wdep is not None)
        else None
    )
    aero_wdep_hour = (
        jax.tree_util.tree_map(lambda end_a, init_a: end_a - init_a, state_end.aero_wdep, state_init.aero_wdep)
        if (state_end.aero_wdep is not None and state_init.aero_wdep is not None)
        else None
    )
    hp_wdep_hour = (
        state_end.hp_wdep - state_init.hp_wdep
        if (state_end.hp_wdep is not None and state_init.hp_wdep is not None)
        else None
    )
    nh3_bidi_emis_hour = (
        state_end.abflux_state.nh3_bidi_emis - state_init.abflux_state.nh3_bidi_emis
        if (abflux_active and state_end.abflux_state is not None and state_init.abflux_state is not None)
        else None
    )
    nh3_bidi_emis_ag_hour = (
        state_end.abflux_state.nh3_bidi_emis_ag - state_init.abflux_state.nh3_bidi_emis_ag
        if (abflux_active and state_end.abflux_state is not None and state_init.abflux_state is not None)
        else None
    )
    nh3_bidi_emis_bio_hour = (
        state_end.abflux_state.nh3_bidi_emis_bio - state_init.abflux_state.nh3_bidi_emis_bio
        if (abflux_active and state_end.abflux_state is not None and state_init.abflux_state is not None)
        else None
    )

    aod_550_out: jax.Array | None = None
    aod_requested = phot_aero_optics_active if return_aod_550 is None else bool(return_aod_550)
    if aod_requested:
        if aod_sum_end is not None:
            aod_550_out = aod_sum_end / float(n_steps_int)
        else:
            if aero_map is None or optics_table is None or aero_aconc is None:
                raise ValueError(
                    "return_aod_550=True requires active aerosols (aero_map, aero_aconc) and optics_table."
                )
            zf_mid = (
                0.5 * (jnp.asarray(met_start.zf, dtype=jnp.float64) + jnp.asarray(met_end.zf, dtype=jnp.float64))
                if met_end is not None
                else jnp.asarray(met_start.zf, dtype=jnp.float64)
            )
            aod_550_out = compute_aero_optics_3d(
                aero_map.aero_table,
                optics_table,
                aero_aconc,
                zf_mid,
                minchk=aero_minchk,
                chunk_y=phot_chunk_y,
                checkpoint_chunks=phot_checkpoint_chunks,
            ).aod_550

    return HourlyStepOutput(
        state_end=state_end,
        aconc=aconc,
        nr_aconc=nr_aconc,
        aero_aconc=aero_aconc,
        ddep_hour=ddep_hour,
        nr_ddep_hour=nr_ddep_hour,
        aero_ddep_hour=aero_ddep_hour,
        wdep_hour=wdep_hour,
        nr_wdep_hour=nr_wdep_hour,
        aero_wdep_hour=aero_wdep_hour,
        hp_wdep_hour=hp_wdep_hour,
        nh3_bidi_emis_hour=nh3_bidi_emis_hour,
        nh3_bidi_emis_ag_hour=nh3_bidi_emis_ag_hour,
        nh3_bidi_emis_bio_hour=nh3_bidi_emis_bio_hour,
        ros3_diag=None if chem_solver == "ebi" else chem_diag_end,
        ebi_diag=chem_diag_end if chem_solver == "ebi" else None,
        sanity_diag=sanity_diag_end,
        aod_550=aod_550_out,
    )


# ---------------------------------------------------------------------------
# Host-offloaded multi-hour reverse adjoint & 2nd-order HVP helpers
# ---------------------------------------------------------------------------
def _float_vdot(a: Any, b: Any) -> jax.Array:
    """Inner product strictly over floating-point PyTree leaves (promoted to Tier-3 ``float64``)."""
    terms = [
        jnp.sum(jnp.asarray(x, dtype=jnp.float64) * jnp.asarray(y, dtype=jnp.float64))
        for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))
        if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating)
    ]
    if not terms:
        return jnp.asarray(0.0, dtype=jnp.float64)
    return sum(terms[1:], terms[0])


def _replace_float0_with_zeros(ref_tree: Any, grad_tree: Any) -> Any:
    """Replace `jax.dtypes.float0` leaves in a gradient/tangent PyTree with typed zeros."""
    def _leaf(ref, g):
        ref_arr = jnp.asarray(ref)
        if getattr(g, "dtype", None) == jax.dtypes.float0:
            return jnp.zeros(ref_arr.shape, dtype=ref_arr.dtype)
        return jnp.asarray(g, dtype=ref_arr.dtype)

    return jax.tree_util.tree_map(_leaf, ref_tree, grad_tree)


def _sanitize_tangent_tree(primal_tree: Any, tangent_tree: Any) -> Any:
    """Convert a tangent PyTree so non-floating leaves carry `jax.dtypes.float0` for `jvp`."""
    def _leaf(p, t):
        p_arr = jnp.asarray(p)
        if jnp.issubdtype(p_arr.dtype, jnp.floating):
            return jnp.asarray(t, dtype=p_arr.dtype)
        return np.zeros(p_arr.shape, dtype=jax.dtypes.float0)

    return jax.tree_util.tree_map(_leaf, primal_tree, tangent_tree)


def _zeros_like_tree(tree: Any) -> Any:
    """Return a PyTree of typed zeros matching `tree`."""
    return jax.tree_util.tree_map(lambda x: jnp.zeros_like(jnp.asarray(x)), tree)


def _to_host_tree(tree: Any) -> Any:
    """Move all array leaves of a PyTree to host CPU NumPy arrays."""
    def _leaf(x):
        if getattr(x, "dtype", None) == jax.dtypes.float0:
            return np.zeros(x.shape, dtype=jax.dtypes.float0)
        return np.asarray(jax.device_get(x))

    return jax.tree_util.tree_map(_leaf, tree)


def _from_host_tree(tree: Any) -> Any:
    """Move host NumPy PyTree leaves back onto the active JAX device."""
    def _leaf(x):
        if getattr(x, "dtype", None) == jax.dtypes.float0:
            return np.zeros(x.shape, dtype=jax.dtypes.float0)
        return jnp.asarray(x)

    return jax.tree_util.tree_map(_leaf, tree)


def _fetch_hour_item(source: Sequence[Any] | Callable[[int], Any], hour_idx: int) -> Any:
    return source(hour_idx) if callable(source) else source[hour_idx]


def _tree_has_cloud_met(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is or contains a :class:`Met3D` with ``cloud_met is not None``."""
    if isinstance(obj, Met3D):
        return obj.cloud_met is not None
    if isinstance(obj, (tuple, list)):
        return any(_tree_has_cloud_met(x) for x in obj)
    if isinstance(obj, dict):
        return any(_tree_has_cloud_met(v) for v in obj.values())
    return False


# ---------------------------------------------------------------------------
# Unified atomic disk checkpoint helpers (float64 State3D & generic PyTrees)
# ---------------------------------------------------------------------------
def _atomic_save_npz(path: str | Path, **arrays: np.ndarray) -> Path:
    """Atomically write an uncompressed ``.npz`` archive via temp file + ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            np.savez(tf, **arrays)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def _atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write a JSON metadata mapping via temp file + ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)
            json.dump(dict(payload), tf, indent=2, sort_keys=True)
            tf.write("\n")
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def _as_host_f64(x: Any) -> np.ndarray:
    """Convert a JAX/NumPy leaf (or ``float0``) to a host ``float64`` NumPy array."""
    if getattr(x, "dtype", None) == jax.dtypes.float0:
        return np.zeros(x.shape, dtype=np.float64)
    return np.asarray(jax.device_get(x), dtype=np.float64)


def _as_host_float(x: Any) -> np.ndarray:
    """Convert a JAX/NumPy leaf to host NumPy preserving ``float32`` vs ``float64``."""
    if getattr(x, "dtype", None) == jax.dtypes.float0:
        return np.zeros(x.shape, dtype=np.float64)
    arr = np.asarray(jax.device_get(x))
    if arr.dtype == np.float32:
        return arr
    return np.asarray(arr, dtype=np.float64)


def _as_host_bool(x: Any) -> np.ndarray:
    """Convert a JAX/NumPy leaf (or ``float0``) to a host ``bool_`` NumPy array."""
    if getattr(x, "dtype", None) == jax.dtypes.float0:
        return np.zeros(x.shape, dtype=np.bool_)
    return np.asarray(jax.device_get(x), dtype=np.bool_)


def _save_state3d_npz_atomic(
    path: str | Path,
    state: State3D,
    *,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a :class:`State3D` to ``.npz`` (preserving Tier-1 ``float32``/``float64`` and Tier-3 ``float64``)."""
    payload: dict[str, np.ndarray] = {
        "conc": _as_host_float(state.conc),
        "ddep": _as_host_f64(state.ddep),
        "xy_first": _as_host_bool(state.xy_first),
    }
    if state.aero is not None:
        payload["aero_mass"] = _as_host_float(state.aero.mass)
        payload["aero_num"] = _as_host_float(state.aero.num)
        payload["aero_srf"] = _as_host_float(state.aero.srf)
    if state.nr_conc is not None:
        payload["nr_conc"] = _as_host_float(state.nr_conc)
    if state.aero_ddep is not None:
        payload["aero_ddep_mass"] = _as_host_f64(state.aero_ddep.mass)
        payload["aero_ddep_num"] = _as_host_f64(state.aero_ddep.num)
        payload["aero_ddep_srf"] = _as_host_f64(state.aero_ddep.srf)
    if state.nr_ddep is not None:
        payload["nr_ddep"] = _as_host_f64(state.nr_ddep)
    if state.wdep is not None:
        payload["wdep"] = _as_host_f64(state.wdep)
    if state.nr_wdep is not None:
        payload["nr_wdep"] = _as_host_f64(state.nr_wdep)
    if state.aero_wdep is not None:
        payload["aero_wdep_mass"] = _as_host_f64(state.aero_wdep.mass)
        payload["aero_wdep_num"] = _as_host_f64(state.aero_wdep.num)
        payload["aero_wdep_srf"] = _as_host_f64(state.aero_wdep.srf)
    if state.hp_wdep is not None:
        payload["hp_wdep"] = _as_host_f64(state.hp_wdep)
    if state.abflux_state is not None:
        payload["abflux_gamma1"] = _as_host_f64(state.abflux_state.gamma1)
        payload["abflux_gamma2"] = _as_host_f64(state.abflux_state.gamma2)
        payload["abflux_nh3_bidi_emis"] = _as_host_f64(state.abflux_state.nh3_bidi_emis)
        payload["abflux_nh3_bidi_emis_ag"] = _as_host_f64(state.abflux_state.nh3_bidi_emis_ag)
        payload["abflux_nh3_bidi_emis_bio"] = _as_host_f64(state.abflux_state.nh3_bidi_emis_bio)
    if extra:
        for k, v in extra.items():
            payload[k] = _as_host_f64(v)
    return _atomic_save_npz(path, **payload)


def _load_state3d_with_extras_npz(
    path: str | Path,
    *,
    to_device: bool = True,
    extra_keys: Sequence[str] = (),
) -> tuple[State3D, dict[str, np.ndarray]]:
    """Load a :class:`State3D` (preserving saved Tier-1 ``float32``/``float64`` and Tier-3 ``float64``) and extras from ``.npz``."""
    conv_f64 = (lambda a: jnp.asarray(a, dtype=jnp.float64)) if to_device else (lambda a: np.asarray(a, dtype=np.float64))
    conv_t1 = (
        (lambda a: jnp.asarray(a, dtype=jnp.float32 if np.asarray(a).dtype == np.float32 else jnp.float64))
        if to_device
        else (lambda a: np.asarray(a, dtype=np.float32 if np.asarray(a).dtype == np.float32 else np.float64))
    )
    conv_bool = (lambda a: jnp.asarray(a, dtype=jnp.bool_)) if to_device else (lambda a: np.asarray(a, dtype=np.bool_))

    with np.load(Path(path)) as data:
        aero = (
            AeroState(
                mass=conv_t1(data["aero_mass"]),
                num=conv_t1(data["aero_num"]),
                srf=conv_t1(data["aero_srf"]),
            )
            if "aero_mass" in data
            else None
        )
        aero_ddep = (
            AeroState(
                mass=conv_f64(data["aero_ddep_mass"]),
                num=conv_f64(data["aero_ddep_num"]),
                srf=conv_f64(data["aero_ddep_srf"]),
            )
            if "aero_ddep_mass" in data
            else None
        )
        aero_wdep = (
            AeroState(
                mass=conv_f64(data["aero_wdep_mass"]),
                num=conv_f64(data["aero_wdep_num"]),
                srf=conv_f64(data["aero_wdep_srf"]),
            )
            if "aero_wdep_mass" in data
            else None
        )
        abflux_state = (
            AbfluxState(
                gamma1=conv_f64(data["abflux_gamma1"]),
                gamma2=conv_f64(data["abflux_gamma2"]),
                nh3_bidi_emis=conv_f64(data["abflux_nh3_bidi_emis"]),
                nh3_bidi_emis_ag=conv_f64(data["abflux_nh3_bidi_emis_ag"]),
                nh3_bidi_emis_bio=conv_f64(data["abflux_nh3_bidi_emis_bio"]),
            )
            if "abflux_gamma1" in data
            else None
        )
        state = State3D(
            conc=conv_t1(data["conc"]),
            ddep=conv_f64(data["ddep"]),
            xy_first=conv_bool(data["xy_first"]),
            aero=aero,
            nr_conc=conv_t1(data["nr_conc"]) if "nr_conc" in data else None,
            aero_ddep=aero_ddep,
            nr_ddep=conv_f64(data["nr_ddep"]) if "nr_ddep" in data else None,
            wdep=conv_f64(data["wdep"]) if "wdep" in data else None,
            nr_wdep=conv_f64(data["nr_wdep"]) if "nr_wdep" in data else None,
            aero_wdep=aero_wdep,
            hp_wdep=conv_f64(data["hp_wdep"]) if "hp_wdep" in data else None,
            abflux_state=abflux_state,
        )
        extras = {
            k: np.asarray(data[k], dtype=np.float64)
            for k in extra_keys
            if k in data
        }
    return state, extras


def _load_state3d_npz(path: str | Path, *, to_device: bool = True) -> State3D:
    """Load a full ``float64`` :class:`State3D` (preserving all optional leaves) from ``.npz``."""
    state, _ = _load_state3d_with_extras_npz(path, to_device=to_device)
    return state


def _save_pytree_npz_atomic(
    path: str | Path,
    tree: Any,
    *,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a JAX/NumPy array or PyTree of arrays to ``.npz``."""
    leaves = jax.tree_util.tree_leaves(tree)
    payload: dict[str, np.ndarray] = {
        "n_leaves": np.asarray(len(leaves), dtype=np.int64),
    }
    for i, leaf in enumerate(leaves):
        if getattr(leaf, "dtype", None) == jax.dtypes.float0:
            arr = np.zeros(leaf.shape, dtype=np.bool_)
        else:
            arr = np.asarray(jax.device_get(leaf))
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.asarray(arr, dtype=np.float64)
        payload[f"leaf_{i:04d}"] = arr
    if extra:
        for k, v in extra.items():
            payload[k] = _as_host_f64(v)
    return _atomic_save_npz(path, **payload)


def _load_pytree_with_extras_npz(
    path: str | Path,
    template_tree: Any,
    *,
    to_device: bool = False,
    extra_keys: Sequence[str] = (),
) -> tuple[Any, dict[str, np.ndarray]]:
    """Load a PyTree saved by :func:`_save_pytree_npz_atomic` matching ``template_tree``."""
    ref_leaves, treedef = jax.tree_util.tree_flatten(template_tree)
    with np.load(Path(path)) as data:
        n_leaves = int(data["n_leaves"])
        if n_leaves != len(ref_leaves):
            raise ValueError(
                f"Checkpoint PyTree leaf count mismatch in {path}: "
                f"saved {n_leaves} != expected {len(ref_leaves)}."
            )
        loaded_leaves = []
        for i in range(n_leaves):
            arr = np.asarray(data[f"leaf_{i:04d}"])
            loaded_leaves.append(jnp.asarray(arr) if to_device else arr)
        extras = {
            k: np.asarray(data[k], dtype=np.float64)
            for k in extra_keys
            if k in data
        }
    return jax.tree_util.tree_unflatten(treedef, loaded_leaves), extras


def _validate_checkpoint_meta(
    meta_path: Path,
    expected_meta: Mapping[str, Any] | None,
    *,
    n_hours: int,
    allow_mismatch: bool = False,
    label: str = "checkpoint",
    ignore_keys: Sequence[str] = (),
    require_all_expected: bool = False,
    require_meta_file: bool = False,
) -> None:
    """Validate ``checkpoint_meta.json`` against ``expected_meta`` and ``n_hours``."""
    if not meta_path.is_file():
        if require_meta_file:
            msg = (
                f"Missing checkpoint metadata file {meta_path} ({label}); "
                "cannot verify checkpoint compatibility."
            )
            if allow_mismatch:
                warnings.warn(msg, UserWarning, stacklevel=3)
            else:
                raise ValueError(msg)
        return
    existing = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(existing, dict):
        raise ValueError(f"Invalid checkpoint metadata format in {meta_path}: expected JSON object.")

    if existing.get("aborted", False):
        reason = existing.get("abort_reason", "unspecified")
        raise ValueError(
            f"Refusing to resume or reuse aborted checkpoint directory in {meta_path} ({label}): "
            f"aborted=True (reason={reason!r}). Start a fresh run without --resume/--reuse-forward-dir."
        )

    mismatches: list[str] = []
    if "n_hours" in existing and int(existing["n_hours"]) != int(n_hours):
        mismatches.append(f"n_hours: checkpoint={existing['n_hours']!r} != current={n_hours!r}")

    ignored = set(ignore_keys)
    if expected_meta:
        for key, cur_val in expected_meta.items():
            if key == "n_hours" or key in ignored:
                continue
            if key not in existing:
                if require_all_expected:
                    mismatches.append(f"{key}: missing in checkpoint (current={cur_val!r})")
            elif existing[key] != cur_val:
                mismatches.append(f"{key}: checkpoint={existing[key]!r} != current={cur_val!r}")

    if mismatches:
        msg = (
            f"Checkpoint metadata mismatch in {meta_path} ({label}): "
            + "; ".join(mismatches)
        )
        if allow_mismatch:
            warnings.warn(msg, UserWarning, stacklevel=3)
        else:
            raise ValueError(msg)


def _checkpoint_file_patterns(*, include_forward: bool) -> list[str]:
    """Glob patterns for hourly forward/reverse checkpoint ``.npz`` artifacts."""
    patterns = [
        "rev_state_bar_h*.npz",
        "rev_state_bar_dot_h*.npz",
        "rev_grad_h*.npz",
        "rev_hvp_h*.npz",
    ]
    if include_forward:
        patterns.extend(["fwd_state_h*.npz", "fwd_state_dot_h*.npz", "fwd_ros3_diag_h*.npz"])
    return patterns


def _save_ros3_diag_npz_atomic(path: str | Path, diag: ROS3StepDiagnostics) -> Path:
    """Atomically save a :class:`ROS3StepDiagnostics` sidecar to ``.npz``."""
    return _atomic_save_npz(
        path,
        unfinished_cells=np.asarray(int(diag.unfinished_cells), dtype=np.int32),
        max_shortfall_s=np.asarray(float(diag.max_shortfall_s), dtype=np.float64),
        max_steps_used=np.asarray(int(diag.max_steps_used), dtype=np.int32),
        clamped_mass_by_species=np.asarray(
            jax.device_get(diag.clamped_mass_by_species), dtype=np.float64
        ),
    )


def _load_ros3_diag_npz(path: str | Path) -> ROS3StepDiagnostics | None:
    """Load a :class:`ROS3StepDiagnostics` sidecar if present, else return ``None``."""
    p = Path(path)
    if not p.is_file():
        return None
    with np.load(p) as data:
        return ROS3StepDiagnostics(
            unfinished_cells=np.asarray(int(data["unfinished_cells"]), dtype=np.int32),
            max_shortfall_s=np.asarray(float(data["max_shortfall_s"]), dtype=np.float64),
            max_steps_used=np.asarray(int(data["max_steps_used"]), dtype=np.int32),
            clamped_mass_by_species=np.asarray(data["clamped_mass_by_species"], dtype=np.float64),
        )


def _mark_checkpoint_aborted(ckpt_dir: Path | None, *, reason: str) -> None:
    """Mark ``checkpoint_meta.json`` in ``ckpt_dir`` as aborted so resume/reuse rejects it."""
    if ckpt_dir is None:
        return
    meta_file = ckpt_dir / "checkpoint_meta.json"
    payload: dict[str, Any] = {}
    if meta_file.is_file():
        try:
            existing = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                payload.update(existing)
        except Exception:
            pass
    payload["aborted"] = True
    payload["abort_reason"] = str(reason)
    _atomic_write_json(meta_file, payload)


def _has_existing_checkpoint_files(
    ckpt_dir: Path,
    *,
    include_forward: bool,
) -> bool:
    """Return True if ``ckpt_dir`` contains any existing checkpoint ``.npz`` files."""
    return any(
        any(ckpt_dir.glob(pat))
        for pat in _checkpoint_file_patterns(include_forward=include_forward)
    )


def _cleanup_stale_checkpoint_files(
    ckpt_dir: Path,
    *,
    include_forward: bool,
) -> None:
    """Remove stale checkpoint ``.npz`` files before starting a fresh (non-resumed) run."""
    for pat in _checkpoint_file_patterns(include_forward=include_forward):
        for p in ckpt_dir.glob(pat):
            try:
                p.unlink()
            except OSError:
                pass


def _device_memory_stats_bytes() -> tuple[int | None, int | None]:
    """Return ``(bytes_in_use, peak_bytes_in_use)`` for the active JAX device, or ``(None, None)``."""
    try:
        dev = jax.devices()[0]
        if dev.platform == "cpu":
            return None, None
        stats = dev.memory_stats()
        if not stats:
            return None, None
        cur = stats.get("bytes_in_use")
        peak = stats.get("peak_bytes_in_use")
        return (int(cur) if cur is not None else None), (int(peak) if peak is not None else None)
    except Exception:
        return None, None


def _format_reverse_hour_telemetry(mode: str, hour: int, wall_s: float) -> str:
    cur_bytes, peak_bytes = _device_memory_stats_bytes()
    if peak_bytes is not None:
        mem_str = f" | peak_bytes_in_use={peak_bytes:,} ({peak_bytes / 1.0e9:.2f} GB)"
        if cur_bytes is not None:
            mem_str += f" | bytes_in_use={cur_bytes:,} ({cur_bytes / 1.0e9:.2f} GB)"
    else:
        mem_str = " | peak_bytes_in_use=N/A (cpu)"
    return f"[{mode} rev hour {hour:04d}] wall={wall_s:7.2f}s{mem_str}"


def _tree_add_float(a: Any, b: Any) -> Any:
    """Elementwise sum over floating leaves of two matching PyTrees (preserves non-float leaves)."""
    if a is None:
        return b
    if b is None:
        return a

    def _leaf(x, y):
        x_arr = jnp.asarray(x)
        if jnp.issubdtype(x_arr.dtype, jnp.floating):
            return x_arr + jnp.asarray(y, dtype=x_arr.dtype)
        return x_arr

    return jax.tree_util.tree_map(_leaf, a, b)


def _add_sum_cotangents(
    bar_st: State3D,
    bar_conc_sum: jax.Array | None,
    bar_nr_sum: jax.Array | None,
    bar_aero_sum: AeroState | None,
) -> State3D:
    return replace(
        bar_st,
        conc=(bar_st.conc + bar_conc_sum) if bar_conc_sum is not None else bar_st.conc,
        nr_conc=(
            (bar_st.nr_conc + bar_nr_sum)
            if (bar_st.nr_conc is not None and bar_nr_sum is not None)
            else bar_st.nr_conc
        ),
        aero=(
            jax.tree_util.tree_map(lambda a, b: a + b, bar_st.aero, bar_aero_sum)
            if (bar_st.aero is not None and bar_aero_sum is not None)
            else bar_st.aero
        ),
    )


def _accum_step_outputs(
    c_sum: jax.Array,
    nr_sum: jax.Array | None,
    a_sum: AeroState | None,
    r_diag: ROS3StepDiagnostics | EBIStepDiagnostics | None,
    s_diag: SanityDiagnostics | None,
    aod_sum: jax.Array | None,
    step_out: _HourSingleStepPayload,
    *,
    chem_solver: ChemSolver | None,
):
    st_next = step_out.state_next
    c_sum_n = c_sum + st_next.conc
    nr_sum_n = (
        nr_sum + st_next.nr_conc
        if (nr_sum is not None and st_next.nr_conc is not None)
        else None
    )
    a_sum_n = (
        jax.tree_util.tree_map(lambda acc, val: acc + val, a_sum, st_next.aero)
        if (a_sum is not None and st_next.aero is not None)
        else None
    )
    aod_sum_n = (
        aod_sum + step_out.step_aod
        if (aod_sum is not None and step_out.step_aod is not None)
        else None
    )
    merge_step_diag = (
        _merge_ebi_step_diagnostics if chem_solver == "ebi" else _merge_ros3_step_diagnostics
    )
    if r_diag is not None and step_out.step_diag is not None:
        r_diag_n = merge_step_diag(r_diag, step_out.step_diag)
    else:
        r_diag_n = r_diag
    if s_diag is not None and step_out.step_sanity is not None:
        s_diag_n = merge_sanity_diagnostics(
            s_diag,
            step_out.step_sanity,
            ebi_nbkups_a=(
                r_diag.max_nbkups
                if (chem_solver == "ebi" and isinstance(r_diag, EBIStepDiagnostics))
                else None
            ),
            ebi_nbkups_b=(
                step_out.step_diag.max_nbkups
                if (chem_solver == "ebi" and isinstance(step_out.step_diag, EBIStepDiagnostics))
                else None
            ),
        )
    else:
        s_diag_n = s_diag
    return c_sum_n, nr_sum_n, a_sum_n, r_diag_n, s_diag_n, aod_sum_n


def _build_offload_adjoint_execs(
    call_hour: Callable[[State3D, Any, Any], Any],
    hour_loss_fn: Callable[[HourlyStepOutput, Any], jax.Array] | None,
    *,
    jit_hour: bool,
) -> tuple[Callable[..., Any], Callable[..., Any], dict[str, Any], dict[str, Any]]:
    """Build step-offloaded forward and reverse hour executors for :func:`run_hourly_adjoint`."""
    step_meta: dict[str, Any] = {
        "n_steps": None,
        "chem_solver": None,
        "checked_bwd_step_mem": False,
    }

    def _call_init(s_in: State3D, u_in: Any, static_in: Any) -> _HourInitPayload:
        ctx = _Run3DHourContext(mode="init")
        with _run_3d_hour_context(ctx):
            res = call_hour(s_in, u_in, static_in)
        if ctx.seen_calls != 1 or not isinstance(res, _HourInitPayload):
            raise ValueError(
                "offload_steps=True requires hour_step_fn to invoke run_3d_hour once and "
                "return its HourlyStepOutput directly."
            )
        step_meta["n_steps"] = ctx.n_steps
        step_meta["chem_solver"] = ctx.chem_solver
        return res

    def _call_step(
        st_cur: State3D, u_in: Any, static_in: Any, k_idx: jax.Array
    ) -> _HourSingleStepPayload:
        ctx = _Run3DHourContext(mode="step", step_index=k_idx, expected_state_in=st_cur)
        with _run_3d_hour_context(ctx):
            res = call_hour(st_cur, u_in, static_in)
        if ctx.seen_calls != 1 or not isinstance(res, _HourSingleStepPayload):
            raise ValueError(
                "offload_steps=True requires hour_step_fn to invoke run_3d_hour once and "
                "return its HourlyStepOutput directly."
            )
        return res

    def _call_finalize(
        state_init: State3D,
        state_end: State3D,
        conc_sum: jax.Array,
        nr_sum: jax.Array | None,
        aero_sum: AeroState | None,
        chem_diag: ROS3StepDiagnostics | EBIStepDiagnostics | None,
        sanity_diag: SanityDiagnostics | None,
        aod_sum: jax.Array | None,
        u_in: Any,
        static_in: Any,
    ) -> HourlyStepOutput:
        ctx = _Run3DHourContext(
            mode="finalize",
            fin_state_init=state_init,
            fin_state_end=state_end,
            fin_conc_sum=conc_sum,
            fin_nr_sum=nr_sum,
            fin_aero_sum=aero_sum,
            fin_chem_diag=chem_diag,
            fin_sanity_diag=sanity_diag,
            fin_aod_sum=aod_sum,
        )
        with _run_3d_hour_context(ctx):
            res = call_hour(state_init, u_in, static_in)
        if ctx.seen_calls != 1 or not isinstance(res, HourlyStepOutput):
            raise ValueError(
                "offload_steps=True requires hour_step_fn to invoke run_3d_hour once and "
                "return its HourlyStepOutput directly."
            )
        return res

    def _accum_step(c_sum, nr_sum, a_sum, r_diag, s_diag, aod_sum, step_out):
        return _accum_step_outputs(
            c_sum,
            nr_sum,
            a_sum,
            r_diag,
            s_diag,
            aod_sum,
            step_out,
            chem_solver=step_meta["chem_solver"],
        )

    def _fin_hour(
        state_init, state_end, c_sum, nr_sum, a_sum, r_diag, s_diag, aod_sum, u_in, static_in, aux_in
    ) -> tuple[HourlyStepOutput, jax.Array]:
        out = _call_finalize(
            state_init, state_end, c_sum, nr_sum, a_sum, r_diag, s_diag, aod_sum, u_in, static_in
        )
        lh = (
            jnp.asarray(hour_loss_fn(out, aux_in), dtype=jnp.float64)
            if hour_loss_fn is not None
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        return out, lh

    def _bwd_fin(
        state_init,
        state_end,
        c_sum,
        nr_sum,
        a_sum,
        r_diag,
        s_diag,
        aod_sum,
        u_in,
        static_in,
        aux_in,
        sb_out,
    ):
        def _aug(si, se, cs, nrs, as_, aods, u_a):
            out = _call_finalize(si, se, cs, nrs, as_, r_diag, s_diag, aods, u_a, static_in)
            lh = (
                jnp.asarray(hour_loss_fn(out, aux_in), dtype=jnp.float64)
                if hour_loss_fn is not None
                else jnp.asarray(0.0, dtype=jnp.float64)
            )
            return lh + _float_vdot(out.state_end, sb_out), lh

        (_, lh_val), (g_si, g_se, g_cs, g_nrs, g_as, g_aods, g_u) = jax.value_and_grad(
            _aug, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True, allow_int=True
        )(state_init, state_end, c_sum, nr_sum, a_sum, aod_sum, u_in)
        return (
            lh_val,
            _replace_float0_with_zeros(state_init, g_si),
            _replace_float0_with_zeros(state_end, g_se),
            _replace_float0_with_zeros(c_sum, g_cs),
            _replace_float0_with_zeros(nr_sum, g_nrs),
            _replace_float0_with_zeros(a_sum, g_as),
            _replace_float0_with_zeros(aod_sum, g_aods),
            _replace_float0_with_zeros(u_in, g_u),
        )

    def _bwd_step(st_k, u_in, static_in, k_idx, bar_st_eff, bar_aod_sum):
        def _step_aug(st_a, u_a):
            step_out = _call_step(st_a, u_a, static_in, k_idx)
            val = _float_vdot(step_out.state_next, bar_st_eff)
            if bar_aod_sum is not None and step_out.step_aod is not None:
                val = val + _float_vdot(step_out.step_aod, bar_aod_sum)
            return val, step_out.step_diag

        (_, step_diag), (st_bar, u_bar) = jax.value_and_grad(
            _step_aug, argnums=(0, 1), has_aux=True, allow_int=True
        )(st_k, u_in)
        return (
            _replace_float0_with_zeros(st_k, st_bar),
            _replace_float0_with_zeros(u_in, u_bar),
            step_diag,
        )

    def _bwd_init(s_in, u_in, static_in, bar_init_total):
        def _init_aug(s_a, u_a):
            payload = _call_init(s_a, u_a, static_in)
            return _float_vdot(payload.state_init, bar_init_total)

        s_bar, u_bar = jax.grad(_init_aug, argnums=(0, 1), allow_int=True)(s_in, u_in)
        return _replace_float0_with_zeros(s_in, s_bar), _replace_float0_with_zeros(u_in, u_bar)

    wrap = jax.jit if jit_hour else (lambda f: f)
    init_exec = wrap(_call_init)
    fwd_step_exec = wrap(_call_step)
    accum_step_exec = wrap(_accum_step)
    fin_exec = wrap(_fin_hour)
    bwd_fin_exec = wrap(_bwd_fin)
    bwd_step_exec = wrap(_bwd_step)
    bwd_init_exec = wrap(_bwd_init)
    add_sum_bars_exec = wrap(_add_sum_cotangents)
    tree_add_u_exec = wrap(_tree_add_float)
    tree_add_state_exec = wrap(_tree_add_float)

    step_kernels: dict[str, Any] = {
        "init_exec": init_exec,
        "fwd_step_exec": fwd_step_exec,
        "accum_step_exec": accum_step_exec,
        "fin_exec": fin_exec,
        "bwd_fin_exec": bwd_fin_exec,
        "bwd_step_exec": bwd_step_exec,
        "bwd_init_exec": bwd_init_exec,
        "add_sum_bars_exec": add_sum_bars_exec,
        "tree_add_exec": tree_add_u_exec,
        "tree_add_state_exec": tree_add_state_exec,
    }

    def _fwd_hour_offload(
        s_in: State3D, u_in: Any, static_in: Any, aux_in: Any
    ) -> tuple[HourlyStepOutput, jax.Array]:
        init_out = init_exec(s_in, u_in, static_in)
        n_steps = int(step_meta["n_steps"])
        st_cur = init_out.state_init
        c_sum = init_out.conc_sum0
        nr_sum = init_out.nr_sum0
        a_sum = init_out.aero_sum0
        r_diag = init_out.chem_diag0
        s_diag = init_out.sanity_diag0
        aod_sum = init_out.aod_sum0
        for k in range(n_steps):
            step_out = fwd_step_exec(st_cur, u_in, static_in, jnp.asarray(k, dtype=jnp.int32))
            c_sum, nr_sum, a_sum, r_diag, s_diag, aod_sum = accum_step_exec(
                c_sum, nr_sum, a_sum, r_diag, s_diag, aod_sum, step_out
            )
            st_cur = step_out.state_next
        return fin_exec(
            init_out.state_init,
            st_cur,
            c_sum,
            nr_sum,
            a_sum,
            r_diag,
            s_diag,
            aod_sum,
            u_in,
            static_in,
            aux_in,
        )

    def _bwd_hour_offload(
        s_in: State3D, u_in: Any, static_in: Any, aux_in: Any, sb_out: State3D
    ) -> tuple[State3D, Any, jax.Array, ROS3StepDiagnostics | None]:
        init_out = init_exec(s_in, u_in, static_in)
        n_steps = int(step_meta["n_steps"])
        st_cur = init_out.state_init
        c_sum = init_out.conc_sum0
        nr_sum = init_out.nr_sum0
        a_sum = init_out.aero_sum0
        r_diag = init_out.chem_diag0
        s_diag = init_out.sanity_diag0
        aod_sum = init_out.aod_sum0
        step_states_host: list[Any] = []
        for k in range(n_steps):
            step_states_host.append(_to_host_tree(st_cur))
            step_out = fwd_step_exec(st_cur, u_in, static_in, jnp.asarray(k, dtype=jnp.int32))
            c_sum, nr_sum, a_sum, r_diag, s_diag, aod_sum = accum_step_exec(
                c_sum, nr_sum, a_sum, r_diag, s_diag, aod_sum, step_out
            )
            st_cur = step_out.state_next

        (
            lh_val,
            bar_init_dir,
            bar_st,
            bar_c_sum,
            bar_nr_sum,
            bar_a_sum,
            bar_aod_sum,
            u_bar_acc,
        ) = bwd_fin_exec(
            init_out.state_init,
            st_cur,
            c_sum,
            nr_sum,
            a_sum,
            r_diag,
            s_diag,
            aod_sum,
            u_in,
            static_in,
            aux_in,
            sb_out,
        )
        # Stage static finalize cotangents in system RAM and release forward accumulators before step reversal
        bar_init_dir_host = _to_host_tree(bar_init_dir)
        bar_c_sum_host = _to_host_tree(bar_c_sum)
        bar_nr_sum_host = _to_host_tree(bar_nr_sum)
        bar_a_sum_host = _to_host_tree(bar_a_sum)
        bar_aod_sum_host = _to_host_tree(bar_aod_sum)
        del (
            init_out,
            st_cur,
            c_sum,
            nr_sum,
            a_sum,
            r_diag,
            s_diag,
            aod_sum,
            bar_init_dir,
            bar_c_sum,
            bar_nr_sum,
            bar_a_sum,
            bar_aod_sum,
        )
        if jit_hour and not step_meta.get("checked_bwd_step_mem", False):
            gc.collect()

        bwd_step_diags: list[Any] = [None] * n_steps
        for k in range(n_steps - 1, -1, -1):
            st_k = _from_host_tree(step_states_host[k])
            step_states_host[k] = None
            bar_st_eff = add_sum_bars_exec(
                bar_st,
                _from_host_tree(bar_c_sum_host),
                _from_host_tree(bar_nr_sum_host),
                _from_host_tree(bar_a_sum_host),
            )
            bar_aod_dev = _from_host_tree(bar_aod_sum_host) if bar_aod_sum_host is not None else None
            k_idx = jnp.asarray(k, dtype=jnp.int32)
            if jit_hour:
                compiled_bwd_step = step_kernels.get("compiled_bwd_step")
                if compiled_bwd_step is None:
                    compiled_bwd_step = bwd_step_exec.lower(
                        st_k,
                        u_in,
                        static_in,
                        k_idx,
                        bar_st_eff,
                        bar_aod_dev,
                    ).compile()
                    _check_compiled_reverse_memory(compiled_bwd_step, mode="adjoint", unit="step")
                    step_kernels["compiled_bwd_step"] = compiled_bwd_step
                    step_meta["checked_bwd_step_mem"] = True
                elif not step_meta.get("checked_bwd_step_mem", False):
                    _check_compiled_reverse_memory(compiled_bwd_step, mode="adjoint", unit="step")
                    step_meta["checked_bwd_step_mem"] = True
                bar_st_prev, u_bar_k, bwd_diag_k = compiled_bwd_step(
                    st_k,
                    u_in,
                    static_in,
                    k_idx,
                    bar_st_eff,
                    bar_aod_dev,
                )
            else:
                bar_st_prev, u_bar_k, bwd_diag_k = bwd_step_exec(
                    st_k,
                    u_in,
                    static_in,
                    k_idx,
                    bar_st_eff,
                    bar_aod_dev,
                )
            del st_k, bar_st_eff, bar_aod_dev
            bar_st = bar_st_prev
            u_bar_acc = tree_add_u_exec(u_bar_acc, u_bar_k)
            jax.block_until_ready((bar_st, u_bar_acc))
            bwd_step_diags[k] = bwd_diag_k

        bar_init_total = tree_add_state_exec(bar_st, _from_host_tree(bar_init_dir_host))
        s_bar, u_bar_init = bwd_init_exec(s_in, u_in, static_in, bar_init_total)
        u_bar_acc = tree_add_u_exec(u_bar_acc, u_bar_init)

        bwd_diag: ROS3StepDiagnostics | None = None
        for d_k in bwd_step_diags:
            if isinstance(d_k, ROS3StepDiagnostics):
                bwd_diag = _merge_opt_ros3_step_diagnostics(bwd_diag, d_k)
        return s_bar, u_bar_acc, lh_val, bwd_diag

    return _fwd_hour_offload, _bwd_hour_offload, step_kernels, step_meta


def _build_offload_hvp_execs(
    call_hour: Callable[[State3D, Any, Any], Any],
    hour_loss_fn: Callable[[HourlyStepOutput, Any], jax.Array] | None,
    *,
    jit_hour: bool,
) -> tuple[Callable[..., Any], Callable[..., Any], dict[str, Any], dict[str, Any]]:
    """Build step-offloaded forward-JVP and reverse-HVP hour executors for :func:`run_hourly_hvp`."""
    step_meta: dict[str, Any] = {
        "n_steps": None,
        "chem_solver": None,
        "checked_bwd_step_mem": False,
    }

    def _call_init(s_in: State3D, u_in: Any, static_in: Any) -> _HourInitPayload:
        ctx = _Run3DHourContext(mode="init")
        with _run_3d_hour_context(ctx):
            res = call_hour(s_in, u_in, static_in)
        if ctx.seen_calls != 1 or not isinstance(res, _HourInitPayload):
            raise ValueError(
                "offload_steps=True requires hour_step_fn to invoke run_3d_hour once and "
                "return its HourlyStepOutput directly."
            )
        step_meta["n_steps"] = ctx.n_steps
        step_meta["chem_solver"] = ctx.chem_solver
        return res

    def _call_step(
        st_cur: State3D, u_in: Any, static_in: Any, k_idx: jax.Array
    ) -> _HourSingleStepPayload:
        ctx = _Run3DHourContext(mode="step", step_index=k_idx, expected_state_in=st_cur)
        with _run_3d_hour_context(ctx):
            res = call_hour(st_cur, u_in, static_in)
        if ctx.seen_calls != 1 or not isinstance(res, _HourSingleStepPayload):
            raise ValueError(
                "offload_steps=True requires hour_step_fn to invoke run_3d_hour once and "
                "return its HourlyStepOutput directly."
            )
        return res

    def _call_finalize(
        state_init: State3D,
        state_end: State3D,
        conc_sum: jax.Array,
        nr_sum: jax.Array | None,
        aero_sum: AeroState | None,
        chem_diag: ROS3StepDiagnostics | EBIStepDiagnostics | None,
        sanity_diag: SanityDiagnostics | None,
        aod_sum: jax.Array | None,
        u_in: Any,
        static_in: Any,
    ) -> HourlyStepOutput:
        ctx = _Run3DHourContext(
            mode="finalize",
            fin_state_init=state_init,
            fin_state_end=state_end,
            fin_conc_sum=conc_sum,
            fin_nr_sum=nr_sum,
            fin_aero_sum=aero_sum,
            fin_chem_diag=chem_diag,
            fin_sanity_diag=sanity_diag,
            fin_aod_sum=aod_sum,
        )
        with _run_3d_hour_context(ctx):
            res = call_hour(state_init, u_in, static_in)
        if ctx.seen_calls != 1 or not isinstance(res, HourlyStepOutput):
            raise ValueError(
                "offload_steps=True requires hour_step_fn to invoke run_3d_hour once and "
                "return its HourlyStepOutput directly."
            )
        return res

    def _init_jvp(s_in, u_in, static_in, s_dot_in, u_dot_in):
        init_out, init_dot_raw = jax.jvp(
            lambda s, u: _call_init(s, u, static_in),
            (s_in, u_in),
            (_sanitize_tangent_tree(s_in, s_dot_in), _sanitize_tangent_tree(u_in, u_dot_in)),
        )
        return (
            init_out,
            _replace_float0_with_zeros(init_out.state_init, init_dot_raw.state_init),
            _replace_float0_with_zeros(init_out.conc_sum0, init_dot_raw.conc_sum0),
            _replace_float0_with_zeros(init_out.nr_sum0, init_dot_raw.nr_sum0),
            _replace_float0_with_zeros(init_out.aero_sum0, init_dot_raw.aero_sum0),
            _replace_float0_with_zeros(init_out.aod_sum0, init_dot_raw.aod_sum0),
        )

    def _fwd_step_jvp(st_cur, u_in, static_in, k_idx, st_dot_cur, u_dot_in):
        step_out, step_dot_raw = jax.jvp(
            lambda st, u: _call_step(st, u, static_in, k_idx),
            (st_cur, u_in),
            (_sanitize_tangent_tree(st_cur, st_dot_cur), _sanitize_tangent_tree(u_in, u_dot_in)),
        )
        return (
            step_out,
            _replace_float0_with_zeros(step_out.state_next, step_dot_raw.state_next),
            _replace_float0_with_zeros(step_out.step_aod, step_dot_raw.step_aod),
        )

    def _accum_step_jvp(
        c_sum,
        nr_sum,
        a_sum,
        r_diag,
        s_diag,
        aod_sum,
        c_sum_dot,
        nr_sum_dot,
        a_sum_dot,
        aod_sum_dot,
        step_out,
        st_next_dot,
        step_aod_dot,
    ):
        c_sum_n, nr_sum_n, a_sum_n, r_diag_n, s_diag_n, aod_sum_n = _accum_step_outputs(
            c_sum,
            nr_sum,
            a_sum,
            r_diag,
            s_diag,
            aod_sum,
            step_out,
            chem_solver=step_meta["chem_solver"],
        )
        c_sum_dot_n = c_sum_dot + st_next_dot.conc
        nr_sum_dot_n = (
            nr_sum_dot + st_next_dot.nr_conc
            if (nr_sum_dot is not None and st_next_dot.nr_conc is not None)
            else None
        )
        a_sum_dot_n = (
            jax.tree_util.tree_map(lambda acc, val: acc + val, a_sum_dot, st_next_dot.aero)
            if (a_sum_dot is not None and st_next_dot.aero is not None)
            else None
        )
        aod_sum_dot_n = (
            aod_sum_dot + step_aod_dot
            if (aod_sum_dot is not None and step_aod_dot is not None)
            else None
        )
        return (
            c_sum_n,
            nr_sum_n,
            a_sum_n,
            r_diag_n,
            s_diag_n,
            aod_sum_n,
            c_sum_dot_n,
            nr_sum_dot_n,
            a_sum_dot_n,
            aod_sum_dot_n,
        )

    def _fin_jvp(
        state_init,
        state_end,
        c_sum,
        nr_sum,
        a_sum,
        r_diag,
        s_diag,
        aod_sum,
        u_in,
        static_in,
        aux_in,
        state_init_dot,
        state_end_dot,
        c_sum_dot,
        nr_sum_dot,
        a_sum_dot,
        aod_sum_dot,
        u_dot_in,
    ):
        def _fin(si, se, cs, nrs, as_, aods, u_a):
            out = _call_finalize(si, se, cs, nrs, as_, r_diag, s_diag, aods, u_a, static_in)
            lh = (
                jnp.asarray(hour_loss_fn(out, aux_in), dtype=jnp.float64)
                if hour_loss_fn is not None
                else jnp.asarray(0.0, dtype=jnp.float64)
            )
            return out, lh

        primals = (state_init, state_end, c_sum, nr_sum, a_sum, aod_sum, u_in)
        raw_tangents = (
            state_init_dot,
            state_end_dot,
            c_sum_dot,
            nr_sum_dot,
            a_sum_dot,
            aod_sum_dot,
            u_dot_in,
        )
        (out_h, loss_h), (out_dot_h, loss_dot_h) = jax.jvp(
            _fin,
            primals,
            tuple(_sanitize_tangent_tree(p, t) for p, t in zip(primals, raw_tangents)),
        )
        s_next_dot = _replace_float0_with_zeros(out_h.state_end, out_dot_h.state_end)
        return out_h, loss_h, s_next_dot, loss_dot_h

    def _bwd_fin_hvp(
        state_init,
        state_end,
        c_sum,
        nr_sum,
        a_sum,
        r_diag,
        s_diag,
        aod_sum,
        u_in,
        static_in,
        aux_in,
        sb_out,
        state_init_dot,
        state_end_dot,
        c_sum_dot,
        nr_sum_dot,
        a_sum_dot,
        aod_sum_dot,
        u_dot_in,
        sb_dot_out,
    ):
        def _bwd_fin_primal(si_p, se_p, cs_p, nrs_p, as_p, aods_p, u_p, sb_p):
            def _aug(si, se, cs, nrs, as_, aods, u_a):
                out = _call_finalize(si, se, cs, nrs, as_, r_diag, s_diag, aods, u_a, static_in)
                lh = (
                    jnp.asarray(hour_loss_fn(out, aux_in), dtype=jnp.float64)
                    if hour_loss_fn is not None
                    else jnp.asarray(0.0, dtype=jnp.float64)
                )
                return lh + _float_vdot(out.state_end, sb_p), lh

            (_, lh_val), (g_si, g_se, g_cs, g_nrs, g_as, g_aods, g_u) = jax.value_and_grad(
                _aug, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True, allow_int=True
            )(si_p, se_p, cs_p, nrs_p, as_p, aods_p, u_p)
            return (
                lh_val,
                _replace_float0_with_zeros(si_p, g_si),
                _replace_float0_with_zeros(se_p, g_se),
                _replace_float0_with_zeros(cs_p, g_cs),
                _replace_float0_with_zeros(nrs_p, g_nrs),
                _replace_float0_with_zeros(as_p, g_as),
                _replace_float0_with_zeros(aods_p, g_aods),
                _replace_float0_with_zeros(u_p, g_u),
            )

        primals = (state_init, state_end, c_sum, nr_sum, a_sum, aod_sum, u_in, sb_out)
        raw_tangents = (
            state_init_dot,
            state_end_dot,
            c_sum_dot,
            nr_sum_dot,
            a_sum_dot,
            aod_sum_dot,
            u_dot_in,
            sb_dot_out,
        )
        p_out, t_out_raw = jax.jvp(
            _bwd_fin_primal,
            primals,
            tuple(_sanitize_tangent_tree(p, t) for p, t in zip(primals, raw_tangents)),
        )
        t_out = tuple(_replace_float0_with_zeros(p, t) for p, t in zip(p_out, t_out_raw))
        return p_out, t_out

    def _bwd_step_hvp(
        st_k,
        u_in,
        static_in,
        k_idx,
        bar_st_eff,
        bar_aod_sum,
        st_dot_k,
        u_dot_in,
        bar_st_eff_dot,
        bar_aod_sum_dot,
    ):
        def _bwd(st_p, u_p, b_st, b_aod):
            def _step_aug(st_a, u_a):
                step_out = _call_step(st_a, u_a, static_in, k_idx)
                val = _float_vdot(step_out.state_next, b_st)
                if b_aod is not None and step_out.step_aod is not None:
                    val = val + _float_vdot(step_out.step_aod, b_aod)
                return val, step_out.step_diag

            (_, step_diag), (st_bar, u_bar) = jax.value_and_grad(
                _step_aug, argnums=(0, 1), has_aux=True, allow_int=True
            )(st_p, u_p)
            return (
                _replace_float0_with_zeros(st_p, st_bar),
                _replace_float0_with_zeros(u_p, u_bar),
                step_diag,
            )

        (st_bar, u_bar, step_diag), (st_hvp_raw, u_hvp_raw, _) = jax.jvp(
            _bwd,
            (st_k, u_in, bar_st_eff, bar_aod_sum),
            (
                _sanitize_tangent_tree(st_k, st_dot_k),
                _sanitize_tangent_tree(u_in, u_dot_in),
                _sanitize_tangent_tree(bar_st_eff, bar_st_eff_dot),
                _sanitize_tangent_tree(bar_aod_sum, bar_aod_sum_dot),
            ),
        )
        return (
            st_bar,
            u_bar,
            _replace_float0_with_zeros(st_k, st_hvp_raw),
            _replace_float0_with_zeros(u_in, u_hvp_raw),
            step_diag,
        )

    def _bwd_init_hvp(
        s_in, u_in, static_in, bar_init_total, s_dot_in, u_dot_in, bar_init_total_dot
    ):
        def _bwd_init(s_p, u_p, b_init):
            def _init_aug(s_a, u_a):
                payload = _call_init(s_a, u_a, static_in)
                return _float_vdot(payload.state_init, b_init)

            s_bar, u_bar = jax.grad(_init_aug, argnums=(0, 1), allow_int=True)(s_p, u_p)
            return _replace_float0_with_zeros(s_p, s_bar), _replace_float0_with_zeros(u_p, u_bar)

        (s_bar, u_bar), (s_hvp_raw, u_hvp_raw) = jax.jvp(
            _bwd_init,
            (s_in, u_in, bar_init_total),
            (
                _sanitize_tangent_tree(s_in, s_dot_in),
                _sanitize_tangent_tree(u_in, u_dot_in),
                _sanitize_tangent_tree(bar_init_total, bar_init_total_dot),
            ),
        )
        return (
            s_bar,
            u_bar,
            _replace_float0_with_zeros(s_in, s_hvp_raw),
            _replace_float0_with_zeros(u_in, u_hvp_raw),
        )

    wrap = jax.jit if jit_hour else (lambda f: f)
    init_jvp_exec = wrap(_init_jvp)
    fwd_step_jvp_exec = wrap(_fwd_step_jvp)
    accum_step_jvp_exec = wrap(_accum_step_jvp)
    fin_jvp_exec = wrap(_fin_jvp)
    bwd_fin_hvp_exec = wrap(_bwd_fin_hvp)
    bwd_step_hvp_exec = wrap(_bwd_step_hvp)
    bwd_init_hvp_exec = wrap(_bwd_init_hvp)
    add_sum_bars_exec = wrap(_add_sum_cotangents)
    tree_add_u_exec = wrap(_tree_add_float)
    tree_add_state_exec = wrap(_tree_add_float)

    step_kernels: dict[str, Any] = {
        "init_jvp_exec": init_jvp_exec,
        "fwd_step_jvp_exec": fwd_step_jvp_exec,
        "accum_step_jvp_exec": accum_step_jvp_exec,
        "fin_jvp_exec": fin_jvp_exec,
        "bwd_fin_hvp_exec": bwd_fin_hvp_exec,
        "bwd_step_hvp_exec": bwd_step_hvp_exec,
        "bwd_init_hvp_exec": bwd_init_hvp_exec,
        "add_sum_bars_exec": add_sum_bars_exec,
        "tree_add_exec": tree_add_u_exec,
        "tree_add_state_exec": tree_add_state_exec,
    }

    def _fwd_hour_jvp_offload(
        s_in: State3D,
        u_in: Any,
        static_in: Any,
        aux_in: Any,
        s_dot_in: State3D,
        u_dot_in: Any,
    ):
        init_out, st_init_dot, c_sum_dot, nr_sum_dot, a_sum_dot, aod_sum_dot = init_jvp_exec(
            s_in, u_in, static_in, s_dot_in, u_dot_in
        )
        n_steps = int(step_meta["n_steps"])
        st_cur = init_out.state_init
        st_dot_cur = st_init_dot
        c_sum = init_out.conc_sum0
        nr_sum = init_out.nr_sum0
        a_sum = init_out.aero_sum0
        r_diag = init_out.chem_diag0
        s_diag = init_out.sanity_diag0
        aod_sum = init_out.aod_sum0
        for k in range(n_steps):
            step_out, st_next_dot, step_aod_dot = fwd_step_jvp_exec(
                st_cur, u_in, static_in, jnp.asarray(k, dtype=jnp.int32), st_dot_cur, u_dot_in
            )
            (
                c_sum,
                nr_sum,
                a_sum,
                r_diag,
                s_diag,
                aod_sum,
                c_sum_dot,
                nr_sum_dot,
                a_sum_dot,
                aod_sum_dot,
            ) = accum_step_jvp_exec(
                c_sum,
                nr_sum,
                a_sum,
                r_diag,
                s_diag,
                aod_sum,
                c_sum_dot,
                nr_sum_dot,
                a_sum_dot,
                aod_sum_dot,
                step_out,
                st_next_dot,
                step_aod_dot,
            )
            st_cur = step_out.state_next
            st_dot_cur = st_next_dot

        return fin_jvp_exec(
            init_out.state_init,
            st_cur,
            c_sum,
            nr_sum,
            a_sum,
            r_diag,
            s_diag,
            aod_sum,
            u_in,
            static_in,
            aux_in,
            st_init_dot,
            st_dot_cur,
            c_sum_dot,
            nr_sum_dot,
            a_sum_dot,
            aod_sum_dot,
            u_dot_in,
        )

    def _bwd_hour_hvp_offload(
        s_in: State3D,
        u_in: Any,
        static_in: Any,
        aux_in: Any,
        sb_out: State3D,
        s_dot_in: State3D,
        u_dot_in: Any,
        sb_dot_out: State3D,
    ):
        init_out, st_init_dot, c_sum_dot, nr_sum_dot, a_sum_dot, aod_sum_dot = init_jvp_exec(
            s_in, u_in, static_in, s_dot_in, u_dot_in
        )
        n_steps = int(step_meta["n_steps"])
        st_cur = init_out.state_init
        st_dot_cur = st_init_dot
        c_sum = init_out.conc_sum0
        nr_sum = init_out.nr_sum0
        a_sum = init_out.aero_sum0
        r_diag = init_out.chem_diag0
        s_diag = init_out.sanity_diag0
        aod_sum = init_out.aod_sum0
        step_states_host: list[Any] = []
        step_state_dots_host: list[Any] = []
        for k in range(n_steps):
            step_states_host.append(_to_host_tree(st_cur))
            step_state_dots_host.append(_to_host_tree(st_dot_cur))
            step_out, st_next_dot, step_aod_dot = fwd_step_jvp_exec(
                st_cur, u_in, static_in, jnp.asarray(k, dtype=jnp.int32), st_dot_cur, u_dot_in
            )
            (
                c_sum,
                nr_sum,
                a_sum,
                r_diag,
                s_diag,
                aod_sum,
                c_sum_dot,
                nr_sum_dot,
                a_sum_dot,
                aod_sum_dot,
            ) = accum_step_jvp_exec(
                c_sum,
                nr_sum,
                a_sum,
                r_diag,
                s_diag,
                aod_sum,
                c_sum_dot,
                nr_sum_dot,
                a_sum_dot,
                aod_sum_dot,
                step_out,
                st_next_dot,
                step_aod_dot,
            )
            st_cur = step_out.state_next
            st_dot_cur = st_next_dot

        (
            (
                lh_val,
                bar_init_dir,
                bar_st,
                bar_c_sum,
                bar_nr_sum,
                bar_a_sum,
                bar_aod_sum,
                u_bar_acc,
            ),
            (
                lh_dot_val,
                bar_init_dir_dot,
                bar_st_dot,
                bar_c_sum_dot,
                bar_nr_sum_dot,
                bar_a_sum_dot,
                bar_aod_sum_dot,
                u_hvp_acc,
            ),
        ) = bwd_fin_hvp_exec(
            init_out.state_init,
            st_cur,
            c_sum,
            nr_sum,
            a_sum,
            r_diag,
            s_diag,
            aod_sum,
            u_in,
            static_in,
            aux_in,
            sb_out,
            st_init_dot,
            st_dot_cur,
            c_sum_dot,
            nr_sum_dot,
            a_sum_dot,
            aod_sum_dot,
            u_dot_in,
            sb_dot_out,
        )

        # Stage static finalize cotangents/tangents in system RAM before step reversal
        bar_init_dir_host = _to_host_tree(bar_init_dir)
        bar_init_dir_dot_host = _to_host_tree(bar_init_dir_dot)
        bar_c_sum_host = _to_host_tree(bar_c_sum)
        bar_nr_sum_host = _to_host_tree(bar_nr_sum)
        bar_a_sum_host = _to_host_tree(bar_a_sum)
        bar_aod_sum_host = _to_host_tree(bar_aod_sum)
        bar_c_sum_dot_host = _to_host_tree(bar_c_sum_dot)
        bar_nr_sum_dot_host = _to_host_tree(bar_nr_sum_dot)
        bar_a_sum_dot_host = _to_host_tree(bar_a_sum_dot)
        bar_aod_sum_dot_host = _to_host_tree(bar_aod_sum_dot)
        del (
            init_out,
            st_init_dot,
            st_cur,
            st_dot_cur,
            c_sum,
            nr_sum,
            a_sum,
            r_diag,
            s_diag,
            aod_sum,
            c_sum_dot,
            nr_sum_dot,
            a_sum_dot,
            aod_sum_dot,
            bar_init_dir,
            bar_init_dir_dot,
            bar_c_sum,
            bar_nr_sum,
            bar_a_sum,
            bar_aod_sum,
            bar_c_sum_dot,
            bar_nr_sum_dot,
            bar_a_sum_dot,
            bar_aod_sum_dot,
        )
        if jit_hour and not step_meta.get("checked_bwd_step_mem", False):
            gc.collect()

        bwd_step_diags: list[Any] = [None] * n_steps
        for k in range(n_steps - 1, -1, -1):
            st_k = _from_host_tree(step_states_host[k])
            step_states_host[k] = None
            st_dot_k = _from_host_tree(step_state_dots_host[k])
            step_state_dots_host[k] = None
            bar_st_eff = add_sum_bars_exec(
                bar_st,
                _from_host_tree(bar_c_sum_host),
                _from_host_tree(bar_nr_sum_host),
                _from_host_tree(bar_a_sum_host),
            )
            bar_st_eff_dot = add_sum_bars_exec(
                bar_st_dot,
                _from_host_tree(bar_c_sum_dot_host),
                _from_host_tree(bar_nr_sum_dot_host),
                _from_host_tree(bar_a_sum_dot_host),
            )
            bar_aod_dev = _from_host_tree(bar_aod_sum_host) if bar_aod_sum_host is not None else None
            bar_aod_dot_dev = (
                _from_host_tree(bar_aod_sum_dot_host) if bar_aod_sum_dot_host is not None else None
            )
            k_idx = jnp.asarray(k, dtype=jnp.int32)
            if jit_hour:
                compiled_bwd_step_hvp = step_kernels.get("compiled_bwd_step_hvp")
                if compiled_bwd_step_hvp is None:
                    compiled_bwd_step_hvp = bwd_step_hvp_exec.lower(
                        st_k,
                        u_in,
                        static_in,
                        k_idx,
                        bar_st_eff,
                        bar_aod_dev,
                        st_dot_k,
                        u_dot_in,
                        bar_st_eff_dot,
                        bar_aod_dot_dev,
                    ).compile()
                    _check_compiled_reverse_memory(compiled_bwd_step_hvp, mode="hvp", unit="step")
                    step_kernels["compiled_bwd_step_hvp"] = compiled_bwd_step_hvp
                    step_meta["checked_bwd_step_mem"] = True
                elif not step_meta.get("checked_bwd_step_mem", False):
                    _check_compiled_reverse_memory(compiled_bwd_step_hvp, mode="hvp", unit="step")
                    step_meta["checked_bwd_step_mem"] = True
                bar_st_prev, u_bar_k, bar_st_dot_prev, u_hvp_k, bwd_diag_k = (
                    compiled_bwd_step_hvp(
                        st_k,
                        u_in,
                        static_in,
                        k_idx,
                        bar_st_eff,
                        bar_aod_dev,
                        st_dot_k,
                        u_dot_in,
                        bar_st_eff_dot,
                        bar_aod_dot_dev,
                    )
                )
            else:
                bar_st_prev, u_bar_k, bar_st_dot_prev, u_hvp_k, bwd_diag_k = bwd_step_hvp_exec(
                    st_k,
                    u_in,
                    static_in,
                    k_idx,
                    bar_st_eff,
                    bar_aod_dev,
                    st_dot_k,
                    u_dot_in,
                    bar_st_eff_dot,
                    bar_aod_dot_dev,
                )
            del st_k, st_dot_k, bar_st_eff, bar_st_eff_dot, bar_aod_dev, bar_aod_dot_dev
            bar_st = bar_st_prev
            bar_st_dot = bar_st_dot_prev
            u_bar_acc = tree_add_u_exec(u_bar_acc, u_bar_k)
            u_hvp_acc = tree_add_u_exec(u_hvp_acc, u_hvp_k)
            jax.block_until_ready((bar_st, bar_st_dot, u_bar_acc, u_hvp_acc))
            bwd_step_diags[k] = bwd_diag_k

        bar_init_total = tree_add_state_exec(bar_st, _from_host_tree(bar_init_dir_host))
        bar_init_total_dot = tree_add_state_exec(bar_st_dot, _from_host_tree(bar_init_dir_dot_host))
        s_bar, u_bar_init, s_hvp, u_hvp_init = bwd_init_hvp_exec(
            s_in,
            u_in,
            static_in,
            bar_init_total,
            s_dot_in,
            u_dot_in,
            bar_init_total_dot,
        )
        u_bar_acc = tree_add_u_exec(u_bar_acc, u_bar_init)
        u_hvp_acc = tree_add_u_exec(u_hvp_acc, u_hvp_init)

        bwd_diag: ROS3StepDiagnostics | None = None
        for d_k in bwd_step_diags:
            if isinstance(d_k, ROS3StepDiagnostics):
                bwd_diag = _merge_opt_ros3_step_diagnostics(bwd_diag, d_k)
        return s_bar, u_bar_acc, s_hvp, u_hvp_acc, lh_val, lh_dot_val, bwd_diag

    return _fwd_hour_jvp_offload, _bwd_hour_hvp_offload, step_kernels, step_meta


class ReverseMemoryLimitError(MemoryError):
    """Raised when a compiled reverse-mode hour exceeds available JAX device memory."""

    def __init__(
        self,
        message: str,
        *,
        required_bytes: int,
        available_bytes: int,
        shortfall_bytes: int,
        bytes_limit: int,
        bytes_in_use: int,
        temp_bytes: int,
        argument_bytes: int,
        output_bytes: int,
        suggested_mem_fraction: float | None = None,
    ) -> None:
        super().__init__(message)
        self.required_bytes = int(required_bytes)
        self.available_bytes = int(available_bytes)
        self.shortfall_bytes = int(shortfall_bytes)
        self.bytes_limit = int(bytes_limit)
        self.bytes_in_use = int(bytes_in_use)
        self.temp_bytes = int(temp_bytes)
        self.argument_bytes = int(argument_bytes)
        self.output_bytes = int(output_bytes)
        self.suggested_mem_fraction = suggested_mem_fraction


def _format_gib(n_bytes: int | None) -> str:
    if n_bytes is None:
        return "n/a"
    return f"{float(n_bytes) / (1024.0 ** 3):.2f} GiB"


def _query_device_memory_stats(
    device: Any | None = None,
) -> tuple[Any | None, dict[str, int | None]]:
    """Query ``bytes_in_use``, ``pool_bytes``, and ``bytes_limit`` from a JAX device."""
    dev = device
    if dev is None:
        devs = jax.devices()
        dev = devs[0] if devs else None
    out: dict[str, int | None] = {
        "bytes_in_use": None,
        "pool_bytes": None,
        "bytes_limit": None,
    }
    if dev is None:
        return None, out
    try:
        stats = dev.memory_stats()
    except Exception:
        stats = None
    if isinstance(stats, Mapping):
        for k in ("bytes_in_use", "pool_bytes", "bytes_limit"):
            val = stats.get(k)
            if val is not None:
                try:
                    out[k] = int(val)
                except (TypeError, ValueError):
                    out[k] = None
    return dev, out


def _log_pre_reverse_memory(mode: str, device: Any | None = None) -> dict[str, int | None]:
    """Log JAX device ``bytes_in_use``, ``pool_bytes``, and ``bytes_limit`` before reverse sweep."""
    dev, stats = _query_device_memory_stats(device)
    dev_lbl = str(dev) if dev is not None else "unknown"
    print(
        f"[{mode} pre-reverse memory] device={dev_lbl} | "
        f"bytes_in_use={_format_gib(stats['bytes_in_use'])} | "
        f"pool_bytes={_format_gib(stats['pool_bytes'])} | "
        f"bytes_limit={_format_gib(stats['bytes_limit'])}",
        flush=True,
    )
    return stats


def _estimate_physical_vram_bytes(
    device: Any | None,
    bytes_limit: int | None = None,
) -> int | None:
    """Return physical GPU VRAM [bytes] strictly from ``cudaMemGetInfo`` / ``nvidia-smi``.

    Uses ``HardwareInfo.vram_total_gb`` only (never ``hw.vram_gb``, which holds JAX's
    ``bytes_limit`` when ``memory_stats`` is available, and never name heuristics).
    """
    del bytes_limit  # unused; kept for signature compatibility
    if device is not None and str(getattr(device, "platform", "")).lower() == "gpu":
        try:
            from .hardware import detect_hardware

            hw = detect_hardware(device)
            if hw.vram_total_gb is not None and float(hw.vram_total_gb) > 0.0:
                return int(round(float(hw.vram_total_gb) * (1024.0 ** 3)))
        except Exception:
            pass
    return None


def _check_compiled_reverse_memory(
    compiled_fn: Any,
    *,
    mode: str,
    device: Any | None = None,
    unit: str = "hour",
) -> dict[str, int | float | bool | None]:
    """Check compiled reverse-hour ``memory_analysis()`` against ``bytes_limit - bytes_in_use``.

    Because input arguments are already resident in ``bytes_in_use``, compares
    ``temp + outputs`` against ``bytes_limit - bytes_in_use`` (printing ``args`` for
    information). Raises :class:`ReverseMemoryLimitError` before execution if
    ``temp + outputs > bytes_limit - bytes_in_use``. If the check passes but
    ``temp > bytes_limit - pool_bytes``, prints a non-fatal fragmentation warning
    suggesting a higher ``XLA_PYTHON_CLIENT_MEM_FRACTION``.
    """
    mem = None
    try:
        mem = compiled_fn.memory_analysis()
    except Exception:
        mem = None

    if mem is None:
        print(
            f"[{mode} reverse memory] memory_analysis() unavailable on backend; skipping pre-run check.",
            flush=True,
        )
        return {
            "required_bytes": None,
            "available_bytes": None,
            "shortfall_bytes": None,
            "suggested_mem_fraction": None,
            "fragmentation_warning": False,
        }

    temp_b = int(getattr(mem, "temp_size_in_bytes", 0) or 0)
    arg_b = int(getattr(mem, "argument_size_in_bytes", 0) or 0)
    out_b = int(getattr(mem, "output_size_in_bytes", 0) or 0)
    # Arguments are already counted in bytes_in_use; new peak demand is temp + outputs.
    req_b = temp_b + out_b

    dev, stats = _query_device_memory_stats(device)
    bytes_in_use = int(stats["bytes_in_use"]) if stats["bytes_in_use"] is not None else 0
    pool_bytes = stats["pool_bytes"]
    bytes_limit = stats["bytes_limit"]
    avail_b: int | None = (
        int(bytes_limit) - bytes_in_use
        if (bytes_limit is not None and int(bytes_limit) > 0)
        else None
    )

    if avail_b is not None:
        avail_str = (
            f"{_format_gib(avail_b)} "
            f"(bytes_limit={_format_gib(bytes_limit)} - bytes_in_use={_format_gib(bytes_in_use)})"
        )
    else:
        plat = str(getattr(dev, "platform", "unknown")) if dev is not None else "unknown"
        avail_str = f"n/a (bytes_limit unavailable on {plat})"

    print(
        f"[{mode} reverse memory] required={_format_gib(req_b)} "
        f"(temp={_format_gib(temp_b)}, outputs={_format_gib(out_b)}; "
        f"args={_format_gib(arg_b)} already in bytes_in_use) | "
        f"available={avail_str}",
        flush=True,
    )

    if avail_b is not None and req_b > avail_b:
        assert bytes_limit is not None
        shortfall_b = req_b - avail_b
        needed_limit_b = bytes_in_use + temp_b + out_b
        phys_vram_b = _estimate_physical_vram_bytes(dev)
        suggested_frac: float | None = None
        if phys_vram_b is not None and phys_vram_b > 0:
            raw_frac = float(needed_limit_b) / float(phys_vram_b)
            cand_frac = math.ceil(raw_frac * 100.0) / 100.0
            phys_gib = float(phys_vram_b) / (1024.0 ** 3)
            if cand_frac <= 0.95:
                suggested_frac = cand_frac
                frac_hint = (
                    f"Setting XLA_PYTHON_CLIENT_MEM_FRACTION={suggested_frac:.2f} "
                    f"(on {phys_gib:.2f} GiB GPU) would fit."
                )
            elif raw_frac < 1.0:
                frac_hint = (
                    f"Needs XLA_PYTHON_CLIENT_MEM_FRACTION>={cand_frac:.2f} of {phys_gib:.2f} GiB "
                    "physical VRAM (above the 0.95 practical ceiling); reduce chunk sizes."
                )
            else:
                frac_hint = (
                    f"No XLA_PYTHON_CLIENT_MEM_FRACTION can fit "
                    f"({_format_gib(needed_limit_b)} needed > {phys_gib:.2f} GiB physical VRAM); "
                    "reduce chunk sizes."
                )
        else:
            frac_hint = (
                "Could not determine physical GPU VRAM to compute XLA_PYTHON_CLIENT_MEM_FRACTION; "
                "reduce chunk sizes."
            )

        raise ReverseMemoryLimitError(
            f"Compiled {mode} reverse {unit} requires {_format_gib(req_b)} "
            f"(temp={_format_gib(temp_b)}, outputs={_format_gib(out_b)}; "
            f"args={_format_gib(arg_b)}) "
            f"but only {_format_gib(avail_b)} is available "
            f"(bytes_limit={_format_gib(bytes_limit)} - bytes_in_use={_format_gib(bytes_in_use)}); "
            f"shortfall={_format_gib(shortfall_b)}. {frac_hint}",
            required_bytes=req_b,
            available_bytes=avail_b,
            shortfall_bytes=shortfall_b,
            bytes_limit=int(bytes_limit),
            bytes_in_use=bytes_in_use,
            temp_bytes=temp_b,
            argument_bytes=arg_b,
            output_bytes=out_b,
            suggested_mem_fraction=suggested_frac,
        )

    frag_warn = False
    if (
        bytes_limit is not None
        and int(bytes_limit) > 0
        and pool_bytes is not None
        and temp_b > int(bytes_limit) - int(pool_bytes)
    ):
        frag_warn = True
        unpooled_b = int(bytes_limit) - int(pool_bytes)
        frag_needed_b = int(pool_bytes) + temp_b
        phys_vram_b = _estimate_physical_vram_bytes(dev)
        if phys_vram_b is not None and phys_vram_b > 0:
            frag_raw = float(frag_needed_b) / float(phys_vram_b)
            frag_cand = math.ceil(frag_raw * 100.0) / 100.0
            phys_gib = float(phys_vram_b) / (1024.0 ** 3)
            if frag_cand <= 0.95:
                frag_hint = (
                    f"Consider setting XLA_PYTHON_CLIENT_MEM_FRACTION={frag_cand:.2f} "
                    f"(on {phys_gib:.2f} GiB GPU) if it runs out of memory."
                )
            else:
                frag_hint = (
                    f"Consider raising XLA_PYTHON_CLIENT_MEM_FRACTION (contiguous headroom "
                    f"would need {frag_cand:.2f} of {phys_gib:.2f} GiB) or reducing chunk sizes "
                    "if it runs out of memory."
                )
        else:
            frag_hint = (
                "Consider setting a higher XLA_PYTHON_CLIENT_MEM_FRACTION if it runs out of memory."
            )
        print(
            f"[{mode} reverse memory WARNING] allocator fragmentation risk: "
            f"temp={_format_gib(temp_b)} > bytes_limit - pool_bytes={_format_gib(unpooled_b)} "
            f"(bytes_limit={_format_gib(bytes_limit)}, pool_bytes={_format_gib(pool_bytes)}). "
            f"This check cannot see fragmentation, so execution may still run out of memory. "
            f"{frag_hint}",
            flush=True,
        )

    return {
        "required_bytes": req_b,
        "available_bytes": avail_b,
        "shortfall_bytes": 0 if avail_b is not None else None,
        "suggested_mem_fraction": None,
        "fragmentation_warning": frag_warn,
    }


def run_hourly_adjoint(
    hour_step_fn: Callable[..., HourlyStepOutput],
    state0: State3D,
    hour_inputs: Sequence[Any] | Callable[[int], Any],
    n_hours: int,
    *,
    hour_static: Sequence[Any] | Callable[[int], Any] | None = None,
    hour_loss_fn: Callable[[HourlyStepOutput, Any], jax.Array] | None = None,
    hour_loss_aux: Sequence[Any] | Callable[[int], Any] | None = None,
    terminal_loss_fn: Callable[[State3D], jax.Array] | None = None,
    jit_hour: bool = True,
    offload_to_host: bool = True,
    keep_outputs: bool = False,
    init_wdep: bool | None = None,
    checkpoint_dir: str | Path | None = None,
    reuse_forward_dir: str | Path | None = None,
    reverse_checkpoint_every: int = 1,
    resume: bool = False,
    checkpoint_meta: Mapping[str, Any] | None = None,
    allow_checkpoint_mismatch: bool = False,
    fail_on_ros3_unfinished: bool = False,
    kernel_cache: dict[str, Any] | None = None,
    on_forward_hour: Callable[[int, HourlyStepOutput, Any], None] | None = None,
    checkpoint_segments: int | None = None,
    offload_steps: bool = False,
) -> HourlyAdjointResult:
    """Compute exact multi-hour reverse adjoint gradients with host-CPU or disk checkpointing.

    Streams `n_hours` forward one hour at a time—staging hourly boundary `State3D`
    snapshots in host CPU RAM (default) or atomically to `checkpoint_dir` on disk—and
    then sweeps `h = n_hours - 1 .. 0` calling the JIT-compiled single-hour reverse
    pullback so GPU VRAM stays constant at 1 hour regardless of total horizon length.

    Args:
        hour_step_fn: Callable `(state_h: State3D, hour_input_h) -> HourlyStepOutput`
            (when `hour_static is None`) or
            `(state_h: State3D, hour_input_h, static_h) -> HourlyStepOutput`
            (when `hour_static` is provided).
        state0: Initial 3D prognostic state `State3D`.
        hour_inputs: Sequence of length `n_hours` or loader callable `h -> inp_h`
            supplying each hour's differentiable control PyTree (e.g., emissions
            or emission scale factors).
        n_hours: Number of hours `>= 1` to integrate.
        hour_static: Optional sequence or loader callable `h -> static_h`
            supplying non-differentiated per-hour data (e.g., full `Met3D` from
            `HourlyBundleLoader.load_hour`). Separating static meteorology from
            differentiable controls avoids wasting VRAM/RAM on unused cotangents.
        hour_loss_fn: Optional per-hour scalar loss `(out_h: HourlyStepOutput, aux_h) -> ()`.
        hour_loss_aux: Optional per-hour auxiliary data (sequence or `h -> aux_h`).
            Defaults to scalar `jnp.int32(h)` so JIT compiles once across all hours.
        terminal_loss_fn: Optional terminal scalar loss `(state_final: State3D) -> ()`.
        jit_hour: If `True` (default), JIT-compile the forward and backward single-hour
            kernels once and reuse across all `n_hours`.
        offload_to_host: If `True` (default), offload hourly `State3D` checkpoints and
            returned `hour_grads` to host CPU RAM.
        keep_outputs: If `True`, retain host-offloaded `HourlyStepOutput` for each hour
            (ignored and returned as `None` when the forward sweep is skipped via
            `reuse_forward_dir` or `resume=True`).
        init_wdep: Optional explicit wet-deposition initialization override (`True`/`False`).
        checkpoint_dir: Optional directory for atomic `float64` disk checkpointing of
            hourly boundary states (`fwd_state_h{h:04d}.npz`, `h = 0..n_hours`),
            per-hour gradients (`rev_grad_h{h:04d}.npz`), and reverse carry states
            (`rev_state_bar_h{h:04d}.npz` with `loss_accum`).
        reuse_forward_dir: Optional directory containing precomputed
            `fwd_state_h0000.npz .. fwd_state_h{n_hours:04d}.npz` (and optional
            `checkpoint_meta.json`). When set, skips the forward sweep completely and
            computes exact per-hour `loss_h` during the reverse sweep at zero extra cost.
        reverse_checkpoint_every: Write reverse carry checkpoints every `K >= 1` reverse
            hours (and always at `h = 0`) when `checkpoint_dir` is set (default `1`).
        resume: If `True` (requires `checkpoint_dir`), resume forward and/or reverse
            sweeps from existing atomic checkpoints in `checkpoint_dir`.
        checkpoint_meta: Optional metadata mapping written to `checkpoint_meta.json` on
            creation and validated on `reuse_forward_dir` / `resume=True`.
        allow_checkpoint_mismatch: If `True`, warn instead of raising `ValueError` when
            `checkpoint_meta.json` mismatches current settings.

    Returns:
        :class:`HourlyAdjointResult` with `loss`, `state0_grad`, `hour_grads` (ordered
        `0 .. n_hours - 1`), `state_final`, and optional `outputs`.
    """
    n_h = int(n_hours)
    if n_h < 1:
        raise ValueError(f"n_hours must be >= 1, got {n_hours}")
    if hour_loss_fn is None and terminal_loss_fn is None:
        raise ValueError("Provide at least one of `hour_loss_fn` or `terminal_loss_fn`.")
    rev_ckpt_every = int(reverse_checkpoint_every)
    if rev_ckpt_every < 1:
        raise ValueError(f"reverse_checkpoint_every must be >= 1, got {reverse_checkpoint_every}")

    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    reuse_path = Path(reuse_forward_dir) if reuse_forward_dir is not None else None
    if resume and ckpt_path is None:
        raise ValueError("resume=True requires checkpoint_dir to be provided.")
    seg_val = _validate_checkpoint_segments(checkpoint_segments)
    offload_steps_flag = bool(offload_steps)
    if offload_steps_flag and seg_val is not None:
        raise ValueError(
            "Cannot combine offload_steps=True with checkpoint_segments; choose one."
        )

    has_static = hour_static is not None

    def _call_hour(s_in: State3D, u_in: Any, static_in: Any) -> HourlyStepOutput:
        return hour_step_fn(s_in, u_in, static_in) if has_static else hour_step_fn(s_in, u_in)

    cache_sig = ("adjoint", offload_steps_flag, seg_val)
    cache_hit = (
        jit_hour
        and kernel_cache is not None
        and "fwd_exec" in kernel_cache
        and "bwd_exec" in kernel_cache
        and kernel_cache.get("_cache_sig") in (None, cache_sig)
    )
    step_meta: dict[str, Any] | None = None
    if cache_hit:
        assert kernel_cache is not None
        fwd_exec = kernel_cache["fwd_exec"]
        bwd_exec = kernel_cache["bwd_exec"]
        if offload_steps_flag:
            step_meta = kernel_cache.get("step_meta")
    elif offload_steps_flag:
        fwd_exec, bwd_exec, step_kernels, step_meta = _build_offload_adjoint_execs(
            _call_hour, hour_loss_fn, jit_hour=jit_hour
        )
        if kernel_cache is not None:
            kernel_cache["_cache_sig"] = cache_sig
            kernel_cache["fwd_exec"] = fwd_exec
            kernel_cache["bwd_exec"] = bwd_exec
            kernel_cache["step_kernels"] = step_kernels
            kernel_cache["step_meta"] = step_meta
            kernel_cache.pop("compiled_bwd", None)
    else:
        def _fwd_hour(
            s_in: State3D, u_in: Any, static_in: Any, aux_in: Any
        ) -> tuple[HourlyStepOutput, jax.Array]:
            out = _call_hour(s_in, u_in, static_in)
            lh = (
                jnp.asarray(hour_loss_fn(out, aux_in), dtype=jnp.float64)
                if hour_loss_fn is not None
                else jnp.asarray(0.0, dtype=jnp.float64)
            )
            return out, lh

        def _bwd_hour(
            s_in: State3D, u_in: Any, static_in: Any, aux_in: Any, sb_out: State3D
        ) -> tuple[State3D, Any, jax.Array, ROS3StepDiagnostics | None]:
            def _aug_loss(
                s: State3D, u: Any
            ) -> tuple[jax.Array, tuple[jax.Array, ROS3StepDiagnostics | None]]:
                if seg_val is not None:
                    with _run_3d_hour_context(
                        _Run3DHourContext(mode="normal", checkpoint_segments=seg_val)
                    ):
                        out = _call_hour(s, u, static_in)
                else:
                    out = _call_hour(s, u, static_in)
                lh = (
                    jnp.asarray(hour_loss_fn(out, aux_in), dtype=jnp.float64)
                    if hour_loss_fn is not None
                    else jnp.asarray(0.0, dtype=jnp.float64)
                )
                return lh + _float_vdot(out.state_end, sb_out), (lh, out.ros3_diag)

            (_, (lh_val, bwd_diag)), (s_bar, u_bar) = jax.value_and_grad(
                _aug_loss, argnums=(0, 1), has_aux=True, allow_int=True
            )(s_in, u_in)
            return (
                _replace_float0_with_zeros(s_in, s_bar),
                _replace_float0_with_zeros(u_in, u_bar),
                lh_val,
                bwd_diag,
            )

        fwd_exec = jax.jit(_fwd_hour) if jit_hour else _fwd_hour
        bwd_exec = jax.jit(_bwd_hour) if jit_hour else _bwd_hour
        if jit_hour and kernel_cache is not None:
            kernel_cache["_cache_sig"] = cache_sig
            kernel_cache["fwd_exec"] = fwd_exec
            kernel_cache["bwd_exec"] = bwd_exec
            kernel_cache.pop("compiled_bwd", None)
            kernel_cache.pop("step_kernels", None)
            kernel_cache.pop("step_meta", None)

    # Validate / initialize checkpoint metadata
    meta_payload = dict(checkpoint_meta or {})
    meta_payload["n_hours"] = n_h
    if reuse_path is not None:
        _validate_checkpoint_meta(
            reuse_path / "checkpoint_meta.json",
            meta_payload,
            n_hours=n_h,
            allow_mismatch=allow_checkpoint_mismatch,
            label="reuse_forward_dir",
            ignore_keys=(
                "volinorg_stop_grad_coarse_rev",
                "mode",
                "objective",
                "objective_species",
                "receptor",
                "vertical",
                "vertical_weights_fingerprint",
                "objective_hours",
                "ctrl_species",
                "spatial_controls",
                "emis_layer_mode",
                "aero_emis_scale_moments",
                "tangent_fingerprint",
                "state0_tangent_fingerprint",
            ),
            require_all_expected=False,
            require_meta_file=True,
        )
        missing_fwd = [
            str(reuse_path / f"fwd_state_h{h:04d}.npz")
            for h in range(n_h + 1)
            if not (reuse_path / f"fwd_state_h{h:04d}.npz").is_file()
        ]
        if missing_fwd:
            raise FileNotFoundError(
                f"reuse_forward_dir={reuse_path} is missing {len(missing_fwd)} forward "
                f"checkpoint(s), e.g. {missing_fwd[0]}."
            )

    if ckpt_path is not None:
        ckpt_path.mkdir(parents=True, exist_ok=True)
        ckpt_meta_file = ckpt_path / "checkpoint_meta.json"
        if resume and ckpt_meta_file.is_file():
            _validate_checkpoint_meta(
                ckpt_meta_file,
                meta_payload,
                n_hours=n_h,
                allow_mismatch=allow_checkpoint_mismatch,
                label="checkpoint_dir",
                require_all_expected=True,
                require_meta_file=True,
            )
        elif resume and _has_existing_checkpoint_files(
            ckpt_path, include_forward=(reuse_path is None)
        ):
            _validate_checkpoint_meta(
                ckpt_meta_file,
                meta_payload,
                n_hours=n_h,
                allow_mismatch=allow_checkpoint_mismatch,
                label="checkpoint_dir",
                require_all_expected=True,
                require_meta_file=True,
            )
            _atomic_write_json(ckpt_meta_file, meta_payload)
        else:
            if not resume:
                _cleanup_stale_checkpoint_files(
                    ckpt_path, include_forward=(reuse_path is None)
                )
            _atomic_write_json(ckpt_meta_file, meta_payload)

    fwd_read_dir: Path | None = reuse_path if reuse_path is not None else ckpt_path
    use_disk_fwd = fwd_read_dir is not None

    # 1. Forward sweep (in-memory, streamed to disk, resumed on disk, or skipped via reuse_forward_dir)
    saved_states: list[Any] = []
    outputs: list[HourlyStepOutput] | None = [] if (keep_outputs and reuse_path is None) else None
    fwd_ran_full = False
    fwd_total_loss = jnp.asarray(0.0, dtype=jnp.float64)
    ros3_diag_fwd: ROS3StepDiagnostics | None = None
    ros3_diag_bwd: ROS3StepDiagnostics | None = None
    ros3_diag_fwd_hours = 0
    ros3_diag_bwd_hours = 0
    used_reused_or_resumed_fwd = False

    def _abort_if_ros3_unfinished(
        diag_acc: ROS3StepDiagnostics | None,
        diag_inc: ROS3StepDiagnostics | None,
        *,
        phase: str,
        hour: int | None = None,
    ) -> None:
        if (
            fail_on_ros3_unfinished
            and diag_inc is not None
            and int(diag_inc.unfinished_cells) > 0
        ):
            _mark_checkpoint_aborted(ckpt_path, reason=f"ros3_unfinished_{phase}")
            hr_lbl = f" at hour {hour}" if hour is not None else ""
            diag_out = diag_acc if diag_acc is not None else diag_inc
            raise ROS3UnfinishedError(
                f"ROS3 exhausted max_steps in {int(diag_inc.unfinished_cells)} (step, cell) "
                f"evaluation(s) (max_shortfall={float(diag_inc.max_shortfall_s):.3f}s) "
                f"during the adjoint {phase} sweep{hr_lbl}; aborting.",
                ros3_diag=diag_out,
            )

    if reuse_path is not None:
        # Skip forward completely: load state_final and any saved per-hour ROS3 diagnostics
        used_reused_or_resumed_fwd = True
        state_final = _load_state3d_npz(reuse_path / f"fwd_state_h{n_h:04d}.npz", to_device=True)
        for h in range(n_h):
            sidecar = _load_ros3_diag_npz(reuse_path / f"fwd_ros3_diag_h{h:04d}.npz")
            if sidecar is not None:
                ros3_diag_fwd_hours += 1
                ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, sidecar)
    elif ckpt_path is not None:
        # Determine how many contiguous forward checkpoints already exist when resuming
        fwd_start_h = 0
        if resume:
            while fwd_start_h <= n_h and (ckpt_path / f"fwd_state_h{fwd_start_h:04d}.npz").is_file():
                fwd_start_h += 1
            # fwd_start_h is now the count of existing states 0..k-1; last completed state index is fwd_start_h - 1
            if fwd_start_h == n_h + 1:
                used_reused_or_resumed_fwd = True
                state_final = _load_state3d_npz(
                    ckpt_path / f"fwd_state_h{n_h:04d}.npz", to_device=True
                )
                for h in range(n_h):
                    sidecar = _load_ros3_diag_npz(ckpt_path / f"fwd_ros3_diag_h{h:04d}.npz")
                    if sidecar is not None:
                        ros3_diag_fwd_hours += 1
                        ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, sidecar)
                outputs = None
            else:
                if fwd_start_h > 0:
                    start_idx = fwd_start_h - 1
                    if start_idx > 0:
                        used_reused_or_resumed_fwd = True
                    state_cur = _load_state3d_npz(
                        ckpt_path / f"fwd_state_h{start_idx:04d}.npz", to_device=True
                    )
                    for h in range(start_idx):
                        sidecar = _load_ros3_diag_npz(ckpt_path / f"fwd_ros3_diag_h{h:04d}.npz")
                        if sidecar is not None:
                            ros3_diag_fwd_hours += 1
                            ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, sidecar)
                    outputs = None
                else:
                    start_idx = 0
                    state_cur = _normalize_state3d(state0, init_wdep=(init_wdep is True))
                for h in range(start_idx, n_h):
                    inp_h = _fetch_hour_item(hour_inputs, h)
                    static_h = _fetch_hour_item(hour_static, h) if has_static else None
                    if (
                        h == 0
                        and init_wdep is None
                        and state_cur.wdep is None
                        and _tree_has_cloud_met(static_h)
                    ):
                        state_cur = _normalize_state3d(state_cur, init_wdep=True)
                    if h == 0 and not (ckpt_path / "fwd_state_h0000.npz").is_file():
                        _save_state3d_npz_atomic(ckpt_path / "fwd_state_h0000.npz", state_cur)
                    aux_h = (
                        _fetch_hour_item(hour_loss_aux, h)
                        if hour_loss_aux is not None
                        else jnp.asarray(h, dtype=jnp.int32)
                    )
                    out_h, loss_h = fwd_exec(state_cur, inp_h, static_h, aux_h)
                    if out_h.ros3_diag is not None:
                        ros3_diag_fwd_hours += 1
                        ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, out_h.ros3_diag)
                    _abort_if_ros3_unfinished(ros3_diag_fwd, out_h.ros3_diag, phase="forward", hour=h)
                    if on_forward_hour is not None:
                        on_forward_hour(h, out_h, aux_h)
                    if start_idx == 0:
                        fwd_total_loss = fwd_total_loss + loss_h
                    state_cur = out_h.state_end
                    # Write ROS3 sidecar BEFORE fwd_state so a crash cannot leave a state without its sidecar
                    if out_h.ros3_diag is not None:
                        _save_ros3_diag_npz_atomic(
                            ckpt_path / f"fwd_ros3_diag_h{h:04d}.npz", out_h.ros3_diag
                        )
                    _save_state3d_npz_atomic(
                        ckpt_path / f"fwd_state_h{h + 1:04d}.npz", state_cur
                    )
                    if outputs is not None:
                        outputs.append(_to_host_tree(out_h) if offload_to_host else out_h)
                state_final = state_cur
                fwd_ran_full = start_idx == 0
        else:
            state_cur = _normalize_state3d(state0, init_wdep=(init_wdep is True))
            for h in range(n_h):
                inp_h = _fetch_hour_item(hour_inputs, h)
                static_h = _fetch_hour_item(hour_static, h) if has_static else None
                if (
                    h == 0
                    and init_wdep is None
                    and state_cur.wdep is None
                    and _tree_has_cloud_met(static_h)
                ):
                    state_cur = _normalize_state3d(state_cur, init_wdep=True)
                if h == 0:
                    _save_state3d_npz_atomic(ckpt_path / "fwd_state_h0000.npz", state_cur)
                aux_h = (
                    _fetch_hour_item(hour_loss_aux, h)
                    if hour_loss_aux is not None
                    else jnp.asarray(h, dtype=jnp.int32)
                )
                out_h, loss_h = fwd_exec(state_cur, inp_h, static_h, aux_h)
                if out_h.ros3_diag is not None:
                    ros3_diag_fwd_hours += 1
                    ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, out_h.ros3_diag)
                _abort_if_ros3_unfinished(ros3_diag_fwd, out_h.ros3_diag, phase="forward", hour=h)
                if on_forward_hour is not None:
                    on_forward_hour(h, out_h, aux_h)
                fwd_total_loss = fwd_total_loss + loss_h
                state_cur = out_h.state_end
                # Write ROS3 sidecar BEFORE fwd_state so a crash cannot leave a state without its sidecar
                if out_h.ros3_diag is not None:
                    _save_ros3_diag_npz_atomic(
                        ckpt_path / f"fwd_ros3_diag_h{h:04d}.npz", out_h.ros3_diag
                    )
                _save_state3d_npz_atomic(ckpt_path / f"fwd_state_h{h + 1:04d}.npz", state_cur)
                if outputs is not None:
                    outputs.append(_to_host_tree(out_h) if offload_to_host else out_h)
            state_final = state_cur
            fwd_ran_full = True
    else:
        state_cur = _normalize_state3d(state0, init_wdep=(init_wdep is True))
        for h in range(n_h):
            inp_h = _fetch_hour_item(hour_inputs, h)
            static_h = _fetch_hour_item(hour_static, h) if has_static else None
            if h == 0 and init_wdep is None and state_cur.wdep is None and _tree_has_cloud_met(static_h):
                # Auto-initialize zero wetdep before hour 0 so state_cur keeps a
                # constant PyTree structure across hours 0..n_h-1 (single JIT compile).
                state_cur = _normalize_state3d(state_cur, init_wdep=True)
            saved_states.append(_to_host_tree(state_cur) if offload_to_host else state_cur)
            aux_h = (
                _fetch_hour_item(hour_loss_aux, h)
                if hour_loss_aux is not None
                else jnp.asarray(h, dtype=jnp.int32)
            )
            out_h, loss_h = fwd_exec(state_cur, inp_h, static_h, aux_h)
            if out_h.ros3_diag is not None:
                ros3_diag_fwd_hours += 1
                ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, out_h.ros3_diag)
            _abort_if_ros3_unfinished(ros3_diag_fwd, out_h.ros3_diag, phase="forward", hour=h)
            if on_forward_hour is not None:
                on_forward_hour(h, out_h, aux_h)
            fwd_total_loss = fwd_total_loss + loss_h
            state_cur = out_h.state_end
            if outputs is not None:
                outputs.append(_to_host_tree(out_h) if offload_to_host else out_h)
        state_final = state_cur
        fwd_ran_full = True

    # Also enforce fail-fast on aggregated diagnostics loaded from reused/resumed forward checkpoints
    _abort_if_ros3_unfinished(ros3_diag_fwd, ros3_diag_fwd, phase="forward")
    if ros3_diag_fwd_hours < n_h:
        cov_msg = (
            f"Incomplete forward ROS3 diagnostic coverage ({ros3_diag_fwd_hours}/{n_h} hours); "
            "reused/resumed checkpoints are missing fwd_ros3_diag_h*.npz sidecars or "
            "hour_step_fn omitted ros3_diag."
        )
        if fail_on_ros3_unfinished:
            raise RuntimeError(
                f"{cov_msg} Cannot satisfy fail_on_ros3_unfinished=True without full coverage."
            )
        if used_reused_or_resumed_fwd:
            warnings.warn(cov_msg, UserWarning, stacklevel=2)

    # 2. Terminal boundary cotangent (or resume from saved reverse checkpoint)
    hour_grads: list[Any] = [None] * n_h
    hour_losses: list[jax.Array | None] = [None] * n_h
    rev_start_h = n_h - 1
    resumed_rev = False

    if resume and ckpt_path is not None:
        # Find earliest completed reverse hour h in 0..n_h-1 with valid carry + all grads h..n_h-1
        resumed_h: int | None = None
        for cand_h in range(n_h):
            bar_file = ckpt_path / f"rev_state_bar_h{cand_h:04d}.npz"
            if bar_file.is_file() and all(
                (ckpt_path / f"rev_grad_h{j:04d}.npz").is_file() for j in range(cand_h, n_h)
            ):
                resumed_h = cand_h
                break

        if resumed_h is not None:
            state_bar, bar_extras = _load_state3d_with_extras_npz(
                ckpt_path / f"rev_state_bar_h{resumed_h:04d}.npz",
                to_device=True,
                extra_keys=("loss_accum", "term_loss"),
            )
            loss_accum = jnp.asarray(
                bar_extras.get("loss_accum", np.asarray(0.0, dtype=np.float64)),
                dtype=jnp.float64,
            )
            val_term = jnp.asarray(
                bar_extras.get("term_loss", np.asarray(0.0, dtype=np.float64)),
                dtype=jnp.float64,
            )
            for j in range(resumed_h, n_h):
                template_u = _fetch_hour_item(hour_inputs, j)
                g_j, g_extras = _load_pytree_with_extras_npz(
                    ckpt_path / f"rev_grad_h{j:04d}.npz",
                    template_u,
                    to_device=(not offload_to_host),
                    extra_keys=("loss_h",),
                )
                hour_grads[j] = g_j
                if "loss_h" in g_extras:
                    hour_losses[j] = jnp.asarray(g_extras["loss_h"], dtype=jnp.float64)
            rev_start_h = resumed_h - 1
            resumed_rev = True

    if not resumed_rev:
        if terminal_loss_fn is not None:
            val_term_raw, state_bar_raw = jax.value_and_grad(terminal_loss_fn, allow_int=True)(
                state_final
            )
            val_term = jnp.asarray(val_term_raw, dtype=jnp.float64)
            state_bar = _replace_float0_with_zeros(state_final, state_bar_raw)
        else:
            val_term = jnp.asarray(0.0, dtype=jnp.float64)
            state_bar = _zeros_like_tree(state_final)
        loss_accum = val_term

    # Release forward-pass device arrays (and executable when not caching kernels) before the first reverse hour
    if rev_start_h >= 0:
        state0 = None  # type: ignore[assignment]
        state_cur = None  # type: ignore[assignment]
        out_h = None  # type: ignore[assignment]
        static_h = None  # type: ignore[assignment]
        inp_h = None  # type: ignore[assignment]
        aux_h = None  # type: ignore[assignment]
        loss_h = None  # type: ignore[assignment]
        if offload_to_host:
            state_final = _to_host_tree(state_final)
        if kernel_cache is None:
            if jit_hour and hasattr(fwd_exec, "clear_cache"):
                fwd_exec.clear_cache()
            fwd_exec = None  # type: ignore[assignment]
        gc.collect()
        _log_pre_reverse_memory("adjoint")

    # 3. Reverse sweep h = rev_start_h .. 0
    compiled_bwd: Any | None = (
        kernel_cache.get("compiled_bwd")
        if (jit_hour and not offload_steps_flag and kernel_cache is not None)
        else None
    )
    checked_rev_mem = False
    if offload_steps_flag and step_meta is not None:
        step_meta["checked_bwd_step_mem"] = False
    pending_rev_hours: list[int] = []
    for h in range(rev_start_h, -1, -1):
        t_rev_h0 = time.perf_counter()
        if use_disk_fwd:
            assert fwd_read_dir is not None
            s_h = _load_state3d_npz(fwd_read_dir / f"fwd_state_h{h:04d}.npz", to_device=True)
        else:
            s_h = _from_host_tree(saved_states[h]) if offload_to_host else saved_states[h]
            saved_states[h] = None
        inp_h = _fetch_hour_item(hour_inputs, h)
        static_h = _fetch_hour_item(hour_static, h) if has_static else None
        aux_h = (
            _fetch_hour_item(hour_loss_aux, h)
            if hour_loss_aux is not None
            else jnp.asarray(h, dtype=jnp.int32)
        )
        if jit_hour and not offload_steps_flag:
            if compiled_bwd is None:
                compiled_bwd = bwd_exec.lower(s_h, inp_h, static_h, aux_h, state_bar).compile()
                _check_compiled_reverse_memory(compiled_bwd, mode="adjoint")
                checked_rev_mem = True
                if kernel_cache is not None:
                    kernel_cache["compiled_bwd"] = compiled_bwd
            elif not checked_rev_mem:
                _check_compiled_reverse_memory(compiled_bwd, mode="adjoint")
                checked_rev_mem = True
            state_bar, u_bar_h, lh_val, bwd_diag_h = compiled_bwd(
                s_h, inp_h, static_h, aux_h, state_bar
            )
        else:
            state_bar, u_bar_h, lh_val, bwd_diag_h = bwd_exec(
                s_h, inp_h, static_h, aux_h, state_bar
            )
        jax.block_until_ready((state_bar, u_bar_h, lh_val))
        rev_wall_s = time.perf_counter() - t_rev_h0
        print(_format_reverse_hour_telemetry("adjoint", h, rev_wall_s), flush=True)
        if bwd_diag_h is not None:
            ros3_diag_bwd_hours += 1
            ros3_diag_bwd = _merge_opt_ros3_step_diagnostics(ros3_diag_bwd, bwd_diag_h)
        _abort_if_ros3_unfinished(ros3_diag_bwd, bwd_diag_h, phase="reverse", hour=h)
        hour_grads[h] = _to_host_tree(u_bar_h) if offload_to_host else u_bar_h
        hour_losses[h] = lh_val
        loss_accum = loss_accum + lh_val

        if ckpt_path is not None:
            pending_rev_hours.append(h)
            rev_done = n_h - h
            if (rev_done % rev_ckpt_every == 0) or (h == 0):
                for j in pending_rev_hours:
                    _save_pytree_npz_atomic(
                        ckpt_path / f"rev_grad_h{j:04d}.npz",
                        hour_grads[j],
                        extra={"loss_h": hour_losses[j]},
                    )
                pending_rev_hours.clear()
                _save_state3d_npz_atomic(
                    ckpt_path / f"rev_state_bar_h{h:04d}.npz",
                    state_bar,
                    extra={"loss_accum": loss_accum, "term_loss": val_term},
                )

    if fwd_ran_full and not resumed_rev:
        total_loss = fwd_total_loss + val_term
    elif all(lh is not None for lh in hour_losses):
        total_loss = jnp.asarray(0.0, dtype=jnp.float64)
        for lh in hour_losses:
            assert lh is not None
            total_loss = total_loss + lh
        total_loss = total_loss + val_term
    else:
        total_loss = loss_accum

    return HourlyAdjointResult(
        loss=total_loss,
        state0_grad=state_bar,
        hour_grads=hour_grads,
        state_final=state_final,
        outputs=outputs,
        ros3_diag_fwd=ros3_diag_fwd,
        ros3_diag_bwd=ros3_diag_bwd,
        ros3_diag_fwd_hours=ros3_diag_fwd_hours,
        ros3_diag_bwd_hours=ros3_diag_bwd_hours,
    )


def run_hourly_hvp(
    hour_step_fn: Callable[..., HourlyStepOutput],
    state0: State3D,
    state0_dot: State3D,
    hour_inputs: Sequence[Any] | Callable[[int], Any],
    hour_input_dots: Sequence[Any] | Callable[[int], Any],
    n_hours: int,
    *,
    hour_static: Sequence[Any] | Callable[[int], Any] | None = None,
    hour_loss_fn: Callable[[HourlyStepOutput, Any], jax.Array] | None = None,
    hour_loss_aux: Sequence[Any] | Callable[[int], Any] | None = None,
    terminal_loss_fn: Callable[[State3D], jax.Array] | None = None,
    jit_hour: bool = True,
    offload_to_host: bool = True,
    keep_outputs: bool = False,
    init_wdep: bool | None = None,
    checkpoint_dir: str | Path | None = None,
    reverse_checkpoint_every: int = 1,
    resume: bool = False,
    checkpoint_meta: Mapping[str, Any] | None = None,
    allow_checkpoint_mismatch: bool = False,
    fail_on_ros3_unfinished: bool = False,
    kernel_cache: dict[str, Any] | None = None,
    checkpoint_segments: int | None = None,
    offload_steps: bool = False,
) -> HourlyHVPResult:
    """Compute exact multi-hour 2nd-order HVP (`jvp(grad)`) with host-CPU or disk checkpointing.

    Mirrors :func:`run_hourly_adjoint` using forward-over-reverse AD:
    1. Forward pass streams `jax.jvp(hour_step_fn)` one hour at a time, staging
       `(state_h, state_dot_h)` on host CPU RAM (default) or atomically to
       `checkpoint_dir` (`fwd_state_h{h:04d}.npz` + `fwd_state_dot_h{h:04d}.npz`).
    2. Reverse pass sweeps `h = n_hours - 1 .. 0`, applying `jax.jvp` to the
       single-hour reverse pullback to accumulate both exact 1st-order gradients
       and exact 2nd-order Hessian-vector products with constant 1-hour GPU VRAM.

    Note: Because the HVP forward tangent trajectory depends on `(state0_dot,
    hour_input_dots)`, primal-only forward checkpoints cannot be reused; resume
    operates only within an HVP run's own `checkpoint_dir`.

    Args:
        hour_step_fn: Callable `(state_h: State3D, hour_input_h) -> HourlyStepOutput`
            (when `hour_static is None`) or
            `(state_h: State3D, hour_input_h, static_h) -> HourlyStepOutput`
            (when `hour_static` is provided).
        state0: Initial 3D prognostic state `State3D`.
        state0_dot: Initial state tangent direction matching `state0` PyTree structure.
        hour_inputs: Sequence or callable `h -> inp_h` supplying each hour's primal controls.
        hour_input_dots: Sequence or callable `h -> inp_dot_h` supplying each hour's tangent.
        n_hours: Number of hours `>= 1` to integrate.
        hour_static: Optional sequence or loader callable `h -> static_h` supplying
            non-differentiated per-hour data (e.g., `Met3D`).
        hour_loss_fn: Optional per-hour scalar loss `(out_h: HourlyStepOutput, aux_h) -> ()`.
        hour_loss_aux: Optional per-hour auxiliary data (sequence or `h -> aux_h`).
        terminal_loss_fn: Optional terminal scalar loss `(state_final: State3D) -> ()`.
        jit_hour: If `True` (default), JIT-compile the forward-JVP and backward-HVP
            single-hour kernels once and reuse across all `n_hours`.
        offload_to_host: If `True` (default), offload hourly `(state_h, state_dot_h)`
            checkpoints and returned per-hour gradients/HVPs to host CPU RAM.
        keep_outputs: If `True`, retain host-offloaded `HourlyStepOutput` for each hour
            (returned as `None` when the forward sweep is resumed/skipped).
        init_wdep: Optional explicit wet-deposition initialization override (`True`/`False`).
        checkpoint_dir: Optional directory for atomic `float64` disk checkpointing of
            forward `(fwd_state_h*.npz, fwd_state_dot_h*.npz)` and reverse
            `(rev_grad_h*.npz, rev_hvp_h*.npz, rev_state_bar_h*.npz, rev_state_bar_dot_h*.npz)`.
        reverse_checkpoint_every: Write reverse carry checkpoints every `K >= 1` reverse
            hours (and always at `h = 0`) when `checkpoint_dir` is set (default `1`).
        resume: If `True` (requires `checkpoint_dir`), resume forward and/or reverse
            sweeps from existing atomic checkpoints in `checkpoint_dir`.
        checkpoint_meta: Optional metadata mapping written to `checkpoint_meta.json` on
            creation and validated on `resume=True`.
        allow_checkpoint_mismatch: If `True`, warn instead of raising `ValueError` when
            `checkpoint_meta.json` mismatches current settings.

    Returns:
        :class:`HourlyHVPResult` containing `loss`, `loss_dot`, `state0_grad`,
        `hour_grads`, `state0_hvp`, `hour_hvps`, `state_final`, `state_final_dot`,
        and optional `outputs`.
    """
    n_h = int(n_hours)
    if n_h < 1:
        raise ValueError(f"n_hours must be >= 1, got {n_hours}")
    if hour_loss_fn is None and terminal_loss_fn is None:
        raise ValueError("Provide at least one of `hour_loss_fn` or `terminal_loss_fn`.")
    rev_ckpt_every = int(reverse_checkpoint_every)
    if rev_ckpt_every < 1:
        raise ValueError(f"reverse_checkpoint_every must be >= 1, got {reverse_checkpoint_every}")

    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if resume and ckpt_path is None:
        raise ValueError("resume=True requires checkpoint_dir to be provided.")
    seg_val = _validate_checkpoint_segments(checkpoint_segments)
    offload_steps_flag = bool(offload_steps)
    if offload_steps_flag and seg_val is not None:
        raise ValueError(
            "Cannot combine offload_steps=True with checkpoint_segments; choose one."
        )

    has_static = hour_static is not None

    def _call_hour(s_in: State3D, u_in: Any, static_in: Any) -> HourlyStepOutput:
        return hour_step_fn(s_in, u_in, static_in) if has_static else hour_step_fn(s_in, u_in)

    cache_sig = ("hvp", offload_steps_flag, seg_val)
    cache_hit = (
        jit_hour
        and kernel_cache is not None
        and "fwd_jvp_exec" in kernel_cache
        and "bwd_hvp_exec" in kernel_cache
        and kernel_cache.get("_cache_sig") in (None, cache_sig)
    )
    step_meta: dict[str, Any] | None = None
    if cache_hit:
        assert kernel_cache is not None
        fwd_jvp_exec = kernel_cache["fwd_jvp_exec"]
        bwd_hvp_exec = kernel_cache["bwd_hvp_exec"]
        if offload_steps_flag:
            step_meta = kernel_cache.get("step_meta")
    elif offload_steps_flag:
        fwd_jvp_exec, bwd_hvp_exec, step_kernels, step_meta = _build_offload_hvp_execs(
            _call_hour, hour_loss_fn, jit_hour=jit_hour
        )
        if kernel_cache is not None:
            kernel_cache["_cache_sig"] = cache_sig
            kernel_cache["fwd_jvp_exec"] = fwd_jvp_exec
            kernel_cache["bwd_hvp_exec"] = bwd_hvp_exec
            kernel_cache["step_kernels"] = step_kernels
            kernel_cache["step_meta"] = step_meta
            kernel_cache.pop("compiled_bwd_hvp", None)
    else:
        def _fwd_hour_jvp(
            s_in: State3D,
            u_in: Any,
            static_in: Any,
            aux_in: Any,
            s_dot_in: State3D,
            u_dot_in: Any,
        ):
            def _fwd(s: State3D, u: Any) -> tuple[HourlyStepOutput, jax.Array]:
                out = _call_hour(s, u, static_in)
                lh = (
                    jnp.asarray(hour_loss_fn(out, aux_in), dtype=jnp.float64)
                    if hour_loss_fn is not None
                    else jnp.asarray(0.0, dtype=jnp.float64)
                )
                return out, lh

            (out_h, loss_h), (out_dot_h, loss_dot_h) = jax.jvp(
                _fwd,
                (s_in, u_in),
                (_sanitize_tangent_tree(s_in, s_dot_in), _sanitize_tangent_tree(u_in, u_dot_in)),
            )
            s_next_dot = _replace_float0_with_zeros(out_h.state_end, out_dot_h.state_end)
            return out_h, loss_h, s_next_dot, loss_dot_h

        def _bwd_hour_hvp(
            s_in: State3D,
            u_in: Any,
            static_in: Any,
            aux_in: Any,
            sb_out: State3D,
            s_dot_in: State3D,
            u_dot_in: Any,
            sb_dot_out: State3D,
        ):
            def _bwd(
                s: State3D, u: Any, sb: State3D
            ) -> tuple[State3D, Any, jax.Array, ROS3StepDiagnostics | None]:
                def _aug_loss(
                    s_a: State3D, u_a: Any
                ) -> tuple[jax.Array, tuple[jax.Array, ROS3StepDiagnostics | None]]:
                    if seg_val is not None:
                        with _run_3d_hour_context(
                            _Run3DHourContext(mode="normal", checkpoint_segments=seg_val)
                        ):
                            out = _call_hour(s_a, u_a, static_in)
                    else:
                        out = _call_hour(s_a, u_a, static_in)
                    lh = (
                        jnp.asarray(hour_loss_fn(out, aux_in), dtype=jnp.float64)
                        if hour_loss_fn is not None
                        else jnp.asarray(0.0, dtype=jnp.float64)
                    )
                    return lh + _float_vdot(out.state_end, sb), (lh, out.ros3_diag)

                (_, (lh_val, bwd_diag)), (s_bar, u_bar) = jax.value_and_grad(
                    _aug_loss, argnums=(0, 1), has_aux=True, allow_int=True
                )(s, u)
                return (
                    _replace_float0_with_zeros(s, s_bar),
                    _replace_float0_with_zeros(u, u_bar),
                    lh_val,
                    bwd_diag,
                )

            (s_bar, u_bar, lh_val, bwd_diag), (s_hvp_raw, u_hvp_raw, lh_dot_val, _) = jax.jvp(
                _bwd,
                (s_in, u_in, sb_out),
                (
                    _sanitize_tangent_tree(s_in, s_dot_in),
                    _sanitize_tangent_tree(u_in, u_dot_in),
                    _sanitize_tangent_tree(sb_out, sb_dot_out),
                ),
            )
            return (
                s_bar,
                u_bar,
                _replace_float0_with_zeros(s_in, s_hvp_raw),
                _replace_float0_with_zeros(u_in, u_hvp_raw),
                lh_val,
                lh_dot_val,
                bwd_diag,
            )

        fwd_jvp_exec = jax.jit(_fwd_hour_jvp) if jit_hour else _fwd_hour_jvp
        bwd_hvp_exec = jax.jit(_bwd_hour_hvp) if jit_hour else _bwd_hour_hvp
        if jit_hour and kernel_cache is not None:
            kernel_cache["_cache_sig"] = cache_sig
            kernel_cache["fwd_jvp_exec"] = fwd_jvp_exec
            kernel_cache["bwd_hvp_exec"] = bwd_hvp_exec
            kernel_cache.pop("compiled_bwd_hvp", None)
            kernel_cache.pop("step_kernels", None)
            kernel_cache.pop("step_meta", None)

    # Validate / initialize checkpoint metadata
    meta_payload = dict(checkpoint_meta or {})
    meta_payload["n_hours"] = n_h
    if ckpt_path is not None:
        ckpt_path.mkdir(parents=True, exist_ok=True)
        ckpt_meta_file = ckpt_path / "checkpoint_meta.json"
        if resume and ckpt_meta_file.is_file():
            _validate_checkpoint_meta(
                ckpt_meta_file,
                meta_payload,
                n_hours=n_h,
                allow_mismatch=allow_checkpoint_mismatch,
                label="checkpoint_dir",
                require_all_expected=True,
                require_meta_file=True,
            )
        elif resume and _has_existing_checkpoint_files(ckpt_path, include_forward=True):
            _validate_checkpoint_meta(
                ckpt_meta_file,
                meta_payload,
                n_hours=n_h,
                allow_mismatch=allow_checkpoint_mismatch,
                label="checkpoint_dir",
                require_all_expected=True,
                require_meta_file=True,
            )
            _atomic_write_json(ckpt_meta_file, meta_payload)
        else:
            if not resume:
                _cleanup_stale_checkpoint_files(ckpt_path, include_forward=True)
            _atomic_write_json(ckpt_meta_file, meta_payload)

    # 1. Forward tangent sweep (host RAM or disk checkpoints)
    saved_states: list[Any] = []
    saved_state_dots: list[Any] = []
    outputs: list[HourlyStepOutput] | None = [] if keep_outputs else None
    fwd_total_loss = jnp.asarray(0.0, dtype=jnp.float64)
    fwd_total_loss_dot = jnp.asarray(0.0, dtype=jnp.float64)
    fwd_ran_full = False
    ros3_diag_fwd: ROS3StepDiagnostics | None = None
    ros3_diag_bwd: ROS3StepDiagnostics | None = None
    ros3_diag_fwd_hours = 0
    ros3_diag_bwd_hours = 0
    used_resumed_fwd = False

    def _abort_if_ros3_unfinished(
        diag_acc: ROS3StepDiagnostics | None,
        diag_inc: ROS3StepDiagnostics | None,
        *,
        phase: str,
        hour: int | None = None,
    ) -> None:
        if (
            fail_on_ros3_unfinished
            and diag_inc is not None
            and int(diag_inc.unfinished_cells) > 0
        ):
            _mark_checkpoint_aborted(ckpt_path, reason=f"ros3_unfinished_{phase}")
            hr_lbl = f" at hour {hour}" if hour is not None else ""
            diag_out = diag_acc if diag_acc is not None else diag_inc
            raise ROS3UnfinishedError(
                f"ROS3 exhausted max_steps in {int(diag_inc.unfinished_cells)} (step, cell) "
                f"evaluation(s) (max_shortfall={float(diag_inc.max_shortfall_s):.3f}s) "
                f"during the HVP {phase} sweep{hr_lbl}; aborting.",
                ros3_diag=diag_out,
            )

    if ckpt_path is not None:
        fwd_existing = 0
        if resume:
            while (
                fwd_existing <= n_h
                and (ckpt_path / f"fwd_state_h{fwd_existing:04d}.npz").is_file()
                and (ckpt_path / f"fwd_state_dot_h{fwd_existing:04d}.npz").is_file()
            ):
                fwd_existing += 1

        if resume and fwd_existing == n_h + 1:
            used_resumed_fwd = True
            state_final = _load_state3d_npz(
                ckpt_path / f"fwd_state_h{n_h:04d}.npz", to_device=True
            )
            state_final_dot = _load_state3d_npz(
                ckpt_path / f"fwd_state_dot_h{n_h:04d}.npz", to_device=True
            )
            for h in range(n_h):
                sidecar = _load_ros3_diag_npz(ckpt_path / f"fwd_ros3_diag_h{h:04d}.npz")
                if sidecar is not None:
                    ros3_diag_fwd_hours += 1
                    ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, sidecar)
            outputs = None
        else:
            if resume and fwd_existing > 0:
                start_idx = fwd_existing - 1
                if start_idx > 0:
                    used_resumed_fwd = True
                state_cur = _load_state3d_npz(
                    ckpt_path / f"fwd_state_h{start_idx:04d}.npz", to_device=True
                )
                state_dot_cur = _load_state3d_npz(
                    ckpt_path / f"fwd_state_dot_h{start_idx:04d}.npz", to_device=True
                )
                for h in range(start_idx):
                    sidecar = _load_ros3_diag_npz(ckpt_path / f"fwd_ros3_diag_h{h:04d}.npz")
                    if sidecar is not None:
                        ros3_diag_fwd_hours += 1
                        ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, sidecar)
                outputs = None
            else:
                start_idx = 0
                state_cur = _normalize_state3d(state0, init_wdep=(init_wdep is True))
                state_dot_cur = _replace_float0_with_zeros(
                    state_cur, _normalize_state3d(state0_dot, init_wdep=(init_wdep is True))
                )

            for h in range(start_idx, n_h):
                inp_h = _fetch_hour_item(hour_inputs, h)
                inp_dot_h = _fetch_hour_item(hour_input_dots, h)
                static_h = _fetch_hour_item(hour_static, h) if has_static else None
                if (
                    h == 0
                    and init_wdep is None
                    and state_cur.wdep is None
                    and _tree_has_cloud_met(static_h)
                ):
                    state_cur = _normalize_state3d(state_cur, init_wdep=True)
                    state_dot_cur = _replace_float0_with_zeros(
                        state_cur, _normalize_state3d(state_dot_cur, init_wdep=True)
                    )
                if h == 0 and (
                    not (ckpt_path / "fwd_state_h0000.npz").is_file()
                    or not (ckpt_path / "fwd_state_dot_h0000.npz").is_file()
                ):
                    _save_state3d_npz_atomic(ckpt_path / "fwd_state_h0000.npz", state_cur)
                    _save_state3d_npz_atomic(ckpt_path / "fwd_state_dot_h0000.npz", state_dot_cur)
                aux_h = (
                    _fetch_hour_item(hour_loss_aux, h)
                    if hour_loss_aux is not None
                    else jnp.asarray(h, dtype=jnp.int32)
                )
                out_h, loss_h, state_dot_cur, loss_dot_h = fwd_jvp_exec(
                    state_cur, inp_h, static_h, aux_h, state_dot_cur, inp_dot_h
                )
                if out_h.ros3_diag is not None:
                    ros3_diag_fwd_hours += 1
                    ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, out_h.ros3_diag)
                _abort_if_ros3_unfinished(ros3_diag_fwd, out_h.ros3_diag, phase="forward", hour=h)
                if start_idx == 0:
                    fwd_total_loss = fwd_total_loss + loss_h
                    fwd_total_loss_dot = fwd_total_loss_dot + loss_dot_h
                state_cur = out_h.state_end
                # Write ROS3 sidecar BEFORE fwd_state so a crash cannot leave a state without its sidecar
                if out_h.ros3_diag is not None:
                    _save_ros3_diag_npz_atomic(
                        ckpt_path / f"fwd_ros3_diag_h{h:04d}.npz", out_h.ros3_diag
                    )
                _save_state3d_npz_atomic(ckpt_path / f"fwd_state_h{h + 1:04d}.npz", state_cur)
                _save_state3d_npz_atomic(
                    ckpt_path / f"fwd_state_dot_h{h + 1:04d}.npz", state_dot_cur
                )
                if outputs is not None:
                    outputs.append(_to_host_tree(out_h) if offload_to_host else out_h)
            state_final = state_cur
            state_final_dot = state_dot_cur
            fwd_ran_full = start_idx == 0
    else:
        state_cur = _normalize_state3d(state0, init_wdep=(init_wdep is True))
        state_dot_cur = _replace_float0_with_zeros(
            state_cur, _normalize_state3d(state0_dot, init_wdep=(init_wdep is True))
        )
        for h in range(n_h):
            inp_h = _fetch_hour_item(hour_inputs, h)
            inp_dot_h = _fetch_hour_item(hour_input_dots, h)
            static_h = _fetch_hour_item(hour_static, h) if has_static else None
            if h == 0 and init_wdep is None and state_cur.wdep is None and _tree_has_cloud_met(static_h):
                # Auto-initialize zero wetdep on primal & tangent before hour 0 (single JIT compile).
                state_cur = _normalize_state3d(state_cur, init_wdep=True)
                state_dot_cur = _replace_float0_with_zeros(
                    state_cur, _normalize_state3d(state_dot_cur, init_wdep=True)
                )
            saved_states.append(_to_host_tree(state_cur) if offload_to_host else state_cur)
            saved_state_dots.append(_to_host_tree(state_dot_cur) if offload_to_host else state_dot_cur)
            aux_h = (
                _fetch_hour_item(hour_loss_aux, h)
                if hour_loss_aux is not None
                else jnp.asarray(h, dtype=jnp.int32)
            )
            out_h, loss_h, state_dot_cur, loss_dot_h = fwd_jvp_exec(
                state_cur, inp_h, static_h, aux_h, state_dot_cur, inp_dot_h
            )
            if out_h.ros3_diag is not None:
                ros3_diag_fwd_hours += 1
                ros3_diag_fwd = _merge_opt_ros3_step_diagnostics(ros3_diag_fwd, out_h.ros3_diag)
            _abort_if_ros3_unfinished(ros3_diag_fwd, out_h.ros3_diag, phase="forward", hour=h)
            fwd_total_loss = fwd_total_loss + loss_h
            fwd_total_loss_dot = fwd_total_loss_dot + loss_dot_h
            state_cur = out_h.state_end
            if outputs is not None:
                outputs.append(_to_host_tree(out_h) if offload_to_host else out_h)
        state_final = state_cur
        state_final_dot = state_dot_cur
        fwd_ran_full = True

    # Also enforce fail-fast on aggregated diagnostics loaded from resumed forward checkpoints
    _abort_if_ros3_unfinished(ros3_diag_fwd, ros3_diag_fwd, phase="forward")
    if ros3_diag_fwd_hours < n_h:
        cov_msg = (
            f"Incomplete forward ROS3 diagnostic coverage ({ros3_diag_fwd_hours}/{n_h} hours); "
            "resumed checkpoints are missing fwd_ros3_diag_h*.npz sidecars or "
            "hour_step_fn omitted ros3_diag."
        )
        if fail_on_ros3_unfinished:
            raise RuntimeError(
                f"{cov_msg} Cannot satisfy fail_on_ros3_unfinished=True without full coverage."
            )
        if used_resumed_fwd:
            warnings.warn(cov_msg, UserWarning, stacklevel=2)

    # 2. Terminal boundary cotangent + tangent cotangent (or resume from reverse checkpoint)
    hour_grads: list[Any] = [None] * n_h
    hour_hvps: list[Any] = [None] * n_h
    hour_losses: list[jax.Array | None] = [None] * n_h
    hour_loss_dots: list[jax.Array | None] = [None] * n_h
    rev_start_h = n_h - 1
    resumed_rev = False

    if resume and ckpt_path is not None:
        resumed_h: int | None = None
        for cand_h in range(n_h):
            bar_file = ckpt_path / f"rev_state_bar_h{cand_h:04d}.npz"
            bar_dot_file = ckpt_path / f"rev_state_bar_dot_h{cand_h:04d}.npz"
            if (
                bar_file.is_file()
                and bar_dot_file.is_file()
                and all(
                    (ckpt_path / f"rev_grad_h{j:04d}.npz").is_file()
                    and (ckpt_path / f"rev_hvp_h{j:04d}.npz").is_file()
                    for j in range(cand_h, n_h)
                )
            ):
                resumed_h = cand_h
                break

        if resumed_h is not None:
            state_bar, bar_extras = _load_state3d_with_extras_npz(
                ckpt_path / f"rev_state_bar_h{resumed_h:04d}.npz",
                to_device=True,
                extra_keys=("loss_accum", "term_loss"),
            )
            state_bar_dot, bar_dot_extras = _load_state3d_with_extras_npz(
                ckpt_path / f"rev_state_bar_dot_h{resumed_h:04d}.npz",
                to_device=True,
                extra_keys=("loss_dot_accum", "term_loss_dot"),
            )
            loss_accum = jnp.asarray(
                bar_extras.get("loss_accum", np.asarray(0.0, dtype=np.float64)),
                dtype=jnp.float64,
            )
            val_term = jnp.asarray(
                bar_extras.get("term_loss", np.asarray(0.0, dtype=np.float64)),
                dtype=jnp.float64,
            )
            loss_dot_accum = jnp.asarray(
                bar_dot_extras.get("loss_dot_accum", np.asarray(0.0, dtype=np.float64)),
                dtype=jnp.float64,
            )
            val_term_dot = jnp.asarray(
                bar_dot_extras.get("term_loss_dot", np.asarray(0.0, dtype=np.float64)),
                dtype=jnp.float64,
            )
            for j in range(resumed_h, n_h):
                template_u = _fetch_hour_item(hour_inputs, j)
                g_j, g_extras = _load_pytree_with_extras_npz(
                    ckpt_path / f"rev_grad_h{j:04d}.npz",
                    template_u,
                    to_device=(not offload_to_host),
                    extra_keys=("loss_h",),
                )
                hvp_j, hvp_extras = _load_pytree_with_extras_npz(
                    ckpt_path / f"rev_hvp_h{j:04d}.npz",
                    template_u,
                    to_device=(not offload_to_host),
                    extra_keys=("loss_dot_h",),
                )
                hour_grads[j] = g_j
                hour_hvps[j] = hvp_j
                if "loss_h" in g_extras:
                    hour_losses[j] = jnp.asarray(g_extras["loss_h"], dtype=jnp.float64)
                if "loss_dot_h" in hvp_extras:
                    hour_loss_dots[j] = jnp.asarray(hvp_extras["loss_dot_h"], dtype=jnp.float64)
            rev_start_h = resumed_h - 1
            resumed_rev = True

    if not resumed_rev:
        if terminal_loss_fn is not None:
            def _term_vg(st: State3D) -> tuple[jax.Array, State3D]:
                v, g = jax.value_and_grad(terminal_loss_fn, allow_int=True)(st)
                return jnp.asarray(v, dtype=jnp.float64), _replace_float0_with_zeros(st, g)

            (val_term, state_bar), (val_term_dot, state_bar_dot_raw) = jax.jvp(
                _term_vg,
                (state_final,),
                (_sanitize_tangent_tree(state_final, state_final_dot),),
            )
            val_term = jnp.asarray(val_term, dtype=jnp.float64)
            val_term_dot = jnp.asarray(val_term_dot, dtype=jnp.float64)
            state_bar_dot = _replace_float0_with_zeros(state_final, state_bar_dot_raw)
        else:
            val_term = jnp.asarray(0.0, dtype=jnp.float64)
            val_term_dot = jnp.asarray(0.0, dtype=jnp.float64)
            state_bar = _zeros_like_tree(state_final)
            state_bar_dot = _zeros_like_tree(state_final)
        loss_accum = val_term
        loss_dot_accum = val_term_dot

    # Release forward-pass device arrays (and executable when not caching kernels) before the first reverse hour
    if rev_start_h >= 0:
        state0 = None  # type: ignore[assignment]
        state0_dot = None  # type: ignore[assignment]
        state_cur = None  # type: ignore[assignment]
        state_dot_cur = None  # type: ignore[assignment]
        out_h = None  # type: ignore[assignment]
        static_h = None  # type: ignore[assignment]
        inp_h = None  # type: ignore[assignment]
        inp_dot_h = None  # type: ignore[assignment]
        aux_h = None  # type: ignore[assignment]
        loss_h = None  # type: ignore[assignment]
        loss_dot_h = None  # type: ignore[assignment]
        if offload_to_host:
            state_final = _to_host_tree(state_final)
            state_final_dot = _to_host_tree(state_final_dot)
        if kernel_cache is None:
            if jit_hour and hasattr(fwd_jvp_exec, "clear_cache"):
                fwd_jvp_exec.clear_cache()
            fwd_jvp_exec = None  # type: ignore[assignment]
        gc.collect()
        _log_pre_reverse_memory("hvp")

    # 3. Reverse HVP sweep h = rev_start_h .. 0
    compiled_bwd_hvp: Any | None = (
        kernel_cache.get("compiled_bwd_hvp")
        if (jit_hour and not offload_steps_flag and kernel_cache is not None)
        else None
    )
    checked_rev_mem = False
    if offload_steps_flag and step_meta is not None:
        step_meta["checked_bwd_step_mem"] = False
    pending_rev_hours: list[int] = []
    for h in range(rev_start_h, -1, -1):
        t_rev_h0 = time.perf_counter()
        if ckpt_path is not None:
            s_h = _load_state3d_npz(ckpt_path / f"fwd_state_h{h:04d}.npz", to_device=True)
            s_dot_h = _load_state3d_npz(ckpt_path / f"fwd_state_dot_h{h:04d}.npz", to_device=True)
        else:
            s_h = _from_host_tree(saved_states[h]) if offload_to_host else saved_states[h]
            s_dot_h = _from_host_tree(saved_state_dots[h]) if offload_to_host else saved_state_dots[h]
            saved_states[h] = None
            saved_state_dots[h] = None
        inp_h = _fetch_hour_item(hour_inputs, h)
        inp_dot_h = _fetch_hour_item(hour_input_dots, h)
        static_h = _fetch_hour_item(hour_static, h) if has_static else None
        aux_h = (
            _fetch_hour_item(hour_loss_aux, h)
            if hour_loss_aux is not None
            else jnp.asarray(h, dtype=jnp.int32)
        )
        if jit_hour and not offload_steps_flag:
            if compiled_bwd_hvp is None:
                compiled_bwd_hvp = bwd_hvp_exec.lower(
                    s_h, inp_h, static_h, aux_h, state_bar, s_dot_h, inp_dot_h, state_bar_dot
                ).compile()
                _check_compiled_reverse_memory(compiled_bwd_hvp, mode="hvp")
                checked_rev_mem = True
                if kernel_cache is not None:
                    kernel_cache["compiled_bwd_hvp"] = compiled_bwd_hvp
            elif not checked_rev_mem:
                _check_compiled_reverse_memory(compiled_bwd_hvp, mode="hvp")
                checked_rev_mem = True
            state_bar, u_bar_h, state_bar_dot, u_hvp_h, lh_val, lh_dot_val, bwd_diag_h = (
                compiled_bwd_hvp(
                    s_h, inp_h, static_h, aux_h, state_bar, s_dot_h, inp_dot_h, state_bar_dot
                )
            )
        else:
            state_bar, u_bar_h, state_bar_dot, u_hvp_h, lh_val, lh_dot_val, bwd_diag_h = (
                bwd_hvp_exec(
                    s_h, inp_h, static_h, aux_h, state_bar, s_dot_h, inp_dot_h, state_bar_dot
                )
            )
        jax.block_until_ready((state_bar, u_bar_h, state_bar_dot, u_hvp_h, lh_val, lh_dot_val))
        rev_wall_s = time.perf_counter() - t_rev_h0
        print(_format_reverse_hour_telemetry("hvp", h, rev_wall_s), flush=True)
        if bwd_diag_h is not None:
            ros3_diag_bwd_hours += 1
            ros3_diag_bwd = _merge_opt_ros3_step_diagnostics(ros3_diag_bwd, bwd_diag_h)
        _abort_if_ros3_unfinished(ros3_diag_bwd, bwd_diag_h, phase="reverse", hour=h)
        hour_grads[h] = _to_host_tree(u_bar_h) if offload_to_host else u_bar_h
        hour_hvps[h] = _to_host_tree(u_hvp_h) if offload_to_host else u_hvp_h
        hour_losses[h] = lh_val
        hour_loss_dots[h] = lh_dot_val
        loss_accum = loss_accum + lh_val
        loss_dot_accum = loss_dot_accum + lh_dot_val

        if ckpt_path is not None:
            pending_rev_hours.append(h)
            rev_done = n_h - h
            if (rev_done % rev_ckpt_every == 0) or (h == 0):
                for j in pending_rev_hours:
                    _save_pytree_npz_atomic(
                        ckpt_path / f"rev_grad_h{j:04d}.npz",
                        hour_grads[j],
                        extra={"loss_h": hour_losses[j]},
                    )
                    _save_pytree_npz_atomic(
                        ckpt_path / f"rev_hvp_h{j:04d}.npz",
                        hour_hvps[j],
                        extra={"loss_dot_h": hour_loss_dots[j]},
                    )
                pending_rev_hours.clear()
                _save_state3d_npz_atomic(
                    ckpt_path / f"rev_state_bar_h{h:04d}.npz",
                    state_bar,
                    extra={"loss_accum": loss_accum, "term_loss": val_term},
                )
                _save_state3d_npz_atomic(
                    ckpt_path / f"rev_state_bar_dot_h{h:04d}.npz",
                    state_bar_dot,
                    extra={"loss_dot_accum": loss_dot_accum, "term_loss_dot": val_term_dot},
                )

    if fwd_ran_full and not resumed_rev:
        total_loss = fwd_total_loss + val_term
        total_loss_dot = fwd_total_loss_dot + val_term_dot
    else:
        if all(lh is not None for lh in hour_losses):
            total_loss = jnp.asarray(0.0, dtype=jnp.float64)
            for lh in hour_losses:
                assert lh is not None
                total_loss = total_loss + lh
            total_loss = total_loss + val_term
        else:
            total_loss = loss_accum
        if all(ld is not None for ld in hour_loss_dots):
            total_loss_dot = jnp.asarray(0.0, dtype=jnp.float64)
            for ld in hour_loss_dots:
                assert ld is not None
                total_loss_dot = total_loss_dot + ld
            total_loss_dot = total_loss_dot + val_term_dot
        else:
            total_loss_dot = loss_dot_accum

    return HourlyHVPResult(
        loss=total_loss,
        loss_dot=total_loss_dot,
        state0_grad=state_bar,
        hour_grads=hour_grads,
        state0_hvp=state_bar_dot,
        hour_hvps=hour_hvps,
        state_final=state_final,
        state_final_dot=state_final_dot,
        outputs=outputs,
        ros3_diag_fwd=ros3_diag_fwd,
        ros3_diag_bwd=ros3_diag_bwd,
        ros3_diag_fwd_hours=ros3_diag_fwd_hours,
        ros3_diag_bwd_hours=ros3_diag_bwd_hours,
    )
