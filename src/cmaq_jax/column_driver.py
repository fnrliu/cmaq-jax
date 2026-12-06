"""1D Atmospheric Column MVP Driver coupling CMAQ ACM2 VDIFF and CB6r5 ROS3 chemistry.

Couples the verified vertical turbulent diffusion operator (`vdiff_step`, seconds)
and gas-phase chemistry operator (`chem_step`, minutes) via operator splitting
inside a `jax.lax.scan` loop with per-sync-step `jax.checkpoint` rematerialization.

Vertical indexing follows CMAQ's bottom-up convention:
- Layer `0` is the surface layer.
- Layer `nz - 1` is the model top (zero-flux top boundary condition).

Time-unit boundary:
- `column_step` and `run_column_trajectory` take `dt_sec` in **seconds** `[s]`,
  matching `vdiff_step` (`kz` `[m^2 s^-1]`, `vd` `[m s^-1]`, `emis` `[ppmV s^-1]`).
- `chem_column_step` converts `dt_min = dt_sec / 60.0` `[min]` before invoking
  `chem_step` (`rj` `[min^-1]`, `het` `[CMAQ native / min]`).
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp

from .box import chem_step
from .kinetics import KineticsTable
from .rates import RateTable
from .solvers.ros3 import ROS3Config
from .solvers.sparse_lu import SparseLUPattern
from .state import ColumnMet, ColumnState
from .vdiff import vdiff_step

SplittingScheme = Literal["strang", "sequential"]


def chem_column_step(
    rtab: RateTable,
    ktab: KineticsTable,
    conc: jax.Array,
    met: ColumnMet,
    dt_sec: float | jax.Array,
    *,
    config: ROS3Config = ROS3Config(),
    sparse_pattern: SparseLUPattern | None = None,
) -> jax.Array:
    """Advance gas-phase chemistry across all `nz` layers of a 1D column.

    Vectorizes `chem_step` over the vertical axis via `jax.vmap` and converts
    the synchronization interval from seconds `[s]` to minutes `[min]`.

    Args:
        rtab: Compiled `RateTable` for the chemical mechanism.
        ktab: Compiled `KineticsTable` for the chemical mechanism.
        conc: Gas-phase mixing ratios, shape `(nz, n_spc)` `[ppmV]`.
        met: Single-step `ColumnMet` containing layer-wise chemistry inputs:
            - `met.temp`: Air temperature, shape `(nz,)` `[K]`.
            - `met.pres`: Air pressure, shape `(nz,)` `[atm]`.
            - `met.h2o`: Water vapor mixing ratio, shape `(nz,)` `[ppmV]`.
            - `met.rj`: Photolysis rates, shape `(nz, n_photab)` `[min^-1]`.
            - `met.het`: Heterogeneous rates, shape `(nz, n_hetero)` `[CMAQ native / min]`.
            - `met.seawater`: Open-ocean fraction, shape `(nz,)` `[dimensionless]`.
            - `met.lsunlight`: Daytime photolysis mask, shape `(nz,)` `[bool]`.
        dt_sec: Chemistry integration interval, shape `()` `[s]`.
        config: `ROS3Config` tolerances and step bounds.
        sparse_pattern: Optional `SparseLUPattern` for Markowitz sparse LU
            (if `None`, uses dense LU).

    Returns:
        Updated gas-phase mixing ratios `conc_next`, shape `(nz, n_spc)` `[ppmV]`.
    """
    dt_min = jnp.asarray(dt_sec, dtype=jnp.float64) / 60.0

    def _cell_chem(
        c: jax.Array,
        t: jax.Array,
        p: jax.Array,
        w: jax.Array,
        j: jax.Array,
        h: jax.Array,
        sw: jax.Array,
        sun: jax.Array,
    ) -> jax.Array:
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
        )

    return jax.vmap(_cell_chem)(
        jnp.asarray(conc, dtype=jnp.float64),
        jnp.asarray(met.temp, dtype=jnp.float64),
        jnp.asarray(met.pres, dtype=jnp.float64),
        jnp.asarray(met.h2o, dtype=jnp.float64),
        jnp.asarray(met.rj, dtype=jnp.float64),
        jnp.asarray(met.het, dtype=jnp.float64),
        jnp.asarray(met.seawater, dtype=jnp.float64),
        jnp.asarray(met.lsunlight, dtype=jnp.bool_),
    )


def column_step(
    rtab: RateTable,
    ktab: KineticsTable,
    state: ColumnState,
    met: ColumnMet,
    dt_sec: float | jax.Array,
    *,
    splitting: SplittingScheme = "strang",
    ros3_config: ROS3Config = ROS3Config(),
    sparse_pattern: SparseLUPattern | None = None,
    vdiff_max_substeps: int = 1024,
    vdiff_n_substeps: int | None = None,
    dd_conv: jax.Array | None = None,
    dens1: jax.Array | float | None = None,
) -> ColumnState:
    """Advance a 1D atmospheric column by one synchronization step `dt_sec`.

    Couples ACM2 vertical turbulent diffusion / emissions / dry deposition
    (`vdiff_step`) with CB6r5 ROS3 gas-phase chemistry (`chem_column_step`):
    - `splitting="strang"` (default): 2nd-order symmetric Strang splitting
      `VDIFF(dt_sec / 2) -> CHEM(dt_sec) -> VDIFF(dt_sec / 2)`.
    - `splitting="sequential"`: 1st-order CMAQ `sciproc.F` Lie splitting
      `VDIFF(dt_sec) -> CHEM(dt_sec)`.

    Args:
        rtab: Compiled `RateTable` for the chemical mechanism.
        ktab: Compiled `KineticsTable` for the chemical mechanism.
        state: Input prognostic column state:
            - `state.conc`: Gas mixing ratios, shape `(nz, n_spc)` `[ppmV]`.
            - `state.ddep`: Accumulated dry deposition, shape `(n_spc,)`,
              in `[ppmV * m]` (when `dd_conv is None`) or `[kg ha^-1]`.
        met: Single-step `ColumnMet` containing vertical grid `(zf, zh)` `[m]`,
            eddy diffusivity `kz` `[m^2 s^-1]`, PBL parameters `(pbl [m], hol [-],
            convct [bool], lcbl [int32])`, atmospheric state `(temp [K], pres [atm],
            h2o [ppmV], seawater [-], lsunlight [bool])`, chemistry rates
            `(rj [min^-1], het [CMAQ native / min])`, dry deposition velocity
            `vd` `(n_spc,)` `[m s^-1]`, and emissions `emis` `(n_spc,)` or
            `(desid_lays, n_spc)` `[ppmV s^-1]`.
        dt_sec: Synchronization time step, shape `()` `[s]`.
        splitting: Operator-splitting scheme (`"strang"` or `"sequential"`).
        ros3_config: `ROS3Config` tolerances and step bounds for chemistry.
        sparse_pattern: Optional `SparseLUPattern` for Markowitz sparse LU.
        vdiff_max_substeps: Static upper bound on adaptive ACM2 substeps per
            `vdiff_step` call.
        vdiff_n_substeps: Optional fixed static ACM2 substep count per
            `vdiff_step` call for smooth gradients across CFL boundaries.
        dd_conv: Optional CMAQ dry-deposition conversion factor, shape `(n_spc,)`
            `[kg ha^-1 / (ppmV * m * kg m^-3)]`.
        dens1: Optional layer-1 air mass density, shape `()` `[kg m^-3]`.

    Returns:
        Updated `ColumnState` with:
            - `conc`: Updated gas mixing ratios, shape `(nz, n_spc)` `[ppmV]`.
            - `ddep`: Updated accumulated dry deposition, shape `(n_spc,)`
              `[ppmV * m]` (when `dd_conv is None`) or `[kg ha^-1]`.
    """
    if splitting not in ("strang", "sequential"):
        raise ValueError(
            f"Unsupported splitting={splitting!r}; expected 'strang' or 'sequential'."
        )

    dt_sec_arr = jnp.asarray(dt_sec, dtype=jnp.float64)

    if splitting == "strang":
        half_dt = 0.5 * dt_sec_arr
        state_pre = vdiff_step(
            state,
            met,
            half_dt,
            max_substeps=vdiff_max_substeps,
            n_substeps=vdiff_n_substeps,
            dd_conv=dd_conv,
            dens1=dens1,
        )
        conc_chem = chem_column_step(
            rtab,
            ktab,
            state_pre.conc,
            met,
            dt_sec_arr,
            config=ros3_config,
            sparse_pattern=sparse_pattern,
        )
        state_mid = ColumnState(conc=conc_chem, ddep=state_pre.ddep)
        return vdiff_step(
            state_mid,
            met,
            half_dt,
            max_substeps=vdiff_max_substeps,
            n_substeps=vdiff_n_substeps,
            dd_conv=dd_conv,
            dens1=dens1,
        )

    state_diff = vdiff_step(
        state,
        met,
        dt_sec_arr,
        max_substeps=vdiff_max_substeps,
        n_substeps=vdiff_n_substeps,
        dd_conv=dd_conv,
        dens1=dens1,
    )
    conc_chem = chem_column_step(
        rtab,
        ktab,
        state_diff.conc,
        met,
        dt_sec_arr,
        config=ros3_config,
        sparse_pattern=sparse_pattern,
    )
    return ColumnState(conc=conc_chem, ddep=state_diff.ddep)


def run_column_trajectory(
    rtab: RateTable,
    ktab: KineticsTable,
    state0: ColumnState,
    met_seq: ColumnMet,
    dt_sec: float | jax.Array,
    *,
    splitting: SplittingScheme = "strang",
    ros3_config: ROS3Config = ROS3Config(),
    sparse_pattern: SparseLUPattern | None = None,
    vdiff_max_substeps: int = 1024,
    vdiff_n_substeps: int | None = None,
    dd_conv: jax.Array | None = None,
    dens1: jax.Array | float | None = None,
) -> ColumnState:
    """Integrate a 1D atmospheric column trajectory via checkpointed `jax.lax.scan`.

    Each synchronization step is wrapped in `jax.checkpoint` so reverse-mode
    differentiation (`jax.grad`) rematerializes internal ROS3 and ACM2 states
    per sync step instead of retaining all intermediate activations in memory.

    Args:
        rtab: Compiled `RateTable` for the chemical mechanism.
        ktab: Compiled `KineticsTable` for the chemical mechanism.
        state0: Initial prognostic column state:
            - `state0.conc`: Initial gas mixing ratios, shape `(nz, n_spc)` `[ppmV]`.
            - `state0.ddep`: Initial accumulated dry deposition, shape `(n_spc,)`
              `[ppmV * m]` (or `[kg ha^-1]` when `dd_conv` is supplied).
        met_seq: Time-stacked `ColumnMet` PyTree with leading axis `n_steps`:
            - `zf`, `zh`, `kz`, `temp`, `pres`, `h2o`, `seawater`, `lsunlight`:
              shape `(n_steps, nz)` in `[m], [m], [m^2 s^-1], [K], [atm], [ppmV], [-], [bool]`.
            - `pbl`, `hol`, `convct`, `lcbl`:
              shape `(n_steps,)` in `[m], [-], [bool], [int32]`.
            - `rj`: shape `(n_steps, nz, n_photab)` `[min^-1]`.
            - `het`: shape `(n_steps, nz, n_hetero)` `[CMAQ native / min]`.
            - `vd`: shape `(n_steps, n_spc)` `[m s^-1]`.
            - `emis`: shape `(n_steps, n_spc)` or `(n_steps, desid_lays, n_spc)` `[ppmV s^-1]`.
        dt_sec: Constant synchronization time step, shape `()` `[s]`.
        splitting: Operator-splitting scheme (`"strang"` or `"sequential"`).
        ros3_config: `ROS3Config` tolerances and step bounds for chemistry.
        sparse_pattern: Optional `SparseLUPattern` for Markowitz sparse LU.
        vdiff_max_substeps: Static upper bound on adaptive ACM2 substeps per
            `vdiff_step` call.
        vdiff_n_substeps: Optional fixed static ACM2 substep count per
            `vdiff_step` call.
        dd_conv: Optional CMAQ dry-deposition conversion factor, shape `(n_spc,)`
            `[kg ha^-1 / (ppmV * m * kg m^-3)]`.
        dens1: Optional layer-1 air mass density `[kg m^-3]`, either scalar `()`
            (constant across steps) or 1D `(n_steps,)` (per-step).

    Returns:
        `ColumnState` trajectory including `state0` at index `0`:
            - `conc`: Gas mixing ratio history, shape `(n_steps + 1, nz, n_spc)` `[ppmV]`.
            - `ddep`: Cumulative dry deposition history, shape `(n_steps + 1, n_spc)`
              `[ppmV * m]` (when `dd_conv is None`) or `[kg ha^-1]`.
    """
    if splitting not in ("strang", "sequential"):
        raise ValueError(
            f"Unsupported splitting={splitting!r}; expected 'strang' or 'sequential'."
        )

    state_init = ColumnState(
        conc=jnp.asarray(state0.conc, dtype=jnp.float64),
        ddep=jnp.asarray(state0.ddep, dtype=jnp.float64),
    )

    dens1_is_seq = (
        dens1 is not None and jnp.asarray(dens1, dtype=jnp.float64).ndim == 1
    )

    if dens1_is_seq:
        dens1_seq = jnp.asarray(dens1, dtype=jnp.float64)

        @jax.checkpoint
        def _scan_step(
            carry: ColumnState,
            step_in: tuple[ColumnMet, jax.Array],
        ) -> tuple[ColumnState, ColumnState]:
            met_t, dens1_t = step_in
            next_state = column_step(
                rtab,
                ktab,
                carry,
                met_t,
                dt_sec,
                splitting=splitting,
                ros3_config=ros3_config,
                sparse_pattern=sparse_pattern,
                vdiff_max_substeps=vdiff_max_substeps,
                vdiff_n_substeps=vdiff_n_substeps,
                dd_conv=dd_conv,
                dens1=dens1_t,
            )
            return next_state, next_state

        _, hist = jax.lax.scan(_scan_step, state_init, (met_seq, dens1_seq))
    else:
        @jax.checkpoint
        def _scan_step(
            carry: ColumnState,
            met_t: ColumnMet,
        ) -> tuple[ColumnState, ColumnState]:
            next_state = column_step(
                rtab,
                ktab,
                carry,
                met_t,
                dt_sec,
                splitting=splitting,
                ros3_config=ros3_config,
                sparse_pattern=sparse_pattern,
                vdiff_max_substeps=vdiff_max_substeps,
                vdiff_n_substeps=vdiff_n_substeps,
                dd_conv=dd_conv,
                dens1=dens1,
            )
            return next_state, next_state

        _, hist = jax.lax.scan(_scan_step, state_init, met_seq)

    return ColumnState(
        conc=jnp.concatenate([state_init.conc[None, :, :], hist.conc], axis=0),
        ddep=jnp.concatenate([state_init.ddep[None, :], hist.ddep], axis=0),
    )
