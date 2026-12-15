"""High-level `chem_step` kernel (CMAQ-jax interface) and multi-step box driver."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp

from ._cmaq_data import resolve_cmaq_file
from .kinetics import KineticsTable, build_kinetics_table
from .mechanisms import DEFAULT_MECHANISM, get_mechanism_spec
from .mechparse import Mechanism, parse_def_file
from .rates import RateTable, build_rate_table, calc_rconst
from .solvers.ebi_cb6r5 import EBIDiagnostics, ebi_integrate
from .solvers.ros3 import ROS3Config, ROS3Diagnostics, ros3_integrate
from .solvers.sparse_lu import SparseLUPattern, build_sparse_lu_pattern

ChemSolver = Literal["ros3", "ebi"]

DEFAULT_DEF_PATH = resolve_cmaq_file("MECHS/cb6r5_ae7_aq/mech_cb6r5_ae7_aq.def")


@dataclass(frozen=True)
class CB6r5Model:
    """Container holding parsed `Mechanism` IR and compiled JAX rate/kinetics tables."""

    mech: Mechanism
    rtab: RateTable
    ktab: KineticsTable
    sparse_lu: SparseLUPattern

    @classmethod
    def from_def(cls, path: str | Path = DEFAULT_DEF_PATH) -> CB6r5Model:
        mech = parse_def_file(path)
        ktab = build_kinetics_table(mech)
        return cls(
            mech=mech,
            rtab=build_rate_table(mech),
            ktab=ktab,
            sparse_lu=build_sparse_lu_pattern(mech, ktab),
        )

    @classmethod
    def from_mechanism(cls, name: str = DEFAULT_MECHANISM) -> CB6r5Model:
        """Load a supported chemical mechanism by canonical name (e.g., ``'cracmm3'``)."""
        spec = get_mechanism_spec(name)
        return cls.from_def(spec.def_path)

    def make_conc(self, initial_ppm: dict[str, float], floor: float = 1.0e-30) -> jax.Array:
        """Build a `(n_species,)` concentration vector (ppm) from a `{species: ppm}` dict."""
        spc_idx = self.mech.species_index
        y = jnp.full((self.mech.n_species,), floor, dtype=jnp.float64)
        for name, val in initial_ppm.items():
            key = name.upper()
            if key not in spc_idx:
                raise KeyError(f"Unknown species {name!r} in {self.mech.name}")
            y = y.at[spc_idx[key]].set(float(val))
        return y


# Mechanism-agnostic alias preserving 100% backward compatibility with CB6r5Model.
CMAQModel = CB6r5Model


def chem_step(
    rtab: RateTable,
    ktab: KineticsTable,
    conc: jax.Array,
    temp: jax.Array | float,
    pres: jax.Array | float,
    h2o: jax.Array | float,
    rj: jax.Array,
    het: jax.Array,
    seawater: jax.Array | float,
    lsunlight: jax.Array | bool,
    dt: jax.Array | float,
    config: ROS3Config = ROS3Config(),
    sparse_pattern: SparseLUPattern | None = None,
    *,
    solver: ChemSolver = "ros3",
    return_diagnostics: bool = False,
    track_clamped_mass: bool | None = None,
) -> jax.Array | tuple[jax.Array, ROS3Diagnostics | EBIDiagnostics]:
    """Advance gas-phase chemistry by `dt` minutes for a single grid cell.

    This is the core operator designed for `jax.vmap` across 3D CMAQ-jax cells
    and `jax.checkpoint` across outer time steps.

    Args:
        solver: Gas-phase chemistry integrator: ``"ros3"`` (default, differentiable)
            or ``"ebi"`` (forward-only CMAQ v6.0 EBI for ``cb6r5_ae7_aq``).
    """
    if solver not in ("ros3", "ebi"):
        raise ValueError(f"Unsupported chem solver {solver!r}; expected 'ros3' or 'ebi'.")
    rki = calc_rconst(rtab, temp, pres, h2o, rj, het, seawater, lsunlight)
    if solver == "ebi":
        y_next, diag = ebi_integrate(
            conc,
            rki,
            dt,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            assert isinstance(diag, EBIDiagnostics)
            return y_next, diag
        return y_next
    y_next, diag = ros3_integrate(
        ktab,
        conc,
        rki,
        dt,
        config=config,
        sparse_pattern=sparse_pattern,
        return_diagnostics=return_diagnostics,
        track_clamped_mass=track_clamped_mass,
    )
    if return_diagnostics:
        assert isinstance(diag, ROS3Diagnostics)
        return y_next, diag
    return y_next


def chem_step_batched(
    rtab: RateTable,
    ktab: KineticsTable,
    conc: jax.Array,
    temp: jax.Array,
    pres: jax.Array,
    h2o: jax.Array,
    rj: jax.Array,
    het: jax.Array,
    seawater: jax.Array,
    lsunlight: jax.Array,
    dt: jax.Array | float,
    config: ROS3Config = ROS3Config(),
    chunk_size: int = 256,
    sparse_pattern: SparseLUPattern | None = None,
    *,
    solver: ChemSolver = "ros3",
) -> jax.Array:
    """Advance chemistry for `N` cells using memory-bounded `lax.map` chunking.

    Each `155x155` float64 Jacobian is ~192 KB; processing cells in chunks of
    `chunk_size` (analogous to CMAQ's `BLKSIZE`) prevents OOM at 10^4–10^6 cells
    while keeping full SIMD/GPU parallelism within each chunk.
    """
    def single(args):
        c, t, p, w, j, h, sw, sun = args
        return chem_step(
            rtab, ktab, c, t, p, w, j, h, sw, sun, dt,
            config=config, sparse_pattern=sparse_pattern, solver=solver,
        )

    return jax.lax.map(
        single,
        (conc, temp, pres, h2o, rj, het, seawater, lsunlight),
        batch_size=chunk_size,
    )


def run_box_trajectory(
    rtab: RateTable,
    ktab: KineticsTable,
    y0: jax.Array,
    temp: jax.Array,
    pres: jax.Array,
    h2o: jax.Array,
    rj: jax.Array,
    het: jax.Array,
    seawater: jax.Array,
    lsunlight: jax.Array,
    dt: float,
    config: ROS3Config = ROS3Config(),
    emissions: jax.Array | None = None,
    *,
    solver: ChemSolver = "ros3",
) -> jax.Array:
    """Integrate a multi-step box trajectory using checkpointed `lax.scan`.

    Inputs `temp, pres, h2o, seawater, lsunlight` have shape `(n_steps,)`,
    `rj` has shape `(n_steps, n_photab)`, `het` has shape `(n_steps, n_hetero)`,
    and optional `emissions` has shape `(n_steps, n_species)` in `ppm/min`.

    Returns:
        `traj` of shape `(n_steps + 1, n_species)` including `y0`.
    """
    n_steps = temp.shape[0]
    if emissions is None:
        emissions = jnp.zeros((n_steps, ktab.n_species), dtype=jnp.float64)

    @jax.checkpoint
    def step_fn(y, inputs):
        t_i, p_i, w_i, rj_i, het_i, sw_i, sun_i, emis_i = inputs
        # Simple operator-split emissions (half before, half after chemistry)
        y_in = y + 0.5 * dt * emis_i
        y_mid = chem_step(
            rtab, ktab, y_in, t_i, p_i, w_i, rj_i, het_i, sw_i, sun_i, dt,
            config=config, solver=solver,
        )
        y_out = jnp.maximum(y_mid + 0.5 * dt * emis_i, 1.0e-30)
        return y_out, y_out

    _, ys = jax.lax.scan(
        step_fn,
        y0,
        (temp, pres, h2o, rj, het, seawater, lsunlight, emissions),
    )
    return jnp.concatenate([y0[None, :], ys], axis=0)
