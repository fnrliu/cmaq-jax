"""4D-Var emission inversion package for CMAQ-JAX.

Implements:
  - :mod:`cmaq_jax.inversion.controls`: Species groups, time-block mapping ``T``,
    log/exp scale-factor transforms, emission scaling, and chain-rule pullbacks.
  - :mod:`cmaq_jax.inversion.background`: Background error covariance square-root
    transform ``B^{1/2}`` (separable Kronecker spatial correlation / diagonal)
    and background cost ``J_b = 0.5 v^T v``.
  - :mod:`cmaq_jax.inversion.lbfgs`: Resumable host-side ``float64`` L-BFGS
    optimizer with safeguarded backtracking line search.
"""

from __future__ import annotations

from .background import (
    BackgroundTransform,
    build_background_transform,
    sigma_b_from_rel_error,
)
from .controls import (
    ControlLayout,
    SpeciesGroupSpec,
    apply_layer_scale_3d4d,
    apply_layer_scale_aero,
    build_time_block_matrix,
    compute_active_emission_mask,
    resolve_species_groups,
    scale_met_emissions,
    scale_met_emissions_by_groups,
)
from .lbfgs import (
    LBFGSConfig,
    LBFGSResult,
    LBFGSState,
    run_lbfgs,
)

__all__ = [
    "BackgroundTransform",
    "ControlLayout",
    "LBFGSConfig",
    "LBFGSResult",
    "LBFGSState",
    "SpeciesGroupSpec",
    "apply_layer_scale_3d4d",
    "apply_layer_scale_aero",
    "build_background_transform",
    "build_time_block_matrix",
    "compute_active_emission_mask",
    "resolve_species_groups",
    "run_lbfgs",
    "scale_met_emissions",
    "scale_met_emissions_by_groups",
    "sigma_b_from_rel_error",
]
