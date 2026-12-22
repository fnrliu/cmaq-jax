"""Emission control parameterization, species grouping, time blocks, and chain rule.

Implements §2.1 and §2.3 of ``docs/dev/FOURDVAR_SPEC.md``:
  - Named species groups (e.g., ``NOX: [NO, NO2, HONO]``) mapped onto CMAQ gas,
    NR, aerosol, and online BEIS4 emission arrays.
  - Time-block mapping ``T`` (``window`` | ``daily`` | ``hourly``) from block
    controls ``u`` to per-hour multiplicative scale factors ``s_hours = T @ exp(u)``.
  - Exact chain-rule pullback ``dJ/du = exp(u) * (T^T @ dJ/ds_hours)``.
  - Active-emission cell mask for ``zero_emission_cells: fix``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..driver_3d import Met3D, scale_met_biog_emissions

VALID_TIME_BLOCKS: frozenset[str] = frozenset({"window", "daily", "hourly"})
VALID_EMIS_LAYER_MODES: frozenset[str] = frozenset({"all", "surface", "elevated"})


def apply_layer_scale_3d4d(
    arr: jax.Array,
    scale_k: jax.Array,
    idx: int,
    layer_mode: str,
) -> jax.Array:
    """Scale a single species in a 3D ``(ny, nx, n_spc)`` or 4D ``(lays, ny, nx, n_spc)`` array."""
    if arr.ndim == 3:
        if layer_mode == "elevated":
            return arr
        return arr.at[..., idx].multiply(scale_k)
    if layer_mode == "all":
        return arr.at[..., idx].multiply(scale_k)
    if layer_mode == "surface":
        return arr.at[0, ..., idx].multiply(scale_k)
    if layer_mode == "elevated":
        if arr.shape[0] <= 1:
            return arr
        return arr.at[1:, ..., idx].multiply(scale_k)
    raise ValueError(f"Unsupported emis_layer_mode {layer_mode!r}.")


def apply_layer_scale_aero(
    mass: jax.Array,
    scale_k: jax.Array,
    idx: int,
    layer_mode: str,
) -> jax.Array:
    """Scale aerosol mass ``(ny, nx, n_aerospc, 3)`` or ``(lays, ny, nx, n_aerospc, 3)``.

    ``idx == -2`` scales all aerosol species; ``idx >= 0`` scales a single bulk species.
    """
    if mass.ndim == 4:
        if layer_mode == "elevated":
            return mass
        if idx == -2:
            return mass * scale_k[..., None, None]
        return mass.at[..., idx, :].multiply(scale_k[..., None])
    if layer_mode == "all":
        if idx == -2:
            return mass * scale_k[..., None, None]
        return mass.at[..., idx, :].multiply(scale_k[..., None])
    if layer_mode == "surface":
        if idx == -2:
            return mass.at[0].multiply(scale_k[..., None, None])
        return mass.at[0, ..., idx, :].multiply(scale_k[..., None])
    if layer_mode == "elevated":
        if mass.shape[0] <= 1:
            return mass
        if idx == -2:
            return mass.at[1:].multiply(scale_k[..., None, None])
        return mass.at[1:, ..., idx, :].multiply(scale_k[..., None])
    raise ValueError(f"Unsupported emis_layer_mode {layer_mode!r}.")


def scale_met_emissions(
    met: Met3D,
    scale: jax.Array,
    ctrl_gas_idx: Sequence[int],
    ctrl_nr_idx: Sequence[int],
    ctrl_aero_idx: Sequence[int] | None = None,
    *,
    scale_aero_moments: bool = True,
    emis_layer_mode: str = "all",
) -> Met3D:
    """Scale selected gas, NR, and/or aerosol emission species by differentiable ``scale``.

    Args:
        met: Single-hour 3D meteorological and emissions container.
        scale: Emission scaling factors, either domain-uniform ``(n_ctrl,)`` or
            spatially resolved ``(ny, nx, n_ctrl)`` ``[dimensionless]``.
        ctrl_gas_idx: Mechanism gas species indices per control (``-1`` if none).
        ctrl_nr_idx: Mechanism NR species indices per control (``-1`` if none).
        ctrl_aero_idx: Optional ``aero_table`` species indices per control
            (``-1`` if none, ``-2`` for ``AERO_ALL``).
        scale_aero_moments: If ``True`` (default), proportionally scale
            ``aero_emis.num`` and ``aero_emis.srf`` by the per-mode mass ratio.
        emis_layer_mode: One of ``"all"``, ``"surface"`` (layer 0 only), or
            ``"elevated"`` (layers ``1:`` only).

    Returns:
        Updated :class:`Met3D` with scaled emissions (same shapes/units).
    """
    emis = met.emis
    nr_emis = met.nr_emis
    aero_emis = met.aero_emis
    aero_idx_seq = ctrl_aero_idx if ctrl_aero_idx is not None else (-1,) * len(ctrl_gas_idx)

    aero_mass_before = aero_emis.mass if aero_emis is not None else None
    aero_mass = aero_mass_before

    for k, (gi, ni, ai) in enumerate(zip(ctrl_gas_idx, ctrl_nr_idx, aero_idx_seq)):
        s_k = scale[..., k]
        if gi >= 0:
            emis = apply_layer_scale_3d4d(emis, s_k, gi, emis_layer_mode)
        if ni >= 0 and nr_emis is not None:
            nr_emis = apply_layer_scale_3d4d(nr_emis, s_k, ni, emis_layer_mode)
        if (ai >= 0 or ai == -2) and aero_mass is not None:
            aero_mass = apply_layer_scale_aero(aero_mass, s_k, ai, emis_layer_mode)

    if aero_emis is not None and aero_mass is not aero_mass_before:
        if scale_aero_moments:
            m_before = jnp.sum(aero_mass_before, axis=-2)
            m_after = jnp.sum(aero_mass, axis=-2)
            ratio = jnp.where(m_before > 0.0, m_after / jnp.maximum(m_before, 1.0e-30), 1.0)
            aero_emis = dataclasses.replace(
                aero_emis,
                mass=aero_mass,
                num=aero_emis.num * ratio,
                srf=aero_emis.srf * ratio,
            )
        else:
            aero_emis = dataclasses.replace(aero_emis, mass=aero_mass)

    met = dataclasses.replace(met, emis=emis, nr_emis=nr_emis, aero_emis=aero_emis)
    return scale_met_biog_emissions(
        met, scale, ctrl_gas_idx, emis_layer_mode=emis_layer_mode
    )


@dataclass(frozen=True)
class SpeciesGroupSpec:
    """Resolved mapping from named emission control groups to mechanism species indices.

    Each named group (e.g., ``NOX -> (NO, NO2, HONO)``) has a single scale factor
    applied identically to all member species in that group.
    """

    group_names: tuple[str, ...]
    group_species: tuple[tuple[str, ...], ...]
    member_names: tuple[str, ...]
    member_group_idx: tuple[int, ...]
    ctrl_gas_idx: tuple[int, ...]
    ctrl_nr_idx: tuple[int, ...]
    ctrl_aero_idx: tuple[int, ...]

    @property
    def n_groups(self) -> int:
        return len(self.group_names)

    @property
    def n_members(self) -> int:
        return len(self.member_names)


def resolve_species_groups(
    controls: Mapping[str, Sequence[str] | str],
    *,
    gas_species_index: Mapping[str, int],
    nr_species_index: Mapping[str, int] | None = None,
    aero_species: Sequence[str] | None = None,
    aero_enabled: bool = True,
) -> SpeciesGroupSpec:
    """Validate and resolve a mapping of ``group_name -> species_list`` against mechanism tables.

    Args:
        controls: Ordered mapping of group name to sequence of species names
            (or comma-separated string), e.g. ``{"NOX": ["NO", "NO2", "HONO"]}``.
        gas_species_index: Mapping from uppercase gas species name to index.
        nr_species_index: Optional mapping from uppercase NR species name to index.
        aero_species: Optional sequence of ``aero_table.species`` names.
        aero_enabled: Whether aerosol chemistry/emissions are active.

    Returns:
        Resolved :class:`SpeciesGroupSpec`.
    """
    if not isinstance(controls, Mapping) or len(controls) == 0:
        raise ValueError("controls must be a non-empty mapping of group_name -> species list.")

    gas_idx_map = {str(k).strip().upper(): int(v) for k, v in gas_species_index.items()}
    nr_idx_map = (
        {str(k).strip().upper(): int(v) for k, v in nr_species_index.items()}
        if nr_species_index is not None
        else {}
    )
    aero_idx_map = (
        {str(s).strip().upper(): i for i, s in enumerate(aero_species)}
        if aero_species is not None
        else {}
    )

    group_names: list[str] = []
    group_species: list[tuple[str, ...]] = []
    member_names: list[str] = []
    member_group_idx: list[int] = []
    ctrl_gas_idx: list[int] = []
    ctrl_nr_idx: list[int] = []
    ctrl_aero_idx: list[int] = []
    seen_species: dict[str, str] = {}

    for g_idx, (raw_group, raw_members) in enumerate(controls.items()):
        g_name = str(raw_group).strip()
        if not g_name:
            raise ValueError("Control group name cannot be empty.")
        if g_name in group_names:
            raise ValueError(f"Duplicate control group name {g_name!r}.")

        if isinstance(raw_members, str):
            sp_list = [s.strip().upper() for s in raw_members.split(",") if s.strip()]
        elif isinstance(raw_members, Sequence):
            sp_list = [str(s).strip().upper() for s in raw_members if str(s).strip()]
        else:
            raise ValueError(
                f"Control group {g_name!r} species must be a list or comma-separated string, "
                f"got {type(raw_members).__name__}."
            )
        if not sp_list:
            raise ValueError(f"Control group {g_name!r} must contain at least one species.")

        for sp in sp_list:
            if sp in seen_species:
                raise ValueError(
                    f"Species {sp!r} appears more than once in controls "
                    f"(groups {seen_species[sp]!r} and {g_name!r}); each species may belong to at most one group."
                )
            seen_species[sp] = g_name

            gi = gas_idx_map.get(sp, -1)
            ni = nr_idx_map.get(sp, -1)
            ai = -2 if sp == "AERO_ALL" else aero_idx_map.get(sp, -1)
            if gi < 0 and ni < 0 and ai == -1:
                raise ValueError(
                    f"Control species {sp!r} (in group {g_name!r}) not found in mechanism "
                    "gas, NR, or aero_table species (or AERO_ALL)."
                )
            if (ai >= 0 or ai == -2) and gi < 0 and ni < 0 and not aero_enabled:
                raise ValueError(
                    f"Aerosol control species {sp!r} (in group {g_name!r}) requires aerosols to be enabled."
                )

            member_names.append(sp)
            member_group_idx.append(g_idx)
            ctrl_gas_idx.append(gi)
            ctrl_nr_idx.append(ni)
            ctrl_aero_idx.append(ai)

        group_names.append(g_name)
        group_species.append(tuple(sp_list))

    return SpeciesGroupSpec(
        group_names=tuple(group_names),
        group_species=tuple(group_species),
        member_names=tuple(member_names),
        member_group_idx=tuple(member_group_idx),
        ctrl_gas_idx=tuple(ctrl_gas_idx),
        ctrl_nr_idx=tuple(ctrl_nr_idx),
        ctrl_aero_idx=tuple(ctrl_aero_idx),
    )


def scale_met_emissions_by_groups(
    met: Met3D,
    group_scale: jax.Array,
    group_spec: SpeciesGroupSpec,
    *,
    scale_aero_moments: bool = True,
    emis_layer_mode: str = "all",
) -> Met3D:
    """Scale emissions in ``met`` using per-group factors ``group_scale`` ``(..., n_groups)``."""
    idx_arr = jnp.asarray(group_spec.member_group_idx, dtype=jnp.int32)
    member_scale = jnp.take(group_scale, idx_arr, axis=-1)
    return scale_met_emissions(
        met,
        member_scale,
        group_spec.ctrl_gas_idx,
        group_spec.ctrl_nr_idx,
        group_spec.ctrl_aero_idx,
        scale_aero_moments=scale_aero_moments,
        emis_layer_mode=emis_layer_mode,
    )


def build_time_block_matrix(
    n_hours: int,
    time_blocks: str = "window",
    *,
    hour_jdates: Sequence[int] | None = None,
    start_hour: int = 0,
    hours_per_day: int = 24,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build fixed 0/1 time-block assignment matrix ``T`` of shape ``(n_hours, n_blocks)``.

    Each row ``h`` has a single ``1.0`` at the block index ``b`` governing hour ``h``,
    so ``s_hours = T @ s_blocks`` and ``g_s_blocks = T.T @ g_hours``.

    Args:
        n_hours: Number of simulation hours in the inversion window (``>= 1``).
        time_blocks: One of ``"window"`` (1 block for all hours), ``"daily"``
            (1 block per UTC day), or ``"hourly"`` (1 block per hour).
        hour_jdates: Optional sequence of length ``n_hours`` giving UTC calendar
            date keys (e.g., IOAPI ``YYYYDDD``) for each hour when ``time_blocks="daily"``.
        start_hour: Starting absolute hour index (fallback day grouping when
            ``hour_jdates`` is not provided: ``(start_hour + h) // hours_per_day``).
        hours_per_day: Hours per day for fallback daily grouping (default ``24``).

    Returns:
        Tuple ``(T, block_labels)`` where ``T`` has shape ``(n_hours, n_blocks)``
        in ``float64`` and ``block_labels`` is a tuple of human-readable labels.
    """
    n_h = int(n_hours)
    if n_h < 1:
        raise ValueError(f"n_hours must be >= 1, got {n_hours}.")
    mode = str(time_blocks).strip().lower()
    if mode not in VALID_TIME_BLOCKS:
        raise ValueError(
            f"Unsupported time_blocks {time_blocks!r}; expected one of {sorted(VALID_TIME_BLOCKS)}."
        )

    if mode == "window":
        T = np.ones((n_h, 1), dtype=np.float64)
        return T, ("window",)

    if mode == "hourly":
        T = np.eye(n_h, dtype=np.float64)
        labels = tuple(f"hour_{int(start_hour) + h:04d}" for h in range(n_h))
        return T, labels

    # mode == "daily"
    if hour_jdates is not None:
        if len(hour_jdates) != n_h:
            raise ValueError(
                f"hour_jdates length {len(hour_jdates)} != n_hours {n_h}."
            )
        day_keys = [int(d) for d in hour_jdates]
    else:
        if int(hours_per_day) < 1:
            raise ValueError(f"hours_per_day must be >= 1, got {hours_per_day}.")
        day_keys = [(int(start_hour) + h) // int(hours_per_day) for h in range(n_h)]

    unique_days: list[int] = []
    day_to_block: dict[int, int] = {}
    for dk in day_keys:
        if dk not in day_to_block:
            day_to_block[dk] = len(unique_days)
            unique_days.append(dk)

    n_b = len(unique_days)
    T = np.zeros((n_h, n_b), dtype=np.float64)
    for h, dk in enumerate(day_keys):
        T[h, day_to_block[dk]] = 1.0

    if hour_jdates is not None:
        labels = tuple(f"day_{dk}" for dk in unique_days)
    else:
        labels = tuple(f"day_{dk:02d}" for dk in unique_days)
    return T, labels


@dataclass(frozen=True)
class ControlLayout:
    """Layout and transforms between log control vector ``u`` and per-hour scales ``s_hours``.

    ``u`` has shape:
      - ``(n_blocks, ny, nx, n_groups)`` when ``spatial=True``
      - ``(n_blocks, n_groups)`` when ``spatial=False``

    Prior is ``u_b = 0`` (``s = exp(0) = 1.0``) unless overridden.
    """

    group_spec: SpeciesGroupSpec
    T: np.ndarray
    block_labels: tuple[str, ...]
    spatial: bool
    ny: int
    nx: int
    emis_layer_mode: str = "all"
    scale_aero_moments: bool = True
    u_bounds: tuple[float, float] | None = None
    u_b: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.emis_layer_mode not in VALID_EMIS_LAYER_MODES:
            raise ValueError(
                f"Unsupported emis_layer_mode {self.emis_layer_mode!r}; "
                f"expected one of {sorted(VALID_EMIS_LAYER_MODES)}."
            )
        T_arr = np.asarray(self.T, dtype=np.float64)
        if T_arr.ndim != 2 or T_arr.shape[0] < 1 or T_arr.shape[1] < 1:
            raise ValueError(f"T must be a non-empty 2D matrix, got shape {T_arr.shape}.")
        if len(self.block_labels) != T_arr.shape[1]:
            raise ValueError(
                f"block_labels length {len(self.block_labels)} != n_blocks {T_arr.shape[1]}."
            )
        if self.u_bounds is not None:
            lo, hi = float(self.u_bounds[0]), float(self.u_bounds[1])
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise ValueError(f"u_bounds must satisfy finite lo < hi, got {self.u_bounds!r}.")
        if self.u_b is not None:
            ub = np.asarray(self.u_b, dtype=np.float64)
            if ub.shape != self.u_shape:
                raise ValueError(f"u_b shape {ub.shape} != expected {self.u_shape}.")

    @property
    def n_hours(self) -> int:
        return int(self.T.shape[0])

    @property
    def n_blocks(self) -> int:
        return int(self.T.shape[1])

    @property
    def n_groups(self) -> int:
        return self.group_spec.n_groups

    @property
    def u_shape(self) -> tuple[int, ...]:
        if self.spatial:
            return (self.n_blocks, int(self.ny), int(self.nx), self.n_groups)
        return (self.n_blocks, self.n_groups)

    @property
    def hour_ctrl_shape(self) -> tuple[int, ...]:
        if self.spatial:
            return (int(self.ny), int(self.nx), self.n_groups)
        return (self.n_groups,)

    @property
    def size(self) -> int:
        return int(np.prod(self.u_shape))

    def prior_u(self) -> np.ndarray:
        """Return prior log control array ``u_b`` of shape ``u_shape`` (zeros by default)."""
        if self.u_b is not None:
            return np.asarray(self.u_b, dtype=np.float64).copy()
        return np.zeros(self.u_shape, dtype=np.float64)

    def clip_u(self, u: np.ndarray) -> tuple[np.ndarray, int]:
        """Apply optional log-space bounds, returning ``(u_eff, n_clipped)``."""
        u_arr = np.asarray(u, dtype=np.float64).reshape(self.u_shape)
        if self.u_bounds is None:
            return u_arr, 0
        lo, hi = float(self.u_bounds[0]), float(self.u_bounds[1])
        clipped_mask = (u_arr < lo) | (u_arr > hi)
        n_clipped = int(np.sum(clipped_mask))
        if n_clipped == 0:
            return u_arr, 0
        return np.clip(u_arr, lo, hi), n_clipped

    def u_to_block_scales(self, u: np.ndarray) -> tuple[np.ndarray, int]:
        """Convert log controls ``u`` to multiplicative block scale factors ``s = exp(u)``."""
        u_eff, n_clipped = self.clip_u(u)
        return np.exp(u_eff), n_clipped

    def u_to_hour_scales(self, u: np.ndarray) -> tuple[list[jax.Array], int]:
        """Map log controls ``u`` to per-hour JAX scale arrays ``s_hours = T @ exp(u)``.

        Returns:
            Tuple ``(s_hours, n_clipped)`` where ``s_hours`` is a list of length
            ``n_hours``, each a ``float64`` JAX array of shape ``hour_ctrl_shape``.
        """
        s_blocks, n_clipped = self.u_to_block_scales(u)
        s_hours_np = np.tensordot(self.T, s_blocks, axes=([1], [0]))
        s_hours = [jnp.asarray(s_hours_np[h], dtype=jnp.float64) for h in range(self.n_hours)]
        return s_hours, n_clipped

    def pullback_hour_grads(
        self,
        u: np.ndarray,
        hour_grads: Sequence[np.ndarray | jax.Array],
    ) -> np.ndarray:
        """Apply chain rule ``dJ/du = exp(u) * (T^T @ dJ/ds_hours)`` in ``float64``.

        Args:
            u: Log control array (flat or ``u_shape``).
            hour_grads: Sequence of ``n_hours`` gradients ``dJ/ds_h`` with shape
                ``hour_ctrl_shape``.

        Returns:
            Gradient ``dJ/du`` of shape ``u_shape`` (``float64`` NumPy array).
        """
        if len(hour_grads) != self.n_hours:
            raise ValueError(
                f"hour_grads length {len(hour_grads)} != n_hours {self.n_hours}."
            )
        u_arr = np.asarray(u, dtype=np.float64).reshape(self.u_shape)
        s_blocks, n_clipped = self.u_to_block_scales(u_arr)
        g_hours_np = np.stack(
            [np.asarray(g, dtype=np.float64).reshape(self.hour_ctrl_shape) for g in hour_grads],
            axis=0,
        )
        # g_s_blocks[b, ...] = sum_h T[h, b] * g_hours[h, ...]
        g_s_blocks = np.tensordot(self.T.T, g_hours_np, axes=([1], [0]))
        g_u = s_blocks * g_s_blocks
        if self.u_bounds is not None and n_clipped > 0:
            lo, hi = float(self.u_bounds[0]), float(self.u_bounds[1])
            # Subgradient of clip(u, lo, hi) is 0 strictly outside (lo, hi)
            g_u = np.where((u_arr < lo) | (u_arr > hi), 0.0, g_u)
        return g_u


def _layer_slice_active_2d(arr: np.ndarray, layer_mode: str, *, spatial_ndim_tail: int) -> np.ndarray:
    """Return 2D ``(ny, nx)`` boolean mask of cells with nonzero entries under ``layer_mode``."""
    arr_abs = np.abs(np.asarray(arr, dtype=np.float64))
    # arr has either (ny, nx, *tail) or (lays, ny, nx, *tail)
    is_3d_layers = arr_abs.ndim == 3 + spatial_ndim_tail
    if not is_3d_layers:
        if layer_mode == "elevated":
            return np.zeros(arr_abs.shape[:2], dtype=np.bool_)
        sub = arr_abs
    else:
        if layer_mode == "all":
            sub = np.max(arr_abs, axis=0)
        elif layer_mode == "surface":
            sub = arr_abs[0]
        elif layer_mode == "elevated":
            if arr_abs.shape[0] <= 1:
                return np.zeros(arr_abs.shape[1:3], dtype=np.bool_)
            sub = np.max(arr_abs[1:], axis=0)
        else:
            raise ValueError(f"Unsupported emis_layer_mode {layer_mode!r}.")
    if spatial_ndim_tail > 0:
        axes = tuple(range(2, sub.ndim))
        sub = np.max(sub, axis=axes)
    return sub > 0.0


def compute_active_emission_mask(
    mets: Sequence[Met3D],
    group_spec: SpeciesGroupSpec,
    *,
    emis_layer_mode: str = "all",
) -> np.ndarray:
    """Compute boolean ``(ny, nx, n_groups)`` mask of cells with nonzero prior emissions.

    Inspects gas (``met.emis``), NR (``met.nr_emis``), aerosol (``met.aero_emis.mass``),
    and online BEIS4 (``met.beis_met``) emissions across ``mets``, respecting
    ``emis_layer_mode``.
    """
    if len(mets) == 0:
        raise ValueError("mets must be non-empty.")
    first_emis = np.asarray(mets[0].emis)
    ny, nx = (int(first_emis.shape[0]), int(first_emis.shape[1])) if first_emis.ndim == 3 else (
        int(first_emis.shape[1]),
        int(first_emis.shape[2]),
    )
    active = np.zeros((ny, nx, group_spec.n_groups), dtype=np.bool_)

    for met in mets:
        emis_np = np.asarray(jax.device_get(met.emis), dtype=np.float64)
        nr_np = (
            np.asarray(jax.device_get(met.nr_emis), dtype=np.float64)
            if met.nr_emis is not None
            else None
        )
        aero_np = (
            np.asarray(jax.device_get(met.aero_emis.mass), dtype=np.float64)
            if met.aero_emis is not None
            else None
        )
        beis_mlfac = (
            np.asarray(jax.device_get(met.beis_met.mlfac), dtype=np.float64)
            if (met.beis_met is not None and emis_layer_mode != "elevated")
            else None
        )

        for g_idx, gi, ni, ai in zip(
            group_spec.member_group_idx,
            group_spec.ctrl_gas_idx,
            group_spec.ctrl_nr_idx,
            group_spec.ctrl_aero_idx,
        ):
            if gi >= 0:
                sp_arr = emis_np[..., gi]
                active[:, :, g_idx] |= _layer_slice_active_2d(
                    sp_arr, emis_layer_mode, spatial_ndim_tail=0
                )
                if beis_mlfac is not None and gi < beis_mlfac.shape[-1]:
                    # mlfac has shape (..., n_gas); nonzero biogenic factor in any land/cell entry
                    bm_slice = np.abs(beis_mlfac[..., gi])
                    if bm_slice.shape == (ny, nx):
                        active[:, :, g_idx] |= bm_slice > 0.0
                    elif bm_slice.ndim >= 2 and bm_slice.shape[-2:] == (ny, nx):
                        active[:, :, g_idx] |= np.any(bm_slice > 0.0, axis=tuple(range(bm_slice.ndim - 2)))
                    elif bm_slice.ndim == 1 or bm_slice.ndim == 2:
                        # Global species-to-BEIS mapping matrix: check if any BEIS norm_emis > 0
                        if np.any(bm_slice > 0.0):
                            for attr in ("avg_isops", "avg_isopw", "norm_emis"):
                                ne = getattr(met.beis_met, attr, None)
                                if ne is not None:
                                    ne_np = np.abs(np.asarray(jax.device_get(ne), dtype=np.float64))
                                    if ne_np.shape[:2] == (ny, nx):
                                        red = ne_np if ne_np.ndim == 2 else np.max(ne_np, axis=tuple(range(2, ne_np.ndim)))
                                        active[:, :, g_idx] |= red > 0.0
                                        break
                            else:
                                active[:, :, g_idx] = True
            if ni >= 0 and nr_np is not None:
                sp_arr = nr_np[..., ni]
                active[:, :, g_idx] |= _layer_slice_active_2d(
                    sp_arr, emis_layer_mode, spatial_ndim_tail=0
                )
            if aero_np is not None and (ai >= 0 or ai == -2):
                if ai == -2:
                    # (ny, nx, n_aerospc, 3) or (lays, ny, nx, n_aerospc, 3)
                    active[:, :, g_idx] |= _layer_slice_active_2d(
                        aero_np, emis_layer_mode, spatial_ndim_tail=2
                    )
                else:
                    sp_arr = aero_np[..., ai, :]
                    active[:, :, g_idx] |= _layer_slice_active_2d(
                        sp_arr, emis_layer_mode, spatial_ndim_tail=1
                    )
    return active
