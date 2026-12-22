"""Emission control parameterization, species grouping, height ranges, time blocks, and chain rule.

Implements §2.1 and §2.3 of ``docs/dev/FOURDVAR_SPEC.md`` plus per-group vertical
altitude ranges (e.g., ``NOX_LOW`` below 4 km vs. ``NOX_LIGHTNING`` at/above 4 km):
  - Named species groups mapped onto CMAQ gas, NR, aerosol, and online BEIS4 emissions,
    with optional half-open altitude bounds ``[z_min_m, z_max_m)`` evaluated against
    mid-layer heights ``met.zh``.
  - Time-block mapping ``T`` (``window`` | ``daily`` | ``hourly``) from block
    controls ``u`` to per-hour multiplicative scale factors ``s_hours = T @ exp(u)``.
  - Exact chain-rule pullback ``dJ/du = exp(u) * (T^T @ dJ/ds_hours)``.
  - Active-emission cell mask for ``zero_emission_cells: fix`` with configurable
    relative threshold (default ``1e-6`` of each group's domain maximum).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ..driver_3d import Met3D, scale_met_biog_emissions

VALID_TIME_BLOCKS: frozenset[str] = frozenset({"window", "daily", "hourly"})
VALID_EMIS_LAYER_MODES: frozenset[str] = frozenset({"all", "surface", "elevated"})
DEFAULT_ZERO_EMIS_REL_THRESHOLD: float = 1.0e-6


def _height_mask_jnp(
    zh: jax.Array,
    *,
    n_lays: int | None,
    z_min_m: float | None,
    z_max_m: float | None,
    layer_mode: str,
) -> jax.Array:
    """Build a static boolean mask over ``(ny, nx)`` (when ``n_lays is None``) or ``(n_lays, ny, nx)``."""
    zh_sg = jax.lax.stop_gradient(jnp.asarray(zh, dtype=jnp.float64))
    if n_lays is None:
        zh_sub = zh_sg[0]
        if layer_mode == "elevated":
            return jnp.zeros(zh_sub.shape, dtype=jnp.bool_)
        mask = jnp.ones(zh_sub.shape, dtype=jnp.bool_)
    else:
        zh_sub = zh_sg[:n_lays]
        if layer_mode == "all":
            mask = jnp.ones(zh_sub.shape, dtype=jnp.bool_)
        elif layer_mode == "surface":
            mask = jnp.zeros(zh_sub.shape, dtype=jnp.bool_).at[0].set(True)
        elif layer_mode == "elevated":
            if n_lays <= 1:
                return jnp.zeros(zh_sub.shape, dtype=jnp.bool_)
            mask = jnp.ones(zh_sub.shape, dtype=jnp.bool_).at[0].set(False)
        else:
            raise ValueError(f"Unsupported emis_layer_mode {layer_mode!r}.")

    if z_min_m is not None:
        mask = mask & (zh_sub >= float(z_min_m))
    if z_max_m is not None:
        mask = mask & (zh_sub < float(z_max_m))
    return mask


def _height_mask_np(
    zh: np.ndarray,
    *,
    n_lays: int | None,
    z_min_m: float | None,
    z_max_m: float | None,
    layer_mode: str,
) -> np.ndarray:
    """Host NumPy counterpart of :func:`_height_mask_jnp`."""
    zh_arr = np.asarray(zh, dtype=np.float64)
    if n_lays is None:
        zh_sub = zh_arr[0]
        if layer_mode == "elevated":
            return np.zeros(zh_sub.shape, dtype=np.bool_)
        mask = np.ones(zh_sub.shape, dtype=np.bool_)
    else:
        zh_sub = zh_arr[:n_lays]
        if layer_mode == "all":
            mask = np.ones(zh_sub.shape, dtype=np.bool_)
        elif layer_mode == "surface":
            mask = np.zeros(zh_sub.shape, dtype=np.bool_)
            mask[0] = True
        elif layer_mode == "elevated":
            if n_lays <= 1:
                return np.zeros(zh_sub.shape, dtype=np.bool_)
            mask = np.ones(zh_sub.shape, dtype=np.bool_)
            mask[0] = False
        else:
            raise ValueError(f"Unsupported emis_layer_mode {layer_mode!r}.")

    if z_min_m is not None:
        mask = mask & (zh_sub >= float(z_min_m))
    if z_max_m is not None:
        mask = mask & (zh_sub < float(z_max_m))
    return mask


def apply_layer_scale_3d4d(
    arr: jax.Array,
    scale_k: jax.Array,
    idx: int,
    layer_mode: str,
    *,
    zh: jax.Array | None = None,
    z_min_m: float | None = None,
    z_max_m: float | None = None,
) -> jax.Array:
    """Scale a single species in a 3D ``(ny, nx, n_spc)`` or 4D ``(lays, ny, nx, n_spc)`` array."""
    if z_min_m is not None or z_max_m is not None:
        if zh is None:
            raise ValueError("Height-range scaling requires met.zh.")
        n_lays = None if arr.ndim == 3 else int(arr.shape[0])
        mask = _height_mask_jnp(
            zh,
            n_lays=n_lays,
            z_min_m=z_min_m,
            z_max_m=z_max_m,
            layer_mode=layer_mode,
        )
        s_bcast = jnp.broadcast_to(jnp.asarray(scale_k, dtype=arr.dtype), mask.shape)
        eff = jnp.where(mask, s_bcast, jnp.asarray(1.0, dtype=arr.dtype))
        return arr.at[..., idx].multiply(eff)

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
    *,
    zh: jax.Array | None = None,
    z_min_m: float | None = None,
    z_max_m: float | None = None,
) -> jax.Array:
    """Scale aerosol mass ``(ny, nx, n_aerospc, 3)`` or ``(lays, ny, nx, n_aerospc, 3)``.

    ``idx == -2`` scales all aerosol species; ``idx >= 0`` scales a single bulk species.
    """
    if z_min_m is not None or z_max_m is not None:
        if zh is None:
            raise ValueError("Height-range scaling requires met.zh.")
        n_lays = None if mass.ndim == 4 else int(mass.shape[0])
        mask = _height_mask_jnp(
            zh,
            n_lays=n_lays,
            z_min_m=z_min_m,
            z_max_m=z_max_m,
            layer_mode=layer_mode,
        )
        s_bcast = jnp.broadcast_to(jnp.asarray(scale_k, dtype=mass.dtype), mask.shape)
        eff = jnp.where(mask, s_bcast, jnp.asarray(1.0, dtype=mass.dtype))
        if idx == -2:
            return mass * eff[..., None, None]
        return mass.at[..., idx, :].multiply(eff[..., None])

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
    ctrl_z_min_m: Sequence[float | None] | None = None,
    ctrl_z_max_m: Sequence[float | None] | None = None,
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
        ctrl_z_min_m: Optional per-control lower altitude bound ``[m]`` (inclusive).
        ctrl_z_max_m: Optional per-control upper altitude bound ``[m]`` (exclusive).

    Returns:
        Updated :class:`Met3D` with scaled emissions (same shapes/units).
    """
    n_c = len(ctrl_gas_idx)
    emis = met.emis
    nr_emis = met.nr_emis
    aero_emis = met.aero_emis
    aero_idx_seq = ctrl_aero_idx if ctrl_aero_idx is not None else (-1,) * n_c
    zmin_seq = ctrl_z_min_m if ctrl_z_min_m is not None else (None,) * n_c
    zmax_seq = ctrl_z_max_m if ctrl_z_max_m is not None else (None,) * n_c

    aero_mass_before = aero_emis.mass if aero_emis is not None else None
    aero_mass = aero_mass_before
    has_any_z = any((lo is not None or hi is not None) for lo, hi in zip(zmin_seq, zmax_seq))

    for k, (gi, ni, ai, zlo, zhi) in enumerate(
        zip(ctrl_gas_idx, ctrl_nr_idx, aero_idx_seq, zmin_seq, zmax_seq)
    ):
        s_k = scale[..., k]
        if gi >= 0:
            emis = apply_layer_scale_3d4d(
                emis, s_k, gi, emis_layer_mode, zh=met.zh, z_min_m=zlo, z_max_m=zhi
            )
        if ni >= 0 and nr_emis is not None:
            nr_emis = apply_layer_scale_3d4d(
                nr_emis, s_k, ni, emis_layer_mode, zh=met.zh, z_min_m=zlo, z_max_m=zhi
            )
        if (ai >= 0 or ai == -2) and aero_mass is not None:
            aero_mass = apply_layer_scale_aero(
                aero_mass, s_k, ai, emis_layer_mode, zh=met.zh, z_min_m=zlo, z_max_m=zhi
            )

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

    # Online BEIS4 biogenic emissions live at surface layer 0; respect height bounds if set
    if met.beis_met is not None and has_any_z and emis_layer_mode != "elevated":
        ny, nx = met.zh.shape[1], met.zh.shape[2]
        biog_cols = []
        for k, (zlo, zhi) in enumerate(zip(zmin_seq, zmax_seq)):
            s_k = jnp.broadcast_to(jnp.asarray(scale[..., k], dtype=jnp.float64), (ny, nx))
            if zlo is not None or zhi is not None:
                m0 = _height_mask_jnp(
                    met.zh, n_lays=None, z_min_m=zlo, z_max_m=zhi, layer_mode=emis_layer_mode
                )
                s_k = jnp.where(m0, s_k, 1.0)
            biog_cols.append(s_k)
        scale_biog = jnp.stack(biog_cols, axis=-1)
        return scale_met_biog_emissions(
            met, scale_biog, ctrl_gas_idx, emis_layer_mode=emis_layer_mode
        )

    return scale_met_biog_emissions(
        met, scale, ctrl_gas_idx, emis_layer_mode=emis_layer_mode
    )


def _z_ranges_overlap(
    a_min: float | None,
    a_max: float | None,
    b_min: float | None,
    b_max: float | None,
) -> bool:
    """Return ``True`` if half-open intervals ``[a_min, a_max)`` and ``[b_min, b_max)`` overlap."""
    lo_a = -np.inf if a_min is None else float(a_min)
    hi_a = np.inf if a_max is None else float(a_max)
    lo_b = -np.inf if b_min is None else float(b_min)
    hi_b = np.inf if b_max is None else float(b_max)
    return max(lo_a, lo_b) < min(hi_a, hi_b)


@dataclass(frozen=True)
class SpeciesGroupSpec:
    """Resolved mapping from named emission control groups to mechanism species indices.

    Each named group (e.g., ``NOX_LOW -> (NO, NO2, HONO)`` with ``z_max_m=4000.0``
    and ``NOX_LIGHTNING -> (NO,)`` with ``z_min_m=4000.0``) has a single scale factor
    applied to all member species in that group's altitude range ``[z_min_m, z_max_m)``.
    """

    group_names: tuple[str, ...]
    group_species: tuple[tuple[str, ...], ...]
    member_names: tuple[str, ...]
    member_group_idx: tuple[int, ...]
    ctrl_gas_idx: tuple[int, ...]
    ctrl_nr_idx: tuple[int, ...]
    ctrl_aero_idx: tuple[int, ...]
    group_z_min_m: tuple[float | None, ...] = ()
    group_z_max_m: tuple[float | None, ...] = ()

    def __post_init__(self) -> None:
        n_g = len(self.group_names)
        if not self.group_z_min_m:
            object.__setattr__(self, "group_z_min_m", (None,) * n_g)
        if not self.group_z_max_m:
            object.__setattr__(self, "group_z_max_m", (None,) * n_g)
        if len(self.group_z_min_m) != n_g or len(self.group_z_max_m) != n_g:
            raise ValueError("group_z_min_m and group_z_max_m must match len(group_names).")

    @property
    def n_groups(self) -> int:
        return len(self.group_names)

    @property
    def n_members(self) -> int:
        return len(self.member_names)

    @property
    def ctrl_z_min_m(self) -> tuple[float | None, ...]:
        return tuple(self.group_z_min_m[g] for g in self.member_group_idx)

    @property
    def ctrl_z_max_m(self) -> tuple[float | None, ...]:
        return tuple(self.group_z_max_m[g] for g in self.member_group_idx)


def _parse_group_entry(
    group_name: str,
    raw_entry: Any,
) -> tuple[list[str], float | None, float | None]:
    """Parse either a list/str of species or a dict ``{species, z_min_km, z_max_km, ...}``."""
    if isinstance(raw_entry, Mapping):
        valid_keys = {"species", "z_min_km", "z_max_km", "z_min_m", "z_max_m", "prior_rel_error"}
        norm: dict[str, Any] = {}
        unknown: list[str] = []
        for rk, rv in raw_entry.items():
            k = str(rk).strip().replace("-", "_")
            if k not in valid_keys:
                unknown.append(k)
                continue
            norm[k] = rv
        if unknown:
            raise ValueError(
                f"Unknown key(s) in control group {group_name!r}: {sorted(unknown)}. "
                f"Valid keys: {sorted(valid_keys)}."
            )
        if "species" not in norm:
            raise ValueError(f"Control group {group_name!r} mapping requires a 'species' key.")
        if "z_min_km" in norm and "z_min_m" in norm:
            raise ValueError(f"Control group {group_name!r}: specify z_min_km or z_min_m, not both.")
        if "z_max_km" in norm and "z_max_m" in norm:
            raise ValueError(f"Control group {group_name!r}: specify z_max_km or z_max_m, not both.")

        raw_sp = norm["species"]
        z_min_m: float | None = None
        if norm.get("z_min_km") is not None:
            z_min_m = float(norm["z_min_km"]) * 1000.0
        elif norm.get("z_min_m") is not None:
            z_min_m = float(norm["z_min_m"])

        z_max_m: float | None = None
        if norm.get("z_max_km") is not None:
            z_max_m = float(norm["z_max_km"]) * 1000.0
        elif norm.get("z_max_m") is not None:
            z_max_m = float(norm["z_max_m"])

        if z_min_m is not None and not np.isfinite(z_min_m):
            raise ValueError(f"Control group {group_name!r} z_min must be finite.")
        if z_max_m is not None and not np.isfinite(z_max_m):
            raise ValueError(f"Control group {group_name!r} z_max must be finite.")
        if z_min_m is not None and z_max_m is not None and z_min_m >= z_max_m:
            raise ValueError(
                f"Control group {group_name!r} requires z_min < z_max, got [{z_min_m}, {z_max_m}) m."
            )
    else:
        raw_sp = raw_entry
        z_min_m = None
        z_max_m = None

    if isinstance(raw_sp, str):
        sp_list = [s.strip().upper() for s in raw_sp.split(",") if s.strip()]
    elif isinstance(raw_sp, Sequence):
        sp_list = [str(s).strip().upper() for s in raw_sp if str(s).strip()]
    else:
        raise ValueError(
            f"Control group {group_name!r} species must be a list or comma-separated string, "
            f"got {type(raw_sp).__name__}."
        )
    if not sp_list:
        raise ValueError(f"Control group {group_name!r} must contain at least one species.")
    return sp_list, z_min_m, z_max_m


def resolve_species_groups(
    controls: Mapping[str, Any],
    *,
    gas_species_index: Mapping[str, int],
    nr_species_index: Mapping[str, int] | None = None,
    aero_species: Sequence[str] | None = None,
    aero_enabled: bool = True,
) -> SpeciesGroupSpec:
    """Validate and resolve a mapping of ``group_name -> species list or group dict``.

    Each entry in ``controls`` may be either:
      - a list/string of species (full column height range), e.g. ``{"NOX": ["NO", "NO2", "HONO"]}``
      - a mapping with ``species`` and optional ``z_min_km`` / ``z_max_km`` (or ``z_min_m`` / ``z_max_m``),
        e.g. ``{"NOX_LOW": {"species": ["NO", "NO2", "HONO"], "z_max_km": 4.0}}``.

    The same species may belong to multiple groups only if their altitude intervals
    ``[z_min_m, z_max_m)`` are strictly disjoint.
    """
    if not isinstance(controls, Mapping) or len(controls) == 0:
        raise ValueError("controls must be a non-empty mapping of group_name -> species list or dict.")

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
    group_z_min_m: list[float | None] = []
    group_z_max_m: list[float | None] = []
    member_names: list[str] = []
    member_group_idx: list[int] = []
    ctrl_gas_idx: list[int] = []
    ctrl_nr_idx: list[int] = []
    ctrl_aero_idx: list[int] = []
    # Track (group_name, z_min_m, z_max_m) per species to prevent overlapping ranges
    seen_species: dict[str, list[tuple[str, float | None, float | None]]] = {}

    for g_idx, (raw_group, raw_entry) in enumerate(controls.items()):
        g_name = str(raw_group).strip()
        if not g_name:
            raise ValueError("Control group name cannot be empty.")
        if g_name in group_names:
            raise ValueError(f"Duplicate control group name {g_name!r}.")

        sp_list, z_min_m, z_max_m = _parse_group_entry(g_name, raw_entry)

        for sp in sp_list:
            prev_list = seen_species.setdefault(sp, [])
            for prev_group, p_min, p_max in prev_list:
                if _z_ranges_overlap(z_min_m, z_max_m, p_min, p_max):
                    raise ValueError(
                        f"Species {sp!r} appears more than once in overlapping height ranges "
                        f"(groups {prev_group!r} [{p_min}, {p_max}) m and {g_name!r} [{z_min_m}, {z_max_m}) m)."
                    )
            prev_list.append((g_name, z_min_m, z_max_m))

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
        group_z_min_m.append(z_min_m)
        group_z_max_m.append(z_max_m)

    return SpeciesGroupSpec(
        group_names=tuple(group_names),
        group_species=tuple(group_species),
        member_names=tuple(member_names),
        member_group_idx=tuple(member_group_idx),
        ctrl_gas_idx=tuple(ctrl_gas_idx),
        ctrl_nr_idx=tuple(ctrl_nr_idx),
        ctrl_aero_idx=tuple(ctrl_aero_idx),
        group_z_min_m=tuple(group_z_min_m),
        group_z_max_m=tuple(group_z_max_m),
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
        ctrl_z_min_m=group_spec.ctrl_z_min_m,
        ctrl_z_max_m=group_spec.ctrl_z_max_m,
    )


def build_time_block_matrix(
    n_hours: int,
    time_blocks: str = "window",
    *,
    hour_jdates: Sequence[int] | None = None,
    start_hour: int = 0,
    hours_per_day: int = 24,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build fixed 0/1 time-block assignment matrix ``T`` of shape ``(n_hours, n_blocks)``."""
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
        """Map log controls ``u`` to per-hour JAX scale arrays ``s_hours = T @ exp(u)``."""
        s_blocks, n_clipped = self.u_to_block_scales(u)
        s_hours_np = np.tensordot(self.T, s_blocks, axes=([1], [0]))
        s_hours = [jnp.asarray(s_hours_np[h], dtype=jnp.float64) for h in range(self.n_hours)]
        return s_hours, n_clipped

    def pullback_hour_grads(
        self,
        u: np.ndarray,
        hour_grads: Sequence[np.ndarray | jax.Array],
    ) -> np.ndarray:
        """Apply chain rule ``dJ/du = exp(u) * (T^T @ dJ/ds_hours)`` in ``float64``."""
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
        g_s_blocks = np.tensordot(self.T.T, g_hours_np, axes=([1], [0]))
        g_u = s_blocks * g_s_blocks
        if self.u_bounds is not None and n_clipped > 0:
            lo, hi = float(self.u_bounds[0]), float(self.u_bounds[1])
            g_u = np.where((u_arr < lo) | (u_arr > hi), 0.0, g_u)
        return g_u


def _layer_slice_magnitude_2d(
    arr: np.ndarray,
    zh: np.ndarray,
    layer_mode: str,
    *,
    spatial_ndim_tail: int,
    z_min_m: float | None = None,
    z_max_m: float | None = None,
) -> np.ndarray:
    """Return 2D ``(ny, nx)`` summed emission magnitude over active layers in ``[z_min_m, z_max_m)``."""
    arr_abs = np.abs(np.asarray(arr, dtype=np.float64))
    is_3d_layers = arr_abs.ndim == 3 + spatial_ndim_tail
    n_lays = int(arr_abs.shape[0]) if is_3d_layers else None
    mask = _height_mask_np(
        zh,
        n_lays=n_lays,
        z_min_m=z_min_m,
        z_max_m=z_max_m,
        layer_mode=layer_mode,
    )
    if spatial_ndim_tail > 0:
        # Collapse trailing species/mode axes first -> shape (ny, nx) or (lays, ny, nx)
        tail_axes = tuple(range(arr_abs.ndim - spatial_ndim_tail, arr_abs.ndim))
        arr_abs = np.sum(arr_abs, axis=tail_axes)
    masked = np.where(mask, arr_abs, 0.0)
    if is_3d_layers:
        return np.sum(masked, axis=0)
    return masked


def accumulate_group_emission_magnitude(
    met: Met3D,
    group_spec: SpeciesGroupSpec,
    *,
    emis_layer_mode: str = "all",
) -> np.ndarray:
    """Compute per-cell ``(ny, nx, n_groups)`` summed prior emission magnitude for one hour.

    Respects each group's vertical altitude range ``[z_min_m, z_max_m)`` and
    ``emis_layer_mode`` across gas, NR, aerosol, and online BEIS4 emissions.
    """
    zh_np = np.asarray(jax.device_get(met.zh), dtype=np.float64)
    ny, nx = int(zh_np.shape[1]), int(zh_np.shape[2])
    mag = np.zeros((ny, nx, group_spec.n_groups), dtype=np.float64)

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

    for g_idx, gi, ni, ai, zlo, zhi in zip(
        group_spec.member_group_idx,
        group_spec.ctrl_gas_idx,
        group_spec.ctrl_nr_idx,
        group_spec.ctrl_aero_idx,
        group_spec.ctrl_z_min_m,
        group_spec.ctrl_z_max_m,
    ):
        if gi >= 0:
            mag[:, :, g_idx] += _layer_slice_magnitude_2d(
                emis_np[..., gi],
                zh_np,
                emis_layer_mode,
                spatial_ndim_tail=0,
                z_min_m=zlo,
                z_max_m=zhi,
            )
            if beis_mlfac is not None and gi < beis_mlfac.shape[-1]:
                m_l0 = _height_mask_np(
                    zh_np,
                    n_lays=None,
                    z_min_m=zlo,
                    z_max_m=zhi,
                    layer_mode=emis_layer_mode,
                )
                bm_slice = np.abs(beis_mlfac[..., gi])
                if bm_slice.shape == (ny, nx):
                    mag[:, :, g_idx] += np.where(m_l0, bm_slice, 0.0)
                elif bm_slice.ndim >= 2 and bm_slice.shape[-2:] == (ny, nx):
                    mag[:, :, g_idx] += np.where(
                        m_l0, np.sum(bm_slice, axis=tuple(range(bm_slice.ndim - 2))), 0.0
                    )
                elif bm_slice.ndim in (1, 2) and np.any(bm_slice > 0.0):
                    for attr in ("avg_isops", "avg_isopw", "norm_emis"):
                        ne = getattr(met.beis_met, attr, None)
                        if ne is not None:
                            ne_np = np.abs(np.asarray(jax.device_get(ne), dtype=np.float64))
                            if ne_np.shape[:2] == (ny, nx):
                                red = (
                                    ne_np
                                    if ne_np.ndim == 2
                                    else np.sum(ne_np, axis=tuple(range(2, ne_np.ndim)))
                                )
                                mag[:, :, g_idx] += np.where(m_l0, red, 0.0)
                                break
        if ni >= 0 and nr_np is not None:
            mag[:, :, g_idx] += _layer_slice_magnitude_2d(
                nr_np[..., ni],
                zh_np,
                emis_layer_mode,
                spatial_ndim_tail=0,
                z_min_m=zlo,
                z_max_m=zhi,
            )
        if aero_np is not None and (ai >= 0 or ai == -2):
            if ai == -2:
                mag[:, :, g_idx] += _layer_slice_magnitude_2d(
                    aero_np,
                    zh_np,
                    emis_layer_mode,
                    spatial_ndim_tail=2,
                    z_min_m=zlo,
                    z_max_m=zhi,
                )
            else:
                mag[:, :, g_idx] += _layer_slice_magnitude_2d(
                    aero_np[..., ai, :],
                    zh_np,
                    emis_layer_mode,
                    spatial_ndim_tail=1,
                    z_min_m=zlo,
                    z_max_m=zhi,
                )
    return mag


def active_mask_from_emission_magnitude(
    emis_mag: np.ndarray,
    *,
    rel_threshold: float = DEFAULT_ZERO_EMIS_REL_THRESHOLD,
) -> np.ndarray:
    """Convert accumulated ``(ny, nx, n_groups)`` emission magnitudes to a boolean active mask.

    Cells whose group emission is strictly below ``rel_threshold * domain_max``
    (default ``1e-6`` of that group's domain maximum) are marked inactive (``False``)
    so ``zero_emission_cells: fix`` keeps them fixed at the prior.
    """
    thr = float(rel_threshold)
    if not np.isfinite(thr) or thr < 0.0:
        raise ValueError(f"rel_threshold must be finite and >= 0, got {rel_threshold!r}.")
    arr = np.asarray(emis_mag, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"emis_mag must have shape (ny, nx, n_groups), got {arr.shape}.")
    active = np.zeros(arr.shape, dtype=np.bool_)
    for g in range(arr.shape[2]):
        dom_max = float(np.max(arr[:, :, g]))
        if dom_max <= 0.0:
            continue
        if thr == 0.0:
            active[:, :, g] = arr[:, :, g] > 0.0
        else:
            active[:, :, g] = arr[:, :, g] >= (thr * dom_max)
    return active


def compute_active_emission_mask(
    mets: Sequence[Met3D],
    group_spec: SpeciesGroupSpec,
    *,
    emis_layer_mode: str = "all",
    rel_threshold: float = DEFAULT_ZERO_EMIS_REL_THRESHOLD,
) -> np.ndarray:
    """Compute boolean ``(ny, nx, n_groups)`` mask of cells with prior emission ``>= rel_threshold * max``.

    Default ``rel_threshold = 1e-6`` fixes cells whose accumulated prior emission
    in that group's altitude range is below ``1e-6`` of the domain maximum.
    """
    if len(mets) == 0:
        raise ValueError("mets must be non-empty.")
    total_mag: np.ndarray | None = None
    for met in mets:
        m_h = accumulate_group_emission_magnitude(
            met, group_spec, emis_layer_mode=emis_layer_mode
        )
        total_mag = m_h if total_mag is None else (total_mag + m_h)
    assert total_mag is not None
    return active_mask_from_emission_magnitude(total_mag, rel_threshold=rel_threshold)
