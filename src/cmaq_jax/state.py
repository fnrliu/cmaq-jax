"""Data contracts for the 1D vertical column and aerosol-coupled transport state.

All containers are registered JAX PyTrees (`jax.tree_util.register_dataclass`)
so they can be passed directly through `jax.jit`, `jax.vmap`, `jax.grad`,
`jax.lax.scan`, and `jax.checkpoint`.

Vertical indexing follows CMAQ's bottom-up convention:
- Layer `0` is the surface layer.
- Layer `nz - 1` is the model top.

Aerosol transport conventions (matching CMAQ v6.0 `couple.F` and `conv_cgrid.F`):
- Prognostic aerosol concentrations live in `AeroState`:
  - `mass`: `(..., n_aerospc, 3)` `[ug m^-3]`
  - `num`:  `(..., 3)` `[# m^-3]`
  - `srf`:  `(..., 3)` `[m^2 m^-3]` (dry surface area `pi * M2_dry`)
- Non-reactive (`NR`) aerosol precursor gases (`NH3`, `SVISO1`-`SVMT6`) live in
  `nr_conc`: `(..., n_nr)` `[ppmV]`.
- For unified transport (`VDIFF`, `HADV`, `ZADV`, `HDIFF`), `pack_transport_state`
  converts aerosol concentrations to specific mixing ratios `aero / airdens`
  (`[ug kg_air^-1]`, `[# kg_air^-1]`, `[m^2 kg_air^-1]`), so coupling with
  `rhoj = airdens * J` yields exact CMAQ `J * aero` conserved transport variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from .aero_data import N_MODE, AeroState


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["conc", "ddep", "aero", "nr_conc", "aero_ddep", "nr_ddep"],
    meta_fields=[],
)
@dataclass(frozen=True)
class ColumnState:
    """Prognostic state of a 1D atmospheric column (gas-only or gas + aerosol).

    Attributes:
        conc: Gas-phase volume mixing ratios, shape `(nz, n_spc)` `[ppmV]`.
        ddep: Cumulative column-integrated dry-deposition loss, shape `(n_spc,)`,
            in `[ppmV * m]` when `dd_conv` is omitted (default), or physical
            areal mass `[kg ha^-1]` when `dd_conv` and `dens1` are supplied to
            `vdiff_step` (matching CMAQ `DDEP`).
        aero: Optional 1D prognostic `AeroState` (`mass: (nz, n_aerospc, 3) [ug m^-3]`,
            `num: (nz, 3) [# m^-3]`, `srf: (nz, 3) [m^2 m^-3]`). Default `None`
            preserves gas-phase-only behavior.
        nr_conc: Optional 1D non-reactive (`NR`) gas mixing ratios (`NH3`,
            `SVISO1`-`SVMT6`), shape `(nz, n_nr)` `[ppmV]`.
        aero_ddep: Optional cumulative surface aerosol dry deposition `AeroState`
            (`mass: (n_aerospc, 3) [ug m^-2]`, `num: (3,) [# m^-2]`,
            `srf: (3,) [m^2 m^-2]`).
        nr_ddep: Optional cumulative `NR` gas dry deposition, shape `(n_nr,)`
            `[ppmV * m]`.
    """

    conc: jax.Array
    ddep: jax.Array
    aero: AeroState | None = None
    nr_conc: jax.Array | None = None
    aero_ddep: AeroState | None = None
    nr_ddep: jax.Array | None = None

    @classmethod
    def from_conc(
        cls,
        conc: jax.Array,
        *,
        aero: AeroState | None = None,
        nr_conc: jax.Array | None = None,
    ) -> ColumnState:
        """Construct a `ColumnState` with zero accumulated dry deposition.

        Args:
            conc: Gas-phase mixing ratios, shape `(nz, n_spc)` `[ppmV]`.
            aero: Optional initial 1D `AeroState` (`mass: (nz, n_aerospc, 3) [ug m^-3]`,
                `num: (nz, 3) [# m^-3]`, `srf: (nz, 3) [m^2 m^-3]`).
            nr_conc: Optional initial 1D `NR` gas mixing ratios, shape `(nz, n_nr)` `[ppmV]`.

        Returns:
            `ColumnState` with `conc` cast to `float64`, `ddep` initialized to
            zeros of shape `(n_spc,)`, and matching zero dry-deposition fields
            when `aero` or `nr_conc` are provided.
        """
        conc_arr = jnp.asarray(conc, dtype=jnp.float64)
        aero_f64 = None
        aero_ddep = None
        if aero is not None:
            aero_f64 = AeroState(
                mass=jnp.asarray(aero.mass, dtype=jnp.float64),
                num=jnp.asarray(aero.num, dtype=jnp.float64),
                srf=jnp.asarray(aero.srf, dtype=jnp.float64),
            )
            aero_ddep = AeroState(
                mass=jnp.zeros(aero_f64.mass.shape[1:], dtype=jnp.float64),
                num=jnp.zeros(aero_f64.num.shape[1:], dtype=jnp.float64),
                srf=jnp.zeros(aero_f64.srf.shape[1:], dtype=jnp.float64),
            )

        nr_f64 = None
        nr_ddep = None
        if nr_conc is not None:
            nr_f64 = jnp.asarray(nr_conc, dtype=jnp.float64)
            nr_ddep = jnp.zeros((nr_f64.shape[-1],), dtype=jnp.float64)

        return cls(
            conc=conc_arr,
            ddep=jnp.zeros((conc_arr.shape[-1],), dtype=jnp.float64),
            aero=aero_f64,
            nr_conc=nr_f64,
            aero_ddep=aero_ddep,
            nr_ddep=nr_ddep,
        )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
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
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class ColumnMet:
    """Meteorological, turbulence, photolysis, and surface-exchange inputs for a 1D column.

    All fields are JAX arrays (float64 for continuous fields) so time sequences
    of shape `(n_steps, ...)` can be scanned directly with `jax.lax.scan`.

    Note on time units when coupling VDIFF with gas-phase chemistry:
        Vertical-transport and surface-exchange rates (`kz`, `vd`, `emis`) follow
        CMAQ `VDIFFACMX` conventions in **seconds** (`m^2 s^-1`, `m s^-1`,
        `ppmV s^-1`) and pair with `vdiff_step(..., dt_sec)` `[s]`. Photolysis
        and heterogeneous chemistry rates (`rj`, `het`) follow CMAQ `CALC_RCONST`
        / `ROS3` conventions in **minutes** (`min^-1`) and pair with
        `chem_step(..., dt)` `[min]`. Always convert `dt_min = dt_sec / 60.0`
        when operator-splitting the two.

    Attributes:
        zf: Full-level (layer-top interface) heights above ground,
            shape `(nz,)` `[m]`, strictly increasing with `zf[0] > 0`.
            Layer thicknesses are `dzh[0] = zf[0]`, `dzh[k] = zf[k] - zf[k - 1]`.
        zh: Half-level (layer-midpoint) heights above ground,
            shape `(nz,)` `[m]`, strictly increasing.
        kz: Vertical eddy diffusivity at layer-top interfaces,
            shape `(nz,)` `[m^2 s^-1]`, with `kz[-1] = 0.0` (zero-flux top BC;
            `vdiff_step` also enforces zero flux at layer `nz - 1`).
        pbl: Planetary boundary layer height, shape `()` `[m]`.
        hol: Stability parameter `PBL / MOL` (`h / L`), shape `()` `[dimensionless]`,
            negative under convective conditions (CMAQ requires `hol < -0.02`
            when `convct=True`).
        convct: ACM2 convective mixing flag, shape `()` `[bool]`. When `True`,
            `MATRIX1` nonlocal convective mixing is applied before `TRI` local
            eddy diffusion; when `False`, only `TRI` is applied.
        lcbl: 1-based PBL top layer index matching CMAQ `LPBL` (`1 <= lcbl < nz`;
            CMAQ `ASX_DATA_MOD.F` sets `convct=True` only when `lcbl > 3` and
            `hol < -0.02`), shape `()` `[int32]`.
        temp: Air temperature, shape `(nz,)` `[K]`.
        pres: Air pressure, shape `(nz,)` `[atm]` (matches `calc_rconst`).
        h2o: Water vapor mixing ratio, shape `(nz,)` `[ppmV]` (matches `calc_rconst`).
        rj: Photolysis rates, shape `(nz, n_photab)` `[min^-1]`.
        het: Heterogeneous reaction rates, shape `(nz, n_hetero)` `[CMAQ native / min]`.
        seawater: Open-ocean fraction in `[0, 1]`, shape `(nz,)` `[dimensionless]`.
        lsunlight: Daytime photolysis mask, shape `(nz,)` `[bool]`.
        vd: Pre-computed surface dry deposition velocities (`>= 0`),
            shape `(n_spc,)` `[m s^-1]`.
        emis: Emission tendency (`VDEMIS_DIFF` in CMAQ) `[ppmV s^-1]`, either
            surface-only of shape `(n_spc,)` (layer 0) or multi-layer of shape
            `(desid_lays, n_spc)` with `1 <= desid_lays <= nz` (applied to
            layers `0 .. min(desid_lays, nz - 1) - 1`, matching `vdiffacmx.F`).
        airdens: Optional air mass density, shape `(nz,)` `[kg m^-3]`.
        aero_vd: Optional surface aerosol dry deposition velocities (`AeroState`:
            `mass: (n_aerospc, 3)`, `num: (3,)`, `srf: (3,)` `[m s^-1]`).
        aero_emis: Optional aerosol emission tendencies (`AeroState` with
            `mass [ug m^-3 s^-1]`, `num [# m^-3 s^-1]`, `srf [m^2 m^-3 s^-1]`,
            surface-only or `(desid_lays, ...)`).
        nr_vd: Optional `NR` gas dry deposition velocities, shape `(n_nr,)` `[m s^-1]`.
        nr_emis: Optional `NR` gas emission tendency, shape `(n_nr,)` or
            `(desid_lays, n_nr)` `[ppmV s^-1]`.
    """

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
    rj: jax.Array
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


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["west", "east", "south", "north"],
    meta_fields=[],
)
@dataclass(frozen=True)
class AeroBcon:
    """Lateral boundary modal aerosol concentrations for 3D ``HADV``.

    Matches CMAQ ``RDBCON`` perimeter fields for aerosol mass ``[ug m^-3]``,
    number ``[# m^-3]``, and dry surface area ``[m^2 m^-3]``.

    Attributes:
        west: West-boundary ``AeroState`` on ``(nz, ny)`` faces.
        east: East-boundary ``AeroState`` on ``(nz, ny)`` faces.
        south: South-boundary ``AeroState`` on ``(nz, nx)`` faces.
        north: North-boundary ``AeroState`` on ``(nz, nx)`` faces.
    """

    west: AeroState
    east: AeroState
    south: AeroState
    north: AeroState

    @classmethod
    def from_interior(cls, aero: AeroState) -> AeroBcon:
        """Build initial-edge Dirichlet lateral BCs from outermost interior cells.

        Args:
            aero: Interior 3D ``AeroState`` with leading shape ``(nz, ny, nx)``.

        Returns:
            ``AeroBcon`` populated from the boundary faces of ``aero``.
        """
        dtype = (
            aero.mass.dtype
            if jnp.issubdtype(jnp.asarray(aero.mass).dtype, jnp.floating)
            else jnp.float64
        )
        a = AeroState(
            mass=jnp.asarray(aero.mass, dtype=dtype),
            num=jnp.asarray(aero.num, dtype=dtype),
            srf=jnp.asarray(aero.srf, dtype=dtype),
        )
        return cls(
            west=AeroState(mass=a.mass[:, :, 0], num=a.num[:, :, 0], srf=a.srf[:, :, 0]),
            east=AeroState(mass=a.mass[:, :, -1], num=a.num[:, :, -1], srf=a.srf[:, :, -1]),
            south=AeroState(mass=a.mass[:, 0, :], num=a.num[:, 0, :], srf=a.srf[:, 0, :]),
            north=AeroState(mass=a.mass[:, -1, :], num=a.num[:, -1, :], srf=a.srf[:, -1, :]),
        )


def pack_aero_fields(aero: AeroState) -> jax.Array:
    """Flatten ``AeroState`` modal fields into trailing channel axis ``(..., n_aerospc*3 + 6)``.

    Args:
        aero: ``AeroState`` with ``mass: (*batch, n_aerospc, 3)``,
            ``num: (*batch, 3)``, ``srf: (*batch, 3)``.

    Returns:
        Packed array of shape ``(*batch, n_aerospc * 3 + 6)`` in order
        ``[mass.reshape(..., n_aerospc * 3), num, srf]``.
    """
    dtype = (
        aero.mass.dtype
        if jnp.issubdtype(jnp.asarray(aero.mass).dtype, jnp.floating)
        else jnp.float64
    )
    mass = jnp.asarray(aero.mass, dtype=dtype)
    num = jnp.asarray(aero.num, dtype=dtype)
    srf = jnp.asarray(aero.srf, dtype=dtype)
    batch_shape = mass.shape[:-2]
    n_aerospc = mass.shape[-2]
    mass_flat = mass.reshape(batch_shape + (n_aerospc * N_MODE,))
    return jnp.concatenate([mass_flat, num, srf], axis=-1)


def unpack_aero_fields(packed: jax.Array, n_aerospc: int) -> AeroState:
    """Inverse of :func:`pack_aero_fields`: unpack ``(..., n_aerospc*3 + 6)`` into ``AeroState``.

    Args:
        packed: Packed array of shape ``(*batch, n_aerospc * 3 + 6)``.
        n_aerospc: Number of bulk aerosol species (e.g., ``56`` for CB6r5-AE7).

    Returns:
        ``AeroState`` with ``mass: (*batch, n_aerospc, 3)``, ``num: (*batch, 3)``,
        ``srf: (*batch, 3)``.
    """
    batch_shape = packed.shape[:-1]
    n_mass = n_aerospc * N_MODE
    mass = packed[..., :n_mass].reshape(batch_shape + (n_aerospc, N_MODE))
    num = packed[..., n_mass : n_mass + N_MODE]
    srf = packed[..., n_mass + N_MODE : n_mass + 2 * N_MODE]
    return AeroState(mass=mass, num=num, srf=srf)


def pack_transport_state(
    conc: jax.Array,
    nr_conc: jax.Array | None,
    aero: AeroState | None,
    airdens: jax.Array | None,
) -> jax.Array:
    """Pack gas, optional ``NR`` gas, and density-normalized aerosol fields along axis ``-1``.

    Converts aerosol fields from volumetric units (``[ug m^-3]``, ``[# m^-3]``,
    ``[m^2 m^-3]``) to specific mixing ratios (``aero / airdens``) so linear
    transport operators (`VDIFF`, `HADV`, `ZADV`, `HDIFF`) match CMAQ `CONV_CGRID`
    and `COUPLE` (`q = rhoj * (aero / rho) = J * aero`).

    Args:
        conc: Gas-phase mixing ratios, shape ``(*batch, n_spc)`` ``[ppmV]``.
        nr_conc: Optional ``NR`` gas mixing ratios, shape ``(*batch, n_nr)`` ``[ppmV]``.
        aero: Optional ``AeroState`` with leading shape ``(*batch,)`` in
            ``[ug m^-3, # m^-3, m^2 m^-3]``.
        airdens: Air mass density, shape ``(*batch,)`` ``[kg m^-3]`` (required when
            ``aero is not None``).

    Returns:
        Packed transport array of shape ``(*batch, n_total)``.
    """
    conc_raw = jnp.asarray(conc)
    dtype = conc_raw.dtype if jnp.issubdtype(conc_raw.dtype, jnp.floating) else jnp.float64
    parts = [jnp.asarray(conc_raw, dtype=dtype)]
    if nr_conc is not None:
        parts.append(jnp.asarray(nr_conc, dtype=dtype))
    if aero is not None:
        if airdens is None:
            raise ValueError("airdens must be provided when packing AeroState for transport")
        inv_rho = jnp.asarray(1.0, dtype=dtype) / jnp.asarray(airdens, dtype=dtype)[..., None]
        parts.append(jnp.asarray(pack_aero_fields(aero), dtype=dtype) * inv_rho)
    return jnp.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]


def unpack_transport_state(
    packed: jax.Array,
    airdens: jax.Array | None,
    *,
    n_spc: int,
    n_nr: int,
    n_aerospc: int,
    has_nr: bool,
    has_aero: bool,
) -> tuple[jax.Array, jax.Array | None, AeroState | None]:
    """Inverse of :func:`pack_transport_state`: unpack ``(*batch, n_total)`` to physical units.

    Args:
        packed: Packed mixing-ratio array, shape ``(*batch, n_total)``.
        airdens: Air mass density, shape ``(*batch,)`` ``[kg m^-3]`` (required when
            ``has_aero=True``).
        n_spc: Number of gas-phase mechanism species.
        n_nr: Number of ``NR`` gas species (``0`` if ``has_nr=False``).
        n_aerospc: Number of bulk aerosol species (``0`` if ``has_aero=False``).
        has_nr: Whether ``nr_conc`` was packed.
        has_aero: Whether ``AeroState`` was packed.

    Returns:
        Tuple ``(conc, nr_conc, aero)`` in physical units (``[ppmV]``, ``[ppmV]``,
        ``[ug m^-3, # m^-3, m^2 m^-3]``).
    """
    offset = n_spc
    conc = packed[..., :offset]
    nr_conc = None
    if has_nr:
        nr_conc = packed[..., offset : offset + n_nr]
        offset += n_nr
    aero = None
    if has_aero:
        if airdens is None:
            raise ValueError("airdens must be provided when unpacking AeroState")
        dtype = packed.dtype if jnp.issubdtype(packed.dtype, jnp.floating) else jnp.float64
        rho = jnp.asarray(airdens, dtype=dtype)[..., None]
        aero = unpack_aero_fields(packed[..., offset:] * rho, n_aerospc)
    return conc, nr_conc, aero
