"""End-to-end integration and AD verification for CMAQ v6.0 AERO orchestration.

Covers:
1. 0D `aero_step` invariants (`minchk=False`):
   - Strict elemental mass conservation for S, reduced N (NHx), oxidized N (NO3),
     Cl, semivolatile/non-volatile organic carbon (SOA + vapors + ROG yields),
     and non-volatile aerosol cations/tracers.
   - Strict non-negativity and zero NaN/Inf across diverse regimes.
   - Reverse-mode `jax.grad` vs. centered finite differences w.r.t. initial
     aerosol mass, inorganic/organic vapors, `so4rate`, `rog_dconc`, `temp`, `rh`.
2. 3D `aero_3d_step` and `compute_khetero_3d` vertical-layer chunked `jax.lax.scan`
   (`chunk_z=2` and non-divisor `chunk_z=3` on `nz=4`) bit-for-bit forward and
   gradient parity against unchunked execution.
3. 3D `(4, 8, 8)` multi-step `sciproc` integration (VDIFF + HADV + ZADV + HDIFF
   + dynamic `KHETERO` + CB6r5 ROS3 `CHEM` + `HETCHEM_UPDATE_AERO` + full `AERO`):
   - Zero NaN/Inf, positivity, active `KHETERO` coupling, reaction counter reset,
     and both `"sequential"` and `"strang"` splitting modes.
   - Closed-boundary 3D mass conservation (inert aerosol tracers + sulfur/chlorine)
     and well-mixed uniform aerosol preservation under 3D overturning transport.
   - End-to-end `jax.grad` through `@jax.checkpoint`-wrapped `run_3d_trajectory`
     of final `PM2.5` and `O3` w.r.t. initial gas/NR/aerosol concentrations and
     surface emissions matching centered finite differences.
"""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import (
    _RXN_COUNTER_NAMES,
    AeroMechMap,
    aero_3d_step,
    aero_step,
    build_aero_mech_map,
    calc_rh_from_h2o,
    compute_khetero_3d,
    compute_pm25,
    hetchem_update_aero_srf,
)
from cmaq_jax.aero_data import (
    CONMIN,
    IACC,
    IAIT,
    ICOR,
    PI,
    AeroState,
    AeroTable,
    load_aero_table,
)
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    State3D,
    run_3d_trajectory,
    step_3d,
    vdiff_3d_step,
)
from cmaq_jax.getpar import calc_dry_wet_moments, getpar
from cmaq_jax.photolysis import midday_photolysis_rates
from cmaq_jax.soa import CONVFAC_298, PREFM1, TREF, SoaTable, load_soa_table
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.vdiff import air_density_kg_m3, cmaq_dd_conv
from cmaq_jax.volinorg import (
    MW_HCL_DEFAULT,
    MW_HNO3_DEFAULT,
    MW_NH3_DEFAULT,
    MW_SULF_DEFAULT,
    VolInorgGas,
)


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def aero_map(model: CB6r5Model) -> AeroMechMap:
    return build_aero_mech_map(model.mech)


@pytest.fixture(scope="module")
def aero_table(aero_map: AeroMechMap) -> AeroTable:
    return aero_map.aero_table


@pytest.fixture(scope="module")
def soa_table(aero_map: AeroMechMap) -> SoaTable:
    return aero_map.soa_table


@pytest.fixture(scope="module")
def midday_rj(model: CB6r5Model) -> jax.Array:
    return jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Helpers for realistic 0D and 3D test states
# ---------------------------------------------------------------------------
def _make_0d_case(
    aero_table: AeroTable,
    soa_table: SoaTable,
    regime: str,
) -> dict:
    """Build representative 0D aerosol + gas test cases spanning CMAQ regimes."""
    if regime == "urban_polluted":
        state = AeroState.from_modal_params(
            aero_table,
            {
                "ASO4I": 0.4,
                "ASO4J": 5.5,
                "ASO4K": 0.25,
                "ANH4I": 0.15,
                "ANH4J": 2.4,
                "ANH4K": 0.02,
                "ANO3I": 0.12,
                "ANO3J": 3.2,
                "ANO3K": 0.45,
                "ACLI": 0.02,
                "ACLJ": 0.15,
                "ACLK": 0.60,
                "ANAI": 0.01,
                "ANAJ": 0.12,
                "ASEACAT": 0.90,
                "ASOIL": 1.20,
                "ACORS": 0.80,
                "APOCI": 0.25,
                "APOCJ": 2.10,
                "APNCOMI": 0.10,
                "APNCOMJ": 0.90,
                "AECI": 0.15,
                "AECJ": 0.85,
                "AFEJ": 0.05,
                "AMNJ": 0.01,
                "AMT1J": 0.35,
                "AISO1J": 0.20,
                "ALVPO1J": 0.40,
                "AH2OI": 0.35,
                "AH2OJ": 4.80,
                "AH2OK": 1.50,
            },
            dg_dry=(22.0e-9, 110.0e-9, 1.2e-6),
            sigma_g=(1.70, 2.00, 2.20),
            floor=CONMIN,
        )
        inorg_gas = VolInorgGas(
            sulf=jnp.asarray(0.45, dtype=jnp.float64),
            nh3=jnp.asarray(3.2, dtype=jnp.float64),
            hno3=jnp.asarray(2.6, dtype=jnp.float64),
            hcl=jnp.asarray(0.55, dtype=jnp.float64),
        )
        og_conc = soa_table.vapors_from_dict(
            {
                "SVMT1": 0.45,
                "SVMT2": 0.60,
                "SVISO1": 0.35,
                "VLVPO1": 0.25,
                "VSVPO1": 0.40,
                "SVAVB2": 0.30,
            },
            floor=0.0,
        )
        rog_dconc = soa_table.counters_from_dict(
            {"TRPRXN": 4.0e-4, "ISOPRXN": 6.0e-4, "SESQRXN": 1.0e-4, "PCSOARXN": 2.0e-4}
        )
        return dict(
            state=state,
            inorg_gas=inorg_gas,
            og_conc=og_conc,
            rog_dconc=rog_dconc,
            temp=295.0,
            pres_pa=101325.0,
            rh=0.72,
            dt_sec=300.0,
            so4rate=3.0e-4,
        )

    if regime == "cold_npf_high_rh":
        state = AeroState.from_modal_params(
            aero_table,
            {
                "ASO4I": 0.15,
                "ASO4J": 1.20,
                "ANH4I": 0.05,
                "ANH4J": 0.45,
                "ANO3I": 0.04,
                "ANO3J": 0.80,
                "ACLI": 0.01,
                "ACLJ": 0.08,
                "ANAJ": 0.05,
                "APOCI": 0.10,
                "APOCJ": 0.60,
                "AECJ": 0.20,
                "AH2OI": 0.20,
                "AH2OJ": 2.20,
            },
            dg_dry=(16.0e-9, 85.0e-9, 800.0e-9),
            sigma_g=(1.70, 1.95, 2.20),
            floor=CONMIN,
        )
        inorg_gas = VolInorgGas(
            sulf=jnp.asarray(0.80, dtype=jnp.float64),
            nh3=jnp.asarray(1.50, dtype=jnp.float64),
            hno3=jnp.asarray(1.20, dtype=jnp.float64),
            hcl=jnp.asarray(0.20, dtype=jnp.float64),
        )
        og_conc = soa_table.vapors_from_dict({"SVMT1": 0.20, "VLVPO1": 0.15}, floor=0.0)
        rog_dconc = soa_table.counters_from_dict({"TRPRXN": 2.0e-4, "ISOPRXN": 1.5e-4})
        return dict(
            state=state,
            inorg_gas=inorg_gas,
            og_conc=og_conc,
            rog_dconc=rog_dconc,
            temp=258.0,
            pres_pa=85000.0,
            rh=0.84,
            dt_sec=180.0,
            so4rate=1.2e-3,
        )

    raise ValueError(f"Unknown regime {regime!r}")


def _make_vertical_grid(nz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dzh = np.geomspace(80.0, 400.0, nz).astype(np.float64)
    zf = np.cumsum(dzh)
    zf_bot = np.concatenate([[0.0], zf[:-1]])
    zh = 0.5 * (zf_bot + zf)
    x3face = 1.0 - np.concatenate([[0.0], zf]) / zf[-1]
    return zf, zh, dzh, x3face


def _make_closed_overturning_winds(
    nz: int,
    ny: int,
    nx: int,
    dzh: np.ndarray,
    u_amp: float = 3.5,
    v_amp: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    w = dzh / np.sum(dzh)
    z_lin = np.linspace(1.0, -1.0, nz, dtype=np.float64)
    f_z = z_lin - np.sum(w * z_lin)
    f_z = f_z / np.max(np.abs(f_z))

    z_quad = z_lin**2
    g_z = z_quad - np.sum(w * z_quad)
    g_z = g_z - (np.sum(w * g_z * f_z) / np.sum(w * f_z * f_z)) * f_z
    g_z = g_z / np.max(np.abs(g_z))

    x_faces = np.linspace(0.0, np.pi, nx + 1, dtype=np.float64)
    y_faces = np.linspace(0.0, np.pi, ny + 1, dtype=np.float64)

    u = np.broadcast_to(
        u_amp * f_z[:, None, None] * np.sin(x_faces)[None, None, :],
        (nz, ny, nx + 1),
    ).copy()
    v = np.broadcast_to(
        v_amp * g_z[:, None, None] * np.sin(y_faces)[None, :, None],
        (nz, ny + 1, nx),
    ).copy()
    u[:, :, 0] = 0.0
    u[:, :, -1] = 0.0
    v[:, 0, :] = 0.0
    v[:, -1, :] = 0.0
    return u, v


def _make_3d_aero_scenario(
    model: CB6r5Model,
    aero_map: AeroMechMap,
    midday_rj: jax.Array,
    *,
    nz: int = 4,
    ny: int = 8,
    nx: int = 8,
    constant_rho: bool = False,
    with_emis_and_vdep: bool = True,
    with_winds: bool = True,
) -> tuple[State3D, Met3D, Grid3D, np.ndarray, np.ndarray]:
    """Build a realistic 3D `(nz, ny, nx)` coupled gas + NR + aerosol scenario."""
    zf_1d, zh_1d, dzh, x3face = _make_vertical_grid(nz)
    ds = np.abs(np.diff(x3face))
    h_top = zf_1d[-1]
    n_spc = model.mech.n_species
    spc = model.mech.species_index
    a_tab = aero_map.aero_table
    n_nr = aero_map.n_nr
    nr_idx = aero_map.nr_index

    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()

    # Smooth spatial variation in T, P, H2O (or constant for exact conservation tests)
    yy = np.linspace(0.0, 1.0, ny, dtype=np.float64)[None, :, None]
    xx = np.linspace(0.0, 1.0, nx, dtype=np.float64)[None, None, :]
    if constant_rho:
        temp = np.full((nz, ny, nx), 293.0, dtype=np.float64)
        pres = np.full((nz, ny, nx), 1.0, dtype=np.float64)
        h2o = np.full((nz, ny, nx), 1.6e4, dtype=np.float64)
    else:
        temp_1d = 296.0 - 0.0065 * zh_1d
        pres_1d = np.exp(-zh_1d / 8500.0)
        h2o_1d = 1.8e4 * np.exp(-zh_1d / 2500.0)
        temp = temp_1d[:, None, None] + 1.5 * np.sin(np.pi * xx) * np.cos(0.5 * np.pi * yy)
        pres = np.broadcast_to(pres_1d[:, None, None], (nz, ny, nx)).copy()
        h2o = np.broadcast_to(
            h2o_1d[:, None, None] * (0.9 + 0.2 * yy), (nz, ny, nx)
        ).copy()

    rho = np.asarray(air_density_kg_m3(temp, pres, h2o), dtype=np.float64)
    rhoj = rho * h_top

    if with_winds:
        u, v = _make_closed_overturning_winds(nz, ny, nx, dzh)
    else:
        u = np.zeros((nz, ny, nx + 1), dtype=np.float64)
        v = np.zeros((nz, ny + 1, nx), dtype=np.float64)

    kz_1d = np.linspace(12.0, 1.5, nz, dtype=np.float64)
    kz_1d[-1] = 0.0
    kz = np.broadcast_to(kz_1d[:, None, None], (nz, ny, nx)).copy()

    pbl = np.full((ny, nx), float(zf_1d[min(nz - 2, 2)]), dtype=np.float64)
    hol = np.full((ny, nx), -5.0, dtype=np.float64)
    convct = np.zeros((ny, nx), dtype=bool)
    lcbl = np.full((ny, nx), min(nz - 1, 2), dtype=np.int32)

    rj = np.broadcast_to(
        np.asarray(midday_rj, dtype=np.float64)[None, None, None, :],
        (nz, ny, nx, len(model.mech.photab)),
    ).copy()
    het = np.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=np.float64)
    seawater = np.full((nz, ny, nx), 0.1, dtype=np.float64)
    lsunlight = np.ones((nz, ny, nx), dtype=bool)

    # Initial gas concentrations [ppmV] with realistic urban + biogenic plume
    conc = np.full((nz, ny, nx, n_spc), 1.0e-12, dtype=np.float64)
    plume = 0.6 + 0.8 * np.exp(-((xx - 0.35) ** 2 + (yy - 0.5) ** 2) / 0.12)
    z_decay = np.exp(-zh_1d / 1200.0)[:, None, None]
    field = plume * z_decay

    gas_init = {
        "O3": 0.045,
        "NO": 0.008,
        "NO2": 0.022,
        "N2O5": 5.0e-4,
        "HNO3": 0.003,
        "HONO": 5.0e-4,
        "SO2": 0.006,
        "SULF": 2.0e-5,
        "HCL": 0.001,
        "CO": 0.30,
        "CH4": 1.85,
        "H2O2": 0.0015,
        "FORM": 0.004,
        "ISOP": 0.002,
        "TERP": 0.001,
        "TOL": 0.003,
        "XYLMN": 0.002,
        "PAR": 0.025,
        "OLE": 0.002,
        "ETH": 0.003,
        "OH": 2.0e-7,
        "HO2": 1.5e-5,
        "VLVPO1": 5.0e-5,
        "VSVPO1": 8.0e-5,
    }
    for name, val in gas_init.items():
        if name in spc:
            conc[:, :, :, spc[name]] = val * field

    # Initial NR gas concentrations [ppmV]
    nr_conc = np.full((nz, ny, nx, n_nr), 1.0e-9, dtype=np.float64)
    nr_conc[:, :, :, nr_idx["NH3"]] = 0.005 * field
    nr_conc[:, :, :, nr_idx["SVMT1"]] = 3.0e-5 * field
    nr_conc[:, :, :, nr_idx["SVISO1"]] = 4.0e-5 * field

    # Initial 3D AeroState (smooth spatial profile around urban background)
    base_cell = AeroState.from_modal_params(
        a_tab,
        {
            "ASO4I": 0.35,
            "ASO4J": 4.2,
            "ASO4K": 0.15,
            "ANH4I": 0.12,
            "ANH4J": 1.8,
            "ANH4K": 0.01,
            "ANO3I": 0.10,
            "ANO3J": 2.4,
            "ANO3K": 0.30,
            "ACLI": 0.02,
            "ACLJ": 0.18,
            "ACLK": 0.45,
            "ANAI": 0.01,
            "ANAJ": 0.10,
            "ASEACAT": 0.70,
            "ASOIL": 0.90,
            "ACORS": 0.60,
            "APOCI": 0.20,
            "APOCJ": 1.80,
            "APNCOMI": 0.08,
            "APNCOMJ": 0.75,
            "AECI": 0.12,
            "AECJ": 0.65,
            "AFEJ": 0.04,
            "AMNJ": 0.01,
            "AMT1J": 0.25,
            "ALVPO1J": 0.30,
            "AH2OI": 0.30,
            "AH2OJ": 3.80,
            "AH2OK": 1.10,
        },
        dg_dry=(20.0e-9, 105.0e-9, 1.1e-6),
        sigma_g=(1.70, 2.00, 2.20),
        floor=CONMIN,
    )
    aero_scale = 0.7 + 0.6 * field
    present = np.asarray(a_tab.mode_present, dtype=bool)
    mass_3d = np.where(
        present[None, None, None, :, :],
        np.asarray(base_cell.mass)[None, None, None, :, :] * aero_scale[:, :, :, None, None],
        0.0,
    )
    num_3d = np.asarray(base_cell.num)[None, None, None, :] * aero_scale[:, :, :, None]
    srf_3d = np.asarray(base_cell.srf)[None, None, None, :] * aero_scale[:, :, :, None]
    aero0 = AeroState(
        mass=jnp.asarray(mass_3d, dtype=jnp.float64),
        num=jnp.asarray(num_3d, dtype=jnp.float64),
        srf=jnp.asarray(srf_3d, dtype=jnp.float64),
    )

    vd = np.zeros((ny, nx, n_spc), dtype=np.float64)
    emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    nr_vd = np.zeros((ny, nx, n_nr), dtype=np.float64)
    nr_emis = np.zeros((ny, nx, n_nr), dtype=np.float64)
    aero_vd_mass = np.zeros((ny, nx, a_tab.n_aerospc, 3), dtype=np.float64)
    aero_vd_num = np.zeros((ny, nx, 3), dtype=np.float64)
    aero_vd_srf = np.zeros((ny, nx, 3), dtype=np.float64)
    aero_emis_mass = np.zeros((ny, nx, a_tab.n_aerospc, 3), dtype=np.float64)
    aero_emis_num = np.zeros((ny, nx, 3), dtype=np.float64)
    aero_emis_srf = np.zeros((ny, nx, 3), dtype=np.float64)

    if with_emis_and_vdep:
        vd[:, :, spc["O3"]] = 0.004
        vd[:, :, spc["NO2"]] = 0.002
        vd[:, :, spc["HNO3"]] = 0.015
        vd[:, :, spc["SO2"]] = 0.006
        nr_vd[:, :, nr_idx["NH3"]] = 0.008

        # Localized upwind surface source
        emis[2:5, 1:4, spc["NO"]] = 1.5e-6
        emis[2:5, 1:4, spc["SO2"]] = 8.0e-7
        emis[2:5, 1:4, spc["ISOP"]] = 4.0e-7
        nr_emis[2:5, 1:4, nr_idx["NH3"]] = 1.0e-6

        aero_vd_mass[:, :, :, IAIT] = 0.002
        aero_vd_mass[:, :, :, IACC] = 0.001
        aero_vd_mass[:, :, :, ICOR] = 0.008
        aero_vd_num[:, :, :] = np.array([0.002, 0.001, 0.008])
        aero_vd_srf[:, :, :] = np.array([0.002, 0.001, 0.008])

        aero_emis_mass[2:5, 1:4, a_tab.aso4_idx, IACC] = 2.0e-4
        aero_emis_mass[2:5, 1:4, a_tab.apoc_idx, IACC] = 3.0e-4
        aero_emis_mass[2:5, 1:4, a_tab.species_index["AEC"], IACC] = 1.0e-4
        aero_emis_num[2:5, 1:4, IACC] = 5.0e4
        aero_emis_srf[2:5, 1:4, IACC] = 2.0e-9

    state0 = State3D.from_conc(conc, aero=aero0, nr_conc=nr_conc)
    met = Met3D(
        rhoj=jnp.asarray(rhoj, dtype=jnp.float64),
        u=jnp.asarray(u, dtype=jnp.float64),
        v=jnp.asarray(v, dtype=jnp.float64),
        bcon=None,
        zf=jnp.asarray(zf, dtype=jnp.float64),
        zh=jnp.asarray(zh, dtype=jnp.float64),
        kz=jnp.asarray(kz, dtype=jnp.float64),
        pbl=jnp.asarray(pbl, dtype=jnp.float64),
        hol=jnp.asarray(hol, dtype=jnp.float64),
        convct=jnp.asarray(convct, dtype=jnp.bool_),
        lcbl=jnp.asarray(lcbl, dtype=jnp.int32),
        temp=jnp.asarray(temp, dtype=jnp.float64),
        pres=jnp.asarray(pres, dtype=jnp.float64),
        h2o=jnp.asarray(h2o, dtype=jnp.float64),
        rj=jnp.asarray(rj, dtype=jnp.float64),
        het=jnp.asarray(het, dtype=jnp.float64),
        seawater=jnp.asarray(seawater, dtype=jnp.float64),
        lsunlight=jnp.asarray(lsunlight, dtype=jnp.bool_),
        vd=jnp.asarray(vd, dtype=jnp.float64),
        emis=jnp.asarray(emis, dtype=jnp.float64),
        airdens=jnp.asarray(rho, dtype=jnp.float64),
        aero_vd=AeroState(
            mass=jnp.asarray(aero_vd_mass, dtype=jnp.float64),
            num=jnp.asarray(aero_vd_num, dtype=jnp.float64),
            srf=jnp.asarray(aero_vd_srf, dtype=jnp.float64),
        ),
        aero_emis=AeroState(
            mass=jnp.asarray(aero_emis_mass, dtype=jnp.float64),
            num=jnp.asarray(aero_emis_num, dtype=jnp.float64),
            srf=jnp.asarray(aero_emis_srf, dtype=jnp.float64),
        ),
        nr_vd=jnp.asarray(nr_vd, dtype=jnp.float64),
        nr_emis=jnp.asarray(nr_emis, dtype=jnp.float64),
    )
    grid = Grid3D(
        dx1=4000.0,
        dx2=4000.0,
        x3face=jnp.asarray(x3face, dtype=jnp.float64),
    )
    return state0, met, grid, dzh, ds


def _stack_met(met: Met3D, n_steps: int) -> Met3D:
    return jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x[None, ...], (n_steps,) + x.shape),
        met,
    )


# ---------------------------------------------------------------------------
# 1. 0D aero_step invariants: S, N, Cl, C mass balance & non-negativity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("regime", ["urban_polluted", "cold_npf_high_rh"])
def test_0d_aero_step_strict_mass_balance_and_nonnegativity(
    aero_table: AeroTable,
    soa_table: SoaTable,
    regime: str,
) -> None:
    """Full 0D AEROPROC (`ORGAER -> VOLINORG -> COAG/MODEMERGE`) conserves S, N, Cl, C."""
    case = _make_0d_case(aero_table, soa_table, regime)
    res = aero_step(
        aero_table,
        soa_table,
        case["state"],
        case["inorg_gas"],
        case["og_conc"],
        case["rog_dconc"],
        case["temp"],
        case["pres_pa"],
        case["rh"],
        case["dt_sec"],
        case["so4rate"],
        minchk=False,  # raw conservation without CONMIN floor injection
    )

    m0 = np.asarray(case["state"].mass)
    m1 = np.asarray(res.aero.mass)
    mw = np.asarray(aero_table.mw)

    # Zero NaN/Inf across entire AeroStepResult PyTree
    for leaf in jax.tree_util.tree_leaves(res):
        assert np.all(np.isfinite(np.asarray(leaf)))

    # 1. Sulfur (S) balance [umol m^-3]: sum(ASO4)/MW_SO4 == init + so4rate*dt / MW_SULF
    i_so4 = aero_table.aso4_idx
    s_init = np.sum(m0[i_so4]) / mw[i_so4] + (case["so4rate"] * case["dt_sec"]) / MW_SULF_DEFAULT
    s_fin = np.sum(m1[i_so4]) / mw[i_so4]
    np.testing.assert_allclose(s_fin, s_init, rtol=1e-12, atol=1e-16)

    # 2. Reduced nitrogen (NHx = NH3 + ANH4) [umol m^-3]
    i_nh4 = aero_table.anh4_idx
    nhx_init = np.sum(m0[i_nh4]) / mw[i_nh4] + float(case["inorg_gas"].nh3) / MW_NH3_DEFAULT
    nhx_fin = np.sum(m1[i_nh4]) / mw[i_nh4] + float(res.inorg_gas.nh3) / MW_NH3_DEFAULT
    np.testing.assert_allclose(nhx_fin, nhx_init, rtol=1e-12, atol=1e-16)

    # 3. Oxidized nitrogen (NO3 = HNO3 + ANO3) [umol m^-3]
    i_no3 = aero_table.ano3_idx
    no3_init = np.sum(m0[i_no3]) / mw[i_no3] + float(case["inorg_gas"].hno3) / MW_HNO3_DEFAULT
    no3_fin = np.sum(m1[i_no3]) / mw[i_no3] + float(res.inorg_gas.hno3) / MW_HNO3_DEFAULT
    np.testing.assert_allclose(no3_fin, no3_init, rtol=1e-12, atol=1e-16)

    # 4. Chlorine (Cl = HCl + ACL) [umol m^-3]
    i_cl = aero_table.acl_idx
    cl_init = np.sum(m0[i_cl]) / mw[i_cl] + float(case["inorg_gas"].hcl) / MW_HCL_DEFAULT
    cl_fin = np.sum(m1[i_cl]) / mw[i_cl] + float(res.inorg_gas.hcl) / MW_HCL_DEFAULT
    np.testing.assert_allclose(cl_fin, cl_init, rtol=1e-12, atol=1e-16)

    # 5. Organic carbon / OA mass balance [ug m^-3] across ORGAER + COAG + MODEMERGE
    convfac = (TREF / case["temp"]) * case["pres_pa"] * PREFM1
    totrog = np.asarray(case["rog_dconc"]) * np.asarray(soa_table.rog_ppm2ug) * convfac
    alpha = np.asarray(soa_table.alpha)

    sv_aero_idx = np.asarray(soa_table.sv_aero_idx)
    sv_oa_idx = np.asarray(soa_table.sv_oa_idx)
    og0 = np.asarray(case["og_conc"])
    og1 = np.asarray(res.og_conc)

    for k in range(soa_table.n_svol):
        ai = int(sv_aero_idx[k])
        oi = int(sv_oa_idx[k])
        tot_before = np.sum(m0[ai, :2]) + og0[oi] + alpha[oi] * totrog[oi]
        tot_after = np.sum(m1[ai, :2]) + og1[oi]
        np.testing.assert_allclose(
            tot_after, tot_before, rtol=1e-12, atol=1e-16,
            err_msg=f"SVOC {soa_table.sv_names[k]} balance failed in {regime}",
        )

    # Total dry OA + condensable organic vapors
    om_mask = np.asarray(aero_table.om_mask, dtype=bool)
    nonvol_prod_mask = np.asarray(soa_table.nonvol_prod_mask, dtype=bool)
    sv_mask_oa = np.zeros(soa_table.n_oa, dtype=bool)
    sv_mask_oa[sv_oa_idx] = True
    prod_total = np.sum(np.where(nonvol_prod_mask | sv_mask_oa, alpha * totrog, 0.0))
    oa_tot_before = np.sum(m0[om_mask, :2]) + np.sum(og0) + prod_total
    oa_tot_after = np.sum(m1[om_mask, :2]) + np.sum(og1)
    np.testing.assert_allclose(oa_tot_after, oa_tot_before, rtol=1e-12, atol=1e-15)

    # 6. Non-volatile species strictly conserved across Aitken + Accum + Coarse
    for idx in (
        aero_table.ana_idx,
        aero_table.aca_idx,
        aero_table.ak_idx,
        aero_table.amg_idx,
        aero_table.apoc_idx,
        aero_table.apncom_idx,
        aero_table.species_index["AEC"],
        aero_table.afe_idx,
        aero_table.amn_idx,
        aero_table.asoil_idx,
        aero_table.acors_idx,
        aero_table.aseacat_idx,
    ):
        np.testing.assert_allclose(np.sum(m1[idx]), np.sum(m0[idx]), rtol=1e-13, atol=1e-18)

    # 7. Strict non-negativity (excluding diagnostic coarse AH3OP charge balance)
    non_h3op = np.ones(aero_table.n_aerospc, dtype=bool)
    non_h3op[aero_table.ah3op_idx] = False
    assert np.all(m1[non_h3op] >= 0.0)
    assert np.all(np.asarray(res.aero.num) >= 0.0)
    assert np.all(np.asarray(res.aero.srf) >= 0.0)
    assert float(res.inorg_gas.sulf) >= 0.0
    assert float(res.inorg_gas.nh3) >= 0.0
    assert float(res.inorg_gas.hno3) >= 0.0
    assert float(res.inorg_gas.hcl) >= 0.0
    assert np.all(og1 >= 0.0)


# ---------------------------------------------------------------------------
# 2. 0D aero_step jax.grad vs centered finite differences
# ---------------------------------------------------------------------------
def test_0d_aero_step_jax_grad_vs_finite_diff(
    aero_table: AeroTable,
    soa_table: SoaTable,
) -> None:
    """Reverse-mode AD of full 0D `aero_step` matches centered finite differences."""
    case = _make_0d_case(aero_table, soa_table, "urban_polluted")
    base_state = case["state"]
    base_gas = case["inorg_gas"]
    base_og = case["og_conc"]
    base_rog = case["rog_dconc"]

    i_so4 = aero_table.aso4_idx
    i_apoc = aero_table.apoc_idx
    i_svmt1 = soa_table.gas_index["SVMT1"]
    trp_indices = [i for i, c in enumerate(soa_table.ctr_names) if c == "TRPRXN"]
    trp_idx_arr = jnp.asarray(trp_indices, dtype=jnp.int32)

    def _loss(params: jax.Array) -> jax.Array:
        (
            aso4j,
            apocj,
            nh3,
            hno3,
            hcl,
            so4rate,
            svmt1,
            trprxn,
            temp,
            rh,
        ) = params
        mass = base_state.mass.at[i_so4, IACC].set(aso4j).at[i_apoc, IACC].set(apocj)
        st = AeroState(mass=mass, num=base_state.num, srf=base_state.srf)
        gas = VolInorgGas(sulf=base_gas.sulf, nh3=nh3, hno3=hno3, hcl=hcl)
        og = base_og.at[i_svmt1].set(svmt1)
        rog = base_rog.at[trp_idx_arr].set(trprxn)
        res = aero_step(
            aero_table,
            soa_table,
            st,
            gas,
            og,
            rog,
            temp,
            case["pres_pa"],
            rh,
            case["dt_sec"],
            so4rate,
            volinorg_n_substeps=4,
            minchk=True,
        )
        pm25 = compute_pm25(aero_table, res.aero, dry=True, aerodynamic=True)
        return (
            pm25
            + 0.5 * res.aero.mass[aero_table.ano3_idx, IACC]
            + 0.3 * res.aero.mass[aero_table.anh4_idx, IACC]
            + 0.2 * res.aero.mass[aero_table.species_index["AMT1"], IACC]
            + 1.0e-10 * res.aero.num[IAIT]
            + 1.0e3 * res.aero.srf[IACC]
        )

    x0 = jnp.array(
        [
            float(base_state.mass[i_so4, IACC]),
            float(base_state.mass[i_apoc, IACC]),
            float(base_gas.nh3),
            float(base_gas.hno3),
            float(base_gas.hcl),
            float(case["so4rate"]),
            float(base_og[i_svmt1]),
            float(base_rog[trp_indices[0]]),
            float(case["temp"]),
            float(case["rh"]),
        ],
        dtype=jnp.float64,
    )

    grad_ad = np.asarray(jax.jit(jax.grad(_loss))(x0))
    assert np.all(np.isfinite(grad_ad)), f"Non-finite 0D aero_step gradient: {grad_ad}"

    grad_fd = np.zeros_like(grad_ad)
    loss_jit = jax.jit(_loss)
    for k in range(len(x0)):
        eps = max(1.0e-6 * abs(float(x0[k])), 1.0e-8)
        xp = x0.at[k].add(eps)
        xm = x0.at[k].add(-eps)
        grad_fd[k] = (float(loss_jit(xp)) - float(loss_jit(xm))) / (2.0 * eps)

    names = ["aso4j", "apocj", "nh3", "hno3", "hcl", "so4rate", "svmt1", "trprxn", "temp", "rh"]
    for k, name in enumerate(names):
        np.testing.assert_allclose(
            grad_ad[k],
            grad_fd[k],
            rtol=2.0e-3,
            atol=1.0e-5,
            err_msg=f"0D aero_step grad mismatch for {name}: ad={grad_ad[k]}, fd={grad_fd[k]}",
        )


# ---------------------------------------------------------------------------
# 3. Vertical-layer chunked scan parity (forward + jax.grad)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chunk_z", [2, 3])
def test_3d_chunk_z_scan_parity_forward_and_grad(
    model: CB6r5Model,
    aero_map: AeroMechMap,
    midday_rj: jax.Array,
    chunk_z: int,
) -> None:
    """Chunked `jax.lax.scan` over `nz` (exact & non-divisor padding) matches unchunked."""
    state0, met, _, _, _ = _make_3d_aero_scenario(
        model, aero_map, midday_rj, nz=4, ny=3, nx=3, with_winds=False
    )
    # Seed non-zero counters to exercise SULRXN + ROG counter handoff
    spc = model.mech.species_index
    conc_in = (
        state0.conc.at[:, :, :, spc["SULRXN"]].set(5.0e-5)
        .at[:, :, :, spc["TRPRXN"]].set(3.0e-4)
        .at[:, :, :, spc["ISOPRXN"]].set(4.0e-4)
    )
    dt_sec = 180.0

    # KHETERO parity
    het_full = compute_khetero_3d(
        aero_map, state0.aero, conc_in, met.temp, met.pres, met.h2o,
        rj=met.rj, lsunlight=met.lsunlight, airdens=met.airdens, chunk_z=None,
    )
    het_chunk = compute_khetero_3d(
        aero_map, state0.aero, conc_in, met.temp, met.pres, met.h2o,
        rj=met.rj, lsunlight=met.lsunlight, airdens=met.airdens,
        chunk_z=chunk_z, checkpoint_chunks=True,
    )
    np.testing.assert_allclose(het_chunk, het_full, rtol=1e-13, atol=1e-15)

    # AERO 3D forward parity
    c_full, nr_full, a_full = aero_3d_step(
        aero_map, conc_in, state0.nr_conc, state0.aero,
        met.temp, met.pres, met.h2o, dt_sec,
        airdens=met.airdens, chunk_z=None, volinorg_n_substeps=2,
    )
    c_chk, nr_chk, a_chk = aero_3d_step(
        aero_map, conc_in, state0.nr_conc, state0.aero,
        met.temp, met.pres, met.h2o, dt_sec,
        airdens=met.airdens, chunk_z=chunk_z, checkpoint_chunks=True,
        volinorg_n_substeps=2,
    )
    np.testing.assert_allclose(c_chk, c_full, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(nr_chk, nr_full, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(a_chk.mass, a_full.mass, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(a_chk.num, a_full.num, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(a_chk.srf, a_full.srf, rtol=1e-13, atol=1e-15)

    # Verify all reaction counters were reset to exact 0.0
    for ctr_idx in aero_map.rxn_counter_gc_idx:
        assert float(jnp.max(jnp.abs(c_chk[:, :, :, ctr_idx]))) == 0.0

    # Gradient parity w.r.t. initial aerosol mass
    def _pm_loss(mass, cz):
        st = AeroState(mass=mass, num=state0.aero.num, srf=state0.aero.srf)
        _, _, a_out = aero_3d_step(
            aero_map, conc_in, state0.nr_conc, st,
            met.temp, met.pres, met.h2o, dt_sec,
            airdens=met.airdens, chunk_z=cz, checkpoint_chunks=(cz is not None),
            volinorg_n_substeps=2,
        )
        return jnp.mean(compute_pm25(aero_map.aero_table, a_out))

    g_full = jax.grad(lambda m: _pm_loss(m, None))(state0.aero.mass)
    g_chk = jax.grad(lambda m: _pm_loss(m, chunk_z))(state0.aero.mass)
    np.testing.assert_allclose(g_chk, g_full, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# 4. 3D (4, 8, 8) multi-step sciproc integration (transport + chem + KHETERO + AERO)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("splitting", ["sequential", "strang"])
def test_3d_4x8x8_multistep_sciproc_full_aero(
    model: CB6r5Model,
    aero_map: AeroMechMap,
    midday_rj: jax.Array,
    splitting: str,
) -> None:
    """Full 3D `(4, 8, 8)` multi-step sciproc runs cleanly with zero NaN/Inf and active coupling."""
    state0, met, grid, _, _ = _make_3d_aero_scenario(
        model, aero_map, midday_rj, nz=4, ny=8, nx=8, with_emis_and_vdep=True, with_winds=True
    )
    n_steps = 3
    dt_sec = 300.0
    met_seq = _stack_met(met, n_steps)

    traj = jax.jit(
        lambda s0, ms: run_3d_trajectory(
            model.rtab,
            model.ktab,
            s0,
            ms,
            grid,
            dt_sec,
            splitting=splitting,
            sparse_pattern=model.sparse_lu,
            aero_map=aero_map,
            aero_chunk_z=2,
        )
    )(state0, met_seq)

    assert traj.conc.shape == (n_steps + 1, 4, 8, 8, model.mech.n_species)
    assert traj.aero is not None
    assert traj.aero.mass.shape == (n_steps + 1, 4, 8, 8, aero_map.aero_table.n_aerospc, 3)
    assert traj.aero.num.shape == (n_steps + 1, 4, 8, 8, 3)
    assert traj.aero.srf.shape == (n_steps + 1, 4, 8, 8, 3)
    assert traj.nr_conc is not None
    assert traj.nr_conc.shape == (n_steps + 1, 4, 8, 8, aero_map.n_nr)

    # Zero NaN/Inf across entire trajectory PyTree
    for leaf in jax.tree_util.tree_leaves(traj):
        assert np.all(np.isfinite(np.asarray(leaf)))

    # Physical positivity on final state
    a_tab = aero_map.aero_table
    m_fin = np.asarray(traj.aero.mass[-1])
    non_h3op = np.ones(a_tab.n_aerospc, dtype=bool)
    non_h3op[a_tab.ah3op_idx] = False
    assert np.all(m_fin[:, :, :, non_h3op, :] >= 0.0)
    assert np.all(np.asarray(traj.aero.num[-1]) > 0.0)
    assert np.all(np.asarray(traj.aero.srf[-1]) > 0.0)
    assert np.all(np.asarray(traj.conc[-1, :, :, :, model.mech.species_index["O3"]]) > 0.0)

    # Active aerosol dry deposition accumulated on surface
    assert float(jnp.sum(traj.aero_ddep.mass[-1])) > 0.0
    assert float(jnp.sum(traj.nr_ddep[-1])) > 0.0

    # PM2.5 evolves non-trivially and stays physically bounded
    pm25_0 = compute_pm25(a_tab, state0.aero)
    pm25_f = compute_pm25(a_tab, jax.tree_util.tree_map(lambda a: a[-1], traj.aero))
    assert np.all(np.asarray(pm25_f) > 0.0)
    assert float(jnp.max(jnp.abs(pm25_f - pm25_0))) > 1.0e-3

    # Reaction counters are reset to 0 after sequential step (post-AERO)
    if splitting == "sequential":
        for ctr_idx in aero_map.rxn_counter_gc_idx:
            assert float(jnp.max(jnp.abs(traj.conc[-1, :, :, :, ctr_idx]))) == 0.0

    # Verify KHETERO actually alters chemistry compared to static het=0 gas-only step
    # (only needed once, on sequential, and JIT-compiled for speed)
    if splitting == "sequential":
        gas_only_state0 = State3D.from_conc(state0.conc)
        gas_only_step = jax.jit(
            lambda s0: step_3d(
                model.rtab, model.ktab, s0, met, grid, dt_sec,
                splitting="sequential", sparse_pattern=model.sparse_lu,
            )
        )(gas_only_state0)
        i_n2o5 = model.mech.species_index["N2O5"]
        # Compare first step of coupled trajectory against het=0 gas-only step:
        # N2O5 heterogeneous uptake strongly depletes N2O5 relative to het=0 gas-only
        assert float(jnp.mean(traj.conc[1, :, :, :, i_n2o5])) < float(
            jnp.mean(gas_only_step.conc[:, :, :, i_n2o5])
        )


# ---------------------------------------------------------------------------
# 5. 3D (4, 8, 8) mass conservation & well-mixed aerosol uniformity
# ---------------------------------------------------------------------------
def test_3d_4x8x8_closed_boundary_mass_conservation_and_well_mixed(
    model: CB6r5Model,
    aero_map: AeroMechMap,
    midday_rj: jax.Array,
) -> None:
    """Closed-boundary 3D sciproc conserves inert aerosol mass and preserves uniform mixing ratios."""
    state0, met, grid, _, ds = _make_3d_aero_scenario(
        model,
        aero_map,
        midday_rj,
        nz=4,
        ny=8,
        nx=8,
        constant_rho=True,
        with_emis_and_vdep=False,
        with_winds=True,
    )
    a_tab = aero_map.aero_table
    n_steps = 3
    dt_sec = 240.0
    met_seq = _stack_met(met, n_steps)

    traj = jax.jit(
        lambda s0, ms: run_3d_trajectory(
            model.rtab,
            model.ktab,
            s0,
            ms,
            grid,
            dt_sec,
            splitting="sequential",
            sparse_pattern=model.sparse_lu,
            hdiff_bc="zero_flux",
            zadv_epsf=1.0e-10,
            zadv_zero_top_flux=True,
            aero_map=aero_map,
            aero_minchk=False,
        )
    )(state0, met_seq)

    # Volume weight per cell: ds[z] * (rhoj / rho) = ds[z] * J [m]
    vol_w = ds[:, None, None] * np.asarray(met.rhoj / met.airdens)
    m0 = np.asarray(state0.aero.mass)
    mf = np.asarray(traj.aero.mass[-1])

    # Non-reactive conserved aerosol species (sum across modes I+J+K and domain)
    for spc_name in ("AEC", "ANA", "ASOIL", "ACORS", "ASEACAT", "AFE", "AMN"):
        idx = a_tab.species_index[spc_name]
        tot0 = float(np.sum(vol_w * np.sum(m0[:, :, :, idx, :], axis=-1)))
        totf = float(np.sum(vol_w * np.sum(mf[:, :, :, idx, :], axis=-1)))
        np.testing.assert_allclose(
            totf,
            tot0,
            rtol=1.0e-9,
            atol=1.0e-12,
            err_msg=f"Closed-domain mass conservation failed for {spc_name}",
        )

    # Well-mixed uniformity under transport-only (enable_aero=False) with overturning 3D winds
    # Make uniform specific mixing ratio aero / rho = const across entire 3D grid
    state_wm_base, met_wm, grid_wm, _, _ = _make_3d_aero_scenario(
        model,
        aero_map,
        midday_rj,
        nz=4,
        ny=8,
        nx=8,
        constant_rho=False,
        with_emis_and_vdep=False,
        with_winds=True,
    )
    rho_wm = np.asarray(met_wm.airdens)
    cell_mass = np.asarray(state_wm_base.aero.mass[0, 0, 0]) / rho_wm[0, 0, 0]
    cell_num = np.asarray(state_wm_base.aero.num[0, 0, 0]) / rho_wm[0, 0, 0]
    cell_srf = np.asarray(state_wm_base.aero.srf[0, 0, 0]) / rho_wm[0, 0, 0]
    aero_wm = AeroState(
        mass=jnp.asarray(cell_mass[None, None, None, :, :] * rho_wm[:, :, :, None, None]),
        num=jnp.asarray(cell_num[None, None, None, :] * rho_wm[:, :, :, None]),
        srf=jnp.asarray(cell_srf[None, None, None, :] * rho_wm[:, :, :, None]),
    )
    nr_wm = jnp.full_like(state_wm_base.nr_conc, 0.005)
    state_wm = State3D.from_conc(state_wm_base.conc, aero=aero_wm, nr_conc=nr_wm)

    out_wm = jax.jit(
        lambda s0: step_3d(
            model.rtab,
            model.ktab,
            s0,
            met_wm,
            grid_wm,
            180.0,
            splitting="sequential",
            sparse_pattern=model.sparse_lu,
            hdiff_bc="zero_flux",
            zadv_epsf=1.0e-10,
            zadv_zero_top_flux=True,
            enable_aero=False,  # pure 3D aerosol + NR transport
        )
    )(state_wm)
    # Check specific mixing ratios aero / rho and nr_conc remain spatially uniform
    mr_mass = np.asarray(out_wm.aero.mass) / rho_wm[:, :, :, None, None]
    mr_num = np.asarray(out_wm.aero.num) / rho_wm[:, :, :, None]
    mr_srf = np.asarray(out_wm.aero.srf) / rho_wm[:, :, :, None]
    np.testing.assert_allclose(mr_mass, np.broadcast_to(cell_mass, mr_mass.shape), rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(mr_num, np.broadcast_to(cell_num, mr_num.shape), rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(mr_srf, np.broadcast_to(cell_srf, mr_srf.shape), rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(np.asarray(out_wm.nr_conc), 0.005, rtol=1e-10, atol=1e-15)


# ---------------------------------------------------------------------------
# 6. 3D (4, 8, 8) end-to-end jax.grad (with jax.checkpoint) vs centered FD
# ---------------------------------------------------------------------------
def test_3d_4x8x8_end_to_end_checkpointed_jax_grad_vs_fd(
    model: CB6r5Model,
    aero_map: AeroMechMap,
    midday_rj: jax.Array,
) -> None:
    """End-to-end `jax.grad` of final PM2.5 and O3 w.r.t. ICs and emissions matches centered FD."""
    state0, met, grid, _, _ = _make_3d_aero_scenario(
        model,
        aero_map,
        midday_rj,
        nz=4,
        ny=8,
        nx=8,
        with_emis_and_vdep=True,
        with_winds=True,
    )
    n_steps = 2
    dt_sec = 180.0
    spc = model.mech.species_index
    a_tab = aero_map.aero_table
    nr_idx = aero_map.nr_index

    i_o3 = spc["O3"]
    i_so2 = spc["SO2"]
    i_no = spc["NO"]
    i_nh3 = nr_idx["NH3"]
    i_aso4 = a_tab.aso4_idx

    # Use fixed static substeps across all operators for smooth AD free of CFL step jumps
    ros3_cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-10, max_steps=400)

    def _run(ctrl: jax.Array) -> tuple[jax.Array, jax.Array]:
        # ctrl = [scale_so2_ic, scale_aso4j_ic, scale_no_emis, scale_aso4j_emis, scale_nh3_emis]
        s_so2_ic, s_aso4_ic, s_no_em, s_aso4_em, s_nh3_em = ctrl

        conc_init = state0.conc.at[:, :, :, i_so2].multiply(s_so2_ic)
        aero_init = AeroState(
            mass=state0.aero.mass.at[:, :, :, i_aso4, IACC].multiply(s_aso4_ic),
            num=state0.aero.num,
            srf=state0.aero.srf,
        )
        s0 = dataclasses.replace(state0, conc=conc_init, aero=aero_init)

        emis_scaled = met.emis.at[:, :, i_no].multiply(s_no_em)
        aero_emis_scaled = AeroState(
            mass=met.aero_emis.mass.at[:, :, i_aso4, IACC].multiply(s_aso4_em),
            num=met.aero_emis.num,
            srf=met.aero_emis.srf,
        )
        nr_emis_scaled = met.nr_emis.at[:, :, i_nh3].multiply(s_nh3_em)
        met_mod = dataclasses.replace(
            met,
            emis=emis_scaled,
            aero_emis=aero_emis_scaled,
            nr_emis=nr_emis_scaled,
        )
        met_seq = _stack_met(met_mod, n_steps)

        traj = run_3d_trajectory(
            model.rtab,
            model.ktab,
            s0,
            met_seq,
            grid,
            dt_sec,
            splitting="sequential",
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=4,
            hadv_n_substeps=2,
            hdiff_n_substeps=2,
            zadv_epsf=1.0e-10,
            aero_map=aero_map,
            aero_chunk_z=2,
            aero_checkpoint_chunks=True,
            volinorg_n_substeps=2,
        )
        final_aero = jax.tree_util.tree_map(lambda a: a[-1], traj.aero)
        pm25_surf = jnp.mean(compute_pm25(a_tab, final_aero)[0])
        o3_surf = jnp.mean(traj.conc[-1, 0, :, :, i_o3])
        return jnp.stack([pm25_surf, o3_surf])

    ctrl0 = jnp.ones((5,), dtype=jnp.float64)

    run_jit = jax.jit(_run)
    jac_ad = np.asarray(jax.jit(jax.jacrev(_run))(ctrl0))
    grad_pm_ad = jac_ad[0]
    grad_o3_ad = jac_ad[1]

    assert np.all(np.isfinite(grad_pm_ad)), f"Non-finite PM2.5 grad: {grad_pm_ad}"
    assert np.all(np.isfinite(grad_o3_ad)), f"Non-finite O3 grad: {grad_o3_ad}"

    # Verify non-trivial physical sensitivities
    assert abs(grad_pm_ad[1]) > 1.0  # PM2.5 strongly sensitive to ASO4J IC
    assert abs(grad_pm_ad[3]) > 1.0e-3  # PM2.5 sensitive to ASO4J surface emissions
    assert abs(grad_o3_ad[2]) > 1.0e-6  # O3 sensitive to NO emissions

    eps = 1.0e-4
    grad_pm_fd = np.zeros(5, dtype=np.float64)
    grad_o3_fd = np.zeros(5, dtype=np.float64)
    for k in range(5):
        cp = ctrl0.at[k].add(eps)
        cm = ctrl0.at[k].add(-eps)
        out_p = np.asarray(run_jit(cp))
        out_m = np.asarray(run_jit(cm))
        grad_pm_fd[k] = (float(out_p[0]) - float(out_m[0])) / (2.0 * eps)
        grad_o3_fd[k] = (float(out_p[1]) - float(out_m[1])) / (2.0 * eps)

    ctrl_names = ["so2_ic", "aso4j_ic", "no_emis", "aso4j_emis", "nh3_emis"]
    for k, cname in enumerate(ctrl_names):
        np.testing.assert_allclose(
            grad_pm_ad[k],
            grad_pm_fd[k],
            rtol=5.0e-3,
            atol=1.0e-6,
            err_msg=f"3D PM2.5 grad mismatch for {cname}: ad={grad_pm_ad[k]}, fd={grad_pm_fd[k]}",
        )
        np.testing.assert_allclose(
            grad_o3_ad[k],
            grad_o3_fd[k],
            rtol=5.0e-3,
            atol=1.0e-8,
            err_msg=f"3D O3 grad mismatch for {cname}: ad={grad_o3_ad[k]}, fd={grad_o3_fd[k]}",
        )


# ---------------------------------------------------------------------------
# 7. Backward compatibility & validation guards
# ---------------------------------------------------------------------------
def test_gas_only_backward_compatibility_and_guards(
    model: CB6r5Model,
    aero_map: AeroMechMap,
    midday_rj: jax.Array,
) -> None:
    """Gas-only `State3D(aero=None)` stays untouched and invalid `enable_aero=True` raises."""
    state_aero, met, grid, _, _ = _make_3d_aero_scenario(
        model, aero_map, midday_rj, nz=3, ny=3, nx=3, with_winds=False
    )
    state_gas = State3D.from_conc(state_aero.conc)
    assert state_gas.aero is None
    assert state_gas.nr_conc is None
    assert state_gas.aero_ddep is None
    assert state_gas.nr_ddep is None

    out_gas = jax.jit(
        lambda s0: step_3d(
            model.rtab, model.ktab, s0, met, grid, 120.0, sparse_pattern=model.sparse_lu
        )
    )(state_gas)
    assert out_gas.aero is None
    assert out_gas.nr_conc is None
    assert np.all(np.isfinite(np.asarray(out_gas.conc)))

    # Explicit enable_aero=True without state.aero or aero_map raises cleanly
    with pytest.raises(ValueError, match="state.aero"):
        step_3d(
            model.rtab, model.ktab, state_gas, met, grid, 120.0,
            aero_map=aero_map, enable_aero=True,
        )
    with pytest.raises(ValueError, match="aero_map"):
        step_3d(
            model.rtab, model.ktab, state_aero, met, grid, 120.0,
            aero_map=None, enable_aero=True,
        )

    # Verify RH clamping helper stays strictly within [0.005, 0.99] with finite AD
    rh_grad = jax.grad(lambda w: calc_rh_from_h2o(295.0, 1.0, w))
    assert float(calc_rh_from_h2o(295.0, 1.0, 0.0)) == pytest.approx(0.005)
    assert float(calc_rh_from_h2o(295.0, 1.0, 1.0e6)) == pytest.approx(0.99)
    assert np.isfinite(float(rh_grad(0.0)))
    assert np.isfinite(float(rh_grad(1.5e4)))
    assert np.isfinite(float(rh_grad(1.0e6)))


# ---------------------------------------------------------------------------
# 8. Review-driven regression tests: vdiff ddep units, PM2.5 slip, HETCHEM srf
# ---------------------------------------------------------------------------
def test_vdiff_3d_ddep_units_with_dd_conv_and_external_dens1(
    model: CB6r5Model,
    aero_map: AeroMechMap,
    midday_rj: jax.Array,
) -> None:
    """`dd_conv`/`dens1` converts gas `ddep` to `[kg ha^-1]` without corrupting `nr_ddep` or `aero_ddep`."""
    state_aero, met, _, _, _ = _make_3d_aero_scenario(
        model, aero_map, midday_rj, nz=4, ny=3, nx=3, with_emis_and_vdep=True, with_winds=False
    )
    state_gas = State3D.from_conc(state_aero.conc)
    molwt = jnp.full((model.mech.n_species,), 48.0, dtype=jnp.float64)
    dd_conv = cmaq_dd_conv(molwt)
    # Deliberately choose an external dens1 distinct from met.airdens[0] (~1.18 kg/m^3)
    ext_dens1 = jnp.full((3, 3), 1.35, dtype=jnp.float64)
    dt_sec = 300.0

    # Baseline without dd_conv
    out_raw = vdiff_3d_step(state_aero, met, dt_sec)
    # Coupled with dd_conv and default dens1 (from met)
    out_dd_default = vdiff_3d_step(state_aero, met, dt_sec, dd_conv=dd_conv)
    # Coupled with dd_conv and explicit external dens1 != met.airdens[0]
    out_dd_ext = vdiff_3d_step(state_aero, met, dt_sec, dd_conv=dd_conv, dens1=ext_dens1)
    # Gas-only reference with dd_conv and external dens1
    ref_gas_ext = vdiff_3d_step(state_gas, met, dt_sec, dd_conv=dd_conv, dens1=ext_dens1)

    # 1. Gas ddep matches gas-only physical [kg ha^-1] to machine precision
    np.testing.assert_allclose(out_dd_ext.ddep, ref_gas_ext.ddep, rtol=1e-13, atol=1e-15)
    assert float(jnp.max(jnp.abs(out_dd_ext.ddep))) > 0.0

    # 2. NR ddep remains strictly [ppmV * m], completely unaffected by dd_conv / dens1
    assert float(jnp.max(jnp.abs(out_raw.nr_ddep))) > 0.0
    np.testing.assert_allclose(out_dd_default.nr_ddep, out_raw.nr_ddep, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(out_dd_ext.nr_ddep, out_raw.nr_ddep, rtol=1e-13, atol=1e-15)

    # 3. Aerosol ddep remains strictly [ug m^-2, # m^-2, m^2 m^-2] scaled by rho[0],
    #    unaffected by dd_conv or external dens1 != rho[0]
    assert float(jnp.max(jnp.abs(out_raw.aero_ddep.mass))) > 0.0
    np.testing.assert_allclose(out_dd_default.aero_ddep.mass, out_raw.aero_ddep.mass, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(out_dd_ext.aero_ddep.mass, out_raw.aero_ddep.mass, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(out_dd_ext.aero_ddep.num, out_raw.aero_ddep.num, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(out_dd_ext.aero_ddep.srf, out_raw.aero_ddep.srf, rtol=1e-13, atol=1e-15)

    # 4. Guard: dens1 without dd_conv raises ValueError identically to vdiff_step
    with pytest.raises(ValueError, match="dens1 cannot be specified"):
        vdiff_3d_step(state_aero, met, dt_sec, dd_conv=None, dens1=ext_dens1)


def test_compute_pm25_cunningham_slip_parity_and_hetchem_srf_clamp(
    aero_table: AeroTable,
    soa_table: SoaTable,
) -> None:
    """`compute_pm25` matches CMAQ `aerosol_inlets.F` (Jiang 2006 slip B=0.21470 um) and `hetchem_update_aero_srf` clamps out-of-range sigma_g."""
    case = _make_0d_case(aero_table, soa_table, "urban_polluted")
    st = case["state"]
    modal_wet = getpar(aero_table, st, wet=True, fixed_sg=False, minchk=True)
    dry_mode_mass = np.sum(
        np.where(np.asarray(aero_table.dry_mass_mask), np.asarray(st.mass), 0.0), axis=0
    )

    # Verify exact Jiang et al. (2006) Eq. 2 / CMAQ aerosol_inlets.F parity at PM2.5 and PM1
    b_um = 0.21470
    dg_um = np.asarray(modal_wet.dg) * 1.0e6
    lnsg = np.asarray(modal_wet.lnsg)
    rhop = np.asarray(modal_wet.dens)
    for d_ad_um in (2.5, 1.0):
        d_st_um = 0.5 * (
            np.sqrt(b_um**2 + 4.0 * d_ad_um * (d_ad_um + b_um) * 1000.0 / rhop) - b_um
        )
        erfarg = (np.log(d_st_um) - np.log(dg_um)) / (math.sqrt(2.0) * lnsg) - 3.0 * lnsg / math.sqrt(2.0)
        fpm_ref = 0.5 * (1.0 + np.asarray(jax.lax.erf(jnp.asarray(erfarg))))
        expected = float(np.sum(fpm_ref * dry_mode_mass))
        got = float(compute_pm25(aero_table, st, dry=True, aerodynamic=True, cutoff_m=d_ad_um * 1.0e-6))
        np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-15)

    # Verify finite AD of compute_pm25 w.r.t. mass, num, srf
    g_st = jax.grad(lambda s: compute_pm25(aero_table, s, dry=True, aerodynamic=True))(st)
    for leaf in jax.tree_util.tree_leaves(g_st):
        assert np.all(np.isfinite(np.asarray(leaf)))

    # Verify hetchem_update_aero_srf matches HETCHEM_EXTRACT_AERO GETPAR clamping when sigma_g > 2.5001
    # Shrink srf drastically so raw sigma_g exceeds MAX_SIGMA_G=2.5001
    st_oob = AeroState(mass=st.mass, num=st.num, srf=st.srf * 0.05)
    st_post = AeroState(
        mass=st_oob.mass.at[aero_table.aso4_idx, IACC].multiply(1.2),
        num=st_oob.num,
        srf=st_oob.srf,
    )
    updated = hetchem_update_aero_srf(aero_table, st_oob, st_post, minchk=True)

    # Expected: GETPAR-clamped wet M2 converted to dry M2_init, then scaled by (M3_dry_post/M3_dry_pre)^(2/3)
    mw_pre = getpar(aero_table, st_oob, wet=True, fixed_sg=False, minchk=True)
    _, _, m3_dry_pre, _, _ = calc_dry_wet_moments(aero_table, st_oob, minchk=True)
    _, _, m3_dry_post, _, _ = calc_dry_wet_moments(aero_table, st_post, minchk=True)
    m2_dry_clamped = mw_pre.m2 * (m3_dry_pre / mw_pre.m3) ** (2.0 / 3.0)
    expected_srf = PI * m2_dry_clamped * (m3_dry_post / m3_dry_pre) ** (2.0 / 3.0)
    np.testing.assert_allclose(updated.srf, expected_srf, rtol=1e-13, atol=1e-18)

    # Verify HGIIAER / PHGRXN is included in _RXN_COUNTER_NAMES
    assert "HGIIAER" in _RXN_COUNTER_NAMES
    assert "PHGRXN" in _RXN_COUNTER_NAMES
