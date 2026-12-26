"""Combined v1.1.1 integration tests: Kz per step + ISORROPIA P13 (cmaq) + solar per step + surface albedo.

Covers:
1. Coupled gas-chemistry + AERO7 (with active P13 cells) + inline photolysis +
   per-step Kz + per-step solar + spectral surface albedo: first-order AD
   (grad + JVP) vs central finite differences, plus second-order HVP vs central
   finite differences of grad.
2. End-to-end 00 UTC restart check via ``scripts/run_12se1_gpu.py``: 2 hours in
   one run (23:00 -> 01:00 UTC) equals 1 hour + restart + 1 hour bit-for-bit with
   all four v1.1.1 changes enabled.
"""
from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero import AeroState, build_aero_mech_map
from cmaq_jax.aq_data import build_aq_data_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.cldproc import CloudMet3D
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    PhotMet3D,
    PhotOmiMaps,
    State3D,
    _cloud_czangle_cosz,
    run_3d_hour,
)
from cmaq_jax.eddyx import compute_vdiff_met_from_mcip
from cmaq_jax.io_cmaq import (
    save_grid_bundle,
    save_hourly_met_bundle,
    save_init_state_bundle,
)
from cmaq_jax.isorropia import IsorropiaCompat, _cmaq_p13_prealloc
from cmaq_jax.mechanisms import get_mechanism_spec
from cmaq_jax.phot import solar_geometry
from cmaq_jax.phot_data import (
    build_daily_omi_maps,
    load_csqy_data,
    load_omi_table,
    load_optics_data,
    seasonal_strat_o3_min,
)
from cmaq_jax.solvers.ros3 import ROS3Config

_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def coupled_tables():
    spec = get_mechanism_spec("cb6r5_ae7_aq")
    model = CB6r5Model.from_mechanism(spec.name)
    aero_map = build_aero_mech_map(model.mech, mech_name=spec.name)
    aero_table = aero_map.aero_table
    aq_table = build_aq_data_table(
        gc_nml_path=spec.gc_nml_path,
        ae_nml_path=spec.ae_nml_path,
        nr_nml_path=spec.nr_nml_path,
        aero_table=aero_table,
        gc_species_override=model.mech.species,
        nr_species_override=aero_map.nr_names,
    )
    phot_table = load_csqy_data(model.mech, path=spec.csqy_path)
    optics_table = load_optics_data()
    return model, aero_map, aero_table, aq_table, phot_table, optics_table


def _make_coupled_grid() -> Grid3D:
    # Mixed NLCD40-like MODIS reference weights (deciduous forest + crops + water)
    alb_ref = np.zeros((20, 2, 3), dtype=np.float64)
    alb_ref[3, 0, :] = 0.65 * 0.938   # deciduous forest
    alb_ref[11, 0, :] = 0.35 * 1.176  # cultivated crops
    alb_ref[12, 1, :2] = 0.50 * 1.133 # urban
    alb_ref[16, 1, :2] = 0.50         # water
    alb_ref[16, 1, 2] = 1.0           # pure ocean water
    lat_np = np.array([[33.5, 34.0, 34.5], [35.0, 35.5, 36.0]], dtype=np.float64)
    lon_np = np.array([[-85.0, -84.0, -83.0], [-85.0, -84.0, -83.0]], dtype=np.float64)
    omi_dict = build_daily_omi_maps(load_omi_table(), lat_np, lon_np, [2022182, 2022183])
    phot_omi = PhotOmiMaps(
        jdates=jnp.asarray(omi_dict["phot_omi_jdates"], dtype=jnp.int32),
        t_prev=jnp.asarray(omi_dict["phot_omi_t_prev"], dtype=jnp.float64),
        t_next=jnp.asarray(omi_dict["phot_omi_t_next"], dtype=jnp.float64),
        prev_idx=jnp.asarray(omi_dict["phot_omi_prev_idx"], dtype=jnp.int32),
        next_idx=jnp.asarray(omi_dict["phot_omi_next_idx"], dtype=jnp.int32),
        maps=jnp.asarray(omi_dict["phot_omi_maps"], dtype=jnp.float64),
        weights=jnp.asarray(omi_dict["phot_omi_weights"], dtype=jnp.float64),
        polar=jnp.asarray(omi_dict["phot_omi_polar"], dtype=jnp.float64),
        meta=jnp.asarray(omi_dict["phot_omi_meta"], dtype=jnp.float64),
    )
    return Grid3D(
        dx1=jnp.asarray(12000.0, dtype=jnp.float64),
        dx2=jnp.asarray(12000.0, dtype=jnp.float64),
        x3face=jnp.linspace(1.0, 0.0, 5, dtype=jnp.float64),
        purb=jnp.full((2, 3), 30.0, dtype=jnp.float64),
        lat=jnp.asarray(lat_np, dtype=jnp.float64),
        lon=jnp.asarray(lon_np, dtype=jnp.float64),
        phot_alb_ref=jnp.asarray(alb_ref, dtype=jnp.float64),
        phot_alb_scheme="NLCD40",
        phot_omi_maps=phot_omi,
    )


def _make_coupled_state_with_p13(model: CB6r5Model, aero_map, aero_table) -> State3D:
    """Create a coupled 3D gas + NR + AERO7 state containing crustal-rich P13 cells."""
    nz, ny, nx = 4, 2, 3
    n_spc = model.mech.n_species
    n_nr = aero_map.n_nr

    conc = jnp.zeros((nz, ny, nx, n_spc), dtype=jnp.float64)
    conc = conc.at[..., model.mech.species_index["O3"]].set(0.042)
    conc = conc.at[..., model.mech.species_index["NO2"]].set(0.004)
    conc = conc.at[..., model.mech.species_index["NO"]].set(0.001)
    conc = conc.at[..., model.mech.species_index["HNO3"]].set(0.0005)
    conc = conc.at[..., model.mech.species_index["SO2"]].set(1.0e-6)
    conc = conc.at[..., model.mech.species_index["CO"]].set(0.150)
    conc = conc.at[..., model.mech.species_index["FORM"]].set(0.002)
    conc = conc.at[..., model.mech.species_index["HCL"]].set(0.00005)

    nr_conc = jnp.zeros((nz, ny, nx, n_nr), dtype=jnp.float64)
    nh3_nr_idx = aero_map.nr_names.index("NH3")
    nr_conc = nr_conc.at[..., nh3_nr_idx].set(0.0003)

    # Crustal-rich fine-mode composition in row 0 matching _P13_CASES["lower_limit"]
    # (SO4RAT >= 2, CRNARAT >= 2, CRRAT > 2, excess NO3 where CALCP13 != exact)
    # plus a sulfate-rich non-P13 row 1 for contrast.
    p13_cell = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.05, "ANO3I": 0.20, "ANH4I": 0.05, "AH2OI": 0.10,
            "ASO4J": 0.43, "ANO3J": 2.28, "ANH4J": 0.31, "ACLJ": 0.14,
            "ACAJ": 0.48, "AKJ": 0.04, "AMGJ": 0.10, "ANAJ": 0.12, "AH2OJ": 1.20,
            "ASOIL": 0.30, "ACORS": 0.10, "ASO4K": 0.02, "AH2OK": 0.02,
        },
        dg_dry=(2.0e-8, 1.2e-7, 1.0e-6),
        sigma_g=(1.70, 2.00, 2.20),
    )
    non_p13_cell = AeroState.from_modal_params(
        aero_table,
        {
            "ASO4I": 0.05, "ANO3I": 0.02, "ANH4I": 0.03, "AH2OI": 0.08,
            "ASO4J": 2.50, "ANO3J": 0.30, "ANH4J": 0.90, "ACLJ": 0.05,
            "ACAJ": 0.02, "AKJ": 0.01, "AMGJ": 0.01, "ANAJ": 0.02, "AH2OJ": 1.20,
            "ASOIL": 0.10, "ACORS": 0.05, "ASO4K": 0.02, "AH2OK": 0.02,
        },
        dg_dry=(2.0e-8, 1.2e-7, 1.0e-6),
        sigma_g=(1.70, 2.00, 2.20),
    )

    # Confirm the crustal-rich fine-mode total composition triggers P13 (with HNO3/NH3/HCl gases).
    mw = np.asarray(aero_table.mw)
    i_map = {name: aero_table.species_index[name] for name in ("ANA", "ASO4", "ANH4", "ANO3", "ACL", "ACA", "AK", "AMG")}
    m_p13 = np.asarray(p13_cell.mass)
    wi_check = np.array([
        np.sum(m_p13[i_map["ANA"], :2]) / mw[i_map["ANA"]] * 1e-6,
        np.sum(m_p13[i_map["ASO4"], :2]) / mw[i_map["ASO4"]] * 1e-6,
        np.sum(m_p13[i_map["ANH4"], :2]) / mw[i_map["ANH4"]] * 1e-6 + 0.0003 * 40.9e-6,
        np.sum(m_p13[i_map["ANO3"], :2]) / mw[i_map["ANO3"]] * 1e-6 + 0.0005 * 40.9e-6,
        np.sum(m_p13[i_map["ACL"], :2]) / mw[i_map["ACL"]] * 1e-6 + 0.00005 * 40.9e-6,
        np.sum(m_p13[i_map["ACA"], :2]) / mw[i_map["ACA"]] * 1e-6,
        np.sum(m_p13[i_map["AK"], :2]) / mw[i_map["AK"]] * 1e-6,
        np.sum(m_p13[i_map["AMG"], :2]) / mw[i_map["AMG"]] * 1e-6,
    ])
    assert bool(_cmaq_p13_prealloc(jnp.asarray(wi_check)).is_p13), wi_check

    mass_3d = np.broadcast_to(np.asarray(non_p13_cell.mass)[None, None, None], (nz, ny, nx, aero_table.n_aerospc, 3)).copy()
    num_3d = np.broadcast_to(np.asarray(non_p13_cell.num)[None, None, None], (nz, ny, nx, 3)).copy()
    srf_3d = np.broadcast_to(np.asarray(non_p13_cell.srf)[None, None, None], (nz, ny, nx, 3)).copy()
    # Put P13 cells across row 0 (all layers)
    mass_3d[:, 0, :, :, :] = np.asarray(p13_cell.mass)[None, None, :, :]
    num_3d[:, 0, :, :] = np.asarray(p13_cell.num)[None, None, :]
    srf_3d[:, 0, :, :] = np.asarray(p13_cell.srf)[None, None, :]

    aero = AeroState(
        mass=jnp.asarray(mass_3d, dtype=jnp.float64),
        num=jnp.asarray(num_3d, dtype=jnp.float64),
        srf=jnp.asarray(srf_3d, dtype=jnp.float64),
    )
    return State3D.from_conc(conc, aero=aero, nr_conc=nr_conc)


def _make_coupled_met(
    model: CB6r5Model,
    aero_map,
    aero_table,
    grid: Grid3D,
    jdate: int,
    jtime: int,
    *,
    temp_offset: float = 0.0,
    hfx_val: float = 40.0,
    lh_val: float = 60.0,
    ustar_val: float = 0.35,
    pbl_val: float = 450.0,
) -> Met3D:
    nz, ny, nx = 4, 2, 3
    n_spc = model.mech.n_species
    n_nr = aero_map.n_nr
    n_het = model.rtab.n_hetero

    zf_1d = jnp.array([40.0, 140.0, 400.0, 1200.0], dtype=jnp.float64)
    zh_1d = jnp.array([20.0, 90.0, 270.0, 800.0], dtype=jnp.float64)
    zf = jnp.broadcast_to(zf_1d[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(zh_1d[:, None, None], (nz, ny, nx))
    temp = jnp.broadcast_to((jnp.array([291.0, 290.0, 288.0, 284.0]) + temp_offset)[:, None, None], (nz, ny, nx))
    pres = jnp.broadcast_to(jnp.array([1.0, 0.985, 0.95, 0.87])[:, None, None], (nz, ny, nx))
    # RH ~ 75% (smooth interior of ZSR PCHIP knots, off exact 0.01 grid)
    h2o = jnp.full((nz, ny, nx), 1.48e4, dtype=jnp.float64)
    qv = h2o * (1.0e-6 * 18.01528 / 28.9628)
    airdens = (pres * 101325.0) / (287.05 * temp * (1.0 + 0.608 * qv))
    dz = jnp.diff(jnp.concatenate([jnp.array([0.0]), zf_1d]))
    rhoj = airdens * dz[:, None, None]

    u = jnp.full((nz, ny, nx + 1), 1.5, dtype=jnp.float64)
    v = jnp.full((nz, ny + 1, nx), 0.5, dtype=jnp.float64)
    pbl = jnp.full((ny, nx), pbl_val, dtype=jnp.float64)
    ustar = jnp.full((ny, nx), ustar_val, dtype=jnp.float64)
    hfx = jnp.full((ny, nx), hfx_val, dtype=jnp.float64)
    lh = jnp.full((ny, nx), lh_val, dtype=jnp.float64)

    vmet = compute_vdiff_met_from_mcip(
        u, v, zf, zh, temp, pres * 101325.0, qv, airdens, pbl, ustar,
        hfx=hfx, lh=lh, purb=grid.purb, cstaguv=True,
    )

    yr = float(jdate // 1000)
    doy = float(jdate % 1000)
    utc = (jtime // 10000) + ((jtime // 100) % 100) / 60.0 + (jtime % 100) / 3600.0
    cos_sza, _, rsqd, lsun_2d = solar_geometry(yr, doy, utc, grid.lat, grid.lon)
    cosz_cld = _cloud_czangle_cosz(jnp.asarray(doy), jnp.asarray(utc), grid.lat, grid.lon)

    phot_met = PhotMet3D(
        cos_sza=cos_sza,
        rsqd=rsqd,
        zsfc=jnp.full((ny, nx), 200.0, dtype=jnp.float64),
        total_o3_col=jnp.full((ny, nx), 300.0, dtype=jnp.float64),
        owater_frac=jnp.zeros((ny, nx), dtype=jnp.float64),
        seaice_frac=jnp.zeros((ny, nx), dtype=jnp.float64),
        snow_frac=jnp.zeros((ny, nx), dtype=jnp.float64),
    )
    cloud_met = CloudMet3D(
        qc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qi=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qr=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qs=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qg=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        rn=jnp.zeros((ny, nx), dtype=jnp.float64),
        rc=jnp.zeros((ny, nx), dtype=jnp.float64),
        lwmask=jnp.ones((ny, nx), dtype=jnp.float64),
        cosz=cosz_cld,
    )

    emis = jnp.zeros((ny, nx, n_spc), dtype=jnp.float64)
    emis = emis.at[:, :, model.mech.species_index["NO"]].set(1.5e-6)
    emis = emis.at[:, :, model.mech.species_index["NO2"]].set(3.0e-7)
    nr_emis = jnp.zeros((ny, nx, n_nr), dtype=jnp.float64)
    nr_emis = nr_emis.at[:, :, aero_map.nr_names.index("NH3")].set(2.0e-6)
    aero_emis = AeroState(
        mass=jnp.zeros((ny, nx, aero_table.n_aerospc, 3), dtype=jnp.float64),
        num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
    )
    aero_vd = AeroState(
        mass=jnp.zeros((ny, nx, aero_table.n_aerospc, 3), dtype=jnp.float64),
        num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
    )

    return Met3D(
        rhoj=rhoj,
        u=u,
        v=v,
        bcon=None,
        zf=zf,
        zh=zh,
        kz=vmet.kz,
        pbl=pbl,
        hol=vmet.hol,
        convct=vmet.convct,
        lcbl=vmet.lcbl,
        temp=temp,
        pres=pres,
        h2o=h2o,
        rj=None,
        het=jnp.zeros((nz, ny, nx, n_het), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.broadcast_to(lsun_2d[None, :, :], (nz, ny, nx)),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=emis,
        airdens=airdens,
        aero_vd=aero_vd,
        aero_emis=aero_emis,
        nr_vd=jnp.zeros((ny, nx, n_nr), dtype=jnp.float64),
        nr_emis=nr_emis,
        phot_met=phot_met,
        cloud_met=cloud_met,
        lai=jnp.full((ny, nx), 2.5, dtype=jnp.float64),
        ustar=ustar,
        hfx=hfx,
        lh=lh,
        solar_jdate=jnp.asarray(jdate, dtype=jnp.int32),
        solar_jtime=jnp.asarray(jtime, dtype=jnp.int32),
    )


def test_coupled_chem_aero_p13_kz_solar_grad_and_hvp_vs_fd(coupled_tables) -> None:
    """Coupled chem + aero (with active P13 cells) + Kz + solar: grad and HVP match central FD."""
    model, aero_map, aero_table, _, phot_table, optics_table = coupled_tables
    grid = _make_coupled_grid()
    st0 = _make_coupled_state_with_p13(model, aero_map, aero_table)
    met0 = _make_coupled_met(model, aero_map, aero_table, grid, 2022182, 160000, temp_offset=0.0, hfx_val=40.0, lh_val=60.0)
    met1 = _make_coupled_met(model, aero_map, aero_table, grid, 2022182, 170000, temp_offset=1.0, hfx_val=80.0, lh_val=90.0)

    o3_i = model.mech.species_index["O3"]
    no2_i = model.mech.species_index["NO2"]
    ano3_i = aero_table.species_index["ANO3"]
    anh4_i = aero_table.species_index["ANH4"]

    common_kw = dict(
        n_steps=2,
        dt_sec=300.0,
        chem_solver="ros3",
        ros3_config=ROS3Config(rtol=1e-5, atol=1e-9, max_steps=512),
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=4,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        aero_map=aero_map,
        enable_aero=True,
        volinorg_n_substeps=4,
        aero_minchk=False,
        aero_icbc_check=False,
        volinorg_stop_grad_coarse_rev=True,
        phot_table=phot_table,
        optics_table=optics_table,
        o3_idx=o3_i,
        no2_idx=no2_i,
        enable_inline_phot=True,
        enable_phot_aero_optics=False,
        enable_cldproc=False,
        kz_per_step=True,
        solar_per_step=True,
        phot_surface_albedo=True,
        phot_o3_column_timing="cmaq",
        min_strat_o3_frac=jnp.asarray(seasonal_strat_o3_min(2022182, 5000.0), dtype=jnp.float64),
        return_ros3_diagnostics=True,
    )

    # Confirm P13 cmaq genuinely affects row-0 aerosol nitrate vs exact (P13 cells are active!).
    hr_cmaq = run_3d_hour(
        model.rtab, model.ktab, st0, met0, grid, met_end=met1,
        isorropia_compat=IsorropiaCompat(p13="cmaq"), **common_kw,
    )
    hr_exact = run_3d_hour(
        model.rtab, model.ktab, st0, met0, grid, met_end=met1,
        isorropia_compat=IsorropiaCompat(p13="exact"), **common_kw,
    )
    assert int(hr_cmaq.ros3_diag.unfinished_cells) == 0
    no3_row0_cmaq = float(jnp.mean(hr_cmaq.aero_aconc.mass[0, 0, :, ano3_i, 1]))
    no3_row0_exact = float(jnp.mean(hr_exact.aero_aconc.mass[0, 0, :, ano3_i, 1]))
    assert abs(no3_row0_cmaq - no3_row0_exact) > 1e-3, (no3_row0_cmaq, no3_row0_exact)

    # Differentiable scalar loss combining surface O3 [ppb] + P13 fine NO3 & NH4 [ug/m3]
    # Control vector u = (gas_emis_scale, nh3_emis_scale)
    def _loss(u: jax.Array) -> jax.Array:
        m0 = dataclasses.replace(met0, emis=met0.emis * u[0], nr_emis=met0.nr_emis * u[1])
        m1 = dataclasses.replace(met1, emis=met1.emis * u[0], nr_emis=met1.nr_emis * u[1])
        hr = run_3d_hour(
            model.rtab, model.ktab, st0, m0, grid, met_end=m1,
            isorropia_compat=IsorropiaCompat(p13="cmaq"),
            **{k: v for k, v in common_kw.items() if k != "return_ros3_diagnostics"},
        )
        o3_term = jnp.mean(hr.aconc[0, :, :, o3_i]) * 1.0e3
        no3_term = jnp.mean(hr.aero_aconc.mass[0, :, :, ano3_i, 1])
        nh4_term = jnp.mean(hr.aero_aconc.mass[0, :, :, anh4_i, 1])
        return o3_term + 10.0 * no3_term + 10.0 * nh4_term

    u0 = jnp.array([1.0, 1.0], dtype=jnp.float64)
    v_dir = jnp.array([0.8, -0.6], dtype=jnp.float64)

    f_jit = jax.jit(_loss)
    g_jit = jax.jit(jax.grad(_loss))
    g_ad = np.asarray(g_jit(u0))
    _, jvp_ad = jax.jvp(_loss, (u0,), (v_dir,))
    _, hvp_ad = jax.jvp(g_jit, (u0,), (v_dir,))
    hvp_ad = np.asarray(hvp_ad)

    assert np.all(np.isfinite(g_ad)), g_ad
    assert np.isfinite(float(jvp_ad))
    assert np.all(np.isfinite(hvp_ad)), hvp_ad

    eps = 1.0e-5
    g_fd = np.zeros(2, dtype=np.float64)
    for j in range(2):
        du = jnp.zeros(2, dtype=jnp.float64).at[j].set(eps)
        g_fd[j] = (float(f_jit(u0 + du)) - float(f_jit(u0 - du))) / (2.0 * eps)

    hvp_fd = (np.asarray(g_jit(u0 + eps * v_dir)) - np.asarray(g_jit(u0 - eps * v_dir))) / (2.0 * eps)

    print(f"\nCombined AD grad={g_ad} vs FD={g_fd}")
    print(f"Combined AD HVP ={hvp_ad} vs FD={hvp_fd}")
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(float(jvp_ad), float(np.dot(g_ad, v_dir)), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hvp_ad, hvp_fd, rtol=5e-3, atol=1e-5)


def test_restart_equivalence_across_00utc_all_four_on(coupled_tables, tmp_path: Path) -> None:
    """2 hours in one run equals 1 hour + restart + 1 hour across 00 UTC with all four changes on."""
    model, aero_map, aero_table, _, _, _ = coupled_tables
    grid = _make_coupled_grid()
    st0 = _make_coupled_state_with_p13(model, aero_map, aero_table)

    # Build a 3-record mini bundle spanning 23:00 UTC -> 00:00 UTC -> 01:00 UTC (across 00 UTC!)
    bundle_dir = tmp_path / "mini_bundle_00utc"
    hourly_dir = bundle_dir / "hourly"
    hourly_dir.mkdir(parents=True)

    timestamps = [(2022182, 230000), (2022183, 0), (2022183, 10000)]
    save_grid_bundle(
        bundle_dir / "grid.npz",
        grid,
        lat=np.asarray(grid.lat),
        lon=np.asarray(grid.lon),
        purb=np.asarray(grid.purb),
        phot_alb_ref=np.asarray(grid.phot_alb_ref),
        phot_alb_scheme=grid.phot_alb_scheme,
        mech_name="cb6r5_ae7_aq",
        crs_meta={
            "sdate": 2022182,
            "stime": 230000,
            "tstep": 10000,
            "n_hours": 3,
            "vgtop": 5000.0,
            "hour_jdate": np.array([t[0] for t in timestamps], dtype=np.int32),
            "hour_jtime": np.array([t[1] for t in timestamps], dtype=np.int32),
        },
        species_names=model.mech.species,
        nr_names=aero_map.nr_names,
        aero_species_names=tuple(aero_table.species_index.keys()),
    )
    save_init_state_bundle(bundle_dir / "init_state.npz", st0, dtype=np.float64)
    for idx, (jd, jt) in enumerate(timestamps):
        met = _make_coupled_met(
            model, aero_map, aero_table, grid, jd, jt,
            temp_offset=-0.5 * idx,
            hfx_val=10.0 - 15.0 * idx,   # crosses from unstable to stable across 00 UTC
            lh_val=20.0 - 5.0 * idx,
            ustar_val=0.35 - 0.05 * idx,
            pbl_val=450.0 - 80.0 * idx,
        )
        save_hourly_met_bundle(hourly_dir / f"hour_{idx:04d}.npz", met, dtype=np.float64)

    spec = importlib.util.spec_from_file_location("_run_12se1_gpu_v111", _REPO_ROOT / "scripts" / "run_12se1_gpu.py")
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)

    out_2h = tmp_path / "run_2h"
    out_p1 = tmp_path / "run_part1"
    out_p2 = tmp_path / "run_part2"

    base_yaml = f"""
shared:
  bundle_dir: {bundle_dir}
run:
  mode: forward
  precision: fp64
  dt_sec: 300.0
  steps_per_hour: 2
  physics:
    sfc_hono: true
    pvo3: false
    kz_per_step: true
    solar_per_step: true
    phot_surface_albedo: true
    phot_o3_column_timing: cmaq
    isorropia_reverse_bugfix: false
  advanced:
    chem_solver: ebi
    chem_chunk_size: 24
    isorropia_p13: cmaq
"""
    cfg_2h = tmp_path / "cfg_2h.yaml"
    cfg_2h.write_text(
        base_yaml.replace("run:\n", f"run:\n  output_dir: {out_2h}\n  start_hour: 0\n  hours: 2\n  restart:\n    restart_hours: [2]\n"),
        encoding="utf-8",
    )
    cfg_p1 = tmp_path / "cfg_p1.yaml"
    cfg_p1.write_text(
        base_yaml.replace("run:\n", f"run:\n  output_dir: {out_p1}\n  start_hour: 0\n  hours: 1\n  restart:\n    restart_hours: [1]\n"),
        encoding="utf-8",
    )
    cfg_p2 = tmp_path / "cfg_p2.yaml"
    cfg_p2.write_text(
        base_yaml.replace(
            "run:\n",
            f"run:\n  output_dir: {out_p2}\n  start_hour: 1\n  hours: 1\n  restart:\n    resume_from: {out_p1 / 'restart_hour_0001.npz'}\n    restart_hours: [2]\n",
        ),
        encoding="utf-8",
    )

    s_2h = run_mod.main([str(cfg_2h)])
    s_p1 = run_mod.main([str(cfg_p1)])
    s_p2 = run_mod.main([str(cfg_p2)])
    assert (
        s_2h["kz_per_step"] is True
        and s_2h["solar_per_step"] is True
        and s_2h["phot_surface_albedo"] is True
        and s_2h["phot_o3_column_timing"] == "cmaq"
        and s_2h["isorropia_p13"] == "cmaq"
    )
    assert "phot_alb_ref (grid.npz)" not in s_2h.get("defaults_in_use", {})
    assert "phot_omi_maps (grid.npz)" not in s_2h.get("defaults_in_use", {})
    assert s_p1["kz_per_step"] is True and s_p2["solar_per_step"] is True and s_p2["phot_surface_albedo"] is True and s_p2["phot_o3_column_timing"] == "cmaq"

    # Compare hour-1 ACONC/AELMO and hour-2 final restart state bit-for-bit across 00 UTC.
    for fname in ("aconc_aelmo_hour_0001.npz", "restart_hour_0002.npz"):
        a = np.load(out_2h / fname)
        b = np.load(out_p2 / fname)
        assert set(a.files) == set(b.files), fname
        for k in sorted(a.files):
            if a[k].dtype.kind in ("f", "i", "u", "b"):
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{fname}:{k}")
