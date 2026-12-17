"""Fast CPU smoke tests for scripts/evaluate_12se1.py and scripts/verify_12se1_sensitivities.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from cmaq_jax.aelmo import compute_aelmo, save_aconc_and_aelmo_npz
from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import State3D
from cmaq_jax.io_cmaq import save_init_state_bundle
from cmaq_jax.state import AeroState

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_evaluate_12se1_smoke(tmp_path: Path) -> None:
    """Smoke-test scripts/evaluate_12se1.py across ACONC, ELMO1, WETDEP1, DRYDEP, CGRID, and baseline delta."""
    netCDF4 = pytest.importorskip("netCDF4")
    eval_mod = _load_script("scripts/evaluate_12se1.py", "evaluate_12se1")

    model = CB6r5Model.from_def()
    aero_table = build_aero_mech_map(model.mech).aero_table
    nz, ny, nx = 3, 2, 3
    n_spc = model.mech.n_species
    o3_i = model.mech.species_index["O3"]
    no2_i = model.mech.species_index["NO2"]
    so2_i = model.mech.species_index["SO2"]
    hno3_i = model.mech.species_index["HNO3"]

    jax_dir = tmp_path / "jax_out"
    ref_dir = tmp_path / "epa_ref"
    out_dir = tmp_path / "eval_out"
    jax_dir.mkdir()
    ref_dir.mkdir()

    # Build 2 hours of synthetic CMAQ-JAX hourly outputs + a 24h restart checkpoint
    gas_aconc = np.full((nz, ny, nx, n_spc), 1.0e-6, dtype=np.float64)
    gas_aconc[:, :, :, o3_i] = 0.050  # 50 ppbV
    gas_aconc[:, :, :, no2_i] = 0.004  # 4 ppbV
    gas_aconc[:, :, :, so2_i] = 0.001  # 1 ppbV
    gas_aconc[:, :, :, hno3_i] = 0.0005

    aero_mass = np.zeros((nz, ny, nx, aero_table.n_aerospc, 3), dtype=np.float64)
    aero_mass[:, :, :, aero_table.aso4_idx, 1] = 2.0
    aero_mass[:, :, :, aero_table.ano3_idx, 1] = 0.8
    aero_mass[:, :, :, aero_table.anh4_idx, 1] = 0.9
    aero_mass[:, :, :, aero_table.ana_idx, 1] = 0.4
    aero_mass[:, :, :, aero_table.acl_idx, 1] = 0.5
    aero_num = np.broadcast_to(np.array([1.0e9, 1.0e9, 1.0e5]), (nz, ny, nx, 3)).copy()
    aero_srf = np.broadcast_to(np.array([1.0e-5, 1.0e-4, 1.0e-5]), (nz, ny, nx, 3)).copy()
    ae_state = AeroState(mass=aero_mass, num=aero_num, srf=aero_srf)
    aelmo = compute_aelmo(aero_table, ae_state)

    ddep = np.zeros((ny, nx, n_spc), dtype=np.float64)
    ddep[:, :, o3_i] = 1.5
    ddep[:, :, so2_i] = 0.4
    wdep = np.zeros((ny, nx, n_spc), dtype=np.float64)
    wdep[:, :, so2_i] = 0.02
    wdep[:, :, hno3_i] = 0.05
    aero_wdep = AeroState(
        mass=np.full((ny, nx, aero_table.n_aerospc, 3), 0.01, dtype=np.float64),
        num=np.zeros((ny, nx, 3), dtype=np.float64),
        srf=np.zeros((ny, nx, 3), dtype=np.float64),
    )
    aero_ddep = AeroState(
        mass=np.full((ny, nx, aero_table.n_aerospc, 3), 500.0, dtype=np.float64),
        num=np.zeros((ny, nx, 3), dtype=np.float64),
        srf=np.zeros((ny, nx, 3), dtype=np.float64),
    )
    hp_wdep = np.full((ny, nx), 0.1, dtype=np.float64)

    for h in range(2):
        # Add mild spatial/temporal variation so R^2 is well-defined
        scale = 1.0 + 0.1 * h + np.linspace(-0.05, 0.05, ny * nx).reshape(1, ny, nx, 1)
        save_aconc_and_aelmo_npz(
            jax_dir / f"aconc_aelmo_hour_{h:04d}.npz",
            gas_aconc=gas_aconc * scale,
            aelmo={k: np.asarray(v) * (1.0 + 0.1 * h) for k, v in aelmo.items()},
            ddep=ddep * (1.0 + 0.1 * h),
            aero_ddep=aero_ddep,
            wdep=wdep * (1.0 + 0.1 * h),
            aero_wdep=aero_wdep,
            hp_wdep=hp_wdep,
            gas_species=model.mech.species,
        )

    st_end = State3D.from_conc(gas_aconc, aero=ae_state)
    save_init_state_bundle(jax_dir / "restart_hour_0024.npz", st_end)
    (jax_dir / "run_summary.json").write_text(
        json.dumps({"git_sha": "deadbeef1234", "git_dirty": False, "atol": 1e-7, "ros3_max_steps": 128}),
        encoding="utf-8",
    )

    # Create matching synthetic official EPA NetCDF files
    def _mk_nc(path: Path, n_t: int, n_l: int, data_map: dict[str, np.ndarray]) -> None:
        with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
            ds.createDimension("TSTEP", n_t)
            ds.createDimension("LAY", n_l)
            ds.createDimension("ROW", ny)
            ds.createDimension("COL", nx)
            for k, arr in data_map.items():
                ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = arr

    sp_var = np.linspace(-0.05, 0.05, ny * nx).reshape(1, 1, ny, nx)
    t_var = np.array([1.0, 1.1]).reshape(2, 1, 1, 1)
    _mk_nc(
        ref_dir / "CCTM_ACONC_v6_20220701.nc",
        2,
        1,
        {
            "O3": 0.048 * (t_var + sp_var),
            "NO2": 0.004 * (t_var + sp_var),
            "SO2": 0.001 * (t_var + sp_var),
            "HNO3": 0.0005 * (t_var + sp_var),
        },
    )
    pm25_ref = float(np.mean(aelmo["PM25_TOT"][0]))
    _mk_nc(
        ref_dir / "CCTM_ELMO1_DEFAULT_v6_20220701.nc",
        2,
        1,
        {
            "PM25": pm25_ref * (t_var + sp_var * 0.5),
            "PM25_SO4": 2.0 * (t_var + sp_var * 0.5),
        },
    )
    _mk_nc(
        ref_dir / "CCTM_WETDEP1_v6_20220701.nc",
        2,
        1,
        {
            "SO2": 0.02 * (t_var + sp_var),
            "HNO3": 0.05 * (t_var + sp_var),
            "ASO4J": 0.01 * np.ones((2, 1, ny, nx)),
            "HPLUS": 0.001 * np.ones((2, 1, ny, nx)),
        },
    )
    _mk_nc(
        ref_dir / "CCTM_DRYDEP_v6_20220701.nc",
        2,
        1,
        {
            "O3": 0.03 * (t_var + sp_var),
            "ASO4J": 0.005 * np.ones((2, 1, ny, nx)),
        },
    )
    _mk_nc(
        ref_dir / "CCTM_CGRID_v6_20220701.nc",
        1,
        nz,
        {
            "O3": gas_aconc[None, :, :, :, o3_i],
            "ASO4J": aero_mass[None, :, :, :, aero_table.aso4_idx, 1],
        },
    )

    # Synthetic previous baseline surface_48h.npz
    base_npz = tmp_path / "baseline_surface.npz"
    np.savez(
        base_npz,
        gas_O3=np.full((2, ny, nx), 0.040, dtype=np.float32),
        aelmo_PM25_TOT=np.full((2, ny, nx), pm25_ref * 0.8, dtype=np.float32),
    )

    cfg_ev1 = tmp_path / "eval_smoke.json"
    cfg_ev1.write_text(
        json.dumps(
            {
                "jax_dir": str(jax_dir),
                "ref_dir": str(ref_dir),
                "output_dir": str(out_dir),
                "baseline_npz": str(base_npz),
                "dates": "2022-07-01",
                "no_plots": True,
                "allow_constant_rho1": True,
                "ref_solver": "ebi",
                "ref_sync_step": "advstep",
            }
        ),
        encoding="utf-8",
    )
    summary = eval_mod.main([str(cfg_ev1)])
    assert summary["non_finite_count"] == 0
    assert "O3" in summary["surface_gas_ppb"]
    assert "p95_abs_diff" in summary["surface_gas_ppb"]["O3"]
    assert "p99_abs_diff" in summary["surface_gas_ppb"]["O3"]
    assert summary["ref_provenance"]["ref_solver"] == "ebi"
    assert summary["ref_provenance"]["ref_sync_step"] == "advstep"
    assert "CCTM_ACONC_v6_20220701.nc" in summary["ref_provenance"]["files"]
    assert summary["jax_run_provenance"]["git_sha"] == "deadbeef1234"
    assert summary["jax_run_provenance"]["git_dirty"] is False
    assert "PM25_TOT" in summary["surface_elmo_ugm3"]
    assert "SO2" in summary["wetdep_kg_ha"]
    assert "HPLUS" in summary["wetdep_kg_ha"]
    assert "O3" in summary["drydep_kg_ha"]
    assert "hour_0024" in summary["aloft_cgrid"]
    assert "O3" in summary["baseline_delta"]
    assert (out_dir / "eval_summary.json").is_file()

    surface_npz = out_dir / "surface_48h.npz"
    assert surface_npz.is_file()
    assert summary["surface_npz"] == str(surface_npz)
    with np.load(surface_npz) as sd:
        assert sd["gas_O3"].shape == (2, ny, nx)
        for key in (
            "ref_gas_O3",
            "aelmo_PM25_TOT",
            "ref_aelmo_PM25_TOT",
            "wdep_SO2",
            "ref_wdep_SO2",
            "wdep_HPLUS",
            "ddep_O3",
            "ref_ddep_O3",
            "profile_labels",
        ):
            assert key in sd.files, f"missing {key} in surface_48h.npz"
        assert any(k.startswith("profile_") and k != "profile_labels" for k in sd.files)

    rt_out_dir = tmp_path / "eval_roundtrip"
    cfg_rt = tmp_path / "eval_roundtrip.json"
    cfg_rt.write_text(
        json.dumps(
            {
                "jax_dir": str(jax_dir),
                "ref_dir": str(ref_dir),
                "output_dir": str(rt_out_dir),
                "baseline_npz": str(surface_npz),
                "dates": "2022-07-01",
                "no_plots": True,
                "allow_constant_rho1": True,
                "ref_solver": "ebi",
                "ref_sync_step": "advstep",
            }
        ),
        encoding="utf-8",
    )
    rt_summary = eval_mod.main([str(cfg_rt)])
    for spc in ("O3", "PM25_TOT"):
        delta = rt_summary["baseline_delta"][spc]
        assert np.isclose(delta["old_nmb_pct"], delta["new_nmb_pct"], rtol=1e-4, atol=1e-4)
        assert np.isclose(delta["old_r2"], delta["new_r2"], rtol=1e-4, atol=1e-4)


def test_evaluate_12se1_hplus_units_and_nh3_hcl(tmp_path: Path) -> None:
    """Verify exact raw HPLUS [mm mol L^-1] parity and NH3/HCL/FORM/ALD2 scoring across all tables."""
    netCDF4 = pytest.importorskip("netCDF4")
    eval_mod = _load_script("scripts/evaluate_12se1.py", "evaluate_12se1_hplus")

    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    aero_table = aero_map.aero_table
    nz, ny, nx = 3, 2, 3
    n_spc = model.mech.n_species
    n_nr = aero_map.n_nr
    hcl_i = model.mech.species_index["HCL"]
    form_i = model.mech.species_index["FORM"]
    ald2_i = model.mech.species_index["ALD2"]
    nh3_i = aero_map.nh3_nr_idx
    assert nh3_i >= 0

    jax_dir = tmp_path / "jax_out"
    ref_dir = tmp_path / "epa_ref"
    out_dir = tmp_path / "eval_out"
    jax_dir.mkdir()
    ref_dir.mkdir()

    # Exact synthetic fields with spatial/temporal variation so R^2 == 1.0 and NMB == 0.0
    sp = np.linspace(0.8, 1.2, ny * nx, dtype=np.float64).reshape(ny, nx)
    gas_aconc = np.full((nz, ny, nx, n_spc), 1.0e-6, dtype=np.float64)
    gas_aconc[:, :, :, hcl_i] = 0.0002 * sp[None, :, :]   # 0.2 ppbV * sp
    gas_aconc[:, :, :, form_i] = 0.0015 * sp[None, :, :]  # 1.5 ppbV * sp
    gas_aconc[:, :, :, ald2_i] = 0.0006 * sp[None, :, :]  # 0.6 ppbV * sp
    nr_aconc = np.full((nz, ny, nx, n_nr), 1.0e-6, dtype=np.float64)
    nr_aconc[:, :, :, nh3_i] = 0.0012 * sp[None, :, :]    # 1.2 ppbV * sp

    # Raw HPLUS in [mm mol L^-1] (matching CMAQ rescld.F / convcld_acm.F -> CCTM_WETDEP1)
    hp_wdep = 5.5e-5 * sp
    wdep = np.zeros((ny, nx, n_spc), dtype=np.float64)
    wdep[:, :, hcl_i] = 0.012 * sp
    nr_wdep = np.zeros((ny, nx, n_nr), dtype=np.float64)
    nr_wdep[:, :, nh3_i] = 0.034 * sp

    # Dry deposition in [ppmV * m]; without --bundle-dir evaluate_12se1 uses fallback rho1=1.18 kg/m^3
    rho1_fallback = 1.18
    mwair = 28.9628
    ddep = np.zeros((ny, nx, n_spc), dtype=np.float64)
    ddep[:, :, hcl_i] = 0.8 * sp
    ddep[:, :, form_i] = 0.5 * sp
    ddep[:, :, ald2_i] = 0.3 * sp
    nr_ddep = np.zeros((ny, nx, n_nr), dtype=np.float64)
    nr_ddep[:, :, nh3_i] = 1.1 * sp

    t_scales = [1.0, 1.25]
    for h, ts in enumerate(t_scales):
        save_aconc_and_aelmo_npz(
            jax_dir / f"aconc_aelmo_hour_{h:04d}.npz",
            gas_aconc=gas_aconc * ts,
            nr_aconc=nr_aconc * ts,
            ddep=ddep * ts,
            nr_ddep=nr_ddep * ts,
            wdep=wdep * ts,
            nr_wdep=nr_wdep * ts,
            hp_wdep=hp_wdep * ts,
            gas_species=model.mech.species,
            nr_species=aero_map.nr_names,
            dtype=np.float64,
        )

    st_end = State3D.from_conc(gas_aconc, nr_conc=nr_aconc)
    save_init_state_bundle(jax_dir / "restart_hour_0024.npz", st_end, dtype=np.float64)

    def _mk_nc(path: Path, n_t: int, n_l: int, data_map: dict[str, np.ndarray]) -> None:
        with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
            ds.createDimension("TSTEP", n_t)
            ds.createDimension("LAY", n_l)
            ds.createDimension("ROW", ny)
            ds.createDimension("COL", nx)
            for k, arr in data_map.items():
                ds.createVariable(k, "f8", ("TSTEP", "LAY", "ROW", "COL"))[:] = arr

    t_arr = np.asarray(t_scales, dtype=np.float64).reshape(2, 1, 1, 1)
    _mk_nc(
        ref_dir / "CCTM_ACONC_v6_20220701.nc",
        2,
        1,
        {
            "HCL": 0.0002 * t_arr * sp[None, None, :, :],
            "NH3": 0.0012 * t_arr * sp[None, None, :, :],
            "FORM": 0.0015 * t_arr * sp[None, None, :, :],
            "ALD2": 0.0006 * t_arr * sp[None, None, :, :],
        },
    )
    _mk_nc(
        ref_dir / "CCTM_WETDEP1_v6_20220701.nc",
        2,
        1,
        {
            "HPLUS": 5.5e-5 * t_arr * sp[None, None, :, :],
            "HCL": 0.012 * t_arr * sp[None, None, :, :],
            "NH3": 0.034 * t_arr * sp[None, None, :, :],
        },
    )
    # Exact MW conversion matching GC/NR namelists (HCL=36.5, FORM=30.0, ALD2=44.0, NH3=17.0)
    from cmaq_jax.io_cmaq import parse_species_mw_nml
    from cmaq_jax.m3dry import DEFAULT_GC_NML_PATH, DEFAULT_NR_NML_PATH

    mw_map = {}
    mw_map.update(parse_species_mw_nml(DEFAULT_GC_NML_PATH))
    mw_map.update(parse_species_mw_nml(DEFAULT_NR_NML_PATH))
    _mk_nc(
        ref_dir / "CCTM_DRYDEP_v6_20220701.nc",
        2,
        1,
        {
            "HCL": 0.8 * t_arr * sp[None, None, :, :] * (mw_map["HCL"] / mwair) * rho1_fallback * 1.0e-2,
            "FORM": 0.5 * t_arr * sp[None, None, :, :] * (mw_map["FORM"] / mwair) * rho1_fallback * 1.0e-2,
            "ALD2": 0.3 * t_arr * sp[None, None, :, :] * (mw_map["ALD2"] / mwair) * rho1_fallback * 1.0e-2,
            "NH3": 1.1 * t_arr * sp[None, None, :, :] * (mw_map["NH3"] / mwair) * rho1_fallback * 1.0e-2,
        },
    )
    _mk_nc(
        ref_dir / "CCTM_CGRID_v6_20220701.nc",
        1,
        nz,
        {
            "HCL": gas_aconc[None, :, :, :, hcl_i],
            "NH3": nr_aconc[None, :, :, :, nh3_i],
        },
    )

    import json

    cfg_ev2 = tmp_path / "eval_hplus.json"
    cfg_ev2.write_text(
        json.dumps(
            {
                "jax_dir": str(jax_dir),
                "ref_dir": str(ref_dir),
                "output_dir": str(out_dir),
                "dates": "2022-07-01",
                "no_plots": True,
                "allow_constant_rho1": True,
            }
        ),
        encoding="utf-8",
    )
    summary = eval_mod.main([str(cfg_ev2)])

    # 1. HPLUS raw [mm mol L^-1] parity (must NOT apply spurious 1.00794e-2 scaling)
    assert summary["drydep_rho1_source"] == "constant_fallback_1.18"
    hp_m = summary["wetdep_kg_ha"]["HPLUS"]
    assert abs(hp_m["nmb_pct"]) < 1.0e-10
    assert abs(hp_m["rmse"]) < 1.0e-15
    assert hp_m["r2"] > 1.0 - 1.0e-10
    expected_hp_mean = float(np.mean(np.sum(t_scales) * hp_wdep))
    assert np.isclose(hp_m["mean_jax"], expected_hp_mean, rtol=1.0e-12)

    # 2. NH3 and HCL exact parity across surface ACONC, WETDEP1, DRYDEP, and 3D CGRID
    for spc in ("HCL", "NH3"):
        assert abs(summary["surface_gas_ppb"][spc]["nmb_pct"]) < 1.0e-10
        assert summary["surface_gas_ppb"][spc]["r2"] > 1.0 - 1.0e-10
        assert abs(summary["wetdep_kg_ha"][spc]["nmb_pct"]) < 1.0e-10
        assert abs(summary["drydep_kg_ha"][spc]["nmb_pct"]) < 1.0e-10
        assert abs(summary["aloft_cgrid"]["hour_0024"][f"{spc}_3d"]["nmb_pct"]) < 1.0e-10

    # 3. FORM and ALD2 DRYDEP tracking
    for spc in ("FORM", "ALD2"):
        assert abs(summary["drydep_kg_ha"][spc]["nmb_pct"]) < 1.0e-10


def test_verify_12se1_sensitivities_smoke(tmp_path: Path) -> None:
    """Fast CPU smoke test of scripts/verify_12se1_sensitivities.py (DDM == Adjoint == FD, HDDM == HVP == FD, Taylor)."""
    cli_test = _load_script("tests/test_12se1_cli.py", "test_12se1_cli_helper")
    preprocess_mod = _load_script("scripts/preprocess_12se1.py", "preprocess_12se1_helper")
    verify_mod = _load_script("scripts/verify_12se1_sensitivities.py", "verify_12se1_sensitivities")

    raw_dir = cli_test._build_epa_layout_mini_12se1(tmp_path / "raw_mini")
    bundle_dir = tmp_path / "bundle_mini"
    out_dir = tmp_path / "verify_out"

    import json

    prep_cfg = tmp_path / "prep_verify.json"
    prep_cfg.write_text(
        json.dumps(
            {
                **cli_test.LEGACY_PRE_PHYSICS,
                "input_dir": str(raw_dir),
                "output_dir": str(bundle_dir),
                "dates": "2022-07-01",
                "hours": 2,
                "disable_cldproc": True,  # Keep CPU smoke test < 30s; CLDPROC AD is verified in test_cldproc.py
            }
        ),
        encoding="utf-8",
    )
    preprocess_mod.main([str(prep_cfg)])

    ver_cfg = tmp_path / "verify_cfg.json"
    ver_cfg.write_text(
        json.dumps(
            {
                "bundle_dir": str(bundle_dir),
                "output_dir": str(out_dir),
                "start_hour": 0,
                "hours": 1,
                "steps_per_hour": 1,
                "dt_sec": 60.0,
                "objective": "o3",
                "ctrl_species": "NO,NO2",
                "fd_eps": 1e-4,
                "taylor_deltas": "-0.2",
                "rtol": 1e-6,
                "atol": 1e-10,
                "ros3_max_steps": 64,
                "disable_aero": True,
                "disable_cldproc": True,
                "vdiff_n_substeps": 4,
                "hadv_n_substeps": 2,
                "hdiff_n_substeps": 2,
                "no_checkpoint_chunks": True,
                "no_checkpoint_operators": True,
                "no_prefetch": True,
            }
        ),
        encoding="utf-8",
    )
    summary = verify_mod.main([str(ver_cfg)])

    assert (out_dir / "sensitivity_verification.json").is_file()
    assert summary["volinorg_stop_grad_coarse_rev"] is True
    assert summary["ic_start_hour_mismatch"] is False
    fo = summary["first_order"]
    so = summary["second_order"]
    assert fo["rel_diff_ddm_adj"] < 1.0e-9
    assert fo["rel_diff_ddm_fd"] < 1.0e-4
    assert so["rel_diff_hddm_hvp"] < 1.0e-7
    assert so["rel_diff_hddm_fd"] < 1.0e-3
    assert len(summary["taylor_checks"]) == 1
    tc = summary["taylor_checks"][0]
    assert tc["quad_abs_err"] <= tc["linear_abs_err"] + 1.0e-9
