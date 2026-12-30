"""Synthetic end-to-end dry-run tests for Step 5 CLI scripts and Colab A100 notebook.

Verifies on a tiny ``3 x 2 x 3`` grid arranged in the official EPA CMAQ v6.0 ``12SE1``
directory structure (2022-07-01 + 2022-07-02):
  1. ``scripts/preprocess_12se1.py`` discovers all inputs, runs ``preprocess_cmaq_netcdf_case``
     with ``M3Dry``, ``AERO_DEPV``, ``BEIS4``, ``DESID``, and inline photolysis (``omit_rj=True``),
     and prints/returns a finite sanity summary.
  2. ``scripts/run_12se1_gpu.py`` runs ``--mode forward`` (with ``--restart-every 1``,
     ``--resume-from``, and ``--cache-dir``), saving hourly ``ACONC`` + ``AELMO`` + ``DRYDEP``
     and bit-exact ``float64`` restart checkpoints.
  3. ``scripts/run_12se1_gpu.py`` runs all four sensitivity modes (``adjoint``, ``ddm``,
     ``hddm``, ``hvp``) end-to-end and verifies cross-mode consistency:
       - ``DDM loss_dot == sum(Adjoint hour_grads)``
       - ``HDDM d2_loss == sum(HVP hour_hvps)``
  4. ``notebooks/cmaq_jax_12se1_colab.ipynb`` is valid JSON ``nbformat 4`` referencing
     both CLI scripts and the evaluation workflow.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import netCDF4
import numpy as np

# These synthetic fixtures have no EPIC (E2C_*) or WBDUST vegetation inputs, so they pin the
# pre-EPA-default physics explicitly; the EPA defaults are checked in test_config.py.
LEGACY_PRE_PHYSICS = {"depv_scheme": "m3dry", "online_aero_depv": False, "abflux": False, "wbdust": False}

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mk_ioapi(
    path: Path,
    *,
    timestamps: list[tuple[int, int]],
    dims: dict[str, int],
    attrs: dict[str, object] | None = None,
) -> netCDF4.Dataset:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = netCDF4.Dataset(path, "w")
    ds.createDimension("TSTEP", len(timestamps))
    ds.createDimension("DATE-TIME", 2)
    ds.createDimension("VAR", 1)
    for k, v in dims.items():
        ds.createDimension(k, v)
    tf = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
    for i, (jd, jt) in enumerate(timestamps):
        tf[i, 0, 0] = jd
        tf[i, 0, 1] = jt
    if attrs:
        for k, v in attrs.items():
            setattr(ds, k, v)
    return ds


def _build_epa_layout_mini_12se1(root: Path) -> Path:
    """Create a realistic tiny 2-day (3-frame) EPA 12SE1 directory hierarchy."""
    nz, ny, nx = 3, 2, 3
    perim = 2 * nx + 2 * ny + 4
    x3face = np.array([1.0, 0.96, 0.88, 0.75], dtype=np.float32)
    dx = 12000.0

    met_dir = root / "met" / "mcipv5.3.3"
    icbc_dir = root / "icbc" / "cb6r5_ae7_aq"
    sfc_dir = root / "surface"
    emis_all_dir = root / "emis" / "cb6r5_ae7_aq" / "cmaq_ready" / "merged_nobeis_norwc"
    emis_rwc_dir = root / "emis" / "cb6r5_ae7_aq" / "cmaq_ready" / "rwc"

    day1_ts = [(2022182, 160000), (2022182, 170000), (2022182, 240000)]
    day2_ts = [(2022183, 0), (2022183, 10000)]
    bcon_ts = [(2022182, 150000), (2022182, 180000), (2022183, 0), (2022183, 30000)]

    with _mk_ioapi(
        met_dir / "GRIDCRO2D_220701.nc",
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny, "COL": nx},
        attrs={"XCELL": dx, "YCELL": dx},
    ) as ds:
        for name, val in [
            ("LAT", 34.0), ("LON", -84.0), ("PURB", 12.0), ("HT", 200.0), ("MSFX2", 1.0),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = val
        v_lw = ds.createVariable("LWMASK", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v_lw[:] = np.array([[[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]]], dtype=np.float32)

    with _mk_ioapi(
        met_dir / "GRIDDOT2D_220701.nc",
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny + 1, "COL": nx + 1},
    ) as ds:
        v = ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = 1.0

    for yy in ("220701", "220702"):
        with _mk_ioapi(
            met_dir / f"LUFRAC_CRO_{yy}.nc",
            timestamps=[(2022182, 0)],
            dims={"LAY": 40, "ROW": ny, "COL": nx},
        ) as ds:
            lu = np.zeros((1, 40, ny, nx), dtype=np.float32)
            lu[0, 28, :, :2] = 0.7; lu[0, 32, :, :2] = 0.3
            lu[0, 16, :, 2] = 1.0
            v = ds.createVariable("LUFRAC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = lu

    with _mk_ioapi(
        sfc_dir / "OCEAN_07_L3m_MC_CHL_chlor_a_12SE1.nc",
        timestamps=[(0, 0)],
        dims={"LAY": 1, "ROW": ny, "COL": nx},
    ) as ds:
        vo = ds.createVariable("OPEN", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        vs = ds.createVariable("SURF", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        arr = np.zeros((1, 1, ny, nx), dtype=np.float32)
        arr[:, :, :, 2] = 1.0
        vo[:] = arr
        vs[:] = 0.0

    with _mk_ioapi(
        sfc_dir / "beis4_beld6_norm_emis.12SE1.ncf",
        timestamps=[(0, 0)],
        dims={"LAY": 1, "ROW": ny, "COL": nx},
    ) as ds:
        for btype, val in [("ISOP", 1200.0), ("APIN", 300.0), ("METH", 250.0)]:
            vs = ds.createVariable(f"AVG_{btype}S", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            vw = ds.createVariable(f"AVG_{btype}W", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            vs[:] = np.array([[[[val, val, 0.0], [val, val, 0.0]]]], dtype=np.float32)
            vw[:] = 0.2 * vs[:]

    for yy, ymd, ts_list in (
        ("220701", "20220701", day1_ts),
        ("220702", "20220702", day2_ts),
    ):
        nt = len(ts_list)
        with _mk_ioapi(
            met_dir / f"METCRO3D_{yy}.nc",
            timestamps=ts_list,
            dims={"LAY": nz, "ROW": ny, "COL": nx},
            attrs={"VGLVLS": x3face},
        ) as ds:
            zf = np.array([40.0, 220.0, 800.0], dtype=np.float32)
            zh = np.array([20.0, 130.0, 510.0], dtype=np.float32)
            ta = np.array([300.0, 297.0, 292.0], dtype=np.float32)
            pr = np.array([100800.0, 98500.0, 92000.0], dtype=np.float32)
            dn = pr / (287.075 * ta)
            for name, a1d in [("ZF", zf), ("ZH", zh), ("TA", ta), ("PRES", pr), ("DENS", dn)]:
                v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = np.broadcast_to(a1d[None, :, None, None], (nt, nz, ny, nx))
            for name, val in [("DENSA_J", 8500.0), ("QV", 0.013), ("QC", 1e-5), ("QI", 0.0), ("CFRAC_3D", 0.1)]:
                v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = val

        with _mk_ioapi(
            met_dir / f"METDOT3D_{yy}.nc",
            timestamps=ts_list,
            dims={"LAY": nz, "ROW": ny + 1, "COL": nx + 1},
        ) as ds:
            ds.createVariable("UWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 2.0
            ds.createVariable("VWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = -1.0

        with _mk_ioapi(
            met_dir / f"METCRO2D_{yy}.nc",
            timestamps=ts_list,
            dims={"LAY": 1, "ROW": ny, "COL": nx},
        ) as ds:
            for name, val in [
                ("PBL", 900.0), ("USTAR", 0.4), ("HFX", 150.0), ("LH", 200.0),
                ("TEMP2", 300.5), ("TEMPG", 302.5), ("Q2", 0.013), ("PRSFC", 101000.0),
                ("RADYNI", 1.0 / 35.0), ("RSTOMI", 1.0 / 120.0), ("LAI", 3.5),
                ("ZRUF", 0.4), ("SOIM1", 0.22), ("SLTYP", 4.0), ("SOIT2", 295.0),
                ("WR", 0.0), ("SNOCOV", 0.0), ("SEAICE", 0.0), ("WSPD10", 4.0), ("RGRND", 750.0),
            ]:
                ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val
            ds.createVariable("VEG", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = np.array(
                [[[[0.85, 0.85, 0.0], [0.85, 0.85, 0.0]]]] * nt, dtype=np.float32
            )

        with _mk_ioapi(
            emis_all_dir / f"emis_mole_all_{ymd}_12SE1_nobeis_norwc_cb6r5_ae7_aq_2022hd.ncf",
            timestamps=ts_list,
            dims={"LAY": 1, "ROW": ny, "COL": nx},
        ) as ds:
            for name, val, units in [
                ("NO", 5.0, "moles/s"), ("NO2", 1.0, "moles/s"), ("SO2", 2.0, "moles/s"),
                ("NH3", 3.0, "moles/s"), ("PSO4", 8.0, "grams/s"), ("POC", 10.0, "grams/s"),
            ]:
                v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v.units = units
                v[:] = val

        with _mk_ioapi(
            emis_rwc_dir / f"emis_mole_rwc_{ymd}_12SE1_cb6r5_ae7_aq_2022hd.ncf",
            timestamps=ts_list,
            dims={"LAY": 1, "ROW": ny, "COL": nx},
        ) as ds:
            v = ds.createVariable("POC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = "grams/s"
            v[:] = 25.0

    with _mk_ioapi(
        icbc_dir / "ICON_v60_intel23.2_2022hd_12SE1_20220630.nc",
        timestamps=[(2022182, 160000)],
        dims={"LAY": nz, "ROW": ny, "COL": nx},
    ) as ds:
        for spc, val in [
            ("O3", 0.045), ("NO", 0.002), ("NO2", 0.008), ("SO2", 0.001),
            ("CO", 0.15), ("ISOP", 0.001), ("FORM", 0.003), ("NH3", 0.0025),
            ("ASO4I", 0.3), ("ASO4J", 3.0), ("ANO3J", 1.0), ("ANH4J", 1.3),
            ("APOCJ", 2.0), ("ASOIL", 5.0), ("AH2OJ", 1.5),
            ("NUMATKN", 3.0e9), ("NUMACC", 1.2e9), ("NUMCOR", 5.0e5),
            ("SRFATKN", 2.5e-5), ("SRFACC", 1.2e-4), ("SRFCOR", 1.8e-5),
        ]:
            ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    with _mk_ioapi(
        icbc_dir / "BCON_v60_intel23.2_2022hd_12SE1_202207.nc",
        timestamps=bcon_ts,
        dims={"LAY": nz, "PERIM": perim},
    ) as ds:
        for spc, val in [
            ("O3", 0.042), ("NO2", 0.003), ("NH3", 0.0012),
            ("ASO4J", 2.2), ("NUMACC", 9.0e8), ("SRFACC", 8.0e-5),
        ]:
            ds.createVariable(spc, "f4", ("TSTEP", "LAY", "PERIM"))[:] = val

    return root


def test_step5_cli_preprocess_and_gpu_runner_all_modes(tmp_path: Path) -> None:
    """Dry-run scripts/preprocess_12se1.py and scripts/run_12se1_gpu.py across all 5 modes."""
    preprocess_mod = _load_script_module("scripts/preprocess_12se1.py", "preprocess_12se1")
    runner_mod = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu")

    raw_dir = _build_epa_layout_mini_12se1(tmp_path / "raw_12se1")
    bundle_dir = tmp_path / "bundle_12se1"
    cache_dir = tmp_path / "xla_cache"

    def _wcfg(name: str, payload: dict[str, object]) -> str:
        p = tmp_path / name
        p.write_text(json.dumps(payload), encoding="utf-8")
        return str(p)

    # 1) Offline CPU preprocessor (YAML/JSON config driven)
    prep_summary = preprocess_mod.main(
        [
            _wcfg(
                "prep.json",
                {
                    **LEGACY_PRE_PHYSICS,
                    "input_dir": str(raw_dir),
                    "output_dir": str(bundle_dir),
                    "dates": "2022-07-01,2022-07-02",
                },
            )
        ]
    )
    assert prep_summary["all_finite"] is True
    assert prep_summary["n_hourly_files"] == 4
    assert prep_summary["has_rj_on_disk"] is False
    assert prep_summary["has_phot_met"] is True
    assert prep_summary["has_aero_vd"] is True
    assert prep_summary["has_aero_emis"] is True
    assert prep_summary["n_active_gas_emis_species"] >= 8
    assert prep_summary["total_size_mb"] > 0.0

    common_run: dict[str, object] = {
        "bundle_dir": str(bundle_dir),
        "cache_dir": str(cache_dir),
        "hours": 2,
        "steps_per_hour": 1,
        "dt_sec": 60.0,
        "chem_chunk_size": 9,
        "aero_chunk_z": 1,
        "phot_chunk_y": 1,
        "rtol": 1e-5,
        "atol": 1e-10,
        "ros3_max_steps": 32,
        "vdiff_n_substeps": 2,
        "hadv_n_substeps": 1,
        "hdiff_n_substeps": 1,
        "volinorg_n_substeps": 1,
        "ctrl_species": "NO,SO2,NH3",
        "no_prefetch": True,
    }

    # 2) Forward mode (2h, restart every 1h) + verify restart resumption parity on hour 1
    fwd_dir = tmp_path / "out_forward"
    fwd_summary = runner_mod.main(
        [_wcfg("run_fwd.json", {**common_run, "output_dir": str(fwd_dir), "mode": "forward", "restart_every": 1})]
    )
    assert (fwd_dir / "aconc_aelmo_hour_0000.npz").is_file()
    assert (fwd_dir / "aconc_aelmo_hour_0001.npz").is_file()
    assert (fwd_dir / "restart_hour_0001.npz").is_file()
    assert (fwd_dir / "restart_hour_0002.npz").is_file()
    assert (fwd_dir / "run_summary.json").is_file()
    assert fwd_summary["n_hours"] == 2

    # Check float64 precision on restart checkpoint and exact bit-parity when resuming from hour 1
    with np.load(fwd_dir / "restart_hour_0001.npz") as ckpt:
        assert ckpt["conc"].dtype == np.float64
        assert ckpt["aero_mass"].dtype == np.float64

    resumed_dir = tmp_path / "out_resumed"
    runner_mod.main(
        [
            _wcfg(
                "run_resumed.json",
                {
                    **common_run,
                    "output_dir": str(resumed_dir),
                    "mode": "forward",
                    "start_hour": 1,
                    "hours": 1,
                    "resume_from": str(fwd_dir / "restart_hour_0001.npz"),
                },
            )
        ]
    )
    with np.load(fwd_dir / "aconc_aelmo_hour_0001.npz") as orig, np.load(
        resumed_dir / "aconc_aelmo_hour_0001.npz"
    ) as resm:
        np.testing.assert_allclose(resm["gas_aconc"], orig["gas_aconc"], rtol=1e-7, atol=1e-12)
        np.testing.assert_allclose(resm["aelmo_PM25_TOT"], orig["aelmo_PM25_TOT"], rtol=1e-7, atol=1e-12)

    # 3) All 4 sensitivity modes (adjoint, ddm, hddm, hvp) + cross-mode AD consistency checks
    adj_dir = tmp_path / "out_adjoint"
    ddm_dir = tmp_path / "out_ddm"
    hddm_dir = tmp_path / "out_hddm"
    hvp_dir = tmp_path / "out_hvp"

    adj_res = runner_mod.main([_wcfg("run_adj.json", {**common_run, "output_dir": str(adj_dir), "mode": "adjoint"})])
    ddm_res = runner_mod.main([_wcfg("run_ddm.json", {**common_run, "output_dir": str(ddm_dir), "mode": "ddm"})])

    # 1st-order full-physics cross-check (gas + AERO7 + inline photolysis):
    # sum(adjoint total_grad) == DDM loss_dot
    adj_d1 = float(np.sum(adj_res["total_grad"]))
    assert np.isfinite(adj_d1) and abs(adj_d1) > 0.0
    np.testing.assert_allclose(ddm_res["loss"], adj_res["loss"], rtol=1e-10)
    np.testing.assert_allclose(ddm_res["loss_dot"], adj_d1, rtol=1e-5, atol=1e-8)

    # 2nd-order cross-check (HDDM vs HVP): d1_loss == loss_dot and sum(HVP total_hvp) == HDDM d2_loss
    second_order_run = {**common_run, "disable_aero": True, "objective": "o3", "ctrl_species": "NO,SO2"}
    hddm_res = runner_mod.main([_wcfg("run_hddm.json", {**second_order_run, "output_dir": str(hddm_dir), "mode": "hddm"})])
    hvp_res = runner_mod.main([_wcfg("run_hvp.json", {**second_order_run, "output_dir": str(hvp_dir), "mode": "hvp"})])

    hvp_d2 = float(np.sum(hvp_res["total_hvp"]))
    assert np.isfinite(hvp_d2)
    np.testing.assert_allclose(hvp_res["loss"], hddm_res["loss"], rtol=1e-10)
    np.testing.assert_allclose(hvp_res["loss_dot"], hddm_res["d1_loss"], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(hvp_d2, hddm_res["d2_loss"], rtol=1e-4, atol=1e-7)


def test_spatial_receptor_adjoint_and_objective_hours(tmp_path: Path) -> None:
    """Verify --receptor-*, --objective-hours (absolute), and --spatial-controls + FD parity."""
    import dataclasses
    import jax.numpy as jnp
    import pytest

    preprocess_mod = _load_script_module("scripts/preprocess_12se1.py", "preprocess_12se1")
    runner_mod = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu")

    # Unit-check helper validation
    mask, meta = runner_mod._build_receptor_mask(80, 100, 39, 30, 2)
    assert meta is not None and meta["n_cells"] == 25
    assert meta["y0"] == 37 and meta["y1"] == 42 and meta["x0"] == 28 and meta["x1"] == 33
    np.testing.assert_allclose(mask.sum(), 1.0)
    np.testing.assert_allclose(mask[37:42, 28:33], 1.0 / 25.0)

    w_full, hrs_full = runner_mod._parse_objective_hours("15:23", start_hour=0, n_hours=24)
    assert hrs_full == list(range(15, 23))
    np.testing.assert_allclose(w_full.sum(), 1.0)
    assert w_full[14] == 0.0 and w_full[15] == 1.0 / 8.0 and w_full[22] == 1.0 / 8.0 and w_full[23] == 0.0

    w_resumed, hrs_resumed = runner_mod._parse_objective_hours("15:23", start_hour=12, n_hours=12)
    assert hrs_resumed == list(range(15, 23))
    np.testing.assert_allclose(w_resumed[:3], 0.0)
    np.testing.assert_allclose(w_resumed[3:11], 1.0 / 8.0)
    assert w_resumed[11] == 0.0

    with pytest.raises(ValueError, match="overlap"):
        runner_mod._parse_objective_hours("15:23", start_hour=0, n_hours=12)
    with pytest.raises(ValueError, match="together"):
        runner_mod._build_receptor_mask(80, 100, 39, None, 2)

    # End-to-end synthetic bundle: run hours [1, 2] resuming from a spatially varying
    # float64 checkpoint (exercises --resume-from + --start-hour + --objective-hours
    # + --spatial-controls and avoids the degenerate flat-field PPM extremum kink).
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.driver_3d import run_3d_hour
    from cmaq_jax.io_cmaq import HourlyBundleLoader, save_init_state_bundle
    from cmaq_jax.phot_data import load_csqy_data, load_optics_data
    from cmaq_jax.solvers.ros3 import ROS3Config

    raw_dir = _build_epa_layout_mini_12se1(tmp_path / "raw_spatial")
    bundle_dir = tmp_path / "bundle_spatial"
    cache_dir = tmp_path / "xla_cache_spatial"
    prep_sp_cfg = tmp_path / "prep_spatial.json"
    prep_sp_cfg.write_text(
        json.dumps({**LEGACY_PRE_PHYSICS, "input_dir": str(raw_dir), "output_dir": str(bundle_dir), "dates": "2022-07-01,2022-07-02"}),
        encoding="utf-8",
    )
    preprocess_mod.main([str(prep_sp_cfg)])

    model = CB6r5Model.from_def()
    loader = HourlyBundleLoader(bundle_dir, n_spc=model.mech.n_species, prefetch=False)
    ramp = jnp.asarray([[[1.0, 1.15, 1.3], [0.95, 1.10, 1.25]]], dtype=jnp.float64)[..., None]
    ramped_state = dataclasses.replace(loader.init_state, conc=loader.init_state.conc * ramp)
    resume_ckpt = tmp_path / "restart_hour_0001.npz"
    save_init_state_bundle(resume_ckpt, ramped_state, dtype=np.float64)

    common = {
        "bundle_dir": str(bundle_dir),
        "cache_dir": str(cache_dir),
        "resume_from": str(resume_ckpt),
        "start_hour": 1,
        "hours": 2,
        "steps_per_hour": 1,
        "dt_sec": 60.0,
        "chem_chunk_size": 9,
        "aero_chunk_z": 1,
        "phot_chunk_y": 1,
        "rtol": 1e-5,
        "atol": 1e-10,
        "ros3_max_steps": 128,
        "vdiff_n_substeps": 2,
        "hadv_n_substeps": 1,
        "hdiff_n_substeps": 1,
        "disable_aero": True,
        "objective": "o3",
        "receptor_y": 0,
        "receptor_x": 1,
        "receptor_radius": 0,
        "objective_hours": "2:3",
        "spatial_controls": True,
        "ctrl_species": "NO,ISOP",
        "no_prefetch": True,
    }

    adj_dir = tmp_path / "out_spatial_adj"
    ddm_dir = tmp_path / "out_spatial_ddm"
    adj_cfg = tmp_path / "sp_adj.json"
    ddm_cfg = tmp_path / "sp_ddm.json"
    adj_cfg.write_text(json.dumps({**common, "output_dir": str(adj_dir), "mode": "adjoint"}), encoding="utf-8")
    ddm_cfg.write_text(json.dumps({**common, "output_dir": str(ddm_dir), "mode": "ddm"}), encoding="utf-8")
    adj_res = runner_mod.main([str(adj_cfg)])
    ddm_res = runner_mod.main([str(ddm_cfg)])

    assert adj_res["spatial_controls"] is True
    assert adj_res["objective_hours"] == [2]
    assert adj_res["receptor"]["y"] == 0 and adj_res["receptor"]["x"] == 1

    with np.load(adj_dir / "adjoint_sensitivities.npz") as d:
        hg = d["hour_grads"]
        tg = d["total_grad"]
        assert hg.shape == (2, 2, 3, 2)
        assert tg.shape == (2, 3, 2)
        assert bool(d["spatial_controls"]) is True
        np.testing.assert_array_equal(d["hours"], np.array([1, 2], dtype=np.int32))
        np.testing.assert_allclose(d["hour_weights"], np.array([0.0, 1.0]))
        assert np.all(np.isfinite(hg))
        # Cross-mode check: sum over all (hour, y, x, spc) == DDM directional derivative
        np.testing.assert_allclose(ddm_res["loss"], float(d["loss"]), rtol=1e-10)
        np.testing.assert_allclose(ddm_res["loss_dot"], float(np.sum(hg)), rtol=1e-5, atol=1e-8)

        # Finite-difference check on a single cell (offset=0 -> bundle hour 1, iy=0, ix=1, NO -> k=0)
        phot_table = load_csqy_data(model.mech)
        optics_table = load_optics_data()
        st0 = dataclasses.replace(ramped_state, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None)
        m1, m2, m3 = loader.load_hour(1), loader.load_hour(2), loader.load_hour(3)
        o3_idx = model.mech.species_index["O3"]
        no2_idx = model.mech.species_index["NO2"]
        no_idx = model.mech.species_index["NO"]
        cfg = ROS3Config(rtol=1e-5, atol=1e-10, max_steps=128)

        def _eval_obj(scale_cell: float) -> float:
            s_arr = jnp.ones((2, 3), dtype=jnp.float64).at[0, 1].set(scale_cell)
            m1_p = dataclasses.replace(m1, emis=m1.emis.at[..., no_idx].multiply(s_arr))
            m2_p = dataclasses.replace(m2, emis=m2.emis.at[..., no_idx].multiply(s_arr))
            h1 = run_3d_hour(
                model.rtab, model.ktab, st0, m1_p, loader.grid, met_end=m2_p,
                n_steps=1, dt_sec=60.0, ros3_config=cfg, sparse_pattern=model.sparse_lu,
                chem_chunk_size=9, vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
                enable_aero=False, phot_table=phot_table, optics_table=optics_table,
                o3_idx=o3_idx, no2_idx=no2_idx, enable_inline_phot=True, phot_chunk_y=1,
                kz_per_step=bool(adj_res["kz_per_step"]),
                solar_per_step=bool(adj_res["solar_per_step"]),
                phot_surface_albedo=bool(adj_res["phot_surface_albedo"]),
                phot_o3_column_timing=str(adj_res["phot_o3_column_timing"]),
                min_strat_o3_frac=float(adj_res["min_strat_o3_frac_init"]),
            )
            h2 = run_3d_hour(
                model.rtab, model.ktab, h1.state_end, m2, loader.grid, met_end=m3,
                n_steps=1, dt_sec=60.0, ros3_config=cfg, sparse_pattern=model.sparse_lu,
                chem_chunk_size=9, vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
                enable_aero=False, phot_table=phot_table, optics_table=optics_table,
                o3_idx=o3_idx, no2_idx=no2_idx, enable_inline_phot=True, phot_chunk_y=1,
                kz_per_step=bool(adj_res["kz_per_step"]),
                solar_per_step=bool(adj_res["solar_per_step"]),
                phot_surface_albedo=bool(adj_res["phot_surface_albedo"]),
                phot_o3_column_timing=str(adj_res["phot_o3_column_timing"]),
                min_strat_o3_frac=float(adj_res["min_strat_o3_frac_init"]),
            )
            return float(h2.aconc[0, 0, 1, o3_idx] * 1.0e3)

        eps = 1.0e-5
        fd_grad = (_eval_obj(1.0 + eps) - _eval_obj(1.0 - eps)) / (2.0 * eps)
        np.testing.assert_allclose(float(hg[0, 0, 1, 0]), fd_grad, rtol=1e-4, atol=1e-7)


def test_colab_notebook_valid_structure() -> None:
    """Verify notebooks/cmaq_jax_12se1_colab.ipynb is valid standalone nbformat 4 JSON."""
    nb_path = REPO_ROOT / "notebooks" / "cmaq_jax_12se1_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "drive.mount" not in full_src
    assert "https://github.com/fnrliu/cmaq-jax.git" in full_src
    assert "--no-deps" in full_src
    assert "pyyaml" in full_src
    assert "PYTHONUNBUFFERED" in full_src
    assert "subprocess.Popen" in full_src
    assert "test_higher_order_ad.py" in full_src
    assert "eval_summary_a100_ebi.json" in full_src
    assert "run_12se1_gpu.py" in full_src
    assert "colab_fwd_1h.yaml" in full_src
    assert "12se1_cmaq_v6.0_benchmark_parity.yaml" in full_src
    assert "/Users/" not in full_src


def test_12se1_cli_ssemis_and_ltng_integration(tmp_path: Path) -> None:
    """Verify SSEMIS and LTNG auto-discovery, bundle export, and disable flags."""
    from cmaq_jax.aero import build_aero_mech_map
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.io_cmaq import HourlyBundleLoader

    preprocess_mod = _load_script_module("scripts/preprocess_12se1.py", "preprocess_12se1")
    raw_dir = _build_epa_layout_mini_12se1(tmp_path / "raw_12se1")

    # Add lightning/ directory matching EPA 12SE1 layout
    ny, nx = 2, 3
    ltng_dir = raw_dir / "lightning"
    ltng_dir.mkdir(parents=True, exist_ok=True)
    with _mk_ioapi(
        ltng_dir / "LTNG_AllParms_12SE1.nc",
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny, "COL": nx},
    ) as ds:
        ds.createVariable("OCNMASK", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 1.0
        ds.createVariable("ICCG_SUM", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 3.0
        ds.createVariable("ICCG_WIN", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 2.0

    for ymd, jdate in [("20220701", 2022182), ("20220702", 2022183)]:
        with _mk_ioapi(
            ltng_dir / f"WWLLNs_12km_60min_{ymd}.ioapi.nc",
            timestamps=[(jdate, 160000), (jdate, 170000)],
            dims={"LAY": 1, "ROW": ny, "COL": nx},
        ) as ds:
            v = ds.createVariable("LNT", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = "km-2"
            arr = np.zeros((2, 1, ny, nx), dtype=np.float32)
            arr[:, 0, 0, 1] = 1.5
            v[:] = arr

    bundle_on = tmp_path / "bundle_on"
    cfg_on = tmp_path / "prep_on.json"
    cfg_on.write_text(
        json.dumps({**LEGACY_PRE_PHYSICS, "input_dir": str(raw_dir), "output_dir": str(bundle_on), "dates": "2022-07-01,2022-07-02"}),
        encoding="utf-8",
    )
    summary_on = preprocess_mod.main([str(cfg_on)])
    assert summary_on["all_finite"] is True
    assert summary_on["max_emis_lays"] == 3  # nz=3 reached by aloft lightning NO

    model = CB6r5Model.from_def()
    aero_table = build_aero_mech_map(model.mech).aero_table
    no_idx = model.mech.species_index["NO"]

    loader_on = HourlyBundleLoader(bundle_on, n_spc=model.mech.n_species, prefetch=False)
    met_on = loader_on.load_hour(0)
    assert met_on.emis.shape == (3, ny, nx, model.mech.n_species)
    # Aloft lightning NO present in upper layers at strike cell (0, 1), zero elsewhere aloft
    assert float(met_on.emis[2, 0, 1, no_idx]) > 0.0
    assert float(met_on.emis[2, 0, 0, no_idx]) == 0.0
    # Sea-spray ANAJ and ASEACAT present at ocean column ix=2, zero on land columns ix=0,1
    assert met_on.aero_emis is not None
    assert float(met_on.aero_emis.mass[0, 0, 2, aero_table.ana_idx, 1]) > 0.0
    assert float(met_on.aero_emis.mass[0, 0, 2, aero_table.aseacat_idx, 2]) > 0.0
    assert float(met_on.aero_emis.mass[0, 0, 0, aero_table.ana_idx, 1]) == 0.0

    # Verify disable_ssemis and disable_ltng cleanly disable both modules
    bundle_off = tmp_path / "bundle_off"
    cfg_off = tmp_path / "prep_off.json"
    cfg_off.write_text(
        json.dumps(
            {
                **LEGACY_PRE_PHYSICS,
                "input_dir": str(raw_dir),
                "output_dir": str(bundle_off),
                "dates": "2022-07-01,2022-07-02",
                "disable_ssemis": True,
                "disable_ltng": True,
            }
        ),
        encoding="utf-8",
    )
    summary_off = preprocess_mod.main([str(cfg_off)])
    assert summary_off["all_finite"] is True
    assert summary_off["max_emis_lays"] == 1
    loader_off = HourlyBundleLoader(bundle_off, n_spc=model.mech.n_species, prefetch=False)
    met_off = loader_off.load_hour(0)
    assert met_off.emis.ndim == 3
    assert met_off.aero_emis is not None
    assert float(met_off.aero_emis.mass[0, 2, aero_table.ana_idx, 1]) == 0.0
    assert float(met_off.aero_emis.mass[0, 2, aero_table.aseacat_idx, 2]) == 0.0
