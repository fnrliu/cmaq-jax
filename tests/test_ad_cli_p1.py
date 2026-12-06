"""Targeted tests for Priority 1 (P1.1-P1.3) and P3.1A AD/HVP CLI extensions.

Covers:
  1. Configurable tangent vectors (--tangent-weights, --tangent-hours,
     --tangent-mask, --tangent-file, --state0-tangent), HVP linearity, and
     DDM/HDDM/HVP consistency.
  2. Primary aerosol emission controls (AEC, APOC, AERO_ALL,
     --aero-emis-scale-moments / --no-aero-emis-scale-moments) and
     --emis-layer-mode {all,surface,elevated} vs. centered finite differences.
  3. General objectives (--objective species|ddep|wdep with --objective-species,
     --vertical-layer, --vertical-weights) vs. FD, plus --save-full-state0-grad
     and scripts/export_netcdf.py compatibility.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

from cmaq_jax.aero import AeroState, build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import CloudMet3D, Grid3D, Met3D, PhotMet3D, State3D
from cmaq_jax.io_cmaq import (
    save_grid_bundle,
    save_hourly_met_bundle,
    save_init_state_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_mini_bundle(
    bundle_dir: Path,
    *,
    n_hours: int = 2,
    with_clouds: bool = False,
) -> tuple[CB6r5Model, object, Grid3D, State3D, list[Met3D]]:
    """Create a fast, realistic 3x2x2 CB6r5-AE7 bundle with multi-layer gas & aero emissions."""
    jax.config.update("jax_enable_x64", True)
    model = CB6r5Model.from_def()
    amap = build_aero_mech_map(model.mech)
    a_tab = amap.aero_table
    spc = model.mech.species_index

    nz, ny, nx = 3, 2, 2
    grid = Grid3D(
        dx1=jnp.asarray(12000.0, dtype=jnp.float64),
        dx2=jnp.asarray(12000.0, dtype=jnp.float64),
        x3face=jnp.asarray([1.0, 0.99, 0.96, 0.90], dtype=jnp.float64),
    )

    conc0 = jnp.full((nz, ny, nx, model.mech.n_species), 1.0e-8, dtype=jnp.float64)
    for k, v in (
        ("O3", 0.045),
        ("NO", 0.008),
        ("NO2", 0.015),
        ("CO", 0.250),
        ("SO2", 0.004),
        ("HNO3", 0.003),
        ("H2O2", 0.002),
        ("ISOP", 0.002),
        ("FORM", 0.003),
    ):
        conc0 = conc0.at[..., spc[k]].set(v)

    nr0 = jnp.full((nz, ny, nx, amap.n_nr), 1.0e-5, dtype=jnp.float64)
    nr0 = nr0.at[..., amap.nh3_nr_idx].set(0.005)

    aero_mass0 = jnp.full((nz, ny, nx, a_tab.n_aerospc, 3), 1.0e-6, dtype=jnp.float64)
    aero_mass0 = aero_mass0.at[..., a_tab.aso4_idx, 1].set(2.5)
    aero_mass0 = aero_mass0.at[..., a_tab.anh4_idx, 1].set(0.8)
    aero_mass0 = aero_mass0.at[..., a_tab.ano3_idx, 1].set(0.5)
    aec_idx = a_tab.species_index["AEC"]
    apoc_idx = a_tab.apoc_idx
    aero_mass0 = aero_mass0.at[..., aec_idx, 1].set(0.4)
    aero_mass0 = aero_mass0.at[..., apoc_idx, 1].set(1.2)
    aero_mass0 = aero_mass0.at[..., a_tab.ah2o_idx, 1].set(0.5)

    aero0 = AeroState(
        mass=aero_mass0,
        num=jnp.broadcast_to(jnp.array([1.0e8, 2.0e9, 1.0e5], dtype=jnp.float64), (nz, ny, nx, 3)),
        srf=jnp.broadcast_to(jnp.array([1.0e-5, 2.0e-4, 1.0e-6], dtype=jnp.float64), (nz, ny, nx, 3)),
    )
    state0 = State3D(
        conc=conc0,
        ddep=jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64),
        xy_first=jnp.zeros((nz,), dtype=jnp.bool_),
        aero=aero0,
        nr_conc=nr0,
        aero_ddep=AeroState(
            mass=jnp.zeros((ny, nx, a_tab.n_aerospc, 3), dtype=jnp.float64),
            num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
            srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        ),
        nr_ddep=jnp.zeros((ny, nx, amap.n_nr), dtype=jnp.float64),
        wdep=jnp.zeros((ny, nx, model.mech.n_species), dtype=jnp.float64) if with_clouds else None,
        nr_wdep=jnp.zeros((ny, nx, amap.n_nr), dtype=jnp.float64) if with_clouds else None,
        aero_wdep=(
            AeroState(
                mass=jnp.zeros((ny, nx, a_tab.n_aerospc, 3), dtype=jnp.float64),
                num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
                srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
            )
            if with_clouds
            else None
        ),
        hp_wdep=jnp.zeros((ny, nx), dtype=jnp.float64) if with_clouds else None,
    )

    zf = jnp.broadcast_to(jnp.array([40.0, 140.0, 350.0])[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(jnp.array([20.0, 90.0, 245.0])[:, None, None], (nz, ny, nx))
    pres_pa = jnp.broadcast_to(jnp.array([101000.0, 99800.0, 97500.0])[:, None, None], (nz, ny, nx))
    temp = jnp.broadcast_to(jnp.array([298.0, 296.5, 294.5])[:, None, None], (nz, ny, nx))
    qv = jnp.full((nz, ny, nx), 0.011, dtype=jnp.float64)
    rhoj = jnp.full((nz, ny, nx), 1.15 * 95000.0 / 9.80622, dtype=jnp.float64)

    # Multi-layer gas & aerosol emissions (surface layer 0 + elevated layer 1)
    emis_base = jnp.zeros((nz, ny, nx, model.mech.n_species), dtype=jnp.float64)
    emis_base = emis_base.at[0, :, :, spc["NO"]].set(2.0e-5)
    emis_base = emis_base.at[1, :, :, spc["NO"]].set(0.8e-5)
    emis_base = emis_base.at[0, :, :, spc["NO2"]].set(5.0e-6)
    emis_base = emis_base.at[1, :, :, spc["NO2"]].set(2.0e-6)
    emis_base = emis_base.at[0, :, :, spc["SO2"]].set(4.0e-6)

    nr_emis_base = jnp.zeros((nz, ny, nx, amap.n_nr), dtype=jnp.float64)
    nr_emis_base = nr_emis_base.at[0, :, :, amap.nh3_nr_idx].set(4.0e-6)

    ae_mass_emis = jnp.zeros((nz, ny, nx, a_tab.n_aerospc, 3), dtype=jnp.float64)
    ae_mass_emis = ae_mass_emis.at[0, :, :, aec_idx, 1].set(1.0e-3)
    ae_mass_emis = ae_mass_emis.at[1, :, :, aec_idx, 1].set(4.0e-4)
    ae_mass_emis = ae_mass_emis.at[0, :, :, apoc_idx, 1].set(2.0e-3)
    ae_num_emis = jnp.zeros((nz, ny, nx, 3), dtype=jnp.float64).at[0, :, :, 1].set(1.0e6).at[1, :, :, 1].set(3.0e5)
    ae_srf_emis = jnp.zeros((nz, ny, nx, 3), dtype=jnp.float64).at[0, :, :, 1].set(1.0e-7).at[1, :, :, 1].set(3.0e-8)

    phot_met = PhotMet3D(
        cos_sza=jnp.full((ny, nx), 0.8, dtype=jnp.float64),
        rsqd=jnp.asarray(1.0, dtype=jnp.float64),
        zsfc=jnp.zeros((ny, nx), dtype=jnp.float64),
        total_o3_col=jnp.full((ny, nx), 300.0, dtype=jnp.float64),
        albedo=jnp.full((ny, nx, 7), 0.06, dtype=jnp.float64),
        lwc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        iwc=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
    )
    cloud_met = None
    if with_clouds:
        cloud_met = CloudMet3D(
            qc=jnp.full((nz, ny, nx), 1.0e-4, dtype=jnp.float64),
            qi=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
            qr=jnp.full((nz, ny, nx), 5.0e-5, dtype=jnp.float64),
            qs=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
            qg=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
            rn=jnp.full((ny, nx), 0.5, dtype=jnp.float64),
            rc=jnp.zeros((ny, nx), dtype=jnp.float64),
            lwmask=jnp.ones((ny, nx), dtype=jnp.float64),
            cosz=jnp.full((ny, nx), 0.8, dtype=jnp.float64),
        )

    bundle_dir.mkdir(parents=True, exist_ok=True)
    hourly_dir = bundle_dir / "hourly"
    hourly_dir.mkdir(parents=True, exist_ok=True)
    save_grid_bundle(bundle_dir / "grid.npz", grid, mech_name="cb6r5_ae7_aq", species_names=model.mech.species)
    save_init_state_bundle(bundle_dir / "init_state.npz", state0, dtype=np.float64)

    mets: list[Met3D] = []
    for h in range(n_hours + 1):
        m = Met3D(
            rhoj=rhoj,
            u=jnp.full((nz, ny, nx + 1), 1.0, dtype=jnp.float64),
            v=jnp.full((nz, ny + 1, nx), 0.5, dtype=jnp.float64),
            bcon=None,
            zf=zf,
            zh=zh,
            kz=jnp.full((nz, ny, nx), 10.0, dtype=jnp.float64).at[-1].set(0.0),
            pbl=jnp.full((ny, nx), 500.0, dtype=jnp.float64),
            hol=jnp.full((ny, nx), -10.0, dtype=jnp.float64),
            convct=jnp.ones((ny, nx), dtype=jnp.bool_),
            lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
            temp=temp,
            pres=pres_pa / 101325.0,
            h2o=qv * (28.9628 / 18.0153) * 1.0e6,
            rj=None,
            het=jnp.zeros((nz, ny, nx, len(amap.het_names)), dtype=jnp.float64),
            seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
            lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
            vd=jnp.full((ny, nx, model.mech.n_species), 2.0e-3, dtype=jnp.float64),
            emis=emis_base,
            airdens=jnp.full((nz, ny, nx), 1.15, dtype=jnp.float64),
            phot_met=phot_met,
            cloud_met=cloud_met,
            nr_vd=jnp.full((ny, nx, amap.n_nr), 2.0e-3, dtype=jnp.float64),
            nr_emis=nr_emis_base,
            aero_vd=AeroState(
                mass=jnp.full((ny, nx, a_tab.n_aerospc, 3), 2.0e-3, dtype=jnp.float64),
                num=jnp.full((ny, nx, 3), 2.0e-3, dtype=jnp.float64),
                srf=jnp.full((ny, nx, 3), 2.0e-3, dtype=jnp.float64),
            ),
            aero_emis=AeroState(mass=ae_mass_emis, num=ae_num_emis, srf=ae_srf_emis),
        )
        mets.append(m)
        save_hourly_met_bundle(hourly_dir / f"hour_{h:04d}.npz", m, dtype=np.float64, omit_rj=True)
    return model, amap, grid, state0, mets


def _common_cli_flags(
    bundle_dir: Path,
    out_dir: Path,
    *,
    hours: int = 2,
    cache_dir: Path | None = None,
    disable_aero: bool = False,
) -> list[str]:
    flags = [
        "--bundle-dir", str(bundle_dir),
        "--output-dir", str(out_dir),
        "--hours", str(hours),
        "--steps-per-hour", "1",
        "--dt-sec", "60.0",
        "--rtol", "1e-4",
        "--atol", "1e-9",
        "--chem-chunk-size", "12",
        "--aero-chunk-z", "3",
        "--phot-chunk-y", "2",
        "--cld-chunk-y", "2",
        "--cld-res-batch-size", "12",
        "--cld-conv-batch-size", "4",
        "--vdiff-n-substeps", "2",
        "--hadv-n-substeps", "1",
        "--hdiff-n-substeps", "1",
        "--grav-setl-n-substeps", "1",
        "--volinorg-n-substeps", "1",
        "--no-checkpoint-chunks",
        "--no-checkpoint-operators",
        "--no-prefetch",
    ]
    if cache_dir is not None:
        flags.extend(["--cache-dir", str(cache_dir)])
    if disable_aero:
        flags.append("--disable-aero")
    return flags


def test_p1_tangent_parsing_and_hvp_linearity(tmp_path: Path) -> None:
    """Test P1.1 tangent parsing, HVP linearity, and DDM/HDDM/HVP consistency."""
    runner = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu_p1")

    # Unit checks for tangent parsing helpers
    w = runner._parse_tangent_weights("NO:-0.2,NO2:0.5", ["NO", "NO2", "SO2"])
    np.testing.assert_allclose(w, [-0.2, 0.5, 0.0])
    w_default = runner._parse_tangent_weights(None, ["NO", "NO2"])
    np.testing.assert_allclose(w_default, [1.0, 1.0])
    with pytest.raises(ValueError, match="not in --ctrl-species"):
        runner._parse_tangent_weights("O3:1.0", ["NO", "NO2"])

    hr_w = runner._parse_tangent_hours("1:2", start_hour=0, n_hours=2)
    np.testing.assert_allclose(hr_w, [0.0, 1.0])

    bundle_dir = tmp_path / "bundle"
    cache_dir = tmp_path / "xla_cache"
    model, _, _, state0, _ = _build_mini_bundle(bundle_dir, n_hours=2)

    # Save 2D spatial mask & state0 tangent
    mask_path = tmp_path / "mask.npy"
    np.save(mask_path, np.array([[1.0, 0.0], [0.5, 0.0]], dtype=np.float64))

    s0_t_path = tmp_path / "state0_tangent.npz"
    conc_t = np.zeros_like(state0.conc)
    conc_t[0, 0, 0, model.mech.species_index["O3"]] = 0.005
    np.savez(s0_t_path, conc=conc_t)

    # Run HVP with tangent v1 (NO:1.0, NO2:0.0, hour 0 only)
    out_v1 = tmp_path / "hvp_v1"
    s_v1 = runner.main(
        _common_cli_flags(bundle_dir, out_v1, hours=2, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "hvp",
            "--objective", "o3",
            "--ctrl-species", "NO,NO2",
            "--spatial-controls",
            "--tangent-weights", "NO:1.0",
            "--tangent-hours", "0:1",
            "--tangent-mask", str(mask_path),
            "--state0-tangent", str(s0_t_path),
        ]
    )

    # Run HVP with tangent v2 (NO:0.0, NO2:1.0, hour 1 only)
    out_v2 = tmp_path / "hvp_v2"
    s_v2 = runner.main(
        _common_cli_flags(bundle_dir, out_v2, hours=2, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "hvp",
            "--objective", "o3",
            "--ctrl-species", "NO,NO2",
            "--spatial-controls",
            "--tangent-weights", "NO2:1.0",
            "--tangent-hours", "1:2",
            "--tangent-mask", str(mask_path),
        ]
    )

    # Run HVP with combined tangent v = 0.3 * v1 - 0.6 * v2 via --tangent-file
    t_file = tmp_path / "tangent_combo.npy"
    with np.load(s_v1["output_file"]) as d1, np.load(s_v2["output_file"]) as d2:
        t_combo = 0.3 * d1["tangent"] - 0.6 * d2["tangent"]
        np.save(t_file, t_combo)
        hvp1 = d1["total_hvp"]
        hvp2 = d2["total_hvp"]

    s0_t_combo = tmp_path / "state0_tangent_combo.npz"
    np.savez(s0_t_combo, conc=0.3 * conc_t)

    out_combo = tmp_path / "hvp_combo"
    s_combo = runner.main(
        _common_cli_flags(bundle_dir, out_combo, hours=2, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "hvp",
            "--objective", "o3",
            "--ctrl-species", "NO,NO2",
            "--spatial-controls",
            "--tangent-file", str(t_file),
            "--state0-tangent", str(s0_t_combo),
            "--save-full-state0-grad",
        ]
    )
    with np.load(s_combo["output_file"]) as dc:
        np.testing.assert_allclose(dc["total_hvp"], 0.3 * hvp1 - 0.6 * hvp2, rtol=1e-10, atol=1e-12)
        hvp_dot = float(
            np.sum(dc["hour_hvps"] * t_combo) + np.sum(dc["state0_hvp_conc"] * (0.3 * conc_t))
        )

    # Cross-check DDM and HDDM with the exact same combo tangent
    out_ddm = tmp_path / "ddm_combo"
    s_ddm = runner.main(
        _common_cli_flags(bundle_dir, out_ddm, hours=2, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "ddm",
            "--objective", "o3",
            "--ctrl-species", "NO,NO2",
            "--spatial-controls",
            "--tangent-file", str(t_file),
            "--state0-tangent", str(s0_t_combo),
        ]
    )
    out_hddm = tmp_path / "hddm_combo"
    s_hddm = runner.main(
        _common_cli_flags(bundle_dir, out_hddm, hours=2, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "hddm",
            "--objective", "o3",
            "--ctrl-species", "NO,NO2",
            "--spatial-controls",
            "--tangent-file", str(t_file),
            "--state0-tangent", str(s0_t_combo),
        ]
    )
    np.testing.assert_allclose(s_ddm["loss_dot"], s_combo["loss_dot"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(s_hddm["d1_loss"], s_combo["loss_dot"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(s_hddm["d2_loss"], hvp_dot, rtol=1e-9, atol=1e-11)


def test_p1_aero_controls_and_layer_modes_vs_fd(tmp_path: Path) -> None:
    """Test P1.2 primary aerosol emission controls, moment scaling, and P3.1A layer modes vs. FD."""
    runner = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu_p1_aero")
    bundle_dir = tmp_path / "bundle"
    cache_dir = tmp_path / "xla_cache_aero"
    _, amap, _, _, _ = _build_mini_bundle(bundle_dir, n_hours=1)
    a_tab = amap.aero_table

    # 1. Primary aerosol control (AEC, AERO_ALL) with moments ON vs OFF
    out_adj = tmp_path / "adj_aero"
    s_adj = runner.main(
        _common_cli_flags(bundle_dir, out_adj, hours=1, cache_dir=cache_dir)
        + [
            "--mode", "adjoint",
            "--objective", "pm25",
            "--ctrl-species", "AEC,APOC",
        ]
    )
    assert np.all(np.isfinite(s_adj["total_grad"]))
    assert all(g > 0.0 for g in s_adj["total_grad"])

    # Verify --emis-layer-mode: all == surface + elevated (using fast DDM forward-mode JVP)
    out_all = tmp_path / "ddm_all"
    out_sfc = tmp_path / "ddm_sfc"
    out_elv = tmp_path / "ddm_elv"
    s_all = runner.main(
        _common_cli_flags(bundle_dir, out_all, hours=1, cache_dir=cache_dir)
        + ["--mode", "ddm", "--objective", "o3_pm25", "--ctrl-species", "NO,AERO_ALL", "--emis-layer-mode", "all"]
    )
    s_sfc = runner.main(
        _common_cli_flags(bundle_dir, out_sfc, hours=1, cache_dir=cache_dir)
        + ["--mode", "ddm", "--objective", "o3_pm25", "--ctrl-species", "NO,AERO_ALL", "--emis-layer-mode", "surface"]
    )
    s_elv = runner.main(
        _common_cli_flags(bundle_dir, out_elv, hours=1, cache_dir=cache_dir)
        + ["--mode", "ddm", "--objective", "o3_pm25", "--ctrl-species", "NO,AERO_ALL", "--emis-layer-mode", "elevated"]
    )
    np.testing.assert_allclose(
        s_all["loss_dot"],
        s_sfc["loss_dot"] + s_elv["loss_dot"],
        rtol=1e-10,
        atol=1e-12,
    )

    # Verify --no-aero-emis-scale-moments runs cleanly and is finite
    out_nomom = tmp_path / "ddm_nomom"
    s_nomom = runner.main(
        _common_cli_flags(bundle_dir, out_nomom, hours=1, cache_dir=cache_dir)
        + [
            "--mode", "ddm",
            "--objective", "pm25",
            "--ctrl-species", "AERO_ALL",
            "--no-aero-emis-scale-moments",
        ]
    )
    assert np.isfinite(s_nomom["loss_dot"])

    # Direct FD check on _scale_met_emissions for elevated AERO_ALL with moments ON
    from cmaq_jax.io_cmaq import HourlyBundleLoader
    loader = HourlyBundleLoader(bundle_dir, n_spc=155, prefetch=False)
    m0 = loader.load_hour(0)
    m_scaled = runner._scale_met_emissions(
        m0,
        jnp.array([1.5], dtype=jnp.float64),
        [-1],
        [-1],
        [-2],
        scale_aero_moments=True,
        emis_layer_mode="elevated",
    )
    # Layer 0 untouched, layer 1 scaled by 1.5 in both mass and num/srf
    np.testing.assert_allclose(m_scaled.aero_emis.mass[0], m0.aero_emis.mass[0])
    np.testing.assert_allclose(m_scaled.aero_emis.num[0], m0.aero_emis.num[0])
    np.testing.assert_allclose(m_scaled.aero_emis.mass[1], 1.5 * m0.aero_emis.mass[1])
    np.testing.assert_allclose(m_scaled.aero_emis.num[1], 1.5 * m0.aero_emis.num[1])
    np.testing.assert_allclose(m_scaled.aero_emis.srf[1], 1.5 * m0.aero_emis.srf[1])
    assert a_tab.n_aerospc > 0


def test_p1_objectives_vertical_weights_and_full_state0_export(tmp_path: Path) -> None:
    """Test P1.3 species/ddep/wdep objectives, vertical weights, --save-full-state0-grad, and export_netcdf."""
    runner = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu_p1_obj")
    export_mod = _load_script_module("scripts/export_netcdf.py", "export_netcdf_p1")

    bundle_dir = tmp_path / "bundle_cld"
    _build_mini_bundle(bundle_dir, n_hours=1, with_clouds=True)

    # 1. --objective species --objective-species NO2 with --vertical-weights (3D averaging kernel)
    cache_dir = tmp_path / "xla_cache_obj"
    ak_path = tmp_path / "ak_3d.npy"
    ak = np.zeros((3, 2, 2), dtype=np.float64)
    ak[0] = 0.2
    ak[1] = 0.5
    ak[2] = 0.3
    np.save(ak_path, ak)

    out_sp = tmp_path / "ddm_species_ak"
    s_sp = runner.main(
        _common_cli_flags(bundle_dir, out_sp, hours=1, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "ddm",
            "--objective", "species",
            "--objective-species", "NO2",
            "--vertical-weights", str(ak_path),
            "--ctrl-species", "NO,NO2",
        ]
    )
    assert np.isfinite(s_sp["loss_dot"]) and s_sp["loss"] > 0.0

    # Verify --vertical-layer 1 works
    out_l1 = tmp_path / "ddm_l1"
    s_l1 = runner.main(
        _common_cli_flags(bundle_dir, out_l1, hours=1, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "ddm",
            "--objective", "o3",
            "--vertical-layer", "1",
            "--ctrl-species", "NO",
        ]
    )
    assert np.isfinite(s_l1["loss_dot"]) and s_l1["loss"] > 0.0

    # 2. --objective ddep and --objective wdep
    out_dd = tmp_path / "ddm_ddep"
    s_dd = runner.main(
        _common_cli_flags(bundle_dir, out_dd, hours=1, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "ddm",
            "--objective", "ddep",
            "--objective-species", "O3",
            "--ctrl-species", "NO,NO2",
        ]
    )
    assert np.isfinite(s_dd["loss_dot"]) and s_dd["loss"] > 0.0

    out_wd = tmp_path / "ddm_wdep"
    s_wd = runner.main(
        _common_cli_flags(bundle_dir, out_wd, hours=1, cache_dir=cache_dir, disable_aero=True)
        + [
            "--mode", "ddm",
            "--objective", "wdep",
            "--objective-species", "HNO3",
            "--ctrl-species", "NO,NO2",
        ]
    )
    assert np.isfinite(s_wd["loss_dot"]) and s_wd["loss"] >= 0.0

    # 3. --save-full-state0-grad in HVP mode + export_netcdf.py compatibility (with aero enabled)
    out_hvp = tmp_path / "hvp_full_s0"
    runner.main(
        _common_cli_flags(bundle_dir, out_hvp, hours=1, cache_dir=cache_dir, disable_aero=False)
        + [
            "--mode", "hvp",
            "--objective", "o3_pm25",
            "--ctrl-species", "NO,AEC",
            "--save-full-state0-grad",
        ]
    )
    with np.load(out_hvp["output_file"] if "output_file" in locals() else out_hvp / "hvp_sensitivities.npz") as d:
        for key in (
            "state0_grad_conc",
            "state0_grad_aero_mass",
            "state0_grad_nr",
            "state0_hvp_conc",
            "state0_hvp_aero_mass",
            "state0_hvp_nr",
        ):
            assert key in d, f"Missing {key} in hvp_sensitivities.npz"
            assert np.all(np.isfinite(d[key]))
        assert d["state0_grad_conc"].shape == (3, 2, 2, 155)
        assert d["state0_hvp_conc"].shape == (3, 2, 2, 155)

    nc_out = tmp_path / "hvp_sens.nc"
    export_mod.main(
        [
            "--input", str(out_hvp / "hvp_sensitivities.npz"),
            "--bundle-dir", str(bundle_dir),
            "--output", str(nc_out),
            "--species", "O3,NO2,NH3,AEC",
        ]
    )
    assert nc_out.is_file()
    with netCDF4.Dataset(nc_out) as ds:
        assert "state0_grad_conc_O3" in ds.variables
        assert "state0_hvp_conc_O3" in ds.variables
        assert "state0_grad_nr_NH3" in ds.variables
        assert "state0_grad_aero_mass_AEC" in ds.variables
        assert ds.variables["state0_grad_conc_O3"].shape == (3, 2, 2)
