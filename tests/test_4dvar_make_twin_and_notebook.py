"""CPU tests for scripts/make_twin_obs.py (EBI twin obs generator) and the A100 Colab notebook."""

from __future__ import annotations

import ast
import dataclasses
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import Grid3D
from cmaq_jax.io_cmaq import (
    save_grid_bundle,
    save_hourly_met_bundle,
    save_init_state_bundle,
)
from cmaq_jax.obs.batch import (
    ObsBundleLoader,
    load_obs_hour_npz,
    pad_obs_batch,
    save_obs_hour_npz,
    write_obs_bundle_manifest,
)
from cmaq_jax.obs.grid_map import LCCProjection
from cmaq_jax.obs.readers.tropomi import TROPOMINO2Pixels, build_tropomi_no2_hour_operator
from cmaq_jax.obs.vertical import compute_interface_pressures, compute_layer_air_mass

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]

_tsm_spec = importlib.util.spec_from_file_location(
    "_tsm_make_twin", Path(__file__).with_name("test_streaming_and_memory.py")
)
_tsm = importlib.util.module_from_spec(_tsm_spec)  # type: ignore[arg-type]
_tsm_spec.loader.exec_module(_tsm)  # type: ignore[union-attr]


def _load_script(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_make_twin_obs_ebi_end_to_end_cpu(tmp_path: Path) -> None:
    """scripts/make_twin_obs.py runs EBI with perturbed NOX_LOW & NOX_LIGHTNING and adds stored-sigma noise."""
    twin_mod = _load_script("scripts/make_twin_obs.py", "_test_make_twin_obs")

    # 1. Verify shipped configs/4dvar_12se1_twin.yaml parses cleanly for make_twin_obs.py
    _, rargs_ship, icfg_ship, tcfg_ship, _ = twin_mod._parse_twin_config(
        [str(REPO_ROOT / "configs" / "4dvar_12se1_twin.yaml")]
    )
    assert tcfg_ship.chem_solver == "ebi"
    assert tcfg_ship.add_noise is True
    assert rargs_ship.start_hour == 11
    assert rargs_ship.hours == 8
    assert icfg_ship.control_z_ranges_km == {
        "NOX_LOW": (None, 4.0),
        "NOX_LIGHTNING": (4.0, None),
    }

    # 2. Build a tiny 4x3x3 CB6r5 bundle on disk (2 hours) spanning below & above 4 km
    model = CB6r5Model.from_def()
    amap = build_aero_mech_map(model.mech)
    nz, ny, nx = 4, 3, 3
    state0_full, met0, grid_base = _tsm._make_small_3d_problem(model, amap, nz=nz, ny=ny, nx=nx)
    state0 = dataclasses.replace(
        state0_full, aero=None, nr_conc=None, aero_ddep=None, nr_ddep=None
    )
    spc = model.mech.species_index

    zf_1d = np.array([1000.0, 3000.0, 6000.0, 10000.0], dtype=np.float64)
    zh_1d = np.array([500.0, 2000.0, 4500.0, 8000.0], dtype=np.float64)
    x3face = 1.0 - np.concatenate([[0.0], zf_1d]) / zf_1d[-1]
    zf_3d = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh_3d = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()
    grid = Grid3D(dx1=grid_base.dx1, dx2=grid_base.dx2, x3face=jnp.asarray(x3face))

    temp_np = np.asarray(met0.temp, dtype=np.float64)
    pres_3d = np.broadcast_to(np.exp(-zh_1d / 8500.0)[:, None, None], (nz, ny, nx)).copy()
    rho_3d = pres_3d * 1.225 * (288.0 / temp_np)
    rhoj_3d = rho_3d * zf_1d[-1]

    emis_4d = np.zeros((nz, ny, nx, model.mech.n_species), dtype=np.float64)
    emis_4d[0, :, :, spc["NO"]] = 1.0e-5
    emis_4d[0, :, :, spc["NO2"]] = 4.0e-6
    emis_4d[2, :, :, spc["NO"]] = 2.0e-5
    emis_4d[2, 0, 2, spc["NO"]] = 1.0e-13  # below 1e-6 * max -> fixed at 1.0

    met_h = dataclasses.replace(
        met0,
        zf=jnp.asarray(zf_3d),
        zh=jnp.asarray(zh_3d),
        pres=jnp.asarray(pres_3d),
        airdens=jnp.asarray(rho_3d),
        rhoj=jnp.asarray(rhoj_3d),
        emis=jnp.asarray(emis_4d),
        aero_emis=None,
        aero_vd=None,
        nr_emis=None,
        nr_vd=None,
    )

    bundle_dir = tmp_path / "mini_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    grid_meta = {
        "gdnam": "MINI_TWIN",
        "sdate": 2022182,
        "stime": 110000,
        "tstep": 10000,
        "mech_name": "cb6r5_ae7_aq",
        "n_hours": 2,
    }
    save_grid_bundle(
        bundle_dir / "grid.npz",
        grid,
        mech_name="cb6r5_ae7_aq",
        crs_meta=grid_meta,
    )
    save_init_state_bundle(bundle_dir / "init_state.npz", state0, dtype=np.float64)
    for h in range(3):
        save_hourly_met_bundle(bundle_dir / "hourly" / f"hour_{h:04d}.npz", met_h)

    # 3. Build a compatible source obs bundle (tropomi_no2 + evaluate_only surface_aqs_NO2)
    src_obs_dir = tmp_path / "src_obs_bundle"
    proj = LCCProjection(
        p_alp=33.0, p_bet=45.0, p_gam=-97.0, xcent=-97.0, ycent=40.0,
        xorig=792_000.0, yorig=-1_080_000.0, xcell=12_000.0, ycell=12_000.0,
        ny=ny, nx=nx,
    )
    air_mass_3d = compute_layer_air_mass(zf_3d, rho_3d)
    p_edges_3d = compute_interface_pressures(air_mass_3d, vgtop=5_000.0)
    psfc_mean = float(np.mean(p_edges_3d[0]))
    ret_edges = np.linspace(psfc_mean, 5_000.0, 5)
    tm5_a = np.stack([ret_edges[:-1], ret_edges[1:]], axis=1)
    tm5_b = np.zeros_like(tm5_a)

    n_pix = ny * nx
    lat_c = np.zeros((n_pix, 4))
    lon_c = np.zeros((n_pix, 4))
    lat_m = np.zeros((n_pix,))
    lon_m = np.zeros((n_pix,))
    p_i = 0
    for j in range(ny):
        for i in range(nx):
            xc = proj.xorig + (i + 0.5) * proj.xcell
            yc = proj.yorig + (j + 0.5) * proj.ycell
            xs = np.array([xc - 0.35 * proj.xcell, xc + 0.35 * proj.xcell, xc + 0.35 * proj.xcell, xc - 0.35 * proj.xcell])
            ys = np.array([yc - 0.35 * proj.ycell, yc - 0.35 * proj.ycell, yc + 0.35 * proj.ycell, yc + 0.35 * proj.ycell])
            lat_c[p_i], lon_c[p_i] = proj.xy_to_latlon(xs, ys)
            lm, lom = proj.xy_to_latlon(xc, yc)
            lat_m[p_i], lon_m[p_i] = float(lm), float(lom)
            p_i += 1

    t0 = datetime(2022, 7, 1, 11, 0, 0, tzinfo=timezone.utc).timestamp()
    for h in range(2):
        pix = TROPOMINO2Pixels(
            y=np.full((n_pix,), 1.0e-4),
            precision=np.full((n_pix,), 8.0e-6),
            ak_total=np.broadcast_to(np.array([[0.55, 0.70, 0.95, 1.20]]), (n_pix, 4)).copy(),
            amf_trop=np.full((n_pix,), 1.2),
            amf_total=np.full((n_pix,), 1.8),
            tropopause_idx=np.full((n_pix,), 3, dtype=np.int32),
            tm5_a=tm5_a, tm5_b=tm5_b,
            surface_pressure=np.full((n_pix,), psfc_mean),
            qa_value=np.full((n_pix,), 0.95),
            lat=lat_m, lon=lon_m, lat_corners=lat_c, lon_corners=lon_c,
            time_utc=np.full((n_pix,), t0 + 3600.0 * h),
        )
        op = build_tropomi_no2_hour_operator(
            pix, proj=proj, air_mass_3d=air_mass_3d, p_edges_3d=p_edges_3d,
            no2_species_idx=spc["NO2"], footprint="subsample", subsample_n=3,
            boundary_cells=0, superobs=False,
        )
        b_sat, m_sat = pad_obs_batch(
            y=op["y"], sigma=op["sigma"], row=op["row"], flat_idx=op["flat_idx"], w=op["w"],
            n_obs_max=n_pix + 1, n_nnz_max=max(1, int(op["row"].size)),
            product="tropomi_no2", species_index=spc["NO2"], field_source="aconc",
            operator_kind="linear", evaluate_only=False, units="mol m^-2",
            lat=op["lat"], lon=op["lon"], time_utc=op["time_utc"], is_surface=False,
        )
        save_obs_hour_npz(src_obs_dir / "tropomi_no2" / f"hour_{h:04d}.npz", b_sat, m_sat)

        b_sfc, m_sfc = pad_obs_batch(
            y=np.array([10.0]), sigma=np.array([1.5]), row=np.array([0], dtype=np.int32),
            flat_idx=np.array([4], dtype=np.int32), w=np.array([1000.0]),
            n_obs_max=2, n_nnz_max=2, product="surface_aqs_NO2", species_index=spc["NO2"],
            field_source="aconc", operator_kind="point", evaluate_only=True, units="ppbV",
            is_surface=True,
        )
        save_obs_hour_npz(src_obs_dir / "surface_aqs_NO2" / f"hour_{h:04d}.npz", b_sfc, m_sfc)

    write_obs_bundle_manifest(
        src_obs_dir,
        model_bundle_dir=bundle_dir,
        grid_meta=grid_meta,
        grid_shape=(nz, ny, nx),
        n_hours=2,
        products_info=[
            {"product": "tropomi_no2", "type": "tropomi_no2", "units": "mol m^-2", "counts_per_hour": [n_pix, n_pix], "n_obs_max": n_pix + 1, "n_nnz_max": int(op["row"].size), "weight": 1.0},
            {"product": "surface_aqs_NO2", "type": "surface_aqs", "units": "ppbV", "counts_per_hour": [1, 1], "n_obs_max": 2, "n_nnz_max": 2, "weight": 1.0},
        ],
    )

    # 4. Run make_twin_obs.py with EBI (both noisy and noiseless)
    def _write_cfg(name: str, out_dir: Path, *, add_noise: bool) -> Path:
        p = tmp_path / name
        p.write_text(
            json.dumps(
                {
                    "run": {
                        "bundle_dir": str(bundle_dir),
                        "start_hour": 0,
                        "hours": 2,
                        "dt_sec": 300.0,
                        "steps_per_hour": 2,
                        "physics": {"aero": False, "cldproc": False, "sfc_hono": False},
                        "advanced": {
                            "chem_solver": "ros3",
                            "vdiff_n_substeps": 2,
                            "hadv_n_substeps": 1,
                            "hdiff_n_substeps": 1,
                            "no_prefetch": True,
                        },
                    },
                    "observations": {
                        "obs_bundle_dir": str(out_dir),
                        "products": [
                            {"type": "tropomi_no2", "weight": 1.0, "evaluate_only": False},
                            {"type": "surface_aqs", "species": ["NO2"], "evaluate_only": True},
                        ],
                    },
                    "inversion": {
                        "inversion_dir": str(tmp_path / "inv_unused"),
                        "controls": {
                            "NOX_LOW": {"species": ["NO", "NO2", "HONO"], "z_max_km": 4.0, "prior_rel_error": 0.5},
                            "NOX_LIGHTNING": {"species": ["NO"], "z_min_km": 4.0, "prior_rel_error": 1.0},
                        },
                        "correlation": "gaussian",
                        "zero_emission_cells": "fix",
                        "zero_emission_rel_threshold": 1.0e-6,
                    },
                    "twin": {
                        "source_obs_bundle_dir": str(src_obs_dir),
                        "output_obs_bundle_dir": str(out_dir),
                        "seed": 2026,
                        "add_noise": add_noise,
                        "chem_solver": "ebi",
                        "truth_fields": {
                            "NOX_LOW": {"pattern": "east_west", "scale_a": 1.5, "scale_b": 0.7, "smooth_sigma_cells": 0.8},
                            "NOX_LIGHTNING": {"pattern": "north_south", "scale_a": 1.4, "scale_b": 0.6, "smooth_sigma_cells": 0.8},
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        return p

    out_noisy = tmp_path / "twin_obs_noisy"
    out_clean = tmp_path / "twin_obs_clean"
    sum_noisy = twin_mod.main([str(_write_cfg("twin_noisy.json", out_noisy, add_noise=True))])
    sum_clean = twin_mod.main([str(_write_cfg("twin_clean.json", out_clean, add_noise=False))])

    assert sum_noisy["chem_solver"] == "ebi"
    assert sum_noisy["sampled_obs_counts"]["tropomi_no2"] == 2 * n_pix
    assert sum_noisy["sampled_obs_counts"]["surface_aqs_NO2"] == 2
    assert (out_noisy / "twin_truth.npz").is_file()
    assert (out_noisy / "twin_summary.json").is_file()

    # Validate output bundle loads cleanly through ObsBundleLoader with model_bundle_dir check
    loader = ObsBundleLoader(
        out_noisy,
        model_bundle_dir=bundle_dir,
        product_evaluate_only={"tropomi_no2": False, "surface_aqs_NO2": True},
        expected_grid_shape=(nz, ny, nx),
    )
    assert set(loader.products) == {"tropomi_no2", "surface_aqs_NO2"}

    # Verify stored sigma & mask are preserved, padding is 0, and noise matches stored sigma scale
    with np.load(out_noisy / "twin_truth.npz") as dt:
        s_true = dt["s_true"]
        assert s_true.shape == (ny, nx, 2)
        assert float(s_true[0, 2, 1]) == 1.0  # fixed trace lightning cell
        assert float(np.max(s_true[:, :, 0])) > 1.2 and float(np.min(s_true[:, :, 0])) < 0.9

    b_src, _ = load_obs_hour_npz(src_obs_dir / "tropomi_no2" / "hour_0000.npz", as_jax=False)
    b_cln, _ = load_obs_hour_npz(out_clean / "tropomi_no2" / "hour_0000.npz", as_jax=False)
    b_nsy, _ = load_obs_hour_npz(out_noisy / "tropomi_no2" / "hour_0000.npz", as_jax=False)
    np.testing.assert_array_equal(b_nsy.sigma, b_src.sigma)
    np.testing.assert_array_equal(b_nsy.mask, b_src.mask)
    assert float(b_nsy.y[-1]) == 0.0  # padded slot stays 0
    m = np.asarray(b_nsy.mask, dtype=bool)
    z_scores = (np.asarray(b_nsy.y)[m] - np.asarray(b_cln.y)[m]) / np.asarray(b_nsy.sigma)[m]
    assert np.all(np.isfinite(z_scores))
    assert float(np.max(np.abs(z_scores))) > 0.1
    assert float(np.max(np.abs(z_scores))) < 5.0


def test_a100_4dvar_adjoint_check_notebook_valid_structure(tmp_path: Path) -> None:
    """A100 Colab notebook is valid nbformat 4 JSON with valid Python/YAML and 40 GB / 80 GB+ stages."""
    nb_path = REPO_ROOT / "notebooks" / "cmaq_jax_a100_4dvar_adjoint_check_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6

    all_src = ""
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        all_src += "\n" + src
        if cell["cell_type"] == "code":
            ast.parse(src)

    # Extract embedded helper script and check its Python syntax too
    marker_start = "HELPER_PY = r'''"
    marker_end = "\n'''\nPath('/content/run_a100_adjoint_check_step.py')"
    i0 = all_src.index(marker_start) + len(marker_start)
    i1 = all_src.index(marker_end, i0)
    helper_src = all_src[i0:i1]
    ast.parse(helper_src)

    for token in (
        "A100",
        "START_HOUR       = 17",
        "WINDOW_HOURS     = 2",
        "MEM_FRACTION     = 0.95",
        "XLA_PYTHON_CLIENT_MEM_FRACTION={MEM_FRACTION}",
        "offload_steps: true",
        "chem_chunk_size: auto",
        "aero_chunk_z: auto",
        "phot_chunk_y: auto",
        "cld_chunk_y: auto",
        "MemAvailable",
        "MIN_REQUIRED_RAM_GIB",
        "RUN_NO_OFFLOAD_COMPARE",
        "NO_OFFLOAD_MIN_VRAM_GIB = 78.0",
        "ros3_dt_min: 1.0e-15",
        "NOX_LOW",
        "NOX_LIGHTNING",
        "z_max_km: 4.0",
        "z_min_km: 4.0",
        "tropomi_no2",
        "evaluate_only: true",
        "PERTURB_DELTA    = 0.05",
        "step1_ros3_restart_h",
        "step2_adjoint_offload_h",
        "step3_fwd_perturb",
        "step4_adjoint_no_offload_h",
        "adjoint_vs_fd_comparison.txt",
        "offload_vs_no_offload_comparison.txt",
    ):
        assert token in all_src, f"Expected token {token!r} in A100 Colab notebook"

    # Parse rendered ADJOINT_CHECK_YAML through scripts/run_4dvar.py to validate schema & defaults
    y_start = "ADJOINT_CHECK_YAML = f'''"
    y_end = "\n'''\nPath('/content/cfg_step2_adjoint.yaml')"
    yi0 = all_src.index(y_start) + len(y_start)
    yi1 = all_src.index(y_end, yi0)
    yaml_tmpl = all_src[yi0:yi1]
    rendered_yaml = eval(  # noqa: S307 - formatting notebook template with static constants
        f"f'''{yaml_tmpl}'''",
        {
            "LOCAL_BUNDLE": str(tmp_path / "bundle"),
            "LOCAL_OBS": str(tmp_path / "obs"),
            "OUT_ROOT": str(tmp_path / "out"),
            "CACHE_DIR": str(tmp_path / "cache"),
            "START_HOUR": 17,
            "WINDOW_HOURS": 2,
            "STEPS_PER_HOUR": 12,
        },
    )
    cfg_file = tmp_path / "cfg_step2_adjoint.yaml"
    cfg_file.write_text(rendered_yaml, encoding="utf-8")
    r4d = _load_script("scripts/run_4dvar.py", "_test_r4d_nb")
    _, rargs, icfg, _ = r4d._parse_4dvar_config([str(cfg_file)])
    assert rargs.start_hour == 17
    assert rargs.hours == 2
    assert rargs.steps_per_hour == 12
    assert rargs.offload_steps is True
    assert rargs.chem_chunk_size == "auto"
    assert rargs.aero_chunk_z == "auto"
    assert rargs.phot_chunk_y == "auto"
    assert rargs.cld_chunk_y == "auto"
    assert rargs.ros3_dt_min == 1.0e-15
    assert icfg.control_z_ranges_km == {
        "NOX_LOW": (None, 4.0),
        "NOX_LIGHTNING": (4.0, None),
    }

    # Smoke-test embedded helper's compare and compare-offload commands
    helper_file = tmp_path / "helper.py"
    helper_file.write_text(helper_src, encoding="utf-8")
    hspec = importlib.util.spec_from_file_location("_test_a100_helper", helper_file)
    assert hspec is not None and hspec.loader is not None
    hmod = importlib.util.module_from_spec(hspec)
    hspec.loader.exec_module(hmod)

    off_dir = tmp_path / "off"
    no_dir = tmp_path / "no_off"
    off_dir.mkdir()
    no_dir.mkdir()
    for d, off_flag, peak_gib, h18_s, h17_s, eps in (
        (off_dir, True, 31.4, 210.0, 95.0, 1.0e-9),
        (no_dir, False, 38.9, 175.0, 62.0, 0.0),
    ):
        (d / "adjoint_result.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "offload_steps": off_flag,
                    "J_obs": 120.5 + eps,
                    "grad_by_group": {"NOX_LOW": -42.0 + eps, "NOX_LIGHTNING": -8.5 - eps},
                    "ros3_unfinished_cells": 0,
                    "wall_s": h18_s + h17_s + 40.0,
                    "start_hour": 17,
                    "n_hours": 2,
                    "rev_hour_wall_s": {"h18": h18_s, "h17": h17_s},
                    "peak_vram_gib": peak_gib,
                    "resolved_chunks": {"chem_chunk_size": 1920, "aero_chunk_z": 7},
                }
            )
        )
        np.savez(
            d / "adjoint_grads.npz",
            group_names=np.asarray(["NOX_LOW", "NOX_LIGHTNING"], dtype=str),
            hour_grads=np.full((2, 2, 2, 2), -5.0 + eps, dtype=np.float64),
            grad_spatial=np.full((2, 2, 2), -10.0 + 2 * eps, dtype=np.float64),
            J_obs=np.asarray(120.5 + eps, dtype=np.float64),
        )

    from types import SimpleNamespace

    cmp_off_json = tmp_path / "offload_vs_no_offload.json"
    cmp_off_txt = tmp_path / "offload_vs_no_offload.txt"
    hmod.cmd_compare_offload(
        SimpleNamespace(
            offload_dir=str(off_dir),
            no_offload_dir=str(no_dir),
            out_json=str(cmp_off_json),
            out_txt=str(cmp_off_txt),
        )
    )
    cmp_off = json.loads(cmp_off_json.read_text())
    assert cmp_off["peak_vram_saved_gib"] == 7.5
    assert cmp_off["hour_grads_l2_rel_diff"] < 1.0e-8
    txt = cmp_off_txt.read_text()
    assert "Peak VRAM:" in txt and "Rev Hour" in txt and "h18" in txt and "h17" in txt

