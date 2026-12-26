"""Tests for per-source emission diagnostics and inline-emission bug fixes.

Covers:
  1. End-to-end ``preprocess_cmaq_netcdf_case(..., emis_source_diagnostics=True)``
     with all emission sources enabled (gridded area sectors, multiple PT3D
     point sectors, lightning NO, BEIS4 biogenic, soil NO, sea spray, MGEMIS
     DMS, and STAGE HCHO bidirectional flux):
     - Separate ``emis_source_diagnostics.npz`` file written with hourly domain
       totals [mol/s] and vertical layer profiles for NO, NO2, HONO, SO2, ISOP,
       FORM, and DMS.
     - Per-source sum matches total applied emissions (both the recorded total
       and independently reconstructed from saved ``hour_XXXX.npz`` ``emis``)
       to within ``1e-6`` relative across all hours, layers, and species.
     - Bit-for-bit identical ``hour_XXXX.npz`` arrays with diagnostics on vs off.
  2. Strict YAML-only config loading for ``emis_source_diagnostics`` (no new
     CLI flags accepted).
  3. Regression test for ``ltng.py`` RC-regression ``float32(0.2)`` ``OCNMASK``
     threshold parity with CMAQ v6.0 ``LTNG_DEFN.F``.
  4. Regression test for ``scripts/preprocess_cmaq.py`` ``_resolve_cmaq_restart_dir``
     discovering EPA's ``CCTM_BSOILOUT_*.nc`` soil-NO restart files.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import jax
import netCDF4
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.beis4 import BEIS4_BVOC_TYPES
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import parse_yaml_only_config
from cmaq_jax.io_cmaq import (
    DIAG_EMIS_SPECIES,
    MWAIR_G_MOL,
    load_emis_source_diagnostics,
    preprocess_cmaq_netcdf_case,
    unpack_sparse_emis,
)
from cmaq_jax.ltng import compute_ltng_column_no_from_rc

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
_LTNG_HARNESS_BIN = REPO_ROOT / "tools" / "emis_harness" / "build" / "ltng_driver"
_HRNO_HARNESS_BIN = REPO_ROOT / "tools" / "emis_harness" / "build" / "hrno_driver"


def _load_preprocess_script():
    spec = importlib.util.spec_from_file_location(
        "preprocess_cmaq_diag_test", REPO_ROOT / "scripts" / "preprocess_cmaq.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["preprocess_cmaq_diag_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _create_ioapi_nc(
    path: Path,
    *,
    timestamps: list[tuple[int, int]],
    dims: dict[str, int],
    attrs: dict[str, object] | None = None,
) -> netCDF4.Dataset:
    ds = netCDF4.Dataset(path, "w")
    ds.createDimension("TSTEP", len(timestamps))
    ds.createDimension("DATE-TIME", 2)
    ds.createDimension("VAR", 1)
    for k, v in dims.items():
        ds.createDimension(k, v)
    tflag = ds.createVariable("TFLAG", "i4", ("TSTEP", "VAR", "DATE-TIME"))
    for i, (jd, jt) in enumerate(timestamps):
        tflag[i, 0, 0] = jd
        tflag[i, 0, 1] = jt
    if attrs:
        for k, v in attrs.items():
            setattr(ds, k, v)
    return ds


def _build_all_sources_synthetic_case(tmp_path: Path, model: CB6r5Model) -> dict[str, object]:
    """Build a compact 5-layer, 2x3, 2-hour synthetic CMAQ case exercising every emission source."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = 5, 2, 3
    dx = 12000.0
    x3face = np.array([1.0, 0.96, 0.88, 0.72, 0.45, 0.0], dtype=np.float32)
    vgtop = 5000.0
    timestamps = [(2022182, 160000), (2022182, 170000)]
    nt = len(timestamps)

    # 1) GRIDCRO2D + GRIDDOT2D + LUFRAC_CRO + OCEAN
    gcro_p = tmp_path / "GRIDCRO2D.nc"
    with _create_ioapi_nc(
        gcro_p,
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny, "COL": nx},
        attrs={"XCELL": dx, "YCELL": dx, "XORIG": 0.0, "YORIG": 0.0, "GDTYP": 2},
    ) as ds:
        for name, vals in [
            ("LAT", np.full((1, 1, ny, nx), 34.0, dtype=np.float32)),
            ("LON", np.full((1, 1, ny, nx), -84.0, dtype=np.float32)),
            ("PURB", np.full((1, 1, ny, nx), 20.0, dtype=np.float32)),
            ("HT", np.full((1, 1, ny, nx), 200.0, dtype=np.float32)),
            ("LWMASK", np.array([[[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]]], dtype=np.float32)),
            ("MSFX2", np.ones((1, 1, ny, nx), dtype=np.float32)),
            ("SLTYP", np.array([[[[6.0, 6.0, 14.0], [3.0, 6.0, 14.0]]]], dtype=np.float32)),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = vals

    lufrac_p = tmp_path / "LUFRAC_CRO.nc"
    with _create_ioapi_nc(
        lufrac_p, timestamps=[(2022182, 0)], dims={"LAY": 40, "ROW": ny, "COL": nx}
    ) as ds:
        lu = np.zeros((1, 40, ny, nx), dtype=np.float32)
        lu[0, 28, :, :2] = 0.7  # deciduous forest
        lu[0, 32, :, :2] = 0.3  # grassland
        lu[0, 16, :, 2] = 1.0   # open ocean
        v = ds.createVariable("LUFRAC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = lu

    gdot_p = tmp_path / "GRIDDOT2D.nc"
    with _create_ioapi_nc(
        gdot_p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny + 1, "COL": nx + 1}
    ) as ds:
        v = ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = np.ones((1, 1, ny + 1, nx + 1), dtype=np.float32)

    ocn_p = tmp_path / "OCEAN.nc"
    with _create_ioapi_nc(
        ocn_p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        open_arr = np.zeros((1, 1, ny, nx), dtype=np.float32)
        open_arr[:, :, :, 2] = 0.9
        surf_arr = np.zeros((1, 1, ny, nx), dtype=np.float32)
        surf_arr[:, :, :, 2] = 0.1
        dms_arr = np.zeros((1, 1, ny, nx), dtype=np.float32)
        dms_arr[:, :, :, 2] = 3.5  # nmol/L seawater DMS
        for name, arr in [("OPEN", open_arr), ("SURF", surf_arr), ("DMS", dms_arr)]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = arr

    # 2) METCRO3D, METDOT3D, METCRO2D
    zf_1d = np.array([35.0, 200.0, 800.0, 3000.0, 12000.0], dtype=np.float32)
    zh_1d = np.array([17.5, 117.5, 500.0, 1900.0, 7500.0], dtype=np.float32)
    ta_1d = np.array([300.0, 298.0, 293.0, 278.0, 240.0], dtype=np.float32)
    pres_1d = np.array([100500.0, 98000.0, 90000.0, 72000.0, 30000.0], dtype=np.float32)
    dens_1d = pres_1d / (287.04 * ta_1d)
    rhoj_1d = np.full(nz, 10000.0, dtype=np.float32)

    m3d_p = tmp_path / "METCRO3D.nc"
    with _create_ioapi_nc(
        m3d_p,
        timestamps=timestamps,
        dims={"LAY": nz, "ROW": ny, "COL": nx},
        attrs={"VGLVLS": x3face, "VGTOP": vgtop, "XCELL": dx, "YCELL": dx},
    ) as ds:
        for name, prof in [
            ("TA", ta_1d),
            ("PRES", pres_1d),
            ("DENS", dens_1d),
            ("DENSA_J", rhoj_1d),
            ("ZF", zf_1d),
            ("ZH", zh_1d),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = np.broadcast_to(prof[None, :, None, None], (nt, nz, ny, nx))
        qv_v = ds.createVariable("QV", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        qv_v[:] = np.full((nt, nz, ny, nx), 0.012, dtype=np.float32)

    mdot_p = tmp_path / "METDOT3D.nc"
    with _create_ioapi_nc(
        mdot_p, timestamps=timestamps, dims={"LAY": nz, "ROW": ny + 1, "COL": nx + 1}
    ) as ds:
        for name, val in [("UWINDC", 4.0), ("VWINDC", 2.0)]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = np.full((nt, nz, ny + 1, nx + 1), val, dtype=np.float32)

    m2d_p = tmp_path / "METCRO2D.nc"
    with _create_ioapi_nc(
        m2d_p, timestamps=timestamps, dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        m2d_fields = {
            "TEMP2": 301.0,
            "TEMPG": 303.0,
            "Q2": 0.014,
            "PRSFC": 101200.0,
            "USTAR": 0.45,
            "HFX": 180.0,
            "LH": 120.0,
            "PBL": 1400.0,
            "MOLI": -0.02,
            "WSTAR": 1.6,
            "RADYNI": 0.02,
            "RSTOMI": 0.008,
            "RGRND": 650.0,
            "LAI": 3.5,
            "VEG": 0.8,
            "ZRUF": 0.5,
            "SOIM1": 0.25,
            "SOIM2": 0.28,
            "SOIT1": 299.0,
            "SOIT2": 297.0,
            "WSPD10": 6.5,
            "TSEASFC": 299.0,
            "SNOCOV": 0.0,
            "SEAICE": 0.0,
            "RN": 0.25,
            "RC": 0.40,
        }
        for name, val in m2d_fields.items():
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = np.full((nt, 1, ny, nx), val, dtype=np.float32)

    # 3) ICON
    icon_p = tmp_path / "ICON.nc"
    with _create_ioapi_nc(
        icon_p, timestamps=[(2022182, 160000)], dims={"LAY": nz, "ROW": ny, "COL": nx}
    ) as ds:
        for spc in ("O3", "NO", "NO2", "SO2", "ISOP", "FORM"):
            if spc in model.mech.species:
                v = ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = np.full((1, nz, ny, nx), 0.02, dtype=np.float32)

    # 4) Two gridded area emission streams (GRIDDED_EMIS and GR_RES_FIRES)
    emis_all_p = tmp_path / "emis_mole_all.nc"
    with _create_ioapi_nc(
        emis_all_p, timestamps=timestamps, dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        for name, val in [
            ("NO", 1.2),
            ("NO2", 0.35),
            ("HONO", 0.02),
            ("SO2", 0.55),
            ("FORM", 0.18),
            ("ISOP", 0.05),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = "moles/s"
            arr = np.full((nt, 1, ny, nx), val, dtype=np.float32)
            arr[1] *= 1.15
            v[:] = arr

    emis_rwc_p = tmp_path / "emis_mole_rwc.nc"
    with _create_ioapi_nc(
        emis_rwc_p, timestamps=timestamps, dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        for name, val in [("NO", 0.12), ("NO2", 0.04), ("FORM", 0.09), ("SO2", 0.03)]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = "moles/s"
            v[:] = np.full((nt, 1, ny, nx), val, dtype=np.float32)

    # 5) Two inline point-source sectors (PT_EGU and PT_FIRES)
    sg_egu_p = tmp_path / "stack_groups_ptegu.nc"
    with _create_ioapi_nc(
        sg_egu_p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": 2, "COL": 1}
    ) as ds:
        for name, vals in [
            ("COL", [1.0, 2.0]),
            ("ROW", [1.0, 2.0]),
            ("STKHT", [120.0, 80.0]),
            ("STKDM", [5.0, 4.0]),
            ("STKTK", [420.0, 390.0]),
            ("STKVE", [18.0, 14.0]),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = np.array(vals, dtype=np.float32).reshape(1, 1, 2, 1)

    inln_egu_p = tmp_path / "inln_mole_ptegu.nc"
    with _create_ioapi_nc(
        inln_egu_p, timestamps=timestamps, dims={"LAY": 1, "ROW": 2, "COL": 1}
    ) as ds:
        for name, vals in [
            ("NO", [[2.5, 1.5], [2.8, 1.7]]),
            ("NO2", [[0.3, 0.2], [0.35, 0.25]]),
            ("SO2", [[4.0, 2.2], [4.5, 2.4]]),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = "moles/s"
            v[:] = np.array(vals, dtype=np.float32).reshape(nt, 1, 2, 1)

    sg_fire_p = tmp_path / "stack_groups_ptfire.nc"
    with _create_ioapi_nc(
        sg_fire_p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": 1, "COL": 1}
    ) as ds:
        for name, vals in [
            ("COL", [2.0]),
            ("ROW", [1.0]),
            ("STKHT", [10.0]),
            ("STKDM", [1.0]),
            ("STKTK", [350.0]),
            ("STKVE", [2.0]),
            ("ACRESBURNED", [120.0]),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = np.array(vals, dtype=np.float32).reshape(1, 1, 1, 1)

    inln_fire_p = tmp_path / "inln_mole_ptfire.nc"
    with _create_ioapi_nc(
        inln_fire_p, timestamps=timestamps, dims={"LAY": 1, "ROW": 1, "COL": 1}
    ) as ds:
        for name, vals, units in [
            ("HFLUX", [5.0e6, 6.0e6], "BTU/hr"),
            ("NO", [0.8, 0.9], "moles/s"),
            ("NO2", [0.15, 0.18], "moles/s"),
            ("FORM", [0.4, 0.5], "moles/s"),
            ("HONO", [0.05, 0.06], "moles/s"),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = units
            v[:] = np.array(vals, dtype=np.float32).reshape(nt, 1, 1, 1)

    # 6) BEIS4 normalized emissions (BVOCs + Soil NO)
    beis_p = tmp_path / "beis4_beld6_norm_emis.nc"
    with _create_ioapi_nc(
        beis_p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        land_mask = np.array([[[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]]], dtype=np.float32)
        for btype in BEIS4_BVOC_TYPES:
            val = 8000.0 if btype == "ISOP" else (500.0 if btype in ("METH", "OVOC") else 50.0)
            for sfx in ("S", "W"):
                v = ds.createVariable(f"AVG_{btype}{sfx}", "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = land_mask * val
        for name, val in [
            ("AVG_NOAG_GROW", 1500.0),
            ("AVG_NOAG_NONGROW", 300.0),
            ("AVG_NONONAG", 600.0),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = land_mask * val

    # 7) Lightning parameters + hourly strike file
    ltng_parms_p = tmp_path / "LTNG_AllParms.nc"
    with _create_ioapi_nc(
        ltng_parms_p,
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny, "COL": nx},
        attrs={"XCELL": dx, "YCELL": dx},
    ) as ds:
        ocn_lt = np.array([[[[1.0, 1.0, 0.2], [1.0, 1.0, 0.2]]]], dtype=np.float32)
        for name, arr in [
            ("OCNMASK", ocn_lt),
            ("ICCG_SUM", np.full((1, 1, ny, nx), 3.0, dtype=np.float32)),
            ("ICCG_WIN", np.full((1, 1, ny, nx), 2.0, dtype=np.float32)),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = arr

    ltng_data_p = tmp_path / "WWLLNs_20220701.nc"
    with _create_ioapi_nc(
        ltng_data_p, timestamps=timestamps, dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        lnt = np.zeros((nt, 1, ny, nx), dtype=np.float32)
        lnt[0, 0, 0, 0] = 1.5
        lnt[0, 0, 1, 1] = 0.8
        lnt[1, 0, 0, 1] = 2.2
        v = ds.createVariable("LNT", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = lnt

    return {
        "gridcro2d_path": gcro_p,
        "griddot2d_path": gdot_p,
        "metcro3d_path": m3d_p,
        "metdot3d_path": mdot_p,
        "metcro2d_path": m2d_p,
        "lufrac_cro_path": lufrac_p,
        "icon_path": icon_p,
        "ocean_path": ocn_p,
        "beis_norm_emis_path": beis_p,
        "ltng_parms_path": ltng_parms_p,
        "ltng_data_path": ltng_data_p,
        "emis_paths": [("GRIDDED_EMIS", emis_all_p), ("GR_RES_FIRES", emis_rwc_p)],
        "pt3d_streams": [
            ("PT_EGU", sg_egu_p, inln_egu_p),
            ("PT_FIRES", sg_fire_p, inln_fire_p),
        ],
        "nz": nz,
        "ny": ny,
        "nx": nx,
        "nt": nt,
        "dx": dx,
        "x3face": x3face.astype(np.float64),
    }


def test_emis_source_diagnostics_sum_and_bit_exact_preservation(tmp_path: Path) -> None:
    """Per-source sum matches total applied emissions within 1e-6 rel and changes no bundle arrays."""
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    amap = build_aero_mech_map(model.mech, mech_name="cb6r5_ae7_aq")
    case = _build_all_sources_synthetic_case(tmp_path / "raw", model)

    common_kwargs = dict(
        gridcro2d_path=case["gridcro2d_path"],
        griddot2d_path=case["griddot2d_path"],
        metcro3d_path=case["metcro3d_path"],
        metdot3d_path=case["metdot3d_path"],
        metcro2d_path=case["metcro2d_path"],
        lufrac_cro_path=case["lufrac_cro_path"],
        icon_path=case["icon_path"],
        ocean_path=case["ocean_path"],
        emis_paths=case["emis_paths"],
        pt3d_streams=case["pt3d_streams"],
        enable_pt3d=True,
        mech_species=model.mech.species,
        mech_name="cb6r5_ae7_aq",
        aero_table=amap.aero_table,
        nr_names=amap.nr_names,
        enable_desid=True,
        depv_scheme="stage",
        enable_hcho_bidi=True,
        enable_aero_depv=True,
        enable_beis4=True,
        beis4_per_step=False,  # hourly path: biogenic and HCHO bidi emissions are written to `emis`
        stage_gas_per_step=False,
        beis_norm_emis_path=case["beis_norm_emis_path"],
        enable_soil_no=True,
        enable_ssemis=True,
        enable_mgemis=True,
        enable_ltng=True,
        ltng_parms_path=case["ltng_parms_path"],
        ltng_data_path=case["ltng_data_path"],
    )

    out_off = tmp_path / "bundle_off"
    out_on = tmp_path / "bundle_on"
    preprocess_cmaq_netcdf_case(out_off, emis_source_diagnostics=False, **common_kwargs)
    preprocess_cmaq_netcdf_case(out_on, emis_source_diagnostics=True, **common_kwargs)

    # 1) Separate file only written when enabled; existing bundle files bit-for-bit identical
    assert not (out_off / "emis_source_diagnostics.npz").exists()
    assert (out_on / "emis_source_diagnostics.npz").is_file()

    for rel in ("grid.npz", "init_state.npz", "hourly/hour_0000.npz", "hourly/hour_0001.npz"):
        with np.load(out_off / rel) as d_off, np.load(out_on / rel) as d_on:
            assert set(d_off.files) == set(d_on.files)
            for k in d_off.files:
                np.testing.assert_array_equal(d_off[k], d_on[k])

    # 2) Schema & source coverage
    diag = load_emis_source_diagnostics(out_on)
    assert diag["species_names"] == DIAG_EMIS_SPECIES
    expected_sources = (
        "gridded:GRIDDED_EMIS",
        "gridded:GR_RES_FIRES",
        "point:PT_EGU",
        "point:PT_FIRES",
        "lightning",
        "beis_biogenic",
        "soil_no",
        "seaspray",
        "mgemis_dms",
        "hcho_bidi",
    )
    assert diag["source_names"] == expected_sources

    layer_prof = diag["layer_profiles_mol_s"]
    dom_tot = diag["domain_totals_mol_s"]
    tot_layer = diag["total_applied_layer_profiles_mol_s"]
    tot_dom = diag["total_applied_domain_totals_mol_s"]
    ss_mass = diag["seaspray_mass_g_s"]

    nt, nz = int(case["nt"]), int(case["nz"])
    n_src = len(expected_sources)
    n_dspc = len(DIAG_EMIS_SPECIES)
    assert layer_prof.shape == (nt, n_src, nz, n_dspc)
    assert dom_tot.shape == (nt, n_src, n_dspc)
    assert tot_layer.shape == (nt, nz, n_dspc)
    assert tot_dom.shape == (nt, n_dspc)
    assert ss_mass.shape == (nt,)

    # Verify each source actively contributes its expected signature
    src_i = {s: i for i, s in enumerate(expected_sources)}
    spc_i = {s: i for i, s in enumerate(DIAG_EMIS_SPECIES)}
    assert np.all(dom_tot[:, src_i["gridded:GRIDDED_EMIS"], spc_i["NO"]] > 0.0)
    assert np.all(dom_tot[:, src_i["gridded:GR_RES_FIRES"], spc_i["NO"]] > 0.0)
    assert np.all(dom_tot[:, src_i["point:PT_EGU"], spc_i["SO2"]] > 0.0)
    assert np.all(dom_tot[:, src_i["point:PT_FIRES"], spc_i["FORM"]] > 0.0)
    assert np.all(dom_tot[:, src_i["lightning"], spc_i["NO"]] > 0.0)
    assert np.any(layer_prof[:, src_i["lightning"], 2:, spc_i["NO"]] > 0.0)
    assert np.all(dom_tot[:, src_i["beis_biogenic"], spc_i["ISOP"]] > 0.0)
    assert np.all(dom_tot[:, src_i["soil_no"], spc_i["NO"]] > 0.0)
    assert np.all(dom_tot[:, src_i["mgemis_dms"], spc_i["DMS"]] > 0.0)
    assert np.all(dom_tot[:, src_i["hcho_bidi"], spc_i["FORM"]] > 0.0)
    assert np.all(dom_tot[:, src_i["seaspray"], :] == 0.0)
    assert np.all(ss_mass > 0.0)

    # 3) Per-source sum == recorded total_applied (float64 exact, << 1e-6 relative)
    sum_layers = np.sum(layer_prof, axis=1)
    sum_dom = np.sum(dom_tot, axis=1)
    np.testing.assert_allclose(sum_layers, tot_layer, rtol=1.0e-12, atol=1.0e-15)
    np.testing.assert_allclose(sum_dom, tot_dom, rtol=1.0e-12, atol=1.0e-15)

    # 4) Independently reconstruct total applied emission [mol/s] from saved float32 hour_XXXX.npz
    ds_arr = np.abs(np.diff(case["x3face"]))
    cell_area = float(case["dx"]) ** 2
    mech_idx = {s.upper(): i for i, s in enumerate(model.mech.species)}
    n_mech = len(model.mech.species)
    for t in range(nt):
        with np.load(out_on / "hourly" / f"hour_{t:04d}.npz") as hd:
            rhoj = np.asarray(hd["rhoj"], dtype=np.float64)
            emis_ppmv = unpack_sparse_emis(
                hd["emis_idx"], hd["emis_vals"], n_spc=n_mech, dtype=np.float64
            )
            if emis_ppmv.ndim == 3:
                emis_ppmv = emis_ppmv[None, ...]
            nl = emis_ppmv.shape[0]
            ppmv_to_mol = (
                (rhoj[:nl] * ds_arr[:nl, None, None] * 1.0e3 / MWAIR_G_MOL) * cell_area * 1.0e-6
            )
            recon_layers = np.zeros((nz, n_dspc), dtype=np.float64)
            for di, spc in enumerate(DIAG_EMIS_SPECIES):
                recon_layers[:nl, di] = np.sum(
                    emis_ppmv[..., mech_idx[spc]] * ppmv_to_mol, axis=(1, 2)
                )
            # float32 storage quantization is ~1e-7, well within the 1e-6 relative tolerance
            np.testing.assert_allclose(sum_layers[t], recon_layers, rtol=1.0e-6, atol=1.0e-12)
            np.testing.assert_allclose(
                sum_dom[t], np.sum(recon_layers, axis=0), rtol=1.0e-6, atol=1.0e-12
            )


def test_emis_source_diagnostics_yaml_only_config(tmp_path: Path) -> None:
    """``emis_source_diagnostics`` is YAML-only (default False, True when set, rejected as CLI flag)."""
    mod = _load_preprocess_script()
    parser = mod.build_arg_parser()

    cfg_default = tmp_path / "default.yaml"
    cfg_default.write_text("output_dir: ./out\n", encoding="utf-8")
    ns_def = parse_yaml_only_config(
        parser, [str(cfg_default)], section="preprocess", required_fields=("output_dir",)
    )
    assert ns_def.emis_source_diagnostics is False

    cfg_on = tmp_path / "on.yaml"
    cfg_on.write_text(
        "output_dir: ./out\nadvanced:\n  emis_source_diagnostics: true\n",
        encoding="utf-8",
    )
    ns_on = parse_yaml_only_config(
        parser, [str(cfg_on)], section="preprocess", required_fields=("output_dir",)
    )
    assert ns_on.emis_source_diagnostics is True

    # CLI flags must be rejected by strict YAML-only parser
    with pytest.raises(SystemExit):
        parse_yaml_only_config(
            parser,
            [str(cfg_default), "--emis-source-diagnostics"],
            section="preprocess",
            required_fields=("output_dir",),
        )


def test_ltng_rc_ocean_mask_float32_threshold_matches_fortran() -> None:
    """Regression: NetCDF float32(0.2) OCNMASK must take linear branch as in Fortran REAL(4)."""
    # LTNG_AllParms stores open-ocean OCNMASK as float32(0.2) = 0.20000000298023224 in float64.
    om_ocean = np.array([np.float32(0.2)], dtype=np.float64)
    om_land = np.array([np.float32(0.25)], dtype=np.float64)
    rc = np.array([0.8], dtype=np.float64)
    iccg = np.array([3.0], dtype=np.float64)
    slope = np.array([0.05], dtype=np.float64)
    intercept = np.array([0.001], dtype=np.float64)
    slope_lg = np.array([1.2], dtype=np.float64)
    intercept_lg = np.array([-2.0], dtype=np.float64)  # exp(-2) ~ 0.135 < rc=0.8

    col_ocean = float(
        compute_ltng_column_no_from_rc(
            rc, om_ocean, iccg, slope, intercept, slope_lg, intercept_lg, cell_area_km2=144.0
        )[0]
    )
    expected_lin = (0.05 * 0.8 + 0.001) * 144.0 * float(om_ocean[0]) * (350.0 + 350.0 * 3.0) / 3600.0
    np.testing.assert_allclose(col_ocean, expected_lin, rtol=1.0e-12)

    col_land = float(
        compute_ltng_column_no_from_rc(
            rc, om_land, iccg, slope, intercept, slope_lg, intercept_lg, cell_area_km2=144.0
        )[0]
    )
    expected_log = (
        np.exp(1.2 * np.log(0.8) - 2.0)
        * 144.0
        * float(om_land[0])
        * (350.0 + 350.0 * 3.0)
        / 3600.0
    )
    np.testing.assert_allclose(col_land, expected_log, rtol=1.0e-12)


def test_resolve_cmaq_restart_dir_discovers_cctm_bsoilout(tmp_path: Path) -> None:
    """Regression: EPA CMAQ names soil-NO restart files ``CCTM_BSOILOUT_*.nc``."""
    from datetime import datetime

    mod = _load_preprocess_script()
    cgrid = tmp_path / "CCTM_CGRID_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220701.nc"
    bsoil = tmp_path / "CCTM_BSOILOUT_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220701.nc"
    cgrid.write_bytes(b"")
    bsoil.write_bytes(b"")

    res = mod._resolve_cmaq_restart_dir(
        tmp_path,
        start_date=datetime(2022, 7, 2),
        enable_abflux=False,
        enable_soil_no=True,
    )
    assert res["cgrid"] == cgrid
    assert res["beis_soilinp"] == bsoil


def test_ltng_harness_strike_and_rc_parity(tmp_path: Path) -> None:
    """Verify ``ltng.py`` against untouched CMAQ v6.0 ``LTNG_DEFN.F`` via ``tools/emis_harness``."""
    import subprocess
    from cmaq_jax.ltng import compute_ltng_no, select_seasonal_iccg

    if not _LTNG_HARNESS_BIN.is_file():
        pytest.skip(f"Fortran harness not built: {_LTNG_HARNESS_BIN}")

    ny, nx, nz = 2, 3, 5
    vglvls = np.array([1.0, 0.96, 0.85, 0.65, 0.30, 0.0], dtype=np.float64)
    vgtop = 5000.0
    xcell = ycell = 12000.0
    ocn = np.array([[1.0, 0.5, 0.2], [1.0, 0.25, 0.2]], dtype=np.float32).astype(np.float64)
    iccg_sum = np.full((ny, nx), 3.1, dtype=np.float32).astype(np.float64)
    iccg_win = np.full((ny, nx), 2.2, dtype=np.float32).astype(np.float64)
    slp = np.full((ny, nx), 0.06, dtype=np.float32).astype(np.float64)
    icp = np.full((ny, nx), 0.001, dtype=np.float32).astype(np.float64)
    slp_lg = np.full((ny, nx), 1.15, dtype=np.float32).astype(np.float64)
    icp_lg = np.full((ny, nx), -2.0, dtype=np.float32).astype(np.float64)
    prsfc = np.full((ny, nx), 100800.0, dtype=np.float32).astype(np.float64)
    lnt = np.array([[2.0, 0.5, 1.2], [0.0, 3.4, 0.8]], dtype=np.float32).astype(np.float64)
    rc = np.array([[1.2, 0.4, 0.9], [0.0, 0.8, 1.5]], dtype=np.float32).astype(np.float64)

    for use_data in (True, False):
        in_bin = tmp_path / f"ltng_in_{int(use_data)}.bin"
        out_bin = tmp_path / f"ltng_out_{int(use_data)}.bin"
        with open(in_bin, "wb") as f:
            np.array([nx, ny, nz, 1, int(use_data), 1], dtype=np.int32).tofile(f)
            np.array([2022182, 0], dtype=np.int32).tofile(f)
            np.array([xcell, ycell], dtype=np.float64).tofile(f)
            np.array([vgtop, 350.0, 350.0], dtype=np.float32).tofile(f)
            np.asarray(vglvls, dtype=np.float32).tofile(f)
            for arr in (ocn, iccg_sum, iccg_win, slp, icp, slp_lg, icp_lg):
                np.ascontiguousarray(arr, dtype=np.float32).tofile(f)
            np.array([2022182, 180000], dtype=np.int32).tofile(f)
            np.ascontiguousarray(prsfc, dtype=np.float32).tofile(f)
            np.ascontiguousarray(lnt, dtype=np.float32).tofile(f)
            np.ascontiguousarray(rc, dtype=np.float32).tofile(f)

        subprocess.run([str(_LTNG_HARNESS_BIN), str(in_bin), str(out_bin)], check=True)
        f_3d = np.fromfile(out_bin, dtype=np.float32).reshape(nz, ny, nx).astype(np.float64)
        iccg = select_seasonal_iccg(iccg_sum, iccg_win, 2022182)
        j_3d = np.asarray(
            compute_ltng_no(
                lnt if use_data else None,
                ocn,
                iccg,
                prsfc,
                vglvls,
                vgtop=vgtop,
                cell_area_km2=xcell * ycell * 1e-6,
                use_ltng_data=use_data,
                rc=rc,
                slope=slp,
                intercept=icp,
                slope_lg=slp_lg,
                intercept_lg=icp_lg,
            ),
            dtype=np.float64,
        )
        np.testing.assert_allclose(j_3d.sum(axis=0), f_3d.sum(axis=0), rtol=1.0e-5, atol=1.0e-8)
        # Layers above surface match within 1e-5 rel; layer 0 has REAL(4) cancellation in
        # BOTTOM_FRAC - TOP_FRAC near 1.0 (verified bit-exact when evaluated in float32).
        np.testing.assert_allclose(j_3d[1:], f_3d[1:], rtol=1.0e-5, atol=1.0e-6)
        np.testing.assert_allclose(j_3d[0], f_3d[0], rtol=2.0e-4, atol=1.0e-5)


def test_hrno_harness_parity_with_rain_pulsing(tmp_path: Path) -> None:
    """Verify ``beis4.hrno_step`` against untouched CMAQ v6.0 ``hrno.F`` via ``tools/emis_harness``."""
    import subprocess
    from cmaq_jax.beis4 import MXRHRS, hrno_step, init_soil_no_state

    if not _HRNO_HARNESS_BIN.is_file():
        pytest.skip(f"Fortran harness not built: {_HRNO_HARNESS_BIN}")

    # Test Day-2 restart (new_start=False with 24h dry rainfall history) so rain pulsing is active
    # in both Fortran hrno.F and JAX beis4.hrno_step across all 3 pulse classes + saturated/water cells.
    ny, nx, n_steps = 2, 3, 6
    grow = np.array([[1200.0, 800.0, 0.0], [1500.0, 400.0, 900.0]], dtype=np.float32).astype(np.float64)
    ngrow = np.array([[200.0, 150.0, 0.0], [300.0, 100.0, 250.0]], dtype=np.float32).astype(np.float64)
    nonag = np.array([[500.0, 600.0, 0.0], [450.0, 700.0, 350.0]], dtype=np.float32).astype(np.float64)
    sltyp = np.array([[6, 3, 14], [1, 11, 6]], dtype=np.int32)
    wsat = np.array([[0.451, 0.435, 0.451], [0.395, 0.482, 0.451]], dtype=np.float32).astype(np.float64)
    temp2 = np.array([[302.0, 295.0, 298.0], [308.0, 286.0, 299.0]], dtype=np.float32).astype(np.float64)
    soit1 = np.array([[300.0, 294.0, 297.0], [306.0, 285.0, 298.0]], dtype=np.float32).astype(np.float64)
    soim1 = np.array([[0.22, 0.44, 0.25], [0.10, 0.30, 0.24]], dtype=np.float32).astype(np.float64)

    in_bin = tmp_path / "hrno_in.bin"
    out_bin = tmp_path / "hrno_out.bin"
    with open(in_bin, "wb") as f:
        np.array([nx, ny, n_steps, 0, 1], dtype=np.int32).tofile(f)
        np.array([2022183, 0, n_steps * 10000, 10000, 10000], dtype=np.int32).tofile(f)
        for arr in (grow, ngrow, nonag):
            np.ascontiguousarray(arr, dtype=np.float32).tofile(f)
        np.zeros((ny, nx), dtype=np.int32).tofile(f)
        np.zeros((ny, nx), dtype=np.int32).tofile(f)
        np.zeros((ny, nx), dtype=np.int32).tofile(f)
        np.zeros((MXRHRS, ny, nx), dtype=np.float32).tofile(f)
        for s in range(n_steps):
            jdate = 2022183
            jtime = s * 10000
            # Trigger rain pulse classes 1, 2 (saturated->suppressed), 3 on hour 1
            rn = np.zeros((ny, nx), dtype=np.float32)
            rc = np.zeros((ny, nx), dtype=np.float32)
            if s == 1:
                rn[0, 0] = 0.30  # class 1
                rc[0, 1] = 0.80  # saturated (soim1=0.44 >= 0.95*wsat) -> ptype=0
                rn[1, 0] = 2.10  # class 3
                rc[1, 1] = 0.75  # class 2
            np.array([jdate, jtime], dtype=np.int32).tofile(f)
            np.ascontiguousarray(temp2, dtype=np.float32).tofile(f)
            np.ascontiguousarray(soit1, dtype=np.float32).tofile(f)
            np.ascontiguousarray(soim1, dtype=np.float32).tofile(f)
            np.ascontiguousarray(wsat, dtype=np.float32).tofile(f)
            np.ascontiguousarray(sltyp, dtype=np.int32).tofile(f)
            rn.tofile(f)
            rc.tofile(f)

    subprocess.run([str(_HRNO_HARNESS_BIN), str(in_bin), str(out_bin)], check=True)
    raw = np.fromfile(out_bin, dtype=np.float32)
    f_nopol = raw[: n_steps * ny * nx].reshape(n_steps, ny, nx).astype(np.float64)
    tail_i32 = raw[n_steps * ny * nx : n_steps * ny * nx + 3 * ny * nx].view(np.int32)
    f_ptype = tail_i32[: ny * nx].reshape(ny, nx)

    state = init_soil_no_state((ny, nx), new_start=False, start_hour=0)
    j_nopol = np.zeros((n_steps, ny, nx), dtype=np.float64)
    for s in range(n_steps):
        jdate = 2022183
        jtime = s * 10000
        rain = np.zeros((ny, nx), dtype=np.float64)
        if s == 1:
            rain[0, 0] = float(np.float32(0.30))
            rain[0, 1] = float(np.float32(0.80))
            rain[1, 0] = float(np.float32(2.10))
            rain[1, 1] = float(np.float32(0.75))
        out, state = hrno_step(
            state,
            growagno=grow,
            ngrowagno=ngrow,
            nonagno=nonag,
            temp2=temp2,
            rain_hr_cm=rain,
            jdate=jdate,
            jtime=jtime,
            soit1=soit1,
            soim1=soim1,
            wsat=wsat,
            sltyp=sltyp.astype(np.float64),
            px_lsm=True,
            use_soilt=True,
        )
        j_nopol[s] = np.asarray(out, dtype=np.float64)

    # Verify all 3 pulse classes triggered + saturated cell suppressed
    np.testing.assert_array_equal(f_ptype, np.array([[1, 0, 0], [3, 2, 0]], dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(state.ptype), f_ptype)
    np.testing.assert_allclose(j_nopol, f_nopol, rtol=1.0e-5, atol=1.0e-6)

