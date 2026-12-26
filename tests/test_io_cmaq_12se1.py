"""End-to-end Step 4D tests for raw 12SE1 CMAQ CPU preprocessing + 3D coupled execution.

Verifies:
  1. Multi-day IOAPI NetCDF stitching with overlapping midnight ``TFLAG`` deduplication
     and timestamp-matched ``BCON`` lookup across 2 days.
  2. Complete ``ICON`` & ``BCON`` packing/unpacking for gas, ``NR`` (``NH3``, ``SV*``),
     and modal ``AERO7`` (mass, ``NUM*``, ``SRF*``).
  3. CMAQ ``DESID`` scaling rules (``CMAQ_Chem_Control_cb6r5_ae7_aq.nml``) + ``AERO_EMIS.F``
     modal splitting:
     - Gas aliases (``BENZ -> BENZENE``, ``CH4 -> ECH4``, ``NH3 -> NR``)
     - SVPOA/pcSOA scaling from ``POC``/``PNCOM`` + fire-stream ``GR_RES_FIRES`` ``PCVOC=0`` override
     - Fine PM ``(0.1 I / 0.9 J)`` + accumulation lumping for Aitken-absent species (``PFE -> AFEJ``)
     - Coarse PM (``PMC -> ACORS/ASO4K/ANO3K/ACLK/AH2OK``) + ``FACNUM``/``FACSRF`` moment rates
  4. Integrated ``M3Dry``, ``AERO_DEPV``, ``BEIS4`` (excluding soil NO), and inline photolysis
     preprocessing, followed by executing the loaded bundle end-to-end through ``run_3d_hour``
     (gas + ``AERO7`` + inline photolysis) -> ``compute_aelmo`` -> ``save_aconc_and_aelmo_npz``.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np

from cmaq_jax.aelmo import compute_aelmo, save_aconc_and_aelmo_npz
from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import run_3d_hour
from cmaq_jax.io_cmaq import (
    DesidRule,
    HourlyBundleLoader,
    _MultiFileIOAPI,
    apply_desid_and_aero_emis,
    parse_desid_rules,
    parse_emis_units,
    parse_species_mw_nml,
    preprocess_cmaq_netcdf_case,
)
from cmaq_jax.m3dry import DEFAULT_GC_NML_PATH, DEFAULT_NR_NML_PATH
from cmaq_jax.phot_data import load_csqy_data, load_optics_data
from cmaq_jax.solvers.ros3 import ROS3Config
import pytest

jax.config.update("jax_enable_x64", True)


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


def _build_synthetic_12se1_case(tmp_path: Path, model: CB6r5Model) -> dict[str, object]:
    """Create a realistic 2-day (3-hour with overlapping 00:00) mini-12SE1 raw NetCDF suite."""
    nz, ny, nx = 3, 2, 3
    perim = 2 * nx + 2 * ny + 4
    x3face = np.array([1.0, 0.96, 0.88, 0.75], dtype=np.float32)
    dx = 12000.0

    # Day 1 ends with 240000 (= Day 2 000000); Day 2 starts with 000000.
    # After 240000 canonicalization + deduplication -> 4 unique timestamps:
    #   (2022182, 160000), (2022182, 170000), (2022183, 000000), (2022183, 010000)
    day1_ts = [(2022182, 160000), (2022182, 170000), (2022182, 240000)]
    day2_ts = [(2022183, 0), (2022183, 10000)]
    # 3-hourly BCON spanning [15:00 .. Day2 03:00] to test INTERP3 linear interpolation!
    bcon_ts = [
        (2022182, 150000),
        (2022182, 180000),
        (2022182, 210000),
        (2022183, 0),
        (2022183, 30000),
    ]
    emis_ts = [(2022182, 160000), (2022182, 170000), (2022183, 0), (2022183, 10000)]

    # 1) GRIDCRO2D (NO LUFRAC inside — real MCIP v5.3.3 puts LUFRAC in LUFRAC_CRO.nc!)
    gcro_p = tmp_path / "GRIDCRO2D.nc"
    with _create_ioapi_nc(
        gcro_p,
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny, "COL": nx},
        attrs={"XCELL": dx, "YCELL": dx},
    ) as ds:
        for name, vals in [
            ("LAT", np.full((1, 1, ny, nx), 34.0, dtype=np.float32)),
            ("LON", np.full((1, 1, ny, nx), -84.0, dtype=np.float32)),
            ("PURB", np.full((1, 1, ny, nx), 15.0, dtype=np.float32)),
            ("HT", np.full((1, 1, ny, nx), 250.0, dtype=np.float32)),
            ("LWMASK", np.array([[[[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]]], dtype=np.float32)),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = vals

    # Separate MCIP v5.3.3 LUFRAC_CRO.nc with 4D LUFRAC(TSTEP, LAY=40, ROW, COL):
    # - row 0, col 0..1 & row 1, col 0: forest+grass land
    # - row 1, col 1: inland lake (NLCD_11 cat 21 -> index 20 = 0.8 water, 0.2 forest; OPEN=SURF=0)
    # - col 2: open ocean (MODIS water cat 17 -> index 16 = 1.0)
    lufrac_p = tmp_path / "LUFRAC_CRO.nc"
    with _create_ioapi_nc(
        lufrac_p,
        timestamps=[(2022182, 0)],
        dims={"LAY": 40, "ROW": ny, "COL": nx},
    ) as ds:
        lu = np.zeros((1, 40, ny, nx), dtype=np.float32)
        lu[0, 28, 0, :2] = 0.7; lu[0, 32, 0, :2] = 0.3
        lu[0, 28, 1, 0] = 0.7; lu[0, 32, 1, 0] = 0.3
        lu[0, 20, 1, 1] = 0.8; lu[0, 28, 1, 1] = 0.2  # inland lake (80% water)
        lu[0, 16, :, 2] = 1.0  # ocean (100% water)
        v = ds.createVariable("LUFRAC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = lu

    gdot_p = tmp_path / "GRIDDOT2D.nc"
    with _create_ioapi_nc(
        gdot_p,
        timestamps=[(2022182, 0)],
        dims={"LAY": 1, "ROW": ny + 1, "COL": nx + 1},
    ) as ds:
        v = ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = np.ones((1, 1, ny + 1, nx + 1), dtype=np.float32)

    ocn_p = tmp_path / "OCEAN.nc"
    with _create_ioapi_nc(
        ocn_p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        vo = ds.createVariable("OPEN", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        vs = ds.createVariable("SURF", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        o_arr = np.zeros((1, 1, ny, nx), dtype=np.float32)
        o_arr[:, :, :, 2] = 1.0
        vo[:] = o_arr
        vs[:] = np.zeros_like(o_arr)

    # 2) Multi-day METCRO3D, METDOT3D, METCRO2D
    m3d_paths, mdot_paths, m2d_paths = [], [], []
    for day_i, ts_list in enumerate((day1_ts, day2_ts), start=1):
        nt = len(ts_list)
        p3 = tmp_path / f"METCRO3D_d{day_i}.nc"
        with _create_ioapi_nc(
            p3,
            timestamps=ts_list,
            dims={"LAY": nz, "ROW": ny, "COL": nx},
            attrs={"VGLVLS": x3face},
        ) as ds:
            zf_1d = np.array([40.0, 220.0, 800.0], dtype=np.float32)
            zh_1d = np.array([20.0, 130.0, 510.0], dtype=np.float32)
            ta_1d = np.array([300.0, 297.0, 292.0], dtype=np.float32) + 0.5 * day_i
            p_1d = np.array([100800.0, 98500.0, 92000.0], dtype=np.float32)
            d_1d = p_1d / (287.075 * ta_1d)
            for name, arr1d in [
                ("ZF", zf_1d),
                ("ZH", zh_1d),
                ("TA", ta_1d),
                ("PRES", p_1d),
                ("DENS", d_1d),
            ]:
                v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = np.broadcast_to(arr1d[None, :, None, None], (nt, nz, ny, nx))
            v_rj = ds.createVariable("DENSA_J", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v_rj[:] = np.full((nt, nz, ny, nx), 8500.0, dtype=np.float32)
            v_qv = ds.createVariable("QV", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v_qv[:] = np.full((nt, nz, ny, nx), 0.013, dtype=np.float32)
            v_qc = ds.createVariable("QC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v_qc[:] = np.full((nt, nz, ny, nx), 1.0e-5, dtype=np.float32)
            v_qi = ds.createVariable("QI", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v_qi[:] = np.zeros((nt, nz, ny, nx), dtype=np.float32)
            v_cf = ds.createVariable("CFRAC_3D", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v_cf[:] = np.full((nt, nz, ny, nx), 0.1, dtype=np.float32)
        m3d_paths.append(p3)

        pd = tmp_path / f"METDOT3D_d{day_i}.nc"
        with _create_ioapi_nc(
            pd, timestamps=ts_list, dims={"LAY": nz, "ROW": ny + 1, "COL": nx + 1}
        ) as ds:
            vu = ds.createVariable("UWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            vv = ds.createVariable("VWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            vu[:] = np.full((nt, nz, ny + 1, nx + 1), 2.5, dtype=np.float32)
            vv[:] = np.full((nt, nz, ny + 1, nx + 1), -1.0, dtype=np.float32)
        mdot_paths.append(pd)

        p2 = tmp_path / f"METCRO2D_d{day_i}.nc"
        with _create_ioapi_nc(
            p2, timestamps=ts_list, dims={"LAY": 1, "ROW": ny, "COL": nx}
        ) as ds:
            rgrnd_ts = np.array([780.0 if jt >= 150000 else 0.0 for _, jt in ts_list], dtype=np.float32)
            fields_2d = {
                "PBL": np.full((nt, 1, ny, nx), 900.0, dtype=np.float32),
                "USTAR": np.full((nt, 1, ny, nx), 0.42, dtype=np.float32),
                "HFX": np.full((nt, 1, ny, nx), 180.0, dtype=np.float32),
                "LH": np.full((nt, 1, ny, nx), 220.0, dtype=np.float32),
                "TEMP2": np.full((nt, 1, ny, nx), 300.5 + 0.5 * day_i, dtype=np.float32),
                "TEMPG": np.full((nt, 1, ny, nx), 303.0 + 0.5 * day_i, dtype=np.float32),
                "Q2": np.full((nt, 1, ny, nx), 0.0135, dtype=np.float32),
                "PRSFC": np.full((nt, 1, ny, nx), 101000.0, dtype=np.float32),
                "RADYNI": np.full((nt, 1, ny, nx), 1.0 / 35.0, dtype=np.float32),
                "RSTOMI": np.full((nt, 1, ny, nx), 1.0 / 120.0, dtype=np.float32),
                "LAI": np.full((nt, 1, ny, nx), 3.8, dtype=np.float32),
                "VEG": np.array([[[[0.85, 0.85, 0.0], [0.85, 0.20, 0.0]]]] * nt, dtype=np.float32),
                # Real MCIP v5.3.3 roughness variable name is ZRUF (not Z0!)
                "ZRUF": np.full((nt, 1, ny, nx), 0.85, dtype=np.float32),
                "SOIM1": np.full((nt, 1, ny, nx), 0.22, dtype=np.float32),
                "SLTYP": np.full((nt, 1, ny, nx), 4.0, dtype=np.float32),
                "SOIT2": np.full((nt, 1, ny, nx), 295.0, dtype=np.float32),
                "WR": np.full((nt, 1, ny, nx), 0.0, dtype=np.float32),
                # Include slight negative SNOCOV (-0.01) to test clamping to [0, 1] in PhotMet3D
                "SNOCOV": np.full((nt, 1, ny, nx), -0.01, dtype=np.float32),
                # 25% sea ice on water cells to test phot.F OWATER/SEAICE scaling
                "SEAICE": np.array([[[[0.0, 0.0, 0.25], [0.0, 0.25, 0.25]]]] * nt, dtype=np.float32),
                "WSPD10": np.full((nt, 1, ny, nx), 4.5, dtype=np.float32),
                "RGRND": np.broadcast_to(rgrnd_ts[:, None, None, None], (nt, 1, ny, nx)),
            }
            for k, arr in fields_2d.items():
                v = ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = arr
        m2d_paths.append(p2)

    # 3) ICON (gas + NR + AERO7)
    icon_p = tmp_path / "ICON.nc"
    with _create_ioapi_nc(
        icon_p, timestamps=[(2022182, 160000)], dims={"LAY": nz, "ROW": ny, "COL": nx}
    ) as ds:
        for spc, val in [
            ("O3", 0.045), ("NO", 0.002), ("NO2", 0.008), ("SO2", 0.001),
            ("CO", 0.15), ("ISOP", 0.0015), ("FORM", 0.003), ("HNO3", 0.001),
            ("H2O2", 0.001), ("NH3", 0.0025), ("SVISO1", 1.0e-5),
            ("ASO4I", 0.3), ("ASO4J", 3.0), ("ANO3J", 1.0), ("ANH4J", 1.3),
            ("APOCJ", 2.0), ("AECJ", 0.4), ("ASOIL", 5.0), ("ACORS", 3.0),
            ("AH2OJ", 1.5), ("NUMATKN", 3.0e9), ("NUMACC", 1.2e9), ("NUMCOR", 5.0e5),
            ("SRFATKN", 2.5e-5), ("SRFACC", 1.2e-4), ("SRFCOR", 1.8e-5),
        ]:
            v = ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = np.full((1, nz, ny, nx), val, dtype=np.float32)

    # 4) 3-hourly BCON (5 frames at 15:00, 18:00, 21:00, 00:00, 03:00; gas + NR + AERO7)
    bcon_p = tmp_path / "BCON.nc"
    with _create_ioapi_nc(
        bcon_p, timestamps=bcon_ts, dims={"LAY": nz, "PERIM": perim}
    ) as ds:
        for spc, base in [
            ("O3", 0.040), ("NO2", 0.003), ("NH3", 0.0012),
            ("ASO4J", 2.2), ("ASOIL", 4.0), ("NUMACC", 9.0e8), ("SRFACC", 8.0e-5),
        ]:
            v = ds.createVariable(spc, "f4", ("TSTEP", "LAY", "PERIM"))
            # Frame k = 0..4 has value base * (1 + 0.3 * k):
            # -> at 16:00 (1/3 between k=0 and k=1): base * 1.1
            # -> at 00:00 (exact k=3):               base * 1.9
            vals = np.stack(
                [np.full((nz, perim), base * (1.0 + 0.3 * k), dtype=np.float32) for k in range(5)],
                axis=0,
            )
            v[:] = vals

    # 5) BEIS_NORM_EMIS
    beis_p = tmp_path / "BEIS_NORM_EMIS.nc"
    with _create_ioapi_nc(
        beis_p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        for btype, s_val in [("ISOP", 1500.0), ("APIN", 400.0), ("BPIN", 250.0), ("METH", 300.0)]:
            vs = ds.createVariable(f"AVG_{btype}S", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            vw = ds.createVariable(f"AVG_{btype}W", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            vs[:] = np.array([[[[s_val, s_val, 0.0], [s_val, s_val, 0.0]]]], dtype=np.float32)
            vw[:] = 0.2 * vs[:]

    # 6) Two emission streams using SMOKE real unit strings ("grams/s", "g s-1", "moles/s")!
    anthro_p = tmp_path / "EMIS_anthro.nc"
    with _create_ioapi_nc(
        anthro_p, timestamps=emis_ts, dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        for name, val, units in [
            ("NO", 5.0, "moles/s"),
            ("NO2", 0.8, "moles/s"),
            ("SO2", 2.0, "moles/s"),
            ("NH3", 3.0, "moles/s"),
            ("BENZ", 0.4, "moles/s"),
            ("CH4", 1.2, "moles/s"),
            ("PSO4", 10.0, "grams/s"),
            ("PFE", 2.0, "g s-1"),
            ("POC", 12.0, "grams/s"),  # SMOKE unit string (C1 bug test!)
            ("PMC", 25.0, "g/sec"),
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = units
            v[:] = np.full((len(emis_ts), 1, ny, nx), val, dtype=np.float32)

    fire_p = tmp_path / "EMIS_fires.nc"
    with _create_ioapi_nc(
        fire_p, timestamps=emis_ts, dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        for name, val, units in [
            ("CO", 40.0, "moles/s"),
            ("POC", 100.0, "grams/s"),  # Large fire POC: contributes to SVPOA/ALVPO1 but ZERO PCVOC!
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = units
            v[:] = np.full((len(emis_ts), 1, ny, nx), val, dtype=np.float32)

    return dict(
        gridcro2d_path=gcro_p,
        griddot2d_path=gdot_p,
        lufrac_cro_path=lufrac_p,
        metcro3d_path=m3d_paths,
        metdot3d_path=mdot_paths,
        metcro2d_path=m2d_paths,
        icon_path=icon_p,
        bcon_path=bcon_p,
        ocean_path=ocn_p,
        beis_norm_emis_path=beis_p,
        emis_paths=[("GR_EMIS", anthro_p), ("GR_RES_FIRES", fire_p)],
    )


def test_raw_12se1_preprocessing_and_coupled_3d_run(tmp_path: Path) -> None:
    """Full raw-input preprocessing -> bundle load -> coupled 3D hour + AELMO/DRYDEP output."""
    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    aero_table = aero_map.aero_table
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()

    case = _build_synthetic_12se1_case(tmp_path, model)
    bundle_dir = tmp_path / "bundle_12se1"

    preprocess_cmaq_netcdf_case(
        bundle_dir,
        gridcro2d_path=case["gridcro2d_path"],
        griddot2d_path=case["griddot2d_path"],
        metcro3d_path=case["metcro3d_path"],
        metdot3d_path=case["metdot3d_path"],
        metcro2d_path=case["metcro2d_path"],
        icon_path=case["icon_path"],
        bcon_path=case["bcon_path"],
        ocean_path=case["ocean_path"],
        lufrac_cro_path=case["lufrac_cro_path"],
        emis_paths=case["emis_paths"],
        mech_species=model.mech.species,
        aero_table=aero_table,
        nr_names=aero_map.nr_names,
        enable_inline_phot=True,
        enable_m3dry=True,
        enable_aero_depv=True,
        enable_beis4=True,
        beis4_per_step=False,  # hourly path: biogenic and HCHO bidi emissions are written to `emis`
        stage_gas_per_step=False,
        beis_norm_emis_path=case["beis_norm_emis_path"],
        enable_desid=True,
    )

    loader = HourlyBundleLoader(bundle_dir, n_spc=len(model.mech.species), prefetch=False)
    # 2 days with overlapping 00:00 deduplicated -> exactly 4 unique hourly bundles
    assert len(loader) == 4

    # Verify ICON loaded gas + NR + AERO7 cleanly
    st0 = loader.init_state
    assert st0.aero is not None
    assert st0.nr_conc is not None
    assert st0.aero_ddep is not None
    assert st0.nr_ddep is not None
    nr_idx = {s: i for i, s in enumerate(aero_map.nr_names)}
    np.testing.assert_allclose(np.asarray(st0.nr_conc[..., nr_idx["NH3"]]), 0.0025, rtol=1e-5)

    # Inspect Hour 0 (daytime 16:00 UTC) and Hour 2 (nighttime 00:00 UTC on Day 2)
    met0 = loader.load_hour(0)
    met2 = loader.load_hour(2)

    # Inline photolysis omitted on-disk rj and populated PhotMet3D with exact phot.F water/seaice/snow
    assert met0.rj is None
    assert met0.phot_met is not None
    assert float(jnp.mean(met0.phot_met.lwc)) > 0.0
    # Inland lake (row 1, col 1: water_frac=0.8 from LUFRAC_CRO, seaice=0.25) -> owater=0.6, seaice=0.2
    np.testing.assert_allclose(float(met0.phot_met.owater_frac[1, 1]), 0.60, rtol=1e-5)
    np.testing.assert_allclose(float(met0.phot_met.seaice_frac[1, 1]), 0.20, rtol=1e-5)
    # Ocean cell (row 0, col 2: water_frac=1.0, seaice=0.25) -> owater=0.75, seaice=0.25
    np.testing.assert_allclose(float(met0.phot_met.owater_frac[0, 2]), 0.75, rtol=1e-5)
    np.testing.assert_allclose(float(met0.phot_met.seaice_frac[0, 2]), 0.25, rtol=1e-5)
    # Negative SNOCOV (-0.01) clamped cleanly to 0.0
    np.testing.assert_allclose(np.asarray(met0.phot_met.snow_frac), 0.0, atol=1e-7)

    # Verify 3-hourly INTERP3-interpolated BCON:
    # Hour 0 = 16:00 (1/3 between 15:00 [1.0x] and 18:00 [1.3x] -> 1.1x base)
    # Hour 2 = 00:00 (exact frame k=3 -> 1.9x base, deduplicated from 240000!)
    gas_idx = {s: i for i, s in enumerate(model.mech.species)}
    assert met0.bcon is not None and met2.bcon is not None
    assert met0.nr_bcon is not None and met0.aero_bcon is not None
    np.testing.assert_allclose(np.asarray(met0.bcon.west[..., gas_idx["O3"]]), 0.044, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(met2.bcon.west[..., gas_idx["O3"]]), 0.076, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(met0.nr_bcon.west[..., nr_idx["NH3"]]), 0.0012 * 1.1, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(met0.aero_bcon.west.mass[..., aero_table.aso4_idx, 1]), 2.2 * 1.1, rtol=1e-5
    )

    # Verify DESID gas aliases (BENZ->BENZENE, CH4->ECH4, NH3->NR) + SMOKE "grams/s" SVPOA/PCVOC
    emis0 = np.asarray(met0.emis)
    assert np.all(emis0[..., gas_idx["BENZENE"]] > 0.0)
    assert np.all(emis0[..., gas_idx["ECH4"]] > 0.0)
    assert met0.nr_emis is not None and np.all(np.asarray(met0.nr_emis)[..., nr_idx["NH3"]] > 0.0)

    # Check ABSOLUTE ratio PCVOC / NO (verifying 1 / MW(PCVOC=170) was ACTUALLY applied on "grams/s"!)
    # NO = 5.0 mol/s; PCVOC = 12.0 g/s * 6.579 / 170.0 mol/s (fire POC zeroed by GR_RES_FIRES override)
    expected_pcvoc_to_no = (12.0 * 6.579 / 170.0) / 5.0
    actual_pcvoc_to_no = float(emis0[0, 0, gas_idx["PCVOC"]] / emis0[0, 0, gas_idx["NO"]])
    np.testing.assert_allclose(actual_pcvoc_to_no, expected_pcvoc_to_no, rtol=1e-5)
    # VSVPO1 comes from BOTH anthro (12 g/s) + fire (100 g/s) = 112 g/s * 0.045 / MW(VSVPO1=230)
    expected_ratio = (12.0 * 6.579 / 170.0) / (112.0 * 0.045 / 230.0)
    actual_ratio = float(
        emis0[0, 0, gas_idx["PCVOC"]] / emis0[0, 0, gas_idx["VSVPO1"]]
    )
    np.testing.assert_allclose(actual_ratio, expected_ratio, rtol=1e-5)

    # Verify AERO_EMIS modal splitting:
    # - PSO4 (10 g/s) split 0.1 I / 0.9 J -> ratio J/I == 9.0
    # - PFE (2 g/s) has no Aitken mode -> lumped 100% into J (I == 0, J > 0)
    # - PMC (25 g/s) -> ACORS K (0.99675) + ASO4 K (0.001)
    # - NUM and SRF emission rates strictly positive for all 3 modes
    assert met0.aero_emis is not None
    ae_mass = np.asarray(met0.aero_emis.mass)
    np.testing.assert_allclose(
        ae_mass[0, 0, aero_table.aso4_idx, 1] / ae_mass[0, 0, aero_table.aso4_idx, 0],
        9.0,
        rtol=1e-5,
    )
    assert ae_mass[0, 0, aero_table.afe_idx, 0] == 0.0
    assert ae_mass[0, 0, aero_table.afe_idx, 1] > 0.0
    assert ae_mass[0, 0, aero_table.acors_idx, 2] > 0.0
    assert np.all(np.asarray(met0.aero_emis.num) > 0.0)
    assert np.all(np.asarray(met0.aero_emis.srf) > 0.0)

    # Verify BEIS4 added daytime ISOP on land cols (0..1) and zero on ocean col (2) & night (met2)
    assert emis0[0, 0, gas_idx["ISOP"]] > 0.0
    assert emis0[0, 2, gas_idx["ISOP"]] == 0.0
    assert np.asarray(met2.emis)[0, 0, gas_idx["ISOP"]] == 0.0

    # Verify M3Dry & AERO_DEPV populated non-zero positive deposition velocities
    assert np.all(np.asarray(met0.vd)[..., gas_idx["O3"]] > 0.0)
    assert met0.nr_vd is not None and np.all(np.asarray(met0.nr_vd)[..., nr_idx["NH3"]] > 0.0)
    assert met0.aero_vd is not None
    assert np.all(np.asarray(met0.aero_vd.num) > 0.0)
    assert np.all(np.asarray(met0.aero_vd.srf) > 0.0)

    # Run 1 coupled hour (2 sub-steps of 300 s for fast CPU test) end-to-end through run_3d_hour!
    met1 = loader.load_hour(1)
    hr_out = run_3d_hour(
        model.rtab,
        model.ktab,
        st0,
        met0,
        loader.grid,
        met_end=met1,
        n_steps=2,
        dt_sec=300.0,
        ros3_config=ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=128),
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        aero_map=aero_map,
        phot_table=phot_table,
        optics_table=optics_table,
        o3_idx=gas_idx["O3"],
        no2_idx=gas_idx["NO2"],
        enable_inline_phot=True,
    )
    assert np.all(np.isfinite(np.asarray(hr_out.state_end.conc)))
    assert np.all(np.isfinite(np.asarray(hr_out.aconc)))
    assert hr_out.aero_aconc is not None
    assert np.all(np.isfinite(np.asarray(hr_out.aero_aconc.mass)))
    assert float(jnp.sum(hr_out.ddep_hour)) > 0.0
    assert hr_out.nr_ddep_hour is not None and float(jnp.sum(hr_out.nr_ddep_hour)) > 0.0
    assert hr_out.aero_ddep_hour is not None and float(jnp.sum(hr_out.aero_ddep_hour.mass)) > 0.0

    # Compute offline AELMO diagnostics and save ACONC + AELMO + DRYDEP
    aelmo = compute_aelmo(aero_table, hr_out.aero_aconc)
    out_npz = save_aconc_and_aelmo_npz(
        tmp_path / "out_hour_0000.npz",
        gas_aconc=hr_out.aconc,
        aelmo=aelmo,
        ddep=hr_out.ddep_hour,
        nr_ddep=hr_out.nr_ddep_hour,
        aero_ddep=hr_out.aero_ddep_hour,
        gas_species=model.mech.species,
    )
    assert out_npz.exists()
    with np.load(out_npz) as saved:
        assert "aelmo_PM25_TOT" in saved
        assert "nr_ddep" in saved
        assert "aero_ddep_mass" in saved
        assert np.all(np.isfinite(saved["aelmo_PM25_TOT"])) and float(np.mean(saved["aelmo_PM25_TOT"])) > 0.0


def test_parse_desid_rules_default_cb6r5_nml() -> None:
    """Smoke-check parsing the real CMAQ v6.0 CMAQ_Chem_Control_cb6r5_ae7_aq.nml."""
    rules = parse_desid_rules()
    assert len(rules) >= 90
    # Check key alias and fire-override rules exist
    assert any(r.emis_var == "BENZ" and r.cmaq_spc == "BENZENE" for r in rules)
    assert any(r.emis_var == "CH4" and r.cmaq_spc == "ECH4" for r in rules)
    assert any(r.stream == "GR_RES_FIRES" and r.cmaq_spc == "PCVOC" and r.op == "o" and r.scale == 0.0 for r in rules)


def test_c1_desid_units_and_operator_semantics(tmp_path: Path) -> None:
    """Regression test for C1: SMOKE unit strings, area fluxes, non-zero 'o', and specific-var 'm'."""
    assert parse_emis_units("grams/s") == ("MASS", 1.0, False)
    assert parse_emis_units("g s-1") == ("MASS", 1.0, False)
    assert parse_emis_units("g/sec") == ("MASS", 1.0, False)
    assert parse_emis_units("kg/hr") == ("MASS", 1000.0 / 3600.0, False)
    assert parse_emis_units("moles/hr") == ("MOLE", 1.0 / 3600.0, False)
    assert parse_emis_units("g/m2/s") == ("MASS", 1.0, True)
    basis_mol, conv_mol, is_area_mol = parse_emis_units("molecules/cm2/s")
    assert basis_mol == "MOLE" and is_area_mol is True
    np.testing.assert_allclose(conv_mol, 1.0 / (6.0221367e23 * 1.0e-4), rtol=1e-12)

    # Create a tiny stream with POC [grams/s], PNCOM [kg/hr], NO [moles/s], SO2 [g/m2/s]
    p = tmp_path / "emis_c1.nc"
    ny, nx = 2, 2
    dx = 1000.0
    with _create_ioapi_nc(p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny, "COL": nx}) as ds:
        for name, val, units in [
            ("NO", 10.0, "moles/s"),
            ("POC", 20.0, "grams/s"),
            ("PNCOM", 36.0, "kg/hr"),  # = 10.0 g/s
            ("SO2", 64.0e-6, "g/m2/s"),  # * 1e6 m^2 = 64 g/s -> 1.0 mol/s (MW=64)
        ]:
            v = ds.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = units
            v[:] = np.full((1, 1, ny, nx), val, dtype=np.float32)

    rules = [
        DesidRule("EVERYWHERE", "ALL", "NO", "NO", "GAS", 1.0, "UNIT", "a"),
        # Non-zero 'o' overwrite with emis_var='ALL' must overwrite scale factor (0.5 * 10 = 5), NOT flux=0.5!
        DesidRule("EVERYWHERE", "ALL", "ALL", "NO", "GAS", 0.5, "UNIT", "o"),
        # Two contributors to VSVPO1 (MW=230): POC (20 g/s) and PNCOM (10 g/s)
        DesidRule("EVERYWHERE", "ALL", "POC", "VSVPO1", "GAS", 0.045, "MASS", "a"),
        DesidRule("EVERYWHERE", "ALL", "PNCOM", "VSVPO1", "GAS", 0.045, "MASS", "a"),
        # Multiply ONLY POC->VSVPO1 by 2.0 (leaving PNCOM->VSVPO1 at 1x!)
        DesidRule("EVERYWHERE", "ALL", "POC", "VSVPO1", "GAS", 2.0, "UNIT", "m"),
        # Per-area mass flux SO2 -> gas SO2 (MW=64)
        DesidRule("EVERYWHERE", "ALL", "SO2", "SO2", "GAS", 1.0, "MASS", "a"),
    ]
    mw = parse_species_mw_nml(DEFAULT_GC_NML_PATH)
    mw.update(parse_species_mw_nml(DEFAULT_NR_NML_PATH))
    mech_spcs = ("NO", "SO2", "VSVPO1")

    reader = _MultiFileIOAPI(p)
    try:
        gas, _, _, _, _, _ = apply_desid_and_aero_emis(
            [("GR_EMIS", reader)],
            0,
            (2022182, 0),
            ny=ny,
            nx=nx,
            dx1=dx,
            dx2=dx,
            mech_species=mech_spcs,
            nr_names=(),
            aero_table=None,
            rules=rules,
            species_mw=mw,
        )
    finally:
        reader.close()

    np.testing.assert_allclose(gas[0, :, :, 0], 5.0, rtol=1e-6)  # 0.5 * 10.0 mol/s
    np.testing.assert_allclose(gas[0, :, :, 1], 1.0, rtol=1e-6)  # 64e-6 g/m2/s * 1e6 m^2 / 64 g/mol
    expected_vsvpo1 = (2.0 * 20.0 * 0.045 + 1.0 * 10.0 * 0.045) / mw["VSVPO1"]
    np.testing.assert_allclose(gas[0, :, :, 2], expected_vsvpo1, rtol=1e-6)


def test_c2_c3_c4_zruf_lufrac_cro_and_bcon_out_of_range(tmp_path: Path) -> None:
    """Verify ZRUF changes M3Dry Vd, LUFRAC_CRO changes AERO_DEPV, and out-of-range BCON raises."""
    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    case = _build_synthetic_12se1_case(tmp_path, model)

    # 1) Compare AERO_DEPV with vs without LUFRAC_CRO (proves LUFRAC_CRO is active)
    b_with_lu = tmp_path / "b_with_lu"
    b_no_lu = tmp_path / "b_no_lu"
    common_kw = dict(
        gridcro2d_path=case["gridcro2d_path"],
        griddot2d_path=case["griddot2d_path"],
        metcro3d_path=case["metcro3d_path"],
        metdot3d_path=case["metdot3d_path"],
        metcro2d_path=case["metcro2d_path"],
        icon_path=case["icon_path"],
        ocean_path=case["ocean_path"],
        mech_species=model.mech.species,
        aero_table=aero_map.aero_table,
        nr_names=aero_map.nr_names,
        enable_m3dry=True,
        enable_aero_depv=True,
        n_hours=1,
    )
    preprocess_cmaq_netcdf_case(b_with_lu, lufrac_cro_path=case["lufrac_cro_path"], **common_kw)
    preprocess_cmaq_netcdf_case(b_no_lu, lufrac_cro_path=None, **common_kw)

    m_with = HourlyBundleLoader(b_with_lu, n_spc=model.mech.n_species, prefetch=False).load_hour(0)
    m_no = HourlyBundleLoader(b_no_lu, n_spc=model.mech.n_species, prefetch=False).load_hour(0)
    assert m_with.aero_vd is not None and m_no.aero_vd is not None
    # Forest+grass NLCD40 Aleaf differs substantially from default 3 mm -> distinct coarse Vd on land cell (0, 0)
    assert abs(float(m_with.aero_vd.num[0, 0, 2] - m_no.aero_vd.num[0, 0, 2])) > 1.0e-5

    # 2) Verify changing ZRUF in METCRO2D changes M3Dry Vd (proves ZRUF is read, not fallback 0.1 m)
    m2d_alt = tmp_path / "METCRO2D_zruf_alt.nc"
    with netCDF4.Dataset(case["metcro2d_path"][0], "r") as src, netCDF4.Dataset(m2d_alt, "w") as dst:
        for dname, dim in src.dimensions.items():
            dst.createDimension(dname, len(dim))
        for vname, var in src.variables.items():
            dv = dst.createVariable(vname, var.datatype, var.dimensions)
            dv[:] = var[:] if vname != "ZRUF" else np.full_like(var[:], 0.05)
    b_zruf = tmp_path / "b_zruf"
    kw_zruf = dict(common_kw)
    kw_zruf["metcro2d_path"] = m2d_alt
    preprocess_cmaq_netcdf_case(b_zruf, **kw_zruf)
    m_zruf = HourlyBundleLoader(b_zruf, n_spc=model.mech.n_species, prefetch=False).load_hour(0)
    o3_i = model.mech.species_index["O3"]
    assert abs(float(m_with.vd[0, 0, o3_i] - m_zruf.vd[0, 0, o3_i])) > 1.0e-5

    # 3) Verify out-of-range multi-step BCON raises ValueError instead of silently misaligning
    bad_bcon = tmp_path / "BCON_wrong_day.nc"
    with _create_ioapi_nc(
        bad_bcon,
        timestamps=[(2022180, 0), (2022180, 30000)],
        dims={"LAY": 3, "PERIM": 14},
    ) as ds:
        v = ds.createVariable("O3", "f4", ("TSTEP", "LAY", "PERIM"))
        v[:] = 0.04
    with pytest.raises(ValueError, match="outside file time range"):
        preprocess_cmaq_netcdf_case(tmp_path / "b_bad", bcon_path=bad_bcon, **common_kw)


def test_n1_n2_n3_n4_edge_cases(tmp_path: Path) -> None:
    """Regression tests for N1 (TFLAG=(0,0)), N2 (NLCD40 16:21), N3 (lufrac_cro seq), N4 (mixed units, MSFX2, MOLE basis)."""
    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    case = _build_synthetic_12se1_case(tmp_path, model)

    # N1: Time-independent static BCON with TFLAG = (0, 0) must not crash with datetime(0, 1, 1)
    static_bcon = tmp_path / "BCON_static_zero_tflag.nc"
    with _create_ioapi_nc(
        static_bcon,
        timestamps=[(0, 0)],
        dims={"LAY": 3, "PERIM": 14},
        attrs={"SDATE": 0, "STIME": 0, "TSTEP": 0},
    ) as ds:
        v = ds.createVariable("O3", "f4", ("TSTEP", "LAY", "PERIM"))
        v[:] = 0.042

    # N2 + N3: NLCD40 fill-value water (cat 19, 0-based index 18) passed as a 2-day sequence of LUFRAC_CRO files
    lu_cat19 = tmp_path / "LUFRAC_cat19.nc"
    with _create_ioapi_nc(
        lu_cat19,
        timestamps=[(2022182, 0)],
        dims={"LAY": 40, "ROW": 2, "COL": 3},
    ) as ds:
        lu = np.zeros((1, 40, 2, 3), dtype=np.float32)
        lu[0, 28, :, :2] = 1.0  # forest on cols 0..1
        lu[0, 18, :, 2] = 1.0  # cat 19 (0-based 18) fill-value water on col 2
        v = ds.createVariable("LUFRAC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:] = lu

    b_out = tmp_path / "b_n1_n2_n3"
    preprocess_cmaq_netcdf_case(
        b_out,
        gridcro2d_path=case["gridcro2d_path"],
        griddot2d_path=case["griddot2d_path"],
        metcro3d_path=case["metcro3d_path"],
        metdot3d_path=case["metdot3d_path"],
        metcro2d_path=case["metcro2d_path"],
        icon_path=case["icon_path"],
        bcon_path=static_bcon,
        ocean_path=case["ocean_path"],
        lufrac_cro_path=[lu_cat19, lu_cat19],  # N3: sequence of daily LUFRAC_CRO paths
        mech_species=model.mech.species,
        aero_table=aero_map.aero_table,
        nr_names=aero_map.nr_names,
        enable_inline_phot=True,
        enable_aero_depv=True,
        n_hours=2,
    )
    met0 = HourlyBundleLoader(b_out, n_spc=model.mech.n_species, prefetch=False).load_hour(0)
    o3_i = model.mech.species_index["O3"]
    assert met0.bcon is not None and met0.phot_met is not None
    np.testing.assert_allclose(np.asarray(met0.bcon.west[..., o3_i]), 0.042, rtol=1e-5)
    # Cat 19 water_frac = 1.0, seaice = 0.25 -> owater = 0.75, seaice_frac = 0.25
    np.testing.assert_allclose(float(met0.phot_met.owater_frac[0, 2]), 0.75, rtol=1e-5)
    np.testing.assert_allclose(float(met0.phot_met.seaice_frac[0, 2]), 0.25, rtol=1e-5)

    # N4a: Mixed whitespace+slash unit string 'g m-2 / s'
    assert parse_emis_units("g m-2 / s") == ("MASS", 1.0, True)

    # N4b + N4c: Area flux divided by MSFX2 AND MASS -> GAS with basis='MOLE' dividing by MW_src
    p_n4 = tmp_path / "emis_n4.nc"
    with _create_ioapi_nc(p_n4, timestamps=[(0, 0)], dims={"LAY": 1, "ROW": 2, "COL": 2}) as ds:
        v1 = ds.createVariable("SO2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v1.units = "g m-2 / s"
        v1[:] = 64.0e-6  # * (1000^2 / msfx2=2.0) = 32 g/s -> 0.5 mol/s
        v2 = ds.createVariable("NO", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v2.units = "grams/s"
        v2[:] = 30.0  # MW(NO)=30 -> 1.0 mol/s under MOLE basis mapped to NO2 (MW=46)

    mw = parse_species_mw_nml(DEFAULT_GC_NML_PATH)
    rules = [
        DesidRule("EVERYWHERE", "ALL", "SO2", "SO2", "GAS", 1.0, "MASS", "a"),
        DesidRule("EVERYWHERE", "ALL", "NO", "NO2", "GAS", 1.0, "MOLE", "a"),
    ]
    rdr = _MultiFileIOAPI(p_n4)
    try:
        gas, _, _, _, _, _ = apply_desid_and_aero_emis(
            [("ALL", rdr)],
            0,
            (2022182, 160000),  # static (0, 0) file resolves cleanly for any target_ts
            ny=2,
            nx=2,
            dx1=1000.0,
            dx2=1000.0,
            mech_species=("SO2", "NO2"),
            nr_names=(),
            aero_table=None,
            rules=rules,
            species_mw=mw,
            msfx2=np.full((2, 2), 2.0, dtype=np.float64),
        )
    finally:
        rdr.close()
    np.testing.assert_allclose(gas[0, :, :, 0], 0.5, rtol=1e-6)
    np.testing.assert_allclose(gas[0, :, :, 1], 1.0, rtol=1e-6)


def test_io_cmaq_beis4_soil_no_injection(tmp_path: Path) -> None:
    """Verify BEIS4 soil NO (hrno.F) wiring in preprocess_cmaq_netcdf_case (cold & SOILINP warm start)."""
    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    case = _build_synthetic_12se1_case(tmp_path, model)
    ny, nx = 2, 3

    # Add AVG_NOAG_GROW, AVG_NOAG_NONGROW, AVG_NONONAG to a copy of BEIS_NORM_EMIS
    beis_no_p = tmp_path / "BEIS_NORM_EMIS_with_NO.nc"
    with netCDF4.Dataset(case["beis_norm_emis_path"], "r") as src, netCDF4.Dataset(beis_no_p, "w") as dst:
        for dname, dim in src.dimensions.items():
            dst.createDimension(dname, len(dim))
        for vname, var in src.variables.items():
            dv = dst.createVariable(vname, var.datatype, var.dimensions)
            dv[:] = var[:]
        for name, val in [
            ("AVG_NOAG_GROW", 3500.0),
            ("AVG_NOAG_NONGROW", 900.0),
            ("AVG_NONONAG", 750.0),
        ]:
            v = dst.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            arr = np.full((1, 1, ny, nx), val, dtype=np.float32)
            arr[:, :, :, 2] = 0.0  # ocean column
            v[:] = arr

    # Add SOIT1, WSAT_PX, RN, RC and SLTYP=14 on ocean col 2 in METCRO2D
    m2d_soil_paths = []
    for i, src_p in enumerate(case["metcro2d_path"]):
        dst_p = tmp_path / f"METCRO2D_soil_d{i + 1}.nc"
        with netCDF4.Dataset(src_p, "r") as src, netCDF4.Dataset(dst_p, "w") as dst:
            for dname, dim in src.dimensions.items():
                dst.createDimension(dname, len(dim))
            nt = len(src.dimensions["TSTEP"])
            for vname, var in src.variables.items():
                dv = dst.createVariable(vname, var.datatype, var.dimensions)
                if vname == "SLTYP":
                    sl = np.full((nt, 1, ny, nx), 6.0, dtype=np.float32)
                    sl[:, :, :, 2] = 14.0  # LSM_WATER on ocean column
                    dv[:] = sl
                else:
                    dv[:] = var[:]
            for name, val in [("SOIT1", 301.0), ("WSAT_PX", 0.451), ("RN", 0.0), ("RC", 0.0)]:
                v = dst.createVariable(name, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = np.full((nt, 1, ny, nx), val, dtype=np.float32)
        m2d_soil_paths.append(dst_p)

    # Create a BEIS_SOILINP warm-start file carrying 1.8 cm of prior 24h rain (triggers PTYPE=3 pulse!)
    soilinp_p = tmp_path / "BEIS_SOILINP.nc"
    with _create_ioapi_nc(
        soilinp_p, timestamps=[(2022182, 160000)], dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        for name in ("PTYPE", "PULSEDATE", "PULSETIME"):
            v = ds.createVariable(name, "i4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = 0
        for h in range(1, 25):
            v = ds.createVariable(f"RAINFALL{h:02d}", "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:] = 1.8 if h == 1 else 0.0

    common = dict(
        gridcro2d_path=case["gridcro2d_path"],
        griddot2d_path=case["griddot2d_path"],
        metcro3d_path=case["metcro3d_path"],
        metdot3d_path=case["metdot3d_path"],
        metcro2d_path=m2d_soil_paths,
        icon_path=case["icon_path"],
        ocean_path=case["ocean_path"],
        lufrac_cro_path=case["lufrac_cro_path"],
        emis_paths=case["emis_paths"],
        mech_species=model.mech.species,
        aero_table=aero_map.aero_table,
        nr_names=aero_map.nr_names,
        enable_beis4=True,
        beis4_per_step=False,  # hourly path: biogenic and HCHO bidi emissions are written to `emis`
        stage_gas_per_step=False,
        beis_norm_emis_path=beis_no_p,
        enable_desid=True,
        n_hours=2,
    )

    b_no_off = tmp_path / "b_soil_no_off"
    b_no_cold = tmp_path / "b_soil_no_cold"
    b_no_warm = tmp_path / "b_soil_no_warm"
    preprocess_cmaq_netcdf_case(b_no_off, enable_soil_no=False, **common)
    preprocess_cmaq_netcdf_case(b_no_cold, enable_soil_no=True, **common)
    preprocess_cmaq_netcdf_case(
        b_no_warm, enable_soil_no=True, beis_soilinp_path=soilinp_p, **common
    )

    no_i = model.mech.species_index["NO"]
    e_off = np.asarray(
        HourlyBundleLoader(b_no_off, n_spc=model.mech.n_species, prefetch=False).load_hour(0).emis
    )
    e_cold = np.asarray(
        HourlyBundleLoader(b_no_cold, n_spc=model.mech.n_species, prefetch=False).load_hour(0).emis
    )
    e_warm = np.asarray(
        HourlyBundleLoader(b_no_warm, n_spc=model.mech.n_species, prefetch=False).load_hour(0).emis
    )

    delta_cold = e_cold[..., no_i] - e_off[..., no_i]
    delta_warm = e_warm[..., no_i] - e_off[..., no_i]
    # Positive soil NO on land cells (cols 0..1), identically zero on ocean col 2
    assert np.all(delta_cold[:, :2] > 0.0)
    np.testing.assert_allclose(delta_cold[:, 2], 0.0, atol=1.0e-15)
    # Warm-start pulse (1.8 cm -> PTYPE=3 -> FAC2 ~ 15x) strictly amplifies soil NO on land
    assert np.all(delta_warm[:, :2] > 5.0 * delta_cold[:, :2])
    np.testing.assert_allclose(delta_warm[:, 2], 0.0, atol=1.0e-15)


def test_form_primary_and_sesq_emission_budget_per_stream(tmp_path):
    """Verify per-stream FORM_PRIMARY, FORM, SESQ, and STAGE HCHO_Emis budgets in preprocessed bundles.

    Covers every emission stream category:
      - ``GRIDDED_EMIS`` (``emis_mole_all``)
      - ``GR_RES_FIRES`` (``rwc``)
      - inline ``PT3D`` elevated point sources (``PT_EGU``, ``PT_OILGAS``)
      - inline ``PT3D`` fire plume stream (``PT_RXFIRES`` with ``HFLUX``)
      - ``BEIS4`` biogenics (``FORM`` -> ``FORM`` & ``FORM_PRIMARY``, ``SESQT`` -> ``SESQ``)
      - ``STAGE`` unconditional stomatal HCHO emission (``enable_hcho_bidi=True`` vs ``False``)

    Inverts bundle ``emis [ppmV s^-1]`` back to ``[mol s^-1]`` via
    ``rhoj * |dx3| * (1000 / MWAIR_G_MOL) * dx1 * dx2 * 1e-6`` and verifies exact
    conservation per stream and in total.
    """
    from cmaq_jax.io_cmaq import MWAIR_G_MOL, load_grid_bundle

    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    case = _build_synthetic_12se1_case(tmp_path, model)
    ny, nx = 2, 3
    emis_ts = [(2022182, 160000), (2022182, 170000), (2022183, 0), (2022183, 10000)]

    # 1) Gridded streams with known exact domain-total FORM == FORM_PRIMARY [mol/s]
    def _write_gridded_stream(name: str, val_per_cell: float) -> Path:
        p = tmp_path / f"{name}.nc"
        with _create_ioapi_nc(
            p, timestamps=emis_ts, dims={"LAY": 1, "ROW": ny, "COL": nx}
        ) as ds:
            for spc in ("FORM", "FORM_PRIMARY"):
                v = ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v.units = "moles/s"
                v[:] = np.full((len(emis_ts), 1, ny, nx), val_per_cell, dtype=np.float32)
        return p

    gr_all_val = 0.25   # 6 cells -> 1.50 mol/s
    gr_rwc_val = 0.075  # 6 cells -> 0.45 mol/s
    gr_all_p = _write_gridded_stream("emis_mole_all", gr_all_val)
    gr_rwc_p = _write_gridded_stream("emis_mole_rwc", gr_rwc_val)

    # 2) Inline PT3D point & fire streams (1 stack inside cell (row=0, col=0))
    def _write_pt3d_stream(
        tag: str, val_mol_s: float, *, is_fire: bool = False
    ) -> tuple[Path, Path]:
        sg_p = tmp_path / f"stack_groups_{tag}.nc"
        in_p = tmp_path / f"inln_mole_{tag}.nc"
        # Minimal IOAPI LCC grid matching GRIDCRO2D (LAT=34, LON=-84 at center of cell (0,0))
        grid_attrs = dict(
            GDTYP=2,
            P_ALP=33.0,
            P_BET=45.0,
            P_GAM=-84.0,
            XCENT=-84.0,
            YCENT=34.0,
            XORIG=-6000.0,
            YORIG=-6000.0,
            XCELL=12000.0,
            YCELL=12000.0,
        )
        with _create_ioapi_nc(
            sg_p,
            timestamps=[(2022182, 0)],
            dims={"LAY": 1, "ROW": 1, "COL": 1},
            attrs=grid_attrs,
        ) as ds:
            for vname, val in [
                ("XLOCA", 0.0),
                ("YLOCA", 0.0),
                ("LATITUDE", 34.0),
                ("LONGITUDE", -84.0),
                ("STKDM", 1.0),
                ("STKHT", 1.0 if is_fire else 25.0),
                ("STKTK", 305.0 if is_fire else 320.0),
                ("STKVE", 1.0 if is_fire else 4.0),
                ("ACRESBURNED", 5.0 if is_fire else 0.0),
            ]:
                if vname == "ACRESBURNED" and not is_fire:
                    continue
                v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v[:] = np.full((1, 1, 1, 1), val, dtype=np.float32)
        with _create_ioapi_nc(
            in_p,
            timestamps=emis_ts,
            dims={"LAY": 1, "ROW": 1, "COL": 1},
            attrs=grid_attrs,
        ) as ds:
            for spc in ("FORM", "FORM_PRIMARY"):
                v = ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))
                v.units = "moles/s"
                v[:] = np.full((len(emis_ts), 1, 1, 1), val_mol_s, dtype=np.float32)
            if is_fire:
                vh = ds.createVariable("HFLUX", "f4", ("TSTEP", "LAY", "ROW", "COL"))
                vh.units = "BTU/hr"
                vh[:] = np.full((len(emis_ts), 1, 1, 1), 1.0e5, dtype=np.float32)
        return sg_p, in_p

    # Also ensure GRIDCRO2D carries matching LCC projection attrs so map_stacks_to_grid maps (34,-84)->(0,0)
    gcro_lcc = tmp_path / "GRIDCRO2D_lcc.nc"
    with netCDF4.Dataset(case["gridcro2d_path"], "r") as src, netCDF4.Dataset(gcro_lcc, "w") as dst:
        for dname, dim in src.dimensions.items():
            dst.createDimension(dname, len(dim))
        for k in src.ncattrs():
            setattr(dst, k, getattr(src, k))
        for k, v in dict(
            GDTYP=2, P_ALP=33.0, P_BET=45.0, P_GAM=-84.0,
            XCENT=-84.0, YCENT=34.0, XORIG=-6000.0, YORIG=-6000.0,
            XCELL=12000.0, YCELL=12000.0,
        ).items():
            setattr(dst, k, v)
        for vname, var in src.variables.items():
            dv = dst.createVariable(vname, var.datatype, var.dimensions)
            dv[:] = var[:]

    sg_egu, in_egu = _write_pt3d_stream("ptegu", 0.80, is_fire=False)
    sg_og, in_og = _write_pt3d_stream("pt_oilgas", 0.60, is_fire=False)
    sg_rx, in_rx = _write_pt3d_stream("ptfire_rx", 2.30, is_fire=True)

    # 3) BEIS_NORM_EMIS with known nonzero AVG_FORMS and AVG_SESQTS
    beis_p = tmp_path / "BEIS_NORM_budget.nc"
    with _create_ioapi_nc(
        beis_p, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny, "COL": nx}
    ) as ds:
        for bname, val in [
            ("AVG_FORMS", 3000.0), ("AVG_FORMW", 3000.0),
            ("AVG_SESQTS", 12000.0), ("AVG_SESQTW", 12000.0),
        ]:
            v = ds.createVariable(bname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            arr = np.zeros((1, 1, ny, nx), dtype=np.float32)
            arr[:, :, :, :2] = val  # land cells only
            v[:] = arr

    i_form = model.mech.species_index["FORM"]
    i_fp = model.mech.species_index["FORM_PRIMARY"]
    i_sesq = model.mech.species_index["SESQ"]

    def _invert_bundle_mol_s(bundle_dir: Path, spc_idx: int) -> float:
        grid, _ = load_grid_bundle(bundle_dir / "grid.npz")
        met0 = HourlyBundleLoader(bundle_dir, n_spc=model.mech.n_species, prefetch=False).load_hour(0)
        emis = np.asarray(met0.emis, dtype=np.float64)
        if emis.ndim == 3:
            emis = emis[None, ...]
        rhoj = np.asarray(met0.rhoj, dtype=np.float64)[: emis.shape[0]]
        dx3 = np.abs(np.diff(np.asarray(grid.x3face, dtype=np.float64)))[: emis.shape[0], None, None]
        area = float(grid.dx1) * float(grid.dx2)
        # Exact inverse of convert_emis_mol_s_to_ppmv_s:
        # emis_ppmv_s = emis_mol_s * MWAIR * 1e3 / (rhoj * |dx3| * area)
        mol_s = emis[..., spc_idx] * (rhoj * dx3 * area) / (MWAIR_G_MOL * 1.0e3)
        return float(np.sum(mol_s))

    base_kw = dict(
        gridcro2d_path=gcro_lcc,
        griddot2d_path=case["griddot2d_path"],
        metcro3d_path=case["metcro3d_path"],
        metdot3d_path=case["metdot3d_path"],
        metcro2d_path=case["metcro2d_path"],
        icon_path=case["icon_path"],
        ocean_path=case["ocean_path"],
        lufrac_cro_path=case["lufrac_cro_path"],
        mech_species=model.mech.species,
        aero_table=aero_map.aero_table,
        nr_names=aero_map.nr_names,
        enable_desid=True,
        enable_m3dry=True,
        depv_scheme="stage",
        enable_hcho_bidi=False,
        enable_soil_no=False,
        pt3d_max_lays=2,
        n_hours=1,
    )

    # A) Per-stream isolation checks: each stream's FORM_PRIMARY reaches FORM_PRIMARY exactly
    expected_per_stream = [
        ("GRIDDED_EMIS", dict(emis_paths=[("GRIDDED_EMIS", gr_all_p)]), gr_all_val * ny * nx),
        ("GR_RES_FIRES", dict(emis_paths=[("GR_RES_FIRES", gr_rwc_p)]), gr_rwc_val * ny * nx),
        ("PT_EGU", dict(pt3d_streams=[("PT_EGU", sg_egu, in_egu)]), 0.80),
        ("PT_OILGAS", dict(pt3d_streams=[("PT_OILGAS", sg_og, in_og)]), 0.60),
        ("PT_RXFIRES", dict(pt3d_streams=[("PT_RXFIRES", sg_rx, in_rx)]), 2.30),
    ]
    anthro_fire_total = 0.0
    for label, extra_kw, exp_mol_s in expected_per_stream:
        bdir = tmp_path / f"b_{label}"
        preprocess_cmaq_netcdf_case(bdir, **base_kw, **extra_kw)
        got_fp = _invert_bundle_mol_s(bdir, i_fp)
        got_fm = _invert_bundle_mol_s(bdir, i_form)
        got_sq = _invert_bundle_mol_s(bdir, i_sesq)
        np.testing.assert_allclose(got_fp, exp_mol_s, rtol=1.0e-5, err_msg=f"{label} FORM_PRIMARY")
        np.testing.assert_allclose(got_fm, exp_mol_s, rtol=1.0e-5, err_msg=f"{label} FORM")
        assert got_sq == 0.0, f"{label} should not emit SESQ"
        anthro_fire_total += exp_mol_s

    # B) BEIS4-only stream: FORM == FORM_PRIMARY > 0 and SESQ > 0
    b_beis = tmp_path / "b_BEIS4"
    preprocess_cmaq_netcdf_case(
        b_beis, **base_kw, enable_beis4=True, beis_norm_emis_path=beis_p, beis4_per_step=False
    )
    beis_fp = _invert_bundle_mol_s(b_beis, i_fp)
    beis_fm = _invert_bundle_mol_s(b_beis, i_form)
    beis_sq = _invert_bundle_mol_s(b_beis, i_sesq)
    assert beis_fp > 0.0 and beis_sq > 0.0
    np.testing.assert_allclose(beis_fp, beis_fm, rtol=1.0e-12)

    # C) Combined all-streams bundle (enable_hcho_bidi=False) == exact sum of all streams + BEIS4
    all_kw = dict(
        emis_paths=[("GRIDDED_EMIS", gr_all_p), ("GR_RES_FIRES", gr_rwc_p)],
        pt3d_streams=[
            ("PT_EGU", sg_egu, in_egu),
            ("PT_OILGAS", sg_og, in_og),
            ("PT_RXFIRES", sg_rx, in_rx),
        ],
        enable_beis4=True,
        beis4_per_step=False,  # hourly path: biogenic and HCHO bidi emissions are written to `emis`
        stage_gas_per_step=False,
        beis_norm_emis_path=beis_p,
    )
    b_all_nobidi = tmp_path / "b_all_nobidi"
    preprocess_cmaq_netcdf_case(b_all_nobidi, **base_kw, **all_kw)
    tot_fp_nobidi = _invert_bundle_mol_s(b_all_nobidi, i_fp)
    tot_fm_nobidi = _invert_bundle_mol_s(b_all_nobidi, i_form)
    tot_sq_nobidi = _invert_bundle_mol_s(b_all_nobidi, i_sesq)
    np.testing.assert_allclose(tot_fp_nobidi, anthro_fire_total + beis_fp, rtol=1.0e-5)
    np.testing.assert_allclose(tot_fm_nobidi, anthro_fire_total + beis_fm, rtol=1.0e-5)
    np.testing.assert_allclose(tot_sq_nobidi, beis_sq, rtol=1.0e-12)

    # D) Combined bundle with STAGE stomatal HCHO bidi enabled (CMAQ v6.0 default):
    #    both FORM and FORM_PRIMARY receive identical positive HCHO_Emis / ZF(1); SESQ unchanged.
    b_all_bidi = tmp_path / "b_all_bidi"
    bidi_kw = dict(base_kw, enable_hcho_bidi=True)
    preprocess_cmaq_netcdf_case(b_all_bidi, **bidi_kw, **all_kw)
    tot_fp_bidi = _invert_bundle_mol_s(b_all_bidi, i_fp)
    tot_fm_bidi = _invert_bundle_mol_s(b_all_bidi, i_form)
    tot_sq_bidi = _invert_bundle_mol_s(b_all_bidi, i_sesq)
    delta_fp = tot_fp_bidi - tot_fp_nobidi
    delta_fm = tot_fm_bidi - tot_fm_nobidi
    assert delta_fp > 0.0
    np.testing.assert_allclose(delta_fp, delta_fm, rtol=1.0e-12)
    np.testing.assert_allclose(tot_sq_bidi, tot_sq_nobidi, rtol=1.0e-12)
