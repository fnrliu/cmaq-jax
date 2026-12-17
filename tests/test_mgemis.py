"""Fortran parity, AD, and preprocessing integration tests for CMAQ v6.0 MGEMIS DMS."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import warnings

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

from cmaq_jax.io_cmaq import (
    HourlyBundleLoader,
    convert_emis_mol_s_to_ppmv_s,
    preprocess_cmaq_netcdf_case,
)
from cmaq_jax.mgemis import (
    CMAQ_MIN_OCEAN_FRAC,
    MGEMIS_DMS_CONV,
    compute_mgemis_dms,
    compute_mgemis_dms_details,
)

jax.config.update("jax_enable_x64", True)


def _fortran_reference_cell(
    ofrac: float,
    sfrac: float,
    dms_l: float,
    sst: float,
    wspd10: float,
    seaice: float,
    area_m2: float,
    msfx2: float,
) -> dict[str, float]:
    """Direct scalar transcription of CMAQ v6.0 MGEMIS.F L525-629 (DIMETHYLSULFIDE)."""
    marine_frac = ofrac + sfrac
    if not (marine_frac > 0.0 and seaice <= 0.0):
        return {
            "vdemis": 0.0,
            "marine_area": 0.0,
            "scn": 0.0,
            "kw": 0.0,
            "ka": 0.0,
            "h_dms": 0.0,
            "alpha": 0.0,
            "gamma": 0.0,
            "kt": 0.0,
        }

    marine_area = marine_frac * area_m2 / msfx2
    sstc = min(sst - 273.15, 30.0)
    scn = 2674.0 - 147.12 * sstc + 3.726 * sstc * sstc - 0.038 * sstc * sstc * sstc

    if wspd10 <= 0.0:
        return {
            "vdemis": 0.0,
            "marine_area": marine_area,
            "scn": scn,
            "kw": 0.0,
            "ka": 0.0,
            "h_dms": math.exp(12.64 - 3547.0 / sst),
            "alpha": 0.082058 * sst / math.exp(12.64 - 3547.0 / sst),
            "gamma": 0.0,
            "kt": 0.0,
        }

    onesixhundreds = 1.0 / 600.0
    twothirds = 2.0 / 3.0
    if wspd10 <= 3.6:
        kw = 0.17 * wspd10 / ((scn * onesixhundreds) ** twothirds)
    elif wspd10 <= 13.0:
        kw = (2.85 * wspd10 - 9.65) / math.sqrt(scn * onesixhundreds)
    else:
        kw = (5.9 * wspd10 - 49.3) / math.sqrt(scn * onesixhundreds)

    ka = 659.0 * wspd10 / math.sqrt(62.0 / 18.0)
    h_dms = math.exp(12.64 - 3547.0 / sst)
    alpha = 0.082058 * sst / h_dms
    gamma = 1.0 / (1.0 + ka / (alpha * kw))
    kt = kw * (1.0 - gamma)
    vdemis = max(0.0, marine_area * dms_l * kt * 2.78e-12)
    return {
        "vdemis": vdemis,
        "marine_area": marine_area,
        "scn": scn,
        "kw": kw,
        "ka": ka,
        "h_dms": h_dms,
        "alpha": alpha,
        "gamma": gamma,
        "kt": kt,
    }


def _sample_cells() -> np.ndarray:
    """Representative test cells spanning all wind, SST, sea-ice, and ocean regimes.

    Columns: ofrac, sfrac, dms_l [nM], tseasfc [K], wspd10 [m/s], seaice, area [m^2], msfx2.
    """
    a12 = 12000.0 * 12000.0
    return np.array(
        [
            # 0: Low wind (<=3.6), open ocean, warm summer SST
            [1.0, 0.0, 3.5, 298.15, 2.1, 0.0, a12, 1.02],
            # 1: Moderate wind (3.6 < w <= 13.0), coastal OPEN + SURF
            [0.65, 0.03, 4.2, 295.0, 8.5, 0.0, a12, 0.985],
            # 2: High wind (>13.0), hot SST (>30 C clamp for SCN, unclamped SST for H_DMS/ALPHA)
            [0.95, 0.01, 5.8, 306.5, 16.4, 0.0, a12, 1.04],
            # 3: Exact boundary WSPD10 = 3.6 m/s
            [0.8, 0.0, 2.0, 290.0, 3.6, 0.0, a12, 1.0],
            # 4: Exact boundary WSPD10 = 13.0 m/s
            [0.9, 0.02, 2.5, 288.0, 13.0, 0.0, a12, 1.01],
            # 5: Cold seawater (SST < 273.15 K -> negative SSTC)
            [1.0, 0.0, 1.8, 272.0, 6.2, 0.0, a12, 0.97],
            # 6: Pure surf zone (OPEN = 0, SURF > 0)
            [0.0, 0.025, 3.1, 299.0, 5.4, 0.0, a12, 1.0],
            # 7: Sea-ice covered ocean cell (SEAICE > 0 -> zero)
            [1.0, 0.0, 4.0, 273.0, 9.0, 0.15, a12, 1.0],
            # 8: Land cell (OPEN = SURF = 0 -> zero)
            [0.0, 0.0, 3.0, 298.0, 7.0, 0.0, a12, 1.0],
            # 9: Calm wind (WSPD10 = 0 -> zero, no 0/0 NaN)
            [1.0, 0.0, 3.5, 298.0, 0.0, 0.0, a12, 1.0],
            # 10: Negative seawater DMS fill value -> clamped to 0
            [1.0, 0.0, -999.0, 298.0, 8.0, 0.0, a12, 1.0],
        ],
        dtype=np.float64,
    )


def test_mgemis_dms_fortran_formula_parity() -> None:
    """Verify every intermediate and final VDEMIS [mol/s] against CMAQ MGEMIS.F formulas."""
    cases = _sample_cells()
    res = compute_mgemis_dms_details(
        ofrac=cases[:, 0],
        sfrac=cases[:, 1],
        dms_l=cases[:, 2],
        tseasfc=cases[:, 3],
        wspd10=cases[:, 4],
        seaice=cases[:, 5],
        cell_area_m2=cases[:, 6],
        msfx2=cases[:, 7],
    )
    direct = compute_mgemis_dms(
        ofrac=cases[:, 0],
        sfrac=cases[:, 1],
        dms_l=cases[:, 2],
        tseasfc=cases[:, 3],
        wspd10=cases[:, 4],
        seaice=cases[:, 5],
        cell_area_m2=cases[:, 6],
        msfx2=cases[:, 7],
    )
    np.testing.assert_array_equal(np.asarray(direct), np.asarray(res.vdemis_mol_s))

    refs = [_fortran_reference_cell(*row) for row in cases]
    for field, attr in (
        ("vdemis", "vdemis_mol_s"),
        ("marine_area", "marine_area_m2"),
        ("scn", "scn"),
        ("kw", "kw_cm_hr"),
        ("ka", "ka_cm_hr"),
        ("h_dms", "h_dms_atm_l_mol"),
        ("alpha", "alpha"),
        ("gamma", "gamma"),
        ("kt", "kt_cm_hr"),
    ):
        expected = np.array([r[field] for r in refs], dtype=np.float64)
        actual = np.asarray(getattr(res, attr), dtype=np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-18, err_msg=f"Mismatch in {attr}")

    # Physical invariants & inactive masking
    assert np.all(np.isfinite(np.asarray(res.vdemis_mol_s)))
    assert np.all(np.asarray(res.vdemis_mol_s[:7]) > 0.0)
    assert np.all(np.asarray(res.vdemis_mol_s[7:]) == 0.0)
    # SSTC clamp at 30 C on cell 2 (SST=306.5 K -> SSTC=30.0 -> SCN=587.8)
    np.testing.assert_allclose(float(res.scn[2]), 587.8, rtol=1e-14, atol=0.0)
    # Typical open-ocean 12x12 km cell emits O(0.01 - 1.0) mol/s DMS
    assert 1e-3 < float(res.vdemis_mol_s[1]) < 10.0


def test_mgemis_dms_compiled_gfortran_parity(tmp_path: Path) -> None:
    """Compile and run the verbatim MGEMIS.F DIMETHYLSULFIDE Fortran lines when gfortran exists."""
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran not installed")

    f90_src = """
      PROGRAM eval_mgemis_dms
      IMPLICIT NONE
      INTEGER :: n, i
      REAL(8) :: ofrac, sfrac, dms_l, sst, wspd10, seaice, area, msfx2
      REAL(8) :: marine_area, sstc, scn, kw, ka, h_dms, alpha, gamma, kt, dummy, vdemis
      REAL(8), PARAMETER :: TWOTHIRDS = 2.0D0 / 3.0D0
      REAL(8), PARAMETER :: ONESIXHUNDREDS = 1.0D0 / 600.0D0
      REAL(4) :: ofrac4, sfrac4, dms4, sst4, w4, ice4, area4, msfx4
      REAL(4) :: marea4, sstc4, scn4, kw4, ka4, hdms4, alpha4, gamma4, kt4, dummy4, vdemis4
      REAL(4), PARAMETER :: TWOTHIRDS4 = 2.0 / 3.0
      REAL(4), PARAMETER :: ONESIXHUNDREDS4 = 1.0 / 600.0

      READ(*, *) n
      DO i = 1, n
         READ(*, *) ofrac, sfrac, dms_l, sst, wspd10, seaice, area, msfx2

         ! Double-precision verbatim MGEMIS.F L525-629
         vdemis = 0.0D0
         marine_area = ofrac + sfrac
         IF (marine_area .GT. 0.0D0 .AND. seaice .LE. 0.0D0 .AND. wspd10 .GT. 0.0D0) THEN
            marine_area = marine_area * area / msfx2
            sstc = MIN((sst - 273.15D0), 30.0D0)
            scn = 2674.0D0 - 147.12D0 * sstc + 3.726D0 * sstc * sstc - 0.038D0 * sstc * sstc * sstc
            IF (wspd10 .LE. 3.6D0) THEN
               kw = 0.17D0 * wspd10 / ((scn * ONESIXHUNDREDS) ** TWOTHIRDS)
            ELSE IF (wspd10 .GT. 3.6D0 .AND. wspd10 .LE. 13.0D0) THEN
               kw = (2.85D0 * wspd10 - 9.65D0) / SQRT(scn * ONESIXHUNDREDS)
            ELSE
               kw = (5.9D0 * wspd10 - 49.3D0) / SQRT(scn * ONESIXHUNDREDS)
            END IF
            ka = 659.0D0 * wspd10 / SQRT(62.0D0 / 18.0D0)
            h_dms = EXP(12.64D0 - 3547.0D0 / sst)
            alpha = 0.082058D0 * sst / h_dms
            gamma = 1.0D0 / (1.0D0 + ka / (alpha * kw))
            kt = kw * (1.0D0 - gamma)
            dummy = marine_area * dms_l * kt * 2.78D-12
            vdemis = MAX(0.0D0, dummy)
         END IF

         ! Native CMAQ REAL(4) verbatim MGEMIS.F L525-629
         ofrac4 = REAL(ofrac, 4); sfrac4 = REAL(sfrac, 4); dms4 = REAL(dms_l, 4)
         sst4 = REAL(sst, 4); w4 = REAL(wspd10, 4); ice4 = REAL(seaice, 4)
         area4 = REAL(area, 4); msfx4 = REAL(msfx2, 4)
         vdemis4 = 0.0
         marea4 = ofrac4 + sfrac4
         IF (marea4 .GT. 0.0 .AND. ice4 .LE. 0.0 .AND. w4 .GT. 0.0) THEN
            marea4 = marea4 * area4 / msfx4
            sstc4 = MIN((sst4 - 273.15), 30.0)
            scn4 = 2674.0 - 147.12 * sstc4 + 3.726 * sstc4 * sstc4 - 0.038 * sstc4 * sstc4 * sstc4
            IF (w4 .LE. 3.6) THEN
               kw4 = 0.17 * w4 / ((scn4 * ONESIXHUNDREDS4) ** TWOTHIRDS4)
            ELSE IF (w4 .GT. 3.6 .AND. w4 .LE. 13.0) THEN
               kw4 = (2.85 * w4 - 9.65) / SQRT(scn4 * ONESIXHUNDREDS4)
            ELSE
               kw4 = (5.9 * w4 - 49.3) / SQRT(scn4 * ONESIXHUNDREDS4)
            END IF
            ka4 = 659.0 * w4 / SQRT(62.0 / 18.0)
            hdms4 = EXP(12.64 - 3547.0 / sst4)
            alpha4 = 0.082058 * sst4 / hdms4
            gamma4 = 1.0 / (1.0 + ka4 / (alpha4 * kw4))
            kt4 = kw4 * (1.0 - gamma4)
            dummy4 = marea4 * dms4 * kt4 * 2.78E-12
            vdemis4 = MAX(0.0, dummy4)
         END IF

         WRITE(*, '(2(ES24.16, 1X))') vdemis, REAL(vdemis4, 8)
      END DO
      END PROGRAM
    """
    src_path = tmp_path / "eval_mgemis_dms.f90"
    bin_path = tmp_path / "eval_mgemis_dms"
    src_path.write_text(f90_src, encoding="utf-8")
    subprocess.run([gfortran, "-O2", str(src_path), "-o", str(bin_path)], check=True)

    cases = _sample_cells()
    stdin_lines = [str(len(cases))] + [
        " ".join(f"{float(v):.16e}" for v in row) for row in cases
    ]
    proc = subprocess.run(
        [str(bin_path)],
        input="\n".join(stdin_lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    out = np.asarray(
        [[float(tok) for tok in line.split()] for line in proc.stdout.strip().splitlines()],
        dtype=np.float64,
    )
    assert out.shape == (len(cases), 2)
    f64_ref, f32_ref = out[:, 0], out[:, 1]

    jax_val = np.asarray(
        compute_mgemis_dms(
            ofrac=cases[:, 0],
            sfrac=cases[:, 1],
            dms_l=cases[:, 2],
            tseasfc=cases[:, 3],
            wspd10=cases[:, 4],
            seaice=cases[:, 5],
            cell_area_m2=cases[:, 6],
            msfx2=cases[:, 7],
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(jax_val, f64_ref, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(jax_val, f32_ref, rtol=3e-6, atol=1e-18)


def test_mgemis_dms_grad_parity_and_ad_safety() -> None:
    """Verify jax.grad vs centered FD across all three Liss-Merlivat regimes and edge cells."""
    area = 12000.0 * 12000.0

    def _loss(ofrac, sfrac, dms_l, tseasfc, wspd10, msfx2):
        return compute_mgemis_dms(
            ofrac=ofrac,
            sfrac=sfrac,
            dms_l=dms_l,
            tseasfc=tseasfc,
            wspd10=wspd10,
            seaice=jnp.asarray(0.0),
            cell_area_m2=area,
            msfx2=msfx2,
        )

    for w_val in (2.0, 8.0, 16.0):
        args = (
            jnp.asarray(0.75),
            jnp.asarray(0.02),
            jnp.asarray(3.8),
            jnp.asarray(296.5),
            jnp.asarray(w_val),
            jnp.asarray(1.015),
        )
        grads = jax.grad(_loss, argnums=tuple(range(len(args))))(*args)
        for i, (val, g_ad) in enumerate(zip(args, grads)):
            eps = float(max(abs(float(val)) * 1e-6, 1e-8))
            ap = list(args)
            am = list(args)
            ap[i] = val + eps
            am[i] = val - eps
            g_fd = float((_loss(*ap) - _loss(*am)) / (2.0 * eps))
            assert np.isfinite(float(g_ad)), f"Non-finite gradient for arg {i} at w={w_val}"
            np.testing.assert_allclose(float(g_ad), g_fd, rtol=1e-5, atol=1e-11)

    # Edge cases (land, zero wind, bogus land SST=0, sea-ice) must yield finite zero grads
    def _loss_with_ice(ofrac, sfrac, dms_l, tseasfc, wspd10, seaice):
        return compute_mgemis_dms(
            ofrac=ofrac,
            sfrac=sfrac,
            dms_l=dms_l,
            tseasfc=tseasfc,
            wspd10=wspd10,
            seaice=seaice,
            cell_area_m2=area,
            msfx2=1.0,
        )

    for bad_args in (
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 3.5, 298.0, 0.0, 0.0),
        (1.0, 0.0, 3.5, 273.0, 8.0, 0.25),
        (0.0, 0.0, float("nan"), 0.0, 5.0, 0.0),
    ):
        g_edge = jax.grad(_loss_with_ice, argnums=tuple(range(6)))(
            *[jnp.asarray(x, dtype=jnp.float64) for x in bad_args]
        )
        assert all(np.isfinite(float(g)) for g in g_edge)


def test_preprocess_mgemis_dms_integration(tmp_path: Path) -> None:
    """Verify preprocess_cmaq_netcdf_case injects layer-0 DMS [ppmV/s] matching DESID conversion."""
    nz, ny, nx, nt = 3, 2, 4, 2
    dx = 12000.0
    species = ["NO", "SO2", "DMS"]
    dms_idx = 2

    def _mk(name: str):
        ds = netCDF4.Dataset(tmp_path / name, "w")
        ds.XCELL = dx
        ds.YCELL = dx
        ds.GDTYP = 2
        ds.SDATE = 2022182
        ds.STIME = 0
        ds.TSTEP = 10000
        ds.VGTOP = 5000.0
        ds.createDimension("TSTEP", None)
        ds.createDimension("DATE-TIME", 2)
        ds.createDimension("VAR", 1)
        return ds

    msfx2_grid = np.array(
        [[1.02, 0.99, 1.01, 1.00], [1.03, 0.98, 1.00, 1.04]], dtype=np.float32
    )
    with _mk("GRIDCRO2D.nc") as ds:
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for vname, val in [("LAT", 32.0), ("LON", -78.0), ("PURB", 0.0)]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[0, 0, :, :] = val
        vm = ds.createVariable("MSFX2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        vm[0, 0, :, :] = msfx2_grid

    with _mk("GRIDDOT2D.nc") as ds:
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny + 1)
        ds.createDimension("COL", nx + 1)
        v = ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[0, 0, :, :] = 1.0

    # Cells:
    #   (0,0): open ocean (OPEN=1.0, SURF=0.0, SEAICE=0)
    #   (0,1): coastal (OPEN=0.6, SURF=0.05, SEAICE=0)
    #   (0,2): sea-ice covered ocean (OPEN=1.0, SEAICE=0.2 -> 0 DMS)
    #   (0,3): sub-threshold ocean (OPEN=0.0005 < 0.001 -> 0 DMS per CMAQ CIO L6176)
    #   (1,0): land (OPEN=0, SURF=0 -> 0 DMS)
    #   (1,1): pure surf zone (OPEN=0, SURF=0.02, SEAICE=0)
    #   (1,2): high wind open ocean (WSPD10=15.0)
    #   (1,3): calm open ocean (WSPD10=0.0 -> 0 DMS)
    open_arr = np.array(
        [[1.0, 0.6, 1.0, 0.0005], [0.0, 0.0, 0.9, 1.0]], dtype=np.float32
    )
    surf_arr = np.array(
        [[0.0, 0.05, 0.0, 0.0], [0.0, 0.02, 0.0, 0.0]], dtype=np.float32
    )
    dms_arr = np.array(
        [[3.5, 4.2, 5.0, 4.0], [2.0, 3.0, 6.0, 4.5]], dtype=np.float32
    )

    with _mk("OCEAN.nc") as ds:
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for vname, arr in [("OPEN", open_arr), ("SURF", surf_arr), ("DMS", dms_arr)]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[0, 0, :, :] = arr

    with _mk("OCEAN_NODMS.nc") as ds:
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for vname, arr in [("OPEN", open_arr), ("SURF", surf_arr)]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[0, 0, :, :] = arr

    zf_1d = np.array([40.0, 120.0, 300.0], dtype=np.float32)
    zh_1d = 0.5 * (np.concatenate([[0.0], zf_1d[:-1]]) + zf_1d)
    vglvls = np.array([1.0, 0.995, 0.98, 0.95], dtype=np.float32)
    rhoj_val = 4800.0
    with _mk("METCRO3D.nc") as ds:
        ds.VGLVLS = vglvls
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for vname, val in [
            ("TA", 296.0),
            ("PRES", 101000.0),
            ("QV", 0.014),
            ("DENS", 1.18),
            ("DENSA_J", rhoj_val),
        ]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:nt] = val
        for vname, arr1d in [("ZF", zf_1d), ("ZH", zh_1d)]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:nt] = np.broadcast_to(arr1d[None, :, None, None], (nt, nz, ny, nx))

    with _mk("METDOT3D.nc") as ds:
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny + 1)
        ds.createDimension("COL", nx + 1)
        for vname in ("UWIND", "VWIND"):
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:nt] = 1.0

    wspd10_t0 = np.array(
        [[2.4, 8.2, 9.0, 7.0], [6.0, 5.0, 15.0, 0.0]], dtype=np.float32
    )
    tseasfc_t0 = np.array(
        [[298.0, 295.0, 273.0, 297.0], [300.0, 299.0, 305.0, 296.0]], dtype=np.float32
    )
    seaice_t0 = np.array(
        [[0.0, 0.0, 0.2, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
    )
    with _mk("METCRO2D.nc") as ds:
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for vname, val in [
            ("PBL", 600.0),
            ("USTAR", 0.3),
            ("MOLI", -0.01),
            ("HFX", 20.0),
            ("LH", 100.0),
            ("TEMP2", 296.0),
            ("TEMPG", 297.0),
            ("Q2", 0.014),
            ("PRSFC", 101000.0),
            ("RA", 40.0),
            ("RS", 120.0),
        ]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[:nt, 0] = val
        for vname, arr in [
            ("WSPD10", wspd10_t0),
            ("TSEASFC", tseasfc_t0),
            ("SEAICE", seaice_t0),
        ]:
            v = ds.createVariable(vname, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            for t in range(nt):
                v[t, 0] = arr

    with _mk("ICON.nc") as ds:
        ds.createDimension("LAY", nz)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        for spc in species:
            v = ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[0] = 1e-4

    perim = 2 * nx + 2 * ny + 4
    with _mk("BCON.nc") as ds:
        ds.createDimension("LAY", nz)
        ds.createDimension("PERIM", perim)
        for spc in species:
            v = ds.createVariable(spc, "f4", ("TSTEP", "LAY", "PERIM"))
            v[:nt] = 1e-4

    with _mk("METBDY3D.nc") as ds:
        ds.createDimension("LAY", nz)
        ds.createDimension("PERIM", perim)
        v = ds.createVariable("DENSA_J", "f4", ("TSTEP", "LAY", "PERIM"))
        v[:nt] = rhoj_val

    with _mk("EMIS.nc") as ds:
        ds.createDimension("LAY", 1)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        v = ds.createVariable("NO", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        v[:nt] = 1.0

    common = dict(
        gridcro2d_path=tmp_path / "GRIDCRO2D.nc",
        griddot2d_path=tmp_path / "GRIDDOT2D.nc",
        metcro3d_path=tmp_path / "METCRO3D.nc",
        metdot3d_path=tmp_path / "METDOT3D.nc",
        metcro2d_path=tmp_path / "METCRO2D.nc",
        icon_path=tmp_path / "ICON.nc",
        bcon_path=tmp_path / "BCON.nc",
        metbdy3d_path=tmp_path / "METBDY3D.nc",
        emis_paths=[tmp_path / "EMIS.nc"],
        mech_species=species,
    )

    # 1) enable_mgemis=True without ocean_path must raise ValueError
    with pytest.raises(ValueError, match="ocean_path"):
        preprocess_cmaq_netcdf_case(tmp_path / "b_err", ocean_path=None, enable_mgemis=True, **common)

    # 2) enable_mgemis=False produces zero DMS emissions
    b_off = preprocess_cmaq_netcdf_case(
        tmp_path / "b_off", ocean_path=tmp_path / "OCEAN.nc", enable_mgemis=False, **common
    )
    met_off = HourlyBundleLoader(b_off, n_spc=len(species)).load_hour(0)
    assert float(jnp.max(jnp.abs(met_off.emis[..., dms_idx]))) == 0.0

    # 3) enable_mgemis=True matches exact MGEMIS.F + DESID_CONV_UNITS conversion
    b_on = preprocess_cmaq_netcdf_case(
        tmp_path / "b_on", ocean_path=tmp_path / "OCEAN.nc", enable_mgemis=True, **common
    )
    met_on = HourlyBundleLoader(b_on, n_spc=len(species)).load_hour(0)
    dms_ppmv_s = np.asarray(met_on.emis[..., dms_idx], dtype=np.float64)

    open_eff = np.where(open_arr.astype(np.float64) < CMAQ_MIN_OCEAN_FRAC, 0.0, open_arr.astype(np.float64))
    surf_eff = np.where(surf_arr.astype(np.float64) < CMAQ_MIN_OCEAN_FRAC, 0.0, surf_arr.astype(np.float64))
    expected_mol_s = np.asarray(
        compute_mgemis_dms(
            ofrac=open_eff,
            sfrac=surf_eff,
            dms_l=dms_arr.astype(np.float64),
            tseasfc=tseasfc_t0.astype(np.float64),
            wspd10=wspd10_t0.astype(np.float64),
            seaice=seaice_t0.astype(np.float64),
            cell_area_m2=dx * dx,
            msfx2=msfx2_grid.astype(np.float64),
        ),
        dtype=np.float64,
    )
    expected_ppmv_s = convert_emis_mol_s_to_ppmv_s(
        expected_mol_s[..., None],
        np.full((nz, ny, nx), rhoj_val, dtype=np.float64),
        dx,
        dx,
        x3face=vglvls.astype(np.float64),
    )[..., 0]
    # Bundle stores emis in float32
    np.testing.assert_allclose(dms_ppmv_s, expected_ppmv_s, rtol=1e-6, atol=1e-18)
    # Active ocean cells > 0; sea-ice (0,2), sub-threshold (0,3), land (1,0), calm (1,3) == 0
    for rc in ((0, 0), (0, 1), (1, 1), (1, 2)):
        assert dms_ppmv_s[rc] > 0.0
    for rc in ((0, 2), (0, 3), (1, 0), (1, 3)):
        assert dms_ppmv_s[rc] == 0.0

    # 4) Missing DMS variable in OCEAN file warns cleanly and emits 0 DMS
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b_nodms = preprocess_cmaq_netcdf_case(
            tmp_path / "b_nodms",
            ocean_path=tmp_path / "OCEAN_NODMS.nc",
            enable_mgemis=True,
            **common,
        )
    assert any("no 'DMS' variable" in str(w.message) for w in caught)
    met_nodms = HourlyBundleLoader(b_nodms, n_spc=len(species)).load_hour(0)
    assert float(jnp.max(jnp.abs(met_nodms.emis[..., dms_idx]))) == 0.0
    assert MGEMIS_DMS_CONV == 2.78e-12
