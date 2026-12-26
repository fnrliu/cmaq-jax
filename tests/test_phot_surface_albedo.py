"""Tests for CMAQ spectral photolysis surface albedo (PHOTOLYSIS_ALBEDO.F port)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    PhotMet3D,
    State3D,
    resolve_phot_surface_albedo_mode,
    run_3d_hour,
    run_hourly_adjoint,
)
from cmaq_jax.io_cmaq import load_grid_bundle, save_grid_bundle
from cmaq_jax.phot import (
    CMAQ_PI,
    compute_phot_surface_albedo,
    phot_3d_step,
    solar_geometry,
)
from cmaq_jax.phot_data import (
    collapse_lufrac_to_albedo_ref,
    compute_scheme_max_albedo,
    detect_lufrac_scheme,
    get_albedo_scheme_map,
    load_csqy_data,
    load_optics_data,
)


def _hand_calc_single_cell(
    optics,
    lu_class_weights: list[tuple[int, float, float]],
    *,
    cos_sza: float,
    lat: float,
    lon: float,
    year: int,
    doy: int,
    utc_hr: float,
    snocov: float = 0.0,
    seaice: float = 0.0,
    scheme: str = "NLCD40",
) -> np.ndarray:
    """Direct scalar hand calculation from PHOTOLYSIS_ALBEDO.F lines 488-795.

    ``lu_class_weights`` is a list of ``(ref_idx_1based, fac, frac)``.
    """
    jyfreq = 2.0 * CMAQ_PI / (366.0 if (year % 4 == 0) else 365.0)
    currhr_lst = utc_hr + lon / 15.0
    phase = jyfreq * (doy + currhr_lst / 24.0 + 11.0)
    if lat < 0.0:
        phase += CMAQ_PI
    sea_mod = math.cos(phase)
    if sea_mod >= 0.0:
        mscale = 0.5 * (1.0 + math.sqrt(sea_mod))
    else:
        mscale = 0.5 * (1.0 - math.sqrt(abs(sea_mod)))

    snow_free = max(1.0 - snocov, 0.0)
    ice_free = max(1.0 - seaice, 0.0)
    n_wl = optics.n_wl
    ref_alb = np.asarray(optics.landuse_albedo_ref, dtype=np.float64)
    zc = np.asarray(optics.zenith_coeff, dtype=np.float64)
    sc = np.asarray(optics.season_coeff, dtype=np.float64)
    sn = np.asarray(optics.snow_coeff, dtype=np.float64)
    max_alb = compute_scheme_max_albedo(optics, scheme)

    i_ocean_1 = optics.index_ocean_ref + 1  # 17
    i_ice_0 = optics.index_sea_ice  # 19

    water_frac = sum(frac for (ref1, _, frac) in lu_class_weights if ref1 == i_ocean_1)

    out = np.zeros((n_wl,), dtype=np.float64)
    for iw in range(n_wl):
        alb_land = 0.0
        alb_water = 0.0
        for ref1, fac, frac in lu_class_weights:
            if ref1 < 1 or fac == 0.0 or frac == 0.0:
                continue
            r0 = ref1 - 1
            ann = fac * frac * ref_alb[r0, iw]
            if cos_sza <= 0.0:
                zf_raw = max(0.8, 1.0 + zc[r0])
            else:
                zf_raw = max(0.8, (1.0 + zc[r0]) / (1.0 + 2.0 * cos_sza * zc[r0]))
            if ref1 == i_ocean_1:
                alb_water += (zf_raw * ice_free) * ann
            else:
                sf_land = 1.0 / (1.0 + mscale * (sc[r0] - 1.0))
                zf_land = zf_raw * sf_land
                alb_land += zf_land * (snow_free * ann + snocov * sn[r0] * ann)

        if cos_sza <= 0.0:
            zf_ice = max(0.8, 1.0 + zc[i_ice_0])
        else:
            zf_ice = max(0.8, (1.0 + zc[i_ice_0]) / (1.0 + 2.0 * cos_sza * zc[i_ice_0]))
        alb_ice = (
            zf_ice
            * (seaice * water_frac)
            * (snow_free * ref_alb[i_ice_0, iw] + snocov * sn[i_ice_0] * ref_alb[i_ice_0, iw])
        )
        out[iw] = min(max_alb[iw], alb_land + alb_water + alb_ice)
    return out


def test_phot_optics_parses_all_four_scheme_maps():
    optics = load_optics_data()
    assert optics.index_grassland_ref == 9
    assert optics.index_ocean_ref == 16
    assert optics.index_sea_ice == 19
    assert len(optics.albmap_nlcd50) == 50
    assert len(optics.albmap_usgs24) == 24
    assert len(optics.albmap_modis) == 33
    assert len(optics.albmap_nlcd40) == 40
    # Spot-check PHOT_OPTICS.dat entries
    assert optics.albmap_nlcd40[20] == 17 and optics.albfac_nlcd40[20] == pytest.approx(1.0)  # 21 Open Water
    assert optics.albmap_nlcd40[27] == 4 and optics.albfac_nlcd40[27] == pytest.approx(0.938)  # 28 Deciduous Forest
    assert optics.albmap_nlcd40[37] == 12 and optics.albfac_nlcd40[37] == pytest.approx(1.176)  # 38 Cultivated Crops
    assert optics.albmap_nlcd50[28] == 17 and optics.albfac_nlcd50[28] == pytest.approx(1.250)  # 29 Palustrine Aquatic Bed
    assert optics.albmap_modis[20] == -1 and optics.albfac_modis[20] == pytest.approx(0.0)  # 21 unassigned
    assert optics.albmap_usgs24[2] == 12 and optics.albfac_usgs24[2] == pytest.approx(1.059)  # 3 Irrigated Cropland
    assert detect_lufrac_scheme(40, filedesc="LAND USE CLASSIFICATION: NLCD40") == "NLCD40"
    assert detect_lufrac_scheme(50, dluse_desc="NLCD-MODIS 50") == "NLCD50"
    assert detect_lufrac_scheme(24, filedesc="USGS24") == "USGS24"
    assert detect_lufrac_scheme(33, filedesc="MODIS NOAH") == "MODIS"
    assert detect_lufrac_scheme(20, filedesc="MODIS") == "MODIS20"


@pytest.mark.parametrize(
    "case_name,nlcd40_classes,cos_sza,lat,lon,year,doy,utc_hr,snocov,seaice",
    [
        # One-class NLCD40 cells (1-based class index, fraction)
        ("water_summer_high_sun", [(21, 1.0)], 0.92, 33.75, -84.39, 2022, 182, 17.5, 0.0, 0.0),
        ("water_low_sun", [(21, 1.0)], 0.05, 33.75, -84.39, 2022, 182, 11.5, 0.0, 0.0),
        ("water_night_cos_neg", [(21, 1.0)], -0.30, 33.75, -84.39, 2022, 182, 3.0, 0.0, 0.0),
        ("deciduous_forest_summer", [(28, 1.0)], 0.85, 35.0, -82.0, 2022, 182, 17.0, 0.0, 0.0),
        ("deciduous_forest_winter", [(28, 1.0)], 0.45, 35.0, -82.0, 2022, 15, 17.0, 0.0, 0.0),
        ("deciduous_forest_south_hem", [(28, 1.0)], 0.85, -35.0, 145.0, 2022, 182, 2.0, 0.0, 0.0),
        ("urban_high_intensity", [(26, 1.0)], 0.90, 33.75, -84.39, 2022, 182, 17.5, 0.0, 0.0),
        ("cultivated_crops_zenith_floor", [(38, 1.0)], 0.99, 25.0, -80.0, 2022, 182, 17.0, 0.0, 0.0),
        # Mixed land + water cell
        (
            "mixed_land_water_summer",
            [(21, 0.25), (28, 0.35), (24, 0.20), (38, 0.20)],
            0.78,
            34.0,
            -81.0,
            2022,
            182,
            16.5,
            0.0,
            0.0,
        ),
        # Snow over crops -> tests snow amplification & MAXIMUM_ALBEDO cap
        ("crops_full_snow_winter_cap", [(38, 1.0)], 0.35, 42.0, -88.0, 2024, 15, 18.0, 1.0, 0.0),
        # Partial snow over mixed land + water (water ignores snow!)
        (
            "mixed_partial_snow",
            [(21, 0.40), (28, 0.30), (38, 0.30)],
            0.40,
            42.0,
            -88.0,
            2022,
            30,
            17.0,
            0.60,
            0.0,
        ),
        # Sea ice + snow over coastal mixed cell
        (
            "coastal_seaice_and_snow",
            [(21, 0.70), (28, 0.30)],
            0.25,
            65.0,
            -150.0,
            2024,
            45,
            21.0,
            0.50,
            0.80,
        ),
    ],
)
def test_surface_albedo_matches_fortran_hand_calculation(
    case_name,
    nlcd40_classes,
    cos_sza,
    lat,
    lon,
    year,
    doy,
    utc_hr,
    snocov,
    seaice,
):
    optics = load_optics_data()
    albmap, albfac = get_albedo_scheme_map(optics, "NLCD40")

    lu = np.zeros((1, 1, 40), dtype=np.float64)
    hand_entries = []
    for cls_1based, frac in nlcd40_classes:
        lu[0, 0, cls_1based - 1] = frac
        hand_entries.append((albmap[cls_1based - 1], albfac[cls_1based - 1], frac))

    w_ref, scheme = collapse_lufrac_to_albedo_ref(lu, optics, scheme="NLCD40")
    assert scheme == "NLCD40"

    got = np.asarray(
        compute_phot_surface_albedo(
            optics,
            jnp.asarray(w_ref),
            jnp.asarray([[cos_sza]], dtype=jnp.float64),
            jnp.asarray([[lat]], dtype=jnp.float64),
            jnp.asarray([[lon]], dtype=jnp.float64),
            year,
            doy,
            utc_hr,
            snocov=jnp.asarray([[snocov]], dtype=jnp.float64),
            seaice=jnp.asarray([[seaice]], dtype=jnp.float64),
            scheme="NLCD40",
        )
    )[0, 0]
    expected = _hand_calc_single_cell(
        optics,
        hand_entries,
        cos_sza=cos_sza,
        lat=lat,
        lon=lon,
        year=year,
        doy=doy,
        utc_hr=utc_hr,
        snocov=snocov,
        seaice=seaice,
        scheme="NLCD40",
    )
    np.testing.assert_allclose(got, expected, rtol=1.0e-14, atol=1.0e-15, err_msg=case_name)


def test_zenith_floor_and_maximum_albedo_cap_explicit():
    optics = load_optics_data()
    # Class 18 TUNDRA has zenith_coeff = 0.58; at cos_sza = 1.0, (1 + 0.58)/(1 + 2*0.58) = 0.73148 < 0.8
    w_ref = np.zeros((20,), dtype=np.float64)
    w_ref[17] = 1.0  # 1-based 18 Tundra
    # Check summer solstice (mscale=0 -> sfactor=1): day 172 at lon=0, lat=45 -> phase ~ pi -> sea_mod ~ -1 -> mscale ~ 0
    alb_high = np.asarray(
        compute_phot_surface_albedo(
            optics,
            jnp.asarray(w_ref),
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(45.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            2022,
            172,
            0.0,
            scheme="NLCD40",
        )
    )
    alb_mid = np.asarray(
        compute_phot_surface_albedo(
            optics,
            jnp.asarray(w_ref),
            jnp.asarray(0.95, dtype=jnp.float64),
            jnp.asarray(45.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            2022,
            172,
            0.0,
            scheme="NLCD40",
        )
    )
    # Both hit the 0.8 zenith floor -> identical albedo
    np.testing.assert_allclose(alb_high, alb_mid, rtol=1.0e-14, atol=1.0e-15)

    # Full snow on crops (snow_coeff = 26.5) must cap at MAXIMUM_ALBEDO
    w_crop = np.zeros((20,), dtype=np.float64)
    w_crop[11] = 1.176  # NLCD40 class 38 Cultivated Crops
    alb_snow = np.asarray(
        compute_phot_surface_albedo(
            optics,
            jnp.asarray(w_crop),
            jnp.asarray(0.2, dtype=jnp.float64),
            jnp.asarray(40.0, dtype=jnp.float64),
            jnp.asarray(-85.0, dtype=jnp.float64),
            2022,
            15,
            17.0,
            snocov=1.0,
            scheme="NLCD40",
        )
    )
    max_alb = compute_scheme_max_albedo(optics, "NLCD40")
    assert np.all(alb_snow <= max_alb + 1.0e-15)
    assert np.isclose(alb_snow[-1], max_alb[-1], rtol=1.0e-14)


def test_nlcd50_water_frac_differs_from_scaled_water_weight():
    """NLCD50 class 29 (Palustrine Aquatic Bed) has FAC=1.25; water_frac must use unscaled LUFRAC."""
    optics = load_optics_data()
    lu = np.zeros((1, 1, 50), dtype=np.float64)
    lu[0, 0, 28] = 0.8  # class 29: INDEX_ALBREF=17, FAC=1.25 -> weight = 1.0, water_frac = 0.8
    lu[0, 0, 8] = 0.2  # class 9: Deciduous Forest, INDEX_ALBREF=4, FAC=0.938
    w_ref, scheme = collapse_lufrac_to_albedo_ref(lu, optics, scheme="NLCD50")
    assert scheme == "NLCD50"
    assert w_ref[16, 0, 0] == pytest.approx(1.0)

    got = np.asarray(
        compute_phot_surface_albedo(
            optics,
            jnp.asarray(w_ref),
            jnp.asarray([[0.4]], dtype=jnp.float64),
            jnp.asarray([[60.0]], dtype=jnp.float64),
            jnp.asarray([[-140.0]], dtype=jnp.float64),
            2022,
            40,
            20.0,
            snocov=jnp.asarray([[0.5]], dtype=jnp.float64),
            seaice=jnp.asarray([[0.75]], dtype=jnp.float64),
            water_frac=jnp.asarray([[0.8]], dtype=jnp.float64),
            scheme="NLCD50",
        )
    )[0, 0]
    expected = _hand_calc_single_cell(
        optics,
        [(17, 1.25, 0.8), (4, 0.938, 0.2)],
        cos_sza=0.4,
        lat=60.0,
        lon=-140.0,
        year=2022,
        doy=40,
        utc_hr=20.0,
        snocov=0.5,
        seaice=0.75,
        scheme="NLCD50",
    )
    np.testing.assert_allclose(got, expected, rtol=1.0e-14, atol=1.0e-15)


def test_surface_albedo_finite_derivatives_including_equinox_and_night():
    """Gradients w.r.t. cos_sza, utc_hr, snocov, seaice, and alb_ref_weights must be finite everywhere."""
    optics = load_optics_data()
    w_ref = np.zeros((20, 2, 2), dtype=np.float64)
    w_ref[3, 0, 0] = 0.938  # deciduous forest
    w_ref[16, 0, 1] = 1.0  # ocean
    w_ref[11, 1, 0] = 1.176  # crops
    w_ref[12, 1, 1] = 0.6  # urban
    w_ref[16, 1, 1] = 0.4  # water

    # Exact equinox where phase = pi/2 -> cos(phase) == 0.0 -> tests sqrt(|sea_mod|) AD guard
    doy_eq = 365.0 / 4.0 - 11.0  # exact phase = pi/2 at lon=0, utc_hr=0
    lat = jnp.array([[35.0, 35.0], [-35.0, 0.0]], dtype=jnp.float64)
    lon = jnp.array([[0.0, 0.0], [0.0, 0.0]], dtype=jnp.float64)

    def _loss(w_r, cos_z, utc_h, sn, si):
        alb = compute_phot_surface_albedo(
            optics,
            w_r,
            cos_z,
            lat,
            lon,
            2022.0,
            doy_eq,
            utc_h,
            snocov=sn,
            seaice=si,
            scheme="NLCD40",
        )
        return jnp.sum(alb * alb)

    cos_z0 = jnp.array([[0.8, 0.0], [-0.2, 0.99]], dtype=jnp.float64)
    sn0 = jnp.array([[0.0, 0.5], [1.0, 0.2]], dtype=jnp.float64)
    si0 = jnp.array([[0.0, 0.0], [0.5, 1.0]], dtype=jnp.float64)
    grads = jax.grad(_loss, argnums=(0, 1, 2, 3, 4))(
        jnp.asarray(w_ref), cos_z0, jnp.asarray(0.0, dtype=jnp.float64), sn0, si0
    )
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))

    # Central FD check at smooth interior point
    cos_s = jnp.array([[0.65, 0.45], [0.35, 0.55]], dtype=jnp.float64)
    sn_s = jnp.array([[0.1, 0.2], [0.3, 0.15]], dtype=jnp.float64)
    si_s = jnp.array([[0.0, 0.25], [0.0, 0.4]], dtype=jnp.float64)
    g_cos, g_sn, g_si = jax.grad(
        lambda c, s, i: jnp.sum(
            compute_phot_surface_albedo(
                optics, jnp.asarray(w_ref), c, lat, lon, 2022.0, 182.0, 17.5, snocov=s, seaice=i
            )
        ),
        argnums=(0, 1, 2),
    )(cos_s, sn_s, si_s)
    eps = 1.0e-6
    for idx_arg, (arr0, g_ad) in enumerate(((cos_s, g_cos), (sn_s, g_sn), (si_s, g_si))):
        def _f(x):
            args = [cos_s, sn_s, si_s]
            args[idx_arg] = x
            return float(
                jnp.sum(
                    compute_phot_surface_albedo(
                        optics,
                        jnp.asarray(w_ref),
                        args[0],
                        lat,
                        lon,
                        2022.0,
                        182.0,
                        17.5,
                        snocov=args[1],
                        seaice=args[2],
                    )
                )
            )

        v = np.ones_like(np.asarray(arr0))
        fd = (_f(arr0 + eps * v) - _f(arr0 - eps * v)) / (2.0 * eps)
        ad = float(jnp.sum(g_ad))
        assert np.isclose(ad, fd, rtol=1.0e-7, atol=1.0e-9)


def test_resolve_phot_surface_albedo_mode_and_warning(capsys):
    ny, nx = 2, 2
    grid_bare = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.linspace(1.0, 0.0, 4),
        lat=jnp.full((ny, nx), 33.75),
        lon=jnp.full((ny, nx), -84.39),
    )
    met_dummy = Met3D(
        rhoj=jnp.ones((3, ny, nx)),
        u=jnp.zeros((3, ny, nx + 1)),
        v=jnp.zeros((3, ny + 1, nx)),
        bcon=None,
        zf=jnp.ones((3, ny, nx)),
        zh=jnp.ones((3, ny, nx)),
        kz=jnp.ones((3, ny, nx)),
        pbl=jnp.full((ny, nx), 500.0),
        hol=jnp.zeros((ny, nx)),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        temp=jnp.full((3, ny, nx), 295.0),
        pres=jnp.ones((3, ny, nx)),
        h2o=jnp.full((3, ny, nx), 1.0e4),
        rj=None,
        het=jnp.zeros((3, ny, nx, 1)),
        seawater=jnp.zeros((3, ny, nx)),
        lsunlight=jnp.ones((3, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, 1)),
        emis=jnp.zeros((ny, nx, 1)),
        solar_jdate=jnp.asarray(2022182, dtype=jnp.int32),
        solar_jtime=jnp.asarray(170000, dtype=jnp.int32),
    )

    # false -> off without warning
    assert resolve_phot_surface_albedo_mode(False, grid_bare, met_dummy) == (False, "fixed")
    assert capsys.readouterr().out == ""

    # auto without phot_alb_ref -> off WITH clear WARNING
    assert resolve_phot_surface_albedo_mode("auto", grid_bare, met_dummy) == (False, "fixed")
    out = capsys.readouterr().out
    assert "WARNING:" in out and "phot_alb_ref" in out

    # true without phot_alb_ref -> raises ValueError
    with pytest.raises(ValueError, match="phot_alb_ref"):
        resolve_phot_surface_albedo_mode(True, grid_bare, met_dummy)

    # With phot_alb_ref -> auto and true both enable
    grid_ok = replace(
        grid_bare,
        phot_alb_ref=jnp.zeros((20, ny, nx), dtype=jnp.float64),
        phot_alb_scheme="NLCD40",
    )
    assert resolve_phot_surface_albedo_mode("auto", grid_ok, met_dummy) == (True, "lufrac:NLCD40")
    assert resolve_phot_surface_albedo_mode(True, grid_ok, met_dummy) == (True, "lufrac:NLCD40")


def test_grid_bundle_roundtrip_and_patch_script_preserves_originals(tmp_path: Path):
    from tools.add_phot_albedo_to_bundle import add_phot_albedo_to_bundle

    ny, nx = 3, 4
    grid0 = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.linspace(1.0, 0.0, 4),
        lat=jnp.full((ny, nx), 33.75),
        lon=jnp.full((ny, nx), -84.39),
    )
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    save_grid_bundle(
        bdir / "grid.npz",
        grid0,
        lat=np.full((ny, nx), 33.75, dtype=np.float32),
        lon=np.full((ny, nx), -84.39, dtype=np.float32),
    )
    orig_manifest_text = (
        "CMAQ-JAX BUNDLE MANIFEST\n"
        "  Inline photolysis    : True (on_disk_rj=False, PhotMet3D=True)\n"
    )
    (bdir / "BUNDLE_MANIFEST.txt").write_text(orig_manifest_text, encoding="utf-8")
    orig_grid_bytes = (bdir / "grid.npz").read_bytes()

    # Create synthetic NLCD40 LUFRAC_CRO NetCDF
    lu_path = tmp_path / "LUFRAC_CRO.nc"
    with netCDF4.Dataset(lu_path, "w") as ds:
        ds.FILEDESC = "LAND USE CLASSIFICATION: NLCD40"
        ds.createDimension("TSTEP", 1)
        ds.createDimension("LAY", 40)
        ds.createDimension("ROW", ny)
        ds.createDimension("COL", nx)
        v = ds.createVariable("LUFRAC", "f4", ("TSTEP", "LAY", "ROW", "COL"))
        arr = np.zeros((1, 40, ny, nx), dtype=np.float32)
        arr[0, 20, :, :2] = 1.0  # Open Water
        arr[0, 27, :, 2:] = 1.0  # Deciduous Forest
        v[:] = arr

    # Refuses to overwrite original grid.npz or BUNDLE_MANIFEST.txt
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        add_phot_albedo_to_bundle(bdir, lu_path, grid_out_name="grid.npz")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        add_phot_albedo_to_bundle(bdir, lu_path, manifest_out_name="BUNDLE_MANIFEST.txt")

    res = add_phot_albedo_to_bundle(bdir, lu_path)
    assert res["scheme"] == "NLCD40"
    assert (bdir / "grid.npz").read_bytes() == orig_grid_bytes
    assert (bdir / "BUNDLE_MANIFEST.txt").read_text(encoding="utf-8") == orig_manifest_text

    grid_new, extras_new = load_grid_bundle(bdir / "grid_with_albedo.npz")
    assert grid_new.phot_alb_scheme == "NLCD40"
    assert grid_new.phot_alb_ref is not None
    assert grid_new.phot_alb_ref.shape == (20, ny, nx)
    np.testing.assert_allclose(np.asarray(grid_new.phot_alb_ref[16, :, :2]), 1.0)
    np.testing.assert_allclose(np.asarray(grid_new.phot_alb_ref[3, :, 2:]), 0.938, rtol=1e-6)
    assert "phot_alb_scheme=NLCD40" in (bdir / "BUNDLE_MANIFEST_with_albedo.txt").read_text(encoding="utf-8")


def test_checkpoint_reuse_refuses_phot_surface_albedo_mismatch(tmp_path: Path):
    """Forward checkpoints built with a different phot_surface_albedo setting (or absent key) must be rejected."""
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    nz, ny, nx = 2, 2, 2
    n_spc = model.ktab.n_species
    n_phot = len(model.mech.photab)
    n_het = len(model.mech.hetero)
    spc = {name: i for i, name in enumerate(model.mech.species)}
    o3_idx = spc["O3"]
    no2_idx = spc["NO2"]

    conc0 = jnp.full((nz, ny, nx, n_spc), 1.0e-3, dtype=jnp.float64)
    state0 = State3D.from_conc(conc0)
    w_ref = np.zeros((20, ny, nx), dtype=np.float64)
    w_ref[3] = 0.938  # deciduous forest
    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.array([1.0, 0.5, 0.0], dtype=jnp.float64),
        lat=jnp.full((ny, nx), 33.75, dtype=jnp.float64),
        lon=jnp.full((ny, nx), -84.39, dtype=jnp.float64),
        phot_alb_ref=jnp.asarray(w_ref, dtype=jnp.float64),
        phot_alb_scheme="NLCD40",
    )
    cos_sza, _, rsqd, lsun = solar_geometry(2022, 182, 17.0, grid.lat, grid.lon)
    zf = jnp.broadcast_to(jnp.array([50.0, 200.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(jnp.array([25.0, 125.0], dtype=jnp.float64)[:, None, None], (nz, ny, nx))
    met = Met3D(
        rhoj=jnp.full((nz, ny, nx), 5000.0, dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=jnp.full((nz, ny, nx), 5.0, dtype=jnp.float64).at[-1].set(0.0),
        pbl=jnp.full((ny, nx), 150.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -1.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        temp=jnp.full((nz, ny, nx), 298.0, dtype=jnp.float64),
        pres=jnp.full((nz, ny, nx), 0.99, dtype=jnp.float64),
        h2o=jnp.full((nz, ny, nx), 1.5e4, dtype=jnp.float64),
        rj=jnp.zeros((nz, ny, nx, n_phot), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, n_het), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.broadcast_to(lsun[None, :, :], (nz, ny, nx)),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        phot_met=PhotMet3D(cos_sza=cos_sza, rsqd=rsqd),
        solar_jdate=jnp.asarray(2022182, dtype=jnp.int32),
        solar_jtime=jnp.asarray(170000, dtype=jnp.int32),
    )

    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()

    def _make_step(use_alb: bool):
        def _step(st, u_ctrl):
            return run_3d_hour(
                model.rtab,
                model.ktab,
                st,
                replace(met, emis=met.emis + u_ctrl),
                grid,
                met_end=met,
                n_steps=1,
                dt_sec=60.0,
                phot_table=phot_table,
                optics_table=optics_table,
                o3_idx=o3_idx,
                no2_idx=no2_idx,
                enable_inline_phot=True,
                solar_per_step=True,
                phot_surface_albedo=use_alb,
            )

        return _step

    u0 = [jnp.zeros((ny, nx, n_spc), dtype=jnp.float64)]
    fwd_dir = tmp_path / "fwd_ckpt"

    # Build legacy checkpoint without phot_surface_albedo key (counts as False)
    run_hourly_adjoint(
        _make_step(False),
        state0,
        u0,
        n_hours=1,
        terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
        checkpoint_dir=fwd_dir,
        checkpoint_meta={"solar_per_step": True},
        jit_hour=False,
    )

    # Reusing legacy checkpoint with phot_surface_albedo=True must fail
    with pytest.raises(ValueError, match="phot_surface_albedo"):
        run_hourly_adjoint(
            _make_step(True),
            state0,
            u0,
            n_hours=1,
            terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
            reuse_forward_dir=fwd_dir,
            checkpoint_meta={"solar_per_step": True, "phot_surface_albedo": True},
            jit_hour=False,
        )

    # Reusing with phot_surface_albedo=False succeeds
    res_ok = run_hourly_adjoint(
        _make_step(False),
        state0,
        u0,
        n_hours=1,
        terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
        reuse_forward_dir=fwd_dir,
        checkpoint_meta={"solar_per_step": True, "phot_surface_albedo": False},
        jit_hour=False,
    )
    assert np.isfinite(float(res_ok.loss))

    # Build checkpoint with phot_surface_albedo=True; reusing with False must fail
    fwd_dir_on = tmp_path / "fwd_ckpt_on"
    run_hourly_adjoint(
        _make_step(True),
        state0,
        u0,
        n_hours=1,
        terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
        checkpoint_dir=fwd_dir_on,
        checkpoint_meta={"solar_per_step": True, "phot_surface_albedo": True},
        jit_hour=False,
    )
    with pytest.raises(ValueError, match="phot_surface_albedo"):
        run_hourly_adjoint(
            _make_step(False),
            state0,
            u0,
            n_hours=1,
            terminal_loss_fn=lambda s: jnp.sum(s.conc[..., o3_idx]),
            reuse_forward_dir=fwd_dir_on,
            checkpoint_meta={"solar_per_step": True, "phot_surface_albedo": False},
            jit_hour=False,
        )
