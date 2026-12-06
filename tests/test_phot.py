"""Verification tests for differentiable inline photolysis (`phot_data.py`, `phot.py`).

Tests cover:
1. Table parsing (`PhotTable`, `OpticsTable`), `mech.photab` alignment, and JAX
   PyTree round-trip.
2. Exact forward parity against untouched CMAQ v6.0 Fortran (`reference/fortran_phot`)
   in both float64-promoted (`eval_phot`) and native float32 (`eval_phot_f32`) builds:
   - Solar geometry (`SOLEFM3`/`GETZEN2` via `UPDATE_SUN`).
   - `GET_CSQY` cross sections and density/pressure-adjusted quantum yields (all 32 CB6r5).
   - Clear-sky columns across SZAs (`20 deg`, `60 deg`, `83 deg`).
   - Cloudy columns (liquid, ice, mixed-phase, fractional overlap).
   - Aerosol-loaded columns (`tau_aero`, `ssa_aero`, `g_aero`).
   - High-SZA twilight / nighttime cutoff (`cos_sza <= cos(85 deg)` and `< 0`).
3. Reverse-mode AD (`jax.grad`) parity against centered finite differences w.r.t.
   O3, temperature, cloud liquid water (`lwc`), surface albedo, NO2, `cos_sza`,
   and aerosol optics.
4. Zero-NaN / finite gradient guards at night/twilight (`cos_sza <= cos(85 deg)`),
   zenith (`cos_sza = 1.0`), conservative scattering (`omega -> 1`), optically
   thin layers (`tau -> 0`), `gamma_2 = 0`, and resonance (`lambda ~ mu_2`).
5. Physics invariants and 3D `jax.vmap` (`phot_3d_step`) parity & `rates.py`
   integration.
"""

from __future__ import annotations

import os
import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.phot import (
    AIR_DENS_FACTOR,
    COS85,
    phot_3d_step,
    phot_column,
    solar_geometry,
    twostream_delta_eddington,
)
from cmaq_jax.phot_data import (
    DEFAULT_CSQY_PATH,
    DEFAULT_OPTICS_PATH,
    load_csqy_data,
    load_optics_data,
)
from cmaq_jax.rates import calc_rconst

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_PHOT_DIR = REPO_ROOT / "reference" / "fortran_phot"
EVAL_PHOT_F64 = FORTRAN_PHOT_DIR / "build" / "eval_phot"
EVAL_PHOT_F32 = FORTRAN_PHOT_DIR / "build" / "eval_phot_f32"


@pytest.fixture(scope="module")
def cb6r5_model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def phot_tables(cb6r5_model: CB6r5Model):
    pt = load_csqy_data(cb6r5_model.mech)
    ot = load_optics_data()
    return pt, ot


@pytest.fixture(scope="module")
def fortran_binaries() -> tuple[Path, Path]:
    if not (EVAL_PHOT_F64.exists() and EVAL_PHOT_F32.exists()):
        if not FORTRAN_PHOT_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(
            ["make", "-C", str(FORTRAN_PHOT_DIR)],
            check=True,
            capture_output=True,
            text=True,
        )
    assert EVAL_PHOT_F64.exists(), f"Missing {EVAL_PHOT_F64}"
    assert EVAL_PHOT_F32.exists(), f"Missing {EVAL_PHOT_F32}"
    return EVAL_PHOT_F64, EVAL_PHOT_F32


def _make_standard_column(nz: int = 12) -> dict[str, np.ndarray]:
    """Build a realistic tropospheric bottom-up column (0..15 km) for tests."""
    # Bottom-up layer-top heights zf [m] spanning 50 m to 15 km
    zf = np.geomspace(50.0, 15000.0, nz).astype(np.float64)
    zf_iface = np.concatenate([[0.0], zf])
    zh = 0.5 * (zf_iface[:-1] + zf_iface[1:])
    dz = zf_iface[1:] - zf_iface[:-1]

    # Standard atmosphere-like T [K] and P [atm]
    temp = np.maximum(216.65, 293.0 - 6.5e-3 * zh)
    pres = np.exp(-zh / 8000.0)
    dens = AIR_DENS_FACTOR * pres / temp  # [molec cm^-3]

    # Realistic O3 [ppmV] (40 ppb surface -> 120 ppb upper trop) and NO2 [ppmV]
    o3_ppm = 0.04 + 0.08 * (zh / 15000.0) ** 2
    no2_ppm = 0.015 * np.exp(-zh / 1500.0) + 1.0e-4

    return {
        "zf": zf,
        "zh": zh,
        "dz": dz,
        "temp": temp,
        "pres": pres,
        "dens": dens,
        "o3": o3_ppm,
        "no2": no2_ppm,
    }


def _run_fortran_phot(
    binary: Path,
    tmp_path: Path,
    *,
    col: dict[str, np.ndarray],
    albedo: np.ndarray,
    cos_sza: float = 0.7,
    rsqd: float = 1.0,
    zsfc: float = 100.0,
    total_o3_col: float = 300.0,
    min_strat_o3_frac: float = 0.55,
    lwc: np.ndarray | None = None,
    iwc: np.ndarray | None = None,
    cldfrac: np.ndarray | None = None,
    cloud_layering: bool = True,
    owater_frac: float = 0.0,
    seaice_frac: float = 0.0,
    snow_frac: float = 0.0,
    tau_aero: np.ndarray | None = None,
    ssa_aero: np.ndarray | None = None,
    g_aero: np.ndarray | None = None,
    use_solar_geom: bool = False,
    jdate: int = 2020172,
    jtime: int = 180000,
    lat: float = 35.0,
    lon: float = -80.0,
) -> dict[str, np.ndarray | float]:
    """Invoke untouched CMAQ Fortran photolysis driver via binary stream I/O."""
    nz = len(col["temp"])
    n_wl = len(albedo)
    n_phot = 32

    lwc_arr = np.zeros((nz,), dtype=np.float64) if lwc is None else np.asarray(lwc, dtype=np.float64)
    iwc_arr = np.zeros((nz,), dtype=np.float64) if iwc is None else np.asarray(iwc, dtype=np.float64)
    cf_arr = (
        np.zeros((nz,), dtype=np.float64)
        if cldfrac is None
        else np.asarray(cldfrac, dtype=np.float64)
    )

    dz = col["dz"]
    if tau_aero is None:
        aext = np.zeros((nz, n_wl), dtype=np.float64)
        ascat = np.zeros((nz, n_wl), dtype=np.float64)
        aasym = np.zeros((nz, n_wl), dtype=np.float64)
    else:
        ta = np.asarray(tau_aero, dtype=np.float64)
        sa = np.zeros_like(ta) if ssa_aero is None else np.asarray(ssa_aero, dtype=np.float64)
        ga = np.zeros_like(ta) if g_aero is None else np.asarray(g_aero, dtype=np.float64)
        aext = ta / dz[:, None]
        ascat = (ta * sa) / dz[:, None]
        aasym = ga

    o3_molec = col["o3"] * col["dens"] * 1.0e-6
    no2_molec = col["no2"] * col["dens"] * 1.0e-6

    in_file = tmp_path / "phot_in.bin"
    out_file = tmp_path / "phot_out.bin"

    with open(in_file, "wb") as f:
        f.write(
            struct.pack(
                "<5i2i",
                nz,
                n_wl,
                n_phot,
                1 if cloud_layering else 0,
                1 if use_solar_geom else 0,
                jdate,
                jtime,
            )
        )
        f.write(
            struct.pack(
                "<10d",
                lat,
                lon,
                zsfc,
                cos_sza,
                rsqd,
                total_o3_col,
                min_strat_o3_frac,
                owater_frac,
                seaice_frac,
                snow_frac,
            )
        )
        for arr in (
            col["temp"],
            col["pres"],
            col["dens"],
            col["zh"],
            col["zf"],
            o3_molec,
            no2_molec,
            lwc_arr,
            iwc_arr,
            cf_arr,
            albedo,
            aext,
            ascat,
            aasym,
        ):
            f.write(np.ascontiguousarray(arr, dtype="<f8").tobytes())

    env = os.environ.copy()
    env["CSQY_DATA"] = str(DEFAULT_CSQY_PATH)
    env["OPTICS_DATA"] = str(DEFAULT_OPTICS_PATH)
    subprocess.run([str(binary), str(in_file), str(out_file)], check=True, env=env)

    raw = out_file.read_bytes()
    off = 0

    def take(shape):
        nonlocal off
        count = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).reshape(shape).copy()
        off += 8 * count
        return arr

    coszen_used, rsqd_used = take((2,))
    rj = take((nz, n_phot))
    tau_tot = take((nz, n_wl))
    tau_cloud = take((nz, n_wl))
    tauc_aero = take((nz, n_wl))
    tauo3_top = take((n_wl,))
    tau_ray = take((n_wl,))
    csz = take((nz, n_wl, n_phot))
    qyz = take((nz, n_wl, n_phot))
    assert off == len(raw)

    return {
        "cos_sza": float(coszen_used),
        "rsqd": float(rsqd_used),
        "rj": rj,
        "tau_tot": tau_tot,
        "tau_cloud": tau_cloud,
        "tau_aero": tauc_aero,
        "tau_o3_top": tauo3_top,
        "tau_ray_top": tau_ray,
        "csz": csz,
        "qyz": qyz,
    }


# ---------------------------------------------------------------------------
# 1. Table parsing, PyTree registration, and mechanism alignment
# ---------------------------------------------------------------------------


def test_parse_tables_and_pytree_roundtrip(cb6r5_model: CB6r5Model, phot_tables):
    pt, ot = phot_tables
    assert pt.mechanism_name == "CB6R5_AE7_AQ"
    assert pt.n_phot == 32
    assert pt.n_wl == 7
    assert pt.n_temp == 6
    assert pt.n_temp_strat == 6
    assert pt.phot_names == cb6r5_model.mech.photab
    assert pt.cs_ref.shape == (6, 7, 32)
    assert pt.qy_ref.shape == (6, 7, 32)
    assert pt.xo3cs.shape == (6, 7)
    assert pt.srayl.shape == (7,)
    assert pt.idx_no2 == cb6r5_model.mech.photab_index["NO2_IUPAC10"]
    assert pt.idx_o3o3p == cb6r5_model.mech.photab_index["O3_O3P_IUPAC10"]
    assert pt.idx_o3o1d == cb6r5_model.mech.photab_index["O3_O1D_IUPAC10"]

    assert ot.n_wl == 7
    assert ot.n_refract == 16
    assert ot.n_radius_liquid == 58
    assert ot.n_diameter_ice == 46
    assert ot.n_landuse_ref == 20
    assert ot.liq_ext.shape == (58, 7)
    assert ot.ice_del.shape == (46, 7)
    assert ot.landuse_albedo_ref.shape == (20, 7)
    np.testing.assert_allclose(ot.wl_eff, pt.wl_eff, rtol=0, atol=1e-12)

    # PyTree flatten / unflatten roundtrip for both immutable dataclasses
    for tree in (pt, ot):
        leaves, treedef = jax.tree_util.tree_flatten(tree)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert rebuilt.n_wl == tree.n_wl
        for a, b in zip(leaves, jax.tree_util.tree_leaves(rebuilt)):
            np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# 2. Fortran parity (f64 and f32): solar geometry, clear-sky, cloudy,
#    aerosols, and high-SZA / nighttime columns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "jdate,jtime,lat,lon",
    [
        (2020172, 180000, 35.0, -80.0),  # Summer solstice midday US East
        (2020355, 163000, 40.5, -105.0),  # Winter solstice morning Mountain
        (2020080, 120000, 0.0, 0.0),  # Equinox equatorial zenith
        (2020172, 40000, 35.0, -80.0),  # Nighttime
    ],
)
def test_solar_geometry_fortran_parity(
    phot_tables, fortran_binaries, tmp_path, jdate, jtime, lat, lon
):
    f64_bin, f32_bin = fortran_binaries
    pt, ot = phot_tables
    col = _make_standard_column(nz=6)
    alb = np.asarray(ot.default_alb)

    year = jdate // 1000
    doy = jdate % 1000
    hh = jtime // 10000
    mm = (jtime // 100) % 100
    ss = jtime % 100
    utc_hour = hh + mm / 60.0 + ss / 3600.0

    cos_jax, sin_jax, rsqd_jax, _ = solar_geometry(year, doy, utc_hour, lat, lon)

    ref_f64 = _run_fortran_phot(
        f64_bin, tmp_path, col=col, albedo=alb, use_solar_geom=True,
        jdate=jdate, jtime=jtime, lat=lat, lon=lon,
    )
    ref_f32 = _run_fortran_phot(
        f32_bin, tmp_path, col=col, albedo=alb, use_solar_geom=True,
        jdate=jdate, jtime=jtime, lat=lat, lon=lon,
    )

    # Untouched CMAQ SOLEFM3 has explicit REAL(ATAN(...), 4) (~6e-8 float32 truncation)
    np.testing.assert_allclose(float(cos_jax), ref_f64["cos_sza"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(float(rsqd_jax), ref_f64["rsqd"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(cos_jax), ref_f32["cos_sza"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(rsqd_jax), ref_f32["rsqd"], rtol=1e-5, atol=1e-5)
    assert np.isfinite(float(sin_jax))


@pytest.mark.parametrize("sza_deg", [20.0, 60.0, 83.0])
def test_clear_sky_fortran_parity(phot_tables, fortran_binaries, tmp_path, sza_deg):
    f64_bin, f32_bin = fortran_binaries
    pt, ot = phot_tables
    col = _make_standard_column(nz=12)
    alb = np.array([0.05, 0.05, 0.05, 0.06, 0.07, 0.08, 0.15], dtype=np.float64)
    cos_sza = float(np.cos(np.deg2rad(sza_deg)))
    rsqd = 1.016

    diag = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        cos_sza, rsqd, zsfc=120.0, total_o3_col=310.0, albedo=alb,
        air_dens=col["dens"], return_diagnostics=True,
    )

    ref_f64 = _run_fortran_phot(
        f64_bin, tmp_path, col=col, albedo=alb, cos_sza=cos_sza, rsqd=rsqd,
        zsfc=120.0, total_o3_col=310.0,
    )
    ref_f32 = _run_fortran_phot(
        f32_bin, tmp_path, col=col, albedo=alb, cos_sza=cos_sza, rsqd=rsqd,
        zsfc=120.0, total_o3_col=310.0,
    )

    # Exact float64 parity for CS/QY (all 32 reactions incl. density/pressure adjustments)
    from cmaq_jax.phot import interp_csqy

    csz_jax, qyz_jax = interp_csqy(pt, col["temp"], col["dens"])
    np.testing.assert_allclose(csz_jax, ref_f64["csz"], rtol=1e-12, atol=1e-35)
    np.testing.assert_allclose(qyz_jax, ref_f64["qyz"], rtol=1e-12, atol=1e-14)

    # Untouched CMAQ SLANTPATH2/SLANTPATHTOP have explicit REAL(GB - GA, 4) (~6e-8 truncation)
    np.testing.assert_allclose(diag.rj, ref_f64["rj"], rtol=1e-7, atol=1e-14)
    np.testing.assert_allclose(diag.tau_tot, ref_f64["tau_tot"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(diag.tau_o3_top, ref_f64["tau_o3_top"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(diag.tau_ray_top, ref_f64["tau_ray_top"], rtol=1e-12, atol=1e-14)

    # Native CMAQ float32 parity
    np.testing.assert_allclose(diag.rj, ref_f32["rj"], rtol=2e-5, atol=1e-9)
    np.testing.assert_allclose(diag.tau_tot, ref_f32["tau_tot"], rtol=2e-5, atol=1e-7)


def test_cloudy_mixed_phase_fortran_parity(phot_tables, fortran_binaries, tmp_path):
    """Verify Fortran parity for liquid + ice clouds with fractional cloud layering."""
    f64_bin, f32_bin = fortran_binaries
    pt, ot = phot_tables
    col = _make_standard_column(nz=12)
    alb = np.asarray(ot.default_alb)
    cos_sza = 0.75
    rsqd = 0.99

    # Low/mid liquid cloud (layers 3..5) and upper tropospheric ice cloud (layers 8..10)
    lwc = np.zeros((12,), dtype=np.float64)
    iwc = np.zeros((12,), dtype=np.float64)
    cldfrac = np.zeros((12,), dtype=np.float64)
    lwc[3:6] = [0.25, 0.60, 0.35]
    iwc[8:11] = [0.05, 0.12, 0.04]
    cldfrac[3:6] = [0.6, 0.9, 0.7]
    cldfrac[8:11] = [0.4, 0.8, 0.5]

    diag = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        cos_sza, rsqd, zsfc=50.0, total_o3_col=295.0, albedo=alb,
        lwc=lwc, iwc=iwc, cldfrac=cldfrac, cloud_layering=True,
        owater_frac=0.2, seaice_frac=0.0, snow_frac=0.1,
        air_dens=col["dens"], return_diagnostics=True,
    )

    ref_f64 = _run_fortran_phot(
        f64_bin, tmp_path, col=col, albedo=alb, cos_sza=cos_sza, rsqd=rsqd,
        zsfc=50.0, total_o3_col=295.0,
        lwc=lwc, iwc=iwc, cldfrac=cldfrac, cloud_layering=True,
        owater_frac=0.2, seaice_frac=0.0, snow_frac=0.1,
    )
    ref_f32 = _run_fortran_phot(
        f32_bin, tmp_path, col=col, albedo=alb, cos_sza=cos_sza, rsqd=rsqd,
        zsfc=50.0, total_o3_col=295.0,
        lwc=lwc, iwc=iwc, cldfrac=cldfrac, cloud_layering=True,
        owater_frac=0.2, seaice_frac=0.0, snow_frac=0.1,
    )

    np.testing.assert_allclose(diag.rj, ref_f64["rj"], rtol=1e-7, atol=1e-14)
    np.testing.assert_allclose(diag.tau_cloud, ref_f64["tau_cloud"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(diag.tau_tot, ref_f64["tau_tot"], rtol=1e-12, atol=1e-14)

    # Native CMAQ float32 loses precision in (1 - om_cloud) and (REARTH + z)
    np.testing.assert_allclose(diag.rj, ref_f32["rj"], rtol=2e-4, atol=1e-9)
    np.testing.assert_allclose(diag.tau_cloud, ref_f32["tau_cloud"], rtol=5e-5, atol=1e-7)


def test_aerosol_loaded_fortran_parity(phot_tables, fortran_binaries, tmp_path):
    """Verify optional aerosol inputs (tau_aero, ssa_aero, g_aero) match CMAQ NEW_OPTICS."""
    f64_bin, f32_bin = fortran_binaries
    pt, ot = phot_tables
    col = _make_standard_column(nz=10)
    alb = np.asarray(ot.default_alb)
    cos_sza = 0.65

    # Polluted boundary-layer aerosol profile with wavelength-dependent AOD
    wl_scale = (550.0 / np.asarray(pt.wl_eff)) ** 1.3
    layer_aod_550 = np.array([0.12, 0.10, 0.08, 0.05, 0.03, 0.01, 0.005, 0.002, 0.001, 0.0005])
    tau_aero = layer_aod_550[:, None] * wl_scale[None, :]
    ssa_aero = np.full((10, 7), 0.90, dtype=np.float64)
    g_aero = np.full((10, 7), 0.68, dtype=np.float64)

    diag = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        cos_sza, zsfc=0.0, albedo=alb, tau_aero=tau_aero, ssa_aero=ssa_aero, g_aero=g_aero,
        air_dens=col["dens"], return_diagnostics=True,
    )
    ref_f64 = _run_fortran_phot(
        f64_bin, tmp_path, col=col, albedo=alb, cos_sza=cos_sza, zsfc=0.0,
        tau_aero=tau_aero, ssa_aero=ssa_aero, g_aero=g_aero,
    )
    ref_f32 = _run_fortran_phot(
        f32_bin, tmp_path, col=col, albedo=alb, cos_sza=cos_sza, zsfc=0.0,
        tau_aero=tau_aero, ssa_aero=ssa_aero, g_aero=g_aero,
    )

    np.testing.assert_allclose(diag.rj, ref_f64["rj"], rtol=1e-7, atol=1e-14)
    np.testing.assert_allclose(diag.tau_aero, ref_f64["tau_aero"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(diag.rj, ref_f32["rj"], rtol=5e-4, atol=1e-9)


@pytest.mark.parametrize("cos_sza", [-0.5, 0.0, 0.05, COS85])
def test_high_sza_and_nighttime_fortran_parity(phot_tables, fortran_binaries, tmp_path, cos_sza):
    """Twilight beyond 85 deg and nighttime must return exact 0.0 matching CMAQ."""
    f64_bin, f32_bin = fortran_binaries
    pt, ot = phot_tables
    col = _make_standard_column(nz=8)
    alb = np.asarray(ot.default_alb)

    rj_jax = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        cos_sza, albedo=alb, air_dens=col["dens"],
    )
    ref_f64 = _run_fortran_phot(f64_bin, tmp_path, col=col, albedo=alb, cos_sza=cos_sza)
    ref_f32 = _run_fortran_phot(f32_bin, tmp_path, col=col, albedo=alb, cos_sza=cos_sza)

    np.testing.assert_array_equal(rj_jax, 0.0)
    np.testing.assert_array_equal(ref_f64["rj"], 0.0)
    np.testing.assert_array_equal(ref_f32["rj"], 0.0)


# ---------------------------------------------------------------------------
# 3. jax.grad vs centered finite differences (O3, temp, lwc, albedo, cos_sza)
# ---------------------------------------------------------------------------


def _centered_fd_grad(fn, x: np.ndarray, eps: float) -> np.ndarray:
    grad = np.zeros_like(x, dtype=np.float64)
    flat_x = x.ravel()
    flat_g = grad.ravel()
    for i in range(flat_x.size):
        xp = flat_x.copy()
        xm = flat_x.copy()
        xp[i] += eps
        xm[i] -= eps
        flat_g[i] = (float(fn(xp.reshape(x.shape))) - float(fn(xm.reshape(x.shape)))) / (2.0 * eps)
    return grad


def test_jax_grad_vs_finite_differences(phot_tables):
    """Verify reverse-mode jax.grad against centered FD w.r.t. O3, T, LWC, and albedo."""
    pt, ot = phot_tables
    col = _make_standard_column(nz=8)
    # Shift temperatures slightly away from exact 20 K knots and integer ice-table knots
    temp = col["temp"] + 0.37
    pres = col["pres"]
    zf = col["zf"]
    zh = col["zh"]
    o3 = col["o3"]
    no2 = col["no2"]
    cos_sza = 0.72
    albedo = np.array([0.05, 0.06, 0.07, 0.08, 0.09, 0.11, 0.18], dtype=np.float64)
    lwc = np.array([0.0, 0.0, 0.20, 0.45, 0.15, 0.0, 0.0, 0.0], dtype=np.float64)
    cldfrac = np.array([0.0, 0.0, 0.60, 0.85, 0.50, 0.0, 0.0, 0.0], dtype=np.float64)

    # Scalar loss weighting surface & mid-column NO2 + O3_O1D + all J-values
    def loss_fn(o3_in, t_in, lwc_in, alb_in):
        rj = phot_column(
            pt, ot, t_in, pres, zf, zh, o3_in, no2, cos_sza,
            albedo=alb_in, lwc=lwc_in, cldfrac=cldfrac,
        )
        return jnp.sum(rj) + 10.0 * jnp.sum(rj[:, pt.idx_o3o1d]) + 5.0 * jnp.sum(rj[0, :])

    g_o3, g_t, g_lwc, g_alb = jax.grad(loss_fn, argnums=(0, 1, 2, 3))(o3, temp, lwc, albedo)

    fd_o3 = _centered_fd_grad(lambda v: loss_fn(v, temp, lwc, albedo), o3, eps=1e-5)
    fd_t = _centered_fd_grad(lambda v: loss_fn(o3, v, lwc, albedo), temp, eps=1e-4)
    fd_lwc = _centered_fd_grad(lambda v: loss_fn(o3, temp, v, albedo), lwc, eps=1e-5)
    fd_alb = _centered_fd_grad(lambda v: loss_fn(o3, temp, lwc, v), albedo, eps=1e-4)

    # Verify non-trivial sensitivities and tight AD parity
    assert np.max(np.abs(g_o3)) > 1e-4
    assert np.max(np.abs(g_t)) > 1e-4
    assert np.max(np.abs(g_lwc[2:5])) > 1e-2
    assert np.max(np.abs(g_alb)) > 1e-2

    np.testing.assert_allclose(g_o3, fd_o3, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(g_t, fd_t, rtol=1e-5, atol=1e-8)
    # Only check active cloudy layers for LWC (clear layers have cldfrac=0 so exact 0 grad)
    np.testing.assert_allclose(g_lwc[2:5], fd_lwc[2:5], rtol=1e-5, atol=1e-8)
    np.testing.assert_array_equal(g_lwc[:2], 0.0)
    np.testing.assert_allclose(g_alb, fd_alb, rtol=1e-5, atol=1e-8)


def test_jax_grad_pres_iwc_cldfrac_vs_finite_differences(phot_tables):
    """Verify reverse-mode jax.grad against centered FD w.r.t. pres, iwc, and cldfrac."""
    pt, ot = phot_tables
    col = _make_standard_column(nz=10)
    # Shift temperatures slightly away from exact lookup knots
    temp = col["temp"] + 0.37
    pres = col["pres"]
    zf = col["zf"]
    zh = col["zh"]
    o3 = col["o3"]
    no2 = col["no2"]
    cos_sza = 0.72
    albedo = np.array([0.05, 0.06, 0.07, 0.08, 0.09, 0.11, 0.18], dtype=np.float64)

    lwc = np.array([0.0, 0.0, 0.25, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    iwc = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06, 0.12, 0.05, 0.0], dtype=np.float64)
    cldfrac = np.array([0.0, 0.0, 0.65, 0.85, 0.0, 0.0, 0.45, 0.75, 0.55, 0.0], dtype=np.float64)

    def loss_fn(p_in, iwc_in, cf_in):
        rj = phot_column(
            pt, ot, temp, p_in, zf, zh, o3, no2, cos_sza,
            albedo=albedo, lwc=lwc, iwc=iwc_in, cldfrac=cf_in,
        )
        return jnp.sum(rj) + 10.0 * jnp.sum(rj[:, pt.idx_o3o1d]) + 5.0 * jnp.sum(rj[0, :])

    g_p, g_iwc, g_cf = (
        np.asarray(g) for g in jax.grad(loss_fn, argnums=(0, 1, 2))(pres, iwc, cldfrac)
    )

    fd_p = _centered_fd_grad(lambda v: loss_fn(v, iwc, cldfrac), pres, eps=1e-5)
    fd_iwc = _centered_fd_grad(lambda v: loss_fn(pres, v, cldfrac), iwc, eps=1e-5)
    fd_cf = _centered_fd_grad(lambda v: loss_fn(pres, iwc, v), cldfrac, eps=1e-5)

    active_cf = np.array([2, 3, 6, 7, 8])
    inactive_cf = np.array([0, 1, 4, 5, 9])
    inactive_iwc = np.array([0, 1, 2, 3, 4, 5, 9])

    assert np.max(np.abs(g_p)) > 1e-2
    assert np.max(np.abs(g_iwc[6:9])) > 1e-2
    assert np.max(np.abs(g_cf[active_cf])) > 1e-2

    np.testing.assert_allclose(g_p, fd_p, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(g_iwc[6:9], fd_iwc[6:9], rtol=1e-5, atol=1e-8)
    np.testing.assert_array_equal(g_iwc[inactive_iwc], 0.0)
    np.testing.assert_allclose(g_cf[active_cf], fd_cf[active_cf], rtol=1e-5, atol=1e-8)
    np.testing.assert_array_equal(g_cf[inactive_cf], 0.0)


def test_jax_grad_cos_sza_and_aerosols(phot_tables):
    """Verify jax.grad parity w.r.t. cos_sza and optional aerosol optical inputs."""
    pt, ot = phot_tables
    col = _make_standard_column(nz=6)
    tau_aero = np.full((6, 7), 0.05, dtype=np.float64)
    ssa_aero = np.full((6, 7), 0.88, dtype=np.float64)
    g_aero = np.full((6, 7), 0.65, dtype=np.float64)
    cos_sza = jnp.asarray(0.65, dtype=jnp.float64)

    def loss_fn(mu, ta, sa, ga):
        rj = phot_column(
            pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
            mu, tau_aero=ta, ssa_aero=sa, g_aero=ga,
        )
        return jnp.sum(rj)

    g_mu, g_ta, g_sa, g_ga = jax.grad(loss_fn, argnums=(0, 1, 2, 3))(
        cos_sza, tau_aero, ssa_aero, g_aero
    )
    fd_mu = (
        float(loss_fn(cos_sza + 1e-5, tau_aero, ssa_aero, g_aero))
        - float(loss_fn(cos_sza - 1e-5, tau_aero, ssa_aero, g_aero))
    ) / 2e-5
    fd_ta = _centered_fd_grad(lambda v: loss_fn(cos_sza, v, ssa_aero, g_aero), tau_aero, eps=1e-4)
    fd_sa = _centered_fd_grad(lambda v: loss_fn(cos_sza, tau_aero, v, g_aero), ssa_aero, eps=1e-4)
    fd_ga = _centered_fd_grad(lambda v: loss_fn(cos_sza, tau_aero, ssa_aero, v), g_aero, eps=1e-4)

    np.testing.assert_allclose(float(g_mu), fd_mu, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(g_ta, fd_ta, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(g_sa, fd_sa, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(g_ga, fd_ga, rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------------------
# 4. Zero-NaN gradient guards (night/twilight, zenith, omega->1, tau->0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cos_sza", [-0.6, -1e-6, 0.0, 0.04, COS85])
def test_zero_nan_gradients_at_night_and_twilight(phot_tables, cos_sza):
    """Nighttime and twilight inputs must produce strictly 0.0 gradients (no NaN)."""
    pt, ot = phot_tables
    col = _make_standard_column(nz=6)
    alb = np.asarray(ot.default_alb)
    lwc = np.array([0.0, 0.2, 0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    cldfrac = np.array([0.0, 0.5, 0.8, 0.0, 0.0, 0.0], dtype=np.float64)

    def loss_fn(mu, o3_in, t_in, lwc_in, alb_in):
        rj = phot_column(
            pt, ot, t_in, col["pres"], col["zf"], col["zh"], o3_in, col["no2"],
            mu, albedo=alb_in, lwc=lwc_in, cldfrac=cldfrac,
        )
        return jnp.sum(rj)

    grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4))(
        jnp.asarray(cos_sza, dtype=jnp.float64), col["o3"], col["temp"], lwc, alb
    )
    for g in grads:
        assert np.all(np.isfinite(g)), f"Non-finite gradient at cos_sza={cos_sza}: {g}"
        np.testing.assert_array_equal(g, 0.0)


def test_twostream_singularity_guards_and_zenith_ad(phot_tables):
    """Test omega -> 1, tau -> 0, gam2 -> 0, lambda ~ mu2, and zenith cos_sza = 1.0."""
    # Direct two-stream singularity stress test
    n_layers = 5
    dsdh = jnp.full((n_layers,), 1.5, dtype=jnp.float64)
    mu = jnp.asarray(1.0 / 1.5, dtype=jnp.float64)
    rsfc = jnp.asarray(0.2, dtype=jnp.float64)

    # Case A: conservative scattering (omega = 1.0) & zero optical depth layer (tau = 0.0)
    tauu = jnp.array([0.0, 1e-15, 0.1, 1.0, 0.0], dtype=jnp.float64)
    omu = jnp.array([1.0, 1.0 - 1e-12, 0.99999999, 1.0, 0.25], dtype=jnp.float64)
    # Note: omu=0.25, gu=0 gives gam2 = -0.25*(1 - 0.25*4) = 0.0 exact!
    gu = jnp.array([0.0, 0.85, 0.9999999, 0.0, 0.0], dtype=jnp.float64)

    def ts_loss(t_, o_, g_, m_, a_):
        fdr, fup, fdn, _, _, _ = twostream_delta_eddington(m_, a_, t_, o_, g_, dsdh)
        return jnp.sum(fdr + fup + fdn)

    val, grads = jax.value_and_grad(ts_loss, argnums=(0, 1, 2, 3, 4))(tauu, omu, gu, mu, rsfc)
    assert np.isfinite(float(val))
    for g in grads:
        assert np.all(np.isfinite(g)), f"Non-finite two-stream grad: {g}"

    # Verify exact AD directional derivative w.r.t. tauu at tauu == 0.0 (no mu2 switch corruption)
    tau_zero = jnp.array([0.2, 0.0, 0.3], dtype=jnp.float64)
    om_z = jnp.array([0.85, 0.90, 0.80], dtype=jnp.float64)
    g_z = jnp.array([0.10, 0.60, 0.20], dtype=jnp.float64)
    dsdh_z = jnp.full((3,), 1.5, dtype=jnp.float64)

    def ts_zero_loss(t_):
        fdr, fup, fdn, _, _, _ = twostream_delta_eddington(mu, rsfc, t_, om_z, g_z, dsdh_z)
        return jnp.sum(fdr + fup + fdn)

    eps_r = 1e-6
    rfd_1 = (float(ts_zero_loss(tau_zero.at[1].set(eps_r))) - float(ts_zero_loss(tau_zero))) / eps_r
    g_at_zero = float(jax.grad(ts_zero_loss)(tau_zero)[1])
    g_at_tiny = float(jax.grad(ts_zero_loss)(tau_zero.at[1].set(1e-12))[1])
    # At tauu == 0.0, jnp.maximum(x, 0) yields the Clarke half-subgradient 0.5 * rfd;
    # for any tauu > 0 (e.g. 1e-12), it matches rfd directly.
    np.testing.assert_allclose(g_at_zero, 0.5 * rfd_1, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(g_at_tiny, rfd_1, rtol=1e-5, atol=1e-8)

    # Case B: Exact zenith cos_sza = 1.0 through full phot_column
    pt, ot = phot_tables
    col = _make_standard_column(nz=6)
    val_z, grads_z = jax.value_and_grad(
        lambda mu_, o3_: jnp.sum(
            phot_column(pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], o3_, col["no2"], mu_)
        ),
        argnums=(0, 1),
    )(jnp.asarray(1.0, dtype=jnp.float64), col["o3"])
    assert np.isfinite(float(val_z)) and float(val_z) > 0.0
    for g in grads_z:
        assert np.all(np.isfinite(g))


# ---------------------------------------------------------------------------
# 5. Physics invariants, 3D vmap (`phot_3d_step`), and `rates.py` integration
# ---------------------------------------------------------------------------


def test_physics_invariants(phot_tables):
    """Check non-negativity, 1/r^2 scaling, O3 attenuation, albedo & cloud effects."""
    pt, ot = phot_tables
    col = _make_standard_column(nz=12)
    alb_lo = np.full((7,), 0.05, dtype=np.float64)
    alb_hi = np.full((7,), 0.50, dtype=np.float64)

    rj_base = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        0.75, rsqd=1.0, total_o3_col=300.0, albedo=alb_lo,
    )
    # 1. Non-negativity and realistic surface J(NO2) (~0.3 - 0.6 min^-1 midday)
    assert np.all(rj_base >= 0.0)
    j_no2_sfc = float(rj_base[0, pt.idx_no2])
    assert 0.2 < j_no2_sfc < 0.8

    # 2. Exact 1 / rsqd Earth-Sun distance scaling
    rj_far = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        0.75, rsqd=1.04, total_o3_col=300.0, albedo=alb_lo,
    )
    np.testing.assert_allclose(rj_far, rj_base / 1.04, rtol=1e-13, atol=1e-15)

    # 3. Increasing overhead O3 column attenuates UV J(O3 -> O1D)
    rj_hi_o3 = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        0.75, rsqd=1.0, total_o3_col=450.0, albedo=alb_lo,
    )
    assert np.all(rj_hi_o3[:, pt.idx_o3o1d] < rj_base[:, pt.idx_o3o1d])

    # 4. Higher surface albedo increases actinic flux and J-values
    rj_hi_alb = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        0.75, rsqd=1.0, total_o3_col=300.0, albedo=alb_hi,
    )
    assert np.all(rj_hi_alb[:, pt.idx_no2] > rj_base[:, pt.idx_no2])

    # 5. Mid-level cloud attenuates below cloud and enhances above cloud (albedo backscattering)
    tau_cld = np.zeros((12, 7), dtype=np.float64)
    tau_cld[5, :] = 15.0
    rj_cld = phot_column(
        pt, ot, col["temp"], col["pres"], col["zf"], col["zh"], col["o3"], col["no2"],
        0.75, rsqd=1.0, total_o3_col=300.0, albedo=alb_lo, tau_cld=tau_cld,
    )
    assert float(rj_cld[0, pt.idx_no2]) < float(rj_base[0, pt.idx_no2])
    assert float(rj_cld[9, pt.idx_no2]) > float(rj_base[9, pt.idx_no2])


def test_phot_3d_vmap_and_rates_integration(cb6r5_model: CB6r5Model, phot_tables):
    """Verify phot_3d_step (nz, ny, nx, n_phot) parity, JIT+grad, and rates.py compatibility."""
    pt, ot = phot_tables
    nz, ny, nx = 8, 3, 4
    base = _make_standard_column(nz=nz)

    rng = np.random.default_rng(42)
    temp = base["temp"][:, None, None] + rng.uniform(-5.0, 5.0, (nz, ny, nx))
    pres = np.broadcast_to(base["pres"][:, None, None], (nz, ny, nx)).copy()
    zf = np.broadcast_to(base["zf"][:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(base["zh"][:, None, None], (nz, ny, nx)).copy()
    o3 = base["o3"][:, None, None] * rng.uniform(0.8, 1.2, (nz, ny, nx))
    no2 = base["no2"][:, None, None] * rng.uniform(0.8, 1.2, (nz, ny, nx))

    # Mix daytime, twilight, and nighttime columns across (ny, nx)
    cos_sza = np.array(
        [
            [0.85, 0.50, 0.15, 0.02],
            [0.70, 0.30, 0.0, -0.25],
            [0.95, 0.60, COS85, -0.50],
        ],
        dtype=np.float64,
    )
    lwc = np.zeros((nz, ny, nx), dtype=np.float64)
    cldfrac = np.zeros((nz, ny, nx), dtype=np.float64)
    lwc[2:4, 0, 1] = 0.4
    cldfrac[2:4, 0, 1] = 0.8
    albedo = np.broadcast_to(np.asarray(ot.default_alb)[None, None, :], (ny, nx, 7)).copy()
    albedo[1, 0, :] = 0.35

    rj_3d = jax.jit(phot_3d_step)(
        pt, ot, temp, pres, zf, zh, o3, no2, cos_sza,
        albedo=albedo, lwc=lwc, cldfrac=cldfrac,
    )
    assert rj_3d.shape == (nz, ny, nx, cb6r5_model.rtab.n_photab)

    # Compare every (y, x) column against standalone phot_column
    for iy in range(ny):
        for ix in range(nx):
            rj_col = phot_column(
                pt, ot, temp[:, iy, ix], pres[:, iy, ix], zf[:, iy, ix], zh[:, iy, ix],
                o3[:, iy, ix], no2[:, iy, ix], cos_sza[iy, ix],
                albedo=albedo[iy, ix], lwc=lwc[:, iy, ix], cldfrac=cldfrac[:, iy, ix],
            )
            np.testing.assert_allclose(rj_3d[:, iy, ix, :], rj_col, rtol=1e-13, atol=1e-15)

    # Night/twilight columns are identically zero and 3D jax.grad has zero NaNs
    for iy in range(ny):
        for ix in range(nx):
            if cos_sza[iy, ix] <= COS85:
                np.testing.assert_array_equal(rj_3d[:, iy, ix, :], 0.0)

    g_o3, g_alb = jax.grad(
        lambda o3_, alb_: jnp.sum(
            phot_3d_step(
                pt, ot, temp, pres, zf, zh, o3_, no2, cos_sza,
                albedo=alb_, lwc=lwc, cldfrac=cldfrac,
            )
        ),
        argnums=(0, 1),
    )(o3, albedo)
    assert np.all(np.isfinite(g_o3))
    assert np.all(np.isfinite(g_alb))

    # Integration with rates.calc_rconst: photolysis reactions match phot_scale * rj
    rki_day = calc_rconst(
        cb6r5_model.rtab,
        temp[0, 0, 0],
        pres[0, 0, 0],
        1.0e4,
        rj_3d[0, 0, 0, :],
        lsunlight=True,
    )
    assert rki_day.shape == (cb6r5_model.rtab.n_reactions,)
    np.testing.assert_allclose(
        rki_day[cb6r5_model.rtab.idx_phot],
        cb6r5_model.rtab.phot_scale * rj_3d[0, 0, 0, cb6r5_model.rtab.phot_tab],
        rtol=1e-14,
    )
