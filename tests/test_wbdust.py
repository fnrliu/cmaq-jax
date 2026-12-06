"""Tests for CMAQ v6.0 windblown dust emissions (`DUST_EMIS.F`, `LUS_DEFN.F`, `interp_dat.F`)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import AeroState, load_aero_table
from cmaq_jax.wbdust import (
    WBDUST_SPECIES_SPEC,
    add_wbdust_to_aero_emis,
    compute_wbdust_emis,
    interp_veg_dat,
)

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_WBDUST_BIN = REPO_ROOT / "reference" / "fortran_wbdust" / "build" / "eval_wbdust"
RAW_12SE1_DIR = REPO_ROOT / "data" / "12se1_raw" / "CMAQv6.0_2022_12SE1_Benchmark_2day" / "2022_12SE1"
PV_DAT = RAW_12SE1_DIR / "surface" / "pv_avg.dat"
NPV_DAT = RAW_12SE1_DIR / "surface" / "npv_avg.dat"


def _ensure_fortran_wbdust_built() -> Path:
    if not FORTRAN_WBDUST_BIN.is_file():
        fortran_dir = REPO_ROOT / "reference" / "fortran_wbdust"
        if not fortran_dir.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(
            ["make", "-C", str(fortran_dir)],
            check=True,
        )
    assert FORTRAN_WBDUST_BIN.is_file()
    return FORTRAN_WBDUST_BIN


def _run_fortran_wbdust(
    *,
    jdate: int,
    jtime: int,
    brown_veg: bool,
    pxsoil_avail: bool,
    wrf_v4p: bool,
    pv_path: Path | None,
    npv_path: Path | None,
    lat: np.ndarray,
    lon: np.ndarray,
    lwmask: np.ndarray,
    sltyp: np.ndarray,
    clay_px: np.ndarray,
    csand_px: np.ndarray,
    fmsand_px: np.ndarray,
    veg: np.ndarray,
    rn: np.ndarray,
    rc: np.ndarray,
    snocov: np.ndarray,
    soim1: np.ndarray,
    wspd10: np.ndarray,
    dens1: np.ndarray,
    dz1: np.ndarray,
    ladut_frac: np.ndarray,
) -> np.ndarray:
    """Invoke untouched CMAQ v6.0 DUST_EMIS.F + LUS_DEFN.F + interp_dat.F harness."""
    exe = _ensure_fortran_wbdust_built()
    ny, nx = lat.shape
    lines = [
        f"{jdate} {jtime} {nx} {ny} {int(brown_veg)} {int(pxsoil_avail)} {int(wrf_v4p)}",
        str(pv_path) if pv_path is not None else "",
        str(npv_path) if npv_path is not None else "",
    ]
    for r in range(ny):
        for c in range(nx):
            lines.append(
                f"{lat[r,c]:.17e} {lon[r,c]:.17e} {lwmask[r,c]:.17e} {int(sltyp[r,c])} "
                f"{clay_px[r,c]:.17e} {csand_px[r,c]:.17e} {fmsand_px[r,c]:.17e} "
                f"{veg[r,c]:.17e} {rn[r,c]:.17e} {rc[r,c]:.17e} {snocov[r,c]:.17e} "
                f"{soim1[r,c]:.17e} {wspd10[r,c]:.17e} {dens1[r,c]:.17e} {dz1[r,c]:.17e}"
            )
            lines.append(" ".join(f"{float(ladut_frac[m, r, c]):.17e}" for m in range(6)))
    proc = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    out_lines = proc.stdout.splitlines()
    i0 = out_lines.index("BEGIN_WBDUST_OUT") + 1
    i1 = out_lines.index("END_WBDUST_OUT")
    return np.loadtxt(out_lines[i0:i1], dtype=np.float64).reshape(ny, nx, 6)


def _make_synthetic_wbdust_grid() -> dict[str, np.ndarray]:
    """Six cells covering arid windy barren/shrub, wet soil, rain, snow, ocean, calm."""
    ny, nx = 2, 3
    # Cell [0,0]: Mojave/Death Valley barren desert (low PV+NPV so brown_veg=True still emits)
    lat = np.array([[36.2, 33.5, 35.1], [32.8, 30.2, 36.4]], dtype=np.float64)
    lon = np.array([[-116.8, -104.2, -101.8], [-82.0, -79.5, -90.0]], dtype=np.float64)
    lwmask = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float64)  # [1,1]=ocean
    sltyp = np.array([[1, 3, 7], [11, 14, 6]], dtype=np.int32)
    clay_px = np.array([[0.05, 0.12, 0.25], [0.45, 0.0, 0.18]], dtype=np.float64)
    csand_px = np.array([[0.42, 0.28, 0.26], [0.06, 0.0, 0.10]], dtype=np.float64)
    fmsand_px = np.array([[0.42, 0.28, 0.26], [0.06, 0.0, 0.30]], dtype=np.float64)
    veg = np.array([[0.05, 0.15, 0.10], [0.20, 0.0, 0.08]], dtype=np.float64)
    rn = np.array([[0.0, 0.0, 0.05], [0.0, 0.0, 0.0]], dtype=np.float64)  # [0,2]=rain > 0.0254cm
    rc = np.zeros((ny, nx), dtype=np.float64)
    snocov = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], dtype=np.float64)  # [1,0]=snow
    soim1 = np.array([[0.02, 0.08, 0.02], [0.02, 0.0, 0.04]], dtype=np.float64)
    wspd10 = np.array([[18.0, 16.0, 16.0], [15.0, 15.0, 1.5]], dtype=np.float64)  # [1,2]=calm
    dens1 = np.full((ny, nx), 1.18, dtype=np.float64)
    dz1 = np.full((ny, nx), 22.0, dtype=np.float64)

    # Full 40-category NLCD40 LUFRAC (desert categories: 0-based 5, 6, 26, 30, 31, 15)
    lufrac = np.zeros((40, ny, nx), dtype=np.float64)
    # Barren & shrub fractions on all cells so preconditions are genuinely tested
    lufrac[26] = np.array([[0.50, 0.20, 0.40], [0.30, 0.0, 0.40]])  # Barren Rock-Sand-Clay
    lufrac[31] = np.array([[0.30, 0.45, 0.25], [0.20, 0.0, 0.30]])  # Shrub-Scrub
    lufrac[6] = np.array([[0.10, 0.15, 0.10], [0.10, 0.0, 0.10]])   # Open Shrublands
    ladut_frac = np.stack([lufrac[i] for i in (5, 6, 26, 30, 31, 15)], axis=0)
    return dict(
        lat=lat, lon=lon, lwmask=lwmask, sltyp=sltyp,
        clay_px=clay_px, csand_px=csand_px, fmsand_px=fmsand_px,
        veg=veg, rn=rn, rc=rc, snocov=snocov, soim1=soim1,
        wspd10=wspd10, dens1=dens1, dz1=dz1, lufrac=lufrac, ladut_frac=ladut_frac,
    )


@pytest.mark.parametrize("pxsoil_avail", [True, False])
@pytest.mark.parametrize("brown_veg", [False, True])
def test_wbdust_fortran_parity(pxsoil_avail: bool, brown_veg: bool) -> None:
    """Verify exact float64 parity against untouched CMAQ v6.0 DUST_EMIS.F + interp_dat.F."""
    if brown_veg and not (PV_DAT.is_file() and NPV_DAT.is_file()):
        pytest.skip("12SE1 pv_avg.dat / npv_avg.dat not staged locally")

    d = _make_synthetic_wbdust_grid()
    jdate, jtime = 2022182, 0

    ref = _run_fortran_wbdust(
        jdate=jdate,
        jtime=jtime,
        brown_veg=brown_veg,
        pxsoil_avail=pxsoil_avail,
        wrf_v4p=True,
        pv_path=PV_DAT if brown_veg else None,
        npv_path=NPV_DAT if brown_veg else None,
        lat=d["lat"],
        lon=d["lon"],
        lwmask=d["lwmask"],
        sltyp=d["sltyp"],
        clay_px=d["clay_px"],
        csand_px=d["csand_px"],
        fmsand_px=d["fmsand_px"],
        veg=d["veg"],
        rn=d["rn"],
        rc=d["rc"],
        snocov=d["snocov"],
        soim1=d["soim1"],
        wspd10=d["wspd10"],
        dens1=d["dens1"],
        dz1=d["dz1"],
        ladut_frac=d["ladut_frac"],
    )

    pv_arr = interp_veg_dat(PV_DAT, jdate, jtime, d["lat"], d["lon"]) if brown_veg else None
    npv_arr = interp_veg_dat(NPV_DAT, jdate, jtime, d["lat"], d["lon"]) if brown_veg else None

    got = compute_wbdust_emis(
        lufrac=d["lufrac"],
        lwmask=d["lwmask"],
        sltyp=d["sltyp"],
        soim1=d["soim1"],
        wspd10=d["wspd10"],
        rn=d["rn"],
        rc=d["rc"],
        snocov=d["snocov"],
        veg=d["veg"],
        dens1=d["dens1"],
        dz1=d["dz1"],
        jdate=jdate,
        clay_px=d["clay_px"] if pxsoil_avail else None,
        csand_px=d["csand_px"] if pxsoil_avail else None,
        fmsand_px=d["fmsand_px"] if pxsoil_avail else None,
        pv=pv_arr,
        npv=npv_arr,
        brown_veg=brown_veg,
        wrf_v4p=True,
    )

    aso4_j_fac = dict((k, fj) for k, fj, _ in WBDUST_SPECIES_SPEC)["ASO4"]
    asoil_k_fac = dict((k, fk) for k, _, fk in WBDUST_SPECIES_SPEC)["ASOIL"]
    got_6 = np.stack(
        [
            got.edust_j_ug_m3_s * aso4_j_fac,
            got.edust_k_ug_m3_s * asoil_k_fac,
            got.num_j_m3_s,
            got.num_k_m3_s,
            got.srf_j_m2_m3_s,
            got.srf_k_m2_m3_s,
        ],
        axis=-1,
    )

    # Must have positive dust on arid windy cell [0,0] and exact zero on rain/snow/ocean/calm cells
    assert got.dust_em_g_m3_s[0, 0] > 0.0
    assert got.dust_em_g_m3_s[0, 2] == 0.0  # rain > 0.0254 cm
    assert got.dust_em_g_m3_s[1, 0] == 0.0  # snow > 0.001
    assert got.dust_em_g_m3_s[1, 1] == 0.0  # ocean
    assert got.dust_em_g_m3_s[1, 2] == 0.0  # calm wind < u*t

    np.testing.assert_allclose(got_6, ref, rtol=1.0e-13, atol=1.0e-15)


def test_wbdust_speciation_and_add_to_aero_emis() -> None:
    """Verify modal mass conservation and exact 22-species CB6r5_AE7_AQ mapping."""
    table = load_aero_table()
    d = _make_synthetic_wbdust_grid()
    got = compute_wbdust_emis(
        lufrac=d["lufrac"],
        lwmask=d["lwmask"],
        sltyp=d["sltyp"],
        soim1=d["soim1"],
        wspd10=d["wspd10"],
        rn=d["rn"],
        rc=d["rc"],
        snocov=d["snocov"],
        veg=d["veg"],
        dens1=d["dens1"],
        dz1=d["dz1"],
        jdate=2022182,
        clay_px=d["clay_px"],
        csand_px=d["csand_px"],
        fmsand_px=d["fmsand_px"],
        brown_veg=False,
    )
    ny, nx = d["lat"].shape
    ae0 = AeroState(
        mass=jnp.zeros((2, ny, nx, table.n_aerospc, 3), dtype=jnp.float64),
        num=jnp.zeros((2, ny, nx, 3), dtype=jnp.float64),
        srf=jnp.zeros((2, ny, nx, 3), dtype=jnp.float64),
    )
    ae1 = add_wbdust_to_aero_emis(ae0, got, table)

    # Layer 1 (aloft) and Aitken mode (m=0) must remain strictly zero
    np.testing.assert_array_equal(np.asarray(ae1.mass[1]), 0.0)
    np.testing.assert_array_equal(np.asarray(ae1.mass[..., 0]), 0.0)
    np.testing.assert_array_equal(np.asarray(ae1.num[..., 0]), 0.0)
    np.testing.assert_array_equal(np.asarray(ae1.srf[..., 0]), 0.0)

    # Coarse mode total mass must equal 0.93 * total dust mass to machine precision
    coarse_sum = np.sum(np.asarray(ae1.mass[0, :, :, :, 2]), axis=-1)
    np.testing.assert_allclose(coarse_sum, got.edust_k_ug_m3_s, rtol=1.0e-14, atol=1.0e-15)
    # Count active species injected at [0, 0] -> must match CTM_LOG_000 (17 fine + 5 coarse = 22)
    n_fine = int(np.sum(np.asarray(ae1.mass[0, 0, 0, :, 1]) > 0.0))
    n_coarse = int(np.sum(np.asarray(ae1.mass[0, 0, 0, :, 2]) > 0.0))
    assert n_fine == 17 and n_coarse == 5


def test_wbdust_desid_size_dist_parity() -> None:
    """Verify add_wbdust_to_aero_emis num/srf match CMAQ runtime DESID_SIZE_DIST."""
    table = load_aero_table()
    d = _make_synthetic_wbdust_grid()
    got = compute_wbdust_emis(
        lufrac=d["lufrac"],
        lwmask=d["lwmask"],
        sltyp=d["sltyp"],
        soim1=d["soim1"],
        wspd10=d["wspd10"],
        rn=d["rn"],
        rc=d["rc"],
        snocov=d["snocov"],
        veg=d["veg"],
        dens1=d["dens1"],
        dz1=d["dz1"],
        jdate=2022182,
        clay_px=d["clay_px"],
        csand_px=d["csand_px"],
        fmsand_px=d["fmsand_px"],
        brown_veg=False,
    )
    ny, nx = d["lat"].shape
    ae0 = AeroState(
        mass=jnp.zeros((ny, nx, table.n_aerospc, 3), dtype=jnp.float64),
        num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
    )
    ae1 = add_wbdust_to_aero_emis(ae0, got, table)

    # Independent CMAQ AERO_EMIS.F:233-247,495-562 DESID_SIZE_DIST calculation from injected mass
    pi_cmaq = 3.14159265
    f6dpi = 6.0 / pi_cmaq
    dens = np.asarray(table.density, dtype=np.float64)
    non_tracer = ~np.asarray(table.is_tracer, dtype=bool)
    mass_np = np.asarray(ae1.mass, dtype=np.float64)
    # EMISM3 [m^3 m^-3 s^-1] = sum_v (VDEMIS_ug * 1e-9 * (6/pi) / density_v) over non-tracer species
    m3_j_ref = np.sum(
        mass_np[:, :, non_tracer, 1] * (1.0e-9 * f6dpi / dens[None, None, non_tracer]),
        axis=-1,
    )
    m3_k_ref = np.sum(
        mass_np[:, :, non_tracer, 2] * (1.0e-9 * f6dpi / dens[None, None, non_tracer]),
        axis=-1,
    )
    # AERO_DATA.F:440-441 FINE_WBDUST (1.391e-6 m, 2.0) / COARSE_WBDUST (5.26e-6 m, 2.0)
    l2sg = np.log(2.0) ** 2
    facnum_j = np.exp(4.5 * l2sg) / (1.391e-6**3)
    facnum_k = np.exp(4.5 * l2sg) / (5.26e-6**3)
    facsrf_j = pi_cmaq * np.exp(0.5 * l2sg) / 1.391e-6
    facsrf_k = pi_cmaq * np.exp(0.5 * l2sg) / 5.26e-6

    np.testing.assert_allclose(np.asarray(ae1.num[:, :, 1]), m3_j_ref * facnum_j, rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(ae1.num[:, :, 2]), m3_k_ref * facnum_k, rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(ae1.srf[:, :, 1]), m3_j_ref * facsrf_j, rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(np.asarray(ae1.srf[:, :, 2]), m3_k_ref * facsrf_k, rtol=1.0e-13, atol=1.0e-15)

    # Verify effective harmonic densities match DESID_SIZE_DIST (~2156.57 J / ~2536.92 K),
    # eliminating DUST_EMIS.F's diagnostic-only +17.64% K-mode density offset.
    eff_dens_j = (np.sum(mass_np[0, 0, non_tracer, 1]) * 1.0e-9 * f6dpi) / m3_j_ref[0, 0]
    eff_dens_k = (np.sum(mass_np[0, 0, non_tracer, 2]) * 1.0e-9 * f6dpi) / m3_k_ref[0, 0]
    assert abs(eff_dens_j - 2156.57) < 0.05
    assert abs(eff_dens_k - 2536.92) < 0.05
    assert float(ae1.num[0, 0, 2]) < float(got.num_k_m3_s[0, 0]) * 0.86


def test_wbdust_real_12se1_hour_sanity() -> None:
    """Sanity-check WBDUST on real 12SE1 80x100 MCIP/LUFRAC + pv_avg/npv_avg if staged locally."""
    netCDF4 = pytest.importorskip("netCDF4")
    raw_root = REPO_ROOT / "data" / "12se1_raw" / "CMAQv6.0_2022_12SE1_Benchmark_2day" / "2022_12SE1"
    if not raw_root.is_dir():
        pytest.skip("Local 12SE1 raw benchmark directory not staged.")

    met2d_p = raw_root / "met" / "mcipv5.3.3" / "METCRO2D_220701.nc"
    met3d_p = raw_root / "met" / "mcipv5.3.3" / "METCRO3D_220701.nc"
    gcro_p = raw_root / "met" / "mcipv5.3.3" / "GRIDCRO2D_220701.nc"
    lu_p = raw_root / "met" / "mcipv5.3.3" / "LUFRAC_CRO_220701.nc"
    pv_p = raw_root / "surface" / "pv_avg.dat"
    npv_p = raw_root / "surface" / "npv_avg.dat"
    if not all(p.is_file() for p in (met2d_p, met3d_p, gcro_p, lu_p, pv_p, npv_p)):
        pytest.skip("Incomplete 12SE1 raw files for WBDUST sanity test.")

    with netCDF4.Dataset(gcro_p) as dg, netCDF4.Dataset(lu_p) as dlu, netCDF4.Dataset(
        met2d_p
    ) as d2, netCDF4.Dataset(met3d_p) as d3:
        lat = np.asarray(dg.variables["LAT"][0, 0], dtype=np.float64)
        lon = np.asarray(dg.variables["LON"][0, 0], dtype=np.float64)
        lwmask = np.asarray(dg.variables["LWMASK"][0, 0], dtype=np.float64)
        lufrac = np.asarray(dlu.variables["LUFRAC"][0], dtype=np.float64)
        t = 18  # 18 UTC (afternoon)
        jdate = int(d2.variables["TFLAG"][t, 0, 0])
        jtime = int(d2.variables["TFLAG"][t, 0, 1])
        veg = np.asarray(d2.variables["VEG"][t, 0], dtype=np.float64)
        ustar = np.asarray(d2.variables["USTAR"][t, 0], dtype=np.float64)
        wspd10 = np.asarray(d2.variables["WSPD10"][t, 0], dtype=np.float64)
        zruf = np.asarray(d2.variables["ZRUF"][t, 0], dtype=np.float64)
        soim1 = np.asarray(d2.variables["SOIM1"][t, 0], dtype=np.float64)
        sltyp = np.asarray(d2.variables["SLTYP"][t, 0], dtype=np.float64)
        rn = np.asarray(d2.variables["RN"][t, 0], dtype=np.float64)
        rc = np.asarray(d2.variables["RC"][t, 0], dtype=np.float64)
        snocov = np.asarray(d2.variables["SNOCOV"][t, 0], dtype=np.float64)
        clay_px = np.asarray(d2.variables["CLAY_PX"][t, 0], dtype=np.float64)
        csand_px = np.asarray(d2.variables["CSAND_PX"][t, 0], dtype=np.float64)
        fmsand_px = np.asarray(d2.variables["FMSAND_PX"][t, 0], dtype=np.float64)
        dens1 = np.asarray(d3.variables["DENS"][t, 0], dtype=np.float64)
        dz1 = np.asarray(d3.variables["ZF"][t, 0], dtype=np.float64)

    from cmaq_jax.wbdust import detect_dust_land_scheme

    scheme = detect_dust_land_scheme(lufrac.shape[0])
    assert scheme == "NLCD40"
    pv_frac = interp_veg_dat(pv_p, jdate, jtime, lat, lon)
    npv_frac = interp_veg_dat(npv_p, jdate, jtime, lat, lon)
    out = compute_wbdust_emis(
        lufrac=lufrac,
        land_scheme=scheme,
        lwmask=lwmask,
        veg=veg,
        wspd10=wspd10,
        soim1=soim1,
        sltyp=sltyp,
        rn=rn,
        rc=rc,
        snocov=snocov,
        dens1=dens1,
        dz1=dz1,
        jdate=jdate,
        clay_px=clay_px,
        csand_px=csand_px,
        fmsand_px=fmsand_px,
        brown_veg=True,
        pv=pv_frac,
        npv=npv_frac,
    )
    assert out.edust_j_ug_m3_s.shape == (80, 100)
    for arr in (out.edust_j_ug_m3_s, out.edust_k_ug_m3_s, out.num_j_m3_s, out.num_k_m3_s, out.srf_j_m2_m3_s, out.srf_k_m2_m3_s):
        assert np.all(np.isfinite(arr))
        assert np.all(arr >= 0.0)
    # Ocean/water cells (lwmask < 0.5) must emit zero dust
    water = lwmask < 0.5
    assert np.all(out.edust_j_ug_m3_s[water] == 0.0)
    assert np.all(out.edust_k_ug_m3_s[water] == 0.0)
    # Rainy cells (rn + rc > 0) must emit zero dust
    rainy = (rn + rc) > 0.0
    if np.any(rainy):
        assert np.all(out.edust_j_ug_m3_s[rainy] == 0.0)
        assert np.all(out.edust_k_ug_m3_s[rainy] == 0.0)
