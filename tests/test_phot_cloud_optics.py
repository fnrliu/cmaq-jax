"""Fortran parity, physics invariant, AD, and driver integration tests for PHOT cloud optics.

Covers CMAQ v6.0:
  - ``PHOT_MET_DATA.F:CAL_CFRAC_3D`` & ``CFRAC_2D`` column-thickness filter
  - ``CLOUD_OPTICS.F:aggreg_size_effective`` & ``get_aggregate_optics`` (``QR/QS/QG``)
  - ``phot.F`` / ``PHOT_MET_DATA.F`` two-pass ``USE_ACM_CLOUD`` radiative transfer
    and ``concld_prop_acm.F`` subgrid convective hydrometeor extraction
  - Chunk-level ``jax.lax.cond`` clear-sky / nighttime skip in ``phot_3d_step``
  - 1st- and 2nd-order AD parity vs. centered FD + extreme edge cases
  - Zero hour-0 -> hour-1 recompilation in ``run_hourly_adjoint`` and ``run_hourly_hvp``
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import struct
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model
from cmaq_jax.cldproc import (
    CloudMet3D,
    MVOMA,
    STDATMPA,
    compute_acm_cloud_props_3d,
    compute_acm_cloud_props_column,
)
from cmaq_jax.phot import (
    AVO,
    MWAIR,
    aggreg_size_effective,
    apply_cfrac_2d_filter,
    compute_aggregate_optics,
    compute_cfrac_3d,
    phot_3d_step,
    phot_column,
)
from cmaq_jax.phot_data import load_csqy_data, load_optics_data

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_DIR = REPO_ROOT / "reference" / "fortran_phot_cloud_optics"
FORTRAN_BIN = FORTRAN_DIR / "build" / "eval_phot_cloud_optics"


def _ensure_fortran_binary() -> Path:
    if not FORTRAN_BIN.is_file():
        if not FORTRAN_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(["make", "-C", str(FORTRAN_DIR)], check=True)
    assert FORTRAN_BIN.is_file()
    return FORTRAN_BIN


def _run_fortran_phot_cloud_optics(
    tmp_path: Path,
    *,
    nz: int,
    n_wl: int,
    n_phot: int,
    use_cfrac_in: bool,
    use_acm_in: bool,
    clbase_1based: int,
    cltop_1based: int,
    jdate: int,
    jtime: int,
    zsfc: float,
    coszen: float,
    rsqd: float,
    total_o3: float,
    owater: float,
    seaice: float,
    snow: float,
    acm_frac: float,
    ta: np.ndarray,
    pres_pa: np.ndarray,
    dens_kg: np.ndarray,
    zh: np.ndarray,
    zf: np.ndarray,
    qv: np.ndarray,
    qc: np.ndarray,
    qi: np.ndarray,
    qr: np.ndarray,
    qs: np.ndarray,
    qg: np.ndarray,
    cfrac_in: np.ndarray,
    o3_ppm: np.ndarray,
    no2_ppm: np.ndarray,
    acm_qlqd: np.ndarray,
    acm_qice: np.ndarray,
    albedo: np.ndarray,
) -> dict[str, np.ndarray | float]:
    exe = _ensure_fortran_binary()
    in_p = tmp_path / "phot_cld_in.bin"
    out_p = tmp_path / "phot_cld_out.bin"

    with in_p.open("wb") as f:
        f.write(
            struct.pack(
                "<7i",
                nz,
                n_wl,
                n_phot,
                int(use_cfrac_in),
                int(use_acm_in),
                clbase_1based,
                cltop_1based,
            )
        )
        f.write(struct.pack("<2i", jdate, jtime))
        f.write(
            struct.pack(
                "<8d",
                zsfc,
                coszen,
                rsqd,
                total_o3,
                owater,
                seaice,
                snow,
                acm_frac,
            )
        )
        for arr in (
            ta,
            pres_pa,
            dens_kg,
            zh,
            zf,
            qv,
            qc,
            qi,
            qr,
            qs,
            qg,
            cfrac_in,
            o3_ppm,
            no2_ppm,
            acm_qlqd,
            acm_qice,
            albedo,
        ):
            f.write(np.asarray(arr, dtype="<f8").tobytes())

    subprocess.run([str(exe), str(in_p), str(out_p)], check=True, cwd=str(FORTRAN_DIR))

    raw = out_p.read_bytes()
    off = 0

    def _read_f64(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        n = int(np.prod(shape)) if shape else 1
        arr = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
        off += 8 * n
        return arr.reshape(shape) if shape else arr[0]

    cfrac_2d = float(_read_f64(()))
    acm_clouds = float(_read_f64(()))
    cf3d = _read_f64((nz,))
    agg_ext = _read_f64((nz, n_wl))
    agg_scat = _read_f64((nz, n_wl))
    agg_asy = _read_f64((nz, n_wl))
    rj_res = _read_f64((nz, n_phot))
    rj_acm = _read_f64((nz, n_phot))
    rj_blend = _read_f64((nz, n_phot))
    tau_cld_res = _read_f64((nz, n_wl))
    tau_cld_blend = _read_f64((nz, n_wl))
    assert off == len(raw)

    return {
        "cfrac_2d": cfrac_2d,
        "acm_clouds": acm_clouds,
        "cfrac_3d": cf3d,
        "agg_ext": agg_ext,
        "agg_scat": agg_scat,
        "agg_asy": agg_asy,
        "rj_res": rj_res,
        "rj_acm": rj_acm,
        "rj_blend": rj_blend,
        "tau_cld_res": tau_cld_res,
        "tau_cld_blend": tau_cld_blend,
    }


def _make_sample_column() -> dict[str, np.ndarray]:
    """8-layer cloudy + precipitating atmospheric column covering liquid/ice/rain/snow/graupel."""
    nz = 8
    zf = np.array([100.0, 400.0, 1000.0, 2200.0, 4000.0, 6500.0, 9500.0, 13000.0], dtype=np.float64)
    zh = np.array([50.0, 250.0, 700.0, 1600.0, 3100.0, 5250.0, 8000.0, 11250.0], dtype=np.float64)
    ta = np.array([296.0, 293.0, 288.0, 280.0, 268.0, 252.0, 234.0, 216.0], dtype=np.float64)
    pres_pa = np.array(
        [100500.0, 97000.0, 90500.0, 78500.0, 62000.0, 44500.0, 29000.0, 17000.0],
        dtype=np.float64,
    )
    dens_kg = pres_pa / (287.075 * ta)
    # Realistic QV producing sub-saturated, nearly saturated, and super-saturated layers
    qv = np.array([1.2e-2, 1.0e-2, 9.5e-3, 7.2e-3, 3.8e-3, 1.2e-3, 2.5e-4, 3.0e-5], dtype=np.float64)
    qc = np.array([0.0, 0.0, 2.5e-4, 4.0e-4, 1.5e-4, 0.0, 0.0, 0.0], dtype=np.float64)
    qi = np.array([0.0, 0.0, 0.0, 0.0, 8.0e-5, 1.8e-4, 1.2e-4, 0.0], dtype=np.float64)
    qr = np.array([1.2e-4, 2.0e-4, 3.5e-4, 2.2e-4, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    qs = np.array([0.0, 0.0, 0.0, 5.0e-5, 2.5e-4, 3.0e-4, 1.0e-4, 0.0], dtype=np.float64)
    qg = np.array([0.0, 0.0, 0.0, 1.5e-4, 3.5e-4, 8.0e-5, 0.0, 0.0], dtype=np.float64)
    cfrac_in = np.array([0.0, 0.0, 0.35, 0.70, 0.60, 0.45, 0.25, 0.0], dtype=np.float64)
    o3_ppm = np.array([0.045, 0.048, 0.052, 0.058, 0.068, 0.085, 0.140, 0.320], dtype=np.float64)
    no2_ppm = np.array([0.008, 0.005, 0.002, 0.0008, 0.0003, 0.0001, 5.0e-5, 2.0e-5], dtype=np.float64)
    # Subgrid convective cloud from layer 3..5 (1-based: clbase=3, cltop=5) with below-cloud rain/graupel
    # Note layers 6..7 stay above LEV=5 so resolved cirrus above convective cloud is preserved!
    acm_qlqd = np.array([3.0e-4, 3.0e-4, 5.5e-4, 7.0e-4, 2.0e-4, 0.0, 0.0, 0.0], dtype=np.float64)
    acm_qice = np.array([0.0, 5.0e-5, 0.0, 1.0e-4, 4.5e-4, 0.0, 0.0, 0.0], dtype=np.float64)
    return {
        "zf": zf,
        "zh": zh,
        "ta": ta,
        "pres_pa": pres_pa,
        "dens_kg": dens_kg,
        "qv": qv,
        "qc": qc,
        "qi": qi,
        "qr": qr,
        "qs": qs,
        "qg": qg,
        "cfrac_in": cfrac_in,
        "o3_ppm": o3_ppm,
        "no2_ppm": no2_ppm,
        "acm_qlqd": acm_qlqd,
        "acm_qice": acm_qice,
    }


@pytest.mark.parametrize("use_cfrac_in", [False, True])
@pytest.mark.parametrize("use_acm_in", [False, True])
def test_phot_cloud_optics_fortran_parity(
    tmp_path: Path, use_cfrac_in: bool, use_acm_in: bool
) -> None:
    """Verify CAL_CFRAC_3D, GET_AGGREGATE_OPTICS, and 2-pass USE_ACM_CLOUD vs untouched CMAQ Fortran."""
    model = CB6r5Model.from_def()
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()

    col = _make_sample_column()
    nz = col["ta"].shape[0]
    albedo = np.asarray(optics_table.default_alb, dtype=np.float64)
    clbase_1based, cltop_1based = 3, 5  # 0-based: 2..4; layers 5..7 keep resolved cirrus!
    acm_frac = 0.42 if use_acm_in else 0.0
    coszen = 0.72
    rsqd = 1.033
    zsfc = 180.0
    total_o3 = 305.0
    owater, seaice, snow = 0.2, 0.0, 0.1

    ref = _run_fortran_phot_cloud_optics(
        tmp_path,
        nz=nz,
        n_wl=phot_table.n_wl,
        n_phot=phot_table.n_phot,
        use_cfrac_in=use_cfrac_in,
        use_acm_in=use_acm_in,
        clbase_1based=clbase_1based,
        cltop_1based=cltop_1based,
        jdate=2022182,
        jtime=180000,
        zsfc=zsfc,
        coszen=coszen,
        rsqd=rsqd,
        total_o3=total_o3,
        owater=owater,
        seaice=seaice,
        snow=snow,
        acm_frac=acm_frac,
        ta=col["ta"],
        pres_pa=col["pres_pa"],
        dens_kg=col["dens_kg"],
        zh=col["zh"],
        zf=col["zf"],
        qv=col["qv"],
        qc=col["qc"],
        qi=col["qi"],
        qr=col["qr"],
        qs=col["qs"],
        qg=col["qg"],
        cfrac_in=col["cfrac_in"],
        o3_ppm=col["o3_ppm"],
        no2_ppm=col["no2_ppm"],
        acm_qlqd=col["acm_qlqd"],
        acm_qice=col["acm_qice"],
        albedo=albedo,
    )

    # 1. CAL_CFRAC_3D parity
    if not use_cfrac_in:
        cf_jax = np.asarray(
            compute_cfrac_3d(
                col["ta"], col["pres_pa"], col["qv"], col["qc"], col["qi"], col["qs"], col["qg"]
            )
        )
        np.testing.assert_allclose(cf_jax, ref["cfrac_3d"], rtol=1.0e-13, atol=1.0e-15)
    else:
        cf_jax = col["cfrac_in"]
    cf_eff = np.asarray(apply_cfrac_2d_filter(cf_jax, col["zf"]))

    # 2. GET_AGGREGATE_OPTICS parity on active resolved cloud layers
    mscale = 1.0e3 * col["dens_kg"]
    cf_mask = cf_eff > 0.0
    lwc = np.where(cf_mask, mscale * col["qc"], 0.0)
    iwc = np.where(cf_mask, mscale * col["qi"], 0.0)
    rwc = np.where(cf_mask, mscale * col["qr"], 0.0)
    swc = np.where(cf_mask, mscale * col["qs"], 0.0)
    gwc = np.where(cf_mask, mscale * col["qg"], 0.0)

    agg_ext, agg_scat, agg_asy = compute_aggregate_optics(optics_table, rwc, swc, gwc)
    # Note: CLOUD_OPTICS.F L819 casts real(sum1/sum2, 4) inside aggreg_size_effective
    # even under -freal-4-real-8, creating ~1e-7 relative diff on snow/graupel deff.
    np.testing.assert_allclose(np.asarray(agg_ext), ref["agg_ext"], rtol=2.0e-6, atol=1.0e-18)
    np.testing.assert_allclose(np.asarray(agg_scat), ref["agg_scat"], rtol=2.0e-6, atol=1.0e-18)
    np.testing.assert_allclose(np.asarray(agg_asy), ref["agg_asy"], rtol=2.0e-6, atol=1.0e-12)

    # 3. Full 2-pass phot_column parity (with exact CMAQ air_dens = DENS * 1e-3 * AVO / MWAIR)
    dens_mcm3 = col["dens_kg"] * (1.0e-3 * AVO / MWAIR)
    pres_atm = col["pres_pa"] / STDATMPA

    if use_acm_in:
        lay_idx = np.arange(nz)
        in_cld = (lay_idx >= clbase_1based - 1) & (lay_idx <= cltop_1based - 1)
        below_cld = lay_idx < clbase_1based - 1
        tot_w = col["acm_qlqd"] + col["acm_qice"]
        in_ok = in_cld & (tot_w >= 1.0e-20)
        bc_ok = below_cld & (tot_w >= 1.0e-20)
        acm_cfrac = np.where(in_ok | bc_ok, acm_frac, 0.0)
        acm_lwc = np.where(in_ok, mscale * col["acm_qlqd"], 0.0)
        acm_iwc = np.where(in_ok, mscale * col["acm_qice"], 0.0)
        acm_rwc = np.where(bc_ok, mscale * col["acm_qlqd"], 0.0)
        acm_gwc = np.where(bc_ok, mscale * col["acm_qice"], 0.0)
    else:
        acm_cfrac = acm_lwc = acm_iwc = acm_rwc = acm_gwc = None

    diag = phot_column(
        phot_table,
        optics_table,
        col["ta"],
        pres_atm,
        col["zf"],
        col["zh"],
        col["o3_ppm"],
        col["no2_ppm"],
        coszen,
        rsqd,
        zsfc=zsfc,
        total_o3_col=total_o3,
        albedo=albedo,
        lwc=lwc,
        iwc=iwc,
        rwc=rwc,
        swc=swc,
        gwc=gwc,
        cldfrac=cf_eff,
        owater_frac=owater,
        seaice_frac=seaice,
        snow_frac=snow,
        acm_clouds=acm_frac if use_acm_in else None,
        acm_cfrac=acm_cfrac,
        acm_lwc=acm_lwc,
        acm_iwc=acm_iwc,
        acm_rwc=acm_rwc,
        acm_gwc=acm_gwc,
        air_dens=dens_mcm3,
        return_diagnostics=True,
    )

    np.testing.assert_allclose(np.asarray(diag.rj), ref["rj_blend"], rtol=2.0e-6, atol=1.0e-12)
    np.testing.assert_allclose(
        np.asarray(diag.tau_cloud), ref["tau_cld_blend"], rtol=2.0e-6, atol=1.0e-12
    )
    if use_acm_in:
        # Confirm ACM pass genuinely modifies photolysis rates vs resolved-only
        assert float(np.max(np.abs(ref["rj_blend"] - ref["rj_res"]))) > 1.0e-3


def test_phot_cloud_optics_chunk_clear_sky_skip_and_acm_props() -> None:
    """Verify chunk-level lax.cond clear-sky skip matches unchunked phot_3d_step & phot_column."""
    model = CB6r5Model.from_def()
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()

    col = _make_sample_column()
    nz, ny, nx = col["ta"].shape[0], 4, 3
    mscale = 1.0e3 * col["dens_kg"]

    def _bcast3(v: np.ndarray) -> jax.Array:
        return jnp.broadcast_to(jnp.asarray(v)[:, None, None], (nz, ny, nx))

    temp = _bcast3(col["ta"])
    pres = _bcast3(col["pres_pa"] / STDATMPA)
    zf = _bcast3(col["zf"])
    zh = _bcast3(col["zh"])
    o3 = _bcast3(col["o3_ppm"])
    no2 = _bcast3(col["no2_ppm"])
    lwc = _bcast3(mscale * col["qc"])
    iwc = _bcast3(mscale * col["qi"])
    rwc = _bcast3(mscale * col["qr"])
    swc = _bcast3(mscale * col["qs"])
    gwc = _bcast3(mscale * col["qg"])
    cf = _bcast3(col["cfrac_in"])
    cos_sza = jnp.full((ny, nx), 0.70, dtype=jnp.float64)

    # Chunk 0 (rows 0..1): strictly clear of ACM clouds -> takes lax.cond skip branch
    # Chunk 1 (rows 2..3): row 2 has active ACM cloud, row 3 has clear column inside cloudy chunk
    acm_clouds = jnp.zeros((ny, nx), dtype=jnp.float64).at[2, 1].set(0.55).at[2, 2].set(0.30)
    acm_cfrac = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[1:5, 2, 1:].set(0.55)
    acm_lwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[2:5, 2, 1:].set(0.40)
    acm_iwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[4, 2, 1:].set(0.15)
    acm_rwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[1, 2, 1:].set(0.25)
    acm_gwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[1, 2, 1:].set(0.05)

    rj_unchunked = phot_3d_step(
        phot_table, optics_table, temp, pres, zf, zh, o3, no2, cos_sza,
        lwc=lwc, iwc=iwc, rwc=rwc, swc=swc, gwc=gwc, cldfrac=cf,
        acm_clouds=acm_clouds, acm_cfrac=acm_cfrac,
        acm_lwc=acm_lwc, acm_iwc=acm_iwc, acm_rwc=acm_rwc, acm_gwc=acm_gwc,
        chunk_y=None,
    )
    rj_chunked = phot_3d_step(
        phot_table, optics_table, temp, pres, zf, zh, o3, no2, cos_sza,
        lwc=lwc, iwc=iwc, rwc=rwc, swc=swc, gwc=gwc, cldfrac=cf,
        acm_clouds=acm_clouds, acm_cfrac=acm_cfrac,
        acm_lwc=acm_lwc, acm_iwc=acm_iwc, acm_rwc=acm_rwc, acm_gwc=acm_gwc,
        chunk_y=2,
        checkpoint_chunks=True,
    )
    rj_res_only = phot_3d_step(
        phot_table, optics_table, temp, pres, zf, zh, o3, no2, cos_sza,
        lwc=lwc, iwc=iwc, rwc=rwc, swc=swc, gwc=gwc, cldfrac=cf,
        chunk_y=2,
    )

    np.testing.assert_allclose(np.asarray(rj_chunked), np.asarray(rj_unchunked), rtol=1.0e-12, atol=1.0e-14)
    # Clear-sky rows (0, 1, 3) and clear cell (2, 0) must match resolved-only
    np.testing.assert_allclose(np.asarray(rj_chunked[:, :2]), np.asarray(rj_res_only[:, :2]), rtol=1.0e-12)
    np.testing.assert_allclose(np.asarray(rj_chunked[:, 3]), np.asarray(rj_res_only[:, 3]), rtol=1.0e-12)
    np.testing.assert_allclose(np.asarray(rj_chunked[:, 2, 0]), np.asarray(rj_res_only[:, 2, 0]), rtol=1.0e-12)
    # Cloudy cells (2, 1) and (2, 2) must be attenuated at the surface relative to resolved-only
    assert float(jnp.mean(rj_chunked[0, 2, 1])) < float(jnp.mean(rj_res_only[0, 2, 1]))

    # Verify compute_acm_cloud_props_3d raining vs non-raining below-cloud hydrometeor split
    h2o = _bcast3(col["qv"] * (1.0e6 / MVOMA))
    pbl = jnp.full((ny, nx), 1500.0, dtype=jnp.float64)
    rc = jnp.zeros((ny, nx), dtype=jnp.float64).at[2, 1].set(0.5)  # 5 mm/hr convective rain
    cm = CloudMet3D(
        qc=_bcast3(col["qc"]),
        qi=_bcast3(col["qi"]),
        qr=_bcast3(col["qr"]),
        qs=_bcast3(col["qs"]),
        qg=_bcast3(col["qg"]),
        rn=jnp.zeros((ny, nx), dtype=jnp.float64),
        rc=rc,
        lwmask=jnp.ones((ny, nx), dtype=jnp.float64),
    )
    props = compute_acm_cloud_props_3d(temp, pres, h2o, zf, zh, pbl, cm, 12000.0)
    assert props.acm_clouds.shape == (ny, nx)
    assert float(props.acm_clouds[2, 1]) > 0.0
    assert float(jnp.sum(props.acm_qc[:, 2, 1])) > 0.0
    assert float(jnp.sum(props.acm_qr[:, 2, 1])) > 0.0  # below-cloud rainwater for raining cloud
    # Non-raining cells must have strictly zero below-cloud ACM_QR and ACM_QG
    assert float(jnp.max(props.acm_qr[:, 0, 0])) == 0.0
    assert float(jnp.max(props.acm_qg[:, 0, 0])) == 0.0


def test_phot_cloud_optics_physics_invariants() -> None:
    """Verify optical attenuation monotonicity, blending endpoints, and CFRAC_2D filter."""
    model = CB6r5Model.from_def()
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()
    col = _make_sample_column()
    nz = col["ta"].shape[0]
    pres_atm = col["pres_pa"] / STDATMPA
    mscale = 1.0e3 * col["dens_kg"]

    # 1. Increasing aggregate hydrometeor loading monotonically attenuates surface J(NO2)
    j_no2_vals = []
    for scale in (0.0, 0.5, 2.0):
        rj = phot_column(
            phot_table, optics_table, col["ta"], pres_atm, col["zf"], col["zh"],
            col["o3_ppm"], col["no2_ppm"], 0.75,
            lwc=mscale * col["qc"], iwc=mscale * col["qi"],
            rwc=scale * mscale * col["qr"], swc=scale * mscale * col["qs"], gwc=scale * mscale * col["qg"],
            cldfrac=col["cfrac_in"],
        )
        j_no2_vals.append(float(rj[0, phot_table.idx_no2]))
    assert j_no2_vals[0] > j_no2_vals[1] > j_no2_vals[2] > 0.0

    # 2. ACM blending linearity: acm_clouds=0 -> rj_res, acm_clouds=1 -> rj_acm, 0.5 -> exact midpoint
    acm_cf = np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0])
    acm_lwc = np.array([0.0, 0.0, 0.6, 0.8, 0.3, 0.0, 0.0, 0.0])
    acm_iwc = np.array([0.0, 0.0, 0.0, 0.1, 0.4, 0.0, 0.0, 0.0])
    acm_rwc = np.array([0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    acm_gwc = np.array([0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    rjs = {}
    for w in (0.0, 0.5, 1.0):
        rjs[w] = np.asarray(
            phot_column(
                phot_table, optics_table, col["ta"], pres_atm, col["zf"], col["zh"],
                col["o3_ppm"], col["no2_ppm"], 0.75,
                lwc=mscale * col["qc"], iwc=mscale * col["qi"],
                rwc=mscale * col["qr"], swc=mscale * col["qs"], gwc=mscale * col["qg"],
                cldfrac=col["cfrac_in"],
                acm_clouds=w, acm_cfrac=acm_cf, acm_lwc=acm_lwc, acm_iwc=acm_iwc,
                acm_rwc=acm_rwc, acm_gwc=acm_gwc,
            )
        )
    np.testing.assert_allclose(rjs[0.5], 0.5 * (rjs[0.0] + rjs[1.0]), rtol=1.0e-14, atol=1.0e-15)

    # 3. CFRAC_2D thickness filter: < 1.0 m cloudy layer is zeroed; >= 1.0 m is kept
    zf_thin = jnp.array([0.5, 100.0, 500.0], dtype=jnp.float64)
    cf_thin = jnp.array([0.4, 0.0, 0.0], dtype=jnp.float64)
    np.testing.assert_array_equal(np.asarray(apply_cfrac_2d_filter(cf_thin, zf_thin)), 0.0)
    cf_thick = jnp.array([0.0, 0.4, 0.0], dtype=jnp.float64)
    np.testing.assert_array_equal(np.asarray(apply_cfrac_2d_filter(cf_thick, zf_thin)), np.asarray(cf_thick))

    # 4. aggreg_size_effective returns dmin for q <= 1e-4 and grows monotonically for q > 1e-4
    qs = jnp.array([0.0, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-1, 1.0], dtype=jnp.float64)
    deff_s = np.asarray(aggreg_size_effective(2, qs))
    assert np.all(np.isfinite(deff_s))
    np.testing.assert_allclose(deff_s[:3], 887.873, rtol=1.0e-14)
    assert deff_s[5] > deff_s[4] > deff_s[3] > 0.0


def test_phot_cloud_optics_first_and_second_order_ad_vs_fd_and_edges() -> None:
    """Verify 1st- and 2nd-order AD parity vs centered FD + finite AD on extreme edge cases."""
    model = CB6r5Model.from_def()
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()

    col = _make_sample_column()
    nz, ny, nx = col["ta"].shape[0], 4, 2
    mscale = 1.0e3 * col["dens_kg"]

    def _b3(v: np.ndarray) -> jax.Array:
        return jnp.broadcast_to(jnp.asarray(v)[:, None, None], (nz, ny, nx))

    temp = _b3(col["ta"])
    pres = _b3(col["pres_pa"] / STDATMPA)
    zf = _b3(col["zf"])
    zh = _b3(col["zh"])
    o3 = _b3(col["o3_ppm"])
    no2 = _b3(col["no2_ppm"])
    qv = _b3(col["qv"])
    qc = _b3(col["qc"])
    qi = _b3(col["qi"])
    qr = _b3(col["qr"])
    qs = _b3(col["qs"])
    qg = _b3(col["qg"])
    mscale_3d = _b3(mscale)
    cos_sza = jnp.full((ny, nx), 0.72, dtype=jnp.float64)

    # Chunk 0 clear (rows 0..1), Chunk 1 convective (rows 2..3)
    acm_cfrac = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[1:5, 2:, :].set(0.45)
    acm_lwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[2:5, 2:, :].set(0.45)
    acm_iwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[4, 2:, :].set(0.18)
    acm_rwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[1, 2:, :].set(0.20)
    acm_gwc = jnp.zeros((nz, ny, nx), dtype=jnp.float64).at[1, 2:, :].set(0.08)

    def _loss(s_o3: jax.Array, s_agg: jax.Array, w_acm_val: jax.Array) -> jax.Array:
        cf = apply_cfrac_2d_filter(
            compute_cfrac_3d(temp, pres * STDATMPA, qv, qc, qi, qs * s_agg, qg * s_agg),
            zf,
        )
        acm_clds = jnp.zeros((ny, nx), dtype=jnp.float64).at[2:, :].set(w_acm_val)
        rj = phot_3d_step(
            phot_table, optics_table, temp, pres, zf, zh,
            o3 * s_o3, no2, cos_sza,
            lwc=qc * mscale_3d, iwc=qi * mscale_3d,
            rwc=qr * mscale_3d * s_agg, swc=qs * mscale_3d * s_agg, gwc=qg * mscale_3d * s_agg,
            cldfrac=cf,
            acm_clouds=acm_clds, acm_cfrac=acm_cfrac,
            acm_lwc=acm_lwc, acm_iwc=acm_iwc, acm_rwc=acm_rwc, acm_gwc=acm_gwc,
            chunk_y=2,
            checkpoint_chunks=True,
        )
        return jnp.sum(rj[0, ..., phot_table.idx_no2] ** 2) + 10.0 * jnp.sum(rj[0, ..., phot_table.idx_o3o1d])

    primals = (
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(0.45, dtype=jnp.float64),
    )
    tangents = (
        jnp.asarray(0.2, dtype=jnp.float64),
        jnp.asarray(0.3, dtype=jnp.float64),
        jnp.asarray(0.1, dtype=jnp.float64),
    )

    g1 = jax.grad(_loss, argnums=(0, 1, 2))(*primals)
    d1_ad = float(sum(g * v for g, v in zip(g1, tangents)))
    eps = 1.0e-5
    d1_fd = float(
        (
            _loss(*(p + eps * v for p, v in zip(primals, tangents)))
            - _loss(*(p - eps * v for p, v in zip(primals, tangents)))
        )
        / (2.0 * eps)
    )
    np.testing.assert_allclose(d1_ad, d1_fd, rtol=1.0e-6, atol=1.0e-10)

    _, hvp = jax.jvp(
        lambda a, b, c: jax.grad(_loss, argnums=(0, 1, 2))(a, b, c),
        primals,
        tangents,
    )
    d2_ad = float(sum(h * v for h, v in zip(hvp, tangents)))
    gp = jax.grad(_loss, argnums=(0, 1, 2))(*(p + eps * v for p, v in zip(primals, tangents)))
    gm = jax.grad(_loss, argnums=(0, 1, 2))(*(p - eps * v for p, v in zip(primals, tangents)))
    d2_fd = float((sum(g * v for g, v in zip(gp, tangents)) - sum(g * v for g, v in zip(gm, tangents))) / (2.0 * eps))
    np.testing.assert_allclose(d2_ad, d2_fd, rtol=1.0e-4, atol=1.0e-8)

    # Edge cases: zero hydrometeors, zero acm_clouds (clear-sky skip branch), zero qv, nighttime
    for edge_primals in [
        (jnp.asarray(1.0), jnp.asarray(0.0), jnp.asarray(0.0)),
        (jnp.asarray(1.0), jnp.asarray(1.0e-4), jnp.asarray(0.0)),
    ]:
        ge = jax.grad(_loss, argnums=(0, 1, 2))(*edge_primals)
        _, he = jax.jvp(
            lambda a, b, c: jax.grad(_loss, argnums=(0, 1, 2))(a, b, c),
            edge_primals,
            tangents,
        )
        for val in (*ge, *he):
            assert np.isfinite(float(val))

    # Zero QV + nighttime edge check
    def _night_loss(q_scale: jax.Array) -> jax.Array:
        cf0 = compute_cfrac_3d(temp, pres * STDATMPA, qv * q_scale, qc * q_scale, qi * q_scale)
        rj0 = phot_3d_step(
            phot_table, optics_table, temp, pres, zf, zh, o3, no2,
            jnp.full((ny, nx), -0.2, dtype=jnp.float64),
            lwc=qc * mscale_3d * q_scale, iwc=qi * mscale_3d * q_scale,
            rwc=qr * mscale_3d * q_scale, swc=qs * mscale_3d * q_scale, gwc=qg * mscale_3d * q_scale,
            cldfrac=cf0,
            acm_clouds=jnp.full((ny, nx), 0.3, dtype=jnp.float64),
            acm_cfrac=acm_cfrac, acm_lwc=acm_lwc, acm_iwc=acm_iwc, acm_rwc=acm_rwc, acm_gwc=acm_gwc,
            chunk_y=2,
        )
        return jnp.sum(rj0)

    z0 = jnp.asarray(0.0, dtype=jnp.float64)
    assert float(jax.grad(_night_loss)(z0)) == 0.0
    assert float(jax.grad(jax.grad(_night_loss))(z0)) == 0.0


def test_phot_cloud_optics_driver_integration_and_zero_recompile() -> None:
    """Verify driver_3d wiring + zero hour-0->hour-1 recompilation in adjoint & HVP."""
    from cmaq_jax.driver_3d import (
        Grid3D,
        Met3D,
        PhotMet3D,
        State3D,
        run_3d_hour,
        run_hourly_adjoint,
        run_hourly_hvp,
    )
    from cmaq_jax.solvers.ros3 import ROS3Config

    model = CB6r5Model.from_def()
    phot_table = load_csqy_data(model.mech)
    optics_table = load_optics_data()

    col = _make_sample_column()
    nz, ny, nx = col["ta"].shape[0], 4, 2
    n_spc = model.mech.n_species
    o3_idx = model.mech.species_index["O3"]
    no2_idx = model.mech.species_index["NO2"]
    no_idx = model.mech.species_index["NO"]

    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.linspace(1.0, 0.15, nz + 1, dtype=jnp.float64),
        msfd2=jnp.ones((ny + 1, nx + 1), dtype=jnp.float64),
    )

    def _b3(v: np.ndarray) -> jax.Array:
        return jnp.broadcast_to(jnp.asarray(v)[:, None, None], (nz, ny, nx))

    def _mk_met(rc_val: float, cos_val: float) -> Met3D:
        temp = _b3(col["ta"])
        pres = _b3(col["pres_pa"] / STDATMPA)
        dens = _b3(col["dens_kg"])
        h2o = _b3(col["qv"] * (1.0e6 / MVOMA))
        mscale = 1.0e3 * dens
        # PhotMet3D with cldfrac=None (matching real 12SE1 -> triggers online CAL_CFRAC_3D)
        pm = PhotMet3D(
            cos_sza=jnp.full((ny, nx), cos_val, dtype=jnp.float64),
            rsqd=jnp.asarray(1.033, dtype=jnp.float64),
            zsfc=jnp.full((ny, nx), 150.0, dtype=jnp.float64),
            total_o3_col=jnp.full((ny, nx), 305.0, dtype=jnp.float64),
            lwc=_b3(col["qc"]) * mscale,
            iwc=_b3(col["qi"]) * mscale,
            cldfrac=None,
        )
        rc = jnp.zeros((ny, nx), dtype=jnp.float64).at[2:, :].set(rc_val)
        cm = CloudMet3D(
            qc=_b3(col["qc"]),
            qi=_b3(col["qi"]),
            qr=_b3(col["qr"]),
            qs=_b3(col["qs"]),
            qg=_b3(col["qg"]),
            rn=jnp.zeros((ny, nx), dtype=jnp.float64),
            rc=rc,
            lwmask=jnp.ones((ny, nx), dtype=jnp.float64),
        )
        emis = jnp.zeros((ny, nx, n_spc), dtype=jnp.float64).at[..., no_idx].set(5.0e-5)
        return Met3D(
            rhoj=dens * 1.0e4,
            u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
            v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
            bcon=None,
            zf=_b3(col["zf"]),
            zh=_b3(col["zh"]),
            kz=jnp.broadcast_to(jnp.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.2, 0.0])[:, None, None], (nz, ny, nx)),
            pbl=jnp.full((ny, nx), 1500.0, dtype=jnp.float64),
            hol=jnp.full((ny, nx), -2.0, dtype=jnp.float64),
            convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
            lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
            temp=temp,
            pres=pres,
            h2o=h2o,
            rj=None,
            het=jnp.zeros((nz, ny, nx, model.rtab.n_hetero), dtype=jnp.float64),
            seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
            lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
            vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
            emis=emis,
            airdens=dens,
            phot_met=pm,
            cloud_met=cm,
        )

    m0 = _mk_met(0.5, 0.72)
    m1 = _mk_met(0.8, 0.65)
    conc = jnp.full((nz, ny, nx, n_spc), 1.0e-30, dtype=jnp.float64)
    conc = conc.at[..., o3_idx].set(_b3(col["o3_ppm"]))
    conc = conc.at[..., no2_idx].set(_b3(col["no2_ppm"]))
    conc = conc.at[..., no_idx].set(0.002)
    state0 = State3D.from_conc(conc)
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64)

    hr_on = run_3d_hour(
        model.rtab, model.ktab, state0, m0, grid, met_end=m1,
        n_steps=1, dt_sec=120.0, ros3_config=cfg, sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
        enable_aero=False, enable_cldproc=False,
        phot_table=phot_table, optics_table=optics_table, o3_idx=o3_idx, no2_idx=no2_idx,
        enable_inline_phot=True, enable_phot_cloud_optics=True, phot_use_acm_cloud=True,
        phot_chunk_y=2,
    )
    hr_off = run_3d_hour(
        model.rtab, model.ktab, state0, m0, grid, met_end=m1,
        n_steps=1, dt_sec=120.0, ros3_config=cfg, sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
        enable_aero=False, enable_cldproc=False,
        phot_table=phot_table, optics_table=optics_table, o3_idx=o3_idx, no2_idx=no2_idx,
        enable_inline_phot=True, enable_phot_cloud_optics=False,
        phot_chunk_y=2,
    )
    assert float(jnp.max(jnp.abs(hr_on.aconc[0, ..., o3_idx] - hr_off.aconc[0, ..., o3_idx]))) > 1.0e-6

    # Zero hour-0 -> hour-1 recompilation check in run_hourly_adjoint and run_hourly_hvp
    trace_count = {"n": 0}
    met_pairs = [(m0, m1), (m1, m0)]

    def _step_ctrl(st: State3D, scale: jax.Array, pair: tuple[Met3D, Met3D]):
        trace_count["n"] += 1
        ms, me = pair
        ms_s = dataclasses.replace(ms, emis=ms.emis.at[..., no_idx].multiply(scale[0]))
        me_s = dataclasses.replace(me, emis=me.emis.at[..., no_idx].multiply(scale[0]))
        return run_3d_hour(
            model.rtab, model.ktab, st, ms_s, grid, met_end=me_s,
            n_steps=1, dt_sec=120.0, ros3_config=cfg, sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
            enable_aero=False, enable_cldproc=False,
            phot_table=phot_table, optics_table=optics_table, o3_idx=o3_idx, no2_idx=no2_idx,
            enable_inline_phot=True, enable_phot_cloud_optics=True, phot_use_acm_cloud=True,
            phot_chunk_y=2,
        )

    def _loss(hr_out, w):
        return w * jnp.mean(hr_out.aconc[0, ..., o3_idx]) * 1.0e3

    ctrls = [jnp.array([1.0], dtype=jnp.float64), jnp.array([1.0], dtype=jnp.float64)]
    weights = [jnp.asarray(0.5, dtype=jnp.float64), jnp.asarray(0.5, dtype=jnp.float64)]

    adj = run_hourly_adjoint(
        _step_ctrl, state0, ctrls, 2,
        hour_static=lambda i: met_pairs[i],
        hour_loss_fn=_loss,
        hour_loss_aux=weights,
        init_wdep=False,
    )
    assert trace_count["n"] == 2
    assert np.isfinite(float(adj.loss))
    assert all(np.all(np.isfinite(np.asarray(g))) for g in adj.hour_grads)
    assert adj.state0_grad.wdep is None
    assert jax.tree_util.tree_structure(adj.state0_grad) == jax.tree_util.tree_structure(state0)

    trace_count["n"] = 0
    zero_st = jax.tree_util.tree_map(jnp.zeros_like, state0)
    tangs = [jnp.array([1.0], dtype=jnp.float64), jnp.array([1.0], dtype=jnp.float64)]
    hvp = run_hourly_hvp(
        _step_ctrl, state0, zero_st, ctrls, tangs, 2,
        hour_static=lambda i: met_pairs[i],
        hour_loss_fn=_loss,
        hour_loss_aux=weights,
        init_wdep=False,
    )
    assert trace_count["n"] == 2
    assert np.isfinite(float(hvp.loss_dot))
    assert all(np.all(np.isfinite(np.asarray(h))) for h in hvp.hour_hvps)
    assert hvp.state0_hvp.wdep is None
    assert jax.tree_util.tree_structure(hvp.state0_hvp) == jax.tree_util.tree_structure(state0)


def test_phot_cloud_optics_real_12se1_hour_sanity() -> None:
    """Sanity-check CAL_CFRAC_3D & ACM subgrid clouds on real 12SE1 35x80x100 MCIP if staged."""
    netCDF4 = pytest.importorskip("netCDF4")
    raw_root = REPO_ROOT / "data" / "12se1_raw" / "CMAQv6.0_2022_12SE1_Benchmark_2day" / "2022_12SE1"
    met3d_p = raw_root / "met" / "mcipv5.3.3" / "METCRO3D_220701.nc"
    met2d_p = raw_root / "met" / "mcipv5.3.3" / "METCRO2D_220701.nc"
    gcro_p = raw_root / "met" / "mcipv5.3.3" / "GRIDCRO2D_220701.nc"
    if not all(p.is_file() for p in (met3d_p, met2d_p, gcro_p)):
        pytest.skip("Local 12SE1 raw benchmark files not staged.")

    with netCDF4.Dataset(met3d_p) as d3, netCDF4.Dataset(met2d_p) as d2, netCDF4.Dataset(gcro_p) as dg:
        t = 18
        ta = np.asarray(d3.variables["TA"][t], dtype=np.float64)
        pres_pa = np.asarray(d3.variables["PRES"][t], dtype=np.float64)
        qv = np.asarray(d3.variables["QV"][t], dtype=np.float64)
        zf = np.asarray(d3.variables["ZF"][t], dtype=np.float64)
        zh = np.asarray(d3.variables["ZH"][t], dtype=np.float64)
        qc = np.asarray(d3.variables["QC"][t], dtype=np.float64)
        qi = np.asarray(d3.variables["QI"][t], dtype=np.float64)
        qr = np.asarray(d3.variables["QR"][t], dtype=np.float64)
        qs = np.asarray(d3.variables["QS"][t], dtype=np.float64)
        qg = np.asarray(d3.variables["QG"][t], dtype=np.float64)
        pbl = np.asarray(d2.variables["PBL"][t, 0], dtype=np.float64)
        rc = np.asarray(d2.variables["RC"][t, 0], dtype=np.float64)
        rn = np.asarray(d2.variables["RN"][t, 0], dtype=np.float64)
        lw = np.asarray(dg.variables["LWMASK"][0, 0], dtype=np.float64)

    cf = apply_cfrac_2d_filter(compute_cfrac_3d(ta, pres_pa, qv, qc, qi, qs, qg), zf)
    cf_np = np.asarray(cf)
    assert cf_np.shape == (35, 80, 100)
    assert np.all(np.isfinite(cf_np))
    assert np.all((cf_np >= 0.0) & (cf_np <= 1.0))
    assert np.any(cf_np > 0.0) and np.any(cf_np == 0.0)

    cm = CloudMet3D(
        qc=jnp.asarray(qc), qi=jnp.asarray(qi), qr=jnp.asarray(qr),
        qs=jnp.asarray(qs), qg=jnp.asarray(qg),
        rn=jnp.asarray(rn), rc=jnp.asarray(rc), lwmask=jnp.asarray(lw),
    )
    acm = compute_acm_cloud_props_3d(
        jnp.asarray(ta),
        jnp.asarray(pres_pa / STDATMPA),
        jnp.asarray(qv * (1.0e6 / MVOMA)),
        jnp.asarray(zf),
        jnp.asarray(zh),
        jnp.asarray(pbl),
        cm,
        12000.0,
    )
    acm_c = np.asarray(acm.acm_clouds)
    assert acm_c.shape == (80, 100)
    assert np.all(np.isfinite(acm_c))
    assert np.all((acm_c >= 0.0) & (acm_c <= 1.0))
    # Summer afternoon over SE US (18 UTC 2022-07-01) has both convective and clear columns
    assert np.any(acm_c > 0.0) and np.any(acm_c == 0.0)
