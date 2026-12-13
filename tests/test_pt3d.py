"""Fortran-parity, AD-gradient, physics-invariant, and E2E tests for PT3D plume rise."""

from __future__ import annotations

import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import run_3d_hour
from cmaq_jax.io_cmaq import (
    HourlyBundleLoader,
    preprocess_cmaq_netcdf_case,
)
from cmaq_jax.pt3d import (
    BTU2M4PS3,
    CONVPA,
    CPD,
    USTARMIN,
    compute_plume_lfrac,
    compute_pt3d_lfrac_batch,
    fire_plmris,
    map_stacks_to_grid,
    plmris,
    plsprd,
    preplm,
)
from cmaq_jax.solvers.ros3 import ROS3Config

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_PT3D_BIN = REPO_ROOT / "reference" / "fortran_pt3d" / "build" / "eval_pt3d"


def _standard_35layer_profile(regime: str) -> dict[str, np.ndarray | float]:
    """Construct realistic 35-layer CMAQ column meteorology for unstable/stable/neutral regimes."""
    nz = 35
    x3face = np.array(
        [
            1.000, 0.995, 0.990, 0.985, 0.980, 0.970, 0.960, 0.950, 0.940, 0.930,
            0.920, 0.910, 0.900, 0.880, 0.860, 0.840, 0.820, 0.800, 0.770, 0.740,
            0.700, 0.650, 0.600, 0.550, 0.500, 0.450, 0.400, 0.350, 0.300, 0.250,
            0.200, 0.150, 0.100, 0.050, 0.020, 0.000,
        ],
        dtype=np.float64,
    )
    psfc_pa = 100800.0
    vgtop = 5000.0
    pres_face_mb = (x3face * (psfc_pa - vgtop) + vgtop) * CONVPA
    # Hydrostatic approximate heights ZF(1..35) [m]
    zf = -7800.0 * np.log(pres_face_mb[1:] / pres_face_mb[0])
    zf_prev = np.concatenate([[0.0], zf[:-1]])
    zh = 0.5 * (zf_prev + zf)

    if regime == "unstable":
        # Superadiabatic near surface, mixed layer up to ~1400 m, capping inversion above
        ta = np.where(zh < 1400.0, 303.0 - 0.0102 * zh, 288.72 - 0.0055 * (zh - 1400.0))
        hfx_w = 240.0
        hmix = 1400.0
        ustar = 0.45
        uw = 3.5 + 0.0012 * zh
        vw = 1.5 + 0.0005 * zh
        tsfc = 303.5
    elif regime == "stable":
        # Nocturnal surface inversion (dT/dz > 0 up to 500 m, weakly stable aloft)
        ta = np.where(zh < 500.0, 288.0 + 0.012 * zh, 294.0 - 0.0045 * (zh - 500.0))
        hfx_w = -35.0
        hmix = 180.0
        ustar = 0.18
        uw = 2.5 + 0.0020 * zh
        vw = -1.2 + 0.0004 * zh
        tsfc = 287.5
    elif regime == "neutral":
        # Dry adiabatic lapse rate (~ -0.0098 K/m) and near-zero HFX
        ta = 295.0 - 0.0098 * zh
        hfx_w = 0.0
        hmix = 900.0
        ustar = 0.38
        uw = 6.0 + 0.0010 * zh
        vw = 2.0 + 0.0003 * zh
        tsfc = 295.0
    else:
        raise ValueError(regime)

    qv = 0.010 * np.exp(-zh / 2800.0)
    dens0 = psfc_pa / (287.075 * ta[0])
    return dict(
        zf=zf, zh=zh, ta=ta, qv=qv, uw=uw, vw=vw, pres_face_mb=pres_face_mb,
        hmix=hmix, hfx_w=hfx_w, psfc_pa=psfc_pa, tsfc=tsfc, ustar=ustar, dens0=dens0,
    )


def _run_fortran_pt3d(cases: list[dict]) -> list[dict[str, np.ndarray | float | int]]:
    if not FORTRAN_PT3D_BIN.exists():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_PT3D_BIN}")
    emlays = len(cases[0]["zf"])
    lines = [f"{len(cases)} {emlays}"]
    for c in cases:
        lines.append(
            f"{1 if c['fire'] else 0} {int(c['ipvert'])} "
            f"{c['hmix']:.16e} {c['hfx_w']:.16e} {c['psfc_pa']:.16e} {c['tsfc']:.16e} "
            f"{c['ustar']:.16e} {c['dens0']:.16e} "
            f"{c['stkht']:.16e} {c['stkdm']:.16e} {c['stktk']:.16e} {c['stkve']:.16e} "
            f"{c['hflux']:.16e} {c['acres']:.16e}"
        )
        for k in ("zf", "zh", "ta", "qv", "uw", "vw", "pres_face_mb"):
            lines.append(" ".join(f"{v:.16e}" for v in c[k]))
    proc = subprocess.run(
        [str(FORTRAN_PT3D_BIN)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == 2 * len(cases)
    results = []
    for i in range(len(cases)):
        h = out_lines[2 * i].split()
        lf = np.array([float(x) for x in out_lines[2 * i + 1].split()], dtype=np.float64)
        results.append(
            dict(
                lstk_1based=int(h[0]),
                lpbl_1based=int(h[1]),
                tstk=float(h[2]),
                wstk=float(h[3]),
                zplm=float(h[4]),
                zbot=float(h[5]),
                ztop=float(h[6]),
                lfrac=lf,
            )
        )
    return results


def test_pt3d_fortran_parity() -> None:
    """Verify <1e-11 float64 parity against untouched CMAQ preplm/plmris/fire_plmris/plsprd."""
    p_unst = _standard_35layer_profile("unstable")
    p_stab = _standard_35layer_profile("stable")
    p_neut = _standard_35layer_profile("neutral")

    cases = [
        # 0: Unstable tall EGU stack, IPVERT=0 (Turner)
        dict(**p_unst, fire=False, ipvert=0, stkht=145.0, stkdm=5.2, stktk=415.0, stkve=18.5, hflux=0.0, acres=0.0),
        # 1: Unstable tall EGU stack, IPVERT=1 (Gillani PLSPRD)
        dict(**p_unst, fire=False, ipvert=1, stkht=145.0, stkdm=5.2, stktk=415.0, stkve=18.5, hflux=0.0, acres=0.0),
        # 2: Stable nocturnal stack, IPVERT=0
        dict(**p_stab, fire=False, ipvert=0, stkht=95.0, stkdm=3.5, stktk=390.0, stkve=14.0, hflux=0.0, acres=0.0),
        # 3: Stable nocturnal stack, IPVERT=1 (PLSPRD)
        dict(**p_stab, fire=False, ipvert=1, stkht=95.0, stkdm=3.5, stktk=390.0, stkve=14.0, hflux=0.0, acres=0.0),
        # 4: Neutral boundary layer stack, IPVERT=0
        dict(**p_neut, fire=False, ipvert=0, stkht=110.0, stkdm=4.0, stktk=405.0, stkve=16.0, hflux=0.0, acres=0.0),
        # 5: Stack ABOVE shallow mixing height (HMIX=120 m < STKHT=180 m, HFX>0 -> ZMIX <= 0)
        dict(**{**p_unst, "hmix": 120.0}, fire=False, ipvert=0, stkht=180.0, stkdm=4.5, stktk=420.0, stkve=15.0, hflux=0.0, acres=0.0),
        # 6: Momentum-dominated cool stack (STKTK < TSTK -> BFLX <= 0 -> momentum rise only)
        dict(**p_unst, fire=False, ipvert=0, stkht=35.0, stkdm=2.0, stktk=295.0, stkve=12.0, hflux=0.0, acres=0.0),
        # 7: Short low-buoyancy combustion stack inside layer 1 triggering ZH(2) boost
        dict(**p_stab, fire=False, ipvert=0, stkht=8.0, stkdm=0.35, stktk=310.0, stkve=1.2, hflux=0.0, acres=0.0),
        # 8: Wildfire in unstable boundary layer (FIRE_PLMRIS + smoldering redistribution, IPVERT=0)
        dict(**p_unst, fire=True, ipvert=0, stkht=0.0, stkdm=0.0, stktk=0.0, stkve=0.0, hflux=8.5e5, acres=120.0),
        # 9: Prescribed fire in stable atmosphere with ACRES=0 (SFRACT=1.0) and IPVERT=1 (PLSPRD)
        dict(**p_stab, fire=True, ipvert=1, stkht=0.0, stkdm=0.0, stktk=0.0, stkve=0.0, hflux=2.5e5, acres=0.0),
        # 10: Inactive / zero-heat-flux fire (HFLUX=0 -> 100% layer 0)
        dict(**p_unst, fire=True, ipvert=0, stkht=0.0, stkdm=0.0, stktk=0.0, stkve=0.0, hflux=0.0, acres=5.0),
    ]

    fort_out = _run_fortran_pt3d(cases)

    for idx, (c, f) in enumerate(zip(cases, fort_out)):
        zf = jnp.asarray(c["zf"])[None, :]
        zh = jnp.asarray(c["zh"])[None, :]
        ta = jnp.asarray(c["ta"])[None, :]
        qv = jnp.asarray(c["qv"])[None, :]
        uw = jnp.asarray(c["uw"])[None, :]
        vw = jnp.asarray(c["vw"])[None, :]
        pf = jnp.asarray(c["pres_face_mb"])[None, :]
        hmix = jnp.array([c["hmix"]], dtype=jnp.float64)
        psfc_mb = jnp.array([c["psfc_pa"] * CONVPA], dtype=jnp.float64)
        tsfc = jnp.array([c["tsfc"]], dtype=jnp.float64)
        ustar = jnp.array([max(c["ustar"], USTARMIN)], dtype=jnp.float64)
        hfx_kin = jnp.array([c["hfx_w"] / (CPD * c["dens0"])], dtype=jnp.float64)
        stkht = jnp.array([c["stkht"]], dtype=jnp.float64)
        stkdm = jnp.array([c["stkdm"]], dtype=jnp.float64)
        stktk = jnp.array([c["stktk"]], dtype=jnp.float64)
        stkve = jnp.array([c["stkve"]], dtype=jnp.float64)
        bflx = jnp.array([c["hflux"] * BTU2M4PS3], dtype=jnp.float64)
        acres = jnp.array([c["acres"]], dtype=jnp.float64)

        lstk, lpbl, tstk, wstk, dthdz, wspd = preplm(
            zf, zh, ta, qv, uw, vw, pf, hmix, psfc_mb, tsfc, stkht, fire_flag=c["fire"]
        )
        if c["fire"]:
            zplm, wstk_out = fire_plmris(lstk, hfx_kin, hmix, bflx, tstk, ustar, dthdz, ta, wspd, zf, wstk)
        else:
            zplm, wstk_out = plmris(
                lstk, hfx_kin, hmix, stkdm, stkht, stktk, stkve,
                tstk, ustar, dthdz, ta, wspd, zf, zh, wstk,
            )
        if c["ipvert"] == 0:
            if c["fire"]:
                ztop, zbot = 1.5 * zplm, 0.5 * zplm
            else:
                ztop = stkht + 1.5 * (zplm - stkht)
                zbot = stkht + 0.5 * (zplm - stkht)
        else:
            ztop, zbot = plsprd(dthdz, zf, zplm)

        lfrac = compute_plume_lfrac(
            zbot, ztop, zf,
            fire_flag=c["fire"],
            acres=acres if c["fire"] else None,
            bflx=bflx if c["fire"] else None,
        )

        lf_j = np.asarray(lfrac[0])
        if not (c["fire"] and c["hflux"] <= 0.0):
            assert int(lstk[0]) + 1 == f["lstk_1based"], f"case {idx} lstk mismatch"
            assert int(lpbl[0]) + 1 == f["lpbl_1based"], f"case {idx} lpbl mismatch"
            for name, val_j, val_f in [
                ("tstk", float(tstk[0]), f["tstk"]),
                ("wstk", float(wstk_out[0]), f["wstk"]),
                ("zplm", float(zplm[0]), f["zplm"]),
                ("zbot", float(zbot[0]), f["zbot"]),
                ("ztop", float(ztop[0]), f["ztop"]),
            ]:
                rel = abs(val_j - val_f) / max(abs(val_f), 1.0e-30)
                assert rel < 1.0e-11, f"case {idx} {name} rel_err={rel:.3e} (jax={val_j}, fort={val_f})"

        lf_err = np.max(np.abs(lf_j - f["lfrac"]))
        assert lf_err < 1.0e-11, f"case {idx} LFRAC max_abs_err={lf_err:.3e}"
        np.testing.assert_allclose(np.sum(lf_j), 1.0, atol=1.0e-12)


def test_pt3d_grad_and_physics_invariants() -> None:
    """Verify jax.grad vs central finite differences and PT3D physics/edge-case invariants."""
    p_unst = _standard_35layer_profile("unstable")
    p_stab = _standard_35layer_profile("stable")
    zf = jnp.stack([p_unst["zf"], p_stab["zf"]], axis=0)
    zh = jnp.stack([p_unst["zh"], p_stab["zh"]], axis=0)
    ta = jnp.stack([p_unst["ta"], p_stab["ta"]], axis=0)
    qv = jnp.stack([p_unst["qv"], p_stab["qv"]], axis=0)
    uw = jnp.stack([p_unst["uw"], p_stab["uw"]], axis=0)
    vw = jnp.stack([p_unst["vw"], p_stab["vw"]], axis=0)
    pf = jnp.stack([p_unst["pres_face_mb"], p_stab["pres_face_mb"]], axis=0)
    hmix = jnp.array([p_unst["hmix"], p_stab["hmix"]], dtype=jnp.float64)
    psfc_mb = jnp.array([p_unst["psfc_pa"] * CONVPA, p_stab["psfc_pa"] * CONVPA], dtype=jnp.float64)
    tsfc = jnp.array([p_unst["tsfc"], p_stab["tsfc"]], dtype=jnp.float64)
    ustar = jnp.array([p_unst["ustar"], p_stab["ustar"]], dtype=jnp.float64)
    hfx_kin = jnp.array(
        [p_unst["hfx_w"] / (CPD * p_unst["dens0"]), p_stab["hfx_w"] / (CPD * p_stab["dens0"])],
        dtype=jnp.float64,
    )
    stkht = jnp.array([145.0, 95.0], dtype=jnp.float64)
    stkdm = jnp.array([5.2, 3.5], dtype=jnp.float64)
    stktk = jnp.array([415.0, 390.0], dtype=jnp.float64)
    stkve = jnp.array([18.5, 14.0], dtype=jnp.float64)

    def loss_fn(ht_in, dm_in, tk_in, ve_in, ust_in, ta_in):
        lstk, _, tstk, wstk, dthdz, wspd = preplm(
            zf, zh, ta_in, qv, uw, vw, pf, hmix, psfc_mb, tsfc, ht_in, fire_flag=False
        )
        zplm, _ = plmris(
            lstk, hfx_kin, hmix, dm_in, ht_in, tk_in, ve_in,
            tstk, ust_in, dthdz, ta_in, wspd, zf, zh, wstk,
        )
        pltop, plbot = plsprd(dthdz, zf, zplm)
        return jnp.sum(zplm + 0.5 * (pltop + plbot))

    inputs = (stkht, stkdm, stktk, stkve, ustar, ta)
    grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5))(*inputs)
    for k, g in enumerate(grads):
        assert np.all(np.isfinite(np.asarray(g))), f"Non-finite PT3D grad at arg {k}"

    for arg_i, idx_s, eps, label in [
        (0, 0, 1.0e-3, "stkht[0]"),
        (1, 0, 1.0e-4, "stkdm[0]"),
        (1, 1, 1.0e-4, "stkdm[1]"),
        (2, 0, 1.0e-3, "stktk[0]"),
        (2, 1, 1.0e-3, "stktk[1]"),
        (3, 0, 1.0e-4, "stkve[0]"),
        (4, 0, 1.0e-5, "ustar[0]"),
    ]:
        xp = inputs[arg_i].at[idx_s].add(eps)
        xm = inputs[arg_i].at[idx_s].add(-eps)
        ap = list(inputs); ap[arg_i] = xp
        am = list(inputs); am[arg_i] = xm
        fd = float((loss_fn(*ap) - loss_fn(*am)) / (2.0 * eps))
        ad = float(grads[arg_i][idx_s])
        np.testing.assert_allclose(ad, fd, rtol=1.0e-5, atol=1.0e-8, err_msg=f"PT3D grad mismatch {label}")

    # Edge-case guard check: BADVAL3 (-9.999e36), zero/negative velocity, zero acres, zero hflux
    nz, ny, nx = 35, 2, 2
    bcast3 = lambda a: np.broadcast_to(a[:, None, None], (nz, ny, nx)).copy()
    bcast2 = lambda v: np.full((ny, nx), v, dtype=np.float64)
    x3face = np.linspace(1.0, 0.0, nz + 1)
    u_cs = np.broadcast_to(p_unst["uw"][:, None, None], (nz, ny, nx + 1)).copy()
    v_cs = np.broadcast_to(p_unst["vw"][:, None, None], (nz, ny + 1, nx)).copy()
    lf_edge, zp_edge, ptlays_edge = compute_pt3d_lfrac_batch(
        col_0=np.array([0, 1, 0, 1]),
        row_0=np.array([0, 0, 1, 1]),
        stkht=np.array([-9.999e36, 0.0, 50.0, 100.0]),
        stkdm=np.array([0.0, -1.0, 0.0, 3.0]),
        stktk=np.array([0.0, -9.999e36, 250.0, 280.0]),
        stkve=np.array([0.0, -5.0, 0.0, 10.0]),
        zf=bcast3(p_unst["zf"]), zh=bcast3(p_unst["zh"]),
        ta=bcast3(p_unst["ta"]), qv=bcast3(p_unst["qv"]),
        dens=np.full((nz, ny, nx), p_unst["dens0"]),
        u_cstag=u_cs, v_cstag=v_cs,
        hfx=bcast2(p_unst["hfx_w"]), pbl=bcast2(p_unst["hmix"]),
        temp2=bcast2(p_unst["tsfc"]), ustar=bcast2(0.01),
        prsfc=bcast2(p_unst["psfc_pa"]), x3face=x3face,
        fire_flag=False, ipvert=0,
    )
    assert np.all(np.isfinite(lf_edge)) and np.all(np.isfinite(zp_edge))
    assert np.all(lf_edge >= 0.0) and ptlays_edge >= 1
    np.testing.assert_allclose(np.sum(lf_edge, axis=-1), 1.0, atol=1.0e-12)

    # Fire edge cases: hflux=0, hflux<0, acres=0, acres=-9.999e36
    lf_fire, zp_fire, _ = compute_pt3d_lfrac_batch(
        col_0=np.array([0, 1, 0, 1]),
        row_0=np.array([0, 0, 1, 1]),
        stkht=np.full(4, -9.999e36), stkdm=np.zeros(4), stktk=np.zeros(4), stkve=np.zeros(4),
        zf=bcast3(p_unst["zf"]), zh=bcast3(p_unst["zh"]),
        ta=bcast3(p_unst["ta"]), qv=bcast3(p_unst["qv"]),
        dens=np.full((nz, ny, nx), p_unst["dens0"]),
        u_cstag=u_cs, v_cstag=v_cs,
        hfx=bcast2(p_unst["hfx_w"]), pbl=bcast2(p_unst["hmix"]),
        temp2=bcast2(p_unst["tsfc"]), ustar=bcast2(p_unst["ustar"]),
        prsfc=bcast2(p_unst["psfc_pa"]), x3face=x3face,
        fire_flag=True,
        hflux=np.array([0.0, -100.0, 5.0e5, 5.0e5]),
        acres=np.array([10.0, 10.0, 0.0, -9.999e36]),
        ipvert=0,
    )
    assert np.all(np.isfinite(lf_fire)) and np.all(np.isfinite(zp_fire))
    assert np.all(lf_fire >= 0.0)
    np.testing.assert_allclose(np.sum(lf_fire, axis=-1), 1.0, atol=1.0e-12)
    # Inactive fires (hflux <= 0) put 100% in layer 0
    np.testing.assert_allclose(lf_fire[:2, 0], 1.0, atol=1.0e-15)

    # Coordinate mapping check (STK_PRMS.F)
    src_idx, c0, r0 = map_stacks_to_grid(
        np.array([-100.0, 0.0, 11999.0, 12000.0, 24000.0]),
        np.array([5000.0, 0.0, 23999.0, 12000.0, 5000.0]),
        xorig=0.0, yorig=0.0, xcell=12000.0, ycell=12000.0, nx=2, ny=2,
    )
    np.testing.assert_array_equal(src_idx, [1, 2, 3])
    np.testing.assert_array_equal(c0, [0, 0, 1])
    np.testing.assert_array_equal(r0, [0, 1, 1])


def _create_ioapi_nc(path: Path, *, timestamps: list[tuple[int, int]], dims: dict[str, int], attrs=None):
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


def test_pt3d_io_cmaq_multilayer_end_to_end(tmp_path: Path) -> None:
    """Verify PT3D + DESID (including PT_FIRES PCVOC=0) -> multi-layer bundle -> run_3d_hour."""
    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    nz, ny, nx = 6, 2, 2
    dx = 12000.0
    ts_list = [(2022182, 160000), (2022182, 170000)]
    x3face = np.array([1.0, 0.99, 0.97, 0.93, 0.85, 0.70, 0.50], dtype=np.float32)
    zf_1d = np.array([40.0, 120.0, 300.0, 700.0, 1600.0, 3200.0], dtype=np.float32)
    zh_1d = np.array([20.0, 80.0, 210.0, 500.0, 1150.0, 2400.0], dtype=np.float32)
    ta_1d = np.array([302.0, 301.2, 299.4, 295.6, 289.0, 279.0], dtype=np.float32)
    p_1d = np.array([100800.0, 99800.0, 97800.0, 93800.0, 86000.0, 71000.0], dtype=np.float32)
    d_1d = p_1d / (287.075 * ta_1d)

    gcro = tmp_path / "GRIDCRO2D.nc"
    with _create_ioapi_nc(
        gcro, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny, "COL": nx},
        attrs={"XCELL": dx, "YCELL": dx, "XORIG": 100000.0, "YORIG": 200000.0},
    ) as ds:
        for k, v in [("LAT", 34.0), ("LON", -84.0), ("LWMASK", 1.0)]:
            ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = v

    gdot = tmp_path / "GRIDDOT2D.nc"
    with _create_ioapi_nc(gdot, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": ny + 1, "COL": nx + 1}) as ds:
        ds.createVariable("MSFD2", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 1.0

    m3d = tmp_path / "METCRO3D.nc"
    with _create_ioapi_nc(
        m3d, timestamps=ts_list, dims={"LAY": nz, "ROW": ny, "COL": nx},
        attrs={"VGLVLS": x3face, "VGTOP": 5000.0},
    ) as ds:
        for k, a in [("ZF", zf_1d), ("ZH", zh_1d), ("TA", ta_1d), ("PRES", p_1d), ("DENS", d_1d)]:
            ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = np.broadcast_to(
                a[None, :, None, None], (2, nz, ny, nx)
            )
        ds.createVariable("DENSA_J", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 8500.0
        ds.createVariable("QV", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 0.012

    mdot = tmp_path / "METDOT3D.nc"
    with _create_ioapi_nc(mdot, timestamps=ts_list, dims={"LAY": nz, "ROW": ny + 1, "COL": nx + 1}) as ds:
        ds.createVariable("UWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 4.0
        ds.createVariable("VWINDC", "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = 1.5

    m2d = tmp_path / "METCRO2D.nc"
    with _create_ioapi_nc(m2d, timestamps=ts_list, dims={"LAY": 1, "ROW": ny, "COL": nx}) as ds:
        for k, val in [
            ("PBL", 1200.0), ("USTAR", 0.42), ("HFX", 200.0), ("LH", 180.0),
            ("TEMP2", 302.5), ("TEMPG", 304.0), ("Q2", 0.012), ("PRSFC", 101000.0),
            ("RADYNI", 1.0 / 35.0), ("RSTOMI", 1.0 / 120.0), ("LAI", 3.0), ("VEG", 0.8),
        ]:
            ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    icon = tmp_path / "ICON.nc"
    with _create_ioapi_nc(icon, timestamps=[(2022182, 160000)], dims={"LAY": nz, "ROW": ny, "COL": nx}) as ds:
        for spc, val in [
            ("O3", 0.045), ("NO", 0.001), ("NO2", 0.005), ("SO2", 0.001),
            ("ASO4J", 2.0), ("APOCJ", 1.5), ("NUMACC", 1.0e9), ("SRFACC", 1.0e-4),
        ]:
            ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    # Elevated EGU stack group (2 stacks: 1 inside grid at (row=0, col=1), 1 outside grid!)
    sg_egu = tmp_path / "stack_groups_ptegu.nc"
    with _create_ioapi_nc(sg_egu, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": 2, "COL": 1}) as ds:
        for k, vals in [
            ("XLOCA", [100000.0 + 18000.0, 50000.0]),   # stack 0 -> col=1; stack 1 -> out of domain
            ("YLOCA", [200000.0 + 6000.0, 206000.0]),   # stack 0 -> row=0
            ("STKHT", [150.0, 100.0]),
            ("STKDM", [5.0, 4.0]),
            ("STKTK", [420.0, 400.0]),
            ("STKVE", [18.0, 15.0]),
        ]:
            v = ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v[0, 0, :, 0] = vals

    inln_egu = tmp_path / "inln_mole_ptegu.nc"
    with _create_ioapi_nc(inln_egu, timestamps=ts_list, dims={"LAY": 1, "ROW": 2, "COL": 1}) as ds:
        for k, val, u in [
            ("NO", 10.0, "moles/s"),
            ("SO2", 20.0, "moles/s"),
            ("POC", 8.0, "g/s"),
            ("PSO4", 12.0, "g/s"),
        ]:
            v = ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = u
            # Vary hour 1 emission vs hour 0 (and give out-of-domain stack 1 huge value to ensure filtered!)
            v[0, 0, :, 0] = [val, 9999.0]
            v[1, 0, :, 0] = [val * 1.2, 9999.0]

    # Fire point stream (1 fire inside grid at (row=1, col=0) with large POC -> PCVOC must be 0!)
    sg_fire = tmp_path / "stack_groups_ptfire.nc"
    with _create_ioapi_nc(sg_fire, timestamps=[(2022182, 0)], dims={"LAY": 1, "ROW": 1, "COL": 1}) as ds:
        for k, val in [
            ("XLOCA", 100000.0 + 6000.0),
            ("YLOCA", 200000.0 + 18000.0),
            ("STKHT", -9.999e36),
            ("ACRESBURNED", 80.0),
        ]:
            ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val

    inln_fire = tmp_path / "inln_mole_ptfire.nc"
    with _create_ioapi_nc(inln_fire, timestamps=ts_list, dims={"LAY": 1, "ROW": 1, "COL": 1}) as ds:
        for k, val, u in [
            ("HFLUX", 4.0e5, "BTU/hr"),
            ("CO", 50.0, "moles/s"),
            ("POC", 100.0, "g/s"),
        ]:
            v = ds.createVariable(k, "f4", ("TSTEP", "LAY", "ROW", "COL"))
            v.units = u
            v[:] = val

    b_dir = tmp_path / "bundle_pt3d"
    preprocess_cmaq_netcdf_case(
        b_dir,
        gridcro2d_path=gcro,
        griddot2d_path=gdot,
        metcro3d_path=m3d,
        metdot3d_path=mdot,
        metcro2d_path=m2d,
        icon_path=icon,
        pt3d_streams=[
            ("PT_EGU", sg_egu, inln_egu),
            ("PT_FIRES", sg_fire, inln_fire),
        ],
        enable_pt3d=True,
        enable_desid=True,
        mech_species=model.mech.species,
        aero_table=aero_map.aero_table,
        nr_names=aero_map.nr_names,
    )

    loader = HourlyBundleLoader(b_dir, n_spc=model.mech.n_species, prefetch=False)
    assert loader.max_emis_lays is not None and loader.max_emis_lays >= 2
    met0 = loader.load_hour(0)
    met1 = loader.load_hour(1)
    assert met0.emis.ndim == 4 and met0.emis.shape == met1.emis.shape
    assert met0.aero_emis is not None and met0.aero_emis.mass.ndim == 5

    gas_idx = model.mech.species_index
    e0 = np.asarray(met0.emis)
    # EGU at (row=0, col=1) must inject NO/SO2 into elevated layers (L >= 1), NOT only surface!
    assert float(np.sum(e0[1:, 0, 1, gas_idx["SO2"]])) > 0.0
    assert float(np.sum(e0[:, 0, 0, gas_idx["SO2"]])) == 0.0
    # PT_FIRES at (row=1, col=0) must have CO > 0, VSVPO1 > 0, and PCVOC == 0 (DESID fire override!)
    assert float(np.sum(e0[:, 1, 0, gas_idx["CO"]])) > 0.0
    assert float(np.sum(e0[:, 1, 0, gas_idx["VSVPO1"]])) > 0.0
    assert float(np.sum(e0[:, 1, 0, gas_idx["PCVOC"]])) == 0.0
    # EGU at (row=0, col=1) has PCVOC > 0 (from industrial POC = 8 g/s)
    assert float(np.sum(e0[:, 0, 1, gas_idx["PCVOC"]])) > 0.0

    # Mass conservation: convert elevated SO2 [ppmV/s] back to [mol/s] across layers -> exact 20.0 mol/s!
    ds_lay = np.abs(np.diff(x3face.astype(np.float64)))[: e0.shape[0]]
    n_air_mol = (8500.0 * ds_lay * 1.0e3 / 28.9628) * (dx * dx)
    so2_mol_s_recovered = float(np.sum(e0[:, 0, 1, gas_idx["SO2"]] * 1.0e-6 * n_air_mol))
    np.testing.assert_allclose(so2_mol_s_recovered, 20.0, rtol=1.0e-5)

    # End-to-end 3D run with multi-layer PT3D emissions + met_end interpolation!
    out = run_3d_hour(
        model.rtab,
        model.ktab,
        loader.init_state,
        met0,
        loader.grid,
        met_end=met1,
        n_steps=2,
        dt_sec=300.0,
        ros3_config=ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=64),
        sparse_pattern=model.sparse_lu,
        vdiff_n_substeps=2,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        aero_map=aero_map,
    )
    assert np.all(np.isfinite(np.asarray(out.state_end.conc)))
    assert out.aero_aconc is not None and np.all(np.isfinite(np.asarray(out.aero_aconc.mass)))
    # Elevated SO2 in layer > 0 at (row=0, col=1) increased noticeably above IC=0.001 ppmV
    assert float(jnp.max(out.state_end.conc[1:, :, :, gas_idx["SO2"]])) > 0.001
