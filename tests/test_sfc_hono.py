"""Verification tests for CMAQ v6.0 CTM_SFC_HONO (2 NO2 -> HONO + HNO3).

Verifies:
1. Exact float64 forward parity against untouched EPA CMAQ v6.0 Fortran:
   - M3Dry `vdiffacmx.F` (mode=0) and STAGE `STAGE_vdiffacmx.F` (mode=1)
   - Convective (`CONVCT=True`) and stable (`CONVCT=False`) boundary layers
   - Multi-substep `NLP > 1`, multi-layer emissions, both species orderings,
     and combined STAGE `ABFLUX` (`NH3` bidi) + `CTM_SFC_HONO`
2. Smooth `float64` `jax.grad` parity against central finite differences
   (including NaN-free behavior at `NO2 = 0` and `vd(HONO) = 0`)
3. Physics invariants (exact CMAQ stoichiometry limit, `NO2` loss without
   inflating `ddep[NO2]`, `HNO3` sticky surface deposition leaving `conc[HNO3]`
   invariant, `dd_conv=None` scaling parity, and bit-identical off-mode)
4. 3D driver wiring across `cb6r5_ae7_aq`, `cracmm2`, and `cracmm3` (gas-only
   and gas+NR+aerosol, `met.lai` / `stage_aero_met.lai` resolution, and strict
   errors when `lai` or `purb` is missing).
"""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from cmaq_jax.aero_data import AeroState, N_MODE, load_aero_table
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    StageAeroDepMet2D,
    State3D,
    run_3d_hour,
    run_hourly_adjoint,
    run_hourly_hvp,
    step_3d,
    vdiff_3d_step,
)
from cmaq_jax.io_cmaq import (
    HourlyBundleLoader,
    save_grid_bundle,
    save_hourly_met_bundle,
    save_init_state_bundle,
)
from cmaq_jax.state import ColumnMet, ColumnState
from cmaq_jax.vdiff import (
    cmaq_dd_conv,
    compute_sfc_hono_kno2,
    compute_sfc_hono_pldv,
    vdiff_step,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_BIN = REPO_ROOT / "reference" / "fortran_sfc_hono" / "build" / "eval_sfc_hono"


def _build_column_met(
    *,
    nz: int = 12,
    n_spc: int = 5,
    convct: bool = True,
    vd: np.ndarray | None = None,
    emis: np.ndarray | None = None,
    kz_scale: float = 1.0,
) -> tuple[ColumnMet, float]:
    dz = np.linspace(35.0, 220.0, nz, dtype=np.float64)
    zf = np.cumsum(dz)
    zh = np.concatenate([[0.5 * zf[0]], 0.5 * (zf[:-1] + zf[1:])])
    kz = np.zeros(nz, dtype=np.float64)
    if convct:
        kz[:-1] = kz_scale * np.linspace(12.0, 2.5, nz - 1)
        pbl = float(zf[5] + 25.0)
        hol = -8.5
        lcbl = 6
    else:
        kz[:-1] = kz_scale * np.linspace(0.6, 0.15, nz - 1)
        pbl = float(zf[1])
        hol = 2.0
        lcbl = 2

    if vd is None:
        vd = np.array([0.0025, 0.025, 0.012, 0.004, 0.015][:n_spc], dtype=np.float64)
    if emis is None:
        emis = np.zeros((2, n_spc), dtype=np.float64)
        emis[0, 0] = 1.5e-6  # NO2 surface emission [ppmV s^-1]
        emis[1, 0] = 3.0e-7

    met = ColumnMet(
        zf=jnp.asarray(zf),
        zh=jnp.asarray(zh),
        kz=jnp.asarray(kz),
        pbl=jnp.asarray(pbl, dtype=jnp.float64),
        hol=jnp.asarray(hol, dtype=jnp.float64),
        convct=jnp.asarray(convct, dtype=jnp.bool_),
        lcbl=jnp.asarray(lcbl, dtype=jnp.int32),
        temp=jnp.full((nz,), 295.0, dtype=jnp.float64),
        pres=jnp.full((nz,), 1.0, dtype=jnp.float64),
        h2o=jnp.full((nz,), 1.2e4, dtype=jnp.float64),
        rj=jnp.zeros((nz, 1), dtype=jnp.float64),
        het=jnp.zeros((nz, 1), dtype=jnp.float64),
        seawater=jnp.zeros((nz,), dtype=jnp.float64),
        lsunlight=jnp.zeros((nz,), dtype=jnp.bool_),
        vd=jnp.asarray(vd),
        emis=jnp.asarray(emis),
    )
    dens1 = 1.18
    return met, dens1


def _run_fortran_sfc_hono(
    *,
    mode: int,
    met: ColumnMet,
    conc0: np.ndarray,
    ddep0: np.ndarray,
    dd_conv: np.ndarray,
    bidi_emis: np.ndarray,
    dt_sec: float,
    dens1: float,
    lai: float,
    purb: float,
    sfc_hono: bool,
    no2_idx: int,
    hono_idx: int,
    hno3_idx: int,
    nh3_idx: int = -1,
) -> tuple[int, float, np.ndarray, np.ndarray]:
    if not FORTRAN_BIN.is_file():
        pytest.skip(f"Fortran reference harness not present: {FORTRAN_BIN}")
    nz, n_spc = conc0.shape
    emis_np = np.asarray(met.emis, dtype=np.float64)
    if emis_np.ndim == 1:
        emis_np = emis_np[None, :]
    desid_lays = emis_np.shape[0]

    with tempfile.TemporaryDirectory() as tmpdir:
        in_p = Path(tmpdir) / "in.bin"
        out_p = Path(tmpdir) / "out.bin"
        with open(in_p, "wb") as f:
            f.write(
                struct.pack(
                    "<11i",
                    int(mode),
                    int(nz),
                    int(n_spc),
                    1 if bool(met.convct) else 0,
                    int(met.lcbl),
                    int(desid_lays),
                    1 if sfc_hono else 0,
                    int(no2_idx) + 1,
                    int(hono_idx) + 1,
                    int(hno3_idx) + 1,
                    int(nh3_idx) + 1 if nh3_idx >= 0 else 0,
                )
            )
            f.write(
                struct.pack(
                    "<6d",
                    float(dt_sec),
                    float(met.pbl),
                    float(met.hol),
                    float(dens1),
                    float(lai),
                    float(purb),
                )
            )
            np.asarray(met.zf, dtype=np.float64).tofile(f)
            np.asarray(met.zh, dtype=np.float64).tofile(f)
            np.asarray(met.kz, dtype=np.float64).tofile(f)
            np.asarray(met.vd, dtype=np.float64).tofile(f)
            np.asarray(dd_conv, dtype=np.float64).tofile(f)
            np.asarray(ddep0, dtype=np.float64).tofile(f)
            np.asarray(bidi_emis, dtype=np.float64).tofile(f)
            np.ascontiguousarray(emis_np, dtype=np.float64).tofile(f)
            np.ascontiguousarray(conc0, dtype=np.float64).tofile(f)

        subprocess.run([str(FORTRAN_BIN), str(in_p), str(out_p)], check=True)
        with open(out_p, "rb") as f:
            nlp = struct.unpack("<i", f.read(4))[0]
            pldv_hono = struct.unpack("<d", f.read(8))[0]
            conc_out = np.fromfile(f, dtype=np.float64, count=nz * n_spc).reshape(nz, n_spc)
            ddep_out = np.fromfile(f, dtype=np.float64, count=n_spc)
    return nlp, pldv_hono, conc_out, ddep_out


@pytest.mark.parametrize("mode", [0, 1], ids=["m3dry_vdiffacmx", "stage_vdiffacmx"])
@pytest.mark.parametrize("convct", [True, False], ids=["convective", "stable"])
@pytest.mark.parametrize(
    "indices",
    [(0, 2, 1), (2, 1, 0)],
    ids=["no2_before_hno3", "hno3_before_no2"],
)
def test_sfc_hono_fortran_parity_m3dry_and_stage(
    mode: int,
    convct: bool,
    indices: tuple[int, int, int],
) -> None:
    """Exact float64 parity vs. untouched CMAQ v6.0 vdiffacmx.F and STAGE_vdiffacmx.F."""
    no2_idx, hono_idx, hno3_idx = indices
    nz, n_spc = 12, 4
    met, dens1 = _build_column_met(nz=nz, n_spc=n_spc, convct=convct, kz_scale=2.0)

    rng = np.random.default_rng(42 + mode * 10 + int(convct))
    conc0 = np.exp(rng.uniform(-9.0, -3.5, size=(nz, n_spc)))
    conc0[0, no2_idx] = 0.045  # 45 ppb NO2
    conc0[0, hono_idx] = 0.0005  # 0.5 ppb HONO
    conc0[0, hno3_idx] = 0.008  # 8 ppb HNO3
    ddep0 = np.array([0.01, 0.02, 0.005, 0.03], dtype=np.float64)
    molwt = np.array([46.0, 63.0, 47.0, 48.0], dtype=np.float64)
    dd_conv = np.asarray(cmaq_dd_conv(jnp.asarray(molwt)))
    bidi = np.zeros(n_spc, dtype=np.float64)
    lai = 3.8
    purb = 65.0
    dt_sec = 300.0

    nlp_f, pldv_f, conc_f, ddep_f = _run_fortran_sfc_hono(
        mode=mode,
        met=met,
        conc0=conc0,
        ddep0=ddep0,
        dd_conv=dd_conv,
        bidi_emis=bidi,
        dt_sec=dt_sec,
        dens1=dens1,
        lai=lai,
        purb=purb,
        sfc_hono=True,
        no2_idx=no2_idx,
        hono_idx=hono_idx,
        hno3_idx=hno3_idx,
    )
    assert nlp_f >= 1

    pldv_jax = float(compute_sfc_hono_pldv(conc0[0, no2_idx], lai, purb, float(met.zf[0])))
    assert np.isclose(pldv_jax, pldv_f, rtol=1e-13, atol=1e-15)

    out_jax = vdiff_step(
        ColumnState(conc=jnp.asarray(conc0), ddep=jnp.asarray(ddep0)),
        met,
        dt_sec,
        dd_conv=jnp.asarray(dd_conv),
        dens1=dens1,
        sfc_hono_indices=(no2_idx, hono_idx, hno3_idx),
        sfc_hono_lai=lai,
        sfc_hono_purb=purb,
    )

    np.testing.assert_allclose(np.asarray(out_jax.conc), conc_f, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(out_jax.ddep), ddep_f, rtol=1e-12, atol=1e-15)

    # Verify dd_conv=None returns raw [ppmV * m] whose increment * dens1 * dd_conv matches [kg ha^-1]
    out_raw = vdiff_step(
        ColumnState(conc=jnp.asarray(conc0), ddep=jnp.zeros(n_spc, dtype=jnp.float64)),
        met,
        dt_sec,
        sfc_hono_indices=(no2_idx, hono_idx, hno3_idx),
        sfc_hono_lai=lai,
        sfc_hono_purb=purb,
    )
    np.testing.assert_allclose(np.asarray(out_raw.conc), conc_f, rtol=1e-12, atol=1e-15)
    ddep_from_raw = ddep0 + np.asarray(out_raw.ddep) * dens1 * dd_conv
    np.testing.assert_allclose(ddep_from_raw, ddep_f, rtol=1e-12, atol=1e-15)


def test_sfc_hono_combined_with_stage_abflux_nh3_fortran_parity() -> None:
    """STAGE ABFLUX (NH3 bidi_emis > 0) + CTM_SFC_HONO simultaneously match STAGE_vdiffacmx.F."""
    nz, n_spc = 10, 5
    no2_idx, hno3_idx, hono_idx, nh3_idx = 0, 1, 2, 4
    met, dens1 = _build_column_met(nz=nz, n_spc=n_spc, convct=True, kz_scale=1.5)
    conc0 = np.full((nz, n_spc), 0.01, dtype=np.float64)
    conc0[0, no2_idx] = 0.035
    conc0[0, hno3_idx] = 0.005
    conc0[0, hono_idx] = 0.0004
    conc0[0, nh3_idx] = 0.003
    ddep0 = np.zeros(n_spc, dtype=np.float64)
    molwt = np.array([46.0, 63.0, 47.0, 48.0, 17.0], dtype=np.float64)
    dd_conv = np.asarray(cmaq_dd_conv(jnp.asarray(molwt)))
    bidi = np.zeros(n_spc, dtype=np.float64)
    bidi[nh3_idx] = 1.2e-4  # upward NH3 bidi flux [ppmV m s^-1]

    _, _, conc_f, ddep_f = _run_fortran_sfc_hono(
        mode=1,
        met=met,
        conc0=conc0,
        ddep0=ddep0,
        dd_conv=dd_conv,
        bidi_emis=bidi,
        dt_sec=300.0,
        dens1=dens1,
        lai=4.2,
        purb=80.0,
        sfc_hono=True,
        no2_idx=no2_idx,
        hono_idx=hono_idx,
        hno3_idx=hno3_idx,
        nh3_idx=nh3_idx,
    )

    out_jax = vdiff_step(
        ColumnState(conc=jnp.asarray(conc0), ddep=jnp.asarray(ddep0)),
        met,
        300.0,
        dd_conv=jnp.asarray(dd_conv),
        dens1=dens1,
        bidi_emis=jnp.asarray(bidi),
        sfc_hono_indices=(no2_idx, hono_idx, hno3_idx),
        sfc_hono_lai=4.2,
        sfc_hono_purb=80.0,
    )
    np.testing.assert_allclose(np.asarray(out_jax.conc), conc_f, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(out_jax.ddep), ddep_f, rtol=1e-12, atol=1e-15)


def test_sfc_hono_physics_invariants_and_cmaq_stoichiometry() -> None:
    """Verify CMAQ stoichiometry limit, NO2/HONO/HNO3 signs, and off-mode bit-identity."""
    nz, n_spc = 6, 4
    no2_idx, hno3_idx, hono_idx = 0, 1, 2
    vd_zero = np.zeros(n_spc, dtype=np.float64)
    emis_zero = np.zeros(n_spc, dtype=np.float64)
    met0, _ = _build_column_met(
        nz=nz, n_spc=n_spc, convct=False, vd=vd_zero, emis=emis_zero, kz_scale=0.0
    )

    # 1. Small-dt, zero-vd, zero-kz CMAQ stoichiometry check:
    #    -Delta C_NO2 / Delta C_HONO -> 2.0
    #    Delta DDEP_HNO3 -> PLDV_HONO * dt * (C_HNO3 / C_NO2)
    #    (2:1:1 specifically when C_HNO3 == C_NO2)
    lai, purb = 3.0, 50.0
    zf1 = float(met0.zf[0])
    dt_small = 1.0e-2
    for c_hno3 in (0.012, 0.040):  # C_HNO3 != C_NO2 and C_HNO3 == C_NO2
        c_no2 = 0.040
        conc0 = np.full((nz, n_spc), 0.005, dtype=np.float64)
        conc0[0, no2_idx] = c_no2
        conc0[0, hno3_idx] = c_hno3
        conc0[0, hono_idx] = 0.001

        out = vdiff_step(
            ColumnState.from_conc(jnp.asarray(conc0)),
            met0,
            dt_small,
            n_substeps=1,
            sfc_hono_indices=(no2_idx, hono_idx, hno3_idx),
            sfc_hono_lai=lai,
            sfc_hono_purb=purb,
        )
        pldv = float(compute_sfc_hono_pldv(c_no2, lai, purb, zf1))
        dc_no2 = float(out.conc[0, no2_idx]) - c_no2
        dc_hono = float(out.conc[0, hono_idx]) - conc0[0, hono_idx]
        dc_hno3 = float(out.conc[0, hno3_idx]) - c_hno3
        ddep_hno3 = float(out.ddep[hno3_idx])  # [ppmV * m]
        ddep_no2 = float(out.ddep[no2_idx])

        assert dc_no2 < 0.0 and dc_hono > 0.0
        assert dc_hno3 == 0.0  # sticky surface HNO3 leaves gas conc unchanged
        assert ddep_no2 == 0.0  # base vd_NO2 == 0 -> NO2 ddep not inflated by het loss
        assert np.isclose(-dc_no2 / dc_hono, 2.0, rtol=1e-5)
        expected_ddep_hno3 = pldv * dt_small * (c_hno3 / c_no2)
        assert np.isclose(ddep_hno3, expected_ddep_hno3, rtol=1e-5)
        if np.isclose(c_hno3, c_no2):
            # Exact 2 : 1 : 1 mass ratio (in ppmV*m) when C_HNO3 == C_NO2
            assert np.isclose(ddep_hno3 / (dc_hono * zf1), 1.0, rtol=1e-5)

    # 2. Realistic vd > 0, kz > 0 comparison against SFC_HONO disabled:
    met, dens1 = _build_column_met(nz=nz, n_spc=n_spc, convct=True)
    conc0 = np.full((nz, n_spc), 0.01, dtype=np.float64)
    conc0[0, no2_idx] = 0.05
    conc0[0, hno3_idx] = 0.008
    conc0[0, hono_idx] = 0.0002
    st0 = ColumnState.from_conc(jnp.asarray(conc0))
    molwt = jnp.array([46.0, 63.0, 47.0, 48.0], dtype=jnp.float64)
    dd_conv = cmaq_dd_conv(molwt)

    out_off = vdiff_step(st0, met, 300.0, dd_conv=dd_conv, dens1=dens1)
    out_on = vdiff_step(
        st0,
        met,
        300.0,
        dd_conv=dd_conv,
        dens1=dens1,
        sfc_hono_indices=(no2_idx, hono_idx, hno3_idx),
        sfc_hono_lai=4.0,
        sfc_hono_purb=75.0,
    )
    assert float(out_on.conc[0, no2_idx]) < float(out_off.conc[0, no2_idx])
    assert float(out_on.ddep[no2_idx]) < float(out_off.ddep[no2_idx])
    assert float(out_on.conc[0, hono_idx]) > float(out_off.conc[0, hono_idx])
    np.testing.assert_array_equal(np.asarray(out_on.conc[:, hno3_idx]), np.asarray(out_off.conc[:, hno3_idx]))
    assert float(out_on.ddep[hno3_idx]) > float(out_off.ddep[hno3_idx])
    np.testing.assert_array_equal(np.asarray(out_on.conc[:, 3]), np.asarray(out_off.conc[:, 3]))


def test_sfc_hono_jax_grad_finite_difference_and_zero_edge_cases() -> None:
    """Verify reverse-mode jax.grad matches central FD and is NaN-free at NO2=0 and vd(HONO)=0."""
    nz, n_spc = 8, 4
    no2_idx, hno3_idx, hono_idx = 0, 1, 2
    met_base, dens1 = _build_column_met(nz=nz, n_spc=n_spc, convct=True)
    conc0 = jnp.full((nz, n_spc), 0.015, dtype=jnp.float64)
    conc0 = conc0.at[0, no2_idx].set(0.04)
    conc0 = conc0.at[0, hono_idx].set(0.001)
    conc0 = conc0.at[0, hno3_idx].set(0.007)
    molwt = jnp.array([46.0, 63.0, 47.0, 48.0], dtype=jnp.float64)
    dd_conv = cmaq_dd_conv(molwt)

    def loss_fn(c, vd, lai, purb, zf, emis):
        zh = jnp.concatenate([0.5 * zf[:1], 0.5 * (zf[:-1] + zf[1:])])
        m = ColumnMet(
            zf=zf,
            zh=zh,
            kz=met_base.kz,
            pbl=met_base.pbl,
            hol=met_base.hol,
            convct=met_base.convct,
            lcbl=met_base.lcbl,
            temp=met_base.temp,
            pres=met_base.pres,
            h2o=met_base.h2o,
            rj=met_base.rj,
            het=met_base.het,
            seawater=met_base.seawater,
            lsunlight=met_base.lsunlight,
            vd=vd,
            emis=emis,
        )
        out = vdiff_step(
            ColumnState.from_conc(c),
            m,
            300.0,
            n_substeps=4,
            dd_conv=dd_conv,
            dens1=dens1,
            sfc_hono_indices=(no2_idx, hono_idx, hno3_idx),
            sfc_hono_lai=lai,
            sfc_hono_purb=purb,
        )
        w_c = jnp.array([1.3, 0.7, 2.5, 0.4], dtype=jnp.float64)
        w_d = jnp.array([0.8, 1.9, 1.1, 0.5], dtype=jnp.float64)
        return jnp.sum(out.conc[0] * w_c) + jnp.sum(out.ddep * w_d)

    args = (
        conc0,
        met_base.vd,
        jnp.asarray(3.5, dtype=jnp.float64),
        jnp.asarray(60.0, dtype=jnp.float64),
        met_base.zf,
        met_base.emis,
    )
    grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5))(*args)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))

    # Directional central finite-difference check across all 6 differentiated inputs
    rng = np.random.default_rng(123)
    dirs = tuple(
        jnp.asarray(rng.standard_normal(a.shape) * np.maximum(np.abs(np.asarray(a)), 1.0))
        for a in args
    )
    eps = 1.0e-7
    f_plus = float(loss_fn(*(a + eps * d for a, d in zip(args, dirs))))
    f_minus = float(loss_fn(*(a - eps * d for a, d in zip(args, dirs))))
    fd_dir = (f_plus - f_minus) / (2.0 * eps)
    ad_dir = sum(float(jnp.sum(g * d)) for g, d in zip(grads, dirs))
    assert np.isclose(ad_dir, fd_dir, rtol=1e-6, atol=1e-10)

    # Edge cases: NO2 = 0 and vd(HONO) = 0 must be strictly finite in primal and grad
    c_zero_no2 = conc0.at[:, no2_idx].set(0.0)
    vd_zero_hono = met_base.vd.at[hono_idx].set(0.0)
    edge_grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5))(
        c_zero_no2, vd_zero_hono, args[2], args[3], args[4], args[5]
    )
    for g in edge_grads:
        assert np.all(np.isfinite(np.asarray(g)))


@pytest.mark.parametrize("mech_name", ["cb6r5_ae7_aq", "cracmm2", "cracmm3"])
def test_sfc_hono_3d_driver_all_mechanisms_and_validation(mech_name: str) -> None:
    """Verify NO2/HONO/HNO3 indexing, gas+aero 3D vdiff_3d_step, and missing-input validation."""
    model = CB6r5Model.from_mechanism(mech_name)
    spc = model.mech.species_index
    no2_idx, hono_idx, hno3_idx = spc["NO2"], spc["HONO"], spc["HNO3"]
    assert no2_idx < hno3_idx

    nz, ny, nx = 5, 2, 3
    n_spc = model.mech.n_species
    dz = np.linspace(40.0, 160.0, nz, dtype=np.float64)
    zf_1d = np.cumsum(dz)
    zh_1d = np.concatenate([[0.5 * zf_1d[0]], 0.5 * (zf_1d[:-1] + zf_1d[1:])])
    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx))
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx))
    kz = np.broadcast_to(np.array([4.0, 3.0, 2.0, 1.0, 0.0])[:, None, None], (nz, ny, nx))

    conc = np.full((nz, ny, nx, n_spc), 1e-4, dtype=np.float64)
    conc[0, :, :, no2_idx] = 0.03
    conc[0, :, :, hono_idx] = 0.0005
    conc[0, :, :, hno3_idx] = 0.006
    vd = np.full((ny, nx, n_spc), 0.005, dtype=np.float64)
    vd[:, :, no2_idx] = 0.002
    vd[:, :, hono_idx] = 0.012
    vd[:, :, hno3_idx] = 0.025
    emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    lai = np.full((ny, nx), 3.2, dtype=np.float64)
    purb = np.full((ny, nx), 55.0, dtype=np.float64)

    met = Met3D(
        rhoj=jnp.ones((nz, ny, nx), dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=jnp.asarray(zf),
        zh=jnp.asarray(zh),
        kz=jnp.asarray(kz),
        pbl=jnp.full((ny, nx), 250.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -5.0, dtype=jnp.float64),
        convct=jnp.ones((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.full((ny, nx), 3, dtype=jnp.int32),
        temp=jnp.full((nz, ny, nx), 295.0, dtype=jnp.float64),
        pres=jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64),
        h2o=jnp.full((nz, ny, nx), 1.0e4, dtype=jnp.float64),
        rj=jnp.zeros((nz, ny, nx, 1), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, 1), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.zeros((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.asarray(vd),
        emis=jnp.asarray(emis),
        lai=jnp.asarray(lai),
    )

    state_gas = State3D.from_conc(jnp.asarray(conc))
    dd_conv = cmaq_dd_conv(jnp.full((n_spc,), 48.0, dtype=jnp.float64))
    out_off = vdiff_3d_step(state_gas, met, 300.0, dd_conv=dd_conv, enable_sfc_hono=False)
    out_on = vdiff_3d_step(
        state_gas,
        met,
        300.0,
        dd_conv=dd_conv,
        enable_sfc_hono=True,
        no2_idx=no2_idx,
        hono_idx=hono_idx,
        hno3_idx=hno3_idx,
        sfc_hono_purb=jnp.asarray(purb),
    )
    assert float(out_on.conc[0, 0, 0, hono_idx]) > float(out_off.conc[0, 0, 0, hono_idx])
    assert float(out_on.conc[0, 0, 0, no2_idx]) < float(out_off.conc[0, 0, 0, no2_idx])
    assert float(out_on.ddep[0, 0, hno3_idx]) > float(out_off.ddep[0, 0, hno3_idx])

    # Gas + NR + Aerosol packed path must match gas-only path on gas conc & ddep
    if mech_name == "cb6r5_ae7_aq":
        aero_table = load_aero_table()
        aero0 = AeroState(
            mass=jnp.full((nz, ny, nx, aero_table.n_aerospc, N_MODE), 0.1, dtype=jnp.float64),
            num=jnp.full((nz, ny, nx, N_MODE), 1.0e8, dtype=jnp.float64),
            srf=jnp.full((nz, ny, nx, N_MODE), 1.0e-5, dtype=jnp.float64),
        )
        state_full = State3D.from_conc(
            jnp.asarray(conc),
            aero=aero0,
            nr_conc=jnp.full((nz, ny, nx, 2), 1.0e-3, dtype=jnp.float64),
        )
        out_full = vdiff_3d_step(
            state_full,
            met,
            300.0,
            dd_conv=dd_conv,
            enable_sfc_hono=True,
            no2_idx=no2_idx,
            hono_idx=hono_idx,
            hno3_idx=hno3_idx,
            sfc_hono_purb=jnp.asarray(purb),
        )
        np.testing.assert_allclose(np.asarray(out_full.conc), np.asarray(out_on.conc), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(np.asarray(out_full.ddep), np.asarray(out_on.ddep), rtol=1e-13, atol=1e-15)

        # Fallback to stage_aero_met.lai when met.lai is None
        sam = StageAeroDepMet2D(
            temp2=jnp.full((ny, nx), 295.0),
            tempg=jnp.full((ny, nx), 295.0),
            prsfc=jnp.full((ny, nx), 101325.0),
            ustar=jnp.full((ny, nx), 0.3),
            ra=jnp.full((ny, nx), 40.0),
            lai=jnp.asarray(lai),
            veg=jnp.full((ny, nx), 0.6),
            z0=jnp.full((ny, nx), 0.1),
            soim1=jnp.full((ny, nx), 0.2),
            soit2=jnp.full((ny, nx), 293.0),
            wfc=jnp.full((ny, nx), 0.25),
            seaice=jnp.zeros((ny, nx)),
            stage_lufrac=jnp.zeros((ny, nx, 11)).at[..., 4].set(1.0),
        )
        met_sam = Met3D(
            **{
                **{f: getattr(met, f) for f in Met3D.__dataclass_fields__},
                "lai": None,
                "stage_aero_met": sam,
            }
        )
        out_sam = vdiff_3d_step(
            state_gas,
            met_sam,
            300.0,
            dd_conv=dd_conv,
            enable_sfc_hono=True,
            no2_idx=no2_idx,
            hono_idx=hono_idx,
            hno3_idx=hno3_idx,
            sfc_hono_purb=jnp.asarray(purb),
        )
        np.testing.assert_allclose(np.asarray(out_sam.conc), np.asarray(out_on.conc), rtol=1e-14, atol=1e-15)

        # Missing both met.lai and stage_aero_met must raise ValueError (never silently default to 0)
        met_no_lai = Met3D(
            **{**{f: getattr(met, f) for f in Met3D.__dataclass_fields__}, "lai": None}
        )
        with pytest.raises(ValueError, match="lai"):
            vdiff_3d_step(
                state_gas,
                met_no_lai,
                300.0,
                enable_sfc_hono=True,
                no2_idx=no2_idx,
                hono_idx=hono_idx,
                hno3_idx=hno3_idx,
                sfc_hono_purb=jnp.asarray(purb),
            )

        # Missing purb must raise ValueError
        with pytest.raises(ValueError, match="purb"):
            vdiff_3d_step(
                state_gas,
                met,
                300.0,
                enable_sfc_hono=True,
                no2_idx=no2_idx,
                hono_idx=hono_idx,
                hno3_idx=hno3_idx,
                sfc_hono_purb=None,
            )


def test_sfc_hono_second_order_ad_vdiff_step_and_degenerate_edges() -> None:
    """Verify 2nd-order AD (jvp(grad) / HVP and jvp(jvp)) through vdiff_step incl. zero edge cases."""
    nz, n_spc = 6, 4
    no2_idx, hno3_idx, hono_idx = 0, 1, 2
    met_base, dens1 = _build_column_met(nz=nz, n_spc=n_spc, convct=True)
    conc0 = jnp.full((nz, n_spc), 0.015, dtype=jnp.float64)
    conc0 = conc0.at[0, no2_idx].set(0.04)
    conc0 = conc0.at[0, hono_idx].set(0.001)
    conc0 = conc0.at[0, hno3_idx].set(0.007)
    molwt = jnp.array([46.0, 63.0, 47.0, 48.0], dtype=jnp.float64)
    dd_conv = cmaq_dd_conv(molwt)

    def loss_fn(c, vd, lai, purb, emis):
        m = ColumnMet(
            zf=met_base.zf,
            zh=met_base.zh,
            kz=met_base.kz,
            pbl=met_base.pbl,
            hol=met_base.hol,
            convct=met_base.convct,
            lcbl=met_base.lcbl,
            temp=met_base.temp,
            pres=met_base.pres,
            h2o=met_base.h2o,
            rj=met_base.rj,
            het=met_base.het,
            seawater=met_base.seawater,
            lsunlight=met_base.lsunlight,
            vd=vd,
            emis=emis,
        )
        out = vdiff_step(
            ColumnState.from_conc(c),
            m,
            300.0,
            n_substeps=3,
            dd_conv=dd_conv,
            dens1=dens1,
            sfc_hono_indices=(no2_idx, hono_idx, hno3_idx),
            sfc_hono_lai=lai,
            sfc_hono_purb=purb,
        )
        w_c = jnp.array([1.3, 0.7, 2.5, 0.4], dtype=jnp.float64)
        w_d = jnp.array([0.8, 1.9, 1.1, 0.5], dtype=jnp.float64)
        return jnp.sum(out.conc[0] * w_c) + jnp.sum(out.ddep * w_d)

    args = (
        conc0,
        met_base.vd,
        jnp.asarray(3.5, dtype=jnp.float64),
        jnp.asarray(60.0, dtype=jnp.float64),
        met_base.emis,
    )
    rng = np.random.default_rng(2025)
    tangents = tuple(
        jnp.asarray(rng.standard_normal(a.shape) * np.maximum(np.abs(np.asarray(a)), 0.1))
        for a in args
    )

    grad_fn = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4))
    g0, hvp = jax.jvp(grad_fn, args, tangents)
    for g, h in zip(g0, hvp):
        assert np.all(np.isfinite(np.asarray(g)))
        assert np.all(np.isfinite(np.asarray(h)))

    # 2nd-order forward-over-forward jvp(jvp)
    def jvp1(x):
        return jax.jvp(lambda y: loss_fn(*y), (x,), (tangents,))[1]

    d1, d2_jvp = jax.jvp(jvp1, (args,), (tangents,))
    d2_hvp = sum(float(jnp.sum(h * t)) for h, t in zip(hvp, tangents))
    assert np.isfinite(float(d1)) and np.isfinite(float(d2_jvp))
    assert np.isclose(d2_hvp, float(d2_jvp), rtol=1e-11, atol=1e-13)

    # Central FD of 1st-order directional derivative verifies 2nd derivative
    eps = 1.0e-6
    d1_p = float(jvp1(tuple(a + eps * t for a, t in zip(args, tangents))))
    d1_m = float(jvp1(tuple(a - eps * t for a, t in zip(args, tangents))))
    fd_d2 = (d1_p - d1_m) / (2.0 * eps)
    assert np.isclose(float(d2_jvp), fd_d2, rtol=1e-5, atol=1e-10)

    # Degenerate edge cases: conc_no2==0, lai==0, purb==0 (individually and combined + vd_hono==0)
    edge_cases = [
        ("zero_no2", conc0.at[:, no2_idx].set(0.0), met_base.vd, jnp.asarray(3.5), jnp.asarray(60.0)),
        ("zero_lai", conc0, met_base.vd, jnp.asarray(0.0), jnp.asarray(60.0)),
        ("zero_purb", conc0, met_base.vd, jnp.asarray(3.5), jnp.asarray(0.0)),
        ("zero_lai_and_purb", conc0, met_base.vd, jnp.asarray(0.0), jnp.asarray(0.0)),
        (
            "all_zero_and_vd_hono_zero",
            conc0.at[:, no2_idx].set(0.0),
            met_base.vd.at[hono_idx].set(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
        ),
    ]
    for label, c_e, vd_e, lai_e, purb_e in edge_cases:
        e_args = (c_e, vd_e, lai_e, purb_e, met_base.emis)
        eg, ehvp = jax.jvp(grad_fn, e_args, tangents)
        ed1, ed2 = jax.jvp(jvp1, (e_args,), (tangents,))
        assert np.isfinite(float(ed1)), f"{label}: non-finite 1st JVP"
        assert np.isfinite(float(ed2)), f"{label}: non-finite 2nd JVP"
        for g_arr, h_arr in zip(eg, ehvp):
            assert np.all(np.isfinite(np.asarray(g_arr))), f"{label}: non-finite grad"
            assert np.all(np.isfinite(np.asarray(h_arr))), f"{label}: non-finite HVP"


def test_sfc_hono_step3d_second_order_ad_and_legacy_bundle_compat(tmp_path: Path) -> None:
    """Verify step_3d 2nd-order AD (jvp(grad) & jvp(jvp)), off-mode bit-identity, and legacy bundles."""
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    spc = model.mech.species_index
    no2_idx, hono_idx, hno3_idx = spc["NO2"], spc["HONO"], spc["HNO3"]
    n_spc = model.mech.n_species
    nz, ny, nx = 3, 2, 2

    dz = np.array([40.0, 120.0, 300.0], dtype=np.float64)
    zf_1d = np.cumsum(dz)
    zh_1d = np.concatenate([[0.5 * zf_1d[0]], 0.5 * (zf_1d[:-1] + zf_1d[1:])])
    x3face = np.linspace(1.0, 0.0, nz + 1, dtype=np.float64)

    conc = np.full((nz, ny, nx, n_spc), 1.0e-5, dtype=np.float64)
    conc[0, :, :, no2_idx] = 0.03
    conc[0, :, :, hono_idx] = 0.0005
    conc[0, :, :, hno3_idx] = 0.006
    conc[:, :, :, spc["O3"]] = 0.045
    vd = np.full((ny, nx, n_spc), 0.004, dtype=np.float64)
    vd[:, :, no2_idx] = 0.002
    vd[:, :, hono_idx] = 0.012
    vd[:, :, hno3_idx] = 0.025
    emis = np.zeros((ny, nx, n_spc), dtype=np.float64)
    emis[:, :, no2_idx] = 2.0e-6

    def _make_met(lai_arr):
        return Met3D(
            rhoj=jnp.ones((nz, ny, nx), dtype=jnp.float64),
            u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
            v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
            bcon=None,
            zf=jnp.broadcast_to(jnp.asarray(zf_1d)[:, None, None], (nz, ny, nx)),
            zh=jnp.broadcast_to(jnp.asarray(zh_1d)[:, None, None], (nz, ny, nx)),
            kz=jnp.broadcast_to(jnp.array([3.0, 1.5, 0.0])[:, None, None], (nz, ny, nx)),
            pbl=jnp.full((ny, nx), 200.0, dtype=jnp.float64),
            hol=jnp.full((ny, nx), -4.0, dtype=jnp.float64),
            convct=jnp.ones((ny, nx), dtype=jnp.bool_),
            lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
            temp=jnp.full((nz, ny, nx), 295.0, dtype=jnp.float64),
            pres=jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64),
            h2o=jnp.full((nz, ny, nx), 1.0e4, dtype=jnp.float64),
            rj=jnp.zeros((nz, ny, nx, model.rtab.n_photab), dtype=jnp.float64),
            het=jnp.zeros((nz, ny, nx, model.rtab.n_hetero), dtype=jnp.float64),
            seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
            lsunlight=jnp.zeros((nz, ny, nx), dtype=jnp.bool_),
            vd=jnp.asarray(vd),
            emis=jnp.asarray(emis),
            lai=lai_arr,
        )

    grid = Grid3D(
        dx1=jnp.asarray(12000.0, dtype=jnp.float64),
        dx2=jnp.asarray(12000.0, dtype=jnp.float64),
        x3face=jnp.asarray(x3face, dtype=jnp.float64),
        purb=jnp.full((ny, nx), 55.0, dtype=jnp.float64),
    )
    met = _make_met(jnp.full((ny, nx), 3.2, dtype=jnp.float64))
    st0 = State3D.from_conc(jnp.asarray(conc))

    # 1. Bit-identical execution when enable_sfc_hono=False (with vs. without lai/purb)
    grid_legacy = Grid3D(dx1=grid.dx1, dx2=grid.dx2, x3face=grid.x3face, purb=None)
    met_legacy = _make_met(None)
    st_off1 = step_3d(
        model.rtab, model.ktab, st0, met, grid, 300.0,
        sparse_pattern=model.sparse_lu, vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
        enable_sfc_hono=False,
    )
    st_off2 = step_3d(
        model.rtab, model.ktab, st0, met_legacy, grid_legacy, 300.0,
        sparse_pattern=model.sparse_lu, vdiff_n_substeps=2, hadv_n_substeps=1, hdiff_n_substeps=1,
        enable_sfc_hono=False,
    )
    np.testing.assert_array_equal(np.asarray(st_off1.conc), np.asarray(st_off2.conc))
    np.testing.assert_array_equal(np.asarray(st_off1.ddep), np.asarray(st_off2.ddep))

    # 2. 2nd-order AD (jvp(grad) & jvp(jvp)) through step_3d with enable_sfc_hono=True
    def step_loss(no2_scale, lai_val, purb_val):
        c_in = st0.conc.at[0, :, :, no2_idx].multiply(no2_scale)
        m_in = _make_met(jnp.full((ny, nx), lai_val, dtype=jnp.float64))
        g_in = Grid3D(dx1=grid.dx1, dx2=grid.dx2, x3face=grid.x3face, purb=jnp.full((ny, nx), purb_val, dtype=jnp.float64))
        out = step_3d(
            model.rtab,
            model.ktab,
            State3D.from_conc(c_in),
            m_in,
            g_in,
            300.0,
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            enable_sfc_hono=True,
            no2_idx=no2_idx,
            hono_idx=hono_idx,
            hno3_idx=hno3_idx,
        )
        return (
            jnp.sum(out.conc[0, :, :, hono_idx]) * 1e3
            + jnp.sum(out.conc[0, :, :, no2_idx]) * 1e2
            + jnp.sum(out.ddep[:, :, hno3_idx]) * 1e2
        )

    p = (jnp.asarray(1.0), jnp.asarray(3.2), jnp.asarray(55.0))
    v = (jnp.asarray(0.7), jnp.asarray(0.5), jnp.asarray(1.2))
    jvp1_step = jax.jit(
        lambda x: jax.jvp(lambda y: step_loss(*y), (x,), (v,))[1]
    )
    hvp_step = jax.jit(
        lambda x: jax.jvp(jax.grad(step_loss, argnums=(0, 1, 2)), x, v)
    )
    jvp2_step = jax.jit(lambda x: jax.jvp(jvp1_step, (x,), (v,)))
    g_s, hvp_s = hvp_step(p)
    d1_s, d2_s = jvp2_step(p)
    hvp_dot = sum(float(h * vi) for h, vi in zip(hvp_s, v))
    assert np.isfinite(float(d1_s)) and np.isfinite(float(d2_s))
    assert all(np.isfinite(float(x)) for x in g_s)
    assert all(np.isfinite(float(x)) for x in hvp_s)
    assert np.isclose(hvp_dot, float(d2_s), rtol=1e-10, atol=1e-12)

    eps = 1.0e-5
    d1_p = float(jvp1_step(tuple(pi + eps * vi for pi, vi in zip(p, v))))
    d1_m = float(jvp1_step(tuple(pi - eps * vi for pi, vi in zip(p, v))))
    assert np.isclose(float(d2_s), (d1_p - d1_m) / (2.0 * eps), rtol=1e-4, atol=1e-9)

    # Degenerate zero edge case through step_3d
    p_zero = (jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))
    gz, hvpz = hvp_step(p_zero)
    d1z, d2z = jvp2_step(p_zero)
    assert np.isfinite(float(d1z)) and np.isfinite(float(d2z))
    assert all(np.isfinite(float(x)) for x in gz)
    assert all(np.isfinite(float(x)) for x in hvpz)

    # 3. Legacy .npz bundle missing PURB and LAI loads & runs cleanly with enable_sfc_hono=False,
    #    including run_3d_hour / run_hourly_adjoint / run_hourly_hvp, and fails fast when enabled
    bdir = tmp_path / "legacy_bundle"
    (bdir / "hourly").mkdir(parents=True)
    save_grid_bundle(bdir / "grid.npz", grid_legacy, mech_name="cb6r5_ae7_aq")
    save_init_state_bundle(bdir / "init_state.npz", st0)
    save_hourly_met_bundle(bdir / "hourly" / "hour_0000.npz", met_legacy)

    loader = HourlyBundleLoader(bdir, n_spc=n_spc, prefetch=False)
    assert loader.grid.purb is None
    m0 = loader.load_hour(0)
    assert m0.lai is None

    def _hr_fn(st, scale, static_m):
        ms_scaled = Met3D(
            **{
                **{f: getattr(static_m, f) for f in Met3D.__dataclass_fields__},
                "emis": static_m.emis * scale,
            }
        )
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            ms_scaled,
            loader.grid,
            met_end=ms_scaled,
            n_steps=1,
            dt_sec=300.0,
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            enable_sfc_hono=False,
        )

    adj_res = run_hourly_adjoint(
        _hr_fn,
        loader.init_state,
        [jnp.asarray(1.0)],
        1,
        hour_static=[m0],
        hour_loss_fn=lambda out, _: jnp.sum(out.aconc[0, :, :, no2_idx]),
    )
    assert np.isfinite(float(adj_res.loss)) and np.isfinite(float(adj_res.hour_grads[0]))
    hvp_res = run_hourly_hvp(
        _hr_fn,
        loader.init_state,
        jax.tree_util.tree_map(jnp.zeros_like, loader.init_state),
        [jnp.asarray(1.0)],
        [jnp.asarray(1.0)],
        1,
        hour_static=[m0],
        hour_loss_fn=lambda out, _: jnp.sum(out.aconc[0, :, :, no2_idx]),
    )
    assert np.isfinite(float(hvp_res.hour_hvps[0]))

    # Missing LAI fails fast when enable_sfc_hono=True
    with pytest.raises(ValueError, match="lai"):
        step_3d(
            model.rtab, model.ktab, loader.init_state, m0, grid, 300.0,
            sparse_pattern=model.sparse_lu, enable_sfc_hono=True,
            no2_idx=no2_idx, hono_idx=hono_idx, hno3_idx=hno3_idx,
        )
    # Missing PURB fails fast when enable_sfc_hono=True
    with pytest.raises(ValueError, match="purb"):
        step_3d(
            model.rtab, model.ktab, loader.init_state, met, loader.grid, 300.0,
            sparse_pattern=model.sparse_lu, enable_sfc_hono=True,
            no2_idx=no2_idx, hono_idx=hono_idx, hno3_idx=hno3_idx,
        )
