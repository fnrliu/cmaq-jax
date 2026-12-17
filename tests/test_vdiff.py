"""Verification suite for CMAQ ACM2 vertical diffusion (`src/cmaq_jax/vdiff.py`).

Checks:
  (a) Forward parity against standalone gfortran harnesses linking untouched CMAQ
      v6.0 `vdiffacmx.F`, `matrix1.F`, and `tri.F`:
        - float64-promoted (`eval_vdiff`, `rtol=1e-12`) across convective/stable
          35-layer profiles, non-unit `DENS1`/`DD_CONV` (`[kg ha^-1]`), multi-layer
          emissions (`desid_lays > 1`), `jit`, and mixed-regime `vmap`.
        - native CMAQ single-precision (`eval_vdiff_f32`, `rtol=1e-5`).
  (b) Reverse-mode AD (`jax.grad`) parity against centered finite differences
      w.r.t. `conc0`, `kz` (including exact zero gradient at top interface
      `kz[-1]`), `pbl`, `hol`, `vd`, `emis`, `zf`, `zh`, and `dt_sec`; smooth
      fixed-`n_substeps` AD across CFL jump thresholds; runtime error on
      `nlp > max_substeps` (no silent truncation).
  (c) Exact height-integrated mixing-ratio conservation (`sum_k dzh[k] * conc[k, s]`
      `[ppmV * m]`, equivalent to column tracer mass under constant air density)
      with zero emissions/dep, including zero-flux top-BC enforcement even if
      a caller supplies nonzero `kz[-1]`.
  (d) Exact preservation of a well-mixed vertically uniform profile with zero
      emissions/dep.
"""

from __future__ import annotations

import dataclasses
import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.state import ColumnMet, ColumnState
from cmaq_jax.vdiff import (
    air_density_kg_m3,
    cmaq_dd_conv,
    compute_vdiff_substeps,
    vdiff_step,
)

ROOT = Path(__file__).resolve().parents[1]
FORTRAN_VDIFF_BIN = ROOT / "reference/fortran_vdiff/build/eval_vdiff"
FORTRAN_VDIFF_F32_BIN = ROOT / "reference/fortran_vdiff/build/eval_vdiff_f32"

NZ = 35
N_SPC = 5
DT_SEC = 900.0  # 15-minute CMAQ sync step


def _make_35_layer_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a realistic stretched 35-layer CMAQ-like vertical grid [m].

    Returns:
        `(zf, zh, dzh)` each of shape `(35,)` `[m]`.
    """
    dzh = np.array(
        [
            35.0, 42.0, 50.0, 60.0, 72.0,
            85.0, 95.0, 105.0, 115.0, 125.0,
            135.0, 150.0, 165.0, 180.0, 200.0,
            230.0, 260.0, 300.0, 340.0, 390.0,
            440.0, 500.0, 560.0, 620.0, 680.0,
            740.0, 800.0, 860.0, 920.0, 980.0,
            1040.0, 1100.0, 1150.0, 1200.0, 1250.0,
        ],
        dtype=np.float64,
    )
    assert dzh.shape == (NZ,)
    zf = np.cumsum(dzh)
    zf_bot = np.concatenate([[0.0], zf[:-1]])
    zh = 0.5 * (zf_bot + zf)
    return zf, zh, dzh


def _make_synthetic_case(
    regime: str,
    zero_surface_exchange: bool = False,
) -> tuple[ColumnState, ColumnMet, np.ndarray]:
    """Construct a synthetic 35-layer atmospheric column test case.

    Args:
        regime: Either `"convective"` (daytime ACM2 nonlocal + local) or
            `"stable"` (nighttime pure local eddy diffusion).
        zero_surface_exchange: If `True`, sets `vd = 0` and `emis = 0`.

    Returns:
        `(state, met, dzh)`.
    """
    zf, zh, dzh = _make_35_layer_grid()

    if regime == "convective":
        pbl = 1450.0  # sits inside 1-based layer 15 (zf[13]=1414, zf[14]=1614)
        lcbl = int(np.searchsorted(zf, pbl)) + 1  # 1-based LPBL (> 3 per CMAQ ASX_DATA_MOD)
        assert 3 < lcbl < NZ
        hol = -15.0
        convct = True

        z_norm = zf / pbl
        kz_pbl = 1.5 + 240.0 * z_norm * np.maximum(0.0, 1.0 - z_norm) ** 1.5
        kz = np.where(zf < pbl, kz_pbl, 0.5 * np.exp(-(zf - pbl) / 4000.0) + 0.05)
        kz[-1] = 0.0
    elif regime == "stable":
        pbl = 200.0
        lcbl = int(np.searchsorted(zf, pbl)) + 1
        assert 1 <= lcbl < NZ
        hol = 2.5
        convct = False

        kz = 3.0 * np.exp(-zf / 250.0) + 0.10
        kz[-1] = 0.0
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Multi-species initial profiles [ppmV]:
    #   0: O3-like (higher aloft, depleted near surface)
    #   1: NO-like (surface-peaked)
    #   2: HNO3-like (strong deposition)
    #   3: CO-like (non-depositing, emitted at surface)
    #   4: Passive stratified tracer (localized mid-PBL plume)
    conc0 = np.zeros((NZ, N_SPC), dtype=np.float64)
    conc0[:, 0] = 0.025 + 0.045 * (1.0 - np.exp(-zh / 600.0))
    conc0[:, 1] = 0.040 * np.exp(-zh / 180.0) + 0.0005
    conc0[:, 2] = 0.005 * np.exp(-zh / 1200.0) + 0.0002
    conc0[:, 3] = 0.350 * np.exp(-zh / 1500.0) + 0.080
    conc0[:, 4] = 0.010 + 0.120 * np.exp(-0.5 * ((zh - 650.0) / 220.0) ** 2)

    if zero_surface_exchange:
        vd = np.zeros((N_SPC,), dtype=np.float64)
        emis = np.zeros((N_SPC,), dtype=np.float64)
        ddep0 = np.zeros((N_SPC,), dtype=np.float64)
    else:
        vd = np.array([0.008, 0.001, 0.030, 0.0, 0.0], dtype=np.float64)
        emis = np.array([0.0, 5.0e-5, 0.0, 2.0e-4, 0.0], dtype=np.float64)
        ddep0 = np.array([0.12, 0.01, 0.05, 0.0, 0.0], dtype=np.float64)

    state = ColumnState(
        conc=jnp.asarray(conc0, dtype=jnp.float64),
        ddep=jnp.asarray(ddep0, dtype=jnp.float64),
    )
    met = ColumnMet(
        zf=jnp.asarray(zf, dtype=jnp.float64),
        zh=jnp.asarray(zh, dtype=jnp.float64),
        kz=jnp.asarray(kz, dtype=jnp.float64),
        pbl=jnp.asarray(pbl, dtype=jnp.float64),
        hol=jnp.asarray(hol, dtype=jnp.float64),
        convct=jnp.asarray(convct, dtype=jnp.bool_),
        lcbl=jnp.asarray(lcbl, dtype=jnp.int32),
        temp=jnp.full((NZ,), 295.0, dtype=jnp.float64),
        pres=jnp.ones((NZ,), dtype=jnp.float64),
        h2o=jnp.full((NZ,), 1.0e4, dtype=jnp.float64),
        rj=jnp.zeros((NZ, 1), dtype=jnp.float64),
        het=jnp.zeros((NZ, 1), dtype=jnp.float64),
        seawater=jnp.zeros((NZ,), dtype=jnp.float64),
        lsunlight=jnp.full((NZ,), convct, dtype=jnp.bool_),
        vd=jnp.asarray(vd, dtype=jnp.float64),
        emis=jnp.asarray(emis, dtype=jnp.float64),
    )
    return state, met, dzh


def _run_fortran_vdiff(
    tmp_path: Path,
    tag: str,
    state: ColumnState,
    met: ColumnMet,
    dt_sec: float,
    *,
    dens1: float = 1.0,
    dd_conv: np.ndarray | None = None,
    binary: Path = FORTRAN_VDIFF_BIN,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Invoke untouched CMAQ Fortran VDIFFACMX harness and return `(conc, ddep, nlp)`."""
    if not binary.exists():
        pytest.skip(f"Fortran reference harness not present: {binary}")
    conc0 = np.asarray(state.conc, dtype=np.float64)
    ddep0 = np.asarray(state.ddep, dtype=np.float64)
    nz, n_spc = conc0.shape

    emis_arr = np.asarray(met.emis, dtype=np.float64)
    if emis_arr.ndim == 1:
        emis_2d = emis_arr[None, :]
    elif emis_arr.ndim == 2:
        emis_2d = emis_arr
    else:
        raise ValueError(f"Unsupported emis shape: {emis_arr.shape}")
    desid_lays = emis_2d.shape[0]

    dd_conv_arr = (
        np.ones((n_spc,), dtype=np.float64)
        if dd_conv is None
        else np.asarray(dd_conv, dtype=np.float64)
    )

    in_file = tmp_path / f"vdiff_in_{tag}.bin"
    out_file = tmp_path / f"vdiff_out_{tag}.bin"

    with open(in_file, "wb") as f:
        f.write(
            struct.pack(
                "<iiiiidddd",
                nz,
                n_spc,
                int(bool(met.convct)),
                int(met.lcbl),
                desid_lays,
                float(dt_sec),
                float(met.pbl),
                float(met.hol),
                float(dens1),
            )
        )
        np.ascontiguousarray(met.zf, dtype=np.float64).tofile(f)
        np.ascontiguousarray(met.zh, dtype=np.float64).tofile(f)
        np.ascontiguousarray(met.kz, dtype=np.float64).tofile(f)
        np.ascontiguousarray(met.vd, dtype=np.float64).tofile(f)
        np.ascontiguousarray(dd_conv_arr, dtype=np.float64).tofile(f)
        np.ascontiguousarray(ddep0, dtype=np.float64).tofile(f)
        np.ascontiguousarray(emis_2d, dtype=np.float64).tofile(f)
        np.ascontiguousarray(conc0, dtype=np.float64).tofile(f)

    subprocess.run([str(binary), str(in_file), str(out_file)], check=True)

    with open(out_file, "rb") as f:
        (nlp_out,) = struct.unpack("<i", f.read(4))
        conc_out = np.fromfile(f, dtype=np.float64, count=nz * n_spc).reshape(nz, n_spc)
        ddep_out = np.fromfile(f, dtype=np.float64, count=n_spc)

    return conc_out, ddep_out, nlp_out


# ---------------------------------------------------------------------------
# (a) Forward parity vs untouched CMAQ Fortran VDIFFACMX (f64 & native f32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", ["convective", "stable"])
@pytest.mark.parametrize("zero_surface_exchange", [False, True])
def test_vdiff_forward_parity_vs_fortran(
    tmp_path: Path,
    regime: str,
    zero_surface_exchange: bool,
):
    state, met, _ = _make_synthetic_case(
        regime=regime,
        zero_surface_exchange=zero_surface_exchange,
    )

    f_conc, f_ddep, f_nlp = _run_fortran_vdiff(
        tmp_path, f"{regime}_{int(zero_surface_exchange)}", state, met, DT_SEC
    )

    jax_nlp, _ = compute_vdiff_substeps(
        met.zf, met.zh, met.kz, met.pbl, met.hol, met.convct, met.lcbl, DT_SEC
    )
    assert int(jax_nlp) == f_nlp

    out_eager = vdiff_step(state, met, DT_SEC)
    out_jit = jax.jit(vdiff_step)(state, met, DT_SEC)

    np.testing.assert_allclose(out_eager.conc, f_conc, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out_eager.ddep, f_ddep, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out_jit.conc, f_conc, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out_jit.ddep, f_ddep, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("regime", ["convective", "stable"])
def test_vdiff_native_float32_cmaq_parity(tmp_path: Path, regime: str):
    """Verify JAX float64 matches untouched CMAQ compiled in native float32 REAL."""
    state, met, _ = _make_synthetic_case(regime=regime)
    f_conc, f_ddep, f_nlp = _run_fortran_vdiff(
        tmp_path,
        f"f32_{regime}",
        state,
        met,
        DT_SEC,
        binary=FORTRAN_VDIFF_F32_BIN,
    )
    jax_nlp, _ = compute_vdiff_substeps(
        met.zf, met.zh, met.kz, met.pbl, met.hol, met.convct, met.lcbl, DT_SEC
    )
    assert int(jax_nlp) == f_nlp

    out = jax.jit(vdiff_step)(state, met, DT_SEC)
    np.testing.assert_allclose(out.conc, f_conc, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out.ddep, f_ddep, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("regime", ["convective", "stable"])
@pytest.mark.parametrize("precision", ["f64", "f32"])
def test_vdiff_physical_ddep_and_multilayer_emis_vs_fortran(
    tmp_path: Path,
    regime: str,
    precision: str,
):
    """Verify non-unit moist-air DENS1/DD_CONV ([kg ha^-1]) and multi-layer DESID emissions
    against both float64-promoted and native float32 CMAQ Fortran harnesses."""
    state, met, _ = _make_synthetic_case(regime=regime)

    # Molecular weights [g/mol] for O3, NO, HNO3, CO, passive tracer
    molwt = jnp.array([48.0, 30.01, 63.01, 28.01, 40.0], dtype=jnp.float64)
    dd_conv = cmaq_dd_conv(molwt)
    dens1 = float(air_density_kg_m3(met.temp[0], met.pres[0], met.h2o[0]))

    # Multi-layer emissions across lowest 6 layers (surface + elevated stack plumes)
    emis_2d = np.zeros((6, N_SPC), dtype=np.float64)
    emis_2d[0] = np.asarray(met.emis)
    emis_2d[2, 1] = 3.0e-5  # elevated NO stack
    emis_2d[4, 3] = 1.2e-4  # elevated CO plume
    emis_2d[5, 4] = 8.0e-5  # elevated tracer release
    met_multi = dataclasses.replace(met, emis=jnp.asarray(emis_2d, dtype=jnp.float64))

    binary = FORTRAN_VDIFF_BIN if precision == "f64" else FORTRAN_VDIFF_F32_BIN
    rtol = 1e-12 if precision == "f64" else 1e-5
    atol = 1e-13 if precision == "f64" else 1e-6

    f_conc, f_ddep, f_nlp = _run_fortran_vdiff(
        tmp_path,
        f"phys_multi_{precision}_{regime}",
        state,
        met_multi,
        DT_SEC,
        dens1=dens1,
        dd_conv=np.asarray(dd_conv),
        binary=binary,
    )

    out = jax.jit(lambda s, m: vdiff_step(s, m, DT_SEC, dd_conv=dd_conv))(state, met_multi)
    jax_nlp, _ = compute_vdiff_substeps(
        met.zf, met.zh, met.kz, met.pbl, met.hol, met.convct, met.lcbl, DT_SEC
    )
    assert int(jax_nlp) == f_nlp
    np.testing.assert_allclose(out.conc, f_conc, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out.ddep, f_ddep, rtol=rtol, atol=atol)


def test_vdiff_vmap_mixed_regimes_vs_fortran(tmp_path: Path):
    """Verify `jax.vmap(vdiff_step)` across convective + stable columns matches Fortran."""
    st_c, met_c, _ = _make_synthetic_case("convective")
    st_s, met_s, _ = _make_synthetic_case("stable")

    fc_conc, fc_ddep, _ = _run_fortran_vdiff(tmp_path, "vmap_conv", st_c, met_c, DT_SEC)
    fs_conc, fs_ddep, _ = _run_fortran_vdiff(tmp_path, "vmap_stab", st_s, met_s, DT_SEC)

    st_batch = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), st_c, st_s)
    met_batch = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), met_c, met_s)

    out_batch = jax.jit(jax.vmap(vdiff_step, in_axes=(0, 0, None)))(
        st_batch, met_batch, DT_SEC
    )

    np.testing.assert_allclose(out_batch.conc[0], fc_conc, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out_batch.ddep[0], fc_ddep, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out_batch.conc[1], fs_conc, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out_batch.ddep[1], fs_ddep, rtol=1e-12, atol=1e-13)


# ---------------------------------------------------------------------------
# (b) Reverse-mode AD (`jax.grad`) parity vs centered finite differences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", ["convective", "stable"])
def test_vdiff_grad_parity_vs_finite_diff(regime: str):
    state, met, _ = _make_synthetic_case(regime=regime)

    rng = np.random.default_rng(42)
    w_conc = jnp.asarray(rng.uniform(0.5, 2.0, size=(NZ, N_SPC)), dtype=jnp.float64)
    w_ddep = jnp.asarray(rng.uniform(0.5, 2.0, size=(N_SPC,)), dtype=jnp.float64)

    def objective(conc0, kz, pbl, hol, vd, emis, zf, zh, dt_sec):
        st = ColumnState(conc=conc0, ddep=state.ddep)
        m = dataclasses.replace(
            met,
            zf=zf,
            zh=zh,
            kz=kz,
            pbl=pbl,
            hol=hol,
            vd=vd,
            emis=emis,
        )
        out = vdiff_step(st, m, dt_sec)
        return jnp.sum(w_conc * out.conc) + jnp.sum(w_ddep * out.ddep)

    args = (
        state.conc,
        met.kz,
        met.pbl,
        met.hol,
        met.vd,
        met.emis,
        met.zf,
        met.zh,
        jnp.asarray(DT_SEC, dtype=jnp.float64),
    )
    obj_jit = jax.jit(objective)
    grads = jax.jit(jax.grad(objective, argnums=tuple(range(len(args)))))(*args)
    g_conc, g_kz, g_pbl, g_hol, g_vd, g_emis, g_zf, g_zh, g_dt = grads

    names = ["conc", "kz", "pbl", "hol", "vd", "emis", "zf", "zh", "dt_sec"]
    for name, g in zip(names, grads):
        assert np.all(np.isfinite(np.asarray(g))), f"Non-finite gradient for {name} ({regime})"

    # Zero-flux top BC: gradient w.r.t. kz[-1] must be identically zero
    assert float(g_kz[-1]) == 0.0

    def _fd_scalar(arg_idx: int, eps: float) -> float:
        args_p = list(args)
        args_m = list(args)
        args_p[arg_idx] = args[arg_idx] + eps
        args_m[arg_idx] = args[arg_idx] - eps
        return float((obj_jit(*args_p) - obj_jit(*args_m)) / (2.0 * eps))

    def _fd_directional(arg_idx: int, direction: np.ndarray, eps: float) -> float:
        d = jnp.asarray(direction, dtype=jnp.float64)
        args_p = list(args)
        args_m = list(args)
        args_p[arg_idx] = args[arg_idx] + eps * d
        args_m[arg_idx] = args[arg_idx] - eps * d
        return float((obj_jit(*args_p) - obj_jit(*args_m)) / (2.0 * eps))

    # 1. Scalar gradients: pbl, hol, dt_sec
    fd_pbl = _fd_scalar(2, eps=1.0e-2)
    fd_hol = _fd_scalar(3, eps=1.0e-5)
    fd_dt = _fd_scalar(8, eps=1.0e-3)
    np.testing.assert_allclose(float(g_pbl), fd_pbl, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(float(g_hol), fd_hol, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(float(g_dt), fd_dt, rtol=1e-6, atol=1e-10)
    if regime == "stable":
        assert float(g_pbl) == 0.0
        assert float(g_hol) == 0.0
    else:
        assert abs(float(g_pbl)) > 1e-8
        assert abs(float(g_hol)) > 1e-8

    # 2. Vector gradients: vd and emis (elementwise FD)
    for s in range(N_SPC):
        e_s = np.zeros((N_SPC,), dtype=np.float64)
        e_s[s] = 1.0
        fd_vd_s = _fd_directional(4, e_s, eps=1.0e-6)
        fd_emis_s = _fd_directional(5, e_s, eps=1.0e-6)
        np.testing.assert_allclose(float(g_vd[s]), fd_vd_s, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(float(g_emis[s]), fd_emis_s, rtol=1e-6, atol=1e-9)

    # 3. Array gradients: conc0, kz (UNMASKED including kz[-1]), zf, zh
    for _ in range(3):
        dir_c = rng.normal(size=(NZ, N_SPC))
        dir_c /= np.linalg.norm(dir_c)
        ad_dc = float(jnp.sum(g_conc * dir_c))
        fd_dc = _fd_directional(0, dir_c, eps=1.0e-6)
        np.testing.assert_allclose(ad_dc, fd_dc, rtol=1e-6, atol=1e-9)

        dir_k = rng.normal(size=(NZ,))
        dir_k /= np.linalg.norm(dir_k)
        ad_dk = float(jnp.sum(g_kz * dir_k))
        fd_dk = _fd_directional(1, dir_k, eps=1.0e-5)
        np.testing.assert_allclose(ad_dk, fd_dk, rtol=1e-6, atol=1e-9)

        dir_zf = rng.normal(size=(NZ,))
        dir_zf /= np.linalg.norm(dir_zf)
        ad_dzf = float(jnp.sum(g_zf * dir_zf))
        fd_dzf = _fd_directional(6, dir_zf, eps=1.0e-3)
        np.testing.assert_allclose(ad_dzf, fd_dzf, rtol=1e-6, atol=1e-9)

        dir_zh = rng.normal(size=(NZ,))
        dir_zh /= np.linalg.norm(dir_zh)
        ad_dzh = float(jnp.sum(g_zh * dir_zh))
        fd_dzh = _fd_directional(7, dir_zh, eps=1.0e-3)
        np.testing.assert_allclose(ad_dzh, fd_dzh, rtol=1e-6, atol=1e-9)

    # Spot-check individual kz entries including the model-top interface k = 34
    for k in [0, 1, 5, 13, 14, 22, 33, NZ - 1]:
        e_k = np.zeros((NZ,), dtype=np.float64)
        e_k[k] = 1.0
        fd_k = _fd_directional(1, e_k, eps=1.0e-5)
        np.testing.assert_allclose(float(g_kz[k]), fd_k, rtol=1e-6, atol=1e-9)


def test_vdiff_fixed_n_substeps_smooth_across_cfl_jump():
    """Fixed `n_substeps` gives smooth `jax.grad` right across an adaptive NLP jump."""
    state, met, _ = _make_synthetic_case("convective")

    # Confirm adaptive NLP jumps from 9 to 10 across scale = 1.041821
    nlp_lo, _ = compute_vdiff_substeps(
        met.zf, met.zh, met.kz * 1.0417, met.pbl, met.hol, met.convct, met.lcbl, DT_SEC
    )
    nlp_hi, _ = compute_vdiff_substeps(
        met.zf, met.zh, met.kz * 1.0420, met.pbl, met.hol, met.convct, met.lcbl, DT_SEC
    )
    assert int(nlp_lo) < int(nlp_hi)

    def fixed_loss(scale: jax.Array) -> jax.Array:
        m = dataclasses.replace(met, kz=met.kz * scale)
        out = vdiff_step(state, m, DT_SEC, n_substeps=12)
        return jnp.sum(out.conc[0]) + jnp.sum(out.ddep)

    s0 = jnp.asarray(1.041821, dtype=jnp.float64)
    ad_g = float(jax.jit(jax.grad(fixed_loss))(s0))
    eps = 1.0e-4
    fd_g = float((fixed_loss(s0 + eps) - fixed_loss(s0 - eps)) / (2.0 * eps))
    np.testing.assert_allclose(ad_g, fd_g, rtol=1e-7, atol=1e-10)


def test_vdiff_raises_when_nlp_exceeds_max_substeps():
    """Exceeding `max_substeps` must raise a runtime error instead of silently truncating."""
    state, met, _ = _make_synthetic_case("convective")
    nlp, _ = compute_vdiff_substeps(
        met.zf, met.zh, met.kz, met.pbl, met.hol, met.convct, met.lcbl, DT_SEC
    )
    assert int(nlp) > 5

    fn = jax.jit(lambda s, m: vdiff_step(s, m, DT_SEC, max_substeps=5))
    with pytest.raises(Exception, match="max_substeps"):
        out = fn(state, met)
        jax.block_until_ready(out)


def test_vdiff_grad_physical_ddep_and_multilayer_emis():
    """Verify `jax.grad` vs FD through physical dd_conv/moist-air dens1(T,P,H2O) and 2D emis."""
    state, met, _ = _make_synthetic_case("convective")
    molwt = jnp.array([48.0, 30.01, 63.01, 28.01, 40.0], dtype=jnp.float64)
    dd_conv = cmaq_dd_conv(molwt)

    emis_2d = np.zeros((6, N_SPC), dtype=np.float64)
    emis_2d[0] = np.asarray(met.emis)
    emis_2d[2, 1] = 3.0e-5
    emis_2d[4, 3] = 1.2e-4
    emis_2d[5, 4] = 8.0e-5
    emis_2d_j = jnp.asarray(emis_2d, dtype=jnp.float64)

    rng = np.random.default_rng(7)
    w_conc = jnp.asarray(rng.uniform(0.5, 2.0, size=(NZ, N_SPC)), dtype=jnp.float64)
    w_ddep = jnp.asarray(rng.uniform(0.5, 2.0, size=(N_SPC,)), dtype=jnp.float64)

    def obj(temp, pres, h2o, emis2d, dd_c):
        m = dataclasses.replace(met, temp=temp, pres=pres, h2o=h2o, emis=emis2d)
        out = vdiff_step(state, m, DT_SEC, dd_conv=dd_c)
        return jnp.sum(w_conc * out.conc) + jnp.sum(w_ddep * out.ddep)

    args = (met.temp, met.pres, met.h2o, emis_2d_j, dd_conv)
    obj_jit = jax.jit(obj)
    grads = jax.jit(jax.grad(obj, argnums=(0, 1, 2, 3, 4)))(*args)
    g_temp, g_pres, g_h2o, g_emis2d, g_ddc = grads

    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))

    # Only layer-0 (T, P, H2O) enters DENS1
    assert np.all(np.asarray(g_temp[1:]) == 0.0)
    assert np.all(np.asarray(g_pres[1:]) == 0.0)
    assert np.all(np.asarray(g_h2o[1:]) == 0.0)

    def _fd_dir(idx: int, direction: np.ndarray, eps: float) -> float:
        d = jnp.asarray(direction, dtype=jnp.float64)
        ap = list(args)
        am = list(args)
        ap[idx] = args[idx] + eps * d
        am[idx] = args[idx] - eps * d
        return float((obj_jit(*ap) - obj_jit(*am)) / (2.0 * eps))

    e0 = np.zeros((NZ,), dtype=np.float64)
    e0[0] = 1.0
    np.testing.assert_allclose(float(g_temp[0]), _fd_dir(0, e0, 1.0e-3), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(float(g_pres[0]), _fd_dir(1, e0, 1.0e-5), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(float(g_h2o[0]), _fd_dir(2, e0, 1.0e1), rtol=1e-6, atol=1e-10)

    dir_e = rng.normal(size=emis_2d.shape)
    dir_e /= np.linalg.norm(dir_e)
    np.testing.assert_allclose(
        float(jnp.sum(g_emis2d * dir_e)), _fd_dir(3, dir_e, 1.0e-6), rtol=1e-6, atol=1e-9
    )

    dir_dc = rng.normal(size=(N_SPC,))
    dir_dc /= np.linalg.norm(dir_dc)
    np.testing.assert_allclose(
        float(jnp.sum(g_ddc * dir_dc)), _fd_dir(4, dir_dc, 1.0e-5), rtol=1e-6, atol=1e-9
    )


def test_vdiff_zero_dt_sec_safe_and_differentiable():
    """`dt_sec == 0.0` must avoid 0/0 NaN int32 UB, return exact identity, and give finite grad."""
    state, met, _ = _make_synthetic_case("convective")
    nlp, dts = compute_vdiff_substeps(
        met.zf, met.zh, met.kz, met.pbl, met.hol, met.convct, met.lcbl, 0.0
    )
    assert int(nlp) == 1
    assert float(dts) == 0.0

    out = jax.jit(vdiff_step)(state, met, 0.0)
    np.testing.assert_array_equal(np.asarray(out.conc), np.asarray(state.conc))
    np.testing.assert_array_equal(np.asarray(out.ddep), np.asarray(state.ddep))

    def loss_dt(dt_s):
        o = vdiff_step(state, met, dt_s)
        return jnp.sum(o.conc) + jnp.sum(o.ddep)

    g_dt = jax.jit(jax.grad(loss_dt))(jnp.asarray(0.0, dtype=jnp.float64))
    assert np.isfinite(float(g_dt))


def test_vdiff_input_validation_and_moist_air_density():
    """Verify invalid hybrid ddep units, oversized 2D emis, and moist-air density physics."""
    state, met, _ = _make_synthetic_case("convective")

    # Reject ambiguous hybrid ddep units (dens1 without dd_conv)
    with pytest.raises(ValueError, match="dens1 cannot be specified when dd_conv is None"):
        vdiff_step(state, met, DT_SEC, dens1=1.2)

    # Reject out-of-range 2D emissions (desid_lays > nz)
    met_bad_emis = dataclasses.replace(met, emis=jnp.zeros((NZ + 5, N_SPC), dtype=jnp.float64))
    with pytest.raises(ValueError, match="2D met.emis must have shape"):
        vdiff_step(state, met_bad_emis, DT_SEC)

    # Consistent delp clamping when convct=True and pbl <= zf[0]: finite, non-NaN output
    # (fixed n_substeps isolates MATRIX1 diagonal bb1[0] >= 1 from adaptive CFL explosion)
    met_edge_pbl = dataclasses.replace(met, pbl=jnp.asarray(10.0, dtype=jnp.float64))
    out_edge = jax.jit(lambda s, m: vdiff_step(s, m, DT_SEC, n_substeps=10))(state, met_edge_pbl)
    assert np.all(np.isfinite(np.asarray(out_edge.conc)))

    # Moist-air density: humid air (20,000 ppmV H2O) is ~0.756% less dense than dry air
    rho_dry = float(air_density_kg_m3(295.0, 1.0, 0.0))
    rho_moist = float(air_density_kg_m3(295.0, 1.0, 2.0e4))
    expected_ratio = 1.0 - 0.02 * (28.9628 - 18.0153) / 28.9628
    np.testing.assert_allclose(rho_moist / rho_dry, expected_ratio, rtol=1e-14)
    # Check NIST-2019 DRGASUNIV = 6.02214076e23 * 1.380649e-23
    expected_dry = 101325.0 * 0.0289628 / (6.02214076e23 * 1.380649e-23 * 295.0)
    np.testing.assert_allclose(rho_dry, expected_dry, rtol=1e-14)


def test_vdiff_vmap_grad_mixed_regimes_no_nans():
    """Verify `vmap(grad)` across mixed convective & stable columns has zero NaNs."""
    st_c, met_c, _ = _make_synthetic_case("convective")
    st_s, met_s, _ = _make_synthetic_case("stable")

    st_batch = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), st_c, st_s)
    met_batch = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), met_c, met_s)

    def loss_single(st: ColumnState, m: ColumnMet) -> jax.Array:
        out = vdiff_step(st, m, DT_SEC)
        return jnp.sum(out.conc[0]) + jnp.sum(out.ddep)

    grad_single = jax.jit(jax.grad(loss_single, argnums=(0, 1), allow_int=True))
    grad_batch = jax.jit(jax.vmap(jax.grad(loss_single, argnums=(0, 1), allow_int=True)))

    gs_c, gm_c = grad_single(st_c, met_c)
    gs_s, gm_s = grad_single(st_s, met_s)
    gs_b, gm_b = grad_batch(st_batch, met_batch)

    assert float(gm_b.kz[0, -1]) == 0.0
    assert float(gm_b.kz[1, -1]) == 0.0

    for field in ["conc", "ddep"]:
        assert np.all(np.isfinite(np.asarray(getattr(gs_b, field))))
        np.testing.assert_allclose(getattr(gs_b, field)[0], getattr(gs_c, field), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(getattr(gs_b, field)[1], getattr(gs_s, field), rtol=1e-12, atol=1e-13)

    for field in ["kz", "pbl", "hol", "vd", "emis", "zf", "zh"]:
        assert np.all(np.isfinite(np.asarray(getattr(gm_b, field))))
        np.testing.assert_allclose(getattr(gm_b, field)[0], getattr(gm_c, field), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(getattr(gm_b, field)[1], getattr(gm_s, field), rtol=1e-12, atol=1e-13)


# ---------------------------------------------------------------------------
# (c) Height-integrated mixing-ratio conservation (constant-density tracer mass)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", ["convective", "stable"])
def test_vdiff_height_integrated_mixing_ratio_conservation(regime: str):
    """Verify exact conservation of `sum_k dzh[k] * conc[k, s]` [ppmV * m].

    Matches CMAQ Z-coordinate `vdiffacmx.F` (uncoupled mixing-ratio diffusion
    without `rho(z)` weighting; equivalent to column tracer mass conservation
    under constant air density). Also verifies that nonzero `kz[-1]` cannot
    leak tracer out the model top.
    """
    state, met, dzh = _make_synthetic_case(regime=regime, zero_surface_exchange=True)

    conc_sharp = np.array(state.conc, copy=True)
    conc_sharp[:, 0] = 0.0
    conc_sharp[0, 0] = 5.0  # pure surface impulse
    conc_sharp[:, 1] = 0.0
    conc_sharp[7, 1] = 3.0  # mid-PBL impulse
    conc_sharp[:, 2] = 0.0
    conc_sharp[int(met.lcbl) - 1, 2] = 2.0  # PBL-top impulse
    conc_sharp[:, 3] = 0.0
    conc_sharp[NZ - 1, 3] = 4.0  # model-top impulse (stresses zero-flux top BC)
    state = ColumnState.from_conc(conc_sharp)

    col_int_before = np.sum(dzh[:, None] * np.asarray(state.conc), axis=0)

    out = jax.jit(vdiff_step)(state, met, DT_SEC)
    col_int_after = np.sum(dzh[:, None] * np.asarray(out.conc), axis=0)

    # Mixing must actually occur (non-trivial check)
    assert np.max(np.abs(np.asarray(out.conc) - conc_sharp)) > 1e-2

    # Height-integrated mixing ratio must be conserved to float64 precision
    np.testing.assert_allclose(col_int_after, col_int_before, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(out.ddep), np.zeros((N_SPC,)))

    # Passing nonzero kz[-1] must produce identical results and zero top-BC leak
    met_nonzero_top = dataclasses.replace(met, kz=met.kz.at[-1].set(10.0))
    out_nonzero_top = jax.jit(vdiff_step)(state, met_nonzero_top, DT_SEC)
    np.testing.assert_array_equal(np.asarray(out_nonzero_top.conc), np.asarray(out.conc))


# ---------------------------------------------------------------------------
# (d) Well-mixed uniform profile preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", ["convective", "stable"])
def test_vdiff_well_mixed_uniform_preservation(regime: str):
    _, met, _ = _make_synthetic_case(regime=regime, zero_surface_exchange=True)

    uniform_vals = np.array([0.045, 0.012, 0.003, 0.250, 1.000], dtype=np.float64)
    conc_uniform = np.broadcast_to(uniform_vals[None, :], (NZ, N_SPC)).copy()
    state = ColumnState.from_conc(conc_uniform)

    out = jax.jit(vdiff_step)(state, met, DT_SEC)

    np.testing.assert_allclose(np.asarray(out.conc), conc_uniform, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(out.ddep), np.zeros((N_SPC,)))


# ---------------------------------------------------------------------------
# (e) Sub-hourly Met3D interpolation: LPBL & CONVCT consistency + aero budget
# ---------------------------------------------------------------------------


def test_interp_met_3d_recomputes_lcbl_and_convct_preventing_negative_aerosol():
    """Verify `_interp_met_3d` recomputes `lcbl`/`convct` from interpolated met (CMAQ GET_MET).

    Regresses the convective PBL-growth bug where holding `lcbl` at `met_end` for `w >= 0.5`
    while linearly interpolating `pbl` left `pbl < zf[lcbl - 2]`, making ACM2's `mdwn[lcbl - 1]`
    negative and subtracting nearly equal absolute amounts of surface-level mass from upper-CBL
    aerosol species (driving low-concentration APOC negative).
    """
    from cmaq_jax.aero_data import AeroState, load_aero_table
    from cmaq_jax.driver_3d import Met3D, State3D, _interp_met_3d, vdiff_3d_step

    zf, zh, dzh = _make_35_layer_grid()
    ny, nx, n_spc = 1, 1, 4
    aero_table = load_aero_table()
    n_aer = aero_table.n_aerospc
    i_apoc = aero_table.species_index["APOC"]
    i_apncom = aero_table.species_index["APNCOM"]
    i_aso4 = aero_table.species_index["ASO4"]

    def _make_hour_met(pbl_val: float, hol_val: float, superadiabatic: bool) -> Met3D:
        lcbl_val = int(np.clip(int(np.searchsorted(zf, pbl_val)) + 1, 1, NZ - 1))
        # Superadiabatic surface layer (thetav[0] > thetav[1]) vs stable inversion
        t_1d = 296.0 - 0.0065 * zh
        if superadiabatic:
            t_1d[0] = t_1d[1] + 2.0
        else:
            t_1d[0] = t_1d[1] - 2.0
        p_1d = np.exp(-zh / 8500.0)
        h2o_1d = np.full((NZ,), 1.2e4, dtype=np.float64)
        rho_1d = air_density_kg_m3(t_1d, p_1d, h2o_1d)
        convct_val = bool(superadiabatic and (hol_val < -0.02) and (lcbl_val > 3))
        z_norm = zf / max(pbl_val, 1.0)
        kz_1d = np.where(
            zf < pbl_val,
            5.0 + 45.0 * z_norm * np.maximum(0.0, 1.0 - z_norm) ** 1.5,
            0.2,
        )
        kz_1d[-1] = 0.0
        ae_mass = np.zeros((19, ny, nx, n_aer, 3), dtype=np.float64)
        ae_mass[0, :, :, i_apoc, 1] = 1.0e-4
        ae_mass[0, :, :, i_apncom, 1] = 1.0e-4
        ae_mass[0, :, :, i_aso4, 1] = 2.0e-4
        ae_mass[5, :, :, i_aso4, 1] = 5.0e-5  # elevated plume emission
        ae_num = np.full((19, ny, nx, 3), 1.0e3, dtype=np.float64)
        ae_srf = np.full((19, ny, nx, 3), 1.0e-9, dtype=np.float64)
        return Met3D(
            rhoj=jnp.broadcast_to((rho_1d * zf[-1])[:, None, None], (NZ, ny, nx)),
            u=jnp.zeros((NZ, ny, nx + 1), dtype=jnp.float64),
            v=jnp.zeros((NZ, ny + 1, nx), dtype=jnp.float64),
            bcon=None,
            zf=jnp.broadcast_to(jnp.asarray(zf)[:, None, None], (NZ, ny, nx)),
            zh=jnp.broadcast_to(jnp.asarray(zh)[:, None, None], (NZ, ny, nx)),
            kz=jnp.broadcast_to(jnp.asarray(kz_1d)[:, None, None], (NZ, ny, nx)),
            pbl=jnp.full((ny, nx), pbl_val, dtype=jnp.float64),
            hol=jnp.full((ny, nx), hol_val, dtype=jnp.float64),
            convct=jnp.full((ny, nx), convct_val, dtype=jnp.bool_),
            lcbl=jnp.full((ny, nx), lcbl_val, dtype=jnp.int32),
            temp=jnp.broadcast_to(jnp.asarray(t_1d)[:, None, None], (NZ, ny, nx)),
            pres=jnp.broadcast_to(jnp.asarray(p_1d)[:, None, None], (NZ, ny, nx)),
            h2o=jnp.broadcast_to(jnp.asarray(h2o_1d)[:, None, None], (NZ, ny, nx)),
            rj=jnp.zeros((NZ, ny, nx, 1), dtype=jnp.float64),
            het=jnp.zeros((NZ, ny, nx, 1), dtype=jnp.float64),
            seawater=jnp.zeros((NZ, ny, nx), dtype=jnp.float64),
            lsunlight=jnp.ones((NZ, ny, nx), dtype=jnp.bool_),
            vd=jnp.full((ny, nx, n_spc), 0.005, dtype=jnp.float64),
            emis=jnp.full((19, ny, nx, n_spc), 1.0e-7, dtype=jnp.float64),
            airdens=jnp.broadcast_to(jnp.asarray(rho_1d)[:, None, None], (NZ, ny, nx)),
            aero_vd=AeroState(
                mass=jnp.full((ny, nx, n_aer, 3), 5.0e-4, dtype=jnp.float64),
                num=jnp.full((ny, nx, 3), 5.0e-4, dtype=jnp.float64),
                srf=jnp.full((ny, nx, 3), 5.0e-4, dtype=jnp.float64),
            ),
            aero_emis=AeroState(
                mass=jnp.asarray(ae_mass),
                num=jnp.asarray(ae_num),
                srf=jnp.asarray(ae_srf),
            ),
        )

    # Morning convective PBL growth: hour start PBL=250m (lcbl=5) -> hour end PBL=850m (lcbl=11)
    met_start = _make_hour_met(pbl_val=250.0, hol_val=-2.0, superadiabatic=True)
    met_end = _make_hour_met(pbl_val=850.0, hol_val=-15.0, superadiabatic=True)
    assert int(met_start.lcbl[0, 0]) == 5
    assert int(met_end.lcbl[0, 0]) == 11

    # Build sharp surface-to-aloft aerosol profile matching step-7 symptom
    conc0 = np.full((NZ, ny, nx, n_spc), 1.0e-4, dtype=np.float64)
    conc0[:8, :, :, 0] = 2.0e-3  # SO2-like
    mass0 = np.full((NZ, ny, nx, n_aer, 3), 1.0e-3, dtype=np.float64)
    mass0[:, :, :, i_apoc, 1] = np.where(np.arange(NZ) < 8, 1.0, 0.00875)[:, None, None]
    mass0[:, :, :, i_apncom, 1] = np.where(np.arange(NZ) < 8, 1.1, 0.0168)[:, None, None]
    mass0[:, :, :, i_aso4, 1] = np.where(np.arange(NZ) < 8, 1.4, 0.387)[:, None, None]
    num0 = np.full((NZ, ny, nx, 3), 1.0e8, dtype=np.float64)
    srf0 = np.full((NZ, ny, nx, 3), 1.0e-4, dtype=np.float64)
    state0 = State3D.from_conc(
        jnp.asarray(conc0),
        aero=AeroState(mass=jnp.asarray(mass0), num=jnp.asarray(num0), srf=jnp.asarray(srf0)),
    )

    # 1. Confirm stale nearest-hour lcbl=11 at step 7 (w=7.5/12) reproduces the negative APOC
    w7 = jnp.asarray(7.5 / 12.0, dtype=jnp.float64)
    met_7 = _interp_met_3d(met_start, met_end, w7)
    met_7_stale = dataclasses.replace(met_7, lcbl=met_end.lcbl)
    out_stale = vdiff_3d_step(state0, met_7_stale, 300.0, aero_table=aero_table)
    assert float(out_stale.aero.mass[10, 0, 0, i_apoc, 1]) < 0.0

    # 2. With fixed _interp_met_3d, all 12 substeps satisfy zf[lcbl-2] <= pbl < zf[lcbl-1]
    #    and keep all aerosol mass/num/srf strictly non-negative
    st = state0
    for step_idx in range(12):
        w_k = jnp.asarray((step_idx + 0.5) / 12.0, dtype=jnp.float64)
        mk = _interp_met_3d(met_start, met_end, w_k)
        lcbl_k = int(mk.lcbl[0, 0])
        pbl_k = float(mk.pbl[0, 0])
        assert zf[lcbl_k - 2] <= pbl_k < zf[lcbl_k - 1]
        assert bool(mk.convct[0, 0]) is True
        st = vdiff_3d_step(st, mk, 300.0, aero_table=aero_table)
        assert float(jnp.min(st.aero.mass)) >= 0.0
        assert float(jnp.min(st.aero.num)) >= 0.0
        assert float(jnp.min(st.aero.srf)) >= 0.0

    # 3. Evening PBL collapse (met_end -> met_start) and morning stable->convective transition
    met_stable = _make_hour_met(pbl_val=20.0, hol_val=10.0, superadiabatic=False)
    for m_a, m_b in [(met_end, met_start), (met_stable, met_end)]:
        for step_idx in range(12):
            w_k = jnp.asarray((step_idx + 0.5) / 12.0, dtype=jnp.float64)
            mk = _interp_met_3d(m_a, m_b, w_k)
            lcbl_k = int(mk.lcbl[0, 0])
            pbl_k = float(mk.pbl[0, 0])
            if lcbl_k >= 2:
                assert zf[lcbl_k - 2] <= pbl_k < zf[lcbl_k - 1]
            if bool(mk.convct[0, 0]):
                assert lcbl_k > 3 and float(mk.hol[0, 0]) < -0.02
            out_k = vdiff_3d_step(state0, mk, 300.0, aero_table=aero_table)
            assert float(jnp.min(out_k.aero.mass)) >= 0.0

    # 4. Exact Z-coordinate height-integrated mixing-ratio conservation over vdiff_3d_step
    #    (zero vd so deposition truncation vanishes -> float64 machine precision)
    met_7_novd = dataclasses.replace(
        met_7,
        vd=jnp.zeros_like(met_7.vd),
        aero_vd=AeroState(
            mass=jnp.zeros_like(met_7.aero_vd.mass),
            num=jnp.zeros_like(met_7.aero_vd.num),
            srf=jnp.zeros_like(met_7.aero_vd.srf),
        ),
    )
    out_novd = vdiff_3d_step(state0, met_7_novd, 300.0, aero_table=aero_table)
    rho_7 = np.asarray(met_7_novd.airdens[:, 0, 0])
    # SO2 (gas channel 0)
    so2_before = np.sum(dzh * np.asarray(state0.conc[:, 0, 0, 0]))
    so2_emis = np.sum(dzh[:19] * np.asarray(met_7_novd.emis[:, 0, 0, 0])) * 300.0
    so2_after = np.sum(dzh * np.asarray(out_novd.conc[:, 0, 0, 0]))
    np.testing.assert_allclose(so2_after, so2_before + so2_emis, rtol=1e-13, atol=1e-15)
    # All J-mode aerosol mass channels (density-normalized specific mixing ratio aero / rho)
    ae_q_before = np.asarray(state0.aero.mass[:, 0, 0, :, 1]) / rho_7[:, None]
    ae_q_emis = np.asarray(met_7_novd.aero_emis.mass[:, 0, 0, :, 1]) / rho_7[:19, None]
    ae_q_after = np.asarray(out_novd.aero.mass[:, 0, 0, :, 1]) / rho_7[:, None]
    np.testing.assert_allclose(
        np.sum(dzh[:, None] * ae_q_after, axis=0),
        np.sum(dzh[:, None] * ae_q_before, axis=0) + np.sum(dzh[:19, None] * ae_q_emis, axis=0) * 300.0,
        rtol=1e-13,
        atol=1e-15,
    )

    # 5. Reverse-mode AD through _interp_met_3d + vdiff_3d_step is finite and NaN-free
    def _loss(pbl_e, m_in):
        me = dataclasses.replace(met_end, pbl=pbl_e)
        mk = _interp_met_3d(met_start, me, w7)
        st_in = dataclasses.replace(
            state0, aero=AeroState(mass=m_in, num=state0.aero.num, srf=state0.aero.srf)
        )
        return jnp.sum(vdiff_3d_step(st_in, mk, 300.0, aero_table=aero_table).aero.mass)

    g_pbl, g_mass = jax.grad(_loss, argnums=(0, 1))(met_end.pbl, state0.aero.mass)
    assert bool(jnp.all(jnp.isfinite(g_pbl)))
    assert bool(jnp.all(jnp.isfinite(g_mass)))

