"""Verification suite for CMAQ multiscale 3D horizontal diffusion (`src/cmaq_jax/hdiff.py`).

Checks:
  (a) Forward parity against standalone gfortran harnesses linking untouched CMAQ
      v6.0 `hdiff.F`, `hcdiff3d.F`, `deform.F`, `rho_j.F`, and `STENEX/noop`:
        - float64-promoted (`eval_hdiff`, `rtol=1e-12`) across multi-substep
          high-shear, single-substep coarse, anisotropic (`dx1 != dx2`),
          distinct lateral `rhoj_halo`, zero-wind, `jax.jit`, and `jax.vmap` cases.
        - native CMAQ single-precision (`eval_hdiff_f32`, `rtol=1e-5`).
  (b) Reverse-mode AD (`jax.grad`) parity against centered finite differences
      w.r.t. `conc`, `rhoj`, `uhat_jd`, `vhat_jd`, `msfd2`, `dx1`, `dx2`,
      `dt_sec`, `rhoj_halo`, `k11bar`, `k22bar`, coupled `q`, and split
      `rhoj_deform`; zero-wind safe-norm gradient check (no `NaN`s); smooth
      fixed-`n_substeps` AD across CFL jump thresholds; runtime errors on
      `nsteps > max_substeps`, `int32` overflow, and `dt_cfl <= 0` / `dt_sec < 0`.
  (c) Exact physics invariants:
        - Well-mixed horizontal uniformity preservation under heterogeneous
          `rhoj`, winds, and `msfd2` in both `cmaq_dirichlet` and `zero_flux`
          boundary modes.
        - Exact domain-integrated tracer mass conservation (`sum_{z,y,x} rhoj * conc`
          `[ppmV * kg m^-2]`): unconditionally for `bc="zero_flux"`, and for
          `bc="cmaq_dirichlet"` when `nsteps == 1` or on compactly supported
          plumes (plus exact discrete boundary-flux balance when `nsteps > 1`
          with boundary gradients).
        - Discrete maximum principle and non-negativity under CFL stability.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.hdiff import (
    compute_hdiff_coeffs,
    compute_hdiff_substeps,
    compute_wind_deformation,
    hdiff_coupled_step,
    hdiff_multiscale_step,
    hdiff_step,
)

ROOT = Path(__file__).resolve().parents[1]
FORTRAN_HDIFF_BIN = ROOT / "reference/fortran_hdiff/build/eval_hdiff"
FORTRAN_HDIFF_F32_BIN = ROOT / "reference/fortran_hdiff/build/eval_hdiff_f32"


def _run_fortran_hdiff(
    tmp_path: Path,
    *,
    conc0: np.ndarray,
    rhoj_halo: np.ndarray,
    uhat_jd: np.ndarray,
    vhat_jd: np.ndarray,
    msfd2: np.ndarray,
    dx1: float,
    dx2: float,
    dt_sec: int,
    binary: Path = FORTRAN_HDIFF_BIN,
) -> dict[str, np.ndarray | int | float]:
    """Run the untouched CMAQ Fortran HDIFF reference binary on a 3D case."""
    if not binary.exists():
        pytest.skip(
            f"Fortran reference binary {binary} not built; "
            f"run `make -C reference/fortran_hdiff`"
        )

    conc0 = np.ascontiguousarray(conc0, dtype=np.float64)
    rhoj_halo = np.ascontiguousarray(rhoj_halo, dtype=np.float64)
    uhat_jd = np.ascontiguousarray(uhat_jd, dtype=np.float64)
    vhat_jd = np.ascontiguousarray(vhat_jd, dtype=np.float64)
    msfd2 = np.ascontiguousarray(msfd2, dtype=np.float64)

    nz, ny, nx, n_spc = conc0.shape
    assert rhoj_halo.shape == (nz, ny + 2, nx + 2)
    assert uhat_jd.shape == (nz, ny, nx + 1)
    assert vhat_jd.shape == (nz, ny + 1, nx)
    assert msfd2.shape == (ny + 1, nx + 1)

    in_path = tmp_path / "hdiff_in.bin"
    out_path = tmp_path / "hdiff_out.bin"

    with in_path.open("wb") as f:
        f.write(struct.pack("<5i", nz, ny, nx, n_spc, int(dt_sec)))
        f.write(struct.pack("<2d", float(dx1), float(dx2)))
        f.write(rhoj_halo.tobytes())
        f.write(uhat_jd.tobytes())
        f.write(vhat_jd.tobytes())
        f.write(msfd2.tobytes())
        f.write(conc0.tobytes())

    subprocess.run([str(binary), str(in_path), str(out_path)], check=True)

    raw = out_path.read_bytes()
    offset = 0
    (nsteps,) = struct.unpack_from("<i", raw, offset)
    offset += 4
    (dt_cfl,) = struct.unpack_from("<d", raw, offset)
    offset += 8

    def _read_arr(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal offset
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f8", count=n, offset=offset).reshape(shape).copy()
        offset += 8 * n
        return arr

    deform = _read_arr((nz, ny, nx))
    k11bar = _read_arr((nz, ny, nx + 1))
    k22bar = _read_arr((nz, ny + 1, nx))
    conc_out = _read_arr((nz, ny, nx, n_spc))
    assert offset == len(raw)

    return {
        "nsteps": nsteps,
        "dt_cfl": dt_cfl,
        "deform": deform,
        "k11bar": k11bar,
        "k22bar": k22bar,
        "conc_out": conc_out,
    }


def _make_synthetic_3d_case(
    *,
    nz: int = 4,
    ny: int = 7,
    nx: int = 8,
    n_spc: int = 3,
    dx1: float = 1500.0,
    dx2: float = 1500.0,
    dt_sec: int = 900,
    distinct_halo: bool = False,
    zero_wind: bool = False,
    seed: int = 42,
) -> dict[str, np.ndarray | float | int]:
    """Construct a realistic 3D synthetic HDIFF test case with shear & heterogeneity."""
    rng = np.random.default_rng(seed)

    # Spatially heterogeneous positive air-density Jacobian [kg m^-2]
    z_prof = np.linspace(1200.0, 500.0, nz)[:, None, None]
    y_grad = 1.0 + 0.08 * np.sin(np.linspace(0.0, np.pi, ny))[None, :, None]
    x_grad = 1.0 + 0.06 * np.cos(np.linspace(0.0, 1.5 * np.pi, nx))[None, None, :]
    rhoj = (z_prof * y_grad * x_grad * (1.0 + 0.03 * rng.standard_normal((nz, ny, nx)))).astype(
        np.float64
    )
    if distinct_halo:
        rhoj_halo = np.pad(rhoj, ((0, 0), (1, 1), (1, 1)), mode="edge")
        # Perturb lateral halo cells so boundary RHOJ differs from interior edges
        rhoj_halo[:, 0, :] *= 0.94
        rhoj_halo[:, -1, :] *= 1.07
        rhoj_halo[:, :, 0] *= 1.05
        rhoj_halo[:, :, -1] *= 0.92
    else:
        rhoj_halo = np.pad(rhoj, ((0, 0), (1, 1), (1, 1)), mode="edge")

    # Strong wind shear (so ACOEF * DEFORM exceeds KHMIN = 200 m^2/s in parts of domain)
    if zero_wind:
        uhat_jd = np.zeros((nz, ny, nx + 1), dtype=np.float64)
        vhat_jd = np.zeros((nz, ny + 1, nx), dtype=np.float64)
    else:
        dj_u = 0.5 * (rhoj_halo[:, 1:-1, 1:] + rhoj_halo[:, 1:-1, :-1])
        dj_v = 0.5 * (rhoj_halo[:, 1:, 1:-1] + rhoj_halo[:, :-1, 1:-1])
        u_vel = 15.0 * np.sin(np.linspace(0.0, 2.5 * np.pi, nx + 1))[None, None, :] + 12.0 * np.cos(
            np.linspace(0.0, 2.0 * np.pi, ny)
        )[None, :, None] + rng.normal(0.0, 3.0, (nz, ny, nx + 1))
        v_vel = 14.0 * np.cos(np.linspace(0.0, 2.0 * np.pi, ny + 1))[None, :, None] - 10.0 * np.sin(
            np.linspace(0.0, 2.5 * np.pi, nx)
        )[None, None, :] + rng.normal(0.0, 3.0, (nz, ny + 1, nx))
        uhat_jd = (u_vel * dj_u).astype(np.float64)
        vhat_jd = (v_vel * dj_v).astype(np.float64)

    # Non-unit Lambert-like squared dot-point map-scale factors [dimensionless]
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, ny + 1),
        np.linspace(-1.0, 1.0, nx + 1),
        indexing="ij",
    )
    msfd2 = (0.98 + 0.08 * (xx**2 + yy**2)).astype(np.float64)

    # Multi-species non-uniform mixing ratios [ppmV] including boundary gradients
    y_idx = np.linspace(0.0, 1.0, ny)[None, :, None]
    x_idx = np.linspace(0.0, 1.0, nx)[None, None, :]
    z_idx = np.linspace(0.0, 1.0, nz)[:, None, None]
    c0 = 0.04 + 0.06 * np.exp(-((x_idx - 0.45) ** 2 + (y_idx - 0.5) ** 2) / 0.08) + 0.015 * x_idx
    c1 = 0.01 + 0.08 * (1.0 - z_idx) * (0.5 + 0.5 * np.sin(np.pi * x_idx) * np.cos(0.7 * np.pi * y_idx))
    c2 = 0.20 + 0.12 * y_idx - 0.05 * x_idx + 0.03 * z_idx
    base_species = [c0, c1, c2]
    conc0 = np.stack(
        [
            base_species[s % len(base_species)] + 0.005 * rng.uniform(0.0, 1.0, (nz, ny, nx))
            for s in range(n_spc)
        ],
        axis=-1,
    ).astype(np.float64)

    return {
        "conc0": conc0,
        "rhoj": rhoj,
        "rhoj_halo": rhoj_halo,
        "uhat_jd": uhat_jd,
        "vhat_jd": vhat_jd,
        "msfd2": msfd2,
        "dx1": dx1,
        "dx2": dx2,
        "dt_sec": dt_sec,
    }


# ---------------------------------------------------------------------------
# (a) Forward parity against untouched CMAQ v6.0 Fortran HDIFF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_kwargs,expect_multi_step",
    [
        pytest.param(
            {"dx1": 1500.0, "dx2": 1500.0, "dt_sec": 900, "distinct_halo": False},
            True,
            id="multi_substep_fine_grid",
        ),
        pytest.param(
            {"dx1": 12000.0, "dx2": 12000.0, "dt_sec": 300, "distinct_halo": False},
            False,
            id="single_substep_coarse_grid",
        ),
        pytest.param(
            {"dx1": 2000.0, "dx2": 3500.0, "dt_sec": 1200, "distinct_halo": False},
            True,
            id="anisotropic_dx1_dx2",
        ),
        pytest.param(
            {"dx1": 1800.0, "dx2": 1800.0, "dt_sec": 900, "distinct_halo": True},
            True,
            id="distinct_lateral_rhoj_halo",
        ),
        pytest.param(
            {"dx1": 2000.0, "dx2": 2000.0, "dt_sec": 900, "zero_wind": True},
            False,
            id="zero_wind_khmin_floor",
        ),
    ],
)
def test_fortran_parity_f64_stages_and_end_to_end(
    tmp_path: Path,
    case_kwargs: dict,
    expect_multi_step: bool,
) -> None:
    """Verify exact float64 algorithmic parity across DEFORM, HCDIFF3D, and HDIFF."""
    case = _make_synthetic_3d_case(**case_kwargs)
    ref = _run_fortran_hdiff(
        tmp_path,
        conc0=case["conc0"],
        rhoj_halo=case["rhoj_halo"],
        uhat_jd=case["uhat_jd"],
        vhat_jd=case["vhat_jd"],
        msfd2=case["msfd2"],
        dx1=case["dx1"],
        dx2=case["dx2"],
        dt_sec=case["dt_sec"],
        binary=FORTRAN_HDIFF_BIN,
    )

    if expect_multi_step:
        assert ref["nsteps"] > 1
    else:
        assert ref["nsteps"] >= 1

    rhoj_halo_arg = case["rhoj_halo"] if case_kwargs.get("distinct_halo", False) else None

    deform_jax = compute_wind_deformation(
        case["uhat_jd"],
        case["vhat_jd"],
        case["rhoj"],
        case["dx1"],
        case["dx2"],
        rhoj_halo=rhoj_halo_arg,
    )
    k11bar_jax, k22bar_jax, dt_cfl_jax = compute_hdiff_coeffs(
        deform_jax,
        case["dx1"],
        case["dx2"],
        msfd2=case["msfd2"],
    )
    nsteps_jax, _ = compute_hdiff_substeps(dt_cfl_jax, float(case["dt_sec"]))
    conc_jax = hdiff_multiscale_step(
        case["conc0"],
        case["rhoj"],
        case["uhat_jd"],
        case["vhat_jd"],
        case["dx1"],
        case["dx2"],
        float(case["dt_sec"]),
        msfd2=case["msfd2"],
        rhoj_halo=rhoj_halo_arg,
    )

    assert int(nsteps_jax) == int(ref["nsteps"])
    np.testing.assert_allclose(float(dt_cfl_jax), ref["dt_cfl"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(deform_jax), ref["deform"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(k11bar_jax), ref["k11bar"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(k22bar_jax), ref["k22bar"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(conc_jax), ref["conc_out"], rtol=1e-12, atol=1e-14)


def test_fortran_parity_native_f32(tmp_path: Path) -> None:
    """Verify parity against native CMAQ single-precision (`float32 REAL`) build."""
    case = _make_synthetic_3d_case(dx1=1500.0, dx2=1500.0, dt_sec=900, distinct_halo=True)
    ref_f32 = _run_fortran_hdiff(
        tmp_path,
        conc0=case["conc0"],
        rhoj_halo=case["rhoj_halo"],
        uhat_jd=case["uhat_jd"],
        vhat_jd=case["vhat_jd"],
        msfd2=case["msfd2"],
        dx1=case["dx1"],
        dx2=case["dx2"],
        dt_sec=case["dt_sec"],
        binary=FORTRAN_HDIFF_F32_BIN,
    )

    conc_jax = hdiff_multiscale_step(
        case["conc0"],
        case["rhoj"],
        case["uhat_jd"],
        case["vhat_jd"],
        case["dx1"],
        case["dx2"],
        float(case["dt_sec"]),
        msfd2=case["msfd2"],
        rhoj_halo=case["rhoj_halo"],
    )
    np.testing.assert_allclose(np.asarray(conc_jax), ref_f32["conc_out"], rtol=1e-5, atol=1e-6)


def test_jit_and_vmap_parity(tmp_path: Path) -> None:
    """Verify `jax.jit` and `jax.vmap` over mixed single/multi-substep cases."""
    case_a = _make_synthetic_3d_case(dx1=1500.0, dx2=1500.0, dt_sec=900, seed=11)
    case_b = _make_synthetic_3d_case(dx1=12000.0, dx2=12000.0, dt_sec=300, seed=22)

    ref_a = _run_fortran_hdiff(
        tmp_path,
        conc0=case_a["conc0"],
        rhoj_halo=case_a["rhoj_halo"],
        uhat_jd=case_a["uhat_jd"],
        vhat_jd=case_a["vhat_jd"],
        msfd2=case_a["msfd2"],
        dx1=case_a["dx1"],
        dx2=case_a["dx2"],
        dt_sec=case_a["dt_sec"],
    )
    ref_b = _run_fortran_hdiff(
        tmp_path,
        conc0=case_b["conc0"],
        rhoj_halo=case_b["rhoj_halo"],
        uhat_jd=case_b["uhat_jd"],
        vhat_jd=case_b["vhat_jd"],
        msfd2=case_b["msfd2"],
        dx1=case_b["dx1"],
        dx2=case_b["dx2"],
        dt_sec=case_b["dt_sec"],
    )
    assert ref_a["nsteps"] > 1 and ref_b["nsteps"] == 1

    batched_fn = jax.jit(
        jax.vmap(
            lambda c, r, u, v, m, d1, d2, dt: hdiff_multiscale_step(
                c, r, u, v, d1, d2, dt, msfd2=m
            )
        )
    )
    conc_batch = batched_fn(
        jnp.stack([case_a["conc0"], case_b["conc0"]]),
        jnp.stack([case_a["rhoj"], case_b["rhoj"]]),
        jnp.stack([case_a["uhat_jd"], case_b["uhat_jd"]]),
        jnp.stack([case_a["vhat_jd"], case_b["vhat_jd"]]),
        jnp.stack([case_a["msfd2"], case_b["msfd2"]]),
        jnp.array([case_a["dx1"], case_b["dx1"]]),
        jnp.array([case_a["dx2"], case_b["dx2"]]),
        jnp.array([float(case_a["dt_sec"]), float(case_b["dt_sec"])]),
    )

    np.testing.assert_allclose(np.asarray(conc_batch[0]), ref_a["conc_out"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(conc_batch[1]), ref_b["conc_out"], rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# (b) Reverse-mode AD (`jax.grad`) parity against centered finite differences
# ---------------------------------------------------------------------------


def _check_directional_grad(
    fn,
    arg_idx: int,
    args: tuple,
    eps: float = 1e-6,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    seed: int = 123,
) -> None:
    """Compare reverse-mode `jax.grad` directional derivative vs centered FD."""
    grad_val = jax.grad(fn, argnums=arg_idx)(*args)
    assert np.all(np.isfinite(np.asarray(grad_val)))

    x = jnp.asarray(args[arg_idx], dtype=jnp.float64)
    rng = np.random.default_rng(seed + arg_idx)
    if x.ndim == 0:
        direction = jnp.asarray(1.0, dtype=jnp.float64)
    else:
        d_raw = rng.standard_normal(x.shape)
        direction = jnp.asarray(d_raw / np.linalg.norm(d_raw), dtype=jnp.float64)

    ad_dir = float(jnp.sum(grad_val * direction))
    args_p = list(args)
    args_m = list(args)
    args_p[arg_idx] = x + eps * direction
    args_m[arg_idx] = x - eps * direction
    fd_dir = float((fn(*args_p) - fn(*args_m)) / (2.0 * eps))
    np.testing.assert_allclose(ad_dir, fd_dir, rtol=rtol, atol=atol)


@pytest.mark.parametrize("bc", ["cmaq_dirichlet", "zero_flux"])
def test_multiscale_ad_vs_finite_differences(bc: str) -> None:
    """Verify reverse-mode AD w.r.t. conc, rhoj, uhat_jd, vhat_jd, msfd2, dx1, dx2, dt_sec, rhoj_halo."""
    case = _make_synthetic_3d_case(
        nz=3, ny=5, nx=6, n_spc=2, dx1=1500.0, dx2=1800.0, dt_sec=900, distinct_halo=True
    )
    rng = np.random.default_rng(99)
    weights = jnp.asarray(rng.standard_normal(case["conc0"].shape), dtype=jnp.float64)

    def loss(conc, rhoj, uhat_jd, vhat_jd, msfd2, dx1, dx2, dt_sec, rhoj_halo):
        out = hdiff_multiscale_step(
            conc,
            rhoj,
            uhat_jd,
            vhat_jd,
            dx1,
            dx2,
            dt_sec,
            msfd2=msfd2,
            rhoj_halo=rhoj_halo,
            bc=bc,
        )
        return jnp.sum(weights * out)

    args = (
        jnp.asarray(case["conc0"]),
        jnp.asarray(case["rhoj"]),
        jnp.asarray(case["uhat_jd"]),
        jnp.asarray(case["vhat_jd"]),
        jnp.asarray(case["msfd2"]),
        jnp.asarray(float(case["dx1"])),
        jnp.asarray(float(case["dx2"])),
        jnp.asarray(float(case["dt_sec"])),
        jnp.asarray(case["rhoj_halo"]),
    )

    for idx in range(len(args)):
        _check_directional_grad(loss, idx, args, eps=1e-6, rtol=1e-6, atol=1e-9)


def test_hdiff_step_ad_w_r_t_k11_k22() -> None:
    """Verify reverse-mode AD through `hdiff_step` w.r.t. `k11bar` and `k22bar`."""
    case = _make_synthetic_3d_case(nz=3, ny=5, nx=6, n_spc=2, dx1=1500.0, dx2=1800.0, dt_sec=900)
    deform = compute_wind_deformation(
        case["uhat_jd"], case["vhat_jd"], case["rhoj"], case["dx1"], case["dx2"]
    )
    k11bar, k22bar, _ = compute_hdiff_coeffs(
        deform, case["dx1"], case["dx2"], msfd2=case["msfd2"]
    )
    rng = np.random.default_rng(7)
    weights = jnp.asarray(rng.standard_normal(case["conc0"].shape), dtype=jnp.float64)

    def loss(conc, rhoj, k11, k22):
        out = hdiff_step(
            conc,
            rhoj,
            k11,
            k22,
            case["dx1"],
            case["dx2"],
            float(case["dt_sec"]),
            bc="zero_flux",
        )
        return jnp.sum(weights * out)

    args = (jnp.asarray(case["conc0"]), jnp.asarray(case["rhoj"]), k11bar, k22bar)
    for idx in range(len(args)):
        _check_directional_grad(loss, idx, args, eps=1e-6, rtol=1e-6, atol=1e-9)


def test_zero_wind_ad_is_finite_no_nan() -> None:
    """Ensure safe norm in `compute_wind_deformation` gives finite (zero) wind grads at u=v=0."""
    case = _make_synthetic_3d_case(
        nz=2, ny=5, nx=5, n_spc=2, dx1=2000.0, dx2=2000.0, dt_sec=600, zero_wind=True
    )
    weights = jnp.ones_like(jnp.asarray(case["conc0"]))

    def loss(conc, rhoj, uhat_jd, vhat_jd, msfd2):
        out = hdiff_multiscale_step(
            conc,
            rhoj,
            uhat_jd,
            vhat_jd,
            case["dx1"],
            case["dx2"],
            float(case["dt_sec"]),
            msfd2=msfd2,
        )
        return jnp.sum(weights * out * out)

    grads = jax.grad(loss, argnums=(0, 1, 2, 3, 4))(
        jnp.asarray(case["conc0"]),
        jnp.asarray(case["rhoj"]),
        jnp.asarray(case["uhat_jd"]),
        jnp.asarray(case["vhat_jd"]),
        jnp.asarray(case["msfd2"]),
    )
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))
    # At zero wind, ACOEF * DEFORM = 0 < KHMIN = 200 so wind gradients are identically 0
    np.testing.assert_array_equal(np.asarray(grads[2]), 0.0)
    np.testing.assert_array_equal(np.asarray(grads[3]), 0.0)


def test_fixed_n_substeps_smooth_ad_across_cfl_threshold() -> None:
    """Verify fixed `n_substeps` gives smooth gradients straddling `dt_sec = dt_cfl`."""
    case = _make_synthetic_3d_case(nz=2, ny=5, nx=5, n_spc=2, dx1=2000.0, dx2=2000.0, dt_sec=600)
    deform = compute_wind_deformation(
        case["uhat_jd"], case["vhat_jd"], case["rhoj"], case["dx1"], case["dx2"]
    )
    _, _, dt_cfl = compute_hdiff_coeffs(deform, case["dx1"], case["dx2"], msfd2=case["msfd2"])
    dt_jump = float(dt_cfl)  # Adaptive nsteps jumps from 1 to 2 across this point

    rng = np.random.default_rng(55)
    weights = jnp.asarray(rng.standard_normal(case["conc0"].shape), dtype=jnp.float64)

    def loss_fixed(dt_sec):
        out = hdiff_multiscale_step(
            case["conc0"],
            case["rhoj"],
            case["uhat_jd"],
            case["vhat_jd"],
            case["dx1"],
            case["dx2"],
            dt_sec,
            msfd2=case["msfd2"],
            n_substeps=4,
        )
        return jnp.sum(weights * out)

    ad_grad = float(jax.grad(loss_fixed)(jnp.asarray(dt_jump)))
    eps = 1e-4 * dt_jump
    fd_grad = float((loss_fixed(dt_jump + eps) - loss_fixed(dt_jump - eps)) / (2.0 * eps))
    np.testing.assert_allclose(ad_grad, fd_grad, rtol=1e-7, atol=1e-10)


def test_max_substeps_overflow_raises() -> None:
    """Verify adaptive `while_loop` raises rather than silently truncating when nsteps > max_substeps."""
    case = _make_synthetic_3d_case(nz=2, ny=4, nx=4, n_spc=1, dx1=1000.0, dx2=1000.0, dt_sec=3600)
    deform = compute_wind_deformation(
        case["uhat_jd"], case["vhat_jd"], case["rhoj"], case["dx1"], case["dx2"]
    )
    _, _, dt_cfl = compute_hdiff_coeffs(deform, case["dx1"], case["dx2"], msfd2=case["msfd2"])
    nsteps, _ = compute_hdiff_substeps(dt_cfl, float(case["dt_sec"]))
    assert int(nsteps) > 2

    fn = jax.jit(
        lambda c, r, u, v, m: hdiff_multiscale_step(
            c,
            r,
            u,
            v,
            case["dx1"],
            case["dx2"],
            float(case["dt_sec"]),
            msfd2=m,
            max_substeps=2,
        )
    )
    with pytest.raises(Exception, match="max_substeps"):
        out = fn(
            jnp.asarray(case["conc0"]),
            jnp.asarray(case["rhoj"]),
            jnp.asarray(case["uhat_jd"]),
            jnp.asarray(case["vhat_jd"]),
            jnp.asarray(case["msfd2"]),
        )
        jax.block_until_ready(out)


def test_substeps_int32_overflow_and_invalid_dt_raise() -> None:
    """Guard against int32 wraparound (`dt_sec/dt_cfl >= 2**31 - 1`) and `dt_cfl <= 0`."""
    substeps_jit = jax.jit(compute_hdiff_substeps)

    # int32 overflow in compute_hdiff_substeps must raise, never silently wrap to 1
    with pytest.raises(Exception, match="overflows int32"):
        nsteps, dt = substeps_jit(jnp.asarray(1.0), jnp.asarray(1.0e12))
        jax.block_until_ready((nsteps, dt))

    # Invalid dt_cfl <= 0, NaN, or dt_sec < 0 must raise
    for bad_dt_cfl, bad_dt_sec in [
        (0.0, 900.0),
        (-5.0, 900.0),
        (np.nan, 900.0),
        (100.0, -1.0),
        (100.0, np.inf),
    ]:
        with pytest.raises(Exception, match="dt_cfl > 0"):
            nsteps, dt = substeps_jit(jnp.asarray(bad_dt_cfl), jnp.asarray(bad_dt_sec))
            jax.block_until_ready((nsteps, dt))

    # End-to-end hdiff_step with extreme ratio >= 2**31 - 1 must raise max_substeps error
    case = _make_synthetic_3d_case(nz=2, ny=4, nx=4, n_spc=1, dx1=1000.0, dx2=1000.0, dt_sec=900)
    k11 = jnp.ones((2, 4, 5), dtype=jnp.float64) * 1.0e6
    k22 = jnp.ones((2, 5, 4), dtype=jnp.float64) * 1.0e6
    step_jit = jax.jit(
        lambda c, r, k1, k2, dt_s, dt_c: hdiff_step(
            c, r, k1, k2, 1000.0, 1000.0, dt_s, dt_cfl=dt_c, max_substeps=16
        )
    )
    with pytest.raises(Exception, match="max_substeps"):
        out = step_jit(case["conc0"], case["rhoj"], k11, k22, jnp.asarray(1.0e12), jnp.asarray(1.0))
        jax.block_until_ready(out)

    # Zero diffusivity (effkb == 0 -> dt_cfl = +inf) is a valid no-op
    k11_zero = jnp.zeros((2, 4, 5), dtype=jnp.float64)
    k22_zero = jnp.zeros((2, 5, 4), dtype=jnp.float64)
    out_zero = hdiff_step(case["conc0"], case["rhoj"], k11_zero, k22_zero, 1000.0, 1000.0, 900.0)
    np.testing.assert_allclose(np.asarray(out_zero), case["conc0"], rtol=1e-14, atol=1e-15)

    # Negative diffusivity (effkb < 0) must raise rather than silently becoming a no-op
    with pytest.raises(Exception, match="dt_cfl > 0"):
        out_neg = jax.jit(
            lambda c, r: hdiff_step(c, r, -k11, -k22, 1000.0, 1000.0, 900.0)
        )(case["conc0"], case["rhoj"])
        jax.block_until_ready(out_neg)


def test_hdiff_coupled_step_and_split_rhoj_deform() -> None:
    """Verify q-space `hdiff_coupled_step` equivalence, AD, and split `rhoj_deform` support."""
    case = _make_synthetic_3d_case(
        nz=3, ny=5, nx=6, n_spc=2, dx1=1500.0, dx2=1800.0, dt_sec=900, distinct_halo=True
    )
    rhoj_deform = case["rhoj"] * 0.97
    rhoj_deform_halo = case["rhoj_halo"] * 0.97

    deform = compute_wind_deformation(
        case["uhat_jd"],
        case["vhat_jd"],
        rhoj_deform,
        case["dx1"],
        case["dx2"],
        rhoj_halo=rhoj_deform_halo,
    )
    k11bar, k22bar, dt_cfl = compute_hdiff_coeffs(
        deform, case["dx1"], case["dx2"], msfd2=case["msfd2"]
    )

    q0 = case["rhoj"][:, :, :, None] * case["conc0"]
    q_out = hdiff_coupled_step(
        q0,
        case["rhoj"],
        k11bar,
        k22bar,
        case["dx1"],
        case["dx2"],
        float(case["dt_sec"]),
        dt_cfl=dt_cfl,
        rhoj_halo=case["rhoj_halo"],
        bc="zero_flux",
    )
    conc_split = hdiff_multiscale_step(
        case["conc0"],
        case["rhoj"],
        case["uhat_jd"],
        case["vhat_jd"],
        case["dx1"],
        case["dx2"],
        float(case["dt_sec"]),
        msfd2=case["msfd2"],
        rhoj_halo=case["rhoj_halo"],
        rhoj_deform=rhoj_deform,
        rhoj_deform_halo=rhoj_deform_halo,
        bc="zero_flux",
    )
    np.testing.assert_allclose(
        np.asarray(q_out) / case["rhoj"][:, :, :, None],
        np.asarray(conc_split),
        rtol=1e-14,
        atol=1e-15,
    )

    # Reverse-mode AD w.r.t. q0 and split rhoj_deform
    rng = np.random.default_rng(31)
    weights = jnp.asarray(rng.standard_normal(q0.shape), dtype=jnp.float64)

    def loss_coupled(q_in, rhoj_in):
        return jnp.sum(
            weights
            * hdiff_coupled_step(
                q_in,
                rhoj_in,
                k11bar,
                k22bar,
                case["dx1"],
                case["dx2"],
                float(case["dt_sec"]),
                bc="zero_flux",
            )
        )

    _check_directional_grad(
        loss_coupled, 0, (jnp.asarray(q0), jnp.asarray(case["rhoj"])), eps=1e-6, rtol=1e-6
    )
    _check_directional_grad(
        loss_coupled, 1, (jnp.asarray(q0), jnp.asarray(case["rhoj"])), eps=1e-4, rtol=1e-6
    )

    def loss_split(rhoj_def_in):
        return jnp.sum(
            weights
            * hdiff_multiscale_step(
                case["conc0"],
                case["rhoj"],
                case["uhat_jd"],
                case["vhat_jd"],
                case["dx1"],
                case["dx2"],
                float(case["dt_sec"]),
                msfd2=case["msfd2"],
                rhoj_halo=case["rhoj_halo"],
                rhoj_deform=rhoj_def_in,
                rhoj_deform_halo=rhoj_deform_halo,
                bc="zero_flux",
            )
        )

    _check_directional_grad(loss_split, 0, (jnp.asarray(rhoj_deform),), eps=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# (c) Physics invariants: well-mixed uniformity, mass conservation, max principle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bc", ["cmaq_dirichlet", "zero_flux"])
def test_well_mixed_horizontal_uniformity_preserved(bc: str) -> None:
    """Horizontally uniform conc[z, y, x, s] = c0[z, s] is invariant under heterogeneous rhoj/K."""
    case = _make_synthetic_3d_case(
        nz=4, ny=6, nx=7, n_spc=3, dx1=1500.0, dx2=2200.0, dt_sec=900, distinct_halo=True
    )
    c_layer_spc = np.array(
        [[0.04, 0.12, 1.50], [0.06, 0.08, 1.20], [0.09, 0.03, 0.90], [0.15, 0.01, 0.60]],
        dtype=np.float64,
    )
    conc_uniform = np.broadcast_to(c_layer_spc[:, None, None, :], case["conc0"].shape).copy()

    conc_out = hdiff_multiscale_step(
        conc_uniform,
        case["rhoj"],
        case["uhat_jd"],
        case["vhat_jd"],
        case["dx1"],
        case["dx2"],
        float(case["dt_sec"]),
        msfd2=case["msfd2"],
        rhoj_halo=case["rhoj_halo"],
        bc=bc,
    )
    np.testing.assert_allclose(np.asarray(conc_out), conc_uniform, rtol=1e-14, atol=1e-15)


def test_mass_conservation_zero_flux_unconditional() -> None:
    """`bc='zero_flux'` strictly conserves `sum_{z,y,x} rhoj * conc` for multi-substep non-uniform fields."""
    case = _make_synthetic_3d_case(
        nz=4, ny=7, nx=8, n_spc=3, dx1=1500.0, dx2=1800.0, dt_sec=1800, distinct_halo=True
    )
    conc_out = hdiff_multiscale_step(
        case["conc0"],
        case["rhoj"],
        case["uhat_jd"],
        case["vhat_jd"],
        case["dx1"],
        case["dx2"],
        float(case["dt_sec"]),
        msfd2=case["msfd2"],
        rhoj_halo=case["rhoj_halo"],
        bc="zero_flux",
    )

    rhoj_4d = case["rhoj"][:, :, :, None]
    mass_before = np.sum(rhoj_4d * case["conc0"], axis=(1, 2))  # per layer & species
    mass_after = np.sum(rhoj_4d * np.asarray(conc_out), axis=(1, 2))
    np.testing.assert_allclose(mass_after, mass_before, rtol=1e-13, atol=1e-14)


def test_mass_conservation_cmaq_dirichlet_single_step_and_interior_plume() -> None:
    """`bc='cmaq_dirichlet'` conserves mass exactly on nsteps=1 and on compactly supported plumes."""
    # 1. Single-substep case with strong boundary gradients: substep 1 has exact zero boundary flux
    case_1step = _make_synthetic_3d_case(
        nz=3, ny=6, nx=7, n_spc=3, dx1=12000.0, dx2=12000.0, dt_sec=300, distinct_halo=True
    )
    deform = compute_wind_deformation(
        case_1step["uhat_jd"],
        case_1step["vhat_jd"],
        case_1step["rhoj"],
        case_1step["dx1"],
        case_1step["dx2"],
        rhoj_halo=case_1step["rhoj_halo"],
    )
    _, _, dt_cfl = compute_hdiff_coeffs(
        deform, case_1step["dx1"], case_1step["dx2"], msfd2=case_1step["msfd2"]
    )
    nsteps, _ = compute_hdiff_substeps(dt_cfl, float(case_1step["dt_sec"]))
    assert int(nsteps) == 1

    out_1step = hdiff_multiscale_step(
        case_1step["conc0"],
        case_1step["rhoj"],
        case_1step["uhat_jd"],
        case_1step["vhat_jd"],
        case_1step["dx1"],
        case_1step["dx2"],
        float(case_1step["dt_sec"]),
        msfd2=case_1step["msfd2"],
        rhoj_halo=case_1step["rhoj_halo"],
        bc="cmaq_dirichlet",
    )
    rhoj_4d = case_1step["rhoj"][:, :, :, None]
    np.testing.assert_allclose(
        np.sum(rhoj_4d * np.asarray(out_1step), axis=(1, 2)),
        np.sum(rhoj_4d * case_1step["conc0"], axis=(1, 2)),
        rtol=1e-13,
        atol=1e-14,
    )

    # 2. Multi-substep compact interior plume: support stays away from domain walls
    case_plume = _make_synthetic_3d_case(
        nz=2, ny=11, nx=11, n_spc=2, dx1=2000.0, dx2=2000.0, dt_sec=900
    )
    deform_p = compute_wind_deformation(
        case_plume["uhat_jd"],
        case_plume["vhat_jd"],
        case_plume["rhoj"],
        case_plume["dx1"],
        case_plume["dx2"],
    )
    _, _, dt_cfl_p = compute_hdiff_coeffs(
        deform_p, case_plume["dx1"], case_plume["dx2"], msfd2=case_plume["msfd2"]
    )
    nsteps_p, _ = compute_hdiff_substeps(dt_cfl_p, float(case_plume["dt_sec"]))
    assert 2 <= int(nsteps_p) <= 4

    conc_plume = np.full_like(case_plume["conc0"], 0.05)
    conc_plume[:, 5, 5, 0] = 2.0
    conc_plume[:, 5, 5, 1] = 1.5
    out_plume = hdiff_multiscale_step(
        conc_plume,
        case_plume["rhoj"],
        case_plume["uhat_jd"],
        case_plume["vhat_jd"],
        case_plume["dx1"],
        case_plume["dx2"],
        float(case_plume["dt_sec"]),
        msfd2=case_plume["msfd2"],
        bc="cmaq_dirichlet",
    )
    rhoj_p4d = case_plume["rhoj"][:, :, :, None]
    np.testing.assert_allclose(
        np.sum(rhoj_p4d * np.asarray(out_plume), axis=(1, 2)),
        np.sum(rhoj_p4d * conc_plume, axis=(1, 2)),
        rtol=1e-13,
        atol=1e-14,
    )


def test_cmaq_dirichlet_multi_substep_discrete_boundary_flux_balance() -> None:
    """For `bc='cmaq_dirichlet'` with `nsteps > 1` and wall gradients, dM equals exact boundary flux."""
    case = _make_synthetic_3d_case(
        nz=3, ny=6, nx=7, n_spc=3, dx1=1500.0, dx2=1800.0, dt_sec=1200, distinct_halo=True
    )
    deform = compute_wind_deformation(
        case["uhat_jd"],
        case["vhat_jd"],
        case["rhoj"],
        case["dx1"],
        case["dx2"],
        rhoj_halo=case["rhoj_halo"],
    )
    k11bar, k22bar, dt_cfl = compute_hdiff_coeffs(
        deform, case["dx1"], case["dx2"], msfd2=case["msfd2"]
    )
    nsteps_arr, dt_arr = compute_hdiff_substeps(dt_cfl, float(case["dt_sec"]))
    nsteps = int(nsteps_arr)
    dt = float(dt_arr)
    assert nsteps > 1

    out_full = np.asarray(
        hdiff_multiscale_step(
            case["conc0"],
            case["rhoj"],
            case["uhat_jd"],
            case["vhat_jd"],
            case["dx1"],
            case["dx2"],
            float(case["dt_sec"]),
            msfd2=case["msfd2"],
            rhoj_halo=case["rhoj_halo"],
            bc="cmaq_dirichlet",
        )
    )

    # Independently integrate step-by-step and tally the 4 lateral wall fluxes
    rhoj_pad = case["rhoj_halo"]
    rk11 = 0.5 * (rhoj_pad[:, 1:-1, 1:] + rhoj_pad[:, 1:-1, :-1]) * np.asarray(k11bar)
    rk22 = 0.5 * (rhoj_pad[:, 1:, 1:-1] + rhoj_pad[:, :-1, 1:-1]) * np.asarray(k22bar)
    dtdx1s = dt / (case["dx1"] ** 2)
    dtdx2s = dt / (case["dx2"] ** 2)

    c0 = case["conc0"]
    halo_w, halo_e = c0[:, :, 0, :], c0[:, :, -1, :]
    halo_s, halo_n = c0[:, 0, :, :], c0[:, -1, :, :]
    rhoj_4d = case["rhoj"][:, :, :, None]

    q = rhoj_4d * c0
    total_wall_flux = np.zeros((c0.shape[0], c0.shape[3]), dtype=np.float64)
    for _ in range(nsteps):
        c = q / rhoj_4d
        # Net inward flux across West, East, South, North boundaries
        flux_w = np.sum(rk11[:, :, 0, None] * (halo_w - c[:, :, 0, :]), axis=1)
        flux_e = np.sum(rk11[:, :, -1, None] * (halo_e - c[:, :, -1, :]), axis=1)
        flux_s = np.sum(rk22[:, 0, :, None] * (halo_s - c[:, 0, :, :]), axis=1)
        flux_n = np.sum(rk22[:, -1, :, None] * (halo_n - c[:, -1, :, :]), axis=1)
        total_wall_flux += dtdx1s * (flux_w + flux_e) + dtdx2s * (flux_s + flux_n)

        c_x = np.concatenate([halo_w[:, :, None, :], c, halo_e[:, :, None, :]], axis=2)
        c_y = np.concatenate([halo_s[:, None, :, :], c, halo_n[:, None, :, :]], axis=1)
        fx = rk11[:, :, :, None] * (c_x[:, :, 1:, :] - c_x[:, :, :-1, :])
        fy = rk22[:, :, :, None] * (c_y[:, 1:, :, :] - c_y[:, :-1, :, :])
        q = q + dtdx1s * (fx[:, :, 1:, :] - fx[:, :, :-1, :]) + dtdx2s * (fy[:, 1:, :, :] - fy[:, :-1, :, :])

    delta_mass = np.sum(rhoj_4d * (out_full - c0), axis=(1, 2))
    # Confirm wall flux is non-vacuous for nsteps > 1 with boundary gradients
    assert np.max(np.abs(total_wall_flux)) > 1e-4
    np.testing.assert_allclose(delta_mass, total_wall_flux, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("bc", ["cmaq_dirichlet", "zero_flux"])
def test_discrete_maximum_principle_and_positivity(bc: str) -> None:
    """Under CFL stability, HDIFF preserves positivity and never creates new extrema."""
    case = _make_synthetic_3d_case(
        nz=3, ny=7, nx=8, n_spc=3, dx1=1500.0, dx2=1500.0, dt_sec=1200
    )
    conc_out = np.asarray(
        hdiff_multiscale_step(
            case["conc0"],
            case["rhoj"],
            case["uhat_jd"],
            case["vhat_jd"],
            case["dx1"],
            case["dx2"],
            float(case["dt_sec"]),
            msfd2=case["msfd2"],
            bc=bc,
        )
    )
    c_min = np.min(case["conc0"], axis=(1, 2), keepdims=True)
    c_max = np.max(case["conc0"], axis=(1, 2), keepdims=True)
    assert np.all(conc_out >= c_min - 1e-14)
    assert np.all(conc_out <= c_max + 1e-14)
    assert np.all(conc_out >= 0.0)
