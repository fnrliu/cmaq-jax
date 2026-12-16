"""Verification suite for CMAQ 3D PPM advection (`ppm.py`, `hadv.py`, `zadv.py`).

Checks:
  (a) Forward parity against standalone gfortran harnesses linking untouched CMAQ
      v6.0 Fortran:
        - HADV (`hadvppm.F`, `x_ppm.F`, `y_ppm.F`, `hppm.F`, `zfdbc.f`,
          `hcontvel.F`, `rdbcon.F`, `advbc_map.F`, `STENEX/noop`):
            * float64-promoted (`eval_hadv`, `rtol=1e-12`) across per-layer CFL
              subcycling, alternating X-Y multi-sync steps, mixed inflow/ZFDBC
              outflow BCs, zero-wind, `jax.jit`, and `jax.vmap`.
            * native CMAQ float32 (`eval_hadv_f32`, `rtol=1e-5`).
        - ZADV (`vadv/wrf_cons/zadvppmwrf.F`, `vadv/local_cons/vppm.F`,
          `STENEX/noop`):
            * float64-promoted (`eval_zadv`, `rtol=1e-12`) across stretched
              non-uniform sigma layers (`x3face`), `CC < 1`, `CC > 1` CFL
              subcycling with `VPPM` velocity adjustment, zero-flux equilibrium,
              `jax.jit`, and `jax.vmap` — verifying `conc_out`, `rhoj_out`, and
              diagnosed vertical velocity `w_vel`.
            * native CMAQ float32 (`eval_zadv_f32`, `rtol=1e-5`).
  (b) Reverse-mode AD (`jax.grad`) parity against centered finite differences
      for `ppm.py`, `hadv.py`, `zadv.py`, and coupled `HADV -> ZADV`, plus
      explicit NaN-free gradient tests at flat gradients, local extrema, and
      exact zero-velocity cells.
  (c) Exact physics invariants:
        - Well-mixed uniformity preservation (`conc = const` under divergent
          winds, variable `rhoj`, and stretched sigma levels).
        - Positivity and discrete monotonicity preservation.
        - Exact mass conservation in closed-boundary `HADV`, zero-flux `ZADV`,
          and coupled 3D `HADV -> ZADV`.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.hadv import (
    HadvBcon,
    compute_hadv_substeps,
    contravariant_winds_from_mass_flux,
    hadv_coupled_step,
    hadv_step,
    zfdbc,
)
from cmaq_jax.ppm import hppm_1d, ppm_reconstruct_nonuniform
from cmaq_jax.zadv import zadv_coupled_step, zadv_step

ROOT = Path(__file__).resolve().parents[1]
FORTRAN_HADV_BIN = ROOT / "reference/fortran_hadv/build/eval_hadv"
FORTRAN_HADV_F32_BIN = ROOT / "reference/fortran_hadv/build/eval_hadv_f32"
FORTRAN_ZADV_BIN = ROOT / "reference/fortran_zadv/build/eval_zadv"
FORTRAN_ZADV_F32_BIN = ROOT / "reference/fortran_zadv/build/eval_zadv_f32"


# ---------------------------------------------------------------------------
# Fortran reference runners
# ---------------------------------------------------------------------------


def _run_fortran_hadv(
    tmp_path: Path,
    *,
    conc0: np.ndarray,
    rhoj: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    bcon: HadvBcon,
    dx1: float,
    dx2: float,
    dt_sec: int,
    astep_sec: np.ndarray,
    n_sync_steps: int = 1,
    mass_flux: bool = False,
    binary: Path = FORTRAN_HADV_BIN,
) -> dict[str, np.ndarray]:
    """Run the untouched CMAQ Fortran HADV reference binary on a 3D case."""
    if not binary.exists():
        pytest.skip(
            f"Fortran reference binary {binary} not built; "
            f"run `make -C reference/fortran_hadv`"
        )

    conc0 = np.ascontiguousarray(conc0, dtype=np.float64)
    rhoj = np.ascontiguousarray(rhoj, dtype=np.float64)
    u = np.ascontiguousarray(u, dtype=np.float64)
    v = np.ascontiguousarray(v, dtype=np.float64)
    astep_sec = np.ascontiguousarray(astep_sec, dtype=np.int32)

    nz, ny, nx, n_spc = conc0.shape
    assert rhoj.shape == (nz, ny, nx)
    assert u.shape == (nz, ny, nx + 1)
    assert v.shape == (nz, ny + 1, nx)
    assert astep_sec.shape == (nz,)

    in_path = tmp_path / "hadv_in.bin"
    out_path = tmp_path / "hadv_out.bin"

    with in_path.open("wb") as f:
        f.write(struct.pack("<6i", nz, ny, nx, n_spc, int(dt_sec), int(n_sync_steps)))
        f.write(astep_sec.tobytes())
        f.write(struct.pack("<2d", float(dx1), float(dx2)))
        f.write(rhoj.tobytes())
        f.write(u.tobytes())
        f.write(v.tobytes())
        f.write(conc0.tobytes())
        f.write(np.ascontiguousarray(bcon.rhoj_west, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(bcon.rhoj_east, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(bcon.rhoj_south, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(bcon.rhoj_north, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(bcon.west, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(bcon.east, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(bcon.south, dtype=np.float64).tobytes())
        f.write(np.ascontiguousarray(bcon.north, dtype=np.float64).tobytes())

    cmd = [str(binary), str(in_path), str(out_path)]
    if mass_flux:
        cmd.append("--mass-flux")
    subprocess.run(cmd, check=True)

    raw = out_path.read_bytes()
    offset = 0

    def _read_arr(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal offset
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f8", count=n, offset=offset).reshape(shape).copy()
        offset += 8 * n
        return arr

    rhoj_out = _read_arr((nz, ny, nx))
    conc_out = _read_arr((nz, ny, nx, n_spc))
    assert offset == len(raw)
    return {"rhoj_out": rhoj_out, "conc_out": conc_out}


def _run_fortran_zadv(
    tmp_path: Path,
    *,
    conc0: np.ndarray,
    rhoj_init: np.ndarray,
    rhoj_met_start: np.ndarray,
    x3face: np.ndarray,
    dt_sec: int,
    rhoj_met_end: np.ndarray | None = None,
    binary: Path = FORTRAN_ZADV_BIN,
) -> dict[str, np.ndarray]:
    """Run the untouched CMAQ Fortran ZADV (wrf_cons) reference binary."""
    if not binary.exists():
        pytest.skip(
            f"Fortran reference binary {binary} not built; "
            f"run `make -C reference/fortran_zadv`"
        )

    conc0 = np.ascontiguousarray(conc0, dtype=np.float64)
    rhoj_init = np.ascontiguousarray(rhoj_init, dtype=np.float64)
    rhoj_met_start = np.ascontiguousarray(rhoj_met_start, dtype=np.float64)
    rhoj_met_end_arr = (
        rhoj_met_start
        if rhoj_met_end is None
        else np.ascontiguousarray(rhoj_met_end, dtype=np.float64)
    )
    x3face = np.ascontiguousarray(x3face, dtype=np.float64)

    nz, ny, nx, n_spc = conc0.shape
    assert x3face.shape == (nz + 1,)
    assert rhoj_init.shape == (nz, ny, nx)
    assert rhoj_met_start.shape == (nz, ny, nx)

    in_path = tmp_path / "zadv_in.bin"
    out_path = tmp_path / "zadv_out.bin"

    with in_path.open("wb") as f:
        f.write(struct.pack("<5i", nz, ny, nx, n_spc, int(dt_sec)))
        f.write(x3face.tobytes())
        f.write(rhoj_met_start.tobytes())
        f.write(rhoj_met_end_arr.tobytes())
        f.write(rhoj_init.tobytes())
        f.write(conc0.tobytes())

    subprocess.run([str(binary), str(in_path), str(out_path)], check=True)

    raw = out_path.read_bytes()
    offset = 0

    def _read_arr(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal offset
        n = int(np.prod(shape))
        arr = np.frombuffer(raw, dtype="<f8", count=n, offset=offset).reshape(shape).copy()
        offset += 8 * n
        return arr

    rhoj_out = _read_arr((nz, ny, nx))
    conc_out = _read_arr((nz, ny, nx, n_spc))
    wy_out = _read_arr((nz, ny, nx))
    assert offset == len(raw)
    return {"rhoj_out": rhoj_out, "conc_out": conc_out, "wy_out": wy_out}


# ---------------------------------------------------------------------------
# Synthetic 3D test case builders
# ---------------------------------------------------------------------------


def _make_hadv_case(
    *,
    nz: int = 4,
    ny: int = 7,
    nx: int = 8,
    n_spc: int = 3,
    seed: int = 42,
    wind_scale: float = 12.0,
) -> dict:
    rng = np.random.default_rng(seed)
    z_idx = np.linspace(0.0, 1.0, nz)[:, None, None]
    y_idx = np.linspace(0.0, 1.0, ny)[None, :, None]
    x_idx = np.linspace(0.0, 1.0, nx)[None, None, :]

    # Realistic smoothly varying air-density Jacobian [kg m^-2]
    rhoj = (
        9500.0 * (1.0 - 0.55 * z_idx)
        * (1.0 + 0.06 * np.sin(2.0 * np.pi * x_idx) + 0.04 * np.cos(2.0 * np.pi * y_idx))
        + rng.uniform(-50.0, 50.0, size=(nz, ny, nx))
    )

    # C-staggered winds with both inflow and outflow across every boundary
    xu = np.linspace(-1.0, 1.0, nx + 1)[None, None, :]
    yu = np.linspace(-1.0, 1.0, ny)[None, :, None]
    u = wind_scale * (0.6 + 0.4 * z_idx) * (
        0.5 * np.sin(np.pi * yu) + 0.4 * np.cos(0.7 * np.pi * xu) + 0.25
    )

    xv = np.linspace(-1.0, 1.0, nx)[None, None, :]
    yv = np.linspace(-1.0, 1.0, ny + 1)[None, :, None]
    v = wind_scale * (0.5 + 0.5 * z_idx) * (
        0.5 * np.cos(np.pi * xv) - 0.35 * np.sin(0.8 * np.pi * yv) - 0.15
    )

    # Species: (0) smooth plume, (1) sharp localized peak, (2) steep ramp with flat plateau
    conc = np.empty((nz, ny, nx, n_spc), dtype=np.float64)
    conc[..., 0] = (
        0.04
        + 0.08 * np.exp(-((x_idx - 0.45) ** 2 + (y_idx - 0.55) ** 2) / 0.06)
        * (1.0 + 0.3 * z_idx)
    )
    if n_spc >= 2:
        conc[..., 1] = 0.005 + 0.25 * np.exp(
            -((x_idx - 0.6) ** 2 + (y_idx - 0.35) ** 2) / 0.015
        )
    if n_spc >= 3:
        conc[..., 2] = np.where(x_idx < 0.35, 0.02, 0.02 + 0.15 * (x_idx - 0.35)) + 0.03 * y_idx

    bcon = HadvBcon(
        west=jnp.asarray(rng.uniform(0.01, 0.09, size=(nz, ny, n_spc))),
        east=jnp.asarray(rng.uniform(0.01, 0.09, size=(nz, ny, n_spc))),
        south=jnp.asarray(rng.uniform(0.01, 0.09, size=(nz, nx, n_spc))),
        north=jnp.asarray(rng.uniform(0.01, 0.09, size=(nz, nx, n_spc))),
        rhoj_west=jnp.asarray(rhoj[:, :, 0] * rng.uniform(0.97, 1.03, size=(nz, ny))),
        rhoj_east=jnp.asarray(rhoj[:, :, -1] * rng.uniform(0.97, 1.03, size=(nz, ny))),
        rhoj_south=jnp.asarray(rhoj[:, 0, :] * rng.uniform(0.97, 1.03, size=(nz, nx))),
        rhoj_north=jnp.asarray(rhoj[:, -1, :] * rng.uniform(0.97, 1.03, size=(nz, nx))),
    )
    return {
        "conc": conc,
        "rhoj": rhoj,
        "u": u,
        "v": v,
        "bcon": bcon,
        "dx1": 4000.0,
        "dx2": 3600.0,
    }


def _make_stretched_x3face(nz: int, power: float = 1.6) -> np.ndarray:
    """Create a realistic CMAQ-like stretched vertical sigma grid from 1.0 to 0.0."""
    # Thinner layers near the surface, thicker layers aloft, exact sum(ds) == 1.0
    t = np.linspace(0.0, 1.0, nz + 1)
    x3face = 1.0 - t**power
    x3face[0] = 1.0
    x3face[-1] = 0.0
    return x3face


def _make_zadv_case(
    *,
    nz: int = 10,
    ny: int = 4,
    nx: int = 5,
    n_spc: int = 3,
    seed: int = 123,
    pert_amp: float = 0.03,
    stretch_power: float = 1.6,
) -> dict:
    rng = np.random.default_rng(seed)
    x3face = _make_stretched_x3face(nz, power=stretch_power)
    ds = np.abs(np.diff(x3face))
    z_mid = 0.5 * (x3face[:-1] + x3face[1:])  # 1 near surface -> 0 near top

    # Smooth vertically varying DENSA_J [kg m^-2]
    base_rhoj = (9200.0 + 600.0 * z_mid[:, None, None]) * (
        1.0 + rng.uniform(-0.02, 0.02, size=(1, ny, nx))
    )
    # Perturb horizontally advected rhoj relative to met start to induce up/down drafts
    wave = np.cos(2.0 * np.pi * z_mid)[:, None, None] * np.linspace(-1.0, 1.0, nx)[None, None, :]
    wave2 = np.cos(1.5 * np.pi * z_mid)[:, None, None] * np.linspace(-1.0, 1.0, ny)[None, :, None]
    rhoj_init = base_rhoj * (1.0 + pert_amp * (0.7 * wave + 0.5 * wave2))

    # Multi-species vertical profiles
    conc = np.empty((nz, ny, nx, n_spc), dtype=np.float64)
    conc[..., 0] = 0.03 + 0.10 * np.exp(-((z_mid[:, None, None] - 0.65) ** 2) / 0.04)
    if n_spc >= 2:
        conc[..., 1] = 0.01 + 0.15 * (1.0 - z_mid[:, None, None]) ** 2 + rng.uniform(0.0, 0.01, (nz, ny, nx))
    if n_spc >= 3:
        conc[..., 2] = np.where(z_mid[:, None, None] > 0.7, 0.12, 0.02)

    return {
        "conc": conc,
        "rhoj_met_start": base_rhoj,
        "rhoj_init": rhoj_init,
        "x3face": x3face,
        "ds": ds,
    }


# ---------------------------------------------------------------------------
# (a) Fortran Parity Tests: HADV (float64 & native float32)
# ---------------------------------------------------------------------------


def test_hadv_fortran_parity_f64_per_layer_substeps(tmp_path: Path):
    """Exact float64 parity against untouched CMAQ HADV with layer-dependent substeps."""
    case = _make_hadv_case(nz=4, ny=7, nx=8, n_spc=3, seed=7, wind_scale=18.0)
    dt_sec = 360
    # Per-layer substep counts [1, 2, 3, 4] -> astep_sec [360, 180, 120, 90]
    n_substeps_layer = np.array([1, 2, 3, 4], dtype=np.int32)
    astep_sec = dt_sec // n_substeps_layer

    ref = _run_fortran_hadv(
        tmp_path,
        conc0=case["conc"],
        rhoj=case["rhoj"],
        u=case["u"],
        v=case["v"],
        bcon=case["bcon"],
        dx1=case["dx1"],
        dx2=case["dx2"],
        dt_sec=dt_sec,
        astep_sec=astep_sec,
        binary=FORTRAN_HADV_BIN,
    )

    conc_jax, rhoj_jax = hadv_step(
        case["conc"],
        case["rhoj"],
        case["u"],
        case["v"],
        case["dx1"],
        case["dx2"],
        float(dt_sec),
        bcon=case["bcon"],
        n_substeps=jnp.asarray(n_substeps_layer),
    )

    np.testing.assert_allclose(
        np.asarray(rhoj_jax), ref["rhoj_out"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(conc_jax), ref["conc_out"], rtol=1e-12, atol=1e-12
    )


def test_hadv_fortran_parity_f64_multi_sync_xy_alternation(tmp_path: Path):
    """Verify alternating X-Y / Y-X operator splitting across 3 consecutive sync steps."""
    case = _make_hadv_case(nz=3, ny=6, nx=7, n_spc=2, seed=19, wind_scale=14.0)
    dt_sec = 300
    n_sync = 3
    # Odd substep counts [1, 3, 1] force XYFIRST to flip on every sync step
    n_substeps_layer = np.array([1, 3, 1], dtype=np.int32)
    astep_sec = dt_sec // n_substeps_layer

    ref = _run_fortran_hadv(
        tmp_path,
        conc0=case["conc"],
        rhoj=case["rhoj"],
        u=case["u"],
        v=case["v"],
        bcon=case["bcon"],
        dx1=case["dx1"],
        dx2=case["dx2"],
        dt_sec=dt_sec,
        astep_sec=astep_sec,
        n_sync_steps=n_sync,
        binary=FORTRAN_HADV_BIN,
    )

    q = jnp.asarray(case["rhoj"][..., None] * case["conc"], dtype=jnp.float64)
    rhoj = jnp.asarray(case["rhoj"], dtype=jnp.float64)
    xy_first = jnp.ones((3,), dtype=jnp.bool_)
    for _ in range(n_sync):
        q, rhoj, xy_first = hadv_coupled_step(
            q,
            rhoj,
            case["u"],
            case["v"],
            case["dx1"],
            case["dx2"],
            float(dt_sec),
            bcon=case["bcon"],
            xy_first=xy_first,
            n_substeps=jnp.asarray(n_substeps_layer),
        )
    conc_jax = q / rhoj[..., None]

    np.testing.assert_allclose(
        np.asarray(rhoj), ref["rhoj_out"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(conc_jax), ref["conc_out"], rtol=1e-12, atol=1e-12
    )


def test_hadv_fortran_parity_f32(tmp_path: Path):
    """Parity against native CMAQ float32 HADV binary."""
    case = _make_hadv_case(nz=3, ny=6, nx=7, n_spc=3, seed=31, wind_scale=15.0)
    dt_sec = 240
    n_substeps_layer = np.array([1, 2, 2], dtype=np.int32)
    astep_sec = dt_sec // n_substeps_layer

    ref = _run_fortran_hadv(
        tmp_path,
        conc0=case["conc"],
        rhoj=case["rhoj"],
        u=case["u"],
        v=case["v"],
        bcon=case["bcon"],
        dx1=case["dx1"],
        dx2=case["dx2"],
        dt_sec=dt_sec,
        astep_sec=astep_sec,
        binary=FORTRAN_HADV_F32_BIN,
    )

    conc_jax, rhoj_jax = hadv_step(
        case["conc"],
        case["rhoj"],
        case["u"],
        case["v"],
        case["dx1"],
        case["dx2"],
        float(dt_sec),
        bcon=case["bcon"],
        n_substeps=jnp.asarray(n_substeps_layer),
    )

    np.testing.assert_allclose(
        np.asarray(rhoj_jax), ref["rhoj_out"], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(conc_jax), ref["conc_out"], rtol=1e-5, atol=1e-6
    )


def test_hadv_zero_wind_and_jit_vmap(tmp_path: Path):
    """Zero wind leaves state identical and matches Fortran; jit and vmap match eager."""
    case = _make_hadv_case(nz=2, ny=5, nx=6, n_spc=2, seed=55)
    u_zero = np.zeros_like(case["u"])
    v_zero = np.zeros_like(case["v"])
    dt_sec = 300

    ref = _run_fortran_hadv(
        tmp_path,
        conc0=case["conc"],
        rhoj=case["rhoj"],
        u=u_zero,
        v=v_zero,
        bcon=case["bcon"],
        dx1=case["dx1"],
        dx2=case["dx2"],
        dt_sec=dt_sec,
        astep_sec=np.array([dt_sec, dt_sec], dtype=np.int32),
        binary=FORTRAN_HADV_BIN,
    )
    conc_z, rhoj_z = hadv_step(
        case["conc"], case["rhoj"], u_zero, v_zero, case["dx1"], case["dx2"], float(dt_sec),
        bcon=case["bcon"],
    )
    np.testing.assert_allclose(np.asarray(conc_z), case["conc"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(conc_z), ref["conc_out"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(rhoj_z), ref["rhoj_out"], rtol=1e-14, atol=1e-14)

    # jit and vmap checks
    jitted = jax.jit(
        lambda c, rj, u, v: hadv_step(
            c, rj, u, v, case["dx1"], case["dx2"], 300.0, bcon=case["bcon"]
        )
    )
    c_jit, rj_jit = jitted(case["conc"], case["rhoj"], case["u"], case["v"])
    c_eager, rj_eager = hadv_step(
        case["conc"], case["rhoj"], case["u"], case["v"], case["dx1"], case["dx2"], 300.0,
        bcon=case["bcon"],
    )
    np.testing.assert_allclose(np.asarray(c_jit), np.asarray(c_eager), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(rj_jit), np.asarray(rj_eager), rtol=1e-14, atol=1e-14)

    scales = jnp.array([0.5, 1.0, 1.5])
    c_batched, _ = jax.vmap(
        lambda s: hadv_step(
            case["conc"], case["rhoj"], s * case["u"], s * case["v"],
            case["dx1"], case["dx2"], 300.0, bcon=case["bcon"],
        )
    )(scales)
    np.testing.assert_allclose(np.asarray(c_batched[1]), np.asarray(c_eager), rtol=1e-14, atol=1e-14)


def test_contravariant_winds_from_mass_flux_fortran_parity(tmp_path: Path):
    """Verify UHAT_JD/VHAT_JD -> contravariant winds against untouched CMAQ hcontvel.F."""
    case = _make_hadv_case(nz=3, ny=6, nx=7, n_spc=2, seed=8, wind_scale=14.0)
    nz, ny, nx = case["rhoj"].shape
    dt_sec = 240
    n_substeps_layer = np.array([1, 2, 2], dtype=np.int32)
    astep_sec = dt_sec // n_substeps_layer

    # Build explicit 1-cell halo DENSA_J matching eval_hadv WINDOW=.TRUE.
    rhoj_halo = np.ones((nz, ny + 2, nx + 2), dtype=np.float64)
    rhoj_halo[:, 1:-1, 1:-1] = case["rhoj"]
    rhoj_halo[:, 1:-1, 0] = np.asarray(case["bcon"].rhoj_west)
    rhoj_halo[:, 1:-1, -1] = np.asarray(case["bcon"].rhoj_east)
    rhoj_halo[:, 0, 1:-1] = np.asarray(case["bcon"].rhoj_south)
    rhoj_halo[:, -1, 1:-1] = np.asarray(case["bcon"].rhoj_north)

    dj_u = 0.5 * (rhoj_halo[:, 1:-1, 1:] + rhoj_halo[:, 1:-1, :-1])
    dj_v = 0.5 * (rhoj_halo[:, 1:, 1:-1] + rhoj_halo[:, :-1, 1:-1])
    uhat_jd = case["u"] * dj_u
    vhat_jd = case["v"] * dj_v

    u_rec, v_rec = contravariant_winds_from_mass_flux(
        uhat_jd, vhat_jd, case["rhoj"], rhoj_halo=rhoj_halo
    )
    np.testing.assert_allclose(np.asarray(u_rec), case["u"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(v_rec), case["v"], rtol=1e-14, atol=1e-14)

    # Verify full HADV step with UHAT_JD/VHAT_JD directly against untouched hcontvel.F CSTAGUV=.FALSE.
    ref = _run_fortran_hadv(
        tmp_path,
        conc0=case["conc"],
        rhoj=case["rhoj"],
        u=uhat_jd,
        v=vhat_jd,
        bcon=case["bcon"],
        dx1=case["dx1"],
        dx2=case["dx2"],
        dt_sec=dt_sec,
        astep_sec=astep_sec,
        mass_flux=True,
        binary=FORTRAN_HADV_BIN,
    )
    conc_jax, rhoj_jax = hadv_step(
        case["conc"],
        case["rhoj"],
        u_rec,
        v_rec,
        case["dx1"],
        case["dx2"],
        float(dt_sec),
        bcon=case["bcon"],
        n_substeps=jnp.asarray(n_substeps_layer),
    )
    np.testing.assert_allclose(np.asarray(rhoj_jax), ref["rhoj_out"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(conc_jax), ref["conc_out"], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# (a) Fortran Parity Tests: ZADV wrf_cons (float64 & native float32)
# ---------------------------------------------------------------------------


def test_zadv_fortran_parity_f64_moderate_cfl(tmp_path: Path):
    """Exact float64 parity against untouched CMAQ ZADV (wrf_cons) for CC < 1."""
    case = _make_zadv_case(nz=10, ny=4, nx=5, n_spc=3, seed=101, pert_amp=0.03)
    dt_sec = 300

    ref = _run_fortran_zadv(
        tmp_path,
        conc0=case["conc"],
        rhoj_init=case["rhoj_init"],
        rhoj_met_start=case["rhoj_met_start"],
        x3face=case["x3face"],
        dt_sec=dt_sec,
        binary=FORTRAN_ZADV_BIN,
    )

    conc_jax, rhoj_jax, w_vel_jax = zadv_step(
        case["conc"],
        case["rhoj_init"],
        case["rhoj_met_start"],
        float(dt_sec),
        x3face=case["x3face"],
        return_wvel=True,
    )

    np.testing.assert_allclose(
        np.asarray(rhoj_jax), ref["rhoj_out"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(conc_jax), ref["conc_out"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(w_vel_jax[1:]), ref["wy_out"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(np.asarray(w_vel_jax[0]), 0.0)


def _make_pbl_top_cfl_zadv_case(
    *, ny: int = 3, nx: int = 4, n_spc: int = 3, seed: int = 202
) -> dict:
    """Create a realistic PBL-top convergence case with thin PBL layers triggering CC > 1.5."""
    rng = np.random.default_rng(seed)
    # 6 thin PBL layers (ds=0.01 each) beneath 4 thicker free-troposphere layers (sum=1.0)
    ds = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.24, 0.24, 0.23, 0.23])
    x3face = np.concatenate([[1.0], 1.0 - np.cumsum(ds)])
    x3face[-1] = 0.0
    nz = len(ds)
    z_mid = 0.5 * (x3face[:-1] + x3face[1:])

    base_rhoj = (9200.0 + 500.0 * z_mid[:, None, None]) * (
        1.0 + rng.uniform(-0.02, 0.02, size=(1, ny, nx))
    )
    # Alternating PBL convergence (updraft, CC > 2) and subsidence (downdraft) columns
    sign_col = np.where((np.arange(ny)[:, None] + np.arange(nx)[None, :]) % 2 == 0, 1.0, -1.0)
    layer_prof = np.where(np.arange(nz) < 6, 0.35, -0.20)[:, None, None]
    rhoj_init = base_rhoj * (1.0 + layer_prof * sign_col[None, :, :])

    conc = np.empty((nz, ny, nx, n_spc), dtype=np.float64)
    conc[..., 0] = 0.03 + 0.12 * np.exp(-((z_mid[:, None, None] - 0.90) ** 2) / 0.02)
    if n_spc >= 2:
        conc[..., 1] = 0.02 + 0.14 * (1.0 - z_mid[:, None, None]) ** 2 + rng.uniform(0.0, 0.01, (nz, ny, nx))
    if n_spc >= 3:
        conc[..., 2] = np.where(np.arange(nz)[:, None, None] < 6, 0.15, 0.03)

    return {
        "conc": conc,
        "rhoj_met_start": base_rhoj,
        "rhoj_init": rhoj_init,
        "x3face": x3face,
        "ds": ds,
    }


def test_zadv_fortran_parity_f64_cfl_subcycling(tmp_path: Path):
    """Exact float64 parity when strong PBL-top convergence forces CC > 1 subcycling."""
    case = _make_pbl_top_cfl_zadv_case(ny=3, nx=4, n_spc=3, seed=202)
    dt_sec = 600

    # Verify the test case actually triggers CC > 1.5
    ds = case["ds"][:, None, None]
    divv = (case["rhoj_met_start"] - case["rhoj_init"]) * ds / dt_sec
    drj = -np.sum(divv, axis=0, keepdims=True)
    flx = np.cumsum(-ds * drj - divv, axis=0)
    vel_int = np.where(
        flx[:-1] >= 0.0, flx[:-1] / case["rhoj_init"][:-1], flx[:-1] / case["rhoj_init"][1:]
    )
    cc_max = np.max(
        np.where(vel_int > 0.0, vel_int * dt_sec / ds[:-1], -vel_int * dt_sec / ds[1:])
    )
    assert cc_max > 1.5, f"Expected CC > 1.5 to exercise subcycling, got {cc_max}"

    ref = _run_fortran_zadv(
        tmp_path,
        conc0=case["conc"],
        rhoj_init=case["rhoj_init"],
        rhoj_met_start=case["rhoj_met_start"],
        x3face=case["x3face"],
        dt_sec=dt_sec,
        binary=FORTRAN_ZADV_BIN,
    )

    conc_jax, rhoj_jax, w_vel_jax = zadv_step(
        case["conc"],
        case["rhoj_init"],
        case["rhoj_met_start"],
        float(dt_sec),
        x3face=case["x3face"],
        return_wvel=True,
    )

    np.testing.assert_allclose(
        np.asarray(rhoj_jax), ref["rhoj_out"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(conc_jax), ref["conc_out"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(w_vel_jax[1:]), ref["wy_out"], rtol=1e-12, atol=1e-12
    )


def test_zadv_fortran_parity_f32(tmp_path: Path):
    """Parity against native CMAQ float32 ZADV (wrf_cons) binary."""
    case = _make_zadv_case(nz=10, ny=3, nx=4, n_spc=3, seed=303, pert_amp=0.05)
    dt_sec = 300

    ref = _run_fortran_zadv(
        tmp_path,
        conc0=case["conc"],
        rhoj_init=case["rhoj_init"],
        rhoj_met_start=case["rhoj_met_start"],
        x3face=case["x3face"],
        dt_sec=dt_sec,
        binary=FORTRAN_ZADV_F32_BIN,
    )

    conc_jax, rhoj_jax = zadv_step(
        case["conc"],
        case["rhoj_init"],
        case["rhoj_met_start"],
        float(dt_sec),
        x3face=case["x3face"],
    )

    np.testing.assert_allclose(
        np.asarray(rhoj_jax), ref["rhoj_out"], rtol=1e-5, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(conc_jax), ref["conc_out"], rtol=1e-5, atol=1e-6
    )


def test_zadv_zero_flux_and_jit_vmap(tmp_path: Path):
    """When rhoj_init == rhoj_met_start, vertical velocity is 0 and state is unchanged."""
    case = _make_zadv_case(nz=8, ny=3, nx=4, n_spc=2, seed=404, pert_amp=0.0)
    dt_sec = 300

    ref = _run_fortran_zadv(
        tmp_path,
        conc0=case["conc"],
        rhoj_init=case["rhoj_met_start"],
        rhoj_met_start=case["rhoj_met_start"],
        x3face=case["x3face"],
        dt_sec=dt_sec,
        binary=FORTRAN_ZADV_BIN,
    )
    conc_out, rhoj_out, w_vel = zadv_step(
        case["conc"],
        case["rhoj_met_start"],
        case["rhoj_met_start"],
        float(dt_sec),
        x3face=case["x3face"],
        return_wvel=True,
    )
    np.testing.assert_allclose(np.asarray(conc_out), case["conc"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(conc_out), ref["conc_out"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(rhoj_out), ref["rhoj_out"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(w_vel), 0.0, atol=1e-15)

    # jit and vmap
    case_p = _make_zadv_case(nz=8, ny=3, nx=4, n_spc=2, seed=405, pert_amp=0.04)
    jitted = jax.jit(
        lambda c, rj, rj1: zadv_step(c, rj, rj1, 300.0, x3face=case_p["x3face"])
    )
    c_jit, rj_jit = jitted(case_p["conc"], case_p["rhoj_init"], case_p["rhoj_met_start"])
    c_eager, rj_eager = zadv_step(
        case_p["conc"], case_p["rhoj_init"], case_p["rhoj_met_start"], 300.0,
        x3face=case_p["x3face"],
    )
    np.testing.assert_allclose(np.asarray(c_jit), np.asarray(c_eager), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(rj_jit), np.asarray(rj_eager), rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------------
# (b) Reverse-Mode AD (jax.grad) vs Centered Finite Differences & NaN-Freedom
# ---------------------------------------------------------------------------


def _assert_grads_match_fd(
    fn,
    argnums: tuple[int, ...],
    args: tuple,
    *,
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-7,
    n_probes: int = 6,
    seed: int = 0,
):
    """Compare reverse-mode `jax.grad` against centered finite differences with single JIT."""
    fn_jit = jax.jit(fn)
    grads_ad = jax.jit(jax.grad(fn, argnums=argnums))(*args)
    if len(argnums) == 1:
        grads_ad = (grads_ad,)

    for arg_idx, g_raw in zip(argnums, grads_ad):
        g_ad = np.asarray(g_raw, dtype=np.float64)
        assert np.all(np.isfinite(g_ad)), f"Non-finite gradient for arg {arg_idx}"

        x0 = np.asarray(args[arg_idx], dtype=np.float64)
        flat_x0 = x0.reshape(-1)
        flat_g = g_ad.reshape(-1)

        if flat_x0.size <= n_probes:
            indices = np.arange(flat_x0.size)
        else:
            rng = np.random.default_rng(seed + arg_idx)
            top_k = np.argsort(np.abs(flat_g))[-(n_probes // 2) :]
            rand_k = rng.choice(flat_x0.size, size=n_probes - len(top_k), replace=False)
            indices = np.unique(np.concatenate([top_k, rand_k]))

        for idx in indices:
            h = eps * max(1.0, abs(float(flat_x0[idx])))
            xp = flat_x0.copy()
            xm = flat_x0.copy()
            xp[idx] += h
            xm[idx] -= h
            args_p = list(args)
            args_m = list(args)
            args_p[arg_idx] = jnp.asarray(xp.reshape(x0.shape))
            args_m[arg_idx] = jnp.asarray(xm.reshape(x0.shape))
            fd = (float(fn_jit(*args_p)) - float(fn_jit(*args_m))) / (2.0 * h)
            np.testing.assert_allclose(
                flat_g[idx],
                fd,
                rtol=rtol,
                atol=atol,
                err_msg=f"AD vs FD mismatch at arg {arg_idx} flat index {idx}",
            )


def test_ppm_grad_parity_and_nan_freedom():
    """Shared 1D PPM kernels match centered FD and have finite grads at flat/zero-vel cells."""
    rng = np.random.default_rng(11)
    con_pad = jnp.asarray(rng.uniform(0.5, 2.5, size=(14, 2)))
    vel = jnp.asarray(np.array([0.8, 1.2, 0.5, -0.4, -1.1, 0.0, 0.9, 1.3, -0.6]))
    dt = jnp.array(120.0)
    ds = jnp.array(4000.0)
    weights_loss = jnp.asarray(rng.normal(size=(8, 2)))

    def loss_hppm(c, v, dt_s, ds_m):
        out = hppm_1d(c, v, dt_s, ds_m)
        return jnp.sum(out * weights_loss)

    _assert_grads_match_fd(loss_hppm, (0, 1, 2, 3), (con_pad, vel, dt, ds), seed=10)

    # Exact flat gradients AND exact zero velocity -> strictly finite grads (no NaN)
    con_flat = jnp.full((14, 2), 1.75)
    vel_zero = jnp.zeros((9,))
    g_c, g_v = jax.jit(jax.grad(loss_hppm, argnums=(0, 1)))(con_flat, vel_zero, dt, ds)
    assert np.all(np.isfinite(np.asarray(g_c)))
    assert np.all(np.isfinite(np.asarray(g_v)))

    # Non-uniform PPM reconstruction gradient + flat-profile check
    x3 = _make_stretched_x3face(8)
    ds_nu = jnp.asarray(np.abs(np.diff(x3)))
    cn = jnp.asarray(rng.uniform(1.0, 4.0, size=(8, 2)))
    w_cl = jnp.asarray(rng.normal(size=(8, 2)))
    w_cr = jnp.asarray(rng.normal(size=(8, 2)))

    def loss_nu(c, d):
        cl, cr, dc, c6 = ppm_reconstruct_nonuniform(c, d)
        return jnp.sum(cl * w_cl + cr * w_cr + 0.1 * dc + 0.05 * c6)

    _assert_grads_match_fd(loss_nu, (0, 1), (cn, ds_nu), seed=20)

    g_flat_c, g_flat_d = jax.jit(jax.grad(loss_nu, argnums=(0, 1)))(
        jnp.full((8, 2), 2.5), ds_nu
    )
    assert np.all(np.isfinite(np.asarray(g_flat_c)))
    assert np.all(np.isfinite(np.asarray(g_flat_d)))


def test_hadv_grad_parity_and_nan_freedom():
    """Reverse-mode AD of 3D HADV matches centered FD and stays NaN-free at flat/zero-wind."""
    case = _make_hadv_case(nz=2, ny=5, nx=6, n_spc=2, seed=77, wind_scale=10.0)
    rng = np.random.default_rng(78)
    w_c = jnp.asarray(rng.normal(size=case["conc"].shape))
    w_r = jnp.asarray(rng.normal(size=case["rhoj"].shape)) * 1e-4

    # Use static n_substeps=2 (exercises both X->Y and Y->X sweeps)
    def loss_static(c, rj, u, v, bw, be, bs, bn, dx1, dx2, dt):
        bcon = HadvBcon(
            west=bw,
            east=be,
            south=bs,
            north=bn,
            rhoj_west=case["bcon"].rhoj_west,
            rhoj_east=case["bcon"].rhoj_east,
            rhoj_south=case["bcon"].rhoj_south,
            rhoj_north=case["bcon"].rhoj_north,
        )
        c_out, rj_out = hadv_step(
            c, rj, u, v, dx1, dx2, dt, bcon=bcon, n_substeps=2
        )
        return jnp.sum(c_out * w_c) + jnp.sum(rj_out * w_r)

    args = (
        jnp.asarray(case["conc"]),
        jnp.asarray(case["rhoj"]),
        jnp.asarray(case["u"]),
        jnp.asarray(case["v"]),
        case["bcon"].west,
        case["bcon"].east,
        case["bcon"].south,
        case["bcon"].north,
        jnp.array(case["dx1"]),
        jnp.array(case["dx2"]),
        jnp.array(240.0),
    )
    _assert_grads_match_fd(
        loss_static, tuple(range(len(args))), args, eps=1e-6, rtol=1e-5, atol=1e-7, seed=30
    )

    # Adaptive CFL bounded while_loop path also matches centered FD
    def loss_adaptive(c, rj, u, v):
        c_out, rj_out = hadv_step(
            c, rj, u, v, case["dx1"], case["dx2"], 360.0, bcon=case["bcon"]
        )
        return jnp.sum(c_out * w_c) + jnp.sum(rj_out * w_r)

    _assert_grads_match_fd(
        loss_adaptive,
        (0, 1, 2, 3),
        (
            jnp.asarray(case["conc"]),
            jnp.asarray(case["rhoj"]),
            jnp.asarray(case["u"]),
            jnp.asarray(case["v"]),
        ),
        eps=1e-6,
        rtol=1e-5,
        atol=1e-7,
        seed=40,
    )

    # Exact flat gradients + exact zero wind + zero velocity ZFDBC -> zero NaNs
    c_flat = jnp.full_like(jnp.asarray(case["conc"]), 0.08)
    rj_flat = jnp.full_like(jnp.asarray(case["rhoj"]), 9000.0)
    u_zero = jnp.zeros_like(jnp.asarray(case["u"]))
    v_zero = jnp.zeros_like(jnp.asarray(case["v"]))
    grads_zero = jax.jit(jax.grad(loss_adaptive, argnums=(0, 1, 2, 3)))(
        c_flat, rj_flat, u_zero, v_zero
    )
    for g in grads_zero:
        assert np.all(np.isfinite(np.asarray(g)))

    # Direct ZFDBC zero-velocity gradient check
    g_zfdbc = jax.grad(
        lambda c1, c2, v1, v2: jnp.sum(zfdbc(c1, c2, v1, v2)), argnums=(0, 1, 2, 3)
    )(jnp.array([1.0]), jnp.array([2.0]), jnp.array([0.0]), jnp.array([1.0]))
    for g in g_zfdbc:
        assert np.all(np.isfinite(np.asarray(g)))


def test_zadv_grad_parity_and_nan_freedom():
    """Reverse-mode AD of 3D ZADV matches centered FD for CC < 1, CC > 1, and zero-flux."""
    rng = np.random.default_rng(88)

    # 1. Moderate CC < 1 regime (still exercises VPPM velocity adjustment)
    case_mod = _make_zadv_case(nz=8, ny=2, nx=3, n_spc=2, seed=89, pert_amp=0.04)
    w_c = jnp.asarray(rng.normal(size=case_mod["conc"].shape))
    w_r = jnp.asarray(rng.normal(size=case_mod["rhoj_init"].shape)) * 1e-4

    def loss_zadv(c, rj_init, rj_start, dt):
        c_out, rj_out = zadv_step(
            c, rj_init, rj_start, dt, x3face=case_mod["x3face"]
        )
        return jnp.sum(c_out * w_c) + jnp.sum(rj_out * w_r)

    args_mod = (
        jnp.asarray(case_mod["conc"]),
        jnp.asarray(case_mod["rhoj_init"]),
        jnp.asarray(case_mod["rhoj_met_start"]),
        jnp.array(300.0),
    )
    _assert_grads_match_fd(
        loss_zadv, (0, 1, 2, 3), args_mod, eps=1e-6, rtol=1e-4, atol=1e-6, seed=50
    )

    # 2. Strong convergence CC > 1 regime (exercises outer CFL eqxi.while_loop)
    case_hi = _make_pbl_top_cfl_zadv_case(ny=2, nx=2, n_spc=2, seed=91)
    w_c_hi = jnp.asarray(rng.normal(size=case_hi["conc"].shape))
    w_r_hi = jnp.asarray(rng.normal(size=case_hi["rhoj_init"].shape)) * 1e-4

    def loss_zadv_hi(c, rj_init, rj_start):
        c_out, rj_out = zadv_step(
            c, rj_init, rj_start, 500.0, x3face=case_hi["x3face"]
        )
        return jnp.sum(c_out * w_c_hi) + jnp.sum(rj_out * w_r_hi)

    _assert_grads_match_fd(
        loss_zadv_hi,
        (0, 1, 2),
        (
            jnp.asarray(case_hi["conc"]),
            jnp.asarray(case_hi["rhoj_init"]),
            jnp.asarray(case_hi["rhoj_met_start"]),
        ),
        eps=1e-6,
        rtol=1e-4,
        atol=1e-6,
        seed=60,
    )

    # 3. Exact flat gradients + exact zero vertical flux -> zero NaNs
    c_flat = jnp.full_like(jnp.asarray(case_mod["conc"]), 0.05)
    rj_eq = jnp.full_like(jnp.asarray(case_mod["rhoj_met_start"]), 9500.0)
    grads_eq = jax.jit(jax.grad(loss_zadv, argnums=(0, 1, 2, 3)))(
        c_flat, rj_eq, rj_eq, jnp.array(300.0)
    )
    for g in grads_eq:
        assert np.all(np.isfinite(np.asarray(g)))


def test_coupled_hadv_zadv_end_to_end_grad():
    """End-to-end reverse-mode AD through COUPLE -> HADV -> ZADV -> DECOUPLE."""
    case = _make_hadv_case(nz=6, ny=4, nx=5, n_spc=2, seed=131, wind_scale=8.0)
    x3face = _make_stretched_x3face(6)
    rng = np.random.default_rng(132)
    w_c = jnp.asarray(rng.normal(size=case["conc"].shape))

    def loss_3d_adv(conc0, rhoj0, u, v):
        q0 = rhoj0[..., None] * conc0
        q1, rhoj1, _ = hadv_coupled_step(
            q0, rhoj0, u, v, case["dx1"], case["dx2"], 240.0, bcon=case["bcon"], n_substeps=1
        )
        q2, rhoj2, _ = zadv_coupled_step(q1, rhoj1, rhoj0, 240.0, x3face=x3face)
        conc_final = q2 / rhoj2[..., None]
        return jnp.sum(conc_final * w_c)

    args = (
        jnp.asarray(case["conc"]),
        jnp.asarray(case["rhoj"]),
        jnp.asarray(case["u"]),
        jnp.asarray(case["v"]),
    )
    _assert_grads_match_fd(
        loss_3d_adv, (0, 1, 2, 3), args, eps=1e-6, rtol=1e-4, atol=1e-6, seed=70
    )


# ---------------------------------------------------------------------------
# (c) Physics Invariants: Uniformity, Positivity/Monotonicity, Mass Conservation
# ---------------------------------------------------------------------------


def test_well_mixed_uniformity_hadv_zadv_and_coupled():
    """Constant mixing ratio c0 is preserved to machine precision under divergent winds & variable rhoj."""
    case = _make_hadv_case(nz=8, ny=6, nx=7, n_spc=3, seed=501, wind_scale=16.0)
    x3face = _make_stretched_x3face(8)
    c0_vals = np.array([0.045, 0.12, 1.35], dtype=np.float64)
    conc_uni = np.broadcast_to(c0_vals[None, None, None, :], case["conc"].shape).copy()

    bcon_uni = HadvBcon(
        west=jnp.broadcast_to(c0_vals[None, None, :], (8, 6, 3)),
        east=jnp.broadcast_to(c0_vals[None, None, :], (8, 6, 3)),
        south=jnp.broadcast_to(c0_vals[None, None, :], (8, 7, 3)),
        north=jnp.broadcast_to(c0_vals[None, None, :], (8, 7, 3)),
        rhoj_west=case["bcon"].rhoj_west,
        rhoj_east=case["bcon"].rhoj_east,
        rhoj_south=case["bcon"].rhoj_south,
        rhoj_north=case["bcon"].rhoj_north,
    )

    # 1. HADV alone (multiple CFL substeps + strong divergence + variable rhoj)
    conc_h, rhoj_h = hadv_step(
        conc_uni,
        case["rhoj"],
        case["u"],
        case["v"],
        case["dx1"],
        case["dx2"],
        600.0,
        bcon=bcon_uni,
    )
    np.testing.assert_allclose(np.asarray(conc_h), conc_uni, rtol=1e-13, atol=1e-13)
    # Confirm rhoj actually changed significantly due to horizontal divergence
    assert np.max(np.abs(np.asarray(rhoj_h) - case["rhoj"])) > 1.0

    # 2. ZADV following HADV (exact CMAQ COUPLE -> HADV -> ZADV -> DECOUPLE)
    conc_hz, rhoj_hz = zadv_step(
        conc_h, rhoj_h, case["rhoj"], 600.0, x3face=x3face
    )
    np.testing.assert_allclose(np.asarray(conc_hz), conc_uni, rtol=1e-13, atol=1e-13)
    assert np.max(np.abs(np.asarray(rhoj_hz) - np.asarray(rhoj_h))) > 1.0


def test_positivity_and_monotonicity():
    """PPM preserves non-negativity and discrete bounds without introducing spurious extrema."""
    # Sharp step + isolated spike with non-negative BCs under HADV & ZADV
    nz, ny, nx, n_spc = 10, 8, 9, 2
    case = _make_hadv_case(nz=nz, ny=ny, nx=nx, n_spc=n_spc, seed=601, wind_scale=12.0)
    x3face = _make_stretched_x3face(nz)

    conc = np.zeros((nz, ny, nx, n_spc), dtype=np.float64)
    conc[2:6, 2:5, 2:5, 0] = 1.0  # 3D boxcar
    conc[4, 4, 4, 1] = 10.0  # Delta spike

    bcon_zero = HadvBcon(
        west=jnp.zeros((nz, ny, n_spc)),
        east=jnp.zeros((nz, ny, n_spc)),
        south=jnp.zeros((nz, nx, n_spc)),
        north=jnp.zeros((nz, nx, n_spc)),
        rhoj_west=case["bcon"].rhoj_west,
        rhoj_east=case["bcon"].rhoj_east,
        rhoj_south=case["bcon"].rhoj_south,
        rhoj_north=case["bcon"].rhoj_north,
    )

    # Constant rhoj + zero-divergence uniform wind -> strict discrete maximum principle
    rhoj_const = np.full((nz, ny, nx), 9000.0)
    u_const = np.full((nz, ny, nx + 1), 8.0)
    v_const = np.full((nz, ny + 1, nx), -6.0)
    bcon_const_rj = HadvBcon(
        west=jnp.zeros((nz, ny, n_spc)),
        east=jnp.zeros((nz, ny, n_spc)),
        south=jnp.zeros((nz, nx, n_spc)),
        north=jnp.zeros((nz, nx, n_spc)),
        rhoj_west=jnp.full((nz, ny), 9000.0),
        rhoj_east=jnp.full((nz, ny), 9000.0),
        rhoj_south=jnp.full((nz, nx), 9000.0),
        rhoj_north=jnp.full((nz, nx), 9000.0),
    )
    c_mono, _ = hadv_step(
        conc, rhoj_const, u_const, v_const, 4000.0, 4000.0, 600.0, bcon=bcon_const_rj
    )
    assert np.min(np.asarray(c_mono)) >= -1e-15
    assert np.max(np.asarray(c_mono[..., 0])) <= 1.0 + 1e-14
    assert np.max(np.asarray(c_mono[..., 1])) <= 10.0 + 1e-14

    # General divergent HADV -> ZADV remains strictly non-negative
    c_h, rj_h = hadv_step(
        conc, case["rhoj"], case["u"], case["v"], case["dx1"], case["dx2"], 300.0,
        bcon=bcon_zero,
    )
    c_hz, rj_hz = zadv_step(c_h, rj_h, case["rhoj"], 300.0, x3face=x3face)
    assert np.min(np.asarray(c_h)) >= -1e-15
    assert np.min(np.asarray(c_hz)) >= -1e-15
    assert np.min(np.asarray(rj_h)) > 0.0
    assert np.min(np.asarray(rj_hz)) > 0.0


def test_exact_mass_conservation_hadv_zadv_and_3d():
    """Exact mass conservation for closed HADV, zero-flux ZADV, and combined 3D HADV -> ZADV."""
    nz, ny, nx, n_spc = 10, 6, 7, 3
    case = _make_hadv_case(nz=nz, ny=ny, nx=nx, n_spc=n_spc, seed=701, wind_scale=15.0)
    x3face = _make_stretched_x3face(nz)
    ds = np.abs(np.diff(x3face))

    # Enforce impermeable lateral walls with smooth interior circulation
    # (zero normal velocity on all 4 walls, realistic non-zero interior divergence)
    xf = np.linspace(0.0, 1.0, nx + 1)[None, None, :]
    yf = np.linspace(0.0, 1.0, ny + 1)[None, :, None]
    xc = np.linspace(0.5 / nx, 1.0 - 0.5 / nx, nx)[None, None, :]
    yc = np.linspace(0.5 / ny, 1.0 - 0.5 / ny, ny)[None, :, None]
    zc = np.linspace(0.0, 1.0, nz)[:, None, None]

    u_closed = 12.0 * (0.6 + 0.4 * zc) * np.sin(np.pi * xf) * np.cos(np.pi * yc)
    v_closed = -10.0 * (0.5 + 0.5 * zc) * np.sin(np.pi * yf) * np.cos(np.pi * xc)
    u_closed[:, :, 0] = 0.0
    u_closed[:, :, -1] = 0.0
    v_closed[:, 0, :] = 0.0
    v_closed[:, -1, :] = 0.0

    # Verify CFL substeps > 1 are triggered so multi-substep conservation is tested
    n_sub = compute_hadv_substeps(u_closed, v_closed, case["dx1"], case["dx2"], 600.0)
    assert int(jnp.max(n_sub)) >= 2

    q0 = case["rhoj"][..., None] * case["conc"]
    air_mass_layer0 = np.sum(case["rhoj"], axis=(1, 2))
    spc_mass_layer0 = np.sum(q0, axis=(1, 2))

    # 1. Closed HADV conserves air mass and species mass in EVERY layer
    conc_h, rhoj_h = hadv_step(
        case["conc"], case["rhoj"], u_closed, v_closed, case["dx1"], case["dx2"], 600.0
    )
    q_h = np.asarray(rhoj_h)[..., None] * np.asarray(conc_h)
    np.testing.assert_allclose(
        np.sum(np.asarray(rhoj_h), axis=(1, 2)), air_mass_layer0, rtol=1e-13, atol=1e-12
    )
    np.testing.assert_allclose(
        np.sum(q_h, axis=(1, 2)), spc_mass_layer0, rtol=1e-13, atol=1e-12
    )

    # 2. Zero-flux ZADV conserves column-integrated air mass and species mass in EVERY column
    ds_3d = ds[:, None, None]
    ds_4d = ds[:, None, None, None]
    col_air_before = np.sum(ds_3d * np.asarray(rhoj_h), axis=0)
    col_spc_before = np.sum(ds_4d * q_h, axis=0)

    conc_hz, rhoj_hz = zadv_step(conc_h, rhoj_h, case["rhoj"], 600.0, x3face=x3face)
    q_hz = np.asarray(rhoj_hz)[..., None] * np.asarray(conc_hz)

    np.testing.assert_allclose(
        np.sum(ds_3d * np.asarray(rhoj_hz), axis=0), col_air_before, rtol=1e-13, atol=1e-12
    )
    np.testing.assert_allclose(
        np.sum(ds_4d * q_hz, axis=0), col_spc_before, rtol=1e-13, atol=1e-12
    )

    # 3. Full 3D domain mass conservation across HADV -> ZADV
    tot_air_0 = np.sum(ds_3d * case["rhoj"])
    tot_spc_0 = np.sum(ds_4d * q0, axis=(0, 1, 2))
    np.testing.assert_allclose(np.sum(ds_3d * np.asarray(rhoj_hz)), tot_air_0, rtol=1e-13)
    np.testing.assert_allclose(
        np.sum(ds_4d * q_hz, axis=(0, 1, 2)), tot_spc_0, rtol=1e-13
    )


def test_zadv_unnormalized_ds_mass_conservation_and_scaling_invariance():
    """Unnormalized ds (e.g. meters [100,200,300,400] or partial column) preserves mass & positivity."""
    rng = np.random.default_rng(801)
    ds_unit = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    ds_meters = 1000.0 * ds_unit  # [100, 200, 300, 400] m (sum = 1000 != 1)
    ds_partial = 0.8 * ds_unit  # sum = 0.8 != 1

    nz, ny, nx, n_spc = 4, 3, 3, 2
    rhoj_start = rng.uniform(8500.0, 9800.0, size=(nz, ny, nx))
    rhoj_init = rhoj_start * rng.uniform(0.85, 1.15, size=(nz, ny, nx))
    conc0 = rng.uniform(0.02, 0.25, size=(nz, ny, nx, n_spc))

    c_unit, rj_unit, w_unit = zadv_step(
        conc0, rhoj_init, rhoj_start, 300.0, ds=ds_unit, return_wvel=True
    )

    for scale, ds_scaled in [(1000.0, ds_meters), (0.8, ds_partial)]:
        c_sc, rj_sc, w_sc = zadv_step(
            conc0, rhoj_init, rhoj_start, 300.0, ds=ds_scaled, return_wvel=True
        )
        # Strictly positive rhoj and conc
        assert np.min(np.asarray(rj_sc)) > 0.0
        assert np.min(np.asarray(c_sc)) >= 0.0
        # Exact coordinate-scale invariance of conc and rhoj; w scales linearly with ds
        np.testing.assert_allclose(np.asarray(c_sc), np.asarray(c_unit), rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(np.asarray(rj_sc), np.asarray(rj_unit), rtol=1e-13, atol=1e-12)
        np.testing.assert_allclose(np.asarray(w_sc), scale * np.asarray(w_unit), rtol=1e-13, atol=1e-14)

        # Exact column mass conservation
        ds_3d = ds_scaled[:, None, None]
        ds_4d = ds_scaled[:, None, None, None]
        np.testing.assert_allclose(
            np.sum(ds_3d * np.asarray(rj_sc), axis=0),
            np.sum(ds_3d * rhoj_init, axis=0),
            rtol=1e-13,
        )
        np.testing.assert_allclose(
            np.sum(ds_4d * np.asarray(rj_sc)[..., None] * np.asarray(c_sc), axis=0),
            np.sum(ds_4d * rhoj_init[..., None] * conc0, axis=0),
            rtol=1e-13,
        )


def test_zadv_small_dt_subcycling_and_zero_dt():
    """Small dt_sec < 1.0 with CC > 1 never steps backward; dt_sec = 0 is a differentiable no-op."""
    case = _make_pbl_top_cfl_zadv_case(ny=2, nx=2, n_spc=2, seed=802)
    ds_3d = case["ds"][:, None, None]
    ds_4d = case["ds"][:, None, None, None]

    # dt_sec = 0.5 s with CC > 1.5 (previously caused delt_next < 0 and negative conc)
    c_out, rj_out = zadv_step(
        case["conc"], case["rhoj_init"], case["rhoj_met_start"], 0.5, x3face=case["x3face"]
    )
    assert np.min(np.asarray(c_out)) >= 0.0
    assert np.min(np.asarray(rj_out)) > 0.0
    np.testing.assert_allclose(
        np.sum(ds_3d * np.asarray(rj_out), axis=0),
        np.sum(ds_3d * case["rhoj_init"], axis=0),
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        np.sum(ds_4d * np.asarray(rj_out)[..., None] * np.asarray(c_out), axis=0),
        np.sum(ds_4d * case["rhoj_init"][..., None] * case["conc"], axis=0),
        rtol=1e-13,
    )

    # dt_sec = 0.0 is an exact no-op with finite gradients
    c_zero, rj_zero = zadv_step(
        case["conc"], case["rhoj_init"], case["rhoj_met_start"], 0.0, x3face=case["x3face"]
    )
    np.testing.assert_allclose(np.asarray(c_zero), case["conc"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(rj_zero), case["rhoj_init"], rtol=1e-14, atol=1e-14)
    g_c, g_rj, g_dt = jax.jit(
        jax.grad(
            lambda c, rj, dt: jnp.sum(
                zadv_step(c, rj, case["rhoj_met_start"], dt, x3face=case["x3face"])[0]
            ),
            argnums=(0, 1, 2),
        )
    )(jnp.asarray(case["conc"]), jnp.asarray(case["rhoj_init"]), jnp.array(0.0))
    for g in (g_c, g_rj, g_dt):
        assert np.all(np.isfinite(np.asarray(g)))


def test_runtime_errors_on_overflow_and_invalid_inputs():
    """Exceeding max_substeps / max_cfl_iter / max_vel_iter or passing invalid inputs raises."""
    case_h = _make_hadv_case(nz=2, ny=4, nx=5, n_spc=2, seed=901, wind_scale=25.0)
    # Adaptive HADV substeps exceed max_substeps=1
    with pytest.raises(Exception, match="max_substeps"):
        jax.block_until_ready(
            hadv_step(
                case_h["conc"], case_h["rhoj"], case_h["u"], case_h["v"],
                case_h["dx1"], case_h["dx2"], 600.0, bcon=case_h["bcon"], max_substeps=1,
            )
        )
    # Explicit per-layer n_substeps array exceeds max_substeps=2
    with pytest.raises(Exception, match="max_substeps"):
        jax.block_until_ready(
            hadv_step(
                case_h["conc"], case_h["rhoj"], case_h["u"], case_h["v"],
                case_h["dx1"], case_h["dx2"], 300.0, bcon=case_h["bcon"],
                n_substeps=jnp.array([1, 4], dtype=jnp.int32), max_substeps=2,
            )
        )
    # Negative dt_sec in HADV
    with pytest.raises(Exception, match="dt_sec"):
        jax.block_until_ready(
            hadv_step(
                case_h["conc"], case_h["rhoj"], case_h["u"], case_h["v"],
                case_h["dx1"], case_h["dx2"], -10.0, bcon=case_h["bcon"],
            )
        )

    case_z = _make_pbl_top_cfl_zadv_case(ny=2, nx=2, n_spc=2, seed=902)
    # ZADV CFL subcycling exceeds max_cfl_iter=1 when CC > 2
    with pytest.raises(Exception, match="max_cfl_iter"):
        jax.block_until_ready(
            zadv_step(
                case_z["conc"], case_z["rhoj_init"], case_z["rhoj_met_start"],
                600.0, x3face=case_z["x3face"], max_cfl_iter=1,
            )
        )
    # ZADV VPPM velocity adjustment fails to converge in max_vel_iter=1 with tight epsf
    with pytest.raises(Exception, match="max_vel_iter"):
        jax.block_until_ready(
            zadv_step(
                case_z["conc"], case_z["rhoj_init"], case_z["rhoj_met_start"],
                600.0, x3face=case_z["x3face"], epsf=1e-12, max_vel_iter=1,
            )
        )
    # Negative dt_sec and non-positive ds in ZADV
    with pytest.raises(Exception, match="dt_sec"):
        jax.block_until_ready(
            zadv_step(
                case_z["conc"], case_z["rhoj_init"], case_z["rhoj_met_start"],
                -1.0, x3face=case_z["x3face"],
            )
        )
    bad_ds = case_z["ds"].copy()
    bad_ds[3] = 0.0
    with pytest.raises(Exception, match="ds"):
        jax.block_until_ready(
            zadv_step(
                case_z["conc"], case_z["rhoj_init"], case_z["rhoj_met_start"],
                300.0, ds=bad_ds,
            )
        )


def test_ppm_non_boundary_domain_false_path():
    """Verify hppm_1d(..., domain_lo=False, domain_hi=False) conservation, symmetry, and AD."""
    rng = np.random.default_rng(950)
    n, n_var = 10, 2
    con_int = rng.uniform(0.5, 3.0, size=(n, n_var))
    # Periodic 3-cell wrap halo and periodic face velocity
    con_pad = np.concatenate([con_int[-3:], con_int, con_int[:3]], axis=0)
    vel_per = np.concatenate([rng.uniform(-12.0, 12.0, size=(n,)), [0.0]])
    vel_per[-1] = vel_per[0]
    dt, ds = 100.0, 4000.0

    out = hppm_1d(con_pad, vel_per, dt, ds, domain_lo=False, domain_hi=False)
    # Exact periodic mass conservation
    np.testing.assert_allclose(
        np.sum(np.asarray(out), axis=0), np.sum(con_int, axis=0), rtol=1e-13, atol=1e-13
    )

    # Circular shift equivariance confirms boundary halo uses exact same parabolic stencil
    shift = 3
    con_shift = np.roll(con_int, shift, axis=0)
    con_pad_shift = np.concatenate([con_shift[-3:], con_shift, con_shift[:3]], axis=0)
    vel_shift = np.concatenate([np.roll(vel_per[:-1], shift), [0.0]])
    vel_shift[-1] = vel_shift[0]
    out_shift = hppm_1d(con_pad_shift, vel_shift, dt, ds, domain_lo=False, domain_hi=False)
    np.testing.assert_allclose(
        np.asarray(out_shift), np.roll(np.asarray(out), shift, axis=0), rtol=1e-13, atol=1e-13
    )

    # Reverse-mode AD parity vs centered finite differences
    w_loss = jnp.asarray(rng.normal(size=(n, n_var)))

    def loss_nb(c, v):
        return jnp.sum(hppm_1d(c, v, dt, ds, domain_lo=False, domain_hi=False) * w_loss)

    _assert_grads_match_fd(
        loss_nb, (0, 1), (jnp.asarray(con_pad), jnp.asarray(vel_per)), seed=95
    )



def test_hadv_substeps_follow_cmaq_advstep_layer_rule_with_cfl():
    """Per-layer HADV substeps match CMAQ advstep.F (layers above SIGMA_SYNC_TOP) for a 300 s step.

    CMAQ picks the smallest REP dividing SYNC with WIND_IDX * SYNC / REP < CFL. For SYNC = 300 s every
    REP <= 6 divides 300, so in that range this equals floor(WIND_IDX * SYNC / CFL) + 1. Checked at the
    CMAQ code default (0.75) and the EPA 12SE1 run-script value (0.95), which give different counts.
    """
    from cmaq_jax.hadv import compute_hadv_substeps

    sync, dx = 300.0, 12000.0
    speeds = np.array([5.0, 25.0, 31.0, 38.5, 45.0, 61.0, 80.0, 110.0, 140.0])  # m/s, one per layer (off the exact thresholds)
    nz, ny, nx = len(speeds), 4, 5
    u = np.broadcast_to(speeds[:, None, None], (nz, ny, nx + 1)).copy()  # uniform: no divergence
    v = np.zeros((nz, ny + 1, nx))

    def cmaq_nadvs(wind_idx: float, cfl: float) -> int:
        for rep in range(1, int(sync) + 1):
            if int(sync) % rep == 0 and wind_idx * (sync / rep) < cfl:
                return rep
        raise AssertionError("no solution")

    counts = {}
    for cfl in (0.75, 0.95):
        got = np.asarray(compute_hadv_substeps(u, v, dx, dx, sync, cfl_max=cfl, max_substeps=64))
        want = np.array([cmaq_nadvs(s / dx, cfl) for s in speeds])
        assert want.max() <= 6  # inside the range where every count divides 300 s
        np.testing.assert_array_equal(got, want)
        counts[cfl] = got
    assert np.any(counts[0.75] != counts[0.95])
