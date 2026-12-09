"""Verification suite for the 3D gas-phase CMAQ driver (`src/cmaq_jax/driver_3d.py`).

Checks:
  1. Operator-splitting equivalence for both `splitting="strang"` (symmetric
     around chemistry) and `splitting="sequential"` (CMAQ `sciproc.F` Lie
     splitting), exact `dt_sec -> dt_min` unit conversion, and exact 1D
     reduction on a `1 x 1` horizontal grid to `vdiff_step` + `vmap(chem_step)`.
  2. Well-mixed inert tracer uniformity under active 3D overturning winds
     (`HADV` + non-zero `ZADV`) + `HDIFF` + convective `VDIFF` + `CHEM`
     (`sparse_pattern=model.sparse_lu`).
  3. 3D mass conservation under closed boundaries (`u_bdy = v_bdy = 0`,
     `hdiff_bc="zero_flux"`, `zadv_zero_top_flux=True`, `vd = 0`, `emis = 0`)
     with active 3D overturning circulation, `HDIFF`, convective `VDIFF`, and
     `CHEM`.
  4. End-to-end 3D reverse-mode AD (`jax.grad`) of downwind surface O3 w.r.t.
     upwind surface NOx emissions through checkpointed `jax.lax.scan` vs.
     centered finite differences (both `"strang"` and `"sequential"`).
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.box import CB6r5Model, chem_step
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    State3D,
    _compute_hdiff_coeffs_from_winds,
    chem_3d_step,
    run_3d_trajectory,
    step_3d,
    vdiff_3d_step,
)
from cmaq_jax.hadv import HadvBcon, hadv_coupled_step
from cmaq_jax.hdiff import hdiff_coupled_step
from cmaq_jax.photolysis import diurnal_photolysis, midday_photolysis_rates
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.state import ColumnMet, ColumnState
from cmaq_jax.vdiff import vdiff_step
from cmaq_jax.zadv import zadv_coupled_step


@pytest.fixture(scope="module")
def model() -> CB6r5Model:
    return CB6r5Model.from_def()


@pytest.fixture(scope="module")
def midday_rj(model: CB6r5Model) -> jax.Array:
    return jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)


def _make_vertical_grid(
    nz: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build stretched vertical heights and matching CMAQ sigma interfaces.

    Returns:
        `(zf, zh, dzh, x3face)` where `zf`, `zh`, `dzh` have shape `(nz,)` `[m]`
        and `x3face` has shape `(nz + 1,)` `[dimensionless]` decreasing from
        `1.0` at ground to `0.0` at `H_top = zf[-1]`, so `ds = dzh / H_top`.
    """
    dzh = np.geomspace(80.0, 500.0, nz).astype(np.float64)
    zf = np.cumsum(dzh)
    zf_bot = np.concatenate([[0.0], zf[:-1]])
    zh = 0.5 * (zf_bot + zf)
    x3face = 1.0 - np.concatenate([[0.0], zf]) / zf[-1]
    return zf, zh, dzh, x3face


def _make_closed_overturning_winds(
    nz: int,
    ny: int,
    nx: int,
    dzh: np.ndarray,
    u_amp: float = 4.0,
    v_amp: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build closed-boundary 3D overturning winds with exact zero column air-mass drift.

    Uses two `dzh`-orthogonal zero-mean vertical modes `f_z` (for `u(z, x)`) and
    `g_z` (for `v(z, y)`) satisfying:
        `sum_z dzh * f_z = 0`, `sum_z dzh * g_z = 0`, `sum_z dzh * f_z * g_z = 0`.
    With zero normal velocity on all 4 lateral walls (`u[:, :, 0] = u[:, :, -1] = 0`,
    `v[:, 0, :] = v[:, -1, :] = 0`), horizontal convergence in lower/mid layers is
    balanced by divergence aloft so `ZADV` drives strong interior vertical motion
    `w != 0` while keeping X-Y split column air-mass drift `drj == 0` identically.
    """
    assert nz >= 3
    w = dzh / np.sum(dzh)
    z_lin = np.linspace(1.0, -1.0, nz, dtype=np.float64)
    # Gram-Schmidt w.r.t. weights w against [1, z_lin, z_lin^2]
    f_z = z_lin - np.sum(w * z_lin)
    f_z = f_z / np.max(np.abs(f_z))

    z_quad = z_lin ** 2
    g_z = z_quad - np.sum(w * z_quad)
    g_z = g_z - (np.sum(w * g_z * f_z) / np.sum(w * f_z * f_z)) * f_z
    g_z = g_z / np.max(np.abs(g_z))

    x_faces = np.linspace(0.0, np.pi, nx + 1, dtype=np.float64)
    y_faces = np.linspace(0.0, np.pi, ny + 1, dtype=np.float64)

    u = np.broadcast_to(
        (u_amp * f_z[:, None, None] * np.sin(x_faces)[None, None, :]),
        (nz, ny, nx + 1),
    ).copy()
    v = np.broadcast_to(
        (v_amp * g_z[:, None, None] * np.sin(y_faces)[None, :, None]),
        (nz, ny + 1, nx),
    ).copy()

    # Enforce exact zero normal flux on lateral walls
    u[:, :, 0] = 0.0
    u[:, :, -1] = 0.0
    v[:, 0, :] = 0.0
    v[:, -1, :] = 0.0
    return u, v


def _make_3d_met(
    model: CB6r5Model,
    midday_rj: jax.Array,
    nz: int = 5,
    ny: int = 4,
    nx: int = 5,
    *,
    dx1: float = 4000.0,
    dx2: float = 4000.0,
    u: np.ndarray | None = None,
    v: np.ndarray | None = None,
    local_hour: float = 12.0,
    convective: bool = True,
    with_vdep: bool = True,
    bcon: HadvBcon | None = None,
    emis: np.ndarray | None = None,
    constant_rho: bool = False,
) -> tuple[Met3D, Grid3D, np.ndarray, np.ndarray]:
    """Construct a physically consistent single-step `(Met3D, Grid3D, dzh, ds)`."""
    zf_1d, zh_1d, dzh, x3face = _make_vertical_grid(nz)
    ds = np.abs(np.diff(x3face))
    h_top = zf_1d[-1]
    n_spc = model.mech.n_species
    spc = model.mech.species_index

    zf = np.broadcast_to(zf_1d[:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(zh_1d[:, None, None], (nz, ny, nx)).copy()

    if convective and nz >= 5:
        pbl_val = float(zf_1d[nz - 2] * 0.92)
        lcbl_val = int(np.searchsorted(zf_1d, pbl_val)) + 1
        lcbl_val = min(max(lcbl_val, 4), nz - 1)
        hol_val = -12.0
        convct_val = True
        z_norm = zf_1d / pbl_val
        kz_1d = np.where(
            zf_1d < pbl_val,
            1.5 + 80.0 * z_norm * np.maximum(0.0, 1.0 - z_norm) ** 1.5,
            0.3 + 0.05 * np.exp(-np.maximum(zf_1d - pbl_val, 0.0) / 1000.0),
        )
    else:
        pbl_val = float(zf_1d[min(1, nz - 2)] * 0.9)
        lcbl_val = int(np.searchsorted(zf_1d, pbl_val)) + 1
        hol_val = 2.0
        convct_val = False
        kz_1d = 3.0 * np.exp(-zf_1d / 300.0) + 0.2
    kz_1d[-1] = 0.0
    kz = np.broadcast_to(kz_1d[:, None, None], (nz, ny, nx)).copy()

    pbl = np.full((ny, nx), pbl_val, dtype=np.float64)
    hol = np.full((ny, nx), hol_val, dtype=np.float64)
    convct = np.full((ny, nx), convct_val, dtype=np.bool_)
    lcbl = np.full((ny, nx), lcbl_val, dtype=np.int32)

    temp_1d = np.maximum(296.15 - 0.0065 * zh_1d, 216.65)
    pres_1d = np.exp(-zh_1d / 8500.0)
    h2o_1d = 14000.0 * np.exp(-zh_1d / 2500.0)
    temp = np.broadcast_to(temp_1d[:, None, None], (nz, ny, nx)).copy()
    pres = np.broadcast_to(pres_1d[:, None, None], (nz, ny, nx)).copy()
    h2o = np.broadcast_to(h2o_1d[:, None, None], (nz, ny, nx)).copy()

    if constant_rho:
        # Constant air density rho0 = 1.2 kg m^-3 => rhoj = rho0 * H_top so ds * rhoj = rho0 * dzh
        rhoj = np.full((nz, ny, nx), 1.2 * h_top, dtype=np.float64)
    else:
        rho_1d = 1.225 * pres_1d * (288.15 / temp_1d)
        rhoj = np.broadcast_to((rho_1d * h_top)[:, None, None], (nz, ny, nx)).copy()

    if u is None:
        u = np.zeros((nz, ny, nx + 1), dtype=np.float64)
    if v is None:
        v = np.zeros((nz, ny + 1, nx), dtype=np.float64)

    rj_1d, sun_scalar = diurnal_photolysis(midday_rj, local_hour)
    rj = jnp.broadcast_to(rj_1d[None, None, None, :], (nz, ny, nx, len(model.mech.photab)))
    lsunlight = jnp.full((nz, ny, nx), bool(sun_scalar), dtype=jnp.bool_)
    het = jnp.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=jnp.float64)
    seawater = jnp.zeros((nz, ny, nx), dtype=jnp.float64)

    vd = np.zeros((ny, nx, n_spc), dtype=np.float64)
    if with_vdep:
        vd[:, :, spc["O3"]] = 0.005
        vd[:, :, spc["NO2"]] = 0.002

    if emis is None:
        emis = np.zeros((ny, nx, n_spc), dtype=np.float64)

    met = Met3D(
        rhoj=jnp.asarray(rhoj),
        u=jnp.asarray(u),
        v=jnp.asarray(v),
        bcon=bcon,
        zf=jnp.asarray(zf),
        zh=jnp.asarray(zh),
        kz=jnp.asarray(kz),
        pbl=jnp.asarray(pbl),
        hol=jnp.asarray(hol),
        convct=jnp.asarray(convct),
        lcbl=jnp.asarray(lcbl),
        temp=jnp.asarray(temp),
        pres=jnp.asarray(pres),
        h2o=jnp.asarray(h2o),
        rj=rj,
        het=het,
        seawater=seawater,
        lsunlight=lsunlight,
        vd=jnp.asarray(vd),
        emis=jnp.asarray(emis),
    )
    grid = Grid3D(
        dx1=jnp.asarray(dx1, dtype=jnp.float64),
        dx2=jnp.asarray(dx2, dtype=jnp.float64),
        x3face=jnp.asarray(x3face, dtype=jnp.float64),
    )
    return met, grid, dzh, ds


def _make_background_3d_conc(model: CB6r5Model, nz: int, ny: int, nx: int) -> jax.Array:
    """Build a realistic sunlit urban-background 3D concentration field `[ppmV]`.

    Includes mild smooth vertical and horizontal background gradients so no
    adjacent cells sit on exact flat-plateau PPM slope-limiter kinks (`dc == 0`).
    """
    base = np.asarray(
        model.make_conc(
            {
                "O3": 0.045,
                "NO": 0.002,
                "NO2": 0.006,
                "CO": 0.250,
                "PAR": 0.060,
                "OLE": 0.004,
                "ETH": 0.004,
                "FORM": 0.003,
                "ISOP": 0.002,
                "H2O2": 0.001,
            }
        )
    )
    conc = np.broadcast_to(base[None, None, None, :], (nz, ny, nx, model.mech.n_species)).copy()
    spc = model.mech.species_index
    z_decay = np.exp(-np.arange(nz, dtype=np.float64) / 2.5)[:, None, None]
    y_grad = (1.0 + 0.06 * np.arange(ny, dtype=np.float64) / max(ny, 1))[None, :, None]
    x_grad = (1.0 + 0.08 * np.arange(nx, dtype=np.float64) / max(nx, 1))[None, None, :]
    xy_smooth = y_grad * x_grad
    for name in ("O3", "NO", "NO2", "CO", "PAR", "OLE", "ETH", "FORM", "ISOP", "H2O2"):
        conc[:, :, :, spc[name]] *= xy_smooth
    conc[:, :, :, spc["NO2"]] *= 0.4 + 0.6 * z_decay
    conc[:, :, :, spc["PAR"]] *= 0.4 + 0.6 * z_decay
    return jnp.asarray(conc)


def _stack_met(mets: list[Met3D]) -> Met3D:
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *mets)


def test_splitting_equivalence_and_1d_column_reduction(model, midday_rj):
    """Verify manual operator-splitting parity and exact 1x1 reduction to `vdiff_step` + `chem_step`."""
    nz, ny, nx = 5, 3, 4
    dt_sec = 600.0
    _, _, dzh, _ = _make_vertical_grid(nz)
    u, v = _make_closed_overturning_winds(nz, ny, nx, dzh, u_amp=3.0, v_amp=2.0)

    spc = model.mech.species_index
    emis = np.zeros((ny, nx, model.mech.n_species), dtype=np.float64)
    emis[1, 1, spc["NO"]] = 4.0e-7
    emis[1, 1, spc["NO2"]] = 1.0e-7
    emis[1, 1, spc["PAR"]] = 1.5e-6

    met, grid, _, _ = _make_3d_met(
        model, midday_rj, nz=nz, ny=ny, nx=nx, u=u, v=v,
        local_hour=12.0, convective=True, emis=emis,
    )
    state0 = State3D.from_conc(_make_background_3d_conc(model, nz, ny, nx))
    cfg = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=128)
    k11, k22, dt_cfl = _compute_hdiff_coeffs_from_winds(
        met.u, met.v, met.rhoj, grid.dx1, grid.dx2, msfd2=grid.msfd2
    )

    # 1. Strang splitting matches manual symmetric composition
    out_strang = jax.jit(
        lambda st, mt: step_3d(
            model.rtab, model.ktab, st, mt, grid, dt_sec,
            splitting="strang", ros3_config=cfg, sparse_pattern=model.sparse_lu,
        )
    )(state0, met)

    @jax.jit
    def _manual_strang(st: State3D, mt: Met3D) -> State3D:
        half_dt = 0.5 * dt_sec
        s_v1 = vdiff_3d_step(st, mt, half_dt)
        q0 = mt.rhoj[..., None] * s_v1.conc
        q1, rj1, xy1 = hadv_coupled_step(
            q0, mt.rhoj, mt.u, mt.v, grid.dx1, grid.dx2, half_dt, xy_first=s_v1.xy_first
        )
        q2, rj_mid, _ = zadv_coupled_step(q1, rj1, mt.rhoj, half_dt, x3face=grid.x3face)
        q3 = hdiff_coupled_step(
            q2, rj_mid, k11, k22, grid.dx1, grid.dx2, half_dt, dt_cfl=dt_cfl, bc="zero_flux"
        )
        c_chem = chem_3d_step(
            model.rtab, model.ktab, q3 / rj_mid[..., None], mt, dt_sec,
            config=cfg, sparse_pattern=model.sparse_lu,
        )
        q5 = hdiff_coupled_step(
            rj_mid[..., None] * c_chem, rj_mid, k11, k22, grid.dx1, grid.dx2, half_dt,
            dt_cfl=dt_cfl, bc="zero_flux",
        )
        q6, rj6, xy2 = hadv_coupled_step(
            q5, rj_mid, mt.u, mt.v, grid.dx1, grid.dx2, half_dt, xy_first=xy1
        )
        q7, rj_end, _ = zadv_coupled_step(q6, rj6, rj_mid, half_dt, x3face=grid.x3face)
        return vdiff_3d_step(
            State3D(conc=q7 / rj_end[..., None], ddep=s_v1.ddep, xy_first=xy2),
            mt, half_dt,
        )

    ref_strang = _manual_strang(state0, met)
    np.testing.assert_allclose(np.asarray(out_strang.conc), np.asarray(ref_strang.conc), rtol=1e-13, atol=1e-25)
    np.testing.assert_allclose(np.asarray(out_strang.ddep), np.asarray(ref_strang.ddep), rtol=1e-13, atol=0.0)
    np.testing.assert_array_equal(np.asarray(out_strang.xy_first), np.asarray(ref_strang.xy_first))

    # 2. Sequential splitting matches CMAQ sciproc.F Lie composition
    out_seq = jax.jit(
        lambda st, mt: step_3d(
            model.rtab, model.ktab, st, mt, grid, dt_sec,
            splitting="sequential", ros3_config=cfg, sparse_pattern=model.sparse_lu,
        )
    )(state0, met)

    @jax.jit
    def _manual_seq(st: State3D, mt: Met3D) -> State3D:
        sv = vdiff_3d_step(st, mt, dt_sec)
        qa, rja, xya = hadv_coupled_step(
            mt.rhoj[..., None] * sv.conc, mt.rhoj, mt.u, mt.v,
            grid.dx1, grid.dx2, dt_sec, xy_first=sv.xy_first,
        )
        qb, rjb, _ = zadv_coupled_step(qa, rja, mt.rhoj, dt_sec, x3face=grid.x3face)
        qc = hdiff_coupled_step(
            qb, rjb, k11, k22, grid.dx1, grid.dx2, dt_sec, dt_cfl=dt_cfl, bc="zero_flux"
        )
        c_seq = chem_3d_step(
            model.rtab, model.ktab, qc / rjb[..., None], mt, dt_sec,
            config=cfg, sparse_pattern=model.sparse_lu,
        )
        return State3D(conc=c_seq, ddep=sv.ddep, xy_first=xya)

    ref_seq = _manual_seq(state0, met)
    np.testing.assert_allclose(np.asarray(out_seq.conc), np.asarray(ref_seq.conc), rtol=1e-13, atol=1e-25)
    np.testing.assert_allclose(np.asarray(out_seq.ddep), np.asarray(ref_seq.ddep), rtol=1e-13, atol=0.0)
    np.testing.assert_array_equal(np.asarray(out_seq.xy_first), np.asarray(ref_seq.xy_first))

    # 3. 1 x 1 horizontal grid with zero winds reduces identically to 1D vdiff_step + vmap(chem_step)
    met_1x1, grid_1x1, _, _ = _make_3d_met(
        model, midday_rj, nz=nz, ny=1, nx=1, local_hour=12.0, convective=True,
    )
    conc_1x1 = _make_background_3d_conc(model, nz, 1, 1)
    col_met = ColumnMet(
        zf=met_1x1.zf[:, 0, 0], zh=met_1x1.zh[:, 0, 0], kz=met_1x1.kz[:, 0, 0],
        pbl=met_1x1.pbl[0, 0], hol=met_1x1.hol[0, 0], convct=met_1x1.convct[0, 0],
        lcbl=met_1x1.lcbl[0, 0], temp=met_1x1.temp[:, 0, 0], pres=met_1x1.pres[:, 0, 0],
        h2o=met_1x1.h2o[:, 0, 0], rj=met_1x1.rj[:, 0, 0, :], het=met_1x1.het[:, 0, 0, :],
        seawater=met_1x1.seawater[:, 0, 0], lsunlight=met_1x1.lsunlight[:, 0, 0],
        vd=met_1x1.vd[0, 0, :], emis=met_1x1.emis[0, 0, :],
    )

    def _ref_col_step(st: ColumnState, split: str) -> ColumnState:
        dt_min = dt_sec / 60.0
        chem_col = jax.vmap(
            lambda c, t, p, w, j, h, sw, sun: chem_step(
                model.rtab, model.ktab, c, t, p, w, j, h, sw, sun, dt_min,
                config=cfg, sparse_pattern=model.sparse_lu,
            )
        )
        if split == "strang":
            s_pre = vdiff_step(st, col_met, 0.5 * dt_sec)
            c_chem = chem_col(
                s_pre.conc, col_met.temp, col_met.pres, col_met.h2o,
                col_met.rj, col_met.het, col_met.seawater, col_met.lsunlight,
            )
            return vdiff_step(ColumnState(conc=c_chem, ddep=s_pre.ddep), col_met, 0.5 * dt_sec)
        s_v = vdiff_step(st, col_met, dt_sec)
        c_chem = chem_col(
            s_v.conc, col_met.temp, col_met.pres, col_met.h2o,
            col_met.rj, col_met.het, col_met.seawater, col_met.lsunlight,
        )
        return ColumnState(conc=c_chem, ddep=s_v.ddep)

    for split in ("strang", "sequential"):
        s3 = jax.jit(
            lambda st: step_3d(
                model.rtab, model.ktab, st, met_1x1, grid_1x1,
                dt_sec, splitting=split, ros3_config=cfg, sparse_pattern=model.sparse_lu,
            )
        )(State3D.from_conc(conc_1x1))
        s1 = jax.jit(lambda st: _ref_col_step(st, split))(ColumnState.from_conc(conc_1x1[:, 0, 0, :]))
        # atol=1e-25 ignores 1e-40 ULP noise on 1e-30 floor species from conc*rhoj/rhoj
        np.testing.assert_allclose(np.asarray(s3.conc[:, 0, 0, :]), np.asarray(s1.conc), rtol=1e-13, atol=1e-25)
        np.testing.assert_allclose(np.asarray(s3.ddep[0, 0, :]), np.asarray(s1.ddep), rtol=1e-13, atol=0.0)

    # 4. Invalid splitting raises ValueError
    with pytest.raises(ValueError, match="Unsupported splitting"):
        step_3d(model.rtab, model.ktab, state0, met, grid, dt_sec, splitting="bad")  # type: ignore[arg-type]


@pytest.mark.parametrize("splitting", ["strang", "sequential"])
def test_well_mixed_inert_tracer_uniformity_3d(model, midday_rj, splitting):
    """Uniform inert tracer stays constant under active 3D winds + diffusion + chem."""
    nz, ny, nx = 5, 4, 5
    n_steps = 4
    dt_sec = 600.0
    co_idx = model.mech.species_index["CO"]
    co_val = 0.42

    _, _, dzh, _ = _make_vertical_grid(nz)
    # Combine open westerly inflow + 3D overturning convergence/divergence so
    # HADV, BCON inflow, ZADV (w != 0), HDIFF, and convective VDIFF all act.
    u_over, v_over = _make_closed_overturning_winds(nz, ny, nx, dzh, u_amp=4.0, v_amp=3.0)
    u = u_over + 5.0
    v = v_over + 1.5

    conc0 = jnp.full((nz, ny, nx, model.mech.n_species), 1.0e-30, dtype=jnp.float64)
    conc0 = conc0.at[:, :, :, co_idx].set(co_val)

    # Build met first without bcon to get exact rhoj, then attach matching uniform bcon
    met_tmp, grid, _, _ = _make_3d_met(
        model, midday_rj, nz=nz, ny=ny, nx=nx, u=u, v=v,
        local_hour=0.0, convective=True, with_vdep=False, constant_rho=False,
    )
    bcon = HadvBcon.from_interior(conc0, met_tmp.rhoj)
    met = dataclasses.replace(met_tmp, bcon=bcon)
    met_seq = _stack_met([met] * n_steps)

    # Confirm horizontal convergence is genuinely non-zero (so ZADV is active)
    _, rhoj_after_hadv, _ = hadv_coupled_step(
        met.rhoj[..., None] * conc0, met.rhoj, met.u, met.v,
        grid.dx1, grid.dx2, dt_sec, bcon=bcon,
    )
    assert float(jnp.max(jnp.abs(rhoj_after_hadv - met.rhoj))) > 1.0

    cfg = ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=64)
    traj = jax.jit(
        lambda s0, ms: run_3d_trajectory(
            model.rtab, model.ktab, s0, ms, grid, dt_sec,
            splitting=splitting, ros3_config=cfg, sparse_pattern=model.sparse_lu,
        )
    )(State3D.from_conc(conc0), met_seq)

    assert traj.conc.shape == (n_steps + 1, nz, ny, nx, model.mech.n_species)
    assert traj.ddep.shape == (n_steps + 1, ny, nx, model.mech.n_species)
    np.testing.assert_allclose(
        np.asarray(traj.conc[:, :, :, :, co_idx]), co_val, rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(np.asarray(traj.ddep), 0.0, atol=1e-15)


@pytest.mark.parametrize("splitting", ["strang", "sequential"])
def test_closed_boundary_mass_conservation_3d(model, midday_rj, splitting):
    """Total 3D inert tracer mass is conserved under closed boundaries + 3D transport."""
    nz, ny, nx = 5, 4, 5
    n_steps = 4
    dt_sec = 600.0
    co_idx = model.mech.species_index["CO"]

    _, _, dzh, _ = _make_vertical_grid(nz)
    u, v = _make_closed_overturning_winds(nz, ny, nx, dzh, u_amp=4.0, v_amp=3.0)

    # Constant density ensures VDIFF (sum dzh * c) and HADV/ZADV/HDIFF (sum ds * rhoj * c)
    # conserve the exact same 3D mass integral.
    met, grid, _, ds = _make_3d_met(
        model, midday_rj, nz=nz, ny=ny, nx=nx, u=u, v=v,
        local_hour=0.0, convective=True, with_vdep=False, constant_rho=True,
    )
    met_seq = _stack_met([met] * n_steps)

    # Non-uniform 3D CO plume varying across z, y, and x
    zz = np.linspace(1.0, 0.2, nz)[:, None, None]
    yy = np.exp(-0.5 * ((np.arange(ny) - 1.2) / 0.9) ** 2)[None, :, None]
    xx = np.exp(-0.5 * ((np.arange(nx) - 1.5) / 1.0) ** 2)[None, None, :]
    co_init = 0.10 + 0.80 * zz * yy * xx

    conc0 = jnp.full((nz, ny, nx, model.mech.n_species), 1.0e-30, dtype=jnp.float64)
    conc0 = conc0.at[:, :, :, co_idx].set(jnp.asarray(co_init))

    cfg = ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=64)
    traj = jax.jit(
        lambda s0, ms: run_3d_trajectory(
            model.rtab, model.ktab, s0, ms, grid, dt_sec,
            splitting=splitting,
            ros3_config=cfg,
            sparse_pattern=model.sparse_lu,
            hdiff_bc="zero_flux",
            zadv_epsf=1.0e-11,
            zadv_zero_top_flux=True,
        )
    )(State3D.from_conc(conc0), met_seq)

    co_hist = np.asarray(traj.conc[:, :, :, :, co_idx])
    rhoj_np = np.asarray(met.rhoj)
    # Verify non-trivial 3D transport & mixing actually occurred
    assert float(np.max(np.abs(co_hist[-1] - co_hist[0]))) > 0.05

    # Exact 3D mass integral M(t) = sum_{z,y,x} ds[z] * rhoj[z,y,x] * conc[z,y,x]
    mass_t = np.sum(ds[None, :, None, None] * rhoj_np[None, :, :, :] * co_hist, axis=(1, 2, 3))
    np.testing.assert_allclose(mass_t, mass_t[0], rtol=1e-10, atol=0.0)
    np.testing.assert_allclose(np.asarray(traj.ddep), 0.0, atol=1e-15)


@pytest.mark.parametrize("splitting", ["strang", "sequential"])
def test_end_to_end_3d_grad_downwind_o3_wrt_upwind_nox(model, midday_rj, splitting):
    """Verify 3D `jax.grad` of downwind surface O3 w.r.t. upwind surface NOx emissions vs. FD."""
    nz, ny, nx = 4, 4, 5
    n_steps = 3
    dt_sec = 600.0  # 30 minutes total
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    no_idx = spc["NO"]
    no2_idx = spc["NO2"]
    par_idx = spc["PAR"]

    _, _, dzh, _ = _make_vertical_grid(nz)
    # Westerly + mild overturning wind advecting plume from (y=1, x=1) -> (y=1, x=3)
    u_over, v_over = _make_closed_overturning_winds(nz, ny, nx, dzh, u_amp=1.0, v_amp=0.6)
    u = u_over + 6.0  # 6 m/s westerly => ~10.8 km in 30 min (~2.7 grid cells at dx=4 km)
    v = v_over + 0.5

    y_src, x_src = 1, 1
    y_rec, x_rec = 1, 3

    emis_base = np.zeros((ny, nx, model.mech.n_species), dtype=np.float64)
    nox_base = 8.0e-7  # [ppmV s^-1]
    emis_base[y_src, x_src, no_idx] = 0.85 * nox_base
    emis_base[y_src, x_src, no2_idx] = 0.15 * nox_base
    emis_base[y_src, x_src, par_idx] = 3.0e-6

    conc0 = _make_background_3d_conc(model, nz, ny, nx)
    met_tmp, grid, _, _ = _make_3d_met(
        model, midday_rj, nz=nz, ny=ny, nx=nx, u=u, v=v,
        local_hour=12.0, convective=False, with_vdep=True, emis=emis_base,
    )
    bcon = HadvBcon.from_interior(conc0, met_tmp.rhoj)
    met_base = dataclasses.replace(met_tmp, bcon=bcon)
    met_seq = _stack_met([met_base] * n_steps)

    # Smooth 2D upwind emission plume (avoids exact-zero flat plateaus in PPM)
    yy_idx, xx_idx = np.meshgrid(
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    plume = np.exp(-0.5 * ((yy_idx - y_src) ** 2 + (xx_idx - x_src) ** 2) / 1.2)
    nox_field0 = jnp.asarray(nox_base * (0.10 + 0.90 * plume), dtype=jnp.float64)

    # Use tighter ROS3 tolerance so centered FD at eps = 1e-3 * nox_base is
    # well above adaptive ODE truncation noise.
    cfg = ROS3Config(rtol=1.0e-6, atol=1.0e-11, max_steps=128)

    state0 = State3D.from_conc(conc0)

    def downwind_surface_o3(nox_emis_2d: jax.Array) -> jax.Array:
        # nox_emis_2d: (ny, nx) [ppmV s^-1] constant across sync steps
        emis_mod = met_seq.emis.at[:, :, :, no_idx].set(0.85 * nox_emis_2d[None, :, :])
        emis_mod = emis_mod.at[:, :, :, no2_idx].set(0.15 * nox_emis_2d[None, :, :])
        ms = dataclasses.replace(met_seq, emis=emis_mod)
        traj = run_3d_trajectory(
            model.rtab,
            model.ktab,
            state0,
            ms,
            grid,
            dt_sec,
            splitting=splitting,
            ros3_config=cfg,
            sparse_pattern=model.sparse_lu,
            hdiff_bc="zero_flux",
            zadv_epsf=1.0e-10,
        )
        return traj.conc[-1, 0, y_rec, x_rec, o3_idx]

    val_and_grad = jax.jit(jax.value_and_grad(downwind_surface_o3))
    eval_fwd = jax.jit(downwind_surface_o3)

    o3_val, grad_map = val_and_grad(nox_field0)
    grad_map_np = np.asarray(grad_map)

    assert np.isfinite(float(o3_val)) and float(o3_val) > 0.0
    assert np.all(np.isfinite(grad_map_np))
    # Upwind source sensitivity must be strongly non-zero (plume reaches downwind receptor)
    g_src = float(grad_map_np[y_src, x_src])
    assert abs(g_src) > 1.0e1

    # Centered finite difference check at upwind source cell (y_src, x_src)
    eps = 1.0e-3 * nox_base
    delta = jnp.zeros((ny, nx), dtype=jnp.float64).at[y_src, x_src].set(eps)
    o3_plus = float(eval_fwd(nox_field0 + delta))
    o3_minus = float(eval_fwd(nox_field0 - delta))
    fd_src = (o3_plus - o3_minus) / (2.0 * eps)

    np.testing.assert_allclose(g_src, fd_src, rtol=2e-3, atol=1e-9)

    # Also verify a second upwind cell (y_src, x_src + 1) matches centered FD
    delta_mid = jnp.zeros((ny, nx), dtype=jnp.float64).at[y_src, x_src + 1].set(eps)
    fd_mid = (float(eval_fwd(nox_field0 + delta_mid)) - float(eval_fwd(nox_field0 - delta_mid))) / (2.0 * eps)
    np.testing.assert_allclose(float(grad_map_np[y_src, x_src + 1]), fd_mid, rtol=2e-3, atol=1e-9)

    # Physical causality: cells strictly downwind of receptor have much smaller sensitivity
    assert abs(float(grad_map_np[y_rec, x_rec + 1])) < 0.25 * abs(g_src)


def test_chem_3d_ros3_diagnostics_chunked_tail_mask(model, midday_rj):
    """Verify chunked chem_3d_step ROS3 diagnostics do not double-count padded tail cells."""
    nz, ny, nx = 2, 2, 3  # 12 cells; chunk_size=5 -> 3 chunks with 3 padded tail cells
    n_cells = nz * ny * nx
    met, _, _, _ = _make_3d_met(model, midday_rj, nz=nz, ny=ny, nx=nx, local_hour=12.0, convective=True)
    conc0 = _make_background_3d_conc(model, nz, ny, nx)

    # Deliberately tight 1-step budget over 300 s -> all 12 real cells unfinished (never 15!)
    cfg_tight = ROS3Config(rtol=1.0e-3, atol=1.0e-7, dt_start=0.05, max_steps=1)
    c_unchunked, diag_unchunked = jax.jit(
        lambda c: chem_3d_step(
            model.rtab, model.ktab, c, met, 300.0,
            config=cfg_tight, sparse_pattern=model.sparse_lu,
            chunk_size=None, return_diagnostics=True,
        )
    )(conc0)
    c_chunked, diag_chunked = jax.jit(
        lambda c: chem_3d_step(
            model.rtab, model.ktab, c, met, 300.0,
            config=cfg_tight, sparse_pattern=model.sparse_lu,
            chunk_size=5, return_diagnostics=True,
        )
    )(conc0)

    np.testing.assert_allclose(np.asarray(c_chunked), np.asarray(c_unchunked), rtol=1e-13, atol=1e-25)
    assert int(diag_unchunked.unfinished_cells) == n_cells
    assert int(diag_chunked.unfinished_cells) == n_cells
    assert float(diag_chunked.max_shortfall_s) > 250.0
    np.testing.assert_allclose(
        float(diag_chunked.max_shortfall_s), float(diag_unchunked.max_shortfall_s), rtol=1e-13
    )

    # Generous step budget -> 0 unfinished cells and 0.0 s shortfall
    cfg_ok = ROS3Config(rtol=1.0e-3, atol=1.0e-7, dt_start=0.05, max_steps=32)
    _, diag_ok = jax.jit(
        lambda c: chem_3d_step(
            model.rtab, model.ktab, c, met, 300.0,
            config=cfg_ok, sparse_pattern=model.sparse_lu,
            chunk_size=5, return_diagnostics=True,
        )
    )(conc0)
    assert int(diag_ok.unfinished_cells) == 0
    assert float(diag_ok.max_shortfall_s) == 0.0
    assert int(diag_ok.max_steps_used) > 1
