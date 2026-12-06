"""3D Synthetic Gas-Phase CMAQ-JAX Demo & Reverse-Mode Adjoint Footprint.

Simulates an upwind urban NOx + VOC plume advecting and reacting across a
compact 3D domain (`nz=6, ny=8, nx=10`, 4 km horizontal resolution, 90 minutes
as 9 x 10-minute sync steps) coupling all five verified CMAQ operators:
- `VDIFF` (ACM2 convective vertical diffusion, emissions, dry deposition)
- `HADV` (3D PPM horizontal advection with lateral BCON)
- `ZADV` (WRF mass-consistent vertical advection)
- `HDIFF` (multiscale Smagorinsky horizontal diffusion)
- `CHEM` (CB6r5 ROS3 gas-phase chemistry with Markowitz sparse LU)

Outputs & Verification:
  - Computes the full 2D adjoint sensitivity footprint
    `d(O3_receptor) / d(E_NOx[y, x])` in a single `jax.grad` pass through
    checkpointed `jax.lax.scan`, and verifies the upwind urban source
    sensitivity against centered finite differences.
  - Saves a 3-panel surface plume + adjoint footprint figure to
    `outputs/demo_3d_plume.png`.

Run:
    .venv/bin/python examples/demo_3d_box.py
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import Grid3D, Met3D, State3D, run_3d_trajectory
from cmaq_jax.hadv import HadvBcon
from cmaq_jax.photolysis import diurnal_photolysis, midday_photolysis_rates
from cmaq_jax.solvers.ros3 import ROS3Config

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NZ, NY, NX = 6, 8, 10
DX = 4000.0  # Horizontal grid spacing [m]
DT_SEC = 600.0  # 10-minute sync step [s]
N_STEPS = 9  # 90 minutes total (11:30 - 13:00 local time)

Y_SRC, X_SRC = 3, 2  # Upwind urban emission core
Y_REC, X_REC = 4, 7  # Downwind receptor (~20 km east, ~4 km north)


def make_vertical_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 6-layer boundary-layer + free-troposphere vertical grid up to ~3.2 km.

    Returns:
        `(zf, zh, dzh, x3face)` where `zf`, `zh`, `dzh` have shape `(NZ,)` `[m]`
        and `x3face` has shape `(NZ + 1,)` `[dimensionless]`.
    """
    dzh = np.array([80.0, 160.0, 300.0, 500.0, 860.0, 1300.0], dtype=np.float64)
    zf = np.cumsum(dzh)
    zf_bot = np.concatenate([[0.0], zf[:-1]])
    zh = 0.5 * (zf_bot + zf)
    x3face = 1.0 - np.concatenate([[0.0], zf]) / zf[-1]
    return zf, zh, dzh, x3face


def make_synthetic_3d_problem(
    model: CB6r5Model,
    midday_rj: jax.Array,
    nox_peak_ppm_s: float = 1.2e-6,
) -> tuple[State3D, Met3D, Grid3D, np.ndarray, np.ndarray]:
    """Construct a 90-minute synthetic 3D daytime urban-plume problem.

    Args:
        model: Loaded `CB6r5Model`.
        midday_rj: Midday clear-sky photolysis rates, shape `(n_photab,)` `[min^-1]`.
        nox_peak_ppm_s: Peak surface NOx emission tendency at the urban core `[ppmV s^-1]`.

    Returns:
        `(state0, met_seq, grid, nox_emis_2d, zh_1d)`.
    """
    zf_1d, zh_1d, dzh, x3face = make_vertical_grid()
    h_top = zf_1d[-1]
    n_spc = model.mech.n_species
    spc = model.mech.species_index

    # 1. Background 3D concentrations with smooth vertical & horizontal gradients
    base = np.asarray(
        model.make_conc(
            {
                "O3": 0.045,
                "NO": 0.0015,
                "NO2": 0.005,
                "CO": 0.220,
                "PAR": 0.055,
                "OLE": 0.003,
                "ETH": 0.004,
                "FORM": 0.003,
                "ISOP": 0.003,
                "H2O2": 0.001,
            }
        )
    )
    conc0 = np.broadcast_to(base[None, None, None, :], (NZ, NY, NX, n_spc)).copy()
    z_decay = np.exp(-zh_1d / 1200.0)[:, None, None]
    y_grad = (1.0 + 0.04 * np.arange(NY, dtype=np.float64) / NY)[None, :, None]
    x_grad = (1.0 + 0.05 * np.arange(NX, dtype=np.float64) / NX)[None, None, :]
    xy_smooth = y_grad * x_grad
    for name in ("O3", "NO", "NO2", "CO", "PAR", "OLE", "ETH", "FORM", "ISOP", "H2O2"):
        conc0[:, :, :, spc[name]] *= xy_smooth
    conc0[:, :, :, spc["NO2"]] *= 0.35 + 0.65 * z_decay
    conc0[:, :, :, spc["PAR"]] *= 0.40 + 0.60 * z_decay
    conc0_j = jnp.asarray(conc0, dtype=jnp.float64)

    # 2. Midday convective boundary layer & winds (westerly + mild southerly + gentle overturning)
    pbl_val = 1150.0  # [m]
    lcbl_val = int(np.searchsorted(zf_1d, pbl_val)) + 1  # 4 (layer 3 top = 1040 m, layer 4 top = 1900 m)
    hol_val = -15.0
    convct_val = lcbl_val > 3

    z_norm = zf_1d / pbl_val
    kz_1d = np.where(
        zf_1d < pbl_val,
        2.0 + 95.0 * z_norm * np.maximum(0.0, 1.0 - z_norm) ** 1.5,
        0.35 * np.exp(-np.maximum(zf_1d - pbl_val, 0.0) / 1500.0) + 0.05,
    )
    kz_1d[-1] = 0.0

    # Mild vertical wind shear + small overturning convergence so ZADV is active
    w_dz = dzh / np.sum(dzh)
    z_lin = np.linspace(1.0, -1.0, NZ, dtype=np.float64)
    f_z = z_lin - np.sum(w_dz * z_lin)
    x_faces = np.linspace(0.0, np.pi, NX + 1, dtype=np.float64)
    u_base = np.linspace(5.5, 8.0, NZ, dtype=np.float64)[:, None, None]
    u = np.broadcast_to(
        u_base + 0.8 * f_z[:, None, None] * np.sin(x_faces)[None, None, :],
        (NZ, NY, NX + 1),
    ).copy()
    v = np.full((NZ, NY + 1, NX), 1.4, dtype=np.float64)

    temp_1d = np.maximum(298.15 - 0.0065 * zh_1d, 216.65)
    pres_1d = np.exp(-zh_1d / 8500.0)
    h2o_1d = 15000.0 * np.exp(-zh_1d / 2500.0)
    rho_1d = 1.225 * pres_1d * (288.15 / temp_1d)
    rhoj_3d = np.broadcast_to((rho_1d * h_top)[:, None, None], (NZ, NY, NX)).copy()

    # 3. Smooth 2D Gaussian urban emission source centered at (Y_SRC, X_SRC)
    yy, xx = np.meshgrid(
        np.arange(NY, dtype=np.float64),
        np.arange(NX, dtype=np.float64),
        indexing="ij",
    )
    plume_shape = np.exp(-0.5 * ((yy - Y_SRC) ** 2 + (xx - X_SRC) ** 2) / 1.1)
    nox_emis_2d = nox_peak_ppm_s * (0.05 + 0.95 * plume_shape)

    emis_base = np.zeros((NY, NX, n_spc), dtype=np.float64)
    emis_base[:, :, spc["NO"]] = 0.85 * nox_emis_2d
    emis_base[:, :, spc["NO2"]] = 0.15 * nox_emis_2d
    emis_base[:, :, spc["PAR"]] = 4.5 * nox_emis_2d
    emis_base[:, :, spc["OLE"]] = 0.35 * nox_emis_2d
    emis_base[:, :, spc["FORM"]] = 0.20 * nox_emis_2d
    emis_base[:, :, spc["ISOP"]] = 0.25 * nox_emis_2d
    emis_base[:, :, spc["CO"]] = 6.0 * nox_emis_2d

    vd_base = np.zeros((NY, NX, n_spc), dtype=np.float64)
    vd_base[:, :, spc["O3"]] = 0.005
    vd_base[:, :, spc["NO2"]] = 0.002
    vd_base[:, :, spc["HNO3"]] = 0.015

    bcon_base = HadvBcon.from_interior(conc0_j, jnp.asarray(rhoj_3d))

    # 4. Time-varying photolysis over 11:30 - 13:00 local solar time
    hours = 11.5 + (np.arange(N_STEPS, dtype=np.float64) + 0.5) * (DT_SEC / 3600.0)
    mets = []
    for hr in hours:
        rj_1d, sun_flag = diurnal_photolysis(midday_rj, float(hr))
        mets.append(
            Met3D(
                rhoj=jnp.asarray(rhoj_3d),
                u=jnp.asarray(u),
                v=jnp.asarray(v),
                bcon=bcon_base,
                zf=jnp.broadcast_to(jnp.asarray(zf_1d)[:, None, None], (NZ, NY, NX)),
                zh=jnp.broadcast_to(jnp.asarray(zh_1d)[:, None, None], (NZ, NY, NX)),
                kz=jnp.broadcast_to(jnp.asarray(kz_1d)[:, None, None], (NZ, NY, NX)),
                pbl=jnp.full((NY, NX), pbl_val, dtype=jnp.float64),
                hol=jnp.full((NY, NX), hol_val, dtype=jnp.float64),
                convct=jnp.full((NY, NX), convct_val, dtype=jnp.bool_),
                lcbl=jnp.full((NY, NX), lcbl_val, dtype=jnp.int32),
                temp=jnp.broadcast_to(jnp.asarray(temp_1d)[:, None, None], (NZ, NY, NX)),
                pres=jnp.broadcast_to(jnp.asarray(pres_1d)[:, None, None], (NZ, NY, NX)),
                h2o=jnp.broadcast_to(jnp.asarray(h2o_1d)[:, None, None], (NZ, NY, NX)),
                rj=jnp.broadcast_to(
                    rj_1d[None, None, None, :], (NZ, NY, NX, len(model.mech.photab))
                ),
                het=jnp.zeros((NZ, NY, NX, len(model.mech.hetero)), dtype=jnp.float64),
                seawater=jnp.zeros((NZ, NY, NX), dtype=jnp.float64),
                lsunlight=jnp.full((NZ, NY, NX), bool(sun_flag), dtype=jnp.bool_),
                vd=jnp.asarray(vd_base),
                emis=jnp.asarray(emis_base),
            )
        )

    met_seq = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *mets)
    grid = Grid3D(
        dx1=jnp.asarray(DX, dtype=jnp.float64),
        dx2=jnp.asarray(DX, dtype=jnp.float64),
        x3face=jnp.asarray(x3face, dtype=jnp.float64),
    )
    return State3D.from_conc(conc0_j), met_seq, grid, nox_emis_2d, zh_1d


def save_diagnostic_figure(
    surf_no2_ppb: np.ndarray,
    surf_o3_ppb: np.ndarray,
    adj_map: np.ndarray,
    u_surf: np.ndarray,
    v_surf: np.ndarray,
    out_path: Path,
) -> None:
    """Save 3-panel surface plume & reverse-mode adjoint sensitivity plot."""
    x_km = (np.arange(NX) + 0.5) * (DX / 1000.0)
    y_km = (np.arange(NY) + 0.5) * (DX / 1000.0)
    xx, yy = np.meshgrid(x_km, y_km)
    u_c = 0.5 * (u_surf[:, :-1] + u_surf[:, 1:])
    v_c = 0.5 * (v_surf[:-1, :] + v_surf[1:, :])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), constrained_layout=True)

    # Panel 1: Surface NO2 plume
    im0 = axes[0].pcolormesh(x_km, y_km, surf_no2_ppb, shading="auto", cmap="inferno")
    axes[0].quiver(xx, yy, u_c, v_c, color="white", alpha=0.75, scale=90.0)
    axes[0].plot(x_km[X_SRC], y_km[Y_SRC], "c*", ms=11, mec="k", label="Urban source")
    axes[0].plot(x_km[X_REC], y_km[Y_REC], "go", ms=8, mec="white", label="Receptor")
    axes[0].set_title(r"Surface $\mathrm{NO}_2$ at $t=90$ min [ppb]")
    axes[0].set_xlabel("x [km]")
    axes[0].set_ylabel("y [km]")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.colorbar(im0, ax=axes[0], label="ppb")

    # Panel 2: Surface O3 field
    im1 = axes[1].pcolormesh(x_km, y_km, surf_o3_ppb, shading="auto", cmap="viridis")
    axes[1].plot(x_km[X_SRC], y_km[Y_SRC], "c*", ms=11, mec="k")
    axes[1].plot(x_km[X_REC], y_km[Y_REC], "go", ms=8, mec="white")
    axes[1].set_title(r"Surface $\mathrm{O}_3$ at $t=90$ min [ppb]")
    axes[1].set_xlabel("x [km]")
    fig.colorbar(im1, ax=axes[1], label="ppb")

    # Panel 3: Reverse-mode adjoint sensitivity map
    vmax = float(np.max(np.abs(adj_map)))
    im2 = axes[2].pcolormesh(
        x_km, y_km, adj_map, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax
    )
    axes[2].plot(x_km[X_SRC], y_km[Y_SRC], "k*", ms=11, mec="white")
    axes[2].plot(x_km[X_REC], y_km[Y_REC], "go", ms=8, mec="black")
    axes[2].set_title(r"Adjoint $\partial \mathrm{O}_{3,\mathrm{rec}} / \partial E_{\mathrm{NO}_x}(y, x)$ [s]")
    axes[2].set_xlabel("x [km]")
    fig.colorbar(im2, ax=axes[2], label="s  (ppb / [ppb/s])")

    fig.suptitle(
        f"3D CMAQ-JAX Synthetic Plume ({NZ}x{NY}x{NX}, 4 km, sequential sciproc.F splitting, CB6r5 sparse LU)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    model = CB6r5Model.from_def()
    midday_rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    no_idx = spc["NO"]
    no2_idx = spc["NO2"]

    state0, met_seq, grid, nox_emis_2d_np, _ = make_synthetic_3d_problem(model, midday_rj)
    ros3_cfg = ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=128)

    # 1. Forward 3D trajectory
    run_fwd = jax.jit(
        lambda s0, ms: run_3d_trajectory(
            model.rtab,
            model.ktab,
            s0,
            ms,
            grid,
            DT_SEC,
            splitting="sequential",
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            hdiff_bc="zero_flux",
            zadv_epsf=1.0e-10,
        )
    )

    t0 = time.perf_counter()
    traj = run_fwd(state0, met_seq)
    jax.block_until_ready(traj.conc)
    t_fwd_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    traj = run_fwd(state0, met_seq)
    jax.block_until_ready(traj.conc)
    t_fwd_run = time.perf_counter() - t0

    conc_end = np.asarray(traj.conc[-1])
    assert np.all(np.isfinite(conc_end)), "Non-finite concentrations in 3D trajectory!"

    surf_o3_ppb = conc_end[0, :, :, o3_idx] * 1.0e3
    surf_no2_ppb = conc_end[0, :, :, no2_idx] * 1.0e3
    print(
        f"3D CMAQ-JAX Run ({NZ}x{NY}x{NX} = {NZ*NY*NX} cells, {N_STEPS} x 10-min steps): "
        f"compile+run={t_fwd_compile:.2f}s, cached fwd={t_fwd_run:.3f}s"
    )
    print(
        f"Final surface O3:  min={surf_o3_ppb.min():.2f} ppb, max={surf_o3_ppb.max():.2f} ppb, "
        f"receptor({Y_REC},{X_REC})={surf_o3_ppb[Y_REC, X_REC]:.3f} ppb"
    )
    print(
        f"Final surface NO2: min={surf_no2_ppb.min():.2f} ppb, max={surf_no2_ppb.max():.2f} ppb, "
        f"source({Y_SRC},{X_SRC})={surf_no2_ppb[Y_SRC, X_SRC]:.2f} ppb"
    )

    # 2. Single-pass 2D reverse-mode adjoint footprint w.r.t. surface NOx emissions
    def receptor_o3_from_nox_map(nox_2d: jax.Array) -> jax.Array:
        emis_mod = met_seq.emis.at[:, :, :, no_idx].set(0.85 * nox_2d[None, :, :])
        emis_mod = emis_mod.at[:, :, :, no2_idx].set(0.15 * nox_2d[None, :, :])
        ms = dataclasses.replace(met_seq, emis=emis_mod)
        out = run_3d_trajectory(
            model.rtab,
            model.ktab,
            state0,
            ms,
            grid,
            DT_SEC,
            splitting="sequential",
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
            hdiff_bc="zero_flux",
            zadv_epsf=1.0e-10,
        )
        return out.conc[-1, 0, Y_REC, X_REC, o3_idx]

    val_and_grad_fn = jax.jit(jax.value_and_grad(receptor_o3_from_nox_map))
    eval_fn = jax.jit(receptor_o3_from_nox_map)
    nox_in = jnp.asarray(nox_emis_2d_np, dtype=jnp.float64)

    t0 = time.perf_counter()
    o3_rec, grad_map = val_and_grad_fn(nox_in)
    jax.block_until_ready(grad_map)
    t_ad_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    o3_rec, grad_map = val_and_grad_fn(nox_in)
    jax.block_until_ready(grad_map)
    t_ad_run = time.perf_counter() - t0

    grad_map_np = np.asarray(grad_map)
    assert np.all(np.isfinite(grad_map_np)), "Non-finite adjoint sensitivity map!"

    # Verify upwind urban source sensitivity against centered finite difference
    eps = 1.0e-3 * float(nox_emis_2d_np[Y_SRC, X_SRC])
    delta = jnp.zeros_like(nox_in).at[Y_SRC, X_SRC].set(eps)
    fd_src = float(eval_fn(nox_in + delta) - eval_fn(nox_in - delta)) / (2.0 * eps)
    ad_src = float(grad_map_np[Y_SRC, X_SRC])
    rel_err = abs(ad_src - fd_src) / max(abs(fd_src), 1.0e-12)

    print("\n=== End-to-End 3D Reverse-Mode Adjoint Verification ===")
    print(f"Adjoint compile+run={t_ad_compile:.2f}s, cached value_and_grad={t_ad_run:.3f}s")
    print(f"Receptor O3(t=90m)                          = {float(o3_rec)*1e3:.4f} ppb")
    print(f"d(O3_rec)/d(E_NOx[{Y_SRC},{X_SRC}]) [jax.grad]      = {ad_src:+.6e} s")
    print(f"d(O3_rec)/d(E_NOx[{Y_SRC},{X_SRC}]) [centered FD]   = {fd_src:+.6e} s")
    print(f"Relative error (AD vs FD)                   = {rel_err:.3e}")
    assert rel_err < 1.0e-2, f"AD vs FD mismatch too large: rel_err={rel_err:.3e}"

    out_path = OUT_DIR / "demo_3d_plume.png"
    save_diagnostic_figure(
        surf_no2_ppb,
        surf_o3_ppb,
        grad_map_np,
        np.asarray(met_seq.u[0, 0]),
        np.asarray(met_seq.v[0, 0]),
        out_path,
    )
    print(f"Saved 3D plume & adjoint footprint figure to {out_path}")


if __name__ == "__main__":
    main()
