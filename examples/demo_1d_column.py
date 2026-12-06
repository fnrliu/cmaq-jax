"""1D Column Demo: 24-Hour Synthetic Urban Boundary-Layer Simulation & End-to-End AD.

Couples CMAQ v6.0 ACM2 vertical diffusion (`vdiff_step`) and CB6r5 gas-phase
chemistry (`chem_step`) over 35 vertical layers (~15.4 km) for 24 hours
(96 x 15-minute steps) using symmetric Strang operator splitting inside a
checkpointed `jax.lax.scan` loop.

Outputs & Verification:
  - Saves height-vs-time curtain plots for O3, NO2, and OH to
    `outputs/column_1d_diurnal.png`.
  - Computes end-to-end `jax.grad` of final surface O3 w.r.t. constant surface
    NOx emissions across all 96 steps x 35 layers and verifies finiteness and
    parity against centered finite differences.

Run:
    .venv/bin/python examples/demo_1d_column.py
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
from cmaq_jax.column_driver import run_column_trajectory
from cmaq_jax.photolysis import diurnal_photolysis, midday_photolysis_rates
from cmaq_jax.solvers.ros3 import ROS3Config
from cmaq_jax.state import ColumnMet, ColumnState

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NZ = 35
DT_SEC = 900.0  # 15-minute sync step [s]
N_STEPS = 96  # 24 hours (96 * 15 min)


def make_35_layer_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a stretched 35-layer CMAQ-like vertical grid up to ~15.4 km.

    Returns:
        `(zf, zh, dzh)`: Full-level (layer-top) heights, half-level (midpoint)
        heights, and layer thicknesses, each of shape `(35,)` `[m]`.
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


def standard_atmosphere(
    zh: np.ndarray,
    hours: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute US Standard Atmosphere T(t, z), P(t, z), and H2O(t, z) profiles.

    Includes a mild diurnal surface-layer temperature cycle peaking at 14:00
    local time that decays exponentially above the boundary layer.

    Args:
        zh: Half-level (layer-midpoint) heights, shape `(nz,)` `[m]`.
        hours: Local solar hours at step midpoints, shape `(n_steps,)` `[h]`.

    Returns:
        `(temp, pres, h2o)` each of shape `(n_steps, nz)` in `[K]`, `[atm]`,
        and `[ppmV]`.
    """
    n_steps = hours.shape[0]
    z_trop = 11000.0
    lapse = 0.0065  # [K m^-1]
    t_sea_std = 288.15  # [K]
    t_trop = 216.65  # [K]

    # Standard atmosphere barometric pressure [atm]
    g_m_over_r = 9.80665 * 0.0289644 / 8.3144598  # [K m^-1]
    p_trop = (1.0 - lapse * z_trop / t_sea_std) ** (g_m_over_r / lapse)
    pres_1d = np.where(
        zh <= z_trop,
        (1.0 - lapse * zh / t_sea_std) ** (g_m_over_r / lapse),
        p_trop * np.exp(-g_m_over_r * (zh - z_trop) / t_trop),
    )

    # Warm-season urban baseline T(z) + diurnal near-surface cycle (peak at 14:00)
    t_base_1d = np.where(zh <= z_trop, 293.15 - lapse * zh, t_trop)
    t_base_1d = np.maximum(t_base_1d, t_trop)
    diurnal_dt = -5.5 * np.cos(2.0 * np.pi * (hours - 2.0) / 24.0)  # [K]
    temp = np.maximum(
        t_base_1d[None, :] + diurnal_dt[:, None] * np.exp(-zh[None, :] / 1200.0),
        t_trop,
    )

    pres = np.broadcast_to(pres_1d[None, :], (n_steps, zh.shape[0])).copy()
    h2o_1d = np.maximum(15000.0 * np.exp(-zh / 2500.0), 5.0)
    h2o = np.broadcast_to(h2o_1d[None, :], (n_steps, zh.shape[0])).copy()
    return temp, pres, h2o


def make_diurnal_column_forcing(
    model: CB6r5Model,
    midday_rj: jax.Array,
    nox_emis_ppm_s: float = 3.0e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ColumnMet]:
    """Construct 24-hour (96 x 15-min) synthetic urban boundary-layer `ColumnMet`.

    Args:
        model: Loaded `CB6r5Model`.
        midday_rj: Clear-sky midday photolysis rates, shape `(n_photab,)` `[min^-1]`.
        nox_emis_ppm_s: Constant surface total NOx emission tendency (90% NO,
            10% NO2) applied to layer 0 `[ppmV s^-1]`.

    Returns:
        `(hours, zf, zh, met_seq)` where `hours` has shape `(n_steps,)` `[h]`,
        `zf` and `zh` have shape `(nz,)` `[m]`, and `met_seq` is a time-stacked
        `ColumnMet` PyTree with leading axis `n_steps`.
    """
    zf, zh, _ = make_35_layer_grid()
    hours = (np.arange(N_STEPS, dtype=np.float64) + 0.5) * (DT_SEC / 3600.0)
    n_spc = model.mech.n_species
    spc = model.mech.species_index

    # 1. Diurnal PBL height: 200 m at night, smooth growth from 06:00 to 1500 m
    #    at 14:00 (2 PM), collapsing back to 200 m by 20:00.
    pbl_shape = np.zeros(N_STEPS, dtype=np.float64)
    morning = (hours >= 6.0) & (hours <= 14.0)
    evening = (hours > 14.0) & (hours <= 20.0)
    pbl_shape[morning] = 0.5 * (1.0 - np.cos(np.pi * (hours[morning] - 6.0) / 8.0))
    pbl_shape[evening] = 0.5 * (1.0 + np.cos(np.pi * (hours[evening] - 14.0) / 6.0))
    pbl = 200.0 + 1300.0 * pbl_shape  # [m]

    lcbl = np.clip(np.searchsorted(zf, pbl) + 1, 1, NZ - 1).astype(np.int32)
    # Convective during heated daytime growth/peak; stable overnight and late evening
    hol = np.where(pbl_shape > 0.15, -20.0 * pbl_shape, 2.5 * (1.0 - pbl_shape) + 0.5)
    convct = (lcbl > 3) & (hol < -0.02)

    # 2. Realistic Kz(t, z) [m^2 s^-1]: strong in daytime PBL (~150 m^2/s peak),
    #    weak aloft and in the nocturnal stable boundary layer; Kz[-1] = 0.
    kz = np.zeros((N_STEPS, NZ), dtype=np.float64)
    for t in range(N_STEPS):
        kz_aloft = 0.35 * np.exp(-np.maximum(zf - pbl[t], 0.0) / 4000.0) + 0.05
        if convct[t]:
            z_norm = zf / pbl[t]
            kz_pbl = 1.5 + (800.0 * pbl_shape[t]) * z_norm * np.maximum(0.0, 1.0 - z_norm) ** 1.5
            kz[t] = np.where(zf < pbl[t], np.maximum(kz_pbl, kz_aloft), kz_aloft)
        else:
            kz[t] = 2.0 * np.exp(-zf / 250.0) + 0.08
    kz[:, -1] = 0.0

    # 3. Standard atmosphere T(t, z) [K], P(t, z) [atm], H2O(t, z) [ppmV]
    temp, pres, h2o = standard_atmosphere(zh, hours)
    seawater = np.zeros((N_STEPS, NZ), dtype=np.float64)

    # 4. Diurnal photolysis (cosine SZA) [min^-1] + nighttime N2O5 heterogeneous uptake
    rj_1d, sun_1d = jax.vmap(diurnal_photolysis, in_axes=(None, 0))(
        midday_rj, jnp.asarray(hours)
    )
    rj = jnp.broadcast_to(rj_1d[:, None, :], (N_STEPS, NZ, len(model.mech.photab)))
    lsunlight = jnp.broadcast_to(sun_1d[:, None], (N_STEPS, NZ))

    het = np.zeros((N_STEPS, NZ, len(model.mech.hetero)), dtype=np.float64)
    het[:, :, model.mech.hetero_index["HETERO_N2O5IJ"]] = (
        5.0e-3 * np.exp(-zh[None, :] / 2000.0)
    )

    # 5. Constant surface NOx + urban VOC emissions [ppmV s^-1] (layer 0)
    emis_1d = np.zeros((n_spc,), dtype=np.float64)
    emis_1d[spc["NO"]] = 0.90 * nox_emis_ppm_s
    emis_1d[spc["NO2"]] = 0.10 * nox_emis_ppm_s
    emis_1d[spc["PAR"]] = 1.4e-5
    emis_1d[spc["OLE"]] = 1.2e-6
    emis_1d[spc["ETH"]] = 1.2e-6
    emis_1d[spc["TOL"]] = 6.0e-7
    emis_1d[spc["XYLMN"]] = 5.0e-7
    emis_1d[spc["FORM"]] = 5.0e-7
    emis_1d[spc["ALD2"]] = 3.0e-7
    emis_1d[spc["ISOP"]] = 7.0e-7
    emis_1d[spc["CO"]] = 2.0e-5
    emis = np.broadcast_to(emis_1d[None, :], (N_STEPS, n_spc)).copy()

    # 6. Simple dry deposition velocity vd [m s^-1] for O3 and NO2
    vd_1d = np.zeros((n_spc,), dtype=np.float64)
    vd_1d[spc["O3"]] = 0.005  # 0.5 cm/s
    vd_1d[spc["NO2"]] = 0.002  # 0.2 cm/s
    vd = np.broadcast_to(vd_1d[None, :], (N_STEPS, n_spc)).copy()

    zf_seq = np.broadcast_to(zf[None, :], (N_STEPS, NZ)).copy()
    zh_seq = np.broadcast_to(zh[None, :], (N_STEPS, NZ)).copy()

    met_seq = ColumnMet(
        zf=jnp.asarray(zf_seq),
        zh=jnp.asarray(zh_seq),
        kz=jnp.asarray(kz),
        pbl=jnp.asarray(pbl),
        hol=jnp.asarray(hol),
        convct=jnp.asarray(convct),
        lcbl=jnp.asarray(lcbl),
        temp=jnp.asarray(temp),
        pres=jnp.asarray(pres),
        h2o=jnp.asarray(h2o),
        rj=rj,
        het=jnp.asarray(het),
        seawater=jnp.asarray(seawater),
        lsunlight=lsunlight,
        vd=jnp.asarray(vd),
        emis=jnp.asarray(emis),
    )
    return hours, zf, zh, met_seq


def make_initial_column_state(model: CB6r5Model, zh: np.ndarray) -> ColumnState:
    """Build a realistic midnight urban initial concentration profile `(nz, n_spc)` [ppmV]."""
    spc = model.mech.species_index
    base = np.asarray(model.make_conc({"O3": 0.045, "CO": 0.120, "H2O2": 0.0005}))
    conc = np.broadcast_to(base[None, :], (NZ, model.mech.n_species)).copy()

    bl_decay = np.exp(-zh / 1000.0)
    trop_decay = np.exp(-zh / 3500.0)
    # Background O3 increases smoothly into the upper troposphere / lower stratosphere
    strat_o3 = 0.080 * np.maximum(0.0, (zh - 10000.0) / 5500.0) ** 1.5
    conc[:, spc["O3"]] = 0.032 + 0.018 * (1.0 - bl_decay) + strat_o3
    conc[:, spc["NO"]] = 0.005 * bl_decay + 5.0e-5
    conc[:, spc["NO2"]] = 0.015 * bl_decay + 1.5e-4 * trop_decay + 5.0e-5
    conc[:, spc["CO"]] = 0.350 * bl_decay + 0.100
    conc[:, spc["PAR"]] = 0.090 * bl_decay + 0.005 * trop_decay
    conc[:, spc["OLE"]] = 0.006 * bl_decay + 1.0e-4 * trop_decay
    conc[:, spc["ETH"]] = 0.006 * bl_decay + 2.0e-4 * trop_decay
    conc[:, spc["TOL"]] = 0.004 * bl_decay + 5.0e-5 * trop_decay
    conc[:, spc["XYLMN"]] = 0.003 * bl_decay + 5.0e-5 * trop_decay
    conc[:, spc["FORM"]] = 0.003 * bl_decay + 2.0e-4 * trop_decay
    conc[:, spc["ALD2"]] = 0.002 * bl_decay + 1.0e-4 * trop_decay
    conc[:, spc["ISOP"]] = 0.001 * bl_decay + 1.0e-5
    conc[:, spc["H2O2"]] = 0.001 * trop_decay + 1.0e-4
    return ColumnState.from_conc(jnp.asarray(conc))


def save_curtain_plot(
    t_hr: np.ndarray,
    zh_km: np.ndarray,
    hours_mid: np.ndarray,
    pbl_km: np.ndarray,
    traj_conc: np.ndarray,
    spc: dict[str, int],
    out_path: Path,
) -> None:
    """Save height-vs-time curtain plots for O3, NO2, and OH (full column + PBL zoom)."""
    o3_ppb = traj_conc[:, :, spc["O3"]].T * 1.0e3
    no2_ppb = traj_conc[:, :, spc["NO2"]].T * 1.0e3
    oh_ppt = traj_conc[:, :, spc["OH"]].T * 1.0e6

    panels = [
        (o3_ppb, "O3 (ppb)", "viridis", None),
        (no2_ppb, "NO2 (ppb)", "magma", None),
        (oh_ppt, "OH (ppt)", "inferno", None),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    for row, (data, label, cmap, _) in enumerate(panels):
        # Left: Boundary-layer focus (0 - 3.5 km) where diurnal dynamics occur
        ax_bl = axes[row, 0]
        bl_mask = zh_km <= 3.8
        vmax_bl = float(np.percentile(data[bl_mask, :], 99.5))
        im_bl = ax_bl.pcolormesh(
            t_hr, zh_km, data, shading="auto", cmap=cmap, vmin=0.0, vmax=max(vmax_bl, 1e-6)
        )
        ax_bl.plot(hours_mid, pbl_km, color="white", ls="--", lw=1.6, label="PBL height")
        ax_bl.set_ylim(0.0, 3.5)
        ax_bl.set_ylabel("Altitude (km)")
        ax_bl.set_title(f"{label} — Boundary Layer (0–3.5 km)")
        fig.colorbar(im_bl, ax=ax_bl, label=label)
        if row == 0:
            ax_bl.legend(loc="upper right", frameon=True, facecolor="black", labelcolor="white", framealpha=0.5)

        # Right: Full 35-layer column (0 - 15.4 km)
        ax_full = axes[row, 1]
        vmax_full = float(np.percentile(data, 99.5))
        im_full = ax_full.pcolormesh(
            t_hr, zh_km, data, shading="auto", cmap=cmap, vmin=0.0, vmax=max(vmax_full, 1e-6)
        )
        ax_full.plot(hours_mid, pbl_km, color="white", ls="--", lw=1.3)
        ax_full.set_ylim(0.0, float(zh_km[-1]))
        ax_full.set_ylabel("Altitude (km)")
        ax_full.set_title(f"{label} — Full 35-Layer Column (0–15.4 km)")
        fig.colorbar(im_full, ax=ax_full, label=label)

    for ax in axes[-1, :]:
        ax.set_xlabel("Local Time (hours)")
        ax.set_xticks(np.arange(0, 25, 3))

    fig.suptitle(
        "CB6r5-JAX 1D Column MVP: 24-Hour Synthetic Urban Boundary-Layer Simulation\n"
        "(35 layers, dt = 15 min, Strang VDIFF–CHEM splitting, ACM2 + CB6r5 ROS3)",
        fontsize=12.5,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    print("Loading CB6r5 mechanism and compiling tables...")
    model = CB6r5Model.from_def()
    midday_rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    spc = model.mech.species_index

    nox_emis_base = 3.0e-6  # [ppmV s^-1] total surface NOx emission into layer 0
    hours, zf, zh, met_seq = make_diurnal_column_forcing(
        model, midday_rj, nox_emis_ppm_s=nox_emis_base
    )
    state0 = make_initial_column_state(model, zh)
    ros3_cfg = ROS3Config(rtol=1.0e-3, atol=1.0e-7, max_steps=128)

    # 1. Forward 24-hour trajectory (96 x 15-min steps, 35 layers)
    run_traj = jax.jit(
        lambda s0, ms: run_column_trajectory(
            model.rtab,
            model.ktab,
            s0,
            ms,
            DT_SEC,
            splitting="strang",
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
        )
    )

    t0 = time.perf_counter()
    traj = run_traj(state0, met_seq)
    jax.block_until_ready(traj.conc)
    t_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    traj = run_traj(state0, met_seq)
    jax.block_until_ready(traj.conc)
    t_fwd = time.perf_counter() - t0

    traj_conc = np.asarray(traj.conc)
    traj_ddep = np.asarray(traj.ddep)
    assert np.all(np.isfinite(traj_conc)), "Non-finite concentrations in column trajectory!"

    surf_o3 = traj_conc[:, 0, spc["O3"]] * 1.0e3
    surf_no2 = traj_conc[:, 0, spc["NO2"]] * 1.0e3
    surf_oh = traj_conc[:, 0, spc["OH"]] * 1.0e6
    print(
        f"24h Column Run (nz={NZ}, steps={N_STEPS}, dt=15m): "
        f"compile+run={t_compile:.2f}s, cached fwd={t_fwd*1e3:.1f} ms"
    )
    print(
        f"Surface O3: min={surf_o3.min():.1f} ppb, peak={surf_o3.max():.1f} ppb, "
        f"final={surf_o3[-1]:.2f} ppb"
    )
    print(
        f"Surface NO2: min={surf_no2.min():.2f} ppb, peak={surf_no2.max():.2f} ppb | "
        f"Peak Surface OH={surf_oh.max():.3f} ppt"
    )
    print(
        f"Cumulative 24h dry deposition: O3={traj_ddep[-1, spc['O3']]:.4f} ppmV*m, "
        f"NO2={traj_ddep[-1, spc['NO2']]:.4f} ppmV*m"
    )

    # 2. Save height-vs-time curtain plot
    t_hr = np.arange(N_STEPS + 1, dtype=np.float64) * (DT_SEC / 3600.0)
    out_path = OUT_DIR / "column_1d_diurnal.png"
    save_curtain_plot(
        t_hr, zh / 1.0e3, hours, np.asarray(met_seq.pbl) / 1.0e3, traj_conc, spc, out_path
    )
    print(f"Saved curtain plot to {out_path}")

    # 3. End-to-end jax.grad of final surface O3 w.r.t. surface NOx emissions
    o3_idx = spc["O3"]
    no_idx = spc["NO"]
    no2_idx = spc["NO2"]

    def final_surface_o3_from_nox_emis(nox_emis: jax.Array) -> jax.Array:
        emis_mod = met_seq.emis.at[:, no_idx].set(0.90 * nox_emis)
        emis_mod = emis_mod.at[:, no2_idx].set(0.10 * nox_emis)
        ms = dataclasses.replace(met_seq, emis=emis_mod)
        out = run_column_trajectory(
            model.rtab,
            model.ktab,
            state0,
            ms,
            DT_SEC,
            splitting="strang",
            ros3_config=ros3_cfg,
            sparse_pattern=model.sparse_lu,
        )
        return out.conc[-1, 0, o3_idx]

    val_and_grad_fn = jax.jit(jax.value_and_grad(final_surface_o3_from_nox_emis))
    eval_fn = jax.jit(final_surface_o3_from_nox_emis)

    nox_in = jnp.asarray(nox_emis_base, dtype=jnp.float64)
    t0 = time.perf_counter()
    o3_end, grad_ad = val_and_grad_fn(nox_in)
    jax.block_until_ready(grad_ad)
    t_ad_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    o3_end, grad_ad = val_and_grad_fn(nox_in)
    jax.block_until_ready(grad_ad)
    t_ad_run = time.perf_counter() - t0

    grad_ad_val = float(grad_ad)
    assert np.isfinite(grad_ad_val), f"Adjoint gradient is not finite: {grad_ad_val}"

    # Centered finite difference check
    eps = 1.0e-4 * nox_emis_base
    o3_plus = float(eval_fn(jnp.asarray(nox_emis_base + eps, dtype=jnp.float64)))
    o3_minus = float(eval_fn(jnp.asarray(nox_emis_base - eps, dtype=jnp.float64)))
    grad_fd_val = (o3_plus - o3_minus) / (2.0 * eps)
    rel_err = abs(grad_ad_val - grad_fd_val) / max(abs(grad_fd_val), 1.0e-12)

    print("\n=== End-to-End 24-Hour Adjoint Verification ===")
    print(f"Adjoint compile+run={t_ad_compile:.2f}s, cached value_and_grad={t_ad_run:.2f}s")
    print(f"Final surface O3(t=24h)          = {float(o3_end)*1e3:.4f} ppb")
    print(f"d(O3_surf)/d(E_NOx) [jax.grad]   = {grad_ad_val:+.6e} s  (ppb / [ppb/s])")
    print(f"d(O3_surf)/d(E_NOx) [centered FD]= {grad_fd_val:+.6e} s  (eps={eps:.2e} ppmV/s)")
    print(f"Relative error (AD vs FD)        = {rel_err:.3e}")

    assert rel_err < 1.0e-2, f"AD vs FD mismatch too large: rel_err={rel_err:.3e}"
    print("PASS: End-to-end 24h jax.grad is finite and matches centered finite differences.")


if __name__ == "__main__":
    main()
