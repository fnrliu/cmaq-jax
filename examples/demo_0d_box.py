"""0D Box-Model Demo: Diurnal O3/NOx/HOx/PAN, O3 Isopleth (vmap), and Adjoint Sensitivities.

Run:
    .venv/bin/python examples/demo_0d_box.py
"""

from __future__ import annotations

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from cmaq_jax.box import CB6r5Model, run_box_trajectory
from cmaq_jax.photolysis import diurnal_photolysis, midday_photolysis_rates
from cmaq_jax.rates import calc_rconst
from cmaq_jax.solvers.ros3 import ROS3Config, ros3_integrate

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_diurnal_inputs(
    model: CB6r5Model,
    midday_rj: jax.Array,
    n_hours: int = 72,
    dt_min: float = 15.0,
    start_hour: float = 6.0,
):
    n_steps = int(round(n_hours * 60.0 / dt_min))
    hours = start_hour + (np.arange(n_steps) + 0.5) * (dt_min / 60.0)
    temp = jnp.asarray(298.15 - 5.0 * np.cos(2.0 * np.pi * (hours - 3.0) / 24.0))
    pres = jnp.ones((n_steps,), dtype=jnp.float64)
    h2o = jnp.full((n_steps,), 15000.0, dtype=jnp.float64)
    seawater = jnp.zeros((n_steps,), dtype=jnp.float64)
    rj, lsunlight = jax.vmap(diurnal_photolysis, in_axes=(None, 0))(midday_rj, hours)
    het = jnp.zeros((n_steps, len(model.mech.hetero)), dtype=jnp.float64)
    # Prescribed nighttime N2O5 heterogeneous uptake
    het = het.at[:, model.mech.hetero_index["HETERO_N2O5IJ"]].set(5.0e-3)
    return hours, temp, pres, h2o, seawater, lsunlight, rj, het


def demo_diurnal_cycle(model: CB6r5Model, midday_rj: jax.Array) -> None:
    print("\n=== 1. 3-Day Urban Diurnal Cycle ===")
    dt_min = 15.0
    n_hours = 72
    hours, temp, pres, h2o, seawater, lsunlight, rj, het = make_diurnal_inputs(
        model, midday_rj, n_hours=n_hours, dt_min=dt_min, start_hour=6.0
    )
    n_steps = len(hours)
    spc = model.mech.species_index

    y0 = model.make_conc(
        {
            "O3": 0.035,
            "NO": 0.020,
            "NO2": 0.015,
            "CO": 0.500,
            "FORM": 0.005,
            "ALD2": 0.003,
            "PAR": 0.120,
            "OLE": 0.010,
            "ETH": 0.010,
            "TOL": 0.006,
            "XYLMN": 0.005,
            "ISOP": 0.002,
            "H2O2": 0.001,
        }
    )

    # Constant daytime/urban emissions (ppm/min)
    emis = jnp.zeros((n_steps, model.mech.n_species), dtype=jnp.float64)
    emis = emis.at[:, spc["NO"]].set(1.5e-5)
    emis = emis.at[:, spc["PAR"]].set(6.0e-5)
    emis = emis.at[:, spc["OLE"]].set(5.0e-6)
    emis = emis.at[:, spc["ETH"]].set(5.0e-6)
    emis = emis.at[:, spc["FORM"]].set(2.0e-6)
    emis = emis.at[:, spc["ISOP"]].set(3.0e-6)
    emis = emis.at[:, spc["CO"]].set(1.0e-4)

    config = ROS3Config(rtol=1.0e-4, atol=1.0e-9, max_steps=512)
    run_fn = jax.jit(run_box_trajectory, static_argnames=("dt", "config"))

    t0 = time.perf_counter()
    traj = np.asarray(
        run_fn(
            model.rtab, model.ktab, y0, temp, pres, h2o, rj, het, seawater, lsunlight,
            dt=dt_min, config=config, emissions=emis,
        )
    )
    t_compile = time.perf_counter() - t0
    t0 = time.perf_counter()
    traj = np.asarray(
        run_fn(
            model.rtab, model.ktab, y0, temp, pres, h2o, rj, het, seawater, lsunlight,
            dt=dt_min, config=config, emissions=emis,
        )
    )
    t_run = time.perf_counter() - t0

    t_hr = np.arange(n_steps + 1) * (dt_min / 60.0)
    print(f"3-day (288 x 15-min steps): compile+run={t_compile:.2f}s, cached run={t_run*1e3:.1f} ms")
    print(
        f"Peak O3 = {traj[:, spc['O3']].max()*1e3:.1f} ppb, "
        f"Peak OH = {traj[:, spc['OH']].max()*1e6:.2f} ppt, "
        f"Peak PAN = {traj[:, spc['PAN']].max()*1e3:.2f} ppb"
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    axes[0, 0].plot(t_hr, traj[:, spc["O3"]] * 1e3, color="tab:blue", lw=2)
    axes[0, 0].set_ylabel("O3 (ppb)")
    axes[0, 0].set_title("Ozone (O3)")

    axes[0, 1].plot(t_hr, traj[:, spc["NO"]] * 1e3, label="NO", lw=1.8)
    axes[0, 1].plot(t_hr, traj[:, spc["NO2"]] * 1e3, label="NO2", lw=1.8)
    axes[0, 1].plot(t_hr, traj[:, spc["HNO3"]] * 1e3, label="HNO3", lw=1.5, ls="--")
    axes[0, 1].set_ylabel("Concentration (ppb)")
    axes[0, 1].set_title("NOx & HNO3")
    axes[0, 1].legend()

    axes[1, 0].plot(t_hr, traj[:, spc["OH"]] * 1e6, label="OH (ppt)", lw=1.8)
    axes[1, 0].plot(t_hr, traj[:, spc["HO2"]] * 1e6, label="HO2 (ppt)", lw=1.8)
    axes[1, 0].set_ylabel("Concentration (ppt)")
    axes[1, 0].set_xlabel("Elapsed time (hours, starts 06:00)")
    axes[1, 0].set_title("HOx Radicals")
    axes[1, 0].legend()

    axes[1, 1].plot(t_hr, traj[:, spc["PAN"]] * 1e3, label="PAN", lw=1.8)
    axes[1, 1].plot(t_hr, traj[:, spc["FORM"]] * 1e3, label="FORM", lw=1.8)
    axes[1, 1].set_ylabel("Concentration (ppb)")
    axes[1, 1].set_xlabel("Elapsed time (hours, starts 06:00)")
    axes[1, 1].set_title("PAN & Formaldehyde")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("CB6r5-JAX: 3-Day Urban Box Model Simulation", fontsize=13)
    fig.tight_layout()
    out_path = OUT_DIR / "diurnal_urban_3day.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def demo_o3_isopleth(model: CB6r5Model, midday_rj: jax.Array) -> None:
    print("\n=== 2. O3 Isopleth (12x12 = 144 boxes via vmap) + Exact Regime Gradient ===")
    dt_min = 60.0
    n_hours = 12  # 06:00 to 18:00 daytime photochemical production
    hours, temp, pres, h2o, seawater, lsunlight, rj, het = make_diurnal_inputs(
        model, midday_rj, n_hours=n_hours, dt_min=dt_min, start_hour=6.0
    )
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    config = ROS3Config(rtol=1.0e-3, atol=1.0e-8, max_steps=128)

    base_y0 = model.make_conc({"O3": 0.030, "CO": 0.300, "H2O2": 0.001})

    def peak_o3_for_nox_voc(nox_ppb: jax.Array, voc_scale: jax.Array) -> jax.Array:
        nox_ppm = nox_ppb * 1.0e-3
        y = base_y0
        y = y.at[spc["NO"]].set(0.7 * nox_ppm)
        y = y.at[spc["NO2"]].set(0.3 * nox_ppm)
        # Standard urban VOC mix scaled by `voc_scale` (1.0 ≈ 200 ppbC)
        y = y.at[spc["PAR"]].set(0.120 * voc_scale)
        y = y.at[spc["OLE"]].set(0.012 * voc_scale)
        y = y.at[spc["ETH"]].set(0.012 * voc_scale)
        y = y.at[spc["TOL"]].set(0.008 * voc_scale)
        y = y.at[spc["XYLMN"]].set(0.006 * voc_scale)
        y = y.at[spc["FORM"]].set(0.006 * voc_scale)
        y = y.at[spc["ALD2"]].set(0.004 * voc_scale)
        y = y.at[spc["ISOP"]].set(0.002 * voc_scale)

        traj = run_box_trajectory(
            model.rtab, model.ktab, y, temp, pres, h2o, rj, het, seawater, lsunlight,
            dt=dt_min, config=config,
        )
        return jnp.max(traj[:, o3_idx]) * 1.0e3  # peak O3 in ppb

    nox_vals = jnp.linspace(1.0, 80.0, 12)
    voc_vals = jnp.linspace(0.2, 3.0, 12)
    NOx_g, VOC_g = jnp.meshgrid(nox_vals, voc_vals, indexing="ij")

    eval_grid = jax.jit(
        jax.vmap(
            jax.value_and_grad(peak_o3_for_nox_voc, argnums=(0, 1)),
            in_axes=(0, 0),
        )
    )
    t0 = time.perf_counter()
    peak_o3_flat, (dO3_dNOx_flat, dO3_dVOC_flat) = eval_grid(NOx_g.ravel(), VOC_g.ravel())
    jax.block_until_ready(peak_o3_flat)
    elapsed = time.perf_counter() - t0
    print(f"144-box O3 isopleth + exact (dO3/dNOx, dO3/dVOC) gradients in {elapsed:.2f}s")

    peak_o3 = np.asarray(peak_o3_flat).reshape(NOx_g.shape)
    dO3_dNOx = np.asarray(dO3_dNOx_flat).reshape(NOx_g.shape)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    cs1 = ax1.contourf(np.asarray(voc_vals), np.asarray(nox_vals), peak_o3, levels=16, cmap="viridis")
    ax1.contour(np.asarray(voc_vals), np.asarray(nox_vals), dO3_dNOx, levels=[0.0], colors="white", linewidths=2)
    fig.colorbar(cs1, ax=ax1, label="Peak O3 (ppb)")
    ax1.set_xlabel("VOC scale factor (1.0 ≈ urban base)")
    ax1.set_ylabel("Initial NOx (ppb)")
    ax1.set_title("Peak O3 Isopleth (white line: ∂O3/∂NOx = 0)")

    vmax = np.percentile(np.abs(dO3_dNOx), 95)
    cs2 = ax2.contourf(
        np.asarray(voc_vals), np.asarray(nox_vals), dO3_dNOx,
        levels=np.linspace(-vmax, vmax, 21), cmap="RdBu_r", extend="both",
    )
    ax2.contour(np.asarray(voc_vals), np.asarray(nox_vals), dO3_dNOx, levels=[0.0], colors="black", linewidths=1.5)
    fig.colorbar(cs2, ax=ax2, label="∂(Peak O3) / ∂NOx (ppb / ppb)")
    ax2.set_xlabel("VOC scale factor")
    ax2.set_ylabel("Initial NOx (ppb)")
    ax2.set_title("Exact Adjoint Sensitivity ∂O3/∂NOx (Red=NOx-limited, Blue=VOC-limited)")

    fig.tight_layout()
    out_path = OUT_DIR / "o3_isopleth_and_sensitivity.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def demo_rate_sensitivity_ranking(model: CB6r5Model, midday_rj: jax.Array) -> None:
    print("\n=== 3. Adjoint Rate-Constant Sensitivity Ranking (All 361 Reactions in 1 Pass) ===")
    spc = model.mech.species_index
    o3_idx = spc["O3"]
    y0 = model.make_conc(
        {
            "O3": 0.035,
            "NO": 0.025,
            "NO2": 0.015,
            "CO": 0.600,
            "FORM": 0.006,
            "ALD2": 0.004,
            "PAR": 0.140,
            "OLE": 0.012,
            "ETH": 0.012,
            "TOL": 0.008,
            "XYLMN": 0.006,
            "ISOP": 0.003,
            "H2O2": 0.001,
        }
    )
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    rki0 = calc_rconst(model.rtab, 298.15, 1.0, 15000.0, midday_rj, het, 0.0, True)
    config = ROS3Config(rtol=1.0e-5, atol=1.0e-10, max_steps=512)

    # Integrate 2 hours at midday and differentiate O3_final w.r.t. all 361 rate constants
    def o3_after_2h(scale_factors: jax.Array) -> jax.Array:
        k_scaled = rki0 * scale_factors
        y_end, _ = ros3_integrate(model.ktab, y0, k_scaled, 120.0, config=config)
        return y_end[o3_idx]

    ones = jnp.ones((model.mech.n_reactions,), dtype=jnp.float64)
    o3_val, dO3_dscale = jax.jit(jax.value_and_grad(o3_after_2h))(ones)
    # Normalized elasticity: (k_i / O3) * dO3/dk_i = (1 / O3) * dO3/d(scale_i)
    norm_sens = np.asarray(dO3_dscale / o3_val)

    order = np.argsort(np.abs(norm_sens))[::-1][:15]
    print(f"O3 after 2h midday = {float(o3_val)*1e3:.2f} ppb. Top 15 reactions by |∂ln(O3)/∂ln(k_i)|:")
    labels = []
    vals = []
    for idx in order:
        rxn = model.mech.reactions[idx]
        lhs = " + ".join(rxn.reactants + rxn.const_reactants)
        tag = f"<{rxn.label}> {lhs}"
        labels.append(tag)
        vals.append(norm_sens[idx])
        print(f"  {tag:36s} : {norm_sens[idx]:+.4f}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["tab:red" if v > 0 else "tab:blue" for v in vals[::-1]]
    ax.barh(labels[::-1], vals[::-1], color=colors)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Normalized Sensitivity  ∂ln(O3) / ∂ln(k_i)")
    ax.set_title("CB6r5-JAX: Top 15 Reactions Controlling 2-Hour Midday O3 (Single Adjoint Pass)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out_path = OUT_DIR / "rate_sensitivity_top15.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    model = CB6r5Model.from_def()
    midday_rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
    demo_diurnal_cycle(model, midday_rj)
    demo_o3_isopleth(model, midday_rj)
    demo_rate_sensitivity_ranking(model, midday_rj)
