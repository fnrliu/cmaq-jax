# 3D Adjoint & 2nd-Order Sensitivity Workflows (Atlanta `O3`, `12SE1`)

This document presents end-to-end 3D receptor sensitivity results for **CMAQ-JAX (`cmaq-jax` v1.1.1)** on the EPA Southeast US (`12SE1`, `35 × 80 × 100` = `280,000` cells at `12 km`, `cb6r5_ae7_aq`, `ROS3`, `fp64`) benchmark, measured on one NVIDIA GH200 (commit `f49d2be`), along with matched workflows for 2nd-order Hessian-vector products (`HVP`) and production AD verification.

---

## 1. 23-Hour Atlanta Afternoon Surface `O3` Spatial Adjoint Footprint

A single reverse-mode adjoint pass computes the exact gradient of Atlanta afternoon surface `O3` (`5 × 5` receptor box centered at `(iy=39, ix=30)`, ~`60 × 60 km`, averaged over `15:00–23:00 UTC` / `11:00–19:00 EDT`) with respect to **every grid cell, hour, and emission species** (`23 × 80 × 100 × 10 = 1,840,000` emission controls simultaneously).

- **Configuration:** [`configs/12se1_atlanta_o3_adjoint.yaml`](../configs/12se1_atlanta_o3_adjoint.yaml) (`start_hour: 0`, `hours: 23`, `objective_hours: "15:23"`, `chem_solver: ros3`, `precision: fp64`, CMAQ v6.0 ISORROPIA (`isorropia_reverse_bugfix: false`, `isorropia_p13: cmaq`, `isorropia_reverse: cmaq`), `sfc_hono: true`; `aqchem_smooth_ph` and `volinorg_stop_grad_coarse_rev` are left at `auto`, which resolves to `true` in adjoint mode)
- **Initial State:** Integrated continuously from the hour-0 benchmark initial condition (`start_hour=0`) so the afternoon chemical state is physically matched to the 48-hour forward trajectory.
- **Hardware & Cost (v1.1.1, `ROS3`, 23 h, one NVIDIA GH200, `fp64`):** `6567 s` (`109.5 min`) total (`681 s` / `11.3 min` forward + `5886 s` / `98.1 min` reverse across 23 hours), `43.8 GB` peak GPU memory (`43.84 GB`), `0` unfinished `ROS3` cells (max `15` of `128` steps).
- **Receptor Objective:** `45.03 ppbV` (`45.0307 ppbV`) mean afternoon surface `O3`.
- **Machine-Readable Summaries:** [`docs/results/v1.1.1/run_summary_gh200_adjoint_23h.json`](results/v1.1.1/run_summary_gh200_adjoint_23h.json), [`docs/results/v1.1.1/adjoint_fd_check_gh200_23h.json`](results/v1.1.1/adjoint_fd_check_gh200_23h.json).

### 23-Hour Domain-Integrated Emission Sensitivities ($\sum_{h,y,x} \partial \mathrm{O}_3 / \partial u_{h,y,x,s}$)

| Control Emission Species | 23-Hour Domain-Integrated Sensitivity `[ppbV / 100% E]` | Spatial & Temporal Notes |
| :--- | ---: | :--- |
| `NO` | `+5.6604` | Positive upwind corridor (up to `+0.396 ppb/cell`), offset by negative response in downtown Atlanta (`-0.376 ppb/cell`) and late-afternoon hours (`H20–H22`). |
| `ISOP` | `+2.4855` | Positive across the Atlanta box and surroundings (up to `+0.166 ppb/cell`), almost entirely in daytime hours (`H11–H22`). |
| `NO2` | `+1.0125` | Positive across the Atlanta box and upwind corridor to the east (up to `+0.070 ppb/cell`; positive in every hour `H0–H22`). |
| `OLE` | `+0.1955` | Concentrated in and just east of the Atlanta box (up to `+0.013 ppb/cell`). |
| `XYLMN` | `+0.1169` | Concentrated in the Atlanta box (up to `+0.013 ppb/cell`). |
| `FORM` | `+0.0411` | Concentrated in the Atlanta box (up to `+0.005 ppb/cell`). |
| `TOL` | `+0.0224` | Concentrated in the Atlanta box (up to `+0.003 ppb/cell`). |
| `TERP` | `-0.0171` | Dual-sign: positive in the Atlanta box (up to `+0.015 ppb/cell`) and afternoon hours (`H18–H22`), negative upwind to the east (`-0.003 ppb/cell` min) and during `H0–H16`. |
| `SO2` | `-0.0092` | Negative at localized cells in Atlanta (`-0.0025 ppb/cell`), Plant Scherer (`-0.0015 ppb/cell`), and near Augusta (`-0.0009 ppb/cell`). |
| `NH3` | `+0.0037` | Very small and has changed between versions; not interpreted here. |

### Check Against Forward Runs (v1.1.1, 23 h, `ROS3`, one NVIDIA GH200)

The 23-hour adjoint objective (`45.0307 ppbV`) matches the unperturbed 23-hour forward baseline (`45.0307 ppbV`, relative difference `7.7e-8`). Domain-integrated adjoint sensitivities match central differences from perturbed 23-hour forward runs:

| Perturbation | Adjoint (`ppbV / 100% E`) | Forward central difference (`ppbV / 100% E`) | Relative difference |
| :--- | ---: | ---: | ---: |
| `NOx` (`NO` + `NO2`), `±5%` | `6.6729` | `6.6795` | `0.10%` |
| `ISOP`, `±10%` | `2.4855` | `2.4873` | `0.07%` |

### Spatial Footprints Across 10 Precursor Species

![23-Hour Atlanta O3 Spatial Adjoint Footprints (v1.1.1, GH200)](results/v1.1.1/atlanta_adjoint_maps.png)

### Diurnal Timing, 10-Species Totals & Upwind `NO` Centroid

![23-Hour Atlanta O3 Adjoint Timing and Upwind Centroid (v1.1.1, GH200)](results/v1.1.1/atlanta_adjoint_timing.png)

### Reproducing the 23-Hour Adjoint Run

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python scripts/run_12se1_gpu.py \
  --config configs/12se1_atlanta_o3_adjoint.yaml
```

*(Leave `XLA_PYTHON_CLIENT_PREALLOCATE` on for adjoint and HVP runs so JAX claims GPU memory as one block.)*

---

## 2. Matched Afternoon 2nd-Order HVP (`H · v_NOx`) & Nonlinear Sweep Workflow

When running a shorter afternoon sensitivity window (`start_hour: 15`, `hours: 8`), always initialize from a **matched `float64` forward restart checkpoint** (`restart_hour_0015.npz`) produced with identical physics (CMAQ v6.0 ISORROPIA (`isorropia_reverse_bugfix: false`), `sfc_hono: true`) rather than pairing hour-0 initial concentrations with hour-15 meteorology.

CMAQ-JAX provides:
- **Config:** [`configs/12se1_atlanta_o3_hvp.yaml`](../configs/12se1_atlanta_o3_hvp.yaml) (`mode: hvp`, `precision: fp64`, `start_hour: 15`, `hours: 8`, `resume_from: ./outputs/fwd_spinup_15h/restart_hour_0015.npz`, `sfc_hono: true`, `tangent_weights: "NO:1.0,NO2:1.0"`).
- **Brute-force nonlinear validator:** [`scripts/verify_hvp_bruteforce_sweep.py`](../scripts/verify_hvp_bruteforce_sweep.py) (evaluates direct forward runs across NOₓ and ISOP emission scalings from the same `restart_hour_0015.npz` to compare 1st-order tangent vs. 2nd-order HVP quadratic predictions). Unlike the main scripts, this validator takes command-line flags rather than a YAML config, so its physics and solver flags must be kept consistent by hand with the HVP config; the sample runscript below does this.
- **End-to-end sample runscript:** [`scripts/run_atlanta_hvp_matched.sh`](../scripts/run_atlanta_hvp_matched.sh):

```bash
BUNDLE_DIR=./data/bundle_12se1_48h OUT_ROOT=./outputs \
  bash scripts/run_atlanta_hvp_matched.sh
```

`BUNDLE_DIR` must be a current (v3) bundle: one built by today's preprocessor, or the shared `bundle_12se1_48h_v3` (its `BUNDLE_MANIFEST.txt` says `Marine DMS (MGEMIS) : True`). Rebuild an older bundle at that path before running.

The runner also emits a prominent warning (and sets `"ic_start_hour_mismatch": true` in `run_summary.json`) whenever `start_hour > 0` is set without `restart.resume_from`.

### 8-Hour HVP Results (v1.1.1, `ROS3`, one NVIDIA GH200)

Measured with `cmaq-jax` v1.1.1 (commit `f49d2be`) on one NVIDIA GH200 (`ROS3`, `fp64`, 8 hours `15:23 UTC` from the matched hour-15 restart, `guardrails.max_vram_gb: 72`):

- **Cost:** `5732 s` (`95.5 min`), `68.4 GB` peak GPU memory, `0` unfinished `ROS3` cells (max `11` of `128` steps).
- **Independent cross-check (`DDM` and `HDDM`, same 8-hour `NOx` direction):** 8-hour `DDM` (`494 s`, `18.2 GB` peak) and 8-hour `HDDM` (`972 s`, `26.9 GB` peak) agree with HVP to `1.1e-8` on the objective (`45.0307 ppb`), `2.7e-7` on the first-order directional derivative (`3.0235 ppb`), and `1.3e-8` on the second-order curvature (`-3.6438 ppb`).
- **Summaries:** [HVP run summary](results/v1.1.1/run_summary_gh200_hvp_8h.json), [brute-force sweep](results/v1.1.1/sweep_results_gh200_hvp_8h.json), [DDM summary](results/v1.1.1/run_summary_gh200_ddm_8h.json), [HDDM summary](results/v1.1.1/run_summary_gh200_hddm_8h.json), [cross-check](results/v1.1.1/sensitivity_crosscheck_gh200_8h.json).

![8-Hour Atlanta O3 HVP along NOx and Sweep Check (v1.1.1, GH200)](results/v1.1.1/atlanta_hvp_nox.png)

Comparison of forward runs against the first-order (`Gradient only`) and second-order (`Gradient + HVP`) predictions from the baseline (`45.031 ppb`), across domain-wide `NOx` changes:

| `NOx` change | `O3` change, forward run | Gradient only | Gradient + HVP |
| :--- | ---: | ---: | ---: |
| −75% | −3.588 ppb | −2.268 | −3.292 |
| −50% | −2.042 ppb | −1.512 | −1.967 |
| −30% | −1.084 ppb | −0.907 | −1.071 |
| −15% | −0.495 ppb | −0.454 | −0.495 |
| +15% | +0.416 ppb | +0.454 | +0.413 |
| +30% | +0.761 ppb | +0.907 | +0.743 |
| +50% | +1.119 ppb | +1.512 | +1.056 |

- **Cross-species isoprene check:** at current emissions, the 8-hour `O3` sensitivity to isoprene is `1.706 ppb` (`1.7058 ppb`). With half the `NOx` (`-50%`), the HVP predicts an isoprene sensitivity of `0.866 ppb` (`1.7058 - 0.5 × 1.6796 = 0.8660 ppb`), compared with `0.844 ppb` (`0.8444 ppb`) from forward finite differences (`±10%` isoprene at `0.5× NOx`).
- **Scope of the HVP direction:** this HVP is along all `NOx` (`NO` + `NO2`) only, so it gives how each species' sensitivity changes with `NOx`, and does not give isoprene with isoprene or any other non-`NOx` pair.

---

## 3. Production AD Verification & Coarse-Mode Reverse-ISORROPIA Audit

In production sensitivity modes (`adjoint`, `ddm`, `hddm`, `hvp`), `run_12se1_gpu.py` defaults to `volinorg_stop_grad_coarse_rev: auto` (`True`), which stops gradients through coarse-mode reverse-ISORROPIA gas and `H+` outputs while keeping forward concentrations bit-for-bit identical.

In the 2-hour `ROS3` verification run on one NVIDIA GH200 (`cmaq-jax` v1.1.1, commit `f49d2be`, `fp64`, hours `16–18`, `o3_pm25` objective over `NO`, `NO2`, `SO2`, `NH3`; [verification JSON](results/v1.1.1/sensitivity_verification_gh200_2h.json)), the total first-order adjoint is `0.2753` with the coarse-mode gradient stop enabled (`volinorg_stop_grad_coarse_rev: true`) and `0.2742` from centered finite differences (`fd_eps = 1e-4`), versus `1.1e11` without the stop (`volinorg_stop_grad_coarse_rev: false`).

`scripts/verify_12se1_sensitivities.py` exercises the exact same production default (`volinorg_stop_grad_coarse_rev: auto` → `True`) and provides `compare_coarse_rev_stop_grad: true` to quantify the sensitivity impact side by side against centered forward finite differences (for example, at a coastal receptor for `pm25`, `HNO3`, or `NH3`):

```yaml
# configs/verify_coastal_hno3.yaml
shared:
  bundle_dir: ./data/bundle_12se1_48h
  cache_dir: ./outputs/xla_cache
verify:
  output_dir: ./outputs/verify_coastal_hno3
  start_hour: 15
  hours: 2
  resume_from: ./outputs/fwd_spinup_15h/restart_hour_0015.npz
  sfc_hono: true
  receptor_y: 26
  receptor_x: 45
  receptor_radius: 1
  objective: species
  objective_species: HNO3
  ctrl_species: ["NO", "NO2", "SO2", "NH3"]
  compare_coarse_rev_stop_grad: true   # True vs. False vs. centered FD
```
```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python scripts/verify_12se1_sensitivities.py configs/verify_coastal_hno3.yaml
```
