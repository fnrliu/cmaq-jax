# 3D Adjoint & 2nd-Order Sensitivity Workflows (Atlanta `O3`, `12SE1`)

This document presents end-to-end 3D receptor sensitivity results for **CMAQ-JAX (`cmaq-jax`)** on the EPA Southeast US (`12SE1`, `35 × 80 × 100` = `280,000` cells at `12 km`, `cb6r5_ae7_aq`) benchmark, along with consistent, physically matched workflows for 2nd-order Hessian-vector products (`HVP`) and production AD verification.

---

## 1. 23-Hour Atlanta Afternoon Surface `O3` Spatial Adjoint Footprint

A single reverse-mode adjoint pass computes the exact gradient of Atlanta afternoon surface `O3` (`5 × 5` receptor box centered at `(iy=39, ix=30)`, ~`60 × 60 km`, averaged over `15:00–23:00 UTC` / `11:00–19:00 EDT`) with respect to **every grid cell, hour, and emission species** (`23 × 80 × 100 × 10 = 1,840,000` emission controls simultaneously).

- **Configuration:** [`configs/12se1_atlanta_o3_adjoint.yaml`](../configs/12se1_atlanta_o3_adjoint.yaml) (`start_hour: 0`, `hours: 23`, `objective_hours: "15:23"`, `precision: fp64`, `isorropia_calcm8: cmaq`, `isorropia_reverse_activity: cmaq`, `sfc_hono: true`; `aqchem_smooth_ph` and `volinorg_stop_grad_coarse_rev` are left at `auto`, which resolves to `true` in adjoint mode)
- **Initial State:** Integrated continuously from the hour-0 benchmark initial condition (`start_hour=0`) so the afternoon chemical state is physically matched to the 48-hour forward trajectory.
- **Hardware & Cost (NVIDIA H100 NVL, pure `fp64`):** `125.0 min` total (`7500.8 s`: `14.8 min` forward + `110.2 min` reverse across 23 hours), `57.55 GB` peak VRAM.
- **Receptor Objective:** `45.44 ppbV` mean afternoon surface `O3`.
- **Machine-Readable Summary:** [`docs/results/run_summary_adj_23h_atlanta.json`](results/run_summary_adj_23h_atlanta.json)

### 23-Hour Domain-Integrated Emission Sensitivities ($\sum_{h,y,x} \partial \mathrm{O}_3 / \partial u_{h,y,x,s}$)

| Control Emission Species | 23-Hour Domain-Integrated Sensitivity `[ppbV / 100% E]` | Physical Interpretation |
| :--- | ---: | :--- |
| `NO` | `+5.800` | Dominant positive upwind corridor (`+0.395 ppb/cell`), offset by downtown titration (`-0.355 ppb/cell`) and late-afternoon titration (`H20–H22`). |
| `ISOP` | `+2.545` | Strong Southeast biogenic forest footprint feeding midday photochemistry. |
| `NO2` | `+1.026` | Positive across Metro Atlanta and the I-20 east upwind corridor. |
| `OLE` | `+0.198` | Tight urban-core anthropogenic VOC footprint. |
| `XYLMN` | `+0.120` | Tight urban-core aromatic VOC footprint. |
| `FORM` | `+0.042` | Direct urban radical source (`HOx`). |
| `TOL` | `+0.023` | Urban aromatic precursor. |
| `TERP` | `-0.018` | Dual-sign: positive urban daytime (`+0.014 ppb/cell`), negative upwind nighttime (`NO3` sink). |
| `NH3` | `+0.012` | Cross-phase inorganic aerosol–gas coupling (`AERO7`/`ISORROPIA`). |
| `SO2` | `-0.008` | Cross-phase aerosol–heterogeneous coupling pinpointing Atlanta, Plant Scherer, Augusta, and Savannah. |

### Spatial Footprints Across 10 Precursor Species

![23-Hour Atlanta O3 Spatial Adjoint Footprints](results/atlanta_23h_spatial_maps.png)

### Diurnal Chemistry, 10-Species Attribution & 23-Hour Upwind Plume

![23-Hour Atlanta O3 Diurnal Chemistry and Upwind Plume](results/atlanta_23h_diurnal_and_plume.png)

### Reproducing the 23-Hour Adjoint Run

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_atlanta_o3_adjoint.yaml
```

---

## 2. Matched Afternoon 2nd-Order HVP (`H · v_NOx`) & Nonlinear Sweep Workflow

When running a shorter afternoon sensitivity window (`start_hour: 15`, `hours: 8`), always initialize from a **matched `float64` forward restart checkpoint** (`restart_hour_0015.npz`) produced with identical physics (`isorropia_calcm8: cmaq`, `isorropia_reverse_activity: cmaq`, `sfc_hono: true`) rather than pairing hour-0 initial concentrations with hour-15 meteorology.

CMAQ-JAX provides:
- **Config:** [`configs/12se1_atlanta_o3_hvp.yaml`](../configs/12se1_atlanta_o3_hvp.yaml) (`mode: hvp`, `precision: fp64`, `start_hour: 15`, `hours: 8`, `resume_from: ./outputs/fwd_spinup_15h/restart_hour_0015.npz`, `sfc_hono: true`, `tangent_weights: "NO:1.0,NO2:1.0"`).
- **Brute-force nonlinear validator:** [`scripts/verify_hvp_bruteforce_sweep.py`](../scripts/verify_hvp_bruteforce_sweep.py) (evaluates direct forward runs across NOₓ and ISOP emission scalings from the same `restart_hour_0015.npz` to compare 1st-order tangent vs. 2nd-order HVP quadratic predictions). Unlike the main scripts, this validator takes command-line flags rather than a YAML config, so its physics and solver flags must be kept consistent by hand with the HVP config; the sample runscript below does this.
- **End-to-end sample runscript:** [`scripts/run_atlanta_hvp_matched.sh`](../scripts/run_atlanta_hvp_matched.sh):

```bash
BUNDLE_DIR=./data/bundle_12se1_48h OUT_ROOT=./outputs \
  bash scripts/run_atlanta_hvp_matched.sh
```

The runner also emits a prominent warning (and sets `"ic_start_hour_mismatch": true` in `run_summary.json`) whenever `start_hour > 0` is set without `restart.resume_from`.

---

## 3. Production AD Verification & Coarse-Mode Reverse-ISORROPIA Audit

In production sensitivity modes (`adjoint`, `ddm`, `hddm`, `hvp`), `run_12se1_gpu.py` defaults to `volinorg_stop_grad_coarse_rev: auto` (`True`), which stops gradients through coarse-mode reverse-ISORROPIA gas and `H+` outputs while keeping forward concentrations bit-for-bit identical.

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
  isorropia_calcm8: cmaq
  isorropia_reverse_activity: cmaq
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
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/verify_12se1_sensitivities.py configs/verify_coastal_hno3.yaml
```
