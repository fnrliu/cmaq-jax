# 48-Hour `12SE1` Benchmark Evaluation vs. EPA CMAQ v6.0

This document records the end-to-end 3D parity and GPU performance results of **CMAQ-JAX (`cmaq-jax`)** against official **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`CB6r5_AE7_AQ`) on the 48-hour Southeast US (`12SE1`) benchmark.

> **Validation Scope & Ongoing Testing:** These results cover the official 2-day summer `12SE1` benchmark (`2022-07-01` to `2022-07-03`) alongside automated unit, AD, and mass-conservation tests (and module-level Fortran parity harnesses against untouched EPA CMAQ v6.0, several of them in [`tools/`](../tools/)). **Additional testing is actively underway** for other seasons (e.g., winter nitrate regimes), multi-week simulations, additional domains, alternative mechanisms (`CRACMM2`/`CRACMM3`), and multi-GPU HPC runs.

---

## Current Speed (v1.1)

48-hour `12SE1` forward runs on the v3 bundle, `fp64`, one GPU (Google Colab). The A100 `EBI` row is v1.1.1 (commit `7dd1ac6`, measured 27 December 2026, with the updated `grid.npz` for photolysis albedo and OMI maps). The A100 `ROS3` and L4 `EBI` rows were measured with v1.1.0 (25 December 2026) and were not re-run with v1.1.1. Averages are over hours 2 to 48, so they leave out compilation, and include hourly output.

| GPU | Solver | Version | Chemistry chunk | Mean, s per model hour (range) | Before v1.1 | Speedup | 48-h total, with compilation | Peak GPU memory |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA A100 (40 GB) | `EBI` | v1.1.1 | 8192 | **16.2** (11.4–22.2) | 29 | 1.8x | 17.0 min | 13.0 GB |
| NVIDIA A100 (40 GB) | `ROS3` | v1.1.0 | 6144 | **29.6** (24.9–34.9) | 46 | 1.6x | 27.1 min | 13.4 GB |
| NVIDIA L4 (24 GB) | `EBI` | v1.1.0 | 4096 | **61.5** (51.1–76.9) | 126 | 2.0x | 53.0 min | 12.3 GB |

- **How the runs were set up:** `chem_sort: step_count`, with the chunk sizes above set by hand. With `chem_chunk_size: auto`, v1.1 picks sizes close to these (`7616`, `7616` and `4160`). In a one-step test, all sizes near the best one were within a few percent of it.
- **Before v1.1:** the A100 values are from earlier runs on an 80 GB A100 and come from before the last physics updates, so those speedups are approximate.
- **CMAQ for comparison:** EPA's reference run used `EBI` on 32 CPU processes and took 15.6 s per model hour (from its log files). The CPU model isn't recorded there. Compare it with the `EBI` rows only.
- **Not measured with v1.1.1:** the 48-hour `ROS3` run (the `ROS3` numbers here are from v1.1.0); the L4 run (also v1.1.0); H100, H200, GH200 and B200 GPUs; full-domain adjoint runs longer than 2 hours; and full-domain `DDM`, `HDDM` and `HVP` on a GPU (`DDM`, `HDDM` and `HVP` were checked on small grids only).

### What made it faster

| Change | What it does |
| :--- | :--- |
| Larger chemistry chunks | `chem_chunk_size: auto` gives forward runs 72 cells per GPU core block (SM), up from 18. `ROS3` on GPUs with slow `float64`, such as the L4, uses 26. |
| Sorting cells (`chem_sort: step_count`) | Cells that need a similar number of solver steps share a chunk, so easy cells don't wait for hard ones. |
| ISORROPIA rescue solver | The few cells that need the slower backup solver no longer run all of its stages. The batch stops when every cell has converged. |
| ISORROPIA reverse quadratic (v1.1.1) | `isorropia_reverse: cmaq` solves the sulfate-poor reverse `H+` quadratic in closed form instead of a Newton loop. This made the aerosol step about 1.5x faster in a CPU test; its effect on the GPU was not measured separately. The whole v1.1.1 run averaged 16.2 s/hr against 17.0 for v1.1.0. |

### Do the results change?

Not from the speed changes (chunks, sorting, rescue early stop), apart from rounding. The physics parity updates in v1.1.1 do change concentrations slightly (see [48-Hour Accuracy (v1.1)](#48-hour-accuracy-v11)).

- **48-hour runs (speed changes):** normalized mean biases against CMAQ on the L4 and A100 in v1.1.0 differed by at most 0.002 percentage points from a run of the code before the speed changes on a different GPU (GH200).
- **Winter-like test:** with air down to about -25 °C at the surface and extra ammonia and nitric acid, the aerosol step gave bit-identical results on a CPU. The rescue solver ran more than 22,000 times in this test.
- **Gradients:** adjoint gradients through chemistry and aerosols, tested on 3,200 cells in July and winter-like conditions, match to about 1 part in 10^17, with and without sorting.

---

## 48-Hour Accuracy (v1.1)

Compared with EPA's CMAQ v6.0 reference run for all 48 hours. The `EBI` run is v1.1.1 (commit `7dd1ac6`, 27 December 2026) on one A100 40 GB with the v3 bundle (updated `grid.npz`), `fp64` and the default settings that reproduce CMAQ v6.0. The `EBI` run uses the same chemistry solver as EPA's run, so it is the main comparison. The `ROS3` column is from v1.1.0 (not measured with v1.1.1).

- **NMB:** normalized mean bias. **NME:** normalized mean error. Surface values cover every hour and grid cell; deposition is the 48-hour total.
- **0** non-finite values in either run.

| Output | Species | CMAQ mean | CMAQ-JAX mean (`EBI`, v1.1.1) | NMB (`EBI`, v1.1.1) | NME (`EBI`, v1.1.1) | R² (`EBI`, v1.1.1) | NMB (`ROS3`, v1.1.0) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Surface gas** (ppbV) | `O3` | 29.56 | 29.58 | +0.08% | 0.09% | 1.0000 | +0.94% |
|  | `NO2` | 0.869 | 0.869 | -0.06% | 0.35% | 0.9999 | -1.61% |
|  | `NO` | 0.0563 | 0.0560 | -0.71% | 1.14% | 0.9978 | -11.07% |
|  | `SO2` | 0.0512 | 0.0512 | +0.05% | 0.40% | 0.9997 | +0.23% |
|  | `CO` | 84.03 | 84.03 | 0.00% | 0.01% | 1.0000 | -0.54% |
|  | `ISOP` | 1.205 | 1.204 | -0.06% | 0.09% | 1.0000 | -3.07% |
|  | `FORM` | 1.272 | 1.274 | +0.16% | 0.26% | 1.0000 | +1.01% |
|  | `PAN` | 0.0547 | 0.0550 | +0.62% | 0.75% | 0.9999 | -1.10% |
|  | `H2O2` | 1.052 | 1.053 | +0.04% | 0.09% | 1.0000 | +0.14% |
|  | `NH3` | 1.186 | 1.187 | +0.07% | 0.10% | 1.0000 | -0.34% |
|  | `HNO3` | 0.125 | 0.125 | +0.26% | 0.45% | 0.9999 | -0.87% |
|  | `HCL` | 0.0961 | 0.0962 | +0.19% | 1.15% | 0.9959 | -0.79% |
|  | `ETH` | 0.596 | 0.595 | -0.01% | 0.02% | 1.0000 | -3.09% |
|  | `TOL` | 0.0495 | 0.0495 | -0.01% | 0.08% | 1.0000 | -2.13% |
| **Surface aerosol** (µg/m³) | `PM25_TOT` | 3.258 | 3.258 | +0.01% | 0.13% | 1.0000 | -0.79% |
|  | `PM25_SO4` | 0.451 | 0.451 | -0.01% | 0.13% | 0.9999 | -0.03% |
|  | `PM25_NO3` | 0.152 | 0.152 | +0.09% | 0.44% | 0.9998 | -3.43% |
|  | `PM25_NH4` | 0.0518 | 0.0517 | -0.24% | 0.52% | 0.9995 | -2.73% |
|  | `PM25_OM` | 1.651 | 1.652 | +0.05% | 0.13% | 1.0000 | -0.57% |
|  | `PM25_EC` | 0.0642 | 0.0642 | -0.03% | 0.09% | 1.0000 | -1.58% |
|  | `PM25_CL` | 0.183 | 0.183 | -0.09% | 0.37% | 1.0000 | -1.01% |
|  | `PM10_TOT` | 8.912 | 8.913 | +0.01% | 0.18% | 1.0000 | -0.25% |
| **Wet deposition** (kg/ha) | `H2O2` | 0.0836 | 0.0836 | -0.07% | 0.21% | 1.0000 | -0.61% |
|  | `HNO3` | 4.87e-08 | 4.94e-08 | +1.39% | 2.87% | 0.9947 | +1.65% |
|  | `ASO4J` | 0.0191 | 0.0191 | +0.03% | 0.10% | 1.0000 | +0.05% |
|  | `ANO3J` | 0.0478 | 0.0485 | +1.36% | 1.95% | 0.9990 | -0.36% |
|  | `ANH4J` | 0.0153 | 0.0153 | -0.02% | 0.36% | 1.0000 | -1.77% |
|  | `HPLUS` (mm mol/L) | 0.000111 | 0.000114 | +2.12% | 2.71% | 0.9986 | +2.27% |
| **Dry deposition** (kg/ha) | `O3` | 0.414 | 0.415 | +0.14% | 0.14% | 1.0000 | +0.93% |
|  | `NO2` | 0.00355 | 0.00355 | +0.05% | 0.16% | 1.0000 | -1.28% |
|  | `HNO3` | 0.0173 | 0.0173 | +0.36% | 0.38% | 1.0000 | -2.87% |
|  | `H2O2` | 0.0678 | 0.0679 | +0.11% | 0.11% | 1.0000 | -0.37% |
|  | `NH3` | 0.0196 | 0.0196 | 0.00% | 0.06% | 1.0000 | -0.49% |
|  | `NH3_Emis` | 0.0216 | 0.0216 | +0.13% | 0.13% | 1.0000 | +0.13% |
|  | `ASO4J` | 0.000648 | 0.000650 | +0.32% | 0.36% | 0.9998 | +0.57% |
| **3D, hour 48** | `O3` | — | — | +0.04% | 0.17% | 1.0000 | +0.19% |
|  | `CO` | — | — | 0.00% | 0.04% | 1.0000 | -0.03% |
|  | `NO2` | — | — | -0.37% | 4.44% | 0.9801 | -0.11% |
|  | `HNO3` | — | — | +0.56% | 4.74% | 0.9792 | -1.34% |
|  | `ASO4J` | — | — | +0.02% | 0.13% | 1.0000 | +0.06% |
|  | `ANO3J` | — | — | +1.02% | 7.12% | 0.9692 | -0.95% |
|  | `ANH4J` | — | — | +2.24% | 3.50% | 0.9950 | +1.49% |
|  | `ACLJ` | — | — | +3.81% | 6.06% | 0.9904 | +3.02% |

All species and metrics: v1.1.1 [`EBI` eval](results/v1.1.1/eval_summary_a100_ebi.json), [run summary](results/v1.1.1/run_summary_a100_ebi.json) and [resolved config](results/v1.1.1/resolved_config_a100_ebi.json) (commit `7dd1ac6`). Kept from v1.1.0 (commit `e381c85`): [`EBI` eval](results/v1.1/eval_summary_a100_ebi.json), [`ROS3` eval](results/v1.1/eval_summary_a100_ros3.json), [A100 `EBI` run](results/v1.1/run_summary_a100_ebi.json), [A100 `ROS3` run](results/v1.1/run_summary_a100_ros3.json), [L4 `EBI` run](results/v1.1/run_summary_l4_ebi.json).

![48-hour surface time series, EBI (v1.1.1)](results/v1.1.1/eval_timeseries.png)

![48-hour mean surface maps and bias, EBI (v1.1.1)](results/v1.1.1/eval_spatial_maps.png)

![Domain-mean vertical profiles at hours 24 and 48, EBI (v1.1.1)](results/v1.1.1/eval_vertical_profiles.png)

### What still differs

Remaining differences in the v1.1.1 48-hour `EBI` run:
- **Surface `NO`:** NMB `-0.71%` (NME `1.14%`, R² `0.9978`), down from `-2.00%` in v1.1.0.
- **Surface `HCL`:** R² `0.9959` (`0.996`; NMB `+0.19%`, NME `1.15%`).
- **Wet deposition:** `H+` (`HPLUS`) `+2.12%` (was `+2.15%`), `HNO3` `+1.39%` (was `+1.45%`), and fine nitrate (`ANO3J`) `+1.36%` (was `-0.48%` in v1.1.0; NME dropped from `2.40%` to `1.95%`).
- **Hour 48 aloft (3D `CGRID`):** upper-layer `NO2` (layers 15–35) R² `0.9180` (`0.918`, NMB `-1.10%`, unchanged from v1.1.0 R² `0.9181`), fine `NH4` (`ANH4J`) `+2.24%` (was `+1.47%`; NME dropped from `4.62%` to `3.50%`), and fine `Cl` (`ACLJ`) `+3.81%` (was `+2.97%`; NME dropped from `7.74%` to `6.06%`).

---

## Adjoint check (v1.1.1)

A 2-hour daytime `ROS3` adjoint on the full `12SE1` domain (`35 × 80 × 100` = `280,000` cells, `fp64`, 12 steps of `300 s` per hour, `17–19 UTC` on 1 July 2022 from an hour-17 restart from a `ROS3` run of an earlier code version), measured 28 December 2026 on one NVIDIA A100 80 GB (RunPod), commit `7dd1ac6`. The adjoint and the forward runs used the same restart. The objective is mean surface `O3` over a `5 × 5` box at Atlanta (`y=37..41`, `x=28..32`), with 2D spatial emission controls for 10 species (`NO`, `NO2`, `ISOP`, `TERP`, `FORM`, `OLE`, `TOL`, `XYLMN`, `NH3`, `SO2`), `aqchem_smooth_ph: true`, and `volinorg_stop_grad_coarse_rev: true`.

The adjoint forward objective (`48.29358235 ppb`) matches the unperturbed forward sweep (`48.29358236 ppb`, relative difference `2.0e-11`). Domain-integrated adjoint gradients are checked against central differences from full forward runs with domain-wide emissions scaled up and down (`NOx` = `NO` `-0.1009` + `NO2` `+0.1989`):

| Emission perturbation | Central difference (ppb `O3` / 100%) | Adjoint (ppb `O3` / 100%) | Relative difference |
| :--- | ---: | ---: | ---: |
| `ISOP`, ±10% | `0.5582` | `0.5577` | `-0.08%` |
| `NOx` (`NO` + `NO2`), ±5% | `0.0985` | `0.0980` | `-0.49%` |
| `NOx` (`NO` + `NO2`), ±10% | `0.0998` | `0.0980` | `-1.74%` |

The `NOx` difference grows with perturbation size because `O3` responds nonlinearly to `NOx`; the adjoint gives the slope at zero change.

- **Memory and stability:** `42.4 GB` peak GPU memory (`42.44 GB`), all gradients finite, `0` unfinished `ROS3` cells (`max_steps_used = 10` of `128`).
- **Speed:** `924 s` for the first backward hour (with compilation) and `465 s` for the warm second backward hour (`38.7 s` per step); `1610.3 s` (`26.8 min`) total for the 2-hour adjoint run.
- **Artifacts:** [run summary](results/v1.1.1/run_summary_a100_adjoint_2h.json), [sweep results](results/v1.1.1/sweep_results_a100_adjoint_2h.json).

---

## Reproducing This Evaluation & AD Verification

Download the official 2-day `12SE1` benchmark input and reference output datasets from the U.S. EPA CMAQ Data Warehouse (see [USEPA/CMAQ](https://github.com/USEPA/CMAQ)), then run using the bundled unified YAML config ([`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](../configs/12se1_cmaq_v6.0_benchmark_parity.yaml)):

```bash
# 1. Preprocess raw EPA 12SE1 NetCDF inputs (CPU)
python scripts/preprocess_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 2. Run 48-hour forward simulation (NVIDIA GPU; set run.precision: mixed on 24 GB GPUs)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 3. Compute parity tables and diagnostic figures vs. EPA CMAQ v6.0 NetCDFs (CPU)
python scripts/evaluate_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 4. Run 1st/2nd-order AD self-consistency (DDM/Adjoint/HDDM/HVP vs. FD + Taylor checks) (GPU)
#    Uses the production default volinorg_stop_grad_coarse_rev: auto (True). To audit
#    True vs. False vs. FD side by side, set verify.compare_coarse_rev_stop_grad: true.
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python scripts/verify_12se1_sensitivities.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml
```

For end-to-end 3D sensitivity demonstrations (23-hour Atlanta surface `O3` spatial adjoint footprints and matched 2nd-order HVP workflows), see **[docs/SENSITIVITY_ATLANTA.md](SENSITIVITY_ATLANTA.md)**.

---

## Archived v1.0.0 Results

Kept for reference. They don't describe the current code.

### Archived v1.0.0 Benchmark Configuration & GPU Throughput

- **Domain:** EPA `12SE1` Southeast US (`nz=35, ny=80, nx=100` = `280,000` grid cells, `12 km` horizontal resolution)
- **Period:** `2022-07-01 00:00 UTC` – `2022-07-03 00:00 UTC` (`48 hours`, fixed `300 s` sync step = `576` steps)
- **Active Physics:** Full `sciproc.F` stack — `VDIFF`/`ACM2` (including `CTM_SFC_HONO=Y` coupled surface heterogeneous `2 NO2 -> HONO + HNO3`), `STAGE` dry deposition + online Emerson (2020) aerosol `Vd` + `ABFLUX` EPIC `NH3` bidirectional exchange, `GRAV_SETL`, `HADV` (PPM), `ZADV`, `HDIFF`, `BEIS4`/`HRNO`, `PT3D`, `SSEMIS`, `LTNG`, `WBDUST`, `PVO3`, inline `PHOT` + `PHOT_CLD` (`QR`/`QS`/`QG` + `USE_ACM_CLOUD`), `ACM_AE7` `CLDPROC` (`RESCLD` + `CONVCLD_ACM` + `AQCHEM`), `CB6r5` `ROS3`, `AERO7` + `ISORROPIA II` (CMAQ-compatible marine `CALCM8`; now always on), and `AELMO`.
- **Numerical Stability:** `0` non-finite (`NaN`/`Inf`) values across all 48 hours and all 3D fields.

| Hardware & Configuration | Precision | Mean Warm Time / Model-Hr | 48h Total Wall Time | Peak VRAM | Max Diff vs. Pure `fp64` (Hourly Surface Domain Mean, 48h) | Run Summary Artifact |
| :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| **NVIDIA H100 NVL (94 GB)** (`chem=16384`, `aero_z=35`, `phot_y=80`, `cld_y=80`) | `fp64` | **`28.1 s/hr`** | **`28.6 min`** | `11.32 GB` | Reference (`0`) | [`run_summary_h100nvl_fp64.json`](results/run_summary_h100nvl_fp64.json) |
| **NVIDIA L4 (24 GB)** (`chem=1024`, `aero_z=5`, `phot_y=16`, `cld_y=16`) | `mixed` | **`132.0 s/hr`** | `110.7 min` | `8.81 GB` | `0.003 ppbV` `O3` / `0.009 ug/m^3` `PM2.5` | [`run_summary_l4_mixed.json`](results/run_summary_l4_mixed.json) |

*(Note: 48h total wall time includes first-hour XLA compilation and hourly `.npz` disk output. The `0.003 ppbV` `O3` and `0.009 ug/m^3` `PM2.5` mixed-vs-`fp64` values are the largest differences across the 48 hourly surface domain means; individual grid-cell/receptor differences can be larger.)*

- **Machine-Readable Parity Artifacts:**
  - Pure `fp64` 48h parity: [`docs/results/eval_summary.json`](results/eval_summary.json)
  - Mixed-precision (`precision: mixed`) 48h parity: [`docs/results/eval_summary_mixed.json`](results/eval_summary_mixed.json)

> **Provenance note:** these archived `v1.0.0` results predate several changes, so they do not describe the current code's defaults:
> - They were produced before run provenance (`git_sha`, `git_dirty`, `rtol`, `atol`, `ros3_max_steps`) was recorded in `run_summary.json`.
> - They used the `ROS3` solver; the parity config now uses CMAQ's own `EBI` solver (`chem_solver: ebi`), as in the EPA reference run.
> - They had the coarse-mode ISORROPIA reverse bug fixed (`isorropia_reverse_bugfix: true`); the current default reproduces CMAQ v6.0 (`false`).
> - They predate per-step `BEIS4` and `STAGE` gas deposition (`beis4_per_step`, `stage_gas_per_step`), inline aerosol optics in photolysis (`phot_aero_optics`), marine DMS emissions (`MGEMIS`), the `CHECK_AERO_ICBC` IC/BC check, and the switch of preprocessing and run defaults to the EPA run scripts (e.g. `PVO3` now off).
>
> Current results are in [48-Hour Accuracy (v1.1)](#48-hour-accuracy-v11).

![H100 NVL 48-Hour Throughput and Precision Parity](results/h100nvl_48h_benchmark.png)



### 48h `12SE1` Parity Table (archived CMAQ-JAX v1.0.0 `fp64` run vs. Official EPA CMAQ v6.0)

| Output Group | Species / Metric | CMAQ v6.0 Mean | CMAQ-JAX Mean | NMB | NME | $R^2$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Surface Gas** (`ppbV`) | `O3` | 29.56 | 30.01 | +1.52% | 1.62% | 0.9969 |
| | `NO2` | 0.869 | 0.854 | -1.75% | 2.80% | 0.9980 |
| | `CO` | 84.03 | 83.66 | -0.43% | 0.62% | 0.9989 |
| | `ISOP` | 1.205 | 1.151 | -4.46% | 8.26% | 0.9678 |
| | `FORM` | 1.272 | 1.290 | +1.40% | 2.11% | 0.9984 |
| | `PAN` | 0.0547 | 0.0557 | +1.92% | 3.61% | 0.9970 |
| | `NH3` | 1.186 | 1.269 | +7.02% | 7.29% | 0.9978 |
| | `HNO3` | 0.1248 | 0.1392 | +11.52% | 13.38% | 0.9790 |
| | `HCL` *(see note below)* | 0.0961 | 0.1618 | +68.40% | 68.94% | 0.8701 |
| **Surface ELMO** (`ug/m^3`) | `PM25_TOT` | 3.258 | 3.288 | +0.94% | 2.46% | 0.9905 |
| | `PM25_SO4` | 0.451 | 0.449 | -0.48% | 2.53% | 0.9692 |
| | `PM25_NO3` | 0.152 | 0.148 | -2.13% | 9.93% | 0.8944 |
| | `PM25_NH4` | 0.0518 | 0.0472 | -8.79% | 14.87% | 0.8864 |
| | `PM25_OM` | 1.651 | 1.689 | +2.25% | 3.36% | 0.9937 |
| | `PM25_CL` | 0.1829 | 0.1829 | +0.00% | 4.43% | 0.9974 |
| | `PM10_TOT` | 8.912 | 8.793 | -1.34% | 2.16% | 0.9985 |
| **Wet Deposition** (`kg/ha`) | `H2O2` | — | — | +0.35% | 0.71% | 0.9999 |
| | `ASO4J` | — | — | -4.28% | 5.13% | 0.9922 |
| | `ANO3J` | — | — | +5.83% | 6.03% | 0.9980 |
| | `ANH4J` | — | — | +14.07% | 14.07% | 0.9907 |
| **Dry Deposition** (`kg/ha`, `bundle airdens`, `mixed`* ) | `O3` | 0.4143 | 0.4195 | +1.25% | 1.27% | 0.9999 |
| | `NO2` | 0.00355 | 0.00347 | -2.28% | 2.35% | 0.9993 |
| | `H2O2` | 0.06784 | 0.06797 | +0.20% | 0.52% | 0.9998 |
| | `NH3` (gross dep) | 0.01958 | 0.02050 | +4.74% | 4.88% | 0.9991 |
| | `NH3_Emis` (bidi) | 0.02157 | 0.02137 | -0.89% | 0.89% | 1.0000 |
| | `ASO4J` | 0.000648 | 0.000643 | -0.77% | 2.54% | 0.9964 |
| **Aloft 3D** (`hour 48`) | `O3_3d` | — | — | +0.43% | 0.56% | 1.0000 |
| | `CO_3d` | — | — | +0.04% | 0.32% | 0.9995 |
| | `NO2_3d` | — | — | -0.28% | 6.61% | 0.9761 |

*(\*Dry-deposition note: The Dry Deposition rows above come verbatim from [`docs/results/eval_summary_mixed.json`](results/eval_summary_mixed.json), which was evaluated with `bundle_dir` set, using exact hourly surface `airdens[0]` for the `[ppmV·m] → [kg/ha]` gas drydep conversion. The committed [`docs/results/eval_summary.json`](results/eval_summary.json) (`fp64`) was evaluated without `bundle_dir`, triggering `evaluate_12se1.py`'s constant `rho1 = 1.18 kg/m³` fallback (~5.6% higher than July SE US surface air density, shifting `fp64` gas drydep NMBs to `O3 +6.87%`, `NO2 +2.26%`, `H2O2 +5.78%`, `NH3 +10.26%`, `NH3_Emis +4.74%`; aerosol drydep `ASO4J` does not use `rho1` and is `-0.66%` in `fp64`). `evaluate_12se1.py` now records `drydep_rho1_source` explicitly in every `eval_summary.json`. All other sections—Surface Gas, ELMO, Wet Deposition, and Aloft 3D—come verbatim from `fp64` `eval_summary.json`, and `precision: mixed` matches closely: `O3` `NMB=+1.52%`, `R²=0.9969`; `NO2` `NMB=-1.75%`, `R²=0.9980`; `PM25_TOT` `NMB=+0.90%`, `R²=0.9913`.)*



### Diagnostic Parity Figures

#### Surface Diurnal Time Series (`O3`, `NO2`, `SO2`, `PM2.5`)

![48h Surface Time Series](results/eval_timeseries.png)

#### 48-Hour Mean Surface Spatial Maps & Bias (`O3`, `PM2.5`)

![48h Surface Spatial Maps](results/eval_spatial_maps.png)

#### Domain-Mean Vertical Profiles (Hours 24 & 48)

![Vertical Profiles](results/eval_vertical_profiles.png)



#### Main Contributors to Differences in the Archived Run

See [docs/TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md#3-exact-differences-vs-official-epa-cmaq-v60) for details:
- **`HCL` `+68.4%`, `HNO3` `+11.5%` and `ACLJ` wet dep `+54.3%` (archived run only):** that run had CMAQ v6.0's coarse-mode reverse-ISORROPIA bug fixed (`isorropia_reverse_bugfix: true`; see [TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md#3-exact-differences-vs-official-epa-cmaq-v60)). The default (`false`) now reproduces CMAQ v6.0.
- `float64` + `ROS3` gas solver (archived run) vs. EPA CMAQ v6.0 default `float32` + `EBI`. `chem_solver: ebi` now reproduces CMAQ's `EBI` for forward parity.
- In the archived run: no aerosol attenuation in inline `PHOT` (now on by default, `phot_aero_optics: true`) and hourly precomputation + linear interpolation of `STAGE` `Vd` and `BEIS4` (now evaluated every sync step, as in CMAQ). `Kz` is still interpolated in time from hourly fields.
