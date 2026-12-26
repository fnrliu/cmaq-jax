# 48-Hour `12SE1` Benchmark Evaluation vs. EPA CMAQ v6.0

This document records the end-to-end 3D parity and GPU performance results of **CMAQ-JAX (`cmaq-jax`)** against official **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`CB6r5_AE7_AQ`) on the 48-hour Southeast US (`12SE1`) benchmark.

> **Validation Scope & Ongoing Testing:** These results cover the official 2-day summer `12SE1` benchmark (`2022-07-01` to `2022-07-03`) alongside automated unit, AD, and mass-conservation tests (and module-level Fortran parity harnesses against untouched EPA CMAQ v6.0, several of them in [`tools/`](../tools/)). **Additional testing is actively underway** for other seasons (e.g., winter nitrate regimes), multi-week simulations, additional domains, alternative mechanisms (`CRACMM2`/`CRACMM3`), and multi-GPU HPC runs.

---

## Current Speed (v1.1)

48-hour `12SE1` forward runs on the v3 bundle with the current physics, `fp64`, one GPU (Google Colab), measured 25 December 2026. Averages are over hours 2 to 48, so they leave out compilation, and include hourly output.

| GPU | Solver | Chemistry chunk | Mean, s per model hour (range) | Before v1.1 | Speedup | 48-h total, with compilation | Peak GPU memory |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA A100 (40 GB) | `EBI` | 8192 | **17.0** (12.3–22.4) | 29 | 1.7x | 17.0 min | 13.6 GB |
| NVIDIA A100 (40 GB) | `ROS3` | 6144 | **29.6** (24.9–34.9) | 46 | 1.6x | 27.1 min | 13.4 GB |
| NVIDIA L4 (24 GB) | `EBI` | 4096 | **61.5** (51.1–76.9) | 126 | 2.0x | 53.0 min | 12.3 GB |

- **How the runs were set up:** `chem_sort: step_count`, with the chunk sizes above set by hand. With `chem_chunk_size: auto`, v1.1 picks sizes close to these (`7616`, `7616` and `4160`). In a one-step test, all sizes near the best one were within a few percent of it.
- **Before v1.1:** the A100 values are from earlier runs on an 80 GB A100 and come from before the last physics updates, so those speedups are approximate.
- **CMAQ for comparison:** EPA's reference run used `EBI` on 32 CPU processes and took 15.6 s per model hour (from its log files). The CPU model isn't recorded there. Compare it with the `EBI` rows only.
- **Not measured with v1.1:** H100, H200, GH200 and B200 GPUs, and the adjoint, DDM, HDDM and HVP modes.

### What made it faster

| Change | What it does |
| :--- | :--- |
| Larger chemistry chunks | `chem_chunk_size: auto` now gives forward runs 72 cells per GPU core block (SM), up from 18. `ROS3` on GPUs with slow `float64`, such as the L4, uses 26. |
| Sorting cells (`chem_sort: step_count`) | Cells that need a similar number of solver steps share a chunk, so easy cells don't wait for hard ones. |
| ISORROPIA rescue solver | The few cells that need the slower backup solver no longer run all of its stages. The batch stops when every cell has converged. |

### Do the results change?

No, apart from rounding.

- **48-hour runs:** normalized mean biases against CMAQ on the L4 and A100 differ by at most 0.002 percentage points from a run of the code before these changes on a different GPU (GH200).
- **Winter-like test:** with air down to about -25 °C at the surface and extra ammonia and nitric acid, the aerosol step gave bit-identical results on a CPU. The rescue solver ran more than 22,000 times in this test.
- **Gradients:** adjoint gradients through chemistry and aerosols, tested on 3,200 cells in July and winter-like conditions, match to about 1 part in 10^17, with and without sorting.

---

## 48-Hour Accuracy (v1.1)

Compared with EPA's CMAQ v6.0 reference run for all 48 hours. Both CMAQ-JAX runs used one A100 with the v3 bundle, `fp64` and the default settings that reproduce CMAQ v6.0. The `EBI` run uses the same chemistry solver as EPA's run, so it is the main comparison.

- **NMB:** normalized mean bias. **NME:** normalized mean error. Surface values cover every hour and grid cell; deposition is the 48-hour total.
- **0** non-finite values in either run.

| Output | Species | CMAQ mean | CMAQ-JAX mean (`EBI`) | NMB (`EBI`) | NME (`EBI`) | R² (`EBI`) | NMB (`ROS3`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Surface gas** (ppbV) | `O3` | 29.56 | 29.83 | +0.91% | 1.01% | 0.9983 | +0.94% |
|  | `NO2` | 0.869 | 0.852 | -1.99% | 2.46% | 0.9987 | -1.61% |
|  | `NO` | 0.0563 | 0.0552 | -2.00% | 4.51% | 0.9852 | -11.07% |
|  | `SO2` | 0.0512 | 0.0513 | +0.18% | 2.59% | 0.9965 | +0.23% |
|  | `CO` | 84.03 | 83.57 | -0.54% | 0.63% | 0.9990 | -0.54% |
|  | `ISOP` | 1.205 | 1.175 | -2.45% | 4.51% | 0.9921 | -3.07% |
|  | `FORM` | 1.272 | 1.282 | +0.78% | 1.24% | 0.9993 | +1.01% |
|  | `PAN` | 0.0547 | 0.0542 | -0.80% | 2.25% | 0.9990 | -1.10% |
|  | `H2O2` | 1.052 | 1.053 | +0.10% | 1.46% | 0.9987 | +0.14% |
|  | `NH3` | 1.186 | 1.182 | -0.34% | 1.36% | 0.9996 | -0.34% |
|  | `HNO3` | 0.125 | 0.124 | -0.97% | 4.91% | 0.9911 | -0.87% |
|  | `HCL` | 0.0961 | 0.0953 | -0.81% | 3.44% | 0.9920 | -0.79% |
|  | `ETH` | 0.596 | 0.577 | -3.06% | 3.40% | 0.9984 | -3.09% |
|  | `TOL` | 0.0495 | 0.0484 | -2.10% | 2.69% | 0.9984 | -2.13% |
| **Surface aerosol** (µg/m³) | `PM25_TOT` | 3.258 | 3.229 | -0.90% | 1.21% | 0.9971 | -0.79% |
|  | `PM25_SO4` | 0.451 | 0.451 | -0.03% | 0.62% | 0.9992 | -0.03% |
|  | `PM25_NO3` | 0.152 | 0.146 | -3.45% | 4.53% | 0.9081 | -3.43% |
|  | `PM25_NH4` | 0.0518 | 0.0504 | -2.74% | 5.00% | 0.9312 | -2.73% |
|  | `PM25_OM` | 1.651 | 1.638 | -0.79% | 1.25% | 0.9993 | -0.57% |
|  | `PM25_EC` | 0.0642 | 0.0632 | -1.58% | 1.90% | 0.9987 | -1.58% |
|  | `PM25_CL` | 0.183 | 0.181 | -1.01% | 1.38% | 0.9993 | -1.01% |
|  | `PM10_TOT` | 8.912 | 8.886 | -0.29% | 0.81% | 0.9996 | -0.25% |
| **Wet deposition** (kg/ha) | `H2O2` | 0.0836 | 0.0831 | -0.64% | 0.69% | 1.0000 | -0.61% |
|  | `HNO3` | 4.87e-08 | 4.94e-08 | +1.45% | 3.27% | 0.9948 | +1.65% |
|  | `ASO4J` | 0.0191 | 0.0191 | +0.05% | 0.32% | 1.0000 | +0.05% |
|  | `ANO3J` | 0.0478 | 0.0476 | -0.48% | 2.40% | 0.9987 | -0.36% |
|  | `ANH4J` | 0.0153 | 0.0151 | -1.77% | 1.88% | 0.9998 | -1.77% |
| **Dry deposition** (kg/ha) | `O3` | 0.414 | 0.418 | +0.89% | 0.89% | 1.0000 | +0.93% |
|  | `NO2` | 0.00355 | 0.00350 | -1.46% | 1.52% | 0.9998 | -1.28% |
|  | `HNO3` | 0.0173 | 0.0167 | -2.92% | 3.14% | 0.9983 | -2.87% |
|  | `H2O2` | 0.0678 | 0.0676 | -0.40% | 0.51% | 0.9999 | -0.37% |
|  | `NH3` | 0.0196 | 0.0195 | -0.48% | 0.63% | 0.9999 | -0.49% |
|  | `NH3_Emis` | 0.0216 | 0.0216 | +0.13% | 0.13% | 1.0000 | +0.13% |
|  | `ASO4J` | 0.000648 | 0.000652 | +0.55% | 0.75% | 0.9997 | +0.57% |
| **3D, hour 48** | `O3` | — | — | +0.19% | 0.35% | 1.0000 | +0.19% |
|  | `CO` | — | — | -0.03% | 0.31% | 0.9995 | -0.03% |
|  | `NO2` | — | — | -0.65% | 5.93% | 0.9769 | -0.11% |
|  | `HNO3` | — | — | -1.39% | 6.55% | 0.9776 | -1.34% |
|  | `ASO4J` | — | — | +0.05% | 0.82% | 0.9995 | +0.06% |
|  | `ANO3J` | — | — | -0.96% | 8.76% | 0.9625 | -0.95% |

All species and metrics: [`EBI`](results/v1.1/eval_summary_a100_ebi.json), [`ROS3`](results/v1.1/eval_summary_a100_ros3.json). Run records: [A100 `EBI`](results/v1.1/run_summary_a100_ebi.json), [A100 `ROS3`](results/v1.1/run_summary_a100_ros3.json), [L4 `EBI`](results/v1.1/run_summary_l4_ebi.json).

These runs used commit `e381c85`. The v1.1.0 release differs from it only in the automatic chunk size (set by hand in these runs), tests, configs and documentation, so the results apply to v1.1.0.

![48-hour surface time series, EBI](results/v1.1/eval_timeseries.png)

![48-hour mean surface maps and bias, EBI](results/v1.1/eval_spatial_maps.png)

![Domain-mean vertical profiles at hours 24 and 48, EBI](results/v1.1/eval_vertical_profiles.png)

### Known Differences in the Current Code

Largest known differences in the current `EBI` run:
- **Night-time surface `NO` about `−10%`**, about `1 ppt` in absolute terms. The `EBI` port itself matches CMAQ's Fortran to `1e-15`, so the difference is not in the solver itself.
- **Surface `NO` `−11%` with `ROS3`** (`−2%` with `EBI`), about `6 ppt` on average. This comes from using a different chemistry solver than EPA's run.
- **`PM25_NO3` `−3.5%` and `PM25_NH4` `−2.7%`**, from structural differences in ISORROPIA.
- **`ETH` and `TOL` about `−3%`.**
- **Net `NH3` flux (`NH3_Flux`, `NMB` about `+6%`):** the difference of `NH3` deposition (`−0.5%`) and bidirectional `NH3` emission (`+0.1%`), which are nearly equal in size. The net is about a tenth of either, so their small errors are amplified about tenfold in its `NMB`. The absolute bias is `0.00012 kg/ha` (`R² = 0.9999`).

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
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/verify_12se1_sensitivities.py \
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
