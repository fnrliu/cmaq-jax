# 48-Hour `12SE1` Benchmark Evaluation vs. EPA CMAQ v6.0

This document records the end-to-end 3D parity and GPU performance results of **CMAQ-JAX (`cmaq-jax`)** against official **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`CB6r5_AE7_AQ`) on the 48-hour Southeast US (`12SE1`) benchmark.

> **Validation Scope & Ongoing Testing:** These results cover the official 2-day summer `12SE1` benchmark (`2022-07-01` to `2022-07-03`) alongside automated unit, AD, and mass-conservation tests (and module-level Fortran parity harnesses against untouched EPA CMAQ v6.0, several of them in [`tools/`](../tools/)). **Additional testing is actively underway** for other seasons (e.g., winter nitrate regimes), multi-week simulations, additional domains, alternative mechanisms (`CRACMM2`/`CRACMM3`), and multi-GPU HPC runs.

---

## Current Speed (v1.1)

48-hour `12SE1` forward runs on the v3 bundle, `fp64`, one GPU. The GH200 rows ran with v1.1.1 (commit `f49d2be`) on one NVIDIA GH200 using `chem_chunk_size: auto` (`9344`). The A100 and L4 rows ran on Google Colab: the A100 `EBI` row is v1.1.1 (commit `7dd1ac6`, measured 27 December 2026, with the updated `grid.npz` for photolysis albedo and OMI maps), while the A100 `ROS3` and L4 `EBI` rows were measured with v1.1.0 (25 December 2026) and were not re-run with v1.1.1. Averages are over hours 2 to 48, so they leave out compilation, and include hourly output.

| GPU | Solver | Version | Chemistry chunk | Mean, s per model hour (range) | Before v1.1 | Speedup | 48-h total, with compilation | Peak GPU memory |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA GH200 | `EBI` | v1.1.1 | 9344 (auto) | **9.56** (6.62–12.52) | — | — | 9.5 min (569 s) | 13.96 GB |
| NVIDIA GH200 | `ROS3` | v1.1.1 | 9344 (auto) | **17.85** (14.95–20.75) | — | — | 16.1 min (963 s) | 14.13 GB |
| NVIDIA A100 (40 GB) | `EBI` | v1.1.1 | 8192 | **16.2** (11.4–22.2) | 29 | 1.8x | 17.0 min | 13.0 GB |
| NVIDIA A100 (40 GB) | `ROS3` | v1.1.0 | 6144 | **29.6** (24.9–34.9) | 46 | 1.6x | 27.1 min | 13.4 GB |
| NVIDIA L4 (24 GB) | `EBI` | v1.1.0 | 4096 | **61.5** (51.1–76.9) | 126 | 2.0x | 53.0 min | 12.3 GB |

- **How the runs were set up:** `chem_sort: step_count`. The GH200 runs used `chem_chunk_size: auto` (`9344`); the A100 and L4 runs set the chunk sizes above by hand (with `chem_chunk_size: auto`, v1.1 picks `7616`, `7616` and `4160`). In a one-step test, all sizes near the best one were within a few percent of it. In the 48-hour GH200 `ROS3` run (v1.1.1), `0` cells ran out of steps and `ROS3` used at most `15` of `128` steps.
- **Hardware comparison:** the GH200 rows reflect different GPU hardware, not a code speedup over the A100.
- **Before v1.1:** the A100 values are from earlier runs on an 80 GB A100 and come from before the last physics updates, so those speedups are approximate.
- **CMAQ for comparison:** EPA's reference run used `EBI` on 32 CPU processes and took 15.6 s per model hour (from its log files). The CPU model isn't recorded there. Compare it with the `EBI` rows only.
- **Not measured with v1.1.1:** the L4 48-hour run (v1.1.0); 48-hour `ROS3` on an A100 (v1.1.0); and H100, H200 and B200 GPUs.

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

Compared with EPA's CMAQ v6.0 reference run for all 48 hours. The `EBI` columns are v1.1.1 (commit `7dd1ac6`, 27 December 2026) on one A100 40 GB with the v3 bundle (updated `grid.npz`), `fp64` and the default settings that reproduce CMAQ v6.0. The `EBI` run uses the same chemistry solver as EPA's run, so it is the main comparison. The `ROS3` column is v1.1.1 (commit `f49d2be`) on one NVIDIA GH200 for the same 48-hour run (`fp64`). The v1.1.1 48-hour `EBI` run on one NVIDIA GH200 (`commit f49d2be`) agrees closely with the A100 `EBI` run (`commit 7dd1ac6`): the largest difference in NMB across all species (surface, deposition, and 3D aloft at hours 24 and 48) is `0.0035` percentage points (for 3D `ANO3J` at hour 48).

- **NMB:** normalized mean bias. **NME:** normalized mean error. Surface values cover every hour and grid cell; deposition is the 48-hour total.
- **0** non-finite values in either run.

| Output | Species | CMAQ mean | CMAQ-JAX mean (`EBI`, v1.1.1) | NMB (`EBI`, v1.1.1) | NME (`EBI`, v1.1.1) | R² (`EBI`, v1.1.1) | NMB (`ROS3`, v1.1.1) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Surface gas** (ppbV) | `O3` | 29.56 | 29.58 | +0.08% | 0.09% | 1.0000 | +0.11% |
|  | `NO2` | 0.869 | 0.869 | -0.06% | 0.35% | 0.9999 | +0.32% |
|  | `NO` | 0.0563 | 0.0560 | -0.71% | 1.14% | 0.9978 | -9.90% |
|  | `N2O5` | 0.000220 | 0.000221 | +0.40% | 1.16% | 0.9997 | +7.49% |
|  | `SO2` | 0.0512 | 0.0512 | +0.05% | 0.40% | 0.9997 | +0.10% |
|  | `CO` | 84.03 | 84.03 | 0.00% | 0.01% | 1.0000 | 0.00% |
|  | `ISOP` | 1.205 | 1.204 | -0.06% | 0.09% | 1.0000 | -0.71% |
|  | `FORM` | 1.272 | 1.274 | +0.16% | 0.26% | 1.0000 | +0.39% |
|  | `PAN` | 0.0547 | 0.0550 | +0.62% | 0.75% | 0.9999 | +0.31% |
|  | `H2O2` | 1.052 | 1.053 | +0.04% | 0.09% | 1.0000 | +0.08% |
|  | `NH3` | 1.186 | 1.187 | +0.07% | 0.10% | 1.0000 | +0.06% |
|  | `HNO3` | 0.125 | 0.125 | +0.26% | 0.45% | 0.9999 | +0.35% |
|  | `HCL` | 0.0961 | 0.0962 | +0.19% | 1.15% | 0.9959 | +0.22% |
|  | `ETH` | 0.596 | 0.595 | -0.01% | 0.02% | 1.0000 | -0.04% |
|  | `TOL` | 0.0495 | 0.0495 | -0.01% | 0.08% | 1.0000 | -0.04% |
| **Surface aerosol** (µg/m³) | `PM25_TOT` | 3.258 | 3.258 | +0.01% | 0.13% | 1.0000 | +0.13% |
|  | `PM25_SO4` | 0.451 | 0.451 | -0.01% | 0.13% | 0.9999 | -0.02% |
|  | `PM25_NO3` | 0.152 | 0.152 | +0.09% | 0.44% | 0.9998 | +0.14% |
|  | `PM25_NH4` | 0.0518 | 0.0517 | -0.24% | 0.52% | 0.9995 | -0.21% |
|  | `PM25_OM` | 1.651 | 1.652 | +0.05% | 0.13% | 1.0000 | +0.27% |
|  | `PM25_EC` | 0.0642 | 0.0642 | -0.03% | 0.09% | 1.0000 | -0.04% |
|  | `PM25_CL` | 0.183 | 0.183 | -0.09% | 0.37% | 1.0000 | -0.09% |
|  | `PM10_TOT` | 8.912 | 8.913 | +0.01% | 0.18% | 1.0000 | +0.06% |
| **Wet deposition** (kg/ha) | `H2O2` | 0.0836 | 0.0836 | -0.07% | 0.21% | 1.0000 | -0.03% |
|  | `HNO3` | 4.87e-08 | 4.94e-08 | +1.39% | 2.87% | 0.9947 | +1.59% |
|  | `ASO4J` | 0.0191 | 0.0191 | +0.03% | 0.10% | 1.0000 | +0.02% |
|  | `ANO3J` | 0.0478 | 0.0485 | +1.36% | 1.95% | 0.9990 | +1.49% |
|  | `ANH4J` | 0.0153 | 0.0153 | -0.02% | 0.36% | 1.0000 | -0.03% |
|  | `HPLUS` (mm mol/L) | 0.000111 | 0.000114 | +2.12% | 2.71% | 0.9986 | +2.24% |
| **Dry deposition** (kg/ha) | `O3` | 0.414 | 0.415 | +0.14% | 0.14% | 1.0000 | +0.18% |
|  | `NO2` | 0.00355 | 0.00355 | +0.05% | 0.16% | 1.0000 | +0.22% |
|  | `HNO3` | 0.0173 | 0.0173 | +0.36% | 0.38% | 1.0000 | +0.42% |
|  | `H2O2` | 0.0678 | 0.0679 | +0.11% | 0.11% | 1.0000 | +0.15% |
|  | `NH3` | 0.0196 | 0.0196 | 0.00% | 0.06% | 1.0000 | -0.01% |
|  | `NH3_Emis` | 0.0216 | 0.0216 | +0.13% | 0.13% | 1.0000 | +0.13% |
|  | `ASO4J` | 0.000648 | 0.000650 | +0.32% | 0.36% | 0.9998 | +0.34% |
| **3D, hour 48** | `O3` | — | — | +0.04% | 0.17% | 1.0000 | +0.05% |
|  | `CO` | — | — | 0.00% | 0.04% | 1.0000 | 0.00% |
|  | `NO2` | — | — | -0.37% | 4.44% | 0.9801 | +0.17% |
|  | `HNO3` | — | — | +0.56% | 4.74% | 0.9792 | +0.60% |
|  | `ASO4J` | — | — | +0.02% | 0.13% | 1.0000 | +0.03% |
|  | `ANO3J` | — | — | +1.02% | 7.12% | 0.9692 | +1.03% |
|  | `ANH4J` | — | — | +2.24% | 3.50% | 0.9950 | +2.25% |
|  | `ACLJ` | — | — | +3.81% | 6.06% | 0.9904 | +3.86% |

All species and metrics: v1.1.1 A100 [`EBI` eval](results/v1.1.1/eval_summary_a100_ebi.json), [run summary](results/v1.1.1/run_summary_a100_ebi.json) and [resolved config](results/v1.1.1/resolved_config_a100_ebi.json) (commit `7dd1ac6`); v1.1.1 GH200 [`EBI` eval](results/v1.1.1/eval_summary_gh200_ebi.json), [`ROS3` eval](results/v1.1.1/eval_summary_gh200_ros3.json), [`EBI` run summary](results/v1.1.1/run_summary_gh200_ebi.json) and [`ROS3` run summary](results/v1.1.1/run_summary_gh200_ros3.json) (commit `f49d2be`). Kept from v1.1.0 (commit `e381c85`): [`EBI` eval](results/v1.1/eval_summary_a100_ebi.json), [`ROS3` eval](results/v1.1/eval_summary_a100_ros3.json), [A100 `EBI` run](results/v1.1/run_summary_a100_ebi.json), [A100 `ROS3` run](results/v1.1/run_summary_a100_ros3.json), [L4 `EBI` run](results/v1.1/run_summary_l4_ebi.json).

![48-hour surface time series, EBI (v1.1.1)](results/v1.1.1/eval_timeseries.png)

![48-hour mean surface maps and bias, EBI (v1.1.1)](results/v1.1.1/eval_spatial_maps.png)

![Domain-mean vertical profiles at hours 24 and 48, EBI (v1.1.1)](results/v1.1.1/eval_vertical_profiles.png)

### What still differs

Remaining differences in the v1.1.1 48-hour `EBI` run (A100 40 GB):
- **Surface `NO`:** NMB `-0.71%` (NME `1.14%`, R² `0.9978`), down from `-2.00%` in v1.1.0.
- **Surface `HCL`:** R² `0.9959` (`0.996`; NMB `+0.19%`, NME `1.15%`).
- **Wet deposition:** `H+` (`HPLUS`) `+2.12%` (was `+2.15%`), `HNO3` `+1.39%` (was `+1.45%`), and fine nitrate (`ANO3J`) `+1.36%` (was `-0.48%` in v1.1.0; NME dropped from `2.40%` to `1.95%`).
- **Hour 48 aloft (3D `CGRID`):** upper-layer `NO2` (layers 15–35) R² `0.9180` (`0.918`, NMB `-1.10%`, unchanged from v1.1.0 R² `0.9181`), fine `NH4` (`ANH4J`) `+2.24%` (was `+1.47%`; NME dropped from `4.62%` to `3.50%`), and fine `Cl` (`ACLJ`) `+3.81%` (was `+2.97%`; NME dropped from `7.74%` to `6.06%`).

Additional solver differences in the v1.1.1 48-hour `ROS3` run (one NVIDIA GH200, compared with CMAQ v6.0 `EBI`):
- **Surface `NO`:** NMB `-9.90%` (NME `10.09%`, R² `0.9928`). The mean difference is `-0.006 ppb` (`0.0508` vs `0.0563 ppb`). The relative bias is largest at night (down to `-90%` in the hourly domain mean), while the absolute difference is present in all hours and peaks around sunrise (about `-0.019 ppb` at hour index 10, 10 UTC).
- **Surface `N2O5`:** NMB `+7.49%` (NME `8.52%`, R² `0.9899`, mean `0.000236` vs `0.000220 ppb`).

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

### Sensitivity checks on a GH200 (v1.1.1)

Full-domain `12SE1` sensitivity runs (`35 × 80 × 100` cells, `ROS3`, `fp64`, v1.1.1 commit `f49d2be`) on one NVIDIA GH200, with `aqchem_smooth_ph: true` and `volinorg_stop_grad_coarse_rev: true` (and `guardrails.max_vram_gb: 72` for HVP). All runs had `0` unfinished `ROS3` cells.

| Run (`ROS3`, v1.1.1, one NVIDIA GH200) | Hours | Total time | Peak GPU memory |
| :--- | ---: | ---: | ---: |
| Adjoint (23-h Atlanta `O3`, 10 species) | 23 | 6567 s (109.5 min) | 43.8 GB |
| HVP along `NO` and `NO2` (Atlanta `O3`) | 8 | 5732 s (95.5 min) | 68.4 GB |
| DDM, same direction | 8 | 494 s (8.2 min) | 18.2 GB |
| HDDM, same direction | 8 | 972 s (16.2 min) | 26.9 GB |

- **23-hour adjoint vs. forward runs:** objective `45.03 ppb` (`45.0307 ppb` adjoint vs `45.0307 ppb` forward baseline, relative difference `7.7e-8`). Domain-integrated sensitivities match central differences from full 23-hour forward runs: `NOx` (`NO` + `NO2`) `6.6729 ppb` (adjoint) vs `6.6795 ppb` (`NOx ±5%`), `0.10%` apart; isoprene `2.4855 ppb` (adjoint) vs `2.4873 ppb` (`±10%`), `0.07%` apart.
- **8-hour HVP, DDM and HDDM agreement:** along domain-wide `NOx` (`hours 15–23`), the largest relative differences across HVP, DDM and HDDM are `1.1e-8` for the objective (`45.0307 ppb`), `2.7e-7` for the first-order directional derivative (`3.0235 ppb`), and `1.3e-8` for the second-order curvature (`-3.6438 ppb`).
- **2-hour gradient-stop check:** for a 2-hour `ROS3` run (`hours 16–18`, `o3_pm25` objective over `NO`, `NO2`, `SO2`, `NH3`), the total first-order adjoint is `0.2753` with the coarse-mode reverse-ISORROPIA gradient stop (`volinorg_stop_grad_coarse_rev: true`), `0.2742` from centered finite differences (`fd_eps = 1e-4`), and `1.1e11` without the stop (`volinorg_stop_grad_coarse_rev: false`).
- **Finite-difference caution for weak species:** in the 2-hour check, the `NH3` finite difference (`-1.6e-4`) has the opposite sign to the adjoint (`+9.7e-4`). The step was very small (`1e-4`). In the `-20%` forward run, where all four species change together, the quadratic Taylor prediction (using the first-order slope and second-order curvature) matches the actual change within `4.8e-7` (`-0.0560658` vs `-0.0560662`; linear slope error `1.0e-3`). So a very small finite-difference step can mislead for species with a weak effect.
- **Artifacts (v1.1.1, one NVIDIA GH200):** [23-h adjoint summary](results/v1.1.1/run_summary_gh200_adjoint_23h.json), [23-h adjoint FD check](results/v1.1.1/adjoint_fd_check_gh200_23h.json), [8-h HVP summary](results/v1.1.1/run_summary_gh200_hvp_8h.json), [8-h HVP sweep](results/v1.1.1/sweep_results_gh200_hvp_8h.json), [8-h DDM summary](results/v1.1.1/run_summary_gh200_ddm_8h.json), [8-h HDDM summary](results/v1.1.1/run_summary_gh200_hddm_8h.json), [8-h sensitivity cross-check](results/v1.1.1/sensitivity_crosscheck_gh200_8h.json), [2-h AD verification](results/v1.1.1/sensitivity_verification_gh200_2h.json).

---

## Reproducing This Evaluation & AD Verification

Download the official 2-day `12SE1` benchmark input and reference output datasets from the U.S. EPA CMAQ Data Warehouse (see [USEPA/CMAQ](https://github.com/USEPA/CMAQ)), then run using the bundled unified YAML config ([`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](../configs/12se1_cmaq_v6.0_benchmark_parity.yaml)):

```bash
# 1. Preprocess raw EPA 12SE1 NetCDF inputs (CPU)
python scripts/preprocess_cmaq.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 2. Run 48-hour forward simulation (NVIDIA GPU)
python scripts/run_12se1_gpu.py \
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

## Older Results

The v1.0.0 results do not describe the current code. They are kept with the [v1.1.1 release](https://github.com/fnrliu/cmaq-jax/blob/v1.1.1/docs/EVALUATION_12SE1.md#archived-v100-results).
