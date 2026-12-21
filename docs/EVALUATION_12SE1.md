# 48-Hour `12SE1` Benchmark Evaluation vs. EPA CMAQ v6.0

This document records the end-to-end 3D parity and GPU performance results of **CMAQ-JAX (`cmaq-jax`) v1.0.0** against official **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`CB6r5_AE7_AQ`) on the 48-hour Southeast US (`12SE1`) benchmark.

> **Validation Scope & Ongoing Testing:** These results cover the official 2-day summer `12SE1` benchmark (`2022-07-01` to `2022-07-03`) alongside automated unit, AD, and mass-conservation tests (and module-level Fortran parity harnesses against untouched EPA CMAQ v6.0, several of them in [`tools/`](../tools/)). **Additional testing is actively underway** for other seasons (e.g., winter nitrate regimes), multi-week simulations, additional domains, alternative mechanisms (`CRACMM2`/`CRACMM3`), and multi-GPU HPC runs.

---

## Benchmark Configuration & GPU Throughput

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
> They will be regenerated with the v3 bundle via [`runs/h200/`](../runs/h200/README.md) and published from a tagged release.

![H100 NVL 48-Hour Throughput and Precision Parity](results/h100nvl_48h_benchmark.png)

---

## 48h `12SE1` Parity Table (CMAQ-JAX v1.0.0 `fp64` vs. Official EPA CMAQ v6.0)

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

---

## Diagnostic Parity Figures

### Surface Diurnal Time Series (`O3`, `NO2`, `SO2`, `PM2.5`)

![48h Surface Time Series](results/eval_timeseries.png)

### 48-Hour Mean Surface Spatial Maps & Bias (`O3`, `PM2.5`)

![48h Surface Spatial Maps](results/eval_spatial_maps.png)

### Domain-Mean Vertical Profiles (Hours 24 & 48)

![Vertical Profiles](results/eval_vertical_profiles.png)

---

### Main Contributors to Remaining Differences

See [docs/TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md#3-exact-differences-vs-official-epa-cmaq-v60) for details:
- **Known upstream EPA CMAQ v6.0 Reverse-ISORROPIA II bug (`HCL` `+68.4%`, `HNO3` `+11.5%`, `ACLJ` wet dep `+54.3%` in the archived run, which had the bug fixed; the current default `isorropia_reverse_bugfix: false` reproduces it):** In EPA CMAQ v6.0's untouched Fortran `ISRP4R` (`CCTM/src/aero/aero6/isorev.f`, lines 590–740), the Sulfate-Poor reverse-mode branches (`CALCU8`, `CALCV7`, `CALCW13`—which cover nearly all coarse-mode sea-salt and dust cells) never copy `W(I) = WAER(I)` before calling `CALCACT` (unlike the Sulfate-Rich branches at lines 745–747 and 798–800). Because `W(1..8)` remains `0.0`, `CALCACT` (`isocom.f`, line 4758) mistakenly dispatches to `CALCACT1` (pure ammonium–sulfate only) instead of `CALCACT4` (full Na–Ca–K–Mg–Cl–NO₃–SO₄–NH₄), leaving $\gamma_{\text{HNO}_3}$ (`GAMA(10)`), $\gamma_{\text{HCl}}$ (`GAMA(11)`), and $\gamma_{\text{NH}_4\text{NO}_3}$ (`GAMA(5)`) frozen at their `0.1` initialization value instead of $\sim 0.9$–$1.3$. Since $A_4 \propto (\text{WATER}/\gamma_{\text{HCl}})^2$, this artificially suppresses EPA CMAQ's coarse-mode `HCl` equilibrium vapor pressure by $\sim 170$–$275\times$ (and `HNO3` by $\sim 85$–$140\times$). The archived run evaluated the physically consistent multi-component `CALCACT4` activity coefficients in coarse-mode reverse ISORROPIA II (now opt-in via `isorropia_reverse_bugfix: true`), while fine-mode `PM25_CL` (`+0.00%`, $R^2 = 0.9974$) and `PM25_NA` (`+1.22%`, $R^2 = 0.9996$) match EPA CMAQ closely.
- `float64` + `ROS3` gas solver (archived run) vs. EPA CMAQ v6.0 default `float32` + `EBI`. `chem_solver: ebi` now reproduces CMAQ's `EBI` for forward parity.
- In the archived run: no aerosol attenuation in inline `PHOT` (now on by default, `phot_aero_optics: true`) and hourly precomputation + linear interpolation of `STAGE` `Vd` and `BEIS4` (now evaluated every sync step, as in CMAQ). `Kz` is still interpolated in time from hourly fields.

---

## Reproducing This Evaluation & AD Verification

Download the official 2-day `12SE1` benchmark input and reference output datasets from the U.S. EPA CMAQ Data Warehouse (see [USEPA/CMAQ](https://github.com/USEPA/CMAQ)), then run using the bundled unified YAML config ([`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](../configs/12se1_cmaq_v6.0_benchmark_parity.yaml)):

```bash
# 1. Preprocess raw EPA 12SE1 NetCDF inputs (CPU)
python scripts/preprocess_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 2. Run 48-hour forward simulation (NVIDIA GPU; set run.precision: mixed on 24 GB GPUs).
#    The parity config uses chem_solver: ebi (CMAQ's solver); set ros3 to match the archived tables.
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
