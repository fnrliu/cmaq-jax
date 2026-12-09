# CMAQ-JAX (`cmaq-jax`) User Guide

This guide explains how **CMAQ-JAX** is structured and operated end-to-end: how [U.S. EPA CMAQ](https://github.com/USEPA/CMAQ) I/O API NetCDF inputs are preprocessed into compact `.npz` bundles, how to configure and execute simulations on **Linux HPC GPUs, local workstations, Google Colab, or CPU** using unified YAML/JSON configs, how options map to EPA CMAQ `run_cctm.csh`, and how to interpret the output files.

> **Release `v1.0.0` Scope:** CMAQ-JAX is verified against untouched [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) Fortran across 26 module-level harnesses (maintained in the development archive), the official 48-hour Southeast US (`12SE1`, summer) `cb6r5_ae7_aq` benchmark, and full 3D coupled `cracmm2`/`cracmm3` gas + aerosol + 1st/2nd-order AD tests. **Broader testing is still underway**—including additional domains, winter/multi-week episodes, and multi-GPU HPC scaling.

---

## 1. Overarching Program Structure & Dataflow

CMAQ-JAX separates slow one-time NetCDF/emission preprocessing (CPU) from fast JIT-compiled 3D integration and differentiation (GPU or CPU):

```text
EPA CMAQ v6.0 I/O API NetCDF Inputs (CPU)
  METCRO3D / METCRO2D / METDOT3D / GRIDCRO2D / LUFRAC_CRO
  ICON / BCON / OCEAN / DESID EMIS / PT3D / BEIS4 / LTNG / EPIC / OMI
        │
        ▼   scripts/preprocess_cmaq.py (or preprocess_12se1.py) --config case.yaml
Compact Hourly .npz Bundle
  grid.npz + init_state.npz + hourly/hour_0000.npz ... + resolved_config.json
        │
        ▼   scripts/run_12se1_gpu.py --config case.yaml
        │   (modes: forward | ddm | adjoint | hddm | hvp)
Simulation & Sensitivity Outputs
  Forward:     aconc_aelmo_hour_XXXX.npz, restart_hour_XXXX.npz, run_summary.json
  Sensitivity: {adjoint,ddm,hddm,hvp}_sensitivities.npz, run_summary.json
        │
        ├──► scripts/evaluate_12se1.py --config case.yaml
        │      eval_summary.json + parity figures vs. EPA CMAQ NetCDF
        │
        ├──► scripts/export_netcdf.py --input <out_dir> --output <out.nc>
        │      CF-1.8 / I/O API NetCDF export for forward & sensitivity outputs
        │
        ├──► scripts/view_npz.py <path.npz>
        │      Quick terminal summary & visualization of .npz bundles/outputs
        │
        └──► scripts/verify_12se1_sensitivities.py --config case.yaml
               sensitivity_verification.json (AD vs. FD + Taylor checks)
```

### Why `.npz` Bundles?
1. **Clean CPU/GPU split:** Heavy I/O API NetCDF parsing, `DESID` emission stream mapping, `PT3D` Briggs plume rise, `BEIS4`/`HRNO`, `SSEMIS`, `LTNG`, and `WBDUST` run once on a CPU node; GPU nodes only stream lightweight NumPy arrays (`~35 MB/hour` for `12SE1`) with background prefetching.
2. **Differentiable control exposure:** Preprocessed hourly emissions (`emis`, `nr_emis`, `aero_emis`) enter `driver_3d.py` as clean JAX arrays, enabling exact 1st- and 2nd-order sensitivities w.r.t. domain-wide or 2D spatially resolved emissions.
3. **Online feedbacks kept live on GPU:** Inline photolysis (`PHOT` + `PHOT_CLD`), `STAGE` Emerson (2020) aerosol `Vd`, `ABFLUX` EPIC `NH3` bidirectional soil-canopy exchange, `CLDPROC`/`AQCHEM`, `HETCHEM`, `ROS3`, and `AERO7` all run **online** inside the differentiable GPU step.

---

## 2. Stage 1 — Input Preprocessing (CMAQ I/O API NetCDF → `.npz`)

`scripts/preprocess_cmaq.py` (generalized domain/projection preprocessor, including `LATGRD3` Lat-Lon grids) and `scripts/preprocess_12se1.py` read standard CMAQ-ready I/O API NetCDF files (following EPA `run_cctm_Bench_2022_12SE1.csh` directory conventions with recursive glob fallback) and write a portable `.npz` bundle.

### Expected Raw CMAQ Inputs

| Category | CMAQ File(s) | Required? | Notes |
| :--- | :--- | :---: | :--- |
| **Meteorology (MCIP)** | `METCRO3D`, `METCRO2D`, `METDOT3D`, `GRIDCRO2D`, `LUFRAC_CRO` | Yes | Staggered winds (`UWINDC`/`VWINDC`), `DENSA_J`, `TA`, `PRES`, `QV`, `QC`/`QR`/`QS`/`QG`, PBL/surface met, land use. |
| **Initial & Boundary** | `ICON`, `BCON`, `OCEAN` | Yes | 3D initial state, lateral perimeter `BCON`, surf/open ocean fraction. |
| **Surface Emissions** | Gridded `EMIS` + `CMAQ_Control_DESID*.nml` | Yes | Mapped via CMAQ `DESID` rules; `NH3_FERT` auto-subtracted when `ABFLUX` is active (`CTM_BIDI_FERT_NH3=Y`). |
| **Elevated Point / Fire** | Inline `PT3D` stack groups & hourly streams | Optional | Enabled by default (`disable_pt3d: false`); Briggs plume rise vertically distributes into 3D emissions. |
| **Biogenics (`BEIS4`)** | `BEIS_NORM_EMIS` (+ optional `BEIS_SOILINP`) | Optional | Computes BVOCs + `HRNO` soil NO. |
| **Lightning & Dust** | `LTNG` / `LTNG_AllParms`, `pv_avg.dat` / `npv_avg.dat` | Optional | Controlled by `disable_ltng` and `enable_wbdust` / `disable_brown_veg`. |
| **EPIC `NH3` Bidi** | `E2C_SOIL`, daily `E2C_CHEM`, `E2C_LU` | Optional | Required when `enable_abflux: true` (`depv_scheme: stage`). |
| **Photolysis OMI** | `OMI_1979_to_*.dat` | Bundled / Override | Defaults to CMAQ OMI table; override via `omi`. |

### Structure of the Generated `.npz` Bundle

```text
bundle_12se1_48h/
├── grid.npz                # dx1, dx2 [m], x3face (nz+1,), msfd2 (ny+1, nx+1)
├── init_state.npz          # Initial State3D (conc, aero mass/num/srf, nr_conc, abflux_state)
├── resolved_config.json    # Exact preprocessing options recorded automatically
└── hourly/
    ├── hour_0000.npz       # Met3D arrays for hour 0 (winds, rhoj, T, P, emis, vd, phot_met, cloud_met, ...)
    ├── hour_0001.npz
    └── ...                 # N+1 frames for an N-hour run (hour N provides met_end interpolation)
```

---

## 3. Stage 2 — Running Simulations (HPC GPUs, Workstation, Colab, CPU)

All scripts accept `--config <file.yaml|file.json>`, with strict precedence:
`built-in defaults < shared section < stage section < explicit CLI flags`.

```bash
# 1. Preprocess raw CMAQ NetCDFs into an hourly .npz bundle (CPU)
python scripts/preprocess_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 2. Run 3D forward simulation (GPU or CPU)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 3. Evaluate against EPA CMAQ v6.0 NetCDF reference (CPU)
python scripts/evaluate_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 4. Verify 1st/2nd-order AD self-consistency & Taylor accuracy (GPU)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/verify_12se1_sensitivities.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml
```

Override any config option inline from the CLI (e.g., quick 1-hour test or switching mode):
```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml \
  --hours 1 --mode adjoint --output-dir ./outputs/adj_1h_test
```

### Execution Modes (`run.mode`)

| Mode | Math Computed | Output File | Typical Use Case |
| :--- | :--- | :--- | :--- |
| `forward` | 3D state trajectory (`ACONC`, `AELMO`, `DRYDEP`, `WETDEP`, restarts) | `aconc_aelmo_hour_XXXX.npz`, `restart_hour_XXXX.npz` | Standard CTM simulation & EPA parity evaluation |
| `ddm` | 1st-order forward directional derivative `dJ/du · v` (`jax.jvp`) | `ddm_sensitivities.npz` | Sensitivity of receptor/domain metrics to a few emission perturbations (zero trajectory stacking) |
| `adjoint` | 1st-order reverse gradient `∇_u J` and `∇_{c0} J` (host-offloaded checkpointing) | `adjoint_sensitivities.npz` | Full 2D spatial emission source-receptor footprints (`spatial_controls: true`) & 4D-Var inversions |
| `hddm` | 2nd-order forward directional derivative `d²J/du²[v, v]` (`jvp(jvp)`) | `hddm_sensitivities.npz` | Nonlinear chemistry curvature & quadratic Taylor emission response |
| `hvp` | 2nd-order reverse Hessian-vector product `H · v` (host-offloaded checkpointing) | `hvp_sensitivities.npz` | Second-order optimization (Newton-CG) & nonlinear cross-species interactions |

---

### Platform Setup: Linux HPC GPUs, Workstations, Google Colab & CPU

#### A. Linux HPC Cluster / Workstation with NVIDIA GPUs (Slurm + CUDA 12)

1. **Install in a clean Python 3.12 environment on a login/GPU node:**
   ```bash
   uv venv --python 3.12
   uv pip install --python .venv/bin/python -e ".[dev]"
   uv pip install --python .venv/bin/python "jax[cuda12]"
   ```
   Verify GPU visibility on a compute node:
   ```bash
   .venv/bin/python -c "import jax, cmaq_jax; print(jax.devices())"
   ```

2. **Recommended HPC practices:**
   - **Split CPU and GPU jobs:** Run `preprocess_12se1.py` and `evaluate_12se1.py` on cheap CPU partitions; submit `run_12se1_gpu.py` to a single-GPU node (A100, H100, L4, or V100 with `float64` support). *(Current release targets 1 GPU per run; multi-GPU domain decomposition via `jax.sharding` is planned.)*
   - **Always set `XLA_PYTHON_CLIENT_PREALLOCATE=false`** so JAX allocates VRAM dynamically rather than grabbing 75% up front.
   - **Point `cache_dir` (`--cache-dir`) to fast shared scratch** (e.g., `/scratch/$USER/cmaq_jax_xla_cache`) so subsequent jobs skip XLA cold compilation.
   - **Handle cluster walltime limits cleanly** using `restart_every: 24` and resuming the next job with `--resume-from <out_dir>/restart_hour_0024.npz --start-hour 24`.

3. **Example Slurm GPU Job Script (`submit_cmaq_jax.slurm`):**
   ```bash
   #!/bin/bash
   #SBATCH --job-name=cmaq-jax-12se1
   #SBATCH --partition=gpu
   #SBATCH --gres=gpu:a100:1
   #SBATCH --cpus-per-task=8
   #SBATCH --mem=64G
   #SBATCH --time=02:00:00
   #SBATCH --output=logs/%x_%j.out

   export XLA_PYTHON_CLIENT_PREALLOCATE=false
   source .venv/bin/activate

   python scripts/run_12se1_gpu.py \
     --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml \
     --cache-dir /scratch/$USER/cmaq_jax_xla_cache
   ```

#### B. Google Colab (L4 24 GB / A100 40–80 GB)
Keep Colab's preinstalled CUDA `jax` intact by installing with `--no-deps`:
```bash
pip install --no-deps git+https://github.com/fnrliu/cmaq-jax.git
pip install equinox netCDF4 pyyaml
```
See [`notebooks/cmaq_jax_12se1_colab.ipynb`](../notebooks/cmaq_jax_12se1_colab.ipynb) for an end-to-end walkthrough (bundled 48h `12SE1` evaluation figures and optional live `12SE1` execution).

#### C. Local CPU (macOS / Linux)
- Run the standalone pytest verification suite (`pytest tests/test_higher_order_ad.py tests/test_ros3_and_ad.py`) to verify installation and sparse-LU 1st/2nd-order AD.
- For CPU dry-runs of small bundles, pass `--no-checkpoint-chunks --no-checkpoint-operators --chem-chunk-size 512`.

### GPU Chunking & Precision Profiles (`run.chunking`, `run.precision`)

| GPU / Device | Recommended Precision | Forward `chem_chunk_size` | Adjoint / HVP `chem_chunk_size` | `aero_chunk_z` | Notes |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **NVIDIA H100 NVL / H100 80–94 GB** | `fp64` | `16384` | `2048`–`4096` | `35` (fwd) / `5` (adj) | `28.1 s/hr` warm `fp64` on 12SE1 (`11.3 GB` VRAM, `no_checkpoint_* : true` for fwd). |
| **NVIDIA A100 40–80 GB** | `fp64` | `8192`–`16384` | `2048` | `5` (fwd) / `1` (adj) | Keep chunk & operator checkpointing enabled (`false`) for adjoint/HVP. |
| **NVIDIA L4 24 GB** | `mixed` (fwd) | `1024`–`2048` | `1024` | `5` (fwd) / `1` (adj) | `132.0 s/hr` warm (`8.8 GB` VRAM); max hourly surface domain-mean diff vs. `fp64` is `0.003 ppb` `O3` / `0.009 ug/m^3` `PM2.5`. |
| **CPU (testing)** | `fp64` | `512`–`1024` | `512` | `1` | Set `no_checkpoint_chunks: true` and `no_checkpoint_operators: true`. |

---

## 4. Configuration Reference (Mirrored to EPA CMAQ `run_cctm.csh`)

See annotated templates in [`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](../configs/12se1_cmaq_v6.0_benchmark_parity.yaml) and [`configs/12se1_atlanta_o3_adjoint.yaml`](../configs/12se1_atlanta_o3_adjoint.yaml). Both `.yaml` and `.json` formats are supported identically.

### Preprocessing Options (`preprocess:`)

| CMAQ-JAX Config Key | EPA CMAQ Equivalent | Default | Meaning |
| :--- | :--- | :---: | :--- |
| `input_dir`, `output_dir` | `INPDIR`, bundle output | *(required)* | Raw CMAQ input tree and output `.npz` bundle directory. |
| `dates` | `START_DATE`..`END_DATE` | `["2022-07-01", "2022-07-02"]` | List or comma-separated `YYYY-MM-DD` dates to stitch. |
| `mech` | `MECH` | `"cb6r5_ae7_aq"` | Mechanism name: `cb6r5_ae7_aq`, `cracmm2`, or `cracmm3` (auto-detected from `grid.npz` at runtime). |
| `depv_scheme` | `M3DRY` vs `STAGE` | `"m3dry"` | Dry deposition module (`"stage"` recommended for CMAQ v6.0 parity). |
| `online_aero_depv` | `STAGE` Emerson (2020) | `false` | Pack `StageAeroDepMet2D` so aerosol `Vd` updates online on GPU. |
| `enable_abflux` | `CTM_ABFLUX` | `false` | Enable STAGE EPIC `NH3` bidirectional exchange (requires `stage`). |
| `no_bidi_fert_nh3` | `CTM_BIDI_FERT_NH3=N` | `false` | When `false` (default), subtracts DESID `NH3_FERT` if `ABFLUX` is on. |
| `disable_beis4` / `disable_soil_no` | `CTM_BIOGEMIS_BE` | `false` / `false` | Toggle inline `BEIS4` BVOCs and `HRNO` soil NO. |
| `disable_pt3d` / `pt3d_ipvert` | `CTM_PT3DEMIS` / `IPVERT` | `false` / `0` | Toggle elevated point/fire plumes (`0`=Turner, `1`=Gillani). |
| `disable_ssemis` / `disable_ltng` | Sea-spray / `CTM_LTNG_NO` | `false` / `false` | Toggle inline sea-spray aerosols and lightning `NO`. |
| `enable_wbdust` / `disable_brown_veg` | `CTM_WB_DUST` / `CTM_BROWN_VEG` | `false` / `false` | Toggle windblown dust and PV/NPV brown-vegetation scaling. |
| `enable_pvo3` | `CTM_PVO3` | `false` | Pack potential vorticity fields for upper-tropospheric `O3` scaling. |
| `disable_cldproc` | `CTM_CLD_PROC` | `false` | Skip packing `CloudMet3D` (disables both `CLDPROC` and `PHOT_CLD`). |

### Execution, Physics & Sensitivity Options (`run:`)

| CMAQ-JAX Config Key | EPA CMAQ Equivalent | Default | Meaning |
| :--- | :--- | :---: | :--- |
| `mode` | Forward / `DDM3D` / Adjoint | `"forward"` | `forward`, `ddm`, `adjoint`, `hddm`, or `hvp`. |
| `precision` | `float64` vs. `mixed` | `"fp64"` | `"fp64"` (full `float64`) or `"mixed"` (Tier-1 transport/state in `float32`; stiff physics & accumulators in `float64`). |
| `volinorg_stop_grad_coarse_rev` | AD stability guard | `"auto"` | `"auto"` enables stop-gradient through coarse-mode reverse ISORROPIA in sensitivity modes (bit-identical forward, stable multi-hour adjoint). |
| `start_hour`, `hours` | `STTIME`, `NSTEPS` | `0`, `48` | Starting bundle hour index and number of hours to simulate. |
| `dt_sec`, `steps_per_hour` | Fixed sync `TSTEP` | `300.0`, `12` | Fixed synchronization step `[s]` and steps per hour. |
| `restart_every`, `restart_hours`, `resume_from` | `CGRID` restart | `24`, `null`, `null` | Periodic checkpoint interval `[hours]`, explicit end-of-hour list (e.g. `"15,24,48"`), and `restart_hour_XXXX.npz` path for matched restarts (`start_hour > 0` warns if omitted). |
| `disable_aero` / `disable_grav_setl` | `AERO7` / `CTM_GRAV_SETL` | `false` / `false` | Toggle modal aerosol dynamics and gravitational settling. |
| `disable_cldproc` / `disable_pvo3` | `ACM_AE7` / `CTM_PVO3` | `false` / `false` | Override cloud processing or `PVO3` at runtime. |
| `disable_phot_cloud_optics` / `disable_phot_acm_cloud` | `PHOT_CLD` / `USE_ACM_CLOUD` | `false` / `false` | Toggle `QR`/`QS`/`QG` cloud optics and 2-pass convective attenuation. |
| `disable_online_aero_depv` / `disable_abflux` | `STAGE` aero `Vd` / `CTM_ABFLUX` | `false` / `false` | Disable online `STAGE` aerosol `Vd` or `NH3` bidi even if in bundle. |
| `cmaq_m8_compat` | ISORROPIA `CALCM8` clamp | `false` | Opt-in marine `NaNO3`/`NaCl` clamping for tightest CMAQ v6.0 parity. |
| `enable_sfc_hono` | `CTM_SFC_HONO` | `false` | Enable coupled surface heterogeneous `2 NO2 -> HONO + HNO3` reaction in `VDIFF` (`--enable-sfc-hono`). |
| `rtol`, `atol`, `ros3_max_steps` | `ROS3` tolerances | `1e-3`, `1e-9`, `128` | Stiff gas solver tolerances (`atol=1e-7`, `max_steps=32` is ~2× faster). |
| `*_max_substeps` / `*_n_substeps` | Substep limits | `64/16/32/11` | Bounded CFL budgets (set `*_n_substeps` for fixed jump-free AD). |
| `objective` | Sensitivity metric `J` | `"o3_pm25"` | Objective: `o3` `[ppbV]`, `pm25` `[ug m^-3]`, `o3_pm25`, `species`, `ddep`, or `wdep`. |
| `objective_species` | Target species | `null` | Comma-separated species for `objective: species|ddep|wdep` (e.g. `"NO2"`, `"NH3"`, `"ASO4"`, `"PM25"`). |
| `vertical_layer` / `vertical_weights` | Column / AK weights | `null` / `null` | Single layer `k` or vertical/3D averaging kernel (`.npy`/`.npz`/CSV) for satellite columns (e.g. TEMPO/TROPOMI). |
| `ctrl_species` | `DDM` emission controls | `["NO","NO2","SO2","NH3"]` | Gas, NR, `aero_table` species (e.g. `AEC,APOC,ASO4`), or `AERO_ALL` scaled by `u` (nominal `1.0`). |
| `aero_emis_scale_moments` | Aerosol moment scaling | `true` | Proportionally scale `aero_emis.num`/`srf` when scaling `aero_emis.mass` (`--no-aero-emis-scale-moments` disables). |
| `emis_layer_mode` | Surface vs. elevated | `"all"` | Which emission layers to scale: `all`, `surface` (layer 0), or `elevated` (layers `1:`). |
| `receptor_y`, `receptor_x`, `receptor_radius` | Receptor mask | `null`, `null`, `0` | Domain mean if `null`; else `(2r+1) x (2r+1)` box centered at `(iy, ix)`. |
| `objective_hours` | Temporal window | `null` | Half-open bundle hour window `"START:END"` (e.g., `"15:23"`). |
| `spatial_controls` | 2D adjoint footprint | `false` | `false`: `(n_ctrl,)` domain-uniform; `true`: `(ny, nx, n_ctrl)` 2D map. |
| `tangent_weights`, `tangent_hours` | DDM/HDDM/HVP tangent | `null`, `null` | Per-species `SPEC:VAL` weights (e.g. `"NO:-0.2,NO2:-0.2"`) and active hours (e.g. `"15:23"`). |
| `tangent_mask`, `tangent_file`, `state0_tangent` | Custom tangent arrays | `null` | 2D `(ny, nx)` mask, full tangent array (`.npy`/`.npz`), and initial-state tangent `.npz`. |
| `save_full_state0_grad` | Full 3D IC sensitivities | `false` | Save 3D `state0_grad_conc`, `state0_grad_aero_mass`, `state0_grad_nr` (and `state0_hvp_*` in HVP mode) for `export_netcdf.py`. |

---

## 5. Stage 3 — Interpreting Output Files

Every stage automatically writes `<output_dir>/resolved_config.json` alongside its outputs.

### Forward Mode (`mode: forward`)

| File | Contents, Shapes & Units |
| :--- | :--- |
| `aconc_aelmo_hour_XXXX.npz` | Hourly-averaged fields (`float32`):<br>• `gas_aconc`: `(nz, ny, nx, 155)` **`[ppmV]`** (multiply by `1000` for `ppbV`) — layer `0` is surface; names in `gas_species`<br>• `nr_aconc`: `(nz, ny, nx, 11)` **`[ppmV]`** (`NH3`, semivolatile OA vapors); names in `nr_species`<br>• `aelmo_PM25_TOT`, `aelmo_PM25_SO4`, `aelmo_PM25_NO3`, `aelmo_PM25_NH4`, `aelmo_PM25_OM`, `aelmo_PM25_EC`, `aelmo_PM25_NA`, `aelmo_PM25_CL`, `aelmo_PM25_SOIL`, `aelmo_PM10_TOT`: `(nz, ny, nx)` **`[ug m^-3]`**<br>• `ddep`: `(ny, nx, 155)` gas dry deposition `[ppmV·m]` (or `[kg ha^-1]` if `dd_conv` used); `nr_ddep`: `(ny, nx, 11)`; `aero_ddep_mass`: `(ny, nx, 56, 3)` `[ug m^-2]`<br>• `wdep`: `(ny, nx, 155)` **`[kg ha^-1]`**; `nr_wdep`: `(ny, nx, 11)` `[kg ha^-1]`; `aero_wdep_mass`: `(ny, nx, 56, 3)` `[kg ha^-1]`; `hp_wdep`: `(ny, nx)` `[mm mol L^-1]`<br>• `nh3_bidi_emis`, `nh3_bidi_emis_ag`, `nh3_bidi_emis_bio`: `(ny, nx)` bidirectional `NH3` emission components (when `ABFLUX` is active) |
| `restart_hour_XXXX.npz` | Full `float64` instantaneous 3D prognostic `State3D` checkpoint (gas `conc`, `nr_conc`, `aero` mass/num/srf, cumulative `ddep`/`wdep`, `xy_first`, `abflux_state`) for exact bit-clean restarts or 3D `CGRID` evaluation. |
| `run_summary.json` | Device name, grid shape, active physics flags, cold compile time, per-hour wall times, `ROS3` step-exhaustion diagnostics (`ros3_unfinished_cells_total`, `ros3_max_shortfall_s`, `ros3_max_steps_used`), and peak GPU VRAM `[GB]`. |

### Sensitivity Modes (`adjoint`, `ddm`, `hddm`, `hvp`)

Controls `u` are **dimensionless multiplicative emission scaling factors** evaluated at nominal `u = 1.0`. Therefore:
- A 1st-order sensitivity `∂J / ∂u` has the **same physical units as `J`** (`[ppbV]` for `o3`, `[ug m^-3]` for `pm25`) per `100%` fractional emission change (multiply by `0.10` for the linear response to a `+10%` emission increase).
- For `spatial_controls: true`, `total_grad[iy, ix, k]` is the contribution of grid cell `(iy, ix)`'s emissions of species `k` summed across all simulated hours, so `sum_{iy, ix} total_grad[iy, ix, k]` equals the domain-uniform sensitivity `total_grad_by_species[k]`.

| Mode | Output File | Key Arrays & Shapes |
| :--- | :--- | :--- |
| `adjoint` | `adjoint_sensitivities.npz` | `loss ()`, `hour_grads (n_hours, [ny, nx,] n_ctrl)`, `total_grad ([ny, nx,] n_ctrl)`, `total_grad_by_species (n_ctrl,)`, `ctrl_species (n_ctrl,)`, `state0_grad_o3_sfc (ny, nx)`, `state0_grad_no2_sfc (ny, nx)`, `state0_grad_isop_sfc (ny, nx)`, `receptor_mask (ny, nx)` |
| `ddm` | `ddm_sensitivities.npz` | `loss ()`, `loss_dot ()` (`dJ/du · v`), `ctrl_species`, `tangent`, `receptor_mask` |
| `hddm` | `hddm_sensitivities.npz` | `loss ()`, `d1_loss ()`, `d2_loss ()` (`d²J/du²[v, v]`), `ctrl_species`, `tangent` |
| `hvp` | `hvp_sensitivities.npz` | `loss ()`, `loss_dot ()`, `hour_grads`, `hour_hvps`, `total_grad`, `total_hvp`, `total_grad_by_species`, `total_hvp_by_species` |

### Quick Python Snippets to Inspect & Plot Outputs

```python
import numpy as np
import matplotlib.pyplot as plt

# 1. Inspect hourly surface O3 [ppbV] and PM2.5 [ug m^-3] from a forward run
with np.load("outputs/fwd_48h/aconc_aelmo_hour_0018.npz") as d:
    gas_names = [str(s) for s in d["gas_species"]]
    o3_ppb = d["gas_aconc"][0, :, :, gas_names.index("O3")] * 1.0e3  # layer 0 = surface
    pm25 = d["aelmo_PM25_TOT"][0]
    print(f"Surface O3 mean={o3_ppb.mean():.2f} ppbV | PM2.5 mean={pm25.mean():.2f} ug/m3")

# 2. Plot a 2D spatial receptor adjoint footprint (dO3 / dE_NO)
with np.load("outputs/adj_atlanta_o3/adjoint_sensitivities.npz") as d:
    species = [str(s) for s in d["ctrl_species"]]
    d_no = d["total_grad"][:, :, species.index("NO")]  # [ppbV per 100% local NO change]
    vmax = np.max(np.abs(d_no))
    plt.imshow(d_no, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    plt.colorbar(label="d(O3_Atlanta) / d(scale_NO) [ppbV]")
    plt.title("Atlanta Surface O3 Adjoint Sensitivity to Local NO Emissions")
    plt.show()
```

---

## 6. Related Documentation

- **[docs/EVALUATION_12SE1.md](EVALUATION_12SE1.md)** — Full 48-hour EPA CMAQ v6.0 `12SE1` parity metrics and AD verification results.
- **[docs/TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md)** — `sciproc.F` operator map, Markowitz sparse-LU & implicit AD engineering, exact differences vs. EPA CMAQ v6.0, and CRACMM roadmap.
- **[configs/README.md](../configs/README.md)** — Ready-to-use YAML config templates and override conventions.
