# CMAQ-JAX (`cmaq-jax`) User Guide

This guide explains how **CMAQ-JAX** is structured and operated end-to-end: how [U.S. EPA CMAQ](https://github.com/USEPA/CMAQ) I/O API NetCDF inputs are preprocessed into compact `.npz` bundles, how to configure and execute simulations on **Linux HPC GPUs, local workstations, Google Colab, or CPU** using unified YAML/JSON configs, how options map to EPA CMAQ `run_cctm.csh`, and how to interpret the output files.

> **Scope:** CMAQ-JAX is verified against untouched [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) Fortran across module-level harnesses (several in [`tools/`](../tools/), the rest in the development archive), the official 48-hour Southeast US (`12SE1`, summer) `cb6r5_ae7_aq` benchmark, and full 3D coupled `cracmm2`/`cracmm3` gas + aerosol + 1st/2nd-order AD tests. **Broader testing is still underway**—including additional domains, winter/multi-week episodes, and multi-GPU HPC scaling.

---

## Install

The runtime tables for `cb6r5_ae7_aq`, `cracmm2`, `cracmm3`, `BEIS4`, `STAGE` and inline photolysis (about 8 MB) are included in `src/cmaq_jax/data/`, so you don't need to clone [USEPA/CMAQ](https://github.com/USEPA/CMAQ).

### macOS or Linux (CPU)

```bash
git clone https://github.com/fnrliu/cmaq-jax.git
cd cmaq-jax
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
```

### Linux with an NVIDIA GPU (CUDA 12)

In the cloned `cmaq-jax` folder:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
uv pip install --python .venv/bin/python "jax[cuda12]"
```

### Google Colab

These commands keep Colab's preinstalled CUDA `jax`:

```bash
pip install --no-deps git+https://github.com/fnrliu/cmaq-jax.git
pip install equinox netCDF4 pyyaml
```

For cluster jobs, Colab notebooks and CPU tests, see [Platform Setup](#platform-setup-linux-hpc-gpus-workstations-google-colab--cpu).

---

## First run

This runs EPA's 48-hour `12SE1` benchmark.

1. Download the benchmark inputs and reference outputs (see [Reproducing This Evaluation](EVALUATION_12SE1.md#reproducing-this-evaluation--ad-verification)).
2. In [`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](../configs/12se1_cmaq_v6.0_benchmark_parity.yaml), set `input_dir` (under `preprocess:`) and `ref_dir` (under `evaluate:`) to your download folders.
3. In the `cmaq-jax` folder, run `source .venv/bin/activate`, then:

```bash
# 1. Preprocess EPA CMAQ I/O API NetCDFs -> hourly .npz bundle (CPU)
python scripts/preprocess_cmaq.py configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 2. Run 48h forward simulation (NVIDIA GPU)
python scripts/run_12se1_gpu.py configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 3. Evaluate against EPA CMAQ v6.0 NetCDF outputs (CPU)
python scripts/evaluate_12se1.py configs/12se1_cmaq_v6.0_benchmark_parity.yaml
```

This config uses the `EBI` chemistry solver, as in the main results in [EVALUATION_12SE1.md](EVALUATION_12SE1.md#48-hour-accuracy-v11). For the `ROS3` version of step 2, use [`configs/run_12se1.yaml`](../configs/run_12se1.yaml).

For the adjoint and Hessian-vector product runs, see [SENSITIVITY_ATLANTA.md](SENSITIVITY_ATLANTA.md).

---

## 1. Overarching Program Structure & Dataflow

CMAQ-JAX separates slow one-time NetCDF/emission preprocessing (CPU) from fast JIT-compiled 3D integration and differentiation (GPU or CPU):

![CMAQ-JAX workflow diagram](scheme.jpeg)

```text
EPA CMAQ v6.0 I/O API NetCDF Inputs (CPU)
  METCRO3D / METCRO2D / METDOT3D / GRIDCRO2D / LUFRAC_CRO
  ICON / BCON / OCEAN / DESID EMIS / PT3D / BEIS4 / LTNG / EPIC / OMI
        │
        ▼   scripts/preprocess_cmaq.py --config case.yaml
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
1. **Clean CPU/GPU split:** Heavy I/O API NetCDF parsing, `DESID` emission stream mapping, `PT3D` Briggs plume rise, `HRNO` soil NO, `SSEMIS`, `MGEMIS` marine DMS, `LTNG`, and `WBDUST` run once on a CPU node; GPU nodes only stream NumPy arrays (about `230 MB/hour` for the v3 `12SE1` bundle: `11.3 GB` over 49 hourly files) with background prefetching.
2. **Differentiable control exposure:** Preprocessed hourly emissions (`emis`, `nr_emis`, `aero_emis`) enter `driver_3d.py` as clean JAX arrays, enabling exact 1st- and 2nd-order sensitivities w.r.t. domain-wide or 2D spatially resolved emissions.
3. **Online feedbacks kept live on GPU:** Inline photolysis (`PHOT` + `PHOT_CLD` + aerosol optics + per-step solar geometry, spectral surface albedo, OMI daily-map timing, seasonal `MIN_STRATO3_FRAC`, and dry-air density), per-step vertical eddy diffusivity `Kz` (`GET_MET -> EDDYX`), `BEIS4` BVOCs and `STAGE` gas `Vd` every sync step (as CMAQ's `GET_BEIS`/`GET_DEPV`), `STAGE` Emerson (2020) aerosol `Vd`, `ABFLUX` EPIC `NH3` bidirectional soil-canopy exchange, `CLDPROC`/`AQCHEM`, `HETCHEM`, `ROS3`, and `AERO7` all run **online** inside the differentiable GPU step.

---

## 2. Stage 1 — Input Preprocessing (CMAQ I/O API NetCDF → `.npz`)

`scripts/preprocess_cmaq.py` (generalized domain/projection preprocessor, including `LATGRD3` Lat-Lon grids) reads standard CMAQ-ready I/O API NetCDF files (following EPA `run_cctm_Bench_2022_12SE1.csh` directory conventions with recursive glob fallback) and writes a portable `.npz` bundle. `scripts/preprocess_12se1.py` is a wrapper around it, kept so that old commands still work.

### Expected Raw CMAQ Inputs

| Category | CMAQ File(s) | Required? | Notes |
| :--- | :--- | :---: | :--- |
| **Meteorology (MCIP)** | `METCRO3D`, `METCRO2D`, `METDOT3D`, `GRIDCRO2D`, `LUFRAC_CRO` | Yes | Staggered winds (`UWINDC`/`VWINDC`), `DENSA_J`, `TA`, `PRES`, `QV`, `QC`/`QR`/`QS`/`QG`, PBL/surface met, land use. |
| **Initial & Boundary** | `ICON`, `BCON`, `OCEAN` | Yes | 3D initial state, lateral perimeter `BCON`, surf/open ocean fraction (`OCEAN` also drives `SSEMIS` and `MGEMIS` DMS). |
| **Surface Emissions** | Gridded `EMIS` + `CMAQ_Control_DESID*.nml` | Yes | Mapped via CMAQ `DESID` rules; `NH3_FERT` auto-subtracted when `ABFLUX` is active (`CTM_BIDI_FERT_NH3=Y`). |
| **Elevated Point / Fire** | Inline `PT3D` stack groups & hourly streams | Optional | Enabled by default (`pt3d: true`); Briggs plume rise vertically distributes into 3D emissions. |
| **Biogenics (`BEIS4`)** | `BEIS_NORM_EMIS` (+ optional `BEIS_SOILINP`) | Optional | Computes BVOCs (per sync step on the GPU by default) + `HRNO` soil NO. |
| **Lightning & Dust** | `LTNG` / `LTNG_AllParms`, `pv_avg.dat` / `npv_avg.dat` | Optional | Controlled by `ltng`, `wbdust` and `brown_veg`. |
| **EPIC `NH3` Bidi** | `E2C_SOIL`, daily `E2C_CHEM`, `E2C_LU` | Optional | Required when `abflux: true` (`depv_scheme: stage`). |
| **Photolysis OMI** | `OMI_1979_to_*.dat` | Bundled / Override | Defaults to CMAQ OMI table; override via `omi`. |

### Structure of the Generated `.npz` Bundle

A bundle built by the current preprocessor is the v3 bundle; check its `BUNDLE_MANIFEST.txt` (`Marine DMS (MGEMIS) : True`, `beis4_per_step=True, stage_gas_per_step=True`). Rebuild bundles made before those changes; the configs' default `./data/bundle_12se1_48h` path does not tell the versions apart. Instead of rebuilding, you can set `bundle_dir` to the shared `bundle_12se1_48h_v3` (see [`runs/h200/README.md`](../runs/h200/README.md)).

```text
bundle_12se1_48h/
├── grid.npz                # dx1, dx2 [m], x3face (nz+1,), msfd2, lat/lon, purb, phot_alb_ref/scheme, phot_omi_* daily maps
├── init_state.npz          # Initial State3D (conc, aero mass/num/srf, nr_conc, abflux_state)
├── resolved_config.json    # Exact preprocessing options recorded automatically
├── BUNDLE_MANIFEST.txt     # Human-readable summary of inputs and physics (e.g. MGEMIS, per-step BEIS4/STAGE, phot albedo/OMI)
├── beis_soilout.npz        # Soil NO restart state (when soil NO is enabled)
└── hourly/
    ├── hour_0000.npz       # Met3D arrays for hour 0 (winds, rhoj, T, P, emis, vd, phot_met, cloud_met, ustar/hfx/lh, ...)
    ├── hour_0001.npz
    └── ...                 # N+1 frames for an N-hour run (hour N provides met_end interpolation)
```

> **Patching an existing v3 bundle without rebuilding hourly files:** Existing v3 bundles lack `phot_alb_ref` (land-use albedo weights) and `phot_omi_*` (daily OMI ozone maps) in `grid.npz`. Run `python tools/add_phot_albedo_to_bundle.py <config.yaml>` (pointing to the v3 bundle and `LUFRAC_CRO`) to write `grid_with_albedo.npz` and `BUNDLE_MANIFEST_with_albedo.txt` beside the untouched originals, then use that updated `grid.npz` (e.g., via a symlinked bundle directory or local copy).

---

## 3. Stage 2 — Running Simulations (HPC GPUs, Workstation, Colab, CPU)

The four workflow scripts (`preprocess_cmaq.py`, `run_12se1_gpu.py`, `evaluate_12se1.py`, `verify_12se1_sensitivities.py`) take **exactly one argument: the path to a YAML/JSON config file**, given positionally or as `--config <file>`. They have no per-option command-line flags: any other command-line argument is rejected, and so is any unknown config key. Option values resolve as
`built-in defaults < shared: section < stage section`.

Three small utilities are the exception and take ordinary command-line flags (see [Command-Line Utilities](#command-line-utilities) below).

For the preprocess, run and evaluate commands, see [First run](#first-run). The same config also has a verify stage:

```bash
# Verify 1st/2nd-order AD self-consistency & Taylor accuracy (GPU)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python scripts/verify_12se1_sensitivities.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml
```

To change an option (for example, a quick 1-hour adjoint test), copy the config and edit its keys. Every stage records the options it actually used in `<output_dir>/resolved_config.json`.
```yaml
# configs/my_adj_1h_test.yaml: a copy of the benchmark config with these run: keys changed
run:
  output_dir: ./outputs/adj_1h_test
  mode: adjoint
  hours: 1
```
```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python scripts/run_12se1_gpu.py configs/my_adj_1h_test.yaml
```

### Command-Line Utilities

Three helper scripts keep ordinary command-line flags:

| Script | Purpose | Example |
| :--- | :--- | :--- |
| `scripts/export_netcdf.py` | Converts `.npz` outputs to CF-1.8 NetCDF-4, or to I/O API `CCTM_CGRID`/`CCTM_MEDIA_CONC` files with `--cgrid`/`--media-conc`. | `python scripts/export_netcdf.py --input ./outputs/fwd_48h --output fwd_48h.nc --bundle-dir ./data/bundle_12se1_48h` |
| `scripts/view_npz.py` | Quick inspection and plots of bundles and outputs. | `python scripts/view_npz.py ./outputs/fwd_48h --species O3 --hour 18 --out o3_h18.png` |
| `scripts/verify_hvp_bruteforce_sweep.py` | Brute-force forward emission sweep that checks HVP curvature. | See section 2 of [SENSITIVITY_ATLANTA.md](SENSITIVITY_ATLANTA.md). |

`export_netcdf.py` and `view_npz.py` only post-process existing outputs, so their flags never overlap with model options. `verify_hvp_bruteforce_sweep.py` is different: it **runs the model**, with its physics and solver settings given as flags. Keep those flags consistent by hand with the HVP config being checked (`precision`, `rtol`/`atol`/`ros3_max_steps`, `isorropia_reverse_bugfix`, `isorropia_p13`, `isorropia_reverse`, `sfc_hono`, `kz_per_step`, `solar_per_step`, `phot_surface_albedo`, `phot_o3_column_timing`, `aqchem_smooth_ph`, receptor and objective window). Moving it to YAML is planned.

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

1. **Install on a login/GPU node** with the [GPU commands](#linux-with-an-nvidia-gpu-cuda-12) above.
   Verify GPU visibility on a compute node:
   ```bash
   .venv/bin/python -c "import jax, cmaq_jax; print(jax.devices())"
   ```

2. **Recommended HPC practices:**
   - **Split CPU and GPU jobs:** Run `preprocess_cmaq.py` and `evaluate_12se1.py` on cheap CPU partitions; submit `run_12se1_gpu.py` to a single-GPU node (A100, H100, L4, or V100 with `float64` support). *(Current release targets 1 GPU per run; multi-GPU domain decomposition via `jax.sharding` is planned.)*
   - **GPU memory preallocation:** Use `XLA_PYTHON_CLIENT_PREALLOCATE=false` only when several programs share a GPU. For adjoint and HVP runs, leave preallocation on (`true`) and set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` so JAX claims GPU memory as one block; claiming it in pieces can split free memory and cause out-of-memory errors during the backward pass.
   - **Point `cache_dir` (in `shared:` or `run:`) to fast shared scratch** (e.g., `/scratch/$USER/cmaq_jax_xla_cache`) so subsequent jobs skip XLA cold compilation.
   - **Handle cluster walltime limits cleanly** using `restart_every: 24`. For the next job, set `run.restart.resume_from: <out_dir>` (the latest `restart_hour_*.npz` is selected and `start_hour` is inferred), or name a specific `restart_hour_0024.npz`.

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

   source .venv/bin/activate

   # Set cache_dir in the YAML, e.g. shared.cache_dir: /scratch/$USER/cmaq_jax_xla_cache
   python scripts/run_12se1_gpu.py configs/12se1_cmaq_v6.0_benchmark_parity.yaml
   ```

#### B. Google Colab (L4 24 GB / A100 40–80 GB)
Install with the [Colab commands](#google-colab) above; `--no-deps` keeps Colab's preinstalled CUDA `jax` intact.

See [`notebooks/cmaq_jax_12se1_colab.ipynb`](../notebooks/cmaq_jax_12se1_colab.ipynb) for an end-to-end walkthrough (bundled 48h `12SE1` evaluation figures and optional live `12SE1` execution). For an L4, [`notebooks/cmaq_jax_l4_bundle_v3_colab.ipynb`](../notebooks/cmaq_jax_l4_bundle_v3_colab.ipynb) builds the current v3 `12SE1` bundle from the public EPA inputs, copies it to Google Drive and runs a 2-hour smoke forward and the 48-hour `EBI` forward.

#### C. Local CPU (macOS / Linux)
- Run the standalone pytest verification suite (`pytest tests/test_higher_order_ad.py tests/test_ros3_and_ad.py`) to verify installation and sparse-LU 1st/2nd-order AD.
- For CPU dry-runs of small bundles, set `checkpoint_chunks: false`, `checkpoint_operators: false` and `chem_chunk_size: 512` under `run.advanced`.

### GPU Chunking & Precision Profiles (`run.advanced`, `run.precision`)

With `chem_chunk_size: auto` (the default), the chemistry chunk is the smaller of two limits:

- **Speed target:** a number of cells per streaming multiprocessor (SM), read from the GPU at startup. For forward runs it is 72 cells per SM, or 26 for `ROS3` on GPUs with slow `float64` (L4, L40, T4, A10 and RTX cards). `ddm`, `hddm`, `adjoint` and `hvp` use 18. The target does not depend on the grid. On one captured 12SE1 midday step (`fp64`), the fastest sizes were `4096` (`EBI`) and `1536` (`ROS3`) on an L4, and `8192` (`EBI`) and `6144` to `12288` (`ROS3`) on an A100. No chunk-size sweep has been run on H100, H200, GH200 or B200 (on one NVIDIA GH200, only the automatic size of `9344` was run). To measure a GPU, run `tools/chem_sort/time_chem.py`.
- **Memory cap:** the largest chunk that fits the memory budget. It applies for second-order modes on small GPUs and for large domains (e.g. `12US1` on an 80 GB GPU).

**For the fastest forward run**, set `chem_sort: step_count` and leave the chunk sizes at `auto`. `run_12se1.yaml` and `12se1_cmaq_v6.0_benchmark_parity.yaml` already do this; `minimal_12se1.yaml` does not set `chem_sort`. The code default is `none`, so add the key to that file if you want the speedup, and to config files written before v1.1 (see [Upgrading from v1.0](../CHANGELOG.md#upgrading-from-v10)). Speeds are listed in [EVALUATION_12SE1.md](EVALUATION_12SE1.md#current-speed-v11).

`run_summary.json` records which limit applied (`chem_chunk_basis`: `speed`, `memory` or `user`) and the GPU's SM count. Rematerialization (`checkpoint_chunks`, `checkpoint_operators`) is turned on automatically only for `adjoint` and `hvp`, the modes that have a reverse pass. An explicit `chem_chunk_size` always overrides `auto`.

| GPU / Device | Recommended Precision | Forward `chem_chunk_size` | Adjoint / HVP `chem_chunk_size` | Notes |
| :--- | :---: | ---: | ---: | :--- |
| **NVIDIA GH200** | `fp64` | `auto` (`9344`, measured) | `auto` (`2368` adj, `1728` HVP) | v1.1.1 48-h 12SE1 `fp64` forward with `chem_sort: step_count` and automatic chunking (`9344`, no chunk-size sweep): `9.56 s/hr` with `EBI` (`569 s` total, `13.96 GB` peak) and `17.85 s/hr` with `ROS3` (`963 s` total, `14.13 GB` peak). 23-h `ROS3` adjoint: `6567 s`, `43.8 GB` peak. 8-h `ROS3` HVP: `5732 s`, `68.4 GB` peak with `guardrails.max_vram_gb: 72`. |
| **NVIDIA H100 / H200** | `fp64` | `auto` (about `9300`, unmeasured with v1.1.1) | `auto` | H100 and H200 remain unmeasured with v1.1.1 (a chunk-size sweep is also pending). For memory sizing on 12SE1 `fp64` with v1.1.1: the 23-h `ROS3` adjoint peaked at `43.8 GB` on one NVIDIA GH200 (2-h adjoint `42.4 GB` on an A100 80 GB), and the 8-h `ROS3` HVP peaked at `68.4 GB` with `guardrails.max_vram_gb: 72`. |
| **NVIDIA A100 40–80 GB** | `fp64` | `auto` (about `7600`) | `auto` | 48-h 12SE1 `fp64` forward with `chem_sort: step_count`: `16.2 s/hr` with `EBI` (v1.1.1, A100 40 GB, chunk `8192`, `13.0 GB` peak), `29.6 s/hr` with `ROS3` (v1.1.0, chunk `6144`). 2-h daytime `ROS3` adjoint (v1.1.1, A100 80 GB): `42.4 GB` peak, `465 s` per warm backward hour. |
| **NVIDIA L4 24 GB** | `fp64` | `auto` (about `4100` `EBI`, `1500` `ROS3`) | not feasible for 12SE1 | 48-h 12SE1 `fp64` `EBI` forward with `chem_sort: step_count` (v1.1.0): `61.5 s/hr`, `12.3 GB` peak. `mixed` is an option if you need to save memory. The 12SE1 adjoint and HVP do not fit: with v1.1.1, the 23-h `ROS3` adjoint peaked at `43.8 GB` on one NVIDIA GH200 (`42.4 GB` for 2 h on an A100 80 GB) and the 8-h HVP peaked at `68.4 GB` with `guardrails.max_vram_gb: 72`. |
| **CPU (testing)** | `fp64` | `auto` (`1024`) | `auto` | Small bundles only. |

---

## 4. Configuration Reference (Mirrored to EPA CMAQ `run_cctm.csh`)

See annotated templates in [`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](../configs/12se1_cmaq_v6.0_benchmark_parity.yaml) and [`configs/12se1_atlanta_o3_adjoint.yaml`](../configs/12se1_atlanta_o3_adjoint.yaml). Both `.yaml` and `.json` formats are supported identically.

### Preprocessing Options (`preprocess:`)

| CMAQ-JAX Config Key | EPA CMAQ Equivalent | Default | Meaning |
| :--- | :--- | :---: | :--- |
| `input_dir`, `output_dir` | `INPDIR`, bundle output | *(required)* | Raw CMAQ input tree and output `.npz` bundle directory. |
| `dates` | `START_DATE`..`END_DATE` | `["2022-07-01", "2022-07-02"]` | List or comma-separated `YYYY-MM-DD` dates to stitch. |
| `mech` | `MECH` | `"cb6r5_ae7_aq"` | Mechanism name: `cb6r5_ae7_aq`, `cracmm2`, or `cracmm3` (auto-detected from `grid.npz` at runtime). |
| `depv_scheme` | `M3DRY` vs `STAGE` | `"stage"` | Dry deposition module (`"stage"`, as in the EPA run scripts, or `"m3dry"`). |
| `online_aero_depv` | `STAGE` Emerson (2020) (`CTM_STAGE_E20`) | `true` | Pack `StageAeroDepMet2D` so aerosol `Vd` updates online on GPU (forced on when `abflux` is on). |
| `abflux` | `CTM_ABFLUX` | `true` | Enable STAGE EPIC `NH3` bidirectional exchange (requires `depv_scheme: stage`). |
| `bidi_fert_nh3` | `CTM_BIDI_FERT_NH3` | `true` | When `true`, subtracts DESID `NH3_FERT` if `ABFLUX` is on. |
| `beis4` / `soil_no` | `CTM_BIOGEMIS_BE` | `true` / `true` | Inline `BEIS4` BVOCs and `HRNO` soil NO. |
| `beis4_per_step` | (CMAQ `GET_BEIS` timing) | `true` | Evaluate BEIS4 BVOCs every sync step at the step midpoint from time-interpolated met and `CZANGLE`, as CMAQ does. `false` restores the legacy hourly BEIS folded into `emis`. Soil NO stays hourly either way. |
| `stage_gas_per_step` | (CMAQ `GET_DEPV` timing) | `true` | With STAGE, recompute gas/NR deposition velocities and the stomatal HCHO bidi flux every sync step at the step midpoint from time-interpolated met (`RADYNI`/`RSTOMI` as conductances), as CMAQ does. `false` restores hourly `Vd` interpolated in time. |
| `pt3d` / `pt3d_ipvert` | `CTM_PT3DEMIS` / `IPVERT` | `true` / `0` | Elevated point/fire plumes (`0`=Turner, `1`=Gillani). |
| `ssemis` / `ltng` | Sea-spray / `CTM_LTNG_NO` | `true` / `true` | Inline sea-spray aerosols and lightning `NO`. |
| `mgemis` | Marine gas emissions (`MGEMIS.F`) | `true` | Inline marine DMS emissions (used only when an `OCEAN` file is found). |
| `wbdust` / `brown_veg` | `CTM_WB_DUST` / `CTM_BROWN_VEG` | `true` / `true` | Windblown dust and PV/NPV brown-vegetation scaling. |
| `pvo3` | `CTM_PVO3` | `false` | Pack potential vorticity fields for upper-tropospheric `O3` scaling. |
| `cldproc` | `CTM_CLD_PROC` | `true` | Pack `CloudMet3D` fields (`false` disables both `CLDPROC` and `PHOT_CLD`). |

> **Key names:** physics switches use positive names (`true` = on, like CMAQ's `Y`). The older `disable_*`, `enable_*` and `no_*` spellings are still accepted so existing configs keep working, but they are deprecated. Setting both spellings of the same switch is an error.

### Execution, Physics & Sensitivity Options (`run:`)

| CMAQ-JAX Config Key | EPA CMAQ Equivalent | Default | Meaning |
| :--- | :--- | :---: | :--- |
| `mode` | Forward / `DDM3D` / Adjoint | `"forward"` | `forward`, `ddm`, `adjoint`, `hddm`, or `hvp`. |
| `precision` | `float64` vs. `mixed` | `"fp64"` | `"fp64"` (full `float64`) or `"mixed"` (Tier-1 transport/state in `float32`; stiff physics & accumulators in `float64`). |
| `volinorg_stop_grad_coarse_rev` | AD stability guard | `"auto"` | `"auto"` enables stop-gradient through coarse-mode reverse ISORROPIA in sensitivity modes (bit-identical forward, stable multi-hour adjoint). |
| `start_hour`, `hours` | `STTIME`, `NSTEPS` | `null`, `48` | Starting bundle hour index (`null` = `0` for a new start, or inferred from `resume_from`) and number of hours to simulate. |
| `dt_sec`, `steps_per_hour` | Fixed sync `TSTEP` | `300.0`, `12` | Fixed synchronization step `[s]` and steps per hour. |
| `restart_every`, `restart_hours`, `resume_from` | `CGRID` restart | `24`, `null`, `null` | Periodic checkpoint interval `[hours]`, explicit end-of-hour list (e.g. `"15,24,48"`), and `restart_hour_XXXX.npz` path for matched restarts (`start_hour > 0` warns if omitted). |
| `aero` / `grav_setl` | `AERO7` / `CTM_GRAV_SETL` | `true` / `true` | Modal aerosol dynamics and gravitational settling. |
| `cldproc` / `pvo3` | `ACM_AE7` / `CTM_PVO3` | `true` / `false` | Cloud processing (used when the bundle contains its inputs) and upper-tropospheric `PVO3` scaling. `PVO3` is off by default, as in the EPA run scripts (`CTM_PVO3 N`); with `pvo3: true` it runs when the bundle contains PV. |
| `phot_cloud_optics` / `phot_acm_cloud` | `PHOT_CLD` / `USE_ACM_CLOUD` | `true` / `true` | `QR`/`QS`/`QG` cloud optics and 2-pass convective attenuation. |
| `phot_aero_optics` | `GET_AERO_DATA` + `FAST_OPTICS` (inline `PHOT`) | `true` | Aerosol optical depth, single-scattering albedo and asymmetry factor from the live modal aerosol state attenuate photolysis (requires `aero`). |
| `aero_icbc_check` | `CHECK_AERO_ICBC` (`AERO_DATA.F`) | `true` | CMAQ's modal size-distribution check on the initial conditions at a new start and on the lateral boundary conditions every sync step. |
| `bc_aero_m2wet` / `bc_aero_m2use` | `BC_AERO_M2WET` / `BC_AERO_M2USE` | `false` / `true` | Treat boundary-condition second moments as dry (EPA default), and use them to diagnose `sigma_g`. |
| `online_aero_depv` / `abflux` | `STAGE` aero `Vd` / `CTM_ABFLUX` | `true` / `true` | Online `STAGE` aerosol `Vd` and `NH3` bidi (used only when the bundle contains their inputs). |
| `isorropia_reverse_bugfix` | ISORROPIA II `ISRP4R` (reverse, coarse mode) | `false` | `false` reproduces CMAQ v6.0's `CALCACT1` (`GAMA = 0.1`) bug in sulfate-poor reverse branches (`CALCV7`/`CALCU8`/`CALCW13`), which lowers equilibrium HNO3 and HCl over sulfate-poor coarse particles by about 100x relative to a patched Fortran build. `true` applies the fix (`CALCACT4` in all regimes) and requires `isorropia_reverse: exact` (combining `isorropia_reverse_bugfix: true` with `isorropia_reverse: cmaq` is rejected). ISORROPIA II's `CALCM8` sequential sodium allocation (NaNO3, then NaCl) is always used, as in CMAQ v6.0 and GEOS-Chem; its clamp is non-smooth, so derivatives change abruptly where it binds in coastal cells. The old `cmaq_iso_compat` key was removed. |
| `isorropia_reverse` | ISORROPIA II reverse (`ISRP1R`–`4R`) & `CALC_H2O` | `"cmaq"` | `"cmaq"` copies CMAQ v6.0's reverse-mode behaviors for parity (not better physics): `CALCW1A`/`CALC_H2O` salt pairing (no `NH4NO3`/`NH4Cl`, Cl recounted after `CaCl2`, `CMGSO4 = SO4FR`), no residual `Ca` pairing in `V7`/`U8`/`L9`, `CAI = 0` in sulfate-poor charge balance, alkaline `HI <= TINY -> sqrt(AKW)` neutral reset, and closed-form quadratic `H+` (no Newton solve); smooth RH tables and smooth 298 K equilibrium constants are kept. `"exact"` restores the previous Newton/branchless-pairing solver (bit-identical to v1.1.0; required when `isorropia_reverse_bugfix: true`). |
| `isorropia_sulfate_poor` | ISORROPIA II forward `CALCO7` | `"cmaq"` | `"cmaq"` reproduces CMAQ v6.0's `CALCO7` in sulfate-poor subcase O7; `"exact"` solves the exact simultaneous gas-aerosol equilibrium there. |
| `isorropia_p13` | ISORROPIA II forward `CALCP13` | `"cmaq"` | `"cmaq"` reproduces CMAQ v6.0's `CALCP13` in crustal-rich subcase P13 (sulfate-poor, `(Ca+K+Mg)/SO4 > 2`), holding the chloride and nitrate of its pre-allocated Na, Ca, K and Mg salts as non-volatile; `"exact"` solves the exact simultaneous gas-aerosol equilibrium there. |
| `sfc_hono` | `CTM_SFC_HONO` | `auto` | Coupled surface heterogeneous `2 NO2 -> HONO + HNO3` reaction in `VDIFF`. `auto` turns it on, as in the EPA run scripts, whenever the bundle has `PURB` and `LAI` (every MCIP-derived bundle does) and prints a note otherwise; `true` requires those inputs; `false` turns it off (CMAQ's code default). |
| `kz_per_step` | `GET_MET` -> `EDDYX` timing | `auto` | Recompute `MOLI`, `HOL`, `KZMIN`, `LPBL`, `CONVCT`, and `Kz` at every sync-step midpoint from time-interpolated met (in `float64`, then cast to the transport dtype). Uses `HFX` and `LH` when stored in the bundle, or recovers their combined buoyancy flux from hourly `HOL` on existing v3 bundles. `auto` turns it on whenever `USTAR` is present and prints one note otherwise; `true` requires those inputs; `false` uses hourly-interpolated `Kz`. |
| `solar_per_step` | `GETZEN2` (phot) & `CZANGLE` (cloud) | `auto` | Evaluate solar zenith angle at every sync-step midpoint for inline photolysis (`solar_geometry`, `lsunlight`, Earth–Sun distance `rsqd`) and cloud chemistry (`ASX_DATA_MOD -> czangle`), instead of interpolating hourly `cos_sza`. `auto` turns it on whenever `grid.lat`/`lon` and `solar_jdate` are present; `true` requires them; `false` uses hourly-interpolated `cos_sza`. |
| `phot_surface_albedo` | `PHOTOLYSIS_ALBEDO.F` (`GET_ALBEDO`) | `auto` | Compute per-step spectral surface albedo from collapsed land-use reference weights (`grid.phot_alb_ref`, `grid.phot_alb_scheme`) with CMAQ's zenith, seasonal, snow, and sea-ice corrections (`NLCD40`, `NLCD50`, `MODIS`, `USGS24`). `auto` uses it when `phot_alb_ref` is in `grid.npz` and falls back to CMAQ's fixed albedo (`0.05`/`0.10`) with a `WARNING` otherwise; `true` requires `phot_alb_ref`; `false` uses the fixed albedo. |
| `phot_o3_column_timing` | `o3totcol.f` daily-map timing | `"cmaq"` | `"cmaq"` reproduces CMAQ's `o3totcol.f` quirk for parity (like `isorropia_p13`): selects the 00 UTC `(yesterday, today)` OMI map pair per UTC date from `grid.phot_omi_maps` and extrapolates linearly (`x1 > 1`) after ~12 UTC without interpolating across midnight (staying invariant across mid-day restarts). `"interpolate"` uses the hourly-interpolated `phot_total_o3_col` (bracketing maps chosen at every time—physically sensible). If `grid.phot_omi_maps` is missing, `"cmaq"` falls back to `"interpolate"` with a `WARNING`. |
| `chem_solver` | `EBI` vs. `ROS3` | `"ros3"` | Gas-phase chemistry solver: `"ros3"` (default, mechanism-agnostic, differentiable) or `"ebi"` (CMAQ v6.0 EBI for `cb6r5_ae7_aq`, forward-only for EPA parity). |
| `chem_sort` | (none) | `"none"` | Which cells share a chemistry chunk, for speed only. `"step_count"` is recommended for forward runs, and `run_12se1.yaml` and `12se1_cmaq_v6.0_benchmark_parity.yaml` set it (`minimal_12se1.yaml` does not). `"none"` keeps grid order; `"no_conc"` sorts by `NO`; `"step_count"` sorts by the solver count of the previous sync step (3x3 neighborhood maximum first; `NO` on the first step of each hour). Results return in grid order. |
| `rtol`, `atol`, `ros3_dt_min`, `ros3_max_steps` | `ROS3` tolerances & step budget | `1e-3`, `1e-7`, `1e-15`, `128` | Stiff gas solver tolerances (`atol` in ppm, `ros3_dt_min` in minutes) and step budget per sync step. Check `ros3_unfinished_cells_total` in `run_summary.json` before lowering `ros3_max_steps`. |
| `*_max_substeps` / `*_n_substeps` | Substep limits | `64/16/32/11` | Bounded CFL budgets (set `*_n_substeps` for fixed jump-free AD). |
| `hadv_cfl` | `CTM_ADV_CFL` | `0.95` | Courant limit for the per-layer horizontal advection substeps. `0.95` as in the EPA run scripts (CMAQ's code default is `0.75`). |
| `objective` | Sensitivity metric `J` | `"o3_pm25"` | Objective: `o3` `[ppbV]`, `pm25` `[ug m^-3]`, `o3_pm25`, `species`, `ddep`, or `wdep`. |
| `objective_species` | Target species | `null` | Comma-separated species for `objective: species|ddep|wdep` (e.g. `"NO2"`, `"NH3"`, `"ASO4"`, `"PM25"`). |
| `vertical_layer` / `vertical_weights` | Column / AK weights | `null` / `null` | Single layer `k` or vertical/3D averaging kernel (`.npy`/`.npz`/CSV) for satellite columns (e.g. TEMPO/TROPOMI). |
| `ctrl_species` | `DDM` emission controls | `["NO","NO2","SO2","NH3"]` | Gas, NR, `aero_table` species (e.g. `AEC,APOC,ASO4`), or `AERO_ALL` scaled by `u` (nominal `1.0`). |
| `aero_emis_scale_moments` | Aerosol moment scaling | `true` | Proportionally scale `aero_emis.num`/`srf` when scaling `aero_emis.mass` (set `false` to disable). |
| `emis_layer_mode` | Surface vs. elevated | `"all"` | Which emission layers to scale: `all`, `surface` (layer 0), or `elevated` (layers `1:`). |
| `receptor_y`, `receptor_x`, `receptor_radius` | Receptor mask | `null`, `null`, `0` | Domain mean if `null`; else `(2r+1) x (2r+1)` box centered at `(iy, ix)`. |
| `objective_hours` | Temporal window | `null` | Half-open bundle hour window `"START:END"` (e.g., `"15:23"`). |
| `spatial_controls` | 2D adjoint footprint | `false` | `false`: `(n_ctrl,)` domain-uniform; `true`: `(ny, nx, n_ctrl)` 2D map. |
| `tangent_weights`, `tangent_hours` | DDM/HDDM/HVP tangent | `null`, `null` | Per-species `SPEC:VAL` weights (e.g. `"NO:-0.2,NO2:-0.2"`) and active hours (e.g. `"15:23"`). |
| `tangent_mask`, `tangent_file`, `state0_tangent` | Custom tangent arrays | `null` | 2D `(ny, nx)` mask, full tangent array (`.npy`/`.npz`), and initial-state tangent `.npz`. |
| `save_full_state0_grad` | Full 3D IC sensitivities | `false` | Save 3D `state0_grad_conc`, `state0_grad_aero_mass`, `state0_grad_nr` (and `state0_hvp_*` in HVP mode) for `export_netcdf.py`. |

### Run Guardrails, Diagnostics & Checkpointing (`run:`)

| CMAQ-JAX Config Key | Default | Meaning |
| :--- | :---: | :--- |
| `fail_on_ros3_unfinished` | `false` | Abort if any cell exhausts `ros3_max_steps`. In `adjoint`/`hvp` the check runs after the forward sweep, before the expensive reverse sweep, and checkpoints from an aborted run are marked and rejected on reuse. |
| `track_ros3_clamped_mass` | `auto` | Record per-species mass added by the ROS3 positivity clamp. `auto` = on for `forward`/`ddm`/`hddm`, off for `adjoint`/`hvp` (saves reverse-checkpoint memory). |
| `vram_headroom_gb` | `0.0` | Extra memory [GiB] reserved before auto-chunking. |
| `max_vram_gb` | `null` | Cap on the GPU memory assumed by auto-chunking (useful on shared GPUs); `null` = detected. |
| `profile_dir` | `null` | Write a `jax.profiler` trace of the first warm hour to this directory (break it down by operator with `tools/profiling/operator_breakdown.py`). |
| `sanity` (block under `advanced:`) | enabled | Warning-only runtime checks of each hour's state against thresholds about 10x the EPA 12SE1 maxima; never stops the run. See the commented block in [`configs/run_12se1.yaml`](../configs/run_12se1.yaml). |
| `aqchem_smooth_ph` | `auto` | `auto` = smooth coupled cloud-pH root in sensitivity modes, exact bisection in `forward`. |
| `checkpoint_chunks` / `checkpoint_operators` | `auto` / `auto` | Rematerialize chemistry chunks / operators to bound reverse-mode memory. |
| `prefetch` | `true` | Load the next hourly bundle frame in the background. |
| `save_forward_checkpoints`, `checkpoint_dir`, `reuse_forward_dir`, `reverse_checkpoint_every`, `resume` | `null`, `null`, `null`, `1`, `false` | Disk-offloaded forward checkpoints for `adjoint`/`hvp`, reuse of an earlier forward sweep, and crash-resume. |

### Evaluation Options (`evaluate:`)

| CMAQ-JAX Config Key | Default | Meaning |
| :--- | :---: | :--- |
| `jax_dir`, `ref_dir`, `output_dir` | *(required)* | CMAQ-JAX run directory, EPA CMAQ reference output directory, and evaluation output directory. |
| `bundle_dir` | *(required unless `allow_constant_rho1: true`)* | Bundle that supplies air density for gas `DRYDEP` unit conversion (inherited from `shared:` in unified configs). |
| `allow_constant_rho1` | `false` | Allow omitting `bundle_dir` and use a constant `1.18 kg m^-3` instead. |
| `ref_solver`, `ref_sync_step` | `null`, `null` | Gas solver and sync-step setting of the reference CMAQ build, recorded in `eval_summary.json` (a warning is printed when unset). |
| `dates` | `"2022-07-01,2022-07-02"` | Reference dates. |
| `plots` | `true` | Write parity figures. |

---

## 5. Stage 3 — Interpreting Output Files

Every stage automatically writes `<output_dir>/resolved_config.json` alongside its outputs.

### Forward Mode (`mode: forward`)

| File | Contents, Shapes & Units |
| :--- | :--- |
| `aconc_aelmo_hour_XXXX.npz` | Hourly-averaged fields (`float32`):<br>• `gas_aconc`: `(nz, ny, nx, 155)` **`[ppmV]`** (multiply by `1000` for `ppbV`) — layer `0` is surface; names in `gas_species`<br>• `nr_aconc`: `(nz, ny, nx, 11)` **`[ppmV]`** (`NH3`, semivolatile OA vapors); names in `nr_species`<br>• `aelmo_PM25_TOT`, `aelmo_PM25_SO4`, `aelmo_PM25_NO3`, `aelmo_PM25_NH4`, `aelmo_PM25_OM`, `aelmo_PM25_EC`, `aelmo_PM25_NA`, `aelmo_PM25_CL`, `aelmo_PM25_SOIL`, `aelmo_PM10_TOT`: `(nz, ny, nx)` **`[ug m^-3]`**<br>• `ddep`: `(ny, nx, 155)` gas dry deposition `[ppmV·m]` (or `[kg ha^-1]` if `dd_conv` used); `nr_ddep`: `(ny, nx, 11)`; `aero_ddep_mass`: `(ny, nx, 56, 3)` `[ug m^-2]`<br>• `wdep`: `(ny, nx, 155)` **`[kg ha^-1]`**; `nr_wdep`: `(ny, nx, 11)` `[kg ha^-1]`; `aero_wdep_mass`: `(ny, nx, 56, 3)` `[kg ha^-1]`; `hp_wdep`: `(ny, nx)` `[mm mol L^-1]`<br>• `nh3_bidi_emis`, `nh3_bidi_emis_ag`, `nh3_bidi_emis_bio`: `(ny, nx)` bidirectional `NH3` emission components (when `ABFLUX` is active) |
| `restart_hour_XXXX.npz` | Full `float64` instantaneous 3D prognostic `State3D` checkpoint (gas `conc`, `nr_conc`, `aero` mass/num/srf, cumulative `ddep`/`wdep`, `xy_first`, `abflux_state`) for exact bit-clean restarts or 3D `CGRID` evaluation. |
| `run_summary.json` | Device name, grid shape, active physics flags, `defaults_in_use` (every missing bundle physics input replaced by a default and the value used; also printed in the run header), cold compile time, per-hour wall times, `ROS3` step-exhaustion diagnostics (`ros3_unfinished_cells_total`, `ros3_max_shortfall_s`, `ros3_max_steps_used`, per-species clamped mass when tracked), peak GPU VRAM `[GB]` with its measurement source (`vram_source`), and provenance (`git_sha`, `git_dirty`, `rtol`, `atol`, `ros3_dt_min`, `ros3_max_steps`). In `adjoint`/`hvp`, per-hour forward ROS3 diagnostics are also written as `fwd_ros3_diag_hXXXX.npz` next to the forward checkpoints. |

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
- **[docs/SENSITIVITY_ATLANTA.md](SENSITIVITY_ATLANTA.md)** — Atlanta `O3` adjoint results and the matched HVP workflow.
- **[docs/CMAQ_PARITY_OVERVIEW.md](CMAQ_PARITY_OVERVIEW.md)** — Folder-by-folder comparison with CMAQ's `CCTM/src`.
- **[CHANGELOG.md](../CHANGELOG.md)** — What changed in each version.
- **[configs/README.md](../configs/README.md)** — Ready-to-use YAML config templates and override conventions.
- **[runs/h200/README.md](../runs/h200/README.md)** — One-command reproduction of all 12SE1 runs on a single 80 GB+ GPU.
- **[tools/parity/README.md](../tools/parity/README.md)** — 3D parity audits vs. the EPA 12SE1 `CCTM_CGRID` output.
