# CMAQ-JAX (`cmaq-jax`)

An end-to-end differentiable, GPU-native 3D atmospheric chemical transport model in JAX implementing the core science stack of **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`cb6r5_ae7_aq`, `cracmm2`, `cracmm3`). Built for 3D forward simulation (pure `float64` and operator-stratified `mixed` precision), 1st-order sensitivities (**DDM** & **Adjoint**), and 2nd-order sensitivities (**HDDM** & **HVP**) on **NVIDIA GPUs (HPC / workstation / Google Colab) and CPU**.

> **Release `v1.0.0` Scope:** All ported science modules were verified against untouched [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) Fortran routines during development, alongside 48-hour Southeast US (`12SE1`) `cb6r5_ae7_aq` benchmark parity, 23-hour 3D spatial adjoint footprints, and coupled `cracmm2`/`cracmm3` 1st/2nd-order AD tests. Broader multi-season, multi-domain, and multi-GPU HPC testing is ongoing. *(Module-level Fortran parity harnesses are maintained in the development archive and available upon request.)*

---

## How It Works

![CMAQ-JAX workflow diagram](docs/scheme.jpeg)

---

## Quickstart

### 1. Install

All required runtime tables for `cb6r5_ae7_aq`, `cracmm2`, `cracmm3`, `BEIS4`, `STAGE`, and inline photolysis (including compressed OMI ozone columns, `~8 MB` total) are bundled in `src/cmaq_jax/data/`, so `cmaq-jax` runs standalone without cloning [USEPA/CMAQ](https://github.com/USEPA/CMAQ).

- **macOS / Linux (CPU):**
  ```bash
  git clone https://github.com/fnrliu/cmaq-jax.git
  cd cmaq-jax
  uv venv --python 3.12
  uv pip install --python .venv/bin/python -e ".[dev]"
  ```
- **Linux HPC / Workstation (NVIDIA CUDA 12 GPU):**
  ```bash
  uv venv --python 3.12
  uv pip install --python .venv/bin/python -e ".[dev]"
  uv pip install --python .venv/bin/python "jax[cuda12]"
  ```
- **Google Colab (preserve Colab's preinstalled CUDA JAX):**
  ```bash
  pip install --no-deps git+https://github.com/fnrliu/cmaq-jax.git
  pip install equinox netCDF4 pyyaml
  ```

### 2. Run a Full 3D CMAQ Case (Config-Driven — HPC GPU or Colab)

Edit paths in [`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](configs/12se1_cmaq_v6.0_benchmark_parity.yaml) (both `.yaml` and `.json` configs are supported; CLI flags override any config value):

```bash
# 1. Preprocess EPA CMAQ I/O API NetCDFs -> hourly .npz bundle (CPU)
python scripts/preprocess_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 2. Run 48h forward simulation (NVIDIA GPU — pure fp64 or --precision mixed)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml --restart-hours 15,24,48

# 3. Evaluate against EPA CMAQ v6.0 NetCDF outputs (CPU)
python scripts/evaluate_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 4. Run 23h Atlanta O3 2D spatial receptor adjoint footprint from hour 0 (GPU)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_atlanta_o3_adjoint.yaml

# 5. Run matched afternoon 8h Atlanta O3 2nd-order HVP + nonlinear sweep (GPU)
BUNDLE_DIR=./data/bundle_12se1_48h OUT_ROOT=./outputs \
  bash scripts/run_atlanta_hvp_matched.sh
```

For Google Colab, see [`notebooks/cmaq_jax_12se1_colab.ipynb`](notebooks/cmaq_jax_12se1_colab.ipynb).

---

## Headline Results

### 23-Hour Atlanta `O3` Spatial Adjoint Footprint (10 Precursor Species, `fp64`)

A single reverse-mode pass from hour 0 (`configs/12se1_atlanta_o3_adjoint.yaml`, `280,000` cells, `enable_sfc_hono=true`, `cmaq_m8_compat=true`, `125.0 min` wall time, `57.55 GB` peak VRAM on H100 NVL) yields exact spatially and hourly resolved sensitivities of Atlanta afternoon surface `O3` (`45.44 ppbV`) across `1.84M` emission controls (`NO +5.80 ppb`, `ISOP +2.54 ppb`, `NO2 +1.03 ppb`, urban VOCs, dual-sign `TERP`, and cross-phase `NH3`/`SO2` point-source footprints):

![23-Hour Atlanta O3 Spatial Adjoint Footprints](docs/results/atlanta_23h_spatial_maps.png)

See **[docs/SENSITIVITY_ATLANTA.md](docs/SENSITIVITY_ATLANTA.md)** for diurnal chemistry plots, the full 10-species attribution table, matched 2nd-order `HVP` workflows, and production AD verification commands.

### 48-Hour `12SE1` Forward Parity & GPU Throughput vs. EPA CMAQ v6.0

On the official 48-hour Southeast US `12SE1` benchmark (`35 × 80 × 100` = `280,000` cells at `12 km`, `cb6r5_ae7_aq`, `--cmaq-m8-compat --enable-sfc-hono`, `0` non-finite values):

- **Throughput & Memory (48h forward):**
  - **NVIDIA H100 NVL (`--precision fp64`):** **`28.1 s/hr`** warm (`28.6 min` total for 48h including first-hour JIT compilation, `11.3 GB` peak VRAM) — **comparable forward throughput** to 32-core CPU EPA CMAQ (`~30 s/hr` warm, `~24 min` total).
  - **NVIDIA L4 24 GB (`--precision mixed`):** **`132.0 s/hr`** warm (`8.8 GB` peak VRAM), matching pure `fp64` within `0.003 ppbV` surface `O3` and `0.009 µg m⁻³` surface `PM2.5` (maximum difference across the 48 hourly surface domain means).
- **Parity vs. Official EPA CMAQ v6.0 (`fp64`):**
  - **Surface `O3`:** `NMB = +1.52%`, `NME = 1.62%`, `R² = 0.9969`
  - **Surface `NO2`:** `NMB = -1.75%`, `NME = 2.80%`, `R² = 0.9980`
  - **Surface `PM25_TOT`:** `NMB = +0.94%`, `NME = 2.46%`, `R² = 0.9905`
  - **Surface `PM10_TOT`:** `NMB = -1.34%`, `NME = 2.16%`, `R² = 0.9985`
  - **Aloft 3D `O3` (hour 48):** `NMB = +0.43%`, `NME = 0.56%`, `R² = 1.0000`

![H100 NVL 48h Benchmark Throughput and Parity](docs/results/h100nvl_48h_benchmark.png)

See **[docs/EVALUATION_12SE1.md](docs/EVALUATION_12SE1.md)** and **[docs/results/eval_summary.json](docs/results/eval_summary.json)** for the full multi-species gas, `ELMO1`, `WETDEP1`, `DRYDEP`, and 3D `CGRID` evaluation tables and diagnostic figures.

---

## Repository Layout

```text
cmaq-jax/
├── configs/        # Unified YAML/JSON run configurations (forward parity, 23h adjoint, matched 8h HVP, CRACMM3)
├── docs/           # User guide, technical/AD details, CMAQ parity overview, Atlanta sensitivities & 12SE1 results/
├── notebooks/      # Public Google Colab walkthrough notebook
├── scripts/        # Workflow CLIs (preprocess_cmaq/12se1, run_12se1_gpu, export_netcdf, view_npz, evaluate, verify AD/HVP)
├── src/cmaq_jax/   # Core 3D JAX library + bundled CB6r5/CRACMM2/CRACMM3 runtime tables (data/)
└── tests/          # Standalone pytest suite (kinetics, ROS3, aerosol, cloud, transport, mixed precision, 1st/2nd-order AD)
```

---

## Documentation

- **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)** — Complete workflow guide: I/O API → `.npz` preprocessing, HPC/Slurm & Colab execution, full option reference mapped to EPA CMAQ `CTM_*` flags, and `.npz` output interpretation.
- **[docs/EVALUATION_12SE1.md](docs/EVALUATION_12SE1.md)** — Full 48h `12SE1` parity results, GPU throughput comparisons, summary figures, and reproduction steps.
- **[docs/SENSITIVITY_ATLANTA.md](docs/SENSITIVITY_ATLANTA.md)** — 23h Atlanta surface `O3` spatial adjoint results, matched 2nd-order `HVP` workflows, and production AD verification.
- **[docs/TECHNICAL_DETAILS.md](docs/TECHNICAL_DETAILS.md)** — `sciproc.F` operator map, DAG+Schur Markowitz sparse-LU & implicit AD architecture, operator-stratified mixed precision, and exact differences vs. EPA CMAQ v6.0.
- **[docs/CMAQ_PARITY_OVERVIEW.md](docs/CMAQ_PARITY_OVERVIEW.md)** — High-level comparison and folder-by-folder parity table covering all 33 directories in [USEPA/CMAQ `CCTM/src`](https://github.com/USEPA/CMAQ/tree/main/CCTM/src).
- **[configs/README.md](configs/README.md)** — Configuration file format, precedence rules, and templates.

---

## Citation

If you use CMAQ-JAX in your research, please cite this software using [`CITATION.cff`](CITATION.cff) (or GitHub's *"Cite this repository"* button):

```bibtex
@software{liu2026cmaqjax,
  author       = {Liu, Jiachen},
  title        = {{CMAQ-JAX}: Differentiable 3D GPU-Native Atmospheric Chemical Transport Model in JAX},
  version      = {1.0.0},
  year         = {2026},
  url          = {https://github.com/fnrliu/cmaq-jax},
  license      = {MIT}
}
```

---

## License & Acknowledgments

CMAQ-JAX is released under the **[MIT License](LICENSE)** (Copyright © 2026 Jiachen Liu).

This project is an independent Python/JAX implementation of the science formulations from the U.S. EPA Community Multiscale Air Quality (CMAQ) Modeling System v6.0 ([github.com/USEPA/CMAQ](https://github.com/USEPA/CMAQ)), and bundles selected unmodified EPA CMAQ v6.0 mechanism and lookup tables under the upstream MIT License. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for details.

Development of CMAQ-JAX was assisted by Google Gemini.
