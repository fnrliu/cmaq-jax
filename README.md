# CMAQ-JAX (`cmaq-jax`)

A differentiable, single-GPU/CPU 3D atmospheric chemical transport model in JAX implementing the core science stack of **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`cb6r5_ae7_aq`, `cracmm2`, `cracmm3`). Built for 3D forward simulation (pure `float64` and operator-stratified `mixed` precision), 1st-order sensitivities (**DDM** & **Adjoint**), and 2nd-order sensitivities (**HDDM** & **HVP**) on **NVIDIA GPUs (HPC / workstation / Google Colab) and CPU**.

> **Scope:** Verified against [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) on the 48h `12SE1` `cb6r5_ae7_aq` benchmark, 23h 3D spatial adjoints, and coupled `cracmm2`/`cracmm3` unit tests; multi-season/multi-domain parity and multi-GPU sharding remain ongoing work. See [docs/TECHNICAL_DETAILS.md](docs/TECHNICAL_DETAILS.md) and [configs/README.md](configs/README.md) for compatibility defaults, sensitivity settings, and YAML/restart details.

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

### 2. Run a Full 3D CMAQ Case (YAML-Driven — HPC GPU or Colab)

All options live in YAML (separate per-stage files [`configs/preprocess_12se1.yaml`](configs/preprocess_12se1.yaml) + [`configs/run_12se1.yaml`](configs/run_12se1.yaml), or one unified file [`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](configs/12se1_cmaq_v6.0_benchmark_parity.yaml)):

```bash
# 1. Preprocess EPA CMAQ I/O API NetCDFs -> hourly .npz bundle (CPU)
python scripts/preprocess_cmaq.py configs/preprocess_12se1.yaml

# 2. Run 48h forward simulation (NVIDIA GPU — pure fp64 or precision: mixed in YAML)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py configs/run_12se1.yaml

# 3. Evaluate against EPA CMAQ v6.0 NetCDF outputs (CPU)
python scripts/evaluate_12se1.py configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# 4. Run 23h Atlanta O3 2D spatial receptor adjoint footprint from hour 0 (GPU; keep preallocation on)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 python scripts/run_12se1_gpu.py configs/12se1_atlanta_o3_adjoint.yaml

# 5. Run matched afternoon 8h Atlanta O3 2nd-order HVP + nonlinear sweep (GPU)
BUNDLE_DIR=./data/bundle_12se1_48h OUT_ROOT=./outputs \
  bash scripts/run_atlanta_hvp_matched.sh
```

> **Bundle version:** the commands use `./data/bundle_12se1_48h`, the `output_dir` of the 12SE1 preprocess configs. The current preprocessor builds the v3 bundle there (marine DMS, per-step `BEIS4`/`STAGE` inputs; its `BUNDLE_MANIFEST.txt` says `Marine DMS (MGEMIS) : True` and `beis4_per_step=True, stage_gas_per_step=True`). A bundle at that path built before these changes has no manifest or lacks those lines: rebuild it, or set `bundle_dir` to the shared `bundle_12se1_48h_v3` (see [`runs/h200/README.md`](runs/h200/README.md)).

For Google Colab, see [`notebooks/cmaq_jax_12se1_colab.ipynb`](notebooks/cmaq_jax_12se1_colab.ipynb).

### 3. Expected Speed and Accuracy

48-hour `12SE1` forward run (`280,000` cells, full physics, `fp64`, one GPU):

| GPU | Solver | Version | Seconds per model hour | Before v1.1 | 48-hour run |
| :--- | :---: | :---: | ---: | ---: | ---: |
| NVIDIA A100 (40 GB) | `EBI` | v1.1.1 | **16.2** | 29 | 17 min |
| NVIDIA A100 (40 GB) | `ROS3` | v1.1.0 | **29.6** | 46 | 27 min |
| NVIDIA L4 (24 GB) | `EBI` | v1.1.0 | **61.5** | 126 | 53 min |

For reference, EPA's CMAQ v6.0 benchmark run takes 15.6 s per model hour with `EBI` on 32 CPU processes. Run times include hourly output; the 48-hour totals also include compilation. `ROS3` and L4 were not re-measured with v1.1.1. See [docs/EVALUATION_12SE1.md](docs/EVALUATION_12SE1.md#current-speed-v11) for details.

Against EPA's CMAQ v6.0 run, v1.1.1 48-hour surface biases with `EBI` are +0.08% for O3, -0.06% for NO2 and +0.01% for PM2.5 (+0.09% for PM2.5 nitrate). [Full table](docs/EVALUATION_12SE1.md#48-hour-accuracy-v11).

To get these speeds, keep `chem_sort: step_count` and `chem_chunk_size: auto` in the run config, as in the provided forward configs. **Upgrading from v1.0?** Follow the steps in [CHANGELOG.md](CHANGELOG.md#upgrading-from-v10).

---

## Repository Layout

```text
cmaq-jax/
├── configs/        # Unified YAML/JSON run configurations (forward parity, 23h adjoint, matched 8h HVP, CRACMM3)
├── docs/           # User guide, technical/AD details, CMAQ parity overview, Atlanta sensitivities & 12SE1 results/
├── notebooks/      # Google Colab notebooks (12SE1 walkthrough, L4 v3 bundle build and parity runs, HVP brute-force sweep)
├── runs/h200/      # One-command 12SE1 runs on a single 80 GB+ GPU (EBI/ROS3 forward, adjoint, HVP, DDM/HDDM, profiling)
├── scripts/        # Workflow CLIs (preprocess_cmaq/12se1, run_12se1_gpu, export_netcdf, view_npz, evaluate, verify AD/HVP)
├── src/cmaq_jax/   # Core 3D JAX library + bundled CB6r5/CRACMM2/CRACMM3 runtime tables (data/)
├── tests/          # Standalone pytest suite (kinetics, ROS3/EBI, aerosol, cloud, transport, mixed precision, 1st/2nd-order AD)
└── tools/          # CMAQ v6.0 Fortran harnesses (*_harness/), parity audits vs. EPA 12SE1 (parity/), operator profiling
```

---

## Documentation

- **[CHANGELOG.md](CHANGELOG.md)** — What changed in each version.
- **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)** — Complete workflow guide: I/O API → `.npz` preprocessing, HPC/Slurm & Colab execution, full option reference mapped to EPA CMAQ `CTM_*` flags, and `.npz` output interpretation.
- **[docs/EVALUATION_12SE1.md](docs/EVALUATION_12SE1.md)** — Full 48h `12SE1` parity results, GPU throughput comparisons, summary figures, and reproduction steps.
- **[docs/SENSITIVITY_ATLANTA.md](docs/SENSITIVITY_ATLANTA.md)** — 23h Atlanta surface `O3` spatial adjoint results, matched 2nd-order `HVP` workflows, and production AD verification.
- **[docs/TECHNICAL_DETAILS.md](docs/TECHNICAL_DETAILS.md)** — `sciproc.F` operator map, DAG+Schur Markowitz sparse-LU & implicit AD architecture, operator-stratified mixed precision, and exact differences vs. EPA CMAQ v6.0.
- **[docs/CMAQ_PARITY_OVERVIEW.md](docs/CMAQ_PARITY_OVERVIEW.md)** — High-level comparison and folder-by-folder parity table covering all 33 directories in [USEPA/CMAQ `CCTM/src`](https://github.com/USEPA/CMAQ/tree/main/CCTM/src).
- **[configs/README.md](configs/README.md)** — Configuration file format, precedence rules, and templates.
- **[runs/h200/README.md](runs/h200/README.md)** — Step-by-step plan for reproducing every 12SE1 run (forward parity, adjoint, HVP, DDM/HDDM, profiling) on one large GPU.
- **[tools/parity/README.md](tools/parity/README.md)** — 3D parity audits and Fortran-vs-JAX replays against the EPA 12SE1 benchmark.

---

## Citation

If you use CMAQ-JAX in your research, please cite this software using [`CITATION.cff`](CITATION.cff) (or GitHub's *"Cite this repository"* button):

```bibtex
@software{liu2026cmaqjax,
  author       = {Liu, Jiachen},
  title        = {{CMAQ-JAX}: Differentiable 3D GPU-Native Atmospheric Chemical Transport Model in JAX},
  version      = {1.1.1},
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
