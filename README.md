# CMAQ-JAX (`cmaq-jax`)

A differentiable, single-GPU/CPU 3D atmospheric chemical transport model in JAX implementing the core science stack of **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`cb6r5_ae7_aq`, `cracmm2`, `cracmm3`). Built for 3D forward simulation (pure `float64` and operator-stratified `mixed` precision), 1st-order sensitivities (**DDM** & **Adjoint**), and 2nd-order sensitivities (**HDDM** & **HVP**) on **NVIDIA GPUs (HPC / workstation / Google Colab) and CPU**.

> **Scope & Calibration Notes:**
> - **Verification scope:** Ported science modules were verified against untouched [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) Fortran routines during development, alongside a 48-hour summer Southeast US (`12SE1`) `cb6r5_ae7_aq` benchmark evaluation, 23-hour 3D spatial adjoint footprints, and coupled 3D `cracmm2`/`cracmm3` conservation and 1st/2nd-order AD unit tests. Multi-season, multi-domain, full-domain `cracmm2`/`cracmm3` EPA parity, and multi-GPU sharding remain ongoing work. *(Standalone Fortran parity harnesses are maintained outside the public repository and available upon request.)*
> - **ISORROPIA II compatibility default (`--cmaq-iso-compat`, default `True`):** Forward and reverse CMAQ v6.0 ISORROPIA II compatibility are unified under a single flag (`cmaq_iso_compat: true` by default), matching EPA CMAQ v6.0 forward `CALCM8` marine `NaNO3`/`NaCl` clamping and reverse sulfate-poor `CALCACT1` activity-coefficient dispatch. Pass `--no-cmaq-iso-compat` (`cmaq_iso_compat: false`) for exact simultaneous forward equilibrium and full multi-component `CALCACT4` reverse activity coefficients. *(Archived `v1.0.0` `12SE1` parity tables in [`docs/EVALUATION_12SE1.md`](docs/EVALUATION_12SE1.md) and `docs/results/eval_summary*.json` were produced before unifying reverse `CALCACT1`—i.e., with forward `CALCM8` clamping enabled and exact `CALCACT4` in coarse reverse mode.)*
> - **Sensitivity mode defaults:** Production sensitivity modes (`adjoint`, `ddm`, `hddm`, `hvp`) default to `--aqchem-smooth-ph auto` (smooth coupled cloud-pH root) and `--volinorg-stop-grad-coarse-rev auto` (stopping gradients through coarse-mode reverse ISORROPIA `h_plus`/`gas` for multi-hour stability while leaving forward outputs bit-identical). Bounded static substep budgets are used by default, with optional fixed `--*-n-substeps` overrides for jump-free differentiation across CFL thresholds.
> - **YAML-driven workflow, restarts & validation:** All workflow stages (`scripts/preprocess_cmaq.py`, `scripts/run_12se1_gpu.py`, `scripts/evaluate_12se1.py`, `scripts/verify_12se1_sensitivities.py`) take a single YAML/JSON configuration file (either separate per-stage YAMLs like [`configs/preprocess_12se1.yaml`](configs/preprocess_12se1.yaml) + [`configs/run_12se1.yaml`](configs/run_12se1.yaml), or a unified multi-stage YAML like [`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](configs/12se1_cmaq_v6.0_benchmark_parity.yaml)) with no per-option CLI flags. Mirrors EPA CMAQ `run_cctm.csh` `NEW_START`: `restart.icon`, `restart.cgrid`, `restart.cmaq_restart_dir`, and `restart.continue_from` are strictly mutually exclusive (stray `CCTM_CGRID` files are ignored on new starts, and `beis_soilinp`/`media_conc` are strictly optional). `scripts/export_netcdf.py --cgrid [--media-conc-out]` exports IOAPI `CCTM_CGRID`/`CCTM_MEDIA_CONC` NetCDFs, and `run.restart.resume_from` accepts a prior run directory (auto-selecting the latest `restart_hour_*.npz` and auto-inferring `start_hour`), a specific `.npz` (same-bundle or timestamp-verified cross-bundle), or an EPA `CCTM_CGRID*.nc`. `HourlyBundleLoader`, disk checkpoint resume (`checkpoint_meta.json`), and `scripts/evaluate_12se1.py` enforce strict metadata, grid-shape, and non-finite validation.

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

# 4. Run 23h Atlanta O3 2D spatial receptor adjoint footprint from hour 0 (GPU)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py configs/12se1_atlanta_o3_adjoint.yaml

# 5. Run matched afternoon 8h Atlanta O3 2nd-order HVP + nonlinear sweep (GPU)
BUNDLE_DIR=./data/bundle_12se1_48h OUT_ROOT=./outputs \
  bash scripts/run_atlanta_hvp_matched.sh
```

For Google Colab, see [`notebooks/cmaq_jax_12se1_colab.ipynb`](notebooks/cmaq_jax_12se1_colab.ipynb).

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
