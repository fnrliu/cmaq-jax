# CMAQ-JAX (`cmaq-jax`)

A differentiable, single-GPU/CPU 3D atmospheric chemical transport model in JAX implementing the core science stack of **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`cb6r5_ae7_aq`, `cracmm2`, `cracmm3`). Built for 3D forward simulation (pure `float64` and operator-stratified `mixed` precision), 1st-order sensitivities (**DDM** & **Adjoint**), and 2nd-order sensitivities (**HDDM** & **HVP**) on **NVIDIA GPUs (HPC / workstation / Google Colab) and CPU**.

> **Scope & Calibration Notes:**
> - **Verification scope:** Ported science modules were verified against untouched [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) Fortran routines during development, alongside a 48-hour summer Southeast US (`12SE1`) `cb6r5_ae7_aq` benchmark evaluation, 23-hour 3D spatial adjoint footprints, and coupled 3D `cracmm2`/`cracmm3` conservation and 1st/2nd-order AD unit tests. Multi-season, multi-domain, full-domain `cracmm2`/`cracmm3` EPA parity, and multi-GPU sharding remain ongoing work. *(Standalone Fortran parity harnesses are maintained outside the public repository and available upon request.)*
> - **ISORROPIA II compatibility default (`--cmaq-iso-compat`, default `True`):** Forward and reverse CMAQ v6.0 ISORROPIA II compatibility are unified under a single flag (`cmaq_iso_compat: true` by default), matching EPA CMAQ v6.0 forward `CALCM8` marine `NaNO3`/`NaCl` clamping and reverse sulfate-poor `CALCACT1` activity-coefficient dispatch. Pass `--no-cmaq-iso-compat` (`cmaq_iso_compat: false`) for exact simultaneous forward equilibrium and full multi-component `CALCACT4` reverse activity coefficients. *(Archived `v1.0.0` `12SE1` parity tables in [`docs/EVALUATION_12SE1.md`](docs/EVALUATION_12SE1.md) and `docs/results/eval_summary*.json` were produced before unifying reverse `CALCACT1`—i.e., with forward `CALCM8` clamping enabled and exact `CALCACT4` in coarse reverse mode.)*
> - **Sensitivity mode defaults:** Production sensitivity modes (`adjoint`, `ddm`, `hddm`, `hvp`) default to `--aqchem-smooth-ph auto` (smooth coupled cloud-pH root) and `--volinorg-stop-grad-coarse-rev auto` (stopping gradients through coarse-mode reverse ISORROPIA `h_plus`/`gas` for multi-hour stability while leaving forward outputs bit-identical). Bounded static substep budgets are used by default, with optional fixed `--*-n-substeps` overrides for jump-free differentiation across CFL thresholds.
> - **Runtime validation & reproducibility:** `HourlyBundleLoader` enforces contiguous `hour_0000.npz..hour_{N-1}.npz` indices, 3D grid shape consistency, and valid emission species indices. Disk checkpoint resume (`--checkpoint-dir --resume`, `--reuse-forward-dir`) strictly validates `checkpoint_meta.json` (forward physics/solver/state/bundle identity, plus reverse objective, vertical-weight, and tangent fingerprints on resume; pass `--allow-checkpoint-mismatch` to override), `restart_hour_*.npz` stores and validates `{restart_hour, mech, grid_shape, bundle_fingerprint}` on `--resume-from`, non-3600 s `dt_sec * steps_per_hour` settings emit a warning and are logged in `run_summary.json`, and `scripts/evaluate_12se1.py` aligns EPA NetCDFs and bundle `airdens` by explicit parsed hour indices while counting non-finite entries across all numeric hourly outputs (including wet/dry deposition).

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
