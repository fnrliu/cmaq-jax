# CMAQ-JAX (`cmaq-jax`)

An end-to-end differentiable, GPU-native 3D atmospheric chemical transport model in JAX implementing the core science stack of **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`cb6r5_ae7_aq`, `cracmm2`, `cracmm3`). Built for high-throughput forward simulation (pure `float64` and operator-stratified `mixed` precision), 1st-order sensitivities (**DDM** & **Adjoint**), and 2nd-order sensitivities (**HDDM** & **HVP**) on **NVIDIA GPUs (HPC / workstation / Google Colab) and CPU**.

> **Release `v1.0.0` Scope:** All ported science modules were verified against untouched [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) Fortran routines during development, alongside end-to-end 48-hour Southeast US (`12SE1`) `cb6r5_ae7_aq` benchmark parity and full 3D coupled `cracmm2`/`cracmm3` gas + aerosol + 1st/2nd-order AD tests. Broader multi-season, multi-domain, and multi-GPU HPC testing is ongoing. *(Module-level Fortran parity harnesses are maintained in the development archive and available upon request for review/reproducibility.)*

---

## How It Works

![CMAQ-JAX workflow diagram](docs/scheme.jpeg)

---

## Quickstart

### 1. Install

All required runtime tables for `cb6r5_ae7_aq`, `cracmm2`, `cracmm3`, `BEIS4`, `STAGE`, and inline photolysis (including compressed OMI ozone columns, `~8 MB` total) are bundled in `src/cmaq_jax/data/`, so `cmaq-jax` runs completely standalone without cloning [USEPA/CMAQ](https://github.com/USEPA/CMAQ).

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

### 2. Run Working 0D / 1D / 3D Demos + Adjoint Footprint in 60 Seconds (Zero Data Required)

No external dataset is needed to verify your installation and explore differentiable 3D chemistry-transport:

```bash
# 0D urban diurnal cycle, 144-box O3 isopleth (vmap), and 361-reaction adjoint
.venv/bin/python examples/demo_0d_box.py

# 1D 35-layer ACM2 + CB6r5 column simulation & end-to-end AD
.venv/bin/python examples/demo_1d_column.py

# 3D synthetic plume (VDIFF + HADV + ZADV + HDIFF + CHEM) & 2D spatial adjoint footprint
.venv/bin/python examples/demo_3d_box.py
```

Or in Python directly:

```python
import jax.numpy as jnp
from cmaq_jax.box import CB6r5Model, chem_step
from cmaq_jax.photolysis import midday_photolysis_rates

model = CB6r5Model.from_def()  # loads bundled CB6r5_AE7_AQ (155 species, 361 rxns)
y0 = model.make_conc({"O3": 0.040, "NO": 0.015, "NO2": 0.020, "ISOP": 0.002, "CO": 0.300})
rj = jnp.asarray(midday_photolysis_rates(model.mech), dtype=jnp.float64)
het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)

y1 = chem_step(model.rtab, model.ktab, y0, 298.15, 1.0, 15000.0, rj, het, 0.0, True, 15.0)
print("O3 after 15 min [ppbV]:", float(y1[model.mech.species_index["O3"]]) * 1e3)
```

### 3. Run a Full 3D CMAQ Case (Config-Driven — HPC GPU or Colab)

Edit paths in [`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](configs/12se1_cmaq_v6.0_benchmark_parity.yaml) (both `.yaml` and `.json` configs are supported; CLI flags override any config value):

```bash
# Preprocess EPA CMAQ I/O API NetCDFs -> hourly .npz bundle (CPU)
python scripts/preprocess_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# Run 48h forward simulation (NVIDIA GPU — pure fp64 or --precision mixed)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# Run 2D Atlanta O3 spatial receptor adjoint footprint (GPU)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_atlanta_o3_adjoint.yaml

# Evaluate against EPA CMAQ v6.0 NetCDF outputs (CPU)
python scripts/evaluate_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml
```

For zero-setup exploration on Google Colab, see [`notebooks/cmaq_jax_12se1_colab.ipynb`](notebooks/cmaq_jax_12se1_colab.ipynb).

---

## Headline 48h `12SE1` Benchmark Results vs. EPA CMAQ v6.0

On the official 48-hour Southeast US `12SE1` benchmark (`35 × 80 × 100` = `280,000` cells at `12 km`, `cb6r5_ae7_aq`, `--cmaq-m8-compat --enable-sfc-hono`, `0` non-finite values):

- **Throughput & Memory (48h forward):**
  - **NVIDIA H100 NVL (`--precision fp64`):** **`28.1 s/hr`** warm (`28.6 min` total for 48h, `11.3 GB` peak VRAM) — outperforming 32-core CPU EPA CMAQ (`~30 s/hr`).
  - **NVIDIA L4 24 GB (`--precision mixed`):** **`132.0 s/hr`** warm (`8.8 GB` peak VRAM), matching pure `fp64` within `0.003 ppbV` surface `O3` and `0.009 µg m⁻³` surface `PM2.5`.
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
├── configs/        # Unified YAML/JSON run configurations mirroring CMAQ run_cctm.csh
├── docs/           # User guide, technical/AD details, CMAQ parity overview & 12SE1 results/
├── examples/       # Zero-data CPU/GPU demos (0D box, 1D column, 3D plume + adjoint)
├── notebooks/      # Public Google Colab walkthrough notebook
├── scripts/        # Workflow CLIs (preprocess_cmaq/12se1, run_12se1_gpu, export_netcdf, view_npz, evaluate, verify AD)
├── src/cmaq_jax/   # Core JAX library + bundled CB6r5/CRACMM2/CRACMM3 runtime tables (data/)
└── tests/          # Standalone pytest suite (kinetics, ROS3, aerosol, cloud, transport, mixed precision, 1st/2nd-order AD)
```

---

## Documentation

- **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)** — Complete workflow guide: I/O API → `.npz` preprocessing, HPC/Slurm & Colab execution, full option reference mapped to EPA CMAQ `CTM_*` flags, and `.npz` output interpretation.
- **[docs/EVALUATION_12SE1.md](docs/EVALUATION_12SE1.md)** — Full 48h `12SE1` parity results, GPU throughput comparisons, summary figures, and reproduction steps.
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
