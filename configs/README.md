# CMAQ-JAX Configuration Files (`configs/`)

Rather than passing dozens of command-line flags, you can bundle all preprocessing, simulation, evaluation, and AD verification options into a single **YAML (`.yaml`/`.yml`)** or **JSON (`.json`)** file and pass `--config <file>` to any script in `scripts/`.

## Precedence & Reproducibility

```text
built-in defaults  <  shared section  <  stage section  <  explicit CLI flags
```

- **Unified multi-stage configs** (like [`12se1_cmaq_v6.0_benchmark_parity.yaml`](12se1_cmaq_v6.0_benchmark_parity.yaml)) contain `shared:`, `preprocess:`, `run:`, `evaluate:`, and `verify:` blocks so an entire experiment lives in one file.
- **Single-stage configs** (like [`12se1_atlanta_o3_adjoint.yaml`](12se1_atlanta_o3_adjoint.yaml)) or flat JSON/YAML files are also supported.
- Nested grouping keys (`physics:`, `solver:`, `chunking:`, `sensitivity:`, `deposition:`, `emissions:`) are flattened automatically, and **unknown keys fail immediately** to catch typos.
- Every stage writes `<output_dir>/resolved_config.json` recording the exact effective options used.

## Included Templates

| File | Description |
| :--- | :--- |
| [`12se1_cmaq_v6.0_benchmark_parity.yaml`](12se1_cmaq_v6.0_benchmark_parity.yaml) | Full 4-stage unified config matching the official EPA CMAQ v6.0 `12SE1` 48h benchmark (`STAGE`, `ABFLUX`, `WBDUST`, `PVO3`, `AERO7`, `CLDPROC`, `PHOT_CLD`, `CTM_SFC_HONO`, `--cmaq-m8-compat`). |
| [`12se1_atlanta_o3_adjoint.yaml`](12se1_atlanta_o3_adjoint.yaml) | 23-hour spatially resolved 2D receptor adjoint footprint (`start_hour: 0`, `objective_hours: "15:23"`, `enable_sfc_hono: true`) for Atlanta afternoon surface `O3` across 10 precursor species. |
| [`12se1_atlanta_o3_hvp.yaml`](12se1_atlanta_o3_hvp.yaml) | Matched 8-hour 2nd-order HVP (`H · v_NOx`) for Atlanta afternoon surface `O3` starting from a forward `restart_hour_0015.npz` checkpoint (`enable_sfc_hono: true`, `fp64`). |
| [`cracmm3_template.yaml`](cracmm3_template.yaml) | Unified 3D template for `cracmm3` (also supports `cracmm2` by changing `shared.mech`). |

## Example Commands

```bash
# Run all stages from one unified YAML file
python scripts/preprocess_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml
python scripts/evaluate_12se1.py --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml

# Override any option on the command line (e.g., quick 1-hour test on L4 GPU)
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py \
  --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml \
  --hours 1 --chem-chunk-size 2048 --output-dir ./outputs/fwd_1h_test
```

See [docs/USER_GUIDE.md](../docs/USER_GUIDE.md) for the complete option reference mapped to EPA CMAQ `run_cctm.csh` variables.
