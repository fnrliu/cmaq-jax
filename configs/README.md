# CMAQ-JAX Configuration Files (`configs/`)

All workflow options for preprocessing, simulation, evaluation, and AD verification are controlled exclusively through **YAML (`.yaml`/`.yml`)** or **JSON (`.json`)** configuration files — each script takes a single config path on the command line (either positionally or via `--config`).

## Two Supported Layouts

1. **Separate per-stage YAML files** (one YAML for preprocessing, one YAML for simulation):
   - [`preprocess_12se1.yaml`](preprocess_12se1.yaml) — CPU preprocessing (`ICON` new start or `CGRID` / `continue_from` / `cmaq_restart_dir` restart, mirroring EPA CMAQ `run_cctm.csh`).
   - [`run_12se1.yaml`](run_12se1.yaml) — 3D GPU/CPU forward or sensitivity simulation.
2. **Unified multi-stage YAML files** (one file containing `shared:`, `preprocess:`, `run:`, `evaluate:`, and `verify:` blocks):
   - [`12se1_cmaq_v6.0_benchmark_parity.yaml`](12se1_cmaq_v6.0_benchmark_parity.yaml) — Full 4-stage unified config matching EPA CMAQ v6.0 `12SE1` 48h benchmark (`STAGE`, `ABFLUX`, `WBDUST`, `PVO3`, `AERO7`, `CLDPROC`, `PHOT_CLD`, `CTM_SFC_HONO`, `isorropia_calcm8: cmaq`, `isorropia_reverse_activity: cmaq`).
   - [`12se1_atlanta_o3_adjoint.yaml`](12se1_atlanta_o3_adjoint.yaml) — 23-hour spatially resolved 2D receptor adjoint footprint for Atlanta afternoon surface `O3`.
   - [`12se1_atlanta_o3_hvp.yaml`](12se1_atlanta_o3_hvp.yaml) — Matched 8-hour 2nd-order HVP (`H · v_NOx`) starting from `restart_hour_0015.npz`.
   - [`cracmm3_template.yaml`](cracmm3_template.yaml) — Unified 3D template for `cracmm3` (or `cracmm2`).

## Validation & Reproducibility

- Nested grouping blocks (`restart:`, `physics:`, `deposition:`, `emissions:`, `sensitivity:`, `advanced:`, `guardrails:`, ...) are flattened automatically, and **unknown keys fail immediately** to catch typos. Command-line arguments other than the config path are also rejected.
- Physics switches use positive names (`aero: true`, `cldproc: true`, `sfc_hono: true`). The older `disable_*`, `enable_*` and `no_*` spellings are still accepted but deprecated; setting both spellings of one switch is an error.
- `run.guardrails` holds the run-safety and diagnostics keys (`fail_on_ros3_unfinished`, `track_ros3_clamped_mass`, `vram_headroom_gb`, `max_vram_gb`, `profile_dir`). The sensitivity templates set `fail_on_ros3_unfinished: true` so an adjoint/HVP run stops after the forward sweep, before the expensive reverse sweep, if any cell exhausts `ros3_max_steps`.
- In `preprocess.restart`, `icon`, `cgrid`, `cmaq_restart_dir`, and `continue_from` are **strictly mutually exclusive**, and `new_start` consistency is enforced just like EPA CMAQ `NEW_START`. Auxiliary files (`beis_soilinp`, `media_conc`) are strictly optional and only used when specified.
- Every stage writes `<output_dir>/resolved_config.json` recording the exact effective options used.

## Example Commands

```bash
# Using separate per-stage YAML files
python scripts/preprocess_cmaq.py configs/preprocess_12se1.yaml
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py configs/run_12se1.yaml

# Or using one unified multi-stage YAML file across all stages
python scripts/preprocess_cmaq.py configs/12se1_cmaq_v6.0_benchmark_parity.yaml
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/run_12se1_gpu.py configs/12se1_cmaq_v6.0_benchmark_parity.yaml
python scripts/evaluate_12se1.py configs/12se1_cmaq_v6.0_benchmark_parity.yaml
```

`scripts/export_netcdf.py`, `scripts/view_npz.py` and `scripts/verify_hvp_bruteforce_sweep.py` are the exceptions: they take ordinary command-line flags (see [Command-Line Utilities](../docs/USER_GUIDE.md#command-line-utilities)).

See [docs/USER_GUIDE.md](../docs/USER_GUIDE.md) for the complete option reference mapped to EPA CMAQ `run_cctm.csh` variables.
