# Changelog

## Unreleased

### Documentation

- Added v1.1.1 `12SE1` benchmark summaries and Atlanta sensitivity figures measured on one NVIDIA GH200 (`docs/results/v1.1.1/`), replacing the archived v1.0.0 Atlanta adjoint figures and summary.
- Updated `docs/EVALUATION_12SE1.md`, `docs/SENSITIVITY_ATLANTA.md`, `docs/TECHNICAL_DETAILS.md`, `docs/CMAQ_PARITY_OVERVIEW.md`, `docs/USER_GUIDE.md`, and `notebooks/cmaq_jax_12se1_colab.ipynb` with the v1.1.1 GH200 forward (`EBI` and `ROS3`), 23-hour adjoint, 8-hour HVP/DDM/HDDM, and 2-hour AD verification results.

### `runs/h200`

- Set `guardrails.max_vram_gb: 72` in `runs/h200/configs/04_hvp_8h_atlanta.yaml` so 8-hour HVP auto-chunking fits cleanly within memory on larger GPUs.
- Added optional `PROFILE_VENV_DIR` and `PROFILE_TIMEOUT` (default 45 minutes) to `runs/h200/run_all.sh` and `runs/h200/paths.env.example` so step 7 can run in a separate JAX 0.12.2 environment and fail cleanly instead of hanging under JAX 0.12.1.
- Added measured GH200 run times to `runs/h200/README.md` alongside setup commands for the step-7 profiling environment.

## v1.1.1 (2026-12-28)

Over the 48-hour `12SE1` `EBI` benchmark against CMAQ v6.0, surface biases drop from +0.91% to +0.08% for O3, -1.99% to -0.06% for NO2, -0.97% to +0.26% for HNO3, -0.90% to +0.01% for PM2.5, -3.45% to +0.09% for PM2.5 nitrate (R² 0.908 to 0.9998) and -2.74% to -0.24% for PM2.5 ammonium. Forward `EBI` speed on an A100 40 GB improves from 17.0 to 16.2 s per model hour (17.0 min total with compilation, 13.0 GB peak), and a 2-hour daytime `ROS3` adjoint on an A100 80 GB matches central differences within 0.08% for isoprene (±10%) and 0.49% for NOx (±5%). A few wet-deposition and hour-48 aloft biases grew slightly (wet fine nitrate +1.4%, aloft fine NH4 +2.2% and fine Cl +3.8%). See [docs/EVALUATION_12SE1.md](docs/EVALUATION_12SE1.md).

### Closer to CMAQ v6.0

- **Per-step vertical mixing (`kz_per_step`, default `auto`):** Recomputes `Kz`, `MOLI`/`HOL`, `KZMIN`, `LPBL` and `CONVCT` in `float64` at every sync-step midpoint instead of interpolating hourly `Kz`. Uses `USTAR`, `HFX` and `LH` when present, or recovers buoyancy flux from hourly `HOL` on existing v3 bundles (`false` restores hourly `Kz`).
- **ISORROPIA II crustal-rich subcase P13 (`isorropia_p13`, default `cmaq`):** Reproduces CMAQ v6.0 `CALCP13`/`FUNCP13` in sulfate-poor crustal-rich cells (`(Ca+K+Mg)/SO4 > 2`). Set `exact` for simultaneous equilibrium.
- **ISORROPIA II coarse-mode reverse parity (`isorropia_reverse`, default `cmaq`):** Copies CMAQ v6.0 `ISRP4R` and `CALC_H2O` reverse-mode behaviors for parity and solves the sulfate-poor `H+` quadratic in closed form. Set `exact` to restore the v1.1.0 Newton solver (required when `isorropia_reverse_bugfix: true`).
- **Per-step solar zenith angle (`solar_per_step`, default `auto`):** Evaluates solar geometry (`GETZEN2` for photolysis, `czangle` for clouds) at every sync-step midpoint instead of interpolating hourly `cos_sza` (`false` restores hourly interpolation).
- **Per-step photolysis spectral surface albedo (`phot_surface_albedo`, default `auto`):** Ports CMAQ `PHOTOLYSIS_ALBEDO.F` (`NLCD40`, `NLCD50`, `MODIS`, `USGS24`) using land-use weights in `grid.npz`. Warns and falls back to fixed albedo if missing (`false` keeps fixed albedo).
- **OMI ozone column timing (`phot_o3_column_timing`, default `cmaq`):** Reproduces CMAQ `o3totcol.f` 00 UTC daily-map timing and unclipped afternoon extrapolation from `grid.npz` while staying invariant across mid-day restarts. Set `interpolate` for physical bracketing-map interpolation (also the fallback with a warning if daily maps are missing).
- **Seasonal minimum stratospheric O3 fraction:** Ports CMAQ `SEAS_STRAT_O3_MIN.F` (computed once per UTC date from `jdate` and `VGTOP`), replacing the hardcoded `0.55` floor in `phot_3d_step`. Always on.
- **Photolysis dry-air density:** Passes MCIP dry-air density (`DENS * DENS_CONV`, matching CMAQ `BLKDENS`) to `phot_3d_step` instead of moist ideal-gas density. Always on.

### Diagnostics & Guardrails

- **Defaults-in-use report:** Run headers and `run_summary.json` (`defaults_in_use`) list every missing bundle physics input that fell back to a default, with the value used.
- **Checkpoint compatibility checks:** Reusing forward checkpoints saved with a different `kz_per_step`, `isorropia_p13`, `isorropia_reverse`, `solar_per_step`, `phot_surface_albedo` or `phot_o3_column_timing` setting is now refused.

### Upgrading from v1.1.0

1. **Expect slight concentration changes** from the physics parity updates above (including photolysis dry-air density, which is always on).
2. **Update `grid.npz` in your v3 bundle** so it includes `phot_alb_ref`, `phot_alb_scheme` and the `phot_omi_*` daily maps. Run `tools/add_phot_albedo_to_bundle.py` to add them without rebuilding `hourly/`; without them, v1.1.1 warns and falls back to fixed albedo and hourly-interpolated OMI ozone.

### Known limits

- Not measured with v1.1.1: the 48-hour `ROS3` run (the `ROS3` numbers in the docs are from v1.1.0), the L4 run (also v1.1.0), full-domain adjoint runs longer than 2 hours, and full-domain `DDM`, `HDDM` and `HVP` on a GPU (`DDM`, `HDDM` and `HVP` were checked on small grids only).
- H100, H200, GH200 and B200 GPUs have not been timed with v1.1.1.
- The 23-hour Atlanta adjoint results in `docs/SENSITIVITY_ATLANTA.md` are still from v1.0.0.
- One run uses one GPU.

Update, 31 December 2026: the 48-hour ROS3 run, the 23-hour adjoint, and the DDM, HDDM and HVP runs have since been done with v1.1.1 on a GH200. See [docs/EVALUATION_12SE1.md](docs/EVALUATION_12SE1.md).

## v1.1.0 (2026-12-26)

### Faster forward runs

Forward runs are 1.6 to 2 times faster, with the same results apart from rounding. A 48-hour `12SE1` run with `EBI` now averages 17.0 s per model hour on an A100 (was 29) and 61.5 s on an L4 (was 126). See [Current Speed](docs/EVALUATION_12SE1.md#current-speed-v11).

- `chem_chunk_size: auto` picks larger chemistry chunks for forward runs, based on the solver and the GPU.
- New option `chem_sort` groups cells that need a similar amount of chemistry work. The provided forward configs set it to `step_count`; the code default is `none`.
- The ISORROPIA rescue solver stops as soon as every cell in the batch has converged.

### Closer to CMAQ v6.0

Over the 48-hour `12SE1` benchmark, surface biases against CMAQ v6.0 are +0.9% for O3 (v1.0: +1.5%), -1.0% for HNO3 (v1.0: +11.5%) and -2.7% for PM2.5 ammonium (v1.0: -8.8%). PM2.5 nitrate is -3.4% (v1.0: -2.1%), with less error overall. See [48-Hour Accuracy](docs/EVALUATION_12SE1.md#48-hour-accuracy-v11).

- CMAQ's own `EBI` chemistry solver for `cb6r5_ae7_aq` (`chem_solver: ebi`, forward runs only). The parity config uses it.
- Biogenic emissions (`BEIS4`) and `STAGE` gas deposition are computed every sync step instead of once per hour.
- Aerosols now affect photolysis (`phot_aero_optics`), and marine DMS emissions (`MGEMIS`) are included.
- CMAQ's size-distribution check on initial and boundary aerosols (`aero_icbc_check`).
- ISORROPIA II follows CMAQ v6.0 by default, including its reverse-mode bug. Set `isorropia_reverse_bugfix: true` to fix that bug.
- Hourly averages, density timing, boundary-layer height and HCHO surface exchange follow CMAQ's code.
- Defaults follow the EPA run scripts: `PVO3` off, `hadv_cfl: 0.95`, surface HONO on.

### Running the model

- All workflow options are set in YAML or JSON files, and unknown keys stop the run.
- Restarts can be chained as in CMAQ, and interrupted adjoint and HVP runs can resume.
- New run checks and diagnostics: unfinished solver cells, out-of-range values and emissions by source.
- `runs/h200/` reproduces every `12SE1` run on one large GPU.
- `tools/` includes test programs that compare the code with CMAQ's original Fortran.

### Upgrading from v1.0

1. **Rebuild your input bundle.** Bundles from v1.0 lack the inputs for the per-step emissions and deposition and for marine DMS.
2. **Add `chem_sort: step_count`** under `advanced:` in your forward configs.
3. **Check your other settings.** Command-line options are now YAML keys, and the old `cmaq_iso_compat` key was replaced by `isorropia_reverse_bugfix` and `isorropia_sulfate_poor`. The templates in `configs/` show the current keys.
4. **Expect different concentrations from v1.0,** because of the physics changes above. The speed changes don't alter results.

### Known limits

- The Atlanta adjoint results in `docs/SENSITIVITY_ATLANTA.md` are still from v1.0.0.
- v1.1 has not been timed on H100, H200, GH200 or B200 GPUs, or in the sensitivity modes.
- One run uses one GPU.

## v1.0.0 (2026-12-06)

First public release.
