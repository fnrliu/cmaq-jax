# Changelog

## v1.1.1

Concentrations change slightly from v1.1.0 because of the physics parity updates below (including photolysis dry-air density, which is always on).

### Closer to CMAQ v6.0

- **Per-step vertical mixing (`kz_per_step`):** Vertical eddy diffusivity (`Kz`), `MOLI`/`HOL`, `KZMIN`, `LPBL`, and `CONVCT` are now computed in `float64` at every sync-step midpoint from time-interpolated meteorology (matching CMAQ `GET_MET -> EDDYX`), controlled by `kz_per_step` (default `auto`: on whenever `USTAR` is available; `true` requires those inputs; `false` restores hourly-interpolated `Kz`). New bundles store `USTAR`, `HFX`, and `LH` for exact `ASX_DATA_MOD.F` stability; existing v3 bundles work without rebuilding by interpolating the virtual heat flux recovered from stored hourly `HOL`.
- **ISORROPIA II crustal-rich subcase P13 (`isorropia_p13`):** Added CMAQ v6.0 `CALCP13`/`FUNCP13` parity for sulfate-poor crustal-rich cells (`(Ca+K+Mg)/SO4 > 2`), now the default (`isorropia_p13: cmaq`); `isorropia_p13: exact` remains available for simultaneous equilibrium.
- **ISORROPIA II coarse-mode reverse parity (`isorropia_reverse`):** Added `isorropia_reverse: cmaq` (default) alongside `exact` (the previous Newton/branchless-pairing solver, bit-identical to v1.1.0). Like `isorropia_p13` and `phot_o3_column_timing`, `cmaq` copies CMAQ v6.0's reverse-mode behaviors for parity rather than as better physics: in `ISRP4R` (`CALCV7`, `CALCU8`, `CALCW13`) and `CALC_H2O`, `W13` omits `NH4NO3`/`NH4Cl` water pairing, recounts NaCl's chloride after `CaCl2` (`CLFR = Cl - 2*CaCl2`), sets `CMGSO4 = SO4FR`, omits free `Ca` from charge balance (`CAI = 0`), resets alkaline particles to neutral (`HI <= TINY -> sqrt(AKW)`), and omits residual `Ca` pairing in `V7`/`U8`/`L9`, while keeping smooth RH tables and smooth equilibrium constants across 298 K. In sulfate-poor cases it solves the closed-form quadratic directly (no Newton loop), speeding up `aero_3d_step` on CPU by ~1.5x. `isorropia_reverse: cmaq` cannot be combined with `isorropia_reverse_bugfix: true` (set `isorropia_reverse: exact` when enabling the bugfix).
- **Per-step solar zenith angle (`solar_per_step`):** Photolysis (`solar_geometry` / `GETZEN2`, `lsunlight`, and Earth–Sun distance `rsqd`) and cloud chemistry (`ASX_DATA_MOD -> czangle`) now evaluate solar geometry at every sync-step midpoint instead of interpolating hourly `cos_sza`, controlled by `solar_per_step` (default `auto`: on when grid `lat`/`lon` and `solar_jdate` are present; `true` requires them; `false` restores hourly-interpolated `cos_sza`).
- **Per-step photolysis spectral surface albedo (`phot_surface_albedo`):** Ported CMAQ `PHOTOLYSIS_ALBEDO.F` (`INITIALIZE_ALBEDO` / `GET_ALBEDO` with zenith, seasonal, snow, and sea-ice adjustments, `0.8` zenith floor, `MAXIMUM_ALBEDO` cap, and `PHOT_OPTICS.dat` class maps for `NLCD40`, `NLCD50`, `MODIS`, and `USGS24`). New preprocessing stores collapsed land-use reference weights (`phot_alb_ref`, `phot_alb_scheme`) in `grid.npz`; `tools/add_phot_albedo_to_bundle.py` adds them (along with daily OMI maps) to an existing v3 bundle non-destructively (`grid_with_albedo.npz`). Controlled by `phot_surface_albedo` (default `auto`: falls back to the fixed albedo with a `WARNING` if missing; `true` requires `phot_alb_ref`; `false` keeps the fixed albedo).
- **OMI ozone column timing (`phot_o3_column_timing`):** Added CMAQ `o3totcol.f` daily-map timing (`phot_o3_column_timing: cmaq`, default) alongside time-interpolated maps (`interpolate`, which selects bracketing maps at each time). Like `isorropia_p13`, `cmaq` reproduces a CMAQ quirk for parity: `o3totcol.f` updates its map pair only on UTC date changes and extrapolates linearly (`x1 > 1`) after ~12 UTC. Preprocessed `grid.npz` (or `tools/add_phot_albedo_to_bundle.py`) stores the regridded 00 UTC daily map pairs so midnight transitions switch cleanly and mid-day restarts stay invariant; missing maps fall back to hourly-interpolated `phot_total_o3_col` with a `WARNING`.
- **Seasonal minimum stratospheric O3 fraction (`SEAS_STRAT_O3_MIN.F`):** Ported `SEASONAL_STRAT_O3` (including CMAQ's `MBAR_PER_PA = 9.86923267e-3` factor for `VGTOP`), replacing the hardcoded `0.55` constant in `phot_3d_step` and computing `MIN_STRATO3_FRAC` once per UTC date outside the jitted step.
- **Photolysis dry-air density (`phot.F`):** `_run_phot` now passes `_get_airdens_3d(m_in) * DENS_CONV` (`DENS * DENS_CONV`, matching CMAQ `BLKDENS`) to `phot_3d_step` instead of computing moist ideal-gas density from `P` and `T` (~2.6% higher at the surface). This is always active and slightly increases photolysis rates with density-dependent quantum yields (e.g., acetone, `ALD2`, `MGLY`, `ACRO`, `FORM`, and `O3 -> O1D`).

### Diagnostics & Guardrails

- **Defaults-in-use report:** Run headers and `run_summary.json` (`defaults_in_use`) now list every missing bundle physics input that was replaced by a default or fallback, along with the value used.
- **Checkpoint compatibility checks:** Reusing forward checkpoints saved with a different `kz_per_step`, `isorropia_p13`, `isorropia_reverse`, `solar_per_step`, `phot_surface_albedo`, or `phot_o3_column_timing` setting is now refused (older checkpoints without those keys count as their v1.1.0 behavior).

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
