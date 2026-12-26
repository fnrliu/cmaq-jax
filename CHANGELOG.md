# Changelog

## Unreleased

### Closer to CMAQ v6.0

- Vertical eddy diffusivity (`Kz`), `MOLI`/`HOL`, `KZMIN`, `LPBL`, and `CONVCT` are now computed at every sync-step midpoint from time-interpolated meteorology (matching CMAQ `GET_MET -> EDDYX`), controlled by the YAML key `kz_per_step` (default `auto`: on whenever `USTAR` is available; `false` restores hourly-interpolated `Kz`). New bundles store `USTAR`, `HFX`, and `LH` for exact `ASX_DATA_MOD.F` stability; existing v3 bundles work without rebuilding by interpolating the virtual heat flux recovered from stored hourly `HOL`.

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
