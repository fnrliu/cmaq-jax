# Observation Operators (`feat/obs-operator`) — Phase 1 Hand-Back

**Phase:** Phase 1 (P1 Surface AQS + P2 TROPOMI NO2 + Observation Cost & Diagnostics + Validation Tests 1–10)
**Branch:** `feat/obs-operator` (not pushed or merged)
**Spec:** [`docs/dev/OBS_OPERATOR_SPEC.md`](OBS_OPERATOR_SPEC.md)

---

## 1. Commits & How to Run the Tests

Commits on `feat/obs-operator` (above spec commit `22342b6`):

1. `3cff267` — `obs: add Lambert projection, footprint overlap, vertical mapping and tests (1-4)`
   - `src/cmaq_jax/obs/grid_map.py`, `src/cmaq_jax/obs/vertical.py`
   - `tests/test_obs_grid_map.py`, `tests/test_obs_vertical.py`
2. `91a0845` — `obs: add ObsBatch, differentiable operators, cost/diagnostics, and AQS/TROPOMI NO2 readers`
   - `src/cmaq_jax/obs/__init__.py`, `src/cmaq_jax/obs/batch.py`, `src/cmaq_jax/obs/operators.py`, `src/cmaq_jax/obs/cost.py`
   - `src/cmaq_jax/obs/readers/__init__.py`, `src/cmaq_jax/obs/readers/aqs.py`, `src/cmaq_jax/obs/readers/tropomi.py`
3. `25090a6` — `obs: wire YAML observations block, preprocess_obs.py, and run_12se1_gpu.py integration`
   - `src/cmaq_jax/config.py`, `scripts/preprocess_obs.py`, `scripts/run_12se1_gpu.py`
   - `configs/obs_12se1.yaml`, `configs/12se1_cmaq_v6.0_benchmark_parity.yaml`
4. `ec743ad` — `tests(obs): add operator, padding, time-matching, gradient, and end-to-end adjoint tests (5-10)`
   - `tests/test_obs_operators.py`, `tests/test_obs_cost_ad.py`
5. *(next commit)* — `docs(obs): add User Guide, Technical Details, and Phase 1 hand-back`
   - `docs/USER_GUIDE.md`, `docs/TECHNICAL_DETAILS.md`, `docs/dev/OBS_OPERATOR_HANDBACK.md`

### Running the Validation Tests

```bash
# Fast CPU unit tests (Validation Tests 1–8 + reader, manifest, preprocess_obs CLI, YAML config)
.venv/bin/pytest tests/test_obs_grid_map.py tests/test_obs_vertical.py tests/test_obs_operators.py -v

# Gradient vs central FD (Test 9), end-to-end 2-hour 3D adjoint (Test 10), and forward diagnostics
.venv/bin/pytest tests/test_obs_cost_ad.py -v

# All Phase 1 observation tests together
.venv/bin/pytest tests/test_obs_grid_map.py tests/test_obs_vertical.py tests/test_obs_operators.py tests/test_obs_cost_ad.py -v

# Existing config/CLI regression tests
.venv/bin/pytest tests/test_config.py tests/test_12se1_cli.py -q
```

### Verification Summary (CPU, Synthetic Grids)

- **Test 1 (`test_1_projection_round_trip_12se1`):** 12SE1 LCC round-trip error `< 1e-6 m` in `float64` and `< 50 m` from `float32` `lat`/`lon`; tangent cone and `xcent != p_gam` offset verified.
- **Test 2 (`test_2_footprint_fractions_single_cell_and_four_cell_straddle`):** exact 1-cell footprint gives `1.0`; 4-cell straddling footprint sums strictly to `1.0` (`0.25` each for even `n`, exact unit sum for `n=5`); `footprint="center"` and super-observation error/averaging verified.
- **Test 3 (`test_3_air_column_and_hydrostatic_surface_pressure`):** uniform 1 ppmV column matches `1e-6 * sum(m_l) / M_air` to `1e-14`; hydrostatic surface pressure and midpoints match input; `airdens * dz` vs `rhoj * |dx3| * msfx2` cross-check passes.
- **Test 4 (`test_4_overlap_matrix_mass_conservation`):** `P` conserves mass over shared pressure bounds (`clip`), conserves full model column mass under surface-pressure mismatch (`stretch`), and assigns exact `0.0` to retrieval layers above `vgtop`.
- **Test 5 (`test_5_tropomi_kernel_sanity_and_apriori_recovery`, `test_5b_tropomi_netcdf_reader_qa_and_variables`):** `A_trop = 1` recovers exact tropospheric column; applying operator to a-priori profile `x_a` recovers exact a-priori tropospheric column; synthetic S5P L2 NetCDF-4 group paths, `time` + `delta_time`, and `qa_value >= 0.75` filtering verified.
- **Test 6 (`test_6_linearity_of_linear_point_and_aod_operators`):** `H(a*x1 + b*x2) = a*H(x1) + b*H(x2)` holds to `1e-12` for linear 3D, bilinear point, and 2D AOD operators.
- **Test 7 (`test_7_padding_invariance_cost_and_gradient`):** two different `(n_obs_max, n_nnz_max)` paddings produce identical cost and gradient (`atol=1e-15`) for both linear and CrIS log operators; all-padding empty hours give exact `0.0` cost and `0.0` gradient.
- **Test 8 (`test_8_aqs_time_matching_and_unit_conversion`):** `2022-07-01 14:00 LST` at `GMT-5` maps to model hour `19` (`19:00 UTC`), date rollover `21:00 LST` at `GMT-5` maps to `02:00 UTC` next day (hour `26`), satellite `18:37:12 UTC` maps to hour `18`, and AQS `O3`/`CO` ppm values convert to `ppbV`.
- **Test 9 (`test_9_cost_gradient_vs_central_fd_linear_pm25_and_cris_log`):** `dJ_obs/dfield` matches central FD within `rtol=1e-6` (linear 3D/point and `compute_pm25` through `AeroState`) and `rtol=1e-5` (CrIS log-space OE), with zero gradient on observation constants (`stop_gradient`) and finite gradients at zero concentration.
- **Test 10 (`test_10_end_to_end_adjoint_with_surface_and_footprint_obs`):** 2-hour coupled 3D `run_hourly_adjoint` (`_make_small_3d_problem`, `ROS3` + `AERO7`) with `obs_hour_loss` combining 1 surface O3 site and 1 straddling TROPOMI NO2 pixel matches central FD w.r.t. NO and NO2 emission controls within `rtol=2e-3`.
- **CLI / Config / Bundle checks:** `test_obs_bundle_save_load_and_manifest_mismatch_rejection`, `test_preprocess_obs_cli_and_yaml_config_parsing`, and `test_forward_diagnostics_obs_equiv_and_summary_day_night` all pass; existing regression suites `tests/test_config.py` (24/24), `tests/test_12se1_cli.py` (4/4), `tests/test_preprocess_cmaq_and_metadata.py` (5/5), and `tests/test_runtime_sanity.py` (5/5) all pass unchanged.

---

## 2. Product Variables Used (Name, Units, Manual Reference)

> **Important (Ground Rule 9):** Per owner instructions, no external observation data have been downloaded yet. All variable names, group paths, shapes, units, and indexing below come from the official product documentation and have been exercised on synthetic files. Real-file verification against downloaded EPA AQS and S5P L2 NO2 files will be performed immediately once the owner specifies the data directory / execution host.

### P1: EPA AQS Pre-Generated Hourly CSV (`src/cmaq_jax/obs/readers/aqs.py`)

**Manual reference:** U.S. EPA AirData / AQS Pre-Generated Hourly Data Files documentation & AQS Parameter Code List.

| Column / Field | Role | Units / Convention | Notes |
|---|---|---|---|
| `Parameter Code` | Species filter | 5-digit AQS code | `44201` (O3), `42602` (NO2), `42101` (CO), `42401` (SO2), `88101` (PM2.5 FRM/FEM; optional `88502` via `include_non_frm_pm25: true`) |
| `Sample Measurement` | Observed value `y` | See `Units of Measure` | Converted to `ppbV` (gases: `ppm * 1e3`, `ppb * 1`, `ppt * 1e-3`) or `ug m^-3` (PM2.5) |
| `Units of Measure` | Unit verification & conversion | String | Explicitly parsed; unknown unit raises `ValueError` |
| `Latitude`, `Longitude` | Monitor coordinates | `deg N`, `deg E` | Projected via spherical LCC (`R = 6,370,000 m`) |
| `Date GMT`, `Time GMT` | UTC hour-beginning stamp | `YYYY-MM-DD`, `HH:MM` | Preferred when present in AirData hourly CSVs |
| `Date Local`, `Time Local`, `GMT Offset` | LST hour-beginning stamp + offset | `YYYY-MM-DD`, `HH:MM`, hours | Fallback when `Date GMT`/`Time GMT` absent: `UTC = LST - gmt_offset` |
| `State Code`, `County Code`, `Site Num`, `POC` | Monitor ID | Strings | Combined as `SS-CCC-NNNN-POC` in `obs_equiv` diagnostics |
| `Qualifier` | Optional QA flag | String | Optionally filtered via `drop_qualified: true` |

### P2: Sentinel-5P TROPOMI Level-2 NO2 (`src/cmaq_jax/obs/readers/tropomi.py`)

**Manual reference:** Sentinel-5 precursor / TROPOMI Level 2 Product User Manual Nitrogen Dioxide (`S5P-KNMI-L2-0021-MA`, KNMI), Section 8.6 ("Using the averaging kernel") and NetCDF Product Format tables.

**Model-comparison equation implemented (quoted in `operators.py` and `readers/tropomi.py`):**
- $A_{\text{trop}, l} = A_l \cdot (M / M_{\text{trop}})$ for $0 \le l \le l_{\text{TM5, tp}}$ (0-based inclusive), $0$ for $l > l_{\text{TM5, tp}}$.
- $p_{\text{lower}, l} = a_{l, 0} + b_{l, 0}\, p_s$, $p_{\text{upper}, l} = a_{l, 1} + b_{l, 1}\, p_s$.
- $N_{v,\text{trop}}^{\text{model}} = \sum_{l=0}^{l_{\text{tp}}} A_{\text{trop}, l}\,(P c)_l\;[\text{mol m}^{-2}]$.

| NetCDF Path | Shape | Units | Notes |
|---|---|---|---|
| `PRODUCT/nitrogendioxide_tropospheric_column` | `(time, scanline, ground_pixel)` | `mol m^-2` | Observed tropospheric VCD `y` |
| `PRODUCT/nitrogendioxide_tropospheric_column_precision` | `(time, scanline, ground_pixel)` | `mol m^-2` | Random retrieval precision for `sigma` |
| `PRODUCT/averaging_kernel` | `(time, scanline, ground_pixel, layer)` | `1` | Total-column AK $A_l$ on 34 TM5 layers (surface-to-TOA) |
| `PRODUCT/air_mass_factor_troposphere` | `(time, scanline, ground_pixel)` | `1` | Tropospheric AMF $M_{\text{trop}}$ |
| `PRODUCT/air_mass_factor_total` | `(time, scanline, ground_pixel)` | `1` | Total AMF $M$ |
| `PRODUCT/tm5_tropopause_layer_index` | `(time, scanline, ground_pixel)` | `1` (int) | 0-based inclusive index $l_{\text{TM5, tp}}$ of highest tropospheric TM5 layer |
| `PRODUCT/tm5_constant_a` | `([time,] layer, vertices=2)` | `Pa` | Hybrid pressure offset (`vertices=0` lower, `1` upper) |
| `PRODUCT/tm5_constant_b` | `([time,] layer, vertices=2)` | `1` | Hybrid surface-pressure multiplier |
| `PRODUCT/qa_value` | `(time, scanline, ground_pixel)` | `1` (`0..1`) | Filtered by `qa_value >= qa_min` (default `0.75`) |
| `PRODUCT/latitude`, `PRODUCT/longitude` | `(time, scanline, ground_pixel)` | `deg` | Pixel centers (used for superob cell grouping and `footprint="center"`) |
| `PRODUCT/time`, `PRODUCT/delta_time` (fallback `PRODUCT/time_utc`) | `(time,)`, `(time, scanline[, ground_pixel])` | CF time units (`s`, `ms`) | Parsed dynamically from CF `units` attribute |
| `PRODUCT/SUPPORT_DATA/GEOLOCATIONS/latitude_bounds`, `longitude_bounds` | `(time, scanline, ground_pixel, corner=4)` | `deg` | Pixel corner coordinates for footprint overlap |
| `PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure` | `(time, scanline, ground_pixel)` | `Pa` | TM5/ECMWF pixel surface pressure $p_s$ |

### Model Bundle Fields Used (`grid.npz` and `hourly/hour_XXXX.npz`)

- `grid.npz`: `gdtyp`, `p_alp`, `p_bet`, `p_gam`, `xcent`, `ycent`, `xorig`, `yorig`, `xcell`, `ycell`, `x3face`, `vgtop`, `msfd2`, `sdate`, `stime`, `tstep`, `n_hours`, `hour_jdate`, `hour_jtime`, `gdnam`, `mech_name`, `species_names`.
- `hourly/hour_XXXX.npz`: `zf` [m], `airdens` [kg m⁻³] (fallback `rhoj` [kg m⁻²]), `pres` [atm], surface pressure `prsfc` checked in order `prsfc`, `sgas_prsfc`, `beis_prsfc`, `stage_ae_prsfc` [Pa].

---

## 3. Deviations from `OBS_OPERATOR_SPEC.md` & Rationale

1. **Real-file inspection & 12SE1 checks (§0.9, §6.11–13) deferred until owner directs where to run:**
   No external files were downloaded and no 12SE1 forward/preprocessing runs were executed yet, as explicitly instructed.
2. **Default `surface_handling="stretch"` in `build_pressure_overlap_matrix` (§4.2):**
   Spec allows stretching or clipping when retrieval surface pressure differs from model surface pressure and asks to document the choice. We default to `stretch` (linear $\sigma$-rescaling of model interfaces between `vgtop` and $p_{s,\text{ret}}$) so near-surface NO2 in mountain/valley cells is not silently truncated when $p_{s,\text{mod}} > p_{s,\text{ret}}$, while keeping retrieval layers above `vgtop` strictly zero. `surface_handling: clip` is available as a YAML option and both modes are unit-tested.
3. **Jacobian-weighted bilinear quad sub-sampling (§3.3):**
   The `n x n` footprint lattice weights each sub-point by the exact bilinear quadrilateral Jacobian $|\det J(u, v)|$ (reducing to uniform `1/n^2` on rectangles/parallelograms while staying area-accurate on trapezoidal swath-edge pixels) and sorts the 4 corners counter-clockwise around their projected centroid to guard against corner permutation.
4. **Gravity constant `GRAV = 9.80622 m s^-2` (§4.1):**
   Uses CMAQ's `CONST%GRAV` matching all other modules in `cmaq_jax` (`0.004%` from `9.80665`), while dry-air molar mass uses `M_AIR_KG_MOL = 0.0289644 kg mol^-1` exactly as specified in §4.1.
5. **Product directory naming & `obs_equiv` subfolder (§4.3, §5.2):**
   `surface_aqs` expands into per-species products (`surface_aqs_O3`, `surface_aqs_NO2`, `surface_aqs_CO`, `surface_aqs_SO2`, `surface_aqs_PM25`) under `obs_bundle/<product>/hour_XXXX.npz`. Forward diagnostics are written to `<output_dir>/obs_equiv/<product>/obs_equiv_hour_XXXX.npz` (preventing filename collisions across products) and `<output_dir>/obs_summary.json`.
6. **Minimum padded dimensions (`>= 1`) & `sigma` pad value `1.0` (§4.3):**
   Hours/products with zero observations still pad to `n_obs_max >= 1`, `n_nnz_max >= 1` with `mask=False`, `w=0`, `flat_idx=0`, `row=0`, `sigma=1.0`, plus double-`jnp.where` guards in `obs_batch_cost`, ensuring zero NaNs in forward and reverse passes.
7. **Super-observation random precision variance (§5.3):**
   Computes $\sigma^2 = (\sum_{p=1}^n \sigma_{\text{prec},p}^2) / n^2 + (r_{\text{repr}}\,\bar{y})^2$, generalizing `precision^2 / n + (rel_repr * y)^2` cleanly when pixels within a cell have differing retrieval precisions.
8. **Layer-0 slice for surface `pm25` point operators (§4.4):**
   `extract_model_field` slices layer `0` of `aero_aconc` before calling `compute_pm25` when `operator_kind == "point"`, producing identical values while avoiding 35× redundant aerosol computations.
9. **Phase 2 items not yet included:**
   Readers for P3 (`tropomi_hcho`), P4 (`cris_nh3`), P5 (`aod`), and P6 (`tempo_no2`/`tempo_hcho`) are deferred to Phase 2 (and raise `NotImplementedError` if selected in `preprocess_obs.py`). The core `apply_cris_log`, `apply_aod`, and `build_logp_interp_matrix` operators are already implemented and AD-tested.

---

## 4. Real-Data 12SE1 Numbers (§6.11–13)

*Not yet run (awaiting owner instructions on where to download raw AQS / TROPOMI NO2 files and where to run 12SE1 preprocessing and forward EBI verification).*

Pending checks once data location is specified:
- §6.11: Preprocess 2022-07-01/02 AQS (`O3, NO2, CO, SO2, PM2.5`) and TROPOMI NO2 orbits; confirm real-file variable names/units/ordering against manuals and report counts per hour and QA rejection fraction.
- §6.12: Forward EBI run on 12SE1 v3 bundle with `observations:` enabled; report `obs_summary.json` and maps.
- §6.13: Verify `aconc` bitwise identity with `observations:` on vs. off on 12SE1.

---

## 5. Open Questions for the Owner

1. **Where should raw observations be downloaded / stored, and where should 12SE1 checks (§6.11–13) run?** (e.g., local `~/cmaq_obs/` on CPU + remote GPU node or Colab for the 48 h EBI forward check, and whether NASA Earthdata `~/.netrc` is already configured on that machine for S5P L2 NO2 RPRO v2.4+ downloads).
2. **AQS PM2.5 parameter codes:** Default uses regulatory FRM/FEM hourly `88101` only (`include_non_frm_pm25: false`). Should non-FRM continuous hourly monitors (`88502`) also be included by default for 12SE1, or kept opt-in?
3. **TROPOMI NO2 surface-pressure handling:** Is `surface_handling: stretch` (default, aligning model surface to TM5 `surface_pressure` to preserve boundary-layer NO2 over topography) preferred over `clip` for 12SE1 and future assimilation runs?
4. **AQS collocated POCs & negative values:** When a site has multiple POCs in the same hour, Phase 1 keeps each `(State-County-Site-POC)` separately and retains small negative instrument-zero values (with `sigma = max(abs_floor, rel * |y|)`). Should multiple POCs at the same site be averaged or kept separate, and should negative measurements be filtered?
5. **Phase 2 product choices (for planning after review):**
   - For P5 (AOD), do you prefer **MODIS** (e.g. MAIAC MCD19A2 / MOD04) or **VIIRS** (NOAA/NASA AERDB L2)?
   - For P4 (CrIS NH3), confirm whether July 2022 CFPR v1.6.x data are available for 12SE1.
