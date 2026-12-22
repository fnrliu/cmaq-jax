# Observation Operators (`feat/obs-operator`) — Phase 1 & Phase 2 Hand-Back

**Phases:**
- **Phase 1:** P1 Surface AQS + P2 TROPOMI NO2 + Observation Cost & Diagnostics + Validation Tests 1–10
- **Phase 2:** P3 TROPOMI HCHO + P5 VIIRS Deep Blue 550 nm AOD (+ `return_aod_550`) + P4 NASA TROPESS CrIS NH3 V1 + P6 TEMPO NO2/HCHO (synthetic-only)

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
5. `3f6765f` — `docs(obs): add User Guide, Technical Details, and Phase 1 hand-back`
   - `docs/USER_GUIDE.md`, `docs/TECHNICAL_DETAILS.md`, `docs/dev/OBS_OPERATOR_HANDBACK.md`
6. `3cf5a2f` — `obs(tropomi): prefer precision_kernel for sigma and record precision_var in manifest`
7. `0a82a91` — `obs(aqs): average collocated POCs per site-hour and drop values below -abs_floor`
8. `35c05b7` — `obs(vertical): include water vapor in hydrostatic pressure integration`
9. `2ebc4c7` — `obs(tropomi): check PRODUCT/nitrogendioxide_tropospheric_column_precision_kernel (v2.4.0)`
10. `a9e01b8` — `obs(aqs): speed up full-year CSV parsing with indexed csv.reader and GMT date prefilter`
11. `00cdfab` — `docs(obs): record real-file TROPOMI/AQS verification, 12SE1 §6.11 counts, and surface v3 stats`
12. `4251a07` — `obs(run): pass observation batches via per-hour loader callable instead of prebuilt list`
13. `ccf2959` — `notebooks: add Colab L4 12SE1 observation-operator forward check notebook`
14. `0f9a04e` — `docs(obs): document CMAQ dry-air ppmV convention and Colab L4 obs check notebook`
15. `008bea8` — `obs(tropomi): add P3 TROPOMI HCHO reader, a-priori offset operator, and tests`
16. `669faf3` — `obs(aod): add P5 VIIRS Deep Blue 550 nm reader, return_aod_550 option, and tests`
17. `c97eddb` — `obs(cris): add P4 NASA TROPESS CrIS NH3 V1 reader, log-OE RVMR operator, and tests`
18. `2bee9f7` — `obs(tempo): add P6 TEMPO L2 NO2/HCHO scattering-weight reader and synthetic tests`
19. `7b9d674` — `docs(obs): update obs_12se1.yaml, user/technical docs, and Phase 2 hand-back`
20. `df93093` — `obs(cris): add SZA daytime_only filter, optional quality flag check, and sigma/ln(VMR) tests`
21. `bba3d2c` — `notebooks: switch Colab L4 obs check to obs_12se1_v3_all with return_aod_550`
22. `773f45d` — `docs(obs): record CrIS daytime_only day/night counts and obs_12se1_v3_all bundle`
23. *(following commits)* — add configurable satellite `abs_floor`, per-product `evaluate_only` (default `true` for `cris_nh3`), correct CrIS $\sigma$ / `observation_error` documentation, and rebuild `obs_12se1_v3_all`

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
- **CLI / Config / Bundle checks:** `test_obs_bundle_save_load_and_manifest_mismatch_rejection`, `test_preprocess_obs_cli_and_yaml_config_parsing`, and `test_forward_diagnostics_obs_equiv_and_summary_day_night` all pass; Phase 2 unit tests (`test_tm5_midpoint_to_edges_round_trip`, `test_p3_tropomi_hcho_kernel_apriori_linearity_and_reader`, `test_p5_viirs_deep_blue_aod_reader_operator_and_return_aod_550`, `test_p4_tropess_cris_nh3_reader_operator_gradient_and_cli`, `test_p6_tempo_no2_and_hcho_synthetic_readers_operators_and_cli`) all pass (`43 passed` across `test_obs_grid_map.py`, `test_obs_vertical.py`, `test_obs_operators.py`, `test_config.py`; `3 passed` in `test_obs_cost_ad.py`; `9 passed` in `test_12se1_cli.py` + `test_preprocess_cmaq_and_metadata.py`).

---

## 2. Product Variables Used (Name, Units, Manual Reference) — **Real-File Verified**

> **Real-file verification (Ground Rule 9):** Confirmed directly against downloaded EPA AQS 2022 hourly CSVs (`~/cmaq_obs/aqs/hourly_{44201,42602,42101,42401,88101}_2022.zip`) and Sentinel-5P TROPOMI L2 NO2 RPRO v02.04.00 (`processor_version=2.4.0`, `product_version=2.2.0`) orbit `S5P_RPRO_L2__NO2____20220701T180058_20220701T194228_24436_03_020400_20230203T014629.nc` in `~/cmaq_obs/tropomi_no2/`.
>
> **Important real-file finding:** In S5P RPRO v2.4.0, `nitrogendioxide_tropospheric_column_precision_kernel` lives directly in **`/PRODUCT/`** (not `/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/`, which contains `nitrogendioxide_total_column_precision_kernel`). `readers/tropomi.py` checks `PRODUCT/` first, then `PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/`, then falls back to `PRODUCT/nitrogendioxide_tropospheric_column_precision`, and records the exact path used in `MANIFEST.txt` and `resolved_config.json`.
>
> **Download note:** `~/.netrc` was not present on this Mac, so the 4 NASA CMR-matched RPRO v02.04.00 orbits (`24435`, `24436`, `24449`, `24450`) were downloaded from the public Copernicus AWS Open Data mirror (`https://meeo-s5p.s3.amazonaws.com/RPRO/L2__NO2___/2022/07/{01,02}/`) with identical filenames.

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

| NetCDF Path | Verified Shape & Dtype (Orbit 24436) | Units | Verified Notes |
|---|---|---|---|
| `PRODUCT/nitrogendioxide_tropospheric_column` | `(1, 4172, 450)` `float32` | `mol m-2` | Observed tropospheric VCD `y` (12SE1 `qa>=0.75` mean `2.19e-5`) |
| `PRODUCT/nitrogendioxide_tropospheric_column_precision_kernel` | `(1, 4172, 450)` `float32` | `mol m-2` | **Used for `sigma`** (preferred when present; 12SE1 mean `1.00e-5`, ~91% of total precision, 100% finite on `qa>=0.75`) |
| `PRODUCT/nitrogendioxide_tropospheric_column_precision` | `(1, 4172, 450)` `float32` | `mol m-2` | Fallback precision if `precision_kernel` absent (12SE1 mean `1.11e-5`) |
| `PRODUCT/averaging_kernel` | `(1, 4172, 450, 34)` `float32` | `1` | Total-column AK $A_l$ on 34 TM5 layers (surface-to-top) |
| `PRODUCT/air_mass_factor_troposphere` | `(1, 4172, 450)` `float32` | `1` | Tropospheric AMF $M_{\text{trop}}$ |
| `PRODUCT/air_mass_factor_total` | `(1, 4172, 450)` `float32` | `1` | Total AMF $M$ |
| `PRODUCT/tm5_tropopause_layer_index` | `(1, 4172, 450)` `int32` | `1` | 0-based inclusive index $l_{\text{TM5, tp}}$ (`19..21`, median `20` over 12SE1 -> `[112.1, 95.8] hPa`) |
| `PRODUCT/tm5_constant_a` | `(34, 2)` `float32` | `Pa` | Hybrid pressure offset; layer 0 `[101325.0, 100535.6] Pa` -> layer 33 `[18.6, 0.0] Pa` (strictly surface-to-top, contiguous) |
| `PRODUCT/tm5_constant_b` | `(34, 2)` `float32` | `1` | Hybrid surface-pressure multiplier (`b[0,0]=1.0`, `b[33,1]=0.0`) |
| `PRODUCT/qa_value` | `(1, 4172, 450)` `uint8` (`scale_factor=0.01`) | `1` (`0..1`) | Auto-scaled by `netCDF4` to `[0.0, 1.0]`; filtered by `qa_value >= 0.75` |
| `PRODUCT/latitude`, `PRODUCT/longitude` | `(1, 4172, 450)` `float32` | `degrees_north`, `degrees_east` | Pixel centers (used for superob cell grouping and `footprint="center"`) |
| `PRODUCT/time`, `PRODUCT/delta_time` (fallback `PRODUCT/time_utc`) | `(1,)` `int32`, `(1, 4172)` `int32` | `seconds since 2010-01-01 00:00:00`, `milliseconds since 2022-07-01 00:00:00` | Matches `time_utc` ISO-8601 strings to the millisecond |
| `PRODUCT/SUPPORT_DATA/GEOLOCATIONS/latitude_bounds`, `longitude_bounds` | `(1, 4172, 450, 4)` `float32` | deg (`units=None`) | Pixel corner coordinates for footprint overlap |
| `PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure` | `(1, 4172, 450)` `float32` | `Pa` | TM5/ECMWF pixel surface pressure $p_s$ |

### P3: Sentinel-5P TROPOMI Level-2 HCHO (`src/cmaq_jax/obs/readers/tropomi.py`) — **Real-File Verified**

**Manual reference:** Sentinel-5 precursor / TROPOMI Level 2 Product User Manual Formaldehyde (`S5P-L2-DLR-PUM-400F`, DLR / BIRA-IASB, Section "Use of the averaging kernels and a priori profiles"; De Smedt et al., 2018, 2021; Vigouroux et al., 2020, AMT; Rodgers & Connor, 2003). Verified on `S5P_RPRO_L2__HCHO___20220701T180058_20220701T194228_24436_03_020401_20230315T002256.nc` (`processor_version=02.04.01`, `product_version=2.1`, downloaded from `meeo-s5p.s3.amazonaws.com` to `~/cmaq_obs/tropomi_hcho/`).

**Model-comparison equation implemented (quoted in `tropomi.py`):**
- $c_{a,l} = x_{a,l}^{\text{VMR}} \cdot (p_{\text{lower}, l} - p_{\text{upper}, l}) / (g \, M_{\text{air}})$ for $0 \le l \le l_{\text{TM5, tp}}$ (0-based inclusive).
- $N_{v,\text{trop}}^{\text{model}} = \underbrace{\sum_{l=0}^{l_{\text{tp}}} (1 - A_l)\, c_{a,l}}_{\text{ObsBatch.offset}} + \sum_{l=0}^{l_{\text{tp}}} A_l\, (P c)_l\;[\text{mol m}^{-2}]$ on CMAQ `FORM` (`species_index=26`).

| NetCDF Path | Verified Shape & Dtype (Orbit 24436) | Units | Verified Notes |
|---|---|---|---|
| `PRODUCT/formaldehyde_tropospheric_vertical_column` | `(1, 4172, 450)` `float32` | `mol m-2` | Tropospheric HCHO VCD `y` (12SE1 `qa>=0.5` mean `1.58e-4`) |
| `PRODUCT/formaldehyde_tropospheric_vertical_column_precision` | `(1, 4172, 450)` `float32` | `mol m-2` | Random precision used for `sigma` (12SE1 mean `1.29e-4`) |
| `PRODUCT/qa_value` | `(1, 4172, 450)` `uint8` (`scale_factor=0.01`) | `1` (`0..1`) | Comment: `"Recommend to ignore data with qa_value < 0.5"` -> default `qa_min=0.5` |
| `PRODUCT/time`, `PRODUCT/delta_time` | `(1,)` `int32`, `(1, 4172, 450)` `int32` | `seconds since 2010-01-01`, `ms since 2022-07-01` | 100% finite in ROI (`time_utc` is empty in RPRO v02.04.01) |
| `PRODUCT/SUPPORT_DATA/INPUT_DATA/tm5_constant_a`, `tm5_constant_b` | `(1, 34)` `float32` | `Pa`, `1` | **Layer midpoints** (not `(34, 2)` edges); inverted via `tm5_midpoint_to_edges` matching NO2's exact edges to `2e-3 Pa` / `1.2e-7` |
| `PRODUCT/SUPPORT_DATA/INPUT_DATA/tm5_tropopause_layer_index` | `(1, 4172, 450)` `int32` | `1` | 0-based inclusive (`19..21`, median `20` over 12SE1) |
| `PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure` | `(1, 4172, 450)` `float32` | `Pa` | Pixel surface pressure $p_s$ |
| `PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/averaging_kernel` | `(1, 4172, 450, 34)` `float32` | `1` | Total column AK $A_l$ (surface-to-top) |
| `PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/formaldehyde_profile_apriori` | `(1, 4172, 450, 34)` `float32` | `1` (VMR) | TM5-MP a-priori VMR profile used in `(1 - A) c_a` offset |
| `PRODUCT/SUPPORT_DATA/GEOLOCATIONS/latitude_bounds`, `longitude_bounds` | `(1, 4172, 450, 4)` `float32` | `degrees` | Pixel corners for footprint overlap |

### P4: NASA TROPESS CrIS Level-2 NH3 V1 (`src/cmaq_jax/obs/readers/cris.py`) — **Real-File Verified**

**Product availability & choice:** Two July 2022 CrIS L2 NH3 products cover 12SE1:
1. **Selected — NASA TROPESS CrIS L2 Ammonia Forward Stream Standard Product V1** (`TRPSDL2NH3CRS1FS` CrIS-JPSS1/NOAA-20, DOI `10.5067/7I3KMUCCJNEN`; `TRPSDL2NH3CRSFS` CrIS-SNPP; MUSES R1p17, hosted at **NASA GES DISC** `data.gesdisc.earthdata.nasa.gov`, 6 granules covering 2022-07-01..03 downloaded to `~/cmaq_obs/cris_nh3/`).
2. **Alternative (not used) — ECCC CFPR v1.6.4** (`noaa20/nh3/v1_6_4/{global,lite}/` and `snpp/nh3/v1_6_4/{global,lite}/` at `https://hpfx.collab.science.gc.ca/~mas001/satellite_ext/cris/`), which requires separate ECCC login credentials.

**Model-comparison equation implemented (verified verbatim against `observation_ops/x_test:source` to `1.34e-6`):**
- $\ln \hat{\mathbf{x}} = \ln \mathbf{x}_a + \mathbf{A}(\ln(\max(\mathbf{L} \mathbf{x}_{\text{model}}, \epsilon)) - \ln \mathbf{x}_a)$ in natural-log dry-air VMR (`[ln(VMR)]`, floor $\epsilon = 10^{-15}\;\text{mol/mol} = 10^{-6}\;\text{ppbV}$, using `NH3` from `nr_aconc` index `0` in `bundle_12se1_48h_v3`).
- Reduced to a scalar natural-log RVMR using normalized positive AK row sums $w_i = \max(\sum_j A_{ij}, 0) / \sum_k \max(\sum_j A_{kj}, 0)$:
  $$y = \sum_i w_i \ln x_i, \qquad h = \sum_i w_i (\ln \hat{\mathbf{x}})_i, \qquad \sigma = \max\Bigl(\sigma_{\text{floor}},\;\sqrt{\mathbf{w}^T \mathbf{S}_{\text{obs}} \mathbf{w} + r_{\text{repr}}^2}\Bigr) \quad [\ln(\text{VMR})]$$
  with default $\sigma_{\text{floor}} = 0$ and additive $r_{\text{repr}} = 0.1$ in $\ln(\text{VMR})$ space (not multiplied by $y$, since $\ln\text{VMR} \approx -20$ is shift-dependent and $\delta(\ln x) \approx \delta x / x$). Soundings with non-positive projected variance $\mathbf{w}^T \mathbf{S}_{\text{obs}} \mathbf{w} \le 0$ are dropped.

**Real-file `observation_ops/observation_error` ($S_{\text{obs}}$) audit — large and negative variances:**
- **Negative variances & non-PSD matrices:** Across all 6 July 2022 granules (`238,410` soundings globally), `observation_error` has `float32` asymmetry up to `1.65e-5` and **negative diagonal entries** on **`23,050 / 238,410` (`9.7%`)** soundings (down to **`-3.51e-2`** at upper-tropospheric / low-sensitivity levels). Inside the 12SE1 interior domain (`boundary_cells=3`), **`282 / 983` (`28.7%`)** of all soundings and **`139 / 226` (`61.5%`)** of the accepted 49-h daytime soundings have negative diagonal entries (down to `-5.37e-8` / `-3.62e-8`), and **`381 / 983` (`38.8%`)** of interior soundings (**`195 / 226` = `86.3%`** of accepted daytime soundings) have at least one negative eigenvalue `< -1e-7`. Projected $\mathbf{w}^T \mathbf{S}_{\text{obs}} \mathbf{w}$ remains positive on all 12SE1 soundings because $\mathbf{w}$ weights lower-tropospheric levels.
- **Very large variances:** Linearized MUSES log-space `observation_error` grows rapidly at low NH3 VMR: diagonal entries reach **`1.18e6`** globally (**`1,484.4`** in 12SE1), and $\mathbf{w}^T \mathbf{S}_{\text{obs}} \mathbf{w}$ reaches **`6.34e5`** globally ($\sigma = 796$) and **`747.6`** in 12SE1. Across the `226` accepted 12SE1 daytime soundings, $\sigma$ spans **`0.62–27.34` `ln(VMR)`** (`p10 = 1.60`, `p25 = 2.42`, `median = 4.08`, `p75 = 8.01`, `p90 = 15.31`, `max = 27.34`; `95/226` have $\sigma > 5$ and `44/226` have $\sigma > 10$). Large variances persist even at higher DOFS: among `signal_dof >= 0.5` (`n = 188 / 226`), $\sigma$ still has median `3.53`, p90 `11.75`, and max `27.34` (e.g., `dof = 0.57` with $\mathbf{w}^T \mathbf{S}_{\text{obs}} \mathbf{w} = 404.8$, $\sigma = 20.1$).
- **Default `evaluate_only: true`:** Because of these large and non-PSD `observation_error` variances, `cris_nh3` defaults to `evaluate_only: true` (included in forward `obs_equiv/` and `obs_summary.json` diagnostics, excluded from $J_{\text{obs}}$ and adjoint gradients).

| NetCDF Path | Verified Shape & Dtype (JPSS1 2022-07-01) | Units | Verified Notes |
|---|---|---|---|
| `x` | `(38681, 15)` `float32` | `1` (dry VMR) | Retrieved dry-air NH3 VMR (`-999.0` on below-surface levels `0..1`) |
| `pressure` | `(38681, 15)` `float32` | `hPa` (`* 100 -> Pa`) | Surface-to-top (`1018.5 -> 0.1 hPa`), `-999.0` below terrain |
| `latitude`, `longitude`, `target_id` | `(38681,)` `float32`, `int64` | `deg`, `1` | Sounding coordinates and ID |
| `time` | `(38681,)` `float64` | `seconds since 1993-01-01` | TAI93; `TAI93_EPOCH + time - 10.0` matches `datetime_utc` to `0.0 s` |
| `observation_ops/xa` | `(38681, 15)` `float32` | `1` (dry VMR) | A-priori dry-air VMR profile |
| `observation_ops/averaging_kernel` | `(38681, 15, 15)` `float32` | `1` | Natural-log AK (`A @ delta_ln`, verified on `x_test`) |
| `observation_ops/observation_error` | `(38681, 15, 15)` `float32` | `1` | `ln(VMR)` observation error covariance $S_{\text{obs}}$ (not strictly PSD; negative diagonals/eigenvalues and large variances up to `1.18e6` globally / `1,484` in 12SE1 — see audit above) |
| `observation_ops/signal_dof` | `(38681,)` `float32` | `1` | DOFS (`0..1.01`); filtered by `signal_dof >= qa_min` (default `0.1`) |

### P5: NASA VIIRS Deep Blue Level-2 550 nm AOD (`src/cmaq_jax/obs/readers/aod.py`) — **Real-File Verified**

**Algorithm choice & rationale:** Selected **NASA VIIRS Deep Blue** (`AERDB_L2_VIIRS_NOAA20` v2.1.0, 7 granules + `AERDB_L2_VIIRS_SNPP` v2.0.0, 6 granules; 13 unique granules downloaded from NASA LAADS DAAC to `~/cmaq_obs/viirs_aod/`) over Dark Target (`AERDT_L2_VIIRS_*`). Deep Blue retrieves over both dark vegetated land (Southeast US forests) and bright surfaces (urban cores, coastal sands, bare soils, western US domains), merges Deep Blue land + SOAR ocean into one QA-filtered best-estimate SDS, and includes pixel-level expected uncertainties over both land and ocean.

**Model-comparison equation:** $\tau_{550, p}^{\text{model}} = \sum_{(j,i)} f_{p,j,i}\,\text{aod\_550}[j,i]\;[1]$ with 6 km pixel corners synthesized from `(Latitude, Longitude)` via `swath_centers_to_corners`.

| NetCDF Path | Verified Shape & Dtype (NOAA-20 v2.1 / SNPP v2.0) | Units | Verified Notes |
|---|---|---|---|
| `Aerosol_Optical_Thickness_550_Land_Ocean_Best_Estimate` | `(402/404, 400)` `float32` | `1` | QA-filtered 550 nm AOD (`-999.0` fill; Land QA >= 2, Ocean QA == 3) |
| `Aerosol_Optical_Thickness_QA_Flag_Land`, `_Ocean` | `(402/404, 400)` `int32` | `1` | `0=no retrieval, 1=poor, 2=moderate (land), 3=good` |
| `Aerosol_Optical_Thickness_550_Expected_Uncertainty_Land`, `_Ocean` | `(402/404, 400)` `float32` | `1` | Merged for pixel precision (`-999.0` fill) |
| `Latitude`, `Longitude` | `(402/404, 400)` `float32` | `degrees` | 6 km swath cell centers (corners synthesized via midpoint lattice) |
| `Scan_Start_Time` | `(402/404, 400)` `float64` | `seconds` (TAI93) | Matches `time_coverage_start` via `TAI93_EPOCH + t - 10.0 s` |

### P6: NASA TEMPO Level-2 NO2 & HCHO (`src/cmaq_jax/obs/readers/tempo.py`) — **Synthetic-Only (No 2022 Data)**

> **Ground Rule 9 note:** TEMPO data begin in 2023 and do not cover July 2022. Paths follow the published NASA TEMPO Trace Gas Level 2 User Guide (V03/V04) and were tested exclusively against synthetic NetCDF-4 files; re-verify on a real 2023+ TEMPO granule before production use.

**Model-comparison equation:** $N_{v,\text{trop}}^{\text{model}} = \sum_{p_{\text{mid},l} \ge p_{\text{tp}}} (SW_l / \text{AMF}_{\text{trop}})\,(P c)_l\;[\text{mol m}^{-2}]$ (converting `molecules/cm^2` to `mol m^-2` via $10^4 / N_A$).

| Expected NetCDF Path (TEMPO L2 V03/V04) | Expected Shape | Units | Notes |
|---|---|---|---|
| `product/vertical_column_troposphere` (NO2) / `product/vertical_column` (HCHO) | `(mirror_step, xtrack)` | `molecules/cm^2` | Auto-converted to `mol m^-2` |
| `product/vertical_column_troposphere_uncertainty` / `vertical_column_uncertainty` | `(mirror_step, xtrack)` | `molecules/cm^2` | Auto-converted to `mol m^-2` |
| `product/main_data_quality_flag` | `(mirror_step, xtrack)` `int16` | `1` | `0=normal` (accepted when `qa_min >= 0.5`), `1=suspicious`, `2=bad` |
| `support_data/scattering_weights` | `(mirror_step, xtrack, swt_level)` | `1` | Surface-to-top layer scattering weights $SW_l$ |
| `support_data/amf_troposphere` (NO2) / `support_data/amf` (HCHO) | `(mirror_step, xtrack)` | `1` | Air mass factor |
| `support_data/surface_pressure` (+ attrs `Eta_A`, `Eta_B`), `tropopause_pressure` | `(mirror_step, xtrack)` | `hPa` (`* 100 -> Pa`) | Hybrid edges $p_{\text{edge}} = \eta_a + \eta_b p_s$ |
| `geolocation/latitude`, `longitude`, `latitude_bounds`, `longitude_bounds`, `time` | `(ms, xt[, 4])`, `(ms,)` | `deg`, CF `seconds` | Geolocation & pixel corners |

### Model Bundle Fields Used (`grid.npz` and `hourly/hour_XXXX.npz`)

- `grid.npz`: `gdtyp`, `p_alp`, `p_bet`, `p_gam`, `xcent`, `ycent`, `xorig`, `yorig`, `xcell`, `ycell`, `x3face`, `vgtop`, `msfd2`, `sdate`, `stime`, `tstep`, `n_hours`, `hour_jdate`, `hour_jtime`, `gdnam`, `mech_name`, `species_names`.
- `hourly/hour_XXXX.npz`: `zf` [m], `airdens` [kg m⁻³] (fallback `rhoj` [kg m⁻²]), `pres` [atm], `h2o` [ppmV], surface pressure `prsfc` checked in order `prsfc`, `sgas_prsfc`, `beis_prsfc`, `stage_ae_prsfc` [Pa].

### Dry vs. Moist Air Convention for `cmaq-jax` `ppmV` and Partial Columns

**Answer: `cmaq-jax` / WRF-driven CMAQ v6.0 `aconc` in `ppmV` is per mole of DRY air ($\mu\text{mol species} / \text{mol dry air}$), so the partial-column formula `c_l = x_l * 1e-6 * m_l_dry / M_air` is already exact and requires NO moisture adjustment.**

Evidence from CMAQ v6.0 Fortran and `cmaq-jax` conversion code:
1. **WRF/MCIP `DENS` (`airdens`) and `DENSA_J` (`rhoj`) are dry-air mass density** $\rho_d$ [kg dry air m⁻³]. Empirically on `bundle_12se1_48h_v3/hourly/hour_0018.npz`, `mean(airdens / rho_dry_ideal) = 1.00020` (where $\rho_{d,\text{ideal}} = P / [R_d T (1 + 1.6078\,q_v)]$), whereas `mean(airdens / rho_moist_ideal) = 0.99127` (`-0.87%`), and `airdens * dz` matches `DENSA_J * |diff(x3face)| * msfx2` to `2.90e-6`.
2. **Water vapor `H2O`:** `external/CMAQ/CCTM/src/gas/ebi_cb6r5_ae7_aq/hrdriver.F:106,390` (`MAOMV = 1.0E6 * MWAIR / MWWAT`; `H2O = MAOMV * QV`, matched by `src/cmaq_jax/io_cmaq.py:266`) converts WRF dry-air mass mixing ratio `QV` [kg H₂O / kg dry air] directly to dry-air molar mixing ratio `ppmV` ($n_{\text{H2O}} / n_{\text{dry air}} \times 10^6$).
3. **Emissions (`desid_module.F` L152–154 & L1296–1311; `src/cmaq_jax/io_cmaq.py:381–433`):** `n_air_mol = (DENSA_J * |dx3| * 1e3 / MWAIR) * dx1 * dx2`, `VDEMIS_DIFF = 1e6 * emis_mol_s / n_air_mol` — divides emitted moles by **dry air moles** (`DENSA_J / MWAIR`, `MWAIR = 28.9628 g mol⁻¹`).
4. **Transport coupling (`couplewrf.F`; `src/cmaq_jax/driver_3d.py:2185`):** Gases couple via `q = DENSA_J * C` = $\rho_d J \cdot C$, conserving dry-air mixing ratio `C`.
5. **Gas $\leftrightarrow$ aerosol mass & dry deposition (`hrinit.F:117–118`, `hrdriver.F:379,449`, `PRECURSOR_DATA.F`, `DEPV_DEFN.F` L244; `src/cmaq_jax/aero.py:84–85,964,999,1180`, `hetchem.py:1044`, `vdiff.py:60,162`):** Every conversion uses `GASCONV = DENS * (1e3 / MWAIR)` [mol dry air m⁻³] (`FORWARD_CONV = 1e-3 * MWAIR / MW`, `REVERSE_CONV = 1e3 / MWAIR * MW`, `DD_CONV = (1e4 / 1e6 / MWAIR) * MW`).
6. **Implication for `obs/vertical.py`:**
   - **Partial columns (`partial_column_mol_m2`):** $c_l = x_l\,[\text{ppmV}] \times 10^{-6}\, m_{l,\text{dry}} / M_{\text{air}}$ with dry $m_l = \text{airdens}_l \Delta z_l$ and dry $M_{\text{air}}$ gives the exact species moles per m² (no adjustment needed; note spec §4.1 uses `0.0289644 kg mol⁻¹` vs CMAQ `MWAIR = 0.0289628 kg mol⁻¹`, a negligible `0.0055%` difference).
   - **Hydrostatic interface pressures (`compute_interface_pressures`):** Total atmospheric pressure is the weight of dry air **plus** water vapor, so passing `h2o_ppmv` multiplies dry `air_mass` by $(1 + q_v)$ solely for the pressure edges (reducing max surface-pressure discrepancy vs `PRSFC` from `1.19%` to `0.52%`, mean `0.04%`).

> *(Minor side note in CMAQ itself: gas-phase kinetics `CFACTOR` and `phot.py` compute air number density from total pressure $P/(k_B T)$ rather than dry pressure, which is an internal ~1% rate-constant approximation in CMAQ, not the mass-balance definition of `CGRID`/`ACONC`.)*

---

## 3. Deviations from `OBS_OPERATOR_SPEC.md` & Rationale

1. **12SE1 GPU forward checks (§6.12–13) prepared for Colab run; real-file verification & §6.11 completed locally on Mac:**
   Real AQS, TROPOMI NO2 & HCHO, VIIRS Deep Blue AOD, and TROPESS CrIS NH3 files were downloaded to `~/cmaq_obs/`, verified against the product schemas, preprocessed against `bundle_12se1_48h_v3` (§6.11) into `~/cmaq_obs/obs_12se1_v3_all`, copied to Google Drive (`cmaq_jax/obs_12se1_v3_all`, 997 MB), and evaluated against `outputs_v4cmp/surface_v3bundle.npz` on CPU. The Colab L4 notebook [`notebooks/cmaq_jax_l4_obs_check_colab.ipynb`](../../notebooks/cmaq_jax_l4_obs_check_colab.ipynb) is configured for `obs_12se1_v3_all` with `return_aod_550: true` to run §6.12–13 (2-h bitwise check + 48-h forward with `obs_summary.json` and `obs_equiv/`).
2. **Moist hydrostatic pressure integration (`vertical.py`):**
   On `bundle_12se1_48h_v3`, MCIP `airdens` (`DENS`) was confirmed to be dry-air density (within `0.02%` of $\rho_d$ and `2.9e-6` of `rhoj * |dx3| * msfx2`). Integrating dry `airdens` alone underpredicted total moist surface pressure `PRSFC` by `0.5–1.2%` due to summer humidity. `compute_interface_pressures` now includes water vapor (`h2o_ppmv` from `hour_XXXX.npz["h2o"]`) in the hydrostatic weight so `p_edge[0]` matches `PRSFC` within `~0.5%` (mean `0.04%`), while keeping dry `air_mass` exact for dry-air `aconc` partial columns.
3. **Default `surface_handling="stretch"` in `build_pressure_overlap_matrix` (§4.2):**
   Spec allows stretching or clipping when retrieval surface pressure differs from model surface pressure and asks to document the choice. We default to `stretch` (linear $\sigma$-rescaling of model interfaces between `vgtop` and $p_{s,\text{ret}}$) so near-surface NO2 in mountain/valley cells is not silently truncated when $p_{s,\text{mod}} > p_{s,\text{ret}}$, while keeping retrieval layers above `vgtop` strictly zero. `surface_handling: clip` is available as a YAML option and both modes are unit-tested.
4. **Jacobian-weighted bilinear quad sub-sampling (§3.3):**
   The `n x n` footprint lattice weights each sub-point by the exact bilinear quadrilateral Jacobian $|\det J(u, v)|$ (reducing to uniform `1/n^2` on rectangles/parallelograms while staying area-accurate on trapezoidal swath-edge pixels) and sorts the 4 corners counter-clockwise around their projected centroid to guard against corner permutation.
5. **Gravity constant `GRAV = 9.80622 m s^-2` (§4.1):**
   Uses CMAQ's `CONST%GRAV` matching all other modules in `cmaq_jax` (`0.004%` from `9.80665`), while dry-air molar mass uses `M_AIR_KG_MOL = 0.0289644 kg mol^-1` exactly as specified in §4.1.
6. **Product directory naming & `obs_equiv` subfolder (§4.3, §5.2):**
   `surface_aqs` expands into per-species products (`surface_aqs_O3`, `surface_aqs_NO2`, `surface_aqs_CO`, `surface_aqs_SO2`, `surface_aqs_PM25`) under `obs_bundle/<product>/hour_XXXX.npz`. Forward diagnostics are written to `<output_dir>/obs_equiv/<product>/obs_equiv_hour_XXXX.npz` (preventing filename collisions across products) and `<output_dir>/obs_summary.json`.
7. **Minimum padded dimensions (`>= 1`) & `sigma` pad value `1.0` (§4.3):**
   Hours/products with zero observations still pad to `n_obs_max >= 1`, `n_nnz_max >= 1` with `mask=False`, `w=0`, `flat_idx=0`, `row=0`, `sigma=1.0`, plus double-`jnp.where` guards in `obs_batch_cost`, ensuring zero NaNs in forward and reverse passes.
8. **Super-observation error & configurable satellite `abs_floor` (§5.3):**
   Computes $\sigma = \max\bigl(\sigma_{\text{floor}},\; \sqrt{(\sum_{p=1}^n \sigma_{\text{prec},p}^2) / n^2 + (r_{\text{repr}}\,\bar{y})^2}\bigr)$ for super-observations (and $\max(\sigma_{\text{floor}}, \sqrt{\sigma_{\text{prec}}^2 + (r_{\text{repr}} y)^2})$ per pixel), preventing clean pixels / large-$n$ superobs from collapsing $\sigma \to 0$ and overweighting $J_{\text{obs}}$. Configurable via `error.abs_floor` with defaults: `0.03` for `aod`, `2e-5 mol m^-2` for `tropomi_hcho` / `tempo_hcho`, and `3e-6 mol m^-2` for `tropomi_no2` / `tempo_no2`.
9. **Per-product `evaluate_only` flag:**
   Any product can set `evaluate_only: true` (default `true` for `cris_nh3`, `false` for all others). `evaluate_only` products are still evaluated in forward diagnostics (`obs_equiv/` and `obs_summary.json` with `evaluate_only: true` and `cost: 0.0`), while `obs_batch_cost` and `obs_hour_loss` exclude them from $J_{\text{obs}}$ and adjoint gradients.
10. **Layer-0 slice for surface `pm25` point operators (§4.4):**
   `extract_model_field` slices layer `0` of `aero_aconc` before calling `compute_pm25` when `operator_kind == "point"`, producing identical values while avoiding 35× redundant aerosol computations.
11. **Phase 2 implementation notes (`P3`–`P6`):**
   - **TROPOMI HCHO (`tm5_midpoint_to_edges`):** Real S5P RPRO HCHO v02.04.01 stores `tm5_constant_a`/`b` as `(1, 34)` layer midpoints rather than `(34, 2)` edges; added additive `tm5_midpoint_to_edges` in `vertical.py` to recover the exact TM5 edges.
   - **VIIRS Deep Blue AOD (`swath_centers_to_corners` & `observations.return_aod_550`):** VIIRS `AERDB` granules do not store pixel corner arrays, so 4-corner quadrilaterals are synthesized from the 6 km `(Latitude, Longitude)` swath lattice. Added optional `observations.return_aod_550` (and automatic detection via `ObsBundleLoader.requires_aod_550`) plus optional `return_aod_550: bool | None = None` in `run_3d_hour` so `aod_550` is returned even when `phot_aero_optics: false` without altering `aconc` or photolysis.
   - **NASA TROPESS CrIS NH3 V1 (scalar RVMR, `daytime_only`, `evaluate_only`, & `S_obs` audit):** Reduced the 15-level `ln(VMR)` profile to a scalar natural-log RVMR weighted by normalized positive AK row sums, propagating the full `(15, 15)` `observation_error` covariance via $\sigma = \max(\sigma_{\text{floor}}, \sqrt{\mathbf{w}^T S_{\text{obs}} \mathbf{w} + r_{\text{repr}}^2})$ in `ln(VMR)` (default $\sigma_{\text{floor}} = 0$, additive $r_{\text{repr}} = 0.1$). Filtered by `daytime_only: true` (default, SZA $< 90^\circ$ — matches TROPESS `geophysical/day_night_flag == 1` on `1,127 / 1,127` ROI soundings across all 6 files), `signal_dof >= qa_min` (default `0.1`), and an optional `quality == 1` flag check whenever a quality dataset is present (TROPESS Standard Product V1 files omit it because they are pre-filtered to `quality == 1`). Defaults to `evaluate_only: true` because real TROPESS V1 `observation_error` matrices are non-PSD (negative diagonals on `61.5%` and negative eigenvalues on `86.3%` of accepted 12SE1 daytime soundings; negative diagonals down to `-3.51e-2` globally) and carry very large variances ($\sigma = 0.62$–$27.34$, median `4.08`, p90 `15.31` on 12SE1 daytime soundings).
   - **TEMPO NO2/HCHO (`tempo.py`):** Verified against synthetic NetCDF-4 files only (TEMPO starts in 2023).

---

## 4. Real-Data 12SE1 Numbers (§6.11 & Offline Surface Evaluation)

### 4.1 Preprocessing Against `bundle_12se1_48h_v3` (§6.11, Mac CPU, `85.2 s`)

- **Model bundle:** `bundle_12se1_48h_v3` (`GDNAM=SE60BENCH`, `(35, 80, 100)`, `sdate=2022182`, `49` hourly frames: hours `0..47` cover `2022-07-01 00Z`–`2022-07-02 23Z`, hour `48` is `2022-07-03 00Z`).
- **Combined obs bundle written & synced:** `~/cmaq_obs/obs_12se1_v3_all` -> Google Drive `cmaq_jax/obs_12se1_v3_all` (`997 MB`, `MANIFEST.txt` + `resolved_config.json`, `BUNDLE_MANIFEST.txt` SHA-256 recorded). *(Phase-1-only bundle `obs_12se1_v3` remains on disk/Drive.)*
- **12SE1 real-bundle geometry & vertical cross-checks:**
  - `grid.npz` float32 `lat`/`lon` LCC round-trip error: `max = 2.72 m`, `mean = 1.04 m` (spec target `< 50 m`).
  - `airdens * dz` vs `rhoj * |diff(x3face)| * msfx2`: `max_layer_rel_diff = 2.90e-6` (`0.00029%`, spec target `< 1%`).
  - Moist hydrostatic `p_edge[0]` vs `PRSFC`: `max_sfc_rel_diff = 0.00516` (`0.52%`, mean `0.04%`).
- **AQS POC averaging & `-abs_floor` filter (national 49 h slice before domain crop):**
  `164,792` input records -> `1,116` dropped (`< -abs_floor`), `20,593` collocated POC rows collapsed into `143,083` site-hours.

| Product | Units | Total (49 h) | Total (48 h, `h=0..47`) | Per-Hour Range (`h=0..47`) | `n_obs_max` | `n_nnz_max` | Notes |
|---|---|---:|---:|---|---:|---:|---|
| `surface_aqs_O3` | `ppbV` | 6,941 | 6,797 | `115–145` | 145 | 145 | nearest, `boundary_cells=3` |
| `surface_aqs_NO2` | `ppbV` | 1,161 | 1,137 | `21–25` | 25 | 25 | nearest, `boundary_cells=3` |
| `surface_aqs_CO` | `ppbV` | 714 | 699 | `13–15` | 15 | 15 | AQS ppm -> ppbV |
| `surface_aqs_SO2` | `ppbV` | 1,962 | 1,922 | `37–42` | 42 | 42 | nearest, `boundary_cells=3` |
| `surface_aqs_PM25` | `µg m⁻³` | 3,731 | 3,657 | `68–78` | 78 | 78 | `88101` FRM/FEM only |
| `tropomi_no2` | `mol m⁻²` | 7,342 | 7,342 | `h17=232, h18=3174, h42=3936` (0 elsewhere) | 3,936 | 575,047 | `qa_rej=58.6%` (`92,076 / 157,242`), `precision_kernel`, `abs_floor=3e-6` (`2/7,342` floored) |
| `tropomi_hcho` **(P3)** | `mol m⁻²` | 8,152 | 8,152 | `h17=295, h18=3509, h42=4348` (0 elsewhere) | 4,348 | 700,033 | `qa_rej=48.0%` (`75,413 / 157,242`), `qa_min=0.5`, `(1-A)c_a` offset, `abs_floor=2e-5` (`189/8,152` = `2.3%` floored) |
| `aod` **(P5, VIIRS DB)** | `1` | 1,570 | 1,570 | `h17=167, h18=378, h19=135, h40=1, h41=275, h42=211, h43=403` | 403 | 1,338 | `qa_rej=93.8%` vs all ROI (`234,171 / 249,733`; `77.3%` vs `QA>=1`), 13 NOAA-20+SNPP granules, `abs_floor=0.03` (`364/1,570` = `23.2%` floored) |
| `cris_nh3` **(P4, TROPESS)** | `ln(VMR)` | 226 | 226 | `h17=6, h18=94, h19=1, h41=21, h42=76, h43=28` (daytime only) | 94 | 2,524 | `evaluate_only=true`, `daytime_only=true` (SZA `< 90°`), `qa_rej=65.9%` (`366 / 1,074` ROI across 6 granules: `670` day / `404` night; `226` day vs `43` night in 49-h window), `signal_dof>=0.1`, `nr_aconc[0]` (`NH3`), $\sigma \in [0.62, 27.34]$ (med `4.08`) |

### 4.2 Offline Surface Model Equivalents from `outputs_v4cmp/surface_v3bundle.npz` (Hours `0..47`, CPU)

Evaluated using `ObsBundleLoader` + `apply_point` + `ObsEvalAccumulator` against `~/cmaq_obs/obs_12se1_v3` (both CMAQ-JAX `gas_*`/`aelmo_PM25_TOT` and EPA CMAQ v6.0 `ref_*` in the same file):

| Product | `n` | Mean Obs | Mean JAX | MB (JAX) | NMB (JAX) | NME (JAX) | `R` (JAX) | RMSE (JAX) | Mean EPA Ref | MB (Ref) | `R` (Ref) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`surface_aqs_O3`** [ppbV] | 6,797 | 25.39 | 32.54 | +7.15 | +28.2% | 36.1% | 0.770 | 11.54 | 32.21 | +6.82 | 0.767 |
| — Day (`elev > 0°`) | 4,164 | 30.58 | 37.83 | +7.25 | +23.7% | 28.3% | 0.780 | 10.85 | — | — | — |
| — Night (`elev ≤ 0°`) | 2,633 | 17.18 | 24.18 | +7.00 | +40.7% | 58.2% | 0.527 | 12.56 | — | — | — |
| **`surface_aqs_NO2`** [ppbV] | 1,137 | 5.28 | 2.88 | −2.39 | −45.4% | 61.3% | 0.482 | 5.05 | 2.93 | −2.35 | 0.482 |
| — Day | 684 | 4.44 | 2.10 | −2.34 | −52.7% | 64.7% | 0.432 | 4.69 | — | — | — |
| — Night | 453 | 6.53 | 4.06 | −2.48 | −37.9% | 57.8% | 0.465 | 5.55 | — | — | — |
| **`surface_aqs_PM25`** [µg m⁻³] | 3,657 | 6.04 | 4.37 | −1.67 | −27.6% | 45.9% | 0.249 | 3.63 | 4.43 | −1.61 | 0.248 |
| — Day | 2,193 | 6.14 | 4.34 | −1.80 | −29.3% | 44.8% | 0.280 | 3.67 | — | — | — |
| — Night | 1,464 | 5.89 | 4.42 | −1.47 | −25.0% | 47.7% | 0.219 | 3.57 | — | — | — |
| `surface_aqs_CO` [ppbV] | 699 | 247.34 | 121.44 | −125.90 | −50.9% | 58.4% | 0.348 | 225.52 | 122.29 | −125.05 | 0.349 |
| `surface_aqs_SO2` [ppbV] | 1,922 | 0.79 | 0.29 | −0.49 | −62.5% | 92.5% | 0.216 | 1.91 | 0.29 | −0.49 | 0.214 |

Diurnal O3 alignment check: both AQS obs and CMAQ-JAX reach their morning minimum at `10Z` (`9.63`/`11.15` obs vs `18.75`/`20.41` model) and afternoon peak at `19Z` (`38.21`/`38.20` obs vs `43.19`/`44.18` model), confirming zero hour-offset error.

*Pending (Colab GPU next):* §6.12 forward EBI run with `observations:` enabled (TROPOMI NO2 column equivalents + maps + full `obs_summary.json`) and §6.13 bitwise `aconc` identity check.

---

## 5. Open Questions for the Owner

1. **Colab 48-h forward check bundle (`obs_12se1_v3_all`):** Combined Phase 1+2 bundle is synced to Drive `cmaq_jax/obs_12se1_v3_all` and wired into `notebooks/cmaq_jax_l4_obs_check_colab.ipynb` with `return_aod_550: true` (ready to run after pushing `feat/obs-operator`).
2. **AQS PM2.5 parameter codes:** Default uses regulatory FRM/FEM hourly `88101` only (`include_non_frm_pm25: false`). Should non-FRM continuous hourly monitors (`88502`) stay opt-in?
3. **TROPOMI NO2 / HCHO surface-pressure handling:** Is `surface_handling: stretch` (default) preferred over `clip` for future assimilation runs?
4. **CrIS NH3 assimilation readiness (`evaluate_only` & `observation_error`):** `cris_nh3` now defaults to `evaluate_only: true` (and `daytime_only: true`, `226` soundings on 12SE1) because TROPESS V1 `observation_error` has non-PSD entries (`61.5%` negative diagonals, `86.3%` negative eigenvalues on accepted 12SE1 soundings) and very large variances ($\sigma \in [0.62, 27.34]$, median `4.08`, p90 `15.31`, even for `signal_dof >= 0.5`). Before setting `evaluate_only: false` for NH3 emission inversions, we should choose a vetted error cap/model or alternate CrIS NH3 error treatment.
5. **TEMPO L2 real-file verification:** When you pick a 2023+ TEMPO case, we should open one real `TEMPO_NO2_L2` and `TEMPO_HCHO_L2` granule to verify `Eta_A`/`Eta_B`, `main_data_quality_flag`, and `tropopause_pressure` per Ground Rule 9.
