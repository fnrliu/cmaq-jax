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
14. *(this commit)* — document CMAQ dry-air `ppmV` convention and Colab L4 check hand-off in `docs/dev/OBS_OPERATOR_HANDBACK.md`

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
   Real AQS and TROPOMI files were downloaded to `~/cmaq_obs/`, verified against the product schemas, preprocessed against `bundle_12se1_48h_v3` (§6.11), copied to Google Drive (`cmaq_jax/obs_12se1_v3`), and evaluated against `outputs_v4cmp/surface_v3bundle.npz` on CPU. The Colab L4 notebook [`notebooks/cmaq_jax_l4_obs_check_colab.ipynb`](../../notebooks/cmaq_jax_l4_obs_check_colab.ipynb) is ready to run §6.12–13 (2-h bitwise check + 48-h forward with `obs_summary.json` and `obs_equiv/`).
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
8. **Super-observation random precision variance (§5.3):**
   Computes $\sigma^2 = (\sum_{p=1}^n \sigma_{\text{prec},p}^2) / n^2 + (r_{\text{repr}}\,\bar{y})^2$, generalizing `precision^2 / n + (rel_repr * y)^2` cleanly when pixels within a cell have differing retrieval precisions.
9. **Layer-0 slice for surface `pm25` point operators (§4.4):**
   `extract_model_field` slices layer `0` of `aero_aconc` before calling `compute_pm25` when `operator_kind == "point"`, producing identical values while avoiding 35× redundant aerosol computations.
10. **Phase 2 items not yet included:**
   Readers for P3 (`tropomi_hcho`), P4 (`cris_nh3`), P5 (`aod`), and P6 (`tempo_no2`/`tempo_hcho`) are deferred to Phase 2 (and raise `NotImplementedError` if selected in `preprocess_obs.py`). The core `apply_cris_log`, `apply_aod`, and `build_logp_interp_matrix` operators are already implemented and AD-tested.

---

## 4. Real-Data 12SE1 Numbers (§6.11 & Offline Surface Evaluation)

### 4.1 Preprocessing Against `bundle_12se1_48h_v3` (§6.11, Mac CPU, `79.9 s`)

- **Model bundle:** `bundle_12se1_48h_v3` (`GDNAM=SE60BENCH`, `(35, 80, 100)`, `sdate=2022182`, `49` hourly frames: hours `0..47` cover `2022-07-01 00Z`–`2022-07-02 23Z`, hour `48` is `2022-07-03 00Z`).
- **Obs bundle written:** `~/cmaq_obs/obs_12se1_v3` (`MANIFEST.txt` + `resolved_config.json`, `BUNDLE_MANIFEST.txt` SHA-256 recorded).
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
| `tropomi_no2` | `mol m⁻²` | 7,342 | 7,342 | `h17=232, h18=3174, h42=3936` (0 elsewhere) | 3,936 | 575,047 | `qa_rej=58.6%` (`92,076 / 157,242`), `precision_kernel` |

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

1. **Where should raw observations be downloaded / stored, and where should 12SE1 checks (§6.11–13) run?** (e.g., local `~/cmaq_obs/` on CPU + remote GPU node or Colab for the 48 h EBI forward check, and whether NASA Earthdata `~/.netrc` is already configured on that machine for S5P L2 NO2 RPRO v2.4+ downloads).
2. **AQS PM2.5 parameter codes:** Default uses regulatory FRM/FEM hourly `88101` only (`include_non_frm_pm25: false`). Should non-FRM continuous hourly monitors (`88502`) also be included by default for 12SE1, or kept opt-in?
3. **TROPOMI NO2 surface-pressure handling:** Is `surface_handling: stretch` (default, aligning model surface to TM5 `surface_pressure` to preserve boundary-layer NO2 over topography) preferred over `clip` for 12SE1 and future assimilation runs?
4. **AQS collocated POCs & negative values:** When a site has multiple POCs in the same hour, Phase 1 keeps each `(State-County-Site-POC)` separately and retains small negative instrument-zero values (with `sigma = max(abs_floor, rel * |y|)`). Should multiple POCs at the same site be averaged or kept separate, and should negative measurements be filtered?
5. **Phase 2 product choices (for planning after review):**
   - For P5 (AOD), do you prefer **MODIS** (e.g. MAIAC MCD19A2 / MOD04) or **VIIRS** (NOAA/NASA AERDB L2)?
   - For P4 (CrIS NH3), confirm whether July 2022 CFPR v1.6.x data are available for 12SE1.
