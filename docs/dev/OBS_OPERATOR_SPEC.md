# Observation operators for cmaq-jax (surface monitors and satellites): implementation spec

**For:** the implementing agent (Antigravity). **Reviewer:** Claude. **Owner:** Jiachen Liu.
**Purpose:** map cmaq-jax model fields to what ground monitors and satellite retrievals measure, so that (a) forward runs can be evaluated against observations in observation space, and (b) a differentiable observation cost can drive the existing adjoint (and later 4D-Var data assimilation). This spec covers the operators, the observation preprocessing, the cost and its gradient. The inversion loop itself is out of scope (§10).

---

## 0. Ground rules

1. Work on branch `feat/obs-operator` (already created from `main`; this spec is its first commit). Commit in small steps. Do not push or merge; the owner and reviewer will.
2. **Do not change model physics, defaults or existing outputs.** Every existing test must pass unchanged. Observations are off unless a config asks for them.
3. **YAML only.** No new command-line flags. New keys go in a new `observations:` block (§7) and a new `objective: obs` value. The new preprocessing script takes one argument, the YAML path, like the existing workflow scripts.
4. **No new required dependencies.** `jax`, `numpy`, `equinox`, `pyyaml` only at run time. Readers may use `netCDF4` (already in `dev`). No `pyproj`, `shapely`, `xarray` or `pandas`: implement the Lambert projection and footprint overlap in NumPy (§3).
5. **Static shapes on the GPU.** Each hour's observations are padded to fixed sizes over the whole run so the hour kernel compiles once (§4.3). No Python loops over observations inside JIT code.
6. Observation data are constants: they carry no gradient. The operator must be differentiable with respect to model fields only.
7. **Credentials:** downloads that need NASA Earthdata use the owner's `~/.netrc`. Never print, log, copy or commit credentials, tokens or `.netrc` contents. Downloaded data stay outside the repo (e.g. `~/cmaq_obs/`), never committed.
8. Run heavy work (downloads, 12SE1 preprocessing, GPU runs) only where the owner tells you to. Unit tests use small synthetic grids.
9. Before using any product variable, open a real file and confirm the name, shape, units and layer ordering against the product's user manual. Where this spec names a variable, treat the name as a starting point to verify, not as fact. Quote the manual's model-comparison equation in the operator's docstring.

## 1. What cmaq-jax already gives you

- **Grid** (`bundle/grid.npz`): Lambert conformal parameters `gdtyp=2`, `p_alp`, `p_bet`, `p_gam`, `xcent`, `ycent`, `xorig`, `yorig`, `xcell`, `ycell`; cell-centre `lat`, `lon` `(ny, nx)`; `x3face` `(nz+1,)`; `vgtop` (model top, 5000 Pa for 12SE1); `sdate`, `stime`, `hour_jdate`, `hour_jtime`; `species_names`, `nr_names`, `aero_species_names`.
- **Hourly met** (`bundle/hourly/hour_XXXX.npz`, loaded as `Met3D` by `HourlyBundleLoader.load_hour`): `pres` `(nz, ny, nx)` [atm], `temp` [K], `zf` layer-top heights above ground [m], `zh` midpoints [m], `airdens` [kg m⁻³] (optional), `rhoj` [kg m⁻²]. Surface pressure is in the BEIS/STAGE 2D payloads (`prsfc`); check which hourly key holds it.
- **Hourly model output** (`HourlyStepOutput` in `driver_3d.py`): `aconc` `(nz, ny, nx, n_spc)` [ppmV], the CMAQ trapezoid hourly average; `nr_aconc`; `aero_aconc` (`AeroState`, use `compute_pm25` for PM2.5); `state_end` (instantaneous end-of-hour state); `aod_550` `(ny, nx)` when requested (`return_aod_550`).
- **Sensitivity hook:** `run_hourly_adjoint(..., hour_loss_fn=(out_h, aux_h) -> scalar, hour_loss_aux=sequence or h -> aux_h)`; `run_hourly_hvp` has the same pattern. `scripts/run_12se1_gpu.py::_compute_objective` is the current receptor objective. The observation cost plugs in as a new `hour_loss_fn` with each hour's `ObsBatch` as `aux_h`.
- **Small-grid test fixture:** `_make_small_3d_problem` in `tests/test_streaming_and_memory.py` (loaded with importlib in `tests/test_per_step_emis_depv_ad.py`); reuse it for gradient tests.

## 2. Products, in order of priority

| # | Product | Model quantity | Operator type | Test period |
|---|---|---|---|---|
| P1 | Surface hourly O3, NO2, CO, SO2, PM2.5 (EPA AQS hourly files; AirNow optional) | layer-1 `aconc` [ppb], PM2.5 from `aero_aconc` via `compute_pm25` [µg m⁻³] | point sampling | 12SE1, 2022-07-01/02 |
| P2 | TROPOMI NO2 tropospheric column (S5P L2) | `aconc` NO2 → partial columns | linear, averaging kernel on TM5 hybrid layers | 12SE1 |
| P3 | TROPOMI HCHO tropospheric column | `aconc` FORM | linear AK, with a-priori term if the manual's equation has one | 12SE1 |
| P4 | CrIS NH3 (CFPR profile retrieval) | `aconc` NH3 (+ NR if NH3 is split) | log-space optimal-estimation AK on retrieval levels (nonlinear) | 12SE1 if the product covers July 2022; check first |
| P5 | Satellite AOD (MODIS or VIIRS, 550 nm) | `aod_550` | 2D sampling | 12SE1 |
| P6 | TEMPO NO2 / HCHO (L2, hourly) | as P2/P3, with scattering weights | linear | **Not available for July 2022** (TEMPO data start in 2023): synthetic tests only, plus a later case the owner picks |

Do P1 and P2 first, with the cost and gradient (§5–§6), then hand back (§11). P3–P6 come after review.

## 3. Horizontal mapping (`obs/grid_map.py`)

1. **Lambert conformal forward/inverse projection** in NumPy for `gdtyp=2`, on a sphere of radius 6,370,000 m (the CMAQ/WRF default), with `p_alp`, `p_bet` the true latitudes, `p_gam` the central meridian and (`xcent`, `ycent`) the projection origin. Cell (i, j) spans `xorig + i*xcell .. +xcell` and likewise in y.
   - **Required test:** project the grid's cell-centre `lat`/`lon` and recover the cell centres to within 50 m (the `lat`/`lon` in `grid.npz` are float32).
2. **Point observations** (monitors): nearest cell by default; optional bilinear weights over the four surrounding centres (`horizontal: nearest | bilinear`). Drop sites outside the domain, and optionally within `boundary_cells` (default 3) of the edge, where lateral boundary conditions dominate.
3. **Footprint observations** (satellite pixels): from the four corner lat/lon of each pixel, estimate the fraction of the pixel over each grid cell by sub-sampling the footprint polygon with an `n×n` point lattice (default `n=5`) in projected coordinates. A pixel's operator row is then the fraction-weighted sum of the cell operators. Option `footprint: center` assigns the whole pixel to the cell containing its centre (faster; use for debugging).
4. **Super-observations** (`superobs: true`, default for satellites): average all accepted pixels whose centre falls in the same grid cell and hour. Because the operator is linear (or linear before the log for CrIS), average the operator rows with the same weights as the observations. Superob error is set in §5.3.

## 4. Vertical mapping and the operator representation

### 4.1 Model air columns (`obs/vertical.py`)

- Layer air mass per area `m_l = airdens_l * (zf_l - zf_{l-1})` [kg m⁻²] (with `zf_0 = 0`). Cross-check against `rhoj` with `x3face` and the map factor; they must agree within 1% on the 12SE1 bundle. If `airdens` is absent, use the `rhoj` route.
- Layer interface pressures: integrate hydrostatically down from `vgtop` using `m_l * g`, so the bottom interface gives a surface pressure. Check it against the hourly surface pressure (within 0.5%) and against `pres` midpoints.
- Model partial column of species s in layer l [mol m⁻²]: `c_l = x_l[ppmV] * 1e-6 * m_l / M_air` with `M_air = 0.0289644 kg mol⁻¹`.

### 4.2 Retrieval-grid mapping

- TROPOMI (and TEMPO) layers are hybrid pressure layers, `p = a + b * p_surf`, using the product's own surface pressure. Build a mass-conserving overlap matrix `P` (retrieval layers × model layers) from pressure overlap of model and retrieval layers. Retrieval-layer partial columns are then `P @ c`. Handle a retrieval surface pressure that differs from the model's by stretching or clipping the lowest layers, and document the choice. Retrieval layers above the model top (`vgtop`) get zero from the model; the tropospheric products never need them.
- CrIS: map model mixing ratios to the retrieval pressure levels by linear interpolation in ln(p) (a linear operator `L`), then apply the log-space kernel (§4.4).

### 4.3 Operator representation (`obs/batch.py`)

Everything that depends only on observations and met is computed on the CPU at preprocessing time and stored. The GPU only gathers and sums.

- `ObsBatch` (an `equinox.Module` or registered dataclass, one per product per hour):
  - `y` `(n_obs_max,)`: observed values in the operator's output units;
  - `sigma` `(n_obs_max,)`: observation error standard deviation (§5.3);
  - `mask` `(n_obs_max,)` bool: true for real observations, false for padding;
  - sparse operator rows in COO form: `row` `(n_nnz_max,)` int32 (observation index), `flat_idx` `(n_nnz_max,)` int32 (index into the flattened `(nz, ny, nx)` field), `w` `(n_nnz_max,)` float64;
  - `offset` `(n_obs_max,)`: an additive constant, e.g. an a-priori term;
  - for CrIS only: the level structure and `ln x_a` and `A` blocks (§4.4);
  - static (not traced): product name, species index, field source (`aconc`, `nr_aconc`, `pm25`, `aod_550`), operator kind.
- Model equivalent for linear products: `h = segment_sum(w * field.ravel()[flat_idx], row, num_segments=n_obs_max) + offset`. Here `w` already includes unit conversion (ppmV → mol m⁻² via `m_l`), the footprint fractions, `P`, and the averaging kernel. So for TROPOMI NO2, `w` for model cell (k, j, i) is `Σ_r AK_trop[r] * P[r, k] * frac_cell * m_k * 1e-6 / M_air`.
- **Padding:** choose `n_obs_max` and `n_nnz_max` per product as the maximum over all hours in the run, padding with `mask = False`, `w = 0`, `flat_idx = 0`, `row = 0`. Hours without observations get an all-padding batch. The cost must be exactly unchanged by padding (test it).
- **Storage:** `obs_bundle/<product>/hour_XXXX.npz`, plus `obs_bundle/MANIFEST.txt` and `obs_bundle/resolved_config.json` recording the products, QA filters, counts per hour, the model bundle path and its `BUNDLE_MANIFEST.txt` hash. The run refuses an obs bundle built for a different model bundle (grid name, `sdate`, `n_hours` mismatch).

### 4.4 Product formulas (verify each against its user manual; ground rule 9)

- **TROPOMI NO2:** the product gives the total-column kernel `A` on TM5 layers, the total and tropospheric air-mass factors, and the tropopause layer index. Tropospheric kernel: `A_trop[r] = A[r] * AMF_total / AMF_trop` for layers at or below the tropopause, 0 above. Model equivalent: `Σ_r A_trop[r] * (P @ c)[r]` [mol m⁻²]. Variables to verify: `nitrogendioxide_tropospheric_column` (and its precision), `averaging_kernel`, `air_mass_factor_troposphere`, `air_mass_factor_total`, `tm5_tropopause_layer_index` (check whether it's 0- or 1-based), `tm5_constant_a`, `tm5_constant_b`, `surface_pressure`, `qa_value`, the corner coordinates, and the per-scanline time. QA filter: `qa_value >= 0.75` (configurable).
- **TROPOMI HCHO:** use the manual's model-comparison equation. If it includes an a-priori term such as `(I − A) x_a`, put it in `offset`; otherwise as for NO2 with the HCHO kernel. QA filter per the manual (configurable).
- **CrIS NH3 (log-space optimal estimation):** `ln x̂ = ln x_a + A (ln(L x_model) − ln x_a)` on the retrieval levels, then the column or level value the comparison uses. This is nonlinear: implement it in `operators.py` as gather → `L` → `log` (with a floor, e.g. 1e-6 ppbV, so the log stays finite and differentiable) → affine. Compare in the space the product recommends; if that's log space, define `y` and `sigma` there.
- **TEMPO NO2/HCHO:** column = `Σ_r SW[r] * (P @ c)[r] / AMF_trop` (scattering weights × model partial columns ÷ tropospheric AMF), or the manual's equivalent. Implement with synthetic files only (§6).
- **Surface:** O3/NO2/CO/SO2 model equivalent `= 1e3 * aconc[0, j, i, s]` [ppbV] (CO stays in ppbV even though AQS reports ppm: convert the observation). PM2.5: `compute_pm25(aero_table, aero_aconc)[0, j, i]` [µg m⁻³]. Leave surface NO2 monitor interference (NOz) as-is, with a note.
- **AOD:** `aod_550[j, i]` sampled like a footprint product.

### 4.5 Time matching

- **Surface:** AQS hourly values are hour-beginning averages in local standard time. Convert to UTC with the file's GMT offset. Model hour h (UTC, from `hour_jdate`/`hour_jtime`) holds `aconc` averaged over [h, h+1). Match an observation stamped HH:00 LST to the model hour covering [HH, HH+1) in UTC. Test this mapping explicitly.
- **Satellites:** each pixel's UTC time → model hour index `floor((t − t0) / 3600 s)`. Version 1 compares against that hour's `aconc` (hourly average). Record in the manifest that this is the hourly mean, not the instantaneous state at overpass. An instantaneous option, interpolating between the states at the start and end of the hour, is a later extension (§10).

## 5. Cost function and diagnostics (`obs/cost.py`)

### 5.1 Observation cost

`J_obs = Σ_hours Σ_products 0.5 * Σ_i mask_i * ((h_i − y_i) / sigma_i)^2`, with optional per-product weights (default 1). Provide `obs_hour_loss(out_h, aux_h)` with `aux_h` a tuple of that hour's `ObsBatch` objects, so it can be passed straight to `run_hourly_adjoint` / `run_hourly_hvp` as `hour_loss_fn`.

### 5.2 Diagnostics (forward mode)

Per product and hour, write `obs_equiv_hour_XXXX.npz` (y, h, sigma, observation lat/lon/time, cell indices) to the run output folder. At the end, write `obs_summary.json` with n, mean obs, mean model, NMB, NME, R, RMSE per product, plus day/night splits for surface products. These are for evaluation and need no gradient.

### 5.3 Observation errors (configurable, simple defaults)

- **Satellite:** `sigma² = precision² + (rel_repr * y)²`, with the product's precision variable and `rel_repr` default 0.1. A superob of n pixels uses `precision²/n + (rel_repr * y)²`: the representation part doesn't average down.
- **Surface:** `sigma = max(abs_floor, rel * y)`, default `rel = 0.1`, with `abs_floor` per species (O3 2 ppb, NO2 1 ppb, CO 20 ppb, SO2 0.5 ppb, PM2.5 1 µg m⁻³).
- Diagonal R only. Background term and controls: out of scope (§10). Reuse the existing emission controls (`ctrl_species`, `emis_layer_mode`).

## 6. Validation (required before hand-back)

**Unit tests** (`tests/test_obs_*.py`, CPU, small synthetic grids, fast):

1. Projection round trip on the 12SE1 grid parameters (§3.1).
2. Footprint fractions: a pixel exactly covering one cell gives fraction 1 there; a pixel straddling four cells gives fractions summing to 1 (within the lattice resolution).
3. Air column: a uniform 1 ppmV field gives a total column of `1e-6 × Σ m_l / M_air`. The hydrostatic surface pressure matches the input (§4.1).
4. Overlap matrix `P` conserves mass: summing over retrieval layers gives the model column between the shared pressure bounds.
5. Kernel sanity: with `A = 1` in every tropospheric layer, the TROPOMI operator returns the model tropospheric column. If a product provides an a-priori profile, applying the operator to the a priori returns the a-priori column.
6. Linearity of P1–P3, P5–P6: `H(a·x1 + b·x2) = a·H(x1) + b·H(x2)` to 1e-12.
7. Padding invariance: the same observations padded to two different sizes give an identical cost and gradient.
8. Time matching: an AQS value stamped 14:00 LST at GMT−5 maps to the model hour starting 19:00 UTC.
9. Gradient of `J_obs` with respect to the model field vs central finite differences, including the CrIS log path (rtol 1e-6 for linear, 1e-5 for log).
10. End-to-end adjoint: on the small 3D problem, `run_hourly_adjoint` with `obs_hour_loss` and synthetic observations (one surface site, one footprint pixel, two hours). The gradient with respect to an emission scale control must match central FD within rtol 2e-3 (same pattern as `tests/test_per_step_emis_depv_ad.py`).

**Real-data checks on 12SE1** (only when the owner says where to run; report numbers, don't tune):

11. Preprocess AQS hourly O3, NO2, CO, SO2 and PM2.5 for 2022-07-01/02, and TROPOMI NO2 orbits over the domain for the same days. Report counts per hour and product and the QA rejection fraction.
12. Forward EBI run on the v3 bundle with `observations:` on. Report `obs_summary.json`. Sanity targets, not pass/fail: surface O3 model-minus-obs bias of a few ppb, and TROPOMI NO2 model/obs column ratio of order 1, plus a map of both.
13. Check that observations don't change the model: with `observations:` on, `aconc` must be bitwise identical to a run with it off.

## 7. Configs

New block, in a run config and in the new preprocessing config:

```yaml
observations:
  obs_bundle_dir: ./data/obs_12se1           # written by scripts/preprocess_obs.py, read by the run
  products:
    - type: surface_aqs                      # surface_aqs | tropomi_no2 | tropomi_hcho | cris_nh3 | aod | tempo_no2 | tempo_hcho
      input_dir: ~/cmaq_obs/aqs
      species: [O3, NO2, CO, SO2, PM25]
      horizontal: nearest                    # nearest | bilinear
      boundary_cells: 3
      error: {rel: 0.1}
    - type: tropomi_no2
      input_dir: ~/cmaq_obs/tropomi_no2
      qa_min: 0.75
      footprint: subsample                   # subsample | center
      subsample_n: 5
      superobs: true
      error: {rel_repr: 0.1}
  write_obs_equiv: true                      # forward mode: obs_equiv_hour_*.npz + obs_summary.json
```

For sensitivity runs: `objective: obs` uses `J_obs` from the products in the `observations` block.

- New script `scripts/preprocess_obs.py CONFIG.yaml`: reads the model bundle's `grid.npz` and hourly met, the raw observations, and writes the obs bundle.
- New `configs/obs_12se1.yaml` example, and an `observations:` example (commented out) in `configs/12se1_cmaq_v6.0_benchmark_parity.yaml`.

## 8. Code layout

```
src/cmaq_jax/obs/
  __init__.py
  grid_map.py      # LCC projection, point and footprint weights, superobs
  vertical.py      # air columns, interface pressures, overlap matrices, ln(p) interpolation
  batch.py         # ObsBatch, padding, save/load, manifest checks
  operators.py     # apply_linear, apply_cris_log, apply_point, apply_aod
  cost.py          # obs_hour_loss, diagnostics, summary
  readers/
    aqs.py         # EPA AQS hourly CSV (stdlib csv)
    tropomi.py     # S5P L2 NO2 and HCHO (netCDF4)
    cris.py        # CrIS NH3
    aod.py         # MODIS or VIIRS AOD (pick one; owner decides)
    tempo.py       # TEMPO L2 NO2/HCHO (synthetic tests until a 2023+ case)
scripts/preprocess_obs.py
tests/test_obs_grid_map.py, test_obs_vertical.py, test_obs_operators.py, test_obs_cost_ad.py
```

Wire into `scripts/run_12se1_gpu.py` only through: (a) loading the obs bundle when `observations` is set; (b) computing and writing model equivalents in forward mode; (c) `objective: obs` in sensitivity modes, passing `obs_hour_loss` and the per-hour batches as `hour_loss_fn` / `hour_loss_aux`.

## 9. Docs

- `docs/USER_GUIDE.md`: a short "Observations" section (the YAML block, the preprocessing command, output files).
- `docs/TECHNICAL_DETAILS.md`: one subsection with the operator equations, the hourly-mean versus instantaneous choice, and the error model.
- `docs/dev/OBS_OPERATOR_HANDBACK.md`: the hand-back (§11).

## 10. Out of scope (later phases)

- The data-assimilation loop itself: background term, B matrix, control vector design, optimizer (L-BFGS), iterations.
- Instantaneous-at-overpass sampling inside the hour.
- Monitor NO2 interference corrections, MDA8 and other derived metrics.
- Observation thinning beyond superobs, correlated errors, bias correction.
- Other products (OMI, GOME-2, IASI, Pandora, TOLNet, aircraft).

## 11. Hand-back

Hand back twice: after P1 + P2 + §5 + tests 1–10, and after P3–P6. Each hand-back states:

- the commits and how to run the tests;
- every product variable used, with its name, units and the manual section it came from;
- every place the implementation deviates from this spec, and why;
- the real-data numbers from §6 (when run): counts, QA rejection, `obs_summary.json`;
- open questions for the owner.
