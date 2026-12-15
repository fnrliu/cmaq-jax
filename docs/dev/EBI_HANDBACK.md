# EBI Chemistry Solver (`cb6r5_ae7_aq`): Implementation Hand-Back

**Branch:** `feat/ebi-cb6r5` (branched from `main` at `dc4ef6f`; committed locally, not pushed)  
**Implementing agent:** Antigravity  
**Reviewer:** Claude | **Owner:** Jiachen Liu  
**Spec:** [`docs/dev/EBI_IMPLEMENTATION_SPEC.md`](EBI_IMPLEMENTATION_SPEC.md)

---

## 1. Reference Source & Mechanism Mapping

- **Upstream repository:** `https://github.com/USEPA/CMAQ.git` (branch `main`, CMAQ v6.0)
- **Recorded CMAQ SHA:** `13c473c8e834ca6ee5fcff468e16b015362e83be`
- **Sparse-checked paths (unmodified under `external/CMAQ`, ignored via `.gitignore`):**
  - `CCTM/src/gas/ebi_cb6r5_ae7_aq/` (`hrdata_mod.F`, `hrinit.F`, `hrdriver.F`, `hrsolver.F`, `hrrates.F`, `hrprodloss.F`, `hrg1.F`–`hrg4.F`)
  - `CCTM/src/MECHS/cb6r5_ae7_aq/` (`RXNS_DATA_MODULE.F90`, etc.)
- **Verified mapping invariants (enforced in both `tools/gen_ebi_cb6r5.py` and `tests/test_ebi_cb6r5.py`):**
  - **Reactions:** All `361 / 361` reaction labels in `CB6r5Model.from_mechanism("cb6r5_ae7_aq")` match `RXNS_DATA_MODULE.F90` (`cmaq-jax` 0-based reaction `k` == CMAQ `RKI(k+1)`). Zero mismatches.
  - **Species:** All `155 / 155` EBI species parameters in `hrdata_mod.F` L114–268 exist in `cmaq-jax`'s `cb6r5_ae7_aq` mechanism (`EBI_NAME_TO_JAX_INDEX` maps every species explicitly by name and fails loudly if any name is missing). In `cb6r5_ae7_aq`, `hrdata_mod.F` 1-based order also matches `RXNS_DATA_MODULE.F90` and `cmaq-jax` 0-based order (`idx - 1`), and `NSPECIAL = 0`.
  - **Species partition:** 13 group species (`HRG1`: `NO, NO2, O3, O, O1D`; `HRG2`: `HO2, OH, PNA, HONO`; `HRG3`: `C2O3, PAN`; `HRG4`: `NO3, N2O5`) + `142` `EBISP` species (`hrinit.F` L149–290) form a disjoint partition of all `155` species.
  - **`CONVERT_CONC`:** Verified in `RXNS_DATA_MODULE.F90` that all `130` gas (`GC`) species have `CONVERT_CONC = .FALSE.` and all `25` aerosol (`AE`) species have `CONVERT_CONC = .TRUE.`. In `driver_3d.py`, `inject_aero_into_chem_conc` / `extract_aero_from_chem_conc` already perform the `ug/m3 <-> ppmV` conversion around `chem_3d_step`, so all 155 species entering `chem_step` are in `ppmV`.

---

## 2. Files Added or Changed

### Added
| File | Purpose |
| :--- | :--- |
| `tools/gen_ebi_cb6r5.py` | Mechanical Fortran-to-JAX generator for `hrdata_mod.F`, `hrinit.F`, `hrrates.F`, and `hrprodloss.F` (handles fixed-form `&` continuations, `D` exponents, left-to-right term order, and strict name/label verification). |
| `src/cmaq_jax/solvers/ebi_cb6r5_generated.py` | Auto-generated (CMAQ SHA `13c473c8...`): `EBI_SPECIES_NAMES`, `EBI_NAME_TO_JAX_INDEX`, `EBISP_INDICES`, `RTOL_BY_JAX_INDEX`, `hrrates()` (340 active `RXRAT`s), `hrprodloss()` (142 `PROD`/`LOSS` pairs + `PNEG(PAR)`). |
| `src/cmaq_jax/solvers/ebi_cb6r5.py` | Hand-ported `hrg1.F`–`hrg4.F`, `compute_ebi_step_schedule()` (`hrdriver.F` L295–310), `ebi_integrate()` (3 nested `jax.lax.while_loop`s matching `hrsolver.F` L212–441), and `EBIDiagnostics`. |
| `tools/ebi_harness/stubs.f90` | Minimal Fortran stub modules (`CONST`, `RUNTIME_VARS`, `UTILIO_DEFN`, `RXNS_FUNCTION`, `PA_IRR_MODULE`, `SA_IRR_DEFN`, `DDM3D_CHEM`, `CGRID_SPCS`, `DEGRADE_ROUTINES`) with optional flags disabled. `PA_IRR` provides optional read-only `DTC` summation (`track_time=1`) to measure total integrated time directly from untouched `hrsolver.F`. |
| `tools/ebi_harness/driver.f90` | Standalone Fortran box driver reproducing `hrdriver.F` step setup, calling `HRINIT` and `HRSOLVER` on exported `(YC, RKI)` arrays. |
| `tools/ebi_harness/build.sh` | Compiles untouched CMAQ Fortran sources + stubs + driver with `gfortran -O2 -ffixed-line-length-none` into `tools/ebi_harness/build/ebi_box_driver`. |
| `tests/test_ebi_cb6r5.py` | Comprehensive pytest suite covering mapping, step schedules, 240-cell Fortran parity, optional real-12SE1-bundle parity, §3.4 quirk check, fatal failure handling, EBI vs ROS3 comparison, 3D driver chunk padding, and §5 guards. |
| `docs/dev/EBI_HANDBACK.md` | This hand-back report. |

### Changed
| File | Summary of Changes |
| :--- | :--- |
| `.gitignore` | Added `/external/`. |
| `src/cmaq_jax/solvers/__init__.py` | Exported `EBIDiagnostics`, `compute_ebi_step_schedule`, `ebi_integrate`. |
| `src/cmaq_jax/box.py` | Added static `solver: Literal["ros3", "ebi"] = "ros3"` to `chem_step`, `chem_step_batched`, and `run_box_trajectory`, reusing `calc_rconst`. |
| `src/cmaq_jax/driver_3d.py` | Added `EBIStepDiagnostics` + merge helpers; plumbed `chem_solver: ChemSolver = "ros3"` through `chem_3d_step`, `_chem_and_aero_block`, `step_3d`, `run_3d_trajectory`, and `run_3d_hour`; added `ebi_diag` to `HourlyStepOutput`. `"chem_solver"` is intentionally **not** in `run_hourly_adjoint`'s `ignore_keys`. |
| `scripts/run_12se1_gpu.py` | Added `--chem-solver` (`choices=("ros3", "ebi")`, default `"ros3"`) to YAML schema; rejected `chem_solver == "ebi"` in sensitivity modes (`adjoint`, `hvp`, `ddm`, `hddm`) and non-`cb6r5_ae7_aq` mechanisms; added `"chem_solver"` to `ckpt_meta` and `run_summary.json`; recorded EBI diagnostics (`ebi_*`) while setting ROS3 diagnostic fields to `null` under EBI; extended `fail_on_ros3_unfinished: true` to also abort on EBI convergence failures. |
| `configs/12se1_cmaq_v6.0_benchmark_parity.yaml` | Set `chem_solver: ebi` under `run.advanced` only (`verify:` remains ROS3 without `chem_solver`). |
| `configs/run_12se1.yaml`, `configs/12se1_atlanta_o3_adjoint.yaml`, `configs/12se1_atlanta_o3_hvp.yaml`, `configs/cracmm3_template.yaml` | Added explicit `chem_solver: ros3` with one-line comment under `advanced` / `run.advanced`. |
| `docs/USER_GUIDE.md` | Added `chem_solver` row to the run-options table. |
| `docs/TECHNICAL_DETAILS.md` | Updated the `Gas-phase ODE solver` row in the CMAQ v6.0 differences table (noting `chem_solver: ebi` is forward-parity only and documenting the confirmed §3.4 quirk). |

---

## 3. Line-by-Line Audit Map (Fortran → JAX)

For reviewer verification against `external/CMAQ/CCTM/src/gas/ebi_cb6r5_ae7_aq/`:

- **Step schedule:** `hrdriver.F` L295–310 → `ebi_cb6r5.py::compute_ebi_step_schedule`
- **Entry/exit `1e-30` floors:** `hrdriver.F` L378–382, L452 → `ebi_cb6r5.py::ebi_integrate`
- **Constants & `RTOL`:** `hrdata_mod.F` L36–38, `hrsolver.F` L70–74, `hrinit.F` L296–450 → `ebi_cb6r5.py` L46–55 & `ebi_cb6r5_generated.py::RTOL_BY_JAX_INDEX`
- **Active reaction rates (`HRRATES`):** `hrrates.F` L62–417 → `ebi_cb6r5_generated.py::hrrates`
- **Group 1 (`NO, NO2, O3, O, O1D`):** `hrg1.F` L91–343 → `ebi_cb6r5.py::_hrg1`
- **Group 2 (`HO2, OH, PNA, HONO`; reads `YCP(NO2)` from G1):** `hrg2.F` L81–372 → `ebi_cb6r5.py::_hrg2`
- **Group 3 (`C2O3, PAN`):** `hrg3.F` L69–128 → `ebi_cb6r5.py::_hrg3`
- **Group 4 (`NO3, N2O5`; reads `YCP(O, NO2, O3, OH, NO, HO2)` from G1/G2, `YC(PNA, PAN, ...)`):** `hrg4.F` L71–135 → `ebi_cb6r5.py::_hrg4`
- **Prod/Loss & `PNEG(PAR)`:** `hrprodloss.F` L64–1413 → `ebi_cb6r5_generated.py::hrprodloss`
- **EBI species update, special `PAR` update, convergence & `MAXPRED` check:** `hrsolver.F` L288–330 → `ebi_cb6r5.py::_ebi_single_iteration`
- **`TSTEP_EBI` / `SUBSTEP_EBI` / `ITER_SUBSTEP` loops & step halving:** `hrsolver.F` L212–441 → `ebi_cb6r5.py::ebi_integrate`

---

## 4. Deviations from Fortran (with Reasons)

All deviations are documented in the module header of `src/cmaq_jax/solvers/ebi_cb6r5.py` with Fortran citations:

1. **Fatal convergence failure (`hrsolver.F` L412–425):** Fortran calls `M3EXIT` and terminates the MPI process when step halving reaches `DTC <= DTMIN` (`1.0D-8` min). Under `jax.vmap` across 3D cells we cannot abort mid-batch, so JAX sets `EBIDiagnostics.failed = True`, restores `last_conv_yc` (last converged `YC`, floored at `1e-30`), and exits `TSTEP_EBI` cleanly. `run_12se1_gpu.py` reports `ebi_failed_cells_total` in `run_summary.json` and raises `RuntimeError` when `fail_on_ros3_unfinished: true`.
2. **Double-precision entry/exit floors (`hrdriver.F` L378–382, L452):** CMAQ stores `CGRID` as `REAL(4)`, floors entry against `CONCMIN = 1.0E-30` before promoting to `REAL(8)`, and casts output back to `REAL(4)` after `MAX(YC, DCONMIN)`. Because `cmaq-jax` maintains `conc` in `float64`, `ebi_integrate` applies `float64(1.0e-30)` (`DCONMIN`) on both entry and exit without `float32` truncation.
3. **64-bit `N_INR_STEPS` (`hrsolver.F` L408):** `N_INR_STEPS = 2 ** NBKUPS` is stored in `int64` (with shift exponent clamped to `62` on the dead fatal-failure branch) rather than Fortran default 32-bit `INTEGER`, avoiding signed 32-bit overflow if a test passes a very large `chemstep` requiring >30 halvings. For `dt_sec <= 300 s`, max `NBKUPS` before `DTC <= DTMIN` is 28 (`2^28 < 2^31`), so values are identical to 32-bit Fortran.
4. **Fortran `SIGN(1.0D0, B)` (`hrg1.F` L316, `hrg2.F` L363, `hrg3.F` L124, `hrg4.F` L133):** Translated as `jnp.where(b < 0.0, -1.0, 1.0)` rather than `jnp.sign(b)` because Fortran `SIGN(1.0D0, 0.0D0) = +1.0D0` whereas `jnp.sign(0.0) = 0.0`.

---

## 5. Solver Parity Validation (§6.3)

**Note on local data availability:** `data/bundle_12se1_48h` is not staged in this workspace. To validate thoroughly right now, we constructed a deterministic **240-cell** atmospheric benchmark spanning all **8 strata** (`day / night` × `surface / aloft` × `clear / cloudy`, 30 cells per stratum, realistic July 12SE1 temperatures `218–310 K`, pressures `0.18–1.02 atm`, H2O `63–28,000 ppmV`, urban/rural/biogenic/marine/stratospheric chemistry, clear & cloud-attenuated/above-cloud photolysis, and dry/wet heterogeneous rates). We fed the **exact same `RKI`** from `calc_rconst` to both `cmaq-jax` EBI and the standalone `gfortran` harness (`tools/ebi_harness/build/ebi_box_driver`, `itmstep = 300 s`, 2 EBI steps of `2.5 min`). In addition, `tests/test_ebi_cb6r5.py::test_ebi_fortran_parity_real_12se1_bundle` samples `220` cells from `data/bundle_12se1_48h` (hours 4 and 16, surface and aloft) and runs automatically whenever the real bundle is staged.

### 240-Cell JAX EBI vs. CMAQ v6.0 Fortran EBI (`dt_sec = 300 s`)

- **Overall max relative difference (all 240 × 155 = 37,200 values):** **`5.282e-15`** (target: `< 1e-10`)
- **Exact iteration count matches:** **`240 / 240`** (`max |n_iter_jax - n_iter_fortran| = 0`)
- **Cells with halving / failures / quirk extra minutes:** `0 / 240`
- **All 140 remaining species not listed below:** `max_rel <= 2.39e-15`

| Rank | Species | Max Rel Diff (JAX vs Fortran) |
| :---: | :--- | :---: |
| 1 | `NO` | `5.282e-15` |
| 2 | `INTR` | `3.152e-15` |
| 3 | `SVAVB3` | `3.136e-15` |
| 4 | `O` | `3.066e-15` |
| 5 | `SVAVB4` | `3.064e-15` |
| 6 | `TERPNRO2` | `3.006e-15` |
| 7 | `SVAVB2` | `2.982e-15` |
| 8 | `CRO` | `2.910e-15` |
| 9 | `RO2` | `2.863e-15` |
| 10 | `XO2` | `2.780e-15` |
| 11 | `XO2N` | `2.748e-15` |
| 12 | `EPX2` | `2.628e-15` |
| 13 | `XO2H` | `2.547e-15` |
| 14 | `H2NO3PIJ` | `2.401e-15` |
| 15 | `CAT1` | `2.392e-15` |

All differences are pure IEEE-754 `float64` ULP / FMA rounding (~`5e-15`).

---

## 6. Substep-Restart Quirk Confirmation (§3.4 & §6.4)

**Confirmed in untouched CMAQ v6.0 Fortran (`hrsolver.F` L243 & L404–410).**  
When a later substep (`NINR > 1`) fails to converge, `YC0` has already been updated at `hrsolver.F` L243 (`IF (LEBI_CONV) YC0 = YC`) to the start of that substep. The backup resets `YC = YC0`, halves `DTC`, sets `N_INR_STEPS = 2 ** NBKUPS`, and exits `SUBSTEP_EBI`; the outer `TSTEP_EBI` loop then runs a full `EBI_TMSTEP` (`2**NBKUPS * DTC == EBI_TMSTEP`) starting from `YC0`, integrating `(NINR - 1) * DTC_old` extra minutes beyond `EBI_TMSTEP`.

**Reproducible test case** (`tests/test_ebi_cb6r5.py::test_ebi_second_substep_failure_quirk_matches_fortran`):  
- Initial conditions (`ppmV`): `NO=10`, `NO2=5`, `O3=50`, `OLE=10`, `ISOP=10`, `PAR=2`, `FORM=1`, `SO2=50` (other species `1e-30`).
- Conditions: `T = 305 K`, `P = 1 atm`, `H2O = 20,000 ppmV`, midday `rj`, `het = 0`, `itmstep = 300 s` (`CHEMSTEP = 5.0 min`, 2 EBI steps of `2.5 min`).
- Results (Fortran total time measured via read-only `PA_IRR` accumulator on untouched `hrsolver.F`, verified bit-identical to `CALL_IRR = .FALSE.`):

| Metric | CMAQ v6.0 Fortran | `cmaq-jax` EBI |
| :--- | :---: | :---: |
| Nominal `CHEMSTEP` [min] | `5.00000000` | `5.00000000` |
| Total integrated time [min] | **`6.87500000`** | **`6.87500000`** |
| Extra minutes beyond `CHEMSTEP` [min] | **`1.87500000`** | **`1.87500000`** |
| Max halvings (`NBKUPS`) | `3` | `3` |
| Converged substeps | `18` | `18` |
| Total iterations (`N_EBI_IT`) | **`3383`** | **`3383`** |
| Max relative concentration diff (all 155 species) | — | **`1.051e-13`** (`ISOP`) |

In `cmaq-jax`, `EBIDiagnostics.extra_min` tracks these extra minutes per cell and aggregates `ebi_extra_minutes_total`, `ebi_max_extra_minutes`, and `ebi_cells_with_extra_min` per hour in `run_summary.json`.

---

## 7. EBI vs. ROS3 Comparison in `cmaq-jax` (§6.5)

Both solvers were run on the same 240-cell 8-stratum suite (`dt = 5.0 min`, identical `RKI` from `calc_rconst`, ROS3 default `rtol = 1e-3`, `atol = 1e-7`):

### Equilibrated 240-cell suite (after 15-min ROS3 spin-up, matching chemical quasi-steady-state of a 12SE1 hour; cells with `conc >= 1e-8 ppm`):

| Species | `n` cells | Median Rel Diff | P95 Rel Diff | Max Rel Diff | Max Abs Diff [ppm] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `O3` | 240 | `4.30e-06` | `1.42e-04` | `5.98e-04` | `2.12e-05` |
| `NO2` | 240 | `1.21e-04` | `7.11e-03` | `9.72e-03` | `5.22e-05` |
| `NO` | 151 | `2.02e-03` | `2.05e-01` | `9.92e-01` | `1.56e-06` |
| `OH` | 120 | `2.15e-03` | `1.76e-02` | `2.80e-02` | `2.04e-08` |
| `HO2` | 214 | `2.83e-03` | `1.58e-02` | `4.11e-02` | `3.24e-07` |
| `H2O2` | 240 | `3.47e-06` | `1.49e-04` | `5.07e-04` | `5.35e-07` |
| `HNO3` | 240 | `1.63e-05` | `1.44e-03` | `7.01e-03` | `1.03e-05` |
| `HONO` | 240 | `5.83e-04` | `3.82e-02` | `6.32e-02` | `1.49e-06` |
| `NO3` | 240 | `1.50e-03` | `1.01e-02` | `2.02e-02` | `4.44e-06` |
| `N2O5` | 238 | `2.39e-03` | `1.21e-02` | `2.09e-02` | `1.96e-05` |
| `PAN` | 240 | `2.85e-05` | `2.61e-03` | `2.26e-02` | `3.09e-06` |
| `FORM` | 240 | `3.19e-04` | `5.47e-03` | `8.62e-03` | `7.10e-06` |
| `ALD2` | 240 | `1.45e-05` | `2.12e-04` | `1.30e-03` | `1.27e-06` |
| `PAR` | 240 | `4.61e-05` | `8.97e-04` | `1.92e-03` | `4.18e-06` |
| `ISOP` | 240 | `8.16e-04` | `3.20e-02` | `5.96e-01` | `1.47e-05` |
| `SO2` | 240 | `5.41e-07` | `5.67e-05` | `1.16e-04` | `2.72e-08` |
| `CO` | 240 | `2.07e-07` | `1.24e-05` | `2.15e-05` | `2.15e-06` |

- **Explanation of larger relative diffs on `NO` / `ISOP` / radicals:** EBI is 1st-order Backward Euler with fixed `2.5 min` steps (`RTOL = 5e-4`, `FLOOR = 1e-8`), whereas ROS3 is 3rd-order adaptive (`rtol = 1e-3`, `atol = 1e-7`). When nighttime `NO` (or rapid nighttime `ISOP + NO3` decay) drops rapidly toward `1e-8 ppm` (`1 + k[O3] dt` algebraic decay vs. `exp(-k[O3] dt)`), 1st-order Backward Euler leaves a small `O(dt)` tail (`<= 1.56e-6 ppm` = `0.0016 ppb` for `NO`), producing large relative ratios where ROS3 has already decayed toward `1e-30` (on un-equilibrated raw nighttime cells where nonzero `NO` was injected directly into `O3`, this ratio reaches `1.28e+23` as ROS3 clamps `NO` to `1e-30`). On long-lived species (`O3`, `H2O2`, `HNO3`, `PAR`, `SO2`, `CO`), medians agree to `2e-7`–`2e-5`.

---

## 8. Pytest Results (§6.6 & §6.7)

- **`pytest -v tests/test_ebi_cb6r5.py`:** `14 passed, 1 skipped` (`test_ebi_fortran_parity_real_12se1_bundle` skipped because `data/bundle_12se1_48h` is not staged locally).
- **Full suite (`pytest -q`, 499 collected):**
  - **`374 passed, 124 skipped, 1 failed`** (`8 warnings`, wall time `1:54:28` on CPU).
  - The **only** failure is **pre-existing on `main`** and unrelated to EBI:
    `tests/test_isorropia.py::test_cmaq_iso_compat_volinorg_and_aero_3d_wiring` (`TypeError: aero_3d_step() got an unexpected keyword argument 'cmaq_iso_compat'`), introduced by `main` commit `cfb93a6` (`refactor: remove cmaq_iso_compat; always use CALCM8, keep one switch for the reverse bug`), which removed `cmaq_iso_compat` from `aero_3d_step` while leaving that test calling it. Left untouched per §0.4/§8.

---

## 9. Open Questions / Follow-Up Notes

1. **Real 12SE1 48h GPU parity run:** Once `data/bundle_12se1_48h` is available on a GPU host, run `pytest tests/test_ebi_cb6r5.py::test_ebi_fortran_parity_real_12se1_bundle` to verify real-cell parity and inspect `ebi_extra_minutes_total` / `ebi_cells_with_extra_min` in `run_summary.json` on the 48h `configs/12se1_cmaq_v6.0_benchmark_parity.yaml` run to measure whether the §3.4 substep-restart quirk ever fires in production 12SE1 meteorology.
2. **Pre-existing `test_isorropia.py` failure on `main`:** Worth a small separate cleanup commit on `main` to update `test_cmaq_iso_compat_volinorg_and_aero_3d_wiring` to `isorropia_compat=...` after `cfb93a6`.
3. **Chunk size tuning for EBI:** EBI uses the existing `chem_chunk_size` (auto-tuned for ROS3's Jacobian memory/SM ratio). Because EBI does not form a `155x155` Jacobian or sparse LU factorization, its per-cell memory footprint is much smaller than ROS3 while cells still run in lockstep until the slowest cell in a chunk finishes; if GPU benchmarks show lockstep tail latency on EBI, tuning `chem_chunk_size` for EBI is a natural follow-up (kept unchanged here per §4 and §8).
