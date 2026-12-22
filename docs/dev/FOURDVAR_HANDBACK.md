# 4D-Var Emission Inversion — Implementation Hand-back (CPU Validation Tests 1–5)

**Branch:** `feat/4dvar` (worktree `~/cmaq_wt/4dvar`)
**Spec:** `docs/dev/FOURDVAR_SPEC.md`
**Scope completed:** Merged latest `feat/obs-operator`, implemented `src/cmaq_jax/inversion/`, `scripts/run_4dvar.py`, factored shared helpers out of `scripts/run_12se1_gpu.py`, added 12SE1 YAML templates (`configs/4dvar_12se1_twin.yaml`, `configs/4dvar_12se1_tropomi.yaml`), and passed CPU Validation Tests 1–5 plus existing CLI/config/observation-operator regression tests. **12SE1 runs (§7.6–§7.7) were not run**, per instructions.

---

## 1. Commits

| SHA | Summary |
| --- | --- |
| `95ff841` | `Merge branch 'feat/obs-operator' into feat/4dvar` |
| `fe37926` | `inversion: implement controls, Kronecker B^{1/2}, host L-BFGS, and validation tests 1-3` |
| `55fb251` | `inversion: add 4D-Var driver, diagnostics, run_4dvar.py, and 12SE1 configs` |
| `a5eb49b` | `tests(inversion): add CPU twin experiment, resume, no-obs, and config tests (tests 4-5)` |
| `7f28bc8` | `fix(driver_3d): remove unintended on_forward_hour call from run_hourly_hvp` |

### Key files added / modified

- `src/cmaq_jax/inversion/__init__.py` — package exports.
- `src/cmaq_jax/inversion/controls.py` — `SpeciesGroupSpec`, `resolve_species_groups`, `build_time_block_matrix` (`window` | `daily` | `hourly`), `ControlLayout` (`u -> s_hours = T @ exp(u)`, chain-rule pullback `dJ/du = exp(u) * (T^T g_hours)`, optional `u_bounds` clipping), `compute_active_emission_mask`, and shared emission scaling helpers (`scale_met_emissions`, `scale_met_emissions_by_groups`).
- `src/cmaq_jax/inversion/background.py` — `BackgroundTransform`, `build_background_transform`, `sigma_b_from_rel_error`, Kronecker `B^{1/2}` and `(B^{1/2})^T`, `J_b = 0.5 v^T v`, and first-iteration step cap `max_first_step_scale` (`max |Δu| <= 0.5 σ_b`).
- `src/cmaq_jax/inversion/lbfgs.py` — host-side `float64` NumPy L-BFGS (`LBFGSConfig`, `LBFGSState`, `run_lbfgs`) with safeguarded cubic/quadratic Armijo backtracking, convergence checks (§3.2), and exact `.npz` state/memory serialization for restart.
- `src/cmaq_jax/inversion/fourdvar.py` — `InversionConfig`, outer loop `run_4dvar` calling `run_hourly_adjoint` with disk checkpoints (`inversion_dir/ckpt/`), `eval_XXXX.npz`, `iter_XXXX.json` + `iter_XXXX_lbfgs.npz`, resume logic, ROS3 unfinished guardrail, and factored runtime helpers (`strip_disabled_met`, `make_hour_step_core`, `make_met_pair_loader`, `make_group_control_hour_step`).
- `src/cmaq_jax/inversion/diagnostics.py` — `ObsResidualCollector`, `evaluate_forward_obs_diagnostics` (`obs_summary_prior.json`, `obs_summary_posterior.json`), and matplotlib figures (`cost_history.png`, `posterior_scale_<GROUP>.png`, `obs_diff_<PRODUCT>.png`).
- `scripts/run_4dvar.py` — YAML-only CLI driver (`python scripts/run_4dvar.py CONFIG.yaml`).
- `scripts/run_12se1_gpu.py` — delegates `_apply_layer_scale_3d4d`, `_apply_layer_scale_aero`, `_scale_met_emissions`, `_strip_disabled_met`, and `_run_hour_core` to the factored functions without changing behavior or outputs.
- `src/cmaq_jax/driver_3d.py` — added two optional backward-compatible keyword arguments to `run_hourly_adjoint` (`kernel_cache` to compile forward/backward JIT kernels once across L-BFGS evaluations, and `on_forward_hour` to compute per-product `J_obs` on the fly without retaining full hourly outputs in RAM).
- `src/cmaq_jax/config.py` — added `"inversion"` to `KNOWN_SECTIONS`.
- `configs/4dvar_12se1_twin.yaml`, `configs/4dvar_12se1_tropomi.yaml` — 12SE1 YAML templates.
- `tests/test_4dvar_background.py`, `tests/test_4dvar_controls.py`, `tests/test_4dvar_lbfgs.py`, `tests/test_4dvar_twin_small.py` — Validation Tests 1–5.

---

## 2. How to Run the Tests

From `~/cmaq_wt/4dvar` with `PYTHONPATH=$PWD/src` (confirmed `cmaq_jax.__file__ == /Users/el662/cmaq_wt/4dvar/src/cmaq_jax/__init__.py` on CPU `CpuDevice(id=0)`):

```bash
cd ~/cmaq_wt/4dvar

# Confirm import points to this worktree, not the main repo editable install
PYTHONPATH=$PWD/src ~/Documents/GitHub/cmaq-jax/.venv/bin/python -c \
  "import cmaq_jax; print(cmaq_jax.__file__)"

# Validation Tests 1-3 (background B^{1/2}, chain rule vs FD, L-BFGS + resume)
PYTHONPATH=$PWD/src ~/Documents/GitHub/cmaq-jax/.venv/bin/pytest \
  tests/test_4dvar_background.py tests/test_4dvar_controls.py tests/test_4dvar_lbfgs.py -v

# Validation Tests 4-5 (CPU twin experiment noisy + noiseless/weak-B, resume, no-obs, config/EBI)
PYTHONPATH=$PWD/src ~/Documents/GitHub/cmaq-jax/.venv/bin/pytest \
  tests/test_4dvar_twin_small.py -v -s

# Regression checks (config, obs operators, obs adjoint, run_12se1_gpu.py CLI parity)
PYTHONPATH=$PWD/src ~/Documents/GitHub/cmaq-jax/.venv/bin/pytest \
  tests/test_config.py tests/test_obs_grid_map.py tests/test_obs_vertical.py \
  tests/test_obs_operators.py tests/test_obs_cost_ad.py tests/test_12se1_cli.py -v
```

---

## 3. Choice of `B^{1/2}` and Justification

Implemented **separable Kronecker spatial correlation** in `src/cmaq_jax/inversion/background.py`:

$$C = C_y \otimes C_x, \qquad B = D\, C\, D, \qquad B^{1/2} = D\,(C_y^{1/2} \otimes C_x^{1/2})$$

where $D = \operatorname{diag}(\sigma_{\text{cell}})$ (with $\sigma_{\text{cell}} = 0$ on zero-emission cells when `zero_emission_cells: fix`), and $C_y^{1/2} \in \mathbb{R}^{n_y \times n_y}$, $C_x^{1/2} \in \mathbb{R}^{n_x \times n_x}$ are exact symmetric positive-semidefinite square roots computed once via `np.linalg.eigh`.

**Why Kronecker over dense 2D eigendecomposition:**
1. **Exactness & zero truncation error:** On 12SE1 ($n_y = 80, n_x = 100$, $N = 8{,}000$ cells), forming and eigendecomposing an $8000 \times 8000$ dense matrix takes gigabytes of RAM and tens of seconds, and requires choosing a truncation threshold. In Kronecker form, `eigh` is run on tiny $80 \times 80$ and $100 \times 100$ matrices ($<1\text{ ms}$, $<150\text{ KB}$ total) and reproduces $B = B^{1/2}(B^{1/2})^T$ to machine precision ($\sim 10^{-15}$, well below the $10^{-8}$ requirement).
2. **O($n_y n_x (n_y + n_x)$) matrix-vector cost:** Applying $B^{1/2} v$ and $(B^{1/2})^T g_u$ via `np.einsum` takes $<1\text{ ms}$ per evaluation on 12SE1 and scales cleanly to much larger CONUS domains ($N \sim 10^5$) without ever forming a dense $N \times N$ matrix.
3. **Exact isotropy for Gaussian, axis-exact decay for Exponential:** For `gaussian`, $\exp(-\Delta y^2/(2L^2))\exp(-\Delta x^2/(2L^2)) = \exp(-(\Delta x^2+\Delta y^2)/(2L^2))$ is strictly isotropic in Euclidean distance. For `exponential`, $\exp(-|\Delta y|/L)\exp(-|\Delta x|/L) = \exp(-(|\Delta x|+|\Delta y|)/L)$ matches $e^{-1}$ at distance $L$ along grid axes and uses $L_1$ distance diagonally (standard separable Markov random field approximation in atmospheric 4D-Var).

---

## 4. Deviations from `FOURDVAR_SPEC.md` (and Why)

1. **`run_hourly_adjoint` optional hooks (`kernel_cache`, `on_forward_hour`):**
   - Added two optional default-`None` keyword arguments to `run_hourly_adjoint` in `src/cmaq_jax/driver_3d.py`.
   - *Why:* Without `kernel_cache`, `run_hourly_adjoint` creates fresh `jax.jit(_fwd_hour)` / `jax.jit(_bwd_hour)` closures on every call, forcing a full ~18–20 s XLA recompile on every L-BFGS evaluation. With `kernel_cache`, compilation happens once per 4D-Var run (~20 s) and subsequent CPU evaluations drop to ~1.3–1.4 s. Without `on_forward_hour`, computing per-product `J_obs` breakdowns for `eval_XXXX.npz` and `iter_XXXX.json` (§4–§5) would require either `keep_outputs=True` (unbounded RAM on 12SE1) or a redundant forward pass on every evaluation. Existing callers are completely unaffected.
2. **Gas-only ROS3 in CPU Validation Tests 2, 4, and 5 (`enable_aero=False`):**
   - *Why:* On CPU, the small 3D fixture with `enable_aero=True` takes ~110 s to compile and has a ~1.3e-3 AD-vs-FD discrepancy from adaptive step-boundary/ISORROPIA non-smoothness when `volinorg_stop_grad_coarse_rev` is exercised. With `enable_aero=False` and `ROS3Config(rtol=1e-5, atol=1e-10, max_steps=128)`, gas-phase NOx photochemistry + transport + VDIFF + HADV + HDIFF + surface/TROPOMI observation operators compile in ~18–20 s on CPU, achieve `< 1e-4` AD-vs-FD chain-rule parity across all 6 `(time_blocks, spatial)` combinations, and run warm forward+adjoint evaluations in ~1.35 s. Full aerosol physics (`enable_aero=True`) remains wired through `scripts/run_4dvar.py` and verified by `tests/test_12se1_cli.py` and `tests/test_obs_cost_ad.py`.
3. **Optional `scale_bounds` and `normalize_j_obs_report` keys in `InversionConfig`:**
   - Implemented the optional extras from §2.3 (`scale_bounds: [min_s, max_s]` with clipping logged, and `normalize_j_obs_report: true` adding `J_obs_per_obs` to iteration logs without altering optimization weighting). Both default to off (`None` / `False`).

---

## 5. Validation Test Results (CPU)

All 19 new 4D-Var tests and 51 existing regression tests passed on CPU (`CpuDevice(id=0)`):

| Suite | Tests | Result | Notes |
| --- | --- | --- | --- |
| `tests/test_4dvar_background.py` (Test 1) | 5 | **5 passed** | `B^{1/2} B^{1/2}^T == B` to `< 1e-12` (`exponential`, `gaussian`, `none`), zero-emission cell fixing, exact adjoint inner product, `C(L) = e^{-1}` (exp) / `e^{-1/2}` (gaussian), first-step cap |
| `tests/test_4dvar_controls.py` (Test 2) | 7 | **7 passed** | `dJ/dv` vs central FD (`rtol < 1e-4` rel L2 and elementwise) for all 6 combinations of `time_blocks in {window, daily, hourly}` × `spatial in {False, True}` |
| `tests/test_4dvar_lbfgs.py` (Test 3) | 3 | **3 passed** | Quadratic convergence (`gtol_rel`), bit-exact disk resume path match, and all stopping criteria (`gtol_rel`, `ftol_rel`, `line_search_failed`, `max_iter`, first-step cap) |
| `tests/test_4dvar_twin_small.py` (Tests 4–5) | 4 | **4 passed** | Noisy twin + resume + outputs/figures (4a), noiseless weak-B twin `< 5%` recovery (4b), no-observation check (5), 12SE1 YAML config parsing + EBI rejection |
| `tests/test_config.py`, `test_obs_*.py`, `test_12se1_cli.py` | 51 | **51 passed** | Verified zero regressions in config schema, all observation operators/adjoint, and all 5 modes of `scripts/run_12se1_gpu.py` |

### 5.1 Small 3D Twin Experiment Details (Test 4, CPU, `3×4×4` grid, 2 hours, ROS3)

- **Configuration:** 2-hour window, `NOX: [NO, NO2]`, `spatial: true` (16 control cells), `time_blocks: window`, ROS3 (`rtol=1e-5`, `atol=1e-10`, `max_steps=128`).
- **Truth field:** Smooth 2D NOx scale field (~1.5 in west half, ~0.7 in east half, range `[0.72, 1.54]`), prior `s = 1.0` (`RMS(s_prior - s_true) = 0.3159`).
- **Observations:** 2 surface AQS-like NO2 sites + 16 TROPOMI NO2 footprint pixels per hour (36 observations total across 2 hours).

#### Time per forward + adjoint evaluation (CPU)

- **Cold compile + eval 0:** `20.29 s` (Test 4a) / `20.69 s` (Test 4b)
- **Warm forward + adjoint evaluation (evals 1+):** **`1.30–1.49 s`** (mean warm eval: **`1.36 s`** in Test 4a, **`1.36 s`** in Test 4b)
- **Overall mean including cold compile:** `3.73 s` across 8 evals (Test 4a) / `2.20 s` across 23 evals (Test 4b)

#### Test 4a — Noisy observations + Exponential Background (`prior_rel_error=0.5`, `L=24 km`, `seed=2026`)

- **Stop reason:** `gtol_rel` (`||g|| / ||g0|| = 5.30e-3 < 1e-2`) in **7 iterations / 8 evaluations** (total wall `30.59 s`).
- **Scale-factor RMS vs truth:** prior `0.3159` → posterior **`0.1388`** (56% RMS reduction).
- **Disk resume check:** Splitting at iteration 2 and resuming with `resume=True` reproduced `stop_reason`, iteration/eval counts, and `posterior_scale` to `< 1e-12`.

| Iter | `J` | `J_b` | `J_obs` | `||g|| / ||g0||` | Step `α` | Accepted | Cum. Evals | Eval Wall (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 0 | `20.94453` | `0.00000` | `20.94453` | `1.000e+00` | `0` | True | 1 | `20.29` (cold) |
| 1 | `15.96367` | `0.23394` | `15.72973` | `5.855e-01` | `0.075` | True | 2 | `1.36` |
| 2 | `14.21712` | `1.50140` | `12.71570` | `5.650e-01` | `1.0` | True | 3 | `1.40` |
| 3 | `13.35837` | `1.19910` | `12.15928` | `1.194e-01` | `1.0` | True | 4 | `1.35` |
| 4 | `13.23221` | `1.37170` | `11.86047` | `9.954e-02` | `1.0` | True | 5 | `1.30` |
| 5 | `12.98430` | `2.04180` | `10.94254` | `4.878e-02` | `1.0` | True | 6 | `1.32` |
| 6 | `12.94551` | `2.02680` | `10.91874` | `1.657e-02` | `1.0` | True | 7 | `1.49` |
| 7 | `12.94159` | `1.99720` | `10.94438` | `5.300e-03` | `1.0` | True | 8 | `1.32` |

#### Test 4b — Noiseless observations + Weakened Background (`prior_rel_error=10.0`, `correlation=none`)

- **Stop reason:** `gtol_rel` (`||g|| / ||g0|| = 7.24e-5 < 1e-4`) in **20 iterations / 23 evaluations** (total wall `50.96 s`).
- **Truth recovery:** **`rel_RMS = 1.45%`**, **`max_rel_err = 3.46%`** (strictly within the 5% pass criterion on every cell).

| Iter | `J` | `J_b` | `J_obs` | `||g|| / ||g0||` | Step `α` | Accepted | Cum. Evals | Eval Wall (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 0 | `10.63651` | `0.00000` | `10.63651` | `1.000e+00` | `0` | True | 1 | `20.69` (cold) |
| 1 | `2.363179` | `0.037508` | `2.325671` | `3.159e-01` | `0.00482` | True | 3 | `1.29` |
| 2 | `1.597914` | `0.037210` | `1.560703` | `1.924e-01` | `1.0` | True | 4 | `1.36` |
| 3 | `0.740017` | `0.064088` | `0.675929` | `1.547e-01` | `1.0` | True | 5 | `1.33` |
| 4 | `0.266165` | `0.105860` | `0.160303` | `7.704e-02` | `1.0` | True | 6 | `1.36` |
| 5 | `0.169626` | `0.097902` | `0.071723` | `2.862e-02` | `1.0` | True | 7 | `1.38` |
| 6 | `0.140602` | `0.100470` | `0.040133` | `2.157e-02` | `1.0` | True | 8 | `1.37` |
| 7 | `0.130954` | `0.103890` | `0.027062` | `1.868e-02` | `1.0` | True | 9 | `1.37` |
| 8 | `0.120974` | `0.110980` | `0.009998` | `2.582e-02` | `1.0` | True | 10 | `1.46` |
| 9 | `0.116357` | `0.111960` | `0.004397` | `9.212e-03` | `1.0` | True | 11 | `1.32` |
| 10 | `0.115773` | `0.111170` | `0.004600` | `4.343e-03` | `1.0` | True | 12 | `1.45` |
| 11 | `0.115362` | `0.110600` | `0.004758` | `2.555e-03` | `1.0` | True | 13 | `1.41` |
| 12 | `0.114984` | `0.110330` | `0.004651` | `2.208e-03` | `1.0` | True | 14 | `1.42` |
| 13 | `0.114692` | `0.110580` | `0.004116` | `1.378e-03` | `1.0` | True | 15 | `1.36` |
| 14 | `0.114658` | `0.110790` | `0.003870` | `1.794e-03` | `0.179` | True | 17 | `1.36` |
| 15 | `0.114607` | `0.110960` | `0.003642` | `6.863e-04` | `1.0` | True | 18 | `1.41` |
| 16 | `0.114590` | `0.110990` | `0.003596` | `4.909e-04` | `1.0` | True | 19 | `1.30` |
| 17 | `0.114571` | `0.110980` | `0.003590` | `3.576e-04` | `1.0` | True | 20 | `1.30` |
| 18 | `0.114565` | `0.110900` | `0.003661` | `2.117e-04` | `1.0` | True | 21 | `1.29` |
| 19 | `0.114564` | `0.110960` | `0.003599` | `2.435e-04` | `1.0` | True | 22 | `1.48` |
| 20 | `0.114563` | `0.110930` | `0.003637` | `7.237e-05` | `1.0` | True | 23 | `1.32` |

#### Test 5 — No-Observation Check

- With all observations masked out (`mask[:] = False`):
  - Starting at `v = 0` (`s = 1`): `J_obs = 0.0`, `J_b = 0.0`, `||g_v|| = 0.0`, stopped at iteration 0 (1 eval) with `posterior_scale == 1.0`.
  - Probed at random `v_probe != 0`: `J_obs = 0.0`, `dJ_obs/du == 0.0`, and `dJ/dv == v_probe` (pure background gradient) to `< 1e-14`.

---

## 6. 12SE1 Runs (§7.6–§7.7)

Not run in this phase (CPU-only validation requested; 12SE1 runs await GPU execution when the owner designates the environment). Both 12SE1 YAML configs (`configs/4dvar_12se1_twin.yaml`, `configs/4dvar_12se1_tropomi.yaml`) are in place and schema-validated.

Note for future real-data 12SE1 runs (§7.7): a 24–48 h benchmark window is a technical demonstration only and is too short to support emission-inventory conclusions.

---

## 7. Follow-up Updates (Pre-12SE1 A100 Check)

### Additional Commits

| SHA | Summary |
| --- | --- |
| `349f93e` | `Merge branch 'feat/obs-operator' into feat/4dvar` (`evaluate_only`, satellite `abs_floor`, `obs_equiv_offline.py`) |
| `04c269c` | `inversion: add height-range controls, Gaussian default, 1e-6 mask, evaluate_only, and h11-18 configs` |
| `96e24db` | `inversion: add scripts/make_twin_obs.py, A100 adjoint-check Colab notebook, and CPU tests` |

### Summary of Changes (Items 1–7)

1. **`ros3_dt_min: 1.0e-15`:** Set in both `configs/4dvar_12se1_twin.yaml` and `configs/4dvar_12se1_tropomi.yaml`; unit-tested against `ROS3Config().dt_min`.
2. **Height-range control groups (`NOX_LOW` & `NOX_LIGHTNING`):** `SpeciesGroupSpec`, `scale_met_emissions`, `InversionConfig`, and `compute_active_emission_mask` now support per-group half-open altitude ranges `[z_min_m, z_max_m)` evaluated against `met.zh`, allowing `NO` to belong to both `NOX_LOW` (`zh < 4.0 km`, `prior_rel_error: 0.5`) and `NOX_LIGHTNING` (`zh >= 4.0 km`, `prior_rel_error: 1.0`) while still rejecting overlapping species ranges.
3. **`tropomi_no2` assimilated, all others `evaluate_only`:** Wired `product_evaluate_only=obs_cfg.product_evaluate_only_map()` into `scripts/run_4dvar.py` and skipped `evaluate_only` batches in `J_obs` while preserving full prior/posterior evaluation metrics in `obs_summary_prior.json` / `obs_summary_posterior.json`. Updated both 12SE1 configs so only `tropomi_no2` has `evaluate_only: false`, while `surface_aqs`, `tropomi_hcho`, `cris_nh3`, and `aod` have `evaluate_only: true`.
4. **Gaussian correlation default & `1e-6` relative emission threshold:** Switched default correlation to `gaussian` in `background.py`, `fourdvar.py`, and both 12SE1 configs; `compute_active_emission_mask` / `active_mask_from_emission_magnitude` now fix cells with accumulated group emission `< 1e-6 * domain_max` (`zero_emission_rel_threshold: 1.0e-6`).
5. **8-hour window (hours 11–18) from ROS3 hour-11 restart:** Both 12SE1 configs use `start_hour: 11`, `hours: 8`, `restart.resume_from: ./outputs/ros3_restart_h11/restart_hour_0011.npz`.
6. **`scripts/make_twin_obs.py`:** Runs EBI forward (`chem_solver: ebi`) with smooth perturbed `NOX_LOW` and `NOX_LIGHTNING` scale fields, samples the real observation operators in `source_obs_bundle_dir` (preserving `sigma` and `mask`), adds Gaussian noise at the stored `sigma`, and writes a compatible twin `obs_bundle` + `twin_truth.npz` + `twin_summary.json`. Verified end-to-end on CPU in `tests/test_4dvar_make_twin_and_notebook.py` (`2 passed in 11.33s`).
7. **80 GB A100 Colab notebook:** Added `notebooks/cmaq_jax_a100_4dvar_adjoint_check_colab.ipynb` (valid `nbformat 4` JSON + AST-verified Python) that (Step 1) builds `restart_hour_0011.npz` with ROS3 (`dt_min=1e-15`), (Step 2) runs one 8-hour ROS3 adjoint (hours 11–18) with the `tropomi_no2` observation cost for `NOX_LOW` and `NOX_LIGHTNING`, and (Step 3) runs four 8-hour ROS3 forward perturbations at `±5%` for each group and compares adjoint vs central FD—copying results and logs to Google Drive immediately after each step.

### Extended Height-Split Twin Recovery (`tests/test_4dvar_twin_small.py`, `4×4×4` grid, 2h, 2 steps/h, ROS3, `tropomi_no2` only)

- **Test 4a (Noisy + Gaussian B, `NOX_LOW` `σ_rel=0.5`, `NOX_LIGHTNING` `σ_rel=1.0`, `surface_aqs_NO2` `evaluate_only=True`):**
  - Converged (`gtol_rel`) in **12 iterations / 14 evaluations** (`23.12 s` cold compile + eval 0; **`3.30 s`** mean warm eval; total `67.50 s`).
  - `J`: `32.7836 -> 10.5640` (`J_b = 1.9684`, `J_obs = 8.5956`, `tropomi_no2` only).
  - **`NOX_LOW` RMS vs truth:** `0.3159` → **`0.0927`** (71% reduction).
  - **`NOX_LIGHTNING` RMS vs truth:** `0.2878` → **`0.1004`** (65% reduction); fixed trace cell (`< 1e-6 * max`) stayed at `1.0`.
- **Test 4b (Noiseless + Weak B, `prior_rel_error=50.0`, `correlation=none`):**
  - Converged (`gtol_rel`) in **27 iterations / 30 evaluations** (`23.34 s` cold compile + eval 0; **`3.30 s`** mean warm eval; total `120.68 s`).
  - `J`: `22.3050 -> 0.09179` (`J_obs = 0.00178`).
  - **`NOX_LOW` recovery:** **`0.66%` relative RMS** (`1.59%` max error).
  - **`NOX_LIGHTNING` recovery:** **`0.88%` relative RMS** (`1.89%` max error).

---

## 8. Open Questions for the Owner

1. **12SE1 twin synthetic obs generation script:** Should we add a small helper script (e.g., `scripts/make_twin_obs.py`) before running §7.6 on GPU to generate `./data/obs_12se1_twin` by replacing `y` in `./data/obs_12se1` with the truth-run equivalents plus Gaussian noise at the existing `sigma`?
2. **Product weighting for 12SE1 TROPOMI + AQS (`configs/4dvar_12se1_tropomi.yaml`):** Both `surface_aqs` (`NO2`) and `tropomi_no2` currently default to `weight: 1.0`. Do you want equal unit weighting for the first 12SE1 real-data demonstration, or a balanced weight when observation counts differ substantially between AQS and TROPOMI?
3. **12SE1 `zero_emission_cells: fix` threshold:** Currently `compute_active_emission_mask` treats any cell with `|emis| > 0` across the window as active. On 12SE1 ocean/background cells with tiny numerical trace emissions (e.g. `< 1e-12 ppmV s^-1`), would you prefer a small positive floor threshold, or keep exact `> 0`?
4. **Isotropic vs separable exponential correlation:** The Kronecker `exponential` kernel uses $L_1$ distance ($\exp(-(|\Delta x|+|\Delta y|)/L)$) while `gaussian` is strictly isotropic Euclidean. Is separable exponential acceptable for 12SE1, or would you like an optional dense truncated-SVD isotropic exponential mode as well?
