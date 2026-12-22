# 4D-Var emission inversion for cmaq-jax: implementation spec

**For:** the implementing agent (Antigravity). **Reviewer:** Claude. **Owner:** Jiachen Liu.
**Purpose:** a 4D-Var driver that adjusts emission scale factors to fit observations. It uses the observation cost from `feat/obs-operator` and the existing adjoint. It is checked first with a twin experiment (synthetic observations from known "true" emissions), then run on real TROPOMI NO2 plus surface data on 12SE1.

---

## 0. Ground rules

1. Work on branch `feat/4dvar`, created from `feat/obs-operator`; this spec is its first commit. Don't develop observation readers here: those stay on `feat/obs-operator`. When `feat/obs-operator` gets new commits you need, merge them into `feat/4dvar` (no rebase). Commit in small steps. Do not push or merge into `main`.
2. Don't change model physics, defaults, the observation operators, or any existing output. Every existing test must pass unchanged.
3. **YAML only:** a new `inversion:` block (§6) and a new script `scripts/run_4dvar.py CONFIG.yaml`. No new command-line flags.
4. **No new required dependencies.** Use `jax.scipy.optimize` or a small L-BFGS written in JAX/NumPy (§3.3). No `scipy`, `optax` or `jaxopt`.
5. **Sensitivities need ROS3.** EBI is forward-only and is rejected in sensitivity modes. The inversion runs ROS3 for both forward and adjoint. Record `rtol`, `atol`, `ros3_dt_min` and `ros3_max_steps` in the outputs.
6. Every inner forward/adjoint evaluation must reuse `run_hourly_adjoint` with disk checkpoints (`checkpoint_dir`), so a crashed or wall-time-killed run can resume at the last completed iteration (§4).
7. Unit and gradient tests use the small synthetic 3D problem. Run 12SE1 only where and when the owner says.

## 1. What already exists

- **Controls:** `scripts/run_12se1_gpu.py` scales emissions by per-hour multiplicative factors, `hour_controls[h]`, of shape `(n_ctrl,)` (domain-wide) or `(ny, nx, n_ctrl)` (`spatial_controls: true`). Each control maps to gas, NR and/or aerosol species (`ctrl_species`, `_scale_met_emissions`, `emis_layer_mode`). Prior value: all ones.
- **Adjoint:** `run_hourly_adjoint(...)` returns `loss`, `hour_grads` (one gradient per hour of controls), `state0_grad` (initial condition) and `state_final`, with host or disk checkpointing.
- **Observation cost:** `cmaq_jax.obs.cost.obs_hour_loss(hr_out, batches_h, aero_table=...)`, fed per hour by `ObsBundleLoader` through a loader callable (`objective: obs`).
- **Test fixture:** `_make_small_3d_problem` (`tests/test_streaming_and_memory.py`), used in `tests/test_obs_cost_ad.py` test 10.

## 2. Problem definition

### 2.1 Control vector

- Optimize **log scale factors** `u`, with emission scale `s = exp(u)`. This keeps emissions positive and makes relative errors symmetric. Prior `u_b = 0` (s = 1).
- **Time structure** (`inversion.time_blocks`):
  - `window`: one factor for the whole window (default);
  - `daily`: one per UTC day;
  - `hourly`: each hour separate (expert option).
  Map `u` to the per-hour controls with a fixed 0/1 matrix `T` (hours × blocks). The gradient with respect to a block is the sum of the hourly gradients in that block (chain rule through `T` and `exp`: `dJ/du = s * Σ_h T[h,b] * dJ/ds_h`).
- **Space:** domain-wide (`spatial: false`), or per grid cell (`spatial: true`).
- **Species groups** (`inversion.controls`): a list of named groups, e.g. `NOX: [NO, NO2, HONO]` and `VOC_BIO: ...`, each mapping to the existing `ctrl_species` machinery. One factor per group; all members are scaled by the same factor.
- **Initial-condition control:** out of scope for this phase (§9), but keep the design open for it (`state0_grad` is already available).

### 2.2 Cost function

`J(u) = J_b(u) + J_obs(u)`

- `J_b = 0.5 * (u − u_b)ᵀ B⁻¹ (u − u_b)`.
- `J_obs` = the existing observation cost summed over hours and products, with the existing per-product weights.

**Background error covariance B** (per species group):

- **Domain-wide controls:** diagonal; `σ_b = ln(1 + rel_err)` from `prior_rel_error` (default 0.5 → σ_b ≈ 0.405).
- **Spatial controls:** `B = σ_b² · C`, with `C` a correlation matrix with isotropic exponential (default) or Gaussian decay with distance between cell centres, length scale `L` (default 50 km = about 4 cells on 12SE1). Optionally set `σ_b` to zero (or very small) in cells with zero prior emission, which have nothing to scale.
- **Never form B⁻¹ explicitly on the full grid** (8,000 cells per group on 12SE1). Use a **control-variable transform**: `u = u_b + B^{1/2} v`, so `J_b = 0.5 vᵀv` and the optimizer works on `v`.
  - Implement `B^{1/2}` either as a precomputed, truncated eigendecomposition of `C` (fine at 8,000 cells), or as a separable Kronecker form when the correlation is applied along x and y separately. Choose one and justify it in the hand-back.
  - Gradient: `dJ/dv = v + (B^{1/2})ᵀ dJ_obs/du`.

### 2.3 Optional extras (only if cheap)

- Bounds on `s` (e.g. 0.1–10) as soft penalties or by clipping `u`, with any clipping logged.
- Optional `J_obs` normalization by the number of observations, for reporting only. Never change the optimization's weighting silently.

## 3. Algorithm

### 3.1 Outer loop (`cmaq_jax/inversion/fourdvar.py`)

```
v = 0
for k in 0..max_iter-1:
    u = u_b + B^{1/2} v
    s_hours = T @ exp(u)                   # per-hour control arrays
    J_obs, g_hours = adjoint_eval(s_hours)  # one ROS3 forward + adjoint via run_hourly_adjoint
    g_u = exp(u) * Tᵀ g_hours               # chain rule
    J = 0.5 vᵀv + J_obs
    g_v = v + (B^{1/2})ᵀ g_u
    L-BFGS update with (v, J, g_v); line search as in §3.3
    log iteration k; check convergence
```

### 3.2 Convergence

Stop when any of these holds:
- `‖g_v‖ / ‖g_v^(0)‖ < gtol_rel` (default 1e-2);
- the relative decrease of `J` over the last 2 iterations is below `ftol_rel` (default 1e-3);
- `max_iter` (default 20) is reached;
- the line search fails twice in a row.

Log which criterion stopped the run.

### 3.3 L-BFGS

- Use `jax.scipy.optimize.minimize(method="BFGS")` only if it fits the evaluate-once-per-call structure and the resume requirement (§4); otherwise write a small host-side L-BFGS (memory `m` = 5–10) with a backtracking or Moré–Thuente line search.
- Each cost/gradient evaluation is a full forward + adjoint run, so count evaluations, not iterations, and keep line search evaluations to a minimum. A first trial step of 1 is usually right once L-BFGS has curvature pairs; for the first iteration, scale the step so the largest change in `u` is no more than `0.5 σ_b`.
- The optimizer runs on the host in NumPy `float64`. Only the model runs on the GPU.

## 4. Restart and bookkeeping

- Per evaluation, write `inversion_dir/eval_XXXX.npz` with `v`, `u`, `J`, `J_b`, `J_obs` per product, `g_v`, wall time, and the ROS3 unfinished-cell count.
- Per iteration, write `inversion_dir/iter_XXXX.json` with the same scalars plus the L-BFGS memory, saved as `iter_XXXX_lbfgs.npz`.
- On restart (`inversion.resume: true`), reload the last complete iteration and its L-BFGS memory, and continue. A partly finished evaluation is redone from its start.
- `run_hourly_adjoint` checkpoints go to `inversion_dir/ckpt/` and are overwritten each evaluation, so disk use stays at one forward's worth.
- Abort an evaluation (and the run) if the ROS3 unfinished-cell count is above zero, unless `allow_ros3_unfinished: true`. A gradient through unfinished cells is not trustworthy.

## 5. Outputs

- `inversion_summary.json`:
  - config, provenance (git SHA, bundle, obs bundle manifest hash, ROS3 settings);
  - stop reason;
  - `J`, `J_b` and `J_obs` (by product) at each iteration;
  - number of evaluations;
  - total wall time.
- `posterior_scale.npz`: `s` per group (and per block) at the prior and the final iteration; for spatial controls, `(n_blocks, ny, nx, n_groups)`.
- **Before/after observation statistics:** run one final forward at the posterior and write `obs_summary_prior.json` and `obs_summary_posterior.json` using the existing forward diagnostics (n, mean, NMB, NME, R, RMSE per product).
- **Figures** (matplotlib, off with `plots: false`):
  - cost per iteration (split into `J_b` and `J_obs` parts);
  - posterior scale-factor maps per group;
  - prior vs posterior model-minus-observation maps for each satellite product.

## 6. Config

```yaml
inversion:
  inversion_dir: ./outputs/4dvar_12se1
  controls:                       # species groups -> one factor each
    NOX: [NO, NO2, HONO]
  emis_layer_mode: all            # all | surface | elevated (existing option)
  spatial: true
  time_blocks: window             # window | daily | hourly
  prior_rel_error: 0.5            # sigma_b = ln(1 + 0.5)
  correlation: exponential        # exponential | gaussian | none
  length_scale_km: 50
  zero_emission_cells: fix        # fix (sigma_b ~ 0 where prior emission = 0) | free
  max_iter: 20
  gtol_rel: 1.0e-2
  ftol_rel: 1.0e-3
  lbfgs_memory: 8
  resume: true
  allow_ros3_unfinished: false
  plots: true
# plus the usual run: block (ROS3, bundle, start_hour, hours) and the observations: block
```

Add `configs/4dvar_12se1_twin.yaml` and `configs/4dvar_12se1_tropomi.yaml`.

## 7. Validation (required before hand-back)

**Unit and gradient tests** (`tests/test_4dvar_*.py`, CPU, small synthetic problem):

1. **Control transform:** `B^{1/2}` reproduces `B` (`B^{1/2} B^{1/2ᵀ} ≈ B` to 1e-8 on a small grid). The correlation length behaves as specified (correlation at distance `L` is `e⁻¹` for exponential).
2. **Chain rule:** `dJ/dv` from the driver matches central finite differences on `v` (rtol 1e-4), for window, daily and hourly time blocks and both spatial settings.
3. **Optimizer on an analytic problem:** L-BFGS on a quadratic with known minimum converges within the expected iterations. Resume from a saved iteration gives the same path as an uninterrupted run.
4. **Small twin experiment (end to end, CPU):**
   - "Truth": NOx emissions scaled by a known smooth field (e.g. 1.5 in one half of the grid, 0.7 in the other, smoothed).
   - Synthetic observations: the truth run sampled through the obs operators (one or two surface sites plus a few footprint pixels per hour), with Gaussian noise at the stated σ (fixed seed).
   - Start from the prior (s = 1).
   - Pass criteria: `J` decreases monotonically over accepted iterations; posterior `s` is closer to the truth than the prior in RMS, in the observed region; and, with noise turned off and B weakened, the truth is recovered within 5%.
5. **No-observation check:** with every observation masked out, `J_obs = 0`, the gradient is pure background, and the optimizer stays at the prior.

**12SE1 runs** (only when the owner says where; report numbers, don't tune):

6. **Twin experiment on 12SE1:** a 24-hour window, NOx truth field as in test 4, synthetic TROPOMI NO2 at the real superob locations and times plus synthetic AQS NO2 at the real sites, real observation errors. Report:
   - iterations and evaluations;
   - the `J` history;
   - RMS (posterior − truth) vs (prior − truth), over cells with TROPOMI coverage;
   - wall time per evaluation.
7. **Real-data demonstration:** the same window with real TROPOMI NO2 plus AQS NO2. Report prior/posterior statistics and maps. State clearly in the hand-back that a 2-day benchmark is too short to support emission conclusions.

## 8. Code layout

```
src/cmaq_jax/inversion/
  __init__.py
  controls.py      # species groups, time blocks T, exp/log maps, chain rule
  background.py    # B^{1/2} (eigendecomposition or Kronecker), J_b
  lbfgs.py         # host-side L-BFGS + line search, resumable state
  fourdvar.py      # outer loop, evaluation via run_hourly_adjoint, bookkeeping
  diagnostics.py   # summaries and figures
scripts/run_4dvar.py
tests/test_4dvar_controls.py, test_4dvar_background.py, test_4dvar_lbfgs.py, test_4dvar_twin_small.py
configs/4dvar_12se1_twin.yaml, configs/4dvar_12se1_tropomi.yaml
```

Factor out of `scripts/run_12se1_gpu.py` only what `run_4dvar.py` needs: building the per-hour control → emission scaling, the hour step function, and the loaders. Move them into importable functions without changing their behaviour. `run_12se1_gpu.py` outputs must stay identical; test this with the existing CLI tests.

## 9. Out of scope (later)

- Initial-condition or boundary-condition controls (the hooks exist: `state0_grad`).
- Posterior error estimates (Hessian or ensemble). Note that `run_hourly_hvp` gives Hessian-vector products, which a later Lanczos-based posterior covariance could use.
- Incremental (inner/outer loop) 4D-Var with a linearized model.
- Multi-week windows: these need multi-day bundles first.

## 10. Hand-back

`docs/dev/FOURDVAR_HANDBACK.md` with:
- commits and how to run the tests;
- deviations from this spec, and why;
- the `B^{1/2}` choice;
- test results;
- (when run) the 12SE1 twin and real-data numbers from §7.6–7.7, with wall time per evaluation;
- open questions for the owner.
