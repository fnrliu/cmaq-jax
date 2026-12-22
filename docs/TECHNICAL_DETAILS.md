# CMAQ-JAX Technical Details & Differences from EPA CMAQ v6.0

This document summarizes the numerical architecture of **CMAQ-JAX (`cmaq-jax`)**, how end-to-end 1st- and 2nd-order automatic differentiation (`DDM`, `Adjoint`, `HDDM`, `HVP`) is achieved without NaNs or GPU OOM, how every operator maps to **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** Fortran source code, and the exact known differences relative to official EPA CMAQ v6.0.

---

## 1. Architecture & CMAQ v6.0 `sciproc.F` Operator Map

`cmaq_jax.driver_3d.step_3d` implements CMAQ v6.0's `sciproc.F` science-process loop in JAX (`precision: fp64` default, or operator-stratified `precision: mixed`). Both `sequential` (matching CMAQ `sciproc.F` sync-step order) and `strang` symmetric operator splitting are supported.

### Execution Order Within One Sync Step (`dt_sec`, default `300 s`)

1. **Vertical Diffusion, Surface Emissions, Dry Deposition & Settling (`vdiff_3d_step`)**:
   - Packs gas (`conc`), `NR` (`nr_conc`), and density-normalized modal aerosol (`aero / rho`) fields matching CMAQ `CONV_CGRID -> VDIFFACMX -> REV_CGRID`.
   - Runs `ACM2` vertical diffusion (`vdiff.py`, `eddyx.py`), surface/multilayer `DESID` + `PT3D` + `BEIS4`/`HRNO` + `SSEMIS` + `MGEMIS` (marine DMS) + `LTNG` + `WBDUST` emissions (`BEIS4` BVOCs evaluated every sync step at the step midpoint, as in CMAQ `GET_BEIS`), `M3Dry` or `STAGE` dry deposition (`stage.py`, gas `Vd` recomputed every sync step like CMAQ `GET_DEPV`, including online Emerson 2020 aerosol `Vd` and `ABFLUX` EPIC `NH3` bidirectional soil-canopy exchange), optional `CTM_SFC_HONO` surface heterogeneous `2 NO2 -> HONO + HNO3` (`sfc_hono: true`), and aerosol gravitational settling (`grav_setl.py`).
2. **Coupled 3D Advection & Horizontal Diffusion**:
   - Couples prognostic fields with the air-density Jacobian `rhoj` (`q_gas = rhoj * conc`, `q_aero = (rhoj / rho) * aero = J * aero`).
   - Executes `HADV` (3D PPM with persistent per-layer X/Y sweep alternation `xy_first`), `ZADV` (WRF mass-consistent vertical advection), and `HDIFF` (multiscale Smagorinsky horizontal diffusion), then decouples.
3. **Inline Photolysis (`phot_3d_step`)**:
   - Two-stream radiative transfer (`phot.py`, `phot_data.py`) using `CSQY_DATA`, `PHOT_OPTICS.dat`, OMI ozone columns, `CAL_CFRAC_3D`, `QR`/`QS`/`QG` aggregate cloud optics, 2-pass `USE_ACM_CLOUD` convective cloud attenuation, and inline aerosol optical properties from the live modal aerosol state (`aero_optics.py`: CMAQ `GET_AERO_DATA` + `FAST_OPTICS`, `phot_aero_optics: true`).
4. **Cloud Dynamics & Aqueous Chemistry (`cldproc_3d_step`)**:
   - Resolved (`RESCLD`) and subgrid convective (`CONVCLD_ACM`) cloud mixing (`cldproc.py`) coupled to aqueous-phase chemistry & wet scavenging (`aqchem.py`, `aq_data.py`), accumulating gas, `NR`, aerosol, and `H+` wet deposition (`WETDEP`).
5. **Heterogeneous & Gas-Phase Chemistry (`chem_3d_step` + `pvo3_step`)**:
   - Computes dynamic `KHETERO` rates (`hetchem.py`), injects the active modal aerosol species into the gas/het state vector, integrates stiff gas chemistry (`CB6r5`, `CRACMM2`, `CRACMM3`) with sparse-LU `ROS3` (`solvers/ros3.py`, `solvers/sparse_lu.py`), updates dry aerosol surface area (`HETCHEM_UPDATE_AERO`), and applies optional upper-tropospheric potential-vorticity `O3` scaling (`pvo3.py`).
6. **Modal Aerosol Microphysics & Thermodynamics (`aero_3d_step`)**:
   - Runs `ORGAER` (`soa.py`: semivolatile SOA absorptive partitioning + `AORGH2O` water uptake), `VOLINORG` + `ISORROPIA II` (`volinorg.py`, `isorropia.py`: inorganic gas-particle partitioning & `NEWPART3` nucleation), and coagulation / mode merging (`microphysics.py`, `getpar.py`).
7. **Offline Diagnostics (`aelmo.py`)**:
   - Computes `AELMO` PM2.5 / PM10 cut-point inlet fractions (Jiang et al. 2006) and speciated mass composites matching CMAQ `CMAQ_Chem_Control_*.nml`.

### Module-by-Module Mapping to EPA CMAQ v6.0

| Subsystem | [EPA CMAQ v6.0](https://github.com/USEPA/CMAQ/tree/main/CCTM/src) Fortran Source | CMAQ-JAX Module(s) | Verification Test(s) |
| :--- | :--- | :--- | :--- |
| Mechanism compiler & rates | `MECHS/*/mech_*.def`, `RXNS_DATA_MODULE.F90`, `CALC_RCONST` | `mechparse/`, `rates.py`, `kinetics.py` | `test_mechparse.py`, `test_rates_and_kinetics.py`, `test_multi_mechanism.py` |
| Stiff ODE solver | `gas/ros3/rbsolver.F`, `rbfeval.F`, `rbjacob.F`; `gas/ebi_cb6r5_ae7_aq/` | `solvers/ros3.py`, `solvers/sparse_lu.py`, `solvers/ebi_cb6r5.py`, `box.py` | `test_ros3_and_ad.py`, `test_sparse_lu.py`, `test_higher_order_ad.py`, `test_ebi_cb6r5.py` |
| Vertical diffusion & `Kz` | `vdiff/acm2/vdiffacmx.F`, `eddyx.F` | `vdiff.py`, `eddyx.py` | `test_vdiff.py`, `test_eddyx.py`, `test_sfc_hono.py` |
| Dry deposition & `NH3` bidi | `depv/m3dry/`, `depv/stage/`, `AERO_DEPV.F`, `ABFLUX_MOD.F` | `m3dry.py`, `stage.py`, `aero_depv.py` | `test_m3dry.py`, `test_stage.py`, `test_stage_gas_per_step.py`, `test_aero_depv.py`, `test_abflux.py` |
| Advection & horizontal diff. | `hadv/ppm/hadvppm.F`, `zadv/wrf_cons/`, `hdiff/multiscale/` | `ppm.py`, `hadv.py`, `zadv.py`, `hdiff.py` | `test_advection.py`, `test_hdiff.py`, `test_latgrd3.py` |
| Gravitational settling & `PVO3` | `aero/aero7/GRAV_SETL.F`, `pv_o3/` | `grav_setl.py`, `pvo3.py` | `test_grav_setl.py`, `test_pvo3.py` |
| Inline emissions | `biog/beis4/` (`beis4.F`, `hrno.F`), `emis/emis/` (`PT3D`, `SSEMIS`, `MGEMIS`, `LTNG`, `WBDUST`) | `beis4.py`, `pt3d.py`, `ssemis.py`, `mgemis.py`, `ltng.py`, `wbdust.py` | `test_beis4.py`, `test_beis_per_step.py`, `test_pt3d.py`, `test_ssemis.py`, `test_mgemis.py`, `test_ltng.py`, `test_wbdust.py` |
| Inline photolysis | `phot/inline/` (`phot.F`, `PHOT_MOD.F`, `CSQY_DATA.F`, `CLOUD_OPTICS.F`, `OMI`) | `phot.py`, `phot_data.py`, `aero_optics.py` | `test_phot.py`, `test_phot_cloud_optics.py`, `test_phot_aero_optics.py`, `test_phot_integration.py` |
| Cloud & aqueous chemistry | `cloud/acm_ae7/` (`cldproc_acm.F`, `rescld.F`, `convcld_acm.F`, `aqchem.F`) | `cldproc.py`, `aqchem.py`, `aq_data.py` | `test_cldproc.py`, `test_aqchem.py` |
| Aerosols (`AERO7` / `CRACMM`) | `aero/aero7/` (`AERO_DATA.F`, `GETPAR`, `AEROSOL_CHEMISTRY.F`, `ISORROPIA`, `VOLINORG`, `ORG_DEFN.F`, `AERO_SUBS.F`, `ELMO`) | `aero_data.py`, `getpar.py`, `hetchem.py`, `isorropia.py`, `volinorg.py`, `soa.py`, `microphysics.py`, `aero.py`, `aelmo.py` | `test_aero_icbc_check.py`, `test_hetchem.py`, `test_isorropia.py`, `test_volinorg.py`, `test_soa.py`, `test_microphysics.py`, `test_aero_integration.py`, `test_aelmo.py`, `test_cracmm_full.py` |
| 3D driver, I/O & precision | `driver/sciproc.F`, `DESID`, `IOAPI` | `driver_3d.py`, `state.py`, `io_cmaq.py`, `config.py` | `test_driver_3d.py`, `test_mixed_precision.py`, `test_disk_checkpoint_resume.py`, `test_io_cmaq.py`, `test_12se1_cli.py` |

---

## 2. Differentiability & GPU Performance Engineering

Porting a legacy atmospheric CTM to end-to-end 1st- and 2nd-order automatic differentiation (`jax.jvp`, `jax.grad`, `jax.jvp(jax.jvp(...))`, `jax.jvp(jax.grad(...))`) requires solving three structural challenges: **sparse stiff linear algebra**, **non-smooth/iterative physics**, and **GPU VRAM & throughput scaling**.

### 2.1 Zero-Scatter DAG+Schur Sparse LU & Implicit Adjoint (`solvers/sparse_lu.py`)
- For `cb6r5_ae7_aq` (`155` species), the chemical Jacobian is **93.2% zero**. Markowitz minimum-degree ordering produces a static sparsity pattern with **`1,626` nonzeros** (including fill-in) out of `24,025` dense entries (**14.8× less memory**, `~4,550` elimination mult-adds vs. `~2.5M` dense). For `cracmm3` (`213` species), Markowitz ordering yields `3,576 / 45,369` nonzeros (`7.88%` dense).
- **Zero-scatter level-scheduled DAG + dense Schur complement**: Eliminates sparse scatter overhead inside XLA GPU kernels by partitioning independent sparse pivots into level-scheduled vectorized updates followed by a compact dense Schur block.
- **Direct sparse assembly** (`assemble_sparse_ros3_matrix`) constructs the shifted Jacobian `(1 / (gamma * h)) I - J` directly into the sparse vector without allocating a dense matrix.
- **Implicit sparse-LU `@jax.custom_vjp`**: Differentiating directly through 100+ unrolled Gaussian-elimination steps causes multi-minute XLA compile times. Instead, `sparse_solve_cached` reuses the single per-step LU factorization across all 3 `ROS3` stages and implements the exact transpose solve (`M^T b_bar = x_bar`, `M_bar_ij = -b_bar_i x_j`), reducing adjoint compile+run time by ~6.5× while matching dense-LU gradients to solver precision.

### 2.2 Smooth & Implicit Differentiation Through Iterative/Stiff Physics
- **Adaptive `ROS3` (`solvers/ros3.py`)**: Uses `equinox.internal.while_loop(kind="bounded")` for reverse-mode AD through adaptive timestepping, wraps the error norm / step-size controller in `jax.lax.stop_gradient`, guards finished cells with `dt_eff >= dt_min` so `vmap(grad)` never divides by zero, and reports non-differentiable step-budget exhaustion diagnostics (`ROS3Diagnostics` / `ROS3StepDiagnostics`: unfinished cell count and largest time shortfall in seconds) in forward runs and `run_summary.json`.
- **Organic Aerosol Partitioning (`soa.py`)**: Solves the 1D Pankow/Schell absorptive partitioning equation for total OA moles `N` via bracketed Newton–Raphson / RTSAFE with geometric-mean bisection fallback, wrapped in an **exact recursive 1D Implicit Function Theorem `@jax.custom_jvp`**. Neither 1st- nor 2nd-order AD unrolls solver iterations.
- **Cloud pH Equilibrium (`aqchem.py`)**: Includes a smooth coupled cloud-pH root branch (`aqchem_smooth_ph`, enabled automatically in sensitivity modes via `aqchem_smooth_ph: auto`) to provide smooth derivatives through aqueous `H+` electroneutrality while matching the exact Fortran bisection branch in forward parity checks.
- **Inorganic Thermodynamics (`isorropia.py` & `volinorg.py`)**: Implements all forward/reverse multi-regime equilibrium branches of ISORROPIA II in branchless `float64` JAX with **double-`jnp.where` guards** around every floor, log, sqrt, and division plus warm-started fixed-point iteration. For multi-hour reverse-mode sensitivities, `volinorg_stop_grad_coarse_rev: auto` (enabled automatically in sensitivity modes and exercised by default in `verify_12se1_sensitivities.py`, with `--compare-coarse-rev-stop-grad` for side-by-side `True` vs. `False` vs. `FD` audits) stops gradients through coarse-mode reverse-ISORROPIA `iso_rev.h_plus` and `iso_rev.gas`, eliminating both Pilinis `H+`-limiter amplification and explicit 90 s Euler stiffness oscillations while leaving forward concentrations bit-for-bit identical.
- **CFL Substep Control (`vdiff.py`, `hadv.py`, `hdiff.py`, `grav_setl.py`)**: Adaptive substep counts are bounded by static budgets (`--*-max-substeps`), with optional fixed static substep overrides (`--*-n-substeps`) for jump-free differentiation across CFL thresholds.

### 2.3 Operator-Stratified Mixed Precision & Memory-Bounded Multi-Day AD
- **Operator-Stratified Mixed Precision (`precision: mixed`)**: Keeps Tier-1 transport/state arrays (`VDIFF` GEMM, `HADV`, `ZADV`, `HDIFF`, `GRAV_SETL`) in `float32` while keeping Tier-2 stiff physics (`PHOT`, `CLDPROC`/`AQCHEM`, `ROS3`, `AERO7`/`ISORROPIA`) and Tier-3 deposition/`ABFLUX`/objective accumulators strictly in `float64`. On 48h `12SE1`, `precision: mixed` reduces peak VRAM to `8.8 GB` (enabling full 48h runs on 24 GB L4 GPUs) while matching pure `fp64` within `0.003 ppbV` `O3` and `0.009 µg m⁻³` `PM2.5` (maximum difference across the 48 hourly surface domain means). Pure `precision: fp64` remains the default and is recommended for 2nd-order `HDDM`/`HVP`.
- **Host- & Disk-Offloaded Hourly Checkpointing (`run_hourly_adjoint`, `run_hourly_hvp`)**: Streams forward hours onto host RAM or atomic disk checkpoints (`save_forward_checkpoints`, `reuse_forward_dir`, `checkpoint_dir`), keeping GPU VRAM bounded independently of simulation length and supporting crash-resilient resume.
- **Nested Rematerialization & Static Active Packing**: Combines operator-level `jax.checkpoint` inside `step_3d`, chunked inner loops (`chem_chunk_size`, `aero_chunk_z`, `phot_chunk_y`, `cld_chunk_y`), and static-shape active cloudy-cell packing (`RESCLD`, `CONVCLD_ACM`) for `O(1)` XLA compilation across all 48 hours.

---

## 3. Exact Differences vs. Official EPA CMAQ v6.0

| Aspect | Official EPA CMAQ v6.0 Default | CMAQ-JAX (`cmaq-jax`) | Impact / Rationale |
| :--- | :--- | :--- | :--- |
| **Floating-point precision** | `float32` (`REAL`) in most transport/chem/aerosol arrays | `float64` default (`precision: fp64`), or opt-in operator-stratified `precision: mixed` | `float64` in stiff physics is required for `ROS3` stability and accurate 1st/2nd-order AD & finite-difference checks. |
| **Gas-phase ODE solver** | `EBI` (Euler Backward Iterative, default for `cb6r5_ae7_aq`) or `ROS3` | `ROS3` default (Markowitz DAG+Schur sparse LU, `rtol=1e-3`, `atol=1e-7`); optional `chem_solver: ebi` for `cb6r5_ae7_aq` forward parity only | `ROS3` is mechanism-agnostic and supports clean implicit 1st/2nd-order AD. `chem_solver: ebi` faithfully reproduces CMAQ v6.0 `ebi_cb6r5_ae7_aq` (forward-only, rejected in sensitivity modes), including the confirmed `hrsolver.F` L243/L404–410 substep-restart quirk where a failure on substep `NINR > 1` restarts a full `EBI_TMSTEP` from that substep's start and integrates extra chemistry minutes (tracked in `run_summary.json` via `ebi_extra_minutes_total`). |
| **Synchronization time step** | `ADVSTEP`: once per hour, the largest step `<= CTM_MAXSYNC` (300 s for 12SE1) that divides the hour and meets `CTM_ADV_CFL` in the layers below `SIGMA_SYNC_TOP` (0.7); layers above get advection-only substeps | Fixed synchronization step (default `dt_sec = 300 s`, 12 steps/hr); every layer gets advection-only substeps from the same CFL rule (`hadv_cfl`, set to the run script's `0.95` in the 12SE1 configs) | Static loop counts avoid recompilation and keep derivatives free of jumps in the step size. With 12 km cells, CMAQ only drops below 300 s when winds below sigma 0.7 exceed about 38 m/s, so both use 300 s in typical hours; CMAQ logs its choice each hour (`Computed synchronization step`). Small remaining differences: CMAQ sizes substeps from the hourly maximum of start- and end-of-hour winds, cmaq-jax from each step's interpolated winds. |
| **ISORROPIA II forward `CALCM8`** | Sequential `Na` allocation (NaNO3, then NaCl) with clamping, ISORROPIA II's design (identical in GEOS-Chem) | Always used | Matches CMAQ v6.0. The clamp is non-smooth, so derivatives change abruptly where it binds (coastal `NO3`/`Cl`). |
| **ISORROPIA II reverse-mode activity (bug in CMAQ v6.0)** | In `ISRP4R` sulfate-poor branches `W` is never copied from `WAER`, so `CALCACT1` runs with `GAMA(5,10,11) = 0.1` | `isorropia_reverse_bugfix: false` (default) reproduces it; `true` uses `CALCACT4` in all regimes | Against a patched Fortran build, the bug lowers equilibrium HNO3 and HCl over sulfate-poor coarse particles by about 100x (NH3 by a median factor of about 5). |
| **Cloud pH solver (`AQCHEM`)** | Exact bisection | Exact bisection (forward) or smooth coupled root (`aqchem_smooth_ph: auto` for AD) | Verified against each other in `verify_12se1_sensitivities.py`; negligible forward difference, smooth 1st/2nd derivatives. |
| **Emission preprocessing vs. online** | All emission modules run online each sync step | `preprocess_cmaq.py` / `preprocess_12se1.py` precompute hourly `DESID`, `HRNO` soil NO, `PT3D`, `SSEMIS`, `MGEMIS` DMS, `LTNG`, `WBDUST` into `.npz` bundles (supporting Lambert Conformal and `LATGRD3` Lat-Lon grids); `BEIS4` BVOCs, `STAGE` gas and aero `Vd` (with stomatal HCHO bidi), `ABFLUX` `NH3` bidi, and `CTM_SFC_HONO` run **online** inside `driver_3d.py` every sync step (`beis4_per_step`, `stage_gas_per_step`; `false` restores the older hourly fields) | Keeps GPU step lean and cleanly exposes hourly/spatial gas, NR, and primary aerosol emission scaling controls (`ctrl_species`, `emis_layer_mode`) for `DDM`/`Adjoint`/`HDDM`/`HVP`. |
| **Omitted optional features** | `AEROSOL_OPTICS` diagnostic outputs, `ISAM` tagged tracers | Omitted (aerosol optics inside photolysis are computed, but not written as diagnostic outputs; `CTM_SFC_HONO` supported via `sfc_hono: true`) | Does not affect standard `ACONC`/`ELMO1`/`WETDEP1`/`DRYDEP` workflows. |

---

## 4. Verification Methodology & 48h `12SE1` Parity

Every physics module ported from [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) was verified under three independent pillars:

1. **Fortran-First Forward Parity**: Standalone `gfortran` harnesses linking untouched EPA CMAQ v6.0 Fortran source files directly against JAX (`float64` analytic parity and `float32` CMAQ production parity where applicable). Harnesses for `EBI`, `AEROPROC`, `CLDPROC`, `PT3D`/`HRNO`/`LTNG` and photolysis aerosol optics live in [`tools/*_harness/`](../tools/), with 12SE1 replays and audits in [`tools/parity/`](../tools/parity/README.md); the rest of the original 26 are kept in the development archive and available upon request.
2. **1st- and 2nd-Order AD Parity**: Every module verifies `jax.grad`, `jax.jvp`, and higher-order `jvp(jvp)` / `jvp(grad)` against centered finite differences, including degenerate edge cases (zero concentrations, nighttime zero photolysis, dry/cloud-free cells) for zero-NaN gradients.
3. **Physics Invariants**: Exact mass conservation (closed-domain transport, aerosol condensation/evaporation, aqueous scavenging) and well-mixed uniformity preservation.

### End-to-End 48h `12SE1` Benchmark Summary

On the official EPA 48-hour Southeast US `12SE1` benchmark (archived `v1.0.0` run with `ROS3`, before the per-step `BEIS4`/`STAGE`, photolysis aerosol optics and marine DMS updates; see the provenance note in [`EVALUATION_12SE1.md`](EVALUATION_12SE1.md); `35 × 80 × 100` = `280,000` cells at `12 km`, `2022-07-01` to `2022-07-03`, CMAQ-compatible marine `CALCM8` (then `cmaq_m8_compat`; now always on) and `sfc_hono: true`), `cmaq-jax` achieves `0` non-finite values with:
- Surface `O3`: `NMB = +1.52%`, `NME = 1.62%`, `R² = 0.9969`
- Surface `NO2`: `NMB = -1.75%`, `NME = 2.80%`, `R² = 0.9980`
- Surface `PM25_TOT`: `NMB = +0.94%`, `NME = 2.46%`, `R² = 0.9905`
- Surface `PM10_TOT`: `NMB = -1.34%`, `NME = 2.16%`, `R² = 0.9985`
- Aloft 3D `O3` (hour 48): `NMB = +0.43%`, `NME = 0.56%`, `R² = 1.0000`
- **NVIDIA H100 NVL (`fp64`):** `28.1 s/hr` warm (`28.6 min` total, `11.32 GB` peak VRAM).

See the full parity table, figures, and JSON summaries in [docs/EVALUATION_12SE1.md](EVALUATION_12SE1.md), and the end-to-end workflow and option reference in [docs/USER_GUIDE.md](USER_GUIDE.md).

---

## 5. Mechanism Coverage & Roadmap

| Mechanism | Gas + ROS3 + AD | Photolysis (`CSQY`) | `STAGE` Dry Dep | `BEIS4` Biogenics | Full 3D Coupled Aerosols (`AERO7`/`HETCHEM`/`CLDPROC`/`AELMO`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`cb6r5_ae7_aq`** | Bundled & Verified | Bundled & Verified | Bundled & Verified | Bundled & Verified | **Fully Supported** |
| **`cracmm2`** | Bundled & Verified | Bundled & Verified | Bundled & Verified | Bundled & Verified | **Fully Supported** (1st/2nd-order AD & HVP verified) |
| **`cracmm3`** | Bundled & Verified | Bundled & Verified | Bundled & Verified | Bundled & Verified | **Fully Supported** (1st/2nd-order AD verified) |
| **`cb6r5m_ae7_aq`** | Parser/Gas verified (via [USEPA/CMAQ](https://github.com/USEPA/CMAQ)) | Ready | Ready | Ready | Gas-only (marine halogen hetchem/aero mapping planned) |

---

## 6. Calibration, Compatibility Defaults & Workflow Validation

- **ISORROPIA II and CMAQ v6.0:** ISORROPIA II's `CALCM8` sequential sodium allocation is always used, as in CMAQ v6.0 and GEOS-Chem. `isorropia_sulfate_poor: cmaq` (default) reproduces CMAQ v6.0's forward `CALCO7` in sulfate-poor subcase O7 (`isofwd.f` L7285–7520); `exact` solves the exact simultaneous equilibrium there instead. For the reverse mode, `isorropia_reverse_bugfix` (default `false`, reproducing CMAQ v6.0) fixes the coarse-mode reverse-mode bug described above. Checked against CMAQ v6.0 ISORROPIA compiled with gfortran (400 charge-balanced coarse-mode cases at 298.15 K and whole-percent RH): with the default, median gas-phase differences from the unpatched Fortran are 1–8%; with the fix, 1–2% from a Fortran build with the bug fixed. Strongly acidic, sulfate-dominated coarse particles show larger differences in both settings, from the different activity-coefficient iteration (Fortran stops after 4 sweeps and uses tabulated values). *(Archived `v1.0.0` `12SE1` parity tables in [`docs/EVALUATION_12SE1.md`](EVALUATION_12SE1.md) and `docs/results/eval_summary*.json` were produced with the reverse-mode bug fixed, i.e. `isorropia_reverse_bugfix: true`.)*
- **Sensitivity mode defaults:** Production sensitivity modes (`adjoint`, `ddm`, `hddm`, `hvp`) default to `aqchem_smooth_ph: auto` (smooth coupled cloud-pH root) and `volinorg_stop_grad_coarse_rev: auto` (stopping gradients through coarse-mode reverse ISORROPIA `h_plus`/`gas` for multi-hour stability while leaving forward outputs bit-identical). Bounded static substep budgets are used by default, with optional fixed `*_n_substeps` overrides in `advanced:` for jump-free differentiation across CFL thresholds.
- **YAML-driven workflow, restarts & validation:** All workflow scripts (`scripts/preprocess_cmaq.py`, `scripts/run_12se1_gpu.py`, `scripts/evaluate_12se1.py`, `scripts/verify_12se1_sensitivities.py`) take a single YAML/JSON configuration file (either separate per-stage YAMLs like [`configs/preprocess_12se1.yaml`](../configs/preprocess_12se1.yaml) + [`configs/run_12se1.yaml`](../configs/run_12se1.yaml), or a unified multi-stage YAML like [`configs/12se1_cmaq_v6.0_benchmark_parity.yaml`](../configs/12se1_cmaq_v6.0_benchmark_parity.yaml)).
  - Preprocessing mirrors EPA CMAQ `run_cctm.csh` `NEW_START`: `restart.icon`, `restart.cgrid`, `restart.cmaq_restart_dir`, and `restart.continue_from` are strictly mutually exclusive (stray `CCTM_CGRID` files are ignored on new starts, and `beis_soilinp`/`media_conc` are strictly optional).
  - `scripts/export_netcdf.py --cgrid [--media-conc-out]` exports IOAPI `CCTM_CGRID`/`CCTM_MEDIA_CONC` NetCDFs, and `run.restart.resume_from` accepts a prior run directory (auto-selecting the latest `restart_hour_*.npz` and auto-inferring `start_hour`), a specific `.npz` (same-bundle or timestamp-verified cross-bundle), or an EPA `CCTM_CGRID*.nc`.
  - `HourlyBundleLoader`, disk checkpoint resume (`checkpoint_meta.json`), and `scripts/evaluate_12se1.py` enforce strict metadata, grid-shape, and non-finite validation.
- **Hardware auto-chunking:** `advanced:` chunking and rematerialization options default to `auto`, using a continuous single-device memory-budget model with balanced `jax.lax.scan` tightening (`src/cmaq_jax/hardware.py`) to minimize padding waste across GPUs (T4/L4/A100/H100/H200/B200) and CPU.

---

## 7. Observation Operators & Observation Cost (`src/cmaq_jax/obs/`)

Observation operators map model outputs (`HourlyStepOutput`) to surface-monitor and satellite-retrieval spaces via precomputed, static-shaped sparse operators (`ObsBatch`, padded to uniform `(n_obs_max, n_nnz_max)` per product across all hours so GPU JIT kernels compile once). Observation arrays are constants wrapped in `jax.lax.stop_gradient` so gradients flow strictly with respect to model fields.

### Operator Equations (Phases 1 & 2: P1–P6)

- **Horizontal projection (`obs/grid_map.py`):** Spherical Lambert Conformal Conic (`GDTYP=2`, $R = 6{,}370{,}000\;\text{m}$) implemented in pure NumPy. Surface monitors and CrIS soundings use nearest-cell or 4-cell bilinear weights (excluding `boundary_cells`, default `3`). Satellite footprints project pixel corners into grid coordinates and integrate cell-overlap fractions on an $n \times n$ bilinear-quad lattice (default $n=5$) weighted by the exact bilinear Jacobian $|\det J(u, v)|$, with optional cell-level super-observations (`superobs: true`).
- **Model air columns & vertical mapping (`obs/vertical.py`):** Layer air mass $m_l = \rho_l (z_{f,l} - z_{f,l-1})\;[\text{kg m}^{-2}]$ (fallback/cross-check via `DENSA_J * |diff(x3face)| * msfx2`), integrated hydrostatically downward from `vgtop` ($g = 9.80622\;\text{m s}^{-2}$, including water vapor `h2o_ppmv` for total moist pressure edges) to obtain interface pressures. Because CMAQ/WRF `aconc` in `ppmV` is per mole of dry air, model partial columns are $c_l = x_l\,[\text{ppmV}] \times 10^{-6}\, m_l / M_{\text{air}}$ with dry $m_l$ and $M_{\text{air}} = 0.0289644\;\text{kg mol}^{-1}$. Model layers map conservatively onto retrieval hybrid-pressure layers $p = a + b\,p_s$ via a pressure-overlap matrix $P$ (default `surface_handling: stretch`, or `clip`); TROPOMI HCHO midpoint hybrid coefficients `(1, 34)` are inverted to `(34, 2)` interface pairs via `tm5_midpoint_to_edges`.
- **P1 Surface AQS (`obs/readers/aqs.py`):** Gases (O3, NO2, CO, SO2) map layer-0 `aconc` via $h = 10^3 \sum_c w_c\,\text{aconc}[0, j_c, i_c, s]\;[\text{ppbV}]$ (converting AQS ppm inputs to ppbV, averaging collocated POCs per site-hour, and dropping values below `-abs_floor`; surface NO2 monitor $\text{NO}_z$ interference is left unmodeled). PM2.5 maps `compute_pm25(aero_table, aero_aconc[0])` $[\mu\text{g m}^{-3}]$.
- **P2 TROPOMI NO2 (`obs/readers/tropomi.py`, S5P NO2 PUM `S5P-KNMI-L2-0021-MA` §8.6):** Tropospheric averaging kernel $A_{\text{trop}, l} = A_l \cdot (M / M_{\text{trop}})$ for $0 \le l \le l_{\text{TM5, tp}}$ (0-based inclusive) and $0$ above; model equivalent $N_{v,\text{trop}}^{\text{model}} = \sum_{l=0}^{l_{\text{tp}}} A_{\text{trop}, l}\,(P c)_l\;[\text{mol m}^{-2}]$, assembled into COO weights $w = (\sum_r A_{\text{trop}, r}\,P_{r,k})\,\text{frac}_{\text{cell}}\,m_k \times 10^{-6} / M_{\text{air}}$ and evaluated on GPU via `jax.ops.segment_sum`.
- **P3 TROPOMI HCHO (`obs/readers/tropomi.py`, S5P HCHO PUM `S5P-L2-DLR-PUM-400F` / Rodgers & Connor 2003 / Vigouroux et al. 2020):** Model equivalent $N_{v,\text{trop}}^{\text{model}} = \sum_{l=0}^{l_{\text{tp}}} (1 - A_l)\, c_{a,l} + \sum_{l=0}^{l_{\text{tp}}} A_l\, (P c)_l\;[\text{mol m}^{-2}]$ on CMAQ `FORM`, with the a-priori smoothing term stored in `ObsBatch.offset` (and averaged by `superob_linear_rows`).
- **P4 NASA TROPESS CrIS NH3 V1 (`obs/readers/cris.py`, `obs/operators.py:apply_cris_log`):** Nonlinear log-space optimal-estimation operator $\ln \hat{\mathbf{x}} = \ln \mathbf{x}_a + \mathbf{A}(\ln(\max(\mathbf{L} \mathbf{x}_{\text{model}}, \epsilon)) - \ln \mathbf{x}_a)$ on 15 retrieval pressure levels (using `NH3` from `nr_aconc` or `aconc` converted to dry-air VMR with floor $\epsilon = 10^{-15}\;\text{mol/mol} = 10^{-6}\;\text{ppbV}$), reduced to a scalar natural-log RVMR via normalized positive AK row sums $\mathbf{w}$ with error $\sigma = \max(\sigma_{\text{floor}}, \sqrt{\mathbf{w}^T \mathbf{S}_{\text{obs}} \mathbf{w} + r_{\text{repr}}^2})\;[\ln(\text{VMR})]$ (defaults: `daytime_only: true`, `evaluate_only: true` due to large/non-PSD TROPESS `observation_error` variances).
- **P5 NASA VIIRS Deep Blue 550 nm AOD (`obs/readers/aod.py`, `obs/operators.py:apply_aod`):** 2D swath footprint operator $\tau_{550,p}^{\text{model}} = \sum_{(j,i)} f_{p,j,i}\,\text{aod\_550}[j,i]\;[1]$ with swath-lattice pixel corners and merged land/ocean expected uncertainty; `observations.return_aod_550: true` (or loading any `aod` product) ensures `HourlyStepOutput.aod_550` is populated even if `phot_aero_optics: false` without altering forward physics.
- **P6 NASA TEMPO L2 NO2 & HCHO (`obs/readers/tempo.py`, synthetic-only):** Linear scattering-weight operator $N_{v,\text{trop}}^{\text{model}} = \sum_{p_{\text{mid},l} \ge p_{\text{tp}}} (SW_l / \text{AMF}_{\text{trop}})\,(P c)_l\;[\text{mol m}^{-2}]$ (converting `molecules/cm^2` to `mol m^-2` via $10^4 / N_A$).

### Hourly-Mean vs. Instantaneous Time Matching

- **Surface AQS:** Hour-beginning Local Standard Time stamps convert to UTC via the site GMT offset (e.g., `14:00 LST` at `GMT-5` maps to `19:00 UTC`) and match the model hour covering $[t_h, t_h + 3600\;\text{s})$ UTC (`aconc`).
- **Satellites (v1):** Each pixel's UTC timestamp maps to model hour $\lfloor (t - t_0) / 3600\;\text{s} \rfloor$ and compares against that hour's trapezoid-averaged `aconc` rather than an instantaneous state interpolated to the overpass second (recorded explicitly in `obs_bundle/MANIFEST.txt` and `resolved_config.json`). Instantaneous overpass interpolation is deferred to a later phase.

### Observation Cost & Error Model (`obs/cost.py`)

$$J_{\text{obs}} = \sum_{h} \sum_{p \notin \text{eval\_only}} w_p \cdot \frac{1}{2} \sum_{i} \text{mask}_{p,i} \left(\frac{h_{p,i} - y_{p,i}}{\sigma_{p,i}}\right)^2$$

with diagonal observation error $\mathbf{R}$ (products with `evaluate_only: true` are included in forward `obs_equiv/` and `obs_summary.json` diagnostics but excluded from $J_{\text{obs}}$ and adjoint gradients):
- **Surface:** $\sigma = \max(\sigma_{\text{floor}},\, r_{\text{rel}} |y|)$ (default $r_{\text{rel}} = 0.1$; species floors: O3 `2 ppb`, NO2 `1 ppb`, CO `20 ppb`, SO2 `0.5 ppb`, PM2.5 `1 µg m⁻³`).
- **Satellite:** $\sigma = \max\bigl(\sigma_{\text{floor}},\; \sqrt{\sigma_{\text{prec}}^2 + (r_{\text{repr}}\, y)^2}\bigr)$ (default $r_{\text{repr}} = 0.1$; configurable `error.abs_floor` defaults: `0.03` for AOD, `2e-5 mol m^-2` for HCHO, `3e-6 mol m^-2` for NO2). For a super-observation of $n$ pixels, $\sigma = \max\bigl(\sigma_{\text{floor}},\; \sqrt{\overline{\sigma_{\text{prec}}^2}/n + (r_{\text{repr}}\, \bar{y})^2}\bigr)$ so random retrieval precision averages down as $1/n$ while representation error and the absolute floor do not.
