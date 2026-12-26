# CMAQ-JAX Project Overview & EPA CMAQ v6.0 Module Parity

This document provides a high-level overview of **CMAQ-JAX (`cmaq-jax`)** compared against official **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`CCTM/src`), followed by a complete folder-by-folder parity table covering all **33 top-level directories** in [`USEPA/CMAQ/CCTM/src`](https://github.com/USEPA/CMAQ/tree/main/CCTM/src).

---

## 1. High-Level Overview vs. EPA CMAQ v6.0

**CMAQ-JAX** is an end-to-end differentiable 3D atmospheric chemical transport model written in Python/JAX that ports the core science stack of **[U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ)** (`sciproc.F`) to run on NVIDIA GPUs, workstations, Google Colab, and CPU.

### Key Architectural Comparisons

| Dimension | [EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) (Fortran) | CMAQ-JAX (`cmaq-jax`) |
| :--- | :--- | :--- |
| **Language & Runtime** | Fortran 90/77 + MPI (`PARIO`, `STENEX`, `par`) + I/O API NetCDF | Python/JAX (`XLA` JIT on NVIDIA GPU / CPU) |
| **Execution Model** | Multi-node CPU MPI domain decomposition | Single-GPU / CPU vectorized arrays (`(nz, ny, nx, n_spc)`), with chunking & host/disk-offloaded checkpointing (multi-GPU sharding planned) |
| **Sensitivity Analysis** | Hand-coded forward sensitivity (`ddm3d`) or separate external adjoint | Native, exact end-to-end JAX AD: 1st-order **DDM** (`jvp`) & **Adjoint** (`vjp`), plus 2nd-order **HDDM** (`jvp(jvp)`) & **HVP** (`jvp(grad)`) |
| **Chemical Mechanisms** | 12+ mechanisms (`cb6r5*`, `cracmm2/3*`, `saprc07*`, `trac0/1`) | `cb6r5_ae7_aq`, `cracmm2`, and `cracmm3` bundled & 3D-verified |
| **Gas-Phase Solver** | `EBI` (default, mechanism-specific), `ROS3`, `SMVGEAR` | Mechanism-agnostic `ROS3` (default) with zero-scatter DAG+Schur Markowitz sparse LU and implicit sparse-LU adjoint; CMAQ v6.0 `EBI` for `cb6r5_ae7_aq` (`chem_solver: ebi`, forward-only, used for EPA parity runs) |
| **Time Stepping** | CFL-adaptive `ADVSTEP` | Fixed sync step (default `300 s`, 12 steps/hr) with bounded/static CFL substeps for `O(1)` XLA compilation |
| **Precision** | Mostly `float32` (`REAL`) | `float64` default (`precision: fp64`), plus opt-in operator-stratified `precision: mixed` (Tier-1 transport in `float32`, stiff physics & accumulators in `float64`) |
| **I/O Pipeline** | Online Fortran I/O API (`cio`) reading/writing NetCDF directly | Offline CPU preprocessor (`preprocess_cmaq.py` / `preprocess_12se1.py`) converts EPA I/O API NetCDFs + inline emissions into compact hourly `.npz` bundles; `export_netcdf.py` writes CF-1.8 NetCDFs |
| **Online vs. Precomputed Emissions** | All emissions (`DESID`, `BEIS4`, `PT3D`, `SSEMIS`, `LTNG`, `WBDUST`) run online | Hourly emissions are precomputed into `.npz` bundles (using Fortran-verified JAX modules) to keep GPU steps lean and expose clean emission scaling controls for AD; `STAGE` aero and gas `Vd` (plus the stomatal HCHO bidi flux), `BEIS4` BVOCs, `ABFLUX` `NH3` bidi, and optional `CTM_SFC_HONO` run online every sync step at the step midpoint from time-interpolated met, as CMAQ does (`beis4_per_step`, `stage_gas_per_step`) |

### Current Verification Status

- **Module-Level Fortran Parity:** Every ported science module was verified during development against untouched [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) Fortran routines via standalone `gfortran` harnesses, backed by automated 1st/2nd-order AD vs. finite-difference and mass-conservation/uniformity tests in [`tests/`](../tests/). Harnesses for `EBI`, `AEROPROC`, `CLDPROC`, `PT3D`/`HRNO`/`LTNG` and photolysis aerosol optics are in [`tools/*_harness/`](../tools/); the remaining ones from the original 26 are kept in the development archive and available upon request.
- **48-Hour `12SE1` 3D Benchmark (archived `v1.0.0` run, `ROS3`; see the provenance note in [`EVALUATION_12SE1.md`](EVALUATION_12SE1.md)) (`cb6r5_ae7_aq`, `35 × 80 × 100` cells, CMAQ-compatible marine `CALCM8` (then `cmaq_m8_compat`; now always on) and `sfc_hono: true`):** `0` non-finite values across all 48 hours; surface `O3` `NMB = +1.52%` (`R² = 0.9969`), surface `NO2` `NMB = -1.75%` (`R² = 0.9980`), surface `PM25_TOT` `NMB = +0.94%` (`R² = 0.9905`), surface `PM10_TOT` `NMB = -1.34%` (`R² = 0.9985`), aloft 3D `O3` `NMB = +0.43%` (`R² = 1.0000`). Runs at **`28.1 s/hr`** warm `fp64` on NVIDIA H100 NVL (`11.3 GB` VRAM). See [`EVALUATION_12SE1.md`](EVALUATION_12SE1.md) for full tables and figures.
- **Current speed (v1.1):** `17.0 s/hr` with `EBI` and `29.6 s/hr` with `ROS3` on one A100 40 GB (`fp64`). See [Current Speed](EVALUATION_12SE1.md#current-speed-v11).
- **In Progress:** Regenerating the 12SE1 parity tables with the current physics (CMAQ's `EBI` solver, per-step `BEIS4`/`STAGE`, photolysis aerosol optics, marine DMS, `CHECK_AERO_ICBC`) via [`runs/h200/`](../runs/h200/README.md), with 3D `CGRID` audits from [`tools/parity/`](../tools/parity/README.md).
- **Ongoing Work:** Multi-season (e.g., winter nitrate), multi-week, additional domain, broader `CRACMM2`/`CRACMM3` benchmark, and multi-GPU HPC testing.

---

## 2. Complete Folder-by-Folder Parity Table (`CCTM/src` vs. CMAQ-JAX)

All **33 top-level folders** in [`USEPA/CMAQ/CCTM/src`](https://github.com/USEPA/CMAQ/tree/main/CCTM/src) are listed alphabetically below.

**Status Legend:**
- **Implemented** — Core CMAQ v6.0 functionality ported and Fortran-verified in JAX.
- **Partial** — Primary variant(s) implemented; secondary variants or options omitted.
- **Replaced** — Functionality superseded by native JAX AD, Python config, or `.npz`/NetCDF4 I/O.
- **Not Needed** — Fortran/MPI/coupling infrastructure required for CMAQ, not needed in CMAQ-JAX.
- **Not Implemented** — Optional CMAQ science/diagnostic module not currently in CMAQ-JAX.

| CMAQ v6.0 Folder (`CCTM/src/`) | Status | CMAQ-JAX File(s) | Succinct Parity Notes |
| :--- | :--- | :--- | :--- |
| **`ICL`** | Not Needed | — | Fortran compile-time `INCLUDE` headers (`fixed/`); not needed in Python/JAX (constants live in `config.py`, `aero_data.py`, `aq_data.py`, `phot_data.py`). |
| **`MECHS`** | Partial | [`src/cmaq_jax/data/MECHS/`](../src/cmaq_jax/data/MECHS/), [`mechparse/`](../src/cmaq_jax/mechparse/), [`mechanisms.py`](../src/cmaq_jax/mechanisms.py) | `cb6r5_ae7_aq`, `cracmm2`, and `cracmm3` bundled & 3D-verified; `saprc07*`, `cb6r5hap*`, `aqkmt2`, `cracmm3haps/m`, `trac0/1` not bundled. |
| **`PARIO`** | Not Needed | — | Not needed in CMAQ-JAX; MPI parallel I/O API layer required for Fortran CMAQ. |
| **`STENEX`** | Not Needed | — | Not needed in single-device CMAQ-JAX; MPI stencil halo-exchange library (`se/`, `noop/`) required for Fortran CMAQ. |
| **`aero`** | Implemented | [`aero.py`](../src/cmaq_jax/aero.py), [`aero_data.py`](../src/cmaq_jax/aero_data.py), [`getpar.py`](../src/cmaq_jax/getpar.py), [`hetchem.py`](../src/cmaq_jax/hetchem.py), [`isorropia.py`](../src/cmaq_jax/isorropia.py), [`volinorg.py`](../src/cmaq_jax/volinorg.py), [`soa.py`](../src/cmaq_jax/soa.py), [`microphysics.py`](../src/cmaq_jax/microphysics.py), [`grav_setl.py`](../src/cmaq_jax/grav_setl.py) | Full `aero7` & `cracmm` modal aerosol microphysics, `ISORROPIA II`, `VOLINORG`, `ORGAER`/`SOA`, `HETCHEM`, `GRAV_SETL`, and the `CHECK_AERO_ICBC` IC/BC size-distribution check; legacy `aero6` not implemented. |
| **`biog`** | Partial | [`beis4.py`](../src/cmaq_jax/beis4.py), [`data/biog/beis4/`](../src/cmaq_jax/data/biog/beis4/) | `beis4` + `HRNO` soil NO implemented & Fortran-verified; BEIS4 BVOCs evaluated every sync step at the step midpoint like CMAQ `GET_BEIS` (`Met3D.beis_met`), soil NO hourly in `.npz`; `megan3` not implemented. |
| **`cio`** | Replaced | [`io_cmaq.py`](../src/cmaq_jax/io_cmaq.py), [`scripts/preprocess_cmaq.py`](../scripts/preprocess_cmaq.py), [`scripts/preprocess_12se1.py`](../scripts/preprocess_12se1.py) | Fortran centralized I/O API module replaced by Python `netCDF4` reader and hourly `.npz` preprocessing pipeline. |
| **`cloud`** | Implemented | [`cldproc.py`](../src/cmaq_jax/cldproc.py), [`aqchem.py`](../src/cmaq_jax/aqchem.py), [`aq_data.py`](../src/cmaq_jax/aq_data.py), [`data/cloud/`](../src/cmaq_jax/data/cloud/) | `acm_ae7` & `acm_cracmm` (`RESCLD`, `CONVCLD_ACM`, `AQCHEM` + smooth-pH AD branch) implemented; `acm_ae6` and `acm_ae7_kmt2` not implemented. |
| **`couple`** | Implemented | [`driver_3d.py`](../src/cmaq_jax/driver_3d.py) | `gencoor_wrf_cons` density-Jacobian (`rhoj`) coupling/decoupling implemented inline in `driver_3d.py`; `gencoor_local_cons` not implemented. |
| **`ddm3d`** | Replaced | [`driver_3d.py`](../src/cmaq_jax/driver_3d.py), [`scripts/run_12se1_gpu.py`](../scripts/run_12se1_gpu.py), [`scripts/verify_12se1_sensitivities.py`](../scripts/verify_12se1_sensitivities.py) | Hand-coded DDM3D replaced and extended by native JAX AD: 1st-order `DDM`/`Adjoint` and 2nd-order `HDDM`/`HVP`. |
| **`depv`** | Implemented | [`m3dry.py`](../src/cmaq_jax/m3dry.py), [`stage.py`](../src/cmaq_jax/stage.py), [`aero_depv.py`](../src/cmaq_jax/aero_depv.py), [`data/depv/`](../src/cmaq_jax/data/depv/) | `m3dry`, `stage` (gas `Vd` and HCHO bidi per sync step like CMAQ `GET_DEPV`, with online Emerson 2020 aerosol `Vd`), and `ABFLUX` EPIC `NH3` bidirectional exchange implemented; `HG_BIDI` and `MOSAIC` diagnostics omitted. |
| **`diag`** | Not Implemented | — | Optional vertical-profile station extraction (`vertext_module.F`); omitted (extractable post-hoc from 3D `.npz`/NetCDF). |
| **`driver`** | Implemented | [`driver_3d.py`](../src/cmaq_jax/driver_3d.py), [`aelmo.py`](../src/cmaq_jax/aelmo.py), [`state.py`](../src/cmaq_jax/state.py), [`config.py`](../src/cmaq_jax/config.py), [`scripts/run_12se1_gpu.py`](../scripts/run_12se1_gpu.py), [`scripts/export_netcdf.py`](../scripts/export_netcdf.py) | Implements `sciproc.F` (sequential & Strang), `ELMO`/`AELMO`, `HVELOC`, and outputs/restarts; uses fixed `dt_sec` instead of CFL-adaptive `advstep.F`. |
| **`emis`** | Implemented | [`io_cmaq.py`](../src/cmaq_jax/io_cmaq.py), [`pt3d.py`](../src/cmaq_jax/pt3d.py), [`mgemis.py`](../src/cmaq_jax/mgemis.py), [`ssemis.py`](../src/cmaq_jax/ssemis.py), [`ltng.py`](../src/cmaq_jax/ltng.py), [`wbdust.py`](../src/cmaq_jax/wbdust.py) | `DESID`, `PT3D`, `SSEMIS`, `LTNG`, `DUST_EMIS`/`WBDUST`, and `MGEMIS` marine DMS ([`mgemis.py`](../src/cmaq_jax/mgemis.py)) implemented & Fortran-verified (precomputed into `.npz`); `MGEMIS` marine halogen emissions (used only by `cb6r5m`) not implemented. |
| **`gas`** | Implemented | [`solvers/ros3.py`](../src/cmaq_jax/solvers/ros3.py), [`solvers/sparse_lu.py`](../src/cmaq_jax/solvers/sparse_lu.py), [`solvers/ebi_cb6r5.py`](../src/cmaq_jax/solvers/ebi_cb6r5.py), [`rates.py`](../src/cmaq_jax/rates.py), [`kinetics.py`](../src/cmaq_jax/kinetics.py), [`box.py`](../src/cmaq_jax/box.py) | Mechanism-agnostic `ros3` with DAG+Schur Markowitz sparse LU and implicit AD; `ebi_cb6r5_ae7_aq` ported and Fortran-verified (forward-only, `chem_solver: ebi`); other `ebi_*` and `smvgear` not implemented. |
| **`grid`** | Implemented | [`state.py`](../src/cmaq_jax/state.py), [`io_cmaq.py`](../src/cmaq_jax/io_cmaq.py) | `cartesian` grid geometry, sigma-pressure vertical layers, Lambert Conformal & `LATGRD3` Lat-Lon projection support. |
| **`hadv`** | Implemented | [`hadv.py`](../src/cmaq_jax/hadv.py), [`ppm.py`](../src/cmaq_jax/ppm.py) | 3D `ppm` horizontal advection with persistent per-layer X/Y sweep alternation (`xy_first`) and Fortran parity. |
| **`hdiff`** | Implemented | [`hdiff.py`](../src/cmaq_jax/hdiff.py) | `multiscale` Smagorinsky horizontal diffusion with bounded CFL substepping and Fortran parity. |
| **`init`** | Implemented | [`io_cmaq.py`](../src/cmaq_jax/io_cmaq.py), [`state.py`](../src/cmaq_jax/state.py), [`scripts/preprocess_cmaq.py`](../scripts/preprocess_cmaq.py) | `ICON`/`BCON` loading, species mapping, initial state setup, and restart/output initialization. |
| **`isam`** | Not Implemented | — | Integrated Source Apportionment Method (tagged tracers) not implemented; receptor attribution uses JAX Adjoint/DDM instead. |
| **`par`** | Not Needed | — | Not needed in single-device CMAQ-JAX; MPI communicator/process wrappers (`mpi/`, `par_noop/`) required for Fortran CMAQ. |
| **`phot`** | Implemented | [`phot.py`](../src/cmaq_jax/phot.py), [`phot_data.py`](../src/cmaq_jax/phot_data.py), [`photolysis.py`](../src/cmaq_jax/photolysis.py), [`aero_optics.py`](../src/cmaq_jax/aero_optics.py), [`data/phot/inline/`](../src/cmaq_jax/data/phot/inline/) | Full `inline` two-stream radiative transfer (`CSQY_DATA`, `PHOT_OPTICS.dat`, OMI, `QR`/`QS`/`QG` cloud optics, `USE_ACM_CLOUD`, inline aerosol optical properties `GET_AERO_DATA` + `FAST_OPTICS` via `phot_aero_optics: true`); legacy `table` mode omitted. |
| **`plrise`** | Implemented | [`pt3d.py`](../src/cmaq_jax/pt3d.py) | `smoke` Briggs stack & fire plume rise (`plmris`, `preplm`, `plsprd`) implemented & Fortran-verified inside `pt3d.py`. |
| **`procan`** | Not Implemented | — | Process Analysis (`pa`: IPR/IRR process and reaction rate budgets) not implemented. |
| **`pv_o3`** | Implemented | [`pvo3.py`](../src/cmaq_jax/pvo3.py) | Upper-tropospheric potential-vorticity stratospheric `O3` scaling (`pvo3.F`) implemented & Fortran-verified. |
| **`reactive_tracers`** | Not Implemented | — | Optional air-toxics/HAP first-order degradation (`DEGRADE_*`); not implemented. |
| **`spcs`** | Implemented | [`mechparse/`](../src/cmaq_jax/mechparse/), [`mechanisms.py`](../src/cmaq_jax/mechanisms.py), [`state.py`](../src/cmaq_jax/state.py), [`aero_data.py`](../src/cmaq_jax/aero_data.py) | Dynamic `GC`/`AE`/`NR`/`TR` species table parsing (`cgrid_spcs_nml` equivalent) into unified `CGRID` indices. |
| **`stm`** | Not Implemented | — | Optional Sulfur Tracking Model (`STM_MODULE.F`) diagnostic; not implemented. |
| **`twoway`** | Not Implemented | — | Online WRF-CMAQ two-way coupling and RRTMG aerosol optical feedback; out of scope (offline met only). |
| **`unified_coupler`** | Not Needed | — | Not needed in standalone CMAQ-JAX; NUOPC/ESMF coupler interface required only for coupled Earth-system builds in Fortran CMAQ. |
| **`util`** | Replaced | [`config.py`](../src/cmaq_jax/config.py), [`_cmaq_data.py`](../src/cmaq_jax/_cmaq_data.py) | Fortran runtime env-var, I/O API, and logging utilities replaced by YAML/JSON `config.py` and Python stdlib. |
| **`vadv`** | Implemented | [`zadv.py`](../src/cmaq_jax/zadv.py), [`ppm.py`](../src/cmaq_jax/ppm.py) | `wrf_cons` mass-consistent vertical advection implemented & Fortran-verified; `local_cons` variant not implemented. |
| **`vdiff`** | Implemented | [`vdiff.py`](../src/cmaq_jax/vdiff.py), [`eddyx.py`](../src/cmaq_jax/eddyx.py), [`grav_setl.py`](../src/cmaq_jax/grav_setl.py), [`aero_depv.py`](../src/cmaq_jax/aero_depv.py), [`data/vdiff/acm2/`](../src/cmaq_jax/data/vdiff/acm2/) | Full `acm2` vertical diffusion, `eddyx` `Kz`, `STAGE`/`M3Dry` + `ABFLUX` surface coupling, optional `CTM_SFC_HONO`, and aerosol gravitational settling. |

---

## 3. Summary Breakdown (33 `CCTM/src` Folders)

- **Implemented (17):** `aero`, `cloud`, `couple`, `depv`, `driver`, `emis`, `gas`, `grid`, `hadv`, `hdiff`, `init`, `phot`, `plrise`, `pv_o3`, `spcs`, `vadv`, `vdiff`
- **Partial (2):** `MECHS` (3 primary mechanisms bundled), `biog` (`BEIS4` implemented, `MEGAN3` omitted)
- **Replaced by JAX / Python (3):** `cio`, `ddm3d`, `util`
- **Not Needed in CMAQ-JAX (5):** `ICL`, `PARIO`, `STENEX`, `par`, `unified_coupler`
- **Not Implemented (6):** `diag`, `isam`, `procan`, `reactive_tracers`, `stm`, `twoway`

For deeper numerical details and exact benchmark tables, see [`TECHNICAL_DETAILS.md`](TECHNICAL_DETAILS.md) and [`EVALUATION_12SE1.md`](EVALUATION_12SE1.md).
