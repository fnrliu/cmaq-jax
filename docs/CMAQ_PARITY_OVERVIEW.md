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
| **I/O Pipeline** | Online Fortran I/O API (`cio`) reading/writing NetCDF directly | Offline CPU preprocessor (`preprocess_cmaq.py`) converts EPA I/O API NetCDFs + inline emissions into compact hourly `.npz` bundles; `export_netcdf.py` writes CF-1.8 NetCDFs |
| **Online vs. Precomputed Emissions** | All emissions (`DESID`, `BEIS4`, `PT3D`, `SSEMIS`, `LTNG`, `WBDUST`) run online | Hourly emissions are precomputed into `.npz` bundles (using Fortran-verified JAX modules) to keep GPU steps lean and expose clean emission scaling controls for AD; `STAGE` aero and gas `Vd` (plus the stomatal HCHO bidi flux), `BEIS4` BVOCs, `ABFLUX` `NH3` bidi, and optional `CTM_SFC_HONO` run online every sync step at the step midpoint from time-interpolated met, as CMAQ does (`beis4_per_step`, `stage_gas_per_step`) |

### Current Verification Status

- **Module-Level Fortran Parity:** Every ported science module was verified during development against untouched [U.S. EPA CMAQ v6.0](https://github.com/USEPA/CMAQ) Fortran routines via standalone `gfortran` harnesses, backed by automated 1st/2nd-order AD vs. finite-difference and mass-conservation/uniformity tests in [`tests/`](../tests/). Harnesses for `EBI`, `AEROPROC`, `CLDPROC`, `PT3D`/`HRNO`/`LTNG` and photolysis aerosol optics are in [`tools/*_harness/`](../tools/); the remaining ones from the original 26 are kept in the development archive and available upon request.
- **48-Hour `12SE1` Benchmark (v1.1.1, `EBI`, `fp64`):** surface `O3` `NMB = +0.08%` (`R² = 1.0000`), `NO2` `NMB = -0.06%` (`R² = 0.9999`), `HNO3` `NMB = +0.26%` (`R² = 0.9999`), `PM25_TOT` `NMB = +0.01%` (`R² = 1.0000`), `PM25_NO3` `NMB = +0.09%` (`R² = 0.9998`), `PM25_NH4` `NMB = -0.24%` (`R² = 0.9995`), `PM10_TOT` `NMB = +0.01%` (`R² = 1.0000`), 3D `O3` at hour 48 `NMB = +0.04%` (`R² = 1.0000`). No non-finite values. See [`EVALUATION_12SE1.md`](EVALUATION_12SE1.md#48-hour-accuracy-v11).
- **Current speed (v1.1.1, 48-h `12SE1` forward, `fp64`):** `16.2 s/hr` with `EBI` on one A100 40 GB (`13.0 GB` peak); on one NVIDIA GH200, `9.56 s/hr` with `EBI` (`569 s` total, `13.96 GB` peak) and `17.85 s/hr` with `ROS3` (`963 s` total, `14.13 GB` peak). A 23-hour Atlanta `O3` `ROS3` adjoint (v1.1.1, one NVIDIA GH200) takes `6567 s` (`43.8 GB` peak) and matches central forward differences within `0.10%` (`NOx ±5%`) and `0.07%` (`ISOP ±10%`); a 2-hour daytime `ROS3` adjoint on one A100 80 GB uses `42.4 GB` peak and `465 s` per warm backward hour. See [Current Speed](EVALUATION_12SE1.md#current-speed-v11) and [Adjoint check](EVALUATION_12SE1.md#adjoint-check-v111).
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
| **`aero`** | Implemented | [`aero.py`](../src/cmaq_jax/aero.py), [`aero_data.py`](../src/cmaq_jax/aero_data.py), [`getpar.py`](../src/cmaq_jax/getpar.py), [`hetchem.py`](../src/cmaq_jax/hetchem.py), [`isorropia.py`](../src/cmaq_jax/isorropia.py), [`volinorg.py`](../src/cmaq_jax/volinorg.py), [`soa.py`](../src/cmaq_jax/soa.py), [`microphysics.py`](../src/cmaq_jax/microphysics.py), [`grav_setl.py`](../src/cmaq_jax/grav_setl.py) | Full `aero7` & `cracmm` modal aerosol microphysics, `ISORROPIA II` (with CMAQ v6.0 forward `CALCM8`/`CALCO7`/`CALCP13` and coarse-mode reverse `ISRP4R`/`CALC_H2O` parity defaults copied for parity rather than better physics: `isorropia_p13: cmaq`, `isorropia_reverse: cmaq`), `VOLINORG`, `ORGAER`/`SOA`, `HETCHEM`, `GRAV_SETL`, and the `CHECK_AERO_ICBC` IC/BC size-distribution check; legacy `aero6` not implemented. |
| **`biog`** | Partial | [`beis4.py`](../src/cmaq_jax/beis4.py), [`data/biog/beis4/`](../src/cmaq_jax/data/biog/beis4/) | `beis4` + `HRNO` soil NO implemented & Fortran-verified; BEIS4 BVOCs evaluated every sync step at the step midpoint like CMAQ `GET_BEIS` (`Met3D.beis_met`), soil NO hourly in `.npz`; `megan3` not implemented. |
| **`cio`** | Replaced | [`io_cmaq.py`](../src/cmaq_jax/io_cmaq.py), [`scripts/preprocess_cmaq.py`](../scripts/preprocess_cmaq.py) | Fortran centralized I/O API module replaced by Python `netCDF4` reader and hourly `.npz` preprocessing pipeline. |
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
| **`phot`** | Implemented | [`phot.py`](../src/cmaq_jax/phot.py), [`phot_data.py`](../src/cmaq_jax/phot_data.py), [`photolysis.py`](../src/cmaq_jax/photolysis.py), [`aero_optics.py`](../src/cmaq_jax/aero_optics.py), [`data/phot/inline/`](../src/cmaq_jax/data/phot/inline/) | Full `inline` two-stream radiative transfer (per-step `GETZEN2`, `PHOTOLYSIS_ALBEDO.F`, `o3totcol.f` daily-map timing, `SEAS_STRAT_O3_MIN.F`, `DENS * DENS_CONV`, `CSQY_DATA`, `CLOUD_OPTICS`, `USE_ACM_CLOUD`, `GET_AERO_DATA`/`FAST_OPTICS`); see subroutine-group breakdown in Section 2.1 below. Legacy `table` mode omitted. |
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
| **`vdiff`** | Implemented | [`vdiff.py`](../src/cmaq_jax/vdiff.py), [`eddyx.py`](../src/cmaq_jax/eddyx.py), [`grav_setl.py`](../src/cmaq_jax/grav_setl.py), [`aero_depv.py`](../src/cmaq_jax/aero_depv.py), [`data/vdiff/acm2/`](../src/cmaq_jax/data/vdiff/acm2/) | Full `acm2` vertical diffusion, per-step `eddyx` `Kz` (`kz_per_step`), `STAGE`/`M3Dry` + `ABFLUX` surface coupling, optional `CTM_SFC_HONO`, and aerosol gravitational settling. |

### 2.1 Detailed Breakdown of `phot/inline` Subroutine Groups

To prevent missing photolysis components from hiding behind a single folder-level status, every file/subroutine group in `USEPA/CMAQ/CCTM/src/phot/inline/` is tracked individually below:

| CMAQ `phot/inline/` File / Group | Status | CMAQ-JAX Implementation | Notes |
| :--- | :--- | :--- | :--- |
| **`phot.F`** (main driver, `BLKDENS = DENS * DENS_CONV`, clear/cloud blending) | Implemented | [`phot.py`](../src/cmaq_jax/phot.py) (`phot_3d_step`), [`driver_3d.py`](../src/cmaq_jax/driver_3d.py) (`_run_phot`) | Evaluates per sync step at midpoint with dry-air density `_get_airdens_3d * DENS_CONV`. |
| **`PHOT_MOD.F`** (`NEW_OPTICS`, `TWOSTREAM_S` two-stream radiative transfer) | Implemented | [`phot.py`](../src/cmaq_jax/phot.py) (`_two_stream_column`, `_new_optics_column`) | Full 7-band Eddington/two-stream solver with Rayleigh, gas (`O3`/`NO2`), aerosol, and cloud optics. |
| **`CSQY_DATA.F`** (cross sections, quantum yields, T/P/density QY adjustments) | Implemented | [`phot_data.py`](../src/cmaq_jax/phot_data.py) (`load_csqy_data`), [`phot.py`](../src/cmaq_jax/phot.py) (`_rquantum_*`) | Exact `CSQY_DATA` parser and Blitz/IUPAC acetone, `ALD2`, `MGLY`, `GLY`, `O3->O1D` density/T adjustments. |
| **`PHOT_MET_DATA.F`** (`SOLEFM3`/`GETZEN2` solar geometry, `CAL_CFRAC_3D`, `CFRAC_2D`) | Implemented | [`phot.py`](../src/cmaq_jax/phot.py) (`solar_geometry`, `compute_cfrac_3d`, `apply_cfrac_2d_filter`) | Per-step solar zenith angle, `lsunlight`, and Earth–Sun distance (`solar_per_step`); cloud `cosz` separately matches `ASX_DATA_MOD -> czangle`. |
| **`PHOTOLYSIS_ALBEDO.F`** (`INITIALIZE_ALBEDO`, `GET_ALBEDO`, `PHOT_OPTICS.dat` class maps) | Implemented | [`phot_data.py`](../src/cmaq_jax/phot_data.py) (`collapse_lufrac_to_albedo_ref`), [`phot.py`](../src/cmaq_jax/phot.py) (`compute_phot_surface_albedo`) | Supports `NLCD40`, `NLCD50`, `MODIS`, `USGS24`, zenith/season/snow/sea-ice terms, `0.8` zenith floor, `MAXIMUM_ALBEDO` cap (`phot_surface_albedo`). `DIFFUSE_ALBEDO` is computed in CMAQ but unused in `phot.F`. |
| **`o3totcol.f`** (OMI total O3 column regridding, missing-data & polar-cap rules) | Implemented | [`phot_data.py`](../src/cmaq_jax/phot_data.py) (`build_daily_omi_maps`, `interp_omi_o3_column`), [`phot.py`](../src/cmaq_jax/phot.py) (`compute_omi_o3_column_cmaq`) | `phot_o3_column_timing: cmaq` (default) reproduces `o3totcol.f` daily-map extrapolation (`x1 > 1` after ~12 UTC) from 00 UTC pairs (mid-day restart invariant); `interpolate` selects bracketing maps at every time. |
| **`SEAS_STRAT_O3_MIN.F`** (`SEASONAL_STRAT_O3` climatology for `MIN_STRATO3_FRAC`) | Implemented | [`phot_data.py`](../src/cmaq_jax/phot_data.py) (`seasonal_strat_o3_min`), [`data/phot/inline/seas_strat_o3_min.npz`](../src/cmaq_jax/data/phot/inline/seas_strat_o3_min.npz) | Evaluated once per UTC date outside JIT from `jdate` and `VGTOP` (including CMAQ's `MBAR_PER_PA = 9.86923267e-3`). |
| **`CLOUD_OPTICS.F` & `concld_prop_acm.F`** (droplet/ice optics, `QR`/`QS`/`QG`, `USE_ACM_CLOUD`) | Implemented | [`phot.py`](../src/cmaq_jax/phot.py), [`phot_data.py`](../src/cmaq_jax/phot_data.py) | Resolved liquid/ice + rain/snow/graupel cloud optics and 2-pass convective cloud attenuation (`phot_cloud_optics`, `phot_acm_cloud`). |
| **`AERO_PHOTDATA.F`, `wrf_fast_mie.F`, `complex_number_module.F90`** (`GET_AERO_DATA`, `FAST_OPTICS`) | Implemented | [`aero_optics.py`](../src/cmaq_jax/aero_optics.py) | Inline modal aerosol optical properties from live `AeroState` (`phot_aero_optics: true`). |
| **`opphot.F`** (photolysis diagnostic NetCDF file creation/output) | Replaced | [`scripts/run_12se1_gpu.py`](../scripts/run_12se1_gpu.py) | Diagnostics (`aod_550`, `aconc_aelmo`) written to `.npz` / exported via `export_netcdf.py`. |
| **`twoway_rrtmg_aero_optics.F90`** (WRF-CMAQ online two-way RRTMG aerosol feedback) | Not Implemented | — | Only used in coupled WRF-CMAQ two-way runs; out of scope for offline CMAQ-JAX. |

---

## 3. Summary Breakdown (33 `CCTM/src` Folders)

- **Implemented (17):** `aero`, `cloud`, `couple`, `depv`, `driver`, `emis`, `gas`, `grid`, `hadv`, `hdiff`, `init`, `phot`, `plrise`, `pv_o3`, `spcs`, `vadv`, `vdiff`
- **Partial (2):** `MECHS` (3 primary mechanisms bundled), `biog` (`BEIS4` implemented, `MEGAN3` omitted)
- **Replaced by JAX / Python (3):** `cio`, `ddm3d`, `util`
- **Not Needed in CMAQ-JAX (5):** `ICL`, `PARIO`, `STENEX`, `par`, `unified_coupler`
- **Not Implemented (6):** `diag`, `isam`, `procan`, `reactive_tracers`, `stm`, `twoway`

For deeper numerical details and exact benchmark tables, see [`TECHNICAL_DETAILS.md`](TECHNICAL_DETAILS.md) and [`EVALUATION_12SE1.md`](EVALUATION_12SE1.md).
