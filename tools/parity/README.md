# Parity checks against EPA CMAQ v6.0 (12SE1 benchmark)

| Script | Compares |
|---|---|
| `cgrid_audit.py REF RUN BUNDLE [tol] [PROFILE_VARS]` | every CCTM_CGRID variable vs `restart_hour_{24,48}.npz` (column + surface), flags > tol; optional `PROFILE_VARS` (e.g. `NUMATKN,NUMACC`) adds cmaq-jax/EPA ratios by layer band, lateral-boundary edge (<8 cells) vs interior |
| `sulfur_budget.py REF RUN BUNDLE` | column S budget (SO2, SULF, DMS, MSA, sulfate, HMS), ocean vs land SO2 |
| `noy_budget.py REF RUN BUNDLE` | NOy and its members by layer band, plus total nitrate (HNO3 + ANO3) and total chloride (HCL + ACL) by band with the gas/particle split |
| `emis_budget.py EPA_INPUT BUNDLE YYYYMMDD` | SO2/NO/NO2/CO emission totals by sector, EPA input files vs bundle |
| `isorropia_cell_compare.py REF MET FORTRAN_ISO [OUT] [N]` | cell-by-cell Fortran vs JAX forward ISORROPIA II on identical 12SE1 inputs (pH, H+, water, ions, gases, ELMO1/CGRID check); see `ISORROPIA_CELL_COMPARE.md` |
| `aero_process_replay.py` | per-process Fortran AEROPROC vs JAX `aero_3d_step` on 200 stratified 12SE1 cells, and N2O5 KHETERO / gamma / ClNO2 yield on 120 night cells (uses `tools/aero_harness`; set `AERO_REPLAY_DIR` to the scratch folder) |
| `cldproc_audit.py` | Fortran CLDPROC/AQCHEM vs JAX `cldproc_3d_step` on 12SE1 columns, all cloud types: CGRID species and WDEP (uses `tools/cldproc_harness`; set `CLOUD_AUDIT_DIR` to the scratch folder). The AQCHEM internal-trace section is unfinished |

REF = EPA benchmark output folder (CCTM_CGRID*), RUN = a cmaq-jax forward-run output folder with restarts at hours 24 and 48.

The Fortran harnesses (`tools/{aero,cldproc,ebi,emis,phot_aero}_harness/`) compile untouched CMAQ v6.0 sources with stub modules. The `aero` and `emis` builds read `CMAQ_SRC_DIR` (a CMAQ v6.0 `BLD_CCTM` source folder); the `cldproc`, `ebi` and `phot_aero` builds read `CMAQ_ROOT` (default `external/CMAQ`, a checkout of USEPA/CMAQ). `runs/h200` steps 1 and 2 run `cgrid_audit.py`, `sulfur_budget.py` and `noy_budget.py` automatically and writes their output to `parity_audits.txt`.
