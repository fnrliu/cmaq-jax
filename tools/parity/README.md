# Parity checks against EPA CMAQ v6.0 (12SE1 benchmark)

| Script | Compares |
|---|---|
| `cgrid_audit.py REF RUN BUNDLE [tol]` | every CCTM_CGRID variable vs `restart_hour_{24,48}.npz` (column + surface), flags > tol |
| `sulfur_budget.py REF RUN BUNDLE` | column S budget (SO2, SULF, DMS, MSA, sulfate, HMS), ocean vs land SO2 |
| `noy_budget.py REF RUN BUNDLE` | NOy and its members by layer band |
| `emis_budget.py EPA_INPUT BUNDLE YYYYMMDD` | SO2/NO/NO2/CO emission totals by sector, EPA input files vs bundle |
| `isorropia_cell_compare.py REF MET FORTRAN_ISO [OUT] [N]` | cell-by-cell Fortran vs JAX forward ISORROPIA II on identical 12SE1 inputs (pH, H+, water, ions, gases, ELMO1/CGRID check); see `ISORROPIA_CELL_COMPARE.md` |

REF = EPA benchmark output folder (CCTM_CGRID*), RUN = a cmaq-jax forward-run output folder with restarts at hours 24 and 48.
