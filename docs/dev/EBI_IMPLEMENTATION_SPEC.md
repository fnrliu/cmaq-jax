# EBI chemistry solver for `cb6r5_ae7_aq`: implementation spec

**For:** the implementing agent (Antigravity). **Reviewer:** Claude. **Owner:** Jiachen Liu.
**Purpose:** add CMAQ v6.0's Euler Backward Iterative (EBI) gas-phase solver as an option, so a forward run can be compared with the EPA 12SE1 reference outputs, which were produced with EBI. ROS3 stays the default and stays the only solver for sensitivity modes.

---

## 0. Ground rules

1. Work on a new branch `feat/ebi-cb6r5` from `main`. Commit in small steps. Do not push or merge; the owner and reviewer will.
2. **Faithful port.** Reproduce CMAQ v6.0's algorithm and algebra exactly, including its quirks (see §3.4). Do not "improve" it. Where JAX forces a deviation, add a code comment citing the Fortran file and line, and list it in your hand-back notes (§9).
3. **YAML only.** No new command-line flags. One new run key: `chem_solver: ros3 | ebi` (default `ros3`).
4. Do not change ROS3 behaviour or any default. Every existing test must pass unchanged.
5. Use `float64` throughout the EBI (CMAQ uses `REAL(8)` in the solver).
6. Do not modify CMAQ sources. Read them from `external/CMAQ` (see §1).
7. Keep the solver forward-only. It does not need to be differentiable.

## 1. Reference source

Fetch CMAQ v6.0 (`USEPA/CMAQ` branch `main` is v6.0) into `external/CMAQ`, and add `/external/` to `.gitignore` if it is not there:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/USEPA/CMAQ.git external/CMAQ
cd external/CMAQ
git sparse-checkout set CCTM/src/gas/ebi_cb6r5_ae7_aq CCTM/src/MECHS/cb6r5_ae7_aq
git rev-parse HEAD   # record this SHA in your hand-back notes
```

Files in `CCTM/src/gas/ebi_cb6r5_ae7_aq/` (about 4,600 lines):

| File | Contents |
| :--- | :--- |
| `hrdata_mod.F` | Constants (`NEBITER = 1000`, `DELTAT = 2.5` min) and the **EBI-local** species index parameters (`NO2 = 1`, `NO = 2`, `O = 3`, `O3 = 4`, ...). This order is not cmaq-jax's species order. |
| `hrinit.F` | Per-species `RTOL` (lines ~296+), the EBI species list `EBISP` (`N_EBISP = 142`), `NSPECIAL`/`IOLD2NEW` handling. |
| `hrdriver.F` | Per-cell driver: EBI step size (lines ~291–310), loading `YC` with a `1e-30` floor (lines ~374–382), `CALC_RCONST`, `HRSOLVER`, write-back with a `1e-30` floor (~line 450). |
| `hrsolver.F` | Time-step loop, iterations, convergence test, step halving (lines ~210–445). |
| `hrrates.F` | `RXRAT(n) = RKI(n) * YC(...) ...` (about 340 statements). |
| `hrprodloss.F` | `PROD(s)`, `LOSS(s)`, and `PNEG(PAR)` (~line 1407). |
| `hrg1.F`–`hrg4.F` | Group solutions. Read each file header: G1 is NO2/NO/O3/O(3P) (with O1D); confirm G2–G4 from their headers. |

## 2. Where EBI plugs into cmaq-jax

- `src/cmaq_jax/box.py::chem_step` computes `rki = calc_rconst(...)` and calls `ros3_integrate(ktab, conc, rki, dt, ...)` for one cell; `dt` is in **minutes**. Add an EBI branch here, selected by a static argument (e.g. `solver: Literal["ros3", "ebi"] = "ros3"`). Reuse the same `rki`, so both solvers see identical rate constants.
- `src/cmaq_jax/driver_3d.py::chem_3d_step` (`_cell_chem`) vmaps `chem_step` over chunks of cells. Plumb the solver choice through `step_3d` → `chem_3d_step` → `chem_step` as a static keyword, the way `ros3_config` is passed today.
- `scripts/run_12se1_gpu.py`: add the `--chem-solver` schema entry (`choices=("ros3", "ebi")`, default `"ros3"`). Configs are YAML-only; the argparse entry is only the schema. Put the key under `run.advanced` in templates.
- Species and reactions: cmaq-jax builds its mechanism from CMAQ's `mech_cb6r5_ae7_aq.def` (`src/cmaq_jax/mechparse/def_parser.py`), and `mechparse/rxns_fortran.py` can read CMAQ's `RXNS_DATA_MODULE.F90`. **First task:** confirm that cmaq-jax reaction `k` (0-based) is CMAQ `RKI(k+1)`, by comparing reaction labels with `RXNS_DATA_MODULE.F90`. Then build a name map from the EBI-local species parameters in `hrdata_mod.F` to cmaq-jax species indices. Fail loudly if any name is missing.

## 3. Algorithm to reproduce (`hrdriver.F` + `hrsolver.F`)

### 3.1 Step sizes (`hrdriver.F` ~291–310)
`CHEMSTEP = dt_sec / 60` (min). `DELT_SEC = int(DELTAT*60 + 0.1) = 150`. If `DELT_SEC >= ITMSTEP` (sync step in seconds): `N_EBI_STEPS = 2`, `EBI_TMSTEP = 0.5*CHEMSTEP`. Otherwise `N_EBI_STEPS = ceil(ITMSTEP / DELT_SEC)` (integer division plus one if there is a remainder) and `EBI_TMSTEP = CHEMSTEP / N_EBI_STEPS`. For 12SE1 (300 s) this gives 2 steps of 2.5 min.

### 3.2 Initial and final values
On entry `YC = max(c, 1e-30)` per species (check `CONVERT_CONC`; for `cb6r5_ae7_aq` gas species it should be false, so no unit conversion; confirm). On exit write `max(YC, 1e-30)`.

### 3.3 Iteration (`hrsolver.F` ~230–330)
Constants: `FLOOR = 1e-8`, `EPSLON = 1e-30`, `MAXPRED = 1e3`, `ZERO = 1e-40`, `DTMIN = 1e-8` min, `NEBITER = 1000`.
For each iteration: `HRRATES`; `HRG1(DTC)`…`HRG4(DTC)`; `HRPRODLOSS`; for each EBI species `YCP = YC*(YC0 + PROD*DTC)/(YC + LOSS*DTC)`; the special `PAR` update using `PNEG`; then for **all** species `YCP = max(ZERO, YCP)`, `AERROR = max(|YC−YCP|, EPSLON)`, `RERROR = AERROR/max(FLOOR, |YC+YCP|)`, not converged if `RERROR > RTOL(s)` or `AERROR > 1e-5`; the `MAXPRED` test (only for species whose initial value was `<= MAXPRED`, i.e. `NOTMAX`) aborts the iteration loop; then `YC = YCP`. Reproduce the evaluation order within each iteration: the group solutions use `YC` values updated earlier in the same iteration where the Fortran does.

### 3.4 Step halving and loop structure (`hrsolver.F` ~240–440): reproduce exactly
- Loops: `TSTEP_EBI` (EBI steps, counter `NEBI`) → `SUBSTEP_EBI` (`NINR = 1..N_INR_STEPS`) → `ITER_SUBSTEP` (`1..NEBITER`).
- At the start of each substep: `if LEBI_CONV: YC0 = YC`.
- If a substep's iterations fail: `NBKUPS += 1`; if `DTC > DTMIN`: `YC = YC0`, `DTC *= 0.5`, `N_INR_STEPS = 2**NBKUPS`, exit the substep loop (the EBI step restarts with the new substep count, from the current `YC`); otherwise it is a fatal error.
- After the substep loop, if converged: `NEBI += 1`; exit when `NEBI > N_EBI_STEPS`; if `NBKUPS > 0`, reset `NBKUPS = 0`, `N_INR_STEPS = 1`, `DTC = EBI_TMSTEP`.
- **Quirk to reproduce and measure.** `YC0` is the start of the *current substep*, so if a later substep (`NINR > 1`) fails, the restart integrates a full `EBI_TMSTEP` from that substep's start, and the EBI step covers more than `EBI_TMSTEP` in total (e.g. 1.25 + 2.5 = 3.75 min). Reproduce this for parity, add a diagnostic counting the extra minutes per cell, and confirm the behaviour against the Fortran harness with a case that forces a second-substep failure (§6). Report what you find.
- Fatal error (halving below `DTMIN`): do not crash a 3D run. Record the cell as failed in diagnostics and return the last converged `YC`. The run script should report failures in `run_summary.json`, and `fail_on_ros3_unfinished: true` should also stop on EBI failures (rename or generalise the guard if that is cleaner; keep the YAML key working).

Ignore all `#ifdef` blocks for `isam`, `sens`, IRR/process analysis, `DEGRADE`, `hrdebug` and `hrstats`.

## 4. JAX implementation guidance

- New module `src/cmaq_jax/solvers/ebi_cb6r5.py` (solver loop, group solutions) plus `src/cmaq_jax/solvers/ebi_cb6r5_generated.py` (rates and prod/loss).
- **Generate** `hrrates.F` and `hrprodloss.F` mechanically with a script `tools/gen_ebi_cb6r5.py`. Parse the Fortran assignments, including `&` continuation lines and `D` exponents, map species and reaction indices (§2), and emit JAX code that keeps the Fortran's term order. Commit both the generator and its output, with a header naming the CMAQ SHA. Port `hrg1.F`–`hrg4.F` by hand (or with the same generator if they are straight-line); use `jnp.where` for Fortran `IF` blocks and cite line numbers.
- One cell is a 1-D vector in cmaq-jax species order; `jax.vmap` over cells as `ros3_integrate` is used today. Use `jax.lax.while_loop` for the three loops (forward-only; do not use the bounded `eqxi` loop). Carry an explicit state (`YC`, `YC0`, `DTC`, `NINR`, `N_INR_STEPS`, `NBKUPS`, `NEBI`, `ITER`, `LEBI_CONV`, flags, diagnostics) so the Fortran control flow maps one-to-one.
- Batches run in lockstep: every cell in a chunk iterates until the slowest finishes. That is expected; keep the existing chemistry chunking.
- Diagnostics per cell, aggregated per hour like the ROS3 ones: total iterations, maximum halvings (`NBKUPS`), failures, extra minutes from §3.4.

## 5. Guards and bookkeeping

- `chem_solver: ebi` with `mode` in `adjoint`, `hvp`, `ddm`, `hddm`: raise `ValueError` in `run_12se1_gpu.py` with a clear message. `verify_12se1_sensitivities.py` must not accept EBI.
- Add `"chem_solver"` to the checkpoint metadata (`ckpt_meta` in `run_12se1_gpu.py`) and make sure it is **not** in the reuse `ignore_keys` list (`driver_3d.py::run_hourly_adjoint`), so EBI forward checkpoints can never feed a ROS3 adjoint.
- Record `chem_solver` and the EBI diagnostics in `run_summary.json`; keep the ROS3 fields meaningful (e.g. `null` when EBI runs) so the Phase 0 checks do not misreport.

## 6. Validation (required before hand-back)

1. **Mapping test:** every EBI species name exists in the cmaq-jax mechanism; reaction labels match `RXNS_DATA_MODULE.F90`.
2. **Fortran box harness** in `tools/ebi_harness/` (built with `gfortran`; on macOS `brew install gcc`). Compile `hrdata_mod.F`, `hrinit.F`, `hrsolver.F`, `hrrates.F`, `hrprodloss.F`, `hrg1–4.F` and the real `RXNS_DATA_MODULE.F90`, with small stub modules for `RUNTIME_VARS`, `UTILIO_DEFN` (`M3EXIT`), `PA_IRR_MODULE`, `SA_IRR_DEFN`, `DDM3D_CHEM`, `CGRID_SPCS` and `DEGRADE_ROUTINES` (flags off). A driver program reads `YC` (EBI order), `RKI` and the sync step from a file, reproduces `hrdriver.F`'s step setup, calls `HRINIT` and `HRSOLVER`, and writes `YC`. Feed it the **same `RKI` that cmaq-jax computes** (export from `calc_rconst`), so the comparison isolates the solver.
3. **Solver parity:** at least 200 cells sampled from one 12SE1 bundle hour (day and night; surface and aloft; cloudy and clear) through cmaq-jax EBI and the Fortran harness. Expect agreement to about `1e-10` relative where no halving occurs; report the maximum relative difference per species and explain anything larger.
4. **Quirk check:** construct a case that forces a second-substep failure and show that both implementations take the same total time (§3.4).
5. **EBI vs ROS3** in cmaq-jax on the same cells: report the differences (expected to be at solver-tolerance level).
6. **pytest:** add `tests/test_ebi_cb6r5.py` covering 1–5. Tests that need `gfortran` or `external/CMAQ` should skip cleanly when they are missing, following the repo's existing pattern. Also add guard tests (§5): EBI rejected in sensitivity modes; checkpoint reuse across solvers rejected.
7. Run the full suite (`pytest -q`) and report the counts.

## 7. Configs and docs

- `configs/12se1_cmaq_v6.0_benchmark_parity.yaml`: set `chem_solver: ebi` in the **`run:`** section only, with a comment that it is for forward parity with the EBI-based EPA reference. Its `verify:` section stays ROS3.
- All other templates: `chem_solver: ros3` (explicit, with a one-line comment).
- `docs/USER_GUIDE.md` run-options table: one row for `chem_solver`. `docs/TECHNICAL_DETAILS.md` differences table: one row (CMAQ default for `cb6r5_ae7_aq` is EBI; cmaq-jax default is ROS3; EBI is available for forward parity only). Mention the §3.4 quirk if confirmed.

## 8. Out of scope

CRACMM EBI solvers, EBI derivatives, ISAM/DDM/IRR/DEGRADE paths, performance tuning beyond keeping existing chunking.

## 9. Hand-back

Leave the branch committed locally and write `docs/dev/EBI_HANDBACK.md` with: the CMAQ SHA; files added or changed; any deviations from Fortran with reasons; the solver-parity table (§6.3); the quirk result (§6.4); EBI vs ROS3 differences (§6.5); full pytest counts; open questions. The reviewer will check the port line by line against the Fortran using this file.
