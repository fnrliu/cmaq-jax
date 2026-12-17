# Fortran vs. JAX Fine-Mode ISORROPIA II Comparison on EPA 12SE1

**Conclusion: the solver causes the 0.3–0.5 unit lower median fine-mode aerosol pH, not the inputs.**

When fed **identical** CMAQ v6.0 12SE1 inputs (`WI`, `RHI`, `TEMPI`, `CNTRL=[0, 1]`, `float64`), CMAQ-JAX's `isorropia_forward` produces a domain-representative surface (`L=0`, stride-2, 2,000 cells/day) median pH shift of **`med(pH_JAX - pH_Fortran) = -0.342` (Day 1) to `-0.454` (Day 2)** and `med(pH_JAX) - med(pH_Fortran) = -0.540` to `-0.632`. Across the dominant continental sulfate-poor subcase **`SCASI = O7`** (58.0–64.5% of surface cells), `med(pH_JAX - pH_Fortran)` is **`-0.493` to `-0.598`** (and `-0.783` in the stratified surface `O7` subset; `-0.307` across all 126 3D `O7` cells). By contrast, **`SCASI = M8`** (34.0–41.0% of surface cells, where `cmaq_iso_compat=True` reproduces CMAQ's `CALCM8` sequential allocation and post-hoc `CALCHS4`) matches to **`-0.003` / `+0.002` pH units**.

The root cause is **not** smoothing at regime transitions and **not** a numerical bug in CMAQ-JAX: CMAQ-JAX solves exact simultaneous thermodynamic equilibrium (`Q/K = 1.000` on all four active equilibria, `max residual_norm = 5.33e-15`), whereas EPA CMAQ v6.0's Fortran `CALCO7` (`isofwd.f:7285–7520`) makes two structural approximations that systematically raise Fortran pH in warm sulfate-poor continental air:

1. **Hard clamp `PSI4 >= 0` (`isofwd.f:7459`)**: `CALCO7` locks `MOLAL(3) = 2*PSI2 + PSI4` with `PSI2 = SO4_free` and `PSI4 = MAX(MIN(PSI4, CHI4), ZERO)`, forbidding `NH4+` from dropping below `2*SO4_free` (i.e., forbidding `(NH4)2SO4` from losing `NH3(g)` to form `H+` + `HSO4-`).
2. **Post-convergence `CALCHS4` (`isofwd.f:7470, 7391–7396`)**: `FUNCO7` freezes `MOLAL(6) = HSO4- = 0` throughout the gas–aerosol solve and splits bisulfate only *after* convergence without re-equilibrating `NH3`, `HNO3`, or `HCl`. In warm July SE US `O7` cells, Fortran violates `NH3` equilibrium by 20×–1,470× and `HNO3`/`HCl` by 2×–4×; simultaneous equilibrium in JAX shifts `NH4+ + SO4= -> NH3(g) + HSO4- + H+`, raising `[H+]` 3×–35×, raising `f_HSO4` by up to `+0.285`, lowering pH by 0.5–1.5 units, and shifting `NH4+ -> NH3(g)` (also consistent with CMAQ-JAX's 48h `PM25_NH4` `-8.8%` / `NH3` `+7.0%` parity deltas).

Secondary differences arise from:
- **`ISRP4F` `1e-10 mol/m3` floors (`isofwd.f:524–531`)** in very clean cells (`WI(1)+WI(2)+WI(4) <= 1e-10`), where Fortran boosts `Na`, `SO4`, `NH4`, `Cl` to `1e-10 mol/m3`.
- **Cold upper-tropospheric `O7` bisection/sweep failures (`isofwd.f:7339–7354`, `isocom.f:472,478`)**: at `T = 222–242 K`, Fortran's `NDIV=5` root search on `Cl-` and `NSWEEP=4` / `IACALC=1` table cause ±2–4 pH-unit errors (`Q/K_HNO3` from `1e-5` to `1e+15`; even `FTN_tight - FTN_prod` reaches `5.92` pH units).
- **`CALCL9` (`isofwd.f:16389–16474`)** and **`CALCP13` (`isofwd.f:11572–11699`)** sequential pre-allocations (rare at surface: `<2%` combined).

---

## 1. CMAQ v6.0 Input & pH Audit (Fortran Citations)

Verified against untouched CMAQ v6.0 benchmark Fortran sources (`CMAQv6.0_2022_12SE1_Benchmark_2day/ISAM/BLD_CCTM_v6_ISAM_intel23.2/`) and `cb6r5_ae7_aq` namelists (`src/cmaq_jax/data/MECHS/cb6r5_ae7_aq/`):

| Step | CMAQ v6.0 Implementation | Fortran Citation |
|---|---|---|
| Met & RH | `H2OSATVP = 610.94 * exp(17.625*(T-273.15)/(T-273.15+243.04))`; `EPSWATER = 18.0153/28.9628`; `H2OVP = PRES*QV/(EPSWATER+QV)`; `AIRRH = MAX(0.005, MIN(0.99, H2OVP/H2OSATVP))` | `aero_driver.F:242, 335–342`; `const_mod.f90:116–117, 123, 164–178` |
| RH & T into ISORROPIA | `TEMPI = AIRTEMP` (unclipped, `REAL(8)`); `RHI = MIN(0.95, AIRRH)` → net `RHI ∈ [0.005, 0.95]` | `mass_transfer.F:426–427` |
| Aerosol floor & modes | `EXTRACT_AERO(..., .TRUE.)` floors present aerosol species at `CONMIN = 1.0e-23 ug/m3`; `HYB_EQB = (/ T, T, F /)` selects fine modes `I + J` as equilibrium modes | `AERO_DATA.F:152, 787–789, 1380, 1427–1432`; `mass_transfer.F:334` |
| Gas extraction | `EXTRACT_PRECURSOR` converts `ppmV → ug/m3`: `MAX(conc_ppm * (AIRDENS * 1e3 / 28.9628) * MW_gas, 1.0e-30)` | `PRECURSOR_DATA.F:419–431`; `AEROMET_DATA.F:36` |
| Fine `WI(1:8)` `[mol/m3]` | Sums `I + J` (`* 1e-6 / MW_aer`) + gas (`* 1e-6 / MW_gas`): `1: Na (ANAI+ANAJ, 23.0)`, `2: SO4 (ASO4I+ASO4J, 96.0; SULF gas excluded here)`, `3: NH4 (ANH4I+ANH4J, 18.0) + NH3 (17.0)`, `4: NO3 (ANO3I+ANO3J, 62.0) + HNO3 (63.0)`, `5: Cl (ACLI+ACLJ, 35.5) + HCL (36.5)`, `6: Ca (ACAJ, 40.1)`, `7: K (AKJ, 39.1)`, `8: Mg (AMGJ, 24.3)` | `mass_transfer.F:53–65, 83–89, 358–397, 668–671, 916–941`; `AE/GC/NR_cb6r5_ae7_aq.nml` |
| `CNTRL` & `BLKISO` | `CNTRL(1) = 0.0D0` (Forward), `CNTRL(2) = 1.0D0` (Metastable). CMAQ never calls `SETPARM`, so `BLKISO` defaults apply: `IACALC=1`, `NSWEEP=4`, `MAXIT=100`, `EPS=1e-6`, `EPSACT=5e-2`, `NADJ=1`, `NDIV=5`, `TINY=1e-20` | `mass_transfer.F:943–944, 954–955`; `isocom.f:471–478` |
| CMAQ pH definition | `PMF_HPMOLAL = AHPLUSIJ [umol/m3] / AH2OIJ [ug/m3] * 1000` (`= H+ [mol/m3] / W [kg/m3]`), `PMF_PH = -log10(PMF_HPMOLAL)` when `AH2OIJ > 0.01 ug/m3` (`W > 1e-11 kg/m3`) | `ELMO_DERIVED_CALC.F:190–235`; `mass_transfer.F:962, 1165–1178` |

### Why `isorropia_reverse_bugfix` Does Not Affect This Call

`isorropia_compat_from_config(isorropia_reverse_bugfix=...)` (`src/cmaq_jax/isorropia.py:1139–1146`) returns `IsorropiaCompat(calcm8=True, reverse_activity=not isorropia_reverse_bugfix)`. In `src/cmaq_jax/volinorg.py:1539`, `reverse_activity` is passed **only** to `_isorropia_reverse_with_x` (coarse-mode `CNTRL(1)=1`). The fine-mode forward call (`volinorg.py:1571–1573`) receives `cmaq_iso_compat=calcm8`, which is `True` under both settings. (In a coupled 3D run, `isorropia_reverse_bugfix=True` can secondarily shift gas `HCl`/`HNO3` via coarse-mode exchange, but it has zero effect on `isorropia_forward` for identical inputs.)

---

## 2. Stratified 197-Cell Summary (`JAX - Fortran_prod`)

Sample: 197 cells (`20220701`: 98, `20220702`: 99; `surface L=0`: 63, `mid L=10–22`: 63, `upper L=25–34`: 71; `RH <40%`: 30, `40–70%`: 60, `70–90%`: 55, `>90%`: 52; `NH4-poor`: 84, `NH4-rich`: 113; `continental`: 101, `sea-salt`: 96; `SCASI`: `O7`=126, `L9`=30, `M8`=29, `P13`=12; 191 wet cells `W > 0.01 ug/m3`). Max JAX residual: `5.33e-15`.

*(Format: `median / p95(|Δ|) / max(|Δ|)`)*

| Bin | n | `ΔpH` | `Δlog10(H+)` | `ΔW` (%) | `Δf_HSO4` | `ΔNH4/W3` (%) | `ΔNO3/W4` (%) | `ΔCl/W5` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL (wet)** | 191 | `-0.094 / 2.020 / 3.771` | `+0.097 / 2.017 / 3.763` | `-0.31 / 34.37 / 80.55` | `+0.001 / 0.227 / 0.313` | `-0.05 / 17.96 / 62.33` | `+0.00 / 47.87 / 91.25` | `-0.00 / 29.57 / 93.49` |
| `layer:surface` | 63 | `-0.011 / 1.525 / 2.522` | `+0.011 / 1.802 / 2.997` | `-0.20 / 66.49 / 80.55` | `+0.000 / 0.238 / 0.276` | `-0.19 / 16.07 / 22.67` | `-0.04 / 62.22 / 91.25` | `-0.04 / 68.61 / 93.49` |
| `layer:mid` | 63 | `-0.129 / 1.123 / 1.636` | `+0.127 / 1.138 / 1.639` | `-0.65 / 12.09 / 24.63` | `+0.006 / 0.237 / 0.313` | `-0.66 / 12.66 / 29.18` | `+0.00 / 2.92 / 49.32` | `+0.00 / 3.01 / 33.70` |
| `layer:upper` | 71 | `-0.128 / 2.702 / 3.771` | `+0.131 / 2.697 / 3.763` | `-0.16 / 25.34 / 34.92` | `+0.000 / 0.043 / 0.065` | `+0.00 / 12.78 / 62.33` | `+0.25 / 53.14 / 76.14` | `+0.00 / 2.20 / 7.44` |
| `RH:<40%` | 30 | `-0.046 / 2.609 / 3.187` | `+0.041 / 2.649 / 3.201` | `-0.46 / 12.07 / 27.56` | `+0.000 / 0.001 / 0.001` | `+0.00 / 3.23 / 62.33` | `-0.01 / 20.68 / 59.84` | `-0.03 / 2.37 / 7.44` |
| `RH:40-70%` | 60 | `-0.048 / 2.085 / 3.771` | `+0.055 / 2.084 / 3.763` | `-0.30 / 35.01 / 70.92` | `+0.001 / 0.230 / 0.267` | `-0.13 / 19.64 / 26.41` | `-0.07 / 60.63 / 76.14` | `-0.03 / 11.88 / 85.32` |
| `RH:70-90%` | 55 | `-0.123 / 1.648 / 3.153` | `+0.115 / 1.833 / 3.252` | `-0.31 / 28.29 / 80.55` | `+0.003 / 0.213 / 0.313` | `-0.04 / 12.72 / 26.01` | `+0.00 / 16.42 / 91.25` | `-0.00 / 13.46 / 93.49` |
| `RH:>90%` | 52 | `-0.178 / 1.446 / 2.522` | `+0.198 / 1.519 / 2.997` | `-0.00 / 48.50 / 71.51` | `+0.011 / 0.238 / 0.285` | `-0.06 / 11.93 / 29.18` | `+0.06 / 54.50 / 74.87` | `+0.02 / 43.40 / 80.05` |
| `NH4:poor(<2)` | 84 | `-0.013 / 1.327 / 1.970` | `+0.007 / 1.327 / 1.970` | `-0.64 / 17.06 / 25.06` | `+0.001 / 0.265 / 0.313` | `-0.01 / 19.54 / 29.18` | `+0.00 / 19.68 / 60.48` | `+0.00 / 0.65 / 33.70` |
| `NH4:rich(>=2)` | 113 | `-0.251 / 2.402 / 3.771` | `+0.235 / 2.521 / 3.763` | `-0.16 / 38.95 / 80.55` | `+0.001 / 0.048 / 0.237` | `-0.05 / 10.16 / 62.33` | `-0.03 / 61.44 / 91.25` | `-0.05 / 54.84 / 93.49` |
| `Na:sea_salt` | 96 | `-0.031 / 1.995 / 3.187` | `+0.031 / 1.994 / 3.201` | `-0.16 / 29.22 / 71.51` | `+0.000 / 0.072 / 0.313` | `-0.00 / 11.61 / 62.33` | `+0.00 / 47.15 / 76.14` | `-0.00 / 13.59 / 55.26` |
| `Na:continental` | 101 | `-0.178 / 1.800 / 3.771` | `+0.177 / 1.882 / 3.763` | `-0.40 / 34.92 / 80.55` | `+0.006 / 0.238 / 0.285` | `-0.28 / 20.92 / 29.18` | `-0.02 / 44.58 / 91.25` | `-0.02 / 39.72 / 93.49` |
| `day:20220701` | 98 | `-0.105 / 1.771 / 3.187` | `+0.106 / 1.876 / 3.252` | `-0.15 / 26.91 / 80.55` | `+0.001 / 0.222 / 0.279` | `-0.01 / 11.99 / 26.41` | `+0.00 / 43.90 / 91.25` | `-0.00 / 3.60 / 93.49` |
| `day:20220702` | 99 | `-0.068 / 2.092 / 3.771` | `+0.058 / 2.107 / 3.763` | `-0.64 / 34.63 / 71.51` | `+0.001 / 0.225 / 0.313` | `-0.05 / 19.73 / 62.33` | `+0.00 / 50.37 / 76.14` | `-0.01 / 41.10 / 80.05` |
| **`SCASI:O7`** | 126 | **`-0.307 / 2.077 / 3.771`** | `+0.305 / 2.079 / 3.763` | `-0.00 / 8.88 / 34.92` | `+0.003 / 0.153 / 0.285` | `-0.05 / 20.58 / 62.33` | `-0.06 / 39.22 / 76.14` | `-0.05 / 2.65 / 9.64` |
| `SCASI:O7` (sfc) | 24 | **`-0.783 / 1.411 / 1.506`** | `+0.783 / 1.409 / 1.506` | `+0.12 / 2.83 / 7.18` | `+0.029 / 0.236 / 0.267` | `-0.28 / 21.03 / 22.67` | `-0.26 / 1.05 / 26.54` | `-0.07 / 0.56 / 9.64` |
| `SCASI:M8` | 29 | `-0.003 / 0.067 / 0.075` | `+0.002 / 0.087 / 0.101` | `+0.00 / 5.82 / 7.61` | `+0.000 / 0.000 / 0.001` | `-0.00 / 0.51 / 0.72` | `+0.00 / 0.15 / 0.27` | `-0.00 / 0.36 / 6.59` |
| `SCASI:L9` | 30 | `+0.073 / 0.649 / 1.453` | `-0.100 / 0.701 / 1.481` | `-6.41 / 24.46 / 25.06` | `+0.050 / 0.278 / 0.313` | `-0.86 / 12.09 / 29.18` | `+0.27 / 2.93 / 49.32` | `+0.06 / 1.18 / 33.70` |
| `SCASI:P13` | 12 | `+1.066 / 2.433 / 2.522` | `-1.591 / 2.778 / 2.997` | `-39.49 / 75.58 / 80.55` | `-0.002 / 0.020 / 0.021` | `-4.46 / 11.46 / 12.82` | `-39.21 / 82.24 / 91.25` | `-54.91 / 88.99 / 93.49` |
| `bdy:near(<0.25)` | 51 | `-0.013 / 1.444 / 1.676` | `-0.024 / 1.521 / 1.866` | `-2.43 / 24.85 / 70.92` | `+0.029 / 0.272 / 0.313` | `-0.79 / 20.42 / 29.18` | `+0.03 / 41.34 / 74.28` | `+0.00 / 36.71 / 85.32` |
| `bdy:interior` | 146 | `-0.142 / 2.175 / 3.771` | `+0.135 / 2.256 / 3.763` | `-0.03 / 34.45 / 80.55` | `+0.001 / 0.051 / 0.285` | `-0.02 / 9.94 / 62.33` | `+0.00 / 56.49 / 91.25` | `-0.02 / 6.90 / 93.49` |

Gas-phase deltas (`ΔNH3/W3`, `ΔHNO3/W4`, `ΔHCl/W5`) are exact opposites of the particulate deltas by mass conservation, except when `ISRP4F`'s `1e-10 mol/m3` floor (`isofwd.f:524–531`) injects extra `Cl`/`NH4` in Fortran (`max |ΔHCl/W5| = 768.8%` on a clean cell where `WI(5) < 1e-10`).

### Do Differences Cluster at Regime Transitions?

**No.** Overall interior cells (`dist_bdy >= 0.25`, `n=146`) have larger `ΔpH` (`med=-0.142, p95=2.175, max=3.771`) than near-boundary cells (`dist_bdy < 0.25`, `n=51`, `med=-0.013, p95=1.444, max=1.676`), and all 10 worst cells lie deep in the interior (`dist_bdy = 0.44–1.75`). Within `O7`, cells just above `SO4RAT = 2` (`O7:near`, `med=-0.648`) show a stronger shift than `O7:interior` (`-0.275`) not because of smoothing, but because excess `NH3` (`CHI4`) is smallest near `SO4RAT = 2`, making Fortran `CALCO7`'s hard clamp `PSI4 >= 0` bind most strongly.

---

## 3. Domain-Representative Surface (`L=0`, stride-2, 2,000 cells/day)

| Day | All Surface Wet (`n=2000`) `med(pH_J - pH_F)` | `med(pH_J) - med(pH_F)` | `O7` share & `med(J-F)` | `M8` share & `med(J-F)` | `L9` share & `med(J-F)` | `P13` share & `med(J-F)` |
|---|---:|---:|---:|---:|---:|---:|
| `20220701` | **`-0.342`** | `-0.540` (`2.016` vs `2.556`) | `58.0%`, `-0.493` | `41.0%`, `-0.003` | `0.7%`, `+0.353` | `0.4%`, `+1.505` |
| `20220702` | **`-0.454`** | `-0.632` (`1.496` vs `2.128`) | `64.5%`, `-0.598` | `34.0%`, `+0.002` | `0.1%`, `+0.325` | `1.4%`, `+1.339` |

---

## 4. Consistency Check: Fortran ISORROPIA vs. EPA Outputs

- **vs. EPA `CCTM_CGRID` instantaneous (`00:00 UTC`, same timestamp, all 191 wet cells):**
  - `log10(H_F / H_CGRID)`: **median `+0.000`, p95 `0.034`** (confirms exact input reconstruction).
  - `pH_F - pH_CGRID`: **median `+0.025`, p95 `0.144`** (surface `L=0` `n=63`: **median `+0.013`, p95 `0.229`, max `0.247`**).
  - `W_F` vs `W_CGRID`: median `+6.1%` (`+3.5%` at surface), because `mass_transfer.F:1105–1106` computes `AH2OI`/`AH2OJ` via separate per-mode `CALC_H2O` calls (with `18.0153/18.0` scaling) rather than ISORROPIA's bulk `WATER`, and `aero_driver.F:291` interpolates `METCRO3D` to the final sync-step midpoint (`23:57:30 UTC`) rather than `00:00:00 UTC`.
- **vs. EPA `CCTM_ELMO1_DEFAULT` (Layer 1 only, hourly aggregate `23:00–24:00 UTC`, `n=63`):**
  - `pH_CGRID - PMF_PH`: median `+0.002`, p95 `0.836` (`pH_F - PMF_PH`: median `+0.029`, p95 `0.840`).
  - Time-sampling note: `CGRID` is instantaneous at `00:00 UTC`, whereas `ELMO1` record 23 averages sync steps over `23:00–24:00 UTC` (simple arithmetic mean for `PMF_PH`, `ELMO_PROC.F:391–429`; trapezoidal mean for `PMF_H2O`, `ELMO_PROC.F:457–460`). Comparing Day 1 `00:00 UTC` against the straddling mean `0.5*(Day1 h23 + Day2 h00)` (`n=33`) tightens `pH_F - mid_PH` p95 from `0.840` to `0.643` and `W_F` p95 from `138.8%` to `65.2%`.

---

## 5. Minimal Reproducer (Surface `SCASI = O7`)

```python
import os, jax, jax.numpy as jnp
os.environ["JAX_PLATFORMS"] = "cpu"
jax.config.update("jax_enable_x64", True)
from cmaq_jax.isorropia import isorropia_forward

# 12SE1 Day 1 (20220701) surface cell (L=0, R=6, C=57): SCASI=O7, SO4RAT=9.97
wi = jnp.array([1.6022e-10, 7.3670e-10, 7.0597e-09, 5.0590e-10,
                9.7190e-11, 2.3683e-11, 7.8279e-11, 2.0849e-11], dtype=jnp.float64)
res = isorropia_forward(wi, jnp.asarray(0.95), jnp.asarray(298.08), cmaq_iso_compat=True)
# CMAQ Fortran ISORROPIA II (prod & tight): W=4.680e-10 kg/m3, H+=1.589e-12 mol/m3, pH=2.469 (Q/K_NH3=43.9, Q/K_HNO3=0.234)
# CMAQ-JAX isorropia_forward:               W=4.680e-10 kg/m3, H+=5.093e-11 mol/m3, pH=0.963 (Q/K=1.000 on all 4 equilibria)
print(f"W={float(res.water):.4e} H+={float(res.h_plus):.4e} pH={float(res.ph):.4f} f_HSO4={float(res.aerliq[5]/(res.aerliq[4]+res.aerliq[5])):.4f}")
```

## 6. What Could Not Be Verified

- **Coupled 3D input drift**: This audit isolates the ISORROPIA II solver on EPA's own 12SE1 CGRID inputs; it did not compare a full 48h CMAQ-JAX 3D run's input concentrations reaching `VOLINORG` (which also carry small gas/aerosol transport, EBI/ROS3, and coarse-mode feedback differences).
- **Non-summer / winter nitrate regimes** and **deliquescent (`CNTRL(2)=0`) mode**: Only the 2-day July 2022 `12SE1` metastable (`CNTRL(2)=1`) benchmark was evaluated; aloft `ELMO1` pH is unavailable because `ELMO1` outputs Layer 1 only.
- **Pre-existing `reference/fortran_isorropia/build/eval_isorropia`**: Not present in this checkout; untouched CMAQ v6.0 `isocom.f`, `isofwd.f`, `isorev.f`, `isrpia.inc` from the S3 benchmark build were compiled directly with `gfortran -O2`.
