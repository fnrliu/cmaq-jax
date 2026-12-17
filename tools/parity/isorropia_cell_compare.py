"""Cell-by-cell comparison of CMAQ v6.0 Fortran ISORROPIA II vs CMAQ-JAX on identical 12SE1 inputs.

Selects a stratified sample of ~200 cells from EPA CMAQ v6.0 12SE1 CGRID + METCRO3D files,
constructs fine-mode (I+J+gas) forward metastable ISORROPIA inputs identically to CMAQ v6.0
(`aero_driver.F`, `AERO_DATA.F`, `PRECURSOR_DATA.F`, `mass_transfer.F`), runs both compiled
Fortran ISORROPIA II and CMAQ-JAX `isorropia_forward` in float64 on identical inputs, reports
per-bin summary statistics and the 10 worst cells, and checks Fortran ISORROPIA against EPA
CGRID instantaneous and ELMO1 hourly-averaged pH/water outputs.

Usage:
  JAX_PLATFORMS=cpu python tools/parity/isorropia_cell_compare.py REF_DIR MET_DIR FORTRAN_ISO [OUT_DIR] [N_CELLS]

Positional arguments:
  REF_DIR      Directory containing EPA CCTM_CGRID* (and optionally CCTM_ELMO1*) NetCDFs.
  MET_DIR      Directory containing matching MCIP METCRO3D* NetCDFs.
  FORTRAN_ISO  Path to compiled `eval_isorropia` binary OR directory containing CMAQ v6.0
               `isocom.f`, `isofwd.f`, `isorev.f`, and `isrpia.inc` (compiled on the fly).
  OUT_DIR      Optional output directory (outside the repo) to write `selected_cells.json`
               and `isorropia_cell_compare.csv`.
  N_CELLS      Optional target number of stratified cells (default: 200).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cmaq_jax.isorropia import (  # noqa: E402
    R_GAS_ISO,
    calc_equilibrium_log_constants,
    isorropia_compat_from_config,
    isorropia_forward,
)

# ---------------------------------------------------------------------------
# Exact CMAQ v6.0 physical & mechanism constants
# Citations: const_mod.f90, AERO_DATA.F, AEROMET_DATA.F, AE/GC/NR_cb6r5_ae7_aq.nml
# ---------------------------------------------------------------------------
MWAIR = 28.9628          # const_mod.f90:116 [g mol-1]
MWWAT = 18.0153          # const_mod.f90:123 [g mol-1]
EPSWATER = MWWAT / MWAIR # aero_driver.F:242
INV_MWAIR = 1.0e3 / MWAIR  # const_mod.f90:117 [mol kg-1]
CONMIN = 1.0e-23         # AERO_DATA.F:152 [ug m-3]
MIN_GASCONC = 1.0e-30    # AEROMET_DATA.F:36 [ug m-3]
ELMO_H2O_THRESH_KG = 1.0e-11  # ELMO_DERIVED_CALC.F:234 (0.01 ug m-3 = 1e-11 kg m-3)

# Aerosol MWs from AE_cb6r5_ae7_aq.nml [g mol-1]
MW_NA = 23.0
MW_SO4 = 96.0
MW_NH4 = 18.0
MW_NO3 = 62.0
MW_CL = 35.5
MW_CA = 40.1
MW_K = 39.1
MW_MG = 24.3
MW_H3OP = 19.0
# Gas MWs from GC_cb6r5_ae7_aq.nml / NR_cb6r5_ae7_aq.nml [g mol-1]
MW_NH3 = 17.0
MW_HNO3 = 63.0
MW_HCL = 36.5

_DRIVER_F = """\
      PROGRAM EVAL_ISORROPIA_DRIVER
      INCLUDE 'isrpia.inc'

      CHARACTER*1024 IN_PATH, OUT_PATH
      INTEGER N_CASES, IACALC_IN, NSWEEP_IN, MAXIT_IN, NADJ_IN
      DOUBLE PRECISION EPS_IN, EPSACT_IN
      DOUBLE PRECISION WI_IN(8), RH_IN, TEMP_IN, CNTRL_IN(2)
      DOUBLE PRECISION WT_OUT(8), GAS_OUT(3), AERLIQ_OUT(15)
      DOUBLE PRECISION AERSLD_OUT(19), OTHER_OUT(9)
      CHARACTER*15 SCASI_OUT
      CHARACTER*16 SCASI_PAD
      INTEGER I, UIN, UOUT

      IF (COMMAND_ARGUMENT_COUNT() .LT. 2) THEN
         WRITE(*,*) 'Usage: eval_isorropia <in.bin> <out.bin>'
         STOP 1
      END IF
      CALL GET_COMMAND_ARGUMENT(1, IN_PATH)
      CALL GET_COMMAND_ARGUMENT(2, OUT_PATH)

      UIN = 11
      UOUT = 12
      OPEN(UNIT=UIN, FILE=TRIM(IN_PATH), ACCESS='STREAM',
     &     FORM='UNFORMATTED', STATUS='OLD')
      OPEN(UNIT=UOUT, FILE=TRIM(OUT_PATH), ACCESS='STREAM',
     &     FORM='UNFORMATTED', STATUS='REPLACE')

      READ(UIN) N_CASES, IACALC_IN, NSWEEP_IN, MAXIT_IN,
     &          EPS_IN, EPSACT_IN, NADJ_IN

      DO I = 1, N_CASES
         READ(UIN) WI_IN, RH_IN, TEMP_IN, CNTRL_IN
         CALL SETPARM(2, IACALC_IN, EPS_IN, MAXIT_IN, NSWEEP_IN,
     &                EPSACT_IN, 5, NADJ_IN)
         WT_OUT = 0.0D0
         GAS_OUT = 0.0D0
         AERLIQ_OUT = 0.0D0
         AERSLD_OUT = 0.0D0
         OTHER_OUT = 0.0D0
         SCASI_OUT = '               '
         CALL ISOROPIA(WI_IN, RH_IN, TEMP_IN, CNTRL_IN, WT_OUT,
     &                 GAS_OUT, AERLIQ_OUT, AERSLD_OUT, SCASI_OUT,
     &                 OTHER_OUT)
         SCASI_PAD = SCASI_OUT // ' '
         WRITE(UOUT) WT_OUT, GAS_OUT, AERLIQ_OUT, AERSLD_OUT,
     &               OTHER_OUT, WATER, GAMA, MOLALR, M0, NOFER,
     &               SCASI_PAD
      END DO

      CLOSE(UIN)
      CLOSE(UOUT)
      END PROGRAM EVAL_ISORROPIA_DRIVER
"""


def esatl_cmaq(t_k: np.ndarray) -> np.ndarray:
    """CMAQ saturation vapor pressure over liquid water [Pa] (const_mod.f90:164-178)."""
    tc = t_k - 273.15
    return 610.94 * np.exp(17.625 * tc / (tc + 243.04))


def compile_fortran_driver(src_dir: Path, build_dir: Path) -> Path:
    """Compile untouched CMAQ v6.0 ISORROPIA II sources with a stream I/O driver."""
    for req in ("isocom.f", "isofwd.f", "isorev.f", "isrpia.inc"):
        if not (src_dir / req).is_file():
            raise FileNotFoundError(f"Missing {req} in Fortran source dir: {src_dir}")
    build_dir.mkdir(parents=True, exist_ok=True)
    drv = build_dir / "eval_isorropia_driver.f"
    drv.write_text(_DRIVER_F)
    fc = os.environ.get("FC", "gfortran")
    objs = []
    for src in (src_dir / "isocom.f", src_dir / "isofwd.f", src_dir / "isorev.f", drv):
        obj = build_dir / f"{src.stem}.o"
        subprocess.run(
            [fc, "-O2", f"-I{src_dir}", "-ffixed-line-length-none", "-c", str(src), "-o", str(obj)],
            check=True,
            capture_output=True,
            text=True,
        )
        objs.append(str(obj))
    exe = build_dir / "eval_isorropia"
    subprocess.run([fc, "-O2", *objs, "-o", str(exe)], check=True, capture_output=True, text=True)
    return exe


def infer_scasi_from_ratios(wi: np.ndarray) -> str:
    """Fallback ISORROPIA II metastable subcase label if binary omits SCASI bytes."""
    w = np.maximum(wi, 1.0e-20)
    w = w.copy()
    w[2] = max(w[2], 1.0e-10)
    w[4] = max(w[4], 1.0e-10)
    if w[0] + w[1] + w[3] <= 1.0e-10:
        w[0] = 1.0e-10
        w[1] = 1.0e-10
    so4rat = (w[0] + w[2] + w[5] + w[6] + w[7]) / w[1]
    crnarat = (w[0] + w[5] + w[6] + w[7]) / w[1]
    crrat = (w[5] + w[6] + w[7]) / w[1]
    if so4rat < 1.0:
        return "K4"
    if so4rat < 2.0:
        return "L9"
    if crnarat < 2.0:
        return "O7"
    if crrat <= 2.0:
        return "M8"
    return "P13"


def run_fortran_isorropia(
    binary: Path,
    wi: np.ndarray,
    rhi: np.ndarray,
    tempi: np.ndarray,
    *,
    iacalc: int = 1,
    nsweep: int = 4,
    maxit: int = 100,
    eps: float = 1.0e-6,
    epsact: float = 5.0e-2,
    nadj: int = 1,
) -> list[dict]:
    """Run batch of forward metastable cases through compiled CMAQ Fortran ISORROPIA II."""
    n = len(rhi)
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.bin"
        out_p = Path(td) / "out.bin"
        with in_p.open("wb") as f:
            f.write(struct.pack("<iiiiddi", n, iacalc, nsweep, maxit, eps, epsact, nadj))
            for idx in range(n):
                f.write(np.asarray(wi[idx], dtype=np.float64).tobytes())
                # CNTRL(1)=0.0 (forward), CNTRL(2)=1.0 (metastable) -- mass_transfer.F:943-944
                f.write(struct.pack("<dddd", float(rhi[idx]), float(tempi[idx]), 0.0, 1.0))
        subprocess.run([str(binary), str(in_p), str(out_p)], check=True, capture_output=True, text=True)
        raw = out_p.read_bytes()

    fmt_with_scasi = "<124di16s"
    fmt_plain = "<124di"
    sz_scasi = struct.calcsize(fmt_with_scasi)
    sz_plain = struct.calcsize(fmt_plain)
    if len(raw) == n * sz_scasi:
        rec_fmt, rec_sz, has_scasi = fmt_with_scasi, sz_scasi, True
    elif len(raw) == n * sz_plain:
        rec_fmt, rec_sz, has_scasi = fmt_plain, sz_plain, False
    else:
        raise ValueError(f"Unexpected Fortran output size {len(raw)} for {n} cases")

    outputs = []
    for idx in range(n):
        vals = struct.unpack(rec_fmt, raw[idx * rec_sz : (idx + 1) * rec_sz])
        d = np.asarray(vals[:124], dtype=np.float64)
        scasi = (
            vals[125].decode("ascii", errors="replace").strip()
            if has_scasi
            else infer_scasi_from_ratios(wi[idx])
        )
        outputs.append(
            {
                "wt": d[0:8],
                "gas": d[8:11],
                "aerliq": d[11:26],
                "aersld": d[26:45],
                "other": d[45:54],
                "water": float(d[54]),
                "gama": d[55:78],
                "nofer": int(vals[124]),
                "scasi": scasi,
            }
        )
    return outputs


def discover_day_files(ref_dir: Path, met_dir: Path) -> list[dict]:
    """Match CCTM_CGRID*, METCRO3D*, and optional CCTM_ELMO1* files by YYYYMMDD / TFLAG."""
    cgrids = sorted(glob.glob(str(ref_dir / "**" / "*CGRID*.nc"), recursive=True))
    cgrids = [Path(p) for p in cgrids if "SA_CGRID" not in Path(p).name]
    if not cgrids:
        raise FileNotFoundError(f"No CCTM_CGRID*.nc found under {ref_dir}")

    mets = sorted(Path(p) for p in glob.glob(str(met_dir / "**" / "*METCRO3D*.nc"), recursive=True))
    if not mets:
        raise FileNotFoundError(f"No METCRO3D*.nc found under {met_dir}")

    elmos = sorted(Path(p) for p in glob.glob(str(ref_dir / "**" / "*ELMO1*.nc"), recursive=True))

    # Index METCRO3D files by available TFLAG (YYYYDDD, HHMMSS)
    met_index: dict[tuple[int, int], tuple[Path, int]] = {}
    for mp in mets:
        with netCDF4.Dataset(mp) as ds:
            tf = ds.variables["TFLAG"][:, 0, :]
            for tidx in range(tf.shape[0]):
                key = (int(tf[tidx, 0]), int(tf[tidx, 1]))
                # Prefer the file where the timestamp is the final step (tidx > 0) for consistency
                if key not in met_index or tidx > 0:
                    met_index[key] = (mp, tidx)

    days = []
    for cg_p in cgrids:
        m = re.search(r"(20\d{6})", cg_p.name)
        day_tag = m.group(1) if m else cg_p.stem
        with netCDF4.Dataset(cg_p) as cg:
            tflag = (int(cg.variables["TFLAG"][0, 0, 0]), int(cg.variables["TFLAG"][0, 0, 1]))
        if tflag not in met_index:
            raise KeyError(f"No METCRO3D timestamp matching CGRID {cg_p.name} TFLAG={tflag}")
        met_p, mt_idx = met_index[tflag]
        elmo_p = next((ep for ep in elmos if day_tag in ep.name), None)
        days.append(
            {
                "day": day_tag,
                "tflag": tflag,
                "cgrid_path": cg_p,
                "met_path": met_p,
                "met_tidx": mt_idx,
                "elmo_path": elmo_p,
            }
        )
    return days


def load_day_fields(entry: dict) -> dict:
    """Load 3D CGRID + METCRO3D + optional ELMO1 and build exact CMAQ v6.0 ISORROPIA inputs."""
    with netCDF4.Dataset(entry["cgrid_path"]) as cg, netCDF4.Dataset(entry["met_path"]) as met:
        mt_idx = entry["met_tidx"]
        ta = np.asarray(met.variables["TA"][mt_idx], dtype=np.float64)
        qv = np.asarray(met.variables["QV"][mt_idx], dtype=np.float64)
        pres = np.asarray(met.variables["PRES"][mt_idx], dtype=np.float64)
        dens = np.asarray(met.variables["DENS"][mt_idx], dtype=np.float64)

        # aero_driver.F:340-342 and mass_transfer.F:426-427
        h2osatvp = esatl_cmaq(ta)
        h2ovp = pres * qv / (EPSWATER + qv)
        airrh = np.clip(h2ovp / h2osatvp, 0.005, 0.99)
        rhi = np.minimum(0.95, airrh)

        # AERO_DATA.F:1427-1432 (EXTRACT_AERO floors aerosol species at CONMIN = 1e-23 ug/m3)
        def aer(name: str) -> np.ndarray:
            return np.maximum(np.asarray(cg.variables[name][0], dtype=np.float64), CONMIN)

        # PRECURSOR_DATA.F:419-431 (EXTRACT_PRECURSOR converts ppmV -> ug/m3, floors at 1e-30 ug/m3)
        def gas_ugm3(name: str, mw: float) -> np.ndarray:
            ppm = np.asarray(cg.variables[name][0], dtype=np.float64)
            return np.maximum(ppm * (dens * INV_MWAIR) * mw, MIN_GASCONC)

        # mass_transfer.F:916-941 (fine-mode I+J equilibrium modes + gas precursors -> mol/m3)
        wi = np.stack(
            [
                (aer("ANAI") + aer("ANAJ")) * 1.0e-6 / MW_NA,
                (aer("ASO4I") + aer("ASO4J")) * 1.0e-6 / MW_SO4,
                (aer("ANH4I") + aer("ANH4J")) * 1.0e-6 / MW_NH4
                + gas_ugm3("NH3", MW_NH3) * 1.0e-6 / MW_NH3,
                (aer("ANO3I") + aer("ANO3J")) * 1.0e-6 / MW_NO3
                + gas_ugm3("HNO3", MW_HNO3) * 1.0e-6 / MW_HNO3,
                (aer("ACLI") + aer("ACLJ")) * 1.0e-6 / MW_CL
                + gas_ugm3("HCL", MW_HCL) * 1.0e-6 / MW_HCL,
                aer("ACAJ") * 1.0e-6 / MW_CA,
                aer("AKJ") * 1.0e-6 / MW_K,
                aer("AMGJ") * 1.0e-6 / MW_MG,
            ],
            axis=-1,
        )

        cgrid_h2o_ug = np.asarray(cg.variables["AH2OI"][0], dtype=np.float64) + np.asarray(
            cg.variables["AH2OJ"][0], dtype=np.float64
        )
        cgrid_h3op_ug = np.asarray(cg.variables["AH3OPI"][0], dtype=np.float64) + np.asarray(
            cg.variables["AH3OPJ"][0], dtype=np.float64
        )
        cgrid_hplus_mol = cgrid_h3op_ug * 1.0e-6 / MW_H3OP

    elmo_data = None
    if entry["elmo_path"] is not None:
        with netCDF4.Dataset(entry["elmo_path"]) as elmo:
            elmo_data = {
                "pmf_ph_h23": np.asarray(elmo.variables["PMF_PH"][-1, 0], dtype=np.float64),
                "pmf_h2o_h23": np.asarray(elmo.variables["PMF_H2O"][-1, 0], dtype=np.float64),
                "pmf_ph_h00": np.asarray(elmo.variables["PMF_PH"][0, 0], dtype=np.float64),
                "pmf_h2o_h00": np.asarray(elmo.variables["PMF_H2O"][0, 0], dtype=np.float64),
                "rh_h23": np.asarray(elmo.variables["RH"][-1, 0], dtype=np.float64),
                "tflag_h23": (
                    int(elmo.variables["TFLAG"][-1, 0, 0]),
                    int(elmo.variables["TFLAG"][-1, 0, 1]),
                ),
                "tflag_h00": (
                    int(elmo.variables["TFLAG"][0, 0, 0]),
                    int(elmo.variables["TFLAG"][0, 0, 1]),
                ),
            }

    return {
        **entry,
        "ta": ta,
        "qv": qv,
        "pres": pres,
        "dens": dens,
        "airrh": airrh,
        "rhi": rhi,
        "wi": wi,
        "cgrid_h2o_kg": cgrid_h2o_ug * 1.0e-9,
        "cgrid_hplus_mol": cgrid_hplus_mol,
        "elmo": elmo_data,
    }


def select_stratified_cells(days: list[dict], target_n: int = 200, seed: int = 42) -> list[dict]:
    """Select ~target_n cells stratified by day, layer, RH, NH4 regime, and sea-salt influence."""
    rng = np.random.default_rng(seed)
    layer_defs = [
        ("surface", np.arange(0, 1)),     # Layer 0 (matches ELMO1 LAY=1)
        ("mid", np.arange(10, 23)),       # ~0.7 to ~4 km
        ("upper", np.arange(25, 35)),     # ~6 to ~20 km
    ]
    rh_defs = [
        ("<40", 0.0, 0.40),
        ("40-70", 0.40, 0.70),
        ("70-90", 0.70, 0.90),
        (">90", 0.90, 1.01),
    ]

    strata = []
    for d_idx, d in enumerate(days):
        wi = d["wi"]
        airrh = d["airrh"]
        nh4_so4 = wi[..., 2] / np.maximum(wi[..., 1], 1.0e-30)
        na_so4 = wi[..., 0] / np.maximum(wi[..., 1], 1.0e-30)
        so4rat = (wi[..., 0] + wi[..., 2] + wi[..., 5] + wi[..., 6] + wi[..., 7]) / np.maximum(
            wi[..., 1], 1.0e-30
        )
        crrat = (wi[..., 5] + wi[..., 6] + wi[..., 7]) / np.maximum(wi[..., 1], 1.0e-30)
        for lname, lays in layer_defs:
            lmask = np.zeros(airrh.shape, dtype=bool)
            lmask[lays, :, :] = True
            for rhname, rlo, rhi_b in rh_defs:
                rmask = (airrh >= rlo) & (airrh < rhi_b)
                for nh4name, nmask in (("nh4_poor", nh4_so4 < 2.0), ("nh4_rich", nh4_so4 >= 2.0)):
                    for ssname, smask in (("sea_salt", na_so4 >= 0.5), ("continental", na_so4 < 0.5)):
                        m = lmask & rmask & nmask & smask
                        coords = np.argwhere(m)
                        if len(coords) > 0:
                            sr_coords = coords[so4rat[coords[:, 0], coords[:, 1], coords[:, 2]] < 2.0]
                            p13_coords = coords[crrat[coords[:, 0], coords[:, 1], coords[:, 2]] > 2.0]
                            strata.append(
                                (d_idx, lname, rhname, nh4name, ssname, coords, sr_coords, p13_coords)
                            )

    # Allocate quotas across non-empty strata to hit target_n cleanly
    n_strata = len(strata)
    base = max(1, target_n // n_strata)
    quotas = [base] * n_strata
    rem_total = target_n - sum(quotas)
    # Distribute remainder prioritizing surface and RH <40% strata for balanced marginals
    priority = sorted(
        range(n_strata),
        key=lambda i: (
            0 if strata[i][1] == "surface" else (1 if strata[i][2] == "<40" else 2),
            -len(strata[i][5]),
            i,
        ),
    )
    for k in range(max(0, rem_total)):
        quotas[priority[k % n_strata]] += 1

    selected: list[dict] = []
    seen: set[tuple[int, int, int, int]] = set()
    for (d_idx, lname, rhname, nh4name, ssname, coords, sr_coords, p13_coords), q in zip(
        strata, quotas
    ):
        chosen: list[np.ndarray] = []
        # Guarantee representation of true sulfate-rich (SO4RAT < 2) and crustal (CRRAT > 2) when present
        for special in (sr_coords, p13_coords):
            if len(special) > 0 and len(chosen) < q:
                c = special[int(rng.integers(len(special)))]
                key = (d_idx, int(c[0]), int(c[1]), int(c[2]))
                if key not in seen:
                    seen.add(key)
                    chosen.append(c)
        if len(chosen) < q:
            perm = rng.permutation(len(coords))
            for idx_c in perm:
                c = coords[idx_c]
                key = (d_idx, int(c[0]), int(c[1]), int(c[2]))
                if key not in seen:
                    seen.add(key)
                    chosen.append(c)
                    if len(chosen) >= q:
                        break
        for c in chosen:
            selected.append(
                {
                    "day_idx": d_idx,
                    "day": days[d_idx]["day"],
                    "tflag": list(days[d_idx]["tflag"]),
                    "lay": int(c[0]),
                    "row": int(c[1]),
                    "col": int(c[2]),
                    "layer_bin": lname,
                    "rh_bin": rhname,
                    "nh4_bin": nh4name,
                    "seasalt_bin": ssname,
                }
            )
    return selected


def compute_qk_ratios(al: np.ndarray, gas: np.ndarray, water: float, gama: np.ndarray, temp: float) -> dict:
    """Evaluate Q/K equilibrium ratios (1.0 = exact simultaneous equilibrium)."""
    ln_k1, ln_k21, ln_k22, ln_k3, _, ln_k4, _, ln_kw = [
        float(x) for x in calc_equilibrium_log_constants(jnp.asarray(temp, dtype=jnp.float64))
    ]
    k1 = np.exp(ln_k1)
    k2 = np.exp(ln_k21 + ln_k22)
    k3 = np.exp(ln_k3)
    k4 = np.exp(ln_k4)
    kw = np.exp(ln_kw)
    rt = R_GAS_ISO * temp
    a1 = k1 * water * (gama[7] ** 2) / max(gama[6] ** 3, 1.0e-300)
    a4 = (k2 / kw) * rt * (gama[9] / max(gama[4], 1.0e-300)) ** 2
    a5 = k4 * rt * (water / max(gama[9], 1.0e-300)) ** 2
    a6 = k3 * rt * (water / max(gama[10], 1.0e-300)) ** 2
    h, nh4, cl, so4, hso4, no3 = al[0], al[2], al[3], al[4], al[5], al[6]
    gnh3, ghno3, ghcl = gas[0], gas[1], gas[2]
    return {
        "HSO4": (h * so4 / hso4) / a1 if hso4 > 1.0e-30 else np.nan,
        "NH3": (nh4 / (gnh3 * h)) / a4 if (gnh3 > 1.0e-30 and h > 1.0e-30) else np.nan,
        "HNO3": (h * no3 / ghno3) / a5 if ghno3 > 1.0e-30 else np.nan,
        "HCl": (h * cl / ghcl) / a6 if ghcl > 1.0e-30 else np.nan,
    }


def rel_pct(j: np.ndarray, f: np.ndarray, floor: float = 1.0e-15) -> np.ndarray:
    """Percent relative difference (J - F) / F, masked where both are below floor."""
    valid = np.maximum(np.abs(f), np.abs(j)) > floor
    denom = np.where(np.abs(f) > floor, f, np.nan)
    return np.where(valid, 100.0 * (j - f) / denom, np.nan)


def summ_str(arr: np.ndarray, *, signed_med: bool = True) -> str:
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return "   n/a   |   n/a   |   n/a  "
    med = float(np.median(v)) if signed_med else float(np.median(np.abs(v)))
    p95 = float(np.quantile(np.abs(v), 0.95))
    mx = float(np.max(np.abs(v)))
    return f"{med:+8.3f} | {p95:7.3f} | {mx:7.3f}"


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    ref_dir = Path(sys.argv[1])
    met_dir = Path(sys.argv[2])
    ftn_arg = Path(sys.argv[3])
    out_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    target_n = int(sys.argv[5]) if len(sys.argv) > 5 else 200

    tmp_build_ctx = None
    if ftn_arg.is_dir():
        tmp_build_ctx = tempfile.TemporaryDirectory()
        ftn_bin = compile_fortran_driver(ftn_arg, Path(tmp_build_ctx.name))
    else:
        ftn_bin = ftn_arg
        if not ftn_bin.is_file():
            raise FileNotFoundError(f"Fortran ISORROPIA binary not found: {ftn_bin}")

    try:
        day_entries = discover_day_files(ref_dir, met_dir)
        days = [load_day_fields(e) for e in day_entries]
        selected = select_stratified_cells(days, target_n=target_n, seed=42)
        n = len(selected)

        # Verify isorropia_reverse_bugfix invariance for fine-mode forward call
        c_false = isorropia_compat_from_config(isorropia_reverse_bugfix=False)
        c_true = isorropia_compat_from_config(isorropia_reverse_bugfix=True)
        assert c_false.calcm8 == c_true.calcm8 is True
        print(
            f"Loaded {len(days)} days; selected {n} stratified cells. "
            f"isorropia_reverse_bugfix: calcm8={c_false.calcm8} (False) vs {c_true.calcm8} (True) "
            f"-> does NOT affect fine-mode forward call (reverse_activity={c_false.reverse_activity} vs {c_true.reverse_activity} is coarse-mode only)."
        )
        for k in ("day", "layer_bin", "rh_bin", "nh4_bin", "seasalt_bin"):
            vals, cnts = np.unique([s[k] for s in selected], return_counts=True)
            print(f"  stratum {k:11s}: {dict(zip(vals.tolist(), cnts.tolist()))}")

        wi_arr = np.zeros((n, 8), dtype=np.float64)
        rhi_arr = np.zeros(n, dtype=np.float64)
        airrh_arr = np.zeros(n, dtype=np.float64)
        t_arr = np.zeros(n, dtype=np.float64)
        cg_h_arr = np.zeros(n, dtype=np.float64)
        cg_w_arr = np.zeros(n, dtype=np.float64)
        elmo_ph_h23 = np.full(n, np.nan, dtype=np.float64)
        elmo_w_h23 = np.full(n, np.nan, dtype=np.float64)
        elmo_ph_next_h00 = np.full(n, np.nan, dtype=np.float64)
        elmo_w_next_h00 = np.full(n, np.nan, dtype=np.float64)

        for i, s in enumerate(selected):
            d = days[s["day_idx"]]
            l, r, c = s["lay"], s["row"], s["col"]
            wi_arr[i] = d["wi"][l, r, c]
            rhi_arr[i] = d["rhi"][l, r, c]
            airrh_arr[i] = d["airrh"][l, r, c]
            t_arr[i] = d["ta"][l, r, c]
            cg_h_arr[i] = d["cgrid_hplus_mol"][l, r, c]
            cg_w_arr[i] = d["cgrid_h2o_kg"][l, r, c]
            if l == 0 and d["elmo"] is not None:
                elmo_ph_h23[i] = d["elmo"]["pmf_ph_h23"][r, c]
                elmo_w_h23[i] = d["elmo"]["pmf_h2o_h23"][r, c] * 1.0e-9
                if s["day_idx"] + 1 < len(days) and days[s["day_idx"] + 1]["elmo"] is not None:
                    elmo_ph_next_h00[i] = days[s["day_idx"] + 1]["elmo"]["pmf_ph_h00"][r, c]
                    elmo_w_next_h00[i] = days[s["day_idx"] + 1]["elmo"]["pmf_h2o_h00"][r, c] * 1.0e-9

        # Run Fortran CMAQ production defaults (BLKISO: IACALC=1, NSWEEP=4, MAXIT=100, EPS=1e-6, EPSACT=5e-2)
        ftn_prod = run_fortran_isorropia(
            ftn_bin, wi_arr, rhi_arr, t_arr, iacalc=1, nsweep=4, maxit=100, eps=1.0e-6, epsact=5.0e-2, nadj=1
        )
        # Also run tight analytic Fortran (IACALC=0, NSWEEP=30) to separate table/sweep error from subcase physics
        ftn_tight = run_fortran_isorropia(
            ftn_bin, wi_arr, rhi_arr, t_arr, iacalc=0, nsweep=30, maxit=200, eps=1.0e-10, epsact=1.0e-6, nadj=1
        )
        # Run CMAQ-JAX forward metastable ISORROPIA II (float64) under both sulfate_poor modes
        jax_out = isorropia_forward(
            jnp.asarray(wi_arr, dtype=jnp.float64),
            jnp.asarray(rhi_arr, dtype=jnp.float64),
            jnp.asarray(t_arr, dtype=jnp.float64),
            cmaq_iso_compat=True,
            sulfate_poor="cmaq",
        )
        jax_exact = isorropia_forward(
            jnp.asarray(wi_arr, dtype=jnp.float64),
            jnp.asarray(rhi_arr, dtype=jnp.float64),
            jnp.asarray(t_arr, dtype=jnp.float64),
            cmaq_iso_compat=True,
            sulfate_poor="exact",
        )

        f_al = np.array([o["aerliq"] for o in ftn_prod])
        f_gas = np.array([o["gas"] for o in ftn_prod])
        f_w = np.array([o["water"] for o in ftn_prod])
        f_ph = -np.log10(np.maximum(f_al[:, 0], 1.0e-300) / np.maximum(f_w, 1.0e-300))

        ft_al = np.array([o["aerliq"] for o in ftn_tight])
        ft_w = np.array([o["water"] for o in ftn_tight])
        ft_ph = -np.log10(np.maximum(ft_al[:, 0], 1.0e-300) / np.maximum(ft_w, 1.0e-300))

        j_al = np.asarray(jax_out.aerliq, dtype=np.float64)
        j_gas = np.asarray(jax_out.gas, dtype=np.float64)
        j_w = np.asarray(jax_out.water, dtype=np.float64)
        j_ph = -np.log10(np.maximum(j_al[:, 0], 1.0e-300) / np.maximum(j_w, 1.0e-300))
        j_res = np.asarray(jax_out.residual_norm, dtype=np.float64)

        je_al = np.asarray(jax_exact.aerliq, dtype=np.float64)
        je_w = np.asarray(jax_exact.water, dtype=np.float64)
        je_ph = -np.log10(np.maximum(je_al[:, 0], 1.0e-300) / np.maximum(je_w, 1.0e-300))
        je_res = np.asarray(jax_exact.residual_norm, dtype=np.float64)

        scasis = np.array([o["scasi"] for o in ftn_prod])
        wet = f_w > ELMO_H2O_THRESH_KG

        # Ratios and distance to ISORROPIA II regime boundaries
        so4_safe = np.maximum(wi_arr[:, 1], 1.0e-30)
        so4rat = (wi_arr[:, 0] + wi_arr[:, 2] + wi_arr[:, 5] + wi_arr[:, 6] + wi_arr[:, 7]) / so4_safe
        crnarat = (wi_arr[:, 0] + wi_arr[:, 5] + wi_arr[:, 6] + wi_arr[:, 7]) / so4_safe
        crrat = (wi_arr[:, 5] + wi_arr[:, 6] + wi_arr[:, 7]) / so4_safe
        dist_bdy = np.minimum.reduce(
            [np.abs(so4rat - 1.0), np.abs(so4rat - 2.0), np.abs(crnarat - 2.0), np.abs(crrat - 2.0)]
        )

        # Core difference metrics (JAX - Fortran_prod)
        d_ph = j_ph - f_ph
        d_ph_tight = j_ph - ft_ph
        d_log10_h = np.log10(np.maximum(j_al[:, 0], 1.0e-300) / np.maximum(f_al[:, 0], 1.0e-300))
        d_w_pct = rel_pct(j_w, f_w, floor=1.0e-18)
        f_fhso4 = f_al[:, 5] / np.maximum(f_al[:, 4] + f_al[:, 5], 1.0e-30)
        j_fhso4 = j_al[:, 5] / np.maximum(j_al[:, 4] + j_al[:, 5], 1.0e-30)
        d_fhso4 = j_fhso4 - f_fhso4

        # Particulate & gas relative differences (normalized by total component WI to avoid 0/0 blowups,
        # AND direct relative % where phase holds > 1% of component)
        d_nh4_tot_pct = 100.0 * (j_al[:, 2] - f_al[:, 2]) / np.maximum(wi_arr[:, 2], 1.0e-30)
        d_no3_tot_pct = 100.0 * (j_al[:, 6] - f_al[:, 6]) / np.maximum(wi_arr[:, 3], 1.0e-30)
        d_cl_tot_pct = 100.0 * (j_al[:, 3] - f_al[:, 3]) / np.maximum(wi_arr[:, 4], 1.0e-30)
        d_nh3_tot_pct = 100.0 * (j_gas[:, 0] - f_gas[:, 0]) / np.maximum(wi_arr[:, 2], 1.0e-30)
        d_hno3_tot_pct = 100.0 * (j_gas[:, 1] - f_gas[:, 1]) / np.maximum(wi_arr[:, 3], 1.0e-30)
        d_hcl_tot_pct = 100.0 * (j_gas[:, 2] - f_gas[:, 2]) / np.maximum(wi_arr[:, 4], 1.0e-30)

        print(
            f"\nMax JAX residual_norm across all {n} cells: "
            f"cmaq={j_res.max():.3e}, exact={je_res.max():.3e}"
        )
        print(f"Wet cells (W_ftn > 0.01 ug/m3): {wet.sum()} / {n}")
        u_sc, c_sc = np.unique(scasis, return_counts=True)
        print("Fortran SCASI distribution:", dict(zip(u_sc.tolist(), c_sc.tolist())))

        def print_bin_table(title: str, groups: list[tuple[str, np.ndarray]]):
            print(f"\n=== {title} (JAX - Fortran_prod; med / p95|d| / max|d|) ===")
            hdr = (
                f"{'bin':16s} {'n':>3s} | {'d_pH (med|p95|max)':^28s} | {'d_log10H (med|p95|max)':^28s} | "
                f"{'d_W% (med|p95|max)':^28s} | {'d_fHSO4 (med|p95|max)':^28s}"
            )
            print(hdr)
            print("-" * len(hdr))
            for label, mask in groups:
                if mask.sum() == 0:
                    continue
                print(
                    f"{label:16s} {int(mask.sum()):3d} | {summ_str(d_ph[mask])} | "
                    f"{summ_str(d_log10_h[mask])} | {summ_str(d_w_pct[mask])} | {summ_str(d_fhso4[mask])}"
                )

            hdr2 = (
                f"{'bin':16s} {'n':>3s} | {'dNH4/W3% (med|p95|max)':^28s} | {'dNO3/W4% (med|p95|max)':^28s} | "
                f"{'dCl/W5% (med|p95|max)':^28s} | {'dNH3/W3% (med|p95|max)':^28s} | "
                f"{'dHNO3/W4% (med|p95|max)':^28s} | {'dHCl/W5% (med|p95|max)':^28s}"
            )
            print("\n" + hdr2)
            print("-" * len(hdr2))
            for label, mask in groups:
                if mask.sum() == 0:
                    continue
                print(
                    f"{label:16s} {int(mask.sum()):3d} | {summ_str(d_nh4_tot_pct[mask])} | "
                    f"{summ_str(d_no3_tot_pct[mask])} | {summ_str(d_cl_tot_pct[mask])} | "
                    f"{summ_str(d_nh3_tot_pct[mask])} | {summ_str(d_hno3_tot_pct[mask])} | "
                    f"{summ_str(d_hcl_tot_pct[mask])}"
                )

        # Build bin masks
        layer_bins = np.array([s["layer_bin"] for s in selected])
        rh_bins = np.array([s["rh_bin"] for s in selected])
        nh4_bins = np.array([s["nh4_bin"] for s in selected])
        ss_bins = np.array([s["seasalt_bin"] for s in selected])
        day_bins = np.array([s["day"] for s in selected])

        all_groups = [
            ("ALL (all cells)", np.ones(n, dtype=bool)),
            ("ALL (wet>0.01ug)", wet),
            ("layer:surface", layer_bins == "surface"),
            ("layer:mid", layer_bins == "mid"),
            ("layer:upper", layer_bins == "upper"),
            ("RH:<40%", rh_bins == "<40"),
            ("RH:40-70%", rh_bins == "40-70"),
            ("RH:70-90%", rh_bins == "70-90"),
            ("RH:>90%", rh_bins == ">90"),
            ("NH4:poor(<2)", nh4_bins == "nh4_poor"),
            ("NH4:rich(>=2)", nh4_bins == "nh4_rich"),
            ("Na:sea_salt", ss_bins == "sea_salt"),
            ("Na:continental", ss_bins == "continental"),
            *[(f"day:{d['day']}", day_bins == d["day"]) for d in days],
            *[(f"SCASI:{sc}", scasis == sc) for sc in u_sc],
            ("bdy:near(<0.25)", dist_bdy < 0.25),
            ("bdy:interior", dist_bdy >= 0.25),
            ("O7:near(<0.25)", (scasis == "O7") & (dist_bdy < 0.25)),
            ("O7:interior", (scasis == "O7") & (dist_bdy >= 0.25)),
            ("O7:surface", (scasis == "O7") & (layer_bins == "surface")),
        ]
        print_bin_table("Per-bin Summary", all_groups)

        # Also compare JAX (cmaq & exact) vs Fortran_tight and Fortran_prod on pH
        print("\n=== pH Comparison: cmaq vs exact, and Fortran tight (IACALC=0) vs prod (IACALC=1) ===")
        for label, mask in [
            ("ALL", np.ones(n, dtype=bool)),
            ("wet", wet),
            ("surface", layer_bins == "surface"),
            ("mid", layer_bins == "mid"),
            ("upper", layer_bins == "upper"),
            ("SCASI:O7", scasis == "O7"),
            ("SCASI:O7 sfc", (scasis == "O7") & (layer_bins == "surface")),
            ("SCASI:M8", scasis == "M8"),
            ("SCASI:L9", scasis == "L9"),
            ("SCASI:P13", scasis == "P13"),
        ]:
            if mask.sum() == 0:
                continue
            print(
                f"  {label:14s} (n={int(mask.sum()):3d}) | cmaq-Fp: {summ_str(d_ph[mask])} | "
                f"cmaq-Ft: {summ_str(d_ph_tight[mask])} | exact-Fp: {summ_str((je_ph - f_ph)[mask])} | "
                f"Ft-Fp: {summ_str((ft_ph - f_ph)[mask])}"
            )

        # List exempt cold upper-layer O7 cells where Fortran root-finding fails
        ftn_fail_idx = []
        for idx in range(n):
            if scasis[idx] != "O7" or layer_bins[idx] != "upper":
                continue
            qk_fp = compute_qk_ratios(f_al[idx], f_gas[idx], f_w[idx], ftn_prod[idx]["gama"], t_arr[idx])
            qk_ft = compute_qk_ratios(
                ft_al[idx], ftn_tight[idx]["gas"], ft_w[idx], ftn_tight[idx]["gama"], t_arr[idx]
            )
            bad_fp = (
                (abs(ft_ph[idx] - f_ph[idx]) > 0.5)
                or (np.isfinite(qk_fp["HNO3"]) and (qk_fp["HNO3"] < 0.2 or qk_fp["HNO3"] > 5.0))
                or (np.isfinite(qk_fp["HCl"]) and (qk_fp["HCl"] < 0.2 or qk_fp["HCl"] > 5.0))
                or (np.isfinite(qk_ft["HNO3"]) and (qk_ft["HNO3"] < 0.2 or qk_ft["HNO3"] > 5.0))
            )
            if bad_fp and abs(d_ph[idx]) > 0.25:
                ftn_fail_idx.append((idx, qk_fp, qk_ft))
        print(f"\n=== Exempt Cold Upper-Layer O7 Cells with Fortran Root-Finding Failure (n={len(ftn_fail_idx)}) ===")
        for idx, qk_fp, qk_ft in sorted(ftn_fail_idx, key=lambda x: -abs(d_ph[x[0]])):
            s = selected[idx]
            print(
                f"  {s['day']} (L={s['lay']:2d},R={s['row']:2d},C={s['col']:2d}) T={t_arr[idx]:.2f}K RHI={rhi_arr[idx]:.4f} "
                f"Fp={f_ph[idx]:+.3f} Ft={ft_ph[idx]:+.3f} J_cmaq={j_ph[idx]:+.3f} d(J-Fp)={d_ph[idx]:+.3f} "
                f"Q/K_Fp(HNO3={qk_fp['HNO3']:.2g},HCl={qk_fp['HCl']:.2g}) "
                f"Q/K_Ft(HNO3={qk_ft['HNO3']:.2g},HCl={qk_ft['HCl']:.2g})"
            )
        o7_non_exempt = (scasis == "O7") & (~np.isin(np.arange(n), [x[0] for x in ftn_fail_idx]))
        print(
            f"  O7 excluding {len(ftn_fail_idx)} exempt cold upper-layer Fortran failures (n={int(o7_non_exempt.sum())}):\n"
            f"    cmaq - Fp: {summ_str(d_ph[o7_non_exempt])} | med|d|={np.median(np.abs(d_ph[o7_non_exempt])):.4f}\n"
            f"    cmaq - Ft: {summ_str(d_ph_tight[o7_non_exempt])} | med|d|={np.median(np.abs(d_ph_tight[o7_non_exempt])):.4f}"
        )

        # 10 worst cells by |d_ph|
        order = np.argsort(-np.abs(d_ph))
        print("\n=== 10 Worst Cells by |pH_JAX - pH_Fortran(prod)| ===")
        for rank, idx in enumerate(order[:10], 1):
            s = selected[idx]
            w = wi_arr[idx]
            qk_f = compute_qk_ratios(f_al[idx], f_gas[idx], f_w[idx], ftn_prod[idx]["gama"], t_arr[idx])
            qk_j = compute_qk_ratios(j_al[idx], j_gas[idx], j_w[idx], np.asarray(jax_out.gama[idx]), t_arr[idx])
            print(
                f"#{rank:2d} {s['day']} (L={s['lay']:2d},R={s['row']:2d},C={s['col']:2d}) [{s['layer_bin']}/{s['rh_bin']}/{s['nh4_bin']}/{s['seasalt_bin']}] "
                f"SCASI={scasis[idx]} AIRRH={airrh_arr[idx]:.4f} RHI={rhi_arr[idx]:.4f} T={t_arr[idx]:.2f}K "
                f"SO4RAT={so4rat[idx]:.2f} CRNA={crnarat[idx]:.2f} CR={crrat[idx]:.2f} dist_bdy={dist_bdy[idx]:.2f}"
            )
            print(
                f"    WI [mol/m3]: Na={w[0]:.3e} SO4={w[1]:.3e} NH4={w[2]:.3e} NO3={w[3]:.3e} "
                f"Cl={w[4]:.3e} Ca={w[5]:.3e} K={w[6]:.3e} Mg={w[7]:.3e}"
            )
            print(
                f"    pH: Fp={f_ph[idx]:+.3f} Ft={ft_ph[idx]:+.3f} J={j_ph[idx]:+.3f} d(J-Fp)={d_ph[idx]:+.3f} | "
                f"W[ug/m3]: Fp={f_w[idx]*1e9:.4g} J={j_w[idx]*1e9:.4g} | f_HSO4: Fp={f_fhso4[idx]:.4f} J={j_fhso4[idx]:.4f}"
            )
            print(
                f"    Q/K Fp: HSO4={qk_f['HSO4']:.3g} NH3={qk_f['NH3']:.3g} HNO3={qk_f['HNO3']:.3g} HCl={qk_f['HCl']:.3g} | "
                f"Q/K J: HSO4={qk_j['HSO4']:.3g} NH3={qk_j['NH3']:.3g} HNO3={qk_j['HNO3']:.3g} HCl={qk_j['HCl']:.3g}"
            )

        # Consistency check vs EPA CGRID (instantaneous) & ELMO1 (hourly average, Layer 1)
        cg_ph = -np.log10(np.maximum(cg_h_arr, 1.0e-300) / np.maximum(cg_w_arr, 1.0e-300))
        cg_wet = wet & (cg_w_arr > ELMO_H2O_THRESH_KG)
        print("\n=== Consistency Check: Fortran ISORROPIA(prod) vs EPA Outputs ===")
        print(
            f"  vs CGRID instantaneous (wet n={int(cg_wet.sum())}, all layers, same 00:00Z timestamp):\n"
            f"    pH_F - pH_CGRID : {summ_str((f_ph - cg_ph)[cg_wet])}\n"
            f"    W_F vs W_CGRID %: {summ_str(rel_pct(f_w, cg_w_arr, 1e-18)[cg_wet])}\n"
            f"    log10(H_F/H_CG) : {summ_str(np.log10(np.maximum(f_al[:,0],1e-300)/np.maximum(cg_h_arr,1e-300))[cg_wet])}"
        )
        sfc_cg = cg_wet & (layer_bins == "surface")
        print(
            f"  vs CGRID instantaneous (surface L=0 wet n={int(sfc_cg.sum())}):\n"
            f"    pH_F - pH_CGRID : {summ_str((f_ph - cg_ph)[sfc_cg])}\n"
            f"    W_F vs W_CGRID %: {summ_str(rel_pct(f_w, cg_w_arr, 1e-18)[sfc_cg])}"
        )
        elmo_valid = (layer_bins == "surface") & wet & np.isfinite(elmo_ph_h23) & (elmo_ph_h23 > -100.0)
        if elmo_valid.sum() > 0:
            print(
                f"  vs ELMO1 Layer-1 hour 23-24Z average (surface n={int(elmo_valid.sum())}):\n"
                f"    pH_F - PMF_PH   : {summ_str((f_ph - elmo_ph_h23)[elmo_valid])}\n"
                f"    pH_CG - PMF_PH  : {summ_str((cg_ph - elmo_ph_h23)[elmo_valid])}\n"
                f"    W_F vs PMF_H2O% : {summ_str(rel_pct(f_w, elmo_w_h23, 1e-18)[elmo_valid])}"
            )
        elmo_mid_valid = elmo_valid & np.isfinite(elmo_ph_next_h00) & (elmo_ph_next_h00 > -100.0)
        if elmo_mid_valid.sum() > 0:
            mid_ph = 0.5 * (elmo_ph_h23 + elmo_ph_next_h00)
            mid_w = 0.5 * (elmo_w_h23 + elmo_w_next_h00)
            print(
                f"  vs ELMO1 Day1 straddling mean 0.5*(h23+next_h00) (surface n={int(elmo_mid_valid.sum())}):\n"
                f"    pH_F - mid_PH   : {summ_str((f_ph - mid_ph)[elmo_mid_valid])}\n"
                f"    pH_CG - mid_PH  : {summ_str((cg_ph - mid_ph)[elmo_mid_valid])}\n"
                f"    W_F vs mid_H2O% : {summ_str(rel_pct(f_w, mid_w, 1e-18)[elmo_mid_valid])}"
            )

        # Domain-representative surface (L=0, stride-2 = 2000 cells/day) check
        # comparing cmaq (default) and exact against Fortran prod (IACALC=1) and tight (IACALC=0).
        print("\n=== Domain-Representative Surface (L=0, stride-2) Fine-Mode pH & NH4/NH3 Shift ===")
        for d in days:
            wi_s = d["wi"][0, ::2, ::2].reshape(-1, 8)
            rh_s = d["rhi"][0, ::2, ::2].reshape(-1)
            ta_s = d["ta"][0, ::2, ::2].reshape(-1)
            fo_s = run_fortran_isorropia(
                ftn_bin, wi_s, rh_s, ta_s, iacalc=1, nsweep=4, maxit=100, eps=1.0e-6, epsact=5.0e-2, nadj=1
            )
            ft_s = run_fortran_isorropia(
                ftn_bin, wi_s, rh_s, ta_s, iacalc=0, nsweep=30, maxit=200, eps=1.0e-10, epsact=1.0e-6, nadj=1
            )
            jo_c = isorropia_forward(
                jnp.asarray(wi_s, dtype=jnp.float64),
                jnp.asarray(rh_s, dtype=jnp.float64),
                jnp.asarray(ta_s, dtype=jnp.float64),
                cmaq_iso_compat=True,
                sulfate_poor="cmaq",
            )
            jo_e = isorropia_forward(
                jnp.asarray(wi_s, dtype=jnp.float64),
                jnp.asarray(rh_s, dtype=jnp.float64),
                jnp.asarray(ta_s, dtype=jnp.float64),
                cmaq_iso_compat=True,
                sulfate_poor="exact",
            )
            fh_s = np.array([o["aerliq"][0] for o in fo_s])
            fw_s = np.array([o["water"] for o in fo_s])
            fnh4_s = np.array([o["aerliq"][2] for o in fo_s])
            fgnh3_s = np.array([o["gas"][0] for o in fo_s])
            fph_s = -np.log10(np.maximum(fh_s, 1.0e-300) / np.maximum(fw_s, 1.0e-300))

            fth_s = np.array([o["aerliq"][0] for o in ft_s])
            ftw_s = np.array([o["water"] for o in ft_s])
            ftph_s = -np.log10(np.maximum(fth_s, 1.0e-300) / np.maximum(ftw_s, 1.0e-300))

            jph_c = np.asarray(jo_c.ph, dtype=np.float64)
            jnh4_c = np.asarray(jo_c.aerliq[:, 2], dtype=np.float64)
            jgnh3_c = np.asarray(jo_c.gas[:, 0], dtype=np.float64)

            jph_e = np.asarray(jo_e.ph, dtype=np.float64)
            jnh4_e = np.asarray(jo_e.aerliq[:, 2], dtype=np.float64)
            jgnh3_e = np.asarray(jo_e.gas[:, 0], dtype=np.float64)

            sc_s = np.array([o["scasi"] for o in fo_s])
            wet_s = fw_s > ELMO_H2O_THRESH_KG
            dph_c_fp = jph_c - fph_s
            dph_c_ft = jph_c - ftph_s
            dph_e_fp = jph_e - fph_s

            # NH4/NH3 partitioning shift (domain sum & per-cell fraction of total NHx = WI[2])
            sum_nh4_f = np.sum(fnh4_s[wet_s])
            sum_nh4_c = np.sum(jnh4_c[wet_s])
            sum_nh4_e = np.sum(jnh4_e[wet_s])
            sum_nh3_f = np.sum(fgnh3_s[wet_s])
            sum_nh3_c = np.sum(jgnh3_c[wet_s])
            sum_nh3_e = np.sum(jgnh3_e[wet_s])
            df_nh4_c_e = 100.0 * (jnh4_c - jnh4_e) / np.maximum(wi_s[:, 2], 1.0e-30)

            print(
                f"  Day {d['day']} L=0 (n={int(wet_s.sum())} wet/{len(fw_s)}):\n"
                f"    pH med: Fp={np.median(fph_s[wet_s]):.3f}, Ft={np.median(ftph_s[wet_s]):.3f}, "
                f"J_cmaq={np.median(jph_c[wet_s]):.3f}, J_exact={np.median(jph_e[wet_s]):.3f}\n"
                f"    cmaq  vs Fp: med(J)-med(Fp)={np.median(jph_c[wet_s])-np.median(fph_s[wet_s]):+.3f}, "
                f"med(J-Fp)={np.median(dph_c_fp[wet_s]):+.3f} | vs Ft: med(J-Ft)={np.median(dph_c_ft[wet_s]):+.4f}\n"
                f"    exact vs Fp: med(J)-med(Fp)={np.median(jph_e[wet_s])-np.median(fph_s[wet_s]):+.3f}, "
                f"med(J-Fp)={np.median(dph_e_fp[wet_s]):+.3f} | cmaq-exact med shift={np.median((jph_c-jph_e)[wet_s]):+.3f} "
                f"(med pH shift={np.median(jph_c[wet_s])-np.median(jph_e[wet_s]):+.3f})\n"
                f"    Domain NH4+/NH3 totals vs Fp: cmaq NH4 {100*(sum_nh4_c-sum_nh4_f)/sum_nh4_f:+.2f}% / "
                f"NH3 {100*(sum_nh3_c-sum_nh3_f)/sum_nh3_f:+.2f}% | "
                f"exact NH4 {100*(sum_nh4_e-sum_nh4_f)/sum_nh4_f:+.2f}% / "
                f"NH3 {100*(sum_nh3_e-sum_nh3_f)/sum_nh3_f:+.2f}% | "
                f"cmaq vs exact NH4 {100*(sum_nh4_c-sum_nh4_e)/sum_nh4_e:+.2f}% / "
                f"NH3 {100*(sum_nh3_c-sum_nh3_e)/sum_nh3_e:+.2f}%"
            )
            for u in np.unique(sc_s):
                ms = wet_s & (sc_s == u)
                if ms.sum() > 0:
                    print(
                        f"    SCASI={u:4s} n={int(ms.sum()):4d} ({100.0*ms.sum()/wet_s.sum():5.1f}%): "
                        f"cmaq-Fp med={np.median(dph_c_fp[ms]):+.4f} med|d|={np.median(np.abs(dph_c_fp[ms])):.4f} p95={np.quantile(np.abs(dph_c_fp[ms]), 0.95):.4f} | "
                        f"cmaq-Ft med={np.median(dph_c_ft[ms]):+.4f} med|d|={np.median(np.abs(dph_c_ft[ms])):.4f} p95={np.quantile(np.abs(dph_c_ft[ms]), 0.95):.4f} | "
                        f"exact-Fp med={np.median(dph_e_fp[ms]):+.4f} | "
                        f"d(NH4/W3 cmaq-exact) med={np.median(df_nh4_c_e[ms]):+.2f}% p95={np.quantile(np.abs(df_nh4_c_e[ms]), 0.95):.2f}%"
                    )

        # Save outputs if requested
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            sel_path = out_dir / "selected_cells.json"
            sel_records = []
            for i, s in enumerate(selected):
                rec = dict(s)
                rec.update(
                    {
                        "airrh": float(airrh_arr[i]),
                        "rhi": float(rhi_arr[i]),
                        "ta_k": float(t_arr[i]),
                        "wi_mol_m3": [float(x) for x in wi_arr[i]],
                        "scasi": str(scasis[i]),
                        "so4rat": float(so4rat[i]),
                        "crnarat": float(crnarat[i]),
                        "crrat": float(crrat[i]),
                    }
                )
                sel_records.append(rec)
            sel_path.write_text(json.dumps(sel_records, indent=2) + "\n")

            csv_path = out_dir / "isorropia_cell_compare.csv"
            fields = [
                "day", "lay", "row", "col", "layer_bin", "rh_bin", "nh4_bin", "seasalt_bin", "scasi",
                "airrh", "rhi", "ta_k", "so4rat", "crnarat", "crrat", "dist_bdy",
                "wi_na", "wi_so4", "wi_nh4", "wi_no3", "wi_cl", "wi_ca", "wi_k", "wi_mg",
                "ph_ftn_prod", "ph_ftn_tight", "ph_jax", "dph_jax_ftn",
                "h_ftn", "h_jax", "w_ftn_kg", "w_jax_kg",
                "nh4_ftn", "nh4_jax", "no3_ftn", "no3_jax", "cl_ftn", "cl_jax",
                "so4_ftn", "so4_jax", "hso4_ftn", "hso4_jax", "fhso4_ftn", "fhso4_jax",
                "gnh3_ftn", "gnh3_jax", "ghno3_ftn", "ghno3_jax", "ghcl_ftn", "ghcl_jax",
                "ph_cgrid", "w_cgrid_kg", "pmf_ph_elmo_h23", "pmf_h2o_elmo_h23_kg", "jax_residual",
            ]
            with csv_path.open("w", newline="") as f:
                wcsv = csv.writer(f)
                wcsv.writerow(fields)
                for i, s in enumerate(selected):
                    wcsv.writerow(
                        [
                            s["day"], s["lay"], s["row"], s["col"], s["layer_bin"], s["rh_bin"],
                            s["nh4_bin"], s["seasalt_bin"], scasis[i],
                            airrh_arr[i], rhi_arr[i], t_arr[i], so4rat[i], crnarat[i], crrat[i], dist_bdy[i],
                            *wi_arr[i].tolist(),
                            f_ph[i], ft_ph[i], j_ph[i], d_ph[i],
                            f_al[i, 0], j_al[i, 0], f_w[i], j_w[i],
                            f_al[i, 2], j_al[i, 2], f_al[i, 6], j_al[i, 6], f_al[i, 3], j_al[i, 3],
                            f_al[i, 4], j_al[i, 4], f_al[i, 5], j_al[i, 5], f_fhso4[i], j_fhso4[i],
                            f_gas[i, 0], j_gas[i, 0], f_gas[i, 1], j_gas[i, 1], f_gas[i, 2], j_gas[i, 2],
                            cg_ph[i], cg_w_arr[i], elmo_ph_h23[i], elmo_w_h23[i], j_res[i],
                        ]
                    )
            print(f"\nSaved selection to {sel_path} and per-cell table to {csv_path}")
    finally:
        if tmp_build_ctx is not None:
            tmp_build_ctx.cleanup()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
