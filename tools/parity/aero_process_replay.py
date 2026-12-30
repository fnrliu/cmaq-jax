"""Offline per-process CMAQ v6.0 Fortran vs CMAQ-JAX aerosol & N2O5 replay on 12SE1.

Selects:
  1) 200 stratified cells (150 aloft above PBL in layers 10-30, 50 surface control
     in layer 1) from EPA CMAQ v6.0 12SE1 CCTM_CGRID (both days) + METCRO3D/METCRO2D,
     spanning clear & humid, day (with physically reconstructed SULRXN > 0 so NPF,
     H2SO4 condensation, and mode merging fire) & night.
  2) 120 nighttime cells (surface + residual layer, layers 1-15, 00-10 UTC) for
     N2O5 KHETERO, ClNO2 yield, gamma, and input-state comparison.

Runs untouched CMAQ v6.0 Fortran (via `tools/aero_harness`) and CMAQ-JAX
(`aero_3d_step`, per-process sub-steps, and `compute_khetero_3d` / `calc_hetchem_rates`)
in float64 on identical cell inputs.
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cmaq_jax.aero import (  # noqa: E402
    INV_MWAIR,
    MWAIR,
    STDATMPA,
    aero_3d_step,
    aero_step,
    build_aero_mech_map,
    calc_rh_from_h2o,
    compute_khetero_3d,
)
from cmaq_jax.aero_data import (  # noqa: E402
    IACC,
    IAIT,
    ICOR,
    N_MODE,
    PI,
    AeroState,
)
from cmaq_jax.getpar import getpar  # noqa: E402
from cmaq_jax.hetchem import (  # noqa: E402
    HetGasConc,
    _yield_clno2,
    calc_hetchem_rates,
    n2o5_gamma_coarse,
    n2o5_gamma_fine,
)
from cmaq_jax.io_cmaq import MWWAT_G_MOL, convert_mcip_units  # noqa: E402
from cmaq_jax.isorropia import IsorropiaCompat  # noqa: E402
from cmaq_jax.mechanisms import get_mechanism_spec  # noqa: E402
from cmaq_jax.mechparse.def_parser import parse_def_file  # noqa: E402
from cmaq_jax.microphysics import (  # noqa: E402
    _initial_wet_getpar,
    calc_aeromode_min_moments,
    coagulation_step,
    getaf,
    microphysics_step,
    modemerge_step,
)
from cmaq_jax.soa import soa_step  # noqa: E402
from cmaq_jax.volinorg import (  # noqa: E402
    VolInorgGas,
    calc_dv_so4,
    hcond3,
    newpart3,
    volinorg_step,
)

EPSWATER = MWWAT_G_MOL / MWAIR


def esatl_np(t: np.ndarray) -> np.ndarray:
    return 610.94 * np.exp(17.625 * (t - 273.15) / (t - 273.15 + 243.04))


def rh_np(t: np.ndarray, p_pa: np.ndarray, qv: np.ndarray) -> np.ndarray:
    h2ovp = p_pa * qv / (EPSWATER + qv)
    return np.clip(h2ovp / esatl_np(t), 0.005, 0.99)


def parse_harness_meta(meta_path: Path) -> tuple[list[str], list[str]]:
    cgrid_names: list[str] = []
    het_names: list[str] = []
    for line in meta_path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "CGRID":
            cgrid_names.append(parts[2].strip())
        elif parts[0] == "HETERO":
            het_names.append(parts[2].strip())
    return cgrid_names, het_names


def load_cgrid_day(path: Path, cgrid_names: list[str]) -> np.ndarray:
    """Return array of shape (nz, ny, nx, nspcsd) matching Fortran CGRID order."""
    with netCDF4.Dataset(path) as nc:
        nz = nc.dimensions["LAY"].size
        ny = nc.dimensions["ROW"].size
        nx = nc.dimensions["COL"].size
        out = np.zeros((nz, ny, nx, len(cgrid_names)), dtype=np.float64)
        for idx, name in enumerate(cgrid_names):
            if name in nc.variables:
                out[:, :, :, idx] = np.asarray(nc.variables[name][0], dtype=np.float64)
    return out


def approx_coszen(hour_utc: int, day_of_year: int = 183, lat_deg: float = 34.0, lon_deg: float = -84.0) -> float:
    """Simple solar zenith cosine for 12SE1 center (34N, 84W)."""
    decl = math.radians(23.44 * math.sin(2.0 * math.pi * (284 + day_of_year) / 365.0))
    lst = (hour_utc + lon_deg / 15.0) % 24.0
    ha = math.radians(15.0 * (lst - 12.0))
    lat = math.radians(lat_deg)
    return math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)


def k_so2_oh_ppm_s(temp_k: float, pres_pa: float) -> float:
    """Approximate CB6r5 SO2 + OH -> SULF + HO2 + SULRXN rate [ppm^-1 s^-1]."""
    # Troe falloff (NASA/JPL): k0 = 3.3e-31*(T/300)^-4.3, kinf = 1.6e-12
    m_cm3 = (pres_pa / (1.380649e-23 * temp_k)) * 1e-6
    k0 = 3.3e-31 * (temp_k / 300.0) ** (-4.3)
    kinf = 1.6e-12
    pr = k0 * m_cm3 / kinf
    k_cm3 = (k0 * m_cm3 / (1.0 + pr)) * (0.6 ** (1.0 / (1.0 + math.log10(max(pr, 1e-30)) ** 2)))
    # Convert cm^3 molec^-1 s^-1 -> ppm^-1 s^-1
    return k_cm3 * (m_cm3 * 1e-6)


def select_cells(
    bench_dir: Path,
    cgrid_names: list[str],
    seed: int = 20220701,
) -> tuple[list[dict], list[dict]]:
    """Select 200 aerosol replay cells (150 aloft L10-30, 50 surface L1) and 120 night N2O5 cells."""
    rng = np.random.default_rng(seed)
    cgrid_idx = {n: i for i, n in enumerate(cgrid_names)}

    days = [
        ("20220701", "220701", 183),
        ("20220702", "220702", 184),
    ]
    cgrids = {}
    met3d = {}
    met2d = {}
    for d_long, d_short, doy in days:
        cgrids[d_long] = load_cgrid_day(
            bench_dir / f"CCTM_CGRID_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_{d_long}.nc",
            cgrid_names,
        )
        with netCDF4.Dataset(bench_dir / f"METCRO3D_{d_short}.nc") as m3:
            met3d[d_long] = {
                k: np.asarray(m3.variables[k][:], dtype=np.float64)
                for k in ("TA", "PRES", "QV", "DENS", "ZH")
            }
        with netCDF4.Dataset(bench_dir / f"METCRO2D_{d_short}.nc") as m2:
            met2d[d_long] = {
                "PBL": np.asarray(m2.variables["PBL"][:, 0], dtype=np.float64),
            }

    idx_numi = cgrid_idx["NUMATKN"]
    idx_numj = cgrid_idx["NUMACC"]
    idx_so2 = cgrid_idx["SO2"]
    idx_oh = cgrid_idx["OH"]
    idx_sulf = cgrid_idx["SULF"]
    idx_sulrxn = cgrid_idx["SULRXN"]
    idx_acl_j = cgrid_idx["ACLJ"]
    idx_ano3_j = cgrid_idx["ANO3J"]
    idx_ah2o_j = cgrid_idx["AH2OJ"]

    # 1. Aerosol replay cells: 150 aloft (1-based layers 10..30 -> 0-based 9..29, ZH > PBL) + 50 surface (L=0)
    # Stratified into 8 buckets aloft (day/night x clear/humid x day1/day2) and 8 buckets surface
    aero_cells: list[dict] = []

    day_hours = [15, 17, 19, 21]   # 10-16 LST (strong daytime photochemistry)
    night_hours = [2, 4, 6, 8]     # 21-03 LST (nighttime)

    def make_cell_record(
        day_str: str,
        doy: int,
        hour_utc: int,
        lay: int,
        row: int,
        col: int,
        region_tag: str,
        is_day: bool,
        rh_tag: str,
        sulrxn_mode: str,
    ) -> dict:
        cvec = cgrids[day_str][lay, row, col, :].copy()
        temp_k = float(met3d[day_str]["TA"][hour_utc, lay, row, col])
        pres_pa = float(met3d[day_str]["PRES"][hour_utc, lay, row, col])
        qv = float(met3d[day_str]["QV"][hour_utc, lay, row, col])
        dens = float(met3d[day_str]["DENS"][hour_utc, lay, row, col])
        zh = float(met3d[day_str]["ZH"][hour_utc, lay, row, col])
        pbl = float(met2d[day_str]["PBL"][hour_utc, row, col])
        rh_val = float(rh_np(temp_k, pres_pa, qv))
        cz = approx_coszen(hour_utc, doy)

        # Reconstruct realistic SULRXN for daytime cells so NPF, condensation & mode merging fire!
        if sulrxn_mode == "day_phys":
            # Daytime OH ~ 2e-7 ppm (~5e6 molec/cm3) aloft/sfc, scaled slightly if CGRID OH is higher
            oh_eff = max(float(cvec[idx_oh]), 2.0e-7)
            so2_eff = max(float(cvec[idx_so2]), 1.0e-5)
            k_rate = k_so2_oh_ppm_s(temp_k, pres_pa)
            # 300s production in ppmV
            sulrxn_ppm = k_rate * so2_eff * oh_eff * 300.0
            cvec[idx_sulrxn] = sulrxn_ppm
        elif sulrxn_mode == "day_high_npf":
            # Higher SO2+OH production (plume / convective outflow aloft) to exercise strong NPF & mode merging
            oh_eff = 5.0e-7
            so2_eff = max(float(cvec[idx_so2]), 2.0e-4)
            k_rate = k_so2_oh_ppm_s(temp_k, pres_pa)
            cvec[idx_sulrxn] = k_rate * so2_eff * oh_eff * 300.0
        elif sulrxn_mode == "night_zero":
            cvec[idx_sulrxn] = 0.0
        else:
            cvec[idx_sulrxn] = 0.0

        return {
            "day": day_str,
            "hour_utc": hour_utc,
            "lay0": lay,
            "lay1": lay + 1,
            "row": row,
            "col": col,
            "region": region_tag,
            "is_day": is_day,
            "rh_tag": rh_tag,
            "sulrxn_mode": sulrxn_mode,
            "temp_k": temp_k,
            "pres_pa": pres_pa,
            "qv": qv,
            "dens": dens,
            "rh": rh_val,
            "zh": zh,
            "pbl": pbl,
            "coszen": cz,
            "j_hno3": 5.0e-5 * max(cz, 0.0),
            "dt_sec": 300.0,
            "cgrid": cvec,
        }

    # Aloft cells: target 150 total across both days (75 per day)
    # Per day:
    #   day clear: 18 (10 day_phys + 8 day_high_npf, incl. layers 20-29 & NUMI > NUMJ)
    #   day humid: 22 (12 day_phys + 10 day_high_npf, incl. cold upper trop high RH for strong Vehkamaki NPF!)
    #   night clear: 17 (night_zero)
    #   night humid: 18 (night_zero)
    # Total aloft = 75 * 2 = 150!
    aloft_plan = [
        (True,  "clear", "day_phys",     10),
        (True,  "clear", "day_high_npf",  8),
        (True,  "humid", "day_phys",     12),
        (True,  "humid", "day_high_npf", 10),
        (False, "clear", "night_zero",   17),
        (False, "humid", "night_zero",   18),
    ]
    for d_long, _, doy in days:
        cg = cgrids[d_long]
        for is_day, rh_tag, s_mode, target_n in aloft_plan:
            hours = day_hours if is_day else night_hours
            candidates = []
            for h in hours:
                ta = met3d[d_long]["TA"][h, 9:30]
                pr = met3d[d_long]["PRES"][h, 9:30]
                qv = met3d[d_long]["QV"][h, 9:30]
                zh = met3d[d_long]["ZH"][h, 9:30]
                pbl = met2d[d_long]["PBL"][h][None, :, :]
                rh_arr = rh_np(ta, pr, qv)
                above_pbl = zh > (pbl + 100.0)
                if rh_tag == "clear":
                    mask = above_pbl & (rh_arr < 0.45)
                else:
                    mask = above_pbl & (rh_arr >= 0.70)
                idx = np.argwhere(mask)
                for l_rel, r, c in idx:
                    lay = int(l_rel) + 9
                    candidates.append((h, lay, int(r), int(c)))
            rng.shuffle(candidates)
            # Prioritize a good mix of NUMI > NUMJ and layers 20-29 for daytime NPF/merging
            picked = []
            if is_day:
                # Half from upper layers (20..29) or NUMI > NUMJ
                high_or_ni = [
                    x for x in candidates
                    if (x[1] >= 20 or cg[x[1], x[2], x[3], idx_numi] > cg[x[1], x[2], x[3], idx_numj])
                ]
                rest = [x for x in candidates if x not in set(high_or_ni[:target_n])]
                n_first = min(len(high_or_ni), (target_n + 1) // 2)
                picked.extend(high_or_ni[:n_first])
                picked.extend(rest[: target_n - len(picked)])
            else:
                picked = candidates[:target_n]
            for h, lay, r, c in picked:
                aero_cells.append(
                    make_cell_record(d_long, doy, h, lay, r, c, "aloft", is_day, rh_tag, s_mode)
                )

    # Surface control cells: target 50 total (25 per day)
    sfc_plan = [
        (True,  "clear", "day_phys",     4),
        (True,  "clear", "day_high_npf", 3),
        (True,  "humid", "day_phys",     4),
        (True,  "humid", "day_high_npf", 2),
        (False, "clear", "night_zero",   6),
        (False, "humid", "night_zero",   6),
    ]
    for d_long, _, doy in days:
        for is_day, rh_tag, s_mode, target_n in sfc_plan:
            hours = day_hours if is_day else night_hours
            candidates = []
            for h in hours:
                ta = met3d[d_long]["TA"][h, 0]
                pr = met3d[d_long]["PRES"][h, 0]
                qv = met3d[d_long]["QV"][h, 0]
                rh_arr = rh_np(ta, pr, qv)
                if rh_tag == "clear":
                    mask = rh_arr < 0.55
                else:
                    mask = rh_arr >= 0.75
                idx = np.argwhere(mask)
                for r, c in idx:
                    candidates.append((h, 0, int(r), int(c)))
            if len(candidates) < target_n:
                # Fallback if few dry surface cells at night
                for h in hours:
                    ta = met3d[d_long]["TA"][h, 0]
                    pr = met3d[d_long]["PRES"][h, 0]
                    qv = met3d[d_long]["QV"][h, 0]
                    rh_arr = rh_np(ta, pr, qv)
                    order = np.argsort(rh_arr.ravel()) if rh_tag == "clear" else np.argsort(-rh_arr.ravel())
                    ny, nx = ta.shape
                    for flat_i in order[:target_n]:
                        candidates.append((h, 0, int(flat_i // nx), int(flat_i % nx)))
            rng.shuffle(candidates)
            for h, lay, r, c in candidates[:target_n]:
                aero_cells.append(
                    make_cell_record(d_long, doy, h, lay, r, c, "surface", is_day, rh_tag, s_mode)
                )

    # 2. Nighttime N2O5 cells: 120 cells across layers 1-15 (0-based 0..14), hours 00-10 UTC, both days
    # Include surface (L=0: 40 cells) and residual layer (L=1..14: 80 cells),
    # stratified across high-Cl (coastal/marine), high-NO3, dry (<40% RH), humid (>80% RH).
    n2o5_cells: list[dict] = []
    n2o5_hours = list(range(0, 11))  # 00-10 UTC
    for d_long, _, doy in days:
        cg = cgrids[d_long]
        # 20 surface + 40 residual layer per day
        for is_sfc, n_target in [(True, 20), (False, 40)]:
            lay_range = [0] if is_sfc else list(range(1, 15))
            cands = []
            for h in n2o5_hours:
                cz = approx_coszen(h, doy)
                if cz > 0.0:
                    continue
                for lay in lay_range:
                    ta = met3d[d_long]["TA"][h, lay]
                    pr = met3d[d_long]["PRES"][h, lay]
                    qv = met3d[d_long]["QV"][h, lay]
                    rh_arr = rh_np(ta, pr, qv)
                    ny, nx = ta.shape
                    # Sample stride-4 grid
                    for r in range(0, ny, 4):
                        for c in range(0, nx, 4):
                            cands.append((
                                h, lay, r, c,
                                float(rh_arr[r, c]),
                                float(cg[lay, r, c, idx_acl_j]),
                                float(cg[lay, r, c, idx_ano3_j]),
                                float(cg[lay, r, c, idx_ah2o_j]),
                            ))
            rng.shuffle(cands)
            # Stratified buckets: dry (RH<0.45), high-Cl (ACLJ>0.01), high-NO3 (ANO3J>0.1), humid (RH>0.80), random
            q = n_target // 5
            picked = []
            used = set()
            def take(pred, k):
                cnt = 0
                for item in cands:
                    key = item[:4]
                    if key in used:
                        continue
                    if pred(item):
                        picked.append(item)
                        used.add(key)
                        cnt += 1
                        if cnt >= k:
                            break
            take(lambda x: x[4] < 0.45, q)
            take(lambda x: x[5] > 0.01 and x[7] > 0.5, q)
            take(lambda x: x[6] > 0.1, q)
            take(lambda x: x[4] > 0.80, q)
            take(lambda x: True, n_target - len(picked))

            for h, lay, r, c, rh_v, _, _, _ in picked:
                tag = "n2o5_sfc" if is_sfc else "n2o5_res"
                rtag = "dry" if rh_v < 0.45 else ("humid" if rh_v >= 0.75 else "mid_rh")
                n2o5_cells.append(
                    make_cell_record(d_long, doy, h, lay, r, c, tag, False, rtag, "night_zero")
                )

    return aero_cells, n2o5_cells


def run_fortran_harness(
    harness_bin: Path,
    nml_dir: Path,
    cells: list[dict],
    work_dir: Path,
    tag: str,
) -> dict:
    in_path = work_dir / f"ftn_{tag}_in.bin"
    out_path = work_dir / f"ftn_{tag}_out.bin"

    n_cells = len(cells)
    nspcsd = len(cells[0]["cgrid"])
    with in_path.open("wb") as fh:
        fh.write(struct.pack("<i", n_cells))
        for cell in cells:
            fh.write(
                struct.pack(
                    "<8d",
                    cell["temp_k"],
                    cell["pres_pa"],
                    cell["qv"],
                    cell["dens"],
                    cell["dt_sec"],
                    cell["coszen"],
                    cell["j_hno3"],
                    float(cell["lay1"]),
                )
            )
            fh.write(np.asarray(cell["cgrid"], dtype="<f8").tobytes())

    res = subprocess.run(
        [str(harness_bin), "--run", str(nml_dir), str(in_path), str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    if res.stderr.strip():
        print(f"[fortran {tag} stderr]: {res.stderr.strip()}")

    raw = out_path.read_bytes()
    off = 0
    n_out, nsp_out, nhet_out = struct.unpack_from("<3i", raw, off)
    off += 12
    assert n_out == n_cells and nsp_out == nspcsd

    def read_f64(count: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).copy()
        off += 8 * count
        return arr

    cgrid_out = np.zeros((n_cells, nspcsd), dtype=np.float64)
    npf_b = np.zeros((n_cells, nspcsd), dtype=np.float64)
    cond_b = np.zeros((n_cells, nspcsd), dtype=np.float64)
    coag_b = np.zeros((n_cells, nspcsd), dtype=np.float64)
    growth_b = np.zeros((n_cells, nspcsd), dtype=np.float64)
    post_org = np.zeros((n_cells, 15), dtype=np.float64)
    pre_vol = np.zeros((n_cells, 18), dtype=np.float64)
    post_vol = np.zeros((n_cells, 26), dtype=np.float64)
    coag_det = np.zeros((n_cells, 15), dtype=np.float64)
    merge_det = np.zeros((n_cells, 12), dtype=np.float64)
    khet = np.zeros((n_cells, nhet_out), dtype=np.float64)
    het_diag = np.zeros((n_cells, 25), dtype=np.float64)

    for i in range(n_cells):
        cgrid_out[i] = read_f64(nspcsd)
        npf_b[i] = read_f64(nspcsd)
        cond_b[i] = read_f64(nspcsd)
        coag_b[i] = read_f64(nspcsd)
        growth_b[i] = read_f64(nspcsd)
        post_org[i] = read_f64(15)
        pre_vol[i] = read_f64(18)
        post_vol[i] = read_f64(26)
        coag_det[i] = read_f64(15)
        merge_det[i] = read_f64(12)
        khet[i] = read_f64(nhet_out)
        het_diag[i] = read_f64(25)

    assert off == len(raw), f"Unparsed bytes: {off} vs {len(raw)}"
    return {
        "cgrid_out": cgrid_out,
        "npf_budget": npf_b,
        "cond_budget": cond_b,
        "coag_budget": coag_b,
        "growth_budget": growth_b,
        "post_org": post_org,
        "pre_vol": pre_vol,
        "post_vol": post_vol,
        "coag_det": coag_det,
        "merge_det": merge_det,
        "khet": khet,
        "het_diag": het_diag,
    }


def cgrid_to_jax_inputs(
    cells: list[dict],
    cgrid_names: list[str],
    mech,
    aero_map,
):
    """Map CGRID vectors into exact CMAQ-JAX (conc, nr_conc, AeroState, met) arrays of shape (1, 1, N, ...)."""
    n = len(cells)
    cgrid_idx = {name: i for i, name in enumerate(cgrid_names)}
    a_tab = aero_map.aero_table

    conc = np.zeros((1, 1, n, mech.n_species), dtype=np.float64)
    nr_conc = np.zeros((1, 1, n, aero_map.n_nr), dtype=np.float64)
    mass = np.zeros((1, 1, n, a_tab.n_aerospc, N_MODE), dtype=np.float64)
    num = np.zeros((1, 1, n, N_MODE), dtype=np.float64)
    srf = np.zeros((1, 1, n, N_MODE), dtype=np.float64)

    temp = np.zeros((1, 1, n), dtype=np.float64)
    pres_pa = np.zeros((1, 1, n), dtype=np.float64)
    qv = np.zeros((1, 1, n), dtype=np.float64)
    dens = np.zeros((1, 1, n), dtype=np.float64)
    coszen = np.zeros((1, 1, n), dtype=np.float64)
    jhno3 = np.zeros((1, 1, n), dtype=np.float64)

    num_names = ("NUMATKN", "NUMACC", "NUMCOR")
    srf_names = ("SRFATKN", "SRFACC", "SRFCOR")

    for i, cell in enumerate(cells):
        cg = cell["cgrid"]
        for s_idx, spc in enumerate(mech.species):
            if spc in cgrid_idx:
                conc[0, 0, i, s_idx] = cg[cgrid_idx[spc]]
        for nr_idx, spc in enumerate(aero_map.nr_names):
            if spc in cgrid_idx:
                nr_conc[0, 0, i, nr_idx] = cg[cgrid_idx[spc]]
        for a_idx in range(a_tab.n_aerospc):
            for m in range(N_MODE):
                mname = a_tab.modal_name(a_idx, m)
                if mname and mname in cgrid_idx:
                    mass[0, 0, i, a_idx, m] = cg[cgrid_idx[mname]]
        for m in range(N_MODE):
            num[0, 0, i, m] = cg[cgrid_idx[num_names[m]]]
            srf[0, 0, i, m] = cg[cgrid_idx[srf_names[m]]]
        temp[0, 0, i] = cell["temp_k"]
        pres_pa[0, 0, i] = cell["pres_pa"]
        qv[0, 0, i] = cell["qv"]
        dens[0, 0, i] = cell["dens"]
        coszen[0, 0, i] = cell["coszen"]
        jhno3[0, 0, i] = cell["j_hno3"]

    pres_atm, h2o_ppmv = convert_mcip_units(pres_pa, qv)
    aero_state = AeroState(
        mass=jnp.asarray(mass),
        num=jnp.asarray(num),
        srf=jnp.asarray(srf),
    )
    return (
        jnp.asarray(conc),
        jnp.asarray(nr_conc),
        aero_state,
        jnp.asarray(temp),
        jnp.asarray(pres_atm),
        jnp.asarray(pres_pa),
        jnp.asarray(h2o_ppmv),
        jnp.asarray(dens),
        jnp.asarray(coszen),
        jnp.asarray(jhno3),
    )


def run_jax_per_process(
    cells: list[dict],
    cgrid_names: list[str],
    mech,
    aero_map,
):
    """Run CMAQ-JAX aero_3d_step AND every sub-process individually on identical inputs."""
    (
        conc,
        nr_conc,
        aero_in,
        temp,
        pres_atm,
        pres_pa,
        h2o_ppmv,
        dens,
        coszen,
        jhno3,
    ) = cgrid_to_jax_inputs(cells, cgrid_names, mech, aero_map)

    dt = 300.0
    # 1. Official end-to-end aero_3d_step
    conc_out, nr_out, aero_out = aero_3d_step(
        aero_map,
        conc,
        nr_conc,
        aero_in,
        temp,
        pres_atm,
        h2o_ppmv,
        dt,
        airdens=dens,
        isorropia_compat=IsorropiaCompat(),
    )

    # 2. Per-process breakdown on the flattened (N,) batch
    n = len(cells)
    a_tab = aero_map.aero_table
    s_tab = aero_map.soa_table
    mw_sulf, mw_nh3, mw_hno3, mw_hcl = aero_map.gas_mw

    c_1d = conc[0, 0]        # (N, n_spc)
    nr_1d = nr_conc[0, 0]    # (N, n_nr)
    t_1d = temp[0, 0]        # (N,)
    p_pa_1d = pres_pa[0, 0]  # (N,)
    p_atm_1d = pres_atm[0, 0]
    h2o_1d = h2o_ppmv[0, 0]
    rho_1d = dens[0, 0]
    rh_1d = calc_rh_from_h2o(t_1d, p_atm_1d, h2o_1d)

    gasconv = rho_1d * INV_MWAIR
    sulf_ppm = jnp.maximum(c_1d[:, aero_map.sulf_gc_idx], 0.0)
    hno3_ppm = jnp.maximum(c_1d[:, aero_map.hno3_gc_idx], 0.0)
    hcl_ppm = jnp.maximum(c_1d[:, aero_map.hcl_gc_idx], 0.0)
    nh3_ppm = jnp.maximum(nr_1d[:, aero_map.nh3_nr_idx], 0.0)
    inorg_gas = VolInorgGas.from_ppm(sulf_ppm, nh3_ppm, hno3_ppm, hcl_ppm, rho_1d, gas_mw=aero_map.gas_mw)

    sulrxn_ppm = jnp.maximum(c_1d[:, aero_map.sulrxn_gc_idx], 0.0)
    so4rate = (sulrxn_ppm * gasconv * mw_sulf) / dt

    og_ppm = jnp.zeros((n, s_tab.n_oa), dtype=jnp.float64)
    og_ppm = og_ppm.at[:, jnp.asarray(aero_map.og_gc_oa_idx)].set(
        jnp.maximum(c_1d[:, jnp.asarray(aero_map.og_gc_spc_idx)], 0.0)
    )
    og_ppm = og_ppm.at[:, jnp.asarray(aero_map.og_nr_oa_idx)].set(
        jnp.maximum(nr_1d[:, jnp.asarray(aero_map.og_nr_spc_idx)], 0.0)
    )
    og_ugm3 = s_tab.vapors_from_ppm(og_ppm, rho_1d, apply_floor=False)
    rog_dconc = jnp.zeros((n, s_tab.n_oa), dtype=jnp.float64)
    rog_dconc = rog_dconc.at[:, jnp.asarray(aero_map.rog_gc_oa_idx)].set(
        jnp.maximum(c_1d[:, jnp.asarray(aero_map.rog_gc_spc_idx)], 0.0)
    )

    min_num, min_m2 = calc_aeromode_min_moments(a_tab)
    st0 = AeroState(
        mass=aero_in.mass[0, 0],
        num=aero_in.num[0, 0].at[:, ICOR].set(jnp.maximum(aero_in.num[0, 0, :, ICOR], min_num[ICOR])),
        srf=aero_in.srf[0, 0],
    )

    # Step 1: ORGAER
    soa_res = soa_step(a_tab, s_tab, st0, og_ugm3, rog_dconc, t_1d, p_pa_1d, rh_1d, dt, minchk=True)
    # Pre-VOLINORG wet GETPAR
    pre_vol_par = jax.vmap(lambda m, nu, sr: getpar(a_tab, AeroState(m, nu, sr), wet=True, fixed_sg=False, minchk=True))(
        soa_res.aero.mass, soa_res.aero.num, soa_res.aero.srf
    )

    # Step 2: NPF diagnostic (exact inputs to NEWPART3 inside volinorg_step)
    dv_so4 = calc_dv_so4(t_1d, p_pa_1d)
    am0 = pre_vol_par.m0
    am1 = pre_vol_par.m0 * pre_vol_par.dg * jnp.exp(0.5 * pre_vol_par.lnsg ** 2)
    am2 = pre_vol_par.m2
    # Coarse cutoff check matching volinorg.py
    charge_mask_k = (jnp.abs(a_tab.charge) > 0) & a_tab.wet_mass_mask[:, ICOR]
    ion_k = jnp.sum(jnp.where(charge_mask_k[None, :], soa_res.aero.mass[:, :, ICOR], 0.0), axis=-1)
    do_coarse_mt = (ion_k >= 0.05) & (rh_1d >= 0.18)
    cbar_so4 = math.sqrt(8.0 * 1.0e3 * 8.31446261815324 / (PI * mw_sulf)) * jnp.sqrt(t_1d)
    f2_all, f3_all = jax.vmap(
        lambda m0_c, m1_c, m2_c, dv_c, cb_c: hcond3(m0_c, m1_c, m2_c, dv_c, 1.0, cb_c)
    )(am0, am1, am2, dv_so4, cbar_so4)
    f3_eff = f3_all.at[:, ICOR].set(jnp.where(do_coarse_mt, f3_all[:, ICOR], 0.0))
    f3_sum = jnp.sum(f3_eff, axis=-1)
    xh2so4 = jnp.where(so4rate > 0.0, jnp.maximum(so4rate / jnp.maximum(f3_sum, 1e-300), 1e-23), 0.0)
    dndt_j, dmdt_j, dm2dt_j = newpart3(
        rh_1d, t_1d, xh2so4, so4rate,
        density_h2so4=a_tab.density[a_tab.aso4_idx],
        mw_h2so4=mw_sulf,
    )
    dndt_j = jnp.where(so4rate > 0.0, dndt_j, 0.0)
    dmdt_j = jnp.where(so4rate > 0.0, dmdt_j, 0.0)
    dm2dt_j = jnp.where(so4rate > 0.0, dm2dt_j, 0.0)

    # Step 2b: Full VOLINORG
    vol_res = volinorg_step(
        a_tab, soa_res.aero, inorg_gas, t_1d, p_pa_1d, rh_1d, dt, so4rate,
        minchk=True, gas_mw=aero_map.gas_mw, isorropia_compat=IsorropiaCompat(),
    )

    # Step 3a: Coagulation only (on vol_res.aero)
    def _coag_and_merge_single(st_c, t_c, p_c, cgr_c):
        m0_clean, modal0 = _initial_wet_getpar(a_tab, st_c, min_num[ICOR], minchk=True)
        mass_c, m0_c, m2_c, coeffs = coagulation_step(
            a_tab, m0_clean, modal0, t_c, p_c, jnp.asarray(dt), min_num, min_m2,
            fastcoag=True, coag_moments=2, minchk=True,
        )
        # Split intra vs inter for M0_I
        m00_i = modal0.m0[IAIT]
        m00_j = modal0.m0[IACC]
        dm0_i_intra = (m00_i / (1.0 + coeffs.qn11 * m00_i * dt)) - m00_i
        dm0_i_inter = m00_i * jnp.exp(-coeffs.qn12 * m00_j * dt) - m00_i
        dm0_i_tot = m0_c[IAIT] - m00_i
        dm0_j_intra = m0_c[IACC] - m00_j
        mass_wet_i2j_coag = jnp.sum(jnp.where(a_tab.wet_mass_mask[:, IAIT], m0_clean[:, IAIT] - mass_c[:, IAIT], 0.0))
        mass_dry_i2j_coag = jnp.sum(jnp.where(a_tab.dry_mass_mask[:, IAIT], m0_clean[:, IAIT] - mass_c[:, IAIT], 0.0))

        mass_m, m0_m, m2_m, merge_fracs = modemerge_step(a_tab, mass_c, m0_c, m2_c, cgr_c)
        dm0_i_merge = m0_m[IAIT] - m0_c[IAIT]
        dm0_j_merge = m0_m[IACC] - m0_c[IACC]
        dsrf_i_merge = PI * (m2_m[IAIT] - m2_c[IAIT])
        dsrf_j_merge = PI * (m2_m[IACC] - m2_c[IACC])
        mass_wet_i2j_merge = jnp.sum(jnp.where(a_tab.wet_mass_mask[:, IAIT], mass_c[:, IAIT] - mass_m[:, IAIT], 0.0))
        mass_dry_i2j_merge = jnp.sum(jnp.where(a_tab.dry_mass_mask[:, IAIT], mass_c[:, IAIT] - mass_m[:, IAIT], 0.0))
        return (
            modal0, coeffs,
            dm0_i_intra, dm0_i_inter, dm0_i_tot, dm0_j_intra,
            mass_wet_i2j_coag, mass_dry_i2j_coag,
            merge_fracs, dm0_i_merge, dm0_j_merge, dsrf_i_merge, dsrf_j_merge,
            mass_wet_i2j_merge, mass_dry_i2j_merge,
            m0_c, m2_c, m0_m, m2_m,
        )

    cm = jax.vmap(_coag_and_merge_single)(vol_res.aero, t_1d, p_pa_1d, vol_res.cgr)

    # Also verify microphysics_step matches aero_3d_step
    micro_res = microphysics_step(
        a_tab, vol_res.aero, t_1d, p_pa_1d, dt, vol_res.cgr,
        fastcoag=True, coag_moments=2, do_modemerge=True, minchk=True,
    )

    def _modal_mass(mass_arr):
        mwet = np.sum(np.where(np.asarray(a_tab.wet_mass_mask)[None, :, :], np.asarray(mass_arr), 0.0), axis=1)
        mdry = np.sum(np.where(np.asarray(a_tab.dry_mass_mask)[None, :, :], np.asarray(mass_arr), 0.0), axis=1)
        return mdry, mwet

    org_dry, org_wet = _modal_mass(soa_res.aero.mass)
    vol_dry, vol_wet = _modal_mass(vol_res.aero.mass)
    fin_dry, fin_wet = _modal_mass(aero_out.mass[0, 0])

    return {
        "aero_in": AeroState(np.asarray(aero_in.mass[0, 0]), np.asarray(aero_in.num[0, 0]), np.asarray(aero_in.srf[0, 0])),
        "aero_out": AeroState(np.asarray(aero_out.mass[0, 0]), np.asarray(aero_out.num[0, 0]), np.asarray(aero_out.srf[0, 0])),
        "conc_out": np.asarray(conc_out[0, 0]),
        "nr_out": np.asarray(nr_out[0, 0]),
        "org_num": np.asarray(soa_res.aero.num),
        "org_srf_dry": np.asarray(soa_res.aero.srf),
        "org_dry": org_dry,
        "org_wet": org_wet,
        "pre_vol_par": pre_vol_par,
        "npf_dn": np.asarray(dndt_j * dt),
        "npf_dm_so4": np.asarray(dmdt_j * dt),
        "npf_dm2": np.asarray(dm2dt_j * dt),
        "vol_par": vol_res.modal_wet,
        "vol_cgr": np.asarray(vol_res.cgr),
        "vol_dry": vol_dry,
        "vol_wet": vol_wet,
        "vol_mass": np.asarray(vol_res.aero.mass),
        "vol_num": np.asarray(vol_res.aero.num),
        "vol_srf_dry": np.asarray(vol_res.aero.srf),
        "micro_pre_par": cm[0],
        "coag_coeffs": cm[1],
        "dm0_i_intra": np.asarray(cm[2]),
        "dm0_i_inter": np.asarray(cm[3]),
        "dm0_i_tot": np.asarray(cm[4]),
        "dm0_j_intra": np.asarray(cm[5]),
        "mass_wet_i2j_coag": np.asarray(cm[6]),
        "mass_dry_i2j_coag": np.asarray(cm[7]),
        "merge_fracs": np.asarray(cm[8]),
        "dm0_i_merge": np.asarray(cm[9]),
        "dm0_j_merge": np.asarray(cm[10]),
        "dsrf_i_merge": np.asarray(cm[11]),
        "dsrf_j_merge": np.asarray(cm[12]),
        "mass_wet_i2j_merge": np.asarray(cm[13]),
        "mass_dry_i2j_merge": np.asarray(cm[14]),
        "fin_dry": fin_dry,
        "fin_wet": fin_wet,
        "micro_out": micro_res.aero,
    }


def run_jax_hetchem(
    cells: list[dict],
    cgrid_names: list[str],
    mech,
    aero_map,
):
    (
        conc,
        nr_conc,
        aero_in,
        temp,
        pres_atm,
        pres_pa,
        h2o_ppmv,
        dens,
        coszen,
        jhno3,
    ) = cgrid_to_jax_inputs(cells, cgrid_names, mech, aero_map)

    n = len(cells)
    rj = jnp.zeros((1, 1, n, len(mech.photab)), dtype=jnp.float64)
    if aero_map.j_hno3_idx >= 0:
        rj = rj.at[..., aero_map.j_hno3_idx].set(jhno3)
    lsunlight = coszen > 0.0

    # 1. Official compute_khetero_3d
    khet_3d = compute_khetero_3d(
        aero_map,
        aero_in,
        conc,
        temp,
        pres_atm,
        h2o_ppmv,
        rj=rj,
        lsunlight=lsunlight,
        airdens=dens,
        minchk=True,
    )

    # 2. Detailed N2O5 internals (gamma, yield, wet_m2, wet_m3, de_wet, rh, species)
    a_tab = aero_map.aero_table
    t_1d = temp[0, 0]
    p_atm_1d = pres_atm[0, 0]
    h2o_1d = h2o_ppmv[0, 0]
    rh_1d = calc_rh_from_h2o(t_1d, p_atm_1d, h2o_1d)

    def _diag_one(st_c, t_c, rh_c):
        par = getpar(a_tab, st_c, wet=True, fixed_sg=False, minchk=True)
        mass_c = jnp.where(a_tab.mode_present, jnp.maximum(st_c.mass, a_tab.min_conc), 0.0)
        aso4 = mass_c[a_tab.aso4_idx]
        ano3 = mass_c[a_tab.ano3_idx]
        anh4 = mass_c[a_tab.anh4_idx]
        acl = mass_c[a_tab.acl_idx]
        ah2o = mass_c[a_tab.ah2o_idx]
        g_ij = n2o5_gamma_fine(
            t_c, rh_c,
            aso4[0] + aso4[1], ano3[0] + ano3[1], anh4[0] + anh4[1],
            a_tab.mw[a_tab.aso4_idx], a_tab.mw[a_tab.ano3_idx], a_tab.mw[a_tab.anh4_idx],
        )
        g_k = n2o5_gamma_coarse(
            ah2o[2], acl[2], ano3[2], par.m3[2],
            a_tab.mw[a_tab.ah2o_idx], a_tab.mw[a_tab.acl_idx], a_tab.mw[a_tab.ano3_idx],
        )
        y_ij = _yield_clno2(ah2o[0] + ah2o[1], acl[0] + acl[1], a_tab.mw[a_tab.acl_idx], a_tab.mw[a_tab.ah2o_idx])
        y_k = _yield_clno2(ah2o[2], acl[2], a_tab.mw[a_tab.acl_idx], a_tab.mw[a_tab.ah2o_idx])
        om_ij = jnp.sum(jnp.where(a_tab.om_mask[:, None] & a_tab.wet_mass_mask[:, :2], mass_c[:, :2], 0.0))
        dry_ij = jnp.sum(jnp.where(a_tab.dry_mass_mask[:, :2], mass_c[:, :2], 0.0))
        return (
            par.m2, par.m3, par.de_wet, g_ij, g_k, y_ij, y_k,
            ah2o[0] + ah2o[1], ah2o[2], ano3[0] + ano3[1], ano3[2],
            acl[0] + acl[1], acl[2], aso4[0] + aso4[1], anh4[0] + anh4[1],
            om_ij, dry_ij,
        )

    st_1d = AeroState(aero_in.mass[0, 0], aero_in.num[0, 0], aero_in.srf[0, 0])
    d = jax.vmap(_diag_one)(st_1d, t_1d, rh_1d)
    return {
        "khet": np.asarray(khet_3d[0, 0]),
        "wet_m2": np.asarray(d[0]),
        "wet_m3": np.asarray(d[1]),
        "de_wet": np.asarray(d[2]),
        "gamma_ij": np.asarray(d[3]),
        "gamma_k": np.asarray(d[4]),
        "yield_ij": np.asarray(d[5]),
        "yield_k": np.asarray(d[6]),
        "rh": np.asarray(rh_1d),
        "ah2o_ij": np.asarray(d[7]),
        "ah2o_k": np.asarray(d[8]),
        "ano3_ij": np.asarray(d[9]),
        "ano3_k": np.asarray(d[10]),
        "acl_ij": np.asarray(d[11]),
        "acl_k": np.asarray(d[12]),
        "aso4_ij": np.asarray(d[13]),
        "anh4_ij": np.asarray(d[14]),
        "om_ij": np.asarray(d[15]),
        "dry_ij": np.asarray(d[16]),
    }


def fmt_stats(jax_v: np.ndarray, ftn_v: np.ndarray, floor: float = 1e-30) -> str:
    diff = jax_v - ftn_v
    denom = np.maximum(np.abs(ftn_v), floor)
    rel = np.where(np.abs(ftn_v) > floor, diff / denom, np.where(np.abs(diff) <= floor, 0.0, np.nan))
    valid_rel = rel[np.isfinite(rel)]
    ratio = np.where(np.abs(ftn_v) > floor, jax_v / denom, np.nan)
    valid_rat = ratio[np.isfinite(ratio)]
    med_rat = float(np.median(valid_rat)) if len(valid_rat) else float("nan")
    p95_rel = float(np.percentile(np.abs(valid_rel), 95) * 100.0) if len(valid_rel) else 0.0
    max_rel = float(np.max(np.abs(valid_rel)) * 100.0) if len(valid_rel) else 0.0
    max_abs = float(np.max(np.abs(diff))) if len(diff) else 0.0
    med_ftn = float(np.median(ftn_v)) if len(ftn_v) else 0.0
    return f"med_F={med_ftn:+.3e}  med(J/F)={med_rat:.6f}  p95|rel|={p95_rel:7.3f}%  max|rel|={max_rel:8.3f}%  max|J-F|={max_abs:.3e}"


def main():
    if not os.environ.get("AERO_REPLAY_DIR"):
        raise SystemExit("Set AERO_REPLAY_DIR to the scratch folder that holds the replay inputs and Fortran builds.")
    scratch = Path(os.environ["AERO_REPLAY_DIR"])
    bench_dir = scratch / "bench_data"
    harness_bin = scratch / "aero_build" / "aero_harness"
    nml_dir = scratch / "nml_cb6r5"
    meta_path = scratch / "aero_meta.txt"

    cgrid_names, het_names = parse_harness_meta(meta_path)
    cgrid_idx = {n: i for i, n in enumerate(cgrid_names)}
    het_idx = {n: i for i, n in enumerate(het_names)}

    print(f"Loaded harness metadata: {len(cgrid_names)} CGRID species, {len(het_names)} HETERO rates")
    aero_cells, n2o5_cells = select_cells(bench_dir, cgrid_names)
    n_aloft = sum(1 for c in aero_cells if c["region"] == "aloft")
    n_sfc = sum(1 for c in aero_cells if c["region"] == "surface")
    print(f"Selected {len(aero_cells)} aerosol cells ({n_aloft} aloft L10-30, {n_sfc} surface L1)")
    print(f"Selected {len(n2o5_cells)} nighttime N2O5 cells (L1-15, 00-10 UTC)")

    mech = parse_def_file(get_mechanism_spec("cb6r5_ae7_aq").def_path)
    aero_map = build_aero_mech_map(mech, mech_name="cb6r5_ae7_aq")
    assert tuple(het_names) == aero_map.het_names, "HETERO order mismatch!"

    print("\nRunning Fortran harness on aerosol cells...")
    ftn_a = run_fortran_harness(harness_bin, nml_dir, aero_cells, scratch, "aero")
    print("Running CMAQ-JAX on aerosol cells...")
    jax_a = run_jax_per_process(aero_cells, cgrid_names, mech, aero_map)

    # Sanity check: aero_3d_step == micro_out
    diff_3d_micro = float(np.max(np.abs(jax_a["aero_out"].num - np.asarray(jax_a["micro_out"].num))))
    print(f"Self-check max|aero_3d_step.num - microphysics_step.num| = {diff_3d_micro:.3e}")

    regions = np.array([c["region"] for c in aero_cells])
    is_day = np.array([c["is_day"] for c in aero_cells])
    rh_tag = np.array([c["rh_tag"] for c in aero_cells])

    subsets = [
        ("ALL (200)", np.ones(len(aero_cells), dtype=bool)),
        ("ALOFT (L10-30)", regions == "aloft"),
        ("SURFACE (L1)", regions == "surface"),
        ("ALOFT DAY", (regions == "aloft") & is_day),
        ("ALOFT NIGHT", (regions == "aloft") & (~is_day)),
        ("ALOFT CLEAR", (regions == "aloft") & (rh_tag == "clear")),
        ("ALOFT HUMID", (regions == "aloft") & (rh_tag == "humid")),
    ]

    print("\n" + "=" * 110)
    print("1. END-TO-END 300-s AEROPROC COMPARISON (CMAQ-JAX aero_3d_step vs Fortran AEROPROC)")
    print("=" * 110)
    num_in = jax_a["aero_in"].num
    srf_in = jax_a["aero_in"].srf
    ftn_num_out = np.stack([
        ftn_a["cgrid_out"][:, cgrid_idx["NUMATKN"]],
        ftn_a["cgrid_out"][:, cgrid_idx["NUMACC"]],
        ftn_a["cgrid_out"][:, cgrid_idx["NUMCOR"]],
    ], axis=-1)
    ftn_srf_out = np.stack([
        ftn_a["cgrid_out"][:, cgrid_idx["SRFATKN"]],
        ftn_a["cgrid_out"][:, cgrid_idx["SRFACC"]],
        ftn_a["cgrid_out"][:, cgrid_idx["SRFCOR"]],
    ], axis=-1)

    for sname, mask in subsets:
        print(f"\n--- {sname} (n={int(mask.sum())}) ---")
        for m, nm in enumerate(("NUMATKN", "NUMACC ", "NUMCOR ")):
            print(f"  {nm} end   : {fmt_stats(jax_a['aero_out'].num[mask, m], ftn_num_out[mask, m])}")
        for m, nm in enumerate(("SRFATKN", "SRFACC ", "SRFCOR ")):
            print(f"  {nm} end   : {fmt_stats(jax_a['aero_out'].srf[mask, m], ftn_srf_out[mask, m])}")
        for m, nm in enumerate(("dNUMATKN", "dNUMACC ", "dNUMCOR ")):
            j_d = jax_a["aero_out"].num[mask, m] - num_in[mask, m]
            f_d = ftn_num_out[mask, m] - num_in[mask, m]
            print(f"  {nm} total : {fmt_stats(j_d, f_d, floor=1e-12)}")

    # Print worst cells for NUMATKN and NUMACC end-state
    for m, nm in ((0, "NUMATKN"), (1, "NUMACC")):
        rel = (jax_a["aero_out"].num[:, m] - ftn_num_out[:, m]) / np.maximum(np.abs(ftn_num_out[:, m]), 1e-30)
        order = np.argsort(-np.abs(rel))[:10]
        print(f"\nTop 10 worst relative diffs for {nm}:")
        for idx in order:
            c = aero_cells[idx]
            print(
                f"  cell {idx:3d} {c['day']} h={c['hour_utc']:02d} L={c['lay1']:2d} ({c['region']:7s} "
                f"{'day' if c['is_day'] else 'ngt'} {c['rh_tag']:5s} {c['sulrxn_mode']:12s}) "
                f"T={c['temp_k']:.1f} RH={c['rh']:.2f} "
                f"in={num_in[idx, m]:.3e} F={ftn_num_out[idx, m]:.3e} J={jax_a['aero_out'].num[idx, m]:.3e} "
                f"J/F={jax_a['aero_out'].num[idx, m]/max(ftn_num_out[idx, m], 1e-30):.6f} rel={rel[idx]*100:+.3f}%"
            )

    print("\n" + "=" * 110)
    print("2. PER-PROCESS BREAKDOWN (Nucleation, Condensation/ISORROPIA, Coagulation Intra/Inter, Mode Merging)")
    print("=" * 110)

    # Unpack Fortran sub-step arrays
    # post_org: M0(0:3), M2(3:6), M3(6:9), DRY(9:12), WET(12:15)
    # pre_vol:  M0(0:3), M2(3:6), M3(6:9), DG(9:12), LNSG(12:15), DENS(15:18)
    # post_vol: M0(0:3), M2(3:6), M3(6:9), DG(9:12), LNSG(12:15), DENS(15:18), DRY(18:21), WET(21:24), CGR(24:26)
    # coag_det: BATAT(0:2), BACAC(2:4), BATAC(4:6), BACAT(6:8), C3IJ(8),
    #           DM0_I_INTRA(9), DM0_I_INTER(10), DM0_I_TOT(11), DM0_J_INTRA(12),
    #           MASS_WET_I2J(13), MASS_DRY_I2J(14)
    # merge_det: TRIG(0), AAA(1), XNUM(2), FNUM(3), FM2(4), FM3(5),
    #            DM0_I(6), DM0_J(7), DSRF_I(8), DSRF_J(9), MASS_WET_I2J(10), MASS_DRY_I2J(11)

    ftn_npf_dn = ftn_a["npf_budget"][:, cgrid_idx["NUMATKN"]]
    ftn_npf_dm2 = ftn_a["npf_budget"][:, cgrid_idx["SRFATKN"]]  # Note: mass_transfer.F L535 stores DM2DT*DELT (without PI)
    ftn_npf_dso4 = ftn_a["npf_budget"][:, cgrid_idx["ASO4I"]]

    ftn_cond_num = np.stack([ftn_a["cond_budget"][:, cgrid_idx[k]] for k in ("NUMATKN", "NUMACC", "NUMCOR")], axis=-1)
    ftn_cond_srf = np.stack([ftn_a["cond_budget"][:, cgrid_idx[k]] for k in ("SRFATKN", "SRFACC", "SRFCOR")], axis=-1)

    ftn_coag_num = np.stack([ftn_a["coag_budget"][:, cgrid_idx[k]] for k in ("NUMATKN", "NUMACC", "NUMCOR")], axis=-1)
    ftn_coag_srf = np.stack([ftn_a["coag_budget"][:, cgrid_idx[k]] for k in ("SRFATKN", "SRFACC", "SRFCOR")], axis=-1)

    ftn_grow_num = np.stack([ftn_a["growth_budget"][:, cgrid_idx[k]] for k in ("NUMATKN", "NUMACC", "NUMCOR")], axis=-1)
    ftn_grow_srf = np.stack([ftn_a["growth_budget"][:, cgrid_idx[k]] for k in ("SRFATKN", "SRFACC", "SRFCOR")], axis=-1)

    for sname, mask in [("ALOFT (L10-30)", regions == "aloft"), ("SURFACE (L1)", regions == "surface")]:
        print(f"\n================ {sname} (n={int(mask.sum())}) ================")

        print("[A] ORGAER (SOA partitioning -> pre-VOLINORG wet state)")
        for m, ml in enumerate(("I", "J", "K")):
            print(f"  pre_vol M2_wet({ml}): {fmt_stats(np.asarray(jax_a['pre_vol_par'].m2)[mask, m], ftn_a['pre_vol'][mask, 3+m])}")
            print(f"  pre_vol M3_wet({ml}): {fmt_stats(np.asarray(jax_a['pre_vol_par'].m3)[mask, m], ftn_a['pre_vol'][mask, 6+m])}")
            print(f"  pre_vol DG({ml})    : {fmt_stats(np.asarray(jax_a['pre_vol_par'].dg)[mask, m], ftn_a['pre_vol'][mask, 9+m])}")

        print("[B] NUCLEATION (NEWPART3)")
        npf_active = mask & (ftn_npf_dn > 0.0) | (mask & (jax_a["npf_dn"] > 0.0))
        print(f"  active cells: F={int((mask & (ftn_npf_dn > 0)).sum())}, J={int((mask & (jax_a['npf_dn'] > 0)).sum())}")
        if npf_active.any():
            print(f"  NPF dNUMATKN  : {fmt_stats(jax_a['npf_dn'][npf_active], ftn_npf_dn[npf_active], floor=1e-12)}")
            print(f"  NPF dM2(I)    : {fmt_stats(jax_a['npf_dm2'][npf_active], ftn_npf_dm2[npf_active], floor=1e-30)}")
            print(f"  NPF dASO4I    : {fmt_stats(jax_a['npf_dm_so4'][npf_active], ftn_npf_dso4[npf_active], floor=1e-20)}")

        print("[C] CONDENSATION / VOLINORG (post-VOLINORG state & CGR)")
        for m, ml in enumerate(("I", "J", "K")):
            print(f"  post_vol M0({ml})   : {fmt_stats(np.asarray(jax_a['vol_par'].m0)[mask, m], ftn_a['post_vol'][mask, m])}")
            print(f"  post_vol M2({ml})   : {fmt_stats(np.asarray(jax_a['vol_par'].m2)[mask, m], ftn_a['post_vol'][mask, 3+m])}")
            print(f"  post_vol M3({ml})   : {fmt_stats(np.asarray(jax_a['vol_par'].m3)[mask, m], ftn_a['post_vol'][mask, 6+m])}")
            print(f"  post_vol DG({ml})   : {fmt_stats(np.asarray(jax_a['vol_par'].dg)[mask, m], ftn_a['post_vol'][mask, 9+m])}")
            print(f"  post_vol LNSG({ml}) : {fmt_stats(np.asarray(jax_a['vol_par'].lnsg)[mask, m], ftn_a['post_vol'][mask, 12+m])}")
            print(f"  post_vol DENS({ml}) : {fmt_stats(np.asarray(jax_a['vol_par'].dens)[mask, m], ftn_a['post_vol'][mask, 15+m])}")
            print(f"  post_vol DRY({ml})  : {fmt_stats(jax_a['vol_dry'][mask, m], ftn_a['post_vol'][mask, 18+m])}")
            print(f"  post_vol WET({ml})  : {fmt_stats(jax_a['vol_wet'][mask, m], ftn_a['post_vol'][mask, 21+m])}")
        cgr_active = mask & ((ftn_a["post_vol"][:, 24] > 0) | (jax_a["vol_cgr"][:, 0] > 0))
        if cgr_active.any():
            print(f"  CGR(I)        : {fmt_stats(jax_a['vol_cgr'][cgr_active, 0], ftn_a['post_vol'][cgr_active, 24], floor=1e-30)}")
            print(f"  CGR(J)        : {fmt_stats(jax_a['vol_cgr'][cgr_active, 1], ftn_a['post_vol'][cgr_active, 25], floor=1e-30)}")

        print("[D] COAGULATION (GETCOAGS intra-modal & inter-modal)")
        cc = jax_a["coag_coeffs"]
        print(f"  BATAT(1) qn11 : {fmt_stats(np.asarray(cc.qn11)[mask], ftn_a['coag_det'][mask, 0])}")
        print(f"  BACAC(1) qn22 : {fmt_stats(np.asarray(cc.qn22)[mask], ftn_a['coag_det'][mask, 2])}")
        print(f"  BATAC(1) qn12 : {fmt_stats(np.asarray(cc.qn12)[mask], ftn_a['coag_det'][mask, 4])}")
        print(f"  C3IJ     qv12 : {fmt_stats(np.asarray(cc.qv12)[mask], ftn_a['coag_det'][mask, 8])}")
        print(f"  dM0_I intra   : {fmt_stats(jax_a['dm0_i_intra'][mask], ftn_a['coag_det'][mask, 9], floor=1e-12)}")
        print(f"  dM0_I inter   : {fmt_stats(jax_a['dm0_i_inter'][mask], ftn_a['coag_det'][mask, 10], floor=1e-12)}")
        print(f"  dM0_I total   : {fmt_stats(jax_a['dm0_i_tot'][mask], ftn_a['coag_det'][mask, 11], floor=1e-12)}")
        print(f"  dM0_J intra   : {fmt_stats(jax_a['dm0_j_intra'][mask], ftn_a['coag_det'][mask, 12], floor=1e-12)}")
        print(f"  mass_wet I->J : {fmt_stats(jax_a['mass_wet_i2j_coag'][mask], ftn_a['coag_det'][mask, 13], floor=1e-18)}")
        print(f"  mass_dry I->J : {fmt_stats(jax_a['mass_dry_i2j_coag'][mask], ftn_a['coag_det'][mask, 14], floor=1e-18)}")

        print("[E] MODE MERGING / RENAMING (MODEMERGE / GETAF)")
        f_trig = mask & (ftn_a["merge_det"][:, 0] > 0.5)
        j_trig = mask & (jax_a["merge_fracs"][:, 2] > 0.0)
        both_trig = f_trig | j_trig
        print(f"  merge triggered: F={int(f_trig.sum())}, J={int(j_trig.sum())}, F&J={int((f_trig & j_trig).sum())}, mismatch={int((f_trig ^ j_trig).sum())}")
        if both_trig.any():
            print(f"  FNUM          : {fmt_stats(jax_a['merge_fracs'][both_trig, 0], ftn_a['merge_det'][both_trig, 3], floor=1e-18)}")
            print(f"  FM2           : {fmt_stats(jax_a['merge_fracs'][both_trig, 1], ftn_a['merge_det'][both_trig, 4], floor=1e-18)}")
            print(f"  FM3           : {fmt_stats(jax_a['merge_fracs'][both_trig, 2], ftn_a['merge_det'][both_trig, 5], floor=1e-18)}")
            print(f"  dNUMATKN mrg  : {fmt_stats(jax_a['dm0_i_merge'][both_trig], ftn_a['merge_det'][both_trig, 6], floor=1e-12)}")
            print(f"  dNUMACC  mrg  : {fmt_stats(jax_a['dm0_j_merge'][both_trig], ftn_a['merge_det'][both_trig, 7], floor=1e-12)}")
            print(f"  dSRFATKN mrg  : {fmt_stats(jax_a['dsrf_i_merge'][both_trig], ftn_a['merge_det'][both_trig, 8], floor=1e-20)}")
            print(f"  dSRFACC  mrg  : {fmt_stats(jax_a['dsrf_j_merge'][both_trig], ftn_a['merge_det'][both_trig, 9], floor=1e-20)}")
            print(f"  mass_wet I->J : {fmt_stats(jax_a['mass_wet_i2j_merge'][both_trig], ftn_a['merge_det'][both_trig, 10], floor=1e-18)}")
            print(f"  mass_dry I->J : {fmt_stats(jax_a['mass_dry_i2j_merge'][both_trig], ftn_a['merge_det'][both_trig, 11], floor=1e-18)}")

    # =========================================================================
    # Part 3: N2O5 Nighttime Heterogeneous Chemistry (Layers 1-15, 00-10 UTC)
    # =========================================================================
    print("\n" + "=" * 110)
    print("3. NIGHTTIME N2O5 HETEROGENEOUS CHEMISTRY (Layers 1-15, 00-10 UTC)")
    print("=" * 110)
    print("Running Fortran harness on N2O5 nighttime cells...")
    ftn_n = run_fortran_harness(harness_bin, nml_dir, n2o5_cells, scratch, "n2o5")
    print("Running CMAQ-JAX compute_khetero_3d on N2O5 nighttime cells...")
    jax_n = run_jax_hetchem(n2o5_cells, cgrid_names, mech, aero_map)

    n_reg = np.array([c["region"] for c in n2o5_cells])
    for sname, mask in [
        ("ALL NIGHT (L1-15)", np.ones(len(n2o5_cells), dtype=bool)),
        ("SURFACE (L1)", n_reg == "n2o5_sfc"),
        ("RESIDUAL (L2-15)", n_reg == "n2o5_res"),
    ]:
        print(f"\n--- {sname} (n={int(mask.sum())}) ---")
        for hname in (
            "HETERO_N2O5IJ",
            "HETERO_N2O5K",
            "HETERO_H2NO3PAIJ",
            "HETERO_H2NO3PBIJ",
            "HETERO_H2NO3PAK",
            "HETERO_H2NO3PBK",
        ):
            hi = het_idx[hname]
            print(f"  {hname:18s}: {fmt_stats(jax_n['khet'][mask, hi], ftn_n['khet'][mask, hi], floor=1e-25)}")
        hd = ftn_n["het_diag"]
        print(f"  GAMMA_N2O5IJ      : {fmt_stats(jax_n['gamma_ij'][mask], hd[mask, 9], floor=1e-20)}")
        print(f"  GAMMA_N2O5K       : {fmt_stats(jax_n['gamma_k'][mask],  hd[mask, 10], floor=1e-20)}")
        print(f"  YCLNO2IJ          : {fmt_stats(jax_n['yield_ij'][mask], hd[mask, 11], floor=1e-20)}")
        print(f"  YCLNO2K           : {fmt_stats(jax_n['yield_k'][mask],  hd[mask, 12], floor=1e-20)}")
        print(f"  WET_SRF_I (pi*M2) : {fmt_stats(PI * jax_n['wet_m2'][mask, 0], PI * hd[mask, 0], floor=1e-20)}")
        print(f"  WET_SRF_J (pi*M2) : {fmt_stats(PI * jax_n['wet_m2'][mask, 1], PI * hd[mask, 1], floor=1e-20)}")
        print(f"  WET_SRF_K (pi*M2) : {fmt_stats(PI * jax_n['wet_m2'][mask, 2], PI * hd[mask, 2], floor=1e-20)}")
        print(f"  DE_WET_J          : {fmt_stats(jax_n['de_wet'][mask, 1], hd[mask, 7], floor=1e-20)}")
        print(f"  AIRRH             : {fmt_stats(jax_n['rh'][mask], hd[mask, 13], floor=1e-12)}")
        print(f"  AH2O_IJ [ug/m3]   : {fmt_stats(jax_n['ah2o_ij'][mask], hd[mask, 14], floor=1e-15)}")
        print(f"  AH2O_K  [ug/m3]   : {fmt_stats(jax_n['ah2o_k'][mask],  hd[mask, 15], floor=1e-15)}")
        print(f"  ANO3_IJ [ug/m3]   : {fmt_stats(jax_n['ano3_ij'][mask], hd[mask, 16], floor=1e-15)}")
        print(f"  ACL_IJ  [ug/m3]   : {fmt_stats(jax_n['acl_ij'][mask],  hd[mask, 18], floor=1e-15)}")
        print(f"  ASO4_IJ [ug/m3]   : {fmt_stats(jax_n['aso4_ij'][mask], hd[mask, 20], floor=1e-15)}")
        print(f"  ANH4_IJ [ug/m3]   : {fmt_stats(jax_n['anh4_ij'][mask], hd[mask, 21], floor=1e-15)}")
        f_om_frac = hd[mask, 22] / np.maximum(hd[mask, 23], 1e-30)
        j_om_frac = jax_n["om_ij"][mask] / np.maximum(jax_n["dry_ij"][mask], 1e-30)
        print(f"  OM_FRAC_IJ        : {fmt_stats(j_om_frac, f_om_frac, floor=1e-15)}")


if __name__ == "__main__":
    main()
