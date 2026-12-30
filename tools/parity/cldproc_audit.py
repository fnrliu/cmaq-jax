"""Comprehensive offline audit (end-to-end CLDPROC/WDEP parity is the validated part; the AQCHEM internal-trace section is unfinished and its numbers are not meaningful) of CMAQ v6.0 Fortran CLDPROC/AQCHEM vs cmaq-jax cldproc_3d_step/aqchem."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import netCDF4
import numpy as np

WT = Path(os.environ.get("CLOUD_AUDIT_WT", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(WT / "src"))

from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.aero_data import AeroState, IACC, IAIT, ICOR
from cmaq_jax.aq_data import (
    LACL, LNH4, LNO3, LNUM, LSO2, LSO4, build_aq_data_table,
)
from cmaq_jax.aqchem import (
    _aqchem_finalize,
    _aqchem_i20c_step,
    _aqchem_prepare,
    aqchem,
)
from cmaq_jax.box import CB6r5Model
from cmaq_jax.cldproc import CloudMet3D, cldproc_3d_step
from cmaq_jax.io_cmaq import convert_mcip_units
from cmaq_jax.mechanisms import get_mechanism_spec

if not os.environ.get("CLOUD_AUDIT_DIR"):
    raise SystemExit("Set CLOUD_AUDIT_DIR to the scratch folder that holds the audit data, CMAQ source and Fortran builds.")
SCRATCH = Path(os.environ["CLOUD_AUDIT_DIR"])
DATA = SCRATCH / "data"
CMAQ_MECH = SCRATCH / "cmaq_v6/repo/CCTM/src/MECHS/cb6r5_ae7_aq"
DRIVER_F32 = SCRATCH / "cldproc_build/cldproc_driver"
DRIVER_F64 = SCRATCH / "cldproc_build_f64/cldproc_driver"
DRIVER_DIAG = SCRATCH / "cldproc_build_diag/cldproc_driver_diag"
TR_NML = WT / "tools/cldproc_harness/empty_tr.nml"

GC_NML = CMAQ_MECH / "GC_cb6r5_ae7_aq.nml"
AE_NML = CMAQ_MECH / "AE_cb6r5_ae7_aq.nml"
NR_NML = CMAQ_MECH / "NR_cb6r5_ae7_aq.nml"

# 1. Query Fortran species
out = subprocess.check_output(
    [str(DRIVER_F32), "dump_species", str(GC_NML), str(AE_NML), str(NR_NML), str(TR_NML)],
    text=True,
)
cgrid_names, wdep_names = [], []
for line in out.splitlines():
    p = line.split()
    if p[0] == "CGRID":
        cgrid_names.append(p[2])
    elif p[0].startswith("WDEP_"):
        wdep_names.append(p[2])
nspcsd = len(cgrid_names)
n_spc_wdep = len(wdep_names)
cgrid_idx = {nm: i for i, nm in enumerate(cgrid_names)}
wdep_idx = {nm: i for i, nm in enumerate(wdep_names)}

# 2. Build JAX tables
mech_spec = get_mechanism_spec("cb6r5_ae7_aq")
model = CB6r5Model.from_mechanism(mech_spec.name)
aero_map = build_aero_mech_map(model.mech, mech_name=mech_spec.name)
aero_table = aero_map.aero_table
aq_table = build_aq_data_table(
    gc_nml_path=mech_spec.gc_nml_path,
    ae_nml_path=mech_spec.ae_nml_path,
    nr_nml_path=mech_spec.nr_nml_path,
    aero_table=aero_table,
    gc_species_override=model.mech.species,
    nr_species_override=aero_map.nr_names,
)

# 3. Load datasets
grid_ds = netCDF4.Dataset(DATA / "GRIDCRO2D_220701.nc")
lwmask_2d = np.asarray(grid_ds.variables["LWMASK"][0, 0], np.float64)
lat_2d = np.asarray(grid_ds.variables["LAT"][0, 0], np.float64)
lon_2d = np.asarray(grid_ds.variables["LON"][0, 0], np.float64)
ocean_ds = netCDF4.Dataset(DATA / "OCEAN_07_L3m_MC_CHL_chlor_a_12SE1.nc")
seawater_2d = np.asarray(ocean_ds.variables["OPEN"][0, 0], float) + np.asarray(ocean_ds.variables["SURF"][0, 0], float)

cgrid_ds = [
    netCDF4.Dataset(DATA / "CCTM_CGRID_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220701.nc"),
    netCDF4.Dataset(DATA / "CCTM_CGRID_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220702.nc"),
]
m2_ds = [netCDF4.Dataset(DATA / "METCRO2D_220701.nc"), netCDF4.Dataset(DATA / "METCRO2D_220702.nc")]
m3_ds = [netCDF4.Dataset(DATA / "METCRO3D_220701.nc"), netCDF4.Dataset(DATA / "METCRO3D_220702.nc")]
wd_ds = [
    netCDF4.Dataset(DATA / "CCTM_WETDEP1_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220701.nc"),
    netCDF4.Dataset(DATA / "CCTM_WETDEP1_v6_gcc_Bench_2022_12SE1_cb6r5_ae7_aq_20220702.nc"),
]

def compute_cosz(hr_utc, lat, lon):
    decl = np.deg2rad(23.0)
    lat_r = np.deg2rad(lat)
    ha = np.deg2rad(15.0 * (hr_utc - 12.0) + lon)
    return float(np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha))

time_pairs = [
    (0, 0, 24, 23),
    (1, 1, 24, 23),
    (0, 1, 1, 0),
    (0, 0, 19, 18),
    (1, 1, 19, 18),
    (0, 1, 9, 8),
]

selected = []
seen_rc = set()

def pick_regime(regime_name, n_ocean, n_land, cond_fn, score_mode="so2"):
    oc_cands, la_cands = [], []
    for cg_d, m_d, t_m, t_w in time_pairs:
        rc = np.asarray(m2_ds[m_d].variables["RC"][t_m, 0], float)
        rn = np.asarray(m2_ds[m_d].variables["RN"][t_m, 0], float)
        qc = np.asarray(m3_ds[m_d].variables["QC"][t_m], float)
        qi = np.asarray(m3_ds[m_d].variables["QI"][t_m], float)
        qr = np.asarray(m3_ds[m_d].variables["QR"][t_m], float)
        qs = np.asarray(m3_ds[m_d].variables["QS"][t_m], float)
        qg = np.asarray(m3_ds[m_d].variables["QG"][t_m], float)
        ta0 = np.asarray(m3_ds[m_d].variables["TA"][t_m, 0], float)
        qv0 = np.asarray(m3_ds[m_d].variables["QV"][t_m, 0], float)
        pr0 = np.asarray(m3_ds[m_d].variables["PRES"][t_m, 0], float)
        # Approx surface RH
        es0 = 611.2 * np.exp(19.83 - 5417.4 / ta0)
        e0 = pr0 * qv0 / (0.622 + 0.378 * qv0)
        rh0 = e0 / es0
        qmax = np.maximum.reduce([qc, qi, qr, qs, qg]).max(axis=0)
        qcmax = qc.max(axis=0)
        so2w = np.asarray(wd_ds[m_d].variables["SO2"][t_w, 0], float)
        mask = cond_fn(rc, rn, qcmax, qmax, rh0, t_m)
        rr, cc = np.where(mask)
        for r, c in zip(rr, cc):
            key = (m_d, t_m, int(r), int(c))
            if key in seen_rc:
                continue
            if score_mode == "so2":
                sc = float(so2w[r, c])
            elif score_mode == "qc":
                sc = float(qcmax[r, c])
            elif score_mode == "high_rh":
                sc = float(rh0[r, c])
            else:
                sc = -float(rh0[r, c])
            item = (sc, cg_d, m_d, t_m, t_w, int(r), int(c), regime_name)
            (oc_cands if seawater_2d[r, c] > 0.5 else la_cands).append(item)
    oc_cands.sort(key=lambda x: x[0], reverse=True)
    la_cands.sort(key=lambda x: x[0], reverse=True)
    def take_diverse(cands, n_want):
        picked, used = [], set()
        for it in cands:
            _, cg_d, m_d, t_m, t_w, r, c, reg = it
            if (r // 2, c // 2, m_d, t_m) in used and len(cands) > n_want * 3:
                continue
            used.add((r // 2, c // 2, m_d, t_m))
            seen_rc.add((m_d, t_m, r, c))
            picked.append(it)
            if len(picked) >= n_want:
                break
        return picked
    selected.extend(take_diverse(oc_cands, n_ocean))
    selected.extend(take_diverse(la_cands, n_land))

pick_regime("res_only",       9, 9, lambda rc, rn, qcm, qm, rh0, tm: (rn > 0.05) & (rc <= 0.0) & (qcm > 1e-5), "so2")
pick_regime("conv_only",      9, 9, lambda rc, rn, qcm, qm, rh0, tm: (rc > 0.05) & (rn <= 0.0), "so2")
pick_regime("mixed",          9, 9, lambda rc, rn, qcm, qm, rh0, tm: (rc > 0.05) & (rn > 0.05) & (qcm > 1e-5), "so2")
pick_regime("nonprecip_res",  3, 3, lambda rc, rn, qcm, qm, rh0, tm: (rc <= 0.0) & (rn <= 0.0) & (qcm > 1e-4), "qc")
pick_regime("nonprecip_conv", 3, 3, lambda rc, rn, qcm, qm, rh0, tm: (rc <= 0.0) & (rn <= 0.0) & (qm <= 0.0) & (rh0 > 0.78) & (tm == 19), "high_rh")
pick_regime("clear",          3, 3, lambda rc, rn, qcm, qm, rh0, tm: (rc <= 0.0) & (rn <= 0.0) & (qm <= 0.0) & (rh0 < 0.45), "low_rh")

n_cols = len(selected)
nlays, dt_sec, metstep_hr, dx1_m = 35, 300, 1.0, 12000.0
print(f"Selected {n_cols} columns:", Counter(x[7] for x in selected))

ta_arr = np.zeros((nlays, n_cols))
pres_arr = np.zeros((nlays, n_cols))
qv_arr = np.zeros((nlays, n_cols))
zf_arr = np.zeros((nlays, n_cols))
zh_arr = np.zeros((nlays, n_cols))
dens_arr = np.zeros((nlays, n_cols))
qc_arr = np.zeros((nlays, n_cols))
qi_arr = np.zeros((nlays, n_cols))
qr_arr = np.zeros((nlays, n_cols))
qs_arr = np.zeros((nlays, n_cols))
qg_arr = np.zeros((nlays, n_cols))
pbl_arr = np.zeros(n_cols)
rn_arr = np.zeros(n_cols)
rc_arr = np.zeros(n_cols)
lw_arr = np.zeros(n_cols)
cosz_arr = np.zeros(n_cols)
cgrid_in = np.zeros((n_cols, nlays, nspcsd))

cgrid_cache = [{}, {}]
for d in (0, 1):
    for s_idx, name in enumerate(cgrid_names):
        if name in cgrid_ds[d].variables:
            cgrid_cache[d][s_idx] = np.asarray(cgrid_ds[d].variables[name][0], np.float64)

for k, (sc, cg_d, m_d, t_m, t_w, r, c, reg) in enumerate(selected):
    m3, m2 = m3_ds[m_d], m2_ds[m_d]
    ta_arr[:, k]   = m3.variables["TA"][t_m, :, r, c]
    pres_arr[:, k] = m3.variables["PRES"][t_m, :, r, c]
    qv_arr[:, k]   = m3.variables["QV"][t_m, :, r, c]
    zf_arr[:, k]   = m3.variables["ZF"][t_m, :, r, c]
    zh_arr[:, k]   = m3.variables["ZH"][t_m, :, r, c]
    dens_arr[:, k] = m3.variables["DENS"][t_m, :, r, c]
    qc_arr[:, k]   = np.maximum(m3.variables["QC"][t_m, :, r, c], 0.0)
    qi_arr[:, k]   = np.maximum(m3.variables["QI"][t_m, :, r, c], 0.0)
    qr_arr[:, k]   = np.maximum(m3.variables["QR"][t_m, :, r, c], 0.0)
    qs_arr[:, k]   = np.maximum(m3.variables["QS"][t_m, :, r, c], 0.0)
    qg_arr[:, k]   = np.maximum(m3.variables["QG"][t_m, :, r, c], 0.0)
    pbl_arr[k]     = float(m2.variables["PBL"][t_m, 0, r, c])
    rn_arr[k]      = max(float(m2.variables["RN"][t_m, 0, r, c]), 0.0)
    rc_arr[k]      = max(float(m2.variables["RC"][t_m, 0, r, c]), 0.0)
    lw_arr[k]      = float(lwmask_2d[r, c])
    cosz_arr[k]    = compute_cosz(t_m % 24, lat_2d[r, c], lon_2d[r, c])
    for s_idx, arr3d in cgrid_cache[cg_d].items():
        cgrid_in[k, :, s_idx] = arr3d[:, r, c]

in_bin = SCRATCH / "audit_in.bin"
with open(in_bin, "wb") as f:
    f.write(struct.pack("<4i", n_cols, nlays, dt_sec, nspcsd))
    f.write(struct.pack("<2d", metstep_hr, dx1_m))
    for k in range(n_cols):
        for arr in (ta_arr, pres_arr, qv_arr, zf_arr, zh_arr, dens_arr,
                    qc_arr, qi_arr, qr_arr, qs_arr, qg_arr):
            f.write(np.ascontiguousarray(arr[:, k], dtype="<f8").tobytes())
        f.write(struct.pack("<5d", pbl_arr[k], rn_arr[k], rc_arr[k], lw_arr[k], cosz_arr[k]))
        f.write(np.asfortranarray(cgrid_in[k], dtype="<f8").tobytes(order="F"))

def run_fortran(driver_path, out_path, extra_env=None):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    subprocess.check_call(
        [str(driver_path), "cldproc", str(GC_NML), str(AE_NML), str(NR_NML), str(TR_NML), str(in_bin), str(out_path)],
        env=env,
    )
    cg_out = np.zeros((n_cols, nlays, nspcsd), np.float64)
    tot_dep = np.zeros((n_cols, n_spc_wdep + 1), np.float64)
    conv_dep = np.zeros((n_cols, n_spc_wdep + 12), np.float64)
    with open(out_path, "rb") as f:
        nc_o, nl_o, ns_o, nw_o = struct.unpack("<4i", f.read(16))
        for k in range(n_cols):
            cg_out[k] = np.frombuffer(f.read(nlays * nspcsd * 8), dtype="<f8").reshape((nlays, nspcsd), order="F")
            tot_dep[k] = np.frombuffer(f.read((n_spc_wdep + 1) * 8), dtype="<f8")
            conv_dep[k] = np.frombuffer(f.read((n_spc_wdep + 12) * 8), dtype="<f8")
    return cg_out, tot_dep, conv_dep

diag_bin = SCRATCH / "aqchem_trace.bin"
f32_cg, f32_tot, f32_conv = run_fortran(DRIVER_DIAG, SCRATCH / "audit_out_f32.bin", {"AQDIAG_OUT": str(diag_bin)})
f64_cg, f64_tot, f64_conv = run_fortran(DRIVER_F64, SCRATCH / "audit_out_f64.bin")

regimes = np.array([x[7] for x in selected])
# Check how many nonprecip_conv actually formed ICLDTYPE=2 clouds (CONV_DEP(N_SPC_WDEP+8) > 0)
np_frac = f32_conv[:, n_spc_wdep + 7]
pr_frac = f32_conv[:, n_spc_wdep + 6]
print(f"Fortran convective clouds formed: precip (ICLDTYPE=1) = {(pr_frac > 0).sum()}, non-precip (ICLDTYPE=2) = {(np_frac > 0).sum()}")
for reg in ["res_only", "conv_only", "mixed", "nonprecip_res", "nonprecip_conv", "clear"]:
    m = regimes == reg
    print(f"  {reg:15s}: n={m.sum():2d}, precip_conv={(pr_frac[m]>0).sum():2d}, nonprecip_conv={(np_frac[m]>0).sum():2d}")

# 4. Run JAX cldproc_3d_step (both default batching and small multi-batch)
gc_names = list(model.mech.species)
nr_names = list(aero_map.nr_names)
ae_species = list(aero_table.species)
ae_modal_set = {aero_table.modal_name(i, m) for i in range(len(ae_species)) for m in range(3) if aero_table.mode_present[i, m]}

conc_in = np.zeros((nlays, 1, n_cols, len(gc_names)), np.float64)
for i, nm in enumerate(gc_names):
    if nm in cgrid_idx and nm not in ae_modal_set:
        conc_in[:, 0, :, i] = cgrid_in[:, :, cgrid_idx[nm]].T

nr_in = np.zeros((nlays, 1, n_cols, len(nr_names)), np.float64)
for i, nm in enumerate(nr_names):
    if nm in cgrid_idx:
        nr_in[:, 0, :, i] = cgrid_in[:, :, cgrid_idx[nm]].T

aero_mass_in = np.zeros((nlays, 1, n_cols, len(ae_species), 3), np.float64)
for i in range(len(ae_species)):
    for m in range(3):
        if aero_table.mode_present[i, m]:
            nm = aero_table.modal_name(i, m)
            aero_mass_in[:, 0, :, i, m] = cgrid_in[:, :, cgrid_idx[nm]].T

aero_num_in = np.zeros((nlays, 1, n_cols, 3), np.float64)
aero_srf_in = np.zeros((nlays, 1, n_cols, 3), np.float64)
for m, (nn, sn) in enumerate([("NUMATKN", "SRFATKN"), ("NUMACC", "SRFACC"), ("NUMCOR", "SRFCOR")]):
    aero_num_in[:, 0, :, m] = cgrid_in[:, :, cgrid_idx[nn]].T
    aero_srf_in[:, 0, :, m] = cgrid_in[:, :, cgrid_idx[sn]].T

aero_in = AeroState(mass=jnp.asarray(aero_mass_in), num=jnp.asarray(aero_num_in), srf=jnp.asarray(aero_srf_in))
pres_atm, h2o_ppmv = convert_mcip_units(pres_arr, qv_arr)
cloud_met = CloudMet3D(
    qc=jnp.asarray(qc_arr[:, None, :]), qi=jnp.asarray(qi_arr[:, None, :]),
    qr=jnp.asarray(qr_arr[:, None, :]), qs=jnp.asarray(qs_arr[:, None, :]),
    qg=jnp.asarray(qg_arr[:, None, :]),
    rn=jnp.asarray(rn_arr[None, :]), rc=jnp.asarray(rc_arr[None, :]),
    lwmask=jnp.asarray(lw_arr[None, :]), cosz=jnp.asarray(cosz_arr[None, :]),
    metstep_hr=jnp.asarray(metstep_hr),
)

res_def = cldproc_3d_step(
    aq_table, jnp.asarray(conc_in), jnp.asarray(nr_in), aero_in,
    jnp.asarray(ta_arr[:, None, :]), jnp.asarray(pres_atm[:, None, :]), jnp.asarray(h2o_ppmv[:, None, :]),
    jnp.asarray(zf_arr[:, None, :]), jnp.asarray(zh_arr[:, None, :]), jnp.asarray(pbl_arr[None, :]),
    jnp.asarray(dens_arr[:, None, :]), cloud_met, dx1_m, float(dt_sec),
    aqchem_max_substeps=256, aqchem_smooth_ph=False, check_convergence=True,
)
# Also test forced multi-batch packing!
res_mb = cldproc_3d_step(
    aq_table, jnp.asarray(conc_in), jnp.asarray(nr_in), aero_in,
    jnp.asarray(ta_arr[:, None, :]), jnp.asarray(pres_atm[:, None, :]), jnp.asarray(h2o_ppmv[:, None, :]),
    jnp.asarray(zf_arr[:, None, :]), jnp.asarray(zh_arr[:, None, :]), jnp.asarray(pbl_arr[None, :]),
    jnp.asarray(dens_arr[:, None, :]), cloud_met, dx1_m, float(dt_sec),
    res_batch_size=32, conv_batch_size=8,
    aqchem_max_substeps=256, aqchem_smooth_ph=False, check_convergence=True,
)
mb_diff_c = float(jnp.max(jnp.abs(res_def.conc - res_mb.conc)))
mb_diff_w = float(jnp.max(jnp.abs(res_def.wdep - res_mb.wdep)))
mb_diff_a = float(jnp.max(jnp.abs(res_def.aero.mass - res_mb.aero.mass)))
print(f"\nMulti-batch packing check (res_batch=32, conv_batch=8 vs default): max|conc|={mb_diff_c:.3e}, max|wdep|={mb_diff_w:.3e}, max|aero|={mb_diff_a:.3e}")

# Build JAX wdep dict
j_wdep = {}
for i, nm in enumerate(gc_names):
    if nm not in ae_modal_set:
        j_wdep[nm] = np.asarray(res_def.wdep[0, :, i], np.float64)
for i, nm in enumerate(nr_names):
    j_wdep[nm] = np.asarray(res_def.nr_wdep[0, :, i], np.float64)
for i in range(len(ae_species)):
    for m in range(3):
        if aero_table.mode_present[i, m]:
            j_wdep[aero_table.modal_name(i, m)] = np.asarray(res_def.aero_wdep.mass[0, :, i, m], np.float64)
for m, (nn, sn) in enumerate([("NUMATKN", "SRFATKN"), ("NUMACC", "SRFACC"), ("NUMCOR", "SRFCOR")]):
    j_wdep[nn] = np.asarray(res_def.aero_wdep.num[0, :, m], np.float64)
    j_wdep[sn] = np.asarray(res_def.aero_wdep.srf[0, :, m], np.float64)
j_wdep["HPLUS"] = np.asarray(res_def.hp_wdep[0, :], np.float64)

# Compare JAX vs Fortran-f64 across ALL 141 WDEP + HPLUS species!
print("\n=== ALL WDEP SPECIES: JAX vs FORTRAN-F64 (and FORTRAN-F32) ===")
bad_f64 = []
for i, nm in enumerate(wdep_names + ["HPLUS"]):
    fv32 = f32_tot[:, n_spc_wdep] if nm == "HPLUS" else f32_tot[:, i]
    fv64 = f64_tot[:, n_spc_wdep] if nm == "HPLUS" else f64_tot[:, i]
    jv = j_wdep[nm]
    s32, s64, sj = fv32.sum(), fv64.sum(), jv.sum()
    if max(abs(s64), abs(sj)) < 1e-30:
        continue
    rel64 = abs(sj - s64) / max(abs(s64), 1e-30)
    nz = np.abs(fv64) > 1e-9 * max(np.max(np.abs(fv64)), 1e-30)
    max_col_rel64 = np.max(np.abs(jv[nz] - fv64[nz]) / np.abs(fv64[nz])) if np.any(nz) else 0.0
    if rel64 > 1e-7 or max_col_rel64 > 1e-5:
        bad_f64.append((nm, s32, s64, sj, sj/s32 if s32>0 else np.nan, sj/s64 if s64>0 else np.nan, max_col_rel64))
print(f"WDEP species with |sum_J/sum_F64 - 1| > 1e-7 or max_col_rel > 1e-5: {len(bad_f64)}")
for nm, s32, s64, sj, r32, r64, mcr in bad_f64:
    print(f"  {nm:12s} F32={s32:12.5e} F64={s64:12.5e} JAX={sj:12.5e} J/F32={r32:8.5f} J/F64={r64:10.7f} maxColRel64={mcr:9.3e}")

# Specifically print CO, NO, NO2, ECH4, CLNO2, SO2, ASO4J, HPLUS comparing F32 vs F64 vs JAX!
print("\n=== FLOAT32 ROUNDOFF CHECK (CO, NO, NO2, ECH4, CLNO2 vs SO2, ASO4J, HPLUS) ===")
for nm in ["SO2", "ASO4J", "HPLUS", "CO", "NO", "NO2", "ECH4", "CLNO2"]:
    idx = n_spc_wdep if nm == "HPLUS" else wdep_idx[nm]
    s32, s64, sj = f32_tot[:, idx].sum(), f64_tot[:, idx].sum(), j_wdep[nm].sum()
    print(f"  {nm:8s}: F32={s32:13.6e}  F64={s64:13.6e}  JAX={sj:13.6e}  J/F32={sj/s32:9.5f}  J/F64={sj/s64:11.8f}")

# Compare ALL 227 CGRID species (JAX vs F64 and F32)
def get_jax_out(nm):
    if nm == "NUMATKN": return np.asarray(res_def.aero.num[:, 0, :, 0], np.float64)
    if nm == "NUMACC":  return np.asarray(res_def.aero.num[:, 0, :, 1], np.float64)
    if nm == "NUMCOR":  return np.asarray(res_def.aero.num[:, 0, :, 2], np.float64)
    if nm == "SRFATKN": return np.asarray(res_def.aero.srf[:, 0, :, 0], np.float64)
    if nm == "SRFACC":  return np.asarray(res_def.aero.srf[:, 0, :, 1], np.float64)
    if nm == "SRFCOR":  return np.asarray(res_def.aero.srf[:, 0, :, 2], np.float64)
    for i in range(len(ae_species)):
        for m in range(3):
            if aero_table.mode_present[i, m] and aero_table.modal_name(i, m) == nm:
                return np.asarray(res_def.aero.mass[:, 0, :, i, m], np.float64)
    if nm in gc_names: return np.asarray(res_def.conc[:, 0, :, gc_names.index(nm)], np.float64)
    if nm in nr_names: return np.asarray(res_def.nr_conc[:, 0, :, nr_names.index(nm)], np.float64)
    return None

max_cgrid_rel64 = 0.0
worst_cgrid_spc = ""
bad_cgrid = []
for si, nm in enumerate(cgrid_names):
    if nm == "RHOJ":
        continue
    v64 = f64_cg[:, :, si].T
    v32 = f32_cg[:, :, si].T
    vj = get_jax_out(nm)
    scale = max(np.max(np.abs(v64)), 1e-30)
    rel64 = np.max(np.abs(vj - v64)) / scale
    rel32 = np.max(np.abs(vj - v32)) / max(np.max(np.abs(v32)), 1e-30)
    if rel64 > max_cgrid_rel64:
        max_cgrid_rel64 = rel64
        worst_cgrid_spc = nm
    if rel64 > 1e-5:
        bad_cgrid.append((nm, rel32, rel64))
print(f"\nALL 227 CGRID species vs Fortran-F64: worst max|J-F64|/max|F64| = {max_cgrid_rel64:.3e} ({worst_cgrid_spc}), count > 1e-5: {len(bad_cgrid)}")
for nm, r32, r64 in bad_cgrid[:15]:
    print(f"  {nm:12s} rel_vs_F32={r32:.3e}  rel_vs_F64={r64:.3e}")

# Specifically check nonprecip_conv (ICLDTYPE=2) Aitken->Accumulation transfer!
dz = np.diff(np.concatenate([np.zeros((1, n_cols)), zf_arr], axis=0), axis=0)
m_np = np_frac > 0
if np.any(m_np):
    print(f"\n=== NON-PRECIPITATING CONVECTIVE CLOUDS (ICLDTYPE=2, n={m_np.sum()}) AITKEN->ACCUMULATION ===")
    for nm in ["NUMATKN", "NUMACC", "SRFATKN", "SRFACC", "ASO4I", "ASO4J", "SO2", "H2O2"]:
        si = cgrid_idx[nm]
        vin = cgrid_in[m_np, :, si].T
        vf32 = f32_cg[m_np, :, si].T
        vf64 = f64_cg[m_np, :, si].T
        vj = get_jax_out(nm)[:, m_np]
        dz_m = dz[:, m_np]
        d32 = ((vf32 - vin) * dz_m).sum()
        d64 = ((vf64 - vin) * dz_m).sum()
        dj = ((vj - vin) * dz_m).sum()
        print(f"  {nm:10s}: dF32={d32:13.5e}  dF64={d64:13.5e}  dJAX={dj:13.5e}  dJ/dF64={dj/d64 if abs(d64)>1e-30 else 1.0:10.7f}")

# 5. AQCHEM INTERNAL AUDIT: pH, SO2 uptake, S(IV) oxidation by path (H2O2, O3, Fe/Mn, MHP, PAA), BETASO4, FRACAIT!
# Record size per AQCHEM call:
# 11 + 15 + 96 + 9 (HPLUS, DS4(0:5), BETASO4, HPWDEP) + 32 + 15 + 96 + 15 + 96 = 385 float64s
rec_len = 11 + 15 + 96 + 9 + 32 + 15 + 96 + 15 + 96
raw_diag = np.fromfile(diag_bin, dtype="<f8")
assert raw_diag.size % rec_len == 0, f"Unexpected diag size {raw_diag.size}"
n_aq = raw_diag.size // rec_len
recs = raw_diag.reshape((n_aq, rec_len))
print(f"\n=== AQCHEM INTERNAL AUDIT ({n_aq} cloud-cell calls from 72 columns) ===")

# Unpack Fortran records (each row's 2D (32, 3) array is Fortran column-major -> (3, 32) C-order)
off = 0
f_scal = recs[:, off:off+11]; off += 11
f_gas_in = recs[:, off:off+15]; off += 15
f_aer_in = recs[:, off:off+96].reshape((n_aq, 3, 32)).transpose(0, 2, 1); off += 96
f_hplus = recs[:, off]; off += 1
f_ds4 = recs[:, off:off+6]; off += 6  # (total, H2O2, O3, FeMn, MHP, PAA) — negative mol/L
f_beta = recs[:, off]; off += 1
f_hpwd = recs[:, off]; off += 1
f_fracait = recs[:, off:off+32]; off += 32
f_gas_out = recs[:, off:off+15]; off += 15
f_aer_out = recs[:, off:off+96].reshape((n_aq, 3, 32)).transpose(0, 2, 1); off += 96
f_gwdep = recs[:, off:off+15]; off += 15
f_awdep = recs[:, off:off+96].reshape((n_aq, 3, 32)).transpose(0, 2, 1); off += 96

# Run JAX aqchem internals on exact same n_aq cloud-cell inputs!
j_ds4 = np.zeros((n_aq, 6), np.float64)
j_hplus = np.zeros(n_aq, np.float64)
j_beta = np.zeros(n_aq, np.float64)
j_hpwd = np.zeros(n_aq, np.float64)
j_fracait = np.zeros((n_aq, 32), np.float64)
j_gas_out = np.zeros((n_aq, 15), np.float64)
j_aer_out = np.zeros((n_aq, 32, 3), np.float64)
j_gwdep = np.zeros((n_aq, 15), np.float64)
j_awdep = np.zeros((n_aq, 32, 3), np.float64)

# Vectorized JAX run to extract carry (ds4 + final pH)!
def run_jax_aqchem_diag(scal_b, gas_b, aer_b):
    prep_b, carry0_b = jax.vmap(lambda s, g, a: _aqchem_prepare(
        aq_table, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], g, a, s[10]
    ))(scal_b, gas_b, aer_b)
    step_fn = jax.vmap(lambda p, c: _aqchem_i20c_step(aq_table.coarse_fac, p, c, smooth_ph=False))
    def body(_i, c_b):
        return jax.lax.cond(jnp.all(c_b[10]), lambda x: x, lambda x: step_fn(prep_b, x), c_b)
    c_fin = jax.lax.fori_loop(0, 256, body, carry0_b)
    res_b = jax.vmap(_aqchem_finalize)(prep_b, c_fin)
    # Also compute exact final HPLUS from final carry state via _solve_ph_and_ionic_strength!
    # In aqchem.F, HPLUS at loop exit is from the final equilibrium evaluation at TIMEW=TAUCLD (or last I20C iter)
    # Wait: let's check what HPLUS is in c_fin!
    def get_final_hplus(p, c):
        # Match final step evaluation of HPLUS
        wetdep, ds4 = c[2], c[3]
        act1, act2, gm2 = c[7], c[8], c[9]
        # Re-evaluate equilibrium with final wetdep & ds4
        # Better: extract directly via _aqchem_i20c_step? Wait: after TIMEW=TAUCLD, aqchem.F exits I20C loop
        # and HPLUS is the value from the LAST iteration BEFORE final TIMEW update!
        # Let's track last_hplus by running a tiny scan/loop or computing from wetdep[LACL]!
        return wetdep[LACL]
    return res_b, c_fin[3], c_fin[2]

res_aq, j_ds4_arr, j_wetdep_arr = run_jax_aqchem_diag(
    jnp.asarray(f_scal), jnp.asarray(f_gas_in), jnp.asarray(f_aer_in)
)
j_ds4 = np.asarray(j_ds4_arr, np.float64)
j_beta = np.asarray(res_aq.betaso4, np.float64)
j_hpwd = np.asarray(res_aq.hpwdep, np.float64)
j_fracait = np.asarray(res_aq.fracait, np.float64)
j_gas_out = np.asarray(res_aq.gas, np.float64)
j_aer_out = np.asarray(res_aq.aerosol, np.float64)
j_gwdep = np.asarray(res_aq.gaswdep, np.float64)
j_awdep = np.asarray(res_aq.aerwdep, np.float64)

# Recover exact per-cell JAX final pH by recording hplus at last active step via _solve_ph_and_ionic_strength
# Even simpler: check mean cloud pH via wetdep[LACL] / sum(wetfac) for precipitating cells, AND compute exact final HPLUS!
# Let's compute exact final HPLUS using _aqchem_i20c_step's exact pH solver at final (wetdep, ds4)
# Wait: in aqchem.F, HPLUS at RETURN is from the start of the LAST substep (before wetdep/ds4 update of that substep).
# Let's compute both: (a) pH from wetdep[LACL] (precip-weighted H+ conc), and (b) exact final-substep pH!
# Wait: in precip cells, WETFAC_tot = PRCRATE * TAUCLD / 3600? Let's check aqchem.F:
# WETFAC = (PRCRATE * DTW(0) / 3600) * ... actually WTBAR * ... no, WETFAC = PRCRATE / 3600 * DTW(0) = mm!
# Wait: GASWDEP/HPWDEP units are [mm mol L^-1], and precip over TAUCLD is PRCRATE [mm/hr] * TAUCLD / 3600 [hr] = mm!
# Let's verify precip-weighted mean [H+] = HPWDEP / (PRCRATE * TAUCLD / 3600)!
pr_mask = f_scal[:, 3] > 0.0
precip_mm = f_scal[:, 3] * f_scal[:, 2] / 3600.0
f_ph_wdep = -np.log10(np.maximum(f_hpwd[pr_mask] / precip_mm[pr_mask], 1e-30))
j_ph_wdep = -np.log10(np.maximum(j_hpwd[pr_mask] / precip_mm[pr_mask], 1e-30))
print(f"Cloud precip-weighted pH (n_precip={pr_mask.sum()}): Fortran mean={f_ph_wdep.mean():.5f} (range {f_ph_wdep.min():.3f}..{f_ph_wdep.max():.3f}), "
      f"JAX mean={j_ph_wdep.mean():.5f}, max|pH_J - pH_F| = {np.max(np.abs(j_ph_wdep - f_ph_wdep)):.3e}")

# Also compute exact final-substep pH for ALL n_aq cells (including non-precip!) using a 1-line helper calling _solve_ph_and_ionic_strength
# Wait: we can compare Fortran final HPLUS directly against JAX's HPLUS computed at the last substep!
# Let's check exact DS4 by path first (convert mol/L to mol/mol_air using XL = WCAVG * 0.0289628 / ... wait: DS4 is in mol/L_cloudwater;
# total mol S/m^2 oxidized = -DS4 * XL / PRES_ATM * AIRM = -DS4 * (WCAVG*1e-3) * (RGAS*T/P) ... let's use exact XL = WCAVG * 1e-3 * 0.082057 * T / (P/101325)):
# Actually in aqchem.F: XL = WCAVG * 1e-3 * (RGASUNIV/101.325) * TEMP (Wait: L_water / m^3_air * m^3_air/mol_air * atm)
# Better: exact mol S / m^2 = (-DS4) * (WCAVG * 1.0e-3) * (AIRM * 8.3144626 * TEMP / PRES_PA) -> wait: WCAVG [kg/m3] * 1000 [g/kg] / 1000 [g/L] = WCAVG [L/m3]!
# And cell thickness cthk1 = AIRM * RGAS * TEMP / PRES_PA [m]! So (-DS4 [mol/L]) * WCAVG [L/m3] * cthk1 [m] = mol S / m^2!
cthk_aq = f_scal[:, 6] * 8.31446261815324 * f_scal[:, 0] / f_scal[:, 1]  # [m]
lwc_l_m2 = f_scal[:, 4] * cthk_aq  # [L_water m^-2] (since 1 kg water = 1 L water!)

path_names = ["Total S(IV)->S(VI)", "Path 1: H2O2", "Path 2: O3", "Path 3: Fe/Mn cat.", "Path 4: MHP", "Path 5: PAA"]
print("\n=== S(IV) OXIDATION BY PATH (summed across all active AQCHEM cloud cells, [mol S m^-2]) ===")
print(f"{'Path':20s} {'Fortran':>13s} {'JAX':>13s} {'JAX/F':>11s} {'Share%':>8s} {'max|J-F|/max|F|':>16s}")
tot_f_ox = (-f_ds4[:, 0] * lwc_l_m2).sum()
for p_i, p_nm in enumerate(path_names):
    fv = -f_ds4[:, p_i] * lwc_l_m2
    jv = -j_ds4[:, p_i] * lwc_l_m2
    fs, js = fv.sum(), jv.sum()
    ratio = js / fs if abs(fs) > 1e-30 else 1.0
    share = 100.0 * fs / tot_f_ox if tot_f_ox > 0 else 0.0
    mrel = np.max(np.abs(jv - fv)) / max(np.max(np.abs(fv)), 1e-30)
    print(f"{p_nm:20s} {fs:13.6e} {js:13.6e} {ratio:11.8f} {share:7.2f}% {mrel:16.4e}")

# SO2 uptake, SO2 wetdep, BETASO4, FRACAIT, Aitken->Accumulation transfer in AQCHEM
airm_aq = f_scal[:, 6]
f_so2_up = ((f_gas_in[:, LSO2] - f_gas_out[:, LSO2]) * airm_aq).sum()
j_so2_up = ((f_gas_in[:, LSO2] - j_gas_out[:, LSO2]) * airm_aq).sum()
f_so2_wd = f_gwdep[:, LSO2].sum()
j_so2_wd = j_gwdep[:, LSO2].sum()
print("\n=== AQCHEM SO2 UPTAKE, BETASO4, FRACAIT & AITKEN->ACCUMULATION ===")
print(f"  SO2 uptake [mol/m2]   : F={f_so2_up:13.6e}  J={j_so2_up:13.6e}  J/F={j_so2_up/f_so2_up:11.8f}")
print(f"  SO2 gaswdep [mol/m2]  : F={f_so2_wd:13.6e}  J={j_so2_wd:13.6e}  J/F={j_so2_wd/f_so2_wd:11.8f}")
print(f"  BETASO4 [s^-1]        : max|J-F|={np.max(np.abs(j_beta - f_beta)):.3e}, max|J-F|/max|F|={np.max(np.abs(j_beta - f_beta))/max(np.max(np.abs(f_beta)),1e-30):.3e}")
print(f"  FRACAIT(LSO4)         : mean F={f_fracait[:, LSO4].mean():.6f}, J={j_fracait[:, LSO4].mean():.6f}, max|J-F|={np.max(np.abs(j_fracait[:, LSO4] - f_fracait[:, LSO4])):.3e}")
print(f"  FRACAIT(LNUM)         : mean F={f_fracait[:, LNUM].mean():.6f}, J={j_fracait[:, LNUM].mean():.6f}, max|J-F|={np.max(np.abs(j_fracait[:, LNUM] - f_fracait[:, LNUM])):.3e}")
for nm, idx_a, mode in [("NUM_AIT", LNUM, IAIT), ("NUM_ACC", LNUM, IACC),
                        ("SO4_AIT", LSO4, IAIT), ("SO4_ACC", LSO4, IACC),
                        ("NH4_AIT", LNH4, IAIT), ("NH4_ACC", LNH4, IACC),
                        ("NO3_AIT", LNO3, IAIT), ("NO3_ACC", LNO3, IACC)]:
    df = ((f_aer_out[:, idx_a, mode] - f_aer_in[:, idx_a, mode]) * airm_aq).sum()
    dj = ((j_aer_out[:, idx_a, mode] - f_aer_in[:, idx_a, mode]) * airm_aq).sum()
    mrel = np.max(np.abs(j_aer_out[:, idx_a, mode] - f_aer_out[:, idx_a, mode])) / max(np.max(np.abs(f_aer_out[:, idx_a, mode])), 1e-30)
    print(f"  {nm:10s} delta      : F={df:13.6e}  J={dj:13.6e}  J/F={dj/df if abs(df)>1e-30 else 1.0:11.8f}  maxRel={mrel:.3e}")
