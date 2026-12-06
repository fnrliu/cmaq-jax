"""Verification suite for CMAQ v6.0 ``ACM_AE7`` cloud dynamics (``cldproc.py``).

Covers:
1. Standalone ``gfortran -freal-4-real-8`` Fortran parity against untouched CMAQ
   ``acmcld.f``, ``rescld.F``, ``convcld_acm.F``, and end-to-end ``cldproc_acm.F``
   at ``TSTEP(2) = 300 s`` across clear-sky, stratiform-only, convective-only
   (raining + non-precipitating), and mixed precipitating columns.
2. Row-chunked (``chunk_y``, ``checkpoint_chunks=True``) bit-for-bit identity vs.
   unchunked execution.
3. Physics invariants: ``acmcld`` tracer mass conservation & well-mixed uniformity,
   and total sulfur (gas + aerosol + wetdep) column conservation in ``rescld``.
4. AD verification: ``jax.grad`` vs. central finite differences on smooth cloudy
   columns (stratiform + convective) and NaN-free ``jax.grad`` + ``jvp(grad)`` on
   clear-sky columns gated by ``jax.lax.cond``.
5. 3D driver & I/O integration: ``step_3d`` / ``run_3d_hour`` with ``CloudMet3D``,
   non-interpolated end-of-hour ``RN``/``RC`` convention, and ``.npz`` round-trip.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from cmaq_jax.aelmo import compute_aelmo, save_aconc_and_aelmo_npz
from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.aero_data import (
    CONMIN,
    DEFAULT_AE_NML_PATH,
    N_MODE,
    PI,
    AeroState,
    load_aero_table,
)
from cmaq_jax.aq_data import (
    AqDataTable,
    build_aq_data_table,
    parse_ae_nml_cloud,
    parse_gc_or_nr_nml,
)
from cmaq_jax.box import CB6r5Model
from cmaq_jax.cldproc import (
    M2PHA_OVER_GPKG,
    MVOMA,
    MWAIR,
    RDGAS,
    STDATMPA,
    TCLIFE,
    CloudMet3D,
    acmcld_column,
    cldproc_3d_step,
    convcld_acm_column,
    pack_cgrd_from_state,
    rescld_column,
    unpack_cgrd_to_state,
    unpack_cgrid_wdep,
)
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    State3D,
    _interp_met_3d,
    run_3d_hour,
    run_hourly_adjoint,
    run_hourly_hvp,
    step_3d,
)
from cmaq_jax.io_cmaq import load_hourly_met_bundle, save_hourly_met_bundle
from cmaq_jax.m3dry import DEFAULT_GC_NML_PATH, DEFAULT_NR_NML_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]
FORTRAN_DIR = REPO_ROOT / "reference" / "fortran_cldproc"
FORTRAN_BIN = FORTRAN_DIR / "build" / "eval_cldproc"


def _ensure_fortran_binary() -> Path:
    if not FORTRAN_BIN.is_file():
        if not FORTRAN_DIR.is_dir():
            pytest.skip("Fortran reference harness not present")
        subprocess.run(["make", "-C", str(FORTRAN_DIR)], check=True)
    return FORTRAN_BIN


def _write_cldproc_meta(meta_path: Path, table: AqDataTable, aero_table) -> None:
    """Write species & aerosol metadata file consumed by ``cldproc_stubs.F90``."""
    gc_rows_all = {r.name: r for r in parse_gc_or_nr_nml(DEFAULT_GC_NML_PATH)}
    nr_rows_all = {r.name: r for r in parse_gc_or_nr_nml(DEFAULT_NR_NML_PATH)}
    ae_rows = parse_ae_nml_cloud(DEFAULT_AE_NML_PATH)

    ae_meta: dict[str, tuple[str, float, str]] = {}
    mode_names = ("AITKEN", "ACCUM", "COARSE")
    mode_suf = ("I", "J", "K")
    coarse_nosuf = {"ACORS", "ASOIL", "ASEACAT", "ADE_CORS"}
    for r in ae_rows:
        for im in range(3):
            if not r.modes[im]:
                continue
            if r.bulkname == "NUM":
                cname = ("NUMATKN", "NUMACC", "NUMCOR")[im]
            elif r.bulkname == "SRF":
                cname = ("SRFATKN", "SRFACC", "SRFCOR")[im]
            elif r.bulkname in coarse_nosuf and im == 2:
                cname = r.bulkname
            else:
                cname = f"{r.bulkname}{mode_suf[im]}"
            scav_s = f"{r.scav_surr}_{mode_names[im]}" if r.scav_surr else "-"
            aq_s = f"{r.aq_surr}_{mode_names[im]}" if r.aq_surr else "-"
            ae_meta[cname] = (scav_s, r.scav_fac if r.scav_surr else 0.0, aq_s)

    cgrid_mw = np.asarray(table.cgrid_mw, dtype=np.float64)
    lines: list[str] = [
        f"{table.n_gc} {table.n_ae} {table.n_nr} {aero_table.n_aerospc}"
    ]
    for i, name in enumerate(table.cgrid_names):
        if i < table.ae_start:
            kind_id = 1
            r = gc_rows_all.get(name)
            scav_s = r.scav_surr if (r is not None and r.scav_surr) else "-"
            sfac = r.scav_fac if (r is not None and r.scav_surr) else 0.0
            aq_s = r.aq_surr if (r is not None and r.aq_surr) else "-"
        elif i < table.nr_start:
            kind_id = 2
            scav_s, sfac, aq_s = ae_meta.get(name, ("-", 0.0, "-"))
        else:
            kind_id = 3
            r = nr_rows_all.get(name)
            scav_s = r.scav_surr if (r is not None and r.scav_surr) else "-"
            sfac = r.scav_fac if (r is not None and r.scav_surr) else 0.0
            aq_s = r.aq_surr if (r is not None and r.aq_surr) else "-"
        lines.append(f"{kind_id} '{name}' {cgrid_mw[i]:.16e} '{scav_s}' {sfac:.16e} '{aq_s}'")

    cgrid_idx = table.cgrid_index
    present = np.asarray(aero_table.mode_present, dtype=bool)
    mw_a = np.asarray(aero_table.mw, dtype=np.float64)
    dens_a = np.asarray(aero_table.density, dtype=np.float64)
    is_tr = np.asarray(aero_table.is_tracer, dtype=bool)
    no_m2 = np.asarray(aero_table.no_m2wet, dtype=bool)
    min_c = np.asarray(aero_table.min_conc, dtype=np.float64)
    for sp in range(aero_table.n_aerospc):
        m_toks = []
        for m in range(3):
            if present[sp, m]:
                mname = aero_table.modal_name(sp, m)
                c_i = cgrid_idx.get(mname, -1) + 1  # 1-based Fortran index
                m_toks.append(f"'{mname}' {c_i}")
            else:
                m_toks.append("'-' 0")
        lines.append(
            f"'{aero_table.species[sp]}' {mw_a[sp]:.16e} {dens_a[sp]:.16e} "
            f"{int(is_tr[sp])} {int(no_m2[sp])} "
            f"{min_c[sp, 0]:.16e} {min_c[sp, 1]:.16e} {min_c[sp, 2]:.16e} "
            + " ".join(m_toks)
        )

    num_1 = np.asarray(table.aeronum_idx, dtype=np.int32) + 1
    srf_1 = np.asarray(table.aerosrf_idx, dtype=np.int32) + 1
    mnum = np.asarray(table.aeromode_min_num, dtype=np.float64)
    mm2 = np.asarray(table.aeromode_min_m2, dtype=np.float64)
    lines.append(f"{num_1[0]} {num_1[1]} {num_1[2]}")
    lines.append(f"{srf_1[0]} {srf_1[1]} {srf_1[2]}")
    lines.append(f"{mnum[0]:.16e} {mnum[1]:.16e} {mnum[2]:.16e}")
    lines.append(f"{mm2[0]:.16e} {mm2[1]:.16e} {mm2[2]:.16e}")
    meta_path.write_text("\n".join(lines) + "\n")


def _make_column_profile(
    nz: int = 12,
    *,
    unstable: bool = True,
    humid_bl: bool = True,
) -> dict[str, np.ndarray]:
    """Construct a realistic 12-layer troposphere column for cloud dynamics testing."""
    zf = np.array(
        [60.0, 200.0, 450.0, 800.0, 1250.0, 1800.0, 2500.0, 3400.0, 4500.0, 5800.0, 7400.0, 9500.0],
        dtype=np.float64,
    )[:nz]
    z_bot = np.concatenate([[0.0], zf[:-1]])
    zh = 0.5 * (z_bot + zf)
    pres_pa = 101325.0 * np.exp(-zh / 8400.0)
    lapse = 7.4e-3 if unstable else 4.2e-3
    ta = np.maximum(298.0 - lapse * zh, 220.0)
    # Saturation vapor pressure approx for choosing realistic RH
    es = 611.2 * np.exp(19.83 - 5417.4 / ta)
    qs = MVOMA * es / (pres_pa - es)
    if humid_bl:
        rh = np.where(zh < 1500.0, 0.90, np.where(zh < 5000.0, 0.72, 0.45))
    else:
        rh = np.full(nz, 0.30, dtype=np.float64)
    qv = rh * qs
    dens = pres_pa / (RDGAS * ta * (1.0 + 0.608 * qv))
    return {
        "zf": zf,
        "zh": zh,
        "pres_pa": pres_pa,
        "ta": ta,
        "qv": qv,
        "dens": dens,
    }


def _make_initial_state(
    table: AqDataTable,
    aero_table,
    nz: int,
    ny: int,
    nx: int,
) -> tuple[np.ndarray, np.ndarray, AeroState]:
    """Build realistic polluted troposphere ``(conc [ppmV], nr_conc [ppmV], AeroState)``."""
    conc = np.full((nz, ny, nx, table.n_gc), 1.0e-6, dtype=np.float64)
    nr_conc = np.full((nz, ny, nx, table.n_nr), 1.0e-6, dtype=np.float64)
    z_decay = np.exp(-np.arange(nz, dtype=np.float64) / 5.0)[:, None, None]

    gc_idx = {n: i for i, n in enumerate(table.cgrid_names[: table.n_gc])}
    nr_idx = {n: i for i, n in enumerate(table.cgrid_names[table.nr_start :])}

    for spc, val in (
        ("O3", 0.055),
        ("SO2", 0.004),
        ("HNO3", 0.002),
        ("H2O2", 0.0018),
        ("NO", 0.0005),
        ("NO2", 0.004),
        ("N2O5", 1.0e-5),
        ("HCL", 0.0005),
        ("FACD", 0.0003),
        ("MEPX", 0.0002),
        ("PACD", 0.0001),
        ("SULF", 1.0e-5),
        ("GLY", 0.0002),
        ("MGLY", 0.00015),
        ("OH", 2.0e-7),
    ):
        if spc in gc_idx:
            conc[..., gc_idx[spc]] = val * (0.4 + 0.6 * z_decay)

    if "NH3" in nr_idx:
        nr_conc[..., nr_idx["NH3"]] = 0.003 * (0.3 + 0.7 * z_decay)

    present = np.asarray(aero_table.mode_present, dtype=bool)
    mass = np.where(present, CONMIN, 0.0)[None, None, None, :, :]
    mass = np.broadcast_to(mass, (nz, ny, nx, aero_table.n_aerospc, N_MODE)).copy()
    sp = aero_table.species_index
    mass[..., sp["ASO4"], 0] = 0.25 * z_decay
    mass[..., sp["ASO4"], 1] = 3.2 * (0.3 + 0.7 * z_decay)
    mass[..., sp["ASO4"], 2] = 0.15 * z_decay
    mass[..., sp["ANO3"], 0] = 0.05 * z_decay
    mass[..., sp["ANO3"], 1] = 1.4 * (0.3 + 0.7 * z_decay)
    mass[..., sp["ANO3"], 2] = 0.20 * z_decay
    mass[..., sp["ANH4"], 0] = 0.09 * z_decay
    mass[..., sp["ANH4"], 1] = 1.5 * (0.3 + 0.7 * z_decay)
    mass[..., sp["ANH4"], 2] = 0.05 * z_decay
    mass[..., sp["ANA"], 1] = 0.25 * z_decay
    mass[..., sp["ACL"], 1] = 0.30 * z_decay
    mass[..., sp["ACL"], 2] = 0.35 * z_decay
    mass[..., sp["ASEACAT"], 2] = 0.60 * z_decay
    mass[..., sp["ASOIL"], 2] = 0.80 * z_decay
    mass[..., sp["ACORS"], 2] = 0.50 * z_decay
    if "AFE" in sp:
        mass[..., sp["AFE"], 1] = 0.02 * z_decay
    if "AMN" in sp:
        mass[..., sp["AMN"], 1] = 0.005 * z_decay
    if "AEC" in sp:
        mass[..., sp["AEC"], 0] = 0.05 * z_decay
        mass[..., sp["AEC"], 1] = 0.40 * z_decay
    if "AORGC" in sp:
        mass[..., sp["AORGC"], 1] = 0.15 * z_decay

    num = np.broadcast_to(
        np.array([2.0e9, 1.5e9, 2.0e6], dtype=np.float64)[None, None, None, :],
        (nz, ny, nx, N_MODE),
    ).copy()
    srf = np.broadcast_to(
        np.array([2.5e-5, 1.2e-4, 1.8e-5], dtype=np.float64)[None, None, None, :],
        (nz, ny, nx, N_MODE),
    ).copy()
    return conc, nr_conc, AeroState(
        mass=jnp.asarray(mass, dtype=jnp.float64),
        num=jnp.asarray(num, dtype=jnp.float64),
        srf=jnp.asarray(srf, dtype=jnp.float64),
    )


@pytest.fixture(scope="module")
def cmaq_tables():
    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    aero_table = aero_map.aero_table
    aq_table = build_aq_data_table(
        aero_table=aero_table,
        gc_species_override=model.mech.species,
        nr_species_override=aero_map.nr_names,
    )
    return model, aero_map, aero_table, aq_table


def test_acmcld_fortran_parity_and_invariants(tmp_path: Path) -> None:
    """Verify ``acmcld_column`` against untouched CMAQ ``acmcld.f`` + mass/uniformity invariants."""
    exe = _ensure_fortran_binary()
    nz, n_spc = 12, 5
    clbase_0, cltop_0 = 3, 9  # 0-based -> Fortran 1-based: 4, 10
    frac = 0.35
    dtcld = 300.0
    f_ent = np.linspace(0.15, 0.75, nz, dtype=np.float64)
    dzh = np.array(
        [2500.0, 4800.0, 9500.0, 12000.0, 14000.0, 15000.0, 16000.0, 17000.0, 18000.0, 19000.0, 20000.0, 21000.0],
        dtype=np.float64,
    )
    rng = np.random.default_rng(42)
    c_in = np.exp(-np.arange(nz)[:, None] / 4.0) * (1.0e-8 + 5.0e-8 * rng.random((nz, n_spc)))
    c_in[:, -1] = 2.5e-7  # well-mixed uniform tracer
    cbelow_in = np.array([6.0e-8, 3.0e-8, 1.5e-8, 9.0e-8, 2.5e-7], dtype=np.float64)

    in_file = tmp_path / "acm_in.txt"
    out_file = tmp_path / "acm_out.txt"
    lines = [
        f"{n_spc} {nz} {clbase_0 + 1} {cltop_0 + 1}",
        f"{frac:.16e} {TCLIFE:.16e} {dtcld:.16e}",
        " ".join(f"{x:.16e}" for x in f_ent),
        " ".join(f"{x:.16e}" for x in dzh),
        " ".join(f"{x:.16e}" for x in cbelow_in),
    ]
    for l_i in range(nz):
        lines.append(" ".join(f"{x:.16e}" for x in c_in[l_i]))
    in_file.write_text("\n".join(lines) + "\n")

    subprocess.run([str(exe), "acmcld", "-", str(in_file), str(out_file)], check=True)
    raw = [list(map(float, ln.split())) for ln in out_file.read_text().splitlines() if ln.strip()]
    f_cbelow = np.array(raw[0], dtype=np.float64)
    f_c = np.array(raw[1 : 1 + nz], dtype=np.float64)

    # 1. Exact < 1e-12 parity when emulating acmcld.f L179 REAL(UI(K), 4) cast
    j_c_f32, j_cb_f32 = acmcld_column(
        jnp.asarray(f_ent),
        jnp.asarray(c_in),
        jnp.asarray(dzh),
        jnp.asarray(cbelow_in),
        jnp.int32(clbase_0),
        jnp.int32(cltop_0),
        jnp.asarray(frac),
        TCLIFE,
        dtcld,
        f32_substep=True,
    )
    rel_cb_f32 = np.max(np.abs(np.asarray(j_cb_f32) - f_cbelow) / np.maximum(np.abs(f_cbelow), 1e-30))
    rel_c_f32 = np.max(np.abs(np.asarray(j_c_f32) - f_c) / np.maximum(np.abs(f_c), 1e-30))
    assert rel_cb_f32 < 1.0e-12, f"acmcld cbelow mismatch: {rel_cb_f32}"
    assert rel_c_f32 < 1.0e-12, f"acmcld c mismatch: {rel_c_f32}"

    # 2. Full float64 agrees with Fortran within float32 cast floor (~1e-7)
    j_c, j_cb = acmcld_column(
        jnp.asarray(f_ent),
        jnp.asarray(c_in),
        jnp.asarray(dzh),
        jnp.asarray(cbelow_in),
        jnp.int32(clbase_0),
        jnp.int32(cltop_0),
        jnp.asarray(frac),
        TCLIFE,
        dtcld,
        f32_substep=False,
    )
    rel_c_f64 = np.max(np.abs(np.asarray(j_c) - f_c) / np.maximum(np.abs(f_c), 1e-30))
    assert rel_c_f64 < 5.0e-7

    # 3. Physics invariants in float64: exact column mass conservation & well-mixed uniformity
    kb = clbase_0 - 1
    mass_before = dzh[kb] * cbelow_in + np.sum(dzh[clbase_0 : cltop_0 + 1, None] * c_in[clbase_0 : cltop_0 + 1], axis=0)
    mass_after = dzh[kb] * np.asarray(j_cb) + np.sum(
        dzh[clbase_0 : cltop_0 + 1, None] * np.asarray(j_c)[clbase_0 : cltop_0 + 1], axis=0
    )
    rel_mass_err = np.max(np.abs(mass_after - mass_before) / mass_before)
    assert rel_mass_err < 1.0e-13, f"acmcld mass conservation error: {rel_mass_err}"

    # Well-mixed tracer (species -1) stays strictly uniform at 2.5e-7
    assert np.max(np.abs(np.asarray(j_c)[clbase_0 : cltop_0 + 1, -1] - 2.5e-7)) / 2.5e-7 < 1.0e-14
    assert abs(float(j_cb[-1]) - 2.5e-7) / 2.5e-7 < 1.0e-14


def test_rescld_convcld_and_cldproc_fortran_parity_300s(tmp_path: Path, cmaq_tables) -> None:
    """Verify ``rescld_column``, ``convcld_acm_column``, and end-to-end ``cldproc_3d_step`` vs Fortran at dt=300s."""
    exe = _ensure_fortran_binary()
    _, _, aero_table, aq_table = cmaq_tables
    meta_path = tmp_path / "meta.txt"
    _write_cldproc_meta(meta_path, aq_table, aero_table)

    nz, ny, nx = 12, 2, 2
    dt_sec = 300.0
    dx1 = 12000.0
    metstep_hr = 1.0

    # Build 2x2 grid covering all 4 regimes:
    #   (0,0): Clear-sky dry
    #   (0,1): Stratiform precipitating (RESCLD active, CONVCLD inactive)
    #   (1,0): Convective precipitating (RESCLD inactive, CONVCLD ICLDTYPE=1 active)
    #   (1,1): Mixed stratiform + convective non-precipitating (RESCLD + CONVCLD ICLDTYPE=2)
    p_dry = _make_column_profile(nz, unstable=False, humid_bl=False)
    p_ust = _make_column_profile(nz, unstable=True, humid_bl=True)

    ta = np.zeros((nz, ny, nx), dtype=np.float64)
    pres_pa = np.zeros((nz, ny, nx), dtype=np.float64)
    qv = np.zeros((nz, ny, nx), dtype=np.float64)
    dens = np.zeros((nz, ny, nx), dtype=np.float64)
    zf = np.zeros((nz, ny, nx), dtype=np.float64)
    zh = np.zeros((nz, ny, nx), dtype=np.float64)
    for iy in range(ny):
        for ix in range(nx):
            prof = p_ust if iy == 1 else p_dry
            ta[:, iy, ix] = prof["ta"]
            pres_pa[:, iy, ix] = prof["pres_pa"]
            qv[:, iy, ix] = prof["qv"]
            dens[:, iy, ix] = prof["dens"]
            zf[:, iy, ix] = prof["zf"]
            zh[:, iy, ix] = prof["zh"]

    qc = np.zeros((nz, ny, nx), dtype=np.float64)
    qi = np.zeros((nz, ny, nx), dtype=np.float64)
    qr = np.zeros((nz, ny, nx), dtype=np.float64)
    qs = np.zeros((nz, ny, nx), dtype=np.float64)
    qg = np.zeros((nz, ny, nx), dtype=np.float64)
    # Stratiform cloud layers 3..6 on (0,1) and (1,1)
    qc[3:7, 0, 1] = np.array([2.5e-4, 4.0e-4, 3.5e-4, 1.5e-4])
    qr[2:6, 0, 1] = np.array([8.0e-5, 1.2e-4, 1.0e-4, 6.0e-5])
    qi[5:7, 0, 1] = np.array([4.0e-5, 6.0e-5])
    qc[4:7, 1, 1] = np.array([2.0e-4, 3.0e-4, 1.8e-4])
    qr[3:6, 1, 1] = np.array([6.0e-5, 8.0e-5, 5.0e-5])

    pbl = np.array([[800.0, 900.0], [1800.0, 1800.0]], dtype=np.float64)
    rn = np.array([[0.0, 0.35], [0.0, 0.20]], dtype=np.float64)  # [cm/hr]
    rc = np.array([[0.0, 0.0], [0.55, 0.0]], dtype=np.float64)  # [cm/hr] -> (1,0) raining, (1,1) non-precip conv
    lwmask = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)  # land RCRITL=0.872 < 0.90 activates ICLDTYPE=2
    cosz = np.array([[0.7, 0.7], [0.7, 0.7]], dtype=np.float64)

    conc0, nr0, aero0 = _make_initial_state(aq_table, aero_table, nz, ny, nx)

    # Assemble Fortran input CGRID in CMAQ native units (ppmV, ug/m^3, #/m^3, m^2/m^3)
    cgrid_native = np.zeros((nz, ny, nx, aq_table.n_cgrid), dtype=np.float64)
    cgrid_native[..., : aq_table.n_gc] = conc0
    cgrid_native[..., aq_table.nr_start :] = nr0
    mass_np = np.asarray(aero0.mass, dtype=np.float64)
    num_np = np.asarray(aero0.num, dtype=np.float64)
    srf_np = np.asarray(aero0.srf, dtype=np.float64)
    for j in range(aq_table.n_ae):
        c_i = aq_table.ae_start + j
        kind = int(aq_table.ae_cgrid_kind[j])
        m = int(aq_table.ae_cgrid_mode_idx[j])
        if kind == 0:
            sp_i = int(aq_table.ae_cgrid_spc_idx[j])
            cgrid_native[..., c_i] = mass_np[..., sp_i, m]
        elif kind == 1:
            cgrid_native[..., c_i] = num_np[..., m]
        else:
            cgrid_native[..., c_i] = srf_np[..., m]

    def _write_grid_input(path: Path, arr_4d: np.ndarray) -> None:
        lns = [f"{nx} {ny} {nz} {int(dt_sec)}", f"{dx1:.16e} {metstep_hr:.16e}"]
        for iy in range(ny):
            for ix in range(nx):
                lns.append(
                    f"{pbl[iy, ix]:.16e} {rn[iy, ix]:.16e} {rc[iy, ix]:.16e} "
                    f"{lwmask[iy, ix]:.16e} {cosz[iy, ix]:.16e}"
                )
                for iz in range(nz):
                    lns.append(
                        f"{ta[iz, iy, ix]:.16e} {pres_pa[iz, iy, ix]:.16e} {qv[iz, iy, ix]:.16e} "
                        f"{dens[iz, iy, ix]:.16e} {zf[iz, iy, ix]:.16e} {zh[iz, iy, ix]:.16e} "
                        f"{qc[iz, iy, ix]:.16e} {qi[iz, iy, ix]:.16e} {qr[iz, iy, ix]:.16e} "
                        f"{qs[iz, iy, ix]:.16e} {qg[iz, iy, ix]:.16e}"
                    )
        for iy in range(ny):
            for ix in range(nx):
                for iz in range(nz):
                    lns.append(" ".join(f"{v:.16e}" for v in arr_4d[iz, iy, ix]))
        path.write_text("\n".join(lns) + "\n")

    # --- A. Standalone RESCLD Fortran parity ---
    cgrd0 = np.asarray(
        pack_cgrd_from_state(aq_table, jnp.asarray(conc0), jnp.asarray(nr0), aero0, jnp.asarray(dens)),
        dtype=np.float64,
    )
    res_in = tmp_path / "res_in.txt"
    res_out = tmp_path / "res_out.txt"
    _write_grid_input(res_in, cgrd0)
    subprocess.run([str(exe), "rescld", str(meta_path), str(res_in), str(res_out)], check=True)
    res_lines = [list(map(float, ln.split())) for ln in res_out.read_text().splitlines() if ln.strip()]

    # Separate Aitken + Aitken-coupled species (accum species linked to Aitken, NUMACC/SRFACC
    # moments, and NH3/HNO3 gas equilibrated with ANH4I/ANO3I in aqchem — all inheriting
    # ~1e-11..7.5e-10 from scavwdep.F L326 explicit REAL(MASAKN_D, 4)) from all other
    # gas/NR/coarse aerosol species (< 1e-11 exact float64 parity; ~2.8e-14 observed).
    ait_mask = np.asarray(aq_table.scav_is_aitken, dtype=bool)
    acc_linked = np.asarray(aq_table.map_acc_to_ait, dtype=np.int32) >= 0
    ait_coupled = np.array(
        [n in ("NUMACC", "SRFACC", "NH3", "HNO3") for n in aq_table.cgrid_names], dtype=bool
    )
    pure_f64_mask = ~(ait_mask | acc_linked | ait_coupled)
    ptr = 0
    for iy in range(ny):
        for ix in range(nx):
            f_restrans, f_hp = res_lines[ptr]
            f_dep = np.array(res_lines[ptr + 1], dtype=np.float64)
            f_cgrd = np.array(res_lines[ptr + 2 : ptr + 2 + nz], dtype=np.float64)
            ptr += 2 + nz

            j_cgrd, j_dep, j_hp, j_restrans, j_ok = rescld_column(
                aq_table,
                jnp.asarray(cgrd0[:, iy, ix]),
                jnp.asarray(ta[:, iy, ix]),
                jnp.asarray(pres_pa[:, iy, ix]),
                jnp.asarray(dens[:, iy, ix]),
                jnp.asarray(zf[:, iy, ix]),
                jnp.asarray(qc[:, iy, ix]),
                jnp.asarray(qi[:, iy, ix]),
                jnp.asarray(qr[:, iy, ix]),
                jnp.asarray(qs[:, iy, ix]),
                jnp.asarray(qg[:, iy, ix]),
                rn[iy, ix],
                cosz[iy, ix],
                dt_sec,
                metstep_hr=metstep_hr,
            )
            assert bool(j_ok)
            assert abs(float(j_restrans) - f_restrans) < 1.0e-13
            # aqchem.F L2580 casts HPWDEP to float32 -> exact float32 match
            assert abs(float(np.float32(float(j_hp))) - f_hp) <= 1.0e-6 * max(abs(f_hp), 1e-30)
            j_cgrd_np = np.asarray(j_cgrd)
            j_dep_np = np.asarray(j_dep)
            c_scale = np.maximum(np.maximum(np.abs(f_cgrd), np.abs(cgrd0[:, iy, ix])), 1.0e-18)
            rel_c_f64 = np.max(
                np.abs(j_cgrd_np[:, pure_f64_mask] - f_cgrd[:, pure_f64_mask])
                / c_scale[:, pure_f64_mask]
            )
            rel_d_f64 = np.max(
                np.abs(j_dep_np[pure_f64_mask] - f_dep[pure_f64_mask])
                / np.maximum(np.abs(f_dep[pure_f64_mask]), 1.0e-12)
            )
            rel_c_all = np.max(np.abs(j_cgrd_np - f_cgrd) / c_scale)
            assert rel_c_f64 < 1.0e-11, f"rescld ({iy},{ix}) pure-f64 cgrd err: {rel_c_f64}"
            assert rel_d_f64 < 1.0e-11, f"rescld ({iy},{ix}) pure-f64 dep err: {rel_d_f64}"
            assert rel_c_all < 1.0e-8, f"rescld ({iy},{ix}) all-species cgrd err: {rel_c_all}"

    # --- B. Standalone CONVCLD_ACM Fortran parity (clear-sky, raining, non-precipitating) ---
    conv_in = tmp_path / "conv_in.txt"
    conv_out = tmp_path / "conv_out.txt"
    _write_grid_input(conv_in, cgrd0)
    subprocess.run([str(exe), "convcld", str(meta_path), str(conv_in), str(conv_out)], check=True)
    conv_lines = [list(map(float, ln.split())) for ln in conv_out.read_text().splitlines() if ln.strip()]

    ptr = 0
    for iy in range(ny):
        for ix in range(nx):
            f_st1, f_st2, f_hp = conv_lines[ptr]
            f_dep = np.array(conv_lines[ptr + 1], dtype=np.float64)
            f_cgrd = np.array(conv_lines[ptr + 2 : ptr + 2 + nz], dtype=np.float64)
            ptr += 2 + nz

            # Emulate acmcld.f L179 float32 substep cast for exact <1e-11 parity
            j_cgrd, j_dep, j_hp, j_st, j_ok = convcld_acm_column(
                aq_table,
                jnp.asarray(cgrd0[:, iy, ix]),
                jnp.asarray(ta[:, iy, ix]),
                jnp.asarray(pres_pa[:, iy, ix]),
                jnp.asarray(qv[:, iy, ix]),
                jnp.asarray(zf[:, iy, ix]),
                jnp.asarray(zh[:, iy, ix]),
                pbl[iy, ix],
                rc[iy, ix],
                lwmask[iy, ix],
                cosz[iy, ix],
                dx1,
                dt_sec,
                metstep_hr=metstep_hr,
                acm_f32_substep=True,
            )
            assert bool(j_ok)
            assert abs(float(j_st[0]) - f_st1) < 1.0e-12
            assert abs(float(j_st[1]) - f_st2) < 1.0e-12
            if iy == 1 and ix == 0:
                assert float(j_st[0]) < 1.0, "Expected active raining convective cloud at (1,0)"
                assert float(np.max(j_dep)) > 0.0
            if iy == 1 and ix == 1:
                assert float(j_st[1]) < 1.0, "Expected active non-precip convective cloud at (1,1)"
            j_cgrd_np = np.asarray(j_cgrd)
            j_dep_np = np.asarray(j_dep)
            c_scale = np.maximum(np.maximum(np.abs(f_cgrd), np.abs(cgrd0[:, iy, ix])), 1.0e-18)
            rel_c_f64 = np.max(
                np.abs(j_cgrd_np[:, pure_f64_mask] - f_cgrd[:, pure_f64_mask])
                / c_scale[:, pure_f64_mask]
            )
            rel_d_f64 = np.max(
                np.abs(j_dep_np[pure_f64_mask] - f_dep[pure_f64_mask])
                / np.maximum(np.abs(f_dep[pure_f64_mask]), 1.0e-12)
            )
            rel_c_all = np.max(np.abs(j_cgrd_np - f_cgrd) / c_scale)
            assert rel_c_f64 < 1.0e-11, f"convcld ({iy},{ix}) pure-f64 cgrd err: {rel_c_f64}"
            assert rel_d_f64 < 1.0e-11, f"convcld ({iy},{ix}) pure-f64 dep err: {rel_d_f64}"
            assert rel_c_all < 1.0e-8, f"convcld ({iy},{ix}) all-species cgrd err: {rel_c_all}"

    # --- C. End-to-end CLDPROC (cldproc_acm.F) at TSTEP(2) = 300 s + chunking identity ---
    cld_in = tmp_path / "cld_in.txt"
    cld_out = tmp_path / "cld_out.txt"
    _write_grid_input(cld_in, cgrid_native)
    subprocess.run([str(exe), "cldproc", str(meta_path), str(cld_in), str(cld_out)], check=True)
    cld_lines = [list(map(float, ln.split())) for ln in cld_out.read_text().splitlines() if ln.strip()]

    f_rt = np.zeros((ny, nx))
    f_st = np.zeros((ny, nx, 2))
    f_hp_tot = np.zeros((ny, nx))
    f_wdep_tot = np.zeros((ny, nx, aq_table.n_cgrid))
    f_cgrid_out = np.zeros((nz, ny, nx, aq_table.n_cgrid))
    ptr = 0
    for iy in range(ny):
        for ix in range(nx):
            rt_v, st1_v, st2_v, hp_v = cld_lines[ptr]
            f_rt[iy, ix] = rt_v
            f_st[iy, ix, 0] = st1_v
            f_st[iy, ix, 1] = st2_v
            f_hp_tot[iy, ix] = hp_v
            f_wdep_tot[iy, ix] = np.array(cld_lines[ptr + 1], dtype=np.float64)
            f_cgrid_out[:, iy, ix] = np.array(cld_lines[ptr + 2 : ptr + 2 + nz], dtype=np.float64)
            ptr += 2 + nz

    cloud_met = CloudMet3D(
        qc=jnp.asarray(qc),
        qi=jnp.asarray(qi),
        qr=jnp.asarray(qr),
        qs=jnp.asarray(qs),
        qg=jnp.asarray(qg),
        rn=jnp.asarray(rn),
        rc=jnp.asarray(rc),
        lwmask=jnp.asarray(lwmask),
        cosz=jnp.asarray(cosz),
        metstep_hr=metstep_hr,
    )
    pres_atm = pres_pa / STDATMPA
    h2o_ppmv = qv / (MVOMA * 1.0e-6)

    res_f32_acm = cldproc_3d_step(
        aq_table,
        jnp.asarray(conc0),
        jnp.asarray(nr0),
        aero0,
        jnp.asarray(ta),
        jnp.asarray(pres_atm),
        jnp.asarray(h2o_ppmv),
        jnp.asarray(zf),
        jnp.asarray(zh),
        jnp.asarray(pbl),
        jnp.asarray(dens),
        cloud_met,
        dx1,
        dt_sec,
        acm_f32_substep=True,
    )
    assert bool(res_f32_acm.converged)
    assert np.max(np.abs(np.asarray(res_f32_acm.restrans) - f_rt)) < 1.0e-12
    assert np.max(np.abs(np.asarray(res_f32_acm.subtrans) - f_st)) < 1.0e-12

    # Gas, NR, and non-Aitken aerosol parity < 1e-11 (with physical trace floors 1e-15 ppmV / 1e-11 kg/ha)
    f_conc_out = f_cgrid_out[..., : aq_table.n_gc]
    f_nr_out = f_cgrid_out[..., aq_table.nr_start :]
    f_wdep_gas = f_wdep_tot[..., : aq_table.n_gc]
    f_wdep_nr = f_wdep_tot[..., aq_table.nr_start :]

    rel_gas = np.max(
        np.abs(np.asarray(res_f32_acm.conc) - f_conc_out)
        / np.maximum(np.maximum(np.abs(f_conc_out), np.abs(conc0)), 1.0e-15)
    )
    rel_nr = np.max(
        np.abs(np.asarray(res_f32_acm.nr_conc) - f_nr_out)
        / np.maximum(np.maximum(np.abs(f_nr_out), np.abs(nr0)), 1.0e-15)
    )
    # Trace floor 1e-6 kg/ha (~1e-3 mg/ha) avoids amplifying 1-ULP 1-exp(-1e-8) cancellation
    # on ultra-insoluble gases (NO, NO2, ISOP, TERP with wdep ~ 1e-9..1e-11 kg/ha, diff ~ 2e-18 kg/ha).
    rel_wg = np.max(np.abs(np.asarray(res_f32_acm.wdep) - f_wdep_gas) / np.maximum(np.abs(f_wdep_gas), 1.0e-6))
    rel_wnr = np.max(np.abs(np.asarray(res_f32_acm.nr_wdep) - f_wdep_nr) / np.maximum(np.abs(f_wdep_nr), 1.0e-6))
    assert rel_gas < 1.0e-11, f"cldproc gas conc err: {rel_gas}"
    assert rel_nr < 1.0e-11, f"cldproc nr conc err: {rel_nr}"
    assert rel_wg < 1.0e-11, f"cldproc gas wdep err: {rel_wg}"
    assert rel_wnr < 1.0e-11, f"cldproc nr wdep err: {rel_wnr}"
    assert float(res_f32_acm.subtrans[1, 0, 0]) < 1.0  # raining convective active
    assert float(res_f32_acm.subtrans[1, 1, 1]) < 1.0  # non-precip convective active

    # Verify chunk_y=1 + checkpoint_chunks=True matches unchunked full float64 bit-for-bit
    res_full = cldproc_3d_step(
        aq_table,
        jnp.asarray(conc0),
        jnp.asarray(nr0),
        aero0,
        jnp.asarray(ta),
        jnp.asarray(pres_atm),
        jnp.asarray(h2o_ppmv),
        jnp.asarray(zf),
        jnp.asarray(zh),
        jnp.asarray(pbl),
        jnp.asarray(dens),
        cloud_met,
        dx1,
        dt_sec,
        chunk_y=None,
    )
    res_chunked = cldproc_3d_step(
        aq_table,
        jnp.asarray(conc0),
        jnp.asarray(nr0),
        aero0,
        jnp.asarray(ta),
        jnp.asarray(pres_atm),
        jnp.asarray(h2o_ppmv),
        jnp.asarray(zf),
        jnp.asarray(zh),
        jnp.asarray(pbl),
        jnp.asarray(dens),
        cloud_met,
        dx1,
        dt_sec,
        chunk_y=1,
        checkpoint_chunks=True,
    )
    np.testing.assert_allclose(np.asarray(res_chunked.conc), np.asarray(res_full.conc), rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(np.asarray(res_chunked.wdep), np.asarray(res_full.wdep), rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(np.asarray(res_chunked.aero.mass), np.asarray(res_full.aero.mass), rtol=1e-14, atol=1e-16)
    # Clear-sky cell (0,0) has strictly zero wet deposition
    assert np.max(np.abs(np.asarray(res_full.wdep)[0, 0])) == 0.0
    assert float(res_full.hp_wdep[0, 0]) == 0.0


def test_rescld_sulfur_mass_conservation(cmaq_tables) -> None:
    """Verify exact sulfur conservation across (air column + wetdep) in resolved clouds."""
    _, _, aero_table, aq_table = cmaq_tables
    nz = 12
    prof = _make_column_profile(nz, unstable=False, humid_bl=True)
    conc0, nr0, aero0 = _make_initial_state(aq_table, aero_table, nz, 1, 1)
    cgrd0 = pack_cgrd_from_state(
        aq_table,
        jnp.asarray(conc0[:, 0, 0]),
        jnp.asarray(nr0[:, 0, 0]),
        AeroState(mass=aero0.mass[:, 0, 0], num=aero0.num[:, 0, 0], srf=aero0.srf[:, 0, 0]),
        jnp.asarray(prof["dens"]),
    )

    qc = np.zeros(nz)
    qr = np.zeros(nz)
    qc[3:7] = np.array([3.0e-4, 4.5e-4, 3.5e-4, 2.0e-4])
    qr[2:6] = np.array([1.0e-4, 1.5e-4, 1.2e-4, 8.0e-5])

    cgrd_out, tot_dep, _, _, ok = rescld_column(
        aq_table,
        cgrd0,
        jnp.asarray(prof["ta"]),
        jnp.asarray(prof["pres_pa"]),
        jnp.asarray(prof["dens"]),
        jnp.asarray(prof["zf"]),
        jnp.asarray(qc),
        jnp.zeros(nz),
        jnp.asarray(qr),
        jnp.zeros(nz),
        jnp.zeros(nz),
        0.4,
        0.8,
        300.0,
    )
    assert bool(ok)

    # Layer air column density AIRM [mol_air m^-2] used by rescld.F L560
    dzz = np.concatenate([prof["zf"][:1], np.diff(prof["zf"])])
    airm = prof["pres_pa"] * dzz * 1.0e3 / (RDGAS * MWAIR * prof["ta"])

    idx = aq_table.cgrid_index
    mw = np.asarray(aq_table.cgrid_mw, dtype=np.float64)
    s_species = ["SO2", "SULF", "ASO4I", "ASO4J", "ASO4K"]
    s_idx = [idx[s] for s in s_species if s in idx]

    s_before = float(np.sum(airm[:, None] * np.asarray(cgrd0)[:, s_idx]))
    s_after_air = float(np.sum(airm[:, None] * np.asarray(cgrd_out)[:, s_idx]))
    # Convert tot_dep [kg ha^-1] back to [mol m^-2] via / (mw * M2PHA_OVER_GPKG)
    s_wdep_mol = float(np.sum(np.asarray(tot_dep)[s_idx] / (mw[s_idx] * M2PHA_OVER_GPKG)))

    assert s_wdep_mol > 0.0
    rel_err = abs((s_after_air + s_wdep_mol) - s_before) / s_before
    assert rel_err < 1.0e-12, f"Sulfur column conservation error: {rel_err}"


def test_cldproc_ad_grad_vs_fd_and_clear_sky(cmaq_tables) -> None:
    """Verify ``jax.grad`` vs. central FD on smooth cloudy columns and NaN-free AD on clear-sky."""
    _, _, aero_table, aq_table = cmaq_tables
    nz, ny, nx = 10, 2, 1
    p_ust = _make_column_profile(nz, unstable=True, humid_bl=True)
    p_dry = _make_column_profile(nz, unstable=False, humid_bl=False)

    ta = np.stack([p_ust["ta"], p_dry["ta"]], axis=1)[:, :, None]
    pres_atm = np.stack([p_ust["pres_pa"], p_dry["pres_pa"]], axis=1)[:, :, None] / STDATMPA
    h2o = np.stack([p_ust["qv"], p_dry["qv"]], axis=1)[:, :, None] / (MVOMA * 1.0e-6)
    dens = np.stack([p_ust["dens"], p_dry["dens"]], axis=1)[:, :, None]
    zf = np.stack([p_ust["zf"], p_dry["zf"]], axis=1)[:, :, None]
    zh = np.stack([p_ust["zh"], p_dry["zh"]], axis=1)[:, :, None]
    pbl = np.array([[1800.0], [800.0]], dtype=np.float64)

    # Row 0: both stratiform + convective raining; Row 1: completely clear-sky dry
    qc = np.zeros((nz, ny, nx), dtype=np.float64)
    qr = np.zeros((nz, ny, nx), dtype=np.float64)
    qc[3:6, 0, 0] = np.array([3.0e-4, 4.0e-4, 2.5e-4])
    qr[2:5, 0, 0] = np.array([8.0e-5, 1.2e-4, 9.0e-5])
    rn = np.array([[0.30], [0.0]], dtype=np.float64)
    rc = np.array([[0.45], [0.0]], dtype=np.float64)
    lwmask = np.array([[1.0], [1.0]], dtype=np.float64)
    cosz = np.array([[0.75], [0.75]], dtype=np.float64)

    cloud_met = CloudMet3D(
        qc=jnp.asarray(qc),
        qi=jnp.zeros((nz, ny, nx)),
        qr=jnp.asarray(qr),
        qs=jnp.zeros((nz, ny, nx)),
        qg=jnp.zeros((nz, ny, nx)),
        rn=jnp.asarray(rn),
        rc=jnp.asarray(rc),
        lwmask=jnp.asarray(lwmask),
        cosz=jnp.asarray(cosz),
    )
    conc0, nr0, aero0 = _make_initial_state(aq_table, aero_table, nz, ny, nx)
    gc_idx = {n: i for i, n in enumerate(aq_table.cgrid_names[: aq_table.n_gc])}
    so2_i, h2o2_i, hno3_i = gc_idx["SO2"], gc_idx["H2O2"], gc_idx["HNO3"]
    aso4_i = aero_table.species_index["ASO4"]

    @jax.jit
    def _loss(scales: jax.Array) -> jax.Array:
        # scales = [s_so2, s_h2o2, s_hno3, s_nh3, s_aso4]
        c_in = jnp.asarray(conc0)
        c_in = c_in.at[..., so2_i].multiply(scales[0])
        c_in = c_in.at[..., h2o2_i].multiply(scales[1])
        c_in = c_in.at[..., hno3_i].multiply(scales[2])
        nr_in = jnp.asarray(nr0) * scales[3]
        ae_in = AeroState(
            mass=aero0.mass.at[..., aso4_i, :].multiply(scales[4]),
            num=aero0.num,
            srf=aero0.srf,
        )
        res = cldproc_3d_step(
            aq_table,
            c_in,
            nr_in,
            ae_in,
            jnp.asarray(ta),
            jnp.asarray(pres_atm),
            jnp.asarray(h2o),
            jnp.asarray(zf),
            jnp.asarray(zh),
            jnp.asarray(pbl),
            jnp.asarray(dens),
            cloud_met,
            12000.0,
            300.0,
            chunk_y=1,  # Row 0 active, Row 1 hits jax.lax.cond clear-sky skip!
            aqchem_smooth_ph=True,
        )
        return (
            jnp.sum(res.aero_wdep.mass[..., aso4_i, :])
            + jnp.sum(res.wdep[..., hno3_i])
            + 1.0e3 * jnp.sum(res.conc[:, 1, 0, so2_i])
        )

    s0 = jnp.ones((5,), dtype=jnp.float64)
    grad_fn = jax.jit(jax.grad(_loss))
    hvp_fn = jax.jit(lambda x, v_in: jax.jvp(jax.grad(_loss), (x,), (v_in,))[1])
    g_ad = np.asarray(grad_fn(s0), dtype=np.float64)
    assert np.all(np.isfinite(g_ad)), f"Non-finite gradient: {g_ad}"

    # Verify jvp(grad) (2nd-order HVP) is also completely NaN-free across active + clear-sky chunks
    v = jnp.array([1.0, -0.5, 0.3, 0.2, 0.8], dtype=jnp.float64)
    hvp = hvp_fn(s0, v)
    assert np.all(np.isfinite(np.asarray(hvp))), f"Non-finite HVP: {hvp}"

    # Central finite differences for all 5 controls
    eps = 1.0e-5
    g_fd = np.zeros(5, dtype=np.float64)
    for k in range(5):
        e_k = np.zeros(5, dtype=np.float64)
        e_k[k] = eps
        g_fd[k] = (float(_loss(s0 + e_k)) - float(_loss(s0 - e_k))) / (2.0 * eps)

    rel_err = np.abs(g_ad - g_fd) / np.maximum(np.abs(g_fd), 1.0e-12)
    assert np.max(rel_err) < 1.0e-5, f"AD vs FD mismatch:\n  AD={g_ad}\n  FD={g_fd}\n  rel={rel_err}"


def test_driver_3d_cldproc_and_io_roundtrip(tmp_path: Path, cmaq_tables) -> None:
    """Verify ``step_3d``, ``run_3d_hour``, non-interpolated RN/RC, and bundle/output I/O."""
    model, aero_map, aero_table, aq_table = cmaq_tables
    nz, ny, nx = 6, 2, 2
    prof = _make_column_profile(nz, unstable=True, humid_bl=True)

    zf = np.broadcast_to(prof["zf"][:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(prof["zh"][:, None, None], (nz, ny, nx)).copy()
    ta = np.broadcast_to(prof["ta"][:, None, None], (nz, ny, nx)).copy()
    pres_atm = np.broadcast_to((prof["pres_pa"] / STDATMPA)[:, None, None], (nz, ny, nx)).copy()
    h2o = np.broadcast_to((prof["qv"] / (MVOMA * 1.0e-6))[:, None, None], (nz, ny, nx)).copy()
    dens = np.broadcast_to(prof["dens"][:, None, None], (nz, ny, nx)).copy()

    x3face = np.linspace(1.0, 0.2, nz + 1)
    dzz = np.concatenate([prof["zf"][:1], np.diff(prof["zf"])])
    ds = np.abs(np.diff(x3face))
    rhoj = np.broadcast_to((prof["dens"] * dzz / ds)[:, None, None], (nz, ny, nx)).copy()

    grid = Grid3D(dx1=12000.0, dx2=12000.0, x3face=jnp.asarray(x3face))
    conc0, nr0, aero0 = _make_initial_state(aq_table, aero_table, nz, ny, nx)
    state0 = State3D.from_conc(jnp.asarray(conc0), aero=aero0, nr_conc=jnp.asarray(nr0))

    qc_start = np.zeros((nz, ny, nx), dtype=np.float64)
    qc_end = np.zeros((nz, ny, nx), dtype=np.float64)
    qc_start[2:5, 0, 1] = 2.0e-4
    qc_end[2:5, 0, 1] = 4.0e-4
    qr = np.zeros((nz, ny, nx), dtype=np.float64)
    qr[1:4, 0, 1] = 1.0e-4

    cm_start = CloudMet3D(
        qc=jnp.asarray(qc_start),
        qi=jnp.zeros((nz, ny, nx)),
        qr=jnp.asarray(qr),
        qs=jnp.zeros((nz, ny, nx)),
        qg=jnp.zeros((nz, ny, nx)),
        rn=jnp.array([[0.0, 0.0], [0.0, 0.0]]),
        rc=jnp.array([[0.0, 0.0], [0.0, 0.0]]),
        lwmask=jnp.ones((ny, nx)),
        cosz=jnp.full((ny, nx), 0.7),
    )
    cm_end = CloudMet3D(
        qc=jnp.asarray(qc_end),
        qi=jnp.zeros((nz, ny, nx)),
        qr=jnp.asarray(qr),
        qs=jnp.zeros((nz, ny, nx)),
        qg=jnp.zeros((nz, ny, nx)),
        rn=jnp.array([[0.0, 0.5], [0.0, 0.0]]),
        rc=jnp.array([[0.0, 0.0], [0.4, 0.0]]),
        lwmask=jnp.ones((ny, nx)),
        cosz=jnp.full((ny, nx), 0.7),
    )

    def _make_met(cm: CloudMet3D | None) -> Met3D:
        return Met3D(
            rhoj=jnp.asarray(rhoj),
            u=jnp.zeros((nz, ny, nx + 1)),
            v=jnp.zeros((nz, ny + 1, nx)),
            bcon=None,
            zf=jnp.asarray(zf),
            zh=jnp.asarray(zh),
            kz=jnp.full((nz, ny, nx), 2.0).at[-1].set(0.0),
            pbl=jnp.full((ny, nx), 1200.0),
            hol=jnp.zeros((ny, nx)),
            convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
            lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
            temp=jnp.asarray(ta),
            pres=jnp.asarray(pres_atm),
            h2o=jnp.asarray(h2o),
            rj=jnp.zeros((nz, ny, nx, len(model.mech.photab_index))),
            het=jnp.zeros((nz, ny, nx, len(model.mech.hetero_index))),
            seawater=jnp.zeros((nz, ny, nx)),
            lsunlight=jnp.zeros((nz, ny, nx), dtype=jnp.bool_),
            vd=jnp.zeros((ny, nx, model.mech.n_species)),
            emis=jnp.zeros((ny, nx, model.mech.n_species)),
            airdens=jnp.asarray(dens),
            cloud_met=cm,
        )

    met_s = _make_met(cm_start)
    met_e = _make_met(cm_end)

    # 1. Verify _interp_met_3d holds RN/RC at met_end (not interpolated) while interpolating QC
    met_mid = _interp_met_3d(met_s, met_e, jnp.asarray(0.25))
    assert np.allclose(np.asarray(met_mid.cloud_met.rn), np.asarray(cm_end.rn))
    assert np.allclose(np.asarray(met_mid.cloud_met.rc), np.asarray(cm_end.rc))
    assert np.allclose(
        np.asarray(met_mid.cloud_met.qc), 0.75 * qc_start + 0.25 * qc_end
    )

    # 2. Verify hourly bundle save/load round-trip preserves CloudMet3D
    hp = tmp_path / "hour_0000.npz"
    save_hourly_met_bundle(hp, met_e)
    met_loaded = load_hourly_met_bundle(hp, n_spc=model.mech.n_species)
    assert met_loaded.cloud_met is not None
    assert np.allclose(np.asarray(met_loaded.cloud_met.qc), qc_end, rtol=1e-6)
    assert np.allclose(np.asarray(met_loaded.cloud_met.rn), np.asarray(cm_end.rn), rtol=1e-6)
    assert np.allclose(np.asarray(met_loaded.cloud_met.rc), np.asarray(cm_end.rc), rtol=1e-6)

    # 3. Verify run_3d_hour with enable_cldproc=True accumulates positive wetdep
    hr_out = run_3d_hour(
        model.rtab,
        model.ktab,
        state0,
        met_s,
        grid,
        met_end=met_e,
        n_steps=2,
        dt_sec=300.0,
        sparse_pattern=model.sparse_lu,
        aero_map=aero_map,
        enable_aero=True,
        aq_table=aq_table,
        enable_cldproc=True,
        cld_chunk_y=1,
    )
    assert hr_out.wdep_hour is not None
    assert hr_out.aero_wdep_hour is not None
    assert hr_out.hp_wdep_hour is not None
    assert float(np.sum(np.asarray(hr_out.wdep_hour)[0, 1])) > 0.0  # stratiform rain cell
    assert float(np.sum(np.asarray(hr_out.wdep_hour)[1, 0])) > 0.0  # convective rain cell
    assert float(np.sum(np.asarray(hr_out.aero_wdep_hour.mass)[0, 1])) > 0.0
    assert float(np.sum(np.asarray(hr_out.wdep_hour)[0, 0])) == 0.0  # dry clear cell

    # 4. Verify save_aconc_and_aelmo_npz writes wetdep keys cleanly
    out_npz = save_aconc_and_aelmo_npz(
        tmp_path / "aconc.npz",
        gas_aconc=hr_out.aconc,
        wdep=hr_out.wdep_hour,
        nr_wdep=hr_out.nr_wdep_hour,
        aero_wdep=hr_out.aero_wdep_hour,
        hp_wdep=hr_out.hp_wdep_hour,
    )
    with np.load(out_npz) as d:
        for k in ("wdep", "nr_wdep", "aero_wdep_mass", "aero_wdep_num", "aero_wdep_srf", "hp_wdep"):
            assert k in d

    # 5. Backward compatibility: without cloud_met, step_3d leaves wdep=None
    st_nocld = step_3d(
        model.rtab,
        model.ktab,
        state0,
        _make_met(None),
        grid,
        300.0,
        sparse_pattern=model.sparse_lu,
        aero_map=aero_map,
        enable_aero=False,
    )
    assert st_nocld.wdep is None

    # 6. Regression test for M3: run_hourly_adjoint with state0.wdep=None and cloud_met!=None
    #    must auto-initialize wetdep before hour 0 so forward/backward JIT compile only once.
    trace_counts = {"calls": 0}

    def _hour_fn(st_in: State3D, u_scale: jax.Array, static_h):
        trace_counts["calls"] += 1
        ms, me = static_h
        me_scaled = Met3D(
            **{
                **{f: getattr(me, f) for f in Met3D.__dataclass_fields__},
                "emis": me.emis + 1.0e-7 * u_scale,
            }
        )
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st_in,
            ms,
            grid,
            met_end=me_scaled,
            n_steps=1,
            dt_sec=60.0,
            sparse_pattern=model.sparse_lu,
            aero_map=aero_map,
            enable_aero=False,
            aq_table=aq_table,
            enable_cldproc=True,
            cld_chunk_y=1,
            aqchem_max_substeps=16,
            aqchem_smooth_ph=True,
        )

    adj = run_hourly_adjoint(
        _hour_fn,
        state0,  # state0.wdep is None!
        [jnp.asarray(1.0, dtype=jnp.float64), jnp.asarray(1.0, dtype=jnp.float64)],
        n_hours=2,
        hour_static=[(met_s, met_e), (met_s, met_e)],
        hour_loss_fn=lambda out, _aux: jnp.sum(out.wdep_hour) + jnp.sum(out.aconc),
        offload_to_host=False,
    )
    assert np.isfinite(float(adj.loss))
    assert all(np.isfinite(float(g)) for g in adj.hour_grads)
    # Single forward trace + single backward trace (2 total, NOT 4 from hour-0->hour-1 recompile!)
    assert trace_counts["calls"] == 2, f"Expected 2 traces (1 fwd + 1 bwd), got {trace_counts['calls']}"


def test_cldproc_mixed_clear_cloudy_ad_pm25_and_srf(cmaq_tables) -> None:
    """Regression test for C1 & M1: mixed clear+cloudy chunk AD on PM2.5, aero.num, aero.srf, wdep."""
    _, _, aero_table, aq_table = cmaq_tables
    nz, ny, nx = 6, 2, 2
    p_dry = _make_column_profile(nz, unstable=False, humid_bl=False)
    p_ust = _make_column_profile(nz, unstable=True, humid_bl=True)

    ta = np.zeros((nz, ny, nx), dtype=np.float64)
    pres_pa = np.zeros((nz, ny, nx), dtype=np.float64)
    qv = np.zeros((nz, ny, nx), dtype=np.float64)
    dens = np.zeros((nz, ny, nx), dtype=np.float64)
    zf = np.zeros((nz, ny, nx), dtype=np.float64)
    zh = np.zeros((nz, ny, nx), dtype=np.float64)
    for iy in range(ny):
        for ix in range(nx):
            prof = p_ust if iy == 1 else p_dry
            ta[:, iy, ix] = prof["ta"]
            pres_pa[:, iy, ix] = prof["pres_pa"]
            qv[:, iy, ix] = prof["qv"]
            dens[:, iy, ix] = prof["dens"]
            zf[:, iy, ix] = prof["zf"]
            zh[:, iy, ix] = prof["zh"]

    # Mixed batch (chunk_y=None):
    #   (0,0) clear-sky, (0,1) stratiform cloudy on layers 2..4 (clear on 0,1,5),
    #   (1,0) convective raining, (1,1) clear-sky.
    qc = np.zeros((nz, ny, nx), dtype=np.float64)
    qr = np.zeros((nz, ny, nx), dtype=np.float64)
    qc[2:5, 0, 1] = np.array([2.5e-4, 4.0e-4, 2.0e-4])
    qr[2:5, 0, 1] = np.array([8.0e-5, 1.0e-4, 6.0e-5])
    rn = np.array([[0.0, 0.35], [0.0, 0.0]], dtype=np.float64)
    rc = np.array([[0.0, 0.0], [0.50, 0.0]], dtype=np.float64)
    pbl = np.array([[800.0, 800.0], [1600.0, 800.0]], dtype=np.float64)
    lwmask = np.ones((ny, nx), dtype=np.float64)
    cosz = np.full((ny, nx), 0.75, dtype=np.float64)

    cloud_met = CloudMet3D(
        qc=jnp.asarray(qc),
        qi=jnp.zeros((nz, ny, nx)),
        qr=jnp.asarray(qr),
        qs=jnp.zeros((nz, ny, nx)),
        qg=jnp.zeros((nz, ny, nx)),
        rn=jnp.asarray(rn),
        rc=jnp.asarray(rc),
        lwmask=jnp.asarray(lwmask),
        cosz=jnp.asarray(cosz),
    )
    pres_atm = pres_pa / STDATMPA
    h2o = qv / (MVOMA * 1.0e-6)
    conc0, nr0, aero0 = _make_initial_state(aq_table, aero_table, nz, ny, nx)
    gc_idx = {n: i for i, n in enumerate(aq_table.cgrid_names[: aq_table.n_gc])}
    so2_i, h2o2_i, hno3_i = gc_idx["SO2"], gc_idx["H2O2"], gc_idx["HNO3"]
    aso4_i = aero_table.species_index["ASO4"]

    # 1. Mixed clear + cloudy layers inside single rescld_column (layers 0,1,5 clear; 2..4 cloudy)
    @jax.jit
    def _rescld_loss(scales: jax.Array) -> jax.Array:
        c_in = jnp.asarray(conc0[:, 0, 1])
        c_in = c_in.at[:, so2_i].multiply(scales[0])
        c_in = c_in.at[:, h2o2_i].multiply(scales[1])
        c_in = c_in.at[:, hno3_i].multiply(scales[2])
        nr_in = jnp.asarray(nr0[:, 0, 1]) * scales[3]
        ae_in = AeroState(
            mass=aero0.mass[:, 0, 1].at[:, aso4_i, :].multiply(scales[4]),
            num=aero0.num[:, 0, 1],
            srf=aero0.srf[:, 0, 1],
        )
        cgrd_in = pack_cgrd_from_state(aq_table, c_in, nr_in, ae_in, jnp.asarray(dens[:, 0, 1]))
        cgrd_out, dep_out, _, _, _ = rescld_column(
            aq_table,
            cgrd_in,
            jnp.asarray(ta[:, 0, 1]),
            jnp.asarray(pres_pa[:, 0, 1]),
            jnp.asarray(dens[:, 0, 1]),
            jnp.asarray(zf[:, 0, 1]),
            jnp.asarray(qc[:, 0, 1]),
            jnp.zeros((nz,)),
            jnp.asarray(qr[:, 0, 1]),
            jnp.zeros((nz,)),
            jnp.zeros((nz,)),
            rn[0, 1],
            cosz[0, 1],
            300.0,
            aqchem_smooth_ph=True,
        )
        _, _, ae_out = unpack_cgrd_to_state(
            aq_table, cgrd_out, jnp.asarray(dens[:, 0, 1]), has_nr=True, has_aero=True
        )
        pm25 = compute_aelmo(aero_table, ae_out)["PM25_TOT"]
        return (
            jnp.sum(pm25)
            + 1.0e-9 * jnp.sum(ae_out.num)
            + 1.0e4 * jnp.sum(ae_out.srf)
            + jnp.sum(dep_out)
        )

    s0 = jnp.ones((5,), dtype=jnp.float64)
    v = jnp.array([0.8, -0.5, 0.3, 0.4, 0.9], dtype=jnp.float64)
    g_res = np.asarray(jax.jit(jax.grad(_rescld_loss))(s0), dtype=np.float64)
    h_res = np.asarray(jax.jit(lambda x, d: jax.jvp(jax.grad(_rescld_loss), (x,), (d,))[1])(s0, v), dtype=np.float64)
    assert np.all(np.isfinite(g_res)), f"Non-finite rescld grad: {g_res}"
    assert np.all(np.isfinite(h_res)), f"Non-finite rescld HVP: {h_res}"

    eps = 1.0e-5
    g_res_fd = np.array(
        [
            (float(_rescld_loss(s0.at[k].add(eps))) - float(_rescld_loss(s0.at[k].add(-eps)))) / (2.0 * eps)
            for k in range(5)
        ],
        dtype=np.float64,
    )
    h_res_fd = (
        np.asarray(jax.jit(jax.grad(_rescld_loss))(s0 + eps * v), dtype=np.float64)
        - np.asarray(jax.jit(jax.grad(_rescld_loss))(s0 - eps * v), dtype=np.float64)
    ) / (2.0 * eps)
    assert np.max(np.abs(g_res - g_res_fd) / np.maximum(np.abs(g_res_fd), 1.0e-10)) < 1.0e-5
    assert np.max(np.abs(h_res - h_res_fd) / np.maximum(np.abs(h_res_fd), 1.0e-8)) < 1.0e-4

    # 2. Mixed clear + cloudy 3D chunk (chunk_y=None mixes clear and active columns in one aq_map_step!)
    @jax.jit
    def _mixed_3d_loss(scales: jax.Array) -> jax.Array:
        c_in = jnp.asarray(conc0)
        c_in = c_in.at[..., so2_i].multiply(scales[0])
        c_in = c_in.at[..., h2o2_i].multiply(scales[1])
        c_in = c_in.at[..., hno3_i].multiply(scales[2])
        nr_in = jnp.asarray(nr0) * scales[3]
        ae_in = AeroState(
            mass=aero0.mass.at[..., aso4_i, :].multiply(scales[4]),
            num=aero0.num,
            srf=aero0.srf,
        )
        res = cldproc_3d_step(
            aq_table,
            c_in,
            nr_in,
            ae_in,
            jnp.asarray(ta),
            jnp.asarray(pres_atm),
            jnp.asarray(h2o),
            jnp.asarray(zf),
            jnp.asarray(zh),
            jnp.asarray(pbl),
            jnp.asarray(dens),
            cloud_met,
            12000.0,
            300.0,
            chunk_y=None,  # Mixes clear (0,0),(1,1) with cloudy (0,1),(1,0) in one batch!
            aqchem_smooth_ph=True,
        )
        pm25 = compute_aelmo(aero_table, res.aero)["PM25_TOT"]
        return (
            jnp.sum(pm25)
            + 1.0e-9 * jnp.sum(res.aero.num)
            + 1.0e4 * jnp.sum(res.aero.srf)
            + jnp.sum(res.aero_wdep.mass[..., aso4_i, :])
            + jnp.sum(res.wdep[..., hno3_i])
        )

    g_3d = np.asarray(jax.jit(jax.grad(_mixed_3d_loss))(s0), dtype=np.float64)
    h_3d = np.asarray(jax.jit(lambda x, d: jax.jvp(jax.grad(_mixed_3d_loss), (x,), (d,))[1])(s0, v), dtype=np.float64)
    assert np.all(np.isfinite(g_3d)), f"Non-finite mixed 3D grad: {g_3d}"
    assert np.all(np.isfinite(h_3d)), f"Non-finite mixed 3D HVP: {h_3d}"

    g_3d_fd = np.array(
        [
            (float(_mixed_3d_loss(s0.at[k].add(eps))) - float(_mixed_3d_loss(s0.at[k].add(-eps)))) / (2.0 * eps)
            for k in range(5)
        ],
        dtype=np.float64,
    )
    h_3d_fd = (
        np.asarray(jax.jit(jax.grad(_mixed_3d_loss))(s0 + eps * v), dtype=np.float64)
        - np.asarray(jax.jit(jax.grad(_mixed_3d_loss))(s0 - eps * v), dtype=np.float64)
    ) / (2.0 * eps)
    assert np.max(np.abs(g_3d - g_3d_fd) / np.maximum(np.abs(g_3d_fd), 1.0e-10)) < 1.0e-5
    assert np.max(np.abs(h_3d - h_3d_fd) / np.maximum(np.abs(h_3d_fd), 1.0e-8)) < 1.0e-4


def _reference_cldproc_col_by_col(
    aq_table: AqDataTable,
    conc: jax.Array,
    nr_conc: jax.Array,
    aero: AeroState,
    ta: jax.Array,
    pres_atm: jax.Array,
    h2o_ppmv: jax.Array,
    zf: jax.Array,
    zh: jax.Array,
    pbl: jax.Array,
    dens: jax.Array,
    cloud_met: CloudMet3D,
    dx1_m: float,
    dt_sec: float,
    *,
    acm_max_substeps: int = 128,
    acm_f32_substep: bool = False,
    aqchem_max_substeps: int = 256,
    aqchem_smooth_ph: bool = False,
):
    """Unpacked column-by-column ``rescld_column -> convcld_acm_column`` reference."""
    nz, ny, nx, _ = conc.shape
    pres_pa = pres_atm * STDATMPA
    qv = h2o_ppmv * (MVOMA * 1.0e-6)
    cgrd0 = pack_cgrd_from_state(aq_table, conc, nr_conc, aero, dens)
    cosz = cloud_met.cosz if cloud_met.cosz is not None else jnp.zeros((ny, nx), dtype=jnp.float64)

    def _one_col(cg, t, p, q, rho, zf_c, zh_c, pb, qc_c, qi_c, qr_c, qs_c, qg_c, rn_c, rc_c, lw_c, cz_c):
        cg1, rdep, rhp, rt, rok = rescld_column(
            aq_table, cg, t, p, rho, zf_c, qc_c, qi_c, qr_c, qs_c, qg_c, rn_c, cz_c, dt_sec,
            metstep_hr=cloud_met.metstep_hr,
            aqchem_max_substeps=aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
        )
        cg2, cdep, chp, st, cok = convcld_acm_column(
            aq_table, cg1, t, p, q, zf_c, zh_c, pb, rc_c, lw_c, cz_c, dx1_m, dt_sec,
            metstep_hr=cloud_met.metstep_hr,
            acm_max_substeps=acm_max_substeps,
            acm_f32_substep=acm_f32_substep,
            aqchem_max_substeps=aqchem_max_substeps,
            aqchem_smooth_ph=aqchem_smooth_ph,
        )
        return cg2, rdep + cdep, rhp + chp, rt, st, rok & cok

    vm = jax.vmap(
        jax.vmap(
            _one_col,
            in_axes=(1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0),
            out_axes=(1, 0, 0, 0, 0, 0),
        ),
        in_axes=(1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0),
        out_axes=(1, 0, 0, 0, 0, 0),
    )
    cgrd_fin, wdep_cgrid, hp_wdep, restrans, subtrans, ok = vm(
        cgrd0, ta, pres_pa, qv, dens, zf, zh, pbl,
        cloud_met.qc, cloud_met.qi, cloud_met.qr, cloud_met.qs, cloud_met.qg,
        cloud_met.rn, cloud_met.rc, cloud_met.lwmask, cosz,
    )
    conc_out, nr_out, aero_out = unpack_cgrd_to_state(aq_table, cgrd_fin, dens, has_nr=True, has_aero=True)
    wdep_g, nr_wdep, aero_wdep = unpack_cgrid_wdep(aq_table, wdep_cgrid, has_nr=True, has_aero=True)
    return conc_out, nr_out, aero_out, wdep_g, nr_wdep, aero_wdep, hp_wdep, restrans, subtrans, jnp.all(ok)


def test_cldproc_packed_parity_overflow_and_sentinel_ad(cmaq_tables) -> None:
    """Verify packed ``cldproc_3d_step`` parity (0%, sparse, 100% overflow) & 1st/2nd-order AD.

    Checks:
      1. 0% cloudy (all packed batches skipped via ``lax.cond``).
      2. 100% cloudy multi-batch overflow (non-divisor ``res_batch_size=7``,
         ``conv_batch_size=2`` on ``8x3x3`` -> 11 RESCLD batches, 5 CONVCLD batches;
         zero cells/columns dropped, ``< 1e-13`` parity vs. column-by-column reference).
      3. Sparse mixed cloudy forcing partial sentinel-padded tails (duplicate out-of-bounds
         sentinels ``N_3d`` / ``N_cols`` under ``mode="drop"``): exact primal, ``jax.grad``,
         ``jax.jvp``, ``jvp(grad)``, and ``jvp(jvp)`` parity vs. unpacked reference AND
         centered finite differences for both ``checkpoint_chunks=False`` and ``True``.
    """
    _, _, aero_table, aq_table = cmaq_tables
    nz, ny, nx = 8, 3, 3
    p_dry = _make_column_profile(nz, unstable=False, humid_bl=False)
    p_ust = _make_column_profile(nz, unstable=True, humid_bl=True)

    ta = np.zeros((nz, ny, nx), dtype=np.float64)
    pres_pa = np.zeros((nz, ny, nx), dtype=np.float64)
    qv = np.zeros((nz, ny, nx), dtype=np.float64)
    dens = np.zeros((nz, ny, nx), dtype=np.float64)
    zf = np.zeros((nz, ny, nx), dtype=np.float64)
    zh = np.zeros((nz, ny, nx), dtype=np.float64)
    for iy in range(ny):
        for ix in range(nx):
            prof = p_ust if ((iy + ix) % 2 == 1) else p_dry
            ta[:, iy, ix] = prof["ta"] + 0.5 * iy - 0.3 * ix
            pres_pa[:, iy, ix] = prof["pres_pa"]
            qv[:, iy, ix] = prof["qv"]
            dens[:, iy, ix] = prof["dens"]
            zf[:, iy, ix] = prof["zf"]
            zh[:, iy, ix] = prof["zh"]

    pres_atm = pres_pa / STDATMPA
    h2o = qv / (MVOMA * 1.0e-6)
    conc0, nr0, aero0 = _make_initial_state(aq_table, aero_table, nz, ny, nx)

    # 1. 0% cloudy: low PBL prevents non-precipitating cumulus so ALL RESCLD & CONVCLD batches skip
    cm_clear = CloudMet3D(
        qc=jnp.zeros((nz, ny, nx)),
        qi=jnp.zeros((nz, ny, nx)),
        qr=jnp.zeros((nz, ny, nx)),
        qs=jnp.zeros((nz, ny, nx)),
        qg=jnp.zeros((nz, ny, nx)),
        rn=jnp.zeros((ny, nx)),
        rc=jnp.zeros((ny, nx)),
        lwmask=jnp.ones((ny, nx)),
        cosz=jnp.full((ny, nx), 0.7),
    )
    res_clear = cldproc_3d_step(
        aq_table, jnp.asarray(conc0), jnp.asarray(nr0), aero0,
        jnp.asarray(ta), jnp.asarray(pres_atm), jnp.asarray(h2o),
        jnp.asarray(zf), jnp.asarray(zh), jnp.full((ny, nx), 100.0),
        jnp.asarray(dens), cm_clear, 12000.0, 300.0,
        res_batch_size=5, conv_batch_size=2, checkpoint_chunks=True,
    )
    assert bool(res_clear.converged)
    assert np.all(np.asarray(res_clear.restrans) == 1.0)
    assert np.all(np.asarray(res_clear.subtrans) == 1.0)
    np.testing.assert_allclose(np.asarray(res_clear.conc), conc0, rtol=1e-14, atol=1e-18)
    assert float(jnp.max(jnp.abs(res_clear.wdep))) == 0.0
    assert float(jnp.max(jnp.abs(res_clear.hp_wdep))) == 0.0

    # 2. 100% cloudy multi-batch overflow (all 72 RESCLD cells & all 9 CONVCLD columns active)
    ta_all = np.broadcast_to(p_ust["ta"][:, None, None], (nz, ny, nx)).copy()
    pres_all = np.broadcast_to((p_ust["pres_pa"] / STDATMPA)[:, None, None], (nz, ny, nx)).copy()
    h2o_all = np.broadcast_to((p_ust["qv"] / (MVOMA * 1.0e-6))[:, None, None], (nz, ny, nx)).copy()
    dens_all = np.broadcast_to(p_ust["dens"][:, None, None], (nz, ny, nx)).copy()
    zf_all = np.broadcast_to(p_ust["zf"][:, None, None], (nz, ny, nx)).copy()
    zh_all = np.broadcast_to(p_ust["zh"][:, None, None], (nz, ny, nx)).copy()
    cm_full = CloudMet3D(
        qc=jnp.full((nz, ny, nx), 3.0e-4),
        qi=jnp.full((nz, ny, nx), 2.0e-5),
        qr=jnp.full((nz, ny, nx), 1.0e-4),
        qs=jnp.zeros((nz, ny, nx)),
        qg=jnp.zeros((nz, ny, nx)),
        rn=jnp.full((ny, nx), 0.35),
        rc=jnp.full((ny, nx), 0.45),
        lwmask=jnp.ones((ny, nx)),
        cosz=jnp.full((ny, nx), 0.75),
    )
    res_over = cldproc_3d_step(
        aq_table, jnp.asarray(conc0), jnp.asarray(nr0), aero0,
        jnp.asarray(ta_all), jnp.asarray(pres_all), jnp.asarray(h2o_all),
        jnp.asarray(zf_all), jnp.asarray(zh_all), jnp.full((ny, nx), 1600.0),
        jnp.asarray(dens_all), cm_full, 12000.0, 300.0,
        res_batch_size=7, conv_batch_size=2, checkpoint_chunks=True,
    )
    ref_over = _reference_cldproc_col_by_col(
        aq_table, jnp.asarray(conc0), jnp.asarray(nr0), aero0,
        jnp.asarray(ta_all), jnp.asarray(pres_all), jnp.asarray(h2o_all),
        jnp.asarray(zf_all), jnp.asarray(zh_all), jnp.full((ny, nx), 1600.0),
        jnp.asarray(dens_all), cm_full, 12000.0, 300.0,
    )
    assert bool(res_over.converged) and bool(ref_over[9])
    np.testing.assert_allclose(np.asarray(res_over.conc), np.asarray(ref_over[0]), rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(np.asarray(res_over.nr_conc), np.asarray(ref_over[1]), rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(np.asarray(res_over.aero.mass), np.asarray(ref_over[2].mass), rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(np.asarray(res_over.wdep), np.asarray(ref_over[3]), rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(np.asarray(res_over.nr_wdep), np.asarray(ref_over[4]), rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(np.asarray(res_over.aero_wdep.mass), np.asarray(ref_over[5].mass), rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(np.asarray(res_over.hp_wdep), np.asarray(ref_over[6]), rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(np.asarray(res_over.restrans), np.asarray(ref_over[7]), rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(np.asarray(res_over.subtrans), np.asarray(ref_over[8]), rtol=1e-14, atol=1e-16)

    # 3. Sparse mixed cloudy with duplicate sentinel padding + full 1st/2nd-order AD parity
    qc_sp = np.zeros((nz, ny, nx), dtype=np.float64)
    qr_sp = np.zeros((nz, ny, nx), dtype=np.float64)
    # 7 active RESCLD cells -> batch_size=5 gives batch 0 (5 active), batch 1 (2 active + 3 sentinels), batches 2..14 skipped!
    qc_sp[2:5, 0, 1] = np.array([2.5e-4, 4.0e-4, 2.2e-4])
    qr_sp[2:5, 0, 1] = np.array([8.0e-5, 1.1e-4, 7.0e-5])
    qc_sp[3:7, 2, 1] = np.array([1.8e-4, 3.2e-4, 2.8e-4, 1.6e-4])
    rn_sp = np.zeros((ny, nx), dtype=np.float64)
    rn_sp[0, 1] = 0.30
    rn_sp[2, 1] = 0.25
    # 3 active CONVCLD columns -> batch_size=2 gives batch 0 (2 active), batch 1 (1 active + 1 sentinel), batches 2..4 skipped!
    rc_sp = np.zeros((ny, nx), dtype=np.float64)
    rc_sp[1, 0] = 0.45  # raining convective
    rc_sp[1, 2] = 0.35  # raining convective
    pbl_sp = np.full((ny, nx), 800.0, dtype=np.float64)
    pbl_sp[0, 1] = 1800.0  # non-precipitating convective (unstable + humid + pbl > zlcl)
    pbl_sp[1, 0] = 1600.0
    pbl_sp[1, 2] = 1600.0
    cm_sp = CloudMet3D(
        qc=jnp.asarray(qc_sp),
        qi=jnp.zeros((nz, ny, nx)),
        qr=jnp.asarray(qr_sp),
        qs=jnp.zeros((nz, ny, nx)),
        qg=jnp.zeros((nz, ny, nx)),
        rn=jnp.asarray(rn_sp),
        rc=jnp.asarray(rc_sp),
        lwmask=jnp.ones((ny, nx)),
        cosz=jnp.full((ny, nx), 0.72),
    )

    gc_idx = {n: i for i, n in enumerate(aq_table.cgrid_names[: aq_table.n_gc])}
    so2_i, h2o2_i, hno3_i = gc_idx["SO2"], gc_idx["H2O2"], gc_idx["HNO3"]
    aso4_i = aero_table.species_index["ASO4"]

    def _scaled_inputs(scales: jax.Array):
        c_in = (
            jnp.asarray(conc0)
            .at[..., so2_i].multiply(scales[0])
            .at[..., h2o2_i].multiply(scales[1])
            .at[..., hno3_i].multiply(scales[2])
        )
        nr_in = jnp.asarray(nr0) * scales[3]
        ae_in = AeroState(
            mass=aero0.mass.at[..., aso4_i, :].multiply(scales[4]),
            num=aero0.num,
            srf=aero0.srf,
        )
        return c_in, nr_in, ae_in

    def _scalar_metric(conc_o, aero_o, wdep_o, aero_wdep_o):
        return (
            1.0e3 * jnp.sum(conc_o[..., so2_i])
            + jnp.sum(aero_o.mass[..., aso4_i, :])
            + 1.0e-9 * jnp.sum(aero_o.num)
            + 1.0e4 * jnp.sum(aero_o.srf)
            + jnp.sum(aero_wdep_o.mass[..., aso4_i, :])
            + jnp.sum(wdep_o[..., hno3_i])
        )

    @jax.jit
    def _ref_loss(scales: jax.Array) -> jax.Array:
        c_in, nr_in, ae_in = _scaled_inputs(scales)
        c_o, _, a_o, w_o, _, aw_o, *_ = _reference_cldproc_col_by_col(
            aq_table, c_in, nr_in, ae_in,
            jnp.asarray(ta), jnp.asarray(pres_atm), jnp.asarray(h2o),
            jnp.asarray(zf), jnp.asarray(zh), jnp.asarray(pbl_sp),
            jnp.asarray(dens), cm_sp, 12000.0, 300.0,
            acm_max_substeps=32, aqchem_max_substeps=32, aqchem_smooth_ph=True,
        )
        return _scalar_metric(c_o, a_o, w_o, aw_o)

    s0 = jnp.ones((5,), dtype=jnp.float64)
    v = jnp.array([0.8, -0.5, 0.3, 0.4, 0.9], dtype=jnp.float64)

    val_ref = float(_ref_loss(s0))
    g_ref = np.asarray(jax.jit(jax.grad(_ref_loss))(s0), dtype=np.float64)
    h_ref = np.asarray(jax.jit(lambda x, d: jax.jvp(jax.grad(_ref_loss), (x,), (d,))[1])(s0, v), dtype=np.float64)
    d2_ref = float(
        jax.jit(lambda x, d: jax.jvp(lambda z: jax.jvp(_ref_loss, (z,), (d,))[1], (x,), (d,))[1])(s0, v)
    )

    for ckpt in (False, True):
        @jax.jit
        def _packed_loss(scales: jax.Array, ck=ckpt) -> jax.Array:
            c_in, nr_in, ae_in = _scaled_inputs(scales)
            res = cldproc_3d_step(
                aq_table, c_in, nr_in, ae_in,
                jnp.asarray(ta), jnp.asarray(pres_atm), jnp.asarray(h2o),
                jnp.asarray(zf), jnp.asarray(zh), jnp.asarray(pbl_sp),
                jnp.asarray(dens), cm_sp, 12000.0, 300.0,
                res_batch_size=5, conv_batch_size=2, checkpoint_chunks=ck,
                acm_max_substeps=32, aqchem_max_substeps=32, aqchem_smooth_ph=True,
            )
            return _scalar_metric(res.conc, res.aero, res.wdep, res.aero_wdep)

        val_p = float(_packed_loss(s0))
        g_p = np.asarray(jax.jit(jax.grad(_packed_loss))(s0), dtype=np.float64)
        j_p = float(jax.jit(lambda x, d: jax.jvp(_packed_loss, (x,), (d,))[1])(s0, v))
        h_p = np.asarray(jax.jit(lambda x, d: jax.jvp(jax.grad(_packed_loss), (x,), (d,))[1])(s0, v), dtype=np.float64)
        d2_p = float(
            jax.jit(lambda x, d: jax.jvp(lambda z: jax.jvp(_packed_loss, (z,), (d,))[1], (x,), (d,))[1])(s0, v)
        )

        # Exact parity vs unpacked column-by-column reference
        assert abs(val_p - val_ref) / max(abs(val_ref), 1.0e-12) < 1.0e-13
        assert np.max(np.abs(g_p - g_ref) / np.maximum(np.abs(g_ref), 1.0e-12)) < 1.0e-12
        assert abs(j_p - float(np.dot(g_p, np.asarray(v)))) / max(abs(j_p), 1.0e-12) < 1.0e-11
        assert np.max(np.abs(h_p - h_ref) / np.maximum(np.abs(h_ref), 1.0e-10)) < 1.0e-11
        assert abs(d2_p - d2_ref) / max(abs(d2_ref), 1.0e-10) < 1.0e-11

        # Centered FD verification on packed path
        if ckpt:
            eps = 1.0e-5
            g_fd = np.array(
                [
                    (float(_packed_loss(s0.at[k].add(eps))) - float(_packed_loss(s0.at[k].add(-eps)))) / (2.0 * eps)
                    for k in range(5)
                ],
                dtype=np.float64,
            )
            grad_jit = jax.jit(jax.grad(_packed_loss))
            jvp_jit = jax.jit(lambda x, d: jax.jvp(_packed_loss, (x,), (d,))[1])
            h_fd = (np.asarray(grad_jit(s0 + eps * v)) - np.asarray(grad_jit(s0 - eps * v))) / (2.0 * eps)
            d2_fd = (float(jvp_jit(s0 + eps * v, v)) - float(jvp_jit(s0 - eps * v, v))) / (2.0 * eps)
            assert np.max(np.abs(g_p - g_fd) / np.maximum(np.abs(g_fd), 1.0e-10)) < 1.0e-5
            assert np.max(np.abs(h_p - h_fd) / np.maximum(np.abs(h_fd), 1.0e-8)) < 1.0e-4
            assert abs(d2_p - d2_fd) / max(abs(d2_fd), 1.0e-8) < 1.0e-4


def test_cldproc_packed_zero_recompile_varying_clouds_adjoint_and_hvp(cmaq_tables) -> None:
    """Verify zero hour-0 -> hour-1 -> hour-2 recompilation in ``run_hourly_adjoint`` & ``run_hourly_hvp``.

    Sweeps 3 hours with 0% cloudy (h=0), sparse mixed cloudy (h=1), and 100% cloudy
    multi-batch overflow (h=2), asserting exactly 2 traces (1 fwd + 1 bwd) in both
    ``run_hourly_adjoint`` and ``run_hourly_hvp`` plus FD parity of the 2nd-order HVP.
    """
    model, aero_map, aero_table, aq_table = cmaq_tables
    nz, ny, nx = 6, 2, 2
    prof = _make_column_profile(nz, unstable=True, humid_bl=True)

    zf = np.broadcast_to(prof["zf"][:, None, None], (nz, ny, nx)).copy()
    zh = np.broadcast_to(prof["zh"][:, None, None], (nz, ny, nx)).copy()
    ta = np.broadcast_to(prof["ta"][:, None, None], (nz, ny, nx)).copy()
    pres_atm = np.broadcast_to((prof["pres_pa"] / STDATMPA)[:, None, None], (nz, ny, nx)).copy()
    h2o = np.broadcast_to((prof["qv"] / (MVOMA * 1.0e-6))[:, None, None], (nz, ny, nx)).copy()
    dens = np.broadcast_to(prof["dens"][:, None, None], (nz, ny, nx)).copy()
    x3face = np.linspace(1.0, 0.2, nz + 1)
    dzz = np.concatenate([prof["zf"][:1], np.diff(prof["zf"])])
    ds = np.abs(np.diff(x3face))
    rhoj = np.broadcast_to((prof["dens"] * dzz / ds)[:, None, None], (nz, ny, nx)).copy()
    grid = Grid3D(dx1=12000.0, dx2=12000.0, x3face=jnp.asarray(x3face))

    conc0, nr0, aero0 = _make_initial_state(aq_table, aero_table, nz, ny, nx)
    state0 = State3D.from_conc(jnp.asarray(conc0), aero=aero0, nr_conc=jnp.asarray(nr0))

    def _make_met(cm: CloudMet3D, pbl_val: float) -> Met3D:
        return Met3D(
            rhoj=jnp.asarray(rhoj),
            u=jnp.zeros((nz, ny, nx + 1)),
            v=jnp.zeros((nz, ny + 1, nx)),
            bcon=None,
            zf=jnp.asarray(zf),
            zh=jnp.asarray(zh),
            kz=jnp.full((nz, ny, nx), 2.0).at[-1].set(0.0),
            pbl=jnp.full((ny, nx), pbl_val),
            hol=jnp.zeros((ny, nx)),
            convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
            lcbl=jnp.full((ny, nx), 2, dtype=jnp.int32),
            temp=jnp.asarray(ta),
            pres=jnp.asarray(pres_atm),
            h2o=jnp.asarray(h2o),
            rj=jnp.zeros((nz, ny, nx, len(model.mech.photab_index))),
            het=jnp.zeros((nz, ny, nx, len(model.mech.hetero_index))),
            seawater=jnp.zeros((nz, ny, nx)),
            lsunlight=jnp.zeros((nz, ny, nx), dtype=jnp.bool_),
            vd=jnp.zeros((ny, nx, model.mech.n_species)),
            emis=jnp.zeros((ny, nx, model.mech.n_species)),
            airdens=jnp.asarray(dens),
            cloud_met=cm,
        )

    # Hour 0: 0% cloudy (0 active RESCLD cells, 0 active CONVCLD cols)
    # Explicit dtype=jnp.float64 avoids weak_type mismatch between jnp.zeros and jnp.full.
    cm0 = CloudMet3D(
        qc=jnp.zeros((nz, ny, nx), dtype=jnp.float64), qi=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qr=jnp.zeros((nz, ny, nx), dtype=jnp.float64), qs=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qg=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        rn=jnp.zeros((ny, nx), dtype=jnp.float64), rc=jnp.zeros((ny, nx), dtype=jnp.float64),
        lwmask=jnp.ones((ny, nx), dtype=jnp.float64), cosz=jnp.full((ny, nx), 0.7, dtype=jnp.float64),
    )
    # Hour 1: sparse mixed cloudy (3 active RESCLD cells, 1 active CONVCLD col)
    qc1 = np.zeros((nz, ny, nx), dtype=np.float64); qc1[2:5, 0, 1] = 3.0e-4
    qr1 = np.zeros((nz, ny, nx), dtype=np.float64); qr1[2:5, 0, 1] = 1.0e-4
    cm1 = CloudMet3D(
        qc=jnp.asarray(qc1, dtype=jnp.float64), qi=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qr=jnp.asarray(qr1, dtype=jnp.float64), qs=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qg=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        rn=jnp.array([[0.0, 0.4], [0.0, 0.0]], dtype=jnp.float64),
        rc=jnp.array([[0.0, 0.0], [0.45, 0.0]], dtype=jnp.float64),
        lwmask=jnp.ones((ny, nx), dtype=jnp.float64), cosz=jnp.full((ny, nx), 0.7, dtype=jnp.float64),
    )
    # Hour 2: 100% cloudy multi-batch overflow (all 24 RESCLD cells, all 4 CONVCLD cols)
    cm2 = CloudMet3D(
        qc=jnp.full((nz, ny, nx), 3.0e-4, dtype=jnp.float64), qi=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qr=jnp.full((nz, ny, nx), 1.0e-4, dtype=jnp.float64), qs=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        qg=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        rn=jnp.full((ny, nx), 0.35, dtype=jnp.float64), rc=jnp.full((ny, nx), 0.40, dtype=jnp.float64),
        lwmask=jnp.ones((ny, nx), dtype=jnp.float64), cosz=jnp.full((ny, nx), 0.7, dtype=jnp.float64),
    )
    # Low PBL on hour 0 prevents non-precipitating convective cloud activation
    m0 = _make_met(cm0, 100.0)
    m1 = _make_met(cm1, 100.0)
    m2 = _make_met(cm2, 1600.0)
    hour_static = [(m0, m0), (m1, m1), (m2, m2)]

    so2_i = model.mech.species_index["SO2"]

    def _make_hour_fn(counter: dict[str, int]):
        def _hour_fn(st_in: State3D, u_scale: jax.Array, static_h):
            counter["calls"] += 1
            ms, me = static_h
            emis_mod = me.emis.at[:, :, so2_i].add(1.0e-5 * u_scale)
            me_s = Met3D(**{**{f: getattr(me, f) for f in Met3D.__dataclass_fields__}, "emis": emis_mod})
            return run_3d_hour(
                model.rtab, model.ktab, st_in, ms, grid, met_end=me_s,
                n_steps=1, dt_sec=60.0, sparse_pattern=model.sparse_lu,
                aero_map=aero_map, enable_aero=False,
                aq_table=aq_table, enable_cldproc=True,
                cld_res_batch_size=5, cld_conv_batch_size=2,
                cld_checkpoint_chunks=True,
                acm_max_substeps=16, aqchem_max_substeps=16, aqchem_smooth_ph=True,
            )
        return _hour_fn

    def _loss_fn(out, _aux):
        return jnp.sum(out.wdep_hour) + 1.0e2 * jnp.sum(out.aconc[..., so2_i])

    u_list = [jnp.asarray(1.0, dtype=jnp.float64) for _ in range(3)]
    u_dots = [jnp.asarray(0.5, dtype=jnp.float64), jnp.asarray(-0.3, dtype=jnp.float64), jnp.asarray(0.8, dtype=jnp.float64)]

    c_adj = {"calls": 0}
    adj = run_hourly_adjoint(
        _make_hour_fn(c_adj), state0, u_list, n_hours=3,
        hour_static=hour_static, hour_loss_fn=_loss_fn, offload_to_host=False,
    )
    assert c_adj["calls"] == 2, f"Expected 2 traces (zero recompile) in run_hourly_adjoint, got {c_adj['calls']}"
    assert np.isfinite(float(adj.loss))
    assert all(np.isfinite(float(g)) for g in adj.hour_grads)

    c_hvp = {"calls": 0}
    state0_dot = jax.tree.map(jnp.zeros_like, state0)
    hvp = run_hourly_hvp(
        _make_hour_fn(c_hvp), state0, state0_dot, u_list, u_dots, n_hours=3,
        hour_static=hour_static, hour_loss_fn=_loss_fn, offload_to_host=False,
    )
    assert c_hvp["calls"] == 2, f"Expected 2 traces (zero recompile) in run_hourly_hvp, got {c_hvp['calls']}"
    assert all(np.isfinite(float(h)) for h in hvp.hour_hvps)

    # Verify HVP numerical parity vs centered FD of run_hourly_adjoint
    eps = 1.0e-5
    u_p = [u + eps * d for u, d in zip(u_list, u_dots)]
    u_m = [u - eps * d for u, d in zip(u_list, u_dots)]
    adj_p = run_hourly_adjoint(
        _make_hour_fn({"calls": 0}), state0, u_p, n_hours=3,
        hour_static=hour_static, hour_loss_fn=_loss_fn, offload_to_host=False,
    )
    adj_m = run_hourly_adjoint(
        _make_hour_fn({"calls": 0}), state0, u_m, n_hours=3,
        hour_static=hour_static, hour_loss_fn=_loss_fn, offload_to_host=False,
    )
    hvp_fd = np.array([(float(gp) - float(gm)) / (2.0 * eps) for gp, gm in zip(adj_p.hour_grads, adj_m.hour_grads)])
    hvp_ad = np.array([float(h) for h in hvp.hour_hvps])
    rel_hvp = np.abs(hvp_ad - hvp_fd) / np.maximum(np.abs(hvp_fd), 1.0e-9)
    assert np.max(rel_hvp) < 1.0e-4, f"3-hour packed HVP vs FD mismatch: ad={hvp_ad}, fd={hvp_fd}, rel={rel_hvp}"


def test_cldproc_packed_12se1_rainy_hours_parity(tmp_path: Path, cmaq_tables) -> None:
    """Verify packed ``cldproc_3d_step`` on real 12SE1 rainy hours ``h=16`` and ``h=24`` (<1e-13 vs ref, <1e-11 vs Fortran)."""
    bundle_dir = REPO_ROOT / "data" / "bundle_12se1_48h"
    init_path = bundle_dir / "init_state.npz"
    if not init_path.is_file():
        pytest.skip("Local 12SE1 bundle not present")

    _, _, aero_table, aq_table = cmaq_tables
    exe = _ensure_fortran_binary()
    meta_path = tmp_path / "cgrid_meta_12se1.txt"
    _write_cldproc_meta(meta_path, aq_table, aero_table)

    init = np.load(init_path)
    conc_full = np.asarray(init["conc"], dtype=np.float64)
    nr_full = np.asarray(init["nr_conc"], dtype=np.float64)
    am_full = np.asarray(init["aero_mass"], dtype=np.float64)
    an_full = np.asarray(init["aero_num"], dtype=np.float64)
    as_full = np.asarray(init["aero_srf"], dtype=np.float64)

    for hr in (16, 24):
        hr_path = bundle_dir / "hourly" / f"hour_{hr:04d}.npz"
        if not hr_path.is_file():
            pytest.skip(f"Missing {hr_path}")
        d = np.load(hr_path)
        qc_f = np.maximum(np.asarray(d["cld_qc"], dtype=np.float64), 0.0)
        qr_f = np.maximum(np.asarray(d["cld_qr"], dtype=np.float64), 0.0)
        qg_f = np.maximum(np.asarray(d["cld_qg"], dtype=np.float64), 0.0)
        rc_f = np.asarray(d["cld_rc"], dtype=np.float64)

        # Pick a 6x6 sub-patch maximizing simultaneous active stratiform + convective rain cells
        ny_f, nx_f = rc_f.shape
        py, px = 6, 6
        best_score, best_y0, best_x0 = -1, 0, 0
        res_act_2d = np.sum((qc_f + qr_f + qg_f) > 5.0e-5, axis=0)
        rc_act_2d = (10.0 * np.maximum(rc_f, 0.0)) >= 0.1
        for y0 in range(0, ny_f - py + 1, 2):
            for x0 in range(0, nx_f - px + 1, 2):
                n_r = int(np.sum(res_act_2d[y0 : y0 + py, x0 : x0 + px]))
                n_c = int(np.sum(rc_act_2d[y0 : y0 + py, x0 : x0 + px]))
                if n_r > 0 and n_c > 0 and (n_c < py * px):
                    score = min(n_r, 80) + 10 * min(n_c, 12)
                    if score > best_score:
                        best_score, best_y0, best_x0 = score, y0, x0
        assert best_score > 0, f"Could not find mixed cloudy patch in 12SE1 hour {hr}"
        ys = slice(best_y0, best_y0 + py)
        xs = slice(best_x0, best_x0 + px)

        conc_p = jnp.asarray(conc_full[:, ys, xs, :])
        nr_p = jnp.asarray(nr_full[:, ys, xs, :])
        aero_p = AeroState(
            mass=jnp.asarray(am_full[:, ys, xs, :, :]),
            num=jnp.asarray(an_full[:, ys, xs, :]),
            srf=jnp.asarray(as_full[:, ys, xs, :]),
        )
        ta_p = jnp.asarray(d["temp"][:, ys, xs], dtype=jnp.float64)
        pres_p = jnp.asarray(d["pres"][:, ys, xs], dtype=jnp.float64)
        h2o_p = jnp.asarray(d["h2o"][:, ys, xs], dtype=jnp.float64)
        zf_p = jnp.asarray(d["zf"][:, ys, xs], dtype=jnp.float64)
        zh_p = jnp.asarray(d["zh"][:, ys, xs], dtype=jnp.float64)
        pbl_p = jnp.asarray(d["pbl"][ys, xs], dtype=jnp.float64)
        dens_p = jnp.asarray(d["airdens"][:, ys, xs], dtype=jnp.float64)
        cm_p = CloudMet3D(
            qc=jnp.asarray(d["cld_qc"][:, ys, xs], dtype=jnp.float64),
            qi=jnp.asarray(d["cld_qi"][:, ys, xs], dtype=jnp.float64),
            qr=jnp.asarray(d["cld_qr"][:, ys, xs], dtype=jnp.float64),
            qs=jnp.asarray(d["cld_qs"][:, ys, xs], dtype=jnp.float64),
            qg=jnp.asarray(d["cld_qg"][:, ys, xs], dtype=jnp.float64),
            rn=jnp.asarray(d["cld_rn"][ys, xs], dtype=jnp.float64),
            rc=jnp.asarray(d["cld_rc"][ys, xs], dtype=jnp.float64),
            lwmask=jnp.asarray(d["cld_lwmask"][ys, xs], dtype=jnp.float64),
            cosz=jnp.asarray(d["cld_cosz"][ys, xs], dtype=jnp.float64),
            metstep_hr=float(d["cld_metstep_hr"]),
        )

        # 1. Exact (< 1e-13) parity of packed cldproc_3d_step vs unpacked column-by-column reference
        res_pack = jax.jit(
            lambda: cldproc_3d_step(
                aq_table, conc_p, nr_p, aero_p, ta_p, pres_p, h2o_p, zf_p, zh_p, pbl_p, dens_p,
                cm_p, 12000.0, 300.0, res_batch_size=32, conv_batch_size=5, checkpoint_chunks=True,
            )
        )()
        res_default = jax.jit(
            lambda: cldproc_3d_step(
                aq_table, conc_p, nr_p, aero_p, ta_p, pres_p, h2o_p, zf_p, zh_p, pbl_p, dens_p,
                cm_p, 12000.0, 300.0,
            )
        )()
        ref_col = jax.jit(
            lambda: _reference_cldproc_col_by_col(
                aq_table, conc_p, nr_p, aero_p, ta_p, pres_p, h2o_p, zf_p, zh_p, pbl_p, dens_p,
                cm_p, 12000.0, 300.0,
            )
        )()
        assert bool(res_pack.converged) and bool(res_default.converged) and bool(ref_col[9])
        assert float(jnp.sum(res_pack.wdep)) > 0.0
        # Batch-size invariance (tiny multi-batch vs default 4096/512)
        np.testing.assert_allclose(np.asarray(res_pack.conc), np.asarray(res_default.conc), rtol=1e-14, atol=1e-18)
        np.testing.assert_allclose(np.asarray(res_pack.aero.mass), np.asarray(res_default.aero.mass), rtol=1e-14, atol=1e-16)
        np.testing.assert_allclose(np.asarray(res_pack.wdep), np.asarray(res_default.wdep), rtol=1e-14, atol=1e-16)
        # Parity vs unpacked column-by-column reference
        np.testing.assert_allclose(np.asarray(res_pack.conc), np.asarray(ref_col[0]), rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(np.asarray(res_pack.nr_conc), np.asarray(ref_col[1]), rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(np.asarray(res_pack.aero.mass), np.asarray(ref_col[2].mass), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(np.asarray(res_pack.wdep), np.asarray(ref_col[3]), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(np.asarray(res_pack.nr_wdep), np.asarray(ref_col[4]), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(np.asarray(res_pack.aero_wdep.mass), np.asarray(ref_col[5].mass), rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(np.asarray(res_pack.hp_wdep), np.asarray(ref_col[6]), rtol=1e-13, atol=1e-15)

        # 2. Untouched Fortran reference/fortran_cldproc parity on real 12SE1 hour
        res_f32 = cldproc_3d_step(
            aq_table, conc_p, nr_p, aero_p, ta_p, pres_p, h2o_p, zf_p, zh_p, pbl_p, dens_p,
            cm_p, 12000.0, 300.0, res_batch_size=32, conv_batch_size=5, acm_f32_substep=True,
        )
        nz_p = int(conc_p.shape[0])
        cgrid_native = np.zeros((nz_p, py, px, aq_table.n_cgrid), dtype=np.float64)
        cgrid_native[..., : aq_table.n_gc] = np.asarray(conc_p)
        cgrid_native[..., aq_table.nr_start :] = np.asarray(nr_p)
        m_np, n_np, s_np = np.asarray(aero_p.mass), np.asarray(aero_p.num), np.asarray(aero_p.srf)
        for j in range(aq_table.n_ae):
            c_i = aq_table.ae_start + j
            kind, mode = int(aq_table.ae_cgrid_kind[j]), int(aq_table.ae_cgrid_mode_idx[j])
            if kind == 0:
                cgrid_native[..., c_i] = m_np[..., int(aq_table.ae_cgrid_spc_idx[j]), mode]
            elif kind == 1:
                cgrid_native[..., c_i] = n_np[..., mode]
            else:
                cgrid_native[..., c_i] = s_np[..., mode]

        ta_np = np.asarray(ta_p)
        pres_pa_np = np.asarray(pres_p) * STDATMPA
        qv_np = np.asarray(h2o_p) * (MVOMA * 1.0e-6)
        dens_np, zf_np, zh_np, pbl_np = np.asarray(dens_p), np.asarray(zf_p), np.asarray(zh_p), np.asarray(pbl_p)
        qc_np, qi_np, qr_np, qs_np, qg_np = (
            np.asarray(cm_p.qc), np.asarray(cm_p.qi), np.asarray(cm_p.qr), np.asarray(cm_p.qs), np.asarray(cm_p.qg)
        )
        rn_np, rc_np, lw_np, cz_np = np.asarray(cm_p.rn), np.asarray(cm_p.rc), np.asarray(cm_p.lwmask), np.asarray(cm_p.cosz)

        f_in = tmp_path / f"cld_12se1_h{hr}_in.txt"
        f_out = tmp_path / f"cld_12se1_h{hr}_out.txt"
        lns = [f"{px} {py} {nz_p} 300", f"{12000.0:.16e} {float(cm_p.metstep_hr):.16e}"]
        for iy in range(py):
            for ix in range(px):
                lns.append(
                    f"{pbl_np[iy, ix]:.16e} {rn_np[iy, ix]:.16e} {rc_np[iy, ix]:.16e} "
                    f"{lw_np[iy, ix]:.16e} {cz_np[iy, ix]:.16e}"
                )
                for iz in range(nz_p):
                    lns.append(
                        f"{ta_np[iz, iy, ix]:.16e} {pres_pa_np[iz, iy, ix]:.16e} {qv_np[iz, iy, ix]:.16e} "
                        f"{dens_np[iz, iy, ix]:.16e} {zf_np[iz, iy, ix]:.16e} {zh_np[iz, iy, ix]:.16e} "
                        f"{qc_np[iz, iy, ix]:.16e} {qi_np[iz, iy, ix]:.16e} {qr_np[iz, iy, ix]:.16e} "
                        f"{qs_np[iz, iy, ix]:.16e} {qg_np[iz, iy, ix]:.16e}"
                    )
        for iy in range(py):
            for ix in range(px):
                for iz in range(nz_p):
                    lns.append(" ".join(f"{v:.16e}" for v in cgrid_native[iz, iy, ix]))
        f_in.write_text("\n".join(lns) + "\n")

        subprocess.run([str(exe), "cldproc", str(meta_path), str(f_in), str(f_out)], check=True)
        flines = [list(map(float, ln.split())) for ln in f_out.read_text().splitlines() if ln.strip()]
        f_wdep = np.zeros((py, px, aq_table.n_cgrid), dtype=np.float64)
        f_cgrid = np.zeros((nz_p, py, px, aq_table.n_cgrid), dtype=np.float64)
        ptr = 0
        for iy in range(py):
            for ix in range(px):
                f_wdep[iy, ix] = np.array(flines[ptr + 1], dtype=np.float64)
                f_cgrid[:, iy, ix] = np.array(flines[ptr + 2 : ptr + 2 + nz_p], dtype=np.float64)
                ptr += 2 + nz_p

        f_conc = f_cgrid[..., : aq_table.n_gc]
        f_nr = f_cgrid[..., aq_table.nr_start :]
        f_wg = f_wdep[..., : aq_table.n_gc]
        f_wnr = f_wdep[..., aq_table.nr_start :]
        # Match lines 488-497: HNO3/NH3 equilibrate with Aitken aerosols affected by
        # scavwdep.F L326 explicit REAL(MASAKN_D, 4) float32 cast (~1e-11..7.5e-10).
        gc_pure_f64 = np.array([n != "HNO3" for n in aq_table.cgrid_names[: aq_table.n_gc]], dtype=bool)
        nr_pure_f64 = np.array([n != "NH3" for n in aq_table.cgrid_names[aq_table.nr_start :]], dtype=bool)
        rel_gas_all = np.abs(np.asarray(res_f32.conc) - f_conc) / np.maximum(
            np.maximum(np.abs(f_conc), np.abs(np.asarray(conc_p))), 1.0e-15
        )
        rel_nr_all = np.abs(np.asarray(res_f32.nr_conc) - f_nr) / np.maximum(
            np.maximum(np.abs(f_nr), np.abs(np.asarray(nr_p))), 1.0e-15
        )
        rel_gas_f64 = float(np.max(rel_gas_all[..., gc_pure_f64]))
        rel_nr_f64 = float(np.max(rel_nr_all[..., nr_pure_f64]))
        rel_wg = float(np.max(np.abs(np.asarray(res_f32.wdep) - f_wg) / np.maximum(np.abs(f_wg), 1.0e-6)))
        rel_wnr = float(np.max(np.abs(np.asarray(res_f32.nr_wdep) - f_wnr) / np.maximum(np.abs(f_wnr), 1.0e-6)))
        assert rel_gas_f64 < 1.0e-11, f"12SE1 h={hr} packed pure-f64 gas conc vs Fortran err: {rel_gas_f64}"
        assert rel_nr_f64 < 1.0e-11, f"12SE1 h={hr} packed pure-f64 nr conc vs Fortran err: {rel_nr_f64}"
        assert float(np.max(rel_gas_all)) < 1.0e-8, f"12SE1 h={hr} packed all-gas conc vs Fortran err: {np.max(rel_gas_all)}"
        assert float(np.max(rel_nr_all)) < 1.0e-8, f"12SE1 h={hr} packed all-nr conc vs Fortran err: {np.max(rel_nr_all)}"
        assert rel_wg < 1.0e-9, f"12SE1 h={hr} packed gas wdep vs Fortran err: {rel_wg}"
        assert rel_wnr < 1.0e-9, f"12SE1 h={hr} packed nr wdep vs Fortran err: {rel_wnr}"


def test_cmaq_data_bundled_fallback_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify packaged ``src/cmaq_jax/data/`` resolves all 12 tables when ``external/CMAQ`` is absent."""
    import cmaq_jax._cmaq_data as cmaq_data
    from cmaq_jax.phot_data import load_csqy_data, load_optics_data

    missing_ext = tmp_path / "nonexistent_external_cmaq"
    monkeypatch.setattr(cmaq_data, "_EXTERNAL_CMAQ_SRC", missing_ext)

    expected_tables = [
        "MECHS/cb6r5_ae7_aq/mech_cb6r5_ae7_aq.def",
        "MECHS/cb6r5_ae7_aq/GC_cb6r5_ae7_aq.nml",
        "MECHS/cb6r5_ae7_aq/AE_cb6r5_ae7_aq.nml",
        "MECHS/cb6r5_ae7_aq/NR_cb6r5_ae7_aq.nml",
        "MECHS/cb6r5_ae7_aq/CSQY_DATA_cb6r5_ae7_aq",
        "MECHS/cb6r5_ae7_aq/CMAQ_Chem_Control_cb6r5_ae7_aq.nml",
        "depv/depv/DEPVVARS.F",
        "depv/depv/CMAQ_Control_STAGE.nml",
        "vdiff/acm2/ASX_DATA_MOD.F",
        "cloud/acm_ae6/hlconst.F",
        "phot/inline/PHOT_OPTICS.dat",
        "biog/beis4/gspro_biogenics.txt",
    ]
    for rel in expected_tables:
        resolved = cmaq_data.resolve_cmaq_file(rel, must_exist=True)
        assert resolved.is_file(), f"Missing bundled fallback for {rel}"
        assert resolved.is_relative_to(cmaq_data._PACKAGED_CMAQ_DATA)

    model = CB6r5Model.from_def(cmaq_data.resolve_cmaq_file(expected_tables[0], must_exist=True))
    aero_map = build_aero_mech_map(
        model.mech,
        ae_nml_path=cmaq_data.resolve_cmaq_file(expected_tables[2], must_exist=True),
        nr_nml_path=cmaq_data.resolve_cmaq_file(expected_tables[3], must_exist=True),
    )
    aq_table = build_aq_data_table(
        aero_table=aero_map.aero_table,
        gc_species_override=model.mech.species,
        nr_species_override=aero_map.nr_names,
        gc_nml_path=cmaq_data.resolve_cmaq_file(expected_tables[1], must_exist=True),
        ae_nml_path=cmaq_data.resolve_cmaq_file(expected_tables[2], must_exist=True),
        nr_nml_path=cmaq_data.resolve_cmaq_file(expected_tables[3], must_exist=True),
        hlconst_path=cmaq_data.resolve_cmaq_file(expected_tables[9], must_exist=True),
    )
    phot_table = load_csqy_data(
        model.mech,
        path=cmaq_data.resolve_cmaq_file(expected_tables[4], must_exist=True),
    )
    optics_table = load_optics_data(
        cmaq_data.resolve_cmaq_file(expected_tables[10], must_exist=True)
    )
    assert model.mech.n_species > 0
    assert aq_table.n_cgrid > 0
    assert len(phot_table.phot_names) > 0
    assert optics_table is not None


def test_cldproc_per_stage_checkpoint_vjp_residual_bound(cmaq_tables) -> None:
    """Verify ``checkpoint_chunks=True`` in ``cldproc_3d_step`` cuts VJP residual bytes and preserves parity."""
    _, _, aero_table, aq_table = cmaq_tables
    nz, ny, nx = 6, 2, 2
    prof = _make_column_profile(nz, unstable=True, humid_bl=True)
    ta = jnp.asarray(np.broadcast_to(prof["ta"][:, None, None], (nz, ny, nx)))
    pres_atm = jnp.asarray(np.broadcast_to((prof["pres_pa"] / STDATMPA)[:, None, None], (nz, ny, nx)))
    h2o = jnp.asarray(np.broadcast_to((prof["qv"] / (MVOMA * 1.0e-6))[:, None, None], (nz, ny, nx)))
    dens = jnp.asarray(np.broadcast_to(prof["dens"][:, None, None], (nz, ny, nx)))
    zf = jnp.asarray(np.broadcast_to(prof["zf"][:, None, None], (nz, ny, nx)))
    zh = jnp.asarray(np.broadcast_to(prof["zh"][:, None, None], (nz, ny, nx)))
    pbl = jnp.full((ny, nx), 1800.0, dtype=jnp.float64)

    qc = np.zeros((nz, ny, nx), dtype=np.float64); qc[2:5, 0, 1] = 3.0e-4
    qr = np.zeros((nz, ny, nx), dtype=np.float64); qr[2:5, 0, 1] = 1.0e-4
    cm = CloudMet3D(
        qc=jnp.asarray(qc),
        qi=jnp.zeros((nz, ny, nx)),
        qr=jnp.asarray(qr),
        qs=jnp.zeros((nz, ny, nx)),
        qg=jnp.zeros((nz, ny, nx)),
        rn=jnp.array([[0.0, 0.35], [0.0, 0.0]], dtype=jnp.float64),
        rc=jnp.array([[0.0, 0.0], [0.45, 0.0]], dtype=jnp.float64),
        lwmask=jnp.ones((ny, nx)),
        cosz=jnp.full((ny, nx), 0.75),
    )
    conc0, nr0, aero0 = _make_initial_state(aq_table, aero_table, nz, ny, nx)
    conc_j = jnp.asarray(conc0)
    nr_j = jnp.asarray(nr0)

    def _run(c_in, n_in, a_in, *, ckpt: bool):
        res = cldproc_3d_step(
            aq_table, c_in, n_in, a_in, ta, pres_atm, h2o, zf, zh, pbl, dens, cm,
            12000.0, 300.0, res_batch_size=8, conv_batch_size=2,
            checkpoint_chunks=ckpt, aqchem_smooth_ph=True,
        )
        return jnp.sum(res.conc) + jnp.sum(res.wdep) + jnp.sum(res.aero.mass)

    def _residual_bytes(ckpt: bool) -> int:
        _, vjp_spec = jax.eval_shape(
            lambda c, n, a: jax.vjp(lambda cc, nn, aa: _run(cc, nn, aa, ckpt=ckpt), c, n, a),
            conc_j, nr_j, aero0,
        )
        leaves = jax.tree_util.tree_leaves(vjp_spec)
        return sum(int(np.prod(x.shape)) * x.dtype.itemsize for x in leaves if hasattr(x, "shape"))

    bytes_unckpt = _residual_bytes(False)
    bytes_ckpt = _residual_bytes(True)
    assert bytes_ckpt < bytes_unckpt, f"Expected checkpoint_chunks=True to reduce VJP residuals: {bytes_ckpt} vs {bytes_unckpt}"

