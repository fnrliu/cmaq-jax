"""Capture one column's full VDIFF inputs at a sync step and probe ACM2 / mass conservation.

Subcommands:
  capture  Replay one hour from a restart file and save the complete VDIFF state & met column
           (gas + NR + aero, kz, zf, zh, pbl, hol, convct, lcbl, rhoj, airdens, vd, emis
           including multi-layer aerosol emissions, packed VDIFF inputs/outputs, x3face, dt_sec)
           at --step and --col "j,i". Pass --legacy-interp to reproduce the pre-fix nearest-hour
           lcbl/convct interpolation bug.
  probe    Load a captured .npz, run standalone `vdiff_step` on that column (both with the
           captured lcbl/convct and with CMAQ-consistent LPBL(pbl, zf)), print ACM2 diagnostics
           (pbl vs zf[lcbl-2..lcbl-1], mdwn, mbarks, negative transition-matrix entries), and
           check per-species column-mass conservation (both exact Z-coord dzh and rhoJ*dsigma)
           for all aerosol channels and SO2.

Usage:
  python tools/ebi_diag/probe_vdiff_column.py capture --config CFG.yaml \
      --restart restart_hour_0012.npz --hour 12 --step 7 --col 54,65 \
      --out /content/out/ebi_diag/vdiff_col_step07.npz
  python tools/ebi_diag/probe_vdiff_column.py probe /content/out/ebi_diag/vdiff_col_step07.npz
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import cmaq_jax.driver_3d as d3  # noqa: E402
from cmaq_jax.aero import build_aero_mech_map  # noqa: E402
from cmaq_jax.box import CB6r5Model  # noqa: E402
from cmaq_jax.state import ColumnMet, ColumnState, unpack_transport_state  # noqa: E402
from cmaq_jax.vdiff import compute_vdiff_substeps, vdiff_step  # noqa: E402


def _cmd_capture(a: argparse.Namespace) -> int:
    j_col, i_col = (int(v) for v in a.col.split(","))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(a.config.read_text())
    run = dict(raw["run"])
    run.update(start_hour=a.hour, hours=1, output_dir=str(a.out.parent / "replay_vdiff_col"))
    run["restart"] = {"resume_from": str(a.restart)}
    adv = dict(run.get("advanced") or {})
    adv["chem_solver"] = "ros3"
    run["advanced"] = adv
    cfg_path = a.out.with_suffix(".yaml")
    cfg_path.write_text(yaml.safe_dump({"shared": raw.get("shared", {}), "run": run}, sort_keys=False))

    captured: dict[str, np.ndarray] = {}
    grid_box: dict[str, np.ndarray] = {}
    step_ctr = {"packed": 0, "vdiff": 0}

    orig_step_3d = d3.step_3d
    orig_vdiff = d3.vdiff_3d_step
    orig_packed = d3._vdiff_3d_packed
    orig_interp = d3._interp_met_3d

    def _legacy_interp(met_start, met_end, weight):
        out = orig_interp(met_start, met_end, weight)
        if met_end is None:
            return out
        w = jnp.asarray(weight, dtype=jnp.float64)
        lcbl_old = jnp.where(w < 0.5, jnp.asarray(met_start.lcbl), jnp.asarray(met_end.lcbl))
        convct_old = jnp.where(w < 0.5, jnp.asarray(met_start.convct), jnp.asarray(met_end.convct))
        from dataclasses import replace
        return replace(out, lcbl=lcbl_old, convct=convct_old)

    def _step_wrap(rtab, ktab, state, met, grid, dt_sec, *args, **kw):
        grid_box["x3face"] = np.asarray(grid.x3face, dtype=np.float64)
        return orig_step_3d(rtab, ktab, state, met, grid, dt_sec, *args, **kw)

    def _cb_vdiff_in(conc, nr_conc, has_nr, a_mass, a_num, a_srf,
                     kz, zf, zh, pbl, hol, convct, lcbl, rhoj, airdens, temp, pres, h2o,
                     vd, emis, ae_mass, ae_num, ae_srf, has_ae_emis, dt_sec):
        k = step_ctr["vdiff"]
        step_ctr["vdiff"] += 1
        if k != a.step:
            return
        captured.update(
            conc_in=np.asarray(conc)[:, j_col, i_col],
            nr_in=np.asarray(nr_conc)[:, j_col, i_col] if bool(has_nr) else np.array([]),
            aero_mass_in=np.asarray(a_mass)[:, j_col, i_col],
            aero_num_in=np.asarray(a_num)[:, j_col, i_col],
            aero_srf_in=np.asarray(a_srf)[:, j_col, i_col],
            kz=np.asarray(kz)[:, j_col, i_col],
            zf=np.asarray(zf)[:, j_col, i_col],
            zh=np.asarray(zh)[:, j_col, i_col],
            pbl=np.asarray(pbl)[j_col, i_col],
            hol=np.asarray(hol)[j_col, i_col],
            convct=np.asarray(convct)[j_col, i_col],
            lcbl=np.asarray(lcbl)[j_col, i_col],
            rhoj=np.asarray(rhoj)[:, j_col, i_col],
            airdens=np.asarray(airdens)[:, j_col, i_col],
            temp=np.asarray(temp)[:, j_col, i_col],
            pres=np.asarray(pres)[:, j_col, i_col],
            h2o=np.asarray(h2o)[:, j_col, i_col],
            gas_vd=np.asarray(vd)[j_col, i_col],
            gas_emis=(np.asarray(emis)[:, j_col, i_col] if np.asarray(emis).ndim == 4 else np.asarray(emis)[j_col, i_col]),
            dt_sec=np.asarray(dt_sec, dtype=np.float64),
        )
        if bool(has_ae_emis):
            am = np.asarray(ae_mass)
            captured.update(
                aero_emis_mass=am[:, j_col, i_col] if am.ndim == 5 else am[j_col, i_col],
                aero_emis_num=np.asarray(ae_num)[:, j_col, i_col] if am.ndim == 5 else np.asarray(ae_num)[j_col, i_col],
                aero_emis_srf=np.asarray(ae_srf)[:, j_col, i_col] if am.ndim == 5 else np.asarray(ae_srf)[j_col, i_col],
            )

    def _cb_packed(p_in, p_out, ddep_inc, vd_p, emis_p, bidi_p, has_bidi):
        k = step_ctr["packed"]
        step_ctr["packed"] += 1
        if k != a.step:
            return
        em = np.asarray(emis_p)
        captured.update(
            packed_in=np.asarray(p_in)[:, j_col, i_col],
            packed_out=np.asarray(p_out)[:, j_col, i_col],
            ddep_inc_raw=np.asarray(ddep_inc)[j_col, i_col],
            vd_packed=np.asarray(vd_p)[j_col, i_col],
            emis_packed=em[:, j_col, i_col] if em.ndim == 4 else em[j_col, i_col],
            bidi_packed=np.asarray(bidi_p)[j_col, i_col] if bool(has_bidi) else np.array([]),
        )

    def _vdiff_wrap(state, met, dt_sec, **kw):
        rho = d3._get_airdens_3d(met, dtype=jnp.float64)
        has_nr = state.nr_conc is not None
        has_ae = met.aero_emis is not None
        z = jnp.zeros((1,), dtype=jnp.float64)
        jax.debug.callback(
            _cb_vdiff_in,
            state.conc,
            state.nr_conc if has_nr else z,
            has_nr,
            state.aero.mass, state.aero.num, state.aero.srf,
            met.kz, met.zf, met.zh, met.pbl, met.hol, met.convct, met.lcbl,
            met.rhoj, rho, met.temp, met.pres, met.h2o, met.vd, met.emis,
            met.aero_emis.mass if has_ae else z,
            met.aero_emis.num if has_ae else z,
            met.aero_emis.srf if has_ae else z,
            has_ae,
            dt_sec,
        )
        return orig_vdiff(state, met, dt_sec, **kw)

    def _packed_wrap(conc, ddep, met, vd, emis, dt_sec, **kw):
        out_c, out_d = orig_packed(conc, ddep, met, vd, emis, dt_sec, **kw)
        bidi = kw.get("bidi_emis")
        jax.debug.callback(
            _cb_packed,
            conc, out_c, out_d, vd, emis,
            bidi if bidi is not None else jnp.zeros((1,), dtype=jnp.float64),
            bidi is not None,
        )
        return out_c, out_d

    if a.legacy_interp:
        d3._interp_met_3d = _legacy_interp
    d3.step_3d = _step_wrap
    d3.vdiff_3d_step = _vdiff_wrap
    d3._vdiff_3d_packed = _packed_wrap

    spec = importlib.util.spec_from_file_location("run_12se1_gpu", REPO / "scripts" / "run_12se1_gpu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main([str(cfg_path)])

    if "packed_in" not in captured:
        raise RuntimeError(f"Did not capture step {a.step} (seen {step_ctr['packed']} VDIFF calls).")
    captured["x3face"] = grid_box["x3face"]
    captured["hour"] = np.int64(a.hour)
    captured["step"] = np.int64(a.step)
    captured["row"] = np.int64(j_col)
    captured["col"] = np.int64(i_col)
    captured["legacy_interp"] = np.bool_(a.legacy_interp)
    np.savez(a.out, **captured)
    print(f"Saved VDIFF column snapshot to {a.out} (step={a.step}, col=({j_col},{i_col}))")
    return 0


def _diagnose_acm2(zf: np.ndarray, zh: np.ndarray, kz: np.ndarray, pbl: float, hol: float,
                   convct: bool, lcbl: int, dt_sec: float) -> dict[str, np.ndarray | float | int]:
    nz = zf.shape[0]
    dzh = np.concatenate([zf[:1], zf[1:] - zf[:-1]])
    dzhi = 1.0 / dzh
    dzfi = np.concatenate([1.0 / (zh[1:] - zh[:-1]), [1.0 / (zh[-1] - zh[-2])]])
    nlp, dts = compute_vdiff_substeps(zf, zh, kz, pbl, hol, convct, lcbl, dt_sec)
    nlp_i, dts_f = int(nlp), float(dts)
    delp = max(pbl - zf[0], 1e-12) if convct else 0.0
    fnl = 1.0 / (1.0 + ((0.40 / max(-hol, 1e-12)) ** 0.3333) / (0.72 * 0.40)) if convct else 0.0
    mbar = (kz[0] * dzfi[0] / delp) * fnl if convct else 0.0
    idx = np.arange(nz)
    in_cbl = convct & (idx < lcbl)
    in_cbl_above0 = convct & (idx >= 1) & (idx < lcbl)
    zf_prev = np.concatenate([[0.0], zf[:-1]])
    mdwn = np.where(in_cbl_above0, mbar * (pbl - zf_prev) * dzhi, 0.0)
    mbarks = np.where(in_cbl, mbar, 0.0)
    if convct and 1 <= lcbl <= nz:
        mbarks[lcbl - 1] = mdwn[lcbl - 1]
    return dict(dzh=dzh, nlp=nlp_i, dts=dts_f, fnl=fnl, mbar=mbar, mdwn=mdwn, mbarks=mbarks)


def _cmd_probe(a: argparse.Namespace) -> int:
    jax.config.update("jax_enable_x64", True)
    d = np.load(a.snapshot)
    mech = CB6r5Model.from_mechanism(a.mech).mech
    amap = build_aero_mech_map(mech, mech_name=a.mech)
    tab = amap.aero_table
    n_spc = mech.n_species
    n_nr = int(d["nr_in"].shape[-1]) if d["nr_in"].size else 0
    n_aerospc = tab.n_aerospc
    aero_offset = n_spc + n_nr
    so2_idx = mech.species_index["SO2"]
    spc_names = list(tab.species)
    watch_aero = {s: spc_names.index(s) for s in ("APOC", "APNCOM", "ASO4")}

    zf = np.asarray(d["zf"], dtype=np.float64)
    zh = np.asarray(d["zh"], dtype=np.float64)
    kz = np.asarray(d["kz"], dtype=np.float64)
    pbl = float(d["pbl"])
    hol = float(d["hol"])
    convct = bool(d["convct"])
    lcbl = int(d["lcbl"])
    rho = np.asarray(d["airdens"], dtype=np.float64)
    rhoj = np.asarray(d["rhoj"], dtype=np.float64)
    ds = np.abs(np.diff(np.asarray(d["x3face"], dtype=np.float64)))
    dt_sec = float(d["dt_sec"])
    nz = zf.shape[0]
    dzh = np.concatenate([zf[:1], zf[1:] - zf[:-1]])

    packed_in = np.asarray(d["packed_in"], dtype=np.float64)
    packed_out_3d = np.asarray(d["packed_out"], dtype=np.float64)
    vd_packed = np.asarray(d["vd_packed"], dtype=np.float64)
    emis_packed = np.asarray(d["emis_packed"], dtype=np.float64)
    bidi = np.asarray(d["bidi_packed"], dtype=np.float64) if d["bidi_packed"].size else None

    above = pbl < zf
    lcbl_cmaq = int(np.clip(int(np.argmax(above)) + 1 if np.any(above) else nz - 1, 1, nz - 1))

    print(f"Snapshot: hour={int(d['hour'])}, step={int(d['step'])}, col=({int(d['row'])},{int(d['col'])}), dt={dt_sec}s")
    print(f"  convct={convct}, hol={hol:.4g}, pbl={pbl:.2f} m, captured lcbl={lcbl}, CMAQ LPBL(pbl,zf)={lcbl_cmaq}")
    if lcbl >= 2:
        print(f"  zf[lcbl-2]={zf[lcbl - 2]:.2f} m, zf[lcbl-1]={zf[lcbl - 1]:.2f} m -> pbl - zf[lcbl-2] = {pbl - zf[lcbl - 2]:+.2f} m")
    print(f"  emis_packed shape={emis_packed.shape}, min={emis_packed.min():.3g}, max={emis_packed.max():.3g}")
    print(f"  packed_in min={packed_in.min():.3g}")

    for label, lcbl_use in [("captured lcbl", lcbl), ("CMAQ LPBL(pbl,zf)", lcbl_cmaq)]:
        diag = _diagnose_acm2(zf, zh, kz, pbl, hol, convct, lcbl_use, dt_sec)
        met_col = ColumnMet(
            zf=jnp.asarray(zf), zh=jnp.asarray(zh), kz=jnp.asarray(kz),
            pbl=jnp.asarray(pbl), hol=jnp.asarray(hol),
            convct=jnp.asarray(convct, dtype=jnp.bool_),
            lcbl=jnp.asarray(lcbl_use, dtype=jnp.int32),
            temp=jnp.asarray(d["temp"], dtype=jnp.float64),
            pres=jnp.asarray(d["pres"], dtype=jnp.float64),
            h2o=jnp.asarray(d["h2o"], dtype=jnp.float64),
            rj=jnp.zeros((nz, 1)), het=jnp.zeros((nz, 1)),
            seawater=jnp.zeros((nz,)), lsunlight=jnp.ones((nz,), dtype=jnp.bool_),
            vd=jnp.asarray(vd_packed), emis=jnp.asarray(emis_packed),
        )
        out = vdiff_step(
            ColumnState(conc=jnp.asarray(packed_in), ddep=jnp.zeros((packed_in.shape[-1],))),
            met_col,
            dt_sec,
            bidi_emis=jnp.asarray(bidi) if bidi is not None else None,
        )
        p_out = np.asarray(out.conc)
        ddep_raw = np.asarray(out.ddep)
        _, _, aero_in = unpack_transport_state(
            jnp.asarray(packed_in), jnp.asarray(rho),
            n_spc=n_spc, n_nr=n_nr, n_aerospc=n_aerospc, has_nr=n_nr > 0, has_aero=True,
        )
        _, _, aero_out = unpack_transport_state(
            jnp.asarray(p_out), jnp.asarray(rho),
            n_spc=n_spc, n_nr=n_nr, n_aerospc=n_aerospc, has_nr=n_nr > 0, has_aero=True,
        )
        m_in = np.asarray(aero_in.mass)[..., 1]
        m_out = np.asarray(aero_out.mass)[..., 1]
        print(f"\n=== {label} (lcbl={lcbl_use}, NLP={diag['nlp']}, dts={diag['dts']:.2f}s) ===")
        neg_mdwn = np.where(diag["mdwn"] < 0)[0]
        print(f"  negative mdwn layers: {neg_mdwn.tolist()}" + (f" (min mdwn={diag['mdwn'].min():.4e} s^-1)" if neg_mdwn.size else " (none)"))
        if label == "captured lcbl":
            diff_3d = float(np.max(np.abs(p_out[:, aero_offset:] - packed_out_3d[:, aero_offset:])))
            print(f"  max |vdiff_step - vdiff_3d_step| on aero channels: {diff_3d:.3e}")
        print(f"  negative J-mode aerosol cells: {int((m_out < 0).sum())}, min={m_out.min():.4g} ug/m3")
        k_show = min(max(lcbl - 1, 0), nz - 1)
        print(f"  layer k={k_show} (0-based) J-mode [ug/m3]:")
        for name, ix in watch_aero.items():
            print(f"    {name:6s}: {m_in[k_show, ix]:10.5g} -> {m_out[k_show, ix]:10.5g}  (delta {m_out[k_show, ix] - m_in[k_show, ix]:+10.5g}; sfc k=0: {m_in[0, ix]:.4g})")

        # Column-mass conservation checks: (1) exact Z-coord dzh budget, (2) rhoJ * dsigma budget
        emis_full = np.zeros_like(packed_in)
        if emis_packed.ndim == 1:
            emis_full[0] = emis_packed
        else:
            n_ap = min(emis_packed.shape[0], nz - 1)
            emis_full[:n_ap] = emis_packed[:n_ap]
        before_dzh = (packed_in * dzh[:, None]).sum(axis=0)
        emis_dzh = (emis_full * dzh[:, None]).sum(axis=0) * dt_sec
        after_dzh = (p_out * dzh[:, None]).sum(axis=0)
        res_dzh = after_dzh - (before_dzh + emis_dzh - ddep_raw)

        w_mass = rhoj * ds  # [kg m^-2]
        before_rj = (packed_in * w_mass[:, None]).sum(axis=0)
        emis_rj = (emis_full * w_mass[:, None]).sum(axis=0) * dt_sec
        ddep_rj = ddep_raw * rho[0]
        after_rj = (p_out * w_mass[:, None]).sum(axis=0)
        res_rj = after_rj - (before_rj + emis_rj - ddep_rj)

        print("  Column conservation (rel err = (after - (before + emis*dt - ddep)) / max(|before|,1e-30)):")
        checks = [("SO2", so2_idx)] + [(f"{s}J", aero_offset + ix * 3 + 1) for s, ix in watch_aero.items()]
        for cname, ch in checks:
            rd = res_dzh[ch] / max(abs(before_dzh[ch]), 1e-30)
            rr = res_rj[ch] / max(abs(before_rj[ch]), 1e-30)
            print(f"    {cname:8s}: dzh rel_err={rd:+.3e}  |  rhoJ*dsigma rel_err={rr:+.3e}")
        ae_rel_dzh = np.abs(res_dzh[aero_offset:]) / np.maximum(np.abs(before_dzh[aero_offset:]), 1e-30)
        ae_rel_rj = np.abs(res_rj[aero_offset:]) / np.maximum(np.abs(before_rj[aero_offset:]), 1e-30)
        print(f"    all aero channels max |rel_err|: dzh={ae_rel_dzh.max():.3e}  |  rhoJ*dsigma={ae_rel_rj.max():.3e}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("capture", help="Capture one column's VDIFF inputs at --step.")
    pc.add_argument("--config", type=Path, required=True)
    pc.add_argument("--restart", type=Path, required=True)
    pc.add_argument("--hour", type=int, required=True)
    pc.add_argument("--step", type=int, default=7)
    pc.add_argument("--col", default="54,65", help="row,col (0-based)")
    pc.add_argument("--legacy-interp", action="store_true", help="Reproduce pre-fix nearest-hour lcbl/convct.")
    pc.add_argument("--out", type=Path, required=True)

    pp = sub.add_parser("probe", help="Reproduce VDIFF on a captured column and check conservation.")
    pp.add_argument("snapshot", type=Path)
    pp.add_argument("--mech", default="cb6r5_ae7_aq")

    a = p.parse_args()
    return _cmd_capture(a) if a.cmd == "capture" else _cmd_probe(a)


if __name__ == "__main__":
    raise SystemExit(main())
