"""Recompute heterogeneous rates in a captured window and print what drives the SO2 rates in chosen cells.

Inputs: the window file from capture_khetero_inputs.py and, optionally, the chem-input and EBI
scan files of the same step (to check the recomputed rates against what the chemistry used and
to pick the worst halving cell and a non-halving neighbour).

Usage:
  python tools/ebi_diag/probe_hetchem.py /content/out/ebi_diag/khetero_step08.npz \
      --chem /content/out/ebi_diag/chem_inputs_step08.npz --scan /content/out/ebi_diag/chem_inputs_step08_ebi_scan.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import cmaq_jax.hetchem as hc  # noqa: E402
from cmaq_jax.aero import build_aero_mech_map, compute_khetero_3d  # noqa: E402
from cmaq_jax.aero_data import AeroState  # noqa: E402
from cmaq_jax.box import CB6r5Model  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("window", type=Path)
    p.add_argument("--chem", type=Path, help="chem_inputs_stepNN.npz of the same step")
    p.add_argument("--scan", type=Path, help="chem_inputs_stepNN_ebi_scan.npz of the same step")
    p.add_argument("--mech", default="cb6r5_ae7_aq")
    p.add_argument("--cells", default="", help="Extra cells 'k,j,i;k,j,i' (global indices)")
    a = p.parse_args()

    w = np.load(a.window)
    r0, c0 = int(w["row0"]), int(w["col0"])
    nz, wy, wx = w["temp"].shape
    mech = CB6r5Model.from_mechanism(a.mech).mech
    amap = build_aero_mech_map(mech, mech_name=a.mech)
    tab = amap.aero_table
    hn = list(amap.het_names)
    aero = AeroState(mass=jnp.asarray(w["mass"]), num=jnp.asarray(w["num"]), srf=jnp.asarray(w["srf"]))
    kw = dict(lsunlight=jnp.asarray(w["lsunlight"]))
    if w["airdens"].size:
        kw["airdens"] = jnp.asarray(w["airdens"])
    if w["rj"].size:
        kw["rj"] = jnp.asarray(w["rj"])
    het = np.asarray(compute_khetero_3d(amap, aero, jnp.asarray(w["conc"]), jnp.asarray(w["temp"]),
                                        jnp.asarray(w["pres"]), jnp.asarray(w["h2o"]), **kw))
    iso = hn.index("HETERO_SO2O")

    nb = None
    if a.chem is not None:
        hc_used = np.load(a.chem)["het"][:, r0:r0 + wy, c0:c0 + wx]
        rel = np.abs(het - hc_used) / np.maximum(np.abs(hc_used), 1e-300)
        print(f"recomputed vs rates the chemistry used: max relative difference {np.nanmax(np.where(hc_used != 0, rel, 0)):.2e}")
    if a.scan is not None:
        nb = np.load(a.scan)["nbkups"][:, r0:r0 + wy, c0:c0 + wx]

    picks = []
    if nb is not None and nb.max() > 0:
        it = np.load(a.scan)["n_iter"][:, r0:r0 + wy, c0:c0 + wx]
        picks.append(("worst halving cell", np.unravel_index(np.argmax(it), it.shape)))
        calm = np.where(nb == 0, het[..., iso], -1.0)
        picks.append(("non-halving cell with the largest HETERO_SO2O", np.unravel_index(np.argmax(calm), calm.shape)))
    else:
        picks.append(("largest HETERO_SO2O", np.unravel_index(np.argmax(het[..., iso]), het[..., iso].shape)))
    for spec in filter(None, a.cells.split(";")):
        k, j, i = (int(v) for v in spec.split(","))
        picks.append(("requested", (k, j - r0, i - c0)))

    print(f"\nHETERO_SO2O in window: median {np.median(het[..., iso]):.3g}, max {het[..., iso].max():.3g} [ppm-1 min-1]")
    if nb is not None:
        print(f"halving cells in window: {int((nb > 0).sum())}")

    spc = list(tab.species)
    sidx = {s: spc.index(s) for s in ("AH2O", "AH3OP", "ASO4", "ANO3", "ANH4", "ACL", "ANA", "AFE", "AMN") if s in spc}
    gas_names = list(mech.species)

    for label, (k, j, i) in picks:
        k, j, i = int(k), int(j), int(i)
        rec = {}
        orig_getpar, orig_gam = hc.getpar, hc._calc_so2_gammas

        def getpar_rec(*args, **kwargs):
            out = orig_getpar(*args, **kwargs)
            rec["params"] = out
            return out

        def gam_rec(table, mass_clean, radius, temp, pres_pa, gas, cbar_map, inv_diff_map, dark, active_so2):
            g, jr = orig_gam(table, mass_clean, radius, temp, pres_pa, gas, cbar_map, inv_diff_map, dark, active_so2)
            rec.update(radius=radius, gas=gas, cbar=cbar_map, invd=inv_diff_map, gam=g, jr=jr, mass=mass_clean, act=active_so2)
            return g, jr

        hc.getpar, hc._calc_so2_gammas = getpar_rec, gam_rec
        try:
            st = AeroState(mass=aero.mass[k, j, i], num=aero.num[k, j, i], srf=aero.srf[k, j, i])
            conc = jnp.asarray(w["conc"][k, j, i])
            gas = hc.HetGasConc.from_conc(conc, mech)
            jh = float(w["rj"][k, j, i, amap.j_hno3_idx]) if w["rj"].size and amap.j_hno3_idx >= 0 else 0.0
            with jax.disable_jit():
                het_c = np.asarray(hc.calc_hetchem_rates(
                    tab, st, w["temp"][k, j, i], w["pres"][k, j, i], w["h2o"][k, j, i], het_names=amap.het_names,
                    airdens=(w["airdens"][k, j, i] if w["airdens"].size else None), gas_conc=gas,
                    j_hno3=jh, lsunlight=bool(w["lsunlight"][k, j, i])))
        finally:
            hc.getpar, hc._calc_so2_gammas = orig_getpar, orig_gam

        t, p_atm, h2o = float(w["temp"][k, j, i]), float(w["pres"][k, j, i]), float(w["h2o"][k, j, i])
        p_pa = p_atm * 101325.0
        f = h2o * 1e-6
        rh = float(p_pa * f / (1 + f) * hc._inv_esatl(jnp.asarray(t)))
        m = np.asarray(rec["mass"])
        par = rec["params"]
        m2, de = np.asarray(par.m2), np.asarray(par.de_wet)
        g, jr, cb, iv = rec["gam"], rec["jr"], rec["cbar"], rec["invd"]
        water = m[sidx["AH2O"], 1]
        ph = -np.log10(max(m[sidx["AH3OP"], 1] * 1e3 / (max(water, 1e-30) * 19.0), 1e-300)) if water > 0 else np.nan
        print(f"\n=== {label}: layer {k}, row {j + r0}, col {i + c0}  (EBI halvings: {int(nb[k, j, i]) if nb is not None else '?'})")
        print(f"  T {t:.1f} K, P {p_atm:.3f} atm, RH {rh:.3f} (clipped to 0.99 in the rates), sunlit {bool(w['lsunlight'][k, j, i])}")
        print("  J-mode mass [ug/m3]: " + ", ".join(f"{s} {m[ix, 1]:.3g}" for s, ix in sidx.items()))
        print(f"  K-mode water {m[sidx['AH2O'], 2]:.3g} ug/m3;  J-mode pH (molal) {ph:.2f}")
        print(f"  number [#/m3] I,J,K = {np.asarray(st.num)}")
        print(f"  wet M2 [m2/m3] I,J,K = {m2};  wet diameter [m] I,J,K = {de}")
        print(f"  gas SO2 {float(rec['gas'].so2):.3g} ppm, O3 {float(rec['gas'].o3):.3g} ppm;  SO2 path active: {bool(rec['act'])}")
        g_o3 = float(g["O3"])
        rxn = 4.0 / (float(cb["O3"]) * g_o3)
        k1_ox = float(m2[1]) * np.pi / (float(rec["radius"]) * float(iv["O3"]) + rxn)
        k1_so2 = float(m2[1]) * np.pi / (float(rec["radius"]) * float(iv["SO2"]) + rxn * float(cb["O3"]) / float(cb["SO2"]))
        cap = np.pi * float(m2[1]) * float(cb["SO2"]) / 4.0
        so2_lim = float(jr["SO2"]) < float(jr["O3"])
        print(f"  gamma O3-path {g_o3:.3g}; J_SO2 {float(jr['SO2']):.3g} vs J_O3 {float(jr['O3']):.3g} -> "
              f"{'SO2-limited (divide by O3)' if so2_lim else 'oxidant-limited (divide by SO2)'}")
        print(f"  K1 (SO2-limited) {k1_so2:.3g} /s, K1 (O3-limited) {k1_ox:.3g} /s, collision cap pi*M2*cbar/4 {cap:.3g} /s")
        print(f"  HETERO_SO2O here {het_c[iso]:.3g} (grid value {het[k, j, i, iso]:.3g});  first-order SO2 loss "
              f"k*[O3] = {het_c[iso] * float(rec['gas'].o3):.3g} /min")
        top = np.argsort(-het_c)[:6]
        print("  largest heterogeneous rates: " + ", ".join(f"{hn[q]} {het_c[q]:.3g}" for q in top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
