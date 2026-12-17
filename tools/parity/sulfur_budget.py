"""Column sulfur budget (SO2, SULF, DMS, MSA, sulfate, HMS) and ocean/land SO2: EPA CCTM_CGRID vs cmaq-jax restarts.

Usage: python tools/parity/sulfur_budget.py REF_DIR RUN_DIR BUNDLE_DIR
"""
import sys, glob, re, numpy as np
from pathlib import Path
import netCDF4
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from cmaq_jax.box import CB6r5Model
from cmaq_jax.aero import build_aero_mech_map
ref_dir, run_dir, bundle = (Path(a) for a in sys.argv[1:4])
mech = CB6r5Model.from_mechanism('cb6r5_ae7_aq').mech; spc = list(mech.species)
aspc = list(build_aero_mech_map(mech, mech_name='cb6r5_ae7_aq').aero_table.species)
gz = np.load(bundle / 'grid.npz', allow_pickle=True)
sea = gz['seawater'] if 'seawater' in gz.files else None
z0 = np.load(bundle / 'hourly' / 'hour_0018.npz', allow_pickle=True)
idx = list(np.asarray(z0['emis_idx']))
print('bundle emits DMS:', spc.index('DMS') in idx)
for c in sorted(glob.glob(str(ref_dir / '**' / '*CGRID*'), recursive=True)):
    h = 24 * int(re.search(r'(\d{8})', Path(c).name).group(1)[-2:])
    r = np.load(run_dir / f'restart_hour_{h:04d}.npz', allow_pickle=True); ds = netCDF4.Dataset(c)
    z = np.load(bundle / 'hourly' / f'hour_{min(h, 48):04d}.npz', allow_pickle=True); zf = z['zf']
    mair = z['airdens'] / 0.0289628 * np.diff(np.concatenate([np.zeros((1,) + zf.shape[1:]), zf]), axis=0)
    rho = z['airdens']
    E = lambda n: np.asarray(ds.variables[n][0], float)
    gas = lambda a: (a * 1e-6 * mair).sum(0)
    aer = lambda ug, mw: ((ug * 1e-6 / mw) / (rho / 0.0289628) * mair).sum(0)
    sE = {'SO2': gas(E('SO2')), 'SULF': gas(E('SULF')), 'DMS': gas(E('DMS')), 'MSA': gas(E('MSA')),
          'sulfate': aer(E('ASO4I') + E('ASO4J') + E('ASO4K'), 96.06), 'HMS': aer(E('AHMSJ'), 111.1)}
    g = lambda n: r['conc'][..., spc.index(n)]
    sJ = {'SO2': gas(g('SO2')), 'SULF': gas(g('SULF')), 'DMS': gas(g('DMS')), 'MSA': gas(g('MSA')),
          'sulfate': aer(r['aero_mass'][..., aspc.index('ASO4'), :].sum(-1), 96.06),
          'HMS': aer(r['aero_mass'][..., aspc.index('AHMS'), 1], 111.1)}
    dSO2 = sJ['SO2'].sum() - sE['SO2'].sum()
    print(f'\n=== hour {h}: domain column sulfur [mol S, summed over 1 m2 columns]')
    print(f'{"":8s} {"EPA":>12s} {"JAX":>12s} {"JAX-EPA":>12s}  JAX/EPA')
    for k in sE:
        e, j = sE[k].sum(), sJ[k].sum()
        print(f'{k:8s} {e:12.4g} {j:12.4g} {j - e:+12.4g}  {j / e:7.3f}')
    te, tj = sum(v.sum() for v in sE.values()), sum(v.sum() for v in sJ.values())
    print(f'{"total S":8s} {te:12.4g} {tj:12.4g} {tj - te:+12.4g}  {tj / te:7.3f}')
    if sea is not None:
        for nm, m in (('ocean', sea > 0.5), ('land', sea <= 0.5)):
            print(f'  over {nm} ({int(m.sum())} cells): SO2 JAX/EPA {sJ["SO2"][m].sum() / sE["SO2"][m].sum():.3f}, '
                  f'DMS {sJ["DMS"][m].sum() / max(sE["DMS"][m].sum(), 1e-30):.3f}')
