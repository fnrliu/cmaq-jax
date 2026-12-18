"""Reactive-nitrogen (NOy) budget by layer band: EPA CCTM_CGRID vs cmaq-jax restarts.

Usage: python tools/parity/noy_budget.py REF_DIR RUN_DIR BUNDLE_DIR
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
NOY = {'NO': 1, 'NO2': 1, 'NO3': 1, 'N2O5': 2, 'HNO3': 1, 'HONO': 1, 'PNA': 1, 'PAN': 1, 'PANX': 1, 'OPAN': 1,
       'NTR1': 1, 'NTR2': 1, 'INTR': 1, 'CLNO2': 1, 'CLNO3': 1}
BANDS = [(0, 5), (5, 13), (13, 21), (21, 31), (31, 35)]
for c in sorted(glob.glob(str(ref_dir / '**' / '*CGRID*'), recursive=True)):
    h = 24 * int(re.search(r'(\d{8})', Path(c).name).group(1)[-2:])
    r = np.load(run_dir / f'restart_hour_{h:04d}.npz', allow_pickle=True); ds = netCDF4.Dataset(c)
    z = np.load(bundle / 'hourly' / f'hour_{min(h, 48):04d}.npz', allow_pickle=True); zf = z['zf']
    mair = z['airdens'] / 0.0289628 * np.diff(np.concatenate([np.zeros((1,) + zf.shape[1:]), zf]), axis=0)
    rho = z['airdens']
    present = {k: n for k, n in NOY.items() if k in spc and k in ds.variables}
    def noy(get_gas, ano3):
        return sum(n * get_gas(k) for k, n in present.items()) + ano3 * 1e-6 / 62.0 / (rho / 0.0289628) * 1e6
    eN = noy(lambda k: np.asarray(ds.variables[k][0], float), sum(np.asarray(ds.variables[f'ANO3{m}'][0], float) for m in 'IJK'))
    jN = noy(lambda k: r['conc'][..., spc.index(k)], r['aero_mass'][..., aspc.index('ANO3'), :].sum(-1))
    print(f'\n=== hour {h}: JAX/EPA, air-mass-weighted, by layer band')
    print(f'{"":8s}' + ''.join(f'  L{a:02d}-{b - 1:02d}' for a, b in BANDS))
    rows = {'NOy': (eN, jN)}
    for k in ('NO', 'NO2', 'HNO3', 'PAN', 'NTR1', 'NTR2', 'N2O5', 'O3'):
        if k in spc and k in ds.variables:
            rows[k] = (np.asarray(ds.variables[k][0], float), r['conc'][..., spc.index(k)])
    for k, (e, j) in rows.items():
        print(f'{k:8s}' + ''.join(f'{(j[a:b] * mair[a:b]).sum() / max((e[a:b] * mair[a:b]).sum(), 1e-300):9.3f}' for a, b in BANDS))
    # Gas/particle partitioning of total nitrate and total chloride by band. If the totals match EPA and
    # only the split differs, the difference is in ISORROPIA's equilibrium, not in production or transport.
    def _ppm(ug, mw):  # aerosol [ug m-3] -> [ppmV] equivalent
        return ug * 1e-6 / mw / (rho / 0.0289628) * 1e6
    def _ep(sp):
        return sum(np.asarray(ds.variables[f'{sp}{m}'][0], float) for m in 'IJK' if f'{sp}{m}' in ds.variables)
    def _jp(sp):
        return r['aero_mass'][..., aspc.index(sp), :].sum(-1)
    part = {}
    if 'HNO3' in spc and 'HNO3' in ds.variables:
        part['nitrate'] = (np.asarray(ds.variables['HNO3'][0], float), r['conc'][..., spc.index('HNO3')],
                           _ppm(_ep('ANO3'), 62.0), _ppm(_jp('ANO3'), 62.0))
    if 'HCL' in spc and 'HCL' in ds.variables and 'ACL' in aspc:
        part['chloride'] = (np.asarray(ds.variables['HCL'][0], float), r['conc'][..., spc.index('HCL')],
                            _ppm(_ep('ACL'), 35.45), _ppm(_jp('ACL'), 35.45))
    for name, (eg, jg, ep, jp) in part.items():
        def band(x, a, b):
            return (x[a:b] * mair[a:b]).sum()
        print(f'--- total {name} (gas + particle): JAX/EPA, and particle fraction EPA -> JAX')
        print(f'{"total":8s}' + ''.join(f'{band(jg + jp, a, b) / max(band(eg + ep, a, b), 1e-300):9.3f}' for a, b in BANDS))
        print(f'{"particle":8s}' + ''.join(f'{band(jp, a, b) / max(band(ep, a, b), 1e-300):9.3f}' for a, b in BANDS))
        print(f'{"p-frac":8s}' + ''.join(
            f' {band(ep, a, b) / max(band(eg + ep, a, b), 1e-300):.2f}->{band(jp, a, b) / max(band(jg + jp, a, b), 1e-300):.2f}'
            for a, b in BANDS))
    eb = [(eN[a:b] * mair[a:b]).sum() for a, b in BANDS]
    print('EPA NOy share by band: ' + ', '.join(f'L{a:02d}-{b - 1:02d} {100 * x / sum(eb):.1f}%' for (a, b), x in zip(BANDS, eb)))
