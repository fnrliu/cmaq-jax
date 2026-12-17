"""Emission budget for one day: EPA CMAQ input files (by sector) vs the cmaq-jax bundle.

Usage: python tools/parity/emis_budget.py EPA_INPUT_DIR BUNDLE_DIR YYYYMMDD
"""
import sys, re, numpy as np
from pathlib import Path
import netCDF4
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
epa_dir, bundle, ymd = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
MECH = 'cb6r5_ae7_aq'
SPC = ['SO2', 'NO', 'NO2', 'CO']; MW = {'SO2': 64.066, 'NO': 30.006, 'NO2': 46.006, 'CO': 28.010}; H = range(24)
tpd = lambda mol_s_sum, s: float(mol_s_sum) * 3600 * MW[s] / 1e6
grid_attrs, rows = None, []
for f in sorted(epa_dir.glob(f'emis_mole_*{ymd}*{MECH}*')):
    ds = netCDF4.Dataset(f)
    grid_attrs = grid_attrs or {k: float(getattr(ds, k)) for k in ('XORIG', 'YORIG', 'XCELL', 'YCELL', 'NCOLS', 'NROWS')}
    rows.append((f.name.split(f'_{ymd}')[0].replace('emis_mole_', 'gridded:'),
                 {s: tpd(np.asarray(ds.variables[s][list(H)], float).sum(), s) if s in ds.variables else 0.0 for s in SPC}))
for f in sorted(epa_dir.glob(f'inln_mole_*{ymd}*{MECH}*')):
    sector = f.name[len('inln_mole_'):].split(f'_{ymd}')[0]
    sg = [g for g in epa_dir.glob(f'stack_groups_{sector}_*{MECH}*')
          if re.fullmatch(rf'stack_groups_{re.escape(sector)}_(20\d{{6}}_)?{MECH}.*', g.name) and ((ymd in g.name) or not re.search(r'_20\d{6}', g.name))]
    ds = netCDF4.Dataset(f); g = netCDF4.Dataset(sg[0]); a = grid_attrs
    x = np.asarray(g.variables['XLOCA'][0, 0, :, 0], float); y = np.asarray(g.variables['YLOCA'][0, 0, :, 0], float)
    mask = (x >= a['XORIG']) & (x < a['XORIG'] + a['NCOLS'] * a['XCELL']) & (y >= a['YORIG']) & (y < a['YORIG'] + a['NROWS'] * a['YCELL'])
    v = {s: (np.asarray(ds.variables[s][list(H)], float)[:, 0, :, 0] if s in ds.variables else None) for s in SPC}
    assert v['SO2'].shape[1] == mask.size, (f.name, sg[0].name, v['SO2'].shape, mask.size)
    rows.append((f'point:{sector} ({int(mask.sum())}/{mask.size} stacks)', {s: tpd(v[s][:, mask].sum(), s) if v[s] is not None else 0.0 for s in SPC}))
print(f'EPA {MECH} inputs for {ymd} (tonnes/day, 00-23Z; point sources: stacks inside the grid)')
print(f'{"sector":40s}' + ''.join(f'{s:>11s}' for s in SPC))
for name, v in rows:
    if any(v[s] > 0 for s in SPC):
        print(f'{name:40s}' + ''.join(f'{v[s]:11.2f}' for s in SPC))
epa = {s: sum(v[s] for _, v in rows) for s in SPC}
print(f'{"EPA total":40s}' + ''.join(f'{epa[s]:11.2f}' for s in SPC))

gz = np.load(bundle / 'grid.npz', allow_pickle=True)
print('\nbundle grid.npz keys:', list(gz.files))
if 'species_names' in gz.files:
    names = [str(x) for x in gz['species_names']]
else:
    from cmaq_jax.box import CB6r5Model
    names = list(CB6r5Model.from_mechanism(MECH).mech.species)
x3 = next((np.asarray(gz[k], float) for k in ('x3face', 'vglvls', 'VGLVLS') if k in gz.files), None)
dx1 = float(gz['dx1']) if 'dx1' in gz.files else 12000.0
dx2 = float(gz['dx2']) if 'dx2' in gz.files else 12000.0
dsig = np.abs(np.diff(x3)); area = dx1 * dx2; day0 = 0 if ymd.endswith('01') else 24
bt = {s: 0.0 for s in SPC}; b0 = {s: 0.0 for s in SPC}
for h in H:
    z = np.load(bundle / 'hourly' / f'hour_{day0 + h:04d}.npz', allow_pickle=True)
    idx = list(np.asarray(z['emis_idx'])); vals = np.asarray(z['emis_vals'], float)
    if vals.ndim == 3: vals = vals[None]
    nl = vals.shape[0]; nair = np.asarray(z['rhoj'], float)[:nl] * dsig[:nl, None, None] * 1e3 / 28.9628 * area
    for s in SPC:
        if names.index(s) in idx:
            m = vals[..., idx.index(names.index(s))] * 1e-6 * nair
            bt[s] += tpd(m.sum(), s); b0[s] += tpd(m[0].sum(), s)
print(f'\n{"cmaq-jax bundle, all layers":40s}' + ''.join(f'{bt[s]:11.2f}' for s in SPC))
print(f'{"  of which layer 0":40s}' + ''.join(f'{b0[s]:11.2f}' for s in SPC))
print(f'{"bundle vs EPA":40s}' + ''.join(f'{100 * (bt[s] / epa[s] - 1):+10.1f}%' for s in SPC))
print(f'(grid: dx1={dx1}, dx2={dx2}, {len(dsig)} layers; NO also has online soil/lightning NO in the bundle; SO2 is the clean comparison)')
