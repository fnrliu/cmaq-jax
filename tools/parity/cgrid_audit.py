"""Species-by-species audit: every EPA CCTM_CGRID variable vs cmaq-jax restart_hour_HHHH.npz (column burden and surface).

Usage: python tools/parity/cgrid_audit.py REF_DIR RUN_DIR BUNDLE_DIR [tol=0.10] [PROFILE_VARS]

PROFILE_VARS (optional, comma-separated, e.g. NUMATKN,NUMACC,SRFATKN,SRFACC): also print, for each listed
variable, the cmaq-jax/EPA ratio by layer band, split into cells within EDGE=8 cells of the lateral
boundary vs the interior. A bias that grows with height and is strongest at the edges points at boundary
inflow or transport; one that is uniform points at in-domain processes.
"""
import sys, glob, re, numpy as np
from pathlib import Path
import netCDF4
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from cmaq_jax.box import CB6r5Model
from cmaq_jax.aero import build_aero_mech_map
ref_dir, run_dir, bundle = (Path(a) for a in sys.argv[1:4])
TOL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.10
PROFILE = [v for v in (sys.argv[5].split(',') if len(sys.argv) > 5 else []) if v]
EDGE = 8
prof = {}          # name -> {hour: (epa_3d, jax_3d)}
mech = CB6r5Model.from_mechanism('cb6r5_ae7_aq').mech; gas = list(mech.species)
amap = build_aero_mech_map(mech, mech_name='cb6r5_ae7_aq'); aer = list(amap.aero_table.species); nr = list(amap.nr_names)
MODES = 'IJK'
res = {}            # name -> {hour: (col_ratio, sfc_ratio, epa_sfc, unit)}
missing_in_jax, cg_files = set(), sorted(glob.glob(str(ref_dir / '**' / '*CGRID*'), recursive=True))
for c in cg_files:
    h = 24 * int(re.search(r'(\d{8})', Path(c).name).group(1)[-2:])
    r = np.load(run_dir / f'restart_hour_{h:04d}.npz', allow_pickle=True); ds = netCDF4.Dataset(c)
    z = np.load(bundle / 'hourly' / f'hour_{min(h, 48):04d}.npz', allow_pickle=True); zf = z['zf']
    dz = np.diff(np.concatenate([np.zeros((1,) + zf.shape[1:]), zf]), axis=0)
    mair = z['airdens'] / 0.0289628 * dz
    for v in ds.variables:
        if v == 'TFLAG': continue
        e = np.asarray(ds.variables[v][0], float)
        unit = getattr(ds.variables[v], 'units', '').strip()
        j = None; w = mair
        if v[:-1] in aer and v[-1] in MODES: j = r['aero_mass'][..., aer.index(v[:-1]), MODES.index(v[-1])]; w = dz
        elif v in aer and v not in gas: j = r['aero_mass'][..., aer.index(v), 2]; w = dz   # coarse-only (ACORS, ASOIL, ASEACAT)
        elif v in gas: j = r['conc'][..., gas.index(v)]
        elif v in nr and 'nr_conc' in r.files: j = r['nr_conc'][..., nr.index(v)]
        elif v.startswith('NUM') and v[3:] in ('ATKN', 'ACC', 'COR'): j = r['aero_num'][..., ('ATKN', 'ACC', 'COR').index(v[3:])]; w = dz
        elif v.startswith('SRF') and v[3:] in ('ATKN', 'ACC', 'COR'): j = r['aero_srf'][..., ('ATKN', 'ACC', 'COR').index(v[3:])]; w = dz
        if j is None: missing_in_jax.add(v); continue
        ce, cj = (e * w).sum(), (j * w).sum()
        se, sj = e[0].mean(), j[0].mean()
        if v in PROFILE: prof.setdefault(v, {})[h] = (e, np.asarray(j, float))
        res.setdefault(v, {})[h] = (cj / ce if ce != 0 else np.nan, sj / se if se != 0 else np.nan, se, unit)
hours = sorted({h for d in res.values() for h in d})
def dev(d): return max(abs(np.log(max(d[h][0], 1e-30))) for h in d if np.isfinite(d[h][0]))
trace = lambda d: all((d[h][2] < (1e-6 if d[h][3].upper().startswith('PPM') else 1e-4)) for h in d)
flag = [(k, d) for k, d in res.items() if any(np.isfinite(d[h][0]) and abs(d[h][0] - 1) > TOL for h in d)]
main = sorted([x for x in flag if not trace(x[1])], key=lambda x: -dev(x[1]))
tr = sorted([x for x in flag if trace(x[1])], key=lambda x: -dev(x[1]))
print(f'compared {len(res)} CGRID variables at hours {hours}; {len(flag)} differ by more than {100 * TOL:.0f}% in column burden')
hdr = f'{"variable":12s} {"unit":10s} {"EPA sfc mean":>13s}' + ''.join(f'  col h{h:<3d} sfc h{h:<3d}' for h in hours)
for title, lst in (('--- non-trace species', main), ('--- trace species (EPA surface mean < 1e-6 ppm or < 1e-4 ug/m3)', tr)):
    print(f'\n{title} ({len(lst)})\n{hdr}')
    for k, d in lst[:60]:
        print(f'{k:12s} {d[hours[0]][3][:10]:10s} {d[hours[0]][2]:13.4g}' + ''.join(f'{d[h][0]:10.3f} {d[h][1]:9.3f}' for h in hours))
if missing_in_jax:
    print('\nCGRID variables with no cmaq-jax counterpart:', sorted(missing_in_jax))
ok = [k for k in res if k not in dict(flag)]
print(f'\nwithin {100 * TOL:.0f}% at both hours: {len(ok)} variables')

if PROFILE:
    bands = [(0, 1), (1, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 99)]
    print(f'\n--- profiles: cmaq-jax/EPA ratio of layer-band means, edge (<{EDGE} cells from boundary) vs interior ---')
    for v in PROFILE:
        if v not in prof:
            print(f'{v}: not found'); continue
        for h in sorted(prof[v]):
            e, j = prof[v][h]
            ny, nx = e.shape[1:]
            yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
            edge = (np.minimum(np.minimum(yy, ny - 1 - yy), np.minimum(xx, nx - 1 - xx)) < EDGE)
            row = []
            for a, b in bands:
                b = min(b, e.shape[0])
                if a >= b: continue
                re_, ri = [j[a:b][:, m].mean() / e[a:b][:, m].mean() if e[a:b][:, m].mean() != 0 else np.nan for m in (edge, ~edge)]
                row.append(f'L{a + 1}-{b}: {re_:5.2f}/{ri:5.2f}')
            print(f'{v:8s} h{h:<3d} (edge/interior)  ' + '  '.join(row))
