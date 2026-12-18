"""tools/parity/noy_budget.py on synthetic identical EPA/JAX fields: every ratio is 1 and the
nitrate/chloride partition lines print (gas + particle totals and particle fractions by band)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import netCDF4
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cmaq_jax.aero import build_aero_mech_map  # noqa: E402
from cmaq_jax.box import CB6r5Model  # noqa: E402


def test_noy_budget_partition_lines(tmp_path: Path) -> None:
    mech = CB6r5Model.from_mechanism("cb6r5_ae7_aq").mech
    spc = list(mech.species)
    aspc = list(build_aero_mech_map(mech, mech_name="cb6r5_ae7_aq").aero_table.species)
    nz, ny, nx = 35, 3, 4
    rng = np.random.default_rng(0)
    conc = rng.uniform(1e-6, 1e-3, (nz, ny, nx, len(spc)))
    aero = rng.uniform(0.01, 2.0, (nz, ny, nx, len(aspc), 3))
    ref, run, bun = tmp_path / "ref", tmp_path / "run", tmp_path / "bundle"
    for d in (ref, run, bun / "hourly"):
        d.mkdir(parents=True)
    np.savez(run / "restart_hour_0024.npz", conc=conc, aero_mass=aero)
    zf = np.cumsum(np.full((nz, ny, nx), 100.0), axis=0)
    np.savez(bun / "hourly" / "hour_0024.npz", zf=zf, airdens=np.full((nz, ny, nx), 1.1))
    ds = netCDF4.Dataset(ref / "CCTM_CGRID_test_20220701.nc", "w")
    for n, s in (("TSTEP", 1), ("LAY", nz), ("ROW", ny), ("COL", nx)):
        ds.createDimension(n, s)
    for k in ("NO", "NO2", "NO3", "N2O5", "HNO3", "HONO", "PNA", "PAN", "NTR1", "NTR2", "O3", "HCL"):
        if k in spc:
            ds.createVariable(k, "f8", ("TSTEP", "LAY", "ROW", "COL"))[0] = conc[..., spc.index(k)]
    for sp in ("ANO3", "ACL"):
        for m, mode in enumerate("IJK"):
            ds.createVariable(f"{sp}{mode}", "f8", ("TSTEP", "LAY", "ROW", "COL"))[0] = aero[..., aspc.index(sp), m]
    ds.close()
    out = subprocess.run([sys.executable, str(REPO / "tools/parity/noy_budget.py"), str(ref), str(run), str(bun)],
                         capture_output=True, text=True, check=True).stdout
    assert "total nitrate" in out and "total chloride" in out
    for line in out.splitlines():
        if line.split() and line.split()[0] in ("NOy", "HNO3", "total", "particle"):
            vals = [float(v) for v in line.split()[1:]]
            assert np.allclose(vals, 1.0, atol=1e-3), line
