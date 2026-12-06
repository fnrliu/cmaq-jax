"""Tier-A photolysis rate parameterization for CB6r5 box-model runs.

Provides realistic clear-sky midday J-values (1/min) for all 32 `PHOTAB` entries
in CMAQ v6.0 `cb6r5_ae7_aq`, scaled by a smooth diurnal solar zenith angle (SZA)
function `max(0, cos(SZA))^p`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .mechparse.ir import Mechanism

# Representative clear-sky midday surface photolysis rates in 1/s (converted to 1/min below).
_MIDDAY_J_PER_SEC: dict[str, float] = {
    "NO2_IUPAC10": 8.5e-3,
    "O3_O3P_IUPAC10": 4.2e-4,
    "O3_O1D_IUPAC10": 3.0e-5,
    "H2O2_IUPAC10": 7.5e-6,
    "NO3NO2_06": 1.6e-1,
    "NO3NO_06": 2.0e-2,
    "N2O5_IUPAC10": 4.0e-5,
    "HONO_IUPAC10": 1.8e-3,
    "HNO3_IUPAC10": 6.0e-7,
    "PNA_IUPAC10": 4.5e-6,
    "PAN_IUPAC10": 6.0e-7,
    "MEPX_IUPAC10": 5.5e-6,
    "NTR_IUPAC10": 1.5e-6,
    "FORM_R_IUPAC13": 3.2e-5,
    "FORM_M_IUPAC13": 4.6e-5,
    "ALD2_R_IUPAC13": 4.5e-6,
    "ALDX_R_IUPAC13": 1.4e-5,
    "GLYD_IUPAC13": 7.0e-6,
    "GLY_R_IUPAC13": 6.5e-5,
    "MGLY_IUPAC10": 1.3e-4,
    "KET_IUPAC10": 1.5e-6,
    "ACET_IUPAC10": 6.0e-7,
    "ISPD": 1.5e-6,
    "HPALD": 3.0e-4,
    "CL2_IUPAC04": 2.2e-3,
    "HOCL_IUPAC04": 2.5e-4,
    "FMCL_IUPAC04": 3.0e-5,
    "CLNO2_IUPAC13": 4.0e-4,
    "CLONO2_1": 3.5e-5,
    "CLONO2_2": 5.0e-6,
    "IC3ONO2": 1.5e-6,
    "ACRO_09": 1.0e-5,
}


def midday_photolysis_rates(mech: Mechanism) -> np.ndarray:
    """Return clear-sky midday photolysis rates in `1/min` matching `mech.photab`."""
    return np.array(
        [_MIDDAY_J_PER_SEC.get(name, 1.0e-5) * 60.0 for name in mech.photab],
        dtype=np.float64,
    )


def diurnal_photolysis(
    midday_rj: jax.Array,
    local_hour: jax.Array | float,
    sunrise: float = 6.0,
    sunset: float = 18.0,
    exponent: float = 0.8,
) -> tuple[jax.Array, jax.Array]:
    """Compute `(rj, lsunlight)` at `local_hour` (hours, wraps mod 24)."""
    hr = jnp.mod(jnp.asarray(local_hour, dtype=jnp.float64), 24.0)
    day_len = sunset - sunrise
    phase = (hr - sunrise) / day_len
    cos_sza = jnp.where((hr > sunrise) & (hr < sunset), jnp.sin(jnp.pi * phase), 0.0)
    scale = jnp.where(cos_sza > 0.0, cos_sza ** exponent, 0.0)
    return midday_rj * scale, cos_sza > 0.0
