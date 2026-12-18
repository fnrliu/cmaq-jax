"""Differentiable, GPU-vectorizable CMAQ v6.0 biogenic VOC and soil NO emissions (``BEIS4``).

Ports CMAQ v6.0 ``beis.F`` (two-layer sunlit/shaded canopy leaf energy balance,
Campbell & Norman 1998 radiative transfer, Niinemets et al. 2010 / Guenther light
and temperature correction), ``getparb.f`` (Weiss & Norman 1985 direct/diffuse
PAR partitioning), ``hrno.F`` (Yienger & Levy 1995 / Pierce & Bender 1999 soil
NO temperature, soil moisture, fertilizer, vegetation/canopy, and rainfall-pulse
parameterization), ``get_beis.F`` (deep-soil-temperature ``FSEAS`` seasonality
and ``HR2SEC`` molar speciation), and ``gspro_biogenics.txt`` (``B10C6AE7``
speciation profile for ``cb6r5_ae7_aq``, including ``NO`` at ``1/14 mol/gN``) to
float64 JAX.

Units & shapes:
- Normalized biogenic BVOC emissions ``semis`` (or seasonal ``avgemis_s``, ``avgemis_w``):
  shape ``(..., 34)`` ``[g hr^-1]`` in exact CMAQ ``biog_emis_param_module.F``
  ``BIOTYPES(1:34)`` order (``ISOP``, ``MBO``, ``METH``, ..., ``SESQT``).
- Normalized soil NO emissions ``growagno``, ``ngrowagno``, ``nonagno``:
  shape ``(...,)`` ``[gN hr^-1]`` from ``BEIS_NORM_EMIS`` (``AVG_NOAG_GROW``,
  ``AVG_NOAG_NONGROW``, ``AVG_NONONAG``).
- Surface meteorology arrays, shape ``(...,)`` (e.g. ``(ny, nx)``):
  - ``temp2``: 2-m air temperature ``[K]``
  - ``tempg``: ground / skin temperature ``[K]``
  - ``q2``: 2-m water vapor mixing ratio ``[kg kg^-1]``
  - ``rh2``: 2-m relative humidity ``[%]`` (``0..100``)
  - ``prsfc``: surface pressure ``[Pa]``
  - ``rgrnd``: downward surface shortwave radiation ``[W m^-2]``
  - ``coszen``: cosine of solar zenith angle ``[1]``
  - ``ustar``: friction velocity ``[m s^-1]``
  - ``ra``: aerodynamic resistance ``[s m^-1]``
  - ``rs``: bulk stomatal resistance ``[s m^-1]``
  - ``lai``: leaf area index ``[m^2 m^-2]``
  - ``soit1``: top-layer (1 cm) soil temperature ``[K]`` (for PX LSM ``hrno.F``)
  - ``soit2``: deep-layer soil temperature ``[K]`` (optional, for ``FSEAS`` seasonality)
  - ``soim1``: top-layer volumetric soil moisture ``[m^3 m^-3]`` (for PX LSM ``hrno.F``)
  - ``wsat``: saturated soil moisture ``[m^3 m^-3]`` (``WSAT_PX`` or ``LSM_MOD`` lookup)
  - ``sltyp``: 1-based USDA soil texture category ``[1]`` (``14 = LSM_WATER``)
  - ``rntot``: trailing 24-hr accumulated rainfall ``RN + RC`` ``[cm / 24hr]``
- Outputs:
  - ``bipol``: ``(..., 34)`` ``[g hr^-1]`` non-speciated biogenic VOC emissions
  - ``nopol``: ``(...,)`` ``[gN hr^-1]`` non-speciated soil NO emissions
  - ``biog_emis_mol_s``: ``(..., n_gas)`` ``[mol s^-1]`` speciated mechanism emissions
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from ._cmaq_data import resolve_cmaq_file
from .mechparse.ir import Mechanism

DEFAULT_GSPRO_BIOGENICS_PATH = resolve_cmaq_file("biog/beis4/gspro_biogenics.txt")

# Exact ordered 34 BVOC classes from CMAQ biog_emis_param_module.F (BIOTYPES(1:34); excludes #35 'NO')
BEIS4_BVOC_TYPES: tuple[str, ...] = (
    "ISOP", "MBO", "METH",
    "APIN", "BPIN", "D3CAR", "DLIM",
    "CAMPH", "MYRC", "ATERP", "BPHE",
    "SABI", "PCYM", "OCIM", "ATHU",
    "TRPO", "GTERP", "ETHE", "PROPE",
    "ETHO", "ACET", "HEXA", "HEXE",
    "HEXY", "FORM", "ACTAL", "BUTE",
    "ETHA", "FORAC", "ACTAC", "BUTO",
    "CO", "ORVOC", "SESQT",
)
N_BEIS4_BVOC: int = len(BEIS4_BVOC_TYPES)  # 34 (NSEF - 1)
NLAI: int = 3  # ISOP, MBO, METH

# Exact CMAQ v6.0 const_mod.f90, ASX_DATA_MOD.F, beis.F, and getparb.f constants
PI_CMAQ: float = 3.14159265
SIDAY: float = 86164.09  # [s]
AVO: float = 6.02214076e23
KBOLTZ: float = 1.380649e-23
RGASUNIV: float = AVO * KBOLTZ
MWAIR: float = 28.9628
RDGAS: float = 1.0e3 * RGASUNIV / MWAIR  # [J kg^-1 K^-1]
CPD: float = 7.0 * RDGAS / 2.0  # [J kg^-1 K^-1]
STDATMPA: float = 101325.0  # [Pa]
STDTEMP: float = 273.15  # [K]
VP0: float = 611.29  # [Pa]
SVP2: float = 17.67
SVP3: float = 29.65
LV0: float = 2.501e6  # [J kg^-1]
KVIS: float = 0.132  # [cm^2 s^-1]
DWAT: float = 0.2178  # [cm^2 s^-1]
PR: float = 0.709
TWOTHIRDS: float = 2.0 / 3.0

CV_SOIL: float = 8.0e-6  # [s m^-1] soil heat conductance resistance under vegetation
RRAD: float = 230.0  # [s m^-1] Monteith (1973) radiative resistance
SCW: float = KVIS / DWAT
REFLDV: float = 0.057  # visible reflection coefficient (MEGAN 2.10)
ALPHA_LEAF: float = 0.8  # leaf absorptivity in CLNEW_SUB
SQALPHA: float = float(np.sqrt(ALPHA_LEAF))
KD_DIFFUSE: float = 0.68  # diffuse extinction coefficient
ALPHA_GUEN: float = 0.0015  # Niinemets et al. (2010b)
CL_GUEN: float = 1.2716  # Niinemets et al. (2010b)
WATT2UMOL: float = 4.6  # [umol m^-2 s^-1 / (W m^-2)]
HR2SEC: float = 1.0 / 3600.0

# Exact CMAQ v6.0 hrno.F & LSM_MOD.F constants for soil NO emissions
MXRHRS: int = 24  # rolling rainfall window [hr] for YL95 pulse algorithm
LSM_WATER: int = 14  # PX/WRF-4+ water soil texture category
CFNODRYFC: float = (1.0 / 3.0) * (1.0 / 30.0)  # YL95 dry-soil slope [degC^-1]
EFAC_HRNO: float = float(np.exp(-0.103 * 30.0))  # YL95 wet-soil reference factor [1]
SAT_THRES_HRNO: float = 0.95  # PX LSM soil saturation threshold [1]
DAYPERSEC: float = 1.0 / (24.0 * 3600.0)  # [day s^-1]

# Saturated volumetric soil moisture WSAT [m^3 m^-3] from CMAQ LSM_MOD.F
WSAT_WRFV4P: np.ndarray = np.array(
    [
        0.395, 0.410, 0.435, 0.485, 0.480, 0.451, 0.420, 0.477,
        0.476, 0.426, 0.482, 0.482, 0.451, 0.482, 0.482, 0.420,
    ],
    dtype=np.float64,
)
WSAT_WRFV3: np.ndarray = np.array(
    [
        0.395, 0.410, 0.435, 0.485, 0.451, 0.420, 0.477,
        0.476, 0.426, 0.482, 0.482,
    ],
    dtype=np.float64,
)


def soil_wsat_from_sltyp(
    sltyp: np.ndarray | jax.Array,
    *,
    wrf_v4p: bool = True,
) -> np.ndarray:
    """Map 1-based MCIP ``SLTYP`` soil category array ``(...,)`` to saturation ``WSAT [m^3 m^-3]``.

    Follows CMAQ ``LSM_MOD.F`` (``WSAT_WRFV4P`` / ``WSAT_WRFV3``). Out-of-range
    indices are clamped to the table bounds.

    Args:
        sltyp: 1-based USDA soil texture category, shape ``(...,)`` ``[1]``.
        wrf_v4p: If ``True`` use the 16-category WRFv4+ table, else 11-category WRFv3.

    Returns:
        Saturated volumetric soil moisture ``wsat``, shape ``(...,)`` ``[m^3 m^-3]``.
    """
    lut = WSAT_WRFV4P if wrf_v4p else WSAT_WRFV3
    idx = np.rint(np.asarray(sltyp, dtype=np.float64)).astype(np.int32) - 1
    idx = np.clip(idx, 0, len(lut) - 1)
    return lut[idx]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["mlfac", "no_mlfac"],
    meta_fields=["profile", "bvoc_names", "gas_names"],
)
@dataclass(frozen=True)
class Beis4Table:
    """Immutable JAX PyTree holding the BEIS4 BVOC + soil NO -> mechanism molar speciation matrix.

    Attributes:
        profile: Biogenic GSPRO profile name (e.g. ``'B10C6AE7'`` for ``cb6r5_ae7_aq``).
        bvoc_names: Ordered 34 BVOC pollutant names matching ``BEIS4_BVOC_TYPES``.
        gas_names: Ordered mechanism gas species names.
        mlfac: BVOC molar speciation matrix ``SPLTFAC / SDIV``, shape ``(34, n_gas)``
            ``[mol g^-1]``. Multiplying ``(bipol [g hr^-1] / 3600) @ mlfac``
            produces speciated biogenic VOC emissions in ``[mol s^-1]``.
        no_mlfac: Soil NO molar speciation vector ``SPLTFAC / SDIV``, shape ``(n_gas,)``
            ``[mol gN^-1]`` (``1/14`` at the ``NO`` index for ``B10C6AE7``). Multiplying
            ``(nopol [gN hr^-1] / 3600)[..., None] * no_mlfac`` produces speciated soil
            NO emissions in ``[mol s^-1]``.
    """

    profile: str
    bvoc_names: tuple[str, ...]
    gas_names: tuple[str, ...]
    mlfac: jax.Array
    no_mlfac: jax.Array


def load_beis4_table(
    mech: Mechanism | Sequence[str],
    *,
    profile: str = "B10C6AE7",
    gspro_path: Path | str = DEFAULT_GSPRO_BIOGENICS_PATH,
) -> Beis4Table:
    """Parse ``gspro_biogenics.txt`` into a :class:`Beis4Table` for the given mechanism.

    Args:
        mech: Parsed :class:`Mechanism` or ordered gas species name list.
        profile: Biogenic speciation profile code (default ``'B10C6AE7'`` for CB6r5-AE7).
        gspro_path: Path to CMAQ ``gspro_biogenics.txt``.

    Returns:
        :class:`Beis4Table` with ``mlfac`` of shape ``(34, n_gas)`` ``[mol g^-1]``
        and ``no_mlfac`` of shape ``(n_gas,)`` ``[mol gN^-1]``.
    """
    gas_names = tuple(
        s.upper() for s in (mech.species if isinstance(mech, Mechanism) else mech)
    )
    gas_idx = {name: i for i, name in enumerate(gas_names)}
    bvoc_idx = {name: i for i, name in enumerate(BEIS4_BVOC_TYPES)}
    profile_u = profile.strip().upper()

    mlfac = np.zeros((N_BEIS4_BVOC, len(gas_names)), dtype=np.float64)
    no_mlfac = np.zeros((len(gas_names),), dtype=np.float64)
    in_header = False
    found_any = False

    for raw in Path(gspro_path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "/NONHAP" in line:
            in_header = True
            continue
        if "/END/" in line:
            in_header = False
            continue
        if in_header:
            continue

        parts = [p.strip().strip('"').strip("'") for p in line.split(";")]
        if len(parts) < 6:
            continue
        prof, pol, spc = parts[0].upper(), parts[1].upper(), parts[2].upper()
        if prof != profile_u:
            continue
        found_any = True
        if spc not in gas_idx:
            # Skip diagnostic tracers not in mechanism (e.g. FORM_PRIMARY, ALD2_PRIMARY, NR)
            continue
        spltfac = float(parts[3])
        sdiv = float(parts[4])
        if pol == "NO":
            no_mlfac[gas_idx[spc]] = spltfac / sdiv
        elif pol in bvoc_idx:
            mlfac[bvoc_idx[pol], gas_idx[spc]] = spltfac / sdiv

    if not found_any:
        raise ValueError(f"Biogenic speciation profile {profile!r} not found in {gspro_path}")

    return Beis4Table(
        profile=profile_u,
        bvoc_names=BEIS4_BVOC_TYPES,
        gas_names=gas_names,
        mlfac=jnp.asarray(mlfac, dtype=jnp.float64),
        no_mlfac=jnp.asarray(no_mlfac, dtype=jnp.float64),
    )


def compute_fseas(soit2: jax.Array) -> jax.Array:
    """Compute WRF-PX seasonal switch ``FSEAS`` from deep soil temperature ``SOIT2 [K]``.

    Ports CMAQ ``get_beis.F`` lines 249-255 verbatim:
    - ``soit2 >= 290 K`` -> ``1.0`` (full summer)
    - ``282 K < soit2 < 290 K`` -> ``1 - 0.015625 * (290 - soit2)^2``
    - ``soit2 <= 282 K`` -> ``0.0`` (full winter)

    Args:
        soit2: Deep-layer soil temperature, shape ``(...,)`` ``[K]``.

    Returns:
        Seasonal weight ``fseas`` in ``[0, 1]``, shape ``(...,)`` ``[1]``.
    """
    t = jnp.asarray(soit2, dtype=jnp.float64)
    mid = 1.0 - 0.015625 * (290.0 - t) ** 2
    return jnp.where(t >= 290.0, 1.0, jnp.where(t > 282.0, mid, 0.0))


def getparb(
    rsolar: jax.Array,
    pres: jax.Array,
    cosz: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Partition downward shortwave radiation into direct and diffuse PAR ``[umol m^-2 s^-1]``.

    Ports CMAQ v6.0 ``getparb.f`` (Weiss & Norman 1985) verbatim with AD-safe guards.

    Args:
        rsolar: Total downward surface shortwave radiation, shape ``(...,)`` ``[W m^-2]``.
        pres: Surface air pressure, shape ``(...,)`` ``[Pa]``.
        cosz: Cosine of solar zenith angle, shape ``(...,)`` ``[1]``.

    Returns:
        Tuple ``(pardb, pardif)`` of direct-beam and diffuse PAR, each shape ``(...,)``
        ``[umol m^-2 s^-1]``.
    """
    rs = jnp.asarray(rsolar, dtype=jnp.float64)
    p = jnp.asarray(pres, dtype=jnp.float64)
    cz = jnp.asarray(cosz, dtype=jnp.float64)

    active = (cz > 0.052336) & (rs > 0.0)
    cz_safe = jnp.where(active, cz, 1.0)
    rs_safe = jnp.where(active, rs, 1.0)

    ot = p / STDATMPA / cz_safe
    a = 600.0 * jnp.exp(-0.185 * ot)
    wa = 125.1335182 * (ot ** 0.3)
    b = 720.0 * jnp.exp(-0.06 * ot) - wa
    c = (1.0 - 0.42 * cz_safe) * a
    den = 720.0 + c - 0.65 * wa + (1.0 - 0.65 * cz_safe) * b
    ratio = rs_safe / den / cz_safe

    mid_arg = jnp.where(ratio < 0.89, 1.42857143 * (0.9 - ratio), 0.1)
    fac_mid = 1.0 - (jnp.where(mid_arg > 0.0, mid_arg, 1.0e-12) ** 0.666667)
    fac = jnp.where(
        ratio >= 0.89,
        0.941124,
        jnp.where(ratio <= 0.21, 9.55e-3, fac_mid),
    )

    rw = ratio * WATT2UMOL * cz_safe
    pardb_raw = rw * fac * a
    pardif_raw = rw * (252.0 + c) - pardb_raw

    pardb = jnp.where(active, pardb_raw, 0.0)
    pardif = jnp.where(active, pardif_raw, 0.0)
    return pardb, pardif


def _cguen(par: jax.Array, lai1: jax.Array, lai2: jax.Array, kbe: jax.Array) -> jax.Array:
    """Niinemets et al. (2010a,b) integrated canopy light correction ``CGUEN``."""
    active = par > 0.01
    par_s = jnp.where(active, par, 1.0)
    kbe_s = jnp.where(kbe > 1.0e-12, kbe, 1.0)
    ap2 = (ALPHA_GUEN * par_s) ** 2
    t1 = jnp.sqrt(1.0 + ap2 * jnp.exp(-2.0 * lai1 * kbe_s))
    t2 = jnp.sqrt(1.0 + ap2 * jnp.exp(-2.0 * lai2 * kbe_s))
    val = CL_GUEN * (t1 - t2) / (ALPHA_GUEN * kbe_s * par_s)
    return jnp.where(active, val, 0.0)


def _clnew_sub(
    zen: jax.Array,
    pardb: jax.Array,
    pardif: jax.Array,
    tlai: jax.Array,
    lhsh_div: jax.Array,
    lhsh_comp: jax.Array,
    solrad: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Two-layer sunlit/shaded canopy leaf temperature and light factor (``CLNEW_SUB``)."""
    # KBE ceiling at high zenith angles (beis.F L363-367)
    zen_safe = jnp.where(zen < 1.57, zen, 0.0)
    kbe = jnp.where(zen >= 1.57, 627.9, 0.5 * jnp.sqrt(1.0 + jnp.tan(zen_safe) ** 2))

    par_tot = pardb + pardif
    has_par = par_tot > 0.0
    big_lai = tlai > 0.1

    tlai_safe = jnp.where(big_lai, tlai, 1.0)
    laisun = (1.0 - jnp.exp(-kbe * tlai_safe)) / kbe
    laisun_safe = jnp.where(laisun > 1.0e-12, laisun, 1.0)
    laishade_raw = tlai_safe - laisun
    laishade_pos = jnp.where(laishade_raw > 0.0, laishade_raw, 0.0)
    laishade_safe = jnp.where(laishade_raw > 1.0e-12, laishade_raw, 1.0)

    fracsun_day = laisun / tlai_safe
    fracshade_day = 1.0 - fracsun_day

    canparscat = 0.5 * pardb * (
        jnp.exp(-SQALPHA * kbe * tlai_safe) - jnp.exp(-kbe * tlai_safe)
    )
    canpardif_sun = (
        pardif
        * (1.0 - jnp.exp(-SQALPHA * KD_DIFFUSE * laisun_safe))
        / (SQALPHA * KD_DIFFUSE * laisun_safe)
    )
    canpardif_shade = (
        canpardif_sun
        * (
            jnp.exp(-SQALPHA * KD_DIFFUSE * laisun_safe)
            - jnp.exp(-SQALPHA * KD_DIFFUSE * tlai_safe)
        )
        / (SQALPHA * KD_DIFFUSE * laishade_safe)
    )

    parshade = canpardif_shade + canparscat
    parsun = kbe * pardb + canpardif_sun + canparscat
    parsum = parsun + parshade
    parsum_safe = jnp.where(parsum > 0.0, parsum, 1.0)

    solsun = solrad * parsun / parsum_safe
    solshade = solrad * parshade / parsum_safe

    def _clamp10(x: jax.Array) -> jax.Array:
        return jnp.where(x > 10.0, 10.0, jnp.where(x < -10.0, -10.0, x))

    dtlsun_big_day = _clamp10(((1.0 - REFLDV) * solsun + lhsh_comp) / lhsh_div)
    dtlshade_big_day = _clamp10(((1.0 - REFLDV) * solshade + lhsh_comp) / lhsh_div)
    csubl_sun_big_day = _cguen(par_tot, jnp.zeros_like(tlai), laisun, kbe)
    csubl_shade_big_day = _cguen(canpardif_sun, laisun, tlai_safe, jnp.full_like(kbe, KD_DIFFUSE))

    # big_lai & ~has_par branch
    dtl_dark = _clamp10(lhsh_comp / lhsh_div)

    # ~big_lai (tlai <= 0.1) branch
    csubl_sun_small = _cguen(par_tot, jnp.zeros_like(tlai), tlai, kbe)
    dtlsun_small = _clamp10(((1.0 - REFLDV) * solrad + lhsh_comp) / lhsh_div)

    dtlsun = jnp.where(big_lai, jnp.where(has_par, dtlsun_big_day, dtl_dark), dtlsun_small)
    dtlshade = jnp.where(big_lai, jnp.where(has_par, dtlshade_big_day, dtl_dark), 0.0)
    csubl_sun = jnp.where(big_lai, jnp.where(has_par, csubl_sun_big_day, 0.0), csubl_sun_small)
    csubl_shade = jnp.where(big_lai, jnp.where(has_par, csubl_shade_big_day, 0.0), 0.0)
    fracsun = jnp.where(big_lai, jnp.where(has_par, fracsun_day, 0.2), 1.0)
    fracshade = jnp.where(big_lai, jnp.where(has_par, fracshade_day, 0.8), 0.0)
    return dtlsun, dtlshade, csubl_sun, csubl_shade, fracsun, fracshade


def beis4_compute_bvoc(
    semis: jax.Array,
    *,
    temp2: jax.Array,
    tempg: jax.Array,
    q2: jax.Array,
    rh2: jax.Array,
    prsfc: jax.Array,
    rgrnd: jax.Array,
    coszen: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    rs: jax.Array,
    lai: jax.Array,
) -> jax.Array:
    """Compute non-speciated BEIS4 BVOC emissions ``bipol`` ``[g hr^-1]``.

    Ports CMAQ v6.0 ``beis.F`` lines 143-297 verbatim (including CMAQ's exact
    ``TLAI = MAX(3.0, LAI)`` carry-over from ``METH`` into ``CFOVOC``/``CFSESQT``).
    For soil NO emissions (``hrno.F``), see :func:`hrno_compute_no` and :func:`hrno_step`.

    Args:
        semis: Seasonally weighted normalized BVOC emission factors, shape ``(..., 34)``
            ``[g hr^-1]`` in :data:`BEIS4_BVOC_TYPES` order.
        temp2: 2-m air temperature, shape ``(...,)`` ``[K]``.
        tempg: Ground / skin temperature, shape ``(...,)`` ``[K]``.
        q2: 2-m water vapor mixing ratio, shape ``(...,)`` ``[kg kg^-1]``.
        rh2: 2-m relative humidity, shape ``(...,)`` ``[%]`` (``0..100``).
        prsfc: Surface pressure, shape ``(...,)`` ``[Pa]``.
        rgrnd: Downward shortwave radiation at ground, shape ``(...,)`` ``[W m^-2]``.
        coszen: Cosine of solar zenith angle, shape ``(...,)`` ``[1]``.
        ustar: Friction velocity, shape ``(...,)`` ``[m s^-1]``.
        ra: Aerodynamic resistance, shape ``(...,)`` ``[s m^-1]``.
        rs: Stomatal resistance, shape ``(...,)`` ``[s m^-1]``.
        lai: Leaf area index, shape ``(...,)`` ``[m^2 m^-2]``.

    Returns:
        Biogenic VOC emissions ``bipol``, shape ``(..., 34)`` ``[g hr^-1]``.
    """
    sem = jnp.asarray(semis, dtype=jnp.float64)
    tair = jnp.asarray(temp2, dtype=jnp.float64)
    tg = jnp.asarray(tempg, dtype=jnp.float64)
    q = jnp.asarray(q2, dtype=jnp.float64)
    rh = jnp.asarray(rh2, dtype=jnp.float64) / 100.0
    psfc = jnp.asarray(prsfc, dtype=jnp.float64)
    solrad = jnp.asarray(rgrnd, dtype=jnp.float64)
    cosz = jnp.asarray(coszen, dtype=jnp.float64)
    ust = jnp.asarray(ustar, dtype=jnp.float64)
    ra_a = jnp.asarray(ra, dtype=jnp.float64)
    rs_a = jnp.asarray(rs, dtype=jnp.float64)
    lai_a = jnp.asarray(lai, dtype=jnp.float64)

    # AD-safe acos(cosz)
    cosz_clip = jnp.where(
        cosz > 1.0 - 1.0e-12,
        1.0 - 1.0e-12,
        jnp.where(cosz < -1.0 + 1.0e-12, -1.0 + 1.0e-12, cosz),
    )
    zen = jnp.arccos(cosz_clip)

    # Atmospheric water vapor & leaf energy balance terms (beis.F L164-200)
    es = jnp.where(
        tair <= STDTEMP,
        VP0 * jnp.exp(22.514 - 6.15e3 / tair),
        VP0 * jnp.exp(SVP2 * (tair - STDTEMP) / (tair - SVP3)),
    )
    ssvp = (SVP2 * (STDTEMP - SVP3) * es / (tair - SVP3) ** 2) / psfc
    shf = -2.0 * PI_CMAQ / SIDAY * (tg - tair) / CV_SOIL

    ust_safe = jnp.where(ust > 0.0, ust, 1.0)
    rbh = 5.0 / ust_safe
    rbw = rbh * (SCW / PR) ** TWOTHIRDS

    cpair = CPD * (1.0 + 0.84 * q)
    lhv = LV0 - 2370.0 * (tair - STDTEMP)

    ght = 1.0 / (ra_a + rbh) + 1.0 / RRAD
    gvap = 1.0 / (ra_a + rbw + rs_a * lai_a)
    cpot = (STDATMPA / psfc) ** (RDGAS / cpair)
    dens = psfc / (RDGAS * tair)

    lhsh_div = dens * cpot * cpair * (ght + 1.0 / (ra_a + rbh)) + dens * lhv * ssvp * gvap
    lhsh_comp = shf - lhv * dens * gvap * (es - rh * es) / psfc

    pardb, pardif = getparb(solrad, psfc, cosz)
    has_par = (pardb + pardif) > 0.0

    def _light_temp_factor(tlai_val: jax.Array) -> jax.Array:
        dtl_s, dtl_sh, cl_s, cl_sh, fs, fsh = _clnew_sub(
            zen, pardb, pardif, tlai_val, lhsh_div, lhsh_comp, solrad
        )
        tl_s = dtl_s + tair
        tl_sh = dtl_sh + tair
        dt_s = 28668.514 / tl_s
        dt_sh = 28668.514 / tl_sh
        ct_s = jnp.exp(37.711 - 0.398570815 * dt_s) / (1.0 + jnp.exp(91.301 - dt_s))
        ct_sh = jnp.exp(37.711 - 0.398570815 * dt_sh) / (1.0 + jnp.exp(91.301 - dt_sh))
        return jnp.where(has_par, fs * ct_s * cl_s + fsh * ct_sh * cl_sh, 0.0)

    # ISOP (0) and MBO (1) use raw LAI
    cf_isop_mbo = _light_temp_factor(lai_a)

    # METH (2) floors TLAI at 3.0 (Pierce 2003); CMAQ beis.F L227-287 retains TLAI >= 3.0
    # for the subsequent CFOVOC / CFSESQT block as well.
    tlai_meth = jnp.where(lai_a > 3.0, lai_a, 3.0)
    cf_meth = _light_temp_factor(tlai_meth)

    dtl_s, dtl_sh, _, _, fs, fsh = _clnew_sub(
        zen, pardb, pardif, tlai_meth, lhsh_div, lhsh_comp, solrad
    )
    tl_s_cap = jnp.where(tair + dtl_s < 315.0, tair + dtl_s, 315.0)
    tl_sh_cap = jnp.where(tair + dtl_sh < 315.0, tair + dtl_sh, 315.0)

    cfovoc_val = fs * jnp.exp(0.09 * (tl_s_cap - 303.0)) + fsh * jnp.exp(0.09 * (tl_sh_cap - 303.0))
    cfsesqt_val = fs * jnp.exp(0.17 * (tl_s_cap - 303.0)) + fsh * jnp.exp(0.17 * (tl_sh_cap - 303.0))
    cfovoc = jnp.where(tlai_meth > 0.0, cfovoc_val, 0.0)
    cfsesqt = jnp.where(tlai_meth > 0.0, cfsesqt_val, 0.0)

    # Assemble per-class correction factors of shape (..., 34)
    factors = jnp.concatenate(
        [
            cf_isop_mbo[..., None],
            cf_isop_mbo[..., None],
            cf_meth[..., None],
            jnp.broadcast_to(cfovoc[..., None], (*tair.shape, N_BEIS4_BVOC - NLAI - 1)),
            cfsesqt[..., None],
        ],
        axis=-1,
    )
    return sem * factors


def ioapi_to_epoch_sec(jdate: int, jtime: int) -> int:
    """Convert CMAQ IOAPI ``(YYYYDDD, HHMMSS)`` timestamp to integer UTC epoch seconds.

    Returns ``0`` when ``jdate == 0 and jtime == 0`` (uninitialized pulse timestamp).
    Handles ``jtime == 240000`` cleanly by advancing to the following day.
    """
    jd = int(jdate)
    jt = int(jtime)
    if jd == 0 and jt == 0:
        return 0
    year = jd // 1000
    doy = jd - year * 1000
    hh = jt // 10000
    mm = (jt // 100) % 100
    ss = jt % 100
    dt = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=doy - 1, hours=hh, minutes=mm, seconds=ss
    )
    return int(dt.timestamp())


def epoch_sec_to_ioapi(sec: int) -> tuple[int, int]:
    """Convert integer UTC epoch seconds to CMAQ IOAPI ``(YYYYDDD, HHMMSS)``.

    Exact inverse of :func:`ioapi_to_epoch_sec` (returns ``(0, 0)`` for ``sec == 0``).
    """
    s = int(sec)
    if s == 0:
        return (0, 0)
    dt = datetime.fromtimestamp(s, tz=timezone.utc)
    doy = dt.timetuple().tm_yday
    return (dt.year * 1000 + doy, dt.hour * 10000 + dt.minute * 100 + dt.second)


def growseason_day(jdate: int) -> int:
    """Compute day of the growing season (``GROWSEASON`` in CMAQ ``hrno.F``).

    Growing season spans April 1 through October 31 inclusive (leap-year aware).

    Args:
        jdate: CMAQ Julian date ``YYYYDDD`` (e.g. ``2022182`` for 2022-07-01).

    Returns:
        Integer growing-season day in ``1..214``, or ``0`` outside the growing season.
    """
    jd = int(jdate)
    year = jd // 1000
    jday = jd - year * 1000
    gs_start = datetime(year, 4, 1).timetuple().tm_yday
    gs_end = datetime(year, 10, 31).timetuple().tm_yday
    if gs_start <= jday <= gs_end:
        return jday - gs_start + 1
    if 1 <= jday <= 366:
        return 0
    raise ValueError(f"Invalid YYYYDDD date specified: jdate={jdate}, jday={jday}")


def fertilizer_adj(jdate: int) -> float:
    """Compute agricultural fertilizer adjustment factor (``FERTILIZER_ADJ`` in ``hrno.F``).

    Args:
        jdate: CMAQ Julian date ``YYYYDDD``.

    Returns:
        Dimensionless factor in ``[0.0, 1.0]`` (``0.0`` outside growing season,
        ``1.0`` for growing-season days ``1..29``, linear decay from day ``30`` to ``214``).
    """
    gday = growseason_day(jdate)
    if gday == 0:
        return 0.0
    if gday < 30:
        return 1.0
    return 1.0 + 30.0 / 184.0 - float(gday) / 184.0


def veg_adj(jdate: int) -> float:
    """Compute crop canopy/vegetation reduction factor (``VEG_ADJ`` in ``hrno.F``).

    Args:
        jdate: CMAQ Julian date ``YYYYDDD``.

    Returns:
        Dimensionless factor in ``[0.5, 1.0]`` (``1.0`` for ``gday <= 30``,
        linear transition ``1.5 - gday / 60`` for ``30 < gday < 60``, ``0.5`` for ``gday >= 60``).
    """
    gday = growseason_day(jdate)
    if gday <= 30:
        return 1.0
    if gday < 60:
        return 1.5 - float(gday) / 60.0
    return 0.5


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["rainfall_24h", "ptype", "pulse_sec"],
    meta_fields=["rain_idx", "hours_recorded", "new_start"],
)
@dataclass(frozen=True)
class SoilNoState:
    """Immutable JAX PyTree holding stateful CMAQ ``hrno.F`` rainfall-pulse history.

    Matches CMAQ ``BEIS_SOILINP`` / ``BEIS_SOILOUT`` fields:
    - ``rainfall_24h``: shape ``(24, *spatial)`` ``[cm]`` trailing 24-hour ``RN + RC`` ring buffer.
    - ``ptype``: shape ``(*spatial,)`` ``int32`` YL95 rainfall pulse class (``0..3``).
    - ``pulse_sec``: shape ``(*spatial,)`` ``int64`` UTC epoch seconds ``[s]`` of pulse start.
    - ``rain_idx``: integer ring-buffer write index (``0..23``) matching CMAQ ``IHR`` modulo 24.
    - ``hours_recorded``: integer number of hourly rainfall slices accumulated (``0`` on cold
      ``NEW_START=True``, ``24`` when initialized from ``BEIS_SOILINP`` or after Day 1).
    - ``new_start``: if ``True`` and ``hours_recorded < 24``, mirrors CMAQ ``NEW_START=TRUE``
      Day 1 behavior (``rntot = 0`` while populating the 24-hr rainfall ring buffer for Day 2).
    """

    rainfall_24h: jax.Array
    ptype: jax.Array
    pulse_sec: jax.Array
    rain_idx: int
    hours_recorded: int
    new_start: bool = True


def init_soil_no_state(
    spatial_shape: tuple[int, ...],
    *,
    new_start: bool = True,
    start_hour: int = 0,
    rainfall_24h: np.ndarray | jax.Array | None = None,
    ptype: np.ndarray | jax.Array | None = None,
    pulse_sec: np.ndarray | jax.Array | None = None,
) -> SoilNoState:
    """Initialize a :class:`SoilNoState` for cold start (``NEW_START=True``) or ``BEIS_SOILINP``.

    Args:
        spatial_shape: Grid shape, e.g. ``(ny, nx)``.
        new_start: ``True`` for CMAQ ``NEW_START=TRUE`` (zero initial pulse state, zero
            24-hr rain history during Day 1); ``False`` when warm-starting from
            ``BEIS_SOILINP``.
        start_hour: Simulation start hour in ``0..23`` (CMAQ ``IHR = (start_hour + 23) % 24``).
        rainfall_24h: Optional initial 24-hour rainfall ring buffer, shape
            ``(24, *spatial_shape)`` ``[cm]``.
        ptype: Optional initial pulse class, shape ``(*spatial_shape,)`` ``int32``.
        pulse_sec: Optional initial pulse start timestamp, shape ``(*spatial_shape,)`` ``int64`` ``[s]``.

    Returns:
        Initialized :class:`SoilNoState`.
    """
    rain_arr = (
        jnp.zeros((MXRHRS, *spatial_shape), dtype=jnp.float64)
        if rainfall_24h is None
        else jnp.asarray(rainfall_24h, dtype=jnp.float64)
    )
    pt_arr = (
        jnp.zeros(spatial_shape, dtype=jnp.int32)
        if (new_start or ptype is None)
        else jnp.asarray(ptype, dtype=jnp.int32)
    )
    ps_arr = (
        jnp.zeros(spatial_shape, dtype=jnp.int64)
        if (new_start or pulse_sec is None)
        else jnp.asarray(pulse_sec, dtype=jnp.int64)
    )
    rain_idx = (int(start_hour) + MXRHRS - 1) % MXRHRS
    hours_recorded = 0 if new_start else MXRHRS
    return SoilNoState(
        rainfall_24h=rain_arr,
        ptype=pt_arr,
        pulse_sec=ps_arr,
        rain_idx=rain_idx,
        hours_recorded=hours_recorded,
        new_start=bool(new_start),
    )


def hrno_precip_adj(
    rntot: jax.Array,
    *,
    now_sec: int,
    ptype: jax.Array,
    pulse_sec: jax.Array,
    soim1: jax.Array | None = None,
    wsat: jax.Array | None = None,
    sltyp: jax.Array | None = None,
    px_lsm: bool = True,
    initial_day: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute CMAQ ``hrno.F`` precipitation adjustment ``FAC2`` and updated pulse state.

    Ports ``PRECIP_ADJ_PX``, ``PRECIP_ADJ``, ``PULSETYPE``, and ``PRECIPFAC`` verbatim
    (Yienger & Levy 1995 Section 4.1).

    Args:
        rntot: Trailing 24-hr accumulated rainfall ``RN + RC``, shape ``(...,)`` ``[cm / 24hr]``.
        now_sec: Current simulation UTC epoch timestamp ``[s]``.
        ptype: Current YL95 pulse class (``0..3``), shape ``(...,)`` ``int32``.
        pulse_sec: Pulse start UTC epoch timestamp, shape ``(...,)`` ``int64`` ``[s]``.
        soim1: Top-layer volumetric soil moisture, shape ``(...,)`` ``[m^3 m^-3]`` (PX LSM).
        wsat: Saturated volumetric soil moisture, shape ``(...,)`` ``[m^3 m^-3]`` (PX LSM).
        sltyp: 1-based soil texture category, shape ``(...,)`` ``[1]`` (PX LSM, ``14 = LSM_WATER``).
        px_lsm: If ``True`` use ``PRECIP_ADJ_PX`` (water and saturated-soil masking); else ``PRECIP_ADJ``.
        initial_day: If ``True`` mirrors CMAQ ``INITIAL_DAY`` override (``fac2 = 1``, resets pulse to 0).

    Returns:
        Tuple ``(fac2, new_ptype, new_pulse_sec)`` with shapes ``(...,)``:
        - ``fac2``: dimensionless precipitation pulse multiplier ``[1]`` (``float64``)
        - ``new_ptype``: updated pulse class ``0..3`` (``int32``)
        - ``new_pulse_sec``: updated pulse start timestamp ``[s]`` (``int64``)
    """
    rain = jnp.asarray(rntot, dtype=jnp.float64)
    pt_in = jnp.asarray(ptype, dtype=jnp.int32)
    ps_in = jnp.asarray(pulse_sec, dtype=jnp.int64)

    if initial_day:
        return (
            jnp.ones_like(rain, dtype=jnp.float64),
            jnp.zeros_like(pt_in, dtype=jnp.int32),
            jnp.zeros_like(ps_in, dtype=jnp.int64),
        )

    # PULSETYPE(RAIN) [cm / 24hr]
    ptype_test = jnp.where(
        rain < 0.1,
        0,
        jnp.where(rain < 0.5, 1, jnp.where(rain < 1.5, 2, 3)),
    ).astype(jnp.int32)

    now_i64 = jnp.asarray(int(now_sec), dtype=jnp.int64)
    start_new = ptype_test > pt_in
    pt_upd = jnp.where(start_new, ptype_test, pt_in)
    ps_upd = jnp.where(start_new, now_i64, ps_in)

    # PRECIPFAC(JDATE, JTIME, PULSEDATE, PULSETIME, PTYPE)
    # Guard DAYDIFF for PTYPE == 0 (where ps_upd may be 0 -> huge daydiff) so exp never overflows/underflows
    raw_daydiff = (now_i64 - ps_upd).astype(jnp.float64) * DAYPERSEC
    daydiff = jnp.where(pt_upd > 0, raw_daydiff, 0.0)
    daydif1 = daydiff + 1.0

    act1 = (pt_upd == 1) & (daydiff < 2.0)
    act2 = (pt_upd == 2) & (daydiff < 6.0)
    act3 = (pt_upd == 3) & (daydiff < 13.0)

    d1_safe = jnp.where(act1, daydif1, 1.0)
    d2_safe = jnp.where(act2, daydif1, 1.0)
    d3_safe = jnp.where(act3, daydif1, 1.0)

    fac_raw = jnp.where(
        act1,
        11.19 * jnp.exp(-0.805 * d1_safe),
        jnp.where(
            act2,
            14.68 * jnp.exp(-0.384 * d2_safe),
            jnp.where(act3, 18.46 * jnp.exp(-0.208 * d3_safe), 1.0),
        ),
    )
    pt_after = jnp.where(act1 | act2 | act3, pt_upd, jnp.int32(0))

    if px_lsm:
        if soim1 is None or wsat is None or sltyp is None:
            raise ValueError("px_lsm=True requires `soim1`, `wsat`, and `sltyp`.")
        soim1_a = jnp.asarray(soim1, dtype=jnp.float64)
        wsat_a = jnp.asarray(wsat, dtype=jnp.float64)
        is_water = jnp.rint(jnp.asarray(sltyp, dtype=jnp.float64)).astype(jnp.int32) == LSM_WATER
        is_sat = soim1_a >= SAT_THRES_HRNO * wsat_a
        masked = is_water | is_sat
        fac2 = jnp.where(masked, 0.0, fac_raw)
        # In hrno.F PRECIP_ADJ_PX, saturated/water cells return 0.0 without mutating PTYPE/PULSEDATE
        new_pt = jnp.where(masked, pt_in, pt_after)
        new_ps = jnp.where(masked, ps_in, ps_upd)
        return fac2, new_pt, new_ps

    return fac_raw, pt_after, ps_upd


def hrno_compute_no(
    *,
    growagno: jax.Array,
    ngrowagno: jax.Array,
    nonagno: jax.Array,
    temp2: jax.Array,
    jdate: int,
    now_sec: int = 0,
    soit1: jax.Array | None = None,
    soim1: jax.Array | None = None,
    wsat: jax.Array | None = None,
    sltyp: jax.Array | None = None,
    rntot: jax.Array | None = None,
    ptype: jax.Array | None = None,
    pulse_sec: jax.Array | None = None,
    px_lsm: bool = True,
    use_soilt: bool = True,
    initial_day: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute non-speciated CMAQ v6.0 soil NO emissions ``NOPOL [gN hr^-1]`` (``hrno.F``).

    Ports CMAQ v6.0 ``hrno.F`` lines 479-648 verbatim in float64 JAX with AD-safe guards:
    - Non-growing season (Nov 1 – Mar 31, ``GROWSEASON == 0``):
      ``CFNO = exp(0.04686 * min(TEMP2, 303) - 14.30579)`` for ``TAIR > 268.8690 K`` else ``0``,
      ``NOPOL = CFNO * (NGROWAGNO + NONAGNO)``.
    - Growing season (Apr 1 – Oct 31, ``GROWSEASON in 1..214``):
      - PX/CLM/NOAH LSM (``px_lsm=True``): interpolates YL95 dry/wet soil temperature
        factors ``CFNODRY``/``CFNOWET`` by ``RATIO = SOIM1 / WSAT`` using ``SOIT1``
        (clamped to ``[273.16, 303.16] K``), multiplies by ``FERTILIZER_ADJ * VEG_ADJ``
        and ``FAC2 = PRECIP_ADJ_PX``, zeroes water cells (``SLTYP == 14``) and frozen soil
        (``TSOI <= 0 degC``), and returns ``MAX(FAC1 * FAC2, FAC3) + FAC4``.
      - Non-PX LSM (``px_lsm=False``): uses ``0.5 * (CFNOWET + CFNODRY)`` with
        ``TSOI = 0.72 * TAIR + 82.28`` and ``PRECIP_ADJ``.

    Args:
        growagno: Growing-season agricultural normalized NO, shape ``(...,)`` ``[gN hr^-1]``.
        ngrowagno: Non-growing-season agricultural normalized NO, shape ``(...,)`` ``[gN hr^-1]``.
        nonagno: Non-agricultural normalized NO, shape ``(...,)`` ``[gN hr^-1]``.
        temp2: 2-m air temperature, shape ``(...,)`` ``[K]``.
        jdate: CMAQ Julian date ``YYYYDDD``.
        now_sec: Current UTC epoch timestamp ``[s]`` (used for pulse decay ``DAYDIFF``).
        soit1: Top-layer (1 cm) soil temperature, shape ``(...,)`` ``[K]``.
        soim1: Top-layer volumetric soil moisture, shape ``(...,)`` ``[m^3 m^-3]``.
        wsat: Saturated volumetric soil moisture, shape ``(...,)`` ``[m^3 m^-3]``.
        sltyp: 1-based USDA soil texture category, shape ``(...,)`` ``[1]``.
        rntot: Trailing 24-hr rainfall ``RN + RC``, shape ``(...,)`` ``[cm / 24hr]`` (defaults to 0).
        ptype: Current pulse class ``0..3``, shape ``(...,)`` ``int32`` (defaults to 0).
        pulse_sec: Current pulse start timestamp, shape ``(...,)`` ``int64`` ``[s]`` (defaults to 0).
        px_lsm: Use PX/CLM/NOAH soil-moisture & saturation parameterization (default ``True``).
        use_soilt: Use ``soit1`` directly in PX mode (CMAQ default ``USE_SOILT = .TRUE.``).
        initial_day: Mirror CMAQ ``INITIAL_DAY`` override (``FAC2 = 1.0``, pulse reset to 0).

    Returns:
        Tuple ``(nopol, new_ptype, new_pulse_sec)`` where ``nopol`` has shape ``(...,)``
        in ``[gN hr^-1]``.
    """
    grow_a = jnp.asarray(growagno, dtype=jnp.float64)
    ngrow_a = jnp.asarray(ngrowagno, dtype=jnp.float64)
    nonag_a = jnp.asarray(nonagno, dtype=jnp.float64)
    t2_a = jnp.asarray(temp2, dtype=jnp.float64)

    pt_a = (
        jnp.zeros(t2_a.shape, dtype=jnp.int32)
        if ptype is None
        else jnp.asarray(ptype, dtype=jnp.int32)
    )
    ps_a = (
        jnp.zeros(t2_a.shape, dtype=jnp.int64)
        if pulse_sec is None
        else jnp.asarray(pulse_sec, dtype=jnp.int64)
    )
    rain_a = (
        jnp.zeros_like(t2_a, dtype=jnp.float64)
        if rntot is None
        else jnp.asarray(rntot, dtype=jnp.float64)
    )

    tair = jnp.where(t2_a < 303.0, t2_a, 303.0)
    tair_gt = tair > 268.8690
    tair_safe = jnp.where(tair_gt, tair, 270.0)
    cfnograss = jnp.where(tair_gt, jnp.exp(0.04686 * tair_safe - 14.30579), 0.0)

    gday = growseason_day(jdate)
    if gday == 0:
        # Non-growing season (hrno.F L479-525)
        nopol = cfnograss * (ngrow_a + nonag_a)
        return nopol, pt_a, ps_a

    fert = fertilizer_adj(jdate)
    veg = veg_adj(jdate)

    if px_lsm:
        if soim1 is None or wsat is None or sltyp is None:
            raise ValueError("px_lsm=True requires `soim1`, `wsat`, and `sltyp`.")
        soim1_a = jnp.asarray(soim1, dtype=jnp.float64)
        wsat_a = jnp.asarray(wsat, dtype=jnp.float64)
        sltyp_a = jnp.asarray(sltyp, dtype=jnp.float64)
        is_water = jnp.rint(sltyp_a).astype(jnp.int32) == LSM_WATER

        wsat_safe = jnp.where((~is_water) & (wsat_a > 0.0), wsat_a, 1.0)
        ratio = jnp.where(~is_water, soim1_a / wsat_safe, 0.0)

        if use_soilt:
            if soit1 is None:
                raise ValueError("px_lsm=True with use_soilt=True requires `soit1`.")
            tsoi_k = jnp.asarray(soit1, dtype=jnp.float64)
        else:
            tsoi_k = 0.72 * tair + 82.28

        tsoi_c_land = (
            jnp.where(tsoi_k < 273.16, 273.16, jnp.where(tsoi_k > 303.16, 303.16, tsoi_k))
            - 273.16
        )
        tsoi_c = jnp.where(~is_water, tsoi_c_land, 0.0)
        cfnodry = CFNODRYFC * tsoi_c
        tsoi_exp_safe = jnp.where(tsoi_c > 10.0, tsoi_c, 10.0)
        cfnowet = jnp.where(
            tsoi_c <= 10.0,
            0.28 * EFAC_HRNO * tsoi_c,
            EFAC_HRNO * jnp.exp(0.103 * tsoi_exp_safe),
        )
        cfno = cfnodry + ratio * (cfnowet - cfnodry)
        fac1 = jnp.where(~is_water, grow_a * cfno * fert * veg, 0.0)
    else:
        tsoi_k = 0.72 * tair + 82.28
        tsoi_c = (
            jnp.where(tsoi_k < 273.16, 273.16, jnp.where(tsoi_k > 303.16, 303.16, tsoi_k))
            - 273.16
        )
        cfnodry = CFNODRYFC * tsoi_c
        tsoi_exp_safe = jnp.where(tsoi_c > 10.0, tsoi_c, 10.0)
        cfnowet = jnp.where(
            tsoi_c <= 10.0,
            0.28 * EFAC_HRNO * tsoi_c,
            EFAC_HRNO * jnp.exp(0.103 * tsoi_exp_safe),
        )
        cfno = 0.5 * (cfnowet + cfnodry)
        fac1 = grow_a * cfno * fert * veg

    fac2, new_pt, new_ps = hrno_precip_adj(
        rain_a,
        now_sec=now_sec,
        ptype=pt_a,
        pulse_sec=ps_a,
        soim1=soim1,
        wsat=wsat,
        sltyp=sltyp,
        px_lsm=px_lsm,
        initial_day=initial_day,
    )

    fac3 = ngrow_a * cfnograss
    fac4 = nonag_a * cfnograss
    ag_term = jnp.where(fac1 * fac2 >= fac3, fac1 * fac2, fac3)
    nopol = jnp.where(tsoi_c <= 0.0, 0.0, ag_term + fac4)
    return nopol, new_pt, new_ps


def hrno_step(
    state: SoilNoState,
    *,
    growagno: jax.Array,
    ngrowagno: jax.Array,
    nonagno: jax.Array,
    temp2: jax.Array,
    rain_hr_cm: jax.Array,
    jdate: int,
    jtime: int,
    soit1: jax.Array | None = None,
    soim1: jax.Array | None = None,
    wsat: jax.Array | None = None,
    sltyp: jax.Array | None = None,
    px_lsm: bool = True,
    use_soilt: bool = True,
) -> tuple[jax.Array, SoilNoState]:
    """Advance stateful CMAQ ``hrno.F`` by one hourly met step and compute ``NOPOL [gN hr^-1]``.

    Updates the 24-hour ``RN + RC`` rainfall ring buffer identically to CMAQ ``hrno.F``
    lines 434-475:
    - During a cold start (``state.new_start=True`` and ``state.hours_recorded < 24``),
      the ring buffer accumulates Day 1 hourly rainfall while ``rntot = 0.0`` (matching
      CMAQ ``NEW_START=TRUE`` Day 1).
    - Once 24 hours have been recorded (Day 2+ in a continuous multi-day run, or any hour
      after warm-starting from ``BEIS_SOILINP`` with ``new_start=False``), ``rntot`` is
      the 24-hour rolling sum ``sum(rainfall_24h, axis=0)`` and YL95 pulses are active.

    Args:
        state: Previous :class:`SoilNoState`.
        growagno..nonagno: Normalized soil NO factors, shape ``(...,)`` ``[gN hr^-1]``.
        temp2: 2-m air temperature, shape ``(...,)`` ``[K]``.
        rain_hr_cm: Current hourly total precipitation ``RN + RC``, shape ``(...,)`` ``[cm]``.
        jdate: CMAQ Julian date ``YYYYDDD``.
        jtime: CMAQ time ``HHMMSS``.
        soit1, soim1, wsat, sltyp: Surface soil fields, shape ``(...,)``.
        px_lsm: Use PX/CLM/NOAH parameterization (default ``True``).
        use_soilt: Use ``soit1`` in PX mode (default ``True``).

    Returns:
        Tuple ``(nopol, new_state)`` where ``nopol`` has shape ``(...,)`` ``[gN hr^-1]``.
    """
    rain_hr = jnp.asarray(rain_hr_cm, dtype=jnp.float64)
    new_rain_buf = state.rainfall_24h.at[state.rain_idx].set(rain_hr)
    next_rain_idx = (state.rain_idx + 1) % MXRHRS
    next_hours = min(state.hours_recorded + 1, MXRHRS)

    # Exact CMAQ Day-1 NEW_START vs Day-2+ / BEIS_SOILINP convention:
    # While new_start=True and fewer than 24 prior hours have completed, rntot = 0.0.
    use_rain_history = (not state.new_start) or (state.hours_recorded >= MXRHRS)
    rntot = (
        jnp.sum(new_rain_buf, axis=0)
        if use_rain_history
        else jnp.zeros_like(rain_hr, dtype=jnp.float64)
    )
    now_sec = ioapi_to_epoch_sec(jdate, jtime)

    nopol, new_pt, new_ps = hrno_compute_no(
        growagno=growagno,
        ngrowagno=ngrowagno,
        nonagno=nonagno,
        temp2=temp2,
        jdate=jdate,
        now_sec=now_sec,
        soit1=soit1,
        soim1=soim1,
        wsat=wsat,
        sltyp=sltyp,
        rntot=rntot,
        ptype=state.ptype,
        pulse_sec=state.pulse_sec,
        px_lsm=px_lsm,
        use_soilt=use_soilt,
        initial_day=False,
    )
    next_state = SoilNoState(
        rainfall_24h=new_rain_buf,
        ptype=new_pt,
        pulse_sec=new_ps,
        rain_idx=next_rain_idx,
        hours_recorded=next_hours,
        new_start=state.new_start and (next_hours < MXRHRS),
    )
    return nopol, next_state


def beis4_speciated_emissions(
    table: Beis4Table,
    *,
    semis: jax.Array | None = None,
    avgemis_s: jax.Array | None = None,
    avgemis_w: jax.Array | None = None,
    soit2: jax.Array | None = None,
    temp2: jax.Array,
    tempg: jax.Array,
    q2: jax.Array,
    rh2: jax.Array,
    prsfc: jax.Array,
    rgrnd: jax.Array,
    coszen: jax.Array,
    ustar: jax.Array,
    ra: jax.Array,
    rs: jax.Array,
    lai: jax.Array,
    growagno: jax.Array | None = None,
    ngrowagno: jax.Array | None = None,
    nonagno: jax.Array | None = None,
    jdate: int | None = None,
    now_sec: int = 0,
    soit1: jax.Array | None = None,
    soim1: jax.Array | None = None,
    wsat: jax.Array | None = None,
    sltyp: jax.Array | None = None,
    rntot: jax.Array | None = None,
    ptype: jax.Array | None = None,
    pulse_sec: jax.Array | None = None,
    px_lsm: bool = True,
    use_soilt: bool = True,
    initial_day: bool = False,
) -> jax.Array:
    """Compute speciated BEIS4 biogenic gas emissions ``[mol s^-1]`` (BVOCs + optional soil NO).

    Provide either pre-blended ``semis`` ``(..., 34) [g hr^-1]`` OR seasonal
    ``(avgemis_s, avgemis_w, soit2)`` to blend summer/winter normalized BVOC factors via
    :func:`compute_fseas`. When normalized soil NO arrays ``(growagno, ngrowagno, nonagno)``
    and ``jdate`` are provided, CMAQ ``hrno.F`` soil NO emissions are also computed and
    speciated via ``table.no_mlfac`` (``1/14 [mol NO / gN]`` in ``B10C6AE7``).

    Args:
        table: :class:`Beis4Table` from :func:`load_beis4_table`.
        semis: Optional blended normalized BVOC emissions, shape ``(..., 34)`` ``[g hr^-1]``.
        avgemis_s: Optional summer normalized BVOC emissions, shape ``(..., 34)`` ``[g hr^-1]``.
        avgemis_w: Optional winter normalized BVOC emissions, shape ``(..., 34)`` ``[g hr^-1]``.
        soit2: Optional deep soil temperature, shape ``(...,)`` ``[K]``.
        temp2..lai: Surface meteorology arrays, shape ``(...,)``.
        growagno, ngrowagno, nonagno: Optional normalized soil NO factors, shape ``(...,)`` ``[gN hr^-1]``.
        jdate: Optional CMAQ Julian date ``YYYYDDD`` (required when soil NO arrays are provided).
        now_sec: UTC epoch timestamp ``[s]`` for rainfall pulse decay.
        soit1, soim1, wsat, sltyp, rntot, ptype, pulse_sec: Optional ``hrno.F`` surface soil/pulse fields.
        px_lsm, use_soilt, initial_day: ``hrno.F`` configuration flags.

    Returns:
        Speciated biogenic emissions ``biog_emis_mol_s``, shape ``(..., n_gas)`` ``[mol s^-1]``.
    """
    if semis is None:
        if avgemis_s is None or avgemis_w is None or soit2 is None:
            raise ValueError("Provide either `semis` or all of (`avgemis_s`, `avgemis_w`, `soit2`).")
        fseas = compute_fseas(soit2)[..., None]
        semis_eff = fseas * jnp.asarray(avgemis_s, dtype=jnp.float64) + (1.0 - fseas) * jnp.asarray(
            avgemis_w, dtype=jnp.float64
        )
    else:
        semis_eff = jnp.asarray(semis, dtype=jnp.float64)

    bipol = beis4_compute_bvoc(
        semis_eff,
        temp2=temp2,
        tempg=tempg,
        q2=q2,
        rh2=rh2,
        prsfc=prsfc,
        rgrnd=rgrnd,
        coszen=coszen,
        ustar=ustar,
        ra=ra,
        rs=rs,
        lai=lai,
    )
    empl = jnp.where(bipol > 0.0, bipol * HR2SEC, 0.0)
    emis_mol_s = jnp.einsum("...k,ks->...s", empl, table.mlfac)

    if growagno is not None or ngrowagno is not None or nonagno is not None:
        if growagno is None or ngrowagno is None or nonagno is None or jdate is None:
            raise ValueError(
                "Soil NO requires all of (`growagno`, `ngrowagno`, `nonagno`, `jdate`)."
            )
        nopol, _, _ = hrno_compute_no(
            growagno=growagno,
            ngrowagno=ngrowagno,
            nonagno=nonagno,
            temp2=temp2,
            jdate=jdate,
            now_sec=now_sec,
            soit1=soit1,
            soim1=soim1,
            wsat=wsat,
            sltyp=sltyp,
            rntot=rntot,
            ptype=ptype,
            pulse_sec=pulse_sec,
            px_lsm=px_lsm,
            use_soilt=use_soilt,
            initial_day=initial_day,
        )
        no_empl = jnp.where(nopol > 0.0, nopol * HR2SEC, 0.0)
        emis_mol_s = emis_mol_s + no_empl[..., None] * table.no_mlfac

    return emis_mol_s


# ---------------------------------------------------------------------------
# Per-sync-step (online) BEIS4 biogenic VOC emissions
# ---------------------------------------------------------------------------
#
# CMAQ v6.0 evaluates BEIS every synchronization step at the step midpoint
# (``STAGE_vdiffproc.F`` L384-423: ``MDATE = JDATE + MSTEP/2``,
# ``GET_MET(MDATE, MTIME)``, ``DESID_DRIVER(MDATE, MTIME)`` -> ``GET_BEIS``),
# from met linearly interpolated in time (``ASX_DATA_MOD.F`` ``GET_MET``) and
# with ``COSZEN`` from ``CZANGLE`` at that exact time (``ASX_DATA_MOD.F``
# L1177). Evaluating BEIS once per hour and interpolating the emissions starts
# isoprene before sunrise and ends it early at dusk (12SE1, July 2022:
# sunrise-hour ISOP emissions +51-55 %, 20-21 EDT -5 %). ``BeisMet2D`` carries
# the hourly BEIS inputs on ``Met3D`` so the driver can interpolate them like
# any other met leaf and evaluate BEIS per step via
# :func:`beis4_online_mol_s`. Soil NO (``hrno.F``) stays hourly: it depends
# smoothly on temperature and keeps its hourly rain-pulse bookkeeping.

CZ_ROTDAY: float = 360.0 / 365.242  # czangle.F ROTDAY [deg day^-1]
CZ_SIGA: float = 279.9348
CZ_SDEC: float = 0.39784984  # sin(23 deg 26' 37.8")
CZ_PI180: float = float(np.pi) / 180.0


def czangle_cosz(
    dad: jax.Array,
    sinlat: jax.Array,
    coslat: jax.Array,
    lon: jax.Array,
) -> jax.Array:
    """Cosine of the solar zenith angle exactly as CMAQ ``beis4/czangle.F``.

    Args:
        dad: Fractional day-of-year ``DAD = GMT / 24 + DDD`` (``DDD`` 1-based),
            shape ``()`` ``[day]``. Linear in time, so it can be interpolated
            between hourly records (see :class:`BeisMet2D`).
        sinlat, coslat: Sine / cosine of cell-center latitude, shape ``(ny, nx)`` ``[1]``.
        lon: Cell-center longitude (East positive), shape ``(ny, nx)`` ``[deg]``.

    Returns:
        ``COSZEN`` clipped to ``[-1, 1]``, shape ``(ny, nx)`` ``[1]``.
    """
    d = jnp.asarray(dad, dtype=jnp.float64)
    gmt = (d - jnp.floor(d)) * 24.0
    df = CZ_ROTDAY * CZ_PI180 * d
    desin, decos = jnp.sin(df), jnp.cos(df)
    desin2, decos2 = jnp.sin(df + df), jnp.cos(df + df)
    sig = df + CZ_PI180 * (
        CZ_SIGA + 1.914827 * desin - 0.079525 * decos + 0.019938 * desin2 - 0.00162 * decos2
    )
    decsin = CZ_SDEC * jnp.sin(sig)
    deccos = jnp.sqrt(1.0 - decsin * decsin)
    eqt = 0.123470 * desin - 0.004289 * decos + 0.153809 * desin2 + 0.060783 * decos2
    tst = gmt + jnp.asarray(lon, dtype=jnp.float64) / 15.0 - eqt
    hrangl = CZ_PI180 * 15.0 * jnp.abs(tst - 12.0)
    cz = decsin * jnp.asarray(sinlat, dtype=jnp.float64) + deccos * jnp.asarray(
        coslat, dtype=jnp.float64
    ) * jnp.cos(hrangl)
    return jnp.clip(cz, -1.0, 1.0)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "temp2",
        "tempg",
        "q2",
        "prsfc",
        "rgrnd",
        "ustar",
        "radyni",
        "rstomi",
        "lai",
        "soit2",
        "sinlat",
        "coslat",
        "lon",
        "dad",
        "avgemis_s",
        "avgemis_w",
        "mlfac",
        "biog_scale",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class BeisMet2D:
    """Hourly BEIS4 inputs for per-sync-step biogenic VOC emissions (``Met3D.beis_met``).

    Every float leaf is linearly interpolated between hourly records by the
    driver, matching CMAQ ``GET_MET``; static leaves are identical in both
    records so interpolation leaves them unchanged.

    Attributes:
        temp2, tempg: 2-m air and ground temperature, shape ``(ny, nx)`` ``[K]``.
        q2: 2-m water vapor mixing ratio, shape ``(ny, nx)`` ``[kg kg^-1]``.
        prsfc: Surface pressure, shape ``(ny, nx)`` ``[Pa]``.
        rgrnd: Shortwave radiation at the ground, shape ``(ny, nx)`` ``[W m^-2]``.
        ustar: Friction velocity, shape ``(ny, nx)`` ``[m s^-1]``.
        radyni, rstomi: Inverse aerodynamic / stomatal resistance (MCIP
            ``RADYNI``/``RSTOMI``; CMAQ interpolates these and then inverts),
            shape ``(ny, nx)`` ``[m s^-1]``.
        lai: Leaf area index, shape ``(ny, nx)`` ``[m^2 m^-2]``.
        soit2: Deep soil temperature for ``FSEAS``, shape ``(ny, nx)`` ``[K]``.
        sinlat, coslat, lon: Cell-center geometry for ``CZANGLE``,
            shape ``(ny, nx)`` ``[1, 1, deg]``.
        dad: Fractional day of year of the record time, ``DDD + GMT / 24``,
            counted from Jan 1 of the run's first year so it stays linear across
            midnight and New Year, shape ``()`` ``[day]``.
        avgemis_s, avgemis_w: Summer / winter normalized emissions
            (``BEIS_NORM_EMIS``), shape ``(ny, nx, 34)`` ``[g hr^-1]``.
        mlfac: BVOC molar speciation matrix, shape ``(34, n_gas)`` ``[mol g^-1]``.
        biog_scale: Optional per-cell, per-species multiplier for emission
            sensitivity controls, shape ``(ny, nx, n_gas)`` ``[1]`` (``None`` = 1).
    """

    temp2: jax.Array
    tempg: jax.Array
    q2: jax.Array
    prsfc: jax.Array
    rgrnd: jax.Array
    ustar: jax.Array
    radyni: jax.Array
    rstomi: jax.Array
    lai: jax.Array
    soit2: jax.Array
    sinlat: jax.Array
    coslat: jax.Array
    lon: jax.Array
    dad: jax.Array
    avgemis_s: jax.Array
    avgemis_w: jax.Array
    mlfac: jax.Array
    biog_scale: jax.Array | None = None


def beis4_online_mol_s(bm: BeisMet2D) -> jax.Array:
    """Speciated BEIS4 biogenic VOC emissions at one sync step, ``(ny, nx, n_gas)`` ``[mol s^-1]``.

    Same chain as CMAQ ``GET_BEIS`` -> ``BEIS`` at the step midpoint: ``FSEAS``
    from ``SOIT2``, ``RH2``/``RA``/``RS`` from ``ASX_DATA_MOD.F`` L1015-1065,
    ``COSZEN`` from :func:`czangle_cosz`, then :func:`beis4_compute_bvoc` and the
    ``B10C6AE7``-style molar split. Soil NO is not included (hourly ``emis``).
    """
    from .m3dry import compute_mcip_surface_rh_and_resistances

    cosz = czangle_cosz(bm.dad, bm.sinlat, bm.coslat, bm.lon)
    _, rh2, ra, rs = compute_mcip_surface_rh_and_resistances(
        bm.temp2, bm.tempg, bm.q2, bm.prsfc, radyni=bm.radyni, rstomi=bm.rstomi
    )
    fseas = compute_fseas(bm.soit2)[..., None]
    semis = fseas * jnp.asarray(bm.avgemis_s, dtype=jnp.float64) + (1.0 - fseas) * jnp.asarray(
        bm.avgemis_w, dtype=jnp.float64
    )
    bipol = beis4_compute_bvoc(
        semis,
        temp2=bm.temp2,
        tempg=bm.tempg,
        q2=bm.q2,
        rh2=rh2,
        prsfc=bm.prsfc,
        rgrnd=bm.rgrnd,
        coszen=cosz,
        ustar=bm.ustar,
        ra=ra,
        rs=rs,
        lai=bm.lai,
    )
    empl = jnp.where(bipol > 0.0, bipol * HR2SEC, 0.0)
    mol_s = jnp.einsum("...k,ks->...s", empl, jnp.asarray(bm.mlfac, dtype=jnp.float64))
    if bm.biog_scale is not None:
        mol_s = mol_s * jnp.asarray(bm.biog_scale, dtype=jnp.float64)
    return mol_s


def beis4_online_ppmv_s(
    bm: BeisMet2D,
    rhoj0: jax.Array,
    dx1: jax.Array | float,
    dx2: jax.Array | float,
    ds0: jax.Array | float,
) -> jax.Array:
    """Per-step BEIS4 emissions as a layer-1 ``vdiff`` tendency, ``(ny, nx, n_gas)`` ``[ppmV s^-1]``.

    Uses the ``DESID`` conversion of ``io_cmaq.convert_emis_mol_s_to_ppmv_s``
    (``CNVTC = MWAIR*1e-3 / (|dx3| dx1 dx2 DENSA_J)``) with the step's
    interpolated ``rhoj`` like CMAQ.

    Args:
        bm: Interpolated :class:`BeisMet2D`.
        rhoj0: Layer-1 ``DENSA_J``, shape ``(ny, nx)`` ``[kg m^-2]``.
        dx1: x spacing, scalar or shape ``(ny,)`` ``[m]``.
        dx2: y spacing, scalar ``[m]``.
        ds0: Layer-1 thickness in the vertical coordinate ``|x3face[1] - x3face[0]|`` ``[1]``.
    """
    mol_s = beis4_online_mol_s(bm)
    dx1_a = jnp.asarray(dx1, dtype=jnp.float64)
    area = dx1_a * jnp.asarray(dx2, dtype=jnp.float64)
    if area.ndim == 1:
        area = area[:, None]
    n_air_mol = (jnp.asarray(rhoj0, dtype=jnp.float64) * jnp.asarray(ds0, dtype=jnp.float64)
                 * 1.0e3 / MWAIR) * area
    return mol_s * 1.0e6 / n_air_mol[..., None]
