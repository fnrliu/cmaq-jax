"""Differentiable, GPU-vectorizable CMAQ v6.0 inorganic gas-aerosol mass transfer (``VOLINORG``).

Ports CMAQ v6.0 ``mass_transfer.F`` (``VOLINORG``, ``HCOND3``, ``Compute_Flux``,
``CALC_H2O``) and ``npf.F`` (``NEWPART3``, Vehkamaki et al. 2002) to float64 JAX,
building directly on ``cmaq_jax.isorropia``, ``cmaq_jax.getpar``, and
``cmaq_jax.aero_data``.

Algorithmic structure (CMAQ v6.0 Hybrid mode):
1. **Coarse-mode activation gate**: Dynamic coarse-mode mass transfer runs when
   coarse ionic mass ``sum_{i: non-tracer, charge != 0} conc(i, K) >= 0.05 ug m^-3``
   and ``RH >= 0.18`` (with ``RHI = min(0.95, RH)`` passed to ISORROPIA II).
2. **Condensational growth factors & NPF**: Computes Binkowski & Shankar (1995)
   harmonic-mean 2nd/3rd-moment growth factors (``HCOND3``) for all 3 modes and
   Vehkamaki et al. (2002) binary H2SO4-H2O nucleation (``NEWPART3``) when
   ``so4rate > 0``, partitioning condensing ``H2SO4`` across modes by ``GRFAC2``.
3. **Coarse mode (``K``) dynamic sub-stepping**: Fixed ``jax.lax.fori_loop``
   sub-steps of at most ``AERO_DYN_TSTEP = 90 s`` calling
   ``isorropia_reverse(..., include_undissociated_aq=False)``, Pilinis et al.
   (2000) ``H+`` flux limiting (``compute_flux``), condensation overshoot
   protection, ZSR water equilibration, dry/wet 2nd-moment update, and wet
   ``GETPAR(fixed_sg=True)``.
4. **Fine modes (``I`` + ``J``) instantaneous equilibrium**: Sums fine aerosol +
   remaining gas + newly produced ``SO4`` into ``isorropia_forward``, applies
   CMAQ's ``TRUSTCL`` and evaporation bounds, partitions condensation by
   ``GRFAC2`` sink weights ``OMEGA`` and evaporation by initial condensed-phase
   mass fractions ``PHI``, updates per-mode ZSR ``AH2O``, dry/wet 2nd moments,
   ``AH3OP`` (hydronium), final wet ``GETPAR(fixed_sg=True)``, and updates gas
   concentrations by exact molar conservation.

All routines are branchless, ``jax.jit`` + ``jax.vmap`` compatible over arbitrary
leading batch/grid dimensions ``(...,)`` (including 3D ``(nz, ny, nx)`` grids),
and use double-``jnp.where`` / safe-sqrt / safe-log guards so ``jax.grad``
produces zero ``NaN`` or ``Inf`` across normal and degenerate states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .aero_data import (
    CONMIN,
    DENSMIN,
    EVAPMIN,
    F6PI,
    IAIT,
    IACC,
    ICOR,
    MIN_M3CONC,
    MIN_NUMCONC,
    N_MODE,
    PI,
    AeroState,
    AeroTable,
)
from .getpar import AeroModalParams, getpar, sanitize_aero_mass
from .isorropia import (
    IDX_CL,
    IDX_NA,
    IsorropiaCompat,
    _isorropia_reverse_with_x,
    as_isorropia_compat,
    calc_zsr_water,
    isorropia_forward,
    isorropia_reverse,
)

# ---------------------------------------------------------------------------
# Physical & CMAQ VOLINORG constants (const_mod.f90, AERO_DATA.F, mass_transfer.F)
# ---------------------------------------------------------------------------
AVO: float = 6.02214076e23  # [molec mol^-1]
KBOLTZ: float = 1.380649e-23  # [J K^-1]
RGASUNIV: float = AVO * KBOLTZ  # [J mol^-1 K^-1]
STDATMPA: float = 101325.0  # [Pa]
ONE_OVER_TICE: float = 1.0 / 273.16  # [K^-1] (aero_subs.F L235)
DIFFSULF: float = 9.36e-6  # [m^2 s^-1] (aero_subs.F L231)
MWAIR: float = 28.9628  # [g mol^-1]
MWWAT: float = 18.0153  # [g mol^-1] (mass_transfer.F L369-370)
MW_H2O_ZSR_KG: float = 0.018  # [kg mol^-1] (CALC_H2O L1455)

# Default CB6r5-AE7 inorganic precursor molecular weights [g mol^-1]
MW_SULF_DEFAULT: float = 98.0
MW_NH3_DEFAULT: float = 17.0
MW_HNO3_DEFAULT: float = 63.0
MW_HCL_DEFAULT: float = 36.5
MW_ASEACAT_ISO: float = 23.75  # [g mol^-1] (mass_transfer.F L372)

ALPHSULF: float = 0.1  # Accommodation coefficient for H2SO4 (Capaldo et al. 2000)
COARSE_CUTOFF: float = 0.05  # [ug m^-3] minimum coarse ionic mass for dynamic MT
COARSE_RH_MIN: float = 0.18  # [1] minimum RH for coarse dynamic MT
RH_ISO_MAX: float = 0.95  # [1] upper RH cap passed to ISORROPIA II & CALC_H2O
AERO_DYN_TSTEP: float = 90.0  # [s] CMAQ default max dynamic sub-step

AFACT_HLIM: float = 0.1  # Pilinis et al. (2000) H+ flux-limiting factor
SMALL_FLUX: float = 1.0e-25  # [mol m^-3] small threshold in Compute_Flux
SMALL_H2O: float = 1.0e-20  # [mol m^-3] small threshold in CALC_H2O
TRUSTCL_NACL_MIN: float = 1.0e-20  # [mol m^-3] TRUSTCL Na+Cl threshold
TRUSTCL_CL_MIN: float = 1.0e-10  # [mol m^-3] TRUSTCL Cl threshold

# Coarse-mode cation speciation factors (AERO_DATA.F L603-639)
ASOIL_RENORM: float = 1.0 - 0.04642  # 0.95358
ACORSEM_RENORM: float = 1.0 - 0.00100 - 0.00048 - 0.00145 - 0.00032  # 0.99675

ASCAT_NA_FAC: float = 0.8373
ASCAT_MG_FAC: float = 0.0997
ASCAT_K_FAC: float = 0.0310
ASCAT_CA_FAC: float = 0.0320

ASOIL_NA_FAC: float = 0.0626
ASOIL_MG_FAC: float = 0.0170
ASOIL_K_FAC: float = 0.0242
ASOIL_CA_FAC: float = 0.0838

ACORS_NA_FAC: float = 0.0023
ACORS_MG_FAC: float = 0.0032
ACORS_K_FAC: float = 0.0176
ACORS_CA_FAC: float = 0.0562

_ONE3: float = 1.0 / 3.0
_TWO3: float = 2.0 / 3.0
_PI6: float = PI / 6.0
_TWOPI: float = 2.0 * PI
_PI4: float = 0.25 * PI

# Well-conditioned dummy coarse composition used for inactive coarse sub-steps
# so isorropia_reverse converges rapidly in Pass 1 with finite Jacobian (zero AD leak).
_DUMMY_COARSE_WI = jnp.asarray(
    [1.0e-8, 1.0e-8, 1.0e-8, 1.0e-8, 1.0e-8, 0.0, 0.0, 0.0],
    dtype=jnp.float64,
)


# ---------------------------------------------------------------------------
# AD-safe double-where numerical primitives
# ---------------------------------------------------------------------------
def _safe_clip(x: jax.Array, lo: float, hi: float) -> jax.Array:
    """Clamp ``x`` to ``[lo, hi]`` with exact zero gradient outside ``[lo, hi]``.

    Args:
        x: Input array, shape ``(...,)`` ``[any]``.
        lo: Lower bound.
        hi: Upper bound.

    Returns:
        Clamped array, shape ``(...,)`` ``[same as x]``.
    """
    x_lo = jnp.where(x >= lo, x, lo)
    return jnp.where(x_lo <= hi, x_lo, hi)


def _clip_nonneg(x: jax.Array) -> jax.Array:
    """Clamp ``x`` to ``[0, +inf)`` preserving exact right-sided derivative at ``0``."""
    return jnp.where(x >= 0.0, x, 0.0)


def _safe_floor(x: jax.Array, floor: float | jax.Array) -> jax.Array:
    """AD-safe ``max(x, floor)`` avoiding tie-breaking subgradient leakage."""
    return jnp.where(x >= floor, x, floor)


def _safe_div(
    num: jax.Array,
    den: jax.Array,
    *,
    floor: float = 1.0e-300,
    fallback: float | jax.Array = 0.0,
) -> jax.Array:
    """AD-safe division ``num / den`` returning ``fallback`` where ``|den| <= floor``."""
    ok = jnp.abs(den) > floor
    safe_den = jnp.where(ok, den, 1.0)
    return jnp.where(ok, num / safe_den, fallback)


def _safe_sqrt(x: jax.Array) -> jax.Array:
    """AD-safe ``sqrt(max(x, 0))`` with exact ``0`` gradient for ``x <= 0``."""
    pos = x > 0.0
    safe_x = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.sqrt(safe_x), 0.0)


def _safe_log(x: jax.Array, floor: float = 1.0e-300) -> jax.Array:
    """AD-safe ``log(max(x, floor))`` (never evaluates ``log`` on ``<= floor``)."""
    pos = x > floor
    safe_x = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.log(safe_x), float(np.log(floor)))


def _safe_exp(z: jax.Array, lo: float = -300.0, hi: float = 300.0) -> jax.Array:
    """AD-safe ``exp(clip(z, lo, hi))`` preventing float64 overflow/underflow NaNs."""
    return jnp.exp(_safe_clip(z, lo, hi))


def _safe_pow23_ratio(num: jax.Array, den: jax.Array, floor: float = 1.0e-300) -> jax.Array:
    """AD-safe ``(max(num, floor) / max(den, floor))**(2/3)`` via log-exp form."""
    return jnp.exp(_TWO3 * (_safe_log(num, floor) - _safe_log(den, floor)))


# ---------------------------------------------------------------------------
# PyTree containers
# ---------------------------------------------------------------------------
@partial(
    jax.tree_util.register_dataclass,
    data_fields=["sulf", "nh3", "hno3", "hcl"],
    meta_fields=[],
)
@dataclass(frozen=True)
class VolInorgGas:
    """Inorganic gas-phase precursor concentrations for ``VOLINORG``.

    Matches CMAQ ``PRECURSOR_CONC`` / ``CGAS`` mass-concentration units so
    molar conservation against aerosol ``[ug m^-3]`` is independent of air
    density round-trips. Use :meth:`from_ppm` and :meth:`to_ppm` to convert
    to/from ``CGRID`` ``[ppmV]`` concentrations.

    Attributes:
        sulf: Sulfuric acid vapor ``H2SO4(g)`` (``SULF``), shape ``(...,)`` ``[ug m^-3]``.
        nh3: Ammonia vapor ``NH3(g)``, shape ``(...,)`` ``[ug m^-3]``.
        hno3: Nitric acid vapor ``HNO3(g)``, shape ``(...,)`` ``[ug m^-3]``.
        hcl: Hydrochloric acid vapor ``HCl(g)``, shape ``(...,)`` ``[ug m^-3]``.
    """

    sulf: jax.Array
    nh3: jax.Array
    hno3: jax.Array
    hcl: jax.Array

    @classmethod
    def from_ppm(
        cls,
        sulf_ppm: jax.Array,
        nh3_ppm: jax.Array,
        hno3_ppm: jax.Array,
        hcl_ppm: jax.Array,
        airdens: jax.Array,
        *,
        gas_mw: tuple[float, float, float, float] = (
            MW_SULF_DEFAULT,
            MW_NH3_DEFAULT,
            MW_HNO3_DEFAULT,
            MW_HCL_DEFAULT,
        ),
    ) -> VolInorgGas:
        """Convert gas mixing ratios ``[ppmV]`` to ``VolInorgGas`` ``[ug m^-3]``.

        Args:
            sulf_ppm: ``SULF`` mixing ratio, shape ``(...,)`` ``[ppmV]``.
            nh3_ppm: ``NH3`` mixing ratio, shape ``(...,)`` ``[ppmV]``.
            hno3_ppm: ``HNO3`` mixing ratio, shape ``(...,)`` ``[ppmV]``.
            hcl_ppm: ``HCl`` mixing ratio, shape ``(...,)`` ``[ppmV]``.
            airdens: Dry air density, shape ``(...,)`` ``[kg m^-3]``.
            gas_mw: Molecular weights ``(SULF, NH3, HNO3, HCl)`` ``[g mol^-1]``.

        Returns:
            ``VolInorgGas`` with each field of shape ``(...,)`` ``[ug m^-3]``.
        """
        gasconv = jnp.asarray(airdens, dtype=jnp.float64) * (1.0e3 / MWAIR)
        return cls(
            sulf=jnp.asarray(sulf_ppm, dtype=jnp.float64) * gasconv * gas_mw[0],
            nh3=jnp.asarray(nh3_ppm, dtype=jnp.float64) * gasconv * gas_mw[1],
            hno3=jnp.asarray(hno3_ppm, dtype=jnp.float64) * gasconv * gas_mw[2],
            hcl=jnp.asarray(hcl_ppm, dtype=jnp.float64) * gasconv * gas_mw[3],
        )

    def to_ppm(
        self,
        airdens: jax.Array,
        *,
        gas_mw: tuple[float, float, float, float] = (
            MW_SULF_DEFAULT,
            MW_NH3_DEFAULT,
            MW_HNO3_DEFAULT,
            MW_HCL_DEFAULT,
        ),
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Convert ``VolInorgGas`` ``[ug m^-3]`` back to ``[ppmV]``.

        Args:
            airdens: Dry air density, shape ``(...,)`` ``[kg m^-3]``.
            gas_mw: Molecular weights ``(SULF, NH3, HNO3, HCl)`` ``[g mol^-1]``.

        Returns:
            Tuple ``(sulf_ppm, nh3_ppm, hno3_ppm, hcl_ppm)``, each shape ``(...,)`` ``[ppmV]``.
        """
        gasconv = jnp.asarray(airdens, dtype=jnp.float64) * (1.0e3 / MWAIR)
        return (
            _safe_div(self.sulf, gasconv * gas_mw[0]),
            _safe_div(self.nh3, gasconv * gas_mw[1]),
            _safe_div(self.hno3, gasconv * gas_mw[2]),
            _safe_div(self.hcl, gasconv * gas_mw[3]),
        )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["aero", "gas", "modal_wet", "cgr"],
    meta_fields=[],
)
@dataclass(frozen=True)
class VolInorgResult:
    """Output PyTree returned by :func:`volinorg_step`.

    Attributes:
        aero: Updated prognostic ``AeroState`` with ``mass: (..., n_aerospc, 3) [ug m^-3]``,
            ``num: (..., 3) [# m^-3]``, and dry surface area ``srf: (..., 3) [m^2 m^-3]``
            (matching CMAQ ``UPDATE_AERO``).
        gas: Updated inorganic precursor concentrations ``VolInorgGas``,
            each field shape ``(...,)`` ``[ug m^-3]``.
        modal_wet: Final wet modal size-distribution diagnostics from wet
            ``GETPAR(fixed_sg=True)`` at the end of ``VOLINORG``, all fields
            shape ``(..., 3)``.
        cgr: 3rd-moment sulfate condensational growth rate ``(Aitken, Accum)``
            for downstream mode-merging checks, shape ``(..., 2)`` ``[m^3 m^-3 s^-1]``.
    """

    aero: AeroState
    gas: VolInorgGas
    modal_wet: AeroModalParams
    cgr: jax.Array


# ---------------------------------------------------------------------------
# Physics building blocks: DV_SO4, HCOND3, NEWPART3, Compute_Flux, CALC_H2O
# ---------------------------------------------------------------------------
def calc_dv_so4(temp: jax.Array, pres: jax.Array) -> jax.Array:
    """Compute ambient-corrected molecular diffusivity of ``H2SO4`` vapor.

    Matches CMAQ ``aero_subs.F`` lines 337-338:
    ``DV_SO4 = 9.36e-6 * (101325 / pres) * (temp / 273.16)**1.75``.

    Args:
        temp: Ambient air temperature, shape ``(...,)`` ``[K]``.
        pres: Ambient air pressure, shape ``(...,)`` ``[Pa]``.

    Returns:
        Molecular diffusivity ``dv_so4``, shape ``(...,)`` ``[m^2 s^-1]``.
    """
    t_safe = _safe_clip(jnp.asarray(temp, dtype=jnp.float64), 100.0, 500.0)
    p_safe = _safe_clip(jnp.asarray(pres, dtype=jnp.float64), 100.0, 2.0e6)
    diffcorr = (STDATMPA / p_safe) * jnp.exp(1.75 * jnp.log(ONE_OVER_TICE * t_safe))
    return DIFFSULF * diffcorr


def hcond3(
    am0: jax.Array,
    am1: jax.Array,
    am2: jax.Array,
    dv: jax.Array,
    alpha: float | jax.Array,
    cbar: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Binkowski & Shankar (1995) Eq. A13-A15 harmonic-mean condensation growth factors.

    Ports CMAQ ``mass_transfer.F`` ``HCOND3``. Evaluates the size-dependent
    condensational growth factors for the 2nd and 3rd moments of a lognormal mode.

    Args:
        am0: 0th moment (number concentration), shape ``(...,)`` ``[# m^-3]``.
        am1: 1st moment ``M0 * Dg * exp(0.5 * lnsg^2)``, shape ``(...,)`` ``[m m^-3]``.
        am2: 2nd moment, shape ``(...,)`` ``[m^2 m^-3]``.
        dv: Vapor molecular diffusivity, shape ``(...,)`` ``[m^2 s^-1]``.
        alpha: Accommodation coefficient, scalar or shape ``(...,)`` ``[1]``.
        cbar: Mean molecular speed of vapor, shape ``(...,)`` ``[m s^-1]``.

    Returns:
        Tuple ``(f2, f3)`` each of shape ``(...,)``:
        - ``f2``: 2nd-moment growth factor ``[m^2 m^-3 s^-1]`` (CMAQ ``F(1)``).
        - ``f3``: 3rd-moment growth factor ``[m^3 m^-3 s^-1]`` (CMAQ ``F(2)``).
    """
    gnc2 = _TWOPI * dv * am0
    gnc3 = _TWOPI * dv * am1
    gfm2 = _PI4 * alpha * cbar * am1
    gfm3 = _PI4 * alpha * cbar * am2
    f2 = _safe_div(gnc2 * gfm2, gnc2 + gfm2, floor=1.0e-300, fallback=0.0)
    f3 = _safe_div(gnc3 * gfm3, gnc3 + gfm3, floor=1.0e-300, fallback=0.0)
    return f2, f3


def newpart3(
    rh: jax.Array,
    temp: jax.Array,
    xh2so4: jax.Array,
    so4rate: jax.Array,
    *,
    density_h2so4: float | jax.Array = 1800.0,
    mw_h2so4: float | jax.Array = MW_SULF_DEFAULT,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Vehkamaki et al. (2002) binary ``H2SO4-H2O`` new particle formation (``NEWPART3``).

    Ports CMAQ v6.0 ``npf.F`` ``NEWPART3`` with double-``jnp.where`` safety
    guards at all validity bounds (``NA in [1e4, 1e11] molec cm^-3``,
    ``T in [190.0, 305.15] K``, ``RH in [1e-4, 1.0]``, ``Jnuc in [1e-7, 1e10] cm^-3 s^-1``,
    ``DMDT_so4 <= SO4RATE``, and ``SO4RATE <= 0`` cutoff) so ``jax.grad`` never
    leaks ``NaN`` at cutoff boundaries.

    Args:
        rh: Ambient fractional relative humidity, shape ``(...,)`` ``[1]``.
        temp: Ambient air temperature, shape ``(...,)`` ``[K]``.
        xh2so4: Steady-state gas-phase ``H2SO4`` concentration, shape ``(...,)`` ``[ug m^-3]``.
        so4rate: Gas-phase ``H2SO4`` production rate, shape ``(...,)`` ``[ug m^-3 s^-1]``.
        density_h2so4: Particle sulfate density, scalar ``[kg m^-3]`` (default ``1800.0``).
        mw_h2so4: Molecular weight of ``H2SO4``, scalar ``[g mol^-1]`` (default ``98.0``).

    Returns:
        Tuple ``(dndt, dmdt_so4, dm2dt)``, each of shape ``(...,)``:
        - ``dndt``: Particle number production rate ``[# m^-3 s^-1]``.
        - ``dmdt_so4``: Sulfate mass production rate ``[ug m^-3 s^-1]``.
        - ``dm2dt``: 2nd-moment production rate ``[m^2 m^-3 s^-1]``.
    """
    rh = jnp.asarray(rh, dtype=jnp.float64)
    temp = jnp.asarray(temp, dtype=jnp.float64)
    xh2so4 = jnp.asarray(xh2so4, dtype=jnp.float64)
    so4rate = jnp.asarray(so4rate, dtype=jnp.float64)

    d20 = 2.0e-7  # [cm]
    d20sq = d20 * d20  # [cm^2]
    m2_20 = 1.0e-4 * d20sq  # [m^2]
    v20 = PI * d20 * d20sq / 6.0  # [cm^3]

    sulfmass = 1.0e3 * density_h2so4 * v20  # [ug]
    sulfmass1 = 1.0 / sulfmass  # [ug^-1]

    active = so4rate > 0.0
    so4_pos = jnp.where(active, so4rate, 1.0)

    # Convert H2SO4 [ug m^-3] -> [molec cm^-3] and apply double-where bounds
    na_raw = xh2so4 * 1.0e-6 * AVO * 1.0e-6 / mw_h2so4
    na = _safe_clip(na_raw, 1.0e4, 1.0e11)
    t_c = _safe_clip(temp, 190.0, 305.15)
    rh_c = _safe_clip(rh, 1.0e-4, 1.0)

    t2 = t_c * t_c
    t3 = t_c * t2
    lnrh = _safe_log(rh_c, 1.0e-4)
    lnna = _safe_log(na, 1.0e4)
    lnrh2 = lnrh * lnrh
    lnrh3 = lnrh * lnrh2
    lnna2 = lnna * lnna
    lnna3 = lnna * lnna2

    xstar = (
        0.740997
        - 0.00266379 * t_c
        - 0.00349998 * lnna
        + 0.0000504022 * t_c * lnna
        + 0.00201048 * lnrh
        - 0.000183289 * t_c * lnrh
        + 0.00157407 * lnrh2
        - 0.0000179059 * t_c * lnrh2
        + 0.000184403 * lnrh3
        - 1.50345e-6 * t_c * lnrh3
    )
    inv_xstar = _safe_div(1.0, xstar, floor=1.0e-12, fallback=0.0)

    c_a = 0.14309 + 2.21956 * t_c - 0.0273911 * t2 + 0.0000722811 * t3 + 5.91822 * inv_xstar
    c_b = 0.117489 + 0.462532 * t_c - 0.0118059 * t2 + 0.0000404196 * t3 + 15.7963 * inv_xstar
    c_c = -0.215554 - 0.0810269 * t_c + 0.00143581 * t2 - 4.7758e-6 * t3 - 2.91297 * inv_xstar
    c_d = -3.58856 + 0.049508 * t_c - 0.00021382 * t2 + 3.10801e-7 * t3 - 0.0293333 * inv_xstar
    c_e = 1.14598 - 0.600796 * t_c + 0.00864245 * t2 - 0.0000228947 * t3 - 8.44985 * inv_xstar
    c_f = 2.15855 + 0.0808121 * t_c - 0.000407382 * t2 - 4.01957e-7 * t3 + 0.721326 * inv_xstar
    c_g = 1.6241 - 0.0160106 * t_c + 0.0000377124 * t2 + 3.21794e-8 * t3 - 0.0113255 * inv_xstar
    c_h = 9.71682 - 0.115048 * t_c + 0.000157098 * t2 + 4.00914e-7 * t3 + 0.71186 * inv_xstar
    c_i = -1.05611 + 0.00903378 * t_c - 0.0000198417 * t2 + 2.46048e-8 * t3 - 0.0579087 * inv_xstar
    c_j = -0.148712 + 0.00283508 * t_c - 9.24619e-6 * t2 + 5.00427e-9 * t3 - 0.0127081 * inv_xstar

    xfac = (
        c_a
        + c_b * lnrh
        + c_c * lnrh2
        + c_d * lnrh3
        + c_e * lnna
        + c_f * lnrh * lnna
        + c_g * lnrh2 * lnna
        + c_h * lnna2
        + c_i * lnrh * lnna2
        + c_j * lnna3
    )

    # Safe exp + double-where clip on [1e-7, 1e10] cm^-3 s^-1
    jnuc = _safe_clip(_safe_exp(xfac, lo=-300.0, hi=300.0), 1.0e-7, 1.0e10)
    dndt_raw = jnuc * 1.0e6
    dmdt_raw = sulfmass * dndt_raw

    capped = dmdt_raw > so4_pos
    dmdt_so4 = jnp.where(capped, so4_pos, dmdt_raw)
    dndt = jnp.where(capped, so4_pos * sulfmass1, dndt_raw)
    dm2dt = dndt * m2_20

    return (
        jnp.where(active, dndt, 0.0),
        jnp.where(active, dmdt_so4, 0.0),
        jnp.where(active, dm2dt, 0.0),
    )


def compute_flux(
    cgas_ugm3: jax.Array,
    cvap_molm3: jax.Array,
    cond_rate: jax.Array,
    hplus_molm3: jax.Array,
    so4_cond_rate_ugm3s: jax.Array,
    *,
    gas_mw: tuple[float, float, float, float] = (
        MW_SULF_DEFAULT,
        MW_NH3_DEFAULT,
        MW_HNO3_DEFAULT,
        MW_HCL_DEFAULT,
    ),
) -> jax.Array:
    """Pilinis et al. (2000) ``H+``-flux-limited inorganic condensation/evaporation fluxes.

    Ports CMAQ ``mass_transfer.F`` ``Compute_Flux`` branchlessly with safe
    quadratic root evaluation (double-``jnp.where`` + safe ``sqrt`` + Citardauq
    cancellation-free form) so ``jax.grad`` produces zero ``NaN`` even at
    discriminant ``0`` or vanishing vapor pressures.

    Args:
        cgas_ugm3: Ambient gas concentrations ``(SULF, NH3, HNO3, HCl)``,
            shape ``(..., 4)`` ``[ug m^-3]``.
        cvap_molm3: Equilibrium surface vapor concentrations ``(NH3, HNO3, HCl)``
            from reverse ISORROPIA II, shape ``(..., 3)`` ``[mol m^-3]``.
        cond_rate: 3rd-moment condensation rate factor ``GRFAC2`` for the mode,
            shape ``(...,)`` ``[s^-1]``.
        hplus_molm3: Aerosol ``H+`` concentration ``aerliq[..., 0]`` from reverse
            ISORROPIA II, shape ``(...,)`` ``[mol m^-3]``.
        so4_cond_rate_ugm3s: ``H2SO4`` condensation rate to the mode (``CONDSO4``),
            shape ``(...,)`` ``[ug H2SO4 m^-3 s^-1]``.
        gas_mw: Gas molecular weights ``(SULF, NH3, HNO3, HCl)`` ``[g mol^-1]``.

    Returns:
        Molar condensation/evaporation fluxes ``j_flux`` for
        ``(H2SO4, NH3, HNO3, HCl)``, shape ``(..., 4)`` ``[mol m^-3 s^-1]``
        (positive = condensation onto aerosol, negative = evaporation to gas).
    """
    cgas_ugm3 = jnp.asarray(cgas_ugm3, dtype=jnp.float64)
    cvap_molm3 = jnp.asarray(cvap_molm3, dtype=jnp.float64)
    cond_rate = jnp.asarray(cond_rate, dtype=jnp.float64)
    hplus_molm3 = jnp.asarray(hplus_molm3, dtype=jnp.float64)
    so4_cond_rate_ugm3s = jnp.asarray(so4_cond_rate_ugm3s, dtype=jnp.float64)

    mw_vec = jnp.asarray(gas_mw, dtype=jnp.float64)
    cinf_nh3 = cgas_ugm3[..., 1] * 1.0e-6 / mw_vec[1]
    cinf_hno3 = cgas_ugm3[..., 2] * 1.0e-6 / mw_vec[2]
    cinf_hcl = cgas_ugm3[..., 3] * 1.0e-6 / mw_vec[3]

    ceq_nh3 = cvap_molm3[..., 0]
    ceq_hno3 = cvap_molm3[..., 1]
    ceq_hcl = cvap_molm3[..., 2]

    j_h2so4 = so4_cond_rate_ugm3s * 1.0e-6 / mw_vec[0]
    j_nh3_raw = cond_rate * (cinf_nh3 - ceq_nh3)
    j_hno3_raw = cond_rate * (cinf_hno3 - ceq_hno3)
    j_hcl_raw = cond_rate * (cinf_hcl - ceq_hcl)

    cinf_h2so4 = _safe_div(j_h2so4, cond_rate, floor=1.0e-300, fallback=0.0)

    hlim_mag = AFACT_HLIM * hplus_molm3
    hflux = 2.0 * j_h2so4 + j_hno3_raw + j_hcl_raw - j_nh3_raw
    need_limit = (jnp.abs(hflux) > hlim_mag) & (cond_rate > 1.0e-300)

    hlim_signed = jnp.where(hflux >= 0.0, hlim_mag, -hlim_mag)

    # Solve aa * Qk^2 + bb * Qk + cc = 0 (aa >= 0, cc <= 0)
    aa = ceq_hcl + ceq_hno3
    bb = (
        _safe_div(hlim_signed, cond_rate, floor=1.0e-300, fallback=0.0)
        + cinf_nh3
        - cinf_hno3
        - cinf_hcl
        - 2.0 * cinf_h2so4
    )
    cc = -ceq_nh3

    # Safe quadratic discriminant and roots (double-where guarded at disc == 0)
    disc = bb * bb - 4.0 * aa * cc
    disc_pos = disc > 0.0
    sqrt_disc = _safe_sqrt(jnp.where(disc_pos, disc, 0.0))

    aa_small = aa < SMALL_FLUX
    cc_small = (-cc) < SMALL_FLUX

    # Branch 1: aa < small & bb > 0 -> -cc / bb
    qk_b1 = _safe_div(-cc, bb, floor=1.0e-300, fallback=0.0)
    # Branch 3: -cc < small & bb < 0 -> -bb / aa
    qk_b3 = _safe_div(-bb, aa, floor=1.0e-300, fallback=0.0)
    # Branch 5: general quadratic positive root (Citardauq when bb > 0 for precision)
    denom_pos = bb + sqrt_disc
    qk_cit = _safe_div(-2.0 * cc, denom_pos, floor=1.0e-300, fallback=0.0)
    qk_std = _safe_div(-bb + sqrt_disc, 2.0 * aa, floor=1.0e-300, fallback=0.0)
    qk_gen = jnp.where(disc >= 0.0, jnp.where(bb > 0.0, qk_cit, qk_std), 0.0)

    qk = jnp.where(
        aa_small,
        jnp.where(bb > 0.0, qk_b1, 0.0),
        jnp.where(cc_small, jnp.where(bb < 0.0, qk_b3, 0.0), qk_gen),
    )

    use_qk = need_limit & (qk > SMALL_FLUX)
    safe_qk = jnp.where(use_qk, qk, 1.0)

    j_nh3_mod = cond_rate * (cinf_nh3 - ceq_nh3 / safe_qk)
    j_hno3_mod = cond_rate * (cinf_hno3 - ceq_hno3 * safe_qk)
    j_hcl_mod = cond_rate * (cinf_hcl - ceq_hcl * safe_qk)

    return jnp.stack(
        [
            j_h2so4,
            jnp.where(use_qk, j_nh3_mod, j_nh3_raw),
            jnp.where(use_qk, j_hno3_mod, j_hno3_raw),
            jnp.where(use_qk, j_hcl_mod, j_hcl_raw),
        ],
        axis=-1,
    )


def _calc_h2o_ugm3(
    wi: jax.Array,
    rhi: jax.Array,
    *,
    reverse_mode: str = "exact",
    temp: jax.Array | None = None,
) -> jax.Array:
    """Compute modal aerosol water ``AH2O`` ``[ug m^-3]`` matching CMAQ ``CALC_H2O``.

    Uses ``isorropia.calc_zsr_water(..., mode_reverse=True, reverse_mode=reverse_mode)``
    (C1 PCHIP ZSR tables) and mirrors CMAQ ``CALC_H2O``
    (``mass_transfer.F:1477-1481, 1738-1739``) and ``CFAC_AER_INV(KH2O) = 1e6 * 18.0153``
    (``mass_transfer.F:370``).

    Args:
        wi: Modal inorganic composition ``(Na, SO4, NH4, NO3, Cl, Ca, K, Mg)``,
            shape ``(8,)`` ``[mol m^-3]``.
        rhi: Clamped relative humidity ``min(0.95, RH)``, shape ``()`` ``[1]``.
        reverse_mode: ``'cmaq'`` matches CMAQ v6.0 ``CALC_H2O`` salt pairing;
            ``'exact'`` keeps the branchless residual-Ca pairing.
        temp: Optional ambient temperature ``[K]`` for ``GETSC`` DRH thresholds.

    Returns:
        Aerosol liquid water mass ``ah2o``, shape ``()`` ``[ug m^-3]``.
    """
    wi_pos = _clip_nonneg(wi)
    tot = jnp.sum(wi_pos)
    water_kg = calc_zsr_water(
        wi_pos, rhi, w_regime=None, mode_reverse=True, reverse_mode=reverse_mode, temp=temp
    )
    h2o_mol = jnp.where(tot <= SMALL_H2O, SMALL_H2O, water_kg / MW_H2O_ZSR_KG)
    return h2o_mol * (1.0e6 * MWWAT)


def _getpar_wet_fixed_sg_mode(
    m0_in: jax.Array,
    sum_m3_wet: jax.Array,
    sum_mass_wet: jax.Array,
    lnsg: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-mode wet ``GETPAR(fixed_sg=True)`` matching ``getpar.f:127-180``.

    Args:
        m0_in: Input 0th moment ``M0``, shape ``()`` ``[# m^-3]``.
        sum_m3_wet: Wet 3rd moment sum, shape ``()`` ``[m^3 m^-3]``.
        sum_mass_wet: Wet active mass sum, shape ``()`` ``[ug m^-3]``.
        lnsg: Fixed ``ln(sigma_g)``, shape ``()`` ``[1]``.

    Returns:
        Tuple ``(m0_out, m2_out, m3_out, dg_out, dens_out)``, each shape ``()``.
    """
    m3_out = _safe_floor(sum_m3_wet, MIN_M3CONC)
    dens_out = _safe_floor(1.0e-9 * F6PI * sum_mass_wet / m3_out, DENSMIN)

    l2sg = lnsg * lnsg
    log_m0_in = _safe_log(m0_in, MIN_NUMCONC)
    log_m3 = _safe_log(m3_out, MIN_M3CONC)
    xfsum = _ONE3 * log_m0_in + _TWO3 * log_m3
    m2_out = jnp.exp(xfsum - l2sg)

    es36 = jnp.exp(4.5 * l2sg)
    m0_min_diam = m3_out / (1.0e-12 * es36)
    m0_out = _safe_floor(m0_in, m0_min_diam)
    dg_out = jnp.exp(_ONE3 * (log_m3 - _safe_log(m0_out, MIN_NUMCONC) - 4.5 * l2sg))
    return m0_out, m2_out, m3_out, dg_out, dens_out


# ---------------------------------------------------------------------------
# Shared single-cell / batched VOLINORG building blocks (enables batched ISORROPIA)
# ---------------------------------------------------------------------------
def _volinorg_pre_single(
    table: AeroTable,
    state: AeroState,
    gas: VolInorgGas,
    temp: jax.Array,
    pres: jax.Array,
    rh: jax.Array,
    dt: jax.Array,
    so4rate: jax.Array,
    *,
    minchk: bool,
    gas_mw: tuple[float, float, float, float],
):
    """Phase 1 (pre-coarse): wet GETPAR, HCOND3, Vehkamaki NEWPART3, coarse cations."""
    i_so4 = table.aso4_idx
    i_no3 = table.ano3_idx
    i_cl = table.acl_idx
    i_nh4 = table.anh4_idx
    i_na = table.ana_idx
    i_mg = table.amg_idx
    i_k = table.ak_idx
    i_ca = table.aca_idx
    i_h2o = table.ah2o_idx
    i_soil = table.asoil_idx
    i_cors = table.acors_idx
    i_seacat = table.aseacat_idx

    mw_sulf_g = gas_mw[0]
    m3_fac_so4 = table.m3_factor[i_so4]

    # 1. Extract sanitized aerosol mass and diagnose initial wet GETPAR(.FALSE.)
    mass0 = sanitize_aero_mass(table, state.mass, minchk=minchk)  # (n_aerospc, 3)
    modal0 = getpar(table, state, wet=True, fixed_sg=False, minchk=minchk)

    # 2. Coarse-mode activation gate (mass_transfer.F L418-427)
    is_ionic = (~table.is_tracer) & (table.charge != 0.0) & table.mode_present[:, ICOR]
    coarse_ionic_mass = jnp.sum(jnp.where(is_ionic, mass0[:, ICOR], 0.0))
    do_coarse_mt = (coarse_ionic_mass >= COARSE_CUTOFF) & (rh >= COARSE_RH_MIN)

    rhi = jnp.where(rh <= RH_ISO_MAX, rh, RH_ISO_MAX)
    rhi = _safe_floor(rhi, 1.0e-4)
    t_safe = _safe_clip(temp, 150.0, 400.0)
    dv_so4 = calc_dv_so4(t_safe, pres)

    # Initial charge-balance H+ [umol m^-3] per mode (mass_transfer.F L430-437)
    non_tracer = (~table.is_tracer)[:, None] & table.mode_present  # (n_aerospc, 3)
    hplus_init = jnp.sum(
        jnp.where(
            non_tracer,
            -table.charge[:, None] * mass0 * table.mwinv[:, None],
            0.0,
        ),
        axis=0,
    )  # (3,) [umol m^-3]

    # 3. Initial HCOND3 & Vehkamaki NEWPART3 (mass_transfer.F L448-571)
    am0_init = modal0.m0
    am1_init = modal0.m0 * modal0.dg * jnp.exp(0.5 * modal0.lnsg * modal0.lnsg)
    am2_init = modal0.m2

    cofcbar_so4 = math.sqrt(8.0 * RGASUNIV / (PI * mw_sulf_g * 1.0e-3))
    cbar_so4 = cofcbar_so4 * jnp.sqrt(t_safe)

    grfac1_all, grfac2_all = hcond3(am0_init, am1_init, am2_init, dv_so4, ALPHSULF, cbar_so4)
    grfac2 = grfac2_all.at[ICOR].set(jnp.where(do_coarse_mt, grfac2_all[ICOR], 0.0))

    # NPF when so4rate > 0
    fconc_so4_tot = jnp.sum(grfac2)
    xh2so4_raw = _safe_div(so4rate, fconc_so4_tot, floor=1.0e-300, fallback=CONMIN)
    xh2so4 = _safe_floor(xh2so4_raw, CONMIN)
    dndt, dmdt_so4, _dm2dt = newpart3(
        rh,
        t_safe,
        xh2so4,
        so4rate,
        density_h2so4=table.density[i_so4],
        mw_h2so4=mw_sulf_g,
    )
    scondrate = _clip_nonneg(so4rate - dmdt_so4)

    fconcm1_so4 = _safe_div(1.0, fconc_so4_tot, floor=1.0e-300, fallback=0.0)
    omega_at_so4 = fconcm1_so4 * grfac2[IAIT]
    omega_ac_so4 = fconcm1_so4 * grfac2[IACC]

    cgr = jnp.stack(
        [
            m3_fac_so4 * scondrate * omega_at_so4,
            m3_fac_so4 * scondrate * omega_ac_so4,
        ]
    )  # (2,) [m^3 m^-3 s^-1]

    condso4_i = omega_at_so4 * scondrate
    condso4_j = jnp.where(do_coarse_mt, omega_ac_so4 * scondrate, scondrate - condso4_i)
    condso4_k = jnp.where(do_coarse_mt, scondrate - (condso4_i + condso4_j), 0.0)

    # 4. Unpack coarse-mode non-volatile cations from ASEACAT, ASOIL, ACORS
    # (mass_transfer.F L607-640)
    c_seacat_k = mass0[i_seacat, ICOR]
    c_soil_k = mass0[i_soil, ICOR]
    c_cors_k = mass0[i_cors, ICOR]

    c_na_k = (
        mass0[i_na, ICOR]
        + c_seacat_k * ASCAT_NA_FAC
        + (c_soil_k / ASOIL_RENORM) * ASOIL_NA_FAC
        + (c_cors_k / ACORSEM_RENORM) * ACORS_NA_FAC
    )
    c_mg_k = (
        mass0[i_mg, ICOR]
        + c_seacat_k * ASCAT_MG_FAC
        + (c_soil_k / ASOIL_RENORM) * ASOIL_MG_FAC
        + (c_cors_k / ACORSEM_RENORM) * ACORS_MG_FAC
    )
    c_k_k = (
        mass0[i_k, ICOR]
        + c_seacat_k * ASCAT_K_FAC
        + (c_soil_k / ASOIL_RENORM) * ASOIL_K_FAC
        + (c_cors_k / ACORSEM_RENORM) * ACORS_K_FAC
    )
    c_ca_k = (
        mass0[i_ca, ICOR]
        + c_seacat_k * ASCAT_CA_FAC
        + (c_soil_k / ASOIL_RENORM) * ASOIL_CA_FAC
        + (c_cors_k / ACORSEM_RENORM) * ACORS_CA_FAC
    )

    is_coarse_semivol = (
        (jnp.arange(table.n_aerospc) == i_so4)
        | (jnp.arange(table.n_aerospc) == i_nh4)
        | (jnp.arange(table.n_aerospc) == i_no3)
        | (jnp.arange(table.n_aerospc) == i_cl)
        | (jnp.arange(table.n_aerospc) == i_h2o)
    )
    coarse_other_mask = table.wet_mass_mask[:, ICOR] & (~is_coarse_semivol)
    coarse_other_m3 = jnp.sum(jnp.where(coarse_other_mask, mass0[:, ICOR] * table.m3_factor, 0.0))
    coarse_other_mass = jnp.sum(jnp.where(coarse_other_mask, mass0[:, ICOR], 0.0))

    init_carry = (
        mass0[i_so4, ICOR],
        mass0[i_nh4, ICOR],
        mass0[i_no3, ICOR],
        mass0[i_cl, ICOR],
        mass0[i_h2o, ICOR],
        jnp.asarray(gas.nh3, dtype=jnp.float64),
        jnp.asarray(gas.hno3, dtype=jnp.float64),
        jnp.asarray(gas.hcl, dtype=jnp.float64),
        modal0.m0[ICOR],
        modal0.m2[ICOR],
        modal0.dg[ICOR],
        hplus_init[ICOR],
    )
    ctx = (
        mass0,
        modal0,
        do_coarse_mt,
        rhi,
        t_safe,
        dv_so4,
        cbar_so4,
        grfac2,
        dndt,
        dmdt_so4,
        cgr,
        condso4_i,
        condso4_j,
        condso4_k,
        c_na_k,
        c_mg_k,
        c_k_k,
        c_ca_k,
        coarse_other_m3,
        coarse_other_mass,
        modal0.lnsg[ICOR],
        jnp.asarray(gas.sulf, dtype=jnp.float64),
        dt,
    )
    return ctx, init_carry


def _volinorg_coarse_prep_single(
    table: AeroTable,
    step_idx: jax.Array,
    carry,
    ctx,
    *,
    dt_substep_max: float,
    n_substeps: int,
    gas_mw: tuple[float, float, float, float],
):
    """Prepare coarse-mode reverse ISORROPIA inputs for one dynamic sub-step."""
    (
        c_so4_k,
        c_nh4_k,
        c_no3_k,
        c_cl_k,
        _c_h2o_k,
        _cg_nh3,
        _cg_hno3,
        _cg_hcl,
        m0_k,
        m2_k,
        dg_k,
        _hplus_k,
    ) = carry
    (
        _mass0,
        _modal0,
        do_coarse_mt,
        rhi,
        t_safe,
        dv_so4,
        cbar_so4,
        _grfac2,
        _dndt,
        _dmdt_so4,
        _cgr,
        _condso4_i,
        _condso4_j,
        condso4_k,
        c_na_k,
        c_mg_k,
        c_k_k,
        c_ca_k,
        _coarse_other_m3,
        _coarse_other_mass,
        lnsg_k_fixed,
        _cgas_sulf0,
        dt,
    ) = ctx

    mw_so4 = table.mw[table.aso4_idx]
    mw_nh4 = table.mw[table.anh4_idx]
    mw_no3 = table.mw[table.ano3_idx]
    mw_cl = table.mw[table.acl_idx]
    mw_na = table.mw[table.ana_idx]
    mw_mg = table.mw[table.amg_idx]
    mw_k = table.mw[table.ak_idx]
    mw_ca = table.mw[table.aca_idx]
    mw_ratio_so4_inv = mw_so4 / gas_mw[0]

    t_rem = dt - step_idx.astype(jnp.float64) * dt_substep_max
    is_last = step_idx == (n_substeps - 1)
    tstep = jnp.where(
        is_last,
        _clip_nonneg(t_rem),
        _safe_clip(t_rem, 0.0, dt_substep_max),
    )
    active = do_coarse_mt & (tstep > 0.0)
    tstep_safe = jnp.where(active, tstep, 1.0)

    am1_k = m0_k * dg_k * jnp.exp(0.5 * lnsg_k_fixed * lnsg_k_fixed)
    _, gf2_k = hcond3(m0_k, am1_k, m2_k, dv_so4, ALPHSULF, cbar_so4)

    c_so4_new = c_so4_k + condso4_k * tstep_safe * mw_ratio_so4_inv
    wi_rev = jnp.array(
        [
            c_na_k * (1.0e-6 / mw_na),
            c_so4_new * (1.0e-6 / mw_so4),
            c_nh4_k * (1.0e-6 / mw_nh4),
            c_no3_k * (1.0e-6 / mw_no3),
            c_cl_k * (1.0e-6 / mw_cl),
            c_ca_k * (1.0e-6 / mw_ca),
            c_k_k * (1.0e-6 / mw_k),
            c_mg_k * (1.0e-6 / mw_mg),
        ],
        dtype=jnp.float64,
    )
    wi_rev_safe = jnp.where(active, wi_rev, _DUMMY_COARSE_WI)
    rhi_safe = jnp.where(active, rhi, 0.90)
    t_rev_safe = jnp.where(active, t_safe, 298.15)
    return active, tstep_safe, gf2_k, c_so4_new, wi_rev_safe, rhi_safe, t_rev_safe


def _volinorg_coarse_post_single(
    table: AeroTable,
    carry,
    ctx,
    active: jax.Array,
    tstep_safe: jax.Array,
    gf2_k: jax.Array,
    c_so4_new: jax.Array,
    rhi_safe: jax.Array,
    iso_rev_gas: jax.Array,
    iso_rev_h_plus: jax.Array,
    *,
    gas_mw: tuple[float, float, float, float],
    stop_grad_coarse_rev: bool = False,
    reverse_mode: str = "exact",
):
    """Apply Pilinis et al. (2000) coarse mass-transfer update after reverse ISORROPIA."""
    (
        _c_so4_k,
        c_nh4_k,
        c_no3_k,
        c_cl_k,
        _c_h2o_k,
        cg_nh3,
        cg_hno3,
        cg_hcl,
        m0_k,
        _m2_k,
        _dg_k,
        _hplus_k,
    ) = carry
    (
        _mass0,
        _modal0,
        _do_coarse_mt,
        _rhi,
        _t_safe,
        _dv_so4,
        _cbar_so4,
        _grfac2,
        _dndt,
        _dmdt_so4,
        _cgr,
        _condso4_i,
        _condso4_j,
        condso4_k,
        c_na_k,
        c_mg_k,
        c_k_k,
        c_ca_k,
        coarse_other_m3,
        coarse_other_mass,
        lnsg_k_fixed,
        cgas_sulf0,
        _dt,
    ) = ctx

    i_so4 = table.aso4_idx
    i_no3 = table.ano3_idx
    i_cl = table.acl_idx
    i_nh4 = table.anh4_idx
    i_mg = table.amg_idx
    i_k = table.ak_idx
    i_ca = table.aca_idx
    i_h2o = table.ah2o_idx
    i_seacat = table.aseacat_idx

    mw_so4 = table.mw[i_so4]
    mw_nh4 = table.mw[i_nh4]
    mw_no3 = table.mw[i_no3]
    mw_cl = table.mw[i_cl]
    mw_mg = table.mw[i_mg]
    mw_k = table.mw[i_k]
    mw_ca = table.mw[i_ca]
    mw_seacat = table.mw[i_seacat]

    _, mw_nh3_g, mw_hno3_g, mw_hcl_g = gas_mw
    cfac_so4 = 1.0e-6 / mw_so4
    cfac_nh4 = 1.0e-6 / mw_nh4
    cfac_no3 = 1.0e-6 / mw_no3
    cfac_cl = 1.0e-6 / mw_cl
    cfac_mg = 1.0e-6 / mw_mg
    cfac_k = 1.0e-6 / mw_k
    cfac_ca = 1.0e-6 / mw_ca
    cfac_seacat = 1.0e-6 / MW_ASEACAT_ISO

    cfac_nh4_inv = 1.0e6 * mw_nh4
    cfac_no3_inv = 1.0e6 * mw_no3
    cfac_cl_inv = 1.0e6 * mw_cl
    mw_ratio_nh3 = mw_nh3_g / mw_nh4
    mw_ratio_hno3 = mw_hno3_g / mw_no3
    mw_ratio_hcl = mw_hcl_g / mw_cl

    m3_fac_so4 = table.m3_factor[i_so4]
    m3_fac_nh4 = table.m3_factor[i_nh4]
    m3_fac_no3 = table.m3_factor[i_no3]
    m3_fac_cl = table.m3_factor[i_cl]
    m3_fac_h2o = table.m3_factor[i_h2o]

    iso_rev_gas_eff = jax.lax.stop_gradient(iso_rev_gas) if stop_grad_coarse_rev else iso_rev_gas
    iso_rev_h_plus_eff = (
        jax.lax.stop_gradient(iso_rev_h_plus) if stop_grad_coarse_rev else iso_rev_h_plus
    )
    trust_iso = jnp.all(iso_rev_gas_eff >= 0.0)
    cgas_vec = jnp.array([cgas_sulf0, cg_nh3, cg_hno3, cg_hcl], dtype=jnp.float64)
    j_flux = compute_flux(
        cgas_vec,
        iso_rev_gas_eff,
        gf2_k,
        iso_rev_h_plus_eff,
        condso4_k,
        gas_mw=gas_mw,
    )
    j_nh3 = jnp.where(trust_iso, j_flux[1], 0.0)
    j_hno3 = jnp.where(trust_iso, j_flux[2], 0.0)
    j_hcl = jnp.where(trust_iso, j_flux[3], 0.0)

    max_j_nh3 = cg_nh3 / (tstep_safe * cfac_nh4_inv * mw_ratio_nh3)
    max_j_hno3 = cg_hno3 / (tstep_safe * cfac_no3_inv * mw_ratio_hno3)
    max_j_hcl = cg_hcl / (tstep_safe * cfac_cl_inv * mw_ratio_hcl)

    j_nh3 = jnp.where(j_nh3 > max_j_nh3, max_j_nh3, j_nh3)
    j_hno3 = jnp.where(j_hno3 > max_j_hno3, max_j_hno3, j_hno3)
    j_hcl = jnp.where(j_hcl > max_j_hcl, max_j_hcl, j_hcl)

    c_nh4_new = _clip_nonneg(c_nh4_k + j_nh3 * tstep_safe * cfac_nh4_inv)
    c_no3_new = _clip_nonneg(c_no3_k + j_hno3 * tstep_safe * cfac_no3_inv)
    c_cl_new = _clip_nonneg(c_cl_k + j_hcl * tstep_safe * cfac_cl_inv)

    hplus_new = (
        -(table.charge[i_seacat] * c_na_k / mw_seacat)
        - (table.charge[i_so4] * c_so4_new / mw_so4)
        - (table.charge[i_nh4] * c_nh4_new / mw_nh4)
        - (table.charge[i_no3] * c_no3_new / mw_no3)
        - (table.charge[i_cl] * c_cl_new / mw_cl)
        - (table.charge[i_mg] * c_mg_k / mw_mg)
        - (table.charge[i_k] * c_k_k / mw_k)
        - (table.charge[i_ca] * c_ca_k / mw_ca)
    )

    wi_h2o = jnp.array(
        [
            c_na_k * cfac_seacat,
            c_so4_new * cfac_so4,
            c_nh4_new * cfac_nh4,
            c_no3_new * cfac_no3,
            c_cl_new * cfac_cl,
            c_ca_k * cfac_ca,
            c_k_k * cfac_k,
            c_mg_k * cfac_mg,
        ],
        dtype=jnp.float64,
    )
    c_h2o_new = _calc_h2o_ugm3(wi_h2o, rhi_safe, reverse_mode=reverse_mode, temp=_t_safe)

    cg_nh3_new = _clip_nonneg(cg_nh3 + mw_ratio_nh3 * (c_nh4_k - c_nh4_new))
    cg_hno3_new = _clip_nonneg(cg_hno3 + mw_ratio_hno3 * (c_no3_k - c_no3_new))
    cg_hcl_new = _clip_nonneg(cg_hcl + mw_ratio_hcl * (c_cl_k - c_cl_new))

    sum_m3_wet_k = (
        coarse_other_m3
        + c_so4_new * m3_fac_so4
        + c_nh4_new * m3_fac_nh4
        + c_no3_new * m3_fac_no3
        + c_cl_new * m3_fac_cl
        + c_h2o_new * m3_fac_h2o
    )
    sum_mass_wet_k = (
        coarse_other_mass + c_so4_new + c_nh4_new + c_no3_new + c_cl_new + c_h2o_new
    )
    m0_k_new, m2_k_new, _m3_k_new, dg_k_new, _ = _getpar_wet_fixed_sg_mode(
        m0_k, sum_m3_wet_k, sum_mass_wet_k, lnsg_k_fixed
    )

    new_carry = (
        c_so4_new,
        c_nh4_new,
        c_no3_new,
        c_cl_new,
        c_h2o_new,
        cg_nh3_new,
        cg_hno3_new,
        cg_hcl_new,
        m0_k_new,
        m2_k_new,
        dg_k_new,
        hplus_new,
    )
    return jax.tree_util.tree_map(lambda n, o: jnp.where(active, n, o), new_carry, carry)


def _volinorg_fine_prep_single(
    table: AeroTable,
    carry_fin,
    ctx,
    *,
    gas_mw: tuple[float, float, float, float],
):
    """Build fine-mode total inorganic vector ``wi_fine`` for forward ISORROPIA."""
    (
        _c_so4_k_fin,
        _c_nh4_k_fin,
        _c_no3_k_fin,
        _c_cl_k_fin,
        _c_h2o_k_fin,
        cg_nh3_mid,
        cg_hno3_mid,
        cg_hcl_mid,
        _m0_k_fin,
        _m2_k_wet_mid,
        _dg_k_mid,
        _hplus_k_fin,
    ) = carry_fin
    (
        mass0,
        _modal0,
        _do_coarse_mt,
        rhi,
        t_safe,
        _dv_so4,
        _cbar_so4,
        _grfac2,
        _dndt,
        dmdt_so4,
        _cgr,
        condso4_i,
        condso4_j,
        _condso4_k,
        _c_na_k,
        _c_mg_k,
        _c_k_k,
        _c_ca_k,
        _coarse_other_m3,
        _coarse_other_mass,
        _lnsg_k_fixed,
        _cgas_sulf0,
        dt,
    ) = ctx

    i_so4 = table.aso4_idx
    i_no3 = table.ano3_idx
    i_cl = table.acl_idx
    i_nh4 = table.anh4_idx
    i_na = table.ana_idx
    i_mg = table.amg_idx
    i_k = table.ak_idx
    i_ca = table.aca_idx

    mw_sulf_g, mw_nh3_g, mw_hno3_g, mw_hcl_g = gas_mw
    mw_so4 = table.mw[i_so4]
    mw_ratio_so4_inv = mw_so4 / mw_sulf_g

    wi_fine = jnp.array(
        [
            (mass0[i_na, IAIT] + mass0[i_na, IACC]) * (1.0e-6 / table.mw[i_na]),
            (
                mass0[i_so4, IAIT]
                + mass0[i_so4, IACC]
                + (dmdt_so4 + condso4_i + condso4_j) * dt * mw_ratio_so4_inv
            )
            * (1.0e-6 / mw_so4),
            (mass0[i_nh4, IAIT] + mass0[i_nh4, IACC]) * (1.0e-6 / table.mw[i_nh4])
            + cg_nh3_mid * (1.0e-6 / mw_nh3_g),
            (mass0[i_no3, IAIT] + mass0[i_no3, IACC]) * (1.0e-6 / table.mw[i_no3])
            + cg_hno3_mid * (1.0e-6 / mw_hno3_g),
            (mass0[i_cl, IAIT] + mass0[i_cl, IACC]) * (1.0e-6 / table.mw[i_cl])
            + cg_hcl_mid * (1.0e-6 / mw_hcl_g),
            (mass0[i_ca, IAIT] + mass0[i_ca, IACC]) * (1.0e-6 / table.mw[i_ca]),
            (mass0[i_k, IAIT] + mass0[i_k, IACC]) * (1.0e-6 / table.mw[i_k]),
            (mass0[i_mg, IAIT] + mass0[i_mg, IACC]) * (1.0e-6 / table.mw[i_mg]),
        ],
        dtype=jnp.float64,
    )
    return wi_fine, rhi, t_safe


def _volinorg_fine_post_single(
    table: AeroTable,
    carry_fin,
    ctx,
    wi_fine: jax.Array,
    iso_fwd_gas: jax.Array,
    iso_fwd_h_plus: jax.Array,
    *,
    minchk: bool,
    gas_mw: tuple[float, float, float, float],
    reverse_mode: str = "exact",
) -> VolInorgResult:
    """Finalize fine-mode modal partitioning, LWC, GETPAR, gas closure, and dry SRF."""
    (
        c_so4_k_fin,
        c_nh4_k_fin,
        c_no3_k_fin,
        c_cl_k_fin,
        c_h2o_k_fin,
        cg_nh3_mid,
        cg_hno3_mid,
        cg_hcl_mid,
        m0_k_fin,
        _m2_k_wet_mid,
        _dg_k_mid,
        hplus_k_fin,
    ) = carry_fin
    (
        mass0,
        modal0,
        _do_coarse_mt,
        rhi,
        _t_safe,
        _dv_so4,
        _cbar_so4,
        grfac2,
        dndt,
        dmdt_so4,
        cgr,
        condso4_i,
        condso4_j,
        _condso4_k,
        _c_na_k,
        _c_mg_k,
        _c_k_k,
        _c_ca_k,
        _coarse_other_m3,
        _coarse_other_mass,
        _lnsg_k_fixed,
        cgas_sulf0,
        dt,
    ) = ctx

    i_so4 = table.aso4_idx
    i_no3 = table.ano3_idx
    i_cl = table.acl_idx
    i_nh4 = table.anh4_idx
    i_na = table.ana_idx
    i_mg = table.amg_idx
    i_k = table.ak_idx
    i_ca = table.aca_idx
    i_h2o = table.ah2o_idx
    i_h3op = table.ah3op_idx

    mw_so4 = table.mw[i_so4]
    mw_nh4 = table.mw[i_nh4]
    mw_no3 = table.mw[i_no3]
    mw_cl = table.mw[i_cl]
    mw_na = table.mw[i_na]
    mw_mg = table.mw[i_mg]
    mw_k = table.mw[i_k]
    mw_ca = table.mw[i_ca]
    mw_h3op = table.mw[i_h3op]

    mw_sulf_g, mw_nh3_g, mw_hno3_g, mw_hcl_g = gas_mw
    cfac_so4 = 1.0e-6 / mw_so4
    cfac_nh4 = 1.0e-6 / mw_nh4
    cfac_no3 = 1.0e-6 / mw_no3
    cfac_cl = 1.0e-6 / mw_cl
    cfac_na = 1.0e-6 / mw_na
    cfac_mg = 1.0e-6 / mw_mg
    cfac_k = 1.0e-6 / mw_k
    cfac_ca = 1.0e-6 / mw_ca

    cfac_nh4_inv = 1.0e6 * mw_nh4
    cfac_no3_inv = 1.0e6 * mw_no3
    cfac_cl_inv = 1.0e6 * mw_cl

    cfac_nh3_g = 1.0e-6 / mw_nh3_g
    cfac_hno3_g = 1.0e-6 / mw_hno3_g
    cfac_hcl_g = 1.0e-6 / mw_hcl_g

    mw_ratio_so4 = mw_sulf_g / mw_so4
    mw_ratio_so4_inv = mw_so4 / mw_sulf_g
    mw_ratio_nh3 = mw_nh3_g / mw_nh4
    mw_ratio_hno3 = mw_hno3_g / mw_no3
    mw_ratio_hcl = mw_hcl_g / mw_cl

    c_so4_i0, c_so4_j0 = mass0[i_so4, IAIT], mass0[i_so4, IACC]
    c_nh4_i0, c_nh4_j0 = mass0[i_nh4, IAIT], mass0[i_nh4, IACC]
    c_no3_i0, c_no3_j0 = mass0[i_no3, IAIT], mass0[i_no3, IACC]
    c_cl_i0, c_cl_j0 = mass0[i_cl, IAIT], mass0[i_cl, IACC]
    c_na_i0, c_na_j0 = mass0[i_na, IAIT], mass0[i_na, IACC]
    c_mg_i0, c_mg_j0 = mass0[i_mg, IAIT], mass0[i_mg, IACC]
    c_k_i0, c_k_j0 = mass0[i_k, IAIT], mass0[i_k, IACC]
    c_ca_i0, c_ca_j0 = mass0[i_ca, IAIT], mass0[i_ca, IACC]

    eqlbhij = iso_fwd_h_plus * 1.0e6 * mw_h3op  # [ug m^-3] (mass_transfer.F L962)

    trust_cl = ~(
        ((wi_fine[IDX_NA] + wi_fine[IDX_CL]) < TRUSTCL_NACL_MIN)
        | (wi_fine[IDX_CL] < TRUSTCL_CL_MIN)
    )

    def _bound_dvol(cgas_val, cfac_g, isrp_g, fine_aer_ug, cfac_a):
        dv = cgas_val * cfac_g - isrp_g
        fine_mol = fine_aer_ug * cfac_a
        evap_rem = EVAPMIN - fine_mol
        dvol_max = jnp.where(evap_rem < 0.0, evap_rem, 0.0)
        return jnp.where(dv < 0.0, _safe_floor(dv, dvol_max), dv)

    dvol_nh3 = _bound_dvol(cg_nh3_mid, cfac_nh3_g, iso_fwd_gas[0], c_nh4_i0 + c_nh4_j0, cfac_nh4)
    dvol_hno3 = _bound_dvol(cg_hno3_mid, cfac_hno3_g, iso_fwd_gas[1], c_no3_i0 + c_no3_j0, cfac_no3)
    dvol_hcl_raw = _bound_dvol(cg_hcl_mid, cfac_hcl_g, iso_fwd_gas[2], c_cl_i0 + c_cl_j0, cfac_cl)
    dvol_hcl = jnp.where(trust_cl, dvol_hcl_raw, 0.0)

    grfac2_fine = grfac2[IAIT] + grfac2[IACC]
    omega_i = _safe_div(grfac2[IAIT], grfac2_fine, floor=1.0e-300, fallback=0.5)
    omega_j = _safe_div(grfac2[IACC], grfac2_fine, floor=1.0e-300, fallback=0.5)

    def _partition_fine(c_i0, c_j0, dvol_mol, cfac_a_inv):
        tot = _safe_floor(c_i0 + c_j0, CONMIN)
        phi_i = c_i0 / tot
        phi_j = c_j0 / tot
        d_ug = dvol_mol * cfac_a_inv
        w_i = jnp.where(dvol_mol < 0.0, phi_i, omega_i)
        w_j = jnp.where(dvol_mol < 0.0, phi_j, omega_j)
        return _clip_nonneg(c_i0 + w_i * d_ug), _clip_nonneg(c_j0 + w_j * d_ug)

    c_nh4_i_fin, c_nh4_j_fin = _partition_fine(c_nh4_i0, c_nh4_j0, dvol_nh3, cfac_nh4_inv)
    c_no3_i_fin, c_no3_j_fin = _partition_fine(c_no3_i0, c_no3_j0, dvol_hno3, cfac_no3_inv)
    c_cl_i_fin, c_cl_j_fin = _partition_fine(c_cl_i0, c_cl_j0, dvol_hcl, cfac_cl_inv)

    c_so4_i_fin = c_so4_i0 + (dmdt_so4 + condso4_i) * dt * mw_ratio_so4_inv
    c_so4_j_fin = c_so4_j0 + condso4_j * dt * mw_ratio_so4_inv
    m0_i_fin = modal0.m0[IAIT] + dndt * dt
    m0_j_fin = modal0.m0[IACC]

    wi_i = jnp.array(
        [
            c_na_i0 * cfac_na,
            c_so4_i_fin * cfac_so4,
            c_nh4_i_fin * cfac_nh4,
            c_no3_i_fin * cfac_no3,
            c_cl_i_fin * cfac_cl,
            c_ca_i0 * cfac_ca,
            c_k_i0 * cfac_k,
            c_mg_i0 * cfac_mg,
        ],
        dtype=jnp.float64,
    )
    wi_j = jnp.array(
        [
            c_na_j0 * cfac_na,
            c_so4_j_fin * cfac_so4,
            c_nh4_j_fin * cfac_nh4,
            c_no3_j_fin * cfac_no3,
            c_cl_j_fin * cfac_cl,
            c_ca_j0 * cfac_ca,
            c_k_j0 * cfac_k,
            c_mg_j0 * cfac_mg,
        ],
        dtype=jnp.float64,
    )
    c_h2o_i_fin = _calc_h2o_ugm3(wi_i, rhi, reverse_mode=reverse_mode, temp=_t_safe)
    c_h2o_j_fin = _calc_h2o_ugm3(wi_j, rhi, reverse_mode=reverse_mode, temp=_t_safe)

    h2o_fine = c_h2o_i_fin + c_h2o_j_fin
    has_h2o_fine = h2o_fine > CONMIN
    h2o_fine_safe = jnp.where(has_h2o_fine, h2o_fine, 1.0)
    c_h3op_i_fin = jnp.where(has_h2o_fine, eqlbhij * (c_h2o_i_fin / h2o_fine_safe), CONMIN)
    c_h3op_j_fin = jnp.where(has_h2o_fine, eqlbhij * (c_h2o_j_fin / h2o_fine_safe), CONMIN)
    c_h3op_k_fin = hplus_k_fin * mw_h3op

    mass_upd = mass0
    mass_upd = mass_upd.at[i_so4, :].set(jnp.array([c_so4_i_fin, c_so4_j_fin, c_so4_k_fin]))
    mass_upd = mass_upd.at[i_nh4, :].set(jnp.array([c_nh4_i_fin, c_nh4_j_fin, c_nh4_k_fin]))
    mass_upd = mass_upd.at[i_no3, :].set(jnp.array([c_no3_i_fin, c_no3_j_fin, c_no3_k_fin]))
    mass_upd = mass_upd.at[i_cl, :].set(jnp.array([c_cl_i_fin, c_cl_j_fin, c_cl_k_fin]))
    mass_upd = mass_upd.at[i_h2o, :].set(jnp.array([c_h2o_i_fin, c_h2o_j_fin, c_h2o_k_fin]))
    mass_upd = mass_upd.at[i_h3op, :].set(jnp.array([c_h3op_i_fin, c_h3op_j_fin, c_h3op_k_fin]))
    mass_upd = jnp.where(table.mode_present, mass_upd, 0.0)

    m0_pre_final = jnp.array([m0_i_fin, m0_j_fin, m0_k_fin], dtype=jnp.float64)
    wet_m3_sum_fin = jnp.sum(
        jnp.where(table.wet_mass_mask, mass_upd * table.m3_factor[:, None], 0.0), axis=0
    )
    wet_mass_sum_fin = jnp.sum(jnp.where(table.wet_mass_mask, mass_upd, 0.0), axis=0)

    m0_wet_fin, m2_wet_fin, m3_wet_fin, dg_wet_fin, dens_wet_fin = jax.vmap(
        _getpar_wet_fixed_sg_mode
    )(m0_pre_final, wet_m3_sum_fin, wet_mass_sum_fin, modal0.lnsg)

    l2sg_fin = modal0.lnsg * modal0.lnsg
    modal_wet = AeroModalParams(
        dg=dg_wet_fin,
        lnsg=modal0.lnsg,
        sigma_g=jnp.exp(modal0.lnsg),
        m0=m0_wet_fin,
        m2=m2_wet_fin,
        m3=m3_wet_fin,
        srf=PI * m2_wet_fin,
        vol=_PI6 * m3_wet_fin,
        mass=wet_mass_sum_fin,
        dens=dens_wet_fin,
        de_wet=dg_wet_fin * jnp.exp(1.5 * l2sg_fin),
    )

    daer_so4_i = (c_so4_i_fin - c_so4_i0) - dmdt_so4 * dt * mw_ratio_so4_inv
    daer_so4_j = c_so4_j_fin - c_so4_j0
    daer_so4_k = c_so4_k_fin - mass0[i_so4, ICOR]
    gas_sulf_fin = _clip_nonneg(
        cgas_sulf0 - (daer_so4_i + daer_so4_j + daer_so4_k) * mw_ratio_so4
    )
    gas_nh3_fin = _clip_nonneg(
        cg_nh3_mid + ((c_nh4_i0 - c_nh4_i_fin) + (c_nh4_j0 - c_nh4_j_fin)) * mw_ratio_nh3
    )
    gas_hno3_fin = _clip_nonneg(
        cg_hno3_mid + ((c_no3_i0 - c_no3_i_fin) + (c_no3_j0 - c_no3_j_fin)) * mw_ratio_hno3
    )
    gas_hcl_fin = _clip_nonneg(
        cg_hcl_mid + ((c_cl_i0 - c_cl_i_fin) + (c_cl_j0 - c_cl_j_fin)) * mw_ratio_hcl
    )
    gas_out = VolInorgGas(
        sulf=gas_sulf_fin,
        nh3=gas_nh3_fin,
        hno3=gas_hno3_fin,
        hcl=gas_hcl_fin,
    )

    dry_m3_sum_fin = jnp.sum(
        jnp.where(table.dry_mass_mask, mass_upd * table.m3_factor[:, None], 0.0), axis=0
    )
    m2_dry_fin = m2_wet_fin * _safe_pow23_ratio(dry_m3_sum_fin, m3_wet_fin)
    srf_dry_fin = PI * m2_dry_fin

    if minchk:
        mass_out = jnp.where(table.mode_present, _safe_floor(mass_upd, table.min_conc), 0.0)
        num_out = _safe_floor(m0_wet_fin, MIN_NUMCONC)
    else:
        mass_out = jnp.where(table.mode_present, mass_upd, 0.0)
        num_out = m0_wet_fin

    return VolInorgResult(
        aero=AeroState(mass=mass_out, num=num_out, srf=srf_dry_fin),
        gas=gas_out,
        modal_wet=modal_wet,
        cgr=cgr,
    )


# ---------------------------------------------------------------------------
# Single-cell CMAQ v6.0 Hybrid VOLINORG kernel
# ---------------------------------------------------------------------------
@partial(
    jax.jit,
    static_argnames=(
        "dt_substep_max",
        "n_substeps",
        "minchk",
        "gas_mw",
        "isorropia_compat",
        "stop_grad_coarse_rev",
    ),
)
def _volinorg_single(
    table: AeroTable,
    state: AeroState,
    gas: VolInorgGas,
    temp: jax.Array,
    pres: jax.Array,
    rh: jax.Array,
    dt: jax.Array,
    so4rate: jax.Array,
    *,
    dt_substep_max: float,
    n_substeps: int,
    minchk: bool,
    gas_mw: tuple[float, float, float, float],
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    stop_grad_coarse_rev: bool = False,
) -> VolInorgResult:
    """Single-cell CMAQ v6.0 Hybrid ``VOLINORG`` step (float64, branchless)."""
    compat = as_isorropia_compat(isorropia_compat)
    ctx, init_carry = _volinorg_pre_single(
        table, state, gas, temp, pres, rh, dt, so4rate, minchk=minchk, gas_mw=gas_mw
    )

    def _coarse_substep_eval(step_idx: jax.Array, carry, x_hint: jax.Array | None):
        active, tstep_safe, gf2_k, c_so4_new, wi_rev_safe, rhi_safe, t_safe = (
            _volinorg_coarse_prep_single(
                table,
                step_idx,
                carry,
                ctx,
                dt_substep_max=dt_substep_max,
                n_substeps=n_substeps,
                gas_mw=gas_mw,
            )
        )
        iso_rev, x_rev = _isorropia_reverse_with_x(
            wi_rev_safe,
            rhi_safe,
            t_safe,
            include_undissociated_aq=False,
            cmaq_iso_compat=compat.reverse_activity,
            reverse=compat.reverse,
            x_hint=None if x_hint is None else jax.lax.stop_gradient(x_hint),
        )
        carry_next = _volinorg_coarse_post_single(
            table,
            carry,
            ctx,
            active,
            tstep_safe,
            gf2_k,
            c_so4_new,
            rhi_safe,
            iso_rev.gas,
            iso_rev.h_plus,
            gas_mw=gas_mw,
            stop_grad_coarse_rev=stop_grad_coarse_rev,
            reverse_mode=compat.reverse,
        )
        return carry_next, jax.lax.stop_gradient(x_rev)

    if n_substeps <= 0:
        carry_fin = init_carry
    else:
        carry_1, x_rev_0 = _coarse_substep_eval(jnp.asarray(0, dtype=jnp.int32), init_carry, None)
        if n_substeps == 1:
            carry_fin = carry_1
        else:
            def _coarse_warm_body(step_idx: jax.Array, state_pair):
                c_cur, x_prev = state_pair
                return _coarse_substep_eval(step_idx, c_cur, jax.lax.stop_gradient(x_prev))

            carry_fin, _ = jax.lax.fori_loop(1, n_substeps, _coarse_warm_body, (carry_1, x_rev_0))
    wi_fine, rhi, t_safe = _volinorg_fine_prep_single(table, carry_fin, ctx, gas_mw=gas_mw)
    iso_fwd = isorropia_forward(
        wi_fine,
        rhi,
        t_safe,
        cmaq_iso_compat=compat.calcm8,
        sulfate_poor=compat.sulfate_poor,
        p13=compat.p13,
    )
    return _volinorg_fine_post_single(
        table,
        carry_fin,
        ctx,
        wi_fine,
        iso_fwd.gas,
        iso_fwd.h_plus,
        minchk=minchk,
        gas_mw=gas_mw,
        reverse_mode=compat.reverse,
    )


# ---------------------------------------------------------------------------
# Public single-cell and batched/3D entry points
# ---------------------------------------------------------------------------
def volinorg_step(
    table: AeroTable,
    state: AeroState,
    gas: VolInorgGas,
    temp: jax.Array,
    pres: jax.Array,
    rh: jax.Array,
    dt: float | jax.Array,
    so4rate: float | jax.Array = 0.0,
    *,
    dt_substep_max: float = AERO_DYN_TSTEP,
    n_substeps: int | None = None,
    minchk: bool = True,
    gas_mw: tuple[float, float, float, float] = (
        MW_SULF_DEFAULT,
        MW_NH3_DEFAULT,
        MW_HNO3_DEFAULT,
        MW_HCL_DEFAULT,
    ),
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    stop_grad_coarse_rev: bool = False,
) -> VolInorgResult:
    """Advance inorganic gas-aerosol mass transfer (CMAQ v6.0 Hybrid ``VOLINORG``).

    Supports both a single grid cell (``state.mass: (n_aerospc, 3)``, scalar
    meteorology/gases) and arbitrary leading batch/spatial dimensions ``(...,)``
    (e.g., 1D column ``(nz,)`` or 3D grid ``(nz, ny, nx)``) via ``jax.vmap``.

    Args:
        table: Static ``AeroTable`` from ``load_aero_table()``.
        state: Prognostic ``AeroState``:
            - ``mass``: ``(..., n_aerospc, 3)`` ``[ug m^-3]``
            - ``num``:  ``(..., 3)`` ``[# m^-3]``
            - ``srf``:  ``(..., 3)`` ``[m^2 m^-3]`` (dry surface area ``pi * M2_dry``)
        gas: Inorganic precursor gases ``VolInorgGas`` with fields
            ``(sulf, nh3, hno3, hcl)``, each shape ``(...,)`` ``[ug m^-3]``.
        temp: Ambient air temperature, shape ``(...,)`` ``[K]``.
        pres: Ambient air pressure, shape ``(...,)`` ``[Pa]``.
        rh: Ambient fractional relative humidity in ``(0, 1)``, shape ``(...,)`` ``[1]``.
        dt: Operator synchronization timestep, scalar or shape ``(...,)`` ``[s]``.
        so4rate: Gas-phase ``H2SO4`` production rate, scalar or shape ``(...,)``
            ``[ug H2SO4 m^-3 s^-1]`` (default ``0.0``).
        dt_substep_max: Maximum coarse-mode dynamic sub-step ``[s]``
            (default ``90.0``, CMAQ ``AERO_DYN_TSTEP``).
        n_substeps: Optional static integer sub-step count for ``jax.lax.fori_loop``.
            When ``None`` and ``dt`` is a concrete float/array, computed as
            ``max(1, ceil(max(dt) / dt_substep_max))``. Must be specified as an
            integer when differentiating or JIT-tracing over a traced ``dt``.
        minchk: If ``True`` (CMAQ default), enforce ``CONMIN = 1e-23`` floors
            matching ``EXTRACT_AERO`` / ``UPDATE_AERO``.
        gas_mw: Gas molecular weights ``(SULF, NH3, HNO3, HCl)`` ``[g mol^-1]``.
        isorropia_compat: ISORROPIA II switches (:class:`IsorropiaCompat`); default reproduces CMAQ v6.0.
        stop_grad_coarse_rev: If ``True``, apply ``jax.lax.stop_gradient`` to both
            ``iso_rev.h_plus`` and ``iso_rev.gas`` inside coarse-mode dynamic
            sub-stepping. Leaves forward values bit-for-bit identical while
            eliminating both the artificial ``+0.1 s^-1`` Pilinis ``H+``-limiter
            positive feedback and explicit 90 s Euler stiffness oscillations in
            multi-hour adjoints. Default ``False`` preserves exact AD==FD parity.

    Returns:
        ``VolInorgResult`` with matching leading batch shape ``(...,)``.
    """
    if dt_substep_max <= 0.0:
        raise ValueError(f"dt_substep_max must be positive, got {dt_substep_max}")

    dt_arr = jnp.asarray(dt, dtype=jnp.float64)
    if n_substeps is None:
        if isinstance(dt_arr, jax.core.Tracer):
            raise ValueError(
                "n_substeps must be passed explicitly as a static int when dt is a JAX tracer"
            )
        dt_max_val = float(np.max(np.asarray(dt_arr)))
        n_substeps = max(1, int(math.ceil(max(dt_max_val, 0.0) / float(dt_substep_max))))
    else:
        n_substeps = int(n_substeps)
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")
        if not isinstance(dt_arr, jax.core.Tracer):
            dt_max_val = float(np.max(np.asarray(dt_arr)))
            max_span = float(n_substeps) * float(dt_substep_max)
            if dt_max_val > max_span * (1.0 + 1.0e-12):
                raise ValueError(
                    f"dt ({dt_max_val} s) exceeds n_substeps * dt_substep_max "
                    f"({n_substeps} * {dt_substep_max} = {max_span} s); "
                    "increase n_substeps or pass n_substeps=None."
                )

    temp_arr = jnp.asarray(temp, dtype=jnp.float64)
    pres_arr = jnp.asarray(pres, dtype=jnp.float64)
    rh_arr = jnp.asarray(rh, dtype=jnp.float64)
    so4rate_arr = jnp.asarray(so4rate, dtype=jnp.float64)
    gas_f64 = VolInorgGas(
        sulf=jnp.asarray(gas.sulf, dtype=jnp.float64),
        nh3=jnp.asarray(gas.nh3, dtype=jnp.float64),
        hno3=jnp.asarray(gas.hno3, dtype=jnp.float64),
        hcl=jnp.asarray(gas.hcl, dtype=jnp.float64),
    )
    state_f64 = AeroState(
        mass=jnp.asarray(state.mass, dtype=jnp.float64),
        num=jnp.asarray(state.num, dtype=jnp.float64),
        srf=jnp.asarray(state.srf, dtype=jnp.float64),
    )

    single_fn = partial(
        _volinorg_single,
        table,
        dt_substep_max=float(dt_substep_max),
        n_substeps=int(n_substeps),
        minchk=bool(minchk),
        gas_mw=gas_mw,
        isorropia_compat=as_isorropia_compat(isorropia_compat),
        stop_grad_coarse_rev=bool(stop_grad_coarse_rev),
    )

    batch_shape = jnp.broadcast_shapes(
        state_f64.mass.shape[:-2],
        state_f64.num.shape[:-1],
        state_f64.srf.shape[:-1],
        gas_f64.sulf.shape,
        gas_f64.nh3.shape,
        gas_f64.hno3.shape,
        gas_f64.hcl.shape,
        temp_arr.shape,
        pres_arr.shape,
        rh_arr.shape,
        dt_arr.shape,
        so4rate_arr.shape,
    )

    if len(batch_shape) == 0:
        return single_fn(
            state_f64, gas_f64, temp_arr, pres_arr, rh_arr, dt_arr, so4rate_arr
        )

    n_cells = int(math.prod(batch_shape))
    state_flat = AeroState(
        mass=jnp.broadcast_to(
            state_f64.mass, batch_shape + (table.n_aerospc, N_MODE)
        ).reshape(n_cells, table.n_aerospc, N_MODE),
        num=jnp.broadcast_to(state_f64.num, batch_shape + (N_MODE,)).reshape(n_cells, N_MODE),
        srf=jnp.broadcast_to(state_f64.srf, batch_shape + (N_MODE,)).reshape(n_cells, N_MODE),
    )
    gas_flat = VolInorgGas(
        sulf=jnp.broadcast_to(gas_f64.sulf, batch_shape).reshape(n_cells),
        nh3=jnp.broadcast_to(gas_f64.nh3, batch_shape).reshape(n_cells),
        hno3=jnp.broadcast_to(gas_f64.hno3, batch_shape).reshape(n_cells),
        hcl=jnp.broadcast_to(gas_f64.hcl, batch_shape).reshape(n_cells),
    )
    temp_flat = jnp.broadcast_to(temp_arr, batch_shape).reshape(n_cells)
    pres_flat = jnp.broadcast_to(pres_arr, batch_shape).reshape(n_cells)
    rh_flat = jnp.broadcast_to(rh_arr, batch_shape).reshape(n_cells)
    dt_flat = jnp.broadcast_to(dt_arr, batch_shape).reshape(n_cells)
    so4_flat = jnp.broadcast_to(so4rate_arr, batch_shape).reshape(n_cells)

    out_flat = _volinorg_batch(
        table,
        state_flat,
        gas_flat,
        temp_flat,
        pres_flat,
        rh_flat,
        dt_flat,
        so4_flat,
        dt_substep_max=float(dt_substep_max),
        n_substeps=int(n_substeps),
        minchk=bool(minchk),
        gas_mw=gas_mw,
        isorropia_compat=as_isorropia_compat(isorropia_compat),
        stop_grad_coarse_rev=bool(stop_grad_coarse_rev),
    )
    return jax.tree_util.tree_map(
        lambda leaf: leaf.reshape(batch_shape + leaf.shape[1:]), out_flat
    )


@partial(
    jax.jit,
    static_argnames=(
        "dt_substep_max",
        "n_substeps",
        "minchk",
        "gas_mw",
        "isorropia_compat",
        "stop_grad_coarse_rev",
    ),
)
def _volinorg_batch(
    table: AeroTable,
    state_flat: AeroState,
    gas_flat: VolInorgGas,
    temp_flat: jax.Array,
    pres_flat: jax.Array,
    rh_flat: jax.Array,
    dt_flat: jax.Array,
    so4_flat: jax.Array,
    *,
    dt_substep_max: float,
    n_substeps: int,
    minchk: bool,
    gas_mw: tuple[float, float, float, float],
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    stop_grad_coarse_rev: bool = False,
) -> VolInorgResult:
    """JIT-compiled flat-batched ``VOLINORG`` with hoisted batched ISORROPIA II.

    Vectorizes per-cell pre/post algebra via ``jax.vmap`` while invoking
    batched :func:`isorropia_reverse` and :func:`isorropia_forward` at the
    batch level so GPU warps use ``_packed_rescue_batch`` instead of executing
    7-stage single-cell homotopy rescue across converged cells.

    Args:
        table: Static ``AeroTable``.
        state_flat: Flattened ``AeroState`` with leading axis ``N``.
        gas_flat: Flattened ``VolInorgGas`` with leading axis ``N``.
        temp_flat: Flattened temperature, shape ``(N,)`` ``[K]``.
        pres_flat: Flattened pressure, shape ``(N,)`` ``[Pa]``.
        rh_flat: Flattened fractional RH, shape ``(N,)`` ``[1]``.
        dt_flat: Flattened timestep, shape ``(N,)`` ``[s]``.
        so4_flat: Flattened ``H2SO4`` production rate, shape ``(N,)`` ``[ug m^-3 s^-1]``.
        dt_substep_max: Maximum coarse dynamic sub-step ``[s]``.
        n_substeps: Static integer sub-step count for ``fori_loop``.
        minchk: Enforce CMAQ ``CONMIN`` floors.
        gas_mw: Gas molecular weights ``(SULF, NH3, HNO3, HCl)`` ``[g mol^-1]``.

    Returns:
        Flattened ``VolInorgResult`` with leading axis ``N``.
    """
    pre_fn = partial(_volinorg_pre_single, table, minchk=minchk, gas_mw=gas_mw)
    ctx_b, init_carry_b = jax.vmap(pre_fn)(
        state_flat, gas_flat, temp_flat, pres_flat, rh_flat, dt_flat, so4_flat
    )

    coarse_prep_fn = partial(
        _volinorg_coarse_prep_single,
        table,
        dt_substep_max=dt_substep_max,
        n_substeps=n_substeps,
        gas_mw=gas_mw,
    )
    compat = as_isorropia_compat(isorropia_compat)
    coarse_post_fn = partial(
        _volinorg_coarse_post_single,
        table,
        gas_mw=gas_mw,
        stop_grad_coarse_rev=stop_grad_coarse_rev,
        reverse_mode=compat.reverse,
    )

    def _coarse_substep_batch_eval(
        step_idx: jax.Array, carry_b, x_hint_b: jax.Array | None
    ):
        (
            active_b,
            tstep_safe_b,
            gf2_k_b,
            c_so4_new_b,
            wi_rev_safe_b,
            rhi_safe_b,
            t_safe_b,
        ) = jax.vmap(coarse_prep_fn, in_axes=(None, 0, 0))(step_idx, carry_b, ctx_b)

        # Hoisted batched Reverse ISORROPIA II (closed-form CMAQ or packed rescue exact);
        # x_hint_b is stop_gradient'd and ignored in the IFT custom_jvp rule.
        iso_rev_b, x_rev_b = _isorropia_reverse_with_x(
            wi_rev_safe_b,
            rhi_safe_b,
            t_safe_b,
            include_undissociated_aq=False,
            cmaq_iso_compat=compat.reverse_activity,
            reverse=compat.reverse,
            x_hint=None if x_hint_b is None else jax.lax.stop_gradient(x_hint_b),
        )
        carry_next_b = jax.vmap(coarse_post_fn)(
            carry_b,
            ctx_b,
            active_b,
            tstep_safe_b,
            gf2_k_b,
            c_so4_new_b,
            rhi_safe_b,
            iso_rev_b.gas,
            iso_rev_b.h_plus,
        )
        return carry_next_b, jax.lax.stop_gradient(x_rev_b)

    if n_substeps <= 0:
        carry_fin_b = init_carry_b
    else:
        carry_1_b, x_rev_0_b = _coarse_substep_batch_eval(
            jnp.asarray(0, dtype=jnp.int32), init_carry_b, None
        )
        if n_substeps == 1:
            carry_fin_b = carry_1_b
        else:
            def _coarse_warm_batch_body(step_idx: jax.Array, state_pair):
                c_cur_b, x_prev_b = state_pair
                return _coarse_substep_batch_eval(
                    step_idx, c_cur_b, jax.lax.stop_gradient(x_prev_b)
                )

            carry_fin_b, _ = jax.lax.fori_loop(
                1, n_substeps, _coarse_warm_batch_body, (carry_1_b, x_rev_0_b)
            )

    fine_prep_fn = partial(_volinorg_fine_prep_single, table, gas_mw=gas_mw)
    wi_fine_b, rhi_b, t_safe_b = jax.vmap(fine_prep_fn)(carry_fin_b, ctx_b)

    # Hoisted batched Forward ISORROPIA II (dispatches to _packed_rescue_batch)
    iso_fwd_b = isorropia_forward(
        wi_fine_b,
        rhi_b,
        t_safe_b,
        cmaq_iso_compat=compat.calcm8,
        sulfate_poor=compat.sulfate_poor,
        p13=compat.p13,
    )

    fine_post_fn = partial(
        _volinorg_fine_post_single,
        table,
        minchk=minchk,
        gas_mw=gas_mw,
        reverse_mode=compat.reverse,
    )
    return jax.vmap(fine_post_fn)(
        carry_fin_b, ctx_b, wi_fine_b, iso_fwd_b.gas, iso_fwd_b.h_plus
    )


def volinorg_3d_step(
    table: AeroTable,
    state: AeroState,
    gas: VolInorgGas,
    temp: jax.Array,
    pres: jax.Array,
    rh: jax.Array,
    dt: float | jax.Array,
    so4rate: float | jax.Array = 0.0,
    *,
    dt_substep_max: float = AERO_DYN_TSTEP,
    n_substeps: int | None = None,
    minchk: bool = True,
    gas_mw: tuple[float, float, float, float] = (
        MW_SULF_DEFAULT,
        MW_NH3_DEFAULT,
        MW_HNO3_DEFAULT,
        MW_HCL_DEFAULT,
    ),
    isorropia_compat: IsorropiaCompat | bool = IsorropiaCompat(),
    stop_grad_coarse_rev: bool = False,
) -> VolInorgResult:
    """JIT-compiled 3D ``(nz, ny, nx)`` ``VOLINORG`` inorganic mass-transfer step.

    Derives ``n_substeps = max(1, ceil(max(dt) / dt_substep_max))`` before
    dispatching to the JIT-compiled flat-batched ``_volinorg_batch`` kernel so
    arbitrary timesteps (e.g., ``dt = 600 s`` -> 7 sub-steps) integrate all
    coarse sub-steps without truncation. When called inside an outer ``jax.jit``
    with a traced ``dt``, pass ``n_substeps`` explicitly as a static integer.

    Args:
        table: Static ``AeroTable``.
        state: 3D ``AeroState`` with ``mass: (nz, ny, nx, n_aerospc, 3) [ug m^-3]``,
            ``num: (nz, ny, nx, 3) [# m^-3]``, ``srf: (nz, ny, nx, 3) [m^2 m^-3]``.
        gas: 3D ``VolInorgGas`` with each field of shape ``(nz, ny, nx)`` ``[ug m^-3]``.
        temp: 3D air temperature, shape ``(nz, ny, nx)`` ``[K]``.
        pres: 3D air pressure, shape ``(nz, ny, nx)`` ``[Pa]``.
        rh: 3D fractional relative humidity, shape ``(nz, ny, nx)`` ``[1]``.
        dt: Synchronization timestep, scalar or ``(nz, ny, nx)`` ``[s]``.
        so4rate: Gas-phase ``H2SO4`` production rate, scalar or ``(nz, ny, nx)``
            ``[ug H2SO4 m^-3 s^-1]``.
        dt_substep_max: Maximum coarse dynamic sub-step ``[s]`` (default ``90.0``).
        n_substeps: Optional static sub-step count for ``jax.lax.fori_loop``.
            When ``None`` (default), derived automatically from ``dt`` and
            ``dt_substep_max`` before JIT dispatch.
        minchk: Enforce CMAQ ``CONMIN`` floors.
        gas_mw: Gas molecular weights ``(SULF, NH3, HNO3, HCl)`` ``[g mol^-1]``.
        isorropia_compat: ISORROPIA II switches (:class:`IsorropiaCompat`); default reproduces CMAQ v6.0.
        stop_grad_coarse_rev: If ``True``, stop gradients through both
            ``iso_rev.h_plus`` and ``iso_rev.gas`` in coarse-mode dynamic
            sub-stepping (bit-for-bit identical forward output; unconditionally
            stabilizes multi-hour coarse-mode adjoints).

    Returns:
        3D ``VolInorgResult`` with leading shape ``(nz, ny, nx)``.
    """
    return volinorg_step(
        table,
        state,
        gas,
        temp,
        pres,
        rh,
        dt,
        so4rate,
        dt_substep_max=dt_substep_max,
        n_substeps=n_substeps,
        minchk=minchk,
        gas_mw=gas_mw,
        isorropia_compat=isorropia_compat,
        stop_grad_coarse_rev=stop_grad_coarse_rev,
    )
