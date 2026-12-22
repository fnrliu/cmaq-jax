"""Differentiable JAX observation operators for CMAQ-JAX (§4.3–§4.4).

Maps 3D/2D model fields in :class:`~cmaq_jax.driver_3d.HourlyStepOutput` into
observation space with static-shaped sparse gather/sum kernels (no Python loops
over observations inside JIT). Observation constants are wrapped in
``jax.lax.stop_gradient`` so gradients flow strictly with respect to model fields.

Model-comparison equations
--------------------------
1. **Linear column / footprint operators** (TROPOMI NO2, TROPOMI HCHO, TEMPO):
   For TROPOMI NO2 (Sentinel-5P/TROPOMI Level 2 Product User Manual Nitrogen
   Dioxide, ``S5P-KNMI-L2-0021-MA``, Section "Using the averaging kernel" /
   Section 8.6):

   .. math::

       A_{\\text{trop}, l} =
       \\begin{cases}
           A_l \\cdot \\dfrac{M}{M_{\\text{trop}}}, & 0 \\le l \\le l_{\\text{TM5, tp}} \\\\
           0, & l > l_{\\text{TM5, tp}}
       \\end{cases}

   .. math::

       N_{v,\\text{trop}}^{\\text{model}} =
           \\sum_{l=0}^{l_{\\text{TM5, tp}}} A_{\\text{trop}, l} \\, (P c)_l
       \\quad [\\text{mol m}^{-2}]

   where ``c_l = x_l[ppmV] * 1e-6 * m_l / M_air`` is the model NO2 partial column
   in layer ``l``, ``P`` is the mass-conserving pressure-overlap matrix onto the
   TM5 hybrid layers, and footprint cell fractions ``frac_cell`` are folded into
   the precomputed sparse weights:

   .. math::

       h = \\text{segment\\_sum}(w \\cdot \\text{field.ravel()}[\\text{flat\\_idx}],\\;
           \\text{row},\\; n_{\\text{obs,max}}) + \\text{offset}.

2. **Surface point operators** (EPA AQS O3, NO2, CO, SO2, PM2.5):
   - Gases (O3, NO2, CO, SO2): ``h = 1e3 * sum_c w_c * aconc[0, j_c, i_c, s]`` ``[ppbV]``.
   - PM2.5: ``h = sum_c w_c * compute_pm25(aero_table, aero_aconc)[0, j_c, i_c]`` ``[ug m^-3]``.
   Note: surface NO2 chemiluminescence monitor interference (NOz) is left as-is
   per §4.4 / §10.

3. **CrIS NH3 log-space optimal-estimation operator**:

   .. math::

       \\ln \\hat{x} = \\ln x_a + A \\bigl(\\ln(\\max(L x_{\\text{model}}, \\epsilon)) - \\ln x_a\\bigr)

   followed by optional linear reduction across retrieval levels (``cris_col_w``)
   plus ``offset``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..aero import compute_pm25
from ..aero_data import AeroState, AeroTable
from .batch import ObsBatch


def _slice_aero_layer0(aero: AeroState) -> AeroState:
    """Slice surface layer ``k = 0`` from a 3D ``(nz, ny, nx, ...)`` :class:`AeroState`."""
    return AeroState(
        mass=aero.mass[0],
        num=aero.num[0],
        srf=aero.srf[0],
    )


def apply_linear(field: jax.Array, batch: ObsBatch) -> jax.Array:
    """Apply a sparse linear observation operator ``H(field) = W @ field.ravel() + offset``.

    Args:
        field: Model field of shape ``(nz, ny, nx)`` or ``(ny, nx)``.
        batch: Static-shaped :class:`ObsBatch` with ``row``, ``flat_idx``, ``w``, ``offset``.

    Returns:
        Model equivalents ``h`` of shape ``(n_obs_max,)`` in ``float64``.
    """
    f_flat = jnp.asarray(field, dtype=jnp.float64).ravel()
    w = jax.lax.stop_gradient(jnp.asarray(batch.w, dtype=jnp.float64))
    offset = jax.lax.stop_gradient(jnp.asarray(batch.offset, dtype=jnp.float64))
    row = jax.lax.stop_gradient(batch.row)
    flat_idx = jax.lax.stop_gradient(batch.flat_idx)
    n_obs_max = int(batch.y.shape[0])

    gathered = f_flat[flat_idx]
    h = jax.ops.segment_sum(w * gathered, row, num_segments=n_obs_max)
    return h + offset


def apply_point(field: jax.Array, batch: ObsBatch) -> jax.Array:
    """Apply a surface point-sampling operator (nearest or bilinear) via sparse COO weights."""
    return apply_linear(field, batch)


def apply_aod(aod_550: jax.Array, batch: ObsBatch) -> jax.Array:
    """Apply a 2D footprint-sampling operator to ``aod_550`` ``(ny, nx)``."""
    return apply_linear(aod_550, batch)


def apply_cris_log(field: jax.Array, batch: ObsBatch) -> jax.Array:
    """Apply the nonlinear log-space optimal-estimation operator (CrIS NH3, §4.4).

    Pipeline: gather -> sparse linear vertical/horizontal interpolation ``L`` ->
    floored natural log ``ln(max(x, cris_floor))`` -> affine kernel
    ``ln_xa + A (ln x - ln_xa)`` -> optional level reduction ``cris_col_w`` + ``offset``.

    Supports two ``cris_ak`` layouts:
      - 3D ``(n_obs_max, n_lev, n_lev)`` full profile averaging kernel, reduced to
        a scalar per observation via ``cris_col_w`` ``(n_obs_max, n_lev)`` (defaults
        to uniform mean over levels if ``cris_col_w is None``).
      - 2D ``(n_obs_max, n_lev)`` single-row / column-weighted kernel where
        ``h = offset + sum_l ak[o, l] * (ln_x[o, l] - ln_xa[o, l])``.

    Args:
        field: Model 3D mixing-ratio field ``(nz, ny, nx)`` ``[ppmV]``.
        batch: :class:`ObsBatch` with ``cris_ln_xa`` and ``cris_ak`` populated.

    Returns:
        Model equivalents ``h`` of shape ``(n_obs_max,)`` in ``float64``.
    """
    if batch.cris_ln_xa is None or batch.cris_ak is None:
        raise ValueError(
            f"ObsBatch(product={batch.product!r}) with operator_kind='cris_log' "
            "requires cris_ln_xa and cris_ak."
        )

    f_flat = jnp.asarray(field, dtype=jnp.float64).ravel()
    w = jax.lax.stop_gradient(jnp.asarray(batch.w, dtype=jnp.float64))
    offset = jax.lax.stop_gradient(jnp.asarray(batch.offset, dtype=jnp.float64))
    row = jax.lax.stop_gradient(batch.row)
    flat_idx = jax.lax.stop_gradient(batch.flat_idx)
    ln_xa = jax.lax.stop_gradient(jnp.asarray(batch.cris_ln_xa, dtype=jnp.float64))
    ak = jax.lax.stop_gradient(jnp.asarray(batch.cris_ak, dtype=jnp.float64))

    n_obs_max, n_lev = int(ln_xa.shape[0]), int(ln_xa.shape[1])
    x_lev = jax.ops.segment_sum(
        w * f_flat[flat_idx],
        row,
        num_segments=n_obs_max * n_lev,
    ).reshape((n_obs_max, n_lev))

    floor = jnp.asarray(float(batch.cris_floor), dtype=jnp.float64)
    # Double-where keeps value and derivative strictly finite even at x_lev <= 0
    x_safe = jnp.where(x_lev > floor, x_lev, floor)
    ln_x = jnp.log(x_safe)
    delta_ln = ln_x - ln_xa

    if ak.ndim == 3:
        ln_xhat = ln_xa + jnp.einsum("oij,oj->oi", ak, delta_ln)
        if batch.cris_col_w is not None:
            col_w = jax.lax.stop_gradient(jnp.asarray(batch.cris_col_w, dtype=jnp.float64))
            return jnp.sum(col_w * ln_xhat, axis=-1) + offset
        return jnp.mean(ln_xhat, axis=-1) + offset
    if ak.ndim == 2:
        return jnp.sum(ak * delta_ln, axis=-1) + offset
    raise ValueError(f"cris_ak must be 2D or 3D, got shape {ak.shape}.")


def extract_model_field(
    hr_out,
    batch: ObsBatch,
    *,
    aero_table: AeroTable | None = None,
) -> jax.Array:
    """Extract the model array referenced by ``batch.field_source`` from ``HourlyStepOutput``."""
    src = batch.field_source
    if src == "aconc":
        if batch.species_index < 0:
            raise ValueError(f"ObsBatch {batch.product!r} has invalid species_index={batch.species_index}.")
        return hr_out.aconc[:, :, :, batch.species_index]
    if src == "nr_aconc":
        if hr_out.nr_aconc is None:
            raise ValueError(f"ObsBatch {batch.product!r} requires nr_aconc, but hr_out.nr_aconc is None.")
        if batch.species_index < 0:
            raise ValueError(f"ObsBatch {batch.product!r} has invalid species_index={batch.species_index}.")
        return hr_out.nr_aconc[:, :, :, batch.species_index]
    if src == "pm25":
        if hr_out.aero_aconc is not None and aero_table is not None:
            if batch.operator_kind == "point":
                # Layer-0 flat_idx = j * nx + i; slicing surface avoids 35x unnecessary aero work
                return compute_pm25(aero_table, _slice_aero_layer0(hr_out.aero_aconc))
            return compute_pm25(aero_table, hr_out.aero_aconc)
        pm25_pre = getattr(hr_out, "pm25_tot", None)
        if pm25_pre is not None:
            pm25_arr = jnp.asarray(pm25_pre, dtype=jnp.float64)
            if batch.operator_kind == "point" and pm25_arr.ndim == 3:
                return pm25_arr[0]
            return pm25_arr
        raise ValueError(
            f"ObsBatch {batch.product!r} requires aero_aconc and aero_table for compute_pm25 "
            "(or precomputed pm25_tot in offline evaluation)."
        )
    if src == "aod_550":
        if hr_out.aod_550 is None:
            raise ValueError(f"ObsBatch {batch.product!r} requires hr_out.aod_550, which is None.")
        return hr_out.aod_550
    raise ValueError(f"Unsupported field_source {src!r} in ObsBatch {batch.product!r}.")


def apply_operator(
    hr_out,
    batch: ObsBatch,
    *,
    aero_table: AeroTable | None = None,
) -> jax.Array:
    """Evaluate observation operator ``H(hr_out)`` for one :class:`ObsBatch`."""
    field = extract_model_field(hr_out, batch, aero_table=aero_table)
    kind = batch.operator_kind
    if kind == "linear":
        return apply_linear(field, batch)
    if kind == "point":
        return apply_point(field, batch)
    if kind == "aod":
        return apply_aod(field, batch)
    if kind == "cris_log":
        return apply_cris_log(field, batch)
    raise ValueError(f"Unsupported operator_kind {kind!r} in ObsBatch {batch.product!r}.")
