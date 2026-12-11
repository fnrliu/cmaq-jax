#!/usr/bin/env bash
# =============================================================================
# CMAQ-JAX Sample Workflow — Matched Afternoon Atlanta O3 2nd-Order HVP + Sweep
# =============================================================================
# Runs a physically consistent 3-stage workflow with full benchmark physics
# (`cmaq_iso_compat=true`, `enable_sfc_hono=true`, pure `fp64`):
#   1. 15-hour forward spin-up (hours 0..14) -> saves `restart_hour_0015.npz`
#      (skip automatically if `RESTART_H15` already exists from a 48h forward run).
#   2. 8-hour matched Atlanta O3 HVP (H * v_NOx) starting from `restart_hour_0015.npz`.
#   3. Brute-force nonlinear NOx/ISOP forward sweep from the same `restart_hour_0015.npz`
#      to validate 1st-order tangent vs. 2nd-order HVP parabola predictions.
#
# Usage:
#   BUNDLE_DIR=/path/to/bundle_12se1_48h OUT_ROOT=/path/to/outputs \
#     bash scripts/run_atlanta_hvp_matched.sh
# =============================================================================
set -euo pipefail

BUNDLE_DIR="${BUNDLE_DIR:-./data/bundle_12se1_48h}"
OUT_ROOT="${OUT_ROOT:-./outputs}"
CACHE_DIR="${CACHE_DIR:-${OUT_ROOT}/xla_cache}"

SPINUP_DIR="${OUT_ROOT}/fwd_spinup_15h"
RESTART_H15="${RESTART_H15:-${SPINUP_DIR}/restart_hour_0015.npz}"
HVP_DIR="${OUT_ROOT}/hvp_8h_atlanta_nox"
HVP_CKPT_DIR="${OUT_ROOT}/hvp_8h_atlanta_nox_ckpt"
SWEEP_DIR="${OUT_ROOT}/hvp_8h_bruteforce_sweep"

export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. Generate matched float64 hour-15 restart state if not already present
if [[ ! -f "${RESTART_H15}" ]]; then
  echo "=== [1/3] Running 15h forward spin-up -> ${RESTART_H15} ==="
  python scripts/run_12se1_gpu.py \
    --config configs/12se1_cmaq_v6.0_benchmark_parity.yaml \
    --bundle-dir "${BUNDLE_DIR}" \
    --output-dir "${SPINUP_DIR}" \
    --cache-dir "${CACHE_DIR}" \
    --hours 15 \
    --restart-hours 15
else
  echo "=== [1/3] Reusing existing hour-15 restart: ${RESTART_H15} ==="
fi

# 2. Run matched 8-hour Atlanta O3 2nd-order HVP (H * v_NOx, fp64, sfc_hono=true)
echo "=== [2/3] Running matched 8h Atlanta O3 HVP -> ${HVP_DIR} ==="
python scripts/run_12se1_gpu.py \
  --config configs/12se1_atlanta_o3_hvp.yaml \
  --bundle-dir "${BUNDLE_DIR}" \
  --resume-from "${RESTART_H15}" \
  --output-dir "${HVP_DIR}" \
  --checkpoint-dir "${HVP_CKPT_DIR}" \
  --cache-dir "${CACHE_DIR}"

# 3. Run matched brute-force nonlinear NOx/ISOP forward sweep
echo "=== [3/3] Running matched brute-force NOx/ISOP sweep -> ${SWEEP_DIR} ==="
python scripts/verify_hvp_bruteforce_sweep.py \
  --bundle-dir "${BUNDLE_DIR}" \
  --resume-from "${RESTART_H15}" \
  --hvp-npz "${HVP_DIR}/hvp_sensitivities.npz" \
  --output-dir "${SWEEP_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  --enable-sfc-hono \
  --cmaq-iso-compat \
  --aqchem-smooth-ph
