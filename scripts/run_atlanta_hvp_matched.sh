#!/usr/bin/env bash
# =============================================================================
# CMAQ-JAX Sample Workflow — Matched Afternoon Atlanta O3 2nd-Order HVP + Sweep
# =============================================================================
# Runs a physically consistent 3-stage workflow with full benchmark physics
# (CMAQ v6.0 ISORROPIA defaults, `sfc_hono: true`, pure `fp64`):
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

mkdir -p "${OUT_ROOT}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. Generate matched float64 hour-15 restart state if not already present
if [[ ! -f "${RESTART_H15}" ]]; then
  echo "=== [1/3] Running 15h forward spin-up -> ${RESTART_H15} ==="
  SPINUP_CFG="${OUT_ROOT}/spinup_15h.yaml"
  cat > "${SPINUP_CFG}" <<EOF
bundle_dir: ${BUNDLE_DIR}
output_dir: ${SPINUP_DIR}
cache_dir: ${CACHE_DIR}
mode: forward
precision: fp64
start_hour: 0
hours: 15
restart:
  restart_every: 24
  restart_hours: [15]
physics:
  sfc_hono: true
  pvo3: false
advanced:
  hadv_cfl: 0.95
  chem_chunk_size: auto
  aero_chunk_z: auto
  phot_chunk_y: auto
  cld_chunk_y: auto
  checkpoint_chunks: auto
  checkpoint_operators: auto
EOF
  python scripts/run_12se1_gpu.py "${SPINUP_CFG}"
else
  echo "=== [1/3] Reusing existing hour-15 restart: ${RESTART_H15} ==="
fi

# 2. Run matched 8-hour Atlanta O3 2nd-order HVP (H * v_NOx, fp64, sfc_hono=true)
echo "=== [2/3] Running matched 8h Atlanta O3 HVP -> ${HVP_DIR} ==="
HVP_CFG="${OUT_ROOT}/hvp_8h_atlanta_nox.yaml"
cat > "${HVP_CFG}" <<EOF
bundle_dir: ${BUNDLE_DIR}
output_dir: ${HVP_DIR}
cache_dir: ${CACHE_DIR}
mode: hvp
precision: fp64
start_hour: 15
hours: 8
restart:
  resume_from: ${RESTART_H15}
physics:
  sfc_hono: true
  pvo3: false
  aqchem_smooth_ph: auto
  volinorg_stop_grad_coarse_rev: auto
sensitivity:
  objective: o3
  receptor_y: 39
  receptor_x: 30
  receptor_radius: 2
  objective_hours: "15:23"
  spatial_controls: true
  ctrl_species: [NO, NO2, ISOP, TERP, FORM, OLE, TOL, XYLMN, NH3, SO2]
  tangent_weights: "NO:1.0,NO2:1.0"
  checkpoint_dir: ${HVP_CKPT_DIR}
  reverse_checkpoint_every: 1
advanced:
  hadv_cfl: 0.95
  chem_chunk_size: auto
  aero_chunk_z: auto
  phot_chunk_y: auto
  cld_chunk_y: auto
EOF
python scripts/run_12se1_gpu.py "${HVP_CFG}"

# 3. Run matched brute-force nonlinear NOx/ISOP forward sweep
echo "=== [3/3] Running matched brute-force NOx/ISOP sweep -> ${SWEEP_DIR} ==="
python scripts/verify_hvp_bruteforce_sweep.py \
  --bundle-dir "${BUNDLE_DIR}" \
  --resume-from "${RESTART_H15}" \
  --hvp-npz "${HVP_DIR}/hvp_sensitivities.npz" \
  --output-dir "${SWEEP_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  --enable-sfc-hono \
  --aqchem-smooth-ph \
  --hadv-cfl 0.95 \
  --no-pvo3
