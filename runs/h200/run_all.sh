#!/usr/bin/env bash
# Run the cmaq-jax H200 runs in order on one GPU.
#
#   bash runs/h200/run_all.sh            # steps 0-5 (the full set)
#   bash runs/h200/run_all.sh 0          # only the smoke test
#   bash runs/h200/run_all.sh 1 2        # chosen steps
#   bash runs/h200/run_all.sh 6          # optional extra (ros3_max_steps check)
#
# Steps
#   0  smoke test: quick pytest, 2-h forward with checkpoints, 2-h adjoint reusing them
#   1  EBI 48-h forward + evaluation against the EPA reference       (headline parity)
#   2  ROS3 48-h forward + evaluation (also writes restarts for 4, 5)
#   3  23-h Atlanta O3 adjoint + brute-force check (five 23-h forward runs, NOx/ISOP scaled)
#   4  8-h Atlanta O3 HVP + brute-force NOx/ISOP sweep                (needs 2)
#   5  8-h DDM and HDDM cross-check against 4, 2-h AD/FD verification (needs 2; cross-check needs 4)
#   6  optional: step 2 with ros3_max_steps 512, compared with step 2 (needs 2)
#
# Every finished part leaves a marker in $OUT_ROOT/.done/, so after a crash or a
# wall-time kill just submit the same command again: finished parts are skipped,
# and the adjoint/HVP runs continue from their on-disk checkpoints.
# To redo a part, delete its marker (e.g. rm $OUT_ROOT/.done/01_ebi_forward).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
activate_venv
cd "${REPO_DIR}"

STEPS=("$@")
[[ ${#STEPS[@]} -eq 0 ]] && STEPS=(0 1 2 3 4 5 7)

CFG="${OUT_ROOT}/configs"
LOGS="${OUT_ROOT}/logs"
DONE="${OUT_ROOT}/.done"
mkdir -p "${CFG}" "${LOGS}" "${DONE}" "${CACHE_DIR}"

python runs/h200/tools/render_configs.py "${CFG}"

# part NAME COMMAND...  -> runs COMMAND once, logging to $LOGS/NAME.log
part() {
  local name="$1"; shift
  if [[ -f "${DONE}/${name}" ]]; then
    echo "== ${name}: already done (skip)"
    return 0
  fi
  echo "== ${name}: start $(date -Is)  log: ${LOGS}/${name}.log"
  {
    echo "# ${name}  $(date -Is)  host=$(hostname)  commit=$(git rev-parse --short HEAD 2>/dev/null)"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
    echo "# command: $*"
  } > "${LOGS}/${name}.log"
  local t0=$SECONDS
  if "$@" >> "${LOGS}/${name}.log" 2>&1; then
    echo "${name} ok $(( SECONDS - t0 )) s" | tee "${DONE}/${name}"
  else
    local rc=$?
    echo "!! ${name} FAILED (exit ${rc}) after $(( SECONDS - t0 )) s. Last lines of ${LOGS}/${name}.log:"
    tail -n 25 "${LOGS}/${name}.log"
    exit "${rc}"
  fi
}

need() {
  if [[ ! -f "$1" ]]; then
    echo "!! missing $1 -- run step $2 first" >&2
    exit 1
  fi
}

run_model() { python scripts/run_12se1_gpu.py "${CFG}/$1"; }
evaluate() { python scripts/evaluate_12se1.py "${CFG}/$1"; }

for step in "${STEPS[@]}"; do
  case "${step}" in
    0)
      part 00_pytest python -m pytest -q -p no:cacheprovider \
        tests/test_phase0_guardrails.py tests/test_config.py tests/test_ebi_cb6r5.py
      part 00a_smoke_forward run_model 00a_smoke_forward.yaml
      part 00b_smoke_adjoint_reuse run_model 00b_smoke_adjoint_reuse.yaml
      ;;
    1)
      part 01_ebi_forward run_model 01_ebi_forward_48h.yaml
      part 01_ebi_evaluate evaluate 01_ebi_forward_48h.yaml
      ;;
    2)
      part 02_ros3_forward run_model 02_ros3_forward_48h.yaml
      part 02_ros3_evaluate evaluate 02_ros3_forward_48h.yaml
      if [[ -f "${OUT_ROOT}/01_ebi_forward_48h/run_summary.json" ]]; then
        part 02_ebi_vs_ros3 python runs/h200/tools/compare_forward.py \
          "${OUT_ROOT}/01_ebi_forward_48h" "${OUT_ROOT}/02_ros3_forward_48h" \
          "${OUT_ROOT}/02_ebi_vs_ros3_compare.json"
      fi
      ;;
    3)
      part 03_adjoint_23h run_model 03_adjoint_23h_atlanta.yaml
      # Brute-force check of the adjoint: same start state, window, objective and physics as step 3
      # (smooth cloud pH as in adjoint mode), NOx at 0.95/1.00/1.05 and ISOP at 0.90/1.10.
      part 03b_adjoint_bruteforce python scripts/verify_hvp_bruteforce_sweep.py \
        --bundle-dir "${BUNDLE_DIR}" \
        --start-hour 0 --hours 23 --objective-hours 15:23 \
        --nox-scales 1.0,0.95,1.05 \
        --include-isop-check --isop-check-nox 1.0 \
        --ros3-max-steps 128 \
        --output-dir "${OUT_ROOT}/03b_adjoint_bruteforce_23h" \
        --cache-dir "${CACHE_DIR}" \
        --enable-sfc-hono \
        --aqchem-smooth-ph \
        --hadv-cfl 0.95 \
        --no-pvo3
      python runs/h200/tools/check_adjoint_fd.py "${OUT_ROOT}" | tee "${LOGS}/03_adjoint_fd_check.log"
      ;;
    4)
      need "${OUT_ROOT}/02_ros3_forward_48h/restart_hour_0015.npz" 2
      part 04_hvp_8h run_model 04_hvp_8h_atlanta.yaml
      part 04_hvp_sweep python scripts/verify_hvp_bruteforce_sweep.py \
        --bundle-dir "${BUNDLE_DIR}" \
        --resume-from "${OUT_ROOT}/02_ros3_forward_48h/restart_hour_0015.npz" \
        --hvp-npz "${OUT_ROOT}/04_hvp_8h_atlanta/hvp_sensitivities.npz" \
        --output-dir "${OUT_ROOT}/04_hvp_bruteforce_sweep" \
        --cache-dir "${CACHE_DIR}" \
        --enable-sfc-hono \
        --aqchem-smooth-ph \
        --hadv-cfl 0.95 \
        --no-pvo3
      ;;
    5)
      need "${OUT_ROOT}/02_ros3_forward_48h/restart_hour_0015.npz" 2
      need "${OUT_ROOT}/02_ros3_forward_48h/restart_hour_0016.npz" 2
      part 05a_ddm_8h run_model 05_ddm_8h_atlanta.yaml
      part 05b_hddm_8h run_model 05_hddm_8h_atlanta.yaml
      python runs/h200/tools/check_sensitivities.py "${OUT_ROOT}" | tee "${LOGS}/05_crosscheck.log"
      part 05c_verify_ad python scripts/verify_12se1_sensitivities.py "${CFG}/05c_verify_ad_2h.yaml"
      ;;
    7)
      need "${OUT_ROOT}/02_ros3_forward_48h/restart_hour_0015.npz" 2
      part 07_operator_profile python runs/h200/tools/operator_profile.py "${OUT_ROOT}"
      ;;
    6)
      need "${OUT_ROOT}/02_ros3_forward_48h/run_summary.json" 2
      part 06_ros3_maxsteps512 run_model 06_ros3_maxsteps512_48h.yaml
      part 06_compare python runs/h200/tools/compare_forward.py \
        "${OUT_ROOT}/02_ros3_forward_48h" "${OUT_ROOT}/06_ros3_maxsteps512_48h" \
        "${OUT_ROOT}/06_maxsteps_compare.json"
      ;;
    *)
      echo "unknown step '${step}' (use 0-7)" >&2
      exit 2
      ;;
  esac
done

echo "== finished steps: ${STEPS[*]}  ($(date -Is)). Next: bash runs/h200/collect.sh"
