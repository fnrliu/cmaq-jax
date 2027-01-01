#!/usr/bin/env bash
# Pack the small result files (summaries, evaluation tables and plots, sensitivity
# arrays, logs) into one tarball to send back. Hourly outputs and checkpoints are left out.
#   bash runs/h200/collect.sh        ->  $OUT_ROOT/cmaq_jax_h200_results_<date>.tar.gz
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
cd "${OUT_ROOT}"
STAMP="$(date +%Y%m%d_%H%M)"
TARBALL="${OUT_ROOT}/cmaq_jax_h200_results_${STAMP}.tar.gz"
LIST="$(mktemp)"
{
  find . \( -path ./xla_cache -o -path '*_ckpt' -o \( -type d -exec test -f '{}/pyvenv.cfg' \; \) \) -prune -o -type f \( \
       -name 'run_summary.json' -o -name 'resolved_config.json' -o -name 'eval_summary.json' \
    -o -name '*_sensitivities.npz' -o -name 'sensitivity_verification.json' \
    -o -name '*.png' -o -name '*.json' -o -name '*.csv' -o -name '*.txt' \
    -o -name 'surface_48h.npz' -o -name 'sweep_surface_o3.npz' \
    -o -name '*.xplane.pb' -o -name 'hlo_after_opt.tar.gz' -o -name '*_run.log' \) -print
  find ./logs ./configs ./.done -type f 2>/dev/null
  find . -maxdepth 2 -path '*_ckpt/checkpoint_meta.json' 2>/dev/null
} | sort -u > "${LIST}"
tar -czf "${TARBALL}" -T "${LIST}"
rm -f "${LIST}"
echo "wrote ${TARBALL} ($(du -h "${TARBALL}" | cut -f1))"
echo "Please send this file back (it does not contain the large hourly outputs)."
