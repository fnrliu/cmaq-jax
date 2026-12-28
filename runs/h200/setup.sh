#!/usr/bin/env bash
# One-time setup: Python environment, GPU check, and input checks.
# Usage (from the repository root or anywhere):  bash runs/h200/setup.sh
# Run it on a GPU node (interactive job is fine) so the GPU check is meaningful.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

mkdir -p "${OUT_ROOT}/logs"
REPORT="${OUT_ROOT}/logs/setup_report.txt"
: > "${REPORT}"
say() { echo "$*" | tee -a "${REPORT}"; }

say "== cmaq-jax H200 setup  $(date -Is)"
say "repo      : ${REPO_DIR}"
say "git commit: $(git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)"
say "git dirty : $(git -C "${REPO_DIR}" status --porcelain 2>/dev/null | grep -v '^??' | wc -l | tr -d ' ') modified tracked files"
say "host      : $(hostname)"
say "cpu       : $( (lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1) || sysctl -n machdep.cpu.brand_string 2>/dev/null ) ($(nproc 2>/dev/null || echo ?) cores visible)"
say "memory    : $(free -g 2>/dev/null | awk '/^Mem:/ {print $2 " GiB total"}')"
say "slurm/pbs : ${SLURM_JOB_ID:-${PBS_JOBID:-none}}"

# ---------------------------------------------------------------- 1. Python env
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  say "-- creating Python environment at ${VENV_DIR}"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "${VENV_DIR}"
  else
    PY="${PYTHON_BIN:-python3}"
    if ! "${PY}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
      echo "ERROR: need Python >= 3.11 (found $(${PY} --version 2>&1))." >&2
      echo "       Load a newer Python (PRE_CMDS in paths.env), set PYTHON_BIN, or install uv." >&2
      exit 1
    fi
    "${PY}" -m venv "${VENV_DIR}"
  fi
fi
activate_venv
JAX_VERSION="${JAX_VERSION:-0.12.1}"
JAX_SPEC="jax[cuda12]==${JAX_VERSION}"
say "-- installing cmaq-jax and CUDA JAX (${JAX_SPEC})"
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "${VENV_DIR}/bin/python" -e "${REPO_DIR}[dev]" "${JAX_SPEC}"
else
  python -m pip install --upgrade pip
  python -m pip install -e "${REPO_DIR}[dev]" "${JAX_SPEC}"
fi
say "python    : $(python --version 2>&1)"
say "jax       : $(python -c 'import jax; print(jax.__version__)')"

# ---------------------------------------------------------------- 2. GPU
say "-- GPU check"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | tee -a "${REPORT}" || true
python - <<'EOF' 2>&1 | tee -a "${REPORT}"
import jax
devs = jax.devices()
print("jax devices:", devs)
if devs[0].platform != "gpu":
    raise SystemExit("ERROR: JAX does not see a GPU. Run setup on a GPU node; check the NVIDIA driver.")
import jax.numpy as jnp
x = jnp.ones((2048, 2048), dtype=jnp.float64)
print("fp64 matmul ok:", float((x @ x)[0, 0]) == 2048.0)
EOF

# ---------------------------------------------------------------- 3. Inputs
say "-- input check"
fail=0
for f in grid.npz init_state.npz; do
  if [[ -f "${BUNDLE_DIR}/${f}" ]]; then say "ok   bundle/${f}"; else say "MISSING bundle/${f}"; fail=1; fi
done
if [[ -f "${BUNDLE_DIR}/grid.npz" ]]; then
  missing_grid_keys=$(python - "${BUNDLE_DIR}/grid.npz" <<'EOF'
import sys
import numpy as np

req = ("phot_alb_ref", "phot_alb_scheme", "phot_omi_maps")
with np.load(sys.argv[1]) as g:
    missing = [k for k in req if k not in g.files]
print(" ".join(missing))
EOF
)
  if [[ -z "${missing_grid_keys}" ]]; then
    say "ok   bundle/grid.npz (phot_alb_ref, phot_alb_scheme, phot_omi_maps present)"
  else
    say "OUTDATED bundle/grid.npz: missing ${missing_grid_keys}."
    say "  Use the updated grid.npz (from the v1.1.1 preprocessor or tools/add_phot_albedo_to_bundle.py, e.g. grid_with_albedo.npz)."
    fail=1
  fi
fi
if [[ -f "${BUNDLE_DIR}/BUNDLE_MANIFEST.txt" ]]; then
  cp "${BUNDLE_DIR}/BUNDLE_MANIFEST.txt" "${OUT_ROOT}/logs/BUNDLE_MANIFEST.txt"
  mg=$(grep -m1 'MGEMIS' "${BUNDLE_DIR}/BUNDLE_MANIFEST.txt" || true)
  ps=$(grep -m1 'Per-step BEIS4/STAGE' "${BUNDLE_DIR}/BUNDLE_MANIFEST.txt" || true)
  if [[ "${mg}" == *True* && "${ps}" == *"beis4_per_step=True"* && "${ps}" == *"stage_gas_per_step=True"* ]]; then
    say "ok   bundle manifest (v3: ${mg//  / }; ${ps//  / })"
  else
    say "WRONG BUNDLE: BUNDLE_MANIFEST.txt must say 'Marine DMS (MGEMIS) : True' and"
    say "  'Per-step BEIS4/STAGE : beis4_per_step=True, stage_gas_per_step=True'. Use bundle_12se1_48h_v3."; fail=1
  fi
else
  say "MISSING bundle/BUNDLE_MANIFEST.txt (use bundle_12se1_48h_v3)"; fail=1
fi
n_hours=$(find "${BUNDLE_DIR}/hourly" -maxdepth 1 -name 'hour_*' 2>/dev/null | wc -l | tr -d ' ')
say "bundle hourly frames: ${n_hours} (need 48)"
[[ "${n_hours}" -ge 48 ]] || fail=1
for pat in 'CCTM_ACONC*' 'CCTM_DRYDEP*' 'CCTM_WETDEP1*' 'CCTM_CGRID*'; do
  n=$(find "${REF_DIR}" -maxdepth 1 -name "${pat}" 2>/dev/null | wc -l | tr -d ' ')
  if [[ "${n}" -ge 2 ]]; then say "ok   reference ${pat} (${n} files)"; else say "MISSING reference ${pat} (found ${n}, need 2 days)"; fail=1; fi
done
n=$(find "${REF_DIR}" -maxdepth 1 -name 'CCTM_ELMO*' 2>/dev/null | wc -l | tr -d ' ')
say "reference CCTM_ELMO* files: ${n}"
say "-- CMAQ sync step recomputed from the bundle winds (the EPA reference has no CMAQ logs)"
python "${REPO_DIR}/runs/h200/tools/cmaq_sync_steps.py" "${BUNDLE_DIR}" \
  --out "${OUT_ROOT}/logs/cmaq_sync_steps.json" 2>&1 | tee -a "${REPORT}" || say "(sync-step check failed; not fatal)"
ENV_FREEZE="${OUT_ROOT}/logs/env_freeze.txt"
{
  echo "# python packages"; python -m pip freeze 2>/dev/null
  echo; echo "# nvidia-smi"; nvidia-smi 2>/dev/null || true
  echo; echo "# nvidia-smi -q (GPU, driver, clocks, ECC)"; nvidia-smi -q 2>/dev/null | head -200 || true
  echo; echo "# jax backend"; python -c 'import jax; print(jax.devices()); jax.print_environment_info()' 2>&1
  echo; echo "# uname"; uname -a
} > "${ENV_FREEZE}" 2>&1 || true
say "environment snapshot: ${ENV_FREEZE}"
df -h "${OUT_ROOT}" | tail -1 | awk '{print "free space on OUT_ROOT: " $4}' | tee -a "${REPORT}"

if [[ "${fail}" -ne 0 ]]; then
  say "SETUP INCOMPLETE: fix the MISSING items above (paths in runs/h200/paths.env)."
  exit 1
fi
say "SETUP OK. Next: bash runs/h200/run_all.sh 0   (about 30-40 min; most of it is compiling the adjoint)"
