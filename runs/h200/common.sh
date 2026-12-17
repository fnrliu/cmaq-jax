# Shared helpers for runs/h200 scripts. Sourced, not executed.
# shellcheck shell=bash

H200_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${H200_DIR}/../.." && pwd)"

if [[ ! -f "${H200_DIR}/paths.env" ]]; then
  echo "ERROR: ${H200_DIR}/paths.env not found. Copy paths.env.example to paths.env and edit it." >&2
  exit 1
fi
# shellcheck disable=SC1091
set -a; source "${H200_DIR}/paths.env"; set +a

if [[ -n "${PRE_CMDS:-}" ]]; then
  eval "${PRE_CMDS}"
fi

VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"
export BUNDLE_DIR REF_DIR OUT_ROOT VENV_DIR REPO_DIR
export CACHE_DIR="${OUT_ROOT}/xla_cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg   # plots are written to files; never inherit a notebook's inline backend
export PYTHONUNBUFFERED=1

for v in BUNDLE_DIR REF_DIR OUT_ROOT; do
  if [[ -z "${!v:-}" || "${!v}" == /path/to/* ]]; then
    echo "ERROR: set ${v} in ${H200_DIR}/paths.env" >&2
    exit 1
  fi
done

activate_venv() {
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "ERROR: no Python environment at ${VENV_DIR}. Run: bash runs/h200/setup.sh" >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
}
