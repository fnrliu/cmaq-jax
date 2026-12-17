#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CMAQ_ROOT="${CMAQ_ROOT:-${REPO_ROOT}/external/CMAQ}"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
FC="${FC:-gfortran}"

# Resolve untouched CMAQ v6.0 LTNG_DEFN.F and hrno.F from either a flat
# CMAQ_SRC_DIR (e.g., BLD_CCTM_* snapshot) or a full CMAQ checkout.
if [[ -n "${CMAQ_SRC_DIR:-}" && -f "${CMAQ_SRC_DIR}/LTNG_DEFN.F" ]]; then
  LTNG_SRC="${CMAQ_SRC_DIR}/LTNG_DEFN.F"
  HRNO_SRC="${CMAQ_SRC_DIR}/hrno.F"
else
  LTNG_SRC="${CMAQ_ROOT}/CCTM/src/emis/emis/LTNG_DEFN.F"
  HRNO_SRC="${CMAQ_ROOT}/CCTM/src/biog/beis4/hrno.F"
fi

if [[ ! -f "${LTNG_SRC}" || ! -f "${HRNO_SRC}" ]]; then
  echo "ERROR: CMAQ v6.0 LTNG_DEFN.F / hrno.F not found (checked ${LTNG_SRC} and ${HRNO_SRC})." >&2
  echo "Set CMAQ_SRC_DIR or CMAQ_ROOT to the CMAQ v6.0 source directory." >&2
  exit 1
fi

mkdir -p "${BUILD_DIR}/ltng" "${BUILD_DIR}/hrno"

# 1) Build LTNG_DEFN.F driver
"${FC}" -O2 -J "${BUILD_DIR}/ltng" -I "${BUILD_DIR}/ltng" \
  -c "${SCRIPT_DIR}/ltng_stubs.f90" -o "${BUILD_DIR}/ltng/ltng_stubs.o"
"${FC}" -O2 -ffixed-line-length-none -cpp \
  -DSUBST_FILES_ID="'subst_files_id.inc'" \
  -J "${BUILD_DIR}/ltng" -I "${BUILD_DIR}/ltng" -I "${SCRIPT_DIR}" \
  -c "${LTNG_SRC}" -o "${BUILD_DIR}/ltng/ltng_defn.o"
"${FC}" -O2 -J "${BUILD_DIR}/ltng" -I "${BUILD_DIR}/ltng" \
  -c "${SCRIPT_DIR}/ltng_driver.f90" -o "${BUILD_DIR}/ltng/ltng_driver.o"
"${FC}" -O2 \
  "${BUILD_DIR}/ltng/ltng_stubs.o" \
  "${BUILD_DIR}/ltng/ltng_defn.o" \
  "${BUILD_DIR}/ltng/ltng_driver.o" \
  -o "${BUILD_DIR}/ltng_driver"

# 2) Build hrno.F driver
"${FC}" -O2 -J "${BUILD_DIR}/hrno" -I "${BUILD_DIR}/hrno" \
  -c "${SCRIPT_DIR}/hrno_stubs.f90" -o "${BUILD_DIR}/hrno/hrno_stubs.o"
"${FC}" -O2 -ffixed-line-length-none -cpp -fallow-argument-mismatch \
  -J "${BUILD_DIR}/hrno" -I "${BUILD_DIR}/hrno" \
  -c "${HRNO_SRC}" -o "${BUILD_DIR}/hrno/hrno.o"
"${FC}" -O2 -J "${BUILD_DIR}/hrno" -I "${BUILD_DIR}/hrno" \
  -c "${SCRIPT_DIR}/hrno_driver.f90" -o "${BUILD_DIR}/hrno/hrno_driver.o"
"${FC}" -O2 \
  "${BUILD_DIR}/hrno/hrno_stubs.o" \
  "${BUILD_DIR}/hrno/hrno.o" \
  "${BUILD_DIR}/hrno/hrno_driver.o" \
  -o "${BUILD_DIR}/hrno_driver"

echo "Built ${BUILD_DIR}/ltng_driver and ${BUILD_DIR}/hrno_driver"
