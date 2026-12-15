#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CMAQ_ROOT="${CMAQ_ROOT:-${REPO_ROOT}/external/CMAQ}"
EBI_DIR="${CMAQ_ROOT}/CCTM/src/gas/ebi_cb6r5_ae7_aq"
MECH_DIR="${CMAQ_ROOT}/CCTM/src/MECHS/cb6r5_ae7_aq"
BUILD_DIR="${SCRIPT_DIR}/build"

if [[ ! -f "${EBI_DIR}/hrsolver.F" || ! -f "${MECH_DIR}/RXNS_DATA_MODULE.F90" ]]; then
  echo "ERROR: CMAQ v6.0 sources not found under ${CMAQ_ROOT}" >&2
  exit 1
fi

FC="${FC:-gfortran}"
mkdir -p "${BUILD_DIR}"

FFLAGS_FREE=(-O2 -J "${BUILD_DIR}" -I "${BUILD_DIR}")
FFLAGS_FIXED=(-O2 -ffixed-line-length-none -J "${BUILD_DIR}" -I "${BUILD_DIR}")

"${FC}" "${FFLAGS_FREE[@]}"  -c "${SCRIPT_DIR}/stubs.f90"               -o "${BUILD_DIR}/stubs.o"
"${FC}" "${FFLAGS_FREE[@]}"  -c "${MECH_DIR}/RXNS_DATA_MODULE.F90"      -o "${BUILD_DIR}/rxns_data_module.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrdata_mod.F"               -o "${BUILD_DIR}/hrdata_mod.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrinit.F"                   -o "${BUILD_DIR}/hrinit.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrrates.F"                  -o "${BUILD_DIR}/hrrates.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrprodloss.F"               -o "${BUILD_DIR}/hrprodloss.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrg1.F"                     -o "${BUILD_DIR}/hrg1.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrg2.F"                     -o "${BUILD_DIR}/hrg2.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrg3.F"                     -o "${BUILD_DIR}/hrg3.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrg4.F"                     -o "${BUILD_DIR}/hrg4.o"
"${FC}" "${FFLAGS_FIXED[@]}" -c "${EBI_DIR}/hrsolver.F"                 -o "${BUILD_DIR}/hrsolver.o"
"${FC}" "${FFLAGS_FREE[@]}"  -c "${SCRIPT_DIR}/driver.f90"              -o "${BUILD_DIR}/driver.o"

"${FC}" -O2 \
  "${BUILD_DIR}/stubs.o" \
  "${BUILD_DIR}/rxns_data_module.o" \
  "${BUILD_DIR}/hrdata_mod.o" \
  "${BUILD_DIR}/hrinit.o" \
  "${BUILD_DIR}/hrrates.o" \
  "${BUILD_DIR}/hrprodloss.o" \
  "${BUILD_DIR}/hrg1.o" \
  "${BUILD_DIR}/hrg2.o" \
  "${BUILD_DIR}/hrg3.o" \
  "${BUILD_DIR}/hrg4.o" \
  "${BUILD_DIR}/hrsolver.o" \
  "${BUILD_DIR}/driver.o" \
  -o "${BUILD_DIR}/ebi_box_driver"

echo "Built ${BUILD_DIR}/ebi_box_driver"
