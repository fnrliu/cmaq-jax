#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CMAQ_ROOT="${CMAQ_ROOT:-${REPO_ROOT}/external/CMAQ}"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
FC="${FC:-gfortran}"
EXTRA_FFLAGS="${EXTRA_FFLAGS:-}"

CLOUD_DIR="${CMAQ_ROOT}/CCTM/src/cloud/acm_ae6"
AERO_DIR="${CMAQ_ROOT}/CCTM/src/aero/aero6"
SPCS_DIR="${CMAQ_ROOT}/CCTM/src/spcs/cgrid_spcs_nml"
MECH_DIR="${CMAQ_ROOT}/CCTM/src/MECHS/cb6r5_ae7_aq"
UTIL_DIR="${CMAQ_ROOT}/CCTM/src/util/util"

for req in "${CLOUD_DIR}/cldproc_acm.F" "${CLOUD_DIR}/aqchem.F" "${AERO_DIR}/AERO_DATA.F" "${SPCS_DIR}/CGRID_SPCS.F" "${MECH_DIR}/RXNS_DATA_MODULE.F90" "${UTIL_DIR}/const_mod.f90"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: Missing CMAQ v6.0 source file: ${req}" >&2
    echo "Set CMAQ_ROOT to a CMAQ v6.0 checkout containing cloud/acm_ae6, aero/aero6, spcs/cgrid_spcs_nml, MECHS/cb6r5_ae7_aq, util/util." >&2
    exit 1
  fi
done

mkdir -p "${BUILD_DIR}"

FFLAGS_FREE="-O2 -ffree-form -ffree-line-length-none -cpp ${EXTRA_FFLAGS} -J ${BUILD_DIR} -I ${BUILD_DIR} -I ${SCRIPT_DIR}"
FFLAGS_FIXED="-O2 -ffixed-form -ffixed-line-length-none -cpp -fallow-argument-mismatch ${EXTRA_FFLAGS} -DSUBST_FILES_ID='subst_files_id.inc' -J ${BUILD_DIR} -I ${BUILD_DIR} -I ${SCRIPT_DIR}"

# 1. Core CMAQ modules with zero/minimal deps
${FC} ${FFLAGS_FREE}  -c "${UTIL_DIR}/const_mod.f90"                -o "${BUILD_DIR}/const_mod.o"
${FC} ${FFLAGS_FREE}  -c "${MECH_DIR}/RXNS_DATA_MODULE.F90"         -o "${BUILD_DIR}/rxns_data.o"
${FC} ${FFLAGS_FIXED} -c "${SPCS_DIR}/CGRID_SPCS_TYPES.F"           -o "${BUILD_DIR}/cgrid_spcs_types.o"

# 2. Stubs
${FC} ${FFLAGS_FREE}  -c "${SCRIPT_DIR}/cldproc_stubs.f90"          -o "${BUILD_DIR}/cldproc_stubs.o"

# 3. CGRID_SPCS, AEROMET_DATA, AERO_DATA, PRECURSOR_DATA
${FC} ${FFLAGS_FIXED} -c "${SPCS_DIR}/CGRID_SPCS.F"                 -o "${BUILD_DIR}/cgrid_spcs.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/AEROMET_DATA.F"               -o "${BUILD_DIR}/aeromet_data.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/AERO_DATA.F"                  -o "${BUILD_DIR}/aero_data.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/aero_nml_modes.F"             -o "${BUILD_DIR}/aero_nml_modes.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/getpar.f"                     -o "${BUILD_DIR}/getpar.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/PRECURSOR_DATA.F"             -o "${BUILD_DIR}/precursor_data.o"

# 4. Untouched CMAQ v6.0 cloud/acm_ae6 (= acm_ae7)
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/indexn.f"                    -o "${BUILD_DIR}/indexn.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/hlconst.F"                   -o "${BUILD_DIR}/hlconst.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/AQ_DATA.F"                   -o "${BUILD_DIR}/aq_data.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/getalpha.F"                  -o "${BUILD_DIR}/getalpha.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/scavwdep.F"                  -o "${BUILD_DIR}/scavwdep.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/aqchem.F"                    -o "${BUILD_DIR}/aqchem.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/aq_map.F"                    -o "${BUILD_DIR}/aq_map.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/acmcld.f"                    -o "${BUILD_DIR}/acmcld.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/rescld.F"                    -o "${BUILD_DIR}/rescld.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/convcld_acm.F"               -o "${BUILD_DIR}/convcld_acm.o"
${FC} ${FFLAGS_FIXED} -c "${CLOUD_DIR}/cldproc_acm.F"               -o "${BUILD_DIR}/cldproc_acm.o"

# 5. Driver and link
${FC} ${FFLAGS_FREE}  -c "${SCRIPT_DIR}/cldproc_driver.f90"         -o "${BUILD_DIR}/cldproc_driver.o"
${FC} -O2 \
  "${BUILD_DIR}/const_mod.o" \
  "${BUILD_DIR}/rxns_data.o" \
  "${BUILD_DIR}/cgrid_spcs_types.o" \
  "${BUILD_DIR}/cldproc_stubs.o" \
  "${BUILD_DIR}/aero_nml_modes.o" \
  "${BUILD_DIR}/cgrid_spcs.o" \
  "${BUILD_DIR}/aeromet_data.o" \
  "${BUILD_DIR}/aero_data.o" \
  "${BUILD_DIR}/getpar.o" \
  "${BUILD_DIR}/precursor_data.o" \
  "${BUILD_DIR}/indexn.o" \
  "${BUILD_DIR}/hlconst.o" \
  "${BUILD_DIR}/aq_data.o" \
  "${BUILD_DIR}/getalpha.o" \
  "${BUILD_DIR}/scavwdep.o" \
  "${BUILD_DIR}/aqchem.o" \
  "${BUILD_DIR}/aq_map.o" \
  "${BUILD_DIR}/acmcld.o" \
  "${BUILD_DIR}/rescld.o" \
  "${BUILD_DIR}/convcld_acm.o" \
  "${BUILD_DIR}/cldproc_acm.o" \
  "${BUILD_DIR}/cldproc_driver.o" \
  -o "${BUILD_DIR}/cldproc_driver"

echo "Built ${BUILD_DIR}/cldproc_driver"
