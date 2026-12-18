#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CMAQ_ROOT="${CMAQ_ROOT:-${REPO_ROOT}/external/CMAQ}"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
FC="${FC:-gfortran}"
EXTRA_FFLAGS="${EXTRA_FFLAGS:--fdefault-real-8}"

PHOT_DIR="${CMAQ_ROOT}/CCTM/src/phot/inline"
AERO_DIR="${CMAQ_ROOT}/CCTM/src/aero/aero6"
SPCS_DIR="${CMAQ_ROOT}/CCTM/src/spcs/cgrid_spcs_nml"
MECH_DIR="${CMAQ_ROOT}/CCTM/src/MECHS/cb6r5_ae7_aq"
UTIL_DIR="${CMAQ_ROOT}/CCTM/src/util/util"

for req in \
  "${PHOT_DIR}/AERO_PHOTDATA.F" \
  "${AERO_DIR}/AERO_DATA.F" \
  "${AERO_DIR}/AEROMET_DATA.F" \
  "${AERO_DIR}/aero_nml_modes.F" \
  "${AERO_DIR}/getpar.f" \
  "${SPCS_DIR}/CGRID_SPCS.F" \
  "${SPCS_DIR}/CGRID_SPCS_TYPES.F" \
  "${MECH_DIR}/RXNS_DATA_MODULE.F90" \
  "${UTIL_DIR}/const_mod.f90"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: Missing CMAQ v6.0 source file: ${req}" >&2
    echo "Set CMAQ_ROOT to a CMAQ v6.0 checkout containing phot/inline, aero/aero6, spcs/cgrid_spcs_nml, MECHS/cb6r5_ae7_aq, util/util." >&2
    exit 1
  fi
done

mkdir -p "${BUILD_DIR}"

FFLAGS_FREE="-O2 -ffree-form -ffree-line-length-none -cpp ${EXTRA_FFLAGS} -J ${BUILD_DIR} -I ${BUILD_DIR} -I ${SCRIPT_DIR}"
FFLAGS_FIXED="-O2 -ffixed-form -ffixed-line-length-none -cpp -fallow-argument-mismatch ${EXTRA_FFLAGS} -J ${BUILD_DIR} -I ${BUILD_DIR} -I ${SCRIPT_DIR}"

# 1. Core CMAQ modules & stubs
${FC} ${FFLAGS_FREE}  -c "${UTIL_DIR}/const_mod.f90"        -o "${BUILD_DIR}/const_mod.o"
${FC} ${FFLAGS_FREE}  -c "${MECH_DIR}/RXNS_DATA_MODULE.F90" -o "${BUILD_DIR}/rxns_data.o"
${FC} ${FFLAGS_FIXED} -c "${SPCS_DIR}/CGRID_SPCS_TYPES.F"   -o "${BUILD_DIR}/cgrid_spcs_types.o"
${FC} ${FFLAGS_FREE}  -c "${SCRIPT_DIR}/phot_aero_stubs.f90" -o "${BUILD_DIR}/phot_aero_stubs.o"

# 2. CGRID_SPCS, AERO_DATA, AEROMET_DATA, getpar
${FC} ${FFLAGS_FIXED} -c "${SPCS_DIR}/CGRID_SPCS.F"         -o "${BUILD_DIR}/cgrid_spcs.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/AEROMET_DATA.F"       -o "${BUILD_DIR}/aeromet_data.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/AERO_DATA.F"          -o "${BUILD_DIR}/aero_data.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/aero_nml_modes.F"     -o "${BUILD_DIR}/aero_nml_modes.o"
${FC} ${FFLAGS_FIXED} -c "${AERO_DIR}/getpar.f"             -o "${BUILD_DIR}/getpar.o"

# 3. Untouched CMAQ v6.0 inline aerosol optics
${FC} ${FFLAGS_FIXED} -c "${PHOT_DIR}/AERO_PHOTDATA.F"      -o "${BUILD_DIR}/aero_photdata.o"

# 4. Driver & link
${FC} ${FFLAGS_FREE}  -c "${SCRIPT_DIR}/phot_aero_driver.f90" -o "${BUILD_DIR}/phot_aero_driver.o"
${FC} -O2 \
  "${BUILD_DIR}/const_mod.o" \
  "${BUILD_DIR}/rxns_data.o" \
  "${BUILD_DIR}/cgrid_spcs_types.o" \
  "${BUILD_DIR}/phot_aero_stubs.o" \
  "${BUILD_DIR}/aero_nml_modes.o" \
  "${BUILD_DIR}/cgrid_spcs.o" \
  "${BUILD_DIR}/aeromet_data.o" \
  "${BUILD_DIR}/aero_data.o" \
  "${BUILD_DIR}/getpar.o" \
  "${BUILD_DIR}/aero_photdata.o" \
  "${BUILD_DIR}/phot_aero_driver.o" \
  -o "${BUILD_DIR}/phot_aero_driver"

echo "Built ${BUILD_DIR}/phot_aero_driver"
