#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CMAQ_SRC_DIR="${CMAQ_SRC_DIR:?Set CMAQ_SRC_DIR to CMAQ v6.0 BLD_CCTM source directory}"
MECH_DIR="${MECH_DIR:-${REPO_ROOT}/external/CMAQ/CCTM/src/MECHS/cb6r5_ae7_aq}"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
FC="${FC:-gfortran}"

mkdir -p "${BUILD_DIR}"

FFLAGS_FREE="-O2 -cpp -J ${BUILD_DIR} -I ${BUILD_DIR} -I ${CMAQ_SRC_DIR} -fallow-argument-mismatch"
FFLAGS_FIXED="-O2 -ffixed-line-length-none -cpp -J ${BUILD_DIR} -I ${BUILD_DIR} -I ${CMAQ_SRC_DIR} -fallow-argument-mismatch"

compile_free() {
  local src="$1" obj="$2"
  if [[ ! -f "${obj}" || "${src}" -nt "${obj}" ]]; then
    ${FC} ${FFLAGS_FREE} -c "${src}" -o "${obj}"
  fi
}

compile_fixed() {
  local src="$1" obj="$2"
  if [[ ! -f "${obj}" || "${src}" -nt "${obj}" ]]; then
    ${FC} ${FFLAGS_FIXED} -c "${src}" -o "${obj}"
  fi
}

echo "Compiling CMAQ v6.0 aerosol & hetchem harness into ${BUILD_DIR}..."

# 1. Core constants, types, RXNS_DATA (cb6r5_ae7_aq), stubs
compile_free  "${CMAQ_SRC_DIR}/const_mod.f90"             "${BUILD_DIR}/const_mod.o"
compile_free  "${MECH_DIR}/RXNS_DATA_MODULE.F90"          "${BUILD_DIR}/rxns_data.o"
compile_fixed "${CMAQ_SRC_DIR}/CGRID_SPCS_TYPES.F"        "${BUILD_DIR}/cgrid_spcs_types.o"
compile_free  "${SCRIPT_DIR}/aero_stubs.f90"              "${BUILD_DIR}/aero_stubs.o"
compile_fixed "${CMAQ_SRC_DIR}/aero_nml_modes.F"          "${BUILD_DIR}/aero_nml_modes.o"
compile_fixed "${CMAQ_SRC_DIR}/CGRID_SPCS.F"              "${BUILD_DIR}/cgrid_spcs.o"
compile_fixed "${CMAQ_SRC_DIR}/AEROMET_DATA.F"            "${BUILD_DIR}/aeromet_data.o"
compile_fixed "${CMAQ_SRC_DIR}/AERO_BUDGET.F"             "${BUILD_DIR}/aero_budget.o"
compile_fixed "${CMAQ_SRC_DIR}/AERO_DATA.F"               "${BUILD_DIR}/aero_data.o"
compile_fixed "${CMAQ_SRC_DIR}/PRECURSOR_DATA.F"          "${BUILD_DIR}/precursor_data.o"

# 2. Microphysics, ISORROPIA II, NPF, mass transfer, ORGAER, AEROPROC
compile_fixed "${CMAQ_SRC_DIR}/getpar.f"                  "${BUILD_DIR}/getpar.o"
compile_fixed "${CMAQ_SRC_DIR}/npf.F"                     "${BUILD_DIR}/npf.o"
compile_fixed "${CMAQ_SRC_DIR}/coags.f"                   "${BUILD_DIR}/coags.o"
compile_fixed "${CMAQ_SRC_DIR}/isocom.f"                  "${BUILD_DIR}/isocom.o"
compile_fixed "${CMAQ_SRC_DIR}/isofwd.f"                  "${BUILD_DIR}/isofwd.o"
compile_fixed "${CMAQ_SRC_DIR}/isorev.f"                  "${BUILD_DIR}/isorev.o"
compile_fixed "${CMAQ_SRC_DIR}/mass_transfer.F"           "${BUILD_DIR}/mass_transfer.o"
compile_fixed "${CMAQ_SRC_DIR}/ORG_DEFN.F"                "${BUILD_DIR}/org_defn.o"
compile_fixed "${CMAQ_SRC_DIR}/aero_subs.F"               "${BUILD_DIR}/aero_subs.o"

# 3. Heterogeneous chemistry
compile_fixed "${CMAQ_SRC_DIR}/hlconst.F"                 "${BUILD_DIR}/hlconst.o"
compile_fixed "${CMAQ_SRC_DIR}/aerosol_chemistry_utils.F" "${BUILD_DIR}/aerosol_chemistry_utils.o"
compile_fixed "${CMAQ_SRC_DIR}/AEROSOL_CHEMISTRY.F"       "${BUILD_DIR}/aerosol_chemistry.o"

# 4. Driver & link
compile_free  "${SCRIPT_DIR}/aero_harness_driver.f90"     "${BUILD_DIR}/aero_harness_driver.o"
${FC} -O2 \
  "${BUILD_DIR}/const_mod.o" \
  "${BUILD_DIR}/rxns_data.o" \
  "${BUILD_DIR}/cgrid_spcs_types.o" \
  "${BUILD_DIR}/aero_stubs.o" \
  "${BUILD_DIR}/aero_nml_modes.o" \
  "${BUILD_DIR}/cgrid_spcs.o" \
  "${BUILD_DIR}/aeromet_data.o" \
  "${BUILD_DIR}/aero_budget.o" \
  "${BUILD_DIR}/aero_data.o" \
  "${BUILD_DIR}/precursor_data.o" \
  "${BUILD_DIR}/getpar.o" \
  "${BUILD_DIR}/npf.o" \
  "${BUILD_DIR}/coags.o" \
  "${BUILD_DIR}/isocom.o" \
  "${BUILD_DIR}/isofwd.o" \
  "${BUILD_DIR}/isorev.o" \
  "${BUILD_DIR}/mass_transfer.o" \
  "${BUILD_DIR}/org_defn.o" \
  "${BUILD_DIR}/aero_subs.o" \
  "${BUILD_DIR}/hlconst.o" \
  "${BUILD_DIR}/aerosol_chemistry_utils.o" \
  "${BUILD_DIR}/aerosol_chemistry.o" \
  "${BUILD_DIR}/aero_harness_driver.o" \
  -o "${BUILD_DIR}/aero_harness"

echo "Built ${BUILD_DIR}/aero_harness"
