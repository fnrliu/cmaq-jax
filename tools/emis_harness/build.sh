#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CMAQ_ROOT="${CMAQ_ROOT:-${REPO_ROOT}/external/CMAQ}"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
FC="${FC:-gfortran}"

# Resolve untouched CMAQ v6.0 sources from either a flat CMAQ_SRC_DIR
# (e.g., BLD_CCTM_* snapshot) or a full CMAQ checkout.
if [[ -n "${CMAQ_SRC_DIR:-}" && -f "${CMAQ_SRC_DIR}/LTNG_DEFN.F" ]]; then
  LTNG_SRC="${CMAQ_SRC_DIR}/LTNG_DEFN.F"
  HRNO_SRC="${CMAQ_SRC_DIR}/hrno.F"
  CONST_SRC="${CMAQ_SRC_DIR}/const_mod.f90"
  DELTA_ZS_SRC="${CMAQ_SRC_DIR}/delta_zs.f"
  PREPLM_SRC="${CMAQ_SRC_DIR}/preplm.f"
  PLMRIS_SRC="${CMAQ_SRC_DIR}/plmris.F"
  FIRE_PLMRIS_SRC="${CMAQ_SRC_DIR}/fire_plmris.F"
  PLSPRD_SRC="${CMAQ_SRC_DIR}/plsprd.f"
else
  LTNG_SRC="${CMAQ_ROOT}/CCTM/src/emis/emis/LTNG_DEFN.F"
  HRNO_SRC="${CMAQ_ROOT}/CCTM/src/biog/beis4/hrno.F"
  CONST_SRC="${CMAQ_ROOT}/CCTM/src/util/util/const_mod.f90"
  DELTA_ZS_SRC="${CMAQ_ROOT}/CCTM/src/plrise/smoke/delta_zs.f"
  PREPLM_SRC="${CMAQ_ROOT}/CCTM/src/plrise/smoke/preplm.f"
  PLMRIS_SRC="${CMAQ_ROOT}/CCTM/src/plrise/smoke/plmris.F"
  FIRE_PLMRIS_SRC="${CMAQ_ROOT}/CCTM/src/plrise/smoke/fire_plmris.F"
  PLSPRD_SRC="${CMAQ_ROOT}/CCTM/src/plrise/smoke/plsprd.f"
fi

for f in "${LTNG_SRC}" "${HRNO_SRC}" "${CONST_SRC}" "${DELTA_ZS_SRC}" "${PREPLM_SRC}" "${PLMRIS_SRC}" "${FIRE_PLMRIS_SRC}" "${PLSPRD_SRC}"; do
  if [[ ! -f "${f}" ]]; then
    echo "ERROR: CMAQ v6.0 source not found: ${f}" >&2
    echo "Set CMAQ_SRC_DIR or CMAQ_ROOT to the CMAQ v6.0 source directory." >&2
    exit 1
  fi
done

mkdir -p "${BUILD_DIR}/ltng" "${BUILD_DIR}/hrno" "${BUILD_DIR}/pt3d" "${BUILD_DIR}/pt3d_r8"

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

# 3) Build PT3D drivers (native REAL(4) and promoted REAL(8))
build_pt3d() {
  local sub="$1"
  local bin_name="$2"
  local prec_flag="${3:-}"
  local d="${BUILD_DIR}/${sub}"

  "${FC}" -O2 ${prec_flag} -ffree-line-length-none -J "${d}" -I "${d}" \
    -c "${CONST_SRC}" -o "${d}/const_mod.o"
  "${FC}" -O2 ${prec_flag} -ffree-line-length-none -J "${d}" -I "${d}" \
    -c "${SCRIPT_DIR}/pt3d_stubs.f90" -o "${d}/pt3d_stubs.o"
  "${FC}" -O2 ${prec_flag} -ffixed-line-length-none -cpp -J "${d}" -I "${d}" \
    -c "${DELTA_ZS_SRC}" -o "${d}/delta_zs.o"
  "${FC}" -O2 ${prec_flag} -ffixed-line-length-none -cpp -J "${d}" -I "${d}" \
    -c "${PREPLM_SRC}" -o "${d}/preplm.o"
  "${FC}" -O2 ${prec_flag} -ffixed-line-length-none -cpp -J "${d}" -I "${d}" \
    -c "${PLMRIS_SRC}" -o "${d}/plmris.o"
  "${FC}" -O2 ${prec_flag} -ffixed-line-length-none -cpp -J "${d}" -I "${d}" \
    -c "${FIRE_PLMRIS_SRC}" -o "${d}/fire_plmris.o"
  "${FC}" -O2 ${prec_flag} -ffixed-line-length-none -cpp -J "${d}" -I "${d}" \
    -c "${PLSPRD_SRC}" -o "${d}/plsprd.o"
  "${FC}" -O2 ${prec_flag} -ffree-line-length-none -J "${d}" -I "${d}" \
    -c "${SCRIPT_DIR}/pt3d_driver.f90" -o "${d}/pt3d_driver.o"
  "${FC}" -O2 ${prec_flag} \
    "${d}/const_mod.o" \
    "${d}/pt3d_stubs.o" \
    "${d}/delta_zs.o" \
    "${d}/preplm.o" \
    "${d}/plmris.o" \
    "${d}/fire_plmris.o" \
    "${d}/plsprd.o" \
    "${d}/pt3d_driver.o" \
    -o "${BUILD_DIR}/${bin_name}"
}

build_pt3d pt3d pt3d_driver
build_pt3d pt3d_r8 pt3d_driver_r8 -freal-4-real-8

echo "Built ${BUILD_DIR}/ltng_driver, ${BUILD_DIR}/hrno_driver, ${BUILD_DIR}/pt3d_driver, and ${BUILD_DIR}/pt3d_driver_r8"
