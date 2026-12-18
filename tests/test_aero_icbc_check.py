"""Unit, Fortran-parity, identity, differentiability, and driver tests for ``check_aero_icbc``.

Verifies CMAQ v6.0 ``AERO_DATA.F`` ``SUBROUTINE CHECK_AERO_ICBC`` ported in
:func:`cmaq_jax.aero_data.check_aero_icbc`:

1. Standalone ``gfortran -O2 -fdefault-real-8 -freal-4-real-8`` harness executing
   the verbatim CMAQ v6.0 ``CHECK_AERO_ICBC`` logic on:
   - Synthetic test cases hitting every ``LSTAT`` code (``0, 4, 5, 6, 11, 12, 13, 14, 15, 16``)
     across ``IS_BC in {False, True}``, ``LM2WET in {False, True}``, and ``USE_M2 in {True, False}``.
   - Real 12SE1 ``ICON`` and ``BCON`` cells (when the benchmark raw NetCDF files exist locally).
   Asserts relative agreement ``< 1e-12`` on ``num``, ``srf``, and ``mass``, and exact ``LSTAT``
   code match.
2. Bitwise identity for distributions already within modal limits.
3. Finite 1st-order (``grad``, ``jvp``) and 2nd-order (HVP) derivatives across every branch,
   including zero/negative degenerate inputs.
4. Driver integration: ``step_3d`` / ``run_3d_hour`` apply ``check_aero_icbc`` to time-interpolated
   ``AeroBcon`` at each sync step when ``aero_icbc_check=True``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import (
    CONMIN,
    DEF_DIAM,
    DEF_L2SG,
    F6PI,
    MAX_DG_DRY,
    MAX_L2SG,
    MIN_DG_DRY,
    MIN_L2SG,
    N_MODE,
    PI,
    AeroState,
    AeroTable,
    check_aero_icbc,
    load_aero_table,
)

jax.config.update("jax_enable_x64", True)

# Standalone Fortran harness reproducing CMAQ v6.0 AERO_DATA.F SUBROUTINE CHECK_AERO_ICBC
# (L1826-2253 in CMAQ v6.0 / EPA commit 346150a15a), compiled with -fdefault-real-8 -freal-4-real-8.
_FORTRAN_HARNESS_SRC = r"""
program check_aero_icbc_harness
  implicit none
  integer, parameter :: n_mode = 3
  real(8), parameter :: pi = 3.14159265358979323846264338327950288d0
  real(8), parameter :: f6pi = 6.0d0 / pi
  real(8), parameter :: f1pi = 1.0d0 / pi
  real(8), parameter :: one_third = 1.0d0 / 3.0d0
  real(8), parameter :: two_thirds = 2.0d0 / 3.0d0
  real(8), parameter :: conminD = 1.0d-23
  real(8), parameter :: kgpmg = 1.0d-9

  real, parameter :: def_diam(n_mode)   = (/ 15.0e-9, 80.0e-9, 600.0e-9 /)
  real, parameter :: min_dg_dry(n_mode) = (/ 1.0e-9,  30.0e-9, 120.0e-9 /)
  real, parameter :: max_dg_dry(n_mode) = (/ 80.0e-9, 500.0e-9, 100.0e-6 /)
  real, parameter :: def_sigma_g(n_mode) = (/ 1.70, 2.0, 2.2 /)
  real, parameter :: min_sigma_g = 1.05
  real, parameter :: max_sigma_g = 2.5001

  real :: def_l2sg(n_mode), min_l2sg, max_l2sg

  integer :: n_ae, n_cases, ic, imode, is, iu_in, iu_out
  integer :: lm2wet_i, use_m2_i, is_bc_i
  logical :: lm2wet, use_m2, is_bc
  character(len=512) :: in_path, out_path

  real(8), allocatable :: rhoinv(:), ibcon0(:), ibcon(:)
  integer, allocatable :: mode_id(:), is_mass(:), is_dry(:), is_num(:), is_srf(:)
  logical, allocatable :: l_mode(:,:), l_mass(:), l_dry(:), l_num(:), l_srf(:)
  integer :: lstat(n_mode)

  real(8) :: num, m2, m3dry, m3wet, m2wet, m2dry, l2sg, dg, dgdry, dgwet, sg

  call get_command_argument(1, in_path)
  call get_command_argument(2, out_path)

  max_l2sg = (log(max_sigma_g)) ** 2
  min_l2sg = (log(min_sigma_g)) ** 2
  def_l2sg(:) = (log(def_sigma_g(:))) ** 2

  open(newunit=iu_in, file=trim(in_path), access='stream', form='unformatted', status='old')
  open(newunit=iu_out, file=trim(out_path), access='stream', form='unformatted', status='replace')

  read(iu_in) n_ae, n_cases
  allocate(rhoinv(n_ae), mode_id(n_ae), is_mass(n_ae), is_dry(n_ae), is_num(n_ae), is_srf(n_ae))
  allocate(l_mode(n_mode, n_ae), l_mass(n_ae), l_dry(n_ae), l_num(n_ae), l_srf(n_ae))
  allocate(ibcon0(n_ae), ibcon(n_ae))

  read(iu_in) rhoinv
  read(iu_in) mode_id
  read(iu_in) is_mass
  read(iu_in) is_dry
  read(iu_in) is_num
  read(iu_in) is_srf

  l_mode = .false.
  do is = 1, n_ae
    if (mode_id(is) >= 1 .and. mode_id(is) <= n_mode) then
      l_mode(mode_id(is), is) = .true.
    end if
  end do
  l_mass = (is_mass /= 0)
  l_dry  = (is_dry  /= 0)
  l_num  = (is_num  /= 0)
  l_srf  = (is_srf  /= 0)

  do ic = 1, n_cases
    read(iu_in) lm2wet_i, use_m2_i, is_bc_i
    read(iu_in) ibcon0
    lm2wet = (lm2wet_i /= 0)
    use_m2 = (use_m2_i /= 0)
    is_bc  = (is_bc_i  /= 0)

    ! Verbatim CMAQ v6.0 AERO_DATA.F CHECK_AERO_ICBC body
    lstat = 0
    dg    = 0.0d0
    sg    = 0.0d0
    ibcon = real(ibcon0, 8)

    do imode = 1, n_mode
      num   = sum(ibcon(:), mask=(l_mode(imode, :) .and. l_num))
      m2    = sum(ibcon(:), mask=(l_mode(imode, :) .and. l_srf)) * f1pi
      m3dry = sum(ibcon(:) * real(rhoinv * f6pi, 8), mask=(l_mass .and. l_mode(imode, :) .and. l_dry))
      m3wet = sum(ibcon(:) * real(rhoinv * f6pi, 8), mask=(l_mass .and. l_mode(imode, :)))

      if (lm2wet) then
        m2wet = m2
        m2dry = 0.0d0
      else
        m2wet = 0.0d0
        m2dry = m2
      end if

      if (.not. is_bc) then
        m3wet = m3wet * real(kgpmg, 8)
        m3dry = m3dry * real(kgpmg, 8)
      end if

      if (m3dry < 1.1e-30 .or. m3wet < 1.1e-30) then
        lstat(imode) = 11
        do is = 1, n_ae
          if (l_mode(imode, is) .and. l_mass(is)) then
            ibcon(is) = max(ibcon(is), conminD)
          end if
        end do
        m3dry = sum(ibcon(:) * real(rhoinv * f6pi, 8), mask=(l_mass .and. l_mode(imode, :) .and. l_dry))
        m3wet = sum(ibcon(:) * real(rhoinv * f6pi, 8), mask=(l_mass .and. l_mode(imode, :)))

        l2sg  = real(def_l2sg(imode), 8)
        sg    = exp(sqrt(l2sg))
        dgdry = real(def_diam(imode), 8)
        num   = m3dry * (exp(-4.5d0 * l2sg)) / (dgdry) ** 3
        m2dry = exp(one_third * log(num) + two_thirds * log(m3dry) - l2sg)
        dgwet = (m3wet / num * exp(-4.5d0 * l2sg)) ** (one_third)
        m2wet = exp(one_third * log(num) + two_thirds * log(m3wet) - l2sg)

      else if (num < 1.1e-30) then
        lstat(imode) = 12
        l2sg  = real(def_l2sg(imode), 8)
        sg    = exp(sqrt(l2sg))
        dgdry = real(def_diam(imode), 8)
        num   = m3dry * (exp(-4.5d0 * l2sg)) / (dgdry) ** 3
        m2dry = exp(one_third * log(num) + two_thirds * log(m3dry) - l2sg)
        dgwet = (m3wet / num * exp(-4.5d0 * l2sg)) ** (one_third)
        m2wet = exp(one_third * log(num) + two_thirds * log(m3wet) - l2sg)

      else if (m2 < 1.1e-30 .or. .not. use_m2) then
        lstat(imode) = 13
        l2sg  = real(def_l2sg(imode), 8)
        sg    = exp(sqrt(l2sg))
        dgdry = (m3dry / num * exp(-4.5d0 * l2sg)) ** (one_third)
        m2dry = exp(one_third * log(num) + two_thirds * log(m3dry) - l2sg)
        dgwet = (m3wet / num * exp(-4.5d0 * l2sg)) ** (one_third)
        m2wet = exp(one_third * log(num) + two_thirds * log(m3wet) - l2sg)

      else
        if (lm2wet) then
          l2sg = (one_third * log(num) + two_thirds * log(m3wet) - log(m2wet))
        else
          l2sg = (one_third * log(num) + two_thirds * log(m3dry) - log(m2dry))
        end if

        sg = 1.0d0
        if (l2sg > 0.0d0) sg = exp(sqrt(l2sg))

        if ((l2sg < real(min_l2sg, 8) .and. l2sg > 0.95d0 * real(min_l2sg, 8)) .or. &
            (l2sg > real(max_l2sg, 8) .and. l2sg < 1.05d0 * real(max_l2sg, 8))) then
          lstat(imode) = 4
        else if (l2sg < real(0.95 * min_l2sg, 8) .or. l2sg > real(1.05 * max_l2sg, 8)) then
          lstat(imode) = 14
        end if
        l2sg = min(max(l2sg, real(min_l2sg, 8)), real(max_l2sg, 8))
        sg   = exp(sqrt(l2sg))

        dgdry = (m3dry / num * exp(-4.5d0 * l2sg)) ** (one_third)
        dgwet = (m3wet / num * exp(-4.5d0 * l2sg)) ** (one_third)

        if ((dgdry > real(0.95 * min_dg_dry(imode), 8) .and. dgdry < real(min_dg_dry(imode), 8)) .or. &
            (dgdry > real(max_dg_dry(imode), 8) .and. dgdry < real(1.05 * max_dg_dry(imode), 8))) then
          if (lstat(imode) == 4) then
            lstat(imode) = 6
          else if (lstat(imode) == 0) then
            lstat(imode) = 5
          end if
        else if (dgdry < real(0.95 * min_dg_dry(imode), 8) .or. &
                 dgdry > real(1.05 * max_dg_dry(imode), 8)) then
          if (lstat(imode) == 4 .or. lstat(imode) == 12) then
            lstat(imode) = 16
          else if (lstat(imode) == 0) then
            lstat(imode) = 15
          end if
        end if
        dgdry = min(max(dgdry, min_dg_dry(imode)), max_dg_dry(imode))

        if (lstat(imode) > 0) then
          num = m3dry * (exp(-4.5d0 * l2sg)) / (dgdry) ** 3
        end if

        m2dry = exp(one_third * log(num) + two_thirds * log(m3dry) - l2sg)
        dgwet = (m3wet / num * exp(-4.5d0 * l2sg)) ** (one_third)
        m2wet = exp(one_third * log(num) + two_thirds * log(m3wet) - l2sg)
      end if

      if (lm2wet) then
        m2 = m2wet
      else
        m2 = m2dry
      end if

      do is = 1, n_ae
        if (l_mode(imode, is) .and. l_num(is)) ibcon0(is) = num
        if (l_mode(imode, is) .and. l_srf(is)) ibcon0(is) = m2 * pi
      end do
    end do

    write(iu_out) lstat
    write(iu_out) ibcon0
  end do

  close(iu_in)
  close(iu_out)
end program check_aero_icbc_harness
"""


def _build_ae_layout(table: AeroTable) -> dict[str, np.ndarray]:
    """Flatten AeroTable modal species + NUM/SRF into a 1D CGRID/AE_SPC layout."""
    present = np.asarray(table.mode_present, dtype=bool)
    dry_mask = np.asarray(table.dry_mass_mask, dtype=bool)
    wet_mask = np.asarray(table.wet_mass_mask, dtype=bool)
    dens = np.asarray(table.density, dtype=np.float64)

    rhoinv_list: list[float] = []
    mode_id_list: list[int] = []
    is_mass_list: list[int] = []
    is_dry_list: list[int] = []
    is_num_list: list[int] = []
    is_srf_list: list[int] = []
    mass_slots: list[tuple[int, int]] = []

    for i in range(table.n_aerospc):
        for m in range(N_MODE):
            if present[i, m]:
                rhoinv_list.append(1.0 / float(dens[i]))
                mode_id_list.append(m + 1)
                is_mass_list.append(1 if wet_mask[i, m] else 0)
                is_dry_list.append(1 if dry_mask[i, m] else 0)
                is_num_list.append(0)
                is_srf_list.append(0)
                mass_slots.append((i, m))

    num_indices: list[int] = []
    srf_indices: list[int] = []
    for m in range(N_MODE):
        num_indices.append(len(rhoinv_list))
        rhoinv_list.append(1.0)
        mode_id_list.append(m + 1)
        is_mass_list.append(0)
        is_dry_list.append(0)
        is_num_list.append(1)
        is_srf_list.append(0)

        srf_indices.append(len(rhoinv_list))
        rhoinv_list.append(1.0)
        mode_id_list.append(m + 1)
        is_mass_list.append(0)
        is_dry_list.append(0)
        is_num_list.append(0)
        is_srf_list.append(1)

    return {
        "n_ae": len(rhoinv_list),
        "rhoinv": np.asarray(rhoinv_list, dtype=np.float64),
        "mode_id": np.asarray(mode_id_list, dtype=np.int32),
        "is_mass": np.asarray(is_mass_list, dtype=np.int32),
        "is_dry": np.asarray(is_dry_list, dtype=np.int32),
        "is_num": np.asarray(is_num_list, dtype=np.int32),
        "is_srf": np.asarray(is_srf_list, dtype=np.int32),
        "mass_slots": mass_slots,
        "num_indices": num_indices,
        "srf_indices": srf_indices,
    }


def _run_fortran_harness(
    tmp_path: Path,
    table: AeroTable,
    cases: list[tuple[AeroState, bool, bool, bool, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compile and run the Fortran CHECK_AERO_ICBC harness on a list of single-cell cases.

    Each entry of ``cases`` is ``(aero, lm2wet, use_m2, is_bc, jacobm)``.
    Returns ``(lstat, mass_out, num_out, srf_out)`` in ``AeroState`` units.
    """
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran not installed")

    src_p = tmp_path / "check_aero_icbc_harness.f90"
    bin_p = tmp_path / "check_aero_icbc_harness"
    in_p = tmp_path / "in.bin"
    out_p = tmp_path / "out.bin"

    if not bin_p.exists():
        src_p.write_text(_FORTRAN_HARNESS_SRC, encoding="utf-8")
        subprocess.run(
            [gfortran, "-O2", "-fdefault-real-8", str(src_p), "-o", str(bin_p)],
            check=True,
        )

    layout = _build_ae_layout(table)
    n_ae = layout["n_ae"]
    n_cases = len(cases)
    mass_slots = layout["mass_slots"]
    num_indices = layout["num_indices"]
    srf_indices = layout["srf_indices"]

    with in_p.open("wb") as fh:
        fh.write(np.asarray([n_ae, n_cases], dtype=np.int32).tobytes())
        fh.write(layout["rhoinv"].tobytes())
        fh.write(layout["mode_id"].tobytes())
        fh.write(layout["is_mass"].tobytes())
        fh.write(layout["is_dry"].tobytes())
        fh.write(layout["is_num"].tobytes())
        fh.write(layout["is_srf"].tobytes())
        for aero, lm2wet, use_m2, is_bc, jacobm in cases:
            flags = np.asarray([int(lm2wet), int(use_m2), int(is_bc)], dtype=np.int32)
            fh.write(flags.tobytes())
            mass_np = np.asarray(aero.mass, dtype=np.float64)
            num_np = np.asarray(aero.num, dtype=np.float64)
            srf_np = np.asarray(aero.srf, dtype=np.float64)
            vec = np.zeros((n_ae,), dtype=np.float64)
            scale_m = (1.0e-9 * float(jacobm)) if is_bc else 1.0
            scale_ns = float(jacobm) if is_bc else 1.0
            for idx, (i, m) in enumerate(mass_slots):
                vec[idx] = mass_np[i, m] * scale_m
            for m in range(N_MODE):
                vec[num_indices[m]] = num_np[m] * scale_ns
                vec[srf_indices[m]] = srf_np[m] * scale_ns
            fh.write(vec.tobytes())

    subprocess.run([str(bin_p), str(in_p), str(out_p)], check=True)

    lstat_out = np.zeros((n_cases, N_MODE), dtype=np.int32)
    mass_out = np.zeros((n_cases, table.n_aerospc, N_MODE), dtype=np.float64)
    num_out = np.zeros((n_cases, N_MODE), dtype=np.float64)
    srf_out = np.zeros((n_cases, N_MODE), dtype=np.float64)
    with out_p.open("rb") as fh:
        for ic, (_, _, _, is_bc, jacobm) in enumerate(cases):
            lstat_out[ic] = np.frombuffer(fh.read(N_MODE * 4), dtype=np.int32)
            vec = np.frombuffer(fh.read(n_ae * 8), dtype=np.float64)
            inv_m = (1.0 / (1.0e-9 * float(jacobm))) if is_bc else 1.0
            inv_ns = (1.0 / float(jacobm)) if is_bc else 1.0
            for idx, (i, m) in enumerate(mass_slots):
                mass_out[ic, i, m] = vec[idx] * inv_m
            for m in range(N_MODE):
                num_out[ic, m] = vec[num_indices[m]] * inv_ns
                srf_out[ic, m] = vec[srf_indices[m]] * inv_ns
    return lstat_out, mass_out, num_out, srf_out


def _make_state_from_dg_l2sg(
    table: AeroTable,
    dg_dry: tuple[float, float, float],
    l2sg: tuple[float, float, float],
    *,
    mass_scale: tuple[float, float, float] = (0.5, 5.0, 2.0),
    water_scale: tuple[float, float, float] = (0.1, 1.5, 0.5),
    lm2wet: bool = False,
) -> AeroState:
    """Construct an AeroState with specified exact dry Dg and l2sg (wet or dry M2)."""
    sp = {
        "ASO4I": mass_scale[0],
        "ASO4J": mass_scale[1],
        "ACORS": mass_scale[2],
        "AH2OI": water_scale[0],
        "AH2OJ": water_scale[1],
        "AH2OK": water_scale[2],
    }
    tmp = AeroState.from_dict(table, sp, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), floor=CONMIN)
    m3_fac = np.asarray(table.m3_factor, dtype=np.float64)[:, None]
    dry_mask = np.asarray(table.dry_mass_mask, dtype=bool)
    wet_mask = np.asarray(table.wet_mass_mask, dtype=bool)
    mass_np = np.asarray(tmp.mass, dtype=np.float64)
    m3dry = np.sum(np.where(dry_mask, mass_np * m3_fac, 0.0), axis=0)
    m3wet = np.sum(np.where(wet_mask, mass_np * m3_fac, 0.0), axis=0)

    dg_arr = np.asarray(dg_dry, dtype=np.float64)
    l2_arr = np.asarray(l2sg, dtype=np.float64)
    num = m3dry * np.exp(-4.5 * l2_arr) / (dg_arr**3)
    m3_ref = m3wet if lm2wet else m3dry
    m2 = np.exp((1.0 / 3.0) * np.log(num) + (2.0 / 3.0) * np.log(m3_ref) - l2_arr)
    return AeroState(
        mass=jnp.asarray(mass_np, dtype=jnp.float64),
        num=jnp.asarray(num, dtype=jnp.float64),
        srf=jnp.asarray(m2 * PI, dtype=jnp.float64),
    )


def test_identity_inside_limits_is_bitwise():
    """Distributions strictly inside [MIN, MAX] limits are returned bitwise unchanged."""
    table = load_aero_table()
    for lm2wet in (False, True):
        for is_bc in (False, True):
            st = _make_state_from_dg_l2sg(
                table,
                dg_dry=(20.0e-9, 100.0e-9, 800.0e-9),
                l2sg=DEF_L2SG,
                lm2wet=lm2wet,
            )
            jac = jnp.asarray(12000.0, dtype=jnp.float64) if is_bc else None
            out, lstat = check_aero_icbc(
                st,
                table,
                lm2wet=lm2wet,
                use_m2=True,
                is_bc=is_bc,
                jacobm=jac,
                return_lstat=True,
            )
            assert np.all(np.asarray(lstat) == 0)
            assert np.array_equal(np.asarray(out.mass), np.asarray(st.mass))
            assert np.array_equal(np.asarray(out.num), np.asarray(st.num))
            assert np.array_equal(np.asarray(out.srf), np.asarray(st.srf))


def test_fortran_parity_all_lstat_codes(tmp_path: Path):
    """Match gfortran CHECK_AERO_ICBC to <1e-12 rel on synthetic cases covering every LSTAT."""
    table = load_aero_table()

    # Build states hitting all 10 LSTAT codes: 0, 4, 5, 6, 11, 12, 13, 14, 15, 16
    def _build_suite(lm2wet: bool, is_bc: bool, jac: float) -> list[tuple[AeroState, bool, bool, bool, float, int]]:
        cases_with_expected: list[tuple[AeroState, bool, bool, bool, float, int]] = []
        dg_ok = (20.0e-9, 100.0e-9, 800.0e-9)
        l2_ok = DEF_L2SG

        # 0: valid
        cases_with_expected.append((_make_state_from_dg_l2sg(table, dg_ok, l2_ok, lm2wet=lm2wet), lm2wet, True, is_bc, jac, 0))
        # 4: l2sg barely low and barely high
        cases_with_expected.append((_make_state_from_dg_l2sg(table, dg_ok, (0.97 * MIN_L2SG,) * 3, lm2wet=lm2wet), lm2wet, True, is_bc, jac, 4))
        cases_with_expected.append((_make_state_from_dg_l2sg(table, dg_ok, (1.02 * MAX_L2SG,) * 3, lm2wet=lm2wet), lm2wet, True, is_bc, jac, 4))
        # 5: dg barely low and barely high
        cases_with_expected.append((
            _make_state_from_dg_l2sg(table, tuple(0.97 * d for d in MIN_DG_DRY), l2_ok, lm2wet=lm2wet),
            lm2wet, True, is_bc, jac, 5,
        ))
        cases_with_expected.append((
            _make_state_from_dg_l2sg(table, tuple(1.02 * d for d in MAX_DG_DRY), l2_ok, lm2wet=lm2wet),
            lm2wet, True, is_bc, jac, 5,
        ))
        # 6: both l2sg and dg barely invalid (choose num/m2 so after clamping l2sg, dg is barely invalid)
        s6_base = _make_state_from_dg_l2sg(
            table,
            tuple(0.97 * d for d in MIN_DG_DRY),
            (MIN_L2SG,) * 3,
            lm2wet=lm2wet,
        )
        # Shift srf slightly so diagnosed l2sg_raw = 0.97 * MIN_L2SG -> clamped to MIN_L2SG -> dg = 0.97 * MIN_DG_DRY
        s6 = AeroState(
            mass=s6_base.mass,
            num=s6_base.num,
            srf=s6_base.srf * jnp.exp(0.03 * MIN_L2SG),
        )
        cases_with_expected.append((s6, lm2wet, True, is_bc, jac, 6))

        # 11: M3 below 1.1e-30
        s11 = AeroState(
            mass=jnp.zeros((table.n_aerospc, N_MODE), dtype=jnp.float64),
            num=jnp.array([1.0e8, 1.0e7, 1.0e4], dtype=jnp.float64),
            srf=jnp.array([1.0e-5, 1.0e-5, 1.0e-6], dtype=jnp.float64),
        )
        cases_with_expected.append((s11, lm2wet, True, is_bc, jac, 11))

        # 12: NUM below 1.1e-30
        s12_base = _make_state_from_dg_l2sg(table, dg_ok, l2_ok, lm2wet=lm2wet)
        s12 = AeroState(
            mass=s12_base.mass,
            num=jnp.array([1.0e-35, 0.0, 1.0e-40], dtype=jnp.float64),
            srf=s12_base.srf,
        )
        cases_with_expected.append((s12, lm2wet, True, is_bc, jac, 12))

        # 13a: M2 below 1.1e-30
        s13_base = _make_state_from_dg_l2sg(table, dg_ok, l2_ok, lm2wet=lm2wet)
        s13a = AeroState(
            mass=s13_base.mass,
            num=s13_base.num,
            srf=jnp.array([1.0e-35, 0.0, 1.0e-40], dtype=jnp.float64),
        )
        cases_with_expected.append((s13a, lm2wet, True, is_bc, jac, 13))
        # 13b: USE_M2 = False
        cases_with_expected.append((s13_base, lm2wet, False, is_bc, jac, 13))

        # 14: l2sg strongly invalid (low and high)
        cases_with_expected.append((_make_state_from_dg_l2sg(table, dg_ok, (0.5 * MIN_L2SG,) * 3, lm2wet=lm2wet), lm2wet, True, is_bc, jac, 14))
        cases_with_expected.append((_make_state_from_dg_l2sg(table, dg_ok, (1.5 * MAX_L2SG,) * 3, lm2wet=lm2wet), lm2wet, True, is_bc, jac, 14))

        # 15: dg strongly invalid (low and high)
        cases_with_expected.append((
            _make_state_from_dg_l2sg(table, tuple(0.5 * d for d in MIN_DG_DRY), l2_ok, lm2wet=lm2wet),
            lm2wet, True, is_bc, jac, 15,
        ))
        cases_with_expected.append((
            _make_state_from_dg_l2sg(table, tuple(2.0 * d for d in MAX_DG_DRY), l2_ok, lm2wet=lm2wet),
            lm2wet, True, is_bc, jac, 15,
        ))

        # 16: l2sg barely invalid (4) AND dg strongly invalid (triggers LSTAT=16 per AERO_DATA.F L2142)
        s16_base = _make_state_from_dg_l2sg(
            table,
            tuple(0.5 * d for d in MIN_DG_DRY),
            (MIN_L2SG,) * 3,
            lm2wet=lm2wet,
        )
        s16 = AeroState(
            mass=s16_base.mass,
            num=s16_base.num,
            srf=s16_base.srf * jnp.exp(0.03 * MIN_L2SG),
        )
        cases_with_expected.append((s16, lm2wet, True, is_bc, jac, 16))
        return cases_with_expected

    all_cases: list[tuple[AeroState, bool, bool, bool, float, int]] = []
    for lm2wet in (False, True):
        all_cases.extend(_build_suite(lm2wet, False, 1.0))
        all_cases.extend(_build_suite(lm2wet, True, 15000.0))

    harness_inputs = [(c[0], c[1], c[2], c[3], c[4]) for c in all_cases]
    f_lstat, f_mass, f_num, f_srf = _run_fortran_harness(tmp_path, table, harness_inputs)

    seen_lstat: set[int] = set()
    max_rel_num = 0.0
    max_rel_srf = 0.0
    max_rel_mass = 0.0

    for ic, (aero, lm2wet, use_m2, is_bc, jac, expected_lstat) in enumerate(all_cases):
        j_out, j_lstat = check_aero_icbc(
            aero,
            table,
            lm2wet=lm2wet,
            use_m2=use_m2,
            is_bc=is_bc,
            jacobm=jac if is_bc else None,
            return_lstat=True,
        )
        j_lstat_np = np.asarray(j_lstat)
        assert np.array_equal(j_lstat_np, f_lstat[ic]), (
            f"case {ic} (lm2wet={lm2wet}, use_m2={use_m2}, is_bc={is_bc}): "
            f"JAX lstat={j_lstat_np} != Fortran {f_lstat[ic]}"
        )
        assert np.all(j_lstat_np == expected_lstat), (
            f"case {ic}: expected lstat={expected_lstat}, got {j_lstat_np}"
        )
        seen_lstat.update(int(v) for v in j_lstat_np)

        rel_num = float(np.max(np.abs(np.asarray(j_out.num) - f_num[ic]) / np.maximum(np.abs(f_num[ic]), 1e-300)))
        rel_srf = float(np.max(np.abs(np.asarray(j_out.srf) - f_srf[ic]) / np.maximum(np.abs(f_srf[ic]), 1e-300)))
        rel_mass = float(
            np.max(
                np.abs(np.asarray(j_out.mass) - f_mass[ic])
                / np.maximum(np.abs(f_mass[ic]), 1e-300)
            )
        )
        max_rel_num = max(max_rel_num, rel_num)
        max_rel_srf = max(max_rel_srf, rel_srf)
        max_rel_mass = max(max_rel_mass, rel_mass)

    assert seen_lstat == {0, 4, 5, 6, 11, 12, 13, 14, 15, 16}
    assert max_rel_num < 1.0e-12, f"max_rel_num={max_rel_num:.3e}"
    assert max_rel_srf < 1.0e-12, f"max_rel_srf={max_rel_srf:.3e}"
    assert max_rel_mass < 1.0e-12, f"max_rel_mass={max_rel_mass:.3e}"


def test_differentiability_all_branches_and_degenerate_inputs():
    """1st-order grad/jvp and 2nd-order HVP are finite (no NaN/Inf) on every branch."""
    table = load_aero_table()
    valid = _make_state_from_dg_l2sg(table, (20.0e-9, 100.0e-9, 800.0e-9), DEF_L2SG)
    # Build a batch covering valid, dg-low, dg-high, l2sg-low, l2sg-high, zero-mass, zero-num, zero-srf, negative inputs
    batch_states = [
        valid,
        _make_state_from_dg_l2sg(table, (0.5e-9, 10.0e-9, 50.0e-9), DEF_L2SG),
        _make_state_from_dg_l2sg(table, (120.0e-9, 900.0e-9, 200.0e-6), DEF_L2SG),
        _make_state_from_dg_l2sg(table, (20.0e-9, 100.0e-9, 800.0e-9), (0.0005, 0.0005, 0.0005)),
        _make_state_from_dg_l2sg(table, (20.0e-9, 100.0e-9, 800.0e-9), (1.5, 1.5, 1.5)),
        AeroState(mass=jnp.zeros_like(valid.mass), num=valid.num, srf=valid.srf),
        AeroState(mass=valid.mass, num=jnp.zeros_like(valid.num), srf=valid.srf),
        AeroState(mass=valid.mass, num=valid.num, srf=jnp.zeros_like(valid.srf)),
        AeroState(mass=-1.0 * valid.mass, num=-1.0 * valid.num, srf=-1.0 * valid.srf),
    ]
    batched = AeroState(
        mass=jnp.stack([s.mass for s in batch_states], axis=0),
        num=jnp.stack([s.num for s in batch_states], axis=0),
        srf=jnp.stack([s.srf for s in batch_states], axis=0),
    )

    for is_bc in (False, True):
        jac = jnp.full((len(batch_states),), 10000.0, dtype=jnp.float64) if is_bc else None

        def loss_fn(st: AeroState) -> jax.Array:
            out = check_aero_icbc(st, table, lm2wet=False, use_m2=True, is_bc=is_bc, jacobm=jac)
            return jnp.sum(jnp.log(jnp.maximum(out.num, 1e-30)) + jnp.log(jnp.maximum(out.srf, 1e-30)))

        val, grad = jax.value_and_grad(loss_fn)(batched)
        assert np.isfinite(float(val))
        for leaf in jax.tree_util.tree_leaves(grad):
            assert np.all(np.isfinite(np.asarray(leaf))), "Non-finite 1st-order gradient"

        tangent = jax.tree_util.tree_map(lambda x: jnp.ones_like(x) * 1.0e-3, batched)
        _, hvp = jax.jvp(jax.grad(loss_fn), (batched,), (tangent,))
        for leaf in jax.tree_util.tree_leaves(hvp):
            assert np.all(np.isfinite(np.asarray(leaf))), "Non-finite 2nd-order HVP"


def test_driver_bcon_check_after_interpolation_and_toggle():
    """``run_3d_hour`` applies ``check_aero_icbc`` to interpolated BCON and respects toggles."""
    from cmaq_jax.aero import build_aero_mech_map
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.driver_3d import Grid3D, Met3D, State3D, _pack_bcon, step_3d
    from cmaq_jax.hadv import HadvBcon
    from cmaq_jax.state import AeroBcon

    model = CB6r5Model.from_def()
    aero_map = build_aero_mech_map(model.mech)
    table = aero_map.aero_table
    nz, ny, nx = 2, 2, 2
    n_spc = model.ktab.n_species
    n_nr = aero_map.n_nr

    # Construct valid interior aerosol state
    cell_valid = _make_state_from_dg_l2sg(table, (20.0e-9, 100.0e-9, 800.0e-9), DEF_L2SG)
    aero_int = AeroState(
        mass=jnp.broadcast_to(cell_valid.mass, (nz, ny, nx, table.n_aerospc, N_MODE)),
        num=jnp.broadcast_to(cell_valid.num, (nz, ny, nx, N_MODE)),
        srf=jnp.broadcast_to(cell_valid.srf, (nz, ny, nx, N_MODE)),
    )
    # Construct out-of-bounds BCON (ACC dg = 10 nm < 30 nm -> NUMACC will be reduced by 27x!)
    cell_bad = _make_state_from_dg_l2sg(table, (20.0e-9, 10.0e-9, 800.0e-9), DEF_L2SG)
    def _bface(shape_2d):
        return AeroState(
            mass=jnp.broadcast_to(cell_bad.mass, (*shape_2d, table.n_aerospc, N_MODE)),
            num=jnp.broadcast_to(cell_bad.num, (*shape_2d, N_MODE)),
            srf=jnp.broadcast_to(cell_bad.srf, (*shape_2d, N_MODE)),
        )

    aero_bcon = AeroBcon(
        west=_bface((nz, ny)),
        east=_bface((nz, ny)),
        south=_bface((nz, nx)),
        north=_bface((nz, nx)),
    )
    rhoj = jnp.full((nz, ny, nx), 1000.0, dtype=jnp.float64)
    rho = jnp.full((nz, ny, nx), 1.2, dtype=jnp.float64)
    conc = jnp.full((nz, ny, nx, n_spc), 1.0e-4, dtype=jnp.float64)
    nr_conc = jnp.full((nz, ny, nx, n_nr), 1.0e-4, dtype=jnp.float64)
    gas_bcon = HadvBcon.from_interior(conc, rhoj)
    nr_bcon = HadvBcon.from_interior(nr_conc, rhoj)
    met = Met3D(
        rhoj=rhoj,
        u=jnp.full((nz, ny, nx + 1), 10.0, dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=gas_bcon,
        zf=jnp.broadcast_to(jnp.array([100.0, 300.0])[:, None, None], (nz, ny, nx)),
        zh=jnp.broadcast_to(jnp.array([50.0, 200.0])[:, None, None], (nz, ny, nx)),
        kz=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        pbl=jnp.full((ny, nx), 500.0, dtype=jnp.float64),
        hol=jnp.zeros((ny, nx), dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        temp=jnp.full((nz, ny, nx), 298.0, dtype=jnp.float64),
        pres=jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64),
        h2o=jnp.full((nz, ny, nx), 1.0e4, dtype=jnp.float64),
        rj=jnp.zeros((nz, ny, nx, model.rtab.n_photab), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, model.rtab.n_hetero), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.zeros((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        airdens=rho,
        aero_bcon=aero_bcon,
        nr_bcon=nr_bcon,
    )

    packed_on = _pack_bcon(
        met, conc, nr_conc, aero_int, rhoj, rho,
        aero_table=table, aero_icbc_check=True, bc_aero_m2wet=False, bc_aero_m2use=True,
    )
    packed_off = _pack_bcon(
        met, conc, nr_conc, aero_int, rhoj, rho,
        aero_table=table, aero_icbc_check=False, bc_aero_m2wet=False, bc_aero_m2use=True,
    )
    assert packed_on is not None and packed_off is not None
    # NUMACC channel is at offset n_spc + n_nr + n_aerospc * 3 + 1
    numacc_ch = n_spc + n_nr + table.n_aerospc * N_MODE + 1
    ratio = float(packed_off.west[0, 0, numacc_ch] / packed_on.west[0, 0, numacc_ch])
    # Dg_dry clamped from 10 nm -> 30 nm => NUMACC reduced by (30/10)^3 = 27x
    np.testing.assert_allclose(ratio, 27.0, rtol=1.0e-12)

    # Also test step_3d end-to-end with gradient w.r.t. aero_bcon
    grid = Grid3D(dx1=12000.0, dx2=12000.0, x3face=jnp.array([1.0, 0.9, 0.7]))
    state0 = State3D(
        conc=conc,
        ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        xy_first=jnp.ones((nz,), dtype=jnp.bool_),
        aero=aero_int,
        nr_conc=nr_conc,
    )
    st_on = step_3d(
        model.rtab, model.ktab, state0, met, grid, 300.0,
        aero_map=aero_map, aero_icbc_check=True,
    )
    st_off = step_3d(
        model.rtab, model.ktab, state0, met, grid, 300.0,
        aero_map=aero_map, aero_icbc_check=False,
    )
    assert st_on.aero is not None and st_off.aero is not None
    # With westerly inflow (u = +10 m/s), NUMACC in interior is significantly lower with check enabled
    assert float(jnp.mean(st_on.aero.num[..., 1])) < float(jnp.mean(st_off.aero.num[..., 1]))

    # Verify bc_aero_m2use=False triggers LSTAT=13 (recomputes SRF from DEF_L2SG) even on valid BCON
    aero_bcon_valid = AeroBcon(
        west=AeroState(
            mass=jnp.broadcast_to(cell_valid.mass, (nz, ny, table.n_aerospc, N_MODE)),
            num=jnp.broadcast_to(cell_valid.num, (nz, ny, N_MODE)),
            srf=jnp.broadcast_to(cell_valid.srf * 1.05, (nz, ny, N_MODE)),
        ),
        east=AeroState(
            mass=jnp.broadcast_to(cell_valid.mass, (nz, ny, table.n_aerospc, N_MODE)),
            num=jnp.broadcast_to(cell_valid.num, (nz, ny, N_MODE)),
            srf=jnp.broadcast_to(cell_valid.srf * 1.05, (nz, ny, N_MODE)),
        ),
        south=AeroState(
            mass=jnp.broadcast_to(cell_valid.mass, (nz, nx, table.n_aerospc, N_MODE)),
            num=jnp.broadcast_to(cell_valid.num, (nz, nx, N_MODE)),
            srf=jnp.broadcast_to(cell_valid.srf * 1.05, (nz, nx, N_MODE)),
        ),
        north=AeroState(
            mass=jnp.broadcast_to(cell_valid.mass, (nz, nx, table.n_aerospc, N_MODE)),
            num=jnp.broadcast_to(cell_valid.num, (nz, nx, N_MODE)),
            srf=jnp.broadcast_to(cell_valid.srf * 1.05, (nz, nx, N_MODE)),
        ),
    )
    met_v = met.__class__(**{**met.__dict__, "aero_bcon": aero_bcon_valid})
    p_use_t = _pack_bcon(
        met_v, conc, nr_conc, aero_int, rhoj, rho,
        aero_table=table, aero_icbc_check=True, bc_aero_m2wet=False, bc_aero_m2use=True,
    )
    p_use_f = _pack_bcon(
        met_v, conc, nr_conc, aero_int, rhoj, rho,
        aero_table=table, aero_icbc_check=True, bc_aero_m2wet=False, bc_aero_m2use=False,
    )
    srfacc_ch = n_spc + n_nr + table.n_aerospc * N_MODE + N_MODE + 1
    assert p_use_t is not None and p_use_f is not None
    assert not np.isclose(
        float(p_use_t.west[0, 0, srfacc_ch]),
        float(p_use_f.west[0, 0, srfacc_ch]),
        rtol=1e-3,
    )

    # Verify check is applied AFTER linear time interpolation in run_3d_hour and has finite grad
    from cmaq_jax.driver_3d import run_3d_hour

    met_end = met_v
    def _obj(emis_scale: jax.Array) -> jax.Array:
        ms = met.__class__(**{**met.__dict__, "emis": met.emis + emis_scale})
        me = met_end.__class__(**{**met_end.__dict__, "emis": met_end.emis + emis_scale})
        out = run_3d_hour(
            model.rtab, model.ktab, state0, ms, grid,
            met_end=me, n_steps=2, dt_sec=300.0,
            aero_map=aero_map, aero_icbc_check=True,
        )
        assert out.state_end.aero is not None
        return jnp.sum(out.state_end.aero.num)

    val_h, grad_h = jax.value_and_grad(_obj)(jnp.asarray(0.0, dtype=jnp.float64))
    assert np.isfinite(float(val_h)) and np.isfinite(float(grad_h))


def _find_12se1_raw_dir() -> Path | None:
    """Locate local 12SE1 raw benchmark directory if available."""
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        repo_root / "data" / "12se1_raw" / "CMAQv6.0_2022_12SE1_Benchmark_2day" / "2022_12SE1",
        repo_root.parent / "cmaq-jax-dev" / "data" / "12se1_raw" / "CMAQv6.0_2022_12SE1_Benchmark_2day" / "2022_12SE1",
        Path.home() / "Documents" / "GitHub" / "cmaq-jax-dev" / "data" / "12se1_raw" / "CMAQv6.0_2022_12SE1_Benchmark_2day" / "2022_12SE1",
    ]
    for p in candidates:
        if (p / "icbc" / "cb6r5_ae7_aq" / "ICON_v60_intel23.2_2022hd_12SE1_20220630.nc").is_file():
            return p
    return None


def test_fortran_parity_real_12se1_icon_and_bcon(tmp_path: Path):
    """Match gfortran CHECK_AERO_ICBC to <1e-12 rel on real 12SE1 ICON and BCON cells."""
    raw_dir = _find_12se1_raw_dir()
    if raw_dir is None:
        pytest.skip("12SE1 raw ICON/BCON benchmark NetCDF files not present locally")

    import netCDF4

    table = load_aero_table()
    present = np.asarray(table.mode_present, dtype=bool)
    icon_p = raw_dir / "icbc" / "cb6r5_ae7_aq" / "ICON_v60_intel23.2_2022hd_12SE1_20220630.nc"
    bcon_p = raw_dir / "icbc" / "cb6r5_ae7_aq" / "BCON_v60_intel23.2_2022hd_12SE1_202207.nc"
    metb_p = raw_dir / "met" / "mcipv5.3.3" / "METBDY3D_220701.nc"

    # (a) Sample strided 12SE1 ICON cells across all 35 layers (covering valid + offending cells)
    with netCDF4.Dataset(icon_p, "r") as ds:
        nz, ny, nx = ds.variables["ASO4J"].shape[1:]
        # Subsample every 4th row/col across all 35 layers -> 35 * 20 * 25 = 17,500 cells
        rs = slice(None, None, 4)
        cs = slice(None, None, 4)
        s_ny = len(range(*rs.indices(ny)))
        s_nx = len(range(*cs.indices(nx)))
        mass_ic = np.zeros((nz, s_ny, s_nx, table.n_aerospc, N_MODE), dtype=np.float64)
        for i in range(table.n_aerospc):
            for m in range(N_MODE):
                if present[i, m]:
                    mass_ic[..., i, m] = np.asarray(ds.variables[table.modal_name(i, m)][0, :, rs, cs], dtype=np.float64)
        num_ic = np.stack(
            [np.asarray(ds.variables[v][0, :, rs, cs], dtype=np.float64) for v in ("NUMATKN", "NUMACC", "NUMCOR")],
            axis=-1,
        )
        srf_ic = np.stack(
            [np.asarray(ds.variables[v][0, :, rs, cs], dtype=np.float64) for v in ("SRFATKN", "SRFACC", "SRFCOR")],
            axis=-1,
        )

    ic_flat = AeroState(
        mass=jnp.asarray(mass_ic.reshape(-1, table.n_aerospc, N_MODE)),
        num=jnp.asarray(num_ic.reshape(-1, N_MODE)),
        srf=jnp.asarray(srf_ic.reshape(-1, N_MODE)),
    )
    j_ic, j_ic_lstat = check_aero_icbc(ic_flat, table, lm2wet=False, use_m2=True, is_bc=False, return_lstat=True)
    # Run Fortran harness on 2,000 representative cells (all offending + sample valid)
    j_ic_ls_np = np.asarray(j_ic_lstat)
    bad_idx = np.flatnonzero(np.any(j_ic_ls_np != 0, axis=-1))
    ok_idx = np.flatnonzero(np.all(j_ic_ls_np == 0, axis=-1))
    sel_ic = np.concatenate([bad_idx[:1000], ok_idx[:500]])
    ic_cases = [
        (
            AeroState(mass=ic_flat.mass[k], num=ic_flat.num[k], srf=ic_flat.srf[k]),
            False,
            True,
            False,
            1.0,
        )
        for k in sel_ic
    ]
    f_lstat, f_mass, f_num, f_srf = _run_fortran_harness(tmp_path, table, ic_cases)
    assert np.array_equal(j_ic_ls_np[sel_ic], f_lstat)
    rel_num_ic = float(np.max(np.abs(np.asarray(j_ic.num)[sel_ic] - f_num) / np.maximum(np.abs(f_num), 1e-300)))
    rel_srf_ic = float(np.max(np.abs(np.asarray(j_ic.srf)[sel_ic] - f_srf) / np.maximum(np.abs(f_srf), 1e-300)))
    rel_mass_ic = float(np.max(np.abs(np.asarray(j_ic.mass)[sel_ic] - f_mass) / np.maximum(np.abs(f_mass), 1e-300)))
    assert rel_num_ic < 1.0e-12
    assert rel_srf_ic < 1.0e-12
    assert rel_mass_ic < 1.0e-12

    # (b) Real 12SE1 BCON perimeter cells across hours 0..2 with METBDY3D JACOBM
    n_hr = 3
    with netCDF4.Dataset(bcon_p, "r") as ds, netCDF4.Dataset(metb_p, "r") as dm:
        nz_b, nperim = ds.variables["ASO4J"].shape[1:]
        mass_bc = np.zeros((n_hr, nz_b, nperim, table.n_aerospc, N_MODE), dtype=np.float64)
        for i in range(table.n_aerospc):
            for m in range(N_MODE):
                if present[i, m]:
                    mass_bc[..., i, m] = np.asarray(ds.variables[table.modal_name(i, m)][:n_hr], dtype=np.float64)
        num_bc = np.stack(
            [np.asarray(ds.variables[v][:n_hr], dtype=np.float64) for v in ("NUMATKN", "NUMACC", "NUMCOR")],
            axis=-1,
        )
        srf_bc = np.stack(
            [np.asarray(ds.variables[v][:n_hr], dtype=np.float64) for v in ("SRFATKN", "SRFACC", "SRFCOR")],
            axis=-1,
        )
        jac_bc = np.asarray(dm.variables["JACOBM"][:n_hr], dtype=np.float64)

    bc_flat = AeroState(
        mass=jnp.asarray(mass_bc.reshape(-1, table.n_aerospc, N_MODE)),
        num=jnp.asarray(num_bc.reshape(-1, N_MODE)),
        srf=jnp.asarray(srf_bc.reshape(-1, N_MODE)),
    )
    jac_flat = jac_bc.reshape(-1)
    j_bc, j_bc_lstat = check_aero_icbc(
        bc_flat, table, lm2wet=False, use_m2=True, is_bc=True, jacobm=jnp.asarray(jac_flat), return_lstat=True
    )
    j_bc_ls_np = np.asarray(j_bc_lstat)
    bad_bc = np.flatnonzero(np.any(j_bc_ls_np != 0, axis=-1))
    ok_bc = np.flatnonzero(np.all(j_bc_ls_np == 0, axis=-1))
    sel_bc = np.concatenate([bad_bc[:1000], ok_bc[:500]])
    bc_cases = [
        (
            AeroState(mass=bc_flat.mass[k], num=bc_flat.num[k], srf=bc_flat.srf[k]),
            False,
            True,
            True,
            float(jac_flat[k]),
        )
        for k in sel_bc
    ]
    f_lstat_b, f_mass_b, f_num_b, f_srf_b = _run_fortran_harness(tmp_path, table, bc_cases)
    assert np.array_equal(j_bc_ls_np[sel_bc], f_lstat_b)
    rel_num_bc = float(np.max(np.abs(np.asarray(j_bc.num)[sel_bc] - f_num_b) / np.maximum(np.abs(f_num_b), 1e-300)))
    rel_srf_bc = float(np.max(np.abs(np.asarray(j_bc.srf)[sel_bc] - f_srf_b) / np.maximum(np.abs(f_srf_b), 1e-300)))
    rel_mass_bc = float(np.max(np.abs(np.asarray(j_bc.mass)[sel_bc] - f_mass_b) / np.maximum(np.abs(f_mass_b), 1e-300)))
    assert rel_num_bc < 1.0e-12
    assert rel_srf_bc < 1.0e-12
    assert rel_mass_bc < 1.0e-12

