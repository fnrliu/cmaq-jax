! Standalone box-model driver for CMAQ v6.0 EBI (cb6r5_ae7_aq).
!
! Usage:
!   ebi_box_driver <input_bin> <output_bin>
!
! Binary input layout (native little-endian stream):
!   int32   n_cells
!   int32   itmstep     ! synchronization step [s] (matches hrdriver.F ITMSTEP)
!   int32   track_time  ! 0 = CALL_IRR=.FALSE.; 1 = CALL_IRR=.TRUE. (read-only DTC accumulator)
!   for each cell i = 1..n_cells:
!     float64 yc(155)   ! initial concentrations [ppmV] in EBI/hrdata_mod.F order
!     float64 rki(361)  ! rate constants [ppm^(1-n)/min] in RXNS_DATA_MODULE order
!
! Binary output layout (native little-endian stream):
!   for each cell i = 1..n_cells:
!     float64 yc_out(155)     ! final concentrations [ppmV] in EBI order (floored at 1e-30)
!     int32   n_ebi_it        ! total EBI iterations across all EBI steps / substeps
!     int32   irr_substeps    ! converged substeps (populated when track_time=1)
!     float64 irr_total_dtc   ! total integrated time [min] (populated when track_time=1)

PROGRAM EBI_BOX_DRIVER
  USE RUNTIME_VARS
  USE RXNS_DATA
  USE HRDATA
  USE PA_IRR_MODULE, ONLY : IRR_TOTAL_DTC, IRR_SUBSTEPS

  IMPLICIT NONE

  REAL( 8 ), PARAMETER :: DCONMIN = 1.0D-30

  CHARACTER( 512 ) :: IN_PATH, OUT_PATH, LOG_PATH
  INTEGER          :: N_CELLS, ITMSTEP, TRACK_TIME
  INTEGER          :: DELT_SEC, I, S, STAT_ENV
  INTEGER          :: IN_UNIT, OUT_UNIT

  INTERFACE
    SUBROUTINE HRSOLVER( JDATE, JTIME, C, R, L )
      INTEGER, INTENT( IN ) :: JDATE, JTIME, C, R, L
    END SUBROUTINE HRSOLVER
  END INTERFACE

  IF ( COMMAND_ARGUMENT_COUNT() .LT. 2 ) THEN
    WRITE( 0, '(A)' ) 'Usage: ebi_box_driver <input_bin> <output_bin>'
    STOP 1
  END IF

  CALL GET_COMMAND_ARGUMENT( 1, IN_PATH )
  CALL GET_COMMAND_ARGUMENT( 2, OUT_PATH )

  ! Redirect HRINIT/HRSOLVER LOGDEV output to scratch unless EBI_HARNESS_LOG is set.
  CALL GET_ENVIRONMENT_VARIABLE( 'EBI_HARNESS_LOG', LOG_PATH, STATUS=STAT_ENV )
  IF ( STAT_ENV .EQ. 0 .AND. LEN_TRIM( LOG_PATH ) .GT. 0 ) THEN
    OPEN( UNIT=LOGDEV, FILE=TRIM( LOG_PATH ), STATUS='REPLACE', ACTION='WRITE' )
  ELSE
    OPEN( UNIT=LOGDEV, STATUS='SCRATCH', ACTION='READWRITE' )
  END IF

  ! Allocate YCCELL large enough for MAXVAL(CGRID_INDEX) (hrsolver.F L358).
  MODEL_SPECIES = MAX( NUMB_MECH_SPC, MAXVAL( CGRID_INDEX ) )
  PECOL_OFFSET  = 0
  PEROW_OFFSET  = 0
  CALL_DEG      = .FALSE.
  CALL_IRR      = .FALSE.

  CALL HRINIT

  IN_UNIT  = 21
  OUT_UNIT = 22
  OPEN( UNIT=IN_UNIT,  FILE=TRIM( IN_PATH ),  ACCESS='STREAM', FORM='UNFORMATTED', &
        STATUS='OLD',     ACTION='READ' )
  OPEN( UNIT=OUT_UNIT, FILE=TRIM( OUT_PATH ), ACCESS='STREAM', FORM='UNFORMATTED', &
        STATUS='REPLACE', ACTION='WRITE' )

  READ( IN_UNIT ) N_CELLS, ITMSTEP, TRACK_TIME
  CALL_IRR = ( TRACK_TIME .NE. 0 )

  ! Exact step setup from hrdriver.F lines 295-312
  CHEMSTEP = REAL( ITMSTEP, 8 ) / 60.0D0
  DELT_SEC = INT( DELTAT * 60.0D0 + 0.1D0 )
  IF ( DELT_SEC .GE. ITMSTEP ) THEN
    N_EBI_STEPS = 2
    EBI_TMSTEP  = 0.5D0 * CHEMSTEP
  ELSE
    IF ( MOD( ITMSTEP, DELT_SEC ) .EQ. 0 ) THEN
      N_EBI_STEPS = ITMSTEP / DELT_SEC
    ELSE
      N_EBI_STEPS = ITMSTEP / DELT_SEC + 1
    END IF
    EBI_TMSTEP = CHEMSTEP / REAL( N_EBI_STEPS, 8 )
  END IF
  N_INR_STEPS = 1
  NCELL       = 1

  DO I = 1, N_CELLS
    READ( IN_UNIT ) YC( 1:NUMB_MECH_SPC )
    READ( IN_UNIT ) RKI( 1:NRXNS )

    DO S = 1, NUMB_MECH_SPC
      YC( S ) = MAX( YC( S ), DCONMIN )
    END DO

    N_EBI_IT      = 0
    IRR_TOTAL_DTC = 0.0D0
    IRR_SUBSTEPS  = 0

    CALL HRSOLVER( 2022182, 120000, I, 1, 1 )

    DO S = 1, NUMB_MECH_SPC
      YC( S ) = MAX( YC( S ), DCONMIN )
    END DO

    WRITE( OUT_UNIT ) YC( 1:NUMB_MECH_SPC )
    WRITE( OUT_UNIT ) N_EBI_IT, IRR_SUBSTEPS, IRR_TOTAL_DTC
  END DO

  CLOSE( IN_UNIT )
  CLOSE( OUT_UNIT )
  CLOSE( LOGDEV )
END PROGRAM EBI_BOX_DRIVER
