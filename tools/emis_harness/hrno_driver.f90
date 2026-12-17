! Standalone reference driver for untouched CMAQ v6.0 hrno.F.
!
! Usage:
!   hrno_driver <input_bin> <output_bin>
!
! Binary input layout (native little-endian stream):
!   int32   ncols, nrows, n_steps, new_start_int, px_lsm_int
!   int32   stdate, sttime, runlen, tstep_out, tstep_sync
!   float32 growagno(ncols, nrows)
!   float32 ngrowagno(ncols, nrows)
!   float32 nonagno(ncols, nrows)
!   int32   init_ptype(ncols, nrows)
!   int32   init_pulsedate(ncols, nrows)
!   int32   init_pulsetime(ncols, nrows)
!   float32 init_rainfall(ncols, nrows, 24)
!   for each step s = 1..n_steps:
!     int32   jdate, jtime
!     float32 temp2(ncols, nrows)
!     float32 soit1(ncols, nrows)
!     float32 soim1(ncols, nrows)
!     float32 wsat(ncols, nrows)
!     int32   sltyp(ncols, nrows)
!     float32 rn(ncols, nrows)
!     float32 rc(ncols, nrows)
!
! Binary output layout:
!   for each step s = 1..n_steps:
!     float32 nopol(ncols, nrows)
!   at end:
!     int32   ptype(ncols, nrows)
!     int32   pulsedate(ncols, nrows)
!     int32   pulsetime(ncols, nrows)
!     float32 rainfall(ncols, nrows, 24)

PROGRAM HRNO_DRIVER
  USE RUNTIME_VARS
  USE HGRD_DEFN
  USE ASX_DATA_MOD
  USE centralized_io_module

  IMPLICIT NONE

  INTERFACE
    SUBROUTINE HRNO( JDATE, JTIME, TSTEP, NOPOL, L_DESID_DIAG )
      INTEGER, INTENT( IN )  :: JDATE
      INTEGER, INTENT( IN )  :: JTIME
      INTEGER, INTENT( IN )  :: TSTEP( 3 )
      REAL,    INTENT( OUT ) :: NOPOL( :,: )
      LOGICAL, INTENT( IN )  :: L_DESID_DIAG
    END SUBROUTINE HRNO
  END INTERFACE

  CHARACTER( 512 ) :: IN_PATH, OUT_PATH
  INTEGER :: IN_U, OUT_U
  INTEGER :: N_STEPS, NEW_START_INT, PX_LSM_INT, TSTEP_OUT, TSTEP_SYNC
  INTEGER :: S, JDATE, JTIME, TSTEP( 3 )
  REAL, ALLOCATABLE :: NOPOL( :,: )

  IF ( COMMAND_ARGUMENT_COUNT() .LT. 2 ) THEN
    WRITE( 0, '(A)' ) 'Usage: hrno_driver <input_bin> <output_bin>'
    STOP 1
  END IF

  CALL GET_COMMAND_ARGUMENT( 1, IN_PATH )
  CALL GET_COMMAND_ARGUMENT( 2, OUT_PATH )
  OPEN( UNIT=LOGDEV, STATUS='SCRATCH', ACTION='READWRITE' )

  IN_U = 21
  OUT_U = 22
  OPEN( UNIT=IN_U,  FILE=TRIM( IN_PATH ),  ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD',     ACTION='READ' )
  OPEN( UNIT=OUT_U, FILE=TRIM( OUT_PATH ), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE', ACTION='WRITE' )

  READ( IN_U ) NCOLS, NROWS, N_STEPS, NEW_START_INT, PX_LSM_INT
  READ( IN_U ) STDATE, STTIME, RUNLEN, TSTEP_OUT, TSTEP_SYNC

  GL_NCOLS = NCOLS
  GL_NROWS = NROWS
  NEW_START = ( NEW_START_INT .NE. 0 )
  PX_LSM = ( PX_LSM_INT .NE. 0 )
  CLM_LSM = .FALSE.
  NOAH_LSM = .FALSE.

  ALLOCATE( GROWAGNO( NCOLS, NROWS ), NGROWAGNO( NCOLS, NROWS ), NONAGNO( NCOLS, NROWS ) )
  ALLOCATE( PULSEDATE( NCOLS, NROWS ), PULSETIME( NCOLS, NROWS ), PTYPE( NCOLS, NROWS ) )
  ALLOCATE( RAINFALL( NCOLS, NROWS, 24 ) )
  ALLOCATE( MET_DATA%RN( NCOLS, NROWS ), MET_DATA%RC( NCOLS, NROWS ) )
  ALLOCATE( MET_DATA%TEMP2( NCOLS, NROWS ), MET_DATA%SOIM1( NCOLS, NROWS ), MET_DATA%SOIT1( NCOLS, NROWS ) )
  ALLOCATE( GRID_DATA%SLTYP( NCOLS, NROWS ), GRID_DATA%WSAT( NCOLS, NROWS ) )
  ALLOCATE( NOPOL( NCOLS, NROWS ) )

  READ( IN_U ) GROWAGNO
  READ( IN_U ) NGROWAGNO
  READ( IN_U ) NONAGNO
  READ( IN_U ) PTYPE
  READ( IN_U ) PULSEDATE
  READ( IN_U ) PULSETIME
  READ( IN_U ) RAINFALL

  TSTEP = (/ TSTEP_OUT, TSTEP_SYNC, TSTEP_OUT /)

  ! Initialization call (matches BEIS_INIT -> HRNO with INITTIME=.TRUE.)
  CALL HRNO( STDATE, STTIME, TSTEP, NOPOL, .FALSE. )

  DO S = 1, N_STEPS
    READ( IN_U ) JDATE, JTIME
    READ( IN_U ) MET_DATA%TEMP2
    READ( IN_U ) MET_DATA%SOIT1
    READ( IN_U ) MET_DATA%SOIM1
    READ( IN_U ) GRID_DATA%WSAT
    READ( IN_U ) GRID_DATA%SLTYP
    READ( IN_U ) MET_DATA%RN
    READ( IN_U ) MET_DATA%RC
    NOPOL = 0.0
    CALL HRNO( JDATE, JTIME, TSTEP, NOPOL, .FALSE. )
    WRITE( OUT_U ) NOPOL
  END DO

  WRITE( OUT_U ) PTYPE
  WRITE( OUT_U ) PULSEDATE
  WRITE( OUT_U ) PULSETIME
  WRITE( OUT_U ) RAINFALL

  CLOSE( IN_U )
  CLOSE( OUT_U )
  CLOSE( LOGDEV )
END PROGRAM HRNO_DRIVER
