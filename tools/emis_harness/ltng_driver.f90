! Standalone reference driver for untouched CMAQ v6.0 LTNG_DEFN.F.
!
! Usage:
!   ltng_driver <input_bin> <output_bin>
!
! Binary input layout (native little-endian stream):
!   int32   ncols, nrows, nlays, n_hours, use_ltng_data, lno_option
!   int32   stdate, sttime
!   float64 xcell_gd, ycell_gd
!   float32 vgtop_gd, molsncg, molsnic
!   float32 vglvs_gd(nlays + 1)
!   float32 ocnmask(ncols, nrows)      ! Fortran col-major -> Python passes (ny, nx) C-order
!   float32 iccg_sum(ncols, nrows)
!   float32 iccg_win(ncols, nrows)
!   float32 slope(ncols, nrows)
!   float32 intercept(ncols, nrows)
!   float32 slope_lg(ncols, nrows)
!   float32 intercept_lg(ncols, nrows)
!   for each hour h = 1..n_hours:
!     int32   jdate, jtime
!     float32 prsfc(ncols, nrows)
!     float32 lnt(ncols, nrows)
!     float32 rc(ncols, nrows)
!
! Binary output layout:
!   for each hour h = 1..n_hours:
!     float32 vdemis_lt(ncols, nrows, nlays)   ! Fortran col-major -> Python reads (nlays, ny, nx)

PROGRAM LTNG_DRIVER
  USE RUNTIME_VARS
  USE DESID_VARS
  USE GRID_CONF
  USE CENTRALIZED_IO_MODULE
  USE LTNG_DEFN, ONLY : VDEMIS_LT, LTNG_INIT, GET_LTNG

  IMPLICIT NONE

  CHARACTER( 512 ) :: IN_PATH, OUT_PATH
  INTEGER :: IN_U, OUT_U
  INTEGER :: NLAYS, N_HOURS, USE_DATA_INT, H
  INTEGER :: JDATE, JTIME, TSTEP( 3 )
  LOGICAL :: OK

  IF ( COMMAND_ARGUMENT_COUNT() .LT. 2 ) THEN
    WRITE( 0, '(A)' ) 'Usage: ltng_driver <input_bin> <output_bin>'
    STOP 1
  END IF

  CALL GET_COMMAND_ARGUMENT( 1, IN_PATH )
  CALL GET_COMMAND_ARGUMENT( 2, OUT_PATH )
  OPEN( UNIT=LOGDEV, STATUS='SCRATCH', ACTION='READWRITE' )

  IN_U = 21
  OUT_U = 22
  OPEN( UNIT=IN_U,  FILE=TRIM( IN_PATH ),  ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD',     ACTION='READ' )
  OPEN( UNIT=OUT_U, FILE=TRIM( OUT_PATH ), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE', ACTION='WRITE' )

  READ( IN_U ) NCOLS, NROWS, NLAYS, N_HOURS, USE_DATA_INT, LNO_OPTION
  READ( IN_U ) STDATE, STTIME
  READ( IN_U ) XCELL_GD, YCELL_GD
  READ( IN_U ) VGTOP_GD, MOLSNCG, MOLSNIC

  GL_NCOLS = NCOLS
  GL_NROWS = NROWS
  DESID_LAYS = NLAYS
  LTNG_NO = .TRUE.
  LTNGON_DATA = ( USE_DATA_INT .NE. 0 )
  LTNGDIAG = .FALSE.

  ALLOCATE( VGLVS_GD( NLAYS + 1 ) )
  ALLOCATE( OCEAN_MASK( NCOLS, NROWS ), ICCG_SUM( NCOLS, NROWS ), ICCG_WIN( NCOLS, NROWS ) )
  ALLOCATE( SLOPE( NCOLS, NROWS ), INTERCEPT( NCOLS, NROWS ) )
  ALLOCATE( SLOPE_lg( NCOLS, NROWS ), INTERCEPT_lg( NCOLS, NROWS ) )
  ALLOCATE( CUR_PRSFC( NCOLS, NROWS ), CUR_LNT( NCOLS, NROWS ), CUR_RC( NCOLS, NROWS ) )

  READ( IN_U ) VGLVS_GD
  READ( IN_U ) OCEAN_MASK
  READ( IN_U ) ICCG_SUM
  READ( IN_U ) ICCG_WIN
  READ( IN_U ) SLOPE
  READ( IN_U ) INTERCEPT
  READ( IN_U ) SLOPE_lg
  READ( IN_U ) INTERCEPT_lg

  TSTEP = (/ 10000, 10000, 10000 /)
  OK = LTNG_INIT( STDATE, STTIME, TSTEP( 1 ) )
  IF ( .NOT. OK ) THEN
    WRITE( 0, * ) 'LTNG_INIT returned .FALSE.'
    STOP 2
  END IF

  DO H = 1, N_HOURS
    READ( IN_U ) JDATE, JTIME
    READ( IN_U ) CUR_PRSFC
    READ( IN_U ) CUR_LNT
    READ( IN_U ) CUR_RC
    CALL GET_LTNG( JDATE, JTIME, TSTEP, .FALSE. )
    WRITE( OUT_U ) VDEMIS_LT( 1:NCOLS, 1:NROWS, 1:NLAYS )
  END DO

  CLOSE( IN_U )
  CLOSE( OUT_U )
  CLOSE( LOGDEV )
END PROGRAM LTNG_DRIVER
