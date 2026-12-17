! Standalone binary-stream reference driver around untouched CMAQ v6.0
! const_mod.f90, delta_zs.f, preplm.f, plmris.F, fire_plmris.F, and plsprd.f,
! plus exact verbatim PTMET.F (cell-column met + C-stagger wind averaging) and
! PT3D_DEFN.F (L1078-1374 & L761-774) plume spread, layer-fraction allocation,
! fire smoldering redistribution, and negative-fraction renormalization.
!
! Compiles cleanly in both:
!   - Native CMAQ v6.0 REAL(4) precision (`pt3d_driver`)
!   - Promoted REAL(8) precision with `-freal-4-real-8` (`pt3d_driver_r8`)
!
! Usage:
!   pt3d_driver <input_bin> <output_bin>
!
! Binary input layout (native little-endian stream; all floats stored as float64
! on disk and cast to default REAL inside Fortran so both REAL(4) and REAL(8)
! builds share the exact same I/O format):
!   int32   ncols, nrows, emlays, n_src, fire_int, ipvert
!   float64 vgtop_pa
!   float64 vglvs(emlays + 1)                   ! VGLVSXG(0:emlays)
!   float64 zf(ncols, nrows, emlays)            ! Fortran col-major -> Python (emlays, nrows, ncols)
!   float64 zh(ncols, nrows, emlays)
!   float64 ta(ncols, nrows, emlays)
!   float64 qv(ncols, nrows, emlays)
!   float64 dens1(ncols, nrows)                 ! Layer-1 air density [kg m^-3]
!   float64 uwindc(ncols + 1, nrows, emlays)    ! C-staggered u (Python: (emlays, nrows, ncols+1))
!   float64 vwindc(ncols, nrows + 1, emlays)    ! C-staggered v (Python: (emlays, nrows+1, ncols))
!   float64 hfx(ncols, nrows)                   ! Sensible heat flux [W m^-2]
!   float64 pbl(ncols, nrows)                   ! Mixing height [m]
!   float64 temp2(ncols, nrows)                 ! 2-m temperature [K]
!   float64 ustar(ncols, nrows)                 ! Friction velocity [m s^-1]
!   float64 prsfc(ncols, nrows)                 ! Surface pressure [Pa]
!   int32   stk_col(n_src)                      ! 1-based column index [1..ncols]
!   int32   stk_row(n_src)                      ! 1-based row index [1..nrows]
!   float64 stkht(n_src)                        ! [m]
!   float64 stkdm(n_src)                        ! [m]
!   float64 stktk(n_src)                        ! [K]
!   float64 stkve(n_src)                        ! [m s^-1]
!   float64 hflux(n_src)                        ! Fire heat flux [BTU/s convention per PT3D_DEFN.F L1071]
!   float64 acres(n_src)                        ! Fire acres burned [acres/day]
!
! Binary output layout (float64 / int32 stream):
!   int32   ptlays
!   int32   lstk_out(n_src)                     ! 1-based
!   int32   lpbl_out(n_src)                     ! 1-based
!   int32   lbot_out(n_src)                     ! 1-based
!   int32   ltop_out(n_src)                     ! 1-based
!   float64 tstk_out(n_src)
!   float64 wstk_out(n_src)
!   float64 zplm_out(n_src)
!   float64 zbot_out(n_src)
!   float64 ztop_out(n_src)
!   float64 tfrac_out(emlays, n_src)            ! Fortran col-major -> Python (n_src, emlays)

PROGRAM PT3D_DRIVER
  USE CONST,        ONLY : CPD
  USE RUNTIME_VARS, ONLY : LOGDEV

  IMPLICIT NONE

  REAL, PARAMETER :: USTARMIN  = 0.1
  REAL, PARAMETER :: CONVPA    = 1.0E-2
  REAL, PARAMETER :: BTU2M4PS3 = 9.2752E-03

  CHARACTER( 512 ) :: IN_PATH, OUT_PATH
  INTEGER :: IN_U, OUT_U
  INTEGER :: NCOLS, NROWS, EMLAYS, N_SRC, FIRE_INT, IPVERT
  INTEGER :: S, L, MYC, MYR, PTLAYS
  INTEGER :: LSTK, LPBL, LBOT, LTOP
  LOGICAL :: FIREFLG

  ! float64 I/O staging arrays
  REAL( 8 ) :: VGTOP_D
  REAL( 8 ), ALLOCATABLE :: VGLVS_D( : )
  REAL( 8 ), ALLOCATABLE :: ZF_D( :,:,: ), ZH_D( :,:,: ), TA_D( :,:,: ), QV_D( :,:,: )
  REAL( 8 ), ALLOCATABLE :: DENS1_D( :,: )
  REAL( 8 ), ALLOCATABLE :: UWINDC_D( :,:,: ), VWINDC_D( :,:,: )
  REAL( 8 ), ALLOCATABLE :: HFX_D( :,: ), PBL_D( :,: ), TEMP2_D( :,: ), USTAR_D( :,: ), PRSFC_D( :,: )
  INTEGER,   ALLOCATABLE :: STK_COL( : ), STK_ROW( : )
  REAL( 8 ), ALLOCATABLE :: STKHT_D( : ), STKDM_D( : ), STKTK_D( : ), STKVE_D( : )
  REAL( 8 ), ALLOCATABLE :: HFLUX_D( : ), ACRES_D( : )

  ! Native-precision CMAQ arrays (REAL(4) in pt3d_driver, REAL(8) in pt3d_driver_r8)
  REAL :: VGTOP_GD
  REAL, ALLOCATABLE :: VGLVSXG( : )
  REAL, ALLOCATABLE :: LOC_ZF( :,:,: ), LOC_ZH( :,:,: ), LOC_TA( :,:,: ), LOC_QV( :,:,: )
  REAL, ALLOCATABLE :: LOC_DENS1( :,: )
  REAL, ALLOCATABLE :: LOC_UWIND( :,:,: ), LOC_VWIND( :,:,: )
  REAL, ALLOCATABLE :: LOC_HFX( :,: ), LOC_PBL( :,: ), LOC_TEMP2( :,: ), LOC_USTAR( :,: ), LOC_PRSFC( :,: )
  REAL, ALLOCATABLE :: STK_HT( : ), STK_DM( : ), STK_TK( : ), STK_VEL( : )
  REAL, ALLOCATABLE :: BFLUX( : ), ACRES( : )

  ! Per-source working arrays matching PTMET_DATA and PT3D_DEFN
  INTEGER, ALLOCATABLE :: SRC_MAP( : )
  REAL, ALLOCATABLE :: P_ZF( :,: ), P_ZH( :,: ), P_TA( :,: ), P_QV( :,: )
  REAL, ALLOCATABLE :: P_UWIND( :,: ), P_VWIND( :,: )
  REAL, ALLOCATABLE :: P_ZSTK( :,: ), P_DDZF( :,: )
  REAL, ALLOCATABLE :: P_HFX( : ), P_HMIX( : ), P_TSFC( : ), P_USTAR( : ), P_PRSFC( : ), P_DENS1( : )
  REAL, ALLOCATABLE :: P_ZZF( : ), P_PRESF( : ), P_DTHDZ( : ), P_WSPD( : )
  REAL, ALLOCATABLE :: TFRAC( :,: )

  REAL :: PSFC, USTMP, HFLX, TSTK, WSTK, ZPLM, ZBOT, ZTOP
  REAL :: ZDIFF, DDZ, MV, BESIZE, SFRACT

  ! Output staging arrays
  INTEGER,   ALLOCATABLE :: LSTK_OUT( : ), LPBL_OUT( : ), LBOT_OUT( : ), LTOP_OUT( : )
  REAL( 8 ), ALLOCATABLE :: TSTK_OUT( : ), WSTK_OUT( : ), ZPLM_OUT( : ), ZBOT_OUT( : ), ZTOP_OUT( : )
  REAL( 8 ), ALLOCATABLE :: TFRAC_OUT( :,: )

  INTERFACE
    SUBROUTINE DELTA_ZS( EMLAYS, MY_NSRC, SRC_MAP, STKHT, ZF, ZSTK, DDZF )
      INTEGER, INTENT( IN )  :: EMLAYS, MY_NSRC
      INTEGER, INTENT( IN )  :: SRC_MAP( : )
      REAL,    INTENT( IN )  :: STKHT( : )
      REAL,    INTENT( IN )  :: ZF( :,: )
      REAL,    INTENT( OUT ) :: ZSTK( :,: )
      REAL,    INTENT( OUT ) :: DDZF( :,: )
    END SUBROUTINE DELTA_ZS

    SUBROUTINE PREPLM( FIREFLG, EMLAYS, HMIX, HTS, PSFC, TS, DDZF, QV, &
                       TA, UW, VW, ZH, ZF, PRES, LSTK, LPBL, TSTK, &
                       WSTK, DTHDZ, WSPD )
      LOGICAL, INTENT( IN )  :: FIREFLG
      INTEGER, INTENT( IN )  :: EMLAYS
      REAL,    INTENT( IN )  :: HMIX, HTS, PSFC, TS
      REAL,    INTENT( IN )  :: DDZF( : ), QV( : ), TA( : ), UW( : ), VW( : ), ZH( : ), ZF( : )
      REAL,    INTENT( IN )  :: PRES( 0: )
      INTEGER, INTENT( OUT ) :: LSTK, LPBL
      REAL,    INTENT( OUT ) :: TSTK, WSTK
      REAL,    INTENT( OUT ) :: DTHDZ( : ), WSPD( : )
    END SUBROUTINE PREPLM

    SUBROUTINE PLMRIS( EMLAYS, LSTK, HFX, HMIX, STKDM, STKHT, STKTK, STKVE, &
                       TSTK, USTAR, DTHDZ, TA, WSPD, ZF, ZH, ZSTK, WSTK, ZPLM )
      INTEGER, INTENT( IN )    :: EMLAYS, LSTK
      REAL,    INTENT( IN )    :: HFX, HMIX, STKDM, STKHT, STKTK, STKVE, TSTK, USTAR
      REAL,    INTENT( IN )    :: DTHDZ( : ), TA( : ), WSPD( : ), ZF( 0: ), ZH( : ), ZSTK( : )
      REAL,    INTENT( INOUT ) :: WSTK
      REAL,    INTENT( OUT )   :: ZPLM
    END SUBROUTINE PLMRIS

    SUBROUTINE FIRE_PLMRIS( EMLAYS, LSTK, HFX, HMIX, BFLX, TSTK, USTAR, &
                            DTHDZ, TA, WSPD, ZF, WSTK, ZPLM )
      INTEGER, INTENT( IN )    :: EMLAYS, LSTK
      REAL,    INTENT( IN )    :: HFX, HMIX, BFLX, TSTK, USTAR
      REAL,    INTENT( IN )    :: DTHDZ( : ), TA( : ), WSPD( : ), ZF( 0: )
      REAL,    INTENT( INOUT ) :: WSTK
      REAL,    INTENT( OUT )   :: ZPLM
    END SUBROUTINE FIRE_PLMRIS

    SUBROUTINE PLSPRD( DTHDZ, ZF, KZ, CEFSTK, PLTOP, PLBOT )
      REAL,    INTENT( IN )  :: DTHDZ( : ), ZF( 0: )
      INTEGER, INTENT( IN )  :: KZ
      REAL,    INTENT( IN )  :: CEFSTK
      REAL,    INTENT( OUT ) :: PLTOP, PLBOT
    END SUBROUTINE PLSPRD
  END INTERFACE

  IF ( COMMAND_ARGUMENT_COUNT() .LT. 2 ) THEN
    WRITE( 0, '(A)' ) 'Usage: pt3d_driver <input_bin> <output_bin>'
    STOP 1
  END IF

  CALL GET_COMMAND_ARGUMENT( 1, IN_PATH )
  CALL GET_COMMAND_ARGUMENT( 2, OUT_PATH )
  OPEN( UNIT=LOGDEV, STATUS='SCRATCH', ACTION='READWRITE' )

  IN_U = 21
  OUT_U = 22
  OPEN( UNIT=IN_U,  FILE=TRIM( IN_PATH ),  ACCESS='STREAM', FORM='UNFORMATTED', STATUS='OLD',     ACTION='READ' )
  OPEN( UNIT=OUT_U, FILE=TRIM( OUT_PATH ), ACCESS='STREAM', FORM='UNFORMATTED', STATUS='REPLACE', ACTION='WRITE' )

  READ( IN_U ) NCOLS, NROWS, EMLAYS, N_SRC, FIRE_INT, IPVERT
  READ( IN_U ) VGTOP_D

  FIREFLG = ( FIRE_INT .NE. 0 )

  ALLOCATE( VGLVS_D( 0:EMLAYS ) )
  ALLOCATE( ZF_D( NCOLS, NROWS, EMLAYS ), ZH_D( NCOLS, NROWS, EMLAYS ) )
  ALLOCATE( TA_D( NCOLS, NROWS, EMLAYS ), QV_D( NCOLS, NROWS, EMLAYS ) )
  ALLOCATE( DENS1_D( NCOLS, NROWS ) )
  ALLOCATE( UWINDC_D( NCOLS + 1, NROWS, EMLAYS ), VWINDC_D( NCOLS, NROWS + 1, EMLAYS ) )
  ALLOCATE( HFX_D( NCOLS, NROWS ), PBL_D( NCOLS, NROWS ), TEMP2_D( NCOLS, NROWS ) )
  ALLOCATE( USTAR_D( NCOLS, NROWS ), PRSFC_D( NCOLS, NROWS ) )
  ALLOCATE( STK_COL( N_SRC ), STK_ROW( N_SRC ) )
  ALLOCATE( STKHT_D( N_SRC ), STKDM_D( N_SRC ), STKTK_D( N_SRC ), STKVE_D( N_SRC ) )
  ALLOCATE( HFLUX_D( N_SRC ), ACRES_D( N_SRC ) )

  READ( IN_U ) VGLVS_D
  READ( IN_U ) ZF_D
  READ( IN_U ) ZH_D
  READ( IN_U ) TA_D
  READ( IN_U ) QV_D
  READ( IN_U ) DENS1_D
  READ( IN_U ) UWINDC_D
  READ( IN_U ) VWINDC_D
  READ( IN_U ) HFX_D
  READ( IN_U ) PBL_D
  READ( IN_U ) TEMP2_D
  READ( IN_U ) USTAR_D
  READ( IN_U ) PRSFC_D
  IF ( N_SRC .GT. 0 ) THEN
    READ( IN_U ) STK_COL
    READ( IN_U ) STK_ROW
    READ( IN_U ) STKHT_D
    READ( IN_U ) STKDM_D
    READ( IN_U ) STKTK_D
    READ( IN_U ) STKVE_D
    READ( IN_U ) HFLUX_D
    READ( IN_U ) ACRES_D
  END IF

  ! Cast float64 inputs to native default REAL (REAL(4) or promoted REAL(8))
  VGTOP_GD = REAL( VGTOP_D )
  ALLOCATE( VGLVSXG( 0:EMLAYS ) )
  VGLVSXG = REAL( VGLVS_D )

  ALLOCATE( LOC_ZF( NCOLS, NROWS, EMLAYS ), LOC_ZH( NCOLS, NROWS, EMLAYS ) )
  ALLOCATE( LOC_TA( NCOLS, NROWS, EMLAYS ), LOC_QV( NCOLS, NROWS, EMLAYS ) )
  ALLOCATE( LOC_DENS1( NCOLS, NROWS ) )
  ALLOCATE( LOC_UWIND( NCOLS + 1, NROWS, EMLAYS ), LOC_VWIND( NCOLS, NROWS + 1, EMLAYS ) )
  ALLOCATE( LOC_HFX( NCOLS, NROWS ), LOC_PBL( NCOLS, NROWS ), LOC_TEMP2( NCOLS, NROWS ) )
  ALLOCATE( LOC_USTAR( NCOLS, NROWS ), LOC_PRSFC( NCOLS, NROWS ) )

  LOC_ZF    = REAL( ZF_D )
  LOC_ZH    = REAL( ZH_D )
  LOC_TA    = REAL( TA_D )
  LOC_QV    = REAL( QV_D )
  LOC_DENS1 = REAL( DENS1_D )
  LOC_UWIND = REAL( UWINDC_D )
  LOC_VWIND = REAL( VWINDC_D )
  LOC_HFX   = REAL( HFX_D )
  LOC_PBL   = REAL( PBL_D )
  LOC_TEMP2 = REAL( TEMP2_D )
  LOC_USTAR = REAL( USTAR_D )
  LOC_PRSFC = REAL( PRSFC_D )

  ALLOCATE( STK_HT( N_SRC ), STK_DM( N_SRC ), STK_TK( N_SRC ), STK_VEL( N_SRC ) )
  ALLOCATE( BFLUX( N_SRC ), ACRES( N_SRC ), SRC_MAP( N_SRC ) )
  ALLOCATE( P_ZF( EMLAYS, N_SRC ), P_ZH( EMLAYS, N_SRC ), P_TA( EMLAYS, N_SRC ), P_QV( EMLAYS, N_SRC ) )
  ALLOCATE( P_UWIND( EMLAYS, N_SRC ), P_VWIND( EMLAYS, N_SRC ) )
  ALLOCATE( P_ZSTK( EMLAYS, N_SRC ), P_DDZF( EMLAYS, N_SRC ) )
  ALLOCATE( P_HFX( N_SRC ), P_HMIX( N_SRC ), P_TSFC( N_SRC ), P_USTAR( N_SRC ), P_PRSFC( N_SRC ), P_DENS1( N_SRC ) )
  ALLOCATE( P_ZZF( 0:EMLAYS ), P_PRESF( 0:EMLAYS ), P_DTHDZ( EMLAYS ), P_WSPD( EMLAYS ) )
  ALLOCATE( TFRAC( EMLAYS, N_SRC ) )

  ALLOCATE( LSTK_OUT( N_SRC ), LPBL_OUT( N_SRC ), LBOT_OUT( N_SRC ), LTOP_OUT( N_SRC ) )
  ALLOCATE( TSTK_OUT( N_SRC ), WSTK_OUT( N_SRC ), ZPLM_OUT( N_SRC ), ZBOT_OUT( N_SRC ), ZTOP_OUT( N_SRC ) )
  ALLOCATE( TFRAC_OUT( EMLAYS, N_SRC ) )

  STK_HT  = REAL( STKHT_D )
  STK_DM  = REAL( STKDM_D )
  STK_TK  = REAL( STKTK_D )
  STK_VEL = REAL( STKVE_D )
  ACRES   = REAL( ACRES_D )
  IF ( FIREFLG ) THEN
    BFLUX = REAL( HFLUX_D ) * BTU2M4PS3
  ELSE
    BFLUX = 0.0
  END IF

  ! Exact PTMET.F L294-343 cell-column gather + C-stagger wind averaging + DELTA_ZS
  DO S = 1, N_SRC
    SRC_MAP( S ) = S
    MYC = STK_COL( S )
    MYR = STK_ROW( S )
    P_HFX( S )   = LOC_HFX( MYC, MYR )
    P_HMIX( S )  = LOC_PBL( MYC, MYR )
    P_TSFC( S )  = LOC_TEMP2( MYC, MYR )
    P_USTAR( S ) = LOC_USTAR( MYC, MYR )
    P_PRSFC( S ) = LOC_PRSFC( MYC, MYR )
    P_DENS1( S ) = LOC_DENS1( MYC, MYR )
    DO L = 1, EMLAYS
      P_ZH( L, S )    = LOC_ZH( MYC, MYR, L )
      P_ZF( L, S )    = LOC_ZF( MYC, MYR, L )
      P_TA( L, S )    = LOC_TA( MYC, MYR, L )
      P_QV( L, S )    = LOC_QV( MYC, MYR, L )
      P_UWIND( L, S ) = 0.5 * ( LOC_UWIND( MYC, MYR, L ) + LOC_UWIND( MYC + 1, MYR, L ) )
      P_VWIND( L, S ) = 0.5 * ( LOC_VWIND( MYC, MYR, L ) + LOC_VWIND( MYC, MYR + 1, L ) )
    END DO
  END DO

  IF ( N_SRC .GT. 0 ) THEN
    CALL DELTA_ZS( EMLAYS, N_SRC, SRC_MAP, STK_HT, P_ZF, P_ZSTK, P_DDZF )
  END IF

  ! Exact PT3D_DEFN.F L754, L1078-1374 CALC_PLUME_HEIGHT loop
  TFRAC = 0.0
  LSTK_OUT = 1
  LPBL_OUT = 1
  LBOT_OUT = 1
  LTOP_OUT = 1
  TSTK_OUT = 0.0D0
  WSTK_OUT = 0.0D0
  ZPLM_OUT = 0.0D0
  ZBOT_OUT = 0.0D0
  ZTOP_OUT = 0.0D0

  DO S = 1, N_SRC

    IF ( FIREFLG ) THEN
      IF ( BFLUX( S ) .LE. 0.0 ) THEN
        TFRAC( 1, S ) = 1.0
        TFRAC( 2:EMLAYS, S ) = 0.0
        LSTK_OUT( S ) = 1
        LPBL_OUT( S ) = 1
        LBOT_OUT( S ) = 1
        LTOP_OUT( S ) = 1
        TSTK_OUT( S ) = DBLE( P_TSFC( S ) )
        WSTK_OUT( S ) = 0.0D0
        ZPLM_OUT( S ) = 0.0D0
        ZBOT_OUT( S ) = 0.0D0
        ZTOP_OUT( S ) = 0.0D0
        CYCLE
      END IF
    END IF

    P_ZZF( 0 ) = 0.0
    P_ZZF( 1:EMLAYS ) = P_ZF( 1:EMLAYS, S )

    ! PT3D_DEFN.F L1162-1169
    PSFC = P_PRSFC( S )
    DO L = 0, EMLAYS
      P_PRESF( L ) = ( VGLVSXG( L ) * ( PSFC - VGTOP_GD ) + VGTOP_GD ) * CONVPA
    END DO
    PSFC = CONVPA * PSFC

    ! PT3D_DEFN.F L1172-1179
    CALL PREPLM( FIREFLG, EMLAYS, &
                 P_HMIX( S ), STK_HT( S ), PSFC, &
                 P_TSFC( S ), P_DDZF( :, S ), &
                 P_QV( :, S ), P_TA( :, S ), &
                 P_UWIND( :, S ), P_VWIND( :, S ), &
                 P_ZH( :, S ), P_ZF( :, S ), &
                 P_PRESF, LSTK, LPBL, TSTK, WSTK, &
                 P_DTHDZ, P_WSPD )

    ! PT3D_DEFN.F L1183-1186
    USTMP = MAX( P_USTAR( S ), USTARMIN )
    HFLX  = P_HFX( S ) / ( CPD * P_DENS1( S ) )

    ! PT3D_DEFN.F L1188-1204
    IF ( .NOT. FIREFLG ) THEN
      CALL PLMRIS( EMLAYS, LSTK, HFLX, P_HMIX( S ), &
                   STK_DM( S ), STK_HT( S ), &
                   STK_TK( S ), STK_VEL( S ), &
                   TSTK, USTMP, &
                   P_DTHDZ, P_TA( :, S ), &
                   P_WSPD, P_ZZF, &
                   P_ZH( :, S ), P_ZSTK( :, S ), &
                   WSTK, ZPLM )
    ELSE
      CALL FIRE_PLMRIS( EMLAYS, LSTK, HFLX, P_HMIX( S ), &
                        BFLUX( S ), &
                        TSTK, USTMP, &
                        P_DTHDZ, P_TA( :, S ), &
                        P_WSPD, P_ZZF, &
                        WSTK, ZPLM )
    END IF

    ! PT3D_DEFN.F L1211-1227
    IF ( IPVERT .EQ. 0 ) THEN
      IF ( FIREFLG ) THEN
        ZTOP = 1.5 * ZPLM
        ZBOT = 0.5 * ZPLM
      ELSE
        ZTOP = STK_HT( S ) + 1.5 * ( ZPLM - STK_HT( S ) )
        ZBOT = STK_HT( S ) + 0.5 * ( ZPLM - STK_HT( S ) )
      END IF
    ELSE
      CALL PLSPRD( P_DTHDZ, P_ZZF, EMLAYS, ZPLM, ZTOP, ZBOT )
    END IF

    ! PT3D_DEFN.F L1232-1241
    IF ( ZTOP .LT. STK_HT( S ) ) THEN
      WRITE( 0, * ) 'ERROR: ZTOP < STKHT for source ', S, ZBOT, ZTOP, STK_HT( S ), ZPLM
      STOP 4
    END IF

    ! PT3D_DEFN.F L1252-1321
    LBOT = EMLAYS
    DO L = 1, EMLAYS - 1
      IF ( ZBOT .LE. P_ZZF( L ) ) THEN
        LBOT = L
        EXIT
      ELSE
        TFRAC( L, S ) = 0.0
      END IF
    END DO

    IF ( ZTOP .LE. P_ZZF( LBOT ) ) THEN
      TFRAC( LBOT, S ) = 1.0
      LTOP = LBOT
      DO L = LBOT + 1, EMLAYS
        TFRAC( L, S ) = 0.0
      END DO
    ELSE IF ( LBOT .EQ. EMLAYS ) THEN
      TFRAC( LBOT, S ) = 1.0
      LTOP = EMLAYS
      DO L = 1, EMLAYS - 1
        TFRAC( L, S ) = 0.0
      END DO
    ELSE
      LTOP = EMLAYS
      DO L = LBOT + 1, EMLAYS
        IF ( ZTOP .LE. P_ZZF( L ) ) THEN
          LTOP = L
          EXIT
        END IF
      END DO

      ZDIFF = ZTOP - ZBOT
      IF ( ZDIFF .GT. 0.0 ) THEN
        DDZ = 1.0 / ZDIFF
        TFRAC( LBOT, S ) = DDZ * ( P_ZZF( LBOT ) - ZBOT )
        TFRAC( LTOP, S ) = DDZ * ( ZTOP - P_ZZF( LTOP - 1 ) )
      ELSE
        LBOT = 1
        LTOP = 1
        TFRAC( LBOT, S ) = 1.0
      END IF

      DO L = LBOT + 1, LTOP - 1
        TFRAC( L, S ) = DDZ * ( P_ZZF( L ) - P_ZZF( L - 1 ) )
      END DO

      DO L = LTOP + 1, EMLAYS
        TFRAC( L, S ) = 0.0
      END DO
    END IF

    ! PT3D_DEFN.F L1324-1337
    MV = MINVAL( TFRAC( 1:EMLAYS, S ) )
    IF ( MV .LT. 0.0 ) THEN
      TFRAC( 1, S ) = 1.0
      TFRAC( 2:EMLAYS, S ) = 0.0
    END IF

    ! PT3D_DEFN.F L1339-1371
    IF ( FIREFLG ) THEN
      IF ( ACRES( S ) .GT. 0.0 ) THEN
        BESIZE = 0.0703 * LOG( ACRES( S ) ) + 0.3
        BESIZE = MIN( BESIZE, 1.0 )
        SFRACT = 1.0 - BESIZE
      ELSE
        SFRACT = 1.0
      END IF

      ZDIFF = ZBOT - P_ZZF( 0 )
      IF ( ZDIFF .GT. 0.0 ) THEN
        DDZ = 1.0 / ZDIFF
        DO L = 1, LBOT - 1
          TFRAC( L, S ) = DDZ * ( P_ZZF( L ) - P_ZZF( L - 1 ) ) * SFRACT
        END DO
        TFRAC( LBOT, S ) = TFRAC( LBOT, S ) &
                         + ( DDZ * ( ZBOT - P_ZZF( LBOT - 1 ) ) - TFRAC( LBOT, S ) ) * SFRACT
      ELSE
        TFRAC( LBOT, S ) = TFRAC( LBOT, S ) * ( 1.0 - SFRACT )
      END IF

      DO L = LBOT + 1, LTOP
        TFRAC( L, S ) = TFRAC( L, S ) * ( 1.0 - SFRACT )
      END DO
    END IF

    LSTK_OUT( S ) = LSTK
    LPBL_OUT( S ) = LPBL
    LBOT_OUT( S ) = LBOT
    LTOP_OUT( S ) = LTOP
    TSTK_OUT( S ) = DBLE( TSTK )
    WSTK_OUT( S ) = DBLE( WSTK )
    ZPLM_OUT( S ) = DBLE( ZPLM )
    ZBOT_OUT( S ) = DBLE( ZBOT )
    ZTOP_OUT( S ) = DBLE( ZTOP )
  END DO

  ! Exact PT3D_DEFN.F L761-774 group-level negative floor, renormalize, and PTLAYS
  PTLAYS = 1
  IF ( N_SRC .GT. 0 ) THEN
    IF ( MINVAL( TFRAC ) .LT. 0.0 ) THEN
      WHERE ( TFRAC( :,: ) .LT. 0.0 ) TFRAC( :,: ) = 0.0
      DO S = 1, N_SRC
        TFRAC( :, S ) = TFRAC( :, S ) / SUM( TFRAC( :, S ) )
      END DO
    END IF

    DO L = EMLAYS, 1, -1
      PTLAYS = L
      IF ( COUNT( TFRAC( L, : ) .EQ. 0.0 ) .LT. N_SRC ) EXIT
    END DO
  END IF

  TFRAC_OUT = DBLE( TFRAC )

  WRITE( OUT_U ) PTLAYS
  IF ( N_SRC .GT. 0 ) THEN
    WRITE( OUT_U ) LSTK_OUT
    WRITE( OUT_U ) LPBL_OUT
    WRITE( OUT_U ) LBOT_OUT
    WRITE( OUT_U ) LTOP_OUT
    WRITE( OUT_U ) TSTK_OUT
    WRITE( OUT_U ) WSTK_OUT
    WRITE( OUT_U ) ZPLM_OUT
    WRITE( OUT_U ) ZBOT_OUT
    WRITE( OUT_U ) ZTOP_OUT
    WRITE( OUT_U ) TFRAC_OUT
  END IF

  CLOSE( IN_U )
  CLOSE( OUT_U )
  CLOSE( LOGDEV )
END PROGRAM PT3D_DRIVER
