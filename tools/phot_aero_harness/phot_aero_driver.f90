! Standalone Fortran reference driver for untouched CMAQ v6.0 inline aerosol
! optical properties: INIT_AERO_DATA + GET_AERO_DATA + FAST_OPTICS + NEW_OPTICS
! aerosol terms (tau, ssa, g, dtscat_a, dtabs_a) and 550 nm AOD (TAU_AERO_550).
!
! Modes:
!   dump_species <gc.nml> <ae.nml> <nr.nml> <tr.nml> <phot_optics.dat>
!   get_aero_data <gc.nml> <ae.nml> <nr.nml> <tr.nml> <phot_optics.dat> <in.bin> <out.bin>
!   fast_optics   <gc.nml> <ae.nml> <nr.nml> <tr.nml> <phot_optics.dat> <in.bin> <out.bin>
!
! All binary I/O uses Fortran unformatted stream in IEEE float64 (little-endian).

PROGRAM PHOT_AERO_DRIVER
  USE RUNTIME_VARS
  USE GRID_CONF
  USE CGRID_SPCS
  USE AERO_DATA
  USE CSQY_DATA
  USE AERO_PHOTDATA
  IMPLICIT NONE

  CHARACTER( 32 )  :: MODE
  CHARACTER( 256 ) :: OPTICS_PATH, IN_PATH, OUT_PATH
  INTEGER :: NARGS, IU_IN, IU_OUT, I, L, V, M, SPC
  INTEGER :: N_COLS, N_LAYS_IN, N_SPC_IN, N_PTS
  LOGICAL :: OK

  REAL( 8 ), ALLOCATABLE :: DZ_IN( :, : ), DENS_IN( :, : ), CGRID_IN( :, :, : )
  REAL, POINTER :: CGRID_PTR( :, :, :, : )
  REAL, TARGET, ALLOCATABLE :: CGRID_BUF( :, :, :, : )
  REAL, ALLOCATABLE :: DENS_3D( :, :, : )

  ! Per-column outputs (fp64)
  REAL( 8 ), ALLOCATABLE :: OUT_BEXT( :, :, : ), OUT_BSCAT( :, :, : ), OUT_GBAR( :, :, : )
  REAL( 8 ), ALLOCATABLE :: OUT_TAU( :, :, : ), OUT_SSA( :, :, : ), OUT_G( :, :, : )
  REAL( 8 ), ALLOCATABLE :: OUT_DTSCAT_A( :, :, : ), OUT_DTABS_A( :, :, : )
  REAL( 8 ), ALLOCATABLE :: OUT_EXT550( :, : ), OUT_AOD550( : )
  REAL( 8 ), ALLOCATABLE :: OUT_VOL( :, :, : ), OUT_DGN( :, :, : ), OUT_LSG( :, :, : )
  REAL( 8 ), ALLOCATABLE :: OUT_NR( :, :, :, : ), OUT_NI( :, :, :, : )

  ! Direct FAST_OPTICS mode arrays
  REAL( 8 ), ALLOCATABLE :: FO_IN( :, : ), FO_OUT( :, : )
  REAL :: FO_NR, FO_NI, FO_WL, FO_DGN, FO_SG, FO_BEXT, FO_BSCAT, FO_G
  REAL( 8 ) :: BEXT_V, BSCAT_V, DZ_V
  REAL( 8 ), PARAMETER :: SMALL = 1.0D-36

  NARGS = COMMAND_ARGUMENT_COUNT()
  IF ( NARGS .LT. 6 ) THEN
    WRITE( 0, * ) 'Usage: phot_aero_driver <dump_species|get_aero_data|fast_optics> ' // &
                  '<gc.nml> <ae.nml> <nr.nml> <tr.nml> <phot_optics.dat> [in.bin out.bin]'
    STOP 2
  END IF

  CALL GET_COMMAND_ARGUMENT( 1, MODE )
  CALL GET_COMMAND_ARGUMENT( 2, GC_NAMELIST )
  CALL GET_COMMAND_ARGUMENT( 3, AE_NAMELIST )
  CALL GET_COMMAND_ARGUMENT( 4, NR_NAMELIST )
  CALL GET_COMMAND_ARGUMENT( 5, TR_NAMELIST )
  CALL GET_COMMAND_ARGUMENT( 6, OPTICS_PATH )

  OPEN( UNIT=LOGDEV, FILE='/dev/null', STATUS='OLD', ACTION='WRITE' )

  ! EPA 12SE1 benchmark settings: volume mixing + FAST_OPTICS + 550 nm AOD
  CORE_SHELL = .FALSE.
  AEROSOL_OPTICS = 3
  CALCULATE_EXT_550 = .TRUE.

  CALL LOAD_PHOT_OPTICS_REFRACT( OPTICS_PATH, N_MODE )

  OK = CGRID_SPCS_INIT()
  IF ( .NOT. OK ) THEN
    WRITE( 0, * ) 'ERROR: CGRID_SPCS_INIT failed'
    STOP 1
  END IF

  IF ( TRIM( MODE ) .EQ. 'dump_species' ) THEN
    NLAYS = 35
    CALL MAP_AERO()
    CALL INIT_AERO_DATA()
    WRITE( *, '(A,I6)' ) 'N_AE_SPC=', N_AE_SPC
    WRITE( *, '(A,I6)' ) 'AE_STRT=', AE_STRT
    WRITE( *, '(A,I6)' ) 'N_AEROSPC=', N_AEROSPC
    WRITE( *, '(A,I6)' ) 'NWL_REF=', NWL_REF
    DO M = 1, NUM_REFRACTIVE
      WRITE( *, '(A,I3,1X,A16,2(1X,ES12.4))' ) 'REFRACT ', M, REFRACTIVE_INDEX( M )%NAME, &
        REFRACTIVE_INDEX( M )%REAL_PART( 1, 1 ), REFRACTIVE_INDEX( M )%IMAG_PART( 1, 1 )
    END DO
    DO I = 1, N_AE_SPC
      WRITE( *, '(A,I4,1X,A)' ) 'AE_SPC ', I, TRIM( AE_SPC( I ) )
    END DO
    DO SPC = 1, N_AEROSPC
      WRITE( *, '(A,I4,1X,A16,1X,A16,1X,F8.1,1X,L1,1X,L1)' ) 'AEROSPC ', SPC, &
        AEROSPC( SPC )%BULKNAME, AEROSPC( SPC )%OPTIC_SURR, AEROSPC( SPC )%DENSITY, &
        AEROSPC( SPC )%TRACER, AEROSPC( SPC )%NO_M2WET
    END DO
    STOP 0
  END IF

  IF ( NARGS .LT. 8 ) THEN
    WRITE( 0, * ) 'ERROR: in.bin and out.bin required for mode ' // TRIM( MODE )
    STOP 2
  END IF
  CALL GET_COMMAND_ARGUMENT( 7, IN_PATH )
  CALL GET_COMMAND_ARGUMENT( 8, OUT_PATH )

  IF ( TRIM( MODE ) .EQ. 'fast_optics' ) THEN
    OPEN( NEWUNIT=IU_IN, FILE=TRIM( IN_PATH ), ACCESS='STREAM', FORM='UNFORMATTED', &
          STATUS='OLD', ACTION='READ' )
    READ( IU_IN ) N_PTS
    ALLOCATE( FO_IN( 5, N_PTS ), FO_OUT( 3, N_PTS ) )
    READ( IU_IN ) FO_IN
    CLOSE( IU_IN )

    DO I = 1, N_PTS
      FO_NR  = REAL( FO_IN( 1, I ) )
      FO_NI  = REAL( FO_IN( 2, I ) )
      FO_WL  = REAL( FO_IN( 3, I ) )
      FO_DGN = REAL( FO_IN( 4, I ) )
      FO_SG  = REAL( FO_IN( 5, I ) )
      CALL FAST_OPTICS( FO_NR, FO_NI, FO_WL, FO_DGN, FO_SG, FO_BEXT, FO_BSCAT, FO_G )
      FO_OUT( 1, I ) = DBLE( FO_BEXT )
      FO_OUT( 2, I ) = DBLE( FO_BSCAT )
      FO_OUT( 3, I ) = DBLE( FO_G )
    END DO

    OPEN( NEWUNIT=IU_OUT, FILE=TRIM( OUT_PATH ), ACCESS='STREAM', FORM='UNFORMATTED', &
          STATUS='REPLACE', ACTION='WRITE' )
    WRITE( IU_OUT ) N_PTS
    WRITE( IU_OUT ) FO_OUT
    CLOSE( IU_OUT )
    STOP 0
  END IF

  IF ( TRIM( MODE ) .NE. 'get_aero_data' ) THEN
    WRITE( 0, * ) 'ERROR: unknown mode ' // TRIM( MODE )
    STOP 2
  END IF

  OPEN( NEWUNIT=IU_IN, FILE=TRIM( IN_PATH ), ACCESS='STREAM', FORM='UNFORMATTED', &
        STATUS='OLD', ACTION='READ' )
  READ( IU_IN ) N_COLS, N_LAYS_IN, N_SPC_IN
  IF ( N_SPC_IN .NE. N_AE_SPC ) THEN
    WRITE( 0, * ) 'ERROR: N_SPC_IN mismatch: got ', N_SPC_IN, ' expected ', N_AE_SPC
    STOP 2
  END IF
  ALLOCATE( DZ_IN( N_LAYS_IN, N_COLS ) )
  ALLOCATE( DENS_IN( N_LAYS_IN, N_COLS ) )
  ALLOCATE( CGRID_IN( N_SPC_IN, N_LAYS_IN, N_COLS ) )
  READ( IU_IN ) DZ_IN
  READ( IU_IN ) DENS_IN
  READ( IU_IN ) CGRID_IN
  CLOSE( IU_IN )

  NLAYS = N_LAYS_IN
  CALL MAP_AERO()
  CALL INIT_AERO_DATA()

  ALLOCATE( CGRID_BUF( 1, 1, NLAYS, NSPCSD ) )
  ALLOCATE( DENS_3D( 1, 1, NLAYS ) )
  CGRID_PTR => CGRID_BUF

  ALLOCATE( OUT_BEXT( NWL_REF, NLAYS, N_COLS ) )
  ALLOCATE( OUT_BSCAT( NWL_REF, NLAYS, N_COLS ) )
  ALLOCATE( OUT_GBAR( NWL_REF, NLAYS, N_COLS ) )
  ALLOCATE( OUT_TAU( NWL_REF, NLAYS, N_COLS ) )
  ALLOCATE( OUT_SSA( NWL_REF, NLAYS, N_COLS ) )
  ALLOCATE( OUT_G( NWL_REF, NLAYS, N_COLS ) )
  ALLOCATE( OUT_DTSCAT_A( NWL_REF, NLAYS, N_COLS ) )
  ALLOCATE( OUT_DTABS_A( NWL_REF, NLAYS, N_COLS ) )
  ALLOCATE( OUT_EXT550( NLAYS, N_COLS ) )
  ALLOCATE( OUT_AOD550( N_COLS ) )
  ALLOCATE( OUT_VOL( N_MODE, NLAYS, N_COLS ) )
  ALLOCATE( OUT_DGN( N_MODE, NLAYS, N_COLS ) )
  ALLOCATE( OUT_LSG( N_MODE, NLAYS, N_COLS ) )
  ALLOCATE( OUT_NR( NWL_REF, N_MODE, NLAYS, N_COLS ) )
  ALLOCATE( OUT_NI( NWL_REF, N_MODE, NLAYS, N_COLS ) )

  DO I = 1, N_COLS
    CGRID_BUF = 0.0
    DO L = 1, NLAYS
      DENS_3D( 1, 1, L ) = REAL( DENS_IN( L, I ) )
      DO SPC = 1, N_AE_SPC
        CGRID_BUF( 1, 1, L, AE_STRT - 1 + SPC ) = REAL( CGRID_IN( SPC, L, I ) )
      END DO
    END DO

    CALL GET_AERO_DATA( 1, 1, NLAYS, DENS_3D, CGRID_PTR )

    OUT_AOD550( I ) = 0.0D0
    DO L = 1, NLAYS
      DZ_V = DZ_IN( L, I )
      OUT_EXT550( L, I ) = DBLE( AERO_EXTI_550( L ) )
      OUT_AOD550( I ) = OUT_AOD550( I ) + DBLE( AERO_EXTI_550( L ) ) * DZ_V
      DO M = 1, N_MODE
        OUT_VOL( M, L, I ) = DBLE( BLK_AE_VOL( M, L ) )
        OUT_DGN( M, L, I ) = DBLE( AE_DGN_SHELL( M, L ) )
        OUT_LSG( M, L, I ) = DBLE( BLK_AE_LSG( M, L ) )
        DO V = 1, NWL_REF
          OUT_NR( V, M, L, I ) = DBLE( AE_NR_SHELL( M, L, V ) )
          OUT_NI( V, M, L, I ) = DBLE( AE_NI_SHELL( M, L, V ) )
        END DO
      END DO
      DO V = 1, NWL_REF
        BEXT_V  = DBLE( AERO_EXTI_COEF( L, V ) )
        BSCAT_V = DBLE( AERO_SCAT_COEF( L, V ) )
        OUT_BEXT( V, L, I )     = BEXT_V
        OUT_BSCAT( V, L, I )    = BSCAT_V
        OUT_GBAR( V, L, I )     = DBLE( AERO_ASYM_FAC( L, V ) )
        OUT_TAU( V, L, I )      = BEXT_V * DZ_V
        OUT_SSA( V, L, I )      = BSCAT_V / BEXT_V
        OUT_G( V, L, I )        = DBLE( AERO_ASYM_FAC( L, V ) )
        OUT_DTSCAT_A( V, L, I ) = MAX( BSCAT_V * DZ_V, SMALL )
        OUT_DTABS_A( V, L, I )  = MAX( ( BEXT_V - BSCAT_V ) * DZ_V, SMALL )
      END DO
    END DO
  END DO

  OPEN( NEWUNIT=IU_OUT, FILE=TRIM( OUT_PATH ), ACCESS='STREAM', FORM='UNFORMATTED', &
        STATUS='REPLACE', ACTION='WRITE' )
  WRITE( IU_OUT ) N_COLS, NLAYS, NWL_REF
  WRITE( IU_OUT ) OUT_BEXT
  WRITE( IU_OUT ) OUT_BSCAT
  WRITE( IU_OUT ) OUT_GBAR
  WRITE( IU_OUT ) OUT_TAU
  WRITE( IU_OUT ) OUT_SSA
  WRITE( IU_OUT ) OUT_G
  WRITE( IU_OUT ) OUT_DTSCAT_A
  WRITE( IU_OUT ) OUT_DTABS_A
  WRITE( IU_OUT ) OUT_EXT550
  WRITE( IU_OUT ) OUT_AOD550
  WRITE( IU_OUT ) OUT_VOL
  WRITE( IU_OUT ) OUT_DGN
  WRITE( IU_OUT ) OUT_LSG
  WRITE( IU_OUT ) OUT_NR
  WRITE( IU_OUT ) OUT_NI
  CLOSE( IU_OUT )
END PROGRAM PHOT_AERO_DRIVER
