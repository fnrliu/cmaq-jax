! Minimal stub modules to compile untouched CMAQ v6.0 preplm.f, plmris.F,
! fire_plmris.F, plsprd.f, delta_zs.f, and const_mod.f90 into a standalone
! reference driver (both native REAL(4) and -freal-4-real-8 REAL(8)).

MODULE RUNTIME_VARS
  IMPLICIT NONE
  INTEGER :: LOGDEV = 99
END MODULE RUNTIME_VARS

MODULE UTILIO_DEFN
  IMPLICIT NONE
CONTAINS

  ! Exact IOAPI POLY(X, XPTS, YPTS, NDEG): degree-NDEG Newton divided-difference
  ! polynomial interpolation through (XPTS(1:NDEG+1), YPTS(1:NDEG+1)).
  REAL FUNCTION POLY( X, XPTS, YPTS, NDEG )
    REAL,    INTENT( IN ) :: X
    REAL,    INTENT( IN ) :: XPTS( : )
    REAL,    INTENT( IN ) :: YPTS( : )
    INTEGER, INTENT( IN ) :: NDEG

    REAL    :: P( 0:15 )
    INTEGER :: I, K

    IF ( NDEG .LT. 0 .OR. NDEG .GT. 15 ) THEN
      WRITE( 0, * ) 'POLY: unsupported NDEG=', NDEG
      STOP 3
    END IF

    DO I = 0, NDEG
      P( I ) = YPTS( I + 1 )
    END DO

    DO K = 1, NDEG
      DO I = NDEG, K, -1
        P( I ) = ( P( I ) - P( I - 1 ) ) / ( XPTS( I + 1 ) - XPTS( I + 1 - K ) )
      END DO
    END DO

    POLY = P( NDEG )
    DO I = NDEG - 1, 0, -1
      POLY = POLY * ( X - XPTS( I + 1 ) ) + P( I )
    END DO
  END FUNCTION POLY

  SUBROUTINE M3MSG2( MESG )
    CHARACTER( * ), INTENT( IN ) :: MESG
  END SUBROUTINE M3MSG2

  SUBROUTINE M3MESG( MESG )
    CHARACTER( * ), INTENT( IN ) :: MESG
  END SUBROUTINE M3MESG

  SUBROUTINE M3WARN( PNAME, JDATE, JTIME, MESG )
    CHARACTER( * ), INTENT( IN ) :: PNAME, MESG
    INTEGER,        INTENT( IN ) :: JDATE, JTIME
  END SUBROUTINE M3WARN

  SUBROUTINE M3EXIT( PNAME, JDATE, JTIME, MESG, XSTAT )
    CHARACTER( * ), INTENT( IN ) :: PNAME, MESG
    INTEGER,        INTENT( IN ) :: JDATE, JTIME, XSTAT
    WRITE( 0, * ) 'M3EXIT:', TRIM( PNAME ), JDATE, JTIME, TRIM( MESG )
    STOP 2
  END SUBROUTINE M3EXIT

END MODULE UTILIO_DEFN
