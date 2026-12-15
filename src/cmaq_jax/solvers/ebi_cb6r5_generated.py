"""AUTO-GENERATED CMAQ v6.0 EBI kernels for ``cb6r5_ae7_aq``.

DO NOT EDIT BY HAND. Regenerate with:
    python tools/gen_ebi_cb6r5.py

CMAQ v6.0 reference SHA: 13c473c8e834ca6ee5fcff468e16b015362e83be
Reference sources:
  - CCTM/src/MECHS/cb6r5_ae7_aq/RXNS_DATA_MODULE.F90
  - CCTM/src/gas/ebi_cb6r5_ae7_aq/hrdata_mod.F
  - CCTM/src/gas/ebi_cb6r5_ae7_aq/hrinit.F
  - CCTM/src/gas/ebi_cb6r5_ae7_aq/hrrates.F
  - CCTM/src/gas/ebi_cb6r5_ae7_aq/hrprodloss.F
"""

from __future__ import annotations

import jax

CMAQ_REF_SHA: str = "13c473c8e834ca6ee5fcff468e16b015362e83be"
N_SPEC: int = 155
N_RXNS: int = 361
N_EBISP: int = 142

# Species names in CMAQ hrdata_mod.F 1-based EBI order (index k -> EBI_SPECIES_NAMES[k-1]).
EBI_SPECIES_NAMES: tuple[str, ...] = (
    "NO2", "NO", "O", "O3", "NO3", "O1D",
    "OH", "HO2", "H2O2", "N2O5", "HNO3", "HONO",
    "PNA", "SO2", "SULF", "SULRXN", "C2O3", "MEO2",
    "RO2", "PAN", "PACD", "AACD", "CXO3", "ALD2",
    "XO2H", "PANX", "FORM", "MEPX", "MEOH", "ROOH",
    "XO2", "XO2N", "NTR1", "NTR2", "FACD", "CO",
    "HCO3", "ALDX", "GLYD", "GLY", "MGLY", "ETHA",
    "ETOH", "KET", "PAR", "ACET", "PRPA", "XPRP",
    "XPAR", "ROR", "ETHY", "ETH", "OLE", "IOLE",
    "ISOP", "ISO2", "ISOPRXN", "ISPD", "INTR", "ISPX",
    "HPLD", "OPO3", "EPOX", "EPX2", "TERP", "TRPRXN",
    "TERPNRO2", "APIN", "BENZENE", "CRES", "BZO2", "OPEN",
    "BENZRO2", "TOL", "TO2", "TOLRO2", "XOPN", "XYLMN",
    "XLO2", "XYLRO2", "NAPH", "PAHRO2", "CRO", "CAT1",
    "CRON", "OPAN", "ECH4", "CL2", "CL", "HOCL",
    "CLO", "FMCL", "HCL", "CLNO2", "CLNO3", "SVAVB2",
    "SVAVB3", "SVAVB4", "SVAVB1", "SESQ", "SESQRXN", "SOAALK",
    "H2NO3PIJ", "H2NO3PK", "ACLI", "ACLJ", "ACLK", "IEPOXP",
    "ASO4J", "AISO3J", "AGLYJ", "MTNO3", "AMTNO3J", "AMTHYDJ",
    "AAVB2J", "AOLGAJ", "AAVB3J", "AAVB4J", "AISO1J", "AOLGBJ",
    "AISO2J", "ASQTJ", "APOCI", "APNCOMI", "APOCJ", "APNCOMJ",
    "PCVOC", "PCSOARXN", "VLVPO1", "VSVPO1", "VSVPO2", "VSVPO3",
    "VIVPO1", "VLVOO1", "VLVOO2", "VSVOO2", "VSVOO3", "VSVOO1",
    "FORM_PRIMARY", "ALD2_PRIMARY", "BUTADIENE13", "ACROLEIN", "ACRO_PRIMARY", "TOLU",
    "HG", "HGIIAER", "HGIIGAS", "DMS", "MSA", "ANO3I",
    "ANO3J", "SO4HRXN", "AFEJ", "AMNJ", "AHMSJ",
)

# Explicit name map from EBI species parameters (hrdata_mod.F) to cmaq-jax 0-based indices.
EBI_NAME_TO_JAX_INDEX: dict[str, int] = {
    "NO2": 0,  # hrdata_mod.F: NO2 = 1
    "NO": 1,  # hrdata_mod.F: NO = 2
    "O": 2,  # hrdata_mod.F: O = 3
    "O3": 3,  # hrdata_mod.F: O3 = 4
    "NO3": 4,  # hrdata_mod.F: NO3 = 5
    "O1D": 5,  # hrdata_mod.F: O1D = 6
    "OH": 6,  # hrdata_mod.F: OH = 7
    "HO2": 7,  # hrdata_mod.F: HO2 = 8
    "H2O2": 8,  # hrdata_mod.F: H2O2 = 9
    "N2O5": 9,  # hrdata_mod.F: N2O5 = 10
    "HNO3": 10,  # hrdata_mod.F: HNO3 = 11
    "HONO": 11,  # hrdata_mod.F: HONO = 12
    "PNA": 12,  # hrdata_mod.F: PNA = 13
    "SO2": 13,  # hrdata_mod.F: SO2 = 14
    "SULF": 14,  # hrdata_mod.F: SULF = 15
    "SULRXN": 15,  # hrdata_mod.F: SULRXN = 16
    "C2O3": 16,  # hrdata_mod.F: C2O3 = 17
    "MEO2": 17,  # hrdata_mod.F: MEO2 = 18
    "RO2": 18,  # hrdata_mod.F: RO2 = 19
    "PAN": 19,  # hrdata_mod.F: PAN = 20
    "PACD": 20,  # hrdata_mod.F: PACD = 21
    "AACD": 21,  # hrdata_mod.F: AACD = 22
    "CXO3": 22,  # hrdata_mod.F: CXO3 = 23
    "ALD2": 23,  # hrdata_mod.F: ALD2 = 24
    "XO2H": 24,  # hrdata_mod.F: XO2H = 25
    "PANX": 25,  # hrdata_mod.F: PANX = 26
    "FORM": 26,  # hrdata_mod.F: FORM = 27
    "MEPX": 27,  # hrdata_mod.F: MEPX = 28
    "MEOH": 28,  # hrdata_mod.F: MEOH = 29
    "ROOH": 29,  # hrdata_mod.F: ROOH = 30
    "XO2": 30,  # hrdata_mod.F: XO2 = 31
    "XO2N": 31,  # hrdata_mod.F: XO2N = 32
    "NTR1": 32,  # hrdata_mod.F: NTR1 = 33
    "NTR2": 33,  # hrdata_mod.F: NTR2 = 34
    "FACD": 34,  # hrdata_mod.F: FACD = 35
    "CO": 35,  # hrdata_mod.F: CO = 36
    "HCO3": 36,  # hrdata_mod.F: HCO3 = 37
    "ALDX": 37,  # hrdata_mod.F: ALDX = 38
    "GLYD": 38,  # hrdata_mod.F: GLYD = 39
    "GLY": 39,  # hrdata_mod.F: GLY = 40
    "MGLY": 40,  # hrdata_mod.F: MGLY = 41
    "ETHA": 41,  # hrdata_mod.F: ETHA = 42
    "ETOH": 42,  # hrdata_mod.F: ETOH = 43
    "KET": 43,  # hrdata_mod.F: KET = 44
    "PAR": 44,  # hrdata_mod.F: PAR = 45
    "ACET": 45,  # hrdata_mod.F: ACET = 46
    "PRPA": 46,  # hrdata_mod.F: PRPA = 47
    "XPRP": 47,  # hrdata_mod.F: XPRP = 48
    "XPAR": 48,  # hrdata_mod.F: XPAR = 49
    "ROR": 49,  # hrdata_mod.F: ROR = 50
    "ETHY": 50,  # hrdata_mod.F: ETHY = 51
    "ETH": 51,  # hrdata_mod.F: ETH = 52
    "OLE": 52,  # hrdata_mod.F: OLE = 53
    "IOLE": 53,  # hrdata_mod.F: IOLE = 54
    "ISOP": 54,  # hrdata_mod.F: ISOP = 55
    "ISO2": 55,  # hrdata_mod.F: ISO2 = 56
    "ISOPRXN": 56,  # hrdata_mod.F: ISOPRXN = 57
    "ISPD": 57,  # hrdata_mod.F: ISPD = 58
    "INTR": 58,  # hrdata_mod.F: INTR = 59
    "ISPX": 59,  # hrdata_mod.F: ISPX = 60
    "HPLD": 60,  # hrdata_mod.F: HPLD = 61
    "OPO3": 61,  # hrdata_mod.F: OPO3 = 62
    "EPOX": 62,  # hrdata_mod.F: EPOX = 63
    "EPX2": 63,  # hrdata_mod.F: EPX2 = 64
    "TERP": 64,  # hrdata_mod.F: TERP = 65
    "TRPRXN": 65,  # hrdata_mod.F: TRPRXN = 66
    "TERPNRO2": 66,  # hrdata_mod.F: TERPNRO2 = 67
    "APIN": 67,  # hrdata_mod.F: APIN = 68
    "BENZENE": 68,  # hrdata_mod.F: BENZENE = 69
    "CRES": 69,  # hrdata_mod.F: CRES = 70
    "BZO2": 70,  # hrdata_mod.F: BZO2 = 71
    "OPEN": 71,  # hrdata_mod.F: OPEN = 72
    "BENZRO2": 72,  # hrdata_mod.F: BENZRO2 = 73
    "TOL": 73,  # hrdata_mod.F: TOL = 74
    "TO2": 74,  # hrdata_mod.F: TO2 = 75
    "TOLRO2": 75,  # hrdata_mod.F: TOLRO2 = 76
    "XOPN": 76,  # hrdata_mod.F: XOPN = 77
    "XYLMN": 77,  # hrdata_mod.F: XYLMN = 78
    "XLO2": 78,  # hrdata_mod.F: XLO2 = 79
    "XYLRO2": 79,  # hrdata_mod.F: XYLRO2 = 80
    "NAPH": 80,  # hrdata_mod.F: NAPH = 81
    "PAHRO2": 81,  # hrdata_mod.F: PAHRO2 = 82
    "CRO": 82,  # hrdata_mod.F: CRO = 83
    "CAT1": 83,  # hrdata_mod.F: CAT1 = 84
    "CRON": 84,  # hrdata_mod.F: CRON = 85
    "OPAN": 85,  # hrdata_mod.F: OPAN = 86
    "ECH4": 86,  # hrdata_mod.F: ECH4 = 87
    "CL2": 87,  # hrdata_mod.F: CL2 = 88
    "CL": 88,  # hrdata_mod.F: CL = 89
    "HOCL": 89,  # hrdata_mod.F: HOCL = 90
    "CLO": 90,  # hrdata_mod.F: CLO = 91
    "FMCL": 91,  # hrdata_mod.F: FMCL = 92
    "HCL": 92,  # hrdata_mod.F: HCL = 93
    "CLNO2": 93,  # hrdata_mod.F: CLNO2 = 94
    "CLNO3": 94,  # hrdata_mod.F: CLNO3 = 95
    "SVAVB2": 95,  # hrdata_mod.F: SVAVB2 = 96
    "SVAVB3": 96,  # hrdata_mod.F: SVAVB3 = 97
    "SVAVB4": 97,  # hrdata_mod.F: SVAVB4 = 98
    "SVAVB1": 98,  # hrdata_mod.F: SVAVB1 = 99
    "SESQ": 99,  # hrdata_mod.F: SESQ = 100
    "SESQRXN": 100,  # hrdata_mod.F: SESQRXN = 101
    "SOAALK": 101,  # hrdata_mod.F: SOAALK = 102
    "H2NO3PIJ": 102,  # hrdata_mod.F: H2NO3PIJ = 103
    "H2NO3PK": 103,  # hrdata_mod.F: H2NO3PK = 104
    "ACLI": 104,  # hrdata_mod.F: ACLI = 105
    "ACLJ": 105,  # hrdata_mod.F: ACLJ = 106
    "ACLK": 106,  # hrdata_mod.F: ACLK = 107
    "IEPOXP": 107,  # hrdata_mod.F: IEPOXP = 108
    "ASO4J": 108,  # hrdata_mod.F: ASO4J = 109
    "AISO3J": 109,  # hrdata_mod.F: AISO3J = 110
    "AGLYJ": 110,  # hrdata_mod.F: AGLYJ = 111
    "MTNO3": 111,  # hrdata_mod.F: MTNO3 = 112
    "AMTNO3J": 112,  # hrdata_mod.F: AMTNO3J = 113
    "AMTHYDJ": 113,  # hrdata_mod.F: AMTHYDJ = 114
    "AAVB2J": 114,  # hrdata_mod.F: AAVB2J = 115
    "AOLGAJ": 115,  # hrdata_mod.F: AOLGAJ = 116
    "AAVB3J": 116,  # hrdata_mod.F: AAVB3J = 117
    "AAVB4J": 117,  # hrdata_mod.F: AAVB4J = 118
    "AISO1J": 118,  # hrdata_mod.F: AISO1J = 119
    "AOLGBJ": 119,  # hrdata_mod.F: AOLGBJ = 120
    "AISO2J": 120,  # hrdata_mod.F: AISO2J = 121
    "ASQTJ": 121,  # hrdata_mod.F: ASQTJ = 122
    "APOCI": 122,  # hrdata_mod.F: APOCI = 123
    "APNCOMI": 123,  # hrdata_mod.F: APNCOMI = 124
    "APOCJ": 124,  # hrdata_mod.F: APOCJ = 125
    "APNCOMJ": 125,  # hrdata_mod.F: APNCOMJ = 126
    "PCVOC": 126,  # hrdata_mod.F: PCVOC = 127
    "PCSOARXN": 127,  # hrdata_mod.F: PCSOARXN = 128
    "VLVPO1": 128,  # hrdata_mod.F: VLVPO1 = 129
    "VSVPO1": 129,  # hrdata_mod.F: VSVPO1 = 130
    "VSVPO2": 130,  # hrdata_mod.F: VSVPO2 = 131
    "VSVPO3": 131,  # hrdata_mod.F: VSVPO3 = 132
    "VIVPO1": 132,  # hrdata_mod.F: VIVPO1 = 133
    "VLVOO1": 133,  # hrdata_mod.F: VLVOO1 = 134
    "VLVOO2": 134,  # hrdata_mod.F: VLVOO2 = 135
    "VSVOO2": 135,  # hrdata_mod.F: VSVOO2 = 136
    "VSVOO3": 136,  # hrdata_mod.F: VSVOO3 = 137
    "VSVOO1": 137,  # hrdata_mod.F: VSVOO1 = 138
    "FORM_PRIMARY": 138,  # hrdata_mod.F: FORM_PRIMARY = 139
    "ALD2_PRIMARY": 139,  # hrdata_mod.F: ALD2_PRIMARY = 140
    "BUTADIENE13": 140,  # hrdata_mod.F: BUTADIENE13 = 141
    "ACROLEIN": 141,  # hrdata_mod.F: ACROLEIN = 142
    "ACRO_PRIMARY": 142,  # hrdata_mod.F: ACRO_PRIMARY = 143
    "TOLU": 143,  # hrdata_mod.F: TOLU = 144
    "HG": 144,  # hrdata_mod.F: HG = 145
    "HGIIAER": 145,  # hrdata_mod.F: HGIIAER = 146
    "HGIIGAS": 146,  # hrdata_mod.F: HGIIGAS = 147
    "DMS": 147,  # hrdata_mod.F: DMS = 148
    "MSA": 148,  # hrdata_mod.F: MSA = 149
    "ANO3I": 149,  # hrdata_mod.F: ANO3I = 150
    "ANO3J": 150,  # hrdata_mod.F: ANO3J = 151
    "SO4HRXN": 151,  # hrdata_mod.F: SO4HRXN = 152
    "AFEJ": 152,  # hrdata_mod.F: AFEJ = 153
    "AMNJ": 153,  # hrdata_mod.F: AMNJ = 154
    "AHMSJ": 154,  # hrdata_mod.F: AHMSJ = 155
}

# 0-based cmaq-jax indices of the 142 EBI species (hrinit.F EBISP(1:142)).
EBISP_INDICES: tuple[int, ...] = (
    8, 10, 13, 14, 15, 17, 18, 20,
    21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36,
    37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 59, 60,
    61, 62, 63, 64, 65, 66, 67, 68,
    69, 70, 71, 72, 73, 74, 75, 76,
    77, 78, 79, 80, 81, 82, 83, 84,
    85, 86, 87, 88, 89, 90, 91, 92,
    93, 94, 95, 96, 97, 98, 99, 100,
    101, 102, 103, 104, 105, 106, 107, 108,
    109, 110, 111, 112, 113, 114, 115, 116,
    117, 118, 119, 120, 121, 122, 123, 124,
    125, 126, 127, 128, 129, 130, 131, 132,
    133, 134, 135, 136, 137, 138, 139, 140,
    141, 142, 143, 144, 145, 146, 147, 148,
    149, 150, 151, 152, 153, 154,
)

# Per-species relative tolerances ordered by cmaq-jax 0-based species index (hrinit.F L296-450).
RTOL_BY_JAX_INDEX: tuple[float, ...] = (
    5.0e-04, 5.0e-04, 1.0e+00, 5.0e-04, 5.0e-04, 1.0e+00,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 1.0e+00, 1.0e+00, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    1.0e+00, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 1.0e+00, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 1.0e+00,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 1.0e+00, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 1.0e+00, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04, 5.0e-04,
    5.0e-04, 1.0e+00, 5.0e-04, 5.0e-04, 5.0e-04,
)


def hrrates(yc: tuple[jax.Array, ...], rki: jax.Array) -> dict[int, jax.Array]:
    """Compute active reaction rates ``RXRAT(k)`` (1-based Fortran keys; ``hrrates.F``)."""
    rxrat: dict[int, jax.Array] = {}
    rxrat[6] = rki[5] * yc[2] * yc[0]  # hrrates.F L62: RKI(6) * O * NO2
    rxrat[8] = rki[7] * yc[3]  # hrrates.F L64: RKI(8) * O3
    rxrat[9] = rki[8] * yc[3]  # hrrates.F L65: RKI(9) * O3
    rxrat[16] = rki[15] * yc[6] * yc[6]  # hrrates.F L72: RKI(16) * OH * OH
    rxrat[17] = rki[16] * yc[6] * yc[6]  # hrrates.F L73: RKI(17) * OH * OH
    rxrat[19] = rki[18] * yc[7] * yc[7]  # hrrates.F L75: RKI(19) * HO2 * HO2
    rxrat[20] = rki[19] * yc[7] * yc[7]  # hrrates.F L76: RKI(20) * HO2 * HO2
    rxrat[21] = rki[20] * yc[8]  # hrrates.F L77: RKI(21) * H2O2
    rxrat[22] = rki[21] * yc[8] * yc[6]  # hrrates.F L78: RKI(22) * H2O2 * OH
    rxrat[23] = rki[22] * yc[8] * yc[2]  # hrrates.F L79: RKI(23) * H2O2 * O
    rxrat[26] = rki[25] * yc[0] * yc[3]  # hrrates.F L82: RKI(26) * NO2 * O3
    rxrat[27] = rki[26] * yc[4]  # hrrates.F L83: RKI(27) * NO3
    rxrat[28] = rki[27] * yc[4]  # hrrates.F L84: RKI(28) * NO3
    rxrat[29] = rki[28] * yc[4] * yc[1]  # hrrates.F L85: RKI(29) * NO3 * NO
    rxrat[30] = rki[29] * yc[4] * yc[0]  # hrrates.F L86: RKI(30) * NO3 * NO2
    rxrat[31] = rki[30] * yc[4] * yc[2]  # hrrates.F L87: RKI(31) * NO3 * O
    rxrat[32] = rki[31] * yc[4] * yc[6]  # hrrates.F L88: RKI(32) * NO3 * OH
    rxrat[33] = rki[32] * yc[4] * yc[7]  # hrrates.F L89: RKI(33) * NO3 * HO2
    rxrat[34] = rki[33] * yc[4] * yc[3]  # hrrates.F L90: RKI(34) * NO3 * O3
    rxrat[35] = rki[34] * yc[4] * yc[4]  # hrrates.F L91: RKI(35) * NO3 * NO3
    rxrat[37] = rki[36] * yc[9]  # hrrates.F L93: RKI(37) * N2O5
    rxrat[38] = rki[37] * yc[9]  # hrrates.F L94: RKI(38) * N2O5
    rxrat[39] = rki[38] * yc[9]  # hrrates.F L95: RKI(39) * N2O5
    rxrat[41] = rki[40] * yc[1] * yc[0]  # hrrates.F L97: RKI(41) * NO * NO2
    rxrat[42] = rki[41] * yc[11] * yc[11]  # hrrates.F L98: RKI(42) * HONO * HONO
    rxrat[43] = rki[42] * yc[11]  # hrrates.F L99: RKI(43) * HONO
    rxrat[44] = rki[43] * yc[11] * yc[6]  # hrrates.F L100: RKI(44) * HONO * OH
    rxrat[45] = rki[44] * yc[0] * yc[6]  # hrrates.F L101: RKI(45) * NO2 * OH
    rxrat[46] = rki[45] * yc[10] * yc[6]  # hrrates.F L102: RKI(46) * HNO3 * OH
    rxrat[47] = rki[46] * yc[10]  # hrrates.F L103: RKI(47) * HNO3
    rxrat[49] = rki[48] * yc[12]  # hrrates.F L105: RKI(49) * PNA
    rxrat[50] = rki[49] * yc[12]  # hrrates.F L106: RKI(50) * PNA
    rxrat[51] = rki[50] * yc[12] * yc[6]  # hrrates.F L107: RKI(51) * PNA * OH
    rxrat[52] = rki[51] * yc[13] * yc[6]  # hrrates.F L108: RKI(52) * SO2 * OH
    rxrat[53] = rki[52] * yc[16] * yc[1]  # hrrates.F L109: RKI(53) * C2O3 * NO
    rxrat[55] = rki[54] * yc[19]  # hrrates.F L111: RKI(55) * PAN
    rxrat[56] = rki[55] * yc[19]  # hrrates.F L112: RKI(56) * PAN
    rxrat[57] = rki[56] * yc[16] * yc[7]  # hrrates.F L113: RKI(57) * C2O3 * HO2
    rxrat[58] = rki[57] * yc[16] * yc[18]  # hrrates.F L114: RKI(58) * C2O3 * RO2
    rxrat[59] = rki[58] * yc[16] * yc[16]  # hrrates.F L115: RKI(59) * C2O3 * C2O3
    rxrat[60] = rki[59] * yc[16] * yc[22]  # hrrates.F L116: RKI(60) * C2O3 * CXO3
    rxrat[61] = rki[60] * yc[22] * yc[1]  # hrrates.F L117: RKI(61) * CXO3 * NO
    rxrat[62] = rki[61] * yc[22] * yc[0]  # hrrates.F L118: RKI(62) * CXO3 * NO2
    rxrat[63] = rki[62] * yc[25]  # hrrates.F L119: RKI(63) * PANX
    rxrat[64] = rki[63] * yc[25]  # hrrates.F L120: RKI(64) * PANX
    rxrat[65] = rki[64] * yc[22] * yc[7]  # hrrates.F L121: RKI(65) * CXO3 * HO2
    rxrat[66] = rki[65] * yc[22] * yc[18]  # hrrates.F L122: RKI(66) * CXO3 * RO2
    rxrat[67] = rki[66] * yc[22] * yc[22]  # hrrates.F L123: RKI(67) * CXO3 * CXO3
    rxrat[68] = rki[67] * yc[18] * yc[1]  # hrrates.F L124: RKI(68) * RO2 * NO
    rxrat[69] = rki[68] * yc[18] * yc[7]  # hrrates.F L125: RKI(69) * RO2 * HO2
    rxrat[70] = rki[69] * yc[18] * yc[18]  # hrrates.F L126: RKI(70) * RO2 * RO2
    rxrat[71] = rki[70] * yc[17] * yc[1]  # hrrates.F L127: RKI(71) * MEO2 * NO
    rxrat[72] = rki[71] * yc[17] * yc[7]  # hrrates.F L128: RKI(72) * MEO2 * HO2
    rxrat[73] = rki[72] * yc[17] * yc[16]  # hrrates.F L129: RKI(73) * MEO2 * C2O3
    rxrat[74] = rki[73] * yc[17] * yc[18]  # hrrates.F L130: RKI(74) * MEO2 * RO2
    rxrat[75] = rki[74] * yc[24] * yc[1]  # hrrates.F L131: RKI(75) * XO2H * NO
    rxrat[76] = rki[75] * yc[24] * yc[7]  # hrrates.F L132: RKI(76) * XO2H * HO2
    rxrat[77] = rki[76] * yc[24] * yc[16]  # hrrates.F L133: RKI(77) * XO2H * C2O3
    rxrat[78] = rki[77] * yc[24] * yc[18]  # hrrates.F L134: RKI(78) * XO2H * RO2
    rxrat[79] = rki[78] * yc[30] * yc[1]  # hrrates.F L135: RKI(79) * XO2 * NO
    rxrat[80] = rki[79] * yc[30] * yc[7]  # hrrates.F L136: RKI(80) * XO2 * HO2
    rxrat[81] = rki[80] * yc[30] * yc[16]  # hrrates.F L137: RKI(81) * XO2 * C2O3
    rxrat[82] = rki[81] * yc[30] * yc[18]  # hrrates.F L138: RKI(82) * XO2 * RO2
    rxrat[83] = rki[82] * yc[31] * yc[1]  # hrrates.F L139: RKI(83) * XO2N * NO
    rxrat[84] = rki[83] * yc[31] * yc[7]  # hrrates.F L140: RKI(84) * XO2N * HO2
    rxrat[85] = rki[84] * yc[31] * yc[16]  # hrrates.F L141: RKI(85) * XO2N * C2O3
    rxrat[86] = rki[85] * yc[31] * yc[18]  # hrrates.F L142: RKI(86) * XO2N * RO2
    rxrat[87] = rki[86] * yc[27] * yc[6]  # hrrates.F L143: RKI(87) * MEPX * OH
    rxrat[88] = rki[87] * yc[27]  # hrrates.F L144: RKI(88) * MEPX
    rxrat[89] = rki[88] * yc[29] * yc[6]  # hrrates.F L145: RKI(89) * ROOH * OH
    rxrat[90] = rki[89] * yc[29]  # hrrates.F L146: RKI(90) * ROOH
    rxrat[91] = rki[90] * yc[32] * yc[6]  # hrrates.F L147: RKI(91) * NTR1 * OH
    rxrat[92] = rki[91] * yc[32]  # hrrates.F L148: RKI(92) * NTR1
    rxrat[93] = rki[92] * yc[34] * yc[6]  # hrrates.F L149: RKI(93) * FACD * OH
    rxrat[94] = rki[93] * yc[21] * yc[6]  # hrrates.F L150: RKI(94) * AACD * OH
    rxrat[95] = rki[94] * yc[20] * yc[6]  # hrrates.F L151: RKI(95) * PACD * OH
    rxrat[96] = rki[95] * yc[26] * yc[6]  # hrrates.F L152: RKI(96) * FORM * OH
    rxrat[97] = rki[96] * yc[26]  # hrrates.F L153: RKI(97) * FORM
    rxrat[98] = rki[97] * yc[26]  # hrrates.F L154: RKI(98) * FORM
    rxrat[99] = rki[98] * yc[26] * yc[2]  # hrrates.F L155: RKI(99) * FORM * O
    rxrat[100] = rki[99] * yc[26] * yc[4]  # hrrates.F L156: RKI(100) * FORM * NO3
    rxrat[101] = rki[100] * yc[26] * yc[7]  # hrrates.F L157: RKI(101) * FORM * HO2
    rxrat[102] = rki[101] * yc[36]  # hrrates.F L158: RKI(102) * HCO3
    rxrat[103] = rki[102] * yc[36] * yc[1]  # hrrates.F L159: RKI(103) * HCO3 * NO
    rxrat[104] = rki[103] * yc[36] * yc[7]  # hrrates.F L160: RKI(104) * HCO3 * HO2
    rxrat[105] = rki[104] * yc[23] * yc[2]  # hrrates.F L161: RKI(105) * ALD2 * O
    rxrat[106] = rki[105] * yc[23] * yc[6]  # hrrates.F L162: RKI(106) * ALD2 * OH
    rxrat[107] = rki[106] * yc[23] * yc[4]  # hrrates.F L163: RKI(107) * ALD2 * NO3
    rxrat[108] = rki[107] * yc[23]  # hrrates.F L164: RKI(108) * ALD2
    rxrat[109] = rki[108] * yc[37] * yc[2]  # hrrates.F L165: RKI(109) * ALDX * O
    rxrat[110] = rki[109] * yc[37] * yc[6]  # hrrates.F L166: RKI(110) * ALDX * OH
    rxrat[111] = rki[110] * yc[37] * yc[4]  # hrrates.F L167: RKI(111) * ALDX * NO3
    rxrat[112] = rki[111] * yc[37]  # hrrates.F L168: RKI(112) * ALDX
    rxrat[113] = rki[112] * yc[38] * yc[6]  # hrrates.F L169: RKI(113) * GLYD * OH
    rxrat[114] = rki[113] * yc[38]  # hrrates.F L170: RKI(114) * GLYD
    rxrat[115] = rki[114] * yc[38] * yc[4]  # hrrates.F L171: RKI(115) * GLYD * NO3
    rxrat[116] = rki[115] * yc[39] * yc[6]  # hrrates.F L172: RKI(116) * GLY * OH
    rxrat[117] = rki[116] * yc[39]  # hrrates.F L173: RKI(117) * GLY
    rxrat[118] = rki[117] * yc[39] * yc[4]  # hrrates.F L174: RKI(118) * GLY * NO3
    rxrat[119] = rki[118] * yc[40]  # hrrates.F L175: RKI(119) * MGLY
    rxrat[120] = rki[119] * yc[40] * yc[4]  # hrrates.F L176: RKI(120) * MGLY * NO3
    rxrat[121] = rki[120] * yc[40] * yc[6]  # hrrates.F L177: RKI(121) * MGLY * OH
    rxrat[123] = rki[122] * yc[35] * yc[6]  # hrrates.F L179: RKI(123) * CO * OH
    rxrat[124] = rki[123] * yc[6]  # hrrates.F L180: RKI(124) * OH
    rxrat[125] = rki[124] * yc[41] * yc[6]  # hrrates.F L181: RKI(125) * ETHA * OH
    rxrat[126] = rki[125] * yc[28] * yc[6]  # hrrates.F L182: RKI(126) * MEOH * OH
    rxrat[127] = rki[126] * yc[42] * yc[6]  # hrrates.F L183: RKI(127) * ETOH * OH
    rxrat[128] = rki[127] * yc[43]  # hrrates.F L184: RKI(128) * KET
    rxrat[129] = rki[128] * yc[45]  # hrrates.F L185: RKI(129) * ACET
    rxrat[130] = rki[129] * yc[45] * yc[6]  # hrrates.F L186: RKI(130) * ACET * OH
    rxrat[131] = rki[130] * yc[46] * yc[6]  # hrrates.F L187: RKI(131) * PRPA * OH
    rxrat[132] = rki[131] * yc[44] * yc[6]  # hrrates.F L188: RKI(132) * PAR * OH
    rxrat[133] = rki[132] * yc[49]  # hrrates.F L189: RKI(133) * ROR
    rxrat[134] = rki[133] * yc[49]  # hrrates.F L190: RKI(134) * ROR
    rxrat[135] = rki[134] * yc[49] * yc[0]  # hrrates.F L191: RKI(135) * ROR * NO2
    rxrat[136] = rki[135] * yc[50] * yc[6]  # hrrates.F L192: RKI(136) * ETHY * OH
    rxrat[137] = rki[136] * yc[51] * yc[2]  # hrrates.F L193: RKI(137) * ETH * O
    rxrat[138] = rki[137] * yc[51] * yc[6]  # hrrates.F L194: RKI(138) * ETH * OH
    rxrat[139] = rki[138] * yc[51] * yc[3]  # hrrates.F L195: RKI(139) * ETH * O3
    rxrat[140] = rki[139] * yc[51] * yc[4]  # hrrates.F L196: RKI(140) * ETH * NO3
    rxrat[141] = rki[140] * yc[52] * yc[2]  # hrrates.F L197: RKI(141) * OLE * O
    rxrat[142] = rki[141] * yc[52] * yc[6]  # hrrates.F L198: RKI(142) * OLE * OH
    rxrat[143] = rki[142] * yc[52] * yc[3]  # hrrates.F L199: RKI(143) * OLE * O3
    rxrat[144] = rki[143] * yc[52] * yc[4]  # hrrates.F L200: RKI(144) * OLE * NO3
    rxrat[145] = rki[144] * yc[53] * yc[2]  # hrrates.F L201: RKI(145) * IOLE * O
    rxrat[146] = rki[145] * yc[53] * yc[6]  # hrrates.F L202: RKI(146) * IOLE * OH
    rxrat[147] = rki[146] * yc[53] * yc[3]  # hrrates.F L203: RKI(147) * IOLE * O3
    rxrat[148] = rki[147] * yc[53] * yc[4]  # hrrates.F L204: RKI(148) * IOLE * NO3
    rxrat[149] = rki[148] * yc[54] * yc[6]  # hrrates.F L205: RKI(149) * ISOP * OH
    rxrat[150] = rki[149] * yc[54] * yc[2]  # hrrates.F L206: RKI(150) * ISOP * O
    rxrat[151] = rki[150] * yc[55] * yc[1]  # hrrates.F L207: RKI(151) * ISO2 * NO
    rxrat[152] = rki[151] * yc[55] * yc[7]  # hrrates.F L208: RKI(152) * ISO2 * HO2
    rxrat[153] = rki[152] * yc[55] * yc[16]  # hrrates.F L209: RKI(153) * ISO2 * C2O3
    rxrat[154] = rki[153] * yc[55] * yc[18]  # hrrates.F L210: RKI(154) * ISO2 * RO2
    rxrat[155] = rki[154] * yc[55]  # hrrates.F L211: RKI(155) * ISO2
    rxrat[156] = rki[155] * yc[54] * yc[3]  # hrrates.F L212: RKI(156) * ISOP * O3
    rxrat[157] = rki[156] * yc[54] * yc[4]  # hrrates.F L213: RKI(157) * ISOP * NO3
    rxrat[158] = rki[157] * yc[57] * yc[6]  # hrrates.F L214: RKI(158) * ISPD * OH
    rxrat[159] = rki[158] * yc[57] * yc[3]  # hrrates.F L215: RKI(159) * ISPD * O3
    rxrat[160] = rki[159] * yc[57] * yc[4]  # hrrates.F L216: RKI(160) * ISPD * NO3
    rxrat[161] = rki[160] * yc[57]  # hrrates.F L217: RKI(161) * ISPD
    rxrat[162] = rki[161] * yc[59] * yc[6]  # hrrates.F L218: RKI(162) * ISPX * OH
    rxrat[163] = rki[162] * yc[60]  # hrrates.F L219: RKI(163) * HPLD
    rxrat[164] = rki[163] * yc[60] * yc[4]  # hrrates.F L220: RKI(164) * HPLD * NO3
    rxrat[165] = rki[164] * yc[62] * yc[6]  # hrrates.F L221: RKI(165) * EPOX * OH
    rxrat[166] = rki[165] * yc[63] * yc[7]  # hrrates.F L222: RKI(166) * EPX2 * HO2
    rxrat[167] = rki[166] * yc[63] * yc[1]  # hrrates.F L223: RKI(167) * EPX2 * NO
    rxrat[168] = rki[167] * yc[63] * yc[16]  # hrrates.F L224: RKI(168) * EPX2 * C2O3
    rxrat[169] = rki[168] * yc[63] * yc[18]  # hrrates.F L225: RKI(169) * EPX2 * RO2
    rxrat[170] = rki[169] * yc[58] * yc[6]  # hrrates.F L226: RKI(170) * INTR * OH
    rxrat[171] = rki[170] * yc[64] * yc[2]  # hrrates.F L227: RKI(171) * TERP * O
    rxrat[172] = rki[171] * yc[64] * yc[6]  # hrrates.F L228: RKI(172) * TERP * OH
    rxrat[173] = rki[172] * yc[64] * yc[3]  # hrrates.F L229: RKI(173) * TERP * O3
    rxrat[174] = rki[173] * yc[64] * yc[4]  # hrrates.F L230: RKI(174) * TERP * NO3
    rxrat[175] = rki[174] * yc[67] * yc[2]  # hrrates.F L231: RKI(175) * APIN * O
    rxrat[176] = rki[175] * yc[67] * yc[6]  # hrrates.F L232: RKI(176) * APIN * OH
    rxrat[177] = rki[176] * yc[67] * yc[3]  # hrrates.F L233: RKI(177) * APIN * O3
    rxrat[178] = rki[177] * yc[67] * yc[4]  # hrrates.F L234: RKI(178) * APIN * NO3
    rxrat[179] = rki[178] * yc[68] * yc[6]  # hrrates.F L235: RKI(179) * BENZENE * OH
    rxrat[180] = rki[179] * yc[70] * yc[1]  # hrrates.F L236: RKI(180) * BZO2 * NO
    rxrat[181] = rki[180] * yc[70] * yc[16]  # hrrates.F L237: RKI(181) * BZO2 * C2O3
    rxrat[182] = rki[181] * yc[70] * yc[7]  # hrrates.F L238: RKI(182) * BZO2 * HO2
    rxrat[183] = rki[182] * yc[70] * yc[18]  # hrrates.F L239: RKI(183) * BZO2 * RO2
    rxrat[184] = rki[183] * yc[73] * yc[6]  # hrrates.F L240: RKI(184) * TOL * OH
    rxrat[185] = rki[184] * yc[74] * yc[1]  # hrrates.F L241: RKI(185) * TO2 * NO
    rxrat[186] = rki[185] * yc[74] * yc[16]  # hrrates.F L242: RKI(186) * TO2 * C2O3
    rxrat[187] = rki[186] * yc[74] * yc[7]  # hrrates.F L243: RKI(187) * TO2 * HO2
    rxrat[188] = rki[187] * yc[74] * yc[18]  # hrrates.F L244: RKI(188) * TO2 * RO2
    rxrat[189] = rki[188] * yc[77] * yc[6]  # hrrates.F L245: RKI(189) * XYLMN * OH
    rxrat[190] = rki[189] * yc[80] * yc[6]  # hrrates.F L246: RKI(190) * NAPH * OH
    rxrat[191] = rki[190] * yc[78] * yc[1]  # hrrates.F L247: RKI(191) * XLO2 * NO
    rxrat[192] = rki[191] * yc[78] * yc[7]  # hrrates.F L248: RKI(192) * XLO2 * HO2
    rxrat[193] = rki[192] * yc[78] * yc[16]  # hrrates.F L249: RKI(193) * XLO2 * C2O3
    rxrat[194] = rki[193] * yc[78] * yc[18]  # hrrates.F L250: RKI(194) * XLO2 * RO2
    rxrat[195] = rki[194] * yc[69] * yc[6]  # hrrates.F L251: RKI(195) * CRES * OH
    rxrat[196] = rki[195] * yc[69] * yc[4]  # hrrates.F L252: RKI(196) * CRES * NO3
    rxrat[197] = rki[196] * yc[82] * yc[0]  # hrrates.F L253: RKI(197) * CRO * NO2
    rxrat[198] = rki[197] * yc[82] * yc[7]  # hrrates.F L254: RKI(198) * CRO * HO2
    rxrat[199] = rki[198] * yc[84] * yc[6]  # hrrates.F L255: RKI(199) * CRON * OH
    rxrat[200] = rki[199] * yc[84] * yc[4]  # hrrates.F L256: RKI(200) * CRON * NO3
    rxrat[201] = rki[200] * yc[84]  # hrrates.F L257: RKI(201) * CRON
    rxrat[202] = rki[201] * yc[76]  # hrrates.F L258: RKI(202) * XOPN
    rxrat[203] = rki[202] * yc[76] * yc[6]  # hrrates.F L259: RKI(203) * XOPN * OH
    rxrat[204] = rki[203] * yc[76] * yc[3]  # hrrates.F L260: RKI(204) * XOPN * O3
    rxrat[205] = rki[204] * yc[76] * yc[4]  # hrrates.F L261: RKI(205) * XOPN * NO3
    rxrat[206] = rki[205] * yc[71]  # hrrates.F L262: RKI(206) * OPEN
    rxrat[207] = rki[206] * yc[71] * yc[6]  # hrrates.F L263: RKI(207) * OPEN * OH
    rxrat[208] = rki[207] * yc[71] * yc[3]  # hrrates.F L264: RKI(208) * OPEN * O3
    rxrat[209] = rki[208] * yc[71] * yc[4]  # hrrates.F L265: RKI(209) * OPEN * NO3
    rxrat[210] = rki[209] * yc[83] * yc[6]  # hrrates.F L266: RKI(210) * CAT1 * OH
    rxrat[211] = rki[210] * yc[83] * yc[4]  # hrrates.F L267: RKI(211) * CAT1 * NO3
    rxrat[212] = rki[211] * yc[61] * yc[1]  # hrrates.F L268: RKI(212) * OPO3 * NO
    rxrat[213] = rki[212] * yc[61] * yc[0]  # hrrates.F L269: RKI(213) * OPO3 * NO2
    rxrat[214] = rki[213] * yc[85]  # hrrates.F L270: RKI(214) * OPAN
    rxrat[215] = rki[214] * yc[61] * yc[7]  # hrrates.F L271: RKI(215) * OPO3 * HO2
    rxrat[216] = rki[215] * yc[61] * yc[16]  # hrrates.F L272: RKI(216) * OPO3 * C2O3
    rxrat[217] = rki[216] * yc[61] * yc[18]  # hrrates.F L273: RKI(217) * OPO3 * RO2
    rxrat[218] = rki[217] * yc[85] * yc[6]  # hrrates.F L274: RKI(218) * OPAN * OH
    rxrat[219] = rki[218] * yc[25] * yc[6]  # hrrates.F L275: RKI(219) * PANX * OH
    rxrat[220] = rki[219] * yc[86] * yc[6]  # hrrates.F L276: RKI(220) * ECH4 * OH
    rxrat[221] = rki[220] * yc[47]  # hrrates.F L277: RKI(221) * XPRP
    rxrat[222] = rki[221] * yc[47]  # hrrates.F L278: RKI(222) * XPRP
    rxrat[223] = rki[222] * yc[48]  # hrrates.F L279: RKI(223) * XPAR
    rxrat[224] = rki[223] * yc[48]  # hrrates.F L280: RKI(224) * XPAR
    rxrat[225] = rki[224] * yc[0] * yc[6]  # hrrates.F L281: RKI(225) * NO2 * OH
    rxrat[226] = rki[225] * yc[87]  # hrrates.F L282: RKI(226) * CL2
    rxrat[227] = rki[226] * yc[89]  # hrrates.F L283: RKI(227) * HOCL
    rxrat[228] = rki[227] * yc[88] * yc[3]  # hrrates.F L284: RKI(228) * CL * O3
    rxrat[229] = rki[228] * yc[90] * yc[90]  # hrrates.F L285: RKI(229) * CLO * CLO
    rxrat[230] = rki[229] * yc[90] * yc[1]  # hrrates.F L286: RKI(230) * CLO * NO
    rxrat[231] = rki[230] * yc[90] * yc[7]  # hrrates.F L287: RKI(231) * CLO * HO2
    rxrat[232] = rki[231] * yc[90] * yc[17]  # hrrates.F L288: RKI(232) * CLO * MEO2
    rxrat[233] = rki[232] * yc[6] * yc[91]  # hrrates.F L289: RKI(233) * OH * FMCL
    rxrat[234] = rki[233] * yc[91]  # hrrates.F L290: RKI(234) * FMCL
    rxrat[235] = rki[234] * yc[88]  # hrrates.F L291: RKI(235) * CL
    rxrat[236] = rki[235] * yc[88] * yc[44]  # hrrates.F L292: RKI(236) * CL * PAR
    rxrat[237] = rki[236] * yc[88] * yc[46]  # hrrates.F L293: RKI(237) * CL * PRPA
    rxrat[238] = rki[237] * yc[88] * yc[41]  # hrrates.F L294: RKI(238) * CL * ETHA
    rxrat[239] = rki[238] * yc[88] * yc[51]  # hrrates.F L295: RKI(239) * CL * ETH
    rxrat[240] = rki[239] * yc[88] * yc[52]  # hrrates.F L296: RKI(240) * CL * OLE
    rxrat[241] = rki[240] * yc[88] * yc[53]  # hrrates.F L297: RKI(241) * CL * IOLE
    rxrat[242] = rki[241] * yc[88] * yc[54]  # hrrates.F L298: RKI(242) * CL * ISOP
    rxrat[243] = rki[242] * yc[88] * yc[26]  # hrrates.F L299: RKI(243) * CL * FORM
    rxrat[244] = rki[243] * yc[88] * yc[23]  # hrrates.F L300: RKI(244) * CL * ALD2
    rxrat[245] = rki[244] * yc[88] * yc[37]  # hrrates.F L301: RKI(245) * CL * ALDX
    rxrat[246] = rki[245] * yc[88] * yc[28]  # hrrates.F L302: RKI(246) * CL * MEOH
    rxrat[247] = rki[246] * yc[88] * yc[42]  # hrrates.F L303: RKI(247) * CL * ETOH
    rxrat[248] = rki[247] * yc[92] * yc[6]  # hrrates.F L304: RKI(248) * HCL * OH
    rxrat[249] = rki[248] * yc[88] * yc[73]  # hrrates.F L305: RKI(249) * CL * TOL
    rxrat[250] = rki[249] * yc[88] * yc[77]  # hrrates.F L306: RKI(250) * CL * XYLMN
    rxrat[251] = rki[250] * yc[88] * yc[80]  # hrrates.F L307: RKI(251) * CL * NAPH
    rxrat[252] = rki[251] * yc[93]  # hrrates.F L308: RKI(252) * CLNO2
    rxrat[253] = rki[252] * yc[90] * yc[0]  # hrrates.F L309: RKI(253) * CLO * NO2
    rxrat[254] = rki[253] * yc[94]  # hrrates.F L310: RKI(254) * CLNO3
    rxrat[255] = rki[254] * yc[94]  # hrrates.F L311: RKI(255) * CLNO3
    rxrat[256] = rki[255] * yc[94]  # hrrates.F L312: RKI(256) * CLNO3
    rxrat[257] = rki[256] * yc[94]  # hrrates.F L313: RKI(257) * CLNO3
    rxrat[258] = rki[257] * yc[75] * yc[1]  # hrrates.F L314: RKI(258) * TOLRO2 * NO
    rxrat[259] = rki[258] * yc[75] * yc[7]  # hrrates.F L315: RKI(259) * TOLRO2 * HO2
    rxrat[260] = rki[259] * yc[79] * yc[1]  # hrrates.F L316: RKI(260) * XYLRO2 * NO
    rxrat[261] = rki[260] * yc[79] * yc[7]  # hrrates.F L317: RKI(261) * XYLRO2 * HO2
    rxrat[262] = rki[261] * yc[72] * yc[1]  # hrrates.F L318: RKI(262) * BENZRO2 * NO
    rxrat[263] = rki[262] * yc[72] * yc[7]  # hrrates.F L319: RKI(263) * BENZRO2 * HO2
    rxrat[264] = rki[263] * yc[99] * yc[3]  # hrrates.F L320: RKI(264) * SESQ * O3
    rxrat[265] = rki[264] * yc[99] * yc[6]  # hrrates.F L321: RKI(265) * SESQ * OH
    rxrat[266] = rki[265] * yc[99] * yc[4]  # hrrates.F L322: RKI(266) * SESQ * NO3
    rxrat[267] = rki[266] * yc[81] * yc[1]  # hrrates.F L323: RKI(267) * PAHRO2 * NO
    rxrat[268] = rki[267] * yc[81] * yc[7]  # hrrates.F L324: RKI(268) * PAHRO2 * HO2
    rxrat[269] = rki[268] * yc[101] * yc[6]  # hrrates.F L325: RKI(269) * SOAALK * OH
    rxrat[270] = rki[269] * yc[33]  # hrrates.F L326: RKI(270) * NTR2
    rxrat[271] = rki[270] * yc[9]  # hrrates.F L327: RKI(271) * N2O5
    rxrat[272] = rki[271] * yc[9]  # hrrates.F L328: RKI(272) * N2O5
    rxrat[273] = rki[272] * yc[102]  # hrrates.F L329: RKI(273) * H2NO3PIJ
    rxrat[274] = rki[273] * yc[103]  # hrrates.F L330: RKI(274) * H2NO3PK
    rxrat[275] = rki[274] * yc[102] * yc[104]  # hrrates.F L331: RKI(275) * H2NO3PIJ * ACLI
    rxrat[276] = rki[275] * yc[102] * yc[105]  # hrrates.F L332: RKI(276) * H2NO3PIJ * ACLJ
    rxrat[277] = rki[276] * yc[103] * yc[106]  # hrrates.F L333: RKI(277) * H2NO3PK * ACLK
    rxrat[278] = rki[277] * yc[0]  # hrrates.F L334: RKI(278) * NO2
    rxrat[280] = rki[279] * yc[62]  # hrrates.F L336: RKI(280) * EPOX
    rxrat[281] = rki[280] * yc[107] * yc[108]  # hrrates.F L337: RKI(281) * IEPOXP * ASO4J
    rxrat[282] = rki[281] * yc[107]  # hrrates.F L338: RKI(282) * IEPOXP
    rxrat[283] = rki[282] * yc[39]  # hrrates.F L339: RKI(283) * GLY
    rxrat[284] = rki[283] * yc[40]  # hrrates.F L340: RKI(284) * MGLY
    rxrat[285] = rki[284] * yc[66] * yc[1]  # hrrates.F L341: RKI(285) * TERPNRO2 * NO
    rxrat[286] = rki[285] * yc[66] * yc[7]  # hrrates.F L342: RKI(286) * TERPNRO2 * HO2
    rxrat[287] = rki[286] * yc[66] * yc[4]  # hrrates.F L343: RKI(287) * TERPNRO2 * NO3
    rxrat[288] = rki[287] * yc[66] * yc[18]  # hrrates.F L344: RKI(288) * TERPNRO2 * RO2
    rxrat[289] = rki[288] * yc[111] * yc[88]  # hrrates.F L345: RKI(289) * MTNO3 * CL
    rxrat[290] = rki[289] * yc[111] * yc[6]  # hrrates.F L346: RKI(290) * MTNO3 * OH
    rxrat[291] = rki[290] * yc[111]  # hrrates.F L347: RKI(291) * MTNO3
    rxrat[292] = rki[291] * yc[112]  # hrrates.F L348: RKI(292) * AMTNO3J
    rxrat[293] = rki[292] * yc[114]  # hrrates.F L349: RKI(293) * AAVB2J
    rxrat[294] = rki[293] * yc[116]  # hrrates.F L350: RKI(294) * AAVB3J
    rxrat[295] = rki[294] * yc[117]  # hrrates.F L351: RKI(295) * AAVB4J
    rxrat[296] = rki[295] * yc[118]  # hrrates.F L352: RKI(296) * AISO1J
    rxrat[297] = rki[296] * yc[120]  # hrrates.F L353: RKI(297) * AISO2J
    rxrat[298] = rki[297] * yc[121]  # hrrates.F L354: RKI(298) * ASQTJ
    rxrat[299] = rki[298] * yc[122] * yc[6]  # hrrates.F L355: RKI(299) * APOCI * OH
    rxrat[300] = rki[299] * yc[123] * yc[6]  # hrrates.F L356: RKI(300) * APNCOMI * OH
    rxrat[301] = rki[300] * yc[124] * yc[6]  # hrrates.F L357: RKI(301) * APOCJ * OH
    rxrat[302] = rki[301] * yc[125] * yc[6]  # hrrates.F L358: RKI(302) * APNCOMJ * OH
    rxrat[303] = rki[302] * yc[126] * yc[6]  # hrrates.F L359: RKI(303) * PCVOC * OH
    rxrat[304] = rki[303] * yc[128] * yc[6]  # hrrates.F L360: RKI(304) * VLVPO1 * OH
    rxrat[305] = rki[304] * yc[129] * yc[6]  # hrrates.F L361: RKI(305) * VSVPO1 * OH
    rxrat[306] = rki[305] * yc[130] * yc[6]  # hrrates.F L362: RKI(306) * VSVPO2 * OH
    rxrat[307] = rki[306] * yc[131] * yc[6]  # hrrates.F L363: RKI(307) * VSVPO3 * OH
    rxrat[308] = rki[307] * yc[132] * yc[6]  # hrrates.F L364: RKI(308) * VIVPO1 * OH
    rxrat[309] = rki[308] * yc[133] * yc[6]  # hrrates.F L365: RKI(309) * VLVOO1 * OH
    rxrat[310] = rki[309] * yc[134] * yc[6]  # hrrates.F L366: RKI(310) * VLVOO2 * OH
    rxrat[311] = rki[310] * yc[137] * yc[6]  # hrrates.F L367: RKI(311) * VSVOO1 * OH
    rxrat[312] = rki[311] * yc[135] * yc[6]  # hrrates.F L368: RKI(312) * VSVOO2 * OH
    rxrat[313] = rki[312] * yc[136] * yc[6]  # hrrates.F L369: RKI(313) * VSVOO3 * OH
    rxrat[314] = rki[313] * yc[138] * yc[6]  # hrrates.F L370: RKI(314) * FORM_PRIMARY * OH
    rxrat[315] = rki[314] * yc[138] * yc[4]  # hrrates.F L371: RKI(315) * FORM_PRIMARY * NO3
    rxrat[316] = rki[315] * yc[138] * yc[2]  # hrrates.F L372: RKI(316) * FORM_PRIMARY * O
    rxrat[317] = rki[316] * yc[138]  # hrrates.F L373: RKI(317) * FORM_PRIMARY
    rxrat[318] = rki[317] * yc[138]  # hrrates.F L374: RKI(318) * FORM_PRIMARY
    rxrat[319] = rki[318] * yc[138] * yc[88]  # hrrates.F L375: RKI(319) * FORM_PRIMARY * CL
    rxrat[320] = rki[319] * yc[139] * yc[6]  # hrrates.F L376: RKI(320) * ALD2_PRIMARY * OH
    rxrat[321] = rki[320] * yc[139] * yc[4]  # hrrates.F L377: RKI(321) * ALD2_PRIMARY * NO3
    rxrat[322] = rki[321] * yc[139] * yc[2]  # hrrates.F L378: RKI(322) * ALD2_PRIMARY * O
    rxrat[323] = rki[322] * yc[139]  # hrrates.F L379: RKI(323) * ALD2_PRIMARY
    rxrat[324] = rki[323] * yc[139] * yc[88]  # hrrates.F L380: RKI(324) * ALD2_PRIMARY * CL
    rxrat[325] = rki[324] * yc[140] * yc[6]  # hrrates.F L381: RKI(325) * BUTADIENE13 * OH
    rxrat[326] = rki[325] * yc[140] * yc[3]  # hrrates.F L382: RKI(326) * BUTADIENE13 * O3
    rxrat[327] = rki[326] * yc[140] * yc[4]  # hrrates.F L383: RKI(327) * BUTADIENE13 * NO3
    rxrat[328] = rki[327] * yc[140] * yc[88]  # hrrates.F L384: RKI(328) * BUTADIENE13 * CL
    rxrat[329] = rki[328] * yc[142] * yc[6]  # hrrates.F L385: RKI(329) * ACRO_PRIMARY * OH
    rxrat[330] = rki[329] * yc[142] * yc[3]  # hrrates.F L386: RKI(330) * ACRO_PRIMARY * O3
    rxrat[331] = rki[330] * yc[142] * yc[4]  # hrrates.F L387: RKI(331) * ACRO_PRIMARY * NO3
    rxrat[332] = rki[331] * yc[142]  # hrrates.F L388: RKI(332) * ACRO_PRIMARY
    rxrat[333] = rki[332] * yc[142] * yc[88]  # hrrates.F L389: RKI(333) * ACRO_PRIMARY * CL
    rxrat[334] = rki[333] * yc[141] * yc[6]  # hrrates.F L390: RKI(334) * ACROLEIN * OH
    rxrat[335] = rki[334] * yc[141] * yc[3]  # hrrates.F L391: RKI(335) * ACROLEIN * O3
    rxrat[336] = rki[335] * yc[141] * yc[4]  # hrrates.F L392: RKI(336) * ACROLEIN * NO3
    rxrat[337] = rki[336] * yc[141]  # hrrates.F L393: RKI(337) * ACROLEIN
    rxrat[338] = rki[337] * yc[141] * yc[88]  # hrrates.F L394: RKI(338) * ACROLEIN * CL
    rxrat[339] = rki[338] * yc[143] * yc[6]  # hrrates.F L395: RKI(339) * TOLU * OH
    rxrat[340] = rki[339] * yc[143] * yc[88]  # hrrates.F L396: RKI(340) * TOLU * CL
    rxrat[341] = rki[340] * yc[144] * yc[3]  # hrrates.F L397: RKI(341) * HG * O3
    rxrat[342] = rki[341] * yc[144] * yc[87]  # hrrates.F L398: RKI(342) * HG * CL2
    rxrat[343] = rki[342] * yc[144] * yc[8]  # hrrates.F L399: RKI(343) * HG * H2O2
    rxrat[344] = rki[343] * yc[144] * yc[6]  # hrrates.F L400: RKI(344) * HG * OH
    rxrat[345] = rki[344] * yc[144] * yc[88]  # hrrates.F L401: RKI(345) * HG * CL
    rxrat[346] = rki[345] * yc[147] * yc[6]  # hrrates.F L402: RKI(346) * DMS * OH
    rxrat[347] = rki[346] * yc[147] * yc[6]  # hrrates.F L403: RKI(347) * DMS * OH
    rxrat[348] = rki[347] * yc[147] * yc[4]  # hrrates.F L404: RKI(348) * DMS * NO3
    rxrat[349] = rki[348] * yc[147] * yc[88]  # hrrates.F L405: RKI(349) * DMS * CL
    rxrat[350] = rki[349] * yc[149]  # hrrates.F L406: RKI(350) * ANO3I
    rxrat[351] = rki[350] * yc[150]  # hrrates.F L407: RKI(351) * ANO3J
    rxrat[352] = rki[351] * yc[13] * yc[8]  # hrrates.F L408: RKI(352) * SO2 * H2O2
    rxrat[353] = rki[352] * yc[13] * yc[3]  # hrrates.F L409: RKI(353) * SO2 * O3
    rxrat[354] = rki[353] * yc[13] * yc[27]  # hrrates.F L410: RKI(354) * SO2 * MEPX
    rxrat[355] = rki[354] * yc[13] * yc[20]  # hrrates.F L411: RKI(355) * SO2 * PACD
    rxrat[356] = rki[355] * yc[13] * yc[0]  # hrrates.F L412: RKI(356) * SO2 * NO2
    rxrat[357] = rki[356] * yc[13] * yc[152] * yc[153]  # hrrates.F L413: RKI(357) * SO2 * AFEJ * AMNJ
    rxrat[358] = rki[357] * yc[13] * yc[26]  # hrrates.F L414: RKI(358) * SO2 * FORM
    rxrat[359] = rki[358] * yc[13] * yc[12]  # hrrates.F L415: RKI(359) * SO2 * PNA
    rxrat[360] = rki[359] * yc[154] * yc[6]  # hrrates.F L416: RKI(360) * AHMSJ * OH
    rxrat[361] = rki[360] * yc[154]  # hrrates.F L417: RKI(361) * AHMSJ
    return rxrat


def hrprodloss(
    rxrat: dict[int, jax.Array], zero: jax.Array
) -> tuple[dict[int, jax.Array], dict[int, jax.Array], jax.Array]:
    """Compute ``PROD(s)``, ``LOSS(s)``, and ``PNEG(PAR)`` (``hrprodloss.F``)."""
    prod: dict[int, jax.Array] = {}
    loss: dict[int, jax.Array] = {}
    # H2O2 (jax_idx=8; hrprodloss.F L64, L69)
    prod[8] = (
        rxrat[17]
        + rxrat[19]
        + rxrat[20]
        + 4.0000e-02 * rxrat[143]
        + 8.0000e-02 * rxrat[147]
    )
    loss[8] = (
        rxrat[21]
        + rxrat[22]
        + rxrat[23]
        + rxrat[352]
    )
    # HNO3 (jax_idx=10; hrprodloss.F L74, L98)
    prod[10] = (
        2.0000e+00 * rxrat[39]
        + rxrat[45]
        + rxrat[100]
        + rxrat[107]
        + rxrat[111]
        + rxrat[115]
        + rxrat[118]
        + rxrat[120]
        + 7.1700e-01 * rxrat[160]
        + rxrat[164]
        + rxrat[196]
        + rxrat[200]
        + rxrat[209]
        + rxrat[211]
        + rxrat[225]
        + rxrat[256]
        + rxrat[257]
        + rxrat[270]
        + rxrat[271]
        + rxrat[272]
        + rxrat[273]
        + rxrat[274]
        + 5.0000e-01 * rxrat[278]
        + rxrat[348]
    )
    loss[10] = (
        rxrat[46]
        + rxrat[47]
    )
    # SO2 (jax_idx=13; hrprodloss.F L101, L107)
    prod[13] = (
        rxrat[346]
        + 7.5000e-01 * rxrat[347]
        + rxrat[348]
        + 8.6000e-01 * rxrat[349]
        + rxrat[360]
        + rxrat[361]
    )
    loss[13] = (
        rxrat[52]
        + rxrat[352]
        + rxrat[353]
        + rxrat[354]
        + rxrat[355]
        + rxrat[356]
        + rxrat[357]
        + rxrat[358]
        + rxrat[359]
    )
    # SULF (jax_idx=14; hrprodloss.F L117, L118)
    prod[14] = rxrat[52]
    loss[14] = zero
    # SULRXN (jax_idx=15; hrprodloss.F L120, L121)
    prod[15] = rxrat[52]
    loss[15] = zero
    # MEO2 (jax_idx=17; hrprodloss.F L123, L157)
    prod[17] = (
        rxrat[53]
        + 4.0000e-01 * rxrat[56]
        + 5.0000e-01 * rxrat[57]
        + rxrat[58]
        + 2.0000e+00 * rxrat[59]
        + rxrat[60]
        + 5.0000e-01 * rxrat[65]
        + rxrat[66]
        + 2.0000e+00 * rxrat[67]
        + 8.0000e-01 * rxrat[77]
        + 8.0000e-01 * rxrat[81]
        + 8.0000e-01 * rxrat[85]
        + 6.0000e-01 * rxrat[87]
        + rxrat[88]
        + rxrat[94]
        + rxrat[108]
        + rxrat[124]
        + 5.0000e-01 * rxrat[128]
        + 1.3800e+00 * rxrat[129]
        + 8.0000e-01 * rxrat[153]
        + 1.1500e-01 * rxrat[158]
        + 3.4000e-01 * rxrat[161]
        + 8.0000e-01 * rxrat[168]
        + rxrat[181]
        + rxrat[186]
        + rxrat[193]
        + 5.0000e-01 * rxrat[215]
        + rxrat[216]
        + rxrat[220]
        + rxrat[235]
        + rxrat[346]
        + rxrat[347]
        + rxrat[348]
        + rxrat[349]
    )
    loss[17] = (
        rxrat[71]
        + rxrat[72]
        + 1.0000e-01 * rxrat[73]
        + rxrat[74]
        + rxrat[232]
    )
    # RO2 (jax_idx=18; hrprodloss.F L163, L252)
    prod[18] = (
        rxrat[53]
        + 4.0000e-01 * rxrat[56]
        + 5.0000e-01 * rxrat[57]
        + 2.0000e+00 * rxrat[59]
        + 2.0000e+00 * rxrat[60]
        + rxrat[61]
        + 4.0000e-01 * rxrat[64]
        + 5.0000e-01 * rxrat[65]
        + 2.0000e+00 * rxrat[67]
        + 9.0000e-01 * rxrat[73]
        + 8.0000e-01 * rxrat[77]
        + 8.0000e-01 * rxrat[81]
        + 8.0000e-01 * rxrat[85]
        + 6.0000e-01 * rxrat[87]
        + rxrat[88]
        + 6.0000e-01 * rxrat[89]
        + rxrat[94]
        + rxrat[108]
        + rxrat[112]
        + 1.1000e-01 * rxrat[114]
        + 2.0000e-01 * rxrat[116]
        + 5.0000e-01 * rxrat[118]
        + rxrat[120]
        + rxrat[124]
        + rxrat[125]
        + 1.0000e-01 * rxrat[127]
        + rxrat[128]
        + 1.3800e+00 * rxrat[129]
        + rxrat[130]
        + 9.8000e-01 * rxrat[133]
        + 7.0000e-01 * rxrat[137]
        + rxrat[138]
        + rxrat[140]
        + 2.1000e-01 * rxrat[141]
        + 1.1950e+00 * rxrat[142]
        + 1.5000e-01 * rxrat[143]
        + rxrat[144]
        + 1.0000e-01 * rxrat[145]
        + rxrat[146]
        + 3.0000e-01 * rxrat[147]
        + rxrat[148]
        + rxrat[149]
        + 2.5000e-01 * rxrat[150]
        + 8.2000e-02 * rxrat[151]
        + 8.7200e-01 * rxrat[153]
        + 7.2000e-02 * rxrat[154]
        + 2.0000e-01 * rxrat[156]
        + rxrat[157]
        + 6.5800e-01 * rxrat[158]
        + 2.8400e-01 * rxrat[160]
        + 8.4000e-01 * rxrat[161]
        + 6.7000e-02 * rxrat[162]
        + rxrat[165]
        + 8.0000e-01 * rxrat[168]
        + rxrat[170]
        + 1.5000e+00 * rxrat[172]
        + 9.4000e-01 * rxrat[173]
        + 1.2800e+00 * rxrat[174]
        + 1.5000e+00 * rxrat[176]
        + 9.4000e-01 * rxrat[177]
        + 1.2800e+00 * rxrat[178]
        + 3.5200e-01 * rxrat[179]
        + rxrat[181]
        + 7.2000e-01 * rxrat[184]
        + rxrat[186]
        + 6.0200e-01 * rxrat[189]
        + 6.0200e-01 * rxrat[190]
        + rxrat[193]
        + 2.0000e-02 * rxrat[195]
        + 7.0000e-01 * rxrat[196]
        + 2.0000e+00 * rxrat[203]
        + 3.0000e-01 * rxrat[204]
        + rxrat[205]
        + 4.0000e-01 * rxrat[207]
        + 5.0000e-01 * rxrat[215]
        + 2.0000e+00 * rxrat[216]
        + 8.0000e-01 * rxrat[217]
        + rxrat[220]
        + rxrat[221]
        + rxrat[222]
        + rxrat[223]
        + rxrat[224]
        + rxrat[235]
        + rxrat[237]
        + rxrat[238]
        + rxrat[242]
        + 7.2000e-01 * rxrat[249]
        + 6.0200e-01 * rxrat[250]
        + 6.0200e-01 * rxrat[251]
    )
    loss[18] = (
        rxrat[58]
        + rxrat[66]
        + rxrat[68]
        + rxrat[69]
        + 2.0000e+00 * rxrat[70]
    )
    # PACD (jax_idx=20; hrprodloss.F L258, L261)
    prod[20] = (
        3.7000e-01 * rxrat[57]
        + 3.7000e-01 * rxrat[65]
        + 3.7000e-01 * rxrat[215]
    )
    loss[20] = (
        rxrat[95]
        + rxrat[355]
    )
    # AACD (jax_idx=21; hrprodloss.F L264, L277)
    prod[21] = (
        1.3000e-01 * rxrat[57]
        + 1.3000e-01 * rxrat[65]
        + 1.0000e-01 * rxrat[73]
        + 2.0000e-01 * rxrat[77]
        + 2.0000e-01 * rxrat[81]
        + 2.0000e-01 * rxrat[85]
        + 1.3000e-01 * rxrat[143]
        + 8.0000e-02 * rxrat[147]
        + 2.0000e-01 * rxrat[153]
        + 2.0000e-01 * rxrat[168]
        + 1.3000e-01 * rxrat[215]
        + 2.0000e-01 * rxrat[217]
        + rxrat[355]
    )
    loss[21] = rxrat[94]
    # CXO3 (jax_idx=22; hrprodloss.F L279, L292)
    prod[22] = (
        rxrat[63]
        + 6.0000e-01 * rxrat[64]
        + rxrat[109]
        + rxrat[110]
        + rxrat[111]
        + 5.0000e-01 * rxrat[128]
        + 2.5000e-01 * rxrat[150]
        + 2.0000e-01 * rxrat[156]
        + 7.1700e-01 * rxrat[160]
        + 3.9000e-01 * rxrat[173]
        + 3.9000e-01 * rxrat[177]
        + 2.0000e-01 * rxrat[212]
        + rxrat[245]
    )
    loss[22] = (
        rxrat[60]
        + rxrat[61]
        + rxrat[62]
        + rxrat[65]
        + rxrat[66]
        + 2.0000e+00 * rxrat[67]
    )
    # ALD2 (jax_idx=23; hrprodloss.F L299, L323)
    prod[23] = (
        rxrat[60]
        + rxrat[61]
        + 4.0000e-01 * rxrat[64]
        + rxrat[112]
        + 9.9100e-01 * rxrat[125]
        + 9.5000e-01 * rxrat[127]
        + 5.0000e-01 * rxrat[128]
        + 7.4000e-01 * rxrat[133]
        + 2.0000e-01 * rxrat[141]
        + 4.8800e-01 * rxrat[142]
        + 2.9500e-01 * rxrat[143]
        + 2.5000e-01 * rxrat[144]
        + 1.2400e+00 * rxrat[145]
        + 1.3000e+00 * rxrat[146]
        + 7.3200e-01 * rxrat[147]
        + 5.0000e-01 * rxrat[148]
        + 4.0000e-02 * rxrat[159]
        + 1.0000e-01 * rxrat[204]
        + 2.0000e-02 * rxrat[208]
        + rxrat[219]
        + 9.9100e-01 * rxrat[238]
        + 3.3000e-01 * rxrat[240]
        + 4.5000e-01 * rxrat[241]
        + rxrat[247]
    )
    loss[23] = (
        rxrat[105]
        + rxrat[106]
        + rxrat[107]
        + rxrat[108]
        + rxrat[244]
    )
    # XO2H (jax_idx=24; hrprodloss.F L329, L381)
    prod[24] = (
        rxrat[60]
        + rxrat[61]
        + 4.0000e-01 * rxrat[64]
        + 5.4000e-01 * rxrat[89]
        + rxrat[112]
        + 1.1000e-01 * rxrat[114]
        + 9.9100e-01 * rxrat[125]
        + 1.0000e-01 * rxrat[127]
        + 5.0000e-01 * rxrat[128]
        + 9.4000e-01 * rxrat[133]
        + 7.0000e-01 * rxrat[137]
        + rxrat[138]
        + 5.0000e-01 * rxrat[140]
        + 2.0000e-01 * rxrat[141]
        + 9.7600e-01 * rxrat[142]
        + 1.5000e-01 * rxrat[143]
        + 4.8000e-01 * rxrat[144]
        + 1.0000e-01 * rxrat[145]
        + rxrat[146]
        + 3.0000e-01 * rxrat[147]
        + 4.8000e-01 * rxrat[148]
        + 8.2000e-02 * rxrat[151]
        + 7.2000e-02 * rxrat[153]
        + 7.2000e-02 * rxrat[154]
        + 6.4000e-01 * rxrat[157]
        + 1.4200e-01 * rxrat[160]
        + 3.4000e-01 * rxrat[161]
        + 3.7000e-01 * rxrat[170]
        + 7.5000e-01 * rxrat[172]
        + 7.0000e-02 * rxrat[173]
        + 2.8000e-01 * rxrat[174]
        + 7.5000e-01 * rxrat[176]
        + 7.0000e-02 * rxrat[177]
        + 2.8000e-01 * rxrat[178]
        + 7.0000e-02 * rxrat[184]
        + 5.8000e-02 * rxrat[189]
        + 5.8000e-02 * rxrat[190]
        + 1.2000e-01 * rxrat[196]
        + rxrat[202]
        + 2.0000e+00 * rxrat[203]
        + 3.0000e-01 * rxrat[204]
        + 4.5000e-01 * rxrat[205]
        + 4.0000e-01 * rxrat[207]
        + 8.0000e-01 * rxrat[217]
        + rxrat[222]
        + 1.2600e-01 * rxrat[224]
        + 9.7000e-01 * rxrat[237]
        + 9.9100e-01 * rxrat[238]
        + 9.6000e-01 * rxrat[242]
        + 7.0000e-02 * rxrat[249]
        + 5.8000e-02 * rxrat[250]
        + 5.8000e-02 * rxrat[251]
    )
    loss[24] = (
        rxrat[75]
        + rxrat[76]
        + rxrat[77]
        + rxrat[78]
    )
    # PANX (jax_idx=25; hrprodloss.F L386, L387)
    prod[25] = rxrat[62]
    loss[25] = (
        rxrat[63]
        + rxrat[64]
        + rxrat[219]
    )
    # FORM (jax_idx=26; hrprodloss.F L391, L438)
    prod[26] = (
        rxrat[71]
        + 1.0000e-01 * rxrat[72]
        + rxrat[73]
        + 6.8500e-01 * rxrat[74]
        + 4.0000e-01 * rxrat[87]
        + rxrat[102]
        + 7.4000e-01 * rxrat[114]
        + rxrat[126]
        + 7.8000e-02 * rxrat[127]
        + rxrat[130]
        + rxrat[137]
        + 1.5600e+00 * rxrat[138]
        + rxrat[139]
        + 1.1250e+00 * rxrat[140]
        + 2.0000e-01 * rxrat[141]
        + 7.8100e-01 * rxrat[142]
        + 5.5500e-01 * rxrat[143]
        + 5.0000e-01 * rxrat[144]
        + 1.2800e-01 * rxrat[147]
        + 5.0000e-01 * rxrat[150]
        + 6.7300e-01 * rxrat[151]
        + 1.2000e-01 * rxrat[152]
        + 5.9800e-01 * rxrat[153]
        + 5.9800e-01 * rxrat[154]
        + 6.0000e-01 * rxrat[156]
        + 3.5000e-01 * rxrat[157]
        + 2.3100e-01 * rxrat[159]
        + 2.6000e-01 * rxrat[161]
        + 3.7500e-01 * rxrat[166]
        + 3.7500e-01 * rxrat[167]
        + 3.0000e-01 * rxrat[168]
        + 3.7500e-01 * rxrat[169]
        + 5.9200e-01 * rxrat[170]
        + 2.8000e-01 * rxrat[172]
        + 2.4000e-01 * rxrat[173]
        + 2.8000e-01 * rxrat[176]
        + 2.4000e-01 * rxrat[177]
        + rxrat[201]
        + 8.0000e-02 * rxrat[208]
        + 1.4000e-01 * rxrat[210]
        + rxrat[232]
        + rxrat[239]
        + rxrat[246]
        + rxrat[346]
        + rxrat[348]
        + 4.5000e-01 * rxrat[349]
        + rxrat[361]
    )
    loss[26] = (
        rxrat[96]
        + rxrat[97]
        + rxrat[98]
        + rxrat[99]
        + rxrat[100]
        + rxrat[101]
        + rxrat[243]
        + rxrat[358]
    )
    # MEPX (jax_idx=27; hrprodloss.F L447, L449)
    prod[27] = (
        9.0000e-01 * rxrat[72]
        + 5.0000e-01 * rxrat[104]
    )
    loss[27] = (
        rxrat[87]
        + rxrat[88]
        + rxrat[354]
    )
    # MEOH (jax_idx=28; hrprodloss.F L453, L456)
    prod[28] = (
        3.1500e-01 * rxrat[74]
        + 1.5000e-01 * rxrat[114]
        + rxrat[354]
    )
    loss[28] = (
        rxrat[126]
        + rxrat[246]
    )
    # ROOH (jax_idx=29; hrprodloss.F L459, L462)
    prod[29] = (
        rxrat[76]
        + rxrat[80]
        + rxrat[84]
    )
    loss[29] = (
        rxrat[89]
        + rxrat[90]
    )
    # XO2 (jax_idx=30; hrprodloss.F L465, L493)
    prod[30] = (
        2.0000e-01 * rxrat[116]
        + 5.0000e-01 * rxrat[118]
        + rxrat[120]
        + rxrat[130]
        + 5.0000e-01 * rxrat[140]
        + 1.9500e-01 * rxrat[142]
        + 4.8000e-01 * rxrat[144]
        + 4.8000e-01 * rxrat[148]
        + 2.5000e-01 * rxrat[150]
        + 2.0000e-01 * rxrat[156]
        + 3.3000e-01 * rxrat[157]
        + 5.2100e-01 * rxrat[158]
        + 1.4200e-01 * rxrat[160]
        + 1.6000e-01 * rxrat[161]
        + 6.3000e-01 * rxrat[170]
        + 5.0000e-01 * rxrat[172]
        + 6.9000e-01 * rxrat[173]
        + 7.5000e-01 * rxrat[174]
        + 5.0000e-01 * rxrat[176]
        + 6.9000e-01 * rxrat[177]
        + 7.5000e-01 * rxrat[178]
        + 4.8000e-01 * rxrat[196]
        + 4.5000e-01 * rxrat[205]
        + rxrat[216]
        + 8.7400e-01 * rxrat[224]
        + 2.0000e+00 * rxrat[239]
        + 2.0000e+00 * rxrat[240]
        + 1.7000e+00 * rxrat[241]
    )
    loss[30] = (
        rxrat[79]
        + rxrat[80]
        + rxrat[81]
        + rxrat[82]
    )
    # XO2N (jax_idx=31; hrprodloss.F L498, L521)
    prod[31] = (
        6.0000e-02 * rxrat[89]
        + 9.0000e-03 * rxrat[125]
        + 4.0000e-02 * rxrat[133]
        + 1.0000e-02 * rxrat[141]
        + 2.4000e-02 * rxrat[142]
        + 4.0000e-02 * rxrat[144]
        + 4.0000e-02 * rxrat[148]
        + 3.0000e-02 * rxrat[157]
        + 2.2000e-02 * rxrat[158]
        + 2.5000e-01 * rxrat[172]
        + 1.8000e-01 * rxrat[173]
        + 2.5000e-01 * rxrat[174]
        + 2.5000e-01 * rxrat[176]
        + 1.8000e-01 * rxrat[177]
        + 2.5000e-01 * rxrat[178]
        + 2.0000e-02 * rxrat[195]
        + 1.0000e-01 * rxrat[196]
        + 1.0000e-01 * rxrat[205]
        + rxrat[221]
        + rxrat[223]
        + 3.0000e-02 * rxrat[237]
        + 9.0000e-03 * rxrat[238]
        + 4.0000e-02 * rxrat[242]
    )
    loss[31] = (
        rxrat[83]
        + rxrat[84]
        + rxrat[85]
        + rxrat[86]
    )
    # NTR1 (jax_idx=32; hrprodloss.F L526, L531)
    prod[32] = (
        5.0000e-01 * rxrat[83]
        + rxrat[135]
        + 5.0000e-01 * rxrat[140]
        + 5.0000e-01 * rxrat[144]
        + 5.0000e-01 * rxrat[148]
    )
    loss[32] = (
        rxrat[91]
        + rxrat[92]
    )
    # NTR2 (jax_idx=33; hrprodloss.F L534, L548)
    prod[33] = (
        5.0000e-01 * rxrat[83]
        + rxrat[91]
        + 6.5000e-01 * rxrat[157]
        + 1.4200e-01 * rxrat[160]
        + 2.6600e-01 * rxrat[170]
        + 5.3000e-01 * rxrat[174]
        + 5.3000e-01 * rxrat[178]
        + 8.2000e-02 * rxrat[180]
        + 1.4000e-01 * rxrat[185]
        + 1.4000e-01 * rxrat[191]
        + rxrat[199]
        + rxrat[200]
        + 5.0000e-01 * rxrat[205]
        + 5.0000e-01 * rxrat[218]
    )
    loss[33] = rxrat[270]
    # FACD (jax_idx=34; hrprodloss.F L550, L559)
    prod[34] = (
        rxrat[103]
        + 5.0000e-01 * rxrat[104]
        + 3.0000e-01 * rxrat[136]
        + 4.2000e-01 * rxrat[139]
        + 9.0000e-02 * rxrat[143]
        + 1.5000e-01 * rxrat[159]
        + 7.4000e-02 * rxrat[166]
        + 1.8500e-01 * rxrat[170]
        + rxrat[360]
    )
    loss[34] = rxrat[93]
    # CO (jax_idx=35; hrprodloss.F L561, L600)
    prod[35] = (
        rxrat[96]
        + rxrat[97]
        + rxrat[98]
        + rxrat[99]
        + rxrat[100]
        + rxrat[108]
        + rxrat[112]
        + 8.9000e-01 * rxrat[114]
        + 1.8000e+00 * rxrat[116]
        + 2.0000e+00 * rxrat[117]
        + 1.5000e+00 * rxrat[118]
        + rxrat[119]
        + rxrat[121]
        + 3.8000e-01 * rxrat[129]
        + 3.0000e-01 * rxrat[136]
        + rxrat[137]
        + 3.5000e-01 * rxrat[139]
        + 2.0000e-01 * rxrat[141]
        + 3.7800e-01 * rxrat[143]
        + 1.0000e-01 * rxrat[145]
        + 2.4500e-01 * rxrat[147]
        + 6.6000e-02 * rxrat[156]
        + 1.3700e-01 * rxrat[158]
        + 5.4300e-01 * rxrat[159]
        + 2.5100e-01 * rxrat[166]
        + 2.5100e-01 * rxrat[167]
        + 2.0000e-01 * rxrat[168]
        + 2.5100e-01 * rxrat[169]
        + 1.0000e-03 * rxrat[173]
        + 1.0000e-03 * rxrat[177]
        + 7.0000e-01 * rxrat[202]
        + 5.0000e-01 * rxrat[204]
        + rxrat[206]
        + 1.9800e+00 * rxrat[208]
        + 5.0000e-01 * rxrat[212]
        + rxrat[218]
        + rxrat[233]
        + rxrat[234]
        + rxrat[243]
    )
    loss[35] = rxrat[123]
    # HCO3 (jax_idx=36; hrprodloss.F L602, L603)
    prod[36] = rxrat[101]
    loss[36] = (
        rxrat[102]
        + rxrat[103]
        + rxrat[104]
    )
    # ALDX (jax_idx=37; hrprodloss.F L607, L633)
    prod[37] = (
        3.7000e-01 * rxrat[133]
        + 3.0000e-01 * rxrat[141]
        + 4.8800e-01 * rxrat[142]
        + 2.7000e-01 * rxrat[143]
        + 3.7500e-01 * rxrat[144]
        + 6.6000e-01 * rxrat[145]
        + 7.0000e-01 * rxrat[146]
        + 4.4200e-01 * rxrat[147]
        + 6.2500e-01 * rxrat[148]
        + 1.5000e-01 * rxrat[156]
        + 2.9000e-02 * rxrat[162]
        + 7.8000e-02 * rxrat[170]
        + 1.5000e-01 * rxrat[171]
        + 4.7000e-01 * rxrat[172]
        + 2.1000e-01 * rxrat[173]
        + 4.7000e-01 * rxrat[174]
        + 1.5000e-01 * rxrat[175]
        + 4.7000e-01 * rxrat[176]
        + 2.1000e-01 * rxrat[177]
        + 4.7000e-01 * rxrat[178]
        + rxrat[216]
        + 8.0000e-01 * rxrat[217]
        + 2.6800e-01 * rxrat[222]
        + 1.2600e-01 * rxrat[224]
        + 6.7000e-01 * rxrat[240]
        + 5.5000e-01 * rxrat[241]
    )
    loss[37] = (
        rxrat[109]
        + rxrat[110]
        + rxrat[111]
        + rxrat[112]
        + rxrat[245]
    )
    # GLYD (jax_idx=38; hrprodloss.F L639, L649)
    prod[38] = (
        1.1000e-02 * rxrat[127]
        + 2.2000e-01 * rxrat[138]
        + 2.6900e-01 * rxrat[158]
        + 1.1300e-01 * rxrat[160]
        + 1.2800e-01 * rxrat[161]
        + 2.7500e-01 * rxrat[166]
        + 2.7500e-01 * rxrat[167]
        + 2.2000e-01 * rxrat[168]
        + 2.7500e-01 * rxrat[169]
        + 3.3100e-01 * rxrat[170]
    )
    loss[38] = (
        rxrat[113]
        + rxrat[114]
        + rxrat[115]
    )
    # GLY (jax_idx=39; hrprodloss.F L653, L680)
    prod[39] = (
        2.0000e-01 * rxrat[113]
        + 1.1000e-01 * rxrat[114]
        + 7.0000e-01 * rxrat[136]
        + 7.5000e-02 * rxrat[143]
        + 2.4000e-01 * rxrat[147]
        + 1.7000e-01 * rxrat[159]
        + 2.7500e-01 * rxrat[166]
        + 2.7500e-01 * rxrat[167]
        + 2.2000e-01 * rxrat[168]
        + 2.7500e-01 * rxrat[169]
        + 9.1800e-01 * rxrat[180]
        + rxrat[181]
        + rxrat[183]
        + 4.1700e-01 * rxrat[185]
        + 4.8000e-01 * rxrat[186]
        + 4.8000e-01 * rxrat[188]
        + 2.2100e-01 * rxrat[191]
        + 2.6000e-01 * rxrat[193]
        + 2.6000e-01 * rxrat[194]
        + 2.5000e-02 * rxrat[195]
        + 2.4000e-01 * rxrat[196]
        + 4.0000e-01 * rxrat[202]
        + 4.0000e-01 * rxrat[203]
        + 4.0000e-01 * rxrat[207]
        + 1.4000e+00 * rxrat[208]
        + 5.0000e-01 * rxrat[212]
        + 5.0000e-01 * rxrat[218]
    )
    loss[39] = (
        rxrat[116]
        + rxrat[117]
        + rxrat[118]
        + rxrat[283]
    )
    # MGLY (jax_idx=40; hrprodloss.F L685, L705)
    prod[40] = (
        7.5000e-02 * rxrat[143]
        + 6.0000e-02 * rxrat[147]
        + 1.1500e-01 * rxrat[158]
        + 5.3100e-01 * rxrat[159]
        + 1.1300e-01 * rxrat[160]
        + 2.7500e-01 * rxrat[166]
        + 2.7500e-01 * rxrat[167]
        + 2.2000e-01 * rxrat[168]
        + 2.7500e-01 * rxrat[169]
        + 4.4300e-01 * rxrat[185]
        + 5.2000e-01 * rxrat[186]
        + 5.2000e-01 * rxrat[188]
        + 6.7500e-01 * rxrat[191]
        + 7.7000e-01 * rxrat[193]
        + 7.7000e-01 * rxrat[194]
        + 2.4000e-01 * rxrat[196]
        + rxrat[203]
        + 1.2000e+00 * rxrat[204]
        + 2.5000e-01 * rxrat[205]
        + 2.4000e-01 * rxrat[208]
    )
    loss[40] = (
        rxrat[119]
        + rxrat[120]
        + rxrat[121]
        + rxrat[284]
    )
    # ETHA (jax_idx=41; hrprodloss.F L710, L711)
    prod[41] = zero
    loss[41] = (
        rxrat[125]
        + rxrat[238]
    )
    # ETOH (jax_idx=42; hrprodloss.F L714, L715)
    prod[42] = zero
    loss[42] = (
        rxrat[127]
        + rxrat[247]
    )
    # KET (jax_idx=43; hrprodloss.F L718, L720)
    prod[43] = (
        2.0000e-01 * rxrat[133]
        + rxrat[134]
    )
    loss[43] = rxrat[128]
    # PAR (jax_idx=44; hrprodloss.F L722, L744)
    prod[44] = (
        2.0000e-01 * rxrat[141]
        + 1.0000e-01 * rxrat[145]
        + 2.9000e-01 * rxrat[147]
        + rxrat[148]
        + 2.5000e-01 * rxrat[150]
        + 3.5000e-01 * rxrat[156]
        + 1.1700e-01 * rxrat[158]
        + 7.1700e-01 * rxrat[160]
        + 2.4000e-01 * rxrat[161]
        + 2.1750e+00 * rxrat[166]
        + 2.1750e+00 * rxrat[167]
        + 1.7400e+00 * rxrat[168]
        + 2.1750e+00 * rxrat[169]
        + 2.7000e+00 * rxrat[170]
        + 5.1200e+00 * rxrat[171]
        + 1.6600e+00 * rxrat[172]
        + 7.0000e+00 * rxrat[173]
        + 5.1200e+00 * rxrat[175]
        + 1.6600e+00 * rxrat[176]
        + 7.0000e+00 * rxrat[177]
        + 2.6800e-01 * rxrat[222]
        + 3.0000e-01 * rxrat[241]
    )
    loss[44] = (
        2.5000e+00 * rxrat[128]
        + rxrat[132]
        + 2.7000e+00 * rxrat[133]
        + 7.3000e-01 * rxrat[142]
        + 7.9000e-01 * rxrat[143]
        + rxrat[144]
        + 1.2600e-01 * rxrat[224]
        + rxrat[236]
        + rxrat[240]
    )
    # ACET (jax_idx=45; hrprodloss.F L754, L760)
    prod[45] = (
        4.2000e-01 * rxrat[133]
        + 1.3700e-01 * rxrat[158]
        + 1.7000e-01 * rxrat[159]
        + 1.7000e-01 * rxrat[161]
        + 7.3200e-01 * rxrat[222]
        + rxrat[237]
    )
    loss[45] = (
        rxrat[129]
        + rxrat[130]
    )
    # PRPA (jax_idx=46; hrprodloss.F L763, L764)
    prod[46] = zero
    loss[46] = (
        rxrat[131]
        + rxrat[237]
    )
    # XPRP (jax_idx=47; hrprodloss.F L767, L768)
    prod[47] = rxrat[131]
    loss[47] = (
        rxrat[221]
        + rxrat[222]
    )
    # XPAR (jax_idx=48; hrprodloss.F L771, L773)
    prod[48] = (
        rxrat[132]
        + rxrat[236]
    )
    loss[48] = (
        rxrat[223]
        + rxrat[224]
    )
    # ROR (jax_idx=49; hrprodloss.F L776, L777)
    prod[49] = 8.7400e-01 * rxrat[224]
    loss[49] = (
        9.8000e-01 * rxrat[133]
        + rxrat[134]
        + rxrat[135]
    )
    # ETHY (jax_idx=50; hrprodloss.F L781, L782)
    prod[50] = zero
    loss[50] = rxrat[136]
    # ETH (jax_idx=51; hrprodloss.F L784, L785)
    prod[51] = zero
    loss[51] = (
        rxrat[137]
        + rxrat[138]
        + rxrat[139]
        + rxrat[140]
        + rxrat[239]
    )
    # OLE (jax_idx=52; hrprodloss.F L791, L794)
    prod[52] = (
        2.4000e-01 * rxrat[161]
        + 9.8000e-02 * rxrat[170]
        + 3.0000e-01 * rxrat[241]
    )
    loss[52] = (
        rxrat[141]
        + rxrat[142]
        + rxrat[143]
        + rxrat[144]
        + rxrat[240]
    )
    # IOLE (jax_idx=53; hrprodloss.F L800, L801)
    prod[53] = 2.9000e-02 * rxrat[162]
    loss[53] = (
        rxrat[145]
        + rxrat[146]
        + rxrat[147]
        + rxrat[148]
        + rxrat[241]
    )
    # ISOP (jax_idx=54; hrprodloss.F L807, L808)
    prod[54] = zero
    loss[54] = (
        rxrat[149]
        + rxrat[150]
        + rxrat[156]
        + rxrat[157]
        + rxrat[242]
    )
    # ISO2 (jax_idx=55; hrprodloss.F L814, L816)
    prod[55] = (
        rxrat[149]
        + 6.7000e-02 * rxrat[162]
    )
    loss[55] = (
        rxrat[151]
        + rxrat[152]
        + rxrat[153]
        + rxrat[154]
        + rxrat[155]
    )
    # ISOPRXN (jax_idx=56; hrprodloss.F L822, L824)
    prod[56] = (
        rxrat[149]
        + rxrat[157]
    )
    loss[56] = zero
    # ISPD (jax_idx=57; hrprodloss.F L826, L836)
    prod[57] = (
        7.5000e-01 * rxrat[150]
        + 9.0000e-01 * rxrat[151]
        + 1.2000e-01 * rxrat[152]
        + rxrat[153]
        + rxrat[154]
        + 6.5000e-01 * rxrat[156]
        + 3.5000e-01 * rxrat[157]
        + rxrat[163]
        + rxrat[164]
        + rxrat[242]
    )
    loss[57] = (
        rxrat[158]
        + rxrat[159]
        + rxrat[160]
        + rxrat[161]
    )
    # INTR (jax_idx=58; hrprodloss.F L841, L842)
    prod[58] = 1.0000e-01 * rxrat[151]
    loss[58] = 8.9600e-01 * rxrat[170]
    # ISPX (jax_idx=59; hrprodloss.F L844, L845)
    prod[59] = 8.8000e-01 * rxrat[152]
    loss[59] = rxrat[162]
    # HPLD (jax_idx=60; hrprodloss.F L847, L848)
    prod[60] = rxrat[155]
    loss[60] = (
        rxrat[163]
        + rxrat[164]
    )
    # OPO3 (jax_idx=61; hrprodloss.F L851, L857)
    prod[61] = (
        4.5700e-01 * rxrat[158]
        + 4.8000e-01 * rxrat[196]
        + rxrat[206]
        + 6.0000e-01 * rxrat[207]
        + rxrat[209]
        + rxrat[214]
    )
    loss[61] = (
        rxrat[212]
        + rxrat[213]
        + rxrat[215]
        + rxrat[216]
        + rxrat[217]
    )
    # EPOX (jax_idx=62; hrprodloss.F L863, L864)
    prod[62] = 9.0400e-01 * rxrat[162]
    loss[62] = (
        rxrat[165]
        + rxrat[280]
    )
    # EPX2 (jax_idx=63; hrprodloss.F L867, L868)
    prod[63] = rxrat[165]
    loss[63] = (
        rxrat[166]
        + rxrat[167]
        + rxrat[168]
        + rxrat[169]
    )
    # TERP (jax_idx=64; hrprodloss.F L873, L874)
    prod[64] = zero
    loss[64] = (
        rxrat[171]
        + rxrat[172]
        + rxrat[173]
        + rxrat[174]
    )
    # TRPRXN (jax_idx=65; hrprodloss.F L879, L885)
    prod[65] = (
        rxrat[171]
        + rxrat[172]
        + rxrat[173]
        + rxrat[175]
        + rxrat[176]
        + rxrat[177]
    )
    loss[65] = zero
    # TERPNRO2 (jax_idx=66; hrprodloss.F L887, L888)
    prod[66] = rxrat[174]
    loss[66] = (
        rxrat[285]
        + rxrat[286]
        + rxrat[287]
        + rxrat[288]
    )
    # APIN (jax_idx=67; hrprodloss.F L893, L894)
    prod[67] = zero
    loss[67] = (
        rxrat[175]
        + rxrat[176]
        + rxrat[177]
        + rxrat[178]
    )
    # BENZENE (jax_idx=68; hrprodloss.F L899, L900)
    prod[68] = zero
    loss[68] = rxrat[179]
    # CRES (jax_idx=69; hrprodloss.F L902, L910)
    prod[69] = (
        5.3000e-01 * rxrat[179]
        + 1.8000e-01 * rxrat[184]
        + 1.5500e-01 * rxrat[189]
        + 1.5500e-01 * rxrat[190]
        + rxrat[198]
        + 1.8000e-01 * rxrat[249]
        + 1.5500e-01 * rxrat[250]
        + 1.5500e-01 * rxrat[251]
    )
    loss[69] = (
        rxrat[195]
        + rxrat[196]
    )
    # BZO2 (jax_idx=70; hrprodloss.F L913, L914)
    prod[70] = 3.5200e-01 * rxrat[179]
    loss[70] = (
        rxrat[180]
        + rxrat[181]
        + rxrat[182]
        + rxrat[183]
    )
    # OPEN (jax_idx=71; hrprodloss.F L919, L934)
    prod[71] = (
        1.1800e-01 * rxrat[179]
        + 9.1800e-01 * rxrat[180]
        + rxrat[181]
        + rxrat[183]
        + 1.0000e-01 * rxrat[184]
        + 6.6000e-01 * rxrat[185]
        + 7.7000e-01 * rxrat[186]
        + 7.7000e-01 * rxrat[188]
        + 3.0000e-01 * rxrat[191]
        + 3.5000e-01 * rxrat[193]
        + 3.5000e-01 * rxrat[194]
        + 2.5000e-02 * rxrat[195]
        + rxrat[201]
        + 2.5000e-01 * rxrat[205]
        + 1.0000e-01 * rxrat[249]
    )
    loss[71] = (
        rxrat[206]
        + rxrat[207]
        + rxrat[208]
        + rxrat[209]
    )
    # BENZRO2 (jax_idx=72; hrprodloss.F L939, L940)
    prod[72] = rxrat[179]
    loss[72] = (
        rxrat[262]
        + rxrat[263]
    )
    # TOL (jax_idx=73; hrprodloss.F L943, L944)
    prod[73] = zero
    loss[73] = (
        rxrat[184]
        + rxrat[249]
    )
    # TO2 (jax_idx=74; hrprodloss.F L947, L949)
    prod[74] = (
        6.5000e-01 * rxrat[184]
        + 6.5000e-01 * rxrat[249]
    )
    loss[74] = (
        rxrat[185]
        + rxrat[186]
        + rxrat[187]
        + rxrat[188]
    )
    # TOLRO2 (jax_idx=75; hrprodloss.F L954, L956)
    prod[75] = (
        rxrat[184]
        + rxrat[249]
    )
    loss[75] = (
        rxrat[258]
        + rxrat[259]
    )
    # XOPN (jax_idx=76; hrprodloss.F L959, L969)
    prod[76] = (
        2.0000e-01 * rxrat[185]
        + 2.3000e-01 * rxrat[186]
        + 2.3000e-01 * rxrat[188]
        + 2.4400e-01 * rxrat[189]
        + 2.4400e-01 * rxrat[190]
        + 5.6000e-01 * rxrat[191]
        + 6.5000e-01 * rxrat[193]
        + 6.5000e-01 * rxrat[194]
        + 2.4400e-01 * rxrat[250]
        + 2.4400e-01 * rxrat[251]
    )
    loss[76] = (
        rxrat[202]
        + rxrat[203]
        + rxrat[204]
        + rxrat[205]
    )
    # XYLMN (jax_idx=77; hrprodloss.F L974, L975)
    prod[77] = zero
    loss[77] = (
        rxrat[189]
        + rxrat[250]
    )
    # XLO2 (jax_idx=78; hrprodloss.F L978, L982)
    prod[78] = (
        5.4400e-01 * rxrat[189]
        + 5.4400e-01 * rxrat[190]
        + 5.4400e-01 * rxrat[250]
        + 5.4400e-01 * rxrat[251]
    )
    loss[78] = (
        rxrat[191]
        + rxrat[192]
        + rxrat[193]
        + rxrat[194]
    )
    # XYLRO2 (jax_idx=79; hrprodloss.F L987, L989)
    prod[79] = (
        rxrat[189]
        + rxrat[250]
    )
    loss[79] = (
        rxrat[260]
        + rxrat[261]
    )
    # NAPH (jax_idx=80; hrprodloss.F L992, L993)
    prod[80] = zero
    loss[80] = (
        rxrat[190]
        + rxrat[251]
    )
    # PAHRO2 (jax_idx=81; hrprodloss.F L996, L998)
    prod[81] = (
        rxrat[190]
        + rxrat[251]
    )
    loss[81] = (
        rxrat[267]
        + rxrat[268]
    )
    # CRO (jax_idx=82; hrprodloss.F L1001, L1007)
    prod[82] = (
        2.0000e-01 * rxrat[195]
        + 3.0000e-01 * rxrat[196]
        + 5.0000e-01 * rxrat[199]
        + 5.0000e-01 * rxrat[200]
        + 5.0000e-01 * rxrat[210]
        + rxrat[211]
    )
    loss[82] = (
        rxrat[197]
        + rxrat[198]
    )
    # CAT1 (jax_idx=83; hrprodloss.F L1010, L1011)
    prod[83] = 7.3200e-01 * rxrat[195]
    loss[83] = (
        rxrat[210]
        + rxrat[211]
    )
    # CRON (jax_idx=84; hrprodloss.F L1014, L1015)
    prod[84] = rxrat[197]
    loss[84] = (
        rxrat[199]
        + rxrat[200]
        + rxrat[201]
    )
    # OPAN (jax_idx=85; hrprodloss.F L1019, L1020)
    prod[85] = rxrat[213]
    loss[85] = (
        rxrat[214]
        + rxrat[218]
    )
    # ECH4 (jax_idx=86; hrprodloss.F L1023, L1024)
    prod[86] = zero
    loss[86] = rxrat[220]
    # CL2 (jax_idx=87; hrprodloss.F L1026, L1027)
    prod[87] = 3.0000e-01 * rxrat[229]
    loss[87] = rxrat[226]
    # CL (jax_idx=88; hrprodloss.F L1029, L1039)
    prod[88] = (
        2.0000e+00 * rxrat[226]
        + rxrat[227]
        + 1.4000e+00 * rxrat[229]
        + rxrat[230]
        + rxrat[232]
        + rxrat[233]
        + rxrat[234]
        + rxrat[248]
        + rxrat[252]
        + rxrat[255]
    )
    loss[88] = (
        rxrat[228]
        + rxrat[235]
        + rxrat[236]
        + rxrat[237]
        + rxrat[238]
        + rxrat[239]
        + rxrat[240]
        + rxrat[241]
        + rxrat[242]
        + rxrat[243]
        + rxrat[244]
        + rxrat[245]
        + rxrat[246]
        + rxrat[247]
        + rxrat[249]
        + rxrat[250]
        + rxrat[251]
        + rxrat[349]
    )
    # HOCL (jax_idx=89; hrprodloss.F L1058, L1061)
    prod[89] = (
        rxrat[231]
        + rxrat[256]
        + rxrat[257]
    )
    loss[89] = rxrat[227]
    # CLO (jax_idx=90; hrprodloss.F L1063, L1066)
    prod[90] = (
        rxrat[228]
        + rxrat[254]
        + 5.5000e-01 * rxrat[349]
    )
    loss[90] = (
        2.0000e+00 * rxrat[229]
        + rxrat[230]
        + rxrat[231]
        + rxrat[232]
        + rxrat[253]
    )
    # FMCL (jax_idx=91; hrprodloss.F L1072, L1076)
    prod[91] = (
        rxrat[239]
        + rxrat[240]
        + 7.0000e-01 * rxrat[241]
        + rxrat[242]
    )
    loss[91] = (
        rxrat[233]
        + rxrat[234]
    )
    # HCL (jax_idx=92; hrprodloss.F L1079, L1093)
    prod[92] = (
        rxrat[235]
        + rxrat[236]
        + rxrat[237]
        + rxrat[238]
        + 3.0000e-01 * rxrat[241]
        + rxrat[243]
        + rxrat[244]
        + rxrat[245]
        + rxrat[246]
        + rxrat[247]
        + rxrat[249]
        + rxrat[250]
        + rxrat[251]
        + 4.5000e-01 * rxrat[349]
    )
    loss[92] = rxrat[248]
    # CLNO2 (jax_idx=93; hrprodloss.F L1095, L1098)
    prod[93] = (
        rxrat[275]
        + rxrat[276]
        + rxrat[277]
    )
    loss[93] = rxrat[252]
    # CLNO3 (jax_idx=94; hrprodloss.F L1100, L1101)
    prod[94] = rxrat[253]
    loss[94] = (
        rxrat[254]
        + rxrat[255]
        + rxrat[256]
        + rxrat[257]
    )
    # SVAVB2 (jax_idx=95; hrprodloss.F L1106, L1111)
    prod[95] = (
        1.6000e-02 * rxrat[258]
        + 1.5000e-02 * rxrat[260]
        + 3.4000e-02 * rxrat[262]
        + 2.8000e-02 * rxrat[267]
        + 6.0000e-03 * rxrat[269]
    )
    loss[95] = zero
    # SVAVB3 (jax_idx=96; hrprodloss.F L1113, L1117)
    prod[96] = (
        5.1000e-02 * rxrat[258]
        + 2.3000e-02 * rxrat[260]
        + 2.2500e-01 * rxrat[267]
        + 5.2000e-02 * rxrat[269]
    )
    loss[96] = zero
    # SVAVB4 (jax_idx=97; hrprodloss.F L1119, L1124)
    prod[97] = (
        4.7000e-02 * rxrat[258]
        + 6.0000e-02 * rxrat[260]
        + 3.9200e-01 * rxrat[262]
        + 1.9100e-01 * rxrat[267]
        + 8.1000e-02 * rxrat[269]
    )
    loss[97] = zero
    # SVAVB1 (jax_idx=98; hrprodloss.F L1126, L1130)
    prod[98] = (
        1.4000e-01 * rxrat[259]
        + 1.9300e-01 * rxrat[261]
        + 1.4600e-01 * rxrat[263]
        + 4.7300e-01 * rxrat[268]
    )
    loss[98] = zero
    # SESQ (jax_idx=99; hrprodloss.F L1132, L1133)
    prod[99] = zero
    loss[99] = (
        rxrat[264]
        + rxrat[265]
        + rxrat[266]
    )
    # SESQRXN (jax_idx=100; hrprodloss.F L1137, L1140)
    prod[100] = (
        rxrat[264]
        + rxrat[265]
        + rxrat[266]
    )
    loss[100] = zero
    # SOAALK (jax_idx=101; hrprodloss.F L1142, L1143)
    prod[101] = zero
    loss[101] = rxrat[269]
    # H2NO3PIJ (jax_idx=102; hrprodloss.F L1145, L1146)
    prod[102] = rxrat[271]
    loss[102] = (
        rxrat[273]
        + rxrat[275]
        + rxrat[276]
    )
    # H2NO3PK (jax_idx=103; hrprodloss.F L1150, L1151)
    prod[103] = rxrat[272]
    loss[103] = (
        rxrat[274]
        + rxrat[277]
    )
    # ACLI (jax_idx=104; hrprodloss.F L1154, L1155)
    prod[104] = zero
    loss[104] = rxrat[275]
    # ACLJ (jax_idx=105; hrprodloss.F L1157, L1158)
    prod[105] = zero
    loss[105] = rxrat[276]
    # ACLK (jax_idx=106; hrprodloss.F L1160, L1161)
    prod[106] = zero
    loss[106] = rxrat[277]
    # IEPOXP (jax_idx=107; hrprodloss.F L1163, L1164)
    prod[107] = rxrat[280]
    loss[107] = (
        rxrat[281]
        + rxrat[282]
    )
    # ASO4J (jax_idx=108; hrprodloss.F L1167, L1174)
    prod[108] = (
        rxrat[352]
        + rxrat[353]
        + rxrat[354]
        + rxrat[355]
        + rxrat[356]
        + rxrat[357]
        + rxrat[359]
    )
    loss[108] = rxrat[281]
    # AISO3J (jax_idx=109; hrprodloss.F L1176, L1178)
    prod[109] = (
        rxrat[281]
        + rxrat[282]
    )
    loss[109] = zero
    # AGLYJ (jax_idx=110; hrprodloss.F L1180, L1182)
    prod[110] = (
        rxrat[283]
        + rxrat[284]
    )
    loss[110] = zero
    # MTNO3 (jax_idx=111; hrprodloss.F L1184, L1188)
    prod[111] = (
        6.8800e-01 * rxrat[285]
        + rxrat[286]
        + 4.2200e-01 * rxrat[287]
        + 7.1100e-01 * rxrat[288]
    )
    loss[111] = (
        6.3000e-01 * rxrat[289]
        + 7.6000e-01 * rxrat[290]
        + rxrat[291]
    )
    # AMTNO3J (jax_idx=112; hrprodloss.F L1192, L1193)
    prod[112] = zero
    loss[112] = rxrat[292]
    # AMTHYDJ (jax_idx=113; hrprodloss.F L1195, L1196)
    prod[113] = rxrat[292]
    loss[113] = zero
    # AAVB2J (jax_idx=114; hrprodloss.F L1198, L1199)
    prod[114] = zero
    loss[114] = rxrat[293]
    # AOLGAJ (jax_idx=115; hrprodloss.F L1201, L1204)
    prod[115] = (
        9.0700e-01 * rxrat[293]
        + 9.2500e-01 * rxrat[294]
        + 9.4300e-01 * rxrat[295]
    )
    loss[115] = zero
    # AAVB3J (jax_idx=116; hrprodloss.F L1206, L1207)
    prod[116] = zero
    loss[116] = rxrat[294]
    # AAVB4J (jax_idx=117; hrprodloss.F L1209, L1210)
    prod[117] = zero
    loss[117] = rxrat[295]
    # AISO1J (jax_idx=118; hrprodloss.F L1212, L1213)
    prod[118] = zero
    loss[118] = rxrat[296]
    # AOLGBJ (jax_idx=119; hrprodloss.F L1215, L1218)
    prod[119] = (
        5.0000e-01 * rxrat[296]
        + 5.0000e-01 * rxrat[297]
        + 1.5000e+00 * rxrat[298]
    )
    loss[119] = zero
    # AISO2J (jax_idx=120; hrprodloss.F L1220, L1221)
    prod[120] = zero
    loss[120] = rxrat[297]
    # ASQTJ (jax_idx=121; hrprodloss.F L1223, L1224)
    prod[121] = zero
    loss[121] = rxrat[298]
    # APOCI (jax_idx=122; hrprodloss.F L1226, L1227)
    prod[122] = zero
    loss[122] = zero
    # APNCOMI (jax_idx=123; hrprodloss.F L1229, L1230)
    prod[123] = 1.2500e+00 * rxrat[299]
    loss[123] = rxrat[300]
    # APOCJ (jax_idx=124; hrprodloss.F L1232, L1233)
    prod[124] = zero
    loss[124] = zero
    # APNCOMJ (jax_idx=125; hrprodloss.F L1235, L1236)
    prod[125] = 1.2500e+00 * rxrat[301]
    loss[125] = rxrat[302]
    # PCVOC (jax_idx=126; hrprodloss.F L1238, L1239)
    prod[126] = zero
    loss[126] = rxrat[303]
    # PCSOARXN (jax_idx=127; hrprodloss.F L1241, L1242)
    prod[127] = rxrat[303]
    loss[127] = zero
    # VLVPO1 (jax_idx=128; hrprodloss.F L1244, L1248)
    prod[128] = (
        3.0030e-01 * rxrat[305]
        + 3.8560e-01 * rxrat[306]
        + 2.1810e-01 * rxrat[307]
        + 2.4120e-01 * rxrat[308]
    )
    loss[128] = 5.1430e-01 * rxrat[304]
    # VSVPO1 (jax_idx=129; hrprodloss.F L1250, L1254)
    prod[129] = (
        6.2000e-03 * rxrat[304]
        + 9.5000e-02 * rxrat[306]
        + 3.0630e-01 * rxrat[307]
        + 2.0890e-01 * rxrat[308]
    )
    loss[129] = 7.1380e-01 * rxrat[305]
    # VSVPO2 (jax_idx=130; hrprodloss.F L1256, L1260)
    prod[130] = (
        2.5000e-03 * rxrat[304]
        + 4.1000e-03 * rxrat[305]
        + 1.5300e-02 * rxrat[307]
        + 3.0000e-01 * rxrat[308]
    )
    loss[130] = 8.6270e-01 * rxrat[306]
    # VSVPO3 (jax_idx=131; hrprodloss.F L1262, L1265)
    prod[131] = (
        2.6000e-03 * rxrat[304]
        + 3.5000e-03 * rxrat[305]
        + 5.0000e-04 * rxrat[306]
    )
    loss[131] = 8.9570e-01 * rxrat[307]
    # VIVPO1 (jax_idx=132; hrprodloss.F L1267, L1268)
    prod[132] = 2.3000e-03 * rxrat[304]
    loss[132] = rxrat[308]
    # VLVOO1 (jax_idx=133; hrprodloss.F L1270, L1279)
    prod[133] = (
        2.9440e-01 * rxrat[304]
        + 2.2390e-01 * rxrat[305]
        + 2.0510e-01 * rxrat[306]
        + 1.8930e-01 * rxrat[307]
        + 2.0280e-01 * rxrat[308]
        + 2.8580e-01 * rxrat[310]
        + 3.3030e-01 * rxrat[311]
        + 3.4440e-01 * rxrat[312]
        + 3.8860e-01 * rxrat[313]
    )
    loss[133] = 3.3360e-01 * rxrat[309]
    # VLVOO2 (jax_idx=134; hrprodloss.F L1281, L1290)
    prod[134] = (
        2.0210e-01 * rxrat[304]
        + 1.8200e-01 * rxrat[305]
        + 1.7640e-01 * rxrat[306]
        + 1.6680e-01 * rxrat[307]
        + 4.7100e-02 * rxrat[308]
        + 1.4300e-02 * rxrat[309]
        + 2.2720e-01 * rxrat[311]
        + 2.7490e-01 * rxrat[312]
        + 2.4210e-01 * rxrat[313]
    )
    loss[134] = 6.0690e-01 * rxrat[310]
    # VSVOO2 (jax_idx=135; hrprodloss.F L1292, L1297)
    prod[135] = (
        1.9000e-03 * rxrat[304]
        + 1.2390e-01 * rxrat[309]
        + 1.0270e-01 * rxrat[310]
        + 7.0200e-02 * rxrat[311]
        + 3.8500e-02 * rxrat[313]
    )
    loss[135] = 7.4230e-01 * rxrat[312]
    # VSVOO3 (jax_idx=136; hrprodloss.F L1299, L1304)
    prod[136] = (
        2.3000e-03 * rxrat[304]
        + 1.8310e-01 * rxrat[309]
        + 2.0450e-01 * rxrat[310]
        + 1.1160e-01 * rxrat[311]
        + 7.3900e-02 * rxrat[312]
    )
    loss[136] = 7.3330e-01 * rxrat[313]
    # VSVOO1 (jax_idx=137; hrprodloss.F L1306, L1310)
    prod[137] = (
        1.2300e-02 * rxrat[309]
        + 1.3900e-02 * rxrat[310]
        + 4.9100e-02 * rxrat[312]
        + 6.4000e-02 * rxrat[313]
    )
    loss[137] = 7.3930e-01 * rxrat[311]
    # FORM_PRIMARY (jax_idx=138; hrprodloss.F L1312, L1313)
    prod[138] = zero
    loss[138] = (
        rxrat[314]
        + rxrat[315]
        + rxrat[316]
        + rxrat[317]
        + rxrat[318]
        + rxrat[319]
    )
    # ALD2_PRIMARY (jax_idx=139; hrprodloss.F L1320, L1321)
    prod[139] = zero
    loss[139] = (
        rxrat[320]
        + rxrat[321]
        + rxrat[322]
        + rxrat[323]
        + rxrat[324]
    )
    # BUTADIENE13 (jax_idx=140; hrprodloss.F L1327, L1328)
    prod[140] = zero
    loss[140] = (
        rxrat[325]
        + rxrat[326]
        + rxrat[327]
        + rxrat[328]
    )
    # ACROLEIN (jax_idx=141; hrprodloss.F L1333, L1337)
    prod[141] = (
        5.8000e-01 * rxrat[325]
        + 5.2000e-01 * rxrat[326]
        + 4.5000e-02 * rxrat[327]
        + 5.8000e-01 * rxrat[328]
    )
    loss[141] = (
        rxrat[334]
        + rxrat[335]
        + rxrat[336]
        + rxrat[337]
        + rxrat[338]
    )
    # ACRO_PRIMARY (jax_idx=142; hrprodloss.F L1343, L1344)
    prod[142] = zero
    loss[142] = (
        rxrat[329]
        + rxrat[330]
        + rxrat[331]
        + rxrat[332]
        + rxrat[333]
    )
    # TOLU (jax_idx=143; hrprodloss.F L1350, L1351)
    prod[143] = zero
    loss[143] = (
        rxrat[339]
        + rxrat[340]
    )
    # HG (jax_idx=144; hrprodloss.F L1354, L1355)
    prod[144] = zero
    loss[144] = (
        rxrat[341]
        + rxrat[342]
        + rxrat[343]
        + rxrat[344]
        + 5.0000e-01 * rxrat[345]
    )
    # HGIIAER (jax_idx=145; hrprodloss.F L1361, L1363)
    prod[145] = (
        5.0000e-01 * rxrat[341]
        + 5.0000e-01 * rxrat[344]
    )
    loss[145] = zero
    # HGIIGAS (jax_idx=146; hrprodloss.F L1365, L1370)
    prod[146] = (
        5.0000e-01 * rxrat[341]
        + rxrat[342]
        + rxrat[343]
        + 5.0000e-01 * rxrat[344]
        + 5.0000e-01 * rxrat[345]
    )
    loss[146] = zero
    # DMS (jax_idx=147; hrprodloss.F L1372, L1373)
    prod[147] = zero
    loss[147] = (
        rxrat[346]
        + rxrat[347]
        + rxrat[348]
        + rxrat[349]
    )
    # MSA (jax_idx=148; hrprodloss.F L1378, L1380)
    prod[148] = (
        2.5000e-01 * rxrat[347]
        + 1.4000e-01 * rxrat[349]
    )
    loss[148] = zero
    # ANO3I (jax_idx=149; hrprodloss.F L1382, L1383)
    prod[149] = zero
    loss[149] = rxrat[350]
    # ANO3J (jax_idx=150; hrprodloss.F L1385, L1386)
    prod[150] = rxrat[359]
    loss[150] = rxrat[351]
    # SO4HRXN (jax_idx=151; hrprodloss.F L1388, L1395)
    prod[151] = (
        rxrat[352]
        + rxrat[353]
        + rxrat[354]
        + rxrat[355]
        + rxrat[356]
        + rxrat[357]
        + rxrat[359]
    )
    loss[151] = zero
    # AFEJ (jax_idx=152; hrprodloss.F L1397, L1398)
    prod[152] = zero
    loss[152] = zero
    # AMNJ (jax_idx=153; hrprodloss.F L1400, L1401)
    prod[153] = zero
    loss[153] = zero
    # AHMSJ (jax_idx=154; hrprodloss.F L1403, L1404)
    prod[154] = rxrat[358]
    loss[154] = (
        rxrat[360]
        + rxrat[361]
    )
    # PNEG(PAR) (hrprodloss.F L1407)
    pneg_par = (
        2.5000e+00 * rxrat[128]
        + 2.7000e+00 * rxrat[133]
        + 7.3000e-01 * rxrat[142]
        + 7.9000e-01 * rxrat[143]
        + rxrat[144]
        + 1.2600e-01 * rxrat[224]
        + rxrat[240]
    )
    return prod, loss, pneg_par
