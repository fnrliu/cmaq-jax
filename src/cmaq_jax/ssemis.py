"""Differentiable JAX port of CMAQ v6.0 sea-spray aerosol emissions (``SSEMIS.F``).

Implements CMAQ's open-ocean + surf-zone sea-spray aerosol parameterization
(Gong 2003; Zhang et al. 2005; Lewis & Schwartz 2006; Clarke et al. 2006;
Jaegle et al. 2011; Ovadnevaite et al. 2014) matching untouched
``external/CMAQ/CCTM/src/emis/emis/SSEMIS.F`` and
``external/CMAQ/CCTM/src/aero/aero7/AERO_DATA.F`` (``sea_spc``).

Key conventions:
  - Emits exclusively into accumulation mode (``J``, index ``1``) via
    ``FINE_SEASPRAY`` and coarse mode (``K``, index ``2``) via
    ``COARSE_SEASPRAY`` (Aitken mode ``I`` = 0).
  - Returns layer-1 volume-normalized emission tendencies ready to be added
    directly into ``Met3D.aero_emis`` (layer 0):
      * ``mass_j`` / ``mass_k``: ``[ug m^-3 s^-1]``
      * ``num``: ``[# m^-3 s^-1]``
      * ``srf``: ``[m^2 m^-3 s^-1]`` (dry surface area after subtracting H2O)
  - Zero emissions and zero gradients over non-ocean cells
    (``ofrac + sfrac <= 0``).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import erf as jax_erf

from .aero_data import AeroTable
from .state import AeroState

# Exact CMAQ v6.0 constants from const_mod.f90 and ASX_DATA_MOD.F
_PI: float = 3.14159265
_F6PI: float = 6.0 / _PI
_STDTEMP: float = 273.15
_MWAIR: float = 28.9628
_MWWAT: float = 18.0153
_EPSWATER: float = _MWWAT / _MWAIR
_VP0: float = 611.29
_SVP2: float = 17.67
_SVP3: float = 29.65

# Exact CMAQ v6.0 AERO_DATA.F L594-595 constants
SEASPRAY_DENS_J: float = 2162.7  # [kg m^-3]
SEASPRAY_DENS_K: float = 2162.7  # [kg m^-3]
SPECIFIC_VOL_H2O: float = 0.001  # [m^3 kg^-1]

# Exact CMAQ v6.0 SSEMIS.F L642-656 & L822 constants
_ONE3: float = 1.0 / 3.0
_TWO3: float = 2.0 / 3.0
_A0: float = 1.0 / 3.70
_A80: float = 3.7 / 1.82
_DPMAX: float = 20.0e-6  # [m]
_WCAP_COEFF: float = 3.84e-6  # Eq. 5, Clarke et al. (2006)

# Polynomial coefficients from Zhang et al. (2005) Eq. 1 (SSEMIS.F L254)
_X_COEFF: tuple[float, ...] = (3.1657, -19.079, 55.72, -83.998, 63.436, -19.248)

# Exact CMAQ v6.0 AERO_DATA.F L564-584 sea_spc speciation for CB6r5-AE7 active species
# Fine (J-mode, index 1): ASO4J, ACLJ, ANAJ, ACAJ, AMGJ, AKJ, ASEASTJ, AH2OJ
SSEMIS_FINE_NAMES: tuple[str, ...] = (
    "ASO4", "ACL", "ANA", "ACA", "AMG", "AK", "ASEAST", "AH2O",
)
SSEMIS_FINE_DRY_FRAC: tuple[float, ...] = (
    0.07760, 0.55380, 0.30860, 0.01180, 0.03680, 0.01140, 1.00000,
)  # excludes AH2O (water fraction = 1 - XSW); ASEAST is a tracer (is_tracer=True)

# Coarse (K-mode, index 2): ASO4K, ACLK, ASEACAT, AH2OK
SSEMIS_COARSE_NAMES: tuple[str, ...] = (
    "ASO4", "ACL", "ASEACAT", "AH2O",
)
SSEMIS_COARSE_DRY_FRAC: tuple[float, ...] = (
    0.07760, 0.55380, 0.36860,
)  # excludes AH2O (water fraction = 1 - XSW)

# Exact 136-point RH lookup tables from SSEMIS.F L94-249 (THETA = 8, Gong 2003)
# Indices 0..45 correspond to RH = 0.45..0.90 (step 0.01);
# Indices 46..135 correspond to RH = 0.901..0.990 (step 0.001).
_DGNJ_TABLE = (
    0.0913, 0.0917, 0.0921, 0.0925, 0.0929, 0.0933, 0.0938, 0.0942,
    0.0946, 0.0951, 0.0956, 0.0961, 0.0967, 0.0972, 0.0977, 0.0984,
    0.0990, 0.0996, 0.1002, 0.1010, 0.1017, 0.1024, 0.1032, 0.1040,
    0.1048, 0.1058, 0.1067, 0.1077, 0.1087, 0.1098, 0.1110, 0.1123,
    0.1136, 0.1150, 0.1165, 0.1181, 0.1198, 0.1217, 0.1237, 0.1259,
    0.1283, 0.1309, 0.1338, 0.1371, 0.1407, 0.1448, 0.1453, 0.1457,
    0.1462, 0.1466, 0.1471, 0.1476, 0.1481, 0.1486, 0.1491, 0.1496,
    0.1501, 0.1506, 0.1511, 0.1517, 0.1522, 0.1528, 0.1533, 0.1539,
    0.1545, 0.1551, 0.1557, 0.1563, 0.1570, 0.1576, 0.1582, 0.1589,
    0.1596, 0.1603, 0.1610, 0.1617, 0.1624, 0.1631, 0.1639, 0.1647,
    0.1655, 0.1663, 0.1671, 0.1679, 0.1688, 0.1697, 0.1706, 0.1715,
    0.1724, 0.1734, 0.1744, 0.1754, 0.1764, 0.1775, 0.1786, 0.1797,
    0.1809, 0.1821, 0.1833, 0.1845, 0.1858, 0.1872, 0.1885, 0.1899,
    0.1914, 0.1929, 0.1945, 0.1961, 0.1978, 0.1995, 0.2013, 0.2032,
    0.2052, 0.2072, 0.2093, 0.2115, 0.2138, 0.2162, 0.2188, 0.2214,
    0.2243, 0.2272, 0.2304, 0.2336, 0.2371, 0.2409, 0.2449, 0.2492,
    0.2538, 0.2587, 0.2641, 0.2702, 0.2765, 0.2837, 0.2918, 0.3009,
)

_DGNK_TABLE = (
    1.7786, 1.8180, 1.8254, 1.8330, 1.8408, 1.8489, 1.8891, 1.8979,
    1.9069, 1.9163, 1.9259, 1.9673, 1.9778, 1.9887, 2.0000, 2.0425,
    2.0549, 2.0677, 2.0812, 2.1252, 2.1400, 2.1554, 2.2009, 2.2180,
    2.2359, 2.2833, 2.3034, 2.3244, 2.3746, 2.3983, 2.4504, 2.4773,
    2.5319, 2.5627, 2.6207, 2.6563, 2.7187, 2.7831, 2.8286, 2.9000,
    2.9750, 3.0545, 3.1395, 3.2312, 3.3313, 3.4419, 3.4524, 3.4631,
    3.4855, 3.4965, 3.5077, 3.5190, 3.5305, 3.5422, 3.5540, 3.5760,
    3.5882, 3.6007, 3.6133, 3.6262, 3.6392, 3.6607, 3.6742, 3.6879,
    3.7019, 3.7161, 3.7306, 3.7517, 3.7667, 3.7820, 3.7976, 3.8134,
    3.8296, 3.8506, 3.8674, 3.8845, 3.9019, 3.9197, 3.9405, 3.9591,
    3.9781, 3.9974, 4.0172, 4.0380, 4.0587, 4.0798, 4.1015, 4.1221,
    4.1448, 4.1680, 4.1918, 4.2126, 4.2375, 4.2632, 4.2895, 4.3108,
    4.3385, 4.3671, 4.3964, 4.4185, 4.4495, 4.4816, 4.5040, 4.5381,
    4.5732, 4.5965, 4.6340, 4.6728, 4.6974, 4.7390, 4.7640, 4.8087,
    4.8552, 4.8827, 4.9330, 4.9618, 5.0166, 5.0472, 5.1071, 5.1403,
    5.2062, 5.2426, 5.3158, 5.3566, 5.3985, 5.4852, 5.5338, 5.5844,
    5.6378, 5.6944, 5.7547, 5.8867, 5.8898, 5.9665, 6.0510, 6.1446,
)

_SIGJ_TABLE = (
    2.1420, 2.1442, 2.1442, 2.1442, 2.1442, 2.1442, 2.1464, 2.1464,
    2.1464, 2.1464, 2.1464, 2.1485, 2.1485, 2.1485, 2.1485, 2.1506,
    2.1506, 2.1506, 2.1506, 2.1526, 2.1526, 2.1526, 2.1545, 2.1545,
    2.1545, 2.1564, 2.1564, 2.1564, 2.1582, 2.1582, 2.1599, 2.1599,
    2.1616, 2.1616, 2.1632, 2.1632, 2.1647, 2.1661, 2.1661, 2.1674,
    2.1687, 2.1698, 2.1709, 2.1719, 2.1727, 2.1735, 2.1735, 2.1735,
    2.1742, 2.1742, 2.1742, 2.1742, 2.1742, 2.1742, 2.1742, 2.1747,
    2.1747, 2.1747, 2.1747, 2.1747, 2.1747, 2.1752, 2.1752, 2.1752,
    2.1752, 2.1752, 2.1752, 2.1756, 2.1756, 2.1756, 2.1756, 2.1756,
    2.1756, 2.1758, 2.1758, 2.1758, 2.1758, 2.1758, 2.1760, 2.1760,
    2.1760, 2.1760, 2.1760, 2.1760, 2.1760, 2.1760, 2.1760, 2.1759,
    2.1759, 2.1759, 2.1759, 2.1757, 2.1757, 2.1757, 2.1757, 2.1754,
    2.1754, 2.1754, 2.1754, 2.1750, 2.1750, 2.1750, 2.1745, 2.1745,
    2.1745, 2.1739, 2.1739, 2.1739, 2.1731, 2.1731, 2.1723, 2.1723,
    2.1723, 2.1713, 2.1713, 2.1703, 2.1703, 2.1691, 2.1691, 2.1679,
    2.1679, 2.1665, 2.1665, 2.1651, 2.1636, 2.1636, 2.1619, 2.1602,
    2.1584, 2.1566, 2.1546, 2.1546, 2.1506, 2.1484, 2.1462, 2.1440,
)

_SIGK_TABLE = (
    2.1083, 2.0900, 2.0900, 2.0900, 2.0900, 2.0900, 2.0725, 2.0725,
    2.0725, 2.0725, 2.0725, 2.0558, 2.0558, 2.0558, 2.0558, 2.0399,
    2.0399, 2.0399, 2.0399, 2.0248, 2.0248, 2.0248, 2.0103, 2.0103,
    2.0103, 1.9967, 1.9967, 1.9967, 1.9836, 1.9836, 1.9713, 1.9713,
    1.9597, 1.9597, 1.9487, 1.9487, 1.9384, 1.9288, 1.9288, 1.9198,
    1.9114, 1.9036, 1.8965, 1.8901, 1.8843, 1.8791, 1.8791, 1.8791,
    1.8746, 1.8746, 1.8746, 1.8746, 1.8746, 1.8746, 1.8746, 1.8708,
    1.8708, 1.8708, 1.8708, 1.8708, 1.8708, 1.8676, 1.8676, 1.8676,
    1.8676, 1.8676, 1.8676, 1.8652, 1.8652, 1.8652, 1.8652, 1.8652,
    1.8652, 1.8635, 1.8635, 1.8635, 1.8635, 1.8635, 1.8625, 1.8625,
    1.8625, 1.8625, 1.8625, 1.8622, 1.8622, 1.8622, 1.8622, 1.8628,
    1.8628, 1.8628, 1.8628, 1.8642, 1.8642, 1.8642, 1.8642, 1.8664,
    1.8664, 1.8664, 1.8664, 1.8696, 1.8696, 1.8696, 1.8737, 1.8737,
    1.8737, 1.8788, 1.8788, 1.8788, 1.8850, 1.8850, 1.8923, 1.8923,
    1.8923, 1.9009, 1.9009, 1.9108, 1.9108, 1.9221, 1.9221, 1.9351,
    1.9351, 1.9497, 1.9497, 1.9662, 1.9849, 1.9849, 2.0058, 2.0295,
    2.0560, 2.0859, 2.1197, 2.1197, 2.2014, 2.2510, 2.3080, 2.3740,
)

_FNJ_TABLE = (
    1249.0821, 1248.2831, 1248.2831, 1248.2831, 1248.2831, 1248.2831,
    1247.4863, 1247.4863, 1247.4863, 1247.4863, 1247.4863, 1246.6948,
    1246.6948, 1246.6948, 1246.6948, 1245.9114, 1245.9114, 1245.9114,
    1245.9114, 1245.1389, 1245.1389, 1245.1389, 1244.3799, 1244.3799,
    1244.3799, 1243.6370, 1243.6370, 1243.6370, 1242.9115, 1242.9115,
    1242.2081, 1242.2081, 1241.5281, 1241.5281, 1240.8739, 1240.8739,
    1240.2476, 1239.6513, 1239.6513, 1239.0872, 1238.5571, 1238.0628,
    1237.6062, 1237.1869, 1236.8099, 1236.4749, 1236.4749, 1236.4749,
    1236.1833, 1236.1833, 1236.1833, 1236.1833, 1236.1833, 1236.1833,
    1236.1833, 1235.9361, 1235.9361, 1235.9361, 1235.9361, 1235.9361,
    1235.9361, 1235.7343, 1235.7343, 1235.7343, 1235.7343, 1235.7343,
    1235.7343, 1235.5787, 1235.5787, 1235.5786, 1235.5786, 1235.5786,
    1235.5786, 1235.4698, 1235.4698, 1235.4698, 1235.4698, 1235.4698,
    1235.4082, 1235.4082, 1235.4082, 1235.4082, 1235.4082, 1235.3941,
    1235.3941, 1235.3941, 1235.3941, 1235.4277, 1235.4277, 1235.4277,
    1235.4277, 1235.5087, 1235.5087, 1235.5087, 1235.5087, 1235.6351,
    1235.6351, 1235.6351, 1235.6351, 1235.8099, 1235.8099, 1235.8099,
    1236.0306, 1236.0306, 1236.0306, 1236.2963, 1236.2963, 1236.2963,
    1236.6058, 1236.6058, 1236.9575, 1236.9575, 1236.9575, 1237.3498,
    1237.3498, 1237.7807, 1237.7807, 1238.2480, 1238.2480, 1238.7491,
    1238.7491, 1239.2812, 1239.2812, 1239.8412, 1240.4256, 1240.4256,
    1241.0307, 1241.6543, 1242.2878, 1242.9282, 1243.5702, 1243.5702,
    1244.8344, 1245.4428, 1246.0247, 1246.5734,
)

_FNK_TABLE = (
    11.2976, 11.1324, 11.1324, 11.1324, 11.1324, 11.1324, 10.9787,
    10.9787, 10.9787, 10.9787, 10.9787, 10.8356, 10.8356, 10.8356,
    10.8356, 10.7024, 10.7024, 10.7024, 10.7024, 10.5785, 10.5785,
    10.5785, 10.4632, 10.4632, 10.4632, 10.3561, 10.3561, 10.3561,
    10.2565, 10.2565, 10.1641, 10.1641, 10.0786, 10.0786, 9.9994,
    9.9994, 9.9263, 9.8591, 9.8591, 9.7973, 9.7408, 9.6894, 9.6430,
    9.6011, 9.5640, 9.5315, 9.5315, 9.5315, 9.5034, 9.5034, 9.5034,
    9.5034, 9.5034, 9.5034, 9.5034, 9.4797, 9.4797, 9.4797, 9.4797,
    9.4797, 9.4797, 9.4604, 9.4604, 9.4604, 9.4604, 9.4604, 9.4604,
    9.4455, 9.4455, 9.4455, 9.4455, 9.4455, 9.4455, 9.4351, 9.4351,
    9.4351, 9.4351, 9.4351, 9.4291, 9.4291, 9.4291, 9.4291, 9.4291,
    9.4278, 9.4278, 9.4278, 9.4278, 9.4311, 9.4311, 9.4311, 9.4311,
    9.4393, 9.4393, 9.4393, 9.4393, 9.4523, 9.4523, 9.4523, 9.4523,
    9.4708, 9.4708, 9.4708, 9.4948, 9.4948, 9.4948, 9.5247, 9.5247,
    9.5247, 9.5608, 9.5608, 9.6036, 9.6036, 9.6036, 9.6536, 9.6536,
    9.7112, 9.7112, 9.7773, 9.7773, 9.8524, 9.8524, 9.9376, 9.9376,
    10.0336, 10.1418, 10.1418, 10.2634, 10.4001, 10.5533, 10.7252,
    10.9184, 10.9184, 11.3807, 11.6576, 11.9718, 12.3303,
)

_VFLUX_TABLE = (
    3.5750e-16, 3.5600e-16, 3.6036e-16, 3.6489e-16, 3.6960e-16,
    3.7449e-16, 3.7367e-16, 3.7889e-16, 3.8434e-16, 3.9002e-16,
    3.9596e-16, 3.9603e-16, 4.0243e-16, 4.0913e-16, 4.1615e-16,
    4.1720e-16, 4.2484e-16, 4.3289e-16, 4.4136e-16, 4.4371e-16,
    4.5303e-16, 4.6290e-16, 4.6656e-16, 4.7752e-16, 4.8919e-16,
    4.9453e-16, 5.0765e-16, 5.2171e-16, 5.2932e-16, 5.4535e-16,
    5.5493e-16, 5.7342e-16, 5.8547e-16, 6.0711e-16, 6.2234e-16,
    6.4805e-16, 6.6748e-16, 6.8942e-16, 7.2379e-16, 7.5245e-16,
    7.8530e-16, 8.2321e-16, 8.6731e-16, 9.1914e-16, 9.8076e-16,
    1.0551e-15, 1.0648e-15, 1.0746e-15, 1.0704e-15, 1.0806e-15,
    1.0909e-15, 1.1015e-15, 1.1124e-15, 1.1234e-15, 1.1347e-15,
    1.1310e-15, 1.1427e-15, 1.1546e-15, 1.1668e-15, 1.1793e-15,
    1.1921e-15, 1.1889e-15, 1.2021e-15, 1.2157e-15, 1.2295e-15,
    1.2437e-15, 1.2583e-15, 1.2559e-15, 1.2711e-15, 1.2866e-15,
    1.3025e-15, 1.3189e-15, 1.3357e-15, 1.3343e-15, 1.3518e-15,
    1.3699e-15, 1.3884e-15, 1.4075e-15, 1.4072e-15, 1.4272e-15,
    1.4477e-15, 1.4690e-15, 1.4909e-15, 1.4919e-15, 1.5149e-15,
    1.5387e-15, 1.5633e-15, 1.5657e-15, 1.5916e-15, 1.6185e-15,
    1.6464e-15, 1.6504e-15, 1.6799e-15, 1.7106e-15, 1.7425e-15,
    1.7487e-15, 1.7827e-15, 1.8181e-15, 1.8550e-15, 1.8640e-15,
    1.9036e-15, 1.9450e-15, 1.9566e-15, 2.0013e-15, 2.0481e-15,
    2.0629e-15, 2.1138e-15, 2.1673e-15, 2.1862e-15, 2.2448e-15,
    2.2666e-15, 2.3310e-15, 2.3993e-15, 2.4276e-15, 2.5035e-15,
    2.5366e-15, 2.6216e-15, 2.6607e-15, 2.7566e-15, 2.8033e-15,
    2.9126e-15, 2.9689e-15, 3.0950e-15, 3.1640e-15, 3.2387e-15,
    3.3973e-15, 3.4912e-15, 3.5945e-15, 3.7089e-15, 3.8366e-15,
    3.9802e-15, 4.2603e-15, 4.3308e-15, 4.5485e-15, 4.8050e-15,
    5.1124e-15,
)

# RH grid corresponding to the 136 table entries (0.45..0.90 by 0.01, 0.901..0.990 by 0.001)
_RH_GRID_TABLE: tuple[float, ...] = tuple(
    [0.45 + 0.01 * i for i in range(46)] + [0.901 + 0.001 * i for i in range(90)]
)


class SeaSprayEmis(NamedTuple):
    """Layer-1 sea-spray aerosol emission tendencies from :func:`compute_ssemis`.

    Attributes:
        mass_j: Accumulation-mode (``J``) speciated mass emission rates for
            ``SSEMIS_FINE_NAMES`` (``ASO4, ACL, ANA, ACA, AMG, AK, ASEAST, AH2O``),
            shape ``(..., 8)`` ``[ug m^-3 s^-1]``.
        mass_k: Coarse-mode (``K``) speciated mass emission rates for
            ``SSEMIS_COARSE_NAMES`` (``ASO4, ACL, ASEACAT, AH2O``),
            shape ``(..., 4)`` ``[ug m^-3 s^-1]``.
        num: Modal particle number emission rates (modes ``I=0, J, K``),
            shape ``(..., 3)`` ``[# m^-3 s^-1]``.
        srf: Modal dry surface area emission rates (modes ``I=0, J, K``),
            shape ``(..., 3)`` ``[m^2 m^-3 s^-1]``.
        factnum: 3rd-moment-to-number conversion factors (``SEA_FACTNUM``),
            shape ``(..., 3)`` ``[m^-3]``.
        factsrf: 3rd-moment-to-dry-surface-area conversion factors (``SEA_FACTSRF``),
            shape ``(..., 3)`` ``[m^-1]``.
        eseas_j: Total wet accumulation-mode mass emission rate,
            shape ``(...)`` ``[g m^-3 s^-1]``.
        eseas_k: Total wet coarse-mode mass emission rate,
            shape ``(...)`` ``[g m^-3 s^-1]``.
    """

    mass_j: jax.Array
    mass_k: jax.Array
    num: jax.Array
    srf: jax.Array
    factnum: jax.Array
    factsrf: jax.Array
    eseas_j: jax.Array
    eseas_k: jax.Array


def _fortran_nint_pos(x: jax.Array) -> jax.Array:
    """Fortran ``NINT(x)`` for positive floats (round half away from zero)."""
    return jnp.floor(x + 0.5).astype(jnp.int32)


def _lookup_rh_tables(
    blkrh: jax.Array,
    *,
    smooth_rh_interp: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Retrieve ``(dgnj_m, dgnk_m, sigj, sigk, fnj, fnk, vflux)`` from CMAQ RH tables.

    Args:
        blkrh: Fractional relative humidity clamped to ``[0.005, 0.99]``,
            shape ``(...)`` ``[dimensionless]``.
        smooth_rh_interp: When ``False`` (default), uses CMAQ's exact integer
            ``IPOS = NINT(...)`` lookup from ``SSEMIS.F`` L826-834. When ``True``,
            uses piecewise linear interpolation across the 136-point RH grid so
            gradients w.r.t. ``temp``/``qv``/``pres`` are non-zero everywhere in
            ``(0.45, 0.99)``.

    Returns:
        Tuple ``(dgnj_m, dgnk_m, sigj, sigk, fnj, fnk, vflux)``, each of shape
        ``blkrh.shape`` with units ``([m], [m], [-], [-], [# m^-2 s^-1], [# m^-2 s^-1], [m^3 m^-2 s^-1])``.
    """
    dgnj_arr = jnp.asarray(_DGNJ_TABLE, dtype=jnp.float64)
    dgnk_arr = jnp.asarray(_DGNK_TABLE, dtype=jnp.float64)
    sigj_arr = jnp.asarray(_SIGJ_TABLE, dtype=jnp.float64)
    sigk_arr = jnp.asarray(_SIGK_TABLE, dtype=jnp.float64)
    fnj_arr = jnp.asarray(_FNJ_TABLE, dtype=jnp.float64)
    fnk_arr = jnp.asarray(_FNK_TABLE, dtype=jnp.float64)
    vflux_arr = jnp.asarray(_VFLUX_TABLE, dtype=jnp.float64)

    if not smooth_rh_interp:
        # Exact Fortran SSEMIS.F L826-834 (1-based IPOS converted to 0-based idx)
        ipos_low = _fortran_nint_pos(100.0 * blkrh - 44.0)
        ipos_high = _fortran_nint_pos(1000.0 * blkrh - 854.0)
        ipos_1b = jnp.where(
            blkrh <= 0.45,
            1,
            jnp.where(
                blkrh <= 0.90,
                ipos_low,
                jnp.where(blkrh <= 0.99, ipos_high, 136),
            ),
        )
        idx = jnp.clip(ipos_1b - 1, 0, 135)
        return (
            dgnj_arr[idx] * 1.0e-6,
            dgnk_arr[idx] * 1.0e-6,
            sigj_arr[idx],
            sigk_arr[idx],
            fnj_arr[idx],
            fnk_arr[idx],
            vflux_arr[idx],
        )

    rh_grid = jnp.asarray(_RH_GRID_TABLE, dtype=jnp.float64)
    rh_c = jnp.clip(blkrh, 0.45, 0.99)
    return (
        jnp.interp(rh_c, rh_grid, dgnj_arr) * 1.0e-6,
        jnp.interp(rh_c, rh_grid, dgnk_arr) * 1.0e-6,
        jnp.interp(rh_c, rh_grid, sigj_arr),
        jnp.interp(rh_c, rh_grid, sigk_arr),
        jnp.interp(rh_c, rh_grid, fnj_arr),
        jnp.interp(rh_c, rh_grid, fnk_arr),
        jnp.interp(rh_c, rh_grid, vflux_arr),
    )


def compute_ssemis(
    ofrac: jax.Array,
    sfrac: jax.Array,
    pres: jax.Array,
    temp: jax.Array,
    qv: jax.Array,
    u10: jax.Array,
    tseasfc: jax.Array,
    dz1: jax.Array,
    *,
    smooth_rh_interp: bool = False,
) -> SeaSprayEmis:
    """Compute CMAQ v6.0 layer-1 sea-spray aerosol emission tendencies.

    Directly mirrors ``GET_SSEMIS`` in ``external/CMAQ/CCTM/src/emis/emis/SSEMIS.F``
    for arbitrary leading batch/grid dimensions ``(...)`` (typically ``(ny, nx)``).

    Args:
        ofrac: Open-ocean fractional grid-cell cover (``OCEAN_1: OPEN``),
            shape ``(...)`` ``[dimensionless]``.
        sfrac: Surf-zone fractional grid-cell cover (``OCEAN_1: SURF``),
            shape ``(...)`` ``[dimensionless]``.
        pres: Layer-1 atmospheric pressure, shape ``(...)`` ``[Pa]``.
        temp: Layer-1 air temperature, shape ``(...)`` ``[K]``.
        qv: Layer-1 water vapor mass mixing ratio, shape ``(...)`` ``[kg kg^-1]``.
        u10: 10 m wind speed (``METCRO2D: WSPD10``), shape ``(...)`` ``[m s^-1]``.
        tseasfc: Sea surface temperature (``METCRO2D: TSEASFC``, fallback
            ``TEMPG``), shape ``(...)`` ``[K]``.
        dz1: Layer-1 geometric thickness (``zf[0]``, equal to ``CELLHGT / RJACM``),
            shape ``(...)`` ``[m]``.
        smooth_rh_interp: If ``True``, linearly interpolates the 136-point RH
            tables instead of Fortran ``NINT`` lookup so RH gradients are smooth.

    Returns:
        :class:`SeaSprayEmis` with ``mass_j`` ``(..., 8)`` ``[ug m^-3 s^-1]``,
        ``mass_k`` ``(..., 4)`` ``[ug m^-3 s^-1]``, ``num`` ``(..., 3)``
        ``[# m^-3 s^-1]``, ``srf`` ``(..., 3)`` ``[m^2 m^-3 s^-1]``,
        ``factnum`` ``(..., 3)`` ``[m^-3]``, ``factsrf`` ``(..., 3)`` ``[m^-1]``,
        and ``eseas_j``/``eseas_k`` ``(...)`` ``[g m^-3 s^-1]``.
    """
    ofrac = jnp.asarray(ofrac, dtype=jnp.float64)
    sfrac = jnp.asarray(sfrac, dtype=jnp.float64)
    pres = jnp.asarray(pres, dtype=jnp.float64)
    temp = jnp.asarray(temp, dtype=jnp.float64)
    qv = jnp.asarray(qv, dtype=jnp.float64)
    u10 = jnp.asarray(u10, dtype=jnp.float64)
    tseasfc = jnp.asarray(tseasfc, dtype=jnp.float64)
    dz1 = jnp.asarray(dz1, dtype=jnp.float64)

    active = (ofrac + sfrac) > 0.0
    dz1_safe = jnp.where(active, dz1, 1.0)
    rlay1ht = jnp.where(active, 1.0 / dz1_safe, 0.0)

    # Ambient RH (SSEMIS.F L760-766)
    temp_safe = jnp.where(temp > 100.0, temp, _STDTEMP)
    esat_ice = _VP0 * jnp.exp(22.514 - 6.15e3 / temp_safe)
    esat_liq = _VP0 * jnp.exp(_SVP2 * (temp_safe - _STDTEMP) / (temp_safe - _SVP3))
    esat = jnp.where(temp_safe < _STDTEMP, esat_ice, esat_liq)
    qv_pos = jnp.maximum(qv, 0.0)
    blkrh = pres * qv_pos / ((_EPSWATER + qv_pos) * esat)
    blkrh = jnp.clip(blkrh, 0.005, 0.99)

    # Solute mass fraction and size-correction factors (Zhang et al. 2005; SSEMIS.F L771-795)
    drh = jnp.clip(blkrh, 0.45, 0.99)
    c0 = _A0 * ((2.0 - drh) / (1.0 - drh)) ** _ONE3
    c80 = _A80 * c0

    x0, x1, x2, x3, x4, x5 = _X_COEFF
    xsw = x0 + drh * (x1 + drh * (x2 + drh * (x3 + drh * (x4 + drh * x5))))

    rhosw_j = 1.0e3 / (xsw / SEASPRAY_DENS_J + (1.0 - xsw) * SPECIFIC_VOL_H2O)
    rhosw_k = 1.0e3 / (xsw / SEASPRAY_DENS_K + (1.0 - xsw) * SPECIFIC_VOL_H2O)

    # Integration bounds (SSEMIS.F L804-805)
    dpmino = 2.0e-8 * c80
    dpmaxo = jnp.minimum(_DPMAX, _DPMAX * c80)

    # Wind-speed & SST scaling (SSEMIS.F L814-822)
    u10_pos = u10 > 0.0
    u10_clamped = jnp.where(u10_pos, jnp.minimum(u10, 20.0), 1.0)
    wdscalo = jnp.where(u10_pos, u10_clamped ** 3.41, 0.0)
    sst = jnp.maximum(tseasfc - 273.15, 0.0)
    sstscalo = 0.38 + 0.054 * sst

    # RH-tabulated lognormal parameters and integrated volume flux (SSEMIS.F L826-843)
    dgnjrh, dgnkrh, sigjrh, sigkrh, fnjrh, fnkrh, vflux = _lookup_rh_tables(
        blkrh, smooth_rh_interp=smooth_rh_interp
    )

    # Note: SSEMIS.F computes VFLXRH = VFLUX * (OFRAC*SSTSCALO + 0.5*SFRAC/WCAP)
    # and multiplies by WDSCALO where WCAP = 3.84e-6 * WDSCALO. Cancelling WDSCALO
    # in the surf-zone term is algebraically identical for U10 > 0 and AD-safe at U10 = 0.
    vflx_scaled = vflux * (ofrac * sstscalo * wdscalo + (sfrac * 0.5) / _WCAP_COEFF)

    # Modal mass fractions via finite lognormal integrals (SSEMIS.F L846-868)
    lnsgj = jnp.log(sigjrh)
    lnsgk = jnp.log(sigkrh)
    rdivj = 1.0 / (jnp.sqrt(2.0) * lnsgj)
    rdivk = 1.0 / (jnp.sqrt(2.0) * lnsgk)

    dgvjrh = dgnjrh * jnp.exp(3.0 * lnsgj * lnsgj)
    dgvkrh = dgnkrh * jnp.exp(3.0 * lnsgk * lnsgk)

    ffinj = (
        0.5
        * fnjrh
        * (dgvjrh ** 3)
        * jnp.exp(-4.5 * lnsgj * lnsgj)
        * (
            jax_erf(jnp.log(dpmaxo / dgvjrh) * rdivj)
            - jax_erf(jnp.log(dpmino / dgvjrh) * rdivj)
        )
    )
    ffink = (
        0.5
        * fnkrh
        * (dgvkrh ** 3)
        * jnp.exp(-4.5 * lnsgk * lnsgk)
        * (
            jax_erf(jnp.log(dpmaxo / dgvkrh) * rdivk)
            - jax_erf(jnp.log(dpmino / dgvkrh) * rdivk)
        )
    )
    fracmj = ffinj / (ffinj + ffink)
    fracmk = 1.0 - fracmj

    # Mode-specific wet mass emission rates [g m^-3 s^-1] (SSEMIS.F L876-878)
    eseas_j = jnp.where(active, vflx_scaled * fracmj * rlay1ht * rhosw_j, 0.0)
    eseas_k = jnp.where(active, vflx_scaled * fracmk * rlay1ht * rhosw_k, 0.0)

    # Speciated mass emission rates [ug m^-3 s^-1] (1 g = 1e6 ug) (SSEMIS.F L880-891)
    fine_dry_frac = jnp.asarray(SSEMIS_FINE_DRY_FRAC, dtype=jnp.float64)
    coarse_dry_frac = jnp.asarray(SSEMIS_COARSE_DRY_FRAC, dtype=jnp.float64)

    mass_j_dry = (eseas_j * xsw)[..., None] * fine_dry_frac * 1.0e6
    mass_j_h2o = (eseas_j * (1.0 - xsw))[..., None] * 1.0e6
    mass_j = jnp.concatenate([mass_j_dry, mass_j_h2o], axis=-1)

    mass_k_dry = (eseas_k * xsw)[..., None] * coarse_dry_frac * 1.0e6
    mass_k_h2o = (eseas_k * (1.0 - xsw))[..., None] * 1.0e6
    mass_k = jnp.concatenate([mass_k_dry, mass_k_h2o], axis=-1)

    # 3rd-moment, number, and dry surface area emission rates (SSEMIS.F L894-933)
    m3j = jnp.where(active, eseas_j * _F6PI / rhosw_j, 0.0)
    m3k = jnp.where(active, eseas_k * _F6PI / rhosw_k, 0.0)

    factnum_j_val = jnp.exp(4.5 * lnsgj * lnsgj) / (dgvjrh ** 3)
    factnum_k_val = jnp.exp(4.5 * lnsgk * lnsgk) / (dgvkrh ** 3)
    factm2_j = jnp.exp(0.5 * lnsgj * lnsgj) / dgvjrh
    factm2_k = jnp.exp(0.5 * lnsgk * lnsgk) / dgvkrh

    num_j = jnp.where(active, m3j * factnum_j_val, 0.0)
    num_k = jnp.where(active, m3k * factnum_k_val, 0.0)

    # Dry surface area: subtract H2O volume from wet 3rd moment.
    # Algebraically, DRY_M3 / WET_M3 = (XSW / SEASPRAY_DENS) / (XSW / SEASPRAY_DENS + (1 - XSW) * 0.001)
    # which is strictly positive in (0, 1] and free of 0/0 singularities when u10 == 0.
    dry_ratio_j = (xsw / SEASPRAY_DENS_J) / (
        xsw / SEASPRAY_DENS_J + (1.0 - xsw) * SPECIFIC_VOL_H2O
    )
    dry_ratio_k = (xsw / SEASPRAY_DENS_K) / (
        xsw / SEASPRAY_DENS_K + (1.0 - xsw) * SPECIFIC_VOL_H2O
    )

    factsrf_j_val = _PI * factm2_j * (dry_ratio_j ** _TWO3)
    factsrf_k_val = _PI * factm2_k * (dry_ratio_k ** _TWO3)

    srf_j = jnp.where(active, m3j * factsrf_j_val, 0.0)
    srf_k = jnp.where(active, m3k * factsrf_k_val, 0.0)

    zeros = jnp.zeros_like(eseas_j)
    factnum_j = jnp.where(active, factnum_j_val, 0.0)
    factnum_k = jnp.where(active, factnum_k_val, 0.0)
    factsrf_j = jnp.where(active, factsrf_j_val, 0.0)
    factsrf_k = jnp.where(active, factsrf_k_val, 0.0)

    num = jnp.stack([zeros, num_j, num_k], axis=-1)
    srf = jnp.stack([zeros, srf_j, srf_k], axis=-1)
    factnum = jnp.stack([zeros, factnum_j, factnum_k], axis=-1)
    factsrf = jnp.stack([zeros, factsrf_j, factsrf_k], axis=-1)

    return SeaSprayEmis(
        mass_j=mass_j,
        mass_k=mass_k,
        num=num,
        srf=srf,
        factnum=factnum,
        factsrf=factsrf,
        eseas_j=eseas_j,
        eseas_k=eseas_k,
    )


def add_seaspray_to_aero_emis(
    aero_emis: AeroState,
    ss: SeaSprayEmis,
    aero_table: AeroTable,
) -> AeroState:
    """Add layer-1 sea-spray emissions into a surface or multi-layer ``AeroState``.

    Args:
        aero_emis: Existing aerosol emission tendencies, either surface-only
            (``mass: (ny, nx, n_aerospc, 3)``, ``num/srf: (ny, nx, 3)``) or
            multi-layer (``mass: (desid_lays, ny, nx, n_aerospc, 3)``,
            ``num/srf: (desid_lays, ny, nx, 3)``) in
            ``[ug m^-3 s^-1, # m^-3 s^-1, m^2 m^-3 s^-1]``.
        ss: Output of :func:`compute_ssemis` with leading shape ``(ny, nx)``.
        aero_table: Mechanism :class:`AeroTable` providing species indices.

    Returns:
        Updated :class:`AeroState` with the exact same shapes and units as
        ``aero_emis``, with sea-spray contributions added to layer 0.
    """
    mass = jnp.asarray(aero_emis.mass, dtype=jnp.float64)
    num = jnp.asarray(aero_emis.num, dtype=jnp.float64)
    srf = jnp.asarray(aero_emis.srf, dtype=jnp.float64)
    is_3d = mass.ndim == 5

    name_to_idx = aero_table.species_index

    for k, spc_name in enumerate(SSEMIS_FINE_NAMES):
        s_idx = name_to_idx.get(spc_name)
        if s_idx is None:
            continue
        if is_3d:
            mass = mass.at[0, :, :, s_idx, 1].add(ss.mass_j[..., k])
        else:
            mass = mass.at[:, :, s_idx, 1].add(ss.mass_j[..., k])

    for k, spc_name in enumerate(SSEMIS_COARSE_NAMES):
        s_idx = name_to_idx.get(spc_name)
        if s_idx is None:
            continue
        if is_3d:
            mass = mass.at[0, :, :, s_idx, 2].add(ss.mass_k[..., k])
        else:
            mass = mass.at[:, :, s_idx, 2].add(ss.mass_k[..., k])

    if is_3d:
        num = num.at[0].add(ss.num)
        srf = srf.at[0].add(ss.srf)
    else:
        num = num + ss.num
        srf = srf + ss.srf

    return AeroState(mass=mass, num=num, srf=srf)
