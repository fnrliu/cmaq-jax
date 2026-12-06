"""Runtime resolution of CMAQ v6.0 mechanism, deposition, photolysis, and biogenic tables."""

from __future__ import annotations

from pathlib import Path

_EXTERNAL_CMAQ_SRC = Path(__file__).resolve().parents[2] / "external" / "CMAQ" / "CCTM" / "src"
_PACKAGED_CMAQ_DATA = Path(__file__).resolve().parent / "data"


def resolve_cmaq_file(rel_path: str, *, must_exist: bool = False) -> Path:
    """Resolve a CMAQ table path, preferring ``external/CMAQ/CCTM/src/`` then packaged ``data/``.

    Args:
        rel_path: Relative path under ``CCTM/src/`` (e.g.,
            ``"MECHS/cb6r5_ae7_aq/mech_cb6r5_ae7_aq.def"``).
        must_exist: If ``True``, raise ``FileNotFoundError`` when neither location exists.

    Returns:
        Resolved :class:`pathlib.Path`.
    """
    ext_path = _EXTERNAL_CMAQ_SRC / rel_path
    if ext_path.is_file():
        return ext_path
    pkg_path = _PACKAGED_CMAQ_DATA / rel_path
    if pkg_path.is_file():
        return pkg_path
    if must_exist:
        raise FileNotFoundError(
            f"CMAQ table {rel_path!r} not found in {ext_path} or packaged {pkg_path}."
        )
    return pkg_path if _PACKAGED_CMAQ_DATA.is_dir() else ext_path
