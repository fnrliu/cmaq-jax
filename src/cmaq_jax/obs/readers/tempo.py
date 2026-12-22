"""NASA TEMPO Level-2 NO2 and HCHO reader and linear scattering-weight operator builder (P6).

.. note::
    **Synthetic-only verification (Ground Rule 9):** TEMPO operational data
    begin in 2023 and do not cover the July 2022 12SE1 benchmark period.
    Variable paths, dimensions, and attributes below follow the published NASA
    TEMPO Trace Gas Level 2 Data Products User Guide (V03/V04) and have been
    tested against synthetic NetCDF-4 files only; re-verify against a real
    TEMPO L2 granule before using in a 2023+ study.

Reference manual
----------------
NASA TEMPO Trace Gas and Cloud Level 2 and 3 Data Products User Guide
(``TEMPO_NO2_L2``, ``TEMPO_HCHO_L2``, V03/V04; SAO / NASA ASDC).

Model-comparison equation (quoted from TEMPO User Guide / §4.4)
---------------------------------------------------------------
Given layer scattering weights ``SW_l`` (``support_data/scattering_weights``)
on the hybrid sigma-pressure grid ``p_edge(l) = eta_a(l) + eta_b(l) * p_s``
(surface-to-top) and tropospheric air-mass factor ``AMF_trop``
(``support_data/amf_troposphere`` for NO2, ``support_data/amf`` for HCHO):

.. math::

    A_{\\text{eff}, l} =
    \\begin{cases}
        \\dfrac{SW_l}{\\text{AMF}_{\\text{trop}}}, & p_{\\text{mid}, l} \\ge p_{\\text{tropopause}} \\\\
        0, & p_{\\text{mid}, l} < p_{\\text{tropopause}}
    \\end{cases}

.. math::

    N_{v,\\text{trop}}^{\\text{model}} =
        \\sum_l A_{\\text{eff}, l} \\, (P c)_l
    \\quad [\\text{mol m}^{-2}]

where ``c_k = x_k[ppmV] * 1e-6 * m_k / M_air`` is the model partial column
(``NO2`` for ``tempo_no2``, ``FORM`` for ``tempo_hcho``) and ``P`` is the
mass-conserving pressure-overlap matrix onto TEMPO's hybrid pressure layers.
Observed columns and uncertainties reported in ``molecules/cm^2`` are
automatically converted to ``mol m^-2`` via ``1e4 / N_A``
(``1.660539067e-20 mol m^-2 / (molec cm^-2)``).

Expected NetCDF-4 group layout (TEMPO L2 V03/V04)
-------------------------------------------------
- ``geolocation/latitude``, ``geolocation/longitude`` ``(mirror_step, xtrack)`` ``[deg]``
- ``geolocation/latitude_bounds``, ``geolocation/longitude_bounds`` ``(mirror_step, xtrack, 4)`` ``[deg]``
- ``geolocation/time`` ``(mirror_step,)`` CF time (e.g. ``seconds since 1980-01-06T00:00:00Z``)
- ``product/main_data_quality_flag`` ``(mirror_step, xtrack)`` ``int16`` (``0=normal, 1=suspicious, 2=bad``)
- NO2: ``product/vertical_column_troposphere``, ``product/vertical_column_troposphere_uncertainty``
- HCHO: ``product/vertical_column``, ``product/vertical_column_uncertainty``
- ``support_data/scattering_weights`` ``(mirror_step, xtrack, swt_level)`` ``[1]``
- ``support_data/amf_troposphere`` (NO2) or ``support_data/amf`` (HCHO) ``(mirror_step, xtrack)`` ``[1]``
- ``support_data/surface_pressure`` ``(mirror_step, xtrack)`` ``[hPa]`` with attributes
  ``Eta_A``/``eta_a`` and ``Eta_B``/``eta_b`` ``(swt_level + 1,)``
- ``support_data/tropopause_pressure`` ``(mirror_step, xtrack)`` ``[hPa]`` (optional)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..cost import DEFAULT_SATELLITE_ABS_FLOOR, compute_satellite_sigma
from ..grid_map import LCCProjection, compute_footprint_weights, superob_linear_rows
from ..vertical import M_AIR_KG_MOL, build_pressure_overlap_matrix, tm5_pressure_edges
from .tropomi import _parse_cf_ref_epoch

AVOGADRO: float = 6.02214076e23
MOLEC_CM2_TO_MOL_M2: float = 1.0e4 / AVOGADRO  # [mol m^-2 per (molecules cm^-2)]


@dataclass(frozen=True)
class TEMPOPixels:
    """Filtered TEMPO L2 NO2 or HCHO pixels ready for linear operator assembly."""

    species: str                      # "NO2" or "HCHO"
    y: np.ndarray                     # (n,) [mol m^-2]
    precision: np.ndarray             # (n,) [mol m^-2]
    scattering_weights: np.ndarray    # (n, n_layer) [1]
    amf: np.ndarray                   # (n,) [1]
    eta_a_pa: np.ndarray              # (n_layer + 1,) [Pa] surface-to-top
    eta_b: np.ndarray                 # (n_layer + 1,) [1] surface-to-top
    surface_pressure: np.ndarray      # (n,) [Pa]
    tropopause_pressure: np.ndarray   # (n,) [Pa] (0.0 if no tropopause cutoff)
    quality_flag: np.ndarray          # (n,) int32 (0=normal, 1=suspicious)
    lat: np.ndarray                   # (n,) [deg N]
    lon: np.ndarray                   # (n,) [deg E]
    lat_corners: np.ndarray           # (n, 4) [deg N]
    lon_corners: np.ndarray           # (n, 4) [deg E]
    time_utc: np.ndarray              # (n,) Unix epoch [s] UTC
    n_total_raw: int = 0
    n_qa_rejected: int = 0
    column_var: str = ""
    uncertainty_var: str = ""


def _filled_f64(var) -> np.ndarray:
    arr = var[:]
    if np.ma.isMaskedArray(arr):
        out = np.asarray(np.ma.filled(arr.astype(np.float64), np.nan), dtype=np.float64)
    else:
        out = np.asarray(arr, dtype=np.float64)
    for attr in ("_FillValue", "missing_value"):
        fv = getattr(var, attr, None)
        if fv is not None:
            out = np.where(out == float(fv), np.nan, out)
    return out


def _filled_i32(var, fill_val: int = 2) -> np.ndarray:
    arr = var[:]
    if np.ma.isMaskedArray(arr):
        return np.asarray(np.ma.filled(arr, fill_val), dtype=np.int32)
    return np.asarray(arr, dtype=np.int32)


def _column_unit_scale(var) -> float:
    """Return multiplier converting TEMPO column units to ``mol m^-2``."""
    units = str(getattr(var, "units", "molecules/cm^2")).strip().lower()
    if "mol" in units and "molec" not in units:
        if "cm" in units:
            return 1.0e4
        return 1.0
    if "molec" in units or "cm-2" in units or "cm^-2" in units or "cm**-2" in units:
        return MOLEC_CM2_TO_MOL_M2
    raise ValueError(f"Unsupported TEMPO column units {units!r}.")


def _pressure_unit_scale(var, default_units: str = "hPa") -> float:
    units = str(getattr(var, "units", default_units)).strip().lower()
    if units in ("hpa", "mb", "mbar"):
        return 100.0
    if units == "pa":
        return 1.0
    raise ValueError(f"Unsupported TEMPO pressure units {units!r}.")


def _extract_eta_ab(sup_grp, psfc_var) -> tuple[np.ndarray, np.ndarray]:
    """Read hybrid pressure edge coefficients ``(eta_a_pa, eta_b)`` from ``surface_pressure`` attrs or ``support_data``."""
    p_scale = _pressure_unit_scale(psfc_var, default_units="hPa")
    eta_a = None
    eta_b = None
    for aname in ("Eta_A", "eta_a", "hyai"):
        if hasattr(psfc_var, aname):
            eta_a = np.asarray(getattr(psfc_var, aname), dtype=np.float64) * p_scale
            break
        if aname in sup_grp.variables:
            va = sup_grp.variables[aname]
            eta_a = _filled_f64(va) * _pressure_unit_scale(va, default_units="hPa")
            break
    for bname in ("Eta_B", "eta_b", "hybi"):
        if hasattr(psfc_var, bname):
            eta_b = np.asarray(getattr(psfc_var, bname), dtype=np.float64)
            break
        if bname in sup_grp.variables:
            eta_b = _filled_f64(sup_grp.variables[bname])
            break
    if eta_a is None or eta_b is None:
        raise KeyError("TEMPO support_data lacks Eta_A/Eta_B hybrid vertical coefficients.")
    eta_a = eta_a.ravel()
    eta_b = eta_b.ravel()
    if eta_a.shape != eta_b.shape or eta_a.size < 2:
        raise ValueError(f"Invalid TEMPO Eta_A/Eta_B shapes: {eta_a.shape} vs {eta_b.shape}.")
    return eta_a, eta_b


def compute_tempo_effective_ak(
    scattering_weights: np.ndarray,
    amf: float,
    ret_p_bot: np.ndarray,
    ret_p_top: np.ndarray,
    tropopause_pressure_pa: float = 0.0,
) -> np.ndarray:
    """Compute effective TEMPO column kernel ``A_eff[l] = SW[l] / AMF`` below tropopause.

    Layers whose midpoint pressure ``0.5 * (p_bot + p_top)`` lies strictly
    above ``tropopause_pressure_pa`` (i.e. ``p_mid < tropopause_pressure_pa``)
    are masked to ``0.0`` when ``tropopause_pressure_pa > 0``.
    """
    sw = np.asarray(scattering_weights, dtype=np.float64).ravel()
    p_mid = 0.5 * (
        np.asarray(ret_p_bot, dtype=np.float64).ravel()
        + np.asarray(ret_p_top, dtype=np.float64).ravel()
    )
    ak = sw / float(amf)
    if float(tropopause_pressure_pa) > 0.0:
        ak = np.where(p_mid >= float(tropopause_pressure_pa), ak, 0.0)
    return ak


def _empty_tempo_pixels(
    species: str,
    eta_a_pa: np.ndarray,
    eta_b: np.ndarray,
    *,
    n_total_raw: int = 0,
    n_qa_rejected: int = 0,
    column_var: str = "",
    uncertainty_var: str = "",
) -> TEMPOPixels:
    n_layer = max(0, int(eta_a_pa.size) - 1)
    e0 = np.zeros((0,), dtype=np.float64)
    return TEMPOPixels(
        species=species,
        y=e0,
        precision=e0,
        scattering_weights=np.zeros((0, n_layer), dtype=np.float64),
        amf=e0,
        eta_a_pa=eta_a_pa,
        eta_b=eta_b,
        surface_pressure=e0,
        tropopause_pressure=e0,
        quality_flag=np.zeros((0,), dtype=np.int32),
        lat=e0,
        lon=e0,
        lat_corners=np.zeros((0, 4), dtype=np.float64),
        lon_corners=np.zeros((0, 4), dtype=np.float64),
        time_utc=e0,
        n_total_raw=n_total_raw,
        n_qa_rejected=n_qa_rejected,
        column_var=column_var,
        uncertainty_var=uncertainty_var,
    )


def read_tempo_file(
    path: str | Path,
    *,
    species: str,
    qa_min: float = 0.75,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> TEMPOPixels:
    """Read and QA-filter one TEMPO L2 NO2 or HCHO NetCDF-4 file (V03/V04 layout).

    Args:
        path: Path to TEMPO L2 NetCDF-4 file.
        species: ``"NO2"`` or ``"HCHO"``.
        qa_min: Quality threshold mapped to ``product/main_data_quality_flag``:
            ``qa_min >= 0.5`` (default ``0.75``) accepts strictly ``flag == 0``
            (normal/good); ``qa_min < 0.5`` accepts ``flag <= 1`` (normal + suspicious).
    """
    try:
        import netCDF4
    except ImportError as exc:
        raise ImportError(
            "netCDF4 is required to read TEMPO L2 NetCDF files (install `cmaq-jax[dev]`)."
        ) from exc

    sp = str(species).strip().upper()
    if sp not in ("NO2", "HCHO"):
        raise ValueError(f"TEMPO species must be 'NO2' or 'HCHO', got {species!r}.")

    with netCDF4.Dataset(str(Path(path)), mode="r") as ds:
        prod = ds.groups["product"]
        geo = ds.groups["geolocation"]
        sup = ds.groups["support_data"]

        if sp == "NO2":
            col_name = "vertical_column_troposphere"
            unc_name = "vertical_column_troposphere_uncertainty"
            amf_name = "amf_troposphere"
        else:
            col_name = "vertical_column" if "vertical_column" in prod.variables else "vertical_column_troposphere"
            unc_name = (
                "vertical_column_uncertainty"
                if "vertical_column_uncertainty" in prod.variables
                else "vertical_column_troposphere_uncertainty"
            )
            amf_name = "amf" if "amf" in sup.variables else "amf_troposphere"

        v_col = prod.variables[col_name]
        v_unc = prod.variables[unc_name]
        y_2d = _filled_f64(v_col) * _column_unit_scale(v_col)
        prec_2d = _filled_f64(v_unc) * _column_unit_scale(v_unc)
        qa_2d = _filled_i32(prod.variables["main_data_quality_flag"], fill_val=2)

        lat_2d = _filled_f64(geo.variables["latitude"])
        lon_2d = _filled_f64(geo.variables["longitude"])
        lat_c_3d = _filled_f64(geo.variables["latitude_bounds"])
        lon_c_3d = _filled_f64(geo.variables["longitude_bounds"])

        t_var = geo.variables["time"]
        t_scale, t_ref = _parse_cf_ref_epoch(
            getattr(t_var, "units", "seconds since 1980-01-06T00:00:00Z")
        )
        t_raw = _filled_f64(t_var) * t_scale + t_ref
        n_ms, n_xt = y_2d.shape
        if t_raw.ndim == 1 and t_raw.size == n_ms:
            time_2d = np.broadcast_to(t_raw[:, None], (n_ms, n_xt)).copy()
        elif t_raw.shape == (n_ms, n_xt):
            time_2d = t_raw
        else:
            raise ValueError(f"Unexpected TEMPO geolocation/time shape {t_raw.shape} for {(n_ms, n_xt)}.")

        sw_3d = _filled_f64(sup.variables["scattering_weights"])
        amf_2d = _filled_f64(sup.variables[amf_name])
        v_psfc = sup.variables["surface_pressure"]
        psfc_2d = _filled_f64(v_psfc) * _pressure_unit_scale(v_psfc, default_units="hPa")
        eta_a_pa, eta_b = _extract_eta_ab(sup, v_psfc)

        if "tropopause_pressure" in sup.variables:
            v_tp = sup.variables["tropopause_pressure"]
            tp_2d = _filled_f64(v_tp) * _pressure_unit_scale(v_tp, default_units="hPa")
        else:
            tp_2d = np.zeros((n_ms, n_xt), dtype=np.float64)

    n_layer = int(sw_3d.shape[2])
    if eta_a_pa.size != n_layer + 1:
        raise ValueError(
            f"TEMPO Eta_A/Eta_B length {eta_a_pa.size} != scattering_weights layers + 1 ({n_layer + 1})."
        )

    y_f = y_2d.ravel()
    prec_f = prec_2d.ravel()
    qa_f = qa_2d.ravel()
    sw_f = sw_3d.reshape((-1, n_layer))
    amf_f = amf_2d.ravel()
    psfc_f = psfc_2d.ravel()
    tp_f = tp_2d.ravel()
    lat_f = lat_2d.ravel()
    lon_f = lon_2d.ravel()
    lat_c_f = lat_c_3d.reshape((-1, 4))
    lon_c_f = lon_c_3d.reshape((-1, 4))
    time_f = time_2d.ravel()

    in_roi = np.isfinite(lat_f) & np.isfinite(lon_f) & np.isfinite(time_f)
    if lat_bounds is not None:
        in_roi &= (lat_f >= float(lat_bounds[0])) & (lat_f <= float(lat_bounds[1]))
    if lon_bounds is not None:
        in_roi &= (lon_f >= float(lon_bounds[0])) & (lon_f <= float(lon_bounds[1]))
    if t_min_utc is not None:
        in_roi &= time_f >= float(t_min_utc)
    if t_max_utc is not None:
        in_roi &= time_f < float(t_max_utc)

    n_roi = int(np.sum(in_roi))
    if n_roi == 0:
        return _empty_tempo_pixels(
            sp,
            eta_a_pa,
            eta_b,
            n_total_raw=0,
            n_qa_rejected=0,
            column_var=f"product/{col_name}",
            uncertainty_var=f"product/{unc_name}",
        )

    max_flag = 0 if float(qa_min) >= 0.5 else 1
    good = (
        in_roi
        & (qa_f >= 0)
        & (qa_f <= max_flag)
        & np.isfinite(y_f)
        & np.isfinite(prec_f)
        & (prec_f > 0.0)
        & np.isfinite(amf_f)
        & (amf_f > 0.0)
        & np.isfinite(psfc_f)
        & (psfc_f > 0.0)
        & np.isfinite(tp_f)
        & (tp_f >= 0.0)
        & np.all(np.isfinite(sw_f), axis=-1)
        & np.all(np.isfinite(lat_c_f) & np.isfinite(lon_c_f), axis=-1)
    )
    n_acc = int(np.sum(good))
    n_rej = n_roi - n_acc

    return TEMPOPixels(
        species=sp,
        y=y_f[good],
        precision=prec_f[good],
        scattering_weights=sw_f[good],
        amf=amf_f[good],
        eta_a_pa=eta_a_pa,
        eta_b=eta_b,
        surface_pressure=psfc_f[good],
        tropopause_pressure=tp_f[good],
        quality_flag=qa_f[good].astype(np.int32),
        lat=lat_f[good],
        lon=lon_f[good],
        lat_corners=lat_c_f[good],
        lon_corners=lon_c_f[good],
        time_utc=time_f[good],
        n_total_raw=n_roi,
        n_qa_rejected=n_rej,
        column_var=f"product/{col_name}",
        uncertainty_var=f"product/{unc_name}",
    )


def read_tempo_directory(
    input_dir: str | Path,
    *,
    species: str,
    qa_min: float = 0.75,
    lat_bounds: tuple[float, float] | None = None,
    lon_bounds: tuple[float, float] | None = None,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
) -> TEMPOPixels:
    """Read and concatenate all TEMPO L2 ``.nc`` files in ``input_dir`` for ``species``."""
    base = Path(input_dir).expanduser()
    if base.is_file():
        files = [base]
    elif base.is_dir():
        files = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in (".nc", ".nc4"))
    else:
        raise FileNotFoundError(f"TEMPO {species} input_dir not found: {base}")

    sp = str(species).strip().upper()
    chunks: list[TEMPOPixels] = []
    tot_raw = 0
    tot_rej = 0
    ref_a: np.ndarray | None = None
    ref_b: np.ndarray | None = None
    col_var = ""
    unc_var = ""
    for fp in files:
        pix = read_tempo_file(
            fp,
            species=sp,
            qa_min=qa_min,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
            t_min_utc=t_min_utc,
            t_max_utc=t_max_utc,
        )
        tot_raw += pix.n_total_raw
        tot_rej += pix.n_qa_rejected
        col_var = pix.column_var or col_var
        unc_var = pix.uncertainty_var or unc_var
        if ref_a is None:
            ref_a, ref_b = pix.eta_a_pa, pix.eta_b
        elif not (np.allclose(ref_a, pix.eta_a_pa) and np.allclose(ref_b, pix.eta_b)):
            raise ValueError(f"TEMPO file {fp} has different Eta_A/Eta_B than previous files.")
        if pix.y.size > 0:
            chunks.append(pix)

    if not chunks:
        if ref_a is None or ref_b is None:
            ref_a = np.zeros((0,), dtype=np.float64)
            ref_b = np.zeros((0,), dtype=np.float64)
        return _empty_tempo_pixels(
            sp,
            ref_a,
            ref_b,
            n_total_raw=tot_raw,
            n_qa_rejected=tot_rej,
            column_var=col_var,
            uncertainty_var=unc_var,
        )

    return TEMPOPixels(
        species=sp,
        y=np.concatenate([c.y for c in chunks]),
        precision=np.concatenate([c.precision for c in chunks]),
        scattering_weights=np.concatenate([c.scattering_weights for c in chunks], axis=0),
        amf=np.concatenate([c.amf for c in chunks]),
        eta_a_pa=ref_a,  # type: ignore[arg-type]
        eta_b=ref_b,     # type: ignore[arg-type]
        surface_pressure=np.concatenate([c.surface_pressure for c in chunks]),
        tropopause_pressure=np.concatenate([c.tropopause_pressure for c in chunks]),
        quality_flag=np.concatenate([c.quality_flag for c in chunks]),
        lat=np.concatenate([c.lat for c in chunks]),
        lon=np.concatenate([c.lon for c in chunks]),
        lat_corners=np.concatenate([c.lat_corners for c in chunks], axis=0),
        lon_corners=np.concatenate([c.lon_corners for c in chunks], axis=0),
        time_utc=np.concatenate([c.time_utc for c in chunks]),
        n_total_raw=tot_raw,
        n_qa_rejected=tot_rej,
        column_var=col_var,
        uncertainty_var=unc_var,
    )


def build_tempo_hour_operator(
    pixels: TEMPOPixels,
    *,
    proj: LCCProjection,
    air_mass_3d: np.ndarray,
    p_edges_3d: np.ndarray,
    species_idx: int,
    footprint: str = "subsample",
    subsample_n: int = 5,
    boundary_cells: int = 3,
    superobs: bool = True,
    surface_handling: str = "stretch",
    rel_repr: float = 0.1,
    abs_floor: float | None = None,
    weight: float = 1.0,
    product_name: str | None = None,
) -> dict[str, Any]:
    """Assemble unpadded sparse COO linear operator for one hour of TEMPO NO2 or HCHO.

    Each nonzero weight for pixel ``p`` and model cell ``(k, j, i)`` is:
    ``w = (sum_r A_eff[p, r] * P[r, k]) * frac_cell * air_mass[k, j, i] * 1e-6 / M_air``
    where ``A_eff[p, r] = SW[p, r] / AMF[p]`` below ``tropopause_pressure[p]``.
    """
    m_3d = np.asarray(air_mass_3d, dtype=np.float64)
    pe_3d = np.asarray(p_edges_3d, dtype=np.float64)
    nz, ny, nx = m_3d.shape
    if pe_3d.shape != (nz + 1, ny, nx):
        raise ValueError(f"p_edges_3d shape {pe_3d.shape} != {(nz + 1, ny, nx)}.")

    pname = product_name or f"tempo_{pixels.species.lower()}"

    def _empty() -> dict[str, Any]:
        e_f = np.zeros((0,), dtype=np.float64)
        e_i = np.zeros((0,), dtype=np.int32)
        return {
            "y": e_f,
            "sigma": e_f,
            "row": e_i,
            "flat_idx": e_i,
            "w": e_f,
            "offset": e_f,
            "lat": e_f,
            "lon": e_f,
            "time_utc": e_f,
            "cell_j": e_i,
            "cell_i": e_i,
            "n_pixels": e_i,
            "site_id": np.zeros((0,), dtype=str),
            "product": pname,
            "species_index": int(species_idx),
            "field_source": "aconc",
            "operator_kind": "linear",
            "weight": float(weight),
            "units": "mol m^-2",
            "is_surface": False,
        }

    if pixels.y.size == 0:
        return _empty()

    fw = compute_footprint_weights(
        proj,
        pixels.lat,
        pixels.lon,
        pixels.lat_corners,
        pixels.lon_corners,
        footprint=footprint,
        subsample_n=subsample_n,
        boundary_cells=boundary_cells,
    )
    acc = fw.obs_indices
    n_acc = int(acc.size)
    if n_acc == 0:
        return _empty()

    y_acc = pixels.y[acc]
    prec_acc = pixels.precision[acc]
    sw_acc = pixels.scattering_weights[acc]
    amf_acc = pixels.amf[acc]
    psfc_acc = pixels.surface_pressure[acc]
    tp_acc = pixels.tropopause_pressure[acc]
    lat_acc = pixels.lat[acc]
    lon_acc = pixels.lon[acc]
    t_acc = pixels.time_utc[acc]

    row_blocks: list[np.ndarray] = []
    fi_blocks: list[np.ndarray] = []
    w_blocks: list[np.ndarray] = []

    k_offsets = np.arange(nz, dtype=np.int32) * (ny * nx)
    conv_col = 1.0e-6 / M_AIR_KG_MOL

    counts_per_row = np.bincount(fw.row, minlength=n_acc)
    starts = np.zeros((n_acc + 1,), dtype=np.int64)
    np.cumsum(counts_per_row, out=starts[1:])

    for p in range(n_acc):
        s0, s1 = int(starts[p]), int(starts[p + 1])
        if s0 == s1:
            continue
        ret_p_bot, ret_p_top = tm5_pressure_edges(pixels.eta_a_pa, pixels.eta_b, float(psfc_acc[p]))
        ak_p = compute_tempo_effective_ak(
            sw_acc[p],
            float(amf_acc[p]),
            ret_p_bot,
            ret_p_top,
            float(tp_acc[p]),
        )
        for idx in range(s0, s1):
            jj = int(fw.j_idx[idx])
            ii = int(fw.i_idx[idx])
            frac = float(fw.frac[idx])
            P = build_pressure_overlap_matrix(
                pe_3d[:, jj, ii],
                ret_p_bot,
                ret_p_top,
                surface_handling=surface_handling,
            )
            ak_on_mod = ak_p @ P
            w_col = ak_on_mod * frac * m_3d[:, jj, ii] * conv_col
            nz_k = np.nonzero(w_col != 0.0)[0]
            if nz_k.size == 0:
                continue
            fi_col = k_offsets[nz_k] + (jj * nx + ii)
            row_blocks.append(np.full((nz_k.size,), p, dtype=np.int32))
            fi_blocks.append(fi_col.astype(np.int32))
            w_blocks.append(w_col[nz_k].astype(np.float64))

    if row_blocks:
        coo_row = np.concatenate(row_blocks)
        coo_fi = np.concatenate(fi_blocks)
        coo_w = np.concatenate(w_blocks)
    else:
        coo_row = np.zeros((0,), dtype=np.int32)
        coo_fi = np.zeros((0,), dtype=np.int32)
        coo_w = np.zeros((0,), dtype=np.float64)

    default_floor_key = f"tempo_{pixels.species.lower()}"
    floor = (
        float(DEFAULT_SATELLITE_ABS_FLOOR.get(default_floor_key, 0.0))
        if abs_floor is None
        else float(abs_floor)
    )
    if superobs:
        so = superob_linear_rows(
            cell_j=fw.center_j,
            cell_i=fw.center_i,
            y=y_acc,
            precision=prec_acc,
            row=coo_row,
            flat_idx=coo_fi,
            w=coo_w,
            offset=np.zeros_like(y_acc),
            lat=lat_acc,
            lon=lon_acc,
            time_utc=t_acc,
            rel_repr=rel_repr,
            abs_floor=floor,
        )
        n_out = int(so["y"].size)
        return {
            "y": so["y"],
            "sigma": so["sigma"],
            "row": so["row"],
            "flat_idx": so["flat_idx"],
            "w": so["w"],
            "offset": so["offset"],
            "lat": so["lat"],
            "lon": so["lon"],
            "time_utc": so["time_utc"],
            "cell_j": so["cell_j"],
            "cell_i": so["cell_i"],
            "n_pixels": so["n_pixels"],
            "site_id": np.asarray([""] * n_out, dtype=str),
            "product": pname,
            "species_index": int(species_idx),
            "field_source": "aconc",
            "operator_kind": "linear",
            "weight": float(weight),
            "units": "mol m^-2",
            "is_surface": False,
        }

    sigma_pix = compute_satellite_sigma(y_acc, prec_acc, rel_repr=rel_repr, abs_floor=floor)
    return {
        "y": y_acc,
        "sigma": sigma_pix,
        "row": coo_row,
        "flat_idx": coo_fi,
        "w": coo_w,
        "offset": np.zeros_like(y_acc),
        "lat": lat_acc,
        "lon": lon_acc,
        "time_utc": t_acc,
        "cell_j": fw.center_j.astype(np.int32),
        "cell_i": fw.center_i.astype(np.int32),
        "n_pixels": np.ones((n_acc,), dtype=np.int32),
        "site_id": np.asarray([""] * n_acc, dtype=str),
        "product": pname,
        "species_index": int(species_idx),
        "field_source": "aconc",
        "operator_kind": "linear",
        "weight": float(weight),
        "units": "mol m^-2",
        "is_surface": False,
    }
