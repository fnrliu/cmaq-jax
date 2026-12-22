"""EPA AQS hourly surface monitor CSV reader and operator builder (stdlib ``csv`` only).

Supports EPA AirData pre-generated hourly CSV files (``.csv``, ``.csv.gz``, or
``.zip`` containing ``.csv``) for O3, NO2, CO, SO2, and PM2.5, as well as CSVs
specifying ``Date Local``, ``Time Local``, and ``GMT Offset``.

Model-comparison equations (§4.4)
---------------------------------
- Gases (O3, NO2, CO, SO2): ``h = 1e3 * sum_c w_c * aconc[0, j_c, i_c, s]`` ``[ppbV]``.
  Observations reported in ``Parts per million`` (e.g. O3, CO) are converted to
  ``ppbV`` (``* 1e3``). Surface NO2 chemiluminescence monitor interference (NOz)
  is left as-is per §4.4 / §10.
- PM2.5: ``h = sum_c w_c * compute_pm25(aero_table, aero_aconc)[0, j_c, i_c]`` ``[ug m^-3]``.

Time matching (§4.5)
--------------------
EPA AQS hourly values are hour-beginning averages in Local Standard Time (LST).
An observation stamped ``HH:00 LST`` at ``GMT offset`` (e.g. ``-5`` for EST)
converts to ``(HH - offset):00 UTC`` (``14:00 LST`` at ``GMT-5`` -> ``19:00 UTC``)
and matches the model hour ``h`` covering ``[t_h, t_h + 3600 s)`` UTC.
"""

from __future__ import annotations

import csv
import gzip
import io
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from ..cost import DEFAULT_SURFACE_ABS_FLOOR, compute_surface_sigma
from ..grid_map import LCCProjection, compute_point_weights

# EPA AQS Parameter Code -> model species metadata
# References: U.S. EPA AQS Code List (Parameter Codes):
#   44201 = Ozone (ppm)
#   42602 = Nitrogen dioxide (NO2) (ppb)
#   42101 = Carbon monoxide (ppm -> converted to ppbV per §4.4)
#   42401 = Sulfur dioxide (ppb)
#   88101 = PM2.5 - Local Conditions (FRM/FEM, ug/m3 LC)
#   88502 = Acceptable PM2.5 AQI & Speciation Mass (optional non-FRM, ug/m3 LC)
AQS_SPECIES_SPEC: dict[str, dict[str, Any]] = {
    "O3": {
        "param_codes": ("44201",),
        "model_species": "O3",
        "field_source": "aconc",
        "units": "ppbV",
        "model_scale": 1.0e3,  # model ppmV -> ppbV
    },
    "NO2": {
        "param_codes": ("42602",),
        "model_species": "NO2",
        "field_source": "aconc",
        "units": "ppbV",
        "model_scale": 1.0e3,
    },
    "CO": {
        "param_codes": ("42101",),
        "model_species": "CO",
        "field_source": "aconc",
        "units": "ppbV",
        "model_scale": 1.0e3,
    },
    "SO2": {
        "param_codes": ("42401",),
        "model_species": "SO2",
        "field_source": "aconc",
        "units": "ppbV",
        "model_scale": 1.0e3,
    },
    "PM25": {
        "param_codes": ("88101",),
        "non_frm_param_codes": ("88502",),
        "model_species": None,
        "field_source": "pm25",
        "units": "ug m^-3",
        "model_scale": 1.0,
    },
}


@dataclass(frozen=True)
class AQSRecord:
    """Single parsed (or POC-averaged) EPA AQS hourly observation in canonical output units."""

    species: str          # Canonical key: O3 | NO2 | CO | SO2 | PM25
    param_code: str       # 5-digit AQS Parameter Code
    site_id: str          # State-County-Site-POC (raw) or State-County-Site (POC-averaged)
    lat: float            # [deg N]
    lon: float            # [deg E]
    time_utc: float       # Hour-beginning Unix epoch [s] UTC
    value: float          # Observation in operator units (ppbV or ug m^-3)
    units: str            # Target units string
    n_pocs: int = 1       # Number of collocated POCs averaged into this site-hour record


def _site_key_without_poc(site_id: str) -> str:
    """Strip trailing ``-POC`` from ``SS-CCC-NNNN-POC`` -> ``SS-CCC-NNNN``."""
    parts = str(site_id).split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else str(site_id)


def filter_and_average_aqs_records(
    records: Sequence[AQSRecord],
    *,
    abs_floor_by_species: Mapping[str, float] | None = None,
) -> tuple[list[AQSRecord], dict[str, int]]:
    """Drop values strictly below ``-abs_floor`` per species and average collocated POCs per site-hour.

    Ordering:
      1. Drop records with ``value < -abs_floor`` for their species (so bad negative
         glitches do not contaminate collocated averages).
      2. Group remaining records by ``(species, state-county-site, time_utc)`` and
         average ``value``, ``lat``, and ``lon`` across collocated POCs, recording
         ``n_pocs`` on the merged :class:`AQSRecord`.

    Returns:
        ``(merged_records, stats)`` with counts ``input_records``, ``dropped_below_neg_floor``,
        ``pocs_collapsed``, and ``output_site_hours``.
    """
    floors = dict(DEFAULT_SURFACE_ABS_FLOOR)
    if abs_floor_by_species:
        for k, v in abs_floor_by_species.items():
            floors[str(k).strip().upper()] = float(v)

    dropped_neg = 0
    grouped: dict[tuple[str, str, float], list[AQSRecord]] = {}
    for rec in records:
        sp = rec.species.upper()
        floor = float(floors.get(sp, 0.0))
        if rec.value < -floor:
            dropped_neg += 1
            continue
        skey = _site_key_without_poc(rec.site_id)
        grouped.setdefault((sp, skey, float(rec.time_utc)), []).append(rec)

    merged: list[AQSRecord] = []
    pocs_collapsed = 0
    for (sp, skey, t_utc) in sorted(grouped.keys()):
        grp = grouped[(sp, skey, t_utc)]
        n_grp = len(grp)
        if n_grp > 1:
            pocs_collapsed += n_grp - 1
        merged.append(
            AQSRecord(
                species=sp,
                param_code=grp[0].param_code,
                site_id=skey,
                lat=float(np.mean([r.lat for r in grp])),
                lon=float(np.mean([r.lon for r in grp])),
                time_utc=t_utc,
                value=float(np.mean([r.value for r in grp])),
                units=grp[0].units,
                n_pocs=sum(int(r.n_pocs) for r in grp),
            )
        )

    stats = {
        "input_records": len(records),
        "dropped_below_neg_floor": dropped_neg,
        "pocs_collapsed": pocs_collapsed,
        "output_site_hours": len(merged),
    }
    return merged, stats


def _parse_date_time(date_str: str, time_str: str) -> datetime:
    """Parse ``YYYY-MM-DD`` + ``HH:MM`` (or ``HH:MM:SS``) into a naive UTC datetime."""
    ds = date_str.strip()
    ts = time_str.strip()
    if len(ts) == 5:  # HH:MM
        dt = datetime.strptime(f"{ds} {ts}", "%Y-%m-%d %H:%M")
    elif len(ts) == 8:  # HH:MM:SS
        dt = datetime.strptime(f"{ds} {ts}", "%Y-%m-%d %H:%M:%S")
    elif len(ts) == 4 and ts.isdigit():  # HHMM
        dt = datetime.strptime(f"{ds} {ts}", "%Y-%m-%d %H%M")
    else:
        raise ValueError(f"Unrecognized AQS time format: date={date_str!r}, time={time_str!r}.")
    return dt.replace(tzinfo=timezone.utc)


def aqs_local_to_utc_epoch(
    date_local: str,
    time_local: str,
    gmt_offset_hours: float,
) -> float:
    """Convert AQS Local Standard Time (hour-beginning) to UTC Unix epoch seconds (§4.5).

    Example (Test 8): ``2022-07-01``, ``14:00`` at ``gmt_offset_hours = -5.0``
    (GMT-5 / EST) maps to ``2022-07-01 19:00:00 UTC``.
    """
    dt_local = _parse_date_time(date_local, time_local)
    dt_utc = dt_local - timedelta(hours=float(gmt_offset_hours))
    return float(dt_utc.timestamp())


def aqs_gmt_to_utc_epoch(date_gmt: str, time_gmt: str) -> float:
    """Parse AQS ``Date GMT`` and ``Time GMT`` (hour-beginning) to UTC Unix epoch seconds."""
    return float(_parse_date_time(date_gmt, time_gmt).timestamp())


def map_utc_to_model_hour(
    time_utc: np.ndarray | float,
    hour_start_epochs: np.ndarray,
    *,
    tstep_sec: float = 3600.0,
) -> np.ndarray:
    """Map UTC epoch timestamp(s) to model hour index ``h`` covering ``[t_h, t_h + tstep_sec)``.

    Returns integer indices of shape matching ``time_utc`` with ``-1`` for
    timestamps outside the model run window.
    """
    t = np.asarray(time_utc, dtype=np.float64)
    starts = np.asarray(hour_start_epochs, dtype=np.float64).ravel()
    if starts.size == 0:
        return np.full(t.shape, -1, dtype=np.int32)
    idx = np.searchsorted(starts, t, side="right") - 1
    in_range = (idx >= 0) & (idx < starts.size)
    safe_idx = np.where(in_range, idx, 0)
    within_step = in_range & (t >= starts[safe_idx]) & (t < starts[safe_idx] + float(tstep_sec))
    return np.where(within_step, safe_idx, -1).astype(np.int32)


def _convert_aqs_unit(value: float, raw_unit: str, target_species: str) -> float:
    """Convert raw AQS ``Sample Measurement`` into operator units (``ppbV`` or ``ug m^-3``)."""
    u = raw_unit.strip().lower()
    sp = target_species.upper()
    if sp in ("O3", "NO2", "CO", "SO2"):
        if u in ("parts per million", "ppm", "ppmv"):
            return float(value) * 1.0e3
        if u in ("parts per billion", "ppb", "ppbv"):
            return float(value)
        if u in ("parts per trillion", "ppt", "pptv"):
            return float(value) * 1.0e-3
        raise ValueError(
            f"Unsupported AQS gas unit {raw_unit!r} for species {sp!r} "
            "(expected Parts per million / Parts per billion / Parts per trillion)."
        )
    if sp == "PM25":
        if "microgram" in u or u in ("ug/m3", "ug m^-3", "ug/m^3"):
            return float(value)
        raise ValueError(
            f"Unsupported AQS PM2.5 unit {raw_unit!r} (expected Micrograms/cubic meter)."
        )
    raise ValueError(f"Unsupported AQS species {target_species!r}.")


def _iter_csv_text_streams(path: Path) -> Iterator[io.TextIOBase]:
    """Yield text streams for ``.csv``, ``.csv.gz``, or ``.csv`` entries inside ``.zip``."""
    suf = path.suffix.lower()
    if suf == ".gz":
        with gzip.open(path, mode="rt", encoding="utf-8-sig", newline="") as fh:
            yield fh
    elif suf == ".zip":
        with zipfile.ZipFile(path, mode="r") as zf:
            for member in sorted(zf.namelist()):
                if member.lower().endswith(".csv") and not member.startswith("__MACOSX"):
                    with zf.open(member, mode="r") as raw:
                        with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as fh:
                            yield fh
    else:
        with path.open(mode="r", encoding="utf-8-sig", newline="") as fh:
            yield fh


def _normalize_row(raw_row: Mapping[str, str | None]) -> dict[str, str]:
    """Normalize CSV column header whitespace/case into canonical lookup keys."""
    return {
        str(k).strip().lower(): (str(v).strip() if v is not None else "")
        for k, v in raw_row.items()
        if k is not None
    }


def read_aqs_csv_file(
    path: str | Path,
    *,
    species: Sequence[str] = ("O3", "NO2", "CO", "SO2", "PM25"),
    include_non_frm_pm25: bool = False,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
    drop_qualified: bool = False,
) -> tuple[list[AQSRecord], dict[str, int]]:
    """Read an EPA AQS hourly CSV (or ``.csv.gz`` / ``.zip``) using Python stdlib ``csv``.

    Args:
        path: Path to CSV/GZ/ZIP file.
        species: Requested canonical species names (subset of ``O3, NO2, CO, SO2, PM25``).
        include_non_frm_pm25: If ``True``, also accept AQS parameter code ``88502`` for PM2.5.
        t_min_utc: Optional inclusive lower UTC epoch bound ``[s]`` for fast filtering.
        t_max_utc: Optional exclusive upper UTC epoch bound ``[s]`` for fast filtering.
        drop_qualified: If ``True``, skip rows with a non-empty ``Qualifier`` column.

    Returns:
        ``(records, stats)`` where ``stats`` counts total rows, accepted, and skipped.
    """
    code_to_species: dict[str, str] = {}
    for sp_raw in species:
        sp = str(sp_raw).strip().upper()
        if sp not in AQS_SPECIES_SPEC:
            raise ValueError(
                f"Unknown AQS species {sp_raw!r}; expected subset of {sorted(AQS_SPECIES_SPEC)}."
            )
        spec = AQS_SPECIES_SPEC[sp]
        for code in spec["param_codes"]:
            code_to_species[code] = sp
        if sp == "PM25" and include_non_frm_pm25:
            for code in spec.get("non_frm_param_codes", ()):
                code_to_species[code] = sp

    records: list[AQSRecord] = []
    stats = {"rows_total": 0, "rows_accepted": 0, "rows_invalid": 0, "rows_out_of_time": 0}
    p = Path(path).expanduser()

    # Precompute allowed YYYY-MM-DD GMT dates when [t_min_utc, t_max_utc) is given
    # so full-year US AQS files (~10M rows) skip out-of-window rows without strptime.
    allowed_gmt_dates: set[str] | None = None
    if t_min_utc is not None and t_max_utc is not None and float(t_max_utc) > float(t_min_utc):
        d0 = datetime.fromtimestamp(float(t_min_utc), tz=timezone.utc).date()
        d1 = datetime.fromtimestamp(float(t_max_utc) - 1.0e-6, tz=timezone.utc).date()
        allowed_gmt_dates = set()
        cur = d0
        while cur <= d1:
            allowed_gmt_dates.add(cur.isoformat())
            cur += timedelta(days=1)

    for stream in _iter_csv_text_streams(p):
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None:
            continue
        col_idx = {str(h).strip().lower(): i for i, h in enumerate(header)}
        idx_pcode = col_idx.get("parameter code", -1)
        idx_val = col_idx.get("sample measurement", -1)
        idx_lat = col_idx.get("latitude", -1)
        idx_lon = col_idx.get("longitude", -1)
        idx_unit = col_idx.get("units of measure", -1)
        idx_qual = col_idx.get("qualifier", -1)
        idx_dgmt = col_idx.get("date gmt", -1)
        idx_tgmt = col_idx.get("time gmt", -1)
        idx_dloc = col_idx.get("date local", -1)
        idx_tloc = col_idx.get("time local", -1)
        idx_goff = col_idx.get("gmt offset", col_idx.get("gmt_offset", col_idx.get("utc offset", -1)))
        idx_st = col_idx.get("state code", -1)
        idx_cty = col_idx.get("county code", -1)
        idx_site = col_idx.get("site num", -1)
        idx_poc = col_idx.get("poc", -1)

        if idx_pcode < 0 or idx_val < 0 or idx_lat < 0 or idx_lon < 0:
            continue

        use_fast_gmt = (allowed_gmt_dates is not None) and (idx_dgmt >= 0) and (idx_tgmt >= 0)
        n_cols_min = max(idx_pcode, idx_val, idx_lat, idx_lon)

        for raw_cells in reader:
            stats["rows_total"] += 1
            if len(raw_cells) <= n_cols_min:
                stats["rows_invalid"] += 1
                continue

            if use_fast_gmt:
                dg_raw = raw_cells[idx_dgmt].strip()
                if dg_raw and dg_raw not in allowed_gmt_dates:  # type: ignore[operator]
                    stats["rows_out_of_time"] += 1
                    continue

            pcode = raw_cells[idx_pcode].strip()
            if pcode not in code_to_species:
                continue
            sp = code_to_species[pcode]

            if drop_qualified and idx_qual >= 0 and raw_cells[idx_qual].strip():
                stats["rows_invalid"] += 1
                continue

            try:
                val_raw = float(raw_cells[idx_val])
                lat = float(raw_cells[idx_lat])
                lon = float(raw_cells[idx_lon])
            except ValueError:
                stats["rows_invalid"] += 1
                continue

            if not (np.isfinite(val_raw) and np.isfinite(lat) and np.isfinite(lon)):
                stats["rows_invalid"] += 1
                continue

            # Resolve UTC timestamp (hour-beginning)
            date_gmt = raw_cells[idx_dgmt].strip() if idx_dgmt >= 0 else ""
            time_gmt = raw_cells[idx_tgmt].strip() if idx_tgmt >= 0 else ""
            date_loc = raw_cells[idx_dloc].strip() if idx_dloc >= 0 else ""
            time_loc = raw_cells[idx_tloc].strip() if idx_tloc >= 0 else ""
            gmt_off_str = raw_cells[idx_goff].strip() if idx_goff >= 0 else ""
            try:
                if date_gmt and time_gmt:
                    t_utc = aqs_gmt_to_utc_epoch(date_gmt, time_gmt)
                elif date_loc and time_loc and gmt_off_str:
                    t_utc = aqs_local_to_utc_epoch(date_loc, time_loc, float(gmt_off_str))
                else:
                    stats["rows_invalid"] += 1
                    continue
            except ValueError:
                stats["rows_invalid"] += 1
                continue

            if t_min_utc is not None and t_utc < float(t_min_utc):
                stats["rows_out_of_time"] += 1
                continue
            if t_max_utc is not None and t_utc >= float(t_max_utc):
                stats["rows_out_of_time"] += 1
                continue

            raw_unit = raw_cells[idx_unit].strip() if idx_unit >= 0 else ""
            val_conv = _convert_aqs_unit(val_raw, raw_unit, sp)

            state = (raw_cells[idx_st].strip() if idx_st >= 0 else "00").zfill(2)
            county = (raw_cells[idx_cty].strip() if idx_cty >= 0 else "000").zfill(3)
            site = (raw_cells[idx_site].strip() if idx_site >= 0 else "0000").zfill(4)
            poc = (raw_cells[idx_poc].strip() if idx_poc >= 0 else "1") or "1"
            site_id = f"{state}-{county}-{site}-{poc}"

            records.append(
                AQSRecord(
                    species=sp,
                    param_code=pcode,
                    site_id=site_id,
                    lat=lat,
                    lon=lon,
                    time_utc=t_utc,
                    value=val_conv,
                    units=str(AQS_SPECIES_SPEC[sp]["units"]),
                )
            )
            stats["rows_accepted"] += 1

    return records, stats


def read_aqs_directory(
    input_dir: str | Path,
    *,
    species: Sequence[str] = ("O3", "NO2", "CO", "SO2", "PM25"),
    include_non_frm_pm25: bool = False,
    t_min_utc: float | None = None,
    t_max_utc: float | None = None,
    drop_qualified: bool = False,
) -> tuple[list[AQSRecord], dict[str, int]]:
    """Read all ``.csv``, ``.csv.gz``, and ``.zip`` AQS hourly files in ``input_dir``."""
    base = Path(input_dir).expanduser()
    if base.is_file():
        files = [base]
    elif base.is_dir():
        files = sorted(
            p
            for p in base.iterdir()
            if p.is_file()
            and (
                p.name.lower().endswith(".csv")
                or p.name.lower().endswith(".csv.gz")
                or p.name.lower().endswith(".zip")
            )
        )
    else:
        raise FileNotFoundError(f"AQS input_dir not found: {base}")

    all_records: list[AQSRecord] = []
    totals = {"files": len(files), "rows_total": 0, "rows_accepted": 0, "rows_invalid": 0, "rows_out_of_time": 0}
    for fp in files:
        recs, st = read_aqs_csv_file(
            fp,
            species=species,
            include_non_frm_pm25=include_non_frm_pm25,
            t_min_utc=t_min_utc,
            t_max_utc=t_max_utc,
            drop_qualified=drop_qualified,
        )
        all_records.extend(recs)
        for k in ("rows_total", "rows_accepted", "rows_invalid", "rows_out_of_time"):
            totals[k] += st[k]
    return all_records, totals


def build_aqs_hourly_operators(
    records: Sequence[AQSRecord],
    *,
    proj: LCCProjection,
    hour_start_epochs: np.ndarray,
    species_list: Sequence[str],
    species_index_map: Mapping[str, int],
    horizontal: str = "nearest",
    boundary_cells: int = 3,
    error_cfg: Mapping[str, Any] | None = None,
    weight: float = 1.0,
) -> dict[str, list[dict[str, Any]]]:
    """Build unpadded per-hour sparse operators for each requested AQS species.

    Returns:
        Mapping ``product_name -> list_of_n_hours_dicts``, where ``product_name``
        is ``f"surface_aqs_{sp}"`` and each hourly dict contains unpadded arrays
        ready for :func:`~cmaq_jax.obs.batch.pad_obs_batch`.
    """
    n_hours = int(np.asarray(hour_start_epochs).size)
    err = dict(error_cfg or {})
    rel = float(err.get("rel", 0.1))
    abs_floor_cfg = err.get("abs_floor")

    out: dict[str, list[dict[str, Any]]] = {}
    for sp_raw in species_list:
        sp = str(sp_raw).strip().upper()
        spec = AQS_SPECIES_SPEC[sp]
        prod_name = f"surface_aqs_{sp}"
        field_source = str(spec["field_source"])
        model_scale = float(spec["model_scale"])
        if field_source == "aconc":
            m_spc = str(spec["model_species"])
            if m_spc not in species_index_map:
                raise ValueError(
                    f"Model species {m_spc!r} required by surface_aqs({sp}) not found in grid species_names."
                )
            spc_idx = int(species_index_map[m_spc])
        else:
            spc_idx = -1

        if isinstance(abs_floor_cfg, Mapping):
            sp_floor = abs_floor_cfg.get(sp)
        elif abs_floor_cfg is not None:
            sp_floor = float(abs_floor_cfg)
        else:
            sp_floor = None

        sp_recs_raw = [r for r in records if r.species == sp]
        sp_floor_eff = (
            float(sp_floor) if sp_floor is not None else float(DEFAULT_SURFACE_ABS_FLOOR[sp])
        )
        sp_recs, _ = filter_and_average_aqs_records(
            sp_recs_raw,
            abs_floor_by_species={sp: sp_floor_eff},
        )
        per_hour_recs: list[list[AQSRecord]] = [[] for _ in range(n_hours)]
        if sp_recs:
            t_arr = np.asarray([r.time_utc for r in sp_recs], dtype=np.float64)
            h_idx = map_utc_to_model_hour(t_arr, hour_start_epochs)
            for rec, h in zip(sp_recs, h_idx):
                if 0 <= int(h) < n_hours:
                    per_hour_recs[int(h)].append(rec)

        hourly_ops: list[dict[str, Any]] = []
        for h in range(n_hours):
            h_recs = per_hour_recs[h]
            if not h_recs:
                hourly_ops.append(
                    {
                        "y": np.zeros((0,), dtype=np.float64),
                        "sigma": np.zeros((0,), dtype=np.float64),
                        "row": np.zeros((0,), dtype=np.int32),
                        "flat_idx": np.zeros((0,), dtype=np.int32),
                        "w": np.zeros((0,), dtype=np.float64),
                        "offset": np.zeros((0,), dtype=np.float64),
                        "lat": np.zeros((0,), dtype=np.float64),
                        "lon": np.zeros((0,), dtype=np.float64),
                        "time_utc": np.zeros((0,), dtype=np.float64),
                        "cell_j": np.zeros((0,), dtype=np.int32),
                        "cell_i": np.zeros((0,), dtype=np.int32),
                        "n_pixels": np.zeros((0,), dtype=np.int32),
                        "site_id": np.zeros((0,), dtype=str),
                        "product": prod_name,
                        "species_index": spc_idx,
                        "field_source": field_source,
                        "operator_kind": "point",
                        "weight": float(weight),
                        "units": str(spec["units"]),
                        "is_surface": True,
                    }
                )
                continue

            lats = np.asarray([r.lat for r in h_recs], dtype=np.float64)
            lons = np.asarray([r.lon for r in h_recs], dtype=np.float64)
            pw = compute_point_weights(
                proj,
                lats,
                lons,
                horizontal=horizontal,
                boundary_cells=boundary_cells,
            )
            acc = pw.obs_indices
            y_acc = np.asarray([h_recs[int(i)].value for i in acc], dtype=np.float64)
            sig_acc = compute_surface_sigma(y_acc, species=sp, rel=rel, abs_floor=sp_floor)
            lat_acc = lats[acc]
            lon_acc = lons[acc]
            t_acc = np.asarray([h_recs[int(i)].time_utc for i in acc], dtype=np.float64)
            sid_acc = np.asarray([h_recs[int(i)].site_id for i in acc], dtype=str)
            npoc_acc = np.asarray([h_recs[int(i)].n_pocs for i in acc], dtype=np.int32)

            # Layer 0 flat index into (nz, ny, nx) (also valid for 2D layer-0 pm25 (ny, nx))
            flat_idx = (pw.j_idx.astype(np.int32) * int(proj.nx) + pw.i_idx.astype(np.int32)).astype(
                np.int32
            )
            w_scaled = pw.weight * model_scale

            hourly_ops.append(
                {
                    "y": y_acc,
                    "sigma": sig_acc,
                    "row": pw.row.astype(np.int32),
                    "flat_idx": flat_idx,
                    "w": w_scaled.astype(np.float64),
                    "offset": np.zeros_like(y_acc),
                    "lat": lat_acc,
                    "lon": lon_acc,
                    "time_utc": t_acc,
                    "cell_j": pw.cell_j.astype(np.int32),
                    "cell_i": pw.cell_i.astype(np.int32),
                    "n_pixels": npoc_acc,
                    "site_id": sid_acc,
                    "product": prod_name,
                    "species_index": spc_idx,
                    "field_source": field_source,
                    "operator_kind": "point",
                    "weight": float(weight),
                    "units": str(spec["units"]),
                    "is_surface": True,
                }
            )
        out[prod_name] = hourly_ops
    return out
