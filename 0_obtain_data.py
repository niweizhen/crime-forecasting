"""Stage 0: Download and validate public LAPD, GIS, ACS, environment, and temporal inputs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))

from common_utils import frame_index, half_day_start  # noqa: E402


# ----------------------------- manual configuration -----------------------------
DOWNLOAD_LAPD = True
DOWNLOAD_GIS = True
DOWNLOAD_ACS = True
DOWNLOAD_ENVIRONMENT = True
DOWNLOAD_TEMPORAL = True

STUDY_START = "2019-01-01"
STUDY_END_EXCLUSIVE = "2024-01-01"

SOCRATA_HOST = "https://data.lacity.org"
LAPD_SOCRATA_GROUPS = {
    "crime": ["63jg-8b9z", "2nrs-mtv8"],
    "calls_for_service": ["r4ka-x5je", "84iq-i2r6", "cibt-wiru", "u6ri-98iw", "uq7m-rynj"],
    "arrests": ["yru6-6re4", "amvf-fr72"],
}
RIPA_SOURCES = {"incident": "5gp9-8nrb", "person": "bwdf-y5fe"}
RD_SERVICE_URL = "https://maps.lacity.org/lahub/rest/services/LAPD/MapServer/4"
STATIONS_SERVICE_URL = "https://maps.lacity.org/lahub/rest/services/LAPD/MapServer/0"

ACS_YEARS = [2019, 2020, 2021]
ACS_STATE = "06"
ACS_COUNTY = "037"
ACS_API_VARIABLES = [
    "NAME", "B01001_001E", "B01001_026E", "B01002_002E", "B01002_003E",
    "B02001_001E", "B02001_002E", "B02001_003E", "B02001_004E", "B02001_005E",
    "B02001_006E", "B02001_007E", "B23025_001E", "B23025_003E", "B23025_004E",
    "B23025_005E", "B23025_006E", "B23025_007E", "B19013_001E", "B15003_002E",
    "B15003_017E", "B15003_001E", "B15003_022E", "B15003_024E", "B12001_001E",
    "B12001_002E", "B12001_003E", "B12001_004E", "B12001_009E", "B12001_010E",
    "B12001_011E", "B12001_012E", "B12001_013E", "B12001_018E", "B12001_019E",
]

ENV_URLS = {
    "city_boundary": ("original-city-multipolygons-v1", "https://raw.githubusercontent.com/Ariadnaaz/DL-crime-forecasting-mobility/v1.0/city_multipolygons.geojson"),
    "buildings": ("lariac6-buildings-2020", "https://apps.gis.lacounty.gov/static/hub/lariac_documents/LARIAC6/LARIAC6_Buildings_2020.gdb.zip"),
    "osm": ("geofabrik-southern-california-200101-shp", "https://download.geofabrik.de/north-america/us/california/socal-200101-free.shp.zip"),
}
BUSINESS_SOURCE_ID = "6rrh-rzua"
WEATHER_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    "?latitude=33.9425&longitude=-118.4081&start_date=2019-01-01&end_date=2023-12-31"
    "&hourly=temperature_2m,precipitation,relative_humidity_2m,wind_speed_10m,cloud_cover"
    "&timezone=America%2FLos_Angeles"
)
MAJOR_EVENTS_SOURCE_ID = "8spw-3fhx"
# --------------------------------------------------------------------------------


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _download_url(url: str, destination: Path, source_id: str, timeout: int = 120) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    sidecar = destination.with_suffix(destination.suffix + ".provenance.json")
    if destination.exists() and sidecar.exists():
        try:
            old = json.loads(sidecar.read_text(encoding="utf-8"))
            if old.get("complete") and old.get("sha256") == _sha256_file(destination) and old.get("bytes") == destination.stat().st_size:
                print(f"[skip] {source_id}: {destination.name}")
                return {**old, "skipped": True}
        except (OSError, ValueError, KeyError):
            pass

    part = destination.with_suffix(destination.suffix + ".part")
    if destination.exists() and not part.exists():
        os.replace(destination, part)
    existing = part.stat().st_size if part.exists() else 0
    headers = {"Accept-Encoding": "identity"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    resp = requests.get(url, headers=headers, timeout=timeout, stream=True)
    if resp.status_code == 416 and existing:
        resp.close()
        existing = 0
        resp = requests.get(url, headers={"Accept-Encoding": "identity"}, timeout=timeout, stream=True)
    if resp.status_code not in (200, 206):
        resp.raise_for_status()
    append = existing > 0 and resp.status_code == 206
    if not append:
        existing = 0

    content_enc = resp.headers.get("content-encoding", "").lower()
    is_compressed = content_enc not in {"", "identity"}
    content_range = resp.headers.get("content-range", "")
    expected_bytes = None
    if not is_compressed and "/" in content_range:
        try:
            expected_bytes = int(content_range.rsplit("/", 1)[1])
        except ValueError:
            expected_bytes = None
    if not is_compressed and expected_bytes is None and resp.headers.get("content-length"):
        expected_bytes = existing + int(resp.headers["content-length"])

    print(f"[start] {source_id}: {destination.name}", flush=True)
    current = existing
    with part.open("ab" if append else "wb") as fh:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                fh.write(chunk)
                current += len(chunk)
    actual = part.stat().st_size
    record = {
        "source_id": source_id,
        "url": url,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(destination),
        "sha256": _sha256_file(part),
        "bytes": actual,
        "expected_bytes": expected_bytes,
        "complete": expected_bytes is None or actual == expected_bytes,
    }
    if not record["complete"]:
        raise RuntimeError(f"Incomplete download at {part}: {actual} != {expected_bytes}")
    os.replace(part, destination)
    sidecar.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _validate_and_download(url: str, path: Path, source_id: str, kind: str) -> None:
    record = _download_url(url, path, source_id)
    if kind == "csv":
        with path.open("r", encoding="utf-8-sig", newline="", errors="strict") as fh:
            if not next(csv.reader(fh), None):
                raise RuntimeError(f"Empty CSV header: {path}")
    elif kind == "json":
        json.loads(path.read_text(encoding="utf-8"))
    elif kind == "geojson":
        if json.loads(path.read_text(encoding="utf-8")).get("type") != "FeatureCollection":
            raise RuntimeError(f"Invalid GeoJSON FeatureCollection: {path}")
    elif kind == "zip":
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise RuntimeError(f"Corrupted ZIP archive: {path}")
    print(f"[{'skip' if record.get('skipped') else 'done'}] {path.name}")


def _write_derived_csv(frame: pd.DataFrame, destination: Path, source_id: str) -> None:
    sidecar = destination.with_suffix(destination.suffix + ".raw.json")
    if destination.exists() and sidecar.exists():
        try:
            rec = json.loads(sidecar.read_text(encoding="utf-8"))
            if rec.get("source_id") == source_id and rec.get("sha256") == _sha256_file(destination):
                print(f"[skip] {source_id}: {destination.name}")
                return
        except (OSError, ValueError):
            pass
    part = destination.with_suffix(destination.suffix + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(part, index=False, encoding="utf-8-sig")
    os.replace(part, destination)
    sidecar.write_text(
        json.dumps({"source_id": source_id, "sha256": _sha256_file(destination), "rows": int(len(frame))}, indent=2),
        encoding="utf-8",
    )
    print(f"[derived] {source_id}: {destination.name} rows={len(frame)}")


# ---------------------------------------------------------------------------
# Sequential Pipeline Execution
# ---------------------------------------------------------------------------
failures: list[str] = []

if DOWNLOAD_LAPD:
    for group, source_ids in LAPD_SOCRATA_GROUPS.items():
        for sid in source_ids:
            try:
                _validate_and_download(f"{SOCRATA_HOST}/api/views/{sid}/rows.csv?accessType=DOWNLOAD", DATA / group / f"{sid}.csv", sid, "csv")
                _validate_and_download(f"{SOCRATA_HOST}/api/views/{sid}", DATA / group / f"{sid}.metadata.json", f"{sid}:metadata", "json")
            except Exception as err:
                failures.append(f"{group}/{sid}: {err}")
    for key, sid in RIPA_SOURCES.items():
        try:
            _validate_and_download(f"{SOCRATA_HOST}/api/views/{sid}/rows.csv?accessType=DOWNLOAD", DATA / "ripa" / f"{key}_{sid}.csv", sid, "csv")
            _validate_and_download(f"{SOCRATA_HOST}/api/views/{sid}", DATA / "ripa" / f"{key}_{sid}.metadata.json", f"{sid}:metadata", "json")
        except Exception as err:
            failures.append(f"ripa/{key}: {err}")

if DOWNLOAD_GIS:
    try:
        rd_dest = DATA / "police_geography" / "reporting_districts.geojson"
        rd_sidecar = rd_dest.with_suffix(rd_dest.suffix + ".provenance.json")
        already_ok = False
        if rd_dest.exists() and rd_sidecar.exists():
            try:
                old_rd = json.loads(rd_sidecar.read_text(encoding="utf-8"))
                already_ok = bool(old_rd.get("complete") and old_rd.get("sha256") == _sha256_file(rd_dest))
            except (OSError, ValueError):
                already_ok = False
        if already_ok:
            print(f"[skip] lapd-rd: {rd_dest.name}")
        else:
            count = int(requests.get(f"{RD_SERVICE_URL}/query", params={"where": "1=1", "returnCountOnly": "true", "f": "json"}, timeout=60).json()["count"])
            features = []
            for offset in range(0, count, 1000):
                page = rd_dest.parent / "reporting_districts.pages" / f"page_{offset:06d}.geojson"
                q = urlencode({"where": "1=1", "outFields": "*", "returnGeometry": "true", "f": "geojson", "resultOffset": offset, "resultRecordCount": 1000, "orderByFields": "OBJECTID ASC"})
                _download_url(f"{RD_SERVICE_URL}/query?{q}", page, f"lapd-rd:{offset}")
                features.extend(json.loads(page.read_text(encoding="utf-8")).get("features", []))
            part = rd_dest.with_suffix(".geojson.part")
            part.write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False), encoding="utf-8")
            os.replace(part, rd_dest)
            rd_sidecar.write_text(json.dumps({"source_id": "lapd-mapserver-layer-4", "feature_count": count, "sha256": _sha256_file(rd_dest), "complete": True}, indent=2), encoding="utf-8")
            print(f"[done] Reporting Districts features={count}")
    except Exception as err:
        failures.append(f"gis: {err}")

if DOWNLOAD_ACS:
    try:
        key_file = DATA / "acs" / "census_api_key.txt"
        api_key = os.environ.get("CENSUS_API_KEY", "").strip() or (key_file.read_text(encoding="utf-8").strip() if key_file.exists() else "")
        for year in ACS_YEARS:
            dest = DATA / "acs" / f"acs5_{year}.json"
            if not dest.exists():
                if not api_key:
                    raise RuntimeError(f"Missing Census API key at {key_file} or CENSUS_API_KEY env var.")
                params = urlencode({"get": ",".join(ACS_API_VARIABLES), "for": "block group:*", "in": f"state:{ACS_STATE} county:{ACS_COUNTY} tract:*", "key": api_key})
                _validate_and_download(f"https://api.census.gov/data/{year}/acs/acs5?{params}", dest, f"acs5-{year}", "json")
            else:
                print(f"[skip] acs5-{year}: {dest.name}")
            _validate_and_download(f"https://www2.census.gov/geo/tiger/TIGER{year}/BG/tl_{year}_{ACS_STATE}_bg.zip", DATA / "acs" / f"tiger_bg_{year}.zip", f"tiger-bg-{year}", "zip")
    except Exception as err:
        failures.append(f"acs: {err}")

if DOWNLOAD_ENVIRONMENT:
    try:
        _validate_and_download(ENV_URLS["city_boundary"][1], DATA / "grid" / "city_multipolygons.geojson", ENV_URLS["city_boundary"][0], "geojson")
        _validate_and_download(ENV_URLS["buildings"][1], DATA / "environment" / "buildings_2020.gdb.zip", ENV_URLS["buildings"][0], "zip")
        _validate_and_download(ENV_URLS["osm"][1], DATA / "environment" / "socal_200101_free.shp.zip", ENV_URLS["osm"][0], "zip")
        _validate_and_download(f"{STATIONS_SERVICE_URL}/query?where=1%3D1&outFields=*&returnGeometry=true&f=geojson", DATA / "environment" / "lapd_stations.geojson", "lapd-stations", "geojson")
        _validate_and_download(f"{SOCRATA_HOST}/api/views/{BUSINESS_SOURCE_ID}/rows.csv?accessType=DOWNLOAD", DATA / "environment" / f"businesses_{BUSINESS_SOURCE_ID}.csv", BUSINESS_SOURCE_ID, "csv")
    except Exception as err:
        failures.append(f"environment: {err}")

if DOWNLOAD_TEMPORAL:
    try:
        t_dir = DATA / "temporal"
        frames = frame_index(STUDY_START, STUDY_END_EXCLUSIVE)
        cal = frames[["frame_start"]].copy()
        cal["frame_start"] = pd.to_datetime(cal["frame_start"])
        dates = cal["frame_start"].dt.date
        # Deterministic U.S. public holiday rules (2019-2023)
        from datetime import date, timedelta

        def _nth_wd(yr: int, mo: int, wd: int, n: int) -> date:
            first = date(yr, mo, 1)
            return first + timedelta(days=(wd - first.weekday()) % 7 + 7 * (n - 1))

        def _last_wd(yr: int, mo: int, wd: int) -> date:
            nxt = date(yr + 1, 1, 1) if mo == 12 else date(yr, mo + 1, 1)
            last = nxt - timedelta(days=1)
            return last - timedelta(days=(last.weekday() - wd) % 7)

        holidays: set[date] = set()
        for yr in range(2018, 2025):
            holidays.update({
                date(yr, 1, 1), _nth_wd(yr, 1, 0, 3), _nth_wd(yr, 2, 0, 3),
                _last_wd(yr, 5, 0), date(yr, 7, 4), _nth_wd(yr, 9, 0, 1),
                _nth_wd(yr, 10, 0, 2), date(yr, 11, 11), _nth_wd(yr, 11, 3, 4), date(yr, 12, 25),
            })
            if yr >= 2021:
                holidays.add(date(yr, 6, 19))
        import numpy as np

        wd = cal["frame_start"].dt.weekday.astype(float)
        doy = cal["frame_start"].dt.dayofyear.astype(float)
        cal["is_weekend"] = wd.ge(5).astype(float)
        cal["is_public_holiday"] = pd.Series([d in holidays for d in dates], index=cal.index).astype(float)
        cal["is_holiday_adjacent"] = pd.Series([any((d + timedelta(days=off)) in holidays for off in (-1, 1)) for d in dates], index=cal.index).astype(float)
        cal["is_half_day_pm"] = cal["frame_start"].dt.hour.ge(12).astype(float)
        cal["dow_sin"] = np.sin(2 * np.pi * wd / 7.0)
        cal["dow_cos"] = np.cos(2 * np.pi * wd / 7.0)
        cal["doy_sin"] = np.sin(2 * np.pi * (doy - 1.0) / 365.25)
        cal["doy_cos"] = np.cos(2 * np.pi * (doy - 1.0) / 365.25)
        _write_derived_csv(cal, t_dir / "calendar_frames_2019_2023.csv", "derived-us-la-calendar-v2")

        w_json = t_dir / "open_meteo_lax_hourly_2019_2023.json"
        _validate_and_download(WEATHER_URL, w_json, "open-meteo-lax-2019-2023", "json")
        hourly = json.loads(w_json.read_text(encoding="utf-8")).get("hourly", {})
        weather = pd.DataFrame({"time": hourly["time"]})
        for col in ["temperature_2m", "precipitation", "relative_humidity_2m", "wind_speed_10m", "cloud_cover"]:
            if col in hourly:
                weather[col] = hourly[col]
        _write_derived_csv(weather, t_dir / "weather_hourly_2019_2023.csv", "open-meteo-lax-2019-2023")
        _validate_and_download(f"{SOCRATA_HOST}/api/views/{MAJOR_EVENTS_SOURCE_ID}/rows.csv?accessType=DOWNLOAD", t_dir / f"major_events_{MAJOR_EVENTS_SOURCE_ID}.csv", MAJOR_EVENTS_SOURCE_ID, "csv")
    except Exception as err:
        failures.append(f"temporal: {err}")

if failures:
    raise RuntimeError("Data download failures:\n" + "\n".join(failures))
print("[Stage 0 complete] All enabled data sources verified.")
