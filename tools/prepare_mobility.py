"""Optional Advan Weekly Patterns intake. Produces isolated, observed grid-weeks only."""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/mobility/advan_weekly"
RELEASES = ROOT / "data/mobility/releases.csv"
OUTPUT = ROOT / "data/processed/mobility"
GRID = ROOT / "data/processed/study_v1/analysis_grid.geojson"
BOUNDARY = ROOT / "data/grid/city_multipolygons.geojson"
TAXONOMY = ROOT / "data/taxonomies/mobility_advan_v1.csv"
START, END = pd.Timestamp("2019-01-01"), pd.Timestamp("2024-01-01")
WEEKS = pd.date_range("2018-12-31", "2023-12-25", freq="W-MON")
GROUPS = ("const", "manu", "sale", "transp", "services", "educ", "health", "recr", "food", "public", "other")
NAMES = tuple("m_" + g for g in GROUPS)
BATCH = 10000
FIELDS = ("placekey", "top_category", "latitude", "longitude", "date_range_start", "visits_by_each_hour")
ALIASES = {"visits_for_each_hour":"visits_by_each_hour", "poi_id":"placekey"}


def read_batches(path):
    is_pq = path.suffix.lower() == ".parquet"
    if is_pq:
        pf = pq.ParquetFile(path)
        cols = pf.schema_arrow.names
    else:
        cols = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    selected = {}
    for col in cols:
        key = col.strip().lower()
        dest = ALIASES.get(key, key)
        if dest in FIELDS:
            if dest in selected.values():
                raise ValueError(f"{path.name}: duplicate columns for {dest}")
            selected[col] = dest
    missing = set(FIELDS) - set(selected.values())
    if missing:
        raise ValueError(f"{path.name}: missing {sorted(missing)}. Verify the Weekly Patterns version.")
    if is_pq:
        batches = (b.to_pandas() for b in pf.iter_batches(batch_size=BATCH, columns=list(selected)))
    else:
        batches = pd.read_csv(path, usecols=list(selected), chunksize=BATCH, dtype="string", encoding="utf-8-sig")
    for batch in batches:
        yield batch.rename(columns=selected).reset_index(drop=True)


def grid_mapper():
    # Grid corners are stored as lon/lat in the stage-1 GeoJSON. Recover
    # the metric origin and verify every retained cell before assigning POIs.
    import shapely
    from shapely.geometry import shape
    from pyproj import Transformer

    project = Transformer.from_crs(4326, 32611, always_xy=True)
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    cells = [f for f in grid["features"] if f["properties"]["analysis_keep"]]
    prop = pd.DataFrame([f["properties"] for f in cells])
    xy = np.asarray([f["geometry"]["coordinates"][0][:4] for f in cells])
    xs, ys = project.transform(xy[:,:,0], xy[:,:,1])
    size = 500
    x0 = round(np.median(xs.min(axis=1) - prop.col * size) / size) * size
    y1 = round(np.median(ys.max(axis=1) + prop.row * size) / size) * size
    if (not prop.grid_cell_size_m.eq(size).all()
            or not np.allclose(xs.mean(axis=1), x0+(prop.col+0.5)*size, atol=.01, rtol=0)
            or not np.allclose(ys.mean(axis=1), y1-(prop.row+0.5)*size, atol=.01, rtol=0)):
        raise ValueError("Grid does not match stage-1 EPSG:32611 500 m cells")
    lookup = np.full((prop.row.max()+1,prop.col.max()+1), -1, dtype=np.int64)
    lookup[prop.row,prop.col] = prop.grid_id
    payload = json.loads(BOUNDARY.read_text(encoding="utf-8"))
    collections = payload if isinstance(payload,list) else [payload]
    city = shapely.union_all([shape(f["geometry"]) for d in collections for f in d["features"]
                              if f["properties"].get("city","").lower() == "los angeles"])
    if city.is_empty or not city.is_valid:
        raise ValueError("Missing or invalid Los Angeles boundary")
    shapely.prepare(city)

    def assign(lon,lat):
        ok = shapely.intersects_xy(city,lon,lat)
        ids = np.full(len(lon),-1,dtype=np.int64)
        if ok.any():
            x,y = project.transform(lon[ok],lat[ok])
            j = np.floor((np.asarray(x)-x0)/size).astype(int)
            i = np.floor((y1-np.asarray(y))/size).astype(int)
            if ((i<0)|(i>=lookup.shape[0])|(j<0)|(j>=lookup.shape[1])).any() or (lookup[i,j]<0).any():
                raise ValueError("City point outside analysis grid, check CRS or boundary vintage")
            ids[ok] = lookup[i,j]
        return ids
    return assign


def half_days(values):
    if isinstance(values,str):
        values = json.loads(values)
    arr = np.asarray(values,dtype=np.float64)
    if arr.shape != (168,) or not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError("Expected 168 nonnegative finite hourly visits per POI-week")
    return arr.reshape(14,12).sum(axis=1)


def weekly(frame, start, release):
    # Deduplicate across shards only when all retained quantities agree.
    frame = frame.drop_duplicates()
    if frame.placekey.duplicated().any():
        raise ValueError(f"Conflicting duplicate POI-week for {start.date()}")
    n = frame.groupby(["grid_id","group"]).size().unstack(fill_value=0)
    frac = n.div(n.sum(axis=1),axis=0).to_numpy()
    entropy = -(frac * np.log(np.where(frac>0,frac,1))).sum(axis=1)
    hours = [f"h{i}" for i in range(14)]
    counts = frame.groupby(["grid_id","group"])[hours].sum()
    values = np.stack([counts[col].unstack(fill_value=0).reindex(
        index=n.index, columns=GROUPS, fill_value=0).to_numpy() for col in hours],axis=1)
    if not np.allclose(values.sum(axis=(0,2)),frame[hours].sum(axis=0).to_numpy(),rtol=1e-10):
        raise ValueError("Visit totals are not conserved")
    out = pd.DataFrame(values.reshape(-1,len(GROUPS)),columns=NAMES)
    out.insert(0,"grid_id",np.repeat(n.index.to_numpy(),14))
    out.insert(1,"frame_start",np.tile(pd.date_range(start,periods=14,freq="12h").to_numpy(),len(n)))
    out["m_entropy"] = np.repeat(entropy,14)
    out["m_poi_count"] = np.repeat(n.sum(axis=1).to_numpy(),14)
    unknown = frame.groupby("grid_id")["unmapped"].sum().reindex(n.index)
    out["m_unmapped_count"] = np.repeat(unknown.to_numpy(),14)
    out["week_start"] = start
    out["available_at"] = pd.Series(release, index=out.index, dtype="datetime64[ns]")
    return out.loc[(out.frame_start>=START)&(out.frame_start<END)].reset_index(drop=True)


def load_releases(path):
    if not path.exists():
        return {}
    df = pd.read_csv(path,dtype="string")
    # Timestamps in this local manifest are LA wall-clock time without offsets.
    releases = {}
    for week,at in zip(df["week_start"],df["available_at"]):
        if pd.isna(at):
            continue
        w,a = pd.Timestamp(week),pd.Timestamp(at)
        if (pd.isna(w) or pd.isna(a) or w.tzinfo or a.tzinfo or w.dayofweek!=0
                or w.normalize()!=w or a<w+pd.Timedelta(days=7) or w in releases):
            raise ValueError("Expected unique Monday and known local publication time after week end")
        releases[w] = a
    return releases


def prepare(raw=RAW, output=OUTPUT, releases=RELEASES):
    files = sorted(p for p in raw.rglob("*") if p.is_file() and p.name.lower().endswith(
        (".csv",".csv.gz",".parquet")))
    if not files:
        print(f"No Weekly Patterns exports under {raw}. No output created.")
        return None
    release_map = load_releases(releases)
    assign = grid_mapper()
    table = pd.read_csv(TAXONOMY,encoding="utf-8-sig")
    if table.top_category.duplicated().any() or set(table.group)!=set(GROUPS):
        raise ValueError("Invalid mobility category mapping")
    mapping = dict(zip(table.top_category,table.group))
    output.mkdir(parents=True,exist_ok=True)
    stats = Counter()
    stage = 0
    log = []
    with tempfile.TemporaryDirectory(dir=output,prefix="staging-") as work:
        folder = Path(work)
        result = folder/"result"
        result.mkdir()
        for path in files:
            for batch in read_batches(path):
                stats["input_rows"] += len(batch)
                lon = pd.to_numeric(batch.longitude,errors="coerce").to_numpy(dtype=float,na_value=np.nan)
                lat = pd.to_numeric(batch.latitude,errors="coerce").to_numpy(dtype=float,na_value=np.nan)
                if not ((abs(lon)<=180)&(abs(lat)<=90)).all():
                    raise ValueError(f"{path.name}: invalid WGS84 coordinates")
                batch["grid_id"] = assign(lon,lat)
                stats["outside_city"] += int((batch.grid_id<0).sum())
                batch = batch.loc[batch.grid_id>=0].copy()
                if batch.empty:
                    continue
                # The export must use the POI's local Monday start date.
                date = batch.date_range_start.astype("string").str.strip()
                if not date.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T]00:00(?::00(?:\.0+)?)?(?:-0[78]:?00)?)?",na=False).all():
                    raise ValueError(f"{path.name}: use local Monday midnight, not a UTC conversion")
                batch["week"] = pd.to_datetime(date.str[:10],format="%Y-%m-%d")
                if batch.week.dt.dayofweek.ne(0).any():
                    raise ValueError(f"{path.name}: expected Monday as date_range_start")
                stats["outside_period"] += int((~batch.week.isin(WEEKS)).sum())
                batch = batch.loc[batch.week.isin(WEEKS)].copy()
                if batch.empty:
                    continue
                batch["placekey"] = batch.placekey.astype("string").str.strip()
                if batch.placekey.fillna("").eq("").any():
                    raise ValueError(f"{path.name}: missing POI identifier")
                batch["group"] = batch.top_category.astype("string").str.strip().map(mapping)
                batch["unmapped"] = batch.group.isna()
                batch["group"] = batch.group.fillna("other")
                try:
                    totals = np.stack([half_days(row) for row in batch.visits_by_each_hour])
                except (ValueError,TypeError) as exc:
                    raise ValueError(f"{path.name}: invalid visits_by_each_hour, check 168 local bins") from exc
                batch[[f"h{i}" for i in range(14)]] = totals
                for week,sub in batch.groupby("week"):
                    sub = sub.drop(columns=["visits_by_each_hour","week","date_range_start"])
                    sub.to_parquet(folder/f"{week.date()}_{stage}.parquet",index=False,engine="pyarrow")
                    stage += 1
        for week in WEEKS:
            parts = list(folder.glob(f"{week.date()}_*.parquet"))
            if not parts:
                log.append([week.date(),0,0,0,0,0,False])
                continue
            data = pd.concat([pd.read_parquet(f,engine="pyarrow") for f in parts],ignore_index=True)
            out = weekly(data,week,release_map.get(week,pd.NaT))
            stats["duplicate_rows"] += len(data) - data.placekey.nunique()
            stats["grid_frames"] += len(out)
            stats["observed_weeks"] += 1
            stats["weeks_with_release"] += int(week in release_map)
            unmapped = int(data.loc[data.unmapped,"placekey"].nunique())
            stats["unmapped_poi_weeks"] += unmapped
            log.append([week.date(),data.placekey.nunique(),unmapped,out.grid_id.nunique(),
                        len(out),float(out[list(NAMES)].to_numpy().sum()),week in release_map])
            out.to_parquet(result/f"{week.date()}.parquet",index=False,engine="pyarrow",compression="zstd")
        if not stats["grid_frames"]:
            raise ValueError("No records inside Los Angeles during the study period")
        pd.DataFrame(log,columns=["week_start","poi_count","unmapped","grid_count","grid_frames",
                                  "visits","release_known"]).to_csv(result/"coverage.csv",index=False)
        info = {"schema":"advan_weekly_la_500m_v1","expected_weeks":len(WEEKS),
                "observed_only":True,"files":[str(p.relative_to(raw)) for p in files],
                "counts":dict(stats),"timezone":"America/Los_Angeles","columns":list(NAMES)+["m_entropy"]}
        (result/"manifest.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
        dest = output / ("run_"+pd.Timestamp.now().strftime("%Y%m%d_%H%M%S_%f"))
        result.rename(dest)
    print(f"{dest}: {stats['observed_weeks']}/{len(WEEKS)} observed weeks, "
          f"{stats['weeks_with_release']} with release time, {stats['unmapped_poi_weeks']} unmapped POI-weeks.")
    return dest


if __name__ == "__main__":
    prepare()
