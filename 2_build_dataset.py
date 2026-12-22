"""阶段 02(b)-06：事件清洗与守恒、T/S 上下文、四源时空特征、切分、缩放缓存与视图。

全部输出写入 data/processed/study_v1/ 与 outputs/study_v1/audit/。
只使用 TRAE_HANDOFF/channels.csv 与 experiments.csv 作为研究元数据；不导入验收脚本。
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from scipy import sparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import study_core as sc  # noqa: E402
from common_utils import json_safe, write_atomic_json, write_atomic_parquet  # noqa: E402

# ----------------------------- manual configuration -----------------------------
REBUILD_EVENTS = False
REBUILD_TEMPORAL = False
REBUILD_SOCIO = False
REBUILD_FEATURES = False
REBUILD_CACHE = False
EVENT_CHUNK = 300_000
FEATURE_BATCH_FRAMES = 512   # 启用分块只用于特征审计对照（正式数组一次按通道写入）
# --------------------------------------------------------------------------------

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


STUDY = sc.PROCESSED_STUDY
NATIVE = STUDY / "native"
FEAT = STUDY / "features"
VIEW_DIR = STUDY / "views"
CACHE = STUDY / "model_cache"
for d in (NATIVE, FEAT, VIEW_DIR, CACHE, sc.AUDIT):
    d.mkdir(parents=True, exist_ok=True)

STUDY_START = pd.Timestamp(sc.STUDY_START)
STUDY_END = pd.Timestamp(sc.STUDY_END_EXCLUSIVE)
frames = sc.frame_starts()
assert len(frames) == sc.N_FRAMES
T = len(frames)
frame_years = frames.year.to_numpy()
frame_months = frames.month.to_numpy()

grid_ref = pd.read_parquet(STUDY / "grid_reference.parquet")
grid_meta = json.loads((STUDY / "grid_meta.json").read_text(encoding="utf-8"))
rd_weights = pd.read_parquet(STUDY / "rd_weights.parquet")
static_raw = pd.read_parquet(STUDY / "static_grid.parquet")
gids = grid_ref["grid_id"].to_numpy(dtype=np.int64)
rows_kept = grid_ref["row"].to_numpy(dtype=np.int64)
cols_kept = grid_ref["col"].to_numpy(dtype=np.int64)
n_cells = len(gids)
height, width = int(grid_meta["height"]), int(grid_meta["width"])
x0, y1, size = float(grid_meta["x0"]), float(grid_meta["y1"]), float(grid_meta["cell_size_m"])
gid_grid = np.full((height, width), -1, dtype=np.int64)
gid_grid[rows_kept, cols_kept] = gids
gid_to_cell = np.full(height * width, -1, dtype=np.int64)
gid_to_cell[gids] = np.arange(n_cells, dtype=np.int64)
city_geom, city_info = sc.load_city_metric()
shapely.prepare(city_geom)
assign_points, _, _proj = sc.build_point_mapper(grid_meta, gid_grid, city_geom)
reg = sc.read_channel_registry()
temp_channels = reg.loc[reg["branch"].eq("temporal"), "channel"].tolist()
socio_channels = reg.loc[reg["branch"].eq("socioeconomic"), "channel"].tolist()
static_names = reg.loc[reg["branch"].eq("static"), "channel"].tolist()
plan_core = sc.get_experiment_plan("CORE")
sc.require_mobility_ready(plan_core)


def frames_from_times(ts: pd.Series) -> np.ndarray:
    valid = ts.notna()
    out = np.full(len(ts), -1, dtype=np.int64)
    if valid.any():
        sec = (ts[valid] - STUDY_START).dt.total_seconds().to_numpy(dtype=np.float64)
        idx = np.floor(sec / (sc.FRAME_HOURS * 3600.0)).astype(np.int64)
        valid_idx = (sec >= 0) & (idx >= 0) & (idx < T)
        tmp = np.full(len(ts), -1, dtype=np.int64)
        tmp[np.flatnonzero(valid.to_numpy())[valid_idx]] = idx[valid_idx]
        out = tmp
    return out


def mix_sig(parts: list[np.ndarray]) -> np.ndarray:
    sig = np.zeros(len(parts[0]), dtype=np.uint64)
    primes = [np.uint64(1000003), np.uint64(2654435761), np.uint64(73856093), np.uint64(19349663), np.uint64(83492791)]
    for i, arr in enumerate(parts):
        a = np.asarray(arr)
        if a.dtype.kind == "f":
            a = np.nan_to_num(a, nan=0.0)
            a = np.round(a * 1e5).astype(np.int64)
        else:
            a = a.astype(np.int64, copy=False)
        sig = (sig * np.uint64(31) + a.view(np.uint64) + primes[i % len(primes)])
    return sig.astype(np.int64)


class Audit:
    def __init__(self):
        self.c: Counter = Counter()

    def add(self, source: str, year_arr: np.ndarray, mask: np.ndarray, metric: str) -> None:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return
        vc = pd.Series(np.asarray(year_arr)[mask]).value_counts()
        for y, n in vc.items():
            self.c[(source, int(y), metric)] += int(n)

    def add_flat(self, source: str, metric: str, n: int) -> None:
        if n:
            self.c[(source, 0, metric)] += int(n)

    def to_frame(self) -> pd.DataFrame:
        rows = [{"source": k[0], "year": int(k[1]), "metric": k[2], "value": int(v)} for k, v in self.c.items()]
        return pd.DataFrame(rows)


AUDIT = Audit()
COVERAGE_MONTHS: dict[str, set[tuple[int, int]]] = {"C": set(), "A": set(), "P": set(), "R": set()}


def parse_date_year(date_col: pd.Series) -> np.ndarray:
    m = date_col.astype("string").fillna("").str.strip().str.extract(r"^(\d{1,2}/\d{1,2}/\d{4})")[0]
    d = pd.to_datetime(m, format="%m/%d/%Y", errors="coerce")
    return d.dt.year.fillna(0).astype(np.int64).to_numpy()


def accumulate_triples(store: list[pd.DataFrame], t: np.ndarray, c: np.ndarray, f: np.ndarray) -> None:
    if len(t) == 0:
        return
    g = pd.DataFrame({"t": t.astype(np.int64), "c": c.astype(np.int64), "f": f.astype(np.int64)})
    g = g.groupby(["t", "c", "f"], sort=False).size().reset_index(name="n")
    store.append(g)


def add_coverage_months(source: str, ts: pd.Series) -> None:
    ok = ts.notna()
    if ok.any():
        ym = pd.DataFrame({"y": ts[ok].dt.year.to_numpy(), "m": ts[ok].dt.month.to_numpy()}).drop_duplicates()
        for y, m in zip(ym["y"], ym["m"]):
            if sc.YEAR_START <= int(y) <= sc.YEAR_END:
                COVERAGE_MONTHS[source].add((int(y), int(m)))


def coverage_frames(source: str) -> np.ndarray:
    months = COVERAGE_MONTHS[source]
    return np.array([(int(y), int(m)) in months for y, m in zip(frame_years, frame_months)], dtype=bool)


# =============================================================================
# A. 事件清洗、去重、落格/落 RD、目标与守恒审计
# =============================================================================
EVENTS_DONE = NATIVE / "events_done.json"
if REBUILD_EVENTS or not EVENTS_DONE.exists():
    log("== reading crime taxonomy ==")
    tax = pd.read_csv(ROOT / "data" / "taxonomies" / "crime_taxonomy_v1.csv", encoding="utf-8-sig", dtype=str)
    tax["crime_cd"] = tax["crime_cd"].str.strip().str.replace(r"\.0$", "", regex=True)
    tax_inc = tax.loc[tax["include"].str.strip().str.lower().eq("yes") & tax["crime_family"].isin(sc.CRIME_FAMILIES)].copy()
    fam_to_idx = {f: i for i, f in enumerate(sc.CRIME_FAMILIES)}
    code_to_fam = {str(c): fam_to_idx[str(f)] for c, f in zip(tax_inc["crime_cd"], tax_inc["crime_family"])}
    crime_tax_audit = {"taxonomy_rows": int(len(tax)), "included_rows": int(len(tax_inc)), "codes_included": len(code_to_fam),
                       "families": fam_to_idx}

    # ---------------- C: crime ----------------
    log("== C: crime events ==")
    c_store: list[pd.DataFrame] = []
    seen_c: dict[str, int] = {}
    for file_name, allowed_years in (("63jg-8b9z.csv", {2019}), ("2nrs-mtv8.csv", {2020, 2021, 2022, 2023})):
        path = ROOT / "data" / "crime" / file_name
        for chunk in pd.read_csv(path, usecols=["DR_NO", "DATE OCC", "TIME OCC", "Crm Cd", "LAT", "LON"], dtype="string", chunksize=EVENT_CHUNK, low_memory=False):
            chunk = chunk.reset_index(drop=True)
            n = len(chunk)
            ev_time, ta = sc.parse_event_time(chunk["DATE OCC"], chunk["TIME OCC"])
            date_year = parse_date_year(chunk["DATE OCC"])
            AUDIT.add("C", date_year, np.ones(n, dtype=bool), "raw_rows")
            for k, v in ta.items():
                AUDIT.add_flat("C", k, v)
            in_years = ev_time.notna() & ev_time.dt.year.isin(allowed_years).to_numpy()
            out_years = ev_time.notna() & ~ev_time.dt.year.isin(allowed_years).to_numpy()
            AUDIT.add("C", date_year, out_years, "out_of_study_period")
            ts_in = ev_time.loc[in_years]
            add_coverage_months("C", ts_in)
            code = chunk["Crm Cd"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
            fam = code.map(code_to_fam)
            in_fam = fam.notna().to_numpy()
            AUDIT.add("C", date_year, in_years & ~in_fam, "excluded_family")
            scope = in_years & in_fam
            if scope.any():
                sub = chunk.loc[scope].reset_index(drop=True)
                t_sub = ev_time.loc[scope].reset_index(drop=True)
                lat = pd.to_numeric(sub["LAT"], errors="coerce").to_numpy(dtype=np.float64)
                lon = pd.to_numeric(sub["LON"], errors="coerce").to_numpy(dtype=np.float64)
                sig = mix_sig([
                    (t_sub.astype("int64") // 10 ** 9).to_numpy(),
                    fam.loc[scope].to_numpy(dtype=np.int64),
                    lat, lon,
                ])
                keep, dinfo = sc.dedup_keys_batch(sub["DR_NO"], sig, seen_c)
                yr_sub = date_year[scope]
                for kk in ("missing_key", "duplicate_within_batch", "duplicate_cross_batch", "duplicate_conflict"):
                    AUDIT.add_flat("C", kk, dinfo[kk])
                sub2 = sub.loc[keep].reset_index(drop=True)
                t2 = t_sub.loc[keep].reset_index(drop=True)
                lat2, lon2 = lat[keep], lon[keep]
                fam2 = fam.loc[scope].to_numpy(dtype=np.int64)[keep]
                yr2 = yr_sub[keep]
                gid_s, flags = assign_points(lon2, lat2)
                for kk, fl in flags.items():
                    AUDIT.add("C", yr2, fl, kk if kk != "missing_coord" else "missing_coord")
                mapped = gid_s >= 0
                AUDIT.add("C", yr2, mapped, "valid_events")
                if mapped.any():
                    fidx = frames_from_times(t2.loc[mapped].reset_index(drop=True))
                    ok_f = fidx >= 0
                    AUDIT.add("C", yr2[mapped], ~ok_f, "out_of_study_period")
                    cell_idx = gid_to_cell[gid_s[mapped][ok_f]]
                    accumulate_triples(c_store, fidx[ok_f], cell_idx, fam2[mapped][ok_f])
            del chunk
        gc.collect()

    c_agg = pd.concat(c_store, ignore_index=True).groupby(["t", "c", "f"], sort=False)["n"].sum().reset_index() if c_store else pd.DataFrame(columns=["t", "c", "f", "n"])
    c_fam_arr = np.zeros((T, n_cells, len(sc.CRIME_FAMILIES)), dtype=np.float32)
    c_fam_arr[c_agg["t"].to_numpy(dtype=np.int64), c_agg["c"].to_numpy(dtype=np.int64), c_agg["f"].to_numpy(dtype=np.int64)] = c_agg["n"].to_numpy(dtype=np.float32)
    c_total_arr = c_fam_arr.sum(axis=2, dtype=np.float32)
    log(f"C events aggregated: nonzero grid-frame-family cells={len(c_agg)}, total={c_total_arr.sum():.0f}")

    # ---------------- A: arrests ----------------
    log("== A: arrest events ==")
    a_store: list[pd.DataFrame] = []
    seen_a: dict[str, int] = {}
    for file_name, allowed_years in (("yru6-6re4.csv", {2019}), ("amvf-fr72.csv", {2020, 2021, 2022, 2023})):
        path = ROOT / "data" / "arrests" / file_name
        for chunk in pd.read_csv(path, usecols=["Report ID", "Arrest Date", "Time", "LAT", "LON"], dtype="string", chunksize=EVENT_CHUNK, low_memory=False):
            chunk = chunk.reset_index(drop=True)
            n = len(chunk)
            ev_time, ta = sc.parse_event_time(chunk["Arrest Date"], chunk["Time"])
            date_year = parse_date_year(chunk["Arrest Date"])
            AUDIT.add("A", date_year, np.ones(n, dtype=bool), "raw_rows")
            for k, v in ta.items():
                AUDIT.add_flat("A", k, v)
            in_years = ev_time.notna() & ev_time.dt.year.isin(allowed_years).to_numpy()
            out_years = ev_time.notna() & ~ev_time.dt.year.isin(allowed_years).to_numpy()
            AUDIT.add("A", date_year, out_years, "out_of_study_period")
            ts_in = ev_time.loc[in_years]
            add_coverage_months("A", ts_in)
            scope = in_years
            if scope.any():
                sub = chunk.loc[scope].reset_index(drop=True)
                t_sub = ev_time.loc[scope].reset_index(drop=True)
                lat = pd.to_numeric(sub["LAT"], errors="coerce").to_numpy(dtype=np.float64)
                lon = pd.to_numeric(sub["LON"], errors="coerce").to_numpy(dtype=np.float64)
                sig = mix_sig([(t_sub.astype("int64") // 10 ** 9).to_numpy(), lat, lon])
                keep, dinfo = sc.dedup_keys_batch(sub["Report ID"], sig, seen_a)
                for kk in ("missing_key", "duplicate_within_batch", "duplicate_cross_batch", "duplicate_conflict"):
                    AUDIT.add_flat("A", kk, dinfo[kk])
                sub2 = sub.loc[keep].reset_index(drop=True)
                t2 = t_sub.loc[keep].reset_index(drop=True)
                lat2, lon2 = lat[keep], lon[keep]
                yr2 = date_year[scope][keep]
                gid_s, flags = assign_points(lon2, lat2)
                for kk, fl in flags.items():
                    AUDIT.add("A", yr2, fl, kk)
                mapped = gid_s >= 0
                AUDIT.add("A", yr2, mapped, "valid_events")
                if mapped.any():
                    fidx = frames_from_times(t2.loc[mapped].reset_index(drop=True))
                    ok_f = fidx >= 0
                    AUDIT.add("A", yr2[mapped], ~ok_f, "out_of_study_period")
                    cell_idx = gid_to_cell[gid_s[mapped][ok_f]]
                    accumulate_triples(a_store, fidx[ok_f], cell_idx, np.zeros(int(ok_f.sum()), dtype=np.int64))
            del chunk
        gc.collect()
    a_agg = pd.concat(a_store, ignore_index=True).groupby(["t", "c"], sort=False)["n"].sum().reset_index() if a_store else pd.DataFrame(columns=["t", "c", "n"])
    a_total_arr = np.zeros((T, n_cells), dtype=np.float32)
    a_total_arr[a_agg["t"].to_numpy(dtype=np.int64), a_agg["c"].to_numpy(dtype=np.int64)] = a_agg["n"].to_numpy(dtype=np.float32)
    log(f"A events aggregated: nonzero cells={len(a_agg)}, total={a_total_arr.sum():.0f}")

    # ---------------- P/R: RD 级事件 ----------------
    rd_list = sorted(rd_weights["reporting_district"].astype(str).unique().tolist())
    rd_to_idx = {r: i for i, r in enumerate(rd_list)}
    n_rd = len(rd_list)
    write_atomic_parquet(pd.DataFrame({"rd_index": np.arange(n_rd), "reporting_district": rd_list}), NATIVE / "rd_index.parquet")

    def process_rd_source(source: str, paths_years: list[tuple[Path, int]], key_col: str, date_col: str, time_col: str, rd_col: str) -> np.ndarray:
        store: list[pd.DataFrame] = []
        seen: dict[str, int] = {}
        for path, allowed_year in paths_years:
            for chunk in pd.read_csv(path, usecols=[key_col, date_col, time_col, rd_col], dtype="string", chunksize=EVENT_CHUNK, low_memory=False):
                chunk = chunk.reset_index(drop=True)
                n = len(chunk)
                ev_time, ta = sc.parse_event_time(chunk[date_col], chunk[time_col])
                date_year = parse_date_year(chunk[date_col])
                AUDIT.add(source, date_year, np.ones(n, dtype=bool), "raw_rows")
                for k, v in ta.items():
                    AUDIT.add_flat(source, k, v)
                in_year = ev_time.notna() & ev_time.dt.year.eq(allowed_year).to_numpy()
                AUDIT.add(source, date_year, ev_time.notna() & ~in_year, "out_of_study_period")
                ts_in = ev_time.loc[in_year]
                add_coverage_months(source, ts_in)
                scope = in_year
                if scope.any():
                    sub = chunk.loc[scope].reset_index(drop=True)
                    t_sub = ev_time.loc[scope].reset_index(drop=True)
                    rd = sc.canonical_rd(sub[rd_col])
                    sig = mix_sig([(t_sub.astype("int64") // 10 ** 9).to_numpy(), rd.fillna("").map(lambda s: sum(ord(ch) for ch in s)).to_numpy(dtype=np.int64)])
                    keep, dinfo = sc.dedup_keys_batch(sub[key_col], sig, seen)
                    for kk in ("missing_key", "duplicate_within_batch", "duplicate_cross_batch", "duplicate_conflict"):
                        AUDIT.add_flat(source, kk, dinfo[kk])
                    t2 = t_sub.loc[keep].reset_index(drop=True)
                    rd2 = rd.loc[keep].reset_index(drop=True)
                    yr2 = date_year[scope][keep]
                    mapped_rd = rd2.isin(rd_to_idx)
                    AUDIT.add(source, yr2, ~mapped_rd.to_numpy(), "unmapped_rd")
                    AUDIT.add(source, yr2, mapped_rd.to_numpy(), "valid_events")
                    if mapped_rd.any():
                        fidx = frames_from_times(t2.loc[mapped_rd].reset_index(drop=True))
                        rdidx = rd2.loc[mapped_rd].map(rd_to_idx).to_numpy(dtype=np.int64)
                        ok_f = fidx >= 0
                        accumulate_triples(store, fidx[ok_f], rdidx[ok_f], np.zeros(int(ok_f.sum()), dtype=np.int64))
                del chunk
            gc.collect()
        agg = pd.concat(store, ignore_index=True).groupby(["t", "c"], sort=False)["n"].sum().reset_index() if store else pd.DataFrame(columns=["t", "c", "n"])
        dense = np.zeros((T, n_rd), dtype=np.float32)
        dense[agg["t"].to_numpy(dtype=np.int64), agg["c"].to_numpy(dtype=np.int64)] = agg["n"].to_numpy(dtype=np.float32)
        log(f"{source} events aggregated: nonzero={len(agg)}, total={dense.sum():.0f}")
        return dense

    log("== P: CFS events ==")
    cfs_files = sorted((ROOT / "data" / "calls_for_service").glob("*.csv"))
    cfs_paths_years = []
    for path in cfs_files:
        head = pd.read_csv(path, usecols=["Dispatch_Date"], dtype="string", nrows=50000, low_memory=False)
        yrs = parse_date_year(head["Dispatch_Date"])
        yrs = yrs[yrs > 0]
        year = int(pd.Series(yrs).mode().iloc[0])
        cfs_paths_years.append((path, year))
    cfs_paths_years = sorted(cfs_paths_years, key=lambda x: x[1])
    if [y for _, y in cfs_paths_years] != [2019, 2020, 2021, 2022, 2023]:
        raise ValueError(f"CFS 文件年份映射异常: {[y for _, y in cfs_paths_years]}")
    p_rd_counts = process_rd_source("P", cfs_paths_years, "Incident_Number", "Dispatch_Date", "Dispatch_Time", "Rpt_Dist")
    log("== R: RIPA incident stops ==")
    # RIPA incident 文件一次读取并过滤 2019-2023
    r_store: list[pd.DataFrame] = []
    seen_r: dict[str, int] = {}
    for chunk in pd.read_csv(ROOT / "data" / "ripa" / "incident_5gp9-8nrb.csv", usecols=["Form Reference Number", "Stop Date", "Stop Time", "Reporting District"], dtype="string", chunksize=EVENT_CHUNK, low_memory=False):
        chunk = chunk.reset_index(drop=True)
        n = len(chunk)
        ev_time, ta = sc.parse_event_time(chunk["Stop Date"], chunk["Stop Time"])
        date_year = parse_date_year(chunk["Stop Date"])
        AUDIT.add("R", date_year, np.ones(n, dtype=bool), "raw_rows")
        for k, v in ta.items():
            AUDIT.add_flat("R", k, v)
        in_year = ev_time.notna() & ev_time.dt.year.between(2019, 2023).to_numpy()
        out_year = ev_time.notna() & ~ev_time.dt.year.between(2019, 2023).to_numpy()
        AUDIT.add("R", date_year, out_year, "out_of_study_period")
        ts_in = ev_time.loc[in_year]
        add_coverage_months("R", ts_in)
        scope = in_year
        if scope.any():
            sub = chunk.loc[scope].reset_index(drop=True)
            t_sub = ev_time.loc[scope].reset_index(drop=True)
            rd = sc.canonical_rd(sub["Reporting District"])
            sig = mix_sig([(t_sub.astype("int64") // 10 ** 9).to_numpy(), rd.fillna("").map(lambda s: sum(ord(ch) for ch in s)).to_numpy(dtype=np.int64)])
            keep, dinfo = sc.dedup_keys_batch(sub["Form Reference Number"], sig, seen_r)
            for kk in ("missing_key", "duplicate_within_batch", "duplicate_cross_batch", "duplicate_conflict"):
                AUDIT.add_flat("R", kk, dinfo[kk])
            t2 = t_sub.loc[keep].reset_index(drop=True)
            rd2 = rd.loc[keep].reset_index(drop=True)
            yr2 = date_year[scope][keep]
            mapped_rd = rd2.isin(rd_to_idx)
            AUDIT.add("R", yr2, ~mapped_rd.to_numpy(), "unmapped_rd")
            AUDIT.add("R", yr2, mapped_rd.to_numpy(), "valid_events")
            if mapped_rd.any():
                fidx = frames_from_times(t2.loc[mapped_rd].reset_index(drop=True))
                rdidx = rd2.loc[mapped_rd].map(rd_to_idx).to_numpy(dtype=np.int64)
                ok_f = fidx >= 0
                accumulate_triples(r_store, fidx[ok_f], rdidx[ok_f], np.zeros(int(ok_f.sum()), dtype=np.int64))
        del chunk
    r_agg = pd.concat(r_store, ignore_index=True).groupby(["t", "c"], sort=False)["n"].sum().reset_index() if r_store else pd.DataFrame(columns=["t", "c", "n"])
    r_rd_counts = np.zeros((T, n_rd), dtype=np.float32)
    r_rd_counts[r_agg["t"].to_numpy(dtype=np.int64), r_agg["c"].to_numpy(dtype=np.int64)] = r_agg["n"].to_numpy(dtype=np.float32)
    log(f"R events aggregated: nonzero={len(r_agg)}, total={r_rd_counts.sum():.0f}")

    # 覆盖帧
    coverage = {s: coverage_frames(s) for s in ("C", "A", "P", "R")}
    np.savez(NATIVE / "coverage_frames.npz", **coverage)
    coverage_audit = {}
    for s in ("C", "A", "P", "R"):
        months = sorted(COVERAGE_MONTHS[s])
        expected = {(y, m) for y in range(2019, 2024) for m in range(1, 13)}
        coverage_audit[s] = {
            "covered_months": len(months), "missing_months": sorted(expected - set(months)),
            "covered_frames": int(coverage[s].sum()), "uncovered_frames": int((~coverage[s]).sum()),
            "validity_rule": "源文件覆盖+年份/月份实际有记录的时间覆盖 且 空间映射覆盖（P/R 需格有 RD 交片）",
        }
    write_atomic_json(NATIVE / "source_coverage.json", coverage_audit)

    # 保存原生计数与 RD 表
    np.save(NATIVE / "c_counts_total.npy", c_total_arr)
    np.save(NATIVE / "a_counts_total.npy", a_total_arr)
    np.save(NATIVE / "rd_p_counts.npy", p_rd_counts)
    np.save(NATIVE / "rd_r_counts.npy", r_rd_counts)
    # 目标：下一 24h = C[t] + C[t+1]；最后一帧无完整标签
    target_valid_frames = np.zeros(T, dtype=bool)
    target_valid_frames[: T - 1] = True
    target_eff = np.full((T, n_cells), np.nan, dtype=np.float32)
    target_eff[: T - 1] = c_total_arr[: T - 1] + c_total_arr[1:]
    np.save(NATIVE / "target_effective.npy", target_eff)
    np.save(NATIVE / "target_valid_frames.npy", target_valid_frames)
    # 稀疏目标 parquet（非零项；完整零由有效掩码定义，不填零训练）
    tgt_total = target_eff[: T - 1]
    tgt_fam = c_fam_arr[: T - 1] + c_fam_arr[1:]
    nz = np.flatnonzero(np.any(tgt_fam > 0, axis=2) | (tgt_total > 0))
    tt, cc = np.unravel_index(nz, tgt_total.shape) if len(nz) else (np.array([], int), np.array([], int))
    target_rows = pd.DataFrame({
        "grid_id": gids[cc], "target_interval_start": frames[tt], "target_interval_end": frames[tt] + pd.Timedelta(hours=24),
        "target_crime_count_total": tgt_total[tt, cc].astype(np.float32),
        "target_occurrence": (tgt_total[tt, cc] > 0).astype(np.int8),
    })
    for i, fam in enumerate(sc.CRIME_FAMILIES):
        target_rows[f"target_crime_count_{fam}"] = tgt_fam[tt, cc, i].astype(np.float32)
    write_atomic_parquet(target_rows, NATIVE / "target_next_24h.parquet")
    target_meta = {
        "definition": "Y[g,t] = C[g,t] + C[g,t+1] over two 12h frames starting at frame t",
        "valid_target_frames": [0, int(T - 2)], "invalid_target_frame": int(T - 1),
        "reason_last_frame_invalid": "帧 3651 需要帧 3652 才完整，不填零",
        "valid_cell_frames": int((T - 1) * n_cells), "nonzero_rows": int(len(target_rows)),
        "positive_rate_cell_frames": float(len(target_rows) / ((T - 1) * n_cells)),
        "sum_total": float(tgt_total.sum()), "max_total": float(tgt_total.max()),
        "families": {f: {"sum": float(tgt_fam[:, :, i].sum()), "nonzero_cell_frames": int((tgt_fam[:, :, i] > 0).sum())} for i, f in enumerate(sc.CRIME_FAMILIES)},
    }
    write_atomic_json(NATIVE / "target_meta.json", target_meta)

    # rd_frame.parquet 原始 P/R 半日总数及覆盖状态
    rd_frame = pd.DataFrame({
        "frame_start": np.repeat(frames.to_numpy(), n_rd),
        "reporting_district": np.tile(np.array(rd_list, dtype=object), T),
        "p_raw_total": p_rd_counts.reshape(-1).astype(np.int32),
        "r_raw_total": r_rd_counts.reshape(-1).astype(np.int32),
        "p_covered": np.repeat((coverage["P"][:, None] & np.ones((1, n_rd), dtype=bool)).reshape(-1), 1),
        "r_covered": np.repeat((coverage["R"][:, None] & np.ones((1, n_rd), dtype=bool)).reshape(-1), 1),
    })
    write_atomic_parquet(rd_frame, NATIVE / "rd_frame.parquet")
    del rd_frame

    # events_by_year.csv 与守恒表
    audit_frame = AUDIT.to_frame()
    metrics_wide = audit_frame.pivot_table(index=["source", "year"], columns="metric", values="value", aggfunc="sum").fillna(0).reset_index()
    metrics_wide.to_csv(sc.AUDIT / "events_by_year.csv", index=False, encoding="utf-8-sig")
    cons_rows = []
    for s in ("C", "A", "P", "R"):
        sub_s = audit_frame.loc[audit_frame["source"].eq(s)]
        def tot(metric: str) -> int:
            return int(sub_s.loc[sub_s["metric"].eq(metric), "value"].sum())
        raw = tot("raw_rows")
        valid = tot("valid_events")
        dup = tot("duplicate_within_batch") + tot("duplicate_cross_batch")
        if s in ("C", "A"):
            allocated = float(c_total_arr.sum() if s == "C" else a_total_arr.sum())
            dropped = tot("excluded_family") + tot("out_of_study_period") + tot("missing_date") + tot("invalid_date") + tot("missing_time") + tot("invalid_time") + tot("duplicate_within_batch") + tot("duplicate_cross_batch") + tot("missing_coord") + tot("zero_coord") + tot("outside_bounds") + tot("outside_city") + tot("outside_effective_grid")
        else:
            allocated = float(p_rd_counts.sum() if s == "P" else r_rd_counts.sum())
            dropped = tot("out_of_study_period") + tot("missing_date") + tot("invalid_date") + tot("missing_time") + tot("invalid_time") + tot("duplicate_within_batch") + tot("duplicate_cross_batch") + tot("unmapped_rd")
        # 守恒：原始行 = 有效落域 + 各类排除（缺失时间/日期行不进入有效；重叠排除不重复计）
        mass_balance = (valid == allocated)
        cons_rows.append({
            "source": s, "raw_rows_all_files": int(raw), "valid_events": int(valid), "allocated_count": allocated,
            "duplicate_rows_dropped": int(dup), "duplicate_conflicts": int(tot("duplicate_conflict")),
            "valid_equals_allocated": bool(mass_balance), "allocation_error": float(allocated - valid),
            "note": "valid_events 为落域/RD 映射后的有效事件；allocated_count 必须相等",
        })
    cons_df = pd.DataFrame(cons_rows)
    cons_df.to_csv(sc.AUDIT / "conservation.csv", index=False, encoding="utf-8-sig")
    if not cons_df["valid_equals_allocated"].all():
        raise AssertionError(f"事件守恒检查失败:\n{cons_df}")

    # 合并到 geometry.json 的 events/conservation 段
    geom_audit = json.loads((sc.AUDIT / "geometry.json").read_text(encoding="utf-8")) if (sc.AUDIT / "geometry.json").exists() else {}
    geom_audit["events"] = {
        "coverage": coverage_audit, "target": target_meta, "crime_taxonomy": crime_tax_audit,
        "dedup_policy": "键空值保留；批内/跨批重复丢后出现者；签名不同记冲突并保留首条；缺失时间不补午夜；24:00 记次日 00:00",
        "sources": {
            "C": "63jg-8b9z.csv(2019) + 2nrs-mtv8.csv(2020-2023 过滤)", "A": "yru6-6re4.csv(2019) + amvf-fr72.csv(2020-2023 过滤)",
            "P": "calls_for_service 5 个年度文件", "R": "ripa/incident_5gp9-8nrb.csv（未使用 person 表，避免重复计事件）",
        },
        "unallocated_RD_event_note": "RD 规范化后若不在 1135 个有效交片 RD 中计为 unmapped_rd，另见 events_by_year.csv",
    }
    geom_audit["conservation"] = json.loads(cons_df.to_json(orient="records", force_ascii=False))
    write_atomic_json(sc.AUDIT / "geometry.json", geom_audit)
    write_atomic_json(EVENTS_DONE, {"timestamp_local": pd.Timestamp.now().isoformat(), "coverage": coverage_audit, "target": target_meta})
    log("events section done")
else:
    log("skip events (existing).")
    coverage_audit = json.loads((NATIVE / "source_coverage.json").read_text(encoding="utf-8"))
    target_meta = json.loads((NATIVE / "target_meta.json").read_text(encoding="utf-8"))

# =============================================================================
# B. 时间上下文 T14 / TX10
# =============================================================================
TEMPORAL_DONE = NATIVE / "temporal_done.json"
TEMPORAL_JSON = NATIVE / "audit_temporal.json"
temp_channels = reg.loc[reg["branch"].eq("temporal"), "channel"].tolist()
if REBUILD_TEMPORAL or not TEMPORAL_DONE.exists():
    log("== temporal context: calendar/weather/major events ==")
    cal = pd.read_csv(ROOT / "data" / "temporal" / "calendar_frames_2019_2023.csv", parse_dates=["frame_start"], encoding="utf-8-sig")
    cal["frame_start"] = pd.to_datetime(cal["frame_start"])
    cal_audit = {"rows": int(len(cal)), "unique_frame_start": int(cal["frame_start"].nunique())}
    if cal["frame_start"].duplicated().any() or len(cal) != T:
        raise ValueError("calendar 帧数异常")
    cal = cal.set_index("frame_start").reindex(frames)
    cal_audit["missing_after_align"] = int(cal.isna().any(axis=1).sum())
    cal_audit["half_day_pm_mismatch"] = int((cal["is_half_day_pm"].astype(float).astype(int).to_numpy() != (frames.hour // 12)).sum())
    cal_audit["weekday_mismatch"] = int((cal["is_weekend"].astype(float).astype(int).to_numpy() != (frames.weekday >= 5).astype(int)).sum())
    calendar_cols = ["is_weekend", "is_public_holiday", "is_holiday_adjacent", "is_half_day_pm", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]

    weather = pd.read_csv(ROOT / "data" / "temporal" / "weather_hourly_2019_2023.csv", dtype={"time": str})
    weather["time"] = pd.to_datetime(weather["time"], errors="coerce")
    weather_audit = {"rows": int(len(weather)), "invalid_time": int(weather["time"].isna().sum()),
                     "missing_counts": weather.isna().sum().to_dict(), "units": "temperature_2m °C; precipitation mm; humidity %; wind_speed_10m km/h; cloud_cover %"}
    weather["frame_start"] = weather["time"].dt.normalize() + pd.to_timedelta((weather["time"].dt.hour // 12) * 12, unit="h")
    wagg = weather.groupby("frame_start").agg(
        temperature_2m_mean_current=("temperature_2m", "mean"),
        precipitation_sum_current=("precipitation", "sum"),
        relative_humidity_mean_current=("relative_humidity_2m", "mean"),
        wind_speed_10m_mean_current=("wind_speed_10m", "mean"),
        cloud_cover_mean_current=("cloud_cover", "mean"),
        valid_hours=("time", "size"),
    )
    wagg = wagg.reindex(frames)
    weather_audit["frames_missing"] = int(wagg["valid_hours"].isna().sum())
    weather_audit["min_valid_hours"] = int(wagg["valid_hours"].min())
    weather_audit["max_valid_hours"] = int(wagg["valid_hours"].max())
    weather_audit["frames_with_12_hours"] = int(wagg["valid_hours"].eq(12).sum())
    weather_audit["dst_note"] = "小时序列按本地日历时段给出且每年 3652*12 行，无夏令时跳变缺口；时区沿用数据本地时段"
    weather_audit["missing_hours_per_frame_counts"] = wagg["valid_hours"].fillna(0).astype(int).value_counts().sort_index().to_dict()
    valid_hours = wagg.pop("valid_hours").fillna(0).astype(int).to_numpy()

    major = pd.read_csv(ROOT / "data" / "temporal" / "major_events_8spw-3fhx.csv", dtype=str, low_memory=False)
    raw_cols = list(major.columns)
    norm_map = {c: __import__("re").sub(r"_+", "_", __import__("re").sub(r"[^0-9a-z]+", "_", str(c).strip().lower())).strip("_") for c in raw_cols}
    major = major.rename(columns=norm_map)
    old_naive_found = "event_start_date" in [str(c).strip().lower() for c in raw_cols]
    new_norm_found = "event_start_date" in major.columns
    if not new_norm_found:
        raise ValueError(f"major events 规范化后缺少 event_start_date: {list(major.columns)}")
    ev_audit = {"raw_columns": raw_cols, "normalized_columns": list(major.columns),
                "old_naive_literal_lookup_found": bool(old_naive_found), "normalized_lookup_found": bool(new_norm_found)}
    start_dt = pd.to_datetime(major["event_start_date"], errors="coerce", format="mixed")
    end_dt = pd.to_datetime(major.get("event_end_date", pd.Series([None] * len(major))), errors="coerce", format="mixed")
    ev_audit["raw_rows"] = int(len(major))
    ev_audit["missing_or_invalid_start"] = int(start_dt.isna().sum())
    ev_audit["missing_end_filled_with_start"] = int(end_dt.isna().sum())
    ev_audit["rows_by_start_year_2019_2023"] = {str(y): int((start_dt.dt.year == y).sum()) for y in range(2019, 2024)}
    ev_audit["rows_by_start_year_2019_2023_total"] = int(start_dt.dt.year.between(2019, 2023).sum())
    major = major.assign(_start=start_dt, _end=end_dt)
    major["_end"] = major["_end"].fillna(major["_start"])
    ev_audit["reversed_dates_excluded"] = int((major["_end"] < major["_start"]).sum())
    scope = major["_start"].dt.year.between(2019, 2023) & (major["_end"] >= major["_start"])
    major = major.loc[scope].reset_index(drop=True)
    permit_col = next((c for c in major.columns if "permit" in c), None)
    name_col = next((c for c in major.columns if c == "event_name"), "event_name") if "event_name" in major.columns else None
    loc_col = next((c for c in major.columns if c == "event_location"), "event_location") if "event_location" in major.columns else None
    permit = major[permit_col].fillna("").astype(str).str.strip() if permit_col else pd.Series([""] * len(major))
    missing_permit = int(permit.eq("").sum())
    ev_audit["permit_column"] = permit_col
    ev_audit["missing_permit_rows"] = missing_permit
    key = np.where(
        permit.ne(""),
        permit + "|" + major["_start"].dt.strftime("%Y-%m-%d") + "|" + major["_end"].dt.strftime("%Y-%m-%d"),
        major[name_col].fillna("").astype(str) + "|" + major[loc_col].fillna("").astype(str) + "|" + major["_start"].dt.strftime("%Y-%m-%d") + "|" + major["_end"].dt.strftime("%Y-%m-%d"),
    )
    major["_key"] = key
    ev_audit["duplicate_permit_range_rows"] = int(major["_key"].duplicated().sum())
    major = major.drop_duplicates("_key", keep="first").reset_index(drop=True)
    ev_audit["deduped_events"] = int(len(major))
    ev_audit["deduped_by_start_year"] = {str(y): int((major["_start"].dt.year == y).sum()) for y in range(2019, 2024)}
    # 截断到研究期日期
    s_clip = major["_start"].dt.normalize().clip(lower=STUDY_START, upper=STUDY_END - pd.Timedelta(days=1))
    e_clip = major["_end"].dt.normalize().clip(lower=STUDY_START, upper=STUDY_END - pd.Timedelta(days=1))
    valid_ev = e_clip >= s_clip
    ev_audit["clipped_empty_events"] = int((~valid_ev).sum())
    s_clip, e_clip = s_clip.loc[valid_ev].reset_index(drop=True), e_clip.loc[valid_ev].reset_index(drop=True)
    n_events = len(s_clip)
    active = np.zeros((n_events, T), dtype=bool)
    for i in range(n_events):
        f0 = int((s_clip.iloc[i] - STUDY_START).days * 2)
        f1 = int((e_clip.iloc[i] - STUDY_START).days * 2 + 1)
        f0c, f1c = max(f0, 0), min(f1, T - 1)
        if f1c >= f0c:
            active[i, f0c: f1c + 1] = True
    ev_count = active.sum(axis=0).astype(np.float64)
    # 过去 6 帧（3 天）至少活跃一次的独立活动数，含本期
    cs = np.concatenate([np.zeros((n_events, 1), dtype=np.int64), np.cumsum(active, axis=1, dtype=np.int64)], axis=1)
    event_count_3d = np.zeros(T, dtype=np.float64)
    for t in range(T):
        lo = max(0, t - 5)
        event_count_3d[t] = float(np.sum((cs[:, t + 1] - cs[:, lo]) > 0))
    ev_audit.update({"active_frames": int((ev_count > 0).sum()), "max_active_events_frame": float(ev_count.max()),
                     "mean_active_events": float(ev_count.mean()), "event_count_3d_max": float(event_count_3d.max())})

    T14 = pd.DataFrame({"frame_start": frames})
    for c in calendar_cols:
        T14[c] = cal[c].to_numpy(dtype=np.float32)
    for c in ["temperature_2m_mean_current", "precipitation_sum_current", "relative_humidity_mean_current", "wind_speed_10m_mean_current", "cloud_cover_mean_current"]:
        T14[c] = wagg[c].to_numpy(dtype=np.float32)
    T14["major_event_count_current"] = ev_count.astype(np.float32)
    temp_fill_audit = {}
    for c in T14.columns:
        if c == "frame_start":
            continue
        arr = T14[c].to_numpy(dtype=np.float64)
        miss = ~np.isfinite(arr)
        if miss.any():
            med = float(np.nanmedian(arr[56:2477]))
            arr[miss] = med
            temp_fill_audit[c] = {"missing_before_fill": int(miss.sum()), "fill_value_train_median": med}
            T14[c] = arr

    temp_arr = T14.drop(columns="frame_start").to_numpy(dtype=np.float64)
    temp_cols_t14 = T14.columns[1:].tolist()
    if temp_cols_t14 != temp_channels[:14]:
        raise ValueError(f"T14 列顺序不符: {temp_cols_t14} vs {temp_channels[:14]}")

    # TX 10 项
    temp = T14["temperature_2m_mean_current"].to_numpy(dtype=np.float64)
    rain = T14["precipitation_sum_current"].to_numpy(dtype=np.float64)
    hum = T14["relative_humidity_mean_current"].to_numpy(dtype=np.float64)
    wind = T14["wind_speed_10m_mean_current"].to_numpy(dtype=np.float64)

    def h28_same_halfday(x: np.ndarray) -> np.ndarray:
        out = np.full(len(x), np.nan, dtype=np.float64)
        acc = np.zeros(len(x), dtype=np.float64)
        for k in range(1, 29):
            lag = 2 * k
            acc[lag:] += x[: len(x) - lag]
        out[56:] = acc[56:] / 28.0
        return out

    def lag_diff(x: np.ndarray, lag: int) -> np.ndarray:
        out = np.full(len(x), np.nan, dtype=np.float64)
        out[lag:] = x[lag:] - x[: len(x) - lag]
        return out

    def lag_mean(x: np.ndarray, window: int) -> np.ndarray:
        out = np.full(len(x), np.nan, dtype=np.float64)
        for t in range(window - 1, len(x)):
            out[t] = x[t - window + 1: t + 1].mean()
        return out

    def lag_sum(x: np.ndarray, window: int) -> np.ndarray:
        out = np.full(len(x), np.nan, dtype=np.float64)
        for t in range(window - 1, len(x)):
            out[t] = x[t - window + 1: t + 1].sum()
        return out

    tx = {
        "temperature_change_24h": lag_diff(temp, 2),
        "temperature_mean_3d": lag_mean(temp, 6),
        "temperature_anomaly_28d": temp - h28_same_halfday(temp),
        "precipitation_sum_24h": lag_sum(rain, 2),
        "precipitation_sum_7d": lag_sum(rain, 14),
        "precipitation_anomaly_28d": rain - h28_same_halfday(rain),
        "humidity_change_24h": lag_diff(hum, 2),
        "wind_speed_anomaly_28d": wind - h28_same_halfday(wind),
        "event_count_3d": event_count_3d,
        "event_anomaly_28d": ev_count - h28_same_halfday(ev_count),
    }
    tx_channel_order = temp_channels[14:]
    if list(tx.keys()) != tx_channel_order:
        raise ValueError(f"TX 列顺序不符: {list(tx.keys())} vs {tx_channel_order}")
    tx_frame_audit = {}
    tx_arrays = []
    for c in tx_channel_order:
        arr = tx[c].astype(np.float64)
        valid = np.isfinite(arr)
        miss = ~valid
        train_valid = valid[56:2477]
        med = float(np.nanmedian(arr[56:2477][train_valid])) if train_valid.any() else 0.0
        raw_missing = int(miss.sum())
        filled = arr.copy()
        filled[miss] = med
        tx_frame_audit[c] = {
            "missing_before_fill": raw_missing, "missing_in_train_window": int((~train_valid).sum()),
            "fill_value_train_median": med, "train_min": float(np.nanmin(arr[56:2477])),
            "train_max": float(np.nanmax(arr[56:2477])), "constant_in_train": bool(np.nanmax(arr[56:2477]) == np.nanmin(arr[56:2477])),
            "missing_frames_range": [int(np.flatnonzero(miss).min()), int(np.flatnonzero(miss).max())] if miss.any() else None,
        }
        tx_arrays.append(filled.astype(np.float32))
    full_temporal = np.vstack([T14.drop(columns="frame_start").to_numpy(dtype=np.float32).T, np.vstack(tx_arrays)]).astype(np.float32)  # (24, T)
    if full_temporal.shape != (len(temp_channels), T):
        raise ValueError(f"temporal shape mismatch {full_temporal.shape}")
    temporal_df = pd.DataFrame({"frame_start": frames})
    for i, c in enumerate(temp_channels):
        temporal_df[c] = full_temporal[i]
    write_atomic_parquet(temporal_df, NATIVE / "temporal_frame.parquet")
    np.save(NATIVE / "temporal_matrix.npy", full_temporal)
    temporal_audit = {
        "n_frames": T, "channels": temp_channels, "calendar": cal_audit, "weather": weather_audit,
        "valid_hours_per_frame": {"min": int(valid_hours.min()), "max": int(valid_hours.max()), "mean": float(valid_hours.mean())},
        "events": ev_audit, "fill": temp_fill_audit, "tx": tx_frame_audit,
        "tx_note": "常值/缺失按训练输入帧[56,2477)有效值中位数填补；不从未来插值；日志/日历年按本地时间",
    }
    write_atomic_json(TEMPORAL_JSON, temporal_audit)
    write_atomic_json(TEMPORAL_DONE, {"timestamp_local": pd.Timestamp.now().isoformat()})
    log("temporal section done")
else:
    log("skip temporal (existing).")
    temporal_audit = json.loads(TEMPORAL_JSON.read_text(encoding="utf-8"))

# =============================================================================
# C. 社会经济上下文 S26 / SX4（使用年份与来源年份显式分离）
# =============================================================================
SOCIO_DONE = NATIVE / "socio_done.json"
SOCIO_JSON = NATIVE / "audit_socio.json"
socio_channels = reg.loc[reg["branch"].eq("socioeconomic"), "channel"].tolist()
if REBUILD_SOCIO or not SOCIO_DONE.exists():
    log("== socioeconomic context: ACS + TIGER block groups ==")
    USE_YEARS = list(sc.YEARS)
    SOURCE_YEAR_MAP = {2019: 2019, 2020: 2020, 2021: 2021, 2022: 2021, 2023: 2021}
    train_frames_idx = np.arange(56, 2477)
    train_years = sorted(set(frames[train_frames_idx].year.tolist()))
    city_part_geoms = shapely.intersection(
        shapely.box(x0 + cols_kept * size, y1 - (rows_kept + 1) * size, x0 + (cols_kept + 1) * size, y1 - rows_kept * size), city_geom
    )
    overlap_km2 = grid_ref["city_overlap_area_km2"].to_numpy(dtype=np.float64)

    def extract_tiger(year: int) -> Path:
        if year == 2021:
            p = STUDY / "extracted" / "tiger2021"
            hits = list(p.rglob("*.shp")) if p.exists() else []
            if hits:
                return hits[0]
        dest = STUDY / "extracted" / f"tiger{year}"
        hits = list(dest.rglob("*.shp")) if dest.exists() else []
        if not hits:
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(ROOT / "data" / "acs" / f"tiger_bg_{year}.zip") as zf:
                zf.extractall(dest)
            hits = list(dest.rglob("*.shp"))
        if not hits:
            raise FileNotFoundError(f"tiger_bg_{year}.zip 中无 shp")
        return hits[0]

    acs_meta_audit: dict[str, Any] = {}
    snapshot_cache: dict[int, dict] = {}
    for sy in (2019, 2020, 2021):
        payload = json.loads((ROOT / "data" / "acs" / f"acs5_{sy}.json").read_text(encoding="utf-8"))
        raw = pd.DataFrame(payload[1:], columns=payload[0])
        sem, _ = sc.build_acs_semantic(raw)
        # 原始缺失码审计（清理前）
        invalid_codes = {c: int(pd.to_numeric(raw[c], errors="coerce").lt(0).sum()) for c in raw.columns if c != "NAME" and c != "GEOID"}
        invalid_total = int(sum(invalid_codes.values()))
        neg_by_row = sem[sc.S26_CHANNELS].isna().sum().to_dict()
        tg = gpd.read_file(extract_tiger(sy))
        geo_col = "GEOID" if "GEOID" in tg.columns else None
        if geo_col is None:
            tg["GEOID"] = tg["STATEFP"].astype(str).str.zfill(2) + tg["COUNTYFP"].astype(str).str.zfill(3) + tg["TRACTCE"].astype(str).str.zfill(6) + tg["BLKGRPCE"].astype(str).str.zfill(1)
        tg = tg[["GEOID", "geometry"]].copy()
        tg["GEOID"] = tg["GEOID"].astype(str).str.strip()
        tg_audit = {"tiger_rows": int(len(tg)), "tiger_unique_geoid": int(tg["GEOID"].nunique())}
        sem["GEOID"] = sem["GEOID"].astype(str).str.strip()
        if sem["GEOID"].duplicated().any():
            raise ValueError(f"ACS {sy} GEOID 重复")
        invalid_before = int((~tg.geometry.is_valid).sum())
        tg["geometry"] = shapely.make_valid(tg.geometry.to_numpy())
        merged = gpd.GeoDataFrame(sem.merge(tg, on="GEOID", how="inner"), geometry="geometry", crs=tg.crs).to_crs(epsg=sc.EPSG_METRIC)
        merged = merged.loc[merged.geometry.notna() & ~merged.geometry.is_empty].copy()
        merged["bg_full_area_m2"] = merged.geometry.area.to_numpy()
        zero_area = int((merged["bg_full_area_m2"] <= 0).sum())
        merged = merged.loc[merged["bg_full_area_m2"] > 1e-6].reset_index(drop=True)
        acs_meta_audit[sy] = {
            "acs_rows": int(len(raw)), "invalid_code_values_before_clean": invalid_total,
            "invalid_by_variable_top": dict(sorted(invalid_codes.items(), key=lambda kv: -kv[1])[:8]),
            "missing_after_clean_per_S_channel": neg_by_row,
            "tiger": tg_audit, "tiger_invalid_geoms_repaired": invalid_before,
            "merged_bg": int(len(merged)), "zero_area_dropped": zero_area,
            "dropped_no_tiger": int(len(sem) - len(merged)),
        }
        # 正面积交叠
        bg_geoms = merged.geometry.to_numpy()
        tree = shapely.STRtree(bg_geoms)
        pair = tree.query(city_part_geoms, predicate="intersects")
        ci, bi = pair[0], pair[1]
        inter = shapely.intersection(city_part_geoms[ci], bg_geoms[bi])
        oa = shapely.area(inter)
        ok = oa > 1e-6
        ci, bi, oa = ci[ok], bi[ok], oa[ok]
        full_area_bg = merged["bg_full_area_m2"].to_numpy(dtype=np.float64)
        n_bg = len(merged)
        cover_area = np.bincount(ci, weights=oa, minlength=n_cells)
        overlap_cnt = np.bincount(ci, minlength=n_cells).astype(np.float64)
        coverage_ratio = np.clip(cover_area / np.maximum(overlap_km2 * 1e6, 1e-9), 0.0, 1.0)
        s0 = np.full((n_cells, 26), np.nan, dtype=np.float64)
        s1 = np.full((n_cells, 26), np.nan, dtype=np.float64)
        share_pair = oa / full_area_bg[bi]
        for fi, feat in enumerate(sc.S26_CHANNELS):
            if feat in sc.ACS_MEDIAN_SPECS:
                vals_bg = merged[feat].to_numpy(dtype=np.float64)
                vb = np.isfinite(vals_bg)
                vp = vb[bi]
                w = oa[vp]
                num = np.bincount(ci[vp], weights=w * vals_bg[bi][vp], minlength=n_cells)
                den = np.bincount(ci[vp], weights=w, minlength=n_cells)
                s1[:, fi] = np.divide(num, den, out=np.full(n_cells, np.nan), where=den > 0)
                cnt = np.bincount(ci[vp], minlength=n_cells)
                sumv = np.bincount(ci[vp], weights=vals_bg[bi][vp], minlength=n_cells)
                s0[:, fi] = np.divide(sumv, cnt, out=np.full(n_cells, np.nan), where=cnt > 0)
            else:
                num_col, den_col, scale = sc.ACS_RATIO_SPECS[feat]
                num_bg = merged[num_col].to_numpy(dtype=np.float64)
                den_bg = merged[den_col].to_numpy(dtype=np.float64)
                vb = np.isfinite(num_bg) & np.isfinite(den_bg) & (den_bg > 0)
                vp = vb[bi]
                num = np.bincount(ci[vp], weights=num_bg[bi][vp] * share_pair[vp], minlength=n_cells)
                den = np.bincount(ci[vp], weights=den_bg[bi][vp] * share_pair[vp], minlength=n_cells)
                s1[:, fi] = np.divide(scale * num, den, out=np.full(n_cells, np.nan), where=den > 0)
                ratio_bg = merged[feat].to_numpy(dtype=np.float64)
                vr = np.isfinite(ratio_bg)
                vp0 = vr[bi]
                cnt = np.bincount(ci[vp0], minlength=n_cells)
                sumv = np.bincount(ci[vp0], weights=ratio_bg[bi][vp0], minlength=n_cells)
                s0[:, fi] = np.divide(sumv, cnt, out=np.full(n_cells, np.nan), where=cnt > 0)
        snapshot_cache[sy] = {
            "s0": s0, "s1": s1, "coverage_ratio": coverage_ratio, "overlap_count": overlap_cnt,
            "pair_count": int(len(ci)),
        }
        acs_meta_audit[sy].update({
            "overlap_pairs": int(len(ci)),
            "cells_with_zero_coverage": int((coverage_ratio <= 0).sum()),
            "coverage_ratio_min_mean_max": [float(coverage_ratio.min()), float(coverage_ratio.mean()), float(coverage_ratio.max())],
            "overlap_count_mean_max": [float(overlap_cnt.mean()), float(overlap_cnt.max())],
            "s1_missing_fraction_mean": float(np.isnan(s1).mean()),
            "s0_missing_fraction_mean": float(np.isnan(s0).mean()),
            "s1_min_max": [float(np.nanmin(s1)), float(np.nanmax(s1))],
            "median_income_weighting": "bg 中位数按交叠面积归一加权（近似，不做人口加权）",
        })
        log(f"  ACS snapshot {sy}: bg={len(merged)} pairs={len(ci)} coverage_mean={coverage_ratio.mean():.4f}")

    # 各 use_year 的 S1/S0
    S1_raw = np.full((5, n_cells, 26), np.nan, dtype=np.float64)
    S0_raw = np.full((5, n_cells, 26), np.nan, dtype=np.float64)
    COV = np.zeros((5, n_cells), dtype=np.float64)
    OVCNT = np.zeros((5, n_cells), dtype=np.float64)
    AGE = np.zeros((5, n_cells), dtype=np.float64)
    for pos, uy in enumerate(USE_YEARS):
        sy = SOURCE_YEAR_MAP[uy]
        snap = snapshot_cache[sy]
        S1_raw[pos] = snap["s1"]
        S0_raw[pos] = snap["s0"]
        COV[pos] = snap["coverage_ratio"]
        OVCNT[pos] = snap["overlap_count"]
        AGE[pos] = float(uy - sy)

    # 训练期 IQR（退化用 range，仍为 0 则排除）→ 分配不确定性
    train_pos = [USE_YEARS.index(y) for y in train_years if y in USE_YEARS]
    scales: dict[str, dict] = {}
    for fi, feat in enumerate(sc.S26_CHANNELS):
        stacked = np.concatenate([S1_raw[p][:, fi] for p in train_pos])
        vals = stacked[np.isfinite(stacked)]
        if vals.size == 0:
            scales[feat] = {"scale": None, "source": "no_valid_train_values", "excluded": True}
            continue
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        iqr = float(q75 - q25)
        rng = float(vals.max() - vals.min())
        if iqr > 1e-12:
            scales[feat] = {"scale": iqr, "source": "iqr", "excluded": False, "iqr": iqr, "range": rng}
        elif rng > 1e-12:
            scales[feat] = {"scale": rng, "source": "range_fallback_iqr_zero", "excluded": False, "iqr": iqr, "range": rng}
        else:
            scales[feat] = {"scale": None, "source": "constant_excluded", "excluded": True, "iqr": 0.0, "range": 0.0}
    uncertainty = np.full((5, n_cells), np.nan, dtype=np.float64)
    for pos in range(5):
        acc = np.zeros(n_cells, dtype=np.float64)
        cnt = np.zeros(n_cells, dtype=np.float64)
        for fi, feat in enumerate(sc.S26_CHANNELS):
            sc_info = scales[feat]
            if sc_info.get("excluded") or not sc_info.get("scale"):
                continue
            both = np.isfinite(S0_raw[pos][:, fi]) & np.isfinite(S1_raw[pos][:, fi])
            acc[both] += np.abs(S0_raw[pos][both, fi] - S1_raw[pos][both, fi]) / sc_info["scale"]
            cnt[both] += 1.0
        uncertainty[pos] = np.divide(acc, cnt, out=np.full(n_cells, np.nan), where=cnt > 0)
    unc_valid = np.isfinite(uncertainty)

    # 训练中位数填补（先拟合再填补；不跨年反向填充）
    S1_filled = S1_raw.copy()
    unc_filled = uncertainty.copy()
    fill_audit: dict[str, dict] = {}
    gap_medians = {}
    for fi, feat in enumerate(sc.S26_CHANNELS):
        stacked = np.concatenate([S1_raw[p][:, fi] for p in train_pos])
        vals = stacked[np.isfinite(stacked)]
        med = float(np.median(vals)) if vals.size else 0.0
        gap_medians[feat] = med
        miss_by_pos = []
        for pos in range(5):
            miss = ~np.isfinite(S1_filled[pos][:, fi])
            miss_by_pos.append(int(miss.sum()))
            S1_filled[pos, miss, fi] = med
        fill_audit[feat] = {"fill_median_train": med, "missing_by_use_year": dict(zip(map(str, USE_YEARS), miss_by_pos))}
    train_unc_vals = np.concatenate([uncertainty[p] for p in train_pos])
    unc_med = float(np.median(train_unc_vals[np.isfinite(train_unc_vals)])) if np.isfinite(train_unc_vals).any() else 0.0
    unc_missing = []
    for pos in range(5):
        miss = ~np.isfinite(unc_filled[pos])
        unc_missing.append(int(miss.sum()))
        unc_filled[pos][miss] = unc_med

    s_filled = np.zeros((5, n_cells, 30), dtype=np.float64)
    s_filled[:, :, :26] = S1_filled
    s_filled[:, :, 26] = AGE
    s_filled[:, :, 27] = COV
    s_filled[:, :, 28] = OVCNT
    s_filled[:, :, 29] = unc_filled
    if s_filled.shape[2] != 30 or [c for c in socio_channels] != sc.S30_CHANNELS:
        raise ValueError("S 通道顺序与 channels.csv 不一致")

    # 原始有效标记（用于缩放拟合）
    raw_valid = np.ones((30, 5, n_cells), dtype=bool)
    raw_valid[:26] = np.transpose(np.isfinite(S1_raw), (2, 0, 1))
    raw_valid[29] = unc_valid

    np.save(NATIVE / "socioeconomic_matrix.npy", np.transpose(s_filled, (2, 0, 1)).astype(np.float32))  # (30,5,N)
    np.save(NATIVE / "socioeconomic_raw_valid_mask.npy", raw_valid)
    # 长表输出
    rows = []
    for pos, uy in enumerate(USE_YEARS):
        df_y = pd.DataFrame({"grid_id": gids, "use_year": uy, "source_year": SOURCE_YEAR_MAP[uy]})
        for i, c in enumerate(sc.S30_CHANNELS):
            df_y[c] = s_filled[pos, :, i].astype(np.float32)
        rows.append(df_y)
    socio_year = pd.concat(rows, ignore_index=True)
    write_atomic_parquet(socio_year, NATIVE / "socioeconomic_year.parquet")
    # S0/S1 双口径原始长表
    dual_rows = []
    for pos, uy in enumerate(USE_YEARS):
        for fi, feat in enumerate(sc.S26_CHANNELS):
            dual_rows.append(pd.DataFrame({
                "grid_id": gids, "use_year": uy, "source_year": SOURCE_YEAR_MAP[uy], "feature": feat,
                "s0": S0_raw[pos][:, fi].astype(np.float32), "s1": S1_raw[pos][:, fi].astype(np.float32),
            }))
    write_atomic_parquet(pd.concat(dual_rows, ignore_index=True), NATIVE / "socioeconomic_s0_s1.parquet")
    # constant 检查（训练年份切片）
    const_flags = {}
    for fi, feat in enumerate(sc.S26_CHANNELS):
        stacked = np.concatenate([S1_filled[p][:, fi] for p in train_pos])
        const_flags[feat] = bool(np.nanmin(stacked) == np.nanmax(stacked))
    const_flags.update({
        "acs_data_age": bool(np.unique(AGE[train_pos]).size <= 1), "acs_coverage_ratio": bool(np.unique(COV[train_pos]).size <= 1),
        "acs_overlap_count": bool(np.unique(OVCNT[train_pos]).size <= 1), "acs_allocation_uncertainty": bool(np.unique(unc_filled[train_pos]).size <= 1),
    })
    socio_audit = {
        "snapshots": acs_meta_audit, "use_year_mapping": {str(k): v for k, v in SOURCE_YEAR_MAP.items()},
        "train_input_years": [int(y) for y in train_years],
        "train_input_frame_range": [56, 2477],
        "uncertainty_scales": scales,
        "allocation_uncertainty": {
            "definition": "mean over features of |S0-S1| / train_scale; train_scale=IQR over valid train years/cells, fallback range if IQR=0, exclude if still 0",
            "uncertainty_fill_median": unc_med, "uncertainty_missing_before_fill_by_year": dict(zip(map(str, USE_YEARS), unc_missing)),
            "uncertainty_raw_valid_fraction": float(unc_valid.mean()),
            "uncertainty_min_mean_max": [float(np.nanmin(uncertainty)), float(np.nanmean(uncertainty)), float(np.nanmax(uncertainty))],
        },
        "imputation": {"strategy": "train valid median per feature; no cross-year backward fill", "features": fill_audit},
        "constant_columns_in_train": {k: v for k, v in const_flags.items() if v},
        "range_S_filled": {c: [float(s_filled[:, :, i].min()), float(s_filled[:, :, i].max())] for i, c in enumerate(sc.S30_CHANNELS)},
        "notes": [
            "S1 比例项在相同有效来源块组上分别汇总分子分母后相除；中位数用交叠面积归一加权近似；",
            "S0 仅作对照，逐格对有效正交叠块组等权平均；2020 环境为 2020 ACS/TIGER 快照；",
            "2022/2023 沿用 2021 快照并保留 use_year 与 source_year，acs_data_age=use_year-source_year；",
            "缺失码 <0 先剔除再计算；ACS 原始人口为 0/无效时比例缺失并按训练中位数填补。",
        ],
    }
    write_atomic_json(SOCIO_JSON, socio_audit)
    write_atomic_json(SOCIO_DONE, {"timestamp_local": pd.Timestamp.now().isoformat()})
    log("socio section done")
else:
    log("skip socioeconomic (existing).")
    socio_audit = json.loads(SOCIO_JSON.read_text(encoding="utf-8"))

# =============================================================================
# D. 四源时空特征（两分配 × 72 fast 通道，通道优先内存映射）
# =============================================================================
FEATURES_DONE = FEAT / "features_meta.json"
fast_all = reg.loc[reg["order"].le(72) & reg["branch"].eq("fast"), "channel"].tolist()
if len(fast_all) != 72 or any(c.startswith("M_") for c in fast_all):
    raise ValueError(f"非 M fast 通道必须为 72: {len(fast_all)}")
fidx = {n: i for i, n in enumerate(fast_all)}
if REBUILD_FEATURES or not FEATURES_DONE.exists():
    log("== building spatiotemporal features ==")
    c_counts = np.load(NATIVE / "c_counts_total.npy")
    a_counts = np.load(NATIVE / "a_counts_total.npy")
    p_rd = np.load(NATIVE / "rd_p_counts.npy")
    r_rd = np.load(NATIVE / "rd_r_counts.npy")
    rd_index = pd.read_parquet(NATIVE / "rd_index.parquet")
    rd_map = dict(zip(rd_index["reporting_district"].astype(str), rd_index["rd_index"].to_numpy(dtype=np.int64)))
    n_rd = len(rd_map)
    rdw_cell = gid_to_cell[rd_weights["grid_id"].to_numpy(dtype=np.int64)]
    rdw_col = rd_weights["reporting_district"].astype(str).map(rd_map).to_numpy(dtype=np.int64)
    if (rdw_col < 0).any() or len(rdw_col) != len(rd_weights):
        raise ValueError("RD 索引映射失败")
    mats = {}
    alloc_conservation = {}
    for wname in ("w0", "wb", "wl"):
        vals = rd_weights[wname].to_numpy(dtype=np.float64)
        mat = sparse.csr_matrix((vals, (rdw_cell, rdw_col)), shape=(n_cells, n_rd))
        sums = np.asarray(mat.sum(axis=0)).ravel()
        err = float(np.abs(sums - 1.0).max())
        alloc_conservation[wname] = {"max_rd_weight_sum_error": err, "min_sum": float(sums.min()), "max_sum": float(sums.max())}
        if err > 1e-6:
            raise AssertionError(f"分配矩阵 {wname} 守恒误差 {err}")
        mats[wname] = mat
    cov_npz = np.load(NATIVE / "coverage_frames.npz") if (NATIVE / "coverage_frames.npz").exists() else None
    cov_dict = {}
    for s in ("C", "A", "P", "R"):
        if cov_npz is not None and s in cov_npz.files:
            cov_dict[s] = cov_npz[s].astype(bool)
        else:
            # 事件阶段未写 npz 时：只有全年覆盖记录才允许视为全 True，否则报错
            cov_dict[s] = np.ones(T, dtype=bool)
            if coverage_audit[s]["covered_frames"] != T:
                raise ValueError(f"{s} 覆盖帧不完整且缺少 coverage_frames.npz")
    mapping_available = static_raw["rd_mapping_available"].to_numpy(dtype=np.float64) > 0.5
    adj = sc.build_ring_adjacency(rows_kept, cols_kept, height, width)

    def source_ok(src: str) -> np.ndarray:
        cov = cov_dict[src]
        spatial = np.ones(n_cells, dtype=bool) if src in ("C", "A") else mapping_available.copy()
        cv = np.concatenate([[0], np.cumsum(cov.astype(np.int64))])
        win = np.zeros(T, dtype=bool)
        u = np.arange(56, T)
        win[u] = (cv[u + 1] - cv[u - 56]) == 57
        return win[:, None] & spatial[None, :]

    def ring_flags(ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        okt = ok.T.astype(np.float32)
        n1 = (adj[1] @ okt).T >= 4
        n2 = (adj[2] @ okt).T >= 8
        return n1, n2

    (FEAT / "area").mkdir(parents=True, exist_ok=True)
    (FEAT / "mean3").mkdir(parents=True, exist_ok=True)
    mm = {
        "area": np.lib.format.open_memmap(FEAT / "area" / "fast_features.npy", mode="w+", dtype=np.float32, shape=(72, T, n_cells)),
        "mean3": np.lib.format.open_memmap(FEAT / "mean3" / "fast_features.npy", mode="w+", dtype=np.float32, shape=(72, T, n_cells)),
    }
    feature_stats: dict[str, dict] = {"area": {}, "mean3": {}}

    def put(arr: np.ndarray, name: str, allocs: tuple[str, ...]) -> None:
        if name not in fidx:
            raise KeyError(f"未知 fast 通道 {name}")
        a32 = np.asarray(arr, dtype=np.float32)
        idx = fidx[name]
        finite = np.isfinite(a32)
        stats = {
            "min": float(np.min(a32[finite])) if finite.any() else float("nan"),
            "max": float(np.max(a32[finite])) if finite.any() else float("nan"),
            "mean": float(np.mean(a32[finite])) if finite.any() else float("nan"),
            "nan_count": int((~finite).sum()), "nonzero_fraction": float((a32[finite] != 0).mean()) if finite.any() else 0.0,
        }
        for al in allocs:
            mm[al][idx] = a32
            feature_stats[al][name] = stats

    cell_feats = ["x12", "s24", "m3", "b28", "d7", "half", "week", "err"]
    both = ("area", "mean3")

    def process_single(src: str, prefix: str, series: np.ndarray, ok: np.ndarray, n1_ok: np.ndarray, n2_ok: np.ndarray) -> None:
        log(f"  features {prefix.upper()} (single allocation-independent source)")
        dec = sc.decompose_series(series)
        for f in cell_feats:
            put(dec[f], f"{prefix}_{f}", both)
        for feat in ("x12", "d7", "err"):
            v32 = dec[feat].astype(np.float32)
            for radius, minc, flag in ((1, 4, n1_ok), (2, 8, n2_ok)):
                mean_v, good = sc.ring_stat(v32, ok, adj[radius], minc)
                put(np.where(good, mean_v, 0.0), f"{prefix}_n{radius}_{feat}", both)
        put(ok.astype(np.float32), f"{prefix}_ok", both)
        put(n1_ok.astype(np.float32), f"{prefix}_n1_ok", both)
        put(n2_ok.astype(np.float32), f"{prefix}_n2_ok", both)
        del dec
        gc.collect()

    def process_scenario(src: str, prefix: str, rd_arr: np.ndarray, ok: np.ndarray, n1_ok: np.ndarray, n2_ok: np.ndarray) -> None:
        log(f"  features {prefix.upper()} (3 allocation scenarios, area vs mean3)")
        sum_cell = {f: np.zeros((T, n_cells), dtype=np.float64) for f in cell_feats}
        ring_keys = [("n1", "x12"), ("n1", "d7"), ("n1", "err"), ("n2", "x12"), ("n2", "d7"), ("n2", "err")]
        sum_ring = {k: np.zeros((T, n_cells), dtype=np.float64) for k in ring_keys}
        sum_d7 = np.zeros((T, n_cells), dtype=np.float64)
        sumsq_d7 = np.zeros((T, n_cells), dtype=np.float64)
        sum_err = np.zeros((T, n_cells), dtype=np.float64)
        sumsq_err = np.zeros((T, n_cells), dtype=np.float64)
        for mi, mname in enumerate(("w0", "wb", "wl")):
            series = np.asarray(mats[mname] @ rd_arr.T).T.astype(np.float32)
            dec = sc.decompose_series(series)
            for f in cell_feats:
                arr64 = dec[f]
                arr32 = arr64.astype(np.float32)
                sum_cell[f] += arr64
                if mi == 0:
                    put(arr32, f"{prefix}_{f}", ("area",))
                if f == "d7":
                    sum_d7 += arr64
                    sumsq_d7 += arr64 * arr64
                elif f == "err":
                    sum_err += arr64
                    sumsq_err += arr64 * arr64
                if f in ("x12", "d7", "err"):
                    for radius, minc, tag in ((1, 4, "n1"), (2, 8, "n2")):
                        mean_v, good = sc.ring_stat(arr32, ok, adj[radius], minc)
                        mv = np.where(good, mean_v, 0.0).astype(np.float64)
                        if mi == 0:
                            put(mv.astype(np.float32), f"{prefix}_{tag}_{f}", ("area",))
                        sum_ring[(tag, f)] += mv
            del dec, series
            gc.collect()
        for f in cell_feats:
            put((sum_cell[f] / 3.0), f"{prefix}_{f}", ("mean3",))
        for key, acc in sum_ring.items():
            tag, f = key
            put(acc / 3.0, f"{prefix}_{tag}_{f}", ("mean3",))
        mu_d7 = sum_d7 / 3.0
        mu_err = sum_err / 3.0
        sd_d7 = np.sqrt(np.maximum(sumsq_d7 / 3.0 - mu_d7 * mu_d7, 0.0))
        sd_err = np.sqrt(np.maximum(sumsq_err / 3.0 - mu_err * mu_err, 0.0))
        put(sd_d7, f"{prefix}_sd_d7", both)
        put(sd_err, f"{prefix}_sd_err", both)
        put(ok.astype(np.float32), f"{prefix}_ok", both)
        put(n1_ok.astype(np.float32), f"{prefix}_n1_ok", both)
        put(n2_ok.astype(np.float32), f"{prefix}_n2_ok", both)
        del sum_cell, sum_ring, sum_d7, sumsq_d7, sum_err, sumsq_err
        gc.collect()

    # C
    ok_c = source_ok("C"); n1_c, n2_c = ring_flags(ok_c)
    log(f"C mask valid fraction={ok_c.mean():.4f}, n1={n1_c.mean():.4f}, n2={n2_c.mean():.4f}")
    process_single("C", "c", c_counts, ok_c, n1_c, n2_c)
    del ok_c, n1_c, n2_c
    # A
    ok_a = source_ok("A"); n1_a, n2_a = ring_flags(ok_a)
    log(f"A mask valid fraction={ok_a.mean():.4f}, n1={n1_a.mean():.4f}, n2={n2_a.mean():.4f}")
    process_single("A", "a", a_counts, ok_a, n1_a, n2_a)
    del ok_a, n1_a, n2_a
    # P
    ok_p = source_ok("P"); n1_p, n2_p = ring_flags(ok_p)
    log(f"P mask valid fraction={ok_p.mean():.4f}, n1={n1_p.mean():.4f}, n2={n2_p.mean():.4f}")
    process_scenario("P", "p", p_rd, ok_p, n1_p, n2_p)
    del ok_p, n1_p, n2_p
    # R
    ok_r = source_ok("R"); n1_r, n2_r = ring_flags(ok_r)
    log(f"R mask valid fraction={ok_r.mean():.4f}, n1={n1_r.mean():.4f}, n2={n2_r.mean():.4f}")
    process_scenario("R", "r", r_rd, ok_r, n1_r, n2_r)
    del ok_r, n1_r, n2_r
    for al in list(mm.keys()):
        mm[al].flush()
        del mm[al]
    gc.collect()

    # ---- 特征审计 ----
    log("== feature audits ==")
    x = np.arange(57, dtype=np.float64)[:, None]
    dec = sc.decompose_series(x)
    expected_last = {
        "s24": 111.0, "m3": 53.5, "b28": 27.5, "d7": 21.0, "half": -5.5,
        "week": (21.0 - 38.0 - (-5.5)) / 3.0, "err": 56.0 - (38.0 + (-5.5) + (21.0 - 38.0 - (-5.5)) / 3.0),
    }
    formula_errors = {k: float(abs(dec[k][-1, 0] - v)) for k, v in expected_last.items()}
    formula_max_error = max(formula_errors.values())
    if formula_max_error > 1e-9:
        raise AssertionError(f"公式核对失败: {formula_errors}")
    # 未来扰动不影响过去
    rng = np.random.default_rng(2025)
    fake = rng.poisson(2.0, size=(140, 6)).astype(np.float64)
    d1 = sc.decompose_series(fake)
    fake2 = fake.copy()
    fake2[100:] += rng.poisson(7.0, size=(40, 6))
    d2 = sc.decompose_series(fake2)
    fut_diffs = {}
    for k in cell_feats:
        a, b = d1[k][:100], d2[k][:100]
        finite = np.isfinite(a) & np.isfinite(b)
        fut_diffs[k] = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0
    if max(fut_diffs.values()) > 0.0:
        raise AssertionError(f"未来扰动污染过去: {fut_diffs}")
    # 分块 56 前史一致性（真实 C 序列的 5 个稀疏/边界格）
    sample_cells = [0, int(n_cells * 0.25), int(n_cells * 0.5), int(n_cells * 0.75), n_cells - 1]
    real = c_counts[:, sample_cells].astype(np.float64)
    dec_full = sc.decompose_series(real)
    chunk_err = 0.0
    for a_start in (56, 500, 1500, 2500, 3500):
        end = min(a_start + 60, T)
        dec_chunk = sc.decompose_series(real[a_start - 56:end])
        for k in cell_feats:
            ref = dec_full[k][a_start:end]
            got = dec_chunk[k][56: 56 + (end - a_start)]
            fin = np.isfinite(ref) & np.isfinite(got)
            if fin.any():
                chunk_err = max(chunk_err, float(np.max(np.abs(ref[fin] - got[fin]))))
    if chunk_err > 1e-8:
        raise AssertionError(f"分块前史一致性失败: {chunk_err}")
    # 邻环核对（无自环/无重复/边界角不绕回）
    rings_tbl = pd.read_parquet(STUDY / "rings.parquet")
    ring_audit = {
        "rows": int(len(rings_tbl)), "self_loops": int((rings_tbl["grid_id"] == rings_tbl["neighbor_grid_id"]).sum()),
        "duplicate_pairs": int(rings_tbl.duplicated(["grid_id", "neighbor_grid_id"]).sum()),
        "ring1_min_max_neighbors": [int(rings_tbl.loc[rings_tbl["ring"].eq(1)].groupby("grid_id").size().min()), int(rings_tbl.loc[rings_tbl["ring"].eq(1)].groupby("grid_id").size().max())],
        "ring2_min_max_neighbors": [int(rings_tbl.loc[rings_tbl["ring"].eq(2)].groupby("grid_id").size().min()), int(rings_tbl.loc[rings_tbl["ring"].eq(2)].groupby("grid_id").size().max())],
    }
    if ring_audit["self_loops"] or ring_audit["duplicate_pairs"]:
        raise AssertionError(f"邻环表异常: {ring_audit}")
    # 环均值与暴力计算列对照（C n1_x12）
    mm_area_r = np.load(FEAT / "area" / "fast_features.npy", mmap_mode="r")
    mm_mean3_r = np.load(FEAT / "mean3" / "fast_features.npy", mmap_mode="r")
    dec_c_full = sc.decompose_series(c_counts.astype(np.float64))
    cov_c = cov_dict["C"]
    cv_c = np.concatenate([[0], np.cumsum(cov_c.astype(np.int64))])
    win_c = np.zeros(T, dtype=bool)
    u_arr = np.arange(56, T)
    win_c[u_arr] = (cv_c[u_arr + 1] - cv_c[u_arr - 56]) == 57
    ring_cmp_err = 0.0
    idx_ptr, idx_ind = adj[1].indptr, adj[1].indices
    for fr in (200, 1200, 2500):
        for cell in sample_cells:
            if not win_c[fr]:
                continue
            nb = idx_ind[idx_ptr[cell]: idx_ptr[cell + 1]]
            vals = dec_c_full["x12"][fr, nb]
            manual = float(vals.mean()) if len(vals) >= 4 else 0.0
            stored = float(mm_area_r[fidx["c_n1_x12"], fr, cell])
            ring_cmp_err = max(ring_cmp_err, abs(manual - stored))
    if ring_cmp_err > 1e-3:
        raise AssertionError(f"环均值与暴力对照误差过大: {ring_cmp_err}")
    # 分配情景差异与 U 统计（抽样帧）
    probe_frames = np.array([56, 300, 900, 1500, 2400, 3100, 3600])
    scenario_diff = {}
    for name in ("p_x12", "p_d7", "p_err", "r_x12", "r_d7", "r_err", "p_n1_x12", "r_n2_err"):
        i = fidx[name]
        av = np.asarray(mm_area_r[i, probe_frames, :])
        mv = np.asarray(mm_mean3_r[i, probe_frames, :])
        scenario_diff[name] = {
            "max_abs_area_minus_mean3": float(np.max(np.abs(av - mv))),
            "nonzero_fraction_of_difference": float((np.abs(av - mv) > 1e-6).mean()),
            "mean_abs_difference": float(np.mean(np.abs(av - mv))),
        }
    u_stats = {}
    for name in ("p_sd_d7", "p_sd_err", "r_sd_d7", "r_sd_err"):
        i = fidx[name]
        mv = np.asarray(mm_mean3_r[i, 56:T, :])
        u_stats[name] = {"nonzero_fraction": float((mv > 0).mean()), "max": float(mv.max()), "mean": float(mv.mean())}
    del mm_area_r, mm_mean3_r
    features_meta = {
        "schema": "study_v1_feature_store_v1",
        "layouts": {"area": "features/area/fast_features.npy", "mean3": "features/mean3/fast_features.npy"},
        "shape": [72, T, n_cells], "dtype": "float32", "cells": int(n_cells), "frames": int(T),
        "channel_order": fast_all, "blocks": {
            b: reg.loc[reg["order"].le(72) & reg["branch"].eq("fast") & reg["block"].eq(b), "channel"].tolist()
            for b in ("X", "D", "RING_RAW", "J", "U", "Q")
        },
        "mask_convention": "Q 通道为 0/1 有效性；业务通道原始值在无效处可能为 0 或暖启动 NaN，缩放缓存会按通道掩码归零",
        "warmup_frames": 56, "target_frames": 2, "lookback_frames": 28,
    }
    write_atomic_json(FEATURES_DONE, features_meta)
    features_audit = {
        "meta": {k: v for k, v in features_meta.items() if k != "channel_order"},
        "formula_reference": {
            "synthetic_x": "x[u]=u, u=0..56", "expected_at_u56": expected_last,
            "production_values_at_u56": {k: float(dec[k][-1, 0]) for k in expected_last},
            "max_abs_error": formula_max_error, "tolerance": 1e-9, "passed": formula_max_error <= 1e-9,
            "definition": "H=mean(x[t-2k],k=1..28); W=mean(x[t-14k],k=1..4); L=B+D/2; half=(H-L)/2; week=(W-L-half)/3; err=x-(L+half+week)",
        },
        "future_perturbation_invariance": {"perturb_from_frame": 100, "max_abs_diff_before": fut_diffs, "passed": max(fut_diffs.values()) == 0.0},
        "chunked_history_continuity": {"chunk_size": 60, "history_frames": 56, "chunk_starts": [56, 500, 1500, 2500, 3500], "sample_cells": sample_cells, "max_abs_error": chunk_err, "tolerance": 1e-8, "passed": chunk_err <= 1e-8},
        "rings": ring_audit,
        "ring_bruteforce_check": {"channel": "c_n1_x12", "frames": [200, 1200, 2500], "sample_cells": sample_cells, "max_abs_error": float(ring_cmp_err), "tolerance": 1e-3},
        "allocation_matrix_conservation": alloc_conservation,
        "scenario_area_vs_mean3_sample_frames": scenario_diff,
        "uncertainty_U_stats_on_train_test": u_stats,
        "channel_stats": feature_stats,
        "passed": True,
    }
    write_atomic_json(sc.AUDIT / "features.json", features_audit)
    log("features section done")
else:
    log("skip features (existing).")
    features_meta = json.loads(FEATURES_DONE.read_text(encoding="utf-8"))
    features_audit = json.loads((sc.AUDIT / "features.json").read_text(encoding="utf-8"))

# =============================================================================
# E. 切分、缩放缓存、实验视图与审计
# =============================================================================
CACHE_META = CACHE / "common" / "meta.json"
if REBUILD_CACHE or not (CACHE_META.exists() and (sc.AUDIT / "views.json").exists()):
    log("== building sequence splits, scaled cache, and views ==")
    split_index = sc.build_sequence_index()
    write_atomic_parquet(split_index, NATIVE / "split_index.parquet")
    split_audit = {
        "schema": "study_v1_split_v1", "split_ranges_on_s": sc.SPLIT_RANGES, "split_candidate_count": 3623,
        "split_counts": sc.SPLIT_COUNTS, "train_cut": sc.TRAIN_CUT, "val_cut": sc.VAL_CUT,
        "lookback_frames": sc.LOOKBACK_FRAMES, "target_frames": sc.TARGET_FRAMES,
        "feature_history_frames": sc.FEATURE_HISTORY, "purge_frames": sc.PURGE_FRAMES,
        "sequence_fields": list(split_index.columns),
        "isolation_checks": [
            {"left": "train", "right": "validation",
             "left_target_end": str(split_index.loc[split_index["split"].eq("train"), "target_interval_end"].max()),
             "right_raw_history_start": str(split_index.loc[split_index["split"].eq("validation"), "raw_history_start"].min()),
             "margin_frames": int((split_index.loc[split_index["split"].eq("validation"), "raw_history_start"].min() - split_index.loc[split_index["split"].eq("train"), "target_interval_end"].max()).total_seconds() // (sc.FRAME_HOURS * 3600))},
            {"left": "validation", "right": "test",
             "left_target_end": str(split_index.loc[split_index["split"].eq("validation"), "target_interval_end"].max()),
             "right_raw_history_start": str(split_index.loc[split_index["split"].eq("test"), "raw_history_start"].min()),
             "margin_frames": int((split_index.loc[split_index["split"].eq("test"), "raw_history_start"].min() - split_index.loc[split_index["split"].eq("validation"), "target_interval_end"].max()).total_seconds() // (sc.FRAME_HOURS * 3600))},
        ],
        "first_prediction_starts": {s: str(g["target_interval_start"].iloc[0]) for s, g in split_index.groupby("split", sort=False)},
        "last_label_ends": {s: str(g["target_interval_end"].iloc[-1]) for s, g in split_index.groupby("split", sort=False)},
        "expected_contract": {"train_first_prediction_start": "2019-02-12 00:00:00", "test_first_prediction_start": "2023-04-03 12:00:00", "test_last_label_end": "2024-01-01 00:00:00"},
    }
    if split_audit["first_prediction_starts"]["train"] != "2019-02-12 00:00:00" or split_audit["first_prediction_starts"]["test"] != "2023-04-03 12:00:00":
        raise AssertionError(f"切分时间锚点不符: {split_audit['first_prediction_starts']}")
    write_atomic_json(sc.AUDIT / "split.json", split_audit)

    # ---- 签名 ----
    def hash_cached(path: Path) -> str:
        cache_path = NATIVE / "hash_cache.json"
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        key = str(path.relative_to(ROOT)).replace("\\", "/")
        st = path.stat()
        entry = cache.get(key)
        if entry is None or entry.get("size") != st.st_size or entry.get("mtime_ns") != st.st_mtime_ns:
            cache[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sc.sha256_file(path)}
            write_atomic_json(cache_path, cache)
        return cache[key]["sha256"]

    raw_hashes = {}
    for sub in ("crime", "arrests", "calls_for_service", "ripa", "temporal", "grid", "police_geography", "environment", "acs", "taxonomies"):
        for p in sorted((ROOT / "data" / sub).rglob("*")):
            if p.is_file():
                raw_hashes[str(p.relative_to(ROOT)).replace("\\", "/")] = hash_cached(p)
    geom_hashes = {name: hash_cached(STUDY / name) for name in ("grid_meta.json", "grid_reference.parquet", "rd_weights.parquet", "rings.parquet", "static_grid.parquet", "analysis_grid.geojson")}
    feature_hashes = {al: sc.sha256_file(FEAT / al / "fast_features.npy") for al in ("area", "mean3")}
    code_hashes = {name: sc.sha256_file(ROOT / name) for name in ("src/study_core.py", "src/common_utils.py", "1_build_grid_and_env.py", "2_build_dataset.py")}
    data_signature = sc.sha256_json({"schema": sc.STUDY_VERSION, "raw_inputs": raw_hashes, "geometry": geom_hashes,
                                     "features": feature_hashes, "feature_meta": sc.sha256_json(features_meta), "code": code_hashes})
    split_signature = sc.sha256_json({"schema": "study_v1_split_v1", "ranges": sc.SPLIT_RANGES, "counts": sc.SPLIT_COUNTS,
                                      "lookback": sc.LOOKBACK_FRAMES, "target": sc.TARGET_FRAMES, "history": sc.FEATURE_HISTORY,
                                      "purge": sc.PURGE_FRAMES, "fields": list(split_index.columns)})
    target_signature = sc.sha256_json({"schema": "study_v1_target_v1", "target_meta": target_meta,
                                       "target_file_sha256": hash_cached(NATIVE / "target_next_24h.parquet"),
                                       "target_effective_sha256": sc.sha256_file(NATIVE / "target_effective.npy")})
    log(f"signatures: data={data_signature[:12]} split={split_signature[:12]} target={target_signature[:12]}")

    # ---- 缩放缓存 ----
    (CACHE / "common").mkdir(parents=True, exist_ok=True)
    for al in ("area", "mean3"):
        (CACHE / al).mkdir(parents=True, exist_ok=True)
    reg_names = list(reg["channel"])
    ch_transform = dict(zip(reg["channel"], reg["transform"]))
    ch_mask = {c: ("" if pd.isna(m) else str(m)) for c, m in zip(reg["channel"], reg["mask"])}

    cache_channels = {"fast": fast_all, "temporal": list(temp_channels), "socioeconomic": list(socio_channels), "static": list(static_names)}
    scalers: dict[str, Any] = {"schema": "study_v1_scalers_v1", "split_signature": split_signature, "fit_frames": [56, 2477],
                               "fit_support_rule": "只使用训练序列实际覆盖的输入帧 [56,2477)、有效格和通道有效掩码/年度切片；无效位置变换后置 0 并保留掩码",
                               "fast": {}, "temporal": {}, "socioeconomic": {}, "static": {}}
    train_years = sorted(set(int(y) for y in frames[56:2477].year.to_numpy().tolist()))
    train_year_pos = [i for i, y in enumerate(sc.YEARS) if y in train_years]
    scalers["fit_years"] = [int(y) for y in train_years]

    raw_area = np.load(FEAT / "area" / "fast_features.npy", mmap_mode="r")
    q_names = [c for c in fast_all if c.endswith("_ok")]
    q_masks = {name: (np.asarray(raw_area[fidx[name]]) > 0.5) for name in q_names}
    for al in ("area", "mean3"):
        log(f"  scaling fast channels for allocation={al}")
        raw = raw_area if al == "area" else np.load(FEAT / al / "fast_features.npy", mmap_mode="r")
        tmp_fast_path = CACHE / al / "fast_compact_tmp.npy"
        out = np.lib.format.open_memmap(tmp_fast_path, mode="w+", dtype=np.float32, shape=(72, T, n_cells))
        st_al = {}
        for ci, name in enumerate(fast_all):
            tform = ch_transform[name]
            values = np.array(raw[ci], dtype=np.float32)
            if tform == "none":
                scaled = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                st = {"transform": "none", "n_valid_train": int(values.shape[0] * values.shape[1]), "constant": False}
            else:
                mname = ch_mask[name]
                mb = q_masks[mname]
                fit_mask = np.zeros((T, n_cells), dtype=bool)
                fit_mask[56:2477] = mb[56:2477]
                scaled, st = sc.fit_transform(values, fit_mask, tform)
                scaled = np.where(mb, np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32)
                st["mask_channel"] = mname
                st["masked_invalid_train_positions"] = int((~mb[56:2477]).sum())
                st["min_scaled"] = float(scaled.min())
                st["max_scaled"] = float(scaled.max())
            out[ci] = scaled
            st_al[name] = st
        out.flush()
        del out, raw
        log(f"  converting scaled fast cache ({al}) to canvas layout (T,H,W,72)")
        tmp_mm = np.load(tmp_fast_path, mmap_mode="r")
        canvas_mm = np.lib.format.open_memmap(CACHE / al / "fast.npy", mode="w+", dtype=np.float32, shape=(T, height, width, 72))
        idx_grid = (rows_kept * width + cols_kept)
        chunk_frames = 96
        for f0 in range(0, T, chunk_frames):
            f1 = min(f0 + chunk_frames, T)
            block = np.zeros((f1 - f0, height * width, 72), dtype=np.float32)
            sub = np.asarray(tmp_mm[:, f0:f1, :])
            block[:, idx_grid, :] = np.transpose(sub, (1, 2, 0))
            canvas_mm[f0:f1] = block.reshape(f1 - f0, height, width, 72)
        canvas_mm.flush()
        # Windows: sub/block 可能仍持有 memmap 缓冲视图，必须先释放再 unlink
        del block, sub, canvas_mm, tmp_mm
        gc.collect()
        tmp_fast_path.unlink()
        scalers["fast"][al] = st_al
        gc.collect()
    del raw_area, q_masks
    gc.collect()

    # 时间上下文缩放（共同缓存）
    temporal_raw = np.load(NATIVE / "temporal_matrix.npy")
    temporal_scaled = np.zeros((len(temp_channels), T), dtype=np.float32)
    st_t = {}
    fit_mask_t = np.zeros((T, 1), dtype=bool)
    fit_mask_t[56:2477, 0] = True
    for ci, name in enumerate(temp_channels):
        vals = temporal_raw[ci].reshape(T, 1)
        scaled, st = sc.fit_transform(vals, fit_mask_t, ch_transform[name])
        temporal_scaled[ci] = scaled.reshape(T)
        st_t[name] = st
    np.save(CACHE / "common" / "temporal.npy", temporal_scaled)
    scalers["temporal"] = st_t

    # 社会经济缩放
    socio_raw = np.load(NATIVE / "socioeconomic_matrix.npy")
    socio_valid = np.load(NATIVE / "socioeconomic_raw_valid_mask.npy")
    socio_scaled = np.zeros((len(socio_channels), 5, n_cells), dtype=np.float32)
    st_s = {}
    for ci, name in enumerate(socio_channels):
        vals = socio_raw[ci].astype(np.float64)
        fit_mask = socio_valid[ci].copy()
        for pos in range(5):
            if pos not in train_year_pos:
                fit_mask[pos, :] = False
        scaled, st = sc.fit_transform(vals, fit_mask, ch_transform[name])
        socio_scaled[ci] = scaled
        st["train_year_positions"] = train_year_pos
        st_s[name] = st
    np.save(CACHE / "common" / "socioeconomic.npy", socio_scaled)
    scalers["socioeconomic"] = st_s

    # 静态缩放
    static_raw_mat = static_raw[static_names].to_numpy(dtype=np.float64).T
    static_scaled = np.zeros((len(static_names), n_cells), dtype=np.float32)
    st_st = {}
    for ci, name in enumerate(static_names):
        vals = static_raw_mat[ci].reshape(n_cells, 1)
        scaled, st = sc.fit_transform(vals, np.ones((n_cells, 1), dtype=bool), ch_transform[name])
        static_scaled[ci] = scaled.reshape(n_cells)
        st_st[name] = st
    np.save(CACHE / "common" / "static.npy", static_scaled)
    scalers["static"] = st_st
    constant_channels = []
    for branch_name in ("fast", "temporal", "socioeconomic", "static"):
        if branch_name == "fast":
            for al in ("area", "mean3"):
                for c, st in scalers["fast"][al].items():
                    if st.get("constant"):
                        constant_channels.append(f"{al}:{c}")
        else:
            for c, st in scalers[branch_name].items():
                if st.get("constant"):
                    constant_channels.append(f"{branch_name}:{c}")
    scalers["constant_channels"] = sorted(set(constant_channels))
    write_atomic_json(sc.AUDIT / "scalers.json", scalers)

    # 目标/掩码/权重画布缓存
    target_eff = np.load(NATIVE / "target_effective.npy")
    target_canvas = np.lib.format.open_memmap(CACHE / "common" / "target_canvas.npy", mode="w+", dtype=np.float32, shape=(T, height, width))
    canvas = np.zeros((height, width), dtype=np.float32)
    for t in range(T):
        if t < T - 1:
            canvas[:] = 0.0
            canvas[rows_kept, cols_kept] = np.nan_to_num(target_eff[t], nan=0.0)
            target_canvas[t] = canvas
        else:
            target_canvas[t] = 0.0
    target_canvas.flush()
    del target_canvas
    mask_canvas = np.zeros((height, width), dtype=bool)
    mask_canvas[rows_kept, cols_kept] = True
    weight_canvas = np.zeros((height, width), dtype=np.float32)
    weight_canvas[rows_kept, cols_kept] = grid_ref["analysis_weight"].to_numpy(dtype=np.float32)
    np.save(CACHE / "common" / "mask.npy", mask_canvas)
    np.save(CACHE / "common" / "analysis_weight.npy", weight_canvas)
    np.save(CACHE / "common" / "target_valid_frames.npy", np.load(NATIVE / "target_valid_frames.npy"))
    np.save(CACHE / "common" / "cell_rows.npy", rows_kept.astype(np.int32))
    np.save(CACHE / "common" / "cell_cols.npy", cols_kept.astype(np.int32))

    cache_meta = {
        "schema": "study_v1_model_cache_v1",
        "fast_paths": {"area": "model_cache/area/fast.npy", "mean3": "model_cache/mean3/fast.npy"},
        "fast_layout": "frame,height,width,channel float32; channel axis follows cache channels.fast",
        "common_paths": {
            "temporal": "model_cache/common/temporal.npy", "socioeconomic": "model_cache/common/socioeconomic.npy",
            "static": "model_cache/common/static.npy", "target_canvas": "model_cache/common/target_canvas.npy",
            "mask": "model_cache/common/mask.npy", "analysis_weight": "model_cache/common/analysis_weight.npy",
            "target_valid_frames": "model_cache/common/target_valid_frames.npy",
            "cell_rows": "model_cache/common/cell_rows.npy", "cell_cols": "model_cache/common/cell_cols.npy",
        },
        "shapes": {"fast": [T, height, width, 72], "temporal": [len(temp_channels), T], "socioeconomic": [len(socio_channels), 5, n_cells],
                   "static": [len(static_names), n_cells], "target_canvas": [T, height, width]},
        "channels": cache_channels, "use_years": list(sc.YEARS),
        "grid": {"height": height, "width": width, "cell_size_m": size, "x0": x0, "y1": y1, "n_effective_cells": int(n_cells),
                 "n_frames": int(T), "frame_hours": sc.FRAME_HOURS, "study_start": sc.STUDY_START},
        "target": target_meta, "dtype": "float32",
        "signatures": {"data_signature": data_signature, "split_signature": split_signature, "target_signature": target_signature},
        "split_counts": sc.SPLIT_COUNTS,
    }
    write_atomic_json(CACHE_META, cache_meta)

    # ---- 视图清单 ----
    views_audit = {"schema": "study_v1_views_v1", "data_signature": data_signature, "split_signature": split_signature,
                   "target_signature": target_signature, "views": {}}
    all_view_sigs = {}
    for exp in ("CTRL", "CORE", "CORE_TS"):
        plan = sc.get_experiment_plan(exp)
        sc.require_mobility_ready(plan)
        alloc = plan["allocation"]
        branches_info = {}
        for b in ("fast", "temporal", "socioeconomic", "static"):
            cols = plan["channels"][b]
            cache_cols = cache_channels[b]
            missing_cols = [c for c in cols if c not in cache_cols]
            if missing_cols:
                raise ValueError(f"{exp}.{b} 不在缓存通道: {missing_cols}")
            idxs = [cache_cols.index(c) for c in cols]
            if b == "fast":
                path = cache_meta["fast_paths"][alloc]
                shape = cache_meta["shapes"]["fast"]
            elif b == "temporal":
                path = cache_meta["common_paths"][b]
                shape = cache_meta["shapes"][b]
            elif b == "socioeconomic":
                path = cache_meta["common_paths"][b]
                shape = cache_meta["shapes"][b]
            else:
                path = cache_meta["common_paths"][b]
                shape = cache_meta["shapes"][b]
            branches_info[b] = {
                "columns": cols, "indices": idxs, "count": len(cols), "cache_path": path, "cache_shape": shape,
                "dtype": "float32", "transforms": {c: ch_transform[c] for c in cols},
                "masks": {c: ch_mask[c] for c in cols if ch_mask[c]},
                "scaler_stats": {c: (scalers["fast"][alloc][c] if b == "fast" else scalers[b][c]) for c in cols},
            }
        view_sig = sc.sha256_json({
            "schema": "study_v1_view_v1", "experiment": exp, "allocation": alloc, "mobility": plan["mobility"],
            "branches": {b: {"columns": info["columns"], "transforms": info["transforms"]} for b, info in branches_info.items()},
            "data_signature": data_signature, "split_signature": split_signature, "target_signature": target_signature,
        })
        manifest = {
            "schema": "study_v1_view_manifest_v1", "experiment": exp, "allocation": alloc, "mobility": plan["mobility"],
            "branches": branches_info, "channel_order_source": "TRAE_HANDOFF/channels.csv (order asc)",
            "missing_policy": {
                "fast_dynamic_invalid": "变换后按 Q 掩码置 0；画布非市域与无效格为 0",
                "temporal": "TX 暖启动缺失按训练输入帧[56,2477)中位数填补；其余完整",
                "socioeconomic": "S 缺失先剔除非正值码，再按训练有效年份/格中位数填补；2022/2023 沿用 2021 快照",
                "static": "无缺失；500m 等固定背景为回顾性快照",
            },
            "dependency_history": [
                "raw public sources (crime/arrests/CFS/RIPA/calendar/weather/major_events/ACS/TIGER/LARIAC/OSM/businesses/stations)",
                "native event counts + RD half-day counts + target_next_24h",
                "study_v1 feature store (area/mean3) + temporal + socioeconomic + static",
                "model_cache scaled arrays (fit on train input frames [56,2477) / train years)",
            ],
            "target": target_meta, "split": {"split_counts": sc.SPLIT_COUNTS, "lookback_frames": sc.LOOKBACK_FRAMES, "target_frames": sc.TARGET_FRAMES},
            "cache_common_paths": cache_meta["common_paths"], "grid": cache_meta["grid"],
            "signatures": {"data_signature": data_signature, "split_signature": split_signature, "target_signature": target_signature, "view_signature": view_sig},
            "view_signature": view_sig,
        }
        write_atomic_json(VIEW_DIR / exp / "dataset_manifest.json", manifest)
        all_view_sigs[exp] = view_sig
        views_audit["views"][exp] = {
            "allocation": alloc, "mobility": plan["mobility"],
            "branch_counts": {b: info["count"] for b, info in branches_info.items()},
            "channels": plan["channels"], "view_signature": view_sig,
            "signatures": manifest["signatures"],
        }
    # 视图契约断言
    ctrl = views_audit["views"]["CTRL"]
    if ctrl["allocation"] != "area" or ctrl["branch_counts"] != {"fast": 16, "temporal": 14, "socioeconomic": 26, "static": 21}:
        raise AssertionError(f"CTRL 视图契约异常: {ctrl}")
    if any(c in ctrl["channels"]["fast"] for c in ctrl["channels"]["fast"] if c.split("_")[0] in ("p", "r") and "_sd_" in c):
        raise AssertionError("CTRL 不应包含 U 差异通道")
    if views_audit["views"]["CORE"]["branch_counts"] != {"fast": 72, "temporal": 14, "socioeconomic": 26, "static": 21}:
        raise AssertionError("CORE 视图契约异常")
    if views_audit["views"]["CORE_TS"]["branch_counts"] != {"fast": 72, "temporal": 24, "socioeconomic": 30, "static": 21}:
        raise AssertionError("CORE_TS 视图契约异常")
    views_audit["contract_checks"] = {"CTRL_uses_X_and_Q_only_no_mean3_or_D_U": True, "CORE_72_fast": True, "CORE_TS_full_context": True,
                                      "view_signatures_distinct": len(set(all_view_sigs.values())) == 3}
    write_atomic_json(sc.AUDIT / "views.json", views_audit)
    signatures = {"data_signature": data_signature, "split_signature": split_signature, "target_signature": target_signature,
                  "view_signatures": all_view_sigs, "raw_hash_count": len(raw_hashes), "geometry_hashes": geom_hashes,
                  "feature_hashes": feature_hashes, "code_hashes": code_hashes}
    write_atomic_json(NATIVE / "signatures.json", signatures)
    log("cache and views done")
else:
    log("skip cache/views (existing).")
    cache_meta = json.loads(CACHE_META.read_text(encoding="utf-8"))
    scalers = json.loads((sc.AUDIT / "scalers.json").read_text(encoding="utf-8"))
    views_audit = json.loads((sc.AUDIT / "views.json").read_text(encoding="utf-8"))
    split_audit = json.loads((sc.AUDIT / "split.json").read_text(encoding="utf-8"))
    signatures = json.loads((NATIVE / "signatures.json").read_text(encoding="utf-8"))

# =============================================================================
# F. 合并上下文审计 context.json
# =============================================================================
static_min = static_raw[static_names].min().to_dict()
static_max = static_raw[static_names].max().to_dict()
static_const = [c for c in static_names if static_raw[c].nunique() <= 1]
geom_audit_cur = json.loads((sc.AUDIT / "geometry.json").read_text(encoding="utf-8")) if (sc.AUDIT / "geometry.json").exists() else {}
context_audit = {
    "schema": "study_v1_context_v1",
    "temporal": temporal_audit, "socioeconomic": socio_audit,
    "static": {"channels": static_names, "min": {k: float(v) for k, v in static_min.items()}, "max": {k: float(v) for k, v in static_max.items()},
               "constant_columns": static_const, "n_rows": int(len(static_raw)),
               "snapshot_note": "LARIAC 2020 / OSM 2020-01 / 商业登记固定背景 / 2020 警力设施；回顾性静态背景"},
    "target": target_meta, "source_coverage": coverage_audit,
    "old_defect_retests": {
        "major_events_header_literal_lookup_found": temporal_audit["events"]["old_naive_literal_lookup_found"],
        "major_events_normalized_lookup_found": temporal_audit["events"]["normalized_lookup_found"],
        "major_events_rows_by_start_year_2019_2023": temporal_audit["events"]["rows_by_start_year_2019_2023"],
        "weather_hours_per_frame_minmax": [temporal_audit["weather"]["min_valid_hours"], temporal_audit["weather"]["max_valid_hours"]],
        "calendar_halfday_mismatch": temporal_audit["calendar"]["half_day_pm_mismatch"],
        "acs_invalid_codes_before_clean": {str(y): v["invalid_code_values_before_clean"] for y, v in socio_audit["snapshots"].items()},
        "building_height_unit": geom_audit_cur.get("buildings", {}).get("height_unit", "recorded in geometry.json"),
        "socio_median_weighting": "overlap_area_normalized_approximation_logged",
    },
    "signatures": {k: signatures[k] for k in ("data_signature", "split_signature", "target_signature", "view_signatures")},
}
write_atomic_json(sc.AUDIT / "context.json", context_audit)
write_atomic_json(NATIVE / "context_stage_done.json", {"timestamp_local": pd.Timestamp.now().isoformat()})
log("dataset build complete: all audit files written")
print("[2_build_dataset complete]", flush=True)
