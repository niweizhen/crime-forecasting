"""study_v1 共享纯函数：通道计划解析、时间/几何映射、特征分解、缩放、切分。

只包含无状态、可单测的领域函数；编号脚本负责 IO 编排，不在导入时执行流程。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import intersects_xy

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "TRAE_HANDOFF"
DATA = ROOT / "data"
PROCESSED_STUDY = DATA / "processed" / "study_v1"
NATIVE = PROCESSED_STUDY / "native"
FEATURES = PROCESSED_STUDY / "features"
VIEWS = PROCESSED_STUDY / "views"
CACHE = PROCESSED_STUDY / "model_cache"
OUT = ROOT / "outputs" / "study_v1"
AUDIT = OUT / "audit"
SMOKE = OUT / "smoke"
REPORTS = OUT / "reports"
RUNS = OUT / "runs"

STUDY_VERSION = "study_v1"
STUDY_START = "2019-01-01"
STUDY_END_EXCLUSIVE = "2024-01-01"
FRAME_HOURS = 12
CELL_SIZE_M = 500.0
EPSG_METRIC = 32611
YEAR_START, YEAR_END = 2019, 2023
YEARS = (2019, 2020, 2021, 2022, 2023)
CRIME_FAMILIES = ("violent_personal", "robbery", "burglary_intrusion", "vehicle_property", "disorder_threat_weapon")
N_FRAMES = 3652

LOOKBACK_FRAMES = 28
TARGET_FRAMES = 2
FEATURE_HISTORY = 56          # 每个输入帧需要前 56 帧完整历史
PURGE_FRAMES = FEATURE_HISTORY + LOOKBACK_FRAMES + TARGET_FRAMES  # 86
TRAIN_CUT = int(0.70 * 3623)  # 2536
VAL_CUT = int(0.85 * 3623)    # 3079
SPLIT_RANGES = {
    "train": (56, 2450),
    "validation": (2536, 2993),
    "test": (3079, 3623),
}
SPLIT_COUNTS = {k: v[1] - v[0] for k, v in SPLIT_RANGES.items()}  # 2394 / 457 / 544
FEATURE_CHANNEL_COUNT = 72  # 60 业务量 + 12 个 Q 标记（无 M）

M_VISIT_GROUPS = ("const", "manu", "sale", "transp", "services", "educ", "health", "recr", "food", "public", "other")

# 26 个 S 通道的 ACS 构造口径（变量名沿用 channels.csv）
S26_CHANNELS = [
    "pct_female", "median_age_male", "median_age_female",
    "pct_white_alone", "pct_black_african_american", "pct_american_indian_alaska_native",
    "pct_asian_alone", "pct_native_hawaiian_other", "pct_other_race_alone",
    "pct_employed_16plus", "pct_unemployed_16plus", "pct_armed_forces_16plus", "pct_not_in_labor_force",
    "median_household_income",
    "pct_no_schooling_25plus", "pct_high_school_diploma", "pct_bachelor_degree", "pct_professional_school_degree",
    "pct_male_never_married", "pct_male_currently_married", "pct_male_widowed", "pct_male_divorced",
    "pct_female_never_married", "pct_female_currently_married", "pct_female_widowed", "pct_female_divorced",
]
SX_CHANNELS = ["acs_data_age", "acs_coverage_ratio", "acs_overlap_count", "acs_allocation_uncertainty"]
S30_CHANNELS = S26_CHANNELS + SX_CHANNELS
ACS_API_VARIABLES = [
    "NAME", "B01001_001E", "B01001_026E", "B01002_002E", "B01002_003E",
    "B02001_001E", "B02001_002E", "B02001_003E", "B02001_004E", "B02001_005E",
    "B02001_006E", "B02001_007E", "B23025_001E", "B23025_003E", "B23025_004E",
    "B23025_005E", "B23025_006E", "B23025_007E", "B19013_001E", "B15003_002E",
    "B15003_017E", "B15003_001E", "B15003_022E", "B15003_024E", "B12001_001E",
    "B12001_002E", "B12001_003E", "B12001_004E", "B12001_009E", "B12001_010E",
    "B12001_011E", "B12001_012E", "B12001_013E", "B12001_018E", "B12001_019E",
]
# 比例类字段 (分子, 分母, 尺度) ; 中位数字段单独处理
ACS_RATIO_SPECS = {
    "pct_female": ("B01001_026E", "B01001_001E", 100.0),
    "pct_white_alone": ("B02001_002E", "B02001_001E", 100.0),
    "pct_black_african_american": ("B02001_003E", "B02001_001E", 100.0),
    "pct_american_indian_alaska_native": ("B02001_004E", "B02001_001E", 100.0),
    "pct_asian_alone": ("B02001_005E", "B02001_001E", 100.0),
    "pct_native_hawaiian_other": ("B02001_006E", "B02001_001E", 100.0),
    "pct_other_race_alone": ("B02001_007E", "B02001_001E", 100.0),
    "pct_employed_16plus": ("B23025_004E", "B23025_001E", 100.0),
    "pct_unemployed_16plus": ("B23025_005E", "B23025_001E", 100.0),
    "pct_armed_forces_16plus": ("B23025_006E", "B23025_001E", 100.0),
    "pct_not_in_labor_force": ("B23025_007E", "B23025_001E", 100.0),
    "pct_no_schooling_25plus": ("B15003_002E", "B15003_001E", 100.0),
    "pct_high_school_diploma": ("B15003_017E", "B15003_001E", 100.0),
    "pct_bachelor_degree": ("B15003_022E", "B15003_001E", 100.0),
    "pct_professional_school_degree": ("B15003_024E", "B15003_001E", 100.0),
    "pct_male_never_married": ("B12001_003E", "B12001_002E", 100.0),
    "pct_male_currently_married": ("B12001_004E", "B12001_002E", 100.0),
    "pct_male_widowed": ("B12001_009E", "B12001_002E", 100.0),
    "pct_male_divorced": ("B12001_010E", "B12001_002E", 100.0),
    "pct_female_never_married": ("B12001_012E", "B12001_011E", 100.0),
    "pct_female_currently_married": ("B12001_013E", "B12001_011E", 100.0),
    "pct_female_widowed": ("B12001_018E", "B12001_011E", 100.0),
    "pct_female_divorced": ("B12001_019E", "B12001_011E", 100.0),
}
ACS_MEDIAN_SPECS = {
    "median_age_male": "B01002_002E",
    "median_age_female": "B01002_003E",
    "median_household_income": "B19013_001E",
}
ACS_COUNT_SPECS = {
    "total_population": "B01001_001E",
    "female_population": "B01001_026E",
    "race_total": "B02001_001E",
    "employment_total": "B23025_001E",
    "education_total": "B15003_001E",
    "marriage_total": "B12001_001E",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))


def sha256_file(path: str | Path, block: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(block), b""):
            h.update(part)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 通道与实验计划（只读研究元数据，不依赖验收脚本）
# ---------------------------------------------------------------------------

def read_channel_registry() -> pd.DataFrame:
    df = pd.read_csv(HANDOFF / "channels.csv", encoding="utf-8-sig", dtype={"channel": str, "block": str, "branch": str, "transform": str})
    df["order"] = df["order"].astype(int)
    if len(df) != 176 or df["channel"].nunique() != 176 or df["order"].tolist() != list(range(1, 177)):
        raise ValueError("channels.csv 必须为 176 个唯一通道且 order=1..176")
    df["mask"] = df["mask"].fillna("").astype(str).str.strip()
    return df.reset_index(drop=True)


def read_experiment_registry() -> pd.DataFrame:
    df = pd.read_csv(HANDOFF / "experiments.csv", encoding="utf-8-sig", dtype=str)
    return df.reset_index(drop=True)


def get_experiment_plan(name: str) -> dict[str, Any]:
    channels = read_channel_registry()
    exps = read_experiment_registry()
    matches = exps.loc[exps["experiment"].eq(name)]
    if matches.empty:
        raise KeyError(f"未知实验 {name}")
    row = matches.iloc[0]
    blocks = [b.strip() for b in str(row["blocks"]).split("+")]
    if len(blocks) != len(set(blocks)):
        raise ValueError(f"实验 {name} 块重复")
    chosen = channels.loc[channels["block"].isin(blocks)].sort_values("order")
    if len(chosen) != int(row["total"]):
        raise ValueError(f"实验 {name} 通道总数不符: {len(chosen)} != {row['total']}")
    selected = set(chosen["channel"])
    for ch, mask in zip(chosen["channel"], chosen["mask"]):
        if mask and mask not in selected:
            raise ValueError(f"实验 {name} 通道 {ch} 缺少掩码 {mask}")
    branches = {}
    for b in ("fast", "temporal", "socioeconomic", "static"):
        cols = chosen.loc[chosen["branch"].eq(b), "channel"].tolist()
        if len(cols) != int(row[b]):
            raise ValueError(f"实验 {name} 分支 {b} 维度不符: {len(cols)} != {row[b]}")
        branches[b] = cols
    transforms = dict(zip(chosen["channel"], chosen["transform"]))
    masks = dict(zip(chosen["channel"], chosen["mask"]))
    plan = {
        "experiment": name,
        "blocks": blocks,
        "allocation": str(row["allocation"]),
        "mobility": str(row["mobility"]),
        "channels": branches,
        "transforms": transforms,
        "masks": masks,
        "total": int(row["total"]),
        "compare": "" if pd.isna(row["compare"]) else str(row["compare"]),
    }
    return plan


def require_mobility_ready(plan: dict[str, Any]) -> None:
    """首轮无 Advan 文件：主动请求任何 M 依赖配置时返回清晰错误。"""
    m_blocks = {c for c in plan["channels"]["fast"] if c.startswith("M_") or c in {"m_obs", "m_ok", "m_n1_ok", "m_n2_ok"}}
    if plan["mobility"] != "none" or m_blocks:
        root = DATA / "mobility" / "advan_weekly"
        present = root.exists() and any(p.is_file() for p in root.rglob("*"))
        raise RuntimeError(
            f"实验 {plan['experiment']} 需要移动性数据 M（mobility={plan['mobility']}），"
            f"但 data/mobility/advan_weekly 授权文件{'存在但尚未审计' if present else '缺失'}；"
            "首轮 CTRL/CORE/CORE_TS 不使用任何 M 通道。"
        )


def ordered_channels(plan: dict[str, Any]) -> pd.DataFrame:
    channels = read_channel_registry()
    selected = set(c for cols in plan["channels"].values() for c in cols)
    return channels.loc[channels["channel"].isin(selected)].sort_values("order").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 时间解析与帧索引
# ---------------------------------------------------------------------------

def frame_starts(start: str = STUDY_START, end_exclusive: str = STUDY_END_EXCLUSIVE) -> pd.DatetimeIndex:
    s = pd.Timestamp(start).normalize()
    e = pd.Timestamp(end_exclusive).normalize()
    idx = pd.date_range(s, e - pd.Timedelta(hours=FRAME_HOURS), freq=f"{FRAME_HOURS}h")
    return idx


def frame_index(start: str = STUDY_START, end_exclusive: str = STUDY_END_EXCLUSIVE) -> pd.DataFrame:
    starts = frame_starts(start, end_exclusive)
    return pd.DataFrame({
        "frame_id": np.arange(len(starts), dtype=np.int64),
        "frame_start": starts,
        "frame_end": starts + pd.Timedelta(hours=FRAME_HOURS),
        "half_day": (starts.hour // 12).astype(int),
        "weekday": starts.weekday.astype(int),
    })


def half_day_start(values: Any) -> pd.Series:
    ts = pd.to_datetime(pd.Series(values, copy=False), errors="coerce")
    return ts.dt.normalize() + pd.to_timedelta((ts.dt.hour // 12) * 12, unit="h")


def build_sequence_index() -> pd.DataFrame:
    starts = frame_starts()
    if len(starts) != N_FRAMES:
        raise ValueError(f"期望 {N_FRAMES} 帧，实际 {len(starts)}")
    total_candidates = N_FRAMES - LOOKBACK_FRAMES - TARGET_FRAMES + 1  # 3623
    if total_candidates != 3623 or TRAIN_CUT != 2536 or VAL_CUT != 3079:
        raise ValueError("切分锚点与合同不一致")
    rows = []
    seq_id = 0
    for split, (lo, hi) in SPLIT_RANGES.items():
        for s in range(lo, hi):
            target_start_idx = s + LOOKBACK_FRAMES
            target_end_idx = s + LOOKBACK_FRAMES + TARGET_FRAMES
            end_ts = starts[target_end_idx] if target_end_idx < len(starts) else starts[-1] + pd.Timedelta(hours=FRAME_HOURS)
            rows.append({
                "sequence_id": seq_id,
                "split": split,
                "raw_history_start": starts[s - FEATURE_HISTORY],
                "input_start": starts[s],
                "input_end_exclusive": starts[target_start_idx],
                "target_interval_start": starts[target_start_idx],
                "target_interval_end": end_ts,
                "lookback_frames": LOOKBACK_FRAMES,
                "target_frames": TARGET_FRAMES,
                "candidate_start_index": s,
            })
            seq_id += 1
    df = pd.DataFrame(rows)
    # 隔离断言：训练目标末端 <= 验证最早原始历史；验证 <= 测试
    for left, right in (("train", "validation"), ("validation", "test")):
        l_end = df.loc[df["split"].eq(left), "target_interval_end"].max()
        r_start = df.loc[df["split"].eq(right), "raw_history_start"].min()
        if not (l_end <= r_start):
            raise AssertionError(f"{left} 目标末端 {l_end} 晚于 {right} 最早历史 {r_start}")
    if df.groupby("split").size().to_dict() != SPLIT_COUNTS:
        raise AssertionError(f"切分数量异常: {df.groupby('split').size().to_dict()}")
    return df


def dedup_keys_batch(keys: pd.Series, signatures: np.ndarray, seen: dict[str, int]) -> tuple[np.ndarray, dict[str, int]]:
    """去重：键空值保留；批内/跨批重复丢后出现者；签名不同记冲突并保留首条。"""
    key_s = keys.astype("string").fillna("").str.strip()
    arr = key_s.to_numpy(dtype=object)
    sig = np.asarray(signatures, dtype=np.int64)
    nonempty = np.array([bool(x) for x in arr], dtype=bool)
    tmp = pd.Series(np.where(nonempty, arr, None), dtype="object")
    dup_in = nonempty & tmp.duplicated(keep="first").to_numpy(dtype=bool)
    first_occ = nonempty & ~dup_in
    first_df = pd.DataFrame({"key": arr[first_occ], "sig": sig[first_occ]})
    first_sig = first_df.set_index("key")["sig"]
    conflict = 0
    if dup_in.any():
        expected = pd.Series(arr[dup_in]).map(first_sig).to_numpy()
        conflict += int((expected != sig[dup_in]).sum())
    mapped = pd.Series(arr).map(seen)
    seen_hit = first_occ & mapped.notna().to_numpy()
    if seen_hit.any():
        expected = mapped.to_numpy()[seen_hit].astype(np.int64)
        conflict += int((expected != sig[seen_hit]).sum())
    update_mask = first_occ & ~seen_hit
    for kk, ss in zip(arr[update_mask], sig[update_mask]):
        seen[kk] = int(ss)
    keep = ~(dup_in | seen_hit)
    return keep, {
        "missing_key": int((~nonempty).sum()),
        "duplicate_within_batch": int(dup_in.sum()),
        "duplicate_cross_batch": int(seen_hit.sum()),
        "duplicate_conflict": conflict,
    }


def parse_event_time(date_values: pd.Series, time_values: pd.Series | None = None) -> tuple[pd.Series, dict[str, int]]:
    """解析原始日期/时间。缺失时间不补午夜；24:00 记为次日 00:00 并单独计数。"""
    idx = date_values.index
    text = date_values.astype("string").fillna("").str.strip()
    m = text.str.extract(r"^(\d{1,2}/\d{1,2}/\d{4})")
    date_part = m[0]
    dt = pd.to_datetime(date_part, format="%m/%d/%Y", errors="coerce")
    audit = {
        "missing_date": int((text == "").sum()),
        "invalid_date": int((text != "").sum() - dt.notna().sum()),
    }
    out = pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]")
    valid_date = dt.notna()
    if time_values is None:
        # 仅日期：按午夜解析，调用方需知道这是日期级时间语义
        out.loc[valid_date] = dt.loc[valid_date]
        audit["missing_time"] = 0
        audit["invalid_time"] = 0
        audit["midnight_2400"] = 0
        return out, audit

    t_text = time_values.astype("string").fillna("").str.strip()
    hours = pd.Series(np.nan, index=idx, dtype="float64")
    minutes = pd.Series(np.nan, index=idx, dtype="float64")
    seconds = pd.Series(0.0, index=idx, dtype="float64")
    is_24 = pd.Series(False, index=idx)
    # 纯数字 HHMM / HMM / HHMMSS 形式
    numeric = t_text.str.fullmatch(r"\d{1,6}")
    # 保留原始字符串补零，避免 "0045" 先转整数变 "45" 而丢失前导零
    n4 = numeric & t_text.str.len().le(4) & t_text.str.len().ge(3)
    padded4 = t_text.str.zfill(4)
    hours.loc[n4] = pd.to_numeric(padded4.str[:2], errors="coerce").loc[n4]
    minutes.loc[n4] = pd.to_numeric(padded4.str[2:], errors="coerce").loc[n4]
    n6 = numeric & t_text.str.len().eq(6)
    hours.loc[n6] = pd.to_numeric(t_text.str[:2], errors="coerce").loc[n6]
    minutes.loc[n6] = pd.to_numeric(t_text.str[2:4], errors="coerce").loc[n6]
    seconds.loc[n6] = pd.to_numeric(t_text.str[4:], errors="coerce").loc[n6]
    # 冒号形式 H:MM / HH:MM / HH:MM:SS
    colon = t_text.str.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?")
    parts = t_text.where(colon).str.split(":", expand=True)
    if parts.shape[1] >= 2:
        hours.loc[colon] = pd.to_numeric(parts[0], errors="coerce").loc[colon]
        minutes.loc[colon] = pd.to_numeric(parts[1], errors="coerce").loc[colon]
    if parts.shape[1] >= 3:
        seconds.loc[colon] = pd.to_numeric(parts[2], errors="coerce").fillna(0.0).loc[colon]
    parsed = hours.notna()
    missing = t_text.eq("") | t_text.str.lower().isin(["nan", "<na>"])
    is_24 = parsed & hours.eq(24) & minutes.eq(0) & seconds.eq(0)
    bad_time = (~parsed & ~missing) | (parsed & ~is_24 & ~((hours >= 0) & (hours < 24) & (minutes >= 0) & (minutes < 60) & (seconds >= 0) & (seconds < 60)))
    valid_time = parsed & ~bad_time
    # hours=24 加 24 小时自然得到次日 00:00，不再额外加一天（避免重复进位）
    base = dt + pd.to_timedelta(hours.fillna(0) * 3600 + minutes.fillna(0) * 60 + seconds.fillna(0), unit="s")
    ok = valid_date & valid_time
    out.loc[ok] = base.loc[ok]
    audit.update({
        "missing_time": int(missing.sum()),
        "invalid_time": int(bad_time.sum()),
        "midnight_2400": int(is_24.sum()),
    })
    return out, audit


def canonical_rd(values: pd.Series) -> pd.Series:
    out = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True).str.replace(r"^0+", "", regex=True)
    return out.mask(out.str.upper().isin(["", "<NA>", "NA", "N/A", "NULL", "NAN", "NONE"]), pd.NA)


# ---------------------------------------------------------------------------
# 米制网格映射
# ---------------------------------------------------------------------------

def load_city_metric() -> tuple[Any, dict[str, Any]]:
    """读取多集合 city_multipolygons.geojson，取 Los Angeles 并投影到 EPSG:32611。"""
    from shapely.geometry import shape
    from shapely.ops import unary_union
    import geopandas as gpd
    import shapely as _shp
    payload = json.loads((DATA / "grid" / "city_multipolygons.geojson").read_text(encoding="utf-8"))
    cols = payload if isinstance(payload, list) else [payload]
    geoms = []
    for col in cols:
        for feat in col.get("features", []):
            if str(feat.get("properties", {}).get("city", "")).lower() == "los angeles":
                geoms.append(shape(feat["geometry"]))
    if not geoms:
        raise ValueError("city_multipolygons.geojson 缺少 Los Angeles")
    raw = unary_union(geoms)
    gs = gpd.GeoSeries([raw], crs="EPSG:4326").to_crs(epsg=EPSG_METRIC)
    geom = gs.iloc[0]
    if not geom.is_valid:
        geom = _shp.make_valid(geom)
    return geom, {"la_features_used": len(geoms), "area_km2": float(geom.area / 1e6)}


def build_point_mapper(grid_meta: dict[str, Any], lookup: np.ndarray, city_geom: Any):
    """返回最近邻/精确投影落格函数与检查工具。"""
    transformer = Transformer.from_crs(4326, EPSG_METRIC, always_xy=True)
    size = float(grid_meta["cell_size_m"])
    x0 = float(grid_meta["x0"])
    y1 = float(grid_meta["y1"])
    height, width = int(grid_meta["height"]), int(grid_meta["width"])
    grid_ids = np.asarray(lookup)

    def assign(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        lon = np.asarray(lon, dtype=np.float64)
        lat = np.asarray(lat, dtype=np.float64)
        missing = ~np.isfinite(lon) | ~np.isfinite(lat)
        zero = (~missing) & (lon == 0.0) & (lat == 0.0)
        x = np.full(len(lon), np.nan)
        y = np.full(len(lat), np.nan)
        ok = ~missing
        if ok.any():
            xx, yy = transformer.transform(lon[ok], lat[ok])
            x[ok], y[ok] = xx, yy
        col = np.floor((x - x0) / size)
        row = np.floor((y1 - y) / size)
        inside_bounds = ok & (col >= 0) & (col < width) & (row >= 0) & (row < height)
        in_city = np.zeros(len(lon), dtype=bool)
        if inside_bounds.any():
            # city_geom 为 EPSG:32611 米制几何，必须用投影坐标做市界判定
            in_city[inside_bounds] = intersects_xy(city_geom, x[inside_bounds], y[inside_bounds])
        gid = np.full(len(lon), -1, dtype=np.int64)
        cand = inside_bounds & in_city
        if cand.any():
            rr = row[cand].astype(np.int64)
            cc = col[cand].astype(np.int64)
            hit = grid_ids[rr, cc]
            gid[cand] = hit
        flags = {
            "missing_coord": missing,
            "zero_coord": zero,
            "outside_bounds": ok & ~inside_bounds & ~zero,
            "outside_city": inside_bounds & ~in_city,
            "outside_effective_grid": cand & (gid < 0),
        }
        return gid, flags

    def cell_center(gid: int) -> tuple[float, float]:
        r, c = np.where(grid_ids == gid)
        return x0 + (c[0] + 0.5) * size, y1 - (r[0] + 0.5) * size

    return assign, cell_center, transformer


# ---------------------------------------------------------------------------
# 时间分解与邻环
# ---------------------------------------------------------------------------

def _window_mean(cs: np.ndarray, lo: int, hi: int, count: int) -> np.ndarray:
    """cs: (T+1, N) 累加和；返回 mean(x[u-hi .. u-lo]) 对 u>=hi 有效，其余 NaN。"""
    t = cs.shape[0] - 1
    out = np.full((t, cs.shape[1]), np.nan, dtype=np.float64)
    if hi >= t:
        return out
    # u from hi..T-1: cs[u-lo+1] - cs[u-hi]
    out[hi:] = (cs[hi - lo + 1: t - lo + 1] - cs[0: t - hi]) / float(count)
    return out


def decompose_series(x: np.ndarray) -> dict[str, np.ndarray]:
    """对 (T, N) 序列计算 x12,s24,m3,b28,d7,half,week,err；前 56 帧为 NaN。"""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("decompose_series 需要 (T, N)")
    t, n = arr.shape
    cs = np.zeros((t + 1, n), dtype=np.float64)
    np.cumsum(arr, axis=0, out=cs[1:])
    x12 = arr.copy()
    s24 = _window_mean(cs, 0, 1, 1)  # 两帧合计，不取均值
    m3 = _window_mean(cs, 0, 5, 6)
    b28 = _window_mean(cs, 1, 56, 56)
    d14 = _window_mean(cs, 1, 14, 14)
    d7 = d14 - b28
    # H = mean_{k=1..28} x[u-2k]; W = mean_{k=1..4} x[u-14k]
    h_sum = np.zeros((t, n), dtype=np.float64)
    for k in range(1, 29):
        lag = 2 * k
        if lag <= t:
            h_sum[lag:] += arr[: t - lag]
    h = np.full((t, n), np.nan)
    if t > 56:
        h[56:] = h_sum[56:] / 28.0
    w_sum = np.zeros((t, n), dtype=np.float64)
    for k in range(1, 5):
        lag = 14 * k
        if lag <= t:
            w_sum[lag:] += arr[: t - lag]
    w = np.full((t, n), np.nan)
    if t > 56:
        w[56:] = w_sum[56:] / 4.0
    level = b28 + d7 / 2.0
    half = (h - level) / 2.0
    week = (w - level - half) / 3.0
    expected = level + half + week
    err = x12 - expected
    return {"x12": x12, "s24": s24, "m3": m3, "b28": b28, "d7": d7, "half": half, "week": week, "err": err}


def build_ring_adjacency(rows: np.ndarray, cols: np.ndarray, height: int, width: int) -> dict[int, Any]:
    """按行列号构建互斥近环 d=1 / 远环 d=2 稀疏邻接（仅有效格，禁止绕回）。"""
    from scipy import sparse
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    lookup = np.full((height, width), -1, dtype=np.int64)
    lookup[rows, cols] = np.arange(len(rows), dtype=np.int64)
    out = {}
    for radius in (1, 2):
        src, dst = [], []
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if max(abs(dr), abs(dc)) != radius:
                    continue
                nr, nc = rows + dr, cols + dc
                ok = (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
                nb = np.full(len(rows), -1, dtype=np.int64)
                nb[ok] = lookup[nr[ok], nc[ok]]
                hit = nb >= 0
                src.append(np.flatnonzero(hit))
                dst.append(nb[hit])
        src = np.concatenate(src) if src else np.array([], dtype=np.int64)
        dst = np.concatenate(dst) if dst else np.array([], dtype=np.int64)
        mat = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(len(rows), len(rows)))
        out[radius] = mat
    return out


def ring_stat(values: np.ndarray, valid: np.ndarray, adjacency: Any, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    """values/valid: (T, N)。返回有效邻格均值与环有效标记。"""
    v = np.asarray(values, dtype=np.float32)
    ok = np.asarray(valid, dtype=bool).astype(np.float32)
    t, n = v.shape
    if adjacency.shape[0] != n:
        raise ValueError("邻接矩阵维度与序列不符")
    # 逐块计算，避免大矩阵乘法峰值
    mean_out = np.zeros((t, n), dtype=np.float32)
    ok_out = np.zeros((t, n), dtype=bool)
    chunk = 512
    for s0 in range(0, t, chunk):
        s1 = min(s0 + chunk, t)
        vv = v[s0:s1]
        kk = ok[s0:s1]
        numer = (adjacency @ (vv * kk).T).T
        count = (adjacency @ kk.T).T
        good = count >= min_count
        mm = np.divide(numer, count, out=np.zeros_like(numer), where=count > 0)
        mean_out[s0:s1] = mm.astype(np.float32)
        ok_out[s0:s1] = good
    return mean_out, ok_out


# ---------------------------------------------------------------------------
# 缩放变换（仅用训练有效值拟合）
# ---------------------------------------------------------------------------

def fit_transform(values: np.ndarray, valid_mask: np.ndarray | None, transform: str, *, nonneg_required: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """按 06 合同实现 4 种变换。values 可为任意形状；valid_mask 同形状 bool 或 None。"""
    arr = np.asarray(values, dtype=np.float64)
    if valid_mask is None:
        mask = np.isfinite(arr)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(arr)
    stats: dict[str, Any] = {"transform": transform, "n_valid_train": int(mask.sum())}
    if transform == "none":
        out = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        stats["constant"] = False
        return out, stats
    vals = arr[mask]
    if transform == "minmax_train":
        if vals.size == 0:
            raise ValueError("无有效训练值可拟合 minmax_train")
        lo, hi = float(vals.min()), float(vals.max())
        stats.update({"minimum": lo, "maximum": hi})
        if hi <= lo:
            stats["constant"] = True
            stats["constant_policy"] = "identity_passthrough"
            out = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            return out, stats
        stats["constant"] = False
        out = (np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0) - lo) / (hi - lo)
        return out.astype(np.float32), stats
    if transform == "log1p_minmax_train":
        if vals.size == 0:
            raise ValueError("无有效训练值可拟合 log1p_minmax_train")
        if nonneg_required and (vals < 0).any():
            raise ValueError("log1p_minmax_train 训练有效值出现负数")
        if (vals < 0).any():
            raise ValueError("log1p_minmax_train 训练有效值出现负数")
        logs = np.log1p(vals)
        lo, hi = float(logs.min()), float(logs.max())
        stats.update({"minimum": lo, "maximum": hi, "nonnegative_train": True})
        if hi <= lo:
            stats["constant"] = True
            stats["constant_policy"] = "zero_centered_constant"
            out = np.zeros_like(arr, dtype=np.float32)
            return out, stats
        stats["constant"] = False
        clipped = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        out = (np.log1p(clipped) - lo) / (hi - lo)
        return out.astype(np.float32), stats
    if transform == "asinh_signed":
        if vals.size == 0:
            raise ValueError("无有效训练值可拟合 asinh_signed")
        a = np.arcsinh(vals)
        abs_a = np.abs(a)
        q = float(np.quantile(abs_a, 0.995))
        fallback = None
        if q <= 1e-12:
            nz = abs_a[abs_a > 1e-12]
            if nz.size > 0:
                q = float(np.median(nz))
                fallback = "median_abs_nonzero"
            else:
                q = 1.0
                fallback = "unit_scale"
        q = max(q, 1e-6)
        stats.update({"scale": q, "quantile": 0.995, "fallback": fallback, "constant": bool(np.all(vals == vals[0]))})
        out = np.arcsinh(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)) / q
        out = np.clip(out, -6.0, 6.0)
        return out.astype(np.float32), stats
    raise ValueError(f"未知变换 {transform}")


# ---------------------------------------------------------------------------
# ACS 清洗与年度 S 聚合辅助
# ---------------------------------------------------------------------------

ACS_INVALID_CODES = (-666666666, -666666666.0, -999, -999.0)


def clean_acs_numeric(series: pd.Series) -> pd.Series:
    v = pd.to_numeric(series, errors="coerce")
    return v.mask((v < 0) | v.isin(ACS_INVALID_CODES), np.nan)


def build_acs_semantic(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """原始 ACS 行 -> 26 项指标 + 计数列，缺失码先剔除。返回 (semantic, audit)。"""
    audit = {}
    val = raw.copy()
    for col in ACS_API_VARIABLES:
        if col == "NAME":
            continue
        if col not in val.columns:
            raise ValueError(f"ACS 缺少字段 {col}")
        val[col] = clean_acs_numeric(val[col])
    audit["invalid_before_clean"] = int(sum(int(pd.to_numeric(raw[c], errors="coerce").lt(0).sum()) for c in raw.columns if c != "NAME" and c in ACS_API_VARIABLES))
    sem = {}
    # 比例字段：同一行内分子分母均有效时计算；分母<=0 缺失
    for name, (num, den, scale) in ACS_RATIO_SPECS.items():
        n, d = val[num], val[den]
        ok = n.notna() & d.notna() & (d > 0)
        out = pd.Series(np.nan, index=val.index, dtype="float64")
        out.loc[ok] = n.loc[ok] / d.loc[ok] * scale
        sem[name] = out
    for name, col in ACS_MEDIAN_SPECS.items():
        sem[name] = val[col]
    for name, col in ACS_COUNT_SPECS.items():
        sem[name] = val[col]
    sdf = pd.DataFrame(sem)
    for col in ACS_API_VARIABLES:
        if col != "NAME" and col in val.columns:
            sdf[col] = val[col]
    sdf["GEOID"] = (
        raw["state"].astype(str).str.strip().str.zfill(2)
        + raw["county"].astype(str).str.strip().str.zfill(3)
        + raw["tract"].astype(str).str.strip().str.zfill(6)
        + raw["block group"].astype(str).str.strip().str.zfill(1)
    )
    return sdf, audit
