"""阶段 02(a)：重建 500 m 米制网格、RD 交片权重、互斥邻环与静态环境 (study_v1)。

输出到 data/processed/study_v1/ 与 outputs/study_v1/audit/geometry.json。
保持原始输入只读；所有几何在 EPSG:32611 计算，GeoJSON 另行保存为 EPSG:4326 供展示/移动性工具使用。
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, Point, box, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import study_core as sc  # noqa: E402
from common_utils import write_atomic_json, write_atomic_parquet  # noqa: E402

# ----------------------------- manual configuration -----------------------------
FORCE_REBUILD = False
BUILD_GRID = True
BUILD_ENVIRONMENT = True
BUILDING_HEIGHT_UNIT_TO_M = 0.3048   # LARIAC 2020 HEIGHT 为美国测量英尺
MAJOR_ROAD_FCLASSES = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
POI_BUFFER_SMALL_M = 200
POI_BUFFER_LARGE_M = 500
ROAD_BUFFER_M = 500
BUILDING_CHUNK = 50_000
ROAD_CHUNK = 30_000
# --------------------------------------------------------------------------------

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


STUDY = sc.PROCESSED_STUDY
STUDY.mkdir(parents=True, exist_ok=True)
sc.AUDIT.mkdir(parents=True, exist_ok=True)
EXTRACT = STUDY / "extracted"
EXTRACT.mkdir(parents=True, exist_ok=True)

CITY_PATH = ROOT / "data" / "grid" / "city_multipolygons.geojson"
RD_PATH = ROOT / "data" / "police_geography" / "reporting_districts.geojson"
BLD_ZIP = ROOT / "data" / "environment" / "buildings_2020.gdb.zip"
OSM_ZIP = ROOT / "data" / "environment" / "socal_200101_free.shp.zip"
BIZ_PATH = ROOT / "data" / "environment" / "businesses_6rrh-rzua.csv"
STATION_PATH = ROOT / "data" / "environment" / "lapd_stations.geojson"
POI_TAX_PATH = ROOT / "data" / "taxonomies" / "poi_taxonomy_v1.csv"

GRID_META = STUDY / "grid_meta.json"
GRID_REF = STUDY / "grid_reference.parquet"
GRID_GEOJSON = STUDY / "analysis_grid.geojson"
RD_WEIGHTS = STUDY / "rd_weights.parquet"
RINGS = STUDY / "rings.parquet"
STATIC_GRID = STUDY / "static_grid.parquet"
GRID_QUALITY = STUDY / "grid_quality.parquet"
GRID_BUILD_AUDIT = STUDY / "grid_build_state.json"
GEOM_AUDIT = sc.AUDIT / "geometry.json"
ENV_PROVENANCE = STUDY / "environment_provenance.json"


def extract_zip(zip_path: Path, folder: Path) -> Path:
    dest = EXTRACT / folder
    if not dest.exists() or not any(dest.rglob("*")):
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest)
    return dest


def load_city() -> tuple[object, dict]:
    payload = json.loads(CITY_PATH.read_text(encoding="utf-8"))
    collections = payload if isinstance(payload, list) else [payload]
    geoms = []
    names = []
    for col in collections:
        for feat in col.get("features", []):
            city_name = str(feat.get("properties", {}).get("city", ""))
            names.append(city_name.lower())
            if city_name.lower() == "los angeles":
                geoms.append(shape(feat["geometry"]))
    if not geoms:
        raise ValueError("city_multipolygons.geojson 中未找到 Los Angeles")
    raw = unary_union(geoms)
    before_area = float(raw.area)
    fixed = False
    if not raw.is_valid:
        raw = shapely.make_valid(raw)
        fixed = True
    gs = gpd.GeoSeries([raw], crs="EPSG:4326").to_crs(epsg=sc.EPSG_METRIC)
    geom = shapely.make_valid(gs.iloc[0]) if not gs.iloc[0].is_valid else gs.iloc[0]
    audit = {
        "collections": len(collections),
        "city_values_lower": sorted(set(names)),
        "la_features_used": len(geoms),
        "invalid_repaired": bool(fixed),
        "area_deg2_before": before_area,
        "area_km2_metric": float(geom.area / 1e6),
        "bounds_metric": [float(v) for v in geom.bounds],
    }
    return geom, audit


# =============================================================================
# 1. 网格与 RD 交片权重
# =============================================================================
if BUILD_GRID and (FORCE_REBUILD or not (GRID_META.exists() and GRID_REF.exists() and RD_WEIGHTS.exists() and RINGS.exists())):
    log("== loading city boundary and building metric grid ==")
    city_geom, city_audit = load_city()
    shapely.prepare(city_geom)
    min_x, min_y, max_x, max_y = city_geom.bounds
    size = float(sc.CELL_SIZE_M)
    x0 = math.floor(min_x / size) * size
    x1 = math.ceil(max_x / size) * size
    y1 = math.ceil(max_y / size) * size
    y0 = math.floor(min_y / size) * size
    width = int(round((x1 - x0) / size))
    height = int(round((y1 - y0) / size))
    log(f"grid origin x0={x0} y1={y1} size={size} -> {height} rows x {width} cols")

    rows_all, cols_all = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    rows_flat = rows_all.ravel()
    cols_flat = cols_all.ravel()
    left = x0 + cols_flat * size
    top = y1 - rows_flat * size
    boxes = shapely.box(left, top - size, left + size, top)
    overlap_geoms = shapely.intersection(boxes, city_geom)
    overlap_area = shapely.area(overlap_geoms)
    keep = overlap_area > 0
    gid_all = rows_flat * width + cols_flat
    full_geom_arr = boxes[keep]
    city_part_arr = overlap_geoms[keep]
    rows_kept = rows_flat[keep].astype(np.int64)
    cols_kept = cols_flat[keep].astype(np.int64)
    gids_kept = gid_all[keep].astype(np.int64)
    overlap_km2 = overlap_area[keep] / 1e6
    cell_area_km2 = size * size / 1e6
    analysis_weight = np.clip(overlap_area[keep] / (size * size), 0.0, 1.0)
    n_cells = len(gids_kept)
    log(f"effective cells: {n_cells} / {height * width} (city area {city_audit['area_km2_metric']:.2f} km2)")

    grid_ref = pd.DataFrame({
        "grid_id": gids_kept, "row": rows_kept, "col": cols_kept,
        "grid_height": height, "grid_width": width, "grid_cell_size_m": size,
        "cell_area_km2": cell_area_km2, "city_overlap_area_km2": overlap_km2,
        "city_overlap_ratio": analysis_weight, "analysis_keep": True,
        "analysis_weight": analysis_weight,
    })
    write_atomic_parquet(grid_ref, GRID_REF)
    geo = gpd.GeoDataFrame(grid_ref[["grid_id", "row", "col", "grid_cell_size_m", "cell_area_km2", "city_overlap_area_km2", "city_overlap_ratio", "analysis_keep", "analysis_weight"]].copy(),
                           geometry=gpd.GeoSeries(full_geom_arr, crs=f"EPSG:{sc.EPSG_METRIC}"),
                           crs=f"EPSG:{sc.EPSG_METRIC}").to_crs("EPSG:4326")
    geo.to_file(GRID_GEOJSON, driver="GeoJSON", index=False)

    lookup = np.full((height, width), -1, dtype=np.int64)
    lookup[rows_kept, cols_kept] = gids_kept
    grid_meta = {
        "crs": f"EPSG:{sc.EPSG_METRIC}", "cell_size_m": size, "x0": float(x0), "y1": float(y1),
        "width": width, "height": height, "n_full_cells": int(height * width), "n_effective_cells": int(n_cells),
        "row_col_rule": "col=floor((X-x0)/500), row=floor((y1-Y)/500); 左闭右开、上闭下开",
        "grid_id_rule": "grid_id = row * width + col",
        "total_grid_area_m2": float(height * width * size * size),
        "city_area_m2": float(city_geom.area),
        "effective_overlap_area_m2": float(overlap_area[keep].sum()),
        "study_start": sc.STUDY_START, "study_end_exclusive": sc.STUDY_END_EXCLUSIVE,
        "n_frames": sc.N_FRAMES, "frame_hours": sc.FRAME_HOURS,
        "city_audit": city_audit,
    }
    assign_fn, cell_center, transformer = sc.build_point_mapper(grid_meta, lookup, city_geom)
    # 完整格中心回填单测：行列公式不附加市内判断；市内中心再经生产映射验证
    cx = x0 + (cols_kept + 0.5) * size
    cy = y1 - (rows_kept + 0.5) * size
    rr = np.floor((y1 - cy) / size).astype(int)
    cc = np.floor((cx - x0) / size).astype(int)
    formula_gid = rr * width + cc
    formula_fail = int((formula_gid != gids_kept).sum())
    inv = Transformer.from_crs(sc.EPSG_METRIC, 4326, always_xy=True)
    lon_c, lat_c = inv.transform(cx, cy)
    back_gid, back_flags = assign_fn(lon_c, lat_c)
    centers_in_city = shapely.intersects_xy(city_geom, cx, cy)
    city_fail = int((back_gid[centers_in_city] != gids_kept[centers_in_city]).sum())
    log(f"center row/col formula backfill failed={formula_fail}/{n_cells}; centers_in_city={int(centers_in_city.sum())} city_backfill_failed={city_fail}")
    if formula_fail > 0:
        raise AssertionError("行列公式回填失败")
    center_check = {
        "centers_checked": int(n_cells), "row_col_formula_failed": formula_fail,
        "centers_within_city_boundary": int(centers_in_city.sum()),
        "city_filtered_backfill_failed_among_in_city": city_fail,
        "centers_outside_city_boundary_count": int((~centers_in_city).sum()),
        "row_col_formula_backfill_rate": float(1.0 - formula_fail / max(n_cells, 1)),
        "note": "行列回填单测不附加市界判断；边界格中心可能位于市界外，市内中心经生产映射全部返回自身",
    }

    log("== building RD pieces and allocation weights ==")
    rd = gpd.read_file(RD_PATH).to_crs(epsg=sc.EPSG_METRIC)
    rd_audit = {"input_rows": int(len(rd)), "invalid_before": int((~rd.geometry.is_valid).sum())}
    area_before = float(rd.geometry.area.sum())
    rd["geometry"] = shapely.make_valid(rd.geometry.to_numpy())
    rd["reporting_district"] = sc.canonical_rd(rd["REPDIST"])
    missing_rd = int(rd["reporting_district"].isna().sum())
    rd = rd.loc[rd["reporting_district"].notna()].copy()
    rd = rd.dissolve(by="reporting_district", as_index=False)
    area_after = float(rd.geometry.area.sum())
    rd["rd_full_area_m2"] = rd.geometry.area.to_numpy()
    rd_geoms = rd.geometry.to_numpy()
    rd_names = rd["reporting_district"].astype(str).to_numpy()
    rd_area_map = dict(zip(rd_names, rd["rd_full_area_m2"].to_numpy()))
    rd_audit.update({
        "missing_district_ids": missing_rd, "unique_RD": int(len(rd)),
        "area_km2_before": area_before / 1e6, "area_km2_after": area_after / 1e6,
        "area_change_m2": area_after - area_before,
    })
    # 交片：格∩RD∩市界 = cell_city_part ∩ RD
    rd_tree = shapely.STRtree(rd_geoms)
    pair = rd_tree.query(city_part_arr, predicate="intersects")  # (cell_idx, rd_idx)
    ci, ri = pair[0], pair[1]
    piece_geoms_all = shapely.intersection(city_part_arr[ci], rd_geoms[ri])
    piece_a_all = shapely.area(piece_geoms_all)
    positive = piece_a_all > 1e-9
    tiny = int(((piece_a_all > 0) & (piece_a_all < 1.0)).sum())
    ci, ri, piece_geoms, piece_a = ci[positive], ri[positive], piece_geoms_all[positive], piece_a_all[positive]
    n_pieces = len(piece_a)
    piece_grid_id = gids_kept[ci]
    piece_grid_row = rows_kept[ci]
    piece_grid_col = cols_kept[ci]
    piece_rd = rd_names[ri]
    piece_rd_area = np.array([rd_area_map[r] for r in piece_rd], dtype=np.float64)
    log(f"pieces: {n_pieces} (tiny<1m2={tiny}); RD mapped={len(set(piece_rd))}/{len(rd_names)}")
    rd_piece_counts = pd.Series(piece_rd).value_counts()
    unmapped_rd = sorted(set(rd_names) - set(rd_piece_counts.index))

    # 邻环表
    ring_rows = []
    for radius in (1, 2):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if max(abs(dr), abs(dc)) != radius:
                    continue
                nr, nc = rows_kept + dr, cols_kept + dc
                ok = (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
                nb = np.full(n_cells, -1, dtype=np.int64)
                nb[ok] = lookup[nr[ok], nc[ok]]
                hit = nb >= 0
                ring_rows.append(pd.DataFrame({
                    "grid_id": gids_kept[hit], "neighbor_grid_id": nb[hit], "ring": radius,
                    "nominal_neighbors": 8 if radius == 1 else 16,
                }))
    rings_df = pd.concat(ring_rows, ignore_index=True).sort_values(["grid_id", "ring", "neighbor_grid_id"]).reset_index(drop=True)
    write_atomic_parquet(rings_df, RINGS)

    # 保存中间网格元数据供下一步/环境缺数使用
    grid_meta["center_check"] = center_check
    write_atomic_json(GRID_META, grid_meta)
    write_atomic_json(GRID_BUILD_AUDIT, {"city_audit": city_audit, "rd_audit": rd_audit, "unmapped_rd": unmapped_rd, "tiny_pieces": tiny})
    # 临时保存交片几何供环境步骤使用（npz/parquet wkb），避免重复计算
    piece_df = pd.DataFrame({
        "piece_id": np.arange(n_pieces, dtype=np.int64),
        "grid_id": piece_grid_id, "reporting_district": piece_rd,
        "a": piece_a, "rd_full_area_m2": piece_rd_area,
        "grid_cell_idx": ci,
    })
    piece_df["piece_wkb"] = shapely.to_wkb(piece_geoms)
    write_atomic_parquet(piece_df, STUDY / "_pieces_tmp.parquet")
    grid_state = {"city_geom": city_geom, "city_audit": city_audit, "piece_geoms": piece_geoms, "piece_df": piece_df,
                  "rd_audit": rd_audit, "rd_names": rd_names, "rd_geoms": rd_geoms, "unmapped_rd": unmapped_rd,
                  "tiny_pieces": tiny, "center_check": center_check, "grid_meta": grid_meta,
                  "rows_kept": rows_kept, "cols_kept": cols_kept, "gids_kept": gids_kept,
                  "city_part_arr": city_part_arr, "full_geom_arr": full_geom_arr,
                  "overlap_km2": overlap_km2, "analysis_weight": analysis_weight}
else:
    log("skip grid/RD build (existing study_v1 files).")
    grid_meta = json.loads(GRID_META.read_text(encoding="utf-8"))
    grid_ref = pd.read_parquet(GRID_REF)
    piece_df = pd.read_parquet(STUDY / "_pieces_tmp.parquet")
    piece_geoms = shapely.from_wkb(piece_df["piece_wkb"].to_numpy())
    build_state = json.loads(GRID_BUILD_AUDIT.read_text(encoding="utf-8")) if GRID_BUILD_AUDIT.exists() else {}
    grid_state = {
        "grid_meta": grid_meta, "grid_ref": grid_ref,
        "rows_kept": grid_ref["row"].to_numpy(dtype=np.int64),
        "cols_kept": grid_ref["col"].to_numpy(dtype=np.int64),
        "gids_kept": grid_ref["grid_id"].to_numpy(dtype=np.int64),
        "overlap_km2": grid_ref["city_overlap_area_km2"].to_numpy(dtype=np.float64),
        "analysis_weight": grid_ref["analysis_weight"].to_numpy(dtype=np.float64),
        "piece_geoms": piece_geoms, "piece_df": piece_df,
        "city_audit": build_state.get("city_audit", {}),
        "rd_audit": build_state.get("rd_audit", {}),
        "unmapped_rd": build_state.get("unmapped_rd", []),
        "tiny_pieces": build_state.get("tiny_pieces", 0),
        "center_check": json.loads(GRID_META.read_text(encoding="utf-8")).get("center_check"),
    }


# =============================================================================
# 2. 静态环境、交片 b/l、权重与静态网格
# =============================================================================
if BUILD_ENVIRONMENT and (FORCE_REBUILD or not (RD_WEIGHTS.exists() and STATIC_GRID.exists() and GRID_QUALITY.exists())):
    log("== loading grid pieces ==")
    grid_meta = grid_state["grid_meta"]
    grid_ref = grid_state.get("grid_ref", pd.read_parquet(GRID_REF))
    rows_kept = grid_state["rows_kept"]
    cols_kept = grid_state["cols_kept"]
    gids_kept = grid_state["gids_kept"]
    n_cells = len(gids_kept)
    height, width = int(grid_meta["height"]), int(grid_meta["width"])
    x0, y1, size = float(grid_meta["x0"]), float(grid_meta["y1"]), float(grid_meta["cell_size_m"])
    city_geom, city_audit = load_city()
    shapely.prepare(city_geom)
    grid_ref = pd.read_parquet(GRID_REF)
    analysis_weight = grid_ref["analysis_weight"].to_numpy(dtype=np.float64)
    overlap_km2 = grid_ref["city_overlap_area_km2"].to_numpy(dtype=np.float64)
    full_geom_arr = shapely.box(x0 + cols_kept * size, y1 - (rows_kept + 1) * size, x0 + (cols_kept + 1) * size, y1 - rows_kept * size)
    city_part_arr = shapely.intersection(full_geom_arr, city_geom)
    piece_geoms = grid_state["piece_geoms"]
    piece_df = grid_state["piece_df"].copy()
    n_pieces = len(piece_df)
    piece_tree = shapely.STRtree(piece_geoms)
    rings_df = pd.read_parquet(RINGS) if RINGS.exists() else pd.DataFrame(columns=["grid_id", "neighbor_grid_id", "ring"])

    # ---- 2a. 建筑：读取、修复、去重、单元换算 ----
    log("== reading LARIAC 2020 buildings in city bbox ==")
    bld_dir = extract_zip(BLD_ZIP, "buildings")
    gdb_path = next(bld_dir.rglob("*.gdb"))
    to_native = Transformer.from_crs(sc.EPSG_METRIC, 6424, always_xy=True)
    bx0, by0, bx1, by1 = city_geom.bounds
    pts_n = [to_native.transform(x, y) for x in np.linspace(bx0, bx1, 5) for y in np.linspace(by0, by1, 5)]
    bbox_native = (min(p[0] for p in pts_n) - 1000, min(p[1] for p in pts_n) - 1000,
                   max(p[0] for p in pts_n) + 1000, max(p[1] for p in pts_n) + 1000)
    bld = pyogrio.read_dataframe(gdb_path, layer="LARIAC6_BUILDINGS_2020", bbox=bbox_native,
                                 columns=["BLD_ID", "HEIGHT"], read_geometry=True)
    bld_audit = {"raw_rows_bbox": int(len(bld)), "crs_raw": str(bld.crs)}
    bld = bld.to_crs(epsg=sc.EPSG_METRIC)
    bld["HEIGHT"] = pd.to_numeric(bld["HEIGHT"], errors="coerce")
    bld_audit["missing_height"] = int(bld["HEIGHT"].isna().sum())
    bld_audit["nonpositive_height"] = int((bld["HEIGHT"].fillna(0) <= 0).sum())
    bld["height_m"] = bld["HEIGHT"].fillna(0.0).clip(lower=0.0) * BUILDING_HEIGHT_UNIT_TO_M
    not_empty = bld.geometry.notna() & ~bld.geometry.is_empty
    bld_audit["empty_geometry"] = int((~not_empty).sum())
    bld = bld.loc[not_empty].copy()
    valid_before = shapely.is_valid(bld.geometry.to_numpy())
    bld_audit["invalid_geometry"] = int((~valid_before).sum())
    if (~valid_before).any():
        area_pre = float(shapely.area(bld.geometry.to_numpy()[~valid_before]).sum())
        bld.loc[~valid_before, "geometry"] = shapely.make_valid(bld.geometry.to_numpy()[~valid_before])
        area_post = float(shapely.area(bld.geometry.to_numpy()[~valid_before]).sum())
        bld_audit["invalid_area_change_m2"] = area_post - area_pre
    dup_bld = int(bld["BLD_ID"].duplicated().sum())
    bld_audit["duplicate_BLD_ID"] = dup_bld
    if dup_bld:
        bld = bld.drop_duplicates("BLD_ID", keep="first")
    bld_geoms = bld.geometry.to_numpy()
    bld_h = bld["height_m"].to_numpy(dtype=np.float64)
    bld_area = shapely.area(bld_geoms)
    bld_perim = shapely.length(bld_geoms)
    bld_shape = np.divide(bld_perim ** 2, 4.0 * math.pi * bld_area, out=np.zeros_like(bld_area), where=bld_area > 0)
    bld_keep = bld_area > 1e-6
    bld_geoms, bld_h, bld_area, bld_shape = bld_geoms[bld_keep], bld_h[bld_keep], bld_area[bld_keep], bld_shape[bld_keep]
    bld_audit["used_buildings"] = int(len(bld_geoms))
    bld_audit["height_unit"] = "LARIAC feet -> metres (x0.3048)"
    log(f"buildings used={len(bld_geoms)} invalid={bld_audit['invalid_geometry']} dup_id={dup_bld}")

    # 每格累计（基于 cell∩city）
    cell_area_arr = city_part_arr
    cell_tree = shapely.STRtree(cell_area_arr)
    cell_sum_area = np.zeros(n_cells, dtype=np.float64)
    cell_count = np.zeros(n_cells, dtype=np.int64)
    cell_vol = np.zeros(n_cells, dtype=np.float64)
    cell_h2 = np.zeros(n_cells, dtype=np.float64)
    cell_shape = np.zeros(n_cells, dtype=np.float64)
    cell_hmin = np.full(n_cells, np.inf, dtype=np.float64)
    cell_hmax = np.full(n_cells, -np.inf, dtype=np.float64)
    piece_b_lists = [[] for _ in range(n_pieces)]
    t_bld = time.time()
    n_bld = len(bld_geoms)
    for start in range(0, n_bld, BUILDING_CHUNK):
        end = min(start + BUILDING_CHUNK, n_bld)
        g_chunk = bld_geoms[start:end]
        h_chunk = bld_h[start:end]
        shp_chunk = bld_shape[start:end]
        # 片段（RD 交片）
        ptr = piece_tree.query(g_chunk, predicate="intersects")
        if ptr.size:
            bi, pi = ptr[0], ptr[1]
            inter = shapely.intersection(g_chunk[bi], piece_geoms[pi])
            ar = shapely.area(inter)
            ok = ar > 1e-6
            if ok.any():
                for b_idx, p_idx, geom_i in zip(bi[ok], pi[ok], inter[ok]):
                    piece_b_lists[int(p_idx)].append(geom_i)
        # 单元
        ptr2 = cell_tree.query(g_chunk, predicate="intersects")
        if ptr2.size:
            bi, cidx = ptr2[0], ptr2[1]
            inter2 = shapely.intersection(g_chunk[bi], cell_area_arr[cidx])
            ar2 = shapely.area(inter2)
            ok2 = ar2 > 1e-6
            if ok2.any():
                c2 = cidx[ok2]; b2 = bi[ok2]; a2 = ar2[ok2]
                h2 = h_chunk[b2]; s2 = shp_chunk[b2]
                cell_sum_area += np.bincount(c2, weights=a2, minlength=n_cells)
                cell_count += np.bincount(c2, minlength=n_cells).astype(np.int64)
                cell_vol += np.bincount(c2, weights=a2 * h2, minlength=n_cells)
                cell_h2 += np.bincount(c2, weights=a2 * h2 * h2, minlength=n_cells)
                cell_shape += np.bincount(c2, weights=a2 * s2, minlength=n_cells)
                np.minimum.at(cell_hmin, c2, h2)
                np.maximum.at(cell_hmax, c2, h2)
        if (start // BUILDING_CHUNK) % 10 == 0:
            log(f"  buildings {end}/{n_bld} ({time.time() - t_bld:.0f}s)")

    log("  computing building footprint union area per piece ...")
    piece_b = np.zeros(n_pieces, dtype=np.float64)
    for p_idx, lst in enumerate(piece_b_lists):
        if lst:
            piece_b[p_idx] = float(shapely.area(shapely.union_all(lst)))
        if (p_idx + 1) % 4000 == 0:
            log(f"    piece union {p_idx + 1}/{n_pieces}")
    del piece_b_lists

    # 单元建筑特征 (B7)
    valid_b_area = cell_sum_area > 0
    b_mean = np.divide(cell_vol, cell_sum_area, out=np.zeros(n_cells), where=valid_b_area)
    b_disp = np.sqrt(np.maximum(np.divide(cell_h2, cell_sum_area, out=np.zeros(n_cells), where=valid_b_area) - b_mean ** 2, 0.0))
    b_shape_idx = np.divide(cell_shape, cell_sum_area, out=np.zeros(n_cells), where=valid_b_area)
    b_hmin = np.where(np.isfinite(cell_hmin), cell_hmin, 0.0)
    b_hmax = np.where(np.isfinite(cell_hmax), cell_hmax, 0.0)
    # 建筑覆盖率：格内(city部分)建筑轮廓并集面积 = 各交片并集面积之和
    piece_b_by_cell = np.bincount(piece_df["grid_cell_idx"].to_numpy(dtype=np.int64), weights=piece_b, minlength=n_cells)
    b_coverage = piece_b_by_cell / (overlap_km2 * 1e6)
    b_coverage = np.clip(b_coverage, 0.0, 1.0)
    b_count_density = cell_count / np.maximum(overlap_km2, 1e-12)
    b_volume_density = cell_vol / (overlap_km2 * 1e6)
    B = pd.DataFrame({
        "grid_id": gids_kept,
        "building_coverage_ratio": b_coverage,
        "building_count_density": b_count_density,
        "building_height_mean": b_mean,
        "building_height_range": np.maximum(b_hmax - b_hmin, 0.0),
        "building_volume_density": b_volume_density,
        "building_shape_area_index": b_shape_idx,
        "building_height_dispersion": b_disp,
    })
    bld_audit["shape_index_definition"] = "perimeter^2 / (4*pi*area), clipped-area weighted mean"
    bld_audit["coverage_denominator"] = "cell city-overlap area"
    log(f"buildings done in {time.time() - t_bld:.0f}s")

    # ---- 2b. 道路：读取、去重、片段长度、500m 缓冲特征 ----
    log("== reading OSM roads ==")
    osm_dir = extract_zip(OSM_ZIP, "osm")
    roads_path = next(osm_dir.rglob("gis_osm_roads_free_1.shp"))
    to_wgs = Transformer.from_crs(sc.EPSG_METRIC, 4326, always_xy=True)
    pts_w = [to_wgs.transform(x, y) for x in np.linspace(bx0, bx1, 5) for y in np.linspace(by0, by1, 5)]
    bbox_wgs = (min(p[0] for p in pts_w) - 0.005, min(p[1] for p in pts_w) - 0.005,
                max(p[0] for p in pts_w) + 0.005, max(p[1] for p in pts_w) + 0.005)
    roads = pyogrio.read_dataframe(roads_path, bbox=bbox_wgs, columns=["osm_id", "fclass", "name"], read_geometry=True)
    road_audit = {"raw_rows_bbox": int(len(roads)), "crs_raw": str(roads.crs)}
    roads = roads.to_crs(epsg=sc.EPSG_METRIC)
    roads = roads.loc[roads.geometry.notna() & ~roads.geometry.is_empty].copy()
    roads = roads.explode(index_parts=False)
    roads = roads.loc[roads.geometry.type.eq("LineString")].copy()
    road_audit["exploded_lines"] = int(len(roads))
    r_geoms = roads.geometry.to_numpy()
    valid_r = shapely.is_valid(r_geoms)
    road_audit["invalid_geometry"] = int((~valid_r).sum())
    if (~valid_r).any():
        roads.loc[~valid_r, "geometry"] = shapely.make_valid(roads.geometry.to_numpy()[~valid_r])
        roads = roads.explode(index_parts=False)
        roads = roads.loc[roads.geometry.type.eq("LineString")].copy()
        road_audit["after_repair_lines"] = int(len(roads))
    # 市域过滤
    roads = roads.loc[shapely.intersects(roads.geometry.to_numpy(), city_geom)].copy()
    road_audit["after_city_filter"] = int(len(roads))
    # 几何去重（正反向坐标序列一致视为同一条线）
    # 用坐标序列规范化 LineString 方向后去重
    def _line_key(geom: LineString) -> bytes:
        arr = np.round(np.asarray(geom.coords)[:, :2], 2)
        fwd = arr.tobytes()
        rev = np.ascontiguousarray(arr[::-1]).tobytes()
        return fwd if fwd <= rev else rev

    keys = [_line_key(g) for g in roads.geometry.to_numpy()]
    roads["_key"] = keys
    dup_road = int(roads["_key"].duplicated().sum())
    road_audit["duplicate_geometry_lines"] = dup_road
    roads = roads.drop_duplicates("_key", keep="first").drop(columns="_key").reset_index(drop=True)
    road_audit["deduped_lines"] = int(len(roads))
    r_geoms = roads.geometry.to_numpy()
    r_major = roads["fclass"].astype("string").str.lower().isin(MAJOR_ROAD_FCLASSES).to_numpy()
    log(f"roads used={len(r_geoms)} dup={dup_road}")

    # 片段道路长度 l（按交片裁剪，去重后并集长度）
    log("  clipping road lengths per piece ...")
    piece_l_lists = [[] for _ in range(n_pieces)]
    for start in range(0, len(r_geoms), ROAD_CHUNK):
        end = min(start + ROAD_CHUNK, len(r_geoms))
        g_chunk = r_geoms[start:end]
        ptr = piece_tree.query(g_chunk, predicate="intersects")
        if ptr.size:
            li, pi = ptr[0], ptr[1]
            inter = shapely.intersection(g_chunk[li], piece_geoms[pi])
            lengths = shapely.length(inter)
            ok = lengths > 1e-6
            for p_idx, geom_i in zip(pi[ok], inter[ok]):
                piece_l_lists[int(p_idx)].append(geom_i)
    piece_l = np.zeros(n_pieces, dtype=np.float64)
    for p_idx, lst in enumerate(piece_l_lists):
        if lst:
            piece_l[p_idx] = float(shapely.length(shapely.union_all(lst)))
    del piece_l_lists
    log("  road piece lengths done")

    # 500m 缓冲 N6
    log("  computing 500m buffer road/node features ...")
    buffers = shapely.buffer(full_geom_arr, ROAD_BUFFER_M)
    buffer_area_km2 = shapely.area(buffers) / 1e6
    buf_tree = shapely.STRtree(buffers)
    buf_total_len = np.zeros(n_cells, dtype=np.float64)
    buf_major_len = np.zeros(n_cells, dtype=np.float64)
    for start in range(0, len(r_geoms), ROAD_CHUNK):
        end = min(start + ROAD_CHUNK, len(r_geoms))
        g_chunk = r_geoms[start:end]
        mj = r_major[start:end]
        ptr = buf_tree.query(g_chunk, predicate="intersects")
        if ptr.size:
            li, ci = ptr[0], ptr[1]
            inter = shapely.intersection(g_chunk[li], buffers[ci])
            ln = shapely.length(inter)
            ok = ln > 1e-9
            if ok.any():
                buf_total_len += np.bincount(ci[ok], weights=ln[ok], minlength=n_cells)
                buf_major_len += np.bincount(ci[ok], weights=(ln[ok] * mj[li[ok]]), minlength=n_cells)
    # 节点与度数
    node_map: dict[tuple[int, int], int] = {}
    node_deg: list[int] = []
    node_xy: list[tuple[float, float]] = []
    for geom in r_geoms:
        arr = np.asarray(geom.coords)
        if len(arr) < 2:
            continue
        a = (int(round(arr[0, 0] * 10)), int(round(arr[0, 1] * 10)))
        b = (int(round(arr[-1, 0] * 10)), int(round(arr[-1, 1] * 10)))
        for key, xy in ((a, (arr[0, 0], arr[0, 1])), (b, (arr[-1, 0], arr[-1, 1]))):
            idx = node_map.get(key)
            if idx is None:
                idx = len(node_deg)
                node_map[key] = idx
                node_deg.append(0)
                node_xy.append(xy)
            node_deg[idx] += 1
    node_deg_arr = np.asarray(node_deg, dtype=np.int64)
    node_xy_arr = np.asarray(node_xy, dtype=np.float64) if node_xy else np.zeros((0, 2))
    node_geoms = shapely.points(node_xy_arr[:, 0], node_xy_arr[:, 1]) if len(node_xy_arr) else np.array([])
    buf_node_count = np.zeros(n_cells, dtype=np.float64)
    buf_inter_count = np.zeros(n_cells, dtype=np.float64)
    buf_deg_sum = np.zeros(n_cells, dtype=np.float64)
    if len(node_geoms):
        ptr = buf_tree.query(node_geoms, predicate="within")
        if ptr.size:
            ni, ci = ptr[0], ptr[1]
            d = node_deg_arr[ni].astype(np.float64)
            buf_node_count += np.bincount(ci, minlength=n_cells)
            buf_deg_sum += np.bincount(ci, weights=d, minlength=n_cells)
            buf_inter_count += np.bincount(ci, weights=(d >= 3).astype(np.float64), minlength=n_cells)
    road_density = buf_total_len / buffer_area_km2
    inter_density = buf_inter_count / buffer_area_km2
    major_share = np.divide(buf_major_len, buf_total_len, out=np.zeros(n_cells), where=buf_total_len > 0)
    connectivity = np.divide(buf_deg_sum, buf_node_count, out=np.zeros(n_cells), where=buf_node_count > 0)
    # 警察局
    stations = gpd.read_file(STATION_PATH).to_crs(epsg=sc.EPSG_METRIC)
    st_geoms = stations.geometry.to_numpy()
    st_in = shapely.STRtree(buffers).query(st_geoms, predicate="within")
    st_cnt = np.zeros(n_cells, dtype=np.float64)
    if st_in.size:
        st_cnt = np.bincount(st_in[1], minlength=n_cells).astype(np.float64)
    centroids = shapely.centroid(full_geom_arr)
    dist_mat = shapely.distance(centroids[:, None], st_geoms[None, :])
    nearest_st = dist_mat.min(axis=1)
    N = pd.DataFrame({
        "grid_id": gids_kept,
        "road_length_density_500m": road_density,
        "intersection_density_500m": inter_density,
        "major_road_share_500m": major_share,
        "network_connectivity_500m": connectivity,
        "distance_to_nearest_police_station": nearest_st,
        "police_station_count_500m": st_cnt,
    })
    road_audit.update({
        "major_fclasses": sorted(MAJOR_ROAD_FCLASSES),
        "raw_node_count": int(len(node_deg_arr)), "intersection_definition": "node degree >= 3 within 500m buffer of cell polygon",
        "network_connectivity_definition": "mean endpoint degree over all nodes within 500m buffer",
        "density_definition": "clipped deduped length within 500m buffer polygon per km2 buffer area",
        "stations": int(len(st_geoms)), "station_distance_definition": "cell centroid to nearest station point (m)",
    })
    log(f"roads done; nodes={len(node_deg_arr)}")

    # ---- 2c. POI ----
    log("== reading POIs (OSM + businesses) ==")
    pois_free = gpd.read_file(next(osm_dir.rglob("gis_osm_pois_free_1.shp")))
    pois_area = gpd.read_file(next(osm_dir.rglob("gis_osm_pois_a_free_1.shp")))
    poi_frames = []
    for frame in (pois_free, pois_area):
        frame = frame.loc[frame.geometry.notna() & ~frame.geometry.is_empty, ["fclass", "name", "geometry"]].copy()
        frame["kind"] = frame["fclass"].fillna("").astype(str)
        frame["text_extra"] = ""
        frame = frame.to_crs(epsg=sc.EPSG_METRIC)
        frame = frame.loc[shapely.intersects(frame.geometry.to_numpy(), city_geom)].copy()
        # 面状 POI 取代表点（点状 POI 保持不变），保证 200m/500m 缓冲计数口径一致
        frame["geometry"] = frame.geometry.representative_point().to_numpy()
        poi_frames.append(frame[["kind", "name", "text_extra", "geometry"]])
    poi_audit = {"osm_points_in_city": int(sum(len(f) for f in poi_frames))}

    biz = pd.read_csv(BIZ_PATH, usecols=["LOCATION ACCOUNT #", "BUSINESS NAME", "DBA NAME", "PRIMARY NAICS DESCRIPTION", "LOCATION"], dtype="string", low_memory=False)
    biz_audit = {"raw_rows": int(len(biz))}
    biz_dup = int(biz["LOCATION ACCOUNT #"].duplicated().sum())
    biz_audit["duplicate_accounts"] = biz_dup
    biz = biz.drop_duplicates("LOCATION ACCOUNT #", keep="first")
    loc = biz["LOCATION"].fillna("").str.strip()
    parsed = loc.str.extract(r"^\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\)$")
    lat = pd.to_numeric(parsed[0], errors="coerce")
    lon = pd.to_numeric(parsed[1], errors="coerce")
    biz_audit["missing_location"] = int((loc == "").sum())
    biz_audit["unparseable_location"] = int((loc != "").sum() - (lat.notna() & lon.notna()).sum())
    in_range = lat.notna() & lon.notna() & lat.between(-90, 90) & lon.between(-180, 180)
    biz_audit["invalid_coord_range"] = int((lat.notna() & lon.notna() & ~in_range).sum())
    # 明显把 lat 写入 lon 位（两者均在 30~35 且第二个非负）的脏坐标
    biz_audit["suspicious_lat_in_lon_position"] = int((lat.notna() & lon.notna() & in_range & lon.between(30, 35) & lat.between(30, 35)).sum())
    biz_ok = biz.loc[in_range].copy()
    geo_biz = gpd.GeoDataFrame(
        {"kind": biz_ok["PRIMARY NAICS DESCRIPTION"].fillna("").astype(str),
         "name": biz_ok["BUSINESS NAME"].fillna("").astype(str),
         "text_extra": (biz_ok["DBA NAME"].fillna("").astype(str) + " " + biz_ok["PRIMARY NAICS DESCRIPTION"].fillna("").astype(str))},
        geometry=[Point(xy) for xy in zip(lon.loc[in_range], lat.loc[in_range])], crs="EPSG:4326").to_crs(epsg=sc.EPSG_METRIC)
    geo_biz = geo_biz.loc[shapely.intersects(geo_biz.geometry.to_numpy(), city_geom)].copy()
    biz_audit["after_valid_and_city"] = int(len(geo_biz))
    poi_frames.append(geo_biz[["kind", "name", "text_extra", "geometry"]])
    pois = pd.concat(poi_frames, ignore_index=True)
    # 合并后按名称+坐标去重（记录重复）
    nm = pois["name"].fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    xy = np.round(shapely.get_coordinates(pois.geometry.to_numpy()), 2)
    dedupe_key = pd.Series([f"{x:.2f}|{y:.2f}|{n}" for (x, y), n in zip(xy, nm)])
    combined_dup = int(dedupe_key.duplicated().sum())
    poi_audit["combined_duplicate_name_coord"] = combined_dup
    pois = pois.loc[~dedupe_key.duplicated()].reset_index(drop=True)
    poi_audit["combined_pois"] = int(len(pois))
    poi_audit["business"] = biz_audit

    tax = pd.read_csv(POI_TAX_PATH, encoding="utf-8-sig")
    text = (pois["kind"].fillna("") + " " + pois["name"].fillna("") + " " + pois["text_extra"].fillna("")).str.lower()
    cats = pd.Series("other", index=pois.index, dtype="string")
    for row in tax.itertuples(index=False):
        hit = text.str.contains(re.escape(str(row.pattern).lower()), regex=True, na=False)
        cats.loc[cats.eq("other") & hit] = str(row.category)
    pois["_category"] = cats
    attractor_set = set(tax.loc[tax["attractor"].astype(str).str.strip().isin(["1", "1.0", "true", "True", "yes"]), "category"])
    poi_geoms = pois.geometry.to_numpy()
    poi_xy = shapely.get_coordinates(poi_geoms)
    poi_geom_pts = shapely.points(poi_xy[:, 0], poi_xy[:, 1])
    cats_arr = pois["_category"].to_numpy(dtype=str)
    if len(poi_geom_pts) != len(cats_arr):
        raise AssertionError(f"POI 点几何数与分类数不一致: {len(poi_geom_pts)} vs {len(cats_arr)}")
    tax_categories = sorted(set(tax["category"].astype(str).unique().tolist()) | {"other"})
    cat_to_idx = {c: i for i, c in enumerate(tax_categories)}
    cat_codes = np.array([cat_to_idx.get(c, cat_to_idx["other"]) for c in cats_arr], dtype=np.int64)
    is_attr = np.array([c in attractor_set for c in cats_arr], dtype=bool)

    buf200 = shapely.buffer(full_geom_arr, POI_BUFFER_SMALL_M)
    buf500 = shapely.buffer(full_geom_arr, POI_BUFFER_LARGE_M)
    tree200 = shapely.STRtree(buf200)
    tree500 = shapely.STRtree(buf500)
    ptr200 = tree200.query(poi_geom_pts, predicate="within")
    attr_count = np.zeros(n_cells, dtype=np.float64)
    if ptr200.size:
        sel = is_attr[ptr200[0]]
        if sel.any():
            attr_count += np.bincount(ptr200[1][sel], minlength=n_cells)
    ptr500 = tree500.query(poi_geom_pts, predicate="within")
    n_cat = len(tax_categories)
    cat_counts = np.zeros((n_cells, n_cat), dtype=np.float64)
    if ptr500.size:
        flat_idx = ptr500[1] * n_cat + cat_codes[ptr500[0]]
        bc = np.bincount(flat_idx, minlength=n_cells * n_cat)
        cat_counts = bc.reshape(n_cells, n_cat).astype(np.float64)
    tot = cat_counts.sum(axis=1, keepdims=True)
    p = np.divide(cat_counts, tot, out=np.zeros_like(cat_counts), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    ent[tot[:, 0] <= 0] = 0.0
    POI = pd.DataFrame({
        "grid_id": gids_kept,
        "crime_attractor_count_200m": attr_count,
        "poi_category_entropy_500m": ent,
    })
    poi_audit.update({
        "poi_count_within_200m_pairs": int(ptr200.shape[1]) if ptr200.size else 0,
        "poi_count_within_500m_pairs": int(ptr500.shape[1]) if ptr500.size else 0,
        "category_counts": {c: int(cat_counts[:, i].sum()) for i, c in enumerate(tax_categories)},
        "attractor_categories": sorted(attractor_set),
        "definitions": "attractor count within buffer(200m) of cell polygon; Shannon entropy (natural log) of POI categories within buffer(500m)",
    })
    log(f"POIs combined={len(pois)} attr_pairs={poi_audit['poi_count_within_200m_pairs']}")

    # ---- 2d. 权重（RD 内归一）与 G/QS ----
    log("== computing allocation weights W0/WB/WL ==")
    piece_df["b"] = piece_b
    piece_df["l"] = piece_l
    grp = piece_df.groupby("reporting_district", sort=False)
    sum_a = grp["a"].transform("sum")
    sum_b = grp["b"].transform("sum")
    sum_l = grp["l"].transform("sum")
    w0 = piece_df["a"] / sum_a
    fallback_b = sum_b <= 1e-9
    fallback_l = sum_l <= 1e-9
    norm_b = np.where(fallback_b, 0.0, piece_df["b"] / sum_b.replace(0, np.nan))
    norm_l = np.where(fallback_l, 0.0, piece_df["l"] / sum_l.replace(0, np.nan))
    wb = np.where(fallback_b, w0, 0.5 * w0 + 0.5 * norm_b)
    wl = np.where(fallback_l, w0, 0.5 * w0 + 0.5 * norm_l)
    rd_weights = pd.DataFrame({
        "grid_id": piece_df["grid_id"].astype(np.int64),
        "reporting_district": piece_df["reporting_district"].astype(str),
        "a": piece_df["a"].to_numpy(dtype=np.float64),
        "b": piece_df["b"].to_numpy(dtype=np.float64),
        "l": piece_df["l"].to_numpy(dtype=np.float64),
        "w0": w0.to_numpy(dtype=np.float64),
        "wb": wb.astype(np.float64),
        "wl": wl.astype(np.float64),
        "fallback_b": fallback_b.to_numpy(dtype=bool),
        "fallback_l": fallback_l.to_numpy(dtype=bool),
        "rd_full_area_m2": piece_df["rd_full_area_m2"].to_numpy(dtype=np.float64),
        "piece_area_share_in_grid": np.zeros(n_pieces),
    })
    # 格内 RD 面积份额（非 RD 归一权重，分母是格内所有交片面积之和）
    share_in_grid = (piece_df["a"] / piece_df.groupby("grid_cell_idx")["a"].transform("sum")).to_numpy(dtype=np.float64)
    rd_weights["piece_area_share_in_grid"] = share_in_grid
    # 守恒检查
    weight_sums = rd_weights.groupby("reporting_district")[["w0", "wb", "wl"]].sum()
    max_err = float(np.abs(weight_sums.to_numpy() - 1.0).max())
    if max_err > 1e-6 or (rd_weights[["w0", "wb", "wl"]].to_numpy() < 0).any():
        raise AssertionError(f"RD 权重守恒/非负检查失败: max_err={max_err}")
    write_atomic_parquet(rd_weights, RD_WEIGHTS)

    # G3 / QS3 静态
    grid_share_by_cell = piece_df.groupby("grid_cell_idx")["a"].transform("sum")
    area_share = piece_df["a"] / grid_share_by_cell
    piece_df["_share"] = area_share
    rd_area_weighted = np.zeros(n_cells, dtype=np.float64)
    max_overlap = np.zeros(n_cells, dtype=np.float64)
    mapping_available = np.zeros(n_cells, dtype=np.float64)
    rd_count_per_cell = np.zeros(n_cells, dtype=np.int64)
    for cidx, sub in piece_df.groupby("grid_cell_idx"):
        rd_area_weighted[cidx] = float((sub["_share"] * sub["rd_full_area_m2"]).sum())
    max_ov = piece_df.assign(_ov=piece_df["a"] / (overlap_km2[piece_df["grid_cell_idx"]] * 1e6)).groupby("grid_cell_idx")["_ov"].max()
    max_overlap[max_ov.index.to_numpy(dtype=np.int64)] = max_ov.to_numpy()
    mapping_available[np.unique(piece_df["grid_cell_idx"].to_numpy(dtype=np.int64))] = 1.0
    rd_count_per_cell = np.bincount(piece_df["grid_cell_idx"].to_numpy(dtype=np.int64), minlength=n_cells)
    G = pd.DataFrame({
        "grid_id": gids_kept,
        "rd_area_km2_weighted": rd_area_weighted / 1e6,
        "grid_rd_overlap_ratio_max": np.clip(max_overlap, 0.0, 1.0),
        "rd_mapping_available": mapping_available,
    })
    # QS
    rd_share = np.clip(np.bincount(piece_df["grid_cell_idx"].to_numpy(dtype=np.int64), weights=piece_df["a"], minlength=n_cells) / (overlap_km2 * 1e6), 0.0, 1.0)
    rd_mix = np.zeros(n_cells, dtype=np.float64)
    for cidx, sub in piece_df.groupby("grid_cell_idx"):
        k = len(sub)
        if k > 1:
            p_ = sub["a"].to_numpy() / sub["a"].to_numpy().sum()
            rd_mix[cidx] = float(-(p_ * np.log(p_)).sum() / math.log(k))
    QS = pd.DataFrame({
        "grid_id": gids_kept,
        "rd_share": rd_share,
        "rd_mix": rd_mix,
        "city_frac": analysis_weight,
    })

    # 静态合并，列序按 channels.csv static 分支
    static = QS.merge(G, on="grid_id").merge(B, on="grid_id").merge(N, on="grid_id").merge(POI, on="grid_id")
    plan_static_order = pd.read_csv(sc.HANDOFF / "channels.csv", encoding="utf-8-sig")
    static_order = plan_static_order.loc[plan_static_order["branch"].eq("static"), "channel"].tolist()
    missing_static = [c for c in static_order if c not in static.columns]
    if missing_static:
        raise ValueError(f"静态通道缺失: {missing_static}")
    static = static[["grid_id", *static_order]]
    if static.isna().any().any():
        raise ValueError("静态表出现缺失值")
    write_atomic_parquet(static, STATIC_GRID)

    # grid_quality
    n1_hr = rings_df.loc[rings_df["ring"].eq(1)].groupby("grid_id").size()
    n2_hr = rings_df.loc[rings_df["ring"].eq(2)].groupby("grid_id").size()
    fb_by_rd = rd_weights.groupby("reporting_district")[["fallback_b", "fallback_l"]].first()
    fb_b_cnt = piece_df["reporting_district"].map(fb_by_rd["fallback_b"]).fillna(False).astype(bool)
    fb_l_cnt = piece_df["reporting_district"].map(fb_by_rd["fallback_l"]).fillna(False).astype(bool)
    fb_b_by_cell = np.bincount(piece_df.loc[fb_b_cnt, "grid_cell_idx"].to_numpy(dtype=np.int64), minlength=n_cells)
    fb_l_by_cell = np.bincount(piece_df.loc[fb_l_cnt, "grid_cell_idx"].to_numpy(dtype=np.int64), minlength=n_cells)
    quality = pd.DataFrame({
        "grid_id": gids_kept, "row": rows_kept, "col": cols_kept,
        "cell_area_m2": size * size, "city_overlap_area_m2": overlap_km2 * 1e6,
        "analysis_weight": analysis_weight, "rd_piece_count": rd_count_per_cell,
        "rd_count": rd_count_per_cell,
        "rd_share": rd_share, "rd_mix": rd_mix, "city_frac": analysis_weight,
        "n1_effective_neighbors": pd.Series(gids_kept).map(n1_hr).fillna(0).to_numpy(dtype=np.int64),
        "n2_effective_neighbors": pd.Series(gids_kept).map(n2_hr).fillna(0).to_numpy(dtype=np.int64),
        "rd_fallback_b_pieces": fb_b_by_cell, "rd_fallback_l_pieces": fb_l_by_cell,
        "building_clip_area_m2": cell_sum_area, "building_count": cell_count,
        "building_piece_union_area_m2": piece_b_by_cell,
    })
    write_atomic_parquet(quality, GRID_QUALITY)

    # ---- 2e. 几何审计 + 真实点抽样校验 ----
    log("== sample real points exact cell check ==")
    sample_audit = {"sample_source": "data/crime/2nrs-mtv8.csv (2021 rows, systematic sample)"}
    try:
        df_sample = pd.read_csv(ROOT / "data/crime/2nrs-mtv8.csv", usecols=["DATE OCC", "LAT", "LON"], dtype="string", low_memory=False)
        yr = pd.to_datetime(df_sample["DATE OCC"].str.slice(0, 10), errors="coerce", format="%m/%d/%Y").dt.year
        sub = df_sample.loc[yr.eq(2021)].iloc[:: max(1, int(yr.eq(2021).sum()) // 3000)]
        lat_s = pd.to_numeric(sub["LAT"], errors="coerce").to_numpy(dtype=np.float64)
        lon_s = pd.to_numeric(sub["LON"], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(lat_s) & np.isfinite(lon_s) & ~((lat_s == 0) & (lon_s == 0))
        lat_s, lon_s = lat_s[valid], lon_s[valid]
        lookup = np.full((height, width), -1, dtype=np.int64)
        lookup[rows_kept, cols_kept] = gids_kept
        assign_fn, _, tr = sc.build_point_mapper(grid_meta, lookup, city_geom)
        gid_s, flags_s = assign_fn(lon_s, lat_s)
        in_city = gid_s >= 0
        xs, ys = tr.transform(lon_s[in_city], lat_s[in_city])
        cell_col = np.floor((xs - x0) / size).astype(np.int64)
        cell_row = np.floor((y1 - ys) / size).astype(np.int64)
        # 精确查验：投影点需在被分配格内
        inside = (cell_col >= 0) & (cell_col < width) & (cell_row >= 0) & (cell_row < height)
        assigned_gid_formula = np.where(inside, lookup[np.clip(cell_row, 0, height - 1), np.clip(cell_col, 0, width - 1)], -1)
        mismatch = int((assigned_gid_formula != gid_s[in_city]).sum())
        sample_audit.update({
            "sampled_points": int(len(lat_s)),
            "assigned_city_points": int(in_city.sum()),
            "outside_city_or_invalid_points": int((~in_city).sum()),
            "formula_mismatch": mismatch,
            "consistency_rate": float(1.0 - mismatch / max(in_city.sum(), 1)),
        })
    except Exception as exc:  # 抽样校验失败不静默
        sample_audit["error"] = repr(exc)
    if sample_audit.get("formula_mismatch", 0) != 0:
        raise AssertionError(f"真实点抽样校验不一致: {sample_audit}")

    geometry_audit = {
        "grid_meta": {k: v for k, v in grid_meta.items() if k != "city_audit"},
        "city": city_audit,
        "center_backfill": grid_meta.get("center_check", grid_state.get("center_check")),
        "points_exact_check": sample_audit,
        "reporting_districts": grid_state.get("rd_audit", {}),
        "pieces": {
            "n_pieces": int(n_pieces), "tiny_fragments_lt_1m2": int(grid_state.get("tiny_pieces", 0)),
            "rd_with_positive_piece": int(piece_df["reporting_district"].nunique()),
            "rd_without_piece": int(len(grid_state.get("unmapped_rd", []))),
            "rd_without_piece_ids_sample": list(grid_state.get("unmapped_rd", []))[:50],
            "grids_without_RD": int((mapping_available < 0.5).sum()),
            "max_rd_weight_sum_error": max_err,
            "fallback_b_pieces": int(fallback_b.sum()), "fallback_l_pieces": int(fallback_l.sum()),
            "fallback_b_RD": int(fb_by_rd["fallback_b"].sum()), "fallback_l_RD": int(fb_by_rd["fallback_l"].sum()),
            "weight_definition": {"w0": "norm(a) within RD", "wb": "0.5 w0 + 0.5 norm(b)", "wl": "0.5 w0 + 0.5 norm(l)"},
        },
        "buildings": bld_audit,
        "roads": road_audit,
        "pois": poi_audit,
        "static": {
            "channels": static_order, "n_rows": int(len(static)),
            "nan_counts": static.isna().sum().to_dict(),
            "min": static.drop(columns="grid_id").min().to_dict(),
            "max": static.drop(columns="grid_id").max().to_dict(),
            "snapshot_note": "LARIAC 2020 buildings, OSM/商业登记固定背景（回顾性），商业坐标噪声与重复已审计",
        },
        "timestamp_local": pd.Timestamp.now().isoformat(),
    }
    write_atomic_json(GEOM_AUDIT, geometry_audit)
    write_atomic_json(ENV_PROVENANCE, {"buildings": bld_audit, "roads": road_audit, "pois": poi_audit})
    log(f"geometry + static environment written: {STATIC_GRID}")
else:
    log("skip environment build (existing files).")

print("[1_build_grid_and_env complete]", flush=True)
