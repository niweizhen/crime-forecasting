"""第二阶段审计与试跑（只读首轮数据/产物，不触碰测试集标签用于调试）。"""
from __future__ import annotations

import gc
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import ablation_core as ac
from ablation_core import (ABL_DATA, ABL_LOGS, ABL_ROOT, ABL_SMOKE, CACHE_META, EPOCHS,
                           FIRST_VIEW_SIGS, FRAMES, LOOKBACK, PAIRS, REFERENCE, ROOT,
                           SCALERS, SPECS, SPLIT_DF, T_N_FRAMES, TARGET_FRAMES, base, cu, plan_mod, sc)


def _apply_stats(values: np.ndarray, stats: dict, transform: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if transform == "none":
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if transform == "minmax_train":
        if stats.get("constant"):
            return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return ((np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0) - stats["minimum"]) / (stats["maximum"] - stats["minimum"])).astype(np.float32)
    if transform == "log1p_minmax_train":
        if stats.get("constant"):
            return np.zeros_like(arr, dtype=np.float32)
        clipped = np.maximum(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        return ((np.log1p(clipped) - stats["minimum"]) / (stats["maximum"] - stats["minimum"])).astype(np.float32)
    if transform == "asinh_signed":
        out = np.arcsinh(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)) / max(float(stats["scale"]), 1e-6)
        return np.clip(out, -6.0, 6.0).astype(np.float32)
    raise ValueError(f"未知 transform {transform}")


def cache_baseline() -> dict:
    files = [
        "features/area/fast_features.npy", "features/mean3/fast_features.npy",
        "model_cache/area/fast.npy", "model_cache/mean3/fast.npy",
        "model_cache/common/temporal.npy", "model_cache/common/socioeconomic.npy",
        "model_cache/common/static.npy", "model_cache/common/target_canvas.npy",
        "model_cache/common/mask.npy", "model_cache/common/analysis_weight.npy",
        "native/split_index.parquet", "native/signatures.json", "native/target_effective.npy",
        "views/CTRL/dataset_manifest.json", "views/CORE/dataset_manifest.json", "views/CORE_TS/dataset_manifest.json",
    ]
    out = {}
    for rel in files:
        p = sc.PROCESSED_STUDY / rel
        st = p.stat()
        with p.open("rb") as f:
            head = sc.sha256_bytes(f.read(1024 * 1024))
            if st.st_size > 1024 * 1024:
                f.seek(max(0, st.st_size - 1024 * 1024))
                tail = sc.sha256_bytes(f.read(1024 * 1024))
            else:
                tail = head
        out[rel] = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns),
                    "head1m_sha256": head, "tail1m_sha256": tail}
    return out


def synthetic_u_check() -> dict:
    history, current = 6.0, 10.0
    shares = np.array([0.5, 0.7, 0.4], dtype=np.float64)
    residuals = shares * (current - history)
    mean = float(residuals.mean())
    u_pop = float(np.sqrt(np.mean((residuals - mean) ** 2)))
    expected_res = [2.0, 2.8, 1.6]
    ok = (np.allclose(residuals, expected_res, atol=1e-6, rtol=0)
          and abs(mean - 2.1333333333333333) <= 1e-5 and abs(u_pop - 0.49888765) <= 1e-4)
    # 同时验证先分配三情景、再取 ddof=0 总体标准差
    return {
        "history_uniform": history, "current": current, "shares": shares.tolist(),
        "residuals": residuals.tolist(), "expected_residuals": expected_res,
        "mean3_residual_mean": mean, "u_ddof0": u_pop,
        "expected_mean_about": 2.13333, "expected_u_about": 0.49889,
        "ddof0_vs_ddof1": u_pop, "passed": bool(ok),
    }


def endpoint_check() -> dict:
    frames = FRAMES
    checks = {}
    all_ok = True
    for split in ("train", "validation", "test"):
        sub = SPLIT_DF.loc[SPLIT_DF["split"].eq(split)].reset_index(drop=True)
        s = sub["candidate_start_index"].to_numpy(dtype=np.int64)
        ok = True
        for i in (0, len(sub) - 1):
            si = int(s[i])
            raw_start = frames[si - sc.FEATURE_HISTORY]
            input_start = frames[si]
            input_end = frames[si + LOOKBACK]
            tgt_start = frames[si + LOOKBACK]
            end_idx = si + LOOKBACK + TARGET_FRAMES
            tgt_end = frames[end_idx] if end_idx < len(frames) else frames[-1] + pd.Timedelta(hours=sc.FRAME_HOURS)
            row = sub.iloc[i]
            eq = [raw_start == row["raw_history_start"], input_start == row["input_start"],
                  input_end == row["input_end_exclusive"], tgt_start == row["target_interval_start"],
                  tgt_end == row["target_interval_end"]]
            ok &= all(bool(x) for x in eq)
        counts = int(len(sub))
        checks[split] = {
            "count": counts, "first_start_s": int(s[0]), "last_start_s": int(s[-1]),
            "first_prediction_start": str(sub["target_interval_start"].iloc[0]),
            "last_label_end": str(sub["target_interval_end"].iloc[-1]),
            "past56_current28_target2_endpoints_ok": bool(ok),
        }
        all_ok &= ok and counts == sc.SPLIT_COUNTS[split]
    all_ok &= checks["train"]["first_prediction_start"] == "2019-02-12 00:00:00"
    all_ok &= checks["test"]["first_prediction_start"] == "2023-04-03 12:00:00"
    all_ok &= checks["test"]["last_label_end"] == "2024-01-01 00:00:00"
    return {"splits": checks, "passed": bool(all_ok)}


def allocation_and_feature_checks() -> dict:
    rw = pd.read_parquet(sc.PROCESSED_STUDY / "rd_weights.parquet")
    wsum = rw.groupby("reporting_district")[["w0", "wb", "wl"]].sum()
    conservation = {}
    for w in ("w0", "wb", "wl"):
        err = float(np.abs(wsum[w].to_numpy() - 1.0).max())
        conservation[w] = {"max_rd_sum_error": err, "min": float(wsum[w].min()), "max": float(wsum[w].max()),
                           "conserved": bool(err <= 1e-6), "nonnegative": bool((rw[w] >= 0).all())}
    fb_b = rw.groupby("reporting_district")["fallback_b"].first()
    fb_l = rw.groupby("reporting_district")["fallback_l"].first()
    strata_counts = rw.groupby("grid_id")["reporting_district"].nunique()
    full = np.zeros(6121, dtype=np.int64)
    gid_to_pos = {}
    # 以首轮 cache 有效格顺序对齐
    rows = np.load(sc.PROCESSED_STUDY / "model_cache" / "common" / "cell_rows.npy")
    cols = np.load(sc.PROCESSED_STUDY / "model_cache" / "common" / "cell_cols.npy")
    gr = pd.read_parquet(sc.PROCESSED_STUDY / "grid_reference.parquet")
    lookup = {(int(r), int(c)): int(g) for r, c, g in zip(gr["row"], gr["col"], gr["grid_id"])}
    gids = np.array([lookup[(int(r), int(c))] for r, c in zip(rows, cols)], dtype=np.int64)
    for pos, gid in enumerate(gids):
        full[pos] = int(strata_counts.get(int(gid), 0))
    strata = {
        "cells_total": int(len(full)),
        "no_rd": int((full <= 0).sum()), "single_rd": int((full == 1).sum()), "multi_rd": int((full >= 2).sum()),
        "definition": "按 rd_weights.parquet 中格内出现且权重>0 的 reporting_district 个数分层（0=无报告区，1=单区，>=2=多区）",
    }
    # ---- U 通道跨情景与 AREA_NO_U 所需 area 缓存列 ----
    fast_cols = list(CACHE_META["channels"]["fast"])
    fi = {c: i for i, c in enumerate(fast_cols)}
    raw_area = np.load(sc.PROCESSED_STUDY / "features" / "area" / "fast_features.npy", mmap_mode="r")
    raw_mean3 = np.load(sc.PROCESSED_STUDY / "features" / "mean3" / "fast_features.npy", mmap_mode="r")
    probe_frames = np.array([56, 200, 900, 1500, 2400, 3100, 3600])
    sample_cells = np.arange(0, 6121, 37)
    pr_cols = [c for c in fast_cols[:60] if c.startswith(("p_", "r_"))]
    ca_cols = [c for c in fast_cols[:60] if c.startswith(("c_", "a_"))]
    u_cols = ["p_sd_d7", "p_sd_err", "r_sd_d7", "r_sd_err"]

    def diff_stats(channels: list[str]) -> dict:
        out = {}
        for c in channels:
            a = np.asarray(raw_area[fi[c]][np.ix_(probe_frames, sample_cells)], dtype=np.float64)
            b = np.asarray(raw_mean3[fi[c]][np.ix_(probe_frames, sample_cells)], dtype=np.float64)
            d = np.abs(a - b)
            out[c] = {"nonzero_diff_fraction": float((d > 1e-6).mean()), "mean_abs_diff": float(d.mean()),
                      "max_abs_diff": float(d.max())}
        return out

    pr_diff = diff_stats(pr_cols)
    ca_diff = diff_stats(ca_cols)
    u_same = diff_stats(u_cols)
    p_diffs = {c: v for c, v in pr_diff.items() if c.startswith("p_")}
    r_diffs = {c: v for c, v in pr_diff.items() if c.startswith("r_")}
    impact = {
        "probe_frames": probe_frames.tolist(), "sample_cells_count": int(len(sample_cells)),
        "raw_area_vs_mean3": {
            "p_channels_with_difference": sum(v["max_abs_diff"] > 1e-6 for v in p_diffs.values()),
            "p_channels_total": len(p_diffs),
            "p_rolling_and_ring_channels_diff": {c: v for c, v in p_diffs.items() if any(k in c for k in ("s24", "m3", "b28", "d7", "half", "week", "err", "n1_", "n2_"))},
            "r_channels_with_difference": sum(v["max_abs_diff"] > 1e-6 for v in r_diffs.values()),
            "r_channels_total": len(r_diffs),
            "r_rolling_and_ring_channels_diff": {c: v for c, v in r_diffs.items() if any(k in c for k in ("s24", "m3", "b28", "d7", "half", "week", "err", "n1_", "n2_"))},
            "p_raw_diff": p_diffs.get("p_x12"),
            "r_raw_diff": r_diffs.get("r_x12"),
            "c_a_all_identical": bool(all(v["max_abs_diff"] == 0.0 for v in ca_diff.values())),
            "u_area_equals_mean3_but_must_be_masked": bool(all(v["max_abs_diff"] == 0.0 for v in u_same.values())),
            "u_diff": u_same,
        },
        "AREA_NO_U_zero_fast": {"allocation": SPECS["AREA_NO_U"]["allocation"], "fast_width": len(SPECS["AREA_NO_U"]["channels"]["fast"]),
                                "zero_fast": SPECS["AREA_NO_U"]["zero_fast"], "zero_fast_indices": SPECS["AREA_NO_U"]["zero_fast_indices"],
                                "cache_path": "model_cache/area/fast.npy"},
    }
    # 检查 area 缓存 72 列均按 area 训练期统计缩放（抽样逐列核对）
    cached_area = np.load(sc.PROCESSED_STUDY / "model_cache" / "area" / "fast.npy", mmap_mode="r")
    check_frames = [200, 1600, 3200]
    cells_probe = np.arange(0, 6121, 17)
    mask_static = np.load(sc.PROCESSED_STUDY / "model_cache" / "common" / "mask.npy").astype(bool)
    weight_grid = np.load(sc.PROCESSED_STUDY / "model_cache" / "common" / "analysis_weight.npy")
    rows_f = np.load(sc.PROCESSED_STUDY / "model_cache" / "common" / "cell_rows.npy")
    cols_f = np.load(sc.PROCESSED_STUDY / "model_cache" / "common" / "cell_cols.npy")
    q_idx = {name: fi[name] for name in fast_cols if name.endswith("_ok")}
    scale_err = {}
    max_err_all = 0.0
    zero_violation = 0
    for c in fast_cols:
        ci = fi[c]
        tform = ac.CH_TRANSFORM[c]
        st_al = SCALERS["fast"]["area"][c]
        raw_v = np.asarray(raw_area[ci][np.ix_(check_frames, cells_probe)], dtype=np.float64)
        exp = _apply_stats(raw_v, st_al, tform)
        if tform != "none":
            mname = st_al.get("mask_channel", "")
            if mname:
                qv = np.asarray(raw_area[q_idx[mname]][np.ix_(check_frames, cells_probe)]) > 0.5
                exp = np.where(qv, exp, 0.0)
                zero_violation += int((np.abs(exp[~qv]) > 0).sum())
        got = np.stack([np.asarray(cached_area[t, rows_f[cells_probe], cols_f[cells_probe], ci], dtype=np.float32) for t in check_frames])
        err = float(np.nanmax(np.abs(got.astype(np.float64) - exp.astype(np.float64)))) if np.isfinite(got).all() else float("inf")
        scale_err[c] = err
        max_err_all = max(max_err_all, err)
    feats_audit = json.loads((sc.OUT / "audit" / "features.json").read_text(encoding="utf-8"))
    return {
        "conservation": conservation,
        "fallback": {
            "piece_fallback_b_rate": float(rw["fallback_b"].mean()), "piece_fallback_l_rate": float(rw["fallback_l"].mean()),
            "rd_fallback_b_count": int(fb_b.sum()), "rd_fallback_l_count": int(fb_l.sum()),
            "rd_count": int(len(fb_b)),
        },
        "rd_strata": strata,
        "W0_impact": impact,
        "u_nonzero_fraction_existing_audit": feats_audit.get("uncertainty_U_stats_on_train_test", {}),
        "area_cache_scaling_check": {
            "channels_checked": len(fast_cols), "frames": check_frames, "cells_sampled": int(len(cells_probe)),
            "max_abs_error": max_err_all, "tolerance": 1e-5,
            "invalid_q_zero_violations": int(zero_violation),
            "passed": bool(max_err_all <= 1e-5 and zero_violation == 0),
            "note": "area 缓存含全部 72 列（缩放统计取自 scalers.json fast.area，训练窗 [56,2477) 拟合）；AREA_NO_U 直接使用其 CORE 顺序，U 四槽在屏蔽处置零",
        },
    }


def cmd_audit(phase: str = "all", seed: int = 2025) -> dict:
    ABL_ROOT.mkdir(parents=True, exist_ok=True)
    plan_mod.audit(ROOT, SPECS)
    specs_ok = len(SPECS) == 17 and len(PAIRS) == 16 and [SPECS[n]["phase"] for n in ac.reuse_experiments()] == ["reuse"] * 3
    # 首轮只读产物完整性
    first_batch = ac.read_json(sc.OUT / "first_batch.json")
    first_freeze = ac.read_json(sc.OUT / "freeze.json")
    for k, v in REFERENCE.items():
        if first_batch[k] != v:
            raise AssertionError(f"首轮 first_batch {k} 与 reference 不一致")
    reuse_runs = {}
    for exp in ac.reuse_experiments():
        rel = first_batch["runs"][exp]
        p = (sc.OUT / rel).resolve()
        loss_p = p / "loss_by_origin.csv"
        if not loss_p.is_file():
            raise FileNotFoundError(loss_p)
        origin = pd.read_csv(loss_p, encoding="utf-8-sig")
        reuse_runs[exp] = {
            "run_dir": rel, "run_signature": first_batch["runs_signatures"][exp],
            "best_sha256": first_freeze["runs"][exp]["best_sha256"],
            "threshold": first_freeze["runs"][exp]["threshold"],
            "loss_by_origin": str(loss_p.relative_to(sc.OUT)).replace("\\", "/"),
            "loss_rows": int(len(origin)), "all_files_exist": all((p / f).is_file() for f in (
                "config.json", "training_log.csv", "best_model.pt", "last.pt", "validation_metrics.json",
                "reload_check.json", "test_metrics.json", "loss_by_origin.csv", "model_report.json")),
        }
        assert reuse_runs[exp]["all_files_exist"] and reuse_runs[exp]["loss_rows"] == 544, exp
    view_paths = ac.ensure_views_for(phase)
    # 逐组契约：通道、物理宽度、分配、掩码列、无 M
    plan_checks = {}
    for exp in ac.new_experiments(phase):
        sp = SPECS[exp]
        m = ac.read_json(ac.ABL_VIEWS / exp / "dataset_manifest.json")
        fast_cols = sp["channels"]["fast"]
        idx = sp["zero_fast_indices"]
        assert [fast_cols[i] for i in idx] == sp["zero_fast"]
        assert not any(c.startswith("M_") or c.startswith("m_") for b in sp["channels"].values() for c in b)
        assert not (set(sp["zero_fast"]) & set(SPECS[exp]["channels"]["fast"][60:]))
        if exp in ("TPLUS", "SPLUS"):
            assert len(sp["channels"]["fast"]) == 72 and not sp["zero_fast"]
        else:
            assert len(sp["channels"]["fast"]) == 72 and len(sp["channels"]["temporal"]) == 14
            assert len(sp["channels"]["socioeconomic"]) == 26 and len(sp["channels"]["static"]) == 21
        assert m["allocation"] == sp["allocation"] and m["branches"]["fast"]["count"] == len(fast_cols)
        if exp == "AREA_NO_U":
            assert m["allocation"] == "area" and m["branches"]["fast"]["cache_path"] == "model_cache/area/fast.npy"
            assert m["branches"]["fast"]["count"] == 72
        plan_checks[exp] = {
            "phase": sp["phase"], "base": sp["base"], "allocation": sp["allocation"],
            "branch_widths": {b: len(sp["channels"][b]) for b in sp["channels"]},
            "active": sp["active"], "total": sp["total"],
            "zero_fast": sp["zero_fast"], "zero_fast_indices": idx,
            "view_signature": m["view_signature"], "manifest": view_paths[exp],
        }
    alloc = allocation_and_feature_checks()
    endpoints = endpoint_check()
    synth = synthetic_u_check()
    baseline = cache_baseline()
    prev_path = ABL_ROOT / "audit.json"
    if prev_path.exists():
        prev = ac.read_json(prev_path)
        if prev.get("cache_baseline") and prev["cache_baseline"] != baseline:
            raise AssertionError("首轮只读缓存与上次审计基线不一致（可能被写入或改动）")
    report = {
        "schema": "ablation_v1_audit_v1", "timestamp_local": ac.now_iso(), "phase": phase, "seed": seed,
        "specs_count": len(SPECS), "pairs_count": len(PAIRS), "specs_ok": bool(specs_ok),
        "reference": REFERENCE, "reference_matched_first_round": True,
        "reuse_runs": reuse_runs, "plan_checks": plan_checks,
        "allocation_and_features": alloc, "endpoints": endpoints, "synthetic_u": synth,
        "cache_baseline": baseline,
        "passed": bool(specs_ok and endpoints["passed"] and synth["passed"] and alloc["area_cache_scaling_check"]["passed"]),
    }
    if not report["passed"]:
        raise AssertionError(f"audit 未通过: {json.dumps({k: report[k] for k in ('endpoints', 'synthetic_u')}, ensure_ascii=False)[:500]}")
    ac.write_json(prev_path, report)
    ac.refresh_state(phase, current="audit 完成", note="audit 通过（无正式训练）",
                     extra_lines=[f"- 审计：specs={len(SPECS)} pairs={len(PAIRS)} endpoints={endpoints['passed']} synthetic_u={synth['passed']} area_cache_scaling={alloc['area_cache_scaling_check']['passed']}"])
    print(f"[audit] PASS specs={len(SPECS)} pairs={len(PAIRS)} views={len(plan_checks)} u_mean={synth['mean3_residual_mean']:.5f} u={synth['u_ddof0']:.5f}")
    return report


# ---------------------------------------------------------------------------
# Smoke（仅 train/validation 真实小批；不写正式目录、不用测试集）
# ---------------------------------------------------------------------------
def _portable_torch_load(path: Path, device: torch.device):
    return torch.load(path, map_location=device, weights_only=True)


def cmd_smoke(phase: str = "all", seed: int = 2025) -> dict:
    ABL_SMOKE.mkdir(parents=True, exist_ok=True)
    ABL_LOGS.mkdir(parents=True, exist_ok=True)
    device = cu.select_device("cuda" if torch.cuda.is_available() else "cpu")
    train_positions = np.array(base.select_smoke_positions("train")[:4], dtype=np.int64)
    val_positions = np.array(base.select_smoke_positions("validation")[:2], dtype=np.int64)
    report = {
        "schema": "ablation_v1_smoke_report_v1", "mode": "smoke", "phase": phase, "seed": seed,
        "device": str(device), "timestamp_local": ac.now_iso(),
        "train_positions": train_positions.tolist(), "validation_positions": val_positions.tolist(),
        "predictions_generated_splits": [], "test_predictions_generated": False,
        "formal_directories_written": False, "smoke_is_not_completion_marker": True,
        "code_version": ac.code_version(), "experiments": {},
    }
    # ---- 首轮 CORE 适配前后输出一致性（验证集固定小批，非测试集） ----
    core_fb = ac.read_json(sc.OUT / "first_batch.json")
    core_run = sc.OUT / core_fb["runs"]["CORE"]
    orig_view = base.ViewData("CORE")
    our_view = ac.AblationView("CORE")
    ac.base.configure_determinism(seed)
    orig_model = ac._ORIG_BUILD_MODEL(orig_view).to(device)
    our_model = ac.build_model(our_view).to(device)
    state_core = torch.load(core_run / "best_model.pt", map_location=device, weights_only=True)
    orig_model.load_state_dict(state_core)
    our_model.load_state_dict(state_core)
    orig_model.eval()
    our_model.eval()
    pos4 = np.arange(4, dtype=np.int64)
    with torch.no_grad():
        b_orig = orig_view.load_batch("validation", pos4, device)
        b_our = our_view.load_batch("validation", pos4, device)
        logits_orig = ac._ORIG_FORWARD_MODEL(orig_model, b_orig, device, False)
        logits_our = ac.forward_model(our_model, b_our, device, False)
    parity = {
        "experiment": "CORE", "fixed_validation_rows": pos4.tolist(), "source": str(core_run.relative_to(sc.OUT)).replace("\\", "/"),
        "max_abs_logit_diff": float((logits_orig - logits_our).abs().max().item()),
        "passed": bool(torch.allclose(logits_orig, logits_our, atol=1e-5, rtol=0)),
        "used_splits": sorted(set(orig_view.allowed_splits_used) | set(our_view.allowed_splits_used)),
    }
    if "test" in parity["used_splits"]:
        raise AssertionError("smoke 不得加载测试集")
    if not parity["passed"]:
        raise AssertionError(f"CORE 适配前后输出不一致: {parity}")
    report["core_adapter_parity"] = parity
    del orig_model, our_model, b_orig, b_our, logits_orig, logits_our
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    zero_cols_map = {exp: list(SPECS[exp]["zero_fast"]) for exp in ac.new_experiments(phase)}
    for exp in ac.new_experiments(phase):
        t0 = time.time()
        sp = SPECS[exp]
        view = ac.AblationView(exp)
        sig = ac.compute_run_signature(exp, view, seed)
        run_sig = sig
        res = {
            "experiment": exp, "phase": sp["phase"], "base": sp["base"], "allocation": sp["allocation"],
            "branch_widths": view.feature_counts(), "zero_fast": sp["zero_fast"],
            "zero_fast_indices": sp["zero_fast_indices"], "view_signature": view.view_signature,
            "manifest_path": view.manifest_path_rel, "cache_fast_path": view.manifest["branches"]["fast"]["cache_path"],
            "run_signature_smoke": run_sig,
        }
        # 生产加载：真实 train 小批
        batch = view.load_batch("train", train_positions, device)
        raw_fast = batch["fast"].clone()
        masked_batch, changed = ac.apply_fast_mask(batch, sp)
        masked = masked_batch["fast"]
        zero_idx = list(sp["zero_fast_indices"])
        active_idx = [i for i in range(raw_fast.shape[4]) if i not in zero_idx]
        assertions = {
            "mask_changed_tensor_iff_masked": bool(changed) == (len(zero_idx) > 0),
            "mask_columns_match_plan": len(zero_idx) == len(sp["zero_fast_indices"]),
            "non_inplace_source_unchanged": bool(torch.equal(batch["fast"], raw_fast)),
            "disabled_columns_all_zero": bool(all(torch.all(masked[..., i] == 0).item() for i in zero_idx)) if zero_idx else True,
            "active_columns_bitwise_equal_raw": bool(torch.equal(masked[..., active_idx], raw_fast[..., active_idx])) if zero_idx else bool(torch.equal(masked, raw_fast)),
            "other_branches_target_weight_unchanged": True,
        }
        for k in ("temporal", "socioeconomic", "static", "target_count", "mask", "weight"):
            a, b = batch[k], masked_batch[k]
            if a is None and b is None:
                continue
            assertions["other_branches_target_weight_unchanged"] &= bool(torch.equal(a, b))
        # 错轴拒绝
        wrong_axis_rejected = False
        try:
            plan_mod.mask_batch(raw_fast, 2, sp)
        except ValueError:
            wrong_axis_rejected = True
        assertions["wrong_axis_rejected"] = wrong_axis_rejected
        assertions["all_passed"] = all(v for k, v in assertions.items() if k != "all_passed")
        res["mask_assertions"] = assertions
        if not assertions["all_passed"]:
            raise AssertionError(f"{exp} 掩码断言失败: {assertions}")
        # 丢弃 perturbed 列测试：eval 对禁用列注入有限扰动，输出应不变
        ac.base.configure_determinism(seed)
        model = ac.build_model(view).to(device)
        model.eval()
        with torch.no_grad():
            logits_clean = ac.forward_model(model, batch, device, False)
        if zero_idx:
            pert_fast = batch["fast"].clone()
            gens = torch.Generator(device="cpu").manual_seed(seed + 17)
            noise = torch.randn((len(train_positions), LOOKBACK, view.height, view.width, len(zero_idx)),
                                generator=gens, dtype=torch.float32).to(device) * 3.5 + 1.25
            pert_fast[..., zero_idx] = noise
            pb = dict(batch)
            pb["fast"] = pert_fast
            with torch.no_grad():
                logits_pert = ac.forward_model(model, pb, device, False)
            perturb_diff = float((logits_clean - logits_pert).abs().max().item())
            res["perturbation_invariance"] = {
                "applied_to": sp["zero_fast"], "finite_noise": True,
                "max_abs_logit_diff": perturb_diff, "passed": bool(perturb_diff == 0.0),
            }
            if perturb_diff != 0.0:
                raise AssertionError(f"{exp} 禁用列扰动改变了输出: {perturb_diff}")
        else:
            res["perturbation_invariance"] = {"applied_to": [], "passed": True, "note": "no masked columns"}
        # AREA_NO_U 缓存串用检查：与 CORE mean3 视图对比 C/A/Q 应相同，P/R 应存在差异
        if exp == "AREA_NO_U":
            core_view = ac.AblationView("CORE")
            cb = core_view.load_batch("train", train_positions[:1], device)
            a_fast = batch["fast"][:1]
            c_fast = cb["fast"]
            p_cols = list(range(14, 30)); r_cols = list(range(44, 60))
            caq = list(range(0, 14)) + list(range(30, 44)) + list(range(60, 72))
            res["cache_crossuse_check"] = {
                "area_cache_path": "model_cache/area/fast.npy", "core_cache_path": "model_cache/mean3/fast.npy",
                "c_a_q_identical": bool(torch.allclose(a_fast[..., caq], c_fast[..., caq], atol=0, rtol=0)),
                "p_r_max_abs_diff": float(max((a_fast[..., p_cols] - c_fast[..., p_cols]).abs().max().item(),
                                             (a_fast[..., r_cols] - c_fast[..., r_cols]).abs().max().item())),
                "passed": bool(torch.allclose(a_fast[..., caq], c_fast[..., caq], atol=0, rtol=0)
                               and max((a_fast[..., p_cols] - c_fast[..., p_cols]).abs().max().item(),
                                       (a_fast[..., r_cols] - c_fast[..., r_cols]).abs().max().item()) > 0),
            }
            if not res["cache_crossuse_check"]["passed"]:
                raise AssertionError("AREA_NO_U 与 CORE 缓存串用检查失败")
            del cb
        # 小批前向/反向一步 + 恢复/重载测试（仅 train/validation）
        ac.base.configure_determinism(seed)
        model = ac.build_model(view).to(device)
        optimizer, scheduler, scaler = ac.base.build_optimizer(model)
        gen = torch.Generator(); gen.manual_seed(seed)
        before_snap = {n: p.detach().clone() for n, p in model.named_parameters()}
        tr1 = ac.base.train_epoch(model, view, train_positions, optimizer, device, gen, scaler)
        changed_n, max_change = 0, 0.0
        for n, p in model.named_parameters():
            d = float((p.detach() - before_snap[n]).abs().max().item())
            if d > 0:
                changed_n += 1
            max_change = max(max_change, d)
        finite_grads = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        res["forward_backward"] = {
            "train_nll": float(tr1["train_nll"]), "updates": int(tr1["updates"]),
            "elapsed_seconds": float(tr1["elapsed_seconds"]),
            "parameters_changed_tensors": changed_n, "max_abs_parameter_change": max_change,
            "gradients_finite": bool(finite_grads),
            "passed": bool(math.isfinite(tr1["train_nll"]) and tr1["updates"] == 1 and changed_n > 0 and finite_grads),
        }
        if not res["forward_backward"]["passed"]:
            raise AssertionError(f"{exp} 小批前反向失败: {res['forward_backward']}")
        # 断点：保存 step1 状态，继续同模型跑 step2 作参考；再全新建对象从 last.pt 恢复后跑 step2
        trial_dir = ABL_SMOKE / "trials" / exp
        if trial_dir.exists():
            shutil.rmtree(trial_dir)
        trial_dir.mkdir(parents=True, exist_ok=True)
        ac.base.save_last_checkpoint(trial_dir / "last.pt", model, optimizer, scheduler, scaler, gen,
                                     epoch=1, next_epoch=2, best_loss=float(tr1["train_nll"]), best_epoch=1,
                                     patience_counter=0, training_log=[{"epoch": 1, "train_nll": float(tr1["train_nll"])}],
                                     config_signature=run_sig, finished=False, stop_reason="")
        tr2_ref = ac.base.train_epoch(model, view, train_positions, optimizer, device, gen, scaler)
        ref_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        # 全新建对象恢复
        del model, optimizer, scheduler, scaler, gen
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        view2 = ac.AblationView(exp)
        ac.base.configure_determinism(seed)
        model2 = ac.build_model(view2).to(device)
        optimizer2, scheduler2, scaler2 = ac.base.build_optimizer(model2)
        gen2 = torch.Generator(); gen2.manual_seed(seed + 999)
        ckpt = ac.base.load_trusted_checkpoint(trial_dir / "last.pt", run_sig, device)
        model2.load_state_dict(ckpt["model_state"])
        optimizer2.load_state_dict(ckpt["optimizer_state"])
        scheduler2.load_state_dict(ckpt["scheduler_state"])
        ac.base.restore_rng_state(ckpt["rng_state"], gen2)
        tr2_res = ac.base.train_epoch(model2, view2, train_positions, optimizer2, device, gen2, scaler2)
        max_param_diff = max(float((p.detach() - ref_params[n]).abs().max().item()) for n, p in model2.named_parameters())
        resume_ok = (abs(float(tr2_res["train_nll"]) - float(tr2_ref["train_nll"])) <= 1e-5 and max_param_diff <= 1e-5)
        res["resume_check"] = {
            "step1_train_nll": float(tr1["train_nll"]), "step2_reference_train_nll": float(tr2_ref["train_nll"]),
            "step2_resumed_train_nll": float(tr2_res["train_nll"]),
            "train_nll_abs_diff": abs(float(tr2_res["train_nll"]) - float(tr2_ref["train_nll"])),
            "max_abs_parameter_diff": max_param_diff, "tolerance": 1e-5, "passed": bool(resume_ok),
            "checkpoint_keys": sorted(list(ckpt.keys())),
        }
        if not resume_ok:
            raise AssertionError(f"{exp} 断点恢复不连续: {res['resume_check']}")
        # 重载核对（validation 2 样本）
        model2.eval()
        with torch.no_grad():
            vb = view2.load_batch("validation", val_positions, device)
            logits_a = ac.forward_model(model2, vb, device, False)
        state_mem = {n: p.detach().clone() for n, p in model2.named_parameters()}
        torch.save(state_mem, trial_dir / "best_model.pt")
        model3 = ac.build_model(view2).to(device)
        model3.load_state_dict(torch.load(trial_dir / "best_model.pt", map_location=device, weights_only=True))
        model3.eval()
        with torch.no_grad():
            logits_b = ac.forward_model(model3, vb, device, False)
        reload_diff = float((logits_a - logits_b).abs().max().item())
        res["reload_check"] = {"max_abs_logit_diff": reload_diff, "tolerance": 1e-5,
                               "passed": bool(reload_diff <= 1e-5), "dtype": str(logits_b.dtype)}
        if not res["reload_check"]["passed"]:
            raise AssertionError(f"{exp} 重载不一致: {reload_diff}")
        used_splits = sorted(set(view.allowed_splits_used) | set(view2.allowed_splits_used))
        if "test" in used_splits:
            raise AssertionError(f"{exp} smoke 使用了测试集")
        res["used_splits"] = used_splits
        res["elapsed_seconds"] = time.time() - t0
        res["passed"] = bool(assertions["all_passed"] and res["perturbation_invariance"]["passed"]
                             and res["forward_backward"]["passed"] and res["resume_check"]["passed"]
                             and res["reload_check"]["passed"])
        report["experiments"][exp] = res
        report["predictions_generated_splits"] = sorted(set(report["predictions_generated_splits"]) | set(used_splits))
        del model2, model3, view, view2, vb, logits_a, logits_b, batch, masked_batch, raw_fast
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[smoke] {exp} PASS ({res['elapsed_seconds']:.1f}s) zero={len(zero_idx)} widths={res['branch_widths']}", flush=True)
        ac.refresh_state(phase, current="smoke 进行中", note=f"smoke {exp} 通过",
                         extra_lines=[f"- smoke: {exp} mask={assertions['all_passed']} resume={res['resume_check']['passed']} reload={res['reload_check']['passed']} used={used_splits}"])
    assert "test" not in report["predictions_generated_splits"]
    report["test_predictions_generated"] = False
    report["formal_directories_written"] = False
    report["passed"] = all(v.get("passed") for v in report["experiments"].values()) and parity["passed"]
    report["notes"] = [
        "smoke 仅使用真实 train/validation 小批与固定验证样本；未生成 test 预测，未写正式 runs/ 或 freeze 文件。",
        "每组验证非原地屏蔽、禁用列全零、其余列逐值一致、其他分支/目标/权重不变、错轴拒绝、禁用列扰动输出不变。",
        "每组以全新建模型/优化器/生成器从检查点恢复后继续一步，与未中断参考对比；并验证 best_model 重载输出一致。",
    ]
    ac.write_json(ABL_SMOKE / "smoke_report.json", report)
    ac.refresh_state(phase, current="smoke 完成", note="全部目标新增组 smoke 通过",
                     extra_lines=[f"- smoke passed={report['passed']} groups={len(report['experiments'])} splits={report['predictions_generated_splits']} CORE_adapter_parity={parity['max_abs_logit_diff']}"])
    print(f"[smoke] ALL PASS groups={len(report['experiments'])}", flush=True)
    return report
