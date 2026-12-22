"""Deterministic test baselines: last24 (Y[t-2]) and weekly (Y[t-14]).

No free parameters are fitted. Both baselines use the exact same test origins, target, mask and analysis weights
as the formal models. Deterministic distribution NLL is undefined and reported as null with an explicit reason.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import study_core as sc  # noqa: E402
from common_utils import (  # noqa: E402
    METRICS_VERSION,
    evaluate_forecast,
    json_safe,
    write_atomic_json,
)

LOOKBACK = int(sc.LOOKBACK_FRAMES)
BASELINES = {"last24": 2, "weekly": 14}
PROCESSED = sc.PROCESSED_STUDY
OUT = sc.OUT
REPORTS = OUT / "reports"
CACHE = PROCESSED / "model_cache" / "common"


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def build_baseline_expected(target_canvas: np.ndarray, target_frame_indices: np.ndarray, lag_frames: int) -> np.ndarray:
    """Return baseline expectation Y[t - lag] for each origin target frame index t in ascending origin order."""
    idx = np.asarray(target_frame_indices, dtype=np.int64)
    src = idx - int(lag_frames)
    if (src < 0).any() or (src >= target_canvas.shape[0]).any():
        raise ValueError("基准滞后窗口越界")
    return np.asarray(target_canvas[src], dtype=np.float32)


def main() -> None:
    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    signatures = json.loads((PROCESSED / "native" / "signatures.json").read_text(encoding="utf-8"))
    split_df = pd.read_parquet(PROCESSED / "native" / "split_index.parquet")
    test_rows = split_df.loc[split_df["split"].eq("test")].reset_index(drop=True)
    if len(test_rows) != int(sc.SPLIT_COUNTS["test"]):
        raise AssertionError(f"测试序列数异常: {len(test_rows)}")
    target_canvas = np.load(CACHE / "target_canvas.npy", mmap_mode="r")
    target_valid = np.load(CACHE / "target_valid_frames.npy")
    mask = np.load(CACHE / "mask.npy").astype(bool)
    weight = np.load(CACHE / "analysis_weight.npy").astype(np.float64)
    starts = test_rows["candidate_start_index"].to_numpy(dtype=np.int64)
    target_frames = starts + LOOKBACK
    if not target_valid[target_frames].all():
        raise AssertionError("基准测试目标帧存在无完整标签帧")
    target = np.asarray(target_canvas[target_frames], dtype=np.float64)
    observed_starts = test_rows["target_interval_start"].astype(str).tolist()
    expected_start_times = [pd.Timestamp(sc.STUDY_START).__add__(pd.Timedelta(hours=12 * int(i))).strftime("%Y-%m-%d %H:%M:%S") for i in range(0)]
    # verify chronological alignment against protocol timestamps
    dt = pd.to_datetime(test_rows["target_interval_start"])
    if not (dt.diff().dropna() == pd.Timedelta(hours=12)).all():
        raise AssertionError("测试起点不是每 12 小时连续递增")
    if dt.iloc[0] != pd.Timestamp("2023-04-03 12:00:00"):
        raise AssertionError(f"测试起点锚点异常: {dt.iloc[0]}")
    meta_out = {}
    for name, lag in BASELINES.items():
        expected = build_baseline_expected(target_canvas, target_frames, lag).astype(np.float64)
        probability = (expected > 0).astype(np.float64)
        metrics, calib = evaluate_forecast(
            probability, expected, target, mask, threshold=0.5, analysis_weight=weight,
            distribution="deterministic", include_spatial=True,
        )
        metrics["n_sequences"] = int(len(starts))
        metrics["split"] = "test"
        metrics["metrics_version"] = METRICS_VERSION
        metrics["experiment"] = name
        metrics["definition"] = f"expectation E[Y[t]] = Y[t - {lag}], zero/one deterministic score = 1(E>0)"
        metrics["lag_frames"] = int(lag)
        metrics["lag_hours"] = int(lag * 12)
        metrics["decision_threshold"] = 0.5
        metrics["decision_threshold_rule"] = "deterministic_zero_one_score_positive_if_E>0 (score>=0.5)"
        metrics["pr_auc_definition"] = "average_precision_grouped_ties (order-independent)"
        metrics["area_weighted_nll"] = None
        metrics["nll_undefined_reason"] = "deterministic_baseline_has_no_probability_distribution; NLL is not comparable and must not be replaced by zero"
        metrics["nll_note"] = "deterministic_baseline_no_probability_distribution"
        metrics["split_signature"] = signatures["split_signature"]
        metrics["data_signature"] = signatures["data_signature"]
        metrics["target_signature"] = signatures["target_signature"]
        metrics["test_sequences"] = int(len(starts))
        metrics["test_origins"] = {
            "first_target_interval_start": str(dt.iloc[0]),
            "last_target_interval_start": str(dt.iloc[-1]),
            "step_hours": 12,
            "target_definition": "Y[t] = C[t] + C[t+1]",
            "baseline_source_lag_frames": int(lag),
            "baseline_source_ends_at_or_before_forecast_start": True,
        }
        metrics["required_fields"] = {"brier": metrics["brier"], "pr_auc": metrics["pr_auc"], "f1": metrics["f1"], "count_mae": metrics["count_mae"]}
        metrics["created_local"] = pd.Timestamp.now().isoformat()
        out_path = REPORTS / f"{name}.json"
        atomic_json(out_path, metrics)
        calib.assign(split="test", experiment=name).to_csv(REPORTS / f"calibration_{name}.csv", index=False)
        meta_out[name] = metrics
        print(name, "brier", metrics["brier"], "pr_auc", metrics["pr_auc"], "f1", metrics["f1"], "mae", metrics["count_mae"])


if __name__ == "__main__":
    main()
