"""study_v1 共享无状态工具：IO/随机种子/设备、Hurdle-NB 损失与统计、概率/空间评价。

除编号脚本外的纯数学与 IO 函数集中于此，供训练、基准、验收与单测共同调用。
"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.special import betainc, gammaincc, gammaln
from scipy.stats import nbinom, poisson
from torch import Tensor
from torch.nn import functional as F

try:  # 允许 `import src.common_utils` 与 `sys.path.insert(src); import common_utils` 两种方式
    from .study_core import FRAME_HOURS, half_day_start
except ImportError:  # pragma: no cover
    from study_core import FRAME_HOURS, half_day_start


METRICS_VERSION = "study_v1_hurdle_nb_area_weighted_v1"
CELL_SIZE_METRES = 500.0
INTERVAL_COVERAGES = (0.50, 0.80, 0.90, 0.95)
METRIC_CHUNK_SIZE = 250_000
TOP_K_FRACTIONS = (0.01, 0.05, 0.10)


# ---------------------------------------------------------------------------
# Generic I/O, seeding, and device helpers
# ---------------------------------------------------------------------------

def json_safe(value: object) -> object:
    """Convert NumPy scalars and non-finite floats for strict JSON output."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_atomic_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(part, path)


def write_atomic_parquet(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.unlink(missing_ok=True)
    frame.to_parquet(part, index=False, compression="zstd")
    os.replace(part, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(device_pref: str = "auto") -> torch.device:
    if device_pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE='cuda' was requested, but CUDA is unavailable")
    selected = "cuda" if device_pref == "auto" and torch.cuda.is_available() else device_pref
    if selected == "auto":
        selected = "cpu"
    return torch.device(selected)


def frame_index(start: str, end_exclusive: str) -> pd.DataFrame:
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end_exclusive).normalize()
    starts = pd.date_range(start_ts, end_ts - pd.Timedelta(hours=12), freq="12h")
    return pd.DataFrame({
        "frame_id": range(len(starts)),
        "frame_start": starts,
        "frame_end": starts + pd.Timedelta(hours=12),
        "half_day": (starts.hour // 12).astype(int),
        "weekday": starts.weekday,
    })


# ---------------------------------------------------------------------------
# Hurdle-NB likelihood (PyTorch, 内部统一 FP32)
# ---------------------------------------------------------------------------

def _torch_log1mexp(log_x: Tensor) -> Tensor:
    log_x = torch.minimum(log_x, torch.full_like(log_x, -1e-6))
    threshold = torch.full_like(log_x, -0.6931471805599453)
    return torch.where(log_x < threshold, torch.log1p(-torch.exp(log_x)), torch.log(-torch.expm1(log_x)))


def hurdle_nb_per_cell_nll(logits: Tensor, target_count: Tensor) -> Tensor:
    """逐格负对数似然（未加 mask/weight）。内部强制 FP32 保证对数/lgamma 精度。"""
    if logits.shape[-1] != 3:
        raise ValueError("Hurdle-NB logits 必须为 3 通道")
    logits_f = logits.float()
    target = target_count.to(device=logits.device, dtype=torch.float32)
    if not torch.isfinite(target).all():
        raise ValueError("target_count 含非有限值")
    if (target < 0).any():
        raise ValueError("target_count 含负值")
    if ((target - torch.round(target)).abs() > 1e-4).any():
        raise ValueError("target_count 并非整数标签")
    occurrence_logit, mean_raw, dispersion_raw = logits_f.unbind(dim=-1)
    mean = F.softplus(mean_raw) + 1e-5
    dispersion = F.softplus(dispersion_raw) + 1e-5
    log_total = torch.log(dispersion + mean)
    log_nb = (
        torch.lgamma(target + dispersion)
        - torch.lgamma(dispersion)
        - torch.lgamma(target + 1.0)
        + dispersion * (torch.log(dispersion) - log_total)
        + target * (torch.log(mean) - log_total)
    )
    log_nb_zero = -dispersion * torch.log1p(mean / dispersion)
    log_pos_mass = _torch_log1mexp(log_nb_zero)
    log_prob = torch.where(
        target <= 0,
        F.logsigmoid(-occurrence_logit),
        F.logsigmoid(occurrence_logit) + log_nb - log_pos_mass,
    )
    return -log_prob


def hurdle_nb_parts(
    logits: Tensor,
    target_count: Tensor,
    mask: Tensor | None = None,
    spatial_weight: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """返回 (加权 NLL 分子, 有效权重分母)。分母用于全局/有效批量归一。"""
    loss = hurdle_nb_per_cell_nll(logits, target_count)  # per-cell (B,H,W)
    weights = torch.ones_like(loss)
    if mask is not None:
        m = mask.to(device=loss.device, dtype=loss.dtype)
        weights = weights * torch.broadcast_to(m, loss.shape)
    if spatial_weight is not None:
        w = spatial_weight.to(device=loss.device, dtype=loss.dtype).clamp_min(0.0)
        weights = weights * torch.broadcast_to(w, loss.shape)
    return (loss * weights).sum(), weights.sum()


def hurdle_nb_nll(
    logits: Tensor,
    target_count: Tensor,
    mask: Tensor | None = None,
    spatial_weight: Tensor | None = None,
) -> Tensor:
    """Negative log-likelihood for a zero/positive Hurdle Negative Binomial."""
    numerator, denominator = hurdle_nb_parts(logits, target_count, mask, spatial_weight)
    return numerator / denominator.clamp_min(1.0)


def hurdle_nb_statistics(logits: Tensor) -> dict[str, Tensor]:
    logits_f = logits.float()
    occurrence_logit, mean_raw, dispersion_raw = logits_f.unbind(dim=-1)
    probability = torch.sigmoid(occurrence_logit)
    mean = F.softplus(mean_raw) + 1e-5
    dispersion = F.softplus(dispersion_raw) + 1e-5
    p_zero_nb = torch.exp(-dispersion * torch.log1p(mean / dispersion))
    positive_mean = mean / (1.0 - p_zero_nb).clamp_min(1e-6)
    return {
        "occurrence_probability": probability,
        "expected_count": probability * positive_mean,
        "mean": mean,
        "positive_mean": positive_mean,
        "dispersion": dispersion,
    }


# ---------------------------------------------------------------------------
# 概率、校准、空间评价（PR-AUC 使用同分分组 AP，与排序无关）
# ---------------------------------------------------------------------------

def _broadcast_spatial(values: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(values)
    try:
        return np.broadcast_to(np.squeeze(arr), shape)
    except ValueError as exc:
        raise ValueError(f"{name} shape {arr.shape} cannot broadcast to {shape}") from exc


def _weighted_mean(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if weights is None:
        return float(np.mean(arr))
    w = np.asarray(weights, dtype=np.float64)
    return float(np.sum(arr * w) / max(float(np.sum(w)), 1e-12))


def classification_scores(
    probability: np.ndarray,
    observed: np.ndarray,
    threshold: float,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float]:
    predicted = (probability >= threshold).astype(np.float64)
    scale = np.ones_like(observed, dtype=np.float64) if weights is None else weights.astype(np.float64)
    tp = float((predicted * observed * scale).sum())
    fp = float((predicted * (1.0 - observed) * scale).sum())
    fn = float(((1.0 - predicted) * observed * scale).sum())
    precision = tp / max(tp + fp, 1e-12)
    recall = tp / max(tp + fn, 1e-12)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def average_precision_grouped(scores: np.ndarray, labels: np.ndarray) -> float:
    """同分分组平均精度 AP：同分数的正负样本始终在同一阈值出现，不受排序影响。"""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if s.size == 0 or s.size != y.size:
        return float("nan")
    total_pos = float(y.sum())
    if total_pos <= 0:
        return float("nan")
    uniq, inv = np.unique(s, return_inverse=True)
    pos_counts = np.bincount(inv, weights=y, minlength=len(uniq))
    all_counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    order = np.argsort(-uniq, kind="stable")
    pos = pos_counts[order]
    cnt = all_counts[order]
    cum_tp = np.cumsum(pos)
    cum_all = np.cumsum(cnt)
    precision = cum_tp / np.maximum(cum_all, 1e-12)
    return float(np.sum((pos / total_pos) * precision))


def select_probability_threshold(
    probability: np.ndarray,
    target_count: np.ndarray,
    mask: np.ndarray,
    candidates: np.ndarray | None = None,
) -> tuple[float, dict[str, Any]]:
    """在验证集上按 F1 最大选阈值；并列取最小阈值。返回 (阈值, 搜索记录)。"""
    if candidates is None:
        candidates = np.round(np.arange(0.01, 1.0, 0.01), 2)
    valid = _broadcast_spatial(np.asarray(mask, dtype=bool), np.asarray(target_count).shape, "mask").astype(bool)
    p = np.asarray(probability)[valid].astype(np.float64)
    observed = (np.asarray(target_count)[valid] > 0).astype(np.float64)
    total_pos = float(observed.sum())
    f1_scores = []
    best_t, best_f1 = float(candidates[0]), -1.0
    for cand in candidates:
        pred = p >= float(cand)
        tp = float((pred * observed).sum())
        fp = float((pred * (1.0 - observed)).sum())
        fn = total_pos - tp
        f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1e-12) if (tp + fp + fn) > 0 else 0.0
        f1_scores.append(float(f1))
        if f1 > best_f1 + 1e-12:
            best_f1, best_t = f1, float(cand)
    detail = {
        "split": "validation",
        "criterion": "max_f1_unweighted",
        "tie_rule": "smallest_threshold",
        "scan_min": float(candidates.min()),
        "scan_max": float(candidates.max()),
        "n_candidates": int(len(candidates)),
        "candidates": [float(c) for c in candidates],
        "f1_by_candidate": f1_scores,
        "best_candidate_index": int(np.argmax(f1_scores)),
        "best_f1": float(best_f1),
        "selected_threshold": float(best_t),
    }
    return float(best_t), detail


def calibration_table(probability: np.ndarray, observed: np.ndarray, mask: np.ndarray, bins: int = 10) -> pd.DataFrame:
    observed_arr = np.asarray(observed)
    valid = _broadcast_spatial(np.asarray(mask, dtype=bool), observed_arr.shape, "mask").astype(bool)
    p = np.asarray(probability)[valid]
    y = observed_arr[valid].astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        sel = (p >= left) & ((p < right) if right < 1.0 else (p <= right))
        rows.append({
            "bin_left": float(left),
            "bin_right": float(right),
            "count": int(sel.sum()),
            "mean_probability": float(p[sel].mean()) if sel.any() else np.nan,
            "observed_frequency": float(y[sel].mean()) if sel.any() else np.nan,
        })
    return pd.DataFrame(rows)


def nearest_neighbor_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5, radius: int = 1) -> dict[str, float]:
    truth = np.asarray(y_true).astype(bool)
    pred = np.asarray(y_score) >= threshold
    if truth.ndim == 2:
        truth, pred = truth[None, ...], pred[None, ...]

    def dilate(values: np.ndarray) -> np.ndarray:
        if radius <= 0:
            return values.copy()
        h, w = values.shape
        padded = np.pad(values, radius, mode="constant", constant_values=False)
        out = np.zeros_like(values, dtype=bool)
        for dr in range(2 * radius + 1):
            for dc in range(2 * radius + 1):
                out |= padded[dr : dr + h, dc : dc + w]
        return out

    true_hits = sum(int(np.logical_and(t, dilate(p)).sum()) for t, p in zip(truth, pred))
    pred_hits = sum(int(np.logical_and(p, dilate(t)).sum()) for t, p in zip(truth, pred))
    true_total = int(truth.sum())
    pred_total = int(pred.sum())
    precision = pred_hits / pred_total if pred_total else 0.0
    recall = true_hits / true_total if true_total else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"nn_precision": precision, "nn_recall": recall, "nn_f1": f1}


def _distribution_nll_array(
    probability: np.ndarray,
    expected: np.ndarray,
    target: np.ndarray,
    distribution: str,
    distribution_mean: np.ndarray | None,
    dispersion: np.ndarray | None,
) -> np.ndarray | None:
    y = np.maximum(target.astype(np.float64), 0.0)
    if distribution == "poisson":
        mu = np.clip(expected.astype(np.float64), 1e-7, None)
        return mu - y * np.log(mu) + gammaln(y + 1.0)
    if distribution == "hurdle_poisson" and distribution_mean is not None:
        p = np.clip(probability.astype(np.float64), 1e-7, 1.0 - 1e-7)
        mu = np.clip(distribution_mean.astype(np.float64), 1e-7, None)
        log_pos_mass = np.log(-np.expm1(np.minimum(-mu, -1e-7)))
        log_pmf = -mu + y * np.log(mu) - gammaln(y + 1.0)
        return -np.where(y <= 0.0, np.log1p(-p), np.log(p) + log_pmf - log_pos_mass)
    if distribution == "hurdle_nb" and distribution_mean is not None and dispersion is not None:
        p = np.clip(probability.astype(np.float64), 1e-7, 1.0 - 1e-7)
        mu = np.clip(distribution_mean.astype(np.float64), 1e-7, None)
        r = np.clip(dispersion.astype(np.float64), 1e-7, None)
        log_total = np.log(r + mu)
        log_nb = gammaln(y + r) - gammaln(r) - gammaln(y + 1.0) + r * (np.log(r) - log_total) + y * (np.log(mu) - log_total)
        log_pos_mass = np.log(-np.expm1(np.minimum(-r * np.log1p(mu / r), -1e-7)))
        return -np.where(y <= 0.0, np.log1p(-p), np.log(p) + log_nb - log_pos_mass)
    return None


def hurdle_nll_cells(
    probability: np.ndarray,
    expected: np.ndarray,
    target: np.ndarray,
    distribution_mean: np.ndarray | None = None,
    dispersion: np.ndarray | None = None,
) -> np.ndarray:
    """评价端与训练端一致的 Hurdle-NB 逐格 NLL（numpy float64）。"""
    out = _distribution_nll_array(
        np.asarray(probability), np.asarray(expected), np.asarray(target),
        "hurdle_nb", None if distribution_mean is None else np.asarray(distribution_mean),
        None if dispersion is None else np.asarray(dispersion),
    )
    if out is None:
        raise ValueError("Hurdle-NB 参数不完整")
    return out


def _cdf_at(
    support: int,
    p: np.ndarray,
    e: np.ndarray,
    distribution: str,
    mu: np.ndarray | None,
    disp: np.ndarray | None,
) -> np.ndarray:
    if distribution == "deterministic":
        return (e <= float(support)).astype(np.float64)
    if distribution == "poisson":
        return gammaincc(float(support) + 1.0, np.clip(e, 1e-8, None))
    if distribution not in {"hurdle_poisson", "hurdle_nb"} or mu is None:
        return np.full_like(e, np.nan, dtype=np.float64)
    p_c = np.clip(p.astype(np.float64), 1e-7, 1.0 - 1e-7)
    mu_c = np.clip(mu.astype(np.float64), 1e-7, None)
    if distribution == "hurdle_poisson":
        p0 = np.exp(-mu_c)
        base_cdf = gammaincc(float(support) + 1.0, mu_c)
    else:
        r = np.clip(disp.astype(np.float64), 1e-7, None)
        success = r / (r + mu_c)
        p0 = np.exp(r * np.log(success))
        base_cdf = betainc(r, float(support) + 1.0, success)
    if support == 0:
        return np.clip(1.0 - p_c, 0.0, 1.0)
    return np.clip((1.0 - p_c) + p_c * (base_cdf - p0) / np.maximum(1.0 - p0, 1e-8), 0.0, 1.0)


def _quantile(
    level: float,
    p: np.ndarray,
    e: np.ndarray,
    distribution: str,
    mu: np.ndarray | None,
    disp: np.ndarray | None,
) -> np.ndarray:
    if distribution == "deterministic":
        return e.astype(np.float64, copy=True)
    if distribution == "poisson":
        return poisson.ppf(level, np.clip(e.astype(np.float64), 1e-8, None))
    if distribution not in {"hurdle_poisson", "hurdle_nb"} or mu is None:
        return np.full(len(e), np.nan, dtype=np.float64)
    out = np.zeros(len(e), dtype=np.float64)
    for start in range(0, len(e), METRIC_CHUNK_SIZE):
        end = min(start + METRIC_CHUNK_SIZE, len(e))
        p_c = np.clip(p[start:end].astype(np.float64), 1e-7, 1.0 - 1e-7)
        mu_c = np.clip(mu[start:end].astype(np.float64), 1e-7, None)
        zero_mass = 1.0 - p_c
        sel = level > zero_mass
        vals = np.zeros(end - start, dtype=np.float64)
        if sel.any():
            cond_lvl = np.clip((level - zero_mass[sel]) / p_c[sel], 0.0, 1.0)
            if distribution == "hurdle_poisson":
                p0 = np.exp(-mu_c[sel])
                vals[sel] = poisson.ppf(np.clip(p0 + cond_lvl * (1.0 - p0), 1e-10, 1.0 - 1e-10), mu_c[sel])
            else:
                r = np.clip(disp[start:end][sel].astype(np.float64), 1e-7, None)
                success = r / (r + mu_c[sel])
                p0 = np.exp(r * np.log(success))
                vals[sel] = nbinom.ppf(np.clip(p0 + cond_lvl * (1.0 - p0), 1e-10, 1.0 - 1e-10), r, success)
        out[start:end] = vals
    return out


def _top_k_hotspot_metrics(
    probability: np.ndarray,
    expected: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for score_name, scores in (("occurrence", probability), ("expected_count", expected)):
        for frac in TOP_K_FRACTIONS:
            sel_cells, hits, pos_cells = 0, 0, 0
            sel_cnt, tot_cnt = 0.0, 0.0
            frame_hits, frame_covs = [], []
            for f_s, f_y, f_m, f_w in zip(scores, target, valid, weights):
                v_idx = np.flatnonzero(f_m.ravel())
                if v_idx.size == 0:
                    continue
                k = max(1, int(math.ceil(frac * v_idx.size)))
                ranked = np.argsort(-np.nan_to_num(f_s.ravel()[v_idx], nan=-np.inf), kind="stable")
                chosen = v_idx[ranked[:k]]
                truth = f_y.ravel() > 0.0
                fw = np.maximum(f_w.ravel(), 0.0)
                v_area = float(fw[v_idx].sum())
                h = int(truth[chosen].sum())
                sel_cells += k
                hits += h
                pos_cells += int(truth[v_idx].sum())
                sel_cnt += float(f_y.ravel()[chosen].sum())
                tot_cnt += float(f_y.ravel()[v_idx].sum())
                frame_hits.append(float(h > 0))
                frame_covs.append(float(fw[chosen].sum()) / v_area if v_area > 0.0 else float("nan"))
            prec = hits / sel_cells if sel_cells > 0 else float("nan")
            rec = hits / pos_cells if pos_cells > 0 else float("nan")
            f1 = 2.0 * prec * rec / (prec + rec) if math.isfinite(prec) and math.isfinite(rec) and (prec + rec) > 0 else float("nan")
            area_cov = float(np.nanmean(frame_covs)) if frame_covs else float("nan")
            prefix = f"top_{int(round(frac * 100))}pct_{score_name}"
            out.update({
                f"{prefix}_precision": prec,
                f"{prefix}_recall": rec,
                f"{prefix}_f1": f1,
                f"{prefix}_pai": rec / area_cov if math.isfinite(rec) and area_cov > 0 else float("nan"),
                f"{prefix}_hit_rate": float(np.mean(frame_hits)) if frame_hits else float("nan"),
                f"{prefix}_area_coverage": area_cov,
                f"{prefix}_count_capture": sel_cnt / tot_cnt if tot_cnt > 0 else float("nan"),
                f"{prefix}_selected_cell_count": float(sel_cells),
                f"{prefix}_positive_cell_count": float(pos_cells),
                f"{prefix}_valid_frame_count": float(len(frame_hits)),
            })
    return out


def evaluate_forecast(
    probability: np.ndarray,
    expected_count: np.ndarray,
    target_count: np.ndarray,
    mask: np.ndarray,
    *,
    threshold: float = 0.5,
    analysis_weight: np.ndarray | None = None,
    distribution: str = "hurdle_nb",
    distribution_mean: np.ndarray | None = None,
    dispersion: np.ndarray | None = None,
    include_spatial: bool = True,
) -> tuple[dict[str, float], pd.DataFrame]:
    """计算二分类、校准、分布与热点指标。PR-AUC 采用同分分组 AP。"""
    shape = target_count.shape
    valid = _broadcast_spatial(np.asarray(mask, dtype=bool), shape, "mask").astype(bool)
    p = np.asarray(probability, dtype=np.float64)[valid]
    e = np.asarray(expected_count, dtype=np.float64)[valid]
    y = np.asarray(target_count, dtype=np.float64)[valid]
    weights = None if analysis_weight is None else _broadcast_spatial(analysis_weight, shape, "analysis_weight").astype(np.float64)[valid]
    mean = None if distribution_mean is None else np.asarray(distribution_mean, dtype=np.float64)[valid]
    disp = None if dispersion is None else np.asarray(dispersion, dtype=np.float64)[valid]
    observed = (y > 0).astype(np.float64)

    precision, recall, f1 = classification_scores(p, observed, threshold)
    p05, r05, f105 = classification_scores(p, observed, 0.5)
    pr_auc = average_precision_grouped(p, observed)

    # CRPS
    if distribution == "deterministic":
        crps_vals = np.abs(e - y)
    else:
        support_max = max(32, (int(np.nanmax(y)) if y.size else 0) + 16)
        crps_vals = np.zeros(len(y), dtype=np.float64)
        for s0 in range(0, len(y), METRIC_CHUNK_SIZE):
            s1 = min(s0 + METRIC_CHUNK_SIZE, len(y))
            acc = np.zeros(s1 - s0, dtype=np.float64)
            for k in range(support_max + 1):
                cdf = _cdf_at(k, p[s0:s1], e[s0:s1], distribution, None if mean is None else mean[s0:s1], None if disp is None else disp[s0:s1])
                acc += (cdf - (y[s0:s1] <= k)) ** 2
            crps_vals[s0:s1] = acc

    # ECE
    edges = np.linspace(0.0, 1.0, 11)
    ece_sum = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        sel = (p >= left) & ((p < right) if right < 1.0 else (p <= right))
        if sel.any():
            ece_sum += float(sel.sum()) * abs(float(p[sel].mean()) - float(observed[sel].mean()))
    ece = ece_sum / max(len(p), 1)

    nll_arr = _distribution_nll_array(p, e, y, distribution, mean, disp)
    nll_val = float(_weighted_mean(nll_arr)) if nll_arr is not None else float("nan")
    nll_note = (
        "deterministic_baseline_no_probability_distribution"
        if nll_arr is None
        else "hurdle_nb_weighted_mean"
    )

    # WIS and coverages
    median = _quantile(0.5, p, e, distribution, mean, disp)
    wis_score = 0.5 * np.abs(y - median)
    cov_out: dict[str, float] = {}
    for cov in INTERVAL_COVERAGES:
        alpha = 1.0 - cov
        lo = _quantile(alpha / 2.0, p, e, distribution, mean, disp)
        hi = _quantile(1.0 - alpha / 2.0, p, e, distribution, mean, disp)
        iscore = (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)
        wis_score += (alpha / 2.0) * iscore
        lbl = int(round(cov * 100))
        cov_out[f"interval_coverage_{lbl}"] = float(np.mean((y >= lo) & (y <= hi)))
        cov_out[f"interval_width_{lbl}"] = float(np.mean(hi - lo))
    cov_out["wis"] = float(np.mean(wis_score) / (len(INTERVAL_COVERAGES) + 0.5))

    result: dict[str, float | str | None] = {
        "metrics_version": METRICS_VERSION,
        "distribution": distribution,
        "decision_threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "precision@0.5": p05,
        "recall@0.5": r05,
        "f1@0.5": f105,
        "pr_auc": pr_auc,
        "pr_auc_definition": "average_precision_grouped_ties: sum_k (group_positive_fraction * cumulative_precision_at_unique_score_k), order-independent",
        "brier_score": float(np.mean((p - observed) ** 2)),
        "brier": float(np.mean((p - observed) ** 2)),
        "expected_calibration_error": float(ece),
        "calibration_ece": float(ece),
        "nll": nll_val,
        "negative_log_likelihood": nll_val,
        "nll_defined": nll_arr is not None,
        "nll_note": nll_note,
        "crps": float(np.mean(crps_vals)) if len(crps_vals) else 0.0,
        "count_mae": float(np.mean(np.abs(e - y))),
        "count_rmse": float(np.sqrt(np.mean((e - y) ** 2))),
        "poisson_deviance": float(_weighted_mean(2.0 * (y * np.where(y > 0, np.log(np.maximum(y, 1e-12) / np.maximum(e, 1e-7)), 0.0) - (y - e)), weights)),
        "positive_rate": float(observed.mean()),
        "positive_count": float(observed.sum()),
        "valid_cell_count": float(observed.size),
        **cov_out,
    }
    result["interval_coverage"] = result["interval_coverage_90"]

    if mean is not None and disp is not None:
        r = np.maximum(disp, 1e-7)
        nb_dev = 2.0 * (y * np.where(y > 0, np.log(np.maximum(y, 1e-12) / np.maximum(e, 1e-7)), 0.0) - (y + r) * np.log(np.maximum(y + r, 1e-12) / np.maximum(e + r, 1e-7)))
        result["negative_binomial_deviance"] = float(_weighted_mean(nb_dev, weights))
    else:
        result["negative_binomial_deviance"] = float("nan")

    if weights is not None:
        wp, wr, wf1 = classification_scores(p, observed, threshold, weights)
        result.update({
            "area_weighted_precision": wp,
            "area_weighted_recall": wr,
            "area_weighted_f1": wf1,
            "area_weighted_nll": float(_weighted_mean(nll_arr, weights)) if nll_arr is not None else float("nan"),
            "area_weighted_crps": float(_weighted_mean(crps_vals, weights)),
            "area_weighted_brier": float(_weighted_mean((p - observed) ** 2, weights)),
            "area_weighted_brier_score": float(_weighted_mean((p - observed) ** 2, weights)),
            "area_weighted_count_mae": float(_weighted_mean(np.abs(e - y), weights)),
            "area_weighted_count_rmse": float(np.sqrt(_weighted_mean((e - y) ** 2, weights))),
            "area_weight_sum": float(weights.sum()),
        })

    if include_spatial:
        sp_p = np.where(valid, probability, 0.0)
        sp_e = np.where(valid, expected_count, 0.0)
        sp_y = np.where(valid, target_count, 0.0)
        sp_w = np.ones_like(sp_y, dtype=np.float64) if analysis_weight is None else _broadcast_spatial(analysis_weight, shape, "analysis_weight").astype(np.float64)
        result.update(_top_k_hotspot_metrics(sp_p, sp_e, sp_y, valid, sp_w))
        nn1 = nearest_neighbor_metrics(sp_y > 0, sp_p, threshold=threshold, radius=1)
        result.update({f"nearest_neighbor_{k.replace('nn_', '', 1)}": float(v) for k, v in nn1.items()})
        for metres, rad in ((500, max(1, int(round(500.0 / CELL_SIZE_METRES)))), (1000, max(1, int(round(1000.0 / CELL_SIZE_METRES))))):
            sp = nearest_neighbor_metrics(sp_y > 0, sp_p, threshold=threshold, radius=rad)
            result[f"tolerance_{metres}m_precision"] = float(sp["nn_precision"])
            result[f"tolerance_{metres}m_recall"] = float(sp["nn_recall"])
            result[f"tolerance_{metres}m_f1"] = float(sp["nn_f1"])
            result[f"tolerance_{metres}m_hit_rate"] = float(sp["nn_recall"])

    calibration = calibration_table(probability, target_count > 0, mask)
    return result, calibration
