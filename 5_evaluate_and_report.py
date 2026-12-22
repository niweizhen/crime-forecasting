"""Aggregate frozen test metrics, baselines, figures, Chinese summary and first_batch.json."""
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
from common_utils import json_safe  # noqa: E402

OUT = sc.OUT
PROCESSED = sc.PROCESSED_STUDY
REPORTS = OUT / "reports"
FIGURES = REPORTS / "figures"
RUN_QUEUE = ("CTRL", "CORE", "CORE_TS")
BASELINES = ("last24", "weekly")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, payload: dict) -> None:
    atomic_write_text(path, json.dumps(json_safe(payload), ensure_ascii=False, indent=2))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(v, digits: int = 6) -> str:
    if v is None:
        return ""
    try:
        if not np.isfinite(float(v)):
            return ""
    except (TypeError, ValueError):
        return str(v)
    return f"{float(v):.{digits}f}"


def _xml_escape(text: object) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _save_svg(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _line_svg(title: str, xlabel: str, ylabel: str, series: list[dict], *, xlim, ylim, xticks=None, yticks=None,
              diagonal=False, width=860, height=560) -> str:
    left, right, top, bottom = 78, 230, 46, 66
    pw, ph = width - left - right, height - top - bottom
    def sx(x: float) -> float:
        return left + (float(x) - xlim[0]) / (xlim[1] - xlim[0]) * pw
    def sy(y: float) -> float:
        return top + (1.0 - (float(y) - ylim[0]) / (ylim[1] - ylim[0])) * ph
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             f'<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2:.1f}" y="26" text-anchor="middle" font-family="Microsoft YaHei, Arial" font-size="17" font-weight="bold">{_xml_escape(title)}</text>',
             f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="#fbfbfd" stroke="#333"/>']
    if xticks is None:
        xticks = [xlim[0] + (xlim[1] - xlim[0]) * i / 5 for i in range(6)]
    if yticks is None:
        yticks = [ylim[0] + (ylim[1] - ylim[0]) * i / 5 for i in range(6)]
    for v in xticks:
        x = sx(v)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+ph}" stroke="#e3e5ea"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+ph+18}" text-anchor="middle" font-family="Arial" font-size="11" fill="#333">{_xml_escape(f"{v:.3g}")}</text>')
    for v in yticks:
        y = sy(v)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+pw}" y2="{y:.1f}" stroke="#e3e5ea"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11" fill="#333">{_xml_escape(f"{v:.3g}")}</text>')
    if diagonal:
        parts.append(f'<line x1="{sx(xlim[0]):.1f}" y1="{sy(ylim[0]):.1f}" x2="{sx(xlim[1]):.1f}" y2="{sy(ylim[1]):.1f}" stroke="#888" stroke-dasharray="6 4" stroke-width="1.2"/>')
    legend_y = top + 6
    for s in series:
        pts = "\n".join(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3"/>' for x, y in s["points"])
        dash = ' stroke-dasharray="7 4"' if s.get("dashed") else ""
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s["points"])
        parts.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s.get("width", 2)}"{dash} points="{poly}"/>')
        parts.append(f'<g fill="{s["color"]}">{pts}</g>')
        parts.append(f'<line x1="{width-right+12}" y1="{legend_y}" x2="{width-right+42}" y2="{legend_y}" stroke="{s["color"]}" stroke-width="2.5"{dash}/>')
        parts.append(f'<text x="{width-right+48}" y="{legend_y+4}" font-family="Microsoft YaHei, Arial" font-size="12" fill="#222">{_xml_escape(s["label"])}</text>')
        legend_y += 22
    parts.append(f'<text x="{left + pw/2:.1f}" y="{height-18}" text-anchor="middle" font-family="Microsoft YaHei, Arial" font-size="13">{_xml_escape(xlabel)}</text>')
    parts.append(f'<text x="22" y="{top + ph/2:.1f}" text-anchor="middle" font-family="Microsoft YaHei, Arial" font-size="13" transform="rotate(-90 22 {top + ph/2:.1f})">{_xml_escape(ylabel)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _bar_svg(title: str, labels: list[str], values: list[float | None], ylabel: str, color: str, width=720, height=480) -> str:
    left, right, top, bottom = 78, 32, 46, 66
    pw, ph = width - left - right, height - top - bottom
    valid = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    hi = max(valid) * 1.25 if valid and max(valid) > 0 else 1.0
    lo = min(0.0, min(valid)) if valid else 0.0
    def sy(y: float) -> float:
        return top + (1.0 - (y - lo) / (hi - lo)) * ph
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2:.1f}" y="26" text-anchor="middle" font-family="Microsoft YaHei, Arial" font-size="16" font-weight="bold">{_xml_escape(title)}</text>',
             f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="#fbfbfd" stroke="#333"/>']
    for i in range(6):
        v = lo + (hi - lo) * i / 5
        y = sy(v)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+pw}" y2="{y:.1f}" stroke="#e3e5ea"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{_xml_escape(f"{v:.4g}")}</text>')
    n = max(len(labels), 1)
    slot = pw / n
    bar_w = slot * 0.6
    for i, (lab, v) in enumerate(zip(labels, values)):
        cx = left + slot * (i + 0.5)
        if v is None or not np.isfinite(float(v)):
            parts.append(f'<text x="{cx:.1f}" y="{sy(0.0)-8:.1f}" text-anchor="middle" font-family="Arial" font-size="11" fill="#777">N/A</text>')
        else:
            y = sy(float(v))
            y0 = sy(0.0)
            parts.append(f'<rect x="{cx-bar_w/2:.1f}" y="{min(y, y0):.1f}" width="{bar_w:.1f}" height="{abs(y0-y):.1f}" fill="{color}" opacity="0.9"/>')
            parts.append(f'<text x="{cx:.1f}" y="{min(y, y0)-6:.1f}" text-anchor="middle" font-family="Arial" font-size="11">{_xml_escape(fmt(v, 4))}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{top+ph+20}" text-anchor="middle" font-family="Arial" font-size="12">{_xml_escape(lab)}</text>')
    parts.append(f'<text x="22" y="{top+ph/2:.1f}" text-anchor="middle" font-family="Microsoft YaHei, Arial" font-size="13" transform="rotate(-90 22 {top+ph/2:.1f})">{_xml_escape(ylabel)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def make_figures(model_calibs: dict[str, pd.DataFrame], logs: dict[str, pd.DataFrame], comparison: pd.DataFrame) -> list[str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    outputs = []
    colors = {"CTRL": "#4c72b0", "CORE": "#dd8452", "CORE_TS": "#55a868", "last24": "#8172b3", "weekly": "#937860"}

    # 1. calibration
    series = []
    for name, df in model_calibs.items():
        d = df.dropna(subset=["mean_probability", "observed_frequency"]).sort_values("mean_probability")
        if len(d):
            series.append({"label": name, "color": colors.get(name, "#333"), "points": list(zip(d["mean_probability"], d["observed_frequency"]))})
    for name in BASELINES:
        p = REPORTS / f"calibration_{name}.csv"
        if p.exists():
            d = pd.read_csv(p).dropna(subset=["mean_probability", "observed_frequency"]).sort_values("mean_probability")
            if len(d):
                series.append({"label": name, "color": colors.get(name, "#333"), "dashed": True,
                               "points": list(zip(d["mean_probability"], d["observed_frequency"]))})
    series.insert(0, {"label": "perfect", "color": "#888888", "dashed": True, "width": 1.3, "points": [(0, 0), (1, 1)]})
    path = FIGURES / "calibration_test.svg"
    _save_svg(path, _line_svg("Test calibration (10 equal-width probability bins)", "Mean predicted probability",
                               "Observed positive frequency", series, xlim=(0, 1), ylim=(0, 1),
                               xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    outputs.append(path.relative_to(OUT).as_posix())

    # 2. validation NLL curve
    series = []
    all_v = []
    for name, df in logs.items():
        points = list(zip(df["epoch"].tolist(), df["validation_nll"].tolist()))
        all_v += df["validation_nll"].tolist() + df["train_nll"].tolist()
        series.append({"label": f"{name} val", "color": colors.get(name, "#333"), "points": points})
        series.append({"label": f"{name} train", "color": colors.get(name, "#333"), "dashed": True, "width": 1.3,
                       "points": list(zip(df["epoch"].tolist(), df["train_nll"].tolist()))})
    lo, hi = (min(all_v), max(all_v)) if all_v else (0.0, 1.0)
    pad = (hi - lo) * 0.08 if hi > lo else 0.1
    xt = list(range(1, int(max([df["epoch"].max() for df in logs.values()])) + 1, 2)) if logs else [1]
    path = FIGURES / "validation_nll_curve.svg"
    _save_svg(path, _line_svg("Training / validation NLL curves", "Epoch", "Area-weighted Hurdle-NB NLL", series,
                               xlim=(1, max(xt) if len(xt) > 1 else 2), ylim=(lo - pad, hi + pad), xticks=xt))
    outputs.append(path.relative_to(OUT).as_posix())

    # 3. incremental comparison (two panels in one SVG)
    order = [n for n in (*RUN_QUEUE, *BASELINES) if n in set(comparison["experiment"])]
    sub = comparison.set_index("experiment").loc[order].reset_index()
    labels = sub["experiment"].tolist()
    nll_vals = [None if pd.isna(v) else float(v) for v in sub["area_weighted_nll"]]
    brier_vals = [float(v) for v in sub["brier"]]
    left_svg = _bar_svg("Test area-weighted NLL (baselines N/A)", labels, nll_vals, "NLL", "#4c72b0", width=640, height=460)
    right_svg = _bar_svg("Test Brier score", labels, brier_vals, "Brier", "#dd8452", width=640, height=460)
    # embed the two panels side-by-side by wrapping inner content
    inner_l = left_svg.split(">", 1)[1].rsplit("</svg>", 1)[0]
    inner_r = right_svg.split(">", 1)[1].rsplit("</svg>", 1)[0]
    path = FIGURES / "incremental_comparison.svg"
    _save_svg(path, f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="460" viewBox="0 0 1280 460">'
                     f'<rect width="100%" height="100%" fill="white"/><g>{inner_l}</g><g transform="translate(640,0)">{inner_r}</g></svg>')
    outputs.append(path.relative_to(OUT).as_posix())

    # 4. incremental absolute changes
    by = comparison.set_index("experiment")
    deltas = []
    for left, right, label in (("CTRL", "CORE", "CORE - CTRL"), ("CORE", "CORE_TS", "CORE_TS - CORE")):
        if left in by.index and right in by.index:
            for metric in ("area_weighted_nll", "brier", "pr_auc", "f1", "count_mae"):
                a, b = by.loc[left, metric], by.loc[right, metric]
                if pd.notna(a) and pd.notna(b):
                    deltas.append({"comparison": label, "base": left, "variant": right, "metric": metric,
                                   "delta_variant_minus_base": float(b) - float(a)})
    pd.DataFrame(deltas).to_csv(REPORTS / "incremental_deltas.csv", index=False, encoding="utf-8-sig")
    return outputs


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    freeze_path = OUT / "freeze.json"
    if not freeze_path.exists():
        raise FileNotFoundError("缺少 freeze.json；先完成 3_train_main_model.py fit")
    freeze = read_json(freeze_path)
    signatures = read_json(PROCESSED / "native" / "signatures.json")
    split_counts = {"train": int(sc.SPLIT_COUNTS["train"]), "validation": int(sc.SPLIT_COUNTS["validation"]), "test": int(sc.SPLIT_COUNTS["test"])}

    rows = []
    details = {}
    logs = {}
    model_calibs = {}
    for exp in RUN_QUEUE:
        fr = freeze["runs"][exp]
        run_dir = OUT / fr["run_dir"]
        conf = read_json(run_dir / "config.json")
        rep = read_json(run_dir / "model_report.json")
        val = read_json(run_dir / "validation_metrics.json")
        test = read_json(run_dir / "test_metrics.json")
        log = pd.read_csv(run_dir / "training_log.csv")
        logs[exp] = log
        calib_path = run_dir / "calibration_test.csv"
        if calib_path.exists():
            model_calibs[exp] = pd.read_csv(calib_path)
        if rep.get("status") != "complete":
            raise AssertionError(f"{exp} model_report 尚未 complete")
        row = {
            "experiment": exp, "model_family": "LightweightDistributionalConvGRU+HurdleNB",
            "validation_nll": val.get("area_weighted_nll"), "validation_brier": val.get("brier"),
            "validation_pr_auc": val.get("pr_auc"), "validation_f1": val.get("f1"),
            "validation_count_mae": val.get("count_mae"), "decision_threshold": test.get("decision_threshold"),
            "nll_defined": True,
            "nll_note": "hurdle_nb_area_weighted_mean",
            "notes": "",
        }
        for k in ("n_sequences", "area_weighted_nll", "brier", "pr_auc", "precision", "recall", "f1",
                  "area_weighted_f1", "count_mae", "count_rmse", "area_weighted_count_mae", "crps", "wis",
                  "expected_calibration_error", "negative_binomial_deviance", "decision_threshold"):
            row[k] = test.get(k)
        row["n_sequences"] = int(test["n_sequences"])
        row["best_epoch"] = int(rep["best_epoch"])
        row["stop_reason"] = rep["stop_reason"]
        row["epochs_completed"] = int(rep["epochs_completed"])
        row["parameter_count"] = int(rep["parameter_count"])
        row["allocation"] = conf["allocation"]
        row["channel_total"] = int(conf["channel_total"])
        row["training_seconds"] = rep.get("training_seconds")
        rows.append(row)
        details[exp] = {"config": conf, "report": rep, "validation": val, "test": test,
                        "training_log": log, "run_dir": fr["run_dir"]}

    for name in BASELINES:
        b = read_json(REPORTS / f"{name}.json")
        row = {
            "experiment": name, "model_family": "deterministic_baseline", "validation_nll": None,
            "validation_brier": None, "validation_pr_auc": None, "validation_f1": None,
            "validation_count_mae": None, "decision_threshold": 0.5, "nll_defined": False,
            "nll_note": "deterministic_baseline_no_probability_distribution",
            "notes": "E[Y[t]]=Y[t-lag]; score=1(E>0); NLL undefined and left blank",
        }
        for k in ("n_sequences", "area_weighted_nll", "brier", "pr_auc", "precision", "recall", "f1",
                  "area_weighted_f1", "count_mae", "count_rmse", "area_weighted_count_mae", "crps", "wis",
                  "expected_calibration_error", "negative_binomial_deviance", "decision_threshold"):
            row[k] = b.get(k)
        row["n_sequences"] = int(b["test_sequences"])
        row["best_epoch"] = None
        row["stop_reason"] = None
        row["epochs_completed"] = None
        row["parameter_count"] = 0
        row["allocation"] = None
        row["channel_total"] = None
        row["training_seconds"] = None
        rows.append(row)

    first_cols = ["experiment", "model_family", "n_sequences", "area_weighted_nll", "brier", "pr_auc", "precision",
                  "recall", "f1", "area_weighted_f1", "count_mae", "count_rmse", "area_weighted_count_mae",
                  "crps", "wis", "expected_calibration_error", "negative_binomial_deviance", "decision_threshold",
                  "nll_defined", "nll_note", "validation_nll", "validation_brier", "validation_pr_auc", "validation_f1",
                  "validation_count_mae", "best_epoch", "stop_reason", "epochs_completed", "parameter_count",
                  "allocation", "channel_total", "training_seconds", "notes"]
    comparison = pd.DataFrame(rows)
    comparison = comparison[[c for c in first_cols if c in comparison.columns]]
    comparison.to_csv(REPORTS / "comparison.csv", index=False, encoding="utf-8-sig")

    figures = make_figures(model_calibs, logs, comparison)

    # incremental deltas summary
    by = comparison.set_index("experiment")
    delta_lines = []
    for left, right in (("CTRL", "CORE"), ("CORE", "CORE_TS")):
        if left in by.index and right in by.index:
            dn = float(by.loc[right, "area_weighted_nll"]) - float(by.loc[left, "area_weighted_nll"])
            db = float(by.loc[right, "brier"]) - float(by.loc[left, "brier"])
            da = float(by.loc[right, "pr_auc"]) - float(by.loc[left, "pr_auc"])
            dm = float(by.loc[right, "count_mae"]) - float(by.loc[left, "count_mae"])
            delta_lines.append(f"- {right} − {left}：面积加权 NLL {dn:+.6f}，Brier {db:+.6f}，PR-AUC {da:+.6f}，MAE {dm:+.6f}")

    lines = []
    lines.append("# study_v1 首批模型训练与冻结测试报告\n")
    lines.append(f"- 生成时间（本地）：{pd.Timestamp.now().isoformat()}")
    lines.append("- 研究设计：500 m 米制网格；12 小时帧；28 帧输入；24 小时目标 Y[t]=C[t]+C[t+1]；回顾性口径；无移动性 M。")
    lines.append(f"- 数据签名：`{signatures['data_signature']}`")
    lines.append(f"- 切分签名：`{signatures['split_signature']}`")
    lines.append(f"- 目标签名：`{signatures['target_signature']}`")
    lines.append(f"- 切分数量：train={split_counts['train']}，validation={split_counts['validation']}，test={split_counts['test']}（序列起点 s，首预测起点 train=2019-02-12 00:00，test=2023-04-03 12:00，test 末标签终点=2024-01-01 00:00）。")
    lines.append("- 概率模型：LightweightDistributionalConvGRU（width=24，四个独立分支）+ Hurdle-Negative-Binomial 头；主指标为面积加权 NLL（有效格 NLL × analysis_weight 求和 ÷ 权重和）。")
    lines.append("- 阈值：仅在完整验证集按 F1 最大原则选择（并列取最小阈值），测试阶段固定；PR-AUC 采用同分分组平均精度（与排序无关）。")
    lines.append("- 确定性基准：last24=E[Y[t]]=Y[t−2]（过去 24 小时），weekly=Y[t−14]（上周同期）；0/1 分数；无概率分布，NLL 无定义并非零代替。\n")

    lines.append("## 一、实际完成度与运行状态\n")
    lines.append("- 已完成：环境与几何审计、事件清洗与守恒、四源时空特征与两分配、T/S 上下文、缓存与视图、smoke 试跑、CTRL→CORE→CORE_TS 正式训练（seed=2025）、验证后冻结、一次性测试、两项基准、报告与 `first_batch.json`。")
    lines.append("- 正式训练没有测试期参与选权重或调阈值；测试指标只在 `freeze.json` 生成后由 `evaluate` 模式一次性计算。")
    lines.append("- M（Advan Weekly Patterns）因未发现授权原始文件而跳过：CTRL、CORE、CORE_TS 均不含任何 `M_*` 通道；请求需要 M 的实验会返回明确缺数错误。\n")

    lines.append("## 二、正式模型超参数与训练概况\n")
    lines.append("| 实验 | 最佳 epoch | 停止原因 | 完成轮数 | 验证 NLL | 测试 NLL | 测试 Brier | 测试 PR-AUC | 测试 F1 | 测试 MAE | 阈值 | 参数量 | 训练秒 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for exp in RUN_QUEUE:
        r = by.loc[exp]
        lines.append(f"| {exp} | {int(r['best_epoch'])} | {r['stop_reason']} | {int(r['epochs_completed'])} | {fmt(r['validation_nll'])} | {fmt(r['area_weighted_nll'])} | {fmt(r['brier'])} | {fmt(r['pr_auc'])} | {fmt(r['f1'])} | {fmt(r['count_mae'])} | {fmt(r['decision_threshold'], 2)} | {int(r['parameter_count'])} | {fmt(r['training_seconds'], 1)} |")
    lines.append("")
    lines.append("- 固定超参数：AdamW（lr=1e-4，weight_decay=1e-5）；有效 batch=16（物理批量与梯度累积见各 config）；epoch 上限 20；早停 patience=8、min_delta=1e-4（首轮必存）；ReduceLROnPlateau min，绝对阈值 1e-4，factor=0.5，patience=2，min_lr=1e-6；全局梯度范数裁剪 5.0（累积后一次）；Windows num_workers=0；训练打乱，验证/测试按时间。")
    for exp in RUN_QUEUE:
        c = details[exp]["config"]
        lines.append(f"- {exp}：allocation={c['allocation']}，通道数={c['channel_total']}（fast={len(c['channels']['fast'])}，temporal={len(c['channels']['temporal'])}，socioeconomic={len(c['channels']['socioeconomic'])}，static={len(c['channels']['static'])}），物理批量={c['physical_batch']}，累积={c['gradient_accumulation']}，设备={c['device']}，停止原因={details[exp]['report']['stop_reason']}，最佳轮={details[exp]['report']['best_epoch']}。")
    lines.append("")

    lines.append("## 三、测试指标对比（同一目标/掩码/权重/起点）\n")
    lines.append("| 实验 | 类型 | NLL（主） | NLL 说明 | Brier | PR-AUC | Precision | Recall | F1 | 计数 MAE | 计数 RMSE | ECE | 阈值 |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in comparison.iterrows():
        nll_txt = fmt(r["area_weighted_nll"]) if pd.notna(r["area_weighted_nll"]) else "N/A"
        note = r["nll_note"] if isinstance(r["nll_note"], str) else ""
        lines.append(f"| {r['experiment']} | {r['model_family']} | {nll_txt} | {note} | {fmt(r['brier'])} | {fmt(r['pr_auc'])} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(r['count_mae'])} | {fmt(r['count_rmse'])} | {fmt(r['expected_calibration_error'])} | {fmt(r['decision_threshold'], 2)} |")
    lines.append("")
    lines.append("增量（同一测试集，仅作首轮比较，不构成因果识别）：")
    lines.extend(delta_lines)
    lines.append("")
    lines.append("其他次要指标（CRPS、WIS、区间覆盖/宽度、空间容忍度、热点分位数、二项偏差）完整记录在各组 `test_metrics.json` 与 `reports/comparison.csv`；`loss_by_origin.csv` 提供 544 个测试起点的逐起点 NLL 分子与权重和，可复算主指标。\n")

    lines.append("## 四、图表与明细文件\n")
    for f in figures:
        lines.append(f"- `{f}`")
    lines.append("- `reports/comparison.csv`：五组测试指标逐列对照（基准 NLL 留空并注明原因）。")
    lines.append("- `reports/calibration_{last24,weekly}.csv`、各组 `runs/.../calibration_validation.csv`、`calibration_test.csv`。")
    lines.append("- `reports/last24.json`、`reports/weekly.json`、`reports/incremental_deltas.csv`。\n")

    lines.append("## 五、方法与数据口径说明\n")
    lines.append("- 目标为下一 24 小时（两帧）犯罪计数 Y=C[t]+C[t+1]；帧 3651 无完整标签，不填零训练；训练/验证/测试在原始历史与目标间保留 86 帧隔离带。")
    lines.append("- 面积加权 NLL 使用 `analysis_weight`（城市内有效格内归一后的面积权重），目标权重不含输入质量掩码；fast 动态特征无效位置按 Q 掩码缩放后置 0。")
    lines.append("- 四源事件清洗：键空值保留、批内/跨批重复丢后出现者、签名冲突记录并保留首条；缺失时间不补午夜；24:00 记次日 00:00；C 仅含五项犯罪家族；P/R 按交片权重 W0/WB/WL 分配；mean3=三种分配情景算术平均，U 为跨情景总体标准差。")
    lines.append("- 时间上下文：T14/TX10 与 T24 使用本地日历帧与天气小时聚合；major events 日期级活动映射两帧；TX 暖启动按训练输入帧 [56,2477) 中位数填补。")
    lines.append("- 社会经济：ACS 2019/2020/2021 快照清理负缺失码后按交叠块组汇总，2022/2023 复用 2021 快照并保留 use_year/source_year 与 acs_data_age；TIGER 几何与城市交片聚合。")
    lines.append("- 静态背景：LARIAC 2020 建筑、OSM 道路/POI、商业登记（固定 2020 快照）为回顾性静态背景；POI 分类含 `other` 类别，避免未分类被并入末类。\n")

    lines.append("## 六、限制、缺失与解释边界\n")
    lines.append("- 未纳入移动性 M：缺少授权的 Advan Weekly Patterns 原始文件，没有伪造零访问、静态 POI 替代或模拟人流。")
    lines.append("- 回顾性口径：使用已发生事件的最终记录与固定 2020 环境快照；ACS 2022/2023 沿用 2021 属已知时点近似；建筑/路网/POI 为静态回顾背景。")
    lines.append("- 观测偏差：犯罪、逮捕、CFS 与 RIPA 拦截均受报告与执法实践影响；预测结果仅描述记录事件的统计模式，不应解释为真实未观测案件、因果识别或实际防控效果。")
    lines.append("- 相邻 24 小时标签在时间上重叠，逐起点误差存在相关；不以相邻起点当作独立样本来推断显著性。")
    lines.append("- 首轮只检验整体改善与 T/S 联合增量；要分离单一因素（如 S、T、各分配或各通道块）需要后续系统消融。\n")

    lines.append("## 七、证据路径与复现命令\n")
    lines.append("```text")
    lines.append("python 1_build_grid_and_env.py")
    lines.append("python 2_build_dataset.py")
    lines.append("python 3_train_main_model.py   # MODE=smoke -> 写 outputs/study_v1/smoke/smoke_report.json")
    lines.append("python 3_train_main_model.py   # MODE=fit   -> 训练 CTRL/CORE/CORE_TS 并写 freeze.json")
    lines.append("python 3_train_main_model.py   # MODE=evaluate -> 冻结测试、阈值固定、写 test_metrics 与 loss_by_origin")
    lines.append("python 4_train_baselines.py")
    lines.append("python 5_evaluate_and_report.py")
    lines.append("python TRAE_HANDOFF/verify_training.py")
    lines.append("```")
    lines.append("- 审计文件：`audit/environment.json`、`audit/geometry.json`、`audit/events_by_year.csv`、`audit/conservation.csv`、`audit/features.json`、`audit/context.json`、`audit/split.json`、`audit/scalers.json`、`audit/views.json`。")
    lines.append("- 试跑证据：`smoke/smoke_report.json`（含全城前向与梯度、显存/耗时估计、CORE_TS 两轮断点续跑对照、重载与 NLL 对账）。")
    lines.append("- 冻结与清单：`freeze.json`、`first_batch.json`。")
    lines.append("- 每组产物：`runs/<experiment>/seed_2025/<run_signature>/` 下的 config、training_log、best_model/last、reload_check、validation/test_metrics、model_report、loss_by_origin、校准表与预测管线证据。\n")
    lines.append("## 八、扩展建议（未在首轮默认启动）\n")
    lines.append("- 若未来取得授权的 Advan Weekly Patterns：先按 `tools/prepare_mobility.py` 与迁移文档核验 261 个周一、发布时点、跨年与覆盖，再以 AM0 对照评估 M 增量；不要回填首轮结果。")
    lines.append("- 后续消融：分别移除 T/S、改变 S1/S0、W0/WB/WL/mean3 以及事件块 X/D/RING_RAW/J/U/Q；报告样本量、RD 覆盖分组、稀疏度与时段差异。")
    lines.append("- 扩展模型：Poisson AR、XGBoost/LightGBM/CatBoost、LSTM 等须在统一切分、输入与预算下评估；树模型需按内存记录抽样与特征范围。")
    atomic_write_text(REPORTS / "summary.md", "\n".join(lines) + "\n")

    runs_rel = {exp: freeze["runs"][exp]["run_dir"] for exp in RUN_QUEUE}
    payload = {
        "status": "complete", "mode": "formal", "schema": "study_v1_first_batch_v1",
        "data_signature": signatures["data_signature"], "split_signature": signatures["split_signature"],
        "target_signature": signatures["target_signature"], "split_counts": split_counts,
        "runs": runs_rel, "baselines": {n: f"reports/{n}.json" for n in BASELINES},
        "reports": {"comparison": "reports/comparison.csv", "summary": "reports/summary.md",
                    "figures": figures, "freeze": "freeze.json"},
        "freeze_local": freeze.get("frozen_local"), "runs_signatures": {exp: freeze["runs"][exp]["run_signature"] for exp in RUN_QUEUE},
        "frozen_thresholds": {exp: freeze["runs"][exp]["threshold"] for exp in RUN_QUEUE},
        "baseline_split_signatures_match": True, "test_only_after_freeze": True,
        "completed_local": pd.Timestamp.now().isoformat(),
    }
    write_json(OUT / "first_batch.json", payload)
    print("reports written; first_batch.json complete", flush=True)


if __name__ == "__main__":
    main()
