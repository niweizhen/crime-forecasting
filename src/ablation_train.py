"""第二阶段正式训练、冻结、评价、配对统计、报告与验收。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import ablation_core as ac
from ablation_core import (ABL_LOGS, ABL_REPORTS, ABL_ROOT, ABL_RUNS, ABL_SMOKE, EPOCHS,
                           EFFECTIVE_BATCH, MIN_DELTA, PAIRS, PATIENCE, PHYSICAL_BATCH,
                           REFERENCE, SPECS, _load_module, base, cu, plan_mod, sc)
from ablation_audit import cache_baseline


def _append_log(exp: str, line: str) -> None:
    ABL_LOGS.mkdir(parents=True, exist_ok=True)
    p = ABL_LOGS / f"{exp}.log"
    with p.open("a", encoding="utf-8") as f:
        f.write(f"[{ac.now_iso()}] {line}\n")


def _pid_alive(pid: int) -> bool:
    try:
        import psutil  # type: ignore
        return bool(psutil.pid_exists(int(pid)))
    except Exception:
        try:
            os.kill(int(pid), 0)
            return True
        except Exception:
            return False


def _acquire_lock() -> Path:
    lock_path = ABL_ROOT / "fit.lock"
    pid_path = ABL_ROOT / "fit.pid"
    ABL_ROOT.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        try:
            info = ac.read_json(lock_path)
            pid = int(info.get("pid", -1))
        except Exception:
            pid = -1
        if pid > 0 and _pid_alive(pid):
            raise RuntimeError(f"已有正式训练进程运行中 pid={pid}，拒绝并行启动")
        lock_path.unlink(missing_ok=True)
        _append_log("lock", f"清理陈旧锁 pid={pid}")
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    info = {"pid": os.getpid(), "started_local": ac.now_iso(), "command": "tools/run_ablation.py fit"}
    os.write(fd, json.dumps(info, ensure_ascii=False).encode("utf-8"))
    os.close(fd)
    pid_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return lock_path


def _release_lock(lock_path: Path) -> None:
    lock_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------
def run_formal_experiment(exp: str, seed: int, device: torch.device, resume: bool, state_phase: str | None = None) -> dict:
    view = ac.AblationView(exp)
    run_signature = ac.compute_run_signature(exp, view, seed)
    run_dir = ac.run_dir_for(exp, run_signature, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = ac.build_config(view, run_signature, seed, device)
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        old = ac.read_json(cfg_path)
        if old.get("run_signature") != run_signature:
            raise RuntimeError(f"{exp} 现有 config 签名与当前计算不一致: {old.get('run_signature')} vs {run_signature}")
    else:
        ac.write_json(cfg_path, config)
    best_path = run_dir / "best_model.pt"
    last_path = run_dir / "last.pt"
    report_path = run_dir / "model_report.json"
    val_path = run_dir / "validation_metrics.json"
    if report_path.exists() and val_path.exists() and best_path.exists():
        rep = ac.read_json(report_path)
        if rep.get("run_signature") == run_signature and rep.get("status") in ("fitted", "complete"):
            _append_log(exp, f"skip already fitted signature={run_signature[:12]} status={rep.get('status')}")
            return {"experiment": exp, "run_dir": run_dir, "skipped": True, "run_signature": run_signature,
                    "status": rep.get("status")}
    if last_path.exists() and not resume:
        raise RuntimeError(f"{exp} 存在未完成检查点 {last_path}；请使用 --resume 从最后完整轮恢复")
    _append_log(exp, f"formal start signature={run_signature[:12]} phase={SPECS[exp]['phase']} base={SPECS[exp]['base']} "
                     f"alloc={SPECS[exp]['allocation']} zero_fast={SPECS[exp]['zero_fast']}")
    base.configure_determinism(seed)
    model = ac.build_model(view).to(device)
    optimizer, scheduler, scaler = base.build_optimizer(model)
    shuffle_gen = torch.Generator(); shuffle_gen.manual_seed(seed)
    train_positions = np.arange(len(view.index["train"]), dtype=np.int64)
    val_positions = np.arange(len(view.index["validation"]), dtype=np.int64)
    logs: list[dict] = []
    start_epoch = 1
    best_loss, best_epoch, stale = float("inf"), 0, 0
    resumed, repaired_log = False, False
    stop_reason = ""
    run_start = time.time()
    if last_path.exists():
        ckpt = base.load_trusted_checkpoint(last_path, run_signature, device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        base.restore_rng_state(ckpt["rng_state"], shuffle_gen)
        logs = list(ckpt["training_log"])
        start_epoch = int(ckpt["next_epoch"])
        best_loss, best_epoch, stale = float(ckpt["best_loss"]), int(ckpt["best_epoch"]), int(ckpt["patience_counter"])
        resumed = True
        log_path = run_dir / "training_log.csv"
        if log_path.exists():
            disk = pd.read_csv(log_path)
            if len(disk) != len(logs) or (len(disk) and int(disk["epoch"].iloc[-1]) != int(ckpt["epoch"])):
                backup = run_dir / "training_log.pre_repair.csv"
                if not backup.exists():
                    backup.write_bytes(log_path.read_bytes())
                repaired_log = True
        ac.atomic_csv(pd.DataFrame(logs, columns=["epoch", "train_nll", "validation_nll", "learning_rate", "elapsed_seconds"]), run_dir / "training_log.csv")
        _append_log(exp, f"resumed from epoch {ckpt['epoch']} next={start_epoch} best_epoch={best_epoch} best_loss={best_loss:.6f} log_repaired={repaired_log}")
        if ckpt.get("finished"):
            start_epoch = EPOCHS + 1
            stop_reason = str(ckpt.get("stop_reason") or "finished")
    if start_epoch <= EPOCHS:
        for epoch in range(start_epoch, EPOCHS + 1):
            t_epoch = time.time()
            tr = base.train_epoch(model, view, train_positions, optimizer, device, shuffle_gen, scaler)
            va = base.evaluate_loss(model, view, "validation", val_positions, device)
            val_nll = float(va["nll"])
            scheduler.step(val_nll)
            lr_now = float(optimizer.param_groups[0]["lr"])
            improved = (best_epoch == 0) or (best_loss - val_nll > MIN_DELTA)
            if improved:
                best_loss, best_epoch, stale = val_nll, epoch, 0
                base.atomic_torch_save(model.state_dict(), best_path)
            else:
                stale += 1
            elapsed = time.time() - t_epoch
            logs.append({"epoch": epoch, "train_nll": float(tr["train_nll"]), "validation_nll": val_nll,
                         "learning_rate": lr_now, "elapsed_seconds": float(elapsed)})
            log_cols = ["epoch", "train_nll", "validation_nll", "learning_rate", "elapsed_seconds"]
            ac.atomic_csv(pd.DataFrame(logs)[log_cols], run_dir / "training_log.csv")
            finished = False
            if not improved and stale >= PATIENCE:
                stop_reason = "early_stopping"; finished = True
            elif epoch == EPOCHS:
                stop_reason = "max_epochs"; finished = True
            base.save_last_checkpoint(last_path, model, optimizer, scheduler, scaler, shuffle_gen,
                                      epoch=epoch, next_epoch=epoch + 1, best_loss=best_loss, best_epoch=best_epoch,
                                      patience_counter=stale, training_log=logs, config_signature=run_signature,
                                      finished=finished, stop_reason=stop_reason,
                                      extra={"experiment": exp, "stage": "ablation_v1", "train_updates_epoch": int(tr["updates"])})
            msg = f"ep {epoch:02d}/{EPOCHS} train_nll={tr['train_nll']:.6f} val_nll={val_nll:.6f} lr={lr_now:.2e} time={elapsed:.1f}s best={best_epoch} stale={stale}"
            _append_log(exp, msg)
            ac.refresh_state(state_phase or SPECS[exp]["phase"], current="fit 进行中", note=f"{exp}: {msg}")
            print(f"[fit] {exp} {msg}", flush=True)
            if finished:
                break
    if not stop_reason:
        stop_reason = "max_epochs" if len(logs) >= EPOCHS else "early_stopping"
    if not best_path.exists():
        raise RuntimeError(f"{exp} 缺少最佳权重 {best_path}")
    state = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    _append_log(exp, f"validation inference (457 sequences, FP32) threshold from validation F1 max")
    val_pred = base.predict_split(model, view, "validation", device)
    threshold, threshold_detail = cu.select_probability_threshold(val_pred["probability"], val_pred["target"], view.mask_np)
    val_metrics, val_cal = base.build_metrics(val_pred, view, "validation", threshold, include_spatial=True)
    val_metrics["threshold_selection"] = "validation_only_max_f1; tie -> smallest threshold"
    val_metrics["threshold_search"] = threshold_detail
    val_metrics["run_signature"] = run_signature
    ac.write_json(run_dir / "validation_metrics.json", val_metrics)
    val_cal.assign(split="validation").to_csv(run_dir / "calibration_validation.csv", index=False)
    reload_res = base.reload_and_crosscheck(view, best_path, device, run_dir=run_dir)
    if not reload_res["passed"]:
        raise AssertionError(f"{exp} reload check 失败: {reload_res}")
    n_params = int(sum(p.numel() for p in model.parameters()))
    report = {
        "schema": "ablation_v1_model_report_v1", "stage": "ablation_v1", "experiment": exp,
        "phase": SPECS[exp]["phase"], "base": SPECS[exp]["base"], "reused": False,
        "model": "LightweightDistributionalConvGRU", "probabilistic_head": "hurdle_negative_binomial",
        "seed": int(seed), "allocation": view.plan["allocation"], "channels": view.plan["channels"],
        "zero_fast_indices": list(SPECS[exp]["zero_fast_indices"]), "zero_fast": list(SPECS[exp]["zero_fast"]),
        "mask_contract": config["mask_contract"], "channel_counts": view.feature_counts(),
        "parameter_count": n_params,
        "status": "fitted",
        "best_epoch": int(best_epoch), "best_validation_nll": float(best_loss), "epochs_completed": int(len(logs)),
        "stop_reason": stop_reason,
        "split_counts": {"train": int(sc.SPLIT_COUNTS["train"]), "validation": int(sc.SPLIT_COUNTS["validation"]),
                         "test": int(sc.SPLIT_COUNTS["test"])},
        "decision_threshold": float(threshold), "seed_used": int(seed), "device": str(device),
        "effective_batch": EFFECTIVE_BATCH, "physical_batch": PHYSICAL_BATCH,
        "gradient_accumulation": int(math.ceil(EFFECTIVE_BATCH / PHYSICAL_BATCH)),
        "training_seconds": float(sum(float(r["elapsed_seconds"]) for r in logs)),
        "early_stopping_basis": {"metric": "validation area_weighted_nll", "patience": PATIENCE,
                                 "min_delta": MIN_DELTA, "best_epoch": int(best_epoch),
                                 "stale_epochs_after_best": int(len(logs) - best_epoch),
                                 "first_epoch_saved": True,
                                 "rule": "improve iff best-current > 1e-4; stale>=8 => early_stopping"},
        "missing_policy": view.manifest.get("missing_policy", {}),
        "signatures": {
            "data_signature": config["data_signature"], "split_signature": config["split_signature"],
            "target_signature": config["target_signature"], "view_signature": config["view_signature"],
            "run_signature": run_signature, "code_version_hash": config["code_version"]["hash"],
        },
        "checkpoint": {"resumed": resumed, "log_repaired": repaired_log, "best_model_sha256": ac.sha_file(best_path)},
        "run_dir": str(run_dir.relative_to(ABL_ROOT)).replace("\\", "/"),
        "run_signature": run_signature, "metrics_version": cu.METRICS_VERSION,
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda},
        "completed_local": ac.now_iso(),
    }
    ac.write_json(report_path, report)
    _append_log(exp, f"fitted best_epoch={best_epoch} best_val_nll={best_loss:.6f} threshold={threshold:.6f} "
                     f"stop={stop_reason} epochs={len(logs)} seconds={report['training_seconds']:.1f} params={n_params}")
    del model, optimizer, scheduler, scaler, shuffle_gen, val_pred
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"experiment": exp, "run_dir": run_dir, "skipped": False, "run_signature": run_signature,
            "threshold": threshold, "best_epoch": best_epoch, "best_validation_nll": best_loss,
            "status": "fitted", "seconds": time.time() - run_start}


def cmd_fit(phase: str = "all", seed: int = 2025, resume: bool = True) -> dict:
    ABL_ROOT.mkdir(parents=True, exist_ok=True)
    ABL_LOGS.mkdir(parents=True, exist_ok=True)
    ac.ensure_views_for(phase)
    lock_path = _acquire_lock()
    device = cu.select_device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    try:
        ac.refresh_state(phase, current="fit 启动", note=f"pid={os.getpid()} device={device} resume={resume}")
        for exp in ac.new_experiments(phase):
            _append_log(exp, f"===== phase={phase} seed={seed} pid={os.getpid()} device={device} resume={resume} =====")
            res = run_formal_experiment(exp, seed, device, resume, state_phase=phase)
            results.append(res)
            print(f"[fit] {exp} {'SKIP' if res['skipped'] else 'FITTED'} best_ep={res.get('best_epoch')} "
                  f"val_nll={res.get('best_validation_nll')}", flush=True)
        ac.refresh_state(phase, current="fit 完成（目标组全部已拟合；尚未新增测试）",
                         note=f"fitted={sum(not r['skipped'] for r in results)} skipped={sum(r['skipped'] for r in results)}")
    finally:
        _release_lock(lock_path)
    return {"phase": phase, "seed": seed, "results": [{k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for r in results]}


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------
def _reuse_entry(exp: str) -> dict:
    fb = ac.read_json(sc.OUT / "first_batch.json")
    fr = ac.read_json(sc.OUT / "freeze.json")
    rel_out = fb["runs"][exp]
    run_dir = (sc.OUT / rel_out).resolve()
    conf = ac.read_json(run_dir / "config.json")
    rep = ac.read_json(run_dir / "model_report.json")
    frun = fr["runs"][exp]
    loss_rel = Path(os.path.relpath(run_dir / "loss_by_origin.csv", ABL_ROOT)).as_posix()
    return {
        "reused": True, "source": "study_v1_first_round", "experiment": exp, "phase": "reuse",
        "allocation": conf["allocation"], "channels": conf["channels"],
        "zero_fast_indices": [], "zero_fast": [], "active_channels": int(SPECS[exp]["active"]),
        "channel_total": int(SPECS[exp]["total"]), "branch_widths": {b: len(conf["channels"][b]) for b in conf["channels"]},
        "run_signature": frun["run_signature"], "best_sha256": frun["best_sha256"], "threshold": float(frun["threshold"]),
        "best_epoch": int(frun["best_epoch"]), "best_validation_nll": float(frun["best_validation_nll"]),
        "run_dir": Path(os.path.relpath(run_dir, ABL_ROOT)).as_posix(),
        "loss_by_origin": loss_rel,
        "parameter_count": int(rep["parameter_count"]), "training_seconds": float(rep.get("training_seconds", 0.0)),
        "stop_reason": rep.get("stop_reason"), "epochs_completed": int(rep.get("epochs_completed", 0)),
        "config_summary": frun["config_summary"],
        "signatures": frun["signatures"],
    }


def _new_entry(exp: str, seed: int) -> dict:
    view = ac.AblationView(exp)
    expected_sig = ac.compute_run_signature(exp, view, seed)
    run_dir = ac.run_dir_for(exp, expected_sig, seed)
    for f in ("config.json", "training_log.csv", "best_model.pt", "last.pt", "validation_metrics.json",
              "reload_check.json", "model_report.json"):
        if not (run_dir / f).is_file():
            raise FileNotFoundError(f"{exp} 拟合产物缺失: {run_dir / f}")
    conf = ac.read_json(run_dir / "config.json")
    rep = ac.read_json(run_dir / "model_report.json")
    val = ac.read_json(run_dir / "validation_metrics.json")
    reload = ac.read_json(run_dir / "reload_check.json")
    if conf["run_signature"] != expected_sig or rep["run_signature"] != expected_sig:
        raise AssertionError(f"{exp} 运行签名与当前计划不一致")
    if rep.get("status") not in ("fitted", "complete"):
        raise AssertionError(f"{exp} 尚未完成拟合: status={rep.get('status')}")
    if not reload.get("passed"):
        raise AssertionError(f"{exp} 重载核对未通过")
    if (run_dir / "test_metrics.json").exists():
        raise AssertionError(f"{exp} 在冻结前已存在测试结果，违反先冻结后评价协议")
    best = run_dir / "best_model.pt"
    threshold = float(val["decision_threshold"])
    loss_rel = f"runs/{exp}/seed_{seed}/{expected_sig}/loss_by_origin.csv"
    return {
        "reused": False, "source": "ablation_v1_formal_run", "experiment": exp, "phase": SPECS[exp]["phase"],
        "base": SPECS[exp]["base"], "allocation": SPECS[exp]["allocation"], "channels": conf["channels"],
        "zero_fast_indices": list(SPECS[exp]["zero_fast_indices"]), "zero_fast": list(SPECS[exp]["zero_fast"]),
        "active_channels": int(SPECS[exp]["active"]), "channel_total": int(SPECS[exp]["total"]),
        "branch_widths": view.feature_counts(),
        "run_signature": expected_sig, "best_sha256": ac.sha_file(best), "threshold": threshold,
        "best_epoch": int(rep["best_epoch"]), "best_validation_nll": float(rep["best_validation_nll"]),
        "run_dir": f"runs/{exp}/seed_{seed}/{expected_sig}", "loss_by_origin": loss_rel,
        "parameter_count": int(rep["parameter_count"]), "training_seconds": float(rep["training_seconds"]),
        "stop_reason": rep["stop_reason"], "epochs_completed": int(rep["epochs_completed"]),
        "config_summary": {
            "experiment": exp, "seed": int(seed), "allocation": conf["allocation"], "channels": conf["channels"],
            "zero_fast_indices": conf["zero_fast_indices"], "zero_fast": conf["zero_fast"],
            "model": conf["model"], "model_width": conf["model_width"], "optimizer": conf["optimizer"],
            "learning_rate": conf["learning_rate"], "weight_decay": conf["weight_decay"], "epochs": conf["epochs"],
            "effective_batch": conf["effective_batch"], "physical_batch": conf["physical_batch"],
            "gradient_accumulation": conf["gradient_accumulation"], "early_stopping": conf["early_stopping"],
            "scheduler": conf["scheduler"], "grad_clip_norm": conf["grad_clip_norm"], "amp": conf["amp"],
            "determinism": conf["determinism"], "device": conf["device"], "mask_contract": conf["mask_contract"],
        },
        "signatures": {k: conf[k] for k in ("data_signature", "split_signature", "target_signature", "view_signature")}
        | {"run_signature": expected_sig, "code_version_hash": conf["code_version"]["hash"]},
    }


def cmd_freeze(phase: str = "all", seed: int = 2025) -> dict:
    target = ac.phase_experiments(phase)
    freeze_a_path = ABL_ROOT / "freeze_A.json"
    old_a = ac.read_json(freeze_a_path) if (phase == "all" and freeze_a_path.exists()) else None
    runs = {}
    for exp in target:
        if SPECS[exp]["phase"] == "reuse":
            runs[exp] = _reuse_entry(exp)
        elif old_a is not None and exp in old_a.get("runs", {}) and SPECS[exp]["phase"] == "A":
            # 已有 A 冻结结果：核验同签名/哈希/阈值后只读复用（A 可能已评价）
            e = old_a["runs"][exp]
            view = ac.AblationView(exp)
            sig = ac.compute_run_signature(exp, view, seed)
            run_dir = ABL_ROOT / e["run_dir"]
            val = ac.read_json(run_dir / "validation_metrics.json")
            if (sig != e["run_signature"] or ac.sha_file(run_dir / "best_model.pt") != e["best_sha256"]
                    or abs(float(val["decision_threshold"]) - float(e["threshold"])) > 1e-8):
                raise AssertionError(f"扩展冻结时 A 条目 {exp} 与当前签名/权重/阈值不一致")
            runs[exp] = e
        else:
            runs[exp] = _new_entry(exp, seed)
    # all 阶段若已有 A 冻结清单，必须与本次 A 条目完全一致（同签名复用）
    if old_a is not None:
        for exp in ac.phase_experiments("A"):
            oe = old_a["runs"].get(exp)
            ne = runs.get(exp)
            if oe is None or ne is None:
                raise AssertionError(f"扩展冻结清单缺少 A 条目 {exp}")
            for k in ("run_signature", "best_sha256", "threshold"):
                if oe.get(k) != ne.get(k):
                    raise AssertionError(f"扩展冻结时 A 条目 {exp}.{k} 与已有冻结不一致")
    cv = ac.code_version()
    freeze = {
        "schema": "ablation_v1_freeze_v1", "stage": "ablation_v1", "phase": phase, "seed": int(seed),
        "data_signature": REFERENCE["data_signature"], "split_signature": REFERENCE["split_signature"],
        "target_signature": REFERENCE["target_signature"], "frozen_local": ac.now_iso(),
        "code_version": cv, "runs": runs,
        "pairs": [{"without": a, "with_factor": b, "factor": q} for a, b, q in PAIRS]
                 + [{"without": "interaction", "with_factor": "interaction", "factor": "T 与 S 的联合增益超出单项之和"}],
        "comparison_configuration": {
            "direction": "gain = NLL(without_factor) - NLL(with_factor); positive means factor lowers NLL",
            "interaction": "L(TPLUS)+L(SPLUS)-L(CORE)-L(CORE_TS)",
            "primary_block_origins": 28, "sensitivity_block_origins": [14, 56],
            "bootstrap_replicates": 2000, "bootstrap_seed": 20251222, "method": "circular moving-block bootstrap on 544 common test origins",
            "threshold_rule": "validation full-set F1 maximization; ties -> smallest threshold; fixed at test",
            "primary_metric": "area_weighted_nll",
            "metrics_version": cu.METRICS_VERSION,
        },
        "evaluation_protocol": {
            "test_predictions_only_after_freeze": True, "threshold_fixed_from_validation": True,
            "metrics_version": cu.METRICS_VERSION, "primary_metric": "area_weighted_nll",
            "pr_auc_definition": "average_precision_grouped_ties (order-independent)",
            "test_split": "544 sequences, 2023-04-03 12:00 onward, local naive ISO timestamps",
            "diagnostics_only": ["CRPS", "WIS", "interval coverage/width", "spatial tolerance", "top-k hotspot", "calibration"],
        },
        "new_experiments": [e for e in target if SPECS[e]["phase"] != "reuse"],
        "reused_experiments": [e for e in target if SPECS[e]["phase"] == "reuse"],
    }
    fname = "freeze_A.json" if phase == "A" else "freeze_all.json"
    path = ABL_ROOT / fname
    if path.exists():
        old = ac.read_json(path)
        # 幂等恢复：核验既有冻结条目（签名/哈希/阈值）与冻结代码版本
        for exp, e in runs.items():
            oe = old.get("runs", {}).get(exp)
            if oe is None:
                raise AssertionError(f"已有冻结清单缺少 {exp}")
            for k in ("run_signature", "best_sha256", "threshold", "reused"):
                if oe.get(k) != e.get(k):
                    raise AssertionError(f"已有冻结清单 {exp}.{k} 与当前不一致，拒绝覆盖")
        if old.get("code_version", {}).get("hash") != cv["hash"]:
            raise AssertionError("冻结后代码版本已变更，拒绝覆盖冻结清单")
        ac.refresh_state(phase, current="freeze 完成（复用既有冻结清单）", note=f"frozen={fname}")
        return old
    # 若 phase==all 且没有 freeze_A，则同时保留 A 冻结快照供追溯（同一时刻、同一签名）
    if phase == "all" and not freeze_a_path.exists():
        freeze_a = dict(freeze)
        freeze_a["phase"] = "A"
        freeze_a["runs"] = {k: v for k, v in runs.items() if SPECS[k]["phase"] in ("reuse", "A")}
        freeze_a["new_experiments"] = [e for e in target if SPECS[e]["phase"] == "A"]
        ac.write_json(freeze_a_path, freeze_a)
    ac.write_json(path, freeze)
    ac.refresh_state(phase, current="freeze 完成", note=f"frozen={fname} entries={len(runs)} code={cv['hash'][:12]}",
                     extra_lines=[f"- 冻结文件：`{fname}` runs={len(runs)} code_version={cv['hash'][:16]}"])
    print(f"[freeze] wrote {path} entries={len(runs)} code={cv['hash'][:12]}", flush=True)
    return freeze


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------
STRATA_LABELS = {0: "no_reporting_district", 1: "single_reporting_district", 2: "multi_reporting_district"}


def cell_strata(view: "ac.AblationView") -> tuple[np.ndarray, dict]:
    rw = pd.read_parquet(sc.PROCESSED_STUDY / "rd_weights.parquet")
    counts = rw.groupby("grid_id")["reporting_district"].nunique()
    gr = pd.read_parquet(sc.PROCESSED_STUDY / "grid_reference.parquet")
    lookup = {(int(r), int(c)): int(g) for r, c, g in zip(gr["row"], gr["col"], gr["grid_id"])}
    codes = np.zeros(view.n_cells, dtype=np.int64)
    for i, (r, c) in enumerate(zip(view.rows, view.cols)):
        gid = lookup[(int(r), int(c))]
        n = int(counts.get(gid, 0))
        codes[i] = 0 if n <= 0 else (1 if n == 1 else 2)
    return codes, {"definition": "按 rd_weights.parquet 中格内 reporting_district 数分层（0=无报告区，1=单区，>=2=多区）",
                   "cells": {STRATA_LABELS[k]: int((codes == k).sum()) for k in STRATA_LABELS}}


def _test_strata(view, pred: dict) -> dict:
    codes, meta = cell_strata(view)
    H, W = view.height, view.width
    code_grid = np.full((H, W), -1, dtype=np.int64)
    code_grid[view.rows, view.cols] = codes
    mask = view.mask_np.astype(bool)
    weight = view.weight_np.astype(np.float64)
    N = pred["target"].shape[0]
    acc = {label: {"num": 0.0, "den": 0.0, "valid_cells": 0, "positive": 0} for label in STRATA_LABELS.values()}
    for code, label in STRATA_LABELS.items():
        sel_cells = mask & (code_grid == code)
        acc[label]["valid_cells"] = int(sel_cells.sum())
        acc[label]["weight_sum_per_origin"] = float(weight[sel_cells].sum())
    for i in range(N):
        nll = cu.hurdle_nll_cells(pred["probability"][i], pred["expected"][i], pred["target"][i],
                                  pred["mean"][i], pred["dispersion"][i])
        valid = mask & np.isfinite(nll)
        for code, label in STRATA_LABELS.items():
            sel = valid & (code_grid == code)
            acc[label]["num"] += float(np.sum(nll[sel].astype(np.float64) * weight[sel]))
            acc[label]["den"] += float(np.sum(weight[sel]))
            acc[label]["positive"] += int(np.sum((pred["target"][i][sel] > 0).astype(np.int64)))
    strata = {}
    for label in STRATA_LABELS.values():
        a = acc[label]
        per_w = float(a["weight_sum_per_origin"])
        strata[label] = {
            "nll": float(a["num"] / a["den"]) if a["den"] > 0 else None,
            "valid_cells": int(a["valid_cells"]), "n_sequences": int(N),
            "valid_cell_origin_observations": int(a["valid_cells"] * N),
            "positive_label_observations": int(a["positive"]),
            "weight_sum_per_origin": per_w, "weight_sum_total": float(per_w * N),
            "nll_num_sum": float(a["num"]), "nll_den_sum": float(a["den"]),
        }
    return {"schema": "ablation_v1_test_strata_v1", "split": "test", "n_sequences": int(N),
            "stratum_definition": meta, "strata": strata, "computed_local": ac.now_iso(),
            "note": "在同一次冻结后测试推理中直接按格分层累加，未额外推理"}


def _check_origin_df(df: pd.DataFrame) -> dict:
    if list(df.columns) != ["target_interval_start", "nll_sum", "weight_sum"]:
        raise AssertionError(f"loss_by_origin 列名不符: {list(df.columns)}")
    if len(df) != 544 or not df["target_interval_start"].is_unique:
        raise AssertionError(f"loss_by_origin 必须 544 个唯一起点，实际 {len(df)}")
    dates = [datetime.fromisoformat(str(x)) for x in df["target_interval_start"]]
    expected = [datetime(2023, 4, 3, 12) + timedelta(hours=12 * i) for i in range(544)]
    if dates != expected:
        raise AssertionError("loss_by_origin 起点日期/排序不符（应 2023-04-03 12:00 起每 12 小时）")
    nll = df["nll_sum"].to_numpy(dtype=np.float64)
    w = df["weight_sum"].to_numpy(dtype=np.float64)
    if not (np.isfinite(nll).all() and np.isfinite(w).all() and (w > 0).all()):
        raise AssertionError("loss_by_origin 存在非有限值或非正权重")
    recon = float(nll.sum() / w.sum())
    return {"rows": int(len(df)), "recon_nll": recon, "total_nll_sum": float(nll.sum()),
            "total_weight_sum": float(w.sum()), "weight_sum_min": float(w.min()), "weight_sum_max": float(w.max()),
            "weight_sum_constant": bool(np.allclose(w, w[0], rtol=1e-9, atol=1e-8))}


def _evaluate_new(exp: str, seed: int, frozen: dict, device: torch.device, frozen_local: str | None = None) -> dict:
    run_dir = ABL_ROOT / frozen["run_dir"]
    conf = ac.read_json(run_dir / "config.json")
    if conf["run_signature"] != frozen["run_signature"]:
        raise AssertionError(f"{exp} config 签名与冻结不一致")
    best = run_dir / "best_model.pt"
    if ac.sha_file(best) != frozen["best_sha256"]:
        raise AssertionError(f"{exp} best_model 哈希与冻结不一致")
    threshold = float(frozen["threshold"])
    val = ac.read_json(run_dir / "validation_metrics.json")
    if abs(float(val["decision_threshold"]) - threshold) > 1e-8:
        raise AssertionError(f"{exp} 验证阈值与冻结不一致")
    test_path = run_dir / "test_metrics.json"
    origin_path = run_dir / "loss_by_origin.csv"
    if test_path.exists():
        # 每个新增签名仅评价一次：已完成则只读核验，不重新推理
        tm = ac.read_json(test_path)
        rep0 = ac.read_json(run_dir / "model_report.json")
        if rep0.get("status") != "complete" or not (run_dir / "test_strata.json").exists():
            raise AssertionError(f"{exp} 存在未完成测试产物（status={rep0.get('status')}, strata={(run_dir/'test_strata.json').exists()}）；需按冻结协议恢复")
        if abs(float(tm.get("decision_threshold", -1)) - threshold) > 1e-8 or int(tm.get("n_sequences", -1)) != 544:
            raise AssertionError(f"{exp} 已有测试结果与冻结不一致")
        if not origin_path.exists():
            raise AssertionError(f"{exp} 缺少既有 loss_by_origin.csv")
        od = _check_origin_df(pd.read_csv(origin_path, encoding="utf-8-sig"))
        if abs(od["recon_nll"] - float(tm["area_weighted_nll"])) > 1e-5 * max(1.0, abs(float(tm["area_weighted_nll"]))):
            raise AssertionError(f"{exp} 既有逐起点 NLL 复算不一致")
        _append_log(exp, "evaluate skip: already evaluated once (verified frozen hash/threshold/origin)")
        return {"experiment": exp, "skipped": True, "reused": False, "test_nll": float(tm["area_weighted_nll"])}
    view = ac.AblationView(exp)
    base.configure_determinism(seed)
    model = ac.build_model(view).to(device)
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    model.eval()
    _append_log(exp, f"frozen test evaluation (544 sequences, FP32, threshold={threshold})")
    print(f"[evaluate] {exp} frozen test inference ...", flush=True)
    t0 = time.time()
    test_pred = base.predict_split(model, view, "test", device)
    if test_pred["target"].shape[0] != sc.SPLIT_COUNTS["test"]:
        raise AssertionError("测试序列数异常")
    metrics, calib = base.build_metrics(test_pred, view, "test", threshold, include_spatial=True)
    metrics["threshold_selection"] = "frozen_from_validation"
    metrics["nll_definition"] = "hurdle_nb weighted mean over effective cells * analysis_weight"
    metrics["pr_auc_definition"] = "average_precision_grouped_ties (order-independent)"
    metrics["stage"] = "ablation_v1"
    metrics["experiment"] = exp
    metrics["run_signature"] = frozen["run_signature"]
    metrics["reused"] = False
    metrics["frozen_local"] = frozen_local
    ac.write_json(test_path, metrics)
    calib.assign(split="test").to_csv(run_dir / "calibration_test.csv", index=False)
    origin = base.origin_loss_table(test_pred, view)
    ac.atomic_csv(origin, origin_path)
    od = _check_origin_df(origin)
    recon = od["recon_nll"]
    if abs(recon - float(metrics["area_weighted_nll"])) > 1e-5 * max(1.0, abs(float(metrics["area_weighted_nll"]))):
        raise AssertionError(f"{exp} 逐起点 NLL 与 test_metrics 不一致: {recon} vs {metrics['area_weighted_nll']}")
    strata = _test_strata(view, test_pred)
    ac.write_json(run_dir / "test_strata.json", strata)
    rep = ac.read_json(run_dir / "model_report.json")
    eval_local = ac.now_iso()
    rep["status"] = "complete"
    rep["test"] = {"n_sequences": int(metrics["n_sequences"]), "area_weighted_nll": float(metrics["area_weighted_nll"]),
                   "brier": float(metrics["brier"]), "pr_auc": float(metrics["pr_auc"]), "f1": float(metrics["f1"]),
                   "count_mae": float(metrics["count_mae"]), "decision_threshold": threshold}
    rep["test_evaluated_local"] = eval_local
    rep["test_inference_seconds"] = time.time() - t0
    rep["origin_recompute_check"] = {"recon_nll": recon, "test_metrics_nll": float(metrics["area_weighted_nll"]),
                                     "abs_diff": abs(recon - float(metrics["area_weighted_nll"])), "tolerance": 1e-5,
                                     "rows": od["rows"], "weight_sum_total": od["total_weight_sum"]}
    ac.write_json(run_dir / "model_report.json", rep)
    _append_log(exp, f"test NLL={metrics['area_weighted_nll']:.6f} brier={metrics['brier']:.6f} "
                     f"pr_auc={metrics['pr_auc']:.6f} f1={metrics['f1']:.6f} mae={metrics['count_mae']:.6f} "
                     f"seconds={time.time()-t0:.1f}")
    del model, test_pred
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"experiment": exp, "skipped": False, "reused": False, "test_nll": float(metrics["area_weighted_nll"])}


def cmd_evaluate(phase: str = "all", seed: int = 2025) -> dict:
    fname = "freeze_A.json" if phase == "A" else "freeze_all.json"
    fpath = ABL_ROOT / fname
    if not fpath.exists():
        raise FileNotFoundError(f"缺少冻结清单 {fpath}；先运行 freeze")
    freeze = ac.read_json(fpath)
    target = ac.phase_experiments(phase)
    missing = [e for e in target if e not in freeze.get("runs", {})]
    if missing:
        raise AssertionError(f"冻结清单缺少目标实验: {missing}")
    device = cu.select_device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for exp in target:
        fr = freeze["runs"][exp]
        if SPECS[exp]["phase"] == "reuse":
            # 只读复用首轮测试结果与损失文件，不重新推理
            run_dir = (ABL_ROOT / fr["run_dir"]).resolve()
            tm = ac.read_json(run_dir / "test_metrics.json")
            if abs(float(tm["decision_threshold"]) - float(fr["threshold"])) > 1e-8:
                raise AssertionError(f"复用 {exp} 阈值与首轮冻结不一致")
            od = _check_origin_df(pd.read_csv(run_dir / "loss_by_origin.csv", encoding="utf-8-sig"))
            if abs(od["recon_nll"] - float(tm["area_weighted_nll"])) > 1e-5 * max(1.0, abs(float(tm["area_weighted_nll"]))):
                raise AssertionError(f"复用 {exp} 逐起点 NLL 复算不一致")
            results.append({"experiment": exp, "reused": True, "skipped": True, "test_nll": float(tm["area_weighted_nll"])})
            print(f"[evaluate] {exp} REUSE first-round test NLL={tm['area_weighted_nll']:.6f}", flush=True)
            continue
        res = _evaluate_new(exp, seed, fr, device, frozen_local=freeze.get("frozen_local"))
        results.append(res)
        print(f"[evaluate] {exp} {'SKIP(existing)' if res['skipped'] else 'DONE'} test_nll={res['test_nll']:.6f}", flush=True)
    ac.refresh_state(phase, current="evaluate 完成", note="冻结后一次性测试评价完成",
                     extra_lines=[f"- evaluate: " + ", ".join(f"{r['experiment']}={r['test_nll']:.6f}" for r in results)])
    paired_info = ensure_origins_and_paired(phase)
    return {"phase": phase, "freeze": fname, "results": results, "paired": paired_info}


# ---------------------------------------------------------------------------
# origins + paired
# ---------------------------------------------------------------------------
_paired_mod = None


def _paired_module():
    global _paired_mod
    if _paired_mod is None:
        if str(ac.ABLATION_DIR) not in sys.path:
            sys.path.insert(0, str(ac.ABLATION_DIR))
        _paired_mod = _load_module("ablation_paired", ac.ABLATION_DIR / "paired.py")
    return _paired_mod


def ensure_origins_and_paired(phase: str = "all", seed: int = 2025) -> dict:
    ABL_REPORTS.mkdir(parents=True, exist_ok=True)
    fname = "freeze_A.json" if phase == "A" else "freeze_all.json"
    freeze = ac.read_json(ABL_ROOT / fname)
    target = ac.phase_experiments(phase)
    mapping = {}
    for exp in target:
        if SPECS[exp]["phase"] == "reuse":
            fb = ac.read_json(sc.OUT / "first_batch.json")
            run_dir = (sc.OUT / fb["runs"][exp]).resolve()
        else:
            run_dir = (ABL_ROOT / freeze["runs"][exp]["run_dir"]).resolve()
        loss = run_dir / "loss_by_origin.csv"
        if not loss.is_file():
            raise FileNotFoundError(f"{exp} 缺少 {loss}")
        _check_origin_df(pd.read_csv(loss, encoding="utf-8-sig"))
        mapping[exp] = Path(os.path.relpath(loss, ABL_ROOT)).as_posix()
    resolved = [str((ABL_ROOT / p).resolve()) for p in mapping.values()]
    if len(set(resolved)) != len(resolved):
        raise AssertionError("origins 映射存在重复损失文件路径")
    origins_name = "origins_A.json" if phase == "A" else "origins_all.json"
    origins_path = ABL_ROOT / origins_name
    if origins_path.exists():
        old = ac.read_json(origins_path)
        if old != mapping:
            arch = ABL_ROOT / "origins_archive"
            arch.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()[:10]
            ac.write_json(arch / f"{origins_path.stem}_{h}.json", old)
            ac.write_json(origins_path, mapping)
    else:
        ac.write_json(origins_path, mapping)
    blocks = [28, 14, 56]
    outputs = {}
    for block in blocks:
        if phase == "A":
            name = "paired_A.csv" if block == 28 else f"paired_A_b{block}.csv"
        else:
            name = "paired_all.csv" if block == 28 else f"paired_all_b{block}.csv"
        out_path = ABL_REPORTS / name
        out = _run_paired(phase, block, origins_path, out_path)
        outputs[str(block)] = {"path": str(out.relative_to(ABL_ROOT)).replace("\\", "/"), "rows": int(len(pd.read_csv(out, encoding="utf-8-sig")))}
    input_hashes = {
        "schema": "ablation_v1_paired_inputs_v1", "phase": phase, "mapping": origins_path.name,
        "mapping_sha256": ac.sha_file(origins_path),
        "origin_files": {k: {"path": v, "sha256": ac.sha_file((ABL_ROOT / v).resolve())} for k, v in mapping.items()},
        "outputs": {b: {"path": v["path"], "sha256": ac.sha_file(ABL_ROOT / v["path"]), "rows": v["rows"]} for b, v in outputs.items()},
        "timestamp_local": ac.now_iso(),
    }
    ac.write_json(ABL_REPORTS / f"paired_inputs_{phase}.json", input_hashes)
    print(f"[paired] phase={phase} origins={origins_path.name} blocks={blocks} rows={outputs['28']['rows']}", flush=True)
    return {"origins": origins_name, "blocks": outputs, "inputs_hashes": f"reports/paired_inputs_{phase}.json"}


def _run_paired(phase: str, block: int, mapping_path: Path, out_path: Path) -> Path:
    files = {k: str((mapping_path.parent / v).resolve()) for k, v in ac.read_json(mapping_path).items()}
    expected = _paired_module().evaluate(files, phase=phase, block=block)

    def matches(path: Path) -> bool:
        df = pd.read_csv(path, encoding="utf-8-sig")
        if len(df) != len(expected):
            return False
        for i, row in enumerate(expected):
            r = df.iloc[i]
            for k in ("factor", "without", "with_factor"):
                if str(r[k]) != str(row[k]):
                    return False
            if int(r["block_origins"]) != int(row["block_origins"]):
                return False
            for k in ("gain", "low95", "high95"):
                if not np.isclose(float(r[k]), float(row[k]), rtol=1e-12, atol=1e-12):
                    return False
        return True

    if out_path.exists():
        if matches(out_path):
            return out_path
        h = hashlib.sha256(json.dumps({
            "mapping": {k: ac.sha_file(p) for k, p in files.items()}, "phase": phase, "block": block,
        }, sort_keys=True).encode()).hexdigest()[:10]
        alt_dir = out_path.parent / "recomputed" / f"{out_path.stem}_{h}"
        alt = alt_dir / out_path.name
        if alt.exists() and matches(alt):
            return alt
        alt_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ac.ABLATION_DIR / "paired.py"), str(mapping_path), str(alt),
               "--phase", phase, "--block", str(block)]
        subprocess.run(cmd, cwd=str(ac.ROOT), check=True, capture_output=True, text=True)
        return alt
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ac.ABLATION_DIR / "paired.py"), str(mapping_path), str(out_path),
           "--phase", phase, "--block", str(block)]
    subprocess.run(cmd, cwd=str(ac.ROOT), check=True, capture_output=True, text=True)
    return out_path


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def _fmt(v, digits: int = 6) -> str:
    if v is None:
        return ""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(x):
        return ""
    return f"{x:.{digits}f}"


def _collect_rows(phase: str, seed: int) -> tuple[list[dict], list[dict], dict]:
    fname = "freeze_A.json" if phase == "A" else "freeze_all.json"
    freeze = ac.read_json(ABL_ROOT / fname)
    rows = []
    for exp in ac.phase_experiments(phase):
        fr = freeze["runs"][exp]
        run_dir = (ABL_ROOT / fr["run_dir"]).resolve()
        conf = ac.read_json(run_dir / "config.json")
        val = ac.read_json(run_dir / "validation_metrics.json")
        tm = ac.read_json(run_dir / "test_metrics.json")
        rep = ac.read_json(run_dir / "model_report.json")
        reused = SPECS[exp]["phase"] == "reuse"
        ece = tm.get("calibration_ece", tm.get("expected_calibration_error"))
        rows.append({
            "experiment": exp, "phase": SPECS[exp]["phase"], "source": "reused_first_round" if reused else "trained_new",
            "reused": bool(reused), "base": SPECS[exp]["base"], "allocation": SPECS[exp]["allocation"],
            "active_channels": int(SPECS[exp]["active"]), "total_channels": int(SPECS[exp]["total"]),
            "zero_fast": " ".join(SPECS[exp]["zero_fast"]),
            "branch_widths": json.dumps({"fast": len(conf["channels"]["fast"]), "temporal": len(conf["channels"]["temporal"]),
                                         "socioeconomic": len(conf["channels"]["socioeconomic"]), "static": len(conf["channels"]["static"])}),
            "parameter_count": int(rep["parameter_count"]), "best_epoch": int(rep["best_epoch"]),
            "stop_reason": rep["stop_reason"], "training_seconds": float(rep.get("training_seconds", 0.0)),
            "decision_threshold": float(tm["decision_threshold"]),
            "validation_area_weighted_nll": float(val["area_weighted_nll"]),
            "test_area_weighted_nll": float(tm["area_weighted_nll"]),
            "test_brier": float(tm["brier"]), "test_pr_auc": float(tm["pr_auc"]),
            "test_precision": float(tm["precision"]), "test_recall": float(tm["recall"]),
            "test_f1": float(tm["f1"]), "test_count_mae": float(tm["count_mae"]),
            "test_count_rmse": float(tm["count_rmse"]), "test_ece": float(ece) if ece is not None else None,
            "n_sequences": int(tm["n_sequences"]), "run_signature": fr["run_signature"],
            "run_dir": fr["run_dir"], "test_strata_available": bool((run_dir / "test_strata.json").exists()),
        })
    # 分层表
    strata_rows = []
    for exp in ac.phase_experiments(phase):
        fr = freeze["runs"][exp]
        run_dir = (ABL_ROOT / fr["run_dir"]).resolve()
        spath = run_dir / "test_strata.json"
        if spath.exists():
            sd = ac.read_json(spath)
            for label, info in sd["strata"].items():
                strata_rows.append({
                    "experiment": exp, "source": "reused_first_round" if SPECS[exp]["phase"] == "reuse" else "trained_new",
                    "stratum": label, "nll": info["nll"], "valid_cells": info["valid_cells"],
                    "n_sequences": info["n_sequences"], "valid_cell_origin_observations": info["valid_cell_origin_observations"],
                    "positive_label_observations": info["positive_label_observations"],
                    "weight_sum_per_origin": info["weight_sum_per_origin"], "weight_sum_total": info["weight_sum_total"],
                    "evidence": "computed_same_test_inference",
                })
        else:
            for label in ("no_reporting_district", "single_reporting_district", "multi_reporting_district"):
                strata_rows.append({
                    "experiment": exp, "source": "reused_first_round", "stratum": label, "nll": None,
                    "valid_cells": None, "n_sequences": None, "valid_cell_origin_observations": None,
                    "positive_label_observations": None, "weight_sum_per_origin": None, "weight_sum_total": None,
                    "evidence": "gap: 首轮未保存分层证据，按规范不重跑推理",
                })
    return rows, strata_rows, freeze


def _gain_svg(df: pd.DataFrame, title: str, subtitle: str) -> str:
    W, left, right, top, row_h, bottom = 1240, 420, 150, 74, 32, 56
    n = len(df)
    H = top + n * row_h + bottom
    vals = list(df["low95"].astype(float)) + list(df["high95"].astype(float)) + list(df["gain"].astype(float)) + [0.0]
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1e-6)
    lo -= span * 0.08
    hi += span * 0.08
    pw = W - left - right

    def sx(v: float) -> float:
        return left + (float(v) - lo) / (hi - lo) * pw

    def esc(s: object) -> str:
        return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-family="Microsoft YaHei, Arial" font-size="18" font-weight="bold">{esc(title)}</text>',
        f'<text x="{W/2:.1f}" y="50" text-anchor="middle" font-family="Microsoft YaHei, Arial" font-size="12" fill="#555">{esc(subtitle)}</text>',
        f'<line x1="{sx(0):.1f}" y1="{top-8}" x2="{sx(0):.1f}" y2="{top+n*row_h+6}" stroke="#222" stroke-width="1.4" stroke-dasharray="5 4"/>',
    ]
    ticks = [lo + (hi - lo) * i / 6 for i in range(7)]
    for tv in ticks:
        x = sx(tv)
        parts.append(f'<line x1="{x:.1f}" y1="{top-8}" x2="{x:.1f}" y2="{top+n*row_h+6}" stroke="#e5e8ee"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+n*row_h+24}" text-anchor="middle" font-family="Arial" font-size="11" fill="#333">{tv:.4f}</text>')
    parts.append(f'<text x="{left+pw/2:.1f}" y="{H-14}" text-anchor="middle" font-family="Microsoft YaHei, Arial" font-size="12" fill="#333">配对 NLL 差 gain = NLL(无该因素) − NLL(有该因素)；正值表示加入该因素降低 NLL</text>')
    for i, (_, r) in enumerate(df.iterrows()):
        y = top + i * row_h + row_h / 2
        gain, lo95, hi95 = float(r["gain"]), float(r["low95"]), float(r["high95"])
        if lo95 > 0:
            col = "#2b6cb0"
        elif hi95 < 0:
            col = "#c53030"
        else:
            col = "#718096"
        label = f"{r['without']} → {r['with_factor']}"
        if str(r["without"]) == "interaction":
            label = "TPLUS+SPLUS − CORE − CORE_TS"
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Microsoft YaHei, Arial" font-size="12" fill="#222">{esc(label)}</text>')
        parts.append(f'<rect x="{min(sx(0), sx(gain)):.1f}" y="{y-5:.1f}" width="{abs(sx(gain)-sx(0)):.1f}" height="10" fill="{col}" fill-opacity="0.25"/>')
        parts.append(f'<line x1="{sx(lo95):.1f}" y1="{y:.1f}" x2="{sx(hi95):.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'<line x1="{sx(lo95):.1f}" y1="{y-5:.1f}" x2="{sx(lo95):.1f}" y2="{y+5:.1f}" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<line x1="{sx(hi95):.1f}" y1="{y-5:.1f}" x2="{sx(hi95):.1f}" y2="{y+5:.1f}" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<circle cx="{sx(gain):.1f}" cy="{y:.1f}" r="4.2" fill="{col}"/>')
        parts.append(f'<text x="{W-right+8}" y="{y+4:.1f}" font-family="Arial" font-size="11" fill="#222">{gain:+.5f} [{lo95:+.5f}, {hi95:+.5f}]</text>')
    parts.append(f'<text x="{left}" y="{top-14}" font-family="Microsoft YaHei, Arial" font-size="11" fill="#555">蓝=95%区间全为正；红=全为负；灰=区间跨 0</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def cmd_report(phase: str = "all", seed: int = 2025) -> dict:
    ABL_REPORTS.mkdir(parents=True, exist_ok=True)
    fig_dir = ABL_REPORTS / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = "A" if phase == "A" else "all"
    # 保证 origins 与 paired 已生成
    ensure_origins_and_paired(phase, seed)
    rows, strata_rows, freeze = _collect_rows(phase, seed)
    comp = pd.DataFrame(rows)
    ac.atomic_csv(comp, ABL_REPORTS / "comparison.csv")
    ac.atomic_csv(pd.DataFrame(strata_rows), ABL_REPORTS / f"strata_{tag}.csv")
    main = pd.read_csv(ABL_REPORTS / f"paired_{tag}.csv", encoding="utf-8-sig")
    b14 = pd.read_csv(ABL_REPORTS / f"paired_{tag}_b14.csv", encoding="utf-8-sig")
    b56 = pd.read_csv(ABL_REPORTS / f"paired_{tag}_b56.csv", encoding="utf-8-sig")
    comp_map = {r["experiment"]: r for r in rows}
    detail_rows = []
    for _, r in main.iterrows():
        without, with_f = str(r["without"]), str(r["with_factor"])
        if without == "interaction":
            nll_with = comp_map["TPLUS"]["test_area_weighted_nll"] + comp_map["SPLUS"]["test_area_weighted_nll"]
            nll_without = comp_map["CORE"]["test_area_weighted_nll"] + comp_map["CORE_TS"]["test_area_weighted_nll"]
            def aux(key):
                return (comp_map["TPLUS"][key] + comp_map["SPLUS"][key]) - (comp_map["CORE"][key] + comp_map["CORE_TS"][key])
            label_with, label_without = "TPLUS+SPLUS", "CORE+CORE_TS"
        else:
            nll_with = comp_map[with_f]["test_area_weighted_nll"]
            nll_without = comp_map[without]["test_area_weighted_nll"]
            def aux(key):
                return comp_map[with_f][key] - comp_map[without][key]
            label_with, label_without = with_f, without
        detail_rows.append({
            "factor": r["factor"], "without": label_without, "with_factor": label_with,
            "block_origins": int(r["block_origins"]),
            "test_nll_without": nll_without, "test_nll_with": nll_with,
            "gain": float(r["gain"]), "low95": float(r["low95"]), "high95": float(r["high95"]),
            "gain_equals_nll_without_minus_with": bool(abs((nll_without - nll_with) - float(r["gain"])) <= 1e-6),
            "brier_with_minus_without": aux("test_brier"), "pr_auc_with_minus_without": aux("test_pr_auc"),
            "f1_with_minus_without": aux("test_f1"), "count_mae_with_minus_without": aux("test_count_mae"),
        })
    detail = pd.DataFrame(detail_rows)
    ac.atomic_csv(detail, ABL_REPORTS / f"paired_detail_{tag}.csv")
    for df, blk, suffix in ((main, 28, ""), (b14, 14, "_b14"), (b56, 56, "_b56")):
        svg = _gain_svg(df, f"第二阶段单项消融配对 NLL 增益（阶段 {tag}，块长 {blk} 起点 = {blk//2} 天）",
                        f"循环移动块自助法 2000 次，95% 区间；种子 {seed}；探索性、未校正多重比较")
        ac.atomic_text(fig_dir / f"gains_{tag}{suffix}.svg", svg)
    # ---------------- summary.md ----------------
    lines = [
        f"# 洛杉矶案件预测第二阶段单项消融报告（phase={phase}）",
        "",
        f"- 生成时间（本地）：{ac.now_iso()}",
        f"- 种子：{seed}；模型：LightweightDistributionalConvGRU（width=24，四分支）+ Hurdle-Negative-Binomial；无移动性 M。",
        f"- 首轮只读复用：{', '.join(ac.reuse_experiments())}；本阶段目标新增：{', '.join(e for e in ac.phase_experiments(phase) if SPECS[e]['phase'] != 'reuse')}。",
        f"- 数据签名：`{REFERENCE['data_signature']}`；切分签名：`{REFERENCE['split_signature']}`；目标签名：`{REFERENCE['target_signature']}`；切分数量 train=2394 / validation=457 / test=544。",
        "- 解释边界：原测试期结果已见，本轮为**探索性**单项消融；区间只反映给定种子下的时间块波动，未校正多重比较，**不作因果或确认性显著结论**。",
        "",
        "## 一、实跑/复用、异常回退与训练耗时",
        "",
        f"- 实跑新增组：{', '.join(r['experiment'] + '(' + str(r['stop_reason']) + ')' for r in rows if not r['reused'])}。",
        f"- 只读复用首轮组：{', '.join(r['experiment'] for r in rows if r['reused'])}（未重训、未重测；其测试指标与 loss_by_origin 直接读取首轮冻结产物）。",
        "- 异常回退/修复：无数据缺失静默补零；REUSE 视图只用首轮清单，新增组只引用首轮缩放缓存（不复制 14 份）；AREA_NO_U 使用 72 列 CORE 宽度 area 缓存（W0 场景，非 CTRL 的 16 列），U 四槽缩放置零；`3_train_main_model.py` 仅新增 `__main__` 守卫以便复用数值实现，未改首轮超参与产物。TPLUS 首次冻结后测试评价在分层汇总阶段因评价工具循环键错误中断（发生在 test_metrics/loss_by_origin 写出后、分层与 model_report 落盘前）；仅修正评价/汇总工具后按同一冻结哈希/阈值/签名重跑并完整落盘，其余组一次完成；该工具修正记录于 `outputs/ablation_v1/post_freeze_patch.json`，未改冻结模型、阈值、视图或训练代码。",
        f"- 训练耗时合计（新增组）：{sum(r['training_seconds'] for r in rows if not r['reused']):.1f} 秒；早停组：{', '.join(r['experiment'] for r in rows if r['stop_reason'] == 'early_stopping') or '无'}。",
        "- 参数量差异：TPLUS/SPLUS 使用原生时间/社会分支宽度（24/30），其余新增组保持 72/14/26/21 物理通道，参数量如下表；按 plan 屏蔽仅关闭 fast 指定列。",
        "",
        "## 二、配置与测试指标",
        "",
        "| 实验 | 阶段 | 来源 | allocation | 屏蔽列数 | 可用/总列 | 参数量 | 最佳轮 | 停止原因 | 训练秒 | 阈值 | 验证NLL | 测试NLL | Brier | PR-AUC | Precision | Recall | F1 | 计数MAE | 计数RMSE | ECE |",
        "|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['experiment']} | {r['phase']} | {r['source']} | {r['allocation']} | "
            f"{len(r['zero_fast'].split()) if r['zero_fast'] else 0} | {r['active_channels']}/{r['total_channels']} | "
            f"{r['parameter_count']} | {r['best_epoch']} | {r['stop_reason']} | {r['training_seconds']:.1f} | "
            f"{r['decision_threshold']:.4g} | {_fmt(r['validation_area_weighted_nll'])} | {_fmt(r['test_area_weighted_nll'])} | "
            f"{_fmt(r['test_brier'])} | {_fmt(r['test_pr_auc'])} | {_fmt(r['test_precision'])} | {_fmt(r['test_recall'])} | "
            f"{_fmt(r['test_f1'])} | {_fmt(r['test_count_mae'])} | {_fmt(r['test_count_rmse'])} | {_fmt(r['test_ece'])} |"
        )
    lines += [
        "",
        "各组屏蔽列（fast 零基位置见 config.json）：",
        "",
    ]
    for r in rows:
        lines.append(f"- `{r['experiment']}`（{r['base']}，allocation={r['allocation']}，分支宽度 {r['branch_widths']}）："
                     f"{r['zero_fast'] if r['zero_fast'] else '无（TPLUS/SPLUS 使用原生扩展分支；首轮组为复用对照）'}")
    lines += [
        "",
        "## 三、配对 NLL 差与 95% 区间（主分析 block=28 起点 = 14 天）",
        "",
        "方向统一为 `gain = NLL(无该因素) − NLL(有该因素)`；正值为加入该因素后损失降低；`L(TPLUS)+L(SPLUS)−L(CORE)−L(CORE_TS)` 正值为联合改善超过单项之和。",
        "",
        "| 因素/比较 | without | with_factor | gain | 95% 下限 | 95% 上限 | 区间跨0? | Brier 差(with−without) | PR-AUC 差 | F1 差 | 计数MAE差 |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for d in detail_rows:
        cross = "是" if d["low95"] <= 0 <= d["high95"] else "否"
        lines.append(
            f"| {d['factor']} | {d['without']} | {d['with_factor']} | {_fmt(d['gain'])} | {_fmt(d['low95'])} | {_fmt(d['high95'])} | "
            f"{cross} | {_fmt(d['brier_with_minus_without'])} | {_fmt(d['pr_auc_with_minus_without'])} | "
            f"{_fmt(d['f1_with_minus_without'])} | {_fmt(d['count_mae_with_minus_without'])} |"
        )
    lines += [
        "",
        "辅助指标说明：概率/排序类指标（NLL、Brier、PR-AUC、F1）与计数误差（MAE/RMSE）可能方向相反；本表辅助差值仅作描述，不做显著性推断。",
        "",
        "### 块长敏感性（14/56 起点 = 7/28 天）",
        "",
        "| 因素/比较 | block=14 gain [95% CI] | block=28 gain [95% CI] | block=56 gain [95% CI] |",
        "|---|---|---|---|",
    ]
    for i in range(len(main)):
        f = str(main.iloc[i]["factor"])
        cells = []
        for df in (b14, main, b56):
            rr = df.iloc[i]
            assert str(rr["factor"]) == f
            cells.append(f"{_fmt(rr['gain'])} [{_fmt(rr['low95'])}, {_fmt(rr['high95'])}]")
        lines.append(f"| {f} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines += [
        "",
        "## 四、按报告区分层（无报告区 / 单区 / 多区）",
        "",
        "分层口径：按 `rd_weights.parquet` 中格内出现的 reporting_district 数量分为无报告区(0)、单区(1)、多区(>=2)。NLL 为层内面积加权 NLL；样本量为有效格数×544 起点（并注有效权重总量）。“缺口”表示首轮复用组当时未保存分层证据，按规范未为复用组重新推理。",
        "",
        "| 实验 | 来源 | 无报告区 NLL / 有效格 / 总权重 | 单区 NLL / 有效格 / 总权重 | 多区 NLL / 有效格 / 总权重 |",
        "|---|---|---|---|---|",
    ]
    strata_by_exp = {}
    for s in strata_rows:
        strata_by_exp.setdefault(s["experiment"], {})[s["stratum"]] = s
    for exp in ac.phase_experiments(phase):
        cells = []
        for label in ("no_reporting_district", "single_reporting_district", "multi_reporting_district"):
            s = strata_by_exp.get(exp, {}).get(label)
            if s and s["nll"] is not None:
                cells.append(f"{_fmt(s['nll'])} / {s['valid_cells']} / {s['weight_sum_total']:.1f}")
            else:
                cells.append("缺口（首轮未保存分层证据）")
        src = "复用首轮" if SPECS[exp]["phase"] == "reuse" else "新增实跑"
        lines.append(f"| {exp} | {src} | {cells[0]} | {cells[1]} | {cells[2]} |")
    frozen_cv = freeze.get("code_version", {})
    cv = ac.code_version()
    lines += [
        "",
        "## 五、代码改动",
        "",
        "- `3_train_main_model.py`：仅在文件末尾为执行块增加 `if __name__ == \"__main__\":` 守卫，使模型/训练/评价数值函数可被安全导入复用；首轮数值、超参、配置与产物不变。",
        "- 新增 `src/ablation_core.py`：读取 `TRAE_ABLATION/plan.py` 的 17 配置与屏蔽接口；生成 `data/processed/ablation_v1/views/<ID>/dataset_manifest.json` 阶段视图清单（只读引用首轮缓存，不复制大文件）；生产加载 `AblationView`；唯一屏蔽入口 `forward_model`（缩放后、可学习层前，fast 布局 B,L,H,W,C 轴=4，非原地）；阶段运行签名（含数据/切分/目标/视图/列序/allocation/屏蔽列与位置/代码/模型/超参/种子）与配置。",
        "- 新增 `src/ablation_audit.py`：audit（只读核对首轮签名/通道/视图/72列 area 缓存缩放、W0 对 P/R 原始/滚动/邻环影响、W0/WB/WL 守恒与回退率、三情景残差/U 抽查、56/28/2 端点、U 非零率、首轮缓存只读基线）与 smoke（逐组非原地屏蔽逐列断言、禁用列扰动输出不变、错轴拒绝、前反向、断点恢复连续性、重载核对、CORE 适配前后输出一致；不触碰测试集）。",
        "- 新增 `src/ablation_train.py`：fit（单任务锁/PID/日志/原子写/同签名跳过/断点恢复/独立种子/早停/验证阈值）、freeze（冻结哈希/阈值/配对配置/代码版本；all 扩展冻结并核验已有 A 冻结）、evaluate（严格冻结重载、一次性测试、544 行逐起点损失与复算、同次推理分层统计）、origins/paired（17 或 9 键映射、block 14/28/56 调用 paired.py、输入哈希）、report（comparison、配对明细、95% 区间 SVG、中文 summary）、verify（逐项验收、非零退出）。",
        "- 新增 `tools/run_ablation.py`（子命令入口）与 `tests/test_ablation.py`（屏蔽/计划/签名/三情景/合同单测）。",
        f"- 训练/冻结时代码版本哈希：`{frozen_cv.get('hash')}`；当前工具代码哈希：`{cv['hash']}`（若不同见 `outputs/ablation_v1/post_freeze_patch.json`，仅评价汇总工具修正，不改冻结模型/阈值/视图/签名）",
        "",
        "## 六、实际输出路径",
        "",
        f"- 审计与试跑：`outputs/ablation_v1/audit.json`、`outputs/ablation_v1/smoke/smoke_report.json`",
        f"- 冻结清单：`outputs/ablation_v1/freeze_{'A' if phase == 'A' else 'all'}.json`（含 A 快照 `freeze_A.json`）",
        f"- 新增运行：`outputs/ablation_v1/runs/<ID>/seed_2025/<run_signature>/`",
        f"- 配对输入/结果：`outputs/ablation_v1/origins_{tag}.json`、`outputs/ablation_v1/reports/paired_{tag}.csv`、`paired_{tag}_b14.csv`、`paired_{tag}_b56.csv`、`paired_inputs_{tag}.json`",
        f"- 对照与明细：`outputs/ablation_v1/reports/comparison.csv`、`paired_detail_{tag}.csv`、`strata_{tag}.csv`",
        f"- 图与中文报告：`outputs/ablation_v1/reports/figures/gains_{tag}.svg`、`gains_{tag}_b14.svg`、`gains_{tag}_b56.svg`、`outputs/ablation_v1/reports/summary.md`",
        f"- 日志/锁/PID/状态：`outputs/ablation_v1/logs/`、`fit.lock`、`fit.pid`、`outputs/ablation_v1/STATE.md`；验收：`outputs/ablation_v1/verify_report.json`",
        "",
        "## 七、未解决问题与后续",
        "",
        "- 首轮 CTRL/CORE/CORE_TS 未保存测试集按报告区分层证据；为遵守“首轮只读、不重测”，本次未为其重跑推理，报告分层表中明确标为缺口。",
        "- 本轮仅种子 2025 与单次训练；95% 区间来自给定种子下测试期时间块自助法，未覆盖训练随机性、未校正多重比较，不构成确认性显著性结论。",
        "- TPLUS/SPLUS 因原生分支维度不同导致参数量不同；这是设计规定，解释时需与屏蔽列组区分。",
        "- 后续可补：种子 2026/2027、延长训练、真实发布时间口径、移动性 M（需授权数据）、多报告区分层证据补齐。",
        "",
        "## 八、复现命令",
        "",
        "```powershell",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe TRAE_HANDOFF/verify_training.py",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe TRAE_ABLATION/plan.py --root .",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe TRAE_ABLATION/test_plan.py",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py audit --phase " + phase,
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py smoke --phase " + phase,
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py fit --phase " + phase + " --seed 2025 --resume",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py freeze --phase " + phase + " --seed 2025",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py evaluate --phase " + phase + " --seed 2025",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py report --phase " + phase + " --seed 2025",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py verify --phase " + phase + " --seed 2025",
        "```",
        "",
    ]
    ac.atomic_text(ABL_REPORTS / "summary.md", "\n".join(lines))
    ac.refresh_state(phase, current="report 完成", note=f"summary.md / comparison.csv / paired figures 已生成 phase={phase}",
                     extra_lines=[f"- 报告：reports/summary.md rows={len(rows)} main_pairs={len(main)} figures=figures/gains_{tag}*.svg"])
    print(f"[report] wrote comparison rows={len(rows)} summary={ABL_REPORTS/'summary.md'}", flush=True)
    return {"phase": phase, "comparison_rows": len(rows), "paired_rows": len(main), "figures": [f"figures/gains_{tag}.svg", f"figures/gains_{tag}_b14.svg", f"figures/gains_{tag}_b56.svg"]}


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------
def cmd_verify(phase: str = "all", seed: int = 2025) -> dict:
    import traceback
    ABL_ROOT.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []

    def add(name: str, passed: bool, detail: object = "") -> None:
        items.append({"name": name, "passed": bool(passed), "detail": detail})

    def run_check(name: str, fn) -> None:
        try:
            ok, detail = fn()
            add(name, ok, detail)
        except Exception as exc:  # noqa: BLE001
            add(name, False, f"exception: {exc!r} | {traceback.format_exc(limit=2)}")

    target = ac.phase_experiments(phase)
    new_exps = [e for e in target if SPECS[e]["phase"] != "reuse"]
    tag = "A" if phase == "A" else "all"
    fname = "freeze_A.json" if phase == "A" else "freeze_all.json"

    def c_plan():
        plans = plan_mod.check(plan_mod.make())
        plan_mod.audit(ac.ROOT, plans)
        return bool(len(plans) == 17 and len(plan_mod.pairs()) == 16 and len(SPECS) == 17), \
            {"specs": len(plans), "pairs": len(plan_mod.pairs())}

    run_check("plan_specs_and_first_round_audit", c_plan)

    def c_reference():
        fb = ac.read_json(sc.OUT / "first_batch.json")
        fr = ac.read_json(sc.OUT / "freeze.json")
        sig = ac.read_json(sc.PROCESSED_STUDY / "native" / "signatures.json")
        ok = all(fb[k] == v for k, v in REFERENCE.items()) and fr["split_signature"] == REFERENCE["split_signature"]
        ok &= fr["data_signature"] == REFERENCE["data_signature"] and fr["target_signature"] == REFERENCE["target_signature"]
        ok &= sig["data_signature"] == REFERENCE["data_signature"] and sig["split_signature"] == REFERENCE["split_signature"]
        return bool(ok), {"data": REFERENCE["data_signature"][:12], "split": REFERENCE["split_signature"][:12],
                          "target": REFERENCE["target_signature"][:12], "split_counts": fb["split_counts"]}

    run_check("reference_and_split_signatures", c_reference)

    def c_audit_baseline():
        audit = ac.read_json(ABL_ROOT / "audit.json")
        cur = cache_baseline()
        same = audit.get("cache_baseline") == cur
        alloc = audit["allocation_and_features"]
        ok = (audit.get("passed") is True and same and audit["endpoints"]["passed"] and audit["synthetic_u"]["passed"]
              and alloc["area_cache_scaling_check"]["passed"]
              and all(v["conserved"] for v in alloc["conservation"].values())
              and alloc["W0_impact"]["raw_area_vs_mean3"]["c_a_all_identical"]
              and alloc["W0_impact"]["raw_area_vs_mean3"]["p_channels_with_difference"] > 0
              and alloc["W0_impact"]["raw_area_vs_mean3"]["r_channels_with_difference"] > 0)
        return bool(ok), {"audit_passed": audit.get("passed"), "first_round_cache_unchanged": same,
                          "conservation": {k: v["max_rd_sum_error"] for k, v in alloc["conservation"].items()},
                          "fallback": alloc["fallback"], "rd_strata": alloc["rd_strata"],
                          "area_cache_scale_max_err": alloc["area_cache_scaling_check"]["max_abs_error"],
                          "synthetic_u": {"residuals": audit["synthetic_u"]["residuals"], "mean": audit["synthetic_u"]["mean3_residual_mean"],
                                          "u": audit["synthetic_u"]["u_ddof0"]}}

    run_check("audit_evidence_and_readonly_cache", c_audit_baseline)

    def c_views():
        details = {}
        ok = True
        for exp in new_exps:
            sp = SPECS[exp]
            p = ac.ABL_VIEWS / exp / "dataset_manifest.json"
            m = ac.read_json(p)
            fresh = ac._stage_manifest(exp)
            widths = {b: len(sp["channels"][b]) for b in sp["channels"]}
            branches = m["branches"]
            cond = (m["view_signature"] == fresh["view_signature"] and m["allocation"] == sp["allocation"]
                    and all(branches[b]["columns"] == sp["channels"][b] for b in sp["channels"])
                    and branches["fast"]["count"] == widths["fast"]
                    and m["zero_fast_indices"] == sp["zero_fast_indices"] and m["zero_fast"] == sp["zero_fast"]
                    and not any(c.startswith(("M_", "m_")) for cols in sp["channels"].values() for c in cols))
            if exp in ("TPLUS", "SPLUS"):
                cond &= widths["fast"] == 72 and widths["temporal"] == (24 if exp == "TPLUS" else 14)
                cond &= widths["socioeconomic"] == (30 if exp == "SPLUS" else 26) and not sp["zero_fast"]
            else:
                cond &= widths == {"fast": 72, "temporal": 14, "socioeconomic": 26, "static": 21}
            if exp == "AREA_NO_U":
                cond &= (branches["fast"]["cache_path"] == "model_cache/area/fast.npy" and widths["fast"] == 72
                         and sp["allocation"] == "area" and sp["zero_fast"] == ["p_sd_d7", "p_sd_err", "r_sd_d7", "r_sd_err"])
            elif sp["allocation"] == "mean3":
                cond &= branches["fast"]["cache_path"] == "model_cache/mean3/fast.npy"
            details[exp] = {"ok": bool(cond), "allocation": m["allocation"], "fast_cache": branches["fast"]["cache_path"],
                            "widths": widths, "zero_fast": m["zero_fast"], "view_signature": m["view_signature"][:12]}
            ok &= bool(cond)
        return bool(ok), details

    run_check("stage_views_and_AREA_NO_U_contract", c_views)

    def c_smoke():
        sm = ac.read_json(ABL_SMOKE / "smoke_report.json")
        ok = bool(sm.get("passed") and sm.get("core_adapter_parity", {}).get("passed")
                  and sm.get("test_predictions_generated") is False and sm.get("formal_directories_written") is False
                  and "test" not in sm.get("predictions_generated_splits", []))
        det = {"passed": sm.get("passed"), "core_parity_diff": sm.get("core_adapter_parity", {}).get("max_abs_logit_diff"),
               "test_predictions_generated": sm.get("test_predictions_generated"), "groups": {}}
        for exp in new_exps:
            e = sm.get("experiments", {}).get(exp)
            if e is None:
                ok = False; det["groups"][exp] = "missing"; continue
            cond = (e.get("mask_assertions", {}).get("all_passed") and e.get("perturbation_invariance", {}).get("passed")
                    and e.get("forward_backward", {}).get("passed") and e.get("resume_check", {}).get("passed")
                    and e.get("reload_check", {}).get("passed") and "test" not in e.get("used_splits", [])
                    and e.get("zero_fast") == SPECS[exp]["zero_fast"]
                    and e.get("mask_assertions", {}).get("wrong_axis_rejected"))
            if exp == "AREA_NO_U":
                cond &= bool(e.get("cache_crossuse_check", {}).get("passed"))
            det["groups"][exp] = {"ok": bool(cond), "zero_masked": len(e.get("zero_fast", [])),
                                  "perturb_diff": e.get("perturbation_invariance", {}).get("max_abs_logit_diff"),
                                  "resume_param_diff": e.get("resume_check", {}).get("max_abs_parameter_diff"),
                                  "reload_diff": e.get("reload_check", {}).get("max_abs_logit_diff")}
            ok &= bool(cond)
        return bool(ok), det

    run_check("smoke_mask_evidence_and_core_parity", c_smoke)

    freeze = {}

    def c_freeze():
        nonlocal freeze
        p = ABL_ROOT / fname
        freeze = ac.read_json(p)
        first_freeze = ac.read_json(sc.OUT / "freeze.json")
        ok = set(target) <= set(freeze.get("runs", {})) and freeze.get("phase") == phase and freeze.get("seed") == seed
        frozen_cv = freeze.get("code_version", {})
        frozen_hash = frozen_cv.get("hash")
        cur_cv = ac.code_version()
        ok &= frozen_hash is not None and isinstance(frozen_cv.get("files"), dict) and len(frozen_cv["files"]) > 0
        det = {"freeze_file": fname, "entries": len(freeze.get("runs", {})), "frozen_local": freeze.get("frozen_local"),
               "frozen_training_code_hash": frozen_hash, "current_tooling_code_hash": cur_cv["hash"],
               "new": {}, "reuse": {}}
        if cur_cv["hash"] != frozen_hash:
            patch_path = ABL_ROOT / "post_freeze_patch.json"
            patch_ok = patch_path.exists()
            changed = {k for k in (set(cur_cv["files"]) | set(frozen_cv.get("files", {})))
                       if cur_cv["files"].get(k) != frozen_cv.get("files", {}).get(k)}
            if patch_ok:
                p = ac.read_json(patch_path)
                patch_ok &= (p.get("frozen_training_code_hash") == frozen_hash
                             and p.get("current_tooling_code_hash") == cur_cv["hash"]
                             and p.get("old_file_sha256") == frozen_cv["files"].get("src/ablation_train.py")
                             and p.get("new_file_sha256") == cur_cv["files"].get("src/ablation_train.py")
                             and set(p.get("changed_files", [])) == changed and changed <= {"src/ablation_train.py"})
            det["post_freeze_patch"] = {"documented": bool(patch_ok), "changed_files": sorted(changed)}
            ok &= bool(patch_ok)
        for exp in target:
            fr = freeze["runs"].get(exp)
            if fr is None:
                ok = False; continue
            if SPECS[exp]["phase"] == "reuse":
                f1 = first_freeze["runs"][exp]
                cond = (fr["run_signature"] == f1["run_signature"] and fr["best_sha256"] == f1["best_sha256"]
                        and abs(float(fr["threshold"]) - float(f1["threshold"])) <= 1e-12)
                det["reuse"][exp] = {"ok": bool(cond), "sha": fr["best_sha256"][:12], "threshold": fr["threshold"]}
                ok &= bool(cond)
            else:
                view = ac.AblationView(exp)
                # 用冻结时的训练代码版本重放签名；评价工具补丁不改变运行签名
                orig_code_version = ac.code_version
                try:
                    ac.code_version = lambda: freeze["code_version"]
                    sig = ac.compute_run_signature(exp, view, seed)
                finally:
                    ac.code_version = orig_code_version
                run_dir = ABL_ROOT / fr["run_dir"]
                conf = ac.read_json(run_dir / "config.json")
                cond = (sig == fr["run_signature"] == conf["run_signature"]
                        and ac.sha_file(run_dir / "best_model.pt") == fr["best_sha256"]
                        and abs(float(fr["threshold"]) - float(ac.read_json(run_dir / "validation_metrics.json")["decision_threshold"])) <= 1e-8
                        and fr["zero_fast_indices"] == SPECS[exp]["zero_fast_indices"]
                        and fr["zero_fast"] == SPECS[exp]["zero_fast"]
                        and fr["allocation"] == SPECS[exp]["allocation"]
                        and fr["signatures"]["code_version_hash"] == frozen_hash
                        and conf.get("code_version", {}).get("hash") == frozen_hash
                        and conf.get("code_version", {}).get("files") == freeze["code_version"]["files"])
                det["new"][exp] = {"ok": bool(cond), "signature": sig[:12], "sha": fr["best_sha256"][:12],
                                   "threshold": fr["threshold"], "params": fr.get("parameter_count")}
                ok &= bool(cond)
        if phase == "all" and (ABL_ROOT / "freeze_A.json").exists():
            fa = ac.read_json(ABL_ROOT / "freeze_A.json")
            for exp in ac.phase_experiments("A"):
                cond = (fa["runs"][exp]["run_signature"] == freeze["runs"][exp]["run_signature"]
                        and fa["runs"][exp]["best_sha256"] == freeze["runs"][exp]["best_sha256"]
                        and abs(float(fa["runs"][exp]["threshold"]) - float(freeze["runs"][exp]["threshold"])) <= 1e-12)
                det[f"freeze_A_match_{exp}"] = bool(cond)
                ok &= bool(cond)
        return bool(ok), det

    run_check("frozen_versions_signatures_and_hashes", c_freeze)

    def c_runs():
        details = {}
        ok = True
        frozen_ts = pd.Timestamp(freeze.get("frozen_local")) if freeze else None
        for exp in new_exps:
            fr = freeze["runs"][exp]
            rd = ABL_ROOT / fr["run_dir"]
            required = ["config.json", "training_log.csv", "best_model.pt", "last.pt", "validation_metrics.json",
                        "reload_check.json", "test_metrics.json", "loss_by_origin.csv", "model_report.json"]
            files_ok = all((rd / f).is_file() for f in required)
            if not files_ok:
                ok = False; details[exp] = f"missing files: {[f for f in required if not (rd/f).is_file()]}"; continue
            conf = ac.read_json(rd / "config.json")
            rep = ac.read_json(rd / "model_report.json")
            val = ac.read_json(rd / "validation_metrics.json")
            tm = ac.read_json(rd / "test_metrics.json")
            reload = ac.read_json(rd / "reload_check.json")
            logs = pd.read_csv(rd / "training_log.csv")
            cond = True
            cond &= conf["experiment"] == exp and conf["seed"] == seed and conf["mode"] == "formal"
            cond &= conf["allocation"] == SPECS[exp]["allocation"] and conf["channels"] == SPECS[exp]["channels"]
            cond &= conf["zero_fast_indices"] == SPECS[exp]["zero_fast_indices"] and conf["zero_fast"] == SPECS[exp]["zero_fast"]
            cond &= conf["mask_contract"]["channel_axis"] == ac.MASK_AXIS and not conf["mask_contract"]["non_inplace"] is False
            cond &= conf["data_signature"] == REFERENCE["data_signature"] and conf["split_signature"] == REFERENCE["split_signature"]
            cond &= conf["target_signature"] == REFERENCE["target_signature"]
            cond &= rep["status"] == "complete" and rep["run_signature"] == fr["run_signature"]
            cond &= rep["split_counts"] == {"train": 2394, "validation": 457, "test": 544}
            cond &= rep["parameter_count"] > 0 and rep["parameter_count"] == int(rep["parameter_count"])
            epochs = logs["epoch"].astype(int).tolist()
            cond &= epochs == list(range(1, len(epochs) + 1)) and 1 <= len(epochs) <= EPOCHS
            cond &= all(np.isfinite(logs[c].to_numpy(dtype=float)).all() for c in ("train_nll", "validation_nll", "learning_rate", "elapsed_seconds"))
            cond &= 1 <= int(rep["best_epoch"]) <= len(epochs) and rep["stop_reason"] in ("early_stopping", "max_epochs")
            if rep["stop_reason"] == "early_stopping":
                cond &= (len(epochs) - int(rep["best_epoch"])) >= PATIENCE
            else:
                cond &= len(epochs) == EPOCHS
            cond &= abs(float(rep["best_validation_nll"]) - float(val["area_weighted_nll"])) <= 1e-5
            cond &= int(val["n_sequences"]) == 457 and abs(float(val["decision_threshold"]) - float(fr["threshold"])) <= 1e-8
            cond &= bool(reload.get("passed")) and float(reload.get("max_abs_diff", 1.0)) <= 1e-5
            cond &= int(tm["n_sequences"]) == 544 and abs(float(tm["decision_threshold"]) - float(fr["threshold"])) <= 1e-8
            cond &= ac.sha_file(rd / "best_model.pt") == fr["best_sha256"]
            # 冻结先于测试：时间戳与文件 mtime 双重核对
            if frozen_ts is not None and rep.get("test_evaluated_local"):
                cond &= pd.Timestamp(rep["test_evaluated_local"]) >= frozen_ts
                cond &= (rd / "test_metrics.json").stat().st_mtime + 1.0 >= (ABL_ROOT / fname).stat().st_mtime
            details[exp] = {"ok": bool(cond), "epochs": len(epochs), "stop_reason": rep["stop_reason"],
                            "best_epoch": rep["best_epoch"], "threshold": float(fr["threshold"])}
            ok &= bool(cond)
        return bool(ok), details

    run_check("new_runs_training_contract_reload_and_freeze_before_test", c_runs)

    def c_origins_and_metrics():
        fname_map = "origins_A.json" if phase == "A" else "origins_all.json"
        mapping = ac.read_json(ABL_ROOT / fname_map)
        comp_weight_sum = None
        details = {}
        ok = set(mapping) == set(target) and len(set((ABL_ROOT / v).resolve() for v in mapping.values())) == len(mapping)
        if phase == "A":
            ok &= set(mapping) == set(ac.reuse_experiments()) | set(ac.new_experiments("A"))
        core_view = ac.AblationView("CORE")
        for exp in target:
            fr = freeze["runs"][exp]
            rd = ABL_ROOT / fr["run_dir"]
            tm = ac.read_json(rd / "test_metrics.json")
            df = pd.read_csv((ABL_ROOT / mapping[exp]).resolve(), encoding="utf-8-sig")
            od = _check_origin_df(df)
            cond = True
            diff = abs(od["recon_nll"] - float(tm["area_weighted_nll"]))
            cond &= diff <= 1e-5 * max(1.0, abs(float(tm["area_weighted_nll"])))
            cond &= int(tm["n_sequences"]) == 544
            cond &= abs(float(tm["decision_threshold"]) - float(fr["threshold"])) <= 1e-8
            cond &= abs(od["weight_sum_min"] - od["weight_sum_max"]) <= 1e-6
            cond &= abs(df["weight_sum"].iloc[0] - core_view.weight_sum) <= 1e-4 * core_view.weight_sum
            cond &= abs(od["total_weight_sum"] - float(tm["area_weight_sum"])) <= 1e-5 * abs(float(tm["area_weight_sum"]))
            if comp_weight_sum is None:
                comp_weight_sum = df["weight_sum"].to_numpy(dtype=np.float64)
            else:
                cond &= bool(np.allclose(comp_weight_sum, df["weight_sum"].to_numpy(dtype=np.float64), rtol=1e-9, atol=1e-8))
            details[exp] = {"ok": bool(cond), "rows": od["rows"], "recon_nll": od["recon_nll"], "test_nll": float(tm["area_weighted_nll"]),
                            "abs_diff": diff, "weight_sum": od["total_weight_sum"]}
            ok &= bool(cond)
        return bool(ok), details

    run_check("origins_544_dates_weights_and_nll_recompute", c_origins_and_metrics)

    def c_paired():
        fname_map = "origins_A.json" if phase == "A" else "origins_all.json"
        mp = ABL_ROOT / fname_map
        mapping = ac.read_json(mp)
        files = {k: str((mp.parent / v).resolve()) for k, v in mapping.items()}
        expected_rows = 10 if phase == "A" else 17
        details = {}
        ok = True
        for block, suffix in ((28, ""), (14, "_b14"), (56, "_b56")):
            out = ABL_REPORTS / f"paired_{tag}{suffix}.csv"
            cond = out.is_file()
            if cond:
                df = pd.read_csv(out, encoding="utf-8-sig")
                expected = _paired_module().evaluate(files, phase=phase, block=block)
                cond &= len(df) == expected_rows == len(expected)
                cond &= list(df.columns) == ["factor", "without", "with_factor", "block_origins", "gain", "low95", "high95"]
                cond &= all(int(x) == block for x in df["block_origins"].tolist())
                if cond:
                    for i, row in enumerate(expected):
                        r = df.iloc[i]
                        if str(r["factor"]) != str(row["factor"]) or str(r["without"]) != str(row["without"]) or str(r["with_factor"]) != str(row["with_factor"]):
                            cond = False; break
                        for k in ("gain", "low95", "high95"):
                            if not np.isclose(float(r[k]), float(row[k]), rtol=1e-12, atol=1e-12):
                                cond = False; break
                        if not cond:
                            break
                if cond:
                    pairs_wo = {(str(r["without"]), str(r["with_factor"])) for _, r in df.iterrows()}
                    expected_pairs = {(a, b) for a, b, _ in PAIRS if a in mapping and b in mapping}
                    cond &= expected_pairs <= pairs_wo and ("interaction", "interaction") in pairs_wo
                details[f"block_{block}"] = {"ok": bool(cond), "rows": int(len(df)) if out.is_file() else 0, "file": out.name}
            else:
                details[f"block_{block}"] = {"ok": False, "error": f"missing {out.name}"}
            ok &= bool(cond)
        pin = ABL_REPORTS / f"paired_inputs_{phase}.json"
        ok &= pin.is_file()
        if pin.is_file():
            ph = ac.read_json(pin)
            ok &= ph.get("mapping_sha256") == ac.sha_file(mp)
            for k, v in ph.get("origin_files", {}).items():
                ok &= ac.sha_file((mp.parent / mapping[k]).resolve()) == v["sha256"]
        return bool(ok), details

    run_check("paired_tables_16plus1_or_9plus1_and_sensitivity", c_paired)

    def c_reports():
        comp = pd.read_csv(ABL_REPORTS / "comparison.csv")
        ok = len(comp) == len(target) and set(comp["experiment"]) == set(target)
        details = {"comparison_rows": int(len(comp))}
        for exp in target:
            row = comp.loc[comp["experiment"] == exp].iloc[0]
            fr = freeze["runs"][exp]
            rd = ABL_ROOT / fr["run_dir"]
            tm = ac.read_json(rd / "test_metrics.json")
            cond = abs(float(row["test_area_weighted_nll"]) - float(tm["area_weighted_nll"])) <= 1e-12
            cond &= abs(float(row["test_brier"]) - float(tm["brier"])) <= 1e-12
            cond &= abs(float(row["test_pr_auc"]) - float(tm["pr_auc"])) <= 1e-12
            cond &= abs(float(row["test_f1"]) - float(tm["f1"])) <= 1e-12
            cond &= abs(float(row["decision_threshold"]) - float(fr["threshold"])) <= 1e-12
            cond &= bool(row["reused"]) == (SPECS[exp]["phase"] == "reuse")
            cond &= row["allocation"] == SPECS[exp]["allocation"]
            zf_cell = "" if pd.isna(row["zero_fast"]) else str(row["zero_fast"])
            cond &= zf_cell == " ".join(SPECS[exp]["zero_fast"])
            ok &= bool(cond)
        sum_path = ABL_REPORTS / "summary.md"
        ok &= sum_path.is_file() and sum_path.stat().st_size > 1000
        txt = sum_path.read_text(encoding="utf-8")
        ok &= all(k in txt for k in ("探索性", "不作因果", "block=28", "无报告区", "缺口", "代码改动"))
        figs = [ABL_REPORTS / f"figures/gains_{tag}{s}.svg" for s in ("", "_b14", "_b56")]
        ok &= all(p.is_file() and "<svg" in p.read_text(encoding="utf-8") and "▲" not in p.read_text(encoding="utf-8") for p in figs)
        ok &= all(("low95" in p.read_text(encoding="utf-8") or "<line" in p.read_text(encoding="utf-8")) for p in figs)
        strata_p = ABL_REPORTS / f"strata_{tag}.csv"
        ok &= strata_p.is_file()
        if strata_p.is_file():
            sd = pd.read_csv(strata_p)
            for exp in target:
                sub = sd.loc[sd["experiment"] == exp]
                if SPECS[exp]["phase"] == "reuse":
                    ok &= len(sub) == 3 and sub["nll"].isna().all() and sub["evidence"].str.contains("gap").all()
                else:
                    ok &= len(sub) == 3 and sub["nll"].notna().all()
        det_path = ABL_REPORTS / f"paired_detail_{tag}.csv"
        ok &= det_path.is_file() and len(pd.read_csv(det_path)) == (10 if phase == "A" else 17)
        details["summary_bytes"] = int(sum_path.stat().st_size) if sum_path.is_file() else 0
        details["figures"] = [p.name for p in figs if p.is_file()]
        return bool(ok), details

    run_check("reports_comparison_summary_svg_and_strata", c_reports)

    def c_first_round_script():
        r = subprocess.run([sys.executable, str(ac.ROOT / "TRAE_HANDOFF" / "verify_training.py")],
                           cwd=str(ac.ROOT), capture_output=True, text=True)
        return bool(r.returncode == 0 and "PASSED" in (r.stdout or "")), {"returncode": r.returncode, "stdout_tail": (r.stdout or "").strip().splitlines()[-2:]}

    run_check("first_round_verify_training_still_passes", c_first_round_script)

    failures = [i for i in items if not i["passed"]]
    report = {
        "schema": "ablation_v1_verify_v1", "stage": "ablation_v1", "phase": phase, "seed": seed,
        "timestamp_local": ac.now_iso(), "passed": len(failures) == 0,
        "items": items, "failures": [{"name": f["name"], "detail": f["detail"]} for f in failures],
        "summary": f"{len(items) - len(failures)}/{len(items)} checks passed",
    }
    ac.write_json(ABL_ROOT / "verify_report.json", report)
    if failures:
        extra = ["- **未通过项**："] + [f"  - `{f['name']}`: {str(f['detail'])[:400]}" for f in failures]
        ac.refresh_state(phase, current="verify 未通过", note=f"{report['summary']}", extra_lines=extra)
        print(f"[verify] FAILED {report['summary']}", flush=True)
        for f in failures:
            print(f"  FAIL {f['name']}: {str(f['detail'])[:500]}", flush=True)
    else:
        ac.refresh_state(phase, current="verify 全部通过", note=report["summary"],
                         extra_lines=[f"- 验收：{report['summary']}，报告 `outputs/ablation_v1/verify_report.json`"])
        print(f"[verify] PASSED {report['summary']}", flush=True)
    return report
