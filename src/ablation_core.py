"""第二阶段单项消融共享模块：计划/视图/生产加载/屏蔽/签名/状态。

只读复用首轮 study_v1 缓存与产物；本阶段产物写入 outputs/ablation_v1/ 与
data/processed/ablation_v1/。不改写首轮目录，不复制共享大缓存。
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import study_core as sc  # noqa: E402
import common_utils as cu  # noqa: E402

ABL_ROOT = ROOT / "outputs" / "ablation_v1"
ABL_DATA = ROOT / "data" / "processed" / "ablation_v1"
ABL_VIEWS = ABL_DATA / "views"
ABL_RUNS = ABL_ROOT / "runs"
ABL_SMOKE = ABL_ROOT / "smoke"
ABL_REPORTS = ABL_ROOT / "reports"
ABL_LOGS = ABL_ROOT / "logs"
STATE_PATH = ABL_ROOT / "STATE.md"
ABLATION_DIR = ROOT / "TRAE_ABLATION"
REFERENCE = json.loads((ABLATION_DIR / "reference.json").read_text(encoding="utf-8"))
REUSE = ("CTRL", "CORE", "CORE_TS")
MODEL_WIDTH = 24
EPOCHS = 20
EFFECTIVE_BATCH = 16
PHYSICAL_BATCH = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
PATIENCE = 8
MIN_DELTA = 1e-4
GRAD_CLIP_NORM = 5.0
SCHED_FACTOR = 0.5
SCHED_PATIENCE = 2
SCHED_THRESHOLD = 1e-4
SCHED_MIN_LR = 1e-6
USE_AMP = False
AMP_DTYPE = "bfloat16"
MASK_LAYOUT = "B,lookback,H,W,C"
MASK_AXIS = 4


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


plan_mod = _load_module("ablation_plan", ABLATION_DIR / "plan.py")
SPECS = plan_mod.check(plan_mod.make())
PAIRS = plan_mod.pairs()
base = _load_module("study_v1_trainer", ROOT / "3_train_main_model.py")

# 断言首轮训练常量与本阶段一致（不修改首轮实现）
assert base.MODEL_WIDTH == MODEL_WIDTH and base.EPOCHS == EPOCHS
assert base.EFFECTIVE_BATCH == EFFECTIVE_BATCH and base.PHYSICAL_BATCH == PHYSICAL_BATCH
assert base.SEED == 2025 and base.USE_AMP is False

CACHE_META = json.loads((sc.PROCESSED_STUDY / "model_cache" / "common" / "meta.json").read_text(encoding="utf-8"))
SCALERS = json.loads((sc.OUT / "audit" / "scalers.json").read_text(encoding="utf-8"))
SPLIT_DF = base.SPLIT_DF
FRAMES = base.FRAMES
T_N_FRAMES = int(CACHE_META["grid"]["n_frames"])
LOOKBACK = int(sc.LOOKBACK_FRAMES)
TARGET_FRAMES = int(sc.TARGET_FRAMES)
REGISTRY = sc.read_channel_registry()
CH_TRANSFORM = dict(zip(REGISTRY["channel"], REGISTRY["transform"]))
CH_MASK = {c: ("" if pd.isna(m) else str(m).strip()) for c, m in zip(REGISTRY["channel"], REGISTRY["mask"])}
FIRST_VIEW_SIGS = json.loads((sc.OUT / "audit" / "views.json").read_text(encoding="utf-8"))["views"]

now_iso = lambda: pd.Timestamp.now().isoformat()
sha_file = sc.sha256_file
write_json = cu.write_atomic_json


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def phase_experiments(phase: str) -> list[str]:
    if phase not in ("A", "all"):
        raise ValueError(f"phase 必须为 A 或 all: {phase}")
    order = list(SPECS)
    # 始终包含首轮复用对照（CTRL/CORE/CORE_TS，只读复用，不参与新增训练队列）
    return [n for n in order if SPECS[n]["phase"] in ("reuse", "A") or (phase == "all" and SPECS[n]["phase"] == "B")]


def new_experiments(phase: str) -> list[str]:
    return [n for n in phase_experiments(phase) if SPECS[n]["phase"] != "reuse"]


def reuse_experiments() -> list[str]:
    return list(REUSE)


def code_version() -> dict:
    files = [
        "src/ablation_core.py", "src/ablation_audit.py", "src/ablation_train.py",
        "tools/run_ablation.py", "TRAE_ABLATION/plan.py", "3_train_main_model.py",
        "src/study_core.py", "src/common_utils.py",
    ]
    hashes = {f: sha_file(ROOT / f) for f in files if (ROOT / f).exists()}
    return {"schema": "ablation_v1_code_v1", "files": hashes, "hash": sc.sha256_json(hashes)}


# ---------------------------------------------------------------------------
# 阶段视图（只引用首轮只读缓存，不复制大文件）
# ---------------------------------------------------------------------------
def _stage_manifest(name: str) -> dict:
    spec = SPECS[name]
    assert spec["phase"] != "reuse"
    alloc = spec["allocation"]
    cache_channels = CACHE_META["channels"]
    branches = {}
    for b in ("fast", "temporal", "socioeconomic", "static"):
        cols = list(spec["channels"][b])
        all_cols = list(cache_channels[b])
        missing = [c for c in cols if c not in all_cols]
        if missing:
            raise ValueError(f"{name}.{b} 不在首轮缓存通道: {missing}")
        idxs = [all_cols.index(c) for c in cols]
        if b == "fast":
            path = f"model_cache/{alloc}/fast.npy"
        else:
            path = CACHE_META["common_paths"][b]
        scaler_src = SCALERS["fast"][alloc] if b == "fast" else SCALERS[b]
        scaler_stats = {}
        for c in cols:
            if c not in scaler_src:
                raise ValueError(f"{name}.{b}.{c} 缺少缩放统计")
            scaler_stats[c] = scaler_src[c]
        branches[b] = {
            "columns": cols, "indices": idxs, "count": len(cols),
            "cache_path": path, "cache_shape": list(CACHE_META["shapes"][b]),
            "dtype": "float32", "transforms": {c: CH_TRANSFORM[c] for c in cols},
            "masks": {c: CH_MASK[c] for c in cols if CH_MASK[c]},
            "scaler_stats": scaler_stats,
        }
    if name == "AREA_NO_U":
        assert alloc == "area" and len(spec["channels"]["fast"]) == 72
        assert branches["fast"]["cache_path"] == "model_cache/area/fast.npy"
        assert spec["zero_fast"] == ["p_sd_d7", "p_sd_err", "r_sd_d7", "r_sd_err"]
    sig_payload = {
        "schema": "ablation_v1_view_v1", "experiment": name, "phase": spec["phase"],
        "base": spec["base"], "allocation": alloc, "mobility": "none",
        "channels": {b: branches[b]["columns"] for b in branches},
        "transforms": {b: branches[b]["transforms"] for b in branches},
        "zero_fast_indices": list(spec["zero_fast_indices"]), "zero_fast": list(spec["zero_fast"]),
        "mask": {"position": "after_scaling_before_learned_layers", "fast_layout": MASK_LAYOUT,
                 "axis": MASK_AXIS, "non_inplace": True, "columns": list(spec["zero_fast"])},
        "active": spec["active"], "total": spec["total"],
        "cache_paths": {b: branches[b]["cache_path"] for b in branches},
        "data_signature": REFERENCE["data_signature"], "split_signature": REFERENCE["split_signature"],
        "target_signature": REFERENCE["target_signature"],
        "base_view_signature": FIRST_VIEW_SIGS.get(SPECS[name]["base"], {}).get("view_signature"),
    }
    view_sig = sc.sha256_json(sig_payload)
    manifest = {
        "schema": "ablation_v1_view_manifest_v1", "experiment": name,
        "phase": spec["phase"], "base": spec["base"], "allocation": alloc, "mobility": "none",
        "zero_fast_indices": list(spec["zero_fast_indices"]), "zero_fast": list(spec["zero_fast"]),
        "active_channels": int(spec["active"]), "channel_total": int(spec["total"]),
        "mask_contract": {
            "application_point": "缩放/缺失处理之后、所有可学习层之前；训练/验证/测试/重载共用 forward_model 一处",
            "fast_tensor_layout": MASK_LAYOUT, "channel_axis": MASK_AXIS,
            "api": "TRAE_ABLATION.plan.mask_batch(fast, axis=4, spec)",
            "non_inplace": True, "zero_fast_indices": list(spec["zero_fast_indices"]),
            "zero_fast_columns": list(spec["zero_fast"]),
            "note": "X 与 Q 永不屏蔽；其余分支、目标、掩码和权重不变",
        },
        "branches": branches,
        "channel_order_source": "TRAE_ABLATION/channels.csv (order asc)",
        "missing_policy": {
            "fast_dynamic_invalid": "缩放后按 Q 掩码归零；画布非市域与无效格为 0",
            "AREA_NO_U": "allocation=area 使用首轮 W0 场景的 72 列缩放缓存；U 不在 area 中定义，4 个已知禁用槽在缩放后置零并逐列留痕",
            "cache_reuse": "直接只读映射 data/processed/study_v1/model_cache；禁止复制或原地写入",
        },
        "grid": CACHE_META["grid"],
        "signatures": {
            "data_signature": REFERENCE["data_signature"], "split_signature": REFERENCE["split_signature"],
            "target_signature": REFERENCE["target_signature"], "view_signature": view_sig,
        },
        "view_signature": view_sig,
    }
    return manifest


def ensure_stage_view(name: str) -> dict:
    manifest = _stage_manifest(name)
    path = ABL_VIEWS / name / "dataset_manifest.json"
    if path.exists():
        old = read_json(path)
        if old.get("view_signature") != manifest["view_signature"]:
            raise RuntimeError(f"{name} 所见视图签名与现有阶段清单不同，拒绝静默覆盖: {path}")
        return old
    write_json(path, manifest)
    return manifest


def ensure_views_for(phase: str) -> dict[str, str]:
    ABL_DATA.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in new_experiments(phase):
        ensure_stage_view(name)
        paths[name] = str((ABL_VIEWS / name / "dataset_manifest.json").relative_to(ROOT))
    return paths


# ---------------------------------------------------------------------------
# 生产视图加载（与首轮 ViewData 等价，另记录屏蔽契约）
# ---------------------------------------------------------------------------
_FAST_PIN_CACHE: dict[tuple, torch.Tensor] = {}


class AblationView:
    def __init__(self, experiment: str) -> None:
        if experiment not in SPECS:
            raise KeyError(f"未知消融实验 {experiment}")
        self.experiment = experiment
        self.spec = SPECS[experiment]
        self.reused = self.spec["phase"] == "reuse"
        if self.reused:
            manifest_path = sc.VIEWS / experiment / "dataset_manifest.json"
            self.manifest = read_json(manifest_path)
            for b in ("fast", "temporal", "socioeconomic", "static"):
                if self.manifest["branches"][b]["columns"] != self.spec["channels"][b]:
                    raise ValueError(f"{experiment}.{b} 与 plan 通道顺序不符")
            if self.manifest["allocation"] != self.spec["allocation"]:
                raise ValueError(f"{experiment} allocation 与 plan 不符")
            self.view_signature = self.manifest["view_signature"]
            self.manifest_path_rel = str(manifest_path.relative_to(ROOT)).replace("\\", "/")
        else:
            self.manifest = ensure_stage_view(experiment)
            self.view_signature = self.manifest["view_signature"]
            self.manifest_path_rel = str((ABL_VIEWS / experiment / "dataset_manifest.json").relative_to(ROOT)).replace("\\", "/")
        sigs = self.manifest["signatures"]
        for k in ("data_signature", "split_signature", "target_signature"):
            if sigs[k] != REFERENCE[k]:
                raise ValueError(f"{experiment} {k} 与首轮 reference 不一致")
        self.plan = {
            "experiment": experiment, "allocation": self.spec["allocation"], "mobility": "none",
            "channels": self.spec["channels"], "zero_fast_indices": self.spec["zero_fast_indices"],
            "zero_fast": self.spec["zero_fast"], "phase": self.spec["phase"], "base": self.spec["base"],
        }
        br = self.manifest["branches"]
        self.fast_idx = np.asarray(br["fast"]["indices"], dtype=np.int64)
        self.temp_idx = np.asarray(br["temporal"]["indices"], dtype=np.int64)
        self.socio_idx = np.asarray(br["socioeconomic"]["indices"], dtype=np.int64)
        self.static_idx = np.asarray(br["static"]["indices"], dtype=np.int64)
        fast_path = (sc.PROCESSED_STUDY / br["fast"]["cache_path"]).resolve()
        if not fast_path.is_relative_to(sc.PROCESSED_STUDY.resolve()):
            raise ValueError(f"fast 缓存路径越界: {fast_path}")
        for b in ("temporal", "socioeconomic", "static"):
            p = (sc.PROCESSED_STUDY / br[b]["cache_path"]).resolve()
            if not p.is_file():
                raise FileNotFoundError(p)
        self.fast_mm = np.load(fast_path, mmap_mode="r")
        expected = (T_N_FRAMES, int(self.manifest["grid"]["height"]), int(self.manifest["grid"]["width"]), 72)
        if tuple(self.fast_mm.shape) != expected:
            raise ValueError(f"fast 缓存布局应为 {expected}, 实际 {self.fast_mm.shape}")
        cache_fast_cols = CACHE_META["channels"]["fast"]
        if [cache_fast_cols[i] for i in self.fast_idx] != list(self.spec["channels"]["fast"]):
            raise ValueError(f"{experiment} fast 索引与列名不匹配")
        self.fast_identity = bool(len(self.fast_idx) == 72 and np.array_equal(self.fast_idx, np.arange(72)))
        common = sc.PROCESSED_STUDY / "model_cache" / "common"
        temp_mm = np.load(common / "temporal.npy", mmap_mode="r")
        self.temporal_sel = np.asarray(temp_mm[self.temp_idx]) if len(self.temp_idx) else np.zeros((0, T_N_FRAMES), dtype=np.float32)
        socio_mm = np.load(common / "socioeconomic.npy", mmap_mode="r")
        self.socio_sel = np.asarray(socio_mm[self.socio_idx]) if len(self.socio_idx) else np.zeros((0, 5, 1), dtype=np.float32)
        static_mm = np.load(common / "static.npy", mmap_mode="r")
        static_sel = np.asarray(static_mm[self.static_idx]) if len(self.static_idx) else np.zeros((0, 1), dtype=np.float32)
        self.target_mm = np.load(common / "target_canvas.npy", mmap_mode="r")
        self.target_valid_frames = np.load(common / "target_valid_frames.npy")
        self.mask_np = np.load(common / "mask.npy").astype(bool)
        self.weight_np = np.load(common / "analysis_weight.npy").astype(np.float32)
        self.rows = np.load(common / "cell_rows.npy").astype(np.int64)
        self.cols = np.load(common / "cell_cols.npy").astype(np.int64)
        self.use_years = [int(y) for y in CACHE_META["use_years"]]
        self.height = int(self.manifest["grid"]["height"])
        self.width = int(self.manifest["grid"]["width"])
        self.n_cells = int(self.manifest["grid"]["n_effective_cells"])
        self.weight_sum = float((self.mask_np.astype(np.float64) * self.weight_np.astype(np.float64)).sum())
        if self.weight_sum <= 0:
            raise ValueError("analysis_weight 有效权重和必须为正")
        static_canvas = np.zeros((self.height, self.width, len(self.static_idx)), dtype=np.float32)
        if len(self.static_idx):
            static_canvas[self.rows, self.cols, :] = static_sel.T
        self.static_canvas = static_canvas
        self.index = {split: SPLIT_DF.loc[SPLIT_DF["split"].eq(split)].reset_index(drop=True)
                      for split in ("train", "validation", "test")}
        self.allowed_splits_used: set[str] = set()

    def feature_counts(self) -> dict[str, int]:
        return {"fast": len(self.fast_idx), "temporal": len(self.temp_idx),
                "socioeconomic": len(self.socio_idx), "static": len(self.static_idx)}

    def load_batch(self, split: str, positions, device: torch.device) -> dict:
        self.allowed_splits_used.add(split)
        idx = self.index[split]
        rows = idx.iloc[list(positions)]
        B = len(rows)
        if B > PHYSICAL_BATCH:
            raise ValueError(f"物理批量超过 {PHYSICAL_BATCH}: {B}")
        starts = rows["candidate_start_index"].to_numpy(dtype=np.int64)
        targets = starts + LOOKBACK
        if (targets < 0).any() or (targets >= T_N_FRAMES).any():
            raise ValueError("目标帧越界")
        if not self.target_valid_frames[targets].all():
            raise ValueError(f"{split} 存在无完整标签目标帧，禁止填零训练")
        H, W = self.height, self.width
        F = len(self.fast_idx)
        if device.type == "cuda":
            key = (PHYSICAL_BATCH, LOOKBACK, H, W, F)
            if key not in _FAST_PIN_CACHE:
                _FAST_PIN_CACHE[key] = torch.empty(key, dtype=torch.float32, pin_memory=True)
            fast_t = _FAST_PIN_CACHE[key][:B]
            fast_np = fast_t.numpy()
        else:
            fast_t = None
            fast_np = np.empty((B, LOOKBACK, H, W, F), dtype=np.float32)
        if self.fast_identity:
            for i, s in enumerate(starts):
                fast_np[i] = self.fast_mm[s: s + LOOKBACK]
        else:
            idx_fast = self.fast_idx
            for i, s in enumerate(starts):
                for k in range(LOOKBACK):
                    fast_np[i, k] = self.fast_mm[s + k][..., idx_fast]
        temporal_np = np.empty((B, LOOKBACK, len(self.temp_idx)), dtype=np.float32)
        for i, s in enumerate(starts):
            temporal_np[i] = self.temporal_sel[:, s: s + LOOKBACK].T if len(self.temp_idx) else np.zeros((LOOKBACK, 0), dtype=np.float32)
        S = len(self.socio_idx)
        socio_np = np.zeros((B, 2, H, W, S), dtype=np.float32)
        socio_year_idx = np.zeros((B, LOOKBACK), dtype=np.int64)
        if S:
            for i, s in enumerate(starts):
                years = FRAMES[s: s + LOOKBACK].year.to_numpy().astype(int)
                uniq = list(dict.fromkeys(years.tolist()))
                if len(uniq) > 2:
                    raise ValueError(f"28 帧跨年槽位超过 2: {uniq}")
                slots = uniq if len(uniq) == 2 else [uniq[0], uniq[0]]
                ymap = {y: k for k, y in enumerate(uniq)}
                ev = np.array([ymap[y] for y in years], dtype=np.int64)
                if len(uniq) == 1:
                    ev[:] = 0
                socio_year_idx[i] = ev
                y_positions = [self.use_years.index(y) for y in slots]
                vals = self.socio_sel[:, y_positions, :]
                for k in range(2):
                    canvas = np.zeros((H, W, S), dtype=np.float32)
                    canvas[self.rows, self.cols, :] = vals[:, k, :].T
                    socio_np[i, k] = canvas
        static_np = np.ascontiguousarray(np.broadcast_to(self.static_canvas, (B, H, W, len(self.static_idx))).copy())
        target_np = np.empty((B, H, W), dtype=np.float32)
        for i, t in enumerate(targets):
            target_np[i] = np.asarray(self.target_mm[t], dtype=np.float32)
        valid_target = target_np[:, self.mask_np]
        if not np.isfinite(valid_target).all() or (valid_target < 0).any() or (np.abs(valid_target - np.round(valid_target)) > 1e-4).any():
            raise ValueError(f"{split} 目标标签必须为非负整数且有限")
        return {
            "fast": (fast_t.to(device, non_blocking=True) if fast_t is not None else torch.from_numpy(fast_np).to(device)),
            "temporal": torch.from_numpy(temporal_np).to(device),
            "socioeconomic": torch.from_numpy(socio_np).to(device) if S else None,
            "socioeconomic_year_index": torch.from_numpy(socio_year_idx).to(device),
            "static": torch.from_numpy(static_np).to(device) if len(self.static_idx) else None,
            "target_count": torch.from_numpy(target_np).to(device),
            "target_cpu": target_np,
            "mask": torch.from_numpy(self.mask_np).to(device),
            "weight": torch.from_numpy(self.weight_np).to(device),
            "rows": rows,
            "_source_fast_index": self.fast_idx.copy(),
            "_zero_fast_indices": list(self.spec["zero_fast_indices"]),
        }


# ---------------------------------------------------------------------------
# 屏蔽接入（唯一位置：forward_model；训练/验证/测试/重载共用）
# ---------------------------------------------------------------------------
_ORIG_BUILD_MODEL = base.build_model
_ORIG_FORWARD_MODEL = base.forward_model


def apply_fast_mask(batch: dict, spec: dict) -> tuple[dict, bool]:
    """在缩放后、可学习层前屏蔽 fast 禁用列；非原地，返回 (batch_or_copy, changed)。"""
    fast = batch["fast"]
    masked = plan_mod.mask_batch(fast, MASK_AXIS, spec)
    if masked is fast:
        return batch, False
    out = dict(batch)
    out["fast"] = masked
    return out, True


def build_model(view: AblationView):
    model = _ORIG_BUILD_MODEL(view)
    model._ablation_spec = view.spec
    return model


def forward_model(model, batch: dict, device: torch.device, use_amp: bool):
    spec = getattr(model, "_ablation_spec", None)
    if spec is not None:
        batch, _ = apply_fast_mask(batch, spec)
    return _ORIG_FORWARD_MODEL(model, batch, device, use_amp)


# 首轮训练/验证/预测/重载函数统一经此入口，从而共享同一屏蔽与模型构建
base.build_model = build_model
base.forward_model = forward_model


# ---------------------------------------------------------------------------
# 运行签名 / 配置
# ---------------------------------------------------------------------------
def compute_run_signature(exp: str, view: AblationView, seed: int = 2025) -> str:
    spec = SPECS[exp]
    cv = code_version()
    payload = {
        "schema": "ablation_v1_run_v1", "experiment": exp, "seed": int(seed),
        "phase_ignored_in_signature": True,
        "base": spec["base"], "allocation": spec["allocation"], "mobility": "none",
        "channels": spec["channels"], "zero_fast_indices": list(spec["zero_fast_indices"]),
        "zero_fast": list(spec["zero_fast"]), "active": int(spec["active"]), "total": int(spec["total"]),
        "mask": {
            "position": "after_scaling_before_learned_layers_shared_forward_model",
            "fast_layout": MASK_LAYOUT, "channel_axis": MASK_AXIS,
            "non_inplace": True, "splits": ["train", "validation", "test", "reload"],
            "zero_columns": list(spec["zero_fast"]), "zero_indices": list(spec["zero_fast_indices"]),
        },
        "data_signature": REFERENCE["data_signature"], "split_signature": REFERENCE["split_signature"],
        "target_signature": REFERENCE["target_signature"], "view_signature": view.view_signature,
        "model": {"name": "LightweightDistributionalConvGRU", "width": MODEL_WIDTH, "head": "hurdle_nb",
                  "branch_widths": view.feature_counts()},
        "optimizer": {"name": "AdamW", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
        "epochs_max": EPOCHS, "effective_batch": EFFECTIVE_BATCH, "physical_batch": PHYSICAL_BATCH,
        "grad_accum": int(math.ceil(EFFECTIVE_BATCH / PHYSICAL_BATCH)),
        "early_stopping": {"patience": PATIENCE, "min_delta": MIN_DELTA, "first_valid_epoch_saved": True},
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "min", "factor": SCHED_FACTOR, "patience": SCHED_PATIENCE,
                      "threshold": SCHED_THRESHOLD, "threshold_mode": "abs", "min_lr": SCHED_MIN_LR,
                      "metric": "validation area_weighted_nll"},
        "grad_clip_norm": GRAD_CLIP_NORM, "loss": "hurdle_nb_area_weighted_global_num_over_den",
        "amp": {"enabled": bool(USE_AMP), "dtype": AMP_DTYPE if USE_AMP else None},
        "determinism": {"cudnn_deterministic": True, "cudnn_benchmark": False, "allow_tf32": False, "num_workers": 0,
                        "shuffle_train": True},
        "metrics_version": cu.METRICS_VERSION, "torch_version": torch.__version__,
        "code_version_hash": cv["hash"],
    }
    return sc.sha256_json(payload)


def build_config(view: AblationView, run_signature: str, seed: int, device: torch.device) -> dict:
    spec = view.spec
    return {
        "stage": "ablation_v1", "mode": "formal", "experiment": view.experiment, "phase": spec["phase"],
        "base": spec["base"], "seed": int(seed), "allocation": spec["allocation"], "mobility": "none",
        "channels": spec["channels"], "zero_fast_indices": list(spec["zero_fast_indices"]),
        "zero_fast": list(spec["zero_fast"]), "active_channels": int(spec["active"]),
        "channel_total": int(spec["total"]),
        "mask_contract": {
            "position": "after scaling / missing handling, before learned layers; shared forward_model",
            "fast_layout": MASK_LAYOUT, "channel_axis": MASK_AXIS, "non_inplace": True,
            "api": "TRAE_ABLATION.plan.mask_batch", "zero_fast_indices": list(spec["zero_fast_indices"]),
            "zero_fast_columns": list(spec["zero_fast"]),
            "note": "X/Q 永不屏蔽；其他分支、目标、掩码、权重不变",
        },
        "data_signature": REFERENCE["data_signature"], "split_signature": REFERENCE["split_signature"],
        "target_signature": REFERENCE["target_signature"], "view_signature": view.view_signature,
        "run_signature": run_signature,
        "model": "LightweightDistributionalConvGRU", "model_width": MODEL_WIDTH,
        "probabilistic_head": "hurdle_negative_binomial",
        "branch_widths": view.feature_counts(),
        "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "epochs": EPOCHS, "effective_batch": EFFECTIVE_BATCH, "physical_batch": PHYSICAL_BATCH,
        "gradient_accumulation": int(math.ceil(EFFECTIVE_BATCH / PHYSICAL_BATCH)),
        "early_stopping": {"patience": PATIENCE, "min_delta": MIN_DELTA},
        "scheduler": {"name": "ReduceLROnPlateau", "min": True, "threshold_abs": SCHED_THRESHOLD,
                      "factor": SCHED_FACTOR, "patience": SCHED_PATIENCE, "min_lr": SCHED_MIN_LR},
        "grad_clip_norm": GRAD_CLIP_NORM, "loss": "hurdle_nb_weighted_global_num_over_den",
        "metrics_version": cu.METRICS_VERSION,
        "amp": {"enabled": bool(USE_AMP), "dtype": AMP_DTYPE if USE_AMP else None},
        "device": str(device), "device_pref": "cuda", "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "determinism": {"cudnn_deterministic": True, "cudnn_benchmark": False, "cudnn_allow_tf32": False,
                        "cuda_matmul_allow_tf32": False, "float32_matmul_precision": "highest", "num_workers": 0,
                        "shuffle_train": True},
        "data_contract": {
            "study_version": sc.STUDY_VERSION, "study_start": sc.STUDY_START,
            "study_end_exclusive": sc.STUDY_END_EXCLUSIVE,
            "grid": "500m metric EPSG:32611; effective cells analyzed with analysis_weight",
            "lookback_frames": LOOKBACK, "target_frames": TARGET_FRAMES,
            "feature_history_frames": sc.FEATURE_HISTORY, "purge_frames": sc.PURGE_FRAMES,
            "split_counts": sc.SPLIT_COUNTS,
            "target": "Y[g,t]=C[g,t]+C[g,t+1]; last frame invalid",
            "mask": "有效目标 analysis_keep 画布；目标权重不含输入质量掩码；fast 动态特征 Q 掩码",
            "staging": "阶段数据仅写 data/processed/ablation_v1；首轮缓存只读引用",
        },
        "view_manifest": view.manifest_path_rel,
        "code_version": code_version(),
        "created_local": now_iso(),
    }


def run_dir_for(exp: str, run_signature: str, seed: int = 2025) -> Path:
    return ABL_RUNS / exp / f"seed_{seed}" / run_signature


def latest_run_dir(exp: str, seed: int = 2025) -> Path | None:
    root = ABL_RUNS / exp / f"seed_{seed}"
    if not root.exists():
        return None
    cands = sorted(root.glob("*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0].parent if cands else None


# ---------------------------------------------------------------------------
# STATE.md
# ---------------------------------------------------------------------------
def _fmt_status(exp: str, path: Path | None) -> str:
    if path is None or not (path / "config.json").exists():
        return "未开始"
    try:
        log_path = path / "training_log.csv"
        if log_path.exists():
            df = pd.read_csv(log_path)
            last = f"ep{int(df['epoch'].iloc[-1])}/{EPOCHS} train={df['train_nll'].iloc[-1]:.6f} val={df['validation_nll'].iloc[-1]:.6f}"
            best = int(df["validation_nll"].idxmin()) + 1
            last += f" best_ep={best}"
        else:
            last = "初始化"
        if (path / "test_metrics.json").exists():
            return f"已评价（{last}）"
        if (path / "model_report.json").exists():
            rep = read_json(path / "model_report.json")
            return f"已拟合 status={rep.get('status')} best_ep={rep.get('best_epoch')} stop={rep.get('stop_reason')}（{last}）"
        if (path / "last.pt").exists():
            return f"训练中断待续（{last}）"
        return f"运行中（{last}）"
    except Exception as exc:  # pragma: no cover
        return f"状态读取失败: {exc}"


def refresh_state(phase: str | None = None, current: str | None = None, note: str | None = None,
                  extra_lines: list[str] | None = None) -> None:
    if phase in ("B", "A/B"):
        phase = "all"
    ABL_ROOT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 第二阶段单项消融 STATE",
        "",
        f"- 更新时间（本地）：{now_iso()}",
        "- 阶段范围：`--phase all`（先 A 后 B，单任务顺序训练）；如历史为仅 A 则仍保留 A 范围。",
        f"- 当前步骤：{current or '（未标注）'}",
        f"- 当前正式训练：{note or '无'}",
        f"- 种子：2025；模型：LightweightDistributionalConvGRU width=24 + Hurdle-NB；无移动性 M。",
        "- 首轮只读参照：CTRL、CORE、CORE_TS（不重训、不重测）。",
        "",
        "## 运行入口与复现命令",
        "",
        "```powershell",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe TRAE_HANDOFF/verify_training.py",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe TRAE_ABLATION/plan.py --root .",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe TRAE_ABLATION/test_plan.py",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py audit --phase all",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py smoke --phase all",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py fit --phase all --seed 2025 --resume",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py freeze --phase all --seed 2025",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py evaluate --phase all --seed 2025",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py report --phase all --seed 2025",
        "C:/Users/1/miniconda3/envs/ajy_scp/python.exe tools/run_ablation.py verify --phase all --seed 2025",
        "```",
        "",
        "## 进度",
        "",
    ]
    exps = phase_experiments(phase) if phase else phase_experiments("all")
    for exp in reuse_experiments():
        fr = read_json(sc.OUT / "freeze.json")["runs"].get(exp, {}) if (sc.OUT / "freeze.json").exists() else {}
        lines.append(f"- `{exp}`（复用首轮）：{fr.get('run_dir', '缺失')} best_epoch={fr.get('best_epoch')} 阈值={fr.get('threshold')}")
    lines.append("")
    lines.append("| 实验 | 阶段 | 可用/总列 | 首个禁用列 | 状态/最近日志 |")
    lines.append("|---|---|---:|---|---|")
    for exp in exps:
        sp = SPECS[exp]
        if sp["phase"] == "reuse":
            lines.append(f"| {exp} | reuse | {sp['active']}/{sp['total']} | - | 只读复用首轮产物 |")
            continue
        path = latest_run_dir(exp)
        z = sp["zero_fast"][0] if sp["zero_fast"] else "-"
        lines.append(f"| {exp} | {sp['phase']} | {sp['active']}/{sp['total']} | {z} | {_fmt_status(exp, path)} |")
    lines.append("")
    if extra_lines:
        lines.extend(extra_lines)
        lines.append("")
    lines.extend([
        "## 证据路径",
        "",
        "- 审计：`outputs/ablation_v1/audit.json`",
        "- 试跑：`outputs/ablation_v1/smoke/smoke_report.json`",
        "- 冻结：`outputs/ablation_v1/freeze_A.json`（若仅 A）、`outputs/ablation_v1/freeze_all.json`（若 all）",
        "- 运行：`outputs/ablation_v1/runs/<ID>/seed_2025/<run_signature>/`",
        "- 配对：`outputs/ablation_v1/reports/paired_*.csv`、`outputs/ablation_v1/origins_*.json`",
        "- 报告：`outputs/ablation_v1/reports/comparison.csv`、`summary.md`、`figures/gains_*.svg`",
        "- 日志：`outputs/ablation_v1/logs/`；PID：`outputs/ablation_v1/fit.pid`",
        "- 验收：`outputs/ablation_v1/verify_report.json`",
        "",
        "## 未解决问题 / 备注",
        "",
        "- 尚未完成项见 `verify_report.json`；若训练中断，按相同签名从 `last.pt` 恢复，已完成同签名任务直接跳过。",
        "",
    ])
    atomic_text(STATE_PATH, "\n".join(lines))
