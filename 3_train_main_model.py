"""Study v1 main training script: LightweightDistributionalConvGRU (Hurdle-NB).

Top constant MODE selects "smoke", "fit" (train/validation + freeze only), or "evaluate" (frozen test only).
Formal runs write to outputs/study_v1/runs/<experiment>/seed_2025/<run_signature>/.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import study_core as sc  # noqa: E402
from common_utils import (  # noqa: E402
    METRICS_VERSION,
    evaluate_forecast,
    hurdle_nll_cells,
    hurdle_nb_nll,
    hurdle_nb_parts,
    hurdle_nb_per_cell_nll,
    hurdle_nb_statistics,
    json_safe,
    seed_everything,
    select_device,
    select_probability_threshold,
    write_atomic_json,
)

# ----------------------------- manual configuration -----------------------------
MODE = "evaluate"              # "smoke" | "fit" | "evaluate"
TRAIN_QUEUE = ("CTRL", "CORE", "CORE_TS")
SEED = 2025
DEVICE_PREF = "cuda"           # "auto" | "cuda" | "cpu"
MODEL_WIDTH = 24
EPOCHS = 20
EFFECTIVE_BATCH = 16
PHYSICAL_BATCH = 16            # 按试跑确定；有效 batch=16 不再累积
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
PATIENCE = 8                   # 连续 8 轮无不满足 best-current>1e-4
MIN_DELTA = 1e-4
GRAD_CLIP_NORM = 5.0
SCHED_FACTOR = 0.5
SCHED_PATIENCE = 2
SCHED_THRESHOLD = 1e-4
SCHED_MIN_LR = 1e-6
USE_AMP = False                # 实测 bf16 断点续跑产生 1e-4 级漂移，最终保持可复现 FP32；物理批量 16 已由试跑确定
AMP_DTYPE = "bfloat16"
SMOKE_EPOCHS = 2
SMOKE_TRAIN_SAMPLES = 16
SMOKE_VAL_SAMPLES = 6
FORCE_RETRAIN = ()             # 默认空；已有同签名完整记录时跳过
NUM_WORKERS = 0
# --------------------------------------------------------------------------------

PROCESSED = sc.PROCESSED_STUDY
OUT = sc.OUT
SMOKE_DIR = sc.SMOKE
RUNS_DIR = sc.RUNS
FRAMES = sc.frame_starts()
SPLIT_DF = pd.read_parquet(PROCESSED / "native" / "split_index.parquet")
CACHE_META = json.loads((PROCESSED / "model_cache" / "common" / "meta.json").read_text(encoding="utf-8"))
SIGNATURES = json.loads((PROCESSED / "native" / "signatures.json").read_text(encoding="utf-8"))
T_N_FRAMES = int(CACHE_META["grid"]["n_frames"])
LOOKBACK = int(sc.LOOKBACK_FRAMES)
TARGET_FRAMES = int(sc.TARGET_FRAMES)


def log(msg: str) -> None:
    print(f"[{pd.Timestamp.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def sha_file(path: Path) -> str:
    return sc.sha256_file(path)


def rss_gb() -> float:
    try:
        import ctypes
        class MEM(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        import psutil  # type: ignore
        return round(psutil.Process().memory_info().rss / 2**30, 3)
    except Exception:
        return float("nan")


def configure_determinism(seed: int) -> dict:
    seed_everything(seed)
    settings = {
        "cudnn_deterministic": True, "cudnn_benchmark": False, "cudnn_allow_tf32": False,
        "matmul_allow_tf32": False, "float32_matmul_precision": "highest", "num_workers": NUM_WORKERS,
        "shuffle_train": True,
    }
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return settings


# =============================================================================
# Model (kept from stage-3 baseline architecture, adapted to 4-branch contract)
# =============================================================================
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        in_g = next((g for g in (8, 4, 2, 1) if in_channels % g == 0), 1)
        out_g = next((g for g in (8, 4, 2, 1) if out_channels % g == 0), 1)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.GroupNorm(in_g, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.GroupNorm(out_g, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class LiteMapEncoder(nn.Module):
    def __init__(self, input_channels: int, width: int) -> None:
        super().__init__()
        latent = width * 2
        self.net = nn.Sequential(
            DepthwiseSeparableConv(input_channels, width),
            DepthwiseSeparableConv(width, latent, stride=2),
            DepthwiseSeparableConv(latent, latent, stride=2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class LiteConvGRUCell(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gates = DepthwiseSeparableConv(channels * 2, channels * 2)
        self.candidate = DepthwiseSeparableConv(channels * 2, channels)

    def forward(self, x: Tensor, hidden: Tensor | None = None) -> Tensor:
        if hidden is None:
            hidden = torch.zeros_like(x)
        update, reset = self.gates(torch.cat([x, hidden], dim=1)).chunk(2, dim=1)
        update, reset = torch.sigmoid(update), torch.sigmoid(reset)
        candidate = torch.tanh(self.candidate(torch.cat([x, reset * hidden], dim=1)))
        return (1.0 - update) * hidden + update * candidate


class LightweightDistributionalConvGRU(nn.Module):
    def __init__(
        self,
        fast_channels: int,
        temporal_channels: int = 0,
        socioeconomic_channels: int = 0,
        static_channels: int = 0,
        width: int = 24,
    ) -> None:
        super().__init__()
        self.latent_channels = width * 2
        self.fast_encoder = LiteMapEncoder(fast_channels, width)
        self.socioeconomic_encoder = LiteMapEncoder(socioeconomic_channels, width) if socioeconomic_channels else None
        self.static_encoder = LiteMapEncoder(static_channels, width) if static_channels else None
        self.temporal_projection = (
            nn.Sequential(
                nn.Linear(temporal_channels, self.latent_channels),
                nn.SiLU(),
                nn.Linear(self.latent_channels, self.latent_channels),
            )
            if temporal_channels
            else None
        )
        self.recurrent = LiteConvGRUCell(self.latent_channels)
        self.decoder = nn.Sequential(
            DepthwiseSeparableConv(self.latent_channels, width),
            nn.Conv2d(width, 3, 1),
        )

    def forward(
        self,
        fast: Tensor,
        *,
        temporal: Tensor | None = None,
        socioeconomic: Tensor | None = None,
        socioeconomic_year_index: Tensor | None = None,
        static: Tensor | None = None,
    ) -> Tensor:
        batch, steps, height, width, _ = fast.shape
        fast = fast.permute(0, 1, 4, 2, 3).contiguous()

        socio_latent = None
        if self.socioeconomic_encoder is not None and socioeconomic is not None:
            _, years, _, _, sc_ch = socioeconomic.shape
            encoded = self.socioeconomic_encoder(
                socioeconomic.permute(0, 1, 4, 2, 3).reshape(batch * years, sc_ch, height, width)
            )
            socio_latent = encoded.reshape(batch, years, self.latent_channels, encoded.shape[-2], encoded.shape[-1])
            if socioeconomic_year_index is None:
                socioeconomic_year_index = torch.zeros((batch, steps), dtype=torch.long, device=fast.device)
            socioeconomic_year_index = socioeconomic_year_index.to(device=fast.device, dtype=torch.long)

        static_latent = None
        if self.static_encoder is not None and static is not None:
            static_latent = self.static_encoder(static.permute(0, 3, 1, 2).contiguous())

        hidden = None
        for step in range(steps):
            latent = self.fast_encoder(fast[:, step])
            if socio_latent is not None:
                idx = socioeconomic_year_index[:, step].clamp(0, socio_latent.shape[1] - 1)
                g_idx = idx[:, None, None, None, None].expand(
                    -1, 1, self.latent_channels, socio_latent.shape[-2], socio_latent.shape[-1]
                )
                latent = latent + socio_latent.gather(1, g_idx).squeeze(1)
            if self.temporal_projection is not None and temporal is not None:
                latent = latent + self.temporal_projection(temporal[:, step]).view(batch, self.latent_channels, 1, 1)
            hidden = self.recurrent(latent, hidden)

        if static_latent is not None:
            hidden = hidden + static_latent
        decoded = F.interpolate(hidden, size=(height, width), mode="bilinear", align_corners=False)
        return self.decoder(decoded).permute(0, 2, 3, 1).contiguous()


# =============================================================================
# Data view over the study_v1 model cache
# =============================================================================
class ViewData:
    def __init__(self, experiment: str):
        self.experiment = experiment
        self.plan = sc.get_experiment_plan(experiment)
        sc.require_mobility_ready(self.plan)
        self.manifest_path = sc.VIEWS / experiment / "dataset_manifest.json"
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"缺少视图清单 {self.manifest_path}; 先运行 2_build_dataset.py")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        br = self.manifest["branches"]
        self.channels = self.plan["channels"]
        self.fast_idx = np.asarray(br["fast"]["indices"], dtype=np.int64)
        self.temp_idx = np.asarray(br["temporal"]["indices"], dtype=np.int64)
        self.socio_idx = np.asarray(br["socioeconomic"]["indices"], dtype=np.int64)
        self.static_idx = np.asarray(br["static"]["indices"], dtype=np.int64)
        fast_path = PROCESSED / br["fast"]["cache_path"]
        self.fast_mm = np.load(fast_path, mmap_mode="r") if len(self.fast_idx) else None
        if self.fast_mm is not None:
            expected = (T_N_FRAMES, self.manifest["grid"]["height"], self.manifest["grid"]["width"], 72)
            if tuple(self.fast_mm.shape) != expected:
                raise ValueError(f"fast 缓存布局应为 {expected}, 实际 {self.fast_mm.shape}")
        self.fast_identity = bool(len(self.fast_idx) == 72 and np.array_equal(self.fast_idx, np.arange(72)))
        common = PROCESSED / "model_cache" / "common"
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
        self.index = {split: SPLIT_DF.loc[SPLIT_DF["split"].eq(split)].reset_index(drop=True) for split in ("train", "validation", "test")}
        self.allowed_splits_used: set[str] = set()
        self._fast_pin = None  # lazy persistent pinned buffer for fast branch only

    def feature_counts(self) -> dict[str, int]:
        return {"fast": len(self.fast_idx), "temporal": len(self.temp_idx), "socioeconomic": len(self.socio_idx), "static": len(self.static_idx)}

    def load_batch(self, split: str, positions: np.ndarray | list[int], device: torch.device) -> dict:
        self.allowed_splits_used.add(split)
        idx = self.index[split]
        rows = idx.iloc[list(positions)]
        B = len(rows)
        starts = rows["candidate_start_index"].to_numpy(dtype=np.int64)
        targets = starts + LOOKBACK
        if (targets < 0).any() or (targets >= T_N_FRAMES).any():
            raise ValueError("目标帧越界")
        if not self.target_valid_frames[targets].all():
            raise ValueError(f"{split} 存在无完整标签目标帧，禁止填零训练")
        H, W = self.height, self.width
        F = len(self.fast_idx)
        if device.type == "cuda":
            if self._fast_pin is None:
                self._fast_pin = torch.empty((PHYSICAL_BATCH, LOOKBACK, H, W, F), dtype=torch.float32, pin_memory=True)
            fast_t = self._fast_pin[:B]
            fast_np = fast_t.numpy()
        else:
            fast_t = None
            fast_np = np.empty((B, LOOKBACK, H, W, F), dtype=np.float32)
        if self.fast_identity:
            for i, s in enumerate(starts):
                fast_np[i] = self.fast_mm[s: s + LOOKBACK]
        else:
            # 在 memmap 4D 切片上做最后轴花式索引很慢；逐帧选择快约 4 倍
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
                vals = self.socio_sel[:, y_positions, :]  # (S, 2, n_cells)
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
        out = {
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
        }
        return out


def build_model(view: ViewData) -> LightweightDistributionalConvGRU:
    counts = view.feature_counts()
    return LightweightDistributionalConvGRU(
        fast_channels=counts["fast"], temporal_channels=counts["temporal"],
        socioeconomic_channels=counts["socioeconomic"], static_channels=counts["static"], width=MODEL_WIDTH,
    )


def forward_model(model: nn.Module, batch: dict, device: torch.device, use_amp: bool) -> Tensor:
    kwargs = dict(
        temporal=batch["temporal"] if batch["temporal"].shape[-1] > 0 else None,
        socioeconomic=batch["socioeconomic"],
        socioeconomic_year_index=batch["socioeconomic_year_index"] if batch["socioeconomic"] is not None else None,
        static=batch["static"],
    )
    if use_amp and device.type == "cuda" and AMP_DTYPE == "bfloat16":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            return model(batch["fast"], **kwargs)
    if use_amp and device.type == "cuda" and AMP_DTYPE == "float16":
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            return model(batch["fast"], **kwargs)
    return model(batch["fast"], **kwargs)


def build_optimizer(model: nn.Module):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=SCHED_FACTOR, patience=SCHED_PATIENCE,
        threshold=SCHED_THRESHOLD, threshold_mode="abs", min_lr=SCHED_MIN_LR,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(USE_AMP and AMP_DTYPE == "float16" and torch.cuda.is_available()))
    return optimizer, scheduler, scaler


BRANCH_PREFIXES = {
    "fast_encoder": "fast_encoder", "socioeconomic_encoder": "socioeconomic_encoder",
    "static_encoder": "static_encoder", "temporal_projection": "temporal_projection",
    "recurrent": "recurrent", "decoder": "decoder",
}


def branch_grad_norms(model: nn.Module) -> dict[str, dict]:
    out = {}
    for bname, prefix in BRANCH_PREFIXES.items():
        total_sq, n_grad, n_none, finite = 0.0, 0, 0, True
        for n, p in model.named_parameters():
            if not n.startswith(prefix):
                continue
            if p.grad is None:
                n_none += 1
                continue
            g = p.grad.detach()
            if not torch.isfinite(g).all():
                finite = False
            total_sq += float((g.double() ** 2).sum().item())
            n_grad += 1
        out[bname] = {"grad_norm": float(math.sqrt(total_sq)), "params_with_grad": n_grad, "params_none_grad": n_none, "finite": finite}
    return out


def parameters_snapshot(model: nn.Module) -> dict[str, Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def train_epoch(
    model: nn.Module, view: ViewData, positions: np.ndarray, optimizer, device: torch.device,
    shuffle_gen: torch.Generator, scaler, diagnostics: bool = False,
) -> dict:
    model.train()
    N = len(positions)
    perm = torch.randperm(N, generator=shuffle_gen).tolist()
    ordered = np.asarray(positions, dtype=np.int64)[np.asarray(perm, dtype=np.int64)]
    num_total, den_total = 0.0, 0.0
    updates = 0
    step_time = 0.0
    diag = {"grad_norms": [], "parameter_change": [], "update_times": []}
    for g0 in range(0, N, EFFECTIVE_BATCH):
        group = ordered[g0: g0 + EFFECTIVE_BATCH]
        group_size = len(group)
        batch_den = group_size * view.weight_sum
        if batch_den <= 0:
            raise RuntimeError(f"batch weight denominator nonpositive at group {g0}")
        optimizer.zero_grad(set_to_none=True)
        group_num, group_den = 0.0, 0.0
        t_step = time.time()
        for m0 in range(0, group_size, PHYSICAL_BATCH):
            sub = group[m0: m0 + PHYSICAL_BATCH]
            batch = view.load_batch("train", sub, device)
            logits = forward_model(model, batch, device, USE_AMP)
            if not torch.isfinite(logits).all():
                bad = torch.isfinite(logits).all(dim=(1, 2, 3)).cpu().tolist()
                raise RuntimeError(f"非有限 logits, group={g0}, micro={m0}, finite_samples={bad}")
            num, den = hurdle_nb_parts(logits, batch["target_count"], batch["mask"], batch["weight"])
            if not torch.isfinite(num).all():
                raise RuntimeError(f"非有限损失 num at group={g0}, micro={m0}, loss={num.item()}")
            expected_den = len(sub) * view.weight_sum
            if abs(float(den.item()) - expected_den) > 1e-3 * max(expected_den, 1.0):
                raise RuntimeError(f"有效权重分母异常: got {den.item()} vs expected {expected_den}")
            loss = num / batch_den
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if diagnostics:
                diag["grad_norms"].append(branch_grad_norms(model))
            for pname, p in model.named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError(f"非有限梯度: {pname}, group={g0}, micro={m0}")
            group_num += float(num.item())
            group_den += float(den.item())
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        if not torch.isfinite(total_norm):
            raise RuntimeError(f"非有限梯度范数: {total_norm}, group={g0}")
        before = parameters_snapshot(model) if diagnostics else None
        if scaler is not None and scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if diagnostics:
            changed = 0
            max_change = 0.0
            for n, p in model.named_parameters():
                d = float((p.detach() - before[n]).abs().max().item())
                max_change = max(max_change, d)
                if d > 0:
                    changed += 1
            diag["parameter_change"].append({"max_abs_change": max_change, "changed_parameter_tensors": changed})
        num_total += group_num
        den_total += group_den
        updates += 1
        dt = time.time() - t_step
        step_time += dt
        if diagnostics:
            diag["update_times"].append(dt)
    if den_total <= 0:
        raise RuntimeError("训练 epoch 有效权重分母非正")
    return {"train_nll": num_total / den_total, "num_sum": num_total, "den_sum": den_total, "updates": updates,
            "elapsed_seconds": step_time, "diagnostics": diag}


@torch.no_grad()
def evaluate_loss(model: nn.Module, view: ViewData, split: str, positions: np.ndarray, device: torch.device) -> dict:
    model.eval()
    num_total, den_total = 0.0, 0.0
    t0 = time.time()
    for p0 in range(0, len(positions), PHYSICAL_BATCH):
        sub = positions[p0: p0 + PHYSICAL_BATCH]
        batch = view.load_batch(split, sub, device)
        logits = forward_model(model, batch, device, USE_AMP)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"{split} 验证出现非有限 logits")
        num, den = hurdle_nb_parts(logits, batch["target_count"], batch["mask"], batch["weight"])
        num_total += float(num.item())
        den_total += float(den.item())
    if den_total <= 0:
        raise RuntimeError(f"{split} 有效权重分母非正")
    return {"nll": num_total / den_total, "num_sum": num_total, "den_sum": den_total, "elapsed_seconds": time.time() - t0}


@torch.no_grad()
def predict_split(model: nn.Module, view: ViewData, split: str, device: torch.device) -> dict:
    """FP32 eval inference over a full split; returns probability/expected/target/params arrays."""
    model.eval()
    idx = view.index[split]
    N = len(idx)
    H, W = view.height, view.width
    prob = np.empty((N, H, W), dtype=np.float32)
    expected = np.empty((N, H, W), dtype=np.float32)
    mean = np.empty((N, H, W), dtype=np.float32)
    disp = np.empty((N, H, W), dtype=np.float32)
    target = np.empty((N, H, W), dtype=np.float32)
    t0 = time.time()
    for p0 in range(0, N, PHYSICAL_BATCH):
        p1 = min(p0 + PHYSICAL_BATCH, N)
        batch = view.load_batch(split, np.arange(p0, p1), device)
        logits = forward_model(model, batch, device, use_amp=False)
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"{split} 预测出现非有限 logits")
        st = hurdle_nb_statistics(logits)
        prob[p0:p1] = st["occurrence_probability"].cpu().numpy()
        expected[p0:p1] = st["expected_count"].cpu().numpy()
        mean[p0:p1] = st["mean"].cpu().numpy()
        disp[p0:p1] = st["dispersion"].cpu().numpy()
        target[p0:p1] = batch["target_cpu"]
    return {"probability": prob, "expected": expected, "mean": mean, "dispersion": disp, "target": target,
            "index": idx, "elapsed_seconds": time.time() - t0}


def build_metrics(pred: dict, view: ViewData, split: str, threshold: float, include_spatial: bool = True):
    metrics, calib = evaluate_forecast(
        pred["probability"], pred["expected"], pred["target"], view.mask_np,
        threshold=threshold, analysis_weight=view.weight_np, distribution="hurdle_nb",
        distribution_mean=pred["mean"], dispersion=pred["dispersion"], include_spatial=include_spatial,
    )
    metrics["n_sequences"] = int(pred["target"].shape[0])
    metrics["split"] = split
    metrics["metrics_version"] = METRICS_VERSION
    metrics["decision_threshold"] = float(threshold)
    return metrics, calib


def origin_loss_table(pred: dict, view: ViewData) -> pd.DataFrame:
    N = pred["target"].shape[0]
    idx = pred["index"]
    rows = []
    mask = view.mask_np.astype(bool)
    weight = view.weight_np.astype(np.float64)
    w_valid = weight[mask]
    w_sum = float(w_valid.sum())
    for i in range(N):
        nll = hurdle_nll_cells(pred["probability"][i], pred["expected"][i], pred["target"][i], pred["mean"][i], pred["dispersion"][i])
        valid = mask & np.isfinite(nll)
        nll_sum = float(np.sum(nll[valid].astype(np.float64) * weight[valid]))
        weight_sum = float(np.sum(weight[valid]))
        rows.append({
            "target_interval_start": pd.Timestamp(idx.iloc[i]["target_interval_start"]).strftime("%Y-%m-%dT%H:%M:%S"),
            "nll_sum": nll_sum,
            "weight_sum": weight_sum,
        })
    df = pd.DataFrame(rows).sort_values("target_interval_start").reset_index(drop=True)
    if len(df) != N or not (df["weight_sum"] > 0).all():
        raise AssertionError("逐起点损失表异常")
    return df


# =============================================================================
# Signatures / configs
# =============================================================================
def compute_run_signature(view: ViewData, mode: str) -> str:
    m = view.manifest
    payload = {
        "schema": "study_v1_run_v1", "mode": mode, "experiment": view.experiment, "seed": SEED,
        "allocation": view.plan["allocation"], "channels": view.plan["channels"], "mobility": view.plan["mobility"],
        "data_signature": m["signatures"]["data_signature"], "split_signature": m["signatures"]["split_signature"],
        "target_signature": m["signatures"]["target_signature"], "view_signature": m["signatures"]["view_signature"],
        "model": {"name": "LightweightDistributionalConvGRU", "width": MODEL_WIDTH, "head": "hurdle_nb"},
        "optimizer": {"name": "AdamW", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY},
        "epochs_max": EPOCHS, "effective_batch": EFFECTIVE_BATCH, "physical_batch": PHYSICAL_BATCH,
        "grad_accum": int(math.ceil(EFFECTIVE_BATCH / PHYSICAL_BATCH)),
        "early_stopping": {"patience": PATIENCE, "min_delta": MIN_DELTA, "first_valid_epoch_saved": True},
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "min", "factor": SCHED_FACTOR, "patience": SCHED_PATIENCE,
                      "threshold": SCHED_THRESHOLD, "threshold_mode": "abs", "min_lr": SCHED_MIN_LR, "metric": "validation area_weighted_nll"},
        "grad_clip_norm": GRAD_CLIP_NORM, "loss": "hurdle_nb_area_weighted_global_num_over_den",
        "amp": {"enabled": bool(USE_AMP), "dtype": AMP_DTYPE if USE_AMP else None},
        "determinism": {"cudnn_deterministic": True, "cudnn_benchmark": False, "allow_tf32": False, "num_workers": NUM_WORKERS},
        "metrics_version": METRICS_VERSION, "torch_version": torch.__version__,
    }
    return sc.sha256_json(payload)


def build_config(view: ViewData, run_signature: str, mode: str, device: torch.device) -> dict:
    m = view.manifest
    return {
        "mode": mode, "experiment": view.experiment, "seed": SEED, "allocation": view.plan["allocation"],
        "mobility": view.plan["mobility"], "channels": view.plan["channels"], "channel_total": view.plan["total"],
        "data_signature": m["signatures"]["data_signature"], "split_signature": m["signatures"]["split_signature"],
        "target_signature": m["signatures"]["target_signature"], "view_signature": m["signatures"]["view_signature"],
        "run_signature": run_signature,
        "model": "LightweightDistributionalConvGRU", "model_width": MODEL_WIDTH, "probabilistic_head": "hurdle_negative_binomial",
        "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "epochs": EPOCHS, "effective_batch": EFFECTIVE_BATCH, "physical_batch": PHYSICAL_BATCH,
        "gradient_accumulation": int(math.ceil(EFFECTIVE_BATCH / PHYSICAL_BATCH)),
        "early_stopping": {"patience": PATIENCE, "min_delta": MIN_DELTA},
        "scheduler": {"name": "ReduceLROnPlateau", "min": True, "threshold_abs": SCHED_THRESHOLD, "factor": SCHED_FACTOR,
                      "patience": SCHED_PATIENCE, "min_lr": SCHED_MIN_LR},
        "grad_clip_norm": GRAD_CLIP_NORM, "loss": "hurdle_nb_weighted_global_num_over_den", "metrics_version": METRICS_VERSION,
        "amp": {"enabled": bool(USE_AMP), "dtype": AMP_DTYPE if USE_AMP else None},
        "device": str(device), "device_pref": DEVICE_PREF, "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "determinism": {"cudnn_deterministic": True, "cudnn_benchmark": False, "cudnn_allow_tf32": False,
                        "cuda_matmul_allow_tf32": False, "float32_matmul_precision": "highest", "num_workers": NUM_WORKERS,
                        "shuffle_train": True},
        "data_contract": {
            "study_version": sc.STUDY_VERSION, "study_start": sc.STUDY_START, "study_end_exclusive": sc.STUDY_END_EXCLUSIVE,
            "grid": "500m metric EPSG:32611; effective cells analyzed with analysis_weight",
            "lookback_frames": LOOKBACK, "target_frames": TARGET_FRAMES, "feature_history_frames": sc.FEATURE_HISTORY,
            "purge_frames": sc.PURGE_FRAMES, "split_counts": sc.SPLIT_COUNTS,
            "target": "Y[g,t]=C[g,t]+C[g,t+1]; last frame invalid",
            "mask": "有效目标 analysis_keep 画布；目标权重不含输入质量掩码；fast 动态特征 Q 掩码",
            "mobility": "none (Advan absent)",
        },
        "view_manifest": f"data/processed/study_v1/views/{view.experiment}/dataset_manifest.json",
        "created_local": pd.Timestamp.now().isoformat(),
    }


# =============================================================================
# Checkpointing / reload checks
# =============================================================================
def capture_rng_state(shuffle_gen: torch.Generator) -> dict:
    state = {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(), "shuffle_generator": shuffle_gen.get_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict, shuffle_gen: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])
    shuffle_gen.set_state(state["shuffle_generator"].cpu())


def save_last_checkpoint(path: Path, model, optimizer, scheduler, scaler, shuffle_gen, *, epoch, next_epoch,
                         best_loss, best_epoch, patience_counter, training_log, config_signature, finished,
                         stop_reason, extra: dict | None = None) -> None:
    payload = {
        "schema": "study_v1_checkpoint_v1", "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "epoch": int(epoch), "next_epoch": int(next_epoch), "best_loss": float(best_loss), "best_epoch": int(best_epoch),
        "patience_counter": int(patience_counter), "training_log": list(training_log),
        "config_signature": config_signature, "finished": bool(finished), "stop_reason": stop_reason,
        "rng_state": capture_rng_state(shuffle_gen), "saved_local": pd.Timestamp.now().isoformat(),
    }
    if extra:
        payload.update(extra)
    atomic_torch_save(payload, path)


def load_trusted_checkpoint(path: Path, expected_signature: str, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("schema") != "study_v1_checkpoint_v1" or ckpt.get("config_signature") != expected_signature:
        raise ValueError(f"拒绝加载不同配置/来源检查点 {path}: {ckpt.get('config_signature')} != {expected_signature}")
    return ckpt


def reload_and_crosscheck(view: ViewData, best_path: Path, device: torch.device, run_dir: Path | None = None,
                          fixed_positions: list[int] | None = None) -> dict:
    """Independent model rebuild, FP32 eval predictions compare, and torch-vs-evaluation NLL cross-check."""
    if fixed_positions is None:
        n_val = len(view.index["validation"])
        fixed_positions = list(range(min(4, n_val)))
    batch = view.load_batch("validation", fixed_positions, device)
    state_a = torch.load(best_path, map_location=device, weights_only=True)
    model_a = build_model(view).to(device)
    model_a.load_state_dict(state_a)
    model_a.eval()
    model_b = build_model(view).to(device)  # fresh independent instance
    model_b.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model_b.eval()
    with torch.no_grad():
        logits_a = forward_model(model_a, batch, device, use_amp=False)
        logits_b = forward_model(model_b, batch, device, use_amp=False)
    if logits_a.dtype != torch.float32 or logits_b.dtype != torch.float32:
        raise AssertionError("重载核对必须 FP32")
    max_abs_diff = float((logits_a - logits_b).abs().max().item())
    # torch vs evaluation NLL on the same hurdle params / labels / masks / weights
    target = batch["target_count"]
    mask = batch["mask"].to(device)
    weight = batch["weight"].to(device)
    w = mask.float() * weight.float()
    nll_torch = hurdle_nb_per_cell_nll(logits_b, target)
    w_full = torch.broadcast_to(w, nll_torch.shape)
    torch_mean = float(((nll_torch * w_full).sum() / w_full.sum()).item())
    st = hurdle_nb_statistics(logits_b)
    nll_np = hurdle_nll_cells(
        st["occurrence_probability"].cpu().numpy(), st["expected_count"].cpu().numpy(), target.cpu().numpy(),
        st["mean"].cpu().numpy(), st["dispersion"].cpu().numpy(),
    )
    mask_np = view.mask_np.astype(bool)
    weight_np = view.weight_np.astype(np.float64)
    valid = np.broadcast_to(mask_np, nll_np.shape)
    w_b = np.broadcast_to(weight_np, nll_np.shape)
    numpy_mean = float(np.sum(nll_np[valid] * w_b[valid]) / np.sum(w_b[valid]))
    nll_diff = float(abs(torch_mean - numpy_mean))
    passed = bool(max_abs_diff <= 1e-5 and nll_diff <= 1e-5)
    result = {
        "schema": "study_v1_reload_check_v1", "experiment": view.experiment,
        "fixed_batch_id": f"validation_rows_{fixed_positions[0]}_{fixed_positions[-1]}_n{len(fixed_positions)}",
        "n_samples": len(fixed_positions), "dtype": "float32", "autocast_enabled": False, "device": str(device),
        "max_abs_diff": max_abs_diff, "tolerance": 1e-5, "passed": passed,
        "nll_crosscheck": {
            "torch_weighted_mean_nll": torch_mean, "evaluation_weighted_mean_nll": numpy_mean,
            "abs_diff": nll_diff, "tolerance": 1e-5, "passed": nll_diff <= 1e-5,
            "note": "same hurdle params p/mean/dispersion and labels/mask/weights; torch FP32 vs numpy float64 evaluation",
        },
        "best_ckpt_sha256": sha_file(best_path),
        "checked_local": pd.Timestamp.now().isoformat(),
    }
    if run_dir is not None:
        write_atomic_json(run_dir / "reload_check.json", result)
    return result


# =============================================================================
# Formal fit
# =============================================================================
def run_formal_experiment(experiment: str, device: torch.device) -> dict:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    view = ViewData(experiment)
    run_signature = compute_run_signature(view, "formal")
    run_dir = RUNS_DIR / experiment / f"seed_{SEED}" / run_signature
    run_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(view, run_signature, "formal", device)
    write_atomic_json(run_dir / "config.json", config)
    log(f"== formal {experiment} run_signature={run_signature[:12]} dir={run_dir.relative_to(OUT)} ==")
    if experiment in FORCE_RETRAIN:
        for p in ("last.pt", "best_model.pt"):
            (run_dir / p).unlink(missing_ok=True)
    if (run_dir / "model_report.json").exists() and (run_dir / "validation_metrics.json").exists() and experiment not in FORCE_RETRAIN:
        existing = json.loads((run_dir / "model_report.json").read_text(encoding="utf-8"))
        if existing.get("run_signature") == run_signature and existing.get("status") in ("fitted", "complete"):
            log(f"  skip already fitted {experiment} (status={existing.get('status')})")
            return {"experiment": experiment, "run_dir": run_dir, "skipped": True, "status": existing.get("status")}
    configure_determinism(SEED)
    model = build_model(view).to(device)
    optimizer, scheduler, scaler = build_optimizer(model)
    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(SEED)
    train_positions = np.arange(len(view.index["train"]), dtype=np.int64)
    val_positions = np.arange(len(view.index["validation"]), dtype=np.int64)
    logs: list[dict] = []
    start_epoch = 1
    best_loss, best_epoch, stale = float("inf"), 0, 0
    resumed = False
    repaired_log = False
    run_start = time.time()
    last_path = run_dir / "last.pt"
    if last_path.exists():
        ckpt = load_trusted_checkpoint(last_path, run_signature, device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        restore_rng_state(ckpt["rng_state"], shuffle_gen)
        logs = list(ckpt["training_log"])
        start_epoch = int(ckpt["next_epoch"])
        best_loss, best_epoch, stale = float(ckpt["best_loss"]), int(ckpt["best_epoch"]), int(ckpt["patience_counter"])
        resumed = True
        # 日志与检查点一致性核对/修复，保留原件
        log_path = run_dir / "training_log.csv"
        if log_path.exists():
            disk_log = pd.read_csv(log_path)
            if len(disk_log) != len(logs) or (len(disk_log) and int(disk_log["epoch"].iloc[-1]) != int(ckpt["epoch"])):
                backup = run_dir / "training_log.pre_repair.csv"
                if not backup.exists():
                    backup.write_bytes(log_path.read_bytes())
                repaired_log = True
        atomic_csv(pd.DataFrame(logs, columns=["epoch", "train_nll", "validation_nll", "learning_rate", "elapsed_seconds"]), log_path)
        log(f"  resumed from epoch {ckpt['epoch']} (next={start_epoch}) best_epoch={best_epoch} best_loss={best_loss:.6f}")
        if ckpt.get("finished"):
            start_epoch = EPOCHS + 1
    stop_reason = ""
    if start_epoch <= EPOCHS:
        for epoch in range(start_epoch, EPOCHS + 1):
            t_epoch = time.time()
            tr = train_epoch(model, view, train_positions, optimizer, device, shuffle_gen, scaler)
            va = evaluate_loss(model, view, "validation", val_positions, device)
            val_nll = float(va["nll"])
            scheduler.step(val_nll)
            lr_now = float(optimizer.param_groups[0]["lr"])
            improved = (best_epoch == 0) or (best_loss - val_nll > MIN_DELTA)
            if improved:
                best_loss, best_epoch, stale = val_nll, epoch, 0
                atomic_torch_save(model.state_dict(), run_dir / "best_model.pt")
            else:
                stale += 1
            elapsed = time.time() - t_epoch
            logs.append({"epoch": epoch, "train_nll": float(tr["train_nll"]), "validation_nll": val_nll,
                         "learning_rate": lr_now, "elapsed_seconds": float(elapsed)})
            atomic_csv(pd.DataFrame(logs)[["epoch", "train_nll", "validation_nll", "learning_rate", "elapsed_seconds"]], run_dir / "training_log.csv")
            finished = False
            if not improved and stale >= PATIENCE:
                stop_reason = "early_stopping"
                finished = True
            elif epoch == EPOCHS:
                stop_reason = "max_epochs"
                finished = True
            save_last_checkpoint(last_path, model, optimizer, scheduler, scaler, shuffle_gen, epoch=epoch, next_epoch=epoch + 1,
                                 best_loss=best_loss, best_epoch=best_epoch, patience_counter=stale, training_log=logs,
                                 config_signature=run_signature, finished=finished, stop_reason=stop_reason,
                                 extra={"experiment": experiment, "train_updates_epoch": int(tr["updates"])})
            log(f"  {experiment} ep {epoch:02d}/{EPOCHS} train_nll={tr['train_nll']:.6f} val_nll={val_nll:.6f} lr={lr_now:.2e} time={elapsed:.1f}s best={best_epoch}")
            if finished:
                break
    if not stop_reason:
        if len(logs) >= EPOCHS:
            stop_reason = "max_epochs"
        else:
            stop_reason = "early_stopping"
    # ---- post-fit validation evaluation with best weights ----
    best_path = run_dir / "best_model.pt"
    if not best_path.exists():
        raise RuntimeError(f"{experiment} 缺少最佳权重")
    state = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    log(f"  {experiment} validation inference (457 sequences, FP32)")
    val_pred = predict_split(model, view, "validation", device)
    threshold, threshold_detail = select_probability_threshold(val_pred["probability"], val_pred["target"], view.mask_np)
    val_metrics, val_cal = build_metrics(val_pred, view, "validation", threshold, include_spatial=True)
    val_metrics["threshold_selection"] = "validation_only_max_f1; tie -> smallest threshold"
    val_metrics["threshold_search"] = threshold_detail
    write_atomic_json(run_dir / "validation_metrics.json", val_metrics)
    val_cal.assign(split="validation").to_csv(run_dir / "calibration_validation.csv", index=False)
    reload_res = reload_and_crosscheck(view, best_path, device, run_dir=run_dir)
    if not reload_res["passed"]:
        raise AssertionError(f"reload check 失败: {reload_res}")
    n_params = int(sum(p.numel() for p in model.parameters()))
    report = {
        "schema": "study_v1_model_report_v1", "experiment": experiment, "model": "LightweightDistributionalConvGRU",
        "probabilistic_head": "hurdle_negative_binomial", "seed": SEED, "allocation": view.plan["allocation"],
        "channels": view.plan["channels"], "channel_counts": view.feature_counts(), "parameter_count": n_params,
        "status": "complete" if (run_dir / "test_metrics.json").exists() and (OUT / "freeze.json").exists() else "fitted",
        "best_epoch": int(best_epoch), "best_validation_nll": float(best_loss), "epochs_completed": int(len(logs)),
        "stop_reason": stop_reason, "split_counts": {"train": int(sc.SPLIT_COUNTS["train"]), "validation": int(sc.SPLIT_COUNTS["validation"]), "test": int(sc.SPLIT_COUNTS["test"])},
        "decision_threshold": float(threshold), "seed_used": SEED, "device": str(device),
        "effective_batch": EFFECTIVE_BATCH, "physical_batch": PHYSICAL_BATCH,
        "gradient_accumulation": int(math.ceil(EFFECTIVE_BATCH / PHYSICAL_BATCH)),
        "training_seconds": float(sum(float(r["elapsed_seconds"]) for r in logs)),
        "early_stopping_basis": {"metric": "validation area_weighted_nll", "patience": PATIENCE, "min_delta": MIN_DELTA,
                                 "best_epoch": int(best_epoch), "stale_epochs_after_best": int(len(logs) - best_epoch),
                                 "first_epoch_saved": True, "rule": "improve iff best-current > 1e-4; stale>=8 => early_stopping"},
        "missing_policy": view.manifest["missing_policy"], "signatures": {
            "data_signature": config["data_signature"], "split_signature": config["split_signature"],
            "target_signature": config["target_signature"], "view_signature": config["view_signature"], "run_signature": run_signature,
        },
        "checkpoint": {"resumed": resumed, "log_repaired": repaired_log, "best_model_sha256": sha_file(best_path)},
        "run_dir": run_dir.relative_to(OUT).as_posix(), "run_signature": run_signature, "metrics_version": METRICS_VERSION,
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda},
        "completed_local": pd.Timestamp.now().isoformat(),
    }
    write_atomic_json(run_dir / "model_report.json", report)
    return {"experiment": experiment, "run_dir": run_dir, "skipped": False, "run_signature": run_signature,
            "threshold": threshold, "best_epoch": best_epoch, "best_validation_nll": best_loss, "status": report["status"],
            "seconds": time.time() - run_start}


def write_freeze(fitted_results: list[dict] | None = None) -> dict:
    runs = {}
    for exp in TRAIN_QUEUE:
        # find the latest run dir containing model_report.json with a matching signature
        exp_root = RUNS_DIR / exp / f"seed_{SEED}"
        candidates = sorted(exp_root.glob("*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True) if exp_root.exists() else []
        if not candidates:
            raise FileNotFoundError(f"未找到 {exp} 正式配置")
        run_dir = candidates[0].parent
        conf = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        rep = json.loads((run_dir / "model_report.json").read_text(encoding="utf-8"))
        val = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
        best = run_dir / "best_model.pt"
        if not best.exists():
            raise FileNotFoundError(f"缺少 {exp} best_model.pt")
        runs[exp] = {
            "run_signature": conf["run_signature"], "best_sha256": sha_file(best), "threshold": float(val["decision_threshold"]),
            "best_epoch": int(rep["best_epoch"]), "best_validation_nll": float(rep["best_validation_nll"]),
            "run_dir": run_dir.relative_to(OUT).as_posix(), "config_summary": {
                "experiment": exp, "seed": SEED, "allocation": conf["allocation"], "channels": conf["channels"],
                "model": conf["model"], "model_width": conf["model_width"], "optimizer": conf["optimizer"],
                "learning_rate": conf["learning_rate"], "weight_decay": conf["weight_decay"], "epochs": conf["epochs"],
                "effective_batch": conf["effective_batch"], "physical_batch": conf["physical_batch"],
                "gradient_accumulation": conf["gradient_accumulation"], "early_stopping": conf["early_stopping"],
                "scheduler": conf["scheduler"], "grad_clip_norm": conf["grad_clip_norm"], "amp": conf["amp"],
                "determinism": conf["determinism"], "device": conf["device"],
            },
            "signatures": {k: conf[k] for k in ("data_signature", "split_signature", "target_signature", "view_signature")},
        }
    first = next(iter(runs.values()))
    freeze = {
        "schema": "study_v1_freeze_v1", "split_signature": first["signatures"]["split_signature"],
        "data_signature": first["signatures"]["data_signature"], "target_signature": first["signatures"]["target_signature"],
        "frozen_local": pd.Timestamp.now().isoformat(), "runs": runs,
        "evaluation_protocol": {
            "test_predictions_only_after_freeze": True, "threshold_fixed_from_validation": True,
            "metrics_version": METRICS_VERSION, "primary_metric": "area_weighted_nll",
            "pr_auc_definition": "average_precision_grouped_ties (order-independent)",
            "test_split": "544 sequences, 2023-04-03 12:00 onward, local naive ISO timestamps",
            "diagnostics_only": ["CRPS", "WIS", "interval coverage/width", "spatial tolerance", "top-k hotspot", "calibration"],
        },
    }
    write_atomic_json(OUT / "freeze.json", freeze)
    return freeze


def run_fit(device: torch.device) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for exp in TRAIN_QUEUE:
        res = run_formal_experiment(exp, device)
        results.append(res)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    freeze = write_freeze(results)
    log(f"freeze.json written: runs={list(freeze['runs'])}")
    log("fit mode complete (no test predictions generated)")


# =============================================================================
# Frozen evaluation (test)
# =============================================================================
def run_evaluate(device: torch.device) -> None:
    freeze_path = OUT / "freeze.json"
    if not freeze_path.exists():
        raise FileNotFoundError("缺少 freeze.json；先完成 fit 模式")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    for exp in TRAIN_QUEUE:
        fr = freeze["runs"][exp]
        run_dir = OUT / fr["run_dir"]
        conf = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if conf["run_signature"] != fr["run_signature"]:
            raise AssertionError(f"{exp} run_signature 与冻结不一致")
        best = run_dir / "best_model.pt"
        if sha_file(best) != fr["best_sha256"]:
            raise AssertionError(f"{exp} 最佳权重哈希与冻结不一致")
        val = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
        threshold = float(fr["threshold"])
        if abs(float(val["decision_threshold"]) - threshold) > 1e-8:
            raise AssertionError(f"{exp} 验证阈值与冻结不一致")
        view = ViewData(exp)
        configure_determinism(SEED)
        model = build_model(view).to(device)
        model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
        model.eval()
        log(f"== frozen test evaluation {exp} (544 sequences, FP32, threshold={threshold}) ==")
        t0 = time.time()
        test_pred = predict_split(model, view, "test", device)
        if test_pred["target"].shape[0] != sc.SPLIT_COUNTS["test"]:
            raise AssertionError("测试序列数异常")
        metrics, calib = build_metrics(test_pred, view, "test", threshold, include_spatial=True)
        metrics["threshold_selection"] = "frozen_from_validation"
        metrics["nll_definition"] = "hurdle_nb weighted mean over effective cells * analysis_weight"
        metrics["pr_auc_definition"] = "average_precision_grouped_ties (order-independent)"
        write_atomic_json(run_dir / "test_metrics.json", metrics)
        calib.assign(split="test").to_csv(run_dir / "calibration_test.csv", index=False)
        origin = origin_loss_table(test_pred, view)
        atomic_csv(origin, run_dir / "loss_by_origin.csv")
        recon = float(origin["nll_sum"].sum() / origin["weight_sum"].sum())
        if abs(recon - float(metrics["area_weighted_nll"])) > 1e-5 * max(1.0, abs(float(metrics["area_weighted_nll"]))):
            raise AssertionError(f"{exp} 逐起点 NLL 与 test_metrics 不一致: {recon} vs {metrics['area_weighted_nll']}")
        rep = json.loads((run_dir / "model_report.json").read_text(encoding="utf-8"))
        rep["status"] = "complete"
        rep["test"] = {"n_sequences": int(metrics["n_sequences"]), "area_weighted_nll": float(metrics["area_weighted_nll"]),
                       "brier": float(metrics["brier"]), "pr_auc": float(metrics["pr_auc"]), "f1": float(metrics["f1"]),
                       "count_mae": float(metrics["count_mae"]), "decision_threshold": threshold}
        rep["test_evaluated_local"] = pd.Timestamp.now().isoformat()
        rep["test_inference_seconds"] = time.time() - t0
        write_atomic_json(run_dir / "model_report.json", rep)
        log(f"  {exp} test NLL={metrics['area_weighted_nll']:.6f} brier={metrics['brier']:.6f} pr_auc={metrics['pr_auc']:.6f} f1={metrics['f1']:.6f} MAE={metrics['count_mae']:.6f}")
    log("evaluate mode complete")


# =============================================================================
# Smoke mode
# =============================================================================
def select_smoke_positions(split: str) -> list[int]:
    idx = SPLIT_DF.loc[SPLIT_DF["split"].eq(split)].reset_index(drop=True)
    cross, same = [], []
    for i, s in idx["candidate_start_index"].items():
        yrs = set(FRAMES[int(s): int(s) + LOOKBACK].year.tolist())
        (cross if len(yrs) == 2 else same).append(int(i))
    if split == "train":
        chosen = cross[:2] + same[: SMOKE_TRAIN_SAMPLES - 2]
        return chosen
    chosen = cross[:2] + same[: SMOKE_VAL_SAMPLES - 2]
    return chosen[:SMOKE_VAL_SAMPLES]


def branch_input_stats(batch: dict, view: ViewData) -> dict:
    stats = {}
    stats["fast"] = {"shape": list(batch["fast"].shape), "dtype": str(batch["fast"].dtype),
                     "min": float(batch["fast"].min().item()), "max": float(batch["fast"].max().item()),
                     "std": float(batch["fast"].std().item()), "nonzero_fraction": float((batch["fast"] != 0).float().mean().item())}
    stats["temporal"] = {"shape": list(batch["temporal"].shape), "dtype": str(batch["temporal"].dtype),
                         "min": float(batch["temporal"].min().item()), "max": float(batch["temporal"].max().item()),
                         "std": float(batch["temporal"].std().item())}
    s = batch["socioeconomic"]
    stats["socioeconomic"] = None if s is None else {
        "shape": list(s.shape), "dtype": str(s.dtype), "min": float(s.min().item()), "max": float(s.max().item()),
        "std": float(s.std().item()), "nonzero_fraction": float((s != 0).float().mean().item()),
        "year_index_shape": list(batch["socioeconomic_year_index"].shape),
        "year_index_unique": sorted(int(x) for x in torch.unique(batch["socioeconomic_year_index"]).cpu().tolist()),
    }
    st = batch["static"]
    stats["static"] = None if st is None else {"shape": list(st.shape), "dtype": str(st.dtype), "min": float(st.min().item()),
                                              "max": float(st.max().item()), "std": float(st.std().item())}
    stats["target"] = {"shape": list(batch["target_count"].shape), "dtype": str(batch["target_count"].dtype),
                       "min": float(batch["target_cpu"][:, view.mask_np].min()), "max": float(batch["target_cpu"][:, view.mask_np].max()),
                       "valid_cells": int(view.mask_np.sum()), "nonzero_fraction": float((batch["target_cpu"][:, view.mask_np] != 0).mean())}
    stats["mask_shape"] = list(batch["mask"].shape)
    stats["logits_shape"] = None
    return stats


def run_smoke(device: torch.device) -> dict:
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "schema": "study_v1_smoke_report_v1", "mode": "smoke", "device": str(device),
        "timestamp_local": pd.Timestamp.now().isoformat(),
        "effective_batch_formal": EFFECTIVE_BATCH, "physical_batch_formal": PHYSICAL_BATCH,
        "amp_enabled": bool(USE_AMP), "amp_dtype": AMP_DTYPE, "seed": SEED,
        "predictions_generated_splits": [],
        "test_predictions_generated": False, "formal_directories_written": False,
        "smoke_is_not_completion_marker": True, "experiments": {},
    }
    train_pos = np.array(select_smoke_positions("train"), dtype=np.int64)
    val_pos = np.array(select_smoke_positions("validation"), dtype=np.int64)
    if len(train_pos) != SMOKE_TRAIN_SAMPLES or len(val_pos) != SMOKE_VAL_SAMPLES:
        raise AssertionError(f"试跑样本数异常 train={len(train_pos)} val={len(val_pos)}")
    # confirm cross-year & same-year included
    train_years_sets = [set(FRAMES[int(SPLIT_DF.loc[SPLIT_DF['split'].eq('train'), 'candidate_start_index'].iloc[p]): int(SPLIT_DF.loc[SPLIT_DF['split'].eq('train'), 'candidate_start_index'].iloc[p]) + LOOKBACK].year.tolist()) for p in train_pos]

    def smoke_experiment(experiment: str, update_steps: int = 2) -> dict:
        view = ViewData(experiment)
        configure_determinism(SEED)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = build_model(view).to(device)
        optimizer, scheduler, scaler = build_optimizer(model)
        gen = torch.Generator()
        gen.manual_seed(SEED)
        before = parameters_snapshot(model)
        step_results = []
        diagnostics = []
        t0 = time.time()
        for step in range(update_steps):
            tr = train_epoch(model, view, train_pos, optimizer, device, gen, scaler, diagnostics=True)
            step_results.append({"train_nll": float(tr["train_nll"]), "elapsed_seconds": float(tr["elapsed_seconds"]),
                                 "updates": int(tr["updates"]), "num_sum": float(tr["num_sum"]), "den_sum": float(tr["den_sum"])})
            diagnostics.append(tr["diagnostics"])
        train_elapsed = time.time() - t0
        # parameter change after at least two updates
        changed, max_change = 0, 0.0
        for n, p in model.named_parameters():
            d = float((p.detach() - before[n]).abs().max().item())
            if d > 0:
                changed += 1
            max_change = max(max_change, d)
        # full-city first batch diagnostics
        model.eval()
        batch = view.load_batch("train", train_pos[: min(PHYSICAL_BATCH, len(train_pos))], device)
        stats = branch_input_stats(batch, view)
        with torch.no_grad():
            logits = forward_model(model, batch, device, use_amp=False)
            st = hurdle_nb_statistics(logits)
        stats["logits_shape"] = list(logits.shape)
        stats["logits_dtype"] = str(logits.dtype)
        stats["logits_min_max"] = [float(logits.min().item()), float(logits.max().item())]
        stats["probability_min_max"] = [float(st["occurrence_probability"].min().item()), float(st["occurrence_probability"].max().item())]
        stats["expected_min_max"] = [float(st["expected_count"].min().item()), float(st["expected_count"].max().item())]
        stats["mean_min_max"] = [float(st["mean"].min().item()), float(st["mean"].max().item())]
        stats["dispersion_min_max"] = [float(st["dispersion"].min().item()), float(st["dispersion"].max().item())]
        finite_ok = bool(torch.isfinite(logits).all().item())
        ranges_ok = bool(stats["probability_min_max"][0] >= 0 and stats["probability_min_max"][1] <= 1 and stats["mean_min_max"][0] > 0
                         and stats["dispersion_min_max"][0] > 0 and stats["expected_min_max"][0] >= 0)
        # real validation forward
        model.eval()
        val_res = evaluate_loss(model, view, "validation", val_pos, device)
        # gradients branch summary from first diagnostics of first step
        first_grads = diagnostics[0]["grad_norms"][0] if diagnostics and diagnostics[0]["grad_norms"] else {}
        gpu_peak_alloc = float(torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else 0.0
        gpu_peak_reserved = float(torch.cuda.max_memory_reserved() / 2**30) if device.type == "cuda" else 0.0
        per_step = float(np.mean([r["elapsed_seconds"] for r in step_results]))
        est_train_epoch = per_step * (sc.SPLIT_COUNTS["train"] / max(EFFECTIVE_BATCH, 1)) * 1.0  # one update per 16 samples
        est_val_epoch = float(val_res["elapsed_seconds"]) * (sc.SPLIT_COUNTS["validation"] / max(SMOKE_VAL_SAMPLES, 1))
        return {
            "experiment": experiment, "channels": view.feature_counts(), "input_shapes": {
                "fast": list(batch["fast"].shape), "temporal": list(batch["temporal"].shape),
                "socioeconomic": None if batch["socioeconomic"] is None else list(batch["socioeconomic"].shape),
                "static": None if batch["static"] is None else list(batch["static"].shape),
                "year_index": list(batch["socioeconomic_year_index"].shape),
                "logits": list(logits.shape),
            },
            "branch_stats": stats, "finite_logits": finite_ok, "probability_and_expected_ranges_ok": ranges_ok,
            "step_results": step_results, "diagnostics": diagnostics,
            "branch_gradients_first_update": first_grads,
            "gradients_all_finite": bool(all(g.get("finite", False) for g in first_grads.values())),
            "branch_gradients_nonzero": {k: v.get("grad_norm", 0.0) > 0 for k, v in first_grads.items()},
            "parameters_changed_after_updates": {"changed_parameter_tensors": changed, "max_abs_change": max_change},
            "validation_subset": {"n_sequences": len(val_pos), "nll": float(val_res["nll"]), "elapsed_seconds": float(val_res["elapsed_seconds"])},
            "timing": {"two_update_steps_seconds": train_elapsed, "mean_step_seconds": per_step,
                       "estimated_train_epoch_seconds": float(est_train_epoch), "estimated_val_epoch_seconds": float(est_val_epoch),
                       "estimated_full_epoch_seconds": float(est_train_epoch + est_val_epoch)},
            "memory": {"gpu_peak_allocated_gib": gpu_peak_alloc, "gpu_peak_reserved_gib": gpu_peak_reserved, "process_rss_gib": rss_gb()},
            "used_splits": sorted(view.allowed_splits_used),
        }

    for exp in TRAIN_QUEUE:
        log(f"smoke experiment {exp} ...")
        res = smoke_experiment(exp, update_steps=2)
        report["experiments"][exp] = res
        report["predictions_generated_splits"] = sorted(set(report["predictions_generated_splits"]) | set(res["used_splits"]))
        assert res["finite_logits"] and res["probability_and_expected_ranges_ok"]
        assert res["gradients_all_finite"] and res["parameters_changed_after_updates"]["changed_parameter_tensors"] > 0
        assert "test" not in res["used_splits"]
        log(f"  {exp} done: 2-update step={res['timing']['mean_step_seconds']:.2f}s est_epoch={res['timing']['estimated_full_epoch_seconds']:.1f}s gpu_peak={res['memory']['gpu_peak_allocated_gib']:.2f}GiB")

    # ---------------- CORE_TS 2-epoch checkpoint resume trial ----------------
    log("smoke CORE_TS 2-epoch resume trial ...")
    trial_root = SMOKE_DIR / "core_ts_trial"
    trial_root.mkdir(parents=True, exist_ok=True)

    def mini_trial(resume_dir: Path | None, out_dir: Path) -> dict:
        view = ViewData("CORE_TS")
        configure_determinism(SEED)
        run_sig = compute_run_signature(view, "smoke")
        out_dir.mkdir(parents=True, exist_ok=True)
        model = build_model(view).to(device)
        optimizer, scheduler, scaler = build_optimizer(model)
        gen = torch.Generator()
        gen.manual_seed(SEED)
        logs, start_epoch, best_loss, best_epoch, stale = [], 1, float("inf"), 0, 0
        if resume_dir is not None:
            ckpt = load_trusted_checkpoint(resume_dir / "last.pt", run_sig, device)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            restore_rng_state(ckpt["rng_state"], gen)
            logs = list(ckpt["training_log"])
            start_epoch = int(ckpt["next_epoch"])
            best_loss, best_epoch, stale = float(ckpt["best_loss"]), int(ckpt["best_epoch"]), int(ckpt["patience_counter"])
        for epoch in range(start_epoch, SMOKE_EPOCHS + 1):
            t0 = time.time()
            tr = train_epoch(model, view, train_pos, optimizer, device, gen, scaler)
            va = evaluate_loss(model, view, "validation", val_pos, device)
            val_nll = float(va["nll"])
            scheduler.step(val_nll)
            lr_now = float(optimizer.param_groups[0]["lr"])
            improved = best_epoch == 0 or best_loss - val_nll > MIN_DELTA
            if improved:
                best_loss, best_epoch, stale = val_nll, epoch, 0
                atomic_torch_save(model.state_dict(), out_dir / "best_model.pt")
            else:
                stale += 1
            logs.append({"epoch": epoch, "train_nll": float(tr["train_nll"]), "validation_nll": val_nll,
                         "learning_rate": lr_now, "elapsed_seconds": float(time.time() - t0)})
            atomic_csv(pd.DataFrame(logs)[["epoch", "train_nll", "validation_nll", "learning_rate", "elapsed_seconds"]], out_dir / "training_log.csv")
            finished = epoch == SMOKE_EPOCHS
            save_last_checkpoint(out_dir / "last.pt", model, optimizer, scheduler, scaler, gen, epoch=epoch, next_epoch=epoch + 1,
                                 best_loss=best_loss, best_epoch=best_epoch, patience_counter=stale, training_log=logs,
                                 config_signature=run_sig, finished=finished, stop_reason="max_epochs" if finished else "")
        opt_steps = [int(v["step"].item()) if torch.is_tensor(v.get("step")) else int(v.get("step", 0)) for v in optimizer.state.values() if isinstance(v, dict) and "step" in v]
        return {"logs": logs, "params": parameters_snapshot(model), "best_loss": best_loss, "best_epoch": best_epoch,
                "optimizer_step_max": max(opt_steps) if opt_steps else 0, "lr": float(optimizer.param_groups[0]["lr"]),
                "signature": run_sig, "used_splits": sorted(view.allowed_splits_used), "view": view,
                "model": model}

    # uninterrupted reference
    ref_dir = trial_root / "reference_uninterrupted"
    if ref_dir.exists():
        for p in ref_dir.glob("*"):
            p.unlink()
    ref = mini_trial(None, ref_dir)
    # interrupted: epoch 1 only saved, then fully rebuild objects and continue epoch 2
    int_dir = trial_root / "interrupted_resumed"
    if int_dir.exists():
        for p in int_dir.glob("*"):
            p.unlink()
    view = ViewData("CORE_TS")
    configure_determinism(SEED)
    sig = compute_run_signature(view, "smoke")
    model = build_model(view).to(device)
    optimizer, scheduler, scaler = build_optimizer(model)
    gen = torch.Generator()
    gen.manual_seed(SEED)
    t0 = time.time()
    tr1 = train_epoch(model, view, train_pos, optimizer, device, gen, scaler)
    va1 = evaluate_loss(model, view, "validation", val_pos, device)
    val_nll1 = float(va1["nll"])
    scheduler.step(val_nll1)
    lr1 = float(optimizer.param_groups[0]["lr"])
    logs1 = [{"epoch": 1, "train_nll": float(tr1["train_nll"]), "validation_nll": val_nll1, "learning_rate": lr1, "elapsed_seconds": float(time.time() - t0)}]
    atomic_torch_save(model.state_dict(), int_dir / "best_model.pt")
    save_last_checkpoint(int_dir / "last.pt", model, optimizer, scheduler, scaler, gen, epoch=1, next_epoch=2,
                         best_loss=val_nll1, best_epoch=1, patience_counter=0, training_log=logs1,
                         config_signature=sig, finished=False, stop_reason="")
    del model, optimizer, scheduler, scaler, gen
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    # reload from disk into fresh objects and run epoch 2
    view2 = ViewData("CORE_TS")
    configure_determinism(SEED)  # will be overridden by restored rng
    model2 = build_model(view2).to(device)
    optimizer2, scheduler2, scaler2 = build_optimizer(model2)
    gen2 = torch.Generator()
    gen2.manual_seed(SEED + 999)  # intentionally wrong seed to prove checkpoint RNG restores it
    ckpt = load_trusted_checkpoint(int_dir / "last.pt", sig, device)
    model2.load_state_dict(ckpt["model_state"])
    optimizer2.load_state_dict(ckpt["optimizer_state"])
    scheduler2.load_state_dict(ckpt["scheduler_state"])
    restore_rng_state(ckpt["rng_state"], gen2)
    logs2 = list(ckpt["training_log"])
    opt_step_at_resume = max(int(v["step"].item()) if torch.is_tensor(v.get("step")) else int(v.get("step", 0)) for v in optimizer2.state.values() if isinstance(v, dict) and "step" in v)
    t0 = time.time()
    tr2 = train_epoch(model2, view2, train_pos, optimizer2, device, gen2, scaler2)
    va2 = evaluate_loss(model2, view2, "validation", val_pos, device)
    val_nll2 = float(va2["nll"])
    scheduler2.step(val_nll2)
    lr2 = float(optimizer2.param_groups[0]["lr"])
    improved2 = val_nll2 < float(ckpt["best_loss"]) - MIN_DELTA
    logs2.append({"epoch": 2, "train_nll": float(tr2["train_nll"]), "validation_nll": val_nll2, "learning_rate": lr2, "elapsed_seconds": float(time.time() - t0)})
    best_loss2, best_epoch2, stale2 = (val_nll2, 2, 0) if improved2 else (float(ckpt["best_loss"]), int(ckpt["best_epoch"]), int(ckpt["patience_counter"]) + 1)
    if improved2:
        atomic_torch_save(model2.state_dict(), int_dir / "best_model.pt")
    atomic_csv(pd.DataFrame(logs2)[["epoch", "train_nll", "validation_nll", "learning_rate", "elapsed_seconds"]], int_dir / "training_log.csv")
    save_last_checkpoint(int_dir / "last.pt", model2, optimizer2, scheduler2, scaler2, gen2, epoch=2, next_epoch=3,
                         best_loss=best_loss2, best_epoch=best_epoch2, patience_counter=stale2, training_log=logs2,
                         config_signature=sig, finished=True, stop_reason="max_epochs")
    # compare interrupted-resumed vs uninterrupted reference
    max_param_diff = 0.0
    for n, p in model2.named_parameters():
        max_param_diff = max(max_param_diff, float((p.detach() - ref["params"][n]).abs().max().item()))
    log_diffs = []
    for a, b in zip(logs2, ref["logs"]):
        log_diffs.append({"epoch": a["epoch"], "train_nll_abs_diff": abs(a["train_nll"] - b["train_nll"]),
                          "validation_nll_abs_diff": abs(a["validation_nll"] - b["validation_nll"]),
                          "learning_rate_abs_diff": abs(a["learning_rate"] - b["learning_rate"])})
    max_log_diff = max(max(d["train_nll_abs_diff"], d["validation_nll_abs_diff"]) for d in log_diffs)
    # reload check on CORE_TS best of reference
    reload_res = reload_and_crosscheck(ref["view"], ref_dir / "best_model.pt", device,
                                       run_dir=None, fixed_positions=list(val_pos[: min(4, len(val_pos))]))
    resume_trial = {
        "experiment": "CORE_TS", "epochs": SMOKE_EPOCHS, "n_train_sequences": int(len(train_pos)), "n_val_sequences": int(len(val_pos)),
        "trial_root": str(trial_root.relative_to(OUT)),
        "uninterrupted": {"logs": ref["logs"], "best_epoch": ref["best_epoch"], "best_loss": ref["best_loss"],
                          "optimizer_step_max": ref["optimizer_step_max"], "lr": ref["lr"]},
        "interrupted_resumed": {"epoch1_saved_epoch": 1, "resumed_next_epoch": 2, "optimizer_step_at_resume": opt_step_at_resume,
                                 "logs": logs2, "best_epoch": best_epoch2, "best_loss": best_loss2, "lr": lr2},
        "continuity_checks": {
            "log_epochs": [r["epoch"] for r in logs2], "max_log_abs_diff": float(max_log_diff),
            "max_parameter_abs_diff": float(max_param_diff), "lr_match": abs(lr2 - ref["lr"]) < 1e-12,
            "best_epoch_match": best_epoch2 == ref["best_epoch"], "best_loss_diff": abs(best_loss2 - ref["best_loss"]),
            "optimizer_step_continuity": opt_step_at_resume == 1,
            "tolerance": 1e-6, "passed": bool(max_log_diff <= 1e-6 and max_param_diff <= 1e-5 and opt_step_at_resume == 1 and abs(lr2 - ref["lr"]) < 1e-12),
        },
        "checkpoint_fields_present": sorted(list(torch.load(int_dir / "last.pt", map_location="cpu", weights_only=False).keys())),
        "reload_check": reload_res,
        "test_predictions_generated": False,
    }
    if not resume_trial["continuity_checks"]["passed"]:
        raise AssertionError(f"断点续跑试验未通过: {resume_trial['continuity_checks']}")
    if not reload_res["passed"]:
        raise AssertionError(f"试跑重载/NLL 对账未通过: {reload_res}")
    report["core_ts_resume_trial"] = resume_trial
    report["predictions_generated_splits"] = sorted(set(report["predictions_generated_splits"]) | set(ref["used_splits"]))
    assert "test" not in report["predictions_generated_splits"]
    report["test_predictions_generated"] = False
    report["formal_directories_written"] = False
    report["notes"] = [
        "试跑仅写入 outputs/study_v1/smoke/；未生成 test 预测、未写 runs/、freeze.json 或 first_batch.json",
        "全城前向与两次参数更新均使用真实训练/验证序列（含跨年与同年序列）",
        "断点试验先保存 epoch1 last.pt，销毁对象后由独立重建模型恢复并完成 epoch2，与未中断参考一致",
    ]
    write_atomic_json(SMOKE_DIR / "smoke_report.json", report)
    log(f"smoke_report.json written: {SMOKE_DIR / 'smoke_report.json'}")
    return report


if __name__ == "__main__":
    # 第二阶段消融以模块方式导入本文件的模型与训练函数，避免导入时触发首轮流程
    device = select_device(DEVICE_PREF)
    if MODE == "smoke":
        run_smoke(device)
    elif MODE == "fit":
        run_fit(device)
    elif MODE == "evaluate":
        run_evaluate(device)
    else:
        raise ValueError(f"未知 MODE={MODE}; 可选 smoke/fit/evaluate")
