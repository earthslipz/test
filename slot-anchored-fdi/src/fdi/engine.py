"""Train / evaluate loops — รองรับ AMP, gradient accumulation, grad checkpointing,
gradient clipping เพื่อให้เทรนได้บน RTX 2080 Ti (11 GB)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import Config
from .losses import FixedAssignmentCriterion
from .metrics import FDIMetricAccumulator
from .utils import NestedTensor


def _move_targets(targets, device):
    out = []
    for t in targets:
        out.append({
            "presence": t["presence"].to(device),
            "boxes": t["boxes"].to(device),
            "image_id": t.get("image_id", -1),
        })
    return out


def train_one_epoch(
    model: nn.Module,
    criterion: FixedAssignmentCriterion,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: Config,
    epoch: int,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> dict[str, float]:
    model.train()
    criterion.train()
    accum = max(1, cfg.train.grad_accum_steps)
    optimizer.zero_grad(set_to_none=True)
    running: dict[str, float] = {}
    n = 0
    t0 = time.time()

    for i, (samples, targets) in enumerate(loader):
        samples = samples.to(device) if isinstance(samples, NestedTensor) else samples
        targets = _move_targets(targets, device)

        with torch.autocast(device_type=device.type, enabled=cfg.train.amp and device.type == "cuda"):
            outputs = model(samples)
            loss, logd = criterion(outputs, targets)
            loss = loss / accum

        if not math.isfinite(logd["total"]):
            print(f"[warn] loss ไม่เป็นจำนวนจำกัด ({logd['total']}) — ข้าม step นี้")
            optimizer.zero_grad(set_to_none=True)
            continue

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (i + 1) % accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            if cfg.train.clip_max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_max_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        for k, v in logd.items():
            running[k] = running.get(k, 0.0) + v
        n += 1
        if (i + 1) % cfg.train.log_every == 0:
            avg = {k: v / n for k, v in running.items()}
            speed = n / (time.time() - t0 + 1e-9)
            print(
                f"  epoch {epoch} step {i+1}/{len(loader)} | "
                f"total {avg['total']:.4f} presence {avg['presence']:.4f} "
                f"bbox {avg['bbox']:.4f} giou {avg['giou']:.4f} | {speed:.2f} it/s"
            )
    return {k: v / max(n, 1) for k, v in running.items()}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    criterion: FixedAssignmentCriterion,
    loader: DataLoader,
    device: torch.device,
    cfg: Config,
) -> dict[str, float]:
    model.eval()
    criterion.eval()
    acc = FDIMetricAccumulator()
    loss_running: dict[str, float] = {}
    n = 0
    for samples, targets in loader:
        samples = samples.to(device) if isinstance(samples, NestedTensor) else samples
        targets = _move_targets(targets, device)
        with torch.autocast(device_type=device.type, enabled=cfg.train.amp and device.type == "cuda"):
            outputs = model(samples)
            _, logd = criterion(outputs, targets)
        acc.update(outputs, targets)
        for k, v in logd.items():
            loss_running[k] = loss_running.get(k, 0.0) + v
        n += 1
    metrics = acc.compute()
    metrics.update({"val_" + k: v / max(n, 1) for k, v in loss_running.items()})
    return metrics


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """แยก learning rate ระหว่าง backbone กับส่วนอื่น (backbone LR ต่ำกว่า)."""
    backbone_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone_params if "backbone" in name else other_params).append(p)
    groups = [
        {"params": other_params, "lr": cfg.train.lr},
        {"params": backbone_params, "lr": cfg.train.lr_backbone},
    ]
    return torch.optim.AdamW(groups, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)


def save_checkpoint(path: str | Path, model, optimizer, epoch: int, cfg: Config, best: float):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best": best,
            "config": cfg.to_dict(),
        },
        path,
    )


def load_checkpoint(path: str | Path, model, optimizer=None, map_location="cpu") -> dict:
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt
