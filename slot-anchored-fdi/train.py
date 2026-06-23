#!/usr/bin/env python3
"""สคริปต์เทรน Slot-Anchored FDI Transformer.

ตัวอย่าง:
    # ทดสอบ pipeline ด้วยข้อมูลสังเคราะห์ (ไม่ต้องต่อเน็ต/ไม่ต้องมี dataset)
    python train.py --synthetic --epochs 2 --device cpu

    # เทรนจริงด้วย DENTEX (COCO-style) บน GPU
    python train.py --config configs/dentex.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# ทำให้ import ได้ทั้งแบบติดตั้ง (pip install -e .) และรันตรงจาก repo
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fdi.config import Config  # noqa: E402
from fdi.data import build_dataset, collate_fn  # noqa: E402
from fdi.engine import (  # noqa: E402
    build_optimizer,
    evaluate,
    save_checkpoint,
    train_one_epoch,
    load_checkpoint,
)
from fdi.losses import FixedAssignmentCriterion  # noqa: E402
from fdi.models import build_model  # noqa: E402
from fdi.utils import count_parameters, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="เทรน Slot-Anchored FDI Transformer")
    p.add_argument("--config", type=str, default=None, help="ไฟล์ YAML config")
    p.add_argument("--synthetic", action="store_true", help="ใช้ข้อมูลสังเคราะห์ (ไม่ต้องมี dataset)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.load(args.config)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.device is not None:
        cfg.train.device = args.device
    if args.output_dir is not None:
        cfg.train.output_dir = args.output_dir
    if args.resume is not None:
        cfg.train.resume = args.resume
    if args.no_amp:
        cfg.train.amp = False

    set_seed(cfg.train.seed)
    device = torch.device(cfg.train.device if torch.cuda.is_available() or cfg.train.device == "cpu" else "cpu")
    if cfg.train.device == "cuda" and device.type == "cpu":
        print("[warn] ขอ cuda แต่ไม่พบ GPU — ใช้ CPU แทน")

    # ---------- data ----------
    train_set = build_dataset(cfg.data, "train", synthetic=args.synthetic)
    val_set = build_dataset(cfg.data, "val", synthetic=args.synthetic)
    train_loader = DataLoader(
        train_set, batch_size=cfg.train.batch_size, shuffle=True,
        num_workers=cfg.data.num_workers, collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False,
        num_workers=cfg.data.num_workers, collate_fn=collate_fn,
    )

    # ---------- model ----------
    model = build_model(cfg.model).to(device)
    if cfg.train.grad_checkpointing:
        model.enable_grad_checkpointing(True)
    criterion = FixedAssignmentCriterion(cfg.loss).to(device)
    optimizer = build_optimizer(model, cfg)
    lr_sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.train.lr_drop, gamma=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.amp and device.type == "cuda")

    print(f"พารามิเตอร์ที่เทรนได้: {count_parameters(model):,}")
    print(f"จำนวนภาพ train={len(train_set)} val={len(val_set)} | device={device}")

    start_epoch = 0
    best = -1.0
    if cfg.train.resume:
        ckpt = load_checkpoint(cfg.train.resume, model, optimizer, map_location=device)
        start_epoch = ckpt.get("epoch", 0) + 1
        best = ckpt.get("best", -1.0)
        print(f"resume จาก {cfg.train.resume} ที่ epoch {start_epoch}")

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(out_dir / "config.yaml")

    for epoch in range(start_epoch, cfg.train.epochs):
        print(f"\n=== Epoch {epoch}/{cfg.train.epochs - 1} (lr={optimizer.param_groups[0]['lr']:.2e}) ===")
        train_one_epoch(model, criterion, train_loader, optimizer, device, cfg, epoch, scaler)
        lr_sched.step()

        if (epoch + 1) % cfg.train.eval_every == 0:
            metrics = evaluate(model, criterion, val_loader, device, cfg)
            print(
                f"[eval] IdentityAcc={metrics['identity_accuracy']:.4f} "
                f"Loc-IoU={metrics['loc_given_id_iou']:.4f} "
                f"AbsenceAcc={metrics['absence_accuracy']:.4f} "
                f"MisNum={metrics['misnumbering_rate']:.4f} "
                f"Abstain={metrics['abstain_rate']:.4f} ECE={metrics['ece']:.4f}"
            )
            score = metrics["identity_accuracy"]
            if score > best:
                best = score
                save_checkpoint(out_dir / "best.pth", model, optimizer, epoch, cfg, best)
                print(f"  ↳ บันทึก best.pth (IdentityAcc={best:.4f})")

        if (epoch + 1) % cfg.train.save_every == 0:
            save_checkpoint(out_dir / "last.pth", model, optimizer, epoch, cfg, best)

    save_checkpoint(out_dir / "last.pth", model, optimizer, cfg.train.epochs - 1, cfg, best)
    print(f"\nเสร็จสิ้น best IdentityAcc = {best:.4f}")


if __name__ == "__main__":
    main()
