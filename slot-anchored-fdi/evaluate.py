#!/usr/bin/env python3
"""ประเมินโมเดลด้วย FDI-Correspondence metrics.

ตัวอย่าง:
    python evaluate.py --checkpoint outputs/best.pth --config configs/dentex.yaml
    python evaluate.py --synthetic            # ประเมินโมเดล random บนข้อมูลสังเคราะห์
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fdi.config import Config  # noqa: E402
from fdi.data import build_dataset, collate_fn  # noqa: E402
from fdi.engine import evaluate, load_checkpoint  # noqa: E402
from fdi.losses import FixedAssignmentCriterion  # noqa: E402
from fdi.models import build_model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    cfg = Config.load(args.config)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    val_set = build_dataset(cfg.data, "val", synthetic=args.synthetic)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, collate_fn=collate_fn)

    model = build_model(cfg.model).to(device)
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, map_location=device)
        print(f"โหลด checkpoint: {args.checkpoint}")
    criterion = FixedAssignmentCriterion(cfg.loss).to(device)

    metrics = evaluate(model, criterion, val_loader, device, cfg)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
