#!/usr/bin/env python3
"""Controlled Missing-Teeth Benchmark (proposal 3.4 / 4a).

ลบฟันออกทีละซี่แบบสะสม แล้ววัด Identity Accuracy เทียบกับจำนวนฟันที่ลบ
ผลลัพธ์คือกราฟ/ตาราง "Identity Accuracy vs จำนวนฟันหาย" ซึ่งเป็นหลักฐานหลัก
ของงานวิจัยนี้ (slot-anchored ควรนิ่งกว่า baseline แบบ post-hoc)

ตัวอย่าง:
    python benchmark_missing_teeth.py --synthetic --max-drop 8
    python benchmark_missing_teeth.py --config configs/dentex.yaml \
        --checkpoint outputs/best.pth --max-drop 10 --out outputs/missing_curve.json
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
from fdi.data.missing_teeth import drop_teeth, make_missing_schedule  # noqa: E402
from fdi.engine import load_checkpoint  # noqa: E402
from fdi.metrics import FDIMetricAccumulator  # noqa: E402
from fdi.models import build_model  # noqa: E402
from fdi.utils import nested_tensor_from_tensor_list  # noqa: E402


@torch.no_grad()
def run_curve(model, dataset, device, max_drop: int) -> dict[int, dict]:
    """คืน mapping: จำนวนฟันที่ลบ -> metrics dict."""
    model.eval()
    accs = {k: FDIMetricAccumulator() for k in range(max_drop + 1)}
    for idx in range(len(dataset)):
        image, target = dataset[idx]
        schedule = make_missing_schedule(target, max_drop, seed=idx)
        for k, drop_slots in enumerate(schedule):
            img_k, tgt_k = drop_teeth(image, target, drop_slots, mode="mask")
            samples = nested_tensor_from_tensor_list([img_k]).to(device)
            tgt_dev = {
                "presence": tgt_k["presence"].to(device),
                "boxes": tgt_k["boxes"].to(device),
            }
            out = model(samples)
            accs[k].update(out, [tgt_dev])
    return {k: acc.compute() for k, acc in accs.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--max-drop", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=str, default="outputs/missing_curve.json")
    args = p.parse_args()

    cfg = Config.load(args.config)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    dataset = build_dataset(cfg.data, "val", synthetic=args.synthetic)
    model = build_model(cfg.model).to(device)
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, map_location=device)
        print(f"โหลด checkpoint: {args.checkpoint}")

    curve = run_curve(model, dataset, device, args.max_drop)

    print("\nจำนวนฟันหาย | IdentityAcc | AbsenceAcc | MisNumRate | ECE")
    print("-" * 60)
    for k in sorted(curve):
        m = curve[k]
        print(
            f"   {k:>3}      |   {m['identity_accuracy']:.4f}  |  "
            f"{m['absence_accuracy']:.4f}  |  {m['misnumbering_rate']:.4f}  | {m['ece']:.4f}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(curve, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nบันทึกผลที่ {out_path}")
    print("นำไฟล์นี้ไป plot กราฟ 'Identity Accuracy vs จำนวนฟันหาย' ต่อได้")


if __name__ == "__main__":
    main()
