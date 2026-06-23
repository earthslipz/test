"""Smoke tests — ตรวจว่า forward/backward/metrics/benchmark ทำงานได้บน CPU
โดยใช้ขนาดเล็กพิเศษเพื่อความเร็ว รันด้วย:

    pytest -q
หรือ
    python tests/test_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fdi.config import Config  # noqa: E402
from fdi.constants import NUM_SLOTS  # noqa: E402
from fdi.data import build_dataset, collate_fn  # noqa: E402
from fdi.data.missing_teeth import drop_teeth, make_missing_schedule  # noqa: E402
from fdi.losses import FixedAssignmentCriterion  # noqa: E402
from fdi.metrics import FDIMetricAccumulator  # noqa: E402
from fdi.models import build_model  # noqa: E402


def _tiny_cfg() -> Config:
    cfg = Config()
    cfg.model.pretrained_backbone = False  # ไม่ต้องโหลด weight จากเน็ต
    cfg.model.dec_layers = 2
    cfg.model.dim_feedforward = 128
    cfg.model.hidden_dim = 64
    cfg.model.nheads = 4
    cfg.data.image_size = 128
    return cfg


def test_forward_shapes():
    cfg = _tiny_cfg()
    model = build_model(cfg.model).eval()
    x = torch.randn(2, 3, 128, 64)
    out = model([x[0], x[1]])
    assert out["presence_logits"].shape == (2, NUM_SLOTS, 3)
    assert out["boxes"].shape == (2, NUM_SLOTS, 4)
    assert out["boxes"].min() >= 0 and out["boxes"].max() <= 1.5  # cxcywh normalized-ish


def test_backward_step():
    cfg = _tiny_cfg()
    model = build_model(cfg.model).train()
    crit = FixedAssignmentCriterion(cfg.loss)
    ds = build_dataset(cfg.data, "train", synthetic=True)
    samples, targets = collate_fn([ds[0], ds[1]])
    out = model(samples)
    loss, logd = crit(out, targets)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    print("loss components:", {k: round(v, 4) for k, v in logd.items()})


def test_metrics_run():
    cfg = _tiny_cfg()
    model = build_model(cfg.model).eval()
    ds = build_dataset(cfg.data, "val", synthetic=True)
    acc = FDIMetricAccumulator()
    for i in range(3):
        samples, targets = collate_fn([ds[i]])
        with torch.no_grad():
            out = model(samples)
        acc.update(out, targets)
    m = acc.compute()
    for key in ["identity_accuracy", "absence_accuracy", "misnumbering_rate", "ece"]:
        assert key in m
    print("metrics:", {k: round(v, 4) for k, v in m.items()})


def test_missing_teeth():
    cfg = _tiny_cfg()
    ds = build_dataset(cfg.data, "val", synthetic=True)
    img, tgt = ds[0]
    sched = make_missing_schedule(tgt, max_drop=3, seed=0)
    assert sched[0] == []
    img2, tgt2 = drop_teeth(img, tgt, sched[-1], mode="mask")
    # ฟันที่ลบต้องกลายเป็น absent
    from fdi.constants import ABSENT, PRESENT

    for s in sched[-1]:
        assert tgt2["presence"][s] == ABSENT
    # จำนวน present ต้องลดลง
    assert (tgt2["presence"] == PRESENT).sum() <= (tgt["presence"] == PRESENT).sum()


if __name__ == "__main__":
    test_forward_shapes()
    test_backward_step()
    test_metrics_run()
    test_missing_teeth()
    print("\nผ่านทุก smoke test ✅")
