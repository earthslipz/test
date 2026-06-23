"""Loss สำหรับ Slot-Anchored FDI Transformer.

ต่างจาก DETR ดั้งเดิมที่ใช้ Hungarian matching อิสระ — ที่นี่ใช้
**fixed FDI assignment**: slot i จับคู่กับ ground truth ของ FDI i เสมอ
ทำให้ไม่ต้องทำ bipartite matching และ semantic identity คงที่

องค์ประกอบ:
  1. presence loss (Detect-or-Abstain) — ใช้สูตรแบบ Deep Gamblers /
     "learning with abstention": โมเดลได้ "รางวัล" เมื่อทายถูก แต่ถูกปรับ
     ให้เลือก abstain (uncertain) เมื่อไม่มั่นใจ แทนการเดามั่ว
  2. box L1 + GIoU เฉพาะ slot ที่ ground truth = present
  3. calibration-aware term — บีบให้การกระจายความเชื่อมั่น present/absent
     ไม่ overconfident (เชื่อมโยงกับ ECE)

target ต่อภาพ:
  presence_target : LongTensor[32] ใน {PRESENT(0), ABSENT(1)}
  boxes           : FloatTensor[32,4] cxcywh normalized (ใช้เฉพาะ present)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import LossConfig
from .constants import ABSENT, PRESENT, UNCERTAIN
from .utils import box_cxcywh_to_xyxy, generalized_box_iou


def deep_gamblers_presence_loss(
    logits: Tensor, target: Tensor, reward: float, class_weights: Tensor | None = None
) -> Tensor:
    """presence loss แบบ learning-with-abstention.

    logits: [N, 3] (present, absent, uncertain/abstain)
    target: [N]    ใน {0=present, 1=absent}  (ไม่เคยเป็น 2)
    reward: o ใน (1, 2] — ค่ายิ่งสูง ยิ่ง "กล้า" ทายมากกว่า abstain

    loss = -log( p_target + p_abstain / o )
    เมื่อโมเดลไม่มั่นใจ การเพิ่ม p_abstain จะลด loss ได้ -> เกิด abstention
    ที่มีความหมายเชิงสถิติ
    """
    p = F.softmax(logits, dim=-1)
    p_target = p.gather(1, target.unsqueeze(1)).squeeze(1)  # [N]
    p_abstain = p[:, UNCERTAIN]
    val = p_target + p_abstain / reward
    loss = -torch.log(val.clamp(min=1e-8))
    if class_weights is not None:
        w = class_weights[target]
        loss = loss * w
    return loss.mean()


def calibration_term(logits: Tensor, target: Tensor) -> Tensor:
    """Calibration-aware penalty (proxy ของ ECE).

    ใช้ confidence penalty: ลงโทษการกระจายที่ overconfident บนคู่ present/absent
    ด้วย negative entropy ของ softmax สองคลาส (ไม่รวม abstain) — ส่งเสริมให้
    ความเชื่อมั่นสอดคล้องกับความถูกต้องมากขึ้น
    """
    two = logits[:, [PRESENT, ABSENT]]
    p = F.softmax(two, dim=-1)
    entropy = -(p * p.clamp(min=1e-8).log()).sum(-1)  # สูง = ไม่มั่นใจ
    # ลงโทษเฉพาะกรณีที่ทายผิด (margin ต่ำควรมี entropy สูง)
    pred = two.argmax(-1)
    wrong = (pred != target).float()
    # อยากให้ entropy สูงเมื่อ wrong, ต่ำเมื่อ correct -> penalty = wrong*(-entropy)+correct*entropy*0.1
    return (wrong * (-entropy) + (1 - wrong) * entropy * 0.1).mean()


class FixedAssignmentCriterion(nn.Module):
    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer(
            "presence_class_weights", torch.tensor(cfg.presence_class_weights, dtype=torch.float32)
        )

    def _loss_single(self, out: dict, targets: list[dict]) -> dict[str, Tensor]:
        """คำนวณ loss ของชั้นเดียว (output ชั้นใดชั้นหนึ่ง)."""
        logits = out["presence_logits"]  # [B, S, 3]
        boxes = out["boxes"]  # [B, S, 4] cxcywh
        B, S, _ = logits.shape
        device = logits.device

        pres_target = torch.stack([t["presence"] for t in targets]).to(device)  # [B,S]
        box_target = torch.stack([t["boxes"] for t in targets]).to(device)  # [B,S,4]

        # ---- presence (รวม abstain) ----
        flat_logits = logits.reshape(B * S, 3)
        flat_target = pres_target.reshape(B * S)
        # class weights ครอบคลุมเฉพาะ present/absent (uncertain ไม่อยู่ใน target)
        cw = self.presence_class_weights.to(device)
        presence = deep_gamblers_presence_loss(
            flat_logits, flat_target, reward=1.0 + cw.new_tensor(1.0), class_weights=cw
        )
        calib = calibration_term(flat_logits, flat_target)

        # ---- box (เฉพาะ slot ที่ present) ----
        present_mask = pres_target == PRESENT  # [B,S]
        if present_mask.any():
            pb = boxes[present_mask]  # [M,4]
            tb = box_target[present_mask]
            loss_l1 = F.l1_loss(pb, tb, reduction="mean")
            giou = generalized_box_iou(box_cxcywh_to_xyxy(pb), box_cxcywh_to_xyxy(tb))
            loss_giou = (1 - giou).mean()
        else:
            loss_l1 = boxes.sum() * 0.0
            loss_giou = boxes.sum() * 0.0

        return {
            "presence": presence,
            "calibration": calib,
            "bbox": loss_l1,
            "giou": loss_giou,
        }

    def forward(self, outputs: dict, targets: list[dict]) -> tuple[Tensor, dict[str, float]]:
        c = self.cfg
        losses = self._loss_single(outputs, targets)
        # aux losses (ชั้นกลางของ decoder)
        for i, aux in enumerate(outputs.get("aux_outputs", [])):
            aux_losses = self._loss_single(aux, targets)
            for k, v in aux_losses.items():
                losses[k] = losses[k] + v

        total = (
            c.presence_weight * losses["presence"]
            + c.calibration_weight * losses["calibration"]
            + c.bbox_weight * losses["bbox"]
            + c.giou_weight * losses["giou"]
        )
        logd = {k: float(v.detach()) for k, v in losses.items()}
        logd["total"] = float(total.detach())
        return total, logd
