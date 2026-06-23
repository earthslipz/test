"""FDI-Correspondence Metrics — วัด "tooth identity" โดยตรง (ไม่ใช่แค่ mAP/IoU).

ตามที่เสนอใน proposal หัวข้อ 3.3 :

  Identity Accuracy   : สัดส่วนฟันที่ detect ถูก *และ* เลข FDI ถูก
  Loc-given-ID (IoU)  : IoU เฉลี่ย เฉพาะฟันที่ระบุ FDI ถูก
  Absence Accuracy    : สัดส่วนการทาย "ว่าง/ฟันหาย" ถูกต้อง
  Mis-numbering Rate  : สัดส่วนฟันที่ detect ได้ แต่ใส่เลขผิด

เนื่องจากเป็น fixed assignment (slot i == FDI i) การวัด identity จึงตรงไปตรงมา:
สำหรับแต่ละ slot เปรียบเทียบสถานะที่ทำนาย (present/absent/uncertain) กับ
ground truth พร้อม IoU ของกล่องในกรณี present

เพิ่ม ECE (Expected Calibration Error) สำหรับความเชื่อมั่นของ presence
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from .constants import ABSENT, PRESENT, UNCERTAIN
from .utils import box_cxcywh_to_xyxy, box_iou


@dataclass
class FDIMetricAccumulator:
    iou_thresh: float = 0.5
    n_ece_bins: int = 10

    # ตัวนับสะสม
    _present_total: int = 0
    _identity_correct: int = 0  # present จริง + ทาย present + IoU>=thresh
    _absent_total: int = 0
    _absence_correct: int = 0
    _detected: int = 0  # ทาย present บน slot ที่มีฟันจริง
    _misnumber: int = 0  # detect ได้แต่ slot ผิด (สำหรับ fixed assignment = ทาย present บน slot ที่ absent จริง)
    _iou_sum: float = 0.0
    _iou_count: int = 0
    _abstain: int = 0
    _conf: list = field(default_factory=list)
    _correct_for_ece: list = field(default_factory=list)

    @torch.no_grad()
    def update(self, outputs: dict, targets: list[dict]) -> None:
        logits = outputs["presence_logits"].detach().cpu()  # [B,S,3]
        boxes = outputs["boxes"].detach().cpu()  # [B,S,4] cxcywh
        probs = logits.softmax(-1)
        pred_state = logits.argmax(-1)  # [B,S]
        conf = probs.max(-1).values  # ความเชื่อมั่นสูงสุด

        B, S = pred_state.shape
        for b in range(B):
            pres_t = targets[b]["presence"].cpu()
            box_t = targets[b]["boxes"].cpu()
            for s in range(S):
                gt = int(pres_t[s])
                pr = int(pred_state[b, s])
                if pr == UNCERTAIN:
                    self._abstain += 1
                # ECE: นับเฉพาะการตัดสินใจ present/absent (ไม่นับ abstain)
                if pr != UNCERTAIN:
                    self._conf.append(float(conf[b, s]))
                    self._correct_for_ece.append(1.0 if pr == gt else 0.0)

                if gt == PRESENT:
                    self._present_total += 1
                    if pr == PRESENT:
                        self._detected += 1
                        iou, _ = box_iou(
                            box_cxcywh_to_xyxy(boxes[b, s]).unsqueeze(0),
                            box_cxcywh_to_xyxy(box_t[s]).unsqueeze(0),
                        )
                        iou = float(iou.item())
                        self._iou_sum += iou
                        self._iou_count += 1
                        if iou >= self.iou_thresh:
                            self._identity_correct += 1
                elif gt == ABSENT:
                    self._absent_total += 1
                    if pr in (ABSENT, UNCERTAIN):
                        self._absence_correct += 1
                    if pr == PRESENT:
                        # ทายว่ามีฟันทั้งที่จริง ๆ ไม่มี -> นับเป็น mis-numbering
                        self._misnumber += 1

    def _ece(self) -> float:
        if not self._conf:
            return 0.0
        conf = torch.tensor(self._conf)
        correct = torch.tensor(self._correct_for_ece)
        bins = torch.linspace(0, 1, self.n_ece_bins + 1)
        ece = 0.0
        n = len(conf)
        for i in range(self.n_ece_bins):
            lo, hi = bins[i], bins[i + 1]
            in_bin = (conf > lo) & (conf <= hi)
            if in_bin.any():
                acc = correct[in_bin].mean().item()
                avg_conf = conf[in_bin].mean().item()
                ece += (in_bin.float().mean().item()) * abs(acc - avg_conf)
        return ece

    def compute(self) -> dict[str, float]:
        present = max(self._present_total, 1)
        absent = max(self._absent_total, 1)
        detected = max(self._detected, 1)
        return {
            "identity_accuracy": self._identity_correct / present,
            "loc_given_id_iou": self._iou_sum / max(self._iou_count, 1),
            "absence_accuracy": self._absence_correct / absent,
            "misnumbering_rate": self._misnumber / (self._present_total + self._absent_total or 1),
            "detection_rate": self._detected / present,
            "abstain_rate": self._abstain / (self._present_total + self._absent_total or 1),
            "ece": self._ece(),
            "n_present": self._present_total,
            "n_absent": self._absent_total,
        }
