"""FDI-Anchored Query Slots (หัวใจของแนวคิด "slot-anchored").

แทนที่จะเรียน query embedding อิสระแบบ DETR ดั้งเดิม เราผูก query แต่ละตัว
เข้ากับฟัน FDI หนึ่งซี่อย่างถาวร:

    query 0  -> FDI 11
    query 1  -> FDI 12
    ...
    query 31 -> FDI 48

แต่ละ slot มี:
  * content embedding (เรียนรู้ได้)
  * prior reference point (ตำแหน่งกายวิภาคโดยประมาณบนภาพพาโนรามา)
  * learnable offset + learnable gate 'alpha' ที่ควบคุมว่าจะเชื่อ prior
    มากแค่ไหน เทียบกับ offset ที่ปรับตามเนื้อหาภาพ (content-adaptive)

reference point สุดท้าย = sigmoid( logit(prior) + alpha * offset )
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..constants import FDI_SLOTS, NUM_SLOTS, quadrant_of
from ..utils import inverse_sigmoid


def _anatomical_prior(num_slots: int = NUM_SLOTS) -> Tensor:
    """สร้าง prior ตำแหน่ง (cx, cy) แบบ normalized [0,1] ของฟันแต่ละซี่
    บนภาพพาโนรามา (โดยประมาณตามกายวิภาค):

      * quadrant 1 (บนขวา)  : ครึ่งบน, ไล่จากกึ่งกลางไปทางซ้ายของภาพ
      * quadrant 2 (บนซ้าย) : ครึ่งบน, ไล่จากกึ่งกลางไปทางขวาของภาพ
      * quadrant 3 (ล่างซ้าย): ครึ่งล่าง
      * quadrant 4 (ล่างขวา) : ครึ่งล่าง

    หมายเหตุ: ภาพพาโนรามาเป็นมุมมองจากด้านหน้าผู้ป่วย ดังนั้น "ขวาของผู้ป่วย"
    อยู่ทาง "ซ้ายของภาพ". ค่าพวกนี้เป็นเพียงจุดเริ่มต้น โมเดลจะปรับเองผ่าน
    learnable offset
    """
    priors = torch.zeros(num_slots, 2)
    for i, fdi in enumerate(FDI_SLOTS):
        quad = quadrant_of(fdi)
        pos = fdi % 10  # 1..8 (กลาง -> ท้าย)
        upper = quad in (1, 2)
        # ทางซ้ายของภาพ (x เล็ก) สำหรับ quadrant 1,4 (ขวาผู้ป่วย)
        left_side = quad in (1, 4)
        # ระยะห่างจากกึ่งกลางตามลำดับซี่ฟัน
        spread = 0.06 + 0.40 * (pos - 1) / 7.0
        cx = 0.5 - spread if left_side else 0.5 + spread
        cy = 0.36 if upper else 0.64
        priors[i, 0] = cx
        priors[i, 1] = cy
    return priors.clamp(0.02, 0.98)


class FDIAnchoredSlots(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_slots: int = NUM_SLOTS, use_gate: bool = True):
        super().__init__()
        if num_slots != NUM_SLOTS:
            raise ValueError(f"num_slots ต้องเป็น {NUM_SLOTS} (32 ฟัน FDI)")
        self.num_slots = num_slots
        self.use_gate = use_gate

        # content embedding (query feature เริ่มต้น) ของแต่ละ slot
        self.content = nn.Embedding(num_slots, hidden_dim)
        nn.init.normal_(self.content.weight, std=0.02)

        # prior reference point (เก็บเป็น logit เพื่อให้บวก offset แล้ว sigmoid)
        prior = _anatomical_prior(num_slots)
        self.register_buffer("prior_logit", inverse_sigmoid(prior))

        # learnable offset ของ prior (ปรับ prior แบบทั้งชุด ไม่ขึ้นกับภาพ)
        self.offset = nn.Parameter(torch.zeros(num_slots, 2))
        # learnable gate 'alpha' ต่อ slot (เริ่มต้นเล็ก -> เชื่อ prior ก่อน)
        if use_gate:
            self.alpha = nn.Parameter(torch.full((num_slots, 1), -2.0))  # sigmoid(-2)~0.12

    def forward(self, batch_size: int) -> tuple[Tensor, Tensor]:
        """คืน (query_embed, reference_points).

        query_embed:      [B, num_slots, C]
        reference_points: [B, num_slots, 2] (normalized cxcy)
        """
        device = self.content.weight.device
        gate = torch.sigmoid(self.alpha) if self.use_gate else 1.0
        ref_logit = self.prior_logit + gate * self.offset
        ref = torch.sigmoid(ref_logit)  # [num_slots, 2]

        query = self.content.weight.unsqueeze(0).expand(batch_size, -1, -1)
        ref = ref.unsqueeze(0).expand(batch_size, -1, -1)
        return query.contiguous(), ref.contiguous()

    @torch.no_grad()
    def current_gate(self) -> Tensor:
        """คืนค่า alpha (หลัง sigmoid) ปัจจุบัน สำหรับ logging/วิเคราะห์."""
        if not self.use_gate:
            return torch.ones(self.num_slots, 1)
        return torch.sigmoid(self.alpha).detach().cpu()
