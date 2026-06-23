"""โมเดลรวม: Anatomically Slot-Anchored FDI Transformer."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import ModelConfig
from ..constants import NUM_SLOTS
from ..utils import NestedTensor, nested_tensor_from_tensor_list
from .backbone import Backbone
from .heads import BoxHead, MaskHead, PresenceHead
from .slots import FDIAnchoredSlots
from .transformer import DeformableTransformer


class SlotAnchoredFDITransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.num_slots = cfg.num_slots
        assert cfg.num_slots == NUM_SLOTS

        self.backbone = Backbone(
            cfg.backbone, cfg.pretrained_backbone, cfg.num_feature_levels, cfg.hidden_dim
        )
        self.slots = FDIAnchoredSlots(cfg.hidden_dim, cfg.num_slots, cfg.use_slot_gate)
        self.transformer = DeformableTransformer(
            d_model=cfg.hidden_dim,
            n_heads=cfg.nheads,
            num_decoder_layers=cfg.dec_layers,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            n_levels=cfg.num_feature_levels,
            n_points=cfg.dec_n_points,
            grad_checkpointing=False,  # ตั้งภายหลังผ่าน enable_grad_checkpointing()
        )

        self.presence_head = PresenceHead(cfg.hidden_dim)
        self.box_head = BoxHead(cfg.hidden_dim)
        self.mask_head = MaskHead(cfg.hidden_dim) if cfg.masks else None

        # box refine: แชร์ box head เดียวกันให้ทุกชั้น decoder (iterative refine)
        if cfg.with_box_refine:
            self.transformer.bbox_embed = nn.ModuleList(
                [self.box_head for _ in range(cfg.dec_layers)]
            )

    def enable_grad_checkpointing(self, flag: bool = True) -> None:
        self.transformer.grad_checkpointing = flag

    def forward(self, samples: NestedTensor | list[Tensor]):
        if isinstance(samples, (list, tuple)):
            samples = nested_tensor_from_tensor_list(samples)
        srcs, masks, poss = self.backbone(samples)

        b = srcs[0].shape[0]
        query_embed, reference_points = self.slots(b)
        hs, inter_refs = self.transformer(srcs, masks, poss, query_embed, reference_points)

        # ใช้ผลของชั้นสุดท้ายเป็น output หลัก, ชั้นกลางใช้ทำ aux loss
        outputs = []
        for lid in range(hs.shape[0]):
            feat = hs[lid]  # [B, num_slots, C]
            presence_logits = self.presence_head(feat)  # [B, S, 3]
            # box: ถ้า refine แล้ว ref คือ center ที่ปรับ; ทำนาย wh เพิ่ม
            box_raw = self.box_head(feat)
            ref = inter_refs[lid]  # [B, S, 2]  center ที่ refine แล้ว
            cxcy = ref
            wh = box_raw[..., 2:].sigmoid()
            boxes = torch.cat([cxcy, wh], dim=-1)  # [B, S, 4] cxcywh normalized
            out = {"presence_logits": presence_logits, "boxes": boxes}
            if self.mask_head is not None:
                out["masks"] = self.mask_head(feat)
            outputs.append(out)

        result = outputs[-1]
        result["aux_outputs"] = outputs[:-1]
        result["slot_gate"] = self.slots.current_gate()
        return result


def build_model(cfg: ModelConfig) -> SlotAnchoredFDITransformer:
    return SlotAnchoredFDITransformer(cfg)
