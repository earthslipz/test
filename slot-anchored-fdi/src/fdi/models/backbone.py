"""Backbone ResNet-50 + multi-scale feature projection.

ดึง feature 3 ระดับ (C3,C4,C5) จาก ResNet แล้วเพิ่มอีก 1 ระดับด้วย conv
stride 2 รวมเป็น 4 ระดับสำหรับ multi-scale deformable attention

หมายเหตุสำหรับการรันในจีน: ถ้าโหลด pretrained weights ของ torchvision
ไม่ได้ (download.pytorch.org อาจช้า/บล็อก) ให้ตั้ง pretrained_backbone=false
หรือชี้ TORCH_HOME ไปยัง weight ที่ดาวน์โหลดมาแล้ว ดูใน README หัวข้อ
"การตั้งค่าเครือข่ายสำหรับผู้ใช้ในจีน"
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter

from ..utils import NestedTensor
from .position_encoding import PositionEmbeddingSine


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm ที่ freeze สถิติ — สำคัญตอน batch=1 (สถิติ batch ไม่เสถียร)."""

    def __init__(self, n: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        scale = w * (rv + self.eps).rsqrt()
        return x * scale + (b - rm * scale)


class Backbone(nn.Module):
    """ResNet-50 ที่คืน feature หลายระดับพร้อม mask และ position embedding."""

    def __init__(self, name: str = "resnet50", pretrained: bool = True, num_feature_levels: int = 4,
                 hidden_dim: int = 256):
        super().__init__()
        if name != "resnet50":
            raise ValueError("รองรับเฉพาะ resnet50 ใน reference implementation นี้")
        weights = "DEFAULT" if pretrained else None
        try:
            backbone = resnet50(weights=weights, norm_layer=FrozenBatchNorm2d)
        except Exception:  # โหลด pretrained ไม่ได้ (เช่น เน็ตในจีนบล็อก) -> ใช้ random init
            backbone = resnet50(weights=None, norm_layer=FrozenBatchNorm2d)
        # freeze stem + layer1 (ปกติช่วยให้เสถียรและประหยัด memory)
        for name_, param in backbone.named_parameters():
            if "layer2" not in name_ and "layer3" not in name_ and "layer4" not in name_:
                param.requires_grad_(False)

        return_layers = {"layer2": "0", "layer3": "1", "layer4": "2"}
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.strides = [8, 16, 32]
        self.in_channels = [512, 1024, 2048]
        self.num_feature_levels = num_feature_levels
        self.position_embedding = PositionEmbeddingSine(hidden_dim // 2)

        # input projection ของแต่ละระดับให้เป็น hidden_dim
        input_proj = []
        for c in self.in_channels:
            input_proj.append(nn.Sequential(nn.Conv2d(c, hidden_dim, 1), nn.GroupNorm(32, hidden_dim)))
        # ระดับเพิ่มเติม (level ที่ 4) จาก C5 ด้วย conv stride 2
        for _ in range(num_feature_levels - len(self.in_channels)):
            input_proj.append(
                nn.Sequential(
                    nn.Conv2d(self.in_channels[-1], hidden_dim, 3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                )
            )
            self.in_channels.append(hidden_dim)
            self.strides.append(self.strides[-1] * 2)
        self.input_proj = nn.ModuleList(input_proj)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

    def forward(self, samples: NestedTensor):
        """คืน (srcs, masks, pos) เป็น list ความยาว num_feature_levels."""
        x, mask = samples.decompose()
        assert mask is not None
        feats = self.body(x)

        srcs, masks, poss = [], [], []
        raw_levels = list(feats.values())
        for level, feat in enumerate(raw_levels):
            m = torch.nn.functional.interpolate(mask[None].float(), size=feat.shape[-2:]).to(torch.bool)[0]
            srcs.append(self.input_proj[level](feat))
            masks.append(m)

        # ระดับเพิ่มเติม
        for level in range(len(raw_levels), self.num_feature_levels):
            src = self.input_proj[level](raw_levels[-1])
            m = torch.nn.functional.interpolate(mask[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
            srcs.append(src)
            masks.append(m)

        for src, m in zip(srcs, masks):
            poss.append(self.position_embedding(m).to(src.dtype))
        return srcs, masks, poss
