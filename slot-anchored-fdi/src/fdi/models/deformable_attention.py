"""Multi-Scale Deformable Attention — เวอร์ชัน pure PyTorch.

ใช้ ``F.grid_sample`` แทน custom CUDA kernel (MSDeformAttn) เพื่อให้
**คอมไพล์/รันได้ทันทีบน CUDA 12** โดยไม่ต้อง build ops เอง — เหมาะกับ
การตั้งค่าผ่าน PyCharm บน Ubuntu และผู้ใช้ในจีนที่ build toolchain ยุ่งยาก

ถ้าต้องการความเร็วสูงสุด สามารถสลับไปใช้ kernel ของ Deformable-DETR
ภายหลังได้ (ดู README) แต่เวอร์ชันนี้ให้ผลลัพธ์เชิงตัวเลขใกล้เคียงกัน
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def ms_deform_attn_core_pytorch(
    value: Tensor,
    value_spatial_shapes: Tensor,
    sampling_locations: Tensor,
    attention_weights: Tensor,
) -> Tensor:
    """แกนของ deformable attention ด้วย grid_sample.

    value:               [B, sum(HW), n_heads, head_dim]
    value_spatial_shapes:[n_levels, 2]  (H, W ของแต่ละระดับ)
    sampling_locations:  [B, Lq, n_heads, n_levels, n_points, 2] (normalized 0..1)
    attention_weights:   [B, Lq, n_heads, n_levels, n_points]
    คืน:                  [B, Lq, n_heads*head_dim]
    """
    B, _, n_heads, head_dim = value.shape
    _, Lq, _, n_levels, n_points, _ = sampling_locations.shape
    split_sizes = [int(H * W) for H, W in value_spatial_shapes]
    value_list = value.split(split_sizes, dim=1)
    # grid_sample ต้องการพิกัดในช่วง [-1, 1]
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for level, (H, W) in enumerate(value_spatial_shapes):
        H, W = int(H), int(W)
        # [B, HW, nh, hd] -> [B*nh, hd, H, W]
        val_l = (
            value_list[level]
            .flatten(2)
            .transpose(1, 2)
            .reshape(B * n_heads, head_dim, H, W)
        )
        # [B, Lq, nh, np, 2] -> [B*nh, Lq, np, 2]
        grid_l = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampled = F.grid_sample(
            val_l, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # [B*nh, hd, Lq, np]
        sampling_value_list.append(sampled)

    # [B*nh, 1, Lq, n_levels*np]
    attn = attention_weights.transpose(1, 2).reshape(B * n_heads, 1, Lq, n_levels * n_points)
    stacked = torch.stack(sampling_value_list, dim=-2).flatten(-2)  # [B*nh, hd, Lq, n_levels*np]
    out = (stacked * attn).sum(-1).view(B, n_heads * head_dim, Lq)
    return out.transpose(1, 2).contiguous()


class MSDeformAttn(nn.Module):
    def __init__(self, d_model: int = 256, n_levels: int = 4, n_heads: int = 8, n_points: int = 4):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model ต้องหารด้วย n_heads ลงตัว")
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(self.n_heads, 1, 1, 2)
        grid_init = grid_init.repeat(1, self.n_levels, self.n_points, 1)
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(
        self,
        query: Tensor,
        reference_points: Tensor,
        input_flatten: Tensor,
        input_spatial_shapes: Tensor,
        input_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """
        query:                [B, Lq, C]
        reference_points:     [B, Lq, n_levels, 2]  (normalized)
        input_flatten:        [B, sum(HW), C]
        input_spatial_shapes: [n_levels, 2]
        input_padding_mask:   [B, sum(HW)] (True = padding)
        """
        B, Lq, _ = query.shape
        _, Lin, _ = input_flatten.shape
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], 0.0)
        value = value.view(B, Lin, self.n_heads, self.d_model // self.n_heads)

        sampling_offsets = self.sampling_offsets(query).view(
            B, Lq, self.n_heads, self.n_levels, self.n_points, 2
        )
        attention_weights = self.attention_weights(query).view(
            B, Lq, self.n_heads, self.n_levels * self.n_points
        )
        attention_weights = F.softmax(attention_weights, -1).view(
            B, Lq, self.n_heads, self.n_levels, self.n_points
        )
        # reference_points: [B, Lq, n_levels, 2]
        offset_normalizer = torch.stack(
            [input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1
        )
        sampling_locations = (
            reference_points[:, :, None, :, None, :]
            + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
        )
        output = ms_deform_attn_core_pytorch(
            value, input_spatial_shapes, sampling_locations, attention_weights
        )
        return self.output_proj(output)
