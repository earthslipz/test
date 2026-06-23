"""Deformable Transformer decoder (encoder แบบเบา + decoder พร้อม box refine).

เพื่อความประหยัด VRAM บน 11 GB เราใช้ encoder แบบ deformable เพียงไม่กี่ชั้น
(ปรับได้) และ decoder ที่รองรับ iterative box refinement ตาม Deformable DETR
รองรับ gradient checkpointing
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from torch import Tensor, nn

from .deformable_attention import MSDeformAttn


def _clones(module: nn.Module, n: int) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


class DeformableEncoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024, dropout=0.1, n_levels=4, n_heads=8, n_points=4):
        super().__init__()
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src, pos, reference_points, spatial_shapes, padding_mask):
        src2 = self.self_attn(src + pos, reference_points, src, spatial_shapes, padding_mask)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(self.dropout2(F.relu(self.linear1(src))))
        src = self.norm2(src + self.dropout3(src2))
        return src


class DeformableDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024, dropout=0.1, n_levels=4, n_heads=8, n_points=4):
        super().__init__()
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, tgt, query_pos, reference_points, src, src_spatial_shapes, src_padding_mask):
        q = k = tgt + query_pos
        tgt2 = self.self_attn(q, k, tgt)[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))
        tgt2 = self.cross_attn(
            tgt + query_pos, reference_points, src, src_spatial_shapes, src_padding_mask
        )
        tgt = self.norm1(tgt + self.dropout1(tgt2))
        tgt2 = self.linear2(self.dropout3(F.relu(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout4(tgt2))
        return tgt


class DeformableTransformer(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_heads=8,
        num_encoder_layers=3,
        num_decoder_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        n_levels=4,
        n_points=4,
        grad_checkpointing=False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_levels = n_levels
        self.grad_checkpointing = grad_checkpointing

        enc_layer = DeformableEncoderLayer(d_model, dim_feedforward, dropout, n_levels, n_heads, n_points)
        self.encoder_layers = _clones(enc_layer, num_encoder_layers)
        dec_layer = DeformableDecoderLayer(d_model, dim_feedforward, dropout, n_levels, n_heads, n_points)
        self.decoder_layers = _clones(dec_layer, num_decoder_layers)
        self.num_decoder_layers = num_decoder_layers

        self.level_embed = nn.Parameter(torch.empty(n_levels, d_model))
        nn.init.normal_(self.level_embed)
        # query_pos จาก reference point (sine -> mlp) ทำใน model ชั้นบน เราใช้ MLP ที่นี่
        self.ref_point_head = nn.Sequential(
            nn.Linear(2 * (d_model // 2), d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )
        # box refine head ถูกตั้งจากภายนอก (per-layer) เพื่อแชร์กับ output head
        self.bbox_embed: nn.ModuleList | None = None

    @staticmethod
    def _get_reference_points(spatial_shapes, device):
        ref_list = []
        for H, W in spatial_shapes:
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H - 0.5, int(H), device=device),
                torch.linspace(0.5, W - 0.5, int(W), device=device),
                indexing="ij",
            )
            ref_y = ref_y.reshape(-1) / H
            ref_x = ref_x.reshape(-1) / W
            ref_list.append(torch.stack((ref_x, ref_y), -1))
        reference_points = torch.cat(ref_list, 0)
        return reference_points[None, :, None].repeat(1, 1, spatial_shapes.shape[0], 1)

    def _pos_to_query_pos(self, reference_points):
        """แปลง reference point [B,Lq,2] -> query positional embedding [B,Lq,C] (sine)."""
        half = self.d_model // 2
        dim_t = torch.arange(half, device=reference_points.device, dtype=torch.float32)
        dim_t = 10000 ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / half)
        x = reference_points[..., 0, None] * 2 * torch.pi
        y = reference_points[..., 1, None] * 2 * torch.pi
        pos_x = (x / dim_t)
        pos_y = (y / dim_t)
        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), -1).flatten(-2)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), -1).flatten(-2)
        pos = torch.cat((pos_y, pos_x), -1)
        return self.ref_point_head(pos)

    def forward(self, srcs, masks, pos_embeds, query_embed, reference_points):
        """
        srcs/masks/pos_embeds: list ความยาว n_levels
        query_embed:       [B, num_slots, C]
        reference_points:  [B, num_slots, 2]  (จาก FDIAnchoredSlots)
        คืน (hs, inter_references) — hs: [num_layers, B, num_slots, C]
        """
        src_flatten, mask_flatten, lvl_pos_flatten, spatial_shapes = [], [], [], []
        for lvl, (src, mask, pos) in enumerate(zip(srcs, masks, pos_embeds)):
            b, c, h, w = src.shape
            spatial_shapes.append((h, w))
            src = src.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos = pos.flatten(2).transpose(1, 2) + self.level_embed[lvl].view(1, 1, -1)
            src_flatten.append(src)
            mask_flatten.append(mask)
            lvl_pos_flatten.append(pos)
        src_flatten = torch.cat(src_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_flatten = torch.cat(lvl_pos_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)

        # ---------- encoder ----------
        enc_ref = self._get_reference_points(spatial_shapes, src_flatten.device)
        memory = src_flatten
        for layer in self.encoder_layers:
            if self.grad_checkpointing and self.training:
                memory = cp.checkpoint(
                    layer, memory, lvl_pos_flatten, enc_ref, spatial_shapes, mask_flatten,
                    use_reentrant=False,
                )
            else:
                memory = layer(memory, lvl_pos_flatten, enc_ref, spatial_shapes, mask_flatten)

        # ---------- decoder (พร้อม iterative box refine) ----------
        output = query_embed
        ref = reference_points  # [B, num_slots, 2]
        intermediate, intermediate_ref = [], []
        for lid, layer in enumerate(self.decoder_layers):
            # reference point ขยายเป็นต่อ level: [B, Lq, n_levels, 2]
            ref_input = ref[:, :, None].expand(-1, -1, self.n_levels, -1)
            query_pos = self._pos_to_query_pos(ref)
            if self.grad_checkpointing and self.training:
                output = cp.checkpoint(
                    layer, output, query_pos, ref_input, memory, spatial_shapes, mask_flatten,
                    use_reentrant=False,
                )
            else:
                output = layer(output, query_pos, ref_input, memory, spatial_shapes, mask_flatten)

            # box refine: ปรับ reference point ด้วย bbox_embed ของชั้นนี้
            if self.bbox_embed is not None:
                tmp = self.bbox_embed[lid](output)  # ทำนาย (dx,dy,dw,dh) แต่ใช้ xy ปรับ ref
                new_ref = tmp[..., :2] + torch.logit(ref.clamp(1e-4, 1 - 1e-4))
                ref = new_ref.sigmoid().detach()
            intermediate.append(output)
            intermediate_ref.append(ref)

        return torch.stack(intermediate), torch.stack(intermediate_ref)
