"""ฟังก์ชันช่วยทั่วไป: การแปลงกล่อง, GIoU, การตั้ง seed, การนับพารามิเตอร์."""

from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch
from torch import Tensor


def set_seed(seed: int) -> None:
    """ตั้ง seed ให้ reproducible (random / numpy / torch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# ---------- box ops (รูปแบบ cxcywh ปกติเป็น normalized [0,1]) ----------
def box_cxcywh_to_xyxy(x: Tensor) -> Tensor:
    cx, cy, w, h = x.unbind(-1)
    b = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x: Tensor) -> Tensor:
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


def box_area(boxes: Tensor) -> Tensor:
    return (boxes[..., 2] - boxes[..., 0]).clamp(min=0) * (boxes[..., 3] - boxes[..., 1]).clamp(min=0)


def box_iou(boxes1: Tensor, boxes2: Tensor) -> tuple[Tensor, Tensor]:
    """IoU แบบจับคู่ตามดัชนี (element-wise) สำหรับ fixed assignment.

    boxes1, boxes2: [..., 4] ในรูปแบบ xyxy คืน (iou, union) ที่มี shape [...]
    """
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    lt = torch.max(boxes1[..., :2], boxes2[..., :2])
    rb = torch.min(boxes1[..., 2:], boxes2[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1 + area2 - inter
    iou = inter / union.clamp(min=1e-7)
    return iou, union


def generalized_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """GIoU แบบจับคู่ตามดัชนี (element-wise). คาดหวัง xyxy ที่ x1>=x0, y1>=y0."""
    iou, union = box_iou(boxes1, boxes2)
    lt = torch.min(boxes1[..., :2], boxes2[..., :2])
    rb = torch.max(boxes1[..., 2:], boxes2[..., 2:])
    wh = (rb - lt).clamp(min=0)
    area = wh[..., 0] * wh[..., 1]
    return iou - (area - union) / area.clamp(min=1e-7)


def inverse_sigmoid(x: Tensor, eps: float = 1e-5) -> Tensor:
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


class NestedTensor:
    """ห่อ tensor + mask สำหรับ batch ของภาพที่ขนาดต่างกัน (padding mask)."""

    def __init__(self, tensors: Tensor, mask: Tensor | None):
        self.tensors = tensors
        self.mask = mask

    def to(self, device) -> "NestedTensor":
        mask = self.mask.to(device) if self.mask is not None else None
        return NestedTensor(self.tensors.to(device), mask)

    def decompose(self) -> tuple[Tensor, Tensor | None]:
        return self.tensors, self.mask


def nested_tensor_from_tensor_list(tensor_list: Iterable[Tensor]) -> NestedTensor:
    """รวม list ของภาพ [C,H,W] ที่ขนาดต่างกันเป็น batch เดียวพร้อม padding mask."""
    tensor_list = list(tensor_list)
    max_h = max(t.shape[1] for t in tensor_list)
    max_w = max(t.shape[2] for t in tensor_list)
    b = len(tensor_list)
    c = tensor_list[0].shape[0]
    dtype = tensor_list[0].dtype
    device = tensor_list[0].device
    batched = torch.zeros((b, c, max_h, max_w), dtype=dtype, device=device)
    mask = torch.ones((b, max_h, max_w), dtype=torch.bool, device=device)
    for img, pad_img, m in zip(tensor_list, batched, mask):
        pad_img[:, : img.shape[1], : img.shape[2]].copy_(img)
        m[: img.shape[1], : img.shape[2]] = False  # False = พิกเซลจริง
    return NestedTensor(batched, mask)
