"""หัวทำนาย (prediction heads) ต่อ slot.

  * PresenceHead : 3 ทาง (present / absent / uncertain) -> Detect-or-Abstain
  * BoxHead      : MLP ทำนายกล่อง (cx, cy, w, h) normalized
  * MaskHead     : (ออปชัน) สำหรับ instance segmentation ภายหลัง
"""

from __future__ import annotations

from torch import Tensor, nn

from ..constants import NUM_PRESENCE_STATES


class MLP(nn.Module):
    """MLP หลายชั้นแบบ DETR (สำหรับ box head)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int):
        super().__init__()
        self.num_layers = num_layers
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = nn.functional.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class PresenceHead(nn.Module):
    """ทำนาย logits 3 ทางต่อ slot: present / absent / uncertain."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, NUM_PRESENCE_STATES)
        nn.init.constant_(self.fc.bias, 0.0)

    def forward(self, x: Tensor) -> Tensor:  # x: [..., C]
        return self.fc(x)


class BoxHead(MLP):
    def __init__(self, hidden_dim: int):
        super().__init__(hidden_dim, hidden_dim, 4, num_layers=3)


class MaskHead(nn.Module):
    """หัว mask แบบเบา (upsample จาก query embedding ไปเป็น mask หยาบ).

    เป็น placeholder ที่ทำงานได้จริงสำหรับ smoke test; งานจริงควรต่อกับ
    feature map ความละเอียดสูง (เช่น FPN) เพื่อคุณภาพ segmentation
    """

    def __init__(self, hidden_dim: int, mask_dim: int = 28):
        super().__init__()
        self.mask_dim = mask_dim
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, mask_dim * mask_dim),
        )

    def forward(self, x: Tensor) -> Tensor:  # x: [B, num_slots, C]
        b, n, _ = x.shape
        return self.proj(x).view(b, n, self.mask_dim, self.mask_dim)
