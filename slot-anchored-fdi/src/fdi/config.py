"""Config แบบ dataclass + โหลดจากไฟล์ YAML.

ออกแบบให้รันได้บน RTX 2080 Ti (11 GB): batch 1 + gradient accumulation +
AMP + gradient checkpointing
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - yaml เป็น optional
    yaml = None


@dataclass
class ModelConfig:
    backbone: str = "resnet50"  # ResNet-50 backbone ตาม proposal
    pretrained_backbone: bool = True
    hidden_dim: int = 256
    num_feature_levels: int = 4  # multi-scale สำหรับ deformable attention
    nheads: int = 8
    dec_layers: int = 6
    dim_feedforward: int = 1024
    dropout: float = 0.1
    dec_n_points: int = 4  # จุด sampling ต่อ head ของ deformable attention
    num_slots: int = 32  # 32 FDI-anchored slots (อย่าเปลี่ยน)
    with_box_refine: bool = True
    masks: bool = False  # เปิดเมื่อทำ instance segmentation
    # learnable gate 'alpha' ควบคุมการผสม prior reference point กับ offset ที่เรียนรู้
    use_slot_gate: bool = True


@dataclass
class LossConfig:
    # น้ำหนัก loss แต่ละก้อน
    presence_weight: float = 1.0
    bbox_weight: float = 5.0
    giou_weight: float = 2.0
    mask_weight: float = 1.0
    dice_weight: float = 1.0
    calibration_weight: float = 0.5  # calibration-aware term สำหรับ uncertain
    # น้ำหนัก class ใน 3-way presence (absent มักเยอะกว่า present ในบางฟัน)
    presence_class_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # ขอบเขตความเชื่อมั่นที่ถือว่า "uncertain" สำหรับสร้าง soft target ของ calibration
    uncertain_band: float = 0.15


@dataclass
class DataConfig:
    root: str = "data/dentex"
    train_ann: str = "annotations/train.json"  # COCO-style
    val_ann: str = "annotations/val.json"
    image_dir: str = "images"
    image_size: int = 1024  # ภาพพาโนรามามักเป็นแนวนอนความละเอียดสูง
    num_workers: int = 4
    # ฟิลด์ใน annotation ที่บอกเลข FDI (รองรับทั้ง quad+enum และเลขตรง)
    fdi_field: str = "fdi"
    quadrant_field: str = "quadrant"
    enumeration_field: str = "enumeration"


@dataclass
class TrainConfig:
    output_dir: str = "outputs"
    epochs: int = 50
    batch_size: int = 1  # 11 GB -> batch 1
    grad_accum_steps: int = 8  # ชดเชย batch เล็กด้วย gradient accumulation
    lr: float = 2e-4
    lr_backbone: float = 2e-5
    weight_decay: float = 1e-4
    clip_max_norm: float = 0.1
    amp: bool = True  # mixed precision
    grad_checkpointing: bool = True  # gradient checkpointing ประหยัด VRAM
    lr_drop: int = 40
    seed: int = 42
    log_every: int = 20
    eval_every: int = 1  # epoch
    save_every: int = 5
    resume: str = ""
    device: str = "cuda"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # ---------- IO ----------
    @staticmethod
    def _merge(dc: Any, overrides: dict[str, Any]) -> Any:
        """อัปเดต dataclass แบบ in-place จาก dict (ตื้นต่อ field)."""
        for k, v in overrides.items():
            if not hasattr(dc, k):
                raise KeyError(f"ไม่รู้จัก config key: {k} ใน {type(dc).__name__}")
            cur = getattr(dc, k)
            if dataclasses.is_dataclass(cur) and isinstance(v, dict):
                Config._merge(cur, v)
            else:
                setattr(dc, k, v)
        return dc

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> "Config":
        cfg = cls()
        if path is not None:
            if yaml is None:
                raise RuntimeError("ต้องติดตั้ง pyyaml เพื่ออ่านไฟล์ config: pip install pyyaml")
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            for section, vals in data.items():
                if not hasattr(cfg, section):
                    raise KeyError(f"ไม่รู้จัก config section: {section}")
                cls._merge(getattr(cfg, section), vals)
        if overrides:
            cls._merge(cfg, overrides)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if yaml is not None:
            path.write_text(yaml.safe_dump(self.to_dict(), allow_unicode=True), encoding="utf-8")
        else:  # fallback เป็น json
            import json

            path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
