# Anatomically Slot-Anchored FDI Transformer

> **Tooth Numbering ที่ทนทานต่อฟันที่หายไป บนภาพรังสีพาโนรามา**
> โค้ดอ้างอิง (reference implementation) ของ research proposal เรื่อง
> *"Anatomically Slot-Anchored FDI Transformer"* — เปลี่ยนกระบวนทัศน์จาก
> "ตรวจจับแล้วค่อยใส่เลข" เป็น **"32 ช่องกายวิภาคที่รู้เลข FDI ของตัวเองอยู่แล้ว"**

โปรเจกต์นี้พัฒนาและทดสอบบน **PyCharm + Ubuntu + CUDA 12** (เช่น RTX 2080 Ti 11 GB)
และมีคำแนะนำการตั้งค่าเครือข่ายสำหรับ **ผู้ใช้ในจีน** (pip / PyTorch / dataset mirror)

---

## สารบัญ
1. [แนวคิดหลัก](#1-แนวคิดหลัก-core-idea)
2. [ผลงานที่นำเสนอ (Contributions)](#2-ผลงานที่นำเสนอ-contributions)
3. [สถาปัตยกรรม](#3-สถาปัตยกรรม-architecture)
4. [โครงสร้างโปรเจกต์](#4-โครงสร้างโปรเจกต์)
5. [การติดตั้ง (Ubuntu + CUDA 12 + PyCharm)](#5-การติดตั้ง-ubuntu--cuda-12--pycharm)
6. [การตั้งค่าเครือข่ายสำหรับผู้ใช้ในจีน](#6-การตั้งค่าเครือข่ายสำหรับผู้ใช้ในจีน)
7. [เริ่มต้นอย่างรวดเร็ว (ไม่ต้องมี dataset)](#7-เริ่มต้นอย่างรวดเร็ว-quickstart)
8. [การเตรียมข้อมูล (DENTEX / InReDD / Dual-Labeled)](#8-การเตรียมข้อมูล)
9. [การเทรน](#9-การเทรน-training)
10. [การประเมินด้วย FDI-Correspondence Metrics](#10-การประเมิน-evaluation)
11. [Controlled Missing-Teeth Benchmark](#11-controlled-missing-teeth-benchmark)
12. [การปรับให้พอดี VRAM 11 GB](#12-การปรับให้พอดี-vram-11-gb)
13. [การตั้งค่าใน PyCharm](#13-การตั้งค่าใน-pycharm)
14. [แก้ปัญหาที่พบบ่อย (Troubleshooting)](#14-แก้ปัญหาที่พบบ่อย)
15. [แผนที่ระหว่าง proposal กับโค้ด](#15-แผนที่ระหว่าง-proposal-กับโค้ด)
16. [อ้างอิง](#16-อ้างอิง-references)

---

## 1. แนวคิดหลัก (Core Idea)

วิธี tooth numbering ส่วนใหญ่ในปัจจุบัน **ตรวจจับฟันก่อน แล้วค่อยใส่เลข FDI ภายหลัง**
(post-hoc) ด้วย heuristic การเรียงตำแหน่ง เมื่อมี **ฟันหาย / ถอน / รากเทียม** การเรียง
จะเลื่อน ทำให้นับเลขผิดทั้งแถว

โปรเจกต์นี้แก้ปัญหา **ตั้งแต่ระดับสถาปัตยกรรม**:

> แต่ละ query ของ Detection Transformer ถูก **ผูกถาวรกับฟัน FDI หนึ่งซี่**
> (query 0 = FDI 11, query 1 = FDI 12, …, query 31 = FDI 48 รวมฟันคุด)
> และตัดสินใจได้ว่าฟันซี่นั้น **มี (present) / ไม่มี (absent) / ไม่มั่นใจ (uncertain)**

เพราะ slot รู้ "ตัวตน" (FDI identity) ของตัวเองอยู่แล้ว การหายของฟันซี่หนึ่งจึง
**ไม่ทำให้ทั้งแถวเลื่อน** — นี่คือหัวใจของคำว่า *slot-anchored*

---

## 2. ผลงานที่นำเสนอ (Contributions)

| # | Contribution | อยู่ในโค้ดที่ |
|---|--------------|----------------|
| 3.1 | **Fixed Anatomical Query Slots** — query 32 ตัวผูก FDI ถาวร + prior + learnable offset + learnable gate `alpha` | `src/fdi/models/slots.py` |
| 3.2 | **Detect-or-Abstain Decoder** — presence head 3 ทาง (present/absent/uncertain) + calibration-aware loss | `src/fdi/models/heads.py`, `src/fdi/losses.py` |
| 3.3 | **FDI-Correspondence Metric** — Identity Accuracy, Loc-given-ID, Absence Accuracy, Mis-numbering Rate, ECE | `src/fdi/metrics.py` |
| 3.4 | **Controlled Missing-Teeth Benchmark** — จงใจลบฟันแบบควบคุม วัด degradation | `src/fdi/data/missing_teeth.py`, `benchmark_missing_teeth.py` |
| 3.5 | **Cross-Dataset FDI-Correspondence** — ประเมินข้ามชุดข้อมูลผ่านเลข FDI มาตรฐาน | ใช้ `evaluate.py` กับ config คนละชุด |
| 4 | **Fixed FDI assignment** แทน Hungarian matching | `src/fdi/losses.py` (`FixedAssignmentCriterion`) |

---

## 3. สถาปัตยกรรม (Architecture)

```
ภาพพาโนรามา (RGB)
      │
      ▼
┌──────────────────────────────┐
│ Backbone: ResNet-50          │  → multi-scale features 4 ระดับ (C3,C4,C5,+1)
│ (FrozenBN, freeze stem)      │
└──────────────────────────────┘
      │ srcs / masks / pos
      ▼
┌──────────────────────────────┐
│ Deformable Transformer       │  ← MS-Deformable Attention (pure-PyTorch, grid_sample)
│  • encoder (เบา)             │
│  • decoder + box refine      │
└──────────────────────────────┘
      ▲ query 32 ตัว + reference points
      │
┌──────────────────────────────┐
│ FDI-Anchored Slots (32)      │  ref = sigmoid( prior_logit + alpha · offset )
│  prior กายวิภาค + gate alpha │
└──────────────────────────────┘
      │ hs [layers, B, 32, C]
      ▼
┌───────────────┬──────────────┬─────────────┐
│ PresenceHead  │  BoxHead     │ MaskHead    │
│ 3-way         │  cxcywh      │ (ออปชัน)    │
│ present/absent│              │             │
│ /uncertain    │              │             │
└───────────────┴──────────────┴─────────────┘
```

**จุดเด่นเชิงวิศวกรรม**
- **MS-Deformable Attention เวอร์ชัน pure-PyTorch** (ใช้ `F.grid_sample`) — รัน
  ได้ทันทีบน CUDA 12 โดย **ไม่ต้อง build custom CUDA kernel** (เลี่ยงความยุ่งยาก
  ของ toolchain โดยเฉพาะผู้ใช้ในจีน) ดู `src/fdi/models/deformable_attention.py`
- รองรับ **AMP + gradient accumulation + gradient checkpointing** เพื่อเทรนบน 11 GB
- **box refinement** ต่อชั้น decoder ตามแนวทาง Deformable DETR

---

## 4. โครงสร้างโปรเจกต์

```
slot-anchored-fdi/
├── README.md                      ← ไฟล์นี้
├── pyproject.toml                 ← ติดตั้งแบบ pip install -e .
├── requirements.txt
├── configs/
│   ├── default.yaml               ← ค่าเริ่มต้น (11 GB friendly)
│   └── dentex.yaml                ← ตัวอย่างสำหรับ DENTEX
├── scripts/
│   └── setup_china.sh             ← ติดตั้งผ่าน mirror ในจีน
├── src/fdi/
│   ├── config.py                  ← dataclass config + โหลด YAML
│   ├── constants.py               ← นิยาม 32 FDI slots
│   ├── utils.py                   ← box ops, GIoU, NestedTensor, seed
│   ├── losses.py                  ← fixed-assignment + detect-or-abstain loss
│   ├── metrics.py                 ← FDI-correspondence metrics + ECE
│   ├── engine.py                  ← train/eval loop (AMP, grad accum, ckpt)
│   ├── data/
│   │   ├── dataset.py             ← DENTEX (COCO) + Synthetic dataset
│   │   ├── transforms.py          ← resize / flip (สลับ quadrant) / normalize
│   │   └── missing_teeth.py       ← จงใจลบฟัน (controlled benchmark)
│   └── models/
│       ├── backbone.py            ← ResNet-50 + multi-scale projection
│       ├── position_encoding.py
│       ├── deformable_attention.py← MS-Deformable Attention (pure PyTorch)
│       ├── transformer.py         ← encoder/decoder + box refine
│       ├── slots.py               ← ★ FDI-anchored query slots
│       ├── heads.py               ← presence / box / mask heads
│       └── fdi_transformer.py     ← โมเดลรวม
├── train.py                       ← สคริปต์เทรน
├── evaluate.py                    ← สคริปต์ประเมิน
├── benchmark_missing_teeth.py     ← สคริปต์ benchmark ฟันหาย
└── tests/
    └── test_smoke.py              ← ทดสอบ pipeline ครบวงจรบน CPU
```

---

## 5. การติดตั้ง (Ubuntu + CUDA 12 + PyCharm)

ต้องมี: Ubuntu 20.04/22.04, NVIDIA driver ที่รองรับ **CUDA 12**, Python 3.9–3.11

```bash
# 1) clone และเข้าโฟลเดอร์
cd slot-anchored-fdi

# 2) สร้าง virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3) ติดตั้ง PyTorch สำหรับ CUDA 12.1
pip install torch==2.3.1 torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cu121

# 4) ติดตั้ง dependencies + แพ็กเกจ
pip install -r requirements.txt
pip install -e .

# 5) ตรวจสอบ GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> ผู้ใช้ในจีนข้ามไปอ่าน **ข้อ 6** เพื่อใช้ mirror ที่เร็วกว่า

---

## 6. การตั้งค่าเครือข่ายสำหรับผู้ใช้ในจีน

การรันในจีนมักติดปัญหา 3 จุด: **pip ช้า**, **โหลด PyTorch wheel ไม่ได้**,
และ **โหลด pretrained ResNet-50 จาก `download.pytorch.org` ไม่ได้**

### 6.1 สคริปต์อัตโนมัติ
```bash
bash scripts/setup_china.sh
```
สคริปต์นี้จะ: สร้าง venv → ตั้ง pip mirror (Tsinghua TUNA) → ติดตั้ง torch cu121
จาก mirror SJTU → ติดตั้ง dependencies → ตรวจ CUDA

### 6.2 ตั้งเอง (manual)
```bash
# pip mirror ของชิงหวา
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# torch CUDA 12.1 (เลือก mirror ที่เข้าถึงได้)
pip install torch==2.3.1 torchvision==0.18.1 \
    -f https://mirror.sjtu.edu.cn/pytorch-wheels/cu121/torch_stable.html
```

### 6.3 pretrained ResNet-50 โหลดไม่ได้
มี 2 ทางเลือก:
- **ปิด pretrained:** ตั้งใน config `model.pretrained_backbone: false`
  (โมเดลจะ random init — ใช้ได้แต่ต้องเทรนนานขึ้น)
- **โหลดเองแล้ววางไว้ใน cache:** ดาวน์โหลด `resnet50-...pth` จาก mirror
  (เช่น modelscope / hf-mirror.com) แล้ววางที่
  `~/.cache/torch/hub/checkpoints/` หรือกำหนด `export TORCH_HOME=/path/to/torch`

> โค้ด backbone มี try/except — ถ้าโหลด pretrained ไม่สำเร็จจะ fallback เป็น
> random init โดยอัตโนมัติ ไม่ทำให้โปรแกรมล้ม

### 6.4 dataset เข้าถึงไม่ได้
DENTEX/InReDD บางทีโฮสต์บน Zenodo/HF ที่ช้าในจีน — ใช้ **ข้อมูลสังเคราะห์**
(`--synthetic`) เพื่อพัฒนา/ดีบัก pipeline ก่อนได้ทั้งหมดโดยไม่ต้องต่อเน็ต

---

## 7. เริ่มต้นอย่างรวดเร็ว (Quickstart)

รันได้ทันที **โดยไม่ต้องมี dataset และไม่ต้องใช้ GPU** (ใช้ข้อมูลสังเคราะห์):

```bash
# ทดสอบ pipeline ครบวงจร
python tests/test_smoke.py

# เทรน 2 epoch บน CPU ด้วยข้อมูลสังเคราะห์
python train.py --synthetic --epochs 2 --device cpu

# ประเมิน
python evaluate.py --synthetic --device cpu

# benchmark ฟันหาย
python benchmark_missing_teeth.py --synthetic --max-drop 8 --device cpu
```

---

## 8. การเตรียมข้อมูล

โค้ดอ่าน annotation **รูปแบบ COCO** และ map เป็น per-slot target (32 ช่อง)
โดยหาเลข FDI ได้ 3 วิธี (ลองตามลำดับ):

1. ฟิลด์ตรง: `annotation["fdi"] = 36`
2. `quadrant` + `enumeration`: `quadrant=3, enumeration=6` → `36`
3. ชื่อ category เป็นเลข FDI สองหลัก เช่น `"36"`

### โครงสร้างโฟลเดอร์ที่คาดหวัง
```
data/dentex/
├── annotations/
│   ├── train.json        # COCO format
│   └── val.json
└── images/               # หรือ xrays/ (ตั้งใน config: data.image_dir)
    ├── img_0001.png
    └── ...
```

ตัวอย่าง annotation หนึ่งชิ้น (COCO):
```json
{
  "id": 101, "image_id": 5, "category_id": 12,
  "bbox": [320.0, 180.0, 45.0, 90.0],
  "quadrant": 3, "enumeration": 6
}
```
> `bbox` เป็น `[x, y, w, h]` หน่วยพิกเซล (top-left) ตามมาตรฐาน COCO
> โค้ดจะแปลงเป็น `cxcywh` normalized ให้เอง

แก้ path ใน `configs/dentex.yaml` ให้ตรงกับเครื่องคุณ

### Datasets ที่ proposal ใช้
| Dataset | จำนวน | ใช้ทำ |
|---------|------:|-------|
| DENTEX | ~1,005 | train + test หลัก |
| InReDD-PAN924 | 924 | external / cross-dataset |
| A Dual-Labeled | 2,066 | external / cross-dataset |

ใช้ **32-slot เต็มระบบ FDI (รวมฟันคุด 18/28/38/48)** — ฟันคุดที่มักหายกลายเป็น
เคสทดสอบ detect-or-abstain ที่ดีโดยธรรมชาติ

---

## 9. การเทรน (Training)

```bash
# เทรนจริงด้วย DENTEX บน GPU (CUDA 12)
python train.py --config configs/dentex.yaml

# ปรับ epoch / output dir
python train.py --config configs/dentex.yaml --epochs 60 --output-dir outputs/run1

# resume จาก checkpoint
python train.py --config configs/dentex.yaml --resume outputs/dentex/last.pth
```

ระหว่างเทรนจะพิมพ์ค่า loss แต่ละก้อน (presence / bbox / giou / calibration)
และทุก epoch จะประเมินด้วย FDI-correspondence metrics พร้อมบันทึก `best.pth`
(เลือกจาก Identity Accuracy)

**Loss ที่ใช้** (`FixedAssignmentCriterion`):
- `presence` — *Detect-or-Abstain* แบบ learning-with-abstention
  (`loss = -log(p_target + p_abstain / o)`) → abstain เมื่อไม่มั่นใจ
- `bbox` (L1) + `giou` — เฉพาะ slot ที่ ground truth = present
- `calibration` — บีบให้ความเชื่อมั่นสอดคล้องความถูกต้อง (เชื่อมโยง ECE)
- รวม **aux loss** จากทุกชั้น decoder

---

## 10. การประเมิน (Evaluation)

```bash
python evaluate.py --config configs/dentex.yaml --checkpoint outputs/dentex/best.pth
```

ได้ผลเป็น JSON ของ **FDI-Correspondence Metrics**:

| Metric | ความหมาย |
|--------|----------|
| `identity_accuracy` | สัดส่วนฟันที่ detect ถูก **และ** เลข FDI ถูก (IoU ≥ 0.5) |
| `loc_given_id_iou` | IoU เฉลี่ย เฉพาะฟันที่ระบุ FDI ถูก |
| `absence_accuracy` | สัดส่วนการทาย "ว่าง/ฟันหาย" ถูกต้อง |
| `misnumbering_rate` | สัดส่วนที่ทายว่ามีฟันแต่จริง ๆ ไม่มี (ใส่เลขผิด) |
| `abstain_rate` | สัดส่วนที่โมเดลเลือก uncertain (ส่งต่อแพทย์) |
| `ece` | Expected Calibration Error ของความเชื่อมั่น presence |

### Cross-Dataset (3.5)
ประเมินข้ามชุดข้อมูลโดยชี้ config ไปยัง val ของอีกชุด — เพราะเลข FDI เป็น
มาตรฐานร่วม slot-anchored จึงควร transfer ได้ดีกว่า:
```bash
python evaluate.py --config configs/inredd.yaml --checkpoint outputs/dentex/best.pth
```

---

## 11. Controlled Missing-Teeth Benchmark

หลักฐานหลักของงาน — กราฟ **"Identity Accuracy vs จำนวนฟันหาย"**

```bash
python benchmark_missing_teeth.py \
    --config configs/dentex.yaml \
    --checkpoint outputs/dentex/best.pth \
    --max-drop 10 \
    --out outputs/missing_curve.json
```

สคริปต์จะ **จงใจลบฟันแบบสะสม** (0, 1, 2, … ซี่) จากภาพที่ฟันครบ แล้ววัด metric
ที่แต่ละระดับ ผลเก็บเป็น JSON เพื่อนำไป plot ต่อ

**สมมติฐาน:** baseline (post-hoc numbering) จะนับเลขเพี้ยนมากขึ้นเมื่อฟันหายเพิ่ม
ขณะที่ slot-anchored ควร **นิ่งกว่าอย่างเห็นได้ชัด**

ตัวอย่าง plot ง่าย ๆ:
```python
import json, matplotlib.pyplot as plt
c = json.load(open("outputs/missing_curve.json"))
ks = sorted(int(k) for k in c)
plt.plot(ks, [c[str(k)]["identity_accuracy"] for k in ks], marker="o")
plt.xlabel("จำนวนฟันที่หาย"); plt.ylabel("Identity Accuracy")
plt.title("ความทนทานต่อฟันหาย"); plt.grid(True); plt.savefig("curve.png")
```

---

## 12. การปรับให้พอดี VRAM 11 GB

ค่าเริ่มต้นใน `configs/default.yaml` ออกแบบมาเพื่อ RTX 2080 Ti (11 GB) อยู่แล้ว:

| เทคนิค | ตั้งค่า | ผล |
|--------|---------|-----|
| Batch เล็ก | `train.batch_size: 1` | ลด memory สูงสุด |
| Gradient accumulation | `train.grad_accum_steps: 8` | effective batch = 8 |
| Mixed precision (AMP) | `train.amp: true` | ลด memory ~40% |
| Gradient checkpointing | `train.grad_checkpointing: true` | แลก compute เพื่อ memory |
| Frozen BatchNorm + freeze stem | อัตโนมัติใน backbone | เสถียรเมื่อ batch=1 |

ถ้ายัง OOM:
- ลด `data.image_size` (เช่น 1024 → 768)
- ลด `model.dec_layers` หรือ `model.dim_feedforward`
- ลด `model.num_feature_levels` (4 → 3)

---

## 13. การตั้งค่าใน PyCharm

1. **เปิดโปรเจกต์**: `File → Open` เลือกโฟลเดอร์ `slot-anchored-fdi`
2. **เลือก interpreter**: `Settings → Project → Python Interpreter →`
   เลือก `.venv/bin/python` ที่สร้างไว้
3. **Mark `src` เป็น Sources Root** (คลิกขวาที่โฟลเดอร์ `src` →
   `Mark Directory as → Sources Root`) เพื่อให้ autocomplete ของ `import fdi...` ทำงาน
   *(สคริปต์ทุกตัวก็ insert `src` ลง `sys.path` ให้แล้ว จึงรันได้แม้ไม่ mark)*
4. **สร้าง Run Configuration**:
   - Script: `train.py`
   - Parameters: `--synthetic --epochs 2 --device cpu` (ทดสอบ) หรือ
     `--config configs/dentex.yaml` (เทรนจริง)
   - Environment: ใส่ `TORCH_HOME=/path/to/torch` ถ้าต้องชี้ pretrained weight เอง
5. **ตรวจ GPU**: เปิด Python Console แล้วรัน
   `import torch; torch.cuda.is_available()` ควรได้ `True`

---

## 14. แก้ปัญหาที่พบบ่อย

| อาการ | สาเหตุ / วิธีแก้ |
|-------|------------------|
| `torch.cuda.is_available() == False` | driver ไม่ตรง CUDA 12 หรือ ติดตั้ง torch เวอร์ชัน CPU — ติดตั้งใหม่ด้วย `--index-url .../cu121` |
| โหลด `resnet50-...pth` ค้าง/ล้ม (จีน) | ตั้ง `pretrained_backbone: false` หรือชี้ `TORCH_HOME` ดูข้อ 6.3 |
| `CUDA out of memory` | ดูข้อ 12 (ลด image_size / dec_layers / feature levels) |
| `loss` กลายเป็น NaN | engine ข้าม step ที่ loss ไม่ finite ให้เอง; ลอง `clip_max_norm` ต่ำลง หรือ ปิด AMP (`--no-amp`) |
| `KeyError: ไม่รู้จัก config key` | สะกดคีย์ผิดในไฟล์ YAML — เทียบกับ `configs/default.yaml` |
| pip ช้ามากในจีน | ใช้ `scripts/setup_china.sh` หรือ ตั้ง pip mirror เอง (ข้อ 6) |
| ฟันถูก map ผิด slot | ตรวจฟิลด์ FDI ใน annotation (ข้อ 8) ปรับ `fdi_field/quadrant_field/enumeration_field` ใน config |

---

## 15. แผนที่ระหว่าง proposal กับโค้ด

| หัวข้อใน proposal | ไฟล์/ฟังก์ชัน |
|-------------------|----------------|
| 2. 32 ช่องกายวิภาคผูก FDI | `models/slots.py` → `FDIAnchoredSlots` |
| 3.1 Fixed query + prior + gate alpha | `models/slots.py` (`_anatomical_prior`, `alpha`) |
| 3.2 Detect-or-Abstain (3-way) | `models/heads.py` → `PresenceHead`; `losses.py` → `deep_gamblers_presence_loss` |
| 3.2 Calibration-aware (ECE) | `losses.py` → `calibration_term`; `metrics.py` → `_ece` |
| 3.3 FDI-Correspondence metrics | `metrics.py` → `FDIMetricAccumulator` |
| 3.4 Controlled missing-teeth | `data/missing_teeth.py`, `benchmark_missing_teeth.py` |
| 4. Fixed FDI assignment (ไม่ใช่ Hungarian) | `losses.py` → `FixedAssignmentCriterion` |
| 4. Deformable DETR base | `models/transformer.py`, `models/deformable_attention.py` |
| 4. batch1 + grad accum + AMP + checkpointing | `engine.py`, `config.py` (`TrainConfig`) |

---

## 16. อ้างอิง (References)

อ้างอิงที่ตรวจสอบแล้วตาม proposal:
- **Tuzoff et al.** — tooth detection/numbering บนภาพพาโนรามา (ชี้ว่า error หลัก
  มาจากความสับสนกับฟันที่หายไป)
- **Multinational dental findings study (2025)** — detection-only metric (mAP/IoU)
  มองข้ามความถูกต้องของ FDI correspondence
- **DENTEX Challenge (2023)** — ชุดข้อมูล panoramic พร้อม quadrant + enumeration
- **AKUDENTAL (2026)** — ช่องว่างของ annotation-protocol ข้ามชุดข้อมูล
- **Deformable DETR** (Zhu et al., 2021) — สถาปัตยกรรมฐานของ decoder

---

### หมายเหตุสำคัญ
โค้ดนี้เป็น **reference implementation** ของ proposal เพื่อใช้พัฒนา/ทดลอง
ตัวเลขสถาปัตยกรรม, hyperparameter และการออกแบบการทดลอง **อาจปรับตามคำแนะนำของ
อาจารย์ที่ปรึกษาและผลการตรวจสอบข้อมูลจริง** — ดู `tests/test_smoke.py` เพื่อ
ยืนยันว่า pipeline ทั้งหมด (forward / backward / metric / benchmark) ทำงานได้จริง

ส่วน MS-Deformable Attention ใช้เวอร์ชัน pure-PyTorch เพื่อความสะดวกในการติดตั้ง
หากต้องการความเร็วสูงสุดสามารถสลับไปใช้ CUDA kernel ของ Deformable-DETR
(`MSDeformAttn`) ได้ภายหลังโดยไม่ต้องแก้ส่วนอื่นของโมเดล
```
