#!/usr/bin/env bash
# ============================================================================
# สคริปต์ตั้งค่าสภาพแวดล้อมสำหรับ "รันจากจีน" (China-friendly mirrors)
# ใช้บน Ubuntu + CUDA 12 + PyCharm
#
# วิธีใช้:
#   bash scripts/setup_china.sh
# จากนั้นใน PyCharm ให้เลือก interpreter เป็น ./.venv/bin/python
# ============================================================================
set -e

PYTHON=${PYTHON:-python3}
VENV_DIR=${VENV_DIR:-.venv}

echo ">> สร้าง virtual environment ที่ ${VENV_DIR}"
$PYTHON -m venv "$VENV_DIR"
# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

# ---- pip mirror ของจีน (Tsinghua TUNA) ----
PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
echo ">> ใช้ pip mirror: ${PIP_MIRROR}"
pip install --upgrade pip -i "$PIP_MIRROR"

# ---- ติดตั้ง PyTorch สำหรับ CUDA 12.1 ----
# ตัวเลือก A: index ทางการของ PyTorch (อาจช้าในจีน)
#   pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
#
# ตัวเลือก B (แนะนำสำหรับจีน): mirror cu121 ของมหาวิทยาลัยเซี่ยงไฮ้เจียวทง (SJTU)
TORCH_MIRROR=${TORCH_MIRROR:-"https://mirror.sjtu.edu.cn/pytorch-wheels/cu121"}
echo ">> ติดตั้ง torch/torchvision (CUDA 12.1) จาก ${TORCH_MIRROR}"
pip install torch==2.3.1 torchvision==0.18.1 \
    -f "$TORCH_MIRROR/torch_stable.html" -i "$PIP_MIRROR" || \
pip install torch==2.3.1 torchvision==0.18.1 \
    --index-url https://download.pytorch.org/whl/cu121

# ---- dependencies ที่เหลือ ----
echo ">> ติดตั้ง dependencies จาก requirements.txt"
pip install -r requirements.txt -i "$PIP_MIRROR"

# ---- ติดตั้งแพ็กเกจแบบ editable ----
pip install -e . -i "$PIP_MIRROR"

echo ""
echo ">> ตรวจสอบ CUDA:"
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo ""
echo "เสร็จแล้ว! ทดสอบด้วย:  python train.py --synthetic --epochs 1 --device cpu"
echo "หมายเหตุ: หากโหลด pretrained ResNet-50 ไม่ได้ ให้ตั้ง pretrained_backbone: false"
echo "          หรือกำหนด TORCH_HOME ไปยังโฟลเดอร์ weight ที่ดาวน์โหลดมาแล้ว"
