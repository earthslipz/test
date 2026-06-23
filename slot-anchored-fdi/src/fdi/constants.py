"""ค่าคงที่เกี่ยวกับระบบเลขฟัน FDI (FDI World Dental Federation notation).

ระบบ FDI ใช้เลขสองหลัก: หลักแรกคือ quadrant (1-4) หลักที่สองคือ
ตำแหน่งฟันนับจากกึ่งกลางออกไป (1-8)

    Quadrant 1 = บนขวา (upper right)   : 11..18
    Quadrant 2 = บนซ้าย (upper left)    : 21..28
    Quadrant 3 = ล่างซ้าย (lower left)  : 31..38
    Quadrant 4 = ล่างขวา (lower right)  : 41..48

โครงงานนี้ใช้ "32 ช่องกายวิภาค" (32 anatomical slots) โดย slot ที่ i
ผูกกับเลข FDI ที่ i อย่างถาวร (fixed assignment) — นี่คือหัวใจของแนวคิด
"slot-anchored"
"""

from __future__ import annotations

# ลำดับ slot ทั้ง 32 ช่อง เรียงตาม quadrant 1 -> 2 -> 3 -> 4
FDI_SLOTS: list[int] = (
    list(range(11, 19))  # 11..18
    + list(range(21, 29))  # 21..28
    + list(range(31, 39))  # 31..38
    + list(range(41, 49))  # 41..48
)

NUM_SLOTS: int = len(FDI_SLOTS)  # = 32

# ดัชนี slot (0..31)  <->  เลข FDI
FDI_TO_SLOT: dict[int, int] = {fdi: i for i, fdi in enumerate(FDI_SLOTS)}
SLOT_TO_FDI: dict[int, int] = {i: fdi for i, fdi in enumerate(FDI_SLOTS)}

# ฟันคุด (third molars) มักหายบ่อย -> เป็นเคสทดสอบ detect-or-abstain ที่ดี
THIRD_MOLARS: tuple[int, ...] = (18, 28, 38, 48)

# สถานะของแต่ละ slot (presence head แบบ 3 ทาง)
PRESENT = 0  # มีฟัน -> ทำนายกล่อง/มาสก์
ABSENT = 1  # ฟันหาย -> ไม่ทำนายกล่อง
UNCERTAIN = 2  # ไม่มั่นใจ -> ส่งต่อให้แพทย์ (abstain)
PRESENCE_STATES: dict[str, int] = {
    "present": PRESENT,
    "absent": ABSENT,
    "uncertain": UNCERTAIN,
}
NUM_PRESENCE_STATES = 3


def fdi_to_slot(fdi: int) -> int:
    """แปลงเลข FDI -> ดัชนี slot (0..31). โยน KeyError ถ้าเลขไม่อยู่ในระบบ 32 ซี่."""
    return FDI_TO_SLOT[fdi]


def slot_to_fdi(slot: int) -> int:
    """แปลงดัชนี slot (0..31) -> เลข FDI."""
    return SLOT_TO_FDI[slot]


def quadrant_of(fdi: int) -> int:
    """คืน quadrant (1..4) ของเลข FDI."""
    return fdi // 10
