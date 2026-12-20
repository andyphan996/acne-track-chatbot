"""KG5 – định dạng file nhãn của bộ test thực tế và kiểm tra hợp lệ.

Mỗi người gán nhãn điền một file (ví dụ data/realset/labels_khang.csv, labels_tho.csv) theo mẫu
realset/labels_template.csv. Sau khi đo độ đồng thuận (realset/agreement.py), hai người thống
nhất ra file chung data/realset/labels.csv dùng cho KG8.

Cột:
    image_id        RS001_1
    annotator       tên người gán
    acne_type       một khóa lớp của M3 (xem vision/m3/classes.py ALL_CLASSES)
    severity        nhe | trung_binh | nang | rat_nang | (trống nếu không phải mụn trứng cá)
    comedone, papule, pustule, nodule    số tổn thương đếm được theo loại
    tran, ma_trai, ma_phai, mui, cam      số tổn thương theo vùng (không bắt buộc)
    quality_ok      1 nếu ảnh đạt chất lượng, 0 nếu không (ảnh 0 vẫn giữ để thử cổng chất lượng)
    notes
"""

from __future__ import annotations

import csv
from pathlib import Path

from vision.m3.classes import ALL_CLASSES

SEVERITIES = ["nhe", "trung_binh", "nang", "rat_nang"]
COUNT_TYPES = ["comedone", "papule", "pustule", "nodule"]
REGIONS = ["tran", "ma_trai", "ma_phai", "mui", "cam"]
COLUMNS = ["image_id", "annotator", "acne_type", "severity", *COUNT_TYPES, *REGIONS, "quality_ok", "notes"]


def _int(v):
    v = (v or "").strip()
    return int(v) if v else None


def read_labels(path: Path) -> tuple[list[dict], list[str]]:
    errors, rows = [], []
    with Path(path).open(encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f), start=2):
            where = f"{Path(path).name}:{i}"
            if r.get("acne_type", "").strip() not in ALL_CLASSES:
                errors.append(f"{where}: acne_type không hợp lệ: {r.get('acne_type')!r}")
            sev = r.get("severity", "").strip()
            if sev and sev not in SEVERITIES:
                errors.append(f"{where}: severity không hợp lệ: {sev!r}")
            for c in COUNT_TYPES + REGIONS:
                try:
                    v = _int(r.get(c))
                except ValueError:
                    errors.append(f"{where}: {c} không phải số")
                    continue
                if v is not None and v < 0:
                    errors.append(f"{where}: {c} âm")
            rows.append(r)
    return rows, errors


def total_count(r: dict) -> int | None:
    vals = [_int(r.get(c)) for c in COUNT_TYPES]
    return None if all(v is None for v in vals) else sum(v or 0 for v in vals)


def write_template(path: Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerow(["RS001_1", "khang", "mun_trung_ca", "trung_binh", 12, 8, 3, 0, 5, 6, 7, 1, 4, 1, ""])
