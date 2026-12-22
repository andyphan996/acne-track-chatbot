"""Chạy M1 + M2 + M3 cho cả thư mục ảnh, không cần backend (phục vụ KG8 của Khang).

Mỗi dòng của file ra là {"image_id": <tên file>, **JSON /vision/predict}, đúng định dạng mà
`python -m realset.evaluate score` đọc.

    python -m vision.predict_folder        # data/realset/images -> data/realset/predictions.jsonl
    python -m realset.evaluate score --reference-m3 docs/khang/ket-qua/metrics_dinov2-base.json \
        --reference-m12 docs/tho/ket-qua/kg8_reference.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from vision.common import ROOT

REALSET = ROOT / "data" / "realset"


def predict_folder(images: Path, out: Path, services: list[Callable[[Path], dict]]) -> list[str]:
    """Gộp kết quả các service cho từng ảnh .jpg. Trả về danh sách ảnh không đọc được."""
    files = sorted(images.glob("*.jpg"))
    if not files:
        raise SystemExit(f"Không có ảnh .jpg nào trong {images}")
    skipped = []
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for i, path in enumerate(files, 1):
            row = {"image_id": path.stem}
            try:
                for predict in services:
                    row |= predict(path)
            except ValueError as e:  # ảnh hỏng hoặc quá nhỏ: bỏ qua, không dừng cả lượt
                skipped.append(path.name)
                print(f"BỎ QUA {path.name}: {e}")
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 20 == 0:
                print(f"{i}/{len(files)}", flush=True)
    print(f"Đã ghi {len(files) - len(skipped)}/{len(files)} ảnh vào {out}")
    return skipped


def main() -> None:
    from vision.service import VisionService

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=Path, default=REALSET / "images")
    ap.add_argument("--out", type=Path, default=REALSET / "predictions.jsonl")
    ap.add_argument("--models", type=Path, help="thư mục trọng số M1, M2 (mặc định models/)")
    ap.add_argument("--no-m3", action="store_true", help="chỉ chạy M1 + M2")
    args = ap.parse_args()
    services = [VisionService(args.models).predict]
    if not args.no_m3:
        from vision.m3.service import ART, M3Service

        if not (ART / "m3.onnx").exists():
            raise SystemExit("Thiếu m3.onnx: chạy `python -m vision.m3.export_onnx`, hoặc --no-m3")
        services.append(M3Service().predict)
    predict_folder(args.images, args.out, services)


if __name__ == "__main__":
    main()
