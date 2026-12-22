"""Tải mô hình MediaPipe dùng cho căn chỉnh ảnh (KG6) và lọc ảnh mặt (KG1).

    python -m tracking.download_models

Nguồn: kho mô hình chính thức của MediaPipe trên Google Cloud Storage.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
}

OUT = Path(__file__).resolve().parent.parent / "models"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        dst = OUT / name
        if dst.exists():
            print(f"đã có {dst}")
            continue
        print(f"tải {name} ...")
        urllib.request.urlretrieve(url, dst)
        print(f"  -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
