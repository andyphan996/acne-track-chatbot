"""Tự kiểm thử KG6 trên ảnh thật: xoay / dịch / phóng to ảnh rồi căn chỉnh lại, đo sai số điểm mốc.

    python -m tracking.eval_alignment tests/data/face.jpg [ảnh khác ...]

Sai số tính trên các điểm mốc của ảnh gốc, so với điểm mốc thật sau phép biến đổi đã biết
(không phải so với điểm mốc MediaPipe tìm lại), nên đo đúng độ chính xác của cả chuỗi
phát hiện điểm mốc + ước lượng phép biến đổi. Kết quả in dạng bảng markdown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from tracking.alignment import apply_points, estimate_transform
from tracking.landmarks import detect_landmarks, inter_ocular

CASES = [  # (góc xoay độ, tỉ lệ, dịch x, dịch y)
    (0, 1.0, 0, 0),
    (10, 1.0, 0, 0),
    (-15, 1.0, 0, 0),
    (0, 1.25, 0, 0),
    (0, 0.8, 0, 0),
    (0, 1.0, 40, -30),
    (12, 1.15, 25, 20),
]


def evaluate(path: Path) -> list[dict]:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    lm0 = detect_landmarks(img)
    if lm0 is None:
        raise RuntimeError(f"Không thấy khuôn mặt trong {path}")
    iod = inter_ocular(lm0)
    rows = []
    for ang, sc, tx, ty in CASES:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        m[:, 2] += (tx, ty)
        moved = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        lm1 = detect_landmarks(moved)
        if lm1 is None:
            rows.append({"case": (ang, sc, tx, ty), "err_px": None, "err_iod": None})
            continue
        t = estimate_transform(lm1, lm0)  # ảnh mới -> ảnh mốc
        # điểm mốc thật của ảnh mới (biến đổi đã biết) đưa ngược về ảnh mốc phải trùng lm0
        true_moved = apply_points(m, lm0)
        err = float(np.linalg.norm(apply_points(t, true_moved) - lm0, axis=1).mean())
        rows.append({"case": (ang, sc, tx, ty), "err_px": err, "err_iod": err / iod})
    return rows


def main(argv=None) -> int:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])] or [Path("tests/data/face.jpg")]
    print("| Ảnh | Xoay | Tỉ lệ | Dịch | Sai số (px) | Sai số / khoảng cách 2 mắt |")
    print("|---|---|---|---|---|---|")
    for p in paths:
        for r in evaluate(p):
            ang, sc, tx, ty = r["case"]
            e = "không thấy mặt" if r["err_px"] is None else f"{r['err_px']:.2f}"
            ei = "" if r["err_iod"] is None else f"{r['err_iod']:.3f}"
            print(f"| {p.name} | {ang}° | {sc} | ({tx}, {ty}) | {e} | {ei} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
