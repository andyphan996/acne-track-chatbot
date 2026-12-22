"""Tự kiểm thử KG6 trên ảnh thật: xoay / dịch / phóng to ảnh rồi căn chỉnh lại, đo sai số điểm mốc.

    python -m tracking.eval_alignment tests/data/face.jpg [ảnh khác ...]
    python -m tracking.eval_alignment --summary <nhiều ảnh>   # chỉ in số tổng hợp, ảnh thu về cạnh dài 1200

Sai số tính trên các điểm mốc của ảnh gốc, so với điểm mốc thật sau phép biến đổi đã biết
(không phải so với điểm mốc MediaPipe tìm lại), nên đo đúng độ chính xác của cả chuỗi
phát hiện điểm mốc + ước lượng phép biến đổi. Kết quả in dạng bảng markdown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from tracking import config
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


def evaluate(path: Path, max_side: int | None = None) -> list[dict]:
    img = cv2.imread(str(path))
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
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


def summary(paths: list[Path], max_side: int = 1200) -> dict:
    """Số tổng hợp trên nhiều ảnh, bỏ ca giữ nguyên. Sai số tính theo khoảng cách hai mắt."""
    no_face, lost, errs = 0, 0, []
    for p in paths:
        try:
            rows = evaluate(p, max_side)
        except RuntimeError:
            no_face += 1
            continue
        moved = [r["err_iod"] for r in rows if r["case"] != CASES[0]]
        lost += sum(e is None for e in moved)
        errs += [e for e in moved if e is not None]
    e = np.array(errs)
    return {"images": len(paths), "no_face": no_face, "lost_after_transform": lost, "cases": len(e),
            "median": float(np.median(e)), "p95": float(np.quantile(e, 0.95)), "max": float(e.max()),
            "over_match_dist": int((e > config.MATCH_MAX_DIST_IOD).sum()), "over_half_iod": int((e > 0.5).sum())}


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    if "--summary" in args:
        args.remove("--summary")
        for k, v in summary([Path(p) for p in args]).items():
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
        return 0
    paths = [Path(p) for p in args] or [Path("tests/data/face.jpg")]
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
