"""Góc chụp khuôn mặt và cách đưa một điểm trên mặt nghiêng về mặt chính diện.

Ba góc chụp (đặt theo MÁ NHÌN RÕ, của người được chụp, ảnh không lật gương):
- "chinh_dien": nhìn thẳng
- "trai": thấy rõ má trái (người chụp quay mặt sang phải của mình)
- "phai": thấy rõ má phải

MediaPipe đoán đủ 478 điểm cả khi mặt quay, nhưng luật chia vùng (tracking.regions) viết cho mặt
chính diện. Với mặt quay, mỗi điểm được tìm trong lưới tam giác của khuôn mặt rồi đổi sang vị trí
tương ứng trên khuôn mẫu chính diện, sau đó mới áp luật.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from tracking.landmarks import IDX

FRONTAL, LEFT, RIGHT = VIEWS = ("chinh_dien", "trai", "phai")
# Khuôn mẫu: 468 điểm mặt chính diện (tạo bằng `python -m tracking.pose <ảnh>`).
CANONICAL = Path(__file__).with_name("canonical_face.json")


def yaw_ratio(landmarks: np.ndarray) -> float:
    """Độ lệch của mũi so với giữa hai má, tính theo bề rộng mặt. 0 = nhìn thẳng.

    Dương: mũi lệch về phía má trái, tức ảnh thấy rõ má PHẢI. Khoảng 0,18 ứng với quay 14 độ,
    0,42 với 30 độ, 0,72 với 45 độ (đo trên mặt mẫu xoay 3D).
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    r, l, nose = (lm[IDX[k]] for k in ("face_side_r", "face_side_l", "nose_tip"))
    axis = l - r
    return float(np.dot(nose - r, axis) / max(float(axis @ axis), 1e-6) - 0.5)


def view_of(landmarks: np.ndarray, frontal_max: float = 0.18) -> str:
    t = yaw_ratio(landmarks)
    return FRONTAL if abs(t) <= frontal_max else RIGHT if t > 0 else LEFT


@lru_cache(maxsize=1)
def _canonical() -> tuple[np.ndarray, np.ndarray]:
    """(điểm mẫu 468x2, tam giác Delaunay Nx3)."""
    pts = np.array(json.loads(CANONICAL.read_text(encoding="utf-8")), dtype=np.float64)
    lo, hi = pts.min(0) - 10, pts.max(0) + 10
    sub = cv2.Subdiv2D((int(lo[0]), int(lo[1]), int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1))
    index = {}
    for i, p in enumerate(pts):
        index[sub.insert((float(p[0]), float(p[1])))] = i
    tris = []
    for t in sub.getTriangleList().reshape(-1, 3, 2):
        d = np.linalg.norm(pts[None] - t[:, None], axis=2)
        if d.min(1).max() < 0.01:  # bỏ tam giác nối với đỉnh ảo ngoài khung
            tris.append(d.argmin(1))
    return pts, np.array(tris)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Frontalizer:
    """Đổi điểm trên ảnh (mặt ở góc bất kỳ) sang toạ độ khuôn mẫu chính diện."""

    def __init__(self, landmarks: np.ndarray):
        canon, tris = _canonical()
        lm = np.asarray(landmarks, dtype=np.float64)[: len(canon)]
        src, dst = lm[tris], canon[tris]
        area = _cross(src[:, 1] - src[:, 0], src[:, 2] - src[:, 0])
        want = _cross(dst[:, 1] - dst[:, 0], dst[:, 2] - dst[:, 0])
        # Tam giác bị lật chiều là phần mặt khuất phía sau, ảnh không thấy.
        seen = (area * want > 0) & (np.abs(area) > 1e-3)
        if not seen.any():
            raise ValueError("Điểm mốc không hợp lệ (không có phần mặt nào hướng về máy)")
        self.src, self.dst, self.area = src[seen], dst[seen], area[seen]

    def __call__(self, pt) -> np.ndarray:
        p = np.asarray(pt, dtype=np.float64)
        a, b, c = self.src[:, 0], self.src[:, 1], self.src[:, 2]
        w = np.c_[_cross(b - p, c - p), _cross(c - p, a - p), _cross(a - p, b - p)] / self.area[:, None]
        inside = np.flatnonzero(w.min(1) >= -1e-9)
        if len(inside):
            k = inside[np.argmax(np.abs(self.area[inside]))]
            return w[k] @ self.dst[k]
        # Ngoài lưới (sát chân tóc, viền hàm): dời theo tam giác gần nhất.
        centre = self.src.mean(1)
        k = int(np.argmin(np.linalg.norm(centre - p, axis=1)))
        scale = np.sqrt(np.abs(_cross(self.dst[k, 1] - self.dst[k, 0], self.dst[k, 2] - self.dst[k, 0]) / self.area[k]))
        return self.dst[k].mean(0) + (p - centre[k]) * scale


def main() -> None:
    import sys

    from tracking.landmarks import _landmarker, _mp_image

    img = cv2.imread(sys.argv[1])
    h, w = img.shape[:2]
    face = _landmarker().detect(_mp_image(img[:, :, ::-1])).face_landmarks[0][:468]
    pts = np.array([[p.x * w, p.y * h] for p in face])
    lm = {k: pts[i] for k, i in IDX.items()}
    ex = lm["eye_outer_l"] - lm["eye_outer_r"]
    iod = float(np.linalg.norm(ex))
    ex = ex / iod
    d = pts - (lm["eye_outer_l"] + lm["eye_outer_r"]) / 2
    uv = np.c_[d @ ex, d @ np.array([-ex[1], ex[0]])] / iod * 1000
    CANONICAL.write_text(json.dumps(uv.round(1).tolist()), encoding="utf-8")
    print(f"yaw {yaw_ratio(pts):+.3f} -> {CANONICAL.name}")


if __name__ == "__main__":
    main()
