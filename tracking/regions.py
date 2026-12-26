"""KG6 – chia 5 vùng mặt: trán, má trái, má phải, mũi, cằm.

Dựng hệ toạ độ gắn với khuôn mặt: gốc ở giữa hai khóe mắt ngoài, trục u theo đường
nối hai mắt (hướng về mắt TRÁI của người được chụp), trục v vuông góc hướng xuống,
đơn vị = khoảng cách hai khóe mắt (IOD). Nhờ vậy luật chia vùng không phụ thuộc
độ nghiêng đầu hay kích thước ảnh. Mặt quay sang bên được đưa về chính diện trước (tracking.pose).

"Má trái" = má trái của NGƯỜI ĐƯỢC CHỤP (không phải bên trái ảnh). Ảnh phải KHÔNG lật gương:
MediaPipe không phân biệt được ảnh lật, nên ảnh selfie bị lật sẽ đổi chỗ hai má. Giao diện cho
người dùng lật lại ảnh trước khi gửi.
"""

from __future__ import annotations

import cv2
import numpy as np

from tracking.landmarks import IDX
from tracking.pose import Frontalizer, _canonical, yaw_ratio

REGION_COLORS = {
    "tran": (255, 180, 0),
    "ma_trai": (0, 200, 255),
    "ma_phai": (0, 255, 120),
    "mui": (255, 0, 200),
    "cam": (80, 80, 255),
}


# Dưới mức này (khoảng 6 độ) luật chính diện đủ đúng, không cần đưa về khuôn mẫu.
TURNED_YAW = 0.08


class FaceFrame:
    def __init__(self, landmarks: np.ndarray):
        self.lm = np.asarray(landmarks, dtype=np.float64)
        r, l = self.lm[IDX["eye_outer_r"]], self.lm[IDX["eye_outer_l"]]
        self.origin = (r + l) / 2
        self.iod = float(np.linalg.norm(l - r))
        if self.iod < 1e-6:
            raise ValueError("Điểm mốc không hợp lệ (hai mắt trùng nhau)")
        ex = (l - r) / self.iod
        ey = np.array([-ex[1], ex[0]])
        # ey phải hướng về phía cằm
        if np.dot(self.lm[IDX["chin"]] - self.origin, ey) < 0:
            ey = -ey
        self.ex, self.ey = ex, ey

        uv = self.to_uv(self.lm)
        p = {k: uv[i] for k, i in IDX.items()}
        self.brow_v = (p["brow_r"][1] + p["brow_l"][1]) / 2
        self.subnasale_v = p["subnasale"][1]
        self.mouth_v = (p["mouth_r"][1] + p["mouth_l"][1]) / 2
        self.nose_u = p["nose_tip"][0]
        self.nose_half = abs(p["nostril_l"][0] - p["nostril_r"][0]) / 2 * 1.15
        self.mouth_half = abs(p["mouth_l"][0] - p["mouth_r"][0]) / 2 * 1.3
        self._frontal = None
        if abs(yaw_ratio(self.lm)) > TURNED_YAW:
            self._frontal = Frontalizer(self.lm), FaceFrame(_canonical()[0])

    def to_uv(self, pts: np.ndarray) -> np.ndarray:
        d = np.asarray(pts, dtype=np.float64).reshape(-1, 2) - self.origin
        return np.c_[d @ self.ex, d @ self.ey] / self.iod

    def nose_half_at(self, v: float) -> float:
        """Mũi hình thang: hẹp ở sống mũi (ngang lông mày), rộng bằng cánh mũi ở chân mũi."""
        t = np.clip((v - self.brow_v) / max(self.subnasale_v - self.brow_v, 1e-6), 0.0, 1.0)
        return self.nose_half * (0.45 + 0.55 * t)

    def region_of(self, pt) -> str:
        if self._frontal is not None:
            to_frontal, frame = self._frontal
            return frame.region_of(to_frontal(pt))
        u, v = self.to_uv(np.asarray(pt))[0]
        if v < self.brow_v:
            return "tran"
        if v <= self.subnasale_v and abs(u - self.nose_u) <= self.nose_half_at(v):
            return "mui"
        # môi trên (giữa chân mũi và khoé miệng) và vùng dưới miệng gộp vào cằm (quanh miệng)
        if v > self.subnasale_v and abs(u - self.nose_u) <= self.mouth_half:
            return "cam"
        # u dương = phía mắt trái của người được chụp
        return "ma_trai" if u > self.nose_u else "ma_phai"


def region_without_landmarks(pt, image_wh: tuple[int, int]) -> str:
    """Chia vùng thô khi không có điểm mốc: giả định mặt chính diện chiếm gần hết ảnh.

    Không biết ảnh có lật gương hay không, nên coi ảnh KHÔNG lật (má trái người được
    chụp nằm bên phải ảnh). Chỉ dùng làm phương án dự phòng.
    """
    w, h = image_wh
    x, y = float(pt[0]) / w, float(pt[1]) / h
    if y < 0.33:
        return "tran"
    if y < 0.62 and 0.40 <= x <= 0.60:
        return "mui"
    if y >= 0.75 and 0.30 <= x <= 0.70:
        return "cam"
    return "ma_trai" if x > 0.5 else "ma_phai"


def draw_regions(image_bgr: np.ndarray, landmarks: np.ndarray, step: int = 6) -> np.ndarray:
    """Tô màu 5 vùng lên ảnh để kiểm tra bằng mắt (tự kiểm thử KG6)."""
    frame = FaceFrame(landmarks)
    out = image_bgr.copy()
    overlay = image_bgr.copy()
    hull = cv2.convexHull(landmarks.astype(np.int32))
    mask = np.zeros(image_bgr.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    ys, xs = np.nonzero(mask[::step, ::step])
    for y, x in zip(ys * step, xs * step):
        color = REGION_COLORS[frame.region_of((x, y))]
        cv2.rectangle(overlay, (int(x), int(y)), (int(x) + step, int(y) + step), color, -1)
    cv2.addWeighted(overlay, 0.35, out, 0.65, 0, out)
    for i in IDX.values():
        cv2.circle(out, tuple(int(c) for c in landmarks[i]), 3, (255, 255, 255), -1)
    return out
