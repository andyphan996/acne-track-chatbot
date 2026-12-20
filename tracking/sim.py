"""Sinh dữ liệu mô phỏng cho module theo dõi: điểm mốc khuôn mặt mẫu và các phép biến đổi pose.

Dùng chung cho unit test (tests/tracking) và đánh giá trên box thật của ACNE04 (tracking/eval_simulated.py).
"""

from __future__ import annotations

import numpy as np

from tracking.landmarks import IDX

# Vị trí các điểm mốc chính trên khung 600x700, mặt chính diện, ảnh không lật gương.
KEY_POINTS = {
    "forehead_top": (300, 180),
    "chin": (300, 500),
    "nose_tip": (300, 370),
    "subnasale": (300, 395),
    "nose_bridge": (300, 300),
    "eye_outer_r": (240, 300),
    "eye_outer_l": (360, 300),
    "brow_r": (255, 270),
    "brow_l": (345, 270),
    "nostril_r": (282, 385),
    "nostril_l": (318, 385),
    "mouth_r": (270, 430),
    "mouth_l": (330, 430),
    "face_side_r": (190, 360),
    "face_side_l": (410, 360),
}
TEMPLATE_WH = (600, 700)
FACE_BOX = (190, 180, 410, 500)  # vùng mặt của khuôn mẫu


def template_landmarks(seed: int = 0) -> np.ndarray:
    """478 điểm: các điểm chính đặt đúng chỗ, còn lại rải trong hình elip khuôn mặt."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, 478)
    r = np.sqrt(rng.uniform(0, 1, 478))
    pts = np.c_[300 + 110 * r * np.cos(t), 345 + 160 * r * np.sin(t)]
    for k, i in IDX.items():
        pts[i] = KEY_POINTS[k]
    return pts


def landmarks_for_box(face_box, seed: int = 0) -> np.ndarray:
    """Co giãn khuôn mẫu để vùng mặt khớp `face_box` = [x1, y1, x2, y2] (vd. box bao các tổn thương)."""
    x1, y1, x2, y2 = face_box
    fx1, fy1, fx2, fy2 = FACE_BOX
    sx, sy = (x2 - x1) / (fx2 - fx1), (y2 - y1) / (fy2 - fy1)
    pts = template_landmarks(seed)
    return np.c_[(pts[:, 0] - fx1) * sx + x1, (pts[:, 1] - fy1) * sy + y1]


def similarity(angle_deg: float, scale: float, tx: float, ty: float, center=(300, 345)) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a) * scale, np.sin(a) * scale
    cx, cy = center
    return np.array([[c, -s, cx - c * cx + s * cy + tx], [s, c, cy - s * cx - c * cy + ty]])
