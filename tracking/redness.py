"""KG7 – mức đỏ của tổn thương: kênh a* (không gian màu CIE Lab).

Mức đỏ một tổn thương = trung bình a* trong box − trung bình a* của vòng da xung quanh.
Trừ vùng da lành xung quanh giúp giảm ảnh hưởng của ánh sáng và tông da giữa hai lần chụp.
"""

from __future__ import annotations

import cv2
import numpy as np

from tracking import config


def a_star(image_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    a -= 128.0  # OpenCV 8-bit lưu a* + 128
    return a


def lesion_redness(a_map: np.ndarray, box, all_boxes=None, ring_scale: float = config.RING_SCALE) -> float | None:
    h, w = a_map.shape
    x1, y1, x2, y2 = (float(v) for v in box)
    xi1, yi1 = max(int(np.floor(x1)), 0), max(int(np.floor(y1)), 0)
    xi2, yi2 = min(int(np.ceil(x2)), w), min(int(np.ceil(y2)), h)
    if xi2 <= xi1 or yi2 <= yi1:
        return None

    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * ring_scale / 2, (y2 - y1) * ring_scale / 2
    rx1, ry1 = max(int(cx - hw), 0), max(int(cy - hh), 0)
    rx2, ry2 = min(int(np.ceil(cx + hw)), w), min(int(np.ceil(cy + hh)), h)

    ring = np.zeros((ry2 - ry1, rx2 - rx1), bool)
    ring[:] = True
    # bỏ chính tổn thương và các tổn thương khác nằm trong vòng
    for b in [box] + list(all_boxes if all_boxes is not None else []):
        bx1, by1 = int(np.floor(b[0])) - rx1, int(np.floor(b[1])) - ry1
        bx2, by2 = int(np.ceil(b[2])) - rx1, int(np.ceil(b[3])) - ry1
        ring[max(by1, 0):max(by2, 0), max(bx1, 0):max(bx2, 0)] = False

    inner = a_map[yi1:yi2, xi1:xi2]
    ring_vals = a_map[ry1:ry2, rx1:rx2][ring]
    if ring_vals.size < 4:
        return None
    return float(inner.mean() - np.median(ring_vals))


def mean_redness(image_bgr: np.ndarray, boxes: np.ndarray) -> float | None:
    if len(boxes) == 0:
        return 0.0
    a_map = a_star(image_bgr)
    vals = [lesion_redness(a_map, b, boxes) for b in boxes]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def paired_redness_change(base_image, new_image, base_boxes, new_boxes, pairs) -> float | None:
    """Chỉ so sánh những cặp có vùng da đối chứng hợp lệ ở cả hai ảnh."""
    if not pairs:
        return None

    def measures(image, boxes, indices):
        channel = a_star(image)
        return [lesion_redness(channel, boxes[i], boxes) for i in indices]

    base = measures(base_image, base_boxes, (i for i, _ in pairs))
    new = measures(new_image, new_boxes, (j for _, j in pairs))
    matched = [(a, b) for a, b in zip(base, new) if a is not None and b is not None]
    if not matched:
        return None
    rb, rn = np.mean(matched, axis=0)
    return float((rn - rb) / max(abs(rb), config.REDNESS_EPS))
