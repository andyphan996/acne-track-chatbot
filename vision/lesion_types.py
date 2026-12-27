"""Loại tổn thương: danh sách loại, cách cắt ảnh và suy luận bộ phân loại (train + service).

M1 học từ Acne04-v2 nên chỉ biết "tổn thương". Bộ phân loại này nhìn một ô vuông cố định quanh tâm
mỗi tổn thương M1 tìm được. Ô có cạnh = 1/16 cạnh dài của ảnh (128 px khi ảnh dài 2048 px), không
phụ thuộc cỡ hộp, vì hộp của bộ dữ liệu 6 loại rộng hơn nhiều so với hộp của M1.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

COUNT_TYPES = ["comedone", "papule", "pustule", "nodule"]  # khóa trong hợp đồng JSON
DARK_SPOT = "dark_spot"  # đốm thâm sau mụn, service trả riêng
TYPES = [*COUNT_TYPES, DARK_SPOT]
WINDOW_FRACTION = 1 / 16
CROP_SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_lesion(
    im: Image.Image, cx: float, cy: float, zoom: float = 1.0, size: int = CROP_SIZE
) -> Image.Image:
    """Ô vuông quanh (cx, cy); phần ngoài ảnh là màu đen."""
    half = max(8.0, max(im.size) * WINDOW_FRACTION * zoom / 2)
    box = (round(cx - half), round(cy - half), round(cx + half), round(cy + half))
    return im.crop(box).resize((size, size), Image.BILINEAR)


def to_batch(crops: list[Image.Image]) -> np.ndarray:
    x = np.stack([np.asarray(c, dtype=np.float32) for c in crops]) / 255.0
    return ((x - MEAN) / STD).transpose(0, 3, 1, 2).astype(np.float32)


def classify_lesions(run, im: Image.Image, boxes: np.ndarray, batch: int = 64) -> np.ndarray:
    """run: hàm batch NCHW -> logits. Trả về xác suất (n, len(TYPES))."""
    if len(boxes) == 0:
        return np.zeros((0, len(TYPES)))
    crops = [crop_lesion(im, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    z = np.concatenate([run(to_batch(crops[i : i + batch])) for i in range(0, len(crops), batch)])
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def assign_types(
    p: np.ndarray, nodule_min_prob: float = 0.0, dark_min_prob: float = 0.0
) -> np.ndarray:
    """Chỉ số loại của từng tổn thương; nốt/nang và đốm thâm phải đạt ngưỡng riêng, nếu không thì
    lấy loại đứng kế.

    Module theo dõi báo "xấu đi" ngay khi có một nốt mới, nên một nốt giả rất đắt. Gọi nhầm mụn
    thành đốm thâm thì mụn đó biến mất khỏi số đếm.
    """
    q = np.array(p, dtype=np.float64)
    for name, low in (("nodule", nodule_min_prob), (DARK_SPOT, dark_min_prob)):
        k = TYPES.index(name)
        q[q[:, k] < low, k] = -1.0
    return q.argmax(1)
