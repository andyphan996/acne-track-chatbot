"""Khung quanh khuôn mặt: selfie chụp xa thì phân tích phần có mặt, không phân tích cả khung ảnh.

M1, bộ phân loại loại tổn thương và M2 đều học trên ảnh ACNE04, nơi mặt chiếm khoảng 70% bề rộng
ảnh. Khung vuông có cạnh = margin x cạnh dài của mặt, cắt theo mép ảnh. Vì vậy ảnh mặt đã lớn thì
khung chính là cả ảnh, và khung co dần khi mặt nhỏ dần (không có ngưỡng bật/tắt làm số đếm nhảy).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

Box = tuple[int, int, int, int]
# backend.config.STORE_MAX_SIDE và UPSCALE_SIDE: máy chủ đưa cạnh dài về trong khoảng này
SERVER_LONG_SIDE = 2048
SERVER_UPSCALE_SIDE = 1024


def fit_like_server(im: Image.Image) -> Image.Image:
    """Đổi cỡ như fit_size của backend/app.py: thu bằng INTER_AREA, phóng bằng INTER_CUBIC."""
    long = max(im.size)
    side = min(max(long, SERVER_UPSCALE_SIDE), SERVER_LONG_SIDE)
    if side == long:
        return im
    s = side / long
    size = (max(1, round(im.width * s)), max(1, round(im.height * s)))
    how = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return Image.fromarray(cv2.resize(np.asarray(im), size, interpolation=how))


def open_like_server(path: Path | str) -> Image.Image:
    """Mở ảnh như máy chủ: xoay theo EXIF rồi đổi cỡ (fit_like_server)."""
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    return fit_like_server(im)


def read_ahead(paths: list, workers: int = 3, block: int = 8):
    """Mở ảnh trước bằng vài luồng, từng nhóm nhỏ để không đầy RAM."""
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(paths), block):
            yield from ex.map(open_like_server, paths[i : i + block])


def find_landmarks(rgb: np.ndarray) -> np.ndarray | None:
    """478 điểm mốc MediaPipe theo pixel ảnh gốc; None nếu không thấy mặt hoặc thiếu mediapipe."""
    try:
        from tracking.landmarks import detect_landmarks

        s = min(1.0, 1280 / max(rgb.shape[:2]))
        small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
        lm = detect_landmarks(np.ascontiguousarray(small[:, :, ::-1]))
        return None if lm is None else lm / s
    except Exception:  # thiếu mediapipe / mô hình điểm mốc -> phân tích cả ảnh
        return None


def face_window(landmarks: np.ndarray | None, width: int, height: int, margin: float) -> Box:
    """(x0, y0, x1, y1) theo pixel ảnh; không thấy mặt hoặc margin <= 0 thì trả về cả ảnh."""
    full = (0, 0, width, height)
    if landmarks is None or not margin or margin <= 0:
        return full
    lo, hi = np.min(landmarks, axis=0), np.max(landmarks, axis=0)
    half = float((hi - lo).max()) * margin / 2
    if not np.isfinite(half) or half < 1:
        return full
    cx, cy = (lo + hi) / 2
    x0, y0 = max(0, round(cx - half)), max(0, round(cy - half))
    x1, y1 = min(width, round(cx + half)), min(height, round(cy + half))
    if x1 - x0 < 2 or y1 - y0 < 2:  # điểm mốc nằm ngoài ảnh
        return full
    return x0, y0, x1, y1


def crop_to_face(im: Image.Image, landmarks: np.ndarray | None, margin: float):
    """(ảnh đã cắt, (x0, y0) của khung trong ảnh gốc). Khung là cả ảnh thì trả lại chính ảnh đó."""
    box = face_window(landmarks, im.width, im.height, margin)
    return (im if box == (0, 0, im.width, im.height) else im.crop(box)), box[:2]
