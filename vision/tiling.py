"""Cắt ảnh thành ô (tile) để phát hiện tổn thương nhỏ, và gộp kết quả suy luận theo ô."""

from __future__ import annotations

import numpy as np


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Vị trí bắt đầu các ô dọc một cạnh, phủ kín cạnh, ô cuối áp sát mép."""
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = list(range(0, length - tile, stride))
    starts.append(length - tile)
    return sorted(set(starts))


def tile_grid(width: int, height: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """Danh sách ô (x0, y0, x1, y1) trên ảnh width x height."""
    boxes = []
    for y in tile_starts(height, tile, overlap):
        for x in tile_starts(width, tile, overlap):
            boxes.append((x, y, min(x + tile, width), min(y + tile, height)))
    return boxes


def boxes_in_tile(
    boxes: np.ndarray, tile_box: tuple[int, int, int, int], min_visible: float
) -> np.ndarray:
    """Cắt các hộp xyxy (ảnh) vào ô; giữ hộp còn >= min_visible diện tích. Trả về xyxy theo ô."""
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=float)
    x0, y0, x1, y1 = tile_box
    b = np.asarray(boxes, dtype=float)
    cx0 = np.clip(b[:, 0], x0, x1)
    cy0 = np.clip(b[:, 1], y0, y1)
    cx1 = np.clip(b[:, 2], x0, x1)
    cy1 = np.clip(b[:, 3], y0, y1)
    inter = np.clip(cx1 - cx0, 0, None) * np.clip(cy1 - cy0, 0, None)
    area = np.clip(b[:, 2] - b[:, 0], 1e-6, None) * np.clip(b[:, 3] - b[:, 1], 1e-6, None)
    keep = (inter / area) >= min_visible
    out = np.stack([cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0], axis=1)[keep]
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """NMS thuần numpy, trả về chỉ số giữ lại (giảm dần theo điểm)."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    x0, y0, x1, y1 = boxes.T
    areas = (x1 - x0) * (y1 - y0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx0 = np.maximum(x0[i], x0[order[1:]])
        yy0 = np.maximum(y0[i], y0[order[1:]])
        xx1 = np.minimum(x1[i], x1[order[1:]])
        yy1 = np.minimum(y1[i], y1[order[1:]])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.array(keep, dtype=int)


def resize_scale(width: int, height: int, long_side: int) -> float:
    """Hệ số thu nhỏ để cạnh dài = long_side (không phóng to)."""
    return min(1.0, long_side / max(width, height))
