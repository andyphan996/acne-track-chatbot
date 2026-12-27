"""Suy luận M1 trên ảnh nguyên: cắt ô, phát hiện từng ô, gộp bằng NMS, đếm tổn thương."""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # không để ultralytics tự cài gói

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from vision.tiling import nms, resize_scale, tile_grid


@dataclass
class LesionResult:
    boxes: np.ndarray  # xyxy theo pixel ảnh gốc
    scores: np.ndarray

    @property
    def count(self) -> int:
        return len(self.boxes)


def upscale_limits(m1_cfg: dict, image_size: tuple[int, int]) -> dict:
    """Cấu hình M1 cho một ảnh, theo cỡ ảnh ĐẦY ĐỦ (trước khi cắt khung mặt).

    Ảnh có cạnh dài không quá small_image_side thường đã được máy chủ phóng lên cỡ đó. Phóng tiếp
    lên 2048 px không thêm chi tiết: dừng ở small_image_upscale_side, ngưỡng small_image_conf.
    """
    if max(image_size) > m1_cfg.get("small_image_side", 0):
        return m1_cfg
    return {
        **m1_cfg,
        "upscale_side": m1_cfg["small_image_upscale_side"],
        "conf": m1_cfg["small_image_conf"],
    }


def upscaled_size(size: tuple[int, int], m1_cfg: dict) -> tuple[int, int]:
    """Cỡ ảnh mà M1 thật sự nhìn: thu về resize_long_side, hoặc phóng ảnh nhỏ trong giới hạn."""
    s = _scale(size, m1_cfg)
    return round(size[0] * s), round(size[1] * s)


def _scale(size: tuple[int, int], m1_cfg: dict) -> float:
    # M1 học trên ảnh cạnh dài 2048 px. Ảnh nhỏ hơn được phóng lên (tối đa max_upscale lần) để
    # tổn thương có cỡ như lúc train; dữ liệu train thì không phóng (vision.tiling.resize_scale).
    s = resize_scale(*size, m1_cfg["resize_long_side"])
    if s != 1:
        return s
    limit = m1_cfg.get("upscale_side") or m1_cfg["resize_long_side"]
    return max(1.0, min(m1_cfg.get("max_upscale", 1.0), limit / max(size)))


def detect_raw(model, image: Image.Image | str, m1_cfg: dict, conf: float):
    """Hộp của mọi ô, đã đổi về pixel ảnh gốc, CHƯA gộp. model: ultralytics.YOLO của M1."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    im = ImageOps.exif_transpose(image).convert("RGB")
    s = _scale(im.size, m1_cfg)
    if s != 1:
        im = im.resize(upscaled_size(im.size, m1_cfg), Image.LANCZOS)
    tiles = tile_grid(im.width, im.height, m1_cfg["tile"], m1_cfg["overlap"])
    crops = [np.asarray(im.crop(t))[:, :, ::-1] for t in tiles]  # BGR cho ultralytics
    all_b, all_s = [], []
    for i in range(0, len(crops), 16):
        preds = model.predict(crops[i : i + 16], imgsz=m1_cfg["imgsz"], conf=conf, verbose=False)
        for t, p in zip(tiles[i : i + 16], preds, strict=True):
            if len(p.boxes):
                b = p.boxes.xyxy.cpu().numpy()
                b[:, [0, 2]] += t[0]
                b[:, [1, 3]] += t[1]
                all_b.append(b)
                all_s.append(p.boxes.conf.cpu().numpy())
    if not all_b:
        return LesionResult(np.zeros((0, 4)), np.zeros(0))
    return LesionResult(np.concatenate(all_b) / s, np.concatenate(all_s))


def detect_lesions(model, image: Image.Image | str, m1_cfg: dict, conf: float | None = None):
    """Phát hiện theo ô rồi gộp bằng NMS (m1_cfg["iou_merge"])."""
    raw = detect_raw(model, image, m1_cfg, m1_cfg["conf"] if conf is None else conf)
    keep = nms(raw.boxes, raw.scores, m1_cfg["iou_merge"])
    return LesionResult(raw.boxes[keep], raw.scores[keep])
