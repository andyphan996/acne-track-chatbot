"""Mô hình nền tảng (đóng băng) để trích đặc trưng ảnh cho M3, và tiền xử lý ảnh dùng chung.

Tiền xử lý tự viết bằng PIL/numpy để model service chạy ONNX không cần cài transformers,
và bảo đảm lúc train và lúc dự đoán xử lý ảnh y hệt nhau.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


@dataclass(frozen=True)
class Preprocess:
    size: int = 224
    resize: int = 256
    mean: tuple = IMAGENET[0]
    std: tuple = IMAGENET[1]

    def to_dict(self) -> dict:
        return {"size": self.size, "resize": self.resize, "mean": list(self.mean), "std": list(self.std)}

    @classmethod
    def from_dict(cls, d: dict) -> "Preprocess":
        return cls(d["size"], d["resize"], tuple(d["mean"]), tuple(d["std"]))


BACKBONES = {
    # tên -> (mã Hugging Face, kiểu, tiền xử lý)
    "dinov2-small": ("facebook/dinov2-small", "dinov2", Preprocess(mean=IMAGENET[0], std=IMAGENET[1])),
    "dinov2-base": ("facebook/dinov2-base", "dinov2", Preprocess(mean=IMAGENET[0], std=IMAGENET[1])),
    "clip-vit-b32": ("openai/clip-vit-base-patch32", "clip", Preprocess(mean=CLIP[0], std=CLIP[1])),
    "tiny-random": (None, "tiny", Preprocess(size=64, resize=72)),  # chỉ để test, không cần tải
}


def load_image(src) -> Image.Image:
    """Nhận đường dẫn, bytes, PIL.Image hoặc mảng numpy BGR (OpenCV); trả PIL RGB đã xoay theo EXIF."""
    if isinstance(src, Image.Image):
        im = src
    elif isinstance(src, (bytes, bytearray)):
        im = Image.open(io.BytesIO(src))
    elif isinstance(src, np.ndarray):
        im = Image.fromarray(src[:, :, ::-1] if src.ndim == 3 else src)
    else:
        im = Image.open(Path(src))
    return ImageOps.exif_transpose(im).convert("RGB")


def preprocess(src, cfg: Preprocess) -> np.ndarray:
    """Ảnh -> mảng float32 (3, size, size): co cạnh ngắn về `resize`, cắt giữa, chuẩn hoá."""
    im = load_image(src)
    w, h = im.size
    s = cfg.resize / min(w, h)
    im = im.resize((max(cfg.size, round(w * s)), max(cfg.size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - cfg.size) // 2, (h - cfg.size) // 2
    im = im.crop((left, top, left + cfg.size, top + cfg.size))
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - np.array(cfg.mean, np.float32)) / np.array(cfg.std, np.float32)
    return x.transpose(2, 0, 1).copy()


def build_feature_net(name: str):
    """Trả (nn.Module: pixel (B,3,H,W) -> đặc trưng (B,D), Preprocess)."""
    import torch
    from torch import nn

    if name not in BACKBONES:
        raise ValueError(f"backbone phải thuộc {list(BACKBONES)}")
    hf_id, kind, cfg = BACKBONES[name]

    if kind == "tiny":
        torch.manual_seed(0)
        net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        return net.eval(), cfg

    if kind == "dinov2":
        from transformers import AutoModel

        class Dino(nn.Module):
            def __init__(self):
                super().__init__()
                self.m = AutoModel.from_pretrained(hf_id)

            def forward(self, x):
                h = self.m(pixel_values=x).last_hidden_state
                # đặc trưng chuẩn cho linear probe của DINOv2: [CLS ; trung bình các patch]
                return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)

        return Dino().eval(), cfg

    from transformers import CLIPVisionModelWithProjection

    class Clip(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = CLIPVisionModelWithProjection.from_pretrained(hf_id)

        def forward(self, x):
            e = self.m(pixel_values=x).image_embeds
            return e / e.norm(dim=-1, keepdim=True)

    return Clip().eval(), cfg
