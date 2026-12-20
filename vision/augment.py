"""TH3 - Tăng cường dữ liệu mô phỏng ảnh chụp bằng điện thoại (dùng chung M1, M2, M3).

Mô phỏng: độ sáng/tương phản, nhiệt độ màu (đèn vàng / đèn trắng), mờ (rung tay, lấy nét
sai), nhiễu cảm biến, nén JPEG, giảm độ phân giải, nghiêng / xoay mặt.

    from vision.augment import phone_augment
    aug = phone_augment(with_boxes=True)          # M1: box YOLO đi theo phép biến đổi hình học
    out = aug(image=img, bboxes=boxes, class_labels=labels)
    aug = phone_augment(with_boxes=False)         # M2, M3: chỉ ảnh

Xem thử (tự kiểm thử TH3): python -m vision.augment --n 10
-> lưu ảnh gốc / ảnh tăng cường kèm box vào runs/augment_preview/.
"""

from __future__ import annotations

import argparse
import random

import albumentations as A
import cv2
import numpy as np


def geometric_transforms(strength: float = 1.0) -> list:
    """Nghiêng / xoay mặt, khoảng cách, lật ngang (box đi theo)."""
    s = strength
    return [
        A.Affine(
            rotate=(-12 * s, 12 * s),
            shear=(-5 * s, 5 * s),
            scale=(0.9, 1.1),
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.6,
        ),
        A.Perspective(scale=(0.02, 0.05 * s), p=0.3),
        A.HorizontalFlip(p=0.5),
    ]


def photometric_transforms(strength: float = 1.0) -> list:
    """Ánh sáng, nhiệt độ màu và chất lượng camera điện thoại (không đổi vị trí box).

    Dùng riêng cho YOLO: model.train(augmentations=photometric_transforms()), vì YOLO đã tự
    làm phần hình học.
    """
    s = strength
    return [
        A.RandomBrightnessContrast(brightness_limit=0.3 * s, contrast_limit=0.25 * s, p=0.7),
        A.PlanckianJitter(mode="blackbody", temperature_limit=(3000, 9000), p=0.4),
        A.HueSaturationValue(
            hue_shift_limit=4, sat_shift_limit=int(20 * s), val_shift_limit=0, p=0.3
        ),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.OneOf(
            [
                A.MotionBlur(blur_limit=(3, 7)),
                A.GaussianBlur(blur_limit=(3, 5)),
                A.Defocus(radius=(1, 3)),
            ],
            p=0.3 * s,
        ),
        A.GaussNoise(std_range=(0.01, 0.05 * s), p=0.3),
        A.Downscale(scale_range=(0.5, 0.9), p=0.2),
        A.ImageCompression(quality_range=(40, 95), p=0.5),
    ]


def phone_augment(with_boxes: bool = True, strength: float = 1.0) -> A.Compose:
    transforms = geometric_transforms(strength) + photometric_transforms(strength)
    if with_boxes:
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format="yolo", label_fields=["class_labels"], min_visibility=0.4, clip=True
            ),
        )
    return A.Compose(transforms)


def read_yolo_labels(path) -> tuple[list[list[float]], list[int]]:
    boxes, labels = [], []
    for line in open(path, encoding="utf-8").read().splitlines():
        if line.strip():
            c, *b = line.split()
            labels.append(int(c))
            boxes.append([float(v) for v in b])
    return boxes, labels


def draw_yolo(img: np.ndarray, boxes, color=(0, 255, 0)) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for cx, cy, bw, bh in boxes:
        x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
    return out


def main() -> None:
    from vision.common import load_config, resolve

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--subset", default="train")
    args = ap.parse_args()
    cfg = load_config()
    root = resolve(cfg, "yolo_root")
    out_dir = resolve(cfg, "runs") / "augment_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted((root / "images" / args.subset).glob("*.jpg"))
    rng = random.Random(cfg["seed"])
    # ưu tiên ô có nhiều tổn thương để dễ nhìn box
    imgs = [p for p in imgs if (root / "labels" / args.subset / f"{p.stem}.txt").stat().st_size]
    aug = phone_augment(with_boxes=True)
    for p in rng.sample(imgs, min(args.n, len(imgs))):
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        boxes, labels = read_yolo_labels(root / "labels" / args.subset / f"{p.stem}.txt")
        r = aug(image=img, bboxes=boxes, class_labels=labels)
        pair = np.hstack([draw_yolo(img, boxes), draw_yolo(r["image"], r["bboxes"])])
        cv2.imwrite(str(out_dir / f"{p.stem}.jpg"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
        print(f"{p.stem}: {len(boxes)} box -> {len(r['bboxes'])} box sau tăng cường")
    print(f"Đã lưu {out_dir}")


if __name__ == "__main__":
    main()
