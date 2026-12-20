"""Huấn luyện M1 - phát hiện tổn thương mụn (YOLO11, ảnh cắt ô 640x640).

Chạy: uv run python -m vision.train_m1
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # không để ultralytics tự cài gói

import argparse
import shutil

from ultralytics import YOLO

from vision.augment import photometric_transforms
from vision.common import load_config, resolve, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, help="ghi đè số epoch (chạy thử)")
    ap.add_argument("--fraction", type=float, default=1.0, help="tỉ lệ dữ liệu train dùng")
    ap.add_argument("--name", default="m1")
    ap.add_argument("--weights", help="khởi tạo từ checkpoint có sẵn (fine-tune lần chạy mới)")
    ap.add_argument("--model", help="cấu hình khác để so sánh (TH5), vd yolov8s-p2.yaml")
    ap.add_argument("--pretrained", help="trọng số nạp vào --model, vd yolov8s.pt")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="chạy tiếp lần train bị ngắt từ runs/<name>/weights/last.pt",
    )
    args = ap.parse_args()
    cfg = load_config()
    m1 = cfg["m1"]
    seed_everything(cfg["seed"])
    data = resolve(cfg, "yolo_root") / "data.yaml"
    models_dir = resolve(cfg, "models")
    models_dir.mkdir(parents=True, exist_ok=True)
    init = args.weights or (
        str(models_dir / m1["model"]) if (models_dir / m1["model"]).exists() else m1["model"]
    )
    if args.resume:
        last = resolve(cfg, "runs") / args.name / "weights" / "last.pt"
        model = YOLO(str(last))
        model.train(resume=True)  # giữ nguyên số epoch, lịch learning rate, optimizer
        _export_best(model, args, models_dir)
        return
    if args.model:
        model = YOLO(args.model)
        if args.pretrained:
            model.load(args.pretrained)  # chuyển các lớp khớp tên/kích thước
    else:
        model = YOLO(init)
    epochs = args.epochs or m1["epochs"]
    model.train(
        data=str(data),
        epochs=epochs,
        fraction=args.fraction,
        imgsz=m1["imgsz"],
        batch=m1["batch"],
        patience=m1["patience"],
        workers=m1["workers"],
        project=str(resolve(cfg, "runs")),
        name=args.name,
        exist_ok=True,
        seed=cfg["seed"],
        deterministic=False,
        # tăng cường cho ảnh điện thoại: sáng/tối, màu, xoay nhẹ, tỉ lệ
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=10.0,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=min(10, max(1, epochs // 4)),
        plots=True,
        augmentations=photometric_transforms(),  # TH3: mô phỏng ảnh điện thoại
    )
    _export_best(model, args, models_dir)


def _export_best(model, args, models_dir) -> None:
    best = model.trainer.save_dir / "weights" / "best.pt"
    if args.name == "m1":
        shutil.copy(best, models_dir / "m1_lesion_yolo11s.pt")
        print(f"Đã lưu trọng số tốt nhất: {models_dir / 'm1_lesion_yolo11s.pt'}")
    else:
        print(f"Chạy thử, trọng số ở {best}")


if __name__ == "__main__":
    main()
