"""Số tổn thương mỗi ảnh theo đúng đường dịch vụ dùng: tổng số M1 thấy và số đang hoạt động.

"Đang hoạt động" = bỏ đốm thâm sau mụn, đúng bằng sum(counts_by_type) mà người dùng thấy. Ghi
runs/service_counts_{train,val,test}.csv cho vision.fuse_grade.

Kèm runs/service_counts.json: dấu của mô hình và cấu hình đã dùng, vision.fuse_grade so lại.

M1 học trên chính tập train nên số đếm ở train có thể đẹp hơn thật; vision.fuse_grade đo độ lệch đó.

Chạy: python -m vision.service_counts   (hoặc --subsets val test)
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from vision.common import load_config, resolve, save_json
from vision.face_window import (
    SERVER_LONG_SIDE,
    SERVER_UPSCALE_SIDE,
    find_landmarks,
    read_ahead,
)
from vision.lesion_types import DARK_SPOT


def count_stamp(cfg: dict) -> dict:
    """Dấu của thứ tạo ra số đếm: đổi M1, bộ phân loại loại hoặc ngưỡng thì phải đếm lại."""
    d = resolve(cfg, "models")
    names = ("m1_lesion_yolo11s.pt", "lesion_type_convnext_t.pth", "m1_postprocess.json")
    if missing := [n for n in names if not (d / n).exists()]:  # gói Kaggle chỉ có bản .onnx
        raise SystemExit(f"Thiếu {', '.join(missing)} trong {d}: cần trọng số PyTorch để đếm lại")
    keys = ("nodule_min_prob", "dark_min_prob")
    stamp = {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in names}
    stamp |= {"m1": cfg["m1"], "types": {k: cfg["types"][k] for k in keys}}
    stamp["face_margin"] = cfg["face_margin"]["m1"]
    stamp["server_sides"] = [SERVER_UPSCALE_SIDE, SERVER_LONG_SIDE]
    return stamp


def main() -> None:
    from vision.service import VisionService

    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    cfg = load_config()
    stamp = count_stamp(cfg)
    svc = VisionService(prefer_onnx=False)
    if svc.types_run is None:
        raise SystemExit("Thiếu lesion_type_convnext_t: không tách được đốm thâm")
    meta = pd.read_csv(resolve(cfg, "metadata"))
    log = resolve(cfg, "runs") / "service_counts.json"
    made = json.loads(log.read_text("utf-8")) if log.exists() else {}
    for subset in args.subsets:
        df = meta[meta["subset"] == subset][["file_name", "level", "n_boxes_v2"]].copy()
        total, active = [], []
        for im in read_ahead([resolve(cfg, "images") / n for n in df["file_name"]]):
            kinds = svc.find_lesions(im, find_landmarks(np.asarray(im)))[2]
            total.append(len(kinds))
            active.append(sum(k != DARK_SPOT for k in kinds))
        df["total_count"], df["active_count"] = total, active
        df.to_csv(resolve(cfg, "runs") / f"service_counts_{subset}.csv", index=False)
        made[subset] = stamp
        save_json(made, log)
        print(subset, len(df), "ảnh, trung bình", np.mean(total), np.mean(active), flush=True)


if __name__ == "__main__":
    main()
