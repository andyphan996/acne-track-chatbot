"""Xác suất M2 theo đúng đường dịch vụ dùng (tìm mặt, cắt khung face_margin.m2) cho val và test.

Ghi runs/m2/m2_{val,test}_service_probs.csv để vision.fuse_grade fit và đánh giá trên đúng thứ
người dùng nhận được, và runs/m2/m2_service_eval.json. Chạy lại khi đổi trọng số M2 hoặc khung mặt.

Khác m2_{val,test}_probs.csv của vision.train_m2 (cả ảnh, dùng để kiểm tra lặp lại TH10).

Chạy: python -m vision.m2_service_probs
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from vision.common import load_config, resolve, save_json
from vision.face_window import crop_to_face, find_landmarks, open_like_server


def m2_stamp(cfg: dict) -> dict:
    """Dấu của thứ tạo ra xác suất M2; vision.fuse_grade so lại để không fit trên xác suất cũ."""
    pth = resolve(cfg, "models") / "m2_grade_convnext_t.pth"
    sha = hashlib.sha256(pth.read_bytes()).hexdigest()
    return {"weights_sha256": sha, "face_margin": cfg["face_margin"]["m2"]}


def main() -> None:
    from vision.service import VisionService
    from vision.train_m2 import metrics

    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["val", "test"], choices=["val", "test"])
    args = ap.parse_args()
    cfg = load_config()
    run = VisionService._classifier(resolve(cfg, "models") / "m2_grade_convnext_t.pth")
    size, margin = cfg["m2"]["img_size"], cfg["face_margin"]["m2"]
    meta = pd.read_csv(resolve(cfg, "metadata"))
    out_dir = resolve(cfg, "runs") / "m2"
    stamp, old = m2_stamp(cfg), out_dir / "m2_service_eval.json"
    report = json.loads(old.read_text("utf-8")) if old.exists() else {}
    if report.get("stamp") != stamp:  # trọng số hoặc khung mặt đã đổi: bỏ kết quả của tập kia
        report = {"stamp": stamp}
    for subset in args.subsets:
        df = meta[meta["subset"] == subset][["file_name", "level"]].reset_index(drop=True)
        rows, cropped = [], 0
        for name in df["file_name"]:
            im = open_like_server(resolve(cfg, "images") / name)
            face, _ = crop_to_face(im, find_landmarks(np.asarray(im)), margin)
            cropped += face is not im
            z = run(VisionService.m2_input(face, size)).sum(0) / 2
            e = np.exp(z - z.max())
            rows.append(e / e.sum())
        p = np.array(rows)
        df[[f"p{k}" for k in range(4)]] = p
        df.to_csv(out_dir / f"m2_{subset}_service_probs.csv", index=False)
        report[subset] = {"n": len(df), "cropped": cropped, **metrics(p, df["level"].to_numpy())}
        print(subset, report[subset], flush=True)
    save_json(report, out_dir / "m2_service_eval.json")


if __name__ == "__main__":
    main()
