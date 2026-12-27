"""Xác suất M2 theo đúng đường dịch vụ dùng (tìm mặt, cắt khung face_margin.m2).

- val, test: trọng số đang triển khai -> runs/m2/m2_{val,test}_service_probs.csv
- train: mỗi ảnh do mô hình KHÔNG học ảnh đó dự đoán (5 mô hình phụ, vision.train_m2 --fold k)
  -> runs/m2/m2_train_service_probs.csv. vision.fuse_grade fit bản kết hợp trên tập này, không
  fit trên val nữa.

Kèm runs/m2/m2_service_eval.json. Chạy lại khi đổi trọng số M2, khung mặt hoặc cỡ ảnh của máy chủ.
Khác m2_{val,test}_probs.csv của vision.train_m2 (cả ảnh, dùng để kiểm tra lặp lại TH10).

Chạy: python -m vision.m2_service_probs   (hoặc --subsets train)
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
    crop_to_face,
    find_landmarks,
    read_ahead,
)
from vision.service import VisionService


def fold_marks(cfg: dict) -> list[dict]:
    """Dấu của 5 mô hình phụ (vision.train_m2 --fold), {} nếu chưa train xong."""
    files = [
        resolve(cfg, "runs") / "m2_oof" / str(k) / "fold.json"
        for k in range(cfg["m2"]["oof_folds"])
    ]
    return [json.loads(f.read_text("utf-8")) if f.exists() else {} for f in files]


def m2_stamp(cfg: dict) -> dict:
    """Dấu của thứ tạo ra xác suất M2; vision.fuse_grade so lại để không fit trên xác suất cũ."""
    pth = resolve(cfg, "models") / "m2_grade_convnext_t.pth"
    sha = hashlib.sha256(pth.read_bytes()).hexdigest()
    return {
        "weights_sha256": sha,
        "fold_weights_sha256": [m.get("weights_sha256") for m in fold_marks(cfg)],
        "face_margin": cfg["face_margin"]["m2"],
        "server_sides": [SERVER_UPSCALE_SIDE, SERVER_LONG_SIDE],
        "seed": cfg["seed"],
        "oof_folds": cfg["m2"]["oof_folds"],
    }


def service_probs(run, names: list[str], cfg: dict) -> tuple[np.ndarray, int]:
    """(xác suất (n, 4), số ảnh đã cắt khung) của các ảnh ACNE04."""
    size, margin = cfg["m2"]["img_size"], cfg["face_margin"]["m2"]
    rows, cropped = [], 0
    for im in read_ahead([resolve(cfg, "images") / n for n in names]):
        face, _ = crop_to_face(im, find_landmarks(np.asarray(im)), margin)
        cropped += face is not im
        z = run(VisionService.m2_input(face, size)).sum(0) / 2
        e = np.exp(z - z.max())
        rows.append(e / e.sum())
    return np.array(rows), cropped


def main() -> None:
    from vision.train_m2 import fold_ids, fold_record, metrics

    ap = argparse.ArgumentParser()
    names = ["train", "val", "test"]
    ap.add_argument("--subsets", nargs="+", default=names, choices=names)
    args = ap.parse_args()
    cfg = load_config()
    meta = pd.read_csv(resolve(cfg, "metadata"))
    out_dir = resolve(cfg, "runs") / "m2"
    stamp, old = m2_stamp(cfg), out_dir / "m2_service_eval.json"
    report = json.loads(old.read_text("utf-8")) if old.exists() else {}
    if report.get("stamp") != stamp:  # trọng số hoặc khung mặt đã đổi: bỏ kết quả của tập kia
        report = {"stamp": stamp}
    for subset in args.subsets:
        df = meta[meta["subset"] == subset][["file_name", "level"]].reset_index(drop=True)
        if subset == "train":
            folds = cfg["m2"]["oof_folds"]
            part = fold_ids(df["level"], folds, cfg["seed"])
            weights = [resolve(cfg, "runs") / "m2_oof" / str(k) for k in range(folds)]
            for k, (folder, made) in enumerate(zip(weights, fold_marks(cfg), strict=True)):
                want = fold_record(cfg, cfg["seed"], k, df["file_name"], part)
                pth = folder / "m2_grade_convnext_t.pth"
                sha = hashlib.sha256(pth.read_bytes()).hexdigest() if made else None
                if made != {**want, "weights_sha256": sha}:
                    raise SystemExit(
                        f"{folder} thiếu hoặc train theo cách chia / công thức khác config.yaml: "
                        f"python -m vision.train_m2 --fold {k}"
                    )
        else:
            part, weights = np.zeros(len(df), dtype=int), [resolve(cfg, "models")]
        p, cropped = np.zeros((len(df), 4)), 0
        for k, folder in enumerate(weights):
            run, held = VisionService._classifier(folder / "m2_grade_convnext_t.pth"), part == k
            p[held], n = service_probs(run, df.loc[held, "file_name"].tolist(), cfg)
            cropped += n
        df[[f"p{k}" for k in range(4)]] = p
        df.to_csv(out_dir / f"m2_{subset}_service_probs.csv", index=False)
        report[subset] = {"n": len(df), "cropped": cropped, **metrics(p, df["level"].to_numpy())}
        print(subset, report[subset], flush=True)
    save_json(report, out_dir / "m2_service_eval.json")


if __name__ == "__main__":
    main()
