"""Chọn khung quanh mặt (face_margin) và mức phóng ảnh nhỏ (max_upscale) cho M1, M2 trên VAL.

Giả lập mặt ở xa: ảnh ACNE04 thu còn 60% / 45% khung, MediaPipe TỰ tìm mặt trên ảnh giả lập (không
dùng vị trí đã biết). Giả lập ảnh nhỏ: cạnh dài 1280 px, JPEG 90. Đây không phải selfie thật.

Quy tắc (đặt trước khi chạy):
- M2: QWK ảnh gốc giảm không quá 0,01, rồi lấy QWK trung bình của hai mức mặt xa cao nhất.
- M1: MAE ảnh gốc tăng không quá 0,2, rồi lấy MAE trung bình 4 điều kiện thấp nhất.
- Không cải thiện thì để 0 (tắt). Ban đầu quy định dùng chung một face_margin (1,6). Sau khi train
  lại M2 thì 1,6 làm QWK ảnh gốc của M2 giảm 0,012, quá mức cho phép, nên M2 chọn riêng: 1,8.

Chạy: python -m vision.eval_face_window --part m2   (hoặc m1)  ->  runs/face_window/<part>.json
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from vision.common import load_config, resolve, save_json
from vision.eval_robust import put_far
from vision.face_window import face_window, open_like_server

LONG_SIDE = 2048
MARGINS = (0.0, 1.4, 1.6, 1.8, 2.0)
UPSCALES = (1.0, 1.5, 2.0)


def _open(path) -> np.ndarray:
    return np.asarray(open_like_server(path))


def _small(a: np.ndarray, side: int = 1280) -> np.ndarray:
    im = Image.fromarray(a)
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return np.asarray(Image.open(buf).convert("RGB"))


CONDITIONS = {
    "goc": lambda a: a,
    "xa_60": lambda a: put_far(a, 0.6),
    "xa_45": lambda a: put_far(a, 0.45),
    "nho_1280": _small,
}


def landmarks(a: np.ndarray):
    """Giống service: tìm mặt trên bản thu nhỏ 1280 px."""
    from tracking.landmarks import detect_landmarks

    s = min(1.0, 1280 / max(a.shape[:2]))
    b = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else a
    lm = detect_landmarks(np.ascontiguousarray(b[:, :, ::-1]))
    return None if lm is None else lm / s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["m1", "m2"], required=True)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--margins", nargs="+", type=float, default=list(MARGINS))
    ap.add_argument("--upscales", nargs="+", type=float, default=list(UPSCALES))
    ap.add_argument("--n", type=int, help="M1: chỉ dùng N ảnh val có nhãn")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config()
    df = pd.read_csv(resolve(cfg, "metadata"))
    df = df[df["subset"] == "val"].reset_index(drop=True)
    if args.part == "m1":
        df = df[df["n_boxes_v2"].notna()].reset_index(drop=True)
        if args.n:
            df = df.sample(min(args.n, len(df)), random_state=cfg["seed"]).reset_index(drop=True)
    with ThreadPoolExecutor(6) as ex:
        images = list(ex.map(lambda n: _open(resolve(cfg, "images") / n), df["file_name"]))
    out = {}
    if args.part == "m2":
        from vision.service import VisionService
        from vision.train_m2 import metrics

        path = resolve(cfg, "models") / "m2_grade_convnext_t.pth"
        run, size = VisionService._classifier(path), cfg["m2"]["img_size"]
        y = df["level"].to_numpy()
    else:
        from ultralytics import YOLO

        from vision.m1_infer import detect_lesions

        d = resolve(cfg, "models")
        det = YOLO(str(d / "m1_lesion_yolo11s.pt"))
        base = {**cfg["m1"], **json.loads((d / "m1_postprocess.json").read_text("utf-8"))}
        gt = df["n_boxes_v2"].to_numpy()
    for cond in args.conditions:
        shown = [CONDITIONS[cond](a) for a in images]
        faces = [landmarks(a) for a in shown]
        done: dict = {}
        for margin in args.margins:
            wins = [
                face_window(lm, a.shape[1], a.shape[0], margin)
                for a, lm in zip(shown, faces, strict=True)
            ]
            crops = [
                Image.fromarray(a[y0:y1, x0:x1])
                for a, (x0, y0, x1, y1) in zip(shown, wins, strict=True)
            ]
            info = {"face_found": sum(lm is not None for lm in faces), "n": len(shown)}
            if args.part == "m2":
                x = [VisionService.m2_input(c, size) for c in crops]
                z = np.concatenate([run(np.concatenate(x[i : i + 8])) for i in range(0, len(x), 8)])
                z = z.reshape(len(x), 2, 4).mean(1)
                p = np.exp(z - z.max(1, keepdims=True))
                m = metrics(p / p.sum(1, keepdims=True), y)
                out[f"{cond}|{margin}"] = {
                    **info,
                    **{k: round(m[k], 4) for k in ("accuracy", "qwk")},
                    "pred": z.argmax(1).tolist(),
                }
                print(
                    cond, margin, {k: v for k, v in out[f"{cond}|{margin}"].items() if k != "pred"}
                )
                continue
            for up in args.upscales:
                n = []
                for i, (c, w) in enumerate(zip(crops, wins, strict=True)):
                    s = min(up, LONG_SIDE / max(c.size))
                    key = (i, w, round(s, 4))  # cùng khung, cùng hệ số thì không chạy lại
                    if key not in done:
                        done[key] = detect_lesions(det, c, {**base, "max_upscale": up}).count
                    n.append(done[key])
                e = np.array(n) - gt
                out[f"{cond}|{margin}|{up}"] = {
                    **info,
                    "mae": round(float(np.abs(e).mean()), 3),
                    "bias": round(float(e.mean()), 3),
                    "counts": n,
                }
                r = {k: v for k, v in out[f"{cond}|{margin}|{up}"].items() if k != "counts"}
                print(cond, margin, up, r, flush=True)
    save_json(out, resolve(cfg, "runs") / "face_window" / f"{args.part}{args.tag}.json")


if __name__ == "__main__":
    main()
