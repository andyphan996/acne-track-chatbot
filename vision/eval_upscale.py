"""TH-W3: chọn trần cạnh dài và ngưỡng tin cậy của M1 cho ảnh NHỎ, trên VAL.

Máy chủ (backend/app.py: fit_size) đã phóng ảnh dưới 1024 px lên 1024 px. M1 phóng tiếp tối đa 2 lần
nữa, nên ảnh gốc 400 px thành 2048 px (5,12 lần): không thêm chi tiết, chỉ thêm thời gian.

Giả lập: ảnh val ACNE04 có nhãn đếm, thu còn cạnh dài 400 / 600 / 800 / 1024 px, nén JPEG 90, rồi đi
đúng đường máy chủ (phóng lên 1024, tìm mặt, cắt khung, đếm).

Vòng 1 giữ nguyên ngưỡng tin cậy: không trần nào đạt (1280 px làm MAE trung bình tăng từ 7,90 lên
8,60, vì ảnh nhỏ bị đếm thiếu). Vòng 2 (file này) chọn trần CÙNG ngưỡng tin cậy riêng cho ảnh nhỏ.

Quy tắc (đặt trước khi chạy vòng 2), so với cách cũ (trần 2048, ngưỡng chung):
1. MAE trung bình 4 cỡ ảnh tăng không quá 0,2 và không cỡ nào tăng quá 0,5;
2. F1 của hộp (so với nhãn Acne04-v2, trung bình 4 cỡ) giảm không quá 0,01.
Lấy trần nhỏ nhất đạt cả hai; trong trần đó lấy ngưỡng có MAE trung bình thấp nhất.
Ảnh có cạnh dài trên 1024 px giữ nguyên cách cũ.

Chạy: python -m vision.eval_upscale --sides 400 600   (mỗi cỡ ghi runs/upscale/raw_<cỡ>.json)
      python -m vision.eval_upscale --sides 800 1024
      python -m vision.eval_upscale --pick            ->  runs/upscale/upscale_eval.json
      python -m vision.eval_upscale --time 12         ->  runs/upscale/upscale_time.json (ONNX, CPU)
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import argparse
import io
import json
import time

import numpy as np
import pandas as pd
from PIL import Image

from vision.common import load_config, resolve, save_json
from vision.face_window import crop_to_face, find_landmarks, fit_like_server, open_like_server
from vision.m1_infer import detect_raw, upscaled_size
from vision.tiling import nms, tile_grid

SIDES = (400, 600, 800, 1024)
CAPS = (1024, 1280, 1536, 2048)
CONFS = tuple(round(0.05 + 0.01 * i, 2) for i in range(11))  # 0,05 .. 0,15
MEAN_TOLERANCE, SIDE_TOLERANCE, F1_TOLERANCE = 0.2, 0.5, 0.01


def shrink(im: Image.Image, side: int) -> Image.Image:
    im = im.copy()
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return fit_like_server(Image.open(buf).convert("RGB"))


def box_hits(pred: np.ndarray, truth: np.ndarray) -> int:
    """Số cặp (hộp máy, nhãn) có tâm hộp máy nằm trong nhãn nới 1,5 lần; mỗi nhãn dùng một lần."""
    if not len(pred) or not len(truth):
        return 0
    c = (pred[:, :2] + pred[:, 2:]) / 2
    mid, half = (truth[:, :2] + truth[:, 2:]) / 2, (truth[:, 2:] - truth[:, :2]) * 0.75
    ok = (np.abs(c[:, None] - mid[None]) <= half[None]).all(-1)
    used, hits = np.zeros(len(truth), dtype=bool), 0
    for row in ok:  # hộp đã xếp theo điểm giảm dần
        free = np.flatnonzero(row & ~used)
        if len(free):
            used[free[0]] = True
            hits += 1
    return hits


def pick(rows: dict[tuple[int, float], dict], base: dict) -> tuple[int, float]:
    """rows[(trần, ngưỡng)] = {"mae": {cỡ: MAE}, "f1": trung bình}. Cách cũ luôn đạt."""

    def ok(r: dict) -> bool:
        d = [r["mae"][s] - base["mae"][s] for s in base["mae"]]
        return (
            np.mean(d) <= MEAN_TOLERANCE
            and max(d) <= SIDE_TOLERANCE
            and r["f1"] >= base["f1"] - F1_TOLERANCE
        )

    good = [k for k, r in rows.items() if ok(r)]
    return min(good, key=lambda k: (k[0], np.mean(list(rows[k]["mae"].values()))))


def measure_time(cfg: dict, names: list[str], out) -> None:
    """Thời gian VisionService.predict trên ảnh gốc 400 px, cách cũ và cách mới, chạy xen kẽ."""
    from vision.service import VisionService

    svc = VisionService()
    svc.warm_up()
    ways = {"cu": {**svc.m1_cfg, "small_image_side": 0}, "moi": svc.m1_cfg}
    images = [shrink(open_like_server(resolve(cfg, "images") / n), 400) for n in names]
    rows = {w: [] for w in ways}
    for im in images:
        for way, svc.m1_cfg in ways.items():
            t0 = time.perf_counter()
            svc.predict(im)
            rows[way].append(time.perf_counter() - t0)
    report = {"n_images": len(names), "note": "ảnh gốc 400 px, máy chủ phóng lên 1024; ONNX, CPU"}
    report |= {
        w: {"median_s": round(float(np.median(r)), 2), "max_s": round(max(r), 2)}
        for w, r in rows.items()
    }
    print(report)
    save_json(report, out / "upscale_time.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sides", nargs="+", type=int, default=[])
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--time", type=int, help="đo thời gian trên N ảnh val")
    args = ap.parse_args()
    cfg = load_config()
    d, out = resolve(cfg, "models"), resolve(cfg, "runs") / "upscale"
    out.mkdir(parents=True, exist_ok=True)
    m1 = {**cfg["m1"], **json.loads((d / "m1_postprocess.json").read_text("utf-8"))}
    df = pd.read_csv(resolve(cfg, "metadata"))
    df = df[(df["subset"] == "val") & df["n_boxes_v2"].notna()].reset_index(drop=True)
    if args.time:
        measure_time(cfg, df["file_name"].sample(args.time, random_state=cfg["seed"]).tolist(), out)
    if args.sides:
        from ultralytics import YOLO

        model = YOLO(str(d / "m1_lesion_yolo11s.pt"))
        raw = {s: [] for s in args.sides}
        for r in df.itertuples():
            im = open_like_server(resolve(cfg, "images") / r.file_name)
            for side in args.sides:
                small = shrink(im, side)
                lm = find_landmarks(np.asarray(small))
                face, (dx, dy) = crop_to_face(small, lm, cfg["face_margin"]["m1"])
                row = {"scale": small.width / r.width, "caps": {}}
                for cap in CAPS:
                    c = {**m1, "upscale_side": cap}
                    res = detect_raw(model, face, c, conf=min(CONFS))
                    keep = nms(res.boxes, res.scores, m1["iou_merge"])
                    w, h = upscaled_size(face.size, c)
                    row["caps"][cap] = {
                        "boxes": (res.boxes[keep] + [dx, dy, dx, dy]).round(2).tolist(),
                        "scores": res.scores[keep].tolist(),
                        "tiles": len(tile_grid(w, h, m1["tile"], m1["overlap"])),
                    }
                raw[side].append(row)
        for side, rows in raw.items():
            save_json(rows, out / f"raw_{side}.json")
        print("xong", args.sides)
    if not args.pick:
        return
    raw = {s: json.loads((out / f"raw_{s}.json").read_text("utf-8")) for s in SIDES}
    gt = df["n_boxes_v2"].to_numpy()
    truth = [np.array(json.loads(b), dtype=float).reshape(-1, 4) for b in df["boxes_v2"]]
    rows = {}
    for cap in CAPS:
        for conf in CONFS:
            r = {"mae": {}, "bias": {}, "f1_by_side": {}, "tiles": {}}
            for s in SIDES:
                n, hits = [], 0
                for item, t in zip(raw[s], truth, strict=True):
                    c = item["caps"][str(cap)]
                    keep = np.array(c["scores"]) >= conf
                    b = np.array(c["boxes"]).reshape(-1, 4)[keep]
                    n.append(len(b))
                    hits += box_hits(b, t * item["scale"])
                r["mae"][s] = float(np.abs(np.array(n) - gt).mean())
                r["bias"][s] = float((np.array(n) - gt).mean())
                r["f1_by_side"][s] = 2 * hits / (sum(n) + sum(len(t) for t in truth))
                r["tiles"][s] = float(np.mean([x["caps"][str(cap)]["tiles"] for x in raw[s]]))
            r["f1"] = float(np.mean(list(r["f1_by_side"].values())))
            r["mae_mean"] = float(np.mean(list(r["mae"].values())))
            rows[cap, conf] = r
    base = rows[max(CAPS), m1["conf"]]
    best = pick(rows, base)
    for cap in CAPS:
        k = min((k for k in rows if k[0] == cap), key=lambda k: rows[k]["mae_mean"])
        print(cap, "MAE thấp nhất ở ngưỡng", k[1], round(rows[k]["mae_mean"], 3), end=" ")
        tiles = np.mean(list(rows[k]["tiles"].values()))
        print("F1", round(rows[k]["f1"], 4), "ô", round(tiles, 1))
    print("cách cũ:", round(base["mae_mean"], 3), "F1", round(base["f1"], 4), "-> chọn", best)
    save_json(
        {
            "rule": __doc__.split("Quy tắc")[1].split("Chạy:")[0].strip(),
            "n_images": len(df),
            "current": {"cap": max(CAPS), "conf": m1["conf"], **base},
            "chosen": {"cap": best[0], "conf": best[1], **rows[best]},
            "val": {f"{c}|{t}": r for (c, t), r in rows.items()},
        },
        out / "upscale_eval.json",
    )


if __name__ == "__main__":
    main()
