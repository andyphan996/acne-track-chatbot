"""TH9 - Đo thời gian VisionService.predict trên ảnh test: PyTorch và ONNX.

Chạy: python -m vision.benchmark --n 20    -> runs/service_timing.json
      python -m vision.benchmark --chain   -> runs/chain_timing.json
        (cả chuỗi M1 + M2 + M3 như máy chủ, ảnh ĐẦU TIÊN sau khi khởi động, có và không chạy nóng)
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import pandas as pd

from vision.common import load_config, resolve, save_json
from vision.service import VisionService


def first_image(warm: str) -> dict:
    """Chạy trong tiến trình mới: nạp mô hình như máy chủ, rồi đo ảnh đầu tiên và các ảnh sau.

    warm: cold = không chạy nóng; blank = Vision.warm_up của backend (ảnh trống);
    full = thêm VisionService.warm_up (cả bộ phân loại nốt).
    """
    from PIL import Image

    from backend import services

    cfg = load_config()
    names = pd.read_csv(resolve(cfg, "metadata")).query("subset == 'val'")
    # ảnh val nhiều tổn thương nhất: chỗ dễ chậm nhất ở lượt đầu
    name = names.sort_values("n_boxes_v2", ascending=False)["file_name"].iloc[0]
    im = Image.open(resolve(cfg, "images") / name).convert("RGB")
    im.thumbnail((2048, 2048))  # máy chủ thu ảnh về cỡ này trước khi phân tích
    rgb = np.asarray(im)
    t = [time.perf_counter()]
    vision = services.Vision()
    if warm != "cold":
        vision.warm_up()
    if warm == "full":
        vision.m12.warm_up()
    t.append(time.perf_counter())
    for _ in range(3):
        vision.predict(rgb)
        t.append(time.perf_counter())
    d = np.diff(t).round(2).tolist()
    return {"startup_s": d[0], "first_s": d[1], "next_s": d[2:], "modules": vision.status()}


def chain(repeats: int = 2) -> None:
    import subprocess
    import sys

    out = {"note": "ảnh val nhiều tổn thương nhất; mỗi dòng là một tiến trình mới; ONNX trên CPU"}
    for tag in ("cold", "blank", "full"):
        rows = []
        for _ in range(repeats):
            r = subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "vision.benchmark", "--first", tag],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
            print(tag, rows[-1], flush=True)
        out[tag] = rows
    save_json(out, resolve(load_config(), "runs") / "chain_timing.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--chain", action="store_true", help="đo cả chuỗi, ảnh đầu tiên")
    ap.add_argument("--first", choices=["cold", "blank", "full"], help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.first:
        print(json.dumps(first_image(args.first), ensure_ascii=False))
        return
    if args.chain:
        return chain()
    import onnxruntime as ort
    import torch

    cfg = load_config()
    meta = pd.read_csv(resolve(cfg, "metadata"))
    test = meta[meta["subset"] == "test"].sample(args.n, random_state=cfg["seed"])
    paths = [resolve(cfg, "images") / n for n in test["file_name"]]
    report = {
        "n_images": args.n,
        "torch_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cpu": platform.processor(),
        "onnx_providers": ort.get_available_providers(),
    }
    for mode, prefer_onnx in (("pytorch", False), ("onnx", True)):
        svc = VisionService(prefer_onnx=prefer_onnx)
        svc.predict(paths[0])  # làm nóng, không tính
        t = []
        for p in paths:
            t0 = time.perf_counter()
            svc.predict(p)
            t.append(time.perf_counter() - t0)
        report[mode] = {
            "median_s": round(float(np.median(t)), 2),
            "mean_s": round(float(np.mean(t)), 2),
            "max_s": round(float(np.max(t)), 2),
        }
    save_json(report, resolve(cfg, "runs") / "service_timing.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
