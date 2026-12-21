"""TH9 - Đo thời gian VisionService.predict trên ảnh test: PyTorch và ONNX.

Chạy: python -m vision.benchmark --n 20    -> runs/service_timing.json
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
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
