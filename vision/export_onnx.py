"""TH9 - Xuất M1, M2 sang ONNX và kiểm tra khớp với bản PyTorch.

- M1: ultralytics export -> models/m1_lesion_yolo11s.onnx; so số đếm tổn thương trên ảnh test.
- M2: torch.onnx.export -> models/m2_grade_convnext_t.onnx; sai lệch xác suất phải < 0,01.

Chạy: python -m vision.export_onnx
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # không để ultralytics tự cài gói

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from ultralytics import YOLO

from vision.common import load_config, resolve, save_json
from vision.m1_infer import detect_lesions


def main() -> None:
    cfg = load_config()
    d = resolve(cfg, "models")
    meta = pd.read_csv(resolve(cfg, "metadata"))
    test_imgs = meta[meta["subset"] == "test"].sample(10, random_state=cfg["seed"])["file_name"]
    img_dir = resolve(cfg, "images")
    report = {}

    # ---------- M1 ----------
    pt = YOLO(str(d / "m1_lesion_yolo11s.pt"))
    out = pt.export(format="onnx", imgsz=cfg["m1"]["imgsz"], dynamic=True, simplify=True)
    if Path(out).resolve() != (d / "m1_lesion_yolo11s.onnx").resolve():
        shutil.move(out, d / "m1_lesion_yolo11s.onnx")
    onnx_m1 = YOLO(str(d / "m1_lesion_yolo11s.onnx"), task="detect")
    diffs = []
    for n in test_imgs:
        c_pt = detect_lesions(pt, img_dir / n, cfg["m1"]).count
        c_onnx = detect_lesions(onnx_m1, img_dir / n, cfg["m1"]).count
        diffs.append(abs(c_pt - c_onnx))
    report["m1_count_abs_diff"] = {"mean": float(np.mean(diffs)), "max": int(np.max(diffs))}

    # ---------- M2 ----------
    ckpt = torch.load(d / "m2_grade_convnext_t.pth", map_location="cpu")
    model = timm.create_model(ckpt["model"], pretrained=False, num_classes=4)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    size = ckpt["img_size"]
    dummy = torch.randn(2, 3, size, size)
    torch.onnx.export(
        model,
        dummy,
        d / "m2_grade_convnext_t.onnx",
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    from vision.service import VisionService

    sess = ort.InferenceSession(
        str(d / "m2_grade_convnext_t.onnx"), providers=["CPUExecutionProvider"]
    )
    svc = VisionService.__new__(VisionService)  # chỉ dùng hàm tiền xử lý
    svc.img_size = size
    max_diff = 0.0
    for n in test_imgs:
        x = svc._m2_input(Image.open(img_dir / n).convert("RGB"))
        with torch.no_grad():
            p_pt = torch.softmax(model(torch.from_numpy(x.copy())).sum(0) / 2, 0).numpy()
        z = sess.run(None, {"image": x})[0].sum(0) / 2
        p_onnx = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        max_diff = max(max_diff, float(np.abs(p_pt - p_onnx).max()))
    report["m2_prob_max_abs_diff"] = max_diff
    report["m2_ok"] = max_diff < 0.01
    print(json.dumps(report, indent=2))
    save_json(report, resolve(cfg, "runs") / "onnx_parity.json")


if __name__ == "__main__":
    main()
