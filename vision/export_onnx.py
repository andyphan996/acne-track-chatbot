"""TH9 - Xuất M1, M2 sang ONNX và kiểm tra khớp với bản PyTorch.

- M1: ultralytics export -> models/m1_lesion_yolo11s.onnx; so số đếm tổn thương trên ảnh test.
- M2 và bộ phân loại loại tổn thương: torch.onnx.export; sai lệch xác suất phải < 0,01.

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
from vision.lesion_types import crop_lesion, to_batch
from vision.m1_infer import detect_lesions
from vision.service import VisionService


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def export_classifier(pth: Path, batches: list[np.ndarray]) -> float:
    """Xuất <pth> sang .onnx cạnh nó, trả về sai lệch xác suất lớn nhất so với PyTorch."""
    import onnxruntime as ort

    ckpt = torch.load(pth, map_location="cpu")
    n = ckpt["state_dict"]["head.fc.weight"].shape[0]
    model = timm.create_model(ckpt["model"], pretrained=False, num_classes=n)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    out = pth.with_suffix(".onnx")
    torch.onnx.export(
        model,
        torch.randn(2, *batches[0].shape[1:]),
        out,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    worst = 0.0
    for x in batches:
        with torch.no_grad():
            a = model(torch.from_numpy(x)).numpy()
        worst = max(
            worst, float(np.abs(softmax(a) - softmax(sess.run(None, {"image": x})[0])).max())
        )
    return worst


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
    post = d / "m1_postprocess.json"  # đúng ngưỡng mà service dùng
    m1_cfg = {**cfg["m1"], **(json.loads(post.read_text("utf-8")) if post.exists() else {})}
    diffs, box_diff, boxes = [], 0.0, {}
    for n in test_imgs:
        a = detect_lesions(pt, img_dir / n, m1_cfg)
        b = detect_lesions(onnx_m1, img_dir / n, m1_cfg)
        diffs.append(abs(a.count - b.count))
        boxes[n] = a.boxes
        if a.count == b.count and a.count:
            # so với hộp gần nhất: hai bản có thể xếp khác thứ tự khi điểm bằng nhau
            d_all = np.abs(a.boxes[:, None] - b.boxes[None]).max(-1)
            box_diff = max(box_diff, float(d_all.min(1).max()))
    report["m1"] = {
        "conf": m1_cfg["conf"],
        "iou_merge": m1_cfg["iou_merge"],
        "n_images": len(diffs),
        "n_boxes": int(sum(len(b) for b in boxes.values())),
        "count_abs_diff_max": int(np.max(diffs)),
        "box_abs_diff_max_px": box_diff,
    }

    # ---------- M2 và loại tổn thương ----------
    imgs = {n: Image.open(img_dir / n).convert("RGB") for n in test_imgs}
    size = cfg["m2"]["img_size"]
    m2_x = [VisionService.m2_input(im, size) for im in imgs.values()]
    report["m2_prob_max_abs_diff"] = export_classifier(d / "m2_grade_convnext_t.pth", m2_x)
    types_pth = d / "lesion_type_convnext_t.pth"
    if types_pth.exists():
        crops = [
            crop_lesion(im, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            for n, im in imgs.items()
            for b in boxes[n][:20]
        ]
        report["types_prob_max_abs_diff"] = export_classifier(types_pth, [to_batch(crops)])
    report["ok"] = all(v < 0.01 for k, v in report.items() if k.endswith("prob_max_abs_diff"))
    print(json.dumps(report, indent=2))
    save_json(report, resolve(cfg, "runs") / "onnx_parity.json")


if __name__ == "__main__":
    main()
