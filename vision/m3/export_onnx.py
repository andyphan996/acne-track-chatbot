"""KG4 – ghép backbone + head thành một mô hình, xuất ONNX và kiểm tra khớp với PyTorch.

    python -m vision.m3.export_onnx --backbone dinov2-small
    python -m vision.m3.export_onnx --torch-model artifacts/m3_finetune/best.pt   # mô hình fine-tune

Đầu ra: <art>/m3.onnx và <art>/m3_meta.json (lớp, tiền xử lý, conformal); mặc định <art> = vision/m3/weights/dinov2-base.
Mô hình dùng thật (EfficientNet-B3 fine-tune) đã có sẵn ở vision/m3/weights/m3.onnx, không cần chạy lệnh này.
Phương án dự phòng DINOv2-base: python -m vision.m3.export_onnx   (tải DINOv2-base ~350 MB từ Hugging Face)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vision.m3.backbone import Preprocess, build_feature_net
from vision.m3.conformal import Conformal
from vision.m3.train_head import ART, Head  # noqa: F401

WEIGHTS = Path(__file__).resolve().parent / "weights"  # mô hình dùng thật (EfficientNet-B3 fine-tune, đã là ONNX)
DINO = WEIGHTS / "dinov2-base"  # phương án dự phòng: DINOv2-base đóng băng + Logistic Regression (head.npz)


def head_module(head: Head):
    import torch
    from torch import nn

    layers = []
    for i, (w, b) in enumerate(zip(head.weights, head.biases)):
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data = torch.tensor(w, dtype=torch.float32)
        lin.bias.data = torch.tensor(b, dtype=torch.float32)
        layers.append(lin)
        if i < len(head.weights) - 1:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def full_model(feature_net, classifier):
    """pixel (B,3,H,W) -> xác suất (B,K)."""
    import torch
    from torch import nn

    class M3Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.features, self.classifier = feature_net, classifier

        def forward(self, pixel_values):
            return torch.softmax(self.classifier(self.features(pixel_values)), dim=-1)

    return M3Net().eval()


def export(model, cfg: Preprocess, classes: list[str], conformal: Conformal | None, out_dir: Path,
           backbone: str, tol: float = 1e-2, outputs: tuple[str, ...] = ("probs",)) -> dict:
    import onnxruntime as ort
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "m3.onnx"
    dummy = torch.randn(2, 3, cfg.size, cfg.size)
    kwargs = dict(input_names=["pixel_values"], output_names=list(outputs),
                  dynamic_axes={n: {0: "batch"} for n in ("pixel_values", *outputs)}, opset_version=17)
    try:
        torch.onnx.export(model, (dummy,), str(onnx_path), dynamo=False, **kwargs)
    except TypeError:  # bản torch cũ không có tham số dynamo
        torch.onnx.export(model, (dummy,), str(onnx_path), **kwargs)

    # Kiểm tra: kết quả ONNX khớp PyTorch (tự kiểm thử KG4)
    x = torch.randn(4, 3, cfg.size, cfg.size)
    with torch.inference_mode():
        ref = model(x)
    ref = [r.numpy() for r in (ref if isinstance(ref, tuple) else (ref,))]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"pixel_values": x.numpy()})
    max_diff = max(float(np.abs(a - b).max()) for a, b in zip(ref, got, strict=True))
    if max_diff >= tol:
        raise RuntimeError(f"ONNX lệch PyTorch {max_diff:.4f} >= {tol}")

    meta = {
        "classes": classes,
        "backbone": backbone,
        "preprocess": cfg.to_dict(),
        "conformal": None if conformal is None else {"method": conformal.method, "alpha": conformal.alpha, "qhat": conformal.qhat},
        "onnx_max_abs_diff": max_diff,
    }
    (out_dir / "m3_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2-base")
    ap.add_argument("--art", type=Path, default=DINO)
    ap.add_argument("--torch-model", type=Path, help="checkpoint fine-tune (train_finetune.py) thay cho backbone+head")
    args = ap.parse_args(argv)

    conformal_path = args.art / "conformal.json"
    cp = Conformal.load(conformal_path) if conformal_path.exists() else None
    if args.torch_model:
        from vision.m3.train_finetune import load_checkpoint

        model, cfg, classes, backbone = load_checkpoint(args.torch_model)
    else:
        net, cfg = build_feature_net(args.backbone)
        head = Head.load(args.art / "head.npz")
        model, classes, backbone = full_model(net, head_module(head)), head.classes, args.backbone
    meta = export(model, cfg, classes, cp, args.art, backbone)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
