"""M3 kết hợp: trung bình xác suất của DINOv2-base và CLIP ViT-B/32 (mỗi mô hình một head), gộp thành MỘT file ONNX.

    python -m vision.m3.export_ensemble                 # -> models/m3_ket_hop/{m3.onnx, m3_meta.json}
    python -m vision.m3.export_ensemble --fp32          # không nén INT8 (~700 MB)

Hai head nằm trong vision/m3/weights/<backbone>/head.npz. Backbone tải từ Hugging Face khi xuất.
Đầu vào giống các mô hình M3 khác (chuẩn hoá ImageNet) nên M3Service dùng được ngay; phần đổi sang
chuẩn hoá của CLIP nằm bên trong đồ thị ONNX.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from vision.m3.backbone import BACKBONES, build_feature_net
from vision.m3.conformal import Conformal
from vision.m3.export_onnx import WEIGHTS, export, full_model, head_module
from vision.m3.train_head import Head

ROOT = Path(__file__).resolve().parents[2]
MEMBERS = ("dinov2-base", "clip-vit-b32")
CONFORMAL = WEIGHTS / "ket_hop" / "conformal.json"


# Câu mô tả cho CLIP: ảnh có chụp mặt / vùng da không. Chỉ dùng khi MediaPipe không thấy khuôn mặt.
SKIN_PROMPTS = (
    "a close-up photo of human skin",
    "a photo of acne on a face",
    "a photo of a person's cheek",
    "a photo of a human face",
    "a photo of a face in profile",
    "a dermatology photo of a skin condition",
)
OTHER_PROMPTS = (
    "a photo of an animal",
    "a photo of food",
    "a photo of a building",
    "a photo of a landscape",
    "a photo of a vehicle",
    "a photo of an object",
    "a photo of a plant",
    "a photo of clothes",
    "a screenshot of text",
    "a drawing",
    "a photo of a room",
    "a photo of a wall",
)


def skin_text() -> np.ndarray:
    """Đặc trưng chữ (n câu, 512) của CLIP, đã chuẩn hoá: SKIN_PROMPTS trước, OTHER_PROMPTS sau."""
    import torch
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer

    name = BACKBONES["clip-vit-b32"][0]
    model = CLIPTextModelWithProjection.from_pretrained(name).eval()
    tokens = CLIPTokenizer.from_pretrained(name)([*SKIN_PROMPTS, *OTHER_PROMPTS], padding=True, return_tensors="pt")
    with torch.inference_mode():
        e = model(**tokens).text_embeds
    return (e / e.norm(dim=-1, keepdim=True)).numpy()


def ensemble_model(members: list[tuple], text: np.ndarray | None = None):
    """members: [(mạng đặc trưng, Preprocess, Head)] -> (mô hình, Preprocess của đầu vào, tên lớp).

    Head là None: thành viên đó không tham gia phân loại, chỉ dùng cho đầu ra `skin`.
    `text`: đặc trưng chữ của skin_text(); có thì mô hình trả thêm xác suất ảnh chụp da, tính từ đặc trưng
    ảnh của thành viên cuối (CLIP).
    """
    import torch
    from torch import nn

    base, classes = members[0][1], members[0][2].classes
    for _, cfg, head in members:
        if (cfg.size, cfg.resize) != (base.size, base.resize):
            raise ValueError("Các mô hình kết hợp phải dùng chung kích thước ảnh.")
        if head is not None and head.classes != classes:
            raise ValueError("Các head phải có cùng danh sách lớp, cùng thứ tự.")

    class Ensemble(nn.Module):
        def __init__(self):
            super().__init__()
            self.nets = nn.ModuleList([full_model(net, None if head is None else head_module(head)) for net, _, head in members])
            if text is not None:
                self.register_buffer("text", torch.tensor(text.T, dtype=torch.float32))
            for i, (_, cfg, _) in enumerate(members):
                # x chuẩn hoá theo base; đổi sang chuẩn hoá của mô hình i: x * scale + shift
                std = np.array(cfg.std)
                scale, shift = np.array(base.std) / std, (np.array(base.mean) - np.array(cfg.mean)) / std
                self.register_buffer(f"scale{i}", torch.tensor(scale, dtype=torch.float32).view(1, 3, 1, 1))
                self.register_buffer(f"shift{i}", torch.tensor(shift, dtype=torch.float32).view(1, 3, 1, 1))

        def forward(self, pixel_values):
            p = []
            for i, net in enumerate(self.nets):
                f = net.features(pixel_values * getattr(self, f"scale{i}") + getattr(self, f"shift{i}"))
                if net.classifier is not None:
                    p.append(torch.softmax(net.classifier(f), dim=-1))
            p = torch.stack(p).mean(0)
            if text is None:
                return p
            return p, torch.softmax(100 * f @ self.text, dim=-1)[:, : len(SKIN_PROMPTS)].sum(-1)

    return Ensemble().eval(), base, classes


def compress(path: Path, min_size: int = 100_000) -> int:
    """Lưu trọng số MatMul lớn dạng INT8 theo từng cột (ghi đè `path`), khoảng 1/4 dung lượng. Trả số trọng số đã nén.

    Chỉ nén trọng số; khi nạp, onnxruntime đổi lại float32 nên phép tính giữ nguyên. Không dùng
    `quantize_dynamic`: nó làm tròn cả giá trị trung gian, độ chính xác test tụt từ 0,819 xuống 0,351
    (đo ngày 26/12/2026).
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    init = {i.name: i for i in graph.initializer}
    uses = Counter(name for node in graph.node for name in node.input)
    nodes, done = [], 0
    for node in graph.node:
        w = init.get(node.input[1]) if node.op_type == "MatMul" else None
        if w is not None and uses[w.name] == 1 and len(w.dims) == 2 and np.prod(w.dims) >= min_size:
            x = numpy_helper.to_array(w)
            scale = np.maximum(np.abs(x).max(0), 1e-12).astype(np.float32) / 127
            q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
            names = [f"{w.name}_q", f"{w.name}_scale", f"{w.name}_zero"]
            for name, value in zip(names, (q, scale, np.zeros(len(scale), np.int8))):
                graph.initializer.append(numpy_helper.from_array(value, name))
            nodes.append(helper.make_node("DequantizeLinear", names, [f"{w.name}_f"], axis=1))
            node.input[1] = f"{w.name}_f"
            graph.initializer.remove(w)
            done += 1
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return done


def build(out: Path, int8: bool = True, members=MEMBERS, weights: Path = WEIGHTS, conformal: Path = CONFORMAL) -> dict:
    parts = []
    for name in members:
        net, cfg = build_feature_net(name)
        parts.append((net, cfg, Head.load(weights / name / "head.npz")))
    model, cfg, classes = ensemble_model(parts, skin_text())
    cp = Conformal.load(conformal) if conformal.exists() else None
    meta = export(model, cfg, classes, cp, out, "+".join(members), outputs=("probs", "skin"))
    if int8:
        compress(out / "m3.onnx")
    meta["int8_weights"] = int8
    (out / "m3_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "m3_ket_hop")
    ap.add_argument("--fp32", action="store_true", help="không nén INT8")
    args = ap.parse_args(argv)
    meta = build(args.out, int8=not args.fp32)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"{args.out / 'm3.onnx'}: {(args.out / 'm3.onnx').stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
