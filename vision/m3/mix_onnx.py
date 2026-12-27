"""Trộn bản M3 kết hợp (export_ensemble.py) với bản ViT tinh chỉnh (train_vit.py --final) thành MỘT file ONNX.

    python -m vision.m3.mix_onnx --base models/m3_ket_hop --tuned artifacts/m3_vit --qhat 0.55 --out models/m3_moi

Xác suất = (1 - w) * base + w * tuned, mặc định w = 0,5. Đầu ra `skin` lấy từ base. Không cần PyTorch.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from vision.m3.conformal import Conformal


def mix(base: Path, tuned: Path, out: Path, conformal: Conformal, weight: float = 0.5) -> dict:
    import onnx
    from onnx import compose, helper, numpy_helper

    if out.resolve() in (base.resolve(), tuned.resolve()):
        raise ValueError("Thư mục ra phải khác hai thư mục vào.")
    metas = [json.loads((p / "m3_meta.json").read_text(encoding="utf-8")) for p in (base, tuned)]
    for key in ("classes", "preprocess"):
        if metas[0][key] != metas[1][key]:
            raise ValueError(f"Hai mô hình khác nhau ở `{key}`.")
    with tempfile.TemporaryDirectory() as tmp:
        # bỏ nhánh CLIP (skin) của bản tinh chỉnh, chỉ giữ phần tính `probs`
        only = Path(tmp) / "probs.onnx"
        onnx.utils.extract_model(str(tuned / "m3.onnx"), str(only), ["pixel_values"], ["probs"])
        b, t = (compose.add_prefix(onnx.load(str(p)), prefix) for p, prefix in ((base / "m3.onnx", "base_"), (only, "tuned_")))
    t.ir_version = b.ir_version
    graph = b.graph
    names = [o.name.removeprefix("base_") for o in graph.output]
    graph.node.extend(t.graph.node)
    graph.initializer.extend(t.graph.initializer)
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name in ("base_pixel_values", "tuned_pixel_values"):
                node.input[i] = "pixel_values"
    graph.input[0].name = "pixel_values"
    for name, value in (("w_base", 1 - weight), ("w_tuned", weight)):
        graph.initializer.append(numpy_helper.from_array(np.array(value, np.float32), name))
    graph.node.extend([
        helper.make_node("Mul", ["base_probs", "w_base"], ["p_base"]),
        helper.make_node("Mul", ["tuned_probs", "w_tuned"], ["p_tuned"]),
        helper.make_node("Add", ["p_base", "p_tuned"], ["probs"]),
    ])
    for output, name in zip(graph.output, names, strict=True):
        if name != "probs":
            graph.node.append(helper.make_node("Identity", [output.name], [name]))
        output.name = name
    del graph.value_info[:]
    onnx.checker.check_model(b)
    out.mkdir(parents=True, exist_ok=True)
    onnx.save(b, str(out / "m3.onnx"))
    meta = metas[0] | {
        "backbone": f"{1 - weight:g} * ({metas[0]['backbone']}) + {weight:g} * ({metas[1]['backbone']})",
        "conformal": {"method": conformal.method, "alpha": conformal.alpha, "qhat": conformal.qhat},
        "onnx_max_abs_diff": max(m["onnx_max_abs_diff"] for m in metas),
    }
    (out / "m3_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--tuned", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weight", type=float, default=0.5, help="tỉ lệ của bản tinh chỉnh")
    ap.add_argument("--qhat", type=float, required=True, help="ngưỡng conformal APS (alpha 0,1) của bản trộn")
    args = ap.parse_args(argv)
    print(json.dumps(mix(args.base, args.tuned, args.out, Conformal("aps", 0.1, args.qhat), args.weight), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
