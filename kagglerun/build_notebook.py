"""Đóng gói code của repo thành một notebook Kaggle tự chứa (code nhúng dạng base64).

    python -m kagglerun.build_notebook --kernel khangdi/notebook8bd7fdb9a2 --title "<tiêu đề notebook>"

Tạo thư mục kaggle_kernel/ gồm notebook.ipynb + kernel-metadata.json. Đẩy lên Kaggle bằng:
    kaggle kernels push -p kaggle_kernel
hoặc mở notebook trên Kaggle -> File -> Import Notebook -> chọn kaggle_kernel/notebook.ipynb.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["tracking", "vision", "realset", "kagglerun", "tests", "console_utf8.py", "requirements-khang.txt", "pytest.ini",
           "data/m3/review.csv"]
DATASETS = ["shubhamgoel27/dermnet", "mobaswiralfarabi/fitzpatrick17k-original"]
STEPS = [
    ("env", "Môi trường + mô hình MediaPipe"),
    ("data", "Dữ liệu: DermNet, Fitzpatrick17k, SCIN → manifest"),
    ("build", "Lọc mặt + lọc vùng cơ thể (CLIP), loại trùng, chia split, ảnh ghép"),
    ("features", "Trích đặc trưng DINOv2-base và CLIP (GPU)"),
    ("heads", "Logistic Regression / MLP + Conformal (cách 1)"),
    ("finetune", "Fine-tune EfficientNet-B3 + focal loss (cách 2, GPU)"),
    ("export", "Chọn mô hình theo val macro-F1, xuất ONNX, thử model service"),
    ("kg7", "KG7: đánh giá module theo dõi trên box ACNE04-v2"),
    ("pack", "Đóng gói kết quả → /kaggle/working/outputs.zip"),
]


def _skip(p: Path) -> bool:
    return "__pycache__" in p.parts or p.suffix in (".pyc", ".npz", ".onnx") or p.name.startswith(".")


def pack_code() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in INCLUDE:
            p = ROOT / name
            if not p.exists():
                continue
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
            for f in files:
                rel = f.relative_to(ROOT)
                if not _skip(rel):
                    tar.add(f, arcname=rel.as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def build_notebook(code_b64: str, steps: list[str] | None = None) -> dict:
    cells = [
        cell("# M3 + module theo dõi (Khang) – chạy trên Kaggle GPU\n\n"
             "Notebook được sinh tự động bởi `kagglerun/build_notebook.py` (nhánh `khang`). "
             "Cần bật **GPU** và **Internet**, gắn input: " + ", ".join(f"`{d}`" for d in DATASETS) + ".\n\n"
             "Kết quả: `/kaggle/working/outputs.zip`.", "markdown"),
        cell("# Giải nén code (nhúng base64 để không phụ thuộc repo công khai)\n"
             "import base64, io, tarfile, os, sys\n"
             f"CODE = '{code_b64}'\n"
             "DST = '/kaggle/working/acne'\n"
             "os.makedirs(DST, exist_ok=True)\n"
             "tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz').extractall(DST)\n"
             "del CODE\n"
             "sys.path.insert(0, DST); os.chdir(DST)\n"
             "print(sorted(os.listdir(DST)))\n"),
        cell("!pip install -q mediapipe imagehash onnx onnxruntime sentencepiece 'albumentations>=2.0' 2>&1 | tail -2\n"
             "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())\n"),
    ]
    for step, title in STEPS:
        if steps and step not in steps:
            continue
        cells.append(cell(f"# {title}\n!cd /kaggle/working/acne && python -m kagglerun.pipeline {step}\n"))
    cells.append(cell("!cat /kaggle/working/acne/artifacts/*/report.md 2>/dev/null | head -150\n"
                      "!cat /kaggle/working/acne/artifacts/kg7/eval_simulated.md 2>/dev/null\n"))
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="khangdi/notebook8bd7fdb9a2")
    ap.add_argument("--title", default="notebook8bd7fdb9a2")
    ap.add_argument("--out", type=Path, default=ROOT / "kaggle_kernel")
    ap.add_argument("--steps", help="chỉ chạy các bước này, cách nhau bằng dấu phẩy (vd. env,data,build,pack)")
    args = ap.parse_args(argv)

    args.out.mkdir(exist_ok=True)
    code = pack_code()
    nb = build_notebook(code, args.steps.split(",") if args.steps else None)
    (args.out / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {
        "id": args.kernel,
        "title": args.title,
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": DATASETS,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (args.out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Đã tạo {args.out / 'notebook.ipynb'} (code nhúng {len(code) / 1024:.0f} KB) và kernel-metadata.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
