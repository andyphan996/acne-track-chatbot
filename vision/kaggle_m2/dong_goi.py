"""Đóng gói lần train M2 thành notebook Kaggle riêng tư, tên bắt đầu bằng ITGOTTALENT.

python -m vision.kaggle_m2.dong_goi --user <tài khoản Kaggle>
kaggle kernels push -p runs/kaggle/itgottalent-m2-train --accelerator NvidiaTeslaT4
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile

import pandas as pd

from vision.common import ROOT, load_config, resolve

SLUG = "itgottalent-m2-train"
TITLE = "ITGOTTALENT M2 train"
FILES = [
    "console_utf8.py",
    "data/__init__.py",
    "data/download_acne04.py",
    "vision/__init__.py",
    "vision/augment.py",
    "vision/common.py",
    "vision/config.yaml",
    "vision/conformal.py",
    "vision/eval_robust.py",
    "vision/train_m2.py",
    "vision/kaggle_m2/__init__.py",
    "vision/kaggle_m2/chay.py",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    args = ap.parse_args()
    meta = pd.read_csv(resolve(load_config(), "metadata"))[["file_name", "level", "subset"]]
    split = meta.to_csv(index=False).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in FILES:
            if (ROOT / name).exists():
                tar.add(ROOT / name, arcname=name)
        info = tarfile.TarInfo("vision/kaggle_m2/split.csv")
        info.size = len(split)
        tar.addfile(info, io.BytesIO(split))
    code = base64.b64encode(buf.getvalue()).decode()
    script = (
        '"""ITGOTTALENT (AI nhận diện mụn) - train M2.\n'
        'Sinh tự động bởi vision/kaggle_m2/dong_goi.py."""\n'
        "import base64, io, subprocess, sys, tarfile\n"
        "from importlib.metadata import version\n"
        f"CODE = '{code}'\n"
        "DST = '/tmp/itgottalent'\n"
        "tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz')"
        ".extractall(DST, filter='data')\n"
        "print({p: version(p) for p in ('torch', 'timm', 'albumentations', 'scikit-learn')})\n"
        "sys.exit(subprocess.run([sys.executable, '-u', '-m', 'vision.kaggle_m2.chay'], cwd=DST)"
        ".returncode)\n"
    )
    out = resolve(load_config(), "runs") / "kaggle" / SLUG
    out.mkdir(parents=True, exist_ok=True)
    (out / "itgottalent_m2_train.py").write_text(script, encoding="utf-8")
    info = {
        "id": f"{args.user}/{SLUG}",
        "title": TITLE,
        "code_file": "itgottalent_m2_train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Đã tạo {out} ({len(script) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
