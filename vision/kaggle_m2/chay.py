"""Chạy TRÊN KAGGLE: tải ACNE04 công khai, train các công thức M2, chỉ giữ số val và trọng số.

Ảnh khuôn mặt nằm ở /tmp nên không lọt vào phần Output của notebook. Tập test không được đánh giá ở
đây; chỉ mô hình đã chọn trên val mới chạy test, và chạy trên máy.
"""

from __future__ import annotations

import io
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("/kaggle/working/ketqua")
MAIN_SEED = 42
RUNS = [
    ("phone", 42),
    ("phone_far", 42),
    ("phone", 43),
    ("phone_far", 43),
    ("phone", 44),
    ("phone_far", 44),
    ("basic", 42),
]


def prepare() -> None:
    import pyarrow.parquet as pq
    from PIL import Image, ImageOps

    from data.download_acne04 import FILES
    from vision.common import load_config, resolve
    from vision.train_m2 import CACHE_LONG_SIDE

    cfg = load_config()
    split = pd.read_csv(ROOT / "vision/kaggle_m2/split.csv")
    meta = resolve(cfg, "metadata")
    cache = meta.parent / f"cache_{CACHE_LONG_SIDE}"
    cache.mkdir(parents=True, exist_ok=True)
    want, seen = dict(zip(split["file_name"], split["level"], strict=True)), {}
    for dst, url in FILES.items():
        if dst.suffix != ".parquet":
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dst)
        for batch in pq.ParquetFile(dst).iter_batches(32, columns=["file_name", "level", "image"]):
            for rec in batch.to_pylist():
                name = rec["file_name"]
                if name not in want:
                    continue
                seen[name] = int(rec["level"])
                with Image.open(io.BytesIO(rec["image"]["bytes"])) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((CACHE_LONG_SIDE, CACHE_LONG_SIDE), Image.LANCZOS)
                    im.save(cache / name, quality=95)
        dst.unlink()
    if seen != want:
        raise SystemExit(f"Dữ liệu tải về khác bản trên máy: {len(seen)} / {len(want)} ảnh")
    split.to_csv(meta, index=False)
    print("Ảnh:", len(seen), split["subset"].value_counts().to_dict(), flush=True)


def worker(gpu: int, jobs: queue.Queue, failed: list) -> None:
    try:
        _worker(gpu, jobs, failed)
    except Exception as e:  # lỗi trong luồng không tự làm notebook báo lỗi
        failed.append(f"GPU {gpu}: {e!r}")


def _worker(gpu: int, jobs: queue.Queue, failed: list) -> None:
    while True:
        try:
            aug, seed = jobs.get_nowait()
        except queue.Empty:
            return
        tag, t0 = f"{aug}_{seed}", time.time()
        tmp = ROOT / "runs/thu" / tag
        tmp.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "vision.train_m2", "--aug", aug, "--seed", str(seed)]
        cmd += ["--epochs", "20", "--ema", "0.99", "--out", str(tmp)]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        with open(tmp / "log.txt", "w") as log:
            code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=log).returncode
        dst = OUT / tag
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("log.txt", "history.csv", "thu.json"):
            if (tmp / f).exists():
                shutil.copy(tmp / f, dst / f)
        if seed == MAIN_SEED and code == 0:
            shutil.copy(tmp / "m2_grade_convnext_t.pth", dst / "m2_grade_convnext_t.pth")
        if code:
            failed.append(tag)
            print(tag, "LỖI", (tmp / "log.txt").read_text()[-2500:], flush=True)
            continue
        r = json.loads((tmp / "thu.json").read_text(encoding="utf-8"))["robust_val"]
        print(tag, f"{time.time() - t0:.0f}s score {r['score']} gốc {r['goc']}", flush=True)


def main() -> None:
    import torch

    smi = shutil.which("nvidia-smi")
    if smi:
        subprocess.run([smi, "-L"], check=False)
    print("nvidia-smi:", bool(smi), "| torch:", torch.__version__, flush=True)
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=15).close()
        print("Internet: có", flush=True)
    except OSError as e:
        print("Internet: KHÔNG", e, flush=True)
    n = torch.cuda.device_count()
    print("GPU:", [torch.cuda.get_device_name(i) for i in range(n)], flush=True)
    if not n:
        raise SystemExit("Notebook chưa bật GPU")
    prepare()
    jobs, failed = queue.Queue(), []
    for r in RUNS:
        jobs.put(r)
    ts = [threading.Thread(target=worker, args=(g, jobs, failed)) for g in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    missing = [f"{a}_{s}" for a, s in RUNS if not (OUT / f"{a}_{s}" / "thu.json").exists()]
    if failed or missing:
        raise SystemExit(f"Lỗi ở: {failed}, thiếu kết quả: {missing}")


if __name__ == "__main__":
    main()
