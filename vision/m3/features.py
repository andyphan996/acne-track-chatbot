"""KG2 (cách 1, bước 1) – trích đặc trưng mọi ảnh trong dataset.csv bằng mô hình nền tảng đóng băng.

    python -m vision.m3.features --backbone dinov2-small
    python -m vision.m3.features --backbone clip-vit-b32

Chạy được trên CPU (~3.000 ảnh mất khoảng 10–20 phút với dinov2-small).
Đầu ra: artifacts/m3/features_<backbone>.npz
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from vision.m3.backbone import build_feature_net, preprocess
from vision.m3.data.sources import ROOT

ART = ROOT / "artifacts" / "m3"


def extract(paths: list[Path], backbone: str, batch: int = 32, flip_tta: bool = False) -> np.ndarray:
    import torch

    net, cfg = build_feature_net(backbone)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device)
    feats = []
    with torch.inference_mode():
        for s in range(0, len(paths), batch):
            x = torch.from_numpy(np.stack([preprocess(p, cfg) for p in paths[s:s + batch]])).to(device)
            f = net(x)
            if flip_tta:
                f = (f + net(torch.flip(x, dims=[3]))) / 2
            feats.append(f.float().cpu().numpy())
            print(f"\r{min(s + batch, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return np.concatenate(feats).astype(np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "m3" / "dataset.csv")
    ap.add_argument("--backbone", default="dinov2-small")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    with args.dataset.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    feats = extract([ROOT / r["path"] for r in rows], args.backbone, args.batch)
    out = args.out or ART / f"features_{args.backbone}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        feats=feats,
        labels=np.array([r["label"] for r in rows]),
        splits=np.array([r["split"] for r in rows]),
        paths=np.array([r["path"] for r in rows]),
        fitz=np.array([r.get("fitzpatrick", "") for r in rows]),
        sources=np.array([r.get("source", "") for r in rows]),
        groups=np.array([r.get("group", "") or r["path"] for r in rows]),
        backbone=np.array(args.backbone),
    )
    print(f"Đã lưu {out}: {feats.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
