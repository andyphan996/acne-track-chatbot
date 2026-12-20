"""Tự kiểm thử KG1: kiểm tra bộ dữ liệu M3 trước khi train.

    python -m vision.m3.data.check_dataset [--sheets]

Kiểm tra:
1. Mọi file trong dataset.csv tồn tại và mở được.
2. Không có ảnh trùng / gần trùng giữa train, val, test (perceptual hash).
3. Không có ảnh gần trùng mang hai nhãn khác nhau.
4. Mỗi lớp có mặt ở cả 3 split.
--sheets: xuất mỗi lớp một ảnh ghép 20 ảnh ngẫu nhiên (data/m3/contact_sheets/) để xem bằng mắt.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from vision.m3.data.build_dataset import OUT, SPLITS, hamming_matrix
from vision.m3.data.sources import ROOT


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(rows: list[dict], threshold: int = 6) -> list[str]:
    errors = []
    for r in rows:
        if not (ROOT / r["path"]).exists():
            errors.append(f"thiếu file: {r['path']}")

    h = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    split = np.array([r["split"] for r in rows])
    label = np.array([r["label"] for r in rows])
    for s in range(0, len(h), 2048):
        d = hamming_matrix(h[s:s + 2048], h)
        ii, jj = np.nonzero(d <= threshold)
        for i, j in zip(ii + s, jj):
            if i >= j:
                continue
            if split[i] != split[j]:
                errors.append(f"rò rỉ giữa {split[i]}/{split[j]}: {rows[i]['path']} ~ {rows[j]['path']}")
            elif label[i] != label[j]:
                errors.append(f"trùng ảnh khác nhãn: {rows[i]['path']} ({label[i]}) ~ {rows[j]['path']} ({label[j]})")

    present = defaultdict(set)
    for r in rows:
        present[r["label"]].add(r["split"])
    for c, ss in sorted(present.items()):
        missing = set(SPLITS) - ss
        if missing:
            errors.append(f"lớp {c} không có ảnh ở: {', '.join(sorted(missing))}")
    return errors


def contact_sheets(rows: list[dict], n: int = 20, seed: int = 0, tile: int = 200) -> list[Path]:
    from PIL import Image, ImageDraw

    out_dir = OUT / "contact_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    outs = []
    for c, items in sorted(by_label.items()):
        pick = [items[i] for i in rng.choice(len(items), size=min(n, len(items)), replace=False)]
        cols = 5
        sheet = Image.new("RGB", (cols * tile, ((len(pick) + cols - 1) // cols) * tile), "white")
        for k, r in enumerate(pick):
            with Image.open(ROOT / r["path"]) as im:
                im = im.convert("RGB")
                im.thumbnail((tile, tile))
                x, y = (k % cols) * tile, (k // cols) * tile
                sheet.paste(im, (x, y))
                ImageDraw.Draw(sheet).text((x + 3, y + 3), f"{k}:{r['source']}", fill="yellow")
        p = out_dir / f"{c}.jpg"
        sheet.save(p, quality=85)
        outs.append(p)
    return outs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=OUT / "dataset.csv")
    ap.add_argument("--sheets", action="store_true")
    args = ap.parse_args(argv)
    rows = load(args.dataset)
    errors = check(rows)
    for e in errors[:50]:
        print("LỖI:", e)
    print(f"{len(rows)} ảnh, {len(errors)} lỗi")
    if args.sheets:
        for p in contact_sheets(rows):
            print("ảnh ghép:", p)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
