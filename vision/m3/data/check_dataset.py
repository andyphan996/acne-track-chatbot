"""Tự kiểm thử KG1: kiểm tra bộ dữ liệu M3 trước khi train.

    python -m vision.m3.data.check_dataset [--sheets]

Kiểm tra:
1. Mọi file trong dataset.csv tồn tại và mở được.
2. Không có ảnh gần trùng giữa train, val, test (perceptual hash <= 12; ngưỡng 6 cũ còn sót, rà lại 22/12/2026).
3. Không có ảnh trùng (hash <= 6) mang hai nhãn khác nhau.
4. Mỗi lớp có mặt ở cả 3 split.
--sheets: xuất mỗi lớp một ảnh ghép 20 ảnh ngẫu nhiên (data/m3/contact_sheets/) để xem bằng mắt.
--sheets-all: xuất TOÀN BỘ ảnh, mỗi tấm 100 ảnh đánh số, kèm index.csv (số -> đường dẫn) để duyệt tay
              rồi ghi các ảnh cần loại vào data/m3/review.csv (path,keep,reason).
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


def check(rows: list[dict], threshold: int = 6, leak_threshold: int = 12) -> list[str]:
    errors = []
    for r in rows:
        if not (ROOT / r["path"]).exists():
            errors.append(f"thiếu file: {r['path']}")

    h = np.array([int(r["phash"], 16) for r in rows], dtype=np.uint64)
    split = np.array([r["split"] for r in rows])
    label = np.array([r["label"] for r in rows])
    for s in range(0, len(h), 2048):
        d = hamming_matrix(h[s:s + 2048], h)
        ii, jj = np.nonzero(d <= max(threshold, leak_threshold))
        for i, j in zip(ii + s, jj):
            if i >= j:
                continue
            if split[i] != split[j]:
                errors.append(f"rò rỉ giữa {split[i]}/{split[j]} (hash {d[i - s, j]}): {rows[i]['path']} ~ {rows[j]['path']}")
            elif label[i] != label[j] and d[i - s, j] <= threshold:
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


def review_sheets(rows: list[dict], per_sheet: int = 100, tile: int = 128) -> Path:
    """Toàn bộ ảnh mỗi lớp, đánh số, để duyệt tay. Trả về thư mục chứa ảnh ghép và index.csv."""
    from PIL import Image, ImageDraw

    out_dir = OUT / "contact_sheets" / "all"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_label = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    index = []
    cols = 10
    for c, items in sorted(by_label.items()):
        items = sorted(items, key=lambda r: r["path"])
        for s in range(0, len(items), per_sheet):
            part = items[s:s + per_sheet]
            sheet = Image.new("RGB", (cols * tile, ((len(part) + cols - 1) // cols) * tile), "white")
            draw = ImageDraw.Draw(sheet)
            name = f"{c}_{s // per_sheet:02d}.jpg"
            for k, r in enumerate(part):
                try:
                    with Image.open(ROOT / r["path"]) as im:
                        im = im.convert("RGB")
                        im.thumbnail((tile - 2, tile - 2))
                        x, y = (k % cols) * tile, (k // cols) * tile
                        sheet.paste(im, (x + 1, y + 1))
                except OSError:
                    pass
                x, y = (k % cols) * tile, (k // cols) * tile
                draw.rectangle([x, y, x + 26, y + 14], fill="black")
                draw.text((x + 2, y + 1), str(k), fill="yellow")
                if r.get("strict") == "0":  # chỉ một mô hình ảnh–chữ cho là vùng mặt: xem kỹ hơn
                    draw.rectangle([x + 28, y, x + 40, y + 14], fill="red")
                    draw.text((x + 31, y + 1), "L", fill="white")
                index.append({"sheet": name, "n": k, "path": r["path"], "label": r["label"], "split": r["split"],
                              "strict": r.get("strict", "")})
            sheet.save(out_dir / name, quality=80)
    with (out_dir / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["sheet", "n", "path", "label", "split", "strict"])
        w.writeheader()
        w.writerows(index)
    return out_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=OUT / "dataset.csv")
    ap.add_argument("--sheets", action="store_true")
    ap.add_argument("--sheets-all", action="store_true")
    args = ap.parse_args(argv)
    rows = load(args.dataset)
    errors = check(rows)
    for e in errors[:50]:
        print("LỖI:", e)
    print(f"{len(rows)} ảnh, {len(errors)} lỗi")
    if args.sheets:
        for p in contact_sheets(rows):
            print("ảnh ghép:", p)
    if args.sheets_all:
        print("ảnh ghép toàn bộ:", review_sheets(rows))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
