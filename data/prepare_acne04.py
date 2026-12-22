"""Chuẩn bị dữ liệu ACNE04 cho M1 và M2.

1. Giải nén ảnh từ parquet (Layered-Labs/ACNE04) ra data/acne04/images, ghi metadata.csv
   với tập train/val/test (test = fold CV gốc; val tách phân tầng từ train).
2. Dựng bộ YOLO cắt ô cho M1 từ nhãn Acne04-v2 (hình tròn -> hộp) hoặc bbox gốc.

Chạy: uv run python -m data.prepare_acne04
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from vision.common import load_config, resolve, seed_everything
from vision.tiling import boxes_in_tile, resize_scale, tile_grid

# Hình tròn bán kính lớn hơn mức này (pixel ảnh gốc) là nhãn lỗi (dữ liệu có r tới 5481)
MAX_LESION_RADIUS = 300


def extract_parquet(cfg: dict) -> pd.DataFrame:
    raw = resolve(cfg, "raw_acne04")
    img_dir = resolve(cfg, "images")
    img_dir.mkdir(parents=True, exist_ok=True)
    fold_col = f"fold_{cfg['split']['fold']}_split"
    rows = []
    for pf in sorted(raw.glob("*.parquet")):
        table = pq.read_table(pf)
        for rec in table.to_pylist():
            name = rec["file_name"]
            out = img_dir / name
            if not out.exists():
                out.write_bytes(rec["image"]["bytes"])
            with Image.open(io.BytesIO(rec["image"]["bytes"])) as im:
                w, h = ImageOps.exif_transpose(im).size
            bx = rec["lesion_boxes"] or {}
            rows.append(
                {
                    "file_name": name,
                    "level": int(rec["level"]),
                    "severity": rec["severity"],
                    "lesion_count_label": rec["lesion_count_label"],
                    "n_boxes_original": int(rec["num_lesions_annotated"]),
                    "boxes_original": json.dumps(
                        [
                            list(b)
                            for b in zip(
                                bx.get("xmin", []),
                                bx.get("ymin", []),
                                bx.get("xmax", []),
                                bx.get("ymax", []),
                                strict=True,
                            )
                        ]
                    ),
                    "fold_split": rec[fold_col],
                    "width": w,
                    "height": h,
                }
            )
        print(f"  {pf.name}: {len(rows)} ảnh")
    return pd.DataFrame(rows)


def load_v2(cfg: dict) -> dict[str, list[list[float]]]:
    """Nhãn Acne04-v2: file_name -> danh sách hộp xyxy (từ tâm + bán kính)."""
    with open(resolve(cfg, "raw_acne04v2"), encoding="utf-8") as f:
        d = json.load(f)
    min_box = cfg["m1"]["v2_min_box"]
    by_id = {im["id"]: im["file_name"] for im in d["images"]}
    out: dict[str, list] = {name: [] for name in by_id.values()}
    dropped = 0
    for a in d["annotations"]:
        r = float(a["radius"])
        if r > MAX_LESION_RADIUS:
            dropped += 1
            continue
        r = max(r, min_box / 2)
        x, y = a["coordinates"]
        out[by_id[a["image_id"]]].append([x - r, y - r, x + r, y + r])
    print(f"  Acne04-v2: {len(out)} ảnh, bỏ {dropped} nhãn bán kính > {MAX_LESION_RADIUS}px")
    return out


def assign_subsets(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["subset"] = np.where(df["fold_split"] == "test", "test", "train")
    train_idx = df.index[df["subset"] == "train"]
    _, val_idx = train_test_split(
        train_idx,
        test_size=cfg["split"]["val_fraction"],
        stratify=df.loc[train_idx, "level"],
        random_state=cfg["seed"],
    )
    df.loc[val_idx, "subset"] = "val"
    # Bản gốc ACNE04 có ảnh trùng nội dung nằm ở cả train và test (rò dữ liệu).
    # Giữ nguyên tập test; bỏ bản trùng ở tập ưu tiên thấp hơn (test > val > train).
    img_dir = resolve(cfg, "images")
    df["md5"] = [hashlib.md5((img_dir / n).read_bytes()).hexdigest() for n in df["file_name"]]
    rank = df["subset"].map({"test": 0, "val": 1, "train": 2})
    best = rank.groupby(df["md5"]).transform("min")
    leak = rank > best
    df.loc[leak, "subset"] = "excluded_duplicate"
    print(
        f"  Bỏ {int(leak.sum())} ảnh trùng nội dung với tập ưu tiên cao hơn: "
        f"{sorted(df.loc[leak, 'file_name'])}"
    )
    return df


def build_yolo(df: pd.DataFrame, cfg: dict) -> None:
    m1 = cfg["m1"]
    root = resolve(cfg, "yolo_root")
    if root.exists():
        shutil.rmtree(root)
    img_dir = resolve(cfg, "images")
    rng = random.Random(cfg["seed"])
    col = "boxes_v2" if m1["labels"] == "v2" else "boxes_original"
    stats = {}
    for subset in ("train", "val", "test"):
        (root / "images" / subset).mkdir(parents=True)
        (root / "labels" / subset).mkdir(parents=True)
        part = df[(df["subset"] == subset) & df[col].notna()]
        n_tiles = n_boxes = 0
        for _, row in part.iterrows():
            boxes = np.asarray(json.loads(row[col]), dtype=float).reshape(-1, 4)
            with Image.open(img_dir / row["file_name"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                s = resize_scale(im.width, im.height, m1["resize_long_side"])
                if s < 1:
                    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
                b = boxes * s
                stem = Path(row["file_name"]).stem
                for t in tile_grid(im.width, im.height, m1["tile"], m1["overlap"]):
                    tb = boxes_in_tile(b, t, m1["min_visible"])
                    # tập train: chỉ giữ một phần ô không có tổn thương; val/test giữ hết
                    if len(tb) == 0 and subset == "train" and rng.random() > m1["empty_tile_keep"]:
                        continue
                    tw, th = t[2] - t[0], t[3] - t[1]
                    name = f"{stem}_{t[0]}_{t[1]}"
                    im.crop(t).save(root / "images" / subset / f"{name}.jpg", quality=95)
                    lines = [
                        f"0 {(x0 + x1) / 2 / tw:.6f} {(y0 + y1) / 2 / th:.6f} "
                        f"{(x1 - x0) / tw:.6f} {(y1 - y0) / th:.6f}"
                        for x0, y0, x1, y1 in tb
                        if x1 - x0 > 1 and y1 - y0 > 1
                    ]
                    (root / "labels" / subset / f"{name}.txt").write_text("\n".join(lines))
                    n_tiles += 1
                    n_boxes += len(lines)
        stats[subset] = {"images": len(part), "tiles": n_tiles, "boxes": n_boxes}
        print(f"  YOLO {subset}: {stats[subset]}")
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: lesion\n",
        encoding="utf-8",
    )
    (root / "stats.json").write_text(json.dumps(stats, indent=2))


def main() -> None:
    cfg = load_config()
    seed_everything(cfg["seed"])
    print("1) Giải nén parquet")
    df = extract_parquet(cfg)
    df = assign_subsets(df, cfg)
    v2 = load_v2(cfg)
    df["boxes_v2"] = df["file_name"].map(lambda n: json.dumps(v2[n]) if n in v2 else None)
    df["n_boxes_v2"] = df["file_name"].map(lambda n: len(v2[n]) if n in v2 else np.nan)
    missing = set(v2) - set(df["file_name"])
    if missing:
        print(f"  CẢNH BÁO: {len(missing)} ảnh v2 không có trong ACNE04: {sorted(missing)[:5]}")
    meta = resolve(cfg, "metadata")
    df.to_csv(meta, index=False)
    print(f"  metadata: {meta} ({len(df)} dòng)")
    print(df.groupby(["subset", "level"]).size().unstack(fill_value=0))
    print("2) Dựng bộ YOLO cắt ô cho M1")
    build_yolo(df, cfg)


if __name__ == "__main__":
    main()
