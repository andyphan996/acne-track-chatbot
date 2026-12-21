"""TH2 - Gộp các bộ có nhãn LOẠI tổn thương, thống nhất tên lớp (docs/phan-cong-va-du-lieu.md 1.1).

Nguồn (cột `source` trong boxes.csv):
- hf:   SyedAliJafri/acne-detection-dataset (Hugging Face, tải tự động), ảnh gốc độ phân giải cao.
        Chỉ có mã lớp 0-5; tên lớp đã đối chiếu với bộ det6 (các hộp trùng vị trí có cùng mã).
- det6: Roboflow "Acne Detection (6 loại)", data/raw/roboflow/acne_det6.zip. Ảnh 640x640, nhiều bản
        xoay/lật của cùng một ảnh nằm lẫn ở cả train/valid/test, nên CHỈ dùng để train thử. Nhãn
        loại bị gán theo mức độ của cả ảnh, nên mô hình triển khai không học từ nguồn này.
- scu:  Roboflow AcneSCU, data/raw/roboflow/acnescu.zip. Nhãn đa giác -> hộp. Chỉ lấy 4 loại mụn
        (bỏ sẹo, nám, nốt ruồi, "other"). Chia train/val/test theo khối 5 mã ảnh liên tiếp. Cách này
        KHÔNG tách hết theo người: vài người có ảnh ở mã cách xa nhau, rơi vào hai tập khác nhau.
Bộ Roboflow "Acne types detection" bị loại: là bản xoay 90 độ của chính bộ hf, và tên lớp trong
data.yaml bị hỏng (là các dòng README).

Hai file zip phải tự tải (cần đăng nhập Roboflow, định dạng YOLOv11); thiếu thì bỏ nguồn đó.

Nhiều ảnh hf/det6 chính là ảnh ACNE04, nên chia tập THEO metadata.csv của ACNE04 để ảnh test/val
của M1, M2 không lọt vào train. Ảnh ngoài ACNE04 vào train, trừ ảnh giống (perceptual hash, kể cả
bản lật và xoay 90 độ) ảnh val/test.

Chạy (sau data.prepare_acne04): python -m data.prepare_acne6
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import shutil
import zipfile

import imagehash
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps

from vision.common import load_config, resolve, save_json
from vision.lesion_types import TYPES
from vision.tiling import boxes_in_tile, resize_scale, tile_grid

REPO = "SyedAliJafri/acne-detection-dataset"
SOURCE_CLASSES = ["blackheads", "dark spot", "nodules", "papules", "pustules", "whiteheads"]
TYPE_MAP = {
    "blackheads": "comedone",
    "whiteheads": "comedone",
    "open_comedo": "comedone",
    "closed_comedo": "comedone",
    "papules": "papule",
    "papule": "papule",
    "pustules": "pustule",
    "pustule": "pustule",
    "nodules": "nodule",
    "nodule": "nodule",
    "dark spot": "dark_spot",
}
PHASH_MAX_DIST = 6
SCU_BLOCK = 5


def original_name(path: str) -> str:
    """'train/images/levle0_376_png_jpg.rf.<hash>.jpg' -> 'levle0_376.jpg'."""
    base = path.split("/")[-1].split(".rf.")[0]
    return re.sub(r"(_(jpe?g|png))+$", "", base, flags=re.IGNORECASE) + ".jpg"


def label_boxes(text: str) -> list[tuple[int, float, float, float, float]]:
    """File nhãn YOLO (hộp hoặc đa giác) -> (lớp, x0, y0, x1, y1), tọa độ tỉ lệ 0-1."""
    out = []
    for line in text.splitlines():
        p = line.split()
        if len(p) == 5:
            x, y, w, h = map(float, p[1:])
            out.append((int(p[0]), x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        elif len(p) >= 7:
            xy = np.array(p[1:], dtype=float).reshape(-1, 2)
            out.append((int(p[0]), *xy.min(0), *xy.max(0)))
    return [(c, *map(float, np.clip(b, 0, 1))) for c, *b in out]


class LeakFilter:
    """Ảnh có giống ảnh val/test nào không, xét cả bản lật ngang và xoay 90/180/270 độ."""

    def __init__(self):
        self.hashes = np.zeros((0, 64), dtype=bool)

    def add(self, im: Image.Image) -> None:
        self.hashes = np.vstack([self.hashes, imagehash.phash(im).hash.reshape(1, -1)])

    def matches(self, im: Image.Image) -> bool:
        small = im.resize((256, 256), Image.BILINEAR)
        for base in (small, ImageOps.mirror(small)):
            for angle in (0, 90, 180, 270):
                h = imagehash.phash(base.rotate(angle)).hash.reshape(1, -1)
                if len(self.hashes) and (self.hashes != h).sum(1).min() <= PHASH_MAX_DIST:
                    return True
        return False


def read_hf(raw):
    for pf in sorted((raw / "data").glob("*.parquet")):
        for r in pq.read_table(pf).to_pylist():
            boxes = []
            for a in json.loads(r["annotations"]):
                x, y, w, h = a["center_x"], a["center_y"], a["width"], a["height"]
                c = SOURCE_CLASSES[a["class_id"]]
                boxes.append((c, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            yield original_name(r["image_path"]), r["image"]["bytes"], boxes


def read_zip(path, densest_only: bool):
    """Đọc thẳng từ zip. densest_only: mỗi ảnh gốc chỉ lấy bản được gán nhãn nhiều nhất."""
    with zipfile.ZipFile(path) as z:
        names = yaml.safe_load(z.read("data.yaml"))["names"]
        items = []
        for n in sorted(z.namelist()):
            if "/images/" in n and n.lower().endswith((".jpg", ".jpeg", ".png")):
                txt = n.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                boxes = [(names[c], *b) for c, *b in label_boxes(z.read(txt).decode())]
                items.append((original_name(n), n, boxes))
        if densest_only:
            best = {}
            for it in items:
                if it[0] not in best or len(it[2]) > len(best[it[0]][2]):
                    best[it[0]] = it
            items = list(best.values())
        for name, n, boxes in items:
            yield name, z.read(n), boxes


def scu_subset(name: str, seed: int) -> str:
    block = int(re.sub(r"\D", "", name) or 0) // SCU_BLOCK
    u = random.Random(f"{seed}-{block}").random()
    return "test" if u < 0.12 else "val" if u < 0.24 else "train"


def main() -> None:
    cfg = load_config()
    raw, out = resolve(cfg, "raw_acne6"), resolve(cfg, "acne6_root")
    zips = resolve(cfg, "raw_roboflow")
    snapshot_download(REPO, repo_type="dataset", local_dir=raw, allow_patterns=["data/*.parquet"])
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)

    meta = pd.read_csv(resolve(cfg, "metadata"))
    acne04 = dict(zip(meta["file_name"], meta["subset"], strict=True))
    leak = LeakFilter()
    for n in meta.loc[meta["subset"].isin(["val", "test"]), "file_name"]:
        with Image.open(resolve(cfg, "images") / n) as im:
            im.draft("RGB", (512, 512))
            leak.add(im.convert("RGB").resize((256, 256), Image.BILINEAR))

    sources = [("hf", read_hf(raw))]
    for source, fname in (("det6", "acne_det6.zip"), ("scu", "acnescu.zip")):
        if (zips / fname).exists():
            sources.append((source, read_zip(zips / fname, densest_only=source == "det6")))
        else:
            print(f"  Thiếu {zips / fname}: bỏ nguồn {source}")

    rows, skipped = [], {}
    for source, items in sources:
        seen = set()
        for name, data, boxes in items:
            boxes = [(TYPE_MAP[c], *b) for c, *b in boxes if c in TYPE_MAP]
            md5 = hashlib.md5(data).hexdigest()
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
            in_acne04 = source != "scu" and name in acne04
            if source == "scu":
                subset = scu_subset(name, cfg["seed"])
            elif in_acne04:
                subset = acne04[name]
            else:
                subset = "excluded_duplicate" if leak.matches(im) else "train"
            why = None
            if md5 in seen or (in_acne04 and name in seen):
                why = "ảnh lặp trong nguồn"
            elif subset == "excluded_duplicate":
                why = "giống ảnh val/test"
            elif source == "det6" and subset != "train":
                why = "là ảnh val/test ACNE04"
            elif not boxes:
                why = "không có hộp"
            if why:
                skipped[f"{source}: {why}"] = skipped.get(f"{source}: {why}", 0) + 1
                continue
            seen |= {md5, name}
            s = resize_scale(im.width, im.height, cfg["m1"]["resize_long_side"])
            if s < 1:
                im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            fname = f"{source}_{md5[:12]}.jpg"
            im.save(out / "images" / fname, quality=95)
            for t, x0, y0, x1, y1 in boxes:
                rows.append(
                    {
                        "file": fname,
                        "source": source,
                        "source_name": name,
                        "is_acne04": in_acne04,
                        "subset": subset,
                        "type": t,
                        "x0": x0 * im.width,
                        "y0": y0 * im.height,
                        "x1": x1 * im.width,
                        "y1": y1 * im.height,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "boxes.csv", index=False)
    counts = df.groupby(["source", "subset", "type"]).size().unstack(fill_value=0)
    images = df.groupby(["source", "subset"])["file"].nunique()
    print(counts.assign(images=images))
    print(skipped)
    save_json(
        {
            "images": {f"{a}/{b}": int(n) for (a, b), n in images.items()},
            "boxes": {f"{a}/{b}": r.to_dict() for (a, b), r in counts.iterrows()},
            "skipped": skipped,
        },
        out / "stats.json",
    )
    # YOLO 5 lớp chỉ dùng hf: scu không gán nhãn đốm thâm (thành nhãn thiếu), còn thêm det6 vào hf
    # làm bộ phân loại kém đi trên val (docs/tho/bao-cao-nhap.md, mục 2.1)
    build_yolo(df[df["source"] == "hf"], cfg)


def build_yolo(df: pd.DataFrame, cfg: dict) -> None:
    m1, out = cfg["m1"], resolve(cfg, "acne6_root")
    root, rng = out / "yolo", random.Random(cfg["seed"])
    for subset in ("train", "val", "test"):
        (root / "images" / subset).mkdir(parents=True)
        (root / "labels" / subset).mkdir(parents=True)
        for fname, g in df[df["subset"] == subset].groupby("file"):
            boxes = g[["x0", "y0", "x1", "y1"]].to_numpy()
            cls = g["type"].map(TYPES.index).to_numpy()
            with Image.open(out / "images" / fname) as im:
                for t in tile_grid(im.width, im.height, m1["tile"], m1["overlap"]):
                    lines, (tw, th) = [], (t[2] - t[0], t[3] - t[1])
                    for c in np.unique(cls):
                        for x0, y0, x1, y1 in boxes_in_tile(boxes[cls == c], t, m1["min_visible"]):
                            lines.append(
                                f"{c} {(x0 + x1) / 2 / tw:.6f} {(y0 + y1) / 2 / th:.6f} "
                                f"{(x1 - x0) / tw:.6f} {(y1 - y0) / th:.6f}"
                            )
                    if not lines and subset == "train" and rng.random() > m1["empty_tile_keep"]:
                        continue
                    stem = f"{fname[:-4]}_{t[0]}_{t[1]}"
                    im.crop(t).save(root / "images" / subset / f"{stem}.jpg", quality=95)
                    (root / "labels" / subset / f"{stem}.txt").write_text("\n".join(lines))
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(TYPES))
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n{names}",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
