"""Tự kiểm thử TH2 cho bộ YOLO ACNE04.

- Mọi ảnh có file nhãn và ngược lại.
- Tọa độ box nằm trong [0, 1], kích thước dương.
- Không có ảnh gốc trùng giữa train / val / test (so hash nội dung ảnh gốc).
- Vẽ box lên 20 ô ngẫu nhiên để xem bằng mắt (runs/data_check/).

Chạy: python -m data.check_acne04
"""

from __future__ import annotations

import hashlib
import random
import sys

import cv2
import pandas as pd

from vision.augment import draw_yolo, read_yolo_labels
from vision.common import load_config, resolve


def main() -> int:
    cfg = load_config()
    root = resolve(cfg, "yolo_root")
    errors = []
    for subset in ("train", "val", "test"):
        imgs = {p.stem for p in (root / "images" / subset).glob("*.jpg")}
        labs = {p.stem for p in (root / "labels" / subset).glob("*.txt")}
        if imgs != labs:
            errors.append(
                f"{subset}: {len(imgs - labs)} ảnh thiếu nhãn, {len(labs - imgs)} nhãn thiếu ảnh"
            )
        bad = 0
        for stem in labs:
            boxes, _ = read_yolo_labels(root / "labels" / subset / f"{stem}.txt")
            for cx, cy, w, h in boxes:
                if not (
                    0 <= cx - w / 2 + 1e-6
                    and cx + w / 2 <= 1 + 1e-6
                    and 0 <= cy - h / 2 + 1e-6
                    and cy + h / 2 <= 1 + 1e-6
                    and w > 0
                    and h > 0
                ):
                    bad += 1
        if bad:
            errors.append(f"{subset}: {bad} box ngoài [0,1]")
        print(f"{subset}: {len(imgs)} ô, {len(labs)} file nhãn, box lỗi {bad}")

    meta = pd.read_csv(resolve(cfg, "metadata"))
    meta = meta[meta["subset"].isin(["train", "val", "test"])].reset_index(drop=True)
    img_dir = resolve(cfg, "images")
    meta["md5"] = [hashlib.md5((img_dir / n).read_bytes()).hexdigest() for n in meta["file_name"]]
    dup = meta.groupby("md5")["subset"].nunique()
    cross = dup[dup > 1]
    if len(cross):
        names = meta[meta["md5"].isin(cross.index)].sort_values("md5")
        errors.append(
            f"{len(cross)} ảnh trùng nội dung giữa các tập: "
            f"{names[['file_name', 'subset']].values.tolist()[:10]}"
        )
    same = int((meta.groupby("md5").size() > 1).sum() - len(cross))
    print(f"Ảnh gốc: {len(meta)}, hash trùng trong cùng tập: {same}, trùng khác tập: {len(cross)}")

    out = resolve(cfg, "runs") / "data_check"
    out.mkdir(parents=True, exist_ok=True)
    train_imgs = sorted((root / "images" / "train").glob("*.jpg"))
    for p in random.Random(cfg["seed"]).sample(train_imgs, min(20, len(train_imgs))):
        boxes, _ = read_yolo_labels(root / "labels" / "train" / f"{p.stem}.txt")
        cv2.imwrite(str(out / p.name), draw_yolo(cv2.imread(str(p)), boxes))
    print(f"Đã vẽ 20 ô mẫu vào {out}")

    for e in errors:
        print("LỖI:", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
