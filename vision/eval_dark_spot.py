"""Chọn types.dark_min_prob trên VAL: khi nào mới gọi một tổn thương là đốm thâm.

Nhãn mức độ của ACNE04 đếm cả những nốt mà bộ dữ liệu 6 loại (hf) ghi là "đốm thâm", nên bộ phân
loại hay giấu mụn khỏi số đếm. "Tranh chấp" = đốm thâm của hf có tâm nằm trong hộp gốc ACNE04.

Quy tắc (đặt trước khi xem số): ít hộp gốc ACNE04 bị gọi là đốm thâm nhất, với điều kiện
1. macro-F1 của 4 loại mụn (bỏ nhãn tranh chấp, trung bình hai nguồn) giảm không quá 0,005;
2. độ nhạy trên đốm thâm KHÔNG tranh chấp giảm không quá 0,10.

Chạy: python -m vision.eval_dark_spot  ->  runs/types/dark_spot_eval.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import f1_score

from vision.common import load_config, resolve, save_json
from vision.lesion_types import DARK_SPOT, TYPES, assign_types, classify_lesions

THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)
F1_TOLERANCE, RECALL_TOLERANCE = 0.005, 0.10
DARK = TYPES.index(DARK_SPOT)


def probs(run, folder, groups) -> list[np.ndarray]:
    out = []
    for name, boxes in groups:
        with Image.open(folder / name) as im:
            out.append(classify_lesions(run, ImageOps.exif_transpose(im).convert("RGB"), boxes))
    return out


def inside(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes) or not len(points):
        return np.zeros(len(points), dtype=bool)
    lo, hi = boxes[None, :, :2], boxes[None, :, 2:]
    return ((points[:, None] >= lo) & (points[:, None] <= hi)).all(-1).any(1)


def pick(rows: dict[float, dict]) -> float:
    base = rows[0.0]
    ok = [
        t
        for t, r in rows.items()
        if r["macro_f1_active"] >= base["macro_f1_active"] - F1_TOLERANCE
        and r["dark_recall_clean"] >= base["dark_recall_clean"] - RECALL_TOLERANCE
    ]
    return min(ok, key=lambda t: (rows[t]["acne04_called_dark"], t))


def main() -> None:
    from vision.service import VisionService

    cfg = load_config()
    run = VisionService._classifier(resolve(cfg, "models") / "lesion_type_convnext_t.pth")
    meta = pd.read_csv(resolve(cfg, "metadata")).set_index("file_name")
    root = resolve(cfg, "acne6_root")
    df = pd.read_csv(root / "boxes.csv")
    df = df[(df["subset"] == "val") & df["source"].isin(["hf", "scu"])].reset_index(drop=True)
    xyxy = ["x0", "y0", "x1", "y1"]

    def original(name: str) -> np.ndarray:
        return np.array(json.loads(meta.loc[name, "boxes_original"]), dtype=float).reshape(-1, 4)

    val = meta[meta["subset"] == "val"].index
    p_orig = np.concatenate(
        probs(run, resolve(cfg, "images"), [(n, original(n)) for n in val if len(original(n))])
    )
    p, y, src, disputed = [], [], [], []
    for (s, f), g in df.groupby(["source", "file"]):
        b = g[xyxy].to_numpy()
        p += probs(run, root / "images", [(f, b)])
        y += [TYPES.index(t) for t in g["type"]]
        src += [s] * len(g)
        name, hit = g["source_name"].iloc[0], np.zeros(len(g), dtype=bool)
        if s == "hf" and name in meta.index:
            with Image.open(root / "images" / f) as im:  # bản lưu đã thu về cạnh dài 2048 px
                scale = im.width / meta.loc[name, "width"]
                same_shape = abs(im.height - meta.loc[name, "height"] * scale) <= 2
            if same_shape:
                hit = inside((b[:, :2] + b[:, 2:]) / 2, original(name) * scale)
        disputed += list(hit)
    p, y, src = np.concatenate(p), np.array(y), np.array(src)
    disputed = np.array(disputed) & (y == DARK)
    low, rows = cfg["types"]["nodule_min_prob"], {}
    for t in THRESHOLDS:
        k, f1 = assign_types(p, low, t), []
        for s in ("hf", "scu"):
            m = (src == s) & ~disputed
            f1.append(f1_score(y[m], k[m], labels=range(DARK), average="macro", zero_division=0))
        clean = (y == DARK) & ~disputed
        rows[t] = {
            "macro_f1_active": float(np.mean(f1)),
            "f1_hf": f1[0],
            "f1_scu": f1[1],
            "dark_recall_clean": float((k[clean] == DARK).mean()),
            "acne04_called_dark": float((assign_types(p_orig, low, t) == DARK).mean()),
            "scu_acne_called_dark": float((k[src == "scu"] == DARK).mean()),
        }
        print(t, {a: round(b, 4) for a, b in rows[t].items()}, flush=True)
    report = {
        "rule": __doc__.split("Quy tắc")[1].split("Chạy:")[0].strip(),
        "n_acne04_boxes": len(p_orig),
        "n_dark_labels": int((y == DARK).sum()),
        "n_disputed": int(disputed.sum()),
        "best_on_val": pick(rows),
        "val": {str(t): r for t, r in rows.items()},
    }
    print({k: v for k, v in report.items() if k.startswith(("n_", "best"))})
    save_json(report, resolve(cfg, "runs") / "types" / "dark_spot_eval.json")


if __name__ == "__main__":
    main()
