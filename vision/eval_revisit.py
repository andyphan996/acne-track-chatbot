"""TH12 - Hai lần chụp cùng một khuôn mặt: hệ thống có báo nhầm tổn thương mới không?

Mỗi ảnh ACNE04 được "chụp lại" hai kiểu (sáng hơn 10%, nhỏ hơn 10%). Da không đổi, nên mọi
nốt/nang mới hay kết luận "xấu đi" đều là báo nhầm. Hai ảnh được ghép theo tỉ lệ đã biết: chỉ đo
phần sai do M1 và bộ phân loại, không tính sai số căn chỉnh của module theo dõi.

Dùng để chọn types.nodule_min_prob trên VAL: macro-F1 không giảm quá F1_TOLERANCE so với không đặt
ngưỡng, rồi lấy mức ít nốt/nang mới sai nhất. TEST chỉ báo số ở ngưỡng đang ghi trong config.

Chạy: python -m vision.eval_revisit   ->  runs/types/revisit_eval.json
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from tracking.config import (
    DEFAULT_LESION_WEIGHT,
    LESION_WEIGHTS,
    MATCH_MAX_DIST_DIAG,
    MIN_ABS_CHANGE,
    WORSEN_REL,
)
from tracking.matching import match_lesions
from tracking.status import StatusInput, decide_status
from vision.common import load_config, resolve, save_json
from vision.lesion_types import COUNT_TYPES, DARK_SPOT, TYPES, assign_types, classify_lesions
from vision.m1_infer import detect_lesions
from vision.train_types import summary

THRESHOLDS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8)
F1_TOLERANCE = 0.005
MAX_SIDE = 1600
NODULE, DARK = TYPES.index("nodule"), TYPES.index(DARK_SPOT)
WEIGHTS = np.array([*(LESION_WEIGHTS.get(t, DEFAULT_LESION_WEIGHT) for t in COUNT_TYPES), 0.0])


def _jpeg(im: Image.Image) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return Image.open(buf).convert("RGB")


def labelled_probs(run, cfg: dict, subset: str) -> dict:
    """{nguồn: (xác suất, nhãn)} trên tâm hộp do người gán nhãn."""
    root = resolve(cfg, "acne6_root")
    df = pd.read_csv(root / "boxes.csv")
    out = {}
    for src, g in df[df["subset"] == subset].groupby("source"):
        p, y = [], []
        for fname, k in g.groupby("file"):
            with Image.open(root / "images" / fname) as im:
                p.append(
                    classify_lesions(run, im.convert("RGB"), k[["x0", "y0", "x1", "y1"]].to_numpy())
                )
            y += [TYPES.index(t) for t in k["type"]]
        out[src] = np.concatenate(p), np.array(y)
    return out


def revisit_pairs(run, det, m1_cfg: dict, files: list) -> list:
    """[(xác suất lần 1, xác suất lần 2, kết quả ghép)] cho từng ảnh và từng kiểu chụp lại."""
    out = []
    for path in files:
        with Image.open(path) as src:
            im = src.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        w, h = im.size
        first = _jpeg(im)
        a = np.asarray(detect_lesions(det, first, m1_cfg).boxes, dtype=float).reshape(-1, 4)
        pa = classify_lesions(run, first, a)
        for again in (
            ImageEnhance.Brightness(im).enhance(1.1),
            im.resize((w * 9 // 10, h * 9 // 10)),
        ):
            second = _jpeg(again)
            b = np.asarray(detect_lesions(det, second, m1_cfg).boxes, dtype=float).reshape(-1, 4)
            pb = classify_lesions(run, second, b)
            max_dist = MATCH_MAX_DIST_DIAG * float(np.hypot(w, h))
            out.append((pa, pb, match_lesions(a, b * (w / second.width), max_dist)))
    return out


def score(labelled: dict, pairs: list, threshold: float) -> dict:
    by_source = {s: summary(p, y, threshold) for s, (p, y) in labelled.items()}
    new_nodules, worse, nodules, total = 0, 0, 0, 0
    for pa, pb, m in pairs:
        ta, tb = assign_types(pa, threshold), assign_types(pb, threshold)
        fake = int(sum(tb[j] == NODULE for j in m.new))
        st = decide_status(StatusInput(WEIGHTS[ta].sum(), WEIGHTS[tb].sum(), fake))
        new_nodules, worse = new_nodules + fake, worse + (st.status == "xau_di")
        nodules, total = nodules + int((ta == NODULE).sum()), total + int((ta != DARK).sum())
    return {
        "mean_macro_f1": float(np.mean([m["macro_f1"] for m in by_source.values()])),
        "revisits": len(pairs),
        "false_new_nodules": new_nodules,
        "false_worse": worse,
        "nodule_share_of_active": nodules / max(1, total),
        **{
            s: {k: m[k] for k in ("n", "accuracy", "macro_f1", "per_type")}
            for s, m in by_source.items()
        },
    }


def pick(results: dict[float, dict]) -> float:
    floor = results[0.0]["mean_macro_f1"] - F1_TOLERANCE
    ok = [t for t, r in results.items() if r["mean_macro_f1"] >= floor]
    return min(ok, key=lambda t: (results[t]["false_new_nodules"], t))


def main() -> None:
    from ultralytics import YOLO

    from vision.service import VisionService

    cfg = load_config()
    svc = VisionService(prefer_onnx=False)
    run, det = svc.types_run, YOLO(str(resolve(cfg, "models") / "m1_lesion_yolo11s.pt"))
    meta = pd.read_csv(resolve(cfg, "metadata"))
    images = resolve(cfg, "metadata").parent / "images"
    data = {
        s: (
            labelled_probs(run, cfg, s),
            revisit_pairs(
                run, det, svc.m1_cfg, [images / f for f in meta[meta["subset"] == s].file_name]
            ),
        )
        for s in ("val", "test")
    }
    val = {t: score(*data["val"], t) for t in THRESHOLDS}
    used = cfg["types"]["nodule_min_prob"]
    report = {
        "rule": f"macro-F1 val giảm không quá {F1_TOLERANCE}, rồi ít nốt/nang mới sai nhất",
        "tracking_thresholds": {"worsen_rel": WORSEN_REL, "min_abs_change": MIN_ABS_CHANGE},
        "best_on_val": pick(val),
        "in_config": used,
        "val": {str(t): r for t, r in val.items()},
        "test": {str(t): score(*data["test"], t) for t in (0.0, used)},
    }
    save_json(report, resolve(cfg, "runs") / "types" / "revisit_eval.json")
    for s in ("val", "test"):
        for t, r in report[s].items():
            print(s, t, {k: round(v, 4) for k, v in r.items() if not isinstance(v, dict)})
    print("Chọn trên val:", report["best_on_val"], "| đang dùng:", used)


if __name__ == "__main__":
    main()
