"""TH12 - Hai lần chụp cùng một khuôn mặt: hệ thống có báo nhầm tổn thương mới không?

Mỗi ảnh ACNE04 được "chụp lại" hai kiểu (sáng hơn 10%, nhỏ hơn 10%). Da không đổi, nên mọi
nốt/nang mới hay kết luận "xấu đi" đều là báo nhầm. Có hai cách đo:
- "val"/"test": ghép theo tỉ lệ đã biết, chỉ gồm phần sai do M1 và bộ phân loại (để chọn ngưỡng).
- "tracking": đi qua tracking.compare thật ở ngưỡng trong config, gồm cả sai số căn chỉnh và mức đỏ.

Dùng để chọn types.nodule_min_prob trên VAL: macro-F1 không giảm quá F1_TOLERANCE so với không đặt
ngưỡng, rồi lấy mức ít nốt/nang mới sai nhất. TEST chỉ báo số ở ngưỡng đang ghi trong config.

Chạy: python -m vision.eval_revisit   ->  runs/types/revisit_eval.json
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

from tracking.compare import compare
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
from vision.face_window import crop_to_face, find_landmarks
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


def revisits(im: Image.Image):
    """(ảnh lần một, [(kiểu, ảnh lần hai)])"""
    im = im.copy()
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    w, h = im.size
    again = {
        "sang_hon": ImageEnhance.Brightness(im).enhance(1.1),
        "nho_hon": im.resize((w * 9 // 10, h * 9 // 10)),
    }
    return _jpeg(im), [(k, _jpeg(v)) for k, v in again.items()]


def revisit_pairs(run, det, m1_cfg: dict, files: list, margin: float) -> list:
    """[(xác suất 1, xác suất 2, hộp 1, hộp 2 đã quy về ảnh 1, khoảng ghép tối đa)]."""

    def look(im):
        im, (dx, dy) = crop_to_face(im, find_landmarks(np.asarray(im)), margin)
        b = np.asarray(detect_lesions(det, im, m1_cfg).boxes, dtype=float).reshape(-1, 4)
        return classify_lesions(run, im, b), b + [dx, dy, dx, dy]

    out = []
    for path in files:
        with Image.open(path) as src:
            first, again = revisits(src.convert("RGB"))
        pa, a = look(first)
        for _, second in again:
            pb, b = look(second)
            max_dist = MATCH_MAX_DIST_DIAG * float(np.hypot(*first.size))
            out.append((pa, pb, a, b * (first.width / second.width), max_dist))
    return out


def through_tracking(svc, files: list) -> dict:
    """Cùng phép thử nhưng qua predict() và tracking.compare thật."""

    def bgr(im):
        return np.asarray(im)[:, :, ::-1].copy()

    keys = ("revisits", "aligned", "false_worse", "false_worse_aligned", "base", "persisted")
    out = {}
    for path in files:
        with Image.open(path) as src:
            first, again = revisits(src.convert("RGB"))
        a = svc.predict(first)["lesions"]
        for kind, second in again:
            r = compare(bgr(first), bgr(second), a, svc.predict(second)["lesions"], 14, False)
            c, worse = out.setdefault(kind, dict.fromkeys(keys, 0)), r["status"] == "xau_di"
            add = (1, r["aligned"], worse, worse and r["aligned"], r["base_count"], r["persisted"])
            for k, v in zip(keys, add, strict=True):
                c[k] += int(v)
    return out


def score(labelled: dict, pairs: list, threshold: float, dark: float = 0.0) -> dict:
    by_source = {s: summary(p, y, threshold, dark) for s, (p, y) in labelled.items()}
    new_nodules, worse, nodules, total = 0, 0, 0, 0
    for pa, pb, a, b, max_dist in pairs:
        ta, tb = assign_types(pa, threshold, dark), assign_types(pb, threshold, dark)
        # đốm thâm nằm ở dark_spots, không vào module theo dõi
        a, ta, b, tb = a[ta != DARK], ta[ta != DARK], b[tb != DARK], tb[tb != DARK]
        m = match_lesions(a, b, max_dist)
        fake = int(sum(tb[j] == NODULE for j in m.new))
        st = decide_status(StatusInput(WEIGHTS[ta].sum(), WEIGHTS[tb].sum(), fake))
        new_nodules, worse = new_nodules + fake, worse + (st.status == "xau_di")
        nodules, total = nodules + int((ta == NODULE).sum()), total + len(ta)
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
                run,
                det,
                svc.m1_cfg,
                [images / f for f in meta[meta["subset"] == s].file_name],
                cfg["face_margin"]["m1"],
            ),
        )
        for s in ("val", "test")
    }
    dark, used = cfg["types"]["dark_min_prob"], cfg["types"]["nodule_min_prob"]
    val = {t: score(*data["val"], t, dark) for t in THRESHOLDS}
    report = {
        "rule": f"macro-F1 val giảm không quá {F1_TOLERANCE}, rồi ít nốt/nang mới sai nhất",
        "tracking_thresholds": {"worsen_rel": WORSEN_REL, "min_abs_change": MIN_ABS_CHANGE},
        "best_on_val": pick(val),
        "in_config": used,
        "dark_min_prob": dark,
        "val": {str(t): r for t, r in val.items()},
        "test": {str(t): score(*data["test"], t, dark) for t in (0.0, used)},
    }
    for s in ("val", "test"):
        files = [images / f for f in meta[meta["subset"] == s]["file_name"]]
        report[f"tracking_{s}"] = through_tracking(svc, files)
        print("tracking", s, report[f"tracking_{s}"], flush=True)
    save_json(report, resolve(cfg, "runs") / "types" / "revisit_eval.json")
    for s in ("val", "test"):
        for t, r in report[s].items():
            print(s, t, {k: round(v, 4) for k, v in r.items() if not isinstance(v, dict)})
    print("Chọn trên val:", report["best_on_val"], "| đang dùng:", used)


if __name__ == "__main__":
    main()
