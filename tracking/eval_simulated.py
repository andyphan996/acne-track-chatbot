"""KG7 – đánh giá module theo dõi trên box tổn thương THẬT (ACNE04 / ACNE04-v2) với các ca mô phỏng có đáp án.

    python -m tracking.eval_simulated --coco path/to/annotations.json [--coco ...] [--voc dir_xml]
    python -m tracking.eval_simulated --synthetic 300     # không có dữ liệu: box tổng hợp

Mỗi ảnh có >= 6 tổn thương sinh 4 ca, đều kèm một phép đổi pose ngẫu nhiên (xoay ±15°,
phóng 0,85–1,2, dịch ±30 px), nhiễu điểm mốc ~1 px và nhiễu box ±2 px (giống sai số của M1):
    cai_thien     : xoá ngẫu nhiên 30–60% tổn thương
    xau_di        : thêm 30–60% tổn thương mới, hoặc thêm 1 nốt
    on_dinh       : giữ nguyên (chỉ có nhiễu)
    khong_dap_ung : giữ nguyên, đang điều trị, 60 ngày
Đo: độ chính xác trạng thái (ma trận nhầm lẫn), precision / recall của ghép cặp.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

from tracking.alignment import apply_boxes, apply_points
from tracking.compare import compare
from tracking.sim import landmarks_for_box, similarity

STATUSES = ["cai_thien", "on_dinh", "khong_dap_ung", "xau_di"]


def _type_of(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("comedo", "blackhead", "whitehead")):
        return "comedone"
    if "pustul" in n:
        return "pustule"
    if any(k in n for k in ("nodul", "cyst")):
        return "nodule"
    return "papule"


def load_coco(path: Path) -> list[list[dict]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    cats = {c["id"]: c.get("name", "") for c in d.get("categories", [])}
    by_img: dict = {}
    for a in d.get("annotations", []):
        if "bbox" in a:
            x, y, w, h = a["bbox"]
        elif "coordinates" in a and "radius" in a:  # ACNE04-v2: tâm + bán kính
            (cx, cy), r = a["coordinates"], float(a["radius"])
            x, y, w, h = cx - r, cy - r, 2 * r, 2 * r
        else:
            continue
        if w <= 1 or h <= 1:
            continue
        name = cats.get(a.get("category_id"), a.get("class_name", ""))
        by_img.setdefault(a["image_id"], []).append({"box": [x, y, x + w, y + h], "type": _type_of(name)})
    return list(by_img.values())


def load_voc(folder: Path) -> list[list[dict]]:
    out = []
    for f in sorted(Path(folder).rglob("*.xml")):
        les = []
        for obj in ET.parse(f).getroot().iter("object"):
            bb = obj.find("bndbox")
            if bb is None:
                continue
            x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            if x2 > x1 + 1 and y2 > y1 + 1:
                les.append({"box": [x1, y1, x2, y2], "type": _type_of(obj.findtext("name", ""))})
        if les:
            out.append(les)
    return out


def synthetic_images(n: int, seed: int = 0) -> list[list[dict]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(8, 40))
        c = rng.uniform([200, 190], [400, 490], size=(k, 2))
        s = rng.uniform(4, 9, size=k)
        out.append([{"box": [x - r, y - r, x + r, y + r], "type": str(rng.choice(["comedone", "papule", "pustule"], p=[.4, .4, .2]))}
                    for (x, y), r in zip(c, s)])
    return out


def _face_box(boxes: np.ndarray) -> list[float]:
    x1, y1 = boxes[:, :2].min(0)
    x2, y2 = boxes[:, 2:].max(0)
    padx, pady = (x2 - x1) * 0.15 + 10, (y2 - y1) * 0.15 + 10
    return [x1 - padx, y1 - pady, x2 + padx, y2 + pady]


def _random_new(boxes: np.ndarray, face, n: int, rng, min_gap: float) -> list[list[float]]:
    """Box mới ở chỗ trống trên mặt, cách các box cũ ít nhất `min_gap` để có đáp án ghép cặp rõ ràng."""
    centers = list((boxes[:, :2] + boxes[:, 2:]) / 2)
    size = float(np.median(boxes[:, 2] - boxes[:, 0]))
    out = []
    for _ in range(n * 50):
        if len(out) == n:
            break
        p = rng.uniform(face[:2], face[2:])
        if all(np.linalg.norm(p - c) >= min_gap for c in centers):
            centers.append(p)
            out.append([p[0] - size / 2, p[1] - size / 2, p[0] + size / 2, p[1] + size / 2])
    return out


def make_case(lesions: list[dict], scenario: str, rng, miss_rate: float = 0.0, fp_rate: float = 0.0) -> dict:
    boxes = np.array([l["box"] for l in lesions], float)
    face = _face_box(boxes)
    lm_base = landmarks_for_box(face)
    iod = float(np.linalg.norm(lm_base[263] - lm_base[33]))
    n = len(lesions)

    keep = np.arange(n)
    added: list[dict] = []
    days, treat = None, False
    if scenario == "cai_thien":
        drop = rng.choice(n, size=max(2, int(round(n * rng.uniform(0.3, 0.6)))), replace=False)
        keep = np.setdiff1d(keep, drop)
    elif scenario == "xau_di":
        if rng.random() < 0.5:
            new_boxes = _random_new(boxes, face, max(2, int(round(n * rng.uniform(0.3, 0.6)))), rng, 0.12 * iod)
            added = [{"box": b, "type": "papule"} for b in new_boxes]
        else:
            added = [{"box": b, "type": "nodule"} for b in _random_new(boxes, face, 1, rng, 0.12 * iod)]
    elif scenario == "khong_dap_ung":
        days, treat = 60, True

    m = similarity(rng.uniform(-15, 15), rng.uniform(0.85, 1.2), rng.uniform(-30, 30), rng.uniform(-30, 30),
                   center=((face[0] + face[2]) / 2, (face[1] + face[3]) / 2))
    lm_new = apply_points(m, lm_base) + rng.normal(0, 1.0, lm_base.shape)
    # Lỗi của bộ phát hiện M1 ở lần chụp mới: bỏ sót (miss) và báo nhầm (false positive).
    if miss_rate > 0:
        keep = keep[rng.random(len(keep)) >= miss_rate]
        added = [a for a in added if rng.random() >= miss_rate]
    fps = []
    if fp_rate > 0:
        n_fp = rng.binomial(n, fp_rate)
        fps = [{"box": b, "type": "papule"} for b in _random_new(boxes, face, n_fp, rng, 0.12 * iod)]

    src = [lesions[i] for i in keep] + added + fps
    nb = apply_boxes(m, np.array([l["box"] for l in src], float).reshape(-1, 4))
    nb += rng.uniform(-2, 2, nb.shape)  # nhiễu vị trí box của bộ phát hiện
    nb[:, 2] = np.maximum(nb[:, 2], nb[:, 0] + 2)  # giữ box hợp lệ khi box rất nhỏ
    nb[:, 3] = np.maximum(nb[:, 3], nb[:, 1] + 2)
    new_lesions = [{**l, "box": b.tolist()} for l, b in zip(src, nb)]
    truth_pairs = {(int(i), j) for j, i in enumerate(keep)}
    return {"base": lesions, "new": new_lesions, "lm_base": lm_base, "lm_new": lm_new,
            "days": days, "treat": treat, "truth_pairs": truth_pairs, "n_true_new": len(added)}


def evaluate(images: list[list[dict]], seed: int = 0, min_lesions: int = 6,
             miss_rate: float = 0.0, fp_rate: float = 0.0) -> dict:
    rng = np.random.default_rng(seed)
    conf = Counter()
    tp = n_pred = n_true = 0
    new_err = []
    n_imgs = 0
    for lesions in images:
        if len(lesions) < min_lesions:
            continue
        n_imgs += 1
        for sc in STATUSES:
            case = make_case(lesions, sc, rng, miss_rate, fp_rate)
            out, pairs = _run(case)
            conf[(sc, out["status"])] += 1
            tp += len(pairs & case["truth_pairs"])
            n_pred += len(pairs)
            n_true += len(case["truth_pairs"])
            new_err.append(abs(out["new"] - case["n_true_new"]))
    total = sum(conf.values())
    acc = sum(v for (a, b), v in conf.items() if a == b) / max(total, 1)
    return {
        "n_images": n_imgs,
        "n_cases": total,
        "status_accuracy": acc,
        "per_status_recall": {s: conf[(s, s)] / max(sum(v for (a, _), v in conf.items() if a == s), 1) for s in STATUSES},
        "confusion": {f"{a}->{b}": v for (a, b), v in sorted(conf.items())},
        "match_precision": tp / max(n_pred, 1),
        "match_recall": tp / max(n_true, 1),
        "new_count_mae": float(np.mean(new_err)) if new_err else None,
    }


def _run(case):
    """Gọi compare và lấy lại các cặp ghép (chạy lại matching với cùng tham số để đo precision/recall)."""
    from tracking import config
    from tracking.alignment import estimate_transform
    from tracking.matching import match_lesions
    from tracking.regions import FaceFrame

    out = compare(None, None, case["base"], case["new"], case["days"], case["treat"],
                  base_landmarks=case["lm_base"], new_landmarks=case["lm_new"],
                  treatment_days=case["days"] if case["treat"] else None)
    m = estimate_transform(case["lm_new"], case["lm_base"])
    nb = apply_boxes(m, np.array([l["box"] for l in case["new"]], float).reshape(-1, 4))
    bb = np.array([l["box"] for l in case["base"]], float)
    mr = match_lesions(bb, nb, config.MATCH_MAX_DIST_IOD * FaceFrame(case["lm_base"]).iod)
    return out, set(mr.pairs)


def to_markdown(r: dict, source: str) -> str:
    lines = [f"# KG7 – đánh giá module theo dõi trên ca mô phỏng ({source})", "",
             f"Số ảnh: {r['n_images']} · số ca: {r['n_cases']}", "",
             f"- Độ chính xác trạng thái: **{r['status_accuracy']:.3f}**",
             f"- Ghép cặp: precision **{r['match_precision']:.3f}**, recall **{r['match_recall']:.3f}**",
             f"- Sai số số tổn thương mới (MAE): {r['new_count_mae']:.2f}", "",
             "| Trạng thái thật | Recall |", "|---|---|"]
    lines += [f"| {s} | {v:.3f} |" for s, v in r["per_status_recall"].items()]
    lines += ["", "Nhầm lẫn (thật->đoán: số ca): " + ", ".join(f"{k}: {v}" for k, v in r["confusion"].items() if k.split('->')[0] != k.split('->')[1])]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", nargs="*", type=Path, default=[])
    ap.add_argument("--voc", nargs="*", type=Path, default=[])
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=600)
    ap.add_argument("--out", type=Path, default=Path("artifacts/kg7"))
    args = ap.parse_args(argv)

    images, src = [], []
    for c in args.coco:
        images += load_coco(c)
        src.append(c.name)
    for v in args.voc:
        images += load_voc(v)
        src.append(v.name)
    if not images:
        images = synthetic_images(args.synthetic or 300)
        src = ["box tổng hợp"]
    images = images[: args.max_images]
    r = evaluate(images)
    md = to_markdown(r, ", ".join(src))

    # Độ bền theo lỗi của M1: bỏ sót / báo nhầm ở lần chụp mới
    sweep = []
    for miss, fp in ((0.1, 0.0), (0.2, 0.0), (0.0, 0.1), (0.1, 0.1), (0.2, 0.2)):
        rr = evaluate(images, miss_rate=miss, fp_rate=fp)
        sweep.append({"miss_rate": miss, "fp_rate": fp, **rr})
    md += "\n## Độ bền khi M1 bỏ sót / báo nhầm tổn thương (ở lần chụp mới)\n\n"
    md += "| Bỏ sót | Báo nhầm | Độ chính xác trạng thái | " + " | ".join(f"Recall {s}" for s in STATUSES) + " | Precision ghép | Recall ghép |\n"
    md += "|---|---|---|" + "---|" * len(STATUSES) + "---|---|\n"
    for s in sweep:
        md += (f"| {s['miss_rate']:.0%} | {s['fp_rate']:.0%} | {s['status_accuracy']:.3f} | "
               + " | ".join(f"{s['per_status_recall'][k]:.3f}" for k in STATUSES)
               + f" | {s['match_precision']:.3f} | {s['match_recall']:.3f} |\n")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval_simulated.json").write_text(json.dumps({"clean": r, "sweep": sweep}, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "eval_simulated.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
