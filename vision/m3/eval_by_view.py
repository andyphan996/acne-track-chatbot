"""Đo M3 theo góc chụp: chính diện, thấy má trái, thấy má phải, cận cảnh (không đủ khuôn mặt).

    python -m vision.m3.eval_by_view --onnx vision/m3/weights/m3.onnx --out artifacts/m3_goc

Góc lấy từ điểm mốc MediaPipe (tracking.pose), không phải nhãn người gán. "Cận cảnh" là ảnh MediaPipe
không thấy mặt: ảnh cắt sát một vùng da, hoặc mặt quay quá nhiều.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
NO_FACE = "khong_thay_mat"


def locate(path: str) -> Path | None:
    """Đường dẫn trong dataset.csv -> tệp thật. Kaggle có hai kiểu gắn dữ liệu:
    /kaggle/input/<tên>/... và /kaggle/input/datasets/<chủ>/<tên>/..."""
    p = Path(path) if path.startswith("/") else ROOT / path
    if p.exists():
        return p
    if path.startswith("/kaggle/input/"):
        rest = path.removeprefix("/kaggle/input/")
        for owner in Path("/kaggle/input/datasets").glob("*"):
            if (owner / rest).exists():
                return owner / rest
    return None


def bootstrap_f1(y, p, labels, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [f1_score(y[i], p[i], labels=labels, average="macro", zero_division=0)
         for i in (rng.integers(len(y), size=len(y)) for _ in range(n))]
    return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def summarize(y: np.ndarray, pred: np.ndarray, sets: np.ndarray | None, group: np.ndarray, min_class: int = 5) -> dict:
    """Mỗi góc: số ảnh, độ chính xác, macro-F1 trên các lớp có >= min_class ảnh ở góc đó, độ phủ conformal."""
    out = {}
    for g in ["tat_ca", *sorted(set(group))]:
        m = np.ones(len(y), bool) if g == "tat_ca" else group == g
        labels = [c for c in sorted(set(y[m])) if (y[m] == c).sum() >= min_class]
        out[g] = {
            "n": int(m.sum()),
            "accuracy": round(float(accuracy_score(y[m], pred[m])), 3),
            "classes": labels,
            "macro_f1": round(float(f1_score(y[m], pred[m], labels=labels, average="macro", zero_division=0)), 3) if labels else None,
            "macro_f1_ci95": bootstrap_f1(y[m], pred[m], labels) if labels else None,
            "coverage": None if sets is None else round(float(np.mean([a in s for a, s in zip(y[m], sets[m])])), 3),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/m3/dataset.csv")
    ap.add_argument("--onnx", type=Path)
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    import cv2
    from PIL import Image, ImageOps

    from tracking.landmarks import detect_landmarks
    from tracking.pose import view_of, yaw_ratio
    from vision.m3.service import M3Service

    svc = M3Service(args.onnx)
    rows = [r for r in csv.DictReader(args.dataset.open(encoding="utf-8")) if r["split"] in args.splits.split(",")]
    done, missing = [], 0
    for r in rows:
        path = locate(r["path"])
        if path is None:
            missing += 1
            continue
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        bgr = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
        s = 1280 / max(bgr.shape[:2])
        lm = detect_landmarks(cv2.resize(bgr, None, fx=s, fy=s) if s < 1 else bgr)
        a, b = svc.predict(im), svc.predict(ImageOps.mirror(im))
        top = [max(x["acne_type_probs"], key=x["acne_type_probs"].get) for x in (a, b)]
        done.append({"path": r["path"], "split": r["split"], "source": r["source"], "label": r["label"],
                     "view": NO_FACE if lm is None else view_of(lm), "yaw": None if lm is None else round(yaw_ratio(lm), 3),
                     "pred": top[0], "pred_mirrored": top[1], "set": a["acne_type_set"], "probs": a["acne_type_probs"]})
    if missing > 0.02 * len(rows):
        raise SystemExit(f"Thiếu {missing}/{len(rows)} ảnh, số liệu sẽ sai lệch. Kiểm tra dữ liệu đã gắn.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.json").write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
    print(f"{len(done)} ảnh, thiếu {missing}")
    report = {}
    for split in args.splits.split(","):
        d = [x for x in done if x["split"] == split]
        if d:
            col = lambda k: np.array([x[k] for x in d])  # noqa: E731
            sets = np.empty(len(d), object)
            sets[:] = [x["set"] for x in d]
            report[split] = summarize(col("label"), col("pred"), sets, col("view"))
            report[split]["lat_guong_cung_ket_qua"] = round(float(np.mean(col("pred") == col("pred_mirrored"))), 3)
    (args.out / "metrics_by_view.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
