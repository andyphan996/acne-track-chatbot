"""Đo M1 (số tổn thương) và M2 (mức độ) theo góc mặt trên 292 ảnh test ACNE04.

    python -m data.download_acne04
    python -m vision.eval_by_view            # chạy tiếp được nếu bị dừng giữa chừng

Góc lấy từ điểm mốc MediaPipe (tracking.pose). Số đếm tính như KG8: không gồm đốm thâm, so với nhãn
chuyên gia Acne04-v2. Cũng đếm số ảnh qua cổng chất lượng của ứng dụng ở luật cũ (chỉ chính diện)
và luật mới (gửi đúng ô chính diện / má trái / má phải).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import cohen_kappa_score

from vision.common import ROOT, load_config, resolve, save_json
from vision.service import SEVERITY_KEYS, VisionService, open_image

NO_FACE = "khong_thay_mat"
FRONTAL = "chinh_dien"


def test_images(cfg: dict):
    """(tên, bytes, mức độ thật) của tập test, đọc từng dòng để không nạp cả bộ vào RAM."""
    import pyarrow.parquet as pq

    fold = f"fold_{cfg['split']['fold']}_split"
    for path in sorted(resolve(cfg, "raw_acne04").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=16, columns=["file_name", "image", "level", fold]
        ):
            for rec in batch.to_pylist():
                if rec[fold] == "test":
                    yield rec["file_name"], rec["image"]["bytes"], int(rec["level"])


def as_uploaded(data: bytes) -> np.ndarray:
    """Ảnh BGR như trình duyệt gửi lên: xoay theo EXIF, cạnh dài tối đa 2048 (frontend/image.js).

    Không dùng quality.decode: 35/292 ảnh gốc vượt 16 triệu điểm ảnh nên bị từ chối.
    """
    im = open_image(data)
    im.thumbnail((2048, 2048), Image.LANCZOS)
    return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])


def summarize(rows: list[dict]) -> dict:
    counted = [r for r in rows if r["true_count"] is not None]
    diff = np.array([r["count"] - r["true_count"] for r in counted], dtype=float)
    y, p = ([r[k] for r in rows] for k in ("true_level", "level"))
    out = {
        "n": len(rows),
        "n_count": len(counted),
        "true_count_mean": round(float(np.mean([r["true_count"] for r in counted])), 2)
        if counted
        else None,
        "count_mae": round(float(np.abs(diff).mean()), 2) if counted else None,
        "count_bias": round(float(diff.mean()), 2) if counted else None,
        "severity_accuracy": round(float(np.mean(np.equal(y, p))), 3),
        "severity_qwk": round(
            float(cohen_kappa_score(y, p, weights="quadratic", labels=range(4))), 3
        ),
        "severity_coverage": round(
            float(np.mean([r["true_level"] in r["level_set"] for r in rows])), 3
        ),
        "gate_old": sum(r["gate_old"] for r in rows),
        "gate_new": sum(r["gate_new"] for r in rows),
    }
    rng = np.random.default_rng(0)
    if counted:
        means = np.abs(diff)[rng.integers(len(diff), size=(2000, len(diff)))].mean(1)
        out["count_mae_ci95"] = np.percentile(means, [2.5, 97.5]).round(2).tolist()
    hit = np.equal(y, p)
    means = hit[rng.integers(len(hit), size=(2000, len(hit)))].mean(1)
    out["severity_accuracy_ci95"] = np.percentile(means, [2.5, 97.5]).round(3).tolist()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "m12_theo_goc")
    ap.add_argument("--limit", type=int, help="chỉ chạy vài ảnh đầu để thử")
    args = ap.parse_args()

    import cv2

    from backend import quality
    from data.prepare_acne04 import load_v2
    from tracking.landmarks import detect_landmarks
    from tracking.pose import view_of, yaw_ratio

    cfg = load_config()
    truth = load_v2(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "predictions.jsonl"
    rows = [json.loads(x) for x in cache.read_text("utf-8").splitlines()] if cache.exists() else []
    done = {r["image"] for r in rows}
    svc = VisionService()
    with cache.open("a", encoding="utf-8") as f:
        for i, (name, data, level) in enumerate(test_images(cfg), 1):
            if args.limit and i > args.limit:
                break
            if name in done:
                continue
            bgr = as_uploaded(data)
            s = min(1.0, 1280 / max(bgr.shape[:2]))
            lm = detect_landmarks(cv2.resize(bgr, None, fx=s, fy=s) if s < 1 else bgr)
            view = NO_FACE if lm is None else view_of(lm)
            asked = FRONTAL if view == NO_FACE else view
            old = quality.check(bgr)
            new = old if asked == FRONTAL else quality.check(bgr, asked)
            pred = svc.predict(data)
            row = {
                "image": name,
                "view": view,
                "yaw": None if lm is None else round(yaw_ratio(lm), 3),
                "true_level": level,
                "level": SEVERITY_KEYS.index(pred["severity"]),
                "level_set": [SEVERITY_KEYS.index(k) for k in pred["severity_set"]],
                "true_count": len(truth[name]) if name in truth else None,
                "count": sum(pred["counts_by_type"].values()),
                "gate_old": old["ok"],
                "gate_new": new["ok"],
                "gate_issues": [x["code"] for x in new["issues"]],
            }
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if len(rows) % 20 == 0:
                print(f"{len(rows)} ảnh", flush=True)
    groups = {"tat_ca": rows}
    for r in rows:
        groups.setdefault(r["view"], []).append(r)
    report = {k: summarize(v) for k, v in groups.items()}
    save_json(report, args.out / "metrics_by_view.json")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
