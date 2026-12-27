"""TH7 - Kết hợp phân độ: số đếm M1 (luật Hayashi) + xác suất M2 -> Logistic Regression.

So sánh 3 cách trên tập test ACNE04: (1) luật Hayashi từ số đếm M1, (2) M2, (3) kết hợp.
Logistic Regression CHỈ fit trên tập val (không đụng tập test). Cần chạy trước:
vision.eval_m1 (ghi runs/m1_*_counts.csv) và vision.m2_service_probs
(ghi runs/m2/m2_*_service_probs.csv: xác suất M2 theo đúng đường dịch vụ, có cắt khung mặt).

Chạy: python -m vision.fuse_grade
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from vision.common import hayashi_grade, load_config, resolve, save_json
from vision.conformal import evaluate_sets, ordinal_calibrate, ordinal_sets
from vision.m2_service_probs import m2_stamp


def features(df: pd.DataFrame) -> np.ndarray:
    p = df[[f"p{k}" for k in range(4)]].to_numpy()
    logc = np.log1p(df["pred_count"].to_numpy())[:, None]
    return np.hstack([p, logc])


def score(y, pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "mae_grade": float(np.abs(np.asarray(pred) - np.asarray(y)).mean()),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def load(subset: str, runs) -> pd.DataFrame:
    c = pd.read_csv(runs / f"m1_{subset}_counts.csv")[["file_name", "level", "pred_count"]]
    probs = runs / "m2" / f"m2_{subset}_service_probs.csv"
    p = pd.read_csv(probs).drop(columns=["level"])
    df = c.merge(p, on="file_name", how="inner", validate="one_to_one")
    assert len(df) == len(c), f"{subset}: lệch số ảnh giữa M1 và M2"
    return df


def main() -> None:
    cfg = load_config()
    runs, models_dir = resolve(cfg, "runs"), resolve(cfg, "models")
    made = runs / "m2" / "m2_service_eval.json"
    made = json.loads(made.read_text("utf-8")) if made.exists() else {}
    if made.get("stamp") != m2_stamp(cfg) or not {"val", "test"} <= made.keys():
        raise SystemExit(
            "Xác suất M2 không khớp trọng số hiện tại: python -m vision.m2_service_probs"
        )
    val, test = load("val", runs), load("test", runs)
    bounds = json.loads((models_dir / "m1_hayashi.json").read_text("utf-8"))["upper_bounds"]

    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(features(val), val["level"])  # chỉ fit trên val
    fused_val = clf.predict_proba(features(val))
    fused_test = clf.predict_proba(features(test))

    y = test["level"].to_numpy()
    hay = test["pred_count"].map(lambda c: hayashi_grade(c, bounds)).to_numpy()
    m2 = test[[f"p{k}" for k in range(4)]].to_numpy().argmax(1)
    majority = np.full_like(y, np.bincount(val["level"]).argmax())
    alpha = cfg["m2"]["conformal_alpha"]
    q = ordinal_calibrate(fused_val, val["level"].to_numpy(), alpha)
    report = {
        "n_val": len(val),
        "n_test": len(test),
        "hayashi_bounds": bounds,
        "test": {
            "majority_baseline": score(y, majority),
            "hayashi_m1": score(y, hay),
            "m2_convnext": score(y, m2),
            "fusion_logreg": score(y, fused_test.argmax(1)),
        },
        "fusion_conformal_ordinal": {
            "alpha": alpha,
            "qhat": q,
            **evaluate_sets(ordinal_sets(fused_test, q), y),
        },
    }
    # độ phủ theo từng mức: độ phủ chung 90% không đảm bảo mức nào cũng 90%
    sets = ordinal_sets(fused_test, q)
    report["coverage_by_level"] = {
        str(k): float(np.mean([k in s for s, t in zip(sets, y, strict=True) if t == k]))
        for k in range(4)
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    m1 = json.loads((runs / "m1_eval.json").read_text("utf-8"))
    save_json(  # đầu vào --reference-m12 của realset.evaluate (KG8)
        {
            "count_mae": m1["count_test"]["mae"],
            "qwk": report["test"]["fusion_logreg"]["qwk"],
            "severity_coverage": report["fusion_conformal_ordinal"]["coverage"],
            "note": "test ACNE04 fold 0; count_mae tính trên mọi tổn thương M1, gồm cả đốm thâm",
        },
        runs / "m12_test_metrics.json",
    )
    save_json(report, runs / "grade_fusion_eval.json")
    with open(models_dir / "grade_fusion_logreg.pkl", "wb") as f:
        pickle.dump(clf, f)
    save_json(
        {"method": "ordinal", "qhat": q, "alpha": alpha}, models_dir / "grade_fusion_conformal.json"
    )


if __name__ == "__main__":
    main()
