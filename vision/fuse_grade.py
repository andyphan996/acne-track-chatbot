"""TH7 - Kết hợp phân độ: số tổn thương đang hoạt động (M1, luật Hayashi) + xác suất M2.

Ba cách trên tập test ACNE04: (1) luật Hayashi từ số đếm, (2) M2, (3) kết hợp (Logistic Regression).
Tập để fit và tập để hiệu chỉnh tách riêng:
- train: fit bản kết hợp, bằng dự đoán K-fold (ảnh nào cũng do M2 chưa học ảnh đó dự đoán).
  Cũng trên tập này, giả lập nhiều lần để chọn cách chia nhóm conformal.
- val: hiệu chỉnh conformal và ngưỡng Hayashi. Không dùng để fit hay chọn cách chia nhóm, nhưng
  trước đó đã dùng để chọn ngưỡng của M1 và công thức train M2, nên độ phủ thật phải xem ở test.
- test: chỉ báo số, một lần.

Quy tắc chọn cách chia nhóm (đặt trước khi chạy): mỗi lượt lấy từ train một tập hiệu chỉnh có đúng
số ảnh từng mức như val, đo trên phần còn lại. Lấy cách có tập kết quả nhỏ nhất mà mức nào cũng phủ
trung bình từ 90%.

Chạy trước: vision.service_counts, vision.train_m2 --fold 0 (đến 4), vision.m2_service_probs.
Ghi models/grade_fusion_logreg.json, grade_fusion_conformal.json, m1_hayashi.json.

Chạy: python -m vision.fuse_grade
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_predict

from vision.common import (
    MAX_GRADE_WITHOUT_ACTIVE,
    GradeFusion,
    fit_hayashi_bounds,
    hayashi_grade,
    limit_without_active,
    load_config,
    resolve,
    save_json,
)
from vision.conformal import evaluate_sets, ordinal_calibrate_groups, ordinal_sets
from vision.m2_service_probs import m2_stamp
from vision.service_counts import count_stamp
from vision.train_m2 import fold_ids

PROBS = [f"p{k}" for k in range(4)]
GROUPINGS = {
    "chung": [[0, 1, 2, 3]],
    "hai_nhom": [[0, 1], [2, 3]],
    "tung_muc": [[0], [1], [2], [3]],
}
SIMULATIONS = 400


def score(y, pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "mae_grade": float(np.abs(np.asarray(pred) - np.asarray(y)).mean()),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def by_level(sets: list[list[int]], y: np.ndarray) -> dict:
    """Độ phủ và cỡ tập của từng mức: độ phủ chung 90% không đảm bảo mức nào cũng 90%."""
    out = {}
    for k in range(4):
        mine = [s for s, t in zip(sets, y, strict=True) if t == k]
        out[str(k)] = {
            "n": len(mine),
            "coverage": float(np.mean([k in s for s in mine])),
            "avg_set_size": float(np.mean([len(s) for s in mine])),
        }
    return out


def load(subset: str, runs) -> pd.DataFrame:
    c = pd.read_csv(runs / f"service_counts_{subset}.csv")
    p = pd.read_csv(runs / "m2" / f"m2_{subset}_service_probs.csv").drop(columns=["level"])
    df = c.merge(p, on="file_name", how="inner", validate="one_to_one")
    assert len(df) == len(c), f"{subset}: lệch số ảnh giữa M1 và M2"
    return df


def simulate(probs: np.ndarray, y: np.ndarray, calib_n: list[int], alpha: float, seed: int) -> dict:
    """Độ phủ từng mức và cỡ tập trung bình của mỗi cách chia nhóm, lặp SIMULATIONS lần."""
    rng = np.random.default_rng(seed)
    weight = np.bincount(y, minlength=4) / len(y)
    seen = {name: [] for name in GROUPINGS}
    for _ in range(SIMULATIONS):
        cal = np.concatenate(
            [rng.choice(np.flatnonzero(y == k), n, replace=False) for k, n in enumerate(calib_n)]
        )
        rest = np.setdiff1d(np.arange(len(y)), cal)
        for name, groups in GROUPINGS.items():
            q = ordinal_calibrate_groups(probs[cal], y[cal], alpha, groups)
            r = by_level(ordinal_sets(probs[rest], q), y[rest])
            seen[name].append(
                [[r[str(k)][m] for k in range(4)] for m in ("coverage", "avg_set_size")]
            )
    out = {}
    for name, rows in seen.items():
        cover, size = np.mean(rows, axis=0)
        out[name] = {
            "coverage_by_level": cover.round(4).tolist(),
            "coverage_sd_by_level": np.std(rows, axis=0)[0].round(4).tolist(),
            "avg_set_size": float(size @ weight),
        }
    return out


def choose_grouping(sim: dict, alpha: float) -> str:
    ok = [n for n, r in sim.items() if min(r["coverage_by_level"]) >= 1 - alpha]
    if not ok:  # không cách nào đạt: lấy cách có mức kém nhất cao nhất
        return max(sim, key=lambda n: min(sim[n]["coverage_by_level"]))
    return min(ok, key=lambda n: sim[n]["avg_set_size"])


def served(fusion: GradeFusion, qhat: list[float], df: pd.DataFrame):
    """Xác suất và tập mức độ đúng như VisionService.predict trả về."""
    probs = fusion.predict_proba(df[PROBS].to_numpy(), df["active_count"].to_numpy())
    only_marks = ((df["active_count"] == 0) & (df["total_count"] > 0)).to_numpy()
    for i in np.flatnonzero(only_marks):
        probs[i] = limit_without_active(probs[i])
    sets = ordinal_sets(probs, qhat)
    for i in np.flatnonzero(only_marks):
        sets[i] = [k for k in sets[i] if k <= MAX_GRADE_WITHOUT_ACTIVE]
    return probs, sets


def count_shift(df: pd.DataFrame) -> dict:
    """Số M1 thấy so với nhãn Acne04-v2, để biết số đếm ở train có đẹp hơn thật không."""
    d = df[df["n_boxes_v2"].notna()]
    e = d["total_count"] - d["n_boxes_v2"]
    log = np.log1p(d["total_count"]) - np.log1p(d["n_boxes_v2"])
    return {
        "n": len(d),
        "mae": float(e.abs().mean()),
        "bias": float(e.mean()),
        "log_bias": float(log.mean()),
        "log_sd": float(log.std()),
    }


def main() -> None:
    cfg = load_config()
    runs, models_dir = resolve(cfg, "runs"), resolve(cfg, "models")
    made = runs / "m2" / "m2_service_eval.json"
    made = json.loads(made.read_text("utf-8")) if made.exists() else {}
    if made.get("stamp") != m2_stamp(cfg) or not {"train", "val", "test"} <= made.keys():
        raise SystemExit(
            "Xác suất M2 không khớp trọng số hiện tại: python -m vision.m2_service_probs"
        )
    counted = runs / "service_counts.json"
    counted = json.loads(counted.read_text("utf-8")) if counted.exists() else {}
    if any(counted.get(s) != count_stamp(cfg) for s in ("train", "val", "test")):
        raise SystemExit("Số đếm không khớp mô hình hiện tại: python -m vision.service_counts")
    train, val, test = (load(s, runs) for s in ("train", "val", "test"))
    alpha = cfg["m2"]["conformal_alpha"]
    y_train, y_val, y = (d["level"].to_numpy() for d in (train, val, test))

    clf = LogisticRegression(max_iter=5000, class_weight="balanced")
    x = GradeFusion.features(train[PROBS].to_numpy(), train["active_count"].to_numpy())
    # xác suất kết hợp của ảnh train cũng phải do bản kết hợp chưa thấy ảnh đó đưa ra
    folds = fold_ids(train["level"], cfg["m2"]["oof_folds"], cfg["seed"])
    parts = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in np.unique(folds)]
    crossed = cross_val_predict(clf, x, y_train, cv=parts, method="predict_proba")
    clf.fit(x, y_train)
    spec = {
        "version": GradeFusion.VERSION,
        "features": [*(f"m2_{p}" for p in PROBS), "log1p(active_count)"],
        "classes_": [int(c) for c in clf.classes_],
        "coef_": clf.coef_.tolist(),
        "intercept_": clf.intercept_.tolist(),
        "fit_on": f"{len(train)} ảnh train, xác suất M2 dự đoán chéo {len(parts)} phần",
    }
    fusion = GradeFusion(spec)

    sim = simulate(crossed, y_train, np.bincount(y_val, minlength=4).tolist(), alpha, cfg["seed"])
    grouping = choose_grouping(sim, alpha)
    fused_val = fusion.predict_proba(val[PROBS].to_numpy(), val["active_count"].to_numpy())
    qhat = ordinal_calibrate_groups(fused_val, y_val, alpha, GROUPINGS[grouping])
    bounds = [float(b) for b in fit_hayashi_bounds(val["active_count"], val["level"])]

    probs, sets = served(fusion, qhat, test)
    xt = GradeFusion.features(test[PROBS].to_numpy(), test["active_count"].to_numpy())
    raw = fusion.predict_proba(test[PROBS].to_numpy(), test["active_count"].to_numpy())
    val_probs, _ = served(fusion, qhat, val)
    report = {
        "roles": "fit: train (M2 dự đoán chéo); hiệu chỉnh conformal, Hayashi: val; báo số: test. "
        "Val trước đó đã dùng để chọn ngưỡng M1 và công thức train M2",
        "split_note": "ACNE04 không công bố mã người nên các phần chia theo ảnh, không theo người",
        "n": {"train": len(train), "val": len(val), "test": len(test)},
        "json_vs_sklearn_max_abs_diff": float(np.abs(raw - clf.predict_proba(xt)).max()),
        "count_vs_labels": {
            s: count_shift(d) for s, d in (("train", train), ("val", val), ("test", test))
        },
        "hayashi_bounds": bounds,
        "train_crossed": {
            "m2": score(y_train, train[PROBS].to_numpy().argmax(1)),
            "fusion_logreg": score(y_train, crossed.argmax(1)),
        },
        "val": {
            "m2_convnext": score(y_val, val[PROBS].to_numpy().argmax(1)),
            "fusion_logreg": score(y_val, val_probs.argmax(1)),
        },
        "test": {
            "majority_baseline": score(y, np.full_like(y, np.bincount(y_train).argmax())),
            "hayashi_m1": score(y, [hayashi_grade(c, bounds) for c in test["active_count"]]),
            "m2_convnext": score(y, test[PROBS].to_numpy().argmax(1)),
            "fusion_logreg": score(y, probs.argmax(1)),
        },
        "conformal_simulation_on_train": sim,
        "fusion_conformal_ordinal": {
            "alpha": alpha,
            "grouping": grouping,
            "qhat": qhat,
            **evaluate_sets(sets, y),
        },
        "coverage_by_level": by_level(sets, y),
        "only_dark_spots_test": int(
            ((test["active_count"] == 0) & (test["total_count"] > 0)).sum()
        ),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    save_json(  # đầu vào --reference-m12 của realset.evaluate (KG8)
        {
            "count_mae": report["count_vs_labels"]["test"]["mae"],
            "qwk": report["test"]["fusion_logreg"]["qwk"],
            "severity_coverage": report["fusion_conformal_ordinal"]["coverage"],
            "note": "test ACNE04 fold 0; count_mae tính trên mọi tổn thương M1, gồm cả đốm thâm",
        },
        runs / "m12_test_metrics.json",
    )
    save_json(report, runs / "grade_fusion_eval.json")
    save_json(spec, models_dir / "grade_fusion_logreg.json")
    save_json(
        {
            "method": "ordinal",
            "qhat": qhat,
            "alpha": alpha,
            "groups": GROUPINGS[grouping],
            "source": f"hiệu chỉnh trên {len(val)} ảnh val, không dùng để fit",
        },
        models_dir / "grade_fusion_conformal.json",
    )
    save_json(
        {
            "upper_bounds": bounds,
            "source": "fit trên tập val, số tổn thương đang hoạt động (không gồm đốm thâm)",
            "paper": cfg["hayashi"]["upper_bounds"],
        },
        models_dir / "m1_hayashi.json",
    )


if __name__ == "__main__":
    main()
