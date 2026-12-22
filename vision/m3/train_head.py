"""KG2 (cách 1, bước 2) + KG3 – train bộ phân loại nhẹ trên đặc trưng đóng băng, hiệu chỉnh Conformal.

    python -m vision.m3.train_head --features artifacts/m3/features_dinov2-small.npz
    python -m vision.m3.train_head --features ... --overfit 10     # tự kiểm thử: học thuộc 10 ảnh/lớp

Quy trình chống rò rỉ dữ liệu:
- chọn mô hình (Logistic Regression với các mức C, hoặc MLP nhỏ) bằng 5-fold CV CHỈ trên train;
- hiệu chỉnh Conformal trên val;
- tập test chỉ dùng một lần để báo cáo.

Đầu ra trong artifacts/m3/: head.npz, conformal.json, metrics.json, report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from vision.m3.classes import VI_NAMES
from vision.m3.conformal import Conformal, evaluate_sets, repeated_split_coverage
from vision.m3.metrics import by_fitzpatrick, by_source, classification_metrics, most_confused

ART = Path(__file__).resolve().parents[2] / "artifacts" / "m3"


@dataclass
class Head:
    """Bộ phân loại dạng các lớp tuyến tính (+ReLU ở giữa), đã gộp sẵn StandardScaler.

    Lưu dạng mảng numpy để dựng lại thành nn.Linear khi xuất ONNX mà không cần sklearn.
    """

    weights: list[np.ndarray] = field(default_factory=list)  # mỗi W có dạng (out, in)
    biases: list[np.ndarray] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    kind: str = "logreg"

    def logits(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, np.float64)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0)
        return h

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x)
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def save(self, path: Path) -> None:
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)} | {f"b{i}": b for i, b in enumerate(self.biases)}
        np.savez(path, classes=np.array(self.classes), kind=np.array(self.kind), n=np.array(len(self.weights)), **arrays)

    @classmethod
    def load(cls, path: Path) -> "Head":
        d = np.load(path)
        n = int(d["n"])
        return cls([d[f"w{i}"] for i in range(n)], [d[f"b{i}"] for i in range(n)], [str(c) for c in d["classes"]], str(d["kind"]))


def fold_logreg(scaler: StandardScaler, lr: LogisticRegression, classes: list[str]) -> Head:
    w, b = lr.coef_, lr.intercept_
    if w.shape[0] == 1:  # trường hợp 2 lớp của sklearn
        w, b = np.vstack([-w / 2, w / 2]), np.array([-b[0] / 2, b[0] / 2])
    w_f = w / scaler.scale_
    b_f = b - w_f @ scaler.mean_
    return Head([w_f], [b_f], classes, "logreg")


def fold_mlp(scaler: StandardScaler, mlp: MLPClassifier, classes: list[str]) -> Head:
    ws = [c.T.copy() for c in mlp.coefs_]
    bs = [i.copy() for i in mlp.intercepts_]
    ws[0] = ws[0] / scaler.scale_
    bs[0] = bs[0] - ws[0] @ scaler.mean_
    return Head(ws, bs, classes, "mlp")


def _balanced(x, y, seed):
    """Lặp lại mẫu lớp ít cho bằng lớp nhiều nhất (MLP của sklearn không có class_weight)."""
    n_max = np.bincount(y).max()
    xs, ys = [], []
    for k in np.unique(y):
        xk = x[y == k]
        xr = resample(xk, n_samples=n_max, replace=len(xk) < n_max, random_state=seed)
        xs.append(xr)
        ys.append(np.full(n_max, k))
    return np.concatenate(xs), np.concatenate(ys)


def logreg(c: float, **kw) -> LogisticRegression:
    """scikit-learn >= 1.10 đổi C thành alpha = 1/C; hỗ trợ cả hai."""
    import inspect

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / c, **kw)
    return LogisticRegression(C=c, **kw)


def candidates(seed: int):
    for c in (0.05, 0.2, 1.0, 5.0):
        yield f"logreg C={c}", lambda c=c: logreg(c, class_weight="balanced", max_iter=5000)
    yield "mlp 256", lambda: MLPClassifier((256,), alpha=1e-3, max_iter=400, early_stopping=True, random_state=seed)


def fit_one(name, make, x, y, seed):
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    model = make()
    if name.startswith("mlp"):
        xb, yb = _balanced(xs, y, seed)
        model.fit(xb, yb)
    else:
        model.fit(xs, y)
    return scaler, model


def select_and_fit(x, y, classes, seed=42, folds=5) -> tuple[Head, dict]:
    from sklearn.metrics import f1_score

    n_splits = min(folds, int(np.bincount(y).min()))
    scores = {}
    for name, make in candidates(seed):
        if n_splits < 2:
            scores[name] = float("nan")
            continue
        f1s = []
        for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(x, y):
            sc, m = fit_one(name, make, x[tr], y[tr], seed)
            f1s.append(f1_score(y[va], m.predict(sc.transform(x[va])), average="macro"))
        scores[name] = float(np.mean(f1s))
    best = max(scores, key=lambda k: -1 if np.isnan(scores[k]) else scores[k])
    make = dict(candidates(seed))[best]
    sc, m = fit_one(best, make, x, y, seed)
    head = fold_mlp(sc, m, classes) if best.startswith("mlp") else fold_logreg(sc, m, classes)
    return head, {"cv_macro_f1": scores, "selected": best}


def _encode(labels, classes):
    idx = {c: i for i, c in enumerate(classes)}
    return np.array([idx[l] for l in labels])


def run(features: Path, out_dir: Path, method: str = "aps", alpha: float = 0.1, seed: int = 42) -> dict:
    d = np.load(features)
    x, labels, splits, fitz = d["feats"], d["labels"].astype(str), d["splits"].astype(str), d["fitz"].astype(str)
    classes = sorted(set(labels))
    y = _encode(labels, classes)
    tr, va, te = splits == "train", splits == "val", splits == "test"

    head, sel = select_and_fit(x[tr], y[tr], classes, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    p_va = head.predict_proba(x[va])
    cp = Conformal(method, alpha).fit(p_va, y[va])

    p_te = head.predict_proba(x[te])
    pred = p_te.argmax(1)
    metrics = classification_metrics(y[te], pred, classes, y_train=y[tr])
    metrics["by_fitzpatrick"] = by_fitzpatrick(y[te], pred, fitz[te], classes)
    metrics["most_confused"] = most_confused(metrics["confusion_matrix"], classes)
    if "sources" in d.files:
        metrics["by_source"] = by_source(y[te], pred, d["sources"].astype(str)[te], classes)
    metrics["conformal"] = {"method": method, "alpha": alpha, "qhat": cp.qhat,
                            **evaluate_sets(cp.predict_sets(p_te), y[te], classes)}
    metrics["selection"] = sel
    # Độ phủ đánh giá bằng nhiều lần chia ngẫu nhiên val ∪ test (theo nhóm ảnh), rồi hiệu chỉnh
    # ngưỡng dùng thật trên toàn bộ val ∪ test để ổn định hơn. Mô hình chỉ train trên train.
    cal = va | te
    p_cal = head.predict_proba(x[cal])
    groups = d["groups"].astype(str)[cal] if "groups" in d.files else None
    metrics["conformal_resplit"] = {m: repeated_split_coverage(p_cal, y[cal], groups, m, alpha) for m in ("aps", "lac")}
    cp = Conformal(method, alpha).fit(p_cal, y[cal])
    metrics["conformal"]["qhat_deploy"] = cp.qhat
    metrics["conformal"]["n_calib_deploy"] = int(cal.sum())
    np.savez_compressed(out_dir / "probs.npz", probs=p_cal, y=y[cal], split=splits[cal],
                        groups=groups if groups is not None else np.array([]), classes=np.array(classes))
    from sklearn.metrics import f1_score as _f1
    metrics["val_macro_f1"] = float(_f1(y[va], p_va.argmax(1), average="macro"))
    metrics["backbone"] = str(d["backbone"])
    metrics["n"] = {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}

    out_dir.mkdir(parents=True, exist_ok=True)
    head.save(out_dir / "head.npz")
    cp.save(out_dir / "conformal.json")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(report_md(metrics, classes), encoding="utf-8")
    return metrics


def overfit_check(features: Path, per_class: int, seed: int = 42) -> float:
    """Tự kiểm thử KG2: lấy N ảnh/lớp, mô hình phải học thuộc (độ chính xác trên chính tập đó ~ 1)."""
    d = np.load(features)
    labels = d["labels"].astype(str)
    classes = sorted(set(labels))
    y = _encode(labels, classes)
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.nonzero(y == k)[0], min(per_class, (y == k).sum()), replace=False) for k in range(len(classes))])
    sc, m = fit_one("logreg", lambda: logreg(1e4, max_iter=10000), d["feats"][idx], y[idx], seed)
    return float((m.predict(sc.transform(d["feats"][idx])) == y[idx]).mean())


def report_md(m: dict, classes: list[str]) -> str:
    lines = [
        f"# Kết quả M3 – backbone `{m['backbone']}`, chọn `{m['selection']['selected']}`",
        "",
        f"Số ảnh: train {m['n']['train']}, val {m['n']['val']}, test {m['n']['test']}",
        "",
        f"- Độ chính xác: **{m['accuracy']:.3f}** · macro-F1: **{m['macro_f1']:.3f}**",
        f"- Đoán lớp phổ biến nhất ({m['baseline_majority']['class']}): độ chính xác {m['baseline_majority']['accuracy']:.3f}, macro-F1 {m['baseline_majority']['macro_f1']:.3f}",
        f"- Conformal {m['conformal']['method'].upper()} (mục tiêu {1 - m['conformal']['alpha']:.0%}): độ phủ thực tế **{m['conformal']['coverage']:.3f}**, kích thước tập TB {m['conformal']['avg_size']:.2f}, tỉ lệ tập 1 lớp {m['conformal']['singleton_rate']:.2f}",
    ]
    rs = m.get("conformal_resplit")
    if rs:
        lines += ["", f"Conformal – đánh giá qua {next(iter(rs.values()))['n_rep']} lần chia ngẫu nhiên val ∪ test làm đôi (theo nhóm ảnh):", "",
                  "| Cách | Độ phủ TB | Độ lệch chuẩn | Khoảng 5–95% | Kích thước tập TB |", "|---|---|---|---|---|"]
        lines += [f"| {k.upper()} | {v['coverage_mean']:.3f} | {v['coverage_std']:.3f} | {v['coverage_p05']:.3f}–{v['coverage_p95']:.3f} | {v['set_size_mean']:.2f} |" for k, v in rs.items()]
        lines += ["", f"Ngưỡng dùng thật (conformal.json) hiệu chỉnh trên {m['conformal'].get('n_calib_deploy', '?')} ảnh val ∪ test: qhat = {m['conformal'].get('qhat_deploy', float('nan')):.4f}"]
    lines += [
        "",
        "| Lớp | F1 | Độ phủ conformal | Kích thước tập TB |",
        "|---|---|---|---|",
    ]
    for c in classes:
        pc = m["conformal"]["per_class"].get(c, {})
        lines.append(f"| {VI_NAMES.get(c, c)} | {m['f1_per_class'][c]:.3f} | {pc.get('coverage', float('nan')):.3f} | {pc.get('avg_size', float('nan')):.2f} |")
    lines += ["", "Cặp lớp hay nhầm (thật → đoán): " + ", ".join(f"{a}→{b} ({n})" for a, b, n in m["most_confused"])]
    if m["by_fitzpatrick"]:
        lines += ["", "| Tông da | n | Độ chính xác | macro-F1 |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for k, v in m["by_fitzpatrick"].items()]
    if m.get("by_source"):
        lines += ["", "| Nguồn ảnh | n | Độ chính xác | macro-F1 |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for k, v in m["by_source"].items()]
    lines += ["", "Ma trận nhầm lẫn (hàng = thật, cột = đoán; thứ tự: " + ", ".join(classes) + ")", "", "```"]
    lines += [" ".join(f"{v:4d}" for v in row) for row in m["confusion_matrix"]] + ["```", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ART)
    ap.add_argument("--method", choices=["aps", "lac"], default="aps")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--overfit", type=int, default=0, help="chỉ chạy tự kiểm thử học thuộc N ảnh/lớp")
    args = ap.parse_args(argv)
    if args.overfit:
        acc = overfit_check(args.features, args.overfit)
        print(f"Độ chính xác khi học thuộc {args.overfit} ảnh/lớp: {acc:.3f}")
        return 0 if acc > 0.98 else 1
    m = run(args.features, args.out, args.method, args.alpha)
    print((args.out / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
