"""Độ đo cho M3: F1 từng lớp, macro-F1, ma trận nhầm lẫn, so với đoán lớp phổ biến nhất,
và kết quả tách theo tông da Fitzpatrick."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

FITZ_GROUPS = {"I–II": {1, 2}, "III–IV": {3, 4}, "V–VI": {5, 6}}


def classification_metrics(y_true, y_pred, classes: list[str], y_train=None) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    labels = list(range(len(classes)))
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_per_class": {c: float(v) for c, v in zip(classes, f1)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    ref = np.asarray(y_train if y_train is not None else y_true, int)
    majority = int(np.bincount(ref, minlength=len(classes)).argmax())
    base = np.full_like(y_true, majority)
    out["baseline_majority"] = {
        "class": classes[majority],
        "accuracy": float(accuracy_score(y_true, base)),
        "macro_f1": float(f1_score(y_true, base, labels=labels, average="macro", zero_division=0)),
    }
    return out


def by_fitzpatrick(y_true, y_pred, fitz, classes: list[str]) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    fz = np.array([int(f) if str(f).strip().isdigit() else 0 for f in fitz])
    out = {}
    for name, grp in FITZ_GROUPS.items():
        m = np.isin(fz, list(grp))
        if m.sum() >= 5:
            out[name] = {
                "n": int(m.sum()),
                "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
                "macro_f1": float(f1_score(y_true[m], y_pred[m], labels=list(range(len(classes))), average="macro", zero_division=0)),
            }
    return out


def by_source(y_true, y_pred, sources, classes: list[str]) -> dict:
    """Kết quả tách theo nguồn ảnh: nếu chênh lệch lớn, mô hình có thể đang học dấu hiệu của nguồn."""
    y_true, y_pred, src = np.asarray(y_true, int), np.asarray(y_pred, int), np.asarray(sources).astype(str)
    out = {}
    for s in sorted(set(src)):
        m = src == s
        if m.sum() >= 5:
            out[s] = {
                "n": int(m.sum()),
                "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
                "macro_f1": float(f1_score(y_true[m], y_pred[m], labels=sorted(set(y_true[m])), average="macro", zero_division=0)),
            }
    return out


def most_confused(cm: list[list[int]], classes: list[str], top: int = 5) -> list[tuple[str, str, int]]:
    cm = np.asarray(cm)
    pairs = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    return sorted(pairs, key=lambda x: -x[2])[:top]
