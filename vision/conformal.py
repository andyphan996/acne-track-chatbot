"""Conformal Prediction cho phân độ mụn trứng cá (4 mức có thứ tự).

- LAC: điểm 1 - p(nhãn đúng); tập kết quả có thể không liền nhau.
- Ordinal (dùng chính): tập = bao liền nhau của {k: p_k >= 1 - q} và mức có p lớn nhất.
  Điểm của nhãn y = 1 - min(max_{k<=y} p_k, max_{k>=y} p_k), liên tục nên độ phủ sát
  mục tiêu, kết quả xác định (không ngẫu nhiên). Tập luôn liền nhau, ví dụ
  {Trung bình, Nặng}, không bao giờ là {Nhẹ, Nặng}.
  qhat có thể là một số chung, hoặc mỗi mức độ một số (hiệu chỉnh theo nhóm mức độ, để mức hiếm như
  Rất nặng cũng đạt độ phủ mục tiêu chứ không chỉ đạt trung bình).
- Ordinal APS (Lu et al., 2022), bản không ngẫu nhiên: mở rộng đoạn từ mode sang bên kề có
  p lớn hơn. Cũng liền nhau nhưng thường phủ thừa; giữ lại để so sánh.

Hiệu chỉnh trên tập validation; mục tiêu độ phủ 1 - alpha (mặc định 90%).
"""

from __future__ import annotations

import math

import numpy as np


def _quantile(scores: np.ndarray, alpha: float) -> float:
    """Điểm nhỏ thứ ceil((n + 1)(1 - alpha)), đúng công thức split conformal.

    Không dùng np.quantile(..., method="higher"): hàm đó lấy lệch lên một bậc nên tập kết quả
    rộng hơn cần thiết. Nhóm từ 18 ảnh trở xuống (alpha 0,1) thì công thức đúng cũng ra điểm
    lớn nhất.
    """
    n = len(scores)
    k = min(n, math.ceil((n + 1) * (1 - alpha) - 1e-9))
    return float(np.sort(scores)[k - 1])


# ---------- LAC ----------
def lac_calibrate(probs: np.ndarray, y: np.ndarray, alpha: float) -> float:
    scores = 1.0 - probs[np.arange(len(y)), y]
    return _quantile(scores, alpha)


def lac_sets(probs: np.ndarray, qhat: float) -> list[list[int]]:
    out = []
    for p in probs:
        s = [int(k) for k in np.where((1.0 - p) <= qhat + 1e-9)[0]]
        out.append(s or [int(p.argmax())])
    return out


# ---------- Ordinal APS (tập liền nhau, phủ thừa) ----------
def ordinal_path(p: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Thứ tự thêm nhãn (bắt đầu từ argmax, mở rộng sang bên kề có p lớn hơn) và khối
    xác suất tích lũy sau mỗi bước."""
    k = len(p)
    lo = hi = int(p.argmax())
    order = [lo]
    while len(order) < k:
        left = p[lo - 1] if lo > 0 else -1.0
        right = p[hi + 1] if hi < k - 1 else -1.0
        if right > left:
            hi += 1
            order.append(hi)
        else:
            lo -= 1
            order.append(lo)
    return order, np.cumsum(p[order])


def ordinal_aps_scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    scores = np.empty(len(y))
    for i, (p, t) in enumerate(zip(probs, y, strict=True)):
        order, cum = ordinal_path(p)
        scores[i] = cum[order.index(int(t))]
    return scores


def ordinal_aps_calibrate(probs: np.ndarray, y: np.ndarray, alpha: float) -> float:
    s = ordinal_aps_scores(probs, y)
    return _quantile(s, alpha)


def ordinal_aps_sets(probs: np.ndarray, qhat: float) -> list[list[int]]:
    out = []
    for p in probs:
        order, cum = ordinal_path(p)
        # lấy tiền tố nhỏ nhất có khối tích lũy >= qhat (tức mọi nhãn có điểm <= qhat)
        n = int(np.searchsorted(cum, qhat - 1e-12, side="left")) + 1
        out.append(sorted(order[: min(n, len(order))]))
    return out


# ---------- Ordinal (bao liền nhau, dùng chính) ----------
def ordinal_scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    left = np.maximum.accumulate(probs, axis=1)  # max_{k<=j} p_k
    right = np.maximum.accumulate(probs[:, ::-1], axis=1)[:, ::-1]  # max_{k>=j} p_k
    idx = np.arange(len(y))
    return 1.0 - np.minimum(left[idx, y], right[idx, y])


def ordinal_calibrate(probs: np.ndarray, y: np.ndarray, alpha: float) -> float:
    s = ordinal_scores(probs, np.asarray(y, dtype=int))
    return _quantile(s, alpha)


def ordinal_calibrate_groups(
    probs: np.ndarray, y: np.ndarray, alpha: float, groups: list[list[int]]
) -> list[float]:
    """Một qhat cho mỗi mức độ, tính riêng trong từng nhóm mức độ (Mondrian).

    Nhóm cần ít nhất ceil(1/alpha) - 1 ảnh (9 ảnh với alpha 0,1), ít hơn thì không đảm bảo độ phủ.
    """
    y = np.asarray(y, dtype=int)
    q = np.full(probs.shape[1], np.nan)
    for g in groups:
        m = np.isin(y, g)
        if m.sum() < math.ceil(1 / alpha) - 1:
            raise ValueError(f"nhóm mức độ {g} chỉ có {int(m.sum())} ảnh hiệu chỉnh")
        q[g] = ordinal_calibrate(probs[m], y[m], alpha)
    if np.isnan(q).any():
        raise ValueError("groups phải gồm đủ các mức độ")
    return q.tolist()


def ordinal_sets(probs: np.ndarray, qhat: float | list[float]) -> list[list[int]]:
    """qhat: một số chung hoặc một số cho mỗi mức độ."""
    probs = np.asarray(probs)
    n, k = probs.shape
    scores = np.stack([ordinal_scores(probs, np.full(n, j)) for j in range(k)], axis=1)
    out = []
    for p, s in zip(probs, scores, strict=True):
        keep = np.flatnonzero(s <= np.asarray(qhat) + 1e-9).tolist() + [int(p.argmax())]
        out.append(list(range(min(keep), max(keep) + 1)))
    return out


def is_contiguous(s: list[int]) -> bool:
    return len(s) > 0 and max(s) - min(s) + 1 == len(s)


def evaluate_sets(sets: list[list[int]], y: np.ndarray) -> dict:
    return {
        "coverage": float(np.mean([int(t) in s for t, s in zip(y, sets, strict=True)])),
        "avg_set_size": float(np.mean([len(s) for s in sets])),
        "singleton_rate": float(np.mean([len(s) == 1 for s in sets])),
        "contiguous_rate": float(np.mean([is_contiguous(s) for s in sets])),
    }
