"""Conformal Prediction cho phân độ mụn trứng cá (4 mức có thứ tự).

- LAC: điểm 1 - p(nhãn đúng); tập kết quả có thể không liền nhau.
- Ordinal (dùng chính): tập = bao liền nhau của {k: p_k >= 1 - q} và mức có p lớn nhất.
  Điểm của nhãn y = 1 - min(max_{k<=y} p_k, max_{k>=y} p_k), liên tục nên độ phủ sát
  mục tiêu, kết quả xác định (không ngẫu nhiên). Tập luôn liền nhau, ví dụ
  {Trung bình, Nặng}, không bao giờ là {Nhẹ, Nặng}.
- Ordinal APS (Lu et al., 2022), bản không ngẫu nhiên: mở rộng đoạn từ mode sang bên kề có
  p lớn hơn. Cũng liền nhau nhưng thường phủ thừa; giữ lại để so sánh.

Hiệu chỉnh trên tập validation; mục tiêu độ phủ 1 - alpha (mặc định 90%).
"""

from __future__ import annotations

import math

import numpy as np


def _quantile_level(n: int, alpha: float) -> float:
    return min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)


# ---------- LAC ----------
def lac_calibrate(probs: np.ndarray, y: np.ndarray, alpha: float) -> float:
    scores = 1.0 - probs[np.arange(len(y)), y]
    return float(np.quantile(scores, _quantile_level(len(y), alpha), method="higher"))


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
    return float(np.quantile(s, _quantile_level(len(y), alpha), method="higher"))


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
    return float(np.quantile(s, _quantile_level(len(y), alpha), method="higher"))


def ordinal_sets(probs: np.ndarray, qhat: float) -> list[list[int]]:
    out = []
    for p in probs:
        keep = np.where((1.0 - p) <= qhat + 1e-9)[0].tolist() + [int(p.argmax())]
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
