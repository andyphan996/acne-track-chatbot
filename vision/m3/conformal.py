"""KG3 – Split Conformal Prediction cho loại mụn (LAC và APS).

Tự cài đặt (~60 dòng) thay vì phụ thuộc MAPIE để kiểm soát chính xác công thức và
xuất được ngưỡng `qhat` ra JSON cho model service dùng lại.

- LAC (Least Ambiguous set-valued Classifier): điểm = 1 − p(lớp đúng). Tập nhỏ nhất.
- APS (Adaptive Prediction Sets): điểm = tổng xác suất các lớp xếp TRÊN lớp đúng (không gồm
  lớp đúng, tức APS ngẫu nhiên hoá với u = 1). Bản tính cả lớp đúng không ngẫu nhiên hoá thì phủ
  dư (~96% khi mục tiêu 90%); bản này vẫn hợp lệ, cho tập xác định (không ngẫu nhiên) và độ phủ
  sát mục tiêu. Tập ổn định hơn LAC khi mô hình thiếu tự tin.
Cả hai bảo đảm độ phủ >= 1 − alpha nếu dữ liệu hiệu chỉnh và dữ liệu thật cùng phân bố.
Tập kết quả luôn chứa lớp có xác suất cao nhất (không bao giờ rỗng).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def _aps_cumsum(probs: np.ndarray):
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    return order, np.cumsum(sorted_p, axis=1)


def scores(probs: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    probs, y = np.asarray(probs, float), np.asarray(y, int)
    if method == "lac":
        return 1.0 - probs[np.arange(len(y)), y]
    if method == "aps":
        order, cum = _aps_cumsum(probs)
        rank = np.argmax(order == y[:, None], axis=1)
        return cum[np.arange(len(y)), rank] - probs[np.arange(len(y)), y]
    raise ValueError(f"method phải là 'lac' hoặc 'aps', không phải {method!r}")


def conformal_quantile(s: np.ndarray, alpha: float) -> float:
    n = len(s)
    if n == 0:
        raise ValueError("Cần dữ liệu hiệu chỉnh")
    level = min(math.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(s, level, method="higher"))


@dataclass
class Conformal:
    method: str = "aps"
    alpha: float = 0.1
    qhat: float | None = None
    n_calib: int = 0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "Conformal":
        self.qhat = conformal_quantile(scores(probs, y, self.method), self.alpha)
        self.n_calib = int(len(y))
        return self

    def predict_sets(self, probs: np.ndarray) -> np.ndarray:
        """Mảng bool (n, k): lớp k có trong tập kết quả của mẫu n."""
        if self.qhat is None:
            raise RuntimeError("Chưa hiệu chỉnh (gọi fit trước)")
        probs = np.atleast_2d(np.asarray(probs, float))
        if self.method == "lac":
            sets = probs >= 1.0 - self.qhat
        else:
            order, cum = _aps_cumsum(probs)
            excl = cum - np.take_along_axis(probs, order, axis=1)
            in_sorted = excl <= self.qhat + 1e-12
            sets = np.zeros_like(probs, dtype=bool)
            np.put_along_axis(sets, order, in_sorted, axis=1)
        sets[np.arange(len(probs)), probs.argmax(1)] = True
        return sets

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Conformal":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def evaluate_sets(sets: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    y = np.asarray(y, int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    per_class = {}
    for k, c in enumerate(classes):
        m = y == k
        if m.any():
            per_class[c] = {"n": int(m.sum()), "coverage": float(covered[m].mean()), "avg_size": float(size[m].mean())}
    return {
        "coverage": float(covered.mean()),
        "avg_size": float(size.mean()),
        "singleton_rate": float((size == 1).mean()),
        "per_class": per_class,
    }


def repeated_split_coverage(probs: np.ndarray, y: np.ndarray, groups=None, method: str = "aps",
                            alpha: float = 0.1, n_rep: int = 500, seed: int = 0) -> dict:
    """Đánh giá split conformal theo cách chuẩn: chia ngẫu nhiên tập hiệu chỉnh ∪ tập đánh giá
    làm đôi nhiều lần (theo nhóm ảnh nếu có), mỗi lần hiệu chỉnh trên một nửa, đo độ phủ ở nửa kia.

    Độ phủ của MỘT lần chia dao động quanh 1-α (độ lệch chuẩn ~ vài %), nên kết luận dựa trên trung bình.
    """
    probs, y = np.asarray(probs, float), np.asarray(y, int)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups).astype(str)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    cov, size = [], []
    for _ in range(n_rep):
        cal_g = rng.permutation(uniq)[: len(uniq) // 2]
        m = np.isin(groups, cal_g)
        if m.sum() < 10 or (~m).sum() < 10:
            continue
        cp = Conformal(method, alpha).fit(probs[m], y[m])
        sets = cp.predict_sets(probs[~m])
        cov.append(float(sets[np.arange((~m).sum()), y[~m]].mean()))
        size.append(float(sets.sum(1).mean()))
    cov, size = np.array(cov), np.array(size)
    if len(cov) == 0:  # quá ít ảnh để chia đôi
        nan = float("nan")
        return {"method": method, "n_rep": 0, "coverage_mean": nan, "coverage_std": nan,
                "coverage_p05": nan, "coverage_p95": nan, "set_size_mean": nan}
    return {"method": method, "n_rep": int(len(cov)), "coverage_mean": float(cov.mean()),
            "coverage_std": float(cov.std()), "coverage_p05": float(np.quantile(cov, 0.05)),
            "coverage_p95": float(np.quantile(cov, 0.95)), "set_size_mean": float(size.mean())}
