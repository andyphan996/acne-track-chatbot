"""KG7 – ghép cặp tổn thương giữa hai lần chụp bằng thuật toán Hungarian."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class MatchResult:
    pairs: list[tuple[int, int]]  # (chỉ số ở ảnh mốc, chỉ số ở ảnh mới)
    healed: list[int]  # chỉ số ở ảnh mốc không còn thấy -> đã lặn
    new: list[int]  # chỉ số ở ảnh mới không ghép được -> tổn thương mới


def centers(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]


def match_lesions(base_boxes: np.ndarray, new_boxes: np.ndarray, max_dist: float) -> MatchResult:
    """Ghép theo khoảng cách tâm (cả hai bộ box đã ở cùng hệ toạ độ ảnh mốc).

    Cặp nào xa hơn `max_dist` thì không tính là cùng một tổn thương.
    """
    base_c, new_c = centers(base_boxes), centers(new_boxes)
    nb, nn = len(base_c), len(new_c)
    if nb == 0 or nn == 0:
        return MatchResult([], list(range(nb)), list(range(nn)))

    dist = np.linalg.norm(base_c[:, None, :] - new_c[None, :, :], axis=2)
    # Cặp quá xa bị đặt chi phí rất lớn để Hungarian không chọn thay cho cặp hợp lệ.
    big = max_dist * 1e3 + dist.max() + 1.0
    cost = np.where(dist <= max_dist, dist, big)
    rows, cols = linear_sum_assignment(cost)

    pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if dist[r, c] <= max_dist]
    matched_b = {r for r, _ in pairs}
    matched_n = {c for _, c in pairs}
    return MatchResult(
        pairs=pairs,
        healed=[i for i in range(nb) if i not in matched_b],
        new=[j for j in range(nn) if j not in matched_n],
    )
