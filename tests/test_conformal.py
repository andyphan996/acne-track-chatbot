import numpy as np
import pytest

from vision.conformal import (
    evaluate_sets,
    is_contiguous,
    lac_calibrate,
    lac_sets,
    ordinal_calibrate,
    ordinal_calibrate_groups,
    ordinal_path,
    ordinal_sets,
)


def _synthetic(n, seed):
    """Xác suất dạng 'có thứ tự': đỉnh quanh nhãn đúng, rơi dần sang hai bên."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    center = np.clip(y + rng.normal(0, 0.7, n), 0, 3)
    logits = -((np.arange(4)[None, :] - center[:, None]) ** 2) / 0.8
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return probs, y


def test_lac_coverage():
    p_cal, y_cal = _synthetic(3000, 1)
    p_te, y_te = _synthetic(3000, 2)
    sets = lac_sets(p_te, lac_calibrate(p_cal, y_cal, 0.1))
    assert 0.87 <= evaluate_sets(sets, y_te)["coverage"] <= 0.93


def test_ordinal_coverage_and_contiguity():
    p_cal, y_cal = _synthetic(3000, 3)
    p_te, y_te = _synthetic(3000, 4)
    sets = ordinal_sets(p_te, ordinal_calibrate(p_cal, y_cal, 0.1))
    ev = evaluate_sets(sets, y_te)
    assert 0.87 <= ev["coverage"] <= 0.93
    assert ev["contiguous_rate"] == 1.0


@pytest.mark.parametrize("n, rank", [(9, 9), (15, 15), (19, 18), (25, 24), (99, 90), (117, 107)])
def test_calibration_takes_the_exact_order_statistic(n, rank):
    """Split conformal: điểm nhỏ thứ ceil((n + 1) * 0,9), không phải bậc kế trên."""
    top = 1 - np.arange(1, n + 1) / 1000  # điểm 0,001 .. n/1000
    probs = np.stack([top, 1 - top, np.zeros(n), np.zeros(n)], axis=1)
    y = np.zeros(n, dtype=int)
    assert lac_calibrate(probs, y, 0.1) == pytest.approx(rank / 1000)
    assert ordinal_calibrate(probs, y, 0.1) == pytest.approx(rank / 1000)


def test_one_qhat_per_level_equals_shared_qhat():
    p, _ = _synthetic(500, 5)
    for q in (0.0, 0.4, 0.8, 0.97, 1.0):
        want = [  # định nghĩa: bao liền nhau của {k: p_k >= 1 - q} và mức có p lớn nhất
            list(range(min(k), max(k) + 1))
            for k in ([*np.flatnonzero(1 - r <= q + 1e-9), r.argmax()] for r in p)
        ]
        assert ordinal_sets(p, q) == ordinal_sets(p, [q] * 4) == want


def test_group_calibration_covers_the_rare_level():
    """Mức hiếm có xác suất lệch thấp: qhat chung bỏ sót, qhat theo nhóm thì phủ đủ."""

    def data(n, seed):
        p, y = _synthetic(n, seed)
        keep = (y < 3) | (np.random.default_rng(seed).random(n) < 0.12)
        p, y = p[keep], y[keep]
        p[y == 3] = np.roll(p[y == 3], -1, axis=1) * 0.7 + p[y == 3] * 0.3
        return p, y

    (p_cal, y_cal), (p_te, y_te) = data(6000, 6), data(6000, 7)

    def cover(qhat):
        sets = ordinal_sets(p_te, qhat)
        assert all(is_contiguous(s) for s in sets)
        return np.mean([3 in s for s, t in zip(sets, y_te, strict=True) if t == 3])

    shared = cover(ordinal_calibrate(p_cal, y_cal, 0.1))
    grouped = cover(ordinal_calibrate_groups(p_cal, y_cal, 0.1, [[0], [1], [2], [3]]))
    assert shared < 0.85 and 0.86 <= grouped <= 0.95


@pytest.mark.parametrize("groups", [[[0, 1], [2]], [[0, 1, 2], [3]]])
def test_group_calibration_rejects_bad_groups(groups):
    p, y = _synthetic(200, 8)
    y[y == 3] = 2
    y[:5] = 3  # 5 ảnh thì không đủ cho độ phủ 90%
    with pytest.raises(ValueError):
        ordinal_calibrate_groups(p, y, 0.1, groups)


def test_ordinal_path_grows_contiguously():
    order, cum = ordinal_path(np.array([0.4, 0.05, 0.5, 0.05]))
    assert order[0] == 2
    for i in range(1, 5):
        assert is_contiguous(sorted(order[:i]))
    assert abs(cum[-1] - 1.0) < 1e-9
