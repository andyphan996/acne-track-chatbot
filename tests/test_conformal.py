import numpy as np

from vision.conformal import (
    evaluate_sets,
    is_contiguous,
    lac_calibrate,
    lac_sets,
    ordinal_calibrate,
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


def test_ordinal_path_grows_contiguously():
    order, cum = ordinal_path(np.array([0.4, 0.05, 0.5, 0.05]))
    assert order[0] == 2
    for i in range(1, 5):
        assert is_contiguous(sorted(order[:i]))
    assert abs(cum[-1] - 1.0) < 1e-9
