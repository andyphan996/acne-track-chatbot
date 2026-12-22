"""Tự kiểm thử KG3: độ phủ thực tế xấp xỉ mục tiêu 90%."""

import numpy as np
import pytest

from vision.m3.conformal import Conformal, evaluate_sets, scores
from vision.m3.metrics import by_fitzpatrick, classification_metrics, most_confused

CLASSES = [f"c{i}" for i in range(8)]


def synthetic(n, k=8, seed=0):
    """Mô hình được hiệu chỉnh hoàn hảo: nhãn thật được rút từ chính phân bố dự đoán."""
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.full(k, 0.6), size=n)
    y = np.array([rng.choice(k, p=p) for p in probs])
    return probs, y


@pytest.mark.parametrize("method", ["lac", "aps"])
def test_coverage_close_to_target(method):
    pc, yc = synthetic(3000, seed=1)
    pt, yt = synthetic(5000, seed=2)
    cp = Conformal(method=method, alpha=0.1).fit(pc, yc)
    res = evaluate_sets(cp.predict_sets(pt), yt, CLASSES)
    assert 0.87 <= res["coverage"] <= 0.93, res["coverage"]
    assert 1.0 <= res["avg_size"] < len(CLASSES)


def test_sets_never_empty_and_contain_top1():
    pc, yc = synthetic(500, seed=3)
    cp = Conformal("lac", 0.02).fit(pc, yc)
    pt, _ = synthetic(200, seed=4)
    sets = cp.predict_sets(pt)
    assert sets.sum(1).min() >= 1
    assert sets[np.arange(200), pt.argmax(1)].all()


def test_confident_model_gives_singletons():
    k = 8
    y = np.repeat(np.arange(k), 50)
    probs = np.full((len(y), k), 0.01)
    probs[np.arange(len(y)), y] = 1 - 0.01 * (k - 1)
    cp = Conformal("aps", 0.1).fit(probs, y)
    assert (cp.predict_sets(probs).sum(1) == 1).all()


def test_scores_values():
    p = np.array([[0.6, 0.3, 0.1]])
    assert scores(p, np.array([1]), "lac")[0] == pytest.approx(0.7)
    assert scores(p, np.array([1]), "aps")[0] == pytest.approx(0.6)
    assert scores(p, np.array([0]), "aps")[0] == pytest.approx(0.0)


def test_save_load_roundtrip(tmp_path):
    pc, yc = synthetic(300)
    cp = Conformal("aps", 0.1).fit(pc, yc)
    cp.save(tmp_path / "c.json")
    cp2 = Conformal.load(tmp_path / "c.json")
    assert cp2.qhat == cp.qhat and cp2.method == "aps"


def test_metrics_and_baseline():
    y = np.array([0, 0, 0, 1, 1, 2])
    pred = np.array([0, 0, 1, 1, 1, 2])
    m = classification_metrics(y, pred, ["a", "b", "c"])
    assert m["baseline_majority"]["class"] == "a"
    assert m["macro_f1"] > m["baseline_majority"]["macro_f1"]
    assert most_confused(m["confusion_matrix"], ["a", "b", "c"])[0] == ("a", "b", 1)
    fz = by_fitzpatrick(np.zeros(10, int), np.zeros(10, int), [1] * 5 + [5] * 5, ["a"])
    assert set(fz) == {"I–II", "V–VI"}


def test_repeated_split_coverage_near_target():
    import numpy as np

    from vision.m3.conformal import repeated_split_coverage

    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(6) * 0.5, size=1200)
    y = np.array([rng.choice(6, p=p) for p in probs])  # nhãn sinh đúng theo xác suất -> có thể hoán đổi
    for method in ("aps", "lac"):
        r = repeated_split_coverage(probs, y, method=method, n_rep=200)
        assert 0.88 <= r["coverage_mean"] <= 0.93, r
        assert r["coverage_std"] < 0.03
    groups = np.repeat(np.arange(600), 2)
    assert repeated_split_coverage(probs, y, groups, n_rep=50)["n_rep"] == 50
