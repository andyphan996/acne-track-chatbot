"""Kết hợp M1 + M2 đọc từ JSON, và luật cho ảnh chỉ có đốm thâm."""

import json

import numpy as np
import pytest

from vision.common import GradeFusion, limit_without_active


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 4
    p = rng.dirichlet(np.ones(4), n) * 0.5 + np.eye(4)[y] * 0.5
    return p, rng.poisson(5 + 15 * y), y


def _spec(**change) -> dict:
    base = {
        "version": 1,
        "classes_": [0, 1, 2, 3],
        "coef_": np.zeros((4, 5)).tolist(),
        "intercept_": [0.0] * 4,
    }
    return base | change


def test_json_matches_sklearn(tmp_path):
    linear = pytest.importorskip("sklearn.linear_model")
    p, active, y = _data()
    clf = linear.LogisticRegression(max_iter=5000, class_weight="balanced")
    clf.fit(GradeFusion.features(p, active), y)
    f = tmp_path / "grade_fusion_logreg.json"
    spec = _spec(coef_=clf.coef_.tolist(), intercept_=clf.intercept_.tolist())
    f.write_text(json.dumps(spec), encoding="utf-8")
    p2, active2, _ = _data(seed=1)
    want = clf.predict_proba(GradeFusion.features(p2, active2))
    assert np.abs(GradeFusion.load(f).predict_proba(p2, active2) - want).max() < 1e-6


def test_huge_scores_do_not_overflow():
    fusion = GradeFusion(_spec(coef_=(np.eye(4, 5) * 5000).tolist()))
    p = fusion.predict_proba(np.array([[0.0, 0.0, 0.0, 1.0]]), [0])
    assert np.allclose(p, [[0, 0, 0, 1]])


@pytest.mark.parametrize(
    "change",
    [
        {"version": 2},
        {"version": None},
        {"classes_": [0, 1, 2]},
        {"coef_": np.zeros((4, 4)).tolist()},
        {"intercept_": [0.0] * 3},
    ],
)
def test_wrong_file_is_rejected(change):
    with pytest.raises(ValueError, match="grade_fusion_logreg.json"):
        GradeFusion(_spec(**change))


def test_limit_without_active():
    assert np.allclose(limit_without_active([0.1, 0.3, 0.4, 0.2]), [0.25, 0.75, 0, 0])
    assert np.allclose(limit_without_active([0, 0, 0.2, 0.8]), [0, 1, 0, 0])
