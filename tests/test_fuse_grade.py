"""Bước fit bản kết hợp: không rò rỉ giữa các phần, và chấm đúng thứ dịch vụ trả về."""

import numpy as np
import pytest

for _name in ("pandas", "sklearn", "timm", "torch", "torchvision", "ultralytics"):
    pytest.importorskip(_name)
import pandas as pd  # noqa: E402

from vision import fuse_grade  # noqa: E402
from vision.common import GradeFusion  # noqa: E402
from vision.train_m2 import fold_ids, fold_record  # noqa: E402

FLAT = GradeFusion(
    {
        "version": 1,
        "classes_": [0, 1, 2, 3],
        "coef_": (np.eye(4, 5) * 9).tolist(),
        "intercept_": [0.0] * 4,
    }
)


def _frame(active, total):
    df = pd.DataFrame([[0.05, 0.05, 0.1, 0.8]] * len(active), columns=fuse_grade.PROBS)
    return df.assign(active_count=active, total_count=total)


@pytest.mark.parametrize("total", [[5, 7], [5, 0], [0, 0]])
def test_served_handles_any_number_of_dark_spot_photos(total):
    probs, sets = fuse_grade.served(FLAT, [0.9] * 4, _frame([0, 0], total))
    for n, p, s in zip(total, probs, sets, strict=True):
        assert p.argmax() in s
        assert (max(s) <= 1 and p[2:].sum() == 0) if n else p.argmax() == 3


def test_every_train_photo_is_held_out_once_and_stratified():
    y = pd.Series(np.repeat([0, 1, 2, 3], [36, 44, 12, 9]))
    ids = fold_ids(y, 5, 42)
    assert np.array_equal(
        ids, fold_ids(y, 5, 42)
    )  # train_m2 và m2_service_probs phải ra một cách chia
    assert sorted(np.unique(ids)) == [0, 1, 2, 3, 4]
    assert pd.crosstab(y, ids).to_numpy().min() >= 1


def test_fold_record_tells_partitions_and_recipes_apart():
    y = pd.Series(np.repeat([0, 1, 2, 3], 10))
    names = pd.Series([f"{i}.jpg" for i in range(40)])
    cfg = {"m2": {"model": "a", "epochs": 20, "oof_folds": 5}}
    base = fold_record(cfg, 42, 0, names, fold_ids(y, 5, 42))
    assert base == fold_record(cfg, 42, 0, names, fold_ids(y, 5, 42))
    other = fold_record(cfg, 42, 0, names, fold_ids(y, 5, 43))
    assert other["held_out_sha256"] != base["held_out_sha256"]
    short = {"m2": {**cfg["m2"], "epochs": 1}}
    assert fold_record(short, 42, 0, names, fold_ids(y, 5, 42)) != base


def test_grouping_rule_prefers_small_sets_that_cover_every_level():
    sim = {
        "chung": {"coverage_by_level": [0.95, 0.95, 0.8, 0.7], "avg_set_size": 1.2},
        "hai_nhom": {"coverage_by_level": [0.92, 0.91, 0.9, 0.9], "avg_set_size": 1.6},
        "tung_muc": {"coverage_by_level": [0.92, 0.91, 0.93, 0.92], "avg_set_size": 1.9},
    }
    assert fuse_grade.choose_grouping(sim, 0.1) == "hai_nhom"
    sim["hai_nhom"]["coverage_by_level"][3] = 0.85
    assert fuse_grade.choose_grouping(sim, 0.1) == "tung_muc"
