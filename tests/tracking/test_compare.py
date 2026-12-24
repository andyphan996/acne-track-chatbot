"""Tự kiểm thử KG7: các ca giả có đáp án biết trước."""

import cv2
import numpy as np
import pytest

from tests.tracking.conftest import lesions_grid, make_landmarks, similarity
from tracking.alignment import apply_boxes, apply_points
from tracking.compare import compare
from tracking.matching import match_lesions
from tracking.status import StatusInput, decide_status


def _moved(lesions, m):
    boxes = apply_boxes(m, np.array([l["box"] for l in lesions], float))
    return [{**l, "box": b.tolist()} for l, b in zip(lesions, boxes)]


@pytest.fixture
def pose():
    """Lần chụp thứ hai: mặt nghiêng 9°, gần camera hơn, lệch sang phải."""
    base_lm = make_landmarks()
    m = similarity(9, 1.15, 35, -20)
    return base_lm, apply_points(m, base_lm), m


def test_matching_basic():
    base = np.array([[0, 0, 10, 10], [100, 100, 110, 110], [200, 0, 210, 10]], float)
    new = np.array([[102, 101, 112, 111], [1, 1, 11, 11], [400, 400, 410, 410]], float)
    r = match_lesions(base, new, max_dist=8)
    assert sorted(r.pairs) == [(0, 1), (1, 0)]
    assert r.healed == [2] and r.new == [2]


def test_matching_empty():
    r = match_lesions(np.zeros((0, 4)), np.array([[0, 0, 1, 1]], float), 5)
    assert r.pairs == [] and r.new == [0] and r.healed == []


def test_remove_30_percent_is_improved(pose):
    base_lm, new_lm, m = pose
    base = lesions_grid(30)
    kept = base[9:]  # xóa 30% box
    out = compare(None, None, base, _moved(kept, m), base_landmarks=base_lm, new_landmarks=new_lm)
    assert out["status"] == "cai_thien"
    assert out["healed"] == 9 and out["new"] == 0 and out["persisted"] == 21
    assert out["delta_total"] == pytest.approx(-0.3)
    assert out["aligned"] is True


def test_add_boxes_and_nodule_is_worse(pose):
    base_lm, new_lm, m = pose
    allpts = lesions_grid(25)
    base = allpts[:20]
    extra = allpts[20:22] + [{**allpts[22], "type": "nodule"}]
    out = compare(None, None, base, _moved(base + extra, m), base_landmarks=base_lm, new_landmarks=new_lm)
    assert out["status"] == "xau_di"
    assert out["new"] == 3 and out["healed"] == 0 and out["persisted"] == 20


def test_unchanged_is_stable(pose):
    base_lm, new_lm, m = pose
    base = lesions_grid(20)
    out = compare(None, None, base, _moved(base, m), base_landmarks=base_lm, new_landmarks=new_lm)
    assert out["status"] == "on_dinh"
    assert out["new"] == 0 and out["healed"] == 0 and out["persisted"] == 20
    assert sum(r["delta"] for r in out["by_region"].values()) == 0


def test_by_region_counts_add_up(pose):
    base_lm, new_lm, m = pose
    base = lesions_grid(30)
    out = compare(None, None, base, _moved(base[5:], m), base_landmarks=base_lm, new_landmarks=new_lm)
    assert sum(r["base"] for r in out["by_region"].values()) == 30
    assert sum(r["new"] for r in out["by_region"].values()) == 25
    assert sum(r["healed"] for r in out["by_region"].values()) == 5
    assert set(out["by_region"]) == {"tran", "ma_trai", "ma_phai", "mui", "cam"}


def test_without_alignment_the_matching_fails_which_is_why_we_align(pose):
    base_lm, _, m = pose
    base = lesions_grid(20)
    out = compare(None, None, base, _moved(base, m))  # không có điểm mốc
    assert out["aligned"] is False and out["warnings"]
    assert out["new"] > 0  # ảnh lệch góc mà không căn chỉnh thì ghép sai


def test_no_response_after_8_weeks_on_treatment():
    x = StatusInput(base_score=20, new_score=19, new_severe=0, days_between=60, on_treatment=True, treatment_days=56)
    assert decide_status(x).status == "khong_dap_ung"
    x.treatment_days = 20
    assert decide_status(x).status == "on_dinh"
    x.treatment_days = None
    assert decide_status(x).status == "on_dinh"


def test_small_counts_do_not_flip_status():
    # 2 -> 1 tổn thương là -50% nhưng chỉ đổi 1 điểm: chưa đủ để gọi là cải thiện
    assert decide_status(StatusInput(base_score=2, new_score=1, new_severe=0)).status == "on_dinh"


def _skin_with_spots(spots, red):
    img = np.full((700, 600, 3), (150, 170, 215), np.uint8)  # màu da (BGR)
    for l in spots:
        x1, y1, x2, y2 = (int(v) for v in l["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (120, 110, red), -1)
    return img


def test_redness_decreases_when_spots_fade():
    lesions = lesions_grid(15)
    base_img = _skin_with_spots(lesions, red=235)
    new_img = _skin_with_spots(lesions, red=205)
    out = compare(base_img, new_img, lesions, lesions)
    assert out["redness_change"] < -0.1
    assert out["status"] == "on_dinh"


@pytest.mark.parametrize("n, expected", [(16, "on_dinh"), (17, "xau_di")])
def test_redness_requires_minimum_absolute_change(n, expected):
    allp = lesions_grid(20)
    base, new = allp[:15], allp[:n]
    out = compare(_skin_with_spots(base, 200), _skin_with_spots(new, 250), base, new)
    assert out["redness_change"] >= 0.25
    assert out["status"] == expected


def test_no_face_but_resized_second_photo_still_matches():
    """Không thấy mặt (ảnh da trơn) và ảnh lần hai nhỏ hơn 10%: box được quy đổi về cỡ ảnh mốc."""
    base_img = np.full((700, 600, 3), 180, np.uint8)
    new_img = cv2.resize(base_img, (540, 630))
    base = lesions_grid(20)
    new = [{**l, "box": [v * 0.9 for v in l["box"]]} for l in base]
    out = compare(base_img, new_img, base, new, 14, False)
    assert not out["aligned"]
    assert out["persisted"] == 20 and out["new"] == 0 and out["healed"] == 0
    assert out["status"] == "on_dinh"
    assert out["area_change"] == 0


def test_rotation_does_not_inflate_area(landmarks):
    m = similarity(15, 1.25, 0, 0)
    base = [{"box": [295, 340, 305, 350]}]
    new = [{"box": [293.75, 338.75, 306.25, 351.25]}]
    out = compare(None, None, base, new, base_landmarks=landmarks,
                  new_landmarks=apply_points(m, landmarks))
    assert out["persisted"] == 1 and out["area_change"] == pytest.approx(0)


def test_redness_only_on_matched_inflammatory_lesions(landmarks):
    base = lesions_grid(3, ["comedone", "papule", "pustule"])
    new = base[:2]
    a = _skin_with_spots(base, red=245)
    b = _skin_with_spots(new[1:], red=245)
    out = compare(a, b, base, new, base_landmarks=landmarks, new_landmarks=landmarks)
    assert out["redness_change"] == pytest.approx(0)
    out = compare(a, b, base[:1], new, base_landmarks=landmarks, new_landmarks=landmarks)
    assert out["redness_change"] is None


@pytest.mark.parametrize("failure", ["estimate_transform", "detect_landmarks"])
def test_alignment_fallback_keeps_internal_errors_private(monkeypatch, landmarks, failure):
    from importlib import import_module

    def unavailable(*_):
        raise RuntimeError("private-path")

    module = import_module("tracking.compare")
    monkeypatch.setattr(module, "detect_landmarks", lambda _: landmarks)
    monkeypatch.setattr(module, failure, unavailable)
    img = np.zeros((80, 80, 3), np.uint8)
    out = compare(img, img, [], [])
    assert not out["aligned"] and out["warnings"]
    assert "private-path" not in str(out)
