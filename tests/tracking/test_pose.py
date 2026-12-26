"""Góc mặt và chia vùng khi mặt quay sang bên, trên khuôn mẫu 3D đơn giản (không cần MediaPipe)."""
import numpy as np
import pytest

from tracking.compare import compare, compare_views
from tracking.landmarks import IDX
from tracking.pose import FRONTAL, LEFT, RIGHT, _canonical, view_of
from tracking.regions import FaceFrame
from tracking.sim import template_landmarks


def turned(deg: float) -> np.ndarray:
    """Khuôn mẫu chính diện đặt lên mặt ellipsoid rồi quay quanh trục đứng. Dương: thấy rõ má phải."""
    canon, _ = _canonical()
    c = canon - canon.mean(0)
    half = np.abs(c).max(0) * 1.05
    z = -np.sqrt(np.clip(1 - (c[:, 0] / half[0]) ** 2 - (c[:, 1] / half[1]) ** 2, 0, 1)) * half[0]
    z[IDX["nose_tip"]] -= 150
    a = np.radians(deg)
    return np.c_[c[:, 0] * np.cos(a) - z * np.sin(a), c[:, 1]]


@pytest.mark.parametrize("deg, view", [(0, FRONTAL), (35, RIGHT), (-35, LEFT)])
def test_view_from_landmarks(deg, view):
    assert view_of(turned(deg)) == view


@pytest.mark.parametrize("deg", [-45, -30, -15, 15, 30, 45])
def test_visible_cheek_keeps_its_region_when_turned(deg):
    canon, _ = _canonical()
    want = FaceFrame(canon)
    cheek, side = (425, "ma_trai") if deg < 0 else (205, "ma_phai")
    assert want.region_of(canon[cheek]) == side
    pts = turned(deg)
    frame = FaceFrame(pts)
    for i in (cheek, IDX["chin"], IDX["forehead_top"], IDX["nose_tip"]):
        assert frame.region_of(pts[i]) == want.region_of(canon[i]), i


def test_point_outside_the_mesh_has_a_region():
    pts = turned(35)
    top = pts[IDX["forehead_top"]]
    assert FaceFrame(pts).region_of(top - [0, 60]) == "tran"


def lesion(x, y, region, kind="papule"):
    return {"box": [x - 5, y - 5, x + 5, y + 5], "type": kind, "region": region}


def test_views_are_compared_separately_and_counted_once():
    old = {
        FRONTAL: [lesion(100, 50, "tran"), lesion(200, 200, "ma_trai")],
        LEFT: [lesion(200, 210, "ma_trai"), lesion(150, 60, "tran")],
    }
    new = {
        FRONTAL: [lesion(100, 50, "tran"), lesion(200, 200, "ma_trai")],
        LEFT: [lesion(200, 210, "ma_trai"), lesion(300, 260, "ma_trai", "nodule")],
    }
    regions = {FRONTAL: {"tran", "ma_phai", "mui", "cam"}, LEFT: {"ma_trai"}}
    out = compare_views({v: (None, None, old[v], new[v]) for v in old}, regions, days_between=10)
    assert (out["base_count"], out["new_count"]) == (2, 3)
    assert (out["persisted"], out["new"], out["healed"]) == (2, 1, 0)
    assert out["by_region"]["ma_trai"] == {"base": 1, "new": 2, "delta": 1, "new_lesions": 1, "healed": 0}
    assert out["status"] == "xau_di"


def test_one_view_owning_every_region_matches_plain_compare():
    lm = template_landmarks()
    a = [lesion(300, 220, "tran"), lesion(230, 380, "ma_phai")]
    b = [lesion(301, 221, "tran")]
    plain = compare(None, None, a, b, 10, base_landmarks=lm, new_landmarks=lm)
    every = set(plain["by_region"])
    multi = compare_views({FRONTAL: (None, None, a, b)}, {FRONTAL: every}, 10)
    for key in ("status", "new", "healed", "persisted", "base_count", "new_count"):
        assert plain[key] == multi[key]
