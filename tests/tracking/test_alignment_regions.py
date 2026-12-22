"""Tự kiểm thử KG6: căn chỉnh và chia vùng."""

import numpy as np
import pytest

from tests.tracking.conftest import make_landmarks, similarity
from tracking.alignment import apply_boxes, apply_points, estimate_transform, landmark_error
from tracking.regions import FaceFrame, region_without_landmarks


@pytest.mark.parametrize(
    "angle,scale,tx,ty",
    [(0, 1.0, 0, 0), (12, 1.0, 0, 0), (0, 1.0, 40, -25), (0, 1.3, 0, 0), (-15, 0.8, 30, 20)],
)
def test_alignment_recovers_rotation_shift_scale(angle, scale, tx, ty):
    """Ảnh mới = ảnh mốc đã xoay/dịch/phóng to; sau căn chỉnh sai số điểm mốc chỉ vài pixel."""
    base = make_landmarks()
    m_true = similarity(angle, scale, tx, ty)
    rng = np.random.default_rng(3)
    new = apply_points(m_true, base) + rng.normal(0, 0.8, base.shape)  # nhiễu điểm mốc ~1px

    m = estimate_transform(new, base)
    assert landmark_error(m, new, base) < 2.0


def test_alignment_robust_to_outlier_landmarks():
    base = make_landmarks()
    new = apply_points(similarity(8, 1.1, 10, 5), base)
    new[:40] += 60  # 40 điểm mốc lệch hẳn (ví dụ tóc che)
    m = estimate_transform(new, base)
    err = np.linalg.norm(apply_points(m, new[40:]) - base[40:], axis=1).mean()
    assert err < 1.0


def test_apply_boxes_identity_and_shift():
    boxes = np.array([[10, 20, 30, 40]], float)
    assert np.allclose(apply_boxes(np.array([[1, 0, 0], [0, 1, 0]], float), boxes), boxes)
    assert np.allclose(apply_boxes(np.array([[1, 0, 5], [0, 1, -3]], float), boxes), [[15, 17, 35, 37]])


EXPECTED = {
    (300, 220): "tran",
    (300, 360): "mui",
    (300, 475): "cam",
    (300, 412): "cam",  # môi trên thuộc vùng quanh miệng
    (275, 305): "ma_phai",  # khoé mắt trong: không còn bị tính là mũi
    (300, 305): "mui",  # sống mũi
    (370, 400): "ma_trai",  # phía mắt trái người được chụp (bên phải ảnh)
    (230, 400): "ma_phai",
}


@pytest.mark.parametrize("pt,region", EXPECTED.items())
def test_regions_on_frontal_face(landmarks, pt, region):
    assert FaceFrame(landmarks).region_of(pt) == region


@pytest.mark.parametrize("angle,scale", [(20, 1.0), (-25, 0.7), (10, 1.5)])
def test_regions_invariant_to_pose(landmarks, angle, scale):
    m = similarity(angle, scale, 15, -10)
    frame = FaceFrame(apply_points(m, landmarks))
    for pt, region in EXPECTED.items():
        assert frame.region_of(apply_points(m, np.array([pt], float))[0]) == region


def test_regions_follow_subject_side_in_mirrored_selfie(landmarks):
    """Ảnh selfie bị lật gương: má trái người được chụp chuyển sang bên trái ảnh."""
    mirrored = landmarks.copy()
    mirrored[:, 0] = 600 - mirrored[:, 0]
    frame = FaceFrame(mirrored)
    assert frame.region_of((600 - 370, 400)) == "ma_trai"
    assert frame.region_of((600 - 230, 400)) == "ma_phai"


def test_region_fallback_without_landmarks():
    wh = (600, 700)
    assert region_without_landmarks((300, 100), wh) == "tran"
    assert region_without_landmarks((300, 380), wh) == "mui"
    assert region_without_landmarks((300, 650), wh) == "cam"
    assert region_without_landmarks((500, 450), wh) == "ma_trai"
    assert region_without_landmarks((100, 450), wh) == "ma_phai"
