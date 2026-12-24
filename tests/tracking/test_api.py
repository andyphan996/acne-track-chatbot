import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.tracking.conftest import lesions_grid
from tracking.api import app
from tracking.landmarks import DEFAULT_MODEL

client = TestClient(app, client=("127.0.0.1", 50000))


def _png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def test_compare_json_only():
    base = lesions_grid(10)
    payload = json.dumps({"base_lesions": base, "new_lesions": base[3:]})
    r = client.post("/tracking/compare", data={"payload": payload})
    assert r.status_code == 200, r.text
    body = r.json()
    for k in ("status", "delta_total", "new", "healed", "redness_change", "by_region"):
        assert k in body
    assert body["status"] == "cai_thien"
    assert body["redness_change"] is None


def test_compare_with_images():
    base = lesions_grid(10)
    img = np.full((700, 600, 3), (150, 170, 215), np.uint8)
    payload = json.dumps({"base_lesions": base, "new_lesions": base})
    r = client.post(
        "/tracking/compare",
        data={"payload": payload},
        files={"base_image": ("a.png", _png(img), "image/png"), "new_image": ("b.png", _png(img), "image/png")},
    )
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "on_dinh"


@pytest.mark.parametrize("data", [b"hello", b""])
def test_rejects_non_image(data):
    payload = json.dumps({"base_lesions": [], "new_lesions": []})
    r = client.post("/tracking/compare", data={"payload": payload}, files={"base_image": ("a.txt", data, "text/plain")})
    assert r.status_code == 400


def test_rejects_bad_box():
    payload = json.dumps({"base_lesions": [{"box": [10, 10, 5, 5]}], "new_lesions": []})
    r = client.post("/tracking/compare", data={"payload": payload})
    assert r.status_code == 422


def test_standalone_local_only():
    remote = TestClient(app, client=("192.0.2.1", 50000))
    payload = json.dumps({"base_lesions": [], "new_lesions": []})
    assert remote.post("/tracking/compare", data={"payload": payload}).status_code == 403


@pytest.mark.parametrize("field", ["base_lesions", "new_lesions"])
def test_limits_lesion_count(field):
    req = {"base_lesions": [], "new_lesions": []}
    req[field] = [{"box": [10, 10, 20, 20]}] * 501
    response = client.post("/tracking/compare", data={"payload": json.dumps(req)})
    assert response.status_code == 422


@pytest.mark.parametrize("limit", ["MAX_IMAGE_BYTES", "MAX_PIXELS"])
def test_rejects_image_before_decoding(monkeypatch, limit):
    from tracking import api

    monkeypatch.setattr(api, limit, 8)
    payload = json.dumps({"base_lesions": [], "new_lesions": []})
    image = _png(np.zeros((10, 12, 3), np.uint8))
    r = client.post("/tracking/compare", data={"payload": payload},
                    files={"new_image": ("tiny.png", image, "image/png")})
    assert r.status_code == 413


def test_same_day_and_actual_treatment_length():
    req = {"base_lesions": [], "new_lesions": [{"box": [1, 1, 4, 4], "type": "nodule"}],
           "days_between": 0, "on_treatment": True}

    def result():
        return client.post("/tracking/compare", data={"payload": json.dumps(req)}).json()

    row = result()
    assert row["inconclusive"] and row["status"] != "xau_di"
    assert any("dưới 3 ngày" in msg for msg in row["warnings"])
    req.update(days_between=1)
    assert any("dưới 3 ngày" in msg for msg in result()["warnings"])
    req.update(days_between=60, new_lesions=[], treatment_days=12)
    assert result()["status"] == "on_dinh"
    req.update(treatment_days=56)
    assert result()["status"] == "khong_dap_ung"


FACE = Path(__file__).resolve().parents[1] / "data" / "face.jpg"


@pytest.mark.skipif(not (DEFAULT_MODEL.exists() and FACE.exists()), reason="cần models/face_landmarker.task và tests/data/face.jpg")
def test_real_face_alignment_after_rotation():
    """Tự kiểm thử KG6 trên ảnh thật: xoay/phóng ảnh rồi căn chỉnh, sai số vài pixel."""
    from tracking.alignment import estimate_transform, landmark_error
    from tracking.landmarks import detect_landmarks

    img = cv2.imread(str(FACE))
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 12, 1.1)
    moved = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    lm_a, lm_b = detect_landmarks(img), detect_landmarks(moved)
    assert lm_a is not None and lm_b is not None
    t = estimate_transform(lm_b, lm_a)
    assert landmark_error(t, lm_b, lm_a) < 5.0
