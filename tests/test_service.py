"""TH9 - Kiểm thử dịch vụ M1 + M2 (phần cần trọng số tự skip nếu chưa có models/)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision.common import ROOT

pytest.importorskip("cv2")
from vision.service import REGIONS, SEVERITY_KEYS, region_of  # noqa: E402

MODELS = ROOT / "models"
HAS_MODELS = (MODELS / "m1_lesion_yolo11s.pt").exists() and (
    MODELS / "m2_grade_convnext_t.pth"
).exists()


def test_region_of_layout():
    face = (100, 100, 300, 400)  # rộng 200, cao 300
    assert region_of(200, 150, face) == "tran"
    assert region_of(200, 380, face) == "cam"
    assert region_of(200, 250, face) == "mui"
    assert region_of(270, 250, face) == "ma_trai"  # nửa phải ảnh = má trái người dùng
    assert region_of(130, 250, face) == "ma_phai"


@pytest.fixture(scope="module")
def svc():
    if not HAS_MODELS:
        pytest.skip("chưa có trọng số trong models/")
    from vision.service import VisionService

    return VisionService()


def _sample_image() -> Path:
    imgs = sorted((ROOT / "data/processed/acne04/images").glob("*.jpg"))
    if not imgs:
        pytest.skip("chưa có ảnh ACNE04")
    return imgs[0]


def test_predict_schema(svc):
    out = svc.predict(_sample_image())
    for key, typ in [
        ("lesions", list),
        ("counts_by_type", dict),
        ("counts_by_region", dict),
        ("severity", str),
        ("severity_set", list),
    ]:
        assert isinstance(out[key], typ), key
    assert set(out["counts_by_region"]) == set(REGIONS)
    assert out["severity"] in SEVERITY_KEYS
    assert set(out["severity_set"]) <= set(SEVERITY_KEYS)
    idx = sorted(SEVERITY_KEYS.index(s) for s in out["severity_set"])
    assert idx == list(range(idx[0], idx[-1] + 1))  # tập liền nhau
    assert sum(out["counts_by_region"].values()) == len(out["lesions"])
    assert abs(sum(out["severity_probs"].values()) - 1) < 1e-3
    for les in out["lesions"]:
        assert len(les["box"]) == 4 and les["region"] in REGIONS and 0 <= les["score"] <= 1
    assert "tham khảo" in out["disclaimer"]


def test_predict_edge_cases(svc):
    rng = np.random.default_rng(0)
    noface = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
    out = svc.predict(noface)
    assert out["face_detected"] is False and out["severity"] in SEVERITY_KEYS
    rotated = Image.open(_sample_image()).rotate(90, expand=True)
    assert svc.predict(rotated)["severity"] in SEVERITY_KEYS
    gray = Image.open(_sample_image()).convert("L")
    assert svc.predict(gray)["severity"] in SEVERITY_KEYS
    rgba = Image.open(_sample_image()).convert("RGBA")
    assert svc.predict(rgba)["severity"] in SEVERITY_KEYS
    with pytest.raises(ValueError):
        svc.predict(Image.new("RGB", (32, 32)))
