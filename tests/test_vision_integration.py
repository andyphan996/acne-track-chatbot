"""TH12 (phần làm được khi chưa có backend): ghép M1, M2, M3 với theo dõi và hội thoại thật.

Backend sẽ gộp kết quả VisionService và M3Service thành JSON /vision/predict, rồi gửi `lesions`
của hai lần chụp kèm ảnh sang /tracking/compare. Test này đi đúng đường đó, qua HTTP.
"""

import io
import json
from pathlib import Path

import pytest
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = {
    "acne_type_probs",
    "acne_type_set",
    "lesions",
    "counts_by_type",
    "counts_by_region",
    "severity",
    "severity_set",
}
REGIONS = {"tran", "ma_trai", "ma_phai", "mui", "cam"}


@pytest.fixture(scope="module")
def vision():
    from vision.service import VisionService

    try:
        return VisionService()
    except FileNotFoundError:
        pytest.skip("chưa có trọng số M1/M2 trong models/")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from tracking.api import app

    return TestClient(app, client=("127.0.0.1", 50000))


@pytest.fixture(scope="module")
def photo():
    imgs = sorted((ROOT / "data/processed/acne04/images").glob("levle1_*.jpg"))
    im = Image.open(imgs[0] if imgs else ROOT / "tests/data/face.jpg").convert("RGB")
    im.thumbnail((1600, 1600))
    return im


def _jpeg(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _compare(client, vision, base: bytes, new: bytes) -> tuple[dict, dict, dict]:
    a, b = vision.predict(base), vision.predict(new)
    r = client.post(
        "/tracking/compare",
        data={
            "payload": json.dumps(
                {"base_lesions": a["lesions"], "new_lesions": b["lesions"], "days_between": 14}
            )
        },
        files={
            "base_image": ("base.jpg", base, "image/jpeg"),
            "new_image": ("new.jpg", new, "image/jpeg"),
        },
    )
    assert r.status_code == 200, r.text
    return a, b, r.json()


def test_merged_vision_json_matches_contract(vision, photo):
    from vision.m3.service import ART, M3Service

    if not (ART / "m3.onnx").exists():
        pytest.skip("chưa có vision/m3/weights/m3.onnx")
    m12, m3 = vision.predict(_jpeg(photo)), M3Service().predict(photo)
    assert not set(m12) & set(m3)  # hai service không ghi đè trường của nhau
    out = json.loads(json.dumps({**m12, **m3}))
    assert CONTRACT <= set(out)
    assert set(out["counts_by_region"]) <= REGIONS
    assert sum(out["acne_type_probs"].values()) == pytest.approx(1, abs=1e-6)
    assert out["severity"] in out["severity_set"]


def test_same_photo_is_stable(client, vision, photo):
    raw = _jpeg(photo)
    a, _, res = _compare(client, vision, raw, raw)
    assert res["status"] == "on_dinh"
    assert res["new"] == res["healed"] == 0
    assert res["base_count"] == res["new_count"] == len(a["lesions"])


def test_second_visit_with_other_light(client, vision, photo):
    """Ảnh thứ hai sáng hơn, nhỏ hơn: chuỗi vẫn chạy và số liệu khớp với đầu ra của M1."""
    w, h = photo.size
    second = ImageEnhance.Brightness(photo).enhance(1.1).resize((w * 9 // 10, h * 9 // 10))
    a, b, res = _compare(client, vision, _jpeg(photo), _jpeg(second))
    assert res["base_count"] == len(a["lesions"])
    assert res["new_count"] == len(b["lesions"])
    assert res["persisted"] + res["new"] == res["new_count"]
    assert res["persisted"] + res["healed"] == res["base_count"]
    assert set(res["by_region"]) <= REGIONS
    print(res["status"], res["base_count"], res["new_count"], res["persisted"], res["reasons"])


def test_photo_to_dialogue_answer(vision, photo):
    """Ảnh -> M1, M2, M3 -> hội thoại của Khoa, đến khi có câu trả lời cuối."""
    app = pytest.importorskip("dialogue.api", reason="chưa có module hội thoại trên nhánh này").app
    from fastapi.testclient import TestClient

    from vision.m3.service import ART, M3Service

    if not (ART / "m3.onnx").exists():
        pytest.skip("chưa có vision/m3/weights/m3.onnx")
    seen = {**vision.predict(photo), **M3Service().predict(photo)}
    body = {k: seen[k] for k in ("acne_type_probs", "counts_by_type")} | {"facts": {}, "asked": 0}
    http = TestClient(app)
    for _ in range(12):
        r = http.post("/dialogue/step", json=body)
        assert r.status_code == 200, r.text
        out = r.json()
        if out["done"]:
            break
        if out["question_id"] == "sang_loc":
            body["screening"] = []
        else:
            body["facts"][out["question_id"]] = "khong_biet"
            body["asked"] += 1
    assert out["done"] and out["red_flag"] is None
    assert "tham khảo" in out["answer"].lower()
