"""PH2 – tệp ảnh, góc chụp và đường dự phòng khi thiếu bộ dò."""

import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from backend import identity, preprocess, quality
from tests.tracking.test_pose import turned
from tracking.landmarks import IDX
from tracking.sim import template_landmarks


def encode(image, fmt="PNG", **kwargs):
    buf = io.BytesIO()
    image.save(buf, fmt, **kwargs)
    return buf.getvalue()


@pytest.fixture(scope="module")
def photo():
    return np.random.default_rng(13).integers(70, 210, (700, 600, 3), dtype=np.uint8)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_normalize_image(fmt):
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "private"
    raw = encode(Image.new("RGB", (500, 320), "red"), fmt, exif=exif)
    image = quality.decode(raw)
    assert image.shape == (500, 320, 3)
    assert image[0, 0, 2] > 240  # BGR
    assert b"private" not in image.tobytes()


def test_transparent_pixels_do_not_reveal_hidden_content():
    image = quality.decode(encode(Image.new("RGBA", (1, 1), (255, 0, 0, 0))))
    assert image[0, 0].tolist() == [255, 255, 255]


def test_upload_limits(monkeypatch):
    photo = Image.new("RGB", (50, 60))
    animated = encode(photo, save_all=True, append_images=[Image.new("RGB", photo.size, "white")])
    for raw, code in [
        (b"", "unreadable"),
        (encode(photo, "GIF"), "unreadable"),
        (encode(photo, "JPEG")[:50], "unreadable"),
        (bytes(quality.MAX_BYTES + 1), "too_large"),
        (animated, "animated"),
    ]:
        image, report = quality.inspect_upload(raw)
        assert image is None and not report["ok"]
        assert report["issues"][0]["code"] == code
        assert not report["checks"][0]["ok"]
    assert quality.inspect_upload(encode(photo))[1]["issues"][0]["code"] == "too_small"
    monkeypatch.setattr(quality, "MAX_PIXELS", photo.width * photo.height - 1)
    assert quality.inspect_upload(encode(photo))[1]["issues"][0]["code"] == "too_many_pixels"


@pytest.mark.parametrize(
    ("case", "code", "failed"),
    [
        ("good", None, None),
        ("dark", "dark", "light"),
        ("bright", "bright", "light"),
        ("blur", "blurry", "sharpness"),
        ("no_face", "no_face", "face"),
        ("yaw", "turned", "framing"),
        ("roll", "tilted", "framing"),
    ],
)
def test_checklist_and_issues(monkeypatch, photo, case, code, failed):
    points = template_landmarks()
    if case == "dark":
        photo = photo // 6
    elif case == "bright":
        photo = np.full_like(photo, 255)
    elif case == "blur":
        photo = cv2.GaussianBlur(photo, (0, 0), 10)
    elif case == "no_face":
        points = None
    elif case == "yaw":
        points[IDX["nose_tip"], 0] += 60
    elif case == "roll":
        points[IDX["eye_outer_r"], 1] += 50
    monkeypatch.setattr(quality, "detect_landmarks", lambda _: points)
    report = quality.check(photo)
    json.dumps(report, allow_nan=False)
    assert report["detector"] == "mediapipe"
    assert report["ok"] == (case in ("good", "yaw", "roll"))  # lệch góc chỉ nhắc, không chặn
    if failed:
        assert any(issue["code"] == code and issue["message"] for issue in report["issues"])
        check = next(c for c in report["checks"] if c["key"] == failed)
        assert check["warn"] if report["ok"] else not check["ok"]
    else:
        assert len(report["checks"]) == 5
        assert all(c["label"] and c["ok"] for c in report["checks"])


def test_fallback_without_detectors(monkeypatch, photo):
    def missing(_):
        raise quality.LandmarkModelMissing

    monkeypatch.setattr(quality, "detect_landmarks", missing)
    monkeypatch.delattr(cv2, "CascadeClassifier", raising=False)
    report = quality.check(photo)
    assert not report["ok"] and report["detector"] == "none"
    assert report["issues"][0]["code"] == "detector_unavailable"


@pytest.mark.parametrize("box", [None, (190, 180, 410, 500)])
def test_haar_fallback(monkeypatch, photo, box):
    def missing(_):
        raise quality.LandmarkModelMissing

    monkeypatch.setattr(quality, "detect_landmarks", missing)
    monkeypatch.setattr(quality, "_haar", lambda _: box)
    report = quality.check(photo)
    assert report["detector"] == "haar"
    assert report["ok"] == (box is not None)
    assert "roll_degrees" not in report["metrics"]


def test_trim_borders_strips_black_and_white_within_limit(photo):
    # Thêm viền đen 40 px trên/dưới (~5,7%) và viền trắng 30 px trái/phải (~5%).
    bordered = cv2.copyMakeBorder(photo, 40, 40, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    bordered = cv2.copyMakeBorder(
        bordered, 0, 0, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    trimmed, changed = preprocess.trim_borders(bordered)
    assert changed
    assert trimmed.shape == photo.shape

    # Ảnh bình thường không có viền và ảnh đơn sắc không bị cắt nhầm.
    same, changed_plain = preprocess.trim_borders(photo)
    assert not changed_plain and same.shape == photo.shape
    solid = np.full((500, 500, 3), 255, dtype=np.uint8)
    same_solid, changed_solid = preprocess.trim_borders(solid)
    assert not changed_solid and same_solid.shape == solid.shape

    # Viền dày 25% chỉ được cắt tối đa 12% mỗi cạnh.
    thick = cv2.copyMakeBorder(photo, 200, 200, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    capped, capped_changed = preprocess.trim_borders(thick)
    assert capped_changed
    max_cut = int(thick.shape[0] * preprocess.BORDER_MAX_RATIO)
    assert capped.shape[0] == thick.shape[0] - 2 * max_cut


def test_normalize_for_ai_and_readiness_score(monkeypatch, photo):
    monkeypatch.setattr(quality, "detect_landmarks", lambda _: template_landmarks())

    # Ảnh đạt chuẩn: không biến đổi pixel và readiness_score cao.
    good_rep = quality.check(photo)
    assert good_rep["ok"] and 85 <= good_rep["readiness_score"] <= 100
    out_good, meta_good = preprocess.normalize_for_ai(photo, good_rep)
    assert meta_good["steps_applied"] == []
    assert np.array_equal(out_good, photo)

    # Ảnh hơi tối (V trong [45, 70)): nâng sáng gamma nhẹ trong [0.82, 0.92].
    dim = np.clip((photo.astype(np.float32) * 0.34), 0, 255).astype(np.uint8)
    dim_rep = quality.check(dim)
    assert 45.0 <= dim_rep["metrics"]["brightness"] < 70.0
    out_dim, meta_dim = preprocess.normalize_for_ai(dim, dim_rep)
    assert "gamma_lift" in meta_dim["steps_applied"]
    assert 0.82 <= meta_dim["gamma"] <= 0.92
    assert float(out_dim.mean()) > float(dim.mean())
    assert dim_rep["readiness_score"] < good_rep["readiness_score"]

    # Ảnh ám vàng > 18%: cân bằng trắng Gray-World có giảm chấn kẹp [0.90, 1.10].
    tinted = photo.copy()
    tinted[:, :, 0] = np.clip(tinted[:, :, 0] * 0.55, 0, 255).astype(np.uint8)
    tinted[:, :, 2] = np.clip(tinted[:, :, 2] * 1.15, 0, 255).astype(np.uint8)
    out_wb, meta_wb = preprocess.normalize_for_ai(tinted, {"metrics": {"brightness": 130.0}})
    assert "damped_gray_world" in meta_wb["steps_applied"]
    assert all(0.90 <= g <= 1.10 for g in meta_wb["wb_gains"])
    assert not np.array_equal(out_wb, tinted)

    # Ảnh bị chặn: readiness_score <= 49.
    blocked_rep = quality.check(photo // 6)
    assert not blocked_rep["ok"] and blocked_rep["readiness_score"] <= 49

    # prepare_for_model kết hợp cắt viền + chuẩn hóa.
    bordered_dim = cv2.copyMakeBorder(dim, 30, 30, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    prepped, prep_meta = preprocess.prepare_for_model(bordered_dim, dim_rep)
    assert prep_meta["border_trimmed"]
    assert "trim_borders" in prep_meta["steps_applied"]
    assert "gamma_lift" in prep_meta["steps_applied"]
    assert prepped.shape == dim.shape


def test_identity_sface_tier_thresholds(monkeypatch, photo):
    fake = Mock()
    fake.alignCrop.side_effect = lambda img, row: np.zeros((112, 112, 3), dtype=np.uint8)
    fake.feature.side_effect = [
        np.ones((1, 128), dtype=np.float32),
        np.full((1, 128), 2.0, dtype=np.float32),
    ]
    monkeypatch.setattr(identity, "_load_sface", lambda: fake)
    pts = template_landmarks()
    batch = {"chinh_dien": (photo, pts), "trai": (photo, pts)}

    for score, expected, blocking, confirm in [
        (0.45, "match", False, False),
        (0.25, "uncertain", False, True),
        (0.12, "mismatch", True, False),
    ]:
        fake.feature.side_effect = [
            np.ones((1, 128), dtype=np.float32),
            np.full((1, 128), 2.0, dtype=np.float32),
        ]
        fake.match.return_value = score
        res = identity.verify_batch(batch)
        assert res["method"] == "sface"
        assert res["status"] == expected
        assert res["blocking"] is blocking
        assert res["needs_confirm"] is confirm
        assert res["pairs"] == [{"view": "trai", "score": round(score, 4), "status": expected}]
        # Xác nhận face_row đúng 15 phần tử float32 theo hợp đồng YuNet/SFace.
        row_arg = fake.alignCrop.call_args[0][1]
        assert row_arg.shape == (15,) and row_arg.dtype == np.float32


def test_identity_mediapipe_fallback_match_uncertain_mismatch(monkeypatch):
    monkeypatch.setattr(identity, "_load_sface", lambda: None)
    rng = np.random.default_rng(7)
    base_skin = np.clip(
        np.full((700, 600, 3), (120, 145, 185), dtype=np.int16)
        + rng.integers(-8, 9, (700, 600, 3)),
        0,
        255,
    ).astype(np.uint8)
    # Cùng người xoay mặt 35° (hình học dọc bền góc quay + màu da tương đồng) -> match.
    c0 = turned(0) * 0.13 + [300, 350]
    c35 = turned(-35) * 0.13 + [300, 350]
    match_res = identity.verify_batch({"chinh_dien": (base_skin, c0), "trai": (base_skin, c35)})
    assert match_res["method"] == "mediapipe_fallback"
    assert match_res["status"] == "match" and not match_res["blocking"]
    assert match_res["pairs"][0]["score"] >= 0.72

    # Cùng hình học nhưng màu da lệch mạnh (khác tông hoàn toàn) -> uncertain.
    cool_skin = np.clip(
        np.full((700, 600, 3), (210, 160, 95), dtype=np.int16) + rng.integers(-8, 9, (700, 600, 3)),
        0,
        255,
    ).astype(np.uint8)
    uncertain_res = identity.verify_batch({"chinh_dien": (base_skin, c0), "trai": (cool_skin, c35)})
    assert uncertain_res["status"] == "uncertain"
    assert uncertain_res["needs_confirm"] and not uncertain_res["blocking"]
    assert 0.45 <= uncertain_res["pairs"][0]["score"] < 0.72

    # Khác cả tỉ lệ hình học lẫn màu da -> mismatch (chặn cứng).
    other_pts = c35.copy()
    other_pts[IDX["brow_r"], 1] += 25
    other_pts[IDX["brow_l"], 1] += 25
    other_pts[IDX["nose_tip"], 1] += 40
    other_pts[IDX["subnasale"], 1] += 40
    other_pts[IDX["mouth_r"], 1] += 40
    other_pts[IDX["mouth_l"], 1] += 40
    mismatch_res = identity.verify_batch(
        {"chinh_dien": (base_skin, c0), "trai": (cool_skin, other_pts)}
    )
    assert mismatch_res["status"] == "mismatch" and mismatch_res["blocking"]
    assert mismatch_res["pairs"][0]["score"] < 0.45


def test_auto_assign_batch_classifies_views_and_detects_duplicates(monkeypatch):
    monkeypatch.setattr(identity, "_load_sface", lambda: None)

    def make_tagged(tag: int) -> bytes:
        tile = np.random.default_rng(1).integers(70, 210, (20, 20, 3), dtype=np.uint8)
        img = np.tile(tile, (35, 30, 1))
        img[:40, :40] = tag
        return cv2.imencode(".png", img)[1].tobytes()

    def fake_lm(img):
        tag = int(img[:40, :40].mean())
        if tag > 200:
            return template_landmarks()
        return turned(-35 if tag > 100 else 35) * 0.13 + [300, 350]

    monkeypatch.setattr(quality, "detect_landmarks", fake_lm)
    batch = quality.auto_assign_batch(
        [("r.png", make_tagged(20)), ("f.png", make_tagged(250)), ("l.png", make_tagged(150))]
    )
    assert batch["ok"]
    assert set(batch["views"]) == {"chinh_dien", "trai", "phai"}
    assert batch["views"]["chinh_dien"]["index"] == 1
    assert batch["views"]["trai"]["index"] == 2
    assert batch["views"]["phai"]["index"] == 0
    for v, item in batch["views"].items():
        assert item["detected_view"] == v
        assert item["report"]["ok"] and item["report"]["readiness_score"] > 0
    assert batch["unassigned"] == []
    assert batch["identity"]["status"] == "match"

    # Hai ảnh cùng góc chính diện -> phát hiện duplicate_view.
    dup = quality.auto_assign_batch([("f1.png", make_tagged(250)), ("f2.png", make_tagged(250))])
    assert not dup["ok"]
    assert list(dup["views"]) == ["chinh_dien"]
    assert len(dup["unassigned"]) == 1 and dup["unassigned"][0]["code"] == "duplicate_view"


def test_inspect_with_landmarks_returns_scaled_points(monkeypatch, photo):
    big = cv2.resize(photo, (1200, 1400))
    pts = template_landmarks()
    monkeypatch.setattr(quality, "detect_landmarks", lambda img: pts)
    raw = cv2.imencode(".png", big)[1].tobytes()
    bgr, rep, scaled = quality.inspect_with_landmarks(raw)
    assert bgr is not None and rep["ok"] and scaled is not None
    assert scaled.shape == pts.shape
    # Ảnh gốc 1400 > CHECK_SIDE (1024) nên mốc trả về đã nhân về hệ toạ độ ảnh gốc.
    assert scaled[:, 1].max() > pts[:, 1].max()


def test_download_sface_verifies_sha256(tmp_path, monkeypatch):
    from backend import download_sface

    payload = b"fake-sface-model-bytes"
    expected_sha = download_sface.hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(download_sface, "SFACE_SHA256", expected_sha)

    def fake_retrieve(url, dst):
        dst.write_bytes(payload)
        return str(dst), SimpleNamespace()

    monkeypatch.setattr(download_sface.urllib.request, "urlretrieve", fake_retrieve)
    target = tmp_path / "sface.onnx"
    out = download_sface.download(target)
    assert out == target and target.read_bytes() == payload

    # Sai SHA-256 -> từ chối và không để lại tệp hỏng.
    bad_target = tmp_path / "bad.onnx"
    monkeypatch.setattr(download_sface, "SFACE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        download_sface.download(bad_target)
    assert not bad_target.exists() and not bad_target.with_suffix(".onnx.part").exists()
