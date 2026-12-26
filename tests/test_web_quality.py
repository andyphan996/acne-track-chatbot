"""PH2 – tệp ảnh, góc chụp và đường dự phòng khi thiếu bộ dò."""

import io
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from backend import quality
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
