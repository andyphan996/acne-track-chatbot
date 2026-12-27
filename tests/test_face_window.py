"""Khung quanh mặt, phóng ảnh nhỏ, ngưỡng đốm thâm: phần không cần trọng số."""

import hashlib

import numpy as np
import pytest
from PIL import Image

from vision.common import stale_weights
from vision.face_window import crop_to_face, face_window, fit_like_server
from vision.lesion_types import TYPES, assign_types


def _face(cx, cy, w, h):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx, cy]], dtype=float)


def test_no_face_or_margin_off_keeps_whole_image():
    assert face_window(None, 300, 400, 1.6) == (0, 0, 300, 400)
    assert face_window(_face(150, 200, 60, 80), 300, 400, 0) == (0, 0, 300, 400)
    assert face_window(np.full((3, 2), 5.0), 300, 400, 1.6) == (0, 0, 300, 400)  # điểm mốc suy biến
    assert face_window(_face(-900, -900, 60, 80), 300, 400, 1.6) == (0, 0, 300, 400)


def test_far_face_gets_square_window_around_it():
    assert face_window(_face(500, 400, 150, 200), 1000, 1000, 1.6) == (340, 240, 660, 560)


def test_window_shrinks_smoothly_without_a_switch():
    """Hai lần chụp gần giống nhau phải cho khung gần giống nhau, không bật/tắt đột ngột."""
    sizes = [
        max(
            face_window(_face(500, 500, s * 0.8, s), 1000, 1000, 1.6)[2:]
            - np.array(face_window(_face(500, 500, s * 0.8, s), 1000, 1000, 1.6)[:2])
        )
        for s in range(200, 900, 5)
    ]
    assert sizes[-1] == 1000 and max(np.diff(sizes)) <= 10 and min(np.diff(sizes)) >= 0


def test_crop_returns_offset_and_same_object_when_full():
    im = Image.new("RGB", (1000, 1000))
    crop, off = crop_to_face(im, _face(500, 400, 150, 200), 1.6)
    assert crop.size == (320, 320) and off == (340, 240)
    assert crop_to_face(im, None, 1.6)[0] is im


class _FakeYolo:
    """Báo một hộp ở đúng chỗ sáng duy nhất của ô, để kiểm tra tọa độ trả về."""

    def __init__(self):
        self.tiles = []

    def predict(self, crops, **_):
        from types import SimpleNamespace

        import torch

        out = []
        for c in crops:
            self.tiles.append(c.shape)
            ys, xs = np.nonzero(c[..., 0] > 128)
            box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if len(xs) else []
            b = torch.tensor(np.array(box, dtype=np.float32)).reshape(-1, 4)

            class Boxes:
                xyxy = b
                conf = 0.5 + (b[:, 2] - b[:, 0]) / 2000  # hộp trọn điểm cao hơn mẩu bị cắt

                def __len__(self):
                    return len(self.xyxy)

            out.append(SimpleNamespace(boxes=Boxes()))
        return out


@pytest.mark.parametrize("up", [1.0, 1.5, 2.0])
def test_upscaling_keeps_boxes_in_original_pixels(up):
    pytest.importorskip("torch")
    from vision.m1_infer import detect_lesions

    a = np.zeros((800, 1000, 3), dtype=np.uint8)
    a[300:340, 500:560] = 255
    cfg = dict(resize_long_side=2048, tile=640, overlap=128, imgsz=640, conf=0.1, iou_merge=0.3)
    fake = _FakeYolo()
    r = detect_lesions(fake, Image.fromarray(a), {**cfg, "max_upscale": up})
    best = r.boxes[np.argmax((r.boxes[:, 2] - r.boxes[:, 0]) * (r.boxes[:, 3] - r.boxes[:, 1]))]
    assert np.allclose(best, [500, 300, 560, 340], atol=2)
    assert len(fake.tiles) == {1.0: 4, 1.5: 9, 2.0: 12}[up]


def test_large_image_is_never_upscaled():
    pytest.importorskip("torch")
    from vision.m1_infer import detect_raw

    fake = _FakeYolo()
    cfg = dict(resize_long_side=640, tile=640, overlap=128, imgsz=640, max_upscale=2.0)
    detect_raw(fake, Image.new("RGB", (1280, 640)), cfg, 0.1)
    assert fake.tiles == [(320, 640, 3)]  # thu nhỏ như lúc train


@pytest.mark.parametrize("side", [400, 700, 1024])
def test_small_photo_is_not_upscaled_twice(side):
    """Ảnh nhỏ: máy chủ phóng lên 1024, M1 dừng ở 1280 chứ không lên 2048 (5,12 lần)."""
    pytest.importorskip("torch")
    from vision.common import load_config
    from vision.m1_infer import detect_lesions, upscale_limits, upscaled_size

    served = fit_like_server(Image.new("RGB", (side, side * 3 // 4)))
    assert max(served.size) == 1024
    m1 = load_config()["m1"]
    limits = upscale_limits(m1, served.size)
    assert max(upscaled_size(served.size, limits)) == 1280
    assert max(upscaled_size((500, 600), limits)) <= 1280  # sau khi cắt khung mặt
    fake = _FakeYolo()
    detect_lesions(fake, served, limits)
    small = len(fake.tiles)
    fake.tiles.clear()
    detect_lesions(fake, served, m1)
    assert small <= len(fake.tiles) / 2


def test_service_applies_the_small_photo_limit():
    """Chính VisionService phải dùng giới hạn này, theo cỡ ảnh đầy đủ chứ không theo khung mặt."""
    pytest.importorskip("ultralytics")
    from vision.common import load_config
    from vision.service import VisionService

    svc = VisionService.__new__(VisionService)
    svc.cfg = load_config()
    svc.m1, svc.m1_cfg, svc.types_run = _FakeYolo(), svc.cfg["m1"], None
    a = np.zeros((300, 400, 3), dtype=np.uint8)
    a[100:110, 200:220] = 255
    boxes, scores, names, _ = svc.find_lesions(fit_like_server(Image.fromarray(a)), None)
    assert len(svc.m1.tiles) == 6  # 1280 x 960; phóng lên 2048 x 1536 thì là 12 ô
    assert names == ["lesion"] * len(boxes) and len(scores) == len(boxes) >= 1
    assert np.allclose(boxes[scores.argmax()], [512, 256, 563, 282], atol=4)  # pixel ảnh 1024


def test_larger_photo_keeps_the_old_path():
    pytest.importorskip("torch")
    from vision.common import load_config
    from vision.m1_infer import upscale_limits, upscaled_size

    m1 = load_config()["m1"]
    assert upscale_limits(m1, (1025, 700)) is m1
    assert upscaled_size((1280, 960), m1) == (2048, 1536)


@pytest.mark.parametrize("size", [(400, 300), (1024, 768), (900, 1500), (3000, 4000), (301, 777)])
def test_fit_like_server_matches_the_backend(size):
    app = pytest.importorskip("backend.app")
    a = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    assert np.array_equal(np.asarray(fit_like_server(Image.fromarray(a))), app.fit_size(a))


def test_dark_spot_needs_confidence():
    p = np.array([[0.05, 0.4, 0, 0, 0.55], [0.1, 0.1, 0, 0, 0.8], [0.02, 0, 0, 0.48, 0.5]])

    def names(k):
        return [TYPES[i] for i in k]

    assert names(assign_types(p, 0.7)) == ["dark_spot", "dark_spot", "dark_spot"]
    # dưới ngưỡng thì thành loại đứng kế, nhưng không bao giờ thành nốt/nang thiếu chắc chắn
    assert names(assign_types(p, 0.7, 0.7)) == ["papule", "dark_spot", "comedone"]


def test_old_weights_are_reported(tmp_path):
    (tmp_path / "moi.onnx").write_bytes(b"moi")
    (tmp_path / "cu.onnx").write_bytes(b"cu")
    digest = hashlib.sha256(b"moi").hexdigest()[:16]
    expected = {"moi.onnx": digest, "cu.onnx": digest, "thieu.onnx": digest}
    assert stale_weights(tmp_path, expected) == ["cu.onnx"]


def test_m2_choice_follows_the_rule_written_before_training():
    pytest.importorskip("torch")
    from vision.kaggle_m2.chay import RUNS
    from vision.kaggle_m2.chon import choose

    def r(score, clean=0.90):
        return {"score": score, "goc": {"qwk": clean}}

    now = r(0.80)
    runs = {f"{a}_{s}": r(0.82) for a, s in RUNS}
    runs["basic_42"] = r(0.95)  # đối chứng một seed: điểm cao cũng không được chọn
    runs["phone_far_43"] = r(0.90)  # seed may mắn: tính vào trung bình, không được triển khai
    got = choose(runs, now)
    assert (got["recipe"], got["tag"], got["replace"]) == ("phone_far", "phone_far_42", True)
    assert not choose(runs | {"phone_far_42": r(0.85, 0.87)}, now)["replace"]  # ảnh rõ tụt > 0,02
    assert not choose(runs | {"phone_far_42": r(0.79)}, now)["replace"]  # kém bản đang dùng
    runs.pop("phone_44")
    with pytest.raises(SystemExit, match="phone_44"):  # thiếu seed thì không chọn
        choose(runs, now)
