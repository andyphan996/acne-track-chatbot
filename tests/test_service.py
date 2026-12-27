"""TH9 - Kiểm thử dịch vụ M1 + M2 (phần cần trọng số tự skip nếu chưa có models/)."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision.common import ROOT

pytest.importorskip("cv2")
pytest.importorskip("ultralytics")
from vision.lesion_types import COUNT_TYPES, DARK_SPOT  # noqa: E402
from vision.service import MIN_SIDE, REGIONS, SEVERITY_KEYS, open_image, region_of  # noqa: E402

MODELS = ROOT / "models"


def _has(*stems: str) -> bool:
    """Mỗi mô hình có bản ONNX hoặc bản PyTorch là đủ."""
    return all(any((MODELS / (s + e)).exists() for e in (".onnx", ".pt", ".pth")) for s in stems)


HAS_MODELS = _has("m1_lesion_yolo11s", "m2_grade_convnext_t")


def test_region_of_layout():
    face = (100, 100, 300, 400)  # rộng 200, cao 300
    assert region_of(200, 150, face) == "tran"
    assert region_of(200, 380, face) == "cam"
    assert region_of(200, 250, face) == "mui"
    assert region_of(270, 250, face) == "ma_trai"  # nửa phải ảnh = má trái người dùng
    assert region_of(130, 250, face) == "ma_phai"


# ---------- đọc ảnh đầu vào: không cần trọng số ----------
def _encoded(im: Image.Image, fmt: str = "PNG", **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("data", [b"", b"khong phai anh", b"\xff\xd8\xff\xe0" + b"\x00" * 50])
def test_unreadable_image_raises_value_error(data, tmp_path):
    with pytest.raises(ValueError, match="Không đọc được ảnh"):
        open_image(data)
    f = tmp_path / "hong.jpg"
    f.write_bytes(data)
    with pytest.raises(ValueError, match="Không đọc được ảnh"):
        open_image(f)


def test_truncated_jpeg_raises_value_error():
    rng = np.random.default_rng(0)
    full = _encoded(Image.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)), "JPEG")
    with pytest.raises(ValueError, match="Không đọc được ảnh"):
        open_image(full[: len(full) // 2])


def test_missing_file_is_not_reported_as_corrupt(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_image(tmp_path / "khong_co.jpg")


def test_all_input_kinds_give_same_image(tmp_path):
    arr = np.random.default_rng(1).integers(0, 255, (80, 100, 3), dtype=np.uint8)
    im = Image.fromarray(arr)
    path = tmp_path / "a.png"
    im.save(path)
    for src in (arr, im, path, str(path), path.read_bytes()):
        assert np.array_equal(np.asarray(open_image(src)), arr)
    assert open_image(arr[..., 0]).mode == "RGB"  # ảnh xám


def test_exif_rotation_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # máy cầm dọc: cần xoay 90 độ
    data = _encoded(Image.new("RGB", (200, 100)), "JPEG", exif=exif)
    assert open_image(data).size == (100, 200)


def test_min_size_boundary():
    assert open_image(Image.new("RGB", (MIN_SIDE, 300))).width == MIN_SIDE
    with pytest.raises(ValueError, match="quá nhỏ"):
        open_image(Image.new("RGB", (MIN_SIDE - 1, 300)))


@pytest.mark.parametrize("missing", ["m1_lesion_yolo11s", "m2_grade_convnext_t"])
def test_missing_required_weights(tmp_path, missing, monkeypatch):
    from vision.service import VisionService

    if missing.startswith("m2"):
        (tmp_path / "m1_lesion_yolo11s.onnx").touch()
    monkeypatch.setattr("ultralytics.YOLO", lambda *a, **kw: pytest.fail("loaded too soon"))
    with pytest.raises(FileNotFoundError, match=missing):
        VisionService(tmp_path)


@pytest.mark.parametrize("prefer_onnx", [True, False])
def test_onnx_only_without_optional_types(tmp_path, monkeypatch, prefer_onnx):
    from vision.service import VisionService

    ort = pytest.importorskip("onnxruntime")
    from unittest.mock import Mock

    m1 = tmp_path / "m1_lesion_yolo11s.onnx"
    m2 = tmp_path / "m2_grade_convnext_t.onnx"
    m1.touch()
    m2.touch()
    yolo, session = Mock(), Mock()
    session.return_value.get_inputs.return_value = [Mock()]
    monkeypatch.setattr("ultralytics.YOLO", yolo)
    monkeypatch.setattr(ort, "InferenceSession", session)
    service = VisionService(tmp_path, prefer_onnx=prefer_onnx)
    yolo.assert_called_once_with(str(m1), task="detect")
    assert session.call_args.args[0] == str(m2)
    assert service.types_run is None


def test_fusion_is_read_from_json_not_pickle(tmp_path, monkeypatch, caplog):
    from unittest.mock import Mock

    from vision.common import GradeFusion
    from vision.service import VisionService

    ort = pytest.importorskip("onnxruntime")
    for name in ("m1_lesion_yolo11s.onnx", "m2_grade_convnext_t.onnx"):
        (tmp_path / name).touch()
    session = Mock()
    session.return_value.get_inputs.return_value = [Mock()]
    monkeypatch.setattr("ultralytics.YOLO", Mock())
    monkeypatch.setattr(ort, "InferenceSession", session)
    (tmp_path / "grade_fusion_logreg.pkl").write_bytes(b"khong duoc doc")
    assert VisionService(tmp_path).fusion is None  # gói cũ: chỉ dùng M2, có cảnh báo
    assert "grade_fusion_logreg.pkl" in caplog.text
    spec = {"version": 1, "classes_": [0, 1, 2, 3], "coef_": [[0] * 5] * 4, "intercept_": [0] * 4}
    (tmp_path / "grade_fusion_logreg.json").write_text(json.dumps(spec), encoding="utf-8")
    assert isinstance(VisionService(tmp_path).fusion, GradeFusion)


def test_huge_image_raises_value_error(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 5000)  # quá 2 lần ngưỡng thì PIL từ chối
    with pytest.raises(ValueError, match="quá lớn"):
        open_image(_encoded(Image.new("RGB", (200, 200))))


# ---------- phân độ chỉ dùng tổn thương đang hoạt động: không cần trọng số ----------
def _stub_service(kinds: list[str], p_m2: list[float]):
    """VisionService thật, chỉ thay M1, bộ phân loại loại và M2 bằng kết quả cho sẵn."""
    from vision.common import load_config
    from vision.service import VisionService

    class Fusion:
        seen = []

        def predict_proba(self, p, active):
            self.seen.append(list(active))
            return np.asarray(p, dtype=float)

    svc = VisionService.__new__(VisionService)
    svc.cfg = load_config()
    svc.types_run, svc.hayashi_bounds, svc.qhat = object(), [5, 20, 50], [0.9] * 4
    svc.fusion = Fusion()
    svc.m2_probs = lambda im: np.array(p_m2)
    n = len(kinds)
    boxes = np.tile([10.0, 10.0, 30.0, 30.0], (n, 1)).reshape(n, 4)
    svc.find_lesions = lambda im, lm: (boxes, np.full(n, 0.5), kinds, np.full(n, 0.9))
    return svc


SEVERE = [0.02, 0.03, 0.25, 0.70]


def test_only_dark_spots_is_never_severe():
    svc = _stub_service([DARK_SPOT] * 60, SEVERE)
    out = svc.predict(Image.new("RGB", (300, 300)))
    assert len(out["dark_spots"]) == 60 and out["lesions"] == []
    assert sum(out["counts_by_type"].values()) == 0
    assert out["severity"] in {"nhe", "trung_binh"} and out["severity_hayashi"] == "nhe"
    assert out["severity"] in out["severity_set"]
    assert not {"nang", "rat_nang"} & set(out["severity_set"])
    assert out["severity_probs"]["nang"] == out["severity_probs"]["rat_nang"] == 0


@pytest.mark.parametrize("dark", [0, 7, 300])
def test_grading_uses_exactly_the_counts_shown(dark):
    kinds = ["papule"] * 8 + ["pustule"] * 4 + [DARK_SPOT] * dark
    svc = _stub_service(kinds, SEVERE)
    out = svc.predict(Image.new("RGB", (300, 300)))
    assert sum(out["counts_by_type"].values()) == 12
    assert svc.fusion.seen[-1] == [12]  # đốm thâm không lọt vào bản kết hợp
    assert out["severity_hayashi"] == "trung_binh"  # luật Hayashi trên 12, không phải 12 + dark
    assert out["severity"] == "rat_nang" and len(out["dark_spots"]) == dark


# ---------- cần trọng số ----------
@pytest.fixture(scope="module")
def svc():
    if not HAS_MODELS:
        pytest.skip("chưa có trọng số trong models/")
    from vision.service import VisionService

    return VisionService()


def _sample_image() -> Path:
    imgs = sorted((ROOT / "data/processed/acne04/images").glob("*.jpg"))
    return imgs[0] if imgs else ROOT / "tests/data/face.jpg"  # máy không có ACNE04


def _check(out: dict) -> None:
    has_types = "lesion" not in out["counts_by_type"]
    assert set(out["counts_by_type"]) == (set(COUNT_TYPES) if has_types else {"lesion"})
    assert set(out["counts_by_region"]) == set(REGIONS)
    n = len(out["lesions"])
    assert sum(out["counts_by_type"].values()) == sum(out["counts_by_region"].values()) == n
    for les in out["lesions"]:
        assert len(les["box"]) == 4 and les["region"] in REGIONS and 0 <= les["score"] <= 1
        assert les["type"] in out["counts_by_type"]
    assert all(d["type"] == DARK_SPOT for d in out["dark_spots"])
    assert out["severity"] in SEVERITY_KEYS and out["severity"] in out["severity_set"]
    idx = sorted(SEVERITY_KEYS.index(s) for s in out["severity_set"])
    assert idx == list(range(idx[0], idx[-1] + 1))  # tập liền nhau
    assert abs(sum(out["severity_probs"].values()) - 1) < 1e-3
    assert "tham khảo" in out["disclaimer"]


def test_predict_schema(svc):
    out = svc.predict(_sample_image())
    _check(out)
    fused = (MODELS / "grade_fusion_logreg.json").exists()
    assert out["severity_source"].startswith("fusion_logreg" if fused else "m2")
    assert svc.predict(_sample_image().read_bytes())["lesions"] == out["lesions"]


def test_predict_edge_cases(svc):
    rng = np.random.default_rng(0)
    noface = svc.predict(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
    assert noface["face_detected"] is False
    _check(noface)
    with Image.open(_sample_image()) as src:
        for im in (src.rotate(90, expand=True), src.convert("L"), src.convert("RGBA")):
            _check(svc.predict(im))
    _check(svc.predict(Image.new("RGB", (MIN_SIDE, MIN_SIDE))))  # nhỏ nhất được nhận, 0 tổn thương


def test_predict_feeds_tracking_compare(svc):
    """TH12 (phần làm được khi chưa có backend): đầu ra predict() vào thẳng module theo dõi."""
    compare = pytest.importorskip("tracking.compare").compare
    schemas = pytest.importorskip("tracking.schemas")
    les = svc.predict(_sample_image())["lesions"]
    req = schemas.CompareRequest.model_validate(
        {"base_lesions": les, "new_lesions": les, "days_between": 14, "on_treatment": False}
    )
    out = compare(None, None, req.base_lesions, req.new_lesions, 14, False)
    assert out["new"] == 0 and out["healed"] == 0  # cùng một ảnh: không có gì mới, không có gì lành
