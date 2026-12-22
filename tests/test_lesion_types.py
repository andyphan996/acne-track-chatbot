"""TH2/TH4 - Thống nhất tên lớp, chống rò dữ liệu, cắt ô phân loại loại tổn thương."""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("imagehash")
from data.prepare_acne6 import (  # noqa: E402
    SOURCE_CLASSES,
    TYPE_MAP,
    LeakFilter,
    label_boxes,
    original_name,
    scu_subset,
)
from vision.lesion_types import TYPES, classify_lesions, crop_lesion  # noqa: E402


def test_type_map_covers_contract():
    assert {TYPE_MAP[c] for c in SOURCE_CLASSES} == set(TYPES)


@pytest.mark.parametrize(
    "path",
    ["train/images/levle0_376_jpg.rf.a0c.jpg", "test/images/levle0_376_png_jpg.rf.b.jpg"],
)
def test_original_name(path):
    assert original_name(path) == "levle0_376.jpg"


def test_label_boxes_bbox_and_polygon():
    out = label_boxes("1 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4\n\n")
    assert out[0] == pytest.approx((1, 0.4, 0.3, 0.6, 0.7))
    assert out[1] == pytest.approx((2, 0.1, 0.1, 0.3, 0.4))


def test_leak_filter_catches_flips_and_rotations():
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).resize((300, 300))
    other = Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).resize((300, 300))
    leak = LeakFilter()
    leak.add(base.resize((256, 256), Image.BILINEAR))
    assert leak.matches(base)
    assert leak.matches(base.transpose(Image.FLIP_LEFT_RIGHT))
    assert leak.matches(base.rotate(90))
    assert not leak.matches(other)


def test_scu_neighbours_share_subset():
    assert len({scu_subset(f"{i}.jpg", 42) for i in range(10, 15)}) == 1
    assert {scu_subset(f"{i}.jpg", 42) for i in range(300)} == {"train", "val", "test"}


def test_crop_is_centred_and_padded():
    im = Image.new("RGB", (2048, 1024), "black")
    im.paste((255, 0, 0), (1000, 500, 1016, 516))
    crop = np.asarray(crop_lesion(im, 1008, 508))
    assert crop.shape == (160, 160, 3) and crop[80, 80, 0] > 200 and crop[5, 5, 0] == 0
    assert crop_lesion(im, 0, 0).size == (160, 160)  # sát góc ảnh


def test_classify_lesions_shapes():
    im = Image.new("RGB", (200, 200))
    calls = []

    def run(x):
        calls.append(len(x))
        return np.tile(np.arange(len(TYPES), dtype=np.float32), (len(x), 1))

    assert classify_lesions(run, im, np.zeros((0, 4))).shape == (0, len(TYPES))
    p = classify_lesions(run, im, np.tile([10, 10, 20, 20], (70, 1)), batch=64)
    assert p.shape == (70, len(TYPES)) and calls == [64, 6]
    assert np.allclose(p.sum(1), 1)


def test_deploy_skips_excluded_sources_and_drops_stale_onnx(tmp_path, monkeypatch):
    import json

    from vision import train_types

    cfg = {"types": {"excluded_sources": ["det6"]}}
    monkeypatch.setattr(train_types, "resolve", lambda _cfg, key: tmp_path / key)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/lesion_type_convnext_t.onnx").write_text("cu")
    for name, f1 in (("hf", 0.5), ("hf+scu", 0.7), ("hf+det6+scu", 0.9)):
        d = tmp_path / "runs/types" / name
        d.mkdir(parents=True)
        (d / "best.pth").write_text(name)
        m = {"mean_macro_f1": f1}
        res = {"sources": name.split("+"), "val": m, "test": m}
        (d / "eval.json").write_text(json.dumps(res))
    train_types.deploy_best(cfg)
    assert (tmp_path / "models/lesion_type_convnext_t.pth").read_text() == "hf+scu"
    assert not (tmp_path / "models/lesion_type_convnext_t.onnx").exists()


def test_assign_types_needs_confident_nodule():
    from vision.lesion_types import assign_types

    p = np.array([[0.1, 0.3, 0.0, 0.6, 0.0], [0.1, 0.1, 0.0, 0.8, 0.0], [0.6, 0.4, 0.0, 0.0, 0.0]])
    assert [TYPES[k] for k in assign_types(p)] == ["nodule", "nodule", "comedone"]
    assert [TYPES[k] for k in assign_types(p, 0.7)] == ["papule", "nodule", "comedone"]
    assert p[0, 3] == 0.6  # không sửa xác suất gốc
    assert len(assign_types(np.zeros((0, 5)), 0.7)) == 0


def test_revisit_pick_respects_f1_floor():
    from vision.eval_revisit import pick

    r = {
        0.0: {"mean_macro_f1": 0.700, "false_new_nodules": 50},
        0.7: {"mean_macro_f1": 0.697, "false_new_nodules": 26},
        0.8: {"mean_macro_f1": 0.650, "false_new_nodules": 10},
    }
    assert pick(r) == 0.7
