import json

import pytest
from PIL import Image

from realset.evaluate import score
from vision.predict_folder import predict_folder


def _m12(path):
    if path.stem == "RS002_1":
        raise ValueError("Ảnh quá nhỏ")
    return {
        "counts_by_type": {"comedone": 3, "papule": 1, "pustule": 0, "nodule": 0},
        "severity": "nhe",
        "severity_set": ["nhe", "trung_binh"],
    }


def _m3(path):
    return {
        "acne_type_probs": {"mun_trung_ca": 0.9, "khac": 0.1},
        "acne_type_set": ["mun_trung_ca"],
    }


def test_output_feeds_kg8_score(tmp_path):
    for name in ("RS001_1", "RS002_1", "RS003_1"):
        Image.new("RGB", (80, 80)).save(tmp_path / f"{name}.jpg")
    out = tmp_path / "predictions.jsonl"
    assert predict_folder(tmp_path, out, [_m12, _m3]) == ["RS002_1.jpg"]
    preds = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    assert [p["image_id"] for p in preds] == ["RS001_1", "RS003_1"]

    base = {"acne_type": "mun_trung_ca", "comedone": "2", "papule": "1"}
    labels = [
        {**base, "image_id": "RS001_1", "severity": "nhe"},
        {**base, "image_id": "RS003_1", "severity": "trung_binh"},
    ]
    res = score(labels, preds)
    assert res["n_images"] == 2 and res["n_missing_predictions"] == 0
    assert res["m1"]["count_mae"] == 1
    assert res["m2"]["set_coverage"] == 1
    assert res["m3"]["accuracy"] == 1


def test_empty_folder_stops_clearly(tmp_path):
    with pytest.raises(SystemExit, match="Không có ảnh"):
        predict_folder(tmp_path, tmp_path / "p.jsonl", [_m12])
