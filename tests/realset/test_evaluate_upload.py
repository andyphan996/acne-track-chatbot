"""Chỉ thay kết quả KG8 sau khi nhận đủ dự đoán thật."""

import json
from unittest.mock import Mock

import pytest
import requests

from realset.evaluate import predict, score


@pytest.fixture
def batch(tmp_path):
    for name in ("RS001.jpg", "RS002.jpg"):
        (tmp_path / name).write_bytes(b"test")
    out = tmp_path / "predictions.jsonl"
    out.write_bytes(b"old")
    return out


def response(body=None, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(body).encode()
    return result


@pytest.mark.parametrize("flag", ["demo", "mock"])
def test_reject_demo_before_writing_and_scoring(monkeypatch, batch, flag):
    predictions = [{"image_id": "RS001"}, {"image_id": "RS002", flag: True}]
    monkeypatch.setattr(
        requests.Session,
        "post",
        Mock(side_effect=[response({}), *[response(p) for p in predictions]]),
    )
    with pytest.raises(ValueError, match="RS002.*demo/mock"):
        predict(batch.parent, batch, "http://localhost/vision/predict", "image", False)
    assert batch.read_bytes() == b"old"
    with pytest.raises(ValueError, match="RS002.*demo/mock"):
        score([], predictions)


def test_incomplete_batch_keeps_previous_results(monkeypatch, batch):
    files = set(batch.parent.iterdir())
    monkeypatch.setattr(
        requests.Session,
        "post",
        Mock(side_effect=[response({}), response({}), response(status=422)]),
    )
    with pytest.raises(ValueError, match="RS002.jpg.*422"):
        predict(batch.parent, batch, "http://localhost/vision/predict", "image", False)
    assert batch.read_bytes() == b"old"
    assert set(batch.parent.iterdir()) == files


def test_complete_batch_replaces_results(monkeypatch, batch):
    post = Mock(side_effect=[response({}), response({"mock": False}), response({"demo": False})])
    monkeypatch.setattr(requests.Session, "post", post)
    predict(batch.parent, batch, "http://localhost/vision/predict", "image", False)
    assert post.call_args_list[0].args[0] == "http://localhost/api/session"
    rows = [json.loads(line) for line in batch.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"image_id": "RS001", "mock": False}, {"image_id": "RS002", "demo": False}]


@pytest.mark.parametrize("key", ["mun_nam", "mun_trung_ca"])
def test_score_handles_merged_or_separate_class(key):
    labels = [{"image_id": "RS001", "acne_type": "mun_nam", "severity": ""}]
    predictions = [{"image_id": "RS001", "acne_type_probs": {key: 1.0}, "acne_type_set": [key]}]
    result = score(labels, predictions)["m3"]
    assert result["accuracy"] == result["conformal_coverage"] == 1
