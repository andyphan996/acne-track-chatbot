"""Test cài trọng số: kiểm tra SHA-256 trước khi ghi, không để M3 cũ ghi đè bản trong repo."""

import hashlib
import json
import zipfile

import pytest

from vision import install_models


def make_zip(path, files, corrupt=None):
    with zipfile.ZipFile(path, "w") as z:
        sums = []
        for name, blob in files.items():
            z.writestr(name, blob if name != corrupt else blob + b"x")
            sums.append(f"{hashlib.sha256(blob).hexdigest()}  {name}")
        z.writestr("SHA256SUMS.txt", "\n".join(sums) + "\n")
        z.writestr("DOC-TRUOC.txt", "chỉ dùng cho học thuật")


def test_install_zip_writes_files(tmp_path):
    zp = tmp_path / "w.zip"
    make_zip(zp, {"a.onnx": b"123", "b.json": b"{}"})
    names = install_models.install_zip(zp, tmp_path / "models")
    assert names == ["a.onnx", "b.json"]
    assert (tmp_path / "models" / "a.onnx").read_bytes() == b"123"
    assert not (tmp_path / "models" / "DOC-TRUOC.txt").exists()


def test_install_zip_rejects_corrupt_file_and_writes_nothing(tmp_path):
    zp = tmp_path / "w.zip"
    make_zip(zp, {"a.onnx": b"123", "b.json": b"{}"}, corrupt="b.json")
    with pytest.raises(ValueError, match="b.json"):
        install_models.install_zip(zp, tmp_path / "models")
    assert not (tmp_path / "models").exists()


def test_report_lists_every_test_group(capsys):
    install_models.report()
    out = capsys.readouterr().out
    assert out.count("\n") >= len(install_models.NEEDS)


def test_verify_dir_detects_changed_file(tmp_path):
    (tmp_path / "a.onnx").write_bytes(b"123")
    sums = f"{hashlib.sha256(b'123').hexdigest()}  a.onnx\n"
    (tmp_path / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    assert install_models.verify_dir(tmp_path) == ["a.onnx"]
    (tmp_path / "a.onnx").write_bytes(b"124")
    with pytest.raises(ValueError, match="a.onnx"):
        install_models.verify_dir(tmp_path)


def write_onnx(path, size):
    """ONNX nhỏ nhất có đầu vào ảnh `size` px, để giả một bản M3."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    dims = ["n", 3, size, size]
    x = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, dims)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, dims)
    graph = helper.make_graph(
        [helper.make_node("Identity", ["pixel_values"], ["y"])], "g", [x], [y]
    )
    opset = [helper.make_opsetid("", 17)]
    onnx.save(helper.make_model(graph, opset_imports=opset, ir_version=8), str(path))


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """Repo giả: M3 mới 300px trong vision/m3/weights, gói cũ (M3 224px) đã tải vào models/."""
    repo, models = tmp_path / "weights", tmp_path / "models"
    repo.mkdir()
    models.mkdir()
    write_onnx(repo / "m3.onnx", 300)
    (repo / "m3_meta.json").write_text(json.dumps({"preprocess": {"size": 300}}), encoding="utf-8")
    write_onnx(models / "m3.onnx", 224)
    digest = hashlib.sha256((models / "m3.onnx").read_bytes()).hexdigest()
    (models / "SHA256SUMS.txt").write_text(f"{digest}  m3.onnx\n", encoding="utf-8")
    monkeypatch.setattr(install_models, "ROOT", tmp_path)
    monkeypatch.setattr(install_models, "M3_DIR", repo)
    monkeypatch.setattr(install_models, "MODELS", models)
    monkeypatch.setattr(install_models, "NEEDS", {})
    return repo, models


def test_old_kaggle_bundle_never_overwrites_repo_m3(fake_repo, capsys):
    repo, models = fake_repo
    new = (repo / "m3.onnx").read_bytes()
    install_models.report()
    assert "CẢNH BÁO" in capsys.readouterr().out
    for _ in range(2):  # chạy lại lần hai vẫn qua dù SHA256SUMS.txt là của gói cũ
        assert install_models.main(["--from-dir", str(models)]) == 0
        assert (repo / "m3.onnx").read_bytes() == new
        assert (models / "m3.onnx").read_bytes() == new
    assert "CẢNH BÁO" not in capsys.readouterr().out


def test_explicit_old_m3_is_rejected_before_writing(fake_repo):
    repo, models = fake_repo
    new = (repo / "m3.onnx").read_bytes()
    with pytest.raises(ValueError, match="không cùng bản M3"):
        install_models.main(["--m3", str(models / "m3.onnx")])
    assert (repo / "m3.onnx").read_bytes() == new
