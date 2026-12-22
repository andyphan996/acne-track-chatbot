"""Test cài trọng số từ gói zip: kiểm tra SHA-256 trước khi ghi."""

import hashlib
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
