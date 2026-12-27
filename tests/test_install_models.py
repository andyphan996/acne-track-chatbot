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


def test_install_zip_keeps_the_ensemble_folder(tmp_path):
    """m3_ket_hop/m3.onnx không được đè lên models/m3.onnx dự phòng."""
    zp = tmp_path / "w.zip"
    make_zip(zp, {"m3.onnx": b"nho", "m3_ket_hop/m3.onnx": b"to", "m3_ket_hop/m3_meta.json": b"{}"})
    install_models.install_zip(zp, tmp_path / "models")
    assert (tmp_path / "models" / "m3.onnx").read_bytes() == b"nho"
    assert (tmp_path / "models" / "m3_ket_hop" / "m3.onnx").read_bytes() == b"to"


def test_install_zip_rejects_paths_outside_the_folder(tmp_path):
    zp = tmp_path / "w.zip"
    make_zip(zp, {"a.onnx": b"1", "../ngoai.onnx": b"2"})
    with pytest.raises(ValueError, match="ngoai"):
        install_models.install_zip(zp, tmp_path / "models")
    assert not (tmp_path / "ngoai.onnx").exists() and not (tmp_path / "models").exists()


@pytest.mark.parametrize("env", [None, "models/m3.onnx", "models/khong_co.onnx"])
@pytest.mark.parametrize("layout", [[], ["m3.onnx"], ["m3_ket_hop/m3.onnx", "m3.onnx"]])
def test_m3_choice_is_the_same_as_the_backend(tmp_path, monkeypatch, layout, env):
    config = pytest.importorskip("backend.config")
    models, repo = tmp_path / "models", tmp_path / "w"
    for f in [models / name for name in layout] + [repo / "m3.onnx"]:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    if env:
        monkeypatch.setenv("M3_ONNX", str(tmp_path / env))
    else:
        monkeypatch.delenv("M3_ONNX", raising=False)
    monkeypatch.setattr(config, "M3_WEIGHTS", repo)
    monkeypatch.setattr(install_models, "MODELS", models)
    monkeypatch.setattr(install_models, "M3_DIR", repo)
    want = config.m3_paths(models)[0]
    got, missing = install_models.backend_m3()
    if want.exists():
        assert got.resolve() == want.resolve()
    else:
        assert got is None and "M3_ONNX" in missing[0]


def test_from_dir_without_onnxruntime_still_reports(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.onnx").write_bytes(b"123")
    sums = f"{hashlib.sha256(b'123').hexdigest()}  a.onnx\n"
    (tmp_path / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    monkeypatch.setattr(install_models, "installed", lambda p: p != "onnxruntime")
    monkeypatch.setattr(install_models, "install_m3", lambda p: pytest.fail("không được chép"))
    assert install_models.main(["--from-dir", str(tmp_path)]) == 0
    assert "thư viện onnxruntime" in capsys.readouterr().out


def test_report_lists_every_test_group(capsys):
    install_models.report()
    out = capsys.readouterr().out
    assert out.count("\n") >= len(install_models.NEEDS)


def test_report_needs_the_library_too(tmp_path, monkeypatch, capsys):
    """Có m3.onnx nhưng chưa cài onnxruntime thì không được in CHẠY."""
    weights = tmp_path / "m3.onnx"
    weights.touch()
    monkeypatch.setattr(install_models, "ROOT", tmp_path)
    monkeypatch.setattr(install_models, "MODELS", tmp_path / "models")
    monkeypatch.setattr(install_models, "M3_DIR", tmp_path)
    monkeypatch.setattr(install_models, "NEEDS", {install_models.M3: [weights]})
    monkeypatch.setattr(install_models, "installed", lambda p: True)
    assert install_models.report() == 0
    assert f"CHẠY    {install_models.M3}" in capsys.readouterr().out
    monkeypatch.setattr(install_models, "installed", lambda p: p != "onnxruntime")
    assert install_models.report() == 1
    assert "thư viện onnxruntime" in capsys.readouterr().out


def test_real_modules_need_m2_and_a_complete_m3(tmp_path, monkeypatch, capsys):
    im, models = install_models, tmp_path / "models"
    folder = models / "m3_ket_hop"
    folder.mkdir(parents=True)
    needs = [models / p.name for p in im.NEEDS[im.REAL]]
    assert "m2_grade_convnext_t.onnx" in [p.name for p in needs]
    for name, value in {"ROOT": tmp_path, "MODELS": models, "M3_DIR": tmp_path / "w"}.items():
        monkeypatch.setattr(im, name, value)
    monkeypatch.setattr(im, "NEEDS", {im.REAL: needs})
    monkeypatch.setattr(im, "installed", lambda p: True)
    monkeypatch.delenv("M3_ONNX", raising=False)
    monkeypatch.setattr(im, "stale_weights", lambda *a: [])  # tệp giả, không so SHA-256
    for p in needs:
        p.touch()

    assert im.report() == 1 and "m3_ket_hop/m3.onnx" in capsys.readouterr().out  # chưa có M3
    (models / "m3.onnx").touch()
    assert im.report() == 0 and "models/m3.onnx (bản dự phòng)" in capsys.readouterr().out
    (folder / "m3.onnx").touch()  # bản kết hợp được ưu tiên, nhưng thiếu meta thì chưa dùng được
    assert im.report() == 1 and "CẢNH BÁO thiếu" in capsys.readouterr().out
    (folder / "m3_meta.json").touch()
    assert im.report() == 0
    out = capsys.readouterr().out
    assert "models/m3_ket_hop/m3.onnx (bản kết hợp" in out and "CẢNH BÁO" not in out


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
