"""Backend chọn đúng file M3: bản kết hợp nếu có, và luôn đi với m3_meta.json của chính nó."""

from backend import config


def test_prefers_ensemble_with_its_own_meta(tmp_path, monkeypatch):
    monkeypatch.delenv("M3_ONNX", raising=False)
    repo_meta = config.M3_WEIGHTS / "m3_meta.json"
    assert config.m3_paths(tmp_path) == (config.M3_WEIGHTS / "m3.onnx", repo_meta)

    (tmp_path / "m3.onnx").touch()
    assert config.m3_paths(tmp_path) == (tmp_path / "m3.onnx", repo_meta)

    folder = tmp_path / "m3_ket_hop"
    folder.mkdir()
    (folder / "m3.onnx").touch()
    (folder / "m3_meta.json").touch()
    assert config.m3_paths(tmp_path) == (folder / "m3.onnx", folder / "m3_meta.json")
