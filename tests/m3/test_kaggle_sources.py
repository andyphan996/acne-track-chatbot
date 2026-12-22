"""Test bộ đọc dữ liệu dùng trên Kaggle (không cần mạng)."""

import argparse
import csv

from PIL import Image


def _img(p, size=(120, 100)):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (180, 120, 110)).save(p)


def _fitz_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["md5hash", "fitzpatrick_scale", "fitzpatrick_centaur", "label", "nine_partition_label",
                    "three_partition_label", "qc", "url", "url_alphanum"])
        for md5, label, url in rows:
            w.writerow([md5, 3, 3, label, "", "", "", url, ""])


def test_fitzpatrick_local_md5_and_name_modes(tmp_path, monkeypatch):
    from vision.m3.data import sources as S

    monkeypatch.setattr(S, "RAW", tmp_path / "raw")
    monkeypatch.setattr(S, "MANIFESTS", tmp_path / "manifests")
    root = tmp_path / "input"
    _img(root / "aaa111.jpg")  # tên = md5, ảnh atlas -> phải cắt watermark vào bản sao
    _img(root / "bbb222.jpg")  # tên = md5, ảnh dermaamin
    _img(root / "rosacea" / "x_01.jpg")  # nhãn theo thư mục cha
    _img(root / "imgs" / "acne_vulgaris_12.jpg")  # nhãn theo tiền tố tên file
    _img(root / "imgs" / "melanoma_3.jpg")  # bệnh không dùng -> bỏ
    csvp = tmp_path / "f.csv"
    _fitz_csv(csvp, [("aaa111", "folliculitis", "http://atlasdermatologico.com.br/img?imageId=1"),
                     ("bbb222", "milia", "https://www.dermaamin.com/x.jpg")])

    S.fitzpatrick_local(argparse.Namespace(root=str(root), csv=str(csvp)))
    rows = list(csv.DictReader((tmp_path / "manifests" / "fitzpatrick17k.csv").open(encoding="utf-8")))
    labels = sorted(r["label"] for r in rows)
    assert labels == ["mun_ke", "mun_trung_ca", "rosacea", "viem_nang_long"]
    atlas = next(r for r in rows if r["label"] == "viem_nang_long")
    assert "raw" in atlas["path"]  # dùng bản sao đã cắt
    assert Image.open(atlas["path"]).size == (120, round(100 * (1 - S.SFS_CROP)))
    assert Image.open(root / "aaa111.jpg").size == (120, 100)  # ảnh input (chỉ đọc) không bị sửa


def test_pipeline_finds_kaggle_inputs(tmp_path, monkeypatch):
    from kagglerun import pipeline as P

    monkeypatch.setattr(P, "INPUT", tmp_path)
    _img(tmp_path / "datasets" / "dermnet" / "train" / "Acne and Rosacea Photos" / "rosacea-1.jpg")
    _img(tmp_path / "datasets" / "dermnet" / "test" / "Acne and Rosacea Photos" / "acne-2.jpg")
    found = P.find_dir(["Acne and Rosacea Photos"])
    assert found is not None and found.name in ("train", "test")
    for i in range(101):
        _img(tmp_path / "fitzpatrick17k" / f"{i}.jpg", (8, 8))
    assert P.find_image_root("fitzpatrick").name == "fitzpatrick17k"


def test_notebook_builds(tmp_path):
    import json

    from kagglerun.build_notebook import main

    assert main(["--out", str(tmp_path)]) == 0
    nb = json.loads((tmp_path / "notebook.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] and meta["enable_internet"] and "shubhamgoel27/dermnet" in meta["dataset_sources"]
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    assert any("kagglerun.pipeline finetune" in s for s in srcs)


def test_clip_output_compat():
    import torch

    from vision.m3.data.body_filter import _emb

    class Out:
        pooler_output = torch.ones(2, 4)

    assert _emb(torch.zeros(2, 4)).shape == (2, 4)
    assert torch.equal(_emb(Out()), torch.ones(2, 4))


def test_acne04v2_circle_annotations(tmp_path):
    import json

    from tracking.eval_simulated import load_coco

    f = tmp_path / "a.json"
    f.write_text(json.dumps({"images": [{"id": 0}], "annotations": [
        {"id": 0, "image_id": 0, "radius": 10, "coordinates": [100, 50], "class_name": "acne"}]}))
    (les,) = load_coco(f)
    assert les[0]["box"] == [90, 40, 110, 60] and les[0]["type"] == "papule"
