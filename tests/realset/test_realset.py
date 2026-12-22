"""Tự kiểm thử KG5, KG8 trên dữ liệu giả."""

import csv

import numpy as np
import pytest
from PIL import Image

from realset.agreement import agreement
from realset.anonymize import has_metadata, run
from realset.check import check
from realset.evaluate import drop_table, score
from realset.labels import COLUMNS, read_labels


def _photo_with_exif(path):
    im = Image.new("RGB", (400, 300), (180, 140, 120))
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"  # Make
    exif[0x0110] = "PhoneModel"  # Model
    exif[0x0132] = "2026:12:21 10:00:00"  # DateTime
    im.save(path, exif=exif.tobytes())


def test_anonymize_strips_exif_and_skips_unconsented(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in ("IMG_100_a.jpg", "IMG_100_b.jpg", "IMG_200_a.jpg", "IMG_999.jpg"):
        _photo_with_exif(raw / name)
    assert has_metadata(raw / "IMG_100_a.jpg")

    consent = tmp_path / "consent.csv"
    consent.write_text(
        "participant_id,full_name,signed_date,raw_prefix\n1,A,2026-12-21,IMG_100\n2,B,2026-12-21,IMG_200\n3,C,,IMG_999\n",
        encoding="utf-8",
    )
    out, mapping = tmp_path / "images", tmp_path / "private" / "mapping.csv"
    m, orphans = run(raw, consent, out, mapping)
    assert sorted(x["image_id"] for x in m) == ["RS001_1", "RS001_2", "RS002_1"]
    assert orphans == ["IMG_999.jpg"]  # người số 3 chưa ký -> bỏ qua
    for p in out.glob("*.jpg"):
        assert not has_metadata(p)
    assert check(out, consent, mapping, None) == []

    (out / "Nguyen_Van_A.jpg").write_bytes((out / "RS001_1.jpg").read_bytes())
    assert any("tên file" in e for e in check(out, consent, mapping, None))


def _labels(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def test_label_validation(tmp_path):
    p = tmp_path / "l.csv"
    _labels(p, [{"image_id": "RS001_1", "acne_type": "mun_trung_ca", "severity": "nang", "papule": "3"},
                {"image_id": "RS001_2", "acne_type": "pimple", "severity": "very bad", "papule": "-1"}])
    rows, errs = read_labels(p)
    assert len(rows) == 2 and len(errs) == 3


def test_agreement():
    types = ["mun_trung_ca"] * 6 + ["rosacea"] * 4
    a = [{"image_id": f"RS{i}", "acne_type": t, "severity": "nhe", "papule": str(i)} for i, t in enumerate(types)]
    b = [{**r} for r in a]
    res = agreement(a, b)
    assert res["acne_type_kappa"] == 1.0 and res["count_mae"] == 0
    b[0]["acne_type"] = "rosacea"
    b[1]["papule"] = "5"
    res = agreement(a, b)
    assert 0 < res["acne_type_kappa"] < 1 and res["count_mae"] > 0


def test_score_and_drop_table():
    labels = [
        {"image_id": "RS001_1", "acne_type": "mun_trung_ca", "severity": "trung_binh", "comedone": "5", "papule": "4", "pustule": "1", "nodule": "0"},
        {"image_id": "RS001_2", "acne_type": "mun_corticoid", "severity": "nhe", "comedone": "2", "papule": "1", "pustule": "0", "nodule": "0"},
        {"image_id": "RS002_1", "acne_type": "rosacea", "severity": "", "comedone": "", "papule": "", "pustule": "", "nodule": ""},
    ]
    preds = [
        {"image_id": "RS001_1", "acne_type_probs": {"mun_trung_ca": 0.7, "rosacea": 0.3}, "acne_type_set": ["mun_trung_ca"],
         "counts_by_type": {"comedone": 4, "papule": 4, "pustule": 1, "nodule": 0}, "severity": "trung_binh", "severity_set": ["trung_binh"]},
        {"image_id": "RS001_2", "acne_type_probs": {"mun_trung_ca": 0.6, "rosacea": 0.4}, "acne_type_set": ["mun_trung_ca", "rosacea"],
         "counts_by_type": {"comedone": 3, "papule": 1, "pustule": 0, "nodule": 0}, "severity": "trung_binh", "severity_set": ["nhe", "trung_binh"]},
        {"image_id": "RS002_1", "acne_type_probs": {"mun_trung_ca": 0.55, "rosacea": 0.45}, "acne_type_set": ["mun_trung_ca", "rosacea"]},
    ]
    res = score(labels, preds)
    # mun_corticoid được gộp vào mun_trung_ca như ở tầng ảnh -> dự đoán đúng
    assert res["m3"]["accuracy"] == np.float64(2 / 3)
    assert res["m3"]["conformal_coverage"] == 1.0
    # RS001_1: thật 10, đoán 9; RS001_2: thật 3, đoán 4; RS002_1 không có số đếm -> bỏ
    assert res["m1"]["count_mae"] == 1.0 and res["m1"]["n"] == 2
    assert res["m2"]["set_coverage"] == 1.0
    table = drop_table(res, {"macro_f1": 0.8, "accuracy": 0.85, "conformal": {"coverage": 0.9}}, {"count_mae": 2.0, "qwk": 0.8})
    assert "M3 macro-F1" in table and "M1 MAE" in table


def _consent(path, rows, head="participant_id,full_name,signed_date,raw_prefix\n"):
    path.write_text(head + rows, encoding="utf-8")
    return path


def test_rerun_keeps_old_ids_when_new_photos_sort_first(tmp_path):
    raw, out, mapping = tmp_path / "raw", tmp_path / "images", tmp_path / "private" / "mapping.csv"
    raw.mkdir()
    consent = _consent(tmp_path / "consent.csv", "12,A,2026-12-28,P012\n")
    for name in ("P012_2.jpg", "P012_3.jpg"):
        _photo_with_exif(raw / name)
    first = {x["raw_name"]: x["image_id"] for x in run(raw, consent, out, mapping)[0]}
    # buổi sau: P012_10 xếp trước P012_2; thư mục theo ngày có file trùng tên
    (raw / "04-01").mkdir()
    for p in (raw / "P012_10.jpg", raw / "04-01" / "P012_2.jpg"):
        _photo_with_exif(p)
    second = {x["raw_name"]: x["image_id"] for x in run(raw, consent, out, mapping)[0]}
    assert first == {"P012_2.jpg": "RS012_1", "P012_3.jpg": "RS012_2"}
    assert first.items() <= second.items()
    assert sorted(second.values()) == ["RS012_1", "RS012_2", "RS012_3", "RS012_4"]
    assert check(out, consent, mapping, None) == []


def test_unsigned_photos_never_attach_to_someone_else(tmp_path):
    raw, out, mapping = tmp_path / "raw", tmp_path / "images", tmp_path / "mapping.csv"
    raw.mkdir()
    for name in ("IMG_203.jpg", "IMG_2031.jpg"):
        _photo_with_exif(raw / name)
    # đã ký nhưng quên ghi raw_prefix: phải dừng, không được nhận mọi ảnh
    with pytest.raises(ValueError, match="dòng 2"):
        run(raw, _consent(tmp_path / "a.csv", "1,A,2026-12-28,\n2,B,2026-12-28,IMG_2031\n"), out, mapping)
    assert not out.exists()
    # tiền tố lồng nhau: lấy tiền tố dài nhất, không phụ thuộc thứ tự dòng (file Excel: BOM và ';')
    consent = _consent(tmp_path / "b.csv", "1;A;2026-12-28;IMG_203\n2;B;2026-12-28;IMG_2031\n",
                       "\ufeffparticipant_id;full_name;signed_date;raw_prefix\n")
    m, orphans = run(raw, consent, out, mapping)
    assert {x["raw_name"]: x["participant_id"] for x in m} == {"IMG_203.jpg": 1, "IMG_2031.jpg": 2} and not orphans
