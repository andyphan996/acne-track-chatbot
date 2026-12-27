"""Tự kiểm thử KG1, KG2, KG4 trên dữ liệu tổng hợp (không cần tải dataset hay trọng số)."""

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vision.m3 import classes as C
from vision.m3.backbone import Preprocess, preprocess


# ---------- KG1: ánh xạ nhãn, loại trùng, chia split ----------

def test_label_mapping():
    assert C.map_dermnet("Acne and Rosacea Photos", "rosacea-papular-12.jpg") == "rosacea"
    assert C.map_dermnet("Acne and Rosacea Photos", "perioral-dermatitis-3.jpg") == "khac"
    assert C.map_dermnet("Acne and Rosacea Photos", "acne-cystic-7.jpg") == "mun_trung_ca"
    assert C.map_dermnet("Warts Molluscum and other Viral Infections", "warts-flat-2.jpg") == "mun_coc"
    assert C.map_dermnet("Warts Molluscum and other Viral Infections", "molluscum-1.jpg") == "khac"
    assert C.map_roboflow("Fungal Acne") == "mun_nam"
    assert C.map_roboflow("Folikulitis") == "viem_nang_long"
    assert C.map_roboflow("Dermatitis Perioral") == "khac"
    assert C.map_scin("Acne") == "mun_trung_ca" and C.map_scin("Eczema") == "khac"
    assert C.map_scin("Miliaria") == "khac" and C.map_scin("Milia") == "mun_ke"
    assert C.map_scin_weighted({"Acne": 0.5, "Folliculitis": 0.5}) is None
    assert C.map_scin_weighted({"Acne": 0.41, "Eczema": 0.41, "Urticaria": 0.18}) == "khac"  # 2 bệnh "khác" cộng lại
    assert C.map_scin_weighted({"Rosacea": 0.6, "Acne": 0.4}) == "rosacea"
    assert C.apply_merge("mun_corticoid") == "mun_trung_ca"
    assert "mun_corticoid" not in C.train_classes() and len(C.train_classes()) == 8


def _pattern_image(path, seed, size=96):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (size, size), tuple(int(v) for v in rng.integers(60, 200, 3)))
    d = ImageDraw.Draw(im)
    for _ in range(6):
        x, y = rng.integers(0, size, 2)
        r = int(rng.integers(5, 25))
        d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    im.save(path)


def test_build_dataset_dedup_and_no_leakage(tmp_path, monkeypatch):
    from vision.m3.data import build_dataset as B
    from vision.m3.data.check_dataset import check

    monkeypatch.setattr(B, "OUT", tmp_path)
    labels = ["mun_trung_ca", "rosacea", "khac"]
    rows = []
    for li, lab in enumerate(labels):
        for i in range(30):
            p = tmp_path / f"{lab}_{i}.png"
            _pattern_image(p, seed=li * 1000 + i)
            rows.append({"path": str(p), "source": "syn", "source_label": lab, "label": lab, "fitzpatrick": "", "group_id": f"g{li}_{i}"})
    # ảnh trùng cùng nhãn (phải bị gộp) và ảnh trùng khác nhãn (phải bị loại cả hai)
    dup_same = tmp_path / "dup_same.png"
    Image.open(tmp_path / "rosacea_0.png").save(dup_same)
    rows.append({**rows[30], "path": str(dup_same), "group_id": "x1"})
    dup_conflict = tmp_path / "dup_conflict.png"
    Image.open(tmp_path / "khac_5.png").save(dup_conflict)
    rows.append({**rows[0], "path": str(dup_conflict), "group_id": "x2"})

    man = tmp_path / "m.csv"
    with man.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    out = B.build([man], face_filter=False, review=None, threshold=4, seed=0)
    paths = {r["path"] for r in out}
    assert str(dup_conflict) not in paths and str(tmp_path / "khac_5.png") not in paths
    assert not ({str(dup_same), str(tmp_path / "rosacea_0.png")} <= paths)
    assert len(out) == 90 - 1  # 90 ảnh gốc, trừ khac_5 bị loại vì xung đột nhãn
    assert check(out, threshold=4) == []
    for lab in labels:
        assert {r["split"] for r in out if r["label"] == lab} == {"train", "val", "test"}
    text = B.write_stats(out, labels, tmp_path / "stats.md")
    assert "< 50 ảnh" in text  # 30 ảnh/lớp -> phải cảnh báo


def test_build_dataset_near_duplicates_same_split_and_body_words(tmp_path, monkeypatch):
    """Rà lại KG1: ảnh gần trùng (đổi sáng nhẹ, hash > 6) phải cùng split; tên file vùng cơ thể bị loại;
    quyết định tay trong review.csv được ưu tiên."""
    from PIL import ImageEnhance

    from vision.m3.data import build_dataset as B
    from vision.m3.data.check_dataset import check

    monkeypatch.setattr(B, "OUT", tmp_path)
    rows = []
    for i in range(40):
        p = tmp_path / f"a_{i}.png"
        _pattern_image(p, seed=7000 + i)
        rows.append({"path": str(p), "source": "syn", "source_label": f"Acne/acne-{i}", "label": "mun_trung_ca",
                     "fitzpatrick": "", "group_id": ""})
    near = []
    for i in range(10):
        q = tmp_path / f"near_{i}.png"
        ImageEnhance.Brightness(Image.open(tmp_path / f"a_{i}.png")).enhance(1.25).save(q)
        near.append(str(q))
        rows.append({**rows[i], "path": str(q), "source_label": f"Acne/acne-near-{i}"})
    foot = tmp_path / "foot.png"
    _pattern_image(foot, seed=99)
    rows.append({**rows[0], "path": str(foot), "source_label": "Warts/plantar-warts-3"})
    man = tmp_path / "m.csv"
    with man.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    review = tmp_path / "review.csv"
    review.write_text(f"path,keep,reason\n{tmp_path / 'a_39.png'},0,không phải mặt\n", encoding="utf-8")

    out = B.build([man], face_filter=False, review=review, threshold=2, seed=0, group_threshold=12)
    by_path = {r["path"]: r for r in out}
    assert str(foot) not in by_path and str(tmp_path / "a_39.png") not in by_path
    pairs = [(str(tmp_path / f"a_{i}.png"), near[i]) for i in range(10)]
    kept_pairs = [(a, b) for a, b in pairs if a in by_path and b in by_path]
    assert kept_pairs, "đổi sáng nhẹ phải còn trên ngưỡng trùng 2 để kiểm tra được việc gom nhóm"
    for a, b in kept_pairs:
        assert by_path[a]["split"] == by_path[b]["split"]
    assert check(out, threshold=2, leak_threshold=12) == []


def test_body_word_and_similar_pairs():
    from vision.m3.data.build_dataset import body_word, similar_pairs

    assert body_word("Warts/plantar-warts-12") == "plantar"
    assert body_word("Warts/wartfinger") == "finger"
    assert body_word("Acne/acne-cystic-3") is None and body_word("Acne/backne") is None
    e = np.eye(4, dtype=np.float32)
    e[1] = [0.99, 0.141, 0, 0]
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    assert similar_pairs(e, 0.95) == [(0, 1)]


def test_strip_sfs_crops_bottom_once(tmp_path):
    from vision.m3.data.sources import SFS_CROP, strip_sfs

    p = tmp_path / "a.jpg"
    Image.new("RGB", (400, 300), "white").save(p)
    done: set[str] = set()
    assert strip_sfs(p, done) is True
    assert Image.open(p).size == (400, round(300 * (1 - SFS_CROP)))
    assert strip_sfs(p, done) is False  # chạy lại không cắt thêm
    assert Image.open(p).size == (400, round(300 * (1 - SFS_CROP)))


def test_check_detects_leakage():
    from vision.m3.data.check_dataset import check

    rows = [
        {"path": "a", "label": "x", "split": "train", "phash": "ffff0000ffff0000"},
        {"path": "b", "label": "x", "split": "test", "phash": "ffff0000ffff0001"},
    ]
    errs = check(rows)
    assert any("rò rỉ" in e for e in errs)


# ---------- KG2: tiền xử lý, gộp scaler vào head, học thuộc ----------

def test_preprocess_shape_and_exif_free(tmp_path):
    p = tmp_path / "a.jpg"
    Image.new("RGB", (320, 200), (200, 100, 50)).save(p)
    x = preprocess(p, Preprocess())
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    bgr = np.zeros((50, 80, 3), np.uint8)
    assert preprocess(bgr, Preprocess(size=32, resize=36)).shape == (3, 32, 32)


def _blobs(n_per=40, k=4, d=32, seed=0, sep=4.0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, sep, (k, d))
    x = np.concatenate([centers[i] + rng.normal(0, 1, (n_per, d)) for i in range(k)])
    y = np.repeat(np.arange(k), n_per)
    return x, y


def test_folded_heads_match_sklearn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    from vision.m3.train_head import fold_logreg, fold_mlp

    x, y = _blobs()
    x = x * 7 + 3  # đặc trưng lệch thang đo, để scaler có tác dụng
    sc = StandardScaler().fit(x)
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(x), y)
    np.testing.assert_allclose(fold_logreg(sc, lr, list("abcd")).predict_proba(x), lr.predict_proba(sc.transform(x)), atol=1e-6)
    mlp = MLPClassifier((16,), max_iter=500, random_state=0).fit(sc.transform(x), y)
    np.testing.assert_allclose(fold_mlp(sc, mlp, list("abcd")).predict_proba(x), mlp.predict_proba(sc.transform(x)), atol=1e-6)


def _save_features(path, x, y, classes, splits):
    np.savez(path, feats=x.astype(np.float32), labels=np.array([classes[i] for i in y]), splits=np.array(splits),
             paths=np.array([f"p{i}" for i in range(len(y))]), fitz=np.array(["1", "5"] * (len(y) // 2)), backbone=np.array("syn"))


def test_train_head_end_to_end(tmp_path):
    from vision.m3.train_head import Head, overfit_check, run

    x, y = _blobs(n_per=60, k=4, sep=1.2, seed=1)
    rng = np.random.default_rng(0)
    splits = rng.choice(["train", "val", "test"], size=len(y), p=[0.6, 0.2, 0.2])
    classes = ["khac", "mun_trung_ca", "rosacea", "mun_ke"]
    f = tmp_path / "f.npz"
    _save_features(f, x, y, classes, splits)

    assert overfit_check(f, per_class=10) == 1.0
    m = run(f, tmp_path / "out", "aps", 0.1)
    assert m["macro_f1"] > m["baseline_majority"]["macro_f1"] + 0.2
    assert 0.75 <= m["conformal"]["coverage"] <= 1.0
    assert (tmp_path / "out" / "report.md").exists()
    h = Head.load(tmp_path / "out" / "head.npz")
    assert h.classes == sorted(classes)


# ---------- KG4: ONNX khớp PyTorch, JSON đúng hợp đồng ----------

def test_onnx_export_and_service(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from vision.m3.backbone import build_feature_net
    from vision.m3.conformal import Conformal
    from vision.m3.export_onnx import export, full_model, head_module
    from vision.m3.service import M3Service
    from vision.m3.train_head import Head

    net, cfg = build_feature_net("tiny-random")
    k = len(C.train_classes())
    rng = np.random.default_rng(0)
    head = Head([rng.normal(0, 1, (k, 32))], [rng.normal(0, 0.1, k)], C.train_classes())
    model = full_model(net, head_module(head))

    p_cal = rng.dirichlet(np.ones(k), 200)
    cp = Conformal("aps", 0.1).fit(p_cal, np.array([rng.choice(k, p=p) for p in p_cal]))
    meta = export(model, cfg, head.classes, cp, tmp_path, "tiny-random")
    assert meta["onnx_max_abs_diff"] < 1e-4

    img = tmp_path / "face.png"
    _pattern_image(img, 3, size=120)
    svc = M3Service(tmp_path / "m3.onnx")
    out = svc.predict(img)
    assert set(out) == {"acne_type_probs", "acne_type_set"}
    assert set(out["acne_type_probs"]) == set(C.train_classes())
    assert abs(sum(out["acne_type_probs"].values()) - 1) < 1e-5
    assert set(out["acne_type_set"]) <= set(out["acne_type_probs"])
    top = max(out["acne_type_probs"], key=out["acne_type_probs"].get)
    assert top in out["acne_type_set"]

    with torch.inference_mode():
        ref = model(torch.from_numpy(preprocess(img, cfg)[None])).numpy()[0]
    got = np.array([out["acne_type_probs"][c] for c in head.classes])
    assert np.abs(ref - got).max() < 1e-2


def test_finetune_smoke(tmp_path, monkeypatch):
    """Chạy 2 bước fine-tune với mạng nhỏ không pretrained để chắc vòng train không lỗi."""
    pytest.importorskip("torchvision")
    from vision.m3 import train_finetune as T

    monkeypatch.setitem(T.ARCHS, "mobilenet_v3_small", ("mobilenet_v3_small", None, 64))
    rows = []
    for li, lab in enumerate(["khac", "mun_trung_ca"]):
        for i in range(6):
            p = tmp_path / f"{lab}{i}.png"
            _pattern_image(p, li * 50 + i)
            rows.append({"path": str(p), "label": lab, "split": ["train", "train", "train", "train", "val", "test"][i]})
    ds = tmp_path / "d.csv"
    with ds.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["path", "label", "split"])
        w.writeheader()
        w.writerows(rows)
    m = T.train(ds, tmp_path / "ft", "mobilenet_v3_small", epochs=1, batch=4, lr=1e-3, pretrained=False, max_steps=2)
    assert (tmp_path / "ft" / "best.pt").exists() and "macro_f1" in m


def test_committed_weights_consistent():
    """Trọng số train trên Kaggle (vision/m3/weights): khớp metadata, predict() trả đúng JSON đã chốt."""
    import json

    import numpy as np
    import pytest

    from vision.m3.conformal import Conformal
    from vision.m3.service import ART as WEIGHTS

    meta = json.loads((WEIGHTS / "m3_meta.json").read_text(encoding="utf-8"))
    cp = Conformal.load(WEIGHTS / "conformal.json")
    assert abs(cp.qhat - meta["conformal"]["qhat"]) < 1e-9
    head = WEIGHTS / "dinov2-base" / "head.npz"
    if head.exists():
        with np.load(head, allow_pickle=False) as weights:
            assert list(weights["classes"]) == meta["classes"]
    if not (WEIGHTS / "m3.onnx").exists():
        pytest.skip("chưa có m3.onnx (tạo bằng python -m vision.m3.export_onnx)")
    pytest.importorskip("onnxruntime")
    from vision.m3.service import M3Service

    out = M3Service().predict(Path(__file__).resolve().parents[1] / "data" / "face.jpg")
    assert set(out) == {"acne_type_probs", "acne_type_set"}
    assert set(out["acne_type_probs"]) == set(meta["classes"])
    assert abs(sum(out["acne_type_probs"].values()) - 1) < 1e-5
    top = max(out["acne_type_probs"], key=out["acne_type_probs"].get)
    assert top in out["acne_type_set"] and np.all([c in meta["classes"] for c in out["acne_type_set"]])


def test_service_rejects_onnx_meta_mismatch(tmp_path):
    """m3.onnx cũ (ảnh 224) đi với m3_meta.json mới (ảnh 300) phải báo lỗi, không âm thầm tiền xử lý sai."""
    import json

    import pytest

    from vision.m3.service import ART as WEIGHTS

    if not (WEIGHTS / "m3.onnx").exists():
        pytest.skip("chưa có m3.onnx")
    pytest.importorskip("onnxruntime")
    from vision.m3.service import M3Service

    meta = json.loads((WEIGHTS / "m3_meta.json").read_text(encoding="utf-8"))
    meta["preprocess"]["size"] = 224
    bad = tmp_path / "m3_meta.json"
    bad.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="không cùng một mô hình"):
        M3Service(WEIGHTS / "m3.onnx", bad)


def test_ensemble_export_averages_members(tmp_path):
    """File ONNX kết hợp = trung bình từng mô hình, mỗi mô hình nhận đúng chuẩn hoá ảnh của nó."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from vision.m3.backbone import CLIP, Preprocess, build_feature_net
    from vision.m3.export_ensemble import ensemble_model
    from vision.m3.export_onnx import export, full_model, head_module
    from vision.m3.service import M3Service
    from vision.m3.train_head import Head

    net, cfg = build_feature_net("tiny-random")
    cfg2 = Preprocess(cfg.size, cfg.resize, *CLIP)
    k, rng = len(C.train_classes()), np.random.default_rng(0)
    heads = [Head([rng.normal(0, 3, (k, 32))], [rng.normal(0, 0.1, k)], C.train_classes()) for _ in range(2)]
    model, base, classes = ensemble_model([(net, cfg, heads[0]), (net, cfg2, heads[1])])
    export(model, base, classes, None, tmp_path, "tiny")

    img = tmp_path / "face.png"
    _pattern_image(img, 3, size=120)
    with torch.inference_mode():
        want = np.mean([full_model(net, head_module(h))(torch.from_numpy(preprocess(img, c)[None])).numpy()[0]
                        for h, c in zip(heads, (cfg, cfg2))], axis=0)
    got = M3Service(tmp_path / "m3.onnx").probs([img])[0]
    assert np.abs(want - got).max() < 1e-4

    assert M3Service(tmp_path / "m3.onnx").skin_score(img) is None
    text = np.random.default_rng(1).normal(0, 0.01, (18, 32))
    export(*ensemble_model([(net, cfg, heads[0]), (net, cfg2, heads[1])], text), None, tmp_path, "tiny", outputs=("probs", "skin"))
    svc = M3Service(tmp_path / "m3.onnx")
    assert 0 < svc.skin_score(img) < 1 and np.abs(want - svc.probs([img])[0]).max() < 1e-4

    # Head None: thành viên cuối chỉ tính `skin`, xác suất loại mụn là của riêng mô hình đầu.
    export(*ensemble_model([(net, cfg, heads[0]), (net, cfg2, None)], text), None, tmp_path, "tiny", outputs=("probs", "skin"))
    alone = M3Service(tmp_path / "m3.onnx")
    with torch.inference_mode():
        first = full_model(net, head_module(heads[0]))(torch.from_numpy(preprocess(img, cfg)[None])).numpy()[0]
    assert np.abs(first - alone.probs([img])[0]).max() < 1e-4 and abs(alone.skin_score(img) - svc.skin_score(img)) < 1e-4

    heads[1].classes = heads[1].classes[::-1]
    with pytest.raises(ValueError, match="cùng danh sách lớp"):
        ensemble_model([(net, cfg, heads[0]), (net, cfg2, heads[1])])


def test_vit_layer_learning_rates():
    """Khi tinh chỉnh ViT, lớp gần đầu vào phải học chậm hơn lớp gần đầu ra."""
    from vision.m3.train_vit import MODELS, layer_of

    names = ["embeddings.cls_token", "encoder.layer.0.attention.query.weight", "encoder.layer.11.mlp.fc1.weight", "layernorm.weight"]
    assert [layer_of(n, 12) for n in names] == [-1, 0, 11, 12]
    assert all(cfg.size % 14 == 0 or cfg.size % 16 == 0 for _, _, cfg in MODELS.values())


def test_average_states():
    """Trung bình trọng số: số thực lấy trung bình, số nguyên (bộ đếm) giữ nguyên."""
    torch = pytest.importorskip("torch")
    from vision.m3.train_vit import average_states

    got = average_states([{"w": torch.tensor([1.0, 3.0]), "n": torch.tensor(2)}, {"w": torch.tensor([3.0, 5.0]), "n": torch.tensor(2)}])
    assert got["w"].tolist() == [2.0, 4.0] and got["n"].item() == 2


def test_mix_onnx_averages_two_models(tmp_path):
    """Trộn hai file ONNX: xác suất là trung bình có trọng số, `skin` giữ nguyên của bản gốc."""
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from vision.m3.backbone import build_feature_net
    from vision.m3.conformal import Conformal
    from vision.m3.export_ensemble import ensemble_model
    from vision.m3.export_onnx import export
    from vision.m3.mix_onnx import mix
    from vision.m3.service import M3Service
    from vision.m3.train_head import Head

    net, cfg = build_feature_net("tiny-random")
    k, rng = len(C.train_classes()), np.random.default_rng(0)
    for name in ("a", "b"):
        head = Head([rng.normal(0, 3, (k, 32))], [rng.normal(0, 0.1, k)], C.train_classes())
        model = ensemble_model([(net, cfg, head)], rng.normal(0, 0.01, (18, 32)))
        export(*model, None, tmp_path / name, name, outputs=("probs", "skin"))
    mix(tmp_path / "a", tmp_path / "b", tmp_path / "c", Conformal("aps", 0.1, 0.6), weight=0.25)
    a, b, c = (M3Service(tmp_path / n / "m3.onnx") for n in "abc")
    img = tmp_path / "face.png"
    _pattern_image(img, 3, size=120)
    assert np.abs(c.probs([img]) - (0.75 * a.probs([img]) + 0.25 * b.probs([img]))).max() < 1e-5
    assert c.skin_score(img) == pytest.approx(a.skin_score(img)) and c.conformal.qhat == 0.6
    with pytest.raises(ValueError, match="phải khác"):
        mix(tmp_path / "a", tmp_path / "b", tmp_path / "a", Conformal("aps", 0.1, 0.6))


def test_compress_keeps_predictions(tmp_path):
    """Nén trọng số INT8 không được làm đổi dự đoán, kể cả khi các cột trọng số lệch cỡ nhau nhiều."""
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    from torch import nn

    from vision.m3.export_ensemble import compress

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            rng = np.random.default_rng(0)
            self.a = nn.Parameter(torch.tensor(rng.normal(0, 1, (32, 64)) * np.geomspace(0.01, 10, 64), dtype=torch.float32))
            self.b = nn.Parameter(torch.tensor(rng.normal(0, 0.1, (64, 7)), dtype=torch.float32))

        def forward(self, x):
            return torch.softmax(torch.tanh(x @ self.a) @ self.b, -1)

    f, x = tmp_path / "m.onnx", torch.randn(5, 9, 32)
    torch.onnx.export(Net().eval(), (x,), str(f), input_names=["x"], dynamo=False, opset_version=17)
    run = lambda: ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})[0]  # noqa: E731
    before = run()
    assert compress(f, min_size=0) == 2
    after = run()
    assert 0 < np.abs(before - after).max() < 0.02
