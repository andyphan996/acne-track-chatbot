"""Test backend (PH2, PH3, PH7). Chạy: pytest tests/backend"""
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config, quality

FACE = Path(__file__).resolve().parents[1] / "data" / "face.jpg"  # ảnh mẫu "astronaut" (miền công cộng)
MODELS = all((config.MODELS_DIR / f).exists() for f in ("m1_lesion_yolo11s.onnx", "face_landmarker.task"))
needs_face_model = pytest.mark.skipif(not (config.MODELS_DIR / "face_landmarker.task").exists(),
                                      reason="thiếu models/face_landmarker.task")


def face() -> np.ndarray:
    """Cắt sát khuôn mặt rồi phóng về 720x776 (ảnh chụp gần, đủ sáng)."""
    return cv2.resize(cv2.imread(str(FACE))[0:280, 95:355], (720, 776))


def jpg(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


def variants() -> dict[str, tuple[np.ndarray, str | None]]:
    f = face()
    far = np.full((1600, 1600, 3), 200, np.uint8)
    far[600:900, 600:880] = cv2.resize(f, (280, 300))
    noise = np.random.default_rng(0).integers(90, 210, (768, 768, 3), dtype=np.uint8)
    return {
        "tot": (f, None),
        "mo": (cv2.GaussianBlur(f, (0, 0), 6), "blurry"),
        "toi": ((f * 0.12).astype(np.uint8), "dark"),
        "chay_sang": (np.clip(f.astype(int) * 2 + 120, 0, 255).astype(np.uint8), "bright"),
        "khong_mat": (noise, "no_face"),
        "nho": (cv2.resize(f, (200, 215)), "too_small"),
        "hoi_nho": (cv2.resize(f, (400, 431)), "too_small"),
        "hoi_toi": ((f * 0.3).astype(np.uint8), "dark"),
        "da_can_canh": (f[430:, 150:560], "close_up"),
        "xa": (far, None),  # quá xa: báo "không thấy mặt" hoặc "đưa máy lại gần" đều được
    }


@needs_face_model
@pytest.mark.parametrize("name", list(variants()))
def test_quality_gate(name):
    img, want = variants()[name]
    r = quality.check(quality.decode(jpg(img)))
    codes = [i["code"] for i in r["issues"]]
    if name == "tot":
        assert r["ok"], r
    elif name == "xa":
        assert set(codes) & {"no_face", "too_far"}
    elif name in ("hoi_nho", "hoi_toi", "da_can_canh"):  # vẫn nhận, chỉ nhắc
        assert want in codes and r["ok"], r
    else:
        assert want in codes and not r["ok"], r
    assert all(i["message"] for i in r["issues"])


def test_unreadable_and_turned(monkeypatch):
    assert quality.check(quality.decode(b"khong phai anh"))["issues"][0]["code"] == "unreadable"
    # Mặt quay nghiêng: mũi lệch hẳn về một bên giữa hai má.
    pts = np.zeros((478, 2))
    pts[:, 0], pts[:, 1] = np.linspace(200, 500, 478), np.linspace(150, 600, 478)
    pts[234], pts[454], pts[1] = [200, 400], [500, 400], [460, 400]
    monkeypatch.setattr(quality, "detect_landmarks", lambda img: pts)
    codes = [i["code"] for i in quality.check(face())["issues"]]
    assert "turned" in codes


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MOCK", True)
    monkeypatch.setattr(config, "ENABLE_EVALUATION", True)
    from backend.app import app
    with TestClient(app) as c:
        c.post("/api/session")
        yield c


def upload(c, img, **form):
    return c.post("/api/scans", files={"image": ("a.jpg", jpg(img), "image/jpeg")}, data={"consent": "true", **form})


@needs_face_model
def test_scan_flow(client, tmp_path):
    c = client
    assert c.get("/api/health").json()["modules"]["m1_m2"] == "gia"
    bad = upload(c, variants()["toi"][0])
    assert bad.status_code == 422 and bad.json()["detail"]["issues"][0]["code"] == "dark"
    s1 = upload(c, face()).json()
    assert s1["vision"]["mock"] and "image" not in s1 and "user_id" not in s1
    for key in ("acne_type_probs", "acne_type_set", "lesions", "counts_by_type", "counts_by_region", "severity", "severity_set"):
        assert key in s1["vision"]  # hợp đồng mục 3.1
    img = c.get(f"/api/scans/{s1['id']}/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert b"Exif" not in img.content[:200]
    # Người khác không xem được.
    other = TestClient(c.app)
    assert other.get("/api/scans").status_code == 401
    other.post("/api/session")
    assert other.get(f"/api/scans/{s1['id']}").status_code == 404
    other.close()

    # Hội thoại với xác suất từ ảnh, rồi lưu kết quả.
    v = s1["vision"]
    r = c.post("/dialogue/step", json={"acne_type_probs": v["acne_type_probs"], "counts_by_type": v["counts_by_type"]}).json()
    assert r["question_id"] == "sang_loc"
    assert c.put(f"/api/scans/{s1['id']}/dialogue", json={"facts": {"ngua": "co"}, "result": r}).json()["ok"]
    assert "dialogue" not in c.get(f"/api/scans/{s1['id']}").json()

    # Lần chụp thứ hai -> theo dõi so với lần đầu.
    s2 = upload(c, cv2.flip(face(), 1), on_treatment="true").json()
    prog = c.get("/api/progress").json()
    assert prog["baseline"] == s1["id"] and len(prog["points"]) == 2
    comp = prog["points"][1]["comparison"]
    assert comp["status"] in {"cai_thien", "on_dinh", "khong_dap_ung", "xau_di"}
    assert c.get("/api/progress").json()["points"][1]["comparison"] == comp  # lấy từ lưu trữ, không tính lại
    rep = c.get("/api/report")
    assert rep.status_code == 200 and "tham khảo" in rep.text and rep.text.count("<tr>") == 3

    assert c.delete(f"/api/scans/{s2['id']}").json()["ok"]
    assert len(c.get("/api/scans").json()) == 1
    assert c.delete("/api/users/me").json()["ok"]
    assert not list((tmp_path / "images").iterdir())
    assert c.get("/api/scans").status_code == 401


def test_bad_inputs(client):
    c = client
    assert c.post("/api/scans", data={"consent": "true"}, files={"image": ("a.jpg", b"x", "image/jpeg")}).json()["detail"]["issues"][0]["code"] == "unreadable"
    assert c.post("/vision/predict", files={"image": ("a.jpg", b"x", "image/jpeg")}).status_code == 400
    assert c.get("/api/scans/khongco").status_code == 404
    assert c.put("/api/scans/khongco/dialogue", json={}).status_code == 404
    assert c.post("/dialogue/step", json={"acne_type_probs": {"la": 1}}).status_code == 422
    if (config.ROOT / "frontend/dist/index.html").is_file():
        assert c.get("/").status_code == 200 and c.get("/mark.svg").status_code == 200
    else:
        assert c.get("/").status_code == 503


@pytest.mark.skipif(not MODELS or not config.M3_ONNX.exists(), reason="thiếu trọng số thật trong models/")
def test_real_modules(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MOCK", False)
    monkeypatch.setattr(config, "ENABLE_EVALUATION", True)
    from backend.app import app
    with TestClient(app) as c:
        c.post("/api/session")
        assert c.get("/api/health").json()["modules"]["m1_m2"] == "that"
        r = c.post("/vision/predict", files={"image": ("a.jpg", jpg(face()), "image/jpeg")}).json()
        assert "mock" not in r and r["severity"] in {"nhe", "trung_binh", "nang", "rat_nang"}
        if sum(r["counts_by_type"].values()):
            assert abs(sum(r["acne_type_probs"].values()) - 1) < 1e-3


def test_face_landmarker_asset_and_wasm_csp(client, tmp_path, monkeypatch):
    # CSP hỗ trợ WASM an toàn mà không mở 'unsafe-eval'.
    health = client.get("/api/health")
    csp = health.headers["content-security-policy"]
    assert "script-src 'self' 'wasm-unsafe-eval'" in csp
    assert "worker-src 'self' blob:" in csp

    # Thiếu tệp điểm mốc -> 404.
    missing = tmp_path / "missing.task"
    monkeypatch.setenv("FACE_LANDMARKER_MODEL", str(missing))
    assert client.get("/api/assets/face_landmarker.task").status_code == 404

    # Có tệp điểm mốc -> 200 kèm Cache-Control 1 ngày.
    present = tmp_path / "face_landmarker.task"
    present.write_bytes(b"task-model-bytes")
    monkeypatch.setenv("FACE_LANDMARKER_MODEL", str(present))
    res = client.get("/api/assets/face_landmarker.task")
    assert res.status_code == 200
    assert res.content == b"task-model-bytes"
    assert res.headers["cache-control"] == "public, max-age=86400"


@needs_face_model
def test_doctor_ready_report_and_demo_3angle_consistency(client):
    c = client
    s1 = upload(c, face()).json()
    s2 = upload(c, cv2.flip(face(), 1), on_treatment="true", treatment_start_date=s1["created"][:10]).json()
    # Hoàn thành hội thoại để có nhận định gần nhất trong báo cáo.
    # Cờ đỏ chạy ngầm: lượt đầu có thể là câu hỏi một lựa chọn, không phải danh sách sàng lọc.
    out = s1["output"]
    first = [] if out["multi_select"] else [out["options"][0]["id"]]
    r1 = c.post(f"/api/scans/{s1['id']}/chat", json={"revision": 0, "choices": first}).json()
    assert r1["revision"] == 1
    rep = c.get("/api/report?demo=true")
    assert rep.status_code == 200
    html_text = rep.text
    assert '<link rel="icon" href="/mark.svg">' in html_text
    assert "Bản demo" in html_text
    assert 'class="demo-banner"' in html_text
    assert 'class="summary-grid"' in html_text
    assert "<svg " in html_text
    assert "Vết thâm" in html_text and "Vùng tập trung nhất" in html_text
    assert "tham khảo" in html_text
    assert html_text.count("<tr>") == 3  # 1 dòng tiêu đề + 2 lần chụp, không thêm table phụ

    # Khi demo=false không có banner Bản demo.
    real_rep = c.get("/api/report?demo=false")
    assert real_rep.status_code == 200
    assert "Bản demo" not in real_rep.text
    assert '<link rel="icon" href="/mark.svg">' in real_rep.text
    assert real_rep.text.count("<tr>") == 1

    # Kiểm tra tọa độ mock_vision khớp vùng trong tracking.regions.
    from backend.services import mock_vision
    from tracking.regions import region_without_landmarks

    mv = mock_vision(600, 700, seed=0)
    for lesion in mv["lesions"]:
        x0, y0, x1, y1 = lesion["box"]
        assert region_without_landmarks(((x0 + x1) / 2, (y0 + y1) / 2), (600, 700)) == lesion["region"]
    assert s2["quality"]["preprocessing"]["readiness_score"] > 0
