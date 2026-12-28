"""Hồi quy API web với ảnh tổng hợp, SQLite tạm và mô hình giả lập."""

import hashlib
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as web
from backend import config, identity, quality
from backend.services import MOCK_M3, mock_vision
from tests.tracking.test_pose import turned
from tracking.sim import template_landmarks

SCANS = "/api/scans"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    # Mỗi kịch bản có quota IP riêng, kể cả khi chạy chung cả bộ kiểm thử.
    monkeypatch.setattr(web.app, "middleware_stack", None)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MOCK", True)
    monkeypatch.setattr(config, "ENABLE_EVALUATION", True)
    monkeypatch.setattr(config, "ALLOW_LEGACY", True)
    monkeypatch.setattr(web.access.llm, "healthy", lambda: False)
    monkeypatch.setattr(quality, "detect_landmarks", lambda _: template_landmarks())


@pytest.fixture
def client():
    with TestClient(web.app, base_url="https://testserver") as c:
        yield c


@pytest.fixture(scope="module")
def photo():
    tile = np.random.default_rng(1).integers(70, 210, (20, 20, 3), dtype=np.uint8)
    data = cv2.imencode(".png", np.tile(tile, (35, 30, 1)))[1].tobytes()
    return {"image": ("test.png", data, "image/png")}


def nodule_hint(monkeypatch):
    """Ảnh thấy nốt/nang: ở chế độ cờ đỏ ngầm, lượt đầu là câu xác nhận đúng dấu hiệu đó."""
    original = web.predict

    def predict(bgr, need_m3=True):
        out = original(bgr, need_m3)
        return out | {"counts_by_type": {**out["counts_by_type"], "nodule": 1}}

    monkeypatch.setattr(web, "predict", predict)


def create(client, photo, **options):
    r = client.post(SCANS, files=photo, data={"consent": "true"}, **options)
    assert r.status_code == 201, r.text
    return r.json()["id"]


@pytest.fixture
def services(monkeypatch):
    """Giữ nguyên đường nạp mô hình của Vision, thay hai thư viện suy luận."""
    monkeypatch.setattr(config, "MOCK", False)
    monkeypatch.setattr(config, "MODE", "auto")
    m12, m3 = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "vision.service", SimpleNamespace(VisionService=m12))
    monkeypatch.setitem(sys.modules, "vision.m3.service", SimpleNamespace(M3Service=m3))
    prediction = mock_vision(600, 700)
    del prediction["mock"]
    m12.return_value.predict.return_value = prediction
    m3.return_value.predict.return_value = {k: v for k, v in MOCK_M3.items() if k != "mock"}
    return m12, m3


def test_real_requires_all_weights(services, monkeypatch, photo, tmp_path):
    monkeypatch.setattr(config, "MODE", "real")
    m12, m3 = services
    m3.side_effect = FileNotFoundError("m3.onnx")
    with TestClient(web.app) as c:
        c.post("/api/session")
        health = c.get("/api/health").json()
        assert not health["ok"] and not health["demo"]
        assert health["modules"]["m3"] == "loi"
        assert c.post("/vision/predict", files=photo).status_code == 503
        assert c.post(SCANS, files=photo, data={"consent": "true"}).status_code == 503
        m12.return_value.predict.assert_not_called()
        assert c.get(SCANS).json() == []
        assert not list((tmp_path / "images").iterdir())


def test_auto_labels_partial_demo(services, photo):
    m12, m3 = services
    m3.side_effect = FileNotFoundError("m3.onnx")
    with TestClient(web.app) as c:
        c.post("/api/session")
        health = c.get("/api/health").json()
        assert health["ok"] and health["demo"]
        assert health["modules"]["m1_m2"] == "that" and health["modules"]["m3"] == "gia"
        sid = create(c, photo)
        m12.return_value.predict.assert_called_once()
        scan = c.get(f"{SCANS}/{sid}").json()
        assert scan["demo"] and scan["vision"]["mock"]
        assert c.get("/api/progress?demo=false").json()["points"] == []


def test_models_are_warmed_up_only_when_all_are_loaded(services):
    m12, m3 = services
    vision = web.Vision()
    vision.warm_up()
    m12.return_value.predict.assert_called_once()
    m3.return_value.predict.assert_called_once()
    vision.m3 = None
    vision.warm_up()
    m12.return_value.predict.assert_called_once()


@pytest.mark.parametrize("failed_component", [0, 1], ids=["m1_m2", "m3"])
def test_auto_does_not_substitute_demo_for_inference_error(
    services, failed_component, photo, tmp_path
):
    services[failed_component].return_value.predict.side_effect = RuntimeError("model error")
    with TestClient(web.app) as c:
        c.post("/api/session")
        health = c.get("/api/health").json()
        assert health["ok"] and not health["demo"]
        assert c.post(SCANS, files=photo, data={"consent": "true"}).status_code == 503
        assert c.get(SCANS).json() == []
        assert not list((tmp_path / "images").iterdir())


def test_consent_and_cookie_storage(client, photo, tmp_path):
    health = client.get("/api/health")
    assert health.json()["demo"]
    assert "set-cookie" not in health.headers
    assert web.db().conn.execute("SELECT count(*) FROM users").fetchone()[0] == 0
    cookie = client.post("/api/session").headers["set-cookie"].lower()
    assert all(flag in cookie for flag in ("httponly", "samesite=strict", "secure"))
    token = client.cookies["acne_session"]
    assert "set-cookie" not in client.get("/api/health").headers
    with closing(sqlite3.connect(tmp_path / "app.sqlite3")) as conn:
        stored = conn.execute("SELECT token_hash FROM sessions").fetchone()[0]
        assert stored == hashlib.sha256(token.encode()).hexdigest()
    assert client.post("/api/quality", files=photo).json()["ok"]
    for form in ({}, {"consent": "false"}):
        assert client.post(SCANS, files=photo, data=form).status_code == 422
    assert client.get(SCANS).json() == []
    assert not list((tmp_path / "images").iterdir())


def test_upgrade_then_delete_and_reopen(client, photo, tmp_path):
    legacy = {"X-User": "old-user"}
    with web.db().lock, web.db().conn as conn:
        conn.execute("INSERT INTO users VALUES (?,?)", ("old-user", "2026-01-01"))
    assert client.get(SCANS, headers=legacy).status_code == 401
    assert client.post("/api/session", headers=legacy).status_code == 200
    sid = create(client, photo)
    url = f"{SCANS}/{sid}"
    image = client.get(url + "/image")
    assert image.status_code == 200 and image.headers["cache-control"] == "no-store"
    assert client.get(url).json()["id"] == sid
    assert (
        client.delete("/api/users/me", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    )
    assert client.delete("/api/users/me").status_code == 200
    assert "acne_session" not in client.cookies
    assert client.get(SCANS).status_code == 401
    assert client.post("/api/session", headers=legacy).status_code == 401
    assert not list((tmp_path / "images").iterdir())
    assert client.post("/api/session").status_code == 200
    assert client.get(SCANS).json() == []


def test_two_browsers_have_independent_histories(client, photo):
    client.post("/api/session")
    first = create(client, photo)
    url = f"{SCANS}/{first}"
    client.cookies.clear()
    client.post("/api/session")
    assert client.get(SCANS).json() == []
    second = create(client, photo)
    assert client.get(url).status_code == 404
    assert client.get(url + "/image").status_code == 404
    assert client.post(url + "/chat", json={"revision": 0, "choices": []}).status_code == 404
    pair = {"base_id": first, "new_id": second}
    assert client.post("/api/compare", json=pair).status_code == 404
    assert client.delete(url).status_code == 404
    assert [v["id"] for v in client.get(SCANS).json()] == [second]


def test_two_tabs_cannot_overwrite_one_turn(client, photo, monkeypatch):
    client.post("/api/session")
    nodule_hint(monkeypatch)
    url = f"{SCANS}/{create(client, photo)}"
    # Hai yêu cầu cùng đọc phiên bản 0 trước khi bất kỳ lượt nào được lưu.
    both_read = Barrier(2, timeout=10)
    advance = web.chat.advance

    def advance_together(state, body, *rest):
        both_read.wait()
        advance(state, body, *rest)

    monkeypatch.setattr(web.chat, "advance", advance_together)

    def submit(choices):
        return client.post(url + "/chat", json={"revision": 0, "choices": choices})

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, ([], ["not_sung_dau"])))
    assert sorted(r.status_code for r in results) == [200, 409]
    saved = client.get(url).json()
    assert saved == next(r.json() for r in results if r.status_code == 200)
    # Lượt không có cờ đỏ thêm một câu phản hồi "Cảm ơn bạn đã xác nhận".
    assert saved["revision"] == 1 and len(saved["messages"]) == (2 if saved["output"]["red_flag"] else 3)
    assert client.put(url + "/dialogue", json={}).status_code == 409
    assert client.get(url).json() == saved


def test_comparison_cache_respects_treatment_and_baseline(client, photo, monkeypatch):
    client.post("/api/session")
    first, second, third = [create(client, photo) for _ in range(3)]
    compare = Mock(return_value={"status": "on_dinh"})
    monkeypatch.setattr(web, "compare", compare)
    pair = {"base_id": first, "new_id": third}
    for _ in range(2):
        assert client.post("/api/compare", json=pair).json()["status"] == "on_dinh"
    assert compare.call_count == 1
    pair["on_treatment"] = True
    assert client.post("/api/compare", json=pair).status_code == 200
    assert compare.call_count == 2
    url = f"{SCANS}/{third}"
    assert not client.get(url).json()["on_treatment"]
    patch = {"on_treatment": True, "treatment_start_date": "2999-01-01"}
    assert client.put(url + "/treatment", json=patch).status_code == 422
    patch["treatment_start_date"] = client.get(url).json()["created"][:10]
    assert client.put(url + "/treatment", json=patch).status_code == 200
    assert client.get(url).json()["on_treatment"]
    assert client.get("/api/progress").json()["baseline"] == first
    assert client.get("/api/report").text.count("<tr>") == 4
    assert compare.call_count == 4  # Tính lại cho ngày điều trị mới và cặp 1–2.
    assert compare.call_args.kwargs["treatment_days"] == 0
    assert client.delete(f"{SCANS}/{first}").status_code == 200
    assert client.get("/api/progress").json()["baseline"] == second
    assert compare.call_count == 5


def test_legacy_sqlite_migrates_modes_and_scan_order(tmp_path, monkeypatch, photo):
    # Dữ liệu main cũ chỉ ghi thời gian đến giây. Thứ tự trong cùng giây theo rowid.
    timestamp = "2026-12-01T12:30:00"
    vision = mock_vision(600, 700) | MOCK_M3
    with closing(sqlite3.connect(tmp_path / "app.sqlite3")) as conn, conn:
        conn.executescript("""
            CREATE TABLE users (id TEXT PRIMARY KEY, created TEXT NOT NULL);
            CREATE TABLE scans (
              id TEXT PRIMARY KEY, user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
              created TEXT, image TEXT, width INTEGER, height INTEGER, on_treatment INTEGER,
              quality TEXT, vision TEXT, dialogue TEXT, comparison TEXT);
        """)
        conn.execute("INSERT INTO users VALUES (?, ?)", ("legacy", timestamp))
        (tmp_path / "images").mkdir()
        for sid, mock in [("first", True), ("other", False), ("last", True)]:
            path = f"images/{sid}.png"
            (tmp_path / path).write_bytes(photo["image"][1])
            conn.execute(
                """INSERT INTO scans VALUES (
                    ?, 'legacy', ?, ?, 600, 700, 0, '{}', ?, ?, '{"status":"stale"}'
                )""",
                (
                    sid,
                    timestamp,
                    path,
                    json.dumps(vision | {"mock": mock}),
                    '{"screening":["sot"]}',
                ),
            )
    monkeypatch.setattr(web, "compare", Mock(return_value={"status": "on_dinh"}))
    with TestClient(web.app) as c:
        c.post("/api/session", headers={"X-User": "legacy"})
        assert [s["demo"] for s in c.get(SCANS).json()] == [True, False, True]
        old = c.get(f"{SCANS}/first").json()
        assert old["revision"] == 0 and old["output"]["red_flag"] == "sot"
        assert c.get("/api/progress?demo=false").json()["baseline"] == "other"
        demo = c.get("/api/progress?demo=true").json()
        assert [s["id"] for s in demo["points"]] == ["first", "last"]
        assert demo["points"][1]["comparison"]["status"] == "on_dinh"
        report = c.get("/api/report?demo=true").text
        assert "Bản demo" in report and report.count("<tr>") == 3
        real = c.get("/api/report?demo=false").text
        assert "Bản demo" not in real and real.count("<tr>") == 2
        for base, new in [("first", "other"), ("last", "first"), ("first", "first")]:
            pair = {"base_id": base, "new_id": new}
            assert c.post("/api/compare", json=pair).status_code == 422
        pair = {"base_id": "first", "new_id": "last"}
        assert c.post("/api/compare", json=pair).status_code == 200
        # Không áp thời hạn mới lên các ảnh cũ khi chưa có sự đồng ý.
        assert web.db().purge_expired(tmp_path, int(time.time()) + 2 * config.SESSION_SECONDS) == 0
        assert len(list((tmp_path / "images").iterdir())) == 3
        with web.db().lock, web.db().conn as conn:
            assert (
                conn.execute("SELECT count(*) FROM scans WHERE purge_after IS NULL").fetchone()[0]
                == 3
            )
        c.cookies.clear()
        assert c.post("/api/session", headers={"X-User": "legacy"}).status_code == 401


def new_session(client):
    client.cookies.clear()
    assert client.post("/api/session").status_code == 200
    return client.cookies["acne_session"]


def test_recovery_rotates_codes_and_cookies(client, photo, monkeypatch):
    source = new_session(client)
    nodule_hint(monkeypatch)
    sid = create(client, photo)
    url = f"{SCANS}/{sid}"
    saved = client.post(url + "/chat", json={"revision": 0, "choices": []}).json()
    first = client.post("/api/recovery").json()["code"]
    issued = client.post("/api/recovery")
    assert issued.headers["cache-control"] == "no-store"
    code = issued.json()["code"]
    assert code != first
    digests = web.db().conn.execute("SELECT code_hash FROM recovery").fetchall()
    assert [r[0] for r in digests] == [hashlib.sha256(code.encode()).hexdigest()]

    target = new_session(client)
    assert client.post("/api/recover", json={"code": first}).status_code == 400
    assert client.cookies["acne_session"] == target
    result = client.post("/api/recover", json={"code": f" {code.upper()} "})
    assert result.status_code == 200 and result.json() == {"ok": True}
    assert client.cookies["acne_session"] not in {target, source}
    assert client.get(url).json() == saved
    assert client.get(url + "/image").status_code == 200
    for token in (source, target):
        client.cookies.clear()
        client.cookies.set("acne_session", token)
        assert client.get(SCANS).status_code == 401
    new_session(client)
    assert client.post("/api/recover", json={"code": code}).status_code == 400
    assert client.get(SCANS).json() == []


def test_recovery_preserves_nonempty_destination_and_code(client, photo):
    new_session(client)
    original = create(client, photo)
    code = client.post("/api/recovery").json()
    target = new_session(client)
    recent = create(client, photo)
    assert client.post("/api/recover", json=code).status_code == 409
    assert client.cookies["acne_session"] == target
    assert [row["id"] for row in client.get(SCANS).json()] == [recent]
    new_session(client)
    assert client.post("/api/recover", json=code).status_code == 200
    assert [row["id"] for row in client.get(SCANS).json()] == [original]
    client.cookies.clear()
    client.cookies.set("acne_session", target)
    assert client.get(f"{SCANS}/{recent}/image").status_code == 200


def test_only_one_concurrent_redeem_can_use_the_code(client, photo):
    new_session(client)
    sid = create(client, photo)
    code = client.post("/api/recovery").json()
    db = web.db()
    # Mã có thể còn hạn ngay cả khi phiên ban đầu đã hết hạn.
    with db.conn as conn:
        conn.execute("UPDATE sessions SET expires=0")
    db.purge_expired(config.DATA_DIR, int(time.time()))
    assert client.get(SCANS).status_code == 401
    tokens = [new_session(client), new_session(client)]
    ready = Barrier(2, timeout=10)

    def submit(token):
        ready.wait()
        headers = {"cookie": f"acne_session={token}"}
        return client.post("/api/recover", headers=headers, json=code)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(submit, tokens))
    assert sorted(r.status_code for r in outcomes) == [200, 400]
    winner = next(r for r in outcomes if r.status_code == 200)
    client.cookies.clear()
    client.cookies.update(winner.cookies)
    assert [row["id"] for row in client.get(SCANS).json()] == [sid]


@pytest.mark.parametrize("reason", ["expired", "deleted"])
def test_cannot_restore_expired_or_deleted_code(client, photo, reason):
    new_session(client)
    create(client, photo)
    code = client.post("/api/recovery").json()
    if reason == "expired":
        with web.db().lock, web.db().conn as conn:
            conn.execute("UPDATE recovery SET expires=0")
    else:
        assert client.delete("/api/users/me").status_code == 200
    new_session(client)
    assert client.post("/api/recover", json=code).status_code == 400
    assert client.get(SCANS).json() == []
    web.db().purge_expired(config.DATA_DIR, int(time.time()))
    assert not web.db().conn.execute("SELECT 1 FROM recovery").fetchone()


def test_purge_only_due_scans_and_rebuild_baseline(client, photo, tmp_path, monkeypatch):
    new_session(client)
    before = int(time.time())
    first, second, third = [create(client, photo) for _ in range(3)]
    now = int(time.time())
    db = web.db()
    for row in db.conn.execute("SELECT purge_after FROM scans"):
        assert before + config.RETENTION_SECONDS <= row[0] <= now + config.RETENTION_SECONDS
    compare = Mock(return_value={"status": "on_dinh"})
    monkeypatch.setattr(web, "compare", compare)
    assert client.get("/api/progress").json()["baseline"] == first
    assert compare.call_count == 2
    with db.conn as conn:
        conn.execute("UPDATE scans SET purge_after=? WHERE id=?", (now, first))
    assert db.purge_expired(tmp_path, now - 1) == 0
    assert db.purge_expired(tmp_path, now) == 1
    assert db.purge_expired(tmp_path, now) == 0
    assert client.get(f"{SCANS}/{first}").status_code == 404
    assert not (tmp_path / "images" / f"{first}.jpg").exists()
    assert [row["id"] for row in client.get(SCANS).json()] == [second, third]
    assert client.get(f"{SCANS}/{second}/image").status_code == 200
    assert client.get("/api/progress").json()["baseline"] == second
    assert compare.call_count == 3


def test_purge_retries_locked_file_without_blocking_others(
    client, photo, tmp_path, monkeypatch, caplog
):
    new_session(client)
    first, second = create(client, photo), create(client, photo)
    now = int(time.time())
    db = web.db()
    with db.conn as conn:
        conn.execute("UPDATE scans SET purge_after=?", (now,))
    locked = tmp_path / "images" / f"{second}.jpg"
    unlink = Path.unlink

    def simulate_lock(path, *args, **kwargs):
        if path == locked:
            raise PermissionError(f"Tệp đang mở ở {path}")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", simulate_lock)
        assert db.purge_expired(tmp_path, now) == 1
    assert str(locked) not in caplog.text
    assert [row["id"] for row in client.get(SCANS).json()] == [second]
    assert locked.is_file() and not (tmp_path / "images" / f"{first}.jpg").exists()
    assert db.purge_expired(tmp_path, now) == 1
    assert not locked.exists()
    assert client.get(SCANS).json() == []


@pytest.mark.parametrize("attribute", ["types_run", "qhat"])
def test_strict_mode_checks_dependencies(services, monkeypatch, attribute, tmp_path):
    monkeypatch.setattr(config, "MODE", "real")
    marker = tmp_path / "synthetic.task"
    marker.touch()
    monkeypatch.setenv("FACE_LANDMARKER_MODEL", str(marker))
    service = services[0].return_value
    assert web.Vision().ready
    setattr(service, attribute, None)
    assert not web.Vision().ready
    setattr(service, attribute, Mock())
    marker.unlink()
    assert not web.Vision().ready


def test_readonly_health_expiry_and_default_access(client, photo, monkeypatch):
    healthy = Mock(return_value=False)
    monkeypatch.setattr(web.access.llm, "healthy", healthy)
    for _ in range(3):
        assert client.get("/api/health").json()["modules"]["reader"] == "tat"
    healthy.assert_called_once()
    assert client.post("/api/quality", files=photo).status_code == 401
    assert client.post("/dialogue/read", json={"message": "xin chào"}).status_code == 401
    monkeypatch.setattr(config, "ENABLE_EVALUATION", False)
    assert client.post("/api/session").status_code == 200
    assert "set-cookie" not in client.post("/api/session").headers
    assert client.post("/vision/predict", files=photo).status_code == 404
    assert client.post("/dialogue/step", json={}).status_code == 404
    assert client.post("/tracking/compare", data={}).status_code == 404
    with web.db().lock, web.db().conn as conn:
        conn.execute("UPDATE sessions SET expires=0")
    assert client.get(SCANS).status_code == 401
    assert client.post("/api/session").status_code == 200
    assert client.get(SCANS).json() == []


def test_read_and_limits(client, monkeypatch):
    client.post("/api/session")
    read = Mock(
        return_value=dict(facts={}, screening=[], notes={}, understood=[], source="none", ms=0)
    )
    monkeypatch.setattr(web.reader, "read", read)
    assert client.post("/dialogue/read", json={"message": "xin chào"}).json()["source"] == "none"
    read.assert_called_once_with("xin chào", None)
    assert client.post("/dialogue/read", json={"message": "A" * 1001}).status_code == 422
    assert client.post("/dialogue/read", content=b"x" * 131073).status_code == 413
    limits = web.access.Limits(web.app)
    assert limits.allowed("session", 1) and not limits.allowed("session", 1)


def test_zero_findings_report_and_undo(client, photo, monkeypatch):
    client.post("/api/session")
    empty = mock_vision(600, 700) | MOCK_M3
    empty.update(lesions=[], counts_by_type={"papule": 0})
    monkeypatch.setattr(web, "predict", lambda bgr, need_m3=True: empty)
    sid = create(client, photo)
    url = f"{SCANS}/{sid}"
    scan = client.get(url).json()
    # Cờ đỏ chạy ngầm: ảnh không có tổn thương thì kết thúc ngay, vẫn cho hỏi thêm.
    assert scan["output"]["done"] and "chưa cho thấy tổn thương" in scan["output"]["answer"]
    assert scan["vision"]["severity"] is None and not scan["vision"]["acne_type_probs"]
    assert client.get("/api/progress").json()["points"][0]["severity"] is None
    question = "Mình đang mang thai thì chăm sóc da thế nào?"
    result = client.post(url + "/chat", json={"revision": 0, "question": question}).json()
    assert result["output"]["question_id"] == "xac_nhan"
    assert [o["id"] for o in result["output"]["options"]] == ["thai_bu"]  # chỉ hỏi lại dấu hiệu vừa nhắc
    result = client.post(url + "/chat", json={"revision": 1, "choices": ["thai_bu"]}).json()
    assert result["can_undo"] and result["output"]["done"]
    assert result["output"]["warnings"][0] in client.get("/api/report").text
    assert not {"dialogue", "state", "previous", "user_id", "image"} & result.keys()
    undo = client.post(url + "/chat", json={"revision": 2, "undo": True}).json()
    assert undo["revision"] == 3 and len(undo["messages"]) == 2 and not undo["can_undo"]
    assert undo["output"]["question_id"] == "xac_nhan"
    assert "Cảnh báo từ hội thoại" not in client.get("/api/report").text
    (config.DATA_DIR / "images" / f"{sid}.jpg").unlink()
    assert client.get(url + "/image").status_code == 404
    assert client.delete(url).status_code == 200


def test_tiny_demo_boxes_have_positive_area():
    for x1, y1, x2, y2 in (lesion["box"] for lesion in mock_vision(1, 1)["lesions"]):
        assert (x1, y1, x2, y2) == (0, 0, 1, 1)


def _tagged_photo(tag: int, size=(700, 600), seed: int = 1):
    tile = np.random.default_rng(seed).integers(70, 210, (20, 20, 3), dtype=np.uint8)
    reps_y = (size[0] + 19) // 20
    reps_x = (size[1] + 19) // 20
    img = np.tile(tile, (reps_y, reps_x, 1))[: size[0], : size[1]].copy()
    img[:40, :40] = tag
    return ("a.png", cv2.imencode(".png", img)[1].tobytes(), "image/png")


def _fake_3angle_landmarks(image):
    tag = int(image[:40, :40].mean())
    if tag > 200:
        return template_landmarks()
    return turned(-35 if tag > 100 else 35) * 0.13 + [300, 350]


def test_quality_batch_endpoint_and_limits(client, monkeypatch):
    client.post("/api/session")
    monkeypatch.setattr(quality, "detect_landmarks", _fake_3angle_landmarks)
    monkeypatch.setattr(identity, "_load_sface", lambda: None)

    res = client.post(
        "/api/quality/batch",
        files=[
            ("images", _tagged_photo(150)),
            ("images", _tagged_photo(250)),
            ("images", _tagged_photo(20)),
        ],
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ok"]
    assert set(body["views"]) == {"chinh_dien", "trai", "phai"}
    assert body["views"]["trai"]["index"] == 0
    assert body["views"]["chinh_dien"]["index"] == 1
    assert body["views"]["phai"]["index"] == 2
    assert body["identity"]["status"] == "match"

    # Vượt quá 3 ảnh -> 422.
    too_many = client.post(
        "/api/quality/batch",
        files=[("images", _tagged_photo(250)) for _ in range(4)],
    )
    assert too_many.status_code == 422


def test_scans_identity_mismatch_and_uncertain_confirm(client, tmp_path, monkeypatch):
    client.post("/api/session")
    monkeypatch.setattr(quality, "detect_landmarks", _fake_3angle_landmarks)
    files = {"image": _tagged_photo(250), "image_left": _tagged_photo(150)}

    # Mismatch -> chặn cứng 422, không lưu tệp nào.
    monkeypatch.setattr(
        identity,
        "verify_batch",
        lambda photos: {
            "status": "mismatch",
            "method": "sface",
            "blocking": True,
            "needs_confirm": False,
            "pairs": [{"view": "trai", "score": 0.11, "status": "mismatch"}],
            "message": "Khác người.",
        },
    )
    r_mis = client.post(SCANS, files=files, data={"consent": "true", "same_person_confirmed": "true"})
    assert r_mis.status_code == 422
    assert r_mis.json()["detail"]["code"] == "identity_mismatch"
    assert not list((tmp_path / "images").iterdir())

    # Uncertain -> chặn 422 khi chưa xác nhận; cho lưu 201 khi same_person_confirmed=true.
    monkeypatch.setattr(
        identity,
        "verify_batch",
        lambda photos: {
            "status": "uncertain",
            "method": "mediapipe_fallback",
            "blocking": False,
            "needs_confirm": True,
            "pairs": [{"view": "trai", "score": 0.58, "status": "uncertain"}],
            "message": "Cần xác nhận cùng người.",
        },
    )
    r_unc = client.post(SCANS, files=files, data={"consent": "true"})
    assert r_unc.status_code == 422
    assert r_unc.json()["detail"]["code"] == "identity_uncertain"
    assert not list((tmp_path / "images").iterdir())

    r_ok = client.post(SCANS, files=files, data={"consent": "true", "same_person_confirmed": "true"})
    assert r_ok.status_code == 201, r_ok.text
    saved = r_ok.json()
    assert saved["quality"]["identity"]["status"] == "uncertain"
    assert saved["quality"]["identity"]["confirmed"] is True
    assert "preprocessing" in saved["quality"]


def test_not_comparable_checks_side_views_and_hides_metrics(client, monkeypatch):
    client.post("/api/session")
    monkeypatch.setattr(quality, "detect_landmarks", _fake_3angle_landmarks)
    monkeypatch.setattr(identity, "_load_sface", lambda: None)

    # Lần 1: 3 góc đạt chuẩn. Lần 2: ảnh má trái nhỏ (320x320 -> too_small không chặn).
    s1 = client.post(
        SCANS,
        files={"image": _tagged_photo(250), "image_left": _tagged_photo(150)},
        data={"consent": "true"},
    )
    assert s1.status_code == 201, s1.text
    s2 = client.post(
        SCANS,
        files={"image": _tagged_photo(250), "image_left": _tagged_photo(150, size=(320, 320))},
        data={"consent": "true"},
    )
    assert s2.status_code == 201, s2.text
    assert any(i["code"] == "too_small" for i in s2.json()["quality"]["views"]["trai"]["issues"])

    spy_views = Mock(side_effect=AssertionError("Không được gọi compare_views khi not_comparable"))
    monkeypatch.setattr(web, "compare_views", spy_views)
    out = client.post("/api/compare", json={"base_id": s1.json()["id"], "new_id": s2.json()["id"]}).json()
    spy_views.assert_not_called()
    assert out["status"] is None
    assert out["delta_total"] is None
    assert out["area_change"] is None
    assert out["redness_change"] is None
    assert out["base_count"] is None and out["new_count"] is None
    assert out["new"] is None and out["healed"] is None and out["persisted"] is None
    assert out["by_region"] == {} and out["reasons"] == []
    assert "mờ, quá nhỏ" in out["warnings"][0]


def test_compare_against_previous_visit_does_not_overwrite_baseline_cache(client, photo, monkeypatch):
    client.post("/api/session")
    first, second, third = [create(client, photo) for _ in range(3)]
    compare = Mock(return_value={"status": "on_dinh", "warnings": []})
    monkeypatch.setattr(web, "compare", compare)

    # Tính và lưu cache mốc đầu (first -> third).
    assert client.post("/api/compare", json={"base_id": first, "new_id": third}).status_code == 200
    assert compare.call_count == 1

    # So với lần liền trước (second -> third): tính động nhưng KHÔNG ghi đè cache của mốc đầu.
    assert client.post("/api/compare", json={"base_id": second, "new_id": third}).status_code == 200
    assert compare.call_count == 2

    # Gọi lại mốc đầu (first -> third): vẫn trúng cache (call_count giữ nguyên = 2)!
    assert client.post("/api/compare", json={"base_id": first, "new_id": third}).status_code == 200
    assert compare.call_count == 2


def test_three_angle_zero_merged_lesions_clears_stray_boxes(client, monkeypatch):
    client.post("/api/session")
    monkeypatch.setattr(quality, "detect_landmarks", _fake_3angle_landmarks)
    monkeypatch.setattr(identity, "_load_sface", lambda: None)

    # Ảnh chính chỉ có 1 nốt ở ma_trai; ảnh má trái có 0 nốt -> tổng gộp = 0 tổn thương.
    front_only_left = mock_vision(600, 700) | MOCK_M3
    front_only_left.update(
        lesions=[{"box": [400, 380, 412, 392], "type": "papule", "region": "ma_trai", "score": 0.9}],
        counts_by_type={"comedone": 0, "papule": 1, "pustule": 0, "nodule": 0},
        counts_by_region={"tran": 0, "ma_trai": 1, "ma_phai": 0, "mui": 0, "cam": 0},
    )
    empty_side = mock_vision(600, 700) | {"acne_type_probs": {}, "acne_type_set": []}
    empty_side.update(
        lesions=[],
        counts_by_type={"comedone": 0, "papule": 0, "pustule": 0, "nodule": 0},
        counts_by_region={"tran": 0, "ma_trai": 0, "ma_phai": 0, "mui": 0, "cam": 0},
    )
    calls = []

    def fake_predict(bgr, need_m3=True):
        calls.append(need_m3)
        return front_only_left if len(calls) == 1 else empty_side

    monkeypatch.setattr(web, "predict", fake_predict)
    res = client.post(
        SCANS,
        files={"image": _tagged_photo(250), "image_left": _tagged_photo(150)},
        data={"consent": "true"},
    )
    assert res.status_code == 201, res.text
    vis = res.json()["vision"]
    assert sum(vis["counts_by_type"].values()) == 0
    assert vis["lesions"] == []
    assert vis["views"]["trai"]["lesions"] == []
    assert vis["severity"] is None
    # P1-5: ảnh chính có nốt -> không gọi M3 thừa trên ảnh má trái.
    assert calls == [True, False]


def test_real_mode_checks_fusion_stale_warmup_skin_and_treatment_message(
    services, monkeypatch, tmp_path, photo
):
    monkeypatch.setattr(config, "MODE", "real")
    marker = tmp_path / "synthetic.task"
    marker.touch()
    monkeypatch.setenv("FACE_LANDMARKER_MODEL", str(marker))
    service = services[0].return_value
    m3_service = services[1].return_value
    m3_service.sess.get_outputs.return_value = [
        SimpleNamespace(name="probs"),
        SimpleNamespace(name="skin"),
    ]

    v_ok = web.Vision()
    assert v_ok.ready and v_ok.status()["m3_has_skin"] is True

    # P1-4: thiếu fusion -> chặn real mode.
    service.fusion = None
    assert not web.Vision().ready
    service.fusion = Mock()

    # P1-4: trọng số lệch SHA-256 -> chặn real mode.
    bad_file = tmp_path / "m2_grade_convnext_t.onnx"
    bad_file.write_bytes(b"stale-weight")
    service.models_dir = tmp_path
    service.cfg = {"weights_sha256": {"m2_grade_convnext_t.onnx": "ffffffff"}}
    assert not web.Vision().ready
    service.cfg = {"weights_sha256": {}}

    # P1-6: gọi đúng warm_up() của class thực tế thay vì predict(blank).
    class FakeRealM12:
        def __init__(self):
            self.warmed = 0

        def warm_up(self):
            self.warmed += 1

        def predict(self, _):
            raise AssertionError("Không nên gọi predict() khi đã có warm_up()")

    v_warm = web.Vision()
    v_warm.m12 = FakeRealM12()
    v_warm.warm_up()
    assert v_warm.m12.warmed == 1

    # P1-7: lỗi skin_score trong M3 tự fallback an toàn sang bộ lọc màu.
    m3_service.skin_score.side_effect = RuntimeError("onnx failed")
    img = np.full((64, 64, 3), 20, dtype=np.uint8)
    assert isinstance(v_warm.looks_like_skin(img), bool)

    # P2-3: treatment_date báo lỗi rõ khi on_treatment=False kèm ngày; delete_me chịu được OSError.
    monkeypatch.setattr(config, "MOCK", True)
    with TestClient(web.app) as c:
        c.post("/api/session")
        sid = create(c, photo)
        bad_t = c.put(
            f"{SCANS}/{sid}/treatment",
            json={"on_treatment": False, "treatment_start_date": "2026-01-01"},
        )
        assert bad_t.status_code == 422
        assert "đang điều trị" in bad_t.json()["detail"]

        orig_unlink = Path.unlink

        def fail_unlink(path, *args, **kwargs):
            if path.suffix == ".jpg":
                raise PermissionError("locked on windows")
            return orig_unlink(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_unlink)
        assert c.delete("/api/users/me").status_code == 200
