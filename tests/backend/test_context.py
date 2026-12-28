"""Màn chụp ảnh gửi kèm câu trả lời ba lớp ngữ cảnh."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as web
from backend import config, quality
from tracking.sim import template_landmarks


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(web.app, "middleware_stack", None)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MOCK", True)
    monkeypatch.setattr(web.access.llm, "healthy", lambda: False)
    monkeypatch.setattr(quality, "detect_landmarks", lambda _: template_landmarks())


@pytest.fixture
def client():
    with TestClient(web.app, base_url="https://testserver") as c:
        c.post("/api/session")
        yield c


def photo():
    tile = np.random.default_rng(1).integers(70, 210, (20, 20, 3), dtype=np.uint8)
    return {"image": ("a.png", cv2.imencode(".png", np.tile(tile, (35, 30, 1)))[1].tobytes(), "image/png")}


def test_groups_follow_the_three_layers(client):
    groups = client.get("/api/context").json()
    assert [g["id"] for g in groups] == ["tinh_trang", "thoi_quen", "san_pham"]
    ids = {q["id"] for g in groups for q in g["questions"]}
    assert [len(g["questions"]) for g in groups] == [5, 5, 5]
    assert {"thoi_gian", "cham_mat", "isotretinoin", "kem_tron"} <= ids
    ngung = next(q for g in groups for q in g["questions"] if q["id"] == "ngung_kem")
    assert ngung["requires"] == {"kem_tron": "co"}  # chỉ hiện khi có dùng kem trộn


def send(client, answers):
    """Chụp ảnh, rồi gửi câu trả lời 3 lớp như màn phân tích ảnh."""
    scan = client.post("/api/scans", files=photo(), data={"consent": "true"}).json()
    return client.put(f"/api/scans/{scan['id']}/context", json={"revision": scan["revision"], "context": answers})


def test_answers_are_saved_used_and_shown(client):
    answers = {"thoi_gian": "1_6_thang", "cham_mat": "co", "kem_tron": "khong", "isotretinoin": "co"}
    r = send(client, answers)
    assert r.status_code == 200, r.text
    scan = r.json()
    assert {x["id"]: x["value"] for x in scan["context"]} == answers
    out = scan["output"]
    # Cờ đỏ chạy ngầm: không hiện danh sách sàng lọc, không hỏi lại điều đã trả lời ở màn chụp ảnh.
    assert out.get("question_id") not in {*answers, "sang_loc"}
    assert any("isotretinoin" in w for w in out["warnings"])
    assert "Thông tin bổ sung" in client.get("/api/report").text


def test_follow_up_is_dropped_when_its_condition_is_not_met(client):
    scan = send(client, {"kem_tron": "khong", "ngung_kem": "co"}).json()
    assert {x["id"] for x in scan["context"]} == {"kem_tron"}


@pytest.mark.parametrize("bad", [{"cham_mat": "lua"}, {"khau_trang": "co"}, {"thoi_gian": 3}])
def test_invalid_answers_are_rejected(client, bad):
    assert send(client, bad).status_code == 422


def test_context_sent_while_analysing_then_locked(client):
    scan = client.post("/api/scans", files=photo(), data={"consent": "true"}).json()
    url = f"/api/scans/{scan['id']}"
    r = client.put(url + "/context", json={"revision": scan["revision"], "context": {"cham_mat": "co"}})
    assert r.status_code == 200, r.text
    updated = r.json()
    assert [x["id"] for x in updated["context"]] == ["cham_mat"]
    assert client.put(url + "/context", json={"revision": 0, "context": {}}).status_code == 409  # bản cũ
    first = updated["output"]
    reply = {"revision": updated["revision"], "choices": [first["options"][0]["id"]]}
    assert client.post(url + "/chat", json=reply).status_code == 200
    late = client.put(url + "/context", json={"revision": updated["revision"] + 1, "context": {"do_bung": "co"}})
    assert late.status_code == 409  # hội thoại đã bắt đầu
    bad = client.put(url + "/context", json={"revision": 0, "context": {"cham_mat": "lua"}})
    assert bad.status_code in (409, 422)


def test_each_answer_gets_an_acknowledgement(client):
    scan = client.post("/api/scans", files=photo(), data={"consent": "true"}).json()
    out = scan["output"]
    first = out["options"][0]
    r = client.post(f"/api/scans/{scan['id']}/chat", json={"revision": scan["revision"], "choices": [first["id"]]})
    messages = r.json()["messages"]
    assert [m["role"] for m in messages] == ["assistant", "user", "assistant"]
    assert messages[-1]["kind"] == "ack" and messages[-1]["text"].startswith("Cảm ơn bạn. Mình ghi nhận:")
    # Quay lại bỏ cả câu phản hồi.
    undo = client.post(f"/api/scans/{scan['id']}/chat", json={"revision": scan["revision"] + 1, "undo": True}).json()
    assert undo["messages"] == []
