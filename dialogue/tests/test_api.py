import json

import pytest
from fastapi.testclient import TestClient

from dialogue import api, llm, reader
from dialogue.step import DISCLAIMER

C = TestClient(api.app)
PROBS = {"mun_trung_ca": .46, "mun_nam": .38, "viem_nang_long": .11, "khac": .05}


@pytest.fixture
def model(monkeypatch):
    """Giả llama.cpp: trả JSON cho sẵn."""
    out = {}
    monkeypatch.setattr(llm, "complete", lambda prompt, url=None: out.get("text"))
    return out


def test_read_splits_and_labels(model):
    model["text"] = json.dumps({"ngua": "co", "sot": "co", "loai_da": "dau", "la": "x", "dau": "max"})
    r = C.post("/dialogue/read", json={"message": "ngứa, sốt, da dầu", "question_id": "ngua"}).json()
    assert r["facts"] == {"ngua": "co"} and r["screening"] == ["sot"] and r["notes"] == {"loai_da": "dau"}
    assert {u["id"]: u["value_label"] for u in r["understood"]} == {"ngua": "Có", "sot": "Có", "loai_da": "Da dầu"}
    assert r["source"] == "model"


def test_model_down_falls_back_to_keywords(model):
    r = C.post("/dialogue/read", json={"message": "em bị sốt 2 hôm, mặt sưng phù"}).json()
    assert r["source"] == "keywords" and set(r["screening"]) == {"sot", "sung_lan"} and r["facts"] == {}
    assert C.post("/dialogue/read", json={"message": "ngứa lắm"}).json()["source"] == "none"


@pytest.mark.parametrize("text,want", [
    ("em bị sốt", {"sot": "co"}), ("ko sốt, chỉ đau", {}), ("em không bị sốt gì", {}), ("sốt xuất huyết có làm nổi mụn ko?", {}),
    ("mặt phù lên", {"sung_lan": "co"}), ("mắt sưng húp", {"sung_lan": "co"}), ("không sưng mắt", {}), ("bạn em bị sốt", {"sot": "co"})])
def test_keyword_net(text, want):
    # Bắt thừa ("bạn em bị sốt") chấp nhận được vì người dùng luôn xác nhận; bỏ sót thì không.
    assert reader.keyword_flags(text) == want


def test_model_flag_kept_when_keywords_disagree(model):
    model["text"] = json.dumps({"sot": "khong"})
    assert C.post("/dialogue/read", json={"message": "không sốt"}).json()["screening"] == []


def test_keyword_sign_not_erased_by_reader(model):
    model["text"] = json.dumps({"sot": "khong", "seo": "khong"})
    out = C.post("/dialogue/read", json={"message": "Bị sốt phải làm sao? Không sẹo."}).json()
    assert out["screening"] == ["sot"]
    assert out["notes"] == {"seo": "khong"}
    assert {n["id"]: n["value"] for n in out["understood"]} == {"sot": "co", "seo": "khong"}


def test_read_rejects_bad_input(model):
    assert C.post("/dialogue/read", json={"message": "x", "question_id": "khong_co"}).status_code == 422
    assert C.post("/dialogue/read", json={"message": ""}).status_code == 422


def test_step_contract_and_reported_flag():
    r = C.post("/dialogue/step", json={"acne_type_probs": PROBS}).json()
    for k in ("next_question", "probs", "done", "red_flag", "answer"):
        assert k in r
    r = C.post("/dialogue/step", json={"acne_type_probs": PROBS, "reported": ["sot"]}).json()
    assert r["done"] and r["red_flag"] == "sot" and r["answer"].endswith(DISCLAIMER)
    assert C.post("/dialogue/step", json={"acne_type_probs": PROBS, "reported": ["xyz"]}).status_code == 422


def test_many_facts_at_once_still_asks_mandatory():
    facts = {q: "khong" for q in ("ngua", "dau", "nong_rat", "dong_deu", "mo_hoi", "cao_rau")}
    r = C.post("/dialogue/step", json={"acne_type_probs": PROBS, "screening": [], "facts": facts}).json()
    assert r["question_id"] == "kem_tron"


def test_limit_counts_questions_asked_not_facts():
    # KH10: một tin nhắn cho 4 ý, mới hỏi 2 câu thì chưa được dừng vì "đủ 5".
    facts = {"kem_tron": "khong", "nhan_mun": "khong", "dong_deu": "co", "mo_hoi": "co", "vi_tri": "cam_ham"}
    body = {"acne_type_probs": PROBS, "screening": [], "facts": facts}
    old = C.post("/dialogue/step", json=body).json()
    assert old["done"] and max(old["probs"].values()) < 0.8  # cách cũ: dừng khi chưa chắc
    r = C.post("/dialogue/step", json=body | {"asked": 2}).json()
    assert not r["done"] and r["question_id"] not in facts
    assert C.post("/dialogue/step", json=body | {"asked": 5}).json()["done"]
    assert C.post("/dialogue/step", json=body | {"asked": -1}).status_code == 422


def test_health_without_model(monkeypatch):
    monkeypatch.setattr(llm, "URL", "")
    assert C.get("/health").json() == {"ok": True, "reader": False}
