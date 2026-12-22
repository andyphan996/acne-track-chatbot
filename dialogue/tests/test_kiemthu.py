import json
import random

import pytest
from fastapi.testclient import TestClient

from dialogue.evaluate import load_cases
from dialogue.kiemthu import app as kt, phan_tich, vai
from dialogue.step import StepIn, step


@pytest.fixture
def c(tmp_path, monkeypatch):
    monkeypatch.setattr(kt, "LOGS", tmp_path)
    return TestClient(kt.app)


def test_every_case_answer_has_a_card_line():
    for case in load_cases():
        for q, v in case["answers"].items():
            assert vai.describe(q, v)


def test_flag_card_has_no_contradiction():
    for seed in range(300):
        d = vai.draw(random.Random(seed))
        if d["flag"] == "not_sung_dau":
            assert "ấn vào không đau" not in d["card"]


def test_page_served(c):
    r = c.get("/")
    assert r.status_code == 200 and "Thẻ vai" in r.text


def test_start_needs_consent_and_hides_truth(c, tmp_path):
    assert c.post("/kiemthu/start", json={"mode": "vai", "consent": False}).status_code == 422
    assert c.post("/kiemthu/start", json={"mode": "x", "consent": True}).status_code == 422
    r = c.post("/kiemthu/start", json={"mode": "vai", "consent": True}).json()
    assert set(r) == {"sid", "image_probs", "card"} and "truth" not in json.dumps(r)
    saved = json.loads((tmp_path / f"{r['sid']}.json").read_text(encoding="utf-8"))
    assert saved["card"]["truth"] and saved["mode"] == "vai"
    real = c.post("/kiemthu/start", json={"mode": "that", "consent": True}).json()
    assert real["card"] is None and step(StepIn(acne_type_probs=real["image_probs"])).question_id == "sang_loc"


def test_save_is_safe(c, tmp_path):
    sid = c.post("/kiemthu/start", json={"mode": "vai", "consent": True}).json()["sid"]
    truth = json.loads((tmp_path / f"{sid}.json").read_text(encoding="utf-8"))["card"]["truth"]
    assert c.post("/kiemthu/save", json={"sid": "../../etc/passwd", "session": {}}).status_code == 422
    assert c.post("/kiemthu/save", json={"sid": "0" * 16, "session": {}}).status_code == 404
    assert c.post("/kiemthu/save", json={"sid": sid, "session": {"x": "a" * 300_000}}).status_code == 413
    # Client không ghi đè được thẻ vai / đáp án.
    assert c.post("/kiemthu/save", json={"sid": sid, "session": {"card": {"truth": "khac"}, "turns": []}}).json()["ok"]
    assert json.loads((tmp_path / f"{sid}.json").read_text(encoding="utf-8"))["card"]["truth"] == truth


def _record(truth="mun_nam", flag=None, red_flag=None, top="mun_nam"):
    return {"sid": "a" * 16, "mode": "vai",
            "card": {"truth": truth, "flag": flag, "answers": {"ngua": "co", "vi_tri": "tran"}, "card": []},
            "session": {"turns": [
                {"qid": None, "question": "(tự kể)", "kind": "text", "message": "ngứa ở trán, da dầu",
                 "read": {"understood": [1, 2, 3], "source": "model", "ms": 4000},
                 "kept": ["ngua=co", "vi_tri=tran"], "rejected": ["loai_da=dau"], "missing": True, "missing_text": "đổ mồ hôi"},
                {"qid": "ngua", "question": "Ngứa?", "kind": "button", "value": "co"},
                {"qid": "mo_hoi", "question": "Mồ hôi?", "kind": "text", "message": "ko biết nữa",
                 "read": {"understood": [], "source": "model", "ms": 2000}, "kept": [], "rejected": []}],
                "result": {"red_flag": red_flag, "acne_type_set": [top], "possibilities": [{"id": top}]},
                "feedback": {"de_hieu": 4, "hieu_dung": 3, "cau_la": "câu mủ chân lông khó hiểu"}, "followups": []}}


def test_summary_and_export(tmp_path):
    recs = [_record(), _record(top="mun_trung_ca"), _record(flag="sot", red_flag="sot")]
    s = phan_tich.summarize(recs)
    assert s["phien"] == 3 and s["xong"] == 3
    assert s["doc_dung"] == "6/9 (67%)" and s["nhan_bi_bo"] == {"loai_da": "3/3"}
    assert s["vai_top1_dung"] == "1/2 (50%)" and s["vai_co_co_do_va_dung"] == "1/1 (100%)"
    assert s["vai_y_khop_the"] == "6/6 (100%)" and s["diem_gop_y"]["de_hieu"] == 4
    out = tmp_path / "x.txt"
    assert phan_tich.export(recs[:1], out) == 2
    rows = [l for l in out.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    assert rows == ["-|ngua=co,vi_tri=tran|ngứa ở trán, da dầu", "mo_hoi||ko biết nữa"]
