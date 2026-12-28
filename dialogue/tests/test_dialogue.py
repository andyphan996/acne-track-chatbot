import copy
import math

import pytest

from dialogue import engine, redflags
from dialogue.bank import UNKNOWN, load, validate
from dialogue.evaluate import load_cases, run
from dialogue.step import DISCLAIMER, StepIn, step

BANK = load()
PROBS = {"mun_trung_ca": .46, "mun_nam": .38, "viem_nang_long": .11, "khac": .05}


def toy(**rows):
    qs = [dict(id=k, text=k, layer="tinh_trang", options=[{"id": "co"}, {"id": "khong"}],
               likelihood={"a": [x, 1 - x], "b": [y, 1 - y]}) for k, (x, y) in rows.items()]
    return dict(questions=qs, by_id={q["id"]: q for q in qs})


def test_bank_size_and_bad_row_rejected():
    # 15 câu bấm chọn (5 mỗi lớp, Khoa 27/12/2026); câu khác chỉ nhận khi người dùng tự gõ.
    assert len([q for q in BANK["questions"] if "layer" in q]) == 15
    bad = copy.deepcopy(BANK)
    bad["questions"][0]["p"]["khac"] = [.9, .9]
    with pytest.raises(AssertionError):
        validate(bad)


def test_bayes_by_hand():
    p = engine.posterior({"a": .5, "b": .5}, {"q": "co"}, toy(q=(.8, .2)))
    assert p["a"] == pytest.approx(.8)


def test_information_gain_by_hand():
    b = toy(tot=(.9, .1), kem=(.6, .4), vo_ich=(.5, .5))
    p = {"a": .5, "b": .5}
    h = -(.9 * math.log2(.9) + .1 * math.log2(.1))
    assert engine.information_gain(p, b["by_id"]["tot"]) == pytest.approx(1 - h)
    assert engine.information_gain(p, b["by_id"]["vo_ich"]) == pytest.approx(0)
    assert engine.next_question(p, {}, b)["id"] == "tot"


@pytest.mark.parametrize("qid,ans,cls", [("ngua", "co", "mun_nam"), ("nhan_mun", "co", "mun_trung_ca"),
    ("mu_nang_long", "co", "viem_nang_long"), ("kem_tron", "co", "mun_corticoid"), ("do_bung", "co", "rosacea"),
    ("hat_trang", "co", "mun_ke"), ("khong_doi", "co", "mun_thit"), ("san_sui", "co", "mun_coc"), ("bong_vay", "co", "khac")])
def test_matching_answer_raises_class(qid, ans, cls):
    p0 = {c: 1 / 9 for c in BANK["classes"]}
    assert engine.posterior(p0, {qid: ans}, BANK)[cls] > p0[cls]


def test_corticoid_reachable_when_m3_lacks_it():
    p = engine.prior({"mun_trung_ca": .9, "khac": .1}, BANK["classes"])
    assert p["mun_corticoid"] > .05 and sum(p.values()) == pytest.approx(1)


def test_unknown_no_update_and_edit_order_free():
    p0 = engine.prior(PROBS, BANK["classes"])
    assert engine.posterior(p0, {"ngua": UNKNOWN}, BANK) == pytest.approx(p0)
    a = engine.posterior(p0, {"ngua": "co", "dau": "khong"}, BANK)
    assert a == pytest.approx(engine.posterior(p0, {"dau": "khong", "ngua": "co"}, BANK))


def test_gated_question():
    q = BANK["by_id"]["ngung_kem"]
    assert not engine.applicable(q, {}) and engine.applicable(q, {"kem_tron": "co"})
    p0 = engine.prior(PROBS, BANK["classes"])  # sửa kem_tron thành "không" thì ngung_kem hết tác dụng
    assert engine.posterior(p0, {"kem_tron": "khong", "ngung_kem": "co"}, BANK) == engine.posterior(p0, {"kem_tron": "khong"}, BANK)


def test_stop_threshold():
    assert engine.is_confident({"a": .8, "b": .1, "c": .1})
    assert not engine.is_confident({"a": .79, "b": .11, "c": .10})
    assert not engine.is_confident({"a": .8, "b": .2})  # tập còn 2 loại


def test_stops_at_fifth_question():
    x = StepIn(acne_type_probs=PROBS, screening=[])
    for i in range(5):
        r = step(x)
        assert not r.done and r.question_id not in x.facts
        x.facts[r.question_id] = UNKNOWN
    r = step(x)
    assert r.done and "Chưa đủ thông tin" in r.answer and DISCLAIMER in r.answer


FLAGS = [("sung_lan", "stop", dict(screening=["sung_lan"]), dict(screening=["seo"])),
    ("sot", "stop", dict(screening=["sot"]), dict(screening=[])),
    ("not_sung_dau", "stop", dict(screening=["not_sung_dau"]), dict(counts_by_type={"papule": 9}, facts={"dau": "co"})),
    ("not_sung_dau", "stop", dict(screening=["not_sung_dau"]), dict(counts_by_type={"nodule": 3}, facts={"dau": "co"})),
    ("seo", "warn", dict(screening=["seo"]), dict(screening=["sot"])),
    ("noi_tiet", "warn", dict(screening=["ram_long_kinh_nguyet"]), dict(facts={"noi_tiet": "co"})),
    ("corticoid", "warn", dict(facts={"kem_tron": "co"}), dict(facts={"kem_tron": "khong"}))]


def test_image_nodules_only_suggest_the_flag():
    # Ảnh đếm nốt không tự dừng: tick sẵn ô ở câu sàng lọc để người dùng xác nhận.
    x = StepIn(acne_type_probs={"mun_trung_ca": 1}, counts_by_type={"nodule": 2}, facts={"dau": "co"})
    r = step(x)
    assert not r.done and r.question_id == "sang_loc" and r.checked == ["not_sung_dau"]
    assert step(StepIn(acne_type_probs={"mun_trung_ca": 1}, counts_by_type={"papule": 5})).checked == []
    x.screening = ["not_sung_dau"]
    assert step(x).red_flag == "not_sung_dau"
    x.screening = []
    assert not step(x).red_flag


@pytest.mark.parametrize("code,level,hit,miss", FLAGS)
def test_red_flags(code, level, hit, miss):
    assert (code, level) in [(f["code"], f["level"]) for f in redflags.check(**hit)]
    assert code not in [f["code"] for f in redflags.check(**miss)]


def test_screening_first_then_fever_stops():
    assert step(StepIn(acne_type_probs=PROBS)).question_id == "sang_loc"
    r = step(StepIn(acne_type_probs=PROBS, screening=["sot"]))
    assert r.done and r.red_flag == "sot" and DISCLAIMER in r.answer


def test_corticoid_warns_but_continues():
    r = step(StepIn(acne_type_probs=PROBS, screening=[], facts={"kem_tron": "co"}))
    assert not r.done and r.red_flag is None and r.warnings


@pytest.mark.parametrize("bad", [dict(facts={"x": "co"}), dict(facts={"ngua": "xyz"}), dict(screening=["xyz"])])
def test_bad_input(bad):
    with pytest.raises(ValueError):
        step(StepIn(acne_type_probs=PROBS, **bad))


@pytest.mark.parametrize("probs", [{}, {"la": 1.0}, {"khac": -1.0}, {"khac": float("nan")}])
def test_bad_probs(probs):
    with pytest.raises(ValueError):
        step(StepIn(acne_type_probs=probs))


def test_cases_valid_and_repeatable():
    cases = load_cases()
    assert 30 <= len(cases) <= 50 and {c["truth"] for c in cases} == set(BANK["classes"])
    for c in cases:
        for k, v in c["answers"].items():
            assert v in [o["id"] for o in BANK["by_id"][k]["options"]] + [UNKNOWN], (c["id"], k)
        assert sum(c["image_probs"].values()) == pytest.approx(1), c["id"]
        assert run(c, BANK) == run(c, BANK)


def test_cream_question_always_asked_before_concluding():
    sure = {"rosacea": .97, "khac": .03}
    r = step(StepIn(acne_type_probs=sure, screening=[]))
    assert not r.done and r.question_id == "kem_tron"
    assert step(StepIn(acne_type_probs=sure, screening=[], facts={"kem_tron": "khong"})).done


def test_shows_all_possibilities_and_change():
    x = StepIn(acne_type_probs=PROBS, screening=[], facts={"kem_tron": "khong"})
    before = step(x).probs
    x.facts["ngua"] = "co"
    r = step(x)
    probs = [o.prob for o in r.possibilities]
    assert len(probs) >= 2 and probs == sorted(probs, reverse=True) and min(probs) >= .05
    assert r.possibilities[0].id == "mun_nam"
    assert r.possibilities[0].change == pytest.approx(r.probs["mun_nam"] - before["mun_nam"], abs=2e-4)


def test_confident_answer_still_lists_other_possibilities():
    x = StepIn(acne_type_probs=PROBS, screening=[], facts={"kem_tron": "khong", "nhan_mun": "co", "dong_deu": "khong"})
    r = step(x)
    assert r.done and len(r.possibilities) >= 2
    assert all(o.name in r.answer for o in r.possibilities) and DISCLAIMER in r.answer


def test_rendered_table_matches_json():
    from pathlib import Path
    import json
    from dialogue.bank import PATH
    from dialogue.render_table import render
    table = Path(PATH).parent.parent / "BANG_XAC_SUAT.md"
    assert table.read_text(encoding="utf-8") == render(json.loads(PATH.read_text(encoding="utf-8")))
