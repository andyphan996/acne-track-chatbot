"""Ba lớp câu hỏi bổ sung (tình trạng mụn, thói quen, sản phẩm) trên màn chụp ảnh."""
from dialogue import engine, redflags
from dialogue.bank import LAYERS, load
from dialogue.reader import VALUES
from dialogue.step import StepIn, step

BANK = load()
CHIPS = [q for q in BANK["questions"] if "layer" in q]
TYPED_ONLY = [q for q in BANK["questions"] if "layer" not in q]
PROBS = {"mun_trung_ca": 0.4, "mun_nam": 0.2, "rosacea": 0.2, "viem_nang_long": 0.2}


def test_each_layer_shows_five_face_questions():
    for layer in LAYERS:
        assert len([q for q in CHIPS if q["layer"] == layer]) == 5, layer
    # Chỉ vùng mặt (Khoa, 20 và 27/12/2026): không hỏi ngực, lưng, chân tóc, da đầu.
    words = ("ngực", "lưng", "vai", "chân tóc", "da đầu", "gàu")
    assert not [q["id"] for q in BANK["questions"] if any(w in q["text"].lower() for w in words)]
    for q in BANK["questions"]:
        assert all(s in BANK["sources"] for v in q["source"].values() for s in v.split(",")), q["id"]


def test_new_sign_questions_are_typed_only_and_scar_warns():
    new = ["seo_cu", "do_nen", "mat_kho", "noi_thanh_duong", "tri_khong_do", "long_moc", "long_quap"]
    for qid in new:
        q = BANK["by_id"][qid]
        assert "layer" not in q, qid
        assert any(not s.startswith("UOC_LUONG") for s in q["source"].values()), qid
    assert "seo_cu" not in VALUES and {"do_nen", "mat_kho", "trang_diem"} <= set(VALUES)
    assert any(f["code"] == "seo" for f in redflags.check([], {"seo_cu": "co"}, {}))


def test_chat_only_asks_the_fifteen_chips():
    p = engine.prior(PROBS, BANK["classes"])
    facts = {"kem_tron": "co"}
    seen = set()
    while (q := engine.next_question(p, facts, BANK)) is not None:
        seen.add(q["id"])
        facts[q["id"]] = q["options"][0]["id"]
    assert seen == {q["id"] for q in CHIPS} - {"kem_tron"}


def test_weight_halves_the_evidence():
    q = BANK["by_id"]["khau_trang"]
    raw = q["p"]["mun_trung_ca"]
    assert q["likelihood"]["mun_trung_ca"][0] < raw[0] or raw[0] <= 0.5
    # P^0,5 rồi chuẩn hóa: tỉ số "có"/"không" bằng căn bậc hai của tỉ số gốc.
    lik = q["likelihood"]["mun_trung_ca"]
    assert abs(lik[0] / lik[1] - (raw[0] / raw[1]) ** 0.5) < 1e-9


def test_reader_reads_every_typed_only_question():
    assert {q["id"] for q in TYPED_ONLY} - {"seo_cu"} <= set(VALUES)


def test_answers_from_the_capture_screen_are_not_asked_again():
    facts = {"kem_tron": "khong", "thoi_gian": "1_6_thang", "khau_trang": "co", "retinoid": "khong"}
    out = step(StepIn(acne_type_probs=PROBS, screening=[], facts=facts, asked=0))
    assert out.question_id not in facts


def test_isotretinoin_warns_without_stopping():
    flags = redflags.check(facts={"isotretinoin": "co"})
    assert [f["level"] for f in flags if f["code"] == "isotretinoin"] == ["warn"]
    out = step(StepIn(acne_type_probs=PROBS, screening=[], facts={"isotretinoin": "co", "kem_tron": "khong"}, asked=0))
    assert not out.red_flag and any("isotretinoin" in w for w in out.warnings)
