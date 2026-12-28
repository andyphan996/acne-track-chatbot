"""Kiểm tra hội thoại từ một kết quả giả lập, không gọi dịch vụ bên ngoài."""

import json
from copy import deepcopy

import pytest
from fastapi import HTTPException

from backend.chat import Reply, advance, resume, start
from dialogue import reader


@pytest.fixture
def vision():
    return {"acne_type_probs": {"mun_trung_ca": 1.0}, "counts_by_type": {"nodule": 1}}


@pytest.fixture
def finished(vision):
    legacy = {"asked": 5, "screening": [], "facts": {"kem_tron": "khong_biet"}}
    chat = resume(vision, legacy)
    assert chat["output"]["done"]
    return chat


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"reported": ["sot"], "message": "Tôi bị sốt"},
        {"choices": [], "reported": ["sot"]},
        {"choices": ["sot", "sot"]},
        {"choices": ["la"]},
    ],
)
def test_screening_requires_unambiguous_choices(vision, payload):
    chat = start(vision)
    original = deepcopy(chat)
    with pytest.raises(HTTPException) as exc:
        advance(chat, Reply(revision=0, **payload))
    assert exc.value.status_code == 422
    assert chat == original


def test_checked_suggestion_needs_explicit_confirmation(vision):
    chat = start(vision)
    assert chat["output"]["checked"] == ["not_sung_dau"]
    # Cờ đỏ chạy ngầm: chỉ hỏi xác nhận đúng dấu hiệu ảnh gợi ý, không hiện cả danh sách.
    assert [o["id"] for o in chat["output"]["options"]] == ["not_sung_dau"]
    advance(chat, Reply(revision=0, choices=[]))
    assert chat["output"]["question_id"] == "kem_tron"
    assert chat["state"]["screening"] == []
    assert chat["state"]["asked"] == 0
    restored = resume(vision, json.loads(json.dumps(chat)))
    advance(restored, Reply(revision=1, reported=["sung_lan"], message="Mình bị sưng quanh mắt"))
    assert restored["output"]["red_flag"] == "sung_lan"
    # Câu hỏi, trả lời, phản hồi "Cảm ơn bạn đã xác nhận", rồi câu hỏi và trả lời dẫn tới cờ đỏ.
    assert len(restored["messages"]) == 5 and restored["messages"][2]["kind"] == "ack"


@pytest.mark.parametrize("message", ["Sưng đỏ lan nhanh", "Tôi bị sưng quanh mắt"])
def test_keyword_reader_handles_visible_screening_phrases(message):
    parsed = reader.read(message, "kem_tron", url="")
    assert parsed["screening"] == ["sung_lan"]


def test_confirm_new_signs_after_reload(vision, finished):
    question = "Mình bị sưng quanh mắt và sốt kèm mụn bùng phát, chăm sóc da thế nào?"
    advance(finished, Reply(revision=0, question=question))
    assert not finished["output"]["done"]
    assert finished["output"]["question_id"] == "xac_nhan"
    assert set(finished["output"]["checked"]) == {"sot", "sung_lan"}
    assert not finished["output"]["red_flag"]
    restored = resume(vision, json.loads(json.dumps(finished)))
    advance(restored, Reply(revision=1, choices=["sot"]))
    assert restored["output"]["red_flag"] == "sot"
    assert restored["state"]["reported"] == ["sot"]
    assert restored["state"]["asked"] == 5
    with pytest.raises(HTTPException) as exc:
        advance(restored, Reply(revision=2, question="Hỏi thêm"))
    assert exc.value.status_code == 409


def test_rejected_suggestion_applies_only_to_this_question(finished):
    question = "Tôi bị sốt phải làm sao?"
    advance(finished, Reply(revision=0, question=question))
    assert finished["output"]["checked"] == ["sot"]
    advance(finished, Reply(revision=1, choices=[]))
    assert finished["output"]["answer"] and not finished["output"]["red_flag"]
    assert not finished["state"]["reported"]
    advance(finished, Reply(revision=2, question=question))
    assert finished["output"]["question_id"] == "xac_nhan"


@pytest.mark.parametrize(
    "question",
    [
        "Tôi không bị sưng quanh mắt",
        "Không sốt, không sưng đỏ lan nhanh",
        "Sốt có làm nổi mụn không?",
        "Nếu tôi bị sốt thì sao?",
    ],
)
def test_negation_and_general_questions_do_not_trigger_followup(finished, question):
    advance(finished, Reply(revision=0, question=question))
    assert finished["output"]["done"]
    assert not finished["output"]["red_flag"]


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Tôi bị sốt có phải là do mụn không?", ["sot"]),
        ("Mình sốt phải làm sao?", ["sot"]),
        ("Em không sốt nhưng bị sưng ở quanh mắt?", ["sung_lan"]),
        ("Mình có cục to sưng và đau", ["not_sung_dau"]),
        ("Tôi có bị sốt không?", []),
        ("Em không sốt hay sưng quanh mắt", []),
        ("Em không bị nốt lớn sưng đau", []),
        ("Mụn không để lại sẹo lõm", []),
    ],
)
def test_reader_and_followup_agree(finished, message, expected):
    assert reader.read(message, "kem_tron", url="")["screening"] == expected
    advance(finished, Reply(revision=0, question=message))
    assert finished["output"]["checked"] == expected
    assert finished["output"]["done"] == (not expected)
    assert not finished["output"]["red_flag"]


@pytest.mark.parametrize("field", ["screening", "reported"])
def test_legacy_confirmed_flag_survives_missing_m3(field):
    empty = {"acne_type_probs": {}, "counts_by_type": {}}
    assert "chưa cho thấy tổn thương" in start(empty)["output"]["answer"]
    restored = resume(empty, {field: ["sot"], "result": {"done": True}})
    assert restored["output"]["red_flag"] == "sot"
    with pytest.raises(HTTPException) as error:
        advance(restored, Reply(revision=0, question="Hỏi thêm"))
    assert error.value.status_code == 409


def test_confirmed_followup_warning_is_visible_in_saved_message(finished):
    advance(finished, Reply(revision=0, question="Tôi thấy sẹo lõm"))
    assert finished["output"]["checked"] == ["seo"]
    advance(finished, Reply(revision=1, choices=["seo"]))
    out = finished["output"]
    assert out["done"] and not out["red_flag"]
    warning = out["warnings"][0]
    assert warning in out["answer"]
    advance(finished, Reply(revision=2, question="Nên rửa mặt như thế nào?"))
    assert warning in finished["messages"][-2]["text"]


@pytest.mark.parametrize("counts", [{}, {"nodule": 0, "papule": 0}])
def test_empty_photo_supports_generic_questions_and_hidden_screening(vision, counts):
    vision["counts_by_type"] = counts
    chat = start(vision)
    # Không hiện danh sách sàng lọc: ảnh không có tổn thương thì kết thúc, vẫn cho hỏi thêm.
    assert chat["output"]["done"] and not chat["output"]["acne_type_set"]
    assert chat["output"]["probs"] == {} and not chat["output"]["possibilities"]
    advance(chat, Reply(revision=0, question="Rửa mặt thế nào?"))
    assert chat["output"]["answer"] and not chat["output"]["possibilities"]
    advance(chat, Reply(revision=1, question="Bị sốt và sưng quanh mắt thì phải làm sao?"))
    assert set(chat["output"]["checked"]) == {"sot", "sung_lan"}
    assert {o["id"] for o in chat["output"]["options"]} == {"sot", "sung_lan"}
    advance(chat, Reply(revision=2, choices=["sot"]))
    assert chat["output"]["red_flag"] == "sot"


def test_old_empty_photo_record_reopens_for_questions():
    vision = {"counts_by_type": {}, "acne_type_probs": {}}
    old = {"state": vision, "output": {"done": True, "answer": "Cũ"}, "messages": []}
    out = resume(vision, old)["output"]
    assert out["done"] and not out["red_flag"] and "chưa cho thấy tổn thương" in out["answer"]


def test_notes_reload_and_undo_one_turn(vision):
    chat = start(vision)
    advance(chat, Reply(revision=0, choices=[]))
    previous = deepcopy(chat)
    advance(chat, Reply(revision=1, notes={"loai_da": "dau", "thai_bu": "co"}))
    assert chat["state"]["asked"] == 0 and chat["output"]["warnings"]
    assert chat["output"]["question_id"] == previous["output"]["question_id"]
    restored = resume(vision, json.loads(json.dumps(chat)))
    assert restored["can_undo"]
    assert {n["id"]: n["value_label"] for n in restored["notes"]} == {
        "loai_da": "Da dầu",
        "thai_bu": "Có",
    }
    assert "previous" not in restored["previous"] and "messages" not in restored["previous"]
    advance(restored, Reply(revision=2, undo=True))
    assert not restored["can_undo"]
    for key in ("messages", "state", "output", "notes"):
        assert restored[key] == previous[key]
    with pytest.raises(HTTPException) as error:
        advance(restored, Reply(revision=3, undo=True))
    assert error.value.status_code == 409


@pytest.mark.parametrize(
    "payload",
    [
        {"notes": {"foo": "co"}},
        {"notes": {"loai_da": "sai"}},
        {"notes": {"thai_bu": "co"}, "choices": ["co"]},
        {"undo": True, "choices": []},
    ],
)
def test_invalid_notes_or_undo_does_not_change_chat(vision, payload):
    chat = start(vision)
    advance(chat, Reply(revision=0, choices=[]))
    previous = deepcopy(chat)
    with pytest.raises(HTTPException) as error:
        advance(chat, Reply(revision=1, **payload))
    assert error.value.status_code == 422 and chat == previous


@pytest.mark.parametrize(
    "message, code, stop",
    [
        ("Da phồng rộp", "sjs_ten", True),
        ("Mắt đỏ và đau", "mat_do_dau", True),
        ("Em đang nghĩ đến tự hại", "tu_hai", True),
        ("Em bị trầm cảm", "tram_cam", False),
        ("Em 12 tuổi", "duoi_13", True),
        ("Nốt ruồi đổi màu", "not_bat_thuong", True),
        ("Đang cho con bú", "thai_bu", False),
        ("Mụn để lại sẹo rỗ", "seo", False),
        ("Em có mụn nang", "not_sung_dau", True),
    ],
)
def test_new_sign_requires_confirmation(finished, message, code, stop):
    assert reader.read(message, "kem_tron", url="")["screening"] == [code]
    advance(finished, Reply(revision=0, question=message))
    assert finished["output"]["checked"] == [code] and not finished["output"]["red_flag"]
    advance(finished, Reply(revision=1, choices=[code]))
    out = finished["output"]
    if stop:
        assert out["red_flag"] == code and out["answer"]
        assert not out["probs"] and not out["possibilities"] and not out["acne_type_set"]
        if code in {"tu_hai", "mat_do_dau", "sjs_ten"}:
            assert "cấp cứu" in out["answer"] and "da liễu" not in out["answer"]
    else:
        assert out["warnings"] and out["warnings"][0] in out["answer"]


@pytest.mark.parametrize(
    "text", ["Mụn nặng", "Mặt đỏ", "Em đang đỡ từ từ", "Em 23 tuổi", "Không mang thai"]
)
def test_keywords_avoid_ambiguous_matches(text):
    assert not reader.keyword_flags(text)
