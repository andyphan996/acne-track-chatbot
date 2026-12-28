"""Hội thoại của từng lần chụp. Chỉ ghi lại một lượt sau khi kiểm tra thành công."""

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from dialogue import advisor, reader, redflags
from dialogue.bank import LAYERS, UNKNOWN
from dialogue.step import BANK, NAMES, StepIn, step



class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    revision: int = Field(ge=0, strict=True)
    undo: bool = Field(False, strict=True)
    choices: list[str] | None = Field(None, max_length=len(redflags.SCREENING_OPTIONS))
    question: str | None = Field(None, min_length=1, max_length=500)
    # Chỉ gửi thông tin từ /dialogue/read sau khi người dùng xác nhận.
    facts: dict[str, str] = Field(default_factory=dict, max_length=20)
    reported: list[str] = Field(default_factory=list, max_length=len(redflags.SCREENING_OPTIONS))
    notes: dict[str, str] = Field(default_factory=dict, max_length=len(reader.NOTES))
    message: str | None = Field(None, max_length=1000)


def _notes(state: StepIn) -> list[dict]:
    values = state.notes.copy()
    for code in (state.screening or []) + state.reported:
        if code in reader.NOTES:
            values[code] = "co"
    items = []
    for key, value in values.items():
        name, label = reader.label(key, value)
        items.append({"id": key, "label": name, "value": value, "value_label": label})
    return items


# Thứ tự hỏi trên màn chụp ảnh: câu dễ trả lời trước. Câu không có trong danh sách giữ thứ tự của ngân hàng.
ORDER = ["thoi_gian", "vi_tri", "nhan_mun", "khong_doi", "tuoi", "mo_hoi", "noi_tiet", "do_bung", "cao_rau", "cham_mat",
         "kem_tron", "ngung_kem", "khang_sinh", "bpo_bha", "isotretinoin"]


def context_questions() -> list[dict]:
    """Ba lớp câu hỏi bổ sung trên màn chụp ảnh, lấy từ ngân hàng câu hỏi của hội thoại."""
    rank = {qid: i for i, qid in enumerate(ORDER)}
    groups = []
    for layer, name in LAYERS.items():
        chosen = [q for q in BANK["questions"] if q.get("layer") == layer]
        chosen.sort(key=lambda q: rank.get(q["id"], len(ORDER)))
        # "requires": chỉ hiện câu này khi câu trước đã chọn đúng đáp án (ví dụ ngừng kem khi có dùng kem trộn).
        items = [{"id": q["id"], "text": q["text"], "options": q["options"], "requires": q.get("requires", {})}
                 for q in chosen]
        groups.append({"id": layer, "name": name, "questions": items})
    return groups


def check_context(context: dict) -> dict:
    allowed = {q["id"]: {o["id"] for o in q["options"]} for g in context_questions() for q in g["questions"]}
    if not isinstance(context, dict) or any(
        not isinstance(v, str) or k not in allowed or v not in allowed[k] for k, v in context.items()
    ):
        raise HTTPException(422, "Thông tin bổ sung không hợp lệ.")
    needs = {q["id"]: q["requires"] for g in context_questions() for q in g["questions"]}
    return {k: v for k, v in context.items() if all(context.get(a) == b for a, b in needs[k].items())}


def context_items(state: dict) -> list[dict]:
    """Câu trả lời thuộc ba lớp ngữ cảnh (kể cả câu trả lời sau đó trong hội thoại), để hiển thị và in."""
    items = []
    for qid, value in state.get("facts", {}).items():
        q = BANK["by_id"].get(qid)
        if not q or "layer" not in q:
            continue
        label = next((o["label"] for o in q["options"] if o["id"] == value), "Không biết")
        items.append({"id": qid, "layer": q["layer"], "label": q["text"], "value": value, "value_label": label})
    return items


def respond(state: StepIn, vision: dict, before: str | None = None) -> dict:
    """Luật (step) quyết định trước. Câu hỏi thêm thì người tư vấn chọn lại tài liệu, nếu model đang chạy."""
    output = step(state).model_dump()
    fields = state.model_dump()
    output["answer"] = advisor.assess(vision, fields, output)
    return output | (advisor.consult(vision, fields, output, before) or {}) | {"question": state.question}


def start(vision: dict, context: dict | None = None) -> dict:
    # counts_by_type đã gộp cả ảnh nghiêng (backend.views.merge), nên nốt/nang chỉ thấy ở má vẫn được hỏi lại.
    counts = dict(vision["counts_by_type"])
    # Câu trả lời ở màn chụp ảnh vào thẳng facts: cập nhật Bayes và không bị hỏi lại.
    # Không tính vào giới hạn 5 câu (asked), vì người dùng đã trả lời trước khi trò chuyện.
    state = StepIn(
        acne_type_probs=vision["acne_type_probs"] if any(counts.values()) else {},
        counts_by_type=counts,
        facts=dict(context or {}),
        asked=0,
        screening_mode="silent",
    )
    return {
        "state": state.model_dump(),
        "output": respond(state, vision),
        "messages": [],
        "notes": [],
        "can_undo": False,
    }


def resume(vision: dict, dialogue: dict | None) -> dict:
    """Đọc cả bản ghi cũ chỉ có facts, screening, reported, asked và result."""
    if not dialogue:
        return start(vision)
    modern = {"state", "output", "messages"} <= dialogue.keys()
    if modern and "can_undo" in dialogue:
        return dialogue

    chat = start(vision)
    source = dialogue["state"] if modern else dialogue
    keys = ("facts", "screening", "reported", "asked", "notes", "question", "question_screening")
    fields = {k: source[k] for k in keys if k in source}
    try:
        state = StepIn(**(chat["state"] | fields))
        # Giữ câu trả lời đã lưu, nhưng mở lại bước sàng lọc bị bỏ qua ở bản cũ.
        if (
            modern
            and state.screening is not None
            and not state.question
            and dialogue["output"]["done"]
            and state.acne_type_probs
        ):
            output = dialogue["output"]
        else:
            output = step(state).model_dump()
    except ValueError:
        # Bản cũ nhận dữ liệu chưa kiểm chứng từ trình duyệt.
        return chat
    if modern:
        chat["messages"] = dialogue["messages"]
    chat.update(state=state.model_dump(), output=output, notes=_notes(state))
    return chat


def _percent(p: float) -> str:
    return f"{round(p * 100)}%"


def acknowledge(before: StepIn, after: StepIn, old: dict, new: dict) -> str | None:
    """Câu phản hồi sau một câu trả lời: đã ghi nhận gì và khả năng nào thay đổi đáng kể."""
    if new.get("red_flag"):
        return None  # lời khuyên khẩn đã là câu trả lời
    recorded = []
    for qid, value in after.facts.items():
        if before.facts.get(qid) == value:
            continue
        q = BANK["by_id"][qid]
        if value == UNKNOWN:
            recorded.append(f"{q['short']}: chưa rõ")
        else:
            recorded.append(f"{q['short']}: {next(o['label'] for o in q['options'] if o['id'] == value)}")
    for key, value in after.notes.items():
        if before.notes.get(key) != value:
            name, label = reader.label(key, value)
            recorded.append(f"{name}: {label}")
    parts = []
    if recorded:
        parts.append("Cảm ơn bạn. Mình ghi nhận: " + "; ".join(recorded) + ".")
    elif after.screening is not None and before.screening is None:
        parts.append("Cảm ơn bạn đã xác nhận.")
    if not new.get("done") and old.get("probs") and new.get("probs"):
        top = max(new["probs"], key=new["probs"].get)
        was, now = old["probs"].get(top, 0), new["probs"][top]
        name = NAMES.get(top, top)
        if top != max(old["probs"], key=old["probs"].get):
            parts.append(f"Hiện thông tin nghiêng nhiều hơn về {name} ({_percent(now)}).")
        elif abs(now - was) >= 0.03:
            verb = "tăng" if now > was else "giảm"
            parts.append(f"Khả năng {name} {verb} từ {_percent(was)} còn {_percent(now)}." if verb == "giảm"
                         else f"Khả năng {name} {verb} từ {_percent(was)} lên {_percent(now)}.")
    return " ".join(parts) or None


def advance(chat: dict, reply: Reply, vision: dict | None = None) -> None:
    if reply.undo:
        if reply.model_fields_set - {"revision", "undo"}:
            raise HTTPException(422, "Hãy gửi riêng yêu cầu quay lại.")
        if not chat.get("previous"):
            raise HTTPException(409, "Không có lượt trước để quay lại.")
        previous = chat.pop("previous")
        # Bản ghi cũ không lưu số tin nhắn: mỗi lượt khi đó gồm đúng hai tin.
        count = previous.pop("message_count", len(chat["messages"]) - 2)
        chat.update(previous, can_undo=False)
        del chat["messages"][count:]
        return
    current = chat["output"]
    state = StepIn(**chat["state"])
    before = state.model_copy(deep=True)
    if len(chat["messages"]) >= 60 and current.get("question_id") != "xac_nhan":
        raise HTTPException(409, "Phiên đã đạt giới hạn tin nhắn.")
    if current["done"]:
        if not reply.question or current.get("red_flag"):
            raise HTTPException(409, "Đã kết thúc hội thoại.")
        if (
            reply.choices is not None
            or reply.facts
            or reply.reported
            or reply.message
            or reply.notes
        ):
            raise HTTPException(422, "Hãy gửi riêng câu hỏi thêm.")
        state.question = reply.question
        text = state.question
    else:
        qid = current["question_id"]
        options = {o["id"]: o["label"] for o in current["options"]}
        choices = reply.choices
        if reply.question or (
            choices is not None
            and (not set(choices) <= options.keys() or len(set(choices)) != len(choices))
        ):
            raise HTTPException(422, "Lựa chọn không hợp lệ.")
        if current["multi_select"]:
            if choices is None or reply.facts or reply.reported or reply.message or reply.notes:
                raise HTTPException(422, "Hãy xác nhận các dấu hiệu bằng danh sách lựa chọn.")
            if qid == "sang_loc":
                state.screening = choices
            else:
                state.question_screening = choices
            text = ", ".join(options[x] for x in choices) or "Không có dấu hiệu nào"
        else:
            if choices is None and (reply.facts or reply.reported or reply.notes):
                state.facts.update(reply.facts)
                state.notes.update(reply.notes)
                state.reported = sorted(set(state.reported + reply.reported))
                text = reply.message or "Đã xác nhận thông tin"
            elif (
                choices
                and len(choices) == 1
                and not (reply.facts or reply.reported or reply.message or reply.notes)
            ):
                state.facts[qid] = choices[0]
                text = options[choices[0]]
            else:
                raise HTTPException(422, "Hãy chọn một câu trả lời.")
            if choices or reply.facts or reply.reported:
                state.asked = (state.asked or 0) + 1
    try:
        # Câu hỏi liền trước giúp hiểu câu nói tắt, ví dụ "còn buổi tối thì sao".
        output = respond(state, vision or {}, current.get("question"))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if output.get("question_id") != "xac_nhan":
        state.reported = sorted(set(state.reported) | set(state.question_screening or []))
        state.question = None
        state.question_screening = None
    count = len(chat["messages"])
    chat["messages"].extend(
        [
            {
                "role": "assistant",
                "text": current.get("answer") or current["next_question"],
                "citations": current.get("citations", []),
            },
            {"role": "user", "text": text},
        ]
    )
    if not current["done"] and (ack := acknowledge(before, state, current, output)):
        chat["messages"].append({"role": "assistant", "text": ack, "kind": "ack"})
    # Chỉ lưu một lượt trước, không nhân đôi lịch sử tin nhắn.
    previous = {key: chat[key] for key in ("state", "output", "notes")} | {"message_count": count}
    chat.update(
        output=output,
        state=state.model_dump(),
        notes=_notes(state),
        previous=previous,
        can_undo=True,
    )
