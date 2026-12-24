"""Hội thoại của từng lần chụp. Chỉ ghi lại một lượt sau khi kiểm tra thành công."""

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from dialogue import reader, redflags
from dialogue.step import StepIn, step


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


def start(vision: dict) -> dict:
    state = StepIn(
        acne_type_probs=vision["acne_type_probs"] if any(vision["counts_by_type"].values()) else {},
        counts_by_type=vision["counts_by_type"],
        asked=0,
    )
    return {
        "state": state.model_dump(),
        "output": step(state).model_dump(),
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


def advance(chat: dict, reply: Reply) -> None:
    if reply.undo:
        if reply.model_fields_set - {"revision", "undo"}:
            raise HTTPException(422, "Hãy gửi riêng yêu cầu quay lại.")
        if not chat.get("previous"):
            raise HTTPException(409, "Không có lượt trước để quay lại.")
        chat.update(chat.pop("previous"), can_undo=False)
        del chat["messages"][-2:]
        return
    current = chat["output"]
    state = StepIn(**chat["state"])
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
        output = step(state).model_dump()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if output.get("question_id") != "xac_nhan":
        state.reported = sorted(set(state.reported) | set(state.question_screening or []))
        state.question = None
        state.question_screening = None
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
    # Chỉ lưu một lượt trước, không nhân đôi lịch sử tin nhắn.
    previous = {key: chat[key] for key in ("state", "output", "notes")}
    chat.update(
        output=output,
        state=state.model_dump(),
        notes=_notes(state),
        previous=previous,
        can_undo=True,
    )
