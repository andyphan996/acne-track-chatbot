"""Một bước hội thoại, không giữ trạng thái: client gửi lại `facts` và `screening` mỗi lần."""
from typing import Literal

from pydantic import BaseModel, Field

from . import advice, engine, reader, redflags, safety
from .bank import UNKNOWN, load

BANK = load()
DISCLAIMER = safety.DISCLAIMER
NAMES = {
    "mun_trung_ca": "mụn trứng cá", "mun_nam": "mụn nấm", "viem_nang_long": "viêm nang lông",
    "mun_corticoid": "mụn liên quan corticoid/kem trộn", "rosacea": "rosacea (trứng cá đỏ)",
    "mun_ke": "mụn kê", "mun_thit": "mụn thịt", "mun_coc": "mụn cóc", "khac": "một tình trạng da khác",
}


class StepIn(BaseModel):
    acne_type_probs: dict[str, float]
    set_threshold: float = Field(engine.DEFAULT_SET_THRESHOLD, gt=0, lt=1)
    counts_by_type: dict[str, int] = {}
    screening: list[str] | None = None  # None = chưa sàng lọc; [] = không có dấu hiệu nào
    facts: dict[str, str] = {}
    notes: dict[str, str] = Field(default_factory=dict, max_length=len(reader.NOTES))
    question: str | None = Field(None, max_length=500)  # câu hỏi thêm của người dùng sau khi done
    question_screening: list[str] | None = None  # xác nhận dấu hiệu mới trong riêng câu hỏi thêm này
    reported: list[str] = []  # cờ đỏ người dùng tự kể trong tin nhắn và đã xác nhận (từ /dialogue/read)
    # Số câu đã hỏi người dùng (không tính câu sàng lọc). Một tin nhắn tự do có thể cho nhiều facts,
    # nên giới hạn 5 câu phải đếm câu đã hỏi, không đếm facts. None = coi như bằng số facts (cách cũ).
    asked: int | None = Field(None, ge=0)
    # "list": hỏi cả danh sách dấu hiệu cảnh báo trước (cách cũ, trang KH10).
    # "silent": không hiện danh sách; cờ đỏ chạy ngầm từ câu người dùng kể, thông tin bổ sung và ảnh.
    # Chỉ hỏi xác nhận đúng dấu hiệu đã phát hiện (ví dụ ảnh thấy nốt/nang).
    screening_mode: Literal["list", "silent"] = "list"


class Option(BaseModel):
    id: str
    label: str


class Possibility(BaseModel):
    id: str
    name: str
    prob: float
    change: float  # so với trước câu trả lời gần nhất


class StepOut(BaseModel):
    question_id: str | None = None
    next_question: str | None = None
    options: list[Option] = []
    multi_select: bool = False
    checked: list[str] = []  # câu sàng lọc: các ô nên tick sẵn (ảnh thấy nốt/nang), người dùng vẫn bỏ tick được
    probs: dict[str, float]
    acne_type_set: list[str]
    possibilities: list[Possibility] = []  # các loại >= 5%, cao đến thấp, để hiển thị
    done: bool = False
    red_flag: str | None = None
    warnings: list[str] = []
    answer: str | None = None
    citations: list[dict] = []
    suggestions: list[str] = []  # câu hỏi gợi ý sau khi có nhận định (không có khi gặp cờ đỏ)


def _validate(x: StepIn):
    for key, value in x.notes.items():
        if key not in reader.NOTES or value not in reader.NOTES[key][1]:
            raise ValueError("Ghi chú không hợp lệ.")
    for qid, value in x.facts.items():
        q = BANK["by_id"].get(qid)
        if q is None or value not in [o["id"] for o in q["options"]] + [UNKNOWN]:
            raise ValueError(f"câu trả lời không hợp lệ: {qid}={value}")
    if x.question_screening is not None and not x.question:
        raise ValueError("Thiếu câu hỏi cần xác nhận.")
    if bad := (set(x.screening or []) | set(x.reported) | set(x.question_screening or [])) - set(redflags.SCREENING_OPTIONS):
        raise ValueError(f"dấu hiệu không hợp lệ: {sorted(bad)}")


SHOW_FROM = 0.05


def _possibilities(p0, p, facts):
    before = engine.posterior(p0, dict(list(facts.items())[:-1]), BANK)
    return [Possibility(id=c, name=NAMES[c], prob=round(v, 4), change=round(v - before[c], 4))
            for c, v in sorted(p.items(), key=lambda t: -t[1]) if v >= SHOW_FROM]


def step(x: StepIn) -> StepOut:
    _validate(x)
    confirmed = set(x.screening or []) | set(x.reported) | set(x.question_screening or [])
    confirmed.update(k for k, v in x.notes.items() if v == "co" and k in redflags.SCREENING_OPTIONS)
    if x.notes.get("mun_boc") == "co" and x.facts.get("dau") == "co":
        confirmed.add("not_sung_dau")
    flags = redflags.check(confirmed, x.facts, x.counts_by_type)
    stops = [f for f in flags if f["level"] == "stop"]
    out = StepOut(probs={}, acne_type_set=[], warnings=[f["message"] for f in flags if f["level"] == "warn"])
    if stops:
        out.done, out.red_flag = True, stops[0]["code"]
        out.answer = safety.finalize([f["message"] for f in stops] + out.warnings,
                                     urgent=out.red_flag in {"tu_hai", "sjs_ten", "mat_do_dau"})
        return out
    # Khi M1 không đếm được tổn thương thì không tạo phân bố giả thay cho M3.
    # API cũ chỉ gửi xác suất, bỏ qua trường số lượng.
    no_lesions = "counts_by_type" in x.model_fields_set and not any(x.counts_by_type.values())
    if not no_lesions:
        p0 = engine.prior(x.acne_type_probs, BANK["classes"])
        p = engine.posterior(p0, x.facts, BANK)
        out.probs = {c: round(v, 4) for c, v in p.items()}
        out.acne_type_set = engine.prediction_set(p, x.set_threshold)
        out.possibilities = _possibilities(p0, p, x.facts)
    hinted = redflags.suggested(x.counts_by_type)
    if x.screening is None and (x.screening_mode == "list" or hinted):
        out.question_id, out.next_question, out.multi_select = "sang_loc", redflags.SCREENING_TEXT, True
        shown = redflags.SCREENING_OPTIONS if x.screening_mode == "list" else {k: redflags.SCREENING_OPTIONS[k] for k in hinted}
        out.options = [Option(id=k, label=v) for k, v in shown.items()]
        if x.screening_mode == "silent":
            out.next_question = ("Ảnh có vẻ có nốt hoặc nang lớn. Nếu đúng là bạn có dấu hiệu dưới đây, hãy giữ dấu tick. "
                                 "Nếu không, bỏ tick rồi bấm Xác nhận.")
        if no_lesions:
            out.next_question = "Chưa phát hiện tổn thương để phân loại trên ảnh này. " + out.next_question
        out.checked = hinted
        return out
    confident = not no_lesions and engine.can_conclude(p, x.facts, x.set_threshold)
    # Một tin nhắn tự do có thể cho nhiều facts cùng lúc, nên câu bắt buộc vẫn phải hỏi dù đã đủ 5.
    asked = x.asked if x.asked is not None else len(x.facts)
    enough = asked >= engine.MAX_QUESTIONS and all(m in x.facts for m in engine.MANDATORY)
    q = None if no_lesions or confident or enough else engine.next_question(p, x.facts, BANK)
    if q:
        out.question_id, out.next_question = q["id"], q["text"]
        out.options = [Option(**o) for o in q["options"]] + [Option(id=UNKNOWN, label="Không biết")]
        return out
    if x.question:
        # Không tự xem một từ khóa trong câu hỏi là dấu hiệu đã được xác nhận.
        suggested = [code for code in reader.keyword_flags(x.question) if code not in confirmed]
        if suggested and x.question_screening is None:
            out.question_id, out.multi_select = "xac_nhan", True
            out.next_question = "Bạn vừa nhắc đến một số dấu hiệu. Hãy chỉ giữ các ô đúng với bạn hiện tại."
            # Chế độ cờ đỏ ngầm: chỉ hỏi lại đúng dấu hiệu vừa nhắc, không hiện cả danh sách.
            shown = suggested if x.screening_mode == "silent" else redflags.SCREENING_OPTIONS
            out.options = [Option(id=k, label=redflags.SCREENING_OPTIONS[k]) for k in shown]
            out.checked = suggested
            return out
        out.done = True
        # Cảnh báo vừa xác nhận phải xuất hiện cả trong tin nhắn lưu lại.
        out.answer, out.citations = advice.answer_question(
            x.question, out.acne_type_set if confident else [], out.warnings if x.question_screening else []
        )
        out.suggestions = advice.suggestions(x.facts, x.notes)
        return out
    out.done = True
    out.suggestions = advice.suggestions(x.facts, x.notes)
    if no_lesions:
        out.answer = safety.finalize(out.warnings + [
            "Ảnh chưa cho thấy tổn thương để phân loại. Bạn có thể hỏi thêm về chăm sóc da nói chung."
        ])
        return out
    if confident and out.acne_type_set != ["khac"]:
        text = f"Các đặc điểm bạn mô tả nghiêng nhiều về {NAMES[out.acne_type_set[0]]}."
    elif confident:
        text = "Các đặc điểm không khớp rõ với loại mụn nào hệ thống nhận diện được."
    else:
        text = "Chưa đủ thông tin để phân biệt rõ."
    shown = ", ".join(f"{o.name} {o.prob:.0%}" for o in out.possibilities)
    text += f" Mức phù hợp ước tính: {shown}."
    care, out.citations = advice.care_advice(out.acne_type_set if confident else [], x.facts, x.notes)
    out.answer = safety.finalize([text] + out.warnings + care)
    return out
