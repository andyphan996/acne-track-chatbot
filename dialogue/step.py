"""Một bước hội thoại, không giữ trạng thái: client gửi lại `facts` và `screening` mỗi lần."""
from pydantic import BaseModel, Field

from . import advice, engine, redflags, safety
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
    question: str | None = Field(None, max_length=500)  # câu hỏi thêm của người dùng sau khi done
    reported: list[str] = []  # cờ đỏ người dùng tự kể trong tin nhắn và đã xác nhận (từ /dialogue/read)
    # Số câu đã hỏi người dùng (không tính câu sàng lọc). Một tin nhắn tự do có thể cho nhiều facts,
    # nên giới hạn 5 câu phải đếm câu đã hỏi, không đếm facts. None = coi như bằng số facts (cách cũ).
    asked: int | None = Field(None, ge=0)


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


def _validate(x: StepIn):
    for qid, value in x.facts.items():
        q = BANK["by_id"].get(qid)
        if q is None or value not in [o["id"] for o in q["options"]] + [UNKNOWN]:
            raise ValueError(f"câu trả lời không hợp lệ: {qid}={value}")
    if bad := (set(x.screening or []) | set(x.reported)) - set(redflags.SCREENING):
        raise ValueError(f"dấu hiệu không hợp lệ: {sorted(bad)}")


SHOW_FROM = 0.05


def _possibilities(p0, p, facts):
    before = engine.posterior(p0, dict(list(facts.items())[:-1]), BANK)
    return [Possibility(id=c, name=NAMES[c], prob=round(v, 4), change=round(v - before[c], 4))
            for c, v in sorted(p.items(), key=lambda t: -t[1]) if v >= SHOW_FROM]


def step(x: StepIn) -> StepOut:
    _validate(x)
    p0 = engine.prior(x.acne_type_probs, BANK["classes"])
    p = engine.posterior(p0, x.facts, BANK)
    flags = redflags.check(sorted(set(x.screening or []) | set(x.reported)), x.facts, x.counts_by_type)
    stops = [f for f in flags if f["level"] == "stop"]
    out = StepOut(probs={c: round(v, 4) for c, v in p.items()},
                  acne_type_set=engine.prediction_set(p, x.set_threshold),
                  possibilities=_possibilities(p0, p, x.facts),
                  warnings=[f["message"] for f in flags if f["level"] == "warn"])
    if stops:
        out.done, out.red_flag = True, stops[0]["code"]
        out.answer = safety.finalize([f["message"] for f in stops] + out.warnings)
        return out
    if x.screening is None:
        out.question_id, out.next_question, out.multi_select = "sang_loc", redflags.SCREENING_TEXT, True
        out.options = [Option(id=k, label=v) for k, v in redflags.SCREENING.items()]
        out.checked = redflags.suggested(x.counts_by_type)
        return out
    confident = engine.can_conclude(p, x.facts, x.set_threshold)
    # Một tin nhắn tự do có thể cho nhiều facts cùng lúc, nên câu bắt buộc vẫn phải hỏi dù đã đủ 5.
    asked = x.asked if x.asked is not None else len(x.facts)
    enough = asked >= engine.MAX_QUESTIONS and all(m in x.facts for m in engine.MANDATORY)
    q = None if confident or enough else engine.next_question(p, x.facts, BANK)
    if q:
        out.question_id, out.next_question = q["id"], q["text"]
        out.options = [Option(**o) for o in q["options"]] + [Option(id=UNKNOWN, label="Không biết")]
        return out
    out.done = True
    if x.question:
        out.answer, out.citations = advice.answer_question(x.question, out.acne_type_set if confident else [])
        return out
    if confident and out.acne_type_set != ["khac"]:
        text = f"Các đặc điểm bạn mô tả nghiêng nhiều về {NAMES[out.acne_type_set[0]]}."
    elif confident:
        text = "Các đặc điểm không khớp rõ với loại mụn nào hệ thống nhận diện được."
    else:
        text = "Chưa đủ thông tin để phân biệt rõ."
    shown = ", ".join(f"{o.name} {o.prob:.0%}" for o in out.possibilities)
    text += f" Mức phù hợp ước tính: {shown}."
    care, out.citations = advice.care_advice(out.acne_type_set if confident else [])
    out.answer = safety.finalize([text] + out.warnings + care)
    return out
