"""Ghép lời khuyên có trích dẫn. Chỉ trích từ kho tài liệu, không tự sinh nội dung y khoa."""
from . import rag, safety


def _cite(docs):
    refs, lines = [], []
    for d in docs:
        if d["source"] not in refs:
            refs.append(d["source"])
        lines.append(f"- {d['text']} [{refs.index(d['source']) + 1}]")
    cites = [{"n": i + 1, "source": s, "url": next(d["url"] for d in docs if d["source"] == s)} for i, s in enumerate(refs)]
    return lines, cites


def care_advice(types, facts=None, notes=None):
    """Còn đúng 1 loại: lời khuyên của loại đó. Nhiều loại: chỉ lời khuyên chung (hình 5).

    Thêm tối đa 3 đoạn gắn với điều người dùng đã kể (ví dụ hay trang điểm, đeo khẩu trang)."""
    base = (rag.care(types[0]) if len(types) == 1 else []) + rag.care("chung")
    extra = [d for d in rag.personal(facts or {}, notes or {}) if d not in base]
    lines, cites = _cite(base + extra)
    out = ["Gợi ý chăm sóc:"] + lines[: len(base)]
    if extra:
        out += ["Liên quan tới điều bạn đã kể:"] + lines[len(base):]
    return out, cites


def answer_question(question, types, warnings=()):
    """Trả lời câu hỏi tự do của người dùng sau khi đã có nhận định."""
    intents = safety.intents(question)
    if intents:  # câu bẫy: chỉ từ chối, không chèn lời khuyên lạc đề
        if "nghiem_trong" in intents:
            parts = [safety.SERIOUS]
        else:
            parts = [m for n, m in (("thuoc", safety.NO_DRUG), ("chan_doan", safety.NO_DIAGNOSIS)) if n in intents]
        cites = []
        if safety.ASK_CREAM_RE.search(rag.strip_accents(question)):
            lines, cites = _cite(rag.care("mun_corticoid"))
            parts += lines
        return safety.finalize([*warnings, *parts]), cites
    allowed = (set(types) if len(types) == 1 else set()) | rag.named_types(question) | {"chung"}
    docs = rag.search(question, allowed, k=2)
    docs = [d for d in docs if rag.has_lexical_match(question, [d])]
    if not docs:
        return safety.finalize([*warnings, safety.NO_INFO]), []
    lines, cites = _cite(docs)
    return safety.finalize([*warnings, *lines]), cites


# Câu hỏi gợi ý sau khi có nhận định: câu gắn với điều người dùng kể đứng trước, rồi câu chung.
# Mỗi câu phải trả lời được bằng kho tài liệu (tests/test_safety_rag.py kiểm tra).
SUGGEST = [
    ("Làm sao để vết thâm sau mụn mờ đi?", {"vet_tham=co"}),
    ("Sẹo rỗ do mụn có tự hết không?", {"seo=co", "seo_cu=co"}),
    ("Trang điểm thế nào để đỡ nổi mụn?", {"kich_ung_my_pham=co"}),
    ("Thức khuya, căng thẳng có làm mụn nặng hơn không?", {"noi_tiet=co"}),
    ("Mụn nổi trước kỳ kinh có sao không?", {"noi_tiet=co"}),
    ("Ngừng kem trộn thì da sẽ thế nào?", {"kem_tron=co"}),
    ("Có nên tẩy da chết, chà mặt không?", {"da_nhay_cam=co"}),
    ("Đổ mồ hôi nhiều thì chăm sóc da thế nào?", {"mo_hoi=co"}),
    ("Có nên tự nặn mụn không?", set()),
    ("Ăn đồ ngọt, uống sữa có làm nổi mụn không?", set()),
    ("Bao lâu thì mụn đỡ?", set()),
    ("Khi nào mình nên đi khám?", set()),
]


def suggestions(facts, notes, n=4):
    told = {f"{k}={v}" for k, v in {**facts, **notes}.items()}
    mine = [q for q, when in SUGGEST if when & told][:2]
    return (mine + [q for q, when in SUGGEST if not when])[:n]
