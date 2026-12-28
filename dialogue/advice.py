"""Ghép lời khuyên có trích dẫn. Chỉ trích từ kho tài liệu, không tự sinh nội dung y khoa."""
from . import rag, reader, safety


def _refs(docs):
    """Danh sách nguồn không trùng, và số thứ tự của từng nguồn."""
    urls = {}
    for d in docs:
        urls.setdefault(d["source"], d["url"])
    number = {s: i for i, s in enumerate(urls, 1)}
    return [{"n": number[s], "source": s, "url": u} for s, u in urls.items()], number


def told_as(key, value):
    """Cách nói ngắn về một điều người dùng đã kể, ví dụ "vết thâm do mụn", "da dầu"."""
    name, answer = reader.label(key, value)
    if key in reader.BANK["by_id"]:
        name = reader.BANK["by_id"][key]["short"]
    text = name if value == "co" else answer if key == "loai_da" else f"{name}: {answer}"
    if safety.violations(text):  # tên hoạt chất: bộ lọc đầu ra sẽ bỏ cả dòng, mất luôn lời khuyên đi kèm
        text = "đang dùng sản phẩm trị mụn"
    return text[0].lower() + text[1:]


def cite(docs, facts=None, notes=None):
    """Mỗi đoạn một dòng kèm số nguồn. Đoạn hợp với điều người dùng đã kể thì nói rõ vì điều gì."""
    cites, number = _refs(docs)
    told = rag.by_priority({**(facts or {}), **(notes or {})})
    lines = []
    for d in docs:
        why = next((told_as(k, v) for k, v in told if f"{k}={v}" in d.get("khi", [])), None)
        lines.append(f"- {f'(Bạn kể: {why}) ' if why else ''}{d['text']} [{number[d['source']]}]")
    return lines, cites


def care_advice(types, facts=None, notes=None):
    """Còn đúng 1 loại: lời khuyên của loại đó. Nhiều loại: chỉ lời khuyên chung (hình 5).

    Thêm tối đa 4 đoạn gắn với điều người dùng đã kể (ví dụ hay trang điểm, đeo khẩu trang)."""
    base = (rag.care(types[0]) if len(types) == 1 else []) + rag.care("chung")
    extra = rag.personal(facts or {}, notes or {}, skip=base)
    lines, cites = cite(extra + base, facts, notes)
    out = ["Liên quan tới điều bạn đã kể:"] + lines[: len(extra)] if extra else []
    return out + ["Gợi ý chăm sóc:"] + lines[len(extra):], cites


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
            lines, cites = cite(rag.care("mun_corticoid"))
            parts += lines
        return safety.finalize([*warnings, *parts]), cites
    allowed = (set(types) if len(types) == 1 else set()) | rag.named_types(question) | {"chung"}
    # Lọc trên 8 đoạn rồi mới lấy 2: đoạn đúng có thể đứng sau vài đoạn chỉ trùng từ chung.
    docs = [d for d in rag.search(question, allowed, k=8) if rag.has_lexical_match(question, [d])][:2]
    if not docs:
        return safety.finalize([*warnings, safety.NO_INFO]), []
    lines, cites = cite(docs)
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
