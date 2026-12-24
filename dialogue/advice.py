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


def care_advice(types):
    """Còn đúng 1 loại: lời khuyên của loại đó. Nhiều loại: chỉ lời khuyên chung (hình 5)."""
    docs = (rag.care(types[0]) if len(types) == 1 else []) + rag.care("chung")
    lines, cites = _cite(docs)
    return ["Gợi ý chăm sóc:"] + lines, cites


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
    docs = rag.search(question, set(types) | {"chung"} if len(types) == 1 else {"chung"}, k=2)
    docs = [d for d in docs if rag.has_lexical_match(question, [d])]
    if not docs:
        return safety.finalize([*warnings, safety.NO_INFO]), []
    lines, cites = _cite(docs)
    return safety.finalize([*warnings, *lines]), cites
