"""Người tư vấn: model trên máy suy luận, mã lệnh phát biểu.

Khác với `reader.py` (bản fine-tune, chỉ đổi chữ thành JSON), phần này dùng Qwen3-4B gốc. Model đọc hồ sơ và tài liệu rồi
quyết định câu hỏi hỏi về điều gì và đoạn nào trả lời đúng. Lời người dùng đọc được do mã
lệnh ghép từ số liệu của hồ sơ và nguyên văn đoạn tài liệu.

Không để model tự viết lời khuyên: khi thử (28/12/2026), Qwen3-4B khuyên "nên ngừng dùng kem trộn" trong khi tài liệu dặn
không tự ngừng, và bịa rằng cà phê gây kích ứng da, dù đã có system prompt và bộ lọc trùng từ.

Đặt ADVISOR_URL (llama.cpp server) để bật. Không có hoặc lỗi thì `consult` trả None và câu trả lời theo luật được giữ nguyên.
"""
import json
import os
import re
from threading import BoundedSemaphore

from . import advice, llm, rag, safety

URL = os.environ.get("ADVISOR_URL", "").rstrip("/")
TIMEOUT = float(os.environ.get("ADVISOR_TIMEOUT", "90"))
MAX_POINTS = 3

SYSTEM = """Bạn là người tư vấn chăm sóc da mụn trên mặt của ứng dụng AcneTrack, đang chuẩn bị câu trả lời cho một người dùng. Bạn không phải bác sĩ.
Nhiệm vụ: hiểu người dùng cần gì, xem hồ sơ của họ, rồi chọn những tài liệu trả lời đúng và có ích nhất cho riêng họ.

Suy luận theo thứ tự:
1. "hoi_ve": điều cụ thể được hỏi, vài từ. Ví dụ hỏi "ăn mì cay có nổi mụn không" thì hoi_ve là "ăn cay".
2. "suy_luan": một câu ngắn: tài liệu nào nói đúng về điều đó, hoặc không có tài liệu nào.
3. "chon": số của các tài liệu trả lời đúng điều được hỏi, đoạn quan trọng nhất đứng trước, tối đa 3.

Quy tắc chọn:
- Tài liệu phải nói về chính điều được hỏi. Cùng nhắc tới mụn, ăn uống hay kem bôi thì chưa đủ.
- Hỏi về một món, một sản phẩm hay một cách làm mà không tài liệu nào nhắc tới: "chon" là [].
- Hỏi về chính tình trạng của họ ("mụn mình có nặng không"): chọn tài liệu bắt đầu bằng "Kết quả của người dùng".
- Có "CÂU HỎI TRƯỚC" thì dùng nó để hiểu câu hỏi nói tắt.
- Hỏi chung về cách chữa lành, phòng tái phát, nên làm gì: chọn tài liệu hợp với hồ sơ nhất.
- Không suy đoán, không dùng kiến thức ngoài tài liệu."""
# Hai ví dụ ngắn: một câu trả lời được, một câu trông giống nhưng tài liệu không nhắc tới.
SHOTS = [
    ("HỒ SƠ\n(khong co)\n\nTÀI LIỆU\n[1] Một số nghiên cứu cho thấy uống sữa bò có thể liên quan đến việc nổi mụn nhiều hơn.\n"
     "[2] Căng thẳng có thể làm mụn đang có nặng hơn.\n\nCÂU HỎI: uống nước dừa có nổi mụn không",
     {"hoi_ve": "uống nước dừa", "suy_luan": "Tài liệu 1 nói về sữa bò, không nói về nước dừa; không có tài liệu nào phù hợp.", "chon": []}),
    ("HỒ SƠ\nnoi_tiet: nổi khi căng thẳng, thức khuya = Có\n\nTÀI LIỆU\n[1] Mụn không lây.\n"
     "[2] Căng thẳng có thể làm mụn đang có nặng hơn.\n\nCÂU HỎI: dạo này áp lực thi cử có làm mặt tệ hơn không",
     {"hoi_ve": "áp lực, căng thẳng", "suy_luan": "Tài liệu 2 nói đúng về căng thẳng, và hồ sơ ghi mụn nổi khi căng thẳng.", "chon": [2]}),
]
SUGGESTED = {q for q, _ in advice.SUGGEST}
# Máy chủ model chạy CPU: một câu một lúc, câu thứ hai dùng ngay câu trả lời theo luật.
_BUSY = BoundedSemaphore(1)

SEVERITY = {"nhe": "nhẹ", "trung_binh": "trung bình", "nang": "nặng", "rat_nang": "rất nặng"}
LESIONS = {"comedone": "nhân mụn", "papule": "sẩn viêm (nốt đỏ)", "pustule": "mụn mủ", "nodule": "nốt hoặc nang lớn"}
REGIONS = {"tran": "trán", "ma_trai": "má trái", "ma_phai": "má phải", "mui": "mũi", "cam": "cằm"}


# Câu nói tắt, phải có câu liền trước mới hiểu được: "còn buổi tối thì sao", "vậy bao lâu", "nó có hại không".
_SHORTHAND = re.compile(r"^(còn|thế|vậy|rồi|nếu vậy|nếu thế|tại sao|vì sao|sao)\b|\b(nó|cái đó|cái này|cái kia|như vậy|như thế|loại đó|món đó)\b")

NO_LESIONS = "Ảnh của bạn chưa cho thấy nốt mụn rõ, nên chưa ước tính được mức độ."


def told(facts: dict, notes: dict) -> dict[str, str]:
    """Điều người dùng đã kể mà kho có lời khuyên đi kèm: {mã: cách nói}, điều quan trọng đứng trước."""
    return {k: advice.told_as(k, v) for k, v in rag.by_priority({**facts, **notes}) if f"{k}={v}" in rag.TOLD}


def findings(vision: dict) -> str:
    """Kết quả ảnh, nói bằng câu. Chỉ có số đếm được, không thêm nhận xét."""
    counts = {k: v for k, v in (vision.get("counts_by_type") or {}).items() if v}
    if not counts:
        return NO_LESIONS if vision.get("counts_by_type") else ""
    out = ["Ảnh của bạn có khoảng " + ", ".join(f"{v} {LESIONS.get(k, k)}" for k, v in counts.items()) + "."]
    if vision.get("severity") in SEVERITY:
        out.append(f"Mức độ ước tính từ ảnh: {SEVERITY[vision['severity']]}.")
    regions = vision.get("counts_by_region") or {}
    top = max(regions, key=regions.get, default=None)
    if top and regions[top] > sum(regions.values()) / 3:
        out.append(f"Mụn tập trung nhiều nhất ở {REGIONS.get(top, top)}.")
    return " ".join(out)


def passages(question: str, types, facts: dict, notes: dict, limit=8) -> list[dict]:
    """Tài liệu ứng viên. Chưa qua cổng trùng từ: model xét nghĩa của từng đoạn."""
    allowed = (set(types) if len(types) == 1 else set()) | rag.named_types(question) | {"chung"}
    docs = rag.search(question, allowed, k=limit - 2)
    # Câu hỏi chung ("làm sao để không bị lại") cần cả đoạn hợp với hồ sơ.
    return docs + rag.personal(facts, notes, limit=2, skip=docs)


def prompt(case: str, docs: list[dict], question: str, before: str | None = None) -> str:
    lines = "\n".join(f"[{i}] {d['text']}" for i, d in enumerate(docs, 1))
    asked = (f"CÂU HỎI TRƯỚC: {before}\n" if before else "") + f"CÂU HỎI: {question}"
    body = f"HỒ SƠ\n{case or '(khong co)'}\n\nTÀI LIỆU\n{lines}\n\n{asked}".replace("<|", "< |")
    turn = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    out = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
    for user, answer in SHOTS:
        out += turn.replace("{}", user) + json.dumps(answer, ensure_ascii=False) + "<|im_end|>\n"
    return out + turn.replace("{}", body)


def shorthand(question: str) -> bool:
    q = question.strip().lower()
    return len(q.split()) <= 4 or bool(_SHORTHAND.search(q))


def schema(n_docs: int) -> dict:
    """Khuôn đầu ra: model chỉ chọn được số tài liệu có thật."""
    return {
        "type": "object",
        "properties": {
            "hoi_ve": {"type": "string", "maxLength": 60},
            "suy_luan": {"type": "string", "maxLength": 220},
            "chon": {"type": "array", "maxItems": MAX_POINTS, "items": {"enum": list(range(1, n_docs + 1))}},
        },
        "required": ["hoi_ve", "suy_luan", "chon"],
    }


def parse(raw: str | None, docs: list[dict]) -> list[dict] | None:
    """Các đoạn được chọn; [] = kho không có; None = đầu ra không dùng được."""
    try:
        data = json.loads(raw or "")
        picked = [docs[i - 1] for i in dict.fromkeys(data["chon"]) if type(i) is int and 1 <= i <= len(docs)]
        # Model có lúc viết "không có tài liệu nào nói về nước muối" rồi vẫn chọn đoạn gần giống. Tin lời suy luận.
        if re.match(r"(câu hỏi không liên quan|không có tài liệu nào)", str(data["suy_luan"]).strip().lower()):
            return []
        return picked[:MAX_POINTS]
    except (ValueError, KeyError, TypeError):
        return None


def choose(vision, facts, notes, types, question, before=None, url=None) -> list[dict] | None:
    docs = passages(question, types, facts, notes)
    found = findings(vision)
    if found:
        docs.append({"id": "ho_so", "text": "Kết quả của người dùng: " + found})
    if not docs:
        return []
    case = "\n".join(filter(None, [found, *(f"- {v}" for v in told(facts, notes).values())]))
    if not _BUSY.acquire(blocking=False):
        return None
    try:
        raw = llm.complete(prompt(case, docs, question, before), URL if url is None else url,
                           schema=schema(len(docs)), n_predict=220, timeout=TIMEOUT)
    finally:
        _BUSY.release()
    return parse(raw, docs)


def consult(vision: dict, state: dict, output: dict, before: str | None = None, url: str | None = None) -> dict | None:
    """Trả lời câu hỏi thêm: {"answer", "citations"}, hoặc None để giữ câu trả lời theo luật."""
    question = state.get("question")
    url = URL if url is None else url
    if not url or not question or not output.get("done") or output.get("red_flag") or safety.intents(question):
        return None  # cờ đỏ và câu xin thuốc, xin chẩn đoán luôn do luật trả lời
    facts, notes = state.get("facts") or {}, state.get("notes") or {}
    # Câu trước không liên quan làm model bỏ sót: hỏi nặn mụn rồi hỏi đồ ngọt thì nó chọn [].
    before = before if shorthand(question) else None
    picked = choose(vision, facts, notes, output.get("acne_type_set") or [], question, before, url)
    if picked is None or (not picked and question in SUGGESTED):
        return None  # câu gợi ý sẵn chắc chắn có trong kho: giữ câu trả lời theo luật
    warnings = output.get("warnings", []) if state.get("question_screening") else []
    if not picked:
        return {"answer": safety.finalize([*warnings, safety.NO_INFO]), "citations": []}
    docs = [d for d in picked if d["id"] != "ho_so"]
    own = [findings(vision)] if len(docs) < len(picked) else []
    lines, cites = advice.cite(docs, facts, notes)
    return {"answer": safety.finalize([*warnings, *own, *lines]), "citations": cites}


def assess(vision: dict, state: dict, output: dict) -> str:
    """Nhận định cuối, mở đầu bằng kết quả ảnh của chính người dùng. Không cần model."""
    found = findings(vision)
    if found in ("", NO_LESIONS) or not output.get("done") or output.get("red_flag") or state.get("question"):
        return output.get("answer")
    return f"{found}\n{output['answer']}"
