"""Đọc câu trả lời tự do thành facts. Model chỉ đọc chữ; mã lệnh kiểm tra và quyết định."""
import json
import re
import time

from . import llm

from .bank import UNKNOWN, load
from .rag import strip_accents

BANK = load()
_YN = {"co": "Có", "khong": "Không"}
# Nhãn ngoài 20 câu hỏi. Không có xác suất nên không đổi điểm từng loại mụn.
SCREENING_NOTES = {
    "sot": ("Sốt, ớn lạnh hoặc mệt lả", _YN),
    "sung_lan": ("Sưng lan nhanh, phù mặt hoặc sưng quanh mắt", _YN),
    "seo": ("Mụn để lại sẹo", _YN),
    "ram_long_kinh_nguyet": ("Rậm lông hoặc kinh nguyệt không đều", _YN),
}
NOTES = SCREENING_NOTES | {
    "mun_boc": ("Mụn bọc, nốt hoặc cục to", _YN),
    "mun_an": ("Mụn ẩn dưới da", _YN),
    "co_mu": ("Nốt có mủ, ở bất kỳ đâu", _YN),
    "do_viem": ("Da hoặc nốt mụn đang đỏ, viêm", _YN),
    "vet_tham": ("Vết thâm do mụn", _YN),
    "loai_da": ("Loại da", {"dau": "Da dầu", "kho": "Da khô", "hon_hop": "Da hỗn hợp"}),
    "da_nhay_cam": ("Da nhạy cảm", _YN),
    "kich_ung_my_pham": ("Nổi mụn hoặc kích ứng sau khi dùng mỹ phẩm", _YN),
    "nan_mun": ("Đã nặn mụn", _YN),
    "dang_tri": ("Đang hoặc từng dùng thuốc trị mụn", _YN),
    "da_kham": ("Đã đi khám về mụn", _YN),
    "thai_bu": ("Đang mang thai hoặc cho con bú", _YN),
    "gioi_tinh": ("Giới tính của người bị mụn", {"nam": "Nam", "nu": "Nữ"}),
}
VALUES = {q: [o["id"] for o in d["options"]] + [UNKNOWN] for q, d in BANK["by_id"].items()}
VALUES |= {n: list(options) for n, (_, options) in NOTES.items()}
SYSTEM = ("Đọc tin nhắn về mụn trên mặt. Trả về JSON gồm các thông tin người dùng nói rõ về tình trạng "
          "của họ. Không suy đoán. Không có thông tin nào thì trả về {}.")


def prompt(qid: str | None, message: str) -> str:
    """Chuỗi đưa vào model. Dùng chung cho lúc tạo dữ liệu và lúc chạy thật."""
    if qid:
        q = BANK["by_id"][qid]
        options = "; ".join(f"{o['id']} = {o['label']}" for o in q["options"])
        asked = f"Câu đang hỏi: {q['text']}\nMã: {qid}. Lựa chọn: {options}; {UNKNOWN} = Không biết"
    else:
        asked = "Câu đang hỏi: (không có, người dùng tự kể)"
    message = message.replace("<|", "< |").strip()
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{asked}\nTin nhắn: {message}<|im_end|>\n"
            "<|im_start|>assistant\n")


def target(facts: dict) -> str:
    """JSON theo thứ tự cố định, để mỗi bộ facts chỉ có một cách viết."""
    return json.dumps({q: facts[q] for q in VALUES if q in facts}, ensure_ascii=False)


def parse(text: str) -> dict:
    """Lấy facts hợp lệ; mã lạ hoặc JSON hỏng thì bỏ, không đoán."""
    try:
        raw = json.loads(text.split("<|im_end|>")[0].strip())
    except ValueError:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {q: v for q, v in raw.items() if isinstance(v, str) and v in VALUES.get(q, ())}


def split(read: dict) -> dict:
    """Chia kết quả đọc: facts cho engine, screening để đánh dấu sẵn cho người dùng xác nhận, notes để lưu."""
    screening = [n for n in SCREENING_NOTES if read.get(n) == "co"]
    if read.get("mun_boc") == "co" and read.get("dau") == "co":
        screening.append("not_sung_dau")
    return {"facts": {q: v for q, v in read.items() if q in BANK["by_id"]}, "screening": screening,
            "notes": {n: v for n, v in read.items() if n in NOTES and n not in SCREENING_NOTES}}


# Lưới an toàn cho cờ đỏ: model bỏ sót thì từ khóa vẫn bắt. Người dùng luôn được hỏi xác nhận.
_FLAG_WORDS = {"sot": r"\b(sot|on lanh|met la)\b",
               "sung_lan": r"\bphu (mat|len|ne)\b|\bsung (mat|mi|phu|lan|vu)|\bmat sung\b|\bmi mat sung\b|\bsung len\b"}
_NEG = r"\b(khong|ko|k|kh|hok|chua|chang|cha)\s+(\w+\s+)?$"


def keyword_flags(message: str) -> dict:
    out = {}
    for clause in re.split(r"[.,;!\n]| nhung | ma ", " " + strip_accents(message.lower()) + " "):
        if "?" in clause or re.search(r"\bco (lam|bi|phai)\b.*\bkhong\b", clause):
            continue  # đang hỏi chung, không phải kể triệu chứng
        for name, pat in _FLAG_WORDS.items():
            m = re.search(pat, clause)
            if m and not re.search(_NEG, clause[:m.start()]):
                out[name] = "co"
    return out


def label(key: str, value: str) -> tuple[str, str]:
    """Tên dễ đọc cho màn hình xác nhận."""
    if key in BANK["by_id"]:
        q = BANK["by_id"][key]
        opts = {o["id"]: o["label"] for o in q["options"]} | {UNKNOWN: "Không biết"}
        return q["text"], opts[value]
    name, opts = NOTES[key]
    return name, opts[value]


def read(message: str, question_id: str | None = None, url: str | None = None) -> dict:
    """Tin nhắn tự do -> facts/screening/notes, kèm danh sách để người dùng xác nhận trước khi dùng."""
    if question_id is not None and question_id not in BANK["by_id"]:
        raise ValueError(f"không có câu hỏi {question_id}")
    t = time.monotonic()
    raw = llm.complete(prompt(question_id, message), url)
    found = parse(raw) if raw is not None else {}
    extra = {k: v for k, v in keyword_flags(message).items() if k not in found}
    found |= extra
    out = split(found)
    out["understood"] = [{"id": k, "label": label(k, v)[0], "value": v, "value_label": label(k, v)[1]} for k, v in
                         ((k, found[k]) for k in VALUES if k in found)]
    out["source"] = "model" if raw is not None else "keywords" if extra else "none"
    out["ms"] = round((time.monotonic() - t) * 1000)
    return out
