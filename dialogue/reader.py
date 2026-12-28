"""Đọc câu trả lời tự do thành facts. Model chỉ đọc chữ; mã lệnh kiểm tra và quyết định."""
import json
import re
import time

from . import llm, redflags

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
# Bộ đọc bản 3 học mọi câu trong ngân hàng; "seo_cu" lấy từ ghi chú "seo" (xem split).
VALUES = {
    q: [o["id"] for o in d["options"]] + [UNKNOWN]
    for q, d in BANK["by_id"].items()
    if d.get("reader", True)
}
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
    facts = {q: v for q, v in read.items() if q in BANK["by_id"]}
    # Ghi chú đã có của bộ đọc trùng nghĩa với câu trong ngân hàng.
    if read.get("seo") in ("co", "khong"):
        facts.setdefault("seo_cu", read["seo"])
    if read.get("nan_mun") == "co":
        facts.setdefault("cham_mat", "co")
    return {"facts": facts, "screening": screening,
            "notes": {n: v for n, v in read.items() if n in NOTES and n not in SCREENING_NOTES}}


# Lưới an toàn cho cờ đỏ: model bỏ sót thì từ khóa vẫn bắt. Người dùng luôn được hỏi xác nhận.
_FLAG_WORDS = {
    "sot": r"\b(sot|on lanh|met la)\b",
    "sung_lan": (r"\bphu (mat|len|ne)\b|\b(?:mi )?mat sung\b|"
                 r"\bsung (?:do )?(?:o )?(?:quanh mat|vung mat|mat|mi|phu|lan|vu|len)\b"),
    "not_sung_dau": r"\b(?:(?:not|cuc|mun boc) (?:lon |to )?sung (?:va )?dau|mun nang)\b",
    "seo": r"\bseo (lom|loi|ro)\b",
    "ram_long_kinh_nguyet": r"\bram long bat thuong\b|\bkinh nguyet khong deu\b",
    "sjs_ten": (r"\b(?:sjs|stevens[ -]johnson|phong rop|bong troc da|bong da tung mang|"
                r"(?:phat|noi) ban.{0,60}(?:lan nhanh|dau da|bong da|loet mieng|loet niem mac|sau khi dung thuoc))\b"),
    "mat_do_dau": r"\b(?:mat (?:do|dau|com|nhin mo)|(?:dau|do|com) mat|nhin mo|so anh sang)\b",
    "not_bat_thuong": (r"\b(?:(?:not|not ruoi|vet loet|mun).{0,24}(?:lon nhanh|to nhanh|doi mau|chay mau|lau lanh|khong lanh)"
                       r"|loet (?:mai )?(?:khong|lau) lanh)\b"),
    "tu_hai": (r"\b(?:tu hai|tu tu|tu sat|muon chet|(?:khong|ko) muon song|"
               r"(?:lam )?hai ban than|tu lam (?:dau|hai) minh)\b"),
    "tram_cam": r"\b(?:tram cam|buon ba keo dai)\b",
    "duoi_13": r"\b(?:duoi 13|[1-9]|1[0-2]) tuoi\b",
    "thai_bu": r"\b(?:mang thai|co thai|co bau|cho con bu)\b",
}
_NEG = r"\b(khong|ko|k|kh|hok|chua|chang|cha)\s+(?:(?:he|con|bi|co|thay|de lai)\s+)*$"


def _reported(clause: str, pos: int) -> bool:
    """Xét ngữ cảnh trước dấu hiệu, kể cả khi phía sau còn có câu hỏi."""
    prefix = clause[:pos]
    if re.search(_NEG, prefix) or re.search(r"\bneu\b", prefix):
        return False
    # Phủ định liệt kê, ví dụ "không sốt hay sưng quanh mắt".
    if re.search(r"\b(?:hay|hoac)\s+$", prefix):
        if any(re.search(_NEG, prefix[:m.start()]) for pat in _FLAG_WORDS.values()
               for m in re.finditer(pat, prefix)):
            return False
    if re.search(r"\bco (lam|bi|phai)\b", prefix) and re.search(r"\bkhong\b", clause[pos:]):
        return False
    if re.search(r"\b(?:lam (?:gi|sao)|the nao|can di (?:kham|vien)|cap cuu|giup voi)\b", clause[pos:]):
        return True
    if "?" in clause or re.search(r"\bco (lam|bi|phai)\b.*\bkhong\b", clause[pos:]):
        return bool(re.search(r"\b(toi|minh|em|con|chau|dang bi)\b", prefix))
    return True


def keyword_flags(message: str) -> dict:
    out = {}
    for raw in re.split(r"[.,;!\n]|(?<=\?)| mà ", " " + message.lower() + " "):
        clause = strip_accents(raw)
        for name, pat in _FLAG_WORDS.items():
            # Phân biệt mắt đỏ với mặt đỏ, mụn nang với mức độ mụn nặng.
            target = clause
            if name == "mat_do_dau":
                target = strip_accents(re.sub(r"\bmặt\b", "face", raw))
            elif name == "not_sung_dau":
                target = strip_accents(re.sub(r"\bnặng\b", "severe", raw))
            elif name == "tu_hai":
                target = strip_accents(re.sub(r"\btừ từ\b", "slowly", raw))
            if any(_reported(target, m.start()) for m in re.finditer(pat, target)):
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
    flags = keyword_flags(message)
    # Cờ từ khóa là gợi ý phải xác nhận, kể cả khi bộ đọc trả về phủ định.
    # Không suy diễn thêm dữ kiện Bayes (ví dụ không tự điền "đau" từ "mụn nang").
    found.update({k: v for k, v in flags.items() if k in NOTES})
    out = split(found)
    # Các xác nhận âm tính không có trong screening (chỉ chứa dấu hiệu dương tính).
    out["notes"].update({k: "khong" for k in SCREENING_NOTES if found.get(k) == "khong"})
    if found.get("thai_bu") == "co":
        flags["thai_bu"] = "co"
    out["understood"] = []
    for k in VALUES:
        if k in found:
            name, value = label(k, found[k])
            out["understood"].append({"id": k, "label": name, "value": found[k], "value_label": value})
    for code in flags:
        if code not in out["screening"]:
            out["screening"].append(code)
            if code not in found:
                out["understood"].append({"id": code, "label": redflags.SCREENING_OPTIONS[code],
                                          "value": "co", "value_label": "Có"})
    out["source"] = "model" if raw is not None else "keywords" if flags else "none"
    out["ms"] = round((time.monotonic() - t) * 1000)
    return out
