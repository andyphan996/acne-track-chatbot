"""Tìm đoạn chăm sóc (KH3, KH6): BM25 + multilingual-e5-small, gộp bằng RRF. Không có model thì chỉ dùng BM25."""
import json
import math
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock

KB = json.loads((Path(__file__).parent / "data" / "knowledge.json").read_text(encoding="utf-8"))
MODEL_DIR = Path(os.environ.get("E5_DIR", "/models/e5"))
SECTION = {"cham_soc": "chăm sóc", "phong_benh": "phòng bệnh, nên tránh", "khi_nao_kham": "khi nào cần đi khám, có nên nặn không"}
NAME = {"mun_trung_ca": "mụn trứng cá", "mun_nam": "mụn nấm", "viem_nang_long": "viêm nang lông", "mun_corticoid": "mụn do corticoid kem trộn",
        "rosacea": "rosacea trứng cá đỏ", "mun_ke": "mụn kê", "mun_thit": "mụn thịt", "mun_coc": "mụn cóc hạt cơm", "khac": "viêm da", "chung": "da mặt"}
STOP = set("co khong la thi nen cho minh bi cua va duoc lam gi the nao toi ban em a oi nhu hay mun mat nhe voi vay de khi nhung cac mot".split())


# Cách nói thường ngày -> từ trong tài liệu. Khóa viết có dấu, để "nặng" không khớp "nắng";
# chỉ khi người dùng gõ không dấu mới so trên chữ không dấu (xem expand).
SYNONYMS = {"stress": "căng thẳng", "áp lực": "căng thẳng", "đồ ngọt": "đường huyết", "ăn ngọt": "đường huyết", "trà sữa": "đường huyết",
            "lột mụn": "nặn", "bóp mụn": "nặn", "cạy mụn": "nặn", "spa": "lấy nhân mụn", "lấy nhân": "lấy nhân mụn",
            "mụn ẩn": "nhân mụn kín đóng", "mụn đầu trắng": "nhân mụn kín", "mụn đầu đen": "nhân mụn mở",
            "thâm": "vết thâm", "rỗ": "sẹo mụn mờ đi", "tẩy da chết": "tẩy tế bào chết chà xát",
            "kỳ kinh": "kinh nguyệt", "đến tháng": "kinh nguyệt", "nắng": "phơi nắng ánh nắng tia UV", "chống nắng": "kem chống nắng da dễ nổi mụn",
            "thức khuya": "ngủ quá ít thiếu ngủ", "mất ngủ": "ngủ quá ít thiếu ngủ", "uống nước": "uống nhiều nước", "socola": "sô cô la", "chocolate": "sô cô la",
            "bao lâu": "tuần tháng cải thiện", "tự hết": "tự khỏi thường lành", "đi khám": "bác sĩ khám", "lây": "không lây",
            "dưỡng ẩm": "kem dưỡng ẩm", "make up": "trang điểm", "gội đầu": "gội đầu tóc", "tập gym": "tập luyện mồ hôi",
            "thể dục": "tập luyện mồ hôi", "khác": "phân biệt", "phân biệt": "phân biệt",
            "trang điểm": "đồ trang điểm sản phẩm chăm sóc da", "phấn": "đồ trang điểm",
            "bầu": "mang thai", "nhức": "đau", "bắn laser": "laser", "xấu hổ": "tự ti", "ngại": "tự ti", "rụt rè": "tự ti",
            "lại lên": "bùng phát tái đi tái lại", "lại nổi": "bùng phát tái đi tái lại", "tái phát": "bùng phát tái đi tái lại",
            "da dầu": "tiết nhiều dầu dầu dư kiềm dầu", "da nhờn": "tiết nhiều dầu dầu dư kiềm dầu"}


def _words(s):
    return " " + " ".join(re.findall(r"\w+", s.lower())) + " "


def synonym_keys(query):
    low = _words(query)
    plain = low == _words(strip_accents(query))  # người dùng gõ không dấu
    keys = [k for k in SYNONYMS if f" {k} " in low or (plain and f" {strip_accents(k)} " in low)]
    # Cụm dài thắng cụm nằm trong nó: "chống nắng" không kéo theo từ đồng nghĩa của "nắng" (phơi nắng, tia UV).
    return [k for k in keys if not any(k != o and f" {k} " in f" {o} " for o in keys)]


def synonyms(query):
    return [SYNONYMS[k] for k in synonym_keys(query)]


def expand(query):
    return " ".join([query] + synonyms(query))


def strip_accents(s):
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d").replace("Đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def tokens(s):
    """Âm tiết không dấu + cặp âm tiết liền nhau, để "rua mat" và "rửa mặt" khớp nhau.

    Thêm bản có dấu khi khác bản không dấu, để câu gõ có dấu "nắng" xếp trên "nặng" hay "nang lông"."""
    raw = re.findall(r"\w+", s.lower())
    w = [strip_accents(t) for t in raw]
    out = [t for t in w if t not in STOP] + [f"{a}_{b}" for a, b in zip(w, w[1:])]
    out += [r for r, t in zip(raw, w) if r != t and t not in STOP]
    out += [f"{a}_{b}" for (a, b), (c, d) in zip(zip(raw, raw[1:]), zip(w, w[1:])) if (a, b) != (c, d)]
    return out


def doc_text(d):
    return f"{NAME[d['loai']]}. {SECTION[d['muc']]}. {indexed_text(d)}"


def indexed_text(d):
    """Nội dung để tìm: đoạn văn và "hoi", các cách người dùng hay hỏi về đoạn đó. "hoi" không bao giờ hiện ra."""
    return f"{d['text']} {d.get('hoi', '')}".strip()


# Tiêu đề nhóm như "phòng bệnh, nên tránh" có thể khớp dù đoạn văn không
# nói tới từ khóa. BM25 chỉ dùng tên loại và nội dung, E5 vẫn có tiêu đề.
DOCS = [Counter(tokens(f"{NAME[d['loai']]}. {indexed_text(d)}")) for d in KB]
DF = Counter(t for d in DOCS for t in d)
AVG = sum(sum(d.values()) for d in DOCS) / len(DOCS)


def bm25(query, k1=1.5, b=0.75):
    q = set(tokens(expand(query)))
    out = []
    for d in DOCS:
        n = sum(d.values())
        out.append(sum(math.log(1 + (len(DOCS) - DF[t] + .5) / (DF[t] + .5)) * d[t] * (k1 + 1) / (d[t] + k1 * (1 - b + b * n / AVG))
                       for t in q if t in d))
    return out


# lru_cache có thể gọi hàm nhiều lần nếu hai luồng cùng gặp cache rỗng.
# Khóa riêng cho từng cache vì _doc_vectors cũng gọi _model thông qua embed.
_model_lock = Lock()
_vectors_lock = Lock()


def _model():
    with _model_lock:
        return _cached_model()


@lru_cache(1)
def _cached_model():
    if not (MODEL_DIR / "model.onnx").exists():
        return None
    import onnxruntime
    from tokenizers import Tokenizer
    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = 2
    return onnxruntime.InferenceSession(str(MODEL_DIR / "model.onnx"), opts), Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


def embed(texts):
    import numpy as np
    session, tok = _model()
    names = {i.name for i in session.get_inputs()}
    out = []
    for t in texts:
        ids = np.array([tok.encode(t).ids[:512]], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        v = session.run(None, {k: x for k, x in feed.items() if k in names})[0][0].mean(axis=0)
        out.append(v / np.linalg.norm(v))
    return np.stack(out)


def _doc_vectors():
    with _vectors_lock:
        return _cached_vectors()


@lru_cache(1)
def _cached_vectors():
    return embed(["passage: " + doc_text(d) for d in KB])


VECTOR_WEIGHT = float(os.environ.get("RAG_VECTOR_WEIGHT", "0.3"))


def search(query, loai=None, k=3, use_vectors=True):
    """Chỉ tìm trong các `loai` cho phép. Trả [] khi không có từ nào khớp VÀ không dùng được vector.

    Điểm = BM25 chia cho điểm cao nhất + VECTOR_WEIGHT x độ gần E5 (chuẩn hóa 0-1 trên 8 đoạn đầu của BM25).
    Gộp theo thứ hạng (RRF) bỏ qua độ chênh điểm, nên E5 từng đẩy "ngủ ít làm mụn nặng hơn" lên trên
    "phơi nắng làm mụn nặng hơn" cho câu hỏi về nắng. Đoạn không trùng từ nào thì cổng has_lexical_match
    cũng chặn, nên E5 chỉ xếp lại các đoạn BM25 đã tìm thấy."""
    ok = [i for i, d in enumerate(KB) if loai is None or d["loai"] in loai]
    lex = bm25(query)
    found = sorted((i for i in ok if lex[i] > 0), key=lambda i: -lex[i])
    vectors = use_vectors and _model()
    if not vectors:
        return [KB[i] for i in found[:k]]
    sim = _doc_vectors() @ embed(["query: " + query])[0]
    if not found:
        return [KB[i] for i in sorted(ok, key=lambda i: -sim[i])[:k]]
    pool = found[:8]
    lo, hi = min(sim[i] for i in pool), max(sim[i] for i in pool)
    top = lex[pool[0]]
    score = {i: lex[i] / top + VECTOR_WEIGHT * ((sim[i] - lo) / (hi - lo) if hi > lo else 0) for i in pool}
    return [KB[i] for i in sorted(pool, key=lambda i: -score[i])[:k]]


# Từ có ở gần như mọi câu hỏi về mụn. Trùng các từ này không chứng tỏ đoạn văn trả lời câu hỏi:
# "uống cà phê có nổi mụn không" từng nhận đoạn về sữa bò chỉ vì trùng "uống", "nổi mụn".
GENERIC = set("""da mụn mặt nổi lên bị hết đỡ hơn tăng giảm gây tốt hại sao làm gì nào thế này kia đó đây dùng xài sử dụng ăn uống bôi thoa thử
    mình tôi em anh chị bạn người ta ai cũng rất quá nhiều ít cứ lại nữa rồi xong còn đang vẫn mới vừa đã sẽ chưa phải cần muốn thấy biết
    giúp thật đúng sự việc cái con trị chữa khỏi tác nên ngày lần nhanh cho với hoặc nếu tại vì do bởi đi ra vào trong ngoài trên dưới
    được luôn liệu đầy lắm mấy chăm sóc hiệu quả đột ngột tiếp tục ấy à ạ hả hông hong ko k không có là thì mà và của những các một hai loại kiểu cách như thế""".split())
_GENERIC_PLAIN = {strip_accents(t) for t in GENERIC}


def _content_words(query):
    """Từ mang nội dung riêng của câu hỏi. Gõ có dấu thì so có dấu, để "nắng" không trùng "nặng"."""
    raw = re.findall(r"\w+", query.lower())
    plain = all(t == strip_accents(t) for t in raw)
    generic = _GENERIC_PLAIN if plain else GENERIC
    return {t for t in raw if t not in generic and strip_accents(t) not in STOP and not t.isdigit()}


def _weight(token):
    return math.log(1 + (len(DOCS) - DF[token] + .5) / (DF[token] + .5))


COVER = 0.5


def has_lexical_match(query, docs):
    """Kho có nói tới đúng điều được hỏi không: phủ ít nhất nửa trọng số các từ mang nội dung.

    Từ hiếm nặng hơn từ phổ biến, từ kho không có (ví dụ "cà phê") nặng nhất nên không bị bỏ qua.
    Khớp từ đồng nghĩa tính như khớp chính cụm người dùng gõ."""
    words = _content_words(query)
    alt = [(set(re.findall(r"\w+", k)) | set(re.findall(r"\w+", strip_accents(k))), set(tokens(SYNONYMS[k])))
           for k in synonym_keys(query)]
    for d in docs:
        name = "" if d["loai"] == "chung" else NAME[d["loai"]]
        text = set(tokens(f"{name} {indexed_text(d)}"))
        hit = {t for t in words if t in text}
        for said, meaning in alt:
            if ({t for t in meaning if "_" in t} or meaning) & text:
                hit |= words & said
                if not words:
                    return True
        if not words:  # chỉ toàn từ chung, ví dụ "mụn có tự hết không": cần trùng một cụm
            pairs = {t for t in tokens(query) if "_" in t}
            if any(t in text and not {strip_accents(x) for x in t.split("_")} & STOP for t in pairs):
                return True
        elif sum(map(_weight, hit)) >= COVER * sum(map(_weight, words)):
            return True
    return False


def care(loai):
    """Các đoạn chăm sóc của một loại, theo thứ tự chăm sóc, phòng bệnh, khi nào khám.

    Nhóm "chung" có nhiều đoạn trả lời câu hỏi riêng lẻ, nên chỉ lấy các đoạn đánh dấu "core"."""
    order = list(SECTION)
    docs = (d for d in KB if d["loai"] == loai and (loai != "chung" or d.get("core")))
    return sorted(docs, key=lambda d: order.index(d["muc"]))


# Cách người dùng gọi tên từng loại. Câu hỏi nhắc tên loại nào thì được tìm cả trong đoạn của loại đó.
ALIASES = {
    "mun_trung_ca": ["mun trung ca", "trung ca thong thuong"], "mun_nam": ["mun nam", "nam da", "nam men"],
    "viem_nang_long": ["viem nang long", "viem chan long"], "mun_corticoid": ["corticoid", "kem tron", "steroid"],
    "rosacea": ["rosacea", "trung ca do", "chung do mat"], "mun_ke": ["mun ke", "hat ke"], "mun_thit": ["mun thit"],
    "mun_coc": ["mun coc", "hat com"], "khac": ["viem da"],
}


def named_types(question):
    t = strip_accents(question)
    return {k for k, names in ALIASES.items() if any(re.search(rf"\b{n}\b", t) for n in names)}


# Điều cần nhắc trước khi người dùng kể nhiều thứ: an toàn, rồi sản phẩm đang dùng, rồi tình trạng và thói quen.
PRIORITY = ["thai_bu", "kem_tron", "ram_long_kinh_nguyet", "isotretinoin", "khang_sinh", "retinoid", "bpo_bha", "tri_khong_do",
            "nong_rat", "mun_boc", "nan_mun", "cham_mat", "dau", "kich_ung_my_pham", "doi_san_pham", "seo_cu", "seo", "vet_tham",
            "da_nhay_cam", "cao_rau", "do_bung", "vi_tri", "noi_tiet", "mo_hoi", "loai_da"]


TOLD = {c for d in KB for c in d.get("khi", [])}


def by_priority(told):
    return sorted(told.items(), key=lambda t: PRIORITY.index(t[0]) if t[0] in PRIORITY else len(PRIORITY))


def personal(facts, notes, limit=4, skip=()):
    """Đoạn gắn với điều người dùng đã kể (trường "khi", ví dụ ["trang_diem=co"]).

    Mỗi điều đã kể được một đoạn trước khi có điều nào được đoạn thứ hai, để không điều nào bị bỏ quên."""
    groups = [[d for d in KB if f"{k}={v}" in d.get("khi", [])] for k, v in by_priority({**facts, **notes})]
    out = []
    for turn in range(max(map(len, groups), default=0)):
        for g in groups:
            if turn < len(g) and g[turn] not in out and g[turn] not in skip:
                out.append(g[turn])
    return out[:limit]
