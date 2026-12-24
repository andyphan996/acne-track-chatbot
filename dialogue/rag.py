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


SYNONYMS = {"stress": "căng thẳng", "đồ ngọt": "đường", "do ngot": "đường", "lột mụn": "nặn"}


def expand(query):
    low = query.lower()
    return " ".join([query] + [v for k, v in SYNONYMS.items() if k in low])


def strip_accents(s):
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d").replace("Đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def tokens(s):
    """Âm tiết không dấu + cặp âm tiết liền nhau, để "rua mat" và "rửa mặt" khớp nhau."""
    w = re.findall(r"\w+", strip_accents(s))
    return [t for t in w if t not in STOP] + [f"{a}_{b}" for a, b in zip(w, w[1:])]


def doc_text(d):
    return f"{NAME[d['loai']]}. {SECTION[d['muc']]}. {d['text']}"


# Tiêu đề nhóm như "phòng bệnh, nên tránh" có thể khớp dù đoạn văn không
# nói tới từ khóa. BM25 chỉ dùng tên loại và nội dung, E5 vẫn có tiêu đề.
DOCS = [Counter(tokens(f"{NAME[d['loai']]}. {d['text']}")) for d in KB]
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


def search(query, loai=None, k=3, use_vectors=True):
    """Chỉ tìm trong các `loai` cho phép. Trả [] khi không có từ nào khớp VÀ không dùng được vector."""
    ok = [i for i, d in enumerate(KB) if loai is None or d["loai"] in loai]
    lex = bm25(query)
    rankings = [sorted((i for i in ok if lex[i] > 0), key=lambda i: -lex[i])]
    if use_vectors and _model():
        sim = _doc_vectors() @ embed(["query: " + query])[0]
        rankings.append(sorted(ok, key=lambda i: -sim[i]))
    score = Counter()
    for r in rankings:
        for pos, i in enumerate(r):
            score[i] += 1 / (60 + pos)
    return [KB[i] for i, _ in score.most_common(k)]


def has_lexical_match(query, docs):
    """Kho tài liệu có nói tới câu hỏi không: trùng một cụm hai âm tiết, hoặc ít nhất nửa số từ nội dung."""
    q = set(tokens(expand(query)))
    names = {t for n in NAME.values() for t in tokens(n)}
    words = {t for t in q if "_" not in t} - names
    for d in docs:
        hit = q & set(tokens(d["text"]))
        if any("_" in t and not set(t.split("_")) & STOP for t in hit) or (words and len(hit & words) * 2 >= len(words)):
            return True
    return False


def care(loai):
    """Các đoạn chăm sóc của một loại, theo thứ tự chăm sóc, phòng bệnh, khi nào khám."""
    order = list(SECTION)
    return sorted((d for d in KB if d["loai"] == loai), key=lambda d: order.index(d["muc"]))
