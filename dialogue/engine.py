"""Bayes + Information Gain (KH4). Python thuần, không gọi LLM."""
import math

from .bank import UNKNOWN

STOP_P = 0.8
MAX_QUESTIONS = 5
FLOOR = 0.01
# Câu an toàn: luôn hỏi trước, chưa hỏi thì không được kết luận.
MANDATORY = ("kem_tron",)
# M3 không có ảnh corticoid / mụn nấm: tách phần này từ mụn trứng cá nếu M3 không trả lớp đó.
SPLIT_FROM_ACNE = {"mun_corticoid": 0.10, "mun_nam": 0.10}
DEFAULT_SET_THRESHOLD = 0.15  # tạm dùng đến khi Khang bàn giao ngưỡng conformal


def normalize(p):
    s = sum(p.values())
    if not math.isfinite(s) or s <= 0:
        raise ValueError("phân bố xác suất không hợp lệ")
    return {c: x / s for c, x in p.items()}


def prior(image_probs, classes):
    unknown = set(image_probs) - set(classes)
    if unknown:
        raise ValueError(f"loại mụn lạ: {sorted(unknown)}")
    if any(not math.isfinite(x) or x < 0 for x in image_probs.values()):
        raise ValueError("xác suất phải >= 0")
    p = normalize({c: float(image_probs.get(c, 0)) for c in classes})
    acne = p["mun_trung_ca"]
    for c, share in SPLIT_FROM_ACNE.items():
        if c not in image_probs:
            p[c] += acne * share
            p["mun_trung_ca"] -= acne * share
    return normalize({c: max(x, FLOOR) for c, x in p.items()})


def applicable(q, facts):
    return all(facts.get(k) == v for k, v in q.get("requires", {}).items())


def posterior(p0, facts, bank):
    """Tính lại từ đầu theo facts, nên người dùng sửa câu trả lời lúc nào cũng được."""
    p = dict(p0)
    for qid, value in facts.items():
        q = bank["by_id"][qid]
        if value == UNKNOWN or not applicable(q, facts):
            continue
        i = [o["id"] for o in q["options"]].index(value)
        p = {c: x * q["likelihood"][c][i] for c, x in p.items()}
    return normalize(p)


def entropy(p):
    return -sum(x * math.log2(x) for x in p.values() if x > 0)


def information_gain(p, q):
    expected = 0.0
    for i in range(len(q["options"])):
        joint = {c: x * q["likelihood"][c][i] for c, x in p.items()}
        pa = sum(joint.values())
        expected += pa * entropy(normalize(joint))
    return entropy(p) - expected


def next_question(p, facts, bank):
    for qid in MANDATORY:
        if qid in bank["by_id"] and qid not in facts:
            return bank["by_id"][qid]
    # Chỉ hỏi lại 15 câu bấm chọn của ba lớp; câu khác chỉ nhận khi người dùng tự kể.
    todo = [
        q for q in bank["questions"]
        if q["id"] not in facts and "layer" in q and applicable(q, facts)
    ]
    return max(todo, key=lambda q: information_gain(p, q), default=None)


def prediction_set(p, threshold=DEFAULT_SET_THRESHOLD):
    """Tập LAC tính trên hậu nghiệm. Độ phủ 90% KHÔNG còn được bảo đảm sau hội thoại."""
    keep = [c for c, x in sorted(p.items(), key=lambda t: -t[1]) if x >= threshold]
    return keep or [max(p, key=p.get)]


def can_conclude(p, facts, threshold=DEFAULT_SET_THRESHOLD):
    return all(q in facts for q in MANDATORY) and is_confident(p, threshold)


def is_confident(p, threshold=DEFAULT_SET_THRESHOLD):
    return max(p.values()) >= STOP_P and len(prediction_set(p, threshold)) == 1
