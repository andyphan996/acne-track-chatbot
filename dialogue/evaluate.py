"""KH8: python -m dialogue.evaluate [--verbose]. Câu không ghi trong ca = "không biết"."""
import csv
import random
import sys
from pathlib import Path

from . import engine
from .bank import UNKNOWN, load

CASES = Path(__file__).parent / "data" / "cases.tsv"


def load_cases():
    out = []
    for r in csv.DictReader(CASES.open(encoding="utf-8"), delimiter="\t"):
        pairs = lambda s: dict(t.split("=") for t in s.split())
        out.append(dict(id=r["id"], truth=r["truth"], answers=pairs(r["answers"]),
                        image_probs={k: float(v) for k, v in pairs(r["image_probs"]).items()}))
    return out


def run(case, bank, policy="ig", noise=0.0, rng=None):
    p0 = engine.prior(case["image_probs"], bank["classes"])
    facts, p = {}, p0
    while len(facts) < engine.MAX_QUESTIONS and not engine.can_conclude(p, facts):
        todo = [q for q in bank["questions"] if q["id"] not in facts and "layer" in q and engine.applicable(q, facts)]
        q = engine.next_question(p, facts, bank) if policy == "ig" or not facts else rng.choice(todo)
        a = case["answers"].get(q["id"], UNKNOWN)
        if noise and a != UNKNOWN and rng.random() < noise:
            a = rng.choice([o["id"] for o in q["options"] if o["id"] != a] + [UNKNOWN])
        facts[q["id"]] = a
        p = engine.posterior(p0, facts, bank)
    return p, facts


def score(cases, bank, reps=1, **kw):
    n = ok = asked = conf = conf_ok = 0
    for seed in range(reps):
        rng = random.Random(seed)
        for c in cases:
            p, facts = run(c, bank, rng=rng, **kw)
            hit = max(p, key=p.get) == c["truth"]
            sure = engine.is_confident(p)
            n, ok, asked = n + 1, ok + hit, asked + len(facts)
            conf, conf_ok = conf + sure, conf_ok + (sure and hit)
    return dict(dung=ok / n, so_cau=asked / n, ti_le_ket_luan=conf / n, dung_khi_ket_luan=conf_ok / max(conf, 1))


def main():
    bank, cases = load(), load_cases()
    img = sum(max(c["image_probs"], key=c["image_probs"].get) == c["truth"] for c in cases) / len(cases)
    print(f"{len(cases)} ca | chỉ dùng ảnh: đúng {img:.0%}")
    for name, kw in [("IG", {}), ("IG, nhiễu 15%", dict(noise=.15, reps=50)), ("chọn câu ngẫu nhiên", dict(policy="random", reps=50))]:
        r = score(cases, bank, **kw)
        print(f"{name}: đúng {r['dung']:.0%}, {r['so_cau']:.1f} câu, kết luận {r['ti_le_ket_luan']:.0%} số ca, đúng khi kết luận {r['dung_khi_ket_luan']:.0%}")
    if "--verbose" in sys.argv:
        for c in cases:
            p, facts = run(c, bank)
            top = max(p, key=p.get)
            print("OK " if top == c["truth"] else "SAI", c["id"], top, f"{p[top]:.2f}", list(facts))


if __name__ == "__main__":
    main()
