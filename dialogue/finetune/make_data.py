"""Sinh train/val từ phrases.txt + mentions.txt và đóng gói hai tập test.

    python -m dialogue.finetune.make_data

Câu gốc của val không xuất hiện trong train, nên val đo được khả năng hiểu cách nói chưa gặp.
"""
import json
import random
import re
import unicodedata
from pathlib import Path

from ..bank import UNKNOWN, load
from ..reader import VALUES, parse, prompt, target
from .traps import Traps

HERE = Path(__file__).parent
# Các câu model đọc chữ được train ("seo_cu" lấy từ ghi chú "seo" nên không học riêng).
Q = {k: q for k, q in load()["by_id"].items() if q.get("reader", True)}
YN = [q for q in Q if [o["id"] for o in Q[q]["options"]] == ["co", "khong"]]
N_TRAIN, N_VAL, VAL_SHARE = 14000, 1000, 0.15
ABBR = {"không": ["k", "ko", "kh", "hok", "khong"], "được": ["dc", "đc"], "mình": ["mk", "mik"], "em": ["e"],
        "bác sĩ": ["bs", "bsi"], "cũng": ["cug", "cũg"], "vậy": ["z", "v"], "rồi": ["r", "rùi"], "biết": ["bít", "bik"],
        "gì": ["j", "ji"], "nhiều": ["nhìu", "nh"], "với": ["vs"], "bị": ["bi"], "thấy": ["thay", "thí"], "tuổi": ["t", "tủi"]}


def pairs(text):
    return dict(f.split("=") for f in text.split(",") if f)


def phrase(raw):
    """"câu [ma=gia_tri]" -> (câu, thông tin phụ mà câu đó nói thêm)"""
    m = re.fullmatch(r"(.+?)(?: \[(.+)\])?", raw.strip())
    return m[1], pairs(m[2] or "")


def rows(name):
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            a, b, text = line.split("|", 2)
            yield a, b, [phrase(t) for t in text.split(";")]


def split(items, rng):
    items = sorted(items, key=str)
    rng.shuffle(items)
    k = max(1, round(len(items) * VAL_SHARE))
    return {"val": items[:k], "train": items[k:]}


def plain(s):
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if not unicodedata.combining(c))


def noise(s, rng):
    if rng.random() < 0.4:
        for w, subs in ABBR.items():
            if rng.random() < 0.5:
                s = f" {s} ".replace(f" {w} ", f" {rng.choice(subs)} ").strip()
    if rng.random() < 0.15:  # gõ nhầm một ký tự trong một từ dài
        words = s.split(" ")
        long = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
        if long:
            i = rng.choice(long)
            w, j = words[i], rng.randrange(1, len(words[i]) - 1)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < 0.5 else w[:j] + w[j + 1:]
            s = " ".join(words)
    if rng.random() < 0.2:
        s = plain(s)
    r = rng.random()
    s = s[:1].upper() + s[1:] if r < 0.4 else s.upper() if r < 0.42 else s
    return s + rng.choice(["", "", "", "", " ạ", " nha", ".", "...", " á", " ạ."])


WORDS = {1: "một", 2: "hai", 3: "ba", 4: "bốn", 5: "năm", 6: "sáu", 10: "mười"}
SPECIAL_TIME = [("nửa tháng", "1_4_tuan"), ("hơn nửa tháng", "1_4_tuan"), ("hơn 1 tuần", "1_4_tuan"), ("2-3 tuần", "1_4_tuan"),
                ("hơn 1 tháng", "1_6_thang"), ("gần 2 tháng", "1_6_thang"), ("2-3 tháng", "1_6_thang"), ("hơn nửa năm", "tren_6_thang"),
                ("hơn một năm", "tren_6_thang"), ("một năm rưỡi", "tren_6_thang"), ("gần 2 năm", "tren_6_thang"), ("2-3 năm", "tren_6_thang"),
                ("2-3 ngày", "duoi_1_tuan"), ("vài hôm", "duoi_1_tuan"), ("mấy bữa", "duoi_1_tuan")]


def duration(rng):
    if rng.random() < 0.25:
        return rng.choice(SPECIAL_TIME)
    unit, n = rng.choice([("ngày", rng.randint(1, 25)), ("hôm", rng.randint(2, 6)), ("tuần", rng.randint(1, 8)),
                          ("tháng", rng.randint(1, 12)), ("năm", rng.randint(1, 10))])
    days = n * {"ngày": 1, "hôm": 1, "tuần": 7, "tháng": 30, "năm": 365}[unit]
    value = ("duoi_1_tuan" if days < 7 else "1_4_tuan" if days < 30 else "1_6_thang" if days <= 180 else "tren_6_thang")
    return f"{WORDS[n] if n in WORDS and rng.random() < 0.3 else n} {unit}", value


def age(rng):
    n = rng.choice([rng.randint(6, 12), rng.randint(13, 25), rng.randint(13, 25), rng.randint(26, 40), rng.randint(41, 70)])
    return n, "duoi_13" if n < 13 else "13_25" if n <= 25 else "26_40" if n <= 40 else "tren_40"


def school(rng):
    """Tuổi nói qua lớp học. Bỏ lớp 7 vì nằm ngay ranh giới 12-13 tuổi."""
    g = rng.choice([1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12])
    who = rng.choice(["bé nhà em", "con em", "cháu"]) if g < 7 else rng.choice(["em", "cháu", "con"])
    return f"{who} {rng.choice(['học', 'đang học', 'mới lên'])} lớp {g}", "duoi_13" if g < 7 else "13_25"


def since(rng):
    """Bị từ một tuổi nào đó tới giờ: vừa có thời gian vừa có tuổi."""
    a = rng.randint(12, 30)
    b = a + rng.randint(1, 8)
    v = "13_25" if b <= 25 else "26_40"
    text = rng.choice([f"em bị mụn từ năm {a} tuổi, giờ em {b} tuổi", f"năm nay em {b} tuổi, bị mụn từ hồi {a} tuổi",
                       f"từ lúc {a} tuổi đã bị mụn mà nay {b} tuổi vẫn chưa hết"])
    return text, {"tuoi": v, "thoi_gian": "tren_6_thang"}


COMMON = ("tuoi", "thoi_gian", "vi_tri", "nhan_mun", "loai_da", "do_viem", "mun_boc", "sot")
FEMALE = ("tới tháng", "kinh", "kỳ", "bầu", "bú", "thai")


def clash(text, new, used):
    """Mẩu mới nói ngược điều đã kể, hoặc ghép nam với kinh nguyệt/thai sản."""
    if any(used.get(k) and used[k] != v for k, v in new.items()):
        return True
    about_female = any(w in text for w in FEMALE) or "ram_long_kinh_nguyet" in new or "thai_bu" in new
    told_female = any(used.get(k) for k in ("ram_long_kinh_nguyet", "thai_bu", "noi_tiet"))
    return (used.get("gioi_tinh") == "nam" and about_female) or (new.get("gioi_tinh") == "nam" and told_female)


class Maker:
    def __init__(self, part, answers, mentions, neutral, rng):
        self.answers = {k: v[part] for k, v in answers.items()}
        self.mentions = {k: v[part] for k, v in mentions.items()}
        self.neutral, self.rng, self.traps = neutral[part], rng, Traps(part, rng)

    def trap(self, facts):
        """Câu không mang thông tin. Câu kể nhiều vùng không đi cùng câu đã nêu một vùng chính."""
        place_ok = "vi_tri" not in facts
        if self.rng.random() < 0.75:
            return self.traps.one(place_ok)
        x = self.rng.choice(self.neutral)[0]
        return x if place_ok or self.fits(x, facts) else self.traps.one(place_ok)

    def mention(self, used):
        """Một mẩu tự đủ nghĩa cho một câu hỏi chưa dùng."""
        rng = self.rng
        pool = [q for q in VALUES if q not in used and (q != "ngung_kem" or used.get("kem_tron") == "co")]
        q = rng.choice(pool + [x for x in COMMON if x in pool])
        if q == "tuoi":
            if rng.random() < 0.08:
                return f"bé nhà em {rng.randint(1, 11)} tháng tuổi", {"tuoi": "duoi_13"}
            if rng.random() < 0.15:
                t, v = school(rng)
                return t, {"tuoi": v}
            if rng.random() < 0.12 and not used.get("thoi_gian") and "thoi_gian" not in used:
                return since(rng)
            n, v = age(rng)
            return rng.choice(["{} tuổi", "tuổi: {}", "tôi {} tuổi", "con {} tuổi", "em {} tuổi", "năm nay em {} tuổi", "em {}t", "mình {} tuổi", "cháu {} tuổi",
                               "em năm nay {}t"]).format(n), {"tuoi": v}
        if q == "thoi_gian":
            t, v = duration(rng)
            return rng.choice(["em bị {} nay", "{} nay mặt nổi mụn", "nổi mụn được {} rồi", "bị khoảng {} rồi",
                               "mụn xuất hiện {} trước", "khoảng {} gần đây em bị mụn", "{} gần đây em bị mụn", "{} trở lại đây mặt em lên mụn", "em bị mụn đã {}", "tình trạng này {} rồi"]).format(t), {"thoi_gian": v}
        v = rng.choice([x for x in VALUES[q] if x != UNKNOWN])
        ok = [(t, f) for t, f in self.mentions[q, v] if not clash(t, {**f, q: v}, used)]
        if not ok:
            return self.mention({**used, q: ""})
        text, extra = rng.choice(ok)
        return text, {**extra, q: v}

    def answer(self, q):
        rng, r = self.rng, self.rng.random()
        if r < 0.10:
            return rng.choice(self.answers["*", UNKNOWN] + self.answers.get((q, UNKNOWN), []) * 2)[0], {q: UNKNOWN}
        if r < 0.20:
            return rng.choice(self.answers["*", "lac_de"])[0] if rng.random() < 0.4 else self.trap({}), {}
        if q == "tuoi" and r < 0.28:
            t, v = school(rng)
            return t, {q: v}
        if q == "tuoi" and r < 0.6:
            n, v = age(rng)
            return rng.choice(["{}", "{}t", "{} tuổi", "em {}", "mình {} tuổi", "dạ {}"]).format(n), {q: v}
        if q == "thoi_gian" and r < 0.6:
            t, v = duration(rng)
            return rng.choice(["{}", "{} rồi", "khoảng {}", "tầm {}", "được {} rồi", "chắc {}"]).format(t), {q: v}
        v = rng.choice([o["id"] for o in Q[q]["options"]])
        own = self.answers[q, v]
        text, extra = rng.choice(self.answers["*yn", v] if q in YN and rng.random() < 0.25 else own)
        return text, {**extra, q: v}

    @staticmethod
    def fits(neutral, facts):
        """Câu kể nhiều vùng mâu thuẫn với câu đã nêu một vùng chính."""
        return "vi_tri" not in facts or not any(w in neutral for w in ("trán", "má ", "khắp", "đầy mặt"))

    def one(self):
        rng = self.rng
        if rng.random() < 0.5:
            q = rng.choice(list(Q))
            text, facts = self.answer(q)
            parts, used = [text], dict(facts) | {q: facts.get(q, "")}
            if rng.random() < 0.35:
                m, f = self.mention(used)
                parts.append(m)
                facts |= f
            if rng.random() < 0.25:
                parts.append(self.trap({**facts, q: ""}))
        else:
            q, parts, facts, used = None, [], {}, {}
            for _ in range(rng.choice([0, 0, 1, 1, 2, 2, 3, 3, 4, 5])):
                m, f = self.mention(used)
                parts.append(m)
                facts |= f
                used |= f
            parts += list(dict.fromkeys(self.trap(facts) for _ in range(rng.randint(0 if parts else 1, 4))))
            rng.shuffle(parts)
            if rng.random() < 0.3:
                parts.insert(0, rng.choice(self.traps.s["GREET"]))
        sep = rng.choice([", ", ", ", ". ", " ", " mà "]) if len(parts) == 2 else rng.choice([", ", ". ", ", "])
        text = parts[0]
        for x in parts[1:]:  # người thật nối câu không đều
            text += (rng.choice([" và ", " nhưng ", " với lại ", " mà "]) if rng.random() < 0.15 else sep) + x
        return q, noise(text, rng), facts


def row(q, text, facts):
    assert parse(target(facts)) == facts, (q, text, facts)
    return {"hoi": q, "cau": text, "prompt": prompt(q, text), "target": target(facts)}


def load_test(name):
    """Định dạng: ma_cau_hoi hoặc - | facts dạng a=b,c=d | câu"""
    out = []
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            q, facts, text = line.split("|", 2)
            out.append(row(None if q == "-" else q, text, pairs(facts)))
    return out


def build(seed=7):
    rng = random.Random(seed)
    answers = {(a, b): split(t, rng) for a, b, t in rows("phrases.txt")}
    mentions, neutral = {}, {"train": [], "val": []}
    for a, b, t in rows("mentions.txt"):
        s = split(t, rng)
        if a == "-":
            for k in neutral:
                neutral[k] += s[k]
        else:
            mentions[a, b] = s
    tests = {"test_real": load_test("test_real.txt"), "test_answers": load_test("test_answers.txt"),
             "test_final": load_test("test_final.txt"), "test_v3": load_test("test_v3.txt")}
    if (HERE / "test_hh.txt").exists():  # chỉ có ở máy, không commit
        tests["test_hh"] = load_test("test_hh.txt")
    blocked = {plain(r["cau"]).lower().strip(" .") for t in tests.values() for r in t if len(r["cau"].split()) > 2}
    data, seen = {}, set()
    for source in [mentions, answers]:  # câu gốc trùng nguyên văn câu test thì không dùng
        for parts in source.values():
            for p in parts:
                parts[p] = [x for x in parts[p] if plain(x[0]).lower() not in blocked]
    for part, n in (("val", N_VAL), ("train", N_TRAIN)):
        maker, data[part] = Maker(part, answers, mentions, neutral, rng), []
        while len(data[part]) < n:
            q, text, facts = maker.one()
            if (q, text) in seen or plain(text).lower().strip(" .") in blocked:
                continue
            seen.add((q, text))
            data[part].append(row(q, text, facts))
    return data | tests


if __name__ == "__main__":
    out = HERE / "kaggle_data"
    out.mkdir(exist_ok=True)
    for name, items in build().items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
        print(f"{name}: {len(items)}")
