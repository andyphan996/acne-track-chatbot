"""Demo: python -m dialogue.cli '{"mun_trung_ca":0.46,"mun_nam":0.38,"viem_nang_long":0.11,"khac":0.05}'

Có READER_URL (llama.cpp) thì gõ câu tự do thay cho số cũng được.
"""
import json
import sys

from . import llm, reader
from .step import StepIn, step

DEFAULT = {"mun_trung_ca": 0.46, "mun_nam": 0.38, "viem_nang_long": 0.11, "khac": 0.05}


def main():
    x = StepIn(acne_type_probs=json.loads(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT, asked=0)
    while not (r := step(x)).done:
        print("\n" + r.next_question)
        for i, o in enumerate(r.options, 1):
            print(f"  {i}. {o.label}")
        raw = input("Số (cách nhau bằng dấu phẩy, Enter = không có): " if r.multi_select else "Số: ").strip()
        if raw and not raw.replace(",", "").replace(" ", "").isdigit() and llm.URL and not r.multi_select:
            got = reader.read(raw, r.question_id)
            if not got["understood"]:
                print("Mình chưa hiểu, bạn chọn số giúp mình nhé.")
                continue
            print("Mình hiểu là: " + "; ".join(f"{u['label']} -> {u['value_label']}" for u in got["understood"]))
            if input("Đúng không? (c/k): ").strip().lower() not in ("c", "co", "có", "y"):
                continue
            x.facts |= got["facts"]
            x.reported = sorted(set(x.reported) | set(got["screening"]))
            x.asked += 1
            continue
        try:
            picks = [r.options[int(t) - 1].id for t in raw.split(",") if t.strip() and int(t) > 0]
            if r.multi_select:
                x.screening = picks
            else:
                x.facts[r.question_id] = picks[0]
                x.asked += 1
        except (ValueError, IndexError):
            print("Chưa hiểu, bạn chọn lại nhé.")
            continue
        for o in step(x).possibilities:
            print(f"  {o.name:<32}{o.prob:>4.0%}  {'█' * round(o.prob * 20):<20} {o.change * 100:+.0f}")
    print("\n" + r.answer)
    for c in r.citations:
        print(f"  [{c['n']}] {c['source']}: {c['url']}")


if __name__ == "__main__":
    main()
