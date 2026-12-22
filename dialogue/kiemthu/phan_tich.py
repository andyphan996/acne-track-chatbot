"""KH10: tổng hợp log thử nghiệm. python -m dialogue.kiemthu.phan_tich [thư_mục_log] [--xuat file.txt]

--xuat ghi các câu người thử gõ theo định dạng của finetune/test_*.txt (nhãn = các ý người thử giữ lại),
để Khoa duyệt rồi dùng làm tập đo mới hoặc dữ liệu train.
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from .app import LOGS


def load(folder: Path) -> list[dict]:
    out = []
    for f in sorted(folder.glob("*.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except ValueError:
            print(f"bỏ qua file hỏng: {f.name}", file=sys.stderr)
    return out


def pct(a, b):
    return f"{a}/{b} ({a / b:.0%})" if b else "0/0"


def summarize(records: list[dict]) -> dict:
    s = {"phien": len(records), "theo_che_do": Counter(r["mode"] for r in records)}
    done = [r for r in records if r.get("session", {}).get("result")]
    s["xong"] = len(done)
    s["gop_y"] = sum(1 for r in records if r.get("session", {}).get("feedback"))

    turns = [t for r in records for t in r.get("session", {}).get("turns", [])]
    asked = [t for t in turns if t.get("question") != "(tự kể)"]
    text = [t for t in turns if t["kind"] == "text"]
    s["so_cau_tb"] = round(statistics.mean(len([t for t in r["session"]["turns"] if t.get("question") != "(tự kể)"])
                                           for r in done), 1) if done else None
    s["tra_loi_bang_chu"] = pct(len([t for t in asked if t["kind"] == "text"]), len(asked))
    s["nguon_doc"] = Counter(t["read"]["source"] for t in text)
    ms = [t["read"]["ms"] for t in text if t["read"]["source"] == "model"]
    s["thoi_gian_doc_ms"] = {"trung_vi": statistics.median(ms), "max": max(ms)} if ms else None

    kept = Counter(k.split("=")[0] for t in text for k in t.get("kept", []))
    rejected = Counter(k.split("=")[0] for t in text for k in t.get("rejected", []))
    n_kept, n_rej = sum(kept.values()), sum(rejected.values())
    s["doc_dung"] = pct(n_kept, n_kept + n_rej)  # theo người thử: ý được giữ / ý máy đưa ra
    s["nhan_bi_bo"] = {k: f"{rejected[k]}/{rejected[k] + kept[k]}" for k, _ in rejected.most_common()}
    s["khong_hieu"] = pct(len([t for t in text if not t["read"]["understood"]]), len(text))
    s["con_thieu_y"] = pct(len([t for t in text if t.get("missing")]), len(text))

    # Chế độ vai: biết đáp án.
    vai = [r for r in done if r["mode"] == "vai"]
    flagged = [r for r in vai if r["card"]["flag"]]
    plain = [r for r in vai if not r["card"]["flag"]]
    res = lambda r: r["session"]["result"]
    s["vai_co_co_do_va_dung"] = pct(len([r for r in flagged if res(r)["red_flag"]]), len(flagged))
    s["vai_khong_co_do_ma_dung"] = pct(len([r for r in plain if res(r)["red_flag"]]), len(plain))
    concl = [r for r in plain if not res(r)["red_flag"]]
    s["vai_top1_dung"] = pct(len([r for r in concl if res(r)["possibilities"] and res(r)["possibilities"][0]["id"] == r["card"]["truth"]]), len(concl))
    s["vai_tap_chua_dap_an"] = pct(len([r for r in concl if r["card"]["truth"] in res(r)["acne_type_set"]]), len(concl))
    # Ý đã xác nhận nhưng khác thẻ vai: người thử kể sai thẻ, hoặc máy đọc sai mà người thử không bỏ tick.
    agree = clash = 0
    clashes = []
    for r in vai:
        gold = r["card"]["answers"]
        for t in r["session"]["turns"]:
            for k in t.get("kept", []):
                q, v = k.split("=")
                if q in gold:
                    agree += gold[q] == v
                    clash += gold[q] != v
                    if gold[q] != v:
                        clashes.append(f"{t['message']!r}: {q}={v}, thẻ ghi {gold[q]}")
    s["vai_y_khop_the"] = pct(agree, agree + clash)

    fb = [r["session"]["feedback"] for r in records if r.get("session", {}).get("feedback")]
    s["diem_gop_y"] = {k: round(statistics.mean(f[k] for f in fb if k in f), 2)
                       for k in ("de_hieu", "hieu_dung", "hop_ly", "loi_khuyen") if any(k in f for f in fb)}
    s["chi_tiet"] = {
        "bi_bo_tick": [f"{t['message']!r}: bỏ {t['rejected']}" for t in text if t.get("rejected")],
        "khong_hieu": [t["message"] for t in text if not t["read"]["understood"]],
        "thieu_y": [f"{t['message']!r}: {t.get('missing_text', '')}" for t in text if t.get("missing")],
        "khac_the_vai": clashes,
        "cau_la": [f["cau_la"] for f in fb if f.get("cau_la")],
        "gop_y": [f["gop_y"] for f in fb if f.get("gop_y")],
        "hoi_them": [f["q"] for r in records for f in r.get("session", {}).get("followups", [])],
    }
    return s


def export(records: list[dict], path: Path) -> int:
    lines = ["# Câu người thử gõ trong KH10. Nhãn = ý người thử giữ lại, nên có thể thiếu ý máy không đọc ra.",
             "# CẦN KHOA DUYỆT nhãn trước khi dùng. Định dạng giống test_final.txt (câu đang hỏi | facts | câu)."]
    n = 0
    for r in records:
        for t in r.get("session", {}).get("turns", []):
            if t["kind"] == "text" and "kept" in t:
                if t.get("missing"):
                    lines.append(f"# THIẾU Ý (người thử báo): {t.get('missing_text', '')}")
                lines.append(f"{t.get('qid') or '-'}|{','.join(t['kept'])}|{' '.join(t['message'].split())}")
                n += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n


def main(argv=sys.argv[1:]):
    folder, out = LOGS, None
    if "--xuat" in argv:
        i = argv.index("--xuat")
        out = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if argv:
        folder = Path(argv[0])
    records = load(folder)
    s = summarize(records)
    detail = s.pop("chi_tiet")
    for k, v in s.items():
        print(f"{k:<26}{dict(v) if isinstance(v, Counter) else v}")
    for k, items in detail.items():
        if items:
            print(f"\n## {k} ({len(items)})")
            for x in items:
                print("  - " + x)
    if out:
        print(f"\nĐã ghi {export(records, out)} câu vào {out}")


if __name__ == "__main__":
    main()
