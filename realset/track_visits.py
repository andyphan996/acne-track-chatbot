"""KG10 – chạy module theo dõi trên ảnh thật của cùng một người chụp nhiều lần.

    python -m realset.anonymize            # giữ nguyên mã ảnh cũ, cấp mã cho ảnh mới
    python -m vision.predict_folder        # M1 + M2 + M3 -> data/realset/predictions.jsonl
    python -m realset.track_visits         # -> data/realset/visits_report.md

`data/realset/private/visits.csv` (KHÔNG commit) do người thu thập điền, chỉ ghi ảnh CHÍNH DIỆN
(ngày dạng 2026-12-28 hoặc 28/12/2026; on_treatment là 1 nếu đang điều trị, 0 nếu không):
    image_id,date,on_treatment,treatment_start_date
    RS001_1,2026-12-28,1,2026-12-26
    RS001_4,2027-01-11,1,2026-12-26
Cột treatment_start_date không bắt buộc. Nếu thiếu, không suy ra ngày bắt đầu từ ảnh đầu.
Mỗi lần chụp được so với lần đầu của chính người đó (ảnh mốc). Các ảnh cùng ngày còn được so với nhau:
da không đổi nên trạng thái phải là "on_dinh", khác đi là báo nhầm.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from realset.anonymize import DATA
from realset.tables import read_table
from tracking.compare import compare

IMAGE_ID = re.compile(r"^RS(\d{3,})_(\d+)$")


def _day(text: str) -> date:
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"ngày không hợp lệ {text!r} (dùng 2026-12-28 hoặc 28/12/2026)")


def read_visits(path: Path) -> dict[int, list[tuple[date, int, str, bool, date | None]]]:
    """Gom ảnh theo người và sắp theo ngày, giữ ngày bắt đầu điều trị nếu có."""
    people, errors, seen = defaultdict(list), [], set()
    for line, r in read_table(path, ["image_id", "date", "on_treatment"]):
        m = IMAGE_ID.match(r["image_id"])
        try:
            if not m:
                raise ValueError(f"image_id không hợp lệ {r['image_id']!r}")
            if r["image_id"] in seen:
                raise ValueError(f"{r['image_id']} bị lặp")
            if r["on_treatment"] not in ("0", "1"):
                raise ValueError(f"on_treatment phải là 0 hoặc 1, đang là {r['on_treatment']!r}")
            day = _day(r["date"])
            treated = r["on_treatment"] == "1"
            start = _day(r["treatment_start_date"]) if r.get("treatment_start_date") else None
            if start and (not treated or start > day):
                raise ValueError("Ngày bắt đầu điều trị không phù hợp với lần chụp.")
            seen.add(r["image_id"])
            people[int(m[1])].append((day, int(m[2]), r["image_id"], treated, start))
        except ValueError as e:
            errors.append(f"dòng {line}: {e}")
    if errors:
        raise ValueError(f"{path.name}\n  " + "\n  ".join(errors))
    return {pid: sorted(shots) for pid, shots in people.items()}


def read_predictions(path: Path) -> dict[str, dict]:
    preds = [json.loads(s) for s in path.read_text("utf-8").splitlines() if s.strip()]
    if any("lesions" not in p for p in preds):
        raise ValueError(f"{path.name} không có kết quả M1, chạy lại: python -m vision.predict_folder")
    return {p["image_id"]: p for p in preds}


def _bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))[:, :, ::-1].copy()


def compare_visits(people: dict, preds: dict[str, dict], images: Path) -> tuple[list[dict], list[str]]:
    """Trả về (kết quả từng cặp, ghi chú về ảnh hay người bị bỏ qua)."""
    rows, notes = [], []
    for pid, shots in sorted(people.items()):
        ok = [s for s in shots if s[2] in preds and (images / f"{s[2]}.jpg").exists()]
        if len(ok) < len(shots):
            notes.append(f"thiếu file ảnh hoặc dự đoán: {', '.join(s[2] for s in shots if s not in ok)}")
        if len(ok) < 2:
            notes.append(f"RS{pid:03d} chỉ có {len(ok)} ảnh dùng được nên không có gì để so")
            continue
        pairs = [(ok[0], s) for s in ok[1:]]
        pairs += [(a, b) for a, b in zip(ok[1:], ok[2:]) if a[0] == b[0]]  # chụp lặp ở các buổi sau
        for (d0, _, a, _, _), (d1, _, b, treated, start) in pairs:
            days = (d1 - d0).days
            # Đo sai số lặp lại bằng luật thô, không dùng trạng thái giữ chỗ
            # của giao diện khi hai ảnh cùng ngày. Loại tác động của điều trị ở phép đo này.
            r = compare(_bgr(images / f"{a}.jpg"), _bgr(images / f"{b}.jpg"),
                        preds[a]["lesions"], preds[b]["lesions"], days or None, treated and days > 0,
                        treatment_days=(d1 - start).days if start and days else None)
            rows.append({"base": a, "new_image": b, "days": days, **r})
    return rows, notes


def to_markdown(rows: list[dict]) -> str:
    lines = ["# Theo dõi trên ảnh thật (KG10)", "",
             f"Số cặp: {len(rows)} · căn chỉnh được: {sum(r['aligned'] for r in rows)}"]
    same = [r for r in rows if r["days"] == 0]
    if same:
        lines += ["", "Các cặp cùng ngày chỉ dùng để đo sai số lặp lại của luật thô, không kết luận diễn tiến."]
    for name, group in (("Chụp lại cùng ngày", same), ("Trong đó căn chỉnh được", [r for r in same if r["aligned"]])):
        if group:
            wrong = sum(r["status"] != "on_dinh" for r in group)
            lines += ["", f"{name}: {len(group)} cặp · báo nhầm (khác `on_dinh`): {wrong} ({wrong / len(group):.0%})"]
    lines += ["", "| Ảnh mốc | Ảnh mới | Số ngày | Căn chỉnh | Trạng thái | Số đếm | Còn / mới / lặn | Lý do |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['base']} | {r['new_image']} | {r['days']} | {'có' if r['aligned'] else 'KHÔNG'} | {r['status']} | "
              f"{r['base_count']} → {r['new_count']} | {r['persisted']} / {r['new']} / {r['healed']} | {'; '.join(r['reasons'])} |"
              for r in rows]
    warnings = Counter(w for r in rows for w in r["warnings"])
    if warnings:
        lines += ["", "Cảnh báo:", *(f"- {w} ({n} cặp)" for w, n in warnings.most_common())]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--visits", type=Path, default=DATA / "private" / "visits.csv")
    ap.add_argument("--pred", type=Path, default=DATA / "predictions.jsonl")
    ap.add_argument("--images", type=Path, default=DATA / "images")
    ap.add_argument("--out", type=Path, default=DATA / "visits_report.md")
    args = ap.parse_args(argv)
    for p, how in ((args.visits, "xem mẫu ở --help"), (args.pred, "chạy: python -m vision.predict_folder")):
        if not p.exists():
            raise SystemExit(f"LỖI: chưa có {p} ({how})")
    try:
        rows, notes = compare_visits(read_visits(args.visits), read_predictions(args.pred), args.images)
    except ValueError as e:
        raise SystemExit(f"LỖI: {e}") from None
    md = to_markdown(rows)
    args.out.write_text(md, encoding="utf-8")
    print(md)
    for n in notes:
        print("BỎ QUA:", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
