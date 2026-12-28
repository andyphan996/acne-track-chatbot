"""Sinh BANG_XAC_SUAT.md từ questions.json: python -m dialogue.render_table"""
import json
from pathlib import Path

from .bank import PATH

HEAD = ["Trứng cá", "Nấm", "Nang lông", "Corticoid", "Rosacea", "Mụn kê", "Mụn thịt", "Mụn cóc", "Khác"]


def kind(source):
    if source.startswith("UOC_LUONG"):
        return "est"
    return "desc" if all(s.endswith("_MOTA") for s in source.split(",")) else "num"


def render(bank):
    classes, sep = bank["classes"], "|---|" + "---|" * 9

    def cell(q, c, i):
        v = f"{q['p'][c][i]:.2f}".replace(".", ",")
        return {"num": f"**{v}**", "desc": f"{v}°", "est": v}[kind(q["source"][c])]

    out = ["# Bảng xác suất P(trả lời | loại mụn)", "",
           "Sinh tự động từ `data/questions.json`, không sửa tay. **In đậm**: dựa trên số liệu nghiên cứu (có thể đã điều chỉnh, xem Ghi chú). "
           "Dấu °: nguồn chỉ mô tả, con số là ước lượng. Còn lại: ước lượng của nhóm, chưa được bác sĩ xác nhận.", "",
           '## Câu có/không: P("Có" | loại mụn)', "", "| Câu hỏi | " + " | ".join(HEAD) + " |", sep]
    def title(q):
        # Câu bổ sung ngữ cảnh chỉ hỏi trên màn chụp ảnh và có trọng số riêng.
        return f"`{q['id']}` {q['text']}" + (f" *(ngữ cảnh, trọng số {q['power']:g})*".replace(".", ",") if "power" in q else "")

    for q in bank["questions"]:
        if len(q["options"]) == 2:
            out.append(f"| {title(q)} | " + " | ".join(cell(q, c, 0) for c in classes) + " |")
    for q in bank["questions"]:
        if len(q["options"]) > 2:
            out += ["", f"## {title(q)}", "", "| Trả lời | " + " | ".join(HEAD) + " |", sep]
            out += [f"| {o['label']} | " + " | ".join(cell(q, c, i) for c in classes) + " |" for i, o in enumerate(q["options"])]
    out += ["", "## Ghi chú từng ô", "", "| Câu hỏi | Loại mụn | Nguồn | Ghi chú |", "|---|---|---|---|"]
    names = dict(zip(classes, HEAD))
    out += [f"| `{q['id']}` | {names[c]} | {q['source'][c]} | {n} |" for q in bank["questions"] for c, n in q.get("note", {}).items()]
    out += ["", "## Nguồn", ""]
    out += [f"- `{k}`: {v['title']}. {v['note']}." + (f" {v['url']}" if v["url"] else "") for k, v in bank["sources"].items()]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(render(json.loads(Path(PATH).read_text(encoding="utf-8"))), end="")
