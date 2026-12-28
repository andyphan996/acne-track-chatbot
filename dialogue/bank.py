"""Đọc và kiểm tra ngân hàng câu hỏi (KH1)."""
import json
from pathlib import Path

PATH = Path(__file__).parent / "data" / "questions.json"
UNKNOWN = "khong_biet"
# M3 đã nhìn thấy các đặc điểm này trên ảnh, nên giảm trọng số để không tính bằng chứng hai lần.
IMAGE_OVERLAP_POWER = 0.6
# Ba lớp câu hỏi bấm chọn (tình trạng mụn, thói quen, sản phẩm đang dùng), mỗi lớp đúng 5 câu (Khoa, 27/12/2026).
# Câu không có "layer" không hiện ô bấm chọn: chỉ nhận khi người dùng tự gõ và bộ đọc chữ hiểu được.
LAYERS = {"tinh_trang": "Tình trạng mụn", "thoi_quen": "Thói quen", "san_pham": "Sản phẩm đang dùng"}
PER_LAYER = 5


def load(path=PATH):
    bank = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(bank)
    for q in bank["questions"]:
        # "power" riêng của câu (ví dụ 0,5 cho câu ngữ cảnh ước lượng) thay cho mặc định.
        power = q.get("power", IMAGE_OVERLAP_POWER if q["image_overlap"] else 1.0)
        q["likelihood"] = {}
        for c, row in q["p"].items():
            w = [x**power for x in row]
            q["likelihood"][c] = [x / sum(w) for x in w]
    bank["by_id"] = {q["id"]: q for q in bank["questions"]}
    return bank


def validate(bank):
    classes = set(bank["classes"])
    ids = [q["id"] for q in bank["questions"]]
    assert len(ids) == len(set(ids)), "trùng id câu hỏi"
    for q in bank["questions"]:
        assert set(q["p"]) == classes == set(q["source"]), q["id"]
        for c, row in q["p"].items():
            assert len(row) == len(q["options"]), (q["id"], c)
            assert all(0 < x < 1 for x in row), (q["id"], c)
            assert abs(sum(row) - 1) < 1e-6, (q["id"], c)
            assert all(s in bank["sources"] for s in q["source"][c].split(",")), (q["id"], c)
        assert q.get("short"), q["id"]  # tên ngắn cho câu phản hồi "Mình ghi nhận: ..."
        assert q.get("layer", "tinh_trang") in LAYERS, q["id"]
        assert 0 < q.get("power", 1) <= 1, q["id"]
        assert "chat" not in q, q["id"]  # đã thay bằng "layer": có lớp thì có ô bấm chọn
    for layer in LAYERS:
        assert sum(q.get("layer") == layer for q in bank["questions"]) == PER_LAYER, layer
