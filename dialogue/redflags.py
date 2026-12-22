"""Luật cờ đỏ (KH2). stop = dừng hỏi; warn = cảnh báo nhưng vẫn nhận định."""

SCREENING_TEXT = "Trước tiên, bạn có dấu hiệu nào dưới đây không? (chọn tất cả mục đúng)"
SCREENING = {
    "sot": "Sốt hoặc mệt lả kèm mụn bùng phát",
    "not_sung_dau": "Có nốt/cục lớn, sưng và đau nhiều",
    "sung_lan": "Sưng đỏ lan nhanh, hoặc sưng quanh mắt",
    "seo": "Mụn để lại sẹo lõm hoặc sẹo lồi",
    "ram_long_kinh_nguyet": "Rậm lông bất thường hoặc kinh nguyệt không đều",
}


def suggested(counts_by_type=None):
    """Dấu hiệu nên đánh dấu sẵn ở câu sàng lọc. Ảnh đếm được nốt/nang thì chỉ gợi ý, người dùng xác nhận mới dừng:
    bộ đếm báo nhầm nốt ở 29% ảnh val không có nốt (Thọ, docs/tho/ghi-chu-tich-hop.md). Khoa chốt 2026-12-22."""
    return ["not_sung_dau"] if (counts_by_type or {}).get("nodule", 0) >= 1 else []


def check(screening=(), facts=None, counts_by_type=None):
    facts = facts or {}
    s = set(screening)
    out = []

    def add(code, level, message):
        out.append({"code": code, "level": level, "message": message})

    if "sung_lan" in s:
        add("sung_lan", "stop", "Sưng đỏ lan nhanh hoặc sưng quanh mắt có thể là nhiễm trùng nặng. Bạn nên đến cơ sở y tế ngay hôm nay.")
    if "sot" in s:
        add("sot", "stop", "Sốt kèm mụn bùng phát cần được khám sớm. Bạn nên đến cơ sở y tế trong hôm nay.")
    if "not_sung_dau" in s:
        add("not_sung_dau", "stop", "Nốt lớn sưng đau cần bác sĩ da liễu khám sớm. Bạn không nên tự nặn.")
    if "seo" in s:
        add("seo", "warn", "Mụn đang để lại sẹo. Bạn nên khám bác sĩ da liễu sớm để hạn chế sẹo thêm.")
    if "ram_long_kinh_nguyet" in s:
        add("noi_tiet", "warn", "Mụn kèm rậm lông hoặc kinh nguyệt không đều có thể liên quan nội tiết. Bạn nên đi khám.")
    if facts.get("kem_tron") == "co":
        add("corticoid", "warn", "Bạn có dùng loại kem có thể chứa corticoid. Bạn nên mang sản phẩm đi khám sớm để bác sĩ hướng dẫn cách ngừng an toàn.")
    return out
