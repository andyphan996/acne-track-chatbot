"""Luật cờ đỏ (KH2). stop = dừng hỏi; warn = cảnh báo nhưng vẫn nhận định."""

SCREENING_TEXT = "Trước tiên, hãy chọn tất cả các mục đúng với bạn hiện tại."
# Bộ nhãn gốc của Reader được giữ riêng để không đổi hợp đồng huấn luyện.
SCREENING = {
    "sot": "Sốt hoặc mệt lả kèm mụn bùng phát",
    "not_sung_dau": "Có nốt/cục lớn, sưng và đau nhiều",
    "sung_lan": "Sưng đỏ lan nhanh, hoặc sưng quanh mắt",
    "seo": "Mụn để lại sẹo lõm hoặc sẹo lồi",
    "ram_long_kinh_nguyet": "Rậm lông bất thường hoặc kinh nguyệt không đều",
}
SCREENING_OPTIONS = SCREENING | {
    "sjs_ten": "Phát ban lan nhanh kèm đau da, phồng rộp, bong da hoặc loét miệng",
    "mat_do_dau": "Mắt đỏ, đau, cộm, sợ ánh sáng hoặc nhìn mờ",
    "not_bat_thuong": "Nốt lớn nhanh, đổi màu, hay chảy máu hoặc vết loét lâu lành",
    "tram_cam": "Buồn bã kéo dài hoặc trầm cảm",
    "tu_hai": "Đang nghĩ đến việc làm hại bản thân hoặc tự tử",
    "duoi_13": "Người trong ảnh dưới 13 tuổi",
    "thai_bu": "Đang mang thai hoặc cho con bú",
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

    # Chỉ hướng dẫn tìm hỗ trợ, không kết luận bệnh từ lời kể.
    # https://www.nhs.uk/mental-health/feelings-symptoms-behaviours/behaviours/help-for-suicidal-thoughts/
    if "tu_hai" in s:
        add("tu_hai", "stop", "Cảm ơn bạn đã chia sẻ. Hãy nhờ một người bạn tin tưởng ở bên và tìm hỗ trợ y tế ngay. "
            "Nếu bạn vừa tự làm mình bị thương hoặc có thể làm hại mình lúc này, hãy gọi cấp cứu địa phương hoặc đến khoa cấp cứu ngay.")
    # https://www.nhs.uk/conditions/Stevens-Johnson-syndrome/
    if "sjs_ten" in s:
        add("sjs_ten", "stop", "Phát ban kèm đau da, phồng rộp, bong da hoặc loét miệng có thể nghiêm trọng. "
            "Hãy gọi cấp cứu địa phương hoặc nhờ người đưa đến khoa cấp cứu ngay.")
    # https://www.nhs.uk/conditions/rosacea/
    if "mat_do_dau" in s:
        add("mat_do_dau", "stop", "Bạn nên đi khám mắt khẩn trong hôm nay. Nếu thị lực thay đổi đột ngột hoặc mắt đỏ kèm đau khi nhìn ánh sáng, hãy đến khoa cấp cứu ngay.")
    if "sung_lan" in s:
        add("sung_lan", "stop", "Sưng đỏ lan nhanh hoặc sưng quanh mắt có thể là nhiễm trùng nặng. Bạn nên đến cơ sở y tế ngay hôm nay.")
    if "sot" in s:
        add("sot", "stop", "Sốt kèm mụn bùng phát cần được khám sớm. Bạn nên đến cơ sở y tế trong hôm nay.")
    if "not_sung_dau" in s:
        add("not_sung_dau", "stop", "Nốt lớn sưng đau cần bác sĩ da liễu khám sớm. Bạn không nên tự nặn.")
    # https://www.nhs.uk/conditions/non-melanoma-skin-cancer/symptoms/
    if "not_bat_thuong" in s:
        add("not_bat_thuong", "stop", "Nốt thay đổi, chảy máu hoặc vết loét lâu lành cần được bác sĩ khám trực tiếp sớm. Ảnh không đủ để loại trừ bệnh nghiêm trọng.")
    if "duoi_13" in s:
        add("duoi_13", "stop", "Ứng dụng chưa được đánh giá cho trẻ dưới 13 tuổi. Hãy nhờ cha mẹ hoặc người chăm sóc đưa trẻ đi khám bác sĩ.")
    # https://www.nice.org.uk/guidance/ng198/chapter/Recommendations
    if "tram_cam" in s:
        add("tram_cam", "warn", "Bạn có thể chia sẻ với người mình tin tưởng và nên tìm hỗ trợ từ bác sĩ hoặc chuyên gia sức khỏe tâm thần sớm.")
    if "thai_bu" in s:
        add("thai_bu", "warn", "Khi mang thai hoặc cho con bú, hãy hỏi bác sĩ trước khi dùng sản phẩm điều trị mụn.")
    # Câu "seo_cu" trong ngân hàng câu hỏi cùng nghĩa với ghi chú "seo" của bộ đọc.
    if "seo" in s or facts.get("seo_cu") == "co":
        add("seo", "warn", "Mụn đang để lại sẹo. Bạn nên khám bác sĩ da liễu sớm để hạn chế sẹo thêm.")
    if "ram_long_kinh_nguyet" in s:
        add("noi_tiet", "warn", "Mụn kèm rậm lông hoặc kinh nguyệt không đều có thể liên quan nội tiết. Bạn nên đi khám.")
    # https://www.nhs.uk/medicines/isotretinoin-roaccutane/
    if facts.get("isotretinoin") == "co":
        add("isotretinoin", "warn", "Bạn đang uống isotretinoin. Thuốc này cần bác sĩ kê đơn và theo dõi. "
            "Không tự dùng thêm sản phẩm trị mụn khác, tránh mang thai khi dùng thuốc, "
            "và báo ngay cho bác sĩ nếu tâm trạng thay đổi.")
    if facts.get("kem_tron") == "co":
        add("corticoid", "warn", "Bạn có dùng loại kem có thể chứa corticoid. Bạn nên mang sản phẩm đi khám sớm để bác sĩ hướng dẫn cách ngừng an toàn.")
    return out
