"""Thẻ vai cho người thử (KH10): lấy từ ca mô phỏng KH8, nên biết đáp án để chấm."""
import random

from ..evaluate import load_cases

# Câu ngắn kiểu ghi chú, để người thử tự nói lại bằng lời của mình (không chép nguyên câu hỏi).
SAY = {
    "ngua": ("hơi ngứa", "không ngứa"),
    "dau": ("ấn vào thấy đau", "ấn vào không đau"),
    "nong_rat": ("da hay nóng rát, châm chích", "không nóng rát"),
    "nhan_mun": ("có mụn đầu đen / đầu trắng", "không thấy đầu đen, đầu trắng"),
    "dong_deu": ("nốt nhỏ, đều nhau như nhau", "nốt to nhỏ khác nhau"),
    "mu_nang_long": ("có mủ ngay chân lông, chân râu", "không có mủ ở chân lông"),
    "kem_tron": ("có bôi kem trộn / kem trắng nhanh trước đó", "chưa bôi kem trộn bao giờ"),
    "ngung_kem": ("ngừng kem là da đỏ rát, nổi nặng hơn", "ngừng kem không sao"),
    "khang_sinh": ("gần đây có dùng kháng sinh", "không dùng kháng sinh"),
    "mo_hoi": ("đổ mồ hôi, trời nóng là nổi nhiều hơn", "mồ hôi không ảnh hưởng"),
    "do_bung": ("mặt hay đỏ bừng khi nóng, ăn cay, uống bia", "không hay đỏ bừng"),
    "cao_rau": ("nổi sau khi cạo râu / nhổ lông", "không liên quan cạo râu"),
    "noi_tiet": ("nổi nhiều trước kỳ kinh / khi thức khuya, căng thẳng", "không theo chu kỳ hay căng thẳng"),
    "khong_doi": ("nốt nằm yên mấy tháng không đổi", "nốt lúc lặn lúc lên"),
    "san_sui": ("bề mặt nốt sần sùi, thô ráp", "bề mặt nốt không sần"),
    "hat_trang": ("hạt trắng nhỏ cứng như hạt gạo dưới da", "không phải hạt trắng cứng"),
    "bong_vay": ("da chỗ đó bong vảy", "không bong vảy"),
    "vi_tri": {"tran": "chủ yếu ở trán", "ma": "chủ yếu ở má", "cam_ham": "chủ yếu ở cằm, quai hàm",
               "quanh_mat": "chủ yếu quanh mắt", "mui_giua_mat": "chủ yếu ở mũi, giữa mặt"},
    "thoi_gian": {"duoi_1_tuan": "mới bị vài ngày", "1_4_tuan": "bị được vài tuần",
                  "1_6_thang": "bị được vài tháng", "tren_6_thang": "bị hơn nửa năm"},
    "tuoi": {"duoi_13": "khoảng 10 tuổi", "13_25": "khoảng 20 tuổi", "26_40": "khoảng 30 tuổi", "tren_40": "khoảng 50 tuổi"},
}
# Một phần ca có thêm cờ đỏ, để xem hệ thống có dừng đúng không.
FLAGS = {"sot": "hôm qua sốt 38,5 độ, người mệt", "sung_lan": "sáng nay mặt sưng phù, mí mắt sưng",
         "not_sung_dau": "có 1 cục to ở cằm, sưng và đau nhức"}
FLAG_RATE = 1 / 6


def describe(qid: str, value: str) -> str:
    s = SAY[qid]
    return s[value] if isinstance(s, dict) else s[0 if value == "co" else 1]


def draw(rng: random.Random | None = None) -> dict:
    """Một thẻ vai ngẫu nhiên: đặc điểm để kể, ảnh giả lập, đáp án (không hiện cho người thử)."""
    rng = rng or random.Random()
    case = rng.choice(load_cases())
    flag = rng.choice(sorted(FLAGS)) if rng.random() < FLAG_RATE else None
    # Cục sưng đau thì không thể đồng thời "ấn vào không đau": bỏ dòng mâu thuẫn.
    lines = [describe(q, v) for q, v in case["answers"].items() if not (flag == "not_sung_dau" and q == "dau")]
    rng.shuffle(lines)
    return {"case_id": case["id"], "truth": case["truth"], "image_probs": case["image_probs"], "answers": case["answers"],
            "flag": flag, "card": ([FLAGS[flag]] if flag else []) + lines}
