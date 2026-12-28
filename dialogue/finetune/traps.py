"""Câu gây nhiễu: nghe giống triệu chứng nhưng không phải điều người dùng nói về mụn của họ.

Ghép từ các ô chữ. Một phần chữ trong mỗi ô chỉ dùng cho val, nên val có câu nhiễu chưa gặp.
"""
OTHER = ["bạn em", "đứa bạn cùng phòng", "bạn cùng lớp em", "đồng nghiệp em", "hàng xóm nhà em", "bạn thân em", "người yêu em",
         "nhỏ bạn", "thằng bạn em", "cô giáo em", "mấy đứa trong lớp", "chị cùng công ty"]
OTHER_HAS = ["bị ngứa khắp mặt", "xài kem trộn bị hư da", "da dầu lắm", "bị sẹo rỗ", "hay nặn mụn", "bị mụn bọc", "bị mụn mủ", "đi khám da liễu rồi",
             "đang uống kháng sinh", "bị dị ứng mỹ phẩm", "bị sốt", "da khô bong tróc", "bị mụn cóc", "bị thâm nhiều", "dùng thuốc trị mụn khỏi rồi",
             "bị mụn đầu đen đầy mũi", "uống bia là đỏ mặt", "ngưng kem trộn cái mặt nát luôn", "da nhạy cảm", "bị đau khi nặn mụn",
             "trang điểm suốt", "đang uống acnotin", "đeo khẩu trang cả ngày", "bị khô mắt", "bôi retinol bị bong da", "uống thuốc tránh thai"]
SAYER = ["mẹ em", "bà ngoại em", "chị họ em", "cô bán hàng", "trên mạng", "ông xã em", "dì em", "bạn em", "người ta", "chị nhân viên spa"]
SAYS = ["nóng gan mới nổi mụn", "ăn cay là lên mụn", "nặn mụn dễ bị sẹo", "kem trộn hại da", "da dầu dễ lên mụn", "thức khuya là nổi mụn",
        "uống kháng sinh hại dạ dày", "mụn ở trán là do gan", "mụn ở cằm là do nội tiết", "ra nắng nhiều bị thâm", "mụn mủ thì phải nặn",
        "đổ mồ hôi nhiều bít lỗ chân lông", "cạo râu dễ bị viêm", "mụn ngứa là do nấm", "stress cũng làm nổi mụn",
        "đeo khẩu trang nhiều dễ nổi mụn", "retinol làm da bong", "trang điểm nhiều bít lỗ chân lông", "uống thuốc tránh thai đỡ mụn"]
TOPIC = ["nặn mụn", "ăn cay", "uống kháng sinh", "thức khuya", "dùng kem trộn", "ra nắng nhiều", "uống bia", "bị sốt", "cạo râu", "trang điểm",
         "uống thuốc trị mụn lúc có bầu", "đổ mồ hôi nhiều", "dị ứng mỹ phẩm", "rối loạn kinh nguyệt", "mụn bọc", "mụn mủ", "mụn ẩn", "mụn đầu đen",
         "acnotin", "retinol", "BHA", "thuốc tránh thai", "đeo khẩu trang", "tẩy da chết"]
ASK = ["{} có làm mụn nặng hơn không", "{} có để lại sẹo không", "{} có sao không", "{} có phải nguyên nhân không", "cho em hỏi về {}",
       "{} có nguy hiểm không ạ", "có phải {} thì da dễ hư không", "em muốn tìm hiểu về {}"]
HABIT = ["em uống vitamin C", "em uống vitamin E", "em uống kẽm", "em uống nước mát", "em uống trà xanh", "em đắp mặt nạ dưa leo", "em xông mặt bằng lá",
         "em bôi mật ong", "em dùng nước hoa hồng", "em dùng sữa rửa mặt", "em thoa kem dưỡng ẩm", "em dùng tẩy trang", "em dùng kem chống nắng",
         "em ăn nhiều rau", "em tập gym", "em uống collagen", "em bôi nha đam", "em dùng toner", "em uống sữa"]
WHEN = ["mỗi ngày", "được {} tuần", "{} tháng nay", "được {} tháng rồi", "ngày 2 lần", "cả năm nay", "từ {} tuần trước", "buổi tối", "lâu lâu mới dùng"]
ILL = ["em bị đau dạ dày", "em bị viêm xoang", "em hay chảy máu cam", "em bị thiếu máu", "em bị đau lưng", "em rụng tóc nhiều", "tóc em khô xơ",
       "tóc em bết dầu", "em bị tăng cân", "em bị viêm gan B", "em hay đau đầu", "em bị táo bón", "em bị cận", "em có nám ở mặt", "em bị tàn nhang",
       "em đang uống thuốc dạ dày", "em đang uống thuốc huyết áp", "em bị gàu", "em bị hôi miệng", "em bị nhiệt miệng"]
BODY = ["lưng", "ngực", "cánh tay", "đùi", "bụng", "chân", "vai", "bàn tay", "gáy"]
BODY_HAS = ["{} em cũng nổi mụn", "{} em bị khô nứt", "{} em bị ngứa", "ở {} cũng có mấy nốt", "{} em có sẹo", "{} em hay đau", "da {} em sần sùi", "{} em bị thâm"]
PLACE = ["trán", "hai bên má", "cằm", "mũi", "quai hàm", "thái dương", "má", "quanh miệng", "dưới cằm", "cánh mũi"]
PLACES = ["mụn nổi ở {}", "em bị mụn ở {}", "{} đều có mụn", "mụn mọc ở cả {}", "em nổi mụn vùng {}", "nhiều mụn ở {}", "da nổi mụn chỗ {}"]
FACE = ["mặt em nổi mụn nhiều lắm", "dạo này em lên mụn", "em bị mụn lâu rồi", "da em xấu lắm", "mặt em toàn mụn", "em khổ vì mụn", "mụn nhìn ghê lắm",
        "em nổi mụn li ti", "lỗ chân lông em to", "da em sạm đi", "da em không đều màu", "em bị mụn trứng cá", "mụn mọc khắp mặt", "cả mặt chỗ nào cũng có mụn",
        "tự nhiên mặt em nổi mụn", "em đang tuổi dậy thì", "em đi làm suốt", "em học bài nhiều", "em mới chuyển nhà", "em sắp cưới", "em sống ở Sài Gòn"]
WANT = ["em phải làm sao", "bác sĩ tư vấn giúp em", "em nên dùng gì", "có thuốc nào bôi không", "em có cần đi khám không", "khám ở đâu thì tốt", "chữa có hết không",
        "điều trị như thế nào", "em bị bệnh gì vậy", "em nên kiêng gì", "nên chăm sóc da sao cho đúng", "có cách nào hết nhanh không", "em xin cảm ơn",
        "mong bác sĩ trả lời", "em lo quá", "em tự ti lắm", "chi phí điều trị bao nhiêu", "có nên uống thuốc không", "dùng sữa rửa mặt nào thì tốt"]
GREET = ["chào bác sĩ", "bác sĩ ơi", "dạ chào bác sĩ", "xin chào", "cho em hỏi", "bs ơi cho em hỏi", "dạ em chào bác sĩ ạ", "ad ơi", "chào bạn", "dạ cho cháu hỏi"]


def halves(items, part):
    """Cứ 6 mục thì giữ 1 mục cho val."""
    return [x for i, x in enumerate(items) if (i % 6 == 5) == (part == "val")]


class Traps:
    def __init__(self, part, rng):
        self.rng = rng
        self.s = {k: halves(v, part) for k, v in globals().items() if k.isupper()}
        # Khung câu ít nên dùng chung; phần chữ bên trong vẫn tách.
        self.s |= {"ASK": ASK, "WHEN": WHEN, "BODY_HAS": BODY_HAS, "PLACES": PLACES, "GREET": GREET}
        self.s["PLACE"] = PLACE

    def pick(self, k):
        return self.rng.choice(self.s[k])

    def places(self):
        p = self.rng.sample(PLACE, self.rng.choice([2, 2, 3]))
        return self.pick("PLACES").format(self.rng.choice([", ", " và ", " với ", ","]).join(p[:-1]) + self.rng.choice([" và ", " với ", ", "]) + p[-1])

    def one(self, place_ok=True):
        kind = self.rng.choice(["other", "says", "ask", "habit", "ill", "body", "face", "want", "want"] + ["places"] * 2 * place_ok)
        if kind == "other":
            return f"{self.pick('OTHER')} {self.pick('OTHER_HAS')}"
        if kind == "says":
            return f"{self.pick('SAYER')} {self.rng.choice(['nói', 'bảo', 'kêu'])} {self.pick('SAYS')}"
        if kind == "ask":
            return self.pick("ASK").format(self.pick("TOPIC"))
        if kind == "habit":
            return f"{self.pick('HABIT')} {self.pick('WHEN').format(self.rng.randint(2, 6))}"
        if kind == "body":
            return self.pick("BODY_HAS").format(self.pick("BODY"))
        if kind == "places":
            return self.places()
        if kind == "face":
            x = self.pick("FACE")
            return x if place_ok or "khắp" not in x and "cả mặt" not in x else self.pick("WANT")
        return self.pick("ILL" if kind == "ill" else "WANT")
