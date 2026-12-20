"""Ngưỡng và trọng số của module theo dõi.

Các giá trị ở đây là ĐỀ XUẤT ban đầu, cần cả nhóm chốt (lý do từng ngưỡng: docs/khang/bao-cao-nhap.md, mục 3.4).
Đổi ở một chỗ này, không rải số cứng trong code.
"""

from __future__ import annotations

REGIONS = ("tran", "ma_trai", "ma_phai", "mui", "cam")

# Trọng số mức nặng của từng loại tổn thương khi tính "điểm tổn thương".
# Nốt/nang nặng hơn nhiều so với nhân mụn. Loại không có trong bảng dùng DEFAULT.
LESION_WEIGHTS: dict[str, float] = {
    "comedone": 0.5,
    "blackhead": 0.5,
    "whitehead": 0.5,
    "papule": 1.0,
    "pustule": 1.0,
    "nodule": 3.0,
    "cyst": 3.0,
    "scar": 0.0,  # sẹo không tính vào mức hoạt động của mụn
}
DEFAULT_LESION_WEIGHT = 1.0
SEVERE_TYPES = frozenset({"nodule", "cyst"})

# Luật 4 trạng thái.
IMPROVE_REL = -0.20  # điểm tổn thương giảm >= 20% -> cải thiện
WORSEN_REL = 0.20  # điểm tổn thương tăng >= 20% -> xấu đi
MIN_ABS_CHANGE = 2.0  # thay đổi tuyệt đối tối thiểu (đơn vị điểm), tránh 2 -> 1 thành "-50%"
REDNESS_WORSEN_REL = 0.25  # mức đỏ tăng >= 25% kèm số tổn thương tăng -> xấu đi
NO_RESPONSE_DAYS = 56  # điều trị >= 8 tuần mà không cải thiện -> không đáp ứng

# Ghép cặp: khoảng cách tâm tối đa, tính theo khoảng cách hai khóe mắt ngoài (IOD).
MATCH_MAX_DIST_IOD = 0.06
# Khi không có điểm mốc: tính theo đường chéo ảnh.
MATCH_MAX_DIST_DIAG = 0.02

# Mức đỏ: vòng da lành xung quanh = box phóng to RING_SCALE lần, trừ phần box.
RING_SCALE = 2.0
REDNESS_EPS = 2.0  # sàn mẫu số (đơn vị a*) khi tính thay đổi tương đối
