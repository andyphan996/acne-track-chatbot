"""9 lớp của M3 và bảng ánh xạ nhãn từ các nguồn dữ liệu công khai.

Khóa lớp dùng chung với Khoa (bảng xác suất hội thoại) và Phúc (JSON /vision/predict).
"""

from __future__ import annotations

import re

ALL_CLASSES = [
    "mun_trung_ca",  # 1. mụn trứng cá (acne vulgaris)
    "mun_nam",  # 2. mụn nấm (Malassezia folliculitis)
    "viem_nang_long",  # 3. viêm nang lông / mụn nhọt
    "mun_corticoid",  # 4. mụn do corticoid / kem trộn – không có ảnh công khai
    "rosacea",  # 5. rosacea
    "mun_ke",  # 6. mụn kê (milia)
    "mun_thit",  # 7. mụn thịt (syringoma)
    "mun_coc",  # 8. mụn cóc (wart)
    "khac",  # 9. khác
]

VI_NAMES = {
    "mun_trung_ca": "Mụn trứng cá",
    "mun_nam": "Mụn nấm",
    "viem_nang_long": "Viêm nang lông / mụn nhọt",
    "mun_corticoid": "Mụn do corticoid / kem trộn",
    "rosacea": "Rosacea (chứng đỏ mặt)",
    "mun_ke": "Mụn kê",
    "mun_thit": "Mụn thịt",
    "mun_coc": "Mụn cóc",
    "khac": "Khác",
}

# Ở tầng ảnh, lớp không có dữ liệu được gộp vào lớp gần nhất; hội thoại (Khoa) tách lại.
# Thêm "mun_nam": "mun_trung_ca" vào đây nếu sau KG1 lớp mụn nấm vẫn dưới ~50 ảnh.
DEFAULT_MERGE = {"mun_corticoid": "mun_trung_ca"}


def train_classes(merge: dict[str, str] | None = None) -> list[str]:
    merge = DEFAULT_MERGE if merge is None else merge
    return [c for c in ALL_CLASSES if c not in merge]


def apply_merge(label: str, merge: dict[str, str] | None = None) -> str:
    merge = DEFAULT_MERGE if merge is None else merge
    while label in merge:
        label = merge[label]
    return label


# ---- Ánh xạ nhãn theo nguồn -------------------------------------------------

FITZPATRICK17K = {
    "acne vulgaris": "mun_trung_ca",
    "acne": "mun_trung_ca",
    "folliculitis": "viem_nang_long",
    "rosacea": "rosacea",
    "milia": "mun_ke",
    "syringoma": "mun_thit",
    # lớp "khác": bệnh dễ nhầm với mụn trên mặt
    "seborrheic dermatitis": "khac",
    "perioral dermatitis": "khac",
    "lupus erythematosus": "khac",
    "sarcoidosis": "khac",
    "melasma": "khac",
    "basal cell carcinoma": "khac",
    "dermatomyositis": "khac",
    "allergic contact dermatitis": "khac",
}

# DermNet gán nhãn theo nhóm thư mục; tên file mang tên bệnh cụ thể -> lọc bằng từ khóa.
# Thứ tự quan trọng: luật đứng trước được ưu tiên.
DERMNET_RULES: list[tuple[str, str, str]] = [
    # (thư mục chứa, regex trên tên file, lớp)
    ("acne and rosacea", r"perioral", "khac"),
    ("acne and rosacea", r"rosacea|rhinophyma", "rosacea"),
    ("acne and rosacea", r"steroid", "mun_corticoid"),
    ("acne and rosacea", r"pityrosporum|malassezia|fungal", "mun_nam"),
    ("acne and rosacea", r"acne|comedo|cyst", "mun_trung_ca"),
    ("warts molluscum", r"molluscum", "khac"),
    ("warts molluscum", r"wart|verruca", "mun_coc"),
]

# Roboflow (bộ phân loại cộng đồng, 20 lớp): ánh xạ theo từ khóa trong tên lớp.
ROBOFLOW_RULES: list[tuple[str, str]] = [
    (r"fung|pityro|malassez", "mun_nam"),
    (r"folik|follic|furunc|boil", "viem_nang_long"),
    (r"perioral|dermatitis|eczema|melasma", "khac"),
    (r"rosacea", "rosacea"),
    (r"milia", "mun_ke"),
    (r"syringoma", "mun_thit"),
    (r"wart|verruca", "mun_coc"),
    (r"steroid", "mun_corticoid"),
    (r"acne|comedo|papul|pustul|nodul|cyst|blackhead|whitehead", "mun_trung_ca"),
]


def map_dermnet(folder: str, filename: str) -> str | None:
    f, n = folder.lower(), filename.lower()
    for folder_key, pattern, cls in DERMNET_RULES:
        if folder_key in f and re.search(pattern, n):
            return cls
    return None


def map_roboflow(class_name: str) -> str | None:
    n = class_name.lower().replace("_", " ").replace("-", " ")
    for pattern, cls in ROBOFLOW_RULES:
        if re.search(pattern, n):
            return cls
    return None


def map_scin(condition: str) -> str | None:
    """SCIN: nhãn bác sĩ dạng chữ tự do; tách lớp mụn, phần còn lại thành "khác"."""
    c = condition.lower()
    if re.search(r"\bacne\b", c):
        return "mun_trung_ca"
    if "folliculitis" in c:
        return "viem_nang_long"
    if "rosacea" in c and "perioral" not in c:
        return "rosacea"
    if re.search(r"\bmilia\b", c):  # không khớp "miliaria" (rôm sảy)
        return "mun_ke"
    if re.search(r"\bwarts?\b|verruca", c):
        return "mun_coc"
    return "khac"


def map_scin_weighted(weights: dict[str, float], min_margin: float = 1e-6) -> str | None:
    """Cộng trọng số các chẩn đoán của bác sĩ theo lớp M3; lớp đứng đầu phải hơn hẳn lớp thứ hai.

    Ví dụ {'Acne': 0.5, 'Folliculitis': 0.5} -> hoà giữa hai lớp -> None (bỏ ca này).
    """
    agg: dict[str, float] = {}
    for cond, w in weights.items():
        cls = map_scin(cond)
        agg[cls] = agg.get(cls, 0.0) + float(w)
    if not agg:
        return None
    ranked = sorted(agg.items(), key=lambda kv: -kv[1])
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < min_margin:
        return None
    return ranked[0][0]
