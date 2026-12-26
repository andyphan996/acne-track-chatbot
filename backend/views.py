"""Gộp kết quả của một lần chụp nhiều góc: chính diện (bắt buộc), má trái, má phải (tùy chọn).

Mỗi vùng mặt chỉ lấy số đếm từ MỘT ảnh, nên một nốt mụn thấy ở hai ảnh không bị đếm hai lần:
má trái từ ảnh trái, má phải từ ảnh phải, trán / mũi / cằm từ ảnh chính diện. Thiếu ảnh bên nào thì
má bên đó lấy từ ảnh chính diện.
"""

from pathlib import Path

from tracking.pose import FRONTAL, LEFT, RIGHT

SIDES = {LEFT: "ma_trai", RIGHT: "ma_phai"}
SEVERITY = ("nhe", "trung_binh", "nang", "rat_nang")
SEVERITY_KEYS = ("severity", "severity_set", "severity_probs", "severity_hayashi", "severity_source")
SIDE_KEYS = ("lesions", "dark_spots", "counts_by_type", "counts_by_region", "image_size", *SEVERITY_KEYS)


def side_path(image: str, view: str) -> str:
    """images/<id>.jpg -> images/<id>_trai.jpg"""
    path = Path(image)
    return path.with_name(f"{path.stem}_{view}{path.suffix}").as_posix()


def image_paths(image: str) -> list[str]:
    """Mọi tệp ảnh có thể có của một lần chụp, dùng khi xóa. Ảnh chính đứng cuối: còn nó thì còn xóa lại được."""
    return [*(side_path(image, v) for v in SIDES), image]


def regions_for(available) -> dict[str, set[str]]:
    """Ảnh nào chịu trách nhiệm vùng nào."""
    taken = {v: {SIDES[v]} for v in SIDES if v in available}
    rest = {"tran", "ma_trai", "ma_phai", "mui", "cam"} - {r for s in taken.values() for r in s}
    return {FRONTAL: rest, **taken}


def merge(results: dict[str, dict]) -> dict:
    """{góc: kết quả predict} -> một kết quả cùng hợp đồng JSON, thêm `views` cho ảnh bên.

    `lesions`, `dark_spots`, `image_size` vẫn của ảnh chính diện vì hộp gắn với ảnh đó. `counts_*` là
    số đã gộp cả ba ảnh.
    """
    front = results[FRONTAL]
    if len(results) == 1:
        return front
    out = dict(front)
    owned = regions_for(results)
    by_type = dict.fromkeys(front["counts_by_type"], 0)
    by_region = dict.fromkeys(front["counts_by_region"], 0)
    for view, regions in owned.items():
        for lesion in results[view]["lesions"]:
            if lesion["region"] in regions:
                by_type[lesion["type"]] = by_type.get(lesion["type"], 0) + 1
                by_region[lesion["region"]] += 1
    out["counts_by_type"], out["counts_by_region"] = by_type, by_region

    # Mức độ: M2 học trên ảnh nửa mặt (ACNE04), nên đủ hai ảnh bên thì lấy bên nặng hơn.
    both = all(v in results for v in SIDES)
    pool = [v for v in (SIDES if both else results) if results[v]["lesions"]]
    pool = pool or [v for v in results if results[v]["lesions"]] or [FRONTAL]
    worst = max(pool, key=lambda v: (SEVERITY.index(results[v]["severity"]), len(results[v]["lesions"])))
    out.update({k: results[worst][k] for k in SEVERITY_KEYS if k in results[worst]}, severity_view=worst)

    # Loại mụn: giữ ảnh chính diện; chính diện không có tổn thương thì lấy ảnh bên nhiều tổn thương nhất.
    if not front.get("acne_type_probs"):
        side = max((v for v in results if v != FRONTAL), key=lambda v: len(results[v]["lesions"]))
        for key in ("acne_type_probs", "acne_type_set"):
            out[key] = results[side].get(key) or front.get(key) or type(front.get(key, []))()
    out["views"] = {v: {k: results[v][k] for k in SIDE_KEYS if k in results[v]} for v in results if v != FRONTAL}
    return out


def split(vision: dict) -> dict[str, dict]:
    """{góc: {lesions, ...}} của một lần chụp đã lưu, kể cả bản ghi cũ chỉ có một ảnh."""
    return {FRONTAL: vision, **vision.get("views", {})}
