"""KG7 – so sánh hai lần chụp, trả JSON của /tracking/compare."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from tracking import config
from tracking.alignment import apply_boxes, estimate_transform
from tracking.landmarks import LandmarkModelMissing, detect_landmarks
from tracking.matching import centers, match_lesions
from tracking.redness import paired_redness_change
from tracking.regions import FaceFrame, region_without_landmarks
from tracking.schemas import CompareResponse, Lesion
from tracking.status import StatusInput, decide_status, relative_change


def _as_lesions(items: Iterable) -> list[Lesion]:
    return [x if isinstance(x, Lesion) else Lesion.model_validate(x) for x in items]


def _boxes(lesions: list[Lesion]) -> np.ndarray:
    return np.array([l.box for l in lesions], dtype=np.float64).reshape(-1, 4)


def _weight(t: str) -> float:
    return config.LESION_WEIGHTS.get(t, config.DEFAULT_LESION_WEIGHT)


def _area(boxes: np.ndarray) -> float:
    if len(boxes) == 0:
        return 0.0
    return float(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).sum())


def _try_landmarks(image, given, label: str, warnings: list[str]):
    if given is not None:
        return np.asarray(given, dtype=np.float64)
    if image is None:
        return None
    try:
        lm = detect_landmarks(image)
    except (LandmarkModelMissing, ImportError, RuntimeError, cv2.error):
        message = "Chưa thể xác định điểm mốc khuôn mặt."
        if message not in warnings:
            warnings.append(message)
        return None
    if lm is None:
        warnings.append(f"Không thấy khuôn mặt trong {label}")
    return lm


def compare(
    base_image: np.ndarray | None,
    new_image: np.ndarray | None,
    base_lesions: Iterable,
    new_lesions: Iterable,
    days_between: int | None = None,
    on_treatment: bool = False,
    base_landmarks: np.ndarray | None = None,
    new_landmarks: np.ndarray | None = None,
    *,
    treatment_days: int | None = None,
) -> dict:
    """So sánh ảnh mốc với ảnh mới.

    Ảnh là mảng BGR (OpenCV). Có thể truyền sẵn điểm mốc (478x2) để khỏi chạy MediaPipe,
    hoặc bỏ trống ảnh (None) khi chỉ có danh sách tổn thương – khi đó không tính mức đỏ.
    """
    part = _analyse(base_image, new_image, base_lesions, new_lesions, base_landmarks, new_landmarks)
    return _conclude([part], days_between, on_treatment, treatment_days)


def compare_views(
    pairs: dict[str, tuple],
    regions: dict[str, set[str]],
    days_between: int | None = None,
    on_treatment: bool = False,
    *,
    treatment_days: int | None = None,
) -> dict:
    """So sánh hai lần chụp nhiều góc: ảnh cùng góc so với nhau, rồi gộp thành một kết luận.

    pairs: {góc: (ảnh mốc, ảnh mới, tổn thương mốc, tổn thương mới)}
    regions: {góc: các vùng mặt lấy từ góc đó}, không trùng nhau để một tổn thương chỉ tính một lần.
    """
    parts = [_analyse(*pair, regions=regions[view]) for view, pair in pairs.items()]
    return _conclude(parts, days_between, on_treatment, treatment_days)


@dataclass
class _Part:
    """Kết quả ghép cặp của một cặp ảnh."""

    base_regions: list[str]
    new_regions: list[str]
    base_score: float
    new_score: float
    new_severe: int
    pairs: int
    healed: list[str]  # vùng của từng tổn thương đã lặn
    new: list[str]  # vùng của từng tổn thương mới
    redness: float | None
    redness_pairs: int
    base_area: float
    new_area: float
    aligned: bool
    warnings: list[str]


def _analyse(
    base_image, new_image, base_lesions, new_lesions, base_landmarks=None, new_landmarks=None,
    regions: set[str] | None = None,
) -> _Part:
    warnings: list[str] = []
    base_l, new_l = _as_lesions(base_lesions), _as_lesions(new_lesions)
    base_b, new_b = _boxes(base_l), _boxes(new_l)

    lm_b = _try_landmarks(base_image, base_landmarks, "ảnh mốc", warnings)
    lm_n = _try_landmarks(new_image, new_landmarks, "ảnh mới", warnings)

    # 1. Căn chỉnh: đưa box của ảnh mới về hệ toạ độ ảnh mốc.
    aligned = False
    frame = None
    area_scale = 1.0
    if lm_b is not None and lm_n is not None:
        try:
            m = estimate_transform(lm_n, lm_b)
            new_b_aligned = apply_boxes(m, new_b)
            frame = FaceFrame(lm_b)
            max_dist = config.MATCH_MAX_DIST_IOD * frame.iod
            # Box bao dùng cho ghép tâm. Diện tích thật chỉ đổi theo |det(M)|.
            area_scale = abs(float(np.linalg.det(m[:, :2])))
            aligned = True
        except (RuntimeError, ValueError, cv2.error):
            frame = None
    if not aligned:
        new_b_aligned = new_b
        if base_image is not None and new_image is not None and base_image.shape[:2] != new_image.shape[:2]:
            # Hai ảnh khác kích thước (ảnh gửi lại bị thu nhỏ, chụp máy khác…): quy đổi box về cỡ ảnh mốc.
            # Thọ đo trên 17 ảnh val không thấy mặt, ảnh hai nhỏ hơn 10%: giữ được 309/369 tổn thương thay vì 80/369.
            sx = base_image.shape[1] / new_image.shape[1]
            sy = base_image.shape[0] / new_image.shape[0]
            new_b_aligned = new_b * np.array([sx, sy, sx, sy])
            area_scale = sx * sy
        warnings.append("Không căn chỉnh được hai ảnh; giả định hai ảnh chụp cùng góc")
        if base_image is not None:
            h, w = base_image.shape[:2]
        else:
            allb = np.vstack([base_b, new_b]) if len(base_b) + len(new_b) else np.zeros((1, 4))
            w, h = float(allb[:, 2].max() or 1), float(allb[:, 3].max() or 1)
        max_dist = config.MATCH_MAX_DIST_DIAG * float(np.hypot(w, h))

    # 2. Vùng mặt của từng tổn thương (theo hệ toạ độ ảnh mốc).
    def region_of(lesion: Lesion | None, center) -> str:
        if frame is not None:
            return frame.region_of(center)
        if lesion is not None and lesion.region in config.REGIONS:
            return lesion.region
        if base_image is not None:
            return region_without_landmarks(center, (base_image.shape[1], base_image.shape[0]))
        return region_without_landmarks(center, (w, h))

    reg_b = [region_of(l, c) for l, c in zip(base_l, centers(base_b))]
    # khi đã căn chỉnh, vùng của tổn thương mới tính lại từ box đã căn chỉnh
    reg_n = [region_of(None if aligned else l, c) for l, c in zip(new_l, centers(new_b_aligned))]

    # 3. Ghép cặp.
    mr = match_lesions(base_b, new_b_aligned, max_dist)

    # Chỉ giữ các vùng thuộc góc chụp này. Cặp đã ghép theo vùng của ảnh mốc, để một nốt mụn sát ranh giới
    # không thành "lặn" ở vùng này và "mới" ở vùng kia.
    if regions is None:
        keep_b, keep_n = range(len(base_l)), range(len(new_l))
    else:
        for i, j in mr.pairs:
            reg_n[j] = reg_b[i]
        keep_b = [i for i, r in enumerate(reg_b) if r in regions]
        keep_n = [j for j, r in enumerate(reg_n) if r in regions]
    in_b, in_n = set(keep_b), set(keep_n)
    pairs = [(i, j) for i, j in mr.pairs if i in in_b]
    healed = [i for i in mr.healed if i in in_b]
    new = [j for j in mr.new if j in in_n]

    # 4. Mức đỏ.
    redness, red_pairs = None, []
    if base_image is not None and new_image is not None:
        inflammatory = config.SEVERE_TYPES | {"papule", "pustule"}
        red_pairs = [(i, j) for i, j in pairs
                     if base_l[i].type in inflammatory and new_l[j].type in inflammatory]
        redness = paired_redness_change(base_image, new_image, base_b, new_b, red_pairs)
    else:
        warnings.append("Thiếu ảnh nên không tính mức đỏ")

    return _Part(
        base_regions=[reg_b[i] for i in keep_b],
        new_regions=[reg_n[j] for j in keep_n],
        base_score=sum(_weight(base_l[i].type) for i in keep_b),
        new_score=sum(_weight(new_l[j].type) for j in keep_n),
        new_severe=sum(1 for j in new if new_l[j].type in config.SEVERE_TYPES),
        pairs=len(pairs),
        healed=[reg_b[i] for i in healed],
        new=[reg_n[j] for j in new],
        redness=redness,
        redness_pairs=len(red_pairs),
        base_area=_area(base_b[list(keep_b)]),
        new_area=_area(new_b[list(keep_n)]) * area_scale,
        aligned=aligned,
        warnings=warnings,
    )


def _conclude(parts: list[_Part], days_between, on_treatment, treatment_days) -> dict:
    warnings: list[str] = []
    if days_between is not None and days_between < 3:
        warnings.append("Hai ảnh cách nhau dưới 3 ngày. Chưa đủ thời gian để đánh giá chắc chắn.")
    if on_treatment and treatment_days is None:
        warnings.append("Chưa có ngày bắt đầu điều trị nên chưa thể đánh giá thời gian điều trị.")
    warnings += [w for p in parts for w in p.warnings]
    warnings = list(dict.fromkeys(warnings))

    red = [(p.redness, p.redness_pairs) for p in parts if p.redness is not None]
    redness_change = sum(v * n for v, n in red) / sum(n for _, n in red) if red else None
    st = decide_status(
        StatusInput(
            base_score=sum(p.base_score for p in parts),
            new_score=sum(p.new_score for p in parts),
            new_severe=sum(p.new_severe for p in parts),
            redness_change=redness_change,
            days_between=days_between,
            on_treatment=on_treatment,
            treatment_days=treatment_days,
        )
    )

    def total(field: str, region: str) -> int:
        return sum(getattr(p, field).count(region) for p in parts)

    by_region = {}
    for r in config.REGIONS:
        nb, nn = total("base_regions", r), total("new_regions", r)
        by_region[r] = {
            "base": nb,
            "new": nn,
            "delta": nn - nb,
            "new_lesions": total("new", r),
            "healed": total("healed", r),
        }

    resp = CompareResponse(
        status=st.status,
        inconclusive=days_between == 0,
        delta_total=round(st.delta_total, 4),
        new=sum(len(p.new) for p in parts),
        healed=sum(len(p.healed) for p in parts),
        redness_change=None if redness_change is None else round(redness_change, 4),
        by_region=by_region,
        persisted=sum(p.pairs for p in parts),
        base_count=sum(len(p.base_regions) for p in parts),
        new_count=sum(len(p.new_regions) for p in parts),
        area_change=round(
            relative_change(sum(p.base_area for p in parts), sum(p.new_area for p in parts), floor=1.0), 4
        ),
        aligned=all(p.aligned for p in parts),
        reasons=st.reasons,
        warnings=warnings,
    )
    return resp.model_dump()
