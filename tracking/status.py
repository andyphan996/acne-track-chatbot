"""KG7 – luật 4 trạng thái: cải thiện / ổn định / không đáp ứng / xấu đi.

Luật (đề xuất, ngưỡng ở tracking/config.py):
1. Xuất hiện nốt/nang MỚI -> xấu đi.
2. Điểm tổn thương tăng >= 20% (và >= MIN_ABS_CHANGE điểm) -> xấu đi.
3. Điểm tổn thương tăng ít nhất MIN_ABS_CHANGE và mức đỏ tăng >= 25% -> xấu đi.
4. Điểm tổn thương giảm >= 20% (và >= MIN_ABS_CHANGE điểm) -> cải thiện.
5. Còn lại: nếu đang điều trị và đã >= 8 tuần -> không đáp ứng; ngược lại -> ổn định.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tracking import config


@dataclass
class StatusInput:
    base_score: float
    new_score: float
    new_severe: int
    redness_change: float | None = None
    days_between: int | None = None
    on_treatment: bool = False
    treatment_days: int | None = None


@dataclass
class StatusResult:
    status: str
    delta_total: float
    reasons: list[str] = field(default_factory=list)


def relative_change(base: float, new: float, floor: float = 1.0) -> float:
    return (new - base) / max(base, floor)


def decide_status(x: StatusInput) -> StatusResult:
    delta = relative_change(x.base_score, x.new_score)
    abs_change = x.new_score - x.base_score
    reasons: list[str] = []
    if x.days_between == 0:
        # Giữ mã tương thích với API bốn trạng thái. Giao diện đọc thêm inconclusive.
        return StatusResult("on_dinh", delta, ["Hai ảnh cùng ngày, chỉ đối chiếu số đếm."])

    if x.new_severe > 0:
        reasons.append(f"xuất hiện {x.new_severe} nốt/nang mới")
        return StatusResult("xau_di", delta, reasons)

    if delta >= config.WORSEN_REL and abs_change >= config.MIN_ABS_CHANGE:
        reasons.append(f"điểm tổn thương tăng {delta:+.0%}")
        return StatusResult("xau_di", delta, reasons)

    if (
        abs_change >= config.MIN_ABS_CHANGE
        and x.redness_change is not None
        and x.redness_change >= config.REDNESS_WORSEN_REL
    ):
        reasons.append(f"tổn thương tăng và mức đỏ tăng {x.redness_change:+.0%}")
        return StatusResult("xau_di", delta, reasons)

    if delta <= config.IMPROVE_REL and -abs_change >= config.MIN_ABS_CHANGE:
        reasons.append(f"điểm tổn thương giảm {delta:+.0%}")
        return StatusResult("cai_thien", delta, reasons)

    if x.on_treatment and x.treatment_days is not None and x.treatment_days >= config.NO_RESPONSE_DAYS:
        reasons.append(f"đã điều trị {x.treatment_days} ngày nhưng thay đổi chỉ {delta:+.0%}")
        return StatusResult("khong_dap_ung", delta, reasons)

    reasons.append(f"thay đổi nhỏ ({delta:+.0%})")
    return StatusResult("on_dinh", delta, reasons)
