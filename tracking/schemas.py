"""Định dạng JSON vào/ra của /tracking/compare (theo mục 3.1 tài liệu phân công)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Status = Literal["cai_thien", "on_dinh", "khong_dap_ung", "xau_di"]


class Lesion(BaseModel):
    """Một tổn thương, cùng định dạng `lesions` của /vision/predict."""

    model_config = ConfigDict(extra="allow")

    box: list[float] = Field(..., description="[x1, y1, x2, y2] theo pixel của ảnh gốc")
    type: str = "papule"
    region: str | None = None
    score: float | None = None

    @field_validator("box")
    @classmethod
    def _check_box(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            raise ValueError("box phải có 4 số [x1, y1, x2, y2]")
        x1, y1, x2, y2 = v
        if x2 <= x1 or y2 <= y1:
            raise ValueError("box phải có x2 > x1 và y2 > y1")
        return [float(x) for x in v]


class CompareRequest(BaseModel):
    base_lesions: list[Lesion]
    new_lesions: list[Lesion]
    days_between: int | None = Field(None, ge=0, description="Số ngày giữa hai lần chụp")
    on_treatment: bool = Field(False, description="Người dùng đang điều trị / chăm sóc theo hướng dẫn")


class RegionChange(BaseModel):
    base: int
    new: int
    delta: int
    new_lesions: int
    healed: int


class CompareResponse(BaseModel):
    status: Status
    delta_total: float = Field(..., description="Thay đổi tương đối của điểm tổn thương có trọng số")
    new: int = Field(..., description="Số tổn thương mới xuất hiện")
    healed: int = Field(..., description="Số tổn thương đã lặn")
    redness_change: float | None = Field(..., description="Thay đổi tương đối mức đỏ; null nếu không có ảnh")
    by_region: dict[str, RegionChange]
    # Trường bổ sung (không phá hợp đồng): giúp frontend và báo cáo.
    persisted: int
    base_count: int
    new_count: int
    area_change: float
    aligned: bool
    reasons: list[str]
    warnings: list[str]
