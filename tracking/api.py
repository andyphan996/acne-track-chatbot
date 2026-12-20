"""API FastAPI cho module theo dõi: POST /tracking/compare.

Gửi dạng multipart/form-data:
- `payload`: chuỗi JSON theo `CompareRequest` (base_lesions, new_lesions, days_between, on_treatment)
- `base_image`, `new_image`: file ảnh (không bắt buộc; thiếu ảnh thì không căn chỉnh, không tính mức đỏ)

Chạy thử riêng: uvicorn tracking.api:app --reload
Phúc gắn vào backend chung: app.include_router(tracking.api.router)
"""

from __future__ import annotations

import cv2
import numpy as np
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from tracking.compare import compare
from tracking.schemas import CompareRequest, CompareResponse

router = APIRouter(prefix="/tracking", tags=["tracking"])

MAX_IMAGE_BYTES = 15 * 1024 * 1024


async def _read_image(f: UploadFile | None, name: str) -> np.ndarray | None:
    if f is None:
        return None
    data = await f.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"{name} quá lớn (tối đa 15 MB)")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, f"{name} không phải ảnh hợp lệ")
    return img


@router.post("/compare", response_model=CompareResponse)
async def compare_endpoint(
    payload: str = Form(...),
    base_image: UploadFile | None = File(None),
    new_image: UploadFile | None = File(None),
):
    try:
        req = CompareRequest.model_validate_json(payload)
    except ValidationError as e:
        detail = [{"loc": err["loc"], "msg": err["msg"]} for err in e.errors(include_url=False)]
        raise HTTPException(422, detail) from e
    b = await _read_image(base_image, "base_image")
    n = await _read_image(new_image, "new_image")
    return compare(b, n, req.base_lesions, req.new_lesions, req.days_between, req.on_treatment)


app = FastAPI(title="Tracking service")
app.include_router(router)
