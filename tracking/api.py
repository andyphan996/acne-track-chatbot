"""API FastAPI cho module theo dõi: POST /tracking/compare.

Gửi dạng multipart/form-data:
- `payload`: chuỗi JSON theo `CompareRequest` (tối đa 500 tổn thương mỗi ảnh)
- `base_image`, `new_image`: file ảnh (không bắt buộc; thiếu ảnh thì không căn chỉnh, không tính mức đỏ)

Chạy thử riêng trên máy cục bộ: uvicorn tracking.api:app --host 127.0.0.1
Backend chung gắn router kèm điều kiện phiên người dùng.
"""

from __future__ import annotations

from ipaddress import ip_address
from threading import BoundedSemaphore

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, ImageOps
from pydantic import ValidationError

from tracking.compare import compare
from tracking.schemas import CompareRequest, CompareResponse

router = APIRouter(prefix="/tracking", tags=["tracking"])

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 16_000_000
_SLOTS = BoundedSemaphore(2)


def _read_image(f: UploadFile | None, name: str) -> np.ndarray | None:
    if f is None:
        return None
    if f.size is not None and f.size > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"{name} quá lớn (tối đa 15 MB)")
    try:
        with Image.open(f.file, formats=("JPEG", "PNG", "WEBP")) as raw:
            if raw.width * raw.height > MAX_PIXELS:
                raise HTTPException(413, f"{name} vượt quá 16 triệu điểm ảnh.")
            if getattr(raw, "is_animated", False):
                raise HTTPException(400, f"{name} phải là ảnh tĩnh.")
            ImageOps.exif_transpose(raw, in_place=True)
            return np.ascontiguousarray(np.asarray(raw.convert("RGB"))[:, :, ::-1])
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, f"{name} vượt quá 16 triệu điểm ảnh.") from exc
    # ModuleNotFoundError: ultralytics thay Image.open, gặp file lạ thì đòi pi_heif (ảnh HEIC)
    except (ModuleNotFoundError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(400, f"{name} không phải ảnh hợp lệ.") from exc


@router.post("/compare", response_model=CompareResponse)
def compare_endpoint(
    payload: str = Form(..., max_length=512 * 1024),
    base_image: UploadFile | None = File(None),
    new_image: UploadFile | None = File(None),
):
    try:
        req = CompareRequest.model_validate_json(payload)
    except ValidationError as e:
        detail = [{"loc": err["loc"], "msg": err["msg"]} for err in e.errors(include_url=False)]
        raise HTTPException(422, detail) from e
    if not _SLOTS.acquire(blocking=False):
        raise HTTPException(503, "Đang xử lý ảnh khác. Hãy thử lại sau.", headers={"Retry-After": "2"})
    try:
        b = _read_image(base_image, "Ảnh mốc")
        n = _read_image(new_image, "Ảnh mới")
        return compare(b, n, req.base_lesions, req.new_lesions, req.days_between,
                       req.on_treatment, treatment_days=req.treatment_days)
    finally:
        _SLOTS.release()


def _local_only(request: Request):
    try:
        if request.client and ip_address(request.client.host).is_loopback:
            return
    except ValueError:
        pass
    raise HTTPException(403, "Bản thử riêng chỉ dùng trên máy cục bộ.")


app = FastAPI(title="Tracking service")
app.include_router(router, dependencies=[Depends(_local_only)])
