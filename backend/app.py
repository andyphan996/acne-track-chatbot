"""Backend chung (PH3, PH7): ảnh -> cổng chất lượng -> M1/M2/M3 -> hội thoại -> theo dõi.

Chạy: uvicorn backend.app:app --port 8000   (mở http://localhost:8000)
API spec: backend/README.md và http://localhost:8000/docs
"""

import asyncio
import html
import logging
import mimetypes
import os
import secrets
import time
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from threading import Lock, Thread
from typing import Literal

import cv2
import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dialogue import advisor, reader
from dialogue.api import ReadIn, ReadOut
from dialogue.step import StepIn, StepOut, step
from tracking.api import router as tracking_router
from tracking.compare import compare, compare_views
from tracking.pose import FRONTAL, LEFT, RIGHT

from . import (
    access,
    chat,
    config,
    identity,
    partners,
    preprocess,
    product_ocr,
    products,
    quality,
    quota,
    vetting,
    views,
)
from .access import embed_or_user, optional_embed_or_user, user
from .db import DB, now
from .services import DISCLAIMER, Vision

# Một số bản Windows chưa có kiểu MIME WebP trong registry.
mimetypes.add_type("image/webp", ".webp")
logging.basicConfig(level=logging.INFO)
INFERENCE = Lock()
View = Literal["chinh_dien", "trai", "phai"]
FRONTEND = config.ROOT / "frontend" / "dist"
SEVERITY_NAMES = {"nhe": "Nhẹ", "trung_binh": "Trung bình", "nang": "Nặng", "rat_nang": "Rất nặng"}
REGION_NAMES = {
    "tran": "Trán",
    "ma_trai": "Má trái",
    "ma_phai": "Má phải",
    "mui": "Mũi",
    "cam": "Cằm",
}
STATUS_NAMES = {
    "cai_thien": "Cải thiện",
    "on_dinh": "Ổn định",
    "khong_dap_ung": "Không đáp ứng",
    "xau_di": "Xấu đi",
}


def warm_up(vision):
    """Chạy thử một ảnh trống lúc mở máy chủ, để ảnh đầu tiên của người dùng không phải chờ nạp mô hình."""
    with INFERENCE:
        try:
            vision.warm_up()
        except Exception:
            logging.exception("Không khởi động sẵn được mô hình.")


async def retention(db, data_dir, stop):
    while not stop.is_set():
        try:
            await asyncio.to_thread(db.purge_expired, data_dir, int(time.time()))
        except Exception:
            logging.exception("Không thể hoàn tất dọn dữ liệu hết hạn.")
        try:
            await asyncio.wait_for(stop.wait(), timeout=3600)
        except TimeoutError:
            pass


@asynccontextmanager
async def lifespan(app):
    app.state.db = DB(config.DATA_DIR / "app.sqlite3")
    try:
        app.state.vision = Vision()
        Thread(target=warm_up, args=(app.state.vision,), daemon=True).start()
        app.state.reader_health = access.ReaderHealth()
        app.state.advisor_health = access.ReaderHealth(advisor.URL)
        (config.DATA_DIR / "images").mkdir(parents=True, exist_ok=True)
        stop = asyncio.Event()
        worker = asyncio.create_task(retention(app.state.db, config.DATA_DIR, stop))
        try:
            yield
        finally:
            stop.set()
            await worker
    finally:
        app.state.db.conn.close()


app = FastAPI(title="Trợ lý mụn trên mặt", version="1", lifespan=lifespan)
app.include_router(access.router)
app.include_router(tracking_router, dependencies=[Depends(access.evaluation)])
app.add_middleware(access.Limits)


_EMBED_CROSS_SITE_PATHS = {
    "/api/embed/session",
    "/api/embed/config",
    "/api/bookings",
    "/api/scans",
    "/api/quality",
    "/api/users/me",
}


@app.middleware("http")
async def privacy(request, call_next):
    path = request.url.path.rstrip("/") or "/"
    if (
        request.method not in {"GET", "HEAD"}
        and request.headers.get("sec-fetch-site") == "cross-site"
    ):
        is_embed_scan_delete = (
            request.method == "DELETE" and path.startswith("/api/scans/") and path.count("/") == 3
        )
        allowed_cross_site = path == "/api/embed/session" or (
            (path in _EMBED_CROSS_SITE_PATHS or is_embed_scan_delete)
            and partners.verify_embed_token(request.headers.get("x-embed-session")) is not None
        )
        if not allowed_cross_site:
            return JSONResponse({"detail": "Yêu cầu khác nguồn."}, status_code=403)
    response = await call_next(request)
    is_embed_page = path == "/embed"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    if not is_embed_page:
        response.headers["X-Frame-Options"] = "DENY"
    if request.url.scheme == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    if request.url.path not in {"/docs", "/docs/oauth2-redirect", "/redoc"}:
        ancestors = (
            partners.embed_frame_ancestors(request.query_params.get("partner"))
            if is_embed_page
            else "'none'"
        )
        response.headers["Content-Security-Policy"] = (
            f"default-src 'self'; object-src 'none'; frame-ancestors {ancestors}; base-uri 'none'; "
            "script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; "
            "img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'"
        )
    if request.url.path.startswith(("/assets/", "/api/assets/")):
        response.headers["Cache-Control"] = "public, max-age=86400"
    else:
        response.headers["Cache-Control"] = "no-store"
    return response


def db() -> DB:
    return app.state.db


def read_upload(f: UploadFile) -> bytes:
    data = f.file.read(config.MAX_IMAGE_BYTES + 1)
    if len(data) > config.MAX_IMAGE_BYTES:
        raise HTTPException(413, "Ảnh quá lớn (tối đa 10 MB).")
    return data


def fit_size(bgr: np.ndarray) -> np.ndarray:
    """Đưa ảnh về cỡ mô hình làm việc tốt: thu ảnh lớn, phóng ảnh nhỏ. Ảnh lưu cùng cỡ nên hộp vẫn khớp."""
    h, w = bgr.shape[:2]
    side = min(max(h, w, config.UPSCALE_SIDE), config.STORE_MAX_SIDE)
    if side == max(h, w):
        return bgr
    s = side / max(h, w)
    size = max(1, round(w * s)), max(1, round(h * s))
    return cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


# ---------- ảnh ----------
@app.get("/api/assets/face_landmarker.task")
def face_landmarker_asset():
    """Phục vụ mô hình điểm mốc MediaPipe nội bộ cho camera eKYC WASM."""
    env_path = os.getenv("FACE_LANDMARKER_MODEL", "").strip()
    path = Path(env_path) if env_path else config.MODELS_DIR / "face_landmarker.task"
    if not path.is_file():
        raise HTTPException(404, "Không tìm thấy tệp mô hình điểm mốc khuôn mặt.")
    return FileResponse(
        path,
        media_type="application/octet-stream",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/api/quality", dependencies=[Depends(embed_or_user)])
def check_quality(image: UploadFile = File(...), view: View = Form(FRONTAL)):
    with INFERENCE:
        return quality.inspect_upload(read_upload(image), view, app.state.vision.looks_like_skin)[1]


@app.post("/api/quality/batch", dependencies=[Depends(embed_or_user)])
def check_quality_batch(images: list[UploadFile] = File(...)):
    if not images or len(images) > 3:
        raise HTTPException(422, "Vui lòng chọn từ 1 đến 3 ảnh để kiểm tra.")
    items = [(f.filename or f"image_{i + 1}.jpg", read_upload(f)) for i, f in enumerate(images)]
    with INFERENCE:
        return quality.auto_assign_batch(items, app.state.vision.looks_like_skin)


def predict(bgr, need_m3: bool = True):
    try:
        return app.state.vision.predict(np.ascontiguousarray(bgr[:, :, ::-1]), need_m3=need_m3)
    except ValueError as exc:
        raise HTTPException(422, "Ảnh chưa phù hợp. Hãy thử ảnh khác.") from exc
    except Exception as exc:
        logging.exception("Không chạy được mô hình")
        raise HTTPException(503, "Không chạy được mô hình. Kiểm tra trọng số và thư viện.") from exc


@app.post("/vision/predict", dependencies=[Depends(access.evaluation)])
def vision_predict(image: UploadFile = File(...)):
    """API đánh giá mô hình. Không lưu ảnh và không áp ngưỡng chụp của ứng dụng."""
    with INFERENCE:
        bgr = quality.decode(read_upload(image))
        if bgr is None:
            raise HTTPException(400, quality.MESSAGES["unreadable"])
        return predict(fit_size(bgr))


def visible_vision(vision):
    if not sum(vision["counts_by_type"].values()):
        out = dict(
            vision,
            lesions=[],
            severity=None,
            severity_set=[],
            severity_probs={},
            acne_type_probs={},
            acne_type_set=[],
        )
        if "views" in out:
            out["views"] = {v: dict(data, lesions=[]) for v, data in out["views"].items()}
        return out
    return vision


def public(scan: dict, detail=True) -> dict:
    keys = (
        "id",
        "created",
        "width",
        "height",
        "on_treatment",
        "treatment_start_date",
        "demo",
        "revision",
    )
    result = {k: scan[k] for k in keys}
    result["vision"] = visible_vision(scan["vision"])
    result["created_at"] = datetime.fromisoformat(scan["created"]).astimezone().isoformat()
    state = chat.resume(result["vision"], scan["dialogue"])
    if detail:
        result.update(
            quality=scan["quality"],
            messages=state["messages"],
            output=state["output"],
            notes=state.get("notes", []),
            context=chat.context_items(state["state"]),
            can_undo=state.get("can_undo", False),
        )
    result["done"] = state["output"]["done"]
    return result


def treatment_date(enabled: bool, start: date | None, captured: date):
    if start is not None and not enabled:
        raise HTTPException(422, "Chỉ nhập ngày bắt đầu khi bạn đang điều trị.")
    if start is not None and start > captured:
        raise HTTPException(422, "Ngày bắt đầu điều trị phải trùng hoặc trước ngày chụp.")
    return start.isoformat() if start else None


@app.get("/api/context")
def context_questions():
    """Ba lớp câu hỏi bổ sung (tình trạng mụn, thói quen, sản phẩm), hỏi trong lúc chờ phân tích ảnh."""
    return chat.context_questions()


@app.post("/api/scans", status_code=201)
def new_scan(
    image: UploadFile = File(...),
    image_left: UploadFile | None = File(None, description="Ảnh thấy rõ má trái của người chụp"),
    image_right: UploadFile | None = File(None, description="Ảnh thấy rõ má phải của người chụp"),
    on_treatment: bool = Form(False),
    consent: bool = Form(False),
    treatment_start_date: date | None = Form(None),
    same_person_confirmed: bool = Form(False),
    actor: tuple[str, str | None] = Depends(embed_or_user),
):
    uid, embed_partner = actor
    if not consent:
        raise HTTPException(422, "Cần đồng ý lưu ảnh và hội thoại.")
    start = treatment_date(on_treatment, treatment_start_date, date.today())
    if embed_partner is None:
        quota.enforce_b2c_quota(db(), uid)
    uploads = {FRONTAL: image, LEFT: image_left, RIGHT: image_right}
    raw_bytes = {view: read_upload(upload) for view, upload in uploads.items() if upload is not None}
    raw_photos, reports = {}, {}
    photos, prep_by_view = {}, {}
    ident = None
    sid = secrets.token_hex(16)
    with INFERENCE:
        # Chốt kiểm tra hạn mức nguyên tử ngay trong khóa suy luận cho tới sau db().add_scan()
        # để tránh race condition TOCTOU khi nhiều yêu cầu song song gửi cùng lúc.
        if embed_partner is None:
            quota.enforce_b2c_quota(db(), uid)
        # Kiểm tra đủ mọi ảnh trước, rồi đối chiếu cùng khuôn mặt và tiền xử lý trước khi chạy mô hình.
        for view, data in raw_bytes.items():
            bgr, q, pts = quality.inspect_with_landmarks(
                data, view, app.state.vision.looks_like_skin
            )
            if app.state.vision.mode == "real" and q.get("detector") in ("haar", "none"):
                raise HTTPException(503, "Chưa thể xác định điểm mốc mặt ở chế độ thật.")
            if not q["ok"]:
                raise HTTPException(422, q | {"view": view})
            raw_photos[view], reports[view] = (bgr, pts), q
        if len(raw_photos) >= 2:
            ident = identity.verify_batch(raw_photos)
            if ident["status"] == "mismatch":
                raise HTTPException(
                    422,
                    {"code": "identity_mismatch", "message": ident["message"], "identity": ident},
                )
            if ident["status"] == "uncertain" and not same_person_confirmed:
                raise HTTPException(
                    422,
                    {"code": "identity_uncertain", "message": ident["message"], "identity": ident},
                )
            if ident["status"] == "uncertain" and same_person_confirmed:
                ident = ident | {"confirmed": True}
        for view, (bgr, _) in raw_photos.items():
            prepped, prep_meta = preprocess.prepare_for_model(bgr, reports[view])
            photos[view] = fit_size(prepped)
            prep_by_view[view] = prep_meta
        front_res = predict(photos[FRONTAL])
        results = {FRONTAL: front_res}
        need_side_m3 = not sum(front_res["counts_by_type"].values())
        for view, photo in photos.items():
            if view != FRONTAL:
                results[view] = predict(photo) if need_side_m3 else predict(photo, need_m3=False)
        vision = visible_vision(views.merge(results))
        small, q = photos[FRONTAL], reports.pop(FRONTAL)
        if reports:
            q = q | {"views": reports}
        front_prep = dict(prep_by_view[FRONTAL])
        side_prep = {v: m for v, m in prep_by_view.items() if v != FRONTAL}
        if side_prep:
            front_prep["views"] = side_prep
        q = q | {"preprocessing": front_prep}
        if ident is not None:
            q = q | {"identity": ident}
        rel = f"images/{sid}.jpg"
        files = {}
        for view, photo in photos.items():
            ok, buf = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise HTTPException(500, "Không lưu được ảnh.")
            files[rel if view == FRONTAL else views.side_path(rel, view)] = buf.tobytes()
        purge_ttl = partners.EMBED_TTL_SECONDS if embed_partner else config.RETENTION_SECONDS
        scan = {
            "id": sid,
            "user_id": uid,
            "created": now(),
            "purge_after": int(time.time()) + purge_ttl,
            "image": rel,
            "width": small.shape[1],
            "height": small.shape[0],
            "on_treatment": on_treatment,
            "treatment_start_date": start,
            "quality": q,
            "vision": vision,
            "demo": bool(vision.get("demo") or vision.get("mock")),
            "dialogue": chat.start(vision),
            "source": f"embed:{embed_partner}" if embed_partner else "b2c",
        }
        try:
            for name, data in files.items():
                (config.DATA_DIR / name).write_bytes(data)
            db().add_scan(scan)
        except Exception:
            for name in files:
                (config.DATA_DIR / name).unlink(missing_ok=True)
            raise
    return public(get_scan(sid, uid))


@app.get("/api/scans")
def list_scans(uid: str = Depends(user)):
    return [public(s, detail=False) for s in db().scans(uid)]


def get_scan(sid: str, uid: str) -> dict:
    s = db().scan(sid, uid)
    if s is None:
        raise HTTPException(404, "Không có lần chụp này.")
    return s


@app.get("/api/scans/{sid}")
def scan_detail(sid: str, actor: tuple[str, str | None] = Depends(embed_or_user)):
    return public(get_scan(sid, actor[0]))


@app.get("/api/scans/{sid}/image")
def scan_image(sid: str, view: View = FRONTAL, actor: tuple[str, str | None] = Depends(embed_or_user)):
    image = get_scan(sid, actor[0])["image"]
    path = config.DATA_DIR / (image if view == FRONTAL else views.side_path(image, view))
    if not path.is_file():
        raise HTTPException(404, "Ảnh không còn trên máy chủ.")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/scans/{sid}/recommendations")
def scan_recommendations(
    sid: str,
    partner: str | None = None,
    actor: tuple[str, str | None] = Depends(embed_or_user),
):
    uid, embed_partner = actor
    scan = get_scan(sid, uid)
    pid = embed_partner or partner
    extra = db().list_partner_products(pid) if pid else []
    return products.recommend_for_scan(scan, partner_id=pid, extra_partner_products=extra)


@app.delete("/api/scans/{sid}")
def delete_scan(sid: str, actor: tuple[str, str | None] = Depends(embed_or_user)):
    uid = actor[0]
    path = db().delete_scan(sid, uid)
    if path is None:
        raise HTTPException(404, "Không có lần chụp này.")
    for name in views.image_paths(path):
        (config.DATA_DIR / name).unlink(missing_ok=True)
    return {"ok": True}


class DialogueRecord(BaseModel):
    facts: dict[str, str] = Field(default_factory=dict)
    screening: list[str] | None = None
    reported: list[str] = Field(default_factory=list)
    asked: int = Field(default=0, ge=0)
    result: dict = Field(default_factory=dict)  # StepOut cuối cùng


@app.put("/api/scans/{sid}/dialogue", dependencies=[Depends(access.evaluation)])
def save_dialogue(sid: str, x: DialogueRecord, uid: str = Depends(user)):
    current = get_scan(sid, uid)
    if current["revision"] or not db().save_chat(sid, uid, 0, x.model_dump()):
        raise HTTPException(409, "Hội thoại đã thay đổi. Hãy tải lại trang.")
    return {"ok": True}


class ContextIn(BaseModel):
    revision: int = Field(ge=0)
    context: dict[str, str] = Field(default_factory=dict, max_length=40)


@app.put("/api/scans/{sid}/context")
def save_context(sid: str, body: ContextIn, uid: str = Depends(user)):
    """Câu trả lời 3 lớp câu hỏi. Chỉ nhận khi hội thoại chưa bắt đầu."""
    current = get_scan(sid, uid)
    state = chat.resume(current["vision"], current["dialogue"])
    if current["revision"] != body.revision or state["messages"]:
        raise HTTPException(409, "Hội thoại đã bắt đầu. Hãy trả lời trong khung trò chuyện.")
    dialogue = chat.start(visible_vision(current["vision"]), chat.check_context(body.context))
    if not db().save_chat(sid, uid, body.revision, dialogue):
        raise HTTPException(409, "Hội thoại đã thay đổi. Hãy tải lại trang.")
    return public(get_scan(sid, uid))


@app.post("/api/scans/{sid}/chat")
def reply(sid: str, body: chat.Reply, uid: str = Depends(user)):
    current = get_scan(sid, uid)
    if current["revision"] != body.revision:
        raise HTTPException(409, "Hội thoại đã thay đổi. Hãy tải lại trang.")
    state = chat.resume(current["vision"], current["dialogue"])
    chat.advance(state, body, visible_vision(current["vision"]))
    if not db().save_chat(sid, uid, body.revision, state):
        raise HTTPException(409, "Hội thoại đã thay đổi. Hãy tải lại trang.")
    return public(get_scan(sid, uid))


# ---------- hội thoại (module của Khoa) ----------
@app.post("/dialogue/read", response_model=ReadOut, dependencies=[Depends(user)])
def dialogue_read(x: ReadIn):
    try:
        return reader.read(x.message, x.question_id)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/dialogue/step", response_model=StepOut, dependencies=[Depends(access.evaluation)])
def dialogue_step(x: StepIn):
    try:
        return step(x)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


# ---------- theo dõi (module của Khang) ----------
def load_bgr(scan: dict, view: str = FRONTAL) -> np.ndarray:
    image = scan["image"]
    path = config.DATA_DIR / (image if view == FRONTAL else views.side_path(image, view))
    if path.is_file():
        image = cv2.imread(str(path))
        if image is not None:
            return image
    raise HTTPException(404, "Không thể đọc một trong hai ảnh đã lưu.")


def days(a: str, b: str) -> int:
    return (datetime.fromisoformat(b).date() - datetime.fromisoformat(a).date()).days


class Treatment(BaseModel):
    on_treatment: bool
    treatment_start_date: date | None = None


@app.put("/api/scans/{sid}/treatment")
def update_treatment(sid: str, body: Treatment, uid: str = Depends(user)):
    scan = get_scan(sid, uid)
    captured = datetime.fromisoformat(scan["created"]).date()
    start = treatment_date(body.on_treatment, body.treatment_start_date, captured)
    if not db().set_treatment(sid, uid, body.on_treatment, start):
        raise HTTPException(404, "Không có lần chụp này.")
    return public(get_scan(sid, uid))


class Pair(BaseModel):
    base_id: str
    new_id: str
    # Tương thích yêu cầu cũ. Chỉ dùng để xem thử, không ghi đè hồ sơ.
    on_treatment: bool | None = None


def not_comparable(base, scan, common=None) -> str | None:
    """Lý do không so số nốt giữa hai lần: số chênh sẽ do cách chụp, không phải do da thay đổi."""
    checked_views = [FRONTAL] if common is None else list(common)
    codes = {i["code"] for s in (base, scan) for i in s["quality"].get("issues", [])}
    for v in checked_views:
        if v == FRONTAL:
            continue
        for s in (base, scan):
            for i in s["quality"].get("views", {}).get(v, {}).get("issues", []):
                codes.add(i["code"])
    if codes & {"blurry", "too_small", "too_far"}:  # ảnh mờ hoặc nhỏ: M1 đếm thiếu khoảng một nửa
        return "Có ảnh bị mờ, quá nhỏ hoặc chụp xa nên đếm thiếu nốt mụn, không so sánh được giữa hai lần."
    if "view" not in base["quality"].get("metrics", {}) and "view" not in scan["quality"].get("metrics", {}):
        return None  # bản ghi cũ: cổng ảnh khi đó chỉ nhận ảnh chính diện
    a, b = (s["quality"].get("metrics", {}).get("view", FRONTAL) for s in (base, scan))
    if a is None or b is None:
        return "Có ảnh không thấy đủ khuôn mặt nên không so sánh được số nốt mụn giữa hai lần."
    if a != b:
        return "Hai ảnh chính chụp khác góc mặt nên không so sánh được. Hãy chụp cùng góc với lần đầu."
    return None


def comparison(base, scan, treatment=None, *, is_baseline: bool = True):
    enabled = scan["on_treatment"] if treatment is None else treatment
    start = scan["treatment_start_date"] if enabled else None
    key = {"baseline": base["id"], "treatment": enabled, "start": start, "version": 5}
    cached = scan["comparison"] or {}
    if all(cached.get(k) == v for k, v in key.items()) and "result" in cached:
        return cached["result"]
    old, new = views.split(base["vision"]), views.split(scan["vision"])
    common = [v for v in old if v in new]
    if (reason := not_comparable(base, scan, common)) is not None:
        warnings = [reason]
        if set(old) != set(new):
            warnings.append(
                "Hai lần chụp không cùng số góc. Chỉ so các góc có ở cả hai lần, "
                "tổng số tổn thương của hai lần có thể chênh vì số ảnh khác nhau."
            )
        result = {
            "status": None,
            "inconclusive": False,
            "delta_total": None,
            "new": None,
            "healed": None,
            "redness_change": None,
            "by_region": {},
            "persisted": None,
            "base_count": None,
            "new_count": None,
            "area_change": None,
            "aligned": False,
            "reasons": [],
            "warnings": warnings,
        }
    else:
        options = {
            "days_between": days(base["created"], scan["created"]),
            "on_treatment": enabled,
            "treatment_days": days(start, scan["created"]) if start else None,
        }
        pairs = {
            v: (load_bgr(base, v), load_bgr(scan, v), old[v]["lesions"], new[v]["lesions"])
            for v in common
        }
        if common == [FRONTAL]:
            result = compare(*pairs[FRONTAL], **options)
        else:
            result = compare_views(pairs, views.regions_for(common), **options)
        if set(old) != set(new):
            result["warnings"].append(
                "Hai lần chụp không cùng số góc. Chỉ so các góc có ở cả hai lần, "
                "tổng số tổn thương của hai lần có thể chênh vì số ảnh khác nhau."
            )
    if is_baseline and enabled == scan["on_treatment"]:
        db().cache_comparison(scan["id"], scan["user_id"], key | {"result": result})
    return result


@app.post("/api/compare")
def compare_scans(pair: Pair, uid: str = Depends(user)):
    base = get_scan(pair.base_id, uid)
    scan = get_scan(pair.new_id, uid)
    # Bản cũ chỉ lưu thời gian đến giây. Dùng cùng thứ tự với DB.scans.
    if base["demo"] != scan["demo"] or (base["created"], base["sequence"]) >= (
        scan["created"],
        scan["sequence"],
    ):
        raise HTTPException(422, "Chọn hai lần chụp cùng chế độ, theo thứ tự thời gian.")
    same_mode = db().scans(uid, base["demo"])
    is_baseline = bool(same_mode) and same_mode[0]["id"] == base["id"]
    return comparison(base, scan, pair.on_treatment, is_baseline=is_baseline)


def timeline(scans):
    if not scans:
        return {"baseline": None, "points": []}
    base = scans[0]
    points = []
    for s in scans:
        v = visible_vision(s["vision"])
        point = {
            "id": s["id"],
            "created": s["created"],
            "active": sum(v["counts_by_type"].values()),
            "severity": v["severity"],
            "counts_by_type": v["counts_by_type"],
            "comparison": None,
        }
        if s is not base:
            try:
                point["comparison"] = comparison(base, s, s["on_treatment"], is_baseline=True)
            except Exception:
                logging.exception("Không so sánh được ảnh")
                point["comparison"] = {"status": None, "warnings": ["Không so sánh được ảnh."]}
        points.append(point)
    return {"baseline": base["id"], "points": points}


@app.get("/api/progress")
def progress(demo: bool | None = None, uid: str = Depends(user)):
    mode = app.state.vision.demo if demo is None else demo
    return {"demo": mode, **timeline(db().scans(uid, mode))}


def _report_trend_svg(points: list[dict]) -> str:
    """Biểu đồ xu hướng SVG nhúng thẳng cho bản in/PDF sắc nét không cần JavaScript."""
    if len(points) < 2:
        return ""
    w, h = 640, 168
    pad_l, pad_r, pad_t, pad_b = 40, 24, 20, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = max(2, max(p["active"] for p in points))
    max_val = ((max_val + 1) // 2) * 2
    coords = []
    for idx, p in enumerate(points):
        x = pad_l + (plot_w * idx) / (len(points) - 1)
        y = pad_t + plot_h - (plot_h * p["active"]) / max_val
        coords.append((round(x, 1), round(y, 1), p))
    line_pts = " ".join(f"{x},{y}" for x, y, _ in coords)
    area_pts = f"{coords[0][0]},{pad_t + plot_h} {line_pts} {coords[-1][0]},{pad_t + plot_h}"
    mid_y = pad_t + plot_h / 2
    circles = []
    for idx, (x, y, p) in enumerate(coords):
        short_date = datetime.fromisoformat(p["created"]).strftime("%d/%m")
        show_date = idx in (0, len(coords) - 1) or len(coords) <= 6
        label_date = (
            f'<text x="{x}" y="{h - 10}" text-anchor="middle" font-size="11" fill="#48574e">'
            f"{short_date}</text>"
            if show_date
            else ""
        )
        circles.append(
            f'<circle cx="{x}" cy="{y}" r="4.5" fill="#165340" stroke="#ffffff" stroke-width="2"/>'
            f'<text x="{x}" y="{max(12, y - 9)}" text-anchor="middle" font-size="11" '
            f'font-weight="600" fill="#19392e">{p["active"]}</text>{label_date}'
        )
    return (
        '<div class="chart-box"><div class="chart-title">Xu hướng tổng tổn thương qua các lần chụp</div>'
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Biểu đồ xu hướng tổn thương">'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{w - pad_r}" y2="{pad_t}" stroke="#d5e2da" stroke-dasharray="3 4"/>'
        f'<line x1="{pad_l}" y1="{mid_y}" x2="{w - pad_r}" y2="{mid_y}" stroke="#d5e2da" stroke-dasharray="3 4"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#b8cbc0"/>'
        f'<text x="{pad_l - 6}" y="{pad_t + 4}" text-anchor="end" font-size="11" fill="#5d6d64">{max_val}</text>'
        f'<text x="{pad_l - 6}" y="{mid_y + 4}" text-anchor="end" font-size="11" fill="#5d6d64">{max_val // 2}</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + plot_h + 4}" text-anchor="end" font-size="11" fill="#5d6d64">0</text>'
        f'<polygon points="{area_pts}" fill="#8dc8a5" fill-opacity="0.24"/>'
        f'<polyline points="{line_pts}" fill="none" stroke="#165340" stroke-width="2.4"/>'
        + "".join(circles)
        + "</svg></div>"
    )


def _top_region_label(counts_by_region: dict | None) -> str:
    if not counts_by_region:
        return "–"
    best = max(counts_by_region.items(), key=lambda item: item[1], default=None)
    if not best or best[1] <= 0:
        return "–"
    return f"{REGION_NAMES.get(best[0], best[0])} ({best[1]})"


@app.get("/api/report", response_class=HTMLResponse)
def report(demo: bool | None = None, uid: str = Depends(user)):
    """Phiếu tóm tắt theo dõi mang đi khám bác sĩ (1–2 trang PDF, nút 'Xuất báo cáo')."""
    mode = app.state.vision.demo if demo is None else demo
    scans = db().scans(uid, mode)
    prog = timeline(scans)
    scans_by_id = {s["id"]: s for s in scans}
    exported = datetime.now().strftime("%d/%m/%Y")
    demo_banner = (
        '<div class="demo-banner" role="note"><b>Bản demo · Số liệu minh họa.</b> '
        "Các số liệu dưới đây dùng để minh họa giao diện, không phải phân tích trên ảnh y khoa thật.</div>"
        if mode
        else ""
    )
    rows = []
    names = {
        "comedone": "Nhân mụn",
        "papule": "Sẩn viêm",
        "pustule": "Mụn mủ",
        "nodule": "Nốt/nang",
        "lesion": "Tổn thương",
    }
    for p in prog["points"]:
        scan = scans_by_id[p["id"]]
        vis = visible_vision(scan["vision"])
        dark_count = len(vis.get("dark_spots", []))
        top_reg = _top_region_label(vis.get("counts_by_region"))
        c = p["comparison"] or {}
        st = STATUS_NAMES.get(
            c.get("status"), "Lần chụp đầu" if p["id"] == prog["baseline"] else "–"
        )
        if c.get("inconclusive"):
            st = "Chưa đủ thời gian"
        cautions = " ".join(c.get("warnings", []))
        if cautions:
            st += "<small>" + html.escape(cautions) + "</small>"
        types_str = ", ".join(f"{names.get(k, k)}: {v}" for k, v in p["counts_by_type"].items())
        when_str = datetime.fromisoformat(p["created"]).strftime("%d/%m/%Y %H:%M")
        rows.append(
            f'<tr><td data-label="Ngày">{when_str}</td>'
            f'<td data-label="Số tổn thương">{p["active"]}</td>'
            f'<td data-label="Theo loại">{html.escape(types_str)}</td>'
            f'<td data-label="Vết thâm">{dark_count}</td>'
            f'<td data-label="Vùng tập trung">{html.escape(top_reg)}</td>'
            f'<td data-label="Mức độ">{SEVERITY_NAMES.get(p["severity"], "–")}</td>'
            f'<td data-label="So với lần đầu">{st}</td></tr>'
        )

    # Khối tóm tắt 4 ô (dùng <div>, không thêm <table> phụ).
    n_scans = len(prog["points"])
    if n_scans == 0:
        change_text = "Chưa có dữ liệu"
        latest_sev = "–"
        treat_text = "Chưa khai báo"
    else:
        first_active = prog["points"][0]["active"]
        last_active = prog["points"][-1]["active"]
        if n_scans == 1:
            change_text = f"{last_active} tổn thương"
        else:
            diff = last_active - first_active
            pct = f" ({diff / first_active * 100:+.0f}%)" if first_active > 0 else ""
            change_text = f"{first_active} → {last_active}{pct}"
        latest_sev = SEVERITY_NAMES.get(prog["points"][-1]["severity"], "Chưa phát hiện")
        last_scan = scans[-1]
        if last_scan["on_treatment"]:
            start_iso = last_scan.get("treatment_start_date")
            if start_iso:
                start_dt = date.fromisoformat(start_iso)
                weeks = max(0, (datetime.fromisoformat(last_scan["created"]).date() - start_dt).days // 7)
                treat_text = f"Đang điều trị (từ {start_dt.strftime('%d/%m/%Y')} · tuần {weeks})"
            else:
                treat_text = "Đang điều trị (chưa ghi ngày)"
        else:
            treat_text = "Chưa khai báo điều trị"

    summary_cards = (
        '<div class="summary-grid">'
        f'<div class="summary-card"><span class="k">Tổng số lần chụp</span><b>{n_scans}</b></div>'
        f'<div class="summary-card"><span class="k">Tổn thương (đầu → gần nhất)</span><b>{html.escape(change_text)}</b></div>'
        f'<div class="summary-card"><span class="k">Mức độ ước tính gần nhất</span><b>{html.escape(latest_sev)}</b></div>'
        f'<div class="summary-card"><span class="k">Tình trạng điều trị</span><b>{html.escape(treat_text)}</b></div>'
        "</div>"
    )
    trend_svg = _report_trend_svg(prog["points"])

    notices = []
    for scan in scans:
        out = chat.resume(visible_vision(scan["vision"]), scan["dialogue"])["output"]
        messages = list(out.get("warnings", []))
        if out.get("red_flag") and out.get("answer"):
            messages.insert(0, out["answer"])
        if messages:
            when_str = datetime.fromisoformat(scan["created"]).strftime("%d/%m/%Y %H:%M")
            message = " ".join(dict.fromkeys(messages))
            notices.append(f"<li><b>{when_str}</b> · {html.escape(message)}</li>")
    warnings = (
        ('<section class="alerts"><h2>Cảnh báo từ hội thoại</h2><ul>' + "".join(notices) + "</ul></section>")
        if notices
        else ""
    )
    assessment = ""
    for scan in reversed(scans):
        state = chat.resume(visible_vision(scan["vision"]), scan["dialogue"])
        out = state["output"]
        if not out.get("done"):
            continue
        if not out.get("red_flag") and out.get("possibilities"):
            when_short = datetime.fromisoformat(scan["created"]).strftime("%d/%m/%Y")
            assessment = (
                f'<section class="assessment"><h2>Nhận định gần nhất từ hội thoại ({when_short})</h2><p>'
                + html.escape(
                    ", ".join(
                        f"{x['name']} {round(x['prob'] * 100)}%" for x in out["possibilities"]
                    )
                )
                + "</p></section>"
            )
        break
    # Câu trả lời 3 lớp (tình trạng, thói quen, sản phẩm) của lần chụp gần nhất, để bác sĩ đọc nhanh.
    context = ""
    if scans:
        items = chat.context_items(chat.resume(visible_vision(scans[-1]["vision"]), scans[-1]["dialogue"])["state"])
        groups = {}
        for item in items:
            groups.setdefault(item["layer"], []).append(
                f"<li>{html.escape(item['label'])}: <b>{html.escape(item['value_label'])}</b></li>"
            )
        if groups:
            context = (
                '<section class="assessment"><h2>Thông tin bổ sung (lần chụp gần nhất)</h2>'
                + "".join(f"<p>{html.escape(chat.LAYERS[k])}</p><ul>{''.join(v)}</ul>" for k, v in groups.items())
                + "</section>"
            )
    return f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><link rel="icon" href="/mark.svg"><title>Phiếu tóm tắt theo dõi mụn</title>
<style>@page{{size:A4;margin:14mm}}body{{font:14px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif;max-width:980px;margin:28px auto;padding:0 18px;color:#19392e;background:#fff}}
h1{{font:700 clamp(22px,4.5vw,30px)/1.25 system-ui,-apple-system,'Segoe UI',sans-serif;letter-spacing:-0.02em;margin:0 0 4px}}h2{{font-size:16px;margin:0 0 8px}}
.meta{{color:#52665c;margin:0 0 16px;font-size:13px}}
.demo-banner{{margin:0 0 16px;padding:12px 14px;background:#fef3c7;border:1px solid #d97706;border-left:4px solid #b45309;border-radius:8px;color:#78350f}}
.summary-grid{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:0 0 18px}}
.summary-card{{padding:12px;border:1px solid #d4e3da;border-radius:10px;background:#f7fbf9;break-inside:avoid}}
.summary-card .k{{display:block;font-size:12px;color:#52665c;margin-bottom:4px}}
.summary-card b{{font-size:15px;color:#163d30;font-variant-numeric:tabular-nums}}
.chart-box{{margin:0 0 18px;padding:12px 14px;border:1px solid #d4e3da;border-radius:10px;background:#fff;break-inside:avoid}}
.chart-title{{font-size:13px;font-weight:600;color:#274c3e;margin-bottom:6px}}
section{{margin:18px 0;padding:14px 16px;border-radius:8px;break-inside:avoid}}
section.alerts{{background:#fff6ed;border-left:4px solid #a14719}}
section.assessment{{background:#f2f8f5;border-left:4px solid #165340}}
section p{{margin:0}}small{{display:block;color:#48574e}}ul{{padding-left:20px;margin:4px 0 0}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th{{background:#e5f1e9;font-size:13px}}tr:nth-child(odd){{background:#f7fbf9}}tr{{break-inside:avoid}}
td,th{{border:1px solid #cddad2;padding:7px 8px;text-align:left;vertical-align:top}}
.note{{color:#52665c;font-size:13px;margin-top:18px;padding-top:12px;border-top:1px solid #dde7e1}}
button{{background:#165340;color:#fff;border:0;font:inherit;padding:11px 20px;border-radius:10px;cursor:pointer;margin-top:8px}}
@media screen and (max-width:720px){{.summary-grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media screen and (max-width:580px){{
  .summary-grid{{grid-template-columns:1fr}}
  table,tr,td{{display:block}}tr:first-child{{display:none}}tr{{margin:1rem 0}}
  td{{overflow-wrap:anywhere;border-width:0 0 1px}}td::before{{content:attr(data-label) " · ";font-weight:600}}
}}
@media print{{body{{margin:0;padding:0;max-width:none}}button{{display:none}}}}</style></head><body>
<h1>Phiếu tóm tắt theo dõi mụn trên mặt</h1><p class="meta">Ngày xuất phiếu: {exported} · {n_scans} lần chụp. Mang theo phiếu này khi trao đổi với bác sĩ da liễu.</p>
{demo_banner}{summary_cards}{trend_svg}
<table><tr><th>Ngày</th><th>Số tổn thương</th><th>Theo loại</th><th>Vết thâm</th><th>Vùng tập trung nhất</th><th>Mức độ (ước tính)</th><th>So với lần đầu</th></tr>
{"".join(rows)}</table>{warnings}{assessment}{context}
<p class="note">{html.escape(DISCLAIMER)}</p><script defer src="/report-print.js"></script><button id="print">In / lưu PDF</button></body></html>"""


# ---------- Quota B2C, Soi sản phẩm (#shield), Đối tác B2B & Widget nhúng (Hackathon v2) ----------
class QuotaRedeemIn(BaseModel):
    code: str = Field(min_length=1, max_length=64)


@app.get("/api/quota")
def quota_status(uid: str = Depends(user)):
    return quota.get_quota(db(), uid)


@app.post("/api/quota/redeem")
def quota_redeem(body: QuotaRedeemIn, uid: str = Depends(user)):
    return quota.redeem_code(db(), uid, body.code)


@app.post("/api/quota/demo-reset")
def quota_demo_reset(uid: str = Depends(user)):
    return quota.demo_reset(db(), uid)


@app.get("/api/products/presets")
def product_presets():
    return {"demo": True, "presets": products.list_presets()}


@app.post("/api/products/inspect-image", dependencies=[Depends(embed_or_user)])
def product_inspect_image(image: UploadFile = File(...)):
    raw = read_upload(image)
    try:
        return product_ocr.inspect_product_image(raw)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


class ProductAnalyzeIn(BaseModel):
    name: str = Field(default="", max_length=200)
    category: str = Field(default="sua_rua_mat", max_length=64)
    ingredients: str = Field(default="", max_length=4000)
    claims: str = Field(default="", max_length=3000)
    manufacturer: str = Field(default="", max_length=240)
    registration_number: str = Field(default="", max_length=120)
    cgmp_certified: bool = False
    packaging_complete: bool = True
    has_inci_label: bool | None = None
    has_expiry_lot: bool | None = None
    has_vn_sublabel: bool | None = None
    sealed_packaging: bool | None = None
    scan_id: str | None = Field(default=None, max_length=64)
    source: str = Field(default="manual", max_length=32)
    extracted_text: str | None = Field(default=None, max_length=5000)


@app.post("/api/products/analyze")
def product_analyze(
    body: ProductAnalyzeIn,
    actor: tuple[str, str | None] = Depends(optional_embed_or_user),
):
    uid, embed_partner = actor
    latest = None
    if uid:
        latest = (db().scan(body.scan_id, uid) if body.scan_id else None) or db().latest_scan(uid)
    result = products.analyze_product_for_user(body.model_dump(), latest_scan=latest)
    purge_ttl = partners.EMBED_TTL_SECONDS if embed_partner else config.RETENTION_SECONDS
    db().add_product_check(
        {
            "id": secrets.token_hex(12),
            "user_id": uid,
            "scan_id": latest["id"] if latest else None,
            "product_name": result["product_name"],
            "source": body.source,
            "extracted_text": body.extracted_text,
            "vetting": result["vetting"],
            "compatibility": result["compatibility"],
            "purge_after": int(time.time()) + purge_ttl,
        }
    )
    return result


@app.get("/api/partners")
def list_partners():
    include_demo_key = config.demo_controls_enabled()
    return {
        "demo": True,
        "demo_controls": include_demo_key,
        "partners": [
            partners.public_partner(p, include_demo_key=include_demo_key)
            for p in partners.load_partners()
        ],
    }


@app.get("/api/embed/config")
def embed_config(partner: str = "pk-minh-khang"):
    item = partners.get_partner(partner)
    if item is None:
        raise HTTPException(404, "Không tìm thấy đối tác minh họa này.")
    extra = db().list_partner_products(item["id"])
    return {
        "demo": True,
        "partner": partners.public_partner(item, include_demo_key=False),
        "products": products.partner_vetted_products(
            item["id"], extra_rows=extra, approved_only=True
        ),
        "disclaimer": products.RECOMMENDATION_DISCLAIMER,
    }


class EmbedSessionIn(BaseModel):
    partner_id: str | None = Field(default=None, max_length=64)
    partner: str | None = Field(default=None, max_length=64)


@app.post("/api/embed/session")
def open_embed_session(request: Request, body: EmbedSessionIn | None = None):
    pid = (
        (body.partner_id if body else None)
        or (body.partner if body else None)
        or "pk-minh-khang"
    ).strip()
    partner = partners.get_partner(pid)
    if partner is None:
        raise HTTPException(404, "Không tìm thấy đối tác minh họa này.")
    if request.headers.get("sec-fetch-site") == "cross-site":
        origin = (request.headers.get("origin") or "").strip().rstrip("/")
        allowed = {o.rstrip("/") for o in partners.partner_allowed_origins(partner)}
        if not origin or origin not in allowed:
            raise HTTPException(403, "Nguồn gọi widget nhúng không thuộc danh sách cho phép.")
    token, uid, exp = partners.issue_embed_token(partner["id"])
    db().ensure_user(uid)
    return {
        "token": token,
        "partner_id": partner["id"],
        "expires": exp,
        "header": "X-Embed-Session",
        "demo": True,
    }


class BookingIn(BaseModel):
    partner_id: str = Field(min_length=2, max_length=64)
    source: Literal["b2c", "embed"] | None = None
    scan_id: str | None = Field(default=None, max_length=64)
    patient_name: str = Field(min_length=2, max_length=120)
    contact: str = Field(min_length=4, max_length=120)
    service: str = Field(min_length=1, max_length=200)
    slot: str = Field(min_length=1, max_length=120)
    note: str | None = Field(default=None, max_length=600)
    attach_ai_summary: bool = False


def _booking_ai_summary(scan: dict) -> dict:
    vis = visible_vision(scan["vision"])
    resumed = chat.resume(vis, scan["dialogue"])
    out = resumed["output"]
    lock = products.safety_lock_status(scan, resumed=resumed)
    probs = out.get("probs") or vis.get("acne_type_probs") or {}
    return {
        "scan_id": scan["id"],
        "captured_at": scan["created"],
        "demo": scan["demo"],
        "total_lesions": sum(vis["counts_by_type"].values()),
        "counts_by_type": vis["counts_by_type"],
        "counts_by_region": vis["counts_by_region"],
        "dark_spots_count": len(vis.get("dark_spots", [])),
        "post_acne_breakdown": vis.get("post_acne_breakdown"),
        "skin_barrier_alert": vis.get("skin_barrier_alert"),
        "severity": vis.get("severity"),
        "severity_label": SEVERITY_NAMES.get(vis.get("severity"), "Chưa phân loại"),
        "top_possibilities": [
            {"id": k, "name": products.ACNE_TYPE_LABELS.get(k, k), "prob": round(float(v), 3)}
            for k, v in sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        ],
        "red_flag": out.get("red_flag"),
        "warnings": out.get("warnings", []),
        "safety_locked": lock["locked"],
        "lock_reason": lock["lock_reason"],
        "disclaimer": (
            "Phiếu tóm tắt AI tham khảo do người dùng chủ động đính kèm; không bao gồm ảnh khuôn mặt gốc."
        ),
    }


@app.post("/api/bookings", status_code=201)
def create_booking(
    body: BookingIn,
    actor: tuple[str, str | None] = Depends(embed_or_user),
):
    uid, embed_partner = actor
    partner = partners.get_partner(body.partner_id)
    if partner is None:
        raise HTTPException(404, "Không tìm thấy đối tác minh họa này.")
    if embed_partner is not None and partner["id"] != embed_partner:
        raise HTTPException(403, "Phiên widget nhúng không có quyền đặt lịch cho đối tác khác.")
    source = "embed" if embed_partner else "b2c"
    ai_summary = None
    linked_scan_id = None
    if body.attach_ai_summary and body.scan_id:
        scan = db().scan(body.scan_id, uid)
        if scan is not None:
            ai_summary = _booking_ai_summary(scan)
            linked_scan_id = scan["id"]
    saved = db().add_booking(
        {
            "id": f"BK-{secrets.token_hex(3).upper()}",
            "partner_id": partner["id"],
            "user_id": uid,
            "source": source,
            "scan_id": linked_scan_id,
            "patient_name": body.patient_name.strip(),
            "contact": body.contact.strip(),
            "service": body.service.strip(),
            "slot": body.slot.strip(),
            "note": body.note.strip() if body.note else None,
            "ai_summary": ai_summary,
            "status": "moi",
            "purge_after": int(time.time()) + config.RETENTION_SECONDS,
        }
    )
    return {"ok": True, "partner_name": partner["name"], "demo": True, "booking": saved}


class BookingStatusIn(BaseModel):
    status: Literal["moi", "da_xac_nhan", "hoan_tat", "da_huy"]


@app.get("/api/partner/{pid}/bookings")
def partner_list_bookings(partner: dict = Depends(partners.require_partner)):
    return {
        "partner_id": partner["id"],
        "demo": True,
        "bookings": db().list_bookings(partner["id"]),
    }


@app.patch("/api/partner/{pid}/bookings/{bid}")
def partner_update_booking(
    bid: str,
    body: BookingStatusIn,
    partner: dict = Depends(partners.require_partner),
):
    updated = db().update_booking_status(partner["id"], bid, body.status)
    if updated is None:
        raise HTTPException(404, "Không tìm thấy lịch hẹn này.")
    return {"ok": True, "booking": updated}


class PartnerProductIn(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    category: str = Field(default="sua_rua_mat", max_length=64)
    brand: str = Field(default="", max_length=120)
    price_hint: str = Field(default="", max_length=80)
    ingredients: str = Field(default="", max_length=4000)
    claims: str = Field(default="", max_length=3000)
    manufacturer: str = Field(default="", max_length=240)
    registration_number: str = Field(default="", max_length=120)
    cgmp_certified: bool = False
    packaging_complete: bool = True
    has_inci_label: bool | None = None
    has_expiry_lot: bool | None = None
    has_vn_sublabel: bool | None = None
    sealed_packaging: bool | None = None


@app.get("/api/partner/{pid}/products")
def partner_list_products(partner: dict = Depends(partners.require_partner)):
    extra = db().list_partner_products(partner["id"])
    return {
        "partner_id": partner["id"],
        "demo": True,
        "products": products.partner_vetted_products(
            partner["id"], extra_rows=extra, approved_only=False
        ),
    }


@app.post("/api/partner/{pid}/products/vet", status_code=201)
def partner_vet_product(
    body: PartnerProductIn,
    partner: dict = Depends(partners.require_partner),
):
    payload = body.model_dump()
    vet = vetting.evaluate_product(payload)
    saved = db().add_partner_product(
        {
            "id": f"PP-{secrets.token_hex(4).upper()}",
            "partner_id": partner["id"],
            "payload": payload,
            "vetting": vet,
            "status": vet["status"],
        }
    )
    formatted = products.format_partner_product_row(saved)
    return {"ok": True, "product": formatted, "vetting": vet}


@app.get("/api/partner/{pid}/stats")
def partner_stats(partner: dict = Depends(partners.require_partner)):
    bookings = db().list_bookings(partner["id"])
    extra = db().list_partner_products(partner["id"])
    all_prods = products.partner_vetted_products(
        partner["id"], extra_rows=extra, approved_only=False
    )
    return {
        "partner_id": partner["id"],
        "demo": True,
        "total_bookings": len(bookings),
        "pending_bookings": sum(b["status"] == "moi" for b in bookings),
        "confirmed_bookings": sum(b["status"] == "da_xac_nhan" for b in bookings),
        "completed_bookings": sum(b["status"] == "hoan_tat" for b in bookings),
        "bookings_with_ai_summary": sum(b["ai_summary"] is not None for b in bookings),
        "total_products": len(all_prods),
        "approved_products": sum(p["status"] == "dat" for p in all_prods),
        "warning_products": sum(p["status"] == "canh_bao" for p in all_prods),
        "rejected_products": sum(p["status"] == "tu_choi" for p in all_prods),
        "embed_scans": db().partner_scan_count(partner["id"]),
        "sponsor_code": partner["sponsor_code"],
        "sponsor_redemptions": db().count_code_redemptions(partner["sponsor_code"]),
    }


def _spa_index():
    index = FRONTEND / "index.html"
    if not index.is_file():
        raise HTTPException(
            503, "Hãy chạy npm ci và npm run build trong frontend, sau đó khởi động lại."
        )
    return FileResponse(index)


@app.get("/embed", include_in_schema=False)
@app.get("/partner-demo", include_in_schema=False)
@app.get("/partner", include_in_schema=False)
def spa_pages():
    return _spa_index()


# FastAPI chỉ phục vụ bản dựng Vite. Vẫn dùng được API khi chạy Vite riêng.
if (FRONTEND / "index.html").is_file():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="web")
else:

    @app.get("/", include_in_schema=False)
    def build_required():
        raise HTTPException(
            503, "Hãy chạy npm ci và npm run build trong frontend, sau đó khởi động lại."
        )
