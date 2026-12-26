"""Backend chung (PH3, PH7): ảnh -> cổng chất lượng -> M1/M2/M3 -> hội thoại -> theo dõi.

Chạy: uvicorn backend.app:app --port 8000   (mở http://localhost:8000)
API spec: backend/README.md và http://localhost:8000/docs
"""

import asyncio
import html
import logging
import mimetypes
import secrets
import time
from contextlib import asynccontextmanager
from datetime import date, datetime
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
    UploadFile,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dialogue import reader
from dialogue.api import ReadIn, ReadOut
from dialogue.step import StepIn, StepOut, step
from tracking.api import router as tracking_router
from tracking.compare import compare, compare_views
from tracking.pose import FRONTAL, LEFT, RIGHT

from . import access, chat, config, quality, views
from .access import user
from .db import DB, now
from .services import DISCLAIMER, Vision

# Một số bản Windows chưa có kiểu MIME WebP trong registry.
mimetypes.add_type("image/webp", ".webp")
logging.basicConfig(level=logging.INFO)
INFERENCE = Lock()
View = Literal["chinh_dien", "trai", "phai"]
FRONTEND = config.ROOT / "frontend" / "dist"
SEVERITY_NAMES = {"nhe": "Nhẹ", "trung_binh": "Trung bình", "nang": "Nặng", "rat_nang": "Rất nặng"}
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


@app.middleware("http")
async def privacy(request, call_next):
    if (
        request.method not in {"GET", "HEAD"}
        and request.headers.get("sec-fetch-site") == "cross-site"
    ):
        return JSONResponse({"detail": "Yêu cầu khác nguồn."}, status_code=403)
    response = await call_next(request)
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    if request.url.scheme == "https":
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    if request.url.path not in {"/docs", "/docs/oauth2-redirect", "/redoc"}:
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
            "img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'"
        )
    if request.url.path.startswith("/assets/"):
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
@app.post("/api/quality", dependencies=[Depends(user)])
def check_quality(image: UploadFile = File(...), view: View = Form(FRONTAL)):
    with INFERENCE:
        return quality.inspect_upload(read_upload(image), view, app.state.vision.looks_like_skin)[1]


def predict(bgr):
    try:
        return app.state.vision.predict(np.ascontiguousarray(bgr[:, :, ::-1]))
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
        return dict(
            vision,
            severity=None,
            severity_set=[],
            severity_probs={},
            acne_type_probs={},
            acne_type_set=[],
        )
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
            can_undo=state.get("can_undo", False),
        )
    result["done"] = state["output"]["done"]
    return result


def treatment_date(enabled: bool, start: date | None, captured: date):
    if start and (not enabled or start > captured):
        raise HTTPException(422, "Ngày bắt đầu điều trị phải trùng hoặc trước ngày chụp.")
    return start.isoformat() if start else None


@app.post("/api/scans", status_code=201)
def new_scan(
    image: UploadFile = File(...),
    image_left: UploadFile | None = File(None, description="Ảnh thấy rõ má trái của người chụp"),
    image_right: UploadFile | None = File(None, description="Ảnh thấy rõ má phải của người chụp"),
    on_treatment: bool = Form(False),
    consent: bool = Form(False),
    treatment_start_date: date | None = Form(None),
    uid: str = Depends(user),
):
    if not consent:
        raise HTTPException(422, "Cần đồng ý lưu ảnh và hội thoại.")
    start = treatment_date(on_treatment, treatment_start_date, date.today())
    uploads = {FRONTAL: image, LEFT: image_left, RIGHT: image_right}
    photos, reports = {}, {}
    with INFERENCE:
        # Kiểm tra đủ mọi ảnh trước, rồi mới chạy mô hình.
        for view, upload in uploads.items():
            if upload is None:
                continue
            bgr, q = quality.inspect_upload(read_upload(upload), view, app.state.vision.looks_like_skin)
            if app.state.vision.mode == "real" and q.get("detector") in ("haar", "none"):
                raise HTTPException(503, "Chưa thể xác định điểm mốc mặt ở chế độ thật.")
            if not q["ok"]:
                raise HTTPException(422, q | {"view": view})
            photos[view], reports[view] = fit_size(bgr), q
        vision = visible_vision(views.merge({v: predict(p) for v, p in photos.items()}))
    small, q = photos[FRONTAL], reports.pop(FRONTAL)
    if reports:
        q = q | {"views": reports}
    sid = secrets.token_hex(16)
    rel = f"images/{sid}.jpg"
    files = {}
    for view, photo in photos.items():
        ok, buf = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(500, "Không lưu được ảnh.")
        files[rel if view == FRONTAL else views.side_path(rel, view)] = buf.tobytes()
    scan = {
        "id": sid,
        "user_id": uid,
        "created": now(),
        "purge_after": int(time.time()) + config.RETENTION_SECONDS,
        "image": rel,
        "width": small.shape[1],
        "height": small.shape[0],
        "on_treatment": on_treatment,
        "treatment_start_date": start,
        "quality": q,
        "vision": vision,
        "demo": bool(vision.get("demo") or vision.get("mock")),
        "dialogue": chat.start(vision),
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
def scan_detail(sid: str, uid: str = Depends(user)):
    return public(get_scan(sid, uid))


@app.get("/api/scans/{sid}/image")
def scan_image(sid: str, view: View = FRONTAL, uid: str = Depends(user)):
    image = get_scan(sid, uid)["image"]
    path = config.DATA_DIR / (image if view == FRONTAL else views.side_path(image, view))
    if not path.is_file():
        raise HTTPException(404, "Ảnh không còn trên máy chủ.")
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/scans/{sid}")
def delete_scan(sid: str, uid: str = Depends(user)):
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


@app.post("/api/scans/{sid}/chat")
def reply(sid: str, body: chat.Reply, uid: str = Depends(user)):
    current = get_scan(sid, uid)
    if current["revision"] != body.revision:
        raise HTTPException(409, "Hội thoại đã thay đổi. Hãy tải lại trang.")
    state = chat.resume(current["vision"], current["dialogue"])
    chat.advance(state, body)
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


def not_comparable(base, scan) -> str | None:
    """Lý do không so số nốt giữa hai lần: số chênh sẽ do cách chụp, không phải do da thay đổi."""
    codes = {i["code"] for s in (base, scan) for i in s["quality"].get("issues", [])}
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


def comparison(base, scan, treatment=None):
    enabled = scan["on_treatment"] if treatment is None else treatment
    start = scan["treatment_start_date"] if enabled else None
    key = {"baseline": base["id"], "treatment": enabled, "start": start, "version": 4}
    cached = scan["comparison"] or {}
    if all(cached.get(k) == v for k, v in key.items()) and "result" in cached:
        return cached["result"]
    old, new = views.split(base["vision"]), views.split(scan["vision"])
    common = [v for v in old if v in new]
    options = {
        "days_between": days(base["created"], scan["created"]),
        "on_treatment": enabled,
        "treatment_days": days(start, scan["created"]) if start else None,
    }
    pairs = {
        v: (load_bgr(base, v), load_bgr(scan, v), old[v]["lesions"], new[v]["lesions"]) for v in common
    }
    if common == [FRONTAL]:
        result = compare(*pairs[FRONTAL], **options)
    else:
        result = compare_views(pairs, views.regions_for(common), **options)
    if (reason := not_comparable(base, scan)) is not None:
        result.update(status=None, inconclusive=False, reasons=[], by_region={})
        result.update(new=None, healed=None, persisted=None)
        result["warnings"].insert(0, reason)
    if set(old) != set(new):
        result["warnings"].append(
            "Hai lần chụp không cùng số góc. Chỉ so các góc có ở cả hai lần, "
            "tổng số tổn thương của hai lần có thể chênh vì số ảnh khác nhau."
        )
    if enabled == scan["on_treatment"]:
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
    return comparison(base, scan, pair.on_treatment)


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
                point["comparison"] = comparison(base, s, s["on_treatment"])
            except Exception:
                logging.exception("Không so sánh được ảnh")
                point["comparison"] = {"status": None, "warnings": ["Không so sánh được ảnh."]}
        points.append(point)
    return {"baseline": base["id"], "points": points}


@app.get("/api/progress")
def progress(demo: bool | None = None, uid: str = Depends(user)):
    mode = app.state.vision.demo if demo is None else demo
    return {"demo": mode, **timeline(db().scans(uid, mode))}


@app.get("/api/report", response_class=HTMLResponse)
def report(demo: bool | None = None, uid: str = Depends(user)):
    """Báo cáo theo dõi để in hoặc lưu PDF (nút "Xuất báo cáo")."""
    mode = app.state.vision.demo if demo is None else demo
    scans = db().scans(uid, mode)
    prog = timeline(scans)
    label = "Bản demo · Số liệu minh họa. " if mode else ""
    rows = []
    names = {
        "comedone": "Nhân mụn",
        "papule": "Sẩn viêm",
        "pustule": "Mụn mủ",
        "nodule": "Nốt/nang",
        "lesion": "Tổn thương",
    }
    for p in prog["points"]:
        c = p["comparison"] or {}
        st = STATUS_NAMES.get(
            c.get("status"), "Lần chụp đầu" if p["id"] == prog["baseline"] else "–"
        )
        if c.get("inconclusive"):
            st = "Chưa đủ thời gian"
        cautions = " ".join(c.get("warnings", []))
        if cautions:
            st += "<small>" + html.escape(cautions) + "</small>"
        types = ", ".join(f"{names.get(k, k)}: {v}" for k, v in p["counts_by_type"].items())
        date = datetime.fromisoformat(p["created"]).strftime("%d/%m/%Y %H:%M")
        rows.append(
            f'<tr><td data-label="Ngày">{date}</td><td data-label="Số tổn thương">{p["active"]}</td>'
            f'<td data-label="Theo loại">{html.escape(types)}</td>'
            f'<td data-label="Mức độ">{SEVERITY_NAMES.get(p["severity"], "–")}</td>'
            f'<td data-label="So với lần đầu">{st}</td></tr>'
        )
    types = ""
    notices = []
    for scan in scans:
        out = chat.resume(visible_vision(scan["vision"]), scan["dialogue"])["output"]
        messages = list(out.get("warnings", []))
        if out.get("red_flag") and out.get("answer"):
            messages.insert(0, out["answer"])
        if messages:
            when = datetime.fromisoformat(scan["created"]).strftime("%d/%m/%Y %H:%M")
            message = " ".join(dict.fromkeys(messages))
            notices.append(f"<li><b>{when}</b> · {html.escape(message)}</li>")
    warnings = (
        ("<section><h2>Cảnh báo từ hội thoại</h2><ul>" + "".join(notices) + "</ul></section>")
        if notices
        else ""
    )
    for scan in reversed(scans):
        state = chat.resume(visible_vision(scan["vision"]), scan["dialogue"])
        out = state["output"]
        if not out.get("done"):
            continue
        if not out.get("red_flag") and out.get("possibilities"):
            types = (
                "<p>Nhận định gần nhất từ hội thoại: "
                + html.escape(
                    ", ".join(
                        f"{x['name']} {round(x['prob'] * 100)}%" for x in out["possibilities"]
                    )
                )
                + "</p>"
            )
        break
    return f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Báo cáo theo dõi mụn</title>
<style>body{{font:15px/1.55 system-ui,sans-serif;max-width:980px;margin:32px auto;padding:0 18px;color:#19392e}}
h1{{font:600 clamp(24px,5vw,34px) Georgia,serif;margin:0}}h2{{font-size:18px;margin:0}}
section{{margin:22px 0;padding:16px;background:#fff6ed;border-left:4px solid #a14719}}
small{{display:block;color:#48574e}}ul{{padding-left:20px;margin-bottom:0}}
th{{background:#e5f1e9}}tr:nth-child(odd){{background:#f5f9f7}}tr{{break-inside:avoid}}
button{{background:#165340;color:white;border:0;font:inherit;padding:12px 22px;border-radius:10px;cursor:pointer}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd;padding:6px 8px;text-align:left}}
.note{{color:#667085}}
@media screen and (max-width:580px){{
  table,tr,td{{display:block}}tr:first-child{{display:none}}tr{{margin:1rem 0}}
  td{{overflow-wrap:anywhere;border-width:0 0 1px}}td::before{{content:attr(data-label) " · ";font-weight:600}}
}}
@media print{{button{{display:none}}}}</style></head><body>
<h1>Báo cáo theo dõi mụn trên mặt</h1><p class="note">{label}Xuất ngày {now()[:10]}. {len(prog["points"])} lần chụp.</p>
<table><tr><th>Ngày</th><th>Số tổn thương</th><th>Theo loại</th><th>Mức độ (ước tính)</th><th>So với lần đầu</th></tr>
{"".join(rows)}</table>{warnings}{types}
<p class="note">{html.escape(DISCLAIMER)}</p><script defer src="/report-print.js"></script><button id="print">In / lưu PDF</button></body></html>"""


# FastAPI chỉ phục vụ bản dựng Vite. Vẫn dùng được API khi chạy Vite riêng.
if (FRONTEND / "index.html").is_file():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="web")
else:

    @app.get("/", include_in_schema=False)
    def build_required():
        raise HTTPException(
            503, "Hãy chạy npm ci và npm run build trong frontend, sau đó khởi động lại."
        )
