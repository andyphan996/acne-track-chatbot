"""Backend chung (PH3, PH7): ảnh -> cổng chất lượng -> M1/M2/M3 -> hội thoại -> theo dõi.

Chạy: uvicorn backend.app:app --port 8000   (mở http://localhost:8000)
API spec: backend/README.md và http://localhost:8000/docs
"""
import html
import logging
import secrets
from contextlib import asynccontextmanager
from datetime import datetime

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dialogue import llm, reader
from dialogue.api import ReadIn, ReadOut
from dialogue.step import StepIn, StepOut, step
from tracking.api import router as tracking_router
from tracking.compare import compare

from . import config, quality
from .db import DB, now
from .services import DISCLAIMER, Vision

logging.basicConfig(level=logging.INFO)
STATE = {}
FRONTEND = config.ROOT / "frontend"
SEVERITY_NAMES = {"nhe": "Nhẹ", "trung_binh": "Trung bình", "nang": "Nặng", "rat_nang": "Rất nặng"}
STATUS_NAMES = {"cai_thien": "Cải thiện", "on_dinh": "Ổn định", "khong_dap_ung": "Không đáp ứng", "xau_di": "Xấu đi"}


@asynccontextmanager
async def lifespan(app):
    # Nạp mô hình một lần lúc khởi động (theo ghi chú tích hợp của Thọ).
    STATE["db"] = DB(config.DATA_DIR / "app.sqlite3")
    STATE["vision"] = Vision()
    (config.DATA_DIR / "images").mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="Trợ lý mụn trên mặt", version="1", lifespan=lifespan)
app.include_router(tracking_router)  # POST /tracking/compare của Khang, giữ nguyên hợp đồng


def db() -> DB:
    return STATE["db"]


def user(x_user: str = Header(..., description="Mã người dùng ẩn danh (POST /api/users)")) -> str:
    if not db().user_exists(x_user):
        raise HTTPException(401, "Phiên không hợp lệ. Tải lại trang để bắt đầu lại.")
    return x_user


async def read_upload(f: UploadFile) -> bytes:
    data = await f.read(config.MAX_IMAGE_BYTES + 1)
    if len(data) > config.MAX_IMAGE_BYTES:
        raise HTTPException(413, "Ảnh quá lớn (tối đa 15 MB).")
    return data


def shrink(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = config.STORE_MAX_SIDE / max(h, w)
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr


# ---------- hệ thống ----------
@app.get("/api/health")
def health():
    return {"ok": True, "modules": STATE["vision"].status() | {"reader": "that" if llm.healthy() else "tat"}}


@app.post("/api/users", status_code=201)
def new_user():
    uid = secrets.token_urlsafe(24)
    db().add_user(uid)
    return {"id": uid}


@app.delete("/api/users/me")
def delete_me(uid: str = Depends(user)):
    """Xóa toàn bộ dữ liệu của người dùng (ảnh + kết quả)."""
    for path in db().delete_user(uid):
        (config.DATA_DIR / path).unlink(missing_ok=True)
    return {"ok": True}


# ---------- ảnh ----------
@app.post("/api/quality")
async def check_quality(image: UploadFile = File(...)):
    """PH2: chỉ kiểm tra chất lượng, không lưu ảnh."""
    return quality.check(quality.decode(await read_upload(image)))


@app.post("/vision/predict")
async def vision_predict(image: UploadFile = File(...)):
    """Hợp đồng mục 3.1, không lưu ảnh. Dùng cho thử module và cho nhóm."""
    bgr = quality.decode(await read_upload(image))
    if bgr is None:
        raise HTTPException(400, quality.MESSAGES["unreadable"])
    try:
        return STATE["vision"].predict(np.ascontiguousarray(shrink(bgr)[:, :, ::-1]))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


def public(scan: dict) -> dict:
    """Bỏ đường dẫn file trên máy chủ."""
    return {k: v for k, v in scan.items() if k not in ("image", "user_id")}


@app.post("/api/scans", status_code=201)
async def new_scan(image: UploadFile = File(...), on_treatment: bool = Form(False), uid: str = Depends(user)):
    """Chụp ảnh -> cổng chất lượng -> M1/M2/M3 -> lưu. Ảnh không đạt: 422 kèm `issues` để người dùng chụp lại."""
    bgr = quality.decode(await read_upload(image))
    q = quality.check(bgr)
    if not q["ok"]:
        raise HTTPException(422, {"issues": q["issues"], "metrics": q["metrics"]})
    small = shrink(bgr)
    sid = secrets.token_hex(8)
    try:
        vision = STATE["vision"].predict(np.ascontiguousarray(small[:, :, ::-1]), seed=int(sid[:6], 16))
    except ValueError as e:
        raise HTTPException(422, {"issues": [{"code": "vision", "message": str(e)}], "metrics": q["metrics"]}) from e
    rel = f"images/{sid}.jpg"
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])  # mã hóa lại: không còn EXIF
    (config.DATA_DIR / rel).write_bytes(buf.tobytes())
    scan = {"id": sid, "user_id": uid, "created": now(), "image": rel, "width": small.shape[1],
            "height": small.shape[0], "on_treatment": int(on_treatment), "quality": q, "vision": vision}
    db().add_scan(scan)
    return public(db().scan(sid, uid))


@app.get("/api/scans")
def list_scans(uid: str = Depends(user)):
    return [public(s) for s in db().scans(uid)]


def get_scan(sid: str, uid: str) -> dict:
    s = db().scan(sid, uid)
    if s is None:
        raise HTTPException(404, "Không có lần chụp này.")
    return s


@app.get("/api/scans/{sid}")
def scan_detail(sid: str, uid: str = Depends(user)):
    return public(get_scan(sid, uid))


@app.get("/api/scans/{sid}/image")
def scan_image(sid: str, uid: str = Depends(user)):
    return FileResponse(config.DATA_DIR / get_scan(sid, uid)["image"], media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=86400"})


@app.delete("/api/scans/{sid}")
def delete_scan(sid: str, uid: str = Depends(user)):
    path = db().delete_scan(sid, uid)
    if path is None:
        raise HTTPException(404, "Không có lần chụp này.")
    (config.DATA_DIR / path).unlink(missing_ok=True)
    return {"ok": True}


class DialogueRecord(BaseModel):
    facts: dict[str, str] = {}
    screening: list[str] | None = None
    reported: list[str] = []
    asked: int = 0
    result: dict = Field(default_factory=dict)  # StepOut cuối cùng


@app.put("/api/scans/{sid}/dialogue")
def save_dialogue(sid: str, x: DialogueRecord, uid: str = Depends(user)):
    get_scan(sid, uid)
    db().update(sid, dialogue=x.model_dump())
    return {"ok": True}


# ---------- hội thoại (module của Khoa) ----------
@app.post("/dialogue/read", response_model=ReadOut)
def dialogue_read(x: ReadIn):
    try:
        return reader.read(x.message, x.question_id)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/dialogue/step", response_model=StepOut)
def dialogue_step(x: StepIn):
    try:
        return step(x)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


# ---------- theo dõi (module của Khang) ----------
def load_bgr(scan: dict) -> np.ndarray:
    return cv2.imread(str(config.DATA_DIR / scan["image"]))


def days(a: str, b: str) -> int:
    return (datetime.fromisoformat(b).date() - datetime.fromisoformat(a).date()).days


@app.get("/api/progress")
def progress(uid: str = Depends(user)):
    """Mỗi lần chụp so với lần đầu (KG10). Kết quả so sánh được lưu lại, chỉ tính một lần."""
    scans = db().scans(uid)
    if not scans:
        return {"baseline": None, "points": []}
    base, base_img = scans[0], None
    points = []
    for s in scans:
        active = sum(s["vision"]["counts_by_type"].values())
        p = {"id": s["id"], "created": s["created"], "active": active, "severity": s["vision"]["severity"],
             "counts_by_type": s["vision"]["counts_by_type"], "comparison": None}
        if s is not base:
            if s["comparison"] is None:
                base_img = base_img if base_img is not None else load_bgr(base)
                try:
                    c = compare(base_img, load_bgr(s), base["vision"]["lesions"], s["vision"]["lesions"],
                                days(base["created"], s["created"]), s["on_treatment"])
                except Exception as e:  # noqa: BLE001 - so sánh lỗi không được làm hỏng cả trang theo dõi
                    logging.exception("compare lỗi")
                    c = {"status": None, "warnings": [f"Không so sánh được: {e}"]}
                db().update(s["id"], comparison=c)
                s["comparison"] = c
            p["comparison"] = s["comparison"]
        points.append(p)
    return {"baseline": base["id"], "points": points}


@app.get("/api/report", response_class=HTMLResponse)
def report(uid: str = Depends(user)):
    """Báo cáo theo dõi để in hoặc lưu PDF (nút "Xuất báo cáo")."""
    prog = progress(uid)
    rows = []
    for p in prog["points"]:
        c = p["comparison"] or {}
        st = STATUS_NAMES.get(c.get("status"), "Lần chụp đầu" if p["id"] == prog["baseline"] else "–")
        types = ", ".join(f"{k}: {v}" for k, v in p["counts_by_type"].items())
        rows.append(f"<tr><td>{html.escape(p['created'][:10])}</td><td>{p['active']}</td><td>{html.escape(types)}</td>"
                    f"<td>{SEVERITY_NAMES.get(p['severity'], p['severity'])}</td><td>{st}</td></tr>")
    last = db().scans(uid)[-1]["dialogue"] if prog["points"] else None
    types = ""
    if last and last.get("result", {}).get("possibilities"):
        types = "<p>Nhận định gần nhất từ hội thoại: " + html.escape(", ".join(
            f"{x['name']} {round(x['prob'] * 100)}%" for x in last["result"]["possibilities"])) + "</p>"
    return f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo theo dõi mụn</title>
<style>body{{font:14px/1.5 system-ui,sans-serif;max-width:800px;margin:24px auto;padding:0 16px;color:#1d2330}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd;padding:6px 8px;text-align:left}}
.note{{color:#667085}}@media print{{button{{display:none}}}}</style></head><body>
<h1>Báo cáo theo dõi mụn trên mặt</h1><p class="note">Xuất ngày {now()[:10]}. {len(prog['points'])} lần chụp.</p>
<table><tr><th>Ngày</th><th>Số tổn thương</th><th>Theo loại</th><th>Mức độ (ước tính)</th><th>So với lần đầu</th></tr>
{''.join(rows)}</table>{types}
<p class="note">{html.escape(DISCLAIMER)}</p><button onclick="print()">In / lưu PDF</button></body></html>"""


# ---------- frontend ----------
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.middleware("http")
async def revalidate_static(request, call_next):
    """Frontend đổi là trình duyệt nhận ngay (vẫn dùng ETag nên không tải lại khi không đổi)."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
