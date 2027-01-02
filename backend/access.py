"""Phiên trình duyệt và giới hạn tài nguyên của ứng dụng một worker."""

import hashlib
import logging
import secrets
import time
from collections import OrderedDict
from threading import BoundedSemaphore, Lock

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, SecretStr

from dialogue import llm
from tracking.api import MAX_IMAGE_BYTES as TRACKING_MAX_BYTES

from . import config, partners
from .views import image_paths

router = APIRouter()
COOKIE = "acne_session"


class ReaderHealth:
    """Tình trạng một máy chủ llama.cpp, hỏi lại nhiều nhất 15 giây một lần."""

    def __init__(self, url=None):
        self.url = url
        self.last_check = float("-inf")
        self.available = False
        self.lock = Lock()

    def healthy(self):
        if time.monotonic() - self.last_check >= 15 and self.lock.acquire(blocking=False):
            try:
                # url=None: máy chủ mặc định (bộ đọc). url="": chưa cấu hình, khỏi hỏi.
                self.available = llm.healthy() if self.url is None else bool(self.url) and llm.healthy(self.url)
                self.last_check = time.monotonic()
            finally:
                self.lock.release()
        return self.available


def _digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def cookie_user(request: Request):
    token = request.cookies.get(COOKIE)
    if token and len(token) == 64:
        return request.app.state.db.session_user(_digest(token))
    return None


def user(request: Request) -> str:
    uid = cookie_user(request)
    if not uid:
        raise HTTPException(401, "Phiên đã hết hạn. Tải lại trang để bắt đầu lại.")
    return uid


def embed_or_user(request: Request) -> tuple[str, str | None]:
    """Chấp nhận cookie phiên B2C hoặc header X-Embed-Session ký HMAC cho widget nhúng."""
    token = request.headers.get("x-embed-session")
    if token is not None:
        claims = partners.verify_embed_token(token)
        if not claims:
            raise HTTPException(401, "Phiên widget nhúng không hợp lệ hoặc đã hết hạn.")
        request.app.state.db.ensure_user(claims["uid"])
        return claims["uid"], claims["partner_id"]
    uid = cookie_user(request)
    if not uid:
        raise HTTPException(401, "Phiên đã hết hạn. Tải lại trang để bắt đầu lại.")
    return uid, None


def optional_embed_or_user(request: Request) -> tuple[str | None, str | None]:
    """Đọc người dùng từ X-Embed-Session hoặc cookie nếu có; từ chối token nhúng sai."""
    token = request.headers.get("x-embed-session")
    if token is not None:
        claims = partners.verify_embed_token(token)
        if not claims:
            raise HTTPException(401, "Phiên widget nhúng không hợp lệ hoặc đã hết hạn.")
        request.app.state.db.ensure_user(claims["uid"])
        return claims["uid"], claims["partner_id"]
    return cookie_user(request), None


def evaluation(uid: str = Depends(user)):
    if not config.ENABLE_EVALUATION:
        raise HTTPException(404, "Chức năng đánh giá đang tắt.")
    return uid


@router.get("/api/health")
def health(request: Request):
    vision = request.app.state.vision
    return {
        "ok": vision.ready or vision.demo,
        "demo": vision.demo,
        "mode": vision.mode,
        "modules": vision.status()
        | {"reader": "that" if request.app.state.reader_health.healthy() else "tat"}
        | {"advisor": "that" if request.app.state.advisor_health.healthy() else "tat"},
    }


@router.post("/api/session")
def session(
    request: Request, response: Response, x_user: str | None = Header(None, max_length=128)
):
    """Thiết lập cookie hoặc nâng cấp mã cũ một lần, không trả token cho JavaScript."""
    if cookie_user(request):
        return {"ok": True}
    if x_user is not None and (not config.ALLOW_LEGACY or not x_user):
        raise HTTPException(401, "Mã cũ không còn hiệu lực.")
    token = secrets.token_hex(32)
    created = request.app.state.db.open_session(
        _digest(token),
        secrets.token_urlsafe(24),
        int(time.time()) + config.SESSION_SECONDS,
        legacy=x_user,
    )
    if not created:
        raise HTTPException(401, "Mã cũ không còn hiệu lực.")
    return _set_cookie(request, response, token)


def _set_cookie(request, response, token):
    response.set_cookie(
        COOKIE,
        token,
        httponly=True,
        samesite="strict",
        secure=config.COOKIE_SECURE or request.url.scheme == "https",
        max_age=config.SESSION_SECONDS,
    )
    return {"ok": True}


@router.post("/api/recovery")
def issue_recovery(request: Request, uid: str = Depends(user)):
    code = secrets.token_hex(16)
    request.app.state.db.save_recovery(
        uid, _digest(code), int(time.time()) + config.SESSION_SECONDS
    )
    return {"code": code}


class Recovery(BaseModel):
    code: SecretStr


@router.post("/api/recover")
def redeem_recovery(body: Recovery, request: Request, response: Response, uid: str = Depends(user)):
    code = body.code.get_secret_value().strip().lower()
    token = secrets.token_hex(32)
    try:
        restored = request.app.state.db.recover(
            uid, _digest(code), _digest(token), int(time.time()) + config.SESSION_SECONDS
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not restored:
        raise HTTPException(400, "Mã khôi phục không đúng hoặc đã hết hạn.")
    return _set_cookie(request, response, token)


@router.delete("/api/users/me")
def delete_me(
    response: Response,
    request: Request,
    actor: tuple[str, str | None] = Depends(embed_or_user),
):
    uid, embed_partner = actor
    for path in request.app.state.db.delete_user(uid):
        for name in image_paths(path):
            try:
                (config.DATA_DIR / name).unlink(missing_ok=True)
            except OSError:
                logging.warning("Chưa xóa được một tệp ảnh khi xóa tài khoản.")
    if embed_partner is None:
        response.delete_cookie(
            COOKIE,
            secure=config.COOKIE_SECURE or request.url.scheme == "https",
            httponly=True,
            samesite="strict",
        )
    return {"ok": True}


class Limits:
    """Quota theo IP trước khi tách multipart. Một bảng hữu hạn cho mỗi tiến trình."""

    def __init__(self, app):
        self.app = app
        self.windows = OrderedDict()
        self.readers = BoundedSemaphore(2)
        self.images = BoundedSemaphore(4)

    def allowed(self, key, maximum):
        now = time.monotonic()
        start, count = self.windows.get(key, (now, 0))
        if now - start >= 60:
            start, count = now, 0
        self.windows[key] = start, count + 1
        self.windows.move_to_end(key)
        if len(self.windows) > 4096:
            self.windows.popitem(last=False)
        return count < maximum

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        method = scope["method"]
        if method == "GET":
            request = Request(scope)
            path = request.url.path.rstrip("/")
            if path.startswith("/api/partner/"):
                key = (request.client.host if request.client else "local", "partner_read")
                if not self.allowed(key, 60):
                    busy = JSONResponse(
                        {"detail": "Đang có nhiều yêu cầu. Hãy thử lại sau."},
                        status_code=429,
                        headers={"Retry-After": "5"},
                    )
                    return await busy(scope, receive, send)
            return await self.app(scope, receive, send)
        if method not in {"POST", "PUT", "DELETE", "PATCH"}:
            return await self.app(scope, receive, send)
        request = Request(scope)
        path = request.url.path.rstrip("/")
        image = path in {
            "/vision/predict",
            "/tracking/compare",
            "/api/scans",
            "/api/quality",
            "/api/quality/batch",
            "/api/products/inspect-image",
        }
        default_bucket = (
            ("image", 60)
            if image
            else ("partner_write", 60)
            if path.startswith("/api/partner/")
            else ("other", 180)
        )
        group, limit = {
            "/api/session": ("session", 30),
            "/api/embed/session": ("session", 30),
            "/api/quota/redeem": ("redeem", 15),
            "/api/recover": ("restore", 10),
            "/api/recovery": ("issue", 10),
            "/dialogue/read": ("reader", 30),
            "/api/compare": ("compare", 60),
        }.get(path, default_bucket)
        key = (request.client.host if request.client else "local", group)
        busy = JSONResponse(
            {"detail": "Đang có nhiều yêu cầu. Hãy thử lại sau."},
            status_code=429,
            headers={"Retry-After": "5"},
        )
        if not self.allowed(key, limit):
            return await busy(scope, receive, send)
        # Chừa 1 MiB cho các trường và đường biên multipart.
        maximum = (
            {
                "/tracking/compare": 2 * TRACKING_MAX_BYTES,
                "/api/scans": 3 * config.MAX_IMAGE_BYTES,  # chính diện, má trái, má phải
                "/api/quality/batch": 3 * config.MAX_IMAGE_BYTES,  # tải hàng loạt 1-3 ảnh
            }.get(path, config.MAX_IMAGE_BYTES)
            + 1024**2
            if image
            else 128 * 1024
        )
        too_large = JSONResponse(
            {"detail": "Yêu cầu vượt quá dung lượng cho phép."}, status_code=413
        )
        size = request.headers.get("content-length")
        if size and (not size.isdecimal() or len(size) > 12 or int(size) > maximum):
            return await too_large(scope, receive, send)
        gate = self.readers if group == "reader" else self.images if image else None
        if gate and not gate.acquire(blocking=False):
            return await busy(scope, receive, send)
        try:
            total = 0

            async def bounded_receive():
                nonlocal total
                event = await receive()
                total += len(event.get("body", b""))
                if total > maximum:
                    raise HTTPException(413, "Yêu cầu vượt quá dung lượng cho phép.")
                return event

            await self.app(scope, bounded_receive, send)
        finally:
            if gate:
                gate.release()
