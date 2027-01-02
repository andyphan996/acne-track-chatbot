"""Giới hạn lượt phân tích ảnh B2C (3 lượt/tuần) & mở khóa bằng mã đối tác tài trợ (PH-H6)."""

import secrets
import time
from datetime import datetime, timedelta

from fastapi import HTTPException

from . import config, partners
from .db import DB

WINDOW_DAYS = 7
GRANT_TTL_SECONDS = 30 * 86400
QUOTA_EXCEEDED_MESSAGE = (
    "Bạn đã dùng hết lượt phân tích ảnh miễn phí trong tuần này. "
    "Hãy nhập mã đối tác tài trợ hoặc dùng miễn phí tab Soi sản phẩm."
)


def _cutoff_iso() -> str:
    return (datetime.now() - timedelta(days=WINDOW_DAYS)).isoformat(timespec="microseconds")


def get_quota(db: DB, uid: str) -> dict:
    base_limit = max(0, int(config.FREE_SCANS_PER_WEEK))
    used = db.count_b2c_scans_since(uid, _cutoff_iso())
    grants = db.active_quota_grants(uid)
    extra_scans = sum(int(g["extra_scans"]) for g in grants)
    limit = base_limit + extra_scans
    remaining = max(0, limit - used)
    return {
        "used": used,
        "base_limit": base_limit,
        "extra": extra_scans,
        "extra_scans": extra_scans,
        "limit": limit,
        "remaining": remaining,
        "window_days": WINDOW_DAYS,
        "can_scan": remaining > 0,
        "shield_unlimited": True,
        "demo_controls": config.demo_controls_enabled(),
        "grants": [
            {"code": g["code"], "extra_scans": g["extra_scans"], "created": g["created"]}
            for g in grants
        ],
    }


def enforce_b2c_quota(db: DB, uid: str) -> dict:
    status = get_quota(db, uid)
    if status["remaining"] <= 0:
        raise HTTPException(
            status_code=402,
            detail={
                "code": "quota_exceeded",
                "message": QUOTA_EXCEEDED_MESSAGE,
                "quota": status,
            },
        )
    return status


def redeem_code(db: DB, uid: str, raw_code: str) -> dict:
    code = (raw_code or "").strip().upper()
    if not code:
        raise HTTPException(400, "Vui lòng nhập mã đối tác tài trợ.")
    matched = None
    for partner in partners.load_partners():
        if str(partner.get("sponsor_code") or "").strip().upper() == code:
            matched = partner
            break
    if matched is None:
        raise HTTPException(
            400,
            "Mã đối tác không hợp lệ. Bạn có thể thử mã minh họa MINHKHANG-DEMO hoặc LANHDA-DEMO.",
        )
    if db.has_redeemed_code(uid, code):
        raise HTTPException(409, "Bạn đã sử dụng mã đối tác này trong chu kỳ hiện tại.")
    extra = int(matched.get("sponsor_extra_scans") or 5)
    db.add_quota_grant(
        grant_id=secrets.token_hex(12),
        uid=uid,
        code=code,
        extra_scans=extra,
        expires=int(time.time()) + GRANT_TTL_SECONDS,
    )
    updated = get_quota(db, uid)
    return {
        "ok": True,
        "code": code,
        "partner_name": matched["name"],
        "extra_scans": extra,
        "message": f"Đã cộng thêm +{extra} lượt phân tích ảnh từ {matched['name']} (Demo).",
        "quota": updated,
    }


def demo_reset(db: DB, uid: str) -> dict:
    if not config.demo_controls_enabled():
        raise HTTPException(403, "Chức năng đặt lại lượt chỉ khả dụng ở chế độ demo.")
    db.reset_demo_quota(uid)
    return {
        "ok": True,
        "message": "Đã đặt lại lượt phân tích ảnh miễn phí cho chế độ demo.",
        "quota": get_quota(db, uid),
    }
