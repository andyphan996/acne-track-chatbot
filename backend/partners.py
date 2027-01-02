"""Đối tác minh họa (Demo), xác thực X-Partner-Key và token phiên nhúng X-Embed-Session (PH-H5)."""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from functools import lru_cache
from pathlib import Path

from fastapi import Header, HTTPException

from . import config

EMBED_TTL_SECONDS = config.EMBED_TTL_SECONDS
DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]
_LOCAL_ORIGIN_PREFIXES = ("http://localhost", "http://127.0.0.1")


@lru_cache(maxsize=4)
def _load_partners_cached(path_str: str) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_partners() -> list[dict]:
    data = _load_partners_cached(str(config.CATALOG_DIR / "partners.json"))
    return [dict(p) for p in data.get("partners", [])]


def get_partner(partner_id: str) -> dict | None:
    pid = (partner_id or "").strip()
    for p in load_partners():
        if p["id"] == pid or p.get("slug") == pid:
            return p
    return None


def public_partner(partner: dict, *, include_demo_key: bool = False) -> dict:
    out = {k: v for k, v in partner.items() if k != "demo_partner_key"}
    if include_demo_key and partner.get("demo"):
        out["demo_partner_key"] = partner.get("demo_partner_key")
    return out


def clinic_partners(priority_partner_id: str | None = None) -> list[dict]:
    partners = load_partners()
    clinics = [public_partner(p) for p in partners if p.get("type") == "clinic"]
    others = [public_partner(p) for p in partners if p.get("type") != "clinic"]
    ordered = clinics + others
    if priority_partner_id:
        ordered.sort(key=lambda p: (0 if p["id"] == priority_partner_id else 1, 0 if p.get("type") == "clinic" else 1))
    return ordered


def _safe_origin(origin: str) -> bool:
    return (
        isinstance(origin, str)
        and origin.startswith(("http://", "https://"))
        and not any(ch in origin for ch in (" ", "\t", "\r", "\n", ";", "'", '"'))
    )


def _env_allowed_origins() -> list[str]:
    raw = os.getenv("ACNE_EMBED_ALLOWED_ORIGINS", "").strip()
    if not raw:
        return []
    origins: list[str] = []
    for part in raw.replace(",", " ").split():
        cleaned = part.strip().rstrip("/")
        if _safe_origin(cleaned) and cleaned not in origins:
            origins.append(cleaned)
    return origins


def _env_partner_keys() -> dict[str, str]:
    raw = os.getenv("ACNE_PARTNER_KEYS", "").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
        except ValueError:
            return {}
        if not isinstance(data, dict):
            return {}
        return {
            str(k).strip(): str(v).strip()
            for k, v in data.items()
            if str(k).strip() and str(v).strip()
        }
    out: dict[str, str] = {}
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if k and v:
            out[k] = v
    return out


def partner_allowed_origins(partner: dict | None = None) -> list[str]:
    demo_enabled = config.demo_controls_enabled()
    origins: list[str] = list(DEFAULT_ALLOWED_ORIGINS) if demo_enabled else []
    for origin in _env_allowed_origins():
        if origin not in origins:
            origins.append(origin)
    targets = [partner] if partner is not None else load_partners()
    for item in targets:
        if not item:
            continue
        for origin in item.get("allowed_origins", []):
            cleaned = origin.strip().rstrip("/") if isinstance(origin, str) else ""
            if not _safe_origin(cleaned):
                continue
            if not demo_enabled and cleaned.startswith(_LOCAL_ORIGIN_PREFIXES):
                continue
            if cleaned not in origins:
                origins.append(cleaned)
    return origins


def embed_frame_ancestors(partner_id: str | None = None) -> str:
    target = get_partner(partner_id) if partner_id else None
    origins = partner_allowed_origins(target)
    return "'self'" if not origins else "'self' " + " ".join(origins)


def _b64_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def issue_embed_token(partner_id: str, uid: str | None = None) -> tuple[str, str, int]:
    partner = get_partner(partner_id)
    if partner is None:
        raise HTTPException(404, "Không tìm thấy đối tác minh họa này.")
    uid = uid or f"embed_{secrets.token_urlsafe(16)}"
    exp = int(time.time()) + EMBED_TTL_SECONDS
    body = json.dumps(
        {"uid": uid, "partner_id": partner["id"], "exp": exp},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    payload_b64 = _b64_encode(body)
    sig = hmac.new(config.embed_secret_bytes(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    token = f"{payload_b64}.{_b64_encode(sig)}"
    return token, uid, exp


def verify_embed_token(token: str | None) -> dict | None:
    if not token or not token.isascii() or "." not in token or len(token) > 1024:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    try:
        expected_sig = hmac.new(
            config.embed_secret_bytes(), payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        actual_sig = _b64_decode(sig_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            return None
        claims = json.loads(_b64_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(claims, dict):
        return None
    uid = claims.get("uid")
    partner_id = claims.get("partner_id")
    exp = claims.get("exp")
    if (
        not isinstance(uid, str)
        or not uid
        or not isinstance(partner_id, str)
        or not isinstance(exp, int)
        or exp <= int(time.time())
        or get_partner(partner_id) is None
    ):
        return None
    return {"uid": uid, "partner_id": partner_id, "exp": exp}


def require_partner(
    pid: str,
    x_partner_key: str | None = Header(None, alias="X-Partner-Key", max_length=128),
) -> dict:
    partner = get_partner(pid)
    if partner is None:
        raise HTTPException(404, "Không tìm thấy đối tác này.")
    env_keys = _env_partner_keys()
    expected = env_keys.get(partner["id"]) or env_keys.get(partner.get("slug", "")) or ""
    if not expected:
        if partner.get("demo") and not config.demo_controls_enabled():
            raise HTTPException(
                401,
                "Khóa đối tác minh họa (Demo) không khả dụng ở chế độ vận hành thực tế.",
            )
        expected = str(partner.get("demo_partner_key") or "")
    if (
        not x_partner_key
        or not expected
        or not hmac.compare_digest(x_partner_key.encode("utf-8"), expected.encode("utf-8"))
    ):
        raise HTTPException(401, "Khóa xác thực đối tác (X-Partner-Key) không hợp lệ.")
    return partner
