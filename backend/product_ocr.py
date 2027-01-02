"""OCR cục bộ 0 MB RAM nền cho ảnh bao bì sản phẩm và ảnh chụp màn hình quảng cáo (PH-H3)."""

import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import cv2
import numpy as np

from . import config, quality
from .vetting import strip_accents

OCR_UNAVAILABLE_WARNING = (
    "Máy chủ cục bộ chưa cài Tesseract OCR. Bạn có thể dán nhanh chữ trên bao bì "
    "hoặc chọn mẫu demo bên dưới."
)
_INCI_HEADING_PREFIX_RE = re.compile(
    r"^(?:(?:full\s+)?ingredients?|thanh\s+phan(?:\s+(?:chinh|day\s+du))?|inci)\b"
)
_INCI_COLON_TAIL_RE = re.compile(
    r"(?:^|[\s,.;(\[/\-])(?:(?:full\s+)?ingredients?|thanh\s+phan(?:\s+(?:chinh|day\s+du))?|inci)$"
)
_INCI_MARKERS = (
    "aqua",
    "water",
    "glycerin",
    "niacinamide",
    "panthenol",
    "parfum",
    "fragrance",
    "clobetasol",
    "hydroquinone",
    "betamethasone",
    "cocos nucifera",
    "isopropyl",
    "polysorbate",
    "acid",
    "alcohol",
    "extract",
)


def _preprocess_for_ocr(bgr: np.ndarray) -> bytes:
    h, w = bgr.shape[:2]
    long_side = max(h, w)
    if long_side < 1200:
        scale = 1200.0 / long_side
        bgr = cv2.resize(
            bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_CUBIC
        )
    elif long_side > 2400:
        scale = 2400.0 / long_side
        bgr = cv2.resize(
            bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (0, 0), 1.2)
    sharp = cv2.addWeighted(clahe, 1.5, blur, -0.5, 0)
    ok, buf = cv2.imencode(".png", sharp)
    if not ok:
        raise ValueError("Không xử lý được ảnh sản phẩm để nhận dạng chữ.")
    return buf.tobytes()


def _resolve_tesseract() -> str | None:
    cmd = config.TESSERACT_CMD
    if not cmd:
        return None
    found = shutil.which(cmd)
    if found:
        return found
    p = Path(cmd)
    return str(p) if p.is_file() else None


def _match_inci_heading(line: str) -> tuple[int, str] | None:
    """Tìm tiêu đề bảng thành phần trên từng dòng, tránh lệch chỉ số Unicode NFD."""
    for colon in re.finditer(r":", line):
        left_norm = strip_accents(line[: colon.start()])
        if _INCI_COLON_TAIL_RE.search(left_norm):
            after = line[colon.end() :].strip()
            prio = 1 if _INCI_HEADING_PREFIX_RE.fullmatch(left_norm) else 2
            return prio, after

    norm = strip_accents(line)
    m = _INCI_HEADING_PREFIX_RE.match(norm)
    if not m:
        return None
    heading_words = len(m.group(0).split())
    tokens = line.split()
    rest = " ".join(tokens[heading_words:]).lstrip(":-–— \t").strip()
    has_dash = len(tokens) > heading_words and tokens[heading_words].startswith(("-", "–", "—"))
    if (
        not rest
        or has_dash
        or "," in rest
        or any(mk in strip_accents(rest) for mk in _INCI_MARKERS)
    ):
        return 1, rest
    return None


def _split_extracted_text(text: str) -> tuple[str, str, str]:
    lines = [
        re.sub(r"\s+", " ", unicodedata.normalize("NFC", ln)).strip()
        for ln in text.splitlines()
    ]
    lines = [ln for ln in lines if len(ln) >= 2]
    if not lines:
        return "", "", ""

    suggested_name = ""
    name_idx = -1
    for idx, ln in enumerate(lines[:4]):
        norm = strip_accents(ln)
        if not any(k in norm for k in ("ingredients", "thanh phan", "cong dung", "huong dan")):
            suggested_name = ln[:100]
            name_idx = idx
            break

    heading_match: tuple[int, int, str] | None = None  # (priority, line_idx, after_text)
    for idx, ln in enumerate(lines):
        found = _match_inci_heading(ln)
        if found is None:
            continue
        prio, after = found
        if heading_match is None or prio < heading_match[0]:
            heading_match = (prio, idx, after)
            if prio == 1:
                break

    suggested_ingredients = ""
    inci_indices: set[int] = set()
    if heading_match is not None:
        _, heading_idx, after = heading_match
        parts = [after] if after else []
        inci_indices.add(heading_idx)
        for j in range(heading_idx + 1, min(len(lines), heading_idx + 5)):
            cand = lines[j]
            if "," in cand or any(m in strip_accents(cand) for m in _INCI_MARKERS):
                parts.append(cand)
                inci_indices.add(j)
            else:
                break
        suggested_ingredients = ", ".join(p for p in parts if p)
    else:
        inci_lines = []
        for idx, ln in enumerate(lines):
            if ln.count(",") >= 2 or any(m in strip_accents(ln) for m in _INCI_MARKERS):
                inci_lines.append(ln)
                inci_indices.add(idx)
                if len(inci_lines) >= 4:
                    break
        suggested_ingredients = ", ".join(inci_lines)

    claim_lines = [
        ln for idx, ln in enumerate(lines) if idx != name_idx and idx not in inci_indices
    ]
    suggested_claims = " ".join(claim_lines[:6])[:600]
    return suggested_name, suggested_ingredients[:1500], suggested_claims


def inspect_product_image(raw_bytes: bytes) -> dict:
    """Giải mã an toàn bằng Pillow (MAX_PIXELS), tiền xử lý OpenCV và OCR cục bộ qua Tesseract."""
    if not raw_bytes:
        raise ValueError("Tệp ảnh sản phẩm rỗng. Hãy chọn ảnh JPEG, PNG hoặc WebP hợp lệ.")
    bgr, err = quality._decode(raw_bytes)
    if err or bgr is None:
        msg = (
            quality.MESSAGES[err]
            if err in ("too_large", "too_many_pixels", "animated")
            else "Không đọc được ảnh sản phẩm. Hãy chọn ảnh JPEG, PNG hoặc WebP."
        )
        raise ValueError(msg)

    png_bytes = _preprocess_for_ocr(bgr)
    binary = _resolve_tesseract()
    if not binary:
        return {
            "ocr_available": False,
            "extracted_text": "",
            "suggested_name": "",
            "suggested_ingredients": "",
            "suggested_claims": "",
            "warning": OCR_UNAVAILABLE_WARNING,
        }

    text = ""
    ran_ok = False
    for lang in ("vie+eng", "eng"):
        try:
            proc = subprocess.run(
                [binary, "stdin", "stdout", "-l", lang, "--psm", "6"],
                input=png_bytes,
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return {
                "ocr_available": False,
                "extracted_text": "",
                "suggested_name": "",
                "suggested_ingredients": "",
                "suggested_claims": "",
                "warning": OCR_UNAVAILABLE_WARNING,
            }
        if proc.returncode == 0:
            text = proc.stdout.decode("utf-8", errors="replace").strip()
            ran_ok = True
            break

    if not ran_ok:
        return {
            "ocr_available": False,
            "extracted_text": "",
            "suggested_name": "",
            "suggested_ingredients": "",
            "suggested_claims": "",
            "warning": OCR_UNAVAILABLE_WARNING,
        }

    name, ingredients, claims = _split_extracted_text(text)
    warning = (
        None
        if text
        else "Ảnh hơi mờ hoặc ít chữ nên chưa tách được rõ. Bạn có thể dán chữ trực tiếp vào ô bên dưới."
    )
    return {
        "ocr_available": True,
        "extracted_text": text,
        "suggested_name": name,
        "suggested_ingredients": ingredients,
        "suggested_claims": claims,
        "warning": warning,
    }
