"""Động cơ kiểm duyệt sản phẩm 4 trụ cột chống 'lang băm' & kem trộn (PH-H2)."""

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from . import config

STATUS_LABELS = {
    "dat": "Đạt kiểm duyệt",
    "canh_bao": "Cần thận trọng",
    "tu_choi": "Từ chối / Cảnh báo nguy cơ",
}
_NEG_PREFIX_RE = re.compile(
    r"(?:^|[\s,.;:(\[/\-])(?:"
    r"khong(?:\s+(?:chua|co|dung|su\s+dung|phai(?:\s+la)?|gay|tron|pha|them))?"
    r"|phuc\s+hoi(?:\s+da)?\s+sau(?:\s+(?:nhiem|dung|khi\s+ngung|khi\s+dung))?"
    r"|sau\s+(?:nhiem|dung|khi\s+ngung|khi\s+dung)"
    r"|no|free\s+of|without|zero"
    r")\s+(?:[a-z0-9\-]+(?:\s+[a-z0-9\-]+){0,2}\s*(?:(?:/|&)\s*|\b(?:va|hay|hoac)\b\s+))?$"
)
_NEG_SUFFIX_RE = re.compile(r"^\s*(?:-\s*free\b|free(?=$|[,.;:)\]/]))")


def strip_accents(text: str) -> str:
    """Chuẩn hóa chữ thường không dấu tiếng Việt, rút gọn khoảng trắng."""
    if not text:
        return ""
    s = unicodedata.normalize("NFD", text.lower().replace("đ", "d").replace("Đ", "d"))
    cleaned = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", cleaned).strip()


@lru_cache(maxsize=4)
def _load_rules_cached(path_str: str) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_rules() -> dict:
    return _load_rules_cached(str(config.CATALOG_DIR / "inci_rules.json"))


def _is_negated_context(text_norm: str, start: int, end: int) -> bool:
    prefix = text_norm[:start]
    if _NEG_PREFIX_RE.search(prefix):
        return True
    suffix = text_norm[end:]
    if _NEG_SUFFIX_RE.match(suffix):
        return True
    return False


def _match_rules(
    text_norm: str,
    rule_items: list[dict],
    *,
    extra: dict | None = None,
    allow_compact: bool = False,
) -> list[dict]:
    if not text_norm or not rule_items:
        return []
    hits = []
    seen = set()
    for item in rule_items:
        item_id = item.get("id")
        if item_id in seen:
            continue
        for raw_pat in item.get("patterns", []):
            pat = strip_accents(raw_pat)
            if not pat:
                continue
            if allow_compact and " " in pat:
                body = r"[\s\-_]*".join(re.escape(tok) for tok in pat.split())
            else:
                body = re.escape(pat)
            regex = rf"(?<![a-z0-9]){body}(?![a-z0-9])"
            matched = False
            for m in re.finditer(regex, text_norm):
                if _is_negated_context(text_norm, m.start(), m.end()):
                    continue
                matched = True
                break
            if matched:
                hit = {
                    "id": item_id,
                    "matched_pattern": raw_pat,
                }
                for key in ("group", "reason", "label", "source"):
                    if key in item:
                        hit[key] = item[key]
                if extra:
                    hit.update(extra)
                hits.append(hit)
                seen.add(item_id)
                break
    return hits


def _pillar_status(score: int, max_score: int, *, hard_fail: bool = False) -> str:
    if hard_fail:
        return "fail"
    ratio = score / max_score if max_score else 0
    if ratio >= 0.75:
        return "pass"
    if ratio >= 0.45:
        return "warn"
    return "fail"


def evaluate_product(payload: dict, rules: dict | None = None) -> dict:
    """Chấm điểm sản phẩm theo 4 trụ cột (0–100) kèm cơ chế Hard-Fail."""
    rules = rules or load_rules()
    name = str(payload.get("name") or "").strip()
    ingredients = str(payload.get("ingredients") or "").strip()
    claims = str(payload.get("claims") or "").strip()
    manufacturer = str(payload.get("manufacturer") or "").strip()
    registration_number = str(payload.get("registration_number") or "").strip()

    ingredients_norm = strip_accents(ingredients)
    claims_norm = strip_accents(" . ".join(x for x in (name, claims) if x))
    combined_norm = strip_accents(" . ".join(x for x in (name, ingredients, claims) if x))

    hard_fail = False
    hard_fail_reasons: list[str] = []

    # --- Trụ cột 1: Thành phần nguyên liệu INCI (40 đ) ---
    hard_fail_ingredients = _match_rules(
        combined_norm, rules.get("hard_fail_ingredients", []), allow_compact=True
    )
    malassezia_triggers = _match_rules(ingredients_norm, rules.get("malassezia_triggers", []))
    irritants = _match_rules(ingredients_norm, rules.get("irritants_on_inflamed", []))
    beneficial = _match_rules(ingredients_norm, rules.get("beneficial_gentle", []))

    p1_findings: list[str] = []
    if hard_fail_ingredients:
        p1_score = 0
        hard_fail = True
        for hit in hard_fail_ingredients:
            msg = f"Phát hiện chất cấm/nguy cơ cao ({hit['matched_pattern']}): {hit.get('reason', '')}"
            p1_findings.append(msg)
            hard_fail_reasons.append(msg)
    elif not ingredients:
        p1_score = 12
        p1_findings.append(
            "Chưa cung cấp bảng thành phần INCI để kiểm tra hoạt chất cấm hoặc chất dễ kích ứng."
        )
    else:
        p1_score = 32
        p1_score += min(8, len(beneficial) * 2)
        p1_score -= min(12, len(malassezia_triggers) * 3)
        p1_score -= min(12, len(irritants) * 4)
        p1_score = max(0, min(40, p1_score))
        if beneficial:
            names = ", ".join(h["matched_pattern"] for h in beneficial[:5])
            p1_findings.append(f"Ghi nhận hoạt chất dịu nhẹ có lợi: {names}.")
        else:
            p1_findings.append("Không phát hiện chất cấm trong bảng thành phần đã cung cấp.")
        if malassezia_triggers:
            names = ", ".join(h["matched_pattern"] for h in malassezia_triggers[:4])
            p1_findings.append(f"Chứa chất có thể nuôi nấm Malassezia / gây bít tắc: {names}.")
        if irritants:
            names = ", ".join(h["matched_pattern"] for h in irritants[:4])
            p1_findings.append(f"Chứa thành phần dễ gây kích ứng khi da đang viêm: {names}.")

    p1_status = _pillar_status(p1_score, 40, hard_fail=bool(hard_fail_ingredients))

    # --- Trụ cột 2: Sản xuất & Nguồn gốc (20 đ) ---
    manuf_norm = strip_accents(manufacturer)
    cgmp = bool(payload.get("cgmp_certified")) or any(
        token in manuf_norm for token in ("cgmp", "iso 22716", "iso22716", "gmp")
    )
    p2_score = 0
    p2_findings: list[str] = []
    if len(registration_number) >= 4:
        p2_score += 9
        p2_findings.append(f"Có số công bố / hồ sơ lưu hành: {registration_number}.")
    else:
        p2_findings.append("Thiếu số công bố mỹ phẩm của Cục Quản lý Dược / Sở Y tế.")
    if len(manufacturer) >= 3:
        p2_score += 7
        p2_findings.append(f"Ghi rõ nhà sản xuất / đơn vị chịu trách nhiệm: {manufacturer}.")
    else:
        p2_findings.append("Chưa ghi rõ nhà sản xuất hoặc đơn vị chịu trách nhiệm phân phối.")
    if cgmp:
        p2_score += 4
        p2_findings.append("Ghi nhận tiêu chuẩn sản xuất CGMP / ISO 22716.")
    else:
        p2_findings.append("Chưa ghi nhận tiêu chuẩn CGMP / ISO 22716.")
    p2_status = _pillar_status(p2_score, 20)

    # --- Trụ cột 3: Bao bì & Nhãn phụ (20 đ) ---
    packaging_complete = payload.get("packaging_complete")
    has_inci = (
        bool(payload["has_inci_label"])
        if payload.get("has_inci_label") is not None
        else bool(ingredients)
    )
    has_expiry = (
        bool(payload["has_expiry_lot"])
        if payload.get("has_expiry_lot") is not None
        else bool(packaging_complete)
    )
    has_vn_label = (
        bool(payload["has_vn_sublabel"])
        if payload.get("has_vn_sublabel") is not None
        else bool(packaging_complete)
    )
    sealed = (
        bool(payload["sealed_packaging"])
        if payload.get("sealed_packaging") is not None
        else bool(packaging_complete)
    )

    p3_score = 0
    p3_findings: list[str] = []
    if has_inci:
        p3_score += 6
        p3_findings.append("Có in đầy đủ bảng thành phần INCI trên bao bì.")
    else:
        p3_findings.append("Thiếu bảng thành phần INCI rõ ràng trên nhãn.")
    if has_expiry:
        p3_score += 5
        p3_findings.append("Có hạn sử dụng và số lô sản xuất.")
    else:
        p3_findings.append("Thiếu thông tin hạn sử dụng hoặc số lô sản xuất.")
    if has_vn_label:
        p3_score += 5
        p3_findings.append("Có nhãn phụ tiếng Việt rõ đơn vị chịu trách nhiệm.")
    else:
        p3_findings.append("Thiếu nhãn phụ tiếng Việt theo quy định lưu hành mỹ phẩm.")
    if sealed:
        p3_score += 4
        p3_findings.append("Bao bì kín, có niêm phong chống giả/chống mở.")
    else:
        p3_findings.append("Chưa xác nhận bao bì niêm phong kín nguyên vẹn.")
    p3_status = _pillar_status(p3_score, 20)

    # --- Trụ cột 4: Trung thực mô tả & Chống quảng cáo 'lang băm' (20 đ) ---
    quack_hard = _match_rules(
        claims_norm,
        rules.get("quackery_claims_hard_fail", []),
        extra={"severity": "hard_fail"},
        allow_compact=True,
    )
    quack_warn = _match_rules(
        claims_norm,
        rules.get("quackery_claims_warn", []),
        extra={"severity": "warn"},
        allow_compact=True,
    )
    quackery_claims = quack_hard + quack_warn

    p4_findings: list[str] = []
    p4_hard_fail = False
    if quack_hard:
        p4_score = 0
        p4_hard_fail = True
        hard_fail = True
        for hit in quack_hard:
            msg = f"Quảng cáo dấu hiệu nguy cơ cao ('{hit['matched_pattern']}'): {hit.get('reason', '')}"
            p4_findings.append(msg)
            hard_fail_reasons.append(msg)
        for hit in quack_warn:
            p4_findings.append(
                f"Kèm lời hứa thổi phồng ('{hit['matched_pattern']}'): {hit.get('reason', '')}"
            )
    elif len(quack_warn) >= 2:
        p4_score = 0
        p4_hard_fail = True
        hard_fail = True
        matched_list = ", ".join(f"'{h['matched_pattern']}'" for h in quack_warn[:4])
        reason = (
            f"Phát hiện nhiều cụm quảng cáo thổi phồng sai quy chuẩn mỹ phẩm ({matched_list})."
        )
        p4_findings.append(reason)
        hard_fail_reasons.append(reason)
    elif len(quack_warn) == 1:
        p4_score = 8
        hit = quack_warn[0]
        p4_findings.append(
            f"Cảnh báo ngôn từ thổi phồng ('{hit['matched_pattern']}'): {hit.get('reason', '')}"
        )
    else:
        p4_score = 20
        p4_findings.append("Mô tả công dụng trung thực, không phát hiện dấu hiệu quảng cáo 'lang băm'.")
    p4_status = _pillar_status(p4_score, 20, hard_fail=p4_hard_fail)

    raw_total = p1_score + p2_score + p3_score + p4_score
    score = min(raw_total, 25) if hard_fail else raw_total

    if hard_fail or score < 50:
        status = "tu_choi"
    elif score >= 80:
        status = "dat"
    else:
        status = "canh_bao"

    if status == "tu_choi" and hard_fail:
        summary = (
            "Sản phẩm bị từ chối tự động do phát hiện thành phần cấm hoặc dấu hiệu kem trộn / quảng cáo 'lang băm'. "
            "Không khuyến khích tự sử dụng."
        )
    elif status == "tu_choi":
        summary = (
            "Sản phẩm chưa đạt ngưỡng minh bạch tối thiểu (dưới 50/100) do thiếu nguồn gốc, nhãn mác hoặc mô tả chưa đáng tin cậy."
        )
    elif status == "canh_bao":
        summary = (
            "Sản phẩm chưa phát hiện chất cấm nhưng có yếu tố cần thận trọng về thành phần dễ kích ứng/nuôi nấm hoặc thiếu thông tin công bố."
        )
    else:
        summary = (
            "Sản phẩm đạt chuẩn kiểm duyệt 4 trụ cột với bảng thành phần dịu nhẹ, thông tin nguồn gốc rõ ràng và mô tả trung thực."
        )

    pillars = [
        {
            "id": "ingredients",
            "name": "Thành phần nguyên liệu (INCI)",
            "score": p1_score,
            "max_score": 40,
            "status": p1_status,
            "findings": p1_findings,
        },
        {
            "id": "manufacturing",
            "name": "Sản xuất & Nguồn gốc",
            "score": p2_score,
            "max_score": 20,
            "status": p2_status,
            "findings": p2_findings,
        },
        {
            "id": "packaging",
            "name": "Bao bì & Nhãn phụ",
            "score": p3_score,
            "max_score": 20,
            "status": p3_status,
            "findings": p3_findings,
        },
        {
            "id": "claims",
            "name": "Trung thực mô tả & Chống 'lang băm'",
            "score": p4_score,
            "max_score": 20,
            "status": p4_status,
            "findings": p4_findings,
        },
    ]

    return {
        "score": score,
        "status": status,
        "status_label": STATUS_LABELS[status],
        "hard_fail": hard_fail,
        "hard_fail_reasons": hard_fail_reasons,
        "summary": summary,
        "pillars": pillars,
        "detected": {
            "hard_fail_ingredients": hard_fail_ingredients,
            "malassezia_triggers": malassezia_triggers,
            "irritants": irritants,
            "beneficial": beneficial,
            "quackery_claims": quackery_claims,
        },
    }
