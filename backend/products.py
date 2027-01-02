"""Gợi ý sản phẩm OTC 2 lớp an toàn & phân tích tương thích sản phẩm với làn da (PH-H3, PH-H4)."""

import json
from functools import lru_cache
from pathlib import Path

from . import chat, config, partners, vetting

CRITICAL_LOCK_FLAGS = {
    "tu_hai",
    "sjs_ten",
    "mat_do_dau",
    "sung_lan",
    "sot",
    "not_sung_dau",
    "not_bat_thuong",
    "duoi_13",
}
NON_ACNE_VULGARIS = {
    "mun_nam": "mụn nấm Malassezia",
    "viem_nang_long": "viêm nang lông",
    "rosacea": "trứng cá đỏ (rosacea)",
    "mun_coc": "mụn cóc",
    "mun_thit": "mụn thịt",
    "mun_corticoid": "mụn do corticoid / kem trộn",
}
ACNE_TYPE_LABELS = {
    "mun_trung_ca": "Mụn trứng cá thông thường",
    "mun_nam": "Nghi mụn nấm Malassezia",
    "viem_nang_long": "Nghi viêm nang lông",
    "mun_corticoid": "Nghi mụn do corticoid",
    "rosacea": "Nghi trứng cá đỏ (rosacea)",
    "mun_ke": "Nghi mụn kê",
    "mun_thit": "Nghi mụn thịt",
    "mun_coc": "Nghi mụn cóc",
    "khac": "Nhóm tổn thương da khác",
}
CATEGORY_LABELS = {
    "sua_rua_mat": "Sữa rửa mặt",
    "sua_tam": "Sữa tắm dịu nhẹ",
    "duong_am": "Dưỡng ẩm phục hồi",
    "chong_nang": "Chống nắng không bít tắc",
    "cham_mun_diu_nhe": "Chăm sóc điểm dịu nhẹ",
}
SEVERITY_LABELS = {
    "nhe": "Nhẹ",
    "trung_binh": "Trung bình",
    "nang": "Nặng",
    "rat_nang": "Rất nặng",
}
RECOMMENDATION_DISCLAIMER = (
    "Danh mục đối tác và sản phẩm chỉ mang tính minh họa (Demo) & tham khảo chăm sóc hỗ trợ, "
    "không phải chỉ định điều trị hay kê đơn thay bác sĩ da liễu."
)
SHIELD_DISCLAIMER = (
    "Kết quả kiểm duyệt 4 trụ cột và đánh giá tương thích chỉ mang tính tham khảo hỗ trợ phòng tránh "
    "kem trộn / sản phẩm kém an toàn, không thay thế khám bác sĩ da liễu."
)


@lru_cache(maxsize=4)
def _load_catalog_cached(path_str: str) -> dict:
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    products = []
    for item in raw.get("products", []):
        p = dict(item)
        p["vetting"] = vetting.evaluate_product(p)
        products.append(p)
    return {
        "demo": bool(raw.get("demo", True)),
        "products": products,
        "presets": [dict(x) for x in raw.get("presets", [])],
    }


def load_catalog() -> dict:
    return _load_catalog_cached(str(config.CATALOG_DIR / "products.json"))


def list_presets() -> list[dict]:
    return [dict(p) for p in load_catalog()["presets"]]


def _catalog_product_card(product: dict, *, why_match: str | None = None) -> dict:
    return {
        "id": product["id"],
        "partner_id": product.get("partner_id"),
        "name": product["name"],
        "brand": product.get("brand", ""),
        "category": product.get("category", "sua_rua_mat"),
        "category_label": product.get("category_label")
        or CATEGORY_LABELS.get(product.get("category", ""), "Chăm sóc da"),
        "demo": bool(product.get("demo", True)),
        "price_hint": product.get("price_hint", "Giá minh họa"),
        "malassezia_safe": bool(product.get("malassezia_safe", True)),
        "sensitive_safe": bool(product.get("sensitive_safe", True)),
        "ingredients": product.get("ingredients", ""),
        "claims": product.get("claims", ""),
        "why_match": why_match or product.get("why_match_hint", "Phù hợp chăm sóc hỗ trợ dịu nhẹ."),
        "vetting": product["vetting"],
    }


def format_partner_product_row(row: dict) -> dict:
    payload = row.get("payload") or {}
    cat = payload.get("category") or "sua_rua_mat"
    return {
        "id": row["id"],
        "partner_id": row["partner_id"],
        "name": payload.get("name", "Sản phẩm minh họa"),
        "brand": payload.get("brand", ""),
        "category": cat,
        "category_label": CATEGORY_LABELS.get(cat, "Chăm sóc da"),
        "price_hint": payload.get("price_hint", "Giá minh họa"),
        "demo": True,
        "origin": "submitted",
        "status": row["status"],
        "payload": payload,
        "vetting": row["vetting"],
        "created": row["created"],
    }


def partner_vetted_products(
    partner_id: str, extra_rows: list[dict] | None = None, *, approved_only: bool = True
) -> list[dict]:
    """Danh sách sản phẩm của đối tác (từ catalog + đã nộp sống trong SQLite)."""
    items = []
    for row in extra_rows or []:
        if approved_only and row.get("status") != "dat":
            continue
        formatted = format_partner_product_row(row)
        if approved_only:
            payload = formatted["payload"]
            items.append(
                {
                    "id": formatted["id"],
                    "partner_id": formatted["partner_id"],
                    "name": formatted["name"],
                    "brand": formatted["brand"],
                    "category": formatted["category"],
                    "category_label": formatted["category_label"],
                    "demo": True,
                    "price_hint": formatted["price_hint"],
                    "ingredients": payload.get("ingredients", ""),
                    "claims": payload.get("claims", ""),
                    "why_match": "Sản phẩm đối tác mới đạt kiểm duyệt 4 trụ cột.",
                    "vetting": formatted["vetting"],
                }
            )
        else:
            items.append(formatted)

    for prod in load_catalog()["products"]:
        if prod.get("partner_id") != partner_id:
            continue
        if approved_only and prod["vetting"]["status"] != "dat":
            continue
        if approved_only:
            items.append(_catalog_product_card(prod))
        else:
            items.append(
                {
                    "id": prod["id"],
                    "partner_id": prod["partner_id"],
                    "name": prod["name"],
                    "brand": prod.get("brand", ""),
                    "category": prod["category"],
                    "category_label": prod.get("category_label")
                    or CATEGORY_LABELS.get(prod["category"], "Chăm sóc da"),
                    "price_hint": prod.get("price_hint", ""),
                    "demo": True,
                    "origin": "catalog",
                    "status": prod["vetting"]["status"],
                    "payload": {
                        "name": prod["name"],
                        "category": prod["category"],
                        "brand": prod.get("brand", ""),
                        "price_hint": prod.get("price_hint", ""),
                        "ingredients": prod.get("ingredients", ""),
                        "claims": prod.get("claims", ""),
                        "manufacturer": prod.get("manufacturer", ""),
                        "registration_number": prod.get("registration_number", ""),
                        "cgmp_certified": prod.get("cgmp_certified", True),
                        "packaging_complete": prod.get("packaging_complete", True),
                    },
                    "vetting": prod["vetting"],
                    "created": None,
                }
            )
    return items


def _extract_scan_signals(scan: dict, resumed: dict | None = None) -> dict:
    vision = scan.get("vision") or {}
    if resumed is None:
        resumed = chat.resume(vision, scan.get("dialogue"))
    state = resumed.get("state") or {}
    output = resumed.get("output") or {}
    facts = state.get("facts") or {}
    screening = set(state.get("screening") or [])
    reported = set(state.get("reported") or [])
    question_screening = set(state.get("question_screening") or [])
    notes_map = state.get("notes") or {}
    note_flags = (
        {k for k, v in notes_map.items() if v == "co"} if isinstance(notes_map, dict) else set()
    )
    all_flags = screening | reported | question_screening | note_flags
    if facts.get("tuoi") == "duoi_13":
        all_flags.add("duoi_13")
    if isinstance(notes_map, dict) and notes_map.get("mun_boc") == "co" and facts.get("dau") == "co":
        all_flags.add("not_sung_dau")
    warnings_text = " ".join(output.get("warnings") or [])
    probs = output.get("probs") or vision.get("acne_type_probs") or {}
    vision_probs = vision.get("acne_type_probs") or {}
    top_type, top_prob = None, 0.0
    if probs:
        top_type, top_prob = max(probs.items(), key=lambda kv: kv[1])
    elif vision_probs:
        top_type, top_prob = max(vision_probs.items(), key=lambda kv: kv[1])

    user_texts = " ".join(
        m.get("text", "") for m in (resumed.get("messages") or []) if m.get("role") == "user"
    )
    mentions_body = any(
        kw in vetting.strip_accents(user_texts)
        for kw in ("lung", "nguc", "vai", "co the", "sua tam", "body")
    )
    counts = vision.get("counts_by_type") or {}
    return {
        "vision": vision,
        "output": output,
        "facts": facts,
        "all_flags": all_flags,
        "warnings_text": warnings_text,
        "probs": probs,
        "vision_probs": vision_probs,
        "top_type": top_type,
        "top_prob": float(top_prob),
        "severity": vision.get("severity"),
        "counts": counts,
        "total_lesions": sum(counts.values()),
        "inflamed_count": counts.get("papule", 0) + counts.get("pustule", 0) + counts.get("nodule", 0),
        "dark_spots_count": len(vision.get("dark_spots") or []),
        "post_acne_breakdown": vision.get("post_acne_breakdown"),
        "skin_barrier_alert": vision.get("skin_barrier_alert"),
        "mentions_body": mentions_body,
    }


def _evaluate_safety_lock_detail(signals: dict) -> tuple[bool, str | None, str | None, str | None]:
    output = signals["output"]
    facts = signals["facts"]
    all_flags = signals["all_flags"]
    severity = signals["severity"]
    warnings_norm = vetting.strip_accents(signals["warnings_text"])

    if output.get("red_flag") or (all_flags & CRITICAL_LOCK_FLAGS):
        if "duoi_13" in all_flags and not output.get("red_flag") and not (
            (all_flags - {"duoi_13"}) & CRITICAL_LOCK_FLAGS
        ):
            return (
                True,
                "Trẻ dưới 13 tuổi cần được bác sĩ da liễu thăm khám trực tiếp. "
                "Hệ thống đã khóa danh sách gợi ý mỹ phẩm tự chọn và ưu tiên kết nối bác sĩ da liễu.",
                "urgent",
                "duoi_13",
            )
        return (
            True,
            "Phát hiện dấu hiệu cảnh báo y khoa cần được bác sĩ đánh giá trực tiếp. "
            "Hệ thống đã khóa danh sách gợi ý mỹ phẩm và ưu tiên kết nối khám bác sĩ da liễu.",
            "urgent",
            "red_flag",
        )
    if facts.get("kem_tron") == "co":
        return (
            True,
            "Bạn có tiền sử dùng sản phẩm nghi chứa corticoid / kem trộn. "
            "Hệ thống tạm khóa gợi ý mỹ phẩm trị mụn để tránh kích ứng bùng phát; "
            "hãy mang sản phẩm đang dùng đến bác sĩ da liễu để được hướng dẫn phục hồi an toàn.",
            "high",
            "kem_tron",
        )
    if facts.get("isotretinoin") == "co":
        return (
            True,
            "Bạn đang sử dụng thuốc uống đặc trị cần bác sĩ da liễu theo dõi chặt chẽ. "
            "Hệ thống tạm khóa gợi ý mỹ phẩm tự mua; vui lòng chỉ dùng sản phẩm theo hướng dẫn của bác sĩ điều trị.",
            "high",
            "isotretinoin",
        )
    if "thai_bu" in all_flags or "mang thai" in warnings_norm or "cho con bu" in warnings_norm:
        return (
            True,
            "Trong giai đoạn mang thai hoặc cho con bú, hệ thống khóa gợi ý sản phẩm chăm sóc mụn tự chọn. "
            "Hãy trao đổi với bác sĩ da liễu trước khi sử dụng sản phẩm mới.",
            "medium",
            "thai_bu",
        )
    if severity in ("nang", "rat_nang"):
        return (
            True,
            "Mức độ tổn thương ước tính thuộc nhóm nặng / nguy cơ để lại sẹo. "
            "Hệ thống tạm khóa gợi ý mỹ phẩm OTC và ưu tiên đặt lịch khám bác sĩ da liễu.",
            "high",
            "severe",
        )

    for source_probs in (signals["probs"], signals["vision_probs"]):
        if not source_probs:
            continue
        top_cls, top_val = max(source_probs.items(), key=lambda kv: kv[1])
        if top_cls in NON_ACNE_VULGARIS and top_val >= 0.45:
            label = NON_ACNE_VULGARIS[top_cls]
            return (
                True,
                f"Dữ liệu hiện nghiêng về nhóm {label} ({round(top_val * 100)}%) thay vì mụn trứng cá thông thường. "
                "Mỹ phẩm chăm sóc mụn thông thường có thể không phù hợp hoặc làm nặng thêm; "
                "hệ thống khóa gợi ý mỹ phẩm để bạn ưu tiên khám bác sĩ da liễu.",
                "medium",
                "non_acne_vulgaris",
            )
    return False, None, None, None


def _evaluate_safety_lock(signals: dict) -> tuple[bool, str | None, str | None]:
    locked, reason, severity, _ = _evaluate_safety_lock_detail(signals)
    return locked, reason, severity


def safety_lock_status(scan: dict, resumed: dict | None = None) -> dict:
    """Kiểm tra nhanh trạng thái Cổng Khóa An toàn (không nạp catalog/phòng khám)."""
    signals = _extract_scan_signals(scan, resumed=resumed)
    locked, lock_reason, lock_severity = _evaluate_safety_lock(signals)
    return {
        "locked": locked,
        "lock_reason": lock_reason,
        "lock_severity": lock_severity,
    }


def _build_post_acne_note(breakdown: dict | None) -> str | None:
    if not isinstance(breakdown, dict):
        return None
    pie = int(breakdown.get("pie_red") or 0)
    pih = int(breakdown.get("pih_brown") or 0)
    if pie <= 0 and pih <= 0:
        return None
    if pie > 0 and pih > 0:
        return (
            f"Ghi nhận {pie} vết thâm đỏ (PIE — giãn mạch sau viêm) và {pih} vết thâm nâu (PIH — tăng sắc tố). "
            "Thâm đỏ PIE ưu tiên làm dịu, phục hồi hàng rào da và tránh chà xát; "
            "thâm nâu PIH cần chống nắng phổ rộng đều đặn hằng ngày và tham khảo bác sĩ về hướng làm đều màu."
        )
    if pie > 0:
        return (
            f"Ghi nhận {pie} vết thâm đỏ (PIE — giãn mạch sau viêm). "
            "Ưu tiên bước làm dịu, phục hồi hàng rào bảo vệ da (Panthenol, Rau má, Ceramide), "
            "chống nắng đều và hạn chế tác động cơ học lên da."
        )
    return (
        f"Ghi nhận {pih} vết thâm nâu (PIH — tăng sắc tố sau viêm). "
        "Quan trọng nhất là chống nắng phổ rộng hằng ngày, dưỡng ẩm dịu nhẹ và trao đổi với bác sĩ da liễu "
        "để lựa chọn hoạt chất cải thiện sắc tố phù hợp."
    )


def _reference_actives_for(signals: dict) -> list[dict]:
    actives = [
        {
            "name": "Niacinamide (Vitamin B3)",
            "role": "Hỗ trợ điều tiết dầu thừa, làm dịu đỏ và củng cố hàng rào bảo vệ da",
            "note": "Hoạt chất chăm sóc dịu nhẹ phổ biến; hỏi thêm dược sĩ/bác sĩ nếu da rất nhạy cảm.",
        },
        {
            "name": "Panthenol (Vitamin B5) & Ceramide",
            "role": "Hỗ trợ giữ ẩm và phục hồi lớp màng ẩm tự nhiên",
            "note": "Hữu ích khi da đang khô căng hoặc có nhiều nốt đỏ sau viêm.",
        },
        {
            "name": "Kẽm PCA (Zinc PCA) & Rau má (Centella)",
            "role": "Hỗ trợ kiểm soát bóng dầu và làm dịu vùng da dễ nổi mụn",
            "note": "Chỉ mang tính chăm sóc hỗ trợ; không thay thế thuốc điều trị của bác sĩ.",
        },
    ]
    breakdown = signals.get("post_acne_breakdown") or {}
    if signals["dark_spots_count"] > 0 or (breakdown.get("pih_brown") or 0) > 0:
        actives.append(
            {
                "name": "Màng lọc chống nắng phổ rộng (Zinc Oxide / SPF phù hợp)",
                "role": "Hạn chế tia UV làm đậm thêm vết thâm sau mụn",
                "note": "Ưu tiên kết cấu mỏng nhẹ, không gây bít tắc lỗ chân lông.",
            }
        )
    return actives


def _why_match_for(product: dict, signals: dict) -> str:
    cat = product.get("category")
    counts = signals["counts"]
    breakdown = signals.get("post_acne_breakdown") or {}
    if cat == "sua_tam":
        return "Hỗ trợ làm sạch dịu nhẹ vùng lưng/ngực sau đổ mồ hôi, không dầu nặng gây bí da."
    if cat == "chong_nang" and (signals["dark_spots_count"] > 0 or breakdown.get("pih_brown", 0) > 0):
        return "Giúp bảo vệ vùng da có vết thâm sau mụn trước tia UV với kết cấu mỏng nhẹ không bít tắc."
    if cat == "duong_am" and (signals["inflamed_count"] > 0 or breakdown.get("pie_red", 0) > 0):
        return "Cấp ẩm mỏng nhẹ và làm dịu vùng da đang có nốt đỏ / thâm đỏ PIE mà không gây nặng mặt."
    if cat == "sua_rua_mat" and counts.get("comedone", 0) > 0:
        return "Làm sạch dầu thừa dịu nhẹ giúp lỗ chân lông thông thoáng ở vùng có nhân mụn."
    return product.get("why_match_hint", "Đạt kiểm duyệt 4 trụ cột, phù hợp chăm sóc hỗ trợ dịu nhẹ.")


def recommend_for_scan(
    scan: dict,
    partner_id: str | None = None,
    extra_partner_products: list[dict] | None = None,
) -> dict:
    """Gợi ý sản phẩm OTC & phòng khám theo cơ chế 2 lớp an toàn (read-only trên scan)."""
    signals = _extract_scan_signals(scan)
    locked, lock_reason, lock_severity = _evaluate_safety_lock(signals)
    clinics = partners.clinic_partners(priority_partner_id=partner_id)
    post_acne_note = _build_post_acne_note(signals.get("post_acne_breakdown"))

    if locked:
        return {
            "scan_id": scan["id"],
            "demo_catalog": True,
            "locked": True,
            "lock_reason": lock_reason,
            "lock_severity": lock_severity,
            "summary": (
                "Cổng Khóa An toàn đang bật: ẩn gợi ý mỹ phẩm trị mụn và ưu tiên đặt lịch bác sĩ da liễu."
            ),
            "products": [],
            "reference_actives": [],
            "post_acne_note": post_acne_note,
            "clinics": clinics,
            "disclaimer": RECOMMENDATION_DISCLAIMER,
        }

    catalog = [p for p in load_catalog()["products"] if p["vetting"]["status"] == "dat"]
    # Nếu là phiên đối tác cụ thể, đưa sản phẩm đã đạt kiểm duyệt của đối tác đó lên trước.
    if partner_id:
        catalog.sort(key=lambda p: (0 if p.get("partner_id") == partner_id else 1, -p["vetting"]["score"]))
    else:
        catalog.sort(key=lambda p: -p["vetting"]["score"])

    target_cats = ["sua_rua_mat", "duong_am", "chong_nang", "cham_mun_diu_nhe"]
    if signals["mentions_body"]:
        target_cats.append("sua_tam")

    picked: list[dict] = []
    seen_ids: set[str] = set()

    # Gộp sản phẩm đối tác đạt chuẩn theo từng danh mục (ưu tiên trước catalog tĩnh cùng danh mục).
    extra_cards: list[dict] = []
    for row in extra_partner_products or []:
        if row.get("status") != "dat":
            continue
        formatted = format_partner_product_row(row)
        payload = formatted["payload"]
        extra_cards.append(
            {
                "id": formatted["id"],
                "partner_id": formatted["partner_id"],
                "name": formatted["name"],
                "brand": formatted["brand"],
                "category": formatted["category"],
                "category_label": formatted["category_label"],
                "demo": True,
                "price_hint": formatted["price_hint"],
                "malassezia_safe": not bool(formatted["vetting"]["detected"]["malassezia_triggers"]),
                "sensitive_safe": not bool(formatted["vetting"]["detected"]["irritants"]),
                "ingredients": payload.get("ingredients", ""),
                "claims": payload.get("claims", ""),
                "why_match": "Sản phẩm đối tác vừa đạt kiểm duyệt 4 trụ cột.",
                "vetting": formatted["vetting"],
            }
        )
    extra_cards.sort(key=lambda c: -c["vetting"]["score"])

    for cat in target_cats:
        extra_match = next((c for c in extra_cards if c["category"] == cat and c["id"] not in seen_ids), None)
        if extra_match is not None:
            picked.append(extra_match)
            seen_ids.add(extra_match["id"])
            continue
        candidates = [p for p in catalog if p["category"] == cat and p["id"] not in seen_ids]
        if not candidates:
            continue
        chosen = candidates[0]
        picked.append(_catalog_product_card(chosen, why_match=_why_match_for(chosen, signals)))
        seen_ids.add(chosen["id"])

    if len(picked) < 5:
        for card in extra_cards:
            if card["id"] in seen_ids or card["category"] in target_cats:
                continue
            picked.append(card)
            seen_ids.add(card["id"])
            if len(picked) >= 5:
                break

    if signals["total_lesions"] == 0:
        summary = (
            "Ảnh chưa ghi nhận tổn thương mụn rõ rệt. Bạn có thể tham khảo chu trình làm sạch, "
            "dưỡng ẩm và chống nắng dịu nhẹ đã qua kiểm duyệt 4 trụ cột bên dưới."
        )
    else:
        summary = (
            "Không ghi nhận cờ đỏ khẩn cấp. Dưới đây là gợi ý chăm sóc hỗ trợ OTC (minh họa Demo) "
            "đã đạt kiểm duyệt 4 trụ cột, kết hợp lựa chọn đặt lịch khám bác sĩ da liễu."
        )

    return {
        "scan_id": scan["id"],
        "demo_catalog": True,
        "locked": False,
        "lock_reason": None,
        "lock_severity": None,
        "summary": summary,
        "products": picked[:5],
        "reference_actives": _reference_actives_for(signals),
        "post_acne_note": post_acne_note,
        "clinics": clinics,
        "disclaimer": RECOMMENDATION_DISCLAIMER,
    }


def _safe_alternatives(category: str | None = None, *, require_malassezia_safe: bool = False) -> list[dict]:
    approved = [p for p in load_catalog()["products"] if p["vetting"]["status"] == "dat"]
    if require_malassezia_safe:
        approved = [p for p in approved if p.get("malassezia_safe", True)]
    same_cat = [p for p in approved if category and p["category"] == category]
    others = [p for p in approved if not (category and p["category"] == category)]
    chosen = (same_cat + others)[:3]
    return [
        _catalog_product_card(
            p,
            why_match="Sản phẩm minh họa (Demo) đã đạt kiểm duyệt 4 trụ cột, không chứa chất cấm và dịu nhẹ cho da mụn.",
        )
        for p in chosen
    ]


def analyze_product_for_user(payload: dict, latest_scan: dict | None = None) -> dict:
    """Đánh giá 4 trụ cột cho 1 sản phẩm người dùng tải lên/dán chữ + đối chiếu làn da gần nhất."""
    product_name = str(payload.get("name") or "").strip() or "Sản phẩm đang kiểm tra"
    category = str(payload.get("category") or "sua_rua_mat").strip()
    vet = vetting.evaluate_product(payload)
    detected = vet["detected"]
    clinics = partners.clinic_partners()

    if latest_scan is None:
        reasons = ["Chưa có lần chụp phân tích da nào trong phiên hiện tại để đối chiếu cá nhân hóa."]
        if vet["status"] == "tu_choi":
            reasons.append(
                "Dù chưa có ảnh da, sản phẩm này đã bị từ chối ở bước kiểm duyệt an toàn — tuyệt đối không tự dùng."
            )
            advice = (
                "Tránh sử dụng sản phẩm này do rủi ro kem trộn / chất cấm. "
                "Bạn có thể tham khảo các sản phẩm đạt kiểm duyệt bên dưới hoặc chụp ảnh da ở tab Chụp ảnh."
            )
        elif vet["status"] == "canh_bao":
            reasons.append("Sản phẩm có một số thành phần hoặc thông tin cần thận trọng.")
            advice = "Hãy chụp ảnh da ở tab Chụp ảnh để hệ thống đối chiếu kỹ hơn với nền da hiện tại của bạn."
        else:
            advice = "Sản phẩm đạt kiểm duyệt cơ bản. Hãy chụp ảnh da ở tab Chụp ảnh để đánh giá độ hợp với nền da của riêng bạn."
        compatibility = {
            "verdict": "chua_co_anh_da",
            "verdict_label": "Chưa có ảnh da để đối chiếu",
            "reasons": reasons,
            "advice": advice,
        }
        need_alt = vet["status"] in ("tu_choi", "canh_bao")
        return {
            "product_name": product_name,
            "vetting": vet,
            "skin_context": None,
            "compatibility": compatibility,
            "alternatives": _safe_alternatives(category, require_malassezia_safe=bool(detected["malassezia_triggers"]))
            if need_alt
            else [],
            "clinics": clinics,
            "disclaimer": SHIELD_DISCLAIMER,
        }

    signals = _extract_scan_signals(latest_scan)
    barrier = signals.get("skin_barrier_alert") or {}
    barrier_level = barrier.get("level") if isinstance(barrier, dict) else None
    top_type = signals["top_type"]
    skin_context = {
        "scan_id": latest_scan["id"],
        "created": latest_scan["created"],
        "severity": signals["severity"],
        "severity_label": SEVERITY_LABELS.get(signals["severity"]),
        "top_type": top_type,
        "top_type_label": ACNE_TYPE_LABELS.get(top_type, "Chưa phân nhóm"),
        "top_prob": round(signals["top_prob"], 2),
        "red_flag": bool(signals["output"].get("red_flag")),
        "inflamed_count": signals["inflamed_count"],
        "skin_barrier_alert": barrier if barrier else None,
    }

    locked, lock_reason, _, lock_code = _evaluate_safety_lock_detail(signals)
    strict_medical_lock = locked and lock_code != "non_acne_vulgaris"
    suspect_fungal = (
        top_type == "mun_nam"
        or signals["probs"].get("mun_nam", 0.0) >= 0.35
        or signals["vision_probs"].get("mun_nam", 0.0) >= 0.35
    )

    reasons: list[str] = []
    if vet["hard_fail"] or vet["status"] == "tu_choi":
        verdict = "khong_phu_hop"
        verdict_label = "Không phù hợp — Cảnh báo nguy cơ an toàn"
        reasons.extend(vet["hard_fail_reasons"][:3] or ["Sản phẩm không đạt ngưỡng kiểm duyệt an toàn 4 trụ cột."])
        if locked and lock_reason:
            reasons.append(lock_reason)
        advice = (
            "Tuyệt đối tránh dùng sản phẩm này lên mặt. "
            "Hãy mang sản phẩm và phiếu tóm tắt đi khám bác sĩ da liễu hoặc xem sản phẩm thay thế đạt kiểm duyệt bên dưới."
            if locked
            else "Tuyệt đối tránh dùng sản phẩm này lên mặt. Bạn có thể xem các sản phẩm thay thế đạt kiểm duyệt bên dưới hoặc đặt lịch tư vấn."
        )
    elif strict_medical_lock:
        verdict = "can_bac_si"
        verdict_label = "Cần hỏi bác sĩ da liễu trước khi dùng"
        if "duoi_13" in signals["all_flags"]:
            reasons.append("Trẻ dưới 13 tuổi cần được bác sĩ da liễu thăm khám trực tiếp trước khi dùng sản phẩm mới.")
        if signals["output"].get("red_flag") or (
            (signals["all_flags"] - {"duoi_13"}) & CRITICAL_LOCK_FLAGS
        ):
            reasons.append("Hồ sơ da gần nhất có dấu hiệu cờ đỏ lâm sàng cần bác sĩ đánh giá trực tiếp.")
        if signals["severity"] in ("nang", "rat_nang"):
            reasons.append("Mức độ mụn gần nhất thuộc nhóm nặng, không nên tự ý thử sản phẩm mới.")
        if signals["facts"].get("kem_tron") == "co":
            reasons.append("Bạn từng dùng kem nghi chứa corticoid/kem trộn; hàng rào da đang rất nhạy cảm.")
        if signals["facts"].get("isotretinoin") == "co":
            reasons.append(
                "Bạn đang sử dụng thuốc uống đặc trị cần bác sĩ da liễu theo dõi chặt chẽ nên cần tránh tự bổ sung sản phẩm chăm sóc mụn mới."
            )
        warnings_norm = vetting.strip_accents(signals["warnings_text"])
        if "thai_bu" in signals["all_flags"] or "mang thai" in warnings_norm or "cho con bu" in warnings_norm:
            reasons.append("Đang mang thai hoặc cho con bú cần hỏi bác sĩ trước khi dùng sản phẩm mới.")
        if not reasons and lock_reason:
            reasons.append(lock_reason)
        advice = "Không nên tự ý dùng sản phẩm này lúc này. Hãy mang trực tiếp sản phẩm và phiếu tóm tắt đi khám bác sĩ da liễu."
    elif suspect_fungal and detected["malassezia_triggers"]:
        verdict = "khong_phu_hop"
        verdict_label = "Không phù hợp với nền da nghi mụn nấm"
        trig_names = ", ".join(h["matched_pattern"] for h in detected["malassezia_triggers"][:4])
        reasons.append(
            f"Lần chụp gần nhất có dấu hiệu nghi mụn nấm Malassezia, trong khi sản phẩm chứa thành phần dễ nuôi nấm: {trig_names}."
        )
        if detected["irritants"]:
            irr_names = ", ".join(h["matched_pattern"] for h in detected["irritants"][:3])
            reasons.append(f"Ngoài ra sản phẩm còn chứa chất dễ kích ứng: {irr_names}.")
        advice = "Nên tránh sản phẩm chứa dầu/este nuôi nấm Malassezia này, ưu tiên lựa chọn đạt chuẩn Malassezia-safe và hỏi ý kiến bác sĩ."
    elif locked:
        verdict = "can_bac_si"
        verdict_label = "Cần hỏi bác sĩ da liễu trước khi dùng"
        if lock_reason:
            reasons.append(lock_reason)
        if detected["irritants"]:
            irr_names = ", ".join(h["matched_pattern"] for h in detected["irritants"][:3])
            reasons.append(f"Sản phẩm còn chứa thành phần dễ gây kích ứng: {irr_names}.")
        advice = "Không nên tự ý dùng sản phẩm chăm sóc mụn thông thường khi nghi ngờ tình trạng da ngoài mụn trứng cá. Hãy mang sản phẩm đến khám bác sĩ da liễu."
    elif (barrier_level == "nghi_kich_ung" or signals["inflamed_count"] >= 5) and len(detected["irritants"]) >= 2:
        verdict = "khong_phu_hop"
        verdict_label = "Không phù hợp — Dễ kích ứng nền da viêm"
        irr_names = ", ".join(h["matched_pattern"] for h in detected["irritants"][:4])
        reasons.append(f"Nền da gần nhất đang có nhiều nốt viêm / nhạy cảm, sản phẩm chứa nhiều chất dễ kích ứng ({irr_names}).")
        advice = "Nên chọn công thức tối giản không hương liệu, không cồn khô để tránh làm đỏ rát nặng hơn."
    elif (
        vet["status"] == "canh_bao"
        or (detected["irritants"] and (signals["inflamed_count"] >= 1 or barrier_level in ("nhay_cam", "nghi_kich_ung")))
        or bool(detected["malassezia_triggers"])
    ):
        verdict = "than_trong"
        verdict_label = "Cần thận trọng khi sử dụng"
        if detected["irritants"]:
            irr_names = ", ".join(h["matched_pattern"] for h in detected["irritants"][:3])
            reasons.append(f"Chứa thành phần có thể gây châm chích khi da đang có nốt viêm: {irr_names}.")
        if detected["malassezia_triggers"]:
            trig_names = ", ".join(h["matched_pattern"] for h in detected["malassezia_triggers"][:3])
            reasons.append(f"Chứa dầu/este có thể gây bí lỗ chân lông hoặc kích mụn nấm ({trig_names}).")
        if vet["status"] == "canh_bao" and not reasons:
            reasons.append("Sản phẩm còn thiếu một số thông tin công bố/nhãn mác hoặc có cảnh báo mô tả.")
        advice = "Nếu vẫn cân nhắc dùng, hãy thử trước trên vùng da nhỏ ở quai hàm trong 3–5 ngày và ngưng ngay nếu thấy đỏ rát hoặc nổi thêm sẩn."
    else:
        verdict = "phu_hop"
        verdict_label = "Phù hợp chăm sóc hỗ trợ tham khảo"
        reasons.append("Đạt kiểm duyệt 4 trụ cột, không ghi nhận chất cấm hay nhóm dễ kích ứng với nền da gần nhất.")
        if detected["beneficial"]:
            names = ", ".join(h["matched_pattern"] for h in detected["beneficial"][:4])
            reasons.append(f"Có thành phần dịu nhẹ hỗ trợ hàng rào da: {names}.")
        advice = "Phù hợp để tham khảo trong chu trình chăm sóc cơ bản. Vẫn nên theo dõi phản ứng da trong tuần đầu sử dụng."

    need_alt = vet["status"] in ("tu_choi", "canh_bao") or verdict in (
        "khong_phu_hop",
        "than_trong",
        "can_bac_si",
    )
    return {
        "product_name": product_name,
        "vetting": vet,
        "skin_context": skin_context,
        "compatibility": {
            "verdict": verdict,
            "verdict_label": verdict_label,
            "reasons": reasons,
            "advice": advice,
        },
        "alternatives": _safe_alternatives(
            category, require_malassezia_safe=suspect_fungal or bool(detected["malassezia_triggers"])
        )
        if need_alt
        else [],
        "clinics": clinics,
        "disclaimer": SHIELD_DISCLAIMER,
    }
