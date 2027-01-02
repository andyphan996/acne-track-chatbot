"""Kiểm thử tự động toàn diện cho Hackathon v2 (PH-H1..PH-H7)."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as web
from backend import config, product_ocr, products, quality, vetting
from backend.services import MOCK_M3, mock_vision
from dialogue import safety
from tracking.sim import template_landmarks


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(web.app, "middleware_stack", None)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MOCK", True)
    monkeypatch.setattr(config, "MODE", "demo")
    monkeypatch.setattr(config, "FREE_SCANS_PER_WEEK", 3)
    monkeypatch.setattr(config, "DEMO_CONTROLS", True)
    monkeypatch.setattr(config, "ENABLE_EVALUATION", True)
    monkeypatch.setattr(web.access.llm, "healthy", lambda: False)
    monkeypatch.setattr(quality, "detect_landmarks", lambda _: template_landmarks())


@pytest.fixture
def client():
    with TestClient(web.app, base_url="https://testserver") as c:
        yield c


@pytest.fixture(scope="module")
def photo():
    tile = np.random.default_rng(7).integers(70, 210, (20, 20, 3), dtype=np.uint8)
    data = cv2.imencode(".png", np.tile(tile, (35, 30, 1)))[1].tobytes()
    return ("face.png", data, "image/png")


def _post_scan(client, photo_tuple, *, headers=None, **form):
    return client.post(
        "/api/scans",
        files={"image": photo_tuple},
        data={"consent": "true", **form},
        headers=headers,
    )


def _sample_scan(
    *,
    scan_id: str = "scan-test",
    severity: str = "nhe",
    probs: dict[str, float] | None = None,
    counts: dict[str, int] | None = None,
    dialogue: dict | None = None,
    post_acne_breakdown: dict | None = None,
    skin_barrier_alert: dict | None = None,
) -> dict:
    vision = mock_vision(600, 700) | MOCK_M3
    vision["severity"] = severity
    vision["acne_type_probs"] = probs or {
        "mun_trung_ca": 0.88,
        "viem_nang_long": 0.08,
        "khac": 0.04,
    }
    if counts is not None:
        vision["counts_by_type"] = counts
    if post_acne_breakdown is not None:
        vision["post_acne_breakdown"] = post_acne_breakdown
    if skin_barrier_alert is not None:
        vision["skin_barrier_alert"] = skin_barrier_alert
    return {
        "id": scan_id,
        "created": "2027-01-02T10:00:00.000000",
        "demo": True,
        "vision": vision,
        "dialogue": dialogue,
    }


# ---------- 1. Động cơ kiểm duyệt 4 trụ cột (PH-H2) ----------


def test_vetting_clean_otc_scores_dat():
    payload = {
        "name": "Gel rửa mặt dịu nhẹ pH 5.5 (Demo)",
        "ingredients": (
            "Aqua, Glycerin, Niacinamide, Panthenol, Centella Asiatica Extract, Zinc PCA"
        ),
        "claims": "Làm sạch dịu nhẹ hằng ngày, giữ ẩm tự nhiên cho da dầu mụn.",
        "manufacturer": "Nhà máy Dược mỹ phẩm đạt chuẩn CGMP ASEAN / ISO 22716",
        "registration_number": "DEMO-CBMP-001421/26/CBMP-HCM",
        "cgmp_certified": True,
        "packaging_complete": True,
    }
    res = vetting.evaluate_product(payload)
    assert res["status"] == "dat"
    assert res["score"] >= 80
    assert res["hard_fail"] is False
    assert res["hard_fail_reasons"] == []
    assert [p["id"] for p in res["pillars"]] == [
        "ingredients",
        "manufacturing",
        "packaging",
        "claims",
    ]
    assert sum(p["score"] for p in res["pillars"]) == res["score"]
    assert res["detected"]["beneficial"]


def test_vetting_warning_product_scores_canh_bao():
    payload = {
        "name": "Kem dưỡng ẩm tinh dầu thiên nhiên (Mẫu minh họa)",
        "ingredients": "Aqua, Cocos Nucifera Oil, Isopropyl Myristate, Alcohol Denat, Fragrance",
        "claims": "Cấp ẩm hằng ngày cho làn da mềm mịn.",
        "manufacturer": "Cơ sở Mỹ phẩm Mẫu X",
        "registration_number": "DEMO-CBMP-009911/26/CBMP-HN",
        "cgmp_certified": False,
        "packaging_complete": True,
        "has_vn_sublabel": False,
    }
    res = vetting.evaluate_product(payload)
    assert res["status"] == "canh_bao"
    assert 50 <= res["score"] < 80
    assert res["hard_fail"] is False
    assert res["detected"]["malassezia_triggers"]
    assert res["detected"]["irritants"]


def test_vetting_kem_tron_clobetasol_and_quackery_hard_fail():
    payload = {
        "name": "Kem trộn trắng cấp tốc 3 ngày",
        "ingredients": "Aqua, Clobetasol Propionate, Hydroquinone, Thủy ngân",
        "claims": (
            "Thuốc rượu bong da cấp tốc, trị dứt điểm 100%, hết mụn vĩnh viễn không cần đi bác sĩ."
        ),
        "manufacturer": "",
        "registration_number": "",
        "cgmp_certified": False,
        "packaging_complete": False,
    }
    res = vetting.evaluate_product(payload)
    assert res["status"] == "tu_choi"
    assert res["hard_fail"] is True
    assert res["score"] <= 25
    assert len(res["hard_fail_reasons"]) >= 2
    by_id = {p["id"]: p for p in res["pillars"]}
    assert by_id["ingredients"]["score"] == 0 and by_id["ingredients"]["status"] == "fail"
    assert by_id["claims"]["score"] == 0 and by_id["claims"]["status"] == "fail"
    assert res["detected"]["hard_fail_ingredients"]
    assert res["detected"]["quackery_claims"]


def test_vetting_multiple_warn_quackery_claims_trigger_hard_fail():
    payload = {
        "name": "Serum chăm sóc da",
        "ingredients": "Aqua, Glycerin, Niacinamide",
        "claims": "Cam kết trị dứt điểm 100%, hết mụn vĩnh viễn, không cần đi bác sĩ.",
        "manufacturer": "Công ty ABC CGMP",
        "registration_number": "001/26/CBMP",
        "cgmp_certified": True,
        "packaging_complete": True,
    }
    res = vetting.evaluate_product(payload)
    assert res["hard_fail"] is True
    assert res["status"] == "tu_choi"


# ---------- 2. OCR sản phẩm & Lá chắn tương thích (#shield, PH-H3) ----------


def test_product_ocr_graceful_fallback_when_tesseract_absent(client, photo, monkeypatch):
    monkeypatch.setattr(product_ocr, "_resolve_tesseract", lambda: None)
    res = client.post("/api/products/inspect-image", files={"image": photo})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ocr_available"] is False
    assert body["extracted_text"] == ""
    assert "Tesseract" in body["warning"]

    bad = client.post(
        "/api/products/inspect-image",
        files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")},
    )
    assert bad.status_code == 422


def test_product_ocr_extracts_and_splits_when_tesseract_available(client, photo, monkeypatch):
    monkeypatch.setattr(product_ocr, "_resolve_tesseract", lambda: "tesseract")
    sample_stdout = (
        b"Gel rua mat diu nhe Lanh Da\n"
        b"Ingredients: Aqua, Glycerin, Niacinamide, Panthenol\n"
        b"Lam sach diu nhe cho da dau mun.\n"
    )

    def fake_run(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout=sample_stdout, stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = client.post("/api/products/inspect-image", files={"image": photo})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ocr_available"] is True
    assert "Lanh Da" in body["suggested_name"]
    assert "Niacinamide" in body["suggested_ingredients"]
    assert "Lam sach" in body["suggested_claims"]


def test_shield_analyze_verdicts_and_safe_alternatives():
    malassezia_payload = {
        "name": "Kem dưỡng dầu dừa",
        "category": "duong_am",
        "ingredients": "Aqua, Cocos Nucifera Oil, Isopropyl Myristate, Polysorbate 60",
        "claims": "Dưỡng ẩm mềm mịn hằng ngày.",
        "manufacturer": "Cơ sở X CGMP",
        "registration_number": "DEMO-001/CBMP",
        "cgmp_certified": True,
        "packaging_complete": True,
    }

    # Chưa có lần chụp da -> chua_co_anh_da
    no_scan = products.analyze_product_for_user(malassezia_payload, latest_scan=None)
    assert no_scan["compatibility"]["verdict"] == "chua_co_anh_da"
    assert no_scan["skin_context"] is None

    # Lần chụp gần nhất nghi mụn nấm -> khong_phu_hop + gợi ý thay thế đạt chuẩn Malassezia-safe
    fungal_scan = _sample_scan(
        severity="trung_binh",
        probs={"mun_nam": 0.78, "mun_trung_ca": 0.15, "khac": 0.07},
    )
    fungal_res = products.analyze_product_for_user(malassezia_payload, latest_scan=fungal_scan)
    assert fungal_res["compatibility"]["verdict"] == "khong_phu_hop"
    assert fungal_res["skin_context"]["severity_label"] == "Trung bình"
    assert fungal_res["alternatives"]
    assert all(p["vetting"]["status"] == "dat" for p in fungal_res["alternatives"])
    assert all(p["malassezia_safe"] is True for p in fungal_res["alternatives"])
    assert all(p["demo"] is True for p in fungal_res["alternatives"])

    # Lần chụp có cờ đỏ / ca nặng -> can_bac_si
    clean_payload = products.list_presets()[0]["payload"]
    red_flag_scan = _sample_scan(
        severity="nhe",
        dialogue={"screening": ["sot"], "facts": {}, "reported": [], "asked": 1},
    )
    rf_res = products.analyze_product_for_user(clean_payload, latest_scan=red_flag_scan)
    assert rf_res["compatibility"]["verdict"] == "can_bac_si"
    assert rf_res["clinics"]

    severe_scan = _sample_scan(severity="nang")
    sev_res = products.analyze_product_for_user(clean_payload, latest_scan=severe_scan)
    assert sev_res["compatibility"]["verdict"] == "can_bac_si"

    # Sản phẩm sạch trên ca mụn trứng cá nhẹ -> phu_hop
    mild_scan = _sample_scan(severity="nhe")
    clean_res = products.analyze_product_for_user(clean_payload, latest_scan=mild_scan)
    assert clean_res["compatibility"]["verdict"] == "phu_hop"


# ---------- 3. Gợi ý 2 lớp an toàn & Cổng Khóa (PH-H4) ----------


def test_recommendations_unlocked_on_mild_scan_and_post_acne_note():
    scan = _sample_scan(
        severity="nhe",
        probs={"mun_trung_ca": 0.85, "viem_nang_long": 0.1, "khac": 0.05},
        post_acne_breakdown={"pie_red": 4, "pih_brown": 2},
    )
    rec = products.recommend_for_scan(scan)
    assert rec["locked"] is False
    assert rec["demo_catalog"] is True
    assert len(rec["products"]) >= 3
    for prod in rec["products"]:
        assert prod["demo"] is True
        assert prod["vetting"]["status"] == "dat"
        assert prod["vetting"]["score"] >= 80
    assert rec["reference_actives"]
    assert rec["clinics"]
    assert rec["post_acne_note"] is not None
    assert "PIE" in rec["post_acne_note"] and "PIH" in rec["post_acne_note"]


@pytest.mark.parametrize(
    ("case_name", "scan_kwargs"),
    [
        (
            "red_flag_sot",
            {"severity": "nhe", "dialogue": {"screening": ["sot"], "facts": {}, "reported": []}},
        ),
        (
            "kem_tron",
            {
                "severity": "nhe",
                "dialogue": {"screening": [], "facts": {"kem_tron": "co"}, "reported": []},
            },
        ),
        (
            "isotretinoin",
            {
                "severity": "nhe",
                "dialogue": {"screening": [], "facts": {"isotretinoin": "co"}, "reported": []},
            },
        ),
        (
            "thai_bu",
            {
                "severity": "nhe",
                "dialogue": {"screening": ["thai_bu"], "facts": {}, "reported": []},
            },
        ),
        ("severe_nang", {"severity": "nang"}),
        ("severe_rat_nang", {"severity": "rat_nang"}),
        (
            "non_acne_mun_nam",
            {"severity": "nhe", "probs": {"mun_nam": 0.62, "mun_trung_ca": 0.28, "khac": 0.10}},
        ),
        (
            "non_acne_rosacea",
            {"severity": "nhe", "probs": {"rosacea": 0.55, "mun_trung_ca": 0.35, "khac": 0.10}},
        ),
    ],
)
def test_recommendations_safety_lock_triggers(case_name, scan_kwargs):
    scan = _sample_scan(scan_id=f"scan-{case_name}", **scan_kwargs)
    rec = products.recommend_for_scan(scan)
    assert rec["locked"] is True, case_name
    assert rec["lock_reason"]
    assert rec["products"] == []
    assert rec["reference_actives"] == []
    assert len(rec["clinics"]) >= 1
    assert rec["clinics"][0]["type"] == "clinic"


# ---------- 4. Embed, Header bảo mật & Xác thực Đối tác (PH-H5) ----------


def test_security_headers_embed_vs_b2c_and_partner_auth(client, photo):
    root_res = client.get("/")
    assert root_res.headers.get("x-frame-options") == "DENY"
    assert "frame-ancestors 'none'" in root_res.headers.get("content-security-policy", "")

    for locked_route in ("/partner-demo", "/partner", "/api/health"):
        res = client.get(locked_route)
        assert res.headers.get("x-frame-options") == "DENY", locked_route
        assert "frame-ancestors 'none'" in res.headers.get("content-security-policy", "")

    embed_res = client.get("/embed?partner=pk-minh-khang")
    assert "x-frame-options" not in {k.lower() for k in embed_res.headers}
    embed_csp = embed_res.headers.get("content-security-policy", "")
    assert "frame-ancestors 'self'" in embed_csp
    assert "http://127.0.0.1:8000" in embed_csp

    # Cấp X-Embed-Session và chạy scan + recommendations + booking không cần cookie (cross-site)
    sess = client.post(
        "/api/embed/session",
        json={"partner_id": "pk-minh-khang"},
        headers={"sec-fetch-site": "cross-site"},
    )
    assert sess.status_code == 200, sess.text
    token = sess.json()["token"]
    assert "set-cookie" not in sess.headers
    embed_headers = {"X-Embed-Session": token, "sec-fetch-site": "cross-site"}

    scan_res = _post_scan(client, photo, headers=embed_headers)
    assert scan_res.status_code == 201, scan_res.text
    sid = scan_res.json()["id"]

    rec_res = client.get(f"/api/scans/{sid}/recommendations", headers=embed_headers)
    assert rec_res.status_code == 200 and rec_res.json()["scan_id"] == sid

    booking_res = client.post(
        "/api/bookings",
        headers=embed_headers,
        json={
            "partner_id": "pk-minh-khang",
            "source": "embed",
            "scan_id": sid,
            "patient_name": "Nguyễn Minh Khôi",
            "contact": "0909123456",
            "service": "Khám da liễu trực tiếp & soi da chuyên sâu",
            "slot": "2027-01-05 09:00 – 10:00",
            "attach_ai_summary": True,
        },
    )
    assert booking_res.status_code == 201, booking_res.text

    # Token nhúng giả -> 401; yêu cầu cross-site trên tuyến B2C thông thường -> 403
    assert (
        client.post(
            "/api/scans",
            files={"image": photo},
            data={"consent": "true"},
            headers={"X-Embed-Session": "bad.token"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/session",
            headers={"sec-fetch-site": "cross-site"},
        ).status_code
        == 403
    )

    # Partner API: sai hoặc thiếu X-Partner-Key -> 401; đúng key -> 200
    assert client.get("/api/partner/pk-minh-khang/bookings").status_code == 401
    assert (
        client.get(
            "/api/partner/pk-minh-khang/bookings", headers={"X-Partner-Key": "wrong-key"}
        ).status_code
        == 401
    )
    ok_partner = client.get(
        "/api/partner/pk-minh-khang/bookings", headers={"X-Partner-Key": "demo-clinic-key"}
    )
    assert ok_partner.status_code == 200


# ---------- 5. Vòng khép kín Embed -> Partner Portal -> Live Vetting ----------


def test_end_to_end_embed_booking_and_live_partner_vetting(client, photo):
    pid = "pk-minh-khang"
    partner_headers = {"X-Partner-Key": "demo-clinic-key"}

    token = client.post("/api/embed/session", json={"partner_id": pid}).json()["token"]
    embed_headers = {"X-Embed-Session": token}

    scan = _post_scan(client, photo, headers=embed_headers)
    assert scan.status_code == 201
    sid = scan.json()["id"]

    created = client.post(
        "/api/bookings",
        headers=embed_headers,
        json={
            "partner_id": pid,
            "source": "embed",
            "scan_id": sid,
            "patient_name": "Trần Thanh Hà",
            "contact": "0912345678",
            "service": "Khám da liễu trực tiếp & soi da chuyên sâu",
            "slot": "2027-01-06 14:00 – 15:00",
            "note": "Muốn mang kem đang dùng tới hỏi bác sĩ",
            "attach_ai_summary": True,
        },
    )
    assert created.status_code == 201
    bid = created.json()["booking"]["id"]

    # Xuất hiện ngay trên Partner Portal kèm Phiếu AI (không rò rỉ đường dẫn ảnh gốc)
    listed = client.get(f"/api/partner/{pid}/bookings", headers=partner_headers).json()["bookings"]
    found = next(b for b in listed if b["id"] == bid)
    assert found["source"] == "embed"
    assert found["status"] == "moi"
    assert found["ai_summary"] is not None
    assert found["ai_summary"]["scan_id"] == sid
    assert "image" not in found["ai_summary"]

    # Cập nhật trạng thái moi -> da_xac_nhan -> hoan_tat
    p1 = client.patch(
        f"/api/partner/{pid}/bookings/{bid}",
        headers=partner_headers,
        json={"status": "da_xac_nhan"},
    )
    assert p1.status_code == 200 and p1.json()["booking"]["status"] == "da_xac_nhan"
    p2 = client.patch(
        f"/api/partner/{pid}/bookings/{bid}",
        headers=partner_headers,
        json={"status": "hoan_tat"},
    )
    assert p2.status_code == 200 and p2.json()["booking"]["status"] == "hoan_tat"

    # Nộp kiểm duyệt 4 trụ cột live: 1 SP chuẩn (dat) + 1 SP kem trộn (tu_choi + hard_fail)
    vet_clean = client.post(
        f"/api/partner/{pid}/products/vet",
        headers=partner_headers,
        json={
            "name": "Gel rửa mặt chuẩn kiểm duyệt Live (Demo)",
            "category": "sua_rua_mat",
            "brand": "Minh Khang Lab",
            "price_hint": "220.000đ",
            "ingredients": "Aqua, Glycerin, Niacinamide, Panthenol, Centella Asiatica Extract",
            "claims": "Làm sạch dịu nhẹ dầu thừa hằng ngày cho da mụn.",
            "manufacturer": "Nhà máy CGMP ASEAN / ISO 22716",
            "registration_number": "DEMO-LIVE-001/26/CBMP",
            "cgmp_certified": True,
            "packaging_complete": True,
        },
    )
    assert vet_clean.status_code == 201
    clean_body = vet_clean.json()
    assert clean_body["vetting"]["status"] == "dat"
    assert clean_body["vetting"]["score"] >= 80
    clean_id = clean_body["product"]["id"]

    vet_quack = client.post(
        f"/api/partner/{pid}/products/vet",
        headers=partner_headers,
        json={
            "name": "Kem sâm trắng cấp tốc Live (Demo)",
            "category": "cham_mun_diu_nhe",
            "ingredients": "Aqua, Clobetasol Propionate, Hydroquinone",
            "claims": "Thuốc rượu kem trộn bong da cấp tốc, trị dứt điểm 100%.",
            "manufacturer": "",
            "registration_number": "",
            "cgmp_certified": False,
            "packaging_complete": False,
        },
    )
    assert vet_quack.status_code == 201
    quack_body = vet_quack.json()
    assert quack_body["vetting"]["status"] == "tu_choi"
    assert quack_body["vetting"]["hard_fail"] is True
    quack_id = quack_body["product"]["id"]

    # SP đạt chuẩn xuất hiện ở /api/embed/config; SP kem trộn bị chặn khỏi /api/embed/config
    embed_prods = client.get(f"/api/embed/config?partner={pid}").json()["products"]
    embed_prod_ids = {p["id"] for p in embed_prods}
    assert clean_id in embed_prod_ids
    assert quack_id not in embed_prod_ids

    stats = client.get(f"/api/partner/{pid}/stats", headers=partner_headers).json()
    assert stats["total_bookings"] >= 1
    assert stats["completed_bookings"] >= 1
    assert stats["bookings_with_ai_summary"] >= 1
    assert stats["embed_scans"] >= 1
    assert stats["rejected_products"] >= 1


# ---------- 6. Freemium Quota B2C & Miễn trừ #shield + /embed (PH-H6) ----------


def test_freemium_quota_limit_redeem_reset_and_exemptions(client, photo, monkeypatch):
    assert client.post("/api/session").status_code == 200
    q0 = client.get("/api/quota").json()
    assert q0["used"] == 0 and q0["limit"] == 3 and q0["remaining"] == 3
    assert q0["shield_unlimited"] is True

    # 3 lượt quét B2C đầu tiên -> 201
    for i in range(3):
        res = _post_scan(client, photo)
        assert res.status_code == 201, f"Lượt {i + 1} thất bại: {res.text}"

    # Lượt thứ 4 -> HTTP 402 quota_exceeded
    fourth = _post_scan(client, photo)
    assert fourth.status_code == 402
    detail = fourth.json()["detail"]
    assert detail["code"] == "quota_exceeded"
    assert detail["quota"]["remaining"] == 0

    # Khi quota B2C = 0, tab #shield vẫn miễn phí 100% (HTTP 200)
    shield_res = client.post(
        "/api/products/analyze",
        json={
            "name": "Gel rửa mặt thử khi hết quota",
            "ingredients": "Aqua, Glycerin, Niacinamide",
            "claims": "Làm sạch dịu nhẹ.",
            "manufacturer": "Nhà máy CGMP",
            "registration_number": "DEMO-001/CBMP",
            "cgmp_certified": True,
            "packaging_complete": True,
        },
    )
    assert shield_res.status_code == 200, shield_res.text

    # Embed scans dùng X-Embed-Session KHÔNG bị chặn và KHÔNG tiêu thụ quota B2C
    embed_token = client.post("/api/embed/session", json={"partner_id": "pk-minh-khang"}).json()[
        "token"
    ]
    for _ in range(4):
        er = _post_scan(client, photo, headers={"X-Embed-Session": embed_token})
        assert er.status_code == 201, er.text
    assert client.get("/api/quota").json()["used"] == 3

    # Nhập mã đối tác tài trợ MINHKHANG-DEMO mở khóa +5 lượt
    assert client.post("/api/quota/redeem", json={"code": "INVALID-CODE"}).status_code == 400
    redeemed = client.post("/api/quota/redeem", json={"code": "MINHKHANG-DEMO"})
    assert redeemed.status_code == 200, redeemed.text
    rb = redeemed.json()
    assert rb["extra_scans"] == 5
    assert rb["quota"]["limit"] == 8 and rb["quota"]["remaining"] == 5
    # Nhập trùng cùng mã -> 409
    assert client.post("/api/quota/redeem", json={"code": "MINHKHANG-DEMO"}).status_code == 409

    # Lượt quét B2C thứ 4 giờ thành công
    unlocked_scan = _post_scan(client, photo)
    assert unlocked_scan.status_code == 201
    assert client.get("/api/quota").json()["remaining"] == 4

    # Đặt lại lượt trong chế độ demo
    reset_res = client.post("/api/quota/demo-reset")
    assert reset_res.status_code == 200
    assert reset_res.json()["quota"]["used"] == 0
    assert reset_res.json()["quota"]["remaining"] == 3

    # Tắt demo controls -> demo-reset trả 403
    monkeypatch.setattr(config, "MODE", "real")
    monkeypatch.setattr(config, "MOCK", False)
    monkeypatch.setattr(config, "DEMO_CONTROLS", False)
    assert client.post("/api/quota/demo-reset").status_code == 403


# ---------- 7. Chốt chặn an toàn ngôn ngữ trên catalog sản phẩm ----------


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_strings(val)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)


def test_catalog_products_and_recommendations_pass_safety_guard():
    raw = json.loads((config.CATALOG_DIR / "products.json").read_text(encoding="utf-8"))
    assert raw["demo"] is True
    assert len(raw["products"]) >= 10

    # Toàn bộ 10 sản phẩm OTC gợi ý: không vi phạm dialogue.safety.violations() và đều đạt >= 80
    for prod in raw["products"]:
        assert prod.get("demo") is True
        vet = vetting.evaluate_product(prod)
        assert vet["status"] == "dat" and vet["score"] >= 80 and not vet["hard_fail"], prod["id"]
        for text in _iter_strings(prod):
            assert safety.violations(text) == [], f"Vi phạm safety tại {prod['id']}: {text}"

    # Các preset sạch/thận trọng không chứa kê đơn; riêng preset_kem_tron minh họa Hard-Fail
    presets_by_id = {p["id"]: p for p in raw["presets"]}
    assert {"preset_clean", "preset_kem_tron", "preset_malassezia"} <= set(presets_by_id)
    for pid in ("preset_clean", "preset_malassezia"):
        for text in _iter_strings(presets_by_id[pid]):
            assert safety.violations(text) == [], f"Vi phạm safety tại preset {pid}: {text}"
    kem_tron_vet = vetting.evaluate_product(presets_by_id["preset_kem_tron"]["payload"])
    assert kem_tron_vet["status"] == "tu_choi" and kem_tron_vet["hard_fail"] is True

    # Đầu ra recommend_for_scan cũng sạch 100% trước dialogue.safety.violations()
    rec = products.recommend_for_scan(
        _sample_scan(post_acne_breakdown={"pie_red": 3, "pih_brown": 2})
    )
    for text in _iter_strings(rec):
        assert safety.violations(text) == [], f"Vi phạm safety trong recommendation: {text}"
