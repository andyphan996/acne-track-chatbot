"""Headless smoke test against a running local demo. Uses a fresh browser context."""

import io
import os
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = os.getenv("ACNE_TEST_URL", "http://127.0.0.1:8000")


# Emscripten của @mediapipe/tasks-vision đưa dòng INFO này ra stderr (browser console.error)
# khi khởi tạo thành công XNNPACK CPU delegate trong WASM; không phải lỗi ứng dụng hay CSP.
_BENIGN_WASM_INFO = ("INFO: Created TensorFlow Lite XNNPACK delegate for CPU.",)


def _attach_error_monitors(target_page, errors):
    """Theo dõi mọi pageerror, console.error và phản hồi 404 trên mọi tab."""
    target_page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
    target_page.on(
        "console",
        lambda msg: (
            errors.append(f"console.error: {msg.text}")
            if msg.type == "error" and msg.text.strip() not in _BENIGN_WASM_INFO
            else None
        ),
    )
    target_page.on(
        "response",
        lambda res: errors.append(f"404 response: {res.url}") if res.status == 404 else None,
    )


def _synthetic_small_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), (190, 150, 130)).save(buf, "PNG")
    return buf.getvalue()


def run(page):
    expect.set_options(timeout=25000)
    errors = []
    _attach_error_monitors(page, errors)
    page.context.on("page", lambda popup_page: _attach_error_monitors(popup_page, errors))

    page.goto(URL, wait_until="networkidle")
    page.set_default_timeout(20000)
    expect(page.get_by_role("button", name="Bản demo")).to_be_visible()

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    def shot(name):
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            f"Tràn ngang tại màn hình {name}: "
            f"{page.evaluate('[document.documentElement.scrollWidth, innerWidth]')}"
        )
        if os.getenv("ACNE_SCREENSHOTS"):
            page.screenshot(path=ROOT / ".web-data" / f"{name}.png", full_page=True)

    shot("desktop")

    # 1. Camera eKYC trực tiếp (khung 3 bước, điểm sẵn sàng, chụp thử với camera giả lập).
    click("Mở camera")
    expect(page.locator("video")).not_to_have_js_property("videoWidth", 0)
    expect(page.get_by_text("Camera hướng dẫn trực tiếp")).to_be_visible()
    expect(page.get_by_label("Tiến trình chụp 3 góc")).to_be_visible()
    click("Chụp ngay")
    expect(page.get_by_text("Cần chụp lại ảnh")).to_be_visible()
    click("Chọn ảnh khác")

    # 2. Luồng Smart Batch nhiều ảnh (chọn 3 ảnh tổng hợp -> /api/quality/batch).
    guide_bytes = (ROOT / "frontend/public/guide.png").read_bytes()
    with page.expect_response(lambda res: "/api/quality/batch" in res.url and res.status == 200):
        page.locator("input[type=file]").set_input_files(
            [
                {"name": "chinh.png", "mimeType": "image/png", "buffer": guide_bytes},
                {"name": "trung.png", "mimeType": "image/png", "buffer": guide_bytes},
                {"name": "nho.png", "mimeType": "image/png", "buffer": _synthetic_small_png()},
            ]
        )
    expect(page.get_by_text("Ảnh đạt yêu cầu")).to_be_visible()
    expect(page.get_by_role("progressbar", name="Điểm chuẩn bị ảnh")).to_be_visible()
    expect(page.locator(".ekyc-unassigned")).to_contain_text("trung.png")
    expect(page.locator(".ekyc-unassigned")).to_contain_text("nho.png")
    shot("smart_batch")
    click("Chọn ảnh khác")

    # 3. Tạo 3 lần chụp để phủ cả:
    #    - Lần 0 (Desktop): HEIC bị chặn, cận cảnh, thử ảnh bên, hội thoại đủ lượt + red flag.
    #    - Lần 1 (Mobile 320px): red flag từ sàng lọc ban đầu.
    #    - Lần 2 (Mobile 320px, đang điều trị): hoàn tất không red flag để kiểm chứng Quick Prompt
    #      từ Theo dõi sang Chat và so sánh Lần đầu / Lần liền trước (>= 3 lần chụp).
    for index in range(3):
        if index == 1:
            page.set_viewport_size({"width": 320, "height": 844})
        if index:
            page.get_by_role("link", name="Chụp ảnh").click()
            page.locator("input[type=file]").set_input_files(ROOT / "frontend/public/guide.png")
        else:
            page.locator("input[type=file]").set_input_files(
                {"name": "mau.HEIC", "mimeType": "image/heic", "buffer": b"fixture"}
            )
            expect(page.get_by_role("alert")).to_contain_text("JPEG")
            click("Dùng ảnh mẫu")
        expect(page.get_by_text("Ảnh đạt yêu cầu")).to_be_visible()
        expect(page.get_by_role("progressbar", name="Điểm chuẩn bị ảnh")).to_be_visible()
        if index == 0:
            # Ảnh chính nhận cả ảnh chụp sát, chỉ nhắc.
            click("Chọn ảnh khác")
            close = Image.open(ROOT / "frontend/public/guide.png").convert("RGB")
            w, h = close.size
            buf = io.BytesIO()
            close.crop((w * 3 // 10, h // 10, w * 7 // 10, h * 9 // 10)).save(buf, "PNG")
            page.locator("input[type=file]").set_input_files(
                {"name": "gan.png", "mimeType": "image/png", "buffer": buf.getvalue()}
            )
            expect(page.get_by_text("Ảnh dùng được")).to_be_visible()
            shot("close")
            click("Chọn ảnh khác")
            page.locator("input[type=file]").set_input_files(ROOT / "frontend/public/guide.png")
            expect(page.get_by_text("Ảnh đạt yêu cầu")).to_be_visible()
            # Ảnh nhìn thẳng không được nhận làm ảnh má trái, và bỏ qua được bước này.
            click("ảnh má trái")
            expect(page.get_by_text("Quay mặt sang bên phải của bạn")).to_be_visible()
            page.locator("input[type=file]").set_input_files(ROOT / "frontend/public/guide.png")
            expect(page.get_by_text("Mặt chưa quay đủ")).to_be_visible()
            click("Lật ảnh (nếu ảnh selfie bị lật gương)")
            expect(page.get_by_role("button", name="Bỏ lật ảnh")).to_be_visible()
            expect(page.get_by_text("Mặt chưa quay đủ")).to_be_visible()
            click("Chọn ảnh khác")
            click("Bỏ qua ảnh này")
            expect(page.get_by_text("Ảnh đạt yêu cầu")).to_be_visible()
        expect(page.get_by_role("button", name="Lưu và trò chuyện")).to_be_disabled()
        page.get_by_role("checkbox", name="Tôi đồng ý").check()
        expect(page.locator(".consent").last).to_contain_text("cookie")
        if index == 2:
            page.get_by_role("checkbox", name="Tôi đang điều trị").check()
            expect(page.get_by_role("button", name="Lưu và trò chuyện")).to_be_disabled()
            expect(page.locator(".ekyc-inline-hint")).to_be_visible()
            page.get_by_label("Ngày bắt đầu điều trị").fill("2020-01-01")
        shot(f"quality{index}")
        click("Lưu và trò chuyện")

        # Kiểm chứng Dashboard kết quả 5 giây (ResultDashboard + FaceHeatmap + chip lọc loại nốt).
        expect(page.get_by_text("Không có dấu hiệu nào")).to_be_visible()
        expect(page.locator(".rd-panel")).to_be_visible()
        expect(page.locator(".rd-sev-scale")).to_be_visible()
        expect(page.locator(".face-heatmap.is-count svg")).to_be_visible()
        expect(page.locator(".scan-photo rect").first).to_be_visible()
        expect(page.locator('[aria-live="polite"] :is(input, button, form)')).to_have_count(0)

        if index == 0:
            filter_group = page.get_by_role("group", name="Lọc đánh dấu theo loại tổn thương")
            expect(filter_group).to_be_visible()
            total_marks = page.locator(".scan-photo rect").count()
            assert total_marks > 1
            first_type_chip = filter_group.locator("button").nth(1)
            first_type_chip.click()
            expect(first_type_chip).to_have_attribute("aria-pressed", "true")
            expect(page.locator(".filter-note")).to_be_visible()
            filtered_marks = page.locator(".scan-photo rect").count()
            assert 0 < filtered_marks < total_marks
            filter_group.get_by_role("button", name="Tất cả", exact=True).click()
            expect(page.locator(".scan-photo rect")).to_have_count(total_marks)

        click("Phóng to ảnh đã lưu")
        expect(page.locator(".photo-dialog rect").first).to_be_visible()
        click("Đóng ảnh")
        click("Ẩn đánh dấu")
        expect(page.locator(".scan-photo rect")).to_have_count(0)
        click("Hiện đánh dấu")
        shot(f"chat{index}")

        if index == 1:
            page.get_by_role("checkbox").first.check()
            click("Xác nhận lựa chọn")
            expect(page.locator(".warning")).to_be_visible()
        elif index == 2:
            click("Không có dấu hiệu nào")
            for _ in range(5):
                page.locator(".options button, .clinic").first.wait_for()
                if page.locator(".clinic").count():
                    break
                with page.expect_response("**/chat"):
                    click("Không biết")
                expect(page.get_by_role("status")).to_have_count(0)
            expect(page.locator(".clinic")).to_be_visible()
        else:
            click("Không có dấu hiệu nào")
            expect(page.get_by_role("button", name="Không biết")).to_be_visible()
            if page.request.get(URL + "/api/health").json()["modules"]["reader"] == "tat":
                expect(page.get_by_label("Tin nhắn")).to_have_count(0)
            click("Quay lại câu trước")
            click("Không có dấu hiệu nào")
            expect(page.get_by_role("button", name="Không biết")).to_be_visible()
            page.reload(wait_until="networkidle")
            expect(page.get_by_role("button", name="Không biết")).to_be_visible()
            for _ in range(5):
                page.locator(".options button, .clinic").first.wait_for()
                if page.locator(".clinic").count():
                    break
                with page.expect_response("**/chat"):
                    click("Không biết")
                expect(page.get_by_role("status")).to_have_count(0)
            expect(page.locator(".clinic")).to_be_visible()
            page.get_by_label("Tin nhắn").fill("Có nên dùng thuốc gì?")
            click("Gửi")
            expect(page.locator(".assistant").last).to_contain_text("không gợi ý thuốc")
            page.reload(wait_until="networkidle")
            expect(page.locator(".assistant").last).to_contain_text("không gợi ý thuốc")
            shot("result")
            page.get_by_label("Tin nhắn").fill("Mình đang bị sưng quanh mắt và sốt")
            click("Gửi")
            expect(page.get_by_role("button", name="Xác nhận lựa chọn")).to_be_visible()
            page.reload(wait_until="networkidle")
            expect(page.locator(".options input:checked")).to_have_count(2)
            click("Xác nhận lựa chọn")
            expect(page.locator(".warning")).to_be_visible()
            expect(page.get_by_label("Tin nhắn")).to_have_count(0)

    # 4. Màn Theo dõi 80/20 (đang ở viewport 320px để kiểm chứng responsive không tràn ngang).
    page.get_by_role("link", name="Theo dõi").click()
    expect(page.locator(".vh-status")).to_have_text("Chưa đủ thời gian đánh giá")
    expect(page.locator(".vh-golden")).to_be_visible()
    expect(page.locator(".face-heatmap.is-delta svg")).to_be_visible()
    assert page.locator(".vh-visits").evaluate(
        "el => el.children[1].getBoundingClientRect().left < el.getBoundingClientRect().right"
    )
    shot("history_mobile_320")

    # Kiểm chứng BeforeAfterSlider (Kéo rèm <-> Song song & điều khiển bàn phím role="slider").
    slider = page.get_by_role("slider")
    expect(slider).to_be_visible()
    expect(slider).to_have_attribute("aria-valuenow", "50")
    slider.focus()
    page.keyboard.press("ArrowRight")
    expect(slider).to_have_attribute("aria-valuenow", "55")
    click("Song song")
    expect(page.locator(".vh-photos")).to_be_visible()
    expect(page.get_by_role("slider")).to_have_count(0)
    click("Kéo rèm")
    expect(page.get_by_role("slider")).to_be_visible()

    # Kiểm chứng chuyển mốc So với Lần đầu <-> So với Lần liền trước (có 3 lần chụp).
    compare_switch = page.get_by_role("group", name="Chọn mốc so sánh")
    expect(compare_switch).to_be_visible()
    click("So với Lần liền trước")
    expect(page.get_by_role("heading", name="So với lần liền trước")).to_be_visible()
    click("So với Lần đầu")
    expect(page.get_by_role("heading", name="So với lần đầu")).to_be_visible()

    # Kiểm chứng cập nhật ngày bắt đầu điều trị.
    start = page.get_by_label("Ngày bắt đầu điều trị")
    expect(start).to_have_value("2020-01-01")
    start.fill("2020-01-02")
    click("Lưu thay đổi")
    expect(page.get_by_text("Đã lưu thông tin điều trị.")).to_be_visible()
    page.reload(wait_until="networkidle")
    expect(start).to_have_value("2020-01-02")

    # Kiểm chứng thẻ Bước tiếp theo gợi ý & Quick Prompt nối sang Chat điền sẵn câu hỏi.
    guidance_card = page.get_by_role("region", name="Bước tiếp theo gợi ý")
    expect(guidance_card).to_be_visible()
    first_prompt_btn = guidance_card.locator(".vh-prompt-btn").first
    expect(first_prompt_btn).to_be_visible()
    prompt_text = first_prompt_btn.inner_text().strip()
    first_prompt_btn.click()
    expect(page.get_by_label("Tin nhắn")).to_have_value(prompt_text)
    expect(page.get_by_role("button", name="Gửi")).to_be_enabled()
    page.get_by_role("link", name="Theo dõi").click()
    expect(page.locator(".vh-status")).to_have_text("Chưa đủ thời gian đánh giá")

    # Kiểm chứng báo cáo Doctor-Ready /api/report (banner demo, 4 thẻ, biểu đồ SVG, 0 404).
    with page.expect_popup() as popup:
        page.get_by_role("link", name="Báo cáo tổng hợp").click()
    report_page = popup.value
    report_page.wait_for_load_state("networkidle")
    expect(report_page.locator(".demo-banner")).to_be_visible()
    expect(report_page.locator(".summary-card")).to_have_count(4)
    expect(report_page.locator(".chart-box svg")).to_be_visible()
    expect(report_page.locator("tr")).to_have_count(4)
    expect(report_page.get_by_text("Cảnh báo từ hội thoại")).to_be_visible()
    expect(report_page.get_by_text("Nhận định gần nhất từ hội thoại")).to_be_visible()
    report_page.close()

    # Kiểm chứng mã khôi phục lịch sử.
    click("Trợ giúp")
    click("Mã khôi phục lịch sử")
    page.get_by_role("button", name="Tạo mã mới").press("Enter")
    generated = page.locator(".recovery code")
    expect(generated).to_be_focused()
    code = generated.inner_text()
    assert len(code) == 32
    assert generated.evaluate("el => getSelection().toString() === el.textContent")
    assert page.get_by_role("dialog").evaluate("el => el.scrollWidth <= el.clientWidth")
    page.keyboard.press("Escape")
    expect(page.get_by_role("button", name="Trợ giúp")).to_be_focused()
    expect(generated).to_have_count(0)
    page.context.clear_cookies()
    page.reload(wait_until="networkidle")
    expect(page.get_by_text("Chưa có lần chụp nào")).to_be_visible()
    click("Trợ giúp")
    click("Mã khôi phục lịch sử")
    page.get_by_label("Nhập mã khôi phục").fill(code)
    click("Khôi phục lịch sử")
    expect(page.locator(".vh-visits button")).to_have_count(3)

    # Kiểm chứng khung Nhắc chụp gợi ý theo y văn (14/28 ngày, AAD 2024 / NICE NG198) và .ics.
    click("Nhắc chụp")
    cadence_box = page.locator(".vh-cadence-box")
    expect(cadence_box).to_be_visible()
    expect(cadence_box).to_contain_text("AAD 2024")
    expect(cadence_box).to_contain_text("NICE NG198")
    cadence_text = cadence_box.inner_text()
    assert "14 ngày" in cadence_text or "28 ngày" in cadence_text
    cadence_box.get_by_role("button").click()
    expect(page.get_by_role("status")).to_contain_text("Đã áp dụng lịch gợi ý")

    reminder = page.locator('input[name="date"]')
    reminder.fill("2020-01-01T12:00")
    click("Nhắc trong ứng dụng")
    expect(page.get_by_role("status")).to_contain_text("tương lai")
    reminder.fill("2099-01-01T12:00")
    click("Nhắc trong ứng dụng")
    expect(page.get_by_role("status")).to_contain_text("Bạn sẽ thấy lời nhắc")
    with page.expect_download() as download:
        click("Tải lịch nhắc")
    assert download.value.suggested_filename.endswith(".ics")
    shot("history")

    # Kiểm chứng xóa 1 lần chụp và xóa toàn bộ dữ liệu.
    click("Xóa lần chụp")
    click("Hủy")
    expect(page.locator(".vh-visits button")).to_have_count(3)
    click("Xóa lần chụp")
    click("Xác nhận xóa")
    expect(page.locator(".vh-visits button")).to_have_count(2)
    page.reload(wait_until="networkidle")
    click("Nhắc chụp")
    expect(reminder).to_have_value("2099-01-01T12:00")
    click("Hủy lời nhắc trong ứng dụng")
    expect(page.get_by_role("status")).to_contain_text("Đã hủy")
    click("Nhắc trong ứng dụng")
    click("Xóa toàn bộ dữ liệu")
    with page.expect_response("**/api/session"):
        click("Xác nhận xóa")
    expect(page.get_by_text("Chưa có lần chụp nào")).to_be_visible()
    assert page.evaluate("localStorage.getItem('remindAt')") is None
    assert not errors, f"Phát hiện lỗi console/pageerror/404: {errors}"


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel=os.getenv("BROWSER_CHANNEL", "chrome") or None,
            headless=True,
            args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
        )
        page = browser.new_page(viewport={"width": 1366, "height": 900})
        try:
            run(page)
            print("Web flow OK")
        finally:
            # Only this fresh, isolated context owns the test session.
            try:
                page.request.delete(URL + "/api/users/me")
            finally:
                browser.close()
