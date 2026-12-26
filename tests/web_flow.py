"""Headless smoke test against a running local demo. Uses a fresh browser context."""

import io
import os
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = os.getenv("ACNE_TEST_URL", "http://127.0.0.1:8000")


def run(page):
    expect.set_options(timeout=25000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(URL, wait_until="networkidle")
    page.set_default_timeout(20000)
    expect(page.get_by_role("button", name="Bản demo")).to_be_visible()

    def click(name):
        page.get_by_role("button", name=name, exact=True).click()

    def shot(name):
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if os.getenv("ACNE_SCREENSHOTS"):
            page.screenshot(path=ROOT / ".web-data" / f"{name}.png", full_page=True)

    shot("desktop")
    click("Mở camera")
    expect(page.locator("video")).not_to_have_js_property("videoWidth", 0)
    click("Chụp ngay")
    expect(page.get_by_text("Cần chụp lại ảnh")).to_be_visible()
    click("Chọn ảnh khác")
    for index in range(2):
        if index:
            page.set_viewport_size({"width": 320, "height": 844})
            page.get_by_role("link", name="Chụp ảnh").click()
            page.locator("input[type=file]").set_input_files(ROOT / "frontend/public/guide.png")
        else:
            page.locator("input[type=file]").set_input_files(
                {"name": "mau.HEIC", "mimeType": "image/heic", "buffer": b"fixture"}
            )
            expect(page.get_by_role("alert")).to_contain_text("JPEG")
            click("Dùng ảnh mẫu")
        expect(page.get_by_text("Ảnh đạt yêu cầu")).to_be_visible()
        if not index:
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
        if index:
            page.get_by_role("checkbox", name="Tôi đang điều trị").check()
            expect(page.get_by_role("button", name="Lưu và trò chuyện")).to_be_disabled()
            page.get_by_label("Ngày bắt đầu điều trị").fill("2020-01-01")
        shot(f"quality{index}")
        click("Lưu và trò chuyện")
        expect(page.get_by_text("Không có dấu hiệu nào")).to_be_visible()
        expect(page.locator(".scan-photo rect").first).to_be_visible()
        expect(page.locator('[aria-live="polite"] :is(input, button, form)')).to_have_count(0)
        click("Phóng to ảnh đã lưu")
        expect(page.locator(".photo-dialog rect").first).to_be_visible()
        click("Đóng ảnh")
        click("Ẩn đánh dấu")
        expect(page.locator(".scan-photo rect")).to_have_count(0)
        click("Hiện đánh dấu")
        shot(f"chat{index}")
        if index:
            page.get_by_role("checkbox").first.check()
            click("Xác nhận lựa chọn")
            expect(page.locator(".warning")).to_be_visible()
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
    page.get_by_role("link", name="Theo dõi").click()
    expect(page.locator(".vh-status")).to_have_text("Chưa đủ thời gian đánh giá")
    assert page.locator(".vh-visits").evaluate(
        "el => el.children[1].getBoundingClientRect().left < el.getBoundingClientRect().right"
    )
    start = page.get_by_label("Ngày bắt đầu điều trị")
    expect(start).to_have_value("2020-01-01")
    start.fill("2020-01-02")
    click("Lưu thay đổi")
    expect(page.get_by_text("Đã lưu thông tin điều trị.")).to_be_visible()
    page.reload(wait_until="networkidle")
    expect(start).to_have_value("2020-01-02")
    with page.expect_popup() as popup:
        page.get_by_role("link", name="Báo cáo tổng hợp").click()
    expect(popup.value.locator("tr")).to_have_count(3)
    expect(popup.value.get_by_text("Cảnh báo từ hội thoại")).to_be_visible()
    popup.value.close()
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
    expect(page.locator(".vh-visits button")).to_have_count(2)
    click("Nhắc chụp")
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
    click("Xóa lần chụp")
    click("Hủy")
    expect(page.locator(".vh-visits button")).to_have_count(2)
    click("Xóa lần chụp")
    click("Xác nhận xóa")
    expect(page.locator(".vh-visits button")).to_have_count(1)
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
    assert not errors, errors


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
