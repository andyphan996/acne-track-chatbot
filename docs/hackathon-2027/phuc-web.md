# Phân công chi tiết — PHÚC (Điều phối & Toàn bộ Web / Backend / Embed / B2B)

- **Nhánh Git:** `phuc/hackathon-web`
- **Ưu tiên:** Làm sớm nhất (Chặng 1 → Chặng 3) để tranh thủ gói AI và mở khung JSON cho Khoa làm song song.
- **Ranh giới tệp sở hữu:**
  - `backend/config.py`, `backend/db.py`, `backend/access.py`, `backend/app.py`, `backend/Dockerfile`
  - Tạo mới: `backend/vetting.py`, `backend/product_ocr.py`, `backend/products.py`, `backend/partners.py`, `backend/quota.py`
  - Tạo khung danh mục: `backend/catalog/inci_rules.json`, `backend/catalog/partners.json`, `backend/catalog/products.json`
  - `frontend/main.jsx`, `frontend/Capture.jsx`, `frontend/Chat.jsx`, `frontend/ResultDashboard.jsx`
  - Tạo mới: `frontend/ProductShield.jsx`, `frontend/CareRecommendations.jsx`, `frontend/VettingBadge.jsx`, `frontend/EmbedWidget.jsx`, `frontend/PartnerDemo.jsx`, `frontend/PartnerPortal.jsx`, `frontend/ecosystem.css`
  - Kiểm thử: `tests/backend/test_hackathon_v2.py`, `frontend/ecosystem.test.jsx`
- **KHÔNG sửa:** `dialogue/safety.py`, `dialogue/redflags.py`, `vision/service.py`, `vision/m3/*`, `tracking/*`.

---

## Danh sách Đầu việc (`PH-H1` → `PH-H7`)

### `PH-H1` — Cơ sở dữ liệu, Cấu hình & Khung Catalog Minh họa
1. **`backend/config.py`:** Thêm `FREE_SCANS_PER_WEEK = int(os.getenv("ACNE_FREE_SCANS_PER_WEEK", "3"))`, `DEMO_CONTROLS = MODE == "demo" or os.getenv("ACNE_DEMO_CONTROLS", "0") == "1"`, `CATALOG_DIR = Path(__file__).resolve().parent / "catalog"`, `TESSERACT_CMD = os.getenv("TESSERACT_CMD", "tesseract")`.
2. **`backend/db.py`:** Di trú bổ sung an toàn (`CREATE TABLE IF NOT EXISTS`, không đụng 4 bảng cũ `users`, `sessions`, `recovery`, `scans`):
   - `quota_grants(id, user_id, code, extra_scans, created, expires)`
   - `partner_products(id, partner_id, payload, vetting, status, created)`
   - `bookings(id, partner_id, user_id, source, scan_id, patient_name, contact, service, slot, note, ai_summary, status, created)`
   - `product_checks(id, user_id, scan_id, product_name, source, extracted_text, vetting, compatibility, created)`
3. **`backend/catalog/`:** Tạo 3 tệp JSON nền (đúng schema ở [README.md](README.md#4-hợp-đồng-json-dùng-chung-giữa-4-thành-viên)):
   - `inci_rules.json`: khung luật chất cấm/corticoid, Malassezia, kích ứng, dịu nhẹ, quảng cáo lang băm (để Khoa mở rộng ở `KH-H1`).
   - `partners.json`: 2 đối tác minh họa (`pk-minh-khang` — Phòng khám Da liễu Minh Khang; `duoc-my-pham-lanh-da` — Dược mỹ phẩm Lành Da) đều gắn `"demo": true`, kèm `partner_key` demo, `sponsor_code` (`MINHKHANG-DEMO`, `LANHDA-DEMO`), dịch vụ và khung giờ mẫu.
   - `products.json`: ~10 sản phẩm OTC minh họa (sữa rửa mặt, sữa tắm dịu nhẹ cho mụn thân/lưng, dưỡng ẩm không bít tắc, chống nắng không nhân mụn, gel chấm dịu nhẹ) + 3 bộ mẫu thử cho màn Soi sản phẩm, tất cả gắn `"demo": true`.
- **DoD:** Mở DB cũ vẫn nâng cấp mượt; toàn bộ `pytest tests/backend` hiện có pass 100%.

### `PH-H2` — Động cơ Kiểm duyệt 4 Trụ cột chống "Lang băm" (`backend/vetting.py`)
Xây hàm `evaluate_product(payload: dict, rules: dict) -> dict` chấm thang **0–100**:
1. **Thành phần nguyên liệu INCI (40 đ):** Chuẩn hóa không dấu + lowercase; phát hiện chất trong `hard_fail_ingredients` (corticoid ẩn, thủy ngân, hydroquinone tự ý) → **0 đ + Hard-Fail (`tu_choi`)**; phát hiện chất bít tắc/nuôi nấm/kích ứng → trừ điểm & ghi rõ lý do; có hoạt chất dịu nhẹ có lợi → cộng điểm.
2. **Sản xuất & Nguồn gốc (20 đ):** Có số công bố mỹ phẩm Cục QLD/Sở Y tế, tên nhà sản xuất rõ ràng, tiêu chuẩn CGMP/ISO 22716.
3. **Bao bì & Nhãn phụ (20 đ):** Đủ bảng thành phần INCI, hạn dùng & số lô, nhãn phụ tiếng Việt rõ đơn vị chịu trách nhiệm, bao bì niêm phong kín.
4. **Trung thực mô tả & Chống quảng cáo "Lang băm" (20 đ):** Quét `quackery_claims_hard_fail` (*thuốc rượu, kem trộn, bong da cấp tốc*) → **Hard-Fail (`tu_choi`)**; quét `quackery_claims_warn` (*trị dứt điểm 100%, trắng cấp tốc 3 ngày, hết mụn vĩnh viễn, không cần bác sĩ*) → trừ mạnh điểm & gắn cờ cảnh báo (≥ 2 câu vi phạm → Hard-Fail).
- **Ngưỡng kết luận:** `dat` (`>= 80` và không Hard-Fail), `canh_bao` (`50–79` và không Hard-Fail), `tu_choi` (`< 50` hoặc có Hard-Fail).
- **DoD:** Unit test xác minh cả 3 trạng thái `dat` / `canh_bao` / `tu_choi` với lý do tiếng Việt rõ ràng.

### `PH-H3` — Soi Ảnh Sản phẩm / Ảnh Chụp Màn hình & Lá chắn Kem Trộn
1. **`backend/product_ocr.py`:**
   - Nhận ảnh upload (bao bì, mặt sau INCI, ảnh chụp màn hình Shopee/TikTok/Facebook; giới hạn kích thước qua `Limits`).
   - Tiền xử lý OpenCV: phóng cạnh dài tối thiểu 1200 px nếu nhỏ, grayscale, CLAHE cân bằng tương phản cục bộ, unsharp mask.
   - Chạy subprocess `tesseract stdin stdout -l vie+eng --psm 6` (timeout 10s, **0 MB RAM nền**). Nếu thiếu binary `tesseract` trên máy dev local → trả `ocr_available: false` kèm hướng dẫn mượt để dùng ô nhập chữ hoặc 3 mẫu demo.
2. **`backend/products.py` (phần tương thích da):**
   - Hàm `analyze_product_for_user(payload, latest_scan)` kết hợp kết quả `vetting.evaluate_product` + đối chiếu với lần chụp da gần nhất của người dùng (`severity`, `acne_type_probs`, `counts_by_type`, `facts`, `red_flag`, và trường tùy chọn `skin_barrier_alert` từ Khang nếu có):
     - Ca nặng / cờ đỏ / `kem_tron` / `isotretinoin` / `thai_bu` → cảnh báo **không tự ý thử sản phẩm mới**, khuyên mang sản phẩm đi khám bác sĩ.
     - Nghi `mun_nam` mà sản phẩm chứa chất thuộc `malassezia_triggers` → cảnh báo **Không phù hợp với nền da nghi mụn nấm**.
     - Nền mụn viêm / da nhạy cảm mà sản phẩm chứa `irritants_on_inflamed` → cảnh báo **Dễ kích ứng**.
     - Nếu kết quả là `tu_choi` hoặc `khong_phu_hop` → tự động trả thêm 2–3 sản phẩm đối tác minh họa đã đạt duyệt (`>= 80 đ`) phù hợp hơn + thẻ đặt lịch bác sĩ.
3. **`frontend/ProductShield.jsx` (tab `#shield` — Miễn phí không giới hạn):**
   - Cho phép tải ảnh sản phẩm / ảnh chụp màn hình, chọn 1 trong 3 mẫu thử nhanh, hoặc dán chữ.
   - Hiển thị lại văn bản OCR trong ô chỉnh sửa trước/cùng khi bấm **"Đánh giá an toàn & độ hợp da"**.
   - Hiển thị Thẻ điểm 4 trụ cột + Khối Đánh giá tương thích với lần chụp da gần nhất + Sản phẩm thay thế an toàn.
- **DoD:** Chạy mượt kể cả khi máy không có Tesseract (nhờ fallback sửa chữ + 3 mẫu demo); `#shield` không bị trừ lượt quota B2C.

### `PH-H4` — Gợi ý Sản phẩm & Phòng khám 2 Lớp An toàn
1. **`backend/products.py` + `GET /api/scans/{sid}/recommendations`:**
   - Đọc kết quả `vision` + `dialogue` (read-only).
   - **Cổng Khóa An toàn:** Nếu `red_flag == True`, `severity in ("nang", "rat_nang")`, `facts.kem_tron == "co"`, `facts.isotretinoin == "co"`, cảnh báo `thai_bu`/`duoi_13`/`sot`/`sung_lan`/`not_sung_dau`, hoặc nhóm hàng đầu không phải mụn trứng cá (*mụn nấm, viêm nang lông, rosacea, mụn cóc, mụn thịt*) → trả `locked: true`, `lock_reason`, ẩn danh sách mỹ phẩm trị mụn và ưu tiên danh sách Phòng khám Da liễu uy tín + nút Đặt lịch.
   - Nếu `locked: false` (`nhe` / `trung_binh` an toàn) → lọc sản phẩm OTC đã đạt kiểm duyệt khớp tổn thương & vị trí (kể cả sữa tắm dịu nhẹ nếu người dùng nhắc mụn lưng/ngực) + mục **"Hoạt chất tham khảo để hỏi bác sĩ/dược sĩ"** (tuyệt đối không kê đơn hay ghi liều).
   - Nếu `vision.post_acne_breakdown` (từ Thọ) có mặt → hiển thị thêm định hướng chăm sóc khác nhau giữa thâm đỏ (PIE) và thâm nâu (PIH).
2. **`frontend/CareRecommendations.jsx` + `frontend/VettingBadge.jsx`:** Tích hợp vào `Chat.jsx`, có hộp thoại xem chi tiết 4 trụ cột của từng sản phẩm và modal đặt lịch khám 1 chạm.
- **DoD:** Test tự động xác minh bật cờ đỏ lập tức khóa gợi ý mỹ phẩm và đẩy nút đặt lịch lên đầu.

### `PH-H5` — Widget Nhúng (`/embed`), Sandbox Đối tác (`/partner-demo`), Đặt lịch & Cổng B2B (`/partner`)
1. **Bảo mật cô lập (`backend/app.py` + `backend/access.py`):**
   - Giữ nguyên `X-Frame-Options: DENY` và `frame-ancestors 'none'` trên `/`.
   - Riêng tuyến `/embed`: bỏ `X-Frame-Options`, đặt `frame-ancestors 'self' <allowed_origins>` theo đối tác.
   - Cấp token `X-Embed-Session` ký HMAC qua `POST /api/embed/session` (lưu `sessionStorage` trong iframe) để không bị Safari/Chrome chặn third-party cookie `SameSite=Strict`.
   - Thêm tuyến SPA cho `/embed`, `/partner-demo`, `/partner` trả `frontend/dist/index.html`.
2. **Backend (`backend/partners.py`):**
   - `GET /api/partners`, `GET /api/embed/config`, `POST /api/embed/session`
   - `POST /api/bookings` (tạo lịch hẹn từ `/embed` hoặc `#chat`; nếu tick đồng ý đính kèm *Phiếu tóm tắt AI* thì lưu bản tóm tắt chỉ số + cảnh báo ẩn danh, không gửi ảnh gốc ngoài ý muốn)
   - `GET /api/partner/{pid}/bookings`, `PATCH /api/partner/{pid}/bookings/{bid}` (đổi trạng thái `moi` → `da_xac_nhan` → `hoan_tat`, xác thực `X-Partner-Key`)
   - `GET /api/partner/{pid}/products`, `POST /api/partner/{pid}/products/vet` (chấm 4 trụ cột live & lưu SQLite), `GET /api/partner/{pid}/stats`
3. **Frontend:**
   - `EmbedWidget.jsx` (`/embed?partner=<slug>`): gọn nhẹ trong iframe, chụp/dùng ảnh mẫu → xem định hướng & SP đối tác → đặt lịch ngay.
   - `PartnerDemo.jsx` (`/partner-demo`): giả lập website phòng khám/nhà thuốc nhúng sống `<iframe src="/embed?partner=..." allow="camera">` có nút chuyển giữa 2 đối tác demo.
   - `PartnerPortal.jsx` (`/partner`): chuyển nhanh đối tác minh họa, 4 tab (Lịch hẹn & Phiếu AI, Nộp & Kiểm duyệt SP 4 trụ cột live có 2 nút điền mẫu *"SP chuẩn"* vs *"SP kem trộn/lang băm"*, Copy mã nhúng `<iframe>`, Tổng quan & mã tài trợ).
- **DoD:** Đặt lịch trong iframe ở `/partner-demo` → mở `/partner` thấy lịch hẹn + Phiếu AI ngay lập tức.

### `PH-H6` — Giới hạn Lượt Miễn phí B2C (`backend/quota.py`)
- B2C giới hạn `3` lượt `POST /api/scans` / 7 ngày trượt (tính trên `uid`).
- Miễn trừ 100%: `#shield` (Soi ảnh SP & Lá chắn Kem Trộn), trò chuyện, xem lịch sử, xuất PDF, và lượt scan từ widget `/embed` (tính vào hạn mức demo đối tác).
- API: `GET /api/quota`, `POST /api/quota/redeem` (mã `MINHKHANG-DEMO` / `LANHDA-DEMO` cộng `+5` lượt), `POST /api/quota/demo-reset` (chỉ bật khi `DEMO_CONTROLS=True`).
- UI: Thanh báo lượt gọn trên `main.jsx`/`Capture.jsx` + hộp thoại nhập mã đối tác khi hết lượt.
- **DoD:** Hết 3 lượt thì `POST /api/scans` trả lỗi có mã rõ ràng (`402`), nhập mã `MINHKHANG-DEMO` mở khóa tiếp ngay.

### `PH-H7` — Docker, Kiểm thử & Tích hợp cuối
- Cập nhật `backend/Dockerfile`: thêm `tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng` và `COPY backend/catalog/*.json ./backend/catalog/`.
- Viết `tests/backend/test_hackathon_v2.py` + `frontend/ecosystem.test.jsx`.
- Merge lần lượt PR của Khoa → Thọ → Khang và kiểm tra xanh toàn bộ CI + Playwright + Docker.

---

## Lệnh tự kiểm thử trước khi mở PR (PowerShell)

```powershell
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe scripts\lint_repo.py
.venv\Scripts\python.exe -m pytest -rs
.venv\Scripts\python.exe -m pytest dialogue\tests
npm.cmd run format:check --prefix frontend
npm.cmd test --prefix frontend
npm.cmd run build --prefix frontend
docker compose config --quiet
```

> **Lưu ý cho AI Agent (nếu dùng trợ lý AI code phần này):** Đọc trước `AGENTS.md` và các skill trong `.agents/skills/` (`fastapi-templates`, `react-best-practices`, `frontend-design`, `python-testing-patterns`, `webapp-testing`). Không chạm `dialogue/safety.py`, `vision/service.py`, `tracking/*`. Giữ tất cả chữ người dùng nhìn thấy bằng tiếng Việt và gắn rõ nhãn Demo cho mọi đối tác/sản phẩm minh họa.
