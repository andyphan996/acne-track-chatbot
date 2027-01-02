# Kế hoạch & Phân công AcneTrack v2 — Nhóm Hackathon (02/01/2027)

> **Tài liệu điều phối chính thức cho 4 thành viên: Phúc · Khoa · Thọ · Khang.**
> Mỗi thành viên mở trực tiếp tệp công việc riêng của mình ở bảng dưới để xem danh sách đầu việc, phạm vi tệp được chạm, hợp đồng JSON và lệnh tự kiểm thử trước khi mở Pull Request.

## 1. Bảng phân công nhanh (Bấm vào tên để xem chi tiết)

| Thành viên | Nhánh Git riêng | Mã công việc | Trọng tâm phụ trách | Tài liệu chi tiết |
|---|---|---|---|---|
| **Phúc** *(Điều phối + Web)* | `phuc/hackathon-web` | `PH-H1` → `PH-H7` | Toàn bộ Web & Backend mới: Kiểm duyệt 4 trụ cột, Soi ảnh/chụp màn hình SP & Lá chắn Kem Trộn (OCR 0 MB RAM nền), Gợi ý 2 lớp an toàn, Widget `/embed` + `/partner-demo` + Đặt lịch + Cổng Đối tác `/partner`, Quota 3 lượt/tuần, Docker & Tích hợp cuối | [phuc-web.md](phuc-web.md) |
| **Khoa** *(NLP / Safety / Data)* | `khoa/inci-vetting-rag` | `KH-H1` → `KH-H4` | Bộ luật chất cấm INCI (Cục QLD VN), quy tắc *Malassezia-safe*, bộ lọc quảng cáo "lang băm", nội dung 10 SP mẫu & 5 ca test soi SP, 15–20 đoạn RAG cai kem trộn/đọc thành phần, 20 test bẫy an toàn mới | [khoa-inci-rag.md](khoa-inci-rag.md) |
| **Thọ** *(Vision M1 / M2)* | `tho/pie-pih-robustness` | `TH-H1` → `TH-H4` | Tách vết thâm `dom_tham` thành **PIE (thâm đỏ)** vs **PIH (thâm nâu)** bằng CIE-Lab (không phá ONNX), benchmark độ bền sáng tông da Việt (Fitzpatrick III–V), thí nghiệm cảnh báo sẹo, đặc tả Active Learning B2B thay ACNE04 | [tho-vision-m1-m2.md](tho-vision-m1-m2.md) |
| **Khang** *(Vision M3 / Tracking)* | `khang/barrier-tracking-quality` | `KG-H1` → `KG-H4` | Chỉ số đỏ nền lan tỏa / cờ thị giác nghi kích ứng–corticoid (`tracking/redness.py`), độ đồng nhất ánh sáng khi so sánh Trước/Sau (`tracking/compare.py`), test M3 chặn tải nhầm ảnh sản phẩm vào màn chụp mặt, đặc tả Nhịp 2 | [khang-m3-tracking.md](khang-m3-tracking.md) |

---

## 2. Mục tiêu sản phẩm & Điểm khác biệt so với `https://acne-track.com/`

Nâng cấp **AcneTrack** trên **1 codebase thống nhất (modular monolith)** phục vụ 2 cổng tách biệt:
1. **Cổng B2C Tham khảo & Đóng góp Xã hội (`/`):** Chụp 3 góc eKYC, trò chuyện chuẩn y khoa, theo dõi tiến triển (**miễn phí 3 lượt phân tích ảnh da/tuần**), cùng tab **`Soi sản phẩm` (`#shield`) — Lá chắn chống Kem Trộn miễn phí không giới hạn**.
2. **Cổng B2B Đối tác & Widget Nhúng (`/embed`, `/partner-demo`, `/partner`):** Nhúng trực tiếp lên website phòng khám da liễu / nhà thuốc (dùng dữ liệu đối tác giả lập gắn nhãn `Đối tác minh họa (Demo)`), đặt lịch khám/tư vấn đính kèm *Phiếu tóm tắt AI*, và cổng nộp kiểm duyệt sản phẩm 4 trụ cột chống "lang băm".

| Tiêu chí | `acne-track.com` (Bsr Labs) | AcneTrack VN v2 |
|---|---|---|
| **Nền tảng & mô hình** | App iOS/Android cài đặt, thu phí thuê bao B2C | **Web di động không cần cài app** + **Widget nhúng B2B (`/embed`)** chạy trực tiếp trên web phòng khám/nhà thuốc |
| **Chụp ảnh đầu vào** | 1 ảnh selfie đơn lẻ | **3 góc eKYC (chính diện + 2 má)**, xác thực cùng khuôn mặt (MediaPipe + SFace), khử đếm trùng theo vùng |
| **Chẩn đoán phân biệt** | Coi mọi tổn thương như mụn trứng cá thông thường | **8 nhóm bệnh** (*trứng cá, mụn nấm, viêm nang lông, rosacea...*) + **Conformal 90%** + hỏi chủ động Information Gain |
| **Tách vết thâm sau mụn** | Đếm chung chung | Tách **Thâm đỏ (PIE)** vs **Thâm nâu (PIH)** (`post_acne_breakdown`) + **Độ đồng nhất ánh sáng Trước/Sau** (`lighting_consistency`) |
| **Gợi ý sản phẩm & An toàn** | Routine chung chung, chưa khóa theo cờ đỏ lâm sàng | **2 lớp an toàn**: tự động **khóa mỹ phẩm trị mụn & đẩy đặt lịch bác sĩ** khi ca nặng / cờ đỏ / nghi nấm hoặc kem trộn; mọi SP phải qua **Thẻ điểm Kiểm duyệt 4 trụ cột (0–100)** |
| **Soi ảnh sản phẩm & Xã hội** | Không có | **Tải ảnh bao bì hoặc ảnh chụp màn hình Shopee/TikTok** → OCR cục bộ 0 MB RAM nền → cảnh báo kem trộn/corticoid/quảng cáo "lang băm" + **đối chiếu tương thích với làn da vừa chụp** (miễn phí 100%) |

---

## 3. Kiến trúc tổng thể & Quy tắc Chống Xung đột

```mermaid
flowchart LR
  subgraph B2C["Cổng B2C (/) — X-Frame-Options: DENY"]
    U1["#capture: Chụp 3 góc eKYC\n(Quota: 3 lượt/tuần)"]
    U2["#chat: Kết quả + Hội thoại\n+ Gợi ý SP 2 lớp an toàn"]
    U3["#history: Theo dõi + PDF"]
    U4["#shield: Soi ảnh SP &\nLá chắn Kem Trộn (Miễn phí 100%)"]
  end

  subgraph EMBED["Widget Nhúng (/embed) & Sandbox (/partner-demo)"]
    E1["Website Đối tác Mẫu (/partner-demo)"]
    E2["iframe /embed?partner=...\n(CSP frame-ancestors + X-Embed-Session)"]
    E3["Đặt lịch khám / tư vấn\n(Tùy chọn đính kèm Phiếu AI)"]
    E1 --> E2 --> E3
  end

  subgraph B2B["Cổng Đối tác B2B (/partner — Demo)"]
    P1["Lịch hẹn & Phiếu AI đính kèm"]
    P2["Nộp & Kiểm duyệt SP 4 trụ cột Live"]
    P3["Copy mã nhúng <iframe> & Mã tài trợ"]
  end

  subgraph CORE["Lõi AI & Nghiệp vụ Backend"]
    AI["Vision (Thọ/Khang) + Dialogue (Khoa)\n+ Tracking (Khang) — Read-only"]
    WEB["vetting.py · product_ocr.py · products.py\npartners.py · quota.py (Phúc)"]
    DB[("SQLite WAL")]
  end

  U1 --> WEB --> AI
  U2 --> WEB
  U4 --> WEB
  E2 --> WEB
  E3 --> DB
  P1 <--> DB
  P2 --> WEB --> DB
```

### 6 Quy tắc Bắt buộc để KHÔNG vỡ dự án
1. **Không sửa trực tiếp trên `main`:** Mỗi người tạo đúng nhánh riêng của mình rồi mở Pull Request.
2. **Không sửa vào tệp ngoài ranh giới của mình:** Chỉ chạm các tệp liệt kê trong file phân công riêng.
3. **Mọi đầu ra mới từ Model là trường tùy chọn (additive optional fields):** Nếu một nhánh AI chưa kịp merge trước giờ demo, Web vẫn chạy xanh 100%; merge vào là giao diện tự động hiển thị thêm.
4. **Không phá chốt chặn an toàn & hợp đồng cũ:**
   - Tuyệt đối không nới lỏng `dialogue/safety.py` (cấm kê đơn thuốc/liều dùng trong chatbot).
   - Không đổi các mã gốc trong `dialogue/redflags.py` (đã khóa với hợp đồng Reader).
   - Không đổi tên trường cũ trong `vision/service.py` hay `tracking/compare.py`.
   - Không ghi đè trọng số `models/*.onnx` đang chạy ổn bằng bản chưa đạt parity ONNX + `pytest -rs`.
5. **Giữ trần RAM Docker ≤ 3.5 GiB:** Không cài thêm thư viện OCR/LLM nặng (PaddleOCR, EasyOCR, mô hình PyTorch mới) vào `backend/requirements.txt`.
6. **Minh bạch dữ liệu Demo & Quyền riêng tư (`AGENTS.md`):** Mọi đối tác & sản phẩm demo gắn rõ nhãn `Đối tác minh họa (Demo)` / `Sản phẩm minh họa (Demo)`. Không commit ảnh người thật, file `.sqlite3`, hoặc trọng số `.onnx`/`.gguf`/`.pt` lên GitHub.

---

## 4. Hợp đồng JSON Dùng chung giữa 4 Thành viên

### 4.1. Hợp đồng `backend/catalog/inci_rules.json` (Phúc tạo khung, Khoa chuẩn hóa nội dung)

```json
{
  "version": "1.0",
  "hard_fail_ingredients": [
    {
      "id": "clobetasol",
      "patterns": ["clobetasol", "clobetasol propionate"],
      "group": "corticoid",
      "reason": "Corticoid nhóm rất mạnh, cấm dùng trong mỹ phẩm không kê đơn.",
      "source": "Cục Quản lý Dược - Bộ Y tế"
    }
  ],
  "malassezia_triggers": [
    {
      "id": "isopropyl_myristate",
      "patterns": ["isopropyl myristate"],
      "reason": "Este axit béo dễ nuôi nấm Malassezia và gây bít tắc lỗ chân lông."
    }
  ],
  "irritants_on_inflamed": [
    {
      "id": "alcohol_denat",
      "patterns": ["alcohol denat", "sd alcohol", "con kho"],
      "reason": "Có thể làm khô rát hàng rào da khi đang mụn viêm hoặc đang dùng isotretinoin."
    }
  ],
  "beneficial_gentle": [
    {
      "id": "niacinamide",
      "patterns": ["niacinamide", "vitamin b3"],
      "label": "Hỗ trợ phục hồi hàng rào da, điều tiết bã nhờn"
    }
  ],
  "quackery_claims_hard_fail": [
    {
      "id": "ruou_thuoc",
      "patterns": ["thuoc ruou", "ruou thuoc", "kem tron", "bong da cap toc"],
      "reason": "Dấu hiệu sản phẩm bào mòn/kem trộn nguy cơ cao, không đạt chuẩn an toàn."
    }
  ],
  "quackery_claims_warn": [
    {
      "id": "cam_ket_100",
      "patterns": [
        "tri dut diem 100%",
        "het mun vinh vien",
        "trang bat tong sau 3 ngay",
        "khong can di bac si"
      ],
      "reason": "Ngôn từ quảng cáo thổi phồng sai quy chuẩn mỹ phẩm."
    }
  ]
}
```

### 4.2. Trường tùy chọn bổ sung từ Thọ (`vision/service.py`) và Khang (`tracking/`)

- **Từ Thọ (`vision/service.py` — thêm vào kết quả `predict()`):**
  ```json
  {
    "post_acne_breakdown": {
      "pie_red": 4,
      "pih_brown": 2
    }
  }
  ```
  *(Tùy chọn trên từng phần tử trong `dark_spots`: `"subtype": "pie_red" | "pih_brown"`.)*
- **Từ Khang (`tracking/redness.py` — hàm mới dùng được độc lập và gắn vào backend):**
  ```json
  {
    "skin_barrier_alert": {
      "level": "binh_thuong | nhay_cam | nghi_kich_ung",
      "erythema_score": 0.62,
      "note": "Vùng da nền có dấu hiệu đỏ lan tỏa nhẹ; ưu tiên chăm sóc dịu nhẹ và tránh sản phẩm bào mòn."
    }
  }
  ```
- **Từ Khang (`tracking/compare.py` — thêm vào kết quả `compare()`):**
  ```json
  {
    "lighting_consistency": {
      "score": 0.84,
      "reliable": true,
      "warning": null
    }
  }
  ```

---

## 5. Lịch trình Phối hợp 4 Chặng & Thứ tự Merge

| Chặng | Phúc (`phuc/hackathon-web`) | Khoa (`khoa/inci-vetting-rag`) | Thọ (`tho/pie-pih-robustness`) | Khang (`khang/barrier-tracking-quality`) |
|---|---|---|---|---|
| **Chặng 1 — Khởi động & Chốt khung** | `PH-H1` + `PH-H2`: DB, khung `backend/catalog/*.json`, Vetting Engine 4 trụ cột → báo Khoa kéo khung JSON | `KH-H1`: Soạn từ điển `inci_rules.json` (chất cấm, Malassezia, quảng cáo lang băm VN) | `TH-H1`: Hàm tách `pie_red` / `pih_brown` bằng CIE-Lab + unit test | `KG-H1`: Hàm đo đỏ nền lan tỏa `skin_barrier_alert` trong `tracking/redness.py` + unit test |
| **Chặng 2 — Tính năng lõi song song** | `PH-H3` + `PH-H4`: Soi ảnh SP (OCR) + Lá chắn Kem Trộn `#shield` + Gợi ý 2 lớp an toàn & Khóa cờ đỏ | `KH-H2` + `KH-H3`: Chuẩn hóa 10 SP mẫu, 5 ca test soi SP, 15–20 đoạn RAG mới | `TH-H2` + `TH-H3`: Chạy `eval_robust` lấy số liệu bền sáng + thí nghiệm nhánh sẹo | `KG-H2` + `KG-H3`: Thêm `lighting_consistency` trong `compare.py` + test M3 chặn ảnh sản phẩm |
| **Chặng 3 — B2B / Embed & Hoàn thiện** | `PH-H5` + `PH-H6`: `/embed`, `/partner-demo`, Booking, `/partner`, Quota 3 lượt/tuần | `KH-H4`: Viết 20 test bẫy an toàn mới + pass `pytest dialogue/tests` | `TH-H4`: Viết đặc tả Active Learning B2B thay ACNE04 cho Slide | `KG-H4`: Viết đặc tả Nhịp 2 + chuẩn bị ca mẫu Tracking sạch |
| **Chặng 4 — Merge & Chốt Demo** | `PH-H7`: Merge lần lượt **1. Phúc → 2. Khoa → 3. Thọ → 4. Khang** → chạy full CI + Docker + diễn tập Demo 5 phút | Test live RAG & màn Soi sản phẩm | Test live ảnh thật & kiểm số liệu slide | Test live Tracking & tình huống tải nhầm ảnh SP |

---

## 6. Phân tách Nhịp 1 (Làm thật cho Hackathon) vs Nhịp 2 (Đưa vào Slide Lộ trình Thương mại)

- **Nhịp 1 — Làm thật & Demo sống trong Hackathon:** Toàn bộ 19 đầu việc `PH-H1..H7`, `KH-H1..H4`, `TH-H1..H4`, `KG-H1..H4` trong thư mục này.
- **Nhịp 2 — Trình bày ở phần Lộ trình Thương mại hóa (KHÔNG làm gấp để tránh vỡ pipeline):**
  1. Retrain toàn bộ M1/M2/M3 bằng dữ liệu da người Việt có đồng thuận từ phòng khám B2B (thay dần ACNE04/DermNet chỉ dùng học thuật).
  2. Đăng ký/đăng nhập B2B đa phòng khám, thanh toán & đối soát hoa hồng tự động.
  3. Ghép từng tổn thương cục bộ (per-lesion matching) kết hợp chỉ số bụi mịn AQI & độ ẩm thời gian thực.
  4. Đồng bộ tự động danh sách thu hồi mỹ phẩm từ cổng dữ liệu Cục Quản lý Dược.

---

## 7. Kịch bản Demo 5 phút trước Giám khảo (Đích đến chung của cả 4 người)

1. **Phút 1 — Chụp 3 góc eKYC & Gợi ý 2 lớp An toàn (`/`):** Dùng ảnh mẫu / chụp trực tiếp → thấy thanh quota giảm `3/3 → 2/3` → xem số lượng mụn, tách thâm đỏ PIE / thâm nâu PIH (Thọ) & gợi ý sản phẩm OTC đã kiểm duyệt 4 trụ cột (Khoa + Phúc). Chọn cờ đỏ (`kem_tron` hoặc `not_sung_dau`) → hệ thống **lập tức khóa bán mỹ phẩm** và đẩy nút **Đặt lịch Bác sĩ Da liễu**.
2. **Phút 2 — Đóng góp Xã hội: Soi ảnh chụp màn hình & Lá chắn chống Kem Trộn (`#shield`):** Miễn phí không giới hạn → tải ảnh chụp màn hình quảng cáo *"kem trộn trắng cấp tốc 3 ngày chứa clobetasol"* → OCR đọc chữ cục bộ → hệ thống gắn cờ đỏ **Từ chối (Hard-Fail)**, đối chiếu ngay với tình trạng da vừa chụp và gợi ý sản phẩm đạt chuẩn thay thế.
3. **Phút 3–4 — Nhúng B2B & Đặt lịch khép kín (`/partner-demo` → `/partner`):** Mở website mẫu của *Phòng khám Da liễu Minh Khang (Demo)* nhúng sống `<iframe src="/embed">` → thao tác quét & đặt lịch có tick **Đính kèm Phiếu tóm tắt AI** → mở `/partner` thấy ngay lịch hẹn + Phiếu AI xuất hiện theo thời gian thực → bấm nút thử nộp 1 sản phẩm "lang băm" để chứng minh bộ kiểm duyệt 4 trụ cột tự chặn ngay.
4. **Phút 5 — Freemium Quota, Theo dõi Trước/Sau & Lộ trình Thương mại:** Hết 3 lượt B2C tuần → nhập mã đối tác tài trợ `MINHKHANG-DEMO` mở khóa thêm lượt → mở màn Theo dõi xem chỉ số đồng nhất ánh sáng (Khang) & trình bày lộ trình Active Learning thay ACNE04 (Thọ).
