# Báo cáo Đánh giá Toàn diện Dự án AcneTrack (Swarm 6 Vai trò)

> Ngày đánh giá: 23/12/2026 · Phạm vi: Rà soát chỉ đọc toàn bộ mã nguồn, tài liệu, số liệu thực nghiệm và kiểm thử thực tế trên `acne-track-chatbot` bởi 6 vai trò độc lập (`end-user`, `ba-po`, `tester`, `architect`, `ml-clinical`, `boss`), kèm kiểm chứng chéo bằng chứng Đợt 2.

> [!IMPORTANT]
> **Kết luận chuẩn hóa của Hội đồng (sau Đợt 2 kiểm chứng chéo trực tiếp trên mã nguồn & dữ liệu):**
> - **Điểm tổng quát có trọng số:** **6.4 / 10** *(trung bình đơn 6 vai trò: 6.5 / 10)*
> - **Ngữ cảnh (A) Bảo vệ đồ án / Demo học thuật:** **7.3 / 10 — `CONDITIONAL GO`** *(tiềm năng lên **8.5+ / 10** sau khi hoàn tất 6 gói P0 trong ~41–54 giờ công cả nhóm)*
> - **Ngữ cảnh (B) Sản phẩm thực tế / Thương mại hóa:** **4.4 / 10 — `NO-GO`** *(còn 4 rào cản cứng: bản quyền dữ liệu học thuật, chưa thẩm định lâm sàng trên người Việt, tuân thủ NĐ 13/2023/NĐ-CP và hạ tầng CPU 1 khóa toàn cục / chống DoS)*

---

## 1. Bảng điểm chuẩn hóa theo 6 vai trò

Mọi phát hiện P0 trọng yếu của 5 vai trò chuyên môn đều được `boss` mở mã nguồn và tập dữ liệu kiểm chứng trực tiếp (**100% đúng, không có báo cáo ảo**).

| Vai trò | Agent | Đợt 1 | Chuẩn hóa (Tổng quát) | (A) Đồ án / Demo | (B) Production | Trọng số *(Tổng / A / B)* | Cơ sở hiệu chỉnh |
|---|---|---:|---:|---:|---:|---:|---|
| **AI/ML & An toàn Y khoa** | `ml-clinical` | 6.3 | **6.3** | **7.3** | **4.2** | 25% / 25% / 25% | Thuật toán & trung thực khoa học tốt (7.3), nhưng 7 lỗi P0 an toàn lâm sàng & thiếu dữ liệu chặn production (4.2). |
| **Tech Lead / Architect & Security** | `architect` | 6.2 | **6.2** | **7.2** | **4.0** | 20% / 15% / 25% | Kiến trúc gọn cho `localhost` (7.2), nhưng dính DoS/OOM/race `/tracking/compare`, `X-User` & thiếu rate-limit (4.0). |
| **QA / Tester (Kiểm thử thực chứng)** | `tester` | 6.4 | **6.4** | **7.2** | **4.8** | 15% / 15% / 15% | Test isolation tốt, Playwright demo xanh, nhưng hổng test an toàn, 0 unit test FE & CI "xanh giả". |
| **BA / Product Owner** | `ba-po` | 6.9 | **6.7** | **7.4** | **4.8** | 15% / 15% / 10% | Hạ −0.2 do cộng dồn P0 ca 0 tổn thương, `/api/report` bỏ sót `warn`, bug `mun_nam` & 2 quyết định treo. |
| **Người dùng cuối & UX/UI/A11y** | `end-user` | 7.0 | **6.8** | **7.8** | **5.5** | 10% / 15% / 10% | Hạ −0.2 do bẫy nhập liệu khi Qwen tắt, chặn ảnh >16 MP/HEIC, rò path server & `aria-live` bọc cụm tương tác. |
| **Sếp / Hội đồng nghiệm thu** | `boss` | 6.7 | **6.5** | **7.1** | **3.8** | 15% / 15% / 15% | Hạ −0.2 sau kiểm chứng chuỗi P0 lâm sàng/bảo mật, 53 file treo chưa commit & lịch sử git chứa ảnh cũ. |
| **ĐIỂM TỔNG HỢP CÓ TRỌNG SỐ** | — | — | **6.4 / 10** | **7.3 / 10** | **4.4 / 10** | **100%** | **Conditional Go (Đồ án) · No-Go (Production)** |

```mermaid
xychart-beta
    title "So sánh điểm chuẩn hóa 6 vai trò: Đồ án (A) vs Tổng quát vs Production (B)"
    x-axis ["ML-Clinical", "Architect", "Tester", "BA-PO", "End-User", "Boss"]
    y-axis "Điểm (thang 10)" 0 --> 10
    bar [7.3, 7.2, 7.2, 7.4, 7.8, 7.1]
    line [6.3, 6.2, 6.4, 6.7, 6.8, 6.5]
    line [4.2, 4.0, 4.8, 4.8, 5.5, 3.8]
```

---

## 2. Điểm mạnh đồng thuận cao nhất (4–6/6 vai trò ghi nhận)

1. **Trung thực khoa học và kỷ luật chống rò rỉ dữ liệu vượt trội:**
   - Phát hiện và loại **12 ảnh trùng MD5 giữa train và test ngay trong split gốc ACNE04** ([`data/prepare_acne04.py#L92-L109`](../data/prepare_acne04.py#L92-L109), [`docs/tho/ket-qua/data_audit.json#L21-L24`](tho/ket-qua/data_audit.json#L21-L24)).
   - Tự kiểm toán nhãn loại tổn thương, phát hiện bộ `det6` gán 99% hộp mức rất nặng thành `nodule` và chủ động loại ([`vision/train_types.py#L216-L233`](../vision/train_types.py#L216-L233), [`vision/config.yaml#L72`](../vision/config.yaml#L72)).
   - Rà lại toàn bộ 2.059 ảnh M3 bằng mắt, gom gần trùng bằng pHash ≤ 12 + CLIP cosine ≥ 0,97 ([`vision/m3/data/build_dataset.py#L362-L383`](../vision/m3/data/build_dataset.py#L362-L383)), chấp nhận macro-F1 giảm `0.795 → 0.629` và công khai toàn bộ giới hạn ([`docs/khang/bao-cao-nhap.md`](khang/bao-cao-nhap.md), [`docs/tho/bao-cao-nhap.md`](tho/bao-cao-nhap.md), [`dialogue/BANG_XAC_SUAT.md`](../dialogue/BANG_XAC_SUAT.md)).
2. **Tư duy Safety-by-Design và Privacy mặc định thực chất:**
   - Fine-tune Qwen3-4B chạy cục bộ chỉ trích xuất JSON theo allowlist, **bắt buộc người dùng xác nhận** trước khi cập nhật Bayes ([`dialogue/reader.py#L49-L68`](../dialogue/reader.py#L49-L68), [`frontend/Chat.jsx#L258-L278`](../frontend/Chat.jsx#L258-L278)), RAG trích nguyên văn kèm nguồn ([`dialogue/advice.py#L5-L11`](../dialogue/advice.py#L5-L11)).
   - Bắt buộc `consent=true` ở cả FE/BE, bóc EXIF bằng tái mã hóa JPEG với tên ngẫu nhiên ([`backend/quality.py#L160-L179`](../backend/quality.py#L160-L179), [`backend/app.py#L195-L197`](../backend/app.py#L195-L197)), tách biệt hoàn toàn dữ liệu `demo`/`real`, `PRAGMA secure_delete = ON` ([`backend/db.py#L37`](../backend/db.py#L37)), khóa lạc quan `revision` HTTP 409 ([`backend/db.py#L140-L149`](../backend/db.py#L140-L149)), không có lỗ hổng XSS tại `/api/report` hay IDOR giữa các phiên.
3. **Kỹ thuật mô hình và giao diện gọn, sạch:**
   - Ordinal Conformal đoạn liền 100% ([`vision/conformal.py#L79-L99`](../vision/conformal.py#L79-L99)), ONNX parity `< 1.5e-6` ([`docs/tho/ket-qua/onnx_parity.json`](tho/ket-qua/onnx_parity.json)), chia 5 vùng chuẩn hóa IOD bất biến lật gương ([`tracking/regions.py#L29-L71`](../tracking/regions.py#L29-L71)).
   - Giao diện React 19 tối giản (5 runtime dependencies, lazy-load `Chat`/`History`), bản sắc xanh thảo mộc + font nội bộ `Lora`/`Manrope`, **không tràn ngang từ 320px đến 1366px**, 0 lỗi console, tệp lịch `.ics` không chứa PII ([`frontend/History.jsx#L27-L57`](../frontend/History.jsx#L27-L57)).

---

## 3. Kết quả kiểm thử thực chứng (`tester`)

Thực hiện chỉ đọc với 1 worker mặc định (toàn bộ trạng thái `git status` giữ nguyên vẹn, không phát sinh file rác):

| # | Lệnh kiểm chứng | Kết quả | Thời gian | Ghi chú quan trọng |
|---|---|---|---:|---|
| 1 | `npm.cmd run build --prefix frontend` | **PASS** | 3.38s | Bundle `index` 242 kB + lazy `Chat`/`History`; 2 warning `"use client"` từ `lucide-react`. |
| 2 | `prettier --check` (`frontend/`) | **PASS** | < 2s | Khớp định dạng (nhưng CI chưa chạy bước này). |
| 3 | `ruff check .` & `ruff format --check vision data tests` | **PASS** *(xanh giả)* | < 1s | [`pyproject.toml#L7-L11`](../pyproject.toml#L7-L11) loại trừ ~80% repo (`backend`, `dialogue`, `tracking`, `realset`, `vision/m3`). |
| 4 | `ruff check --isolated --select F,E9,B` *(thư mục bị loại trừ)* | **FAIL** | < 1s | **36 cảnh báo**, gồm **4 lỗi nhóm `F`**: `F401` ([`dialogue/tests/test_finetune.py#L5`](../dialogue/tests/test_finetune.py#L5), [`vision/m3/train_finetune.py#L93`](../vision/m3/train_finetune.py#L93)), `F541` ([`vision/m3/data/build_dataset.py#L193`](../vision/m3/data/build_dataset.py#L193)), `F841` ([`vision/m3/train_head.py#L261`](../vision/m3/train_head.py#L261)). |
| 5 | `python -m vision.install_models` | **PASS** | 0.25s | Có `face_landmarker.task` & `vision/m3/weights/m3.onnx`; thiếu 8 file M1/M2 & `models/m3.onnx`. |
| 6 | `pytest tests/backend tests/test_web_quality.py tests/test_chat_integration.py tests/tracking dialogue/tests -ra` | **PASS** | 15.66s | **234 passed, 3 skipped, 0 failed** (skip `test_real_modules` và 2 ca E5 vector). |
| 7 | `pytest tests dialogue/tests -ra` *(lệnh trong `docs/SWARM.md`)* | **FAIL** *(exit 2)* | 3.26s | **4 collection errors** trên `.venv` demo (thiếu `sklearn`, `requests`). Đồng thời [`tests/m3/test_pipeline.py#L288-L316`](../tests/m3/test_pipeline.py#L288-L316) fail do import `WEIGHTS` từ `export_onnx` kéo theo `sklearn` thay vì dùng `vision.m3.service.ART`. |
| 8 | `python -m tests.web_demo` *(Chromium & Chrome)* | **PASS** | 22.9–24.8s | `Web flow OK` trên cả 2 kênh trình duyệt với MediaPipe thật. |
| 9 | `docker compose config --quiet` | **PASS** | < 1s | Hợp lệ cú pháp; chưa chạy thực tế `docker compose up --build` cho bản React 19 với đủ trọng số. |

---

## 4. Chi tiết điểm số và phát hiện chính từng vai trò

### 4.1. AI/ML & An toàn Y khoa (`ml-clinical` — **6.3/10**)
- **Điểm thành phần:** M1/M2 + Conformal **7.6** · M3 + Công bằng **5.8** · Tracking & Đánh giá thực tế **6.3** · Hội thoại/Reader/RAG **6.5** · An toàn Lâm sàng **5.5**.
- **Phát hiện cốt lõi:**
  - **An toàn lâm sàng P0:** Ảnh M1=0 tổn thương bỏ qua bước `sang_loc` và khóa chat ([`backend/services.py#L110-L113`](../backend/services.py#L110-L113), [`backend/chat.py#L20-L31`](../backend/chat.py#L20-L31)); thiếu cờ đỏ **SJS/TEN**, **trầm cảm/tự hại**, **rosacea mắt**, **trẻ <13 tuổi**, **dấu hiệu ác tính trong `khac`** và bỏ rơi nhãn `thai_bu` ([`dialogue/redflags.py#L4-L39`](../dialogue/redflags.py#L4-L39), [`dialogue/reader.py#L31`](../dialogue/reader.py#L31)); lỗi `if k not in found` cho phép LLM đoán `"khong"` ghi đè cờ đỏ từ khóa ([`dialogue/reader.py#L135-L139`](../dialogue/reader.py#L135-L139)); `safety.py` thiếu `\b` sau `mo`, lọt biệt dược VN (`Megaduo`, `Derma Forte`, `Benzac AC`, `BPO`...) và câu khẳng định (`"Đây là mụn trứng cá..."`) ([`dialogue/safety.py#L10-L22`](../dialogue/safety.py#L10-L22)).
  - **Khoa học ML & Dữ liệu:** 4/7 lớp M3 **độc nguồn 100%** ([`data/m3/dataset.csv`](../data/m3/dataset.csv): `mun_coc` 87/87 DermNet có watermark; `mun_ke` 49/49, `mun_thit` 44/44, `viem_nang_long` 26/26 Fitzpatrick17k — test F1 = `0.000`); chọn EfficientNet-B3 (test F1 `0.629`, Fitzpatrick III–IV `0.654`) thay vì DINOv2-base (`0.742` / `0.788`) do selection bias qua 20 epoch trên `val` nhỏ; fit `LogisticRegression` và hiệu chỉnh Conformal trên cùng tập `val` 117 ảnh ([`vision/fuse_grade.py#L55-L64`](../vision/fuse_grade.py#L55-L64)) với độ phủ mức `rat_nang` chỉ **80.8%**; trộn `dark_spots` vào tổng đếm phân độ ([`vision/service.py#L254-L260`](../vision/service.py#L254-L260)).
  - **Tracking & Hội thoại/RAG:** Tỉ lệ báo nhầm `"xau_di"` **10.1% (59/584)** ([`docs/tho/ket-qua/revisit_after_fix.json`](tho/ket-qua/revisit_after_fix.json)); phồng diện tích AABB **+50% ở góc xoay 15°** ([`tracking/alignment.py#L34-L41`](../tracking/alignment.py#L34-L41)); bug thiếu gộp `mun_nam` khi chấm ảnh thật ([`vision/m3/classes.py#L34`](../vision/m3/classes.py#L34), [`realset/evaluate.py#L72-L92`](../realset/evaluate.py#L72-L92)); **81.7% ô bảng xác suất (147/180)** là `UOC_LUONG` ([`dialogue/data/questions.json`](../dialogue/data/questions.json)); `SPLIT_FROM_ACNE` chỉ tách từ `mun_trung_ca` làm ca corticoid giống rosacea kẹt ở `rosacea 81.9%` ([`dialogue/engine.py#L12-L35`](../dialogue/engine.py#L12-L35)); 11/27 đoạn RAG lấy từ QĐ 75/2015 (>11 năm) và cổng `has_lexical_match` làm vô hiệu E5 ([`dialogue/rag.py#L104-L112`](../dialogue/rag.py#L104-L112)).

### 4.2. Tech Lead / System Architect & Security (`architect` — **6.2/10**)
- **Điểm thành phần:** Kiến trúc & tích hợp **6.8** · Backend FastAPI & SQLite **6.5** · Frontend React & Hiệu năng **7.2** · Bảo mật OWASP/Privacy **5.2** · DevOps/Docker/CI **5.3**.
- **Phát hiện cốt lõi:**
  - **P0 Bảo mật & Đồng thời:** `POST /tracking/compare` mở công khai không auth, `cv2.imdecode` không check `MAX_PIXELS` (OOM decompression bomb), `base_lesions`/`new_lesions` không `max_length` (DoS `O(N^3)`), khai báo `async def` gọi `compare()` đồng bộ chặn event loop và không khóa singleton MediaPipe ([`tracking/api.py#L25-L53`](../tracking/api.py#L25-L53), [`tracking/schemas.py#L34-L35`](../tracking/schemas.py#L34-L35), [`tracking/landmarks.py#L42-L73`](../tracking/landmarks.py#L42-L73)).
  - **P0 Phiên & DoS:** `X-User` plaintext cho phép đúc cookie vô hạn không thu hồi và `GET /api/health` tạo hàng `users`/`sessions` mới trên mọi request không cookie ([`backend/app.py#L84-L140`](../backend/app.py#L84-L140)); thiếu rate-limit & auth trên `/vision/predict`, `/dialogue/read` (40 request song song cạn threadpool 40 luồng khi Qwen `-np 2`); `dialogue/Dockerfile` thiếu `--chmod=644` gây lỗi quyền đọc E5 khi chạy non-root ([`dialogue/Dockerfile#L3-L4`](../dialogue/Dockerfile#L3-L4)).
  - **P1 Hiệu năng & Bảo mật:** Mất cờ `Secure` sau reverse proxy; `pickle.loads` cho `grade_fusion_logreg.pkl` ([`vision/service.py#L139`](../vision/service.py#L139)); SQLite thiếu `WAL`/`busy_timeout` ([`backend/db.py#L34-L38`](../backend/db.py#L34-L38)); `GET /api/health` gọi `llm.healthy()` đồng bộ 3s; `guide.png` nặng **2.06 MB** bị `no-store` tải lại mỗi lần F5 ([`backend/app.py#L68-L69`](../backend/app.py#L68-L69)); thiếu React `ErrorBoundary`, `AbortController` và race chuyển trang tại `Capture.save()` ([`frontend/Capture.jsx#L137-L152`](../frontend/Capture.jsx#L137-L152)); image Docker cài thừa `pytest`/`transformers` và `COPY . .`.

### 4.3. QA / Tester (`tester` — **6.4/10**)
- **Điểm thành phần:** Ổn định thực thi **6.5** · Độ bao phủ **7.0** · Thiết kế test **7.2** · Ca biên/Lỗi/Concurrency/An toàn **5.8** · Tin cậy CI/CD & E2E **5.5**.
- **Lỗi tái hiện thực chứng bị bộ test bỏ lọt:** Câu hỏi cấp cứu tiếng Việt không đại từ (`"Bị sốt và sưng quanh mắt thì phải làm sao?"`) trả `keyword_flags = {}` và `red_flag = None` ([`dialogue/reader.py#L103-L104`](../dialogue/reader.py#L103-L104)); câu hỏi bẫy `"nên xài kem trị mụn nào"`, `"bôi gel gì"`, `"nên uống kẽm hay vitamin A"` lọt `ASK_DRUG_RE`; `POST /api/compare` âm thầm ghi đè `on_treatment=True → False` trong SQLite ([`backend/app.py#L346-L375`](../backend/app.py#L346-L375)); `GET /api/scans/{sid}/image` trả HTTP 500 khi mất file ảnh trên đĩa ([`backend/app.py#L272-L274`](../backend/app.py#L272-L274)); `ACNE_MODE=real` báo `ok=true` dù thiếu trọng số phụ (`lesion_type`, `conformal`, `face_landmarker`) ([`vision/service.py#L123-L141`](../vision/service.py#L123-L141)); `mock_vision(40, 40)` sinh box suy biến; 0 unit test frontend JS/React.

### 4.4. BA / Product Owner (`ba-po` — **6.7/10** chuẩn hóa; 6.9 Đợt 1)
- **Điểm thành phần:** Scope coverage **6.8** · Nhất quán hợp đồng **7.4** · Edge cases nghiệp vụ **6.5** · Tài liệu & truy vết **7.6** · Giá trị sản phẩm **6.2**.
- **Lỗ hổng nghiệp vụ trọng yếu:** Chưa có 1 ảnh/người thử thật nào cho `KG5/KG8/KG10/KH10` trong khi **0/8 ảnh ACNE04** qua cổng chất lượng chính diện ([`docs/tho/ghi-chu-tich-hop.md#L23`](tho/ghi-chu-tich-hop.md#L23)); treo 2 quyết định nhóm (gộp 3 lớp M3 <50 ảnh & luật 1 nốt mới = `xau_di`); `/api/report` chỉ in cờ `stop`, **bỏ sót toàn bộ cảnh báo `warn`** như lạm dụng corticoid ([`backend/app.py#L443`](../backend/app.py#L443)); `on_treatment` tính ngày từ lần chụp đầu thay vì ngày bắt đầu điều trị & `days_between == 0` vẫn kết luận `xau_di`; đánh dấu sai `[x] KG8` trong [`docs/phan-cong-va-du-lieu.md#L299`](phan-cong-va-du-lieu.md#L299) và lệch số liệu cũ tại Mục 5 [`docs/khang/bao-cao-nhap.md#L212-L216`](khang/bao-cao-nhap.md#L212-L216); thiếu `KH9`, `PH8` (link deploy), `PH9`, `PH10`.

### 4.5. Người dùng cuối & UX/UI/A11y (`end-user` — **6.8/10** chuẩn hóa; 7.0 Đợt 1)
- **Điểm thành phần:** Chụp ảnh & cổng chất lượng **7.4** · Hội thoại & dễ hiểu y khoa **6.7** · Theo dõi, nhắc lịch & báo cáo **6.6** · Thẩm mỹ, mobile & A11y **7.5** · Độ tin cậy, riêng tư & xử lý lỗi **6.9**.
- **Nghẽn trải nghiệm thực tế (kiểm chứng Playwright 320–1366px):**
  - Rò đường dẫn tuyệt đối máy chủ & lệnh CLI ra UI khi thiếu model điểm mốc ([`tracking/landmarks.py#L49-L51`](../tracking/landmarks.py#L49-L51), [`frontend/History.jsx#L117-L120`](../frontend/History.jsx#L117-L120)).
  - Ô nhập tự do vẫn mở khi `reader === 'tat'`, khiến người dùng gõ bình thường bị báo lỗi đỏ ([`frontend/Chat.jsx#L287-L308`](../frontend/Chat.jsx#L287-L308)).
  - Ảnh điện thoại đời mới (>16 MP / HEIC iPhone) bị chặn thẳng thay vì tự thu gọn trên `<canvas>` ([`frontend/Capture.jsx#L87-L89`](../frontend/Capture.jsx#L87-L89)).
  - Ở màn hình `320px`, thanh `.vh-visits` cuộn ngang làm **khuất hoàn toàn lần chụp thứ 2** ([`frontend/history.css#L280-L285`](../frontend/history.css#L280-L285)).
  - Cảnh báo mất quyền xóa dữ liệu khi xóa cookie bị giấu trong nút `?` và lộ thuật ngữ `M1/M2/M3` ([`frontend/main.jsx#L81-L84`](../frontend/main.jsx#L81-L84)).
  - A11y: `aria-live="polite"` bọc cả cụm nút/checkbox/form ([`frontend/Chat.jsx#L191-L310`](../frontend/Chat.jsx#L191-L310)), nhiều vùng chạm `<44px`, chữ footer tương phản `4.49:1` (<4.5:1 WCAG AA), màu khung `Mụn mủ` `#e9980b` chỉ `1.61:1` trên da sáng, ảnh phân tích bị đẩy xuống cuối trang trên mobile ([`frontend/app.css#L703-L705`](../frontend/app.css#L703-L705)), dùng `window.confirm`/`alert`.

### 4.6. Sếp / Hội đồng nghiệm thu (`boss` — **6.5/10** chuẩn hóa; 6.7 Đợt 1)
- **Điểm thành phần Đợt 1:** Tầm nhìn & hoàn thành **7.5** · Quản trị & Git **6.5** · Pháp lý/Y tế/Bản quyền **6.0** · Sẵn sàng Demo/Production **5.5** · Trung thực & báo cáo **8.0**.
- **Rủi ro quản trị & pháp lý nổi bật:** 30 file sửa + 23 file untracked treo uncommitted trên `main` ([`docs/SWARM.md`](SWARM.md)); 7 ảnh ghép mặt bệnh nhân cũ tuy đã xóa ở commit `8bf6e28` nhưng **vẫn tồn tại trong lịch sử Git**; commit thẳng `vision/m3/weights/m3.onnx` (42.8 MB / 40.8 MiB) trái quy tắc [`README.md`](../README.md) & [`AGENTS.md`](../AGENTS.md); toàn bộ tập dữ liệu thị giác bị khóa giấy phép học thuật (không thể thương mại hóa như mục 2.5 [`docs/thuyet-minh.docx`](thuyet-minh.docx)).

---

## 5. Lộ trình cải thiện hợp nhất theo thứ tự ưu tiên (P0 → P1 → P2)

```mermaid
flowchart LR
    P0["Đợt P0 · Trước Bảo vệ (41–54h)<br/>6 gói chặn: An toàn, Bảo mật, UX,<br/>Git/Docker, Pilot KG5/KH10, Hồ sơ"]
    P1["Đợt P1 · Nâng chất lượng (34–46h)<br/>3 gói: Nợ ML/Tracking, RAG/Reader,<br/>Perf/A11y & CI thật"]
    P2["Đợt P2 · Tiền Production (2–3 tháng)<br/>2 gói: Dữ liệu thương mại + NĐ 13,<br/>Hạ tầng chịu tải & An ninh mạng"]
    P0 -->|"Đạt 8.5+/10 Bảo vệ"| P1
    P1 -->|"Đủ nền tảng kỹ thuật"| P2
```

> [!WARNING]
> **Để chuyển trạng thái Bảo vệ từ `CONDITIONAL GO (7.3/10)` sang `GO (8.5+/10)`**, cả nhóm cần hoàn thành **6 gói P0** dưới đây (ước tính ~41–54 giờ công, thực hiện song song trong 4–6 ngày).

### Đợt P0 — Bắt buộc trước Bảo vệ / Demo (~41–54 giờ công)

| Mã | Hạng mục hợp nhất | Vị trí trọng tâm | Phụ trách | Nỗ lực |
|---|---|---|---|---:|
| **P0-1** | **Vá an toàn lâm sàng & hội thoại:** (a) Luôn chạy `sang_loc` + cho hỏi chăm sóc chung khi M1=0 và ẩn `severity`; (b) Sửa `reader.py:135` không để LLM `"khong"` đè `keyword_flags` và `reader.py:103-104` bắt câu hỏi gấp không đại từ + regex `sẹo rỗ`/`mụn nang`; (c) Bổ sung cờ đỏ SJS/TEN, trầm cảm/tự hại, rosacea mắt, ác tính (`khac`), trẻ `<13`, nối `thai_bu` vào `redflags.py`; (d) Vá `safety.py` (`\bmo\b`, biệt dược VN, mẫu `"đây là..."`); (e) In đủ cảnh báo `warn` trong `/api/report`. | [`backend/chat.py#L20-L31`](../backend/chat.py#L20-L31), [`dialogue/reader.py#L82-L139`](../dialogue/reader.py#L82-L139), [`dialogue/redflags.py#L4-L39`](../dialogue/redflags.py#L4-L39), [`dialogue/safety.py#L10-L22`](../dialogue/safety.py#L10-L22), [`backend/app.py#L443`](../backend/app.py#L443) | **Khoa** (chính) + **Phúc** | 6–8h |
| **P0-2** | **Vá bảo mật, concurrency & bug runtime:** (a) Chuyển `/tracking/compare` sang sync `def`, kiểm tra `MAX_PIXELS` qua Pillow, đặt `max_length=500` cho `lesions`, bọc `Lock` quanh MediaPipe & ẩn path/CLI trong `LandmarkModelMissing`; (b) Tách `GET /api/health` thành read-only (tạo `POST /api/session` riêng, giới hạn/thu hồi `X-User`); (c) Thêm `--chmod=644` vào `dialogue/Dockerfile`; (d) Thêm `"mun_nam": "mun_trung_ca"` vào `DEFAULT_MERGE` / `realset/evaluate.py`. | [`tracking/api.py#L25-L53`](../tracking/api.py#L25-L53), [`tracking/schemas.py#L34-L35`](../tracking/schemas.py#L34-L35), [`tracking/landmarks.py#L42-L73`](../tracking/landmarks.py#L42-L73), [`backend/app.py#L114-L140`](../backend/app.py#L114-L140), [`dialogue/Dockerfile#L3-L4`](../dialogue/Dockerfile#L3-L4), [`vision/m3/classes.py#L34`](../vision/m3/classes.py#L34) | **Phúc** + **Khang** + **Khoa** | 6–8h |
| **P0-3** | **Vá UX di động & A11y dễ tắc khi demo:** (a) Ẩn khung nhập chữ ở câu trắc nghiệm khi `reader === 'tat'` & thu hẹp `aria-live="polite"` chỉ quanh tin nhắn trợ lý; (b) Tự thu gọn ảnh >2048px bằng `<canvas>` trước upload + hướng dẫn rõ ảnh HEIC iPhone; (c) Sửa `.vh-visits` ở 320px để luôn ló thẻ trước; (d) Đưa cảnh báo mất cookie ra gần ô đồng ý & thay thuật ngữ `M1/M2/M3`. | [`frontend/Chat.jsx#L191-L310`](../frontend/Chat.jsx#L191-L310), [`frontend/Capture.jsx#L87-L89`](../frontend/Capture.jsx#L87-L89), [`frontend/history.css#L280-L285`](../frontend/history.css#L280-L285), [`frontend/main.jsx#L81-L84`](../frontend/main.jsx#L81-L84) | **Phúc** | 5–6h |
| **P0-4** | **Chốt Git, làm sạch lịch sử & kiểm chứng Docker React 19:** (a) Review & commit sạch 53 file đang treo trên `main`, sửa `tests/m3/test_pipeline.py` dùng `vision.m3.service.ART`, xóa `docs/tho/compose.uidfix.yml`; (b) Xóa lịch sử 7 ảnh bệnh nhân trước commit `8bf6e28` (hoặc đặt repo private) và thống nhất chính sách `m3.onnx`; (c) Chạy xanh GitHub Actions từ xa + test `docker compose up --build` (`ACNE_MODE=real`, đủ trọng số M1/M2/M3/Qwen) chạy `vision.e2e_backend` (22/22) và `web_flow.py`. | [`tests/m3/test_pipeline.py#L288-L316`](../tests/m3/test_pipeline.py#L288-L316), [`docker-compose.yml`](../docker-compose.yml), [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) | **Phúc** + **Thọ** | 4–6h |
| **P0-5** | **Thu dữ liệu Pilot thật (`KG5/KG8/KG10/KH10`) & chốt 2 quyết định treo:** (a) Thu tối thiểu 20–30 ảnh điện thoại chính diện người Việt (+ cặp cùng ngày) có ký [`docs/khang/phieu-dong-y.md`](khang/phieu-dong-y.md) để đo `KG8`/`KG10` & chỉnh `THRESHOLDS` ([`backend/quality.py#L21`](../backend/quality.py#L21)); chạy pilot `KH10` với 5–10 người; (b) Chốt xử lý 3 lớp <50 ảnh của M3 + đối chiếu `dinov2-base` trên pilot KG5; chỉnh luật `xau_di` 1 nốt mới giảm 10.1% báo nhầm. | [`backend/quality.py#L21`](../backend/quality.py#L21), [`tracking/status.py#L42-L57`](../tracking/status.py#L42-L57), [`realset/evaluate.py`](../realset/evaluate.py) | **Khang** + **Khoa** + **Cả nhóm** | 12–16h |
| **P0-6** | **Hoàn thiện hồ sơ nghiệm thu & đồng bộ tài liệu (`KH9`, `PH9`, `PH10`):** Viết đủ chương Khoa & Phúc, gộp báo cáo + slide bảo vệ, quay video demo trên điện thoại Android/iOS thật; đồng bộ thuyết minh với thực tế (Qwen3-4B cục bộ, 7 lớp ảnh + 2 lớp hội thoại, điều kiện hóa mục thương mại hóa); sửa Mục 5 [`docs/khang/bao-cao-nhap.md#L212-L216`](khang/bao-cao-nhap.md#L212-L216) và bỏ tick sai `[x] KG8` trong [`docs/phan-cong-va-du-lieu.md#L299`](phan-cong-va-du-lieu.md#L299). | [`docs/thuyet-minh.docx`](thuyet-minh.docx), [`docs/phan-cong-va-du-lieu.md#L299`](phan-cong-va-du-lieu.md#L299) | **Khoa** (chủ trì) + **Phúc** + **Cả nhóm** | 8–10h |

### Đợt P1 — Nâng chất lượng khoa học, UX/A11y & chống CI "xanh giả" (~34–46 giờ công)

| Mã | Hạng mục hợp nhất | Phụ trách | Nỗ lực |
|---|---|---|---:|
| **P1-1** | **Nợ khoa học ML & Tracking:** Dùng OOF K-fold trên `train` để hiệu chỉnh Conformal mức độ không rò rỉ + bảo vệ độ phủ lớp `rat_nang` (đang 80.8%); tách `dark_spots` khỏi phân độ; đồng bộ `phone_augment` cho M2; thay `grade_fusion_logreg.pkl` (`pickle`) bằng JSON thuần ([`vision/fuse_grade.py`](../vision/fuse_grade.py), [`vision/service.py`](../vision/service.py)); chuẩn hóa RANSAC theo IOD + `try/except RuntimeError`; tính `area_change` qua `det(M)` thay AABB xoay (+50% sai số ở 15°); tính `redness_change` trên tổn thương viêm ghép cặp + ngưỡng `MIN_ABS_CHANGE`. | **Thọ** + **Khang** | 12–16h |
| **P1-2** | **Nâng cấp Hội thoại, RAG & Reader:** Sửa `SPLIT_FROM_ACNE` ([`dialogue/engine.py#L12`](../dialogue/engine.py#L12)) tách prior `mun_corticoid` từ cả `rosacea`/`khac`; đồng bộ ngưỡng conformal lượt 0 & tách nhãn `image_conformal_set`; cập nhật 11 đoạn QĐ 75/2015 sang **QĐ 4416/QĐ-BYT (2023)**, mở rộng lớp `chung` (8–10 đoạn) và nới cổng `has_lexical_match` khi có E5; lưu/hiển thị 17 nhãn `notes`; train Reader v3 bằng dữ liệu thật KH10 (mục tiêu ≥85% precision). | **Khoa** | 10–14h |
| **P1-3** | **Backend, Frontend UX/A11y & DevOps/CI:** (a) Backend: SQLite `WAL` + `busy_timeout`, cache `llm.healthy()`, HTTP 404 khi mất file ảnh, không ghi đè `on_treatment` ở `/api/compare`, tách `treatment_start_date` + cảnh báo `days_between < 3`, `strict=True` cho `ACNE_MODE=real`, thêm `Lock` nạp E5; (b) Frontend: nén `guide.png` (2.06 MB → WebP `/assets/`), `ErrorBoundary`, `AbortController` + guard `Capture.save()`, nút quay lại câu trước, tóm tắt ảnh đầu trang mobile, lightbox phóng to, làm đẹp `/api/report`, vùng chạm ≥44px + tương phản footer ≥4.5:1, thay `window.confirm` bằng `<dialog>`; (c) DevOps/CI: bật `ruff --select F,E9` toàn repo + `prettier --check` + `docker build` test, `USER` non-root, pin SHA base image/HF URL, bỏ `COPY . .` & `pytest`/`transformers` khỏi [`backend/requirements.txt`](../backend/requirements.txt), thêm test 409/503/0 mụn/`/dialogue/read`. | **Phúc** + **Cả nhóm** | 12–16h |

### Đợt P2 — Lộ trình tiền Production & Thương mại hóa (~2–3 tháng sau đồ án)

> [!CAUTION]
> Không triển khai mở rộng cho công chúng hoặc thương mại hóa trước khi hoàn tất 2 trụ cột P2 dưới đây.

| Mã | Hạng mục chiến lược | Phụ trách | Nỗ lực |
|---|---|---|---:|
| **P2-1** | **Pháp lý, Bản quyền dữ liệu & Thẩm định lâm sàng:** Thay thế toàn bộ ACNE04/DermNet/SCIN (chỉ dùng học thuật) bằng bộ dữ liệu người Việt đa góc (chính diện + 2 má) có quyền thương mại và gán nhãn bác sĩ da liễu (xử lý dứt điểm nhiễu nguồn M3, watermark DermNet, patient-level split, thêm lớp da sạch); thẩm định y khoa bảng xác suất `BANG_XAC_SUAT.md` & luật 4 trạng thái; đáp ứng **NĐ 13/2023/NĐ-CP** (mã hóa at-rest, TTL tự xóa 90 ngày, tài khoản/mã khôi phục thay cookie 1 năm, Privacy Policy/ToS, DPIA & rà soát NĐ 98/2021). | **Cả nhóm** + **Cố vấn Da liễu & Pháp lý** | 6–10 tuần |
| **P2-2** | **Tái kiến trúc Production & An ninh mạng:** Bổ sung rate limiting + giới hạn multipart ở proxy/ASGI, khóa/tắt endpoint đánh giá công khai (`/vision/predict`, `/tracking/compare`, `/dialogue/*`), HTTPS reverse proxy (`--proxy-headers`, cờ `Secure`, CSP chặt, HSTS), bỏ `X-User` plaintext; thay khóa toàn cục `INFERENCE = Lock()` bằng worker/queue suy luận GPU bất đồng bộ, chuyển SQLite sang PostgreSQL + object storage mã hóa, tách router [`backend/app.py`](../backend/app.py) với Pydantic DTO allowlist, thêm monitoring/alerting/backup & load testing. | **Phúc** + **Thọ** | 4–6 tuần |

---

## 6. Ghi nhận bộ Skill đã sử dụng trong quá trình đánh giá

- **Skill có sẵn trong dự án ([`.agents/skills/`](../.agents/SOURCES.md)):** `fastapi-templates`, `react-best-practices`, `frontend-design`, `python-testing-patterns`, `webapp-testing`.
- **Skill đã tải thêm (global, đã kiểm tra nội dung an toàn):** `web-design-guidelines` (`vercel-labs/agent-skills`), `security-review` (`getsentry/skills`), `code-review-excellence` (`wshobson/agents`).
