# Yêu cầu bàn giao trọng số & bổ sung cho nhóm Model (Thọ · Khang · Khoa)

- **Ngày lập:** 27/12/2026
- **Người gửi:** Phúc (Web / Tích hợp PH1–PH10)
- **Mục đích:** Tài liệu kỹ thuật dành cho cả thành viên nhóm lẫn **coding agent** của Thọ, Khang, Khoa đọc trực tiếp để bàn giao đúng trọng số và bổ sung các điểm khớp nối với bản Web mới (đã pass 8/8 cổng kiểm chứng: 341 pytest, 27 Vitest, Playwright E2E, 0 lỗi console/CSP/404).
- **Nguyên tắc ranh giới:** Phần Web của Phúc đã giữ nguyên không sửa mã thuật toán/trọng số trong `tracking/`, `dialogue/` và `vision/` (chỉ vá cầu nối kiểm thử `vision/e2e_backend.py`). Toàn bộ các mục dưới đây thuộc phạm vi của từng thành viên tương ứng.

---

## 0. Tóm tắt những gì bản Web mới đã hoàn thiện (Ngữ cảnh cho Agent)

1. **Bước 1 — Chụp & Tải ảnh ([`backend/preprocess.py`](../backend/preprocess.py), [`backend/identity.py`](../backend/identity.py), [`frontend/EkycCamera.jsx`](../frontend/EkycCamera.jsx), [`frontend/Capture.jsx`](../frontend/Capture.jsx)):**
   - Camera hướng dẫn trực tiếp kiểu eKYC (MediaPipe FaceLandmarker WASM tự host, không gọi CDN), tự chụp 1,5 giây cho chuỗi 3 góc (`chinh_dien` → `trai` → `phai`), đổi camera Trước/Sau, **Ghost Face Overlay** khi tái khám, điểm chuẩn bị ảnh `readiness_score` (`0–100`).
   - **Smart Batch Dropzone** (`POST /api/quality/batch`) cho phép tải 1–3 ảnh cùng lúc, tự phân góc và kiểm duyệt **cùng một khuôn mặt 2 tầng** (OpenCV `FaceRecognizerSF` ONNX tùy chọn + fallback hình học MediaPipe 478 mốc & màu da CIE Lab).
   - Tiền xử lý OpenCV bảo toàn tín hiệu lâm sàng: cắt viền đen/trắng thừa (`≤12%/cạnh`), gamma nhẹ khi tối mức nhắc `V ∈ [45, 70)`, cân bằng trắng giảm chấn khi lệch màu `>18%` (tuyệt đối không CLAHE/sharpen mạnh làm sai lệch đếm M1 hay độ đỏ `a*`), phóng ảnh nhỏ lên `1024 px` trong `backend/app.py:fit_size()`.
2. **Bước 2 — Dashboard Kết quả 5 giây ([`frontend/ResultDashboard.jsx`](../frontend/ResultDashboard.jsx), [`frontend/FaceHeatmap.jsx`](../frontend/FaceHeatmap.jsx), [`frontend/ScanPhoto.jsx`](../frontend/ScanPhoto.jsx)):**
   - Tách rõ **Mụn hoạt động** (`sum(counts_by_type)`) và **Vết thâm sau mụn** (`dark_spots.length`).
   - Hiển thị thanh mức độ 4 nấc (`severity` + vùng dao động `severity_set`), bản đồ nhiệt 5 vùng SVG, chip lọc từng loại tổn thương trên ảnh phóng to, và ẩn phân độ khi tổng mụn hoạt động bằng `0`.
3. **Bước 3 & 4 — Theo dõi 80/20, Lịch y văn AAD 2024 / NICE NG198 & Cầu nối Chatbot ([`frontend/cadence.js`](../frontend/cadence.js), [`frontend/BeforeAfterSlider.jsx`](../frontend/BeforeAfterSlider.jsx), [`frontend/History.jsx`](../frontend/History.jsx), [`frontend/Chat.jsx`](../frontend/Chat.jsx)):**
   - Thanh kéo Trước/Sau, so với *Lần đầu* hoặc *Lần liền trước*, bản đồ biến động 5 vùng `FaceHeatmap (delta)`, lịch nhắc thông minh `14/28 ngày` & mốc điều trị `6–8 / 12 tuần`.
   - **Thẻ "Bước tiếp theo gợi ý"** có các nút **Câu hỏi nhanh (Quick Prompts)** bấm 1 chạm chuyển sang `#chat/<id>?q=...` điền sẵn câu hỏi để người dùng gửi thẳng vào bộ **RAG của Khoa**.
   - Nâng cấp `GET /api/report` thành **Phiếu tóm tắt Doctor-Ready 1–2 trang PDF** (có biểu đồ SVG, vết thâm, vùng tập trung cao nhất, cảnh báo hội thoại).
4. **Siết kiểm tra tích hợp thật (`ACNE_MODE=real`) ở [`backend/services.py`](../backend/services.py):**
   - Kiểm tra thêm `service.fusion is not None`, `vision.common.stale_weights(...)` (chặn nếu trọng số lệch SHA-256 với `vision/config.yaml`), xuất cờ `m3_has_skin` trong `/api/health`, gọi `VisionService.warm_up()` thật khi khởi động và bỏ chạy thừa M3 trên ảnh má khi ảnh chính đã có tổn thương (`need_m3=False`).

---

## 1. Bảng bàn giao trọng số bắt buộc cho PH7 (`ACNE_MODE=real`)

| Thành viên | Tệp cần đặt vào `models/` | Nguồn / SHA-256 kỳ vọng | Ghi chú tích hợp |
|---|---|---|---|
| **Thọ** | `models/m1_lesion_yolo11s.onnx`<br>`models/m1_postprocess.json`<br>`models/m1_hayashi.json`<br>`models/lesion_type_convnext_t.onnx`<br>`models/m2_grade_convnext_t.onnx`<br>`models/m2_conformal.json`<br>`models/grade_fusion_logreg.json`<br>`models/grade_fusion_conformal.json` | Kaggle [`tranminhtho/acne-track-models`](https://www.kaggle.com/datasets/tranminhtho/acne-track-models)<br>Prefix SHA-256 trong `vision/config.yaml`:<br>- `m2_grade_convnext_t.onnx`: `9ceff195489b09f1`<br>- `m2_conformal.json`: `25638e9fbd26c939`<br>- `m1_hayashi.json`: `b500e5decafd81a5`<br>- `grade_fusion_logreg.json`: `ca64135d4041d32a`<br>- `grade_fusion_conformal.json`: `dc15053cf5222c8d` | Backend chế độ `real` từ chối khởi động nếu thiếu `grade_fusion_logreg.json` hoặc lệch `weights_sha256`. |
| **Khang** | `models/m3_ket_hop/m3.onnx` (~281 MB INT8)<br>`models/m3_ket_hop/m3_meta.json` | Bản xuất 27/12/2026 (trộn 50/50 DINOv2+CLIP & DINOv2 tinh chỉnh)<br>SHA-256 `m3.onnx`:<br>`68cff292a376dc655f6d6806f1aad3a15534e3dbb1adf1afa7c109e328827bcb` | **Bắt buộc đủ cả 2 tệp trong cùng thư mục `models/m3_ket_hop/`**. Thiếu `m3_meta.json` sẽ fallback sang meta cũ `300 px` → lỗi nạp `224 px` và mất lọc da CLIP `skin`. |
| **Khoa** | `models/qwen3-4b-v2/acne-reader-qwen3-4b-q4km.gguf` (~2,5 GB) | Kaggle `phannhatdangkhoa/acne-reader-qwen3-4b-model` | Cần máy/VPS `>= 8 GB RAM` khi bật cùng M3 mới. Nếu không bật `reader`, web vẫn hoạt động bình thường với nút chọn đáp án và RAG. |
| **Phúc** *(tùy chọn)* | `models/face_recognition_sface_2021dec.onnx` (~36 MB) | Chạy `.venv\Scripts\python.exe -m backend.download_sface` | Tăng độ chính xác xác minh cùng khuôn mặt cho Smart Batch 3 góc (thiếu tệp vẫn tự fallback về MediaPipe + Lab). |

---

## 2. Phần A — Yêu cầu cho Thọ (`vision/`)

### Danh sách đầu việc cho Agent của Thọ

> **Cập nhật 28/12/2026 (Thọ):** TH-W1 đến TH-W6 đã xong, số đo và giới hạn ở [tho/hoan-thanh-th-w.md](tho/hoan-thanh-th-w.md). Trọng số: https://www.kaggle.com/datasets/tranminhtho/acne-track-models

| Mã | Mức độ | Tệp liên quan | Yêu cầu cụ thể | Tiêu chí đạt (Acceptance Criteria) |
|---|---|---|---|---|
| **TH-W1** | **P0 — Bắt buộc ngay** | `models/` + `vision/config.yaml` | Mở quyền tải Kaggle `tranminhtho/acne-track-models` hoặc gửi trọn gói 8 tệp trọng số bản 27/12/2026 kèm `SHA256SUMS.txt` khớp `vision/config.yaml`. | `.venv\Scripts\python.exe -m vision.install_models --from-dir models` không báo cảnh báo lệch phiên bản; `/api/health` ở `ACNE_MODE=real` trả `ok=true, modules.m1_m2="that"`. |
| **TH-W2** | **P1 — Khớp Dashboard 5s** | `vision/service.py` | **Tách `dark_spots` khỏi tổng đếm đưa vào phân độ M2/Fusion (`hayashi_grade` và `fusion_logreg`)**, vẫn trả riêng khóa `dark_spots` để Web hiển thị ở thẻ Vết thâm. | Ảnh chỉ có đốm thâm (0 tổn thương hoạt động) không bị phân độ `nang`/`rat_nang`; `counts_by_type` khớp hoàn toàn với đầu vào đếm của phân độ. Thêm unit test cho ca "chỉ có đốm thâm". |
| **TH-W3** | **P1 — Hiệu năng & Ảnh nhỏ** | `vision/m1_infer.py` (`max_upscale`) | **Chặn phóng ảnh kép (5,12×):** `backend/app.py:fit_size()` đã phóng ảnh nhỏ lên `1024 px`; tránh để `m1_infer.py` phóng tiếp `2.0×` lên `2048 px` với ảnh đã được chuẩn hóa ở `1024 px` (hoặc đặt trần cạnh dài hợp lý sau phóng). | Ảnh gốc `400 px` qua `fit_size()` + `VisionService.predict()` không bị phóng vượt `1024–1280 px` không cần thiết; thời gian suy luận và số tile giảm rõ, MAE không sụt. |
| **TH-W4** | **P1 — Bảo mật & Docker gọn** | `vision/fuse_grade.py`, `vision/service.py`, `backend/requirements.txt` | **Thay `grade_fusion_logreg.pkl` (`pickle.loads`) bằng `grade_fusion_logreg.json`** lưu `coef_`, `intercept_`, `classes_`, `version` và tính softmax bằng NumPy thuần. | Bỏ hoàn toàn `pickle.loads` (đóng CWE-502), bỏ phụ thuộc cứng `scikit-learn==1.10.0` ở runtime inference; sai lệch xác suất giữa JSON và sklearn cũ `< 1e-6`. |
| **TH-W5** | **P1 — Công cụ kiểm tra** | `vision/install_models.py` | Bổ sung kiểm tra `models/m3_ket_hop/{m3.onnx, m3_meta.json}` (ưu tiên trước `models/m3.onnx`), thêm `models/m2_grade_convnext_t.onnx` vào kiểm tra `test_real_modules`, và kiểm tra đã cài `onnxruntime` trước khi in `CHẠY` cho nhóm M3. | `python -m vision.install_models` phản ánh đúng trạng thái môi trường `.venv` demo vs full ML và cấu trúc `m3_ket_hop`. |
| **TH-W6** | **P2 — Trước bảo vệ** | `vision/fuse_grade.py`, `vision/train_m2.py` | Dùng OOF K-fold trên `train` để fit hậu hợp nhất, tách sạch tập calibration cho Conformal mức độ (tránh fit + calibrate trên cùng 117 ảnh `val`), cải thiện độ phủ lớp `rat_nang` (đang `80,8%`) và đồng bộ `phone_augment`. | Báo cáo độ phủ từng lớp (mục tiêu `rat_nang` tiệm cận `~90%`) và kích thước tập dự đoán mới để cập nhật `docs/bao-cao-tong-hop.md`. |

---

## 3. Phần B — Yêu cầu cho Khang (`vision/m3/`, `tracking/`, `realset/`)

### Danh sách đầu việc cho Agent của Khang

| Mã | Mức độ | Tệp liên quan | Yêu cầu cụ thể | Tiêu chí đạt (Acceptance Criteria) |
|---|---|---|---|---|
| **KG-W1** | **P0 — Bắt buộc ngay** | `models/m3_ket_hop/m3.onnx`, `models/m3_ket_hop/m3_meta.json` | Bàn giao đủ **cả 2 tệp** của bộ M3 mới 281 MB (`mix_onnx.py`) cùng đợt xuất cho Phúc. | SHA-256 `m3.onnx` khớp `68cff292...7bcb`; `GET /api/health` trả `modules.m3="that"` và `modules.m3_has_skin=true`; đầu ra ONNX gồm `['probs', 'skin']`. |
| **KG-W2** | **P1 — Khả năng dựng VPS PH8** | `vision/m3/service.py` | Hiện `session.disable_quant_qdq=1` làm file INT8 281 MB giải nén thành **~1,05 GB FP32 trong RAM** (tổng stack kèm Qwen lên **5,6–6,2 GB**). Cho phép cấu hình qua biến môi trường (ví dụ `M3_DISABLE_QDQ=0|1`) và đo lại mức RAM + độ trễ khi tắt cờ để nhóm chốt cấu hình VPS demo 4 GB vs 8 GB. | Đo rõ RAM đỉnh và thời gian/ảnh giữa hai chế độ `M3_DISABLE_QDQ=1` và `0`; không đổi kết quả dự đoán đáng kể. |
| **KG-W3** | **P1 — Khớp Dashboard 3 góc** | `tracking/regions.py`, `backend/views.py` *(phối hợp Phúc)* | Hỗ trợ gán `region` chuẩn cho `dark_spots` (nếu thiếu) và chốt quy tắc gộp `dark_spots` không đếm trùng qua 3 góc (`chinh_dien`, `trai`, `phai`), tương tự `lesions`. | Khi chụp 3 góc, thẻ **Vết thâm sau mụn** trên Dashboard 5 giây và Doctor-Ready PDF phản ánh đủ cả 2 má thay vì chỉ ảnh chính diện. |
| **KG-W4** | **P1 — Chuẩn xác Theo dõi 80/20** | `tracking/status.py`, `tracking/alignment.py`, `tracking/redness.py`, `tracking/compare.py` | 1. Rà lại luật `xau_di` khi chỉ có **1 nốt mới đơn lẻ** (hiện gây báo nhầm **10,1% — 59/584** lượt chụp lại cùng mặt → làm thẻ Theo dõi 80/20 bật cảnh báo đỏ oan).<br>2. Đảm bảo tính `area_change` theo định thức phép biến đổi (`abs(det(M[:, :2]))`) thay vì diện tích AABB xoay (+50% sai số ở 15°), bọc `try/except RuntimeError` khi RANSAC lỗi, và kiểm tra ngưỡng sàn `MIN_ABS_CHANGE` cho `redness_change`. | Tỉ lệ báo nhầm `xau_di` trên tập chụp lặp giảm rõ rệt; `pytest tests/tracking -ra` pass 100%, không còn sai lệch diện tích khi xoay 15°. |
| **KG-W5** | **P1 — Sửa KG8 & Lint** | `vision/m3/classes.py`, `vision/m3/data/build_dataset.py`, `vision/m3/train_finetune.py`, `vision/m3/train_head.py`, `scripts/lint_repo.py` | 1. Bổ sung `"mun_nam": "mun_trung_ca"` vào `DEFAULT_MERGE` (đồng bộ đánh giá KG8 `realset/evaluate.py` với M3 7 lớp).<br>2. Dọn 3 cảnh báo Ruff cuối (`build_dataset.py:193` F541, `train_finetune.py:93` F401, `train_head.py:261` F841) và gỡ ngoại lệ trong `scripts/lint_repo.py`. | `python scripts/lint_repo.py` báo 0 warning; test ánh xạ nhãn `mun_nam` trong `tests/realset/` pass. |

---

## 4. Phần C — Yêu cầu cho Khoa (`dialogue/`)

### Danh sách đầu việc cho Agent của Khoa

| Mã | Mức độ | Tệp liên quan | Yêu cầu cụ thể | Tiêu chí đạt (Acceptance Criteria) |
|---|---|---|---|---|
| **KH-W1** | **P0 — Cần cho PH7 đầy đủ** | `models/qwen3-4b-v2/acne-reader-qwen3-4b-q4km.gguf` | Mở quyền tải Kaggle `phannhatdangkhoa/acne-reader-qwen3-4b-model` (hoặc gửi tệp GGUF) để chạy kiểm chứng Docker đầy đủ PH7 với `reader` thật. | `docker compose up -d` nạp thành công `reader`, `/api/health` trả `modules.reader="that"`. |
| **KH-W2** | **P0 — Khớp trực tiếp Cầu nối Theo dõi 80/20 → Chatbot** | `dialogue/data/knowledge.json`, `dialogue/rag.py`, `dialogue/advice.py` | **Mở rộng nhóm `chung` trong `knowledge.json` lên 6–10 đoạn chính thống** (cập nhật nguồn **QĐ 4416/QĐ-BYT 2023** + Cẩm nang MSD + AAD 2024 / NICE NG198, thay dần 11 đoạn QĐ 75/2015 cũ) và xem xét nới cổng `has_lexical_match` trong `rag.py` khi có E5 embedding. Phủ đủ các chủ đề: rửa mặt dịu nhẹ, chống nắng & giảm thâm sau mụn, thói quen sinh hoạt / không tự nặn mụn, thời gian đáp ứng điều trị 6–8 & 12 tuần, chuẩn bị thông tin trước khi đi khám, khi nào cần đi khám da liễu sớm. | Toàn bộ **16 câu hỏi nhanh (Quick Prompts)** ở mục 4.1 bên dưới khi gửi vào `step(StepIn(..., done=True, question=<q>))` đều trả lời khuyên chăm sóc an toàn **có trích dẫn nguồn**, **không** rơi vào `"Tài liệu mình có chưa đề cập..."` và **0 vi phạm `safety.violations()`**. |
| **KH-W3** | **P0 — An toàn lâm sàng (Cờ đỏ & Reader)** | `dialogue/reader.py`, `dialogue/redflags.py`, `dialogue/step.py` | 1. Sửa `reader.py:135`: không để LLM đoán `"khong"` ghi đè cờ đỏ `stop` (`sot`, `sung_lan`, `not_sung_dau`) từ `keyword_flags` (luôn ưu tiên đưa vào màn xác nhận).<br>2. Sửa `reader.py:103-104`: bắt câu hỏi cấp cứu tiếng Việt không có đại từ (ví dụ: `"Bị sốt và sưng quanh mắt thì phải làm sao?"`, `"Sốt cao 39 độ nên làm gì?"`) và mở rộng regex `sẹo rỗ`, `mụn nang`, `nốt sưng to và đau`.<br>3. Nối nhãn `thai_bu` (đã trích xuất) vào cảnh báo an toàn; bổ sung cờ đỏ **SJS/TEN** (ban đỏ phồng rộp niêm mạc sau dùng thuốc), **trầm cảm/tự hại** và **rosacea mắt** (mờ/đau nhức mắt). | Mọi ca test khẩn cấp (có và không có đại từ, kể cả khi LLM giả lập trả `{"sot": "khong"}`) đều kích hoạt đúng cờ đỏ / xác nhận; `pytest dialogue/tests tests/test_chat_integration.py -ra` pass 100%. |
| **KH-W4** | **P1 — Bộ lọc đầu ra (`safety.py`)** | `dialogue/safety.py` | Sửa `DOSE_RE` (`\bmo\b` tránh khớp nhầm `"mỗi"`, bắt thêm `lần/ngày`, `IU`, `(kem|gel|thuốc) ... \d+%`); bổ sung biệt dược & hoạt chất phổ biến tại VN (`Megaduo`, `Derma Forte`, `Erylik`, `Zineryt`, `Benzac AC`, `BPO`, `niacinamide`, `thuốc tránh thai`, `kháng sinh`...) vào bộ chặn/nhận diện ý định; mở rộng `ASSERT_RE` chặn câu khẳng định chẩn đoán (`"đây là mụn..."`, `"chính xác là..."`, `"không cần đi khám"`). | Bộ test đối kháng trong `dialogue/tests/test_safety_rag.py` chặn 100% các câu hỏi bẫy mới mà không gây báo nhầm trên đoạn kiến thức chuẩn. |
| **KH-W5** | **P1 — Xác suất Corticoid & Conformal** | `dialogue/engine.py`, `dialogue/data/questions.json` | Rà lại `SPLIT_FROM_ACNE` (`engine.py`) để ca `mun_corticoid` có biểu hiện giống `rosacea`/`khac` không bị kẹt ở `rosacea` khi người dùng xác nhận có dùng kem trộn + bùng phát sau ngừng kem; ghi rõ hoặc đồng bộ ngưỡng conformal lượt 0. | Thêm test ca giáp ranh `rosacea` vs `mun_corticoid` (M3 đoán `rosacea=0.85`, trả lời Có `kem_tron` + `ngung_kem` → `mun_corticoid` tăng lên nhóm khả năng cao). |

### 4.1. Danh sách chính xác 16 câu hỏi nhanh (Quick Prompts) từ Web gửi sang Chatbot Khoa

Các chuỗi dưới đây được định nghĩa cố định trong [`frontend/cadence.js`](../frontend/cadence.js) và điền sẵn vào ô `question` của `POST /api/scans/{id}/chat` khi người dùng bấm từ màn **Theo dõi 80/20**. Agent của Khoa có thể dùng trực tiếp làm bộ test đầu cuối cho `KH-W2`:

1. `"Chăm sóc da mụn hằng ngày nên giữ những bước cơ bản nào?"`
2. `"Làm sao chụp ảnh theo dõi da ít bị lệch ánh sáng nhất?"`
3. `"Những yếu tố nào dễ làm sai lệch kết quả theo dõi da?"`
4. `"Chăm sóc da mụn dịu nhẹ hằng ngày cần lưu ý gì?"`
5. `"Vì sao cần đợi nhiều tuần mới đánh giá được sự thay đổi của da?"`
6. `"Thói quen sinh hoạt nào hỗ trợ da mụn ổn định hơn?"`
7. `"Khi mụn đang giảm dần thì nên duy trì chăm sóc da thế nào?"`
8. `"Cách bảo vệ da để hạn chế vết thâm sau khi mụn xẹp?"`
9. `"Da đang xấu đi cần lưu ý gì khi chăm sóc hằng ngày?"`
10. `"Những dấu hiệu nào cho thấy nên đi khám bác sĩ da liễu sớm?"`
11. `"Thói quen nào dễ khiến mụn viêm bùng phát nặng hơn?"`
12. `"Bao lâu điều trị chưa đỡ thì nên đi khám lại bác sĩ?"`
13. `"Cần chuẩn bị thông tin gì trước buổi khám da liễu?"`
14. `"Những thói quen nào có thể làm chậm tiến triển của làn da?"`
15. `"Chăm sóc da mụn vùng hay nổi thế nào cho dịu nhẹ?"`
16. `"Khi nào nên đi khám bác sĩ da liễu để được tư vấn thêm?"`

*(Lưu ý: Câu 2, 3 liên quan cách chụp/theo dõi — nếu Khoa muốn bổ sung 1 đoạn ngắn về hướng dẫn tự theo dõi tại nhà vào `knowledge.json`, 16/16 nút sẽ đều có phản hồi trọn vẹn.)*

---

## 5. Phần D — Việc chung cả nhóm cần chốt trước Bảo vệ (PH7 → PH8 → PH10)

| Mã | Mức độ | Phụ trách | Nội dung chốt |
|---|---|---|---|
| **ALL-W1** | **P0 — Trước bảo vệ** | **Khang + Thọ + Khoa + Phúc** | Thu bộ **pilot ảnh điện thoại thật (`KG5/KG8/KG10`)** (tối thiểu 20–30 ảnh chính diện + 3 góc + cặp chụp cùng ngày có ký [`docs/khang/phieu-dong-y.md`](khang/phieu-dong-y.md)) để đo độ sụt hiệu năng thực tế và hiệu chỉnh ngưỡng `THRESHOLDS` trong [`backend/quality.py`](../backend/quality.py) + ngưỡng `backend/identity.py` (SFace/MediaPipe). Song song chạy pilot `KH10` 5–10 người thật cho Khoa. |
| **ALL-W2** | **P0 — Dựng link demo PH8** | **Phúc + Cả nhóm** | Chốt máy chủ / VPS dựng link demo **HTTPS** (bắt buộc HTTPS để camera Android/iOS chạy được):<br>- **Có Qwen3-4B:** cần `>= 8 GB RAM` (stack ~5,6–6,2 GB).<br>- **Không Qwen3-4B:** cần `>= 4 GB RAM` (stack ~2,0–2,5 GB; nút chọn đáp án và RAG vẫn chạy đầy đủ).<br>- Dùng `ACNE_COOKIE_SECURE=1`, `ACNE_ENABLE_EVALUATION=0`, `ACNE_LEGACY_MIGRATION=0`, `FORWARDED_ALLOW_IPS=<IP_proxy>` sau Caddy hoặc `cloudflared tunnel`. |

---

## 6. Lệnh kiểm chứng sau khi các bạn cập nhật (PowerShell 5.1, 1 worker)

```powershell
# Kiểm tra trọng số & lint toàn repo
.venv\Scripts\python.exe -m vision.install_models;
.venv\Scripts\python.exe -m ruff check .;
.venv\Scripts\python.exe scripts\lint_repo.py;

# Chạy toàn bộ test Web, Backend, Tracking & Dialogue
.venv\Scripts\python.exe -m pytest tests/backend tests/test_web_quality.py tests/test_chat_integration.py tests/tracking dialogue/tests -ra --basetemp=".pytest_cache/sync-check";

# Khi đã dựng Docker ở chế độ thật (ACNE_MODE=real, tạm bật ACNE_ENABLE_EVALUATION=1)
.venv\Scripts\python.exe -m vision.e2e_backend --url http://127.0.0.1:8000 --out runs\th12_e2e_real.json
```
