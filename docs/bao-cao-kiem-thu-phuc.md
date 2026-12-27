# Báo cáo kiểm thử tổng hợp và rà soát phần công việc của Phúc (PH1–PH10)

- **Ngày lập báo cáo:** 27/12/2026
- **Phạm vi mã nguồn kiểm thử:** commit `d4742c1` (nhánh làm việc tích hợp các nâng cấp ngày 26–27/12/2026: chụp 3 góc `32a7383`, M3 kết hợp DINOv2+CLIP `69100f0`, nhận mọi ảnh da mặt và lọc ảnh không phải da `217a2bc`, M2 huấn luyện lại & cắt khung mặt `0fe9a00`, M3 trộn DINOv2 tinh chỉnh `32f06b5`, thử nghiệm DINOv2-large `d4742c1`)
- **Môi trường chạy thực chứng:** Windows PowerShell 5.1, Python `.venv` (đã cài gói từ [backend/requirements-demo.txt](../backend/requirements-demo.txt) cùng `playwright`, `ruff`, `PyYAML`; **chưa cài** các gói ML như `onnxruntime`, `ultralytics`, `torch`, `scikit-learn`, `pandas`), Node.js/Vite trong [frontend/](../frontend/), Docker CLI `29.5.3-rd` / Compose `v5.1.4` (**Docker Engine đang tắt**).
- **Nguyên tắc trung thực & phạm vi minh họa:** Kết quả kiểm thử kỹ thuật xác nhận độ đúng của API, luồng người dùng, giao diện và đóng gói — **không thay thế đánh giá độ chính xác y khoa hay thẩm định lâm sàng**. Mọi lượt chạy trình duyệt trong báo cáo này thực hiện ở chế độ `demo` (số liệu minh họa tổng hợp, có nhãn `Bản demo` rõ ràng); phần cổng chất lượng ảnh và theo dõi dùng bộ phát hiện điểm mốc **MediaPipe thật** (`models/face_landmarker.task`) cùng dữ liệu ảnh tổng hợp. Không sử dụng ảnh người thật.

---

## 1. Tóm tắt điều hành và bảng trạng thái hoàn thành PH1–PH10

Phần mềm web do Phúc phụ trách (API FastAPI, SQLite, cổng chất lượng ảnh, giao diện React 19 + Vite, tích hợp mô hình, cấu hình Docker/CI) đã hoàn thiện toàn bộ chức năng lõi theo [phan-cong-va-du-lieu.md](phan-cong-va-du-lieu.md) và đã hấp thụ trọn vẹn các tính năng nâng cấp ngày 26–27/12/2026 (chụp 3 góc, lọc ảnh không phải da, lưu trữ 90 ngày, mã khôi phục phiên).

Tuy nhiên, tại thời điểm `d4742c1`, **chưa thể đóng nghiệm thu toàn bộ PH1–PH10** vì còn **4 điểm nghẽn thực tế**:
1. **Thiếu trọng số ngoài repo và gói ML trong `.venv`** để chạy kiểm chứng tích hợp đầy đủ ở chế độ `ACNE_MODE=real` (PH7).
2. **Docker Engine chưa bật và chưa có hạ tầng HTTPS công khai** (kèm thiếu `--proxy-headers` cho reverse proxy) để dựng link demo có camera hoạt động trên điện thoại (PH8).
3. **Chưa kiểm thử và quay video trên 2 điện thoại thật** (Chrome Android và Safari iOS) cho kịch bản nghiệm thu PH10.
4. **Một số lỗi mới phát hiện trong kiểm thử thực chứng** (nổi bật: CSP chặn font inline trên mọi trang, lệch số đếm demo 3 góc `19` vs `26` trên màn Theo dõi, `not_comparable()` bỏ sót chất lượng ảnh má trái/phải, `e2e_backend.py` hỏng trên môi trường sản phẩm vì `import pandas` và mặc định `ACNE_ENABLE_EVALUATION=0`, `format:check` fail CRLF trên Windows) cùng tài liệu PH9/PH10 đã cũ so với 6 commit ngày 26–27/12.

### Bảng tổng hợp trạng thái PH1–PH10

| Mã | Công việc (giờ kế hoạch) | Trạng thái | Tóm tắt bằng chứng thực chứng | Điểm còn mở / Điều kiện chặn |
|---|---|---|---|---|
| **PH1** | Chốt JSON/API spec, CSDL SQLite, phiên & khôi phục (6h) | **Đạt (còn 1 lưu ý nhỏ Windows)** | 326/326 test backend/web/tracking/dialogue pass; xác minh 22/22 kịch bản API (`session`, `recovery`/`recover`, `X-User` 1 lần, cookie `HttpOnly/SameSite/Secure`, CSP, xóa 3 ảnh, cô lập người dùng). | `delete_me` chưa bọc `OSError` khi tệp ảnh bị khóa trên Windows ([backend/access.py](../backend/access.py#L136-L148)). |
| **PH2** | Cổng chất lượng ảnh 2 mức & lọc da (6h) | **Đạt có điều kiện** | Kiểm chứng thật với `models/face_landmarker.task` (MediaPipe): đạt chính diện, chặn `not_turned`/`wrong_side`/`no_side_face`/`no_face`/`too_small`/`unreadable`, nhắc `close_up`. | Nhánh lọc da bằng CLIP chưa chạy thật vì thiếu `m3_ket_hop/m3.onnx` và `onnxruntime`; thiếu `try/except` quanh `skin_score`; ngưỡng vẫn là ngưỡng tạm chờ ảnh KG5. |
| **PH3** | Backend FastAPI, bản giả, luồng 3 góc & theo dõi (12h) | **Có lỗi cần sửa (P1)** | Luồng `POST /api/scans` 1 & 3 góc, xóa EXIF, chat/undo/409/0 tổn thương, `treatment`, `compare`, `progress`, `report` đều pass ở bộ test hiện có. | Phát hiện **3 lỗi thực chứng**: `not_comparable()` bỏ sót chất lượng ảnh má trái/phải, rò rỉ `delta_total`/`base_count` khi không so được, ca 3 góc 0 tổn thương còn giữ hộp `vision.lesions`; lệch đếm demo 3 góc (`19` vs `26`). |
| **PH4** | Màn hình Chụp ảnh (8h) | **Có lỗi cần sửa (P0/P1)** | Playwright xác minh camera bị từ chối, ảnh mẫu, chụp đủ 3 góc thật qua MediaPipe, `wrong_side` → **Lật ảnh** đạt, thu ảnh 18 MP → 2048 px, chặn HEIC & >50 MB, dừng camera khi rời màn. | Lỗi CSP font inline ở mọi trang; `.add-view` vùng chạm `21,7 px` (<44 px); bật "Đang điều trị" thiếu ngày khóa nút Lưu im lặng; `image.js` từ chối `.jpg` khi `file.type === ""`; `format:check` fail CRLF. |
| **PH5** | Màn hình Trò chuyện & Kết quả (10h) | **Đạt (còn lỗi CSP chung & sạn A11y)** | Xác minh `ScanPhoto` 3 góc, SVG khung tổn thương khớp tuyệt đối `0 px` sai lệch, phóng to/đóng chạm, ẩn/hiện khung, sàng lọc, quay lại 1 câu (`undo`), tải lại giữ lượt, 409 hai tab, nhãn tham khảo & demo rõ. | Ảnh hưởng từ lỗi CSP font; tương phản `:focus-visible` chưa đạt WCAG AA (2,74:1); màn trống thiếu `<h1>`; vết thâm chỉ đếm ở ảnh chính diện; `.view-tabs` xuống hàng `2+1` trên Desktop. |
| **PH6** | Màn hình Theo dõi, Lịch & Báo cáo (8h) | **Có lỗi cần sửa (P1)** | 0 tràn ngang trên 1366/412/390/320 px (12/12 trạng thái trên 320 px), tải `.ics` hợp lệ không PII, lọc tách `demo`/`thật`, dialog xóa 2 bước, xóa 1 lần (6→3 tệp) & xóa hết (3→0 tệp). | Lệch đếm demo 3 góc (`19` vs `26`) trên màn Theo dõi; `/api/report` gây lỗi 404 `/favicon.ico`; chưa kiểm chứng mở `.ics` và in PDF gốc trên Android/iOS thật. |
| **PH7** | Tích hợp dần mô hình thật (6h) | **Bị chặn môi trường + Có điểm lệch cần vá** | Đã kiểm toán toàn bộ mã tích hợp (0 import thiếu trong Docker), xác minh hành vi `ACNE_MODE=auto|real` (trả 503 khi thiếu mô hình), đúng thứ tự kênh màu BGR/RGB cho M3. | **Chặn:** thiếu 8 tệp M1/M2 (Thọ), `m3_ket_hop` 281 MB (Khang), Qwen3-4B (Khoa), E5 và gói ML trong `.venv`. **Lệch:** `e2e_backend.py` lỗi thiếu `pandas` & 404 mặc định; `weights_sha256` chỉ warning; `warm_up()` chưa gọi `m12.warm_up()`; phóng ảnh 2 lần 5,12×; chạy thừa M3 2 lần cho ảnh bên. |
| **PH8** | Triển khai Docker & Link Demo HTTPS (4h) | **Bị chặn Docker Engine + Có rủi ro P0 khi mở công khai** | `docker compose config --quiet` PASS; đã vá ~75% lỗi bảo mật P0/P1 cũ (non-root, digest, CSP/HSTS, WAL, rate-limit, khóa API đánh giá). | **Chặn:** Docker Engine đang tắt nên chưa build/run container. **Rủi ro P0 HTTPS:** thiếu `--proxy-headers`/`--forwarded-allow-ips`, chưa có HTTPS tunnel/proxy cho camera di động, RAM tăng lên ~5,6–6,2 GB, chưa giới hạn tài nguyên container & dung lượng ảnh. |
| **PH9** | Viết chương Thiết kế & Triển khai hệ thống (3h) | **Cần cập nhật lớn** | Đã có bản nền ngày 23/12 ở [bao-cao-tong-hop.md](bao-cao-tong-hop.md) Mục 4 và [thuyet-minh-cap-nhat.docx](thuyet-minh-cap-nhat.docx). | Đã cũ so với 6 commit ngày 26–27/12: thiếu chụp 3 góc, cổng ảnh 2 mức & lọc da CLIP, cấu hình M2/M3 mới, giới hạn không so được lịch sử giữa 2 phiên bản mô hình, RAM mới ~5,6–6,2 GB, chính sách 90 ngày & ma trận bảo mật. |
| **PH10** | Video demo & Kiểm thử trên điện thoại (4h) | **Chưa hoàn thành (mới đạt mô phỏng)** | Đã kiểm chứng toàn bộ 5 mốc 0–135s + 3 góc + 7 ca biên bằng Playwright trên Desktop, Android 412 px, iPhone 390 px và 320 px (0 `pageerror`). | **Chưa quay video và chưa thử trên Chrome Android + Safari iOS thật** (camera phần cứng trên HTTPS, ảnh HEIC gốc iOS, bàn phím ảo, mở `.ics`, in PDF, TalkBack/VoiceOver). Kịch bản Mục 5 cần bổ sung luồng 3 góc, lọc da và khôi phục phiên. |

---

## 2. Bằng chứng kiểm thử tự động đã chạy

Toàn bộ lệnh kiểm thử thực hiện ngày 27/12/2026 với 1 worker mặc định (tuân thủ `AGENTS.md`), không chỉnh sửa mã nguồn repo (`git status --short` giữ nguyên).

| STT | Phạm vi & Lệnh đã chạy | Chế độ | Kết quả | Pass / Fail / Skip / Error | Thời gian | Ghi chú thực chứng |
|---|---|---|---|---|---|---|
| 1 | Kiểm tra trọng số: `.venv\Scripts\python.exe -m vision.install_models` | Cục bộ | **EXIT 0** | 2 nhóm `CHẠY`, 2 nhóm `BỎ QUA` | 0,55s | Thiếu 8 tệp M1/M2 (Thọ) và `models/m3.onnx`; có sẵn `models/face_landmarker.task` (3,76 MB) & `vision/m3/weights/m3.onnx` (42,8 MB). |
| 2 | Lint Python: `.venv\Scripts\python.exe -m ruff check .` | Tĩnh | **PASS** | 0 lỗi | 1,56s | `All checks passed!` |
| 3 | Định dạng Python: `.venv\Scripts\python.exe -m ruff format --check vision data tests` | Tĩnh | **PASS** | 51/51 tệp đạt | 0,26s | `51 files already formatted` |
| 4 | Quét lỗi toàn repo: `.venv\Scripts\python.exe scripts\lint_repo.py` | Tĩnh | **PASS** | 0 error, 3 warning đã biết | 0,45s | 3 warning nằm ở `vision/m3/` (`data/build_dataset.py:193` F541, `train_finetune.py:93` F401, `train_head.py:261` F841); `backend/` sạch 100%. |
| 5 | Pytest web/backend/tracking/dialogue: `.venv\Scripts\python.exe -m pytest tests/backend tests/test_web_quality.py tests/test_chat_integration.py tests/tracking dialogue/tests -ra --basetemp=".pytest_cache/be-qa-web"` | `demo` + MediaPipe/Tracking/Dialogue thật | **PASS** | **326 pass**, 0 fail, **3 skip** | 34,04s (pytest 26,57s) | 3 skip do thiếu môi trường ngoài: `test_backend.py:145` (`test_real_modules`, thiếu trọng số `models/`), `dialogue/tests/test_safety_rag.py:32,41` (thiếu model E5). |
| 6 | Pytest lõi vision không cần trọng số: `pytest tests/test_core.py tests/test_conformal.py tests/test_face_window.py tests/test_install_models.py tests/realset/test_track_visits.py -ra` | Cục bộ | **PASS** | **25 pass**, 0 fail, **7 skip** | 12,03s (pytest 11,13s) | Skip: `test_face_window.py` (5 ca thiếu `torch`), `test_install_models.py` (2 ca thiếu `onnx`). |
| 7 | Pytest nhóm ML/mô hình (`tests/test_vision_integration.py`, `tests/m3`, `tests/test_service.py`, `tests/test_lesion_types.py`, `tests/test_predict_folder.py`, `tests/realset`, ...) | Yêu cầu gói ML | **FAIL / ERROR (thiếu gói ML)** | **34 pass**, **6 fail**, **17 skip**, **4 setup error** + **4 collect error** | 3,37s + 14,38s | Nguyên nhân duy nhất: `.venv` hiện chỉ cài bộ demo, thiếu `onnxruntime`, `ultralytics`, `torch`, `torchvision`, `timm`, `scikit-learn`, `pandas`, `requests`, `imagehash`, `onnx` (một số tệp test thiếu `pytest.importorskip`). |
| 8 | Kiểm thử tích hợp PH1–PH3 inline qua FastAPI `TestClient` (thư mục tạm, MediaPipe thật + `tests/data/face.jpg` + 3 góc tổng hợp) | `demo` + MediaPipe thật | **PASS + 3 probe lỗi biên** | **22/22 kịch bản đạt**; **3/3 probe tái hiện lỗi** | 12,00s | Xác minh đầy đủ phiên, recovery, cổng ảnh 3 góc, xóa EXIF, chat/undo/409/0 tổn thương, compare/treatment/report, xóa 3 tệp; tái hiện 3 lỗi biên (`not_comparable` 3 góc, rò số liệu, 0 tổn thương còn hộp). |
| 9 | Kiểm thử PH7 subprocess (B1–B4: `ACNE_MODE=auto\|real`, `M3_ONNX`, giả lập M3 7 lớp, kiểm tra `vision/e2e_backend.py`) | `auto` / `real` | **PASS (B1–B3, B4 HTTP) / FAIL (B4 import)** | B1–B3 khớp; B4 import lỗi | 26,00s | Xác nhận `real` trả 503 khi thiếu trọng số/thư viện; phát hiện `vision/e2e_backend.py` crash `ModuleNotFoundError: pandas` và gọi 3 route đánh giá trả 404 khi `ACNE_ENABLE_EVALUATION=0`. |
| 10 | Unit test Frontend: `npm.cmd test --prefix frontend` (`ux.test.jsx`) | Unit (Vitest) | **PASS** | **11/11 pass** | 3,59s (Vitest 0,96s) | Kiểm tra `fit()`, chặn HEIC/50 MB, `canType()`, ẩn phân độ khi 0 tổn thương, chưa kết luận ảnh cùng ngày. |
| 11 | Kiểm tra định dạng Frontend: `npm.cmd run format:check --prefix frontend` | Tĩnh (Prettier) | **FAIL** | 7 tệp fail | 1,47s | Fail trên 7 tệp sửa ở `32a7383` do Windows checkout CRLF trong khi `.prettierrc.json` mặc định LF và repo chưa có `.gitattributes` (xác minh `--end-of-line auto` pass 100%). |
| 12 | Build giao diện: `npm.cmd run build --prefix frontend` | Production bundle | **PASS** | Build thành công | 6,99s (Vite 4,88s) | Tạo `guide-*.webp` (123,89 kB), `index-*.js` (251,27 kB / gzip 80,21 kB), lazy chunk `Chat` (11,40 kB) & `History` (14,66 kB). Phát hiện Vite inline font `<4 kB` gây lỗi CSP. |
| 13 | Playwright sẵn có: `$env:BROWSER_CHANNEL = ""; .venv\Scripts\python.exe -m tests.web_demo` | `demo` (Chrome máy) | **PASS** | `Web flow OK` | 27,57s | Lưu ý PowerShell 5.1: gán `""` xóa biến môi trường nên `tests/web_flow.py:201` chạy Chrome cài sẵn. |
| 14 | Playwright mở rộng: **Desktop 1366×768**, **Android Pixel 7 (412×915)**, **iPhone 14 (390×844)**, **iPhone SE (320×568)** + **7 ca biên PH10** | `demo` + MediaPipe thật (Chrome mô phỏng) | **PASS chức năng & layout / có lỗi console & đếm demo** | **0 `pageerror`**; 0 tràn ngang 18/18 trạng thái; 6/7 ca biên pass | 44,56s | Xác minh 5 mốc PH10 0–135s, đủ 3 góc + `wrong_side`→Lật ảnh, ảnh 18 MP→2048 px, chặn >50 MB & `.heic`, mất mạng, 409 hai tab, recovery 32 ký tự, dừng camera. Phát hiện lỗi CSP font, 404 `/favicon.ico`, lệch đếm demo 3 góc (`19` vs `26`) và MIME rỗng. |
| 15 | Kiểm tra cấu hình Docker: `docker compose config --quiet` & `docker info` | Hạ tầng | **Compose PASS / Engine TẮT** | Compose EXIT 0; Engine lỗi pipe | <1s | Cấu hình `docker-compose.yml` hợp lệ; chưa build/run container được vì Docker Engine trên máy đang tắt. |

---

## 3. Chi tiết kết quả theo từng hạng mục phân công

### 3.1. PH1–PH3 — Hợp đồng API/JSON, CSDL SQLite, Cổng ảnh 2 mức & Backend FastAPI

- **PH1 (Phiên, CSDL, Khôi phục 90 ngày, Bảo mật API):**
  - `GET /api/health` chỉ đọc, không cấp cookie, kèm đủ header bảo mật (`Cache-Control: no-store`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, CSP).
  - `POST /api/session` cấp cookie `HttpOnly; SameSite=strict` (và cờ `Secure` trên HTTPS hoặc khi `ACNE_COOKIE_SECURE=1`), lưu dấu băm SHA-256 trong SQLite ([backend/db.py](../backend/db.py)), bật `WAL`, `foreign_keys`, `busy_timeout=5000`, `secure_delete`. Hỗ trợ nâng cấp `X-User` cũ đúng 1 lần, chặn truy cập không phiên (`401`) và yêu cầu `sec-fetch-site: cross-site` (`403`).
  - `POST /api/recovery` & `POST /api/recover`: tạo mã 32 ký tự dùng 1 lần có hạn 90 ngày; tạo mã mới tự hủy mã cũ (`400`); từ chối khôi phục vào phiên đã có lịch sử (`409`); khôi phục thành công trên phiên trống (`200`), thu hồi cookie cũ (`401`) và chặn dùng lại mã (`400`).
  - Dọn dữ liệu định kỳ sau 90 ngày (`purge_after`, chạy lúc khởi động và mỗi giờ, giữ nguyên hồ sơ cũ chưa có hạn lưu). `DELETE /api/scans/{id}` xóa đủ cả 3 tệp ảnh (`<id>.jpg`, `<id>_trai.jpg`, `<id>_phai.jpg`) và vô hiệu cache so sánh; `DELETE /api/users/me` xóa toàn bộ dữ liệu người dùng hiện tại nhưng giữ nguyên dữ liệu người dùng khác.
- **PH2 (Cổng chất lượng ảnh 2 mức & 3 góc với MediaPipe thật):**
  - Xác minh thực tế trên `models/face_landmarker.task`: ảnh chính diện đạt trả `ok=true, detector="mediapipe", metrics.view="chinh_dien"`; gửi ảnh chính diện vào ô `view="trai"` bị chặn `not_turned` (`blocking=true`); ảnh cận cảnh da ở ô chính diện được nhận kèm nhắc `close_up` (`ok=true, blocking=false, metrics.view=None`) nhưng ở ô `phai` bị chặn `no_side_face`; ảnh không phải da (`no_face`), hỏng (`unreadable`), quá nhỏ `<240 px` (`too_small`) và nhầm bên (`wrong_side`) đều bị chặn đúng quy tắc kèm thông báo tiếng Việt.
- **PH3 (Backend FastAPI, Lưu ảnh 3 góc, Hội thoại & Theo dõi):**
  - `POST /api/scans` đòi hỏi `consent=true` (`422` nếu thiếu), thu ảnh >2048 px và phóng ảnh <1024 px qua `fit_size()`, mã hóa lại JPEG chất lượng 90 để xóa sạch EXIF (đã xác minh chuỗi EXIF `SECRET_GPS_CAMERA` bị xóa hoàn toàn ở `GET /api/scans/{id}/image`).
  - Luồng 3 góc lưu nguyên tử (khi 1 ảnh bên lỗi như `wrong_side`, trả `422` kèm `detail.view="phai"` và không để lại tệp rác hay bản ghi DB), gộp số đếm không trùng vùng qua [backend/views.py](../backend/views.py) và chọn `severity_view`.
  - `POST /api/scans/{id}/chat` vượt qua đầy đủ các ca: sàng lọc, tranh chấp phiên bản `revision` (`409`), hoàn tác 1 lượt `undo=True` (và double-undo trả `409`), hoàn tất hội thoại, hỏi thêm kích hoạt `xac_nhan` cờ đỏ và khóa phiên (`409`) sau khi xác nhận `sot`, ca 0 tổn thương ẩn phân độ/M3 và cho hỏi chăm sóc chung.
  - `PUT /api/scans/{id}/treatment`, `POST /api/compare`, `GET /api/progress`, `GET /api/report` hoạt động đúng hợp đồng (chặn ngày tương lai, chặn so ngược thời gian/khác chế độ, cảnh báo khi khác số góc, xuất báo cáo HTML có nhãn `Bản demo`, câu tham khảo và mục `Cảnh báo từ hội thoại`).
  - **Lỗi phát hiện ở PH3 (xem chi tiết Mục 4):** `not_comparable()` bỏ sót chất lượng ảnh má trái/phải (`PROBE-1`), rò rỉ `delta_total`/`base_count`/`area_change` khi không so được (`PROBE-2`), ca 3 góc gộp ra 0 tổn thương vẫn giữ hộp `vision.lesions` (`PROBE-3`), và `treatment_date()` báo thông báo sai ngữ nghĩa khi `on_treatment=False` kèm ngày.

### 3.2. PH4–PH6 — Giao diện React 19, Luồng 3 góc, Mobile 320–412 px & Trợ năng (A11y)

- **Điểm mạnh đã kiểm chứng thực tế bằng Playwright & Vitest:**
  - Bộ unit test [frontend/ux.test.jsx](../frontend/ux.test.jsx) đạt **11/11**; bản dựng Vite tách lazy-loading cho `Chat` (11,40 kB) và `History` (14,66 kB), tự nén ảnh hướng dẫn sang `guide-*.webp` (123,89 kB).
  - **Không tràn ngang trên mọi kích thước di động:** `scrollWidth === innerWidth` trên **6/6 trạng thái ở Android Pixel 7 (412×915)** và **12/12 trạng thái ở iPhone 14 (390×844) & iPhone SE (320×568)**, bao gồm cả bên trong `<dialog>` (284/284 px trên 320 px), **0 `pageerror`**.
  - **Luồng 3 góc + Lật ảnh hoạt động mượt:** tải đủ 3 góc thật qua MediaPipe (`left_cheek.jpg` yaw 0,439, `right_cheek.jpg` yaw 0,412); thử tải nhầm má bị báo `wrong_side`, bấm nút **Lật ảnh** ([frontend/image.js](../frontend/image.js)) được kiểm tra lại và đạt; phóng to ảnh (`PhotoZoom`) hiển thị khung SVG tổn thương khớp tuyệt đối với ảnh (`dx=dy=dw=dh=0`).
  - **Nén ảnh & ca biên trình duyệt:** ảnh tổng hợp 18 MP (`4500×4000`, 1,62 MB) được `image.js` tự thu về `2048×1820` (3,73 MP, 629 KB) trước khi gửi `/api/quality` nên không bị backend chặn 16 MP; tệp `>50 MB` và `.heic` bị chặn ngay ở client kèm hướng dẫn đổi cài đặt iPhone (0 request tới máy chủ); khi mất mạng lúc lưu (`abort`), hiện thông báo `role="alert"`, nhả `busy` và thử lại thành công.
  - **Trợ năng tích cực:** 100% biểu tượng `lucide-react` v1.95 có `aria-hidden="true"` (0 SVG trang trí hở trên 22 màn kiểm toán); `aria-live="polite"` chỉ bọc bóng thoại trợ lý; tôn trọng `prefers-reduced-motion`; các màu chữ đạt chuẩn tương phản WCAG AA (`>= 4,5:1`: `--muted` 5,98:1, `.demo` 5,20:1, `.notice` 6,16:1, `.error` 6,35:1, `.primary` 7,26:1); tệp lịch `.ics` đúng RFC 5545 và không chứa PII.
- **Ảnh chụp màn hình bằng chứng (lưu trong thư mục brain của phiên kiểm thử `fe-qa`, không đưa vào repo):**
  - Desktop 1366×768: `desktop-3angle-capture.png`, `desktop-chat-3angle-result.png`
  - Android 412×915: `android-3angle-capture.png`, `android-chat-3angle.png`, `android-history-compare.png` (ghi nhận trực quan lỗi đếm demo 3 góc `19 tổn thương` vs `26 Còn lại`)
  - iPhone 14 (390×844) & iPhone SE (320×568): `iphone14-390-chat-capture.png`, `iphone-se-320-history.png`
- **Lỗi & sạn phát hiện ở PH4–PH6 (xem chi tiết Mục 4):** CSP chặn font inline `data:font/woff2`, lệch đếm demo 3 góc (`19` vs `26`), 404 `/favicon.ico` trên `/api/report`, vùng chạm `.add-view` `21,7 px`, tương phản `:focus-visible` 2,74:1, `format:check` fail CRLF, khóa nút Lưu im lặng khi thiếu ngày điều trị, MIME rỗng `.jpg`, và một số sạn A11y/touch trên di động.

### 3.3. PH7 — Tích hợp mô hình mới của Thọ, Khang, Khoa

#### Bảng đối chiếu tương thích giữa `backend/` + Docker và các mô hình cập nhật (`280b792..d4742c1`)

Kiểm tra AST toàn bộ tệp Python được `COPY` vào [backend/Dockerfile](../backend/Dockerfile) xác nhận **0 import cục bộ bị thiếu**; luồng 3 góc và lọc ảnh không phải da đã nối xuyên suốt, nhưng có **6 điểm lệch / rủi ro vận hành** cần xử lý trước khi chạy `ACNE_MODE=real`:

| Thành phần mô hình | Mức độ khớp với `backend/` & Docker | Bằng chứng (`file:line`) & Điểm lệch / Rủi ro vận hành |
|---|---|---|
| **M1 + M2 mới của Thọ** (`0fe9a00`: M2 train ảnh giả lập điện thoại xấu, cắt khung mặt 1,6×/1,8×, ngưỡng vết thâm 0,7) | **Khớp mã nguồn, còn 4 điểm lưu ý** | - Đã `COPY vision/face_window.py` ([backend/Dockerfile](../backend/Dockerfile#L26)); `backend/requirements.txt` đủ `ultralytics`, `onnxruntime`, `mediapipe`, `scikit-learn==1.10.0`.<br>- **Lệch 1:** [vision/service.py](../vision/service.py#L117) kiểm tra `weights_sha256` nhưng chỉ `log.warning`, **không chặn `ACNE_MODE=real`** và không báo trong `/api/health`.<br>- **Lệch 2:** Phóng ảnh nhỏ 2 lần liên tiếp — [backend/app.py](../backend/app.py#L141-L149) (`UPSCALE_SIDE=1024`) rồi `vision/m1_infer.py:32-37` (`max_upscale=2.0`) → ảnh 400 px bị phóng 5,12× lên 2048 px, tăng số tile M1 chưa đo tác động.<br>- **Lệch 3:** [backend/services.py](../backend/services.py#L105-L112) gọi `self.m12.predict(blank)` (0 nốt) thay vì `self.m12.warm_up()` ([vision/service.py](../vision/service.py#L237)), bỏ qua làm nóng `lesion_type_convnext_t.onnx` & `torchvision` (chậm thêm ~1,2s ở ảnh đầu: 4,6–4,7s vs 3,4–3,5s).<br>- **Lệch 4:** [backend/services.py](../backend/services.py#L91) không kiểm tra `service.fusion is not None` khi `ACNE_MODE=real`; `grade_fusion_logreg.pkl` dùng `pickle` phụ thuộc cứng `scikit-learn==1.10.0`. |
| **M3 mới của Khang** (`69100f0`, `217a2bc`, `32f06b5`, `d4742c1`: trộn 50% DINOv2+CLIP INT8 + 50% DINOv2 tinh chỉnh) | **Khớp runtime ONNX, cần đúng thư mục + đủ RAM** | - [backend/config.py](../backend/config.py#L14-L20) (`m3_paths`) ưu tiên: `M3_ONNX` → `models/m3_ket_hop/m3.onnx` + `m3_meta.json` bên cạnh → `models/m3.onnx` → `vision/m3/weights/m3.onnx` (42,8 MB EfficientNet-B3).<br>- **Không thiếu `timm`/`open_clip`/`transformers` lúc chạy!** Bản trộn 281 MB INT8 xuất thành 1 tệp ONNX duy nhất (nhúng sẵn chuẩn hóa CLIP & đầu ra `skin`); runtime chỉ cần `onnxruntime + Pillow + numpy`. *(Bản DINOv2-large ở `d4742c1` chỉ là kết quả thử nghiệm CV, không triển khai vì nặng gấp 3,5×.)*<br>- **Điểm gãy 1 (bẫy `m3_meta.json`):** Nếu có `models/m3_ket_hop/m3.onnx` (224 px) nhưng thiếu `m3_meta.json` đi kèm, `config.py` rơi về `vision/m3/weights/m3_meta.json` (300 px) → `M3Service` ném `ValueError`.<br>- **Điểm gãy 2 (tăng RAM ~+1 GB):** [vision/m3/service.py](../vision/m3/service.py#L44) đặt `session.disable_quant_qdq=1` giải nén INT8→FP32 lúc nạp → tệp 281 MB phình lên **~1,05 GB RAM**, nâng container `app` từ ~1 GB lên **~2,0–2,5 GB** và tổng stack gồm `reader` lên **~5,6–6,2 GB RAM** (mức 4,6 GB trong [backend/README.md](../backend/README.md#L49) đã lỗi thời).<br>- **Điểm gãy 3:** [vision/install_models.py](../vision/install_models.py#L49-L61) chưa kiểm tra `models/m3_ket_hop/`, SHA-256 M3 mới hay đầu ra `skin`; `/api/health` chưa phân biệt đang chạy `m3_ket_hop` hay EfficientNet-B3 dự phòng. |
| **Lọc ảnh không phải da** (`217a2bc`) | **Đã nối trọn vẹn (phụ thuộc `m3_ket_hop`)** | - Đã nối đủ `POST /api/quality` & `POST /api/scans` → `quality.inspect_upload(..., vision.looks_like_skin)` → [backend/services.py](../backend/services.py#L115-L121) (`SKIN_MIN=0.7`) → [vision/m3/service.py](../vision/m3/service.py#L57) (`skin_score`, kênh màu BGR→RGB khớp `vision/m3/backbone.py`).<br>- **Rủi ro:** Nếu chạy bản dự phòng EfficientNet-B3 (không có output `skin`), hệ thống âm thầm rơi về lọc màu YCrCb (ngưỡng 15%) kém chính xác hơn nhiều; `looks_like_skin` chưa bọc `try/except` quanh `skin_score(bgr)`. |
| **Chụp 3 góc & Tracking** (`32a7383`) | **Đã nối trọn vẹn, còn 2 điểm yếu** | - Đã nối đủ FE→BE→Vision→Tracking→DB/Purge (`tracking/canonical_face.json` đã `COPY` ở [backend/Dockerfile](../backend/Dockerfile#L25)).<br>- **Điểm yếu 1:** [backend/app.py](../backend/app.py#L251) gọi `predict(p)` (gồm cả M3) cho **cả 3 ảnh** trong khóa toàn cục `INFERENCE`, dù [backend/views.py](../backend/views.py#L63-L67) bỏ kết quả M3 ảnh bên khi ảnh chính có tổn thương → tốn thừa ~4,2–4,8s CPU và giữ khóa `INFERENCE` **14–39 giây/lượt 3 góc**.<br>- **Điểm yếu 2:** `not_comparable()` bỏ sót chất lượng ảnh má trái/phải. |
| **Hội thoại, Reader (Qwen3-4B) & RAG (E5)** | **Khớp kiến trúc & Docker** | - E5 đặt tại `/opt/e5` ([backend/Dockerfile](../backend/Dockerfile#L17-L19)) tách khỏi volume `/models`; `dialogue/rag.py` có lock thread-safe; `docker-compose.yml` (`-np 2`) khớp `BoundedSemaphore(2)` ở [backend/access.py](../backend/access.py#L155).<br>- `vision/e2e_backend.py`: hỏng trên môi trường sản phẩm vì `import pandas` ở dòng 18, gặp 404 khi `ACNE_ENABLE_EVALUATION=0`, gửi ảnh ACNE04 >16 MP chưa thu nhỏ (khiến `th12_e2e.json` chỉ đạt 18/22) và chưa có ca kiểm thử 3 góc/chat/recovery. |

#### Kết quả thực chứng PH7 trong môi trường hiện tại (B1–B4)

- **B1 (`ACNE_MODE=auto`, `M3_ONNX=vision/m3/weights/m3.onnx`):** Do `.venv` chưa cài `ultralytics` và `onnxruntime`, cả hai module tự rơi về bản giả có cảnh báo trong log (`m1_m2="gia", m3="gia", demo=true, ok=true`).
- **B2 (`ACNE_MODE=real` trên `.venv` thiếu gói/trọng số):** `/api/health` trả `ok=false, demo=false, m1_m2="loi", m3="loi"`; `POST /api/scans` và `POST /vision/predict` đều từ chối bằng **HTTP 503** và không tạo bản ghi/tệp rác.
- **B3 (giả lập `M3Service` nạp thật 7 lớp khi M1/M2 vẫn thiếu):** `ACNE_MODE=auto` ghép đủ 7 lớp của M3 nhưng vẫn gắn cờ `demo=true` và `vision.mock=true` (trung thực nhãn demo); `ACNE_MODE=real` vẫn khóa ở **HTTP 503** vì chưa đủ M1/M2.
- **B4 (`vision/e2e_backend.py`):** Xác nhận lỗi `ModuleNotFoundError: No module named 'pandas'` khi import, và cả 3 endpoint đánh giá (`/vision/predict`, `/dialogue/step`, `PUT /api/scans/{id}/dialogue`) đều trả **404** dưới cấu hình mặc định `ACNE_ENABLE_EVALUATION=0`.

#### Danh sách chính xác từng tệp trọng số cần nhận để chạy `ACNE_MODE=real`

| STT | Tệp đích (tính từ gốc repo) | Người bàn giao | Nguồn | Trạng thái trên máy | Dung lượng | Xác minh SHA-256 bắt buộc |
|---|---|---|---|---|---|---|
| 1 | `models/m1_lesion_yolo11s.onnx` | Thọ | Kaggle private `tranminhtho/acne-track-models` (bản 27/12/2026) hoặc `tho-models.zip` | **Thiếu** | ~37–40 MB | Theo `SHA256SUMS.txt` trong gói |
| 2 | `models/m1_postprocess.json` | Thọ | Như trên | **Thiếu** | <1 KB | Theo `SHA256SUMS.txt` |
| 3 | `models/m1_hayashi.json` | Thọ | Như trên | **Thiếu** | <1 KB | Theo `SHA256SUMS.txt` |
| 4 | `models/m2_grade_convnext_t.onnx` | Thọ | Như trên (bản 27/12 `0fe9a00`) | **Thiếu** | ~110–115 MB | Tiền tố `9ceff195489b09f1` (`vision/config.yaml:90`) |
| 5 | `models/m2_conformal.json` | Thọ | Như trên | **Thiếu** | <1 KB | Tiền tố `14152bfd7ba49395` (`vision/config.yaml:92`) |
| 6 | `models/lesion_type_convnext_t.onnx` | Thọ | Như trên | **Thiếu** | ~110–115 MB | Theo `SHA256SUMS.txt` |
| 7 | `models/grade_fusion_logreg.pkl` | Thọ | Như trên (bản 27/12) | **Thiếu** | ~1 KB | Tiền tố `bd4f4c5a0981d04d` (`vision/config.yaml:93`) |
| 8 | `models/grade_fusion_conformal.json` | Thọ | Như trên (bản 27/12) | **Thiếu** | <1 KB | Tiền tố `0ad9dbacfe453079` (`vision/config.yaml:94`) |
| 9 | `models/SHA256SUMS.txt` | Thọ | Như trên | **Thiếu** | ~1 KB | Dùng với `install_models --from-dir` |
| 10 | `models/face_landmarker.task` | Công khai (MediaPipe) | `python -m tracking.download_models` | **Đã có** | 3,76 MB | Kiểm tra tồn tại |
| 11 | `models/m3_ket_hop/m3.onnx` *(ưu tiên)* | Khang | Bàn giao trực tiếp từ Khang (bản trộn 50/50 27/12, có `skin`) | **Thiếu** | **281 MB** (hoặc 189 MB bản 26/12) | Bản 27/12: `68cff292a376dc655f6d6806f1aad3a15534e3dbb1adf1afa7c109e328827bcb` |
| 12 | `models/m3_ket_hop/m3_meta.json` *(bắt buộc kèm #11)* | Khang | Đi kèm #11 (`size=224`, `qhat=0.5917`) | **Thiếu** | ~1 KB | Phải cùng đợt xuất với #11 |
| 13 | `models/m3.onnx` *(dự phòng nếu chưa có #11–#12)* | Khang | Chép từ `vision/m3/weights/m3.onnx` có sẵn trong repo | **Chưa chép vào `models/`** | 42,8 MB | `install_models --m3 vision/m3/weights/m3.onnx` *(không có CLIP `skin`)* |
| 14 | `models/qwen3-4b-v2/acne-reader-qwen3-4b-q4km.gguf` | Khoa | Kaggle private `phannhatdangkhoa/acne-reader-qwen3-4b-model` | **Thiếu** | **~2,5 GB** | Bắt buộc nếu bật dịch vụ `reader` |
| — | `/opt/e5/{model.onnx, tokenizer.json}` | Tự động trong Docker | [backend/Dockerfile](../backend/Dockerfile#L17-L18) (HuggingFace commit `761b726d...`) | Tự động khi build Docker | ~118 MB | Không cần tải tay cho Docker |

*Tổng dung lượng thư mục `models/`: khoảng **3,1 GB** nếu đủ cả Qwen3-4B (RAM máy chạy khuyến nghị **>= 8 GB**, lý tưởng **12–16 GB**), hoặc khoảng **560 MB** nếu chạy `--no-deps app` không có `reader` (RAM container `app` khoảng **2,0–2,5 GB**).*

### 3.4. PH8 — Kiểm toán Docker, Compose, CI & Bảo mật mở Link Demo HTTPS

- **Thực trạng máy kiểm thử:** `Docker 29.5.3-rd` (Rancher Desktop) & `Docker Compose v5.1.4` đã cài; `docker compose config --quiet` **PASS (`EXIT=0`)**, đúng ánh xạ `./models:/models:ro,z`, `./backend/data:/data:z`, `user: 1000:1000`, `ports: 127.0.0.1:8000:8000`. Tuy nhiên `docker info` không kết nối được `npipe:////./pipe/docker_engine` nên **chưa dựng và chạy kiểm chứng container thực tế**.
- **Các lỗi bảo mật/Docker từ đợt rà soát trước đã được vá tốt (~75%):**
  1. Đã chặn decompression bomb (Pillow allowlist + 16 MP), giới hạn `max_length=500`, khóa `_DETECT_LOCK`, và tắt mặc định các API đánh giá (`ACNE_ENABLE_EVALUATION=0`).
  2. Đã tách `GET /api/health` chỉ đọc + cache `ReaderHealth` 15s, tách `POST /api/session`, xoay `user_id` cho `X-User` 1 lần, thêm hạn 90 ngày và mã khôi phục 1 lần.
  3. Đã yêu cầu `Depends(user)` cho `/api/quality` & `/dialogue/read`, thêm middleware `Limits` (quota IP, semaphore 4 ảnh / 2 reader, `bounded_receive` chặn stream vượt dung lượng).
  4. Đã chuyển `backend/Dockerfile` & `dialogue/Dockerfile` sang non-root `USER app` (uid 1000), ghim digest `@sha256` cho base image & `llama.cpp:server`, sửa `--chmod=644` và ghim commit SHA cho E5, dùng `.dockerignore` kiểu allowlist, bỏ `pytest`/`transformers` khỏi `backend/requirements.txt`.
  5. Đã bật SQLite WAL, thêm CSP/HSTS, tách `report-print.js`, ẩn đường dẫn hệ thống trong lỗi thiếu landmark, thêm job `docker` (--network none) + `vitest` + `prettier` + `scripts/lint_repo.py` vào `.github/workflows/tests.yml`.
- **Những rủi ro còn mở — đặc biệt quan trọng khi dựng Link Demo HTTPS công khai:**
  1. **Thiếu `--proxy-headers` và `--forwarded-allow-ips` ([backend/Dockerfile](../backend/Dockerfile#L32)):** Khi chạy sau Caddy / Nginx / Cloudflare Tunnel, `request.client.host` luôn là IP của proxy → **toàn bộ người dùng demo dùng chung 1 quota rate-limit** (30 phiên/phút, 60 ảnh/phút), chỉ cần vài người thử đồng thời là gặp `429`; đồng thời `request.url.scheme` luôn là `"http"` nên không phát sinh HSTS và sẽ mất cờ `Secure` cho cookie nếu quên đặt `ACNE_COOKIE_SECURE=1`.
  2. **Camera di động bắt buộc HTTPS:** Ghi chú `BIND=0.0.0.0` qua HTTP LAN ở [docker-compose.yml](../docker-compose.yml#L3) không dùng được camera trên Chrome Android và Safari iOS (trình duyệt chặn `getUserMedia` trên origin không phải `localhost`/`https://`) và truyền ảnh khuôn mặt không mã hóa. Bắt buộc giữ `BIND=127.0.0.1` và đi qua Cloudflare Tunnel / Caddy HTTPS.
  3. **Bẫy bind-mount tệp `.gguf` ([docker-compose.yml](../docker-compose.yml#L10)):** Nếu chưa tải `acne-reader-qwen3-4b-q4km.gguf` mà chạy `docker compose up -d`, Docker tự tạo thư mục rỗng trùng tên tệp và làm `reader` crash-loop.
  4. **Tài nguyên & ổn định trên máy chủ công khai:** `docker-compose.yml` chưa có `mem_limit`, `cpus`, `pids_limit`, `healthcheck`, `cap_drop: [ALL]`, `no-new-privileges`, `read_only`, mạng `internal: true` hay `user:` non-root cho `reader`. Chưa giới hạn số lần chụp/người dùng hay dung lượng `DATA_DIR/images`; `GET /api/progress` & `GET /api/report` không đi qua `Limits`; 1 lượt 3 góc giữ khóa `INFERENCE` 14–39s nên proxy cần timeout đọc tối thiểu `120s`.
  5. **Đánh giá dịch vụ `reader` (Qwen3-4B) khi mở demo công khai:** Tốn ~3,6 GB RAM, 4 luồng CPU, 5–15s/câu (chỉ 2 slot `-np 2`). Chỉ bật khi máy chủ có **>= 8 GB RAM** (khuyến nghị >= 12–16 GB RAM, >= 4 vCPU); nếu VPS 4 GB RAM thì chạy `--no-deps app` (người dùng vẫn trả lời bằng nút chọn và quy tắc cờ đỏ hoạt động đầy đủ).
  6. **Bảo mật & chuỗi cung ứng còn mở:** `pickle.loads` ([vision/service.py](../vision/service.py#L146)) và `torch.load` thiếu `weights_only=True` ([vision/service.py](../vision/service.py#L185), CWE-502); `/docs`, `/redoc`, `/openapi.json` mở công khai; ảnh & SQLite lưu thô trên host (cần `chmod 700 backend/data` trên Linux); chưa kiểm tra `sha256sum` E5 sau khi tải trong Dockerfile; `.github/workflows/tests.yml` thiếu `permissions: contents: read` và chưa ghim SHA actions.

### 3.5. PH9 — Rà soát khoảng trống và đề xuất cập nhật tài liệu

Đối chiếu [bao-cao-tong-hop.md](bao-cao-tong-hop.md) (Mục 4 PH9, ngày 23/12), [thuyet-minh-cap-nhat.docx](thuyet-minh-cap-nhat.docx) (23/12), [frontend/README.md](../frontend/README.md) và [backend/README.md](../backend/README.md) với mã nguồn `d4742c1`:

| Hạng mục | Tài liệu hiện tại (23–24/12) | Thực tế mã nguồn (`d4742c1`, 27/12) | Nội dung cần bổ sung / cập nhật vào PH9 |
|---|---|---|---|
| **Chụp 3 góc & Lật ảnh** (`32a7383`) | Chỉ mô tả 1 ảnh chính diện; chưa có tab góc, nút Lật ảnh hay so sánh đa góc | `Capture.jsx`/`views.jsx`: 3 tab (`chinh_dien` bắt buộc, `trai`/`phai` tùy chọn) + **Lật ảnh** (`image.js`). `views.py` gộp không trùng vùng, lưu `<id>_trai.jpg`/`<id>_phai.jpg`, trần multipart `/api/scans` = 31 MiB; `History` so cùng góc qua `compare_views` | Bổ sung sơ đồ/quy tắc gộp 3 góc (`severity_view`, M3 fallback, cảnh báo khác số góc); nêu rõ giới hạn **vết thâm mới đếm trên ảnh chính diện** ([frontend/ScanPhoto.jsx](../frontend/ScanPhoto.jsx#L23)) và thời gian xử lý tăng tuyến tính theo số ảnh dưới `INFERENCE` lock. Đồng bộ hộp thoại Trợ giúp ([frontend/main.jsx](../frontend/main.jsx#L257)) và [frontend/README.md](../frontend/README.md). |
| **Cổng ảnh 2 mức & Lọc ảnh không phải da** (`217a2bc`) | Chỉ nêu kiểm tra chất lượng chung | `quality.py`: tách `blocking: true/false` (Chặn vs Nhắc) và `checks[].warn`; nới nhận ảnh nghiêng/cận cảnh (`close_up`, 284/292 ảnh ACNE04). Khi không thấy mặt, gọi đầu ra `skin` của CLIP (ngưỡng `0,7`), rơi về YCrCb nếu dùng M3 dự phòng. `fit_size` phóng ảnh `<1024 px`. `not_comparable()` khóa kết luận diễn tiến (`status=null`) khi ảnh mờ/nhỏ/xa/thiếu mặt/khác góc (cache `version:4`) | Thêm bảng Chặn vs Nhắc, cơ chế lọc da CLIP vs fallback màu da (ghi nhận giới hạn chưa phân biệt da tay/lưng), cơ chế phóng ảnh 1024 px và điều kiện khóa so sánh theo dõi. |
| **Cấu hình mô hình M2 & M3 mới** (`69100f0`, `0fe9a00`, `32f06b5`) | Ghi M3 = EfficientNet-B3 (macro-F1 0,629); chưa có M2 bản mới; RAM ghi 4,6 GB | `m3_paths` ưu tiên `models/m3_ket_hop/m3.onnx` (281 MB, trộn 50% DINOv2+CLIP INT8 + 50% DINOv2 tinh chỉnh; CV 86,6%/0,836, test 84,7%/0,818, `qhat=0,5917`), dự phòng 43 MB. M2 mới train ảnh giả lập điện thoại xấu (+5,6 điểm % TB 8 kiểu), cắt khung mặt riêng (1,6×/1,8×), ngưỡng vết thâm 0,7, `weights_sha256`. Backend có luồng nền `warm_up`. RAM thực tế tăng lên **~5,6–6,2 GB** | Cập nhật tên mô hình, dung lượng tệp & RAM thực tế (~5,6–6,2 GB có Qwen; ~2,0–2,5 GB không Qwen); nêu trung thực giới hạn (tập test M3 đã xem nhiều lần, độ phủ M2 giảm 89,4%, mức Nặng 77,8%, ảnh SCIN 60%, **không so sánh được lịch sử chụp giữa phiên bản mô hình cũ và mới**). |
| **Lưu trữ 90 ngày, Bảo mật & UX** | Mục 4 nêu ngắn gọn cookie, recovery và 409 | SQLite `WAL` + `secure_delete`, `purge_after` 90 ngày (dọn mỗi giờ, giữ hồ sơ cũ), `CSP`/`HSTS`/`Sec-Fetch-Site`, rate-limit theo IP + semaphore, khóa mặc định API đánh giá (`ACNE_ENABLE_EVALUATION=0`), `ACNE_LEGACY_MIGRATION`, `ACNE_COOKIE_SECURE`. UI thêm `undo` 1 lượt, giới hạn 60 tin, lọc `demo`/`thật`, dialog xóa 2 bước, chặn HEIC, bắt buộc ngày điều trị `<= hôm nay`, `PhotoZoom` | Bổ sung bảng biến môi trường triển khai, ma trận bảo vệ dữ liệu 90 ngày và ghi rõ yêu cầu bắt buộc HTTPS + reverse proxy (`--proxy-headers`) khi mở demo cho điện thoại. |

**Đề xuất khung đoạn bổ sung cho Mục 4 (PH9) của [bao-cao-tong-hop.md](bao-cao-tong-hop.md):**
1. *Luồng chụp 3 góc và cổng chất lượng 2 mức:* trình bày 3 góc (`chinh_dien` bắt buộc, `trai`/`phai` tùy chọn) kèm nút Lật ảnh, bảng phân tách Chặn vs Nhắc, lọc ảnh không phải da bằng đầu ra `skin` của CLIP (fallback YCrCb khi thiếu `m3_ket_hop`), phóng ảnh nhỏ về 1024 px và quy tắc gộp không đếm trùng vùng (`backend/views.py`) cùng điều kiện khóa so sánh `not_comparable()`.
2. *Tích hợp cấu hình mô hình cập nhật 27/12/2026:* ghi rõ thứ tự nạp `m3_ket_hop/m3.onnx` (281 MB) → `m3.onnx` (43 MB), cơ chế làm nóng nền lúc khởi động, yêu cầu RAM cập nhật (~2,0–2,5 GB cho `app`, ~5,6–6,2 GB khi kèm `reader` Qwen3-4B), và **cảnh báo không so sánh chéo lịch sử giữa hai phiên bản mô hình M1/M2 khác nhau**.
3. *Quản lý phiên, quyền riêng tư và triển khai công khai:* tóm tắt bảng biến môi trường (`ACNE_MODE`, `ACNE_COOKIE_SECURE`, `ACNE_ENABLE_EVALUATION`, `ACNE_LEGACY_MIGRATION`), thời hạn tự dọn 90 ngày cho bản ghi mới, mã khôi phục 1 lần, bảo mật HTTP/rate-limit, và yêu cầu bắt buộc HTTPS qua reverse proxy khi chạy trên điện thoại thật.

### 3.6. PH10 — Kiểm thử giao diện và kịch bản quay video trên 2 điện thoại thật

#### Khoảng trống cần cập nhật vào Mục 5 (PH10) của [bao-cao-tong-hop.md](bao-cao-tong-hop.md)

1. **Bổ sung luồng 3 góc & Lật ảnh:** Kịch bản hiện chỉ có 1 ảnh chính diện; cần thêm kiểm thử chuyển tab `Má trái`/`Má phải`, báo lỗi `wrong_side`/`not_turned` → bấm **Lật ảnh** để đạt, chuyển tab góc trong `ScanPhoto`/`History`, và cảnh báo khi 2 lần chụp khác số góc. *(Lưu ý: nút `Dùng ảnh mẫu` chỉ hiển thị ở tab `Ảnh chính` tại [frontend/Capture.jsx](../frontend/Capture.jsx#L267), nên nếu quay luồng 3 góc chế độ demo cần chép sẵn 2 ảnh mẫu tổng hợp quay trái/phải vào thư viện ảnh máy.)*
2. **Bổ sung ca cổng ảnh 2 mức & lọc ảnh không phải da:** Thử ảnh đồ vật/cảnh (chặn `no_face`), ảnh cận cảnh/hơi nghiêng (`Ảnh dùng được` có cảnh báo vàng, lưu được nhưng bị khóa so sánh `not_comparable`), 2 ảnh chính khác góc mặt, ảnh `<240 px` (chặn) vs `240–479 px` (nhắc).
3. **Bổ sung ca khôi phục phiên & chính sách 90 ngày (ngoài video):** Tạo mã trong Trợ giúp, khôi phục trên tab ẩn danh có lịch sử trống, kiểm tra lỗi 409 trên phiên có lịch sử và 400 với mã đã dùng; tuyệt đối không quay mã khôi phục trong video.
4. **Bổ sung ca điều trị, 0 tổn thương, cờ đỏ khẩn cấp, đụng độ 409 hai tab và `<dialog>` iOS.**
5. **Điều chỉnh điều kiện HTTPS và bố cục thời lượng 110–135s:** Nêu rõ điều kiện tiên quyết **bắt buộc dùng link HTTPS** để thử camera trên Android/iOS; chuyển cảnh *"mở camera hướng vật mẫu rồi rời màn hình chụp để chứng minh camera dừng"* lên đoạn 0–20s (hoặc tách thành cảnh riêng) thay vì đặt ở đoạn 110–135s vốn đang đứng ở màn Theo dõi.

#### Phân tách: Đã kiểm chứng trên Chrome mô phỏng (Playwright) vs Bắt buộc thử & quay trên 2 điện thoại thật

| Nhóm kiểm thử | Đã kiểm chứng bằng Playwright (Chrome mô phỏng) | Bắt buộc thực hiện & ghi biên bản trên Chrome Android + Safari iOS thật |
|---|---|---|
| **Bố cục, tràn ngang, nút bấm, dialog** | Đã kiểm chứng 1366×768, 412×915, 390×844, 320×568 (0 tràn ngang, 0 `pageerror`). | Xác nhận bàn phím ảo Android/iOS không che ô nhập chat/mã khôi phục; thanh địa chỉ Safari (`dvh`), tai thỏ & Home indicator không cắt `.photo-dialog` hay footer. |
| **Camera phần cứng & quyền HTTPS** | Giả lập `NotAllowedError` và camera ảo; xác nhận `track.readyState` chuyển `live`→`ended` khi rời màn chụp. | **Bắt buộc link HTTPS thật** (Cloudflare Tunnel / Caddy). Thử cả 2 nhánh: từ chối quyền & cấp quyền camera trước (hướng vào vật mẫu/tờ giấy, không quay mặt người thật), xác nhận đèn/chỉ báo camera tắt ngay khi chuyển tab và kiểm tra ảnh selfie có cần bấm **Lật ảnh** hay không. |
| **Ảnh HEIC gốc iOS & ảnh 12–48 MP** | Thử tệp giả `.heic` (chặn client) và JPEG 18 MP tổng hợp (`image.js` nén về `2048×1820`). | Chọn ảnh **HEIC gốc chụp từ Camera iPhone** (xem Safari tự chuyển JPEG hay trả `image/heic` để hiện hướng dẫn) và ảnh 12–48 MP thật từ máy xem canvas trên Safari iOS có thiếu RAM không. |
| **Phóng to ảnh, khung SVG & cử chỉ chạm** | Xác nhận `tap()` mở/đóng `.photo-dialog`, khung SVG khớp `0 px` sai lệch. | Kiểm tra cuộn xuyên nền khi mở `<dialog>` trên Safari iOS (chưa có `overscroll-behavior: contain`) và độ nhạy chạm (double-tap zoom khi chưa có `touch-action: manipulation`). |
| **Tải lịch `.ics` & In/Lưu PDF** | Xác nhận tải `.ics` đúng RFC 5545, mở `/api/report?demo=true` và `/report-print.js` 200 OK. | Mở trực tiếp `nhac-chup-anh.ics` vào **Google Calendar (Android)** và **Apple Calendar (iOS)**; thử hộp thoại in/lưu PDF gốc của Android & iOS (kiểm tra bố cục in và nhãn minh họa). |
| **Mất mạng & Trình đọc màn hình** | Mô phỏng `abort` `/api/scans`, đụng độ 409 hai tab, audit ARIA tự động. | Bật Chế độ máy bay khi bấm Lưu rồi bật mạng thử lại; lướt bằng **TalkBack (Android)** và **VoiceOver (iOS)** qua bảng chất lượng, nút `ảnh má trái`/`ảnh má phải`, hội thoại và dialog xóa. |

#### Checklist thực hành PH10 trên 2 điện thoại thật cho Phúc

1. **Chuẩn bị trước khi quay (thực hiện riêng cho Chrome Android và Safari iOS):**
   - [ ] Chạy ứng dụng chế độ `ACNE_MODE=demo` sau link **HTTPS** (xem Runbook Mục 5), mở cửa sổ ẩn danh/phiên mới sạch cookie.
   - [ ] Bật chế độ Không làm phiền (tắt thông báo cá nhân). Ghi biên bản: tên máy, phiên bản OS, phiên bản trình duyệt, ngày thử, mã commit (`d4742c1` hoặc commit sau khi vá lỗi), trạng thái `reader` (`tat`/`that`).
   - [ ] Chép sẵn ảnh mẫu tổng hợp vào máy (chính diện; thêm ảnh tổng hợp quay trái/phải nếu quay 3 góc; 1 ảnh HEIC chụp vật mẫu để thử ngoài video). **Tuyệt đối không quay mặt người thật, không để lộ mã khôi phục 32 ký tự trong video, luôn giữ nhãn `Bản demo` trong khung hình.**
2. **Quay video 5 mốc (135 giây):**
   - [ ] **0–20 giây:** Mở link HTTPS → từ chối quyền camera → xác nhận thông báo lỗi và bấm **Dùng ảnh mẫu** → xác nhận chưa lưu khi chưa tích đồng ý. *(Quay 1 cảnh riêng khi cấp quyền camera hướng vào vật mẫu rồi chuyển tab sang **Theo dõi** để chứng minh đèn/luồng camera tắt ngay.)*
   - [ ] **20–45 giây:** Xem bảng kiểm chất lượng đạt → đọc thông báo cookie & lưu 90 ngày → tích đồng ý & bấm **Lưu và trò chuyện** → chạm phóng to ảnh, kiểm tra khung màu và chạm **Đóng ảnh** → thử nút **Ẩn đánh dấu / Hiện đánh dấu**.
   - [ ] **45–80 giây:** Trả lời màn sàng lọc → trả lời 1 câu phân biệt → bấm **Quay lại câu trước** → tải lại trang xác nhận còn đúng lượt đã lưu → hoàn tất hội thoại (nếu bật `reader` Qwen thì kiểm tra thêm bước xác nhận thông tin trích xuất).
   - [ ] **80–110 giây:** Lưu ảnh mẫu lần hai trong ngày *(lưu ý: nếu quay luồng 3 góc ở bản demo, cần vá lỗi `P1-1` lệch đếm 19 vs 26 trước khi quay)* → mở **Theo dõi**, xác nhận trạng thái `"Chưa đủ thời gian đánh giá"` và mở **Chi tiết theo vùng mặt** → mở **Báo cáo tổng hợp** kiểm tra bản in có nhãn minh họa.
   - [ ] **110–135 giây:** Bấm **Nhắc chụp** → **Tải lịch nhắc** (`.ics`) → xóa 1 lần chụp (qua dialog xác nhận 2 bước) → bấm **Xóa toàn bộ dữ liệu**, xác nhận lịch sử trống → dọn tệp `.ics`/PDF và sự kiện lịch thử trên máy.
3. **Kiểm thử bổ sung ngoài video (ghi Pass/Fail + mã bước nếu lỗi):**
   - [ ] Ảnh HEIC gốc chụp từ iPhone, ảnh 12–48 MP từ camera thật, ảnh vật mẫu không phải da (nếu có M3 mới).
   - [ ] Tạo mã khôi phục trong Trợ giúp → xóa cookie → khôi phục trên phiên trống (xác nhận phiên cũ mất quyền, mã không dùng lại được).
   - [ ] Bật Chế độ máy bay khi bấm Lưu → nhận lỗi rõ ràng → bật lại mạng và lưu lại thành công.
   - [ ] Mở `.ics` trong Google Calendar / Apple Calendar; thử TalkBack (Android) & VoiceOver (iOS); thử 2 tab cùng sửa 1 lượt chat trả 409.

---

## 4. Danh sách đầy đủ lỗi, lệch hợp đồng và rủi ro phát hiện mới

### 4.1. Mức P0 — Cần sửa ngay trước khi mở link demo HTTPS hoặc quay video PH10

| Mã | Hạng mục | Vị trí (`file:line`) | Bằng chứng tái hiện | Hướng khắc phục đề xuất |
|---|---|---|---|---|
| **P0-1** | **CSP chặn font inline `data:font/woff2` trên mọi trang** | [backend/app.py](../backend/app.py#L119), [frontend/vite.config.js](../frontend/vite.config.js#L25) | Playwright ghi nhận `console.error` vi phạm CSP ở mọi lần tải trang (Desktop, Android, iPhone) do Vite inline subset `Manrope Variable` `cyrillic-ext` (3.689 B < ngưỡng 4.096 B) thành `data:font/woff2` trong CSS, trong khi CSP đặt `default-src 'self'` không có `font-src`. | Đặt `build: { copyPublicDir: false, assetsInlineLimit: 0 }` trong [frontend/vite.config.js](../frontend/vite.config.js#L25) (ưu tiên hơn nới CSP); đồng thời cân nhắc chỉ nạp subset `latin` + `vietnamese` để giảm ~140 kB font thừa. |
| **P0-2** | **Thiếu `--proxy-headers` / `--forwarded-allow-ips` & rủi ro triển khai HTTPS công khai** | [backend/Dockerfile](../backend/Dockerfile#L32), [backend/access.py](../backend/access.py#L182), [docker-compose.yml](../docker-compose.yml#L3), [docker-compose.yml](../docker-compose.yml#L17) | Uvicorn chạy `CMD ["uvicorn", ...]` không đọc `X-Forwarded-For`/`X-Forwarded-Proto`. Sau Caddy/Nginx/Cloudflare Tunnel: toàn bộ khách demo dùng chung 1 quota IP (dễ chạm 429), mất HSTS, và mất cờ `Secure` cho cookie nếu quên `ACNE_COOKIE_SECURE=1`. Ngoài ra gợi ý `BIND=0.0.0.0` HTTP LAN trong `docker-compose.yml` khiến Android/iOS chặn camera. | Giữ `BIND=127.0.0.1`, bắt buộc dựng qua HTTPS (Caddy/Cloudflare Tunnel) với `ACNE_COOKIE_SECURE=1`, `ACNE_LEGACY_MIGRATION=0`, `ACNE_ENABLE_EVALUATION=0`; bổ sung `--proxy-headers --forwarded-allow-ips=<IP_proxy>` (không dùng `*` khi lộ cổng trực tiếp) hoặc cấu hình rate-limit + HSTS trực tiếp ở tầng proxy. |
| **P0-3** | **`not_comparable()` bỏ sót chất lượng ảnh má trái/phải** | [backend/app.py](../backend/app.py#L407-L419) | **PROBE-1 (`be-qa`):** Lần chụp 3 góc có ảnh chính diện nét nhưng `image_left` chỉ 300×300 (`quality.views.trai.issues = ["too_small"]`, không chặn); `POST /api/compare` vẫn trả `status="on_dinh"` thay vì khóa so sánh, dù toàn bộ số đếm `ma_trai` lấy từ ảnh nhỏ/mờ (M1 đếm thiếu ~50%). | Duyệt thêm `s["quality"].get("views", {}).get(v, {}).get("issues", [])` cho mọi góc `v` nằm trong tập `common` khi kiểm tra `{"blurry", "too_small", "too_far"}`. |

### 4.2. Mức P1 — Nên sửa trước khi tích hợp thật (PH7) và nghiệm thu nhóm

| Mã | Hạng mục | Vị trí (`file:line`) | Bằng chứng tái hiện | Hướng khắc phục đề xuất |
|---|---|---|---|---|
| **P1-1** | **Lệch số đếm 3 góc trong chế độ Demo trên màn Theo dõi (`19` vs `26`)** | [backend/services.py](../backend/services.py#L24-L45), [backend/views.py](../backend/views.py#L48-L54), `tracking/compare.py:160-169` | Ảnh `android-history-compare.png` (`fe-qa`): 2 lần chụp 3 góc demo hiển thị **19 tổn thương** ở ảnh & biểu đồ nhưng khối so sánh ngay dưới báo **26 Còn lại** (`Trán 3, Má trái 8, Má phải 11, Mũi 0, Cằm 4`) do `mock_vision()` gán `region` ngẫu nhiên không khớp tọa độ `box` mà `compare_views()` phân lại theo `FaceFrame`. | Sinh `region` trong `mock_vision()` nhất quán với tọa độ `box` (hoặc gán theo khung mặt/ảnh), tránh gây hoang mang khi quay video demo 3 góc ở PH10. |
| **P1-2** | **`not_comparable()` rò rỉ số liệu chênh lệch và chạy so sánh tốn CPU thừa** | [backend/app.py](../backend/app.py#L422-L454) | **PROBE-2 (`be-qa`):** So ảnh chính diện với ảnh nghiêng (`trai`) vẫn chạy xong `compare()` rồi chỉ xóa `status/new/healed/persisted`, để lọt `delta_total=0.0`, `base_count=19`, `new_count=19`, `area_change=0.0` và 6 cảnh báo căn chỉnh thừa. | Kiểm tra `not_comparable(base, scan)` **trước** khi gọi `compare()`/`compare_views()`, hoặc xóa sạch các trường số đo chênh lệch (`delta_total`, `area_change`, `redness_change`) và tránh nối cảnh báo thừa khi đã kết luận không so sánh được. |
| **P1-3** | **`vision/e2e_backend.py` lỗi `pandas`, gặp 404 mặc định và chưa phủ luồng mới** | [vision/e2e_backend.py](../vision/e2e_backend.py#L18), dòng 72/121/185 | **B4 (`be-qa`):** Import `pandas` ở đầu tệp làm crash ngay trên môi trường không cài `pandas`; gọi `/vision/predict`, `/dialogue/step`, `PUT /dialogue` đều trả **404** khi `ACNE_ENABLE_EVALUATION=0`; gửi ảnh ACNE04 >16 MP chưa thu nhỏ (làm `th12_e2e.json` fail 4/22); chưa test 3 góc, `POST /chat`, `recovery`, `treatment`, `compare`. | Chuyển `import pandas as pd` vào trong hàm `acne04()`, ghi rõ yêu cầu `ACNE_ENABLE_EVALUATION=1` ở docstring/README, thu ảnh ACNE04 về <=2048 px khi gửi `/api/scans`, và bổ sung ca kiểm thử 3 góc + `POST /api/scans/{id}/chat` + `recovery`. |
| **P1-4** | **`weights_sha256` chỉ warning không chặn `real` & thiếu kiểm tra `fusion`** | [vision/service.py](../vision/service.py#L117), [backend/services.py](../backend/services.py#L91) | Khi nạp nhầm gói trọng số Thọ cũ, `VisionService` chỉ ghi `log.warning`, `/api/health` vẫn báo `ok=true, m1_m2="that"`; thiếu `grade_fusion_logreg.pkl` cũng không bị `ACNE_MODE=real` chặn. | Ở chế độ `ACNE_MODE=real`, từ chối khởi động (hoặc đánh dấu `ok=false` / xuất cảnh báo trong `/api/health`) khi `stale_weights` khác rỗng hoặc `service.fusion is None`; đồng thời xuất loại M3 đang chạy (`m3_ket_hop` có `skin` hay dự phòng) trong `/api/health`. |
| **P1-5** | **Phóng ảnh nhỏ 2 lần lên 5,12× & chạy thừa M3 cho ảnh bên dưới khóa `INFERENCE`** | [backend/app.py](../backend/app.py#L141-L149), [backend/app.py](../backend/app.py#L251), `vision/m1_infer.py:32-37` | Ảnh 400 px bị `fit_size` phóng lên 1024 px rồi `m1_infer` phóng tiếp 2× lên 2048 px (5,12×). Ở lượt 3 góc, `app.py` gọi cả M3 trên `trai` và `phai` dù `views.py:63-67` bỏ kết quả đó khi ảnh chính có nốt → tốn thừa ~4,2–4,8s CPU và giữ khóa `INFERENCE` 14–39s. | Thống nhất một điểm phóng ảnh nhỏ (tránh phóng kép) và chỉ chạy M3 cho ảnh bên khi ảnh chính có 0 tổn thương; đặt timeout proxy >= 120s. |
| **P1-6** | **`Vision.warm_up()` chưa gọi `self.m12.warm_up()`** | [backend/services.py](../backend/services.py#L105-L112), [vision/service.py](../vision/service.py#L237) | Gọi `self.m12.predict(blank)` trên ảnh trống (0 tổn thương) không kích hoạt `lesion_type_convnext_t.onnx` và `torchvision` → ảnh thật đầu tiên chậm thêm ~1,2s (4,6–4,7s so với 3,4–3,5s theo `docs/tho/nang-cap-truoc-ban-ket.md`). | Gọi `self.m12.warm_up()` thay cho `self.m12.predict(blank)` trong `Vision.warm_up()`. |
| **P1-7** | **`looks_like_skin()` thiếu `try/except` quanh `m3.skin_score()`** | [backend/services.py](../backend/services.py#L115-L121) | Nếu phiên ONNX của `m3_ket_hop` gặp lỗi lúc kiểm tra ảnh không thấy mặt trong `/api/quality` hoặc `/api/scans`, yêu cầu trả `500` thay vì xử lý lỗi sạch. | Bọc `try/except Exception` ghi log và trả fallback an toàn hoặc ném `503` nhất quán với `predict()`. |
| **P1-8** | **Thiếu bảo vệ tài nguyên, hardening container & bẫy mount `.gguf` trong Docker Compose** | [docker-compose.yml](../docker-compose.yml#L7-L20), [backend/access.py](../backend/access.py#L171), [vision/service.py](../vision/service.py#L146), [vision/service.py](../vision/service.py#L185) | Thiếu `mem_limit`/`cpus`/`pids_limit`/`healthcheck`/`cap_drop: [ALL]`/`no-new-privileges`/non-root cho `reader`; chạy `up -d` khi thiếu `.gguf` tạo thư mục rỗng làm `reader` crash-loop; chưa giới hạn số scan/dung lượng ổ đĩa; `GET /api/progress`/`/api/report` bỏ qua `Limits`; `pickle.loads` & `torch.load` chưa dùng JSON / `weights_only=True`. | Bổ sung giới hạn tài nguyên, `healthcheck` và hardening trong `docker-compose.yml`; kiểm tra tồn tại `.gguf` trước khi chạy full stack; áp quota nhẹ cho `GET /api/progress`/`/api/report` và hạn mức scan/user khi mở công khai; phối hợp Thọ thay `grade_fusion_logreg.pkl` sang JSON (đã có trong [ban-giao-mo-hinh.md](ban-giao-mo-hinh.md)). |
| **P1-9** | **`npm run format:check` FAIL 7 tệp trên Windows** | `frontend/.prettierrc.json`, repo thiếu `.gitattributes` | Chạy đúng lệnh trong [frontend/README.md](../frontend/README.md) trả EXIT 1 trên 7 tệp sửa ở `32a7383` do Windows checkout CRLF; xác minh `--end-of-line auto` pass 100%. | Thêm `.gitattributes` ép `* text=auto eol=lf` (hoặc cấu hình Prettier nhất quán trên Windows/Linux). |
| **P1-10** | **Vùng chạm `.add-view` dưới 44 px & tương phản `:focus-visible` chưa đạt WCAG AA** | `frontend/app.css:49,894-903`, [frontend/Capture.jsx](../frontend/Capture.jsx#L314) | Đo thực tế trên Playwright: nút `ảnh má trái`/`ảnh má phải` chỉ `72,5×21,7 px` & `78,6×21,7 px` (<44 px); `:focus-visible` màu `#69a98f` đạt tương phản 2,74:1 trên `#fff` và 2,58:1 trên `#f7f9f5` (<3,0:1 WCAG SC 1.4.11). | Đổi `.add-view` thành chip/nút có `min-height: 44px` hoặc vùng đệm đủ rộng; đổi màu outline `:focus-visible` sang `#17624d` (đạt 7,26:1). |
| **P1-11** | **Khóa nút Lưu im lặng khi bật "Đang điều trị" nhưng chưa chọn ngày** | [frontend/Capture.jsx](../frontend/Capture.jsx#L341-L372) | Tích *"Tôi đang điều trị mụn"* + *"Tôi đồng ý..."* nhưng để trống ngày khiến nút *"Lưu và trò chuyện"* bị vô hiệu hóa không có giải thích. | Thêm ghi chú bắt buộc `(bắt buộc)` hoặc dòng nhắc inline rõ ràng ngay cạnh trường `Ngày bắt đầu điều trị`. |
| **P1-12** | **`image.js` từ chối tệp `.jpg` có MIME rỗng (`file.type === ""`)** | [frontend/image.js](../frontend/image.js#L12) | Một số trình duyệt OEM/Android trả `file.type === ""` cho tệp chọn từ trình quản lý tệp; dòng 12 chặn ngay dù dòng 11 đã kiểm tra đuôi tệp cho `.heic/.heif`. | Cho phép fallback kiểm tra đuôi `.jpg`/`.jpeg`/`.png`/`.webp` khi `file.type === ""` (vẫn xác thực lại bằng `image.decode()` và kiểm tra trên máy chủ). |
| **P1-13** | **Trang `/api/report` gây lỗi 404 `/favicon.ico`** | [backend/app.py](../backend/app.py#L566) | Khi mở báo cáo ở tab mới, trình duyệt tự yêu cầu `/favicon.ico` trả 404 (`console.error`). | Thêm `<link rel="icon" href="/mark.svg">` vào `<head>` của template HTML trong `report()`. |

### 4.3. Mức P2 — Cải thiện độ bền, đồng bộ công cụ và trải nghiệm (UX / A11y)

| Mã | Hạng mục | Vị trí (`file:line`) | Chi tiết & Đề xuất |
|---|---|---|---|
| **P2-1** | **Ca biên 3 góc + 0 tổn thương còn giữ hộp `vision.lesions`** | [backend/views.py](../backend/views.py#L41-L56), [backend/app.py](../backend/app.py#L179-L189) | **PROBE-3 (`be-qa`):** Ảnh chính chỉ có nốt ở `ma_trai` nhưng ảnh `trai` có 0 nốt → tổng `counts_by_type = 0`, hội thoại báo *"Chưa phát hiện tổn thương"*, nhưng `vision["lesions"]` vẫn giữ 1 khung vẽ trên ảnh chính. Cần lọc hoặc ghi chú rõ sự khác biệt giữa khung ảnh đơn và tổng gộp. |
| **P2-2** | **Lệch kịch bản `install_models.py` & thiếu `pytest.importorskip` ở nhóm test ML** | [vision/install_models.py](../vision/install_models.py#L49-L61), `tests/test_vision_integration.py:28-34`, `tests/m3/*`, `tests/realset/*` | `install_models.py` báo `CHẠY` test M3 mà không kiểm tra `onnxruntime`, yêu cầu `models/m3.onnx` (lệch fallback `config.py`), chưa kiểm tra `models/m3_ket_hop/` và thiếu `m2_grade_convnext_t.onnx`. Nhiều test ML thiếu `pytest.importorskip(...)` nên trả `ERROR` thay vì `SKIP` trên `.venv` demo. |
| **P2-3** | **Chi tiết backend nhỏ trên Windows & ngữ nghĩa lỗi điều trị** | [backend/app.py](../backend/app.py#L219-L222), [backend/access.py](../backend/access.py#L136-L148) | `PUT /api/scans/{id}/treatment` với `on_treatment=False` kèm ngày quá khứ báo lệch *"Ngày bắt đầu điều trị phải trùng hoặc trước ngày chụp"*; `delete_me()` chưa bắt `OSError` khi tệp bị khóa trên Windows như `purge_expired()`. |
| **P2-4** | **Chuỗi cung ứng & công khai tài liệu OpenAPI** | [backend/Dockerfile](../backend/Dockerfile#L17-L18), [backend/app.py](../backend/app.py#L99), `.github/workflows/tests.yml` | Nên xác minh `sha256sum` E5 sau khi tải trong Dockerfile; tắt `/docs`/`/redoc` ở môi trường demo công khai; thêm `permissions: contents: read` và ghim SHA action trong CI; dọn `requirements-khang.txt` lỗi thời và đồng bộ lệnh trong `dialogue/README.md:8`. |
| **P2-5** | **Đồng bộ chữ 3 góc, A11y & Web Interface Guidelines trên Mobile/Desktop** | [frontend/main.jsx](../frontend/main.jsx#L257), [frontend/Chat.jsx](../frontend/Chat.jsx#L189), [frontend/Capture.jsx](../frontend/Capture.jsx#L252), [frontend/ScanPhoto.jsx](../frontend/ScanPhoto.jsx#L19-L30), `frontend/app.css`, `frontend/history.css` | - Đồng bộ chữ Trợ giúp (`main.jsx:257`) & `frontend/README.md` theo luồng 3 góc; sửa `alt` tab bên (`Capture.jsx:252`), `label="Ảnh đã lưu"` (`ScanPhoto.jsx:30`), bảo vệ `v.views?.[view] \|\| v` (`ScanPhoto.jsx:19`).<br>- Bổ sung `<h1>` trên màn Trò chuyện trống/lỗi, gắn `role="alert"`/`role="status"` còn thiếu (`Capture.jsx:292`, `main.jsx:273`, `History.jsx:445,545`), thêm skip-link & `aria-label` cho `<nav>`, chữ trạng thái khi đang tạo/nhập mã khôi phục.<br>- Bổ sung `overscroll-behavior: contain` cho `dialog`, `touch-action: manipulation`, `-webkit-tap-highlight-color: transparent`, `env(safe-area-inset-bottom)`, `font-variant-numeric: tabular-nums`, và tinh chỉnh `.view-tabs` khỏi xuống hàng `2+1` trên Desktop. |

---

## 5. Lộ trình và Runbook thực thi ngay cho Phúc (PH7 → PH8 → PH10 → PH9)

Toàn bộ lệnh dưới đây viết cho **Windows PowerShell 5.1** (dùng `;`, không dùng `&&`), chạy tại thư mục gốc của kho mã nguồn (repo).

### Giai đoạn 0 — Thứ tự ưu tiên vá lỗi (khuyến nghị trước khi chạy demo/quay video)
1. **Vá nhanh P0 & P1 ảnh hưởng trực tiếp tới PH8 và PH10:** `P0-1` (CSP font inline), `P0-2` (`--proxy-headers` khi mở công khai), `P0-3` (`not_comparable` 3 góc), `P1-1` (đếm demo 3 góc 19 vs 26 nếu quay video 3 góc), `P1-13` (404 `/favicon.ico`), `P1-9` (`.gitattributes` LF).
2. **Vá P1 cho PH7 khi có trọng số thật:** `P1-3` (`e2e_backend.py`), `P1-4` (kiểm tra `stale_weights`/`fusion`), `P1-5` (tránh phóng kép & chạy thừa M3 2 lần), `P1-6` (`m12.warm_up()`), `P1-7` (`try/except` trong `looks_like_skin`).

### Giai đoạn 1 — Nhận và xác minh trọng số (PH7)

```powershell
# 1a. Tải gói M1/M2 bản 27/12/2026 của Thọ (hoặc dùng --zip tho-models.zip nếu nhận trực tiếp)
kaggle datasets download tranminhtho/acne-track-models -p models --unzip;
# .venv\Scripts\python.exe -m vision.install_models --zip tho-models.zip;

# 1b. Chép bản M3 dự phòng vào models/ và kiểm tra SHA-256 gói Thọ
# Yêu cầu: KHÔNG xuất hiện "CẢNH BÁO trọng số không cùng phiên bản"
.venv\Scripts\python.exe -m vision.install_models --from-dir models;

# 1c. Đặt gói M3 mới của Khang (281 MB, bản 27/12 có CLIP skin) vào models\m3_ket_hop\
# PHẢI có đủ cả m3.onnx lẫn m3_meta.json cùng đợt xuất
Test-Path models\m3_ket_hop\m3_meta.json;
(Get-FileHash models\m3_ket_hop\m3.onnx -Algorithm SHA256).Hash.ToLower();
# Kỳ vọng: 68cff292a376dc655f6d6806f1aad3a15534e3dbb1adf1afa7c109e328827bcb

# 1d. Tải model đọc chữ Qwen3-4B của Khoa (chỉ chạy nếu máy/VPS có >= 8 GB RAM)
kaggle datasets download phannhatdangkhoa/acne-reader-qwen3-4b-model -p models\qwen3-4b-v2 --unzip;
Test-Path models\qwen3-4b-v2\acne-reader-qwen3-4b-q4km.gguf
```

### Giai đoạn 2 — Bật Docker Engine, build và kiểm chứng PH7 ở chế độ `real`

```powershell
# 2a. Mở Rancher Desktop / Docker Desktop, đợi engine sẵn sàng
docker info;
docker compose config --quiet;
New-Item -ItemType Directory -Force backend\data | Out-Null;

# 2b. Dựng và chạy chế độ THẬT trên localhost (tạm bật evaluation để chạy e2e_backend)
$env:ACNE_MODE = "real";
$env:ACNE_ENABLE_EVALUATION = "1";
$env:ACNE_COOKIE_SECURE = "0";
$env:ACNE_LEGACY_MIGRATION = "0";
$env:BIND = "127.0.0.1";

# Nếu có đủ Qwen3-4B và máy >= 8 GB RAM:
docker compose up -d --build;
# Nếu KHÔNG có Qwen hoặc RAM <= 4 GB (tránh Docker tạo thư mục rỗng thay file .gguf):
# docker compose up -d --build --no-deps app;

# 2c. Kiểm tra log nạp mô hình (không cảnh báo sai phiên bản M2, không lỗi M3) và health
docker compose logs --tail 80 app;
Invoke-RestMethod http://127.0.0.1:8000/api/health | ConvertTo-Json -Depth 4;
# Kỳ vọng: ok=true, demo=false, mode="real", modules.m1_m2="that", modules.m3="that"

# 2d. Xác minh đúng file m3_ket_hop có đầu ra `skin` đang chạy trong container
docker compose exec app python -c "from backend import config; from vision.m3.service import M3Service; s = M3Service(config.M3_ONNX, config.M3_META); print(config.M3_ONNX, [o.name for o in s.sess.get_outputs()])";
# Kỳ vọng: /models/m3_ket_hop/m3.onnx ['probs', 'skin']

# 2e. Chạy kiểm thử tích hợp TH12 (cần pandas trên môi trường chạy script hoặc sau khi vá P1-3)
.venv\Scripts\python.exe -m vision.e2e_backend --url http://127.0.0.1:8000 --out runs\th12_e2e_docker_new.json
```

### Giai đoạn 3 — Mở Link Demo **HTTPS** an toàn cho điện thoại (PH8)

```powershell
# 3a. Khóa API đánh giá, bật Cookie Secure, tắt legacy X-User, chỉ nghe trên 127.0.0.1
# Chọn "demo" khi quay video PH10 (rõ nhãn Bản demo), hoặc "real" khi trình diễn mô hình thật
$env:ACNE_MODE = "demo";          # đổi thành "real" khi đã có đủ trọng số & cần trình diễn thật
$env:ACNE_ENABLE_EVALUATION = "0";
$env:ACNE_COOKIE_SECURE = "1";
$env:ACNE_LEGACY_MIGRATION = "0";
$env:BIND = "127.0.0.1";
docker compose up -d --no-deps --force-recreate app;
# (Nếu chạy chế độ thật kèm Qwen: docker compose up -d --force-recreate;)

# 3b. Xác minh API đánh giá đã bị khóa (phải trả 404)
Invoke-RestMethod http://127.0.0.1:8000/api/health | ConvertTo-Json -Depth 4;
try { Invoke-WebRequest -Method Post http://127.0.0.1:8000/vision/predict } catch { $_.Exception.Response.StatusCode.value__ };
# Kỳ vọng: 404

# 3c. Mở link HTTPS cho Chrome Android & Safari iOS (chọn 1 trong 2)
# Cách A (nhanh nhất trên Windows để quay PH10/demo):
cloudflared tunnel --url http://127.0.0.1:8000
# Cách B (VPS Linux có tên miền riêng, tự cấp Let's Encrypt + HSTS + timeout dài):
# caddy reverse-proxy --from demo.<ten-mien> --to 127.0.0.1:8000
```

*Sau khi kết thúc buổi demo hoặc quay video PH10:* tắt tunnel (`Ctrl+C`) và dừng container bằng `docker compose down` để không giữ dữ liệu thử trên máy chủ.

### Giai đoạn 4 — Quay video & kiểm thử 2 điện thoại thật (PH10) rồi chốt tài liệu (PH9)

1. Mở link HTTPS vừa tạo trên **Chrome Android** và **Safari iOS**, thực hiện đúng checklist ở Mục 3.6, lưu 2 video + biên bản (ghi rõ máy, OS, trình duyệt, commit, kết quả từng bước và thời điểm lỗi nếu có) ở thư mục ngoài kho Git.
2. Cập nhật đồng bộ 4 tài liệu theo bảng ở Mục 3.5: [bao-cao-tong-hop.md](bao-cao-tong-hop.md) (Mục 4 PH9 & Mục 5 PH10), [thuyet-minh-cap-nhat.docx](thuyet-minh-cap-nhat.docx), [frontend/README.md](../frontend/README.md) và [backend/README.md](../backend/README.md) (cập nhật mức RAM ~5,6–6,2 GB và các lưu ý 3 góc/HTTPS).

---

## 6. Ghi nhận các kỹ năng (Skills) đã áp dụng

Trong quá trình kiểm thử thực chứng, kiểm toán và biên soạn báo cáo này, nhóm kiểm thử đã đọc và áp dụng đúng các bộ kỹ năng cục bộ và toàn cục theo yêu cầu:
- **`fastapi-templates`** ([.agents/skills/fastapi-templates/SKILL.md](../.agents/skills/fastapi-templates/SKILL.md)): kiểm toán cấu trúc router, dependency injection, upload, mã lỗi HTTP và hợp đồng dữ liệu FastAPI.
- **`python-testing-patterns`** ([.agents/skills/python-testing-patterns/SKILL.md](../.agents/skills/python-testing-patterns/SKILL.md)): tổ chức kiểm thử pytest cô lập bằng thư mục tạm, 1 worker mặc định, tách bạch kiểm thử đơn vị với kiểm thử tích hợp và ghi nhận rõ các ca `skip`/`error` thiếu phụ thuộc ML.
- **`vercel-react-best-practices`** ([.agents/skills/react-best-practices/SKILL.md](../.agents/skills/react-best-practices/SKILL.md)), **`frontend-design`** ([.agents/skills/frontend-design/SKILL.md](../.agents/skills/frontend-design/SKILL.md)), **`webapp-testing`** ([.agents/skills/webapp-testing/SKILL.md](../.agents/skills/webapp-testing/SKILL.md)) và **`web-design-guidelines`**: kiểm thử trình duyệt Playwright đa kích thước (1366/412/390/320 px), kiểm toán tương phản màu WCAG AA, vùng chạm >=44 px, ARIA/live-region và hành vi dialog trên thiết bị di động.
- **`security-review`** (kèm `infrastructure/docker.md`): kiểm toán Docker non-root, digest, bind-mount, reverse proxy HTTPS (`--proxy-headers`), cookie `Secure`/`SameSite`, rate-limit, CWE-502 (`pickle`/`torch.load`) và quyền riêng tư dữ liệu 90 ngày.
- **`code-review-excellence`**: phân loại mức độ ưu tiên P0/P1/P2 dựa trên bằng chứng tái hiện cụ thể (`file:line`), cân bằng giữa ghi nhận điểm mạnh và đề xuất hướng sửa khả thi.
