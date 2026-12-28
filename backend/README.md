# backend/: API, cổng chất lượng ảnh, tiền xử lý và tích hợp (phần của Phúc)

Phần này ghép 3 module thành sản phẩm: ảnh (camera eKYC 3 góc hoặc tải hàng loạt 1–3 ảnh) → cổng chất lượng + kiểm duyệt cùng khuôn mặt 2 tầng + tiền xử lý OpenCV bảo toàn lâm sàng → M1/M2 (Thọ) + M3 (Khang) → hội thoại (Khoa) → theo dõi & phiếu khám (Khang + Phúc).
Frontend nằm ở [frontend/](../frontend/README.md); backend phục vụ luôn bản dựng frontend và tài nguyên MediaPipe nội bộ.

## Chạy ứng dụng

Bản React dùng Vite. Xem [cách chạy demo trên máy](../README.md#chạy-bản-web-trên-máy-cá-nhân) hoặc [hướng dẫn frontend](../frontend/README.md) để dựng lại giao diện. FastAPI dùng một worker. Ở chế độ phát triển, Vite chuyển tiếp các yêu cầu API đến cổng 8000.

Docker tự dựng giao diện (bao gồm 4 tệp MediaPipe WASM trong `dist/assets/mediapipe/`) và đóng gói backend. Trên Linux, tạo trước thư mục `backend/data` và cấp quyền ghi cho UID/GID chạy container (mặc định 1000:1000). Khi chạy đầy đủ với trọng số bên dưới, đặt `ACNE_MODE=real` rồi chạy `docker compose up -d --build`. Để chạy demo trên PowerShell mà không khởi động dịch vụ đọc tin nhắn, dùng các lệnh sau:

```powershell
$env:ACNE_MODE = "demo"
docker compose up -d --build --no-deps app
```

Dùng `docker compose down` khi muốn tắt. Trang web mặc định mở ở [localhost:8000](http://localhost:8000). Tài liệu API tại [/docs](http://localhost:8000/docs).

### Mở HTTPS cho điện thoại Android/iOS (reverse proxy)

Camera trực tiếp trên điện thoại **bắt buộc** chạy qua HTTPS (hoặc `localhost`). Không mở `BIND=0.0.0.0` qua HTTP công khai; giữ `BIND=127.0.0.1` và đặt sau reverse proxy HTTPS:

- **Cloudflare Tunnel:** `cloudflared tunnel --url http://127.0.0.1:8000`
- **Caddy:** `caddy reverse-proxy --from demo.example.com --to 127.0.0.1:8000`
- Đặt các biến bảo mật triển khai: `ACNE_COOKIE_SECURE=1`, `ACNE_ENABLE_EVALUATION=0`, `ACNE_LEGACY_MIGRATION=0` và cấu hình `FORWARDED_ALLOW_IPS` (mặc định `127.0.0.1`) để Uvicorn chạy `--proxy-headers --forwarded-allow-ips` nhận đúng IP gốc cho giới hạn quota và header HSTS.

## Trọng số

`models/` cần có các tệp sau:

| Tệp | Của | Lấy ở đâu |
|---|---|---|
| `m1_lesion_yolo11s.onnx`, `m2_grade_convnext_t.onnx`, `lesion_type_convnext_t.onnx`, `m1_*.json`, `m2_conformal.json`, `grade_fusion_*`, `face_landmarker.task` | Thọ | giải nén `tho-models.zip` (`face_landmarker.task` cũng được phục vụ nội bộ qua `/api/assets/face_landmarker.task` cho camera eKYC WASM) |
| `m3.onnx` | Khang | có sẵn trong repo ở `vision/m3/weights/m3.onnx` (43 MB, từ 22/12/2026); chép vào `models/` (`python -m vision.install_models --m3 vision/m3/weights/m3.onnx`). Bản `m3.onnx` cũ (DINOv2) không dùng được với `m3_meta.json` mới |
| `m3_ket_hop/m3.onnx`, `m3_ket_hop/m3_meta.json` (nên có) | Khang | M3 trộn DINOv2 + CLIP với DINOv2 tinh chỉnh (bản 27/12/2026), 281 MB INT8, không có trên GitHub: chép từ Khang, hoặc tạo lại theo `docs/khang/ket-qua/m3_tinh_chinh.md` (cần GPU). Có thư mục này thì backend tự ưu tiên, không có thì dùng `m3.onnx` |
| `qwen3-4b-v2/acne-reader-qwen3-4b-q4km.gguf` | Khoa | dataset Kaggle **private** `phannhatdangkhoa/acne-reader-qwen3-4b-model` (xin Khoa thêm vào cộng tác viên), xem lệnh dưới |
| `face_recognition_sface_2021dec.onnx` *(tùy chọn)* | Phúc (OpenCV Zoo) | tải bằng `python -m backend.download_sface` (~38,7 MB, tự kiểm tra SHA-256). Bật Tầng 1 `cv2.FaceRecognizerSF` kiểm duyệt cùng khuôn mặt; nếu thiếu tệp này, ứng dụng tự rơi về Tầng 2 MediaPipe + CIE Lab không gây lỗi |

Tải model đọc chữ (cần Kaggle CLI và quyền xem dataset) và mô hình SFace tùy chọn:

```powershell
kaggle datasets download phannhatdangkhoa/acne-reader-qwen3-4b-model -p models/qwen3-4b-v2 --unzip
.venv\Scripts\python.exe -m backend.download_sface
```

### Chế độ phân tích

| Biến môi trường | Hành vi |
|---|---|
| `ACNE_MODE=auto` | Mặc định. Nạp M1/M2 và M3 độc lập. Nếu thiếu một module, đánh dấu cả lần chụp là demo. |
| `ACNE_MODE=real` | Yêu cầu đủ M1/M2, phân loại tổn thương, bộ kết hợp `fusion`, tệp hiệu chỉnh không cũ, M3 và `face_landmarker.task`. Khi chưa nạp đủ, health trả `ok=false` và dự đoán trả 503. |
| `ACNE_MODE=demo` | Số liệu minh họa cố định (tọa độ tổn thương khớp 5 vùng mặt cho cả 3 góc). Biến cũ `MOCK=1` cũng ép chế độ này. |
| `ADVISOR_URL` | Địa chỉ người tư vấn (Qwen3-4B gốc) chọn tài liệu cho câu hỏi thêm. Chạy bằng `docker compose --profile advisor up -d`, cần thêm khoảng 4 GB RAM. Nếu vắng, câu hỏi thêm được trả lời bằng tìm kiếm từ khóa. Xem [dialogue/README.md](../dialogue/README.md#người-tư-vấn-advisorpy). |
| `READER_URL` | Địa chỉ dịch vụ đọc tin nhắn nội bộ. Nếu vắng, vẫn có lựa chọn trên giao diện. |
| `DATA_DIR` | Thư mục SQLite và ảnh. Mặc định là `backend/data`, trong Docker là `/data`. |
| `SFACE_MODEL` | Đường dẫn tùy chọn tới `face_recognition_sface_2021dec.onnx` (mặc định `models/face_recognition_sface_2021dec.onnx`). |
| `FORWARDED_ALLOW_IPS` | Danh sách IP reverse proxy tin cậy cho Uvicorn `--proxy-headers` (mặc định `127.0.0.1`). |

Lỗi trong lúc suy luận không được thay bằng kết quả mẫu. Chỉ dùng chế độ thật để đánh giá KG8. Công cụ đánh giá từ chối các bản ghi `demo` hoặc `mock`.

**Máy chạy:**
- Chỉ cần CPU.
- **Stack đầy đủ với M3 kết hợp mới (`m3_ket_hop`) + Qwen3-4B:** dùng khoảng **5,6–6,2 GB RAM** (`app` khoảng 2,0–2,6 GB do `m3_ket_hop/m3.onnx` giải nén QDQ ~1,05 GB trên CPU; `reader` Qwen3-4B khoảng 3,6 GB). Khuyến nghị máy/VPS demo **≥ 8 GB RAM**.
- Nếu chỉ dùng `m3.onnx` bản nhẹ (không có `m3_ket_hop`) + Qwen3-4B thì khoảng ~4,6 GB RAM; nếu tắt `reader` thì `app` dùng khoảng 2,0–2,6 GB RAM.
- Mỗi ảnh mất khoảng 5–10 giây (ảnh má bỏ qua M3 nếu ảnh chính đã có tổn thương); mỗi câu gõ chữ mất 5–15 giây.

**Không đưa lên git:**
- Dữ liệu người dùng: `backend/data/` (SQLite và ảnh), nằm trong `.gitignore`.
- Trọng số: theo điều kiện dùng ACNE04 thì chỉ dùng cho học thuật.

## API (PH1)

`GET /api/health` chỉ đọc tình trạng dịch vụ (gồm cả `m3_has_skin`). `POST /api/session` tạo phiên nếu chưa có cookie hợp lệ. Cookie có HttpOnly, SameSite Strict và Secure khi chạy HTTPS. Phiên hết hạn sau 90 ngày và SQLite chỉ lưu dấu băm.

Ứng dụng cũ tại cùng địa chỉ có thể gửi `X-User` đúng một lần tới `POST /api/session` để chuyển lịch sử sang cookie. Hãy đặt `ACNE_LEGACY_MIGRATION=0` sau thời gian chuyển đổi. Dữ liệu thử tại `.web-data/visits.sqlite3` dùng cấu trúc riêng và được giữ tại chỗ.

Dùng mục **Trợ giúp** để tạo mã khôi phục có hiệu lực 90 ngày. Giữ kín mã. Mỗi mã dùng được một lần trên trình duyệt có lịch sử trống. Khôi phục thành công sẽ thu hồi phiên cũ. Ảnh và hội thoại của các lần lưu mới được dọn sau 90 ngày tính từ lúc lưu. Tác vụ chạy lúc khởi động và mỗi giờ khi máy chủ hoạt động. Hồ sơ tạo trước khi có thông báo lưu 90 ngày được giữ cho tới khi người dùng xóa.

Dùng `ACNE_COOKIE_SECURE=1` khi triển khai HTTPS và giới hạn proxy tin cậy cho Uvicorn bằng `FORWARDED_ALLOW_IPS` (`--proxy-headers --forwarded-allow-ips`). Quota của ứng dụng nằm trong từng tiến trình. Triển khai ngoài máy cục bộ cần giới hạn bổ sung ở proxy. Các API đánh giá được khóa mặc định. Chỉ bật `ACNE_ENABLE_EVALUATION=1` trên máy chủ thử nghiệm riêng. Công cụ kiểm thử sẽ tự mở phiên.

| Phương thức | Đường dẫn | Việc |
|---|---|---|
| GET | `/api/health` | Module nào đang chạy thật / giả, `m3_has_skin` và model đọc chữ có bật không |
| GET | `/api/assets/face_landmarker.task` | Phục vụ tệp mô hình điểm mốc MediaPipe nội bộ cho camera eKYC WASM (`Cache-Control: public, max-age=86400`, trả 404 nếu thiếu) |
| POST | `/api/session` | Mở phiên trình duyệt |
| POST | `/api/recovery`, `/api/recover` | Tạo mã dùng một lần, hoặc gửi JSON `{"code":"…"}` trên một phiên trống để khôi phục |
| DELETE | `/api/users/me` | Xóa toàn bộ ảnh và kết quả của người dùng |
| POST | `/api/quality` | PH2: kiểm tra chất lượng 1 ảnh (`image`), không lưu; trả kèm `readiness_score` (0–100) và `detected_view`. `view` tùy chọn: `chinh_dien`, `trai`, `phai` |
| POST | `/api/quality/batch` | Nhận 1–3 ảnh (`images`), tự cắt viền, phân loại góc (`chinh_dien`/`trai`/`phai`), phát hiện trùng góc (`unassigned`) và đối chiếu cùng khuôn mặt 2 tầng (`identity`) |
| POST | `/vision/predict` | Hợp đồng mục 3.1: M1 + M2 + M3, không lưu (yêu cầu `ACNE_ENABLE_EVALUATION=1`) |
| POST | `/api/scans` | `image` (chính diện), `image_left` và `image_right` tùy chọn, `consent=true`, `on_treatment`, `treatment_start_date`, `same_person_confirmed` (bắt buộc khi `identity.status == "uncertain"`). Chạy cổng chất lượng → đối chiếu cùng khuôn mặt (trả 422 nếu `mismatch`/`uncertain` chưa xác nhận) → tiền xử lý OpenCV bảo toàn lâm sàng → thị giác → lưu |
| GET | `/api/scans`, `/api/scans/{id}` | Danh sách / chi tiết lần chụp |
| GET | `/api/scans/{id}/image` | Ảnh đã lưu (đã bỏ EXIF). `?view=trai` hoặc `phai` cho ảnh bên |
| DELETE | `/api/scans/{id}` | Xóa một lần chụp |
| POST | `/api/scans/{id}/chat` | Gửi một lượt với `revision` hiện tại, nhận tin nhắn và trạng thái mới. Lượt trùng trả 409 |
| POST | `/api/compare` | Nhận `base_id` và `new_id` cùng chế độ, đúng thứ tự (hỗ trợ so với lần đầu hoặc lần liền trước; chỉ ghi cache cho mốc lần đầu). Kiểm tra `not_comparable` trên cả ảnh bên trước khi chạy `tracking.compare` |
| PUT | `/api/scans/{id}/treatment` | Lưu `on_treatment` và `treatment_start_date` (YYYY-MM-DD, không sau ngày chụp) |
| PUT | `/api/scans/{id}/dialogue` | Tương thích công cụ cũ, chỉ ghi khi chưa có lượt chat |
| POST | `/dialogue/read`, `/dialogue/step` | Module của Khoa, giữ nguyên hợp đồng (xem [dialogue/README.md](../dialogue/README.md)) |
| POST | `/tracking/compare` | Module của Khang, giữ nguyên hợp đồng |
| GET | `/api/progress?demo=true` | Mỗi lần chụp so với lần đầu (gọi `tracking.compare`, lưu kết quả để không tính lại) |
| GET | `/api/report?demo=true` | Phiếu tóm tắt theo dõi Doctor-Ready dạng HTML 1–2 trang A4 để in/lưu PDF (có favicon `/mark.svg`, banner demo, 4 thẻ tóm tắt, biểu đồ xu hướng SVG nhúng thẳng, vết thâm, vùng tập trung và cảnh báo) |

### Nối hội thoại với ảnh

Mỗi lần chụp có `output`, `messages` và `revision`. Đọc chi tiết qua `GET /api/scans/{id}`. Gửi câu trả lời đến `POST /api/scans/{id}/chat` với phiên bản tương ứng.

- Lượt sàng lọc cần danh sách `choices`. Danh sách rỗng thể hiện người dùng chủ động xác nhận không có dấu hiệu. Các ô trong `checked` chỉ là gợi ý.
- Sau khi gọi `/dialogue/read`, cho người dùng xác nhận trước khi gửi `facts`, `reported` và `message`.
- Khi hội thoại kết thúc, có thể gửi `question` nếu không bị dừng bởi cảnh báo. Dấu hiệu mới có thể mở bước xác nhận bổ sung.
- Khi không phát hiện tổn thương, backend ẩn phân độ, làm rỗng hộp đánh dấu dư, bỏ qua M3 và không dùng phân bố giả để phân loại.
- `demo=true` hoặc `demo=false` chọn lịch sử cho báo cáo và tiến độ. Mặc định dùng chế độ hiện tại.

## CSDL (SQLite, `backend/db.py`)

```
users(id PK, created)
sessions(token_hash PK, user_id FK -> users ON DELETE CASCADE, expires)
recovery(user_id PK, code_hash, expires)
scans(id PK, user_id FK -> users ON DELETE CASCADE, created, image, width, height, on_treatment,
      quality JSON, vision JSON, dialogue JSON, comparison JSON, revision, demo,
      treatment_start_date, purge_after)
```

- Ảnh lưu ở `DATA_DIR/images/<id>.jpg`. Ảnh được tiền xử lý OpenCV bảo toàn lâm sàng rồi thu/phóng về cỡ `[1024..2048 px]`, khớp `resize_long_side` của M1 nên hộp tổn thương trùng khít ảnh lưu. Ảnh được mã hóa lại nên loại bỏ EXIF (vị trí GPS, tên máy).
- So sánh mặc định đối chiếu với **lần chụp đầu tiên** cùng chế độ (KG10, có cache); xem đối chiếu với **lần liền trước** được tính động không ghi đè cache mốc đầu. Xóa một lần chụp thì cache so sánh được tính lại.

## Cổng chất lượng, tiền xử lý & đồng nhất khuôn mặt (`quality.py`, `preprocess.py`, `identity.py`)

Chấp nhận JPG, PNG và WebP tĩnh tối đa 10 MiB và 16 triệu điểm ảnh. Kết quả gồm `ok`, `readiness_score` (0–100), `detected_view`, `issues`, `checks`, `metrics` và `detector`. Khi thiếu MediaPipe, bộ dò Haar chỉ kiểm tra mặt và khoảng cách. Khi thiếu cả hai bộ dò, ứng dụng yêu cầu thử lại.

Mỗi mục trong `issues` có `blocking`: `true` thì ảnh bị từ chối, `false` thì ảnh vẫn được phân tích và ứng dụng chỉ nhắc. `checks` có thêm `warn`, `metrics.view` là góc mặt thật (`null` nếu không thấy mặt).

| Kiểm tra | Nhắc | Chặn |
|---|---|---|
| Cạnh ngắn | dưới 480 px | dưới 240 px |
| Khuôn mặt | không thấy mặt nhưng là ảnh da (`close_up`) | không có da (`no_face`) |
| Khoảng cách, góc quay, nghiêng đầu | luôn chỉ nhắc | riêng ô má trái / phải: nhầm bên, chưa quay, không thấy mặt |
| Ánh sáng, độ nét | hơi tối (`V ∈ [45, 70)`), hơi cháy sáng, hơi mờ | quá tối (`V < 45`), quá cháy sáng (`> 60%`), quá mờ |
| Đồng nhất khuôn mặt (2–3 ảnh) | vùng lưỡng lự (`SFace ∈ [0,20, 0,32)` hoặc dự phòng `∈ [0,45, 0,72)`) → yêu cầu xác nhận `same_person_confirmed=true` | khác khuôn mặt rõ rệt (`SFace < 0,20` hoặc dự phòng `< 0,45`) → trả HTTP 422 |

- **Tiền xử lý OpenCV bảo toàn tín hiệu lâm sàng (`backend/preprocess.py`):** cắt viền đen/trắng đồng nhất (`≤ 12%`/cạnh), chỉ nâng sáng gamma nhẹ (`0,82–0,92`) khi `V ∈ [45, 70)` và cân bằng trắng Gray-World giảm chấn (`alpha=0,25`, hệ số `[0,90, 1,10]`) khi lệch màu `> 18%`; tuyệt đối không áp CLAHE/sharpen mạnh.
- **Kiểm duyệt cùng khuôn mặt 2 tầng (`backend/identity.py`):** ưu tiên OpenCV `cv2.FaceRecognizerSF` khi có `models/face_recognition_sface_2021dec.onnx`, tự rơi về Tầng 2 (tỉ lệ hình học dọc 478 mốc MediaPipe + histogram màu da `a*, b*` CIE Lab) nếu thiếu tệp ONNX.

Mỗi lỗi có một câu hướng dẫn tiếng Việt. **Ngưỡng hiện là tạm**, chưa chỉnh trên ảnh điện thoại thật. Khi có ảnh của nhóm (KG5):

```powershell
.venv\Scripts\python.exe -m backend.quality data/realset/images
```

Số đo để chọn luật này: [nhan_moi_anh.md](../docs/khang/ket-qua/nhan_moi_anh.md). Hai ảnh chính khác góc mặt, hoặc có ảnh mờ, nhỏ, chụp xa (ở cả ảnh chính lẫn ảnh bên chung) thì `/api/compare` trả `status`, `new`, `healed`, `persisted` là `null` (không rò `delta_total`/`area_change`/`redness_change`) kèm lý do trong `warnings`.

## Kiểm thử

Chạy sau khi đã dựng giao diện (dùng 1 worker mặc định trên Windows PowerShell 5.1). Lệnh Playwright tự mở máy chủ demo ở cổng trống, dùng thư mục tạm, camera mô phỏng và kiểm chứng `0 console.error` / `0 pageerror`:

```powershell
uv pip install playwright
.venv\Scripts\python.exe -m playwright install chromium
$env:BROWSER_CHANNEL = ""
.venv\Scripts\python.exe -m tests.web_demo
.venv\Scripts\python.exe -m pytest tests/backend tests/test_web_quality.py tests/test_chat_integration.py tests/tracking dialogue/tests -ra --basetemp=".pytest_cache/web-$([guid]::NewGuid())"
```

Bộ kiểm thử đầy đủ yêu cầu thư viện trong `requirements.txt` ở gốc dự án. Dùng `.venv\Scripts\python.exe -m vision.e2e_backend` (cần bật `ACNE_ENABLE_EVALUATION=1`) để kiểm tra với máy chủ có trọng số thật.

## Chụp ba góc

Quy tắc gộp ở `backend/views.py`, góc mặt ở `tracking/pose.py`.

- Ảnh chính diện bắt buộc, hai ảnh bên tùy chọn. Tên góc theo **má nhìn rõ** của người được chụp, không phải hướng quay đầu.
- Mỗi vùng mặt chỉ đếm trên một ảnh: má trái từ ảnh trái, má phải từ ảnh phải, còn lại từ ảnh chính diện. Thiếu ảnh bên nào thì má bên đó lấy từ ảnh chính diện.
- `vision.lesions`, `dark_spots`, `image_size` vẫn là của ảnh chính diện. `vision.counts_by_type` và `counts_by_region` là số đã gộp. Kết quả từng ảnh bên nằm ở `vision.views.trai` và `vision.views.phai`.
- Mức độ: đủ hai ảnh bên thì lấy bên nặng hơn (`severity_view` cho biết lấy từ ảnh nào), thiếu thì lấy ảnh nặng nhất trong các ảnh có.
- Loại mụn (M3) lấy từ ảnh chính diện; khi ảnh chính đã có tổn thương, backend bỏ qua chạy M3 trên ảnh bên để tiết kiệm thời gian CPU. Nếu ảnh chính không có tổn thương thì lấy ảnh bên nhiều tổn thương nhất.
- Theo dõi: chỉ so ảnh cùng góc. Hai lần chụp khác số góc thì kết quả có cảnh báo.
- Ảnh phải không bị lật gương. Camera trong ứng dụng đã đúng chiều, ảnh selfie tải lên có nút "Lật ảnh".
- Thời gian phân tích tăng theo số ảnh, vì các ảnh chạy lần lượt.
