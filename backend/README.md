# backend/: API, cổng chất lượng ảnh, tích hợp (phần của Phúc)

Phần này ghép 3 module thành sản phẩm: ảnh → cổng chất lượng → M1/M2 (Thọ) + M3 (Khang) → hội thoại (Khoa) → theo dõi (Khang).
Frontend nằm ở [frontend/](../frontend/README.md); backend phục vụ luôn frontend.

## Chạy ứng dụng

Bản React dùng Vite. Xem [cách chạy demo trên máy](../README.md#chạy-bản-web-trên-máy-cá-nhân) hoặc [hướng dẫn frontend](../frontend/README.md) để dựng lại giao diện. FastAPI dùng một worker. Ở chế độ phát triển, Vite chuyển tiếp các yêu cầu API đến cổng 8000.

Docker tự dựng giao diện và đóng gói backend. Trên Linux, tạo trước thư mục `backend/data` và cấp quyền ghi cho UID/GID chạy container (mặc định 1000:1000). Khi chạy đầy đủ với trọng số bên dưới, đặt `ACNE_MODE=real` rồi chạy `docker compose up -d --build`. Để chạy demo trên PowerShell mà không khởi động dịch vụ đọc tin nhắn, dùng các lệnh sau.

```powershell
$env:ACNE_MODE = "demo"
docker compose up -d --build --no-deps app
```

Dùng `docker compose down` khi muốn tắt. Trang web mặc định mở ở [localhost:8000](http://localhost:8000). Tài liệu API tại [/docs](http://localhost:8000/docs). Camera trực tiếp cần localhost hoặc HTTPS. Khi dùng điện thoại cùng mạng qua HTTP, chọn ảnh có sẵn.

## Trọng số

`models/` cần có các file sau:

| File | Của | Lấy ở đâu |
|---|---|---|
| `m1_lesion_yolo11s.onnx`, `m2_grade_convnext_t.onnx`, `lesion_type_convnext_t.onnx`, `m1_*.json`, `m2_conformal.json`, `grade_fusion_*`, `face_landmarker.task` | Thọ | giải nén `tho-models.zip` |
| `m3.onnx` | Khang | có sẵn trong repo ở `vision/m3/weights/m3.onnx` (43 MB, từ 22/12/2026); chép vào `models/` (`python -m vision.install_models --m3 vision/m3/weights/m3.onnx`). Bản `m3.onnx` cũ (DINOv2) không dùng được với `m3_meta.json` mới: M3 sẽ báo lỗi và về bản giả |
| `m3_ket_hop/m3.onnx`, `m3_ket_hop/m3_meta.json` (nên có) | Khang | M3 kết hợp DINOv2 + CLIP, 189 MB, không có trên GitHub: chép từ Khang, hoặc tạo lại bằng `python -m vision.m3.export_ensemble` (cần `requirements.txt`, tải hai mô hình gốc từ Hugging Face). Có thư mục này thì backend tự ưu tiên, không có thì dùng `m3.onnx` |
| `qwen3-4b-v2/acne-reader-qwen3-4b-q4km.gguf` | Khoa | dataset Kaggle **private** `phannhatdangkhoa/acne-reader-qwen3-4b-model` (xin Khoa thêm vào cộng tác viên), xem lệnh dưới |

Tải model đọc chữ (cần Kaggle CLI và quyền xem dataset):

```bash
kaggle datasets download phannhatdangkhoa/acne-reader-qwen3-4b-model -p models/qwen3-4b-v2 --unzip
```

### Chế độ phân tích

| Biến môi trường | Hành vi |
|---|---|
| `ACNE_MODE=auto` | Mặc định. Nạp M1/M2 và M3 độc lập. Nếu thiếu một module, đánh dấu cả lần chụp là demo. |
| `ACNE_MODE=real` | Yêu cầu đủ các module thị giác, trọng số phân loại tổn thương, hiệu chỉnh và tệp điểm mốc. Khi chưa nạp đủ, health trả `ok=false` và dự đoán trả 503. |
| `ACNE_MODE=demo` | Số liệu minh họa cố định. Biến cũ `MOCK=1` cũng ép chế độ này. |
| `READER_URL` | Địa chỉ dịch vụ đọc tin nhắn nội bộ. Nếu vắng, vẫn có lựa chọn trên giao diện. |
| `DATA_DIR` | Thư mục SQLite và ảnh. Mặc định là `backend/data`, trong Docker là `/data`. |

Lỗi trong lúc suy luận không được thay bằng kết quả mẫu. Chỉ dùng chế độ thật để đánh giá KG8. Công cụ đánh giá từ chối các bản ghi `demo` hoặc `mock`.

**Máy chạy:**
- Chỉ cần CPU. Cả hệ thống dùng khoảng 4,6 GB RAM: app khoảng 1 GB, model đọc chữ 3,6 GB.
- Mỗi ảnh mất khoảng 5–10 giây; mỗi câu gõ chữ mất 5–15 giây.

**Không đưa lên git:**
- Dữ liệu người dùng: `backend/data/` (SQLite và ảnh), nằm trong `.gitignore`.
- Trọng số: theo điều kiện dùng ACNE04 thì chỉ dùng cho học thuật.

## API (PH1)

`GET /api/health` chỉ đọc tình trạng dịch vụ. `POST /api/session` tạo phiên nếu chưa có cookie hợp lệ. Cookie có HttpOnly, SameSite Strict và Secure khi chạy HTTPS. Phiên hết hạn sau 90 ngày và SQLite chỉ lưu dấu băm.

Ứng dụng cũ tại cùng địa chỉ có thể gửi `X-User` đúng một lần tới `POST /api/session` để chuyển lịch sử sang cookie. Hãy đặt `ACNE_LEGACY_MIGRATION=0` sau thời gian chuyển đổi. Dữ liệu thử tại `.web-data/visits.sqlite3` dùng cấu trúc riêng và được giữ tại chỗ.

Dùng mục **Trợ giúp** để tạo mã khôi phục có hiệu lực 90 ngày. Giữ kín mã. Mỗi mã dùng được một lần trên trình duyệt có lịch sử trống. Khôi phục thành công sẽ thu hồi phiên cũ. Ảnh và hội thoại của các lần lưu mới được dọn sau 90 ngày tính từ lúc lưu. Tác vụ chạy lúc khởi động và mỗi giờ khi máy chủ hoạt động. Hồ sơ tạo trước khi có thông báo lưu 90 ngày được giữ cho tới khi người dùng xóa.

Dùng `ACNE_COOKIE_SECURE=1` khi triển khai HTTPS và giới hạn proxy tin cậy cho Uvicorn bằng `--forwarded-allow-ips`. Quota của ứng dụng nằm trong từng tiến trình. Triển khai ngoài máy cục bộ cần giới hạn bổ sung ở proxy. Các API đánh giá được khóa mặc định. Chỉ bật `ACNE_ENABLE_EVALUATION=1` trên máy chủ thử nghiệm riêng. Công cụ kiểm thử sẽ tự mở phiên.

| Phương thức | Đường dẫn | Việc |
|---|---|---|
| GET | `/api/health` | Module nào đang chạy thật / giả, model đọc chữ có bật không |
| POST | `/api/session` | Mở phiên trình duyệt |
| POST | `/api/recovery`, `/api/recover` | Tạo mã dùng một lần, hoặc gửi JSON `{"code":"…"}` trên một phiên trống để khôi phục |
| DELETE | `/api/users/me` | Xóa toàn bộ ảnh và kết quả của người dùng |
| POST | `/api/quality` | PH2: kiểm tra chất lượng ảnh (`image`), không lưu. `view` tùy chọn: `chinh_dien` (mặc định), `trai` (thấy rõ má trái), `phai` |
| POST | `/vision/predict` | Hợp đồng mục 3.1: M1 + M2 + M3, không lưu |
| POST | `/api/scans` | `image` (chính diện), `image_left` và `image_right` tùy chọn (ảnh thấy rõ má trái / má phải của người chụp), `consent=true`, `on_treatment` và `treatment_start_date` tùy chọn, cổng chất lượng, rồi thị giác, rồi lưu. Ảnh không đạt thì trả 422 với `detail.issues`, kèm `detail.view` là góc bị lỗi |
| GET | `/api/scans`, `/api/scans/{id}` | Danh sách / chi tiết lần chụp |
| GET | `/api/scans/{id}/image` | Ảnh đã lưu (đã bỏ EXIF). `?view=trai` hoặc `phai` cho ảnh bên |
| DELETE | `/api/scans/{id}` | Xóa một lần chụp |
| POST | `/api/scans/{id}/chat` | Gửi một lượt với `revision` hiện tại, nhận tin nhắn và trạng thái mới. Lượt trùng trả 409. |
| POST | `/api/compare` | Nhận `base_id` và `new_id`. Hai lần chụp phải cùng chế độ và đúng thứ tự. Xem so sánh không làm đổi thông tin điều trị. |
| PUT | `/api/scans/{id}/treatment` | Lưu `on_treatment` và `treatment_start_date` (YYYY-MM-DD, không sau ngày chụp) |
| PUT | `/api/scans/{id}/dialogue` | Tương thích công cụ cũ, chỉ ghi khi chưa có lượt chat |
| POST | `/dialogue/read`, `/dialogue/step` | Module của Khoa, giữ nguyên hợp đồng (xem [dialogue/README.md](../dialogue/README.md)) |
| POST | `/tracking/compare` | Module của Khang, giữ nguyên hợp đồng |
| GET | `/api/progress?demo=true` | Mỗi lần chụp so với lần đầu (gọi `tracking.compare`, lưu kết quả để không tính lại) |
| GET | `/api/report?demo=true` | Báo cáo theo dõi dạng HTML để in hoặc lưu PDF |

### Nối hội thoại với ảnh

Mỗi lần chụp có `output`, `messages` và `revision`. Đọc chi tiết qua `GET /api/scans/{id}`. Gửi câu trả lời đến `POST /api/scans/{id}/chat` với phiên bản tương ứng.

- Lượt sàng lọc cần danh sách `choices`. Danh sách rỗng thể hiện người dùng chủ động xác nhận không có dấu hiệu. Các ô trong `checked` chỉ là gợi ý.
- Sau khi gọi `/dialogue/read`, cho người dùng xác nhận trước khi gửi `facts`, `reported` và `message`.
- Khi hội thoại kết thúc, có thể gửi `question` nếu không bị dừng bởi cảnh báo. Dấu hiệu mới có thể mở bước xác nhận bổ sung.
- Khi không phát hiện tổn thương, backend bỏ qua M3 và không dùng phân bố giả để phân loại.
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

- Ảnh lưu ở `DATA_DIR/images/<id>.jpg`. Ảnh được thu về cạnh dài 2048 px, bằng `resize_long_side` của M1, nên hộp tổn thương khớp với ảnh lưu. Ảnh được mã hóa lại nên mất EXIF (vị trí GPS, tên máy).
- Mỗi lần chụp so với **lần chụp đầu tiên** của người đó (KG10). Xóa một lần chụp thì kết quả so sánh được tính lại.

## Cổng chất lượng ảnh (PH2, `backend/quality.py`)

Chấp nhận JPG, PNG và WebP tĩnh tối đa 10 MiB và 16 triệu điểm ảnh. Kết quả gồm `ok`, `issues`, `checks`, `metrics` và `detector`. Khi thiếu MediaPipe, bộ dò Haar chỉ kiểm tra mặt và khoảng cách. Khi thiếu cả hai bộ dò, ứng dụng yêu cầu thử lại. 

Mỗi mục trong `issues` có `blocking`: `true` thì ảnh bị từ chối, `false` thì ảnh vẫn được phân tích và ứng dụng chỉ nhắc. `checks` có thêm `warn`, `metrics.view` là góc mặt thật (`null` nếu không thấy mặt).

| Kiểm tra | Nhắc | Chặn |
|---|---|---|
| Cạnh ngắn | dưới 480 px | dưới 240 px |
| Khuôn mặt | không thấy mặt nhưng là ảnh da (`close_up`) | không có da (`no_face`) |
| Khoảng cách, góc quay, nghiêng đầu | luôn chỉ nhắc | riêng ô má trái / phải: nhầm bên, chưa quay, không thấy mặt |
| Ánh sáng, độ nét | hơi tối, hơi cháy sáng, hơi mờ | quá tối, quá cháy sáng, quá mờ |

Mỗi lỗi có một câu hướng dẫn tiếng Việt. **Ngưỡng hiện là tạm**, chưa chỉnh trên ảnh điện thoại thật. Khi có ảnh của nhóm (KG5):

```bash
python -m backend.quality data/realset/images    # in số đo từng ảnh, rồi chỉnh THRESHOLDS trong quality.py
```

Số đo để chọn luật này: [nhan_moi_anh.md](../docs/khang/ket-qua/nhan_moi_anh.md). Hai ảnh chính khác góc mặt, hoặc có ảnh mờ, nhỏ, chụp xa thì `/api/compare` trả `status`, `new`, `healed`, `persisted` là `null` kèm lý do trong `warnings`.

## Kiểm thử

Chạy sau khi đã dựng giao diện. Lệnh Playwright tự mở máy chủ demo ở cổng trống, dùng thư mục tạm và camera mô phỏng.

```powershell
uv pip install playwright
.venv/Scripts/python.exe -m playwright install chromium
$env:BROWSER_CHANNEL = ""
.venv/Scripts/python.exe -m tests.web_demo
.venv/Scripts/python.exe -m pytest tests/backend tests/test_web_quality.py tests/test_chat_integration.py tests/tracking dialogue/tests -ra --basetemp=".pytest_cache/web-$([guid]::NewGuid())"
```

Bộ kiểm thử đầy đủ yêu cầu thư viện trong `requirements.txt` ở gốc dự án. Dùng `python -m vision.e2e_backend` để kiểm tra với máy chủ có trọng số thật.

## Chụp ba góc

Quy tắc gộp ở `backend/views.py`, góc mặt ở `tracking/pose.py`.

- Ảnh chính diện bắt buộc, hai ảnh bên tùy chọn. Tên góc theo **má nhìn rõ** của người được chụp, không phải hướng quay đầu.
- Mỗi vùng mặt chỉ đếm trên một ảnh: má trái từ ảnh trái, má phải từ ảnh phải, còn lại từ ảnh chính diện. Thiếu ảnh bên nào thì má bên đó lấy từ ảnh chính diện.
- `vision.lesions`, `dark_spots`, `image_size` vẫn là của ảnh chính diện. `vision.counts_by_type` và `counts_by_region` là số đã gộp. Kết quả từng ảnh bên nằm ở `vision.views.trai` và `vision.views.phai`.
- Mức độ: đủ hai ảnh bên thì lấy bên nặng hơn (`severity_view` cho biết lấy từ ảnh nào), thiếu thì lấy ảnh nặng nhất trong các ảnh có.
- Loại mụn (M3) lấy từ ảnh chính diện. Ảnh chính diện không có tổn thương thì lấy ảnh bên nhiều tổn thương nhất.
- Theo dõi: chỉ so ảnh cùng góc. Hai lần chụp khác số góc thì kết quả có cảnh báo.
- Ảnh phải không bị lật gương. Camera trong ứng dụng đã đúng chiều, ảnh selfie tải lên có nút "Lật ảnh".
- Thời gian phân tích tăng theo số ảnh, vì các ảnh chạy lần lượt.
