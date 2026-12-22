# backend/: API, cổng chất lượng ảnh, tích hợp (phần của Phúc)

Phần này ghép 3 module thành sản phẩm: ảnh → cổng chất lượng → M1/M2 (Thọ) + M3 (Khang) → hội thoại (Khoa) → theo dõi (Khang).
Frontend nằm ở [frontend/](../frontend/README.md); backend phục vụ luôn frontend.

## Chạy

Chạy từ thư mục gốc repo:

```bash
docker compose up -d --build                 # http://localhost:8000  (API: /docs)
BIND=0.0.0.0 docker compose up -d            # điện thoại cùng wifi: http://<IP máy>:8000
docker compose down                          # tắt
```

`models/` cần có các file sau:

| File | Của | Lấy ở đâu |
|---|---|---|
| `m1_lesion_yolo11s.onnx`, `m2_grade_convnext_t.onnx`, `lesion_type_convnext_t.onnx`, `m1_*.json`, `m2_conformal.json`, `grade_fusion_*`, `face_landmarker.task` | Thọ | giải nén `tho-models.zip` |
| `m3.onnx` | Khang | có sẵn trong repo ở `vision/m3/weights/m3.onnx` (43 MB, từ 22/12/2026); chép vào `models/` (`python -m vision.install_models --m3 vision/m3/weights/m3.onnx`). Bản `m3.onnx` cũ (DINOv2) không dùng được với `m3_meta.json` mới: M3 sẽ báo lỗi và về bản giả |
| `qwen3-4b-v2/acne-reader-qwen3-4b-q4km.gguf` | Khoa | dataset Kaggle **private** `phannhatdangkhoa/acne-reader-qwen3-4b-model` (xin Khoa thêm vào cộng tác viên), xem lệnh dưới |

Tải model đọc chữ (cần Kaggle CLI và quyền xem dataset):

```bash
kaggle datasets download phannhatdangkhoa/acne-reader-qwen3-4b-model -p models/qwen3-4b-v2 --unzip
```

**Thiếu trọng số:**
- Thiếu file nào thì module đó tự dùng **bản giả** (PH3), và trang web hiện dòng "Đang dùng dữ liệu giả".
- Thiếu model đọc chữ thì người dùng trả lời bằng nút bấm.
- `MOCK=1` ép cả thị giác dùng bản giả.

**Máy chạy:**
- Chỉ cần CPU. Cả hệ thống dùng khoảng 4,6 GB RAM: app khoảng 1 GB, model đọc chữ 3,6 GB.
- Mỗi ảnh mất khoảng 5–10 giây; mỗi câu gõ chữ mất 5–15 giây.

**Không đưa lên git:**
- Dữ liệu người dùng: `backend/data/` (SQLite và ảnh), nằm trong `.gitignore`.
- Trọng số: theo điều kiện dùng ACNE04 thì chỉ dùng cho học thuật.

## API (PH1)

Người dùng ẩn danh:
- `POST /api/users` trả về `{id}`. Trình duyệt giữ mã này và gửi lại trong header `X-User`.
- Không có tên hay email.

| Phương thức | Đường dẫn | Việc |
|---|---|---|
| GET | `/api/health` | Module nào đang chạy thật / giả, model đọc chữ có bật không |
| POST | `/api/users` | Tạo mã người dùng ẩn danh |
| DELETE | `/api/users/me` | Xóa toàn bộ ảnh và kết quả của người dùng |
| POST | `/api/quality` | PH2: kiểm tra chất lượng ảnh (`image`), không lưu |
| POST | `/vision/predict` | Hợp đồng mục 3.1: M1 + M2 + M3, không lưu |
| POST | `/api/scans` | `image`, `on_treatment`: cổng chất lượng, rồi thị giác, rồi lưu. Ảnh không đạt thì trả 422 với `detail.issues` |
| GET | `/api/scans`, `/api/scans/{id}` | Danh sách / chi tiết lần chụp |
| GET | `/api/scans/{id}/image` | Ảnh đã lưu (đã bỏ EXIF) |
| DELETE | `/api/scans/{id}` | Xóa một lần chụp |
| PUT | `/api/scans/{id}/dialogue` | Lưu kết quả hội thoại của lần chụp |
| POST | `/dialogue/read`, `/dialogue/step` | Module của Khoa, giữ nguyên hợp đồng (xem [dialogue/README.md](../dialogue/README.md)) |
| POST | `/tracking/compare` | Module của Khang, giữ nguyên hợp đồng |
| GET | `/api/progress` | Mỗi lần chụp so với lần đầu (gọi `tracking.compare`, lưu kết quả để không tính lại) |
| GET | `/api/report` | Báo cáo theo dõi dạng HTML để in hoặc lưu PDF |

**Nối hội thoại với ảnh:**
- Gửi `acne_type_probs` (M3) và `counts_by_type` (M1) của lần chụp vào `/dialogue/step`.
- Nếu ảnh đếm được nốt/nang, câu sàng lọc trả về `checked: ["not_sung_dau"]`. Frontend tick sẵn ô này; người dùng phải xác nhận thì hội thoại mới dừng.
- Ảnh không có tổn thương thì không gọi M3, vì M3 không có lớp "da bình thường"; hội thoại khi đó dùng phân bố đều.

## CSDL (SQLite, `backend/db.py`)

```
users(id PK, created)
scans(id PK, user_id FK -> users ON DELETE CASCADE, created, image, width, height, on_treatment,
      quality JSON, vision JSON, dialogue JSON, comparison JSON)
```

- Ảnh lưu ở `DATA_DIR/images/<id>.jpg`. Ảnh được thu về cạnh dài 2048 px, bằng `resize_long_side` của M1, nên hộp tổn thương khớp với ảnh lưu. Ảnh được mã hóa lại nên mất EXIF (vị trí GPS, tên máy).
- Mỗi lần chụp so với **lần chụp đầu tiên** của người đó (KG10). Xóa một lần chụp thì kết quả so sánh được tính lại.

## Cổng chất lượng ảnh (PH2, `backend/quality.py`)

Cổng kiểm tra lần lượt:
1. ảnh quá nhỏ;
2. không thấy mặt (MediaPipe);
3. mặt quá gần hoặc quá xa, mặt quay nghiêng;
4. ảnh tối hoặc cháy sáng (kênh V trong vùng mặt);
5. ảnh mờ (phương sai Laplacian trong vùng mặt).

Mỗi lỗi có một câu hướng dẫn tiếng Việt.

**Ngưỡng hiện là tạm**, chọn trên ảnh thử sinh từ `tests/data/face.jpg`. Khi có ảnh điện thoại của nhóm (KG5):

```bash
python -m backend.quality data/realset/images    # in số đo từng ảnh, rồi chỉnh THRESHOLDS trong quality.py
```

## Test

```bash
docker run --rm -v "$PWD":/app -w /app acne-app python -m pytest -q tests/backend dialogue/tests
```

Test gồm:
- 7 loại ảnh cho cổng chất lượng: tốt, mờ, tối, cháy sáng, không mặt, quá xa, quá nhỏ;
- mặt quay nghiêng;
- luồng đầy đủ: chụp, hội thoại, lần chụp thứ hai, theo dõi, báo cáo, xóa;
- người khác không xem được dữ liệu;
- đầu vào sai;
- module thật khi có trọng số.

Toàn bộ test của nhóm (`tests/`, `dialogue/tests`) cũng chạy được trong image này. Riêng test của Thọ và Khang cần thêm các gói dùng cho train (`pip install onnx onnxscript imagehash pandas pyarrow timm albumentations`).

## Còn lại

- **PH10:** quay video demo; thử trên ít nhất 2 điện thoại (Android, iPhone) và 2 trình duyệt.
- **Camera trực tiếp** chỉ chạy trên `localhost` hoặc HTTPS. Điện thoại vào bằng `http://<IP>` thì nút "Mở camera" dùng camera của hệ điều hành; cách này vẫn chụp được.
- **Link công khai** cần một server có HTTPS. Nhóm đã chốt chạy trên máy cá nhân qua wifi.
