# AcneTrack · React 19 và Vite

Phúc phụ trách giao diện. Các lệnh sau chạy tại thư mục gốc dự án trên Windows PowerShell 5.1. Cần Node.js 22.12+ và [backend FastAPI](../backend/README.md).

## Chạy giao diện

```powershell
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Mở [AcneTrack](http://127.0.0.1:8000). Khi phát triển, giữ FastAPI ở cổng 8000 và chạy `npm.cmd run dev --prefix frontend` trong cửa sổ khác. Vite chuyển các yêu cầu API về FastAPI và tự phục vụ bộ MediaPipe WASM tại `/assets/mediapipe/` từ `node_modules/@mediapipe/tasks-vision/wasm/`. Dùng cùng tên máy chủ khi muốn giữ cookie giữa hai cổng.

## Tài nguyên nội bộ & kiến trúc giao diện

- **100% tự host (không gọi CDN ngoài):** `vite.config.js` đặt `build.assetsInlineLimit = 0` để không inline font `.woff2` thành `data:` URL (khớp hoàn toàn CSP), đồng thời tự sao chép 4 tệp `vision_wasm*_internal.{js,wasm}` vào `dist/assets/mediapipe/` khi build. Camera eKYC nạp lazy `@mediapipe/tasks-vision` kết hợp `/api/assets/face_landmarker.task` từ backend; nếu thiết bị không hỗ trợ WASM, camera tự rơi về đo sáng/nét bằng Canvas và chụp thủ công.
- **Chụp ảnh eKYC 3 góc & Smart Batch Dropzone (`Capture.jsx`, `EkycCamera.jsx`, `ekyc.js`, `image.js`):**
  - Camera trực tiếp hướng dẫn theo thứ tự ưu tiên kiểu eKYC (mặt → sáng/chói → khoảng cách → nghiêng đầu → góc `Chính diện / Má trái / Má phải` → độ nét/ổn định), tự chụp sau `1,5s` giữ yên, có nút đổi camera trước/sau, bật/tắt tự động chụp và **Ghost Face Overlay** (bóng mờ ảnh lần trước cùng chế độ) khi tái khám.
  - Hỗ trợ chọn hoặc kéo-thả **1–3 ảnh cùng lúc** gửi lên `POST /api/quality/batch` để tự phân góc, hiển thị **Điểm chuẩn bị ảnh (0–100)** và trạng thái **đồng nhất khuôn mặt** (xanh khớp / vàng cần tích xác nhận / đỏ chặn lưu).
  - Trình duyệt thu gọn ảnh lớn (`> 2048 px` hoặc `> 10 MB`), hỗ trợ fallback nhận diện ảnh có `file.type` rỗng qua đuôi `.jpg`/`.jpeg`/`.png`/`.webp` và chặn sớm ảnh HEIC/HEIF với hướng dẫn đổi sang JPEG. Chỉ lưu sau khi người dùng đồng ý và nhấn nút lưu. Ảnh hướng dẫn `public/guide.png` là ảnh tổng hợp cho giao diện; khi build Vite dùng Sharp tạo bản WebP theo mã băm trong `dist/assets/`.
- **Dashboard Kết quả 5 giây & Trò chuyện (`ResultDashboard.jsx`, `FaceHeatmap.jsx`, `ScanPhoto.jsx`, `Chat.jsx`):**
  - Mở lần chụp gần nhất kèm tóm tắt 5 giây: 2 thẻ tách bạch **Mụn hoạt động** và **Vết thâm sau mụn**, thang **Mức độ ước tính 4 nấc** (ẩn hoàn toàn khi 0 tổn thương), **SVG Bản đồ nhiệt 5 vùng mặt** (`mode="count"`), ảnh đánh dấu có phóng to, nút ẩn/hiện khung và **chip lọc tương tác theo từng loại tổn thương**.
  - Khung Trò chuyện giữ nguyên hợp đồng hội thoại với backend (trả lời bằng nút hoặc xác nhận thông tin khi bật Qwen, quay lại câu trước, tải lại trang không mất lượt, nhận câu hỏi nhanh điền sẵn từ màn Theo dõi khi hội thoại đã hoàn tất và không có cờ đỏ).
- **Theo dõi 80/20 & Báo cáo Doctor-Ready (`History.jsx`, `BeforeAfterSlider.jsx`, `cadence.js`):**
  - Chuyển đổi so sánh với **Lần đầu** hoặc **Lần liền trước** (khi có `≥ 3` lần chụp), **Thanh kéo Trước/Sau (`BeforeAfterSlider`)** đổi nhanh *Kéo rèm* (hỗ trợ chạm & bàn phím `role="slider"`) / *Song song*, Dải 3 chỉ số vàng, **SVG Face Delta Heatmap** (`mode="delta"`), biểu đồ xu hướng bấm chọn lần chụp.
  - **Thẻ Bước tiếp theo gợi ý** nối câu hỏi nhanh sang màn Trò chuyện; **Nhắc chụp** tích hợp lịch gợi ý `14/28 ngày` và tiến độ mốc điều trị `6–8 / 12 tuần` theo AAD 2024 & NICE NG198 kèm xuất tệp `.ics`, cập nhật ngày điều trị, mở **Báo cáo tổng hợp** Doctor-Ready PDF, xóa từng lần hoặc xóa toàn bộ dữ liệu.

Trình duyệt dùng cookie HttpOnly. Hãy mở lại đúng địa chỉ khi nâng cấp phiên từ giao diện cũ và tạo mã khôi phục trong **Trợ giúp** trước khi xóa cookie nếu cần giữ quyền truy cập. Dữ liệu của các lần lưu mới được dọn sau 90 ngày. Lịch `.ics` đã thêm vào thiết bị cần được xóa riêng trong ứng dụng lịch.

## Kiểm thử giao diện

```powershell
npm.cmd test --prefix frontend
npm.cmd run format:check --prefix frontend
npm.cmd run build --prefix frontend
```

Dùng `npm.cmd run format --prefix frontend` để định dạng mã nguồn theo Prettier (chuẩn LF theo `.gitattributes`).

## Kiểm thử trình duyệt (Playwright)

Cách khuyến nghị (tự mở máy chủ demo ở cổng trống, thư mục dữ liệu tạm và dọn sạch khi kết thúc):

```powershell
uv pip install playwright
.venv\Scripts\python.exe -m playwright install chromium
$env:BROWSER_CHANNEL = ""
.venv\Scripts\python.exe -m tests.web_demo
```

Hoặc chạy với máy chủ demo đang mở sẵn (đặt `$env:ACNE_MODE = "demo"` trước khi khởi động Uvicorn):

```powershell
$env:BROWSER_CHANNEL = ""
.venv\Scripts\python.exe tests/web_flow.py
```

Bài thử dùng camera mô phỏng của Chromium, ảnh hướng dẫn tổng hợp, phiên trình duyệt tạm, kiểm chứng cả viewport Desktop `1366px` lẫn Mobile hẹp `320px`, xác nhận `0 console.error` và `0 pageerror` trên toàn bộ luồng (kể cả `/api/report`) và xóa dữ liệu phiên khi kết thúc. Đặt `ACNE_SCREENSHOTS=1` để lưu ảnh chụp màn hình vào `.web-data/`. Đặt `ACNE_TEST_URL` nếu chạy demo ở cổng khác.
