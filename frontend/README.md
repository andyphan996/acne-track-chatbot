# AcneTrack · React 19 và Vite

Phúc phụ trách giao diện. Các lệnh sau chạy tại thư mục gốc dự án. Cần Node.js 22.12+ và [backend FastAPI](../backend/README.md).

## Chạy giao diện

```powershell
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
.venv/Scripts/python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Mở [AcneTrack](http://127.0.0.1:8000). Khi phát triển, giữ FastAPI ở cổng 8000 và chạy `npm.cmd run dev --prefix frontend` trong cửa sổ khác. Vite chuyển các yêu cầu API về FastAPI. Dùng cùng tên máy chủ khi muốn giữ cookie giữa hai cổng.

- **Chụp ảnh** dùng camera hoặc tệp. Trình duyệt thu gọn ảnh có cạnh dài trên 2048 px hoặc dung lượng trên 10 MB rồi gửi đến máy chủ để kiểm tra. Hãy xuất ảnh HEIC thành JPEG trước khi gửi. Chỉ lưu sau khi người dùng đồng ý và nhấn nút lưu. Ảnh hướng dẫn trong `public/guide.png` là ảnh AI tạo cho giao diện. Chế độ demo có nút dùng ảnh này. Khi chạy build, Vite dùng Sharp tạo bản WebP có tên theo nội dung trong `dist/assets/`.
- **Trò chuyện** mở lần chụp gần nhất. Mỗi lần chụp có hội thoại riêng. Trả lời bằng các lựa chọn, xác nhận thông tin khi nhập tự do, xem nguồn trong phần trả lời. Nếu chưa bật bộ đọc Qwen, dùng các nút để trả lời. Sau khi kết thúc có thể hỏi thêm về chăm sóc da nếu không có cảnh báo dừng.
- **Kết quả ảnh** có nút ẩn hoặc hiện khung màu cho tổn thương và vết thâm, cùng bảng xác suất. Khi ảnh gợi ý nốt lớn, hãy kiểm tra ô được chọn sẵn trước khi xác nhận. Có thể phóng to ảnh và quay lại câu trước khi nút này xuất hiện. Trợ lý lưu từng lượt đã gửi để bạn tiếp tục sau khi tải lại trang.
- **Theo dõi** so ảnh mới với lần đầu cùng chế độ, hiển thị số lượng theo vùng, in lần đã chọn hoặc mở báo cáo tổng hợp. Bạn có thể cập nhật ngày bắt đầu điều trị cho lần chụp đang chọn. Chỉ bấm **Lưu thay đổi** khi muốn chỉnh dữ liệu. Bạn có thể đặt nhắc trong trình duyệt, tải lịch `.ics`, xóa từng lần chụp hoặc xóa toàn bộ dữ liệu.

Trình duyệt dùng cookie HttpOnly. Hãy mở lại đúng địa chỉ khi nâng cấp phiên từ giao diện cũ và tạo mã khôi phục trong Trợ giúp trước khi xóa cookie nếu cần giữ quyền truy cập. Dữ liệu của các lần lưu mới được dọn sau 90 ngày. Lịch đã thêm vào thiết bị cần được xóa riêng trong ứng dụng lịch.

## Kiểm thử giao diện

```powershell
npm.cmd test --prefix frontend
npm.cmd run format:check --prefix frontend
```

## Kiểm thử trình duyệt

Đặt `$env:ACNE_MODE = "demo"` trước khi khởi động máy chủ. Trong cửa sổ khác, dùng Chrome đã cài và Playwright Python.

```powershell
uv pip install playwright
.venv/Scripts/python.exe tests/web_flow.py
```

Bài thử dùng camera mô phỏng của Chromium, ảnh hướng dẫn, phiên trình duyệt tạm và xóa dữ liệu của phiên đó khi kết thúc. Đặt `ACNE_SCREENSHOTS=1` để lưu ảnh chụp màn hình vào `.web-data/`. Đặt `ACNE_TEST_URL` nếu chạy demo ở cổng khác.

Dùng `npm.cmd run format --prefix frontend` để định dạng mã nguồn.
