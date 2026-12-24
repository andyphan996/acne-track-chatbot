# Tích hợp AcneTrack và kiểm thử chéo

Ngày 23/12/2026. Bản làm việc trên `main` tại `19314aa` lấy có chọn lọc các phần từ `phuc/web-integration` tại `63cff6e`. Đây là bảng công việc cục bộ của nhóm subagent. Mã nguồn chưa được stage, commit hoặc push.

## Phân công và kết quả

| Vòng | Vai trò | Kết quả |
|---|---|---|
| Tích hợp | Giao diện | Chuyển ba màn hình React sang API của main, bổ sung kết quả ảnh, lịch và báo cáo. |
| Tích hợp | Hội thoại | Lưu từng lượt, xác nhận dấu hiệu, khôi phục phiên, cải thiện BM25. |
| Tích hợp | Ảnh và đánh giá | Kết hợp cổng ảnh và checklist, kiểm tra định dạng, bảo vệ kết quả KG8. |
| Kiểm thử chéo | QA giao diện | Thử camera bị từ chối, tải lại, nhắc lịch, xóa ảnh và màn hình 320–1366 px. Đã sửa mất lịch nhắc, ảnh trả về trễ ghi đè ảnh mới và báo cáo tràn ngang. |
| Kiểm thử chéo | QA API và dữ liệu | 10 ca bao gồm hai tab cập nhật đồng thời, chuyển phiên cũ, lỗi mô hình, cache và ảnh trùng thời điểm. Đã dùng thứ tự SQLite khi bản cũ ghi hai lần chụp cùng giây. |
| Kiểm thử chéo | QA hội thoại | Đã sửa nhận diện một số câu phủ định và câu hỏi thêm, giữ cảnh báo khi mở dữ liệu cũ và kiểm tra xác nhận sau khi tải lại. |

Phần tích hợp chung gồm phiên trình duyệt, FastAPI, SQLite, kiểm tra đồng ý, bộ nhớ đệm, in báo cáo, Docker, CI và chạy lại các bài kiểm tra sau sửa lỗi.

## Đối chiếu 22 hạng mục

| Mục | Chức năng đã tích hợp | Mã và kiểm tra |
|---|---|---|
| 1 | React 19 và Vite, tải Chat và History khi cần | `frontend/main.jsx`, `npm run build` |
| 2 | Tải ảnh, kéo thả, ảnh mẫu trong chế độ demo | `frontend/Capture.jsx` |
| 3 | Dừng camera khi rời trang, bỏ qua kết quả cũ | `Capture.jsx`, `tests/web_flow.py` |
| 4 | Ảnh tĩnh JPG, PNG, WebP, giới hạn 10 MiB, 16 triệu pixel, cạnh ngắn 480 px, góc nghiêng, MediaPipe hoặc Haar | `backend/quality.py`, `tests/test_web_quality.py` |
| 5 | Khung tổn thương theo tỉ lệ ảnh, có thể ẩn và hiện | `frontend/ScanPhoto.jsx` |
| 6 | Vết thâm có ký hiệu và số đếm riêng | `ScanPhoto.jsx` |
| 7 | Chat, nguồn, kết quả và mức phù hợp | `frontend/Chat.jsx` |
| 8 | Lưu từng lượt với phiên bản, từ chối ghi đè bằng HTTP 409 | `backend/chat.py`, `backend/db.py` |
| 9 | Tiếp tục hội thoại khi tải lại trang | `tests/web_flow.py` |
| 10 | Gợi ý ô sàng lọc, người dùng xác nhận cả khi hỏi thêm | `dialogue/step.py`, `tests/test_chat_integration.py` |
| 11 | Tìm nội dung bằng BM25, giữ E5 và lọc câu trả lời | `dialogue/rag.py`, `dialogue/tests/test_safety_rag.py` |
| 12 | Đối chiếu ảnh, số lượng từng vùng, biểu đồ | `frontend/History.jsx` |
| 13 | Cache theo mốc và điều trị, loại bỏ khi xóa ảnh | `backend/app.py`, `tests/backend/test_sessions_tracking.py` |
| 14 | Nhắc trong trình duyệt và xuất lịch .ics | `frontend/local.js`, `History.jsx` |
| 15 | In chi tiết hoặc báo cáo tổng hợp theo chế độ | `/api/report`, `History.jsx` |
| 16 | Cookie HttpOnly, nâng cấp mã X-User cũ trên cùng địa chỉ | `/api/health`, `backend/db.py` |
| 17 | Cả frontend và backend yêu cầu đồng ý trước khi lưu | `POST /api/scans` |
| 18 | Xóa từng lần chụp hoặc toàn bộ ảnh, dữ liệu và phiên | `DELETE /api/users/me` |
| 19 | Dùng M1/M2 và M3 của main, chế độ real báo 503 khi thiếu mô hình | `backend/services.py` |
| 20 | Tách demo với thật khi theo dõi, xuất báo cáo và đánh giá KG8 | `realset/evaluate.py`, `tests/realset/test_evaluate_upload.py` |
| 21 | Docker dựng React riêng, E5 nằm ngoài thư mục gắn trọng số | `backend/Dockerfile`, `docker-compose.yml` |
| 22 | CI dựng React, chạy pytest và Playwright trong phiên tạm | `.github/workflows/tests.yml`, `tests/web_demo.py` |

## Cách xác minh

Dùng môi trường đã cài các thư viện của dự án và Playwright. Đặt `E5_DIR` tới thư mục có `model.onnx` cùng `tokenizer.json` để kiểm tra thêm tìm kiếm vector. Dùng `tokenizers>=0.20,<1` theo tệp phụ thuộc. Các ca trình duyệt dùng máy chủ riêng và cơ sở dữ liệu tạm.

```powershell
npm.cmd run build --prefix frontend
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check vision data tests
.venv/Scripts/python.exe -m pytest tests dialogue/tests -ra --basetemp=".pytest_cache/run-$([guid]::NewGuid())"
.venv/Scripts/python.exe -m tests.web_demo
docker compose config --quiet
```

## Phạm vi đã kiểm tra

- Lượt cuối chạy toàn bộ `tests` và `dialogue/tests` với E5 thật trong môi trường tạm của uv. Có 316 ca đạt, 8 ca bỏ qua vì thiếu trọng số M1/M2, không có ca thất bại. Hai cảnh báo của scikit-learn thuộc bài thử hệ số kappa với dữ liệu chỉ có một nhãn. 64 ca RAG nằm trong tổng số trên.
- Build React, Ruff, Playwright Chrome và kiểm tra cấu hình Docker Compose đều đạt.
- M3 ONNX trong repo đã chạy qua bài kiểm tra trọng số. Các thử nghiệm bố cục di động dùng trình duyệt trên máy tính. Kết quả kiểm thử kỹ thuật không xác nhận độ chính xác y khoa.
- Máy thiếu trọng số M1/M2 và dịch vụ Qwen thật. Docker Engine chưa chạy nên chưa xác minh bản dựng container. GitHub Actions chưa chạy từ xa.
- SQLite của main được nâng cấp khi khởi động. Các bài test dùng bản ghi mô phỏng. Dữ liệu thử riêng ở `.web-data/visits.sqlite3` được giữ nguyên, không nhập tự động vào lịch sử main.

## Rà soát theo bản đánh giá ngày 24/12/2026

| Vai trò | Phần thực hiện và kiểm tra |
|---|---|
| Hội thoại | Sàng lọc cả khi ảnh không đếm được tổn thương, xử lý dấu hiệu cần dừng, lưu ghi chú có xác nhận và hỗ trợ quay lại một lượt. |
| Theo dõi | Thêm giới hạn dữ liệu, khóa MediaPipe, tính diện tích từ phép biến đổi, đo mức đỏ trên cặp tổn thương và báo chưa đủ thời gian khi chụp cùng ngày. Đạt 54 ca kiểm thử trong phạm vi tracking và công cụ đánh giá cặp ảnh. |
| Giao diện | Thu nhỏ ảnh trước khi gửi, hướng dẫn HEIC, hỗ trợ xem ảnh và màn hình hẹp, tăng vùng chạm, bổ sung xác nhận xóa và xử lý yêu cầu đến trễ. |
| Backend | Phiên riêng, chuyển mã cũ một lần, API đánh giá tắt mặc định, giới hạn yêu cầu, lịch dọn sau 90 ngày cho lần lưu mới, mã khôi phục, dữ liệu cũ giữ thời hạn cũ. Sửa cache, ngày điều trị, báo cáo và xử lý ảnh bị mất. |
| DevOps | Dựng image từ các tệp chạy cần thiết, chạy bằng người dùng không phải root, cố định digest và phiên bản tải. Thêm kiểm tra Docker, mã Python và React vào CI. Cấu hình Compose hợp lệ trên máy này. |
| Hồ sơ | [Báo cáo tổng hợp KH9/PH9/PH10](bao-cao-tong-hop.md), [thuyết minh cập nhật](thuyet-minh-cap-nhat.docx), [slide bảo vệ](bao-ve-acnetrack.pptx) và chỉnh số liệu, checklist trong báo cáo nhóm. |
| Bàn giao mô hình | Công việc theo người phụ trách, số liệu mốc, tiêu chí xác minh và phụ thuộc pilot tại [bàn giao mô hình](ban-giao-mo-hinh.md). |

### Mốc kiểm chứng còn lại

- P0-4. Docker Engine cần sẵn sàng và cần đủ bộ trọng số riêng để chạy hệ thống thật. CI GitHub chưa được kích hoạt từ bản làm việc cục bộ. Việc xử lý lịch sử Git và quyền truy cập kho thuộc chủ kho.
- P0-5 và PH10. Pilot ảnh, hội thoại và video Android/iOS cần người tham gia hoặc thiết bị thật. Có kịch bản trong hồ sơ tổng hợp.
- P1-1 và P1-2. Các thay đổi mô hình, hiệu chỉnh, dữ liệu, nội dung chuyên môn và phép đo được liệt kê trong bàn giao.
- P2-1 và P2-2. Cần thẩm định chuyên môn và quyền sử dụng dữ liệu. Mã hóa tại nơi lưu, cơ chế sao lưu, proxy triển khai, giám sát, cơ sở dữ liệu và lưu trữ đối tượng, hàng đợi GPU và kiểm thử tải phụ thuộc môi trường triển khai. Bản hiện tại dùng SQLite và một worker.

### Kiểm thử bản cập nhật

- Pytest phần ứng dụng và công cụ đánh giá đạt 309 ca. Hai ca tìm kiếm vector bỏ qua vì môi trường thử thiếu E5. Ca yêu cầu mô hình thị giác thật được loại khỏi lượt này.
- 23 ca API phục hồi phiên và dữ liệu nằm trong lượt pytest trên. Có kiểm thử hai yêu cầu dùng chung mã, hồ sơ cũ, hết hạn và tệp ảnh bị khóa.
- Vitest đạt 11 ca. Playwright chạy trên Chromium với camera mô phỏng, phiên tạm và ảnh mẫu. Prettier, kiểm tra cấu hình Compose và kiểm tra khoảng trắng Git đạt.
- Ruff còn ba cảnh báo đã biết trong mã M3. CI ghi nhận từng cảnh báo và chặn lỗi mới.
