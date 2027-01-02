# Phân công chi tiết — KHANG (Thị giác M3 & Theo dõi: Cờ Đỏ Nền/Corticoid, Tin cậy So sánh & Lọc Ảnh Nhầm)

- **Nhánh Git:** `khang/barrier-tracking-quality` (tạo mới từ `main`)
- **Mục tiêu cốt lõi:** Tăng độ tin cậy thực tế cho 2 điểm mạnh vượt trội của AcneTrack so với `acne-track.com`: (1) phối hợp tín hiệu ảnh cho **Lá chắn chống Kem Trộn**, (2) **So sánh Trước/Sau trung thực theo điều kiện ánh sáng** để người dùng không bị "ảo giác đỡ mụn" do chụp sáng hơn.
- **Ranh giới tệp được chạm:**
  - `tracking/redness.py`, `tracking/compare.py`, `tracking/schemas.py`
  - `vision/m3/*` (chỉ kiểm thử/tinh chỉnh ngưỡng an toàn, **không thay thế `models/m3_ket_hop/m3.onnx` đang chạy ổn** trừ khi bản mới vượt benchmark)
  - `tests/tracking/*`, `tests/m3/*`
  - Tài liệu đặc tả Nhịp 2 trong `docs/khang/`
- **KHÔNG sửa:** `backend/*`, `frontend/*`, `dialogue/*`, `vision/service.py` (của Thọ).

---

## Danh sách Đầu việc (`KG-H1` → `KG-H4`)

### `KG-H1` — Chỉ số Đỏ nền Lan tỏa & Cờ Thị giác Nghi Kích ứng / Corticoid (`tracking/redness.py`)
Theo `docs/phan-cong-va-du-lieu.md`, không có bộ dataset công khai lớn cho mụn do corticoid/kem trộn. Thay vì cố train model nặng thiếu dữ liệu, xây dựng một hàm thị giác cổ điển minh bạch, chạy nhanh (< 20 ms/ảnh, 0 MB RAM mô hình thêm) trong `tracking/redness.py`:
1. Lấy vùng da hai bên má và mặt (từ landmark MediaPipe đã có), **loại trừ các hộp tổn thương mụn đơn lẻ (`lesions`)** để chỉ đo **nền da xung quanh**.
2. Tính **Chỉ số Đỏ nền Lan tỏa (`erythema_score` chuẩn hóa `0.0–1.0`)** dựa trên kênh `a*` trong CIE-Lab (so sánh chênh lệch đỏ giữa vùng má với vùng chuẩn ít kích ứng như trán trên/cằm hoặc phân bố chuẩn).
3. Viết hàm `assess_skin_barrier(image_rgb, landmarks, lesions) -> dict` trả về đúng hợp đồng [README.md](README.md#42-trường-tùy-chọn-bổ-sung-từ-thọ-visionservicepy-và-khang-tracking):
   ```json
   {
     "skin_barrier_alert": {
       "level": "binh_thuong | nhay_cam | nghi_kich_ung",
       "erythema_score": 0.62,
       "note": "Vùng da nền có dấu hiệu đỏ lan tỏa nhẹ; ưu tiên chăm sóc dịu nhẹ và tránh sản phẩm bào mòn."
     }
   }
   ```
   *(Lưu ý ngôn ngữ: luôn ở mức **cảnh báo tham khảo**, KHÔNG khẳng định "bạn bị nhiễm corticoid" — tín hiệu này sẽ được Web của Phúc kết hợp với câu hỏi `kem_tron` của Khoa và tab `#shield`.)*
- **DoD:** Unit test trên ảnh tổng hợp (nền da thường vs nền da đỏ lan tỏa vùng má) trong `tests/tracking/` pass 100%; không lỗi khi `landmarks` thiếu hoặc `lesions` rỗng.

### `KG-H2` — Điểm Tin cậy Đồng nhất Ánh sáng giữa 2 Lần Chụp (`tracking/compare.py`)
Một nhược điểm lớn của `acne-track.com` là chụp lần sau dưới đèn sáng trắng hơn khiến vết đỏ mờ đi, app báo "cải thiện" ảo.
1. Trong `tracking/compare.py`, trên cặp ảnh Trước/Sau đã căn chỉnh landmark:
   - Đo chênh lệch độ sáng trung bình `|ΔL*|` và chênh lệch cân bằng trắng `|Δa*|`, `|Δb*|` trên vùng da nền.
   - Quy đổi thành điểm tin cậy `score` trong `[0.0, 1.0]`, cờ `reliable: bool` (ví dụ `True` nếu `score >= 0.7`), và câu cảnh báo ngắn tiếng Việt `warning` khi ánh sáng chênh lệch quá lớn (VD: *"Ảnh chụp lần sau sáng hơn đáng kể, vết đỏ có thể trông nhạt hơn thực tế. Nên chụp lại dưới cùng ánh sáng phòng."*).
2. Giữ nguyên 100% các trường cũ của `compare()` và bổ sung trường tùy chọn:
   ```json
   "lighting_consistency": {
     "score": 0.84,
     "reliable": true,
     "warning": null
   }
   ```
- **DoD:** Unit test kiểm chứng cặp ảnh cùng sáng (`reliable: true`, `warning: null`) vs ảnh sau tăng sáng mạnh/ám vàng (`reliable: false`, có `warning`); toàn bộ `pytest tests/tracking` hiện có pass 100%.

### `KG-H3` — Kiểm thử Hồi quy M3 Lọc Ảnh Không phải Da (`m3_ket_hop`)
Khi thêm tính năng **Soi ảnh sản phẩm (`#shield`)**, rất dễ có người dùng **tải nhầm ảnh chai mỹ phẩm hoặc ảnh chụp màn hình Shopee vào màn Chụp da mặt (`#capture`)**.
1. Thu thập 15–20 ảnh thử nghiệm công khai/tự chụp không chứa mặt người (chai sữa rửa mặt, tuýp kem, ảnh chụp màn hình Shopee/TikTok, bàn tay, vật dụng) — **không commit ảnh thật nhạy cảm lên Git**.
2. Chạy kiểm thử cổng `looks_like_skin` của `m3_ket_hop` và ghi nhận báo cáo ngắn (`docs/khang/kiem-thu-loc-anh-san-pham.md`): tỷ lệ chặn đúng ảnh sản phẩm vs tỷ lệ giữ đúng ảnh mặt thật.
3. Nếu phát hiện ngưỡng lọc cần tinh chỉnh nhẹ (hoặc thông điệp gợi ý chuyển sang tab `#shield`), đề xuất rõ để Phúc gắn vào màn `#capture`.
- **DoD:** Báo cáo số liệu rõ ràng; không làm giảm tỷ lệ nhận đúng ảnh khuôn mặt thật.

### `KG-H4` — Đặc tả Kỹ thuật Nhịp 2 & Bộ Ảnh Mẫu Theo dõi Sạch
1. Viết tài liệu 1 trang (`docs/khang/lo-trinh-tracking-nhip-2.md`) mô tả 2 nâng cấp Nhịp 2 tạo lợi thế dài hạn:
   - **Per-lesion Matching:** ghép cặp từng tọa độ tổn thương sau căn chỉnh landmark để tách rõ *"nốt cũ đã xẹp"* vs *"nốt mới vừa mọc"* thay vì chỉ trừ tổng số lượng.
   - **Tương quan Môi trường & Thói quen:** đối chiếu diễn tiến mụn với độ ẩm / chỉ số bụi mịn PM2.5 (AQI tại TP.HCM, Hà Nội) và nhật ký thói quen.
2. Chuẩn bị 1 cặp ảnh minh họa tổng hợp (synthetic, dùng `tracking/sim.py` hoặc ảnh sạch được phép) để kiểm thử & trình diễn màn So sánh Trước/Sau khi demo.

---

## Lệnh tự kiểm thử trước khi mở PR

```powershell
git switch -c khang/barrier-tracking-quality
.venv\Scripts\python.exe -m ruff check tracking vision\m3 tests\tracking tests\m3
.venv\Scripts\python.exe -m pytest tests\tracking tests\m3 -rs
```

> **Lưu ý cho AI Agent (nếu Khang dùng trợ lý AI hỗ trợ):** Không đổi tên trường cũ của `tracking/compare.py` hay `tracking/schemas.py`, chỉ thêm trường tùy chọn (`lighting_consistency`) và hàm mới `assess_skin_barrier` trong `tracking/redness.py`. Không cài thư viện mới ngoài `backend/requirements.txt`, không commit ảnh người thật hay file `.onnx`.
