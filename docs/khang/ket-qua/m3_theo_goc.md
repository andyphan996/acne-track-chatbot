# M3 theo góc chụp (26/12/2026)

Đo bằng `python -m vision.m3.eval_by_view` trên Kaggle, 506 ảnh val + test. Góc do MediaPipe xác định, không phải người gán.
Số đầy đủ kèm khoảng tin cậy: [m3_theo_goc.json](m3_theo_goc.json).

Độ chính xác trên tập **test**:

| Nhóm ảnh | Số ảnh | EfficientNet-B3 (đang dùng) | DINOv2-base | CLIP ViT-B/32 |
|---|---|---|---|---|
| Tất cả | 248 | 0,726 | 0,790 | 0,794 |
| Chính diện | 38 | 0,737 | 0,816 | 0,868 |
| Nghiêng (13 trái, 6 phải) | 19 | 0,632 | 0,737 | 0,842 |
| MediaPipe không thấy mặt | 191 | 0,733 | 0,791 | 0,775 |

- **Dữ liệu gần như không có mặt nghiêng:** 26/506 ảnh (5%). 413/506 (82%) là ảnh MediaPipe không thấy mặt, chủ yếu là ảnh cận cảnh, trong khi ứng dụng nhận ảnh cả khuôn mặt.
- EfficientNet-B3 thấp hơn ở ảnh nghiêng (0,632 so với 0,737), nhưng 19 ảnh là quá ít để kết luận.
- **Trái / phải:** lật gương ảnh thì 93,1% ảnh giữ nguyên dự đoán; độ chính xác test 0,726 (ảnh gốc) và 0,742 (ảnh lật). M3 không thiên về một bên.
- Macro-F1 giữa các góc không so trực tiếp được vì mỗi góc có số lớp khác nhau. Ảnh nghiêng chỉ có 3 lớp: khác, mụn trứng cá, rosacea.
- Ngưỡng conformal hiệu chỉnh trên chính val + test này, nên độ phủ trong tệp JSON không phải đánh giá độc lập.
- M1, M2 theo góc: [m12_theo_goc.md](m12_theo_goc.md).

## Chia vùng mặt khi quay (mô phỏng)

Xoay 3D một khuôn mặt mẫu, so vùng của 1.500 điểm với lúc nhìn thẳng (chỉ điểm còn thấy được). Khuôn mẫu và mặt thử là cùng một người, nên số trên người khác sẽ thấp hơn.

| Góc quay | Luật cũ | Luật mới |
|---|---|---|
| 10° | 91% | 100% |
| 30° | 76% | 98–99% |
| 45° | 59% | 90% |
| 60° | 42–48% | 86% |
