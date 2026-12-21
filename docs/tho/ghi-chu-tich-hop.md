# Ghi chú tích hợp (TH12)

Kết quả ghép `VisionService` (M1, M2), `M3Service` và `/tracking/compare` bằng code thật, ngày 21/12/2026.
Test: `tests/test_vision_integration.py`. Backend và hội thoại chưa có code nên chưa thử.

## Đã chạy được

- Gộp `{**VisionService().predict(anh), **M3Service().predict(anh)}` ra đủ 7 trường hợp đồng, không trường nào bị ghi đè.
- Đưa `lesions` của hai lần chụp kèm ảnh vào `/tracking/compare` qua HTTP: trả 200, số đếm khớp với M1.
- Cùng một ảnh gửi hai lần: `on_dinh`, 0 tổn thương mới, 0 đã lành.

## Cho Khang: `tracking/compare.py` khi không thấy khuôn mặt

Khi MediaPipe không thấy mặt, nhánh "giả định hai ảnh chụp cùng góc" so thẳng toạ độ pixel. Nếu hai ảnh khác kích thước thì gần như không
ghép được. Thử trên 117 ảnh val, lần chụp hai là chính ảnh đó thu nhỏ còn 90%
([tracking_scale_check.json](ket-qua/tracking_scale_check.json)):

| 17 ảnh không căn chỉnh được | Tổn thương còn giữ |
|---|---|
| Hiện tại | 80 / 369 |
| Nếu quy đổi hộp về kích thước ảnh mốc | 309 / 369 |

Đề xuất ở nhánh `else` (khi có cả hai ảnh), thay cho `new_b_aligned = new_b`:

```python
sx = base_image.shape[1] / new_image.shape[1]
sy = base_image.shape[0] / new_image.shape[0]
new_b_aligned = new_b * np.array([sx, sy, sx, sy])
```

Hai điểm nên xem thêm:

- 5 trên 100 ảnh căn chỉnh được vẫn giữ dưới một nửa số tổn thương, có thể do điểm mốc sai trên ảnh cận mặt.
- Luật "1 nốt/nang mới là xấu đi" rất nhạy với lỗi phân loại. Phía Thọ đã đặt ngưỡng 0,7, nhưng chạy qua `/tracking/compare` thật,
  65/584 lượt (11,1%) trên test vẫn báo "xấu đi" sai: 20/292 khi ảnh sáng hơn 10%, 45/292 khi ảnh nhỏ hơn 10%
  ([revisit_eval.json](ket-qua/revisit_eval.json)). Sửa phần quy đổi cỡ ảnh ở trên sẽ giúp nhóm ảnh không thấy mặt. Có thể đòi `type_score` cao hơn hoặc ít nhất 2 nốt mới; cần cả nhóm chốt.

## Cho Phúc

- Tạo `VisionService()` và `M3Service()` một lần lúc khởi động, không tạo lại mỗi yêu cầu.
- `ValueError` từ `predict()` nghĩa là ảnh không đọc được hoặc quá nhỏ: trả HTTP 400 kèm nội dung lỗi.
- Lưu ảnh gốc cùng `lesions`, vì `/tracking/compare` cần cả ảnh lẫn hộp theo đúng kích thước ảnh đó.
- Nếu `warnings` của `/tracking/compare` báo không căn chỉnh được, nhắc người dùng chụp lại đủ khuôn mặt.

## Cho Khoa

- `acne_type_probs` có thể thiếu lớp bị gộp khi train (ví dụ `mun_corticoid`), xem `vision/m3/service.py`.
