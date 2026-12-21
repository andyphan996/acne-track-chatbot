# Ghi chú tích hợp (TH12)

Kết quả ghép `VisionService` (M1, M2), `M3Service` và `/tracking/compare` bằng code thật, ngày 21/12/2026.
Test: `tests/test_vision_integration.py`. Hội thoại thử trên nhánh `khoa/dialogue` (`f2dabf0`, PR 1, chưa merge). Backend chưa có code nên chưa thử.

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

## Cho Khoa: nhánh `khoa/dialogue`

- **Ghép được.** 117/117 ảnh val đi từ ảnh qua M1, M2, M3 rồi `/dialogue/step` đến câu trả lời cuối, không lỗi khóa nào
  ([dialogue_check.json](ket-qua/dialogue_check.json)). Câu trả lời của người dùng là giả lập.
- **Cờ đỏ dễ bật nhầm.** Luật `nodule >= 1` và `dau = co` dừng hội thoại ngay. Bộ đếm nốt/nang còn báo nhầm: trong 58 ảnh val có nhãn mà không
  có nốt, 17 ảnh (29%) bị đếm ít nhất một nốt. Người có mụn nhẹ và trả lời "có đau" có thể bị báo cờ đỏ. Đề xuất: không dừng chỉ vì số đếm
  từ ảnh, mà hỏi lại "có nốt lớn sưng đau không". Cần cả nhóm chốt, vì nới luật cũng có thể bỏ sót ca nặng.
- **Merge vào `main` đang xung đột** ở `.gitignore` (giữ cả hai phần) và `dialogue/README.md` (lấy bản của nhánh). Giữ dòng
  `!vision/m3/weights/` ở sau `models/`.
- **Trên Windows** cần `PYTHONUTF8=1`, nếu không 7 test hỏng vì `read_text()` thiếu `encoding="utf-8"` (`finetune/make_data.py` dòng 37 và 231,
  `tests/test_kiemthu.py`). Khi có biến này: 133 qua, 1 lỗi là `test_answerable_questions_pass_the_gate` ("bị rosacea cần tránh gì"). Máy thử
  không có model e5 nên có thể do chỉ chạy BM25; nhờ Khoa xem lại.
- `acne_type_probs` có thể thiếu lớp bị gộp khi train (`mun_corticoid`). Hội thoại đã tự tách lại, không cần sửa.
