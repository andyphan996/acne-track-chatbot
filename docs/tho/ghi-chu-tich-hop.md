# Ghi chú tích hợp (TH12)

Kết quả ghép `VisionService` (M1, M2), `M3Service` và `/tracking/compare` bằng code thật, ngày 21/12/2026, đo lại 22/12/2026.
Test: `tests/test_vision_integration.py`. Hội thoại thử trên nhánh `khoa/dialogue` (`f2dabf0`, PR 1, chưa merge). Backend chưa có code nên chưa thử.

## Đã chạy được

- Gộp `{**VisionService().predict(anh), **M3Service().predict(anh)}` ra đủ 7 trường hợp đồng, không trường nào bị ghi đè.
- Đưa `lesions` của hai lần chụp kèm ảnh vào `/tracking/compare` qua HTTP: trả 200, số đếm khớp với M1.
- Cùng một ảnh gửi hai lần: `on_dinh`, 0 tổn thương mới, 0 đã lành.

## Cho Khang: chạy KG8 không cần backend

`realset.evaluate predict` chỉ lấy được M1, M2 qua API của Phúc. Khi chưa có backend, dùng:

```bash
python -m vision.predict_folder        # data/realset/images -> data/realset/predictions.jsonl
python -m realset.evaluate score       # mốc mặc định đã trỏ đúng file
python -m realset.track_visits         # KG10: so các lần chụp của cùng một người
```

Cần gói trọng số của Thọ trong `models/`; `vision/m3/weights/m3.onnx` của Khang đã có sẵn trong repo (từ 22/12/2026). Trên CPU mất khoảng 2 giây mỗi ảnh.

- **Đã diễn tập trên 292 ảnh test ACNE04:** QWK 0,863 và độ phủ 0,914 trùng TH10, tức là cùng cách tính.
- **Dùng mốc [kg8_reference.json](ket-qua/kg8_reference.json), không dùng `m12_test_metrics.json`.** KG8 cộng `counts_by_type`, không gồm đốm thâm,
  nên MAE mốc là **9,29**. Số 8,05 của TH10 có gồm đốm thâm; so với số đó thì M1 sẽ bị tính là kém đi dù không phải.
- MAE còn phụ thuộc số mụn mỗi ảnh. Ảnh điện thoại ít mụn hơn sẽ có MAE nhỏ hơn mà không có nghĩa là M1 tốt hơn; nên ghi kèm số tổn thương trung bình.
- **M3 trên ACNE04:** 222/292 ảnh (76%) có lớp cao nhất là mụn trứng cá, 62 ảnh ra "khác"; tập conformal chứa mụn trứng cá ở 91,4% ảnh.

## Module theo dõi sau khi Khang sửa

Khi MediaPipe không thấy mặt, bản cũ so thẳng toạ độ pixel nên ảnh khác kích thước gần như không ghép được. Khang đã sửa ở `e18e4e3`.
Đo lại bằng hai lần chụp giả lập của cùng một khuôn mặt, 292 ảnh test ([revisit_after_fix.json](ket-qua/revisit_after_fix.json)):

| Ảnh lần hai nhỏ hơn 10% | Trước | Sau |
|---|---|---|
| Tổn thương còn giữ | 3.823 / 5.555 | 4.541 / 5.555 |
| Báo nhầm "xấu đi" | 45 / 292 | 39 / 292 |

Còn lại, cần cả nhóm chốt: luật "1 nốt/nang mới là xấu đi" rất nhạy với lỗi phân loại. Tính cả nhóm ảnh sáng hơn 10%, vẫn có 59/584 lượt (10,1%)
báo nhầm. Có thể đòi `type_score` cao hơn hoặc ít nhất 2 nốt mới, nhưng nới luật cũng có thể bỏ sót ca nặng.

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
