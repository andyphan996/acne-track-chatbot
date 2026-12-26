# M1, M2 theo góc mặt (26/12/2026)

Đo bằng `python -m vision.eval_by_view` trên 292 ảnh test ACNE04, trọng số ONNX của Thọ, CPU. Góc do MediaPipe xác định.
Tổng cả tập trùng mốc [kg8_reference.json](../../tho/ket-qua/kg8_reference.json) (MAE 9,29, QWK 0,863, độ phủ 0,914).
Số đầy đủ kèm khoảng tin cậy: [m12_theo_goc.json](m12_theo_goc.json).

| Góc | Số ảnh | Số tổn thương thật TB | M1: sai số đếm TB (MAE) | MAE / số thật | M2: đúng mức độ | QWK | Độ phủ |
|---|---|---|---|---|---|---|---|
| Tất cả | 292 | 25,4 | 9,29 | 37% | 79,8% | 0,863 | 0,914 |
| Thấy má trái | 116 | 21,5 | 7,65 | 36% | 76,7% | 0,733 | 0,905 |
| Thấy má phải | 131 | 29,3 | 10,94 | 37% | 80,2% | 0,822 | 0,916 |
| Chính diện | 2 | – | – | – | – | – | – |
| Không thấy mặt | 43 | 22,8 | 8,27 | 36% | 88,4% | 0,957 | 0,953 |

Số đếm chỉ tính trên 238 ảnh có nhãn chuyên gia Acne04-v2 (107 trái, 116 phải, 15 không thấy mặt).

- **Trái và phải tương đương:** sai số tương đối 36% và 37%. MAE ảnh phải cao hơn vì các ảnh đó có nhiều mụn hơn.
- **M1 đếm thiếu** trung bình 7,1 tổn thương mỗi ảnh.
- **Chưa có số đo cho ảnh chính diện:** ACNE04 chỉ có 2 ảnh. Độ chính xác của M1, M2 trên ảnh selfie chính diện vẫn chưa biết.
- **Cổng chất lượng:** luật cũ cho qua 1/292 ảnh, luật mới 137/292 khi gửi đúng ô. Ảnh còn bị chặn chủ yếu vì quá gần (72), quay quá nhiều (29), không thấy mặt (31), quá nhỏ (22). Một ảnh có thể có nhiều lý do.
