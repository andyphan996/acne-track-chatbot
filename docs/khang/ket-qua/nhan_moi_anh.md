# Nhận mọi ảnh da mặt (27/12/2026)

Trước đây cổng ảnh từ chối ảnh nghiêng, chụp sát hoặc không thấy đủ mặt. Nay chỉ chặn ảnh không phân tích được, còn lại nhận và nhắc.

## Vì sao nới

292 ảnh test ACNE04, mức độ mụn do M2 đoán:

| Theo luật cũ | Số ảnh | M2 đúng mức độ | M1: sai số đếm / số thật |
|---|---|---|---|
| Được nhận | 137 | 80,3% | 0,36 |
| Bị chặn | 155 | 79,4% | 0,37 |

Ảnh bị chặn được đoán đúng ngang ảnh được nhận. **Luật mới nhận 284/292 ảnh**; 8 ảnh còn bị chặn đều có cạnh ngắn dưới 240 px. M2 đúng 79,2% trên 284 ảnh này.

## Còn chặn gì

Tệp hỏng hoặc quá lớn, cạnh ngắn dưới 240 px, quá mờ, quá tối, cháy sáng nặng, không có da, và ảnh ô má trái / phải chụp nhầm bên hoặc chưa quay.

Khi không thấy khuôn mặt, ứng dụng hỏi CLIP trong M3 "ảnh này có phải da người không" (đầu ra `skin`, ngưỡng 0,7):

| Tập ảnh | Được nhận là da |
|---|---|
| 506 ảnh da val + test của M3, đủ Fitzpatrick 1–6 | 506 (thấp nhất 0,97) |
| 38 ảnh ACNE04 không thấy mặt | 38 (thấp nhất 0,997) |
| 500 ảnh Imagenette (vật, động vật, cảnh) | 0 (cao nhất 0,61) |

Ngưỡng được chọn trên chính các ảnh này. Fitzpatrick 6 chỉ có 4 ảnh. Chưa thử vùng da khác mặt: ứng dụng có thể nhận ảnh da tay, da lưng.
M3 bản dự phòng (EfficientNet-B3) không có đầu ra này, khi đó ứng dụng xét màu da, kém chính xác hơn nhiều.

## Ảnh kém chất lượng

24 ảnh ACNE04 (6 ảnh mỗi mức độ) được làm xấu đi:

| Ảnh | M2 đúng mức độ | Số nốt M1 đếm được so với ảnh gốc |
|---|---|---|
| Gốc | 79% | 100% |
| Độ sáng 55 / 38 | 71% / 62% | 93% / 87% |
| Độ nét 10 / 6 | 83% / 79% | 56% / 50% |
| Cạnh ngắn 400 / 250 px | 83% / 75% | 47% / 41% |

- Mỗi dòng chỉ có 24 ảnh, nên chênh lệch vài phần trăm ở M2 không có ý nghĩa.
- Ảnh có cạnh dài dưới 1024 px được phóng lên 1024. Trên 12 ảnh khác thu về 400 px: đếm được 29% số nốt thật khi không phóng, 44% khi phóng (ảnh gốc 62%).
- Ảnh mờ, nhỏ hoặc chụp xa đếm thiếu nhiều nốt, nên **không được so với lần chụp khác**. Hai ảnh khác góc mặt cũng vậy. Làm khác đi sẽ báo nhầm là da cải thiện.

## Thời gian (CPU Intel Core Ultra 7 155U)

- Ảnh đầu tiên sau khi mở máy chủ trước đây lâu hơn khoảng 12 giây. Nay mô hình tự chạy thử một ảnh trống lúc mở (khoảng 15 giây, chạy nền).
- Mỗi ảnh 2048 px: 7–13 giây (5 ảnh, máy đang chạy việc khác). Số luồng CPU mặc định đã là nhanh nhất trong 5 mức thử.

## Đã thử và không dùng

Cho M3 xem nhiều khung hình của một ảnh (lật, cắt giữa, bốn góc; 16 cách). Cách tốt nhất trên val chỉ tăng từ 0,841 lên 0,849, còn test giảm từ 0,819 xuống 0,802, trong khi M3 chậm gấp 5 lần.
