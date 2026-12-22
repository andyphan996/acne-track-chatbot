# KG6 – sai số căn chỉnh trên 117 ảnh val ACNE04

`python -m tracking.eval_alignment --summary <117 ảnh có subset = val>`: ảnh thu về cạnh dài 1200 px, mỗi ảnh 6 phép biến đổi đã biết
(xoay +10° / −15°, phóng 1,25 / 0,8, dịch, và tổng hợp). Sai số tính theo khoảng cách hai mắt; ngưỡng ghép cặp tổn thương là 0,06.

| Chỉ số | Giá trị |
|---|---|
| Ảnh không thấy khuôn mặt | 16 / 117 |
| Ca mất khuôn mặt sau biến đổi | 18 / 606 |
| Ca đo được | 588 |
| Sai số trung vị | 0,016 |
| Phân vị 95% | 0,061 |
| Ca lệch quá ngưỡng ghép cặp 0,06 | 30 (5%) |
| Ca lệch quá 0,5 (tìm sai khuôn mặt) | 3 |

Đã thử nới ngưỡng RANSAC từ 3 px lên 1–8% khoảng cách hai mắt ([kg6_ransac_val.json](kg6_ransac_val.json)). Mức 3–8% giảm số ca lệch quá 0,06
từ 34 xuống 24–25 trên 484 ca (bộ biến đổi hơi khác bảng trên). Nhưng khi chạy trọn `tracking.compare` trên 200 lượt chụp lại, số lượt báo nhầm
"xấu đi" chỉ đổi từ 29 xuống 28, nên giữ nguyên thuật toán.
