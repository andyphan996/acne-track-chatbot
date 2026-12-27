# M3 kết hợp DINOv2-base + CLIP ViT-B/32 (26/12/2026)

> Từ 27/12/2026 bản này là một nửa của bản dùng thật, xem [m3_tinh_chinh.md](m3_tinh_chinh.md).

Trung bình xác suất của hai mô hình đã train sẵn (backbone đóng băng, head train trên tập train), không train thêm.
Đo bằng file ONNX trên Kaggle, 258 ảnh val và 248 ảnh test.

| Mô hình | Val: đúng | Val: macro-F1 | Test: đúng | Test: macro-F1 | Độ phủ test* | Số lớp gợi ý TB | Dung lượng |
|---|---|---|---|---|---|---|---|
| EfficientNet-B3 (bản cũ, dự phòng) | 0,791 | 0,690 | 0,726 | 0,629 | 0,879 | 1,53 | 43 MB |
| Kết hợp, float32 | 0,841 | 0,737 | 0,819 | 0,772 | 0,887 | 1,30 | 699 MB |
| **Kết hợp, trọng số INT8 (dùng thật)** | **0,841** | **0,737** | **0,827** | **0,781** | 0,891 | 1,31 | 189 MB |
| Kết hợp, `quantize_dynamic` (loại bỏ) | 0,291 | 0,155 | 0,351 | 0,193 | 0,500 | 2,27 | 189 MB |

\* Ngưỡng conformal hiệu chỉnh trên chính val + test. Chia đôi ngẫu nhiên 500 lần: độ phủ trung bình 0,903 (mục tiêu 0,90).

- **Chênh lệch test so với bản cũ** (bootstrap, 95%): độ chính xác +0,052 đến +0,153; macro-F1 +0,018 đến +0,240.
- **Cách chọn:** DINOv2 + CLIP có macro-F1 val cao nhất trong 7 tổ hợp của ba mô hình. Kết quả test của các tổ hợp đã được xem cùng lúc, nên số test có thể hơi lạc quan.
- **Theo góc (test, bản INT8):** chính diện 0,868 (38 ảnh, cũ 0,737), nghiêng 0,895 (19 ảnh, cũ 0,632), không thấy đủ mặt 0,812 (191 ảnh, cũ 0,733).
- **F1 giảm** ở mụn kê (0,77 → 0,75) và mụn thịt (0,77 → 0,67); mỗi lớp chỉ có 6–7 ảnh test. Viêm nang lông 0 → 0,80 nhưng chỉ có 3 ảnh.
- **Nén:** chỉ nén trọng số, giải nén một lần lúc nạp. Bản đo trên Kaggle để onnxruntime tự xử lý trọng số nén; xác suất hai cách lệch dưới 0,002 trên một đầu vào ngẫu nhiên.
- **Tốc độ:** khoảng 0,55 giây mỗi ảnh trên CPU máy Khang.
- Chưa đo trên ảnh điện thoại thật. Vẫn chưa có lớp da bình thường.

Tạo lại: `python -m vision.m3.export_ensemble`. Từ 27/12/2026 file có thêm đầu ra `skin` (ảnh có phải da không), phần phân loại giữ nguyên. SHA-256 của `m3.onnx`: `1a09825b7e771cbb3a0adf50e644e79574bc9079b282834ff44f1e44cad3f37f` (bản trước: `7704aef5…`).
