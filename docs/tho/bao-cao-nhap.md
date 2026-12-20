# Chương: Mô hình phát hiện và phân độ mụn (phần của Thọ – TH11)

> Bản nháp, toàn bộ số liệu lấy từ lần chạy thật trên máy RTX 5060 Laptop (8 GB), seed 42.
> File kết quả gốc ở [ket-qua/](ket-qua/). Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ da liễu.

## 1. Dữ liệu

| | Số ảnh | Ghi chú |
|---|---|---|
| ACNE04 (Hugging Face `Layered-Labs/ACNE04`) | 1.457 | 4 mức Hayashi: nhẹ / trung bình / nặng / rất nặng |
| Nhãn tổn thương Acne04-v2 | 1.204 ảnh, 32.443 tổn thương | nhãn hình tròn → hộp; bỏ 50 nhãn bán kính > 300 px (lỗi nhãn) |

**Chia tập.** Test là fold 0 của bài báo ACNE04 (292 ảnh), để so sánh được với các công trình khác. Val là 10% train,
chia phân tầng theo mức độ.

| Tập | Ảnh (M2) | nhẹ / TB / nặng / rất nặng | Ảnh có nhãn v2 (M1) | Ô 640×640 | Hộp |
|---|---|---|---|---|---|
| train | 1.033 | 366 / 447 / 127 / 93 | 847 | 8.796 | 44.105 |
| val | 117 | 41 / 51 / 15 / 10 | 104 | 1.626 | 5.128 |
| test | 292 | 103 / 127 / 36 / 26 | 238 | 3.642 | 11.435 |

**Rò rỉ dữ liệu trong split gốc.** So md5 phát hiện **15 ảnh trùng hệt nhau giữa train và test** trong split chính thức
của ACNE04. Chúng tôi giữ các ảnh này ở test (để vẫn so sánh được) và loại khỏi train/val. Sau khi loại, kiểm tra
`data/check_acne04.py` cho kết quả: 0 ảnh trùng giữa các tập, 0 hộp ngoài [0, 1], ảnh và file nhãn khớp 1-1.

**Tăng cường mô phỏng ảnh điện thoại (TH3).** `vision/augment.py`: độ sáng/tương phản, nhiệt độ màu (3000–9000 K),
mờ (chuyển động, lệch nét), nhiễu cảm biến, giảm độ phân giải, nén JPEG chất lượng 40–95, nghiêng/xoay/phối cảnh nhẹ. Kiểm tra bằng mắt trên 10 ảnh: hộp vẫn bám đúng tổn
thương sau khi xoay. Khang dùng chung module này cho M3.

## 2. M1 – Phát hiện và đếm tổn thương (TH4, TH5)

**Cách làm.** YOLO11s (Ultralytics), ảnh thu về cạnh dài 2048 px rồi cắt ô 640×640 chồng lấn 128 px (20%).
Khi suy luận, chạy trên từng ô, đổi tọa độ về ảnh gốc rồi gộp bằng NMS (IoU 0,5). Test tự động kiểm tra một hộp nằm
ở vùng chồng lấn không bị đếm hai lần. 80 epoch, batch 16, ~2 phút/epoch.

**Kiểm tra trước khi train cả bộ.** Train trên ~50 ô, tắt tăng cường: loss phân lớp giảm 9,40 → 0,30, loss hộp
3,25 → 0,29 sau 60 epoch, mAP50 trên chính các ô đó đạt **0,974**, tức mô hình học thuộc được, pipeline nhãn đúng.

**Kết quả** (epoch tốt nhất: 60):

| Chỉ số | Val (ô) | Test (ô) |
|---|---|---|
| mAP@0.5 | 0,540 | **0,514** |
| mAP@0.5:0.95 | 0,224 | 0,212 |
| Precision / Recall | 0,627 / 0,467 | 0,599 / 0,478 |

Tổn thương mụn rất nhỏ (thường 10–30 px trên ảnh 2048 px) và ranh giới nhãn tròn → hộp không chặt, nên mAP@0.5:0.95
thấp là dễ hiểu; với bài toán đếm, chỉ số quan trọng hơn là sai số số đếm trên ảnh nguyên.

**Chọn ngưỡng confidence (TH5).** Quét conf 0,10 → 0,60 trên **val**, chọn conf cho MAE số đếm nhỏ nhất: **conf = 0,20**
(MAE val 7,16; conf 0,25 mặc định cho MAE 8,86 và đếm thiếu 7,9 tổn thương/ảnh). NMS gộp ô giữ IoU 0,5.

| Số đếm trên ảnh nguyên, test (238 ảnh) | Giá trị |
|---|---|
| MAE | **8,22 tổn thương/ảnh** |
| Sai lệch trung bình | −4,38 (đếm thiếu nhẹ) |
| Tương quan Pearson r | **0,846** |
| Trung bình thật / dự đoán | 25,4 / 21,0 |

**So sánh biến thể P2 (TH5).** YOLOv8s có thêm đầu P2 (stride 4, cho vật thể nhỏ), cùng dữ liệu, cùng cấu hình
(dừng sớm ở epoch 65, tốt nhất epoch 45). Chọn mô hình theo **val**, test chỉ để báo cáo:

| | YOLO11s (chọn) | YOLOv8s-P2 |
|---|---|---|
| mAP@0.5 val / test | **0,540** / **0,514** | 0,521 / 0,498 |
| mAP@0.5:0.95 test | 0,212 | 0,212 |
| conf chọn trên val · MAE số đếm val | 0,20 · 7,16 | 0,15 · **6,89** |
| MAE số đếm test · Pearson r | 8,22 · 0,846 | **7,78** · **0,873** |
| QWK Hayashi (ngưỡng fit val) test | **0,479** | 0,429 |
| Thời gian train | ~2 phút/epoch | ~2,6 phút/epoch |

P2 đếm sát hơn một chút (MAE val thấp hơn ~4%) nhưng phát hiện kém hơn (mAP thấp hơn ~2 điểm) và chậm hơn. Vì
mức độ cuối cùng chủ yếu do M2 quyết định (mục 4), chênh lệch số đếm này không đáng đổi; **giữ YOLO11s**. File so
sánh: [ket-qua/m1_p2_eval.json](ket-qua/m1_p2_eval.json). Chưa thử RT-DETR (nặng hơn, không vừa thời gian).

## 3. M2 – Phân độ 4 mức từ ảnh nguyên (TH6)

**Cách làm.** ConvNeXt-T (`convnext_tiny.fb_in22k_ft_in1k`), ảnh 448 px, AdamW (lr 2e-4, wd 0,05), cosine + warmup,
label smoothing 0,1, **lấy mẫu cân bằng lớp** (WeightedRandomSampler), lật ngang khi suy luận (TTA). Chọn epoch theo
QWK trên val; dừng sớm sau 10 epoch không cải thiện (dừng ở epoch 21, tốt nhất epoch 11, ~14 giây/epoch).

| | Accuracy | QWK | Macro-F1 | MAE mức |
|---|---|---|---|---|
| Val | 0,838 | 0,902 | 0,828 | 0,162 |
| **Test** | **0,795** | **0,872** | **0,791** | 0,205 |
| Luôn đoán mức phổ biến nhất (test) | 0,435 | 0,000 | 0,152 | 0,654 |

Ma trận nhầm lẫn test (hàng = thật, cột = dự đoán, thứ tự nhẹ → rất nặng):
`[[78,25,0,0],[14,106,7,0],[0,6,27,3],[0,0,5,21]]`: mọi lỗi chỉ lệch **một mức**, không có ca nào nhầm nhẹ ↔ nặng.

## 4. Kết hợp Hayashi + M2 (TH7)

Ba cách, đều đánh giá trên test 292 ảnh; mọi tham số (ngưỡng Hayashi, Logistic Regression) chỉ fit trên **val**:

| Cách | Accuracy | QWK | Macro-F1 | MAE mức |
|---|---|---|---|---|
| Luôn đoán mức phổ biến nhất | 0,435 | 0,000 | 0,152 | 0,654 |
| Hayashi từ số đếm M1, ngưỡng bài báo [5, 20, 50] | 0,366 | 0,445 | 0,338 | – |
| Hayashi từ số đếm M1, ngưỡng fit trên val [17, 44, 63] | 0,517 | 0,479 | 0,430 | 0,599 |
| M2 (ConvNeXt-T) | 0,795 | 0,872 | **0,791** | 0,205 |
| **Kết hợp** (LogReg trên xác suất M2 + log(1 + số đếm M1)) | 0,795 | **0,873** | 0,786 | 0,205 |

Nhận xét: luật Hayashi thuần từ số đếm kém xa M2, vì (1) M1 còn bỏ sót tổn thương và (2) mức độ ACNE04 do bác sĩ
đánh giá tổng thể, không chỉ đếm. Kết hợp gần như ngang M2 (QWK +0,001): số đếm M1 không thêm nhiều thông tin cho
M2, nhưng giữ lại để giải thích được (người dùng thấy số tổn thương theo vùng). Hệ thống dùng mô hình kết hợp, và trả
thêm `severity_hayashi` để đối chiếu.

## 5. Conformal cho mức độ (TH8)

Hiệu chỉnh trên val (117 ảnh), α = 0,1 (mục tiêu độ phủ 90%). Điểm không phù hợp dạng thứ tự:
`s = 1 − min(max_{k≤y} p_k, max_{k≥y} p_k)`; tập dự đoán là đoạn liền từ mức thấp nhất đến cao nhất có
`p_k ≥ 1 − q̂`, luôn chứa mức có xác suất cao nhất, nên **luôn liền nhau** (ví dụ {Trung bình, Nặng}).

| Trên test | Độ phủ | Cỡ tập TB | Tỉ lệ tập 1 phần tử | Tỉ lệ liền nhau |
|---|---|---|---|---|
| Conformal trên M2 | 0,890 | 1,20 | 80,1% | 100% |
| **Conformal trên mô hình kết hợp (triển khai)** | **0,908** | 1,29 | 72,9% | 100% |
| APS thứ tự (để so sánh) | 1,000 | 2,72 | 2,4% | 100% |

APS thứ tự phủ quá mức (tập gần như luôn chứa 3–4 mức, không hữu ích), nên chọn cách đoạn liền ở trên.

## 6. Đóng gói và tốc độ (TH9)

- M1 và M2 xuất ONNX (`vision/export_onnx.py`). So với PyTorch trên ảnh test: số đếm M1 lệch **0** (10 ảnh),
  xác suất M2 lệch tối đa **4,2 × 10⁻⁷** (yêu cầu < 0,01).
- `VisionService.predict(image)` trả JSON: `lesions` (hộp, vùng, điểm), `counts_by_type`, `counts_by_region`
  (trán, má trái, má phải, mũi, cằm – dùng chung định nghĩa vùng `tracking.regions` của Khang qua điểm mốc MediaPipe),
  `severity`, `severity_set`, `severity_probs`, `severity_hayashi`, `face_detected`, `disclaimer`.
- Trường hợp biên đã test (`tests/test_service.py`): ảnh quá nhỏ (< 64 px) → báo lỗi rõ ràng; ảnh không có mặt →
  vẫn trả kết quả, vùng chia theo khung ảnh, `face_detected = false`; ảnh xoay 90°; ảnh xám; ảnh có kênh alpha.
  Ảnh điện thoại có thẻ EXIF xoay được tự xoay đúng chiều trước khi xử lý.
- Thời gian một ảnh (gồm MediaPipe, trung bình 5 ảnh test): **0,93 s** (PyTorch + GPU), **1,81 s** (ONNX trên CPU,
  không cần PyTorch).

## 7. Tái lập (TH10)

Chạy lại toàn bộ đánh giá với cùng seed: kết quả M1 (mAP, conf chọn, MAE, Hayashi) **trùng khớp hoàn toàn**;
xác suất M2 trên test lệch tối đa 2,9 × 10⁻⁸, dự đoán trùng 100%.

## 8. Giới hạn

- **Một lớp tổn thương.** ACNE04-v2 không phân loại tổn thương (nhân mụn, sẩn, mủ, nang), nên `counts_by_type` hiện
  chỉ có `lesion`. Loại mụn do M3 của Khang đảm nhận. Các bộ Roboflow 6 lớp / AcneSCU cần đăng nhập Roboflow nên
  chưa dùng.
- **Ảnh chụp bằng máy chuyên dụng**, không phải điện thoại; tăng cường chỉ mô phỏng một phần. Cần bộ ảnh thật (KG5).
- Chỉ dùng 1.457 ảnh của bản ACNE04 trên Hugging Face; tập ảnh phụ 1024 nêu trong phân công chưa được bổ sung.
- Val (117 ảnh) dùng cho cả chọn epoch, fit ngưỡng/LogReg và hiệu chỉnh conformal, nên độ phủ có thể lệch nhẹ khỏi
  lý thuyết (đo thực tế trên test: 0,908).
- Lớp "rất nặng" và "nặng" ít ảnh (26 và 36 ảnh test), số liệu theo lớp còn dao động.
- ACNE04 chỉ dùng cho mục đích học thuật.
