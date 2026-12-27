# Chương: Mô hình phát hiện và phân độ mụn (phần của Thọ – TH11)

> Chương này mô tả **bản đã nộp (22/12/2026)**. Mục 2 đến 6 và mục 8 đã có bản mới hơn: M2 train lại ([27/12](nang-cap-truoc-ban-ket.md)), cách kết hợp và hiệu chỉnh mới ([28/12](hoan-thanh-th-w.md)).
> Khác biệt lớn nhất: mức độ không còn tính vết thâm (mục 6), và bản kết hợp fit trên train, không fit trên val (mục 4, 8).

> Bản nháp, toàn bộ số liệu lấy từ lần chạy thật trên máy RTX 5060 Laptop (8 GB), seed 42.
> [Kết quả gốc](ket-qua/) và [đối chiếu dữ liệu, ngưỡng, thời gian](ket-qua/data_audit.json). Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ da liễu.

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

**Ảnh trùng.** So md5 thấy 15 ảnh bị trùng hệt giữa các tập và loại khỏi tập ưu tiên thấp hơn (test > val > train).
Trong đó **12 ảnh nằm ở cả train và test của split chính thức** ACNE04; 3 ảnh còn lại đều thuộc train chính thức, chỉ
chéo nhau vì chúng tôi tách thêm val. Do đó M2 dùng 1.442 ảnh. Sau khi loại, `data/check_acne04.py` cho kết quả: 0 ảnh
trùng giữa các tập, 0 hộp ngoài [0, 1], ảnh và file nhãn khớp 1-1.

**Tăng cường mô phỏng ảnh điện thoại (TH3).** `vision/augment.py`: độ sáng/tương phản, nhiệt độ màu (3000–9000 K),
mờ (chuyển động, lệch nét), nhiễu cảm biến, giảm độ phân giải, nén JPEG chất lượng 40–95, nghiêng/xoay/phối cảnh nhẹ. Dùng `python -m vision.augment --n 10` để kiểm tra trực quan vị trí hộp sau biến đổi. M3 hiện dùng tăng cường riêng.

## 2. M1 – Phát hiện và đếm tổn thương (TH4, TH5)

**Cách làm.** YOLO11s (Ultralytics), ảnh thu về cạnh dài 2048 px rồi cắt ô 640×640 chồng lấn 128 px (20%).
Khi suy luận, chạy trên từng ô, đổi tọa độ về ảnh gốc rồi gộp bằng NMS (IoU 0,3 khi triển khai). Test tự động kiểm tra một hộp nằm
ở vùng chồng lấn không bị đếm hai lần. 80 epoch, batch 16, trung bình 1,8 phút/epoch khi cộng thời gian của các phiên chạy tiếp.
Lần train này bị ngắt và chạy tiếp hai lần từ checkpoint.

**Thử học thuộc.** Train trên 53 ô của 7 ảnh mức nhẹ, tắt tăng cường (`vision/overfit_m1.py`): mAP50 trên chính các ô đó
đạt **0,974** sau 60 epoch, loss hộp giảm 3,25 → 0,29 và loss phân lớp 9,40 → 0,30, cho thấy mô hình học được tập nhỏ này. Bước này được làm sau lần train chính.

**Kết quả** (epoch tốt nhất: 60):

| Chỉ số | Val (ô) | Test (ô) |
|---|---|---|
| mAP@0.5 | 0,540 | **0,514** |
| mAP@0.5:0.95 | 0,224 | 0,212 |
| Precision / Recall | 0,627 / 0,467 | 0,599 / 0,478 |

Tổn thương mụn rất nhỏ (trung vị 24 px, 5–95% nằm trong 12–57 px, trên ảnh 2048 px) và ranh giới nhãn tròn → hộp không chặt, nên mAP@0.5:0.95
thấp là dễ hiểu; với bài toán đếm, chỉ số quan trọng hơn là sai số số đếm trên ảnh nguyên.

**Chọn confidence và NMS (TH5).** Quét 44 cặp (conf 0,10–0,60 × IoU gộp ô 0,3–0,6) trên **val**, lấy cặp cho MAE số đếm
nhỏ nhất: **conf 0,15, IoU 0,3** (MAE val 6,88; cặp cũ conf 0,20, IoU 0,5 cho 7,16).

| Số đếm trên ảnh nguyên, test (238 ảnh) | conf 0,20 · IoU 0,5 | **conf 0,15 · IoU 0,3 (chọn)** |
|---|---|---|
| MAE (tổn thương/ảnh) | 8,22 | **8,05** |
| Sai lệch trung bình | −4,38 | **+0,02** |
| Tương quan Pearson r | 0,846 | **0,854** |

Trung bình thật là 25,4 tổn thương/ảnh, M1 đếm 25,4.

**So sánh biến thể P2 (TH5).** YOLOv8s có thêm đầu P2 (stride 4, cho vật thể nhỏ), cùng dữ liệu, cùng cấu hình
(dừng sớm ở epoch 65, tốt nhất epoch 45). Chọn mô hình theo **val**, test chỉ để báo cáo.
So sánh này làm ở IoU gộp ô 0,5 cho cả hai:

| | YOLO11s (chọn) | YOLOv8s-P2 |
|---|---|---|
| mAP@0.5 val / test | **0,540** / **0,514** | 0,511 / 0,498 |
| mAP@0.5:0.95 test | 0,212 | 0,212 |
| conf chọn trên val · MAE số đếm val | 0,20 · 7,16 | 0,15 · **6,89** |
| MAE số đếm test · Pearson r | 8,22 · 0,846 | **7,78** · **0,873** |
| QWK Hayashi (ngưỡng fit val) test | **0,479** | 0,429 |
| Thời gian train | ~1,8 phút/epoch | ~2,5 phút/epoch |

P2 đếm sát hơn một chút (MAE val thấp hơn ~4%) nhưng phát hiện kém hơn (mAP val thấp hơn ~3 điểm) và chậm hơn. Vì
mức độ cuối cùng chủ yếu do M2 quyết định (mục 4), chênh lệch số đếm này không đáng đổi; **giữ YOLO11s**. File so
sánh: [ket-qua/m1_p2_eval.json](ket-qua/m1_p2_eval.json). Chưa thử RT-DETR (nặng hơn, không vừa thời gian).

### 2.1. Loại tổn thương

M1 học nhãn Acne04-v2 nên chỉ biết "có tổn thương". Để đếm theo loại, một bộ phân loại ConvNeXt-T 160 px
(`vision/train_types.py`) xem ô vuông quanh tâm từng tổn thương M1 tìm được. Ô có cạnh bằng 1/16 cạnh dài của ảnh.

**Dữ liệu** (`data/prepare_acne6.py`), thống nhất về nhân mụn / sẩn / mụn mủ / nốt-nang / đốm thâm:

| Nguồn | Ảnh train / val / test | Hộp train | Ghi chú |
|---|---|---|---|
| `hf`: bản đăng lại trên Hugging Face | 704 / 63 / 150 | 5.646 | phần lớn là ảnh ACNE04, chia theo đúng tập của M1/M2 |
| `det6`: Roboflow Acne Detection 6 loại | 990 / – / – | 13.683 | chỉ để train thử, **không dùng khi triển khai** (nhãn hỏng, xem dưới) |
| `scu`: Roboflow AcneSCU | 205 / 40 / 30 | 11.674 | đa giác → hộp; bỏ sẹo, nám, nốt ruồi; không có nhãn đốm thâm |

Ảnh `hf`/`det6` có tên trong ACNE04 theo đúng tập của ACNE04. 335 ảnh `det6` là ảnh val/test ACNE04 nên bị loại. Ảnh ngoài ACNE04 được so
perceptual hash (cả bản lật và xoay) với ảnh val/test: loại thêm 7 ảnh `det6` và 5 ảnh `hf`. Bộ Roboflow "Acne types detection"
không dùng: cùng nguồn ảnh với `hf` và tên lớp trong file xuất ra bị hỏng.

**Nhãn `det6` không dùng được.** Đối chiếu loại với mức độ ACNE04 trên tập train
([types_label_audit.json](ket-qua/types_label_audit.json)): ở ảnh mức rất nặng, 5.012/5.040 hộp (99%) là "nốt"; ở ảnh mức trung bình, 70% là
"mụn mủ". Tức là loại bị gán theo mức độ của cả ảnh. Bộ `hf` không có hiện tượng này (4% nốt ở mức rất nặng).

**Chọn dữ liệu train** theo trung bình macro-F1 trên hai tập **val**:

| Train trên | Val: hf / scu / trung bình | Test: hf / scu |
|---|---|---|
| hf | 0,768 / 0,472 / 0,620 | 0,659 / 0,396 |
| hf + det6 | 0,705 / 0,411 / 0,558 | 0,580 / 0,349 |
| **hf + scu (chọn)** | 0,658 / 0,748 / **0,7029** | 0,632 / 0,749 |
| hf + det6 + scu | 0,637 / 0,770 / 0,7031 | 0,580 / 0,736 |

Hai tổ hợp cuối hòa nhau trên val. Bản đầu tiên chúng tôi chọn có `det6`, nhưng khi chạy cùng M1 trên 117 ảnh val, nó gọi 38% tổn thương của
ảnh rất nặng là nốt/nang, so với 16% của `hf + scu` ([types_val_m1_counts.json](ket-qua/types_val_m1_counts.json)). Vì nhãn `det6` hỏng, mọi tổ hợp chứa
nguồn này bị loại khỏi lựa chọn. Quyết định dựa trên nhãn train và ảnh val; số liệu test của các tổ hợp đã được xem trước đó.

**Ngưỡng cho nốt/nang.** Module theo dõi kết luận "xấu đi" ngay khi có một nốt/nang mới, nên một nốt giả gây báo động sai. Chúng tôi giả lập hai
lần chụp cùng một khuôn mặt (ảnh sáng hơn 10%, ảnh nhỏ hơn 10%; `vision/eval_revisit.py`) và đặt trước quy tắc: macro-F1 val không giảm
quá 0,005, rồi lấy ngưỡng ít nốt mới sai nhất. Kết quả chọn là **0,7** ([revisit_eval.json](ket-qua/revisit_eval.json)); dưới ngưỡng này thì lấy loại đứng kế.

| | Lượt so sánh | Nốt/nang mới sai | Kết luận "xấu đi" sai | Macro-F1 trung bình |
|---|---:|---:|---:|---:|
| Val, không ngưỡng | 234 | 55 | 45 (19,2%) | 0,703 |
| Val, ngưỡng 0,7 | 234 | 28 | 32 (13,7%) | 0,715 |
| Test, không ngưỡng | 584 | 97 | 87 (14,9%) | 0,690 |
| Test, ngưỡng 0,7 | 584 | 39 | 48 (8,2%) | 0,693 |

Bảng trên ghép hai ảnh theo tỉ lệ đã biết, nên chỉ gồm phần sai của M1 và bộ phân loại. Khi đi qua `tracking.compare` thật (có sai số căn chỉnh
và mức đỏ), kết luận "xấu đi" sai ở ngưỡng 0,7 cao hơn: test **59/584 (10,1%)**, gồm 20/292 khi ảnh sáng hơn và 39/292 khi ảnh nhỏ hơn;
val 40/234 (17,1%). Trước khi Khang sửa phần quy đổi cỡ ảnh, số trên test là 65/584 ([revisit_after_fix.json](ket-qua/revisit_after_fix.json)). Đây là phép thử nhẹ, ảnh chụp thật ở hai ngày khác nhau có thể sai nhiều hơn.

**Kết quả bản triển khai trên test**, đã có ngưỡng (F1 từng loại, trong ngoặc là số tổn thương):

| | Nhân mụn | Sẩn | Mụn mủ | Nốt/nang | Đốm thâm | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|
| hf (968) | 0,78 (209) | 0,53 (187) | 0,57 (110) | 0,38 (30) | 0,87 (432) | 0,739 | 0,626 |
| scu (2.276) | 0,93 (1.358) | 0,86 (715) | 0,71 (181) | 0,55 (22) | – | 0,883 | 0,759 |

Luôn đoán loại đông nhất chỉ đạt accuracy 0,446 (hf) và 0,597 (scu). **Nốt/nang yếu nhất** và có rất ít mẫu test: ngưỡng giúp ít báo sai
hơn, đổi lại chỉ tìm được 27% (hf) và 41% (scu) số nốt. Số đếm nốt/nang chỉ nên xem là gợi ý. Điểm trên `scu` có thể cao hơn thực tế, vì bộ
này không có mã người và chúng tôi thấy có người xuất hiện ở cả train lẫn val/test.

**Đánh giá phát hiện theo loại (TH4).** YOLO11s năm lớp khởi tạo từ trọng số M1 và học trên các ô ảnh của nguồn `hf`.
Mô hình này chỉ dùng để báo cáo [AP từng loại](ket-qua/types_det_eval.json). Service vẫn dùng M1 để định vị rồi phân loại bằng ConvNeXt-T.
AP đo cả định vị và phân loại trên các ô ảnh. Bảng F1 phía trên dùng tâm hộp đã biết.

| Loại tổn thương | AP@0,5 val | AP@0,5 test |
|---|---:|---:|
| Nhân mụn | 0,210 | 0,145 |
| Sẩn | 0,292 | 0,324 |
| Mụn mủ | 0,257 | 0,365 |
| Nốt/nang | 0,265 | 0,143 |
| Đốm thâm | 0,193 | 0,236 |
| **mAP@0,5** | 0,243 | 0,242 |

Tập val chỉ có 6 nốt/nang trên ảnh gốc, tập test có 30. Một tổn thương có thể xuất hiện trên nhiều ô chồng lấn.
Cần thận trọng khi diễn giải chênh lệch AP của lớp này.

## 3. M2 – Phân độ 4 mức từ ảnh nguyên (TH6)

**Cách làm.** ConvNeXt-T (`convnext_tiny.fb_in22k_ft_in1k`), ảnh 448 px, AdamW (lr 2e-4, wd 0,05), cosine + warmup,
label smoothing 0,1, **lấy mẫu cân bằng lớp** (WeightedRandomSampler), lật ngang khi suy luận (TTA). Chọn epoch theo
QWK trên val; dừng sớm sau 10 epoch không cải thiện (dừng ở epoch 21, tốt nhất epoch 11, theo lịch sử huấn luyện).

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
| Hayashi từ số đếm M1, ngưỡng bài báo [5, 20, 50] | 0,332 | 0,423 | 0,322 | – |
| Hayashi từ số đếm M1, ngưỡng fit trên val [14, 51, 72] | 0,555 | 0,507 | 0,454 | 0,538 |
| M2 (ConvNeXt-T) | 0,795 | **0,872** | **0,791** | **0,205** |
| **Kết hợp** (LogReg trên xác suất M2 + log(1 + số đếm M1)) | **0,798** | 0,863 | 0,785 | 0,209 |

Nhận xét:

- **Vì sao luật Hayashi yếu.** Ở cả 1.457 ảnh, mức độ của ACNE04 đúng bằng luật Hayashi áp lên số hộp **gốc** của ACNE04.
  Nhưng M1 học nhãn Acne04-v2, bộ này đánh dấu nhiều hơn khoảng 3 lần (trung bình 26,9 so với 8,4 hộp/ảnh). Nếu đếm
  đúng theo v2 và hiệu chỉnh ngưỡng [18, 58, 87] trên 104 ảnh val có nhãn v2, luật đạt accuracy 0,563 và QWK 0,389 trên 238 ảnh test có nhãn v2. Giới hạn nằm ở khác biệt cách gán nhãn,
  không chỉ ở việc M1 bỏ sót.
- **Kết hợp không hơn M2 đơn.** Accuracy cao hơn một ảnh, QWK thấp hơn 0,01, đều nằm trong dao động. Hệ thống vẫn dùng bản
  kết hợp để mức độ gắn với số tổn thương hiển thị cho người dùng, và trả thêm `severity_hayashi` để đối chiếu.

## 5. Conformal cho mức độ (TH8)

Hiệu chỉnh trên val (117 ảnh), α = 0,1 (mục tiêu độ phủ 90%). Điểm không phù hợp dạng thứ tự:
`s = 1 − min(max_{k≤y} p_k, max_{k≥y} p_k)`; tập dự đoán là đoạn liền từ mức thấp nhất đến cao nhất có
`p_k ≥ 1 − q̂`, luôn chứa mức có xác suất cao nhất, nên **luôn liền nhau** (ví dụ {Trung bình, Nặng}).

| Trên test | Độ phủ | Cỡ tập TB | Tỉ lệ tập 1 phần tử | Tỉ lệ liền nhau |
|---|---|---|---|---|
| Conformal trên M2 | 0,890 | 1,20 | 80,1% | 100% |
| **Conformal trên mô hình kết hợp (triển khai)** | **0,914** | 1,33 | 70,9% | 100% |
| APS thứ tự (để so sánh) | 1,000 | 2,72 | 2,4% | 100% |

APS thứ tự phủ quá mức (độ phủ 100%, trung bình 2,72 trên 4 mức mỗi tập, ít thông tin), nên chọn cách đoạn liền ở trên.

Độ phủ theo từng mức (kết hợp): nhẹ 93,2%, trung bình 92,9%, nặng 88,9%, rất nặng **80,8%**. Mục tiêu 90% áp dụng cho toàn tập. Nhóm rất nặng chỉ có 26 ảnh test, trong đó 5 ảnh có mức thật nằm ngoài tập dự đoán.

## 6. Đóng gói và tốc độ (TH9)

- M1, M2 và bộ phân loại loại tổn thương xuất ONNX (`vision/export_onnx.py`). So với PyTorch trên 10 ảnh test ở đúng ngưỡng
  triển khai: số đếm M1 lệch **0** (138 tổn thương), hộp lệch tối đa 0,1 px, xác suất M2 lệch tối đa **4,8 × 10⁻⁷**, xác suất loại
  tổn thương **1,5 × 10⁻⁶** (yêu cầu < 0,01). Trên cả 292 ảnh test, bản ONNX chạy CPU cho số đếm giống bản PyTorch chạy GPU ở 283 ảnh,
  9 ảnh còn lại lệch 1; QWK và độ phủ giữ nguyên ([kg8_reference_2212.json](ket-qua/kg8_reference_2212.json)).
- `VisionService.predict(image)` nhận đường dẫn, bytes, ảnh PIL hoặc mảng numpy, trả JSON: `lesions` (hộp, loại, vùng, điểm),
  `counts_by_type` (đúng 4 khóa: comedone, papule, pustule, nodule), `counts_by_region` (dùng chung định nghĩa vùng
  `tracking.regions` của Khang qua điểm mốc MediaPipe), `severity`, `severity_set`, `severity_probs`, `severity_hayashi`,
  `face_detected`, `disclaimer`.
- **Đốm thâm** nằm riêng ở `dark_spots`, không tính vào `counts_*`, vì là vết còn lại sau mụn. Mức độ vẫn dùng tổng số M1 đếm
  được, đúng như lúc fit mô hình kết hợp.
- Trường hợp biên đã test (`tests/test_service.py`): file hỏng, rỗng hoặc bị cắt cụt → `ValueError` rõ ràng; cạnh ngắn dưới 64 px →
  báo lỗi; ảnh không có mặt → vẫn trả kết quả, `face_detected = false`; ảnh xoay, xám, có kênh alpha, có thẻ EXIF.
- Thời gian một ảnh (`vision/benchmark.py`, trung vị 20 ảnh test, gồm cả MediaPipe): **1,6 s** (PyTorch + GPU RTX 5060 Laptop),
  **2,2 s** (ONNX trên CPU), đo khi máy có mở ứng dụng khác. Chế độ ONNX vẫn cần cài PyTorch vì M1 chạy qua ultralytics.

## 7. Tái lập (TH10)

Chạy lại phần **đánh giá** trên trọng số đã lưu cho kết quả trùng khớp: M1 trùng hoàn toàn
([m1_repeat.json](ket-qua/m1_repeat.json)); M2 (`vision.train_m2 --eval-only`)
lệch xác suất tối đa 2,9 × 10⁻⁸ trên test, dự đoán trùng 100%. Phần **train** không tái lập từng bit (`deterministic=False`,
M1 bị ngắt và chạy tiếp), train lại sẽ ra trọng số hơi khác.

## 8. Giới hạn

- **Loại tổn thương còn yếu ở nốt/nang** và hay lẫn sẩn với mụn mủ. F1 của bộ phân loại ở mục 2.1 đo trên tâm hộp do người gán nhãn, khi chạy
  thật còn cộng thêm sai số của M1. Nhãn `hf` do cộng đồng gán, chưa được bác sĩ kiểm tra. Hệ thống bỏ sót
  nhiều nốt/nang, đổi lại ít báo sai. Dù da không đổi, 10,1% lượt so sánh trên test
  qua module theo dõi thật vẫn bị kết luận "xấu đi" (mục 2.1).
- **Ảnh chụp bằng máy chuyên dụng**, không phải điện thoại; tăng cường chỉ mô phỏng một phần. Cần bộ ảnh thật (KG5).
- **Trùng người giữa train và test.** Split chính thức ACNE04 chia theo ảnh; xem bằng mắt thấy có người nằm ở cả hai tập. Bộ AcneSCU cũng vậy.
  Lọc theo hash không loại được các ảnh khác nhau của cùng một người.
  Số liệu trên người hoàn toàn mới có thể thấp hơn.
- Thư mục Drive của ACNE04 không có tập ảnh phụ 1024 riêng. Bản Hugging Face `ManuelHettich/acne04` có thêm ảnh
  (`acnemedium`) nhưng không kèm mức độ, nên không dùng.
- Val (117 ảnh) dùng cho cả chọn epoch, fit ngưỡng/LogReg và hiệu chỉnh conformal, nên chưa có tập hiệu chỉnh độc lập. Độ phủ 0,914 là kết quả thực nghiệm trên test.
- Lớp "rất nặng" và "nặng" ít ảnh (26 và 36 ảnh test), số liệu theo lớp còn dao động.
- ACNE04 chỉ dùng cho mục đích học thuật.

## Tài liệu tham khảo

1. X. Wu và cộng sự, "Joint Acne Image Grading and Counting via Label Distribution Learning", ICCV 2019 (bộ ACNE04).
2. Nhãn Acne04-v2: https://github.com/AIpourlapeau/acne04v2
3. AcneSCU, bản đăng lại trên Roboflow: https://universe.roboflow.com/detect-4fwbi/acnescu
4. Acne Detection (6 loại), Roboflow: https://universe.roboflow.com/acne-detection-purwh/acne-detection-q9g59
5. Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
6. Z. Liu và cộng sự, "A ConvNet for the 2020s", CVPR 2022 (ConvNeXt).
7. A. N. Angelopoulos, S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty
   Quantification", arXiv:2107.07511.
8. N. Hayashi và cộng sự, "Establishment of grading criteria for acne severity", Journal of Dermatology, 2008.
