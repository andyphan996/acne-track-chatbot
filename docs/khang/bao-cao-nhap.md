# Chương báo cáo (KG9): Dữ liệu, M3 và module theo dõi

> Số liệu lấy từ lần chạy trên Kaggle (GPU Tesla T4, notebook `khangdi/acne-track-chatbot`, phiên bản 7, 20/12/2026). Báo cáo đầy đủ của từng mô hình ở [ket-qua/](ket-qua/).

## 1. Dữ liệu cho phân loại loại mụn (KG1)

### 1.1. Nguồn

Chỉ dùng dữ liệu công khai:

| Nguồn | Cách lấy | Số ảnh thuộc các nhãn cần dùng |
|---|---|---|
| DermNet (Kaggle `shubhamgoel27/dermnet`) | Nhãn theo từ khoá trong tên file, thuộc nhóm "Acne and Rosacea" và "Warts Molluscum" | 1.574 |
| Fitzpatrick17k (Kaggle `mobaswiralfarabi/fitzpatrick17k-original`, ảnh đặt tên theo md5 của CSV gốc) | 14 nhãn bệnh được ánh xạ về các lớp M3, kèm tông da Fitzpatrick | 3.196 |
| SCIN (Google, ảnh chụp điện thoại) | Ca vùng đầu / cổ; nhãn = tổng trọng số chẩn đoán của bác sĩ theo lớp M3 (ca hoà giữa 2 lớp bị loại) | 902 |

Roboflow chưa dùng vì cần API key riêng. Ảnh gốc của Fitzpatrick17k phần lớn có link đã chết (78% trả lỗi 404), nên dùng bản có sẵn ảnh trên Kaggle.

### 1.2. Xử lý

1. **Ánh xạ nhãn** về 9 lớp (`vision/m3/classes.py`). Mụn nấm và mụn do corticoid không có ảnh công khai → gộp vào mụn trứng cá ở tầng ảnh; module hội thoại tách lại bằng câu hỏi (ngứa, nốt đều nhau, tiền sử bôi kem có corticoid). Mô hình vì vậy có **7 lớp đầu ra**.
2. **Bỏ dấu hiệu nguồn ảnh:** ảnh Fitzpatrick17k từ atlasdermatologico có chữ "SFS" ở đáy → cắt 14% chiều cao cuối ảnh.
3. **Chỉ giữ ảnh vùng mặt** (yêu cầu KG1), không cần người duyệt:
   - MediaPipe Face Detector tìm khuôn mặt.
   - CLIP ViT-L/14 zero-shot so ảnh với 7 câu mô tả vùng mặt (cả mặt, má, trán, cằm, mũi, quanh mắt, quanh môi) và 20 câu mô tả vùng khác (lưng, ngực, tay, chân, bàn tay, bàn chân, móng, da đầu, trong miệng…). Giữ ảnh khi tổng xác suất nhóm "mặt" ≥ 0,6; với ảnh MediaPipe đã báo có mặt thì ngưỡng là 0,3 (bộ phát hiện đôi khi báo nhầm trên ảnh lưng / chân).
   - Câu mô tả chỉ theo **vị trí**, không theo bệnh: ở bản thử, câu "da mặt có mụn" khớp cả mụn ở lưng nên gần như không loại được ảnh nào.
   - Kết quả: loại 2.801 / 4.366 ảnh không thấy mặt và 568 / 1.306 ảnh MediaPipe báo có mặt. Quyết định từng ảnh ở `data/m3/body_filter.csv`.
4. **Loại trùng:** perceptual hash 64 bit, trùng khi khoảng cách Hamming ≤ 6. Nhóm trùng cùng nhãn giữ 1 ảnh; nhóm trùng khác nhãn bị loại hết (bỏ 263 ảnh).
5. **Giới hạn lớp "khác"** tối đa 1.500 ảnh.
6. **Chia train / val / test = 70 / 15 / 15**, phân tầng theo lớp và theo **nhóm** (cùng ca SCIN, các ảnh gần trùng) để không rò rỉ giữa các tập.

### 1.3. Thống kê

| Lớp | train | val | test | Tổng |
|---|---|---|---|---|
| Mụn trứng cá | 346 | 74 | 73 | 493 |
| Viêm nang lông / mụn nhọt | 39 | 8 | 8 | 55 |
| Rosacea | 178 | 38 | 38 | 254 |
| Mụn kê | 35 | 7 | 7 | **49** |
| Mụn thịt | 38 | 8 | 8 | 54 |
| Mụn cóc | 82 | 17 | 17 | 116 |
| Khác | 714 | 153 | 152 | 1.019 |
| **Tổng** | 1.432 | 305 | 303 | 2.040 |

Theo nguồn: Fitzpatrick17k 1.294, DermNet 627, SCIN 119.

**Cần nhóm quyết định:** mụn kê còn 49 ảnh, sát ngưỡng 50. Viêm nang lông (55) và mụn thịt (54) cũng sát ngưỡng. Hiện vẫn giữ riêng vì F1 trên test của 3 lớp này vẫn ≥ 0,71 (mục 2.4). Nếu muốn gộp, đề xuất gộp mụn kê và mụn thịt thành "sẩn nhỏ không viêm".

**Tự kiểm thử KG1: chưa đạt hoàn toàn** (rà lại ngày 22/12/2026).
- `check_dataset` báo 0 lỗi với ngưỡng perceptual hash ≤ 6, nhưng ngưỡng này còn sót. Với ngưỡng ≤ 12 có 56 cặp nghi trùng nằm ở hai tập khác nhau, 25 cặp dính tới tập test ([kg1_nghi_trung.csv](ket-qua/kg1_nghi_trung.csv)). Đây là danh sách cần xem bằng mắt, không phải cặp nào cũng trùng thật (15 cặp khác nhãn). Đã xác nhận bằng mắt ít nhất 1 cặp là cùng một ảnh, ở train và test của lớp mụn thịt.
- Ảnh ghép 20 ảnh ngẫu nhiên mỗi lớp (có mặt bệnh nhân nên không để trên GitHub; tạo lại trên máy bằng `python -m vision.m3.data.check_dataset --sheets`) cho thấy vẫn còn ảnh không phải mặt: lớp mụn thịt 4 / 20 ảnh là vùng sinh dục ngoài; lớp mụn cóc có ảnh ngón tay; viêm nang lông có ảnh vai và da đầu; mụn trứng cá có ảnh gáy.
- Hệ quả: F1 của các lớp nhỏ (mụn thịt, mụn kê chỉ có 7–8 ảnh test) có thể cao hơn thực tế. Muốn sửa phải lọc lại dữ liệu và train lại M3.

## 2. M3 – phân loại loại mụn (KG2–KG4)

### 2.1. Cách 1: đặc trưng mô hình nền tảng đóng băng + bộ phân loại nhẹ

- Ảnh co cạnh ngắn về 256, cắt giữa 224×224.
- Đặc trưng từ DINOv2-base (token CLS nối trung bình các token patch) hoặc CLIP ViT-B/32 (embedding ảnh), có lật ảnh khi trích.
- Train Logistic Regression có trọng số lớp cân bằng (4 mức điều chuẩn) và MLP 1 lớp ẩn 256 (lấy mẫu cân bằng).
- Chọn mô hình bằng macro-F1 qua 5-fold CV **chỉ trên tập train**.
- StandardScaler được gộp vào trọng số để xuất ONNX một khối.

### 2.2. Cách 2: fine-tune

- EfficientNet-B3 (ảnh 300×300), focal loss (γ = 2), lấy mẫu nghịch tần suất lớp.
- Augmentation: cắt ngẫu nhiên, lật, xoay ±15°, đổi sáng / tương phản / bão hoà / tông màu, làm mờ.
- AdamW + cosine, dừng sớm theo macro-F1 trên val (dừng ở epoch 16).

### 2.3. Conformal Prediction (KG3)

- Split conformal, mục tiêu độ phủ 90% (α = 0,1). So sánh hai điểm số:
  - LAC: 1 − xác suất của lớp đúng.
  - APS: tổng xác suất các lớp xếp trên lớp đúng.
- Tập kết quả luôn chứa lớp có xác suất cao nhất.
- **Đánh giá độ phủ:** chia ngẫu nhiên val ∪ test làm đôi theo nhóm ảnh 500 lần; mỗi lần hiệu chỉnh trên một nửa, đo trên nửa kia. Cách này cần thiết vì độ phủ của **một** lần chia dao động khá mạnh trên tập test ~300 ảnh. Ví dụ, lần chia cố định cho 0,88 nhưng độ lệch chuẩn giữa các lần chia là 0,025.
- **Ngưỡng dùng thật** được hiệu chỉnh trên toàn bộ 608 ảnh val ∪ test và lưu trong `m3_meta.json`. Mô hình chỉ train trên train.

### 2.4. Kết quả

| Cách | macro-F1 (val) | macro-F1 (test) | Độ chính xác (test) | Độ phủ conformal APS | Kích thước tập TB |
|---|---|---|---|---|---|
| Đoán lớp phổ biến nhất ("khác") | – | 0,095 | 0,502 | – | – |
| **DINOv2-base + Logistic Regression** (chọn) | **0,823** | 0,795 | 0,815 | 0,905 ± 0,025 | 1,29 |
| CLIP ViT-B/32 + MLP | 0,726 | 0,767 | 0,795 | 0,906 ± 0,025 | 1,30 |
| EfficientNet-B3 fine-tune | 0,802 | 0,787 | 0,835 | 0,904 ± 0,025 | 1,25 |

- **Chọn mô hình:** theo macro-F1 trên **val**, không nhìn test. DINOv2-base và EfficientNet-B3 chênh nhau không đáng kể trên test.
- **Tự kiểm thử KG2:** train trên 10 ảnh mỗi lớp thì mô hình học thuộc được (độ chính xác 1,000, số từ log Kaggle, chưa lưu thành file kết quả). Mọi cách đều vượt xa cách đoán theo lớp phổ biến nhất.

F1 từng lớp của mô hình được chọn:

| Lớp | F1 | Độ phủ conformal | Kích thước tập TB |
|---|---|---|---|
| Khác | 0,847 | 0,895 | 1,27 |
| Mụn cóc | 0,839 | 0,824 | 1,18 |
| Mụn kê | 0,833 | 0,714 | 1,14 |
| Mụn thịt | 0,800 | 0,875 | 1,38 |
| Mụn trứng cá | 0,808 | 0,932 | 1,19 |
| Rosacea | 0,723 | 0,816 | 1,18 |
| Viêm nang lông / mụn nhọt | 0,714 | 0,750 | 1,12 |

- **Cặp lớp hay nhầm** (thật → đoán): khác → rosacea (13), khác → mụn trứng cá (11), mụn trứng cá → khác (8), rosacea → khác (6). Độ phủ theo từng lớp thấp hơn 90% ở các lớp nhỏ: split conformal chỉ bảo đảm độ phủ **trung bình**, không bảo đảm cho từng lớp.
- **Theo tông da** (chỉ ảnh Fitzpatrick17k có nhãn tông da):

  | Tông da | Số ảnh | Độ chính xác | macro-F1 |
  |---|---|---|---|
  | I–II | 125 | 0,784 | 0,53 |
  | III–IV | 61 | 0,852 | 0,58 |
  | V–VI | 23 | 0,739 | 0,40 |

  Mẫu V–VI rất ít nên chưa kết luận được.
- **Theo nguồn ảnh:**

  | Nguồn | Số ảnh | Độ chính xác | macro-F1 |
  |---|---|---|---|
  | DermNet | 88 | 0,852 | 0,84 |
  | Fitzpatrick17k | 189 | 0,820 | 0,76 |
  | SCIN (ảnh điện thoại) | 26 | 0,654 | 0,43 |

  Ảnh điện thoại khó hơn hẳn ảnh lâm sàng. Đây là dấu hiệu mô hình sẽ sụt hiệu năng trên ảnh người dùng thật; KG8 cần đo việc này.

### 2.5. Đóng gói (KG4)

- `export_onnx` xuất ảnh → xác suất thành một file ONNX. Sai lệch lớn nhất so với PyTorch là khoảng 4×10⁻⁶ (`onnx_max_abs_diff` trong `m3_meta.json`).
- `M3Service.predict(image)` trả `{"acne_type_probs", "acne_type_set"}` đúng JSON đã chốt; tổng xác suất bằng 1 (có test tự động).
- Trọng số ở `vision/m3/weights/`. File ONNX của DINOv2-base nặng ~350 MB, vượt giới hạn file của GitHub, nên được tạo lại bằng `python -m vision.m3.export_onnx`.

## 3. Module theo dõi diễn tiến (KG6–KG7)

### 3.1. Căn chỉnh và chia vùng (KG6)

- MediaPipe Face Landmarker cho 478 điểm mốc trên mỗi ảnh.
- Phép biến đổi **đồng dạng** (xoay, dịch, phóng to đều) từ ảnh mới về ảnh mốc được ước lượng bằng RANSAC trên toàn bộ điểm mốc.
- Trên ảnh khuôn mặt thật đã xoay ±10–15°, phóng 0,8–1,25 lần, dịch tới 40 px: cả chuỗi phát hiện điểm mốc + căn chỉnh cho sai số 0,13–1,04 px, tức **0,2–0,6% khoảng cách hai mắt** ([ket-qua/kg6_alignment.md](ket-qua/kg6_alignment.md)).
- Trên 117 ảnh val ACNE04 (nhiều ảnh cận mặt, chụp nghiêng) sai số lớn hơn: trung vị 1,6% khoảng cách hai mắt, phân vị 95% là 6,1%; 30 / 588 ca (5%) lệch quá ngưỡng ghép cặp và 16 ảnh không thấy khuôn mặt ([ket-qua/kg6_acne04_val.md](ket-qua/kg6_acne04_val.md)). Vì vậy cần nhắc người dùng chụp đủ khuôn mặt.

Năm vùng (trán, má trái, má phải, mũi, cằm) được xác định trong hệ toạ độ gắn với khuôn mặt:
- Gốc ở giữa hai khoé mắt ngoài, đơn vị là khoảng cách hai mắt.
- Ranh giới theo đường lông mày, chân mũi, khoé miệng; vùng mũi hình thang hẹp dần lên sống mũi; môi trên thuộc vùng cằm.
- Cách chia không phụ thuộc góc nghiêng, kích thước ảnh hay ảnh selfie có bị lật gương. "Má trái" luôn là má trái của người được chụp.
- Hình minh hoạ: [ket-qua/kg6_regions.jpg](ket-qua/kg6_regions.jpg).

### 3.2. Ghép cặp tổn thương

- Box của ảnh mới được đưa về hệ toạ độ ảnh mốc.
- Thuật toán Hungarian ghép theo khoảng cách tâm; cặp xa hơn 0,06 lần khoảng cách hai mắt bị loại.
- Tổn thương ở ảnh mốc không ghép được → **đã lặn**; ở ảnh mới không ghép được → **mới**.

### 3.3. Chỉ số

- **Điểm tổn thương có trọng số:** nhân mụn 0,5; sẩn, mụn mủ 1; nốt, nang 3. `delta_total` = thay đổi tương đối của điểm này.
- **Mức đỏ** mỗi tổn thương = trung bình kênh a* (CIE Lab) trong box − trung vị a* của vòng da lành xung quanh. Trừ nền giúp giảm ảnh hưởng ánh sáng giữa hai lần chụp.
- **Diện tích:** thay đổi tương đối tổng diện tích box.

### 3.4. Luật 4 trạng thái

| Trạng thái | Điều kiện (theo thứ tự ưu tiên) |
|---|---|
| Xấu đi | Có nốt / nang mới; hoặc điểm tổn thương tăng ≥ 20% (và ≥ 2 điểm); hoặc điểm tăng kèm mức đỏ tăng ≥ 25% |
| Cải thiện | Điểm tổn thương giảm ≥ 20% (và ≥ 2 điểm) |
| Không đáp ứng | Không thuộc hai trường hợp trên, người dùng đang điều trị và đã ≥ 8 tuần |
| Ổn định | Các trường hợp còn lại |

- Ngưỡng 8 tuần: theo Viện Da liễu Hoa Kỳ (AAD, [Acne: Diagnosis and treatment](https://www.aad.org/public/diseases/acne/derm-treat/treat), truy cập 22/12/2026), cần ít nhất 6–8 tuần điều trị mới bắt đầu thấy ít mụn hơn. Từ đó nhóm chọn không kết luận "không đáp ứng" trước 8 tuần. Nguồn không nêu 8 tuần là mốc điều trị thất bại, và lựa chọn này chưa được kiểm chứng lâm sàng.
- Ngưỡng tối thiểu 2 điểm tránh việc 2 → 1 nốt bị tính là "giảm 50%".

### 3.5. Đánh giá trên box thật ACNE04-v2 (KG7)

Đúng như phân công, M1 chưa xong nên dùng **box có sẵn trong nhãn ACNE04**: bộ nhãn ACNE04-v2 có 1.204 ảnh và 32.443 tổn thương, mỗi tổn thương ghi theo tâm + bán kính. Lấy 532 ảnh có ≥ 6 tổn thương. Mỗi ảnh sinh 4 ca có đáp án biết trước, tổng 2.128 ca:
- xoá 30–60% box → "cải thiện";
- thêm 30–60% box mới, hoặc thêm 1 nốt → "xấu đi";
- giữ nguyên → "ổn định";
- giữ nguyên, đang điều trị 60 ngày → "không đáp ứng".

Mọi ca đều kèm đổi pose ngẫu nhiên (xoay ±15°, phóng 0,85–1,2, dịch ±30 px), nhiễu điểm mốc ~1 px và nhiễu box ±2 px.

| Điều kiện | Độ chính xác trạng thái | Precision / recall ghép cặp |
|---|---|---|
| Box đúng như nhãn | **1,000** | 1,000 / 1,000 |
| M1 bỏ sót 10% tổn thương ở lần chụp mới | 0,930 | 1,000 / 1,000 |
| Bỏ sót 20% | 0,658 | 1,000 / 1,000 |
| Báo nhầm 10% | 0,933 | 1,000 / 1,000 |
| Bỏ sót 10% + báo nhầm 10% | 0,928 | 1,000 / 1,000 |
| Bỏ sót 20% + báo nhầm 20% | 0,857 | 1,000 / 1,000 |

Ghép cặp và căn chỉnh hoạt động đúng. Sai số chủ yếu đến từ **độ ổn định của M1 giữa hai lần chụp**: khi M1 bỏ sót ≥ 20%, các ca "ổn định" bị đọc thành "cải thiện". Với M1 thật cần đo tỉ lệ bỏ sót trên cùng một người chụp hai lần (KG10).

### 3.6. Ghép với M1 thật (TH12 của Thọ)

Thọ đã chạy `/tracking/compare` với `lesions` do M1 sinh ra trên 292 ảnh test ACNE04, mỗi ảnh "chụp lại" hai kiểu: sáng hơn 10% và nhỏ hơn 10%. Da không đổi nên mọi kết luận "xấu đi" đều là báo nhầm. Số đo với bản đã sửa ([revisit_after_fix.json](../tho/ket-qua/revisit_after_fix.json)):

| Lần chụp hai | Căn chỉnh được | Báo nhầm "xấu đi" | Tổn thương còn giữ |
|---|---|---|---|
| Sáng hơn 10% | 247 / 292 | 20 (6,8%) | 5.162 / 5.555 |
| Nhỏ hơn 10% | 247 / 292 | 39 (13,4%) | 4.541 / 5.555 |

Trước khi sửa, nhóm "nhỏ hơn 10%" có 45 lượt báo nhầm (15,4%) và giữ được 3.823 / 5.555 tổn thương.

- Khi không thấy khuôn mặt, bản cũ so thẳng toạ độ pixel nên ảnh khác kích thước gần như không ghép được. Đã sửa: quy đổi box về cỡ ảnh mốc. Trên 17 ảnh val không căn chỉnh được, số tổn thương giữ được tăng từ 80 lên 309 / 369 (số đo của Thọ).
- Luật "1 nốt / nang mới là xấu đi" rất nhạy với lỗi phân loại nốt của M1. Phía Thọ đã đặt ngưỡng xác suất nốt 0,7. Các phương án như đòi ≥ 2 nốt mới hoặc ngưỡng cao hơn cần cả nhóm chốt, vì nới luật cũng có thể bỏ sót ca nặng.

## 4. Bộ test ảnh điện thoại thật và đánh giá cả hệ thống (KG5, KG8, KG10)

Đã có đủ công cụ trong `realset/` và phiếu đồng ý ([phieu-dong-y.md](phieu-dong-y.md)): ẩn danh ảnh (xoá EXIF, đổi tên), kiểm tra phiếu đồng ý, mẫu nhãn, độ đồng thuận hai người gán (kappa, QWK, MAE) và đánh giá M1 / M2 / M3 trên ảnh thật. Đã ghép trọng số M1 / M2 của Thọ và diễn tập đủ chuỗi `vision.predict_folder` → `realset.evaluate score`. Mốc so sánh dùng cùng cách tính: M1 MAE số đếm 9,29 (không gồm đốm thâm), M2 QWK 0,863, độ phủ M2 0,914 ([kg8_reference.json](../tho/ket-qua/kg8_reference.json)); M3 macro-F1 0,795, độ phủ 0,905. Cho KG10, `realset.track_visits` so mỗi lần chụp với lần đầu của chính người đó và tính tỉ lệ báo nhầm trên các cặp chụp cùng ngày. **Chưa thu ảnh** vì cần người tham gia thật.

## 5. Giới hạn

- Không có ảnh công khai cho mụn nấm và mụn do corticoid; 3 lớp mụn kê, mụn thịt, viêm nang lông chỉ còn ~50 ảnh sau khi lọc vùng mặt.
- **Không có lớp "da bình thường":** ảnh mặt không có mụn vẫn bị xếp vào một trong 7 lớp. Thử trên một ảnh chân dung không có mụn, mô hình trả "mụn cóc" với xác suất 0,83. Backend nên chỉ gọi M3 khi M1 phát hiện có tổn thương.
- Lọc vùng mặt bằng CLIP zero-shot chưa hoàn hảo: vẫn còn ảnh vai, ngón tay, gáy và vùng sinh dục ngoài (mục 1.3). Bảng quyết định từng ảnh ở `data/m3/body_filter.csv` để nhóm rà lại.
- DermNet có watermark "© Dermnet.com" và lớp mụn cóc gần như chỉ đến từ DermNet, nên mô hình có thể dựa một phần vào watermark. Kết quả theo nguồn ảnh (mục 2.4) cần được đọc kèm điều này.
- Ảnh điện thoại (SCIN) cho kết quả thấp hơn nhiều so với ảnh lâm sàng; người Việt chủ yếu tông da III–IV nhưng dữ liệu thiên về I–II.
- Không có bộ dữ liệu công khai về chuỗi ảnh mụn theo thời gian; luật 4 trạng thái chưa được kiểm chứng lâm sàng.
