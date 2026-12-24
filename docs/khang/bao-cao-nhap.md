# Chương báo cáo (KG9): Dữ liệu, M3 và module theo dõi

> Số liệu lấy từ lần chạy trên Kaggle (GPU Tesla T4, notebook `khangdi/acne-track-chatbot`, phiên bản 11, 22/12/2026, sau khi lọc lại dữ liệu KG1). Báo cáo đầy đủ của từng mô hình ở [ket-qua/](ket-qua/).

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

1. **Ánh xạ nhãn.** Trong 9 nhóm mà hệ thống xem xét, bộ ảnh dùng cho M3 thiếu mẫu riêng cho mụn nấm và mụn do corticoid. Mô hình có **7 lớp đầu ra**. Hội thoại xét thêm hai khả năng này bằng các câu hỏi về cảm giác ngứa, độ đồng đều của nốt và tiền sử sử dụng kem. Cần kiểm tra quy tắc gộp hai nhãn khi chấm trên ảnh điện thoại.
2. **Bỏ dấu hiệu nguồn ảnh:** ảnh Fitzpatrick17k từ atlasdermatologico có chữ "SFS" ở đáy → cắt 14% chiều cao cuối ảnh.
3. **Chỉ giữ ảnh vùng mặt** (yêu cầu KG1), bốn lớp lọc:
   - **Tên file DermNet** cho biết vùng cơ thể (plantar, periungual, finger, histology…): loại 148 ảnh.
   - **MediaPipe Face Detector** chỉ tính là "thấy mặt" khi khuôn mặt chiếm ≥ 3% diện tích ảnh (mặt nhỏ hơn thường là báo nhầm trên ảnh thân người).
   - **Hai mô hình ảnh–chữ zero-shot** (CLIP ViT-L/14 và SigLIP so400m) so ảnh với 7 câu mô tả vùng mặt (cả mặt, má, trán, cằm, mũi, quanh mắt, quanh môi) và 25 câu mô tả vùng khác (lưng, ngực, vai, cổ, gáy, tay, ngón, chân, bàn chân, móng, vùng kín, mông, da đầu, trong miệng…). Ngưỡng: tổng xác suất nhóm "mặt" ≥ 0,6, hoặc ≥ 0,3 với ảnh MediaPipe thấy mặt. Câu mô tả chỉ theo **vị trí**, không theo bệnh (câu "da mặt có mụn" khớp cả mụn ở lưng). Câu quá cụ thể về bộ phận sinh dục làm CLIP gán nhầm cả ảnh chân dung, nên chỉ dùng câu chung.
     - Lớp "khác": cả hai mô hình phải đồng ý.
     - 6 lớp mụn: chỉ cần một mô hình đồng ý để vào danh sách ứng viên (bắt cả hai đồng ý thì lớp viêm nang lông chỉ còn 20 ảnh).
   - **Duyệt tay toàn bộ 2.059 ứng viên** trên ảnh ghép đánh số (`python -m vision.m3.data.check_dataset --sheets-all`): loại 347 ảnh tai, da đầu, gáy, cổ, thân, tay, ảnh mô bệnh học, ảnh bị che kín, và ảnh cận cảnh không nhận ra vị trí. Quyết định từng ảnh, kèm lý do, ở `data/m3/review.csv`; lần build sau đọc lại file này.
4. **Loại trùng:** perceptual hash 64 bit, trùng khi khoảng cách Hamming ≤ 6. Nhóm trùng cùng nhãn giữ 1 ảnh; nhóm trùng khác nhãn bị loại hết.
5. **Gom ảnh gần trùng vào cùng một split** (không loại): Hamming ≤ 12, hoặc cosine embedding CLIP ≥ 0,97 (bắt ảnh cắt khác khung, đổi sáng, thêm viền mà hash bỏ sót). Cặp giống nhất được nối trước, mỗi nhóm tối đa 20 ảnh. Không giới hạn thì nối dây chuyền: ở ngưỡng 0,95, một nhóm phình tới 329 ảnh và làm lệch tỉ lệ chia.
6. **Chia train / val / test = 70 / 15 / 15**, phân tầng theo lớp và theo **nhóm** (cùng ca SCIN, ảnh gần trùng) để không rò rỉ giữa các tập.

### 1.3. Thống kê

| Lớp | train | val | test | Tổng |
|---|---|---|---|---|
| Mụn trứng cá | 382 | 86 | 76 | 544 |
| Viêm nang lông / mụn nhọt | 19 | 4 | 3 | **26** |
| Rosacea | 214 | 47 | 46 | 307 |
| Mụn kê | 35 | 7 | 7 | **49** |
| Mụn thịt | 32 | 6 | 6 | **44** |
| Mụn cóc | 61 | 13 | 13 | 87 |
| Khác | 463 | 95 | 97 | 655 |
| **Tổng** | 1.206 | 258 | 248 | 1.712 |

Theo nguồn: Fitzpatrick17k 1.031, DermNet 587, SCIN 94.

**Cần nhóm quyết định:** ba lớp dưới ngưỡng 50 ảnh của KG1. Viêm nang lông giảm mạnh (55 → 26) vì phần lớn ảnh công khai là da đầu, gáy, râu cận cảnh hoặc thân người. Hiện vẫn giữ riêng cả ba lớp. Đề xuất: gộp mụn kê và mụn thịt thành "sẩn nhỏ không viêm"; viêm nang lông gộp vào "khác", hoặc để hội thoại hỏi thêm (vị trí vùng râu, ngứa, sau cạo).

**Tự kiểm thử KG1: đạt** (rà lại ngày 22/12/2026, sau khi Thọ chỉ ra lỗi của bản trước):
- Bản trước còn ảnh không phải mặt (lớp mụn thịt 4/20 ảnh vùng sinh dục, ảnh ngón tay ở lớp mụn cóc, vai / da đầu / gáy) và 56 cặp nghi trùng nằm ở hai tập khác nhau ([kg1_nghi_trung.csv](ket-qua/kg1_nghi_trung.csv), danh sách của bản cũ).
- Bản này: toàn bộ ảnh đã được xem bằng mắt; `check_dataset` báo 0 lỗi với ngưỡng rò rỉ Hamming ≤ 12 (bản cũ chỉ kiểm ≤ 6); mỗi lớp có ở cả 3 split.
- Ảnh ghép có mặt bệnh nhân nên không để trên GitHub; tạo lại trên máy bằng `python -m vision.m3.data.check_dataset --sheets` (20 ảnh ngẫu nhiên mỗi lớp) hoặc `--sheets-all` (toàn bộ).
- Hệ quả: số liệu M3 dưới đây **thấp hơn bản trước** (macro-F1 test 0,795 → 0,63–0,74). Bản trước bị đẩy lên bởi ảnh trùng giữa train và test và ảnh thân người dễ phân biệt.

## 2. M3 – phân loại loại mụn (KG2–KG4)

### 2.1. Cách 1: đặc trưng mô hình nền tảng đóng băng + bộ phân loại nhẹ

- Ảnh co cạnh ngắn về 256, cắt giữa 224×224.
- Đặc trưng từ DINOv2-base (token CLS nối trung bình các token patch) hoặc CLIP ViT-B/32 (embedding ảnh), có lật ảnh khi trích.
- Train Logistic Regression có trọng số lớp cân bằng (4 mức điều chuẩn) và MLP 1 lớp ẩn 256 (lấy mẫu cân bằng).
- Chọn mô hình bằng macro-F1 qua 5-fold CV **chỉ trên tập train**.
- StandardScaler được gộp vào trọng số để xuất ONNX một khối.

### 2.2. Cách 2: fine-tune

- EfficientNet-B3 (ảnh 300×300), focal loss (γ = 2), lấy mẫu nghịch tần suất lớp.
- Augmentation: **dùng chung TH3 của Thọ** (`vision.augment.phone_augment`: ánh sáng, nhiệt độ màu, mờ, nhiễu, nén JPEG, giảm phân giải, nghiêng / xoay mặt) + cắt ngẫu nhiên.
- AdamW + cosine, 20 epoch, giữ epoch có macro-F1 trên val cao nhất (epoch 15).

### 2.3. Conformal Prediction (KG3)

- Split conformal, mục tiêu độ phủ 90% (α = 0,1). So sánh hai điểm số:
  - LAC: 1 − xác suất của lớp đúng.
  - APS: tổng xác suất các lớp xếp trên lớp đúng.
- Tập kết quả luôn chứa lớp có xác suất cao nhất.
- **Đánh giá độ phủ:** chia ngẫu nhiên val ∪ test làm đôi theo nhóm ảnh 500 lần; mỗi lần hiệu chỉnh trên một nửa, đo trên nửa kia. Cách này cần thiết vì độ phủ của **một** lần chia dao động khá mạnh trên tập test ~300 ảnh. Ví dụ, lần chia cố định cho 0,88 nhưng độ lệch chuẩn giữa các lần chia là 0,025.
- **Ngưỡng dùng thật** được hiệu chỉnh trên toàn bộ 506 ảnh val ∪ test và lưu trong `m3_meta.json`. Mô hình chỉ train trên train.

### 2.4. Kết quả

| Cách | macro-F1 (val) | macro-F1 (test) | Độ chính xác (test) | Độ phủ conformal APS | Kích thước tập TB |
|---|---|---|---|---|---|
| Đoán lớp phổ biến nhất ("khác") | – | 0,080 | 0,391 | – | – |
| **EfficientNet-B3 fine-tune** (chọn) | **0,690** | 0,629 | 0,726 | 0,903 ± 0,030 | 1,56 |
| DINOv2-base + Logistic Regression (C = 0,05) | 0,681 | 0,742 | 0,790 | 0,903 ± 0,029 | 1,35 |
| CLIP ViT-B/32 + MLP | 0,664 | 0,706 | 0,794 | 0,905 ± 0,029 | 1,50 |

- **Chọn mô hình:** theo macro-F1 trên **val**, luật đặt từ trước, không nhìn test. Ba cách chỉ chênh 0,03 trên val (258 ảnh, lớp nhỏ chỉ 4–7 ảnh), tức trong mức nhiễu.
- **Lưu ý:** điểm val của bản fine-tune dao động mạnh giữa các epoch (0,58–0,69), và việc giữ epoch tốt nhất làm điểm val lạc quan; trên test, DINOv2-base tốt hơn rõ. Không đổi luật chọn sau khi đã xem test. DINOv2-base được giữ làm phương án dự phòng (`vision/m3/weights/dinov2-base/`); nếu nhóm muốn chọn lại, cần một tập kiểm định độc lập, ví dụ ảnh điện thoại KG5.
- **Tự kiểm thử KG2:** train trên 10 ảnh mỗi lớp thì mô hình học thuộc được (độ chính xác 1,000 với cả DINOv2-base và CLIP, từ log Kaggle). Mọi cách đều vượt xa cách đoán theo lớp phổ biến nhất.

F1 từng lớp của mô hình được chọn (tập test):

| Lớp | Số ảnh test | F1 | Độ phủ conformal | Kích thước tập TB |
|---|---|---|---|---|
| Khác | 97 | 0,717 | 0,866 | 1,42 |
| Mụn cóc | 13 | 0,647 | 0,846 | 1,31 |
| Mụn kê | 7 | 0,769 | 0,714 | 1,14 |
| Mụn thịt | 6 | 0,769 | 0,833 | 1,33 |
| Mụn trứng cá | 76 | 0,789 | 0,947 | 1,53 |
| Rosacea | 46 | 0,714 | 0,804 | 1,39 |
| Viêm nang lông / mụn nhọt | 3 | 0,000 | 0,333 | 1,33 |

- **Cặp lớp hay nhầm** (thật → đoán): rosacea → khác (14), khác → mụn trứng cá (10), mụn trứng cá → khác (10), khác → rosacea (6). Viêm nang lông chỉ có 3 ảnh test nên F1 không có ý nghĩa thống kê. Split conformal chỉ bảo đảm độ phủ **trung bình**, không bảo đảm cho từng lớp.
- **Theo tông da** (chỉ ảnh Fitzpatrick17k có nhãn tông da):

  | Tông da | Số ảnh | Độ chính xác | macro-F1 |
  |---|---|---|---|
  | I–II | 83 | 0,723 | 0,47 |
  | III–IV | 52 | 0,654 | 0,40 |
  | V–VI | 13 | 0,692 | 0,23 |

  Mẫu V–VI rất ít nên chưa kết luận được.
- **Theo nguồn ảnh:**

  | Nguồn | Số ảnh | Độ chính xác | macro-F1 |
  |---|---|---|---|
  | DermNet | 98 | 0,765 | 0,72 |
  | Fitzpatrick17k | 136 | 0,713 | 0,52 |
  | SCIN (ảnh điện thoại) | 14 | 0,571 | 0,61 |

  Ảnh điện thoại vẫn khó hơn ảnh lâm sàng; KG8 cần đo mức sụt trên ảnh người dùng thật.

### 2.5. Đóng gói (KG4)

- `export_onnx` xuất ảnh → xác suất thành một file ONNX. Sai lệch lớn nhất so với PyTorch là khoảng 9×10⁻⁸ (`onnx_max_abs_diff` trong `m3_meta.json`).
- `M3Service.predict(image)` trả `{"acne_type_probs", "acne_type_set"}` đúng JSON đã chốt; tổng xác suất bằng 1 (có test tự động).
- `vision/m3/weights/m3.onnx` (EfficientNet-B3, 43 MB) có sẵn trong repo, dùng được ngay. Phương án dự phòng DINOv2-base chỉ lưu `head.npz`; file ONNX (~350 MB) tạo lại bằng `python -m vision.m3.export_onnx`.
- Ảnh mặt không có mụn (ảnh mẫu trong test): bản này trả "khác" 0,52, rosacea 0,41; bản trước trả nhầm mụn cóc 0,83. Hệ thống vẫn nên chỉ gọi M3 khi M1 thấy tổn thương.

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

Nhóm đã chuẩn bị [phiếu đồng ý](phieu-dong-y.md) và công cụ trong `realset/` để bỏ EXIF, đổi tên tệp, kiểm tra phiếu, ghi nhãn và đo độ đồng thuận giữa hai người gán nhãn. Ảnh mặt vẫn có khả năng nhận dạng người tham gia sau khi bỏ EXIF. Nhóm đã diễn tập chuỗi `vision.predict_folder` → `realset.evaluate score` trên tập chuẩn.

[Mốc ACNE04](../tho/ket-qua/kg8_reference.json) cho sai số đếm tuyệt đối trung bình 9,29 tổn thương mỗi ảnh khi bỏ đốm thâm. Phân độ kết hợp M1 và M2 có QWK 0,863 và độ phủ 0,914. [M3 EfficientNet-B3](ket-qua/m3_efficientnet-b3.md) có macro-F1 0,629, độ phủ 0,867 trên lần chia cố định và độ phủ trung bình 0,903 khi chia lại 500 lần. Với KG10, `realset.track_visits` so mỗi lần chụp với lần đầu của cùng người và đo phản ứng của luật gốc trên cặp cùng ngày. **Chưa có kết quả trên ảnh điện thoại KG5.**

## 5. Giới hạn

- Bộ M3 có 7 lớp ảnh. Mụn nấm và mụn do corticoid chỉ là giả thuyết bổ sung trong hội thoại. Khi chấm theo bảy lớp cần kiểm tra ánh xạ cả hai nhãn trước khi tổng hợp kết quả.
- Ba lớp ít mẫu đều chỉ có ảnh từ Fitzpatrick17k. Mụn kê có 49 ảnh, mụn thịt 44 và viêm nang lông 26. Tập kiểm thử tương ứng chỉ có 7, 6 và 3 ảnh. [EfficientNet-B3](ket-qua/m3_efficientnet-b3.md) có F1 bằng 0 trên ba ảnh viêm nang lông. Nhóm còn phải quyết định giữ riêng, bổ sung dữ liệu hay gộp lớp.
- **Thiếu lớp da bình thường.** Khi thử riêng, M3 từng trả “mụn cóc” với xác suất 0,83 trên một ảnh chân dung không có mụn. [Dịch vụ tích hợp](../../backend/services.py) bỏ qua M3 nếu tổng số tổn thương bằng 0. Cơ chế này vẫn phụ thuộc vào sai số của M1.
- Nhóm đã duyệt tay 2.059 ảnh ứng viên, loại 347 ảnh và giữ 1.712 ảnh (mục 1.2 và 1.3). Các ví dụ sai vùng cơ thể nêu ở mục 1.3 thuộc bản cũ. Với nguồn mới, cần tiếp tục duyệt thủ công và lưu quyết định vào `data/m3/review.csv`.
- Toàn bộ 87 ảnh mụn cóc đều từ DermNet. Dấu bản quyền trên ảnh có thể tạo tín hiệu nhận dạng nguồn. Cần kiểm tra trên nguồn độc lập trước khi suy rộng. SCIN chỉ đóng góp 94 trong 1.712 ảnh, chưa đủ để kết luận hiệu năng trên điện thoại người Việt.
- Độ phủ APS của EfficientNet-B3 là 86,7% trên lần chia cố định và trung bình 90,3% qua 500 lần chia lại. Ngưỡng triển khai dùng cả 506 ảnh xác thực và kiểm thử nên cần tập mới độc lập để đo độ phủ của chính ngưỡng đó.
- Không có bộ dữ liệu công khai về chuỗi ảnh mụn theo thời gian; luật 4 trạng thái chưa được kiểm chứng lâm sàng.
