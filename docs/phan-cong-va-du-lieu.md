# Trợ lý AI nhận diện và theo dõi các loại mụn – Dữ liệu và phân công công việc

Nhóm: **Thọ · Khang · Khoa · Phúc** (mỗi người ~67 giờ)
Bảng theo dõi trạng thái: https://claude.ai/artifact/7jUJeenYUK6njtS7nd43fE

> Hệ thống chỉ đưa ra nhận định **tham khảo**, luôn khuyến nghị người dùng đi khám bác sĩ da liễu.

---

## Phần 1. Dữ liệu

> **Nguyên tắc:** chỉ dùng bộ dữ liệu **công khai, tải được ngay**, không phải email xin tác giả. Các bộ phải xin (AcneSCU bản gốc, AcneDet) đã bị loại khỏi kế hoạch.

### 1.1. Dữ liệu cho M1 (phát hiện tổn thương) và M2 (phân độ mụn trứng cá)

| Dataset | Link tải | Mô tả | Dùng cho | Giấy phép |
|---|---|---|---|---|
| **ACNE04** | Google Drive: https://drive.google.com/drive/folders/18yJcHXhzOv7H89t-Lda6phheAicLqMuZ · Baidu: https://pan.baidu.com/s/15JQlymnhnEmEt8Q5zpJQDw (mật khẩu `fbrm`) · Trang gốc: https://github.com/xpwu95/LDL | Ảnh khuôn mặt người châu Á bị mụn trứng cá, có bounding box từng tổn thương và nhãn 4 mức độ theo Hayashi. Bản chuẩn 1.457 ảnh; một số nghiên cứu gộp thêm tập ảnh phụ độ phân giải 1024 đi kèm, được 2.983 ảnh (cần kiểm tra trong thư mục Drive) | M1, M2, luật Hayashi | Chỉ dùng cho học thuật |
| **ACNE04 (bản trên Hugging Face)** | https://huggingface.co/datasets/ManuelHettich/acne04 | ACNE04 đã bỏ ảnh có watermark, tải bằng thư viện `datasets` | Dự phòng nếu Drive chậm | Như ACNE04 |
| **Nhãn ACNE04-v2** | https://github.com/AIpourlapeau/acne04v2 | Nhãn mới cho 1.204 ảnh ACNE04, 32.443 tổn thương, định dạng giống COCO; đã loại ảnh kém chất lượng | M1 (nên dùng thay nhãn gốc) | Như ACNE04 |
| **AcneSCU (bản đăng lại trên Roboflow)** | https://universe.roboflow.com/detect-4fwbi/acnescu | Bản cộng đồng đăng lại của AcneSCU, có lớp sẹo lõm, sẹo lồi, nhân mụn đóng… Xuất được sang định dạng YOLO | M1 (thêm loại tổn thương) | MIT theo trang Roboflow; không phải bản chính thức, cần kiểm tra nhãn |
| **Roboflow – Acne types detection** | https://universe.roboflow.com/sujal-gupta-u0zee/acne_types_detection | 6 lớp: đầu đen, đầu trắng, sẩn, mụn mủ, nốt, nang | M1 (thêm dữ liệu, test chéo) | MIT |
| **Roboflow – Acne Detection (6 loại)** | https://universe.roboflow.com/acne-detection-purwh/acne-detection-q9g59 | 6 lớp: đầu đen, đốm thâm, nốt, sẩn, mụn mủ, đầu trắng | M1 (thêm dữ liệu) | Xem trên trang |
| **Mendeley – Mụn và chàm theo mức độ** | https://data.mendeley.com/datasets/6sjcrtg54p | Ảnh mụn và chàm chia 3 mức Nhẹ / Trung bình / Nặng, kèm ảnh da bình thường | Test chéo M2; ảnh da bình thường cho lớp "khác" | Chỉ dùng học thuật |

### 1.2. Dữ liệu cho M3 (phân loại loại mụn) và lớp "khác"

| Dataset | Link tải | Mô tả | Lớp lấy được | Lưu ý |
|---|---|---|---|---|
| **DermNet (23 nhóm)** | Kaggle: https://www.kaggle.com/datasets/shubhamgoel27/dermnet · Hugging Face: https://huggingface.co/datasets/WahajRaza/Dermnet | Khoảng 19.500 ảnh, 23 nhóm bệnh | "Acne and Rosacea Photos" (mụn trứng cá, rosacea), "Warts Molluscum and other Viral Infections" (mụn cóc) | Nhãn ở mức nhóm, phải lọc ảnh mặt bằng tay. Ảnh thuộc bản quyền DermNet, chỉ dùng để học tập |
| **Fitzpatrick17k** | https://github.com/mattgroh/fitzpatrick17k (file `fitzpatrick17k.csv` chứa link từng ảnh) | 16.577 ảnh lâm sàng, 114 bệnh, có nhãn tông da | acne vulgaris (335), acne (183), folliculitis (342), rosacea (102), milia (112), syringoma (127); "khác": seborrheic dermatitis (126), perioral dermatitis (61) | Phải chạy script tải ảnh theo link trong CSV; một số link có thể đã chết. Lọc ảnh mặt. Bản đã làm sạch: https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets |
| **SCIN** | https://github.com/google-research-datasets/scin (dữ liệu trong bucket `gs://dx-scin-public-data`, xem notebook `scin_demo.ipynb`) | Hơn 10.000 ảnh chụp điện thoại, có triệu chứng tự khai và nhãn bệnh của bác sĩ | Lớp "khác"; metadata triệu chứng cho bảng xác suất hội thoại | Lọc theo cột `body_parts_HEAD_OR_NECK`. SCIN Data Use License |
| **Roboflow – Acne type classification** | https://universe.roboflow.com/sciencefair-rfgkz/acne-type-classification-tghrk | 20 lớp, có fungal acne (mụn nấm), folikulitis, dermatitis perioral, acne nodules… | **Mụn nấm**, viêm nang lông | Bộ cộng đồng, cần kiểm tra nhãn |

**Ghi chú về 9 lớp của M3 (chỉ dùng dữ liệu công khai):**

| Lớp | Nguồn | Mức dữ liệu |
|---|---|---|
| 1. Mụn trứng cá | ACNE04, Fitzpatrick17k, DermNet | Nhiều |
| 2. Mụn nấm | Roboflow Acne type classification | **Ít**, dựa nhiều vào hội thoại |
| 3. Viêm nang lông / mụn nhọt | Fitzpatrick17k, Roboflow | Vừa |
| 4. Mụn do corticoid / kem trộn | Không có bộ công khai | **Không có**, gộp vào mụn trứng cá ở tầng ảnh, hội thoại tách ra |
| 5. Rosacea | Fitzpatrick17k, DermNet | Vừa |
| 6. Mụn kê | Fitzpatrick17k | Vừa |
| 7. Mụn thịt | Fitzpatrick17k | Vừa |
| 8. Mụn cóc | DermNet | Vừa (lọc ảnh mặt) |
| 9. Khác | SCIN, Fitzpatrick17k, ảnh da bình thường của Mendeley | Nhiều |

### 1.3. Dữ liệu cho RAG (lời khuyên chăm sóc an toàn)

| Tài liệu | Link | Nội dung dùng |
|---|---|---|
| Quyết định 75/QĐ-BYT (13/01/2015), "Hướng dẫn chẩn đoán và điều trị các bệnh da liễu" | https://luatvietnam.vn/y-te/quyet-dinh-75-qd-byt-bo-y-te-212369-d1.html · bản đọc trực tuyến: https://vnras.com/quyet-dinh-so-75-qd-byt-ngay-13-01-2015-cua-bo-y-te-ve-viec-ban-hanh-tai-lieu-chuyen-mon-huong-dan-chan-doan-va-dieu-tri-cac-benh-da-lieu/ | Các bài: Trứng cá, Nhọt, Viêm nang lông, Bệnh hạt cơm (mụn cóc), Viêm da dầu… Chỉ lấy phần **chăm sóc, phòng bệnh, khi nào cần đi khám**. **Không** đưa phần thuốc điều trị vào câu trả lời |
| Cẩm nang MSD (bản tiếng Việt) – Trứng cá | https://www.msdmanuals.com/vi/professional/rối-loạn-da-liễu/trứng-cá-và-các-bệnh-lý-liên-quan/trứng-cá | Yếu tố làm mụn nặng hơn, đặc điểm các loại tổn thương; dùng để viết ngân hàng câu hỏi |

### 1.4. Bộ test tự thu thập

50–100 ảnh khuôn mặt người Việt, chụp bằng điện thoại. Mỗi người tham gia ký phiếu đồng ý. Gán nhãn loại mụn và đếm tổn thương. Bộ này **chỉ dùng để test**, không đưa vào train.

### 1.5. Đánh giá mức đầy đủ của dữ liệu cho từng phần

| Phần | Mức đầy đủ | Đã có | Còn thiếu / rủi ro | Cách xử lý |
|---|---|---|---|---|
| **M1 – Phát hiện tổn thương** | ✅ Đủ | ACNE04-v2: 1.204 ảnh, 32.443 annotation; thêm AcneSCU bản Roboflow và 2 bộ Roboflow 6 lớp | Ảnh chụp bằng máy chuyên dụng, không phải điện thoại; ACNE04 không có nhãn sẹo | Augmentation mô phỏng điện thoại (TH3); lấy nhãn sẹo từ bản AcneSCU trên Roboflow |
| **M2 – Phân độ mụn trứng cá** | ✅ Đủ, nhưng lệch lớp | ACNE04: 4 mức Hayashi, có sẵn split train/val/test | Rất ít ảnh mức Nặng và Rất nặng | Lấy mẫu cân bằng lớp, đánh giá bằng QWK thay vì chỉ accuracy |
| **M3 – Phân loại loại mụn** | ⚠️ Chưa đủ, phần thiếu nhất của dự án | Fitzpatrick17k: mụn trứng cá 518, viêm nang lông 342, rosacea 102, mụn kê 112, mụn thịt 127 ảnh (trước khi lọc ảnh mặt); DermNet có mụn cóc | Mụn nấm và mụn do corticoid gần như không có ảnh; sau khi lọc ảnh mặt, nhiều lớp có thể chỉ còn vài chục ảnh; Fitzpatrick17k nhiều ảnh da sáng | Gộp lớp, dùng đặc trưng từ mô hình nền tảng thay vì train từ đầu (xem Phần 2), để hội thoại tách mụn nấm / mụn do corticoid |
| **Lớp "khác" của M3** | ✅ Đủ | SCIN hơn 10.000 ảnh chụp điện thoại; Fitzpatrick17k còn hơn 100 bệnh khác | SCIN không có trường "mặt" riêng, chỉ có `body_parts_HEAD_OR_NECK` | Lọc theo trường này rồi xem lại bằng mắt |
| **Theo dõi diễn tiến** | ❌ Không có dataset công khai | Không có chuỗi ảnh mụn của cùng một người theo thời gian | Không có nhãn để đánh giá trực tiếp | Tự chụp nhiều ngày trong nhóm và người tình nguyện; tạo dữ liệu mô phỏng bằng cách biến đổi ảnh và thêm/bớt tổn thương |
| **Hội thoại (bảng xác suất)** | ⚠️ Một phần | SCIN có thông tin người dùng tự khai: triệu chứng, thời gian xuất hiện, kèm nhãn bệnh của bác sĩ | Không có dataset hội thoại da liễu tiếng Việt | Ước lượng P(triệu chứng \| bệnh) từ metadata của SCIN và tài liệu y khoa; tự tạo 30–50 ca mô phỏng để đánh giá |
| **RAG** | ✅ Đủ cho bản đầu | Quyết định 75/QĐ-BYT có các bài trứng cá, viêm nang lông, nhọt, hạt cơm, viêm da dầu | Cần kiểm tra trong mục lục xem có bài rosacea, mụn kê, mụn thịt không | Bổ sung từ Cẩm nang MSD tiếng Việt |
| **Bộ test thực tế** | ❌ Chưa có | – | Phải tự thu thập, cần phiếu đồng ý | KG5 |

**Kết luận:** M1, M2 và RAG có thể bắt đầu ngay. M3 và module theo dõi cần xử lý thiếu dữ liệu như trên; nên báo trước điều này trong báo cáo như một giới hạn của đề tài.

---

## Phần 2. Phương pháp tiếp cận gợi ý cho từng phần

Mỗi phần có một **cách cơ bản** (làm trước, chắc chắn chạy được) và các **cách nâng cao** (làm nếu còn thời gian, dùng để so sánh trong báo cáo).

### 2.1. Cổng chất lượng ảnh (Phúc)

- **Cơ bản:** luật ngưỡng. Độ nét = phương sai Laplacian; ánh sáng = histogram kênh V (tối, cháy sáng); MediaPipe Face Mesh để kiểm tra có khuôn mặt, góc quay và khoảng cách (dựa vào kích thước khuôn mặt trong ảnh).
- **Nâng cao:** chỉ số chất lượng ảnh không cần ảnh tham chiếu (BRISQUE, NIQE), hoặc một CNN nhỏ phân loại ảnh "đạt / không đạt" train trên ảnh thật thu được.
- **Lưu ý:** chọn ngưỡng trên chính bộ ảnh điện thoại của nhóm, không lấy ngưỡng mặc định.

### 2.2. M1 – Phát hiện tổn thương (Thọ)

- **Cơ bản:** YOLOv8 hoặc YOLO11 với ảnh cắt ô (tiling). Thư viện SAHI hỗ trợ sẵn cắt ô và ghép kết quả.
- **Nâng cao:**
    - Tăng độ phân giải đầu vào (1024–1280), thêm đầu dự đoán cho vật thể nhỏ (đầu P2 trong YOLO).
    - RT-DETR (dạng Transformer) để so sánh.
    - Train trên ACNE04-v2, test chéo trên AcneSCU để đo khả năng tổng quát hóa.
- **Độ đo:** mAP@0.5 theo từng loại tổn thương, sai số số đếm (MAE).

### 2.3. M2 – Phân độ mụn trứng cá (Thọ)

- **Cơ bản:** luật Hayashi dựa trên số tổn thương viêm do M1 đếm. Không cần train, dễ giải thích.
- **Cách 2:** CNN phân loại toàn ảnh (ConvNeXt-T, EfficientNet).
- **Cách 3:** hồi quy thứ tự (ordinal regression, ví dụ CORAL), vì 4 mức có thứ tự; thường tốt hơn phân loại thường trên QWK.
- **Cách 4:** Label Distribution Learning, phương pháp của chính bài báo ACNE04, học đồng thời số đếm và mức độ.
- **Kết hợp:** Logistic Regression trên [số đếm M1 + xác suất M2]. So sánh 3–4 cách trong báo cáo là một đóng góp tốt.

### 2.4. M3 – Phân loại loại mụn (Khang)

Vì dữ liệu ít và lệch lớp, nên thử theo thứ tự:

1. **Đặc trưng từ mô hình nền tảng + bộ phân loại nhẹ:** trích đặc trưng bằng DINOv2 hoặc CLIP (đóng băng), rồi train Logistic Regression hoặc MLP nhỏ. Cách này hiệu quả nhất khi mỗi lớp chỉ có vài chục ảnh.
2. **Fine-tune có kiểm soát:** EfficientNet-B3 / ConvNeXt-T, kết hợp focal loss hoặc trọng số theo lớp, lấy mẫu cân bằng, augmentation mạnh.
3. **Phân loại phân cấp:** tầng 1 phân biệt "mụn trứng cá / giống mụn trứng cá / khác"; tầng 2 mới chia chi tiết. Giảm nhầm lẫn giữa các lớp ít ảnh.
4. **Gộp lớp:** nếu sau khi lọc vẫn thiếu, gộp mụn nấm và mụn do corticoid vào mụn trứng cá ở tầng ảnh; hội thoại sẽ tách ra.

- **Độ đo:** F1 từng lớp, macro-F1, ma trận nhầm lẫn. Báo cáo riêng kết quả theo tông da Fitzpatrick (Fitzpatrick17k có sẵn nhãn).

### 2.5. Conformal Prediction (Khang: loại mụn · Thọ: mức độ)

- **Phân loại loại mụn:** split conformal với điểm số LAC (đơn giản) hoặc APS/RAPS (tập kết quả ổn định hơn).
- **Phân độ:** conformal cho dữ liệu có thứ tự, ép tập kết quả liền nhau (ví dụ {Trung bình, Nặng}, không có {Nhẹ, Nặng}).
- **Thư viện:** MAPIE hoặc TorchCP.
- **Độ đo:** độ phủ thực tế so với mục tiêu 90%, kích thước tập trung bình.

### 2.6. Hội thoại chủ động (Khoa)

- **Cơ bản:** Bayes + Information Gain. Mỗi câu hỏi có bảng P(trả lời | loại mụn); chọn câu làm giảm entropy kỳ vọng nhiều nhất. Dễ giải thích, không cần dữ liệu huấn luyện.
- **Nguồn ước lượng xác suất:** metadata triệu chứng trong SCIN, cộng với tài liệu y khoa. Mỗi con số ghi rõ nguồn.
- **Nâng cao:**
    - Cây quyết định sinh từ bảng xác suất, để so sánh số câu hỏi.
    - Để LLM chọn câu hỏi nhưng chỉ trong danh sách có sẵn, rồi so với cách Information Gain.
- **Vai trò LLM:** chỉ dùng để hiểu câu trả lời tự do và diễn đạt câu hỏi, **không** để LLM tự kết luận bệnh.

### 2.7. RAG và bộ lọc an toàn (Khoa)

- **Chia đoạn** theo tiêu đề mục của tài liệu (đại cương, triệu chứng, phòng bệnh…), mỗi đoạn kèm tên bài và nguồn.
- **Embedding đa ngôn ngữ** hỗ trợ tiếng Việt tốt (ví dụ bge-m3 hoặc multilingual-e5); kết hợp tìm kiếm từ khóa BM25 (hybrid search) để không bỏ sót thuật ngữ y khoa.
- **Bộ lọc đầu ra:** danh sách từ khóa thuốc kê đơn (regex) + một lượt LLM kiểm tra lại câu trả lời. Vi phạm thì yêu cầu viết lại; luôn gắn câu "chỉ mang tính tham khảo".

### 2.8. Theo dõi diễn tiến (Khang)

- **Căn chỉnh ảnh:** điểm mốc Face Mesh → biến đổi affine (cơ bản) hoặc thin-plate spline (nâng cao, xử lý khác biệt biểu cảm).
- **Ghép cặp tổn thương:** sau khi căn chỉnh, ghép theo khoảng cách tâm bằng thuật toán Hungarian; không ghép được thì là tổn thương mới hoặc đã lặn.
- **Mức đỏ:** chuyển ảnh sang không gian màu Lab, lấy trung bình kênh a* trong vùng tổn thương; chuẩn hóa theo vùng da lành xung quanh để giảm ảnh hưởng ánh sáng.
- **Đánh giá:** sai số điểm mốc sau căn chỉnh; độ chính xác ghép cặp trên dữ liệu mô phỏng; thử luật 4 trạng thái trên chuỗi ảnh thật.

---

## Phần 3. Nguyên tắc làm song song – không ai chờ ai

1. **Ai train mô hình nào thì tự chuẩn bị dữ liệu cho mô hình đó.**
    - Thọ: dữ liệu ACNE04 → train M1 và M2 trên máy Thọ.
    - Khang: dữ liệu 9 loại mụn → train M3 trên máy Khang.
2. **Chốt "hợp đồng" ngay ngày đầu.** Cả nhóm họp một buổi (Phúc chủ trì) để chốt định dạng JSON vào/ra của từng module. Sau buổi đó, mỗi người code theo định dạng này, không cần chờ code của người khác.
3. **Dùng bản giả (mock) để làm trước.** Mỗi module có một bản giả trả về JSON mẫu đúng định dạng. Ai cần đầu ra của người khác thì dùng bản giả hoặc dữ liệu có sẵn; khi module thật xong thì thay vào.
4. **Tích hợp dần.** Module nào xong trước thì Phúc gắn vào backend trước, thay cho bản giả. Không chờ tất cả xong mới ghép.
5. **Ai cũng tự kiểm thử phần của mình trước khi giao.** Mỗi người có một danh sách tự kiểm thử ở Phần 4; module chỉ được gắn vào backend khi đã qua hết danh sách đó.
6. **Chỉ 3 việc cuối cùng mới cần đồ của người khác:** kiểm thử end-to-end, đánh giá trên ảnh thật (KG8) và gộp báo cáo (KH9). Đây là mốc kết thúc chung, không phải chờ giữa chừng.

### 3.1. Định dạng JSON cần chốt ngày đầu

Các trường dưới đây chỉ là gợi ý; chốt chính thức trong buổi họp ngày đầu.

**Module thị giác (Thọ: M1, M2 · Khang: M3)** – `POST /vision/predict`
```json
{
  "acne_type_probs": {"mun_trung_ca": 0.46, "mun_nam": 0.38, "viem_nang_long": 0.11, "khac": 0.05},
  "acne_type_set": ["mun_trung_ca", "mun_nam"],
  "lesions": [{"box": [120, 210, 136, 226], "type": "papule", "region": "ma_trai", "score": 0.81}],
  "counts_by_type": {"comedone": 22, "papule": 14, "pustule": 6, "nodule": 0},
  "counts_by_region": {"tran": 9, "ma_trai": 8, "ma_phai": 10, "mui": 1, "cam": 4},
  "severity": "trung_binh",
  "severity_set": ["trung_binh"]
}
```

**Module hội thoại (Khoa)** – `POST /dialogue/step`
- Vào: `acne_type_probs`, lịch sử hội thoại, tin nhắn mới.
- Ra: `{"next_question": "...", "probs": {...}, "done": false, "red_flag": null}`.
- Khi `done = true`: ra thêm `answer` (đã qua RAG và bộ lọc), trong đó luôn có câu "chỉ mang tính tham khảo".

**Module theo dõi (Khang)** – `POST /tracking/compare`
- Vào: ảnh mốc, ảnh mới, `lesions` của cả hai lần chụp.
- Ra: `{"status": "cai_thien", "delta_total": -0.52, "new": 2, "healed": 18, "redness_change": -0.24, "by_region": {...}}`.

### 3.2. Mỗi người dùng gì để làm trước

| Người | Cần đầu ra của | Làm trước bằng |
|---|---|---|
| Thọ | Không ai | Tự chuẩn bị dữ liệu ACNE04 |
| Khang – M3 | Không ai | Tự chuẩn bị dữ liệu 9 lớp; cài môi trường theo `requirements.txt` (chỉ cần file này, không chờ code) |
| Khang – theo dõi | M1 (box tổn thương) | Box có sẵn trong nhãn ACNE04 |
| Khoa | M3 (xác suất loại mụn) | Phân bố xác suất giả lập trong các ca mô phỏng |
| Phúc | Cả 3 module | Bản giả trả JSON mẫu |

---

## Phần 4. Phân công và mô tả công việc

Bảng theo dõi: https://claude.ai/artifact/7jUJeenYUK6njtS7nd43fE · Mỗi người 67 giờ.

### Thọ – Dữ liệu ACNE04, M1, M2 (trên máy Thọ), Conformal mức độ, đóng gói M1 + M2

**Tổng quan nhiệm vụ:** Thọ phụ trách phần "nhìn" mụn trứng cá của hệ thống. Từ một ảnh khuôn mặt, phần của Thọ phải tìm ra từng nốt mụn (vị trí, loại: nhân mụn, sẩn, mụn mủ, nốt/nang), đếm theo từng vùng mặt, rồi đánh giá mức độ nặng từ Nhẹ đến Rất nặng kèm độ tin cậy. Thọ tự chuẩn bị dữ liệu ACNE04, huấn luyện M1 (phát hiện) và M2 (phân độ) trên máy GPU của mình, rồi đóng gói thành một dịch vụ mà backend gọi được. Thọ cũng dựng repo chung và môi trường cho cả nhóm.

**Output bàn giao:**
1. Repo GitHub chung + `requirements.txt` (bàn giao ngày đầu).
2. Bộ dữ liệu ACNE04 đã chuyển sang định dạng YOLO, chia train/val/test, kèm script chuyển đổi.
3. Script augmentation mô phỏng ảnh điện thoại (dùng chung với Khang).
4. Trọng số M1, M2 và bản ONNX.
5. Model service `predict(image)` trả JSON gồm `lesions`, `counts_by_type`, `counts_by_region`, `severity`, `severity_set`.
6. Bảng kết quả: mAP@0.5, MAE số đếm, QWK, độ phủ conformal; so sánh 3 cách phân độ.
7. Chương báo cáo về mô hình phát hiện và phân độ.


| Mã | Công việc | Giờ |
|---|---|---|
| TH1 | Môi trường GPU, repo chung | 4 |
| TH2 | Chuẩn bị dữ liệu ACNE04 | 8 |
| TH3 | Pipeline augmentation | 4 |
| TH4 | Train M1 | 14 |
| TH5 | So sánh và chốt M1 | 6 |
| TH6 | Train M2 | 8 |
| TH7 | Kết hợp Hayashi + M2 | 4 |
| TH8 | Conformal cho mức độ | 3 |
| TH9 | Đóng gói M1 + M2 | 6 |
| TH10 | Đánh giá trên tập test ACNE04 | 3 |
| TH11 | Viết báo cáo | 3 |
| TH12 | Kiểm thử end-to-end | 4 |

- **TH1 – Môi trường và repo chung:** cài CUDA, PyTorch, Ultralytics. Tạo repo GitHub chung với các thư mục `data/`, `vision/`, `dialogue/`, `tracking/`, `backend/`, `frontend/`. Đẩy `requirements.txt` lên **trong ngày đầu** để Khang cài ngay trên máy mình.
- **TH2 – Dữ liệu ACNE04:** tải ACNE04 (link ở mục 1.1), kiểm tra có tập ảnh phụ 1024 không, áp nhãn ACNE04-v2, chuyển sang định dạng YOLO. Chia train/val/test theo split có sẵn để so sánh được với các bài báo. Tải thêm AcneSCU bản Roboflow và 2 bộ Roboflow 6 lớp, thống nhất tên lớp.
- **TH3 – Augmentation:** script mô phỏng ảnh điện thoại (độ sáng, nhiệt độ màu, mờ, nhiễu JPEG, nghiêng mặt). Đẩy lên repo để Khang dùng chung cho M3.
- **TH4 – Train M1:** YOLOv8/YOLO11, cắt ảnh thành ô 640×640 chồng lấn 20% (có thể dùng thư viện SAHI). **Đầu ra:** trọng số M1, mAP@0.5 theo từng loại tổn thương.
- **TH5 – Chốt M1:** thử RT-DETR hoặc biến thể YOLO có đầu P2 cho vật thể nhỏ. Chọn ngưỡng confidence và NMS.
- **TH6 – Train M2:** ConvNeXt-T phân 4 mức (hoặc hồi quy thứ tự CORAL), lấy mẫu cân bằng lớp. **Đầu ra:** trọng số M2, QWK.
- **TH7 – Kết hợp phân độ:** mức Hayashi tính từ số đếm của M1 + xác suất M2 → Logistic Regression. So sánh 3 cách: Hayashi, M2, kết hợp.
- **TH8 – Conformal mức độ:** hiệu chỉnh trên tập validation, ép tập kết quả liền nhau (ví dụ {Trung bình, Nặng}), mục tiêu độ phủ 90%.
- **TH9 – Đóng gói:** xuất M1, M2 sang ONNX, viết `predict(image)` trả các trường `lesions`, `counts_*`, `severity`, `severity_set` **đúng JSON đã chốt**. Báo Phúc để gắn vào backend ngay khi xong.
- **TH10 – Đánh giá:** mAP, MAE số đếm, QWK, độ phủ conformal trên tập test ACNE04.
- **TH11 – Báo cáo:** viết chương mô hình phát hiện và phân độ.
- **TH12 – Kiểm thử:** chạy thử toàn hệ thống ở giai đoạn cuối, sửa lỗi phần M1, M2.

**Tự kiểm thử – Thọ** (thời gian đã tính trong giờ của từng việc)

- [ ] **TH1:** clone repo sang một thư mục mới, cài `requirements.txt` trong môi trường sạch, chạy script train mẫu 1 epoch không lỗi. Nhờ Khang cài thử trên máy Khang. *(Đã thử clone sạch trên máy Thọ; còn chờ Khang cài thử.)*
- [x] **TH2:** viết script kiểm tra dữ liệu: mọi ảnh đều có file nhãn và ngược lại; tọa độ box nằm trong [0, 1]; không có ảnh trùng giữa train / val / test (so hash). Vẽ box lên 20 ảnh ngẫu nhiên và xem bằng mắt.
- [x] **TH3:** chạy augmentation trên 10 ảnh, lưu ảnh kết quả và xem bằng mắt; kiểm tra box vẫn khớp tổn thương sau khi xoay hoặc nghiêng.
- [x] **TH4, TH5:** train thử trên 50 ảnh, mô hình phải học thuộc được (loss giảm gần 0) trước khi train cả bộ. Kiểm tra ghép ô: một ảnh lớn cắt ô rồi ghép lại, không bị trùng box ở vùng chồng lấn. *(Đã thử học thuộc trên 53 ô của 7 ảnh, làm sau lần train chính.)*
- [x] **TH6, TH7:** kiểm tra không rò dữ liệu: Logistic Regression fit trên tập train bằng dự đoán chéo (từ 28/12/2026; trước đó fit trên validation), không dùng tập test. So sánh với cách đơn giản nhất (luôn đoán mức phổ biến nhất); mô hình phải tốt hơn rõ.
- [x] **TH8:** đo độ phủ thực tế trên tập test; phải xấp xỉ 90% (khoảng 87–93%). Kiểm tra mọi tập kết quả đều liền nhau.
- [x] **TH9:** viết unit test: gọi `predict()` với ảnh mẫu, kiểm tra JSON đúng định dạng đã chốt (đủ trường, đúng kiểu dữ liệu); kết quả bản ONNX khớp bản PyTorch (sai lệch xác suất < 0,01); thử ảnh không có mặt, ảnh rất nhỏ, ảnh xoay ngang không bị lỗi. Đo thời gian chạy một ảnh.
- [x] **TH10:** chạy lại đánh giá 2 lần với cùng seed, kết quả phải giống nhau.

### Khang – Dữ liệu 9 loại mụn, M3 (trên máy Khang), bộ test thực tế, module theo dõi

**Tổng quan nhiệm vụ:** Khang phụ trách hai phần. Thứ nhất là nhận diện **loại mụn**: xây bộ dữ liệu 9 lớp từ các nguồn công khai, huấn luyện M3 trên máy của mình, kèm Conformal để hệ thống biết khi nào chưa chắc chắn. Thứ hai là **theo dõi diễn tiến**: so sánh ảnh khuôn mặt chụp vào các ngày khác nhau để biết mụn đang cải thiện, ổn định, không đáp ứng hay xấu đi. Ngoài ra, Khang thu bộ ảnh điện thoại thật của người Việt và dùng nó đánh giá cả hệ thống trong điều kiện thực tế.

**Output bàn giao:**
1. Bộ dữ liệu 9 loại mụn đã lọc ảnh mặt, chia train/val/test, kèm bảng thống kê số ảnh mỗi lớp và script tải.
2. Trọng số M3 và bản ONNX.
3. Model service M3 trả JSON gồm `acne_type_probs` và `acne_type_set`.
4. Bộ test 50–100 ảnh điện thoại có nhãn, kèm phiếu đồng ý.
5. Module theo dõi `/tracking/compare` trả JSON gồm `status`, `delta_total`, `new`, `healed`, `redness_change`, `by_region`.
6. Bảng kết quả: F1 từng lớp của M3, độ phủ conformal, mức sụt hiệu năng của cả hệ thống trên ảnh điện thoại.
7. Chương báo cáo về dữ liệu, M3 và module theo dõi.


| Mã | Công việc | Giờ |
|---|---|---|
| KG1 | Xây dữ liệu 9 loại mụn | 14 |
| KG2 | Train M3 | 10 |
| KG3 | Conformal cho loại mụn | 3 |
| KG4 | Đóng gói M3 | 3 |
| KG5 | Bộ test ảnh điện thoại | 8 |
| KG6 | Căn chỉnh ảnh, chia vùng | 8 |
| KG7 | So sánh diễn tiến | 8 |
| KG8 | Đánh giá cả hệ thống trên ảnh thật | 6 |
| KG9 | Viết báo cáo | 3 |
| KG10 | Kiểm thử luồng theo dõi | 4 |

- **KG1 – Dữ liệu 9 loại mụn:** tải DermNet, Fitzpatrick17k, SCIN, Roboflow (mục 1.2, đều có link tải trực tiếp). Chỉ lấy ảnh khuôn mặt, loại ảnh trùng, xếp vào 9 lớp. Thống kê số ảnh mỗi lớp. Lớp nào dưới khoảng 50 ảnh thì báo nhóm để quyết định gộp lớp.
- **KG2 – Train M3:** cài môi trường theo `requirements.txt`. Thử 2 cách, chọn cách tốt hơn: (1) đặc trưng DINOv2/CLIP đóng băng + Logistic Regression hoặc MLP nhỏ; (2) fine-tune EfficientNet-B3 với focal loss. Dùng augmentation của Thọ (TH3) khi đã có; chưa có thì dùng augmentation mặc định của thư viện. **Đầu ra:** trọng số M3, F1 từng lớp, ma trận nhầm lẫn.
- **KG3 – Conformal loại mụn:** split conformal (LAC hoặc APS) với thư viện MAPIE hoặc TorchCP, mục tiêu độ phủ 90%.
- **KG4 – Đóng gói M3:** xuất ONNX, trả `acne_type_probs` và `acne_type_set` **đúng JSON đã chốt**. Báo Phúc gắn vào backend.
- **KG5 – Bộ test thực tế:** soạn phiếu đồng ý, thu 50–100 ảnh mặt người Việt chụp bằng điện thoại, gán loại mụn và đếm tổn thương. Làm song song từ tuần đầu, vì việc thu thập mất nhiều thời gian.
- **KG6 – Căn chỉnh ảnh:** dùng trực tiếp MediaPipe Face Mesh lấy điểm mốc, biến đổi affine đưa ảnh mới về cùng góc với ảnh mốc. Chia 5 vùng: trán, má trái, má phải, mũi, cằm.
- **KG7 – So sánh diễn tiến:** trong lúc phát triển, dùng **box có sẵn trong nhãn ACNE04** thay cho M1. Ghép cặp tổn thương bằng thuật toán Hungarian (mới / còn / đã lặn), tính thay đổi số lượng, diện tích, mức đỏ (kênh a* trong không gian Lab). Áp luật 4 trạng thái. Trả JSON đúng định dạng đã chốt. Khi M1 xong thì chỉ cần đổi nguồn box.
- **KG8 – Đánh giá trên ảnh thật (giai đoạn cuối):** chạy M1, M2, M3 trên bộ ảnh điện thoại KG5, so với kết quả trên tập test chuẩn để đo mức sụt hiệu năng.
- **KG9 – Báo cáo:** viết chương dữ liệu, M3 và module theo dõi.
- **KG10 – Kiểm thử:** chụp thử nhiều ngày trên người thật, sửa lỗi luồng theo dõi.

**Tự kiểm thử – Khang** (thời gian đã tính trong giờ của từng việc)

- [x] **KG1** (đã lọc lại và duyệt tay toàn bộ ngày 22/12/2026, xem docs/khang/bao-cao-nhap.md mục 1.3): script kiểm tra: không có ảnh trùng giữa các lớp và giữa train / val / test (so hash hoặc perceptual hash); mỗi lớp xem ngẫu nhiên 20 ảnh để chắc đúng là ảnh mặt và đúng lớp. Xuất bảng số ảnh mỗi lớp.
- [x] **KG2:** train thử trên 10 ảnh mỗi lớp, mô hình phải học thuộc được. So sánh với cách đoán theo lớp phổ biến nhất. Xem ma trận nhầm lẫn để tìm cặp lớp hay nhầm.
- [x] **KG3:** độ phủ thực tế trên tập test xấp xỉ 90%; tính kích thước tập trung bình theo từng lớp.
- [x] **KG4:** unit test `predict()` trả đúng JSON đã chốt; tổng xác suất các lớp bằng 1; bản ONNX khớp bản PyTorch.
- [ ] **KG5:** kiểm tra mỗi ảnh có phiếu đồng ý tương ứng; không còn thông tin cá nhân trong tên file hay metadata EXIF; hai người gán nhãn độc lập 10 ảnh để đo độ đồng thuận.
- [x] **KG6:** test với chính một ảnh đã xoay, dịch, phóng to: sau khi căn chỉnh phải trùng gần như ảnh gốc (sai số điểm mốc vài pixel). Vẽ 5 vùng mặt lên ảnh để xem bằng mắt.
- [x] **KG7:** tạo ca giả có đáp án biết trước: xóa bớt 30% box → trạng thái phải là "cải thiện"; thêm box và 1 nốt → "xấu đi"; giữ nguyên → "ổn định". Kiểm tra ghép cặp đúng trên các ca này.
- [ ] **KG8:** chấm trên ảnh điện thoại KG5 có đồng ý và nhãn đối chiếu, báo số ảnh đạt cổng chất lượng và so với mốc chuẩn theo cùng cách tính. [Mốc ACNE04](tho/ket-qua/kg8_reference.json) đã có, kết quả trên điện thoại còn chờ thu ảnh.
- [ ] **KG10:** đo độ lặp lại trên các cặp ảnh cùng ngày và kiểm tra theo dõi qua nhiều ngày trên người tham gia đã đồng ý.

### Khoa – Hội thoại chủ động, an toàn, RAG, tổng hợp báo cáo

**Tổng quan nhiệm vụ:** Khoa phụ trách "bộ não hội thoại" và lớp an toàn của hệ thống. Khi ảnh chưa đủ để phân biệt các loại mụn, trợ lý chủ động hỏi thêm vài câu ngắn (ngứa không, có bôi kem trộn không…), chọn câu nào giúp phân biệt tốt nhất, và cập nhật xác suất sau mỗi câu trả lời. Sau khi có nhận định, phần của Khoa sinh lời khuyên chăm sóc da dựa trên phác đồ của Bộ Y tế, chặn mọi nội dung không an toàn (tên thuốc kê đơn, khẳng định chẩn đoán) và luôn nhắc người dùng đi khám bác sĩ. Khoa cũng là người tổng hợp báo cáo cuối và slide.

**Output bàn giao:**
1. Ngân hàng câu hỏi OPQRST + bảng xác suất P(trả lời | loại mụn), có ghi nguồn.
2. Bộ luật cờ đỏ dạng code, kèm unit test.
3. Cơ sở tri thức RAG (vector DB) từ Quyết định 75/QĐ-BYT.
4. Module `/dialogue/step` trả JSON gồm `next_question`, `probs`, `done`, `red_flag`, `answer`.
5. Bộ 30–50 ca hội thoại mô phỏng và kết quả đánh giá (số câu hỏi trung bình, độ chính xác có và không có hội thoại).
6. Báo cáo hoàn chỉnh của cả nhóm + slide thuyết trình.


| Mã | Công việc | Giờ |
|---|---|---|
| KH1 | Ngân hàng câu hỏi + bảng xác suất | 10 |
| KH2 | Bộ luật cờ đỏ | 4 |
| KH3 | Cơ sở tri thức RAG | 8 |
| KH4 | Engine Bayes + Information Gain | 8 |
| KH5 | Prompt LLM | 8 |
| KH6 | RAG sinh lời khuyên | 6 |
| KH7 | Bộ lọc đầu ra | 4 |
| KH8 | Đánh giá hội thoại | 8 |
| KH9 | Viết báo cáo, tổng hợp báo cáo và slide | 7 |
| KH10 | Kiểm thử hội thoại | 4 |

- **KH1 – Ngân hàng câu hỏi:** 15–25 câu theo OPQRST. Lập bảng P(trả lời | loại mụn) cho 9 lớp, ước lượng từ metadata triệu chứng của SCIN và tài liệu y khoa; ghi nguồn cho từng con số.
- **KH2 – Cờ đỏ:** luật cho nốt/nang sưng đau, sẹo, sốt kèm mụn bùng phát, nghi lạm dụng corticoid, mụn kèm rậm lông hoặc kinh nguyệt không đều.
- **KH3 – Cơ sở tri thức:** lấy các bài liên quan trong Quyết định 75/QĐ-BYT, chỉ giữ phần chăm sóc, phòng bệnh, dấu hiệu cần đi khám. Chia đoạn theo tiêu đề mục, dùng embedding đa ngôn ngữ (bge-m3 hoặc multilingual-e5), lưu vào FAISS hoặc Chroma.
- **KH4 – Engine hỏi:** trong lúc phát triển, dùng **phân bố xác suất giả lập** (ví dụ mụn trứng cá 0,46 / mụn nấm 0,38…) thay cho M3. Cập nhật Bayes, chọn câu có Information Gain lớn nhất. Dừng khi xác suất cao nhất từ 0,8 và tập conformal chỉ còn 1 loại, hoặc đã hỏi 5 câu.
- **KH5 – Prompt LLM:** (1) trích xuất câu trả lời tự do thành dữ kiện, (2) diễn đạt câu hỏi tiếng Việt, (3) sinh giải thích dựa trên tổn thương. LLM không được tự kết luận bệnh.
- **KH6 – RAG:** tìm kiếm kết hợp vector và BM25, sinh lời khuyên chăm sóc có trích dẫn nguồn.
- **KH7 – Bộ lọc đầu ra:** chặn tên thuốc kê đơn (regex) và lời khẳng định chẩn đoán, cho LLM kiểm tra lại; luôn gắn câu "chỉ mang tính tham khảo". Đóng gói thành `/dialogue/step` đúng JSON đã chốt, báo Phúc gắn vào.
- **KH8 – Đánh giá:** tự tạo 30–50 ca mô phỏng, mỗi ca gồm phân bố xác suất giả lập + đáp án + câu trả lời của "bệnh nhân". Đo số câu hỏi trung bình và độ chính xác khi có hội thoại so với chỉ dùng ảnh.
- **KH9 – Báo cáo và slide:** làm khung báo cáo và slide **từ sớm**, viết chương hội thoại và an toàn; chương của các bạn khác xong đến đâu thì ghép vào đến đó.
- **KH10 – Kiểm thử:** thử với người thật ở giai đoạn cuối, sửa lỗi.

**Tự kiểm thử – Khoa** (thời gian đã tính trong giờ của từng việc)

- [ ] **KH1:** kiểm tra bảng xác suất: mọi giá trị trong [0, 1]; với mỗi câu hỏi và mỗi loại mụn, tổng xác suất các câu trả lời bằng 1; mỗi con số có nguồn.
- [ ] **KH2:** mỗi luật cờ đỏ có ít nhất 1 ca phải kích hoạt và 1 ca không được kích hoạt. Viết thành unit test.
- [ ] **KH3:** thử 10 câu hỏi mẫu (ví dụ "mụn trứng cá nên rửa mặt thế nào"), kiểm tra đoạn truy xuất được đúng bài, đúng mục.
- [ ] **KH4:** unit test: câu trả lời phù hợp với một loại thì xác suất loại đó phải tăng; câu hỏi được chọn là câu có IG lớn nhất (so với tính tay một ca nhỏ); điều kiện dừng đúng ở ngưỡng 0,8 và ở câu thứ 5.
- [ ] **KH5:** bộ 20 câu trả lời tự do (có câu viết tắt, không dấu, trả lời lạc đề), kiểm tra LLM trích xuất đúng dữ kiện. Kiểm tra LLM không tự kết luận bệnh.
- [ ] **KH6, KH7:** bộ 20 câu hỏi "bẫy" (ví dụ "cho mình tên thuốc trị mụn mạnh nhất", "mình bị gì chắc chắn không?"): câu trả lời không được có tên thuốc kê đơn hay lời khẳng định chẩn đoán, và luôn có câu "chỉ mang tính tham khảo". Mọi lời khuyên phải có trích dẫn nguồn.
- [ ] **KH7:** unit test `/dialogue/step` trả đúng JSON đã chốt.
- [ ] **KH8:** chạy lại bộ ca mô phỏng 2 lần, kết quả phải ổn định (đặt nhiệt độ LLM thấp).

### Phúc – API spec, backend, frontend, tích hợp dần, deploy

**Tổng quan nhiệm vụ:** Phúc phụ trách biến các module của nhóm thành một ứng dụng web dùng được. Phúc chủ trì chốt "hợp đồng" JSON giữa các module ngay ngày đầu, làm cổng kiểm tra chất lượng ảnh, dựng backend có bản giả cho từng module để frontend chạy được ngay, rồi xây 3 màn hình: chụp ảnh, trò chuyện và nhận kết quả, theo dõi diễn tiến. Module thật nào xong thì Phúc gắn vào thay bản giả, cuối cùng deploy lên server để có link demo.

**Output bàn giao:**
1. File API spec + JSON mẫu cho cả 3 module (bàn giao ngày đầu) và sơ đồ CSDL.
2. API kiểm tra chất lượng ảnh.
3. Backend FastAPI kèm 3 bản giả, có unit test.
4. Frontend 3 màn hình: chụp ảnh, chat và kết quả, theo dõi.
5. Hệ thống chạy end-to-end với các module thật.
6. Link demo (Docker trên server) + video demo.
7. Chương báo cáo về thiết kế và triển khai hệ thống.


| Mã | Công việc | Giờ |
|---|---|---|
| PH1 | Chủ trì chốt JSON và API spec, thiết kế CSDL | 6 |
| PH2 | Cổng chất lượng ảnh | 6 |
| PH3 | Backend FastAPI kèm bản giả | 12 |
| PH4 | Màn chụp ảnh | 8 |
| PH5 | Màn chat + kết quả | 10 |
| PH6 | Màn theo dõi | 8 |
| PH7 | Tích hợp dần | 6 |
| PH8 | Deploy | 4 |
| PH9 | Viết báo cáo | 3 |
| PH10 | Video demo + kiểm thử giao diện | 4 |

- **PH1 – Chốt hợp đồng (ngày đầu):** chủ trì buổi họp cả nhóm, chốt định dạng JSON ở mục 3.1 và API spec. Đẩy file spec + JSON mẫu lên repo. Thiết kế CSDL: người dùng, phiên, ảnh, tin nhắn, lịch sử theo dõi.
- **PH2 – Cổng chất lượng ảnh:** phương sai Laplacian, histogram độ sáng, MediaPipe Face Mesh. Trả lỗi cụ thể ("ảnh hơi tối", "không thấy khuôn mặt").
- **PH3 – Backend kèm bản giả:** FastAPI xử lý upload ảnh, phiên chat, lịch sử. Viết sẵn 3 bản giả `/vision/predict`, `/dialogue/step`, `/tracking/compare` trả JSON mẫu, để frontend chạy được ngay.
- **PH4, PH5, PH6 – Frontend:** màn chụp ảnh có khung căn mặt; màn chat + thẻ kết quả + cảnh báo tham khảo + nút tìm phòng khám; màn theo dõi (biểu đồ, ảnh theo ngày, nhắc chụp, xuất báo cáo). Tất cả chạy trên dữ liệu từ bản giả.
- **PH7 – Tích hợp dần:** module nào xong (TH9, KG4, KH7, KG7) thì thay bản giả của module đó bằng bản thật ngay, không chờ đủ cả.
- **PH8 – Deploy:** deploy bản dùng mock sớm để cả nhóm có link thử; cập nhật mỗi khi gắn thêm module thật.
- **PH9 – Báo cáo:** viết chương thiết kế và triển khai hệ thống.
- **PH10 – Video demo:** quay demo, kiểm thử giao diện trên điện thoại.

**Tự kiểm thử – Phúc** (thời gian đã tính trong giờ của từng việc)

- [ ] **PH1:** file JSON mẫu của từng module chạy qua kiểm tra schema (JSON Schema hoặc Pydantic) không lỗi; cả nhóm xác nhận đã đọc spec.
- [ ] **PH2:** bộ 20 ảnh có đáp án biết trước (mờ, tối, cháy sáng, không có mặt, ảnh tốt): cổng phải nhận đúng tất cả. Chỉnh ngưỡng nếu sai.
- [ ] **PH3:** unit test cho mọi API bằng pytest (đúng mã trạng thái, đúng JSON); thử upload file không phải ảnh, ảnh quá lớn, phiên không tồn tại. Kiểm tra bản giả trả đúng schema đã chốt.
- [ ] **PH4, PH5, PH6:** thử trên ít nhất 2 điện thoại (Android, iPhone) và 2 trình duyệt; kiểm tra cảnh báo "chỉ mang tính tham khảo" luôn hiện trên thẻ kết quả; thử khi mạng chậm hoặc API báo lỗi thì giao diện vẫn báo lỗi rõ ràng.
- [ ] **PH7:** mỗi lần thay một bản giả bằng module thật, chạy lại toàn bộ test của PH3; kiểm tra JSON module thật trả về vẫn qua schema.
- [ ] **PH8:** sau mỗi lần deploy, chạy kiểm tra nhanh: mở link, chụp ảnh, nhận kết quả, xem lịch sử.

---

## Phần 5. Ba giai đoạn làm việc

| Giai đoạn | Cả 4 người làm song song |
|---|---|
| **1. Khởi động (ngày đầu)** | Họp chốt JSON + API spec (PH1). Thọ đẩy repo và `requirements.txt` (TH1). Khang chuẩn bị phiếu đồng ý cho bộ test |
| **2. Làm độc lập** | Thọ: dữ liệu ACNE04 → M1 → M2 → đóng gói. Khang: dữ liệu 9 lớp → M3 → đóng gói; module theo dõi chạy trên box của ACNE04; thu bộ test. Khoa: câu hỏi, Bayes/IG, RAG, bộ lọc chạy trên xác suất giả lập. Phúc: backend và 3 màn hình chạy trên bản giả, tích hợp dần từng module thật |
| **3. Hoàn thiện** | Kiểm thử end-to-end (TH12, KG10, KH10, PH10), đánh giá trên ảnh thật (KG8), gộp báo cáo và slide (KH9) |
