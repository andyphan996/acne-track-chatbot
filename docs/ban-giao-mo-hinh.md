# Việc cần bàn giao cho nhóm mô hình

Đối chiếu với bản đánh giá nội bộ của dự án. Số liệu dưới đây là mốc trong bản đánh giá. Mỗi thay đổi cần ghi lại phiên bản dữ liệu, cấu hình và kết quả trước/sau.

| Ưu tiên | Người phụ trách | Việc cần sửa | Minh chứng cần nộp |
| --- | --- | --- | --- |
| P0 | Thọ · M1/M2 | Tách `dark_spots` khỏi tổng đếm dùng phân độ, vẫn trả riêng để hiển thị. Đồng bộ `phone_augment` cho M2. | Kiểm thử ảnh chỉ có thâm và ảnh có cả tổn thương hoạt động. Đo lại trên bộ ảnh điện thoại. |
| P0 | Thọ · Hiệu chỉnh M2 | Dùng dự đoán OOF K-fold trên tập train để fit hậu hợp nhất. Tách tập calibration và test. Bản cũ fit và hiệu chỉnh trên cùng 117 ảnh. Thay pickle của `grade_fusion_logreg.pkl` bằng định dạng JSON có phiên bản. | Nêu rõ cách chia theo người. Báo cáo độ phủ từng lớp, kích thước tập dự đoán và kết quả của lớp rất nặng so với mốc 80,8%. |
| P0 | Khang · M3 | Chốt ánh xạ `mun_nam` thành `mun_trung_ca` trong `DEFAULT_MERGE` và đồng bộ metadata, conformal, API 7 lớp ảnh và 2 lớp chuyên biệt của hội thoại. KG8 đã có quy ước chấm tương thích ở tầng đánh giá. | Kiểm thử ánh xạ từ nhãn gốc đến đầu ra. Xác minh bộ ONNX, metadata và conformal thuộc cùng phiên bản. |
| P0 | Khang · Dữ liệu M3 | Rà lại nguồn nhãn và nhóm theo người khi chia dữ liệu. Mụn cóc có 87/87 ảnh DermNet. Ba lớp mụn kê, mụn thịt và viêm nang lông có lần lượt 49, 44 và 26 ảnh, cùng nguồn trong từng lớp và F1 test bằng 0 theo bản đánh giá. Rà ảnh có watermark và cân nhắc lớp da không tổn thương. | Báo cáo số ảnh theo lớp, nguồn, nhóm Fitzpatrick và split. Chốt cách xử lý lớp hiếm trước khi thử hai backbone trên pilot. Điểm test cũ của DINOv2 và EfficientNet lần lượt là 0,742 và 0,629 macro-F1. |
| P1 | Khoa · Xác suất hội thoại | Rà `SPLIT_FROM_ACNE` cho trường hợp corticoid giống rosacea hoặc nhóm khác. Đồng bộ ngưỡng conformal ở lượt đầu và xuất riêng `image_conformal_set`. Rà 147/180 ô xác suất dựa trên ước lượng với chuyên môn da liễu. | Kiểm thử ca giáp ranh, báo cáo hiệu chỉnh xác suất và tỷ lệ hệ thống dừng hoặc chuyển khám. |
| P1 | Khoa · Reader và RAG | Pilot KH10 trên 5–10 người có đồng ý. Dùng log đã xử lý quyền riêng tư để đánh giá Reader v3 với mục tiêu precision từ 85%. Rà 11/27 đoạn đang dùng nguồn QĐ 75/2015, xác minh văn bản được đề xuất trong đánh giá có đúng phạm vi, mở rộng nhóm chăm sóc chung và đo chất lượng tìm kiếm E5 trước khi nới cổng từ khóa. | Bộ câu thử có nhãn, thống kê lỗi phủ định và dấu hiệu cấp thiết, bảng nguồn đối chiếu, kết quả BM25 và E5 trên cùng bộ câu hỏi. |
| P0 | Khang + Thọ · Pilot KG5/KG8/KG10 | Thu 20–30 ảnh chính diện bằng điện thoại có phiếu đồng ý. Bổ sung cặp cùng ngày và cặp nhiều ngày. Kiểm tra ngưỡng chất lượng và luật xấu đi khi có một nốt mới, với mốc báo nhầm 59/584 ca trong đánh giá cũ. | Tách tập chọn ngưỡng khỏi tập kiểm tra. Báo cáo độ đo theo lớp, cặp cùng ngày, số ca ảnh lỗi và khoảng bất định. |

**Việc kỹ thuật của nhóm M3.** Dọn ba cảnh báo Ruff hiện có tại `vision/m3/data/build_dataset.py` (F541), `vision/m3/train_finetune.py` (F401) và `vision/m3/train_head.py` (F841). Gỡ từng mục khỏi danh sách tạm trong `scripts/lint_repo.py` khi đã sửa.

**Điều kiện đánh giá thật.** Dùng phiên chạy riêng, đủ M1/M2, bộ phân loại loại tổn thương, hiệu chỉnh, điểm mốc mặt, M3 đồng bộ metadata và Qwen khi kiểm tra hội thoại tự do. Dữ liệu ảnh và nhật ký nghiên cứu đặt trong kho được phép truy cập. Bằng chứng nộp gồm báo cáo tổng hợp và phiên bản hiện vật.

**Trước triển khai rộng.** Cả nhóm cần chốt quyền sử dụng dữ liệu, xử lý ảnh đã xuất hiện trong lịch sử Git với chủ kho, thẩm định lâm sàng, điều kiện bảo vệ dữ liệu và hạ tầng lưu trữ. Xem [phân công dữ liệu](phan-cong-va-du-lieu.md) và [hồ sơ tổng hợp](bao-cao-tong-hop.md).
