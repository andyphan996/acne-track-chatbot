# Báo cáo tổng hợp AcneTrack

**Phạm vi ngày 23/12/2026.** AcneTrack giúp người dùng ghi lại ảnh khuôn mặt, xác nhận các dấu hiệu qua hội thoại và so sánh với ảnh mốc. Nhóm có thể trình diễn luồng phần mềm bằng dữ liệu minh họa. Để đánh giá trên người dùng Việt Nam, nhóm còn phải thu ảnh có đồng ý, thử hội thoại và quay video trên điện thoại thật. Các kết quả hiện có chưa đủ để sử dụng cho chẩn đoán hay triển khai thương mại.

Đọc cùng [thuyết minh cập nhật](thuyet-minh-cap-nhat.docx) và [phân công](phan-cong-va-du-lieu.md). Các số đo bên dưới lấy từ các lần chạy đã lưu của nhóm. Mỗi phép đo có tập dữ liệu và cách tính riêng. Các thay đổi ứng dụng sau những lần chạy này cần được kiểm thử lại.

## 1. Dữ liệu và thị giác của Thọ và Khang

M1 dùng YOLO11s để phát hiện tổn thương. Bộ phân loại ConvNeXt-T xử lý từng vùng ảnh cắt quanh tâm tổn thương. M2 dùng ConvNeXt-T trên toàn ảnh để ước tính mức độ. Hệ thống kết hợp xác suất từ M2 và số đếm từ M1 bằng hồi quy logistic. Luật Hayashi là mốc đối chiếu. M3 dùng EfficientNet-B3 để phân biệt bảy nhóm ảnh, gồm mụn trứng cá, viêm nang lông, rosacea, mụn kê, mụn thịt, mụn cóc và nhóm khác.

| Đại lượng | Tập đánh giá | Kết quả đã ghi nhận | Cách diễn giải |
|---|---|---|---|
| Sai số tuyệt đối trung bình khi đếm | 238 ảnh có nhãn đếm | 9,29 tổn thương mỗi ảnh | Mốc KG8 loại vết thâm. Nếu tính cả vết thâm, chỉ số là 8,07. |
| Đồng thuận phân độ | 292 ảnh kiểm thử ACNE04 | QWK 0,863 cho bản kết hợp và 0,872 cho M2 riêng | QWK phạt sai lệch nhiều mức nặng hơn sai lệch một mức. Bản kết hợp chưa cho thấy lợi thế về QWK. |
| Độ phủ tập mức độ | 292 ảnh kiểm thử ACNE04 | 91,4% chung và 80,8% ở mức rất nặng | 5 trong 26 ảnh rất nặng có nhãn đúng nằm ngoài tập dự đoán. |
| Phân loại M3 | 248 ảnh kiểm thử | Macro-F1 0,629 với EfficientNet-B3 và 0,742 với DINOv2-base | Nhóm chọn EfficientNet-B3 theo tập xác thực. Cần tập độc lập để so sánh lại. |
| Độ phủ tập nhãn M3 | EfficientNet-B3 | 86,7% với lần chia cố định và 90,3% trung bình qua 500 lần chia lại | Ngưỡng triển khai đã dùng cả 506 ảnh xác thực và kiểm thử, cần đánh giá độc lập. |

Nguồn đối chiếu gồm [mốc KG8](tho/ket-qua/kg8_reference.json), [báo cáo thị giác mục 3–5](tho/bao-cao-nhap.md), [bảng EfficientNet-B3](khang/ket-qua/m3_efficientnet-b3.md) và [bảng DINOv2-base](khang/ket-qua/m3_dinov2-base.md).

**Hai lý do cần đo lại trước khi suy rộng.** Thứ nhất, nhóm đã dùng 117 ảnh xác thực cho cả việc khớp bộ kết hợp và hiệu chỉnh tập dự đoán mức độ. Thứ hai, sau khi duyệt 2.059 ảnh, bộ M3 còn 1.712 ảnh nhưng bốn lớp chỉ có một nguồn mỗi lớp. Mụn kê, mụn thịt và viêm nang lông có lần lượt 49, 44 và 26 ảnh từ Fitzpatrick17k. Cả 87 ảnh mụn cóc đều từ DermNet. Vì vậy cần tách người tham gia và nguồn ảnh khi đánh giá lại, đồng thời xem xét ảnh hưởng của dấu bản quyền. Xem [kiểm kê dữ liệu](khang/ket-qua/kg1_stats.md) và [báo cáo của Khang](khang/bao-cao-nhap.md).

## 2. Hội thoại và an toàn của Khoa · KH9

### Sàng lọc và lựa chọn câu hỏi

Khi bắt đầu, trợ lý hỏi người dùng về dấu hiệu cảnh báo, kể cả khi ảnh không cho thấy tổn thương. Nếu số đếm bằng 0, ứng dụng ẩn phân độ, bỏ qua phân loại M3 và cho phép hỏi về chăm sóc chung sau sàng lọc. Dấu hiệu cần dừng được ưu tiên trước các bước phân biệt. Cảnh báo ở mức nhẹ hơn đi kèm kết quả và báo cáo. Khi người dùng hỏi thêm và nhắc đến dấu hiệu mới, trợ lý yêu cầu xác nhận trước khi dùng thông tin đó.

Khi có căn cứ từ ảnh, hội thoại xét thêm hai khả năng là mụn nấm và mụn do corticoid. [Bộ suy luận](../dialogue/engine.py) hiện phân bổ cho mỗi khả năng 10% xác suất ban đầu của nhóm mụn trứng cá nếu mô hình ảnh thiếu nhãn tương ứng. Vì thế những trường hợp mà ảnh thiên về nhóm khác có thể ít được xem xét. Tỷ lệ phân bổ này là giả định của nhóm.

Sau mỗi câu trả lời, hệ thống cập nhật xác suất theo Bayes và ưu tiên câu hỏi có mức giảm bất định kỳ vọng lớn nhất. Giới hạn thông thường là năm lượt phân biệt, tách riêng bước sàng lọc. Câu bắt buộc về kem trộn vẫn cần có câu trả lời. Kết quả sau trao đổi là mức phù hợp ước tính. Mục tiêu độ phủ 90% của tập nhãn ảnh không áp dụng cho kết quả này. Trong [bảng xác suất](../dialogue/BANG_XAC_SUAT.md), 147 trong 180 ô là ước lượng theo [bản rà soát](danh-gia-du-an.md). Cần chuyên gia độc lập kiểm tra các giả định.

### Đọc câu trả lời và truy xuất tài liệu

[Bộ đọc](../dialogue/reader.py) dùng Qwen3-4B đã tinh chỉnh bằng LoRA, bản 4 bit chạy cục bộ. Ứng dụng lọc các trường trích xuất theo danh sách cho phép và hiển thị để người dùng xác nhận. Có 20 nhãn câu hỏi và 17 nhãn ghi chú. Ghi chú có thể kích hoạt quy tắc cảnh báo nhưng không trực tiếp cộng điểm cho một loại mụn. Khi bộ đọc tắt, người dùng vẫn chọn được các đáp án có sẵn.

| Tập câu đã chấm | Số câu | Tỷ lệ thông tin trích ra đúng | Tỷ lệ thông tin cần trích đã tìm thấy |
|---|---:|---:|---:|
| Câu chưa dùng để sửa dữ liệu | 30 | 70,6% | 84,2% |
| Câu đã dùng để xem lỗi bản trước | 66 | 82,7% | 82,7% |
| Câu trả lời ngắn có yếu tố gây nhiễu | 84 | 85,6% | 89,2% |

Nguồn là [phép đo bộ đọc ngày 21/12/2026](../dialogue/finetune/KET_QUA.md). Trên tập 30 câu, tỷ lệ trích ra đúng còn thấp hơn mục tiêu 85% khoảng 14,4 điểm phần trăm. Nhãn tham chiếu cần người thứ hai duyệt. Ba tập này không thay thế thử nghiệm KH10.

Phần chăm sóc truy xuất đoạn có nguồn bằng BM25 và bổ sung điểm ngữ nghĩa khi có E5. Khi thiếu E5, BM25 vẫn hoạt động. [Bộ lọc đầu ra](../dialogue/safety.py) kiểm tra tên thuốc, liều dùng và câu khẳng định chẩn đoán. Khi nghiệm thu, cần rà lại từng nguồn trong [kho kiến thức](../dialogue/data/knowledge.json), kiểm tra lời trích có đúng ngữ cảnh và lưu riêng các ca bỏ sót hoặc cảnh báo thừa. Ca mô phỏng chỉ giúp kiểm tra logic.

## 3. Theo dõi qua nhiều lần chụp của Khang

[Bộ so sánh](../tracking/compare.py) đưa ảnh mới về hệ tọa độ của ảnh mốc. Khi có đủ điểm mốc, ngưỡng căn chỉnh thay đổi theo khoảng cách giữa hai mắt. Diện tích điều chỉnh theo trị tuyệt đối của định thức phần tuyến tính của phép biến đổi. Độ đỏ được so trên các cặp tổn thương viêm ghép được. Nếu căn chỉnh thất bại, ứng dụng cảnh báo và quy đổi theo kích thước ảnh. Kết quả khi đó phụ thuộc nhiều vào góc chụp.

Với hai ảnh cùng ngày, ứng dụng chỉ đối chiếu số đếm và chưa kết luận diễn tiến. Với khoảng cách dưới ba ngày, kết quả đi kèm cảnh báo. Thời gian điều trị tính từ ngày người dùng khai báo. Nếu thiếu ngày bắt đầu, hệ thống chưa đủ căn cứ áp dụng luật “không đáp ứng” sau 56 ngày. [Bốn trạng thái](../tracking/status.py) là quy tắc của đồ án, cần được thẩm định.

Trong [thử nghiệm đã lưu](tho/ket-qua/revisit_after_fix.json), nhóm tạo hai biến thể từ mỗi ảnh trong 292 ảnh kiểm thử. Bản theo dõi khi đó báo nhầm “xấu đi” ở 20 ảnh tăng sáng và 39 ảnh thu nhỏ, tổng cộng 59/584 lượt hay 10,1%. Đây là hai phép biến đổi trên cùng ảnh gốc. Cần đo lại bằng ảnh chụp lặp thật, tách tỷ lệ báo nhầm của luật thô khỏi kết quả mà giao diện cho phép kết luận. Nhóm chưa chốt thay đổi luật một nốt hoặc nang mới.

## 4. Thiết kế và triển khai của Phúc · PH9

Ứng dụng dùng React 19 và Vite cho ba màn hình chụp ảnh, trò chuyện và theo dõi. FastAPI phục vụ giao diện đã đóng gói và quản lý phiên, ảnh, hội thoại, so sánh và báo cáo. SQLite lưu thông tin từng lần chụp, đường dẫn ảnh và trạng thái hội thoại. Các tệp JPEG nằm riêng trong thư mục dữ liệu máy chủ.

| Thao tác | Xử lý và điều kiện cần kiểm tra |
|---|---|
| Mở ứng dụng | `GET /api/health` đọc trạng thái mô-đun. `POST /api/session` tạo phiên cookie HttpOnly. Người dùng có thể mất quyền xem lịch sử nếu xóa cookie. |
| Khôi phục phiên | `POST /api/recovery` cấp mã dùng một lần trước khi mất phiên. `POST /api/recover` nhận mã còn hạn trong phiên có lịch sử trống. Cần giữ mã riêng và tránh đưa mã vào video. |
| Kiểm tra và lưu ảnh | Giao diện thu nhỏ ảnh lớn. Máy chủ kiểm tra lại chất lượng. `POST /api/scans` đòi hỏi đồng ý trước khi lưu JPEG đã loại EXIF và tạo hội thoại. |
| Tiếp tục trò chuyện | Mỗi lượt có số phiên bản. Khi hai thẻ cùng sửa một lượt, máy chủ từ chối bản cũ bằng HTTP 409. Tải lại sẽ đọc trạng thái đã lưu của lần chụp. |
| Xem tiến trình | Mốc là lần đầu cùng chế độ. Xem so sánh giữ nguyên thông tin điều trị. Người dùng lưu thay đổi qua `PUT /api/scans/{id}/treatment`. |
| In và xóa | Báo cáo tổng hợp hiển thị cảnh báo theo lần chụp. Người dùng có thể xóa từng lần hoặc xóa dữ liệu của phiên. Tệp lịch và PDF đã tải cần xóa riêng trên thiết bị. |

Chế độ `demo` dùng dự đoán minh họa. Chế độ `auto` có thể dùng thành phần giả khi thiếu trọng số và cần gắn nhãn demo cho kết quả đó. Chế độ `real` yêu cầu kiểm tra khả năng nạp mô-đun trước khi phân tích. Nhóm cần ghi cấu hình và tình trạng bộ đọc khi trình diễn. Chỉ dùng dữ liệu giả lập cho kiểm thử giao diện tự động.

Hướng dẫn cài đặt và kiểm thử nằm trong [README backend](../backend/README.md) và [README frontend](../frontend/README.md). Đối chiếu [quản lý phiên](../backend/access.py), [API ứng dụng](../backend/app.py) và [lưu hội thoại](../backend/chat.py) khi kiểm tra hợp đồng dữ liệu. Chưa có bằng chứng nghiệm thu triển khai công khai PH8 hoặc lần chạy đầy đủ với toàn bộ trọng số của bản cập nhật.

## 5. Kịch bản kiểm thử và quay video của Phúc · PH10

**Chưa quay trên thiết bị thật.** Thực hiện riêng trên Chrome Android và Safari iOS. Dùng phiên thử mới, môi trường thử có quyền camera, ảnh mẫu tổng hợp và chế độ demo. Tắt thông báo cá nhân, giữ nhãn minh họa trong khung hình, không quay ảnh người thật. Mỗi thiết bị cần ghi lại phiên bản hệ điều hành, trình duyệt, ngày thử, bản ứng dụng, kết quả từng bước và thời điểm lỗi trong video.

| Thời gian dự kiến | Thao tác trong video | Kết quả cần quan sát |
|---|---|---|
| 0–20 giây | Mở trang, từ chối quyền camera rồi dùng ảnh mẫu | Có lối tiếp tục, nhãn demo rõ và chưa lưu ảnh khi chưa đồng ý. |
| 20–45 giây | Kiểm tra ảnh, đọc thông báo về cookie, chọn đồng ý và lưu | Có khung đánh dấu và bảng số đếm, phóng to rồi đóng được bằng thao tác chạm. |
| 45–80 giây | Trả lời sàng lọc, quay lại một câu, tải lại trang rồi tiếp tục | Lượt đã lưu được phục hồi. Khi bộ đọc tắt vẫn chọn đáp án được. Nếu bật, kiểm tra bước xác nhận thông tin. |
| 80–110 giây | Lưu ảnh mẫu lần hai trong ngày, mở bảng theo vùng và in báo cáo | Đúng cặp cùng chế độ, chưa kết luận diễn tiến, bản in có nhãn minh họa. |
| 110–135 giây | Tải lịch, rời màn hình chụp, xóa một lần rồi xóa toàn bộ phiên thử | Camera dừng khi rời màn hình, lịch sử trống. Dọn tệp đã tải và mục lịch thử trên máy. |

Ngoài video, thử thêm ảnh HEIC, ảnh quá lớn, mất kết nối khi lưu, cảnh báo trong bản in, màn hình hẹp và thao tác bằng trình đọc màn hình. Khi thử cấp quyền camera, hướng máy vào vật mẫu và thoát trước khi lưu. Ghi đối chiếu từng lỗi bằng mã bước, kết quả mong đợi, kết quả thực tế và lần thử lại sau sửa.

## 6. Các mốc còn chờ bằng chứng

| Mốc | Minh chứng cần bổ sung trước khi xác nhận |
|---|---|
| KG5 và KG8 | Đợt đầu 20–30 ảnh chính diện có [phiếu đồng ý](khang/phieu-dong-y.md). Mục tiêu đầy đủ theo kế hoạch là 50–100 ảnh. Báo số người, số ảnh đến từng bước, tỷ lệ bị từ chối và lý do. So sánh cùng quy tắc đếm với mốc chuẩn. |
| KG10 | Cặp chụp cùng ngày và chuỗi qua nhiều ngày của cùng người. Ghi số cặp căn chỉnh thành công, độ lệch số đếm và số lần báo nhầm. |
| KH10 | Thử ban đầu với 5–10 người. [Kế hoạch đầy đủ](../dialogue/kiemthu/HUONG_DAN.md) đặt mục tiêu ít nhất 10 người và khoảng 100 câu gõ. Cần duyệt nhãn độc lập trước khi chấm tỷ lệ trích xuất đúng. |
| PH8 và PH10 | Kết quả chạy hệ thống tích hợp trên môi trường dự kiến, biên bản thử và video Android cùng iOS. Kiểm thử trình duyệt mô phỏng được ghi riêng. |
| Thẩm định trước triển khai | Xác minh quyền dùng ảnh và mô hình, rà soát riêng tư, kiểm chứng lưu trữ và xóa dữ liệu, đánh giá độc lập về chuyên môn và pháp lý. |

Ảnh, phiếu đồng ý, nội dung hội thoại và video có thông tin nhận dạng cần được quản lý riêng ngoài kho mã nguồn. Chỉ đưa số liệu tổng hợp đã rà soát vào hồ sơ bảo vệ.
