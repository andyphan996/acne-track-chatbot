# Báo cáo tổng hợp AcneTrack

**Phạm vi ngày 23/12/2026.** AcneTrack giúp người dùng ghi lại ảnh khuôn mặt, xác nhận các dấu hiệu qua hội thoại và so sánh với ảnh mốc. Nhóm có thể trình diễn luồng phần mềm bằng dữ liệu minh họa. Để đánh giá trên người dùng Việt Nam, nhóm còn phải thu ảnh có đồng ý, thử hội thoại và quay video trên điện thoại thật. Các kết quả hiện có chưa đủ để sử dụng cho chẩn đoán hay triển khai thương mại.

Đọc cùng [thuyết minh cập nhật](thuyet-minh-cap-nhat.docx) và [phân công](phan-cong-va-du-lieu.md). Các số đo bên dưới lấy từ các lần chạy đã lưu của nhóm. Mỗi phép đo có tập dữ liệu và cách tính riêng. Các thay đổi ứng dụng sau những lần chạy này cần được kiểm thử lại.

## 1. Dữ liệu và thị giác của Thọ và Khang

M1 dùng YOLO11s để phát hiện tổn thương. Bộ phân loại ConvNeXt-T xử lý từng vùng ảnh cắt quanh tâm tổn thương. M2 dùng ConvNeXt-T trên toàn ảnh để ước tính mức độ. Hệ thống kết hợp xác suất từ M2 và số đếm từ M1 bằng hồi quy logistic. Luật Hayashi là mốc đối chiếu. M3 dùng EfficientNet-B3 để phân biệt bảy nhóm ảnh, gồm mụn trứng cá, viêm nang lông, rosacea, mụn kê, mụn thịt, mụn cóc và nhóm khác.

| Đại lượng | Tập đánh giá | Kết quả đã ghi nhận | Cách diễn giải |
|---|---|---|---|
| Sai số tuyệt đối trung bình khi đếm | 238 ảnh có nhãn đếm | 8,34 tổn thương mỗi ảnh | Mốc KG8 loại vết thâm, đo lại 28/12/2026. Nếu tính cả vết thâm, chỉ số là 8,01. Bản đã nộp là 9,29 và 8,07. |
| Đồng thuận phân độ | 292 ảnh kiểm thử ACNE04 | QWK 0,904 cho bản kết hợp và 0,891 cho M2 riêng (28/12/2026) | QWK phạt sai lệch nhiều mức nặng hơn sai lệch một mức. Bản kết hợp cao hơn M2 riêng nhưng chênh lệch còn trong mức dao động. Bản đã nộp là 0,863. |
| Độ phủ tập mức độ | 292 ảnh kiểm thử ACNE04 | 91,1% chung; nhẹ 87,4%, trung bình 95,3%, nặng 83,3%, rất nặng 96,2%; trung bình 1,27 mức mỗi tập | 1 trong 26 ảnh rất nặng có nhãn đúng nằm ngoài tập dự đoán. Bản đã nộp có 5 ảnh (80,8%). Ngưỡng của mức này chỉ dựa trên 10 ảnh xác thực nên con số còn dao động. Mức nhẹ và nặng dưới mục tiêu 90%. |
| Phân loại M3 | 248 ảnh kiểm thử | Macro-F1 0,629 với EfficientNet-B3 và 0,742 với DINOv2-base | Nhóm chọn EfficientNet-B3 theo tập xác thực. Cần tập độc lập để so sánh lại. |
| Độ phủ tập nhãn M3 | EfficientNet-B3 | 86,7% với lần chia cố định và 90,3% trung bình qua 500 lần chia lại | Ngưỡng triển khai đã dùng cả 506 ảnh xác thực và kiểm thử, cần đánh giá độc lập. |

Nguồn đối chiếu gồm [kết quả phân độ ngày 28/12/2026](tho/hoan-thanh-th-w.md), [mốc KG8](tho/ket-qua/kg8_reference.json), [báo cáo thị giác mục 3–5](tho/bao-cao-nhap.md), [bảng EfficientNet-B3](khang/ket-qua/m3_efficientnet-b3.md) và [bảng DINOv2-base](khang/ket-qua/m3_dinov2-base.md).

**Hai lý do cần đo lại trước khi suy rộng.** Thứ nhất, 117 ảnh xác thực vừa hiệu chỉnh tập dự đoán, vừa từng dùng để chọn ngưỡng của M1 và công thức huấn luyện M2, và ACNE04 chia theo ảnh, không theo người. Từ 28/12/2026, bộ kết hợp không còn được khớp trên 117 ảnh này mà trên 1.033 ảnh huấn luyện bằng dự đoán chéo. Thứ hai, sau khi duyệt 2.059 ảnh, bộ M3 còn 1.712 ảnh nhưng bốn lớp chỉ có một nguồn mỗi lớp. Mụn kê, mụn thịt và viêm nang lông có lần lượt 49, 44 và 26 ảnh từ Fitzpatrick17k. Cả 87 ảnh mụn cóc đều từ DermNet. Vì vậy cần tách người tham gia và nguồn ảnh khi đánh giá lại, đồng thời xem xét ảnh hưởng của dấu bản quyền. Xem [kiểm kê dữ liệu](khang/ket-qua/kg1_stats.md) và [báo cáo của Khang](khang/bao-cao-nhap.md).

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

Ứng dụng dùng React 19 và Vite 7 cho ba màn hình chụp ảnh, trò chuyện và theo dõi; FastAPI phục vụ bản dựng giao diện và quản lý phiên, ảnh, tiền xử lý, kiểm duyệt chất lượng/đồng nhất khuôn mặt, hội thoại, so sánh và phiếu báo cáo. SQLite lưu thông tin từng lần chụp, đường dẫn ảnh và trạng thái hội thoại; tệp JPEG đã xóa EXIF nằm riêng trong thư mục dữ liệu máy chủ. Toàn bộ tài nguyên giao diện và WASM đều tự host 100% nội bộ (không gọi CDN ngoài): Vite tắt inline font (`assetsInlineLimit: 0`) để đáp ứng chính sách CSP nghiêm ngặt (`script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:`), tự đóng gói bộ MediaPipe WASM vào `dist/assets/mediapipe/`, còn backend phục vụ mô hình điểm mốc tại `GET /api/assets/face_landmarker.task`.

### Kiến trúc trải nghiệm theo 4 bước (không sửa trọng số/thuật toán AI của nhóm)

- **Bước 1 — Chụp eKYC 3 góc, Ghost Face Overlay & Smart Batch Upload:**
  - **Camera hướng dẫn trực tiếp kiểu eKYC** (`frontend/ekyc.js`, `frontend/EkycCamera.jsx`): phân tích khung hình cục bộ ~7–8 FPS (`135 ms`, canvas thu nhỏ `320 px`) bằng MediaPipe FaceLandmarker WASM nội bộ và thước đo sáng/nét Canvas; hiển thị 1 câu dẫn ưu tiên rõ ràng nhất (thiếu mặt → tối/chói → quá xa/gần/lệch khung → nghiêng đầu → góc `chinh_dien`/`trai`/`phai` → mờ/rung), vòng tiến độ tự chụp sau `1,5 giây` giữ yên (độ dịch tâm mũi `< 2,5%`), điểm chuẩn bị `0–100`, nút đổi camera trước/sau và tự chuyển mượt sang 3 góc. Khi thiết bị không hỗ trợ WASM, camera tự rơi về đo sáng/nét bằng Canvas và chụp thủ công.
  - **Ghost Face Overlay khi tái khám:** tự nạp bóng mờ ảnh lần trước cùng chế độ (`opacity: 0.24`, có nút bật/tắt) ngay trong khung bầu dục giúp cố định góc mặt và khoảng cách giữa các lần tái khám.
  - **Smart Batch Upload & kiểm duyệt cùng khuôn mặt 2 tầng:** người dùng có thể chọn hoặc kéo-thả 1–3 ảnh cùng lúc (trình duyệt nén song song qua `prepareImage`, hỗ trợ fallback nhận đuôi `.jpg`/`.png`/`.webp` khi `file.type` rỗng và chặn HEIC sớm). Endpoint `POST /api/quality/batch` tự cắt viền, phân loại góc (`chinh_dien`, `trai`, `phai`), phát hiện trùng góc và đối chiếu đồng nhất khuôn mặt qua `backend/identity.py`: **Tầng 1 (ưu tiên)** dùng OpenCV `cv2.FaceRecognizerSF` với `models/face_recognition_sface_2021dec.onnx` (tải tùy chọn bằng `python -m backend.download_sface`, cosine `≥ 0,32` khớp / `0,20–0,32` lưỡng lự / `< 0,20` chặn); **Tầng 2 (tự động dự phòng)** kết hợp tỉ lệ hình học dọc 478 mốc MediaPipe (55%) và tương quan màu da `a*, b*` CIE Lab (45%, `≥ 0,72` khớp / `0,45–0,72` cảnh báo vàng kèm checkbox `same_person_confirmed=true` / `< 0,45` chặn cứng HTTP 422).
  - **Tiền xử lý OpenCV bảo toàn tín hiệu lâm sàng** (`backend/preprocess.py`): cắt viền đen/trắng đồng nhất (`≤ 12%`/cạnh), chỉ nâng sáng gamma bảo thủ (`0,82–0,92`) khi vùng mặt hơi tối (`V ∈ [45, 70)`) và cân bằng trắng Gray-World giảm chấn (`alpha = 0,25`, hệ số kênh kẹp `[0,90, 1,10]`) khi lệch màu `> 18%`; không dùng CLAHE hay làm nét mạnh để giữ nguyên ban đỏ viêm và kết cấu nhân mụn nhỏ, đồng thời tính `readiness_score` (`0–100`).
- **Bước 2 — Dashboard Kết quả 5 giây** (`frontend/ResultDashboard.jsx`, `frontend/FaceHeatmap.jsx`, `frontend/ScanPhoto.jsx`): tách bạch hai thẻ số **Mụn hoạt động** (gộp 3 góc không đếm trùng) và **Vết thâm sau mụn**, hiển thị thanh **Mức độ ước tính 4 nấc** kèm giải thích khoảng dao động bằng tiếng Việt đời thường (ẩn hoàn toàn khi 0 tổn thương), **SVG Bản đồ nhiệt 5 vùng khuôn mặt** (`mode="count"`), ảnh đánh dấu có phóng to và **chip lọc tương tác theo từng loại tổn thương** (`Nhân mụn`, `Sẩn viêm`, `Mụn mủ`, `Nốt / nang`, `Vết thâm`), tách riêng gợi ý ban đầu từ ảnh với kết quả cập nhật sau hội thoại.
- **Bước 3 — Hội thoại triệu chứng:** giữ nguyên 100% logic suy luận, bộ đọc Qwen và truy xuất RAG có nguồn của Khoa (`dialogue/`); giao diện chỉ tối ưu chống re-render SVG khi nhắn tin và bổ sung cầu nối nhận câu hỏi nhanh điền sẵn từ màn Theo dõi (`#chat/<id>?q=...`, chỉ bật khi hội thoại đã kết thúc và không có cờ đỏ).
- **Bước 4 — Theo dõi 80/20, Lịch chụp theo y văn & Phiếu khám Doctor-Ready** (`frontend/History.jsx`, `frontend/BeforeAfterSlider.jsx`, `frontend/cadence.js`, `GET /api/report`):
  - **So sánh nhanh gọn 80/20:** **Thanh kéo Trước/Sau (`BeforeAfterSlider`)** chuyển linh hoạt giữa *Kéo rèm* (cảm ứng và bàn phím `role="slider"`) và *Song song*, đồng bộ tab 3 góc; cho phép chọn **So với Lần đầu** hoặc **So với Lần liền trước** (khi có `≥ 3` lần chụp, chỉ lưu cache đối chiếu mốc Lần đầu và kiểm tra `not_comparable` trên cả ảnh má trái/phải trước khi chạy `compare`/`compare_views` để tránh rò số liệu); hiển thị **Dải 3 chỉ số vàng** (tổng thay đổi & `%`, top vùng biến động, badge 4 trạng thái), **SVG Face Delta Heatmap** (`mode="delta"`) và biểu đồ xu hướng bấm chọn lần chụp.
  - **Lịch chụp gợi ý theo y văn (AAD 2024, NICE NG198 & Teledermatology):** quy tắc thuần phía Web đề xuất `14 ngày` (mới điều trị `< 8` tuần, mức Trung bình–Rất nặng, hoặc trạng thái Xấu đi / Không đáp ứng) hoặc `28 ngày` (Nhẹ / Ổn định / Cải thiện đều), theo dõi tiến độ mốc điều trị (`Tuần 6–8` đáp ứng sớm, `Tuần 12` đánh giá đầy đủ), tránh kết luận dưới 3 ngày và xuất tệp lịch `.ics` một chạm.
  - **Thẻ "Bước tiếp theo gợi ý" & Phiếu khám Doctor-Ready PDF:** đưa ra hành động ưu tiên và 2–3 nút **Câu hỏi nhanh** an toàn (không chứa tên thuốc kê đơn hay khẳng định chẩn đoán) nối sang Chatbot của Khoa; `GET /api/report` xuất phiếu tóm tắt A4 1–2 trang để in/lưu PDF gồm `<link rel="icon" href="/mark.svg">` (hết lỗi 404 `/favicon.ico`), banner vàng nổi bật khi `demo=true`, khối 4 thẻ tóm tắt, biểu đồ xu hướng SVG nhúng thẳng, bảng theo dõi có vết thâm và vùng tập trung cao nhất, hộp cảnh báo và nhận định gần nhất có ghi ngày.

| Thao tác | Xử lý và điều kiện cần kiểm tra |
|---|---|
| Mở ứng dụng & tài nguyên nội bộ | `GET /api/health` đọc trạng thái mô-đun (`m1_m2`, `m3`, `m3_has_skin`, `reader`). `POST /api/session` tạo phiên cookie HttpOnly. `GET /api/assets/face_landmarker.task` và `/assets/mediapipe/*` phục vụ camera eKYC WASM nội bộ. |
| Khôi phục phiên | `POST /api/recovery` cấp mã dùng một lần (hiệu lực 90 ngày) trước khi mất phiên. `POST /api/recover` nhận mã trên phiên có lịch sử trống và thu hồi phiên cũ. Giữ kín mã và tránh đưa mã vào video. |
| Kiểm tra, tiền xử lý & lưu ảnh | Trình duyệt thu gọn ảnh lớn (`≤ 2048 px`, `≤ 10 MB`). `POST /api/quality` và `POST /api/quality/batch` kiểm tra chất lượng, `readiness_score` (0–100) và đồng nhất khuôn mặt 2 tầng. `POST /api/scans` đòi hỏi đồng ý (và `same_person_confirmed=true` khi vùng lưỡng lự), áp tiền xử lý OpenCV bảo toàn lâm sàng, lưu JPEG sạch EXIF và tạo hội thoại; bỏ qua chạy thừa M3 trên ảnh má khi ảnh chính đã có tổn thương. |
| Tiếp tục trò chuyện | Mỗi lượt có `revision`. Xung đột cập nhật đồng thời bị từ chối bằng HTTP 409. Tải lại khôi phục đúng lượt đã lưu; hỗ trợ điền sẵn câu hỏi nhanh từ màn Theo dõi khi hội thoại đã hoàn tất không cờ đỏ. |
| Xem tiến trình | Mốc mặc định là lần đầu cùng chế độ, hỗ trợ xem động với lần liền trước không ghi đè cache mốc đầu. Xem so sánh không làm đổi thông tin điều trị; người dùng cập nhật qua `PUT /api/scans/{id}/treatment`. |
| In báo cáo và xóa dữ liệu | `GET /api/report` xuất phiếu khám Doctor-Ready có biểu đồ SVG, banner demo và cảnh báo theo lần chụp. Người dùng có thể xóa từng lần hoặc xóa toàn bộ dữ liệu phiên (`DELETE /api/users/me`). Tệp `.ics` và PDF đã tải cần xóa riêng trên thiết bị. |

**Cấu hình chạy thực tế & bảo mật triển khai:** Chế độ `demo` dùng dự đoán minh họa có tọa độ vùng mặt khớp 3 góc; chế độ `auto` gắn nhãn demo nếu thiếu thành phần; chế độ `real` kiểm tra đủ M1/M2, phân loại tổn thương, bộ kết hợp (`fusion`), hiệu chỉnh không cũ và M3 trước khi cho phân tích. Với cấu hình **M2 ConvNeXt-T + M3 kết hợp mới (`m3_ket_hop/m3.onnx` 281 MB INT8, phình ~1,05 GB RAM khi chạy CPU do `disable_quant_qdq=1`) + E5 + Qwen3-4B (3,6 GB)**, toàn bộ stack dùng khoảng **5,6–6,2 GB RAM** (khuyến nghị máy chủ demo `≥ 8 GB RAM`; nếu tắt Qwen hoặc dùng bản `m3.onnx` cũ thì thấp hơn). Khi mở demo công khai cho điện thoại Android/iOS, bắt buộc đi qua **HTTPS reverse proxy** (Cloudflare Tunnel hoặc Caddy, giữ `BIND=127.0.0.1`), bật `ACNE_COOKIE_SECURE=1`, `ACNE_ENABLE_EVALUATION=0`, `ACNE_LEGACY_MIGRATION=0` và cấu hình Uvicorn `--proxy-headers --forwarded-allow-ips "${FORWARDED_ALLOW_IPS:-127.0.0.1}"` cùng các giới hạn tài nguyên/quyền tối thiểu (`healthcheck`, `mem_limit`, `cap_drop: [ALL]`, `no-new-privileges:true`) trong `docker-compose.yml`.

Hướng dẫn cài đặt, tải SFace và kiểm thử nằm trong [README backend](../backend/README.md) và [README frontend](../frontend/README.md). Đối chiếu [quản lý phiên](../backend/access.py), [API ứng dụng](../backend/app.py), [tiền xử lý](../backend/preprocess.py), [đồng nhất khuôn mặt](../backend/identity.py) và [lưu hội thoại](../backend/chat.py) khi kiểm tra hợp đồng dữ liệu. Chưa có bằng chứng nghiệm thu triển khai công khai PH8 hoặc lần chạy đầy đủ với toàn bộ trọng số mới của nhóm.

## 5. Kịch bản kiểm thử và quay video của Phúc · PH10

**Chưa quay trên thiết bị thật.** Thực hiện riêng trên Chrome Android và Safari iOS qua đường dẫn **HTTPS** (Cloudflare Tunnel hoặc Caddy). Dùng phiên thử mới, môi trường thử có quyền camera, ảnh mẫu tổng hợp và chế độ `demo`. Tắt thông báo cá nhân, giữ nhãn minh họa trong khung hình, không quay ảnh người thật. Mỗi thiết bị cần ghi lại phiên bản hệ điều hành, trình duyệt, ngày thử, bản ứng dụng, kết quả từng bước và thời điểm lỗi trong video.

| Thời gian dự kiến | Thao tác trong video | Kết quả cần quan sát |
|---|---|---|
| 0–25 giây | Mở trang qua HTTPS, thử **Camera eKYC** (đổi camera trước/sau, xem vòng hướng dẫn 3 góc và điểm sẵn sàng), từ chối hoặc đóng camera rồi dùng **ảnh mẫu** | Nhãn `Bản demo` rõ, thanh hướng dẫn eKYC cập nhật mượt, camera dừng hẳn khi đóng và chưa lưu ảnh khi chưa đồng ý. |
| 25–50 giây | Thử **Smart Batch Upload** (chọn 2–3 ảnh tổng hợp cùng lúc), kiểm tra **Readiness Score (0–100)**, đọc thông báo cookie, chọn đồng ý và lưu | Hệ thống tự phân góc, liệt kê ảnh trùng góc/không đạt (nếu có), hiển thị trạng thái đồng nhất khuôn mặt; lưu xong mở ngay Dashboard kết quả. |
| 50–80 giây | Xem **Dashboard kết quả 5 giây**: thanh mức độ 4 nấc, **SVG Face Heatmap**, bật/tắt **chip lọc loại tổn thương** trên ảnh và phóng to | Số mụn hoạt động tách bạch vết thâm, chip lọc bật đúng nhóm khung màu, hộp thoại phóng to mở/đóng mượt bằng thao tác chạm. |
| 80–115 giây | Trả lời sàng lọc, quay lại một câu, tải lại trang rồi hoàn tất câu hỏi phân biệt | Lượt đã lưu được phục hồi sau tải lại; khi tắt Qwen vẫn chọn nút bình thường; hiện nhận định cập nhật sau hội thoại và ô hỏi tiếp chăm sóc da. |
| 115–155 giây | Mở lại camera để quan sát **Ghost Face Overlay** rồi lưu lần chụp mới (có khai báo đang điều trị); mở **Theo dõi 80/20**: kéo **Before/After Slider** (đổi *Kéo rèm / Song song*), xem **Delta Heatmap**, bấm **Câu hỏi nhanh** ở thẻ *Bước tiếp theo gợi ý* sang Chat, mở **Nhắc chụp (14/28 ngày)** tải `.ics` và mở **Báo cáo tổng hợp** | Đúng cặp cùng chế độ, thanh kéo mượt cảm ứng, chuyển mốc *Lần đầu / Lần liền trước* hoạt động khi có `≥ 3` lần chụp, câu hỏi nhanh điền sẵn ở Chat, khung nhắc hiện căn cứ AAD 2024/NICE NG198, phiếu PDF có banner demo + biểu đồ SVG. |
| 155–180 giây | Tạo/kiểm tra hộp thoại mã khôi phục (không lộ mã thật), xóa một lần chụp rồi xóa toàn bộ phiên thử | Lịch sử trở về trống, xóa sạch lời nhắc trình duyệt; dọn tệp `.ics` và PDF đã tải khỏi thiết bị. |

Ngoài video, cần kiểm thử bổ sung: ảnh HEIC gốc iOS, tệp ảnh không có MIME (`file.type` rỗng), ảnh quá lớn `> 50 MB`, tải ghép ảnh của 2 khuôn mặt mẫu khác nhau để xác minh cảnh báo/chặn đồng nhất khuôn mặt, mất kết nối khi lưu, cảnh báo cờ đỏ trong bản in PDF, màn hình hẹp `320px` không tràn ngang và thao tác bàn phím/trình đọc màn hình. Tự động hóa hồi quy trên Chromium mô phỏng chạy qua `.venv\Scripts\python.exe -m tests.web_demo` (bắt buộc `0 console.error` và `0 pageerror` trên toàn bộ luồng kể cả `/api/report`) cùng bộ Vitest `npm.cmd test --prefix frontend`; cần ghi tách biệt kết quả mô phỏng với biên bản thử trên máy thật.

## 6. Các mốc còn chờ bằng chứng

| Mốc | Minh chứng cần bổ sung trước khi xác nhận |
|---|---|
| KG5 và KG8 | Đợt đầu 20–30 ảnh chính diện có [phiếu đồng ý](khang/phieu-dong-y.md). Mục tiêu đầy đủ theo kế hoạch là 50–100 ảnh. Báo số người, số ảnh đến từng bước, tỷ lệ bị từ chối và lý do. So sánh cùng quy tắc đếm với mốc chuẩn. |
| KG10 | Cặp chụp cùng ngày và chuỗi qua nhiều ngày của cùng người. Ghi số cặp căn chỉnh thành công, độ lệch số đếm và số lần báo nhầm. |
| KH10 | Thử ban đầu với 5–10 người. [Kế hoạch đầy đủ](../dialogue/kiemthu/HUONG_DAN.md) đặt mục tiêu ít nhất 10 người và khoảng 100 câu gõ. Cần duyệt nhãn độc lập trước khi chấm tỷ lệ trích xuất đúng. |
| PH8 và PH10 | Kết quả chạy hệ thống tích hợp trên môi trường dự kiến, biên bản thử và video Android cùng iOS. Kiểm thử trình duyệt mô phỏng được ghi riêng. |
| Thẩm định trước triển khai | Xác minh quyền dùng ảnh và mô hình, rà soát riêng tư, kiểm chứng lưu trữ và xóa dữ liệu, đánh giá độc lập về chuyên môn và pháp lý. |

Ảnh, phiếu đồng ý, nội dung hội thoại và video có thông tin nhận dạng cần được quản lý riêng ngoài kho mã nguồn. Chỉ đưa số liệu tổng hợp đã rà soát vào hồ sơ bảo vệ.
