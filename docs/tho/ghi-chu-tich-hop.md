# Ghi chú tích hợp (TH12)

Kết quả ghép `VisionService` (M1, M2), `M3Service` và `/tracking/compare` bằng code thật, ngày 21/12/2026, đo lại 22/12/2026.
Test: `tests/test_vision_integration.py`. Hội thoại thử trên nhánh `khoa/dialogue` (`f2dabf0`, PR 1, chưa merge).
Ngày 22/12/2026 thử cả sản phẩm sau khi merge PR 1 và PR 2 (`51a5067`): xem mục "Cả sản phẩm qua backend" ngay dưới.

## Cả sản phẩm qua backend (22/12/2026, `main` `51a5067`)

Backend của Phúc chạy trên máy bằng `uvicorn` (không qua docker), trọng số thật: M1, M2 của Thọ và `m3.onnx` của Khang.
Chưa có model đọc chữ của Khoa (file GGUF 2,5 GB), nên hội thoại trả lời bằng nút bấm.
Lệnh: `python -m vision.e2e_backend --url http://127.0.0.1:8000`. Kết quả: [th12_e2e.json](ket-qua/th12_e2e.json).

**22/22 kiểm tra đạt:**
- `/api/health` báo M1/M2 và M3 chạy thật.
- 8 ảnh test ACNE04 (2 ảnh mỗi mức) qua `/vision/predict` đều trả 200, có câu "tham khảo". Mức đúng nằm trong `severity_set` ở 8/8 ảnh, đoán đúng mức 7/8. Chậm nhất 3,15 s/ảnh trên CPU.
- Ảnh hỏng trả 400. Ảnh 40x40 bị cổng chất lượng trả 422 kèm câu hướng dẫn.
- Chụp lần 1, rồi hội thoại kết thúc sau 1 câu sàng lọc và 2 câu hỏi (câu trả lời là giả lập: luôn chọn ô đầu tiên), có trích nguồn Bộ Y tế, có câu khuyên đi khám.
- Chụp lần 2 (cùng ảnh, sáng hơn 10%): `/api/progress` báo `on_dinh`. Có báo cáo HTML. Xóa một lần chụp và xóa toàn bộ dữ liệu đều chạy; mã người dùng hết hiệu lực sau khi xóa.
- Ảnh lưu trên máy chủ không còn EXIF.
- Đã thử thêm bằng trình duyệt: chụp (chọn file), xem kết quả, trả lời 5 câu bằng nút, xem màn Theo dõi. Không có lỗi.

**Điều cả nhóm cần biết:**
- **Ảnh ACNE04 không qua được cổng chất lượng:** 8/8 ảnh bị chặn (6 ảnh "mặt quay nghiêng", 2 ảnh "không thấy mặt"), vì ACNE04 chụp nghiêng
  hai bên má. Cổng làm đúng thiết kế. Nhưng như vậy sản phẩm chỉ nhận ảnh chính diện, còn M1, M2 được train và đánh giá trên ảnh nghiêng.
  Số đo trên ACNE04 chưa nói được độ chính xác trên ảnh selfie. Cần bộ ảnh thật của Khang (KG5, KG8) để đo lại. Khi demo, dùng ảnh
  chụp chính diện, không dùng ảnh ACNE04.
- **Phúc, mặt không có mụn:** M1 đếm 0 tổn thương nhưng `severity_set` là `[nhe, trung_binh]`. Màn kết quả hiện "Nhẹ – Trung bình, ảnh chưa đủ
  rõ", còn màn Theo dõi hiện "Nhẹ". Nên thống nhất một cách hiện: khi đếm 0, có thể hiện "không thấy tổn thương" thay cho mức độ.
  Thọ không đổi mô hình vì ngưỡng đã chọn trên val; ACNE04 không có ảnh da sạch, nên M2 không chắc chắn ở trường hợp này.
- **Khoa, Phúc, ảnh không có tổn thương:** backend không gọi M3, nên hội thoại bắt đầu từ phân bố đều. Kết luận "chưa đủ thông tin" kèm 7 khả năng
  (có cả "mụn cóc 19%"). Nên cân nhắc nói thẳng "ảnh không thấy mụn" trước danh sách này.
- **Đặt `m3.onnx`:** trên máy Thọ file nằm ở `vision/m3/weights/m3.onnx`. Phải đặt `M3_ONNX` trỏ tới đó, hoặc chép vào `models/` như README backend. Nếu không, `test_real_modules` của backend bị bỏ qua; khi có biến này, cả 11 test backend đều qua.
- **Lỗi cũ của Khoa đã sửa:** test hội thoại qua trên Windows mà không cần `PYTHONUTF8=1`. Ảnh đếm được nốt/nang giờ chỉ tick sẵn ô sàng lọc,
  người dùng xác nhận thì mới dừng (đúng đề xuất ở mục Khoa bên dưới).
- **ruff:** cấu hình ruff ở `pyproject.toml` chỉ áp cho phần của Thọ, nên đã loại thêm `backend/`, `dialogue/`, `frontend/`, `tests/backend/`
  (trước đó báo 300 lỗi kiểu, đa số là dòng dài). Đã thêm `uvicorn` vào `requirements.txt` để chạy backend không cần docker.

## Bản 28/12/2026: làm xong TH-W1 đến TH-W6

- **Mọi người:** `git pull`, tải lại https://www.kaggle.com/datasets/tranminhtho/acne-track-models rồi chạy `python -m vision.install_models --from-dir models`.
  `grade_fusion_logreg.pkl` được thay bằng `grade_fusion_logreg.json`; có thể xóa file `.pkl` cũ. JSON của `predict()` không đổi khóa nào.
- **Phúc:** `scikit-learn` đã bỏ khỏi `backend/requirements.txt` vì khi chạy không còn cần. Dockerfile không phải sửa.
  Còn một mục e2e chưa đạt (25/26): ảnh 40 x 40 trả 503 thay vì 422, vì `backend/app.py` báo "chưa xác định điểm mốc mặt" trước khi xét `q["ok"]`.
- **Khang:** mức độ và số đếm đổi so với bản 27/12, nên đo lại KG8, KG10 bằng gói mới. [kg8_reference.json](ket-qua/kg8_reference.json) đã tính lại;
  số 9,29 / 0,863 / 0,914 trong `docs/khang/` ứng với bản đã nộp, nay lưu ở [kg8_reference_2212.json](ket-qua/kg8_reference_2212.json).
  `m12_theo_goc.md` và `bao-cao-nhap.md` của Khang nên trỏ sang file đó.
- Kết quả và giới hạn: [hoan-thanh-th-w.md](hoan-thanh-th-w.md).

## Nâng cấp M1/M2 (27/12/2026)

- **Mọi người:** khi Thọ báo đã cập nhật gói trọng số, tải lại rồi chạy `python -m vision.install_models --from-dir models`. JSON của `predict()` không đổi khóa nào.
- **Phúc:** đã thêm `vision/face_window.py` vào dòng COPY trong `backend/Dockerfile`; thiếu file này thì image không nạp được M1/M2.
  `Vision.warm_up` đã gọi `VisionService.warm_up()` từ `d3fb81f`. Backend từ chối ảnh trên 16 triệu điểm ảnh, kể cả một số ảnh ACNE04 (4912 x 3264);
  người dùng web không gặp vì giao diện đã thu ảnh về 2048 px.
- **Khang:** số M1/M2 trong `m12_theo_goc.md` và `nhan_moi_anh.md` là của bản cũ. Trước khi đo lại, xóa
  `runs/m12_theo_goc/predictions.jsonl` hoặc dùng `--out` thư mục mới, vì script đọc lại kết quả cũ. Ảnh nhỏ bị phóng hai lần: đã sửa ở bản 28/12.
- **Trả lời `docs/ban-giao-mo-hinh.md`:** train M2 với ảnh điện thoại giả lập đã xong. Tách đốm thâm khỏi số đếm dùng phân mức, hiệu chỉnh ngoài mẫu và thay pickle bằng JSON
  đã xong ở bản 28/12.
- Chi tiết: [nang-cap-truoc-ban-ket.md](nang-cap-truoc-ban-ket.md).

## Đổi sang M3 EfficientNet-B3 của Khang (23/12/2026)

Từ 26/12/2026 bản dùng thật là M3 kết hợp DINOv2 + CLIP (`models/m3_ket_hop/`); EfficientNet-B3 là bản dự phòng. Các kết quả dưới đây chưa chạy lại với bản kết hợp.

- **Lỗi:** Khang train lại M3 ngày 22/12 (EfficientNet-B3, ảnh 300px), nhưng `models/m3.onnx` và gói Kaggle `acne-track-models` vẫn là bản cũ
  (DINOv2, 224px). Code mới từ chối file cũ nên backend chuyển M3 sang bản giả. Lệnh `install_models --from-dir` còn chép bản cũ đè lên bản
  trong repo.
- **Sửa:** `--from-dir` luôn lấy `vision/m3/weights/m3.onnx` trong repo; `--m3` từ chối file sai cỡ ảnh trước khi ghi; `install_models` cảnh báo
  khi `models/m3.onnx` khác bản trong repo.
- **Máy đã cài bản cũ:** `git pull`, rồi `python -m vision.install_models --m3 vision/m3/weights/m3.onnx`.
- **Chạy lại cả sản phẩm:** 22/22 với EfficientNet-B3 ([th12_e2e_m3moi.json](ket-qua/th12_e2e_m3moi.json)), chạy bằng `uvicorn`, không bật model đọc chữ.
  Các kết quả docker ở dưới đo ngày 22/12, chưa chạy lại với EfficientNet-B3.

## Đã chạy được

- Gộp `{**VisionService().predict(anh), **M3Service().predict(anh)}` ra đủ 7 trường hợp đồng, không trường nào bị ghi đè.
- Đưa `lesions` của hai lần chụp kèm ảnh vào `/tracking/compare` qua HTTP: trả 200, số đếm khớp với M1.
- Cùng một ảnh gửi hai lần: `on_dinh`, 0 tổn thương mới, 0 đã lành.

## Cho Khang: chạy KG8 không cần backend

`realset.evaluate predict` chỉ lấy được M1, M2 qua API của Phúc. Khi chưa có backend, dùng:

```bash
python -m vision.predict_folder        # data/realset/images -> data/realset/predictions.jsonl
python -m realset.evaluate score       # mốc mặc định đã trỏ đúng file
python -m realset.track_visits         # KG10: so các lần chụp của cùng một người
```

Cần gói trọng số của Thọ trong `models/`; `vision/m3/weights/m3.onnx` của Khang đã có sẵn trong repo (từ 22/12/2026). Trên CPU mất khoảng 2 giây mỗi ảnh.

- **Đã diễn tập trên 292 ảnh test ACNE04** (28/12/2026): QWK 0,897, độ phủ 0,901. Hơi khác số đo theo đường máy chủ (0,904 và 0,911) vì
  `predict_folder` đọc thẳng ảnh gốc, còn máy chủ đổi cỡ ảnh trước. Mức độ giống nhau ở 287/292 ảnh; số đếm lệch nhiều nhất ở ảnh rất nhỏ (cạnh dài dưới 600 px).
- **Dùng mốc [kg8_reference.json](ket-qua/kg8_reference.json), không dùng `m12_test_metrics.json`.** KG8 cộng `counts_by_type`, không gồm đốm thâm,
  nên MAE mốc là **8,34** (bản đã nộp: 9,29, lưu ở [kg8_reference_2212.json](ket-qua/kg8_reference_2212.json)). `m12_test_metrics.json` có gồm đốm thâm, không so trực tiếp được.
- MAE còn phụ thuộc số mụn mỗi ảnh. Ảnh điện thoại ít mụn hơn sẽ có MAE nhỏ hơn mà không có nghĩa là M1 tốt hơn; nên ghi kèm số tổn thương trung bình.
- **M3 dự phòng (EfficientNet-B3) trên ACNE04:** 285/292 ảnh (98%) có lớp cao nhất là mụn trứng cá; tập conformal chứa mụn trứng cá ở 99,3% ảnh. Chưa đo M3 kết hợp (dùng thật) trên bộ này.

## Module theo dõi sau khi Khang sửa

Khi MediaPipe không thấy mặt, bản cũ so thẳng toạ độ pixel nên ảnh khác kích thước gần như không ghép được. Khang đã sửa ở `e18e4e3`.
Đo lại bằng hai lần chụp giả lập của cùng một khuôn mặt, 292 ảnh test ([revisit_after_fix.json](ket-qua/revisit_after_fix.json)):

| Ảnh lần hai nhỏ hơn 10% | Trước | Sau |
|---|---|---|
| Tổn thương còn giữ | 3.823 / 5.555 | 4.541 / 5.555 |
| Báo nhầm "xấu đi" | 45 / 292 | 39 / 292 |

Còn lại, cần cả nhóm chốt: luật "1 nốt/nang mới là xấu đi" rất nhạy với lỗi phân loại. Tính cả nhóm ảnh sáng hơn 10%, vẫn có 59/584 lượt (10,1%)
báo nhầm. Có thể đòi `type_score` cao hơn hoặc ít nhất 2 nốt mới, nhưng nới luật cũng có thể bỏ sót ca nặng.

## Cho Phúc

- Tạo `VisionService()` và `M3Service()` một lần lúc khởi động, không tạo lại mỗi yêu cầu.
- `ValueError` từ `predict()` nghĩa là ảnh không đọc được hoặc quá nhỏ: trả HTTP 400 kèm nội dung lỗi.
- Lưu ảnh gốc cùng `lesions`, vì `/tracking/compare` cần cả ảnh lẫn hộp theo đúng kích thước ảnh đó.
- Nếu `warnings` của `/tracking/compare` báo không căn chỉnh được, nhắc người dùng chụp lại đủ khuôn mặt.

## Cho Khoa: nhánh `khoa/dialogue`

- **Ghép được.** 117/117 ảnh val đi từ ảnh qua M1, M2, M3 rồi `/dialogue/step` đến câu trả lời cuối, không lỗi khóa nào
  ([dialogue_check.json](ket-qua/dialogue_check.json)). Câu trả lời của người dùng là giả lập.
- **Cờ đỏ dễ bật nhầm.** Luật `nodule >= 1` và `dau = co` dừng hội thoại ngay. Bộ đếm nốt/nang còn báo nhầm: trong 58 ảnh val có nhãn mà không
  có nốt, 17 ảnh (29%) bị đếm ít nhất một nốt. Người có mụn nhẹ và trả lời "có đau" có thể bị báo cờ đỏ. Đề xuất: không dừng chỉ vì số đếm
  từ ảnh, mà hỏi lại "có nốt lớn sưng đau không". Cần cả nhóm chốt, vì nới luật cũng có thể bỏ sót ca nặng.
- **Merge vào `main` đang xung đột** ở `.gitignore` (giữ cả hai phần) và `dialogue/README.md` (lấy bản của nhánh). Giữ dòng
  `!vision/m3/weights/` ở sau `models/`.
- **Trên Windows** cần `PYTHONUTF8=1`, nếu không 7 test hỏng vì `read_text()` thiếu `encoding="utf-8"` (`finetune/make_data.py` dòng 37 và 231,
  `tests/test_kiemthu.py`). Khi có biến này: 133 qua, 1 lỗi là `test_answerable_questions_pass_the_gate` ("bị rosacea cần tránh gì"). Máy thử
  không có model e5 nên có thể do chỉ chạy BM25; nhờ Khoa xem lại.
- `acne_type_probs` có thể thiếu lớp bị gộp khi train (`mun_corticoid`). Hội thoại đã tự tách lại, không cần sửa.

## Chạy bằng docker compose (22/12/2026)

Build `app` từ `main` `897b6da`, mount `./models` chứa đủ trọng số. Chạy `python -m vision.e2e_backend` vào cổng 8000.

- **Cấu hình gốc hỏng ở ảnh mụn nặng.** 5 ảnh ACNE04 đầu trả 200, ảnh mức nặng trả 500 và server ngắt kết nối. Nhiều hộp ứng viên làm
  ultralytics `import torchvision`, torch gọi `getpass.getuser()`, nhưng container chạy `user: "${UID:-1000}:${GID:-1000}"`
  (`docker-compose.yml`) mà image `python:3.12-slim` không có uid 1000: `KeyError: 'getpwuid(): uid not found: 1000'`. Chạy trên Windows không
  gặp vì có sẵn `USERNAME`.
- **Có bản vá tạm thì 22/22 đạt** ([th12_e2e_docker.json](ket-qua/th12_e2e_docker.json)): thêm
  `-f docs/tho/compose.uidfix.yml`, đặt `USER=app`, `TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor`, `MPLCONFIGDIR=/tmp/mpl`. Kết quả 8 ảnh
  ACNE04 giống bản chạy trực tiếp (mức đúng nằm trong tập 8/8, đúng hẳn 7/8). Ảnh chậm nhất 7,85 s (trực tiếp 3,15 s); ảnh mặt 99 KB khoảng 0,33 s.
- **Image sạch.** Sau khi thêm vào `.dockerignore` (`data/processed/`, `**/*.onnx`, `**/*.pt`, `**/*.pth`, `**/*.gguf`, `**/*.pdf`), image còn
  825 MB nội dung; không còn ảnh ACNE04, trọng số hay PDF trong `/app`. Trước đó image 13,8 GB vì `COPY . .` chép cả 4,5 GB ảnh ACNE04.
- **e5 bị che.** `backend/Dockerfile` `ADD` e5 vào `/models/e5`, nhưng compose mount `./models:/models:ro` đè lên, nên `dialogue/rag.py`
  không thấy `model.onnx` và chỉ dùng BM25, không báo gì trong log. Sửa: `ADD` vào `/opt/e5` kèm `ENV E5_DIR=/opt/e5`.
- `/api/health` mất khoảng 8 s khi không bật `reader`, vì `dialogue/llm.py` chờ `http://reader:8080/health`.

### Cho Phúc

- Thêm vào `backend/Dockerfile`: `ENV USER=app TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor MPLCONFIGDIR=/tmp/mpl` (hoặc tạo user uid 1000).
  Dockerfile hiện đã có người dùng UID 1000. Tệp vá tạm `docs/tho/compose.uidfix.yml` đã được bỏ. Số liệu ở trên thuộc lần chạy lịch sử.
- Chuyển e5 ra ngoài `/models` như trên.

### Có model đọc chữ của Khoa (dataset `phannhatdangkhoa/acne-reader-qwen3-4b-model`)

- Bật cả `reader` và `app`: health `reader: "that"`, e2e vẫn **22/22** ([th12_e2e_docker_reader.json](ket-qua/th12_e2e_docker_reader.json)).
  Luồng e2e chỉ bấm nút nên không đi qua model.
- Gõ chữ tự do vào `/dialogue/read` ([th12_reader_docker.json](ket-qua/th12_reader_docker.json)): 3/3 câu trả `source: "model"`, mất 7,9 s
  (câu đầu, model vừa nạp), 1,2 s, 0,8 s. Đọc đúng "hơi đau, có mủ" → `dau=co`, `co_mu=co`; "xài kem trộn 3 tháng" → `kem_tron=co`;
  "không đau lắm" → `dau=khong`. Câu đầu có nhắc "cằm, quai hàm" và "thức khuya" nhưng model không lấy ra thông tin nào.
- Lệnh `kaggle datasets download ... --unzip` báo 404 với dataset mới tạo (Kaggle chưa dựng xong zip). Tải từng file bằng `-f` thì được.
