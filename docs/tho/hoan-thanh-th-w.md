# Thọ: kết quả TH-W1 đến TH-W6 (28/12/2026)

Trả lời Phần A của [yeu-cau-bo-sung-nhom-model.md](../yeu-cau-bo-sung-nhom-model.md). File kết quả nằm trong [ket-qua/th-w/](ket-qua/th-w/).
Khóa JSON của `predict()` không đổi, Web không phải sửa gì.

**Phải tải lại trọng số.** Gói mới: https://www.kaggle.com/datasets/tranminhtho/acne-track-models (đang mở công khai).

```powershell
.venv\Scripts\kaggle datasets download tranminhtho/acne-track-models -p models --unzip --force
.venv\Scripts\python -m vision.install_models --from-dir models
```

Bốn file đổi: `grade_fusion_logreg.json` (thay file `.pkl` cũ), `grade_fusion_conformal.json`, `m1_hayashi.json`, `m2_conformal.json`.
Ba mô hình lớn (M1, M2, loại tổn thương) không train lại. Dùng gói cũ với code mới thì `ACNE_MODE=real` từ chối chạy.

| Mã | Kết quả |
|---|---|
| TH-W1 | Gói mới đã lên Kaggle, `SHA256SUMS.txt` khớp `vision/config.yaml` |
| TH-W2 | Mức độ chỉ tính tổn thương đang hoạt động, đúng bằng tổng `counts_by_type`. Ảnh chỉ có vết thâm không bao giờ ra Nặng hay Rất nặng. Có unit test |
| TH-W3 | Ảnh gốc 400 px dừng ở 1280 px (trước: 2048). Số ô phải chạy giảm từ 15,4 xuống 6,9, thời gian từ 1,79 xuống 1,05 giây |
| TH-W4 | Bỏ `pickle` và `scikit-learn` khi chạy. Bản JSON cho xác suất trùng với scikit-learn (sai lệch đo được: 0) |
| TH-W5 | `install_models` kiểm tra đủ cặp file `m3_ket_hop`, file ONNX của M2 và thư viện `onnxruntime`; chọn M3 giống hệt backend |
| TH-W6 | Fit trên train bằng dự đoán chéo, không fit trên val nữa. Độ phủ mức Rất nặng trên test: 25/26 ảnh |

## Phân độ: trước và sau (292 ảnh test ACNE04)

| Chỉ số | Bản 27/12 | Bản này | Hiệu (khoảng 95%) |
|---|---|---|---|
| Đúng mức độ | 81,2% | **83,9%** | +2,7 điểm % (−0,3 đến +5,8) |
| QWK | 0,875 | **0,904** | **+0,029** (+0,005 đến +0,057) |
| Tập kết quả chứa đáp án đúng | 89,4% | **91,1%** | mục tiêu 90% |
| Số mức trung bình trong tập | 1,20 | 1,27 | rộng hơn một chút |
| Sai số đếm (nốt mỗi ảnh, gồm vết thâm) | 8,11 | 8,16 | do cách xử lý ảnh nhỏ |

Độ phủ từng mức. Số ảnh mức Nặng và Rất nặng ít nên khoảng tin cậy rộng.

| Mức | Số ảnh | Bản đã nộp | Bản 27/12 | Bản này (khoảng 95%) | Số mức trong tập |
|---|---|---|---|---|---|
| Nhẹ | 103 | 93,2% | 91,3% | 87,4% (79,4 đến 93,1) | 1,19 |
| Trung bình | 127 | 92,9% | 92,1% | 95,3% (90,0 đến 98,2) | 1,24 |
| Nặng | 36 | 88,9% | 77,8% | 83,3% (67,2 đến 93,6) | 1,67 |
| Rất nặng | 26 | 80,8% | 84,6% | **96,2%** (80,4 đến 99,9) | 1,19 |

- QWK tăng rõ hơn mức dao động. Tỉ lệ đúng tăng nhưng khoảng 95% còn chứa 0, chưa thể nói chắc.
- Bản kết hợp nay cao hơn M2 đứng riêng (QWK 0,904 so với 0,891), hiệu này cũng chưa chắc chắn (−0,003 đến +0,029).
- **Điểm kém đi:** độ phủ mức Nhẹ giảm từ 91,3% xuống 87,4%. Mức Nặng vẫn dưới mục tiêu 90%.
- **Con số 96,2% của mức Rất nặng còn mong manh.** Ngưỡng của mức này chỉ dựa trên 10 ảnh val, nên một ảnh quyết định nó: bỏ ảnh đó ra
  thì độ phủ trên test còn 84,6%. Mức Nặng (15 ảnh val) cũng vậy: 83,3% còn 77,8%. [do_nhay.json](ket-qua/th-w/do_nhay.json)

Nguồn: [phan_do.json](ket-qua/th-w/phan_do.json), [so_cu_moi_test.json](ket-qua/th-w/so_cu_moi_test.json).

## TH-W6: tách tập fit và tập hiệu chỉnh

| Tập | Số ảnh | Dùng để |
|---|---|---|
| train | 1.033 | Fit bản kết hợp; chọn cách chia nhóm khi hiệu chỉnh |
| val | 117 | Hiệu chỉnh tập kết quả và ngưỡng Hayashi; chọn cách xử lý ảnh nhỏ (TH-W3) |
| test | 292 | Chỉ báo số |

1. **Dự đoán chéo 5 phần.** Train thêm 5 mô hình M2 cùng công thức `phone_far`, mỗi mô hình bỏ ra 1/5 tập train, rồi đoán đúng phần đó.
   Kiểm bằng số: mỗi mô hình đúng 74–85% trên phần chưa học và ít nhất 96% trên các phần đã học, nên không bị lẫn.
   [kiem_tra_du_doan_cheo.json](ket-qua/th-w/kiem_tra_du_doan_cheo.json)
2. **Hiệu chỉnh riêng từng mức.** Thử ba cách: một ngưỡng chung, hai ngưỡng, hoặc mỗi mức một ngưỡng. Giả lập 400 lần trên train với quy tắc viết trước:
   chỉ giữ cách mà cả bốn mức đều chứa đáp án đúng ở ít nhất 90% số ảnh (tính trung bình), rồi lấy cách trả về ít mức nhất.
   Chỉ cách mỗi mức một ngưỡng đạt.
3. **Sửa công thức lấy ngưỡng.** Bản cũ lấy lệch lên một bậc, nên tập kết quả rộng hơn cần thiết. `m2_conformal.json` đổi vì lý do này.
   File đó chỉ dùng khi thiếu bản kết hợp; độ phủ test của nó từ 93,5% còn 89,7%, số mức trung bình từ 1,25 còn 1,14. [m2_rieng.json](ket-qua/th-w/m2_rieng.json)

`phone_augment` cho M2 đã đồng bộ từ bản 27/12: M2 dùng chung `vision/augment.py` với M1.

## TH-W3: ảnh nhỏ

Ảnh val được thu còn 400, 600, 800 và 1024 px, nén JPEG, rồi đi đúng đường máy chủ (104 ảnh có nhãn đếm).

| | Trước (2048 px, ngưỡng 0,15) | Nay (1280 px, ngưỡng 0,13) |
|---|---|---|
| Sai số đếm trung bình 4 cỡ | 7,90 | 8,10 |
| F1 của hộp | 0,623 | 0,634 |
| Số ô phải chạy (trung bình 4 cỡ) | 15,4 | 6,8 |
| Thời gian, ảnh 400 px, ONNX trên CPU (12 ảnh) | 1,79 giây | 1,05 giây |

Vòng thử đầu chỉ hạ trần và giữ ngưỡng 0,15 thì không đạt (sai số 7,90 lên 8,60). Vòng hai chọn trần cùng ngưỡng riêng cho ảnh nhỏ, với quy tắc viết trước:
sai số trung bình tăng không quá 0,2 và F1 giảm không quá 0,01. Sai số đếm tăng nhẹ 0,2 nốt, nằm trong mức cho phép đó.
Ảnh có cạnh dài trên 1024 px giữ nguyên cách cũ. [anh_nho_val.json](ket-qua/th-w/anh_nho_val.json), [vòng 1](ket-qua/th-w/anh_nho_val_vong_1.json), [thời gian](ket-qua/th-w/anh_nho_thoi_gian.json)

## Kiểm tra

- Toàn bộ pytest: 504 qua, 2 bỏ qua vì máy không có model e5. ruff sạch.
- **Gói ONNX sẽ giao, chạy trên CPU với cả 292 ảnh test** qua cùng bước đổi cỡ ảnh của máy chủ: accuracy, QWK và độ phủ trùng số trong bảng trên.
  Số tổn thương giống bản GPU ở 282/292 ảnh, còn lại lệch 1. [goi_onnx_cpu_test.json](ket-qua/th-w/goi_onnx_cpu_test.json)
- **Web thật** (`ACNE_MODE=real`, M3 kết hợp của Khang): 25/26 mục. Mục chưa đạt nằm ở backend: ảnh 40 x 40 trả 503 thay vì 422. [web_e2e.json](ket-qua/th-w/web_e2e.json)
- Backend nạp mô hình và phân tích ảnh được khi máy không có `scikit-learn`.
- Hai lượt rà soát độc lập trước khi push. Các lỗi tìm thấy đã sửa, gồm công thức lấy ngưỡng và phần kiểm tra để không fit trên số liệu cũ.

## Còn giới hạn

- **Chia theo ảnh, không theo người.** ACNE04 không công bố mã người, nên có thể cùng một người nằm ở nhiều phần. Kết quả trên người lạ có thể thấp hơn.
- **Val từng dùng để chọn** ngưỡng của M1 và công thức train M2. Bản này không fit trên val nữa, nhưng con số đáng tin nhất về độ phủ vẫn là số đo trên test.
- **Cỡ ảnh đi kèm mức độ trong ACNE04.** Trên test, 21/26 ảnh Rất nặng có cạnh dài không quá 1024 px, các mức khác chỉ 22/266. Mô hình có thể dựa một phần
  vào độ nét của ảnh thay vì chỉ nhìn da. Cần ảnh điện thoại thật để biết ảnh hưởng đến đâu. [do_nhay.json](ket-qua/th-w/do_nhay.json)
- **M1 đếm trên chính ảnh nó đã học** khi fit bản kết hợp. Sai số trên train (6,83) gần bằng val (6,81), nhưng trên train M1 đếm dư trung bình 2,4 nốt mỗi ảnh
  (khoảng 9%), còn trên val và test gần như không lệch (−0,1 và +0,04 nốt).
- **Mụn bị gọi nhầm là vết thâm nay không được tính vào mức độ.** Trên val, 37,6% hộp mụn ACNE04 bị gọi nhầm như vậy ([số đo](ket-qua/nang-cap/dark_spot_eval.json)),
  nên số tổn thương đang hoạt động có thể bị đếm thiếu. Vì thế luật Hayashi đứng riêng yếu đi: QWK test 0,513 khi tính cả vết thâm, 0,451 khi bỏ
  ([m1_eval.json](ket-qua/th-w/m1_eval.json)). Luật này chỉ để đối chiếu; mức độ hiển thị lấy từ bản kết hợp.
- **Ảnh nhỏ và ảnh lớn dùng ngưỡng khác nhau**, nên không so số nốt giữa một ảnh dưới 1024 px và một ảnh lớn.
  Về cỡ ảnh, Web chỉ chặn so sánh khi cạnh ngắn dưới 480 px, nên ảnh 800 px và ảnh lớn vẫn được so với nhau.
- Chưa đo lại trên ảnh điện thoại thật (KG5).
- **Khang:** `vision/m3/conformal.py` cũng lấy ngưỡng lệch lên một bậc như bản cũ của Thọ. Độ phủ vẫn hợp lệ, tập kết quả chỉ rộng hơn một chút. Thọ không sửa file này.

## Chạy lại từ đầu

```powershell
0..4 | ForEach-Object { .venv\Scripts\python -m vision.train_m2 --fold $_ }   # khoảng 5 phút mỗi lần, RTX 5060 Laptop
.venv\Scripts\python -m vision.service_counts
.venv\Scripts\python -m vision.m2_service_probs
.venv\Scripts\python -m vision.train_m2 --rescore
.venv\Scripts\python -m vision.fuse_grade
```

Cần ảnh ACNE04 và ba file `m1_lesion_yolo11s.pt`, `lesion_type_convnext_t.pth`, `m2_grade_convnext_t.pth`. Gói Kaggle chỉ có bản ONNX: train lại theo
[vision/README.md](../../vision/README.md) hoặc xin Thọ. Chạy xong phải cập nhật `weights_sha256` trong `vision/config.yaml`, nếu không `ACNE_MODE=real` từ chối.

Quay về bản 27/12: code ở commit `d3fb81f`, trọng số ở phiên bản 3 của dataset Kaggle.
