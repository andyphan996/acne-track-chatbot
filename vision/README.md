# vision/ – Thị giác

| Phần | Phụ trách | File |
|---|---|---|
| M1 – phát hiện, đếm tổn thương (YOLO11s, cắt ô 640×640) | Thọ | `train_m1.py`, `eval_m1.py`, `m1_infer.py`, `tiling.py` |
| Loại tổn thương (ConvNeXt-T trên ô quanh từng tổn thương) | Thọ | `train_types.py`, `lesion_types.py` |
| M2 – phân độ 4 mức Hayashi (ConvNeXt-T) | Thọ | `train_m2.py` |
| Kết hợp Hayashi + M2 (Logistic Regression) | Thọ | `fuse_grade.py` |
| Conformal mức độ (tập liền nhau, 90%) | Thọ | `conformal.py` |
| Đóng gói: ONNX + `predict(image)` | Thọ | `export_onnx.py`, `service.py` |
| Tăng cường mô phỏng ảnh điện thoại (dùng chung) | Thọ | `augment.py` |
| M3 – phân loại loại mụn | Khang | `m3/` |

Tham số train nằm trong [config.yaml](config.yaml).

## Cài đặt

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt --index-strategy unsafe-best-match
```

Hoặc dùng `pip install -r requirements.txt` trong môi trường Python 3.12.

## Chạy theo thứ tự (từ thư mục gốc repo)

```powershell
python -m data.download_acne04     # tải ACNE04 (~1,13 GB) + nhãn Acne04-v2 vào data/raw/
python -m data.prepare_acne04      # giải nén ảnh, chia train/val/test, dựng bộ YOLO cắt ô
python -m data.check_acne04        # tự kiểm thử dữ liệu (TH2)
python -m data.prepare_acne6      # gộp dữ liệu loại tổn thương (2 zip Roboflow tự tải vào data/raw/roboflow/)
python -m vision.augment --n 10    # xem thử tăng cường (TH3)
python -m vision.train_m1          # train M1 -> models/m1_lesion_yolo11s.pt
python -m vision.eval_m1           # mAP, chọn conf + NMS trên val, MAE số đếm, Hayashi -> runs/m1_eval.json
python -m vision.train_types --detector              # TH4, YOLO 5 lớp chỉ dùng để đánh giá
python -m vision.train_types --sources hf scu        # loại tổn thương (det6 hỏng nhãn, không dùng)
python -m vision.train_types --deploy                # chọn theo val, chép sang models/
python -m vision.train_m2          # train M2 + conformal -> runs/m2/m2_eval.json
python -m vision.train_m2 --fold 0 # chạy lần lượt 0 đến 4: 5 mô hình phụ để dự đoán chéo tập train
python -m vision.m2_service_probs  # xác suất M2 theo đúng đường dịch vụ (cắt khung quanh mặt), train là dự đoán chéo
python -m vision.eval_revisit      # hai lần chụp cùng mặt: chọn ngưỡng nốt/nang trên val
python -m vision.service_counts    # số tổn thương đang hoạt động (bỏ đốm thâm) theo đúng đường dịch vụ
python -m vision.fuse_grade        # (chạy sau các lệnh trên) fit trên train, hiệu chỉnh trên val, báo số trên test -> runs/grade_fusion_eval.json
python -m vision.export_onnx       # xuất ONNX, kiểm tra khớp PyTorch -> runs/onnx_parity.json
python -m vision.benchmark --n 20  # đo thời gian predict
python -m vision.service anh.jpg   # chạy predict(image) trên một ảnh, in JSON
python -m vision.predict_folder    # M1 + M2 + M3 cho cả thư mục ảnh (KG8), không cần backend
python -m vision.e2e_backend --url http://127.0.0.1:8000  # TH12: thử cả sản phẩm qua backend đang chạy
pytest -q
```

## Dùng trong backend

```python
from vision.service import VisionService

svc = VisionService()  # đọc models/ (ưu tiên ONNX)
svc.predict(
    "anh.jpg"
)  # dict: lesions, counts_by_type, counts_by_region, severity, severity_set, ...
```

Trọng số không nằm trong git (nặng, và ACNE04 chỉ dùng cho học thuật). Cần thư mục `models/` gồm
`m1_lesion_yolo11s.onnx` (hoặc `.pt`), `m1_postprocess.json`, `m1_hayashi.json`, `m2_grade_convnext_t.onnx`
(hoặc `.pth`), `lesion_type_convnext_t.onnx` (hoặc `.pth`), `m2_conformal.json`, `grade_fusion_logreg.json`, `grade_fusion_conformal.json`, và
`face_landmarker.task` (`python -m tracking.download_models`). Tải ở https://www.kaggle.com/datasets/tranminhtho/acne-track-models, hoặc tự chạy lại các lệnh ở trên.
Kết quả và cách đọc: [docs/tho/](../docs/tho/README.md).

## Chia dữ liệu

- Tập test là **fold 0 của bài báo ACNE04**, gồm 292 ảnh, để kết quả so sánh được với các bài báo khác.
- Tập val là 10% tập train, chia phân tầng theo mức độ. Tập này dùng để chọn ngưỡng, hiệu chỉnh ngưỡng Hayashi và conformal. Logistic Regression fit trên tập train, bằng dự đoán chéo của M2.
- M1 dùng nhãn **Acne04-v2** (1.204 ảnh, nhãn hình tròn đổi thành hộp). Ảnh không có trong v2 bị loại khỏi M1, M2 dùng 1.442 ảnh (1.457 trừ 15 ảnh trùng).

## Giới hạn hiện tại

- `prefer_onnx` đặt thứ tự ưu tiên cho từng mô hình. Nếu chỉ có một định dạng, service dùng định dạng đó. Thiếu cả hai định dạng của M1 hoặc M2 sẽ gây `FileNotFoundError` khi khởi tạo.
- Loại tổn thương yếu nhất ở nốt/nang (rất ít mẫu). Thiếu trọng số `lesion_type_*` thì `type` trả về `lesion` và `counts_by_type` chỉ có khóa `lesion`. Cần trọng số này để tách đốm thâm và trả đủ bốn loại.
- Các giới hạn khác: [báo cáo, mục 8](../docs/tho/bao-cao-nhap.md).
- ACNE04 chỉ dùng cho học thuật.
