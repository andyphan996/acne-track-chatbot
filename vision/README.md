# vision/ – Thị giác

| Phần | Phụ trách | File |
|---|---|---|
| M1 – phát hiện, đếm tổn thương (YOLO11s, cắt ô 640×640) | Thọ | `train_m1.py`, `eval_m1.py`, `m1_infer.py`, `tiling.py` |
| M2 – phân độ 4 mức Hayashi (ConvNeXt-T) | Thọ | `train_m2.py` |
| Kết hợp Hayashi + M2 (Logistic Regression) | Thọ | `fuse_grade.py` |
| Conformal mức độ (tập liền nhau, 90%) | Thọ | `conformal.py` |
| Đóng gói: ONNX + `predict(image)` | Thọ | `export_onnx.py`, `service.py` |
| Tăng cường mô phỏng ảnh điện thoại (dùng chung) | Thọ | `augment.py` |
| M3 – phân loại loại mụn | Khang | – |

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
python -m vision.augment --n 10    # xem thử tăng cường (TH3)
python -m vision.train_m1          # train M1 -> models/m1_lesion_yolo11s.pt
python -m vision.eval_m1           # mAP, MAE số đếm, luật Hayashi -> runs/m1_eval.json
python -m vision.train_m2          # train M2 + conformal -> runs/m2/m2_eval.json
python -m vision.fuse_grade        # so sánh Hayashi / M2 / kết hợp -> runs/grade_fusion_eval.json
python -m vision.export_onnx       # xuất ONNX, kiểm tra khớp PyTorch -> runs/onnx_parity.json
python -m vision.service anh.jpg   # chạy predict(image) trên một ảnh, in JSON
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
(hoặc `.pth`), `m2_conformal.json`, `grade_fusion_logreg.pkl`, `grade_fusion_conformal.json`, và
`face_landmarker.task` (`python -m tracking.download_models`). Xin Thọ bản nén, hoặc tự chạy lại các lệnh ở trên.
Kết quả và cách đọc: [docs/tho/](../docs/tho/README.md).

## Chia dữ liệu

- Tập test là **fold 0 của bài báo ACNE04**, gồm 292 ảnh, để kết quả so sánh được với các bài báo khác.
- Tập val là 10% tập train, chia phân tầng theo mức độ. Tập này dùng để chọn epoch, hiệu chỉnh ngưỡng Hayashi và conformal, và fit Logistic Regression.
- M1 dùng nhãn **Acne04-v2** (1.204 ảnh, nhãn hình tròn đổi thành hộp). Ảnh không có trong v2 bị loại khỏi M1, M2 vẫn dùng đủ 1.457 ảnh.

## Giới hạn hiện tại

- 15 ảnh trùng nhau (cùng md5) giữa các tập của split gốc ACNE04 đã bị loại khỏi train/val, giữ ở test.
- ACNE04 và Acne04-v2 chỉ có **một lớp "tổn thương"**. Để đếm theo loại (nhân mụn, sẩn, mụn mủ, nốt/nang) cần các bộ Roboflow 6 lớp hoặc AcneSCU bản Roboflow. Các bộ này phải đăng nhập Roboflow mới tải được, nên chưa có ở đây.
- ACNE04 chỉ dùng cho học thuật.
