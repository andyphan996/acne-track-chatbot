# Phần của Khang – M3, module theo dõi, bộ test thực tế

Báo cáo (KG9): [bao-cao-nhap.md](bao-cao-nhap.md) · Kết quả train: [ket-qua/](ket-qua/) · Chạy trên Kaggle: [chay-tren-kaggle.md](chay-tren-kaggle.md) · Phiếu đồng ý (KG5): [phieu-dong-y.md](phieu-dong-y.md)

## Trạng thái từng việc

| Việc | Trạng thái | Ở đâu |
|---|---|---|
| KG1 – Dữ liệu 9 loại mụn | Xong, đã lọc lại (22/12): 1.712 ảnh vùng mặt, duyệt tay toàn bộ, ảnh gần trùng cùng một split (DermNet, Fitzpatrick17k, SCIN; chưa dùng Roboflow vì cần API key). **Viêm nang lông 26, mụn thịt 44, mụn kê 49 ảnh: dưới 50, cần nhóm quyết định gộp** | `vision/m3/data/`, `data/m3/` (gồm `review.csv`), [ket-qua/kg1_stats.md](ket-qua/kg1_stats.md) |
| KG2 – Train M3 (2 cách) | Xong, train lại trên Kaggle GPU với dữ liệu đã lọc; fine-tune dùng augmentation TH3 của Thọ | `vision/m3/`, [ket-qua/](ket-qua/) |
| KG3 – Conformal | Xong, độ phủ ≈ 90% | `vision/m3/conformal.py` |
| KG4 – Đóng gói M3 | Xong: ONNX (khớp PyTorch) + `M3Service.predict` trả đúng JSON đã chốt | `vision/m3/weights/`, `vision/m3/service.py` |
| KG5 – Bộ test ảnh điện thoại | Có công cụ (ẩn danh, kiểm tra phiếu đồng ý, mẫu nhãn, độ đồng thuận); **chưa thu ảnh** | `realset/`, `docs/khang/phieu-dong-y*` |
| KG6 – Căn chỉnh, chia vùng | Xong, đã đo thêm trên 117 ảnh val ACNE04 | `tracking/`, [ket-qua/kg6_alignment.md](ket-qua/kg6_alignment.md), [ket-qua/kg6_acne04_val.md](ket-qua/kg6_acne04_val.md) |
| Chụp ba góc (chính diện, má trái, má phải) | Xong phần ứng dụng; đã đo M1, M2, M3 theo góc; **chưa thử trên người thật, chưa có số đo M1/M2 cho ảnh chính diện** | `tracking/pose.py`, `backend/views.py`, [ket-qua/m12_theo_goc.md](ket-qua/m12_theo_goc.md), [ket-qua/m3_theo_goc.md](ket-qua/m3_theo_goc.md) |
| Nhận mọi ảnh da mặt | Xong: nhận 284/292 ảnh test ACNE04 (trước 137), tự nhận ảnh không phải da; **chưa thử trên ảnh điện thoại thật** | `backend/quality.py`, [ket-qua/nhan_moi_anh.md](ket-qua/nhan_moi_anh.md) |
| KG7 – So sánh diễn tiến | Xong, đánh giá trên box thật ACNE04-v2; đã ghép với M1 thật (TH12 của Thọ) | `tracking/`, [ket-qua/kg7_acne04v2.md](ket-qua/kg7_acne04v2.md) |
| KG8 – Đánh giá trên ảnh thật | Sẵn sàng: đã ghép M1/M2 của Thọ, diễn tập đủ chuỗi; **chỉ còn chờ ảnh KG5** | `vision/predict_folder.py`, `realset/evaluate.py` |
| KG9 – Báo cáo | Có số liệu thật cho dữ liệu, M3, module theo dõi | [bao-cao-nhap.md](bao-cao-nhap.md) |
| KG10 – Kiểm thử luồng theo dõi | Có lệnh chạy; **chờ chụp ảnh nhiều ngày trên người thật** | `realset/track_visits.py` |

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-khang.txt
python -m tracking.download_models   # mô hình MediaPipe (~4 MB) cho căn chỉnh ảnh và lọc mặt
python -m pytest                     # toàn bộ test, ~2–3 phút trên CPU
```

## Dùng mô hình M3 đã train

**Từ 27/12/2026 ưu tiên M3 trộn: DINOv2 + CLIP và DINOv2 tinh chỉnh** (test: đúng 0,847, macro-F1 0,818; [ket-qua/m3_tinh_chinh.md](ket-qua/m3_tinh_chinh.md)), đặt ở `models/m3_ket_hop/`, 281 MB nên không có trên GitHub: chép từ Khang, hoặc tạo lại theo cuối file kết quả đó. Không có thư mục này thì tự dùng bản dự phòng dưới đây.

Bản dự phòng có sẵn trong repo: **EfficientNet-B3 fine-tune**, macro-F1 trên test 0,629, độ phủ conformal 0,903 ([ket-qua/m3_efficientnet-b3.md](ket-qua/m3_efficientnet-b3.md)).
`vision/m3/weights/` có sẵn `m3.onnx` (43 MB), `m3_meta.json` và `conformal.json`, dùng được ngay không cần tạo lại.

Phương án dự phòng **DINOv2-base + Logistic Regression** (test 0,742, tốt hơn trên test nhưng thua sát trên val; xem báo cáo mục 2.4) nằm ở `vision/m3/weights/dinov2-base/`. Muốn dùng thì tạo ONNX (~350 MB) rồi trỏ `M3Service` vào đó:

```bash
python -m vision.m3.export_onnx        # tải DINOv2-base, ghép head.npz -> vision/m3/weights/dinov2-base/m3.onnx
```

```python
from vision.m3.service import M3Service
svc = M3Service()                       # đọc vision/m3/weights/m3.onnx (hoặc M3Service("vision/m3/weights/dinov2-base/m3.onnx"))
svc.predict("anh.jpg")                  # {"acne_type_probs": {...}, "acne_type_set": [...]}
```

Backend chỉ cần `onnxruntime`, `Pillow`, `numpy`, không cần PyTorch. M3 không có lớp "da bình thường": chỉ gọi khi M1 phát hiện có tổn thương.

## KG8 khi đã có ảnh điện thoại (không cần backend)

1. Giải nén gói trọng số của Thọ (`tho-models.zip`) vào `models/` ở gốc repo. Gói này chỉ dùng nội bộ, **không đưa lên GitHub**.
2. `vision/m3/weights/m3.onnx` đã có sẵn trong repo.
3. Ảnh đã ẩn danh vào `data/realset/images/`, nhãn vào `data/realset/labels.csv` (theo `realset/labels_template.csv`).
4. Chạy:

```bash
python -m vision.predict_folder          # M1 + M2 + M3 -> data/realset/predictions.jsonl (~2–10 giây/ảnh trên CPU)
python -m realset.evaluate score         # so với mốc TH10 (docs/tho/ket-qua/kg8_reference.json) và M3 (ket-qua/metrics_finetune.json)
```

Nhãn, dự đoán và báo cáo theo từng ảnh trong `data/realset/` đều bị `.gitignore` chặn (dữ liệu về da của người tham gia). Chỉ chép số tổng hợp vào báo cáo.
Khi so MAE số đếm, ghi kèm số tổn thương trung bình mỗi ảnh: ảnh ít mụn hơn ACNE04 sẽ có MAE nhỏ hơn mà không có nghĩa M1 tốt hơn.

## KG10 khi đã có ảnh nhiều lần chụp

1. `python -m realset.anonymize`: ảnh cũ giữ nguyên mã, ảnh mới nhận số tiếp theo. Đừng đổi tên hay dời ảnh cũ trong `raw/`.
2. Ghi các ảnh **chính diện** vào `data/realset/private/visits.csv` với 3 cột `image_id,date,on_treatment` (tra mã ảnh ở `private/mapping.csv`).
3. Chạy:

```bash
python -m vision.predict_folder
python -m realset.track_visits           # -> data/realset/visits_report.md
```

Mỗi lần chụp được so với lần đầu của chính người đó. Nên có vài cặp chụp lại **cùng ngày**: da không đổi nên mọi trạng thái khác `on_dinh` là báo nhầm.

## Train lại (trên Kaggle, không dùng máy cá nhân)

Xem [chay-tren-kaggle.md](chay-tren-kaggle.md). Tóm tắt: `python -m kagglerun.build_notebook` → `kaggle kernels push -p kaggle_kernel` → chờ chạy xong → `kaggle kernels output ...` lấy `outputs.zip`.

## Cấu trúc

| Thư mục / file | Việc | Nội dung |
|---|---|---|
| `vision/m3/classes.py` | KG1 | 9 lớp, ánh xạ nhãn từ Fitzpatrick17k, DermNet, SCIN, Roboflow; gộp lớp |
| `vision/m3/data/sources.py` | KG1 | tải / quét từng nguồn → `data/m3/manifests/*.csv` |
| `vision/m3/data/build_dataset.py` | KG1 | lọc theo tên file, MediaPipe, CLIP + SigLIP, quyết định duyệt tay (`data/m3/review.csv`); loại trùng bằng perceptual hash; gom ảnh gần trùng (hash, embedding CLIP) vào cùng split; thống kê |
| `vision/m3/data/check_dataset.py` | KG1 | tự kiểm thử: rò rỉ giữa split (Hamming ≤ 12), trùng khác nhãn, ảnh ghép 20 ảnh/lớp hoặc toàn bộ ảnh đánh số để duyệt tay |
| `vision/m3/features.py` + `train_head.py` | KG2 cách 1 | DINOv2 / CLIP đóng băng + Logistic Regression / MLP, chọn bằng CV trên train |
| `vision/m3/train_finetune.py` | KG2 cách 2 | EfficientNet-B3 + focal loss + lấy mẫu cân bằng + augmentation TH3 của Thọ |
| `vision/m3/conformal.py` | KG3 | split conformal LAC / APS, đánh giá độ phủ qua nhiều lần chia lại |
| `vision/m3/export_onnx.py`, `service.py` | KG4 | xuất ONNX (kiểm tra khớp PyTorch), `M3Service.predict(image)` |
| `tracking/` | KG6, KG7 | điểm mốc → căn chỉnh → 5 vùng → Hungarian → mức đỏ a* → luật 4 trạng thái; API `/tracking/compare`; `eval_simulated.py` đánh giá trên box ACNE04-v2 |
| `realset/` | KG5, KG8 | ẩn danh ảnh, kiểm tra phiếu đồng ý, mẫu nhãn, độ đồng thuận, đánh giá trên ảnh thật |
| `kagglerun/` | – | đóng gói code thành notebook Kaggle và chạy toàn bộ các bước trên GPU |

## Hợp đồng JSON

**M3** (`M3Service.predict`, Phúc ghép vào `/vision/predict`):
```json
{"acne_type_probs": {"mun_trung_ca": 0.46, "rosacea": 0.38, "viem_nang_long": 0.11, "khac": 0.05},
 "acne_type_set": ["mun_trung_ca", "rosacea"]}
```
Chỉ chứa 7 lớp có ảnh để train. `mun_nam` (mụn nấm) và `mun_corticoid` không có ảnh công khai nên được gộp vào `mun_trung_ca` ở tầng ảnh; module hội thoại của Khoa tách lại bằng câu hỏi (ngứa, nốt đều nhau, tiền sử bôi kem có corticoid).

**Theo dõi** – `POST /tracking/compare`, multipart: `payload` (JSON) + `base_image`, `new_image` (không bắt buộc):
```json
// payload
{"base_lesions": [{"box": [120, 210, 136, 226], "type": "papule"}],
 "new_lesions":  [{"box": [118, 214, 133, 229], "type": "papule"}],
 "days_between": 14, "on_treatment": true}
// trả về
{"status": "cai_thien", "delta_total": -0.52, "new": 2, "healed": 18, "redness_change": -0.24,
 "by_region": {"tran": {"base": 9, "new": 4, "delta": -5, "new_lesions": 0, "healed": 5}, "...": {}},
 "persisted": 12, "base_count": 30, "new_count": 14, "area_change": -0.48,
 "aligned": true, "reasons": ["điểm tổn thương giảm -52%"], "warnings": []}
```
`days_between`, `on_treatment` và các trường từ `persisted` trở đi là **bổ sung** so với bản gợi ý ở mục 3.1 – cần nhóm xác nhận.
Gắn vào backend: `from tracking.api import router; app.include_router(router)`.
