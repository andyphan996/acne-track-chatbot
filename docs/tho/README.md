# Phần của Thọ – M1 phát hiện tổn thương, M2 phân độ, đóng gói

Báo cáo (TH11): [bao-cao-nhap.md](bao-cao-nhap.md) · Kết quả gốc: [ket-qua/](ket-qua/) · Cách chạy: [vision/README.md](../../vision/README.md)

## Trạng thái từng việc

| Việc | Trạng thái | Ở đâu |
|---|---|---|
| TH1 – Môi trường, repo chung | Xong: `requirements.txt` gộp cả thư viện của Khang và backend; thư mục `backend/`, `dialogue/`, `frontend/` | `requirements.txt`, README gốc |
| TH2 – Dữ liệu ACNE04 | Xong: 1.457 ảnh, nhãn Acne04-v2 → YOLO; phát hiện và loại 15 ảnh rò giữa train/test của split gốc. **Chưa** có Roboflow/AcneSCU (cần đăng nhập) | `data/*_acne04.py` |
| TH3 – Augmentation điện thoại | Xong, đã xem bằng mắt; dùng chung cho M3 | `vision/augment.py` |
| TH4 – Train M1 | Xong: YOLO11s ô 640, mAP@0.5 test 0,514; thử học thuộc 50 ô đạt 0,974 | `vision/train_m1.py`, `models/m1_lesion_yolo11s.*` |
| TH5 – Chốt M1 | Xong: so với YOLOv8s-P2 (mAP val 0,521 < 0,540) → giữ YOLO11s; conf 0,20 chọn trên val theo MAE số đếm, NMS 0,5 | `vision/eval_m1.py` |
| TH6 – Train M2 | Xong: ConvNeXt-T, QWK test **0,872** (đoán mức phổ biến: 0) | `vision/train_m2.py` |
| TH7 – Kết hợp Hayashi + M2 | Xong: so sánh 3 cách; LogReg chỉ fit trên val | `vision/fuse_grade.py` |
| TH8 – Conformal mức độ | Xong: độ phủ test 0,908, 100% tập liền nhau | `vision/conformal.py` |
| TH9 – Đóng gói | Xong: ONNX khớp PyTorch (lệch 4e-7), `VisionService.predict` trả JSON chốt, 0,9–1,8 s/ảnh | `vision/service.py`, `vision/export_onnx.py` |
| TH10 – Đánh giá test ACNE04 | Xong, chạy lại cùng seed cho kết quả trùng khớp | `runs/*_eval.json`, [ket-qua/](ket-qua/) |
| TH11 – Báo cáo | Bản nháp có số liệu thật | [bao-cao-nhap.md](bao-cao-nhap.md) |
| TH12 – Kiểm thử end-to-end | Chờ backend (Phúc) và hội thoại (Khoa). Phía thị giác đã sẵn `predict(image)` | – |

## Kết quả chính (test ACNE04 fold 0)

| | Chỉ số |
|---|---|
| M1 phát hiện | mAP@0.5 0,514 · MAE số đếm 8,2 tổn thương/ảnh · Pearson r 0,846 |
| Phân độ (kết hợp, triển khai) | Accuracy 0,795 · QWK 0,873 · Macro-F1 0,786 |
| Conformal 90% | Độ phủ 0,908 · cỡ tập TB 1,29 · 100% liền nhau |

## JSON của `predict(image)` (gửi Phúc)

```json
{
  "lesions": [{"box": [x1, y1, x2, y2], "type": "lesion", "region": "mui", "score": 0.71}],
  "counts_by_type": {"lesion": 78},
  "counts_by_region": {"tran": 22, "ma_trai": 0, "ma_phai": 33, "mui": 15, "cam": 8},
  "severity": "nang",
  "severity_set": ["nang"],
  "severity_probs": {"nhe": 0.007, "trung_binh": 0.024, "nang": 0.876, "rat_nang": 0.093},
  "severity_hayashi": "rat_nang",
  "severity_source": "fusion_logreg(m1_count, m2_probs)",
  "face_detected": true,
  "region_method": "landmarks",
  "image_size": [w, h],
  "elapsed_ms": 930,
  "disclaimer": "Kết quả chỉ mang tính tham khảo, ..."
}
```

`box` tính theo pixel ảnh gốc. `ma_trai`/`ma_phai` là má trái/phải **của người trong ảnh** (giống `tracking.regions`).
`severity_set` luôn là các mức liền nhau theo thứ tự nhẹ → rất nặng.
