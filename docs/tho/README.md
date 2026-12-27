# Phần của Thọ – M1 phát hiện tổn thương, M2 phân độ, đóng gói

Báo cáo (TH11): [bao-cao-nhap.md](bao-cao-nhap.md) · Kết quả gốc: [ket-qua/](ket-qua/) · Cách chạy: [vision/README.md](../../vision/README.md)

## Trạng thái từng việc

| Việc | Trạng thái | Ở đâu |
|---|---|---|
| TH1 – Môi trường, repo chung | Xong, đã thử cài từ bản clone sạch (21/12/2026): `requirements.txt` gộp cả thư viện của Khang và backend; thư mục `backend/`, `dialogue/`, `frontend/` | `requirements.txt`, README gốc |
| TH2 – Dữ liệu | Xong: ACNE04 1.457 ảnh, nhãn v2 → YOLO, loại 15 ảnh trùng; thêm AcneSCU và bản Hugging Face có nhãn loại; bộ Acne Detection 6 loại bị loại vì nhãn hỏng, Acne Types vì trùng nguồn. Drive ACNE04 không có tập 1024 riêng | `data/prepare_acne04.py`, `data/prepare_acne6.py` |
| TH3 – Augmentation điện thoại | Xong, đã xem bằng mắt; Khang dùng được cho M3 | `vision/augment.py` |
| TH4 – Train M1 | Xong: YOLO11s ô 640, mAP@0.5 test 0,514. [YOLO 5 lớp chỉ để đánh giá](ket-qua/types_det_eval.json) đạt mAP@0,5 val/test 0,243 / 0,242. Bộ phân loại 5 loại tổn thương có macro-F1 test 0,63 (hf) / 0,76 (AcneSCU) | `vision/train_m1.py`, `vision/train_types.py` |
| TH5 – Chốt M1 | Xong: so với YOLOv8s-P2 (mAP val 0,511 < 0,540) → giữ YOLO11s; conf 0,15 và NMS IoU 0,3 chọn trên val | `vision/eval_m1.py` |
| TH6 – Train M2 | Xong: ConvNeXt-T, QWK test **0,891** (bản đã nộp 0,872; đoán mức phổ biến: 0) | `vision/train_m2.py` |
| TH7 – Kết hợp Hayashi + M2 | Xong: so sánh 3 cách; LogReg fit trên train bằng dự đoán chéo, chỉ tính tổn thương đang hoạt động | `vision/fuse_grade.py` |
| TH8 – Conformal mức độ | Xong: hiệu chỉnh trên val, độ phủ test 0,911 (mức rất nặng 0,96, mức nặng 0,83), 100% tập liền nhau | `vision/conformal.py` |
| TH9 – Đóng gói | Xong: ONNX khớp PyTorch, `VisionService.predict` trả JSON đúng khóa hợp đồng, 1,6–2,2 s/ảnh | `vision/service.py`, `vision/export_onnx.py`, `vision/benchmark.py` |
| TH10 – Đánh giá test ACNE04 | Xong, đánh giá lại trên cùng trọng số cho kết quả trùng khớp | `runs/*_eval.json`, [ket-qua/](ket-qua/) |
| TH11 – Báo cáo | Xong, đủ số liệu và giới hạn; chờ gộp vào báo cáo chung (KH9) | [bao-cao-nhap.md](bao-cao-nhap.md) |
| TH12 – Kiểm thử end-to-end | Xong trên máy Thọ (22/12/2026): backend + giao diện của Phúc, M3 của Khang, hội thoại của Khoa, trọng số thật, [22/22 kiểm tra đạt](ket-qua/th12_e2e.json). Đã chạy trong docker kèm model đọc chữ (22/22), và chạy lại với M3 EfficientNet-B3 của Khang ([22/22](ket-qua/th12_e2e_m3moi.json), 23/12/2026, chạy trực tiếp). [Ghi chú cho cả nhóm](ghi-chu-tich-hop.md) | `vision/e2e_backend.py`, `tests/test_vision_integration.py`, `vision/eval_revisit.py` |

## Kết quả chính (test ACNE04 fold 0)

| | Bản đã nộp (22/12) | Bản 27/12 | **Bản đang dùng (28/12)** |
|---|---|---|---|
| M1 phát hiện, mAP@0.5 | 0,514 | 0,514 | 0,514 |
| M1 sai số đếm, nốt/ảnh | 8,05 | 8,11 | 8,16 |
| Phân độ, Accuracy | 0,798 | 0,812 | **0,839** |
| Phân độ, QWK | 0,863 | 0,875 | **0,904** |
| Phân độ, Macro-F1 | 0,785 | 0,777 | **0,819** |
| Độ phủ (mục tiêu 90%) | 0,914 | 0,894 | 0,911 |
| Độ phủ mức Rất nặng (26 ảnh) | 0,808 | 0,846 | **0,962** |
| Số mức trung bình trong tập | 1,33 | 1,20 | 1,27 |

- Bản 28/12, gồm cả điểm kém đi và giới hạn: [hoan-thanh-th-w.md](hoan-thanh-th-w.md).
- Bản 27/12 (ảnh chụp xấu giả lập đúng hơn rõ, 75,2% lên 80,8%): [nang-cap-truoc-ban-ket.md](nang-cap-truoc-ban-ket.md).

**Trọng số:** https://www.kaggle.com/datasets/tranminhtho/acne-track-models (đang mở công khai, bản 28/12/2026). Code mới chạy với trọng số cũ sẽ in cảnh báo
"Trọng số không cùng phiên bản với code"; ở `ACNE_MODE=real` backend từ chối chạy.

## JSON của `predict(image)` (gửi Phúc)

Ví dụ minh họa với đủ trọng số, tọa độ tính theo pixel.

```json
{
  "lesions": [{"box": [310, 328, 329, 350], "type": "papule", "type_score": 0.82, "region": "mui", "score": 0.71}],
  "dark_spots": [{"box": [288, 542, 306, 563], "type": "dark_spot", "type_score": 0.9, "region": "cam", "score": 0.4}],
  "counts_by_type": {"comedone": 0, "papule": 1, "pustule": 0, "nodule": 0},
  "counts_by_region": {"tran": 0, "ma_trai": 0, "ma_phai": 0, "mui": 1, "cam": 0},
  "severity": "nang",
  "severity_set": ["nang"],
  "severity_probs": {"nhe": 0.007, "trung_binh": 0.024, "nang": 0.876, "rat_nang": 0.093},
  "severity_hayashi": "nhe",
  "severity_source": "fusion_logreg(m1_count, m2_probs)",
  "face_detected": true,
  "region_method": "landmarks",
  "image_size": [640, 640],
  "elapsed_ms": 1600,
  "disclaimer": "Kết quả chỉ mang tính tham khảo, ..."
}
```

`box` tính theo pixel ảnh gốc. `ma_trai`/`ma_phai` là má trái/phải **của người trong ảnh** (giống `tracking.regions`).
`severity_set` luôn là các mức liền nhau theo thứ tự nhẹ → rất nặng.
`counts_by_type` và `counts_by_region` chỉ đếm `lesions`, không gồm `dark_spots` (đốm thâm sau mụn). Mức độ cũng chỉ tính `lesions`. Ảnh hỏng hoặc cạnh ngắn dưới 64 px
thì `predict` ném `ValueError`: backend nên trả HTTP 400 kèm nội dung lỗi.

**Cho Khang (KG8):** `python -m realset.evaluate score --reference-m12 docs/tho/ket-qua/kg8_reference.json` (đã là mặc định).
Không dùng `m12_test_metrics.json`: `count_mae` ở đó gồm cả đốm thâm, còn KG8 cộng `counts_by_type` nên không gồm.
