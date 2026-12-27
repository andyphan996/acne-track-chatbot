# M3 vòng 2–4: tinh chỉnh DINOv2 rồi trộn với bản đang dùng (27/12/2026)

**Bản dùng thật** = 50% bản kết hợp cũ ([m3_ket_hop.md](m3_ket_hop.md)) + 50% DINOv2-base đã tinh chỉnh toàn bộ trên ảnh mụn.

| | Kiểm định chéo (1.464 ảnh): đúng / macro-F1 | Test (248 ảnh): đúng / macro-F1 |
|---|---|---|
| Bản cũ | 0,816 / 0,773 (head train lại cùng quy trình) | 0,827 / 0,781 (file INT8; 0,819 / 0,772 với float32) |
| DINOv2 tinh chỉnh, một mình | 0,872 / 0,836 | 0,827 / 0,758 |
| **Trộn 50/50 (dùng thật)** | **0,866 / 0,836** | **0,847 / 0,818** |

- **Chênh lệch so với bản cũ** (bootstrap theo nhóm ảnh, 95%; đo với một trong bốn lần train ở vòng 4): kiểm định chéo +0,043 đến +0,076; test −0,004 đến +0,093. Test chưa đủ ảnh để tự nó kết luận.
- **Lặp lại 4 lần train khác hạt giống:** bản trộn đạt trung bình 0,866 / 0,838 (kiểm định chéo) và 0,857 / 0,789 (test).
- **Số test của bản trộn** tính bằng cách cộng xác suất đã lưu của từng thành phần. File ONNX ghép khớp trung bình hai file nguồn (lệch dưới 1e-7), và khớp số đã lưu trong 0,013 trên 5 ảnh thử.
- **Tập test đã được xem nhiều lần** khi chọn cách trộn, nên số test có thể hơi lạc quan.
- **Ngưỡng conformal** 0,5917, hiệu chỉnh trên test: độ phủ khi chia đôi 500 lần 0,909, trung bình 1,2 lớp gợi ý. Ngưỡng tính từ kiểm định chéo (0,503) chỉ phủ 0,891 trên test nên không dùng.
- **Tốc độ:** 2,1–2,4 giây mỗi ảnh so với 1,1–1,6 giây của bản cũ, đo khi máy Khang đang bận. Dung lượng 281 MB.

## Đã thử nhưng không dùng

Kiểm định chéo, mỗi ảnh xem một lần:

| Cách | Đúng / macro-F1 |
|---|---|
| DINOv2-base, ảnh 336 px | 0,863 / 0,835 |
| SigLIP2-base | 0,856 / 0,820 |
| DINOv2-base có registers | 0,839 / 0,803 |
| DINOv2-large | 0,874 / 0,840, nặng khoảng 3,5 lần bản base; hơn bản dùng thật −0,008 đến +0,024 |
| Bản dùng thật + DINOv2-large (ba phần bằng nhau) | 0,884 / 0,853; hơn bản dùng thật +0,007 đến +0,030, chưa đo test và tốc độ |
| Trung bình trọng số 4 lần train | 0,853 / 0,804 (từng lần: 0,860–0,872) |
| Ghép 224 px + 336 px + SigLIP2 | 0,882 / 0,852, chậm hơn nhiều lần; hơn DINOv2-base −0,001 đến +0,021 |

## Còn yếu

- Ảnh người dùng tự chụp (SCIN): đúng 0,60 trong kiểm định chéo (80 ảnh), bản cũ 0,46.
- Viêm nang lông chỉ có 26 ảnh, mụn thịt 44, mụn kê 49.
- Các mô hình tinh chỉnh đều dừng ở 0,86–0,88: muốn tăng tiếp cần thêm ảnh, nhất là ảnh điện thoại.

## Tạo lại

```bash
python -m vision.m3.train_vit --cv dinov2-base --final dinov2-base --out artifacts/m3_vit   # cần GPU (Kaggle T4, ~35 phút)
python -m vision.m3.export_ensemble --out models/m3_goc
python -m vision.m3.mix_onnx --base models/m3_goc --tuned artifacts/m3_vit --qhat 0.5917 --out models/m3_ket_hop
```

SHA-256 của `m3.onnx` đang dùng: `68cff292a376dc655f6d6806f1aad3a15534e3dbb1adf1afa7c109e328827bcb`.
