# Nâng cấp phần Thọ trước bán kết (26–27/12/2026)

> Mọi số ở đây, kể cả phần hỏi đáp và giới hạn, là của bản 27/12. Bản đang dùng (28/12) ở [hoan-thanh-th-w.md](hoan-thanh-th-w.md).

Mọi lựa chọn chỉ dựa trên tập val. Quy tắc được viết trước khi chạy, trừ một chỗ sửa sau khi xem số val: M2 dùng khung mặt riêng 1,8 thay vì chung 1,6 với M1.
Tập test không dùng để chọn; nó đã được đo một lần ở cấu hình trung gian (M2 cũ, khung 1,6) trước khi train lại M2. "Ảnh xấu" và "chụp xa" là ảnh
ACNE04 được làm xấu bằng máy, **không phải ảnh điện thoại thật**. Hiệu in đậm là hiệu có khoảng 95% không chứa 0 (bootstrap ghép cặp 4.000 lần).

## Kết quả trên tập test

### Ảnh chụp trong điều kiện xấu (M2, đúng mức độ, 292 ảnh)

| Điều kiện | Đã nộp | Bản mới | Hiệu, điểm % (khoảng 95%) |
|---|---|---|---|
| Trung bình 8 kiểu ảnh xấu | 75,2% | 80,8% | **+5,6** (+2,8 đến +8,5) |
| Ánh đèn xanh | 75,0% | 82,9% | **+7,9** (+3,1 đến +12,7) |
| Tối + ám vàng + mờ + nén JPEG | 66,8% | 75,3% | **+8,6** (+4,1 đến +13,4) |
| Nhiễu hạt | 72,9% | 80,8% | **+7,9** (+2,1 đến +13,7) |
| Mờ | 78,1% | 83,6% | **+5,5** (+1,4 đến +9,6) |
| Ánh đèn vàng | 77,4% | 82,5% | **+5,1** (+0,3 đến +10,3) |
| Ảnh độ phân giải thấp | 78,8% | 82,2% | +3,4 (−1,0 đến +7,9) |
| Tối | 79,5% | 80,5% | +1,0 (−3,4 đến +5,5) |
| Mặt ở xa (ảnh thu còn 60% khung); chỉ bản mới có cắt khung mặt | 72,3% | 77,4% | +5,1 (+0,0 đến +10,6) |
| Mặt rất xa (45% khung); chỉ bản mới có cắt khung mặt | 72,3% | 79,1% | **+6,8** (+0,3 đến +13,4) |

Nguồn: [anh_xau_test.json](ket-qua/nang-cap/anh_xau_test.json), [chup_xa_test.json](ket-qua/nang-cap/chup_xa_test.json). Dòng "trung bình 8 kiểu" gồm 7 kiểu bên dưới và mặt ở xa, tất cả chưa cắt khung.

### Ảnh gốc (cả hệ thống M1 + M2)

| Chỉ số | Đã nộp | Bản mới | Hiệu (khoảng 95%) |
|---|---|---|---|
| Mức độ: đúng | 79,8% | 81,2% | +1,4 (−3,8 đến +6,5) |
| Mức độ: QWK | 0,863 | 0,875 | +0,012 (−0,028 đến +0,054) |
| Tập kết quả chứa đáp án đúng | 91,4% | 89,4% | −2,1 (−5,8 đến +1,4) |
| Sai số đếm (nốt/ảnh) | 8,05 | 8,11 | +0,06 (−0,23 đến +0,34) |

Trên ảnh gốc **chưa thấy khác biệt chắc chắn** (292 ảnh, khoảng tin cậy còn rộng). Nguồn: [so_cu_moi_test.json](ket-qua/nang-cap/so_cu_moi_test.json), [grade_fusion_eval.json](ket-qua/nang-cap/grade_fusion_eval.json).

**Điểm kém đi:** tập kết quả nhỏ hơn (trung bình 1,33 xuống 1,20 mức mỗi ảnh) nhưng độ phủ xuống dưới mục tiêu 90%.
Riêng mức Nặng (36 ảnh) giảm từ 88,9% xuống 77,8%; mức Rất nặng (26 ảnh) tăng từ 80,8% lên 84,6%.

## Đã đổi những gì

1. **M2 train lại** với ảnh giả điện thoại xấu và mặt ở xa, 20 epoch, lấy trọng số trung bình (EMA) ở epoch cuối. Thử 2 công thức x 3 seed và 1 lần đối chứng.
   Điểm val (nửa ảnh gốc, nửa ảnh xấu): công thức được chọn trung bình 0,892 ± 0,018, công thức kia 0,861, mô hình cũ 0,889.
   Bản triển khai là seed 42 chốt từ trước (0,911); seed này tình cờ cũng cao nhất trong 3 seed. [m2_7_lan_train_val.json](ket-qua/nang-cap/m2_7_lan_train_val.json)
2. **Cắt khung quanh mặt** trước khi phân tích (M1: 1,6 lần cỡ mặt; M2: 1,8) và **phóng ảnh nhỏ** tối đa 2 lần cho M1. Với M1 chưa thấy khác biệt chắc chắn. [khung_mat_val.json](ket-qua/nang-cap/khung_mat_val.json)
3. **Ngưỡng vết thâm 0,7:** hộp mụn ACNE04 bị gọi nhầm là vết thâm giảm từ 49,3% xuống 37,6%. Đổi lại, trên 84 vết thâm có nhãn không tranh chấp, máy nhận ra
   75,0% thay vì 84,5% (val, hộp cho sẵn). [dark_spot_eval.json](ket-qua/nang-cap/dark_spot_eval.json)
4. **`VisionService.warm_up()`** chạy nóng cả ba mô hình. Đo trên backend của `main`, ảnh đầu tiên sau khi bật máy chủ (mỗi cách 2 lần): không chạy nóng 5,3–12,4 giây,
   chạy nóng bằng ảnh trống như backend hiện nay 4,6–4,7 giây, thêm `self.m12.warm_up()` 3,4–3,5 giây. [chain_timing.json](ket-qua/nang-cap/chain_timing.json)
5. **Cảnh báo sai phiên bản trọng số:** `VisionService` và `python -m vision.install_models` báo khi trọng số trong `models/` không đi cùng code (`weights_sha256` trong `vision/config.yaml`).

Báo nhầm "xấu đi" khi da không đổi: 40 xuống 35 trên 234 lượt val, khác biệt này chưa vượt nhiễu. [hai_lan_chup_val.json](ket-qua/nang-cap/hai_lan_chup_val.json)

## Thời gian (ONNX trên CPU laptop)

- M1 + M2 + loại nốt: trung vị 2,2 giây mỗi ảnh (20 ảnh test).
- Cả chuỗi gồm M3, đo trên ảnh val nhiều nốt nhất: 3,5–3,8 giây.

## Kiểm tra

- ruff sạch, toàn bộ pytest qua trên `main` mới nhất của nhóm.
- Thử cả sản phẩm trên `main` với mô hình thật (M3 bản dự phòng EfficientNet-B3): 18/22. [th12_e2e.json](ket-qua/nang-cap/th12_e2e.json) Bốn mục chưa đạt không do M1/M2: giao diện React chưa dựng trên máy thử,
  và ba mục cùng một nguyên nhân là backend từ chối ảnh trên 16 triệu điểm ảnh (ảnh ACNE04 4912 x 3264).
  Người dùng web không gặp lỗi này vì giao diện đã thu ảnh về 2048 px trước khi gửi.
- ONNX khớp PyTorch.

## Số liệu cho phần hỏi đáp

- **Đếm lệch 8,1 nốt là nhiều hay ít?** Ảnh test có trung bình 25,4 nốt. Luôn đoán 20 nốt (trung vị tập train) thì lệch 15,6. Lệch không quá 5 nốt ở 52,5% ảnh,
  không quá 10 nốt ở 75,6% ảnh. Chỉ 4 ảnh mức Rất nặng có nhãn đếm, nên con số này không đại diện cho mức đó. [moc_dem_test.json](ket-qua/nang-cap/moc_dem_test.json)
- **Kết hợp M1 + M2 có hơn M2 đứng riêng không?** Với M2 mới thì không thấy: trên val, M2 riêng đúng 88,0%, QWK 0,927; kết hợp (kiểm định chéo) 86,5%, QWK 0,873. Chênh lệch chưa chắc chắn.
  Giữ bản kết hợp cho bán kết, sau đó cân nhắc dùng M2 riêng. [m2_rieng_val.json](ket-qua/nang-cap/m2_rieng_val.json)
  **Bản 28/12:** trên test, kết hợp QWK 0,904, M2 riêng 0,891, chênh lệch chưa chắc chắn; trên val hai bản ngang nhau (0,926 và 0,927).
- **Ảnh test có lộ trong tập train không?** Không có ảnh trùng từng byte (đã loại lúc chuẩn bị dữ liệu). Nhưng cách chia của ACNE04 không tách theo người: xem 8 cặp test/train giống nhau nhất thì cả 8 đều có vẻ
  cùng một người (chụp má bên kia hoặc lần khác). Nửa ảnh test giống tập train nhiều hơn được M2 đoán đúng 84,9%, nửa còn lại 79,5% (hiệu +5,5 điểm %, khoảng 95% −2,7 đến +14,4),
  nên kết quả test có thể hơi đẹp hơn khi gặp người lạ. [gan_trung.json](ket-qua/nang-cap/gan_trung.json)

## Còn giới hạn

- **Lịch sử chụp phân tích bằng bản cũ không so được với bản mới:** số nốt hai bản lệch nhau dù cùng một ảnh. Dữ liệu demo cần tạo lại bằng một bản duy nhất.
- Bản web trên máy Thọ (báo khi đếm 0 nốt mà ảnh giống mức nặng, khi hai ảnh khác phiên bản) chưa đưa lên `main`.
- Chưa có ảnh điện thoại thật có nhãn (KG5), nên lợi ích trên ảnh xấu mới là giả lập.
- Khi M1 không thấy hộp nào, bản kết hợp không ra được mức Nặng (M2 chắc 90% là Nặng vẫn thành Nhẹ), chỉ ra Rất nặng khi M2 rất chắc.
  Dữ liệu fit không có ảnh nào 0 hộp, nên phần này chưa được kiểm chứng. **Bản 28/12:** M2 chắc 90% là Nặng thì kết quả vẫn là Nặng.
- [m12_theo_goc.md](../khang/ket-qua/m12_theo_goc.md) của Khang và [bao-cao-nhap.md](bao-cao-nhap.md) vẫn là số của bản đã nộp. `kg8_reference.json` và README đã cập nhật ngày 28/12.
- Xem lại quyết định chọn M2: `python -m vision.kaggle_m2.chon runs/m2_thu --current runs/m2/robust_val_cu.json`. Muốn train lại từ đầu thì đổi tên
  `runs/m2_thu` trước (lần nào đã có kết quả sẽ được bỏ qua), rồi chạy `python -m vision.kaggle_m2.tren_may`. Bản cũ còn lưu trên máy Thọ.
