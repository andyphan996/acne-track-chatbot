# Kết quả M3 – backbone `clip-vit-b32`, chọn `mlp 256`

Số ảnh: train 1432, val 305, test 303

- Độ chính xác: **0.795** · macro-F1: **0.767**
- Đoán lớp phổ biến nhất (khac): độ chính xác 0.502, macro-F1 0.095
- Conformal APS (mục tiêu 90%): độ phủ thực tế **0.884**, kích thước tập TB 1.27, tỉ lệ tập 1 lớp 0.76

Conformal – đánh giá qua 500 lần chia ngẫu nhiên val ∪ test làm đôi (theo nhóm ảnh):

| Cách | Độ phủ TB | Độ lệch chuẩn | Khoảng 5–95% | Kích thước tập TB |
|---|---|---|---|---|
| APS | 0.906 | 0.025 | 0.863–0.947 | 1.30 |
| LAC | 0.906 | 0.025 | 0.866–0.944 | 1.28 |

Ngưỡng dùng thật (conformal.json) hiệu chỉnh trên 608 ảnh val ∪ test: qhat = 0.8724

| Lớp | F1 | Độ phủ conformal | Kích thước tập TB |
|---|---|---|---|
| Khác | 0.842 | 0.908 | 1.32 |
| Mụn cóc | 0.848 | 0.882 | 1.24 |
| Mụn kê | 0.769 | 1.000 | 1.43 |
| Mụn thịt | 0.714 | 0.750 | 1.38 |
| Mụn trứng cá | 0.770 | 0.863 | 1.23 |
| Rosacea (chứng đỏ mặt) | 0.690 | 0.842 | 1.13 |
| Viêm nang lông / mụn nhọt | 0.737 | 0.875 | 1.12 |

Cặp lớp hay nhầm (thật → đoán): khac→rosacea (13), khac→mun_trung_ca (11), mun_trung_ca→khac (7), mun_trung_ca→rosacea (6), rosacea→khac (4)

| Tông da | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| I–II | 125 | 0.792 | 0.524 |
| III–IV | 61 | 0.852 | 0.587 |
| V–VI | 23 | 0.826 | 0.442 |

| Nguồn ảnh | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| dermnet | 88 | 0.761 | 0.757 |
| fitzpatrick17k | 189 | 0.825 | 0.739 |
| scin | 26 | 0.692 | 0.521 |

Ma trận nhầm lẫn (hàng = thật, cột = đoán; thứ tự: khac, mun_coc, mun_ke, mun_thit, mun_trung_ca, rosacea, viem_nang_long)

```
 123    0    1    1   11   13    3
   2   14    0    0    1    0    0
   1    0    5    0    1    0    0
   2    0    0    5    1    0    0
   7    2    0    0   57    6    1
   4    0    0    0    4   30    0
   1    0    0    0    0    0    7
```
