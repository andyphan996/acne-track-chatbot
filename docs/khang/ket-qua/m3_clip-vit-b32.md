# Kết quả M3 – backbone `clip-vit-b32`, chọn `mlp 256`

Số ảnh: train 1206, val 258, test 248

- Độ chính xác: **0.794** · macro-F1: **0.706**
- Đoán lớp phổ biến nhất (khac): độ chính xác 0.391, macro-F1 0.080
- Conformal APS (mục tiêu 90%): độ phủ thực tế **0.859**, kích thước tập TB 1.29, tỉ lệ tập 1 lớp 0.73

Conformal – đánh giá qua 500 lần chia ngẫu nhiên val ∪ test làm đôi (theo nhóm ảnh):

| Cách | Độ phủ TB | Độ lệch chuẩn | Khoảng 5–95% | Kích thước tập TB |
|---|---|---|---|---|
| APS | 0.905 | 0.029 | 0.858–0.947 | 1.50 |
| LAC | 0.905 | 0.028 | 0.857–0.948 | 1.50 |

Ngưỡng dùng thật (conformal.json) hiệu chỉnh trên 506 ảnh val ∪ test: qhat = 0.9150

| Lớp | F1 | Độ phủ conformal | Kích thước tập TB |
|---|---|---|---|
| Khác | 0.800 | 0.907 | 1.35 |
| Mụn cóc | 0.686 | 1.000 | 1.31 |
| Mụn kê | 0.706 | 0.857 | 1.14 |
| Mụn thịt | 0.615 | 0.667 | 1.00 |
| Mụn trứng cá | 0.861 | 0.855 | 1.24 |
| Rosacea (chứng đỏ mặt) | 0.773 | 0.783 | 1.28 |
| Viêm nang lông / mụn nhọt | 0.500 | 0.333 | 2.00 |

Cặp lớp hay nhầm (thật → đoán): rosacea→khac (9), mun_trung_ca→khac (8), khac→rosacea (7), khac→mun_coc (5), mun_trung_ca→mun_coc (5)

| Tông da | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| I–II | 83 | 0.807 | 0.654 |
| III–IV | 52 | 0.788 | 0.437 |
| V–VI | 13 | 0.846 | 0.250 |

| Nguồn ảnh | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| dermnet | 98 | 0.776 | 0.727 |
| fitzpatrick17k | 136 | 0.801 | 0.620 |
| scin | 14 | 0.857 | 0.854 |

Ma trận nhầm lẫn (hàng = thật, cột = đoán; thứ tự: khac, mun_coc, mun_ke, mun_thit, mun_trung_ca, rosacea, viem_nang_long)

```
  78    5    3    2    2    7    0
   0   12    0    0    1    0    0
   1    0    6    0    0    0    0
   1    0    1    4    0    0    0
   8    5    0    0   62    1    0
   9    0    0    1    2   34    0
   1    0    0    0    1    0    1
```
