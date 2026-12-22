# Kết quả M3 – backbone `dinov2-base`, chọn `logreg C=0.05`

Số ảnh: train 1206, val 258, test 248

- Độ chính xác: **0.790** · macro-F1: **0.742**
- Đoán lớp phổ biến nhất (khac): độ chính xác 0.391, macro-F1 0.080
- Conformal APS (mục tiêu 90%): độ phủ thực tế **0.875**, kích thước tập TB 1.30, tỉ lệ tập 1 lớp 0.72

Conformal – đánh giá qua 500 lần chia ngẫu nhiên val ∪ test làm đôi (theo nhóm ảnh):

| Cách | Độ phủ TB | Độ lệch chuẩn | Khoảng 5–95% | Kích thước tập TB |
|---|---|---|---|---|
| APS | 0.903 | 0.029 | 0.855–0.946 | 1.35 |
| LAC | 0.903 | 0.029 | 0.851–0.947 | 1.36 |

Ngưỡng dùng thật (conformal.json) hiệu chỉnh trên 506 ảnh val ∪ test: qhat = 0.7749

| Lớp | F1 | Độ phủ conformal | Kích thước tập TB |
|---|---|---|---|
| Khác | 0.786 | 0.918 | 1.38 |
| Mụn cóc | 0.759 | 0.846 | 1.00 |
| Mụn kê | 0.706 | 0.857 | 1.00 |
| Mụn thịt | 0.667 | 0.667 | 1.17 |
| Mụn trứng cá | 0.834 | 0.895 | 1.29 |
| Rosacea (chứng đỏ mặt) | 0.776 | 0.804 | 1.28 |
| Viêm nang lông / mụn nhọt | 0.667 | 0.667 | 1.33 |

Cặp lớp hay nhầm (thật → đoán): rosacea→khac (10), mun_trung_ca→khac (9), khac→mun_trung_ca (8), khac→rosacea (5), khac→mun_coc (4)

| Tông da | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| I–II | 83 | 0.735 | 0.568 |
| III–IV | 52 | 0.788 | 0.429 |
| V–VI | 13 | 0.923 | 0.392 |

| Nguồn ảnh | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| dermnet | 98 | 0.816 | 0.781 |
| fitzpatrick17k | 136 | 0.794 | 0.651 |
| scin | 14 | 0.571 | 0.613 |

Ma trận nhầm lẫn (hàng = thật, cột = đoán; thứ tự: khac, mun_coc, mun_ke, mun_thit, mun_trung_ca, rosacea, viem_nang_long)

```
  77    4    2    1    8    5    0
   1   11    0    0    1    0    0
   0    0    6    0    1    0    0
   1    0    1    4    0    0    0
   9    1    1    1   63    1    0
  10    0    0    0    2   33    1
   1    0    0    0    0    0    2
```
