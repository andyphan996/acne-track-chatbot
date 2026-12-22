# Kết quả M3 – backbone `efficientnet_b3`, chọn `finetune efficientnet_b3`

Số ảnh: train 1206, val 258, test 248

- Độ chính xác: **0.726** · macro-F1: **0.629**
- Đoán lớp phổ biến nhất (khac): độ chính xác 0.391, macro-F1 0.080
- Conformal APS (mục tiêu 90%): độ phủ thực tế **0.867**, kích thước tập TB 1.43, tỉ lệ tập 1 lớp 0.60

Conformal – đánh giá qua 500 lần chia ngẫu nhiên val ∪ test làm đôi (theo nhóm ảnh):

| Cách | Độ phủ TB | Độ lệch chuẩn | Khoảng 5–95% | Kích thước tập TB |
|---|---|---|---|---|
| APS | 0.903 | 0.030 | 0.852–0.949 | 1.56 |
| LAC | 0.903 | 0.030 | 0.853–0.948 | 1.56 |

Ngưỡng dùng thật (conformal.json) hiệu chỉnh trên 506 ảnh val ∪ test: qhat = 0.7756

| Lớp | F1 | Độ phủ conformal | Kích thước tập TB |
|---|---|---|---|
| Khác | 0.717 | 0.866 | 1.42 |
| Mụn cóc | 0.647 | 0.846 | 1.31 |
| Mụn kê | 0.769 | 0.714 | 1.14 |
| Mụn thịt | 0.769 | 0.833 | 1.33 |
| Mụn trứng cá | 0.789 | 0.947 | 1.53 |
| Rosacea (chứng đỏ mặt) | 0.714 | 0.804 | 1.39 |
| Viêm nang lông / mụn nhọt | 0.000 | 0.333 | 1.33 |

Cặp lớp hay nhầm (thật → đoán): rosacea→khac (14), khac→mun_trung_ca (10), mun_trung_ca→khac (10), khac→rosacea (6), khac→mun_coc (5)

| Tông da | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| I–II | 83 | 0.723 | 0.472 |
| III–IV | 52 | 0.654 | 0.401 |
| V–VI | 13 | 0.692 | 0.225 |

| Nguồn ảnh | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| dermnet | 98 | 0.765 | 0.716 |
| fitzpatrick17k | 136 | 0.713 | 0.518 |
| scin | 14 | 0.571 | 0.613 |

Ma trận nhầm lẫn (hàng = thật, cột = đoán; thứ tự: khac, mun_coc, mun_ke, mun_thit, mun_trung_ca, rosacea, viem_nang_long)

```
  71    5    1    1   10    6    3
   1   11    0    0    1    0    0
   2    0    5    0    0    0    0
   1    0    0    5    0    0    0
  10    4    0    1   58    2    1
  14    1    0    0    1   30    0
   2    0    0    0    1    0    0
```
