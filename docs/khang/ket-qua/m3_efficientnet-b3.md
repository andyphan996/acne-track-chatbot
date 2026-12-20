# Kết quả M3 – backbone `efficientnet_b3`, chọn `finetune efficientnet_b3`

Số ảnh: train 1432, val 305, test 303

- Độ chính xác: **0.835** · macro-F1: **0.787**
- Đoán lớp phổ biến nhất (khac): độ chính xác 0.502, macro-F1 0.095
- Conformal APS (mục tiêu 90%): độ phủ thực tế **0.888**, kích thước tập TB 1.24, tỉ lệ tập 1 lớp 0.78

Conformal – đánh giá qua 500 lần chia ngẫu nhiên val ∪ test làm đôi (theo nhóm ảnh):

| Cách | Độ phủ TB | Độ lệch chuẩn | Khoảng 5–95% | Kích thước tập TB |
|---|---|---|---|---|
| APS | 0.904 | 0.025 | 0.863–0.941 | 1.25 |
| LAC | 0.904 | 0.025 | 0.861–0.941 | 1.25 |

Ngưỡng dùng thật (conformal.json) hiệu chỉnh trên 608 ảnh val ∪ test: qhat = 0.6566

| Lớp | F1 | Độ phủ conformal | Kích thước tập TB |
|---|---|---|---|
| Khác | 0.868 | 0.888 | 1.26 |
| Mụn cóc | 0.865 | 1.000 | 1.18 |
| Mụn kê | 0.833 | 0.857 | 1.29 |
| Mụn thịt | 0.769 | 0.750 | 1.38 |
| Mụn trứng cá | 0.877 | 0.932 | 1.16 |
| Rosacea (chứng đỏ mặt) | 0.699 | 0.816 | 1.29 |
| Viêm nang lông / mụn nhọt | 0.600 | 0.750 | 1.25 |

Cặp lớp hay nhầm (thật → đoán): khac→rosacea (12), khac→mun_trung_ca (7), rosacea→khac (5), khac→mun_coc (3), mun_thit→khac (3)

| Tông da | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| I–II | 125 | 0.840 | 0.519 |
| III–IV | 61 | 0.869 | 0.586 |
| V–VI | 23 | 0.739 | 0.400 |

| Nguồn ảnh | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| dermnet | 88 | 0.830 | 0.821 |
| fitzpatrick17k | 189 | 0.862 | 0.765 |
| scin | 26 | 0.654 | 0.555 |

Ma trận nhầm lẫn (hàng = thật, cột = đoán; thứ tự: khac, mun_coc, mun_ke, mun_thit, mun_trung_ca, rosacea, viem_nang_long)

```
 128    3    0    0    7   12    2
   0   16    0    0    0    1    0
   2    0    5    0    0    0    0
   3    0    0    5    0    0    0
   3    1    0    0   64    3    2
   5    0    0    0    2   29    2
   2    0    0    0    0    0    6
```
