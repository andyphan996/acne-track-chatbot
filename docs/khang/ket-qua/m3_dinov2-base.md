# Kết quả M3 – backbone `dinov2-base`, chọn `logreg C=0.2`

Số ảnh: train 1432, val 305, test 303

- Độ chính xác: **0.815** · macro-F1: **0.795**
- Đoán lớp phổ biến nhất (khac): độ chính xác 0.502, macro-F1 0.095
- Conformal APS (mục tiêu 90%): độ phủ thực tế **0.881**, kích thước tập TB 1.23, tỉ lệ tập 1 lớp 0.80

Conformal – đánh giá qua 500 lần chia ngẫu nhiên val ∪ test làm đôi (theo nhóm ảnh):

| Cách | Độ phủ TB | Độ lệch chuẩn | Khoảng 5–95% | Kích thước tập TB |
|---|---|---|---|---|
| APS | 0.905 | 0.025 | 0.859–0.944 | 1.29 |
| LAC | 0.906 | 0.025 | 0.862–0.944 | 1.28 |

Ngưỡng dùng thật (conformal.json) hiệu chỉnh trên 608 ảnh val ∪ test: qhat = 0.8387

| Lớp | F1 | Độ phủ conformal | Kích thước tập TB |
|---|---|---|---|
| Khác | 0.847 | 0.895 | 1.27 |
| Mụn cóc | 0.839 | 0.824 | 1.18 |
| Mụn kê | 0.833 | 0.714 | 1.14 |
| Mụn thịt | 0.800 | 0.875 | 1.38 |
| Mụn trứng cá | 0.808 | 0.932 | 1.19 |
| Rosacea (chứng đỏ mặt) | 0.723 | 0.816 | 1.18 |
| Viêm nang lông / mụn nhọt | 0.714 | 0.750 | 1.12 |

Cặp lớp hay nhầm (thật → đoán): khac→rosacea (13), khac→mun_trung_ca (11), mun_trung_ca→khac (8), rosacea→khac (6), mun_coc→khac (3)

| Tông da | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| I–II | 125 | 0.784 | 0.528 |
| III–IV | 61 | 0.852 | 0.575 |
| V–VI | 23 | 0.739 | 0.397 |

| Nguồn ảnh | n | Độ chính xác | macro-F1 |
|---|---|---|---|
| dermnet | 88 | 0.852 | 0.844 |
| fitzpatrick17k | 189 | 0.820 | 0.758 |
| scin | 26 | 0.654 | 0.430 |

Ma trận nhầm lẫn (hàng = thật, cột = đoán; thứ tự: khac, mun_coc, mun_ke, mun_thit, mun_trung_ca, rosacea, viem_nang_long)

```
 125    1    0    1   11   13    1
   3   13    0    0    1    0    0
   0    0    5    0    2    0    0
   0    0    0    6    2    0    0
   8    0    0    0   63    2    0
   6    0    0    0    2   30    0
   1    0    0    0    2    0    5
```
