# KG7 – đánh giá module theo dõi trên ca mô phỏng (Acne04-v2_annotations.json)

Số ảnh: 532 · số ca: 2128

- Độ chính xác trạng thái: **1.000**
- Ghép cặp: precision **1.000**, recall **1.000**
- Sai số số tổn thương mới (MAE): 0.00

| Trạng thái thật | Recall |
|---|---|
| cai_thien | 1.000 |
| on_dinh | 1.000 |
| khong_dap_ung | 1.000 |
| xau_di | 1.000 |

Nhầm lẫn (thật->đoán: số ca): 

## Độ bền khi M1 bỏ sót / báo nhầm tổn thương (ở lần chụp mới)

| Bỏ sót | Báo nhầm | Độ chính xác trạng thái | Recall cai_thien | Recall on_dinh | Recall khong_dap_ung | Recall xau_di | Precision ghép | Recall ghép |
|---|---|---|---|---|---|---|---|---|
| 10% | 0% | 0.930 | 1.000 | 0.898 | 0.915 | 0.906 | 1.000 | 1.000 |
| 20% | 0% | 0.658 | 1.000 | 0.515 | 0.515 | 0.602 | 1.000 | 1.000 |
| 0% | 10% | 0.933 | 0.925 | 0.889 | 0.917 | 1.000 | 1.000 | 1.000 |
| 10% | 10% | 0.928 | 0.945 | 0.925 | 0.927 | 0.914 | 1.000 | 1.000 |
| 20% | 20% | 0.857 | 0.883 | 0.836 | 0.868 | 0.840 | 1.000 | 1.000 |
