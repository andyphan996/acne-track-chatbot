# Hướng dẫn gán nhãn bộ ảnh điện thoại thật (KG5)

Mục tiêu: hai người gán nhãn **độc lập** (không xem bài của nhau) ra kết quả giống nhau nhiều nhất có thể. Gán nhãn vào bản sao của [realset/labels_template.csv](../../realset/labels_template.csv), mỗi người một file: `data/realset/labels_<ten>.csv`.

## 1. Loại mụn (`acne_type`) — chọn 1 loại nổi bật nhất trên ảnh

| Khóa | Nhận biết trên ảnh |
|---|---|
| `mun_trung_ca` | Có **nhân mụn** (đầu đen / đầu trắng) xen lẫn sẩn đỏ, mụn mủ; kích thước không đều; hay ở trán, má, cằm |
| `mun_nam` | Nhiều nốt nhỏ **đều cỡ** (1–2 mm), sẩn / mụn mủ nông, **không có nhân mụn**; hay ở trán, đường chân tóc; người bệnh thường kể là ngứa |
| `viem_nang_long` | Mụn mủ nhỏ có **sợi lông ở giữa**, nền đỏ; nhọt là khối sưng to, đau |
| `mun_corticoid` | Chỉ chọn khi người tham gia **khai** có bôi kem trộn / thuốc có corticoid; trên ảnh thường là sẩn đều cỡ, da mỏng đỏ |
| `rosacea` | **Đỏ lan toả** ở má, mũi, có thể thấy mạch máu nhỏ; có sẩn / mụn mủ nhưng **không có nhân mụn** |
| `mun_ke` | Hạt **trắng ngà, cứng**, 1–2 mm, không viêm; quanh mắt, gò má |
| `mun_thit` | Sẩn **màu da / vàng nhạt**, mềm, 1–3 mm, thường ở **mí mắt dưới** |
| `mun_coc` | Sẩn **sần sùi**, bề mặt thô (mụn cóc thường) hoặc phẳng, màu da (mụn cóc phẳng) |
| `khac` | Không có mụn, hoặc là bệnh khác (chàm, viêm da tiếp xúc, nám…) |

Phân vân giữa 2 loại thì ghi loại chính vào `acne_type` và loại kia vào `notes`.

## 2. Đếm tổn thương (`comedone`, `papule`, `pustule`, `nodule`)

| Cột | Là gì |
|---|---|
| `comedone` | Nhân mụn: đầu đen (lỗ chân lông đen) hoặc đầu trắng (nốt trắng nhỏ, không đỏ) |
| `papule` | Sẩn: nốt **đỏ**, gồ, **không có mủ**, < 5 mm |
| `pustule` | Mụn mủ: nốt có **đầu mủ trắng / vàng** |
| `nodule` | Nốt / nang: khối **to ≥ 5 mm**, sưng sâu dưới da |

Quy ước:
- Đếm trên **cả khuôn mặt nhìn thấy trong ảnh**. Phóng to ảnh lên khoảng 200% và đếm theo từng vùng (trán → má phải → mũi → má trái → cằm) để không sót hay đếm trùng.
- Sẹo, vết thâm **không đếm**; ghi vào `notes` nếu nhiều.
- Ghi thêm số tổn thương theo vùng (`tran`, `ma_trai`, `ma_phai`, `mui`, `cam`) nếu kịp. **Má trái là má trái của người trong ảnh** (nằm bên phải ảnh nếu ảnh không bị lật gương).

## 3. Mức độ (`severity`) — chỉ cho mụn trứng cá, theo Hayashi

Đếm **tổn thương viêm** (sẩn + mụn mủ) trên **một nửa khuôn mặt**:

| Số tổn thương viêm / nửa mặt | `severity` |
|---|---|
| 0–5 | `nhe` |
| 6–20 | `trung_binh` |
| 21–50 | `nang` |
| > 50 | `rat_nang` |

Loại mụn khác `mun_trung_ca` thì để trống ô này.

## 4. Chất lượng ảnh (`quality_ok`)

`0` nếu ảnh mờ, quá tối, cháy sáng, che mặt, hoặc quá xa (mặt chiếm dưới 1/3 khung hình). Ảnh `0` vẫn giữ lại để thử cổng chất lượng của Phúc, nhưng không dùng tính độ chính xác của M1 / M2 / M3.

## 5. Sau khi gán xong

```bash
python -m realset.check --labels data/realset/labels_khang.csv
python -m realset.agreement data/realset/labels_khang.csv data/realset/labels_tho.csv
```
Hai người ngồi xem lại những ảnh lệch nhau, thống nhất rồi ghi vào `data/realset/labels.csv` (file dùng cho KG8).
