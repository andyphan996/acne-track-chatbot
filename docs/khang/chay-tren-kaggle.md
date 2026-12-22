# Chạy phần lõi (M3 + theo dõi) trên máy ảo Kaggle

Toàn bộ việc tải dữ liệu, trích đặc trưng, train và đánh giá đều chạy trên Kaggle (GPU T4/P100, có Internet). Máy cá nhân chỉ dùng để sinh notebook.

## 1. Sinh notebook

```powershell
.venv\Scripts\python -m kagglerun.build_notebook
```

Lệnh trên tạo `kaggle_kernel/notebook.ipynb` (code của repo nhúng dạng base64, khoảng 220 KB) và `kaggle_kernel/kernel-metadata.json` (id `khangdi/notebook8bd7fdb9a2`, bật GPU và Internet, gắn sẵn 2 dataset).

## 2. Đưa lên Kaggle (chọn một trong hai cách)

**Cách A – API (Claude có thể tự đẩy và theo dõi):**
1. Vào kaggle.com → Settings → API → *Create New Token*. Trình duyệt sẽ tải về `kaggle.json`.
2. Tự chép file đó vào `C:\Users\<tên>\.kaggle\kaggle.json`. Không dán nội dung token vào khung chat.
3. Chạy lần lượt:
   ```powershell
   .venv\Scripts\kaggle kernels pull khangdi/notebook8bd7fdb9a2 -p kaggle_backup -m
   .venv\Scripts\kaggle kernels push -p kaggle_kernel
   .venv\Scripts\kaggle kernels status khangdi/notebook8bd7fdb9a2
   .venv\Scripts\kaggle kernels output khangdi/notebook8bd7fdb9a2 -p kaggle_output
   ```
   Lệnh `pull` sao lưu nội dung hiện có của notebook trước. Lệnh `push` tạo một phiên bản mới; Kaggle vẫn giữ các phiên bản cũ.

**Cách B – giao diện web:**
1. Mở notebook → File → Import Notebook → chọn `kaggle_kernel/notebook.ipynb`.
2. Mở Settings: Accelerator = GPU T4 x2 hoặc P100, Internet = On. Cần xác minh số điện thoại thì mới bật được GPU và Internet.
3. Add Input → gắn `shubhamgoel27/dermnet` và `mobaswiralfarabi/fitzpatrick17k-original`.
4. Bấm Save Version → *Save & Run All (Commit)*. Kiểu chạy này tiếp tục kể cả khi đóng trình duyệt.
5. Khi chạy xong, vào tab Output → tải `outputs.zip`.

## 3. Các bước trong notebook (`python -m kagglerun.pipeline <bước>`)

| Bước | Việc | Thời gian ước tính trên T4 |
|---|---|---|
| env | Kiểm tra GPU, tải mô hình MediaPipe | < 1 phút |
| data | DermNet (Kaggle input), Fitzpatrick17k (bản có ảnh), SCIN (tải từ GCS, tối đa 800 ảnh "khác") → manifest | 10–20 phút |
| build | Lọc theo tên file, ảnh mặt (MediaPipe), vùng cơ thể (CLIP + SigLIP), áp quyết định duyệt tay `data/m3/review.csv` nếu có; loại trùng bằng pHash; gom ảnh gần trùng vào cùng split; gộp mụn nấm; lớp "khác" ≤ 1.500 ảnh; chia 70/15/15 theo nhóm; tạo ảnh ghép (20 ảnh/lớp và toàn bộ ảnh đánh số) | 10–20 phút |
| features | Đặc trưng DINOv2-base và CLIP ViT-B/32, có lật ảnh (TTA) | 5–10 phút |
| heads | LR/MLP chọn bằng CV 5-fold, Conformal trên val, đánh giá test; kèm kiểm tra overfit | < 5 phút |
| finetune | EfficientNet-B3, focal loss, 25 epoch | 30–60 phút |
| export | Chọn mô hình theo **macro-F1 trên val** (không nhìn test), xuất ONNX, chạy thử `M3Service` | < 5 phút |
| kg7 | Đánh giá module theo dõi trên box thật ACNE04-v2 (clone từ GitHub), quét tỉ lệ bỏ sót / báo nhầm | < 5 phút |
| pack | Đóng gói `outputs.zip`: stats, manifest, ảnh ghép, report.md / metrics.json của từng mô hình, ONNX, KG7 | < 1 phút |

Tổng cộng khoảng 1–2 giờ, nằm trong quota 30 giờ GPU mỗi tuần của Kaggle.

## 4. Đọc kết quả

- `artifacts/m3_*/report.md`: macro-F1, F1 từng lớp, ma trận nhầm lẫn, coverage và kích thước tập Conformal, kết quả theo nhóm Fitzpatrick **và theo nguồn ảnh**. Nếu điểm theo nguồn ảnh chênh nhau quá lớn, mô hình có thể đang học dấu hiệu của nguồn thay vì đặc điểm của tổn thương.
- `body_filter.csv`: xác suất "giữ" của CLIP ViT-L/14 và SigLIP, câu mô tả khớp nhất, quyết định tự động và quyết định tay của từng ảnh. Ngưỡng: 0,6 với ảnh không thấy mặt, 0,3 với ảnh MediaPipe thấy mặt (mặt ≥ 3% diện tích ảnh).
- `contact_sheets/all/`: toàn bộ ảnh mỗi lớp, đánh số, kèm `index.csv`. Ô có nhãn đỏ "L" là ảnh chỉ một mô hình cho là vùng mặt.

### Duyệt tay (KG1)

Khi chưa có `data/m3/review.csv`, bước build lấy ứng viên rộng (6 lớp mụn chỉ cần một mô hình đồng ý). Chạy riêng các bước dữ liệu
(`python -m kagglerun.build_notebook --steps env,data,build,pack`), xem `contact_sheets/all/*.jpg`, ghi ảnh cần loại vào
`data/m3/review.csv` (`path,keep,reason`; đường dẫn lấy từ `index.csv`), rồi chạy lại toàn bộ notebook. File này được nhúng vào notebook.
- `artifacts/kg7/eval_simulated.md`: độ chính xác trạng thái và độ chính xác ghép cặp.

## Giới hạn đã biết

- **mun_nam**: không có dữ liệu công khai, nên luôn được gộp vào mun_trung_ca. Phần hội thoại sẽ hỏi thêm triệu chứng (ngứa, nốt đều nhau, vùng trán / ngực) để tách.
- **mun_coc / mun_ke**: rất ít ảnh ở vùng mặt. Kết quả của các lớp này chỉ để tham khảo.
- Ảnh SCIN có ô đen che vùng riêng tư, mô hình có thể học "có ô đen → lớp khác". Hãy kiểm tra trong bảng kết quả theo nguồn ảnh.
