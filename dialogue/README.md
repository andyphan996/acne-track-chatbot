# dialogue: hội thoại chủ động và cờ đỏ

Chạy từ thư mục gốc của repo:

```
docker build -f dialogue/Dockerfile -t acne-dialogue .
docker run --rm -it acne-dialogue                                        # demo
docker run --rm acne-dialogue python -m pytest -q -p no:cacheprovider dialogue/tests
docker run --rm acne-dialogue python -m dialogue.evaluate --verbose      # KH8
```

## API cho backend (Phúc)
```
MODEL=models/qwen3-4b-v2/acne-reader-qwen3-4b-q4km.gguf docker compose -f dialogue/docker-compose.yml up
```
Mở http://localhost:8000/docs. Luồng một tin nhắn tự do:
1. `POST /dialogue/read` với `{"message": "...", "question_id": "<câu đang hỏi>"}`.
2. Hiện `understood` cho người dùng xác nhận hoặc sửa. **Không dùng khi chưa xác nhận.**
3. Gộp `facts` vào `facts`, `screening` vào `reported`, rồi gọi `POST /dialogue/step`.
`source = "none"` nghĩa là model không chạy: cho người dùng bấm nút như cũ.
4. Gửi kèm `asked` = số câu đã hỏi người dùng (không tính câu sàng lọc), tăng 1 mỗi khi người dùng trả lời một câu, dù bằng nút hay bằng chữ. Giới hạn 5 câu đếm theo số này. Không gửi thì hệ thống đếm theo số `facts` như trước, khi đó người gõ một câu dài sẽ bị dừng sớm.

Gọi thẳng từ Python: `dialogue.step.step(StepIn(...))`. Module không giữ trạng thái; client gửi lại `facts` và `screening` mỗi lần.

## Kiểm thử với người thật (KH10)
Trang thử nghiệm và cách tổ chức buổi thử: [kiemthu/HUONG_DAN.md](kiemthu/HUONG_DAN.md).

## Lời khuyên và bộ lọc (Giai đoạn 2)
- `data/knowledge.json`: 124 đoạn chăm sóc, mỗi đoạn có câu gốc nguyên văn và link ("…" là chỗ lược). Không chứa thuốc điều trị.
  - `khi`: gắn đoạn với điều người dùng đã kể. `hoi`: các cách người dùng hay hỏi, chỉ để tìm, không hiện ra.
- `data/rag_heldout.json`: 30 câu hỏi viết trước khi chỉnh thuật toán, trong đó 8 câu kho không có (câu đúng là "chưa có tài liệu").
- Một đoạn chỉ được dùng khi phủ ít nhất nửa trọng số các từ mang nội dung của câu hỏi (`has_lexical_match`).
- `rag.py`: BM25 + multilingual-e5-small (ONNX, chạy CPU). Thiếu model thì tự chuyển sang chỉ BM25.
- `safety.py`: chặn tên thuốc, liều dùng, lời khẳng định chẩn đoán; luôn gắn câu tham khảo.
- Gửi `question` trong `StepIn` để trả lời câu hỏi thêm sau khi `done`.
- Khi phát hiện từ khóa về dấu hiệu mới trong câu hỏi thêm, `/dialogue/step`
  có thể trả `done=false`, `question_id="xac_nhan"` và các ô gợi ý trong `checked`.
  Hiển thị `options` cho người dùng sửa rồi gửi lại cùng `question` và
  `question_screening` chứa các mã đã xác nhận. Chỉ gửi `[]` nếu người dùng
  xác nhận không có dấu hiệu nào. Gộp các mã đã chọn vào `reported` cho những
  lượt tiếp theo. Dừng hội thoại nếu có `red_flag`.

## Người tư vấn (`advisor.py`)
Dùng **Qwen3-4B gốc, chưa fine-tune**, chạy riêng với bộ đọc. Bộ đọc (bản fine-tune) chỉ biết đổi chữ thành JSON.

1. System prompt giao vai trò, cách suy luận và quy tắc chọn. Model nhận hồ sơ (kết quả ảnh, điều người dùng kể), 8-9 đoạn
   tài liệu, câu hỏi và câu hỏi liền trước.
2. Model trả JSON theo khuôn cố định: câu hỏi hỏi về gì, suy luận ngắn, số của các đoạn trả lời đúng.
3. Mã lệnh ghép câu trả lời từ số liệu ảnh và **nguyên văn** đoạn được chọn, rồi qua `safety.finalize`.

Model không tự viết lời khuyên. Khi thử cho viết (28/12/2026), nó khuyên "nên ngừng dùng kem trộn" trong khi tài liệu dặn
phải để bác sĩ hướng dẫn, và bịa rằng cà phê gây kích ứng da. Cờ đỏ, câu xin thuốc và xin chẩn đoán không bao giờ tới model.
Model tắt, bận hoặc lỗi thì giữ câu trả lời theo luật. Phần nhận định cuối luôn do luật viết nên hiện ngay.

```
curl -L --create-dirs -o models/qwen3-4b-base/Qwen3-4B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
ACNE_MODE=real docker compose --profile advisor up -d --build
```
Biến môi trường: `ADVISOR_URL` (rỗng là tắt), `ADVISOR_TIMEOUT` (90 giây), `ADVISOR_THREADS`, `ADVISOR_CPUS`, `ADVISOR_MEM_LIMIT`.
SHA-256 của tệp GGUF: `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`.

Kết quả ngày 28/12/2026 (nhãn do Claude gán, cần người thứ hai duyệt):

| Bộ câu hỏi | Theo luật | Có người tư vấn |
|---|---|---|
| 20 câu mới, viết sau khi chỉnh xong | 12 | **17** |
| `rag_heldout.json`, 30 câu (đã xem lỗi để chỉnh; lần chạy đầu theo luật là 22) | 28 | 26 |

Trung vị 12 giây mỗi câu, lâu nhất 17 giây (6 luồng, Core Ultra 7 155H), RAM khoảng 4 GB. Lỗi còn lại: đôi khi model chọn
đoạn gần giống khi kho không có (mặt nạ đất sét, clo hồ bơi), hoặc bỏ sót đoạn đúng (hút vape). Các lỗi này làm câu trả lời
lạc đề, không tạo ra lời khuyên sai với tài liệu.

## Fine-tune model đọc câu trả lời (Giai đoạn 3)
- `reader.py`: tạo prompt và lọc JSON model trả về. Mã lạ bị bỏ, model không tự quyết định gì.
- 37 nhãn: 20 câu hỏi + 17 nhãn `NOTES` trong `reader.py` (cờ đỏ, loại da, thâm, sẹo...). 17 nhãn này không có xác suất nên không đổi điểm từng loại mụn.
- `finetune/phrases.txt`, `mentions.txt`: câu gốc viết tay, kèm nhãn. `câu [ma=gia_tri]` là câu nói thêm một ý khác. Muốn thêm dữ liệu thì thêm vào đây.
- `python -m dialogue.finetune.make_data` sinh `finetune/kaggle_data/` (14.000 train, 1.000 val, 3 tập test).
- `finetune/train_kaggle.ipynb`: train LoRA Qwen3-4B (đổi được model), đo điểm, xuất GGUF. Cách chạy ghi ở đầu notebook.
- Kết quả đo: [finetune/KET_QUA.md](finetune/KET_QUA.md). Dùng bản 4-bit `acne-reader-qwen3-4b-q4km.gguf` (2,5 GB, trong `models/`, không đưa lên git).
- `finetune/traps.py`: câu gây nhiễu (người khác bị, hỏi chung, mụn nhiều vùng, bệnh khác), để model không đọc thừa.
- `finetune/test_final.txt`: 30 câu thật, gán nhãn trước khi train bản 2. Không sửa data theo tập này.
- `finetune/test_real.txt`: 66 câu hỏi thật, trích từ `hungnm/vietnamese-medical-qa` (Apache 2.0), gán nhãn tay. Không dùng để train.

## Giới hạn cần ghi trong báo cáo
- Phần lớn số trong [bảng xác suất](BANG_XAC_SUAT.md) là ước lượng, cần bác sĩ da liễu xác nhận.
- Các ca mô phỏng và xác suất ảnh trong `data/cases.tsv` do cùng người lập bảng viết ra, nên kết quả chỉ kiểm tra logic, không phải độ chính xác lâm sàng.
- Tập kết quả sau hội thoại không còn bảo đảm độ phủ 90% của conformal.
- Ngưỡng tập kết quả 0,15, phần tách 10% từ mụn trứng cá và trọng số 0,6 cho đặc điểm thấy trên ảnh là giá trị tạm.
- Dữ liệu train là câu viết tay rồi sinh biến thể, không phải hội thoại thật. Nhãn tập test cần người thứ hai duyệt.
