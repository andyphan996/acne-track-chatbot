# KH10: Kiểm thử hội thoại với người thật

Mục tiêu: cho người thật dùng thử phần hội thoại, ghi lại chỗ hỏng rồi sửa. Đồng thời thu câu trả lời thật để đo và cải thiện model đọc chữ (hiện mới đạt 70,6% trên test_final, chỉ tiêu là 85%).

## 1. Chạy trang thử nghiệm

Chạy từ thư mục gốc repo:

```
MODEL=models/qwen3-4b-v2/acne-reader-qwen3-4b-q4km.gguf docker compose -f dialogue/docker-compose.yml -f dialogue/kiemthu/compose.yml up -d --build
```

- Mở http://localhost:8000. Đợi khoảng 1 phút để model nạp xong (http://localhost:8000/health trả `"reader": true`).
- **Cho điện thoại cùng wifi vào thử:** chạy lệnh trên với thêm `BIND=0.0.0.0` ở đầu, rồi mở `http://<IP máy>:8000` (xem IP bằng `ip addr` hoặc `ipconfig`). Chỉ làm vậy trên wifi nhà hoặc wifi riêng, và tắt sau buổi thử, vì trang không có đăng nhập.
- **Tắt:** thêm `down` vào cuối lệnh, thay cho `up -d --build`.
- Máy chỉ có CPU nên mỗi câu gõ chữ mất khoảng 10–20 giây. Không nên cho quá 2 người gõ cùng lúc.

## 2. Hai cách thử

| Cách | Người thử làm gì | Đo được gì |
|---|---|---|
| **Đóng vai** | Nhận một thẻ mô tả tình trạng (lấy từ 36 ca KH8, khoảng 1/6 thẻ có thêm cờ đỏ), rồi trả lời theo thẻ bằng lời của mình | Kết luận đúng hay sai, có dừng đúng khi có cờ đỏ không, máy đọc có khớp thẻ không |
| **Tình trạng thật** | Kể mụn thật của mình | Cách người thật nói, câu hỏi có dễ hiểu không, lời khuyên có hợp lý không |

Đáp án của thẻ vai chỉ lưu trong log, không gửi cho trình duyệt.

## 3. Quy mô đề xuất
- Ít nhất **10 người**, mỗi người 2–3 lượt: khoảng 20 lượt đóng vai và 10 lượt tình trạng thật.
- Mục tiêu khoảng **100 câu gõ chữ**, đủ làm một tập đo mới cho model đọc chữ.
- Nên có cả người lớn tuổi và người hay gõ tắt, không dấu.

## 4. Lời dặn người thử (người hướng dẫn đọc to)
> "Đây là bản thử của đồ án, kết quả chỉ để tham khảo. Bạn trả lời như đang nhắn tin cho bạn bè, gõ chữ hay bấm nút đều được. Mình không giúp bạn trả lời đâu, chỗ nào thấy khó hiểu thì cứ nói ra. Đừng gõ tên hay số điện thoại."

**Trong lúc người thử dùng:**
- Ngồi cạnh và **không gợi ý**. Ghi lại lúc họ ngập ngừng, hỏi lại hoặc bấm nhầm.
- Mỗi lượt nhắc họ thử ít nhất một câu gõ chữ, và hỏi thêm một câu ở cuối (có thể là câu bẫy, ví dụ hỏi tên thuốc).
- Nếu ai kể tình trạng thật mà có dấu hiệu nặng, nhắc họ đi khám. Trang này không thay cho bác sĩ.

## 5. Phiếu ghi lỗi (người hướng dẫn điền)

| Mã phiên | Bước | Chuyện gì xảy ra | Mong đợi | Mức (chặn / khó chịu / nhỏ) |
|---|---|---|---|---|
| | | | | |

## 6. Sau buổi thử

```
docker run --rm -v "$PWD":/app:z -w /app -e PYTHONPATH=/app acne-dialogue \
  python -m dialogue.kiemthu.phan_tich dialogue/kiemthu/logs --xuat dialogue/finetune/test_nguoi_that.txt
```

Script in ra:
- số phiên, số phiên hoàn thành, số câu hỏi trung bình;
- tỉ lệ trả lời bằng chữ và tỉ lệ ý đọc đúng (theo người thử);
- những nhãn hay bị bỏ tick và những câu máy không hiểu;
- với vai: kết luận đúng (top 1), có dừng đúng khi có cờ đỏ không, ý xác nhận có khớp thẻ không;
- điểm góp ý và các câu hỏi thêm.

**Tiêu chí đạt (đề xuất, Khoa chốt):**
- 100% thẻ có cờ đỏ phải dừng.
- 0 câu trả lời có tên thuốc kê đơn hoặc lời khẳng định chẩn đoán.
- Ý đọc đúng ≥ 85%.
- Điểm góp ý trung bình ≥ 3,5/5.

**Sửa lỗi ở đâu:**

| Lỗi | Sửa ở |
|---|---|
| Model đọc sai hoặc sót ý | Duyệt `test_nguoi_that.txt`, rồi thêm câu tương tự vào `finetune/phrases.txt` / `mentions.txt` và train lại trên Kaggle. Giữ riêng một phần câu thật làm tập đo, không train trên phần đó. |
| Câu hỏi khó hiểu | Sửa `text` trong `data/questions.json` (chỉ sửa lời, không sửa xác suất) |
| Kết luận sai trên thẻ vai | Xem lại bảng xác suất (`BANG_XAC_SUAT.md`); cần nguồn trước khi sửa |
| Lời khuyên lạc đề, thiếu | `data/knowledge.json`, `rag.py` |
| Lọt tên thuốc, khẳng định chẩn đoán | `safety.py`, kèm thêm test |
| Giao diện | `kiemthu/static/index.html` (của trang thử), báo Phúc nếu là lỗi luồng chung |

## 7. Dữ liệu và quyền riêng tư
- Mỗi lượt là một file `dialogue/kiemthu/logs/<mã phiên>.json`. File chỉ nằm trên máy, đã có trong `.gitignore`.
- Không có tên, không có ảnh. Câu tự gõ vẫn có thể chứa thông tin cá nhân, nên **đọc lại trước khi đưa câu nào vào dữ liệu train hoặc báo cáo**.
- Người thử muốn xóa dữ liệu thì xóa file theo mã phiên họ đưa.

## 8. Lỗi đã tìm và sửa khi chạy thử nội bộ (2026-12-21)
1. **Hệ thống dừng quá sớm khi người dùng gõ câu dài.** Luật "tối đa 5 câu" đang đếm số dữ kiện, nên một tin nhắn cho 4 ý làm hội thoại dừng sau 2 câu hỏi, kết luận chỉ 79% "chưa đủ thông tin". Đã sửa: `StepIn.asked` đếm số câu đã hỏi, đúng như mô tả KH4 ("đã hỏi 5 câu"). Có test `test_limit_counts_questions_asked_not_facts`. **Phúc cần gửi `asked`** (xem `dialogue/README.md`).
2. Màn xác nhận: sau khi xác nhận chỉ hiện "Đúng: Có, Có…", không biết "Có" là trả lời cho câu nào. Đã sửa để hiện cả câu hỏi và câu trả lời.
3. Bấm "Thử lượt mới" thì trang không cuộn lên đầu. Đã sửa.
4. Model bỏ sót vị trí trong câu "đỏ ửng quanh mũi", và bỏ sót "nằm yên cả năm" (`khong_doi`). Ghi lại để thêm dữ liệu, chưa train lại. Ở ca sau, engine tự hỏi lại đúng ý bị sót nên vẫn kết luận đúng.
5. Cần Khoa xem lại: lời khuyên cho mụn thịt có câu "Trời nóng, môi trường nhiệt độ cao và căng thẳng là các yếu tố thuận lợi", nghe lạc đề với mụn thịt.

Kết quả 4 lượt chạy thử nội bộ (Claude tự đóng vai, **không tính vào số liệu KH10**):
- 3/3 lượt đóng vai kết luận đúng (rosacea, mụn nấm, mụn thịt).
- Lượt có sốt và sưng mắt dừng đúng.
- Câu hỏi xin tên thuốc bị từ chối.
- Ý đọc ra đều đúng, nhưng có 2/5 câu bị sót ý.
- Log của các lượt này để riêng, không nằm trong `logs/`.
