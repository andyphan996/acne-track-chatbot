# Kết quả model đọc câu trả lời (Qwen3-4B + LoRA)

Đo ngày 2026-12-21 trên máy không có GPU (i5-8500T, llama.cpp, 5 luồng), giới hạn chờ 30 giây mỗi câu.

| Tập | Số câu | Bản 1 (8-bit) | Bản 2 (8-bit) | **Bản 2 (4-bit, dùng)** |
|---|---|---|---|---|
| `test_final`: câu thật, chưa dùng để sửa data | 30 | 61,2% / 86,0% | 69,6% / 68,4%* | **70,6% / 84,2%** |
| `test_real`: câu thật, đã xem lỗi bản 1 | 66 | 77,2% / 91,9%** | 84,3% / 83,8% | **82,7% / 82,7%** |
| `test_answers`: câu trả lời ngắn có bẫy | 84 | 83,7% / 88,2%** | 87,5% / 90,3% | **85,6% / 89,2%** |

Mỗi ô: *chính xác* (thông tin đọc ra là đúng) / *đầy đủ* (thông tin cần đọc đã đọc được).
\* 3 câu dài quá 30 giây nên bị tính là đọc trống. \*\* Số của Kaggle (model gốc, chưa nén).

Thêm:
- Đọc ngược "có" thành "không": 0 trên câu thật, 3 trên tập bẫy.
- Cờ đỏ trên câu thật (10 cờ): bản 4-bit không bỏ sót, báo thừa 7. Báo thừa chấp nhận được vì người dùng luôn xác nhận.
- Tốc độ bản 4-bit: trung vị 2–8 giây mỗi câu, câu dài nhất 29 giây. Bản 8-bit chậm hơn 1,3–4 lần.

## Lỗi còn lại
- **Đọc thừa**: "sưng to" (mụn bọc) bị đọc thành "sưng lan, phù mặt"; đoán thêm "đang dùng thuốc", "không thay đổi".
- **Bỏ sót**: loại da, giới tính khi nằm giữa câu dài.

Vì vậy chatbot **luôn hỏi lại người dùng** những gì model đã hiểu trước khi dùng (`/dialogue/read` → xác nhận → `/dialogue/step`).

## Giới hạn
- Data train là câu viết tay rồi sinh biến thể. Câu thật để chấm chỉ có 96 câu, nhãn do Claude gán, cần người thứ hai duyệt.
- Cần 50–100 câu trả lời thật của người dùng để đo lại và train bản sau.
