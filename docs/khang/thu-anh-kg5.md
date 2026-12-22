# Bộ thu ảnh điện thoại thật (KG5)

Mục tiêu: **50–100 ảnh** của **25–50 người** (2 ảnh/người). Nên có đủ các trường hợp: mụn trứng cá nhẹ / trung bình / nặng, vài người không mụn hoặc có bệnh da khác (cho lớp "khác"), và nhiều tông da. Chỉ dùng để **test**, không đưa vào train.

## 1. Quy trình cho mỗi người tham gia (khoảng 10 phút)

1. Giải thích ngắn mục đích, đưa [phiếu đồng ý](phieu-dong-y.md) (bản in: mở [phieu-dong-y.html](phieu-dong-y.html) → Ctrl+P). **Ký trước, chụp sau.**
2. Ghi một dòng vào `data/realset/private/consent.csv` (mẫu: [realset/consent_template.csv](../../realset/consent_template.csv)):
   `participant_id, full_name, signed_date, raw_prefix`. `raw_prefix` là phần đầu tên file ảnh của người đó (ví dụ `IMG_2031`). Nếu ảnh gửi qua Zalo thì đổi tên file thành `P012_...` rồi ghi `raw_prefix = P012`.
3. Chụp theo hướng dẫn ở mục 3, chép ảnh **gốc** (không qua filter) vào `data/realset/raw/`.
4. Hỏi nhanh và ghi vào `notes` khi gán nhãn: ngứa không? đang bôi kem / thuốc gì? (cần để phân biệt mụn nấm và mụn do corticoid).
5. Ai đồng ý theo dõi nhiều ngày (KG10) thì hẹn lịch chụp lại sau 1–2 tuần.

Cuối mỗi buổi chạy:
```bash
python -m realset.anonymize     # xoá EXIF, đổi tên thành RSxxx_n.jpg
python -m realset.check         # kiểm tra phiếu đồng ý + metadata
```

## 2. Tin nhắn tuyển người (Zalo / Facebook lớp, CLB)

> 📸 **Nhờ mọi người 5 phút giúp đề tài AI nhận diện mụn của nhóm mình!**
> Nhóm sinh viên tụi mình đang làm trợ lý AI nhận diện và theo dõi các loại mụn trên mặt, cần ảnh chụp bằng điện thoại thật để **kiểm tra** hệ thống chạy có đúng không.
> • Chụp 2–3 ảnh mặt (chính diện + nghiêng), mất khoảng 5 phút
> • Ảnh được **ẩn danh** (đổi tên, xoá thông tin máy, vị trí), chỉ nhóm xem, **không đăng lên mạng**, xoá sau khi xong đề tài
> • Có mụn hay không có mụn đều cần nha (cần cả hai để so sánh)
> • Có phiếu đồng ý rõ ràng, rút lui lúc nào cũng được
> Ai giúp được thì nhắn mình nhé! Cảm ơn mọi người nhiều 🙏
> *(Hệ thống chỉ mang tính tham khảo, không thay thế bác sĩ da liễu.)*

## 3. Hướng dẫn chụp (gửi cho người tham gia)

- **Ánh sáng:** đứng **đối diện cửa sổ** ban ngày hoặc dưới đèn trắng. Không ngược sáng, không bật flash.
- **Mặt mộc:** không trang điểm, không dùng filter / chế độ làm đẹp, vén tóc khỏi trán.
- **Khoảng cách:** cầm điện thoại cách mặt khoảng **30–40 cm**, mặt chiếm khoảng **2/3 khung hình**, ảnh rõ nét (chạm màn hình để lấy nét vào mặt).
- **3 ảnh:** (1) chính diện, (2) nghiêng trái khoảng 45°, (3) nghiêng phải khoảng 45°.
- **Camera sau** thì tốt hơn (nhờ người khác chụp); tự chụp bằng camera trước cũng được.
- Gửi **ảnh gốc** (Zalo: chọn "Gửi ảnh gốc / HD"; Messenger nén ảnh nên hạn chế dùng).

Theo dõi nhiều ngày (KG10), chỉ với người đã đánh dấu ô "theo dõi diễn tiến" trong phiếu:
- Chụp vào **2–4 ngày khác nhau**, cách nhau ít nhất 1 tuần, **cùng chỗ, cùng giờ, cùng ánh sáng**. Muốn thử trạng thái "không đáp ứng" thì lần cuối phải cách lần đầu đủ 8 tuần.
- Ở lần đầu, chụp thêm **1 ảnh chính diện nữa sau vài phút** để đo tỉ lệ báo nhầm.
- Sau mỗi buổi: `realset.anonymize`, ghi ngày vào `private/visits.csv`, rồi chạy theo mục KG10 trong [README](README.md).

## 4. Bảng theo dõi tiến độ

| Tuần | Mục tiêu người | Đã ký | Đã chụp | Đã ẩn danh | Đã gán nhãn |
|---|---|---|---|---|---|
| 21–27/12 | 15–20 | | | | |
| 28/12–3/1 | 15–20 | | | | |
| 4–10/1 | 10–15 | | | | |
| **Tổng** | **40–55** | | | | |

Phân bố mong muốn (đếm sau khi gán nhãn): mụn trứng cá ≥ 25 người (đủ các mức độ), loại mụn khác ≥ 5, không mụn / bệnh khác ≥ 5.
