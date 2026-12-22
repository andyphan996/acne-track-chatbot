# PHIẾU ĐỒNG Ý THAM GIA THU THẬP ẢNH KHUÔN MẶT

**Đề tài:** Trợ lý AI nhận diện và theo dõi các loại mụn trên khuôn mặt (đề tài học tập của sinh viên)
**Nhóm thực hiện:** Thọ · Khang · Khoa · Phúc
**Người thu thập:** ............................................ · Số điện thoại / email liên hệ: ............................................
**Mã người tham gia:** RS ........ (nhóm điền)

---

## 1. Mục đích

Nhóm cần một bộ ảnh khuôn mặt **thật**, chụp bằng điện thoại, để **kiểm tra** xem hệ thống nhận diện mụn có chạy đúng trong điều kiện thực tế hay không. Ảnh của bạn **chỉ dùng để kiểm thử**, không dùng để huấn luyện mô hình, không dùng cho mục đích thương mại hay quảng cáo.

## 2. Bạn sẽ làm gì

- Cho nhóm chụp (hoặc tự chụp rồi gửi) **1–3 ảnh** khuôn mặt bằng điện thoại: chính diện, nghiêng trái, nghiêng phải.
- Nếu đồng ý tham gia phần **theo dõi diễn tiến**: chụp thêm vào **2–4 ngày khác nhau** trong khoảng 2–8 tuần, và **1 ảnh chính diện chụp lại sau vài phút** ở lần đầu.
- Trả lời vài câu ngắn (không bắt buộc): da có ngứa không, có đang dùng kem / thuốc bôi không.

Thời gian: khoảng 5–10 phút mỗi lần chụp. Không có rủi ro về sức khoẻ. Không có thù lao.

## 3. Ảnh của bạn được xử lý thế nào

| Việc | Cam kết của nhóm |
|---|---|
| Ẩn danh | Ảnh được đổi tên thành mã (ví dụ `RS012_1.jpg`), **xoá toàn bộ thông tin đi kèm** (vị trí GPS, tên điện thoại, thời gian chụp). Tên của bạn chỉ có trong phiếu này và bảng đối chiếu của nhóm. Nếu bạn tham gia theo dõi diễn tiến, nhóm ghi riêng **ngày chụp** và việc **có đang điều trị mụn hay không** theo mã của bạn, lưu cùng nơi với bảng đối chiếu và xoá cùng lúc với ảnh. |
| Nơi lưu | Ổ lưu trữ riêng của nhóm, **không** đưa lên GitHub hay mạng công khai. Phiếu này và bảng đối chiếu tên ↔ mã được lưu tách riêng. |
| Ai được xem | Chỉ 4 thành viên nhóm và giảng viên hướng dẫn. |
| Trong báo cáo | Chỉ đăng **số liệu tổng hợp**. Không đăng ảnh của bạn, trừ khi bạn đánh dấu đồng ý ở mục 5 — khi đó mắt sẽ được che. |
| Thời hạn | Ảnh bị **xoá** chậm nhất **3 tháng** sau khi đề tài kết thúc (dự kiến ngày ........./........./..........). |
| Rút lui | Bạn có thể rút lui **bất cứ lúc nào**, không cần lý do, bằng cách nhắn cho người thu thập. Nhóm sẽ xoá ảnh của bạn trong vòng 7 ngày. |

## 4. Lưu ý quan trọng

Kết quả của hệ thống **chỉ mang tính tham khảo**, không phải chẩn đoán. Nhóm **không** tư vấn điều trị. Nếu bạn lo lắng về tình trạng da, hãy đến khám bác sĩ da liễu.

## 5. Xác nhận (đánh dấu ☑)

- ☐ Tôi đã đọc và hiểu nội dung phiếu này, đã được giải đáp thắc mắc.
- ☐ Tôi **đồng ý** cho nhóm chụp và sử dụng ảnh khuôn mặt của tôi để **kiểm thử** hệ thống như mô tả ở trên.
- ☐ Tôi đồng ý tham gia phần **theo dõi diễn tiến** (chụp vào nhiều ngày).
- ☐ Tôi đồng ý cho đăng ảnh của tôi (đã che mắt) trong báo cáo / slide.
- ☐ Tôi từ **18 tuổi** trở lên. *(Dưới 18 tuổi: cần thêm chữ ký của cha / mẹ / người giám hộ.)*

| | Người tham gia | Cha / mẹ / người giám hộ (nếu dưới 18 tuổi) | Người thu thập |
|---|---|---|---|
| Họ tên | | | |
| Chữ ký | | | |
| Ngày | | | |

---

*Ghi chú cho nhóm (không in phần này):* sau khi ký, nhập dòng tương ứng vào `data/realset/private/consent.csv` (`participant_id, full_name, signed_date, raw_prefix`), cất bản giấy / bản chụp phiếu ở nơi riêng. Thư mục `data/realset/private/` đã nằm trong `.gitignore`. Chạy `python -m realset.anonymize` rồi `python -m realset.check` trước khi gán nhãn.
