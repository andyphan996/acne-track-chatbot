# frontend/: giao diện web (phần của Phúc)

JavaScript thuần, không cần build. Backend phục vụ trang này ở `/`; cách chạy xem [backend/README.md](../backend/README.md).

| Màn | Việc | Có gì |
|---|---|---|
| Chụp ảnh | PH4 | Khung tròn căn mặt; mẹo chụp; kiểm tra chất lượng ngay sau khi chụp, báo lỗi cụ thể; ô "đang điều trị"; nhắc khi đến hạn chụp lại |
| Kết quả | PH5 | Ảnh có khung tổn thương theo loại; mức độ (kèm tập conformal); số đếm theo loại và vùng; loại mụn từ M3; câu "chỉ mang tính tham khảo" luôn hiện; nút tìm phòng khám; trò chuyện (nút bấm hoặc gõ chữ, người dùng xác nhận ý máy đọc); kết luận có trích nguồn; hỏi thêm |
| Theo dõi | PH6 | Biểu đồ số tổn thương theo ngày; trạng thái so với lần đầu (cải thiện / ổn định / không đáp ứng / xấu đi); ảnh theo ngày; chọn chu kỳ nhắc chụp lại; xuất báo cáo (in / PDF); xóa từng ảnh hoặc toàn bộ dữ liệu |

**Lưu trên trình duyệt (`localStorage`):** mã người dùng ẩn danh và lịch nhắc chụp lại. Ảnh và kết quả nằm ở máy chủ.

**Camera:** nút "Bật camera" (camera trực tiếp) chỉ hiện khi trang chạy trên `localhost` hoặc HTTPS. Mở trên điện thoại qua `http://<IP>` thì nút "Mở camera" dùng camera của điện thoại.
