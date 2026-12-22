# Nhiệm vụ: tìm số liệu triệu chứng cho bảng xác suất mụn

## Bối cảnh
Repo `/mnt/data/acne-track-chatbot` là đồ án chatbot nhận diện loại mụn trên mặt, chỉ mang tính tham khảo. Chatbot hỏi người dùng vài câu rồi cập nhật xác suất 9 loại mụn bằng Bayes. Nó cần bảng **P(triệu chứng | loại mụn)**: trong số người bị loại mụn X, bao nhiêu % có triệu chứng Y.

Hiện phần lớn số trong bảng là ước lượng. Nhiệm vụ là tìm số thật trong nghiên cứu y khoa, kèm nguồn kiểm tra được.

## Việc cần làm
Điền file `/mnt/data/acne-track-chatbot/dialogue/data/tim_xac_suat.csv` (UTF-8 có BOM, phân cách bằng dấu phẩy).

1. Chỉ làm các dòng có `uu_tien` = `1 - Cần nhất` (34 dòng). Xong hết mới làm nhóm `2 - Nếu có thời gian`. Bỏ qua `Đã có nguồn`.
2. Chỉ điền 4 cột: `Số tìm được (%)`, `Số bệnh nhân trong nghiên cứu`, `Link nguồn`, `Trích nguyên văn / ghi chú`.
3. Không sửa cột khác, không thêm, xóa hay đổi thứ tự dòng. Không sửa file nào khác trong repo, không commit, không push.

## Các số cần tìm trước

| Nhóm dễ nhầm | Triệu chứng (`ma_cau_hoi`) | Loại mụn cần số |
|---|---|---|
| Nấm và trứng cá | `nhan_mun` có nhân mụn; `dong_deu` nốt nhỏ đều nhau; `mo_hoi` nặng khi ra mồ hôi, nóng ẩm | Mụn nấm, mụn trứng cá |
| Nấm và trứng cá | `ngua` ngứa; `khang_sinh` mới dùng kháng sinh | Mụn trứng cá (mụn nấm đã có) |
| Corticoid, trứng cá, rosacea | `kem_tron` có bôi kem trộn / corticoid trước đó; `ngung_kem` nặng hơn khi ngừng kem | Cả ba loại |
| Corticoid, trứng cá, rosacea | `do_bung` hay đỏ bừng mặt | Corticoid, trứng cá (rosacea đã có) |
| Nang lông và nấm | `mu_nang_long` mủ ở chân lông; `cao_rau` nổi sau cạo râu | Viêm nang lông, mụn nấm |
| Mụn kê và mụn thịt | `hat_trang` hạt trắng cứng; `khong_doi` nhiều tháng không đổi; `vi_tri` vị trí trên mặt (5 dòng mỗi loại) | Mụn kê, mụn thịt |

`ngung_kem` là xác suất có điều kiện: chỉ tính trong số người **đã dùng** kem đó.

## Tên tiếng Anh để tìm

| Loại mụn | Từ khóa |
|---|---|
| Mụn trứng cá | acne vulgaris |
| Mụn nấm | Malassezia folliculitis, Pityrosporum folliculitis |
| Viêm nang lông | bacterial folliculitis, pseudofolliculitis barbae, folliculitis barbae |
| Mụn do corticoid | topical steroid damaged face (TSDF), topical steroid dependent face, steroid-induced acne/rosacea, topical steroid withdrawal |
| Rosacea | rosacea |
| Mụn kê | milia |
| Mụn thịt | syringoma, eyelid syringoma |

Tìm trên PubMed, PubMed Central, Google Scholar. Nên thử thêm nghiên cứu ở Việt Nam, Trung Quốc, Hàn Quốc, Ấn Độ.

## Quy tắc chọn số
1. **Đúng chiều.** Cần P(triệu chứng | bệnh). Không lấy P(bệnh | triệu chứng), ví dụ "30% người bị ngứa mặt có mụn nấm".
2. **Không bịa và không suy ra số.** Không tìm thấy thì để trống cột số và ghi `KHÔNG CÓ SỐ` ở cột ghi chú. Nếu nguồn chỉ mô tả, ghi `MÔ TẢ:` kèm câu gốc và link, ví dụ `MÔ TẢ: "comedones are absent"`.
3. **Mở nguồn gốc để kiểm tra.** Không lấy số chỉ thấy trong đoạn tóm tắt của công cụ tìm kiếm. Phải thấy con số trong abstract hoặc bài viết, rồi trích nguyên văn câu đó.
4. **Ưu tiên** nhiều bệnh nhân, tổn thương ở mặt, người châu Á, bệnh được bác sĩ xác nhận. Ca bệnh đơn lẻ không dùng làm tỷ lệ.
5. **Ghi thiên lệch** vào cột ghi chú: chủ yếu ở thân mình, chỉ trẻ em, hoặc triệu chứng đó là tiêu chuẩn chọn bệnh.
6. **Nhiều nguồn khác nhau:** điền số của nguồn tốt nhất, ghi các số và link còn lại vào cột ghi chú.
7. **Vị trí** có thể cộng lại quá 100%. Ghi nguyên số gốc, không tự quy đổi.

## Ví dụ một dòng điền đúng
- Số tìm được (%): `65`
- Số bệnh nhân: `110`
- Link nguồn: `https://pubmed.ncbi.nlm.nih.gov/29138059/`
- Ghi chú: `"when recorded, 65% reported pruritus". Thiên lệch: chỉ bệnh nhân 0-21 tuổi; không rõ bao nhiêu người được ghi nhận`

## Nguồn đã dùng
Có thể đọc lại để tìm triệu chứng khác:
- Mụn nấm, 110 ca: https://pubmed.ncbi.nlm.nih.gov/29138059/
- Mụn nấm, tổng quan: https://pubmed.ncbi.nlm.nih.gov/36517586/
- Mụn nấm, tổng quan toàn văn: https://pmc.ncbi.nlm.nih.gov/articles/PMC12471122/
- Corticoid, 200 ca: https://zenodo.org/records/11652808
- Corticoid, 200 ca. 89 người (44,5%) đạt tiêu chuẩn "topical steroid dependent face"; cần đọc xem có dùng được cho `ngung_kem` không: https://pmc.ncbi.nlm.nih.gov/articles/PMC5439689/
- Rosacea, 1.289 người: https://www.rosacea.org/rosacea-review/2010/summer/new-survey-uncovers-wide-range-of-potential-signs-and-symptoms
- Mụn thịt, cần đọc toàn văn để biết cỡ mẫu. Abstract ghi vị trí mặt 56,7%, "of which 36.3% on the eyelids": https://pubmed.ncbi.nlm.nih.gov/27112697/

## Khi xong, báo lại
- Bao nhiêu dòng có số, bao nhiêu dòng chỉ có mô tả, bao nhiêu dòng không tìm thấy.
- Những số lệch nhiều (trên 0,20) so với cột `Số đang dùng`.
- Những số đáng ngờ, cần người xem lại.
