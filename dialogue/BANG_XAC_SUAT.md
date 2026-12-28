# Bảng xác suất P(trả lời | loại mụn)

Sinh tự động từ `data/questions.json`, không sửa tay. **In đậm**: dựa trên số liệu nghiên cứu (có thể đã điều chỉnh, xem Ghi chú). Dấu °: nguồn chỉ mô tả, con số là ước lượng. Còn lại: ước lượng của nhóm, chưa được bác sĩ xác nhận.

## Câu có/không: P("Có" | loại mụn)

| Câu hỏi | Trứng cá | Nấm | Nang lông | Corticoid | Rosacea | Mụn kê | Mụn thịt | Mụn cóc | Khác |
|---|---|---|---|---|---|---|---|---|---|
| `ngua` Vùng da nổi mụn có ngứa không? | **0,30** | **0,68** | 0,45 | **0,60** | **0,41** | 0,05 | **0,15** | 0,15 | 0,60 |
| `dau` Khi chạm hoặc ấn vào nốt mụn, bạn có thấy đau không? | **0,45** | 0,15 | 0,35 | 0,25 | **0,20** | 0,02 | 0,02 | 0,15 | 0,20 |
| `nong_rat` Da mặt bạn có hay nóng rát hoặc châm chích không? | **0,20** | 0,12 | **0,22** | **0,62** | **0,51** | 0,02 | 0,02 | 0,05 | 0,30 |
| `nhan_mun` Bạn có thấy mụn đầu đen hoặc mụn đầu trắng (nhân mụn) không? | **0,90** | 0,10° | 0,08 | **0,15** | 0,05 | 0,10 | 0,03 | 0,02 | 0,08 |
| `dong_deu` Các nốt có nhỏ và gần như giống hệt nhau không? | 0,15 | 0,85° | 0,35 | 0,60 | 0,20 | 0,70 | 0,70 | 0,15 | 0,20 |
| `mu_nang_long` Các nốt có mủ nằm ngay chân lông, chân râu không? | 0,25 | 0,35 | 0,80 | 0,30 | 0,15 | 0,02 | 0,01 | 0,02 | 0,08 |
| `kem_tron` Trước khi nổi mụn, bạn có bôi kem trộn, kem làm trắng nhanh hoặc kem chứa corticoid không? | 0,15 | 0,15 | 0,12 | **0,95** | **0,15** | 0,08 | 0,08 | 0,08 | 0,20 |
| `ngung_kem` Khi ngừng loại kem đó, da có đỏ rát hoặc nổi mụn nặng hơn không? | 0,20 | 0,15 | 0,15 | **0,70** | 0,35 | 0,05 | 0,05 | 0,05 | 0,30 |
| `khang_sinh` Gần đây bạn có dùng kháng sinh (uống hoặc bôi) không? | **0,45** | **0,50** | 0,20 | 0,20 | 0,20 | 0,05 | 0,05 | 0,05 | 0,10 |
| `mo_hoi` Mụn có nổi nhiều hơn khi đổ mồ hôi hoặc trời nóng ẩm không? | **0,25** | 0,75 | 0,55 | **0,60** | 0,60 | 0,15 | **0,15** | 0,05 | 0,35 |
| `do_bung` Mặt bạn có hay đỏ bừng khi gặp nóng, ăn cay hoặc uống rượu bia không? | 0,08 | 0,05 | 0,05 | **0,70** | **0,63** | 0,02 | 0,02 | 0,02 | 0,15 |
| `cao_rau` Mụn có xuất hiện sau khi cạo râu, cạo hoặc nhổ lông mặt không? | 0,20 | 0,15 | 0,55° | 0,15 | 0,15 | 0,05 | 0,05 | 0,25 | 0,15 |
| `noi_tiet` Mụn có nổi theo chu kỳ kinh nguyệt, hoặc khi căng thẳng, thức khuya không? | 0,50 | 0,15 | 0,12 | 0,20 | 0,25 | 0,02 | 0,03 | 0,02 | 0,15 |
| `khong_doi` Các nốt có gần như không thay đổi suốt nhiều tháng không? | 0,10 | 0,10 | 0,04 | 0,05 | 0,10 | 0,70° | 0,95 | 0,65 | 0,10 |
| `san_sui` Bề mặt nốt có sần sùi, thô ráp không? | 0,04 | 0,03 | 0,03 | 0,03 | 0,05 | 0,03 | 0,05 | 0,85 | 0,12 |
| `hat_trang` Nốt có giống hạt nhỏ, trắng, cứng như hạt gạo dưới da không? | 0,15 | 0,08 | 0,05 | 0,08 | 0,02 | 0,92° | **0,10** | 0,04 | 0,04 |
| `bong_vay` Vùng da đó có bong vảy hoặc đóng vảy không? | 0,12 | 0,10 | 0,12 | 0,35 | 0,30 | 0,03 | 0,02 | 0,25 | 0,70 |
| `khau_trang` Bạn có đeo khẩu trang nhiều giờ mỗi ngày không? *(ngữ cảnh, trọng số 0,5)* | 0,50 | 0,50 | 0,50 | 0,40 | 0,50 | 0,40 | 0,40 | 0,40 | 0,40 |
| `cham_mat` Bạn có hay sờ, nặn mụn hoặc áp điện thoại vào má không? *(ngữ cảnh, trọng số 0,5)* | 0,60 | 0,50 | 0,55 | 0,50 | 0,45 | 0,45 | 0,45 | 0,55 | 0,45 |
| `toc_mai` Tóc mái hoặc dầu dưỡng tóc có hay chạm vào trán, má không? *(ngữ cảnh, trọng số 0,5)* | 0,40 | 0,35 | 0,30 | 0,30 | 0,30 | 0,30 | 0,30 | 0,30 | 0,30 |
| `trang_diem` Bạn có trang điểm thường xuyên không? *(ngữ cảnh, trọng số 0,5)* | 0,50 | 0,40 | 0,40 | 0,45 | **0,25** | 0,40 | 0,40 | 0,40 | 0,40 |
| `cha_xat` Bạn có rửa mặt nhiều lần, chà mạnh hoặc tẩy da chết thường xuyên không? *(ngữ cảnh, trọng số 0,5)* | 0,40 | 0,35 | 0,35 | 0,40 | **0,25** | 0,30 | 0,30 | 0,30 | 0,30 |
| `retinoid` Bạn có đang bôi retinoid (adapalene, tretinoin, retinol) không? *(ngữ cảnh, trọng số 0,5)* | **0,06** | **0,03** | 0,03 | 0,03 | 0,02 | 0,03 | 0,02 | 0,02 | 0,03 |
| `bpo_bha` Bạn có đang dùng benzoyl peroxide, BHA hoặc AHA không? *(ngữ cảnh, trọng số 0,5)* | **0,40** | **0,25** | 0,30 | 0,30 | 0,20 | 0,30 | 0,20 | 0,20 | 0,30 |
| `isotretinoin` Bạn có đang uống isotretinoin (Acnotin, Roaccutane…) không? *(ngữ cảnh, trọng số 0,5)* | 0,08 | 0,03 | 0,03 | 0,03 | 0,03 | 0,03 | 0,03 | 0,03 | 0,03 |
| `tranh_thai` Bạn có đang dùng hoặc vừa ngừng thuốc tránh thai không? *(ngữ cảnh, trọng số 0,5)* | 0,15 | 0,10 | 0,10 | 0,10 | 0,10 | 0,10 | 0,10 | 0,10 | 0,10 |
| `kem_day` Bạn có hay dùng kem nền, kem chống nắng dày hoặc dầu dưỡng da không? *(ngữ cảnh, trọng số 0,5)* | 0,45 | 0,40 | 0,35 | 0,40 | **0,35** | 0,35 | 0,35 | 0,35 | 0,35 |
| `doi_san_pham` Bạn có thêm hoặc đổi sản phẩm bôi mặt trong 4 tuần trước khi nổi mụn không? *(ngữ cảnh, trọng số 0,5)* | 0,35 | 0,30 | 0,30 | **0,30** | 0,35 | 0,30 | 0,15 | 0,15 | 0,40 |
| `seo_cu` Những nốt mụn cũ có để lại sẹo lõm (rỗ) hoặc sẹo lồi không? | **0,55** | 0,10 | 0,20 | **0,03** | 0,05 | 0,03 | 0,03 | 0,03 | 0,10 |
| `do_nen` Ngoài các nốt mụn, má hoặc mũi có đỏ gần như liên tục, kể cả lúc không có mụn không? | 0,15 | 0,10 | 0,10 | **0,85** | **0,90** | 0,05 | 0,05 | 0,05 | 0,30 |
| `mat_kho` Mắt bạn có hay khô, cộm như có cát (không phải do đau mắt đỏ hay dị ứng) không? | 0,25 | 0,25 | 0,25 | 0,25 | **0,50** | 0,25 | 0,25 | 0,25 | 0,25 |
| `noi_thanh_duong` Có chỗ nào các nốt mọc nối nhau thành một đường (theo vết gãi, vết cạo) không? | 0,03 | 0,03 | 0,10 | 0,03 | 0,03 | 0,03 | 0,03 | **0,60** | 0,05 |
| `tri_khong_do` Bạn đã dùng thuốc trị mụn đều đặn từ 2-3 tháng trở lên mà mụn không đỡ hoặc nặng hơn không? | 0,15 | **0,40** | 0,35 | 0,30 | 0,30 | 0,20 | 0,20 | 0,20 | 0,25 |
| `long_moc` Từ khi bôi loại kem đó, lông tơ trên mặt có mọc nhiều và đậm hơn trước không? | 0,05 | 0,05 | 0,05 | **0,35** | 0,05 | 0,05 | 0,05 | 0,05 | 0,05 |
| `long_quap` Ở các nốt vùng cằm, cổ hoặc má dưới, bạn có thấy sợi lông mọc quặp ngược vào trong da không? | 0,05 | 0,05 | 0,50° | 0,05 | 0,05 | 0,05 | 0,05 | 0,05 | 0,05 |

## `vi_tri` Mụn tập trung nhiều nhất ở đâu?

| Trả lời | Trứng cá | Nấm | Nang lông | Corticoid | Rosacea | Mụn kê | Mụn thịt | Mụn cóc | Khác |
|---|---|---|---|---|---|---|---|---|---|
| Trán | **0,20** | **0,45** | 0,10 | 0,15 | 0,07 | 0,08° | **0,21** | 0,22 | 0,15 |
| Má | **0,36** | **0,26** | 0,15 | 0,50 | 0,30 | 0,22° | **0,13** | 0,25 | 0,20 |
| Cằm, quai hàm | **0,29** | **0,21** | 0,65 | 0,15 | 0,06 | 0,03° | **0,01** | 0,28 | 0,20 |
| Quanh mắt | **0,01** | **0,01** | 0,01 | 0,02 | 0,02 | 0,62° | **0,63** | 0,10 | 0,10 |
| Mũi, giữa mặt | **0,14** | **0,07** | 0,09 | 0,18 | 0,55 | 0,05° | **0,02** | 0,15 | 0,35 |

## `thoi_gian` Đợt mụn này xuất hiện bao lâu rồi?

| Trả lời | Trứng cá | Nấm | Nang lông | Corticoid | Rosacea | Mụn kê | Mụn thịt | Mụn cóc | Khác |
|---|---|---|---|---|---|---|---|---|---|
| Dưới 1 tuần | 0,07 | 0,10 | 0,35 | 0,10 | 0,05 | 0,04 | 0,01 | 0,03 | 0,25 |
| 1-4 tuần | 0,18 | 0,35 | 0,35 | 0,35 | 0,12 | 0,16 | 0,02 | 0,17 | 0,30 |
| 1-6 tháng | 0,35 | 0,35 | 0,18 | 0,40 | 0,28 | 0,40 | 0,12 | 0,45 | 0,25 |
| Trên 6 tháng | 0,40 | 0,20 | 0,12 | 0,15 | 0,55 | 0,40 | 0,85 | 0,35 | 0,20 |

## `tuoi` Bạn thuộc nhóm tuổi nào?

| Trả lời | Trứng cá | Nấm | Nang lông | Corticoid | Rosacea | Mụn kê | Mụn thịt | Mụn cóc | Khác |
|---|---|---|---|---|---|---|---|---|---|
| Dưới 13 | 0,04 | 0,03 | 0,06 | 0,02 | 0,01 | 0,20 | 0,02 | 0,30 | 0,12 |
| 13-25 | 0,65 | 0,55 | 0,34 | 0,33 | 0,09 | 0,28 | 0,25 | 0,40 | 0,28 |
| 26-40 | 0,25 | 0,32 | 0,36 | 0,45 | 0,35 | 0,30 | 0,40 | 0,18 | 0,30 |
| Trên 40 | 0,06 | 0,10 | 0,24 | 0,20 | 0,55 | 0,22 | 0,33 | 0,12 | 0,30 |

## `dien_tien` Gần đây mụn đang thế nào? *(ngữ cảnh, trọng số 0,5)*

| Trả lời | Trứng cá | Nấm | Nang lông | Corticoid | Rosacea | Mụn kê | Mụn thịt | Mụn cóc | Khác |
|---|---|---|---|---|---|---|---|---|---|
| Nặng lên | 0,35 | 0,50 | 0,40 | 0,55 | 0,40 | 0,15 | 0,15 | 0,30° | 0,35 |
| Không đổi | 0,40 | 0,30 | 0,30 | 0,30 | 0,40 | 0,70 | 0,75 | 0,50° | 0,40 |
| Đỡ dần | 0,25 | 0,20 | 0,30 | 0,15 | 0,20 | 0,15 | 0,10 | 0,20° | 0,25 |

## Ghi chú từng ô

| Câu hỏi | Loại mụn | Nguồn | Ghi chú |
|---|---|---|---|
| `ngua` | Trứng cá | ITCH2023,MF320 | Các nghiên cứu cho 5,7% đến 40%; lấy giá trị giữa |
| `ngua` | Mụn thịt | SYR61 | 14,8% |
| `nhan_mun` | Trứng cá | ACNE309 | 100% khi bác sĩ khám; hạ vì người dùng tự nhìn |
| `nhan_mun` | Corticoid | SDRR75 | 13% |
| `nhan_mun` | Nấm | MF_MOTA | Nguồn chỉ mô tả |
| `dong_deu` | Nấm | MF_MOTA | Nguồn chỉ mô tả |
| `kem_tron` | Rosacea | ROS424 | 15,6% |
| `kem_tron` | Corticoid | SDRR75 | 100% theo định nghĩa; hạ vì người dùng có thể không biết kem chứa corticoid |
| `ngung_kem` | Corticoid | TSDF_J,SDRR75 | Hai nguồn: 44,5% và 94%; lấy giữa |
| `khang_sinh` | Nấm | PF110,MF320 | Hai nguồn trái nhau: >75% (không có nhóm so sánh) và không khác biệt; để gần trung tính |
| `khang_sinh` | Trứng cá | MF320 | Clindamycin bôi 55,7%, uống 4,8%; bệnh nhân phòng khám nên hạ bớt |
| `mo_hoi` | Trứng cá | ACNE110 | 23,6% |
| `mo_hoi` | Corticoid | SDRR75 | 94% nặng khi nóng; hạ vì nhóm chọn lọc |
| `mo_hoi` | Mụn thịt | SYR61 | 13,1% nặng hơn vào mùa hè |
| `do_bung` | Corticoid | SDRR75 | 93% đỏ nóng mặt, 94% nặng khi nóng; hạ vì nhóm chọn lọc |
| `cao_rau` | Nang lông | PFB_MOTA | Nguồn chỉ mô tả, và chỉ nói về vùng râu |
| `khong_doi` | Mụn kê | MILIA_MOTA | Nguồn chỉ mô tả |
| `hat_trang` | Mụn thịt | SYR61 | Chỉ 1,6% màu trắng, đa số màu da; hạ từ 0,20 |
| `hat_trang` | Mụn kê | MILIA_MOTA | Nguồn chỉ mô tả (định nghĩa) |
| `vi_tri` | Mụn kê | MILIA_MOTA | Nguồn chỉ mô tả |
| `vi_tri` | Mụn thịt | SYR61 | Quy đổi từ tỷ lệ có tổn thương về tổng 1 |
| `vi_tri` | Nấm | MF320 | Trán 83,7%, má 77% (71/92), cằm 54,3%; quy đổi về tổng 1, chừa phần mũi và mắt |
| `vi_tri` | Trứng cá | MF320 | Trán 44,7%, má 80,3%, cằm 63,2%; quy đổi về tổng 1, chừa phần mũi và mắt |
| `dien_tien` | Mụn cóc | WART_MOTA | Mụn cóc có thể tự lặn; số liệu là mụn cóc nói chung ở trẻ em |
| `trang_diem` | Rosacea | ROS_SKIN,ROS_TR | 31,7% (Trung Quốc) và 15% (Thổ Nhĩ Kỳ) |
| `trang_diem` | Mụn kê | UOC_LUONG_NGU_CANH | Hạ về mức chung: chưa có nguồn nối mỹ phẩm với mụn kê |
| `cha_xat` | Rosacea | ROS_SKIN,ROS_TR | Rửa mặt từ 2 lần/ngày 24,4%; tẩy da chết 19,4%; peel 5% |
| `retinoid` | Trứng cá | MF320 | 5,3% đang bôi retinoid khi đến khám |
| `retinoid` | Nấm | MF320 | 2,2% |
| `retinoid` | Nang lông | UOC_LUONG_NGU_CANH | Ước lượng, hạ theo tỉ lệ cùng mức với mụn trứng cá |
| `retinoid` | Corticoid | UOC_LUONG_NGU_CANH | Ước lượng, hạ theo tỉ lệ cùng mức với mụn trứng cá |
| `retinoid` | Rosacea | UOC_LUONG_NGU_CANH | Ước lượng, hạ theo tỉ lệ cùng mức với mụn trứng cá |
| `retinoid` | Mụn kê | UOC_LUONG_NGU_CANH | Ước lượng, hạ theo tỉ lệ cùng mức với mụn trứng cá |
| `retinoid` | Mụn thịt | UOC_LUONG_NGU_CANH | Ước lượng, hạ theo tỉ lệ cùng mức với mụn trứng cá |
| `retinoid` | Mụn cóc | UOC_LUONG_NGU_CANH | Ước lượng, hạ theo tỉ lệ cùng mức với mụn trứng cá |
| `retinoid` | Khác | UOC_LUONG_NGU_CANH | Ước lượng, hạ theo tỉ lệ cùng mức với mụn trứng cá |
| `bpo_bha` | Trứng cá | MF320 | 39,9% đang bôi BPO; chưa có số cho BHA, AHA |
| `bpo_bha` | Nấm | MF320 | 25,0% |
| `kem_day` | Rosacea | ROS_SKIN | Kem nền 34,8% |
| `kem_day` | Mụn kê | UOC_LUONG_NGU_CANH | Hạ về mức chung: chưa có nguồn |
| `doi_san_pham` | Corticoid | TSDF_VN85 | 62,4% đã dùng kem trên 6 tháng nên ít khi là sản phẩm mới trong 4 tuần |
| `seo_cu` | Trứng cá | SMCGES | 52,8% |
| `seo_cu` | Corticoid | TSDF316,TSDF250 | Sẹo teo 1,5%; sẹo trắng 2,8% |
| `do_nen` | Corticoid | TSDF250 | Đỏ da khi khám 85,6% |
| `do_nen` | Rosacea | ROS254 | Đỏ mặt dai dẳng 90,55% |
| `mat_kho` | Rosacea | ROS_EYE | Cộm 53,9% |
| `mat_kho` | Trứng cá | UOC_LUONG | Các lớp khác lấy theo nhóm chứng không rosacea (24,8%) trong cùng nguồn, không phải số đo riêng từng lớp |
| `noi_thanh_duong` | Mụn cóc | FW96 | Koebner 63,5% |
| `tri_khong_do` | Nấm | MF_REV22 | 40,5% từng điều trị không đỡ |
| `tri_khong_do` | Nang lông | UOC_LUONG | Viêm nang lông Gram âm thường gặp ở người uống kháng sinh trị mụn lâu ngày; chưa có tỉ lệ |
| `long_moc` | Corticoid | TSDF250,TSDF316 | Hai nguồn: 62,4% và 6,6%; lấy giữa |

## Nguồn

- `PF110`: Prindaville 2018, 110 ca viêm nang lông do Pityrosporum, JAAD. Ngứa 65% (khi có ghi nhận); hơn 75% có mụn mới điều trị kháng sinh, hạ còn 0,70 vì nhóm bệnh nhân dưới 22 tuổi tại một bệnh viện. https://pubmed.ncbi.nlm.nih.gov/29138059/
- `PF2023`: Tổng quan viêm nang lông Pityrosporum, Arch Dermatol Res 2023. Ngứa 71,7%. https://pubmed.ncbi.nlm.nih.gov/36517586/
- `TSDF200`: 200 bệnh nhân da mặt tổn thương do corticoid bôi (Zenodo 11652808). Ngứa 70%, nóng rát 62%. Ngứa hạ còn 0,60 vì tiêu chuẩn chọn bệnh đã gồm ngứa. https://zenodo.org/records/11652808
- `NRS2010`: National Rosacea Society, khảo sát 1.289 bệnh nhân, 2010. Đỏ bừng 63%, nóng rát 51%, ngứa 41%. https://www.rosacea.org/rosacea-review/2010/summer/new-survey-uncovers-wide-range-of-potential-signs-and-symptoms
- `SCIN`: Google SCIN, tính bằng trọng số nhãn bác sĩ. Đau: trứng cá 0,44, rosacea 0,22 (vùng đầu/cổ). Nóng rát: trứng cá 0,22, nang lông 0,22 (mọi vùng). Làm tròn 0,05. Không dùng cột ngứa vì thiên lệch chọn mẫu. https://github.com/google-research-datasets/scin
- `UOC_LUONG`: Ước lượng của nhóm từ mô tả lâm sàng. CHƯA có số liệu. Cần bác sĩ da liễu hoặc tài liệu xác nhận.
- `ITCH2023`: Ngứa ở mụn trứng cá, 2 nhóm 104 và 202 người, J Clin Med 2023. Ngứa 39,4% và 40,1%. https://pmc.ncbi.nlm.nih.gov/articles/PMC10299123
- `MF320`: Paichitrojjana 2022, 320 ca mụn ở Thái Lan: 92 có Malassezia, 228 không. So sánh trong cùng nghiên cứu (nấm / không nấm): ngứa 35,9% / 5,7%; trán 83,7% / 44,7%; kháng sinh uống 4,4% / 4,8%; clindamycin bôi 39,1% / 55,7%; BPO bôi 25,0% / 39,9%; retinoid bôi 2,2% / 5,3%. https://pmc.ncbi.nlm.nih.gov/articles/PMC9749417
- `ACNE309`: 309 ca mụn trứng cá, Ấn Độ, IJDVL. Nhân đóng ở tất cả bệnh nhân (bác sĩ khám). https://ijdvl.com/?p=13761
- `ACNE110`: 110 ca mụn trứng cá trên 25 tuổi, Ấn Độ. Nặng hơn sau đổ mồ hôi 23,6%. https://pmc.ncbi.nlm.nih.gov/articles/PMC6052742
- `SDRR75`: 75 ca viêm da giống rosacea do corticoid, Baghdad, 2013. Đỏ nóng mặt 93%, nặng khi nóng 94%, bùng phát khi ngừng 94%, nhân mụn 13%. Nhóm đã chọn lọc ca giống rosacea nên số bị cao. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3654273/
- `TSDF_J`: 200 người dùng sai corticoid trên mặt, J Dermatol Case Rep 2017. 89/200 (44,5%) bị đỏ, rát, ngứa khi ngừng. https://pmc.ncbi.nlm.nih.gov/articles/PMC5439689
- `SYR61`: 61 ca mụn thịt, Hàn Quốc. Mí mắt 70,5%, trán 23,0%, má 14,8%; ngứa 14,8%; nặng hơn vào mùa hè 13,1%; màu trắng 1,6%. https://pmc.ncbi.nlm.nih.gov/articles/PMC2628001/
- `ROS424`: Korean J Dermatol 2012, 66/424 ca rosacea có tiền sử bôi corticoid. 15,6%. Tác giả gọi 66 ca này là rosacea DO corticoid. Chỉ đọc được qua kết quả tìm kiếm, trang gốc chặn truy cập tự động. https://search.bvsalud.org/gim/resource/en/wpr-22681
- `MF_MOTA`: Tổng quan mụn nấm, J Fungi 2025. CHỈ MÔ TẢ: "monomorphic, pruritic, and devoid of comedones". https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12471122/
- `MILIA_MOTA`: Mụn kê, Patient.info và PCDS. CHỈ MÔ TẢ: "may clear in a few weeks or persist for months or longer"; thường quanh mắt. https://patient.info/doctor/milia
- `PFB_MOTA`: Viêm nang lông giả vùng râu, MSD Manual. CHỈ MÔ TẢ: "typically results from shaving". https://www.merckmanuals.com/professional/dermatologic-disorders/hair-disorders/pseudofolliculitis-barbae
- `UOC_LUONG_NGU_CANH`: Ước lượng của nhóm cho câu bổ sung ngữ cảnh (tình trạng, thói quen, sản phẩm), 26/12/2026. Chưa có nguồn số liệu, cần chuyên gia duyệt. Chỉ hỏi trên màn chụp ảnh, không hỏi trong hội thoại; trọng số 0,5 để nhiều câu yếu không lấn át ảnh và câu hỏi có nguồn.
- `MF_REV22`: Green 2022, tổng quan hệ thống 15 nghiên cứu, 1.238 ca viêm nang lông Malassezia. Ngực 70,0%; lưng/vai 69,2%; ngứa 71,7%; từng điều trị (kháng sinh, corticoid...) không đỡ 40,5% (N=802). https://pmc.ncbi.nlm.nih.gov/articles/PMC9750048
- `SMCGES`: SMCGES 2025, 3.504 ca mụn ở người trẻ gốc Hoa, Singapore và Malaysia (PMID 40527305). Có sẹo 52,8%; nhân mụn 95,7%. https://pubmed.ncbi.nlm.nih.gov/40527305/
- `ROS254`: 254 ca rosacea ngoại trú, Côn Minh, Trung Quốc, J Cosmet Dermatol 2021 (PMID 33655687). Đỏ bừng 91,73%; đỏ mặt dai dẳng 90,55%; giãn mạch 83,07%; nữ:nam 5,68:1. https://pubmed.ncbi.nlm.nih.gov/33655687/
- `ROS_EYE`: Ozturk 2021, triệu chứng mắt ở 76 người rosacea và 113 người chứng, Int Ophthalmol (bài tóm tắt trên The Hospitalist). Cộm như có dị vật 53,9% so với 24,8%; khô mắt 46,1% so với 10,6%. Chưa đọc được bài gốc. https://blogs.the-hospitalist.org/content/dryness-conjunctival-telangiectasia-among-ocular-symptoms-common-rosacea
- `FW96`: Masatkar 2018, 96 ca mụn cóc phẳng, IJDVL. Mặt 76%; hiện tượng Koebner (nốt mọc thành đường theo vết xước) 63,5%; không triệu chứng 79,2%. https://ijdvl.com/?p=4415
- `TSDF250`: Goel 2024, 250 ca da mặt tổn thương do corticoid bôi, Ấn Độ. Khám: đỏ da 85,6%, giãn mạch 51,2%, rậm lông 62,4%, nhân mụn 8%; sẹo trắng 2,8% (lý do đến khám). Phần lớn là nữ dùng để trị nám, làm trắng. https://pmc.ncbi.nlm.nih.gov/articles/PMC11680711
- `TSDF316`: Jain 2020, 316 người dùng corticoid bôi mặt, Ấn Độ. Đỏ/giãn mạch 21,2%; rậm lông 6,6%; sẹo teo 1,5%. https://pmc.ncbi.nlm.nih.gov/articles/PMC7247645
- `TSDF_VN85`: Huỳnh Văn Bá 2024, 85 ca viêm da mặt lệ thuộc corticoid, Cần Thơ, Tạp chí Y học Cộng đồng. Dùng để trị nám 44,7%; dùng trên 6 tháng 62,4%. https://tapchiyhcd.vn/index.php/yhcd/article/download/1199/461/578
- `ROS_SKIN`: Huang 2020, thói quen chăm sóc da ở 1.245 ca rosacea và 1.538 người chứng, Trung Quốc, PLoS One. Trang điểm từ 3 lần/tuần 31,7% (chứng 22,2%); rửa mặt bằng sữa rửa mặt từ 2 lần/ngày 24,4% (chứng 12,2%); tẩy da chết 19,4%; kem nền 34,8% (chứng 32,4%). https://pmc.ncbi.nlm.nih.gov/articles/PMC7185582/
- `ROS_TR`: Nghiên cứu bệnh-chứng thói quen chăm sóc da ở 100 ca rosacea, Thổ Nhĩ Kỳ 2024. Trang điểm 15% (chứng 36%); peel 5% (chứng 14%); từng dùng corticoid 16%. https://pmc.ncbi.nlm.nih.gov/articles/PMC10861432/
- `WART_MOTA`: Mụn cóc do virus, DermNet. CHỈ MÔ TẢ, cho mụn cóc nói chung ở trẻ em: "50% of warts disappear within six months". https://dermnetnz.org/topics/viral-wart
- `PFB_REV_MOTA`: Tổng quan viêm nang lông giả vùng râu, 2019. CHỈ MÔ TẢ: "Linear hair growth in the skin may also be seen". https://pmc.ncbi.nlm.nih.gov/articles/PMC6585396/
