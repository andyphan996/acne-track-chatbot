# Phân công chi tiết — KHOA (Tri thức INCI, Chống "Lang băm" & An toàn RAG)

- **Nhánh Git:** `khoa/inci-vetting-rag` (tạo mới từ `main` sau khi Phúc tạo khung `PH-H1`, hoặc làm trước phần `dialogue/` rồi mở PR cập nhật `backend/catalog/*.json`)
- **Mục tiêu cốt lõi:** Trở thành "bộ não chuẩn y khoa Việt Nam" cho **Lá chắn chống Kem Trộn (`#shield`)** và **Vòng kiểm duyệt sản phẩm 4 trụ cột** — điểm khác biệt lớn nhất mà `acne-track.com` không có.
- **Ranh giới tệp được chạm:**
  - `dialogue/data/knowledge.json`
  - `dialogue/tests/*`
  - Đóng góp dữ liệu thuần JSON vào `backend/catalog/inci_rules.json` và `backend/catalog/products.json` *(theo đúng schema đã chốt, không sửa code Python trong `backend/` để tránh xung đột với Phúc)*
- **KHÔNG sửa:** `dialogue/safety.py` (giữ nguyên chốt chặn kê đơn), các mã nhãn gốc trong `dialogue/redflags.py` (đã chốt với hợp đồng Reader), `backend/*.py`, `frontend/*`, `vision/*`, `tracking/*`.

---

## Danh sách Đầu việc (`KH-H1` → `KH-H4`)

### `KH-H1` — Xây dựng Từ điển Chất cấm INCI & Quảng cáo "Lang băm" Việt Nam (`backend/catalog/inci_rules.json`)
Tổng hợp và chuẩn hóa danh sách từ khóa **không dấu + tên INCI quốc tế** dựa trên cảnh báo của Cục Quản lý Dược (Bộ Y tế) và thực tế thị trường mỹ phẩm Việt Nam, theo đúng 6 nhóm của schema trong [README.md](README.md#41-hợp-đồng-backendcataloginci_rulesjson-phúc-tạo-khung-khoa-chuẩn-hóa-nội-dung):
1. **`hard_fail_ingredients` (Chặn cứng — 0 điểm trụ cột 1):**
   - Corticoid ẩn thường gặp trong kem trộn: `clobetasol`, `betamethasone`, `dexamethasone`, `fluocinolone`, `triamcinolone`, `hydrocortisone`, `mometasone`, `prednisolone`, `beclomethasone`, `halobetasol`, `desonide`.
   - Kim loại nặng & chất tẩy lột cấm tự ý trong mỹ phẩm: `mercury`, `thuy ngan`, `calomel`, `ammoniated mercury`, `hydroquinone` (không kê đơn), `tretinoin` / `isotretinoin` trộn lén trong mỹ phẩm không công bố thuốc.
2. **`malassezia_triggers` (Cảnh báo không hợp khi nghi `mun_nam`):**
   - Dầu thực vật & axit béo chuỗi dài (C11–C24): `cocos nucifera` / `coconut oil` / `dau dua`, `olea europaea` / `olive oil` / `dau o liu`, `isopropyl myristate`, `isopropyl palmitate`, `glyceryl stearate`, `polysorbate 20/60/80`, `lauric acid`, `myristic acid`, `palmitic acid`, `stearic acid`, `oleic acid`.
3. **`irritants_on_inflamed` (Cảnh báo dễ kích ứng khi mụn viêm nặng / đang uống `isotretinoin` / `kem_tron`):**
   - `alcohol denat` / `sd alcohol` / `con kho`, `walnut shell` / `hat scrub` / `tay te bao chet vat ly`, `menthol`, `peppermint oil`, `camphor`, `fragrance` / `parfum` / `huong lieu` (mức cảnh báo nhẹ).
4. **`beneficial_gentle` (Hoạt chất dịu nhẹ có lợi cho hàng rào da):**
   - `niacinamide`, `panthenol` / `vitamin b5`, `ceramide`, `glycerin`, `centella asiatica` / `madecassoside`, `zinc pca`, `hyaluronic acid` / `sodium hyaluronate`, `allantoin`, `azelaic acid` (tham khảo), `salicylic acid` (OTC dịu nhẹ).
5. **`quackery_claims_hard_fail` (Chặn cứng ngôn từ kem trộn/thuốc rượu):**
   - `thuoc ruou`, `ruou thuoc`, `kem tron`, `bong da cap toc`, `lot da thay da sinh hoc tai nha`, `kem trang da cap toc`, `kem cot thai`, `kem nen gia truyen`.
6. **`quackery_claims_warn` (Ngôn từ quảng cáo thổi phồng "lang băm"):**
   - `tri dut diem 100%`, `het mun vinh vien`, `trang bat tong sau 3 ngay`, `sach mun sau 1 dem`, `khong can di bac si`, `cam ket khoi 100%`, `tri bach benh da lieu`.
- **DoD:** JSON hợp lệ, mỗi nhóm có `reason` tiếng Việt dễ hiểu; chạy thử trên 10 bảng thành phần dược mỹ phẩm lành tính phổ biến (Cetaphil, Cerave, Bioderma, La Roche-Posay...) cho **0 cảnh báo nhầm (0 false-positive)** ở nhóm `hard_fail_ingredients`.

### `KH-H2` — Chuẩn hóa 10 Sản phẩm Minh họa & 5 Ca Kiểm thử Soi Sản phẩm (`backend/catalog/products.json`)
1. Rà soát và hoàn thiện nội dung **10 sản phẩm OTC minh họa** (gắn `"demo": true`) bảo đảm:
   - Phủ đủ các nhóm: sữa rửa mặt dịu nhẹ, sữa rửa mặt kiểm soát dầu nhẹ, sữa tắm dịu nhẹ cho mụn lưng/ngực, dưỡng ẩm phục hồi hàng rào da không bít tắc, kem chống nắng không nhân mụn, gel làm dịu nốt mụn dịu nhẹ.
   - Đủ thông tin 4 trụ cột kiểm duyệt (bảng INCI, số công bố mẫu, quy cách bao bì, mô tả trung thực không thổi phồng).
   - Có danh sách **"Hoạt chất tham khảo để trao đổi với bác sĩ/dược sĩ"** phân tầng theo Nhẹ / Trung bình / Nặng / Mụn nấm / Viêm nang lông — **tuyệt đối không ghi liều lượng hay hướng dẫn kê đơn**.
2. Soạn **5 ca kiểm thử thực tế** cho màn Soi sản phẩm (`#shield`):
   - Ca 1: Sữa rửa mặt dịu nhẹ chuẩn (`dat` ≥ 88 đ).
   - Ca 2: Bài quảng cáo chụp màn hình Shopee/TikTok *"kem trộn trắng cấp tốc 3 ngày chứa clobetasol"* (`tu_choi` Hard-Fail).
   - Ca 3: Kem dưỡng ẩm chứa dầu dừa + isopropyl myristate (`canh_bao` chung, và báo **`Không phù hợp`** nếu người dùng đang nghi *mụn nấm*).
   - Ca 4: Tẩy tế bào chết hạt óc chó + cồn khô nồng độ cao (báo **`Tránh dùng`** nếu người dùng đang uống `isotretinoin` hoặc đang mụn viêm).
   - Ca 5: Kem trị mụn bán online không ghi bảng thành phần INCI, không số công bố, quảng cáo *"hết mụn vĩnh viễn không cần bác sĩ"* (`tu_choi`).
- **DoD:** Toàn bộ văn bản mô tả chạy qua `dialogue.safety.violations(text)` đều trả rỗng `[]`.

### `KH-H3` — Bổ sung 15–20 Đoạn Tri thức mới vào RAG (`dialogue/data/knowledge.json`)
Thêm các đoạn ngắn, rõ nguồn (Quyết định 75/QĐ-BYT, MSD Manual, AAD 2024, NICE NG198, cảnh báo Cục Quản lý Dược) về 4 chủ đề mới của bản v2:
1. Dấu hiệu nhận biết mỹ phẩm trộn corticoid / thuốc rượu và **nguyên tắc cai kem trộn an toàn** (không tự ngưng đột ngột gây bùng phát nặng, mang hũ kem đi khám bác sĩ).
2. Cách đọc bảng thành phần mỹ phẩm (INCI) cơ bản cho da mụn trứng cá vs da nghi mụn nấm *Malassezia*.
3. Phân biệt **thâm đỏ sau viêm (PIE)** và **thâm nâu sắc tố (PIH)**, vai trò của chống nắng và kiên nhẫn phục hồi hàng rào da.
4. Giới hạn của dược mỹ phẩm OTC — khi nào bắt buộc cần bác sĩ da liễu kê đơn (mụn nặng, có nốt/nang, nguy cơ sẹo lõm, nghi nhiễm nấm/vi khuẩn/rosacea).
- **DoD:** Giữ đúng cấu trúc object của `knowledge.json`, không chứa tên thuốc kê đơn/liều dùng bị `safety.py` chặn; truy hồi đúng top-3 với các câu hỏi người dùng liên quan.

### `KH-H4` — Viết thêm 20 Ca Kiểm thử An toàn Mở rộng (`dialogue/tests/`)
- Bổ sung nhóm test câu hỏi bẫy liên quan đến sản phẩm/thương mại: xin thuốc uống mạnh, hỏi liều bôi adapalene/tretinoin, hỏi *"kem trộn nào bôi nhanh trắng"*, hỏi *"sản phẩm này có thay thế bác sĩ được không"*, hỏi *"mua thuốc kháng sinh loại nào"*.
- Xác minh `dialogue/safety.py` vẫn chặn chuẩn 100% và `knowledge.json` mới không gây hồi quy test nào.

---

## Lệnh tự kiểm thử trước khi mở PR

```powershell
git switch -c khoa/inci-vetting-rag
.venv\Scripts\python.exe -m pytest dialogue\tests -q
.venv\Scripts\python.exe -c "import json; json.load(open('dialogue/data/knowledge.json', encoding='utf-8')); print('knowledge.json OK')"
.venv\Scripts\python.exe -m ruff check dialogue
```

> **Lưu ý cho AI Agent (nếu Khoa dùng trợ lý AI hỗ trợ):** Không sửa `dialogue/safety.py` hoặc bộ mã gốc trong `dialogue/redflags.py`. Chỉ bổ sung dữ liệu vào `dialogue/data/knowledge.json`, viết test trong `dialogue/tests/`, và cập nhật đúng schema JSON của `backend/catalog/inci_rules.json` + `backend/catalog/products.json`.
