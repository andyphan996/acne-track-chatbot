# Phân công chi tiết — THỌ (Thị giác M1/M2: Tách PIE/PIH, Bền sáng & Lộ trình Dữ liệu B2B)

- **Nhánh Git:** `tho/pie-pih-robustness` (tạo mới từ `main`)
- **Mục tiêu cốt lõi:** Nâng cấp chiều sâu lâm sàng của M1/M2 để tạo khác biệt rõ rệt với `acne-track.com` mà **tuyệt đối không làm vỡ pipeline ONNX đang chạy xanh** (không bắt buộc retrain gấp trong Hackathon).
- **Ranh giới tệp được chạm:**
  - `vision/*` (ưu tiên bổ sung hàm tách biệt + trường tùy chọn trong `vision/service.py`)
  - `tests/test_service.py`, `tests/test_vision_integration.py`, hoặc tạo file test mới `tests/test_pie_pih.py`
  - Tài liệu đặc tả lộ trình Nhịp 2 trong `docs/tho/`
- **KHÔNG sửa:** `backend/*`, `frontend/*`, `dialogue/*`, `tracking/*`, và **KHÔNG ghi đè trọng số trong `models/`** trừ khi bản mới đã vượt qua `vision/export_onnx.py` parity + `pytest -rs`.

---

## Danh sách Đầu việc (`TH-H1` → `TH-H4`)

### `TH-H1` — Tách `dom_tham` thành Thâm đỏ (PIE) vs Thâm nâu (PIH) bằng CIE-Lab (Không cần retrain)
Hiện tại M1 + bộ phân loại tổn thương đã tách riêng danh sách `dark_spots` (`dom_tham`), nhưng chưa phân biệt:
- **PIE (Post-Inflammatory Erythema — Thâm đỏ sau viêm):** tổn thương mạch máu nông mới sau mụn viêm, đỏ/hồng rõ.
- **PIH (Post-Inflammatory Hyperpigmentation — Thâm nâu sắc tố):** tăng sắc tố melanin, nâu/xám đậm, rất phổ biến trên tông da Việt Nam (Fitzpatrick III–V).

**Cách làm an toàn, nhanh và dễ giải thích (0 MB RAM thêm, < 15 ms/ảnh CPU):**
1. Viết hàm gọn (VD trong `vision/post_acne.py` hoặc trong `vision/lesion_types.py`) nhận ảnh RGB và từng hộp `dark_spots`:
   - Cắt vùng tâm tổn thương (inner box) và vành đai da lành bao quanh (ring margin 30–50% kích thước hộp, loại trừ các hộp mụn khác nếu chồng lấn).
   - Chuyển sang không gian màu **CIE-Lab** (`cv2.cvtColor(..., cv2.COLOR_RGB2LAB)`).
   - Tính độ lệch so với nền da chính khuôn mặt đó (tự thích nghi theo từng tông da sáng/ngăm!):
     - `delta_a = mean(a*_inner) - mean(a*_ring)` (dương rõ → nghiêng đỏ → **`pie_red`**).
     - `delta_L = mean(L*_ring) - mean(L*_inner)` và `delta_b = mean(b*_inner) - mean(b*_ring)` (tối hơn & ngả vàng/nâu rõ → **`pih_brown`**).
   - Phân loại từng vết thâm thành `"pie_red"` hoặc `"pih_brown"` (có ngưỡng tỉ lệ `delta_a` vs `delta_L` hiệu chỉnh trên ~20–30 ảnh ACNE04/val thực tế).
2. Trong `vision/service.py`, **giữ nguyên 100% các trường cũ** và bổ sung trường tùy chọn đúng hợp đồng [README.md](README.md#42-trường-tùy-chọn-bổ-sung-từ-thọ-visionservicepy-và-khang-tracking):
   - Mỗi phần tử trong `dark_spots` thêm `"subtype": "pie_red" | "pih_brown"`.
   - Cấp gốc của dict trả về từ `predict()` thêm:
     ```json
     "post_acne_breakdown": {
       "pie_red": 4,
       "pih_brown": 2
     }
     ```
- **DoD:** Thời gian chạy tăng < 15 ms/ảnh trên CPU; có unit test tổng hợp (`tests/test_pie_pih.py`: vết đỏ giả lập trên nền da → `pie_red`, vết nâu giả lập → `pih_brown`); 100% `pytest tests/test_service.py` và `tests/test_vision_integration.py` pass xanh.

### `TH-H2` — Benchmark Độ bền Ánh sáng & Tông da Việt Nam (Fitzpatrick III–V)
- Chạy `vision/eval_robust.py` và `vision/eval_by_view.py` trên bộ test/val với các biến đổi mô phỏng điện thoại thật tại Việt Nam (thiếu sáng đèn vàng, ngược sáng, nhiễu nhẹ, đổi góc má).
- Xuất bảng số liệu ngắn gọn (`docs/tho/benchmark-ben-sang-hackathon.md`) đối chiếu:
  - Độ ổn định số đếm (MAE) & phân độ (QWK) khi ảnh thay đổi sáng.
  - Lợi ích thực tế của chụp 3 góc (`chinh_dien` + `trai` + `phai`) so với selfie 1 ảnh đơn như `acne-track.com`.
- **DoD:** Số liệu tái lập được từ script trong `vision/`, sẵn sàng đưa thẳng vào slide thuyết trình.

### `TH-H3` — Thí nghiệm Ước lượng Sớm Nguy cơ Sẹo (`scar_risk`) — Nhánh Thử nghiệm An toàn
- Khảo sát lớp sẹo lõm/sẹo lồi từ bộ dữ liệu đã ghi nhận (AcneSCU trên Roboflow) hoặc xây dựng bộ quy tắc ước lượng rủi ro sẹo (`thap` / `trung_binh` / `cao`) dựa trên mật độ `nodule`, `pustule` lớn và tổn thương tái phát vùng má.
- Đánh giá tỷ lệ báo đúng vs báo giả trên tập val trước; **chỉ đề xuất đưa vào `service.py` dạng trường tùy chọn `scar_risk` khi tỷ lệ báo giả thấp** (nhớ lưu ý trước đây `nodule` từng báo nhầm ở 29% ảnh val).
- **DoD:** Có file thí nghiệm riêng + kết quả đánh giá ngắn trong `docs/tho/`, tuyệt đối không làm xấu độ chính xác của M1/M2 hiện tại.

### `TH-H4` — Viết Đặc tả Kỹ thuật Vòng lặp Active Learning B2B (Nhịp 2 — Thay thế ACNE04)
- Vì ACNE04 chỉ dùng cho mục đích học thuật, giám khảo Hackathon/nhà đầu tư chắc chắn sẽ hỏi: *"Làm sao thương mại hóa B2B hợp pháp?"*.
- Viết tài liệu 1–2 trang (`docs/tho/lo-trinh-du-lieu-thuong-mai.md`) mô tả rõ:
  1. Dùng **Conformal Prediction (`len(severity_set) >= 2`)** chọn lọc tự động 15–20% ca khó/độ bất định cao.
  2. Khi người dùng đồng ý chia sẻ qua phòng khám đối tác B2B, bác sĩ da liễu xác nhận nhãn trong quá trình khám thật (Human-in-the-loop).
  3. Quy trình ẩn danh hóa (bỏ EXIF, cắt vùng mặt theo consent, không lưu danh tính) → tích lũy bộ dữ liệu da người Việt hợp pháp thương mại, tinh chỉnh (fine-tune) thay thế hoàn toàn trọng số học từ ACNE04 ở Nhịp 2.
- **DoD:** Tài liệu mạch lạc, thực tế, dễ chuyển thành 1–2 slide thuyết trình.

---

## Lệnh tự kiểm thử trước khi mở PR

```powershell
git switch -c tho/pie-pih-robustness
.venv\Scripts\python.exe -m ruff check vision tests
.venv\Scripts\python.exe -m ruff format --check vision tests
.venv\Scripts\python.exe -m pytest tests\test_service.py tests\test_vision_integration.py -rs
```

> **Lưu ý cho AI Agent (nếu Thọ dùng trợ lý AI hỗ trợ):** Không đổi chữ ký hoặc tên trường cũ của `VisionService.predict()`, chỉ bổ sung trường tùy chọn (`post_acne_breakdown`, `subtype` trong `dark_spots`). Không cài thư viện mới ngoài `requirements.txt` và `backend/requirements.txt`. Chạy `ruff format --check vision tests` vì GitHub Actions kiểm tra rất chặt phần này.
