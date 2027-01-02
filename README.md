# acne-track-chatbot

Trợ lý AI nhận diện và theo dõi các loại mụn trên khuôn mặt. Người dùng chụp ảnh mặt bằng điện thoại, trò chuyện với trợ lý và nhận một nhận định **mang tính tham khảo**, kèm theo dõi diễn tiến qua nhiều ngày.

> ⚠️ Kết quả của hệ thống chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ. Hệ thống luôn khuyến nghị người dùng đến khám bác sĩ da liễu.

## Hệ thống gồm những gì

| Module | Chức năng | Phụ trách |
|---|---|---|
| Thị giác – M1, M2 | Phát hiện và đếm tổn thương theo vùng mặt; phân độ mụn trứng cá (Hayashi + ConvNeXt) | Thọ |
| Thị giác – M3 | Phân loại 8 loại mụn + "khác"; Conformal Prediction | Khang |
| Theo dõi diễn tiến | Căn chỉnh ảnh giữa các ngày, xác định cải thiện / ổn định / không đáp ứng / xấu đi | Khang |
| Hội thoại và an toàn | Hỏi chủ động theo Information Gain, cờ đỏ, RAG phác đồ Bộ Y tế, bộ lọc đầu ra | Khoa |
| Web | Cổng chất lượng ảnh, backend FastAPI, frontend, tích hợp, deploy | Phúc |

![Workflow tổng thể](docs/workflows/hinh-1-workflow-tong-the.png)

## Tài liệu

- **[Kế hoạch & Phân công Hackathon v2 (02/01/2027)](docs/hackathon-2027/README.md)** — Kiến trúc B2C + Widget B2B + Lá chắn Kem Trộn, hợp đồng JSON và bảng chia việc riêng từng thành viên:
  [Phúc (Web/B2B)](docs/hackathon-2027/phuc-web.md) ·
  [Khoa (INCI/RAG)](docs/hackathon-2027/khoa-inci-rag.md) ·
  [Thọ (M1/M2 PIE-PIH)](docs/hackathon-2027/tho-vision-m1-m2.md) ·
  [Khang (M3/Tracking)](docs/hackathon-2027/khang-m3-tracking.md)
- [Dữ liệu, phương pháp và phân công công việc](docs/phan-cong-va-du-lieu.md): link tải dữ liệu công khai, đánh giá mức đầy đủ, phương pháp cho từng phần, nhiệm vụ, output và danh sách tự kiểm thử của từng người.
- [Thuyết minh đề tài (Word)](docs/thuyet-minh.docx)
- Sơ đồ workflow:
  [tổng thể](docs/workflows/hinh-1-workflow-tong-the.png) ·
  [thị giác](docs/workflows/hinh-2-workflow-thi-giac.png) ·
  [hội thoại](docs/workflows/hinh-3-workflow-hoi-thoai.png) ·
  [theo dõi](docs/workflows/hinh-4-workflow-theo-doi.png) ·
  [trả lời an toàn](docs/workflows/hinh-5-workflow-tra-loi-an-toan.png)

## Cấu trúc thư mục dự kiến

Thọ tạo các thư mục code ở việc TH1.

```
data/        # script tải và chuẩn bị dữ liệu (không commit ảnh)
vision/      # M1, M2, M3, conformal, model service
dialogue/    # hội thoại, cờ đỏ, RAG, bộ lọc đầu ra
tracking/    # căn chỉnh ảnh, so sánh diễn tiến
backend/     # FastAPI, cổng chất lượng ảnh
frontend/    # giao diện web
docs/        # tài liệu, sơ đồ
```

## Chạy bản web trên máy cá nhân

Dùng Python 3.12, Node.js 22.12 trở lên và uv. Từ thư mục dự án trên Windows, chạy lần lượt các lệnh sau để thử với ảnh minh họa.

```powershell
uv venv --python 3.12 --allow-existing
uv pip install -r backend/requirements-demo.txt
.venv/Scripts/python.exe -m tracking.download_models
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
$env:ACNE_MODE = "demo"
.venv/Scripts/python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Mở [AcneTrack](http://127.0.0.1:8000). Ở chế độ demo, cổng kiểm tra ảnh chạy thật và dữ liệu phân tích là minh họa. Dùng nút **Dùng ảnh mẫu** để thử. Chỉ lưu khi người dùng xác nhận.

Xem [cấu hình mô hình, Docker và API](backend/README.md), [hướng dẫn React](frontend/README.md), [bảng tích hợp và kiểm thử](docs/SWARM.md), [hồ sơ tổng hợp](docs/bao-cao-tong-hop.md) và [việc bàn giao mô hình](docs/ban-giao-mo-hinh.md).

## Chạy bản đầy đủ bằng Docker (model thật, có người tư vấn)

Mọi thành viên làm theo mục này thì chạy cùng một bản: cùng code, cùng trọng số (kiểm tra bằng SHA-256), cùng thư viện
trong Docker. Chỉ cần Git và Docker Desktop, không cần cài Python hay Node. Docker nên có ít nhất 10 GB RAM và 15 GB đĩa trống.

**Lần đầu**, chạy bằng PowerShell trong thư mục repo. Trọng số khoảng 3,1 GB, không cần tài khoản Kaggle:

```powershell
# 1. Trọng số nhận diện (M1, M2, M3, MediaPipe)
$kg = "https://www.kaggle.com/api/v1/datasets/download/tranminhtho/acne-track-models"
curl.exe -fL --create-dirs -o models/SHA256SUMS.txt "$kg/SHA256SUMS.txt"
foreach ($line in Get-Content models/SHA256SUMS.txt) {
  $sha, $name = -split $line
  curl.exe -fL --create-dirs -o "models/$name" "$kg/$($name.Replace('/', '%2F'))"
  if ((Get-FileHash "models/$name").Hash -ne $sha) { Write-Warning "Sai hoặc thiếu: $name, tải lại" }
}

# 2. Model của người tư vấn (Qwen3-4B gốc, 2,5 GB)
$qwen = "models/qwen3-4b-base/Qwen3-4B-Q4_K_M.gguf"
curl.exe -fL --create-dirs -o $qwen https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
if ((Get-FileHash $qwen).Hash -ne "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5") { Write-Warning "Sai tệp Qwen, tải lại" }

# 3. Cấu hình của máy này (.env không lên GitHub)
Set-Content .env -Encoding ascii -Value "ACNE_MODE=real", "COMPOSE_PROFILES=advisor"

# 4. Chạy
docker compose up -d --build --no-deps app advisor
```

Mở http://127.0.0.1:8000. Kiểm tra bằng `curl.exe http://127.0.0.1:8000/api/health`: phải thấy `"mode":"real"` và `m1_m2`, `m3`,
`advisor` đều là `"that"`. `"reader":"tat"` là bình thường, vì các lệnh trên chưa bật bộ đọc chữ tự do.

**Mỗi lần có code mới:**

```powershell
git switch main
git pull
docker compose up -d --build --no-deps app advisor
```

Bỏ `--build` thì Docker vẫn chạy bản cũ. Dừng: `docker compose down`. Ảnh và lịch sử nằm ở `backend/data/` trên từng máy, không đồng bộ
giữa các thành viên.

**Bật thêm bộ đọc chữ (tùy chọn, thêm khoảng 4 GB RAM):** tải model của Khoa vào `models/qwen3-4b-v2/` theo bước 2 và 3 của mục
[Chạy test trên máy khác](#chạy-test-trên-máy-khác), rồi chạy `docker compose up -d --build`. Chưa có tệp này thì phải giữ `--no-deps app advisor`.

## Cài đặt môi trường huấn luyện

Cần Python 3.12 và GPU NVIDIA (driver ≥ 570).

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt --index-strategy unsafe-best-match
```

Có thể dùng `pip install -r requirements.txt` thay cho uv. Cách tải dữ liệu, train và đánh giá M1, M2 xem trong [vision/README.md](vision/README.md).

## Chạy test trên máy khác

Code ở GitHub. Trọng số **không** ở GitHub vì file nặng. Nhóm để ở 2 dataset Kaggle, chỉ dùng cho học thuật (mô hình học từ ACNE04), không dùng thương mại:

- **M1, M2, loại tổn thương, M3, MediaPipe:** https://www.kaggle.com/datasets/tranminhtho/acne-track-models (Thọ quản lý, đang mở công khai)
- **Model đọc chữ:** https://www.kaggle.com/datasets/phannhatdangkhoa/acne-reader-qwen3-4b-model (Khoa quản lý, riêng tư: xin Khoa thêm tài khoản Kaggle vào mục Sharing)

1. Cài môi trường như mục trên. Máy không có GPU: bỏ dòng `--extra-index-url ...cu128` trong `requirements.txt` trước khi cài.
2. Tạo token ở kaggle.com → Settings → API Tokens → Generate New Token, lưu token vào `%USERPROFILE%\.kaggle\access_token`.
3. Tải trọng số, rồi kiểm tra SHA-256:

```powershell
kaggle datasets download tranminhtho/acne-track-models -p models --unzip          # M1, M2, loại tổn thương, M3, MediaPipe
kaggle datasets download phannhatdangkhoa/acne-reader-qwen3-4b-model -p models/qwen3-4b-v2 --unzip   # model đọc chữ (Khoa)
python -m vision.install_models --from-dir models
```

4. Chạy test: `pytest -q -rs` và `pytest -q dialogue/tests`. Thiếu trọng số thì test vẫn qua, chỉ bỏ qua các test cần
   trọng số; `python -m vision.install_models` cho biết test nào sẽ bị bỏ qua.
5. Chạy cả sản phẩm: `docker compose up -d --build` với `ACNE_MODE=real` và `ACNE_ENABLE_EVALUATION=1` trên máy thử riêng, rồi `python -m vision.e2e_backend --url http://127.0.0.1:8000`.
   Chưa có ACNE04 trong `data/processed/` thì phần ảnh ACNE04 tự bỏ qua.

GitHub Actions ([.github/workflows/tests.yml](.github/workflows/tests.yml)) chạy lint và test trên máy sạch, không có
trọng số, mỗi lần push.

## Nhóm

Thọ · Khang · Khoa · Phúc

## Giấy phép dữ liệu

ACNE04, DermNet và một số bộ dữ liệu khác chỉ được dùng cho mục đích học thuật. Không commit ảnh dữ liệu lên repo; chỉ commit script tải.
