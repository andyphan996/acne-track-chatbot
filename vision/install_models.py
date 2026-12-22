"""Cài trọng số cho máy mới và cho biết test nào sẽ chạy thật, test nào sẽ bị bỏ qua.

Trọng số không nằm trên GitHub (nặng, và ACNE04 chỉ dùng cho học thuật). Nhóm giữ chúng ở nơi riêng
(ví dụ Drive của nhóm), tải về rồi chạy:

    python -m vision.install_models --zip tho-models.zip --m3 m3.onnx
    python -m vision.install_models --from-dir models   # sau khi tải gói Kaggle vào models/
    python -m vision.install_models            # chỉ kiểm tra, không cài gì

Gói Kaggle riêng tư của nhóm (cần được chia sẻ quyền xem và có kaggle.json):
    kaggle datasets download <tài khoản>/acne-track-models -p models --unzip

- `--zip`: gói `tho-models.zip` của Thọ. Kiểm tra SHA-256 từng file theo `SHA256SUMS.txt` trong gói,
  rồi giải nén vào `models/`. File hỏng thì dừng, không ghi đè.
- `--from-dir`: thư mục đã có các file và `SHA256SUMS.txt` (gói Kaggle). Kiểm tra SHA-256, rồi chép
  `m3.onnx` (nếu có) sang `vision/m3/weights/`.
- `--m3`: `m3.onnx` của Khang. Chép vào `vision/m3/weights/` (test và M3Service đọc ở đây) và
  `models/` (docker compose đọc ở đây).
"""

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
M3_DIR = ROOT / "vision" / "m3" / "weights"

THO_FILES = [
    "m1_lesion_yolo11s.onnx",
    "m1_postprocess.json",
    "m1_hayashi.json",
    "m2_grade_convnext_t.onnx",
    "m2_conformal.json",
    "lesion_type_convnext_t.onnx",
    "grade_fusion_logreg.pkl",
    "grade_fusion_conformal.json",
    "face_landmarker.task",
]
# Test nào cần file nào (khi thiếu thì test tự bỏ qua, không báo lỗi).
NEEDS = {
    "tests/test_service.py, tests/test_vision_integration.py (M1, M2)": [
        MODELS / f for f in THO_FILES
    ],
    "tests/tracking/test_api.py, tests/backend (cổng chất lượng)": [
        MODELS / "face_landmarker.task"
    ],
    "tests/m3, tests/test_vision_integration.py (M3)": [M3_DIR / "m3.onnx"],
    "tests/backend/test_backend.py::test_real_modules": [
        MODELS / "m1_lesion_yolo11s.onnx",
        MODELS / "face_landmarker.task",
        MODELS / "m3.onnx",
    ],
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def install_zip(path: Path, dest: Path = MODELS) -> list[str]:
    """Kiểm tra SHA-256 mọi file trong gói trước, rồi mới ghi vào `dest`."""
    with zipfile.ZipFile(path) as z:
        sums = read_sums(z.read("SHA256SUMS.txt").decode("utf-8"))
        data = {name: z.read(name) for name in sums}
    bad = [n for n, d in sums.items() if sha256(data[n]) != d]
    if bad:
        raise ValueError(f"Sai SHA-256, gói bị hỏng: {', '.join(bad)}. Tải lại gói.")
    dest.mkdir(parents=True, exist_ok=True)
    for name, blob in data.items():
        (dest / Path(name).name).write_bytes(blob)
    return sorted(sums)


def read_sums(text: str) -> dict[str, str]:
    sums = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip()] = digest
    return sums


def verify_dir(folder: Path) -> list[str]:
    """Kiểm tra SHA-256 mọi file liệt kê trong `folder/SHA256SUMS.txt`."""
    sums = read_sums((folder / "SHA256SUMS.txt").read_text(encoding="utf-8"))
    missing = [n for n in sums if not (folder / n).exists()]
    bad = [n for n in sums if n not in missing and sha256((folder / n).read_bytes()) != sums[n]]
    if missing or bad:
        raise ValueError(
            f"Thiếu: {missing or 'không'}; sai SHA-256: {bad or 'không'}. Tải lại gói."
        )
    return sorted(sums)


def install_m3(path: Path) -> list[Path]:
    out = []
    for d in (M3_DIR, MODELS):
        d.mkdir(parents=True, exist_ok=True)
        target = d / "m3.onnx"
        if target.resolve() != path.resolve():
            shutil.copyfile(path, target)
        out.append(target)
    return out


def report() -> int:
    """In test nào chạy thật; trả về số nhóm test sẽ bị bỏ qua."""
    skipped = 0
    for tests, files in NEEDS.items():
        missing = [f.relative_to(ROOT).as_posix() for f in files if not f.exists()]
        if missing:
            skipped += 1
            print(f"BỎ QUA  {tests}\n        thiếu: {', '.join(missing)}")
        else:
            print(f"CHẠY    {tests}")
    return skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, help="gói tho-models.zip")
    ap.add_argument("--from-dir", type=Path, help="thư mục gói Kaggle đã tải (có SHA256SUMS.txt)")
    ap.add_argument("--m3", type=Path, help="file m3.onnx của Khang")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.zip:
        names = install_zip(args.zip)
        print(f"Đã cài {len(names)} file vào models/ (SHA-256 khớp)")
    if args.from_dir:
        names = verify_dir(args.from_dir)
        print(f"{len(names)} file trong {args.from_dir} khớp SHA-256")
        if (args.from_dir / "m3.onnx").exists() and not args.m3:
            args.m3 = args.from_dir / "m3.onnx"
    if args.m3:
        for t in install_m3(args.m3):
            print(f"Đã chép m3.onnx -> {t.relative_to(ROOT).as_posix()}")
    skipped = report()
    if skipped:
        print("Thiếu trọng số thì pytest vẫn qua, chỉ bỏ qua các test trên.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
