"""Cấu hình backend, đọc từ biến môi trường (xem backend/README.md)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "backend" / "data"))  # SQLite + ảnh người dùng, không đưa lên git
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))  # trọng số của Thọ
M3_WEIGHTS = ROOT / "vision" / "m3" / "weights"  # m3.onnx (43 MB) có sẵn trong repo, cùng m3_meta.json
# Docker: .dockerignore bỏ mọi *.onnx nên m3.onnx gắn qua models/ (chép từ vision/m3/weights/).
# Chạy trên máy: không có models/m3.onnx thì dùng bản trong repo. [cross-touch: Khang, 22/12/2026]
# Có models/m3_ket_hop/ (DINOv2 + CLIP, vision/m3/export_ensemble.py) thì ưu tiên bản đó. [cross-touch: Khang, 26/12/2026]


def m3_paths(models_dir: Path) -> tuple[Path, Path]:
    """(onnx, meta). Meta nằm cạnh file ONNX thì dùng meta đó, không thì dùng meta trong repo."""
    found = [p for p in (models_dir / "m3_ket_hop" / "m3.onnx", models_dir / "m3.onnx") if p.exists()]
    onnx = Path(os.environ.get("M3_ONNX") or (found or [M3_WEIGHTS / "m3.onnx"])[0])
    beside = onnx.with_name("m3_meta.json")
    return onnx, beside if beside.exists() else M3_WEIGHTS / "m3_meta.json"


M3_ONNX, M3_META = m3_paths(MODELS_DIR)
# MOCK=1: luôn dùng bản giả cho thị giác (PH3). Không đặt: dùng module thật, thiếu trọng số thì tự về bản giả.
MOCK = os.environ.get("MOCK", "") == "1"
MODE = os.getenv("ACNE_MODE", "auto").lower()
if MODE not in ("auto", "real", "demo"):
    raise ValueError("ACNE_MODE phải là auto, real hoặc demo.")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
STORE_MAX_SIDE = 2048  # bằng resize_long_side của M1, nên hộp tổn thương khớp ảnh lưu. Ảnh lưu thu về cạnh dài 2048 px và bỏ EXIF (vị trí GPS, máy chụp)

UPSCALE_SIDE = 1024  # ảnh nhỏ hơn thì phóng lên cạnh dài này: M1 đỡ bỏ sót nốt nhỏ (docs/khang/ket-qua/nhan_moi_anh.md)

COOKIE_SECURE = os.getenv("ACNE_COOKIE_SECURE", "0") == "1"
SESSION_SECONDS = 90 * 86400
RETENTION_SECONDS = 90 * 86400
ALLOW_LEGACY = os.getenv("ACNE_LEGACY_MIGRATION", "1") == "1"
ENABLE_EVALUATION = os.getenv("ACNE_ENABLE_EVALUATION", "0") == "1"
