"""Cấu hình backend, đọc từ biến môi trường (xem backend/README.md)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "backend" / "data"))  # SQLite + ảnh người dùng, không đưa lên git
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))  # trọng số của Thọ
M3_ONNX = Path(os.environ.get("M3_ONNX", MODELS_DIR / "m3.onnx"))  # python -m vision.m3.export_onnx
M3_META = ROOT / "vision" / "m3" / "weights" / "m3_meta.json"
# MOCK=1: luôn dùng bản giả cho thị giác (PH3). Không đặt: dùng module thật, thiếu trọng số thì tự về bản giả.
MOCK = os.environ.get("MOCK", "") == "1"
MAX_IMAGE_BYTES = 15 * 1024 * 1024
STORE_MAX_SIDE = 2048  # bằng resize_long_side của M1, nên hộp tổn thương khớp ảnh lưu. Ảnh lưu thu về cạnh dài 2048 px và bỏ EXIF (vị trí GPS, máy chụp)
