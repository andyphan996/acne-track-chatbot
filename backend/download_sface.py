"""Tải mô hình nhận diện khuôn mặt SFace (OpenCV Zoo) kèm kiểm tra SHA-256.

    python -m backend.download_sface

Nguồn công khai: OpenCV Zoo (`opencv/face_recognition_sface`).
Tệp đích mặc định: `models/face_recognition_sface_2021dec.onnx` (~38,7 MB).
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

from . import config
from .identity import SFACE_FILENAME

SFACE_URL = (
    "https://huggingface.co/opencv/face_recognition_sface/resolve/main/"
    "face_recognition_sface_2021dec.onnx"
)
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest: Path | None = None, *, url: str = SFACE_URL, force: bool = False) -> Path:
    dst = Path(dest) if dest is not None else config.MODELS_DIR / SFACE_FILENAME
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and not force:
        digest = sha256_file(dst)
        if digest == SFACE_SHA256:
            print(f"Đã có {dst} (SHA-256 hợp lệ).")
            return dst
        print(f"Tệp {dst} sai SHA-256 ({digest[:12]}...), đang tải lại...")

    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"Đang tải {SFACE_FILENAME} từ OpenCV Zoo...")
    try:
        urllib.request.urlretrieve(url, tmp)
        digest = sha256_file(tmp)
        if digest != SFACE_SHA256:
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 không khớp cho {SFACE_FILENAME}: nhận {digest}, kỳ vọng {SFACE_SHA256}."
            )
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"Đã tải xong -> {dst} ({dst.stat().st_size / 1e6:.1f} MB, SHA-256 khớp).")
    return dst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tải SFace ONNX (OpenCV Zoo) kèm kiểm tra SHA-256.")
    parser.add_argument(
        "--dest",
        type=Path,
        default=config.MODELS_DIR / SFACE_FILENAME,
        help="Đường dẫn tệp đích (mặc định: models/face_recognition_sface_2021dec.onnx)",
    )
    parser.add_argument("--force", action="store_true", help="Tải lại ngay cả khi tệp đã hợp lệ.")
    args = parser.parse_args(argv)
    download(args.dest, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
