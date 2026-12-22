"""Tải dữ liệu ACNE04 cho M1, M2 vào data/raw/ (thư mục này không commit).

- Layered-Labs/ACNE04 (Hugging Face): 3 file parquet, ~1,13 GB. 1.457 ảnh, bbox tổn thương,
  mức độ Hayashi và 5 fold CV gốc của bài báo. Bản đóng gói lại từ bản gốc xpwu95/LDL.
- Acne04-v2 (GitHub AIpourlapeau/acne04v2): nhãn chuyên gia cho 1.204 ảnh, 32.443 tổn thương.

Giấy phép: ACNE04 chỉ dùng cho học thuật / nghiên cứu.

Chạy: python -m data.download_acne04
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF = "https://huggingface.co/datasets/Layered-Labs/ACNE04/resolve/main/data"
PARQUETS = [f"train-0000{i}-of-00003.parquet" for i in range(3)]
FILES = {ROOT / "data/raw/acne04" / name: f"{HF}/{name}" for name in PARQUETS}
FILES[ROOT / "data/raw/acne04v2/Acne04-v2_annotations.json"] = (
    "https://raw.githubusercontent.com/AIpourlapeau/acne04v2/main/Acne04-v2_annotations.json"
)


def main() -> None:
    for dst, url in FILES.items():
        if dst.exists() and dst.stat().st_size > 0:
            print(f"đã có  {dst.relative_to(ROOT)}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        print(f"tải    {url}")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dst)
        print(f"xong   {dst.relative_to(ROOT)} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
