"""Kiểm tra cả các thư mục bị loại khỏi bộ quy tắc định dạng của từng nhóm."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Ba lỗi đã giao cho nhóm M3. Xóa từng dòng khi sửa xong.
KNOWN = {
    ("vision/m3/data/build_dataset.py", 193, 18, "F541", "f-string without any placeholders"),
    ("vision/m3/train_finetune.py", 93, 12, "F401", "`torch` imported but unused"),
    ("vision/m3/train_head.py", 261, 5, "F841", "Local variable `m` is assigned to but never used"),
}


def main() -> int:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--isolated",
            "--select",
            "F,E9",
            "--output-format",
            "json",
            ".",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        check=False,
    )
    if result.returncode not in (0, 1):
        return result.returncode
    failed = False
    for item in json.loads(result.stdout):
        filename = Path(item["filename"]).relative_to(ROOT).as_posix()
        row, col = item["location"]["row"], item["location"]["column"]
        code, message = item["code"], item["message"]
        known = (filename, row, col, code, message) in KNOWN
        level = "warning" if known else "error"
        print(f"::{level} file={filename},line={row},col={col}::{code} {message}")
        failed |= not known
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
