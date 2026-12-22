"""Đọc CSV do người điền tay (thường lưu lại từ Excel): có BOM, dấu ',' hoặc ';', dòng trống, thừa dấu cách."""

from __future__ import annotations

import csv
from pathlib import Path


def read_table(path: Path, columns: list[str]) -> list[tuple[int, dict]]:
    """Trả về [(số dòng trong file, {cột: giá trị đã bỏ khoảng trắng})]. Thiếu cột thì báo ValueError."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        reader = csv.DictReader(f, delimiter=";" if header.count(";") > header.count(",") else ",")
        names = [(c or "").strip() for c in reader.fieldnames or []]
        missing = [c for c in columns if c not in names]
        if missing:
            raise ValueError(f"{path.name}: thiếu cột {', '.join(missing)}")
        reader.fieldnames = names
        rows = []
        for r in reader:
            row = {k: (v or "").strip() for k, v in r.items() if k}
            if any(row.values()):
                rows.append((reader.line_num, row))
    return rows
