"""KG5 – ẩn danh ảnh thu thập: xoá toàn bộ EXIF (GPS, tên máy, thời gian), đổi tên theo mã.

    python -m realset.anonymize --raw data/realset/raw --consent data/realset/private/consent.csv

`consent.csv` (KHÔNG commit, nằm trong data/realset/private/) do người thu thập điền:
    participant_id,full_name,signed_date,raw_prefix
    1,Nguyễn Văn A,2026-12-21,IMG_2031
`raw_prefix`: phần đầu tên file gốc của người đó (mọi file bắt đầu bằng chuỗi này thuộc về họ).

Đầu ra:
    data/realset/images/RS001_1.jpg ...      ảnh sạch, đã xoay đúng chiều, không còn EXIF
    data/realset/private/mapping.csv         tên gốc -> mã ảnh (KHÔNG commit)
Ảnh không khớp người nào có phiếu đồng ý sẽ bị BỎ QUA và liệt kê ra.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "realset"
EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp"}


def clean_copy(src: Path, dst: Path, max_side: int = 2048) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side))
        # tạo ảnh mới từ pixel -> không mang theo EXIF / ICC / XMP của file gốc
        clean = Image.new("RGB", im.size)
        clean.paste(im)
        dst.parent.mkdir(parents=True, exist_ok=True)
        clean.save(dst, "JPEG", quality=92)


def has_metadata(path: Path) -> bool:
    with Image.open(path) as im:
        return bool(im.getexif()) or any(k in im.info for k in ("exif", "xmp", "XML:com.adobe.xmp"))


def run(raw: Path, consent_csv: Path, out_dir: Path, mapping_csv: Path) -> tuple[list[dict], list[str]]:
    with consent_csv.open(encoding="utf-8") as f:
        people = [r for r in csv.DictReader(f) if r.get("signed_date", "").strip()]
    files = sorted(p for p in raw.rglob("*") if p.suffix.lower() in EXTS)
    mapping, orphans = [], []
    counters: dict[int, int] = {}
    for p in files:
        owner = next((r for r in people if p.stem.startswith(r["raw_prefix"].strip())), None)
        if owner is None:
            orphans.append(p.name)
            continue
        pid = int(owner["participant_id"])
        counters[pid] = counters.get(pid, 0) + 1
        image_id = f"RS{pid:03d}_{counters[pid]}"
        dst = out_dir / f"{image_id}.jpg"
        clean_copy(p, dst)
        mapping.append({"image_id": image_id, "participant_id": pid, "raw_name": p.name})
    mapping_csv.parent.mkdir(parents=True, exist_ok=True)
    with mapping_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["image_id", "participant_id", "raw_name"])
        w.writeheader()
        w.writerows(mapping)
    return mapping, orphans


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=DATA / "raw")
    ap.add_argument("--consent", type=Path, default=DATA / "private" / "consent.csv")
    ap.add_argument("--out", type=Path, default=DATA / "images")
    ap.add_argument("--mapping", type=Path, default=DATA / "private" / "mapping.csv")
    args = ap.parse_args(argv)
    mapping, orphans = run(args.raw, args.consent, args.out, args.mapping)
    print(f"Đã ẩn danh {len(mapping)} ảnh -> {args.out}")
    if orphans:
        print(f"BỎ QUA {len(orphans)} ảnh không có phiếu đồng ý: {orphans[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
