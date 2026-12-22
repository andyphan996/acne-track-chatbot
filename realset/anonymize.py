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
Chạy lại sau mỗi buổi chụp: ảnh đã có trong mapping.csv giữ nguyên mã, ảnh mới nhận số tiếp theo, nên
labels.csv và visits.csv đã điền không bị trỏ nhầm sang ảnh khác. Đừng đổi tên hay dời ảnh cũ trong raw/.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from PIL import Image, ImageOps

from realset.tables import read_table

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


def _people(consent_csv: Path) -> list[tuple[str, int]]:
    """[(raw_prefix, participant_id)] của người đã ký, tiền tố dài đứng trước (IMG_2031 trước IMG_203)."""
    signed = [(n, r) for n, r in read_table(consent_csv, ["participant_id", "signed_date", "raw_prefix"]) if r["signed_date"]]
    empty = [str(n) for n, r in signed if not r["raw_prefix"]]
    if empty:  # chuỗi rỗng khớp mọi tên file, kể cả ảnh của người chưa ký
        raise ValueError(f"{consent_csv.name} dòng {', '.join(empty)}: đã ký nhưng chưa ghi raw_prefix")
    owners: dict[str, int] = {}
    for n, r in signed:
        pid = int(r["participant_id"])
        if owners.setdefault(r["raw_prefix"], pid) != pid:
            raise ValueError(f"{consent_csv.name} dòng {n}: raw_prefix {r['raw_prefix']!r} đã thuộc về người khác")
    return sorted(owners.items(), key=lambda x: -len(x[0]))


def run(raw: Path, consent_csv: Path, out_dir: Path, mapping_csv: Path) -> tuple[list[dict], list[str]]:
    people = _people(consent_csv)
    mapping: list[dict] = []
    if mapping_csv.exists():
        mapping = [{**r, "participant_id": int(r["participant_id"])}
                   for _, r in read_table(mapping_csv, ["image_id", "participant_id", "raw_name"])]
    known = {(m["participant_id"], m["raw_name"]): m["image_id"] for m in mapping}
    last: dict[int, int] = {}
    for m in mapping:
        last[m["participant_id"]] = max(last.get(m["participant_id"], 0), int(m["image_id"].rsplit("_", 1)[1]))

    orphans = []
    for p in sorted(p for p in raw.rglob("*") if p.suffix.lower() in EXTS):
        name = p.relative_to(raw).as_posix()  # kèm thư mục con: hai buổi có thể trùng tên file
        pid = next((pid for prefix, pid in people if p.stem.startswith(prefix)), None)
        if pid is None:
            orphans.append(name)
            continue
        image_id = known.get((pid, name))
        if image_id is None:
            last[pid] = last.get(pid, 0) + 1
            image_id = f"RS{pid:03d}_{last[pid]}"
            mapping.append({"image_id": image_id, "participant_id": pid, "raw_name": name})
        clean_copy(p, out_dir / f"{image_id}.jpg")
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
    try:
        mapping, orphans = run(args.raw, args.consent, args.out, args.mapping)
    except ValueError as e:
        raise SystemExit(f"LỖI: {e}") from None
    print(f"Đã ẩn danh {len(mapping)} ảnh -> {args.out}")
    if orphans:
        print(f"BỎ QUA {len(orphans)} ảnh không có phiếu đồng ý: {orphans[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
