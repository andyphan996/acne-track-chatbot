"""Tự kiểm thử KG5: mọi ảnh có phiếu đồng ý, không còn EXIF, tên file không lộ thông tin cá nhân,
nhãn đầy đủ và hợp lệ.

    python -m realset.check
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from realset.anonymize import DATA, has_metadata
from realset.labels import read_labels
from realset.tables import read_table

NAME_OK = re.compile(r"^RS\d{3}_\d+\.jpg$")


def check(images: Path, consent_csv: Path, mapping_csv: Path, labels_csv: Path | None) -> list[str]:
    errors = []
    consent = read_table(consent_csv, ["participant_id", "signed_date"])
    consented = {int(r["participant_id"]) for _, r in consent if r["signed_date"]}
    mapping = {r["image_id"]: int(r["participant_id"]) for _, r in read_table(mapping_csv, ["image_id", "participant_id"])}

    for p in sorted(images.glob("*")):
        if not NAME_OK.match(p.name):
            errors.append(f"tên file không theo mẫu RSxxx_n.jpg (có thể lộ thông tin): {p.name}")
            continue
        pid = mapping.get(p.stem)
        if pid is None:
            errors.append(f"ảnh không có trong mapping: {p.name}")
        elif pid not in consented:
            errors.append(f"ảnh của người chưa ký phiếu đồng ý: {p.name}")
        if has_metadata(p):
            errors.append(f"ảnh còn metadata EXIF/XMP: {p.name}")

    if labels_csv and labels_csv.exists():
        label_rows, label_errors = read_labels(labels_csv)
        errors += label_errors
        labeled = {r["image_id"] for r in label_rows}
        for p in images.glob("RS*.jpg"):
            if p.stem not in labeled:
                errors.append(f"ảnh chưa gán nhãn: {p.name}")
    return errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=DATA / "images")
    ap.add_argument("--consent", type=Path, default=DATA / "private" / "consent.csv")
    ap.add_argument("--mapping", type=Path, default=DATA / "private" / "mapping.csv")
    ap.add_argument("--labels", type=Path, default=DATA / "labels.csv")
    args = ap.parse_args(argv)
    errors = check(args.images, args.consent, args.mapping, args.labels)
    for e in errors:
        print("LỖI:", e)
    print(f"{len(errors)} lỗi")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
