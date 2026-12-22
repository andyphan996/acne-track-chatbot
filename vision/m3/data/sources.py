"""KG1 – tải / quét từng nguồn dữ liệu và ghi "manifest" CSV chung.

Mỗi nguồn sinh ra data/m3/manifests/<nguon>.csv với các cột:
    path, source, source_label, label, fitzpatrick, group_id

Cách dùng (chạy từ thư mục gốc repo):
    python -m vision.m3.data.sources fitzpatrick              # tự tải CSV + ảnh theo link
    python -m vision.m3.data.sources scin --max-khac 800      # tải từ bucket công khai của Google
    python -m vision.m3.data.sources dermnet  --root data/m3/raw/dermnet    # sau khi tải từ Kaggle
    python -m vision.m3.data.sources roboflow --root data/m3/raw/roboflow_cls  # sau khi export từ Roboflow
    python -m vision.m3.data.sources folder   --root data/m3/raw/normal_skin --label khac --name mendeley

Ảnh KHÔNG được commit (data/m3/raw/ nằm trong .gitignore); chỉ commit script.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vision.m3.classes import FITZPATRICK17K, map_dermnet, map_roboflow, map_scin, map_scin_weighted

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "m3" / "raw"
MANIFESTS = ROOT / "data" / "m3" / "manifests"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FIELDS = ["path", "source", "source_label", "label", "fitzpatrick", "group_id"]
UA = {"User-Agent": "Mozilla/5.0 (research dataset downloader)"}

FITZ_CSV = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
SCIN_BASE = "https://storage.googleapis.com/dx-scin-public-data/"


def write_manifest(name: str, rows: list[dict]) -> Path:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    out = MANIFESTS / f"{name}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"{out}: {len(rows)} ảnh", dict(sorted(counts.items())))
    return out


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def _download(url: str, dst: Path, timeout: int = 60, retries: int = 3) -> bool:
    """Tải 1 ảnh; bỏ qua nếu đã có. Lỗi 4xx (link chết) không thử lại; lỗi mạng thử lại tối đa `retries` lần."""
    import time

    import requests
    from PIL import Image

    if dst.exists() and dst.stat().st_size > 0:
        return True
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if 400 <= r.status_code < 500:
                return False
            r.raise_for_status()
            Image.open(io.BytesIO(r.content)).verify()  # bỏ file không phải ảnh (vd. trang lỗi HTML)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        except Exception:
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(r.content)
        return True
    return False


# ---- Fitzpatrick17k -----------------------------------------------------------

# Ảnh từ atlasdermatologico.com.br có chữ "SFS" ở góc dưới trái (trong ~14% chiều cao cuối ảnh).
# Phải cắt bỏ, nếu không mô hình học "có chữ SFS -> lớp X" thay vì học hình thái tổn thương.
SFS_HOST = "atlasdermatologico.com.br"
SFS_CROP = 0.14


def strip_sfs(path: Path, done: set[str]) -> bool:
    from PIL import Image

    if path.name in done:
        return False
    with Image.open(path) as im:
        w, h = im.size
        im.crop((0, 0, w, int(round(h * (1 - SFS_CROP))))).convert("RGB").save(path, quality=95)
    done.add(path.name)
    return True


def _sfs_done_file() -> Path:
    return RAW / "fitzpatrick17k" / ".sfs_cropped"


def _load_done() -> set[str]:
    f = _sfs_done_file()
    return set(f.read_text().split()) if f.exists() else set()


def _save_done(done: set[str]) -> None:
    _sfs_done_file().write_text("\n".join(sorted(done)))


def strip_watermarks(args) -> None:
    """Cắt watermark cho ảnh Fitzpatrick17k đã tải trước đây (chạy lại nhiều lần vẫn an toàn)."""
    import pandas as pd

    df = pd.read_csv(args.csv or FITZ_CSV)
    atlas = set(df.loc[df["url"].fillna("").str.contains(SFS_HOST), "md5hash"])
    done, n = _load_done(), 0
    for p in sorted((RAW / "fitzpatrick17k").glob("*.jpg")):
        if p.stem in atlas:
            n += strip_sfs(p, done)
    _save_done(done)
    print(f"Đã cắt watermark {n} ảnh (tổng đã xử lý: {len(done)})")


def fitzpatrick(args) -> None:
    import pandas as pd

    out_dir = RAW / "fitzpatrick17k"
    df = pd.read_csv(args.csv or FITZ_CSV)
    df = df[df["label"].isin(FITZPATRICK17K)]
    if args.limit:
        df = df.groupby("label").head(args.limit)
    print(f"Fitzpatrick17k: {len(df)} ảnh thuộc các nhãn cần lấy, đang tải ...")

    def job(row):
        dst = out_dir / f"{row.md5hash}.jpg"
        ok = isinstance(row.url, str) and _download(row.url, dst)
        return row, dst, ok

    rows, failed = [], 0
    with ThreadPoolExecutor(args.workers) as ex:
        for row, dst, ok in ex.map(job, df.itertuples()):
            if not ok:
                failed += 1
                continue
            rows.append(
                {
                    "path": _rel(dst),
                    "source": "fitzpatrick17k",
                    "source_label": row.label,
                    "label": FITZPATRICK17K[row.label],
                    "fitzpatrick": row.fitzpatrick_scale if row.fitzpatrick_scale > 0 else "",
                    "group_id": f"fitz:{row.md5hash}",
                }
            )
    print(f"  link chết / lỗi: {failed}")
    done = _load_done()
    atlas = set(df.loc[df["url"].fillna("").str.contains(SFS_HOST), "md5hash"])
    n = sum(strip_sfs(ROOT / r["path"], done) for r in rows if r["group_id"].split(":", 1)[1] in atlas)
    _save_done(done)
    print(f"  đã cắt watermark SFS: {n} ảnh")
    write_manifest("fitzpatrick17k", rows)


def _norm_label(text: str) -> str:
    import re

    t = re.sub(r"[_\-]+", " ", text.lower())
    t = re.sub(r"\d+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def fitzpatrick_local(args) -> None:
    """Fitzpatrick17k đã có ảnh sẵn (vd. bản tải lại trên Kaggle), không cần tải theo link.

    Tự nhận diện cách đặt tên: (1) tên file = md5hash trong CSV gốc; (2) thư mục cha hoặc
    tên file mang tên bệnh. Ảnh gốc từ atlasdermatologico được cắt watermark vào bản sao.
    """
    import pandas as pd

    df = pd.read_csv(args.csv or FITZ_CSV)
    by_md5 = {r.md5hash: r for r in df.itertuples()}
    atlas = set(df.loc[df["url"].fillna("").str.contains(SFS_HOST), "md5hash"])
    names = {k: v for k, v in FITZPATRICK17K.items()}
    out_dir = RAW / "fitzpatrick17k"
    done = _load_done()
    rows, how = [], Counter()
    for p in _images(Path(args.root)):
        r = by_md5.get(p.stem)
        if r is not None:
            src_label = r.label
            fz = r.fitzpatrick_scale if r.fitzpatrick_scale > 0 else ""
            how["md5"] += 1
        else:
            src_label = next((n for n in (_norm_label(p.parent.name), _norm_label(p.stem)) if n in names), None)
            if src_label is None:
                # tên file kiểu "acne-vulgaris-12" / "acne_vulgaris_12": thử khớp tiền tố
                stem = _norm_label(p.stem)
                src_label = next((k for k in sorted(names, key=len, reverse=True) if stem.startswith(k)), None)
            fz = ""
            how["tên" if src_label else "bỏ"] += 1
        if src_label not in names:
            continue
        path = p
        # Cắt watermark vào bản sao (input của Kaggle chỉ đọc). Không biết nguồn ảnh (nhận nhãn theo tên)
        # thì cắt mọi ảnh như nhau, để vệt chữ SFS không thành dấu hiệu riêng của vài lớp.
        if p.stem in atlas or r is None:
            dst = out_dir / f"{p.stem}.jpg"
            if not dst.exists():
                from PIL import Image

                out_dir.mkdir(parents=True, exist_ok=True)
                with Image.open(p) as im:
                    im.convert("RGB").save(dst, quality=95)
            strip_sfs(dst, done)
            path = dst
        rows.append({"path": _rel(path), "source": "fitzpatrick17k", "source_label": src_label,
                     "label": names[src_label], "fitzpatrick": fz, "group_id": f"fitz:{p.stem}"})
    _save_done(done)
    print("Cách nhận nhãn:", dict(how))
    write_manifest("fitzpatrick17k", rows)


# ---- SCIN -----------------------------------------------------------------------

def _pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    raise KeyError(f"Không thấy cột nào trong {cands}; các cột hiện có: {list(cols)[:40]}")


def _scin_label(row, weighted_col, names_col) -> tuple[str, str] | None:
    """Trả (chẩn đoán gốc để ghi lại, lớp M3); None nếu ca không có nhãn hoặc hoà giữa các lớp."""
    for col in (weighted_col, names_col):
        val = row.get(col) if col else None
        if not isinstance(val, str) or not val.strip():
            continue
        try:
            parsed = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            parsed = val
        if isinstance(parsed, dict) and parsed:
            label = map_scin_weighted(parsed)
            return (max(parsed, key=parsed.get), label) if label else None
        if isinstance(parsed, (list, tuple)) and parsed:
            return str(parsed[0]), map_scin(str(parsed[0]))
        if isinstance(parsed, str):
            return parsed, map_scin(parsed)
    return None


def scin(args) -> None:
    import pandas as pd

    cases = pd.read_csv(args.cases or SCIN_BASE + "dataset/scin_cases.csv", dtype=str)
    labels = pd.read_csv(args.labels or SCIN_BASE + "dataset/scin_labels.csv", dtype=str)
    df = cases.merge(labels, on="case_id", how="inner")

    head_col = _pick(df.columns, "body_parts_head_or_neck", "body_parts_HEAD_OR_NECK")
    df = df[df[head_col].fillna("").str.upper().isin({"YES", "TRUE", "1"})]
    try:
        weighted_col = _pick(df.columns, "weighted_skin_condition_label")
    except KeyError:
        weighted_col = None
    names_col = _pick(df.columns, "dermatologist_skin_condition_on_label_name")
    # ưu tiên tông da do bác sĩ đánh giá; cột tự khai thường bỏ trống
    fitz_col = next((c for c in df.columns if c.lower() == "dermatologist_fitzpatrick_skin_type_label_1"),
                    next((c for c in df.columns if "fitzpatrick" in c.lower()), None))
    img_cols = [c for c in df.columns if c.lower().startswith("image_") and c.lower().endswith("_path")]

    items = []
    for _, row in df.iterrows():
        res = _scin_label(row, weighted_col, names_col)
        if not res:
            continue
        cond, label = res
        for c in img_cols:
            p = row.get(c)
            if isinstance(p, str) and p:
                items.append((row["case_id"], cond, label, p, row.get(fitz_col) if fitz_col else ""))
    # Giới hạn số ảnh lớp "khác" để không lấn át các lớp mụn
    khac = [x for x in items if x[2] == "khac"][: args.max_khac]
    keep = [x for x in items if x[2] != "khac"] + khac
    print(f"SCIN: {len(keep)} ảnh vùng đầu/cổ cần tải ...")

    out_dir = RAW / "scin"

    def job(x):
        case_id, cond, label, p, fz = x
        dst = out_dir / Path(p).name
        return x, dst, _download(SCIN_BASE + p.lstrip("/"), dst)

    rows = []
    with ThreadPoolExecutor(args.workers) as ex:
        for (case_id, cond, label, _p, fz), dst, ok in ex.map(job, keep):
            if ok:
                fz_num = "".join(ch for ch in str(fz or "") if ch.isdigit())[:1]
                rows.append(
                    {"path": _rel(dst), "source": "scin", "source_label": cond, "label": label,
                     "fitzpatrick": fz_num, "group_id": f"scin:{case_id}"}
                )
    write_manifest("scin", rows)


# ---- Các nguồn tải tay rồi quét thư mục --------------------------------------------

def _images(root: Path):
    # os.walk(followlinks=True) thay cho rglob: thư mục input của Kaggle có thể là symlink / FUSE
    found = []
    for d, _, files in os.walk(root, followlinks=True):
        found += [Path(d) / f for f in files if Path(f).suffix.lower() in IMAGE_EXTS]
    yield from sorted(found)


def dermnet(args) -> None:
    root = Path(args.root)
    rows = []
    for p in _images(root):
        label = map_dermnet(p.parent.name, p.name)
        if label:
            rows.append({"path": _rel(p), "source": "dermnet", "source_label": f"{p.parent.name}/{p.stem}",
                         "label": label, "group_id": f"dermnet:{p.stem}"})
    write_manifest("dermnet", rows)


def roboflow(args) -> None:
    root = Path(args.root)
    rows, skipped = [], {}
    for p in _images(root):
        label = map_roboflow(p.parent.name)
        if label is None:
            skipped[p.parent.name] = skipped.get(p.parent.name, 0) + 1
            continue
        # Roboflow sinh nhiều bản augment "xxx_jpg.rf.<hash>.jpg" từ cùng 1 ảnh gốc -> chung group
        base = p.name.split(".rf.")[0]
        rows.append({"path": _rel(p), "source": "roboflow", "source_label": p.parent.name,
                     "label": label, "group_id": f"rf:{base}"})
    if skipped:
        print("Bỏ qua các lớp không ánh xạ được:", skipped)
    write_manifest("roboflow", rows)


def folder(args) -> None:
    root = Path(args.root)
    rows = [
        {"path": _rel(p), "source": args.name, "source_label": p.parent.name,
         "label": args.label or p.parent.name,
         "group_id": f"{args.name}:{hashlib.md5(p.name.encode()).hexdigest()[:12]}"}
        for p in _images(root)
    ]
    write_manifest(args.name, rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fitzpatrick")
    s.add_argument("--csv", help="đường dẫn CSV đã tải sẵn (mặc định tải từ GitHub)")
    s.add_argument("--limit", type=int, default=0, help="tối đa N ảnh mỗi nhãn (0 = tất cả)")
    s.add_argument("--workers", type=int, default=16)
    s.set_defaults(fn=fitzpatrick)

    s = sub.add_parser("fitzpatrick-local", help="Fitzpatrick17k có ảnh sẵn (bản Kaggle)")
    s.add_argument("--root", required=True)
    s.add_argument("--csv")
    s.set_defaults(fn=fitzpatrick_local)

    s = sub.add_parser("strip-watermarks", help="cắt chữ SFS khỏi ảnh Fitzpatrick17k đã tải")
    s.add_argument("--csv")
    s.set_defaults(fn=strip_watermarks)

    s = sub.add_parser("scin")
    s.add_argument("--cases")
    s.add_argument("--labels")
    s.add_argument("--max-khac", type=int, default=800)
    s.add_argument("--workers", type=int, default=16)
    s.set_defaults(fn=scin)

    for name, fn in (("dermnet", dermnet), ("roboflow", roboflow)):
        s = sub.add_parser(name)
        s.add_argument("--root", required=True)
        s.set_defaults(fn=fn)

    s = sub.add_parser("folder")
    s.add_argument("--root", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--label", help="gán mọi ảnh vào 1 lớp; bỏ trống thì lấy theo tên thư mục con")
    s.set_defaults(fn=folder)

    args = ap.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
