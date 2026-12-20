"""KG1 – gộp các manifest thành bộ dữ liệu M3: lọc ảnh mặt, loại trùng, chia train/val/test.

    python -m vision.m3.data.build_dataset --face-filter
    python -m vision.m3.data.build_dataset --review data/m3/review.csv   # sau khi duyệt tay

Đầu ra:
    data/m3/dataset.csv          path,label,split,source,source_label,fitzpatrick,group,phash
    data/m3/stats.md             bảng số ảnh mỗi lớp × split, đánh dấu lớp < 50 ảnh
    data/m3/review/index.html    trang duyệt tay các ảnh KHÔNG phát hiện được khuôn mặt
    data/m3/duplicates.csv       nhóm ảnh trùng (và nhóm trùng nhưng khác nhãn – bị loại)
"""

from __future__ import annotations

import argparse
import csv
import html
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from vision.m3.classes import VI_NAMES, apply_merge, train_classes
from vision.m3.data.sources import MANIFESTS, ROOT

OUT = ROOT / "data" / "m3"
SPLITS = ("train", "val", "test")
MIN_PER_CLASS = 50


# ---- perceptual hash + loại trùng --------------------------------------------------

def phash_int(path: Path) -> int:
    import imagehash
    from PIL import Image

    with Image.open(path) as im:
        return int(str(imagehash.phash(im.convert("RGB"))), 16)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(a[:, None], b[None, :]).astype(np.uint64)
    return _POP[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def near_duplicate_clusters(hashes: list[int], threshold: int, block: int = 2048) -> list[int]:
    h = np.array(hashes, dtype=np.uint64)
    dsu = DSU(len(h))
    for s in range(0, len(h), block):
        d = hamming_matrix(h[s:s + block], h)
        ii, jj = np.nonzero(d <= threshold)
        for i, j in zip(ii + s, jj):
            if i < j:
                dsu.union(int(i), int(j))
    return [dsu.find(i) for i in range(len(h))]


# ---- lọc ảnh mặt -----------------------------------------------------------------

def face_detector():
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    model = ROOT / "models" / "blaze_face_short_range.tflite"
    if not model.exists():
        raise FileNotFoundError(f"Thiếu {model}. Chạy: python -m tracking.download_models")
    opts = vision.FaceDetectorOptions(base_options=BaseOptions(model_asset_path=str(model)), min_detection_confidence=0.5)
    return vision.FaceDetector.create_from_options(opts)


def has_face(det, path: Path) -> bool:
    import cv2

    from tracking.landmarks import _mp_image

    img = cv2.imread(str(path))
    if img is None:
        return False
    return bool(det.detect(_mp_image(img[:, :, ::-1])).detections)


# ---- chia split theo nhóm, cân bằng theo lớp ------------------------------------------

def split_groups(rows: list[dict], fractions=(0.7, 0.15, 0.15), seed: int = 42) -> None:
    """Gán split cho từng ảnh; mọi ảnh cùng `group` (cùng ca bệnh / ảnh trùng) vào cùng split."""
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    by_label: dict[str, list[str]] = defaultdict(list)
    for g, items in by_group.items():
        by_label[Counter(x["label"] for x in items).most_common(1)[0][0]].append(g)

    for label, groups in sorted(by_label.items()):
        groups = sorted(groups)
        rng.shuffle(groups)
        total = sum(len(by_group[g]) for g in groups)
        acc = 0
        for g in groups:
            frac = acc / max(total, 1)
            split = "train" if frac < fractions[0] else "val" if frac < fractions[0] + fractions[1] else "test"
            # đảm bảo lớp nhỏ vẫn có ít nhất 1 nhóm ở val và test
            for r in by_group[g]:
                r["split"] = split
            acc += len(by_group[g])
        present = {by_group[g][0]["split"] for g in groups}
        for need in ("test", "val"):
            if need not in present and len(groups) >= 3:
                g = next(g for g in reversed(groups) if by_group[g][0]["split"] == "train")
                for r in by_group[g]:
                    r["split"] = need
                present.add(need)


# ---- trang duyệt tay ------------------------------------------------------------

def write_review_page(rows: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for r in rows:
        src = Path(ROOT / r["path"]).resolve().as_uri()
        cards.append(
            f'<figure data-path="{html.escape(r["path"])}"><img loading="lazy" src="{src}">'
            f'<figcaption>{html.escape(VI_NAMES.get(r["label"], r["label"]))}<br>'
            f'<small>{html.escape(r["source_label"][:60])}</small></figcaption></figure>'
        )
    page = f"""<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><title>Duyệt ảnh M3</title>
<style>body{{font-family:system-ui;margin:16px}}main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}}
figure{{margin:0;border:3px solid #2a2;border-radius:6px;cursor:pointer;overflow:hidden}}figure.no{{border-color:#d22;opacity:.45}}
img{{width:100%;height:170px;object-fit:cover;display:block}}figcaption{{font-size:12px;padding:4px}}header{{position:sticky;top:0;background:#fff;padding:8px 0}}</style>
<header><b>{len(rows)} ảnh không phát hiện được khuôn mặt.</b> Bấm vào ảnh KHÔNG phải da mặt (hoặc sai lớp) để loại (viền đỏ).
<button id="dl">Tải review.csv</button> → lưu vào data/m3/review.csv rồi chạy lại build_dataset --review data/m3/review.csv</header>
<main>{''.join(cards)}</main>
<script>
document.querySelectorAll('figure').forEach(f=>f.onclick=()=>f.classList.toggle('no'));
document.getElementById('dl').onclick=()=>{{
  const rows=['path,keep',...[...document.querySelectorAll('figure')].map(f=>JSON.stringify(f.dataset.path)+','+(f.classList.contains('no')?0:1))];
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\\n')],{{type:'text/csv'}}));a.download='review.csv';a.click();
}};
</script></html>"""
    p = out_dir / "index.html"
    p.write_text(page, encoding="utf-8")
    return p


def write_stats(rows: list[dict], classes: list[str], path: Path) -> str:
    cnt = Counter((r["label"], r["split"]) for r in rows)
    lines = ["| Lớp | train | val | test | Tổng | Ghi chú |", "|---|---|---|---|---|---|"]
    for c in classes:
        tot = sum(cnt[(c, s)] for s in SPLITS)
        note = "**< 50 ảnh – báo nhóm để quyết định gộp lớp**" if tot < MIN_PER_CLASS else ""
        lines.append(f"| {VI_NAMES[c]} (`{c}`) | " + " | ".join(str(cnt[(c, s)]) for s in SPLITS) + f" | {tot} | {note} |")
    lines.append(f"| **Tổng** | " + " | ".join(str(sum(cnt[(c, s)] for c in classes)) for s in SPLITS) + f" | {len(rows)} | |")
    src = Counter(r["source"] for r in rows)
    text = "# Thống kê bộ dữ liệu M3\n\n" + "\n".join(lines) + "\n\nTheo nguồn: " + ", ".join(f"{k}: {v}" for k, v in sorted(src.items())) + "\n"
    path.write_text(text, encoding="utf-8")
    return text


def build(manifests: list[Path], face_filter: bool, review: Path | None, threshold: int, seed: int, merge=None,
          body_filter: bool = False, body_threshold: float = 0.6, max_per_class: int = 0,
          face_body_threshold: float = 0.3) -> list[dict]:
    classes = train_classes(merge)
    rows = []
    for m in manifests:
        with m.open(encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    rows = [r for r in rows if (ROOT / r["path"]).exists()]
    for r in rows:
        r["label"] = apply_merge(r["label"], merge)
    rows = [r for r in rows if r["label"] in classes]
    print(f"{len(rows)} ảnh từ {len(manifests)} manifest")

    # 1. Lọc ảnh mặt: phát hiện được mặt -> giữ; không -> chờ duyệt tay.
    decisions = {}
    if review and review.exists():
        with review.open(encoding="utf-8") as f:
            decisions = {r["path"]: r["keep"].strip() == "1" for r in csv.DictReader(f)}
    pending = []
    if face_filter:
        det = face_detector()
        for r in rows:
            r["face"] = has_face(det, ROOT / r["path"])
        pending = [r for r in rows if not r["face"] and r["path"] not in decisions]
    if body_filter:
        # Không có người duyệt: CLIP zero-shot kiểm tra MỌI ảnh chưa có quyết định tay.
        # Ảnh MediaPipe thấy mặt vẫn được kiểm tra (bộ phát hiện đôi khi báo nhầm trên ảnh lưng / chân),
        # nhưng với ngưỡng nới hơn.
        from vision.m3.data.body_filter import BodyFilter

        todo = [r for r in rows if r["path"] not in decisions]
        bf = BodyFilter()
        p = bf.p_keep([ROOT / r["path"] for r in todo])
        audit = []
        for r, pk, top in zip(todo, p, bf.last_top):
            thr = face_body_threshold if r.get("face") else body_threshold
            keep = bool(pk >= thr)
            decisions[r["path"]] = keep
            audit.append({"path": r["path"], "label": r["label"], "source": r["source"], "face": int(bool(r.get("face"))),
                          "p_keep": f"{pk:.3f}", "top_prompt": top, "keep": int(keep)})
        with (OUT / "body_filter.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["path", "label", "source", "face", "p_keep", "top_prompt", "keep"])
            w.writeheader()
            w.writerows(audit)
        n_face = sum(a["face"] for a in audit)
        drop_face = sum(1 - a["keep"] for a in audit if a["face"])
        drop_nf = sum(1 - a["keep"] for a in audit if not a["face"])
        print(f"Lọc vùng cơ thể (CLIP): loại {drop_nf}/{len(audit) - n_face} ảnh không thấy mặt, "
              f"{drop_face}/{n_face} ảnh MediaPipe báo có mặt; chi tiết ở {OUT / 'body_filter.csv'}")
        pending = []
    rows = [r for r in rows if decisions.get(r["path"], True)]
    if pending:
        page = write_review_page(pending, OUT / "review")
        print(f"{len(pending)} ảnh không thấy khuôn mặt -> duyệt tay tại {page}")

    # 2. Loại ảnh trùng (perceptual hash).
    hashes = [phash_int(ROOT / r["path"]) for r in rows]
    clusters = near_duplicate_clusters(hashes, threshold)
    members: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        members[c].append(i)
    keep, dup_log = [], []
    for c, idx in members.items():
        labels = {rows[i]["label"] for i in idx}
        if len(idx) > 1:
            dup_log += [{"cluster": c, "path": rows[i]["path"], "label": rows[i]["label"],
                         "conflict": int(len(labels) > 1)} for i in idx]
        if len(labels) > 1:
            continue  # cùng ảnh nhưng khác nhãn -> nhãn không tin được, loại cả nhóm
        i0 = idx[0]
        rows[i0]["phash"] = f"{hashes[i0]:016x}"
        # các ảnh cùng ca bệnh (group_id) và ảnh gần trùng gộp chung một nhóm khi chia split
        rows[i0]["group"] = rows[i0].get("group_id") or f"dup:{c}"
        keep.append(rows[i0])
    with (OUT / "duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["cluster", "path", "label", "conflict"])
        w.writeheader()
        w.writerows(dup_log)
    print(f"Sau khi loại trùng: {len(keep)} ảnh (bỏ {len(rows) - len(keep)})")

    # 3. Giới hạn số ảnh mỗi lớp (thường là lớp "khác" quá đông), lấy mẫu theo nhóm.
    if max_per_class:
        rng = np.random.default_rng(seed)
        by_label: dict[str, list[dict]] = defaultdict(list)
        for r in keep:
            by_label[r["label"]].append(r)
        capped = []
        for lab, items in by_label.items():
            if len(items) > max_per_class:
                items = [items[i] for i in rng.permutation(len(items))[:max_per_class]]
                print(f"Giới hạn lớp {lab}: còn {max_per_class} ảnh")
            capped += items
        keep = capped

    # 4. Chia split.
    split_groups(keep, seed=seed)
    return keep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", nargs="*", type=Path, help="mặc định: mọi file trong data/m3/manifests/")
    ap.add_argument("--face-filter", action="store_true", help="dùng MediaPipe để tách ảnh có / không có khuôn mặt")
    ap.add_argument("--review", type=Path, help="CSV path,keep từ trang duyệt tay")
    ap.add_argument("--dup-threshold", type=int, default=6, help="khoảng cách Hamming tối đa để coi là trùng")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge-fungal", action="store_true", help="gộp mụn nấm vào mụn trứng cá (khi quá ít ảnh)")
    ap.add_argument("--body-filter", action="store_true", help="dùng CLIP zero-shot thay cho duyệt tay ảnh không thấy mặt")
    ap.add_argument("--body-threshold", type=float, default=0.6)
    ap.add_argument("--max-per-class", type=int, default=0, help="giới hạn số ảnh mỗi lớp (0 = không giới hạn)")
    args = ap.parse_args(argv)

    merge = None
    if args.merge_fungal:
        merge = {"mun_corticoid": "mun_trung_ca", "mun_nam": "mun_trung_ca"}
    manifests = args.manifests or sorted(MANIFESTS.glob("*.csv"))
    if not manifests:
        print("Chưa có manifest nào. Chạy vision.m3.data.sources trước.")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build(manifests, args.face_filter, args.review, args.dup_threshold, args.seed, merge,
                 body_filter=args.body_filter, body_threshold=args.body_threshold, max_per_class=args.max_per_class)

    fields = ["path", "label", "split", "source", "source_label", "fitzpatrick", "group", "phash"]
    with (OUT / "dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(write_stats(rows, train_classes(merge), OUT / "stats.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
