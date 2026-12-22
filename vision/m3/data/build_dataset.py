"""KG1 – gộp các manifest thành bộ dữ liệu M3: lọc ảnh mặt, loại trùng, chia train/val/test.

    python -m vision.m3.data.build_dataset --face-filter --body-filter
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
MIN_FACE_FRACTION = 0.03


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


def face_fraction(det, path: Path) -> float:
    """Tỉ lệ diện tích khuôn mặt lớn nhất trên diện tích ảnh (0 nếu không thấy mặt)."""
    import cv2

    from tracking.landmarks import _mp_image

    img = cv2.imread(str(path))
    if img is None:
        return 0.0
    dets = det.detect(_mp_image(img[:, :, ::-1])).detections
    h, w = img.shape[:2]
    return max((d.bounding_box.width * d.bounding_box.height / (w * h) for d in dets), default=0.0)


def has_face(det, path: Path, min_fraction: float = MIN_FACE_FRACTION) -> bool:
    # Mặt quá nhỏ thường là báo nhầm trên ảnh lưng / chân / vùng kín (rà lại KG1 ngày 22/12/2026)
    return face_fraction(det, path) >= min_fraction


# Từ trong tên file DermNet cho biết ảnh không phải vùng mặt
BODY_WORDS = ("plantar", "periungual", "finger", "hand", "foot", "feet", "toe", "nail", "genital", "penis",
              "vulva", "anal", "perianal", "groin", "buttock", "trunk", "back", "chest", "leg", "arm", "histology")


def body_word(source_label: str) -> str | None:
    import re

    name = source_label.split("/")[-1].lower()
    tokens = set(re.split(r"[^a-z]+", name))
    return next((w for w in BODY_WORDS if w in tokens or (len(w) > 5 and w in name)), None)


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


def similar_pairs(emb: np.ndarray, threshold: float, block: int = 2048) -> list[tuple[int, int]]:
    """Cặp ảnh có cosine embedding >= threshold (embedding đã chuẩn hoá)."""
    out = []
    for s in range(0, len(emb), block):
        sim = emb[s:s + block] @ emb.T
        ii, jj = np.nonzero(sim >= threshold)
        out += [(int(i) + s, int(j)) for i, j in zip(ii, jj) if i + s < j]
    return out


def group_similar(dsu: DSU, emb: np.ndarray, threshold: float, max_size: int = 20) -> int:
    """Nối các cặp cosine >= threshold, cặp giống nhất trước; bỏ qua cặp làm nhóm vượt max_size ảnh.

    Không giới hạn thì nối dây chuyền tạo nhóm khổng lồ (thử 0,95: một nhóm 329 ảnh, chia split lệch hẳn).
    """
    sims = []
    for s in range(0, len(emb), 2048):
        sim = emb[s:s + 2048] @ emb.T
        ii, jj = np.nonzero(sim >= threshold)
        sims += [(float(sim[i, j]), int(i) + s, int(j)) for i, j in zip(ii, jj) if i + s < j]
    size = Counter(dsu.find(k) for k in range(len(dsu.p)))
    n = 0
    for _, a, b in sorted(sims, reverse=True):
        ra, rb = dsu.find(a), dsu.find(b)
        if ra == rb or size[ra] + size[rb] > max_size:
            continue
        dsu.union(a, b)
        size[dsu.find(a)] = size[ra] + size[rb]
        n += 1
    return n


def build(manifests: list[Path], face_filter: bool, review: Path | None, threshold: int, seed: int, merge=None,
          body_filter: bool = False, body_threshold: float = 0.6, max_per_class: int = 0,
          face_body_threshold: float = 0.3, group_threshold: int = 12, emb_threshold: float = 0.97,
          max_group: int = 20, lenient_labels: tuple[str, ...] = ()) -> list[dict]:
    """threshold: Hamming <= threshold là cùng một ảnh (giữ 1, khác nhãn thì loại cả nhóm).
    lenient_labels: các lớp chỉ cần MỘT mô hình ảnh–chữ cho là vùng mặt (dùng khi tạo danh sách ứng viên
    để duyệt tay; bản chặt "cả hai cùng đồng ý" bỏ mất nửa số ảnh lớp nhỏ).
    group_threshold / emb_threshold: ảnh gần trùng (perceptual hash hoặc cosine embedding CLIP) không bị
    loại nhưng phải nằm cùng một split, để không rò rỉ giữa train / val / test.
    """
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

    # 0. Quyết định tay (review.csv) luôn được ưu tiên.
    decisions: dict[str, bool] = {}
    if review and review.exists():
        with review.open(encoding="utf-8") as f:
            decisions = {r["path"]: r["keep"].strip() == "1" for r in csv.DictReader(f)}
        print(f"Quyết định tay: {len(decisions)} ảnh ({sum(not v for v in decisions.values())} bị loại)")

    # 1. Tên file cho biết vùng cơ thể (DermNet: plantar, periungual, ...).
    n_word = 0
    for r in rows:
        w = body_word(r.get("source_label", ""))
        if w and r["path"] not in decisions:
            decisions[r["path"]] = False
            n_word += 1
    print(f"Loại theo tên file (vùng cơ thể): {n_word} ảnh")

    # 2. Lọc ảnh mặt: MediaPipe (mặt đủ lớn) + mô hình ảnh–chữ.
    pending = []
    if face_filter:
        det = face_detector()
        for r in rows:
            r["face"] = has_face(det, ROOT / r["path"])
        pending = [r for r in rows if not r["face"] and r["path"] not in decisions]
    emb = None
    strict_ok: set[str] = set()
    if body_filter:
        # Không có người duyệt: CLIP + SigLIP kiểm tra MỌI ảnh (cả ảnh MediaPipe thấy mặt, với ngưỡng nới hơn).
        # Embedding được tính cho mọi ảnh để tìm ảnh gần trùng ở bước 3.
        from vision.m3.data.body_filter import BodyFilter

        bf = BodyFilter()
        p = bf.p_keep([ROOT / r["path"] for r in rows])
        emb = bf.last_emb
        audit = []
        strict_ok = set()
        for k, (r, pk, top) in enumerate(zip(rows, p, bf.last_top)):
            thr = face_body_threshold if r.get("face") else body_threshold
            score = float(bf.last_p[k].max()) if r["label"] in lenient_labels else float(pk)
            auto = bool(score >= thr)
            manual = decisions.get(r["path"])
            keep = auto if manual is None else manual
            thr_strict = face_body_threshold if r.get("face") else body_threshold
            if pk >= thr_strict:
                strict_ok.add(r["path"])
            if manual is None:
                decisions[r["path"]] = keep
            audit.append({"path": r["path"], "label": r["label"], "source": r["source"], "face": int(bool(r.get("face"))),
                          "p_keep": f"{pk:.3f}", "p_models": " | ".join(f"{x:.3f}" for x in bf.last_p[k]),
                          "top_prompt": top, "auto_keep": int(auto),
                          "manual": "" if manual is None else int(manual), "keep": int(keep)})
        with (OUT / "body_filter.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(audit[0]) if audit else ["path"])
            w.writeheader()
            w.writerows(audit)
        auto_rows = [a for a in audit if a["manual"] == ""]
        n_face = sum(a["face"] for a in auto_rows)
        drop_face = sum(1 - a["keep"] for a in auto_rows if a["face"])
        drop_nf = sum(1 - a["keep"] for a in auto_rows if not a["face"])
        print(f"Lọc vùng cơ thể (CLIP + SigLIP): loại {drop_nf}/{len(auto_rows) - n_face} ảnh không thấy mặt, "
              f"{drop_face}/{n_face} ảnh MediaPipe thấy mặt; chi tiết ở {OUT / 'body_filter.csv'}")
        pending = []
    kept_idx = [i for i, r in enumerate(rows) if decisions.get(r["path"], True)]
    rows = [rows[i] for i in kept_idx]
    if emb is not None:
        emb = emb[kept_idx]
    if pending:
        page = write_review_page([r for r in pending if decisions.get(r["path"], True)], OUT / "review")
        print(f"{len(pending)} ảnh không thấy khuôn mặt -> duyệt tay tại {page}")

    # 3. Loại ảnh trùng và gom nhóm ảnh gần trùng.
    hashes = [phash_int(ROOT / r["path"]) for r in rows]
    clusters = near_duplicate_clusters(hashes, threshold)
    members: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        members[c].append(i)
    keep_idx, dup_log = [], []
    for c, idx in members.items():
        labels = {rows[i]["label"] for i in idx}
        if len(idx) > 1:
            dup_log += [{"cluster": c, "path": rows[i]["path"], "label": rows[i]["label"],
                         "conflict": int(len(labels) > 1)} for i in idx]
        if len(labels) > 1:
            continue  # cùng ảnh nhưng khác nhãn -> nhãn không tin được, loại cả nhóm
        keep_idx.append(idx[0])
    with (OUT / "duplicates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["cluster", "path", "label", "conflict"])
        w.writeheader()
        w.writerows(dup_log)
    keep = [rows[i] for i in keep_idx]
    for i, r in zip(keep_idx, keep):
        r["phash"] = f"{hashes[i]:016x}"
    print(f"Sau khi loại trùng: {len(keep)} ảnh (bỏ {len(rows) - len(keep)})")

    # Nhóm khi chia split: cùng ca bệnh (group_id), perceptual hash <= group_threshold, cosine CLIP >= emb_threshold.
    dsu = DSU(len(keep))
    by_gid: dict[str, int] = {}
    for k, r in enumerate(keep):
        gid = r.get("group_id")
        if gid:
            if gid in by_gid:
                dsu.union(k, by_gid[gid])
            by_gid.setdefault(gid, k)
    near = near_duplicate_clusters([hashes[i] for i in keep_idx], group_threshold)
    first: dict[int, int] = {}
    n_hash = n_emb = 0
    for k, c in enumerate(near):
        if c in first:
            dsu.union(k, first[c])
            n_hash += 1
        first.setdefault(c, k)
    if emb is not None:
        n_emb = group_similar(dsu, emb[keep_idx], emb_threshold, max_group)
    roots = [dsu.find(k) for k in range(len(keep))]
    for r, g in zip(keep, roots):
        r["group"] = f"g{g}"
    sizes = Counter(roots)
    print(f"Gom nhóm gần trùng: {n_hash} nối theo hash <= {group_threshold}, {n_emb} cặp cosine >= {emb_threshold}; "
          f"{len(sizes)} nhóm, lớn nhất {max(sizes.values(), default=0)} ảnh")
    for r in keep:
        r["strict"] = int(r["path"] in strict_ok)

    # 4. Giới hạn số ảnh mỗi lớp (thường là lớp "khác" quá đông), lấy mẫu theo nhóm.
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

    # 5. Chia split.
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
    ap.add_argument("--group-threshold", type=int, default=12, help="Hamming tối đa để ảnh gần trùng chung một split")
    ap.add_argument("--emb-threshold", type=float, default=0.97, help="cosine CLIP tối thiểu để ảnh gần trùng chung một split")
    ap.add_argument("--lenient", default="", help="các lớp (cách nhau dấu phẩy) chỉ cần một mô hình đồng ý; dùng để tạo ứng viên duyệt tay")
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
                 body_filter=args.body_filter, body_threshold=args.body_threshold, max_per_class=args.max_per_class,
                 group_threshold=args.group_threshold, emb_threshold=args.emb_threshold,
                 lenient_labels=tuple(x for x in args.lenient.split(",") if x))

    fields = ["path", "label", "split", "source", "source_label", "fitzpatrick", "group", "phash", "strict"]
    with (OUT / "dataset.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(write_stats(rows, train_classes(merge), OUT / "stats.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
