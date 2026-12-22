"""Chạy toàn bộ phần lõi của Khang trên máy ảo Kaggle (GPU + Internet).

    python -m kagglerun.pipeline all
    python -m kagglerun.pipeline <bước>      # env | data | build | features | heads | finetune | export | kg7 | pack

Input Kaggle cần gắn (Add Input): shubhamgoel27/dermnet, mobaswiralfarabi/fitzpatrick17k-original.
Tải qua Internet trong máy ảo: SCIN (Google Cloud Storage), CSV Fitzpatrick17k, mô hình MediaPipe,
DINOv2 / CLIP (Hugging Face), nhãn ACNE04-v2 (GitHub). Không tải gì về máy cá nhân.
Kết quả: /kaggle/working/outputs/ và /kaggle/working/outputs.zip
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("KAGGLE_WORK", "/kaggle/working"))
OUT = WORK / "outputs"
ART = ROOT / "artifacts"
DATA = ROOT / "data" / "m3"


def sh(*args: str, check: bool = True) -> int:
    """Chạy một lệnh con trong thư mục repo, in log trực tiếp."""
    cmd = [sys.executable, "-m", *args] if not args[0].startswith(("git", "pip")) else list(args)
    print("\n$ " + " ".join(cmd), flush=True)
    t = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(ROOT)})
    print(f"  ({time.time() - t:.0f}s, mã thoát {r.returncode})", flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f"Lệnh lỗi: {' '.join(cmd)}")
    return r.returncode


def find_dir(marker_names: list[str], must_contain: str | None = None) -> Path | None:
    """Tìm thư mục trong /kaggle/input có chứa một thư mục con tên `marker_names`."""
    if not INPUT.exists():
        return None
    for p in sorted(INPUT.rglob("*")):
        if p.is_dir() and p.name in marker_names and (must_contain is None or must_contain in str(p).lower()):
            return p.parent
    return None


IMG_EXT = (".jpg", ".jpeg", ".png")


def count_images(d: Path) -> int:
    """Đếm ảnh bằng os.walk(followlinks=True): thư mục input của Kaggle có thể là symlink / FUSE."""
    return sum(1 for _, _, fs in os.walk(d, followlinks=True) for f in fs if f.lower().endswith(IMG_EXT))


def find_image_root(keyword: str) -> Path | None:
    if not INPUT.exists():
        return None
    for root, dirs, _ in os.walk(INPUT, followlinks=True):
        depth = len(Path(root).relative_to(INPUT).parts)
        for d in sorted(dirs):
            if keyword in d.lower():
                n = count_images(Path(root) / d)
                print(f"  thấy {Path(root) / d}: {n} ảnh", flush=True)
                if n > 100:
                    return Path(root) / d
        if depth >= 3:
            dirs[:] = []
    return None


# ---- các bước --------------------------------------------------------------------

def env() -> None:
    import torch

    print("Python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    print("Input:", [str(p.relative_to(INPUT)) for p in sorted(INPUT.glob("*/*"))[:20]] if INPUT.exists() else "không có")
    sh("tracking.download_models")


def data() -> None:
    csvdir = DATA / "raw" / "csv"
    csvdir.mkdir(parents=True, exist_ok=True)
    import urllib.request

    from vision.m3.data.sources import FITZ_CSV, SCIN_BASE

    for url, name in ((FITZ_CSV, "fitzpatrick17k.csv"), (SCIN_BASE + "dataset/scin_cases.csv", "scin_cases.csv"),
                      (SCIN_BASE + "dataset/scin_labels.csv", "scin_labels.csv")):
        if not (csvdir / name).exists():
            urllib.request.urlretrieve(url, csvdir / name)

    dermnet = find_dir(["Acne and Rosacea Photos"])
    if dermnet is not None:
        root = dermnet.parent if dermnet.name in ("train", "test") else dermnet
        sh("vision.m3.data.sources", "dermnet", "--root", str(root))
    else:
        print("CẢNH BÁO: chưa gắn dataset DermNet (shubhamgoel27/dermnet) vào notebook")

    fitz = find_image_root("fitzpatrick")
    if fitz is not None:
        sh("vision.m3.data.sources", "fitzpatrick-local", "--root", str(fitz), "--csv", str(csvdir / "fitzpatrick17k.csv"))
    else:
        print("Không có bản Fitzpatrick17k kèm ảnh -> tải theo link (phần lớn link đã chết)")
        sh("vision.m3.data.sources", "fitzpatrick", "--csv", str(csvdir / "fitzpatrick17k.csv"), "--workers", "32")

    sh("vision.m3.data.sources", "scin", "--cases", str(csvdir / "scin_cases.csv"),
       "--labels", str(csvdir / "scin_labels.csv"), "--max-khac", "800", "--workers", "16")


def build() -> None:
    # Không có mụn nấm công khai -> gộp vào mụn trứng cá (hội thoại tách lại); "khác" tối đa 1.500 ảnh
    args = ["vision.m3.data.build_dataset", "--face-filter", "--body-filter", "--merge-fungal", "--max-per-class", "1500"]
    review = DATA / "review.csv"  # quyết định duyệt tay từ ảnh ghép (KG1), nếu có
    if review.exists():
        args += ["--review", str(review)]
    else:
        # chưa duyệt tay: 6 lớp mụn chỉ cần một mô hình đồng ý, để có danh sách ứng viên đầy đủ cho người duyệt
        args += ["--lenient", "mun_trung_ca,viem_nang_long,rosacea,mun_ke,mun_thit,mun_coc"]
    sh(*args)
    sh("vision.m3.data.check_dataset", "--sheets", "--sheets-all", check=False)


BACKBONES = ["dinov2-base", "clip-vit-b32"]


def features() -> None:
    for b in BACKBONES:
        sh("vision.m3.features", "--backbone", b, "--batch", "64")


def heads() -> None:
    for b in BACKBONES:
        sh("vision.m3.train_head", "--features", str(ART / "m3" / f"features_{b}.npz"), "--overfit", "10", check=False)
        sh("vision.m3.train_head", "--features", str(ART / "m3" / f"features_{b}.npz"), "--out", str(ART / f"m3_{b}"))


def finetune() -> None:
    sh("vision.m3.train_finetune", "--arch", "efficientnet_b3", "--epochs", "25", "--batch", "24",
       "--out", str(ART / "m3_finetune"))


def _candidates() -> dict[str, dict]:
    res = {}
    for name in [f"m3_{b}" for b in BACKBONES] + ["m3_finetune"]:
        f = ART / name / "metrics.json"
        if f.exists():
            res[name] = json.loads(f.read_text(encoding="utf-8"))
    return res


def export() -> None:
    cands = _candidates()
    if not cands:
        raise SystemExit("Chưa có mô hình nào")
    best = max(cands, key=lambda k: cands[k].get("val_macro_f1", -1))  # chọn theo VAL, không nhìn test
    print("So sánh (val / test macro-F1):", {k: (round(v.get("val_macro_f1", -1), 3), round(v["macro_f1"], 3)) for k, v in cands.items()})
    print("Chọn:", best)
    art = ART / best
    if best == "m3_finetune":
        rc = sh("vision.m3.export_onnx", "--torch-model", str(art / "best.pt"), "--art", str(art), check=False)
    else:
        rc = sh("vision.m3.export_onnx", "--backbone", best[3:], "--art", str(art), check=False)
    (ART / "best.json").write_text(json.dumps({"best": best, "onnx_ok": rc == 0}, indent=2), encoding="utf-8")
    if rc == 0:
        # thử model service trên vài ảnh test
        import csv

        from vision.m3.service import M3Service

        svc = M3Service(art / "m3.onnx")
        rows = [r for r in csv.DictReader((DATA / "dataset.csv").open(encoding="utf-8")) if r["split"] == "test"][:5]
        for r in rows:
            out = svc.predict(ROOT / r["path"])
            print(r["label"], "->", out["acne_type_set"], {k: round(v, 3) for k, v in list(out["acne_type_probs"].items())[:3]})


def kg7() -> None:
    repo = WORK / "acne04v2"
    if not repo.exists():
        sh("git", "clone", "--depth", "1", "https://github.com/AIpourlapeau/acne04v2", str(repo), check=False)
    jsons = [p for p in repo.rglob("*.json")] if repo.exists() else []
    xmls = sorted({p.parent for p in INPUT.rglob("*.xml")}) if INPUT.exists() else []
    args = ["tracking.eval_simulated", "--out", str(ART / "kg7")]
    if jsons:
        args += ["--coco", *map(str, jsons)]
    if xmls:
        args += ["--voc", *map(str, xmls[:3])]
    if not jsons and not xmls:
        args += ["--synthetic", "400"]
    sh(*args)


def pack() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for f in ("stats.md", "dataset.csv", "body_filter.csv", "duplicates.csv"):
        if (DATA / f).exists():
            shutil.copy(DATA / f, OUT / f)
    if (DATA / "contact_sheets").exists():
        shutil.copytree(DATA / "contact_sheets", OUT / "contact_sheets")
    if (DATA / "manifests").exists():
        shutil.copytree(DATA / "manifests", OUT / "manifests")
    for d in ART.iterdir() if ART.exists() else []:
        if d.is_dir():
            dst = OUT / "artifacts" / d.name
            dst.mkdir(parents=True, exist_ok=True)
            for f in d.iterdir():
                if f.suffix in (".md", ".json", ".onnx", ".npz") and not f.name.startswith("features_"):
                    shutil.copy(f, dst / f.name)
        elif d.suffix == ".json":
            shutil.copy(d, OUT / d.name)
    shutil.make_archive(str(WORK / "outputs"), "zip", OUT)
    print("Đã đóng gói:", WORK / "outputs.zip", f"{(WORK / 'outputs.zip').stat().st_size / 1e6:.1f} MB")


STEPS = {"env": env, "data": data, "build": build, "features": features, "heads": heads,
         "finetune": finetune, "export": export, "kg7": kg7, "pack": pack}


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    steps = list(STEPS) if not argv or argv == ["all"] else argv
    for s in steps:
        print(f"\n===== BƯỚC {s} =====", flush=True)
        STEPS[s]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
