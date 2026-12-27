"""Chọn M2 từ kết quả Kaggle theo quy tắc đặt trước trong vision.eval_robust (chỉ dùng val).

python -m vision.kaggle_m2.chon runs/kaggle/ketqua            # chỉ in bảng và kết luận
python -m vision.kaggle_m2.chon runs/kaggle/ketqua --deploy   # thay mô hình nếu đạt quy tắc
Sau khi đã thay, robust_val.json là điểm của chính mô hình mới: muốn lặp lại quyết định cũ thì thêm
--current runs/m2/robust_val_cu.json.
Công thức "basic" chỉ là đối chứng (1 seed) nên không được chọn.
Sau --deploy phải: sửa m2 trong vision/config.yaml theo công thức mới -> eval_robust
-> train_m2 --rescore -> train_m2 --fold 0 (đến 4) -> m2_service_probs -> fuse_grade -> export_onnx
-> cập nhật weights_sha256 -> benchmark.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from vision.common import load_config, resolve
from vision.eval_robust import MAX_CLEAN_QWK_DROP
from vision.kaggle_m2.chay import RUNS

MAIN_SEED = 42
NAME = "m2_grade_convnext_t"


def choose(runs: dict[str, dict], current: dict) -> dict:
    """runs: {"phone_42": robust_val, ...}; current: robust_val của mô hình đang dùng."""
    missing = {f"{a}_{s}" for a, s in RUNS} - runs.keys()
    if missing:
        raise SystemExit(f"Thiếu kết quả, chưa chọn được: {sorted(missing)}")
    recipes: dict[str, list[float]] = {}
    for tag, r in runs.items():
        if tag.startswith("basic_"):
            continue
        recipes.setdefault(tag.rsplit("_", 1)[0], []).append(r["score"])
    mean = {k: sum(v) / len(v) for k, v in recipes.items()}
    best = max(mean, key=mean.get)
    pick = runs[f"{best}_{MAIN_SEED}"]
    drop = current["goc"]["qwk"] - pick["goc"]["qwk"]
    ok = pick["score"] > current["score"] and drop <= MAX_CLEAN_QWK_DROP
    return {
        "mean_score": {k: round(v, 4) for k, v in mean.items()},
        "recipe": best,
        "tag": f"{best}_{MAIN_SEED}",
        "score": [current["score"], pick["score"]],
        "clean_qwk": [current["goc"]["qwk"], pick["goc"]["qwk"]],
        "replace": ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--deploy", action="store_true")
    ap.add_argument(
        "--current",
        type=Path,
        help="điểm val của mô hình đang dùng (mặc định runs/m2/robust_val.json)",
    )
    args = ap.parse_args()
    cfg = load_config()
    models = resolve(cfg, "models")
    current_file = args.current or resolve(cfg, "runs") / "m2/robust_val.json"
    current = json.loads(current_file.read_text("utf-8"))
    runs = {
        p.parent.name: json.loads(p.read_text("utf-8"))["robust_val"]
        for p in sorted(args.folder.glob("*/thu.json"))
    }
    for tag, r in {"đang dùng": current, **runs}.items():
        print(f"{tag:14s}", {k: v["qwk"] if isinstance(v, dict) else v for k, v in r.items()})
    result = choose(runs, current)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.deploy:
        return
    if not result["replace"]:
        raise SystemExit("Không đạt quy tắc: giữ mô hình đang dùng.")
    shutil.copy(args.folder / result["tag"] / f"{NAME}.pth", models / f"{NAME}.pth")
    # ONNX cũ được ưu tiên khi chạy: để lại thì dịch vụ vẫn dùng mô hình cũ
    (models / f"{NAME}.onnx").unlink(missing_ok=True)
    print("Đã thay trọng số. Chạy tiếp các lệnh ghi ở đầu file này")


if __name__ == "__main__":
    main()
