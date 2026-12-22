"""TH4 - Tự kiểm thử: M1 phải học thuộc được vài chục ô, nếu không thì pipeline nhãn có lỗi.

Tắt hết tăng cường, train trên ~50 ô đầu của tập train rồi đo mAP trên chính các ô đó.
Chạy: python -m vision.overfit_m1      -> runs/m1_overfit.json (mAP50 phải > 0,9)
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO

from vision.common import load_config, resolve, save_json

FRACTION = 0.006

# file riêng + hàm main vì dataloader trên Windows cần import lại module


def main() -> None:
    cfg = load_config()
    runs = resolve(cfg, "runs")
    common = {
        "data": str(resolve(cfg, "yolo_root") / "data.yaml"),
        "fraction": FRACTION,
        "imgsz": cfg["m1"]["imgsz"],
        "batch": 8,
        "workers": 0,
        "plots": False,
        "project": str(runs),
        "exist_ok": True,
    }
    off = ("mosaic", "hsv_h", "hsv_s", "hsv_v", "fliplr", "scale", "translate", "degrees")
    model = YOLO(cfg["m1"]["model"])
    model.train(
        epochs=60,
        val=False,
        seed=cfg["seed"],
        name="m1_overfit",
        erasing=0,
        **dict.fromkeys(off, 0),
        **common,
    )
    last = YOLO(str(runs / "m1_overfit" / "weights" / "last.pt"))
    r = last.val(split="train", name="m1_overfit_val", **common)
    out = {"fraction": FRACTION, "epochs": 60, "train_mAP50": float(r.box.map50)}
    save_json(out, runs / "m1_overfit.json")
    print(out)


if __name__ == "__main__":
    main()
