"""Chạy đúng 7 lần train M2 của chay.py trên máy này, lần lượt từng lần (một GPU).

Lần nào xong (có thu.json) thì bỏ qua, nên bị ngắt vẫn chạy tiếp được. Chỉ báo số trên val.
Bật runs/tools/temp_guard.sh trước khi chạy.

python -m vision.kaggle_m2.tren_may      # -> runs/m2_thu/<công thức>_<seed>/
python -m vision.kaggle_m2.chon runs/m2_thu
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

from vision.common import ROOT, load_config, resolve
from vision.kaggle_m2.chay import RUNS


def main() -> None:
    out = resolve(load_config(), "runs") / "m2_thu"
    for i, (aug, seed) in enumerate(RUNS, 1):
        dst = out / f"{aug}_{seed}"
        if (dst / "thu.json").exists():
            print(f"[{i}/{len(RUNS)}] {dst.name}: đã có", flush=True)
            continue
        dst.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-X", "utf8", "-m", "vision.train_m2", "--aug", aug]
        cmd += ["--seed", str(seed), "--epochs", "20", "--ema", "0.99", "--out", str(dst)]
        t0 = time.time()
        with open(dst / "log.txt", "w", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=log).returncode
        if code:
            raise SystemExit(f"{dst.name} lỗi (mã {code}), xem {dst / 'log.txt'}")
        r = json.loads((dst / "thu.json").read_text("utf-8"))["robust_val"]
        took = f"{time.time() - t0:.0f} giây"
        print(
            f"[{i}/{len(RUNS)}] {dst.name}: {took}, điểm {r['score']}, gốc {r['goc']}", flush=True
        )


if __name__ == "__main__":
    main()
