"""Độ bền của M2 với ảnh điện thoại kém: tối, ám màu, mờ, nhiễu, nén, mặt ở xa.

Các phép biến đổi cố định (không ngẫu nhiên giữa hai lần chạy) nên so được nhiều mô hình với nhau.
Đây là ảnh ACNE04 bị làm xấu, KHÔNG phải ảnh điện thoại thật.

Quy tắc chọn mô hình (đặt trước khi train, chỉ dùng val):
1. Điểm = 0,5 x QWK ảnh gốc + 0,5 x QWK trung bình của các ảnh bị làm xấu.
2. Chọn công thức train có điểm trung bình qua các seed cao nhất; triển khai seed trong config,
   không lấy seed may mắn nhất.
3. Chỉ thay mô hình đang dùng nếu điểm cao hơn và QWK ảnh gốc không giảm quá 0,02.

Chạy: python -m vision.eval_robust [--weights models/m2_grade_convnext_t.pth] [--subset val]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

MAX_CLEAN_QWK_DROP = 0.02


def _cast(a: np.ndarray, r: float, b: float) -> np.ndarray:
    return np.clip(a * np.array([r, 1.0, b], dtype=np.float32), 0, 255).astype(np.uint8)


def _jpeg(a: np.ndarray, quality: int) -> np.ndarray:
    return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)


def _noise(a: np.ndarray, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(a.shape[0] * 10007 + a.shape[1])
    return np.clip(a + rng.normal(0, sigma, a.shape), 0, 255).astype(np.uint8)


def _downscale(a: np.ndarray, k: float) -> np.ndarray:
    h, w = a.shape[:2]
    small = cv2.resize(a, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def put_far(a: np.ndarray, k: float, dx: float = 0.5, dy: float = 0.5) -> np.ndarray:
    """Mặt ở xa máy: ảnh chỉ còn chiếm tỉ lệ k mỗi cạnh, nền là chính ảnh đó phóng to và làm mờ."""
    h, w = a.shape[:2]
    nh, nw = max(8, round(h * k)), max(8, round(w * k))
    tiny = cv2.resize(a, (max(2, w // 24), max(2, h // 24)), interpolation=cv2.INTER_AREA)
    out = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_CUBIC)
    top, left = round((h - nh) * dy), round((w - nw) * dx)
    small = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA)
    out[top : top + nh, left : left + nw] = small
    return out


def _combined(a: np.ndarray) -> np.ndarray:
    dark = _cast((a * 0.7).astype(np.uint8), 1.12, 0.8)
    return _jpeg(cv2.GaussianBlur(dark, (0, 0), 1.2), 50)


DEGRADE = {
    "goc": lambda a: a,
    "toi_40": lambda a: (a * 0.6).astype(np.uint8),
    "den_vang": lambda a: _cast(a, 1.15, 0.75),
    "den_xanh": lambda a: _cast(a, 0.85, 1.15),
    "mo": lambda a: cv2.GaussianBlur(a, (0, 0), 2),
    "nhieu": lambda a: _noise(a, 10),
    "thu_nho_50": lambda a: _downscale(a, 0.5),
    "tong_hop": _combined,
    "mat_o_xa_60": lambda a: put_far(a, 0.6),
}


def robust_report(
    predict_batch, images: list[np.ndarray], y: np.ndarray, batch: int = 32, preds=None
) -> dict:
    """predict_batch: danh sách ảnh RGB uint8 -> xác suất (n, 4). preds nhận dự đoán."""
    from vision.train_m2 import metrics

    out = {}
    for name, f in DEGRADE.items():
        p = np.concatenate(
            [
                predict_batch([f(a) for a in images[i : i + batch]])
                for i in range(0, len(images), batch)
            ]
        )
        m = metrics(p, y)
        if preds is not None:
            preds[name] = p.argmax(1)
        out[name] = {k: round(m[k], 4) for k in ("accuracy", "qwk", "macro_f1")}
        out[name]["mean_shift"] = round(float((p.argmax(1) - y).mean()), 3)
    bad = [v["qwk"] for k, v in out.items() if k != "goc"]
    out["score"] = round(0.5 * out["goc"]["qwk"] + 0.5 * float(np.mean(bad)), 4)
    return out


def torch_predictor(model, size: int, device):
    from vision.train_m2 import transforms

    tf = transforms(size, False)

    @torch.no_grad()
    def run(images):
        x = torch.stack([tf(Image.fromarray(a)) for a in images]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            z = model(x) + model(torch.flip(x, dims=[3]))
        return torch.softmax(z.float() / 2, dim=1).cpu().numpy()

    return run


def load_images(names, img_dir: Path) -> list[np.ndarray]:
    return [np.asarray(Image.open(img_dir / n).convert("RGB")) for n in names]


def main() -> None:
    import pandas as pd
    import timm

    from vision.common import load_config, resolve, save_json
    from vision.train_m2 import build_cache

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--subset", default="val", choices=["val", "test"])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(resolve(cfg, "metadata"))
    df = df[df["subset"] == args.subset].reset_index(drop=True)
    images = load_images(df["file_name"], build_cache(df, cfg))
    path = args.weights or resolve(cfg, "models") / "m2_grade_convnext_t.pth"
    ck = torch.load(path, map_location="cpu")
    model = timm.create_model(ck["model"], pretrained=False, num_classes=4)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    preds = {"file_name": df["file_name"], "level": df["level"]}
    run = torch_predictor(model, ck["img_size"], device)
    rep = robust_report(run, images, df["level"].values, preds=preds)
    for k, v in rep.items():
        print(k, v)
    out = args.out or resolve(cfg, "runs") / "m2" / f"robust_{args.subset}.json"
    save_json({"subset": args.subset, "n": len(df), **rep}, out)
    pd.DataFrame(preds).to_csv(out.with_suffix(".csv"), index=False)
    print("Đã lưu", out)


if __name__ == "__main__":
    main()
