"""Huấn luyện M2 - phân độ mụn trứng cá toàn ảnh (ConvNeXt-T, 4 mức Hayashi),
kèm hiệu chỉnh Conformal Prediction (độ phủ 90%) cho tập mức độ trả về.

Chạy: uv run python -m vision.train_m2
      uv run python -m vision.train_m2 --eval-only   # đánh giá lại, ghi runs/m2/m2_repeat.json
      uv run python -m vision.train_m2 --aug phone_far --seed 43 --out runs/m2_thu/xa_43
                                                      # thử công thức khác, không đụng models/
      uv run python -m vision.train_m2 --fold 0       # train không có phần 0 -> runs/m2_oof/0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from timm.utils import ModelEmaV2
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

from vision.common import load_config, resolve, save_json, seed_everything
from vision.conformal import (
    evaluate_sets,
    lac_calibrate,
    lac_sets,
    ordinal_aps_calibrate,
    ordinal_aps_sets,
    ordinal_calibrate,
    ordinal_sets,
)
from vision.eval_robust import load_images, robust_report, torch_predictor

CACHE_LONG_SIDE = 768  # ảnh gốc ~3000px, thu nhỏ một lần cho nhanh


def build_cache(df: pd.DataFrame, cfg: dict) -> Path:
    src = resolve(cfg, "images")
    dst = src.parent / f"cache_{CACHE_LONG_SIDE}"
    dst.mkdir(parents=True, exist_ok=True)
    for name in df["file_name"]:
        out = dst / name
        if out.exists():
            continue
        with Image.open(src / name) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((CACHE_LONG_SIDE, CACHE_LONG_SIDE), Image.LANCZOS)
            im.save(out, quality=95)
    return dst


class FarFace:
    """Đôi khi đẩy mặt ra xa (chiếm 50-95% khung), như selfie cầm máy xa."""

    def __init__(self, p: float = 0.35, low: float = 0.5, high: float = 0.95):
        self.p, self.low, self.high = p, low, high

    def __call__(self, im: Image.Image) -> Image.Image:
        from vision.eval_robust import put_far

        r = torch.rand(4).tolist()
        if r[0] >= self.p:
            return im
        k = self.low + (self.high - self.low) * r[1]
        return Image.fromarray(put_far(np.asarray(im), k, r[2], r[3]))


class PhonePhoto:
    """Phần ánh sáng, nhiễu, mờ, nén của TH3 (vision.augment), dùng chung với M1 và M3."""

    def __init__(self):
        import albumentations as A

        from vision.augment import photometric_transforms

        self.aug = A.Compose(photometric_transforms())

    def seed(self, seed: int) -> None:
        self.aug.set_random_seed(seed)

    def __call__(self, im: Image.Image) -> Image.Image:
        return Image.fromarray(self.aug(image=np.asarray(im))["image"])


def phone_transforms(size: int, far: bool):
    return T.Compose(
        [
            *([FarFace()] if far else []),
            T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.85, 1.15), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomRotation(12),
            PhonePhoto(),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def seed_worker(_worker_id: int) -> None:
    """Mỗi tiến trình đọc ảnh một chuỗi ngẫu nhiên riêng, lặp lại được theo seed."""
    info = torch.utils.data.get_worker_info()
    for t in getattr(info.dataset.tf, "transforms", []):
        if isinstance(t, PhonePhoto):
            t.seed(info.seed % 2**32)


def transforms(size: int, train: bool, aug: str = "basic"):
    if train and aug != "basic":
        return phone_transforms(size, far=aug == "phone_far")
    norm = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    if not train:
        return T.Compose(
            [
                T.ToImage(),
                T.Resize((size, size), antialias=True),
                T.ToDtype(torch.float32, scale=True),
                norm,
            ]
        )
    # tăng cường mô phỏng ảnh điện thoại: sáng, nhiệt độ màu, mờ, nén JPEG, góc nghiêng
    return T.Compose(
        [
            T.ToImage(),
            T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.85, 1.15), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomRotation(12),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.03),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
            T.RandomApply([T.JPEG((40, 95))], p=0.3),
            T.ToDtype(torch.float32, scale=True),
            norm,
        ]
    )


def fold_ids(levels: pd.Series, folds: int, seed: int) -> np.ndarray:
    """Phần (0..folds-1) của từng ảnh train, phân tầng theo mức độ.

    ACNE04 không công bố mã người nên không chia theo người được, giống cách chia train/test gốc.
    """
    out = np.empty(len(levels), dtype=int)
    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for k, (_, held) in enumerate(split.split(levels, levels)):
        out[held] = k
    return out


def fold_record(cfg: dict, seed: int, fold: int, names: pd.Series, ids: np.ndarray) -> dict:
    """Dấu của một mô hình phụ: bỏ những ảnh nào, train theo công thức nào.

    vision.m2_service_probs so lại, để không ảnh nào bị dự đoán bởi mô hình đã học chính nó.
    """
    held = "\n".join(sorted(names[ids == fold]))
    keys = ("model", "img_size", "augment", "epochs", "ema", "lr", "batch", "oof_folds")
    return {
        "fold": fold,
        "seed": seed,
        "n_train": int((ids != fold).sum()),
        "held_out_sha256": hashlib.sha256(held.encode()).hexdigest(),
        "recipe": {k: cfg["m2"].get(k) for k in keys},
    }


class GradeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, tf):
        self.names = df["file_name"].tolist()
        self.labels = df["level"].astype(int).tolist()
        self.img_dir = img_dir
        self.tf = tf

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        with Image.open(self.img_dir / self.names[i]) as im:
            x = self.tf(im.convert("RGB"))
        return x, self.labels[i]


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x) + model(torch.flip(x, dims=[3]))  # TTA lật ngang
        probs.append(torch.softmax(logits.float() / 2, dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = probs.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "mae_grade": float(np.abs(pred - y).mean()),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, help="ghi đè số epoch (chạy thử)")
    ap.add_argument("--limit", type=int, help="chỉ dùng N ảnh mỗi tập (chạy thử)")
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="không train: đánh giá lại trọng số trong models/, so với kết quả đã lưu (TH10)",
    )
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="không train: ghi lại kết quả và conformal cho trọng số vừa cài vào models/",
    )
    ap.add_argument("--aug", choices=["basic", "phone", "phone_far"], help="ghi đè m2.augment")
    ap.add_argument("--seed", type=int, help="ghi đè seed (đo độ dao động)")
    ap.add_argument("--ema", type=float, help="ghi đè m2.ema (0 = tắt)")
    ap.add_argument("--out", type=Path, help="thư mục riêng cho lần thử: chỉ báo số trên val")
    ap.add_argument("--fold", type=int, help="bỏ phần này của tập train (dự đoán K-fold, TH-W6)")
    args = ap.parse_args()
    cfg = load_config()
    m2 = dict(cfg["m2"])
    split_seed = cfg["seed"]  # --seed chỉ đổi khởi tạo và tăng cường, không đổi cách chia phần
    if args.fold is not None:
        if not 0 <= args.fold < m2["oof_folds"]:
            ap.error(f"--fold phải từ 0 đến {m2['oof_folds'] - 1}")
        if args.rescore or args.eval_only:
            ap.error("--fold luôn train mô hình phụ, không đi cùng --rescore hoặc --eval-only")
        trial = args.epochs or args.limit  # chạy thử thì không ghi đè mô hình phụ thật
        args.out = args.out or resolve(cfg, "runs") / (
            "m2_smoke" if trial else f"m2_oof/{args.fold}"
        )
    smoke = bool(args.epochs or args.limit) and not args.out
    m2["augment"] = args.aug or m2.get("augment", "basic")
    if args.ema is not None:
        m2["ema"] = args.ema
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs:
        m2["epochs"] = args.epochs
        m2["warmup_epochs"] = min(m2["warmup_epochs"], args.epochs)
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị: {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    meta = pd.read_csv(resolve(cfg, "metadata"))
    img_dir = build_cache(meta, cfg)
    parts = {s: meta[meta["subset"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if args.fold is not None:
        ids = fold_ids(parts["train"]["level"], m2["oof_folds"], split_seed)
        used = {**cfg, "m2": m2}
        record = fold_record(used, cfg["seed"], args.fold, parts["train"]["file_name"], ids)
        parts["train"] = parts["train"][ids != args.fold].reset_index(drop=True)
    if args.limit:
        parts = {
            s: p.sample(min(args.limit, len(p)), random_state=cfg["seed"]).reset_index(drop=True)
            for s, p in parts.items()
        }
    print({s: len(p) for s, p in parts.items()})

    train_tf = transforms(m2["img_size"], True, m2["augment"])
    train_ds = GradeDataset(parts["train"], img_dir, train_tf)
    if m2["balanced_sampler"]:
        counts = parts["train"]["level"].value_counts().sort_index().values
        w = (1.0 / counts)[parts["train"]["level"].values]
        sampler = WeightedRandomSampler(
            torch.as_tensor(w, dtype=torch.double), num_samples=len(w), replacement=True
        )
    else:
        sampler = None
    kw = {"num_workers": m2["workers"], "pin_memory": True, "persistent_workers": m2["workers"] > 0}
    train_dl = DataLoader(
        train_ds,
        batch_size=m2["batch"],
        sampler=sampler,
        shuffle=sampler is None,
        drop_last=True,
        worker_init_fn=seed_worker,
        **kw,
    )
    eval_dl = {
        s: DataLoader(
            GradeDataset(parts[s], img_dir, transforms(m2["img_size"], False)),
            batch_size=m2["batch"],
            shuffle=False,
            **kw,
        )
        for s in ("val", "test")
    }

    model = timm.create_model(m2["model"], pretrained=True, num_classes=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=m2["lr"], weight_decay=m2["weight_decay"])
    steps = m2["epochs"] * len(train_dl)
    warm = m2["warmup_epochs"] * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        ),
    )
    crit = nn.CrossEntropyLoss(label_smoothing=m2["label_smoothing"])
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    # ema > 0: lấy trọng số trung bình trượt của epoch CUỐI, val không dùng để chọn epoch
    ema = ModelEmaV2(model, decay=m2["ema"]) if m2.get("ema") else None

    models_dir = resolve(cfg, "models")
    if smoke:  # chạy thử không ghi đè trọng số / kết quả thật
        models_dir = resolve(cfg, "runs") / "m2_smoke"
    if args.out:
        models_dir = args.out
    models_dir.mkdir(parents=True, exist_ok=True)
    best_path = models_dir / "m2_grade_convnext_t.pth"
    run_dir = args.out or resolve(cfg, "runs") / ("m2_smoke" if smoke else "m2")
    run_dir.mkdir(parents=True, exist_ok=True)
    mark = run_dir / "fold.json"  # chỉ có khi train xong: bị ngắt giữa chừng thì không được dùng
    if args.fold is not None:
        mark.unlink(missing_ok=True)
    history, best_score, bad = [], -1.0, 0
    no_train = args.eval_only or args.rescore
    for epoch in range(1, (0 if no_train else m2["epochs"]) + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            tot += loss.item() * len(y)
            n += len(y)
        current = ema.module if ema else model
        vp, vy = predict(current, eval_dl["val"], device)
        vm = metrics(vp, vy)
        history.append(
            {"epoch": epoch, "loss": tot / n, **{k: v for k, v in vm.items() if k != "confusion"}}
        )
        print(
            f"ep {epoch:02d} loss {tot / n:.4f} val acc {vm['accuracy']:.3f} "
            f"qwk {vm['qwk']:.3f} f1 {vm['macro_f1']:.3f} ({time.time() - t0:.0f}s)"
        )
        if ema or vm["qwk"] > best_score:
            best_score, bad = vm["qwk"], 0
            torch.save(
                {
                    "model": m2["model"],
                    "img_size": m2["img_size"],
                    "state_dict": current.state_dict(),
                },
                best_path,
            )
        else:
            bad += 1
            if bad >= m2["patience"]:
                print("Dừng sớm.")
                break
    if history:
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    model.load_state_dict(torch.load(best_path, map_location=device)["state_dict"])
    vp, vy = predict(model, eval_dl["val"], device)
    if args.fold is not None:  # mô hình phụ, chỉ để dự đoán phần bị bỏ (vision.m2_service_probs)
        sha = hashlib.sha256(best_path.read_bytes()).hexdigest()
        save_json({**record, "n_train": len(parts["train"]), "weights_sha256": sha}, mark)
        return
    if args.out:  # lần thử: chỉ nhìn val, không chạm test
        images = load_images(parts["val"]["file_name"], img_dir)
        rep = robust_report(torch_predictor(model, m2["img_size"], device), images, vy)
        recipe = {k: m2.get(k) for k in ("augment", "epochs", "ema", "lr", "batch")}
        rep = {"recipe": recipe, "seed": cfg["seed"], "val": metrics(vp, vy), "robust_val": rep}
        save_json(rep, run_dir / "thu.json")
        print(json.dumps(rep, ensure_ascii=False))
        return
    tp, ty = predict(model, eval_dl["test"], device)
    if args.eval_only:
        cols = [f"p{k}" for k in range(4)]
        rep = {}
        for name, pr in (("val", vp), ("test", tp)):
            old = pd.read_csv(run_dir / f"m2_{name}_probs.csv")[cols].to_numpy()
            rep[name] = {
                "max_abs_prob_diff": float(np.abs(old - pr).max()),
                "same_prediction": float((old.argmax(1) == pr.argmax(1)).mean()),
                **metrics(pr, vy if name == "val" else ty),
            }
        save_json(rep, run_dir / "m2_repeat.json")
        print(json.dumps(rep, indent=2))
        return
    alpha = m2["conformal_alpha"]
    q_lac = lac_calibrate(vp, vy, alpha)
    q_ord = ordinal_calibrate(vp, vy, alpha)
    q_aps = ordinal_aps_calibrate(vp, vy, alpha)
    sets_ord = ordinal_sets(tp, q_ord)
    report = {
        "val": metrics(vp, vy),
        "test": metrics(tp, ty),
        "baseline_majority_test": metrics(
            np.eye(4)[np.full(len(ty), np.bincount(parts["train"]["level"]).argmax())], ty
        ),
        "conformal": {
            "alpha": alpha,
            "lac": {"qhat": q_lac, **evaluate_sets(lac_sets(tp, q_lac), ty)},
            "ordinal": {"qhat": q_ord, **evaluate_sets(sets_ord, ty)},
            "ordinal_aps": {"qhat": q_aps, **evaluate_sets(ordinal_aps_sets(tp, q_aps), ty)},
            "note": "Hiệu chỉnh trên tập val" + ("." if ema else " (cũng dùng chọn epoch)."),
        },
    }
    save_json(report, run_dir / "m2_eval.json")
    save_json(
        {"method": "ordinal", "qhat": q_ord, "alpha": alpha, "qhat_lac": q_lac},
        models_dir / "m2_conformal.json",
    )
    for name, pr, df in (("val", vp, parts["val"]), ("test", tp, parts["test"])):
        out = df[["file_name", "level"]].copy()
        out[[f"p{k}" for k in range(4)]] = pr
        out.to_csv(run_dir / f"m2_{name}_probs.csv", index=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
