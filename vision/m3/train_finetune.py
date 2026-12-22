"""KG2 (cách 2) – fine-tune EfficientNet-B3 với focal loss, lấy mẫu cân bằng, augmentation mạnh.

Cần GPU: máy Khang không có GPU NVIDIA nên chạy trên Google Colab / Kaggle Notebook:

    !git clone <repo> && cd acne-track-chatbot && pip install -r requirements-khang.txt
    # tải data/m3/ (ảnh + dataset.csv) lên Drive rồi trỏ --dataset tới đó
    !python -m vision.m3.train_finetune --arch efficientnet_b3 --epochs 25

Đầu ra: artifacts/m3_finetune/{best.pt, conformal.json, metrics.json, report.md}
So sánh report.md này với artifacts/m3/report.md (cách 1) để chọn mô hình.
Xuất ONNX: python -m vision.m3.export_onnx --torch-model artifacts/m3_finetune/best.pt --art artifacts/m3_finetune
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from vision.m3.backbone import IMAGENET, Preprocess, load_image, preprocess
from vision.m3.conformal import Conformal, evaluate_sets, repeated_split_coverage
from vision.m3.data.sources import ROOT
from vision.m3.metrics import by_fitzpatrick, by_source, classification_metrics, most_confused
from vision.m3.train_head import report_md

ARCHS = {
    # tên -> (hàm torchvision, tên weights, kích thước ảnh)
    "efficientnet_b3": ("efficientnet_b3", "IMAGENET1K_V1", 300),
    "convnext_tiny": ("convnext_tiny", "IMAGENET1K_V1", 224),
    "mobilenet_v3_small": ("mobilenet_v3_small", "IMAGENET1K_V1", 224),
}


def build_model(arch: str, n_classes: int, pretrained: bool):
    import torchvision
    from torch import nn

    fn_name, weights, _ = ARCHS[arch]
    m = getattr(torchvision.models, fn_name)(weights=weights if pretrained else None)
    last = m.classifier[-1]
    m.classifier[-1] = nn.Linear(last.in_features, n_classes)
    return m


class FocalLoss:
    def __init__(self, gamma: float = 2.0, weight=None):
        self.gamma, self.weight = gamma, weight

    def __call__(self, logits, target):
        import torch
        import torch.nn.functional as F

        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))  # xác suất lớp đúng
        return ((1 - pt) ** self.gamma * ce).mean()


class PhoneAug:
    """TH3 của Thọ (vision.augment.phone_augment): ánh sáng, nhiệt độ màu, mờ, nhiễu, nén JPEG, nghiêng mặt.

    Ở cấp module để DataLoader nhiều worker pickle được.
    """

    def __init__(self, strength: float = 1.0):
        self.strength = strength
        self._aug = None

    def __call__(self, im):
        from PIL import Image

        if self._aug is None:
            from vision.augment import phone_augment

            self._aug = phone_augment(with_boxes=False, strength=self.strength)
        return Image.fromarray(self._aug(image=np.asarray(im))["image"])


def phone_aug_available() -> bool:
    try:
        import albumentations  # noqa: F401

        from vision.augment import phone_augment  # noqa: F401
    except Exception:
        return False
    return True


def make_datasets(rows, classes, cfg: Preprocess, aug_strength: float = 1.0):
    import torch
    from torchvision import transforms as T

    idx = {c: i for i, c in enumerate(classes)}
    if phone_aug_available():
        # augmentation dùng chung với M1, M2 (TH3 của Thọ) + cắt ngẫu nhiên
        train_tf = T.Compose([
            PhoneAug(aug_strength),
            T.RandomResizedCrop(cfg.size, scale=(0.5, 1.0)),
            T.ToTensor(),
            T.Normalize(cfg.mean, cfg.std),
        ])
    else:
        print("Không có albumentations / vision.augment -> dùng augmentation mặc định của torchvision")
        train_tf = T.Compose([
            T.RandomResizedCrop(cfg.size, scale=(0.5, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(int(15 * aug_strength)),
            T.ColorJitter(0.35 * aug_strength, 0.35 * aug_strength, 0.25 * aug_strength, 0.04 * aug_strength),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
            T.ToTensor(),
            T.Normalize(cfg.mean, cfg.std),
        ])

    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    return (ImageDS(by["train"], idx, cfg, train_tf), ImageDS(by["val"], idx, cfg),
            ImageDS(by["test"], idx, cfg), by)


class ImageDS:
    """Dataset ở cấp module để DataLoader nhiều worker pickle được (Windows dùng spawn)."""

    def __init__(self, items, idx, cfg: Preprocess, train_tf=None):
        self.items, self.idx, self.cfg, self.train_tf = items, idx, cfg, train_tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch

        r = self.items[i]
        path = ROOT / r["path"]
        x = self.train_tf(load_image(path)) if self.train_tf else torch.from_numpy(preprocess(path, self.cfg))
        return x, self.idx[r["label"]]


def predict_probs(model, ds, device, batch=32):
    import torch

    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2)
    ps, ys = [], []
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            ps.append(torch.softmax(model(x.to(device)), -1).float().cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)


def train(dataset: Path, out: Path, arch: str, epochs: int, batch: int, lr: float, pretrained: bool,
          patience: int = 5, seed: int = 42, max_steps: int = 0) -> dict:
    import torch
    from sklearn.metrics import f1_score

    torch.manual_seed(seed)
    with dataset.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    classes = sorted({r["label"] for r in rows})
    size = ARCHS[arch][2]
    cfg = Preprocess(size=size, resize=int(size * 1.07), mean=IMAGENET[0], std=IMAGENET[1])
    ds_tr, ds_va, ds_te, by = make_datasets(rows, classes, cfg)

    y_tr = np.array([classes.index(r["label"]) for r in by["train"]])
    counts = np.bincount(y_tr, minlength=len(classes)).astype(float)
    sample_w = 1.0 / counts[y_tr]
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(sample_w), num_samples=len(y_tr), replacement=True)
    loader = torch.utils.data.DataLoader(ds_tr, batch_size=batch, sampler=sampler, num_workers=2, drop_last=len(ds_tr) > batch)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(arch, len(classes), pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * len(loader), 1))
    loss_fn = FocalLoss(2.0)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    out.mkdir(parents=True, exist_ok=True)
    best, bad, history, step = -1.0, 0, [], 0
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if max_steps and step >= max_steps:
                break
        p_va, y_va = predict_probs(model, ds_va, device)
        f1 = float(f1_score(y_va, p_va.argmax(1), average="macro"))
        history.append({"epoch": ep + 1, "loss": float(loss.detach()), "val_macro_f1": f1})
        print(history[-1])
        if f1 > best:
            best, bad = f1, 0
            torch.save({"state_dict": model.state_dict(), "arch": arch, "classes": classes, "preprocess": cfg.to_dict()}, out / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                break
        if max_steps and step >= max_steps:
            break

    ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    p_va, y_va = predict_probs(model, ds_va, device)
    p_te, y_te = predict_probs(model, ds_te, device)
    cp = Conformal("aps", 0.1).fit(p_va, y_va)
    pred = p_te.argmax(1)
    m = classification_metrics(y_te, pred, classes, y_train=y_tr)
    m["by_fitzpatrick"] = by_fitzpatrick(y_te, pred, [r.get("fitzpatrick", "") for r in by["test"]], classes)
    m["most_confused"] = most_confused(m["confusion_matrix"], classes)
    m["by_source"] = by_source(y_te, pred, [r.get("source", "") for r in by["test"]], classes)
    m["conformal"] = {"method": "aps", "alpha": 0.1, "qhat": cp.qhat, **evaluate_sets(cp.predict_sets(p_te), y_te, classes)}
    m["selection"] = {"selected": f"finetune {arch}", "history": history}
    # cùng quy trình với train_head: đánh giá qua nhiều lần chia lại, hiệu chỉnh ngưỡng dùng thật trên val ∪ test
    p_cal, y_cal = np.concatenate([p_va, p_te]), np.concatenate([y_va, y_te])
    g_cal = [r.get("group", "") or r["path"] for r in by["val"] + by["test"]]
    m["conformal_resplit"] = {k: repeated_split_coverage(p_cal, y_cal, g_cal, k, 0.1) for k in ("aps", "lac")}
    cp_dep = Conformal("aps", 0.1).fit(p_cal, y_cal)
    cp_dep.save(out / "conformal.json")
    m["conformal"]["qhat_deploy"] = cp_dep.qhat
    m["conformal"]["n_calib_deploy"] = int(len(y_cal))
    m["val_macro_f1"] = float(f1_score(y_va, p_va.argmax(1), average="macro"))
    m["backbone"] = arch
    m["n"] = {"train": len(ds_tr), "val": len(ds_va), "test": len(ds_te)}
    (out / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(report_md(m, classes), encoding="utf-8")
    return m


def load_checkpoint(path: Path):
    """Trả (mô hình ảnh -> xác suất, Preprocess, classes, arch) cho export_onnx."""
    import torch

    from vision.m3.export_onnx import full_model

    ckpt = torch.load(path, map_location="cpu")
    net = build_model(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    return full_model(net.eval(), torch.nn.Identity()), Preprocess.from_dict(ckpt["preprocess"]), ckpt["classes"], ckpt["arch"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "m3" / "dataset.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "m3_finetune")
    ap.add_argument("--arch", choices=list(ARCHS), default="efficientnet_b3")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="dừng sớm sau N bước (để chạy thử)")
    args = ap.parse_args(argv)
    m = train(args.dataset, args.out, args.arch, args.epochs, args.batch, args.lr, not args.no_pretrained, max_steps=args.max_steps)
    print(f"macro-F1 test: {m['macro_f1']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
