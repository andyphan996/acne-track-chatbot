"""TH4 - Loại tổn thương: train bộ phân loại trên ô cắt và YOLO 5 lớp (báo mAP từng loại).

Bộ phân loại (dùng trong service): nhận ô quanh từng tổn thương, trả về 1 trong 5 loại
(vision.lesion_types.TYPES). Chọn epoch và tổ hợp dữ liệu theo macro-F1 trên val.

YOLO 5 lớp chỉ để báo mAP@0.5 theo từng loại như yêu cầu TH4; service không dùng.

Chạy: python -m vision.train_types --sources hf            # thử từng tổ hợp dữ liệu
      python -m vision.train_types --sources hf scu
      python -m vision.train_types --audit-labels          # soát nhãn từng nguồn
      python -m vision.train_types --deploy                # chọn theo val, chép sang models/
      python -m vision.train_types --detector              # YOLO 5 lớp
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # không để ultralytics tự cài gói

import argparse
import json
import math
import shutil
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from vision.common import load_config, resolve, save_json, seed_everything
from vision.lesion_types import CROP_SIZE, MEAN, STD, TYPES, assign_types, crop_lesion

LOAD_ZOOM = 1.5  # cắt sẵn rộng hơn để còn dịch / phóng ngẫu nhiên khi train
LOAD_SIZE = round(CROP_SIZE * LOAD_ZOOM)


class CropDataset(Dataset):
    """Ô cắt sẵn, để trên đĩa (memmap): vài chục nghìn ô, mỗi worker giữ riêng thì hết RAM."""

    def __init__(self, df: pd.DataFrame, img_dir, cache, train: bool):
        size, zoom = (LOAD_SIZE, LOAD_ZOOM) if train else (CROP_SIZE, 1.0)
        self.labels, self.shape = [], (len(df), 3, size, size)
        self.cache = str(cache)
        arr = np.memmap(self.cache, dtype=np.uint8, mode="w+", shape=self.shape)
        for fname, g in df.groupby("file"):
            with Image.open(img_dir / fname) as src:
                im = src.convert("RGB")
            for r in g.itertuples():
                crop = crop_lesion(im, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, zoom, size)
                arr[len(self.labels)] = np.asarray(crop).transpose(2, 0, 1)
                self.labels.append(TYPES.index(r.type))
        arr.flush()
        del arr
        self.crops = None  # mở lại trong từng worker
        norm = [T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN.tolist(), STD.tolist())]
        aug = [
            T.RandomAffine(180, translate=(0.06, 0.06), scale=(0.8, 1.25)),
            T.CenterCrop(CROP_SIZE),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        ]
        self.tf = T.Compose([*(aug if train else []), *norm])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self.crops is None:
            self.crops = np.memmap(self.cache, dtype=np.uint8, mode="r", shape=self.shape)
        return self.tf(torch.from_numpy(np.array(self.crops[i]))), self.labels[i]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            z = model(x.to(device))
        out.append(torch.softmax(z.float(), 1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(out), np.concatenate(ys)


def summary(
    p: np.ndarray, y: np.ndarray, nodule_min_prob: float = 0.0, dark_min_prob: float = 0.0
) -> dict:
    pred, ids = (
        assign_types(p, nodule_min_prob, dark_min_prob),
        sorted(set(y.tolist())),
    )  # chỉ các loại có trong tập này
    rep = classification_report(
        y, pred, labels=ids, target_names=[TYPES[i] for i in ids], output_dict=True, zero_division=0
    )
    return {
        "n": len(y),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, labels=ids, average="macro", zero_division=0)),
        "per_type": {TYPES[i]: rep[TYPES[i]] for i in ids},
        "confusion": confusion_matrix(y, pred, labels=list(range(len(TYPES)))).tolist(),
    }


def evaluate(model, loaders: dict, device) -> dict:
    """Số liệu riêng từng nguồn; mean_macro_f1 = trung bình các nguồn, dùng để chọn mô hình."""
    out = {src: summary(*predict(model, dl, device)) for src, dl in loaders.items()}
    return {"mean_macro_f1": float(np.mean([m["macro_f1"] for m in out.values()])), **out}


def train_classifier(cfg: dict, sources: list[str], epochs: int | None) -> None:
    c, smoke = cfg["types"], epochs is not None
    tag = "smoke" if smoke else "+".join(sources)
    root, runs = resolve(cfg, "acne6_root"), resolve(cfg, "runs") / "types" / tag
    runs.mkdir(parents=True, exist_ok=True)
    epochs = epochs or c["epochs"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(root / "boxes.csv")
    tr = df[(df["subset"] == "train") & df["source"].isin(sources)]
    # chặn loại quá đông của một nguồn (nhân mụn AcneSCU ~7.000 hộp) lấn át phần còn lại
    tr = pd.concat(
        g.sample(min(len(g), c["max_per_source_type"]), random_state=cfg["seed"])
        for _, g in tr.groupby(["source", "type"])
    )
    train_dl = DataLoader(
        CropDataset(tr, root / "images", runs / "crops_train.dat", True),
        c["batch"],
        shuffle=True,
        drop_last=True,
        num_workers=c["workers"],
        persistent_workers=c["workers"] > 0,
    )
    # val/test luôn gồm mọi nguồn, để các tổ hợp dữ liệu train so được với nhau
    ev = {
        s: {
            src: DataLoader(
                CropDataset(g, root / "images", runs / f"crops_{s}_{src}.dat", False), c["batch"]
            )
            for src, g in df[df["subset"] == s].groupby("source")
        }
        for s in ("val", "test")
    }
    print(tag, "train", len(train_dl.dataset), {s: list(v) for s, v in ev.items()}, flush=True)
    model = timm.create_model(c["model"], pretrained=True, num_classes=len(TYPES)).to(device)
    n = np.bincount(train_dl.dataset.labels, minlength=len(TYPES))
    w = np.sqrt(n.sum() / (len(TYPES) * n))  # căn bậc hai: nốt hiếm được tăng nhưng không quá đà
    crit = nn.CrossEntropyLoss(
        weight=torch.tensor(w, dtype=torch.float32, device=device), label_smoothing=0.1
    )
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    steps, warm = epochs * len(train_dl), len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warm
            if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
        ),
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, bad, hist, path = -1.0, 0, [], runs / "best.pth"
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        m = evaluate(model, ev["val"], device)
        f1 = {f"val_f1_{k}": v["macro_f1"] for k, v in m.items() if isinstance(v, dict)}
        hist.append({"epoch": ep, "loss": tot / warm, "val_f1": m["mean_macro_f1"], **f1})
        print({k: round(v, 4) for k, v in hist[-1].items()}, f"{time.time() - t0:.0f}s", flush=True)
        if m["mean_macro_f1"] > best:
            best, bad = m["mean_macro_f1"], 0
            torch.save(
                {"model": c["model"], "types": TYPES, "state_dict": model.state_dict()}, path
            )
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(torch.load(path, map_location=device)["state_dict"])
    pd.DataFrame(hist).to_csv(runs / "history.csv", index=False)
    report = {
        "sources": sources,
        "train_boxes": dict(zip(TYPES, n.tolist(), strict=True)),
        "val": evaluate(model, ev["val"], device),
        "test": evaluate(model, ev["test"], device),
        "test_majority_accuracy": {
            src: float(np.bincount(dl.dataset.labels).max() / len(dl.dataset))
            for src, dl in ev["test"].items()
        },
    }
    save_json(report, runs / "eval.json")
    print(json.dumps(report, ensure_ascii=False))


def deploy_best(cfg: dict) -> None:
    """Chọn tổ hợp dữ liệu có mean_macro_f1 cao nhất trên VAL, chép trọng số sang models/."""
    runs = resolve(cfg, "runs") / "types"
    res = {p.parent.name: json.loads(p.read_text("utf-8")) for p in runs.glob("*/eval.json")}
    res.pop("smoke", None)
    banned = set(cfg["types"]["excluded_sources"])
    ok = [k for k, v in res.items() if not banned & set(v["sources"])]
    best = max(ok, key=lambda k: res[k]["val"]["mean_macro_f1"])
    pth = resolve(cfg, "models") / "lesion_type_convnext_t.pth"
    shutil.copy(runs / best / "best.pth", pth)
    pth.with_suffix(".onnx").unlink(missing_ok=True)  # service ưu tiên ONNX, đừng để bản cũ lại
    save_json(
        {
            "chosen": best,
            "chosen_by": "mean_macro_f1 trên val",
            "excluded_sources": sorted(banned),
            "runs": res,
        },
        runs / "types_eval.json",
    )
    for k, v in res.items():
        print(
            k,
            {
                s: {a: round(b["macro_f1"], 3) for a, b in v[s].items() if a != "mean_macro_f1"}
                for s in ("val", "test")
            },
        )
    print("Chọn:", best, "- chạy tiếp: python -m vision.export_onnx")


def audit_labels(cfg: dict) -> None:
    """Loại có bị gán theo mức độ của cả ảnh không: tỉ lệ từng loại theo mức ACNE04, tập train."""
    df = pd.read_csv(resolve(cfg, "acne6_root") / "boxes.csv")
    level = pd.read_csv(resolve(cfg, "metadata")).set_index("file_name")["level"]
    df = df[df["is_acne04"] & (df["subset"] == "train")]
    out = {}
    for src, g in df.groupby("source"):
        t = pd.crosstab(g["source_name"].map(level), g["type"]).reindex(columns=TYPES, fill_value=0)
        print(src, t, sep="\n")
        out[src] = {
            "boxes_by_level": {str(int(k)): r.to_dict() for k, r in t.iterrows()},
            "images": int(g["file"].nunique()),
            "images_single_type": int((g.groupby("file")["type"].nunique() == 1).sum()),
        }
    save_json(out, resolve(cfg, "runs") / "types" / "types_label_audit.json")


def train_detector(cfg: dict, epochs: int | None) -> None:
    from ultralytics import YOLO

    from vision.augment import photometric_transforms

    m1, runs = cfg["m1"], resolve(cfg, "runs")
    data = str(resolve(cfg, "acne6_root") / "yolo" / "data.yaml")
    name = "types_det_smoke" if epochs else "types_det"
    # khởi tạo từ M1: đã biết tổn thương trông thế nào trên ô 640
    model = YOLO(str(resolve(cfg, "models") / "m1_lesion_yolo11s.pt"))
    model.train(
        data=data,
        epochs=epochs or cfg["types"]["detector_epochs"],
        imgsz=m1["imgsz"],
        batch=m1["batch"],
        patience=15,
        workers=m1["workers"],
        project=str(runs),
        name=name,
        exist_ok=True,
        seed=cfg["seed"],
        deterministic=False,
        degrees=10.0,
        scale=0.5,
        hsv_s=0.5,
        close_mosaic=10,
        augmentations=photometric_transforms(),
    )
    best = YOLO(str(model.trainer.save_dir / "weights" / "best.pt"))
    report = {}
    for split in ("val", "test"):
        r = best.val(
            data=data,
            split=split,
            imgsz=m1["imgsz"],
            batch=m1["batch"],
            project=str(runs),
            name=f"{name}_{split}",
            exist_ok=True,
            verbose=False,
        )
        ap50 = {TYPES[c]: float(r.box.ap50[i]) for i, c in enumerate(r.box.ap_class_index)}
        report[split] = {
            "mAP50": float(r.box.map50),
            "mAP50_95": float(r.box.map),
            "ap50_per_type": ap50,
        }
    save_json(report, runs / "types" / f"{name}_eval.json")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", action="store_true", help="train YOLO 5 lớp")
    ap.add_argument("--sources", nargs="+", default=["hf", "scu"], help="nguồn để train")
    ap.add_argument("--audit-labels", action="store_true", help="soát nhãn loại theo mức độ")
    ap.add_argument("--deploy", action="store_true", help="chọn tổ hợp tốt nhất trên val")
    ap.add_argument("--epochs", type=int, help="ghi đè số epoch (chạy thử)")
    args = ap.parse_args()
    cfg = load_config()
    seed_everything(cfg["seed"])
    if args.audit_labels:
        audit_labels(cfg)
    elif args.deploy:
        deploy_best(cfg)
    elif args.detector:
        train_detector(cfg, args.epochs)
    else:
        train_classifier(cfg, args.sources, args.epochs)


if __name__ == "__main__":
    main()
