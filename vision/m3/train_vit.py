"""KG2 (cách 3) – tinh chỉnh (fine-tune) mô hình ViT đã học sẵn cho M3. Cần GPU, chạy trên Kaggle.

    python -m vision.m3.train_vit --cv dinov2-base --out artifacts/m3_vit       # kiểm định chéo 5 phần
    python -m vision.m3.train_vit --final dinov2-base --out artifacts/m3_vit    # train bản dùng thật, xuất ONNX, đo test

`--seeds 4`: train 4 lần khác hạt giống rồi lấy trung bình trọng số thành MỘT mô hình (model soup), không chậm hơn khi dùng.

Chọn mô hình chỉ bằng kiểm định chéo trên train + val (chia theo nhóm ảnh), tập test chỉ để báo cáo.
`--final` cần oof_<tên>.npz của `--cv` để hiệu chỉnh ngưỡng conformal. File ONNX gồm mô hình phân loại và
CLIP ViT-B/32 (chỉ dùng cho đầu ra `skin`: ảnh có chụp da không).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from vision.m3.backbone import IMAGENET, Preprocess, build_feature_net, preprocess
from vision.m3.conformal import Conformal, evaluate_sets, repeated_split_coverage

ROOT = Path(__file__).resolve().parents[2]
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def _cfg(size: int, norm=IMAGENET) -> Preprocess:
    return Preprocess(size=size, resize=round(size * 8 / 7), mean=norm[0], std=norm[1])


MODELS = {
    # tên -> (mã Hugging Face, kiểu đặc trưng, tiền xử lý)
    "dinov2-base": ("facebook/dinov2-base", "cls", _cfg(224)),
    "dinov2-base-336": ("facebook/dinov2-base", "cls", _cfg(336)),
    "dinov2-base-reg": ("facebook/dinov2-with-registers-base", "cls", _cfg(224)),
    "dinov2-large": ("facebook/dinov2-large", "cls", _cfg(224)),
    "siglip2-base": ("google/siglip2-base-patch16-224", "pool", _cfg(224, HALF)),
}


def feature_net(name: str):
    """nn.Module: pixel (B,3,H,W) -> [đặc trưng chung ; trung bình các patch]."""
    import torch
    from torch import nn
    from transformers import AutoModel, SiglipVisionModel

    hf_id, kind, _ = MODELS[name]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = (AutoModel if kind == "cls" else SiglipVisionModel).from_pretrained(hf_id)
            self.skip = 1 + (getattr(self.m.config, "num_register_tokens", 0) or 0)

        def forward(self, x):
            out = self.m(pixel_values=x)
            h = out.last_hidden_state
            if kind == "cls":
                return torch.cat([h[:, 0], h[:, self.skip:].mean(1)], 1)
            return torch.cat([out.pooler_output, h.mean(1)], 1)

    return Net()


def layer_of(param: str, depth: int) -> int:
    """Lớp của tham số: -1 = phần nhúng ảnh, 0..depth-1 = khối transformer, depth = phần sau cùng."""
    for part in param.split("."):
        if part.isdigit():
            return int(part)
    return -1 if "embed" in param else depth


def param_groups(features, fc, lr: float, decay: float = 0.75) -> list[dict]:
    """Lớp càng gần đầu vào học càng chậm; head học nhanh gấp 10."""
    depth = features.m.config.num_hidden_layers
    groups = [{"params": [p], "lr": lr * decay ** (depth - layer_of(n, depth)), "weight_decay": 0.05 if p.ndim > 1 else 0.0}
              for n, p in features.named_parameters()]
    return groups + [{"params": [p], "lr": lr * 10, "weight_decay": 0.05 if p.ndim > 1 else 0.0} for p in fc.parameters()]


class TrainSet:
    def __init__(self, images, y, cfg: Preprocess):
        from torchvision import transforms as T

        from vision.m3.train_finetune import PhoneAug

        self.images, self.y = images, y
        self.tf = T.Compose([
            PhoneAug(1.0),
            T.RandomResizedCrop(cfg.size, scale=(0.35, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(cfg.mean, cfg.std),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(self.images[i]), self.y[i]


def fit(name: str, images, y, n_classes: int, epochs: int = 14, batch: int = 32, lr: float = 5e-5, seed: int = 0):
    """Train và trả (mạng đặc trưng, lớp Linear) đã lấy trung bình trượt (EMA) của trọng số."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    n = np.bincount(y, minlength=n_classes)
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(1 / np.sqrt(n[y])), len(y))
    loader = torch.utils.data.DataLoader(TrainSet(images, y, MODELS[name][2]), batch, sampler=sampler, num_workers=4, drop_last=True)
    features = feature_net(name).cuda()
    if features.m.config.hidden_size > 768:  # bản large tràn 16 GB của T4 nếu không tính lại kích hoạt
        features.m.gradient_checkpointing_enable()
    fc = nn.Linear(2 * features.m.config.hidden_size, n_classes).cuda()
    both = nn.ModuleList([features, fc])
    groups = param_groups(features, fc, lr)
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=epochs * len(loader), pct_start=0.15)
    scaler = torch.amp.GradScaler()
    ema = {k: v.detach().clone() for k, v in both.state_dict().items()}
    for _ in range(epochs):
        both.train()
        for x, t in loader:
            x, t = x.cuda(), t.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(fc(F.dropout(features(x), 0.3)), t, label_smoothing=0.1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(both.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                for k, v in both.state_dict().items():
                    if v.is_floating_point():
                        ema[k].mul_(0.99).add_(v, alpha=0.01)
                    else:
                        ema[k].copy_(v)
    both.load_state_dict(ema)
    return features.eval(), fc.eval()


def average_states(states: list[dict]) -> dict:
    """Trung bình trọng số của các lần train cùng xuất phát từ một mô hình học sẵn."""
    return {k: sum(s[k] for s in states) / len(states) if v.is_floating_point() else v for k, v in states[0].items()}


def fit_soup(name: str, images, y, n_classes: int, seeds, on_model=None):
    """Train mỗi seed một lần, trả mô hình có trọng số trung bình. `on_model(net)` được gọi với từng mô hình lẻ."""
    states = []
    for seed in seeds:
        net = fit(name, images, y, n_classes, seed=seed)
        if on_model:
            on_model(net)
        states.append([{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in net])
    for module, parts in zip(net, zip(*states, strict=True), strict=True):
        module.load_state_dict(average_states(list(parts)))
    return net


def predict(features, fc, images, cfg: Preprocess, views: int = 1) -> np.ndarray:
    """Xác suất (n, k). views=1: đúng như lúc dùng thật; 3: thêm ảnh lật và ảnh cắt rộng."""
    import torch

    wide = replace(cfg, resize=cfg.size)
    tfs = [lambda im: preprocess(im, cfg), lambda im: preprocess(ImageOps.mirror(im), cfg), lambda im: preprocess(im, wide)][:views]
    out = []
    for i in range(0, len(images), 32):
        p = 0
        for tf in tfs:
            x = torch.from_numpy(np.stack([tf(im) for im in images[i:i + 32]])).cuda()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                p = p + fc(features(x)).float().softmax(-1).cpu().numpy() / len(tfs)
        out.append(p)
    return np.concatenate(out)


def load_data(dataset: Path) -> dict:
    from vision.m3.eval_by_view import locate

    rows = list(csv.DictReader(dataset.open(encoding="utf-8")))
    images = []
    for r in rows:
        path = locate(r["path"])
        if path is None:
            raise FileNotFoundError(r["path"])
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        s = 640 / min(im.size)
        images.append(im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC) if s < 1 else im)
    classes = sorted({r["label"] for r in rows})
    return {"images": images, "classes": classes, "y": np.array([classes.index(r["label"]) for r in rows]),
            "split": np.array([r["split"] for r in rows]), "group": np.array([r["group"] or r["path"] for r in rows]),
            "source": np.array([r["source"] for r in rows])}


def score(p: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import f1_score

    return {"accuracy": round(float((p.argmax(1) == y).mean()), 4), "macro_f1": round(float(f1_score(y, p.argmax(1), average="macro")), 4)}


def tag(name: str, seeds: int) -> str:
    return name if seeds == 1 else f"{name}-soup{seeds}"


def cross_validate(name: str, d: dict, out: Path, folds: int = 5, seeds: int = 1) -> dict:
    import torch
    from sklearn.model_selection import StratifiedGroupKFold

    y, dev, start, cfg = d["y"], np.nonzero(d["split"] != "test")[0], time.time(), MODELS[name][2]
    probs = {v: np.zeros((len(y), len(d["classes"]))) for v in (1, 3)}
    single = np.zeros((seeds, len(y), len(d["classes"])))
    split = StratifiedGroupKFold(folds, shuffle=True, random_state=0).split(dev, y[dev], d["group"][dev])
    for k, (a, b) in enumerate(split):
        val, each = [d["images"][i] for i in dev[b]], []
        net = fit_soup(name, [d["images"][i] for i in dev[a]], y[dev[a]], len(d["classes"]),
                       [k + 100 * s for s in range(seeds)], lambda n, val=val, each=each: each.append(predict(*n, val, cfg)))
        single[:, dev[b]] = each
        for v, p in probs.items():
            p[dev[b]] = predict(*net, val, cfg, v)
        print(name, "phần", k, score(probs[1][dev[b]], y[dev[b]]), f"{time.time() - start:.0f}s", flush=True)
        del net
        torch.cuda.empty_cache()
    result = {f"{v} góc cắt": score(p[dev], y[dev]) for v, p in probs.items()}
    if seeds > 1:
        result["từng mô hình lẻ"] = [score(p[dev], y[dev]) for p in single]
        result["ghép xác suất (chậm hơn)"] = score(single.mean(0)[dev], y[dev])
    np.savez(out / f"oof_{tag(name, seeds)}.npz", p1=probs[1], p3=probs[3], single=single, y=y, split=d["split"],
             group=d["group"], classes=d["classes"])
    print(tag(name, seeds), "KIỂM ĐỊNH CHÉO", json.dumps(result, ensure_ascii=False), flush=True)
    return result


def export_final(name: str, d: dict, out: Path, seeds: int = 1) -> dict:
    """Train trên train + val, xuất ONNX (INT8), đo test bằng chính file ONNX."""
    import torch

    from vision.m3.export_ensemble import compress, ensemble_model, skin_text
    from vision.m3.export_onnx import export
    from vision.m3.service import M3Service
    from vision.m3.train_head import Head

    y, test = d["y"], d["split"] == "test"
    oof = np.load(out / f"oof_{tag(name, seeds)}.npz")
    if not (oof["y"] == y).all() or not (oof["split"] == d["split"]).all():
        raise ValueError("oof không cùng bộ dữ liệu")
    cp = Conformal("aps", 0.1).fit(oof["p1"][~test], y[~test])
    images, each = [im for im, t in zip(d["images"], test) if t], []
    features, fc = fit_soup(name, [im for im, t in zip(d["images"], test) if not t], y[~test], len(d["classes"]),
                            [100 * s for s in range(seeds)], lambda n: each.append(predict(*n, images, MODELS[name][2])))
    ref = predict(features, fc, images, MODELS[name][2])
    head = Head([fc.weight.detach().cpu().numpy()], [fc.bias.detach().cpu().numpy()], d["classes"], "vit")
    torch.save({"features": features.state_dict(), "fc": fc.state_dict(), "name": name, "classes": d["classes"]}, out / f"{name}.pt")
    clip, clip_cfg = build_feature_net("clip-vit-b32")
    model, cfg, classes = ensemble_model([(features.cpu().float(), MODELS[name][2], head), (clip, clip_cfg, None)], skin_text())
    meta = export(model, cfg, classes, cp, out, f"{tag(name, seeds)} fine-tune", outputs=("probs", "skin"))
    compress(out / "m3.onnx")
    meta["int8_weights"] = True
    (out / "m3_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    svc = M3Service(out / "m3.onnx")
    p = np.concatenate([svc.probs([im]) for im in images])
    result = {"test_torch": score(ref, y[test]), "test_onnx": score(p, y[test]),
              "test_single": [score(e, y[test]) for e in each], "test_prob_mean": score(np.mean(each, 0), y[test]), "qhat": cp.qhat,
              "conformal_test": evaluate_sets(cp.predict_sets(p), y[test], classes),
              "conformal_cv": repeated_split_coverage(oof["p1"][~test], y[~test], d["group"][~test])}
    np.savez(out / "test_probs.npz", p=p, single=each, y=y[test], source=d["source"][test], classes=classes)
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cv", nargs="*", default=[], choices=list(MODELS))
    ap.add_argument("--final", choices=list(MODELS))
    ap.add_argument("--seeds", type=int, default=1, help="số lần train để lấy trung bình trọng số")
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "m3" / "dataset.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "m3_vit")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    d = load_data(args.dataset)
    for name in args.cv:
        cross_validate(name, d, args.out, seeds=args.seeds)
    if args.final:
        export_final(args.final, d, args.out, args.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
