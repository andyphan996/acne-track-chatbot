"""Đánh giá M1 trên ảnh nguyên (TH5, TH10).

- mAP trên ô test (ultralytics val).
- Đếm tổn thương trên ảnh nguyên (suy luận theo ô + NMS gộp ô): chọn cặp (ngưỡng confidence,
  IoU của NMS gộp ô) trên tập val sao cho sai số đếm (MAE) nhỏ nhất, rồi báo MAE, độ lệch,
  tương quan trên tập test.
- Nhánh luật Hayashi: số đếm -> mức độ, so với mức độ gốc (ngưỡng bài báo và ngưỡng
  hiệu chỉnh trên tập val).

Với mô hình chính (mặc định), ghi thêm cho dịch vụ dùng:
models/m1_postprocess.json (conf, iou_merge), runs/m1_{val,test}_counts.csv. Số đếm ở đây gồm cả đốm
thâm vì nhãn Acne04-v2 không tách; models/m1_hayashi.json do vision.fuse_grade ghi (bỏ đốm thâm).

Chạy: python -m vision.eval_m1
      python -m vision.eval_m1 --weights runs/m1_p2/weights/best.pt --tag m1_p2   # so sánh
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # không để ultralytics tự cài gói

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from ultralytics import YOLO

from vision.common import fit_hayashi_bounds, hayashi_grade, load_config, resolve, save_json
from vision.face_window import crop_to_face, find_landmarks, open_like_server
from vision.m1_infer import detect_raw, upscale_limits
from vision.tiling import nms

SCAN_CONF = 0.05  # phát hiện ở ngưỡng thấp một lần, rồi lọc lại theo từng ngưỡng ứng viên
IOU_GRID = [0.3, 0.4, 0.5, 0.6]
CONF_GRID = [round(x, 2) for x in np.arange(0.10, 0.61, 0.05)]


def detect_subset(model, df: pd.DataFrame, cfg: dict) -> dict[float, list[np.ndarray]]:
    """IoU gộp ô -> điểm confidence của các box còn lại, cho từng ảnh.

    NMS giữ box điểm cao trước, nên lọc conf sau NMS cho kết quả y như lọc trước.
    Đi đúng đường dịch vụ dùng: tìm mặt, cắt khung quanh mặt (face_margin.m1) rồi mới phát hiện.
    """
    img_dir = resolve(cfg, "images")
    scores = {iou: [] for iou in IOU_GRID}
    for i, name in enumerate(df["file_name"], 1):
        im = open_like_server(img_dir / name)
        limits = upscale_limits(cfg["m1"], im.size)
        im, _ = crop_to_face(im, find_landmarks(np.asarray(im)), cfg["face_margin"]["m1"])
        raw = detect_raw(model, im, limits, conf=SCAN_CONF)
        for iou in IOU_GRID:
            kept = raw.scores[nms(raw.boxes, raw.scores, iou)]
            if limits is not cfg["m1"]:  # ảnh nhỏ có ngưỡng riêng, không tham gia chọn conf
                kept = np.where(kept >= limits["conf"], 1.0, 0.0)
            scores[iou].append(kept)
        if i % 50 == 0:
            print(f"    {i}/{len(df)}")
    return scores


def grade_metrics(y, pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="mặc định models/m1_lesion_yolo11s.pt")
    ap.add_argument("--tag", default="m1", help="tên kết quả; 'm1' = mô hình chính")
    args = ap.parse_args()
    deploy = args.tag == "m1"
    cfg = load_config()
    m1 = cfg["m1"]
    runs, models_dir = resolve(cfg, "runs"), resolve(cfg, "models")
    model = YOLO(args.weights or str(models_dir / "m1_lesion_yolo11s.pt"))

    print("1) mAP trên ô test")
    metrics = model.val(
        data=str(resolve(cfg, "yolo_root") / "data.yaml"),
        split="test",
        imgsz=m1["imgsz"],
        batch=m1["batch"],
        project=str(runs),
        name=f"{args.tag}_test",
        exist_ok=True,
        verbose=False,
    )
    report = {
        "tag": args.tag,
        "weights": args.weights or "models/m1_lesion_yolo11s.pt",
        "labels": m1["labels"],
        "tile_test": {
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        },
    }
    print(f"   {report['tile_test']}")

    meta = pd.read_csv(resolve(cfg, "metadata"))
    gt_col = "n_boxes_v2" if m1["labels"] == "v2" else "n_boxes_original"
    parts, scores = {}, {}
    for subset in ("val", "test"):
        print(f"2) Phát hiện trên ảnh nguyên - {subset}")
        parts[subset] = meta[meta["subset"] == subset].reset_index(drop=True)
        scores[subset] = detect_subset(model, parts[subset], cfg)

    def counts(subset, conf, iou):
        return np.array([int((s >= conf).sum()) for s in scores[subset][iou]])

    # TH5: chọn (conf, IoU gộp ô) trên val theo MAE số đếm (chỉ ảnh có nhãn box)
    val_lab = parts["val"][gt_col].notna().to_numpy()
    sweep = []
    gt_val = parts["val"][gt_col].to_numpy()[val_lab]
    for iou in IOU_GRID:
        for c in CONF_GRID:
            e = counts("val", c, iou)[val_lab] - gt_val
            sweep.append(
                {
                    "iou_merge": iou,
                    "conf": c,
                    "val_mae": float(np.abs(e).mean()),
                    "val_bias": float(e.mean()),
                }
            )
    best = min(sweep, key=lambda r: r["val_mae"])
    best_conf, best_iou = best["conf"], best["iou_merge"]
    report["postprocess_sweep_val"] = sweep
    report["chosen"] = best
    print(f"   Chọn trên val: {best}")

    for subset in ("val", "test"):
        parts[subset]["pred_count"] = counts(subset, best_conf, best_iou)
    val, test = parts["val"], parts["test"]

    lab = test[test[gt_col].notna()]
    err = lab["pred_count"] - lab[gt_col]
    report["count_test"] = {
        "n_images": int(len(lab)),
        "mae": float(err.abs().mean()),
        "bias_mean": float(err.mean()),
        "pearson_r": float(np.corrcoef(lab["pred_count"], lab[gt_col])[0, 1]),
        "gt_mean": float(lab[gt_col].mean()),
        "pred_mean": float(lab["pred_count"].mean()),
    }

    paper = cfg["hayashi"]["upper_bounds"]
    fitted = fit_hayashi_bounds(val["pred_count"], val["level"])
    print(f"   Ngưỡng Hayashi trên val, tính cả đốm thâm: {fitted} (bài báo: {paper})")
    for tag, bounds in (("paper_bounds", paper), ("fitted_bounds", fitted)):
        pred = test["pred_count"].map(lambda c, b=bounds: hayashi_grade(c, b))
        report[f"grade_test_{tag}"] = {
            "bounds": bounds,
            "n_images": int(len(test)),
            **grade_metrics(test["level"], pred),
        }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    save_json(report, runs / f"{args.tag}_eval.json")
    if deploy:
        save_json(
            {
                "conf": best_conf,
                "iou_merge": best_iou,
                "source": "chọn trên tập val theo MAE số đếm",
            },
            models_dir / "m1_postprocess.json",
        )
        test.to_csv(runs / "m1_test_counts.csv", index=False)
        val.to_csv(runs / "m1_val_counts.csv", index=False)


if __name__ == "__main__":
    main()
