"""KG8 – đánh giá cả hệ thống thị giác (M1, M2, M3) trên bộ ảnh điện thoại thật, đo mức sụt
hiệu năng so với tập test chuẩn.

Bước 1 – lấy dự đoán (chọn một):
    # chưa có backend: chạy M1, M2 (trọng số của Thọ trong models/) và M3 cục bộ cho cả thư mục
    python -m vision.predict_folder
    # gọi API của máy thử riêng có đủ M1+M2+M3 và ACNE_ENABLE_EVALUATION=1
    python -m realset.evaluate predict --url http://localhost:8000/vision/predict
    # hoặc chỉ M3, chạy ONNX cục bộ
    python -m realset.evaluate predict --m3-local
Bước 2 – tính độ đo và so với tập test chuẩn:
    python -m realset.evaluate score      # mốc mặc định: docs/khang/ket-qua/metrics_finetune.json
                                          # và docs/tho/ket-qua/kg8_reference.json

Lưu ý so sánh công bằng (tự kiểm thử KG8): dùng cùng cách tính với TH10 của Thọ. Bộ ảnh thật
chỉ có số đếm, không có box, nên M1 được đo bằng MAE số đếm (không đo được mAP).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from realset.anonymize import DATA
from realset.labels import COUNT_TYPES, SEVERITIES, read_labels, total_count
from vision.m3.classes import apply_merge

ROOT = Path(__file__).resolve().parents[1]
PRED = DATA / "predictions.jsonl"


# ---- bước 1: dự đoán ---------------------------------------------------------------

def _require_real(prediction: dict) -> None:
    if prediction.get("demo") or prediction.get("mock"):
        raise ValueError(f"{prediction['image_id']}: không thể đánh giá KG8 bằng dự đoán demo/mock.")


def predict(images: Path, out: Path, url: str | None, field: str, m3_local: bool) -> int:
    files = sorted(images.glob("RS*.jpg"))
    if not files:
        raise ValueError(f"Không có ảnh RS*.jpg trong {images}")
    client = None
    if m3_local:
        from vision.m3.service import M3Service

        svc = M3Service()
        fn = lambda p: svc.predict(p)  # noqa: E731
    elif url:
        from urllib.parse import urlsplit

        import requests

        client = requests.Session()
        endpoint = urlsplit(url)
        session_url = endpoint._replace(path="/api/session", query="", fragment="").geturl()

        def fn(p):
            with p.open("rb") as f:
                r = client.post(url, files={field: (p.name, f, "image/jpeg")}, timeout=120)
            try:
                r.raise_for_status()
            except requests.HTTPError as exc:
                raise ValueError(f"{p.name}: API trả HTTP {r.status_code}, dừng đánh giá.") from exc
            return r.json()
    else:
        raise SystemExit("Cần --url hoặc --m3-local")
    # Chỉ thay tệp đích sau khi nhận đủ dự đoán thật. Đóng tệp trước khi đổi tên trên Windows.
    tmp = NamedTemporaryFile(mode="w", dir=out.parent, encoding="utf-8", delete=False)
    path = Path(tmp.name)
    try:
        with tmp:
            if client is not None:
                client.post(session_url, timeout=15).raise_for_status()
            for p in files:
                row = {**fn(p), "image_id": p.stem}
                _require_real(row)
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        path.replace(out)
    finally:
        if client is not None:
            client.close()
        path.unlink(missing_ok=True)
    print(f"Đã ghi {len(files)} dự đoán vào {out}")
    return 0


# ---- bước 2: độ đo ------------------------------------------------------------------

def score(labels: list[dict], preds: list[dict]) -> dict:
    for prediction in preds:
        _require_real(prediction)
    P = {p["image_id"]: p for p in preds}
    rows = [r for r in labels if r["image_id"] in P]
    out: dict = {"n_images": len(rows), "n_missing_predictions": len(labels) - len(rows)}

    # M3: loại mụn
    m3 = []
    for row in rows:
        pred = P[row["image_id"]]
        classes = pred.get("acne_type_probs")
        if not classes:
            continue
        label = row["acne_type"].strip()
        # Quy ước chấm KG8 riêng cho bộ 7 lớp. Giữ nhãn gốc nếu đầu ra có lớp riêng.
        if label == "mun_nam" and label not in classes:
            label = "mun_trung_ca"
        m3.append((apply_merge(label), pred))
    if m3:
        y = [t for t, _ in m3]
        yhat = [max(p["acne_type_probs"], key=p["acne_type_probs"].get) for _, p in m3]
        labels_all = sorted(set(y) | set(yhat))
        out["m3"] = {
            "n": len(m3),
            "accuracy": float(accuracy_score(y, yhat)),
            "macro_f1": float(f1_score(y, yhat, labels=sorted(set(y)), average="macro", zero_division=0)),
            "f1_per_class": dict(zip(labels_all, map(float, f1_score(y, yhat, labels=labels_all, average=None, zero_division=0)))),
            "conformal_coverage": float(np.mean([t in p.get("acne_type_set", []) for t, p in m3])),
            "avg_set_size": float(np.mean([len(p.get("acne_type_set", [])) for _, p in m3])),
        }

    # M1: số tổn thương (MAE)
    cnt = []
    for r in rows:
        p = P[r["image_id"]].get("counts_by_type")
        t = total_count(r)
        if p is not None and t is not None:
            per = {c: (int(r.get(c) or 0), int(p.get(c, 0))) for c in COUNT_TYPES}
            cnt.append((t, sum(int(v) for v in p.values()), per))
    if cnt:
        out["m1"] = {
            "n": len(cnt),
            "count_mae": float(np.mean([abs(a - b) for a, b, _ in cnt])),
            "count_mae_by_type": {c: float(np.mean([abs(per[c][0] - per[c][1]) for *_, per in cnt])) for c in COUNT_TYPES},
        }

    # M2: mức độ (QWK)
    sev = [(r["severity"].strip(), P[r["image_id"]]) for r in rows if r["severity"].strip() in SEVERITIES]
    sev = [(s, p) for s, p in sev if p.get("severity") in SEVERITIES]
    if len(sev) >= 2:
        a = [SEVERITIES.index(s) for s, _ in sev]
        b = [SEVERITIES.index(p["severity"]) for _, p in sev]
        out["m2"] = {
            "n": len(sev),
            "qwk": float(cohen_kappa_score(a, b, weights="quadratic", labels=list(range(4)))),
            "accuracy": float(accuracy_score(a, b)),
            "set_coverage": float(np.mean([s in p.get("severity_set", [p["severity"]]) for s, p in sev])),
        }
    return out


def drop_table(real: dict, ref_m3: dict | None, ref_m12: dict | None) -> str:
    """Bảng so sánh tập test chuẩn với ảnh điện thoại thật."""
    lines = ["| Độ đo | Tập test chuẩn | Ảnh điện thoại thật | Chênh lệch |", "|---|---|---|---|"]

    def row(name, ref, val, higher_better=True):
        if val is None:
            return
        if ref is None:
            lines.append(f"| {name} | – | {val:.3f} | – |")
            return
        d = val - ref
        rel = f" ({d / ref:+.0%})" if ref else ""
        mark = "" if (d >= 0) == higher_better else " ⚠️"
        lines.append(f"| {name} | {ref:.3f} | {val:.3f} | {d:+.3f}{rel}{mark} |")

    m3, m1, m2 = real.get("m3", {}), real.get("m1", {}), real.get("m2", {})
    rm3 = ref_m3 or {}
    rm12 = ref_m12 or {}
    row("M3 macro-F1", rm3.get("macro_f1"), m3.get("macro_f1"))
    row("M3 độ chính xác", rm3.get("accuracy"), m3.get("accuracy"))
    # mốc độ phủ: trung bình qua nhiều lần chia lại (ổn định hơn một lần chia cố định), nếu có
    cov_ref = rm3.get("conformal_resplit", {}).get(rm3.get("conformal", {}).get("method", "aps"), {}).get("coverage_mean")
    if cov_ref is None:
        cov_ref = rm3.get("conformal", {}).get("coverage")
    row("M3 độ phủ conformal", cov_ref, m3.get("conformal_coverage"))
    row("M1 MAE số đếm", rm12.get("count_mae"), m1.get("count_mae"), higher_better=False)
    row("M2 QWK", rm12.get("qwk"), m2.get("qwk"))
    row("M2 độ phủ conformal", rm12.get("severity_coverage"), m2.get("set_coverage"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--images", type=Path, default=DATA / "images")
    p.add_argument("--out", type=Path, default=PRED)
    p.add_argument("--url")
    p.add_argument("--field", default="image", help="tên trường file trong API của Phúc")
    p.add_argument("--m3-local", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--labels", type=Path, default=DATA / "labels.csv")
    s.add_argument("--pred", type=Path, default=PRED)
    s.add_argument("--reference-m3", type=Path, default=ROOT / "docs" / "khang" / "ket-qua" / "metrics_finetune.json")
    s.add_argument("--reference-m12", type=Path, default=ROOT / "docs" / "tho" / "ket-qua" / "kg8_reference.json",
                   help="mốc TH10 của Thọ cùng cách tính KG8 (MAE không gồm đốm thâm): count_mae, qwk, severity_coverage")
    s.add_argument("--out", type=Path, default=DATA / "realset_report.md")
    args = ap.parse_args(argv)

    if args.cmd == "predict":
        return predict(args.images, args.out, args.url, args.field, args.m3_local)

    labels, errors = read_labels(args.labels)
    for e in errors:
        print("LỖI nhãn:", e)
    preds = [json.loads(l) for l in args.pred.read_text(encoding="utf-8").splitlines() if l.strip()]
    res = score(labels, preds)
    load = lambda p: json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None  # noqa: E731
    table = drop_table(res, load(args.reference_m3), load(args.reference_m12))
    text = f"# Đánh giá trên ảnh điện thoại thật (KG8)\n\nSố ảnh: {res['n_images']}\n\n{table}\n\n```json\n{json.dumps(res, indent=2, ensure_ascii=False)}\n```\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
