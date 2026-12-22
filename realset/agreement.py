"""Tự kiểm thử KG5 – độ đồng thuận giữa hai người gán nhãn độc lập (trên ít nhất 10 ảnh).

    python -m realset.agreement data/realset/labels_khang.csv data/realset/labels_tho.csv

- Loại mụn: Cohen's kappa.
- Mức độ: kappa có trọng số bậc hai (QWK) vì các mức có thứ tự.
- Số tổn thương: sai số tuyệt đối trung bình (MAE) và tương quan Pearson của tổng số đếm.
Tham khảo cách đọc kappa: < 0,4 yếu; 0,4–0,6 vừa; 0,6–0,8 khá; > 0,8 rất tốt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from realset.labels import SEVERITIES, read_labels, total_count


def agreement(rows_a: list[dict], rows_b: list[dict]) -> dict:
    a = {r["image_id"]: r for r in rows_a}
    b = {r["image_id"]: r for r in rows_b}
    common = sorted(set(a) & set(b))
    out: dict = {"n_common": len(common)}
    if not common:
        return out
    out["acne_type_kappa"] = float(cohen_kappa_score([a[i]["acne_type"] for i in common], [b[i]["acne_type"] for i in common]))
    out["acne_type_raw_agreement"] = float(np.mean([a[i]["acne_type"] == b[i]["acne_type"] for i in common]))

    sev = [(a[i]["severity"].strip(), b[i]["severity"].strip()) for i in common]
    sev = [(SEVERITIES.index(x), SEVERITIES.index(y)) for x, y in sev if x in SEVERITIES and y in SEVERITIES]
    if len(sev) >= 2:
        sa, sb = zip(*sev)
        out["severity_qwk"] = float(cohen_kappa_score(sa, sb, weights="quadratic", labels=list(range(4))))

    cnt = [(total_count(a[i]), total_count(b[i])) for i in common]
    cnt = [(x, y) for x, y in cnt if x is not None and y is not None]
    if len(cnt) >= 2:
        ca, cb = np.array(cnt, float).T
        out["count_mae"] = float(np.abs(ca - cb).mean())
        out["count_pearson"] = float(np.corrcoef(ca, cb)[0, 1]) if ca.std() > 0 and cb.std() > 0 else None
    return out


def main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 2:
        print(__doc__)
        return 2
    ra, ea = read_labels(Path(argv[0]))
    rb, eb = read_labels(Path(argv[1]))
    for e in ea + eb:
        print("LỖI:", e)
    res = agreement(ra, rb)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if res["n_common"] < 10:
        print("Cảnh báo: cần ít nhất 10 ảnh chung để đo độ đồng thuận")
    return 0


if __name__ == "__main__":
    sys.exit(main())
