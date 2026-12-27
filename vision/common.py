"""Tiện ích dùng chung: đọc cấu hình, cố định seed, luật Hayashi."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "vision" / "config.yaml"


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(cfg: dict, key: str) -> Path:
    """Đường dẫn trong cfg['paths'] tính từ gốc repo."""
    return ROOT / cfg["paths"][key]


def stale_weights(models: Path, expected: dict[str, str]) -> list[str]:
    """Các file khác bản đi cùng code (weights_sha256 trong config.yaml). Bỏ qua file thiếu."""
    return [
        name
        for name, digest in expected.items()
        if (models / name).is_file()
        and not hashlib.sha256((models / name).read_bytes()).hexdigest().startswith(digest)
    ]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def hayashi_grade(count: int | float, upper_bounds: Sequence[float]) -> int:
    """Đổi số tổn thương thành mức độ 0..len(upper_bounds) theo ngưỡng trên (bao gồm).

    Với ngưỡng mặc định [5, 20, 50]: 0-5 -> 0, 6-20 -> 1, 21-50 -> 2, >50 -> 3.
    """
    for grade, ub in enumerate(upper_bounds):
        if count <= ub:
            return grade
    return len(upper_bounds)


def fit_hayashi_bounds(counts: Sequence[float], levels: Sequence[int], n_levels: int = 4) -> list:
    """Tìm ngưỡng đơn điệu tối đa độ chính xác khi đổi số đếm dự đoán -> mức độ.

    Dùng để hiệu chỉnh luật Hayashi cho bộ đếm của M1 (M1 có thể đếm nhiều/ít hơn
    người gán nhãn gốc). Duyệt các ngưỡng ứng viên là các giá trị đếm xuất hiện.
    """
    if n_levels != 4:
        raise ValueError("chỉ hỗ trợ 4 mức độ")
    counts = np.asarray(counts, dtype=float)
    levels = np.asarray(levels, dtype=int)
    candidates = np.unique(counts)
    if len(candidates) > 150:  # giới hạn số ứng viên để duyệt nhanh
        candidates = np.unique(np.quantile(counts, np.linspace(0, 1, 150)).round())
    # above[c, i] = counts[i] > candidates[c]  -> grade = tổng số ngưỡng bị vượt
    above = (counts[None, :] > candidates[:, None]).astype(np.int8)
    best_acc, best = -1.0, None
    n = len(candidates)
    for i in range(n):
        for j in range(i, n):
            s01 = above[i] + above[j]
            for k in range(j, n):
                a = float(((s01 + above[k]) == levels).mean())
                if a > best_acc:
                    best_acc, best = (
                        a,
                        [float(candidates[i]), float(candidates[j]), float(candidates[k])],
                    )
    return best


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
