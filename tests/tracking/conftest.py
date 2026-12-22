import numpy as np
import pytest

from tracking.sim import KEY_POINTS, similarity  # noqa: F401  (dùng lại trong các test)
from tracking.sim import template_landmarks as make_landmarks


@pytest.fixture
def landmarks():
    return make_landmarks()


def lesions_grid(n: int, types=None, seed: int = 1) -> list[dict]:
    """n tổn thương rải đều trên mặt giả, cách nhau đủ xa để ghép cặp không nhầm."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(215, 385, 7)
    ys = np.linspace(200, 480, 8)
    grid = [(x, y) for y in ys for x in xs]
    idx = rng.choice(len(grid), size=n, replace=False)
    out = []
    for k, i in enumerate(idx):
        x, y = grid[i]
        t = types[k % len(types)] if types else "papule"
        out.append({"box": [x - 5, y - 5, x + 5, y + 5], "type": t})
    return out
