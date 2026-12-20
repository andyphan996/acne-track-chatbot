import numpy as np

from vision.common import fit_hayashi_bounds, hayashi_grade, load_config
from vision.tiling import boxes_in_tile, nms, tile_grid, tile_starts


def test_hayashi_paper_bounds():
    b = [5, 20, 50]
    assert [hayashi_grade(c, b) for c in (0, 5, 6, 20, 21, 50, 51, 200)] == [
        0,
        0,
        1,
        1,
        2,
        2,
        3,
        3,
    ]


def test_fit_hayashi_recovers_bounds():
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 120, 400)
    levels = np.array([hayashi_grade(c, [10, 30, 60]) for c in counts])
    fitted = fit_hayashi_bounds(counts, levels)
    pred = np.array([hayashi_grade(c, fitted) for c in counts])
    assert (pred == levels).mean() == 1.0


def test_tiles_cover_image():
    assert tile_starts(500, 640, 128) == [0]
    starts = tile_starts(2048, 640, 128)
    assert starts[0] == 0 and starts[-1] == 2048 - 640
    assert all(b - a <= 512 for a, b in zip(starts, starts[1:], strict=False))
    grid = tile_grid(2048, 1800, 640, 128)
    assert all(x1 - x0 == 640 and y1 - y0 == 640 for x0, y0, x1, y1 in grid)


def test_boxes_in_tile_clips_and_filters():
    boxes = np.array([[10, 10, 30, 30], [630, 10, 670, 30], [700, 700, 720, 720]])
    out = boxes_in_tile(boxes, (0, 0, 640, 640), min_visible=0.5)
    assert len(out) == 1  # hộp thứ 2 chỉ còn 25% trong ô, hộp 3 nằm ngoài
    out = boxes_in_tile(boxes, (0, 0, 640, 640), min_visible=0.2)
    assert len(out) == 2 and out[1][2] == 640


def test_nms_merges_duplicates_from_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert sorted(keep.tolist()) == [0, 2]


def test_config_has_required_sections():
    cfg = load_config()
    for key in ("paths", "split", "hayashi", "m1", "m2"):
        assert key in cfg
    assert cfg["m1"]["overlap"] < cfg["m1"]["tile"]
    assert 0 < cfg["m2"]["conformal_alpha"] < 1


def test_tile_then_merge_has_no_duplicates():
    """TH4: cắt ảnh lớn thành ô chồng lấn rồi ghép lại -> không trùng box ở vùng chồng lấn."""
    rng = np.random.default_rng(3)
    w, h = 2048, 1800
    xy = rng.uniform(0, [w - 30, h - 30], size=(300, 2))
    gt = np.hstack([xy, xy + rng.uniform(8, 30, size=(300, 2))])
    merged = []
    for t in tile_grid(w, h, 640, 128):
        local = boxes_in_tile(gt, t, min_visible=0.5)
        merged.append(local + np.array([t[0], t[1], t[0], t[1]]))
    merged = np.concatenate(merged)
    assert len(merged) > len(gt)  # có box lặp ở vùng chồng lấn trước khi gộp
    keep = nms(merged, np.ones(len(merged)), 0.5)
    # sau NMS: mỗi tổn thương còn đúng một box (box cắt mép có thể lệch, cho phép sai 2%)
    assert abs(len(keep) - len(gt)) <= 0.02 * len(gt)
