import json

import numpy as np
import pytest
from PIL import Image

from realset.track_visits import main


def _lesions(n):
    return [{"box": [40 + 60 * (i % 8), 40 + 60 * (i // 8), 56 + 60 * (i % 8), 56 + 60 * (i // 8)], "type": "papule"} for i in range(n)]


@pytest.fixture
def run(tmp_path):
    """Ảnh da trơn (không có khuôn mặt): đủ để kiểm tra cách chọn cặp và báo cáo."""

    def _run(counts, visits):
        images, pred = tmp_path / "images", tmp_path / "p.jsonl"
        images.mkdir()
        for name in counts:
            Image.fromarray(np.full((600, 600, 3), 180, np.uint8)).save(images / f"{name}.jpg")
        pred.write_text("".join(json.dumps({"image_id": k, "lesions": _lesions(n)}) + "\n" for k, n in counts.items()) + "\n", "utf-8")
        (tmp_path / "visits.csv").write_bytes(visits)
        out = tmp_path / "r.md"
        main(["--visits", str(tmp_path / "visits.csv"), "--pred", str(pred), "--images", str(images), "--out", str(out)])
        return out.read_text("utf-8")

    return _run


def test_repeat_shot_and_improvement_from_excel_file(run, capsys):
    # Excel: BOM, dấu ';', ngày dd/mm/yyyy, dòng trống, thứ tự bị đảo; RS009_1 không có ảnh
    visits = ("\ufeffimage_id;date;on_treatment\r\nRS001_3;11/01/2027;1\r\nRS001_1;28/12/2026;1\r\n"
              "RS001_2 ;2026-12-28;1\r\n;;\r\nRS002_1;28/12/2026;0\r\nRS009_1;28/12/2026;0\r\n").encode()
    md = run({"RS001_1": 20, "RS001_2": 20, "RS001_3": 8, "RS002_1": 5}, visits)
    assert "Số cặp: 2" in md and "Chụp lại cùng ngày: 1 cặp · báo nhầm (khác `on_dinh`): 0" in md
    assert "| RS001_1 | RS001_2 | 0 | KHÔNG | on_dinh | 20 → 20 | 20 / 0 / 0 |" in md
    assert "| RS001_1 | RS001_3 | 14 | KHÔNG | cai_thien | 20 → 8 |" in md
    assert "Không căn chỉnh được hai ảnh" in md  # cảnh báo của compare không bị mất
    printed = capsys.readouterr().out
    assert "RS009_1" in printed and "RS002 chỉ có 1 ảnh" in printed


def test_weekly_visits_are_compared_with_the_first_one(run):
    """Mỗi tuần một lần: so lần liên tiếp thì không bao giờ đủ 56 ngày để ra "không đáp ứng"."""
    rows = "".join(f"RS001_{i + 1},{d},1,2026-12-28\n" for i, d in enumerate(("2026-12-28", "2027-01-25", "2027-02-22")))
    md = run({f"RS001_{i}": 20 for i in (1, 2, 3)}, b"image_id,date,on_treatment,treatment_start_date\n" + rows.encode())
    assert "| RS001_1 | RS001_2 | 28 | KHÔNG | on_dinh |" in md
    assert "| RS001_1 | RS001_3 | 56 | KHÔNG | khong_dap_ung |" in md


def test_same_day_raw_repeatability_not_forced_stable(run):
    rows = b"image_id,date,on_treatment\nRS001_1,2027-01-01,0\nRS001_2,2027-01-01,0\n"
    md = run({"RS001_1": 10, "RS001_2": 25}, rows)
    assert "báo nhầm (khác `on_dinh`): 1 (100%)" in md and "luật thô" in md


def test_no_treatment_start_date_does_not_assume_baseline(run):
    rows = b"image_id,date,on_treatment\nRS001_1,2027-01-01,1\nRS001_2,2027-03-10,1\n"
    md = run({"RS001_1": 20, "RS001_2": 20}, rows)
    assert "khong_dap_ung" not in md and "Chưa có ngày bắt đầu" in md


def test_bad_rows_are_all_reported(run):
    visits = "image_id,date,on_treatment\nRS001_1,2026-12-28,có\nRS001_2,28-12,1\nIMG_5,2026-12-28,1\nRS002_1,2026-12-28,0\nRS002_1,2026-12-28,0\n"
    with pytest.raises(SystemExit) as e:
        run({"RS001_1": 5}, visits.encode())
    assert [f"dòng {n}" in str(e.value) for n in range(2, 7)] == [True, True, True, False, True]
