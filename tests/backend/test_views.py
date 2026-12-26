"""Lần chụp ba góc: cổng ảnh theo góc, gộp số đếm, lưu, so sánh và xóa."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import app as web
from backend import config, quality, views
from tests.tracking.test_pose import turned
from tracking.sim import template_landmarks


def lesions(**regions):
    return [
        {"box": [10 * i, 10, 10 * i + 8, 18], "type": "papule", "region": r, "score": 0.9}
        for i, r in enumerate(r for r, n in regions.items() for _ in range(n))
    ]


def result(severity="nhe", probs=None, **regions):
    items = lesions(**regions)
    return {
        "lesions": items,
        "dark_spots": [],
        "counts_by_type": {"comedone": 0, "papule": len(items)},
        "counts_by_region": {r: regions.get(r, 0) for r in ("tran", "ma_trai", "ma_phai", "mui", "cam")},
        "severity": severity,
        "severity_set": [severity],
        "severity_probs": {severity: 1.0},
        "image_size": [600, 700],
        "acne_type_probs": probs or {},
        "acne_type_set": list(probs or {}),
    }


def test_merge_counts_each_region_once_and_takes_the_worse_side():
    out = views.merge({
        "chinh_dien": result("trung_binh", {"rosacea": 1.0}, tran=2, ma_trai=3, ma_phai=1),
        "trai": result("nhe", ma_trai=5, tran=1),
        "phai": result("nang", ma_phai=4, cam=2),
    })
    assert out["counts_by_region"] == {"tran": 2, "ma_trai": 5, "ma_phai": 4, "mui": 0, "cam": 0}
    assert out["counts_by_type"] == {"comedone": 0, "papule": 11}
    assert (out["severity"], out["severity_view"]) == ("nang", "phai")
    assert len(out["lesions"]) == 6 and set(out["views"]) == {"trai", "phai"}
    assert out["acne_type_set"] == ["rosacea"]


def test_merge_keeps_frontal_cheek_when_a_side_is_missing():
    front = result("trung_binh", tran=1, ma_trai=3, ma_phai=2)
    out = views.merge({"chinh_dien": front, "trai": result(ma_trai=4)})
    assert out["counts_by_region"]["ma_trai"] == 4 and out["counts_by_region"]["ma_phai"] == 2
    assert out["severity"] == "trung_binh"
    assert views.merge({"chinh_dien": front}) is front


def test_merge_uses_side_acne_type_when_front_is_clear():
    out = views.merge({"chinh_dien": result(), "phai": result("nang", {"mun_trung_ca": 1.0}, ma_phai=2)})
    assert out["acne_type_probs"] == {"mun_trung_ca": 1.0} and out["severity"] == "nang"


@pytest.mark.parametrize("view, deg, code", [
    ("trai", -35, None), ("phai", 35, None), ("chinh_dien", 0, None),
    ("chinh_dien", 35, "turned"), ("trai", 35, "wrong_side"), ("phai", -35, "wrong_side"),
    ("trai", 0, "not_turned"), ("phai", 65, "too_turned"),
])
def test_pose_gate(view, deg, code):
    from tracking.pose import yaw_ratio

    assert quality._pose_issue(yaw_ratio(turned(deg)), view) == code


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web.app, "middleware_stack", None)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "MOCK", True)
    monkeypatch.setattr(web.access.llm, "healthy", lambda: False)

    def fake(image):  # điểm ảnh đầu tiên cho biết ảnh giả ở góc nào
        tag = int(image[:40, :40].mean())
        if tag > 200:
            return template_landmarks()
        return turned(-35 if tag > 100 else 35) * 0.13 + [300, 350]

    monkeypatch.setattr(quality, "detect_landmarks", fake)
    with TestClient(web.app, base_url="https://testserver") as c:
        c.post("/api/session")
        yield c


def photo(tag):
    tile = np.random.default_rng(1).integers(70, 210, (20, 20, 3), dtype=np.uint8)
    img = np.tile(tile, (35, 30, 1))
    img[:40, :40] = tag
    return ("a.png", cv2.imencode(".png", img)[1].tobytes(), "image/png")


FRONT, LEFT, RIGHT = 250, 150, 20


def post(client, **files):
    return client.post("/api/scans", files={k: photo(t) for k, t in files.items()}, data={"consent": "true"})


def test_three_photos_are_saved_served_compared_and_deleted(client, tmp_path):
    first = post(client, image=FRONT, image_left=LEFT, image_right=RIGHT)
    assert first.status_code == 201, first.text
    scan = first.json()
    assert set(scan["vision"]["views"]) == {"trai", "phai"}
    assert len(list((tmp_path / "images").iterdir())) == 3
    for view in ("chinh_dien", "trai", "phai"):
        assert client.get(f"/api/scans/{scan['id']}/image", params={"view": view}).status_code == 200
    second = post(client, image=FRONT, image_left=LEFT, image_right=RIGHT).json()
    pair = {"base_id": scan["id"], "new_id": second["id"]}
    out = client.post("/api/compare", json=pair).json()
    assert out["new"] == out["healed"] == 0
    assert out["base_count"] == sum(scan["vision"]["counts_by_type"].values())
    assert client.delete(f"/api/scans/{scan['id']}").status_code == 200
    assert len(list((tmp_path / "images").iterdir())) == 3
    assert client.delete("/api/users/me").status_code == 200
    assert not list((tmp_path / "images").iterdir())


def test_different_number_of_views_warns(client):
    a = post(client, image=FRONT).json()
    b = post(client, image=FRONT, image_left=LEFT).json()
    assert client.get(f"/api/scans/{a['id']}/image?view=trai").status_code == 404
    out = client.post("/api/compare", json={"base_id": a["id"], "new_id": b["id"]}).json()
    assert any("số góc" in w for w in out["warnings"])


def test_swapped_sides_are_rejected_and_nothing_is_saved(client, tmp_path):
    r = post(client, image=FRONT, image_left=RIGHT)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["view"] == "trai" and detail["issues"][0]["code"] == "wrong_side"
    assert not list((tmp_path / "images").iterdir()) and client.get("/api/scans").json() == []
    q = client.post("/api/quality", files={"image": photo(LEFT)}, data={"view": "trai"}).json()
    assert q["ok"], q


def test_purge_removes_side_photos(client, tmp_path):
    post(client, image=FRONT, image_left=LEFT)
    with web.db().conn as conn:
        conn.execute("UPDATE scans SET purge_after=1")
    assert web.db().purge_expired(tmp_path, 2) == 1
    assert not list((tmp_path / "images").iterdir())


def test_any_angle_is_accepted_but_different_angles_are_not_compared(client):
    front, side = post(client, image=FRONT), post(client, image=LEFT)
    assert side.status_code == 201 and [i["code"] for i in side.json()["quality"]["issues"]][0] == "turned"
    out = client.post("/api/compare", json={"base_id": front.json()["id"], "new_id": side.json()["id"]}).json()
    assert out["status"] is None and out["healed"] is None and "khác góc" in out["warnings"][0]
    again = post(client, image=LEFT).json()
    out = client.post("/api/compare", json={"base_id": side.json()["id"], "new_id": again["id"]}).json()
    assert out["status"] and out["healed"] == 0


def test_small_photos_are_enlarged_and_large_ones_shrunk():
    size = lambda h, w: web.fit_size(np.zeros((h, w, 3), np.uint8)).shape[:2]  # noqa: E731
    assert size(400, 300) == (1024, 768) and size(1500, 1200) == (1500, 1200) and size(4096, 2048) == (2048, 1024)
