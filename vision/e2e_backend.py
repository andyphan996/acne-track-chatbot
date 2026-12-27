"""TH12: kiểm thử end-to-end qua API của backend đang chạy (trọng số thật).

Luồng: health -> ảnh ACNE04 test qua /api/quality và /vision/predict -> ảnh hỏng ->
/api/quality/batch -> chụp lần 1 & 3 góc -> hội thoại (/dialogue/step & /api/scans/{id}/chat) ->
mã khôi phục (/api/recovery) -> chụp lần 2 -> /api/progress -> báo cáo -> xóa dữ liệu.

Lưu ý: Máy chủ cần bật `ACNE_ENABLE_EVALUATION=1` để gọi các route đánh giá
(`/vision/predict`, `/dialogue/step`, `PUT /api/scans/{id}/dialogue`).

Chạy (backend đã bật, xem backend/README.md):
    python -m vision.e2e_backend --url http://127.0.0.1:8000 --out runs/th12_e2e.json
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import httpx
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parent.parent
SEV = {0: "nhe", 1: "trung_binh", 2: "nang", 3: "rat_nang"}
MAX_UPLOAD_SIDE = 2048


def jpg(src, quality: int = 92, max_side: int | None = MAX_UPLOAD_SIDE) -> bytes:
    im = (src if isinstance(src, Image.Image) else Image.open(src)).convert("RGB")
    if max_side and max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def frontal_face() -> Image.Image:
    """Ảnh chính diện qua được cổng chất lượng: cắt sát mặt trong tests/data/face.jpg."""
    im = Image.open(ROOT / "tests/data/face.jpg").convert("RGB")
    return im.crop((106, 106, 406, 406)).resize((640, 640), Image.LANCZOS)


class Run:
    def __init__(self, url: str):
        self.c = httpx.Client(base_url=url, timeout=180)
        self.res = {"base_url": url, "checks": []}

    def check(self, name: str, ok, detail=None):
        self.res["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        shown = "" if detail is None else json.dumps(detail, ensure_ascii=False)[:300]
        print(("PASS " if ok else "FAIL ") + name, shown)

    def upload(self, path: str, data: bytes, headers=None, form=None):
        if path == "/api/scans":
            form = {**(form or {}), "consent": "true"}
        files = {"image": ("a.jpg", data, "image/jpeg")}
        return self.c.post(path, files=files, headers=headers, data=form)

    def acne04(self, per_level: int = 2):
        csv = ROOT / "data/processed/acne04/metadata.csv"
        if not csv.exists():
            # Máy partner chưa tải ACNE04 (không đóng vào gói trọng số vì giấy phép học thuật).
            print(
                "BỎ QUA ảnh ACNE04: chưa có data/processed/acne04 "
                "(python -m data.download_acne04 rồi data.prepare_acne04)"
            )
            self.res["acne04_skipped"] = True
            return
        try:
            import pandas as pd
        except ImportError:
            print("BỎ QUA ảnh ACNE04: chưa cài thư viện pandas trong môi trường chạy.")
            self.res["acne04_skipped"] = True
            return
        meta = pd.read_csv(csv)
        test = meta[meta.fold_split == "test"]
        picks = pd.concat([g.head(per_level) for _, g in test.groupby("level")])
        rows = []
        for r in picks.itertuples():
            data = jpg(ROOT / "data/processed/acne04/images" / r.file_name)
            q = self.upload("/api/quality", data).json()
            t = time.perf_counter()
            v = self.upload("/vision/predict", data)
            tv = time.perf_counter() - t
            vj = v.json() if v.status_code == 200 else {}
            rows.append(
                {
                    "file": r.file_name,
                    "true_severity": SEV[r.level],
                    "label_count": int(r.lesion_count_label),
                    "quality_ok": q.get("ok"),
                    "quality_issues": [i["code"] for i in q.get("issues", [])],
                    "predict_status": v.status_code,
                    "predict_s": round(tv, 2),
                    "severity": vj.get("severity"),
                    "severity_set": vj.get("severity_set"),
                    "count_active": sum(vj.get("counts_by_type", {}).values()) if vj else None,
                    "n_dark_spots": len(vj.get("dark_spots", [])) if vj else None,
                    "face_detected": vj.get("face_detected"),
                    "region_method": vj.get("region_method"),
                    "acne_type_set": vj.get("acne_type_set"),
                    "has_disclaimer": "tham khảo" in vj.get("disclaimer", ""),
                    "mock": vj.get("mock", False),
                }
            )
        self.res["acne04_test_images"] = rows
        self.check("predict trả 200 cho mọi ảnh", all(x["predict_status"] == 200 for x in rows))
        self.check("không ảnh nào dùng bản giả", not any(x["mock"] for x in rows))
        self.check("mọi kết quả có câu tham khảo", all(x["has_disclaimer"] for x in rows))
        self.check(
            "severity_set chứa mức dự đoán",
            all(x["severity"] in (x["severity_set"] or []) for x in rows),
        )
        self.res["acne04_summary"] = {
            "n": len(rows),
            "quality_pass": sum(bool(x["quality_ok"]) for x in rows),
            "severity_in_set": sum(x["true_severity"] in (x["severity_set"] or []) for x in rows),
            "severity_exact": sum(x["true_severity"] == x["severity"] for x in rows),
            "predict_s_max": max(x["predict_s"] for x in rows),
        }

    def dialogue(self, vision: dict) -> tuple[dict, dict]:
        """Trả lời lựa chọn đầu tiên mỗi câu; câu sàng lọc giữ đúng các ô backend tick sẵn."""
        body = {
            "acne_type_probs": vision.get("acne_type_probs") or {"mun_trung_ca": 1.0},
            "counts_by_type": vision["counts_by_type"],
            "screening": None,
            "facts": {},
        }
        turns, o = [], {}
        for _ in range(12):
            r = self.c.post("/dialogue/step", json=body)
            if r.status_code != 200:
                self.check("dialogue/step trả 200", False, r.text[:300])
                break
            o = r.json()
            turns.append(
                {
                    "question_id": o["question_id"],
                    "checked": o["checked"],
                    "done": o["done"],
                    "set": o["acne_type_set"],
                }
            )
            if o["done"]:
                break
            if o["question_id"] == "sang_loc":
                body["screening"] = o["checked"]
            else:
                body["facts"][o["question_id"]] = o["options"][0]["id"]
        self.res["dialogue"] = {
            "turns": turns,
            "final_answer": o.get("answer"),
            "red_flag": o.get("red_flag"),
            "citations": len(o.get("citations", [])),
        }
        self.check("hội thoại kết thúc trong 12 lượt", turns and turns[-1]["done"], len(turns))
        ans = o.get("answer") or ""
        self.check("kết luận có khuyên khám bác sĩ", "bác sĩ" in ans, ans[:200])
        return body, o

    def user_flow(self):
        c = self.c
        tiny = self.upload("/api/scans", jpg(Image.new("RGB", (40, 40))))
        issues = tiny.json()["detail"]["issues"] if tiny.status_code == 422 else tiny.status_code
        self.check("ảnh quá nhỏ: /api/scans trả 422 có issues", tiny.status_code == 422, issues)

        face = frontal_face()
        face_jpg = jpg(face)
        batch = c.post(
            "/api/quality/batch",
            files=[("images", ("front.jpg", face_jpg, "image/jpeg"))],
        )
        bj = batch.json() if batch.status_code == 200 else {}
        self.check(
            "kiểm tra hàng loạt /api/quality/batch phân loại chính diện",
            batch.status_code == 200 and bj.get("ok") and "chinh_dien" in bj.get("views", {}),
            bj.get("views", {}).keys() if batch.status_code == 200 else batch.status_code,
        )

        # Kiểm thử chụp 3 góc: ảnh chính diện gửi vào ô má trái phải bị chặn not_turned.
        bad_side = c.post(
            "/api/scans",
            files={
                "image": ("front.jpg", face_jpg, "image/jpeg"),
                "image_left": ("front.jpg", face_jpg, "image/jpeg"),
            },
            data={"consent": "true"},
        )
        bad_detail = bad_side.json().get("detail", {}) if bad_side.status_code == 422 else {}
        self.check(
            "chụp 3 góc chặn ảnh má trái chưa quay đủ (422)",
            bad_side.status_code == 422 and bad_detail.get("view") == "trai",
            bad_detail.get("view") if bad_side.status_code == 422 else bad_side.status_code,
        )

        s1 = self.upload("/api/scans", face_jpg)
        self.check(
            "chụp lần 1 qua cổng chất lượng và lưu (201)",
            s1.status_code == 201,
            None if s1.status_code == 201 else s1.json(),
        )
        if s1.status_code != 201:
            return
        first = s1.json()
        v = first["vision"]
        self.res["scan1"] = {
            "severity": v["severity"],
            "severity_set": v["severity_set"],
            "counts_by_type": v["counts_by_type"],
            "acne_type_set": v.get("acne_type_set"),
            "quality_metrics": first["quality"]["metrics"],
        }
        saved = c.get(f"/api/scans/{first['id']}/image").content
        self.check("ảnh lưu không còn EXIF", not Image.open(io.BytesIO(saved)).getexif())

        body, o = self.dialogue(v)
        record = {
            "facts": body["facts"],
            "screening": body["screening"],
            "asked": len(body["facts"]),
            "result": o,
        }
        r = c.put(f"/api/scans/{first['id']}/dialogue", json=record)
        self.check("lưu kết quả hội thoại", r.status_code == 200)

        # Lần 2: cùng ảnh, sáng hơn 10% (giả lập ngày khác, da không đổi) + thử /chat & /recovery.
        brighter = ImageEnhance.Brightness(face).enhance(1.1)
        s2 = self.upload("/api/scans", jpg(brighter), form={"on_treatment": "true"})
        self.check("chụp lần 2 (201)", s2.status_code == 201)
        if s2.status_code == 201:
            second = s2.json()
            turn = c.post(
                f"/api/scans/{second['id']}/chat",
                json={"revision": second["revision"], "choices": []},
            )
            self.check(
                "trò chuyện tương tác POST /api/scans/{id}/chat",
                turn.status_code == 200 and turn.json().get("revision") == second["revision"] + 1,
                turn.status_code,
            )
        rec = c.post("/api/recovery")
        rec_code = rec.json().get("code", "") if rec.status_code == 200 else ""
        self.check(
            "tạo mã khôi phục POST /api/recovery",
            rec.status_code == 200
            and len(rec_code) == 32
            and rec.headers.get("cache-control") == "no-store",
            rec.status_code,
        )
        t = time.perf_counter()
        pg = c.get("/api/progress").json()
        comp = (pg["points"][-1]["comparison"] if pg["points"] else None) or {}
        self.res["progress"] = {
            "n_points": len(pg["points"]),
            "seconds": round(time.perf_counter() - t, 2),
            "comparison": comp,
        }
        self.check(
            "theo dõi: 2 điểm, lần 2 có trạng thái",
            len(pg["points"]) == 2 and comp.get("status"),
            comp.get("status"),
        )
        self.check("cùng ảnh, chỉ đổi sáng: không ra 'xấu đi'", comp.get("status") != "xau_di")
        rep = c.get("/api/report")
        rep_ok = rep.status_code == 200 and "tham khảo" in rep.text
        self.check("báo cáo HTML có câu tham khảo", rep_ok)
        if s2.status_code == 201:
            r = c.delete(f"/api/scans/{s2.json()['id']}")
            self.check("xóa 1 lần chụp", r.status_code == 200)
            left = c.get("/api/scans").json()
            self.check("còn 1 lần chụp sau khi xóa", len(left) == 1)
        self.check("xóa toàn bộ dữ liệu", c.delete("/api/users/me").status_code == 200)
        self.check(
            "mã người dùng hết hiệu lực sau khi xóa",
            c.get("/api/scans").status_code == 401,
        )

    def run(self) -> dict:
        h = self.c.get("/api/health").json()
        self.res["health"] = h
        m = h["modules"]
        self.check("health: M1/M2 và M3 chạy thật", m["m1_m2"] == "that" and m["m3"] == "that", m)
        home = self.c.get("/")
        self.check("frontend phục vụ ở /", home.status_code == 200 and "<html" in home.text.lower())
        self.check("chưa mở phiên", self.c.get("/api/scans").status_code == 401)
        self.c.post("/api/session").raise_for_status()
        self.acne04()
        bad = self.upload("/vision/predict", b"not an image")
        self.check("ảnh hỏng: /vision/predict trả 400", bad.status_code == 400, bad.json())
        self.user_flow()
        self.res["passed"] = sum(x["ok"] for x in self.res["checks"])
        self.res["total"] = len(self.res["checks"])
        return self.res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/th12_e2e.json")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    res = Run(args.url).run()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{res['passed']}/{res['total']} kiểm tra đạt -> {args.out}")
    return 0 if res["passed"] == res["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
