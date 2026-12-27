"""Cổng chất lượng ảnh (PH2): độ nét, ánh sáng, khuôn mặt, khoảng cách, góc quay.

Mỗi lỗi có `blocking`. Chỉ chặn ảnh không phân tích được: tệp hỏng, quá nhỏ, quá mờ / tối / cháy sáng, không có da mặt,
hoặc ảnh má trái / phải chụp nhầm bên. Còn lại chỉ nhắc: trên 292 ảnh test ACNE04, 155 ảnh bị luật cũ chặn vì góc,
khoảng cách hay cận cảnh vẫn được M2 đoán đúng mức độ 79,4% (ảnh được nhận: 80,3%).

Ngưỡng hiện là giá trị tạm, chọn trên ảnh thử của tests/backend. Khi có bộ ảnh điện thoại của nhóm (KG5),
chạy `python -m backend.quality <thư mục ảnh>` để xem số đo từng ảnh rồi chỉnh THRESHOLDS.
"""
import io
import sys
from math import atan2, degrees
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from tracking.landmarks import IDX, LandmarkModelMissing, detect_landmarks
from tracking.pose import FRONTAL, LEFT, RIGHT, view_of, yaw_ratio

from . import identity, preprocess
from .config import MAX_IMAGE_BYTES as MAX_BYTES

MAX_PIXELS = 16_000_000
CHECK_SIDE = 1024  # đo trên ảnh thu về cạnh dài 1024 px, để ngưỡng không phụ thuộc độ phân giải
THRESHOLDS = {
    "min_side": 480,  # cạnh ngắn của ảnh gốc: nhỏ hơn thì nhắc
    "min_side_block": 240,  # nhỏ hơn thì chặn
    "sharpness_block": 5.0,
    "sharpness": 15.0,  # phương sai Laplacian trong vùng mặt (ảnh mờ thử: 2-3; ảnh rõ: > 20)
    "dark_block": 45,
    "dark_mean": 70,  # độ sáng trung bình (kênh V, 0-255) trong vùng mặt
    "bright_block": 0.6,
    "bright_frac": 0.25,  # tỉ lệ điểm ảnh cháy sáng (V >= 250) trong vùng mặt
    "face_min": 0.25,  # bề rộng mặt / bề rộng ảnh: nhỏ hơn là đứng quá xa
    "face_max": 0.95,  # lớn hơn là quá gần, mất một phần mặt
    "yaw": 0.18,  # mũi lệch khỏi giữa hai má (tỉ lệ bề rộng mặt): lớn hơn là quay nghiêng (~14 độ)
    "side_min": 0.25,  # ảnh má trái / phải: phải quay ít nhất chừng này (~19 độ)
    "side_max": 0.95,  # quay quá mức này (~52 độ) thì nửa mặt bị khuất, điểm mốc kém tin cậy
    "roll": 18,  # độ nghiêng của đường nối hai mắt
    "skin": 0.15,  # tỉ lệ điểm ảnh màu da, chỉ dùng khi không có bộ nhận da của M3
}
MESSAGES = {
    "too_small": "Ảnh quá nhỏ. Bạn chụp lại bằng camera điện thoại, không dùng ảnh chụp màn hình.",
    "unreadable": "Không đọc được ảnh. Bạn thử chụp lại hoặc chọn ảnh JPG, PNG hoặc WebP khác.",
    "too_large": f"Ảnh vượt quá {MAX_BYTES // (1024 * 1024)} MB. Hãy chọn ảnh nhỏ hơn.",
    "too_many_pixels": "Ảnh vượt quá 16 triệu điểm ảnh. Hãy giảm độ phân giải.",
    "animated": "Vui lòng dùng ảnh tĩnh.",
    "detector_unavailable": "Không thể kiểm tra khuôn mặt lúc này. Hãy thử lại sau.",
    "no_face": "Không thấy khuôn mặt hay vùng da nào. Bạn chọn ảnh chụp rõ khuôn mặt hoặc vùng da có mụn.",
    "close_up": "Không thấy đủ khuôn mặt nên không chia được theo trán, má, mũi, cằm và không so được với lần khác.",
    "blurry": "Ảnh bị mờ. Bạn giữ chắc máy, chạm vào màn hình để lấy nét rồi chụp lại.",
    "dark": "Ảnh hơi tối. Bạn ra chỗ sáng hơn, nên đứng gần cửa sổ, tránh ngược sáng.",
    "bright": "Ảnh bị cháy sáng. Bạn tránh ánh nắng hoặc đèn chiếu thẳng vào mặt, tắt đèn flash.",
    "too_far": "Mặt hơi nhỏ trong ảnh. Bạn đưa máy lại gần hơn.",
    "too_close": "Máy quá gần, mất một phần khuôn mặt. Bạn lùi ra một chút.",
    "turned": "Mặt đang quay nghiêng nên chỉ thấy rõ một bên má. Nhìn thẳng vào máy để thấy đủ hai bên.",
    "no_side_face": "Không thấy khuôn mặt. Bạn quay mặt vừa phải (khoảng 45 độ), vẫn để thấy cả hai mắt.",
    "not_turned": "Mặt chưa quay đủ. Bạn quay sang bên thêm một chút, khoảng 30-45 độ.",
    "too_turned": "Mặt quay quá nhiều. Bạn quay lại một chút, vẫn để thấy cả hai mắt.",
    "wrong_side": "Ảnh đang thấy má bên kia. Hãy quay mặt về phía ngược lại, hoặc chọn Lật ảnh nếu ảnh selfie bị lật gương.",
    "tilted": "Đầu đang nghiêng. Hãy giữ đầu và máy ảnh thẳng.",
}


# Lời nhắc khi ảnh vẫn dùng được. Đo trên 24 ảnh ACNE04: ảnh mờ, nhỏ giữ được mức độ nhưng đếm thiếu khoảng nửa số nốt.
NOTES = {
    "too_small": "Ảnh hơi nhỏ nên có thể đếm thiếu nốt mụn. Dùng ảnh gốc từ camera sẽ chính xác hơn.",
    "blurry": "Ảnh hơi mờ nên có thể đếm thiếu nốt mụn. Giữ chắc máy và chạm để lấy nét sẽ chính xác hơn.",
    "dark": "Ảnh hơi tối nên kết quả kém chắc chắn hơn. Chụp gần cửa sổ, tránh ngược sáng sẽ chính xác hơn.",
}


VIEW_LABELS = {
    FRONTAL: "Ảnh chính",
    LEFT: "Má trái",
    RIGHT: "Má phải",
}


def _issue(code, blocking=True):
    message = MESSAGES[code] if blocking else NOTES.get(code, MESSAGES[code])
    return {"code": code, "message": message, "blocking": blocking}


def skin_fraction(bgr: np.ndarray) -> float:
    """Tỉ lệ điểm ảnh có màu da (YCrCb). Ước lượng thô, chỉ dùng khi M3 không có bộ nhận da."""
    y, cr, cb = cv2.split(cv2.cvtColor(cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2YCrCb))
    return float(((cr >= 136) & (cr <= 190) & (cb >= 70) & (cb <= 127) & (y > 30)).mean())


def _looks_like_skin(bgr: np.ndarray) -> bool:
    return skin_fraction(bgr) >= THRESHOLDS["skin"]


def _report(issues, metrics, detector="none"):
    codes = {i["code"] for i in issues if i["blocking"]}
    notes = {i["code"] for i in issues} - codes
    checks = []

    def add(key, label, *failures):
        checks.append({"key": key, "label": label, "ok": codes.isdisjoint(failures), "warn": not notes.isdisjoint(failures)})

    if not metrics:
        add("file", "Tệp ảnh", *codes)
    else:
        add("resolution", "Độ phân giải", "too_small", "too_many_pixels")
    if "sharpness" in metrics:
        add("light", "Ánh sáng", "dark", "bright")
        if "dark" not in codes:  # Ảnh tối làm sai số đo độ nét.
            add("sharpness", "Độ nét", "blurry")
        add("face", "Khuôn mặt", "no_face", "close_up", "no_side_face", "detector_unavailable")
        if "face_ratio" in metrics:
            label = "Góc chụp và khoảng cách" if detector == "mediapipe" else "Khoảng cách"
            add("framing", label, "too_close", "too_far", "turned", "tilted",
                "not_turned", "too_turned", "wrong_side")
    order = list(MESSAGES)
    issues.sort(key=lambda i: (not i["blocking"], order.index(i["code"])))
    rep = {
        "ok": not codes,
        "issues": issues,
        "metrics": metrics,
        "checks": checks,
        "detector": detector,
        "detected_view": metrics.get("view"),
    }
    rep["readiness_score"] = preprocess.readiness_score(rep)
    return rep


def _haar(img):
    """Dùng bộ dò OpenCV khi thiếu MediaPipe. Một số bản OpenCV không kèm Haar."""
    cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade)
    if detector.empty():
        raise FileNotFoundError(cascade)
    faces = detector.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(48, 48))
    if not len(faces):
        return None
    x, y, w, h = map(int, max(faces, key=lambda box: box[2] * box[3]))
    return x, y, x + w - 1, y + h - 1


def _resize(bgr):
    h, w = bgr.shape[:2]
    s = CHECK_SIDE / max(h, w)
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr


def _pose_issue(t: float, view: str) -> str | None:
    if view == FRONTAL:
        return "turned" if round(abs(t), 3) > THRESHOLDS["yaw"] else None
    toward = -t if view == LEFT else t  # dương: đúng phía được yêu cầu
    if toward < -THRESHOLDS["yaw"]:
        return "wrong_side"
    if toward < THRESHOLDS["side_min"]:
        return "not_turned"
    return "too_turned" if toward > THRESHOLDS["side_max"] else None


def _detect_face(img: np.ndarray, view: str):
    box = None
    detector = "mediapipe"
    try:
        pts = detect_landmarks(img)
    except (LandmarkModelMissing, ImportError, RuntimeError):
        pts = None
        detector = "haar" if view == FRONTAL else "none"  # Haar chỉ dò được mặt chính diện
        try:
            box = _haar(img) if view == FRONTAL else None
        except (AttributeError, OSError, cv2.error):
            detector = "none"
    return pts, box, detector


def _evaluate(
    h0: int,
    w0: int,
    img: np.ndarray,
    pts: np.ndarray | None,
    box,
    detector: str,
    view: str,
    looks_like_skin=None,
) -> dict:
    h, w = img.shape[:2]
    metrics = {"width": w0, "height": h0}
    issues = [_issue("too_small", blocking=False)] if min(h0, w0) < THRESHOLDS["min_side"] else []
    metrics["face_check"] = detector != "none"
    metrics["view"] = None if pts is None else view_of(pts)
    if pts is not None:
        x0, y0 = np.maximum(pts.min(0), 0).astype(int)
        x1, y1 = np.minimum(pts.max(0), [w - 1, h - 1]).astype(int)
        box = x0, y0, x1, y1
        right, left = pts[IDX["face_side_r"]], pts[IDX["face_side_l"]]
        # Mặt quay sang bên: hai điểm mép má gần nhau lại, nên đo bằng bề ngang khung mặt.
        face_w = float(np.linalg.norm(left - right)) if view == FRONTAL else float(x1 - x0)
        metrics["face_ratio"] = round(face_w / w, 3)
        # Vị trí mũi giữa hai má (0,5 = chính diện).
        t = yaw_ratio(pts)
        metrics["yaw"] = round(abs(t), 3)
        dx, dy = pts[IDX["eye_outer_l"]] - pts[IDX["eye_outer_r"]]
        metrics["roll_degrees"] = round(abs(degrees(atan2(dy, dx))), 1)
        pose = _pose_issue(t, view)
        if pose:
            issues.append(_issue(pose, blocking=pose in ("wrong_side", "not_turned")))
        if metrics["roll_degrees"] > THRESHOLDS["roll"]:
            issues.append(_issue("tilted", blocking=False))
    if box is not None:
        x0, y0, x1, y1 = box
        roi = img[y0:y1 + 1, x0:x1 + 1]
        if detector == "haar":
            metrics["face_ratio"] = round((x1 - x0 + 1) / w, 3)
        touches_edge = x0 <= 2 or y0 <= 2 or x1 >= w - 3 or y1 >= h - 3
        if metrics["face_ratio"] > THRESHOLDS["face_max"] or (touches_edge and metrics["face_ratio"] > 0.6):
            issues.append(_issue("too_close", blocking=False))
        elif metrics["face_ratio"] < THRESHOLDS["face_min"]:
            issues.append(_issue("too_far", blocking=False))
    else:
        roi = img
        if not metrics["face_check"]:
            issues.append(_issue("detector_unavailable"))
        elif view != FRONTAL:  # không biết là má bên nào
            issues.append(_issue("no_side_face"))
        elif (looks_like_skin or _looks_like_skin)(img):
            issues.append(_issue("close_up", blocking=False))
        else:
            issues.append(_issue("no_face"))
    if roi.size == 0:
        roi = img
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    v = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 2]
    metrics["sharpness"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
    metrics["brightness"] = round(float(v.mean()), 1)
    metrics["bright_frac"] = round(float((v >= 250).mean()), 3)
    if metrics["brightness"] < THRESHOLDS["dark_mean"]:
        issues.append(_issue("dark", metrics["brightness"] < THRESHOLDS["dark_block"]))
    elif metrics["bright_frac"] > THRESHOLDS["bright_frac"]:
        issues.append(_issue("bright", metrics["bright_frac"] > THRESHOLDS["bright_block"]))
    if metrics["sharpness"] < THRESHOLDS["sharpness"] and "dark" not in [i["code"] for i in issues]:
        issues.append(_issue("blurry", metrics["sharpness"] < THRESHOLDS["sharpness_block"]))  # ảnh tối thì Laplacian thấp sẵn: báo tối trước
    return _report(issues, metrics, detector)


def _scale_landmarks(pts: np.ndarray | None, src_shape: tuple[int, int], dst_shape: tuple[int, int]) -> np.ndarray | None:
    if pts is None:
        return None
    hs, ws = src_shape
    hd, wd = dst_shape
    if (hs, ws) == (hd, wd):
        return pts
    return np.asarray(pts, dtype=np.float64) * np.array([wd / ws, hd / hs], dtype=np.float64)


def _check_with_landmarks(
    bgr: np.ndarray | None, view: str = FRONTAL, looks_like_skin=None
) -> tuple[dict, np.ndarray | None]:
    if bgr is None:
        return _report([_issue("unreadable")], {}), None
    h0, w0 = bgr.shape[:2]
    metrics = {"width": w0, "height": h0}
    if min(h0, w0) < THRESHOLDS["min_side_block"]:
        return _report([_issue("too_small")], metrics), None
    if w0 * h0 > MAX_PIXELS:
        return _report([_issue("too_many_pixels")], metrics), None
    img = _resize(bgr)
    pts, box, detector = _detect_face(img, view)
    report = _evaluate(h0, w0, img, pts, box, detector, view, looks_like_skin)
    return report, _scale_landmarks(pts, img.shape[:2], (h0, w0))


def check(bgr: np.ndarray | None, view: str = FRONTAL, looks_like_skin=None) -> dict:
    """Ảnh BGR (OpenCV) -> {ok, issues: [{code, message, blocking}], metrics}. Lỗi đầu tiên là lỗi nên sửa trước.

    `view`: góc người dùng được yêu cầu chụp (tracking.pose.VIEWS). Ảnh chính nhận mọi góc; góc thật nằm ở
    metrics["view"] (None nếu không thấy mặt). `looks_like_skin(bgr)`: chỉ gọi khi không thấy khuôn mặt.
    """
    return _check_with_landmarks(bgr, view, looks_like_skin)[0]


def _decode(data: bytes) -> tuple[np.ndarray | None, str | None]:
    if len(data) > MAX_BYTES:
        return None, "too_large"
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as raw:
            if raw.width * raw.height > MAX_PIXELS:
                return None, "too_many_pixels"
            if getattr(raw, "is_animated", False):
                return None, "animated"
            ImageOps.exif_transpose(raw, in_place=True)
            if "A" in raw.getbands() or "transparency" in raw.info:
                rgba = raw.convert("RGBA")
                im = Image.new("RGB", raw.size, "white")
                im.paste(rgba, mask=rgba.getchannel("A"))
            else:
                im = raw.convert("RGB")
            return np.ascontiguousarray(np.asarray(im)[:, :, ::-1]), None
    except Image.DecompressionBombError:
        return None, "too_many_pixels"
    except Exception:  # noqa: BLE001 - Pillow có thể phát sinh nhiều loại lỗi khi tệp bị hỏng
        return None, "unreadable"


def decode(data: bytes) -> np.ndarray | None:
    """Trả ảnh BGR đã xoay theo EXIF và bỏ siêu dữ liệu, hoặc None với ảnh không hợp lệ."""
    return _decode(data)[0]


def inspect_with_landmarks(
    data: bytes, view: str = FRONTAL, looks_like_skin=None
) -> tuple[np.ndarray | None, dict, np.ndarray | None]:
    """Giải mã, cắt viền đen/trắng thừa (nếu có) và trả (bgr, report, landmarks)."""
    bgr, error = _decode(data)
    if error:
        return None, _report([_issue(error)], {}), None
    h0, w0 = bgr.shape[:2]
    trimmed = False
    if min(h0, w0) >= THRESHOLDS["min_side_block"] and w0 * h0 <= MAX_PIXELS:
        bgr, trimmed = preprocess.trim_borders(bgr)
    report, pts = _check_with_landmarks(bgr, view, looks_like_skin)
    if trimmed:
        report["border_trimmed"] = True
    return bgr, report, pts


def inspect_upload(data: bytes, view: str = FRONTAL, looks_like_skin=None) -> tuple[np.ndarray | None, dict]:
    """Giải mã một lần và trả cả lý do từ chối tệp cho giao diện."""
    bgr, report, _ = inspect_with_landmarks(data, view, looks_like_skin)
    return bgr, report


def auto_assign_batch(items: list[tuple[str, bytes]], looks_like_skin=None) -> dict:
    """Nhận 1–3 ảnh (filename, bytes): cắt viền, tự phân loại góc, phát hiện trùng góc và đối chiếu cùng mặt."""
    candidates: dict[str, list[dict]] = {FRONTAL: [], LEFT: [], RIGHT: []}
    unassigned: list[dict] = []

    for index, (filename, raw) in enumerate(items):
        bgr, error = _decode(raw)
        if error:
            rep = _report([_issue(error)], {})
            unassigned.append(
                {
                    "index": index,
                    "filename": filename,
                    "detected_view": None,
                    "report": rep,
                    "code": error,
                    "reason": rep["issues"][0]["message"],
                }
            )
            continue

        h0, w0 = bgr.shape[:2]
        if min(h0, w0) < THRESHOLDS["min_side_block"] or w0 * h0 > MAX_PIXELS:
            rep, _ = _check_with_landmarks(bgr, FRONTAL, looks_like_skin)
            unassigned.append(
                {
                    "index": index,
                    "filename": filename,
                    "detected_view": None,
                    "report": rep,
                    "code": rep["issues"][0]["code"],
                    "reason": rep["issues"][0]["message"],
                }
            )
            continue

        bgr, trimmed = preprocess.trim_borders(bgr)
        h0, w0 = bgr.shape[:2]
        img = _resize(bgr)
        pts, box, detector = _detect_face(img, FRONTAL)
        if pts is not None:
            t = yaw_ratio(pts)
            detected_view = view_of(pts)
            target_view = FRONTAL if abs(t) < THRESHOLDS["side_min"] else (RIGHT if t > 0 else LEFT)
        else:
            detected_view = None
            target_view = FRONTAL

        rep = _evaluate(h0, w0, img, pts, box, detector, target_view, looks_like_skin)
        if trimmed:
            rep["border_trimmed"] = True
        pts_orig = _scale_landmarks(pts, img.shape[:2], (h0, w0))

        entry = {
            "index": index,
            "filename": filename,
            "detected_view": detected_view,
            "report": rep,
        }
        if not rep["ok"]:
            unassigned.append(
                {
                    **entry,
                    "code": rep["issues"][0]["code"],
                    "reason": rep["issues"][0]["message"],
                }
            )
            continue
        candidates[target_view].append({**entry, "bgr": bgr, "pts": pts_orig})

    views_out: dict[str, dict] = {}
    assigned_photos: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for view_name in (FRONTAL, LEFT, RIGHT):
        group = candidates[view_name]
        if not group:
            continue
        group.sort(key=lambda item: (-item["report"]["readiness_score"], item["index"]))
        winner = group[0]
        views_out[view_name] = {
            "index": winner["index"],
            "filename": winner["filename"],
            "detected_view": winner["detected_view"],
            "report": winner["report"],
        }
        assigned_photos[view_name] = (winner["bgr"], winner["pts"])
        for extra in group[1:]:
            unassigned.append(
                {
                    "index": extra["index"],
                    "filename": extra["filename"],
                    "detected_view": extra["detected_view"],
                    "report": extra["report"],
                    "code": "duplicate_view",
                    "reason": (
                        f"Trùng góc chụp ({VIEW_LABELS[view_name]}). "
                        "Hệ thống đã giữ ảnh có điểm chuẩn bị tốt hơn."
                    ),
                }
            )

    unassigned.sort(key=lambda item: item["index"])
    ident = identity.verify_batch(assigned_photos)
    ok = bool(views_out) and not unassigned and not ident["blocking"]
    return {
        "ok": ok,
        "views": views_out,
        "unassigned": unassigned,
        "identity": ident,
    }


def main(argv=sys.argv[1:]):
    for path in sorted(p for a in argv for p in (Path(a).iterdir() if Path(a).is_dir() else [Path(a)])):
        _, r = inspect_upload(path.read_bytes())
        print(f"{path.name:<32} {'ĐẠT ' if r['ok'] else 'LỖI '} {[i['code'] for i in r['issues']]} {r['metrics']}")


if __name__ == "__main__":
    main()
