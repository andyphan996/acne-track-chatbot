"""Cổng chất lượng ảnh (PH2): độ nét, ánh sáng, khuôn mặt, khoảng cách, góc quay.

Ngưỡng hiện là giá trị tạm, chọn trên ảnh thử của tests/backend. Khi có bộ ảnh điện thoại của nhóm (KG5),
chạy `python -m backend.quality <thư mục ảnh>` để xem số đo từng ảnh rồi chỉnh THRESHOLDS.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tracking.landmarks import IDX, LandmarkModelMissing, detect_landmarks

CHECK_SIDE = 1024  # đo trên ảnh thu về cạnh dài 1024 px, để ngưỡng không phụ thuộc độ phân giải
THRESHOLDS = {
    "min_side": 480,  # cạnh ngắn của ảnh gốc
    "sharpness": 15.0,  # phương sai Laplacian trong vùng mặt (ảnh mờ thử: 2-3; ảnh rõ: > 20)
    "dark_mean": 70,  # độ sáng trung bình (kênh V, 0-255) trong vùng mặt
    "bright_frac": 0.25,  # tỉ lệ điểm ảnh cháy sáng (V >= 250) trong vùng mặt
    "face_min": 0.25,  # bề rộng mặt / bề rộng ảnh: nhỏ hơn là đứng quá xa
    "face_max": 0.95,  # lớn hơn là quá gần, mất một phần mặt
    "yaw": 0.18,  # mũi lệch khỏi giữa hai má (tỉ lệ bề rộng mặt): lớn hơn là quay nghiêng
}
MESSAGES = {
    "too_small": "Ảnh quá nhỏ. Bạn chụp lại bằng camera điện thoại, không dùng ảnh chụp màn hình.",
    "unreadable": "Không đọc được ảnh. Bạn thử chụp lại hoặc chọn ảnh JPG/PNG khác.",
    "no_face": "Không thấy khuôn mặt. Bạn chụp chính diện, để cả khuôn mặt nằm trong khung.",
    "blurry": "Ảnh bị mờ. Bạn giữ chắc máy, chạm vào màn hình để lấy nét rồi chụp lại.",
    "dark": "Ảnh hơi tối. Bạn ra chỗ sáng hơn, nên đứng gần cửa sổ, tránh ngược sáng.",
    "bright": "Ảnh bị cháy sáng. Bạn tránh ánh nắng hoặc đèn chiếu thẳng vào mặt, tắt đèn flash.",
    "too_far": "Mặt hơi nhỏ trong ảnh. Bạn đưa máy lại gần hơn.",
    "too_close": "Máy quá gần, mất một phần khuôn mặt. Bạn lùi ra một chút.",
    "turned": "Mặt đang quay nghiêng. Bạn nhìn thẳng vào máy.",
}


def _issue(code):
    return {"code": code, "message": MESSAGES[code]}


def _resize(bgr):
    h, w = bgr.shape[:2]
    s = CHECK_SIDE / max(h, w)
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr


def check(bgr: np.ndarray | None) -> dict:
    """Ảnh BGR (OpenCV) -> {ok, issues: [{code, message}], metrics}. Lỗi đầu tiên là lỗi nên sửa trước."""
    if bgr is None:
        return {"ok": False, "issues": [_issue("unreadable")], "metrics": {}}
    h0, w0 = bgr.shape[:2]
    metrics = {"width": w0, "height": h0}
    if min(h0, w0) < THRESHOLDS["min_side"]:
        return {"ok": False, "issues": [_issue("too_small")], "metrics": metrics}
    img = _resize(bgr)
    h, w = img.shape[:2]
    issues = []
    try:
        pts = detect_landmarks(img)
        metrics["face_check"] = True
    except LandmarkModelMissing:
        pts, metrics["face_check"] = None, False  # thiếu mô hình MediaPipe: bỏ qua kiểm tra mặt, đo trên cả ảnh
    if pts is not None:
        x0, y0 = np.maximum(pts.min(0), 0).astype(int)
        x1, y1 = np.minimum(pts.max(0), [w - 1, h - 1]).astype(int)
        roi = img[y0:y1 + 1, x0:x1 + 1]
        right, left, nose = pts[IDX["face_side_r"]], pts[IDX["face_side_l"]], pts[IDX["nose_tip"]]
        face_w = float(np.linalg.norm(left - right))
        metrics["face_ratio"] = round(face_w / w, 3)
        # Vị trí mũi giữa hai má (0,5 = chính diện).
        t = float(np.dot(nose - right, left - right) / max(face_w ** 2, 1e-6))
        metrics["yaw"] = round(abs(t - 0.5), 3)
        touches_edge = x0 <= 2 or y0 <= 2 or x1 >= w - 3 or y1 >= h - 3
        if metrics["face_ratio"] > THRESHOLDS["face_max"] or (touches_edge and metrics["face_ratio"] > 0.6):
            issues.append(_issue("too_close"))
        elif metrics["face_ratio"] < THRESHOLDS["face_min"]:
            issues.append(_issue("too_far"))
        if metrics["yaw"] > THRESHOLDS["yaw"]:
            issues.append(_issue("turned"))
    elif metrics["face_check"]:
        issues.append(_issue("no_face"))
        roi = img
    else:
        roi = img
    if roi.size == 0:
        roi = img
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    v = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 2]
    metrics["sharpness"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
    metrics["brightness"] = round(float(v.mean()), 1)
    metrics["bright_frac"] = round(float((v >= 250).mean()), 3)
    if metrics["brightness"] < THRESHOLDS["dark_mean"]:
        issues.append(_issue("dark"))
    elif metrics["bright_frac"] > THRESHOLDS["bright_frac"]:
        issues.append(_issue("bright"))
    if metrics["sharpness"] < THRESHOLDS["sharpness"] and "dark" not in [i["code"] for i in issues]:
        issues.append(_issue("blurry"))  # ảnh tối thì Laplacian thấp sẵn: báo tối trước
    order = list(MESSAGES)
    issues.sort(key=lambda i: order.index(i["code"]))
    return {"ok": not issues, "issues": issues, "metrics": metrics}


def decode(data: bytes) -> np.ndarray | None:
    """Bytes -> ảnh BGR đã xoay theo EXIF (ảnh điện thoại hay lưu xoay bằng EXIF)."""
    from PIL import Image, ImageOps

    import io
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:  # noqa: BLE001 - mọi lỗi đọc ảnh đều là "ảnh không hợp lệ"
        return None
    return np.ascontiguousarray(np.asarray(im)[:, :, ::-1])


def main(argv=sys.argv[1:]):
    for path in sorted(p for a in argv for p in (Path(a).iterdir() if Path(a).is_dir() else [Path(a)])):
        r = check(decode(path.read_bytes()))
        print(f"{path.name:<32} {'ĐẠT ' if r['ok'] else 'LỖI '} {[i['code'] for i in r['issues']]} {r['metrics']}")


if __name__ == "__main__":
    main()
