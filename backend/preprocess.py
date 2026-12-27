"""Tiền xử lý ảnh số bằng OpenCV bảo toàn tín hiệu lâm sàng và tính điểm chuẩn bị ảnh.

Nguyên tắc y khoa:
- Chỉ cắt viền đen/trắng đồng nhất tối đa 12% mỗi cạnh (ảnh chụp màn hình/đóng khung).
- Chỉ nâng sáng gamma nhẹ (0,82..0,92) khi vùng mặt hơi tối (V trong [45, 70)).
- Chỉ cân bằng trắng Gray-World có giảm chấn (alpha=0,25, hệ số kênh kẹp [0,90, 1,10])
  khi lệch màu > 18% (ánh đèn vàng/xanh gắt), bảo toàn độ đỏ viêm a*.
- Tuyệt đối KHÔNG dùng CLAHE, sharpen mạnh hay khử nhiễu làm mất kết cấu nhân mụn/sẩn nhỏ.
"""

from __future__ import annotations

import cv2
import numpy as np

BORDER_MAX_RATIO = 0.12
BORDER_MIN_PIXELS = 2
BORDER_STD_MAX = 4.5
BORDER_DARK_MEAN = 22.0
BORDER_WHITE_MEAN = 236.0
BORDER_NEUTRAL_PTP = 10.0
MIN_SAFE_SIDE = 240

GAMMA_MIN = 0.82
GAMMA_MAX = 0.92
BRIGHTNESS_GAMMA_LOW = 45.0
BRIGHTNESS_GAMMA_HIGH = 70.0

WB_DEV_THRESHOLD = 0.18
WB_ALPHA = 0.25
WB_GAIN_MIN = 0.90
WB_GAIN_MAX = 1.10


def _is_uniform_border(strip: np.ndarray) -> bool:
    """Kiểm tra một hàng/cột BGR có phải viền đen hoặc trắng trung tính đồng nhất không."""
    ch_mean = strip.mean(axis=0)
    if float(ch_mean.max() - ch_mean.min()) > BORDER_NEUTRAL_PTP:
        return False
    mean = float(ch_mean.mean())
    if BORDER_DARK_MEAN < mean < BORDER_WHITE_MEAN:
        return False
    return float(strip.std()) <= BORDER_STD_MAX


def trim_borders(bgr: np.ndarray, max_ratio: float = BORDER_MAX_RATIO) -> tuple[np.ndarray, bool]:
    """Cắt viền đen/trắng đồng nhất (<= 12%/cạnh). Không cắt ảnh đơn sắc hoặc ảnh quá nhỏ."""
    if bgr is None or bgr.ndim != 3:
        return bgr, False
    h, w = bgr.shape[:2]
    if min(h, w) < 32:
        return bgr, False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 6.0:
        return bgr, False

    max_y = int(h * max_ratio)
    max_x = int(w * max_ratio)

    def _scan_tb(arr: np.ndarray, limit: int) -> tuple[int, int]:
        ah = arr.shape[0]
        t = 0
        while t < limit and _is_uniform_border(arr[t]):
            t += 1
        b = 0
        while b < limit and _is_uniform_border(arr[ah - 1 - b]):
            b += 1
        return (t if t >= BORDER_MIN_PIXELS else 0), (b if b >= BORDER_MIN_PIXELS else 0)

    def _scan_lr(arr: np.ndarray, limit: int) -> tuple[int, int]:
        aw = arr.shape[1]
        lf = 0
        while lf < limit and _is_uniform_border(arr[:, lf]):
            lf += 1
        rt = 0
        while rt < limit and _is_uniform_border(arr[:, aw - 1 - rt]):
            rt += 1
        return (lf if lf >= BORDER_MIN_PIXELS else 0), (rt if rt >= BORDER_MIN_PIXELS else 0)

    # Quét 2 chiều theo thứ tự cho phép cắt sạch cả trường hợp viền hỗn hợp (đen trên/dưới + trắng trái/phải).
    top, bottom = _scan_tb(bgr, max_y)
    mid_tb = bgr[top : h - bottom] if (top or bottom) else bgr
    left, right = _scan_lr(mid_tb, max_x)
    if (left or right) and not (top or bottom):
        top, bottom = _scan_tb(bgr[:, left : w - right], max_y)

    if not (top or bottom or left or right):
        return bgr, False

    # Không tự làm ảnh hợp lệ rơi xuống dưới ngưỡng chặn 240 px.
    if h >= MIN_SAFE_SIDE and h - top - bottom < MIN_SAFE_SIDE:
        top = bottom = 0
    if w >= MIN_SAFE_SIDE and w - left - right < MIN_SAFE_SIDE:
        left = right = 0
    if not (top or bottom or left or right):
        return bgr, False

    cropped = np.ascontiguousarray(bgr[top : h - bottom, left : w - right])
    return cropped, True


def normalize_for_ai(bgr: np.ndarray, report: dict | None = None) -> tuple[np.ndarray, dict]:
    """Chuẩn hóa nhẹ bảo toàn tín hiệu lâm sàng trước khi đưa vào mô hình AI."""
    if bgr is None or bgr.size == 0:
        return bgr, {"steps_applied": [], "gamma": None, "wb_gains": None}

    out = bgr
    steps: list[str] = []
    gamma_used: float | None = None
    wb_gains: list[float] | None = None

    metrics = (report or {}).get("metrics") or {}
    brightness = metrics.get("brightness")
    if brightness is None:
        brightness = float(cv2.cvtColor(out, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    else:
        brightness = float(brightness)

    if BRIGHTNESS_GAMMA_LOW <= brightness < BRIGHTNESS_GAMMA_HIGH:
        ratio = (brightness - BRIGHTNESS_GAMMA_LOW) / (BRIGHTNESS_GAMMA_HIGH - BRIGHTNESS_GAMMA_LOW)
        gamma = float(np.clip(GAMMA_MIN + (GAMMA_MAX - GAMMA_MIN) * ratio, GAMMA_MIN, GAMMA_MAX))
        gamma_used = round(gamma, 3)
        lut = np.clip(
            np.round(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0), 0, 255
        ).astype(np.uint8)
        out = cv2.LUT(out, lut)
        steps.append("gamma_lift")

    means = out.reshape(-1, 3).mean(axis=0).astype(np.float64)
    gray_mean = float(means.mean())
    if gray_mean > 1.0 and float(means.min()) > 1.0:
        max_dev = float(np.max(np.abs(means - gray_mean) / gray_mean))
        if max_dev > WB_DEV_THRESHOLD:
            raw_gains = gray_mean / means
            gains = np.clip(1.0 + WB_ALPHA * (raw_gains - 1.0), WB_GAIN_MIN, WB_GAIN_MAX)
            out = np.clip(np.round(out.astype(np.float32) * gains.reshape(1, 1, 3)), 0, 255).astype(
                np.uint8
            )
            wb_gains = [round(float(g), 4) for g in gains]
            steps.append("damped_gray_world")

    return np.ascontiguousarray(out), {
        "steps_applied": steps,
        "gamma": gamma_used,
        "wb_gains": wb_gains,
    }


def readiness_score(report: dict) -> int:
    """Tính điểm chuẩn bị ảnh 0–100 (Độ nét 25 + Ánh sáng 25 + Khung hình 20 + Góc mặt 20 + Phân giải 10)."""
    if not report:
        return 0
    metrics = report.get("metrics") or {}
    if not metrics:
        return 0

    issues = report.get("issues") or []
    blocking = {i["code"] for i in issues if i.get("blocking")}
    warns = {i["code"] for i in issues if not i.get("blocking")}

    # 1. Độ phân giải (10đ)
    min_side = min(metrics.get("width", 0), metrics.get("height", 0))
    if "too_small" in blocking or "too_many_pixels" in blocking:
        res_score = 0
    elif "too_small" in warns:
        res_score = round(4 + 4 * max(0.0, min(1.0, (min_side - 240) / 240)))
    elif min_side >= 720:
        res_score = 10
    else:
        res_score = round(8 + 2 * max(0.0, min(1.0, (min_side - 480) / 240)))

    # 2. Ánh sáng (25đ)
    if "brightness" not in metrics or "dark" in blocking or "bright" in blocking:
        light_score = 0
    else:
        v = float(metrics["brightness"])
        bf = float(metrics.get("bright_frac", 0.0))
        if "dark" in warns:
            light_score = round(10 + 10 * max(0.0, min(1.0, (v - 45.0) / 25.0)))
        elif "bright" in warns:
            light_score = round(10 + 10 * max(0.0, min(1.0, (0.60 - bf) / 0.35)))
        else:
            light_score = 25
            if v > 225.0:
                light_score -= min(5, round((v - 225.0) / 6.0))
            if bf > 0.15:
                light_score -= min(3, round((bf - 0.15) * 30.0))
            light_score = max(15, light_score)

    # 3. Độ nét (25đ)
    if "sharpness" not in metrics or "dark" in blocking or "blurry" in blocking:
        sharp_score = 0
    else:
        sharp = float(metrics["sharpness"])
        if "blurry" in warns:
            sharp_score = round(8 + 10 * max(0.0, min(1.0, (sharp - 5.0) / 10.0)))
        elif sharp >= 25.0:
            sharp_score = 25
        else:
            sharp_score = round(20 + 5 * max(0.0, min(1.0, (sharp - 15.0) / 10.0)))

    # 4. Khuôn mặt & khoảng cách (20đ)
    if blocking & {"no_face", "no_side_face", "detector_unavailable"}:
        framing_score = 0
    elif "close_up" in warns:
        framing_score = 10
    elif "face_ratio" in metrics:
        fr = float(metrics["face_ratio"])
        if warns & {"too_far", "too_close"}:
            framing_score = 10
        elif 0.28 <= fr <= 0.85:
            framing_score = 20
        else:
            framing_score = 16
    else:
        framing_score = 0

    # 5. Góc mặt (20đ)
    if blocking & {"no_face", "no_side_face", "detector_unavailable", "wrong_side", "not_turned"}:
        pose_score = 0
    elif "close_up" in warns:
        pose_score = 10
    else:
        pose_score = 20
        if warns & {"turned", "too_turned"}:
            pose_score -= 8
        if "tilted" in warns:
            pose_score -= 6
        elif float(metrics.get("roll_degrees", 0.0)) > 12.0:
            pose_score -= 2
        pose_score = max(0, pose_score)

    total = max(0, min(100, res_score + light_score + sharp_score + framing_score + pose_score))
    if not report.get("ok", not blocking):
        total = min(total, 49)
    return int(total)


def prepare_for_model(bgr: np.ndarray, report: dict | None = None) -> tuple[np.ndarray, dict]:
    """Chạy đầy đủ tiền xử lý OpenCV an toàn (cắt viền + chuẩn hóa nhẹ) trước khi fit_size."""
    already_trimmed = bool((report or {}).get("border_trimmed"))
    if already_trimmed:
        trimmed = True
    else:
        bgr, trimmed = trim_borders(bgr)
    out, norm = normalize_for_ai(bgr, report)
    steps = (["trim_borders"] if trimmed else []) + norm["steps_applied"]
    meta = {
        "steps_applied": steps,
        "border_trimmed": trimmed,
        "gamma": norm["gamma"],
        "wb_gains": norm["wb_gains"],
    }
    if report is not None:
        meta["readiness_score"] = report.get("readiness_score", readiness_score(report))
    return out, meta
