"""Kiểm duyệt đồng nhất khuôn mặt 2 tầng khi tải 2–3 ảnh góc mặt cùng lúc.

- Tầng 1 (`sface`): OpenCV `cv2.FaceRecognizerSF` nạp `models/face_recognition_sface_2021dec.onnx`
  (hoặc biến môi trường `SFACE_MODEL`), dựng mảng 15 phần tử từ 5 mốc MediaPipe -> alignCrop ->
  feature -> match(..., FR_COSINE).
  Ngưỡng: >= 0,32 match, [0,20, 0,32) uncertain, < 0,20 mismatch.
- Tầng 2 (`mediapipe_fallback`): tự động dùng khi thiếu tệp SFace: kết hợp độ tương đồng vector
  tỉ lệ hình học theo chiều dọc chuẩn hóa (bền góc quay 0–45°) và tương quan histogram màu da
  a*, b* CIE Lab vùng mặt (0,55 * geo + 0,45 * skin).
  Ngưỡng: >= 0,72 match, [0,45, 0,72) uncertain, < 0,45 mismatch.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from tracking.landmarks import IDX
from tracking.pose import FRONTAL

from . import config

log = logging.getLogger("backend")

SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_MATCH = 0.32
SFACE_UNCERTAIN = 0.20

FALLBACK_MATCH = 0.72
FALLBACK_UNCERTAIN = 0.45

_SFACE_LOCK = Lock()
_SFACE_CACHE: tuple[str, object] | None = None

MESSAGES = {
    "match": "Các ảnh khớp cùng một khuôn mặt.",
    "uncertain": (
        "Chưa chắc chắn các ảnh thuộc cùng một khuôn mặt (có thể do ánh sáng hoặc góc quay khác nhau). "
        "Hãy kiểm tra lại và xác nhận nếu đúng là cùng một người."
    ),
    "mismatch": (
        "Các ảnh tải lên có dấu hiệu không phải cùng một khuôn mặt. "
        "Hãy kiểm tra và chọn lại đúng các ảnh của cùng một người."
    ),
    "missing_landmarks": (
        "Không phát hiện đủ điểm mốc khuôn mặt trên một trong các ảnh để đối chiếu tự động. "
        "Hãy xác nhận các ảnh thuộc cùng một người trước khi lưu."
    ),
}


def sface_model_path() -> Path:
    env = os.environ.get("SFACE_MODEL", "").strip()
    return Path(env) if env else config.MODELS_DIR / SFACE_FILENAME


def _load_sface():
    """Nạp và cache cv2.FaceRecognizerSF theo đường dẫn hiện tại (thread-safe)."""
    global _SFACE_CACHE
    path = sface_model_path()
    if not path.is_file() or not hasattr(cv2, "FaceRecognizerSF"):
        return None
    key = str(path.resolve())
    with _SFACE_LOCK:
        if _SFACE_CACHE is not None and _SFACE_CACHE[0] == key:
            return _SFACE_CACHE[1]
        try:
            recognizer = cv2.FaceRecognizerSF.create(key, "")
        except Exception as exc:
            log.warning("Không nạp được SFace (%s), chuyển sang tầng dự phòng MediaPipe: %s", path.name, exc)
            return None
        _SFACE_CACHE = (key, recognizer)
        return recognizer


def active_method() -> str:
    return "sface" if _load_sface() is not None else "mediapipe_fallback"


def _eye_centers(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lấy tâm mắt phải và mắt trái từ mốc MediaPipe, rơi về khóe mắt ngoài nếu mốc tổng hợp."""
    r_outer = pts[IDX["eye_outer_r"]]
    l_outer = pts[IDX["eye_outer_l"]]
    iod = float(np.linalg.norm(l_outer - r_outer))
    if len(pts) > 362 and iod > 1e-3:
        bridge = pts[IDX["nose_bridge"]]
        r_in, l_in = pts[133], pts[362]
        r_ok = (
            float(np.linalg.norm(r_in - r_outer)) < 0.55 * iod
            and float(np.linalg.norm(r_in - bridge)) < 0.45 * iod
        )
        l_ok = (
            float(np.linalg.norm(l_in - l_outer)) < 0.55 * iod
            and float(np.linalg.norm(l_in - bridge)) < 0.45 * iod
        )
        if r_ok and l_ok:
            return 0.5 * (r_outer + r_in), 0.5 * (l_outer + l_in)
    return r_outer, l_outer


def face_box_from_landmarks(pts: np.ndarray) -> np.ndarray:
    """Dựng mảng 15 phần tử chuẩn YuNet/SFace từ 5 mốc MediaPipe và khung bao khuôn mặt."""
    pts = np.asarray(pts, dtype=np.float32)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    eye_r, eye_l = _eye_centers(pts)
    nose = pts[IDX["nose_tip"]]
    mouth_r = pts[IDX["mouth_r"]]
    mouth_l = pts[IDX["mouth_l"]]
    return np.array(
        [
            x0,
            y0,
            max(1.0, x1 - x0),
            max(1.0, y1 - y0),
            eye_r[0],
            eye_r[1],
            eye_l[0],
            eye_l[1],
            nose[0],
            nose[1],
            mouth_r[0],
            mouth_r[1],
            mouth_l[0],
            mouth_l[1],
            1.0,
        ],
        dtype=np.float32,
    )


def _sface_feature(recognizer, bgr: np.ndarray, pts: np.ndarray) -> np.ndarray:
    row = face_box_from_landmarks(pts)
    with _SFACE_LOCK:
        aligned = recognizer.alignCrop(bgr, row)
        feat = recognizer.feature(aligned)
        # OpenCV FaceRecognizerSF có thể tái sử dụng buffer nội bộ giữa các lần gọi.
        return np.array(feat, dtype=np.float32, copy=True)


def _sface_score(recognizer, feat_a: np.ndarray, feat_b: np.ndarray) -> float:
    metric = getattr(cv2, "FaceRecognizerSF_FR_COSINE", 0)
    with _SFACE_LOCK:
        return float(recognizer.match(feat_a, feat_b, metric))


def _geo_vector(pts: np.ndarray) -> np.ndarray:
    """Vector tỉ lệ hình học theo trục dọc trán–cằm, bền với góc quay ngang 0–45°."""
    pts = np.asarray(pts, dtype=np.float64)
    top = pts[IDX["forehead_top"]]
    chin = pts[IDX["chin"]]
    axis = chin - top
    height = max(float(np.linalg.norm(axis)), 1e-6)
    ey = axis / height

    def proj(key: str) -> float:
        return float(np.dot(pts[IDX[key]] - top, ey) / height)

    brow = 0.5 * (proj("brow_r") + proj("brow_l"))
    eye = 0.5 * (proj("eye_outer_r") + proj("eye_outer_l"))
    bridge = proj("nose_bridge")
    nose = proj("nose_tip")
    sub = proj("subnasale")
    mouth = 0.5 * (proj("mouth_r") + proj("mouth_l"))
    segs = np.array(
        [
            eye - brow,
            nose - eye,
            sub - eye,
            mouth - sub,
            1.0 - mouth,
            mouth - eye,
            sub - bridge,
        ],
        dtype=np.float64,
    )
    scale = max(1.0 - eye, 1e-6)
    return segs / scale


def _geo_similarity(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    dist = float(np.linalg.norm(_geo_vector(pts_a) - _geo_vector(pts_b)))
    return float(np.exp(-2.2 * dist))


def _skin_hist_ab(bgr: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
    """Histogram chuẩn hóa của kênh màu da a*, b* (CIE Lab) trong bao lồi khuôn mặt."""
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    pts_xy = np.asarray(pts, dtype=np.float64)
    x0 = max(0, int(np.floor(pts_xy[:, 0].min())))
    y0 = max(0, int(np.floor(pts_xy[:, 1].min())))
    x1 = min(w - 1, int(np.ceil(pts_xy[:, 0].max())))
    y1 = min(h - 1, int(np.ceil(pts_xy[:, 1].max())))
    if x1 <= x0 or y1 <= y0:
        return None
    roi = bgr[y0 : y1 + 1, x0 : x1 + 1]
    shifted = np.round(pts_xy - [x0, y0]).astype(np.int32)
    hull = cv2.convexHull(shifted)
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab)
    l_ch = lab[:, :, 0]
    lit_mask = np.where((mask > 0) & (l_ch >= 25) & (l_ch <= 240), np.uint8(255), np.uint8(0))
    use_mask = lit_mask if int((lit_mask > 0).sum()) >= 64 else mask
    if int((use_mask > 0).sum()) == 0:
        return None
    hist = cv2.calcHist([lab], [1, 2], use_mask, [24, 24], [0, 256, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total <= 0:
        return None
    return hist / total


def _skin_similarity(
    bgr_a: np.ndarray, pts_a: np.ndarray, bgr_b: np.ndarray, pts_b: np.ndarray
) -> float:
    ha = _skin_hist_ab(bgr_a, pts_a)
    hb = _skin_hist_ab(bgr_b, pts_b)
    if ha is None or hb is None:
        return 0.5
    corr = float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))
    if not np.isfinite(corr):
        corr = 1.0 - float(cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA))
    return float(np.clip(corr, 0.0, 1.0))


def _classify(score: float, method: str) -> str:
    hi, lo = (SFACE_MATCH, SFACE_UNCERTAIN) if method == "sface" else (FALLBACK_MATCH, FALLBACK_UNCERTAIN)
    if score >= hi:
        return "match"
    if score >= lo:
        return "uncertain"
    return "mismatch"


def verify_batch(photos: dict[str, tuple[np.ndarray, np.ndarray | None]]) -> dict:
    """So sánh các góc chụp trong cùng 1 lần tải -> {status, method, blocking, needs_confirm, pairs, message}."""
    recognizer = _load_sface()
    method = "sface" if recognizer is not None else "mediapipe_fallback"
    if len(photos) < 2:
        return {
            "status": "match",
            "method": method,
            "blocking": False,
            "needs_confirm": False,
            "pairs": [],
            "message": "",
        }

    ref_view = FRONTAL if FRONTAL in photos else next(iter(photos))
    ref_bgr, ref_pts = photos[ref_view]
    others = [(v, photos[v]) for v in photos if v != ref_view]

    if ref_pts is None:
        pairs = [{"view": v, "score": None, "status": "uncertain"} for v, _ in others]
        return {
            "status": "uncertain",
            "method": method,
            "blocking": False,
            "needs_confirm": True,
            "pairs": pairs,
            "message": MESSAGES["missing_landmarks"],
        }

    ref_feat = None
    if recognizer is not None:
        try:
            ref_feat = _sface_feature(recognizer, ref_bgr, ref_pts)
        except Exception as exc:
            log.warning("Lỗi trích xuất SFace, chuyển sang dự phòng MediaPipe: %s", exc)
            recognizer = None
            method = "mediapipe_fallback"

    pairs = []
    missing_any = False
    for view, (bgr, pts) in others:
        if pts is None:
            missing_any = True
            pairs.append({"view": view, "score": None, "status": "uncertain"})
            continue
        if recognizer is not None and ref_feat is not None:
            try:
                feat = _sface_feature(recognizer, bgr, pts)
                score = _sface_score(recognizer, ref_feat, feat)
            except Exception as exc:
                log.warning("Lỗi so khớp SFace ở góc %s, chuyển sang dự phòng: %s", view, exc)
                score = 0.55 * _geo_similarity(ref_pts, pts) + 0.45 * _skin_similarity(
                    ref_bgr, ref_pts, bgr, pts
                )
                pair_status = _classify(score, "mediapipe_fallback")
                pairs.append({"view": view, "score": round(float(score), 4), "status": pair_status})
                continue
        else:
            score = 0.55 * _geo_similarity(ref_pts, pts) + 0.45 * _skin_similarity(
                ref_bgr, ref_pts, bgr, pts
            )
        pair_status = _classify(score, method)
        pairs.append({"view": view, "score": round(float(score), 4), "status": pair_status})

    statuses = {p["status"] for p in pairs}
    if "mismatch" in statuses:
        return {
            "status": "mismatch",
            "method": method,
            "blocking": True,
            "needs_confirm": False,
            "pairs": pairs,
            "message": MESSAGES["mismatch"],
        }
    if "uncertain" in statuses:
        return {
            "status": "uncertain",
            "method": method,
            "blocking": False,
            "needs_confirm": True,
            "pairs": pairs,
            "message": MESSAGES["missing_landmarks"] if missing_any else MESSAGES["uncertain"],
        }
    return {
        "status": "match",
        "method": method,
        "blocking": False,
        "needs_confirm": False,
        "pairs": pairs,
        "message": MESSAGES["match"],
    }
