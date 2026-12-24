"""Lấy điểm mốc khuôn mặt bằng MediaPipe Face Landmarker (478 điểm, cùng chỉ số Face Mesh).

Cần file mô hình `face_landmarker.task` (chạy `python -m tracking.download_models`).
Đường dẫn mặc định: models/face_landmarker.task, đổi bằng biến môi trường FACE_LANDMARKER_MODEL.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"
_DETECT_LOCK = Lock()

# Chỉ số điểm mốc Face Mesh dùng trong module (góc nhìn của NGƯỜI ĐƯỢC CHỤP).
IDX = {
    "forehead_top": 10,
    "chin": 152,
    "nose_tip": 1,
    "subnasale": 2,
    "nose_bridge": 168,
    "eye_outer_r": 33,  # mắt phải của người được chụp
    "eye_outer_l": 263,  # mắt trái của người được chụp
    "brow_r": 105,
    "brow_l": 334,
    "nostril_r": 98,
    "nostril_l": 327,
    "mouth_r": 61,
    "mouth_l": 291,
    "face_side_r": 234,
    "face_side_l": 454,
}


class LandmarkModelMissing(FileNotFoundError):
    pass


def _model_path() -> Path:
    return Path(os.environ.get("FACE_LANDMARKER_MODEL", DEFAULT_MODEL))


@lru_cache(maxsize=1)
def _landmarker():
    path = _model_path()
    if not path.exists():
        raise LandmarkModelMissing("Chức năng xác định điểm mốc khuôn mặt chưa sẵn sàng.")
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(path)), num_faces=1
    )
    return vision.FaceLandmarker.create_from_options(opts)


def _mp_image(rgb: np.ndarray):
    try:
        import mediapipe as mp

        return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    except AttributeError:  # một số bản chỉ xuất Image trong tasks
        from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

        return Image(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def detect_landmarks(image_bgr: np.ndarray) -> np.ndarray | None:
    """Trả mảng (478, 2) toạ độ pixel, hoặc None nếu không thấy khuôn mặt."""
    rgb = image_bgr[:, :, ::-1]
    # Cả cổng ảnh và theo dõi dùng chung một bộ dò, kể cả lúc khởi tạo.
    with _DETECT_LOCK:
        result = _landmarker().detect(_mp_image(rgb))
    if not result.face_landmarks:
        return None
    h, w = image_bgr.shape[:2]
    pts = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]], dtype=np.float64)
    return pts


def inter_ocular(landmarks: np.ndarray) -> float:
    return float(np.linalg.norm(landmarks[IDX["eye_outer_l"]] - landmarks[IDX["eye_outer_r"]]))
