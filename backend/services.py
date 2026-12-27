"""Ghép module thật (Thọ: M1, M2; Khang: M3, theo dõi), có bản giả dự phòng (PH3, PH7).

Chế độ auto dùng số liệu mẫu cho module chưa tải được. Chế độ real yêu cầu cả ba mô hình.
"""

import logging
import os
import random
from pathlib import Path

import numpy as np

from . import config

log = logging.getLogger("backend")
SEVERITY = ["nhe", "trung_binh", "nang", "rat_nang"]
REGIONS = ["tran", "ma_trai", "ma_phai", "mui", "cam"]
# Tọa độ chuẩn hóa (x, y) khớp chặt 5 vùng trong tracking/regions.py (cả chính diện lẫn fallback không mốc).
_REGION_BOXES = {
    "tran": ((0.36, 0.64), (0.20, 0.31)),
    "ma_trai": ((0.61, 0.68), (0.48, 0.62)),
    "ma_phai": ((0.32, 0.39), (0.48, 0.62)),
    "mui": ((0.48, 0.52), (0.44, 0.52)),
    "cam": ((0.44, 0.56), (0.76, 0.82)),
}
DISCLAIMER = (
    "Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ. "
    "Hãy đến khám bác sĩ da liễu để được tư vấn và điều trị."
)


def mock_vision(width: int, height: int, seed: int = 0) -> dict:
    """JSON mẫu đúng hợp đồng mục 3.1, tổn thương đặt đúng vùng mặt khớp tracking/regions.py."""
    rng = random.Random(seed)
    lesions = []
    for _ in range(rng.randint(6, 20)):
        region = rng.choice(REGIONS)
        (x0_f, x1_f), (y0_f, y1_f) = _REGION_BOXES[region]
        cx, cy, r = (
            rng.uniform(x0_f, x1_f) * width,
            rng.uniform(y0_f, y1_f) * height,
            rng.uniform(0.008, 0.015) * width,
        )
        x0, y0 = max(0, min(width - 1, round(cx - r))), max(0, min(height - 1, round(cy - r)))
        x1, y1 = max(x0 + 1, min(width, round(cx + r))), max(y0 + 1, min(height, round(cy + r)))
        lesions.append(
            {
                "box": [x0, y0, x1, y1],
                "type": rng.choice(["comedone", "papule", "papule", "pustule"]),
                "type_score": 0.8,
                "region": region,
                "score": round(rng.uniform(0.4, 0.9), 3),
            }
        )
    by_type = {
        t: sum(x["type"] == t for x in lesions) for t in ["comedone", "papule", "pustule", "nodule"]
    }
    return {
        "lesions": lesions,
        "dark_spots": [],
        "counts_by_type": by_type,
        "counts_by_region": {r: sum(x["region"] == r for x in lesions) for r in REGIONS},
        "severity": "trung_binh",
        "severity_set": ["nhe", "trung_binh"],
        "severity_probs": {"nhe": 0.35, "trung_binh": 0.5, "nang": 0.12, "rat_nang": 0.03},
        "face_detected": True,
        "image_size": [width, height],
        "disclaimer": DISCLAIMER,
        "mock": True,
    }


def _mock_vision_for_rgb(rgb: np.ndarray, width: int, height: int) -> dict:
    """Đồng bộ vùng của mock_vision với FaceFrame thực tế trên ảnh (kể cả góc nghiêng 3 góc)."""
    out = mock_vision(width, height)
    try:
        from tracking.landmarks import LandmarkModelMissing, detect_landmarks
        from tracking.regions import FaceFrame

        lm = detect_landmarks(np.ascontiguousarray(rgb[:, :, ::-1]))
        if lm is not None:
            frame = FaceFrame(lm)
            for item in out["lesions"]:
                x0, y0, x1, y1 = item["box"]
                item["region"] = frame.region_of(((x0 + x1) / 2.0, (y0 + y1) / 2.0))
            out["counts_by_region"] = {
                r: sum(x["region"] == r for x in out["lesions"]) for r in REGIONS
            }
    except (LandmarkModelMissing, ImportError, RuntimeError, ValueError):
        pass
    return out


def _m3_has_skin(m3) -> bool:
    if m3 is None:
        return False
    sess = getattr(m3, "sess", None)
    get_outputs = getattr(sess, "get_outputs", None)
    if callable(get_outputs):
        try:
            return any(getattr(o, "name", None) == "skin" for o in get_outputs())
        except Exception:
            return False
    return False


MOCK_M3 = {
    "acne_type_probs": {"mun_trung_ca": 0.46, "rosacea": 0.2, "viem_nang_long": 0.18, "khac": 0.16},
    "acne_type_set": ["mun_trung_ca", "rosacea", "viem_nang_long"],
    "mock": True,
}


SKIN_MIN = 0.7  # nhận 506/506 ảnh da val + test của M3, từ chối 500/500 ảnh Imagenette (docs/khang/ket-qua/nhan_moi_anh.md)


class Vision:
    """M1 + M2 (VisionService của Thọ) và M3 (M3Service của Khang), nạp một lần lúc khởi động."""

    def __init__(self):
        self.m12 = self.m3 = None
        self.errors = {}
        self.mode = "demo" if config.MOCK else config.MODE
        if self.mode == "demo":
            return
        try:
            from vision.service import VisionService

            service = VisionService(config.MODELS_DIR)
            if self.mode == "real":
                # Kiểm tra khả năng phục vụ ở tầng tích hợp, không thay thuật toán dự đoán.
                from tracking.landmarks import DEFAULT_MODEL

                landmarks = Path(os.getenv("FACE_LANDMARKER_MODEL") or DEFAULT_MODEL)
                if (
                    service.types_run is None
                    or service.qhat is None
                    or service.fusion is None
                    or not landmarks.is_file()
                ):
                    raise RuntimeError("Thiếu phân loại tổn thương, mô hình gộp, hiệu chỉnh hoặc điểm mốc mặt.")
                stale = []
                try:
                    from vision.common import load_config, stale_weights
                except ImportError:
                    pass
                else:
                    cfg = getattr(service, "cfg", None)
                    if not isinstance(cfg, dict):
                        cfg = load_config()
                    expected = cfg.get("weights_sha256") if isinstance(cfg, dict) else None
                    models_dir = getattr(service, "models_dir", config.MODELS_DIR)
                    models_path = models_dir if isinstance(models_dir, Path) else config.MODELS_DIR
                    if isinstance(expected, dict) and expected:
                        stale = stale_weights(models_path, expected)
                if isinstance(stale, list) and stale:
                    raise RuntimeError(f"Trọng số không cùng phiên bản với code: {', '.join(stale)}")
            self.m12 = service
        except Exception as exc:
            self.errors["m1_m2"] = "Không nạp được M1/M2"
            log.warning("Không nạp được M1/M2: %s", exc)
        try:
            from vision.m3.service import M3Service

            self.m3 = M3Service(config.M3_ONNX, config.M3_META)
        except Exception as exc:
            self.errors["m3"] = "Không nạp được M3"
            log.warning("Không nạp được M3: %s", exc)

    def warm_up(self):
        """Lần chạy đầu của mỗi mô hình chậm hơn khoảng 12 giây, nên chạy trước trên một ảnh trống."""
        if not self.ready:
            return
        from PIL import Image

        blank = np.full((960, 720, 3), 128, np.uint8)
        warm = getattr(type(self.m12), "warm_up", None)
        if callable(warm):
            warm(self.m12)
        else:
            self.m12.predict(blank)
        self.m3.predict(Image.fromarray(blank))

    def looks_like_skin(self, bgr: np.ndarray) -> bool:
        """Ảnh không thấy khuôn mặt có phải ảnh chụp da không. Dùng CLIP trong M3 kết hợp, không có thì xét màu."""
        from . import quality

        score = getattr(self.m3, "skin_score", None)
        value = None
        if callable(score):
            try:
                value = score(bgr)
            except Exception as exc:
                log.warning("Lỗi kiểm tra vùng da M3, dùng bộ lọc màu dự phòng: %s", exc)
        return quality._looks_like_skin(bgr) if value is None else value >= SKIN_MIN

    @property
    def ready(self):
        return self.m12 is not None and self.m3 is not None

    @property
    def demo(self):
        return not self.ready and self.mode != "real"

    def status(self) -> dict:
        unavailable = "gia" if self.demo else "loi"
        return {
            "m1_m2": "that" if self.m12 else unavailable,
            "m3": "that" if self.m3 else unavailable,
            "m3_has_skin": _m3_has_skin(self.m3),
            "errors": self.errors,
        }

    def predict(self, rgb: np.ndarray, need_m3: bool = True) -> dict:
        """Không dùng dữ liệu mẫu khi mô hình thật gặp lỗi trong lúc chạy."""
        if not self.ready and self.mode == "real":
            raise RuntimeError("Chưa nạp đủ trọng số M1/M2/M3.")
        h, w = rgb.shape[:2]
        out = self.m12.predict(rgb) if self.m12 else _mock_vision_for_rgb(rgb, w, h)
        if not need_m3 or not sum(out["counts_by_type"].values()):
            out |= {"acne_type_probs": {}, "acne_type_set": []}
        elif self.m3:
            from PIL import Image

            out |= self.m3.predict(Image.fromarray(rgb))
        else:
            out |= MOCK_M3
        if self.demo:
            out.update(mock=True, disclaimer="Dữ liệu minh họa. " + DISCLAIMER)
        return {**out, "demo": self.demo}
