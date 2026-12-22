"""Ghép module thật (Thọ: M1, M2; Khang: M3, theo dõi), có bản giả dự phòng (PH3, PH7).

Mỗi module tự về bản giả khi thiếu trọng số hoặc khi MOCK=1, và báo trong `modules` của /api/health,
để frontend hiện "đang dùng dữ liệu giả".
"""
import logging
import random

import numpy as np

from . import config

log = logging.getLogger("backend")
SEVERITY = ["nhe", "trung_binh", "nang", "rat_nang"]
REGIONS = ["tran", "ma_trai", "ma_phai", "mui", "cam"]
DISCLAIMER = ("Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ. "
              "Hãy đến khám bác sĩ da liễu để được tư vấn và điều trị.")


def mock_vision(width: int, height: int, seed: int = 0) -> dict:
    """JSON mẫu đúng hợp đồng mục 3.1, tổn thương rải trong khung giữa ảnh."""
    rng = random.Random(seed)
    lesions = []
    for _ in range(rng.randint(6, 20)):
        cx, cy, r = rng.uniform(.3, .7) * width, rng.uniform(.25, .8) * height, rng.uniform(.008, .015) * width
        lesions.append({"box": [round(cx - r), round(cy - r), round(cx + r), round(cy + r)],
                        "type": rng.choice(["comedone", "papule", "papule", "pustule"]), "type_score": 0.8,
                        "region": rng.choice(REGIONS), "score": round(rng.uniform(.4, .9), 3)})
    by_type = {t: sum(x["type"] == t for x in lesions) for t in ["comedone", "papule", "pustule", "nodule"]}
    return {"lesions": lesions, "dark_spots": [], "counts_by_type": by_type,
            "counts_by_region": {r: sum(x["region"] == r for x in lesions) for r in REGIONS},
            "severity": "trung_binh", "severity_set": ["nhe", "trung_binh"],
            "severity_probs": {"nhe": .35, "trung_binh": .5, "nang": .12, "rat_nang": .03},
            "face_detected": True, "image_size": [width, height], "disclaimer": DISCLAIMER, "mock": True}


MOCK_M3 = {"acne_type_probs": {"mun_trung_ca": .46, "rosacea": .2, "viem_nang_long": .18, "khac": .16},
           "acne_type_set": ["mun_trung_ca", "rosacea", "viem_nang_long"], "mock": True}


class Vision:
    """M1 + M2 (VisionService của Thọ) và M3 (M3Service của Khang), nạp một lần lúc khởi động."""

    def __init__(self):
        self.m12 = self.m3 = None
        self.errors = {}
        if config.MOCK:
            return
        try:
            from vision.service import VisionService
            self.m12 = VisionService(config.MODELS_DIR)
        except Exception as e:  # noqa: BLE001 - thiếu trọng số / thư viện: dùng bản giả, ghi lý do
            self.errors["m1_m2"] = str(e)
            log.warning("M1/M2 dùng bản giả: %s", e)
        try:
            from vision.m3.service import M3Service
            self.m3 = M3Service(config.M3_ONNX, config.M3_META)
        except Exception as e:  # noqa: BLE001
            self.errors["m3"] = str(e)
            log.warning("M3 dùng bản giả: %s", e)

    def status(self) -> dict:
        return {"m1_m2": "that" if self.m12 else "gia", "m3": "that" if self.m3 else "gia", "errors": self.errors}

    def predict(self, rgb: np.ndarray, seed: int = 0) -> dict:
        """/vision/predict: gộp kết quả M1/M2 và M3. ValueError = ảnh không dùng được."""
        h, w = rgb.shape[:2]
        out = self.m12.predict(rgb) if self.m12 else mock_vision(w, h, seed)
        active = sum(out["counts_by_type"].values())
        if active == 0:
            # M3 không có lớp "da bình thường": không có tổn thương thì không gọi (theo hướng dẫn của Khang).
            out |= {"acne_type_probs": {}, "acne_type_set": []}
        elif self.m3:
            from PIL import Image
            out |= self.m3.predict(Image.fromarray(rgb))
        else:
            out |= {k: v for k, v in MOCK_M3.items() if k != "mock"}
            out["mock"] = True
        return out
