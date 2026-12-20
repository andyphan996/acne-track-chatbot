"""TH9 - Dịch vụ M1 + M2: predict(image) -> JSON cho backend (POST /vision/predict).

Trả về các trường của Thọ trong hợp đồng JSON (docs/phan-cong-va-du-lieu.md, mục 3.1):
lesions, counts_by_type, counts_by_region, severity, severity_set (+ vài trường phụ).
Các trường acne_type_* là của M3 (Khang), backend tự gộp.

    from vision.service import VisionService
    svc = VisionService()                 # nạp trọng số trong models/
    result = svc.predict("anh.jpg")       # dict, json.dumps được

Mặc định dùng bản ONNX (models/*.onnx) nếu có, không thì dùng bản PyTorch.
Chạy thử: python -m vision.service duong_dan_anh.jpg
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # không để ultralytics tự cài gói

import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from vision.common import hayashi_grade, load_config, resolve
from vision.conformal import ordinal_sets
from vision.m1_infer import detect_lesions

SEVERITY_KEYS = ["nhe", "trung_binh", "nang", "rat_nang"]
REGIONS = ["tran", "ma_trai", "ma_phai", "mui", "cam"]
DISCLAIMER = (
    "Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ. "
    "Hãy đến khám bác sĩ da liễu để được tư vấn và điều trị."
)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def region_of(cx: float, cy: float, face: tuple[int, int, int, int]) -> str:
    """Vùng mặt theo vị trí tương đối trong khung mặt (ảnh chính diện, không lật gương).

    Má trái của người dùng nằm ở nửa PHẢI của ảnh.
    """
    x0, y0, x1, y1 = face
    u = (cx - x0) / max(1, x1 - x0)
    v = (cy - y0) / max(1, y1 - y0)
    if v < 0.33:
        return "tran"
    if v > 0.78:
        return "cam"
    if 0.35 <= u <= 0.65:
        return "mui"
    return "ma_trai" if u > 0.5 else "ma_phai"


class VisionService:
    def __init__(self, models_dir: Path | str | None = None, prefer_onnx: bool = True):
        self.cfg = load_config()
        self.m1_cfg = self.cfg["m1"]
        d = Path(models_dir) if models_dir else resolve(self.cfg, "models")
        self.models_dir = d
        from ultralytics import YOLO

        m1_onnx = d / "m1_lesion_yolo11s.onnx"
        self.m1 = YOLO(
            str(m1_onnx if prefer_onnx and m1_onnx.exists() else d / "m1_lesion_yolo11s.pt"),
            task="detect",
        )
        self.img_size = self.cfg["m2"]["img_size"]
        m2_onnx = d / "m2_grade_convnext_t.onnx"
        if prefer_onnx and m2_onnx.exists():
            import onnxruntime as ort

            prov = [
                p
                for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in ort.get_available_providers()
            ]
            self.m2_sess = ort.InferenceSession(str(m2_onnx), providers=prov)
            self.m2_torch = None
        else:
            import timm
            import torch

            ckpt = torch.load(d / "m2_grade_convnext_t.pth", map_location="cpu")
            self.m2_torch = timm.create_model(ckpt["model"], pretrained=False, num_classes=4)
            self.m2_torch.load_state_dict(ckpt["state_dict"])
            self.m2_torch.eval()
            self.m2_sess = None
        post = d / "m1_postprocess.json"  # ngưỡng conf chọn trên val (vision.eval_m1)
        if post.exists():
            self.m1_cfg = {**self.m1_cfg, **json.loads(post.read_text("utf-8"))}
        hay = d / "m1_hayashi.json"
        self.hayashi_bounds = (
            json.loads(hay.read_text("utf-8"))["upper_bounds"]
            if hay.exists()
            else self.cfg["hayashi"]["upper_bounds"]
        )
        fusion = d / "grade_fusion_logreg.pkl"
        self.fusion = pickle.loads(fusion.read_bytes()) if fusion.exists() else None
        conf_file = d / ("grade_fusion_conformal.json" if self.fusion else "m2_conformal.json")
        self.qhat = json.loads(conf_file.read_text("utf-8"))["qhat"] if conf_file.exists() else None

    # ---------- M2 ----------
    def _m2_input(self, im: Image.Image) -> np.ndarray:
        # giống lúc train: thu về cạnh dài 768 (LANCZOS) rồi resize vuông (bilinear)
        im = im.copy()
        im.thumbnail((768, 768), Image.LANCZOS)
        x = im.resize((self.img_size, self.img_size), Image.BILINEAR)
        x = (np.asarray(x, dtype=np.float32) / 255.0 - MEAN) / STD
        x = x.transpose(2, 0, 1)[None]
        return np.concatenate([x, x[..., ::-1]]).astype(np.float32)  # TTA lật ngang

    def m2_probs(self, im: Image.Image) -> np.ndarray:
        x = self._m2_input(im)
        if self.m2_sess is not None:
            logits = self.m2_sess.run(None, {self.m2_sess.get_inputs()[0].name: x})[0]
        else:
            import torch

            with torch.no_grad():
                logits = self.m2_torch(torch.from_numpy(x.copy())).numpy()
        z = logits.sum(0) / 2
        e = np.exp(z - z.max())
        return e / e.sum()

    # ---------- vùng mặt ----------
    @staticmethod
    def _region_function(rgb: np.ndarray):
        """Ưu tiên điểm mốc MediaPipe (dùng chung tracking.regions của Khang, cùng định nghĩa
        vùng với module theo dõi); không thấy mặt / thiếu mediapipe thì chia thô theo khung ảnh."""
        try:
            from tracking.landmarks import detect_landmarks
            from tracking.regions import FaceFrame

            s = min(1.0, 1280 / max(rgb.shape[:2]))
            small = (
                cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
            )
            lm = detect_landmarks(np.ascontiguousarray(small[:, :, ::-1]))
            if lm is not None:
                frame = FaceFrame(lm / s)
                return (lambda x, y: frame.region_of((x, y))), "landmarks"
        except Exception:  # thiếu mediapipe / mô hình điểm mốc -> phương án dự phòng
            pass
        h, w = rgb.shape[:2]
        try:
            from tracking.regions import region_without_landmarks

            return (lambda x, y: region_without_landmarks((x, y), (w, h))), "image"
        except ImportError:
            return (lambda x, y: region_of(x, y, (0, 0, w, h))), "image"

    # ---------- predict ----------
    def predict(self, image: Image.Image | str | Path) -> dict:
        t0 = time.perf_counter()
        im = image if isinstance(image, Image.Image) else Image.open(image)
        im = ImageOps.exif_transpose(im).convert("RGB")
        if min(im.size) < 64:
            raise ValueError("Ảnh quá nhỏ (cạnh ngắn < 64 px)")
        rgb = np.asarray(im)
        region_fn, region_method = self._region_function(rgb)

        res = detect_lesions(self.m1, im, self.m1_cfg)
        lesions, by_region = [], dict.fromkeys(REGIONS, 0)
        for (x0, y0, x1, y1), sc in zip(res.boxes, res.scores, strict=True):
            r = region_fn((x0 + x1) / 2, (y0 + y1) / 2)
            by_region[r] += 1
            lesions.append(
                {
                    "box": [round(float(v)) for v in (x0, y0, x1, y1)],
                    "type": "lesion",  # ACNE04 chỉ có 1 lớp (sau: comedone/papule/...)
                    "region": r,
                    "score": round(float(sc), 3),
                }
            )

        p_m2 = self.m2_probs(im)
        hay = hayashi_grade(res.count, self.hayashi_bounds)
        if self.fusion is not None:
            feats = np.concatenate([p_m2, [np.log1p(res.count)]])[None]
            probs = self.fusion.predict_proba(feats)[0]
            source = "fusion_logreg(m1_count, m2_probs)"
        else:
            probs, source = p_m2, "m2"
        sev = int(probs.argmax())
        sev_set = ordinal_sets(probs[None], self.qhat)[0] if self.qhat is not None else [sev]
        return {
            "lesions": lesions,
            "counts_by_type": {"lesion": res.count},
            "counts_by_region": by_region,
            "severity": SEVERITY_KEYS[sev],
            "severity_set": [SEVERITY_KEYS[k] for k in sev_set],
            "severity_probs": {
                k: round(float(p), 4) for k, p in zip(SEVERITY_KEYS, probs, strict=True)
            },
            "severity_hayashi": SEVERITY_KEYS[hay],
            "severity_source": source,
            "face_detected": region_method != "image",
            "region_method": region_method,
            "image_size": [im.width, im.height],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            "disclaimer": DISCLAIMER,
        }


def main() -> None:
    svc = VisionService()
    for path in sys.argv[1:]:
        out = svc.predict(path)
        out["lesions"] = out["lesions"][:3] + (
            [f"... {len(out['lesions']) - 3} nữa"] if len(out["lesions"]) > 3 else []
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
