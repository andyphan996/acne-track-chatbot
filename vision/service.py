"""TH9 - Dịch vụ M1 + M2: predict(image) -> JSON cho backend (POST /vision/predict).

Trả về các trường của Thọ trong hợp đồng JSON (docs/phan-cong-va-du-lieu.md, mục 3.1):
lesions, counts_by_type, counts_by_region, severity, severity_set (+ vài trường phụ).
Đốm thâm sau mụn nằm riêng ở dark_spots, không tính vào counts_* và không dùng để phân độ: mức độ
tính từ đúng sum(counts_by_type). Ảnh chỉ có đốm thâm thì cao nhất là Trung bình.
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

import hashlib
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from vision.common import (
    MAX_GRADE_WITHOUT_ACTIVE,
    GradeFusion,
    hayashi_grade,
    limit_without_active,
    load_config,
    resolve,
    stale_weights,
)
from vision.conformal import ordinal_sets
from vision.face_window import crop_to_face, find_landmarks
from vision.lesion_types import (
    COUNT_TYPES,
    DARK_SPOT,
    MEAN,
    STD,
    TYPES,
    assign_types,
    classify_lesions,
)
from vision.m1_infer import detect_lesions, upscale_limits

SEVERITY_KEYS = ["nhe", "trung_binh", "nang", "rat_nang"]
REGIONS = ["tran", "ma_trai", "ma_phai", "mui", "cam"]
DISCLAIMER = (
    "Kết quả chỉ mang tính tham khảo, không thay thế chẩn đoán của bác sĩ. "
    "Hãy đến khám bác sĩ da liễu để được tư vấn và điều trị."
)
MIN_SIDE = 64


def open_image(image: Image.Image | np.ndarray | bytes | str | Path) -> Image.Image:
    """Đưa mọi kiểu đầu vào về ảnh RGB đã xoay theo EXIF; ảnh không đọc được -> ValueError.

    Nhận đường dẫn, bytes (file upload), ảnh PIL, hoặc mảng RGB uint8 (H, W, 3) / xám (H, W).
    """
    try:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        elif isinstance(image, (bytes, bytearray)):
            image = Image.open(io.BytesIO(image))
        elif not isinstance(image, Image.Image):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f"Không thấy file ảnh: {path}")
            image = Image.open(path)
        im = ImageOps.exif_transpose(image).convert("RGB")
    except FileNotFoundError:
        raise
    # ModuleNotFoundError: ultralytics thay Image.open, gặp file lạ thì đòi pi_heif (ảnh HEIC)
    except (UnidentifiedImageError, ModuleNotFoundError, OSError, SyntaxError, TypeError) as e:
        raise ValueError("Không đọc được ảnh (file hỏng hoặc định dạng không hỗ trợ)") from e
    except Image.DecompressionBombError as e:
        raise ValueError("Ảnh quá lớn (vượt giới hạn điểm ảnh)") from e
    if min(im.size) < MIN_SIDE:
        raise ValueError(f"Ảnh quá nhỏ (cạnh ngắn < {MIN_SIDE} px)")
    return im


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


def _weights(stem: Path, suffix: str, prefer_onnx: bool) -> Path:
    native, onnx = stem.with_suffix(suffix), stem.with_suffix(".onnx")
    for path in (onnx, native) if prefer_onnx else (native, onnx):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Thiếu trọng số {native} hoặc {onnx}")


class VisionService:
    def __init__(self, models_dir: Path | str | None = None, prefer_onnx: bool = True):
        self.cfg = load_config()
        self.m1_cfg = self.cfg["m1"]
        d = Path(models_dir) if models_dir else resolve(self.cfg, "models")
        self.models_dir = d
        stale = stale_weights(d, self.cfg.get("weights_sha256") or {})
        if stale:
            logging.getLogger(__name__).warning(
                "Trọng số không cùng phiên bản với code, hãy tải lại gói: %s", ", ".join(stale)
            )
        from ultralytics import YOLO

        m1 = _weights(d / "m1_lesion_yolo11s", ".pt", prefer_onnx)
        m2 = _weights(d / "m2_grade_convnext_t", ".pth", prefer_onnx)
        self.m1 = YOLO(str(m1), task="detect")
        self.img_size = self.cfg["m2"]["img_size"]
        self.m2_run = self._classifier(m2)
        types = d / "lesion_type_convnext_t"  # thiếu trọng số này thì type = "lesion"
        try:
            type_path = _weights(types, ".pth", prefer_onnx)
        except FileNotFoundError:
            self.types_run = None
        else:
            self.types_run = self._classifier(type_path)
        post = d / "m1_postprocess.json"  # ngưỡng conf chọn trên val (vision.eval_m1)
        if post.exists():
            self.m1_cfg = {**self.m1_cfg, **json.loads(post.read_text("utf-8"))}
        hay = d / "m1_hayashi.json"
        self.hayashi_bounds = (
            json.loads(hay.read_text("utf-8"))["upper_bounds"]
            if hay.exists()
            else self.cfg["hayashi"]["upper_bounds"]
        )
        fusion = d / "grade_fusion_logreg.json"
        self.fusion = GradeFusion.load(fusion) if fusion.exists() else None
        if self.fusion is None and (d / "grade_fusion_logreg.pkl").exists():
            logging.getLogger(__name__).warning(
                "Gói trọng số cũ (grade_fusion_logreg.pkl): chỉ phân độ bằng M2. Hãy tải gói mới."
            )
        conf_file = d / ("grade_fusion_conformal.json" if self.fusion else "m2_conformal.json")
        self.qhat = json.loads(conf_file.read_text("utf-8"))["qhat"] if conf_file.exists() else None
        self.version = self._version([m1, post] + ([type_path] if self.types_run else []))

    def _version(self, files: list[Path]) -> str:
        """Mã ngắn của phần đếm và gọi tên nốt (M1, loại): khác mã thì số nốt có thể lệch."""
        h = hashlib.sha1(usedforsecurity=False)
        used = [self.cfg["m1"], self.cfg["types"], self.cfg.get("face_margin", {}).get("m1")]
        h.update(json.dumps(used, sort_keys=True).encode())
        for path in files:
            if not path.exists():
                continue
            with path.open("rb") as f:  # đọc rải rác: file nặng hàng trăm MB, cỡ thì luôn bằng nhau
                size = path.stat().st_size
                for at in range(0, size, max(1, size // 32)):
                    f.seek(at)
                    h.update(f.read(4096))
        return h.hexdigest()[:10]

    @staticmethod
    def _classifier(path: Path):
        """Nạp ONNX hoặc PyTorch, trả về hàm batch NCHW float32 -> logits."""
        if path.suffix == ".onnx":
            import onnxruntime as ort

            prov = [
                p
                for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in ort.get_available_providers()
            ]
            sess = ort.InferenceSession(str(path), providers=prov)
            name = sess.get_inputs()[0].name
            return lambda x: sess.run(None, {name: x})[0]

        import timm
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        n = ckpt["state_dict"]["head.fc.weight"].shape[0]
        net = timm.create_model(ckpt["model"], pretrained=False, num_classes=n)
        net.load_state_dict(ckpt["state_dict"])
        net.eval().to(device)

        def run(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return net(torch.from_numpy(x).to(device)).float().cpu().numpy()

        return run

    # ---------- M2 ----------
    @staticmethod
    def m2_input(im: Image.Image, size: int) -> np.ndarray:
        """Tiền xử lý giống hệt lúc train/đánh giá (vision.train_m2): thu về cạnh dài 768
        (LANCZOS), nén JPEG q95 như ảnh trong cache, rồi resize vuông (bilinear)."""
        im = im.copy()
        im.thumbnail((768, 768), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95)
        x = Image.open(buf).convert("RGB").resize((size, size), Image.BILINEAR)
        x = (np.asarray(x, dtype=np.float32) / 255.0 - MEAN) / STD
        x = x.transpose(2, 0, 1)[None]
        return np.concatenate([x, x[..., ::-1]]).astype(np.float32)  # TTA lật ngang

    def m2_probs(self, im: Image.Image) -> np.ndarray:
        z = self.m2_run(self.m2_input(im, self.img_size)).sum(0) / 2
        e = np.exp(z - z.max())
        return e / e.sum()

    # ---------- vùng mặt ----------
    @staticmethod
    def _region_function(rgb: np.ndarray, landmarks: np.ndarray | None):
        """Ưu tiên điểm mốc MediaPipe (dùng chung tracking.regions của Khang, cùng định nghĩa
        vùng với module theo dõi); không thấy mặt / thiếu mediapipe thì chia thô theo khung ảnh."""
        if landmarks is not None:
            try:
                from tracking.regions import FaceFrame

                frame = FaceFrame(landmarks)
                return (lambda x, y: frame.region_of((x, y))), "landmarks"
            except (ImportError, ValueError):  # điểm mốc suy biến -> phương án dự phòng
                pass
        h, w = rgb.shape[:2]
        try:
            from tracking.regions import region_without_landmarks

            return (lambda x, y: region_without_landmarks((x, y), (w, h))), "image"
        except ImportError:
            return (lambda x, y: region_of(x, y, (0, 0, w, h))), "image"

    def warm_up(self) -> None:
        """Chạy thử một ảnh giả qua cả ba mô hình, để ảnh đầu tiên của người dùng không bị chậm."""
        im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (640, 640, 3), np.uint8))
        self.predict(im)
        if self.types_run is not None:  # ảnh giả không có tổn thương nên chưa chạy tới bước này
            classify_lesions(self.types_run, im, np.array([[300.0, 300.0, 330.0, 330.0]]))
        # ultralytics chỉ nạp torchvision khi một lượt có trên 128 hộp
        import torchvision  # noqa: F401

    # ---------- tổn thương ----------
    def find_lesions(self, im: Image.Image, landmarks: np.ndarray | None):
        """(hộp theo pixel ảnh gốc, điểm M1, tên loại, điểm loại) của mọi tổn thương M1 thấy.

        Bản kết hợp phân độ được fit trên số đếm từ chính hàm này (vision.service_counts).
        """
        margin = self.cfg.get("face_margin", {}).get("m1", 0)
        face, (dx, dy) = crop_to_face(im, landmarks, margin)
        res = detect_lesions(self.m1, face, upscale_limits(self.m1_cfg, im.size))
        boxes = res.boxes + [dx, dy, dx, dy]
        if self.types_run is None:
            return boxes, res.scores, ["lesion"] * res.count, [None] * res.count
        p = classify_lesions(self.types_run, face, res.boxes)
        t = self.cfg["types"]
        kinds = assign_types(p, t["nodule_min_prob"], t.get("dark_min_prob", 0.0))
        return boxes, res.scores, [TYPES[k] for k in kinds], p[np.arange(len(kinds)), kinds]

    # ---------- predict ----------
    def predict(self, image: Image.Image | np.ndarray | bytes | str | Path) -> dict:
        t0 = time.perf_counter()
        im = open_image(image)
        rgb = np.asarray(im)
        landmarks, margin = find_landmarks(rgb), self.cfg.get("face_margin", {})
        region_fn, region_method = self._region_function(rgb, landmarks)

        boxes, scores, names, type_scores = self.find_lesions(im, landmarks)
        by_type = dict.fromkeys(COUNT_TYPES if self.types_run else ["lesion"], 0)
        lesions, dark_spots, by_region = [], [], dict.fromkeys(REGIONS, 0)
        for (x0, y0, x1, y1), sc, name, ts in zip(boxes, scores, names, type_scores, strict=True):
            r = region_fn((x0 + x1) / 2, (y0 + y1) / 2)
            item = {
                "box": [round(float(v)) for v in (x0, y0, x1, y1)],
                "type": name,
                "type_score": None if ts is None else round(float(ts), 3),
                "region": r,
                "score": round(float(sc), 3),
            }
            if name == DARK_SPOT:  # vết thâm sau mụn: không tính là tổn thương đang hoạt động
                dark_spots.append(item)
                continue
            by_region[r] += 1
            by_type[name] += 1
            lesions.append(item)

        p_m2 = self.m2_probs(crop_to_face(im, landmarks, margin.get("m2", 0))[0])
        active = len(lesions)  # = sum(counts_by_type), số người dùng thấy
        hay = hayashi_grade(active, self.hayashi_bounds)
        if self.fusion is not None:
            probs = self.fusion.predict_proba(p_m2[None], [active])[0]
            source = "fusion_logreg(m1_count, m2_probs)"
        else:
            probs, source = p_m2, "m2"
        only_marks = active == 0 and bool(dark_spots)
        if only_marks:
            probs = limit_without_active(probs)
        sev = int(probs.argmax())
        sev_set = ordinal_sets(probs[None], self.qhat)[0] if self.qhat is not None else [sev]
        if only_marks:
            sev_set = [k for k in sev_set if k <= MAX_GRADE_WITHOUT_ACTIVE]
        return {
            "lesions": lesions,
            "dark_spots": dark_spots,
            "counts_by_type": by_type,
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
        for key in ("lesions", "dark_spots"):
            extra = len(out[key]) - 3
            out[key] = out[key][:3] + ([f"... {extra} nữa"] if extra > 0 else [])
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
