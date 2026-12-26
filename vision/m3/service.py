"""KG4 – model service M3: predict(image) -> {"acne_type_probs", "acne_type_set"}.

Chỉ cần onnxruntime + Pillow + numpy (không cần PyTorch) khi chạy trong backend.

    from vision.m3.service import M3Service
    svc = M3Service()                      # models/m3_ket_hop/ nếu có, không thì vision/m3/weights/
    svc.predict("anh.jpg")
    # {"acne_type_probs": {"mun_trung_ca": 0.46, ...}, "acne_type_set": ["mun_trung_ca", "mun_nam"]}

Lưu ý cho Khoa / Phúc: `acne_type_probs` chỉ chứa các lớp CÓ TRAIN. Lớp bị gộp ở tầng ảnh
(mặc định `mun_corticoid` gộp vào `mun_trung_ca`) không xuất hiện; hội thoại tách lại.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vision.m3.backbone import Preprocess, preprocess
from vision.m3.conformal import Conformal

ART = Path(__file__).resolve().parent / "weights"  # m3.onnx, m3_meta.json, conformal.json (EfficientNet-B3 fine-tune)

ENSEMBLE = Path(__file__).resolve().parents[2] / "models" / "m3_ket_hop"  # DINOv2 + CLIP (export_ensemble.py), không có trên GitHub


class M3Service:
    def __init__(self, onnx_path: Path | None = None, meta_path: Path | None = None):
        import onnxruntime as ort

        if onnx_path is None:
            onnx_path = (ENSEMBLE if (ENSEMBLE / "m3.onnx").exists() else ART) / "m3.onnx"
        onnx_path = Path(onnx_path)
        meta_path = Path(meta_path or onnx_path.with_name("m3_meta.json"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = meta["classes"]
        self.cfg = Preprocess.from_dict(meta["preprocess"])
        c = meta.get("conformal")
        self.conformal = Conformal(c["method"], c["alpha"], c["qhat"]) if c else None
        opts = ort.SessionOptions()
        # Bản kết hợp lưu trọng số INT8: giải nén một lần lúc nạp, không giải nén lại ở mỗi ảnh.
        opts.add_session_config_entry("session.disable_quant_qdq", "1")
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        # m3.onnx và m3_meta.json phải cùng một lần xuất: file ONNX cũ (DINOv2, ảnh 224) đi với meta mới
        # (EfficientNet-B3, ảnh 300) sẽ tiền xử lý sai mà không báo gì.
        shape = self.sess.get_inputs()[0].shape
        if isinstance(shape[-1], int) and shape[-1] != self.cfg.size:
            raise ValueError(f"{onnx_path} nhận ảnh {shape[-1]}px nhưng {meta_path} ghi {self.cfg.size}px: "
                             "hai file không cùng một mô hình. Chép lại vision/m3/weights/m3.onnx.")

    def probs(self, images) -> np.ndarray:
        x = np.stack([preprocess(im, self.cfg) for im in images])
        return self.sess.run(None, {"pixel_values": x})[0].astype(np.float64)

    def skin_score(self, image) -> float | None:
        """Xác suất ảnh chụp mặt / vùng da (CLIP). None nếu file ONNX không có đầu ra này."""
        if "skin" not in [o.name for o in self.sess.get_outputs()]:
            return None
        return float(self.sess.run(["skin"], {"pixel_values": preprocess(image, self.cfg)[None]})[0][0])

    def predict(self, image) -> dict:
        p = self.probs([image])[0]
        p = p / p.sum()
        if self.conformal is not None:
            mask = self.conformal.predict_sets(p[None])[0]
        else:
            mask = p == p.max()
        order = np.argsort(-p)
        return {
            "acne_type_probs": {self.classes[i]: float(p[i]) for i in order},
            "acne_type_set": [self.classes[i] for i in order if mask[i]],
        }
