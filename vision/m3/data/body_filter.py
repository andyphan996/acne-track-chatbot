"""KG1 – lọc ảnh theo vùng cơ thể bằng CLIP zero-shot, thay cho duyệt tay khi không đủ người.

Giữ: ảnh có khuôn mặt, ảnh cận cảnh da / tổn thương không rõ vùng (theo đề xuất điểm 8 của buổi họp).
Loại: ảnh rõ ràng là lưng, ngực, bụng, tay, chân, bàn tay, bàn chân, móng, vùng kín, da đầu nhiều tóc.
Áp dụng như nhau cho MỌI lớp (kể cả "khác"), để mô hình không học "ảnh thân người -> lớp khác".

Ảnh đã phát hiện được khuôn mặt (MediaPipe) thì giữ luôn, không cần chạy CLIP.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

KEEP_PROMPTS = [
    "a photo of a person's face",
    "a close-up photo of the skin of a cheek",
    "a close-up photo of the skin of the forehead",
    "a close-up photo of the chin and jawline",
    "a close-up photo of the nose",
    "a close-up photo of the skin around the eye or eyelid",
    "a close-up photo of the skin around the lips",
]
# Không có câu chung kiểu "ảnh cận cảnh một tổn thương da": câu đó khớp cả ảnh cận cảnh ở lưng, tay, chân
# và làm bộ lọc giữ gần như mọi ảnh (bản đầu: giữ 2.694 / 3.618 ảnh không thấy mặt, p trung vị 0,96).
DROP_PROMPTS = [
    "a photo of a person's back",
    "a photo of the chest",
    "a photo of the belly",
    "a photo of the shoulder",
    "a photo of an arm or elbow",
    "a photo of the armpit",
    "a photo of a leg, knee or thigh",
    "a photo of a hand or palm",
    "a photo of a finger",
    "a photo of a foot or the sole of the foot",
    "a photo of fingernails or toenails",
    "a photo of genitals or groin",
    "a photo of the buttocks",
    "a photo of the scalp with hair",
    "a photo of the inside of the mouth or the tongue",
    "a close-up photo of skin on the body",
    "a photo of acne or a rash on the back",
    "a photo of acne or a rash on the chest",
    "a photo of a rash on the arm or leg",
    "a close-up photo of a wart on a hand or foot",
]
# Chỉ mô tả theo VỊ TRÍ, không theo bệnh: câu "da mặt có mụn" (bản 2) khớp cả mụn ở lưng / ngực.


def _emb(out):
    """transformers >= 5 trả về BaseModelOutputWithPooling (pooler_output đã chiếu); bản cũ trả thẳng tensor."""
    return out if hasattr(out, "norm") else out.pooler_output


class BodyFilter:
    def __init__(self, model_id: str = "openai/clip-vit-large-patch14", device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_id)
        with torch.inference_mode():
            t = self.proc(text=KEEP_PROMPTS + DROP_PROMPTS, return_tensors="pt", padding=True).to(self.device)
            e = _emb(self.model.get_text_features(**t))
            self.text = e / e.norm(dim=-1, keepdim=True)
        self.n_keep = len(KEEP_PROMPTS)

    def p_keep(self, paths: list[Path], batch: int = 64) -> np.ndarray:
        """Xác suất ảnh thuộc nhóm "giữ" (tổng softmax trên các câu mô tả nhóm giữ)."""
        from vision.m3.backbone import load_image

        out = []
        self.last_top: list[str] = []  # câu mô tả khớp nhất của từng ảnh, để kiểm tra lại
        with self.torch.inference_mode():
            for s in range(0, len(paths), batch):
                ims = [load_image(p) for p in paths[s:s + batch]]
                x = self.proc(images=ims, return_tensors="pt").to(self.device)
                e = _emb(self.model.get_image_features(**x))
                e = e / e.norm(dim=-1, keepdim=True)
                logits = 100.0 * e @ self.text.T
                prob = logits.softmax(-1).float().cpu().numpy()
                out.append(prob[:, : self.n_keep].sum(1))
                self.last_top += [(KEEP_PROMPTS + DROP_PROMPTS)[i] for i in prob.argmax(1)]
        return np.concatenate(out) if out else np.zeros(0)
