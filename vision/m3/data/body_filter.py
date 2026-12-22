"""KG1 – lọc ảnh theo vùng cơ thể bằng mô hình ảnh–chữ zero-shot, thay cho duyệt tay khi không đủ người.

Giữ: ảnh khuôn mặt hoặc cận cảnh một vùng da mặt (má, trán, cằm, mũi, quanh mắt, quanh môi).
Loại: lưng, ngực, bụng, vai, cổ / gáy, tay, chân, bàn tay, ngón, bàn chân, móng, vùng kín, mông, da đầu, trong miệng.
Áp dụng như nhau cho MỌI lớp (kể cả "khác"), để mô hình không học "ảnh thân người -> lớp khác".

Dùng hai mô hình (CLIP ViT-L/14 và SigLIP); một ảnh chỉ được giữ khi CẢ HAI cùng cho là vùng mặt
(lấy xác suất nhỏ hơn). Bản chỉ dùng CLIP còn để lọt ảnh vùng sinh dục ở lớp mụn thịt, ảnh ngón tay ở
lớp mụn cóc, ảnh vai / da đầu / gáy (rà lại ngày 22/12/2026).

Embedding ảnh của CLIP được giữ lại (`last_emb`) để tìm ảnh gần trùng mà perceptual hash bỏ sót
(ảnh cắt khác khung, đổi độ sáng, thêm viền).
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
    "a photo of the neck",
    "a photo of the back of the neck",
    "a photo of an arm or elbow",
    "a photo of the armpit",
    "a photo of a leg, knee or thigh",
    "a photo of a hand or palm",
    "a photo of a finger",
    "a photo of a foot or the sole of the foot",
    "a photo of a toe",
    "a photo of fingernails or toenails",
    "a photo of genitals or groin",
    "a photo of the pubic area or inner thigh",
    "a photo of the buttocks",
    "a photo of the scalp with hair",
    "a photo of the inside of the mouth or the tongue",
    "a close-up photo of skin on the body",
    "a photo of acne or a rash on the back",
    "a photo of acne or a rash on the chest",
    "a photo of a rash on the arm or leg",
    "a close-up photo of a wart on a hand or foot",
]
# Câu quá cụ thể về bộ phận sinh dục làm CLIP gán nhầm cả ảnh chân dung rõ mặt (thử 22/12/2026), nên chỉ dùng câu chung.
# Chỉ mô tả theo VỊ TRÍ, không theo bệnh: câu "da mặt có mụn" (bản 2) khớp cả mụn ở lưng / ngực.
PROMPTS = KEEP_PROMPTS + DROP_PROMPTS

CLIP_ID = "openai/clip-vit-large-patch14"
SIGLIP_ID = "google/siglip-so400m-patch14-384"


def _emb(out):
    """transformers >= 5 trả về BaseModelOutputWithPooling (pooler_output đã chiếu); bản cũ trả thẳng tensor."""
    return out if hasattr(out, "norm") else out.pooler_output


class _ZeroShot:
    """Một mô hình ảnh–chữ (CLIP hoặc SigLIP): xác suất trên các câu mô tả vị trí."""

    def __init__(self, model_id: str, device: str):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch, self.device, self.model_id = torch, device, model_id
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.siglip = "siglip" in model_id.lower()
        with torch.inference_mode():
            # SigLIP được train với văn bản đệm đủ 64 token
            pad = {"padding": "max_length", "max_length": 64} if self.siglip else {"padding": True}
            t = self.proc(text=PROMPTS, return_tensors="pt", **pad).to(device)
            e = _emb(self.model.get_text_features(**t)).float()
            self.text = e / e.norm(dim=-1, keepdim=True)
            self.scale = float(self.model.logit_scale.exp()) if hasattr(self.model, "logit_scale") else 100.0

    def __call__(self, ims) -> tuple[np.ndarray, np.ndarray]:
        x = self.proc(images=ims, return_tensors="pt")["pixel_values"].to(self.device, self.model.dtype)
        e = _emb(self.model.get_image_features(pixel_values=x)).float()
        e = e / e.norm(dim=-1, keepdim=True)
        prob = (self.scale * e @ self.text.T).softmax(-1).cpu().numpy()
        return prob, e.cpu().numpy()


class BodyFilter:
    def __init__(self, model_ids: tuple[str, ...] = (CLIP_ID, SIGLIP_ID), device: str | None = None):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models = [_ZeroShot(m, self.device) for m in model_ids]
        self.n_keep = len(KEEP_PROMPTS)

    def p_keep(self, paths: list[Path], batch: int = 32) -> np.ndarray:
        """Xác suất ảnh thuộc nhóm "giữ": tổng xác suất các câu "giữ", lấy giá trị NHỎ NHẤT giữa các mô hình.

        Ghi lại `last_top` (câu khớp nhất của từng mô hình, nối bằng " | "), `last_p` (p của từng mô hình)
        và `last_emb` (embedding ảnh của mô hình đầu tiên, đã chuẩn hoá).
        """
        from vision.m3.backbone import load_image

        ps, tops, embs = [], [], []
        with self.models[0].torch.inference_mode():
            for s in range(0, len(paths), batch):
                ims = [load_image(p) for p in paths[s:s + batch]]
                per_model = [m(ims) for m in self.models]
                ps.append(np.stack([prob[:, : self.n_keep].sum(1) for prob, _ in per_model], 1))
                tops += [" | ".join(PROMPTS[int(prob[i].argmax())] for prob, _ in per_model) for i in range(len(ims))]
                embs.append(per_model[0][1])
        n = len(self.models)
        self.last_p = np.concatenate(ps) if ps else np.zeros((0, n))
        self.last_top: list[str] = tops
        self.last_emb = np.concatenate(embs) if embs else np.zeros((0, 1), np.float32)
        return self.last_p.min(1) if len(self.last_p) else np.zeros(0)
