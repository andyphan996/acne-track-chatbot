"""KH10: trang thử nghiệm với người thật. Chạy: KIEMTHU_LOGS=dialogue/kiemthu/logs uvicorn dialogue.kiemthu.app:app

Gồm toàn bộ API của dialogue.api, thêm:
GET  /                     trang thử nghiệm
POST /kiemthu/start        mở phiên: chế độ "vai" (thẻ vai có đáp án) hoặc "that" (tình trạng thật)
POST /kiemthu/save         lưu toàn bộ phiên (client gửi lại sau mỗi bước, ghi đè)
Log chỉ nằm trên máy chạy (thư mục KIEMTHU_LOGS), không gửi đi đâu.
"""
import json
import os
import re
import secrets
import time
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .. import api
from . import vai

app = api.app
LOGS = Path(os.environ.get("KIEMTHU_LOGS", Path(__file__).parent / "logs"))
PAGE = Path(__file__).parent / "static" / "index.html"
SID = re.compile(r"^[0-9a-f]{16}$")
MAX_BYTES = 200_000
# Ca "tình trạng thật": chưa có ảnh nên dùng phân bố giả lập như KH4.
REAL_PRIOR = {"mun_trung_ca": 0.46, "mun_nam": 0.2, "viem_nang_long": 0.12, "rosacea": 0.07, "mun_corticoid": 0.05,
              "mun_ke": 0.03, "mun_thit": 0.02, "mun_coc": 0.02, "khac": 0.03}


class StartIn(BaseModel):
    mode: str = Field(pattern="^(vai|that)$")
    consent: bool


class SaveIn(BaseModel):
    sid: str
    session: dict


def _path(sid: str) -> Path:
    if not SID.match(sid):
        raise HTTPException(422, "mã phiên không hợp lệ")
    return LOGS / f"{sid}.json"


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(PAGE, headers={"Cache-Control": "no-store"})


@app.post("/kiemthu/start")
def start(x: StartIn):
    if not x.consent:
        raise HTTPException(422, "cần người thử đồng ý trước")
    sid = secrets.token_hex(8)
    card = vai.draw() if x.mode == "vai" else None
    record = {"sid": sid, "mode": x.mode, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "card": card,
              "image_probs": card["image_probs"] if card else REAL_PRIOR}
    LOGS.mkdir(parents=True, exist_ok=True)
    _path(sid).write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    # Đáp án (truth, answers) không gửi cho trình duyệt, để người thử không thấy.
    return {"sid": sid, "image_probs": record["image_probs"], "card": card and card["card"]}


@app.post("/kiemthu/save")
def save(x: SaveIn):
    path = _path(x.sid)
    if not path.exists():
        raise HTTPException(404, "không có phiên này")
    body = json.dumps(x.session, ensure_ascii=False)
    if len(body.encode()) > MAX_BYTES:
        raise HTTPException(413, "phiên quá dài")
    record = json.loads(path.read_text(encoding="utf-8"))
    record |= {"session": x.session, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}  # sid, mode, card do server giữ
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"ok": True}
