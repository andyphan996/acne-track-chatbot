"""API cho backend (Phúc). Chạy: uvicorn dialogue.api:app --port 8000

POST /dialogue/read   tin nhắn tự do -> những gì đã hiểu, để người dùng xác nhận
POST /dialogue/step   một bước hội thoại (không giữ trạng thái)
GET  /health
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import llm, reader
from .step import StepIn, StepOut, step

app = FastAPI(title="acne dialogue", version="1")


class ReadIn(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    question_id: str | None = None  # câu đang hỏi; None nếu người dùng tự kể


class Understood(BaseModel):
    id: str
    label: str
    value: str
    value_label: str


class ReadOut(BaseModel):
    facts: dict[str, str]  # gộp vào StepIn.facts sau khi người dùng xác nhận
    screening: list[str]  # gộp vào StepIn.reported sau khi người dùng xác nhận
    notes: dict[str, str]  # thông tin thêm (loại da, thâm...), lưu để hiển thị, không đổi xác suất
    understood: list[Understood]
    source: str  # model | keywords | none (model không chạy: hãy cho người dùng bấm nút)
    ms: int


@app.get("/health")
def health():
    return {"ok": True, "reader": llm.healthy()}


@app.post("/dialogue/read", response_model=ReadOut)
def read(x: ReadIn):
    try:
        return reader.read(x.message, x.question_id)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/dialogue/step", response_model=StepOut)
def dialogue_step(x: StepIn):
    try:
        return step(x)
    except ValueError as e:
        raise HTTPException(422, str(e))
