"""Gọi model đọc câu trả lời qua llama.cpp server (chạy local, không gọi API ngoài).

Đặt READER_URL, ví dụ http://localhost:8080. Không đặt hoặc server lỗi thì trả None,
để chatbot quay về cách bấm nút.
"""
import json
import os
import urllib.error
import urllib.request

URL = os.environ.get("READER_URL", "").rstrip("/")
TIMEOUT = float(os.environ.get("READER_TIMEOUT", "30"))


def complete(prompt: str, url: str | None = None, *, schema: dict | None = None, n_predict: int = 160,
             timeout: float | None = None) -> str | None:
    url = (url if url is not None else URL).rstrip("/")
    if not url:
        return None
    data = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "stop": ["<|im_end|>"], "cache_prompt": True}
    if schema:
        data["json_schema"] = schema
    body = json.dumps(data).encode()
    req = urllib.request.Request(f"{url}/completion", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout or TIMEOUT) as r:
            return json.load(r).get("content")
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def healthy(url: str | None = None) -> bool:
    url = (url if url is not None else URL).rstrip("/")
    if not url:
        return False
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False
