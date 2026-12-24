"""Chạy Playwright với máy chủ demo riêng. Thư mục dữ liệu tự xóa khi kết thúc."""

import os
import runpy
import socket
import tempfile
import threading
import time

import uvicorn


def main():
    with tempfile.TemporaryDirectory(prefix="acnetrack-demo-") as data, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        os.environ.update(
            ACNE_MODE="demo",
            DATA_DIR=data,
            READER_URL="",
            ACNE_TEST_URL=f"http://127.0.0.1:{sock.getsockname()[1]}",
        )
        server = uvicorn.Server(uvicorn.Config("backend.app:app", log_level="warning"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            for _ in range(300):
                if server.started or not worker.is_alive():
                    break
                time.sleep(0.1)
            if not server.started:
                raise RuntimeError("Không khởi động được máy chủ demo.")
            runpy.run_module("tests.web_flow", run_name="__main__")
        finally:
            server.should_exit = True
            worker.join(10)


if __name__ == "__main__":
    main()
