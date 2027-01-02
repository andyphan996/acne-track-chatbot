# Sản phẩm hoàn chỉnh: backend + frontend + 3 module. Build từ thư mục gốc repo:
#   docker build -f backend/Dockerfile -t acne-app .
FROM node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/*.jsx frontend/*.js frontend/*.css frontend/index.html ./
COPY frontend/public/ ./public/
RUN npm run build

FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY backend/requirements.txt /tmp/r.txt
RUN pip install --no-cache-dir -r /tmp/r.txt && rm -f /tmp/r.txt
RUN useradd --create-home --uid 1000 app && install -d -o app -g app -m 700 /data
ADD --chmod=644 https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx/model_quantized.onnx /opt/e5/model.onnx
ADD --chmod=644 https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/tokenizer.json /opt/e5/tokenizer.json
RUN chmod 755 /opt/e5
ENV E5_DIR=/opt/e5 DATA_DIR=/data USER=app TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor MPLCONFIGDIR=/tmp/mpl
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 YOLO_OFFLINE=1 YOLO_CONFIG_DIR=/tmp/yolo OPENCV_IO_MAX_IMAGE_PIXELS=16000000
COPY console_utf8.py ./
COPY backend/*.py ./backend/
COPY backend/catalog/*.json ./backend/catalog/
COPY dialogue/*.py ./dialogue/
COPY dialogue/data/questions.json dialogue/data/knowledge.json ./dialogue/data/
COPY tracking/*.py tracking/canonical_face.json ./tracking/
COPY vision/__init__.py vision/common.py vision/config.yaml vision/conformal.py vision/face_window.py vision/lesion_types.py vision/m1_infer.py vision/service.py vision/tiling.py ./vision/
COPY vision/m3/__init__.py vision/m3/backbone.py vision/m3/conformal.py vision/m3/service.py ./vision/m3/
COPY vision/m3/weights/m3_meta.json ./vision/m3/weights/
COPY --from=web /web/dist ./frontend/dist
ENV FORWARDED_ALLOW_IPS=127.0.0.1
USER app
RUN test -r /opt/e5/model.onnx && test -r /opt/e5/tokenizer.json && test -w /data
CMD ["sh", "-c", "exec uvicorn backend.app:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips \"${FORWARDED_ALLOW_IPS:-127.0.0.1}\""]
