# Sản phẩm hoàn chỉnh: backend + frontend + 3 module. Build từ thư mục gốc repo:
#   docker build -f backend/Dockerfile -t acne-app .
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ADD https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx /models/e5/model.onnx
ADD https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json /models/e5/tokenizer.json
COPY backend/requirements.txt /tmp/r.txt
RUN pip install --no-cache-dir -r /tmp/r.txt
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 YOLO_OFFLINE=1 YOLO_CONFIG_DIR=/tmp/yolo
COPY . .
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
