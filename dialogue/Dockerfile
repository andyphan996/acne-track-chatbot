FROM python:3.12-slim
WORKDIR /app
ADD https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx /models/e5/model.onnx
ADD https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json /models/e5/tokenizer.json
COPY dialogue/requirements.txt /tmp/r.txt
RUN pip install --no-cache-dir -r /tmp/r.txt
ENV PYTHONDONTWRITEBYTECODE=1
COPY dialogue ./dialogue
CMD ["python","-m","dialogue.cli"]
