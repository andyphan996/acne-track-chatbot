FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
WORKDIR /app
COPY dialogue/requirements.txt /tmp/r.txt
RUN grep -v '^pytest' /tmp/r.txt > /tmp/runtime.txt && pip install --no-cache-dir -r /tmp/runtime.txt
RUN useradd --create-home --uid 1000 app
ADD --chmod=644 https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/onnx/model_quantized.onnx /models/e5/model.onnx
ADD --chmod=644 https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/tokenizer.json /models/e5/tokenizer.json
# Một số bản Docker áp --chmod=644 cho cả thư mục ADD tạo ra: mở lại quyền vào thư mục.
RUN chmod 755 /models /models/e5
ENV PYTHONDONTWRITEBYTECODE=1
COPY dialogue/*.py ./dialogue/
COPY dialogue/data/questions.json dialogue/data/knowledge.json dialogue/data/cases.tsv ./dialogue/data/
# Trang thử nghiệm KH10 (dialogue/kiemthu/compose.yml): mã, trang web và thẻ vai lấy từ cases.tsv.
COPY dialogue/kiemthu/*.py ./dialogue/kiemthu/
COPY dialogue/kiemthu/static/ ./dialogue/kiemthu/static/
USER app
RUN test -r /models/e5/model.onnx && test -r /models/e5/tokenizer.json
CMD ["python","-m","dialogue.cli"]
