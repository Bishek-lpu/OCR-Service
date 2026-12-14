FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home app
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY ocr_service ./ocr_service
COPY serve.py bench.py ./
USER app

# Download the PP-OCRv6 Medium models into the image so containers start fast.
RUN python -c "from ocr_service import engine; engine.init_worker({'cpu_threads': 1, 'preload_langs': ['en']})"

EXPOSE 8000
# serve.py sizes the OCR pool to the container's CPU / RAM limits (docker run --cpus / --memory)
CMD ["python", "serve.py"]
